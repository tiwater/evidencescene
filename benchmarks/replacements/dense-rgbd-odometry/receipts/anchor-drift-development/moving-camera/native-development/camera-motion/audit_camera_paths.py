"""Replay one opened SDK trajectory and reconstruct its published poses from its evidence links."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import sys
import tempfile
from unittest.mock import patch

import numpy as np


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def separate(record, key):
    remaining = dict(record)
    identity = remaining.pop(key)
    if sha(remaining) != identity:
        raise ValueError(f"invalid {key}")
    return identity, remaining


def audit(rows, expected):
    matrices = {}
    edges = {}
    covered = []
    primary_changes = []
    checks = {r["frame"]: r.get("temporal") for r in expected["pose_checks"]}
    hashes = {}
    for row in rows:
        i, target_hash = row["frame"], row["input"]
        hashes[i] = target_hash
        if row["primary"] is not None:
            matrices[target_hash] = (i, i, np.asarray(row["primary"]))
        evidence = row["evidence"] or {}
        for edge in evidence.get("edges", []):
            identity, item = separate(edge, "edge_sha256")
            a, b = item["source_frame_index"], item["target_frame_index"]
            if not (a < b <= i and item["source_hash"] == hashes[a] and item["target_hash"] == hashes[b]):
                raise ValueError("unlinked camera input")
            motion = np.asarray(item["current_from_source"])
            if "component_edges" in item:
                left, right = (edges[k] for k in item["component_edges"])
                if left[0] != a or right[1] != b or left[1] != right[0]:
                    raise ValueError("invalid intermediate camera frame")
                np.testing.assert_allclose(motion, right[2] @ left[2], rtol=0, atol=1e-10)
            edges[identity] = a, b, motion
        for path in evidence.get("paths", []):
            identity, item = separate(path, "path_sha256")
            root, tip, pose = matrices[item["parent_path_sha256"]]
            a, b, motion = edges[item["edge_sha256"]]
            if (root, tip, a, b) != (item["root_frame_index"], a, item["source_frame_index"], i):
                raise ValueError("camera path ancestry mismatch")
            matrices[identity] = root, b, motion @ pose
        if evidence.get("local"):
            identity, item = separate(evidence["local"], "path_sha256")
            root, tip, pose = matrices[item["parent_path_sha256"]]
            if (root, tip, i, hashes[tip], target_hash) != (
                item["root_frame_index"], item["source_frame_index"], item["target_frame_index"],
                item["source_hash"], item["target_hash"]):
                raise ValueError("local motion ancestry mismatch")
            motion = np.asarray(item["current_from_source"])
            if "edge_sha256" in item:
                a, b, traced = edges[item["edge_sha256"]]
                assert (a, b) == (tip, i)
                np.testing.assert_allclose(motion, traced, rtol=0, atol=1e-10)
            matrices[identity] = root, i, motion @ pose
        link = row["accepted"]
        if link is None:
            continue
        if checks[i] != link or target_hash != link["target_hash"]:
            raise ValueError("different accepted evidence on registered replay")
        if link["method"] == "primary_challenged_by_two_measured_surfaces":
            witnesses = link["witnesses"]
            if len(witnesses) != 2:
                raise ValueError("primary changed without two witnesses")
            estimates = []
            for witness in witnesses:
                root, tip, pose = matrices[witness["path_sha256"]]
                if root != witness["source_frame_index"] or tip != i or hashes[root] != witness["source_hash"]:
                    raise ValueError("different supporting surface or path")
                np.testing.assert_allclose(matrices[hashes[root]][2], expected["poses"][root], atol=1e-9, rtol=0)
                estimates.append(pose)
            if abs(witnesses[0]["source_frame_index"]-witnesses[1]["source_frame_index"])<8:
                raise ValueError("duplicate source epochs")
            center = np.array(row["surface_center"])
            closure = estimates[0] @ np.linalg.inv(estimates[1])
            angle = np.degrees(np.arccos(np.clip((np.trace(closure[:3,:3])-1)/2,-1,1)))
            distance = np.linalg.norm(closure[:3,:3] @ center + closure[:3,3] - center)
            np.testing.assert_allclose([distance,angle],[link["witness_center_distance_m"],link["witness_angle_deg"]],
                                       rtol=0,atol=2e-6)
            if angle>5 or distance>.010:
                raise ValueError("inconsistent independently anchored poses")
            pose = estimates[0]
            primary_changes.append(i)
        else:
            if hashes[link["source_frame_index"]] != link["source_hash"]:
                raise ValueError("different surface witness on registered replay")
            root, tip, pose = matrices[link["path_sha256"]]
            if (root, tip) != (link["root_frame_index"], i):
                raise ValueError("published path ends at a different observation")
        np.testing.assert_allclose(pose, expected["poses"][i], rtol=0, atol=1e-9)
        covered.append(i)
    wanted = sorted(i for i, e in checks.items() if e and ("camera_path_verified_by_measured_target_surface" in e["method"]
                                        or e["method"]=="primary_challenged_by_two_measured_surfaces"))
    if covered != wanted or not wanted:
        raise ValueError("some camera-supported poses could not be reconstructed")
    result = dict(camera_poses_reconstructed=len(covered), frames=covered, distinct_camera_edges=len(edges))
    if primary_changes:
        result["primary_changes_reconstructed"] = primary_changes
    return result


def run(replay, inputs, original, archive):
    from evidencescene.tracking._camera_surface_reentry import CameraSurfaceReentry

    expected = json.loads(gzip.decompress(original.read_bytes()))
    scene, name = expected["scene"], expected["object"]
    rows = []
    update = CameraSurfaceReentry.update

    def traced(self, frame, index, pose, get_model):
        link, evidence = update(self, frame, index, pose, get_model)
        rows.append(dict(frame=index, input=frame.evidence_hash,
                         primary=None if pose is None else pose.tolist(), evidence=evidence,
                         accepted=None if link is None else link[1]))
        if link is not None and link[1].get("method")=="primary_challenged_by_two_measured_surfaces":
            rows[-1]["surface_center"] = np.median(self.recent[-1].surface.samples[0][:,:3].get(),axis=0).tolist()
        return link, evidence

    with tempfile.TemporaryDirectory() as folder, patch.object(CameraSurfaceReentry, "update", traced):
        sys.path.insert(0, str(replay.parent))
        sys.argv = [str(replay), "--development-group", scene, "run", str(inputs), folder,
                    "--scene", scene, "--target", name, "--backend", "sdk-cuda", "--measure-resources"]
        runpy.run_path(str(replay), run_name="__main__")
        raw = json.loads(gzip.decompress((Path(folder)/scene/(name+".json.gz")).read_bytes()))
        for key in ("poses", "implementation", "decoded_inputs_sha256", "pose_checks"):
            if raw[key] != expected[key]:
                raise ValueError(f"instrumented replay changed {key}")
    result = audit(rows, expected)
    archive.write_bytes(gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0))
    result.update(trace_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  original_sha256=hashlib.sha256(original.read_bytes()).hexdigest())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "inputs", "original", "archive", "report"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    result = run(a.replay, a.inputs, a.original, a.archive)
    a.report.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
