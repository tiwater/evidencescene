"""Measure observability and native accuracy on development frames missing an SDK output."""
import argparse
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from analyze_dex_paired_coverage import pose_geometry
from cache_dex_s0 import digest
from compare_dex_development_accuracy import track
from qualify import polar_so3
from replay_dex_observations import decode
from score_dex_pair import MODELS


def measure(est, ref, vertices, center, axis):
    delta = est[:3] - ref[:3]
    add = float(np.linalg.norm(vertices @ delta[:, :3].T + delta[:, 3], axis=1).mean())
    centroid, rot, _ = pose_geometry(est, ref, center, axis)
    return dict(add_mm=1000 * add, auc_credit=max(0., 1 - 10 * add),
                centroid_mm=float(centroid), rotation_deg=float(rot))


def diagnose(data, sdk, native):
    def key(row):
        return tuple(row[k] for k in ("subject", "session", "camera", "target"))

    reference = {key(row): row for row in json.loads((native / "rows.json").read_bytes())}
    sdk_rows = {key(row): row for row in json.loads((sdk / "summary.json").read_bytes())["rows"]}
    outages = json.loads((sdk / "missing-publications.json").read_bytes())
    trials = []
    with tarfile.open(sdk / "candidate-tracks.tar.gz") as local, tarfile.open(native / "paired-tracks.tar.gz") as remote:
        for clip in json.loads((data / "plan.json").read_bytes()):
            subject, action, cam = (clip[k] for k in ("subject", "session", "camera"))
            packet = data / "inputs" / clip["filename"]
            action_path = data / "data" / subject / (action + ".tar")
            action_hash, packet_hash = digest(action_path), digest(packet)
            with ZipFile(packet) as obs, tarfile.open(action_path) as labels:
                meta = yaml.safe_load(labels.extractfile("meta.yml"))
                for slot, target in enumerate(clip["objects"]):
                    s = sdk_rows.pop((subject, action, cam, target))
                    n = reference.pop((subject, action, cam, target))
                    if n["status"] != "scored":
                        continue
                    if action_hash != n["action_sha256"] or target != meta["ycb_ids"][slot]:
                        raise ValueError("original action changed")
                    a = track(local, f"{subject}/{action}/{cam}/{target}.json.gz", s["candidate"]["trajectory_sha256"])
                    b = track(remote, f"results/control/{subject}--{action}--{cam}/{target}.json.gz", n["trajectory_sha256"]["bundletrack"])
                    if (a["decoded_inputs_sha256"] != b["decoded_inputs_sha256"] or
                            any(r["archive_sha256"] != packet_hash for r in (a, b))):
                        raise ValueError("decoded inputs or archive changed")
                    if a["poses"][0] is None or b["poses"][0] is None:
                        continue
                    model = data / "models" / MODELS[target-1] / "points.xyz"
                    if digest(model) != n["model_sha256"]:
                        raise ValueError("model hash mismatch")
                    vertices = np.loadtxt(model)
                    center = np.r_[vertices.mean(axis=0), 1.]
                    axis = np.linalg.eigh(np.cov(vertices.T))[1][:, -1]
                    last = 0
                    for i, (sdk_pose, native_pose) in enumerate(zip(a["poses"], b["poses"], strict=True)):
                        if i and sdk_pose is not None:
                            last = i
                            continue
                        if i and native_pose is None:
                            continue
                        with np.load(io.BytesIO(labels.extractfile(f"{cam}/labels_{i:06d}.npz").read()), allow_pickle=False) as raw:
                            obj_pose = raw["pose_y"][slot]
                        if not obj_pose.any():
                            continue
                        truth = polar_so3(np.vstack((obj_pose, [0, 0, 0, 1])))
                        if i == 0:
                            sdk_gauge = np.linalg.solve(polar_so3(sdk_pose), truth)
                            native_gauge = np.linalg.solve(polar_so3(native_pose), truth)
                            continue
                        mask = decode(obs, f"seg/{i:06d}.png", cv2.IMREAD_UNCHANGED) == target
                        depth = decode(obs, f"depth/{i:06d}.png", cv2.IMREAD_UNCHANGED)
                        estimate = polar_so3(native_pose) @ native_gauge
                        held = polar_so3(a["poses"][last]) @ sdk_gauge
                        trials.append(dict(subject=subject, session=action, camera=cam, target=target, frame=i,
                                           grasped=s["grasped"], age=i-last, mask=int(mask.sum()),
                                           measured=int((mask & (depth > 0)).sum()),
                                           native=measure(estimate, truth, vertices, center, axis),
                                           last_sdk=measure(held, truth, vertices, center, axis)))
    expected = {k: v for k, v in outages["counts"]["all"].items() if k.endswith("/published") and k != "published/published"}
    if reference or sdk_rows or len(trials) != sum(expected.values()):
        raise ValueError("native-only annotated frame roster differs from outage audit")
    return trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "sdk", "native", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(diagnose(args.data, args.sdk, args.native), indent=2) + "\n")
