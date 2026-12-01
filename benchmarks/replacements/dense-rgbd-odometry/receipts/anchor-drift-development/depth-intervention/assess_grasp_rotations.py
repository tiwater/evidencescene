"""Probe alternative orientations against the same measured shape used by the grasp tracker."""

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path
from zipfile import ZipFile

import cupy as cp
import cv2
import numpy as np
from evidencescene.tracking._grasp_shape_consensus import surface_scores, visible_layer
from evidencescene.tracking._grasp_support import target_points
from evidencescene.tracking._scene_motion_link import SceneMotionLink
from prepare import sha
from scipy.spatial.transform import Rotation
from transfer_reentry import COHORTS

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput

HERE = Path(__file__).resolve().parent
METHOD = "hand_motion_with_bidirectional_measured_shape_consensus"


def check(raw, packet):
    cases = {
        r["frame"]: r["temporal"]
        for r in raw.get("pose_checks", [])
        if (r.get("temporal") or {}).get("method") == METHOD
    }
    if not cases:
        return []
    digest = sha(packet)
    if digest != raw["archive_sha256"]:
        raise ValueError("archive does not match the returned poses")
    origins = {r["source_geometry_hash"] for r in cases.values()}
    attachments = {h for r in cases.values() for h in r["attachment_hashes"]}
    references = {}
    clouds = {}
    results = []
    with ZipFile(packet) as z:
        k = np.asarray(json.loads(z.read("camera.json"))["intrinsics"], np.float64)
        for i in range(max(cases) + 1):
            stem = f"{i:06d}"

            def read(path):
                return cv2.imdecode(
                    np.frombuffer(z.read(path), np.uint8), cv2.IMREAD_UNCHANGED
                )

            rgb = cv2.cvtColor(read(f"rgb/{stem}.jpg"), cv2.COLOR_BGR2RGB)
            dep = read(f"depth/{stem}.png")
            mask = read(f"seg/{stem}.png") == raw["target"]
            h = hashlib.sha256(stem.encode())
            for a in (rgb, dep, mask):
                h.update(a)
            t = 1_000_000_000 + i * 33_333_333
            frame = RegisteredBundleTrackInput(
                ("dexycb", digest, "cam", "epoch", "color", "rgbd", raw["target"]),
                t,
                t,
                rgb,
                dep,
                mask,
                k,
                h.hexdigest(),
            )
            if frame.evidence_hash in attachments:
                references[frame.evidence_hash] = (
                    SceneMotionLink(frame),
                    np.asarray(raw["poses"][i]),
                )
            if frame.evidence_hash in origins:
                points = visible_layer(target_points(frame))
                p = np.asarray(raw["poses"][i])
                cloud = np.linalg.solve(p, np.vstack([points.T, np.ones(len(points))]))[
                    :3
                ].T
                clouds[frame.evidence_hash] = cloud
            if i not in cases:
                continue
            r = cases[i]
            if r["target_hash"] != frame.evidence_hash:
                raise ValueError("target identity mismatch")
            cloud = clouds[r["source_geometry_hash"]]
            target = visible_layer(target_points(frame))
            center = np.median(cloud, axis=0)
            radius = np.percentile(np.linalg.norm(cloud - center, axis=1), 90)
            p = np.asarray(raw["poses"][i])
            hypotheses = [p]
            for axis in np.linalg.eigh(np.cov(cloud.T))[1].T:
                for angle in (90, -90, 180):
                    turn = Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix()
                    alt = p.copy()
                    alt[:3, :3] = p[:3, :3] @ turn
                    alt[:3, 3] += (p[:3, :3] - alt[:3, :3]) @ center
                    hypotheses.append(alt)
            scores = surface_scores(
                cp,
                cloud,
                target,
                np.asarray(hypotheses),
                np.clip(radius * 0.25, 0.008, 0.018),
            )
            if abs(scores[0] - r["surface_agreement"]) > 2e-5:
                raise ValueError(
                    f"could not reproduce published surface score at {i}: {scores[0]} vs {r['surface_agreement']}"
                )
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            texture_support = []
            for pose in hypotheses:
                from_current = np.linalg.inv(pose)
                votes = 0
                for source in r["attachment_hashes"]:
                    previous, reference = references[source]
                    if (
                        previous.verify_target(
                            gray, mask.astype(np.uint8), dep, reference @ from_current
                        )
                        is not None
                    ):
                        votes += 1
                texture_support.append(votes)
            results.append(
                {
                    "frame": i,
                    "photometric_supporting_anchors": texture_support,
                    "score": float(scores[0]),
                    "alternative_scores": scores[1:].tolist(),
                    "alternative_eligible": bool(
                        scores[1:].max() >= max(0.35, scores[0] - 0.08)
                    ),
                }
            )
    return results


def analyze(cache, work):
    results = []
    cv2.setNumThreads(1)
    for suffix, folder in COHORTS.items():
        src = HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + suffix)
        with tarfile.open(src / "candidate-tracks.tar.gz") as archive:
            for row in json.loads((src / "summary.json").read_bytes())["rows"]:
                key = "{subject}/{session}/{camera}/{target}.json.gz".format_map(row)
                blob = archive.extractfile(key).read()
                if (
                    hashlib.sha256(blob).hexdigest()
                    != row["candidate"]["trajectory_sha256"]
                ):
                    raise ValueError("unexpected development trajectory")
                raw = json.loads(gzip.decompress(blob))
                packet = next(
                    (cache / folder / "inputs").glob(
                        "*" + raw["archive_sha256"] + ".zip"
                    )
                )
                if row["candidate"]["over90"]:
                    raise ValueError("original development roster has changed")
                for record in check(raw, packet):
                    results.append(
                        dict(stream=key, depth="sensor", severe=False, **record)
                    )
    scores = json.loads((HERE / "results.json").read_bytes())["streams"]
    for key in json.loads((HERE / "severe-origins.json").read_bytes()):
        name, tag = key.split("/")
        receipt = scores[name]["scores"][tag]
        directory = work / name
        path = directory / f"{tag}.json.gz"
        if sha(path) != receipt["trajectory_sha256"]:
            raise ValueError("stress trajectory mismatch")
        raw = json.loads(gzip.decompress(path.read_bytes()))
        pkt = (
            directory
            / json.loads((directory / "plan.json").read_bytes())["variants"][tag]
        )
        severe = {r["frame"] for r in receipt["severe_rotations"]}
        for record in check(raw, pkt):
            results.append(
                dict(stream=name, depth=tag, severe=record["frame"] in severe, **record)
            )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    print(json.dumps(analyze(**vars(p.parse_args())), indent=2, allow_nan=False))
