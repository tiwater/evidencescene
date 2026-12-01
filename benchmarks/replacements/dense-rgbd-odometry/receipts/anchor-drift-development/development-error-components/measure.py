"""Separate translation of the model centroid from relative rotation after frame-zero alignment."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from audit_development_poses import native, read, run


def measure(folder, refs, points, source, suite=False):
    prior = read(folder / "score.json")
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    if fingerprint != prior["baseline_sha256"]:
        raise ValueError("different native trajectory")
    payload = (folder / "poses.json.gz").read_bytes()
    workers = {
        "candidate": json.loads(gzip.decompress(payload)),
        "bundletrack": native(source, suite),
    }
    centroid = points.mean(axis=0)
    centered = points - centroid
    out = dict(
        candidate_sha256=hashlib.sha256(payload).hexdigest(),
        native_sha256=fingerprint,
        model_points_sha256=hashlib.sha256(
            np.asarray(points, dtype="<f8").tobytes()
        ).hexdigest(),
    )
    for arm, stream in workers.items():
        if len(stream) != len(refs) or refs[0] is None:
            raise ValueError("unpaired frame indices")
        gauge = None if stream[0] is None else np.linalg.solve(stream[0], refs[0])
        frames = []
        previous = None
        for i, (p, truth) in enumerate(zip(stream, refs, strict=True)):
            if not i or truth is None:
                previous = None
                continue
            if p is None or gauge is None:
                frames.append(dict(frame=i, credit=0.0))
                previous = None
                continue
            estimate = p @ gauge
            error = np.linalg.solve(truth, estimate)
            center_error = (error[:3, :3] - np.eye(3)) @ centroid + error[:3, 3]
            offsets = centered @ (error[:3, :3] - np.eye(3)).T
            add = np.linalg.norm(offsets + center_error, axis=1).mean()
            rotation = Rotation.from_matrix(error[:3, :3])
            camera_center_error = truth[:3, :3] @ center_error
            frames.append(
                dict(
                    frame=i,
                    credit=max(0.0, 1 - 10 * add),
                    add_mm=1000 * add,
                    center_mm=1000 * np.linalg.norm(center_error),
                    lateral_center_mm=1000 * np.linalg.norm(camera_center_error[:2]),
                    absolute_depth_center_mm=1000 * abs(camera_center_error[2]),
                    signed_depth_center_mm=1000 * camera_center_error[2],
                    angle_deg=rotation.magnitude() * 180 / np.pi,
                    rotation_displacement_mm=1000
                    * np.linalg.norm(offsets, axis=1).mean(),
                    center_error_step_mm=None
                    if previous is None
                    else 1000 * np.linalg.norm(center_error - previous[0]),
                    rotation_error_step_deg=None
                    if previous is None
                    else (rotation * previous[1].inv()).magnitude() * 180 / np.pi,
                )
            )
            previous = center_error, rotation
        expected = prior[arm]
        if (
            len(frames) != expected["denominator"]
            or sum("angle_deg" in row for row in frames) != expected["published"]
            or abs(np.mean([f["credit"] for f in frames]) - expected["auc"]) > 1e-8
            or sum(r.get("angle_deg", 0) > 90 for r in frames) != expected["over90"]
        ):
            raise ValueError(
                f"decomposition disagrees with original score for {folder} {arm}"
            )
        out[arm] = frames
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt", "datasets", "dex_models", "output"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args(), evaluate_case=measure)
