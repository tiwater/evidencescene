"""Independently score frame-zero-relative sparse odometry using the public Vicon protocol."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evidencescene.metrics import evaluate_pose_sequence
from evidencescene.primitives.geometry import _validate_rigid_transform
from suite_common import LAVAL_ACTION_IDS, laval_vicon_to_opencv, sample_mesh_surface_points, write_json


def score(action, directory):
    truth = action / "sample/poses.npy"
    mesh = action / "geometry.ply"
    trajectory = directory / "frames.jsonl"
    reference = [laval_vicon_to_opencv(p) for p in np.load(truth).reshape(-1, 4, 4)]
    rows = [json.loads(line) for line in trajectory.read_text().splitlines()]
    summary = json.loads((directory / "summary.json").read_bytes())
    if len(reference) != len(rows) or len(rows) != summary["frames"] or action.name != summary["action"]:
        raise ValueError("Incomplete trajectory or action mismatch")
    poses = []
    for i, row in enumerate(rows):
        if row["frame"] != i:
            raise ValueError(f"Unexpected trajectory index at frame {i}")
        value = row["current_from_initial"]
        poses.append(None if value is None else _validate_rigid_transform(value, name=f"frame {i}"))
    if poses[0] is None or not np.array_equal(poses[0], np.eye(4)):
        raise ValueError("Expected an identity frame-zero pose")
    points = sample_mesh_surface_points(mesh, num_samples=100_000, seed=17)
    metrics = evaluate_pose_sequence(poses, reference, points)
    if metrics.available_post_initial_count != summary["valid_post_init"]:
        raise ValueError("Tracker and independent scorer disagree on availability")
    return dict(metrics=metrics.as_dict(), hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (trajectory, mesh, truth, directory / "summary.json")},
                tracking_p95_ms=float(np.percentile([r["tracking_ms"] for r in rows[1:]], 95)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("laval_root", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, {action: score(args.laval_root / action, args.results / action)
                             for action in LAVAL_ACTION_IDS})
