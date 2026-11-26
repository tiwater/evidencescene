"""Recompute committed pose scores from Laval gate trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evidencescene.metrics import evaluate_pose_sequence
from evidencescene.primitives.geometry import _validate_rigid_transform
from suite_common import (
    LAVAL_ACTION_IDS,
    default_paths,
    laval_vicon_to_opencv,
    sample_mesh_surface_points,
    write_json,
)


def validate_trajectories(action, committed, frame_count):
    """Reject corrupt estimates before the metric treats an invalid pose as missing."""
    if not isinstance(committed, dict):
        raise ValueError(f"{action} requires an object with gate_on and gate_off trajectories")
    trajectories = {}
    for gate in ("gate_on", "gate_off"):
        rows = committed.get(gate)
        if not isinstance(rows, list) or len(rows) != frame_count:
            raise ValueError(f"{action}/{gate} requires a list of {frame_count} frame estimates")
        if not rows or rows[0] is None:
            raise ValueError(f"{action}/{gate} requires a frame-zero pose for alignment")
        trajectories[gate] = [
            None if pose is None else _validate_rigid_transform(pose, name=f"{action}/{gate}/frame-{index}")
            for index, pose in enumerate(rows)
        ]
    return trajectories


def verify_runner_scores(action, scores, receipt):
    for gate, independent in scores.items():
        for surface in ("s_off", "s_on"):
            arm = f"{gate}_{surface}"
            recorded = receipt[arm]["pose"]
            for metric, value in independent.items():
                if recorded[metric] != value:
                    raise ValueError(f"{action}/{arm}/{metric}: independently scored {value}, runner {recorded[metric]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--actions", nargs="+", choices=LAVAL_ACTION_IDS, default=LAVAL_ACTION_IDS)
    parser.add_argument("--fresh", action="store_true",
                        help="Measure newly inferred trajectories and report differences from the CUDA receipt")
    args = parser.parse_args()
    paths = default_paths()
    receipt = Path(__file__).parent / "results/laval_3seq_competitors_and_unified_2x2.json"
    reference = json.loads(receipt.read_text())["unified_2x2_real"]["per_action"]
    results = {}
    for action in args.actions:
        directory = paths["laval_root"] / action
        model = directory / "geometry.ply"
        truth = directory / "sample/poses.npy"
        trajectory = paths["run_cache"] / "laval-2x2-poses" / action / "poses.json"
        inputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (model, truth)}
        trajectory_bytes = trajectory.read_bytes()
        inputs[trajectory.name] = hashlib.sha256(trajectory_bytes).hexdigest()
        poses = [laval_vicon_to_opencv(p) for p in np.load(truth).reshape(-1, 4, 4)]
        committed = validate_trajectories(action, json.loads(trajectory_bytes), len(poses))
        points = sample_mesh_surface_points(model, num_samples=100_000, seed=17)
        scores = {}
        differences = {}
        for gate, estimates in committed.items():
            score = evaluate_pose_sequence(estimates, poses, points)
            scores[gate] = {
                "denominator": score.denominator_excluding_initial,
                "committed_avail": score.available_post_initial_count,
                "strict_10mm_10deg": score.strict_threshold_count,
                "committed_add_auc": round(score.add_auc_0_to_max, 4),
                "committed_adds_auc": round(score.adds_auc_0_to_max, 4),
            }
            expected = reference[action][f"{gate}_s_on"]["pose"]
            differences[gate] = {
                metric: round(value - expected[metric], 4) for metric, value in scores[gate].items()
            }
            for metric, value in scores[gate].items():
                if value != expected[metric] and (not args.fresh or metric == "denominator"):
                    raise ValueError(f"{action}/{gate}/{metric}: {value} != {expected[metric]}")
        results[action] = {"inputs_sha256": inputs, "scores": scores}
        if args.fresh:
            results[action]["delta_from_archived_cuda"] = differences
            metrics = trajectory.with_name("metrics.json")
            if metrics.is_file():
                payload = metrics.read_bytes()
                verify_runner_scores(action, scores, json.loads(payload))
                inputs[metrics.name] = hashlib.sha256(payload).hexdigest()
                results[action]["runner_scores_verified"] = True
            else:
                results[action]["runner_scores_verified"] = False
    write_json(args.output, results)


if __name__ == "__main__":
    main()
