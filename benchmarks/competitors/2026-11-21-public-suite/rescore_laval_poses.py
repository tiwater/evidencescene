"""Recompute committed pose scores from Laval gate trajectories."""
import argparse
import hashlib
import json
import math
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


def compare_surface_scores(action, measured, archived):
    """Preserve both readings and report CPU minus CUDA in the recorded metric units."""
    comparison = {}
    for gate in ("gate_off", "gate_on"):
        for surface in ("s_off", "s_on"):
            arm = f"{gate}_{surface}"
            comparison[arm] = {}
            snapshots = ["terminal_surface"]
            if action == "cookiejar":
                snapshots.append("cookiejar_f150_surface")
            for name in snapshots:
                current = measured[arm][name]
                previous = archived[arm][name]
                if not isinstance(current, dict) or not current or not isinstance(previous, dict) or not previous:
                    raise ValueError(f"{action}/{arm}/{name}: missing surface snapshot")
                values = {}
                for metric in sorted(current.keys() | previous.keys()):
                    cpu, cuda = current.get(metric), previous.get(metric)
                    delta = None
                    if cpu is not None and cuda is not None and math.isfinite(cpu) and math.isfinite(cuda):
                        delta = round(cpu - cuda, 6)
                    # Empty reconstructions can have infinite distances. Keep the
                    # recorded value distinguishable from a missing metric in JSON.
                    values[metric] = {
                        "cpu": str(cpu) if cpu is not None and not math.isfinite(cpu) else cpu,
                        "archived_cuda": str(cuda) if cuda is not None and not math.isfinite(cuda) else cuda,
                        "delta": delta,
                    }
                comparison[arm][name] = values
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--actions", nargs="+", choices=LAVAL_ACTION_IDS, default=LAVAL_ACTION_IDS)
    parser.add_argument("--fresh", action="store_true",
                        help="Measure newly inferred trajectories and report differences from the CUDA receipt")
    parser.add_argument("--cpu-summary", type=Path, help="Completed CPU runner summary, for frozen config and surface comparisons")
    args = parser.parse_args()
    if args.cpu_summary and not args.fresh:
        parser.error("--cpu-summary requires --fresh")
    paths = default_paths()
    receipt = Path(__file__).parent / "results/laval_3seq_competitors_and_unified_2x2.json"
    reference_bytes = receipt.read_bytes()
    archived = json.loads(reference_bytes)["unified_2x2_real"]
    reference = archived["per_action"]
    summary = None
    if args.cpu_summary:
        summary_bytes = args.cpu_summary.read_bytes()
        summary = json.loads(summary_bytes)
        if (summary["tracker_device"] != "cpu" or summary["schema"] != archived["schema"]
                or summary["frozen_config"] != archived["frozen_config"]):
            raise ValueError("CPU summary device, schema or frozen configuration differs from expected baseline")
        if not summary["actions"] or set(summary["actions"]) != set(summary["per_action"]):
            raise ValueError("CPU summary actions disagree with its per-action receipts")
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
            measured = None
            metrics = trajectory.with_name("metrics.json")
            if metrics.is_file():
                payload = metrics.read_bytes()
                measured = json.loads(payload)
                verify_runner_scores(action, scores, measured)
                inputs[metrics.name] = hashlib.sha256(payload).hexdigest()
                results[action]["runner_scores_verified"] = True
            else:
                results[action]["runner_scores_verified"] = False
            if summary is not None:
                inputs["cpu_summary"] = hashlib.sha256(summary_bytes).hexdigest()
                inputs["archived_scorecard"] = hashlib.sha256(reference_bytes).hexdigest()
                if action in summary["actions"]:
                    if measured != summary["per_action"][action] or measured is None:
                        raise ValueError(f"{action}: CPU summary differs from the runner metrics file")
                    comparison = compare_surface_scores(action, measured, reference[action])
                    results[action]["surface_comparison"] = {"status": "compared", "arms": comparison}
                else:
                    results[action]["surface_comparison"] = {"status": "action_absent_from_cpu_summary"}
    write_json(args.output, results)


if __name__ == "__main__":
    main()
