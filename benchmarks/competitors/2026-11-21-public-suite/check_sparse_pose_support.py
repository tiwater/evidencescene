"""Compare local PnP consensus with the accuracy of accumulated Laval poses."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evidencescene.metrics import compute_geodesic_rotation_error_deg, compute_translation_error_m
from suite_common import LAVAL_ACTION_IDS, laval_vicon_to_opencv, write_json


def assess(action, results, archived):
    reference_path = action / "sample/poses.npy"
    trajectory = results / action.name / "frames.jsonl"
    for path in (reference_path, trajectory):
        if hashlib.sha256(path.read_bytes()).hexdigest() != archived["hashes"][path.name]:
            raise ValueError(f"Input differs from scored run: {path}")
    truth = np.load(reference_path, allow_pickle=False).reshape(-1, 4, 4)
    root = laval_vicon_to_opencv(truth[0])
    rows = [json.loads(line) for line in trajectory.read_text().splitlines()]
    if not np.array_equal(rows[0]["current_from_initial"], np.eye(4)):
        raise ValueError("Expected identity tracker root")
    outcome = {(True, True): "strict_hit", (True, False): "rotation_only_failure",
               (False, True): "translation_only_failure", (False, False): "both_failed"}
    counts = Counter(dict.fromkeys([*outcome.values(), "missing"], 0))
    samples = []
    for i, (row, reference) in enumerate(zip(rows, truth, strict=True)):
        if row["frame"] != i:
            raise ValueError("Misordered frames")
        if i == 0:
            continue
        pose = row["current_from_initial"]
        if pose is None:
            counts["missing"] += 1
            continue
        estimated = np.asarray(pose) @ root
        gt = laval_vicon_to_opencv(reference)
        translation_mm = 1000 * compute_translation_error_m(estimated, gt)
        rotation_deg = compute_geodesic_rotation_error_deg(estimated, gt)
        translation_ok = translation_mm <= 10
        rotation_ok = rotation_deg <= 10
        counts[outcome[translation_ok, rotation_ok]] += 1
        if not 0 < row["inliers"] <= row["correspondences"]:
            raise ValueError(f"Invalid support at frame {i}")
        samples.append((row["inliers"] / row["correspondences"], translation_ok and rotation_ok))

    metrics = archived["metrics"]
    if (len(samples) != metrics["available_post_initial_count"]
            or counts["strict_hit"] != metrics["strict_10mm_10deg_count"]
            or sum(counts.values()) != metrics["denominator_excluding_initial"]):
        raise ValueError("Per-frame decisions disagree with the Vicon score")
    coverage = []
    for minimum in (0, .5, .75, .9):
        accepted = [hit for support, hit in samples if support >= minimum]
        coverage.append(dict(minimum_inlier_fraction=minimum, accepted=len(accepted),
                             correct=sum(accepted), incorrect=len(accepted)-sum(accepted)))
    return dict(post_initial=len(rows)-1, outcomes=dict(counts), thresholds=coverage,
                input_sha256={p.name: archived["hashes"][p.name] for p in (trajectory, reference_path)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("laval_root", "results", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    scores = json.loads((args.results / "vicon.json").read_bytes())
    write_json(args.output, {action: assess(args.laval_root / action, args.results, scores[action])
                             for action in LAVAL_ACTION_IDS})
