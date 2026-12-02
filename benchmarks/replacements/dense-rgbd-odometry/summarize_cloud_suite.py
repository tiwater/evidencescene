"""Summarize independently scored YCB runs within one mask condition from a single Colab VM."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from qualify import YCB_SPEC_BY_ID
from summarize_qualification import object_cluster_summary

ARMS = ("edge", "edge-cuda", "bundletrack")


def paired_accuracy(per_sequence):
    """Treat each recording as one pair, using full-precision failure-inclusive AUC."""
    differences = {}
    for name, arms in per_sequence.items():
        sdk = arms["edge-cuda"]["trajectory"]["auc"]
        native = arms["bundletrack"]["trajectory"]["auc"]
        differences[name] = sdk - native
    return dict(
        sdk_cuda_minus_bundletrack_auc=differences,
        sdk_higher=sum(d > 0 for d in differences.values()),
        equal=sum(d == 0 for d in differences.values()),
        bundletrack_higher=sum(d < 0 for d in differences.values()),
    )


def compare_update_times(rows):
    """Compare calls on identical post-initial frames, including failed calls."""
    native = rows["bundletrack"]
    stamps = [r["timestamp_ns"] for r in native]
    for key in ARMS:
        if [r["timestamp_ns"] for r in rows[key]] != stamps:
            raise ValueError(f"Unpaired timing rows for {key}")
    called = [i for i in range(1, len(native)) if native[i]["status"] != "no_mask_input"]
    percentiles = {}
    for key in ARMS:
        times = [rows[key][i]["latency_ms"] for i in called]
        if any(not np.isfinite(t) or t < 0 for t in times):
            raise ValueError(f"Invalid update time for {key}")
        percentiles[key] = dict(
            p50_ms=float(np.percentile(times, 50)) if times else None,
            p95_ms=float(np.percentile(times, 95)) if times else None,
        )
    return dict(
        paired_calls=len(called),
        native_skipped_after_init=len(native) - 1 - len(called),
        update_time=percentiles,
    )


def verify_recording(root, sequence, mode):
    if sequence not in YCB_SPEC_BY_ID:
        raise ValueError(f"Unregistered sequence {sequence}")
    boots = set()
    folder = root / sequence
    score_path = folder / "paired-score.json"
    arms = json.loads(score_path.read_bytes())
    if set(arms) != set(ARMS):
        raise ValueError(f"Incomplete comparison for {sequence}")
    reference = json.loads(
        (
            Path(__file__).parent
            / "receipts"
            / "sdk-cuda-edges"
            / mode
            / sequence
            / "score.json"
        ).read_bytes()
    )
    inputs = set()
    rows = {}
    for key, result in arms.items():
        receipt = result["resource"]
        if (
            receipt["arm"] != key
            or receipt["input_sequence"] != sequence
            or receipt.get("mask_mode", "reference") != mode
        ):
            raise ValueError(f"Unexpected arm or recording in {score_path}")
        poses = gzip.decompress((folder / f"{key}-poses.json.gz").read_bytes())
        if hashlib.sha256(poses).hexdigest() != receipt["poses_sha256"]:
            raise ValueError(f"Trajectory checksum mismatch for {sequence}/{key}")
        if (
            receipt["decoded_inputs_sha256"] != reference["decoded_inputs_sha256"]
            or receipt["frames"] != reference["candidate"]["denominator"] + 1
            or result["model_digest"] != reference["mesh_sha256"]
            or result["trajectory"]["denominator"] != receipt["frames"] - 1
        ):
            raise ValueError(
                f"Incomplete or unregistered input for {sequence}/{key}"
            )
        rows[key] = json.loads(poses)
        if len(rows[key]) != receipt["frames"]:
            raise ValueError(f"Incomplete trajectory for {sequence}/{key}")
        boots.add(receipt["host_boot_sha256"])
        inputs.add(
            (
                receipt["decoded_inputs_sha256"],
                receipt["frames"],
                result["model_digest"],
            )
        )
    if len(inputs) != 1:
        raise ValueError(f"Unpaired inputs for {sequence}")
    if len(boots) != 1:
        raise ValueError(f"The arms span multiple VM boots for {sequence}")
    return arms, compare_update_times(rows), boots.pop()


def summarize(root, mode="reference"):
    per_sequence = {}
    boots = set()
    timings = {}
    for sequence in sorted(YCB_SPEC_BY_ID):
        arms, timing, boot = verify_recording(root, sequence, mode)
        per_sequence[sequence] = arms
        timings[sequence] = timing
        boots.add(boot)

    if len(boots) != 1:
        raise ValueError("The comparisons span multiple VM boots")
    totals = {}
    for key in ARMS:
        values = [arms[key] for arms in per_sequence.values()]
        tracks = [v["trajectory"] for v in values]
        resources = [v["resource"] for v in values]
        matched = [t["update_time"][key] for t in timings.values() if t["paired_calls"]]
        totals[key] = dict(
            paired_postinitial_calls=sum(t["paired_calls"] for t in timings.values()),
            median_sequence_paired_p50_ms=median(r["p50_ms"] for r in matched) if matched else None,
            median_sequence_paired_p95_ms=median(r["p95_ms"] for r in matched) if matched else None,
            sequence_mean_add_auc=mean(t["auc"] for t in tracks),
            published=sum(t["published"] for t in tracks),
            denominator=sum(t["denominator"] for t in tracks),
            over90=sum(t["over90"] for t in tracks),
            median_sequence_p50_ms=median(r["update_p50_ms"] for r in resources),
            median_sequence_p95_ms=median(r["update_p95_ms"] for r in resources),
            max_process_peak_rss_kib=max(r["process_peak_rss_kib"] for r in resources),
            max_sampled_gpu_peak_mib=max(r["sampled_gpu_peak_mib"] for r in resources),
        )
    accuracy = paired_accuracy(per_sequence)
    accuracy.update(object_cluster_summary(accuracy["sdk_cuda_minus_bundletrack_auc"]))
    return dict(
        host_boot_sha256=boots.pop(),
        per_sequence=per_sequence,
        totals=totals,
        paired_accuracy=accuracy,
        paired_call_latency=timings,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--masks", choices=("reference", "generated"), default="reference"
    )
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(summarize(args.scored_root, args.masks), indent=2, allow_nan=False)
        + "\n"
    )
