"""Evaluate the recording-weighted accuracy gates fixed in transfer-protocol.md."""

from collections import defaultdict
from statistics import mean

import numpy as np


def stream_receipt(run, frames):
    """Decode-to-pose wall time includes startup, abstentions and all intervening frames."""
    elapsed = run.get("stream_elapsed_s")
    cold = run.get("cold_start_to_first_output_s")
    if elapsed is None or cold is None or not (0 < cold <= elapsed < float("inf")) or frames < 1:
        raise ValueError("missing or inconsistent end-to-end timing")
    if sum(run["update_ms"]) / 1000 > elapsed + 1e-6:
        raise ValueError("stream wall time below measured tracker calls")
    times = np.asarray(run["update_ms"],dtype=float)
    if times.shape != (frames,) or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("missing or invalid individual tracker times")
    return dict(stream_elapsed_s=elapsed, cold_start_to_first_output_s=cold, stream_frames=frames,
                postinitial_update_ms=times[1:].tolist())


def stream_performance(runtime, published):
    """Aggregate complete target workers with identical timing boundaries."""
    if not runtime or any("stream_elapsed_s" not in r for r in runtime):
        return None
    total_time = sum(r["stream_elapsed_s"] for r in runtime)
    total_frames = sum(r["stream_frames"] for r in runtime)
    updates = [t for r in runtime for t in r.get("postinitial_update_ms", ())]
    cold = [r["cold_start_to_first_output_s"] for r in runtime]
    expected_updates = sum(r["postinitial_calls"] for r in runtime)
    quantiles = np.percentile(updates,[50,95]).tolist() if updates and len(updates)==expected_updates else None
    return dict(decoded_frames=total_frames, elapsed_seconds=total_time,
                decode_to_pose_fps=total_frames/total_time,
                scorable_postinitial_poses_per_second=published/total_time,
                cold_start_to_first_output_p50_p95_s=np.percentile(cold,[50,95]).tolist(),
                steady_tracker_update_p50_p95_ms=quantiles)



def publication_comparison(tracks, expected_recordings):
    """Each input is (cluster, recording, native score, candidate score)."""
    by_recording = defaultdict(list)
    totals = {arm: dict(labeled=0, published=0, over90=0) for arm in ("native", "candidate")}
    expected = set(expected_recordings)
    for cluster, recording, native, candidate in tracks:
        key = (cluster, recording)
        if key not in expected or native["denominator"] != candidate["denominator"]:
            raise ValueError("unpaired recording or denominator")
        if not native["denominator"]:
            continue
        by_recording[key].append(candidate["auc"] - native["auc"])
        for arm, score in (("native", native), ("candidate", candidate)):
            totals[arm]["labeled"] += score["denominator"]
            totals[arm]["published"] += score["published"]
            totals[arm]["over90"] += score["over90"]

    for total in totals.values():
        n, returned, severe = (total[k] for k in ("labeled", "published", "over90"))
        total["coverage"] = returned / n if n else None
        total["severe_per_labeled"] = severe / n if n else None
        total["severe_per_published"] = severe / returned if returned else None

    effects = {key: mean(values) for key, values in sorted(by_recording.items())}
    missing = sorted(expected - effects.keys())
    report = dict(
        per_recording=[dict(cluster=c, recording=r, paired_auc_gain=gain,
                            scored_camera_object_tracks=len(by_recording[c, r]))
                       for (c, r), gain in effects.items()],
        recordings_without_scorable_reference=missing,
        frame_counts_and_rates=totals,
        passes_accuracy_and_reliability_gates=False,
    )
    if not effects:
        return report

    clusters = defaultdict(list)
    for (cluster, _), gain in effects.items():
        clusters[cluster].append(gain)
    delta = mean(effects.values())
    report["recording_mean_paired_auc_gain"] = delta
    report["worst_recording"] = min(report["per_recording"], key=lambda r: r["paired_auc_gain"])
    if len(clusters) < 2:
        return report

    # Repeated cluster draws carry every constituent recording together. A
    # subject with more scorable recordings contributes proportionally more.
    names = sorted(clusters)
    sums = np.array([sum(clusters[n]) for n in names])
    counts = np.array([len(clusters[n]) for n in names])
    draws = np.random.default_rng(3101).integers(len(names), size=(10000, len(names)))
    draws = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    interval = np.percentile(draws, [2.5, 97.5]).tolist()
    report["paired_cluster_bootstrap_95pct"] = interval
    report["leave_one_cluster_out"] = {
        name: float((sum(sums) - sums[i]) / (sum(counts) - counts[i]))
        for i, name in enumerate(names)
    }
    native, candidate = totals["native"], totals["candidate"]
    report["passes_accuracy_and_reliability_gates"] = bool(
        not missing and delta >= .01 and interval[0] > 0
        and candidate["published"] >= native["published"]
        and min(candidate["published"], native["published"]) > 0
        and candidate["over90"] * native["published"] <= native["over90"] * candidate["published"]
    )
    return report
