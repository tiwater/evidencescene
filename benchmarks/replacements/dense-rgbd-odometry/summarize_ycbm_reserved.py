"""Aggregate the entire reserved moving-camera partition, including unpublished poses."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from publication_comparison import publication_comparison, stream_performance
from frozen_pose_workers import identity_digest, verify_row
from ycbm_validation import SPLIT


def summarize_rows(rows):
    visible = [r for r in rows if r["first_visible"] is not None]
    measured = [r for r in visible if "candidate" in r]
    totals = {}
    for arm in ("control", "candidate"):
        stats = [r[arm] for r in measured if r[arm]["denominator"] > 0]
        count = sum(s["denominator"] for s in stats)
        runtime = [r["runtime"][arm] for r in visible]
        updates = [r for r in runtime if r["postinitial_calls"]]
        totals[arm] = dict(
            end_to_end=stream_performance(runtime, sum(s["published"] for s in stats)),
            scored_tracks=len(stats),
            initialized_with_initial_reference=sum(r[arm]["initialized"] for r in measured),
            annotated_postinitial_frames=count,
            published=sum(s["published"] for s in stats),
            over90=sum(s["over90"] for s in stats),
            frame_mean_auc=sum(s["auc"] * s["denominator"] for s in stats)/count if count else None,
            track_mean_auc=mean(s["auc"] for s in stats) if stats else None,
            postinitial_calls=sum(r["postinitial_calls"] for r in runtime),
            median_track_p50_ms=median(r["update_p50_ms"] for r in updates) if updates else None,
            median_track_p95_ms=median(r["update_p95_ms"] for r in updates) if updates else None,
            max_rss_kib=max((r["peak_rss_kib"] for r in runtime), default=None),
            max_sampled_gpu_mib=max((r["sampled_gpu_peak_mib"] for r in runtime), default=None),
            raw_postinitial_returns_with_initial_reference=sum(r[arm]["raw_postinitial_returns"] for r in measured),
        )
    return dict(registered_targets=len(rows), never_visible=len(rows)-len(visible),
                missing_initial_reference=sum(r.get("status") == "missing_initial_reference" for r in visible),
                arms=totals)


def summarize(plan, rows, frozen_workers=None):
    scenes = SPLIT["partitions"]["reserved_test"]
    if set(plan) != set(scenes):
        raise ValueError("missing or extra reserved scene groups")
    roster = {(scene, name) for scene in scenes for name in plan[scene]}
    if (len(rows) != len(roster) or {(r["scene"], r["object"]) for r in rows} != roster
            or sum(map(len, plan.values())) != len(roster)):
        raise ValueError("incomplete or duplicate target rows")
    for r in rows:
        if r["frames"] != SPLIT["frame_counts"][r["scene"]]:
            raise ValueError("incorrect scene length")
        first = r["first_visible"]
        if first is None:
            if r["status"] != "never_visible":
                raise ValueError("incorrect invisible target status")
            continue
        if frozen_workers is not None:
            verify_row(frozen_workers, r)
        calls = r["frames"] - first - 1
        for arm in ("control", "candidate"):
            if r["runtime"][arm]["postinitial_calls"] != calls:
                raise ValueError("incomplete resource measurements")
            if r.get("status") == "missing_initial_reference":
                continue
            s = r[arm]
            if not (s["denominator"] == calls - r["missing_reference"]
                    and 0 <= s["over90"] <= s["published"] <= s["denominator"]
                    and s["published"] <= s["raw_postinitial_returns"] <= calls):
                raise ValueError("invalid postinitial pose accounting")
            if s["denominator"] and not 0 <= s["auc"] <= s["published"]/s["denominator"] + 1e-12:
                raise ValueError("invalid failure-inclusive AUC")
    comparison = publication_comparison(
        ((r["scene"], r["scene"], r["control"], r["candidate"])
         for r in rows if "control" in r and "candidate" in r),
        {(scene, scene) for scene in scenes},
    )
    result = dict(
        all_scenes=summarize_rows(rows),
        publication_comparison=comparison,
        per_scene={s: summarize_rows([r for r in rows if r["scene"] == s]) for s in scenes},
    )
    if frozen_workers is not None:
        result["frozen_workers_sha256"] = identity_digest(frozen_workers)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("paired_score", type=Path)
    p.add_argument("--frozen-workers", type=Path, help="verify all visible workers against the preregistered JSON lock")
    args = p.parse_args()
    lock = json.loads(args.frozen_workers.read_bytes()) if args.frozen_workers else None
    print(json.dumps(summarize(json.loads(args.plan.read_bytes()),json.loads(args.paired_score.read_bytes()),lock),indent=2,allow_nan=False))
