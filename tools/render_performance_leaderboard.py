"""Refresh the public benchmark summaries and tables from the recorded runs."""

import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/benchmark/index.html"
RECEIPTS = ROOT / "benchmarks/receipts"
T4 = ROOT / "benchmarks/replacements/dense-rgbd-odometry/receipts/colab-ycb-suite"


def read(path):
    return json.loads(path.read_text())


def table(caption, headers, rows):
    columns = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    lines = []
    for name, *values in rows:
        cells = "".join(f"<td>{escape(value)}</td>" for value in values)
        lines.append(f'<tr><th scope="row">{escape(name)}</th>{cells}</tr>')
    return (
        f'<div class="scroll-table" tabindex="0" role="region" aria-label="{escape(caption)}">'
        f"<table><caption>{escape(caption)}</caption><thead><tr>{columns}</tr></thead>\n"
        + "<tbody>\n" + "\n".join(lines) + "\n</tbody></table></div>"
    )


def candidate():
    source = RECEIPTS / "v3.2-development"
    runs = read(source / "rc1-default-tracking.json")["sequences"]
    reference = read(source / "fusion-gates.json")["sequences"]
    rows = []
    gains = []
    for name, run in runs.items():
        comparator = reference[name]
        if (any(run[k] != comparator[k] for k in ("decoded_inputs_sha256", "mesh_sha256"))
                or run["poses_sha256"] != comparator["modes"]["off"]["poses_sha256"]):
            raise ValueError(f"Candidate or comparison inputs changed for {name}")
        baseline = comparator["bundletrack"]["auc"]
        gains.append(run["auc"] / baseline - 1)
        rows.append((name, f'{run["auc"]:.4f}', f"{baseline:.4f}",
                     f'{run["published"]:,} / {run["denominator"]:,}',
                     f'{run["update_p50_ms"]:.2f}', f'{run["update_p95_ms"]:.2f}'))
    return {
        "candidate-summary": (f"Relative AUC differences from BundleTrack ranged from {min(gains):+.2%} "
                              f"to {max(gains):+.2%} on {len(rows)} YCBInEOAT development recordings."),
        "candidate-table": table("Default tracker on a shared RTX 4090 D", (
            "Recording", "EvidenceScene AUC", "Archived BundleTrack AUC", "EvidenceScene poses / scored frames",
            "EvidenceScene p50 (ms)", "EvidenceScene p95 (ms)"), rows),
    }


def stable():
    source = RECEIPTS / "v3.1-colab-l4"
    ycb = read(source / "ycb-summary.json")["arms"]["volumetric_on"]
    laval = read(source / "laval-summary.json")["volumetric_on"]
    reserved = read(source / "ycbm-reserved-summary.json")["arms"]["volumetric_on"]
    dex = read(source / "dex-s0-subject03-summary.json")
    runs = laval["results"]
    laval_baseline = mean(r["bundletrack_baseline"]["archived_t4_auc"] for r in runs)
    rows = [
        ("YCBInEOAT · reference masks", "Sequence mean", f'{ycb["sdk_mean_auc"]:.5f}',
         f'{ycb["bundletrack_mean_auc"]:.5f}', f'{ycb["sdk_published"]:,} / {ycb["denominator"]:,}'),
        ("Laval Vicon · causal SAM 2.1 masks", "Sequence mean", f'{laval["mean_auc"]:.5f}',
         f"{laval_baseline:.5f}", f'{sum(r["metrics"]["published"] for r in runs):,} / '
         f'{sum(r["metrics"]["denominator"] for r in runs):,}'),
    ]
    for label, run in (("Reserved YCB-M", reserved), ("DexYCB · all objects", dex["all_objects"]),
                       ("DexYCB · grasped objects", dex["grasped_objects"])):
        rows.append((label, "Frame-weighted", f'{run["frame_weighted_auc"]:.5f}', "Unmeasured",
                     f'{run["published"]:,} / {run["denominator"]:,}'))
    return {
        "stable-summary": (f'Mean ADD AUC reached {ycb["sdk_mean_auc"]:.4f} on YCBInEOAT and '
                           f'{laval["mean_auc"]:.4f} on Laval. Grasped objects on DexYCB subject 03 '
                           f'scored {dex["grasped_objects"]["frame_weighted_auc"]:.4f} (frame-weighted).'),
        "stable-table": table("Default volumetric anchor on NVIDIA L4", ("Suite / population", "Aggregation",
                              "EvidenceScene AUC", "Archived BundleTrack AUC", "EvidenceScene poses / scored frames"), rows),
    }


def same_host():
    data = read(T4 / "reference-summary.json")
    rows, ratios, gains = [], [], []
    for name, arms in data["per_sequence"].items():
        sdk, baseline = (arms[arm]["trajectory"]["auc"] for arm in ("edge-cuda", "bundletrack"))
        timing = data["paired_call_latency"][name]["update_time"]
        sdk_ms, baseline_ms = (timing[arm]["p95_ms"] for arm in ("edge-cuda", "bundletrack"))
        ratios.append(baseline_ms / sdk_ms)
        gains.append(sdk / baseline - 1)
        rows.append((name, f"{sdk:.4f}", f"{baseline:.4f}", f"{gains[-1]:+.1%}",
                     f"{sdk_ms:.2f}", f"{baseline_ms:.2f}"))
    sdk_total = data["totals"]["edge-cuda"]
    return {
        "paired-summary": (f"BundleTrack’s p95 tracking latency was {min(ratios):.1f}–{max(ratios):.1f}× EvidenceScene’s. "
                           f"EvidenceScene exceeded a 10% relative AUC gain on {sum(g > .1 for g in gains)} "
                           f"of {len(rows)} recordings."),
        "paired-table": table(f'{sdk_total["paired_postinitial_calls"]:,} paired updates on one Tesla T4',
                              ("YCBInEOAT recording", "EvidenceScene AUC", "BundleTrack AUC", "Relative AUC change",
                               "EvidenceScene p95 (ms)", "BundleTrack p95 (ms)"), rows),
    }


def shared_state():
    cases = read(ROOT / "docs/benchmarks/trax-retarget.json")["cases"]
    rows = []
    for name, label in (("unchanged", "Unchanged"), ("left_to_right", "Left → right"), ("right_to_left", "Right → left")):
        errors = [cases[name][policy]["error_to_latest_goal_mm"] for policy in ("cached", "revalidated")]
        rows.append((label, *(f"{e:.1f}" for e in errors)))
    return {"state-table": table("Distance to the latest inspection approach position",
                                 ("Scripted selection", "Cached goal (mm)", "Revalidated goal (mm)"), rows)}


def render(page):
    blocks = {**candidate(), **stable(), **same_host(), **shared_state()}
    for key, value in blocks.items():
        start, end = f"<!-- {key} -->", f"<!-- /{key} -->"
        if page.count(start) != 1 or page.count(end) != 1:
            raise ValueError(f"Missing or duplicate markers for {key}")
        before, rest = page.split(start)
        _, after = rest.split(end)
        page = before + start + value + end + after
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the published values differ from their receipts")
    args = parser.parse_args()
    page = PAGE.read_text()
    updated = render(page)
    if args.check and updated != page:
        raise SystemExit("Public benchmark results differ from receipts. Run make leaderboard.")
    if updated != page:
        PAGE.write_text(updated)


if __name__ == "__main__":
    main()
