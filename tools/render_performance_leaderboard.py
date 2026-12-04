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
    source = RECEIPTS / "v3.2-rc2"
    tracking = read(source / "tracking.json")["sequences"]
    rows = []
    for name, sequence in tracking.items():
        for key, label in (("evidencescene", "EvidenceScene"), ("open3d", "Open3D hybrid odometry")):
            for i, run in enumerate(sequence[key], start=1):
                rows.append((name, label, str(i), f'{run["auc"]:.4f}',
                             f'{run["published"]:,} / {run["denominator"]:,}',
                             f'{run["update_p95_ms"]:.2f}', f'{sequence["archived_bundletrack_auc"]:.4f}'))
    timing = read(source / "handoff.json")["results"]
    before, after = [timing[k]["stages"]["decoded_to_revalidation"]["p95_ms"] for k in ("baseline", "candidate")]
    browser = read(source / "browser-handoff.json")
    return {
        "candidate-summary": ("Two YCBInEOAT development recordings, two runs per method on one RTX 4090 D. "
                              "EvidenceScene had higher ADD AUC than masked Open3D odometry on both recordings. "
                              "Open3D had lower update latency."),
        "candidate-table": table("Reference masks · all post-initial updates", (
            "Recording", "Method", "Run", "ADD AUC", "Poses / scored frames", "p95 (ms)", "Archived BundleTrack AUC"), rows),
        "handoff-timing": (f"Across 100 paired repetitions of one two-camera simulator capture, "
                           f"decoded input to planner revalidation took {after:.2f} ms at p95 "
                           f"(previous SDK {before:.2f} ms). In a separate loopback HTTP trial, "
                           f"{len(browser['rows'])} scripted browser clicks reached planner revalidation "
                           f"in {browser['p95_ms']:.2f} ms at p95."),
    }


def oriented_texture():
    summary = read(RECEIPTS / "oriented-texture-ycb/scores.json")["summaries"]
    t4 = read(RECEIPTS / "rc3-paired-t4/scores.json")["summary"]
    oriented = summary["oriented"]
    baseline = summary["bundletrack"]
    return {
        "rc3-t4-summary": (
            f'On one Colab Tesla T4, mean ADD AUC over {t4["default"]["recordings"]} reference-mask '
            f'recordings was <strong>{t4["default"]["mean_auc"]:.4f}</strong> for the default SDK, '
            f'<strong>{t4["oriented"]["mean_auc"]:.4f}</strong> for texture mode and '
            f'<strong>{t4["bundletrack"]["mean_auc"]:.4f}</strong> for tracking-only BundleTrack. '
            f'BundleTrack’s per-recording update p95 was {t4["oriented"]["min_p95_speedup"]:.2f}–'
            f'{t4["oriented"]["max_p95_speedup"]:.2f}× the texture tracker’s.'
        ),
        "texture-summary": (
            f'The four-view texture mode scored {oriented["sequence_mean_auc"]:.4f} mean ADD AUC '
            f'on the nine YCBInEOAT reference-mask recordings. The default SDK scored '
            f'{summary["default"]["sequence_mean_auc"]:.4f} and archived BundleTrack scored '
            f'{baseline["sequence_mean_auc"]:.4f}. Texture mode led BundleTrack on '
            f'{oriented["wins_vs_bundletrack"]} of nine recordings and the default led on '
            f'{summary["default"]["wins_vs_bundletrack"]} of nine.'
        ),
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


def dispatch_table():
    summary = read(RECEIPTS / "sira-dispatch/scores.json")["summary"]
    rows = []
    for key, label in (("reread_object", "Reread object and selection"),
                       ("replan_on_revision", "Reassess on any revision"),
                       ("revalidate_dependencies", "Revalidate dependencies")):
        run = summary[key]
        rows.append((label, f'{run["released"]}/{run["trials"]}', str(run["wrong_release"]),
                     str(run["hindsight_unnecessary_hold"]), str(run["reached"])))
    return table("SIRA simulated overhead approaches", ("Policy", "Issued / trials",
                 "Wrong commands", "Valid targets withheld", "Reached within 15 mm"), rows)


def shared_state():
    cases = read(ROOT / "docs/benchmarks/sira-retarget.json")["cases"]
    rows = []
    for name, label in (("unchanged", "Unchanged"), ("left_to_right", "Left → right"), ("right_to_left", "Right → left")):
        errors = [cases[name][policy]["error_to_latest_goal_mm"] for policy in ("cached", "revalidated")]
        rows.append((label, *(f"{e:.1f}" for e in errors)))
    return {"dispatch-table": dispatch_table(), "state-table": table("Distance to the latest inspection approach position",
                                 ("Scripted selection", "Cached goal (mm)", "Revalidated goal (mm)"), rows)}


def render(page):
    blocks = {**candidate(), **oriented_texture(), **stable(), **same_host(), **shared_state()}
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
