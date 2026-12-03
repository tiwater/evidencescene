"""Compare failure-inclusive YCB and Laval ADD AUC to archived T4 BundleTrack.

Pass a v3.1 receipt directory or a fresh run_colab_release_suite output directory.
Counts are for one fixed SDK configuration and YCB reference masks.
"""

import argparse
import json
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "competitors/2026-11-21-public-suite"))
from suite_common import YCB_SPEC_BY_ID


def compare(sdk, baseline, count=1):
    """Compare exact decimal sums over the same number of sequences."""
    if not (0 <= sdk <= count and 0 < baseline <= count):
        raise ValueError(
            "Relative ADD AUC requires a positive baseline and scores in [0,1]"
        )
    threshold = Decimal("1.10") * baseline
    win = sdk > threshold
    outcome = "win" if win else "below_margin"
    if threshold >= count:
        outcome = "ceiling_limited"
    return dict(
        sdk_auc=float(sdk / count),
        bundletrack_auc=float(baseline / count),
        relative_gain_pct=float(100 * (sdk - baseline) / baseline),
        must_exceed_auc=float(threshold / count),
        win=win,
        outcome=outcome,
        attainable=threshold < count,
    )


def suite(rows, roster):
    if len(rows) != len(roster) or {r[0] for r in rows} != set(roster):
        raise ValueError("Missing, duplicated or unexpected benchmark sequence")
    sequences = {}
    for name, sdk, baseline, published, denominator, severe, p95 in rows:
        sequences[name] = dict(
            **compare(sdk, baseline),
            published=published,
            denominator=denominator,
            over90=severe,
            update_p95_ms=None if p95 is None else float(p95),
        )
    sdk_sum = sum(r[1] for r in rows)
    bt_sum = sum(r[2] for r in rows)
    wins = sum(r["win"] for r in sequences.values())
    eligible = sum(r["attainable"] for r in sequences.values())
    return dict(
        equal_sequence_mean=compare(sdk_sum, bt_sum, len(rows)),
        wins=wins,
        attainable=eligible,
        ceiling_limited=len(rows) - eligible,
        eligible_win_rate=wins / eligible if eligible else None,
        sequences=sequences,
    )


def score_directory(root, arm="volumetric_on"):
    def load(tier):
        path = root / tier / "summary.json"
        if not path.is_file():
            path = root / f"{tier}-summary.json"
        return json.loads(path.read_bytes(), parse_float=Decimal)

    ycb = load("ycb")
    if "arms" in ycb:
        ycb_arm = ycb["arms"][arm]
    else:
        if arm != "volumetric_on":
            raise ValueError(
                "The live YCB suite contains only the default volume-on arm"
            )
        ycb_arm = ycb["modes"]["reference"]
    laval_arm = load("laval")[arm]
    gate = ycb_arm.get("volume_gate", "off")
    if laval_arm.get("volume_gate", "off") != gate:
        raise ValueError("YCB and Laval ran different volume gates")
    return dict(
        volume=arm,
        volume_gate=gate,
        comparison="SDK AUC strictly greater than 1.10 times the paired BundleTrack AUC",
        ycb=suite(
            [
                (
                    name,
                    r["sdk_auc"],
                    r["bundletrack_auc"],
                    r["sdk_published"],
                    r["denominator"],
                    r["sdk_over90"],
                    r.get("update_p95_ms"),
                )
                for name, r in ycb_arm["per_sequence"].items()
            ],
            YCB_SPEC_BY_ID,
        ),
        laval=suite(
            [
                (
                    r["scene"],
                    r["metrics"]["auc"],
                    r["bundletrack_baseline"]["archived_t4_auc"],
                    r["metrics"]["published"],
                    r["metrics"]["denominator"],
                    r["metrics"]["over90"],
                    r.get("update_p95_ms"),
                )
                for r in laval_arm["results"]
            ],
            ("clock-hard", "clock-full", "cookiejar"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, nargs="?", default=HERE.parents[1] / "receipts/v3.1-colab-l4"
    )
    parser.add_argument(
        "--arm", choices=("volumetric_on", "volumetric_off"), default="volumetric_on"
    )
    args = parser.parse_args()
    print(json.dumps(score_directory(args.root, args.arm), indent=2, allow_nan=False))
