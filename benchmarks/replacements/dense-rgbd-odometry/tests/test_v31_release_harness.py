"""Tests for Colab release benchmark orchestration, bundle export, and paper table gating."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "benchmarks/replacements/dense-rgbd-odometry"))

from render_v31_paper_tables import evaluate_receipts, render_latex_tables
from run_colab_release_suite import export_receipts_bundle, summarize_ycb_scores


def _sample_receipts(root: Path, *, clock_hard_auc: float = 0.9012) -> None:
    (root / "laval").mkdir(parents=True, exist_ok=True)
    (root / "laval/summary.json").write_text(
        json.dumps(
            {
                "volumetric_on": {
                    "mean_auc": (clock_hard_auc + 0.9342 + 0.8878) / 3.0,
                    "results": [
                        {
                            "scene": "clock-hard",
                            "metrics": {"auc": clock_hard_auc, "published": 202, "denominator": 202, "over90": 0},
                            "bundletrack_baseline": {"fresh_online_auc": 0.88002, "archived_t4_auc": 0.89356},
                            "decoded_fps": 16.4,
                            "update_p50_ms": 22.1,
                        },
                        {
                            "scene": "clock-full",
                            "metrics": {"auc": 0.9342, "published": 204, "denominator": 204, "over90": 0},
                            "bundletrack_baseline": {"fresh_online_auc": None, "archived_t4_auc": 0.91314},
                            "decoded_fps": 16.8,
                            "update_p50_ms": 21.4,
                        },
                        {
                            "scene": "cookiejar",
                            "metrics": {"auc": 0.8878, "published": 295, "denominator": 295, "over90": 0},
                            "bundletrack_baseline": {"fresh_online_auc": None, "archived_t4_auc": 0.81113},
                            "decoded_fps": 17.1,
                            "update_p50_ms": 20.5,
                        },
                    ],
                },
                "volumetric_off": {
                    "results": [
                        {"scene": "clock-hard", "metrics": {"auc": 0.8583}},
                        {"scene": "clock-full", "metrics": {"auc": 0.9204}},
                        {"scene": "cookiejar", "metrics": {"auc": 0.8820}},
                    ]
                },
            }
        )
    )
    records = []
    for i in range(9):
        for mode in ("reference", "generated"):
            records.append(
                {
                    "sequence": f"seq{i}",
                    "mode": mode,
                    "candidate": {"auc": 0.895, "published": 800, "denominator": 805, "over90": 0},
                    "bundletrack": {"auc": 0.855, "published": 790, "denominator": 805, "over90": 0},
                    "update_p50_ms": 28.0,
                    "update_p95_ms": 55.0,
                }
            )
    (root / "ycb").mkdir(parents=True, exist_ok=True)
    (root / "ycb/summary.json").write_text(json.dumps(summarize_ycb_scores(records)))
    (root / "dex-s0").mkdir(parents=True, exist_ok=True)
    (root / "dex-s0/summary.json").write_text(
        json.dumps(
            {
                "roster_count": 5128,
                "recording_mean_auc_gain": 0.0285,
                "ci95": [0.0190, 0.0380],
                "sdk_published": 340000,
                "native_published": 338000,
                "sdk_over90_rate": 0.0005,
                "native_over90_rate": 0.0120,
            }
        )
    )
    (root / "ycbm-reserved").mkdir(parents=True, exist_ok=True)
    (root / "ycbm-reserved/summary.json").write_text(
        json.dumps(
            {
                "roster_count": 189,
                "recording_mean_auc_gain": 0.0450,
                "ci95": [0.0210, 0.0690],
                "sdk_published": 4200,
                "native_published": 3950,
                "sdk_over90_rate": 0.0010,
                "native_over90_rate": 0.0090,
            }
        )
    )


def test_release_gates_pass_and_render_latex_and_bundle(tmp_path):
    _sample_receipts(tmp_path, clock_hard_auc=0.9012)
    report = evaluate_receipts(tmp_path)
    assert report["release_ready"] is True
    assert all(g["passed"] for g in report["gates"].values())

    tex = render_latex_tables(report)
    assert "\\label{tab:v31-laval}" in tex
    assert "\\label{tab:v31-ycb}" in tex
    assert "\\label{tab:v31-holdout}" in tex
    assert "0.9012" in tex
    assert "PASS" in tex

    bundle = export_receipts_bundle(tmp_path, tmp_path / "out/receipts.tar.gz")
    assert bundle.is_file()


def test_clock_hard_regression_blocks_release_gate(tmp_path):
    _sample_receipts(tmp_path, clock_hard_auc=0.8700)
    report = evaluate_receipts(tmp_path)
    assert report["release_ready"] is False
    assert report["gates"]["laval"]["passed"] is False
    assert report["gates"]["laval"]["scenes"]["clock-hard"]["beats_archived_t4"] is False


def test_strict_accuracy_margin_uses_unrounded_scores_and_flags_ceiling():
    from decimal import Decimal
    from score_accuracy_margin import compare, score_directory, suite

    assert not compare(Decimal("0.88"), Decimal("0.80"))["win"]
    assert compare(Decimal("0.8800001"), Decimal("0.80"))["win"]
    report = score_directory(ROOT / "benchmarks/receipts/v3.1-colab-l4")
    assert (report["ycb"]["wins"], report["laval"]["wins"]) == (2, 0)
    assert (report["ycb"]["attainable"], report["laval"]["attainable"]) == (7, 2)
    assert report["ycb"]["eligible_win_rate"] == 2 / 7
    assert report["laval"]["eligible_win_rate"] == 0
    assert report["laval"]["sequences"]["clock-full"]["outcome"] == "ceiling_limited"
    limited = suite([("a", 1, Decimal("0.95"), 1, 1, 0, None)], ["a"])
    assert limited["eligible_win_rate"] is None
    assert limited["ceiling_limited"] == 1
    assert limited["equal_sequence_mean"]["sdk_auc"] == 1
    assert not report["ycb"]["equal_sequence_mean"]["win"]


def test_live_ycb_report_reads_qualify_candidate_timing():
    row = {
        "mode": "reference",
        "sequence": "bleach0",
        "candidate": dict(auc=0.8, published=10, denominator=10, over90=0,
                          update_p50_ms=15., update_p95_ms=28.),
        "bundletrack": dict(auc=0.75, published=10, denominator=10, over90=0),
    }
    summary = summarize_ycb_scores([row])["modes"]["reference"]
    assert summary["median_p95_ms"] == 28.
    assert summary["per_sequence"]["bleach0"]["update_p95_ms"] == 28.
