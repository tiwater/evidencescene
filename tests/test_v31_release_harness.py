"""Tests for Colab release benchmark orchestration, bundle export, and paper table gating."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
