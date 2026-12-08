"""Contract checks for architecture invariants, docs hygiene, and recorded benchmark receipts."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_sira_dispatch_compares_paired_observations_and_scores_holds() -> None:
    from collections import defaultdict
    from math import dist

    receipt = json.loads((ROOT / "benchmarks/receipts/sira-dispatch/scores.json").read_text())
    groups = defaultdict(list)
    tolerance = receipt["tolerance_mm"]
    for row in receipt["rows"]:
        groups[row["repeat"], row["event"], row["task"], row["yaw_deg"]].append(row)
        goal = row["reference_goal_m"]
        if row["released"]:
            error = dist(row["issued_target_m"], goal) * 1000
            assert row["wrong_release"] == (error > tolerance)
            assert row["reached"] == (row["end_error_mm"] <= tolerance)
        else:
            assert row["end_error_mm"] is None and not row["reached"]
        nominal_valid = dist(row["nominal_target_m"], goal) * 1000 <= tolerance
        assert row["hindsight_unnecessary_hold"] == (not row["released"] and nominal_valid)
    assert len(groups) == 30
    for rows in groups.values():
        assert len(rows) == 3
        assert {r["policy"] for r in rows} == set(receipt["summary"])
        for key in ("input_sha256", "reference_goal_m", "start_ee_m", "nominal_target_m", "initial_target_m"):
            assert all(r[key] == rows[0][key] for r in rows)
    for policy, summary in receipt["summary"].items():
        rows = [r for r in receipt["rows"] if r["policy"] == policy]
        for key in ("released", "wrong_release", "hindsight_unnecessary_hold", "reached", "replanned"):
            assert summary[key] == sum(r[key] for r in rows)


def test_ablation_benchmark_suite_invariants() -> None:
    from benchmarks.performance.bench_ablation import run_ablation_suite

    report = run_ablation_suite()
    assert report["schema"] == "evidencescene.ablation-benchmark.v1"
    abl = report["ablations"]
    assert abl["1_observability_gate_vs_ungated_pose"]["add_error_reduction_x"] > 3.0
    assert abl["1_observability_gate_vs_ungated_pose"]["run_to_run_spread_mm"] == 0.0
    assert abl["2_revisable_surfel_vs_static_voxel"]["f95_error_reduction_x"] > 1.8
    assert abl["3_rle_algebra_vs_dense_1080p"]["exact_parity"] is True
    assert abl["3_rle_algebra_vs_dense_1080p"]["speedup_x"] > 3.0
    assert abl["4_c1_causal_se3_vs_unblended_reacquisition"]["evidencescene_c1_position_jump_mm"] == 0.0
    assert abl["4_c1_causal_se3_vs_unblended_reacquisition"]["monotonic_horizon_uncertainty"] is True


def test_public_pages_and_docs_never_mention_ticos() -> None:
    """Public docs, README, ARCHITECTURE.md, and papers must not leak internal 'ticos' references."""
    public_files = [
        ROOT / "README.md",
        ROOT / "ARCHITECTURE.md",
        ROOT / "docs" / "python-quickstart.md",
        ROOT / "docs" / "measured-surfaces.md",
        ROOT / "papers" / "evidencescene" / "main.tex",
        ROOT / "papers" / "evidencescene" / "detailed-evidence.tex",
        ROOT / "papers" / "evidencescene" / "README.md",
        ROOT / "benchmarks" / "competitors" / "2026-11-06-ycb" / "README.md",
        ROOT / "benchmarks" / "competitors" / "2026-11-21-public-suite" / "README.md",
        ROOT / "benchmarks" / "sam_gpu_window_cpu_overlap_20261102" / "README.md",
    ]
    for path in public_files:
        text = path.read_text(encoding="utf-8")
        assert "ticos" not in text.lower(), f"Found forbidden 'ticos' mention in {path}"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "research@tiwater.com" in readme
    assert 'href="https://github.com/tiwater"' not in readme
    assert "research@tiwater.com" in (ROOT / "papers" / "evidencescene" / "main.tex").read_text(encoding="utf-8")
    assert "img.shields.io" not in readme
    assert "camo.githubusercontent.com" not in readme
    for img_src in re.findall(r'<img[^>]+src="([^"]+)"', readme):
        assert not img_src.startswith(("http://", "https://")), f"External image in README: {img_src}"
        assert (ROOT / img_src).is_file(), f"Missing README image: {img_src}"


def test_package_architecture_is_strict_dag() -> None:
    """Enforce zero circular subpackage dependencies and pure primitives layer."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_arch", ROOT / "tools" / "check_arch.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main() == 0


def test_architecture_check_resolves_relative_and_root_imports(tmp_path, monkeypatch, capsys):
    from tools import check_arch

    pkg = tmp_path / "evidencescene"
    (pkg / "primitives").mkdir(parents=True)
    (pkg / "protocol").mkdir(parents=True)
    (pkg / "client").mkdir(parents=True)
    (pkg / "primitives" / "sample.py").write_text("from .. import spatial_runtime\n")
    (pkg / "spatial_runtime.py").write_text("from evidencescene import primitives\n")
    (pkg / "protocol" / "bad_proto.py").write_text("import cv2\nfrom evidencescene import spatial_state\n")
    (pkg / "client" / "bad_client.py").write_text("import scipy\nfrom evidencescene import service\n")
    monkeypatch.setattr(check_arch, "PKG_ROOT", pkg)
    assert check_arch.main() == 1
    errors = capsys.readouterr().err
    assert "[layer]" in errors and "[cycle]" in errors and "[thin-layer]" in errors


def test_oriented_texture_comparison_covers_the_archived_reference_suite():
    import hashlib
    from statistics import mean
    from zipfile import ZipFile

    receipt = ROOT / "benchmarks/receipts/oriented-texture-ycb"
    paired = ROOT / "benchmarks/replacements/dense-rgbd-odometry/receipts/colab-ycb-suite/reference"
    scores = json.loads((receipt / "scores.json").read_text())
    sequences = scores["sequences"]
    assert set(sequences) == {p.parent.name for p in paired.glob("*/paired-score.json")}
    assert len(sequences) == 9
    with ZipFile(receipt / "trajectories.zip") as archive:
        for name, row in sequences.items():
            original = json.loads((paired / name / "paired-score.json").read_text())["bundletrack"]
            assert row["decoded_inputs_sha256"] == original["resource"]["decoded_inputs_sha256"]
            assert row["mesh_sha256"] == original["model_digest"]
            assert row["bundletrack"]["auc"] == original["trajectory"]["auc"]
            for method in ("default", "oriented"):
                data = row[method]
                assert len(data["runs"]) == 2
                assert data["denominator"] == row["scored_frames"]
                assert hashlib.sha256(archive.read(data["archive_member"])).hexdigest() == data["trajectory_sha256"]
    for mode, summary in scores["summaries"].items():
        assert summary["sequence_mean_auc"] == mean(row[mode]["auc"] for row in sequences.values())


def test_rc3_t4_pairs_latency_on_the_same_observations():
    import hashlib
    from zipfile import ZipFile

    import numpy as np

    receipt = ROOT / "benchmarks/receipts/rc3-paired-t4"
    report = json.loads((receipt / "scores.json").read_text())
    reference = json.loads((receipt.parent / "oriented-texture-ycb/scores.json").read_text())
    archive = receipt / "trajectories.zip"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == report["trajectory_archive_sha256"]
    assert set(report["sequences"]) == set(reference["sequences"])
    assert len(report["host_boot_sha256"]) == 1
    with ZipFile(archive) as z:
        for name, result in report["sequences"].items():
            rows = {}
            for mode in ("bundletrack", "default", "oriented"):
                arm = "bundletrack" if mode == "bundletrack" else "edge-cuda"
                prefix = f"{mode}/{name}/{arm}"
                resource = json.loads(z.read(prefix + "-resource.json"))
                raw = z.read(prefix + "-poses.json")
                assert hashlib.sha256(raw).hexdigest() == resource["poses_sha256"]
                assert resource["host_boot_sha256"] == report["host_boot_sha256"][0]
                assert resource["decoded_inputs_sha256"] == reference["sequences"][name]["decoded_inputs_sha256"]
                rows[mode] = json.loads(raw)
            timestamps = [r["timestamp_ns"] for r in rows["bundletrack"]]
            indices = [i for i, r in enumerate(rows["bundletrack"]) if i and r["status"] != "no_mask_input"]
            assert len(indices) == result["paired_updates"]
            for mode, trajectory in rows.items():
                assert [r["timestamp_ns"] for r in trajectory] == timestamps
                assert result[mode]["denominator"] == len(trajectory) - 1
                assert np.isclose(result[mode]["paired_p95_ms"],
                                  np.percentile([trajectory[i]["latency_ms"] for i in indices], 95))
