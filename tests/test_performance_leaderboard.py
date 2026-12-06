"""Contract checks for the recorded results and the public benchmark page."""

from __future__ import annotations

import json
import re
from statistics import geometric_mean
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_dashboard_keeps_own_and_external_data_separate() -> None:
    data = json.loads((ROOT / "docs" / "performance_leaderboard.json").read_text())
    assert data["schema"] == "evidencescene.performance-dashboard.v1"
    kernel = data["kernel"]
    assert kernel["protocol"] == "kernel-v1"
    assert len(kernel["rows"]) == 7
    for row in kernel["rows"]:
        assert row["baseline_ms"] > 0 and row["candidate_ms"] > 0
        assert row["speedup"] > 0

    receipts = ROOT / "benchmarks/receipts/v3/colab-publication"
    for version, column in (("v2", "baseline_ms"), ("v3", "candidate_ms")):
        measured = json.loads((receipts / f"kernel-{version}.json").read_text())
        assert {r["case"]: r[column] for r in kernel["rows"]} == {
            r["case"]: r["median_ms"] for r in measured["results"]
        }
    assert data["historical_kernel"]["candidate"] == "v2.8.0"
    for section in (kernel, data["historical_kernel"]):
        expected = geometric_mean(row["speedup"] for row in section["rows"])
        assert round(section["geomean_speedup"], 2) == round(expected, 2)

    snapshot = data["external_snapshot"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", snapshot["date"])
    controlled = snapshot["controlled"]
    assert controlled["protocol"] == "ycbineoat_bleach0_refmask_40f_v1"
    assert re.fullmatch(r"[0-9a-f]{64}", controlled["input_sha256"])
    assert len(controlled["rows"]) >= 2
    for row in controlled["rows"]:
        assert row["p50_ms"] > 0 and row["p95_ms"] >= row["p50_ms"]
    assert len(snapshot["reference"]["rows"]) >= 4
    assert "not run by CI" in snapshot["note"]


def test_release_page_matches_receipts_and_homepage_links() -> None:
    from tools.render_performance_leaderboard import PAGE, render

    page = (ROOT / "docs" / "index.html").read_text()
    assert (
        page.index('id="live-twin"')
        < page.index('id="architecture"')
        < page.index('id="benchmarks"')
        < page.index('id="papers"')
    )
    benchmark = PAGE.read_text()
    assert render(benchmark) == benchmark
    for section in ("texture", "candidate", "stable", "same-host", "shared-state"):
        assert f'id="{section}"' in benchmark
        assert f'href="benchmark/#{section}"' in page
    assert benchmark.count("<details>") == 6
    assert "<details open" not in benchmark
    assert "Point2Pose" not in benchmark
    assert "upstream" not in (benchmark + page).lower()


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


def test_handoff_demo_and_pouring_replay() -> None:
    demo = ROOT / "docs" / "demo"
    handoff = (demo / "index.html").read_text()
    assert 'data-pick="A"' in handoff and 'data-pick="B"' in handoff
    assert 'href="../benchmarks/sira-retarget.json"' in handoff
    assert 'href="replay.html"' in handoff
    replay = (demo / "replay.html").read_text()
    assert 'id="demo-scene3d"' in replay
    assert "initScene3DViewer" in replay
    assert "cameras_4view_sync.mp4" in replay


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
    """Public pages, dashboard JSON, README, and papers must not leak internal 'ticos' references."""
    public_files = [
        ROOT / "README.md",
        ROOT / "docs" / "index.html",
        ROOT / "docs" / "demo" / "index.html",
        ROOT / "docs" / "demo" / "replay.html",
        ROOT / "docs" / "benchmark" / "index.html",
        ROOT / "docs" / "performance_leaderboard.json",
        ROOT / "docs" / "assets" / "js" / "scene3d-viewer.js",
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
    assert "research@tiwater.com" in (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "research@tiwater.com" in (ROOT / "papers" / "evidencescene" / "main.tex").read_text(encoding="utf-8")
    assert "img.shields.io" not in readme
    assert "camo.githubusercontent.com" not in readme
    for img_src in re.findall(r'<img[^>]+src="([^"]+)"', readme):
        assert not img_src.startswith(("http://", "https://")), f"External image in README: {img_src}"
        assert (ROOT / img_src).is_file(), f"Missing README image: {img_src}"


def test_public_html_pages_have_no_unrendered_latex() -> None:
    """Static GitHub Pages HTML files do not load MathJax/KaTeX and must not contain raw TeX."""
    html_pages = [
        ROOT / "docs" / "index.html",
        ROOT / "docs" / "demo" / "index.html",
        ROOT / "docs" / "demo" / "replay.html",
        ROOT / "docs" / "benchmark" / "index.html",
    ]
    raw_tex_patterns = (
        re.compile(r"\$[^$\n]+\$"),
        re.compile(r"\\(?:mathrm|mathbf|boldsymbol|mathcal|mathbb|text|rightarrow|leftarrow|le|ge|pm|times|land|in|sigma|tau|theta|Delta|pi|nabla|infty|max)\b"),
        re.compile(r"\\[,;:]"),
        re.compile(r"(?:_\{|\^\{)"),
    )
    for path in html_pages:
        text = path.read_text(encoding="utf-8")
        body = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", text, flags=re.S | re.I)
        for pattern in raw_tex_patterns:
            match = pattern.search(body)
            assert match is None, f"Found unrendered LaTeX {match.group(0)!r} in {path}"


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


def test_shared_object_example_binds_the_model_and_both_tasks_to_the_observation():
    import hashlib
    from examples.shared_object import EXAMPLE, replay

    record = json.loads((EXAMPLE / "state.json").read_text())
    capture = EXAMPLE / record["capture"]["input"]
    assert hashlib.sha256(capture.read_bytes()).hexdigest() == record["capture"]["sha256"]
    snapshot, entity = record["snapshot"], record["entity"]
    mesh = (EXAMPLE / "model.obj").read_text().splitlines()
    assert json.loads(mesh[1].removeprefix("# Cursor ")) == snapshot["cursor"]
    assert json.loads(mesh[2].removeprefix("# Geometry ")) == entity["geometry_ref"]
    assert mesh[3] == "# Observation " + entity["observation_id"]
    page = (ROOT / "docs/index.html").read_text()
    assert entity["observation_id"] in page
    assert snapshot["frame_id"] in page
    primitive = entity["measured_primitive"]
    assert f'{2000 * primitive["radius_m"]:.1f} mm diameter' in page
    assert f'{1000 * (primitive["z_max_m"] - primitive["z_min_m"]):.1f} mm observed axial extent' in page

    repeated = replay(capture)
    for task, decision in (("body_grasp", "target_available"), ("handle_grasp", "hold")):
        saved = record["queries"][task]
        check = saved["revalidation"]
        assert saved["assessment"]["cursor"] == check["cursor"] == snapshot["cursor"]
        assert saved["assessment"]["pose_revision"] == entity["entity_revision"]
        assert check["assessment_id"] == saved["assessment"]["assessment_id"]
        expected_point = entity["world_m"] if decision == "target_available" else None
        for result in (check, repeated["queries"][task]["revalidation"]):
            assert result["decision"] == decision and result["scene_point_m"] == expected_point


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
