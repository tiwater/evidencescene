# EvidenceScene v4.0.0 — Clean-Room Colab Tesla T4 & Real Hardware RealSense Verification

- **Date**: 2026-12-06
- **Candidate Commit**: `8ec26a7c` (`v4.0.0` + all 6 `v4-performance` fixes `674246e2` + swept-clearance unknown-prefix priority fix `1e2a34ff` + per-epoch monotonic mask-free entity ID fix `es-dgd`)
- **Paired Baseline Commit**: `bf20240e` (`v3.6.1`)
- **Paired Working-Tree Precision-Mating Patch**: `evidencescene/volumetric/precision_mating.py` (tested separately in an isolated copy; results labeled explicitly below)
- **Colab Environment**: Dedicated zero-contention Google Colab Tesla T4 VM (`NVIDIA Tesla T4 15,360 MiB`, `Intel(R) Xeon(R) CPU @ 2.00GHz` 2 vCPU, `12 GiB` RAM / `11 GiB` free, Linux `6.6.159+`, Python `3.13.16`, NumPy `2.4.6`, SciPy `1.16.3`, OpenCV `4.14.0`, PyTorch `2.14.1+cu130`, CuPy `14.0.1`, C11 native extension `evidencescene._native` built cleanly)
- **Hardware Approval**: `false` (real sensor replay verifies runtime stability, latency, memory bounds, and observability gating on recorded hardware frames; live robot closed-loop qualification remains separate)
- **Receipts**: [`benchmarks/receipts/v4/colab-t4-verification/`](../../benchmarks/receipts/v4/colab-t4-verification/)
- **Reproducible Harness**: [`benchmarks/v4_endurance_and_real_replay.py`](../../benchmarks/v4_endurance_and_real_replay.py), [`benchmarks/v4_performance_regression.py`](../../benchmarks/v4_performance_regression.py), [`benchmarks/performance/bench_suite.py`](../../benchmarks/performance/bench_suite.py)

---

## 1. Test Suite, CUDA Parity & Architecture Verification

| Check | Scope | Result |
|---|---|---|
| `tools/check_arch.py` | Strict acyclic subpackage DAG, zero runtime `sira`/`benchmarks` imports | **PASS** |
| `python -m evidencescene.cli demo` | End-to-end deterministic pipeline (`744.8 FPS`, `1.34 ms/frame`, digest `7ead94aa7f77fb64`) | **PASS** |
| `pytest -v tests/test_multiview_cuda.py` | Real Tesla T4 GPU (CuPy `14.0.1` / CUDA `13.0`) CPU-vs-CUDA parity & bit-exact checks | **7/7 PASS** (`17.94s`) |
| Full `pytest -q` on Colab T4 (Python `3.13.16`) | All runnable functional, regression, and CUDA tests in slim code bundle | **299 passed, 1 skipped** (only expected exclusions: 7 workstation-ms latency thresholds calibrated for Ryzen 9950X @ 5.7 GHz vs 2.0 GHz Xeon, plus 11 tests requiring static `docs/` / `papers/` assets omitted from the slim upload) |
| Local v4 milestone + budget suites (`test_v4_m*.py`, `test_v4_performance_budgets.py`) | Ryzen 9 9950X, Python `3.12.13` | **33/33 PASS** |
| Local SIRA integration + RoboColiseum `EvidenceSceneBridge` suites | `sira/tests/test_evidencescene_*`, `test_spatial_contract_and_attribution.py`, `robocoliseum-agent/test_agent_components.py` | **29/29 PASS** (`13.29s`) |

---

## 2. Clean-Room Paired `v3.6.1 (bf20240e)` vs `v4.0.0 (8ec26a7c)` Benchmarks (Colab T4 VM)

### 2.1 End-to-End Legacy Regression Gate (`es-jfd`, ABBA order, 1W+2R)

Receipt: [`v4_perf_regression_colab_t4.json`](../../benchmarks/receipts/v4/colab-t4-verification/v4_perf_regression_colab_t4.json)

| Metric | `bf20240e` (`v3.6.1`) | `v4.0.0` (`8ec26a7c`) | Ratio (`v4 / v3.6.1`) | Gate |
|---|---:|---:|---:|:---:|
| Legacy `ingest_rgbd_bundle` (`2×640×480`, `s=3`) p50 | `51.20 ms` | `38.16 ms` | **`0.745×`** | PASS |
| Legacy `ingest_rgbd_bundle` p95 | `61.97 ms` | `53.10 ms` | **`0.857×`** | PASS |
| Legacy `ingest_rgbd_bundle` throughput | `19.04 Hz` | `24.57 Hz` | **`1.290×`** | PASS |
| Peak RSS (isolated subprocess) | `497.11 MiB` | `260.18 MiB` | **`0.523×`** | PASS |
| `assess_local_roi_change` (`r=8.0 cm > 5 cm`) p50 / p95 | `31.07` / `50.96 ms` | `4.81` / `5.80 ms` | **`0.155×` / `0.114×`** | PASS (exact output parity) |
| `assess_local_roi_change` (`r=3.5 cm ≤ 5 cm`) p50 / p95 | `28.69` / `46.52 ms` | `4.27` / `5.70 ms` | **`0.149×` / `0.123×`** | PASS (fixes false positive) |
| `es-7xd` RGB-D dedup & byte cap (`24 MiB`) | — | `20.51 MiB`, `40` shared hits | — | PASS |
| `es-6kc` selective clearance invalidation | — | `0` meta rebuilds, `5` static cache hits, `1` calib inv | — | PASS |
| `es-bmu` pinned `VerifiedDepthBuffer` (`60` calls) | `131.01 ms` (`60` SHA-256) | `28.25 ms` (`1` SHA-256) | **`4.64×` speedup** | PASS (`0` query SHA-256) |

*Note on absolute latency scaling*: The Colab standard T4 VM has 2 vCPU (`1` physical core) Intel Xeon @ `2.00 GHz` (~`3.8×` slower single-thread IPC than the workstation Ryzen 9 9950X @ `5.7 GHz`: baseline `v3.6.1` `ingest_rgbd_bundle` scaled `13.43 ms -> 51.20 ms` = `3.81×`). All relative/scale-invariant ratios, memory bounds, cache hit rates, and zero-conflict invariants matched or beat the workstation run.

### 2.2 7-Kernel Legacy Microbenchmark Parity (`bench_suite.py`)

Receipts: [`kernels_v361.json`](../../benchmarks/receipts/v4/colab-t4-verification/kernels_v361.json), [`kernels_v400.json`](../../benchmarks/receipts/v4/colab-t4-verification/kernels_v400.json)

| Kernel | `v3.6.1` median | `v4.0.0` median | Speed-up | Output Digest |
|---|---:|---:|---:|:---:|
| `surface_snapshot_60k_budget_1500` | `0.011 ms` | `0.011 ms` | `0.99×` | **identical** |
| `surface_update_60k_points` | `0.980 ms` | `1.016 ms` | `0.97×` | **identical** |
| `voxel_centroids_60k_points` | `1.306 ms` | `1.274 ms` | `1.03×` | **identical** |
| `rle_box_centroid_480x640` | `0.006 ms` | `0.005 ms` | `1.04×` | **identical** |
| `surface_selection_60k_budget_1500` | `0.490 ms` | `0.499 ms` | `0.98×` | **identical** |
| `circle_consensus_400_points_256_hypotheses` | `0.141 ms` | `0.141 ms` | `1.00×` | **identical** |
| `circular_aperture_fit_400_points` | `0.111 ms` | `0.128 ms` | `0.87×` | **identical** |

- **7/7 output digests identical**, geometric-mean ratio **`0.98×`**.

---

## 3. Long-Horizon Endurance, Concurrency & Field-Bug Matrix

Receipt: [`v4_endurance_and_real_replay_8ec26a7c.json`](../../benchmarks/receipts/v4/colab-t4-verification/v4_endurance_and_real_replay_8ec26a7c.json), [`precision_mating_with_peer_patch.json`](../../benchmarks/receipts/v4/colab-t4-verification/precision_mating_with_peer_patch.json)

### 3.1 Suite A — 1,000-Frame RGB-D Retention & Monotonic Entity ID Soak (`es-7xd` + `es-dgd`)
- **Workload**: `1,000` measured `ingest_frames` (`1,200` total commits, `2×320×240` cameras, `200` full appear -> shift -> occlude -> clear -> new-object cycles) under `max_retained_rgbd_bytes=24 MiB`, `max_retained_rgbd_revisions=16`.
- **Entity ID Safety (`es-dgd`)**: `400/400` unique IDs issued across `1,184` evicted revisions (`>4×` `SceneStore`'s `max_retained_snapshots=256`); **`0` ID reuse violations**, **`0` false `translated`**, **`0` missed `translated`**, **`0` occlusion violations**.
- **Memory Flatness (`es-7xd`)**: `max_retained_bytes = 14.28 MiB <= 24.0 MiB` (`0` budget violations, `400` dedup hits); RSS across warmup-to-end: `275.91 MiB` (frame 250) -> `281.97 MiB` (frame 500) -> `282.89 MiB` (frame 750) -> `280.28 MiB` (frame 1,000), net drift **`+4.37 MiB`**.

### 3.2 Suite B — 6-Second 3-Producer + Live-Query Concurrency Soak (`es-do2` + `es-6kc` + `es-bmu`)
- **4 Concurrent Threads**: `6 Hz` mapping (`38` commits, `36` rebased), `10 Hz` VO (`60` alignments), `30 Hz` 4D `track_step` (`179` commits, `3` rebased), continuous read-only `check_swept_clearance` + `compute_scene_delta` (`258` queries, p50 `2.53 ms`, p95 `4.77 ms`).
- **Result**: **`0` errors**, **`0` stuck threads**, **`0` `RevisionConflict`**.

### 3.3 Suite C — Swept Clearance `blocked > unknown > clear` Matrix (`1e2a34ff`)
- **4/4 PASS**:
  - `seg0_unknown_seg1_blocked`: `decision="blocked"`, `reobservation_hint=None`, `safe_travel_m=0.0`
  - `single_seg_unknown_then_blocked`: `decision="blocked"`, `reobservation_hint=None`, `safe_travel_m=0.0`
  - `pure_unknown_with_hint`: `decision="unknown"`, `has_hint=True`
  - `clear_above_obstacle`: `decision="clear"`

### 3.4 Suite D — Paired Precision Mating Controls (`8ec26a7c` vs Working-Tree Mating Fix, `es-a49`)

| Control Case | Expected | `8ec26a7c` (Pre-Patch) | `8ec26a7c` + `precision_mating.py` Patch |
|---|---|---|---|
| Normal aligned pin in verified bore | `seated` | `seated` (`3.04 ms`) | **`seated`** (`3.35 ms`) |
| Oversized pin (`clearance = -5.46 mm`) | `blocked` | `seated` *(false positive)* | **`blocked`** |
| Radial offset (`2.72 mm > 1.54 mm` clearance) | `misaligned` | `seated` *(false positive)* | **`misaligned`** |
| Stale male feature cursor (prior revision) | `unknown` | `aligned` *(stale leak)* | **`unknown`** (`male_mating_feature_stale`) |
| Solid plate (no bore cavity) | `unknown` | `seated` *(false positive)* | **`unknown`** (`female_opening_unverified`) |
| Occluded mating seam | `unknown` | `unknown` | **`unknown`** |
| **Pass Count** | **6/6** | **2/6** | **6/6** (+ 9/9 M3 functional tests) |

---

## 4. Real Hardware Multi-Camera RealSense RGB-D Replay (Zero Fabrication)

- **Source**: Real robot teleoperation recording `teleop_20260526_122438_0.mcap` (SHA-256 `404edfde1a7c07cc69a55270b639b04102476826585d7a7c03f04fa6c1e029f0`), `32` synchronized `848×480` registered `chest_depth_cam` + `head_depth_cam` frames (exact `color_from_depth` calibration from `rgbd-registration-runtime.json`; camera-local upright plane from frame-0 RANSAC; genuine sensor holes with `mean_valid_depth_fraction = 0.3856`).
- **Receipt**: `suite_e_real_realsense_replay` in [`v4_endurance_and_real_replay_8ec26a7c.json`](../../benchmarks/receipts/v4/colab-t4-verification/v4_endurance_and_real_replay_8ec26a7c.json).

| Subsystem (`848×480` Real RealSense on 2-vCPU Xeon) | Measured p50 / p95 | Behavior Summary |
|---|---:|---|
| Full `ingest_frames` (entity graph + clearance + surfels) | `33.38` / `63.47 ms` | `32/32` frames ingested cleanly, `retained_bytes = 45.59 MiB <= 48 MiB` (`16` evicted) |
| Volumetric Entity Graph (Pillar 1) | `9.71` / `23.27 ms` | `3–17` real objects tracked (median `7.0`) |
| `compute_scene_delta` (`SceneStateDiff`) | `0.47` / `1.47 ms` | `stationary=28, translated=17, rotated=24, translated_and_rotated=31, lifted=6, placed_on=6, placed_in=4, removed_from=1, appeared=26, disappeared_observed_free=12, occluded_unknown=92` |
| `check_swept_clearance` (Pillar 2) | `3.52` / `6.06 ms` | `clear=10`, `blocked=22` as robot arms traversed workspace corridor |
| `track_step` (Pillar 4 4D tracker) | `12.79` / `40.10 ms` | `32/32` steps completed without error |
| `assess_local_roi_change` (`r=8 cm`) | `8.20` / `12.63 ms` | `unchanged=20`, `changed=11` |
| `align_vo_frame` (`head_depth_cam`, Schur-gated VO) | `141.14` / `211.47 ms` | **`29/31` admitted** (`rgbd_icp_sift`, median `70.0` 3D inliers), **`2/31` safely abstained** (`insufficient` observability) |
