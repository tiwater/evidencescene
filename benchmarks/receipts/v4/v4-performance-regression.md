# EvidenceScene v4.0.0 Performance Budgets & Paired v3.6.1 Regression Gate

## Hardware & Environment

- **Host**: `pvg1` (Linux-7.3.4-arch1-2-x86_64-with-glibc2.44)
- **CPU**: `AMD Ryzen 9 9950X 16-Core Processor` (32 logical cores)
- **Runtime**: Python `3.12.13`, NumPy `2.5.5` (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`)
- **Paired Baseline vs Candidate**: `bf20240e` (`v3.6.1`) vs `ef35d916` (`v4.0.0` + performance fixes), order `ABBA (bf20240e, v4, v4, bf20240e)`

## Pre-Agreed Regression & Budget Thresholds

| Gate ID | Metric | Agreed Threshold | Measured Result | Status |
|---|---|---:|---:|:---:|
| `es-jfd` | Legacy `ingest_rgbd_bundle` (1W+2R) p50 / p95 ratio | ≤ 1.10× / ≤ 1.15× | `0.73×` / `0.838×` | PASS |
| `es-jfd` | Peak RSS ratio (`v4` / `v3.6.1`) | ≤ 1.15× | `0.5004×` (`237.586` vs `474.768` MiB) | PASS |
| `es-jfd` | `assess_local_roi_change` > 5 cm (`r=8 cm`) p50 / p95 | ≤ 1.10× / ≤ 1.15× | `1.3591` / `1.7134` ms (`0.1622×` / `0.1711×`) | PASS |
| `es-jfd` | `assess_local_roi_change` ≤ 5 cm (`r=3.5 cm`) p50 / p95 | ≤ 1.25× (or +0.4 ms) | `0.9984` / `1.2988` ms (`0.1301×`) | PASS |
| `es-7xd` | RGB-D byte budget, dedup sharing & 2.0 s window | ≤ 24 MiB, 0 extra bytes on dup | `20.51` MiB, `40` shared hits | PASS |
| `es-ba2` | 16-obj entity graph `320×240` / `640×480` p50 / p95 | ≤ 6.0 / ≤ 15.0 ms | `4.386`/`5.1671` ms ; `4.4431`/`5.2132` ms | PASS |
| `es-ba2` | 16-obj `compute_scene_delta` p50 / p95 | ≤ 0.8 / ≤ 2.0 ms | `0.4867`/`0.5469` ms ; `0.5066`/`0.6016` ms | PASS |
| `es-6kc` | Selective clearance invalidation & incremental RGB-D p50 | 0 meta rebuilds, p50 ≤ 3.0 ms | `0` meta rebuilds, `5` reuses, p50 `1.9089` ms | PASS |
| `es-bmu` | 20-wp 0.6 m 10 mm swept clearance (clear / occluded) | p50 ≤ 2.0 / p95 ≤ 5.0 ms, 0 query SHA-256 | clear `0.6754`/`0.7819` ms ; occ `0.7929`/`0.887` ms (`0` SHA-256) | PASS |
| `es-do2` | Concurrent mapping + VO + `track_step` (2 cams, 4 objs) | p50 ≤ 4.0 / p95 ≤ 9.0 ms | `3.0493` / `5.2852` ms (`0` conflicts, `0` rebases) | PASS |

## 1. Paired Legacy Regression Gate (`es-jfd`: `bf20240e` vs `v4.0.0`)

| Metric | `bf20240e` (`v3.6.1`) | `v4.0.0` (Legacy Entry) | Ratio (`v4 / v3.6.1`) |
|---|---:|---:|---:|
| Legacy `ingest_rgbd_bundle` (2×640×480, s=3, 1W+2R) p50 | 13.4315 ms | 9.8044 ms | 0.73× |
| Legacy `ingest_rgbd_bundle` (1W+2R) p95 | 17.0205 ms | 14.2637 ms | 0.838× |
| Legacy `ingest_rgbd_bundle` throughput | 69.31 Hz | 92.25 Hz | 1.331× |
| Peak RSS (isolated subprocess) | 474.768 MiB | 237.586 MiB | 0.5004× |
| `assess_local_roi_change` (`r=8.0 cm > 5 cm`) p50 / p95 | 8.3804 / 10.0132 ms | 1.3591 / 1.7134 ms | 0.1622× / 0.1711× |
| `assess_local_roi_change` (`r=3.5 cm ≤ 5 cm`) p50 / p95 | 7.6754 / 9.5891 ms | 0.9984 / 1.2988 ms | 0.1301× / 0.1354× |

- **Output Parity**: `surfels_equal=True` (`total=4200`, `corroborated=4200`), `roi_gt_5cm` same/changed identical (`True` / `True`).
- **Intentional Bimodal Improvement (≤ 5 cm ROI on 4 mm thin rod under 4 cm background shift)**: `bf20240e` reported `changed` (false positive from shifting background), whereas `v4.0.0` cleanly isolates the foreground and reports `unchanged`.

## 2. Opt-In v4 Feature Budgets & Overhead

### `es-7xd` — RGB-D History Byte Budget, Deduplication & Time Window
- Policy: `max_retained_rgbd_revisions=32`, `max_retained_rgbd_bytes=24 MiB` (default `96 MiB`), `max_retained_rgbd_window_ns=2.0 s`, compact `float32` depth + reference-counted read-only buffer deduplication.
- Repeated identical observations (20 writes): `unique_buffers=2`, `shared_observation_hits=40` (0 extra bytes charged).
- Mixed-rate novel stream (50 writes): `retained_bytes=20.51 MiB <= 24.00 MiB`, `retained_window_ns=0.132 s <= 2.000 s`, `evicted_revisions=66` (`bytes=66`, `window=0`, `count=0`).
- Slow reader snapshot immutable & consistent: `True`; evicted cursor ROI returns `unavailable` (`evicted_rgbd_views_for_cursor`); retained cursor ROI returns `changed`.

### `es-ba2` — 16-Object Volumetric Entity Graph & SceneStateDiff

| Workload | Input Points | FG Points | Entities | First-Build Graph p50/p95 | Steady Graph p50/p95 | Post-Occ Rebuild Graph p50/p95 | Total `ingest_frames` Steady p50/p95 | `compute_scene_delta` p50/p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `320x240_s2` (2 cams) | 25189 | 1643 | 16 | 4.5194 / 8.2134 ms | 4.3495 / 4.9501 ms | 4.5025 / 5.047 ms | 11.8975 / 22.0193 ms | 0.4867 / 0.5469 ms |
| `640x480_s3` (2 cams) | 25163 | 1637 | 16 | 4.385 / 5.1245 ms | 4.4751 / 5.1214 ms | 4.4257 / 5.5611 ms | 15.1483 / 26.7202 ms | 0.5066 / 0.6016 ms |

### `es-6kc` — Selective Clearance-Field Cache Invalidation & Versioned Snapshots
- 10 consecutive pure-metadata commits: `0` rebuilds (exact field version `1` reused).
- 5 identical static RGB-D commits: `0` rebuilds, `5` cache hits.
- Dynamic refresh & historical cursor reads: after removal=`clear`, old cursor=`blocked`, after re-entry=`blocked`, mid cursor=`clear`, after calibration change=`clear` (`calibration_invalidations=1`).
- Incremental RGB-D update (`320×240`): p50=`1.9089 ms`, p95=`2.2124 ms` (target p50 ≤ 3.0 ms).

### `es-bmu` — Immutable Verified Depth Buffer & Swept Query Budgets
- 640×480 × 60 calls `free_space_at_points`: unpinned `18.664 ms` (`60` SHA-256) vs pinned `VerifiedDepthBuffer` `4.038 ms` (`1` SHA-256) -> **`4.62×` speedup**, tamper still caught=`True`.
- 20-waypoint, 0.6 m, 10 mm step swept clearance (`640×480` dual-cam, `0` SHA-256 during queries):
  - Clear path: p50=`0.6754 ms`, p95=`0.7819 ms` (target ≤ 2.0 / 5.0 ms).
  - Occluded blind-pocket path: decision=`unknown`, p50=`0.7929 ms`, p95=`0.887 ms` (target ≤ 2.0 / 5.0 ms).

### `es-do2` — Concurrent Mapping + Schur VO + Fast `track_step` Tail Latency
- Producer cadences: `track_step` (with intruder detection & atomic commit) 30 Hz, background `ingest_frames` (entity graph + clearance) ~6 Hz, background Schur VO ~10 Hz on 2×`320×240` cameras, 4 tracked objects.
- Lock policy: `_mapping_lock < _vo_lock < _tracking_lock < _lock (commit-only)`; `non-blocking rebase onto latest SceneStore cursor when expected_cursor is None; strict OCC RevisionConflict when expected_cursor is supplied`.
- Fast `track_step` observation-to-publish latency: **p50=`3.0493 ms`, p95=`5.2852 ms`** (max `10.8428 ms`, target ≤ 4.0 / 9.0 ms).
- Concurrent mapping p50/p95: `27.2452` / `38.874 ms` (10 ticks); concurrent VO p50/p95: `7.1181` / `10.8332 ms` (15 ticks).
- Counters: `track_commits=60`, `mapping_commits=11`, `track_rebased=0`, `mapping_rebased=8`, `revision_conflicts=0`, `stale_dropped=0`, `intruder_detected=True`.

