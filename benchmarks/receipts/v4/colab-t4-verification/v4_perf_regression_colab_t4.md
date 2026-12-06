# EvidenceScene v4.0.0 Performance Budgets & Paired v3.6.1 Regression Gate

## Hardware & Environment

- **Host**: `dc96e55d796d` (Linux-6.6.159+-x86_64-with-glibc2.39)
- **CPU**: `Intel(R) Xeon(R) CPU @ 2.00GHz` (2 logical cores)
- **Runtime**: Python `3.13.16`, NumPy `2.4.6` (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`)
- **Paired Baseline vs Candidate**: `bf20240e` (`v3.6.1`) vs `499c43e` (`v4.0.0` + performance fixes), order `ABBA (bf20240e, v4, v4, bf20240e)`

## Pre-Agreed Regression & Budget Thresholds

| Gate ID | Metric | Agreed Threshold | Measured Result | Status |
|---|---|---:|---:|:---:|
| `es-jfd` | Legacy `ingest_rgbd_bundle` (1W+2R) p50 / p95 ratio | ≤ 1.10× / ≤ 1.15× | `0.7452×` / `0.8568×` | PASS |
| `es-jfd` | Peak RSS ratio (`v4` / `v3.6.1`) | ≤ 1.15× | `0.5234×` (`260.176` vs `497.107` MiB) | PASS |
| `es-jfd` | `assess_local_roi_change` > 5 cm (`r=8 cm`) p50 / p95 | ≤ 1.10× / ≤ 1.15× | `4.8125` / `5.8022` ms (`0.1549×` / `0.1138×`) | PASS |
| `es-jfd` | `assess_local_roi_change` ≤ 5 cm (`r=3.5 cm`) p50 / p95 | ≤ 1.25× (or +0.4 ms) | `4.2716` / `5.6999` ms (`0.1489×`) | PASS |
| `es-7xd` | RGB-D byte budget, dedup sharing & 2.0 s window | ≤ 24 MiB, 0 extra bytes on dup | `20.51` MiB, `40` shared hits | PASS |
| `es-ba2` | 16-obj entity graph `320×240` / `640×480` p50 / p95 | ≤ 6.0 / ≤ 15.0 ms | `17.9554`/`21.5575` ms ; `17.9307`/`30.9331` ms | FAIL |
| `es-ba2` | 16-obj `compute_scene_delta` p50 / p95 | ≤ 0.8 / ≤ 2.0 ms | `1.8084`/`2.0639` ms ; `1.9212`/`3.4564` ms | FAIL |
| `es-6kc` | Selective clearance invalidation & incremental RGB-D p50 | 0 meta rebuilds, p50 ≤ 3.0 ms | `0` meta rebuilds, `5` reuses, p50 `6.4712` ms | FAIL |
| `es-bmu` | 20-wp 0.6 m 10 mm swept clearance (clear / occluded) | p50 ≤ 2.0 / p95 ≤ 5.0 ms, 0 query SHA-256 | clear `3.6238`/`3.998` ms ; occ `4.2342`/`4.7971` ms (`0` SHA-256) | FAIL |
| `es-do2` | Concurrent mapping + VO + `track_step` (2 cams, 4 objs) | p50 ≤ 4.0 / p95 ≤ 9.0 ms | `19.1051` / `42.1551` ms (`0` conflicts, `6` rebases) | FAIL |

## 1. Paired Legacy Regression Gate (`es-jfd`: `bf20240e` vs `v4.0.0`)

| Metric | `bf20240e` (`v3.6.1`) | `v4.0.0` (Legacy Entry) | Ratio (`v4 / v3.6.1`) |
|---|---:|---:|---:|
| Legacy `ingest_rgbd_bundle` (2×640×480, s=3, 1W+2R) p50 | 51.1997 ms | 38.1552 ms | 0.7452× |
| Legacy `ingest_rgbd_bundle` (1W+2R) p95 | 61.9749 ms | 53.0982 ms | 0.8568× |
| Legacy `ingest_rgbd_bundle` throughput | 19.04 Hz | 24.57 Hz | 1.29× |
| Peak RSS (isolated subprocess) | 497.107 MiB | 260.176 MiB | 0.5234× |
| `assess_local_roi_change` (`r=8.0 cm > 5 cm`) p50 / p95 | 31.0696 / 50.9642 ms | 4.8125 / 5.8022 ms | 0.1549× / 0.1138× |
| `assess_local_roi_change` (`r=3.5 cm ≤ 5 cm`) p50 / p95 | 28.6948 / 46.5217 ms | 4.2716 / 5.6999 ms | 0.1489× / 0.1225× |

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
| `320x240_s2` (2 cams) | 25189 | 1643 | 16 | 18.4574 / 22.3854 ms | 17.0418 / 19.4917 ms | 19.3645 / 22.0819 ms | 36.9207 / 48.3906 ms | 1.8084 / 2.0639 ms |
| `640x480_s3` (2 cams) | 25163 | 1637 | 16 | 25.8013 / 32.978 ms | 17.6676 / 30.2479 ms | 17.8095 / 21.3571 ms | 47.4707 / 77.3968 ms | 1.9212 / 3.4564 ms |

### `es-6kc` — Selective Clearance-Field Cache Invalidation & Versioned Snapshots
- 10 consecutive pure-metadata commits: `0` rebuilds (exact field version `1` reused).
- 5 identical static RGB-D commits: `0` rebuilds, `5` cache hits.
- Dynamic refresh & historical cursor reads: after removal=`clear`, old cursor=`blocked`, after re-entry=`blocked`, mid cursor=`clear`, after calibration change=`clear` (`calibration_invalidations=1`).
- Incremental RGB-D update (`320×240`): p50=`6.4712 ms`, p95=`6.878 ms` (target p50 ≤ 3.0 ms).

### `es-bmu` — Immutable Verified Depth Buffer & Swept Query Budgets
- 640×480 × 60 calls `free_space_at_points`: unpinned `131.008 ms` (`60` SHA-256) vs pinned `VerifiedDepthBuffer` `28.247 ms` (`1` SHA-256) -> **`4.64×` speedup**, tamper still caught=`True`.
- 20-waypoint, 0.6 m, 10 mm step swept clearance (`640×480` dual-cam, `0` SHA-256 during queries):
  - Clear path: p50=`3.6238 ms`, p95=`3.998 ms` (target ≤ 2.0 / 5.0 ms).
  - Occluded blind-pocket path: decision=`unknown`, p50=`4.2342 ms`, p95=`4.7971 ms` (target ≤ 2.0 / 5.0 ms).

### `es-do2` — Concurrent Mapping + Schur VO + Fast `track_step` Tail Latency
- Producer cadences: `track_step` (with intruder detection & atomic commit) 30 Hz, background `ingest_frames` (entity graph + clearance) ~6 Hz, background Schur VO ~10 Hz on 2×`320×240` cameras, 4 tracked objects.
- Lock policy: `_mapping_lock < _vo_lock < _tracking_lock < _lock (commit-only)`; `non-blocking rebase onto latest SceneStore cursor when expected_cursor is None; strict OCC RevisionConflict when expected_cursor is supplied`.
- Fast `track_step` observation-to-publish latency: **p50=`19.1051 ms`, p95=`42.1551 ms`** (max `43.2751 ms`, target ≤ 4.0 / 9.0 ms).
- Concurrent mapping p50/p95: `148.1459` / `174.5142 ms` (9 ticks); concurrent VO p50/p95: `46.9966` / `87.6708 ms` (19 ticks).
- Counters: `track_commits=60`, `mapping_commits=10`, `track_rebased=6`, `mapping_rebased=9`, `revision_conflicts=0`, `stale_dropped=0`, `intruder_detected=True`.

