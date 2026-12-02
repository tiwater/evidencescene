# EvidenceScene v3.1.0 Release Notes

**Release Date:** 2026-12-03

`evidencescene v3.1.0` completes the transition to a **100% Apache-2.0, zero-checkpoint pure-sensor RGB-D 6-DoF pose tracking and revisioned spatial state runtime**:

- Unifies the shared spatial state runtime (`EvidenceSceneRuntime`, `SceneStore`, revisioned pose/geometry/selection dependency checks) with the pure-sensor CPU/CUDA multiview RGB-D pose tracker (`MultiviewRgbdBackend`).
- Adds a dual CPU/CUDA cuBLAS-free **$72^3$ object-frame Lab+TSDF `VolumetricAnchor`** (`evidencescene/tracking/_volumetric_anchor.py`) that lifts **Laval `clock-hard` by `+0.06238` AUC** to **`0.90749`**, superseding both fresh online BundleTrack (`0.88002`) and archived T4 BundleTrack (`0.89356`), and winning all **3/3 Laval Vicon sequences** (`0.90627` mean vs. `0.87261`, `701/701` poses, `0` errors $>90^\circ$).
- Completely removes non-commercial `native/bundletrack/` and `evidencescene/tracking/pinned_bundletrack_runner.py` (`-20,185` lines) so the entire shipped repository and package are cleanly Apache-2.0 licensed.
- Verifies all four public benchmark tiers on **Google Colab NVIDIA L4** at frozen commit `ac9b4fee` (archived in [`benchmarks/receipts/v3.1-colab-l4/`](benchmarks/receipts/v3.1-colab-l4/README.md)) and updates the manuscript ([`papers/evidencescene/evidencescene.pdf`](papers/evidencescene/evidencescene.pdf)).

## What's New

### 1. Pure-Sensor `MultiviewRgbdBackend` with Dual CPU/CUDA `VolumetricAnchor`
- **Coupled 3D surface-normal ICP + Sparse Flow + Edge Refinement + Volumetric Anchor**: `evidencescene/tracking/_volumetric_anchor.py` maintains an incremental $72^3$ object-frame TSDF and Lab luminance/chrominance field with across-view variance weighting, tangential gradient projection, Schur-complemented per-frame bias removal, and up to 3 early-exit Gauss–Newton iterations.
- **Zero `libcublas` / Neural Checkpoint Dependency**: All CuPy matrix reductions avoid cuBLAS (`@`), enabling clean CUDA execution across CUDA 12/13 environments without extra external libraries or model weights.
- **OpenCV 4.x / 5.x Portability**: Masks are explicitly normalized to contiguous `uint8` before `cv2.erode` (`ac9b4fee`).
- **Revision-Aware Flow Poses & Pure-Sensor Initialization**: Merges `v3.1/es-6bo`, `v3.1/es-6bo-pure-sensor`, and `experiment/revisable-flow-poses` (sparse R200 initialization bridging, background scene-motion linking, exterior-corroborated grasp reacquisition, and revocable/rebasable retained flow poses).

### 2. Commercial-License Cleanliness (Removal of `native/bundletrack`)
- Removed `native/bundletrack/`, `evidencescene/tracking/pinned_bundletrack_runner.py`, and `tests/test_pinned_bundletrack_guard.py`.
- Removed `PinnedBundleTrackRunner` from `evidencescene.tracking.__all__`.

### 3. Shared Spatial State Runtime ("One Spatial State, Two Interfaces")
- Ships `EvidenceSceneRuntime`, `SceneStore`, `SceneSnapshot`, `ObjectSurface`, and dependency revalidation (`evidencescene.spatial_state`, `evidencescene.spatial_runtime`) binding entity poses, measured surfaces, semantic inventory, and operator selections to monotonic scene revisions.

### 4. Colab Verification Harness & Paper Updates
- Added resumable Colab release suite and gate/table renderer under `benchmarks/replacements/dense-rgbd-odometry/` (`eval_laval_release_candidate.py`, `run_colab_release_suite.py`, `render_v31_paper_tables.py`) and `benchmarks/colab/release_v31_verification.ipynb`.
- Updated `papers/evidencescene/main.tex` with Tables `tab:v31-laval` and `tab:v31-colab-suites` and recompiled `papers/evidencescene/evidencescene.pdf` and `docs/assets/papers/evidencescene.pdf`.

## Verified Benchmark Scorecard (Google Colab NVIDIA L4, Commit `ac9b4fee`)

| Suite | Scope / Mask Source | `Vol. On` (Default) | `Vol. Off` | Comparator / Notes | Poses / Denom. | $>90^\circ$ | $p_{50}$ (ms) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| **Laval `clock-hard`** | Causal Frame-0-box SAM 2.1 | **0.90749** | 0.84511 | BT Online `0.88002` / BT T4 `0.89356` | 202 / 202 | 0 | 85.83 |
| **Laval `clock-full`** | Causal Frame-0-box SAM 2.1 | **0.93285** | 0.92701 | BT T4 `0.91314` | 204 / 204 | 0 | 95.28 |
| **Laval `cookiejar`** | Causal Frame-0-box SAM 2.1 | **0.87846** | 0.88375 | BT T4 `0.81113` | 295 / 295 | 0 | 95.06 |
| **Laval 3-Seq Mean** | 3/3 wins vs. BundleTrack | **0.90627** | 0.88529 | BT T4 `0.87261` (`+0.03366`) | 701 / 701 | 0 | — |
| **YCBInEOAT (9/9)** | Reference masks (7/9 wins) | **0.88350** | 0.88778 | BT T4 `0.84986` (`+0.03364`) | 7,405 / 7,440 | 0 | 55.62 |
| **Reserved YCB-M (9/9)** | Official unseen `reserved_test` (43 vis / 26 init) | **0.48482** fw / **0.48808** trk | 0.48087 fw / 0.48405 trk | Standalone pure-sensor L4 | 4,057 / 7,388 | 4 (0.10%) | 61.39 |
| **DexYCB `s0` Subj. 03** | Official unseen `s0` (20 actions × 8 cams = 160 clips, `points.xyz`) | **0.85141** all / **0.68516** grasped | — | 632/632 all, 160/160 grasped (standalone L4; subjects 04–10 outside this receipt) | 41,251 / 45,096 | 453 (1.10%) | 50.00 |

## Verification
- `python3 tools/check_arch.py` — **OK** (strict layered DAG preserved).
- `CUPY_CACHE_DIR=/tmp/cupy-cache pytest -q` — **219 passed, 1 skipped** (local) and `tests/test_volumetric_anchor.py` + `tests/test_multiview_cuda.py` **9 passed** on Colab NVIDIA L4.
- `tectonic main.tex` — clean standalone PDF build (`papers/evidencescene/evidencescene.pdf` and `docs/assets/papers/evidencescene.pdf` SHA-256 matched).
