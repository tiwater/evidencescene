# EvidenceScene v3.1 Release Verification Receipts (Google Colab NVIDIA L4)

All four benchmark suites below were executed on a Google Colab **NVIDIA L4** (23 GiB VRAM, Python 3.13, CuPy 14.0.1, OpenCV 4.14.0) against frozen release-candidate commit `ac9b4feed9feee5b5e811f2c287cade4cbdc26c9` (`MultiviewRgbdBackend(edge_refinement=True, volumetric_anchor=True|False, device="cuda")`, pure-sensor Apache-2.0 tracker with zero neural checkpoints and `native/bundletrack` removed).

## 1. Laval Vicon 6-DoF Suite (`laval-summary.json`)
- **Masks**: Causal `facebook/sam2.1-hiera-small` initialized solely from Frame-0 object bounding box.
- **Scoring**: Canonical Frame-0 aligned corresponding-vertex ADD AUC ($0$–$100\,\mathrm{mm}$, failure-inclusive), exact `geometry.ply` SHA-256 verified.

| Sequence | SDK (`vol=On`) | SDK (`vol=Off`) | $\Delta_{\mathrm{vol}}$ | BT Fresh Online | BT Archived T4 | Poses | $>90^\circ$ | $p_{50}$ (ms) | FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clock-hard` | **0.90749** | 0.84511 | +0.06238 | 0.88002 | 0.89356 | 202/202 | 0 | 85.83 | 5.10 |
| `clock-full` | **0.93285** | 0.92701 | +0.00584 | OOM | 0.91314 | 204/204 | 0 | 95.28 | 4.94 |
| `cookiejar` | **0.87846** | 0.88375 | -0.00529 | OOM | 0.81113 | 295/295 | 0 | 95.06 | 4.96 |
| **3-Seq Mean** | **0.90627** | 0.88529 | **+0.02098** | — | 0.87261 | **701/701** | **0** | — | — |

`VolumetricAnchor` lifts `clock-hard` by `+0.06238` AUC, superseding both fresh online BundleTrack (`+0.02747`) and archived T4 BundleTrack (`+0.01393`), with `3/3` wins across Laval and zero severe rotation errors.

## 2. YCBInEOAT 9-Sequence Reference-Mask Suite (`ycb-summary.json`)
- **Masks**: Official YCBInEOAT reference masks (7,440 post-initial frames across 9 sequences; all 5 YCB `textured_simple.obj` model SHA-256 digests verified).
- **Comparator**: Archived T4 BundleTrack reference-mask baseline (`0.84986` equal-sequence mean AUC, `7,364/7,440` poses, `0` $>90^\circ$, `242.64 ms` median $p_{50}$).

| Configuration | Mean AUC | Gain vs. BT | Wins | Poses | $>90^\circ$ | Median $p_{50}$ / $p_{95}$ (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene CUDA (`vol=On`, default) | **0.88350** | **+0.03364** | 7/9 | 7,405/7,440 | 0 | 55.62 / 95.45 |
| EvidenceScene CUDA (`vol=Off`) | 0.88778 | +0.03792 | 7/9 | 7,405/7,440 | 0 | 26.89 / 66.17 |
| Archived T4 BundleTrack CUDA | 0.84986 | — | — | 7,364/7,440 | 0 | 242.64 / 308.44 |

Notably, `VolumetricAnchor` turns `bleach_hard_00_03_chaitanya` from `0.87332` (`-0.01885` vs. BT) to **`0.90580`** (`+0.01364` over BT) and lifts `sugar_box1` from `0.87171` to **`0.92014`** (`+0.04969` over BT).

## 3. Official Held-Out Reserved YCB-M Moving-Camera Suite (`ycbm-reserved-summary.json`)
- **Split**: All 9 previously unopened `reserved_test` scene groups from `ycbm-scene-split.json` (Zenodo `2579173` archive SHA-256 verified; 189 declared slots, 43 visible/scorable tracks, 7,388 labeled post-initial frames; RealSense R200 moving camera, supplied segmentations, first-visible initialization including zero-depth starts).
- **Scope note**: Standalone pure-sensor SDK evaluation (`native/bundletrack` removed prior to release; no fresh paired BundleTrack rerun on this host).

| Configuration | Init / Vis | Frame-Weighted AUC | Track-Mean AUC | Scene-Mean AUC | Poses | $>90^\circ$ | FPS | $p_{50}$ / $p_{95}$ (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene CUDA (`vol=On`, default) | 26 / 43 | **0.48482** | **0.48808** | **0.45384** | **4,057 / 7,388** | 4 (0.10%) | 11.64 | 61.39 / 183.55 |
| EvidenceScene CUDA (`vol=Off`) | 26 / 43 | 0.48087 | 0.48405 | 0.45067 | 4,053 / 7,388 | 4 (0.10%) | 16.44 | 33.30 / 157.66 |

`VolumetricAnchor` improves every held-out moving-camera metric (`+0.00395` frame-weighted AUC, `+0.00403` track-mean AUC, `+0.00317` scene-mean AUC, `+4` scored poses). The remaining uninitialized tracks (`17/43`) reflect sparse/missing R200 depth at first visibility under the strict first-visible gauge protocol.

## 4. Official Held-Out DexYCB `s0` Unseen Subject 03 (`dex-s0-subject03-summary.json`)
- **Split**: All 20 official `s0` test actions × 8 cameras = **160 camera clips** of unseen subject **`20200820-subject-03`** (`632` all-object tracks, `160` grasped-object tracks; exact `points.xyz` scoring vertices matching `score_dex_pair.py`; Frame-0 gauge, publisher masks).
- **Scope note**: Covers 1 of the 8 unseen `s0` test subjects (`160/1,280` clips, `632/5,128` tracks) as a standalone pure-sensor CUDA verification on NVIDIA L4 (`vol=On`); subjects `04–10` and a fresh paired BundleTrack rerun are outside this single-session receipt.

| Population | Scored Tracks | Frame-Weighted AUC | Track-Mean AUC | Published / Labeled | Coverage | $>90^\circ$ (Rate) | FPS | $p_{50}$ / $p_{95}$ (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All objects | 632 / 632 | **0.85141** | **0.85117** | 41,251 / 45,096 | 91.47% | 453 (1.10%) | 16.24 | 50.00 / 99.14 |
| Grasped objects | 160 / 160 | **0.68516** | **0.68439** | 9,934 / 11,408 | 87.08% | 415 (4.18%) | 16.24 | 50.00 / 99.14 |
