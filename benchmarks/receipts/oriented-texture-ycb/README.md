# Oriented texture tracking on YCBInEOAT

One opt-in configuration ran on all nine complete reference-mask recordings. It uses up to four earlier RGB-D views within 0.45 radians, aligns interior texture edges whose projected gradient polarity agrees within 45 degrees, and omits volumetric fusion. Keyframe points and tangent directions are recorded in the initial gauge. Each update sees only present and past sensor data. The SDK default uses mixed edges and a volumetric anchor. [Tracking implementation](https://github.com/tiwater/evidencescene/commit/471732d60629d7ca1c49f154f114aae47f05b225)

| Recording | SDK default AUC | Oriented AUC | BundleTrack AUC | Oriented poses / scored | SDK default p95 ms | Oriented p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cracker_box_reorient | 0.9173 | 0.9452 | 0.9384 | 374 / 374 | 29.4–29.8 | 23.1–24.2 |
| cracker_box_yalehand0 | 0.8212 | 0.8587 | 0.7191 | 1,295 / 1,326 | 51.1–51.4 | 43.9–44.7 |
| mustard0 | 0.9299 | 0.9111 | 0.9138 | 736 / 736 | 28.8–32.3 | 23.6–24.2 |
| mustard_easy_00_02 | 0.9229 | 0.9331 | 0.9091 | 688 / 688 | 24.1–28.1 | 17.7–20.4 |
| bleach0 | 0.8389 | 0.7759 | 0.6996 | 658 / 662 | 26.1–26.1 | 18.0–19.9 |
| bleach_hard_00_03_chaitanya | 0.8990 | 0.8736 | 0.8922 | 440 / 440 | 28.8–30.9 | 19.6–21.0 |
| sugar_box1 | 0.9234 | 0.9273 | 0.8705 | 906 / 906 | 25.8–25.8 | 19.9–21.0 |
| sugar_box_yalehand0 | 0.8507 | 0.9140 | 0.8462 | 1,001 / 1,001 | 25.0–25.5 | 19.7–19.8 |
| tomato_soup_can_yalehand0 | 0.8747 | 0.8996 | 0.8599 | 1,307 / 1,307 | 46.6–52.5 | 38.4–40.2 |

The sequence means are **0.8932** for oriented edges, **0.8864** for the default SDK and **0.8499** for BundleTrack. The default scored higher than BundleTrack on 8/9 recordings. The oriented tracker scored higher on 7/9 recordings (+5.1% relative mean AUC). Against the default SDK, oriented edges improved 6/9 recordings. The largest decrease was on `bleach0` (0.8389 to 0.7759). Corresponding-vertex ADD was at most 10 mm on 4,221/7,440 scored frames with oriented edges, 3,819 with the default and 2,928 with BundleTrack.

## Why the number of wins fell

Oriented texture gained `cracker_box_reorient` and lost `mustard0` and `bleach_hard_00_03_chaitanya` against the archived comparator. We first ran the missing combinations on those two losses and on the largest regression against the SDK default, then completed the same four-way comparison on all nine recordings. All configurations use identical frames, masks, scoring mesh and frame-zero alignment within each recording.

| Recording | Mixed edges + anchor (default) | Mixed edges only | Oriented texture only (rc3 option) | Oriented texture + anchor | Archived BundleTrack |
| --- | ---: | ---: | ---: | ---: | ---: |
| mustard0 | 0.9299 | 0.9252 | 0.9111 | 0.9320 | 0.9138 |
| bleach_hard_00_03_chaitanya | 0.8990 | 0.8889 | 0.8736 | 0.9000 | 0.8922 |
| bleach0 | 0.8389 | 0.8463 | 0.7759 | 0.7665 | 0.6996 |
| cracker_box_reorient | 0.9173 | 0.9300 | 0.9452 | 0.9171 | 0.9384 |
| cracker_box_yalehand0 | 0.8212 | 0.8549 | 0.8587 | 0.8639 | 0.7191 |
| mustard_easy_00_02 | 0.9229 | 0.9430 | 0.9331 | 0.9161 | 0.9091 |
| sugar_box1 | 0.9234 | 0.8768 | 0.9273 | 0.9156 | 0.8705 |
| sugar_box_yalehand0 | 0.8507 | 0.8606 | 0.9140 | 0.8505 | 0.8462 |
| tomato_soup_can_yalehand0 | 0.8747 | 0.8779 | 0.8996 | 0.8817 | 0.8599 |
| **Mean** | **0.8864** | **0.8893** | **0.8932** | **0.8826** | **0.8499** |

With oriented edges held fixed, restoring the volumetric anchor gained 0.0210 and 0.0265 AUC on the two lost recordings. On `bleach0`, mixed edges scored higher at both anchor settings. Switching edge modes also changes the retained views and edge selection, so these measurements identify the effect of the combined mode. Using oriented edges with the anchor on every recording recovered 8/9 wins but reduced mean AUC to 0.8826. [Ablation scores and hashes](anchor-ablation.json) · [Eighteen additional trajectories](anchor-ablation.zip)

To reproduce mixed edges only, add `--no-volumetric-anchor` to the default SDK command below. For oriented texture only use the oriented command as written. For oriented texture plus anchor, add `--volumetric-anchor` to that command.

## Scope and timing

The cracker-box reorientation and sugar-box Yale-hand recordings informed method selection. Trials included planar constraints, finer volumes, mixed-edge and range-aware correspondence variants. The remaining seven recordings were scored with the frozen configuration. Their mean AUC was 0.8827 for oriented edges, 0.8871 for the default SDK and 0.8377 for BundleTrack. All nine belong to an existing development suite.

Each SDK method ran twice in a fresh Python process per recording on a shared RTX 4090 D (driver 620.70.06, Ryzen 9 9950X, OpenCV 5.1.0, CuPy 14.2.0). The order of the two methods reversed on the second pass. Both passes produced identical pose bytes for every method/recording pair. The table shows the range of their per-run update p95 values. The timer spans the registered SDK update, including rejected frames, after initialization. Image decoding, mask generation, network transfer and physical motion are outside that interval. BundleTrack trajectories came from the archived T4 tracking-only, four-frame BA configuration. Cross-device timings are excluded. [Archived protocol and per-frame BundleTrack poses](../../replacements/dense-rgbd-odometry/receipts/colab-ycb-suite/)

The scorer aligns each track to frame 0 and averages the ADD AUC contribution over all post-initial frames up to 100 mm. A miss contributes zero. Each recording receives equal weight in the suite mean. The decoded RGB, depth, intrinsics, masks, scoring meshes and timestamp-aligned BundleTrack trajectory hashes match the archived receipts. The tracker does not receive scoring meshes or ground truth. [Scores, hashes and both timing runs](scores.json) · [Full SDK trajectories](trajectories.zip)

## Reproduce

Use a source checkout with the SDK CUDA dependencies, the public YCBInEOAT recordings and the scoring models named in the suite manifest. Point `EVIDENCESCENE_YCB_ROOT` to the sequence and model root. The harness reads archived BundleTrack rows from `$EVIDENCESCENE_RUN_CACHE_ROOT/composed-native/ycb-reference/$seq/results.json`; decompress each registered `bundletrack-poses.json.gz` there. Run both commands for each sequence in the table and repeat in the reverse order with new output directories.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bench=benchmarks/replacements/dense-rgbd-odometry
seq=cracker_box_reorient
python "$bench/qualify.py" "$seq" reference "results/default/$seq" --sdk --edges --device cuda
python "$bench/qualify.py" "$seq" reference "results/oriented/$seq" --sdk --oriented-texture --device cuda
```
