# Composed GPU SDK on DexYCB development recordings

The composed SDK and two native configurations were measured afresh on all 30 previously native-matched camera/object tracks from four development recordings. Both people and all targets were retained.

The SDK at 54a50ea adds bidirectionally verified, measured-depth optical flow after the sparse initializer and its verified handoff have produced an ordinary result. Recovered outputs never enter either map or become new flow anchors. Each arm ran in a fresh process. Stream hashes selected the order on a single shared RTX 5090 and boot. Raw returns include implementation hashes, inputs, timings and memory. Supplemental source and current pose rows were checked during replay.

## Previously native-matched recordings

| Worker | Decode-to-pose FPS | Update p50 / p95 (ms) | First response p50 / p95 (s) | Peak RSS (MiB) | Sampled peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene, composed GPU SDK | 45.95 | 6.62 / 36.15 | 0.20 / 0.69 | 1357 | 690 |
| Pinned native full audit | 12.48 | 39.27 / 51.09 | 2.65 / 2.67 | 2787 | 4252 |
| Pinned native online pose | 13.44 | 33.21 / 44.16 | 2.65 / 2.68 | 2735 | 4028 |

| Native comparator | SDK AUC gain [95% interval] | Scored poses, SDK / native | Labeled frames | Rotations >90°, SDK / native |
| --- | ---: | ---: | ---: | ---: |
| Pinned native full audit | +0.06747 [+0.06665, +0.06830] | 1,892 / 1,914 | 2,158 | 0 / 0 |
| Pinned native online pose | +0.06480 [+0.06353, +0.06607] | 1,892 / 1,913 | 2,158 | 0 / 0 |

The throughput clock includes tracker opening, decoded RGB-D and final output. It excludes interpreter startup and archive checksum verification before the timed stream. Missing poses earn zero accuracy credit. The AUC difference averages paired recordings and the interval resamples subjects. Only two subjects contribute to these panels. The machine was shared with other workloads.

On the 30 previously native-matched targets, the new full-audit run and its independently archived predecessor differed on issuance for 4 observations; 1,906 jointly issued matrices differed numerically. All composed SDK poses reproduced the previously saved measured-flow decisions. Comparisons above use the fresh paired native outputs.

[Worker returns](trajectories.tar.gz) · [Per-stream identities](manifest.json) · [Independent scores and resources](scores.json) · [Motion during exclusive intervals](exclusive-motion.json.gz) · [Collector](../../../moving-camera/native-development/shared-start-errors/combined_dex_native.py) · [Scorer](../../../moving-camera/native-development/shared-start-errors/score_combined_dex.py)
