# Composed GPU SDK on DexYCB development recordings

This report extends the four original native-matched recordings to all eight previously opened transfer recordings. The 30 additional camera/object tracks had previously lacked native controls in this comparison. The two 30-track subgroups were registered before scoring the new triples.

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

## Four additional recordings

| Worker | Decode-to-pose FPS | Update p50 / p95 (ms) | First response p50 / p95 (s) | Peak RSS (MiB) | Sampled peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene, composed GPU SDK | 57.09 | 6.39 / 19.24 | 0.20 / 0.21 | 1355 | 690 |
| Pinned native full audit | 12.16 | 38.62 / 50.73 | 2.65 / 2.72 | 2815 | 4176 |
| Pinned native online pose | 13.07 | 32.75 / 44.03 | 2.64 / 2.70 | 2734 | 4232 |

| Native comparator | SDK AUC gain [95% interval] | Scored poses, SDK / native | Labeled frames | Rotations >90°, SDK / native |
| --- | ---: | ---: | ---: | ---: |
| Pinned native full audit | +0.01698 [+0.01027, +0.02370] | 2,061 / 2,042 | 2,142 | 0 / 0 |
| Pinned native online pose | +0.01751 [+0.00970, +0.02532] | 2,061 / 2,042 | 2,142 | 0 / 0 |

## All eight recordings

| Worker | Decode-to-pose FPS | Update p50 / p95 (ms) | First response p50 / p95 (s) | Peak RSS (MiB) | Sampled peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene, composed GPU SDK | 50.90 | 6.54 / 24.31 | 0.20 / 0.25 | 1357 | 690 |
| Pinned native full audit | 12.32 | 39.03 / 50.86 | 2.65 / 2.69 | 2815 | 4252 |
| Pinned native online pose | 13.25 | 33.03 / 44.06 | 2.64 / 2.69 | 2735 | 4232 |

| Native comparator | SDK AUC gain [95% interval] | Scored poses, SDK / native | Labeled frames | Rotations >90°, SDK / native |
| --- | ---: | ---: | ---: | ---: |
| Pinned native full audit | +0.04223 [+0.03928, +0.04517] | 3,953 / 3,956 | 4,300 | 0 / 0 |
| Pinned native online pose | +0.04115 [+0.03661, +0.04570] | 3,953 / 3,955 | 4,300 | 0 / 0 |

The throughput clock includes tracker opening, decoded RGB-D and final output. It excludes interpreter startup and archive checksum verification before the timed stream. Missing poses earn zero accuracy credit. The AUC difference averages paired recordings and the interval resamples subjects. Only two subjects contribute to these panels. The machine was shared with other workloads.

On the 30 previously native-matched targets, the new full-audit run and its independently archived predecessor differed on issuance for 4 observations; 1,906 jointly issued matrices differed numerically. All composed SDK poses reproduced the previously saved measured-flow decisions. Comparisons above use the fresh paired native outputs.

[Worker returns](trajectories.tar.gz) · [Per-stream identities](manifest.json) · [Independent scores and resources](scores.json) · [Motion during exclusive intervals](exclusive-motion.json.gz) · [Collector](../../../moving-camera/native-development/shared-start-errors/combined_dex_native.py) · [Scorer](../../../moving-camera/native-development/shared-start-errors/score_combined_dex.py)

[Raw returns and timings for the original four recordings](../combined-dex-native/README.md)

### Grasped-object results

Against native online pose, the SDK gained recording-mean AUC on all eight recordings when all targets were included. Restricting the score to the object designated as grasped in the original recording metadata gives −0.00054 [−0.02878, +0.02770]. Seven of eight recordings favored the SDK on this subset. The SDK returned 1,085 grasped-object poses versus 1,111 for native. On the other objects it gained +0.05533 [+0.04022, +0.07045] and returned 2,868 poses versus 2,844. Subject-cluster intervals on these two development subjects provide limited evidence about new people.

The longest interval with a fresh native full-audit output and no composed SDK output lasted 48 observations. Holding the first native pose throughout that interval would yield a median ADD of 287.7 mm. Updating native normally gave 45.0 mm. Reference motion itself displaced the object mesh by a median of 280.2 mm from the first frame of the interval. A stationary pose after the SDK's last shared output would lose the motion during the turn. [Interval-level motion and errors](exclusive-motion.json.gz)
