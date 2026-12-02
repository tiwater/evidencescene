# Grasped objects on the original DexYCB development recordings

This comparison enrolls all 48 previously opened grasped targets from the original 202-track development panel. The 48 are disjoint from the 60 previously replayed transfer targets. The complete grasped-target roster and its existing flow decisions were fixed before these same-GPU comparisons. Each recording contributes equally to the paired AUC difference. Resampling subjects gives a descriptive interval on this two-person development sample.

Each target receives three fresh processes on one RTX 5090 and boot in stream-hash order. Both native modes use the source, binary, checkpoint and configuration identities from the eight-recording comparison. The SDK retains its frozen measured-flow and first-view initialization rules. Misses earn zero credit. Accuracy, coverage, severe rotations, end-to-end throughput, cold response and peak process memory are recorded for each arm.

[Collector](../../../moving-camera/native-development/shared-start-errors/combined_dex_native.py) · [Previous 60 targets](../combined-dex-native-additional/README.md)

## Paired results

| Panel | Tracks / recordings | Native mode | SDK AUC gain [95% subject interval] | SDK / native poses | Labeled | SDK / native rotations over 90° |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Original grasped targets | 48 / 24 | bundletrack-online | +0.03302 [+0.01137, +0.05466] | 3,344 / 3,337 | 3,436 | 1 / 85 |
| Original grasped targets | 48 / 24 | bundletrack | +0.02677 [+0.01132, +0.04222] | 3,344 / 3,349 | 3,436 | 1 / 72 |
| Additional grasped targets | 16 / 8 | bundletrack-online | -0.00054 [-0.02878, +0.02770] | 1,085 / 1,111 | 1,148 | 0 / 0 |
| Additional grasped targets | 16 / 8 | bundletrack | -0.00086 [-0.02932, +0.02760] | 1,085 / 1,112 | 1,148 | 0 / 0 |
| All grasped targets | 64 / 32 | bundletrack-online | +0.02463 [+0.01545, +0.03380] | 4,429 / 4,448 | 4,584 | 1 / 85 |
| All grasped targets | 64 / 32 | bundletrack | +0.01986 [+0.01539, +0.02434] | 4,429 / 4,461 | 4,584 | 1 / 72 |

Across all grasped targets, the three workers gave the following resource measurements.

| Worker | Decoded FPS | Update p50 / p95 (ms) | First response p50 / p95 (s) | Peak process VRAM (MiB) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene | 45.96 | 7.78 / 36.82 | 0.20 / 0.20 | 698 | 1,407 |
| Native online | 12.51 | 35.92 / 46.44 | 2.62 / 2.67 | 4,234 | 2,741 |
| Native full audit | 11.64 | 42.09 / 53.33 | 2.63 / 2.69 | 4,864 | 2,872 |

A short local SDK regression test overlapped the collection window for three targets. All three arms for those targets were rerun in the registered order. Only the replacement measurements appear above. All SDK matrices on those repeat runs matched. The archive retains the original nine returns for inspection. The timing clock includes tracker opening, decoding and output.

[144 fresh worker returns on the 48 original tracks](trajectories.tar.gz) · [Worker identities](manifest.json) · [Individual and aggregate scores](scores.json) · [Independent scorer](../../../moving-camera/native-development/shared-start-errors/score_composed_grasped.py) · [Superseded timing runs](timing-overlap.tar.gz)
