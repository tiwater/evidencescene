# Matched Tesla T4 development comparison on ten YCB-M recordings

GPU SDK `9316da3` and pinned native BundleTrack processed the same public observations on the same Tesla T4 and VM boot. All 210 registered object slots were returned and 61 were visible. The scorer verifies the paired observation and trajectory hashes and the worker implementations. The main condition requires the tracking gauge at first visibility. When that initial pose is absent, later estimates cannot earn credit in that gauge.

| Original-label scoring condition | Labeled frames | SDK / native published | SDK / native rotations over 90° | Recording-balanced ADD AUC gain | 95% recording bootstrap interval |
|---|---:|---:|---:|---:|---:|
| Registered first-visible gauge | 10,083 | 8,453 / 2,369 | 0 / 2 | +0.49683 | [+0.35023, +0.63531] |
| First shared valid pose | 9,320 | 8,583 / 8,352 | 0 / 11 | +0.06286 | [+0.03989, +0.08454] |

The shared-start analysis reanchors each trajectory using the first pose both workers published when an annotation was available. It measures tracking after successful acquisition, on 57 tracks that have a shared anchor. The gain on the registered metric includes the SDK’s advantage in establishing an initial gauge. The worst common-start recording had a gain of −0.00229.

| Runtime measure | GPU SDK | Native BundleTrack |
|---|---:|---:|
| End-to-end stream FPS, 49 paired tracks/8 recordings | 4.59 | 2.84 |
| Steady update p50, 61 visible tracks | 99.4 ms | 286.3 ms |
| Steady update p95, 61 visible tracks | 490.6 ms | 408.6 ms |
| Peak sampled worker GPU memory | 692 MiB | 7,382 MiB |
| Peak worker host RSS | 1,867,916 KiB | 3,199,248 KiB |

Both arms have complete update samples across all visible tracks. The throughput comparison uses only the eight recordings for which both workers recorded the full-stream boundary. The GPU SDK improves median latency, throughput and peak memory on this development set. Its 95th-percentile update is 82 ms slower. These opened groups do not establish performance on the separate reserved test recordings or on DexYCB.

`summary.json` and `common-start.json` contain per-recording scores, counts and uncertainty. `runtime-boundaries.json` records timing denominators. Each scene directory contains `candidate-tracks.tar.gz`, `control-tracks.tar.gz` and `paired-score.json`. The archives preserve each worker’s per-object output. The bundled split file accompanies the older scorer used for the two original input packets.
