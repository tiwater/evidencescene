# Native BundleTrack and measured handoff on five open recordings

All three configurations processed all 26 visible object streams from the same five previously used YCB-M recordings. The roster also retains 79 never-visible slots. All 78 isolated workers used the same physical RTX 5090 and host boot. The per-target order was determined by the hashes of stream and arm names. Native full audit and online pose used the same pinned source, build and checkpoint. In online mode the runner shortens the bundle window from five to three, lengthens the minimum keyframe interval from three to four and disables logging. Both configurations are reported separately.

| Worker | Initial poses / 26 | Decoded FPS | Update p50 / p95 (ms) | First response p50 / p95 (s) | Peak RSS (MiB) | Sampled peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native full audit | 6 | 12.54 | 50.05 / 141.93 | 2.64 / 3.92 | 3436 | 5918 |
| Native online pose | 6 | 13.06 | 42.97 / 158.76 | 2.65 / 3.77 | 3271 | 5540 |
| SDK with measured handoff | 24 | 30.66 | 9.25 / 57.79 | 0.26 / 3.67 | 2033 | 1103 |

The complete-stream clock starts with the first visible observation, before tracker construction and RGB-D decoding, and stops after the final output. Process startup and interpreter imports that precede the first observation fall outside that clock. Update percentiles pool calls after the first observation. Each result includes per-process measurements from a shared workstation.

| SDK compared with | Gauge | Paired recording-mean AUC gain [95% CI] | SDK / native scored poses | Labeled | SDK / native rotations >90° |
| --- | --- | ---: | ---: | ---: | ---: |
| Native full audit | First visible | +0.48263 [+0.31037, +0.67848] | 3,800 / 886 | 4,311 | 1 / 5 |
| Native full audit | First common pose | +0.04928 [+0.01433, +0.08000] | 3,942 / 3,846 | 4,291 | 1 / 75 |
| Native online pose | First visible | +0.48557 [+0.31430, +0.67993] | 3,800 / 885 | 4,311 | 1 / 5 |
| Native online pose | First common pose | +0.04092 [+0.01386, +0.06646] | 3,942 / 3,864 | 4,291 | 1 / 26 |

A missed initial pose receives zero credit on the first-visible metric. The first-common metric starts each pair from the first annotated pose both workers issued. Its denominator therefore depends on the comparison. Intervals resample whole recordings. The SDK matrices reproduced the previously registered causal outputs for every stream.

Relative to native full audit, SDK decode-to-output throughput was 2.45× [recording bootstrap 2.00×, 3.37×].
Relative to native online pose, SDK decode-to-output throughput was 2.35× [recording bootstrap 2.04×, 2.96×].

Across the two native configurations, issuance differed on 90 observations and 3,791 jointly issued pose matrices differed numerically. Raw matrices allow independent re-scoring. Five reused recordings establish development performance on this panel. The additional native-matched DexYCB panel still has a coverage deficit.

[Raw three-arm trajectories](trajectories.tar.gz) · [Worker and input identities](manifest.json) · [Per-recording accuracy and resources](scores.json) · [Collection](../../../moving-camera/native-development/shared-start-errors/paired_native_handoff.py) · [Independent scoring](../../../moving-camera/native-development/shared-start-errors/score_native_handoff.py)
