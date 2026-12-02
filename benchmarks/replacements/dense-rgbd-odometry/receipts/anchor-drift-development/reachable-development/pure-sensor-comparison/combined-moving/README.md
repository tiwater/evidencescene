# Composed SDK on five moving-camera recordings

The composed tracker at 54a50ea replayed all 26 visible YCB-M targets from the five previously opened natural-transfer recordings. It returned a pose on the first visible observation of 24 targets and eventually on all 26. Nine streams transferred from the alternate initializer to the primary tracker. Each transfer reproduced the registered transform and its observation witnesses. Across all 4,378 observations the flow stage added zero poses and every earlier issued matrix reproduced exactly. The roster also includes 79 never-visible target slots.

| Comparison with pinned online BundleTrack | Recording-mean AUC difference [95% recording bootstrap] | SDK / native scored poses | Labeled | SDK / native rotations above 90° |
| --- | ---: | ---: | ---: | ---: |
| First visible observation | +0.48557 [+0.31430, +0.67993] | 3,800 / 885 | 4,311 | 1 / 5 |
| First common pose | +0.04092 [+0.01386, +0.06646] | 3,942 / 3,864 | 4,291 | 1 / 26 |

The first-visible metric assigns zero credit to a stream that misses initialization. The first-common comparison aligns both trajectories to the first jointly issued reference pose. The full-audit native worker gives gains of +0.48263 and +0.04928 on the respective metrics. The independent scorer checks the staged references against the original annotations.

The SDK processed 29.70 decoded frames/s. Its median and 95th-percentile update times were 9.76 and 59.25 ms, with 1,103 MiB sampled peak process VRAM. This SDK replay followed the interleaved native and predecessor SDK runs on the same physical RTX 5090 and boot. The timings come from separate runs on a shared machine.

[Raw trajectories](trajectories.tar.gz) · [Input roster and per-return hashes](manifest.json) · [Scores and timings](scores.json) · [Earlier interleaved native comparison](../paired-native-handoff/README.md)
