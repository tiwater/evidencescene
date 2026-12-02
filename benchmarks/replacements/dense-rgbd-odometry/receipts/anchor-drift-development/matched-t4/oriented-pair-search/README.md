# Surface-pair search on three matched T4 development streams

These were the three slowest grasped-object streams by SDK p95 update latency in the previously opened fifth cohort. Two runs per SDK used control, candidate, candidate, control order on the same Tesla T4 and VM boot. The native column uses the checksum-verified original run on that T4 and boot. All four SDK runs had identical pose matrices and abstentions on each stream.

| Stream | Earlier SDK, stream seconds | Frozen SDK, stream seconds | BundleTrack, stream seconds | Frozen SDK p95, ms | BundleTrack p95, ms |
|---|---:|---:|---:|---:|---:|
| Pitcher base, camera 836212060125 | 14.38, 14.67 | 14.28, 14.31 | 29.76 | 302, 320 | 355 |
| Scissors, camera 836212060125 | 25.10, 22.79 | 21.56, 21.62 | 26.18 | 489, 488 | 355 |
| Scissors, camera 932122061900 | 49.49, 50.49 | 38.18, 37.81 | 24.93 | 999, 959 | 290 |

The exact GPU search reduced mean stream time by 24% on the slowest scissors view, where BundleTrack still finished faster. In the other scissors view the SDK finished faster but returned only 37 of 72 poses compared with 68 for native. These selected streams diagnose tail latency and the effect of abstention. Infer overall throughput from the full-roster measurements. [All trials, pose checksums, timings and peak memory](stream-results.json)
