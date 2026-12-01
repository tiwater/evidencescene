# Additional DexYCB development recordings

Both SDKs ran on 60 camera-object tracks from eight recordings. Archived native BundleTrack returns were available for 30 of them, covering four recordings and two people. For those 30, all three workers used the same decoded inputs, physical RTX 5090, driver and host boot. The pure-sensor SDK and native workers also used the same timing harness. All 30 archived pure-sensor trajectories reproduced exactly in an isolated replay with additional provenance metadata.

| Worker | Paired recording-mean AUC gain over native | Issued / scored frames | Rotations above 90° | Update p50 / p95 (ms) | Max sampled process VRAM (MiB) | Peak RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pinned native BundleTrack | Reference | 1,914 / 2,158 | 0 | 43.76 / 60.44 | 4,262 | 2,856,112 |
| Pure-sensor SDK, fb3fe81 | +0.06277 | 1,885 / 2,158 | 0 | 7.85 / 22.74 | 508 | 535,540 |
| Expanded-source SDK, 74e877a | +0.04131 | 1,870 / 2,158 | 0 | 71.29 / 261.00 | 951 | 1,948,452 |

A missing pose earns zero credit. Every recording favored pure-sensor on AUC, with gains from 0.00849 to 0.11790. Subject-cluster bootstrap intervals were [0.06235, 0.06320] for pure-sensor and [0.03747, 0.04514] for expanded-source. With only two people, these intervals describe limited subject variation. Both SDKs missed the registered coverage criterion. Across the full 60-track comparison, expanded-source returned 3,921 poses to pure-sensor’s 3,943 of 4,300 and scored 0.01369 lower on recording-mean AUC.

Timings pool the 2,158 post-initialization calls. The historical harness did not time the full stream. Expanded-source ran later on the shared device and measured 7.23 decoded frames per stream-second including initialization. A paired end-to-end speed comparison requires complete stream timing for both arms. The metadata-only replay in the JSON has its own timing entry.

The archive names in the [score receipt](scores.json) identify each stream. The per-stream SHA-256 hashes are for the compressed members of the [pure-sensor](matched-pure-trajectories.tar.gz), [native](native-trajectories.tar.gz) and [expanded-source](expanded-trajectories.tar.gz) archives. The [replay manifest](manifest.json) covers all 60 expanded-source returns. The [collection and scoring script](../../../moving-camera/native-development/shared-start-errors/transfer_three_trackers.py) checks the native build, checkpoints, SDK tracking sources, decoded inputs and original scores.

### Where the coverage difference comes from

The SDK and native both returned poses on 1,848 frames. On these shared frames, the SDK accounted for +0.06133 of the +0.06277 recording-mean AUC difference. The 37 SDK-only and 66 native-only poses contributed +0.01522 and −0.01378 respectively, and both missed 207 frames. One moving can accounted for 42 consecutive native-only frames (32–73), where native had a median ADD of 39.0 mm and a median rotation error of 27.2°. A second analysis on all 202 original development tracks found 223 SDK-only, 85 native-only, 13,499 shared and 643 jointly missing frames. Its longest native-only interval had zero AUC credit for all 25 poses. The attribution uses the same frame-zero alignment, labeled denominator, per-track weights and recording means as each panel’s registered score. [Additional tracks](coverage.json.gz) · [Original tracks](coverage-original.json.gz) · [Per-frame reconstruction](../../../moving-camera/native-development/shared-start-errors/matched_coverage.py)

### Can depth-supported material matches bridge the missing intervals?

An offline experiment used the annotated mesh and poses to supply exact surface correspondences on the 151 native-only frames. From the most recent issued SDK pose, 24 direct fits passed the two-fold bearing checks with color-consistent matches and real depth. Allowing all visible matches gave 26 direct fits. With exact rendered depth, the same visibility-only direct fit succeeded on 81 frames. Composing adjacent estimates instead gave 120 fits using rendered depth, versus 24 with real depth. Even with rendered depths and correct correspondences, only 20 of the 120 chained outputs were within 15° after composition with the actual issued pose. All 120 were within 15° when initialized from the true source pose. Both depth and the last issued orientation limit this approach. [Results and per-frame comparisons](gap-geometry.json.gz)

Replacing rendered surface depth with RGB-predicted depth scaled to real foreground measurements yielded 14 direct and 16 adjacent fits across the same 151 frames. The comparable visibility-only runs on native sensor depth yielded 26 and 24 fits. This pretrained depth model and per-view scale check did not recover the advantage seen with known surface geometry. [Predicted-depth diagnostics and model identity](gap-estimated-depth.json.gz)
