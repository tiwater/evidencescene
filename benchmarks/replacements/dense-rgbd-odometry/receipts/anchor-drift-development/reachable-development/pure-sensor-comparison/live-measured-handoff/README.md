# Measured handoff through the streaming SDK

The opt-in SDK at bb7fa69 retains the alternate during sparse initialization until five consecutive measured observations establish a transform into the original gauge. It then retires the alternate and publishes subsequent primary poses in that gauge. The test enrolls every stream where the alternate initialized plus one primary-selected control per panel. All live poses and omissions matched the previously saved causal composition exactly.

| Panel | Streams | Decoded frames | Primary FPS | Keep alternate FPS | Handoff FPS | Peak VRAM MiB, primary / keep / handoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Natural development | 5 | 857 | 39.61 | 10.15 | 28.92 | 510 / 1,195 / 1,089 |
| First depth removed | 11 | 1,861 | 48.76 | 8.88 | 26.64 | 522 / 1,225 / 1,101 |
| Separate natural transfer | 10 | 1,678 | 44.61 | 8.25 | 27.09 | 522 / 1,228 / 1,103 |

Each timing includes decoding, initialization and updates through the last output. Handoff and keeping the alternate both took about 2.6 seconds for the median first response in these switch-enriched panels. The handoff measurements were collected later than the other two arms on the same shared RTX 5090 and boot. Across all 26 runs the SDK verified 4,396 frame slots against the earlier decisions. These subsets describe the cost when the fallback is frequently activated. [Worker returns](trajectories.tar.gz) · [Timing, memory and per-stream hashes](measurements.json) · [Separate natural-transfer scores](../initialization-natural-transfer/README.md)

### How much error was present when the controllers agreed?

On nine switched natural transfer streams, median point error at the verification frame was 36.2 mm and the largest rotation error was 20.1°. Giving the evaluator the true pose once at verification and preserving every subsequent relative motion and omission would increase later recording-mean AUC by 0.30029 across the two affected recordings. Corresponding diagnostic gains were 0.18188 on the four natural switches from one development recording and 0.09420 on ten controlled-dropout streams. These figures use reference poses and quantify sensitivity to the gauge at verification. The three tested public-input alternatives accepted zero corrections on the 23 switched streams. They used direct foreground corners, exposure-normalized corners with mask-centroid initialization, and a background-motion fit independently checked on the target. [Per-frame errors and one-time reference correction](witness-errors.json.gz) · [Direct corner matches](physical-first-view.json) · [Exposure-normalized matches](exposure-first-view.json) · [Target-verified scene estimates](scene-first-view.json)

### Do the first-frame reference motions agree with the images?

Across all 22 previously opened YCB-M recordings, we compared motions implied by the official object poses with image correspondences from the stationary-scene hypothesis. The image fit used measured background depth and one subset of spatial cells. Evaluation used different cells and excluded all segmented foreground. The table reports medians over recordings. For the annotation column we first took the median over visible objects within each recording.

| Frame pair | RGB-D fit reprojection (px) | Annotation reprojection (px) | Scenes with annotation reprojection above 3 px |
| --- | ---: | ---: | ---: |
| 0 → 5 | 0.88 | 5.84 | 18 / 22 |
| 5 → 10 | 0.50 | 2.09 | 5 / 22 |
| 50 → 55 | 0.51 | 1.67 | 5 / 22 |

All 66 pairs had at least three annotated objects agreeing on motion within 3° and 8 mm at the median background point. The same first-window discrepancy appears in a depth-independent Sampson distance check (0.28 vs 2.47 px). Across 356 object-pair conversions, the largest absolute matrix-entry difference between the scorer and the separate quaternion/location fields was below 0.000001. Applying the scorer's transform to the supplied 3D cuboid corners reproduced their annotated 2D projections within 0.000001 px. This identifies an early image/reference discrepancy under the shared-motion assumption. Its physical cause is unresolved. All reported tracker scores use the registered references. [Per-recording and per-object cross-checks](reference-image-motion.json)
