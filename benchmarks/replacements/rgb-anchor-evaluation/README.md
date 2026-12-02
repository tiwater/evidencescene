# Decision on the experimental pose backend

Retain composed-native BundleTrack as the default. Keep the frame-to-model ICP backend experimental. The original tracker publishes incorrect poses at high confidence and fuses them. Independent RGB-D support prevents the observed bad update but fails to recover tracking through the affected interval.

On bleach0, the original publishes 35 of frames 161–200. The 34 labelled tracked have mean inlier ratio 0.981 and mean rotation error 125.34°. At frame 165 re-anchoring increases the held-pose error from 49.54° to 129.15°. These errors use reference poses relative to frame zero. The rotation component perpendicular to the object axis dominates. See the [independent review](../../../docs/benchmarks/pose-tracker-independent-review.md) for capture-range and map-contamination controls, short-run latency, and licensing evidence.

## Experiment

The isolated runner matches depth-backed first-frame image features to the current frame and checks the resulting pose against observed depth. The temporal arm adds matching against the last published observation. The flow arm also tries forward/backward optical flow. ICP refinement and map fusion require independent agreement. Supported visual-only estimates can be published without fusion. Reference poses enter scoring after inference.

For bleach0 frames 161–200 the criterion was zero published errors above 90°, no fusion of the faulty frame 165, and at least 35 publications. All three arms refused all 40 frames. An independent full replay of the flow arm reproduced all 663 pose, decision and integration records exactly after excluding timings.

| Sequence and backend | Published after initialization | Mean ADD on published frames (mm) | ADD recall AUC to 100 mm |
|---|---:|---:|---:|
| bleach0, composed-native | 655/662 | 28.52 | .707 |
| bleach0, original ICP | 627/662 | 109.39 | .217 |
| bleach0, first-frame anchor | 140/662 | 6.41 | .198 |
| bleach0, temporal anchors | 145/662 | 6.52 | .205 |
| bleach0, temporal anchors and flow | 146/662 | 6.67 | .206 |
| mustard0, composed-native | 736/736 | 8.58 | .914 |
| mustard0, temporal anchors and flow | 735/736 | 103.24 | .164 |
| bleach_hard_00_03_chaitanya, composed-native | 438/440 | 10.84 | .888 |
| bleach_hard_00_03_chaitanya, temporal anchors and flow | 331/440 | 74.82 | .196 |

ADD uses the object model without symmetry minimization. The AUC includes missing frames as misses. Low conditional ADD on bleach0 reflects selective publication. High coverage on mustard0 coexists with severe drift. These tests cover two physical object categories and the listed matching methods. They do not establish a limit for other tracking architectures.

## Reproduction and evidence

Run from the decision worktree. SOURCE is the checkout containing the candidate and its original evaluator. DATA is the YCBInEOAT dataset root. The runner checks the candidate SHA-256 before replay.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 benchmarks/replacements/rgb-anchor-evaluation/evaluate.py \
  "$SOURCE" "$DATA/bleach0" "$DATA/models/021_bleach_cleanser_points.xyz" \
  /tmp/bleach-flow --temporal --flow
```

Omit both flags for the first-frame arm or pass only --temporal for the temporal arm. The [receipts](receipts/) contain all six full replays with per-frame poses, fusion decisions and timings. [Reference scores](receipts/references.json) include matched timestamp counts, CAD hashes and cached composed-native trajectory hashes. Production backend selection is outside the experiment. Commercial license clearance for the composed-native dependency remains open.
