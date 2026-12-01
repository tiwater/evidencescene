# Recovering the metric link to a sparse first view

We replayed the ten opened YCB-M scenes. For all 61 visible targets we took lags of 1, 4, 8 and 16 frames from first visibility. Inference reads RGB, the supplied target mask, measured depth and camera calibration. Reference poses enter only after each motion proposal. Center error measures displacement of the annotated object origin. The diagnostic counts individual intervals, so these medians and counts are descriptive.

| Hypothesis | Returned / 244 | Median center error (mm) | Median rotation (degrees) | Center error >25 mm |
|---|---:|---:|---:|---:|
| Frozen background motion | 177 | 9.15 | 1.17 | 17 |
| Frozen target-only registration | 93 | 13.28 | 1.91 | 25 |
| Frozen background motion accepted by the existing target check | 91 | 8.25 | 1.25 | 11 |
| Contour and reflectance alignment initialized by background | 37 | 13.71 | 3.80 | 10 |
| Background motion checked against foreground optical flow | 125 | 8.46 | 1.16 | 12 |
| Independent pose fitted to optical flow and current range | 129 | 13.54 | 1.97 | 32 |

On the 37 intervals where the contour fit succeeded, its unmodified background initializer had median errors of 7.87 mm and 1.13°. Fitting the free pose with optical flow also produced center errors up to 97.6 mm. The experimental SDK therefore uses foreground flow only to verify a motion measured from the background. The implementation requires reprojection agreement on both sets of target cells after a bidirectional flow check. It runs only when the initial metric link still needs verification and the preceding recovery methods have failed.

The frozen target-only registration returned zero of the 20 intervals drawn from the five zero-AUC targets. The old foreground check verified three intervals on the same pitcher. The optical-flow check verified three across the banana, clamp and pitcher. For the two newly verified intervals, center errors were 13.7 and 17.3 mm. Across all 244 intervals the new check accepted 52 intervals the old check rejected. Five had center error above 25 mm. An artificial 12-pixel shift of the observed foreground correspondences yielded zero accepted scene motions. [Original observations and scores](links.json.gz) · [Contour fit](alignment.json.gz) · [Foreground flow and free pose](flow.json.gz)

### Independent foreground motion

To test whether the verifier silently imposes a static-target prior, we proposed identity motion in fixed-camera DexYCB and checked it against real foreground observations. On all 48 opened grasp streams we sampled every twelfth source frame and the same four lags. Of 1,122 labeled intervals, 489 passed. None of the 352 intervals with more than 25 mm of object displacement passed, and none of the 136 above 25° passed. The worst accepted stationary predictions had 19.95 mm displacement and 18.01° rotation. Motions along the camera ray and rotations on objects with weak texture can be difficult to see in two views. This diagnostic alone cannot certify pose accuracy. [Per-interval stationary-hypothesis test](grasp.json.gz)

### Reproduction

Use the registered model environment and a checkout of the combined SDK at `b8581bd1de62a4b91a6146782c0e9be2af6da2e1` on the Python path. The flow model loader verifies its pretrained weights. In separate processes run `measure_links.py CACHE`, `check_alignment.py CACHE links.json`, `flow_links.py CACHE links.json RAFT_SMALL_WEIGHTS` and `grasp_controls.py CACHE RAFT_SMALL_WEIGHTS`. Each writes JSON on stdout. The scripts verify the original development inputs against their recorded fingerprints. [Measured links](measure_links.py) · [Contour solver](surface_alignment.py) · [Contour replay](check_alignment.py) · [Flow replay](flow_links.py) · [Grasp replay](grasp_controls.py)

The SDK implementation is on branch `experiments/foreground-flow-gauge` at `a43359e`. The full-trajectory development comparison uses the unmodified parent `b8581bd` and all ten opened scenes, with 21 target slots per scene in each arm. The 19 focused tests pass with the standard test environment. With the research depth model configured, both parent and candidate fail the same original CUDA test that expects an empty-depth first frame to yield no pose. The research configuration can initialize that frame from the metric prior. This distinction matters when reproducing the benchmark.

The first two complete scene replays showed effects on one target each. In scene 006_008_011_021_035_037_052, the banana gained 37 of 181 scored frames from a zero-coverage control. Its AUC rose to 0.16293, and mean visible-object scene AUC rose from 0.40523 to 0.42851. In scene 005_011_021_025_035_036_040_061, foam-brick AUC rose from 0.61218 to 0.78183, while its coverage fell from 136 to 133 of 152. Mean visible-object scene AUC rose from 0.75139 to 0.77259. Neither arm produced a rotation over 90° in either scene. The control for this comparison is the pre-existing combined SDK. On DexYCB that control introduced 23 severe errors. A separate replay at `fe78c52` tests the same foreground-flow verifier on the bearing-only SDK, across all ten opened scenes and 202 DexYCB streams. [Banana scene](sdk/006_008_011_021_035_037_052/scores.json) · [Foam-brick scene](sdk/005_011_021_025_035_036_040_061/scores.json)

We also estimated first-view material depths by triangulating masked image tracks under earlier measured camera motion. Each proposal was checked on a subsequent image and used only earlier images for triangulation. The method verified camera motion on 36 of 244 intervals and on none of the 20 intervals from the five zero-AUC targets. A synthetic 12-pixel displacement yielded zero acceptances. It supplies no evidence of a recovery on those hard targets. [Per-interval checks](triplet.json.gz) · [Triangulation and verification](triplet_motion.py)
