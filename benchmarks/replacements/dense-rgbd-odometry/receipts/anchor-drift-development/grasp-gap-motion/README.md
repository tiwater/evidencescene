# Motion during grasp tracking outages

The frozen SDK and pinned native BundleTrack were independently rescored from the original annotations and corresponding model vertices for all 48 grasped camera-object tracks across the six opened DexYCB development cohorts. Both used identical observations. These SDK runs used the local RTX 5090 and native used the archived T4. This analysis compares pose returns and accuracy.

The SDK published on 3,318 of 3,436 post-initial labeled frames. Native published on 3,348. All 118 SDK omissions occurred on eight camera-object tracks from subject 02. On those frames native returned 105 poses, 58 with ADD below 100 mm. Of those 58, 23 had rotation error above 90°. These quantities describe different properties of a pose, particularly for small elongated objects.

| Grasp target | Camera streams with SDK omissions | SDK omissions | Native poses among omissions | Sum of native ADD credits on omissions |
|---|---:|---:|---:|---:|
| Scissors | 1 | 33 | 29 | 19.77 |
| Marker | 2 | 30 | 28 | 15.42 |
| Drill | 2 | 19 | 19 | 1.49 |
| Extra-large clamp | 3 | 36 | 29 | 0.00 |

Repeating the last published SDK pose would have yielded 41 rotations above 90° across the 118 omissions. For comparison, reusing the last *annotated* pose at the same anchor frames yields six severe rotations. The latter diagnostic removes pre-existing anchor error and measures motion since the anchor. In one marker camera, two eight-frame gaps ended with 14 mm and 7 mm of motion of the model centroid. In the other camera, a six-frame gap coincided with 119 mm and 137° of motion. The streams observe different intervals of the same recording. The physical differences matter when interpreting how much additional coverage is useful. [Every gap frame with its original trajectory fingerprints](results.json) · [Independent reconstruction](measure.py)

## Multi-frame foreground landmark experiment

A target landmark can have a usable measured range in an earlier frame even if its current range is missing. We test this using tracked foreground pixels and the last 12 published SDK observations. Each landmark needs three prior depth samples consistent to 10 mm in the SDK gauge, together with historical reprojection agreement. The fit uses its 3-D historical location and its current 2-D bearing. Two disjoint checkerboard sets of image cells must independently recover poses within 12° and 15 mm at the measured object center. Each solution must reproject at least 80% of the other set within 2.5 pixels. The current frame's depth is unused for this pose fit. Proposed poses never seed the history.

The offline predictor receives public camera packets, derived pixel tracks and the frozen SDK pose history. It attempts recovery for every SDK omission across all 202 tracks, with the same rules for every target. The separate scoring process compares additions with the original references and preserves the original SDK pose at every previously published frame. Reproduce the pixel tracks with `verified-planar-grasp/observations.py DATA WORK/observations` for each opened cohort, then run `replay_bearings.py CACHE WORK` and pass its JSON output to `score_bearings.py CACHE PROPOSALS`. [Pose estimator](temporal_landmarks.py)
