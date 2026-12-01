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

All 202 original trajectories were tested for additions. The sparse Lucas–Kanade experiment tracks grayscale corners seeded every eight frames. The replenished variants follow RGB target crops and reseed unoccupied cells every three frames or when few tracks survive. The GPU version uses the frozen tracker's RAFT-small checkpoint, forward/backward flow, and its original measured RGB input. The triangulation variant can also reconstruct a point from two disjoint sets of historical camera rays. Each set must have sufficient parallax, reproject into the other set, and place the point within 12 mm of the other reconstruction. All variants use the same final two-way pose fit. Their predictions were scored separately after extraction.

| Pixel tracks and historical geometry | Added labeled poses | Added on grasped objects | Added centroid errors above 100 mm | Added rotations above 90° | Recording-balanced AUC gain over frozen SDK |
|---|---:|---:|---:|---:|---:|
| Sparse Lucas–Kanade, repeated depth | 6 | 1 | 0 | 0 | 0.000298 |
| Replenished Lucas–Kanade, repeated depth | 4 | 1 | 1 | 0 | 0.000198 |
| Replenished GPU flow, repeated depth | 9 | 5 | 0 | 0 | 0.000337 |
| Sparse Lucas–Kanade, repeated depth or triangulation | 7 | 1 | 0 | 0 | 0.000368 |
| Replenished Lucas–Kanade, repeated depth or triangulation | 5 | 2 | 1 | 0 | 0.000260 |
| Replenished GPU flow, repeated depth or triangulation | 11 | 7 | 0 | 0 | 0.000456 |

The final row added three grasped marker poses and four grasped clamp poses. The four clamp poses had 75–80 mm ADD. No version recovered a grasped scissors pose in its difficult view. The estimates overlay the archived causal SDK trajectory and establish the effect of the isolated recovery stage. A live SDK still needs bounded history and an end-to-end timing measurement before this stage could be nominated. [GPU proposals](tri-raft-proposals.json.gz) · [GPU scores and individual physical errors](tri-raft-scores.json.gz) · [Sparse baseline](bearing-scores.json) · [Replenished flow extractor](dense_observations.py)

To reproduce the GPU row, expose the SDK at `e88bf9c` on the Python path, set the original RAFT-small checkpoint, and run `dense_observations.py CACHE --method raft --weights WEIGHTS --triangulate`. Pass its output to `score_bearings.py`. No source trajectory is modified. The pipeline skips optical flow only when the SDK has no gaps, or when no gap follows any published pose. Those streams cannot receive an additional pose under this recovery rule.

## Error in poses the SDK already publishes

For each published grasp pose we applied the SDK's estimated motion from its previous published pose to the *annotated* pose at that previous frame. This diagnostic removes inherited anchor error from the interval. Of 3,318 labeled post-initial SDK returns, 29 intervals still had ADD above 25 mm after this reset. On the drill in `20200813_154335`, camera `932122062010`, the actual model moved 24 and 28 mm ADD on frames 52 and 53. The SDK's interval errors were 69 and 70 mm. Its absolute ADD reached 97 and 165 mm.

We checked whether an observed target pixel could move to the tracked destination pixel under the SDK transform for any depth in a broad measured range interval. The check uses tracked foreground pixels in both directions, spatially deduplicated in the two images. At least six cells survived on 3,193 intervals, including 13 of the 29 high-error intervals. A median discrepancy above three pixels flagged nine of those thirteen. It also flagged the known reference motion on 25 intervals. On the two abrupt drill failures the median SDK discrepancy was only 2.59 and 2.23 pixels. This test cannot independently gate publication. `measure.py CACHE --published --observations WORK/observations` reproduces the counterfactual and the ray measurements. [Per-frame results](published-intervals.json.gz) · [Range and bearing check](ray_motion.py)

The matched pixels with a measured range in both frames help explain those two drill intervals. The SDK motion fit the observed ranges with median absolute discrepancies of 9.4 and 11.1 mm, compared with 57.5 and 65.2 mm under the original annotated motion. These measurements used 62 and 56 spatially distinct matched cells. The same depth measurements contributing to tracking therefore favor the erroneous interval motion. This localizes the failure to misleading range evidence even with foreground pixel correspondence; a tighter depth-consistency threshold would be counterproductive on these two intervals.

## Live SDK recovery

Experimental GPU SDK `f477aa12f6874a9a2593c0737b02676ba48cc9c9` implements the triangulated foreground-bearing method in the ordinary registered-frame tracking path. It stores at most 12 recent target crops, retains native-depth samples only around the target, shares the existing RAFT-small model, and starts optical-flow reconstruction when primary tracking and the existing fallbacks abstain. Supplementary poses cannot become anchors for this stage. Recovery history expires after 64 frames without an externally supplied pose. The bounded live reconstruction can choose different features from the continuously tracked offline experiment.

Six opened SDK streams were replayed on the RTX 5090 with the same decoded packets, model weights, harness, physical device and boot as their archived controls. The comparison included the four streams that gained offline poses, the difficult scissors view and the drill stress source on original sensor input. The live SDK added ten poses and reproduced every previously published pose. The additions had median ADD 34.92 mm and median rotation error 45.03°. The four clamp poses had 74.59–80.40 mm ADD; the newly covered scissors frame 19 had 2.16 mm ADD and 1.84° rotation error. The drill gained no poses. This is a selected development check. The full 202-stream transfer and moving-camera replay determine whether the same behavior extends to other inputs. [Independent pose, input and source audit](focused-live-scores.json) · [Six live trajectories](focused-live-trajectories.tar.gz) · [Verifier](verify_live.py)

## Can historical foreground bearings correct an already published motion?

On all 48 opened grasp-target streams we froze the same sparse Lucas–Kanade observations and triangulation rules used in the gap study. At each already published frame we predicted its pose from its current pixels and up to 12 earlier SDK poses, before adding the current SDK pose to history. The scoring process alone read the corresponding object vertices, frame-zero alignment and original pose annotations. Each interval uses the last labeled SDK publication as its reference.

The estimator returned 2,161 forecasts on 3,318 labeled post-initial intervals. Across those shared intervals, the median interval ADD after removing previous-anchor error was 2.45 mm for the forecast and 0.95 mm for the original SDK. The forecast introduced 38 interval errors above 25 mm on this subset. It returned no predictions on any of the 29 intervals where original SDK motion exceeded 25 mm ADD. Of those failures, 16 lacked consistent landmarks, 11 lacked history or current observations, one had too few independent image cells and one failed the split-fit agreement. The wrong drill translations on frames 52 and 53 both lacked consistent landmarks. Suppressing every SDK pose lacking a forecast would also suppress 1,128 intervals with SDK interval error at or below 25 mm. These measurements support keeping the estimator confined to recovery after the main tracker abstains.

Reproduce inference with `replay_bearings.py CACHE WORK --triangulate --published-grasps` and scoring with `measure.py CACHE --published --predictions PREDICTIONS.json`. [Raw forecasts with source fingerprints](published-forecasts.json.gz) · [Independently scored intervals](published-forecast-scores.json.gz)
