# What happens when the tracker receives better target depth?

On the opened DexYCB power-drill recording, correcting discrepant measured ranges after the initial frame raised failure-inclusive ADD AUC from 0.651 to 0.906. Filling missing ranges alone raised coverage but introduced 15 rotations above 90°. On two cameras observing the same scissors, filling and correcting the target surface improved the weaker view and degraded the stronger one. More complete target geometry can help, but the pose estimator can still lose the target or publish a wrong rotation.

## Paired interventions

All runs use the frozen SDK `e88bf9c` on one RTX 5090 and boot. Only registered target-depth pixels change. RGB, segmentation, calibration, background depth, and object identity are identical across arms. These four recordings come from opened development subjects 01 and 02. For the oracle conditions, the fitted pose and original textured mesh provide a diagnostic camera-space depth reference. We rasterize triangles with a z-buffer and perspective-correct depth at integer pixel centers. Between 99.8% and 100% of the supplied mask pixels have a corresponding rendered surface on these clips.

Each cell gives **ADD AUC / published post-initial frames / rotations above 90°**. There are 71 labeled post-initial frames for each scissors view and the drill, and 73 for the pitcher. The two scissors columns refer to cameras 836212060125 and 932122061900, respectively.

| Depth supplied | Scissors, side view | Scissors, second view | Power drill | Pitcher |
|---|---:|---:|---:|---:|
| Original sensor | .341 / 38 / 0 | .875 / 71 / 0 | .651 / 54 / 0 | .947 / 73 / 0 |
| Drop measured samples with error above 10 mm | .000 / 0 / 0 | .457 / 35 / 2 | .650 / 50 / 0 | .947 / 73 / 0 |
| Correct only those measured samples | .289 / 24 / 0 | .835 / 66 / 0 | .913 / 71 / 0 | .940 / 73 / 0 |
| Fill only missing samples | .397 / 36 / 3 | .470 / 36 / 0 | .663 / 69 / 15 | .941 / 73 / 0 |
| Fill missing and correct discrepant samples | .586 / 71 / 1 | .721 / 57 / 0 | .919 / 71 / 0 | .935 / 73 / 0 |
| Correct measured samples on frame zero only | .341 / 39 / 0 | .823 / 71 / 0 | .653 / 53 / 0 | .947 / 73 / 0 |
| Correct measured samples after frame zero only | .275 / 29 / 0 | .405 / 34 / 0 | .906 / 71 / 0 | .940 / 73 / 0 |

A trace verified against the archived pose matrices identifies the origin of every severe error in the oracle runs. On the drill, all 15 came from the primary RGB-D tracker on frames 57–71. On the side-view scissors, the four severe outputs across the two fill conditions came from grasp-shape consensus. Removing discrepant measurements on the second scissors view produced one severe grasp-shape estimate and one severe material-link estimate. [Per-frame pose origins](severe-origins.json) · [Audit, input fingerprints and scores](results.json) · [36 raw GPU trajectories](trajectories.tar.gz)

## Sensor-only alternatives

Two experimental filters use public observations and run in a separate process from annotation-based preparation. The first detects an earlier exposed background range reappearing inside a target mask despite a color change and several nearer target measurements. The second uses CUDA to interpolate a missing range only when at least three opposing pairs of image rays bracket it with consistent inverse-depth estimates. The interpolation preserves measured pixels. Neither filter feeds outputs back into the camera data or the nominated publication worker.

| Public-input filter | Scissors, side view | Scissors, second view | Power drill | Pitcher |
|---|---:|---:|---:|---:|
| Reject corroborated background returns | .341 / 38 / 0 | .879 / 71 / 0 | .669 / 53 / 0 | .947 / 73 / 0 |
| Interpolate between measured target rays | .340 / 38 / 0 | .863 / 71 / 0 | .668 / 53 / 0 | .947 / 73 / 0 |

Of 2,150 drill measurements flagged as background, 2,148 differed from the rendered surface by more than 10 mm. This captures about 1% of the 206,273 discrepant readings on this clip. Neither method recovered the missing drill coverage. Interpolation added just 35 samples across the side-view scissors clip, of which eight agreed with the rendered surface to within 10 mm. The original sensor remains the release input.

## Reproduction

Use the opened `dex-grasp-silhouette-transfer` and `dex-planar-grasp-transfer` development input directories with their original calibration, scoring points, and subject shards. Extract `textured_simple.obj` for the scissors, drill, and pitcher from the original DexYCB model archive to `WORK/models/CLASS/`. Select the same CUDA environment, three model paths, and Python import path as the frozen SDK. Run the following from this receipt directory, with absolute paths for the listed environment variables.

```sh
python prepare.py "$CACHE" "$WORK"
python replay.py "$CACHE" "$WORK" "$SDK_CHECKOUT"
for filter in background-filter bracketed-depth; do
    python run_sensor_filters.py "$CACHE" "$WORK" --filter "$filter"
    python run_sensor_filters.py "$CACHE" "$WORK" --filter "$filter" --replay "$SDK_CHECKOUT"
done
python assess.py "$CACHE" "$WORK" "$OUTPUT" > "$WORK/results.json"
```

The audit decodes all inputs, verifies which pixels changed under every intervention, matches each original trajectory to its previously archived SDK control, and requires the two frame-zero-aligned scoring implementations to agree. The GPU trajectories measured the tracker after filter preparation. They cannot establish the end-to-end speed of either experimental filter. Run `trace_recovery.py --help` for the pose-origin instrumentation.

## Re-entry after a primary tracking gap

The frozen primary tracker checks a large rotation against the last measured camera view. A small change from an old estimate can pass that check even when the object moved during a gap. Revision `f07b531` also requests independent reprojection evidence on the first primary return after a gap. On the drill's fill-only stress replay, it abstained on the 15 frames with rotation errors of 105.7–117.0° and preserved every other output. Failure-inclusive AUC stayed at 0.663 because those 15 incorrect poses already earned zero. The modification reproduced all outputs on the four original sensor streams. On the filled-and-corrected side-view scissors it changed two poses and reduced AUC by 0.002. The six severe scissors rotations across the stress conditions persisted. This experiment runs separately from the nominated publication candidate. [Checked results](reentry-results.json) · [Eight raw trajectories](reentry-trajectories.tar.gz)

The render tests dependence on a fitted CAD surface. Annotation and RGB–depth calibration uncertainty also contribute to the measured discrepancies. The depth interventions use privileged information solely to localize failure causes. The primary re-entry check uses only public observations. Its wider development assessment covers all 202 opened DexYCB target streams; the independent release evaluation continues with `e88bf9c`.

### Full development transfer of the unconditional re-entry check

Across 202 target streams from 24 opened DexYCB recordings, asking for independent confirmation after every primary gap reduced mean recording-weighted ADD AUC by 0.00617 relative to the frozen SDK. It lost 111 published poses in aggregate and introduced a 136.2° rotation error at frame 46 on target 20 in recording `20200813_155633`, camera `932122062010`. On grasped targets alone it lost 65 published poses and 0.01615 AUC. The unconditional check is rejected.

| Tracker | Recording-weighted ADD AUC | Published / labeled post-initial frames | Rotations above 90° |
|---|---:|---:|---:|
| Pinned native BundleTrack | 0.88891 | 13,584 / 14,450 | 130 |
| Frozen SDK | 0.90789 | 13,642 / 14,450 | 0 |
| SDK with unconditional re-entry check | 0.90172 | 13,531 / 14,450 | 1 |

The two SDKs processed matching decoded images on the local RTX 5090. The native scores use archived T4 trajectories matched by observation, annotation and scoring mesh. The table compares accuracy. These two development subjects contributed to tracker design. [Full paired scores](unconditional-dex.json) · [202 raw trajectories](unconditional-dex-trajectories.tar.gz)

A second experimental SDK, `450cde5`, requests extra verification for a small returning motion when measured surfaces in both views project into observable free space. Each view must contribute at least 12 contradictory spatial cells and more contradictory than supporting cells. Occluded or unmeasured regions supply no positive evidence against the pose. The existing verification of large rotations is preserved.

Across the eight replays in the stress assessment, the depth check compared each published pose to the most recent published pose. It identified the first of the 15 severe drill errors. The next 14 poses were consistent with the already incorrect preceding pose. Comparing with the first published view exposed all 15, but also flagged three of the 236 post-initial poses on original sensor inputs. Neither reference identified any of the six severe rotations in the scissors stress conditions. A free-space check alone therefore misses real rotation errors. This retrospective diagnostic evaluates archived poses and does not measure the trajectory that a rejection would produce. [Per-frame ray counts](surface-witness.json.gz) · [Reproduction](assess_surface_witness.py)

The unconditional check also lost 29 outputs on two opened moving-camera YCB-M recordings. On the first, six visible objects had mean AUC 0.82712 with the frozen SDK and 0.81021 with the check, with 815 versus 800 published frames out of 927. On the second, five visible objects scored 0.48395 versus 0.47174, with 569 versus 555 published frames out of 835. Both trackers had zero rotations above 90°. The two runs retained all 42 registered slots, including 31 never-visible objects. [Per-object scores](unconditional-ycbm.json) · [84 original trajectories](unconditional-ycbm-trajectories.tar.gz)

### Can the grasp shape score identify rotation?

For each direct grasp-shape output, we tested nine competing orientations around the three principal axes of its source surface. The trials turn 90°, −90° or 180° about the measured center and use the production CUDA surface scorer. The estimated pose reproduces the stored shape agreement within 0.00002. The tracker's existing eligibility band admits at least one alternative for all five direct severe scissors estimates. It also admits an alternative for all 15 direct grasp-shape estimates on original sensor inputs across the 202 development tracks, each with rotation error below 90°. Rejecting every shape-ambiguous output would therefore suppress all 15. The sixth severe scissors estimate used a material link from an earlier grasp estimate. [Per-orientation scores](grasp-orientations.json) · [Reproduction](assess_grasp_rotations.py)

We also tested every estimated and competing orientation against its own hand-attachment reference images using the existing target reprojection verifier. Across 70 direct grasp-shape estimates, none of the ten orientations per estimate passed the verifier on any of its reference images. This verifier provides no orientation discrimination on those partial observations.

On the eight complete development replays, the selective re-entry implementation suppressed all 15 severe drill stress errors, keeping exactly the same failure-inclusive AUC of 0.66252. The four original-sensor trajectories and three scissors stress trajectories matched the frozen SDK pose for pose, including all six pre-existing severe scissors errors. This measures one replay intervention. The 202-track and moving-camera transfer evaluations assess the effect on unmodified sensor streams. [Paired scores](selective-results.json) · [Eight raw trajectories](selective-trajectories.tar.gz)

On all 202 unmodified DexYCB streams the selective check reproduced the frozen SDK exactly. Across 14,652 frame positions including initialization, all 13,836 returned matrices matched bit for bit and the abstentions matched. The independent two-scorer audit reproduced the same coverage, severe error count and per-track AUC. The only demonstrated improvement so far is its response to the controlled drill depth perturbation. [Matrix parity audit](selective-dex-parity.json) · [Paired development scores](selective-dex.json) · [202 raw trajectories](selective-dex-trajectories.tar.gz)

The selective check also reproduced both frozen moving-camera SDK trajectories on every registered development slot. Across the two scenes all 1,565 returned matrices were bit-identical and all 5,407 missing outputs matched, including initialization and never-visible objects. The six visible objects in the first scene retained mean AUC 0.82712 and 815/927 post-initial publications. The five in the second retained 0.48395 and 569/835. Both runs had zero rotations over 90° in these two scenes. This completes the original-sensor transfer of the selective check across 202 DexYCB streams and 42 moving-camera slots. [Raw paired scores](selective-ycbm.json) · [Matrix comparison](selective-ycbm-parity.json) · [84 trajectories](selective-ycbm-trajectories.tar.gz)

### Rejecting a depth layer using previously measured object size

A public-input experiment estimates object size from the robust 3-D span of three consistent target views. If the current target ranges span more than 1.5 times that early size, and independent image cells support a nearer and a farther layer, it can discard the distant readings. The input contains only measured ranges, visible target masks and camera calibration. The range audit independently renders the annotated mesh and scores every original target measurement for which a reference surface exists.

On the 48 opened grasp streams, the filter removed 162,194 pixels. All 162,162 with a reference surface disagreed with it by more than 50 mm. They represent 21.0% of the 772,049 such discrepancies. Across **all 202 opened target streams**, it removed 370,550 reference-covered measurements. Of these, 163,931 differed by over 50 mm, and 181,765 were originally within 10 mm. Correct measurements were removed on seven other target streams. A nearer occluder can leave the actual target on the farther surface. This finding rules out unconditional use of the filter.

The frozen SDK was independently replayed on four modified sensor packets. On the drill, ADD AUC rose from 0.6513 to 0.8310 and coverage from 54 to 71 of 71. On the difficult scissors camera it fell from 0.3405 to 0.3272, with 37 versus 38 returned poses. The other scissors view moved from 0.8750 to 0.8775 at unchanged coverage. The pitcher remained at 0.9469. Both arms had zero severe rotations on these four streams. Each pixel change was reconstructed from public observations, and the scores were reproduced from the original annotations, complete pose streams and scoring mesh. [All-target range audit](extent-all-pixels.json.gz) · [Paired GPU pose scores](extent-score.json) · [Filtered GPU trajectories](extent-trajectories.tar.gz) · [Source range filter](rigid_extent.py)

### Protecting a previously observed farther surface

The revised filter requires the nearer layer to agree more closely with recent compact target ranges by a margin of one quarter of the measured span. If either an early or a recent compact target patch corroborates the distant surface at six separated cells and at least 20% of its sampled cells, the SDK retains the original sensor frame. All decisions use earlier or current public observations and one rule across targets. The two reference patches and three compact range medians have bounded storage.

Across all 202 opened development streams the revised filter removed 146,341 measurements on 20 streams. All 146,309 removed measurements with a visible annotated surface differed from it by more than 50 mm. That captures 5.27% of the 2,774,844 measured discrepancies above 50 mm. The remaining 32 removals lacked a scorable surface. There were zero removals among the 55,685,977 measured readings within 10 mm of the annotated mesh. These are correlated pixel measurements from the development recordings, some of which informed the rule. [Independent per-frame counts on every target](verified-extent-all-pixels.json.gz) · [Evaluator](score_extent_pixels.py)

Experimental SDK `1c2d339a206fc85ebcd77abc3e8dc15d848754a3` applies the filter to the original registered input. It preserves the original evidence hash in the returned pose and records the derived evidence hash, contributing target-view indices and rejection threshold. On the four opened GPU streams every output matrix and abstention matched the separately filtered packet experiment. The drill again reached 0.8310 AUC with 71/71 poses, compared with 0.6513 and 54/71 for the frozen SDK. Absolute ADD on drill frames 52 and 53 fell from 96.6 and 164.5 mm to 44.7 and 47.8 mm. Residual drift was already 43.8 mm at frame 51. The difficult scissors stream still lost one pose. The SDK reproduced the other scissors and pitcher results reported above. [GPU packet scores](verified-extent-score.json) · [Filtered-packet trajectories](verified-extent-trajectories.tar.gz) · [SDK input and pose audit](verified-extent-sdk-score.json) · [Registered-input SDK trajectories](verified-extent-sdk-trajectories.tar.gz) · [Verifier](verify_extent_live.py)

### Which consumer needs the corrected depth?

The four registered replays isolated a regression in planar-grasp recovery. When recovery consumed the filtered frame on the difficult scissors view, it added a frame-44 pose with 127.6 mm ADD and lost the original frame-50 and frame-53 poses (50.5 and 55.3 mm ADD). Both lost poses and the added one came from the same planar-grasp method.

Candidate `d5bfc50fcde699e242d8a92a77152f78047d558a` passes the filtered depth to registration and uses the original registered sensor frame for subsequent recovery and verification. On original input it recovered the baseline scores of both scissors cameras (0.34051 and 0.87500), kept the drill gain (0.83097 with 71/71 poses) and kept the pitcher result (0.94689). No rotations exceeded 90° on these four opened streams. Broader transfer is required. [All four SDK trajectories](registration-range-trajectories.tar.gz) · [Two-scorer audit and per-frame metrics](registration-range-scores.json)
