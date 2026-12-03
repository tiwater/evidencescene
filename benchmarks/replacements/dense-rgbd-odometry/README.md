# Direct raw-view RGB-D registration

## v3.2 accuracy comparison

Run `python score_accuracy_margin.py` from this directory to score the frozen v3.1 L4 receipts. Pass a release-suite output directory to score a fresh run. A sequence wins when its failure-inclusive ADD AUC strictly exceeds 1.10 times its BundleTrack comparator. The win-rate denominator includes every sequence whose cutoff is below 1.0. Sequences with a cutoff of 1.0 or higher are marked `ceiling_limited`. Every sequence contributes to its suite’s mean AUC. Coverage, severe errors, and SDK p95 latency accompany each sequence result.

For fusion experiments, `qualify.py --sdk --edges` and `eval_laval_release_candidate.py` accept `--volume-gate off|overlap|correspondences`. All three modes use the volumetric anchor when enabled. The overlap gate checks depth support before inserting a new view. The correspondence gate adds a check that volume refinement preserves or improves the fit to available feature measurements. Use separate output directories for each run.

In a paired RTX 4090 D replay, overlap gating produced identical trajectories to the default on both box sequences. The correspondence check raised cracker-box reorientation AUC from 0.91728 to 0.92946 and lowered sugar-box YaleHand AUC from 0.85072 to 0.83327. The default remains `off`. [Replay measurements and input hashes](../../receipts/v3.2-development/fusion-gates.json)

## Initial feasibility experiment

This feasibility experiment estimates object motion between masked RGB-D observations. It uses dense optical flow on an object crop, pairs valid depth samples, fits a rigid transform with progressively tighter residual cutoffs, and composes the transform with the reference pose. It retains one raw reference updated after eight frames, optionally with the last accepted view as a fallback. Tracking state is bounded independently of sequence length. The offline evaluator retains trajectories for scoring. Object models and annotated poses are used only after tracking.

| Sequence | Eight-frame reference AUC | With last-view fallback AUC | Composed-native AUC |
| --- | ---: | ---: | ---: |
| bleach0 | .400 | .669 | .707 |
| mustard0 | .105 | .117 | .914 |
| bleach_hard_00_03_chaitanya | .078 | .619 | .888 |

All scores are failure-inclusive ADD recall AUC to 100 mm, using the same inputs and frame-zero gauge as the [previous benchmark](../rgb-anchor-evaluation/README.md). The raw-view fallback publishes 33 of 40 bleach0 poses in frames 161–200, including zero above 90 degrees. It abstains at 165. On mustard0 it publishes every post-initialization frame yet has mean ADD of 134.48 mm. The fallback improves coverage while leaving accumulated error largely unchecked.

The next falsifiable change is to retain a bounded set of raw observations spanning distinct views. Test independent non-adjacent matches and cycle consistency before trusting a chain of local motion estimates. Measure both incorrect publication and prolonged loss on the three frozen sequences, then test untouched objects before making a generalization claim. This prototype assumes benchmark object masks. Deployment testing requires predicted masks and a separate peak-memory measurement.

Reproduce either arm with the original evaluation checkout, registered sequence directory and matching CAD point file. Add --short-edge to enable fallback.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 replay.py \
  "$SOURCE/benchmarks/replacements/2026-11-27-frame-to-model-icp" \
  "$DATA/bleach0" "$DATA/models/021_bleach_cleanser_points.xyz" "$OUTPUT"
```

The receipts directory contains all six complete trajectories and their scores. Composed-native scores and input hashes are in the [reference receipts](../rgb-anchor-evaluation/receipts/references.json).

## Older-view consistency trial

Run with both --short-edge and --older-view to retain one additional raw reference. At anchor replacement, the alternative transform must agree with the local estimate within 8 degrees and 12 mm at the observed object center. Ground truth is used only for scoring. Failure-inclusive ADD AUC changed from .669 to .628 on bleach0, .117 to .116 on mustard0, and .619 to .605 on the hard bleach sequence. This short-baseline consistency check provides no improvement on the three fixed development sequences. All trajectories are under receipts/older-view.

## Frozen multiview candidate and qualification split

The landmark trial tracks depth-backed corners from the last accepted observation and up to three nearby raw views. Direct refinement minimizes robust depth and intensity residuals against the observed views. The recovery arm seeds translation from visible foreground depth when both sparse registration and dense flow fail, and verifies support against a raw view before accepting the estimate. All arms run causally on CPU. They use reference masks on the three development sequences below. The evaluator loads object geometry and annotated poses after tracking.

| Failure-inclusive ADD AUC to 100 mm | Landmark views | + direct refinement and flow fallback | + depth-seeded recovery | Composed-native BundleTrack |
| --- | ---: | ---: | ---: | ---: |
| bleach0 | .5451 | .7624 | .7635 | .7072 |
| mustard0 | .8541 | .9263 | .9263 | .9142 |
| bleach_hard_00_03_chaitanya | .6585 | .7116 | .8958 | .8875 |

The recovery arm published 657/662, 736/736, and 439/440 post-initialization poses in table order. The corresponding BundleTrack counts were 655, 736, and 438. Raw trajectories and scorecards are under receipts/landmark-views, receipts/direct and receipts/recovery. Use replay.py with --landmark-views, adding --direct and then --recover for the latter arms.

Freeze the recovery arm before evaluating the remaining six sequences and all nine cached SAM 2 mask sequences. The cracker, sugar and tomato objects were excluded from candidate development. Report paired sequence-level scores, the equal-sequence mean, all published rotation errors above 90 degrees, coverage, tracker update latency and resource accounting. The acceptance comparison is against composed-native BundleTrack on matching inputs. Results against other methods require independent evaluation.

## External object check

Freeze the CPU patch-keyframe SDK candidate and the exploratory edge-refinement arm before inspecting DexYCB results. Evaluate every object in the cached 74-frame second-camera action (IDs 1, 13 and 15), passing raw per-object masks to each adapter. Use the published model points in meters, initialization-frame gauge, and all annotated post-initial frames. An unavailable output contributes zero. This archive compares against the earlier single-object BundleTrack build recorded with the action. Objects are new to tracker development. They share one camera and action, so the three trajectories are correlated.

## Full paired evaluation

The CPU implementation accepts one registered RGB-D frame and object mask at a time. Its local tracker registers depth-backed corners to retained raw views. Every eighth frame, and upon local failure, the backend also checks calibrated object crops against earlier keyframes using mutual descriptor matches, bidirectional subpixel flow, and metric depth agreement. A fixed bank retains at most 48 local keyframes and 48 descriptor keyframes, plus the current views. Historical local keyframes release their full depth grid when a newer view takes over. Edge refinement adds up to 64 keyframes of depth-backed silhouette and interior edges. Both configurations use the same parameters on every object.

| Equal-sequence mean failure-inclusive ADD AUC | CPU patch keyframes | CPU with edge refinement | Paired BundleTrack | Post-initial scored frames |
| --- | ---: | ---: | ---: | ---: |
| YCBInEOAT, nine reference-mask sequences | .8856 | .8790 | .8555 | 7,440 |
| YCBInEOAT, same nine with cached SAM 2 masks | .8815 | .8919 | .8682 | 7,440 |
| Laval, three sensor sequences scored with Vicon | .8405 | .8748 | .8741 | 701 |
| DexYCB, three new objects in one 74-frame action | .9644 | .9725 | .9246 | 219 |

Each available pose earns max(0, 1 − ADD / 100 mm) after aligning the initial camera-from-object gauge exactly once. Missing post-initial poses earn zero. The two YCB mask conditions replay the same frames. The nine reference-mask sequences yielded 7,402 poses from each CPU configuration and 7,364 from BundleTrack. The predicted-mask counts were 7,408 and 7,366. Neither CPU configuration published a rotation error exceeding 90° in any of the four rows. BundleTrack published one on predicted masks. This count covers every returned pose. It does not estimate a probability of correctness.

The edge-refined configuration led on seven of nine reference-mask sequences and eight of nine predicted-mask sequences. Resampling the five YCB object identities together with all their sequences puts the descriptive 95% percentile interval for the mean paired AUC difference at [.0119, .0327] and [−.0009, .0432], respectively. The predicted-mask average advantage is sensitive to object mix. In particular, tomato under predicted masks scored .8552 against .8860. Laval is effectively tied overall. Clock-hard scored .8398 against .8958. DexYCB used the archived single-object BundleTrack build. The edge-refined candidate gained most on power drill (.9941 vs .8560), and slightly trailed on bowl (.9290 vs .9315). Results cover selected public inputs and physically measured Vicon trajectories only where specified.

**Development history.** Freeze 35501f1 preceded inspection of the remaining YCB objects. That initial candidate averaged .8133 with reference masks and .8790 with generated masks. The damaged depth support on cracker and accumulated rotation on tomato informed later changes. All nine YCB sequences and Laval now serve as diagnostic comparisons. Both CPU configurations were fixed before the DexYCB object check at 3229552. DexYCB uses fitted annotations and rendered masks from one short action. The CPU LoFTR ablation in receipts/loftr used an invalid depth warp under OpenCV 4. Use receipts/loftr-f32 for its corrected results.

**Reproduction.** From this directory run the following against the inputs configured by the public suite. Repeat for each sequence and both mask conditions. All CPU runs use one OpenCV thread. The keyframe-only arm uses the same commands with the edge flag omitted. Each scorecard records the candidate and comparator scores, input/model digests and the checksum of the archived comparison trajectory. Local update times from the exploratory arms cover registration. SDK runs include hashing and retained-history generation. Numeric timing comparisons across historical runs depend on the software environment and machine load.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python qualify.py bleach0 generated /tmp/es-bleach --sdk --edges
python qualify_laval.py clock-hard /tmp/es-clock --sdk --edges
python qualify_dex.py "$DEX_ACTION_ARCHIVE" "$DEX_MODELS" /tmp/es-dex --edges
python summarize_qualification.py receipts /tmp/es-paired-summary.json
```

[Full per-sequence aggregates and object-level differences](receipts/summary.json) · [Patch trajectories and scorecards](receipts/patches/) · [Edge-refined trajectories and scorecards](receipts/edges/) · [Initial frozen qualification](receipts/qualification/)

**SDK entry point.** Supply one backend per calibrated camera/object stream. Its return value includes the camera-local pose, input evidence hash, and retained observations. It can be passed directly as the poses owner to ObjectCentricObservationSession. The SDK enables the evaluated edge refinement by default.

```python
from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend

poses = MultiviewRgbdBackend()
try:
    for frame in registered_rgbd_frames:
        observation = poses.track_registered(frame)
        consume(observation)
finally:
    poses.close()
```

### Known wrong lock and confidence evidence

On bleach frames 161–200 the previous frame-to-model ICP implementation returned 35 of 40 poses. All 35 exceeded 90° of gauge-aligned rotation error, averaging 125.45°. Carrying the last result through the five unavailable frames reproduces the earlier diagnostic at 117.93° over all 40. Its mean inlier ratio over this window was 0.961. Patch keyframes and edge-refined keyframes both returned all 40, with mean errors of 9.42° and 10.99°. [Replay inputs, source checksum, and segment diagnostics](receipts/bleach-wrong-lock/)

Set `verify_pose=True` to include an optional `appearance_depth_check`. It reports spatially distributed descriptor and depth agreement through up to three links back to the initial observation, including the matching anchor's input hash. It supplies positive evidence only for qualifying views. On predicted YCB masks it supported 1,522 of 7,440 post-initial frames with edge refinement, with a maximum verified error of 9.28°. It marked all 35 incorrect legacy ICP results in the known wrong-lock window unsupported. It also withheld support on all 40 corrected CPU poses in that window. The check shares appearance features with the CPU tracker, and its low coverage limits its use as a publication gate. The benchmark reports every returned pose regardless of that flag. Latency measurements use the default setting with this optional check off.

### Replaying the SDK

The registered SDK produced exactly the same sequence of returned 4×4 transforms and unavailable markers as the algorithm harness on every one of the 24 comparisons per configuration. The comparison checks all pose payloads, score fields, source identities and comparator hashes. On the local 5090 host, the nine predicted-mask SDK replays had median sequence p50/p95 update times of 12.42/26.95 ms for the patch configuration and 18.79/33.75 ms with edges. Historical BundleTrack timings on the matching input sequences were 56.54/79.59 ms. These numbers include registered tracking, evidence hashing and retained-history assembly. Camera decoding, segmentation and downstream surface updates are outside the timed region. On the nine predicted-mask sequences the edge-refined SDK processes peaked at 134–146 MiB RSS. On the three 1080p Laval replays they peaked at 445–463 MiB. [Trajectory parity checks and SDK-level scores](receipts/sdk-parity.json)

```sh
python check_sdk_replays.py
python check_wrong_lock.py "$LEGACY_ICP_CHECKOUT" /tmp/es-bleach-lock
```

The [Colab replay notebook](../../colab/paired_pose_tracking.ipynb) restores immutable per-sequence input ZIPs from a private Drive, runs the registered SDK under both mask conditions, and copies each completed score and trajectory back to Drive. Its optional native cell runs each backend on the same GPU host using an installed pinned runtime. Code and data archives are separately content-addressed. The notebook's cached-input replay was also exercised locally in a clean work directory on the complete bleach0 sequence in both mask conditions.

### Same-host Colab resource comparison

On a private Colab Tesla T4 with a 2.00 GHz Xeon CPU, the edge-refined SDK and composed-native BundleTrack ran in separate processes on identical RGB, depth, calibration and reference-mask files for all 663 bleach0 frames. The edge configuration returned 658/662 post-initial poses with ADD AUC .8362. The fresh BundleTrack run returned 655/662 with AUC .7150. Both recorded zero rotation errors above 90°. The archived native result on the same sequence was .7033, so the accuracy comparison here uses the new T4 trajectory.

| Full registered update on Colab | Edge-refined CPU | BundleTrack on T4 |
| --- | ---: | ---: |
| Median / 95th percentile (ms) | 57.55 / 110.80 | 230.61 / 284.27 |
| Linux process peak RSS (MiB) | 148.1 | 2,690.0 |
| Sampled process GPU allocation (MiB) | 0 | 3,446 |

Latency excludes the initialization frame, image decoding, mask generation and downstream surface fusion. RSS includes startup and native dependencies. GPU allocation was sampled by PID at intervals of at least 250 ms. The T4 required recompiling the pinned CUDA device library for SM75. The host C++ and CPython binding checksums match the published SM120 build. One machine and one sequence constrain the resource comparison. The two backends use different algorithms and execution devices. [Same-host trajectories, resources, and independent score](receipts/colab-t4/paired-score.json) · [Native binary and input provenance](receipts/colab-t4/native-build.json)

A separate patch-only repeat, after both comparison arms finished, returned the same pose values and statuses on all 663 frames as the first patch run. Its update p50/p95 was 44.08/91.03 ms with 146.6 MiB peak RSS. The first patch run overlapped native dependency startup and took 59.53/130.63 ms. The edge and BundleTrack timing rows above were collected serially after setup. [Repeat measurement](receipts/colab-t4/candidate-repeat.json) · [Colab environment](receipts/colab-t4/environment.json)

## GPU registration and matched-device replay

Install the CUDA 12 extra with `pip install 'evidencescene[cuda12]'`. Select the accelerator with `MultiviewRgbdBackend(edge_refinement=True, device="cuda")`. An explicit CUDA request fails if the runtime cannot initialize. The default device selection for this backend uses CUDA when available. Depth conditioning, mutual descriptor matching, dense RGB-D registration and edge registration execute on the device. SIFT extraction, sparse optical flow, PnP, the small pose solve and evidence bookkeeping run on the host.

On the RTX 5090 and Ryzen 7 9800X3D, separate processes replayed the 663 reference-mask bleach0 frames with one OpenCV thread. CUDA reduced median registered-update time from 12.98 to 8.21 ms and p95 from 21.62 to 18.35 ms. Each arm returned 658 of 662 post-initial poses with .83618 failure-inclusive ADD AUC. Process RSS rose from 137 to 435 MiB and sampled GPU allocation from 0 to 514 MiB. The GPU already had 31,487 MiB allocated when measurement began. Per-frame latency includes transfers and synchronization and excludes initialization, input decoding, mask generation and fusion. [Trajectories and resource measurements](receipts/5090-cuda/paired-score.json)

All nine sequences were replayed with both devices under both mask conditions. The matched native comparator is the archived RTX 5090 run on the same inputs. Latencies below are medians of sequence medians, and AUC weights each sequence equally.

| YCB mask source | SDK CPU AUC | SDK CUDA AUC | BundleTrack CUDA AUC | SDK CPU p50 | SDK CUDA p50 | BundleTrack CUDA p50 |
|---|---:|---:|---:|---:|---:|---:|
| Reference | .8790 | .8864 | .8555 | 19.85 ms | 9.65 ms | 50.03 ms |
| Shared SAM 2 | .8919 | .8918 | .8682 | 19.15 ms | 9.39 ms | 56.54 ms |

The CUDA SDK scored higher than the native comparator on seven reference-mask sequences and eight SAM 2 sequences. The five-object descriptive interval for the mean difference crosses zero for SAM 2 masks. On shared masks the largest per-sequence absolute CUDA-to-CPU AUC change was .00050. [Full comparison and device deltas](receipts/cuda-device-comparison.json)

To repeat the accuracy comparison, run these commands from this directory with the public-suite inputs installed. Substitute each of the nine sequence identifiers and both mask conditions. The summary verifies the input, model and archived comparator hashes across device arms.

```sh
python qualify.py bleach0 reference receipts/sdk-cpu-paired/reference/bleach0 --sdk --edges --device cpu
python qualify.py bleach0 reference receipts/sdk-cuda-edges/reference/bleach0 --sdk --edges --device cuda
python summarize_devices.py
```

Reference-mask bleach-hard illustrates why full trajectories matter when checking CPU/CUDA agreement. The first CPU-to-CUDA relative rotation over 1° occurs at zero-based frame 343. All final 98 frames exceed 5° separation, peaking at 23.14°. Independent reference scoring favors the CUDA trajectory (.88982 vs .82894). With shared SAM 2 masks, the maximum CPU-to-CUDA rotation separation on the same video is .294°. The two implementations use different numerical reductions and correspondence searches. These measurements establish divergence and its score impact. They do not isolate its cause.

On the three 1080p Laval sequences, CUDA returned all 701 post-initial poses and averaged .8747 ADD AUC against .8741 for archived BundleTrack. Clock-hard favored BundleTrack (.8436/.8958) and Cookiejar favored the CUDA SDK (.8639/.8133). On the three DexYCB objects from one 74-frame action the means were .9725/.9246.

## Second-subject DexYCB check and remaining accuracy gaps

The frozen default tracker was also evaluated on a different subject and grasp action (20200813_154103, camera 932122060861, mug). The two backends received the same 74 registered frames and raw object masks. The CUDA SDK scored .91594 failure-inclusive ADD AUC and returned 73/73 post-initial poses. Archived BundleTrack scored .82734 and returned 68/73. Both had zero published rotation errors above 90°. DexYCB uses fitted pose annotations and rendered masks. [Trajectory, input and mesh checksums](receipts/sdk-cuda-subject02-mug/score.json)

Across the original 24 scored conditions, the five ADD AUC deficits against BundleTrack were Clock-hard (.05219), shared-mask tomato (.03075), reference-mask cracker reorientation (.00952), DexYCB bowl (.00241), and reference-mask bleach-hard (.00084). On Clock-hard the mean gauge-aligned rotation errors over frames 170–202 were 16.0° for the SDK and 6.0° for BundleTrack. The mean translation errors were 13.4 and 12.3 mm on those frames.

Two development ablations used identical inputs and the CUDA SDK. Matching descriptors every fourth frame against up to four nearby anchors raised Clock-hard AUC from .84362 to .84653 but lowered Clock-full from .91650 to .91149. Adding two robust reprojection and depth least-squares iterations after the sparse metric fit raised Clock-hard to .84759 and shared-mask tomato to .86110 (default .85521), while lowering Cookiejar from .86390 to .83469. The SDK default uses the evaluated configuration in the full comparison above.

The two largest deficits grow late in each recording. Over Clock-hard frames 1–34, mean rotation error was 3.2° for the SDK and 3.5° for BundleTrack. Over frames 170–202 the means were 16.0° and 6.0°. On shared-mask tomato, frames 1–218 gave 1.9° and 2.7°, rising to 59.1° and 34.6° over frames 1091–1307. Translation is measured at the annotated object origin. Both arms use a single frame-zero alignment. [Six contiguous windows per sequence, pose digests and missing-frame counts](receipts/pose-gap-segments.json)

### Experiments on rotation drift

Two development variants illustrate the trade-off between sequences. Jointly fitting correspondences from multiple accepted descriptor anchors on CUDA raised shared-mask tomato AUC from .85521 to .86861 and preserved Clock-hard at .84362. On shared-mask bleach0 it lowered AUC from .86883 to .84010. The CPU plane-constraint variant stored up to 16 observed facets in the initial camera gauge. Adding normal and offset residuals raised matched CPU Clock-hard from .84365 to .87527, while Cookiejar fell to .75267. Native BundleTrack scored .89581 and .81327, respectively. Both variants return all 202 Clock-hard post-initial poses. Replaying the metric-facet variant with CUDA registration gave .87644 on Clock-hard but .74405 on Cookiejar, including 41 published rotation errors exceeding 90°. The frozen default had zero such errors on Cookiejar. [Trial scorecards and trajectories](receipts/geometry-trials/)

The joint-fit implementation is commit fb80e2a on experiment/es-rqk-multiview-fit. The metric-facet implementation is commit 996d73d on experiment/es-rqk-plane-constraints. Use the registered SDK replay with edge refinement and the device indicated above. These are development runs on inspected sequences.

### Moving-camera transfer to YCB-M

The frozen default was also replayed on three object tracks from two static tabletop scenes recorded by a moving RealSense R200. These recordings were outside tracker tuning. We used the archived comparison’s original frame-one starts for both backends, the same rendered masks, integer-millimeter depth, and object meshes in meters. Each object contributed 169 post-initial poses. The input loader checks the publisher archive hashes, and the rescorer checks both the input receipts and the published comparator’s failure-inclusive ADD AUC.

| Object | SDK CPU | SDK CUDA | Archived BundleTrack CUDA | Poses returned, SDK CUDA / BundleTrack |
|---|---:|---:|---:|---:|
| Bowl | .84775 | .85064 | .71027 | 169 / 156 |
| Wood block | .90119 | .90116 | .81550 | 169 / 154 |
| Cracker box | .95216 | .95216 | .89368 | 169 / 159 |

The bowl and block share a camera trajectory. Object poses are fitted annotations, and masks come from model rendering. This experiment measures agreement with those references under camera motion. [Per-object scorecards and trajectories](receipts/ycbm-default/) · [Reproduction script](qualify_ycbm.py)

On shared-mask tomato frames 1091–1307, the SDK’s mean absolute object-frame rotation-vector components were 7.3°, 5.0°, 58.1° along x, y and z. The model’s long axis is z. The mean error at the object origin was 3.7 mm for the SDK and 10.1 mm for BundleTrack. This late deficit is primarily axial rotation on the labeled tomato can. These components use the initial gauge correction for each backend. [Frame-aligned error decomposition](receipts/pose-gap-segments.json)

The CPU depth conditioner processes the bounding rectangle of the input mask with an eight-pixel halo. On five registered Clock-hard frames at 1920×1080, the median for this operation fell from 16.45 to 1.46 ms. At 640×480 on five bleach0 frames the medians were 1.55 and 0.20 ms. Each arm had 40 timed calls per resolution with alternating order after warm-up. Full CPU pose lists for Clock-hard, Clock-full and Cookiejar matched those from uncropped conditioning frame by frame. These timings cover mask morphology and depth filling. [Paired timings](receipts/depth-conditioning/cpu.json) · [Reproduction](compare_depth_conditioning.py)

The CUDA depth conditioner also limits morphology to the object neighborhood. Its synchronized median fell from 3.03 to 2.52 ms at 1920×1080 and from 0.36 to 0.27 ms at 640×480. At the smaller resolution p95 rose from 1.12 to 1.22 ms. The optimized CUDA path reproduced every pose entry on the three Laval sequences and bleach0. [CUDA microbenchmark](receipts/depth-conditioning/cuda.json)

We also timed the complete registered update in two fresh-process pairs with opposite run order on the shared workstation. On Clock-hard the median of the per-run p50s fell from 64.81 to 58.23 ms on CPU and from 40.55 to 39.30 ms on CUDA. CPU p95 rose from 78.82 to 88.59 ms. CUDA p95 fell from 52.30 to 51.84 ms. On bleach0 the CPU and CUDA p50s moved from 13.67 to 13.13 ms and from 8.46 to 8.19 ms, respectively. Input and trajectory hashes matched within each device. [Full-update runs and hashes](receipts/depth-conditioning/registered-update.json)

### Geometry variants across mask sources

Weighting a facet’s orientation constraint by the spatial support of its verified optical flow raised Clock-hard ADD AUC from .84362 to .85763. Cookiejar retained its .86390 AUC and had zero published rotations over 90°. Across all nine YCBInEOAT sequences, reference-mask mean AUC improved from .88636 to .89042, while generated-mask mean fell from .89180 to .88721. Persisting individual flow landmarks across frames also improved reference-mask CUDA mean (.88774), but reduced generated-mask CUDA mean (.89015), including a .02201 loss on generated-mask bleach0. Both variants remain experimental. [Per-sequence scores](receipts/geometry-trials/supported-planes-and-persistent-landmarks.json)

A second Clock-hard CPU comparison pinned both arms to the same logical CPU and alternated order across four pairs. Median per-run p50 moved from 61.68 to 52.48 ms and p95 from 76.29 to 66.93 ms. All eight runs produced identical pose and input hashes. CPU affinity changed the observed tail-latency result on this workstation. [Affinity-controlled runs](receipts/depth-conditioning/registered-update-pinned.json)

### Same grasp under two DexYCB camera views

An independent replay audit verified the color, metric depth, eroded target mask and intrinsics at all 444 archived native tracker calls across six scorecards. It recomputed both trajectories' ADD AUC, coverage and severe rotation counts directly from the fitted annotations and checksum-bound scoring geometry. These scorecards cover five distinct combinations of session, camera and target. The second-camera bowl appears under two scoring meshes, with identical SDK trajectories on all 74 frames. Across the distinct tracks the SDK had higher AUC on the can, drill and mug. BundleTrack had higher AUC on both bowl views. The recordings come from two grasp actions. [Independent verifier](audit_dex_replays.py) · [Per-scorecard audit](receipts/dex-camera-pair/boundary-audit.json)

Both devices replayed the original raw object mask and registered RGB-D observations for the publisher-designated bowl in action 20200709_150906. Using the same textured mesh in both cameras, the CUDA SDK scored .93709 versus archived native BundleTrack .94986 for camera 932122060861, and .92881 versus .93338 for camera 932122062010. Both backends returned all 73 post-initial poses in each camera, with zero rotations above 90°. The cameras observe the same motion and share fitted annotations. The first view overlaps the multi-object experiment above, which uses a different mesh point sample and native replay. [Two-camera scorecards and trajectories](receipts/dex-camera-pair/)

A bounded graph of relative depth-backed registrations between retained raw keyframes improved generated-mask tomato from .85521 to .87047. Across all nine sequences on CUDA the generated-mask mean rose from .89180 to .89247, while the reference-mask mean fell from .88636 to .87910. Reference-mask bleach-hard fell to .82302. The graph remains experimental (commit f7dd37b on experiment/es-rqk-anchor-graph). [Per-sequence results](receipts/geometry-trials/anchor-graph.json)

### Independent three-way Colab GPU comparison

Three isolated processes replayed the same 663 reference-mask bleach0 frames sequentially on one private Colab Tesla T4. Update timing excludes decoding, mask generation, initialization and downstream fusion. Memory is peak worker RSS and sampled GPU allocation. Independent scoring checked all timestamps and pose hashes, aligned each trajectory at frame zero and assigned zero to missing post-initial poses.

| Implementation | ADD AUC | Poses | Rotation >90° | p50 (ms) | p95 (ms) | Peak RSS (MiB) | Sampled GPU (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene CPU | 0.83618 | 658/662 | 0 | 50.34 | 92.89 | 148 | 0 |
| EvidenceScene CUDA | 0.83618 | 658/662 | 0 | 31.79 | 64.82 | 461 | 114 |
| BundleTrack CUDA | 0.71928 | 655/662 | 0 | 228.99 | 275.85 | 2719 | 2750 |

[Scoring and resource receipts](receipts/colab-cuda/paired-score.json) · [Environment and trajectory files](receipts/colab-cuda/)

### Paired condition counts

Across 28 paired conditions (18 YCB sequence/mask combinations, three Laval trajectories, four DexYCB object tracks and three YCB-M tracks), the CUDA SDK led BundleTrack on failure-inclusive ADD AUC in 23 and trailed in five. Pose availability was higher in 19, equal in eight and lower in one. On reference-mask sugar-box YaleHand the SDK missed frames 963 and 964 while BundleTrack missed frame 965 (zero-based). The count of published rotation errors above 90 degrees was lower in one condition and equal in 27. Some conditions share recordings, objects or fitted annotations. [Per-condition differences](receipts/paired-condition-outcomes.json)

Requiring shared depth-backed flow correspondences for facet association (experimental commit 8b019ce) produced CUDA means of 0.88758 under reference masks and 0.89111 under generated masks across nine YCB sequences. The default scored .88636 and .89180 under these conditions. [Paired facet association replay](receipts/geometry-trials/linked-planes.json)

When scoring each 16-frame relative motion from its own starting pose, the largest Clock-hard rotation gap occurs on frames 48–64 (SDK 12.07°, BundleTrack 4.79°), followed by frames 80–96 (9.46° and 2.92°). On generated-mask tomato the largest paired gap occurs on frames 816–832 (15.01° and 10.20°). These are disjoint relative-motion diagnostics. Absolute trajectory scores retain the single frame-zero gauge. [Intervals for both backends](receipts/pose-gap-segments.json)

### Evaluation partitions and candidate selection

YCBInEOAT, Laval and the previously scored DexYCB and YCB-M tracks are development evidence for subsequent tracker changes. This includes examples used to diagnose missing poses, error windows, mask sensitivity and resource use. Replaying these examples on another GPU tests reproducibility. They cannot establish generalization for changes informed by them.

Before examining new YCB-M outcomes, we fixed a scene-level split using archive member names. Two previously opened scenes are excluded. All camera frames, objects and clutter variants with the same numeric scene identifier stay in one group. Remaining groups are ordered by SHA-256 of the UTF-8 string `EvidenceScene RGB-D scene split`, a newline, and the numeric group identifier. The first three groups provide one prospective validation of recovery commit 84f214c against control f6827e8. The next nine groups are reserved for the final comparison. Other groups are available for development. [Committed partition and source checksum](receipts/ycbm-scene-split.json)

The validation includes each target visible in the supplied reference masks, from its first visible frame through the end of the recording. Both arms receive identical RGB, integer-millimeter depth, raw mask and intrinsics. Use the same parameters across objects and scenes. Record initialization failures, abstentions, poses added or lost, changes to previously published poses, severe errors, failure-inclusive ADD AUC and the number of targets on which recovery activates. A trial without recovery opportunities provides no evidence for recovery quality. Expose pose annotations and object meshes to the scorer only. Keep validation outcomes with the frozen candidate. Any subsequent change informed by those outcomes requires fresh evidence. Open the reserved scenes only after freezing the final tracker, comparator and scoring protocol. Pin both implementations and their configurations before the first final replay. The SDK solver consumes the current RGB image, depth, mask and intrinsics. Stream names, object identities and evidence hashes serve bookkeeping only. Apply the same initialization, thresholds and failure accounting to every target within each arm. Publish all reserved outcomes, including initialization failures. If those outcomes inform another change, evaluate that change on new scene groups.

The frozen read-only recovery candidate returned three additional poses in the 18 development sequence/mask conditions. All were under reference masks. The newly returned rotations had errors of 8.0°, 23.7° and 62.9°; their ADD errors were 15.5, 35.7 and 40.5 mm. Existing poses agreed within absolute matrix tolerance 1e-10, and neither arm lost any of the original publications. The sugar-box YaleHand sequence informed this change. These results illustrate why a gain in availability or in ADD AUC alone is insufficient evidence for promoting this recovery rule. [Every condition and added frame](receipts/geometry-trials/read-only-recovery-development.json)

On the three preregistered validation scenes, 16 object tracks became visible. Three initialized at first visibility. In 12 of the other 13 tracks the first mask contained no positive depth. The frozen default returned 2,009 poses after first visibility and the recovery candidate returned 2,020 across all post-initial frames, including frames lacking reference. Only 164 of 2,633 annotated post-initial target frames per arm could be scored in the required initial gauge. All 11 additional returns occurred on tracks without that initial gauge. The experiment provides no measured gain in accuracy or scored coverage from the additional returns. It compares two EvidenceScene implementations. The nine reserved test scene groups remain unopened for scoring. [Per-target scores and both trajectories](receipts/ycbm-prospective-validation/) · [Validation runner](ycbm_validation.py)

To reproduce the prospective comparison, run `ycbm_validation.py prepare ARCHIVES WORK` once. For each arm extract the partition manifest’s pinned implementation with `git archive COMMIT evidencescene` into an empty source directory. With that directory as `PYTHONPATH`, run `ycbm_validation.py run WORK/inputs OUTPUT/ARM` in a CUDA-enabled environment. Use arm names `control` and `candidate`. Then run `ycbm_validation.py score WORK ARCHIVES OUTPUT`. The scorer checks complete per-target receipts from both arms. It keeps late initialization and missing reference counts explicit.

For the BundleTrack comparison on these previously examined moving-camera scenes, run one process per scene, target and backend. Enumerate every target from the prepared scene's object settings, including targets that never appear. Use `run WORK/inputs OUTPUT/control --backend bundletrack --scene SCENE --target TARGET` and the same command with `OUTPUT/candidate --backend sdk-cuda`. Both consume identical registered observations beginning at first visibility, including a first mask with zero positive depth. The digest covers calibration, original frame indices and the RGB, depth and mask arrays. The scorer requires matching digests and VM boot IDs for native pairs. A worker exit without a complete trajectory leaves that condition incomplete. The score command uses the local annotations and model archive after both trajectories have been saved.


### Procedural check of depth-only initialization

All RGB pixels in this CPU development diagnostic have the same value. Three seeds each produce a moving asymmetric solid, the same motion with 12% randomly missing depth, a sphere, a front-facing plane and an empty-depth control. The experimental depth initializer registers measured points to its immutable first surface after checking the conditioning of point-to-plane motion constraints at two spatial scales. No model geometry enters the tracker.

The default returned no poses. With symmetric differences over available pairs (experimental commit 94d0426), the tracker initialized all three asymmetric solids at the first frame. It returned 69/69 post-initial poses on intact depth and 67/69 with missing samples. Worst returned rotation and object-origin errors were 0.24° and 0.23 mm on intact depth and 0.46° and 0.43 mm with missing samples. It abstained throughout all nine sphere, plane and empty-depth trials. Requiring a complete neighborhood gave zero scorable poses on the missing-depth trials. Local plane fitting gave 23/69 scorable poses on both intact and missing-depth trials. These are synthetic development results, with the alternatives evaluated on the same generated inputs. [Per-seed scores, input hashes and experimental commits](receipts/geometry-trials/textureless-depth-synthetic.json) · [Generator and SDK replay](geometry_capture_synthetic.py)

The first development group in the preregistered YCB-M manifest contains three clutter variants of the same four-object set. We ran both geometry initializers (d4b0b20 and 94d0426) and the RGB-D SDK control (1b9a192) on all 12 visible object tracks. Neither geometry initializer activated. Both candidates reproduced every returned control pose and the control's 1,720 raw post-initial returns. Only 469 of 1,971 annotated post-initial target frames had a returned pose in the required first-visible gauge. The synthetic improvements did not transfer to these recordings. [Per-track activation, initialization and scores](receipts/geometry-trials/development-clutter-depth.json)

A follow-up applied the same depth registration after the primary tracker abstained, using its last measured surface as a read-only reference (bca4d74). It added zero poses on the clutter development group. Among the 280 observations with no primary pose from first visibility onward, 21 had no object mask and one had no positive masked depth. For all 258 others the current depth image alone failed the surface sampling or two-scale normal consistency check. No correspondence search could establish a six-degree-of-freedom measurement under these criteria.

### Linking delayed initialization to the first visible image

On the three clutter development recordings, eight visible tracks first returned a metric pose on frame one. A causal diagnostic used the first RGB image and mask as bearing observations and measured depth from the later frame. It fitted a perspective pose on spatially separated training cells and checked reprojection on held-out cells. With a fully depth-supported 3×3 neighborhood it found no links. Sampling individual measured depths inside the mask produced two links. For the power drill the object-origin and rotation errors were 6.99 mm and 1.23° (identity baseline 7.14 mm and 1.69°). For bleach cleanser they were 13.62 mm and 1.98° (identity 4.23 mm and 1.61°). Pooling up to eight subsequent observations in the tracker’s metric frame produced one link, available only at frame eight, with 35.7 mm error against 4.2 mm for identity. The link estimates a transform between two camera-local tracking gauges. These development observations provide no basis for publishing a frame-zero pose retrospectively. [All attempts and availability frames](receipts/geometry-trials/delayed-gauge-links.json) · [Independent replay and scoring](delayed_gauge_link.py)

### Pose agreement under repeated texture

On nine procedural half-turns with asymmetric color or depth cues, the optional appearance/depth check supported all nine default CUDA poses although every rotation error exceeded 179.99°. A separate multiple-hypothesis experiment selected 43/45 clean asymmetric poses (maximum error 0.225°), but returned three severe errors among 44/45 noisy asymmetric poses. On a subsequent tilted and partly occluded plane stress it selected 19/24 asymmetric poses and withheld all 24 physically ambiguous ones. On 77 real development pairs spaced 15 frames apart the experiment scored 0.87016 failure-inclusive ADD AUC against 0.88010 for the primary. These results do not qualify the experiment for the default tracking path. [Frozen variants, all poses and failures](receipts/rotation-alias/)

### Depth uncertainty and the first usable reference

A sparse depth median beat archived BundleTrack on 24/28 development conditions, one more than the default. Its equal-condition mean AUC increased from 0.89874 to 0.89996. Across two additional preregistered development scenes it reproduced the default's 336/1,466 scorable frames and 0.20938 failure-inclusive ADD AUC. A directional depth filter also led on 24/28 conditions yet lost 0.11628 AUC on reference-mask bleach0. Neither result establishes general superiority. In a separate initialization experiment, ranking the existing Shi–Tomasi responses at depth-supported pixels added three first-visible initializations on those two scenes, gained zero scorable later frames and lost 465 raw pose returns. Two subsequent scenes, evaluated after freezing the candidates, yielded exactly 480/1,830 scorable frames and 0.24216 AUC for all initialization policies. The production SDK retains its existing measurement and initialization policies. [Scores, poses, frozen partitions and source patches](receipts/sparse-depth-precision/)

### Repeatability on the reference-mask bleach0 recording

All three Colab T4 native runs used matching BundleTrack library and binding checksums. Native ADD AUC was 0.71504, 0.71928 and 0.69960. After alignment to the same frame-zero reference, the maximum pairwise translation and rotation spreads over 655 mutually published post-initial frames were 4.64 mm and 4.49°. All three runs withheld the same seven post-initial poses. Within each SDK backend all 663 pose/status outputs agreed exactly across its available repeats (three CPU and two CUDA). The observed ranges describe this individual recording. The first two campaigns predate per-worker decoded input hashes. [Recomputed scores and spreads](receipts/colab-ycb-suite/bleach0-t4-repeats.json) · [Verifier](compare_colab_repeats.py)

### Independent Colab cracker-box reorientation replay

On a separate private Colab Tesla T4, all three implementations replayed the same 375 reference-mask cracker-box reorientation frames. This recording was selected because the archived BundleTrack trajectory was more accurate. Independent rescoring gave 0.92949 ADD AUC for EvidenceScene CUDA and 0.93843 for fresh BundleTrack CUDA, with 374/374 and 373/374 poses. Their median registered update times were 47.87 and 208.03 ms. The SDK used the bounded image operations. The resource receipts bind all three processes to one VM boot and their decoded inputs to the local scoring copy. [All trajectories and measurements](receipts/colab-cracker/)

| Implementation | ADD AUC | Poses | Rotation >90° | p50 ms | p95 ms | RSS MiB | GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene CPU | 0.92931 | 374/374 | 0 | 90.04 | 176.35 | 146 | 0 |
| EvidenceScene CUDA | 0.92949 | 374/374 | 0 | 47.87 | 98.82 | 454 | 116 |
| BundleTrack CUDA | 0.93843 | 373/374 | 0 | 208.03 | 289.13 | 2499 | 5084 |

Both timers surround the registered tracking call after image decoding and input construction. BundleTrack first checks the eroded mask outside its timer. When the mask is empty the driver skips the call and records zero elapsed time. The full-suite report gives the original all-frame percentiles and, for each recording, percentiles over the same frames on which both trackers were called. Both calculations exclude initialization. Failed calls retain their measured duration. All post-initial frames remain in the accuracy denominator. [Timing aggregation](summarize_cloud_suite.py)

### DexYCB test coverage

The existing bowl, mug, can and drill scorecards come from subjects 01 and 02. The publisher’s s0 test split uses subjects 03–10. For each subject it selects indices 4, 9, …, 99 of the 100 lexicographically sorted sessions and all eight cameras, giving 160 actions and 1,280 camera clips. The streaming cache builder checks that every selected action contains all registered color, depth and annotation files for every camera and frame. It packages one action at a time for trajectory replay from frame zero and records archive and shard digests. A populated cache alone provides no tracking score. Store these evaluation inputs independently of tracker development. [Publisher downloads](https://dex-ycb.github.io/) · [Pinned split definition](https://github.com/NVlabs/dex-ycb-toolkit/blob/64551b001d360ad83bc383157a559ec248fb9100/dex_ycb_toolkit/dex_ycb.py) · [Cache builder](cache_dex_s0.py)

For each selected action and camera, the tracking comparison includes every object ID listed in the action metadata. Both arms start at recording frame zero, use the same rendered segmentation mask and process every subsequent frame in order. Report the grasped-object subset separately when needed. Align at frame zero, score all annotated post-initial poses and assign zero ADD AUC contribution to unavailable estimates. A recording lacking an initial reference is marked unscorable with its annotated-frame count. This sequence-level experiment measures tracking on the official action split. The publisher's BOP task evaluates individual test targets under its own protocol.

`pack_dex_observations.py ACTION.tar CALIBRATION.tar.gz CAMERA CACHE` produces a content-addressed ZIP containing RGB, registered depth, segmentation IDs and camera intrinsics. It reads only the segmentation array from each original label file. Run `replay_dex_observations.py ZIP BACKEND TARGET OUTPUT.json.gz` in a separate process per backend and target with only this ZIP available. Use `sdk-cuda` and `bundletrack` on the same GPU host. Return the two trajectories to the local scorer and run `score_dex_pair.py ACTION.tar CALIBRATION.tar.gz CAMERA MODEL_DIRECTORY SDK.json.gz NATIVE.json.gz`. It decodes the original publisher inputs independently, verifies both workers' observation hashes and boot IDs, and then reads the fitted poses and scoring points. On the previously examined 74-frame action, all three CUDA trajectories reproduced their archived frame outputs exactly. These development checks supply no s0 test scores.

For the experimental grasp-motion replays at 2da2880 and 0bfaf9e, set `EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS` to the local torchvision `raft_small_C_T_V2-01064c6d.pth` file and `EVIDENCESCENE_BOOTSTRAP_MODEL` to the metric indoor depth-model directory. The flow model loads on demand and checks the full SHA-256 before inference. Pin the replay executable and adapter to the revision specified for the cohort, independently of the SDK revision. The project's 6-DoF tracking score includes abstentions and uses every labeled post-initial frame. The development scorer also reports the grasped target separately from stationary distractors. [Weights, SDK revisions and observation rosters](receipts/anchor-drift-development/transfer-protocol.md)


For an entire s0 subject, run `pack_dex_s0_subject.py SUBJECT_FOLDER CALIBRATION.tar.gz OBSERVATION_CACHE`. Its worker manifest enumerates each camera, frame count and target alongside its content-addressed packet. The manifest is published after all 160 clips have been packaged. Only these packets and their manifest need to travel to GPU workers.

The workers record hashes of the tracking sources and the relevant library versions. Native receipts also identify the pinned source, build binaries and weights. The scorer checks that both GPU workers occupied the same physical GPU. Save one native pair score at `SCORES/SUBJECT/SESSION/CAMERA/TARGET.json`. Run `summarize_dex_s0.py CACHE SCORES` after scoring the test split. It checks every expected camera and object against the cached action metadata, rejects mixed implementations and unexpected or missing score files, and reports track-weighted and frame-weighted AUC for all registered objects and for the grasped subset. It counts clips without the reference needed for a frame-zero comparison separately. Runtime summaries include every registered track, including those without usable pose annotations. They report the median across tracks of each post-initialization wall-time quantile and the maximum per-process peak RSS. Both GPU workers also query their own PID’s device allocation during replay and before teardown. The largest observed value is a sampled lower bound on the true peak. CPU receipts omit this measurement.

The DexYCB development timing sensitivity includes both native configurations on the same three camera clips and all ten registered targets. Use `bundletrack` for the primary comparison (window size 5, minimum keyframe interval 3). Use `bundletrack-online` for the supplementary pair (window size 3, interval 4, online logging). Both use pinned native weights, four-frame bundle adjustment, a feature resize of 320 and tracking only. The worker records the effective tracking configuration. Score the supplementary pair with `--comparator bundletrack-online`; both pairs share the CUDA SDK trajectory for each target.

For a mounted Drive or persistent results volume, stage the observation packet on local disk and run `replay_dex_clip.py PACKET PERSISTENT_RESULTS`. Each target runs in two isolated processes. A completed pair records both trajectory checksums and the actual worker GPU. Restarting the same command verifies completed output before reuse. A partial pair resumes on its original VM boot. On a new boot the runner retains the old partial and recomputes the pair. The independent scorer still checks the trajectories against the original observations and annotations.

### Same-host Laval replay

Prepare each action with `pack_laval_observations.py ACTION ACTION.tar`. The archive contains only RGB images, depth, shared SAM 2 masks and calibration. Run each of `edge`, `edge-cuda` and `bundletrack` with `paired_resources.py ARM ACTION RECEIPTS --masks sam2` using the extracted actions under `EVIDENCESCENE_LAVAL_CACHE_ROOT`. Return the receipts to the original-data host, then run `rescore_laval_cloud.py ACTION RECEIPTS SCORED`. The scorer verifies the decoded inputs, mesh and timestamps, aligns each trajectory at frame zero, and records missing estimates and matched update times. BundleTrack uses the existing Laval driver with its dataset-wide two-metre far plane. All three ordered observation digests reproduced the archived values across 704 decoded frames. A local 203-frame Clock-hard CUDA replay reproduced every archived pose and abstention.

### How much Laval drift comes from stored views?

On Clock-hard the ordinary CPU tracker scored .84365 failure-inclusive ADD AUC. Giving the local motion predictor the current Vicon pose scored .84141. After each emitted estimate, replacing only the poses used to store that frame's raw geometry raised AUC to .96557. Correcting just the local raw-view bank scored .95313, just the descriptor bank .84651, and just the edge bank .95200. Cookiejar was more sensitive to the local bank (.97611) than the edge bank (.87278), with .86431 for its control. Each perturbation can affect later view selection and association. Their differences cannot be added or attributed solely to pose fitting. These are privileged development diagnostics. The control on each trajectory reproduces the Colab CPU pose sequence within a maximum matrix-entry difference of 1e-9. [All interventions and trajectories](receipts/anchor-drift-development/oracle-development-only/summary.json) · [Diagnostic replay](diagnose_laval_anchor_drift.py)

The ordinary CUDA candidates receive RGB, depth, intrinsics and a mask. The scorer uses the original poses and geometry after tracking. A bounded 72³ projective distance field raised Clock-hard from .84362 to .88528 and Clock-full from .91650 to .93367. Cookiejar fell from .86390 to .82905. For comparison, the archived local BundleTrack trajectories score .89581, .91335 and .81327 respectively. The separate matched T4 comparator gives .89356, .91314 and .81113. These comparator runs have different trajectories. The local development experiment does not provide a same-host speed ratio against the Colab run.

Preserving individual landmarks across frames improved Cookiejar to .88072. On all nine YCBInEOAT recordings the equal-sequence reference-mask mean changed from .88636 to .88658 and the generated-mask mean from .89180 to .89052. Both arms led the archived comparator on 7/9 reference-mask and 8/9 generated-mask sequences. A connected-surface normal test produced .87490 and .89753, respectively. Independent planar proposals and the learned dense fallback each reproduced the three original Laval trajectories. [Frozen implementations, scorecards, trajectories and comparator hashes](receipts/anchor-drift-development/experiments.json)

The geometry-only volume led archived BundleTrack in 20/28 development conditions, with equal-condition mean AUC .89307. Adding surface intensity and its across-view variance improved this to 24/28 and .90139. The SDK control led in 23/28 with .89874, and BundleTrack averaged .86274. The textured candidate and SDK control each published 16,310/16,380 poses with zero rotations over 90°. Native published 16,176 with one severe rotation. Textured fusion gained wins on the DexYCB bowl and reference-mask bleach-hard, and lost reference-mask sugar-box YaleHand. Clock-hard, reference-mask cracker reorientation and generated-mask tomato also remained behind native. [All 28 paired scores](receipts/anchor-drift-development/textured-volume/all-conditions.json)

On two prospectively selected YCB-M development recordings, textured fusion and the production SDK each produced 336 scorable poses on 1,899 post-initial labeled frames. An RGB-based metric depth initialization subsequently produced 1,739 scorable poses on those recordings. Its frozen follow-up on two more development groups yielded zero scorable poses in 2,535 frames, as did the production control. Some first frames had hundreds of background depth readings spread across valid image cells, yet fixed-stride sampling skipped most of them. The initialization experiment treats RGB-inferred depth as a separate source. [Frozen transfer protocol](receipts/anchor-drift-development/transfer-protocol.md) · [Scored availability, motion accuracy and stationary control](receipts/anchor-drift-development/moving-camera/summary.json)

### Freeze the two GPU workers before a final comparison

Generate the comparison manifest on development data before opening the evaluation labels. The measured environment supplies the two backends’ libraries, model hashes, native binary hashes and tracking configuration. Git supplies the tracker and replay sources at the specified commits. Keep the manifest with the registered split, scoring revision and initialization protocol.

```sh
python frozen_pose_workers.py SDK_COMMIT HARNESS_COMMIT implementations.json frozen-workers.json
python summarize_dex_s0.py CACHE SCORES --frozen-workers frozen-workers.json
python summarize_ycbm_reserved.py PLAN PAIRED_SCORE --frozen-workers frozen-workers.json
```

Both summaries verify the worker identities and GPU model and driver, and record the manifest digest. The original paired scorers check physical GPU and VM identity within each pair. YCB-M targets that never appear have no worker measurement. For older YCB-M score files, regenerate the per-target rows from the archived trajectories before applying the manifest.
