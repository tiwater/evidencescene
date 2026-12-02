# Recovery of a grasped planar object

These are development experiments. Each SDK stream is an already archived original run. The predictor can use that stream’s preceding outputs and the public RGB, depth, intrinsics and target masks. The native worker outputs enter only the offline comparison. The five cohorts use their respective earlier SDK revisions; see the paired receipt named in `summary.json`. These results measure changes to those saved trajectories. Test the integrated SDK separately before making performance or transfer claims.

The difficult fifth-cohort scissors view shows a thin edge in the initial image. Classical foreground tracks surviving from any accepted anchor declined to two by frame 27 and zero by frame 31. GPU point re-detection recovered one additional pose there. Two learned point-solvers each recovered three annotated poses across 170 development tracks, with zero errors over 100 mm or 90°. Their predictions overlap.

Fitting the hand and correcting its rotation with a surface normal gave 92 provisional poses, including 25 centroids wrong by more than 100 mm and 17 rotations wrong by more than 90°. Checking the grasp material against itself still admitted 13 large centroid errors and four severe rotations. Reprojecting current measured material into the original object observation reduced the set to 22 poses, all on the previously inspected scissors view. The subsequent fixed-rotation GPU translation search added no poses. These 22 passed the two geometric error thresholds. The SDK candidate additionally checks competing rotations and chooses the translation using fitting pixels before validating it on excluded pixels. Its admission count can differ.

Each dataset folder contains the per-frame proposed transforms, independently scored original and modified trajectories, and compressed observation records. Suffixes distinguish the experiments.

| File prefix | Proposal |
|---|---|
| `lk` | Classical forward/backward image tracks on the fifth cohort |
| `forward` | Causal BootsTAPIR bearings, current metric depth and agreement between two prior SDK anchors |
| `mixed` | Forward and reverse bearing-range fits and the zero-motion hypothesis, verified on excluded spatial cells |
| `hand-normal` | Measured hand motion, a local supporting plane and a temporally oriented target surface |
| `material-normal` | Local appearance and range checks on the grasp material |
| `verified-normal` | Projection of current material into the original camera |
| `refined-normal` | Translation search on CUDA with excluded-cell validation |
| `oracle-hand` | Separate diagnostic that uses fitted hand joints and object poses in scoring; never an SDK input |

For a replay, set `BENCH` to the dense-rgbd-odometry benchmark directory, `DATA` to an original development dataset with its registered plan, observation packets, models and label shards, `STUDY` to this directory, `COHORT` to its dataset folder name, and `PAIR` to the matching native/SDK receipt. Use the CUDA runtime with SDK sources at `14c83fd`. Put the SDK, benchmark directory and `dex-development/matched-t4-grasp-silhouette-transfer` from the parent receipts directory on `PYTHONPATH`. The latter supplies the original sensor-plane estimator.

```sh
python "$STUDY/recover.py" "$DATA" "$STUDY/$COHORT/learned-bearings" "$PAIR" pixel-poses.json
python "$STUDY/sensor_grasp.py" --material "$DATA" "$STUDY/$COHORT/observed-hands" "$PAIR" material.json
python "$STUDY/origin_check.py" "$DATA" "$PAIR" material.json first-view.json
python "$STUDY/origin_check.py" --refine "$DATA" "$PAIR" first-view.json refined.json
python "$STUDY/score_proposals.py" "$DATA" "$PAIR" refined.json scored.json
```

To regenerate learned bearings use `learned.py DATA PAIR CHECKPOINT OUTPUT` with TAPNet revision `ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b`. The script verifies the causal BootsTAPIR checkpoint hash. To regenerate hands use `observed_hands.py DATA HAND_MODEL OUTPUT` with MediaPipe 0.10.21 and its GPU delegate. The SDK verifies the model hash. The hand detector sees each original RGB frame in order. The pose predictor receives no dataset hand joints or object geometry. Each method’s score is conditional on the preceding SDK trajectory and the same first-frame gauge.

## Integrated GPU replay on 170 opened tracks

SDK revision `00e6fd9` completed all five cohorts on an RTX 5090. Each comparison uses the identical decoded observations from the archived pinned native T4 run. These are development accuracy comparisons. The GPU and instrumentation differ between arms, so timings from these pairs cannot establish a speed difference.

| Development cohort | Tracks | Labeled frames after initialization | SDK / native published | SDK / native rotations over 90° | Paired ADD AUC gain |
|---|---:|---:|---:|---:|---:|
| Original | 30 | 2,134 | 1,948 / 1,965 | 0 / 15 | +0.02199 |
| Verified transfer | 38 | 2,694 | 2,335 / 2,251 | 0 / 0 | +0.02700 |
| Sparse origin | 36 | 2,600 | 2,536 / 2,572 | 0 / 87 | +0.01162 |
| Integrated recovery | 34 | 2,430 | 2,349 / 2,301 | 0 / 0 | +0.04095 |
| Grasp silhouette | 32 | 2,300 | 2,244 / 2,287 | 0 / 28 | +0.00272 |

The SDK change relative to its GPU predecessor added seven poses, all on one previously inspected track in the grasp silhouette cohort. It removed or revised zero existing poses across the 170 tracks. The added poses had median centroid error 58.1 mm and median rotation error 15.7°. The native comparison includes all earlier SDK improvements. The fifth cohort still falls short of the registered +0.01 accuracy margin, and the SDK trails native coverage on three cohorts.

Across all five cohorts, the trackers both lacked a frame-zero gauge on 501 subsequently labeled frames. In every such track, the public frame-zero object mask contained zero pixels. Under the registered initialization and scoring rules these cases provide no initial object measurement. On 174 labeled frames native published while the SDK withheld. Of those, 123 fell in an interior outage followed by a later raw SDK pose and 51 came after the last raw SDK pose. All 174 had an initial SDK gauge. This distinguishes reacquisition failures from cases where the first observation contained no target. The counts describe publication and say nothing about whether a native pose was correct.

Raw trajectories, independent change audits, score intervals and per-track outage counts are in the five `../dex-development/local-dex-planar-grasp*` receipts. Recompute the outage breakdown using `attribute_dex_missing_outputs.py DATA SDK_RECEIPT NATIVE_RECEIPT OUTPUT`. The counter verifies the packet and trajectories against the archived hashes, uses the original frame annotations for the denominator, and reproduces both arms’ published counts on every scored track.

### Recent-view verification and native-only gap geometry

The integrated recent-view SDK at `ca8bf81` added ten annotated poses beyond `00e6fd9`. All ten occurred in the inspected scissors view. It changed or removed zero prior outputs across the five cohorts (170 tracks). The additions had median centroid error 70.25 mm and median rotation error 22.25°. The fifth-cohort publication count reached 2,254 of 2,300 versus native’s 2,287, with zero versus 28 rotations over 90°. The recording-balanced ADD AUC gain was +0.00376, with a two-subject bootstrap interval [+0.00104, +0.00648]. The four other cohorts had identical trajectories to the preceding SDK. These local and archived native comparisons use different GPUs. Look under `../dex-development/local-dex-recent-grasp*` for the raw streams, original-label scores and change audits.

We independently checked the 174 earlier `00e6fd9` omissions on which native published. The object masks at those instants contained between 128 and 2,433 positive sensor-depth readings, median 634. Across these 174 frames only, native earned 0.427 mean linear ADD credit on the 100 mm scale. Native had 44 zero-credit poses, 42 centroids displaced more than 100 mm and 23 rotations over 90°. A diagnostic that repeats the last published SDK pose earned 0.480 mean credit but introduced 34 large centroid errors and 28 severe rotations. The diagnostic uses the real preceding SDK pose in frame-zero gauge. Each `local-dex-planar-grasp*` receipt contains `native-only-geometry.json`; regenerate it with `diagnose_dex_native_only.py DATA SDK_RECEIPT NATIVE_RECEIPT OUTPUT`. These conditional frame means are distinct from the recording-balanced release metric.

### Across the five opened DexYCB cohorts

Pooling the 170 tracks as 20 distinct recordings and resampling the two development subjects gives a `ca8bf81` recording-balanced ADD AUC gain of +0.02106 [+0.00376, +0.03837]. Publication was 11,422 SDK versus 11,376 native, with zero versus 130 rotations over 90°. On grasped objects the gain was +0.02359, but coverage was 2,748 versus 2,787. Three of the five individual cohorts also had fewer SDK publications. The aggregate conveys the scale of the development gain while preserving these failures. Subject clustering on only two opened subjects limits the interpretation of its interval. All scores here compare local SDK accuracy with archived native outputs. The separate official s0 test split contains subjects 03–10. See `../dex-development/recent-grasp-open-aggregate.json` for recording effects, leave-one-subject-out estimates, component digests and counts.
