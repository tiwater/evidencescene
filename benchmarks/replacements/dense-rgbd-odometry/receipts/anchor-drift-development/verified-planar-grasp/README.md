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
