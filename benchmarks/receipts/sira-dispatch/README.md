# When should SIRA keep a target after the scene changes?

Three policies received the same pair of simulated camera views, target request and intervention. Each could issue a single SO-101 approach command ending 70 mm above the intended point. We ran ten conditions three times per policy in one MuJoCo scene. Each repetition started in a fresh simulator. The order of the policies rotated between trials.

| Dispatch policy | Commands issued / trials | Wrong commands / issued | Valid nominal targets withheld / valid opportunities | Arm endpoints within 15 mm / trials |
| --- | ---: | ---: | ---: | ---: |
| Reread object and selection | 30/30 | 6/30 | 0/24 | 24/30 |
| Reassess task on every scene revision | 21/30 | 0/21 | 3/24 | 21/30 |
| Revalidate the pending action’s dependencies | 21/30 | 0/21 | 3/24 | 21/30 |

Both evidence-aware policies withheld nine commands. Six would have targeted the wrong point. The other three were valid opportunities in hindsight. Dependency revalidation also kept the tabletop target on all three unrelated revisions. Reassessing on every revision ran the task assessment again on those three trials. These ten conditions repeat one workcell and do not estimate rates for a deployment population. [Individual outcomes, wall times and source hashes](scores.json)

On the 21 trials all three completed, median wall time from dispatch check through simulated endpoint was 4.62 ms for rereading, 4.75 ms for full reassessment and 4.82 ms for dependency revalidation. The saved assessments did not yield a measured latency advantage on this small workload.

## Inputs and scoring

- **Tabletop.** The scripted operator retained the selection, moved it left or right, or left it alone while a cup moved 20 mm. We scored against the operator's intended world coordinate on the known tabletop plane. The runtime selected its nearest measured vertex. All policies reached the intended approach position in these conditions.
- **Cylinder.** An ideal fixture measurement initially supplied all six pose directions. We withdrew that measurement and rendered two RGB-D views after a true axial rotation of 0°, +90° or −90°. The host supplied the object identity, center and cylinder shape, and retained the original rotation as its nominal estimate. The resulting measurement supported five pose directions. Each orientation was tested with the center target and a hypothetical material point 28 mm off axis. The task labels in the receipt select geometric requirements. The arm performed overhead approaches.
- **Baseline behavior.** The reread policy checks entity identity, object and selection revisions, sensor clock and observation age, and computes the nominal target from the current snapshot. The whole-scene policy invokes the same task assessment as the dependency policy whenever the scene cursor changes. The dependency policy revalidates its prior assessment and requests a fresh one when invalidated. All three share the motion controller. A reassessment here recomputes a target, with no trajectory optimizer in the timed path.
- **Truth and time.** The scorer uses the simulator's true body transform for the cylinder target and reads the final end-effector position from the arm. The hidden azimuth is withheld from the pose hint. A wrong release exceeds 15 mm of command error. A hindsight hold has a nominal command within 15 mm, and endpoint success requires measured arm error within 15 mm. Timings cover local dispatch checks and, for issued commands, simulated execution. The summary compares wall time on the 21 trials that all policies completed. Camera acquisition, human reaction, network transit and physical execution are outside that interval.
- **Pairing.** The harness captures each input stage once per condition and repetition and replays its arrays to all three policies. It checks the input digest, initial arm position, initial target, nominal target and reference target before accepting a group. State and arm execution are independent per policy.

## Reproduce with an existing SIRA installation

Run from the EvidenceScene root with the SIRA host package under `src/sira`, its SO-101 assets and EGL. The host driver used for this measurement has SHA-256 `752467df9d6eb41ab833f422f6c935b2857a66458f93679e9ad3687eaca49857`. The trial record identifies the exact configuration and runtime. Use MuJoCo 3.3.0.

```sh
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/planning/bench_sira_dispatch.py \
  ../sira/examples/single_cup_coffee_config.json /tmp/sira-dispatch.json --repeats 3
```

## Physical evaluation protocol (pending)

Use the same three dispatch policies, overhead clearance, conditions and scoring tolerance. For each block, record the operator's actual selection or cup intervention once and replay it to all policies for a paired decision comparison. For endpoint trials, restore the workcell and starting arm pose for each policy, counterbalance order, and measure the actual target and starting deviation on each run. Score the tabletop point, cylinder azimuth and tool center with an independently calibrated reference such as motion capture or a fiducial visible only to the evaluator. Verify reference uncertainty against the 15 mm tolerance and retain per-trial calibration residuals. The dispatch process must have no access to that reference.

Keep all releases, holds, timeouts and failed motions. Report wrong commands per issued command, missed opportunities per valid target, and completed approaches per attempted trial, with counts by intervention and participant. Timestamp operator commit, dispatch decision, command and endpoint on a calibrated clock. Report time to completion on matched successful trials together with the unconditional completion count and time to decision for holds. Physical results require a connected workcell, a registered independent reference and recorded trials.
