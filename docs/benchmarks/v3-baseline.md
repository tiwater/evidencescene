# EvidenceScene benchmarks and Phase 0 baseline

## Pose backend for release

The release baseline below was measured with composed-native BundleTrack. New SDK observation sessions default to edge-refined multiview RGB-D tracking. BundleTrack can be selected explicitly for replay. [Candidate measurements](../../benchmarks/replacements/dense-rgbd-odometry/README.md) and [dependency license review](pose-tracker-independent-review.md).

### Point2Pose on Cookiejar with Colab CPU

Each gate processed all 296 frozen input frames. Both CPU trajectories were scored on Colab and independently checked on the workstation against Vicon. These counts exclude initialization and include missing estimates as failures. CPU and historical CUDA used different hardware and software environments.

| Gate | Published / 295 | Strict 10 mm and 10° / 295 | Historical CUDA strict / 295 | CPU − CUDA strict | CPU ADD AUC | CUDA ADD AUC |
|---|---:|---:|---:|---:|---:|---:|
| gate_off | 232 | 59 | 60 | -1 | 0.5517 | 0.6856 |
| gate_on | 242 | 74 | 62 | +12 | 0.6502 | 0.6001 |

The three-action recheck reproduced the existing Clock scores and input hashes. The [complete receipts](../../benchmarks/receipts/v3-phase0/colab-cookiejar/) contain both trajectories and bootstrap intervals. The [three-action scorecard](v3-laval-fresh-scores.json) also compares the four surface configurations at frame 150 and at the terminal frame against archived CUDA.

The tracking process reported peak RSS of 6.36 GiB (off) and 6.70 GiB (on) through the last frame. These values exclude the separate scoring process and other VM services. [Frame-indexed memory samples](../../benchmarks/receipts/v3-phase0/colab-cookiejar/track-memory.json).

### Colab Laval sparse tracking and surface scores

All six trajectories were scored on Colab and independently rescored from the returned frames against Vicon. The strict count requires both 10 mm and 10 degrees, with missing post-initial frames counted as failures. ADD is averaged over published poses.

| Sequence | Post-initial frames | Published (both arms) | Strict successes, 1 / 8-frame reference | Mean ADD, 1 / 8-frame reference (mm) |
|---|---:|---:|---:|---:|
| Clock full | 204 | 204 | 8 / 7 | 105.07 / 310.04 |
| Clock hard | 202 | 85 | 14 / 14 | 25.78 / 61.47 |
| Cookiejar | 295 | 295 | 31 / 24 | 145.76 / 270.06 |

The six surface evaluations compare raw depth fused using streaming or Vicon poses on identical admitted frames. The returned selected point clouds were independently rescored. [Colab trajectories, point clouds and scores](../../benchmarks/receipts/v3/colab-laval/).

### Colab semantic precision and persistent inputs

Each FP32 arm scored all 128 COCO images. CPU and T4 returned identical ordered labels and coordinates and matched 564/929 reference boxes. The CPU median/p95 was 8.69/13.30 s and the T4 median/p95 was 0.41/1.14 s. They used the same model and dataset on separate instances. CPU bfloat16 ran in two segments (92 and 36 images) after Colab reclaimed one instance. It matched 562/929 boxes and returned 281 correct category answers among 300 positives. Median/p95 update time was 24.38/37.74 s; no whole-run startup or peak memory is available for this segmented arm. The local CPU bfloat16 speed-up did not transfer to Colab. [Frame-level evidence](../../benchmarks/receipts/v3/colab-coco128/).

The [Drive cache notebook](../../benchmarks/colab/laval_drive.ipynb) restores each scene from a private Drive folder to VM-local storage and checks every input against the frozen manifest. Tracker runs can share those archives. Keep output batches under distinct run directories.

Colab reclaimed the first high-memory Cookiejar instance after gate-off frame 295. Of 296 expected poses, 17 returned to the workstation before the instance disappeared. The subsequent Colab gate pair is recorded above. [Interruption record](../../benchmarks/receipts/v3-phase0/colab-cookiejar-interruption/status.json).

## Experiment coverage

| Question | Measured result and scope |
|---|---|
| E1. Does shared publication preserve tracking and reconstruction performance? | [Tabletop regression](#development-acceptance-on-the-recorded-tabletop) reproduced four reconstruction baseline meshes byte-for-byte; publication had higher writer latency. [Long replay](#long-running-publication-with-two-concurrent-readers) retained both readers over 7,400 updates in the paired replay and all 54,057 updates in the one-hour shared-state run. [Object reconstruction](#object-reconstruction-from-streaming-odometry) compares sparse CPU poses with matched Vicon controls. |
| E2. Does sharing reconstruction save work? | [Five matched pairs](#shared-versus-duplicated-reconstruction-e2) produced identical render and query outputs on 37 frames with median CPU time of 244 ms shared and 496 ms duplicated. |
| E3. Do humans and machines receive consistent evidence? | [Independent source checks](#human-and-machine-interface-consistency-e3) verified all 14 admitted publications in three graph captures against the original entity, pose and measured points. |
| E4. When does task-conditioned observability help? | [Vicon checks](#task-conditioned-observability-against-vicon-e4) found identical full-pose and task-row decisions for depth and XYZ at all 68 non-initial optimizer updates. [Additional recorded views](#additional-recorded-view-for-surface-inspection) recovered 134 inspections on one tabletop. |
| E5. Do plan dependencies detect relevant edits? | [Nine simulation trials](#revision-aware-dispatch-in-the-so-101-simulator-e5) produced one stale dispatch with cached execution. Dependency-aware execution replanned once and satisfied all three goals. |
| E6. How do teleoperation, assistance and autonomy compare? | [Archive audit](#operator-evidence-for-e6) covers recorded teleoperation, assistance replay and autonomous simulator trials. A matched three-mode operator study with completion, intervention and recovery measures remains open. |
| What can the RGB inventory answer? | [COCO128](#multi-category-image-inventory-protocol) measures category coverage; [Laval](#full-laval-semantic-replay-protocol) measures named-object localization. [Published inventory reads](#reading-an-already-published-semantic-inventory) measure query latency after inference. |

The [workstation attempt](#cookiejar-cpu-retry-outcome) was interrupted. The [Colab CPU gate pair](#point2pose-on-cookiejar-with-colab-cpu) completed both trajectories. The separate [streaming CPU experiment](#streaming-cpu-odometry-on-laval)
has complete Vicon scores on all three sequences. Results below identify
the tracker, hardware, input coverage and measurement boundaries.

### Operator evidence for E6

The available recordings do not form a matched human-in-the-loop experiment.
The physical teleoperation MCAP has 17 channels with RGB-D, calibration,
transforms, robot state and IMU data. Its channel index has no explicit
trial mode, operator takeover or task-completion event. The recorded
assistance browser endurance run replayed 1,130 responses over 26 cycles
with zero writes. The corresponding route shadow logged 1,130 responses
and authorized publication on zero.
A separate coffee simulation compared three autonomous policies on six
scenarios (18 trials). Two trials logged a request for operator confirmation.
One ended paused and the other rejected the observation. Neither result
provides a timestamped operator response or a recovery interval. The SO-101
revision experiment below measures the effect of scripted edits on dispatch.

For a matched comparison use the same task, initial scene, disturbance and
success tolerance across manual, assisted and autonomous trials. Record the
operator and trial IDs, mode, scene cursors, command authority, task outcome
and monotonic timestamps for disturbance, operator takeover and restored task
progress. Count completion over all attempted trials and interventions per
trial. Report time to restored progress for recovered trials alongside the
number of unrecovered trials and their observation windows. A routine manual
control command is part of teleoperation; a takeover changes who controls the
task. None of the above archives supplies all three modes under this protocol.
[Checked archive hashes and evidence fields](../../benchmarks/receipts/v3/operator-evidence.json)

The SO-101 simulator now has a matched trial collector for a two-target
inspection task. Manual mode takes absolute end-effector coordinates in
metres, assisted mode accepts a planning suggestion or an operator override,
and autonomous mode uses the planner. Every mode uses the same reconstructed
table, target sequence, 7 cm approach offset, 15 mm endpoint tolerance and
three-command limit per target. The second goal is disclosed when the first
is reached. A monotonic host clock measures target change through successful
arrival, including operator decision time. A stopped or unsuccessful second
stage retains its observation duration and an empty recovery time. A first-stage
failure never encounters the change. Commands, cursor, authority changes and
measured endpoints are flushed to a fresh JSONL file.

```sh
# Use the SIRA interpreter, config and MuJoCo environment documented in E5.
"$SIRA_PYTHON" benchmarks/planning/bench_so101_operator.py \
  "$SIRA/examples/single_cup_coffee_config.json" "$OUT/trial.jsonl" \
  --trial-id trial-001 --mode assisted --operator operator-01
```

Four protocol checks used identical input geometry and target coordinates.
Scripted manual coordinates, a scripted assisted override and autonomous
dispatch each reached both targets. Only the assisted override counted as a
takeover. The stopped trial retained the unrecovered interval. Noninteractive
operator input requires an explicit scripted label. These trials validate the
collector; estimating human performance still requires participants.
Recompute attempted trials, completions, takeovers per attempt, median recovery
among recovered trials and the individual unrecovered observation windows:

```sh
python benchmarks/planning/score_so101_operator.py \
  benchmarks/receipts/v3/so101-operator-protocol/*.jsonl > trial-summary.json
cmp trial-summary.json benchmarks/receipts/v3/so101-operator-protocol/summary.json
```

The scorer groups terminal, scripted and planner inputs separately and checks
configuration, cloud, target geometry and timestamps. An interrupted trial with
a recorded start remains in the denominator. Its last complete event bounds
the observed interval. In the protocol checks, one of two scripted assisted
attempts completed and the other stopped after the target changed.

[Raw protocol-check events](../../benchmarks/receipts/v3/so101-operator-protocol/)

## Recheck results from the project-page ZIP

Extract the archive and run these commands from its root with Python 3.10+
in an isolated environment. The ZIP includes the runtime source, scorer
scripts and saved outputs. Supply the original dataset files separately.
The COCO128 archive and class config are linked in the
[multi-category protocol](#multi-category-image-inventory-protocol).
Set `COCO` to the directory containing those two files and `LAVAL` to the
three-action directory described in the [streaming protocol](#streaming-cpu-odometry-on-laval).

```sh
python -m pip install . PyYAML trimesh
r=benchmarks/receipts/v3
suite=benchmarks/competitors/2026-11-21-public-suite
python benchmarks/semantics/verify_coco_inventory.py "$COCO/coco128.zip" \
  "$COCO/coco128.yaml" "$r/coco128/frames.jsonl.gz" "$r/coco128/summary.json" \
  --by-category category-check.json
cmp category-check.json "$r/coco128/by-category.json"
OPENBLAS_NUM_THREADS=1 python "$suite/score_sparse_laval.py" "$LAVAL" \
  "$r/laval-sparse" pose-check.json
cmp pose-check.json "$r/laval-sparse/vicon.json"
for action in clock-hard clock-full cookiejar; do
  python "$suite/summarize_laval_semantics.py" "$LAVAL/$action" \
    "$r/laval-semantics/$action.json.gz" > "$action-check.json" || exit 1
  cmp "$action-check.json" "$r/laval-semantics/$action-summary.json" || exit 1
done
```

The three checks reproduced the archived JSON byte-for-byte from the extracted
ZIP on CPython 3.12.13 with NumPy 2.5.5, SciPy 1.18.1, OpenCV headless
5.1.0.95, Pillow 13.0.0, PyYAML 6.0.4 and trimesh 5.2.2. They read the
saved predictions and original inputs. For full inference and comparisons involving other
checkouts or external trackers, see the individual experiment protocols below.

### Paired publication and CPU kernels on Google Colab

The [Colab notebook](../../benchmarks/colab/paired_publication.ipynb) builds
the reconstruction baseline and shared-state native extensions, times them on the same runtime, checks
geometry, and exports the [raw results](../../benchmarks/receipts/v3/colab-publication/).
On a high-RAM Colab T4 VM, both implementations used the Xeon CPU. No GPU
inference was included. All seven kernel output digests matched (1.01×
geometric-mean speed ratio, one full kernel suite per version). Four
alternating-order process pairs each published 74 updates per version.
Every reader received every update. The medians of the four writer p95s
were 19.41 ms (reconstruction baseline) and 19.26 ms (shared-state); final geometry hashes matched in
each pair. These 74-frame timings include the initial 37-frame pass.

On the same VM, four pairs computed both user-facing outputs over 37 frames.
Their per-revision render hashes and machine metadata matched. Shared
reconstruction consumed a median 0.652 CPU seconds versus 1.408 duplicated.
The median of the four p95 times to both outputs was 20.77 versus 30.41 ms.
Absolute latencies depend on the host; the separate 5090 comparison is in the experiment-specific sections below.

The Colab run also regenerated the 14 admitted human/machine publications,
all 68 non-initial task-gate evaluations and the tabletop view-acquisition
study. Independent replay of the downloaded PLY and JSON outputs verified
each admitted publication against its source capture. Task-gate and
view-acquisition reports matched the 5090 reports exactly. In nine SO-101
trials and three epoch-reset trials, goals, success, stale dispatches,
replans and endpoint errors matched the 5090. The simulator cloud digest
varied across hosts. The changed-target errors were 183.10 mm (cached) and
2.57 mm (dependency-aware). [Colab task receipts](../../benchmarks/receipts/v3/colab-tasks/)

The [SO-101 operator notebook](../../benchmarks/colab/so101_operator.ipynb)
collects live keyboard responses through the terminal trial collector. Its
input loop was exercised with four explicitly scripted/planner protocol
checks on Colab. The operator scorer reproduced the downloaded trial
summary. Human comparisons require participant events.
The [COCO128 notebook](../../benchmarks/colab/coco_inventory.ipynb)
runs and independently scores all 128 images on the assigned GPU and CPU.

## Scope and source

Host: `rtx5090`; repository `/home/hugh/tc/evidencescene`; starting commit `e9dc396bd6352a40ca80e845708a0bc13e7c1143`; package 2.8.0. Worktree includes documentation changes and the development dependency fix described below. RTX 5090 32607 MiB; NVIDIA driver 580.126.09.

Initial system Python 3.10.12 / NumPy 1.21.5 / SciPy 1.8.0 / pytest 6.2.5 does not satisfy package constraints. Its 84 passing tests and old-pytest configuration warning are a diagnostic run, not the supported-environment release baseline.

## Supported environment and validation

An isolated environment was installed at `.beads/venv-v3-phase0`. Exact resolved versions are retained in `.beads/artifacts/v3-phase0/requirements-lock.txt`. Python 3.12.13, NumPy 2.5.5; CPU AMD Ryzen 7 9800X3D 8-Core Processor.

Fresh install initially produced **83 passes / 1 failure**: the build-extension regression test directly invokes `setup.py`, but the development environment lacked `setuptools`. Added `setuptools>=68` to the dev extra. After reinstall: **84 passed in 7.38s**, no configuration warning. Architecture DAG check passed. The synthetic CLI demonstration completed and its JSON report is retained. This is not physical closed-loop validation.

## Kernel baseline

Commands, from the repository:

```sh
.beads/venv-v3-phase0/bin/python -m pytest -q
.beads/venv-v3-phase0/bin/python tools/check_arch.py
.beads/venv-v3-phase0/bin/python benchmarks/performance/bench_suite.py --label v3-phase0-supported --out .beads/artifacts/v3-phase0/kernel-v1-supported.json
.beads/venv-v3-phase0/bin/python -m evidencescene.cli demo --json --out .beads/artifacts/v3-phase0/demo-supported.json
```

| Workload | Median ms | p95 ms | Output digest |
| --- | ---: | ---: | --- |
| `surface_snapshot_60k_budget_1500` | 0.0047 | 0.0057 | `5e31afc691b2d668` |
| `surface_update_60k_points` | 0.3473 | 0.3525 | `172b9afe2175136b` |
| `voxel_centroids_60k_points` | 0.3608 | 0.3872 | `dc12d7d3c7710735` |
| `rle_box_centroid_480x640` | 0.0022 | 0.0023 | `c5b032dda981175c` |
| `surface_selection_60k_budget_1500` | 0.1054 | 0.1162 | `85defb03dd4a50ea` |
| `circle_consensus_400_points_256_hypotheses` | 0.0259 | 0.0263 | `7a888c264566affb` |
| `circular_aperture_fit_400_points` | 0.0239 | 0.0264 | `ddbb2bb3e9b9e719` |

One baseline run; no speedup or GPU utilization claim is derived from these CPU/kernel measurements. Record equivalent workloads and output digest parity before comparing candidates. Raw supported/system environment JSON, logs and demo artifacts are local in `.beads/artifacts/v3-phase0/`.

## Documentation findings and work begun

See [documentation audit](../documentation-audit-v3.md) and [architecture migration plan](../architecture/evidencescene-v3.md). Existing reconstruction baseline APIs and evidence were retained. Corrected README dependency minimum, measured-surface scope label, historical benchmark “current” wording, and 1.68x typo against the recorded 1.65x report. Added explicit separation of proposed shared-state APIs from shipped reconstruction baseline behavior.

Phase 0 (`es-8e6.1`) closed after the independent three-action Vicon recheck. The parent epic is `es-8e6`. Phase 1–5 are `es-8e6.2` through `es-8e6.6` with dependencies.

## Recorded replay in the independent worktree

The replay uses the reconstruction baseline at the starting commit above. A fresh worktree-local development install passed 84 tests in 7.09 s and passed the architecture check. The persistent tabletop replay matched all 37 ordered file names and SHA-256 digests plus the held-out reference cloud digest in the historical tabletop receipt. All five lifecycle checks passed. The final mesh had 8,020 vertices, 15,186 triangles and 0.487720 m² of surface area. Within the reference footprint the 3D RMSE was 4.497 mm. The reference is measured depth from the same capture.

To reproduce, set `SAMPLES` to the directory of the calibrated `recorded_teleop_0804_npz` export including `reference_table_points.npz`. From the worktree root run

```sh
mkdir -p /tmp/es-v3-replay/meshes
.venv/bin/python benchmarks/surface_mesh/validate_persistent_planar.py \
  "$SAMPLES" /tmp/es-v3-replay/surface.json --artifacts-dir /tmp/es-v3-replay/meshes \
  --cell-size-m .008 --max-edge-m .024 --pixel-step 2
```

The scorecard includes frame hashes, configuration, update/snapshot latency, memory and geometry metrics. The historical receipt fixes the ordered inputs and reference cloud. [Worktree replay](../../benchmarks/surface_mesh/recorded-persistent-planar-v3-phase0.json) · [Historical receipt](../../benchmarks/surface_mesh/recorded-persistent-planar-20261125-v230.json)

The Laval scoring replay uses cached gate-on and gate-off trajectories, Vicon poses and seeded mesh samples. It recomputes committed availability, strict hits and failure-inclusive ADD and ADD-S AUC with the public suite's frame-zero convention. The SHA-256 digests cover the three scoring inputs per action. Use the public suite environment with trimesh 4.12.2 and its existing Laval cache layout.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 "$BT_VENV/bin/python" \
  benchmarks/competitors/2026-11-21-public-suite/rescore_laval_poses.py \
  /tmp/es-v3-replay/laval-pose-scores.json
```

The script checks each recomputed value against the published scorecard at its recorded precision. [Pose scores and input hashes](v3-laval-pose-scores.json)

## Concurrent snapshot publication

One writer replays the same 37 tabletop frames from a warm filesystem cache. Timing starts before opening each NPZ and includes decoding, integration, owner snapshot creation and publication. Two worker threads read the latest immutable snapshot. The render worker packs vertices and indices for transfer. The machine worker checks readiness and owner version. Both complete their work outside the latest-snapshot lock. Reader timing ends when its CPU work completes. Display, network and sensor acquisition time are outside this boundary.

On the host above, five fresh Linux processes completed all 37 frames for both readers. Per-run p95 ranged from 6.56 to 6.76 ms for the writer and 6.57 to 6.81 ms across readers. Peak process RSS ranged from 110.1 to 110.9 MiB. The timed loop includes startup frames. RSS includes the interpreter, native libraries and the input hash check.

For matched-host comparisons, allow 25% above the worst of the five runs, rounded up to 9 ms p95 from decode to publication or reader completion and 140 MiB peak RSS. Require every reader to receive all 37 revisions on this workload. Lossless consumption under arbitrary reader delays has a separate change-history contract. A sixth independent run passed these limits. [Per-run measurements and budgets](v3-recorded-publication.json)

```sh
.venv/bin/python benchmarks/surface_mesh/bench_recorded_publication.py "$SAMPLES" /tmp/es-v3-replay/publication.json --check-baseline
```

For the shared-state implementation path, add `--scene-store`. Both consumers then read
the published scene revision. The replay checks the final published vertices,
indices, colors and contributing observations against the reconstructor. The
condition variable used to dispatch the two consumers is shared with the reconstruction baseline
harness, so this workload isolates the publication and snapshot read paths.

On the 5090 at `dd18343`, four of five fresh SceneStore processes met the
original 9 ms p95 limits. In the fifth run, writer/render/machine p95 were
9.21/9.27/9.23 ms. A follow-up with five alternating-order process pairs
measured owner-only writer p95 of 6.51–6.84 ms and SceneStore writer p95 of
8.04–8.37 ms. All five follow-up SceneStore runs met both reader limits.
All ten SceneStore runs delivered 37 revisions to each reader, matched the
reconstructor's final mesh and provenance, and peaked at or below 112.34 MiB
RSS. The initial overrun remains part of the result. These processes cover
recorded tabletop publication only. [Individual and paired runs](../../benchmarks/receipts/v3-phase0/scene-store-publication.json)

Use `--profile-stages` for per-frame decode/integration, owner snapshot and
scene commit timings. The optional Python GC callback reports overlap by
generation. A diagnostic run observed 0.037 ms p95 inside scene publication.
Frame 24 took 13.67 ms end to end, including 7.49 ms overlapping a generation-2
collection. An adjacent owner-only run had no generation-2 collection in the
37-frame timed loop. Profiling changes scheduling and allocation timing; the
earlier budget overrun was recorded without this instrumentation, so its cause
is unknown. Keep the original uninstrumented runs for the budget comparison.




## Raw Laval tracker protocol

The public-suite BundleTrack and FoundationPose drivers decode registered frames on demand. A full read of the three recordings reproduced the archived SDK input hashes for all 704 frames. In separate processes the observation reader peaked at 109.3–109.6 MiB RSS, measured without a tracker. The native drivers open the observations without loading Vicon poses. FoundationPose additionally loads the object mesh. The SDK qualification runner opens Vicon poses after writing the estimated trajectory.

Independent rescoring against Vicon reproduced the SDK CUDA and archived BundleTrack ADD AUCs, respectively: Clock-hard 0.84362 and 0.89581, Clock-full 0.91650 and 0.91335, Cookiejar 0.86390 and 0.81327. Over 701 post-initial frames, SDK CUDA published 701 poses and BundleTrack published 695. Both had zero published rotation errors above 90°. A fresh Clock-hard SDK replay gave a byte-identical uncompressed pose file. The streaming surface scorer reproduced all seven archived native surface metrics on each recording. [SDK scores and trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/sdk-cuda-edges/laval/) · [Native surface scorecards](../../benchmarks/competitors/2026-11-21-public-suite/results/laval_3seq_competitors_and_unified_2x2.json)

Use the public suite's `bt-venv` with Python 3.12.13, PyTorch 2.8.0+cu128, NumPy 2.5.0, SciPy 1.18.0, OpenCV 4.13.0, GTSAM 4.3.0 and trimesh 4.12.2. The runner checks the Point2Pose revision. The checkpoint SHA-256 is `87c1e752cf5ce56e3e2f7da460aeb4d40fc826d04ef2939bade86a5c7495377f`. Input hashes cover every decoded RGB image, depth/mask input, calibration, Vicon trajectory and evaluation mesh. Masks come from the cached SAM owner. The tracker computes new keypoints, poses and surfaces from the recorded inputs. [Laval input manifest](v3-laval-inputs.sha256)

The Phase 0 replay used CPU inference on the RTX 5090 host while another workload occupied GPU memory. TAPIR loads device-tagged checkpoint tensors before selecting its compute device. Save an equivalent CPU-mapped copy for this run. The upstream tracker also requests pinned host buffers using the installed CUDA driver. The existing CUDA benchmark uses its original checkpoint and remains the default device.

From the shared-state worktree root, with `BT_VENV` and `SUITE_CACHE` pointing to the existing public-suite environment and input cache, use a fresh run directory:

```sh
REPLAY_DIR=$(mktemp -d)
REPO_DIR=$PWD
ln -s "$SUITE_CACHE/links" "$REPLAY_DIR/links"
(cd "$SUITE_CACHE/links/laval" && sha256sum --quiet -c "$REPO_DIR/docs/benchmarks/v3-laval-inputs.sha256")
"$BT_VENV/bin/python" -c 'import sys, torch; torch.save(torch.load(sys.argv[1], map_location="cpu", weights_only=True), sys.argv[2])' "$REPLAY_DIR/links/point2pose-root/checkpoints/tapir/causal_bootstapir_checkpoint.pt" "$REPLAY_DIR/bootstapir-cpu.pt"
EVIDENCESCENE_BOOTSTAPIR_CHECKPOINT="$REPLAY_DIR/bootstapir-cpu.pt" EVIDENCESCENE_RUN_CACHE_ROOT="$REPLAY_DIR" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 "$BT_VENV/bin/python" benchmarks/competitors/2026-11-21-public-suite/run_laval_unified_2x2.py --device cpu
```

Each completed action writes its gate-on and gate-off trajectories into the run cache. The runner also saves that action's metric report before moving to the next one. The versioned CPU trajectory receipts can be scored independently using the public suite's geometry and Vicon data:

```sh
EVIDENCESCENE_RUN_CACHE_ROOT="$PWD/benchmarks/receipts/v3-phase0" EVIDENCESCENE_LAVAL_CACHE_ROOT="$SUITE_CACHE/links/laval" OPENBLAS_NUM_THREADS=1 PYTHONPATH=. "$BT_VENV/bin/python" benchmarks/competitors/2026-11-21-public-suite/rescore_laval_poses.py /tmp/es-v3-replay/fresh.json --fresh --actions clock-hard clock-full
```

A host restart interrupted the original all-action process during Cookiejar. Both Clock trajectory pairs survived. The process had only written the Clock trajectories at the time of restart, so the Clock surface metrics from that invocation are unavailable. The recovered Cookiejar process runs the complete sequence with gradients disabled for CPU inference to avoid retaining keyframe feature computation graphs. The original Point2Pose checkout and recorded inputs are shared with the initial run. [CPU trajectory scores and deltas against archived CUDA](v3-laval-fresh-scores.json)

## Phase 0 acceptance and handoff

The active shared-state worktree is `/home/hugh/tc/evidencescene-v3.0` on branch `v3.0/es-8e6`. The shared beads database is in `/home/hugh/tc/evidencescene`. The [original Epic](../architecture/sources/original-discussion.html#turn-6) defines Phase 0. The [system architecture](../architecture/evidencescene-v3.md) and [engineering handoff](../../EvidenceScene-v3.0.md) describe the target and subsequent phases.

| Phase 0 item | Evidence on 5090 |
| --- | --- |
| Repository, paper, interfaces and reusable owners | [Documentation audit](../documentation-audit-v3.md), architecture, and implementation roadmap in handoff §8 |
| Frozen code, environment and recorded inputs | Starting commit and dependency lock above. All 1,420 Laval manifest entries verified again on the handoff date. |
| Existing regressions and computational kernels | 84 tests passed in 6.10 s on this handoff. Strict dependency check passed. Seven saved kernel output digests matched their reference. |
| Recorded reconstruction | 37 ordered tabletop frame names and hashes matched the previous receipt, as did the reference cloud hash. Five lifecycle checks passed. |
| Dual-consumer baseline and budgets | Both readers received 37/37 revisions in each of six saved runs. All six met the 9 ms p95 and 140 MiB peak RSS budgets for the documented workload. |
| Laval archived trajectories | Independent rescoring matched the historical values across three sequences and 701 post-initialization frames per gate setting. |
| Raw Laval inference | Fresh CPU trajectories for Clock-hard, Clock-full and Cookiejar retained and independently rescored. See the Colab gate-pair scorecard above. |

The batched ADD-S scorer was independently re-run on the two retained Clock trajectory files against Vicon at commit `b5d0d04`. Both gates on each sequence reproduced all five recorded score fields at the scorecard precision, all input digests, and all archived-CUDA deltas. There were 202 post-initialization frames on Clock-hard and 204 on Clock-full per gate. The scoring process alone used 433,508 KiB peak RSS and exited in 19.15 s. The earlier interruption left no Clock runner metrics files for a second comparison. [Independent Clock recheck](../../benchmarks/receipts/v3-phase0/clock-vicon-batched-rescore.json)

### Historical Cookiejar handoff before the OOM exits

At handoff, the existing `es-v3-cookiejar-phase0.service` was running gate-off. The same process runs gate-on next. Check the unit and `.venv/replay/laval/cookiejar-recovery.log` before considering a retry. There are 295 post-initialization frames per gate. This recovery process was invoked for Cookiejar alone. Its summary covers one action; previously completed Clock trajectories are retained separately.

On 2026-11-26 the same process advanced beyond frame 182 after its soft memory limit was raised from 8 to 9.5 GiB. Its hard limit stayed at 10 GiB. At 20:32:45 CST systemd-oomd killed the service during gate-off. The last completed frame was 200. Frame 201 produced frontend output only. Gate-on never started. The run directory contains neither a Cookiejar trajectory nor action metrics, a final scorecard or a resumable tracker checkpoint. Three-action Vicon scoring remains pending. Both existing Clock trajectory hashes match the versioned copies. [Verified exit and log digest](../../benchmarks/receipts/v3-phase0/cookiejar-20261126-203245-exit.json)

The runner previously kept every connected gate-off update's dense pose and landmark Jacobians in a Python list until after gate-on. The capture now writes the matrices losslessly to a temporary directory under the run cache and reads one update at a time in the original order. Archive I/O occurs outside the timed Schur call. This change removes one sequence-length-dependent allocation from the runner. The failed run had no allocation profile attributing its peak to that list. Tracker/keyframe state, maps and the current dense linearization still consume memory. Full-sequence peak RSS and trajectory parity remain unmeasured for this change. A process killed by SIGKILL may leave its temporary directory on disk.

The surface-revision path also retained one float64 camera point cloud for
each integrated keyframe. It now writes those arrays in NumPy format to a
per-gate temporary directory, mapping one read-only array at a time when a
historical pose changes. The map still receives the entire batch of revised
object-frame observations in the original order. In a development check on
the seven admitted Clock-full source frames (23, 27, 30, 43, 46, 73, 191),
the arrays totaled 3,031,992 bytes. Both camera points and points transformed
with the captured poses matched the in-memory calculation byte for byte.
This check covers surface inputs only. The earlier Cookiejar failure has no
allocation profile, and the new full-run peak RSS is still unknown.

The failed Cookiejar log reported 840 tracks by frame 200, compared with
30 at startup. A CPU probe with the same TAPIR weights, 480×480 resize, and
Clock-full image 0 counted distinct tensor backing storages immediately
after prediction. With one query the eight refinement contexts occupied
1,966,080 bytes across 192 storages. With four queries they occupied
7,864,320 bytes. At 840 queries that layout predicts 1,651,507,200 bytes
(1.54 GiB) for one retained generation of causal context. The estimate
excludes features, weights, intermediate tensors, other processes and
allocator overhead. It is not a measurement of the failed process.
The CPU runner now logs current RSS, process high-water RSS and deduplicated
causal-context bytes every ten frames and at the final frame on Linux.

The CPU replay now reuses disjoint query slices of the previous causal
context after TAPIR finishes reading each slice. It keeps the pinned model's
original query order and chunk size and uses the original path for shared
initial buffers. The development probe
[`check_tapir_context.py`](../../benchmarks/competitors/2026-11-21-public-suite/check_tapir_context.py)
uses Clock-full frames 0–3 and explicit query coordinates (30 then 385
tracks). Run the two modes in separate processes with the same replay
interpreter, Point2Pose/TAPNet import paths, cache root,
`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=2`. The `original` and `reuse`
runs both produced SHA-256
`d3be2dcb81f11ed77a255f4338f8df2c66b4a7b5d9a3c2e6476b175d70534bc9`
over three frames' coordinates, uncertainties, visibility flags and all
recurrent tensors. Peak process RSS was 3,289,404 and 2,489,208 KiB,
respectively. This is a tracker-only development comparison with fixed
queries. End-to-end accuracy and memory on the complete Cookiejar trajectory
still require measurement.

As of the per-gate receipt change, a new invocation prints its own `laval-gate-results-*/` directory inside the run cache. Each completed gate publishes one JSON file under the action name containing the full committed trajectory (including unavailable frames), both surface arms' metrics, the device and the Point2Pose commit. An interruption in the second gate leaves the first gate's receipt available. Only completed gates have a final `.json` receipt. Scoring all three sequences still requires both gates.

Fresh rescoring validates the frame count against Vicon and checks every supplied transform before evaluating either gate. JSON null represents an unavailable estimate after frame zero. If the action has a runner metrics file, rescoring checks each independent metric against both surface arms for that gate and records the file digest. The `runner_scores_verified` field is false when those metrics are unavailable, as with the retained Clock trajectories.

After a successful process exit, check `.venv/replay/laval/laval-2x2-poses/cookiejar/{poses,metrics}.json` and `.venv/replay/laval/laval_unified_2x2_raw.json`. In a fresh output path, rescore all three actions from the run cache with the command below. Compare both Clock entries with the retained fresh scores and both Cookiejar gate scores with the runner metrics. Compare frozen configuration, pose and available surface metrics with the archived CUDA scorecard. Record measured differences and any unavailable Clock surface metrics from the interrupted invocation. Preserve the Cookiejar trajectories, action receipt, scoring inputs and independent scorecard with the baseline. Close `es-8e6.1` after recording the comparison and its limitations in beads.

```sh
cd /home/hugh/tc/evidencescene-v3.0
export EVIDENCESCENE_RUN_CACHE_ROOT="$PWD/.venv/replay/laval"
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
  "$EVIDENCESCENE_RUN_CACHE_ROOT/links/bt-venv/bin/python" \
  benchmarks/competitors/2026-11-21-public-suite/rescore_laval_poses.py \
  "$EVIDENCESCENE_RUN_CACHE_ROOT/fresh-all-independent.json" --fresh \
  --cpu-summary "$EVIDENCESCENE_RUN_CACHE_ROOT/laval_unified_2x2_raw.json"
```

The CPU-summary option checks the runner's device, schema, frozen configuration
and agreement with the standalone action metrics. It compares all four arms
at the terminal surface and, for Cookiejar, at frame 150. A delta is CPU minus
archived CUDA in the field's original units. One-sided or non-finite readings
retain their source values and have a null delta. Actions outside the supplied
CPU summary are explicitly marked unavailable for this surface comparison.

The original ChatGPT session received GitHub 403 and did not execute `ssh tims`. The 5090 handoff and this verification used that SSH connection.

### Cookiejar CPU retry outcome

On November 26 at 23:29:45 CST, systemd-oomd terminated the single authorized
retry during gate-off. Frame 258 completed and frame 259 reached the frontend.
At frame 250 the tracker had 990 queries, with 1,946,419,200 bytes of causal
tensors and a sampled peak process RSS of 11,187,408 KiB. The service had an
11 GiB hard limit; the soft limit rose from 10 to 10.5 GiB after sustained
reclaim. The last live observation showed 852 MiB available on the host,
full swap and zero cgroup hard-limit or OOM events. The user-unit journal
identifies systemd-oomd as the sender of SIGKILL.
[Exit status and per-frame memory samples](../../benchmarks/receipts/v3-phase0/cookiejar-retry1-exit.json)

The per-gate output directory was empty. Gate-on never started, and the
verifier exited before scoring. The two Clock trajectory files still match
their archived SHA-256 hashes. Cookiejar metrics, its comparison to CUDA,
and the three-action scorecard were pending at the time of the workstation exit. Commit `91093f3` adds
atomic per-frame pose receipts for future runs. The retry had already
started when that change landed. The subsequent Colab replay is documented above.

To isolate allocator retention, the Clock-full tracker probe above also accepts
`reuse --trim`. It disables gradients as in the CPU replay and records process
RSS immediately before and after glibc releases unused heap pages. With 385
queries at frames 2 and 3, RSS fell by 523.7 and 397.3 MiB respectively while
the tracker retained 756,940,800 bytes of causal tensors. The prediction and
recurrent-state digest matched the earlier comparison. New CPU replays request
this release after each persisted pose on platforms providing `malloc_trim`.
That probe measured allocator behavior on Clock. Cookiejar pose accuracy is reported above. [Clock tracker memory samples](../../benchmarks/receipts/v3-phase0/clock-tracker-trim.json)

### Development acceptance on the recorded tabletop

At commit `2688028`, the surface-owner path and shared-state path replayed
the 37 verified inputs on the same host. The quality harness reproduced all
four exported PLY files byte for byte across versions, including the occluded
and final surfaces. The reference footprint RMSE stayed at 4.497 mm. All five
lifecycle checks passed. Five alternating-order process pairs then ran the
publication harness with one writer and two readers. Across those processes,
writer p95 ranged from 6.48 to 6.64 ms for reconstruction baseline and 7.77 to 8.45 ms for v3.
Both readers received every revision. The highest shared-state reader p95 was 8.59 ms
and the highest shared-state process peak was 111.45 MiB. Shared-state publication
incurred measurable latency while meeting the established 9 ms and 140 MiB
budgets in these five runs. This comparison covers local CPU reader completion.
[Raw runs, mesh hashes, revisions and settings](../../benchmarks/receipts/v3/tabletop-paired.json)

### Conditional localization on recorded Clock keyframes

On the seven previously admitted Clock-full keyframes, full-image detection
alone localized the named clock on 0/7 frames. All seven triggered a second
Florence query. Phrase grounding returned a unique box with owner-mask IoU
at least 0.5 on frames 23, 27 and 73 (3/7). The extra CPU inference took
15.94 seconds in total, with a 2.27 s median over seven requests. These are
single-run development timings with the model already loaded, using two OMP
threads and one OpenBLAS thread. A short regression suite overlapped part of
the run. Input decoding, camera movement and model loading are outside the
per-query boundary. Two successes had IoU below 0.525, so the exact threshold
matters. This small preselected sequence evaluates localization given the
object name. [Boxes, hashes, per-frame scores and times](../../benchmarks/receipts/v3/clock-semantic-acquisition.json)

### CPU inference precision on seven Clock keyframes

The installed Florence model supports a shared image encoding for full-image
detection plus a named query. On the same seven previously admitted Clock-full
frames, we compared standard FP32 with CPU bfloat16 autocast on a Ryzen 7
9800X3D. Four fresh processes ran in FP32, bfloat16, bfloat16, FP32 order,
with identical model revision, two OpenMP threads, one OpenBLAS thread, CPUs
0–3, 4 GiB memory limit and swap disabled. Times cover both prompts and
postprocessing after image decoding and model loading. This differs from
the conditional benchmark that first publishes the inventory and then decides
whether to request phrase grounding.

| Precision | Per-run median (s/image) | Peak RSS (MiB) | Named boxes meeting mask IoU ≥0.5 |
|---|---|---|---|
| FP32 | 6.025, 6.226 | 2,233, 2,238 | 3/7 in both runs |
| bfloat16 autocast | 3.970, 3.935 | 2,119, 2,119 | 3/7 in both runs |

Both precisions passed on frames 23, 27 and 73. Their unprompted category
sets differed on frames 30 and 43. The records retain every candidate and
mask score. Lower latency on this small sequence does not establish category
or box parity. The published product timings above use FP32.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 taskset -c 0-3 \
  "$FLORENCE_PYTHON" benchmarks/semantics/bench_cpu_precision.py "$LAVAL/clock-full" \
  "$OUT" --precision bfloat16 --phrase clock --frames 23 27 30 43 46 73 191
```

For the matched GPU run use the same command with `--device cuda --precision float32`. This times detection plus the named query with CUDA synchronization
and records the PyTorch allocator's peak allocated and reserved bytes, including
model weights. At the 5090 memory check, only 123,011,072 bytes were free
after CUDA context creation, below the 925,656,064 bytes of FP32 model
parameters alone. The runner exited before transferring the weights. The
CPU control on frame 23 reproduced every candidate and its mask score.
GPU latency, quality and peak allocation on the 5090 remain unmeasured.
[CUDA preflight and CPU control](../../benchmarks/receipts/v3/cpu-precision/cuda-preflight.json)

In a separate Colab instance, the same seven frames ran in FP32 first on
a Tesla T4 and then on its single-thread Xeon CPU, once per device in fresh
processes. Median image inference took 1.193 s on the T4 and 14.115 s on
the Xeon (11.8×). PyTorch peak allocated/reserved GPU memory was
1.182/1.326 GiB. Both devices localized the named clock on 3/7 frames
at mask IoU ≥0.5. All RGB and mask digests and all per-frame IoUs were
independently checked on the 5090. The seven selected frames measure
detection plus phrase grounding after model loading. To reproduce, run the
seven-frame command above with FP32 on each device in the same VM.
[Raw predictions, timings and runtime versions](../../benchmarks/receipts/v3/colab-clock7/)

[Four per-frame CPU precision receipts](../../benchmarks/receipts/v3/cpu-precision/)

On all 128 COCO128 images the bfloat16 CPU inventory returned 281 of
362 annotated image/category pairs and 281 of its 301 positive answers had
label support. FP32 returned 282 of 362, with 282 supported among 304
positive answers. Exact in-vocabulary category sets changed on five images:
one supported and three unsupported answers disappeared, and one unsupported
answer appeared. Distinct same-category instance matches at IoU ≥0.5 increased
from 564 to 571 of 929. Macro category recall was 74.80% versus 74.96% for FP32.
The bfloat16 run took 2.93 s until the first queryable inventory and
1.45/3.51 s median/p95 per update, compared with 4.18 s and 3.32/6.26 s for
the archived FP32 run. Peak process RSS was 2,121 versus 2,198 MiB.
Both runs use the same pinned model, images and scoring protocol.
Timing is descriptive across separate full-split runs with shared-host load.

Use the [COCO inventory protocol](#multi-category-image-inventory-protocol)
with `--cpu-precision bfloat16` for the second run, and apply
`verify_coco_inventory.py` independently to each journal. The paired verifier
takes the dataset ZIP, class YAML, FP32 and bfloat16 gzip journals, and an output
JSON path, in that order.
[Raw predictions, independent class scores and paired changes](../../benchmarks/receipts/v3/coco128-bf16/)

### Additional recorded view for surface inspection

Run `PYTHONPATH=. python benchmarks/surface_mesh/check_view_acquisition.py "$SAMPLES" output.json`
on the calibrated tabletop export. For each of 37 timestamp-ordered views,
inspect 25 fixed targets spread across the reference cloud. Success requires an
unmasked depth sample within 10 mm of the target in the common table frame.
A request receives the first later sample from a different camera within 2 s;
unsuccessful requests wait until the deadline or end of the recording. Each
task begins with only the current view. Wait times use recorded timestamps.

| Policy | Successful inspections / 925 | Requests | Additional samples acquired | Mean wait per task |
|---|---:|---:|---:|---:|
| Current view only | 456 | 0 | 0 | 0 ms |
| Always request another camera | 590 | 925 | 575 | 1,188 ms |
| Request when current evidence is missing | 590 | 469 | 376 | 521 ms |

Both acquisition policies preserve current support and use the same next
camera, so they necessarily agree on success. The measured quantities of
interest are the 134 inspections recovered and the cost of obtaining them.
These are 925 correlated target/view pairs from one static scene. Recorded
waiting time covers the available sample schedule. Robot travel, a commanded
camera trajectory and grasp completion were outside this experiment.
[Per-view measured distances, targets, timestamps and policy totals](../../benchmarks/receipts/v3/tabletop-view-acquisition.json)

### Streaming CPU odometry on Laval

The tracker used up to 128 sparse RGB-D features and owner masks under a 1 GiB
memory limit with swap disabled. The independent scorer aligned frame zero to
Vicon and sampled 100,000 mesh points (seed 17). Missing poses count as misses.
Tracking time includes mask erosion and excludes frame decoding.

| Sequence | Returned / post-initial | Within 10 mm and 10° | ADD-S ≤10 mm | Tracking p95 | Peak process RSS |
|---|---:|---:|---:|---:|---:|
| Clock hard | 85/202 | 14/202 | 55/202 | 16.86 ms | 199.6 MiB |
| Clock full | 204/204 | 8/204 | 18/204 | 14.49 ms | 205.7 MiB |
| Cookiejar | 295/295 | 31/295 | 40/295 | 14.06 ms | 203.5 MiB |

Cookiejar had 139 mm mean translation error. Tracking algorithm and hardware
both differ from historical Point2Pose CUDA runs. These measurements cannot
isolate the CPU/CUDA effect.

For returned poses we compared the accumulated transform against Vicon,
then stratified by the local PnP inlier fraction. Frame zero is excluded.
“Only” identifies the threshold exceeded. The last column counts strict
successes among all returned poses with at least 90% local inliers.

| Sequence | Missing | Translation only | Rotation only | Both exceeded | Strict at ≥90% inliers |
|---|---:|---:|---:|---:|---:|
| Clock hard | 117 | 21 | 9 | 41 | 14/28 |
| Clock full | 0 | 12 | 3 | 181 | 7/34 |
| Cookiejar | 0 | 5 | 2 | 257 | 30/237 |

On Cookiejar even 90% local consensus retained 207 poses outside the global
tolerance and discarded one accurate pose. These are retrospective
acceptance counts for the original trajectory. They do not estimate how
rejecting intermediate updates would change subsequent poses.
[Consensus thresholds and input hashes](../../benchmarks/receipts/v3/laval-sparse/consensus.json)

For context, the archived native EvidenceScene tracker achieved 106/202,
191/204 and 137/295 strict successes on Clock hard, Clock full and Cookiejar.
Archived CAD-assisted FoundationPose achieved 193/202, 201/204 and 186/295.
Both substantially exceed the sparse CPU accuracy on all three sequences.
The same Vicon threshold and frame denominators support a pose comparison;
different priors, compute paths and timing boundaries preclude a matched
resource comparison. [Archived methods and their per-action metrics](../../benchmarks/competitors/2026-11-21-public-suite/results/laval_3seq_competitors_and_unified_2x2.json)

Set LAVAL to the staged dataset, OUT to a fresh result directory and
SCORER_PYTHON to the public suite scoring environment. From the repository root:

```sh
suite=benchmarks/competitors/2026-11-21-public-suite
for action in clock-hard clock-full cookiejar; do
  systemd-run --user --scope -p MemoryMax=1G -p MemorySwapMax=0 \
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
    "$suite/run_sparse_laval.py" "$LAVAL/$action" "$OUT/$action" || exit 1
done
OPENBLAS_NUM_THREADS=1 "$SCORER_PYTHON" "$suite/score_sparse_laval.py" "$LAVAL" "$OUT" "$OUT/vicon.json"
"$SCORER_PYTHON" "$suite/check_sparse_pose_support.py" "$LAVAL" "$OUT" "$OUT/consensus.json"
```

[Per-frame trajectories, run summaries and Vicon scores](../../benchmarks/receipts/v3/laval-sparse/)

### Matched reconstruction baseline and shared-state CPU kernels

Five fresh process pairs alternated execution order, starting with v2.8.
Each process used the same Python, NumPy, current kernel-v1 harness, CPU 7,
one OpenBLAS thread and one OpenMP thread. Package roots selected the reconstruction baseline
and shared-state checkouts at e9dc396 and 30d249c respectively. A concurrent semantic
replay was restricted to CPUs 0–3. These are development-host timings.
Every workload produced the same output digest in all ten runs.

| Workload | reconstruction baseline median (ms) | shared-state median (ms) |
|---|---:|---:|
| Surface snapshot, 60k points, 1,500 budget | 0.0047 | 0.0047 |
| Surface update, 60k points | 0.3423 | 0.3423 |
| Voxel centroids, 60k points | 0.3638 | 0.3629 |
| Run-length mask box and centroid, 480×640 | 0.0022 | 0.0022 |
| Surface selection, 60k points, 1,500 budget | 0.1082 | 0.1094 |
| Circle consensus, 400 points, 256 hypotheses | 0.0258 | 0.0259 |
| Circular aperture fit, 400 points | 0.0239 | 0.0240 |

Each cell is the median of five within-process medians. The changes span
−0.25% to +1.11% at the stored precision. The larger published historical
speedups on the project page compare against an older implementation and
cannot be attributed to adding the shared scene state.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python \
  benchmarks/performance/bench_suite.py --package-root "$CHECKOUT" --label "$LABEL" --out "$OUT"
```

[Per-process timings, workload sizes, revision identifiers and digests](../../benchmarks/receipts/v3/kernel-paired/)

### Full Laval semantic replay protocol

Evaluate every source frame in its recorded order, including initialization,
for Clock hard (203), Clock full (205) and Cookiejar (296). The named query
is `clock` for the Clock sequences and `cookie jar` for Cookiejar. An empty
semantic state provides the VLM-off category query. The enabled runtime first
publishes full-image detection and queries the same snapshot by category. If
it returns anything other than a single candidate, phrase grounding receives
the original RGB and target name. Score each policy against the recorded SAM
owner after inference. Success requires exactly one returned box and box/mask
IoU ≥0.5. Also score the highest-overlap unprompted inventory candidate
against the owner name, rejecting IoU below 0.5 and tied scores. The owner
reference supports scoring the named object only. Unlabeled background
objects and open-vocabulary synonyms lack independent annotations here.

The CPU service has a 4 GiB memory limit, zero swap, two OpenMP threads and
one OpenBLAS thread. Per-frame JSONL records include image and mask digests,
query candidates, owner-match scores and RGB-read-to-published-query
wall time (including RGB decoding). First queryable time starts immediately
before local model loading and ends after the first full-image category query.
Model download and Python interpreter startup are excluded.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 "$FLORENCE_PYTHON" \
  benchmarks/competitors/2026-11-21-public-suite/check_laval_semantic_acquisition.py \
  "$LAVAL/$ACTION" "$OUT/$ACTION.json" --phrase "$PHRASE" --journal "$OUT/$ACTION.jsonl"
```

The acquisition CLI now emits one JSONL row per frame and keeps running
counts in memory. It streams the journal into the final JSON, then atomically
replaces the output. Without a named journal it uses a temporary disk file.
The input owner manifest is still loaded as metadata. A fresh two-frame
Clock-hard CPU replay reproduced the archived proposals, masks and decisions.
Finalizing the full 203-row journal reproduced all original fields. A
20,000-row repeated-journal check wrote 131,220,194 bytes with 45,048 bytes
of peak traced Python allocations during finalization (model inference and
the filesystem cache excluded). The original three-action inference run used
the earlier logger that also accumulated output rows in memory.

**Clock hard, complete.** The VLM-off and unprompted exact-category queries
both returned empty on all 203 frames. All 203 triggered phrase grounding;
66 yielded a unique box with reference IoU ≥0.5 and 137 yielded one box
below threshold. On unprompted inventory matching, 35 owner regions were
assigned another label and 168 had no unique sufficient overlap. Time from
local model loading through the first category query was 5.97 s. Median
and p95 total per-frame update times were 7.81 and 8.75 s on CPU. Peak RSS
was 2,209 MiB. Scoring independently reopened the 203 source images and
masks, checked their digests and recomputed overlaps from the retained boxes.

**Clock full, complete.** All 205 disabled and passive exact-category queries
were empty. Phrase grounding returned one box per frame. Independent replay
against all 205 original RGB images and masks verified 115 boxes at IoU ≥0.5
and 90 below threshold. Full-image inventory assigned a different label to
52 owner regions and left 153 without a unique sufficient overlap. The first
query was available after 6.79 s. Median and p95 updates took 7.81 and 8.68 s
on CPU. Peak RSS was 2,236 MiB.

The choice of reference changes how many single proposals pass. With the
same predicted boxes and IoU threshold (0.5), replacing each SAM owner mask
by its tight axis-aligned bounding rectangle gives 134/203 hits on Clock hard
and 144/205 on Clock full. On Clock hard, 66 passed both tests, 68 passed
only the rectangular test and 69 failed both. On Clock full the corresponding
counts were 114, 30 and 60, with one additional mask-only hit. Thus box
localization and overlap with the owner pixels measure different outcomes.
The SAM owner masks supply a recorded proxy for object extent.

**Cookiejar, complete.** All 296 unprompted exact-category queries for
`cookie jar` were empty. Phrase grounding returned one proposal on each frame:
202 passed IoU ≥0.5 against recorded owner pixels, and 94 fell below it.
Using the enclosing rectangle instead gave 283/296 hits. The first query was
available after 8.01 s. Median and p95 total updates took 7.99 and 8.59 s
on CPU, with 2,246 MiB peak process RSS. The three-action service exited
with status 0 under a 4 GiB cap and zero swap. All 704 journal rows matched
the final outputs exactly. Across these correlated frames the named query
localized 383/704 by the mask criterion and 561/704 by the rectangle
criterion. The reference is a recorded SAM owner mask. This experiment
assesses image localization, with no independent 3D or instance-name truth.

[Per-frame candidates and rechecked scores](../../benchmarks/receipts/v3/laval-semantics/)

### Query cadence on the recorded Laval sequences

This causal replay asks how long a previously observed image box remains
useful when inference is skipped. Starting at frame zero, refresh every
1, 2, 4 or 8 frames. On frame `i` use only the named-query result from frame
`i - i % interval`, in its original pixel coordinates. Score it against
the *current* owner mask at IoU ≥0.5. The reference mask never chooses
the refresh or moves the box. Every interval includes all 704 target frames.

| Refresh interval | Query updates | Clock hard /203 | Clock full /205 | Cookiejar /296 | Pooled hits /704 | Fresh hits lost / new hits gained |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 704 | 66 | 115 | 202 | 383 | 0 / 0 |
| 2 | 353 | 64 | 108 | 201 | 373 | 25 / 15 |
| 4 | 177 | 66 | 97 | 198 | 361 | 55 / 33 |
| 8 | 89 | 56 | 77 | 155 | 288 | 136 / 41 |

Four-frame refresh retained 198 hits on Cookiejar and 97 on Clock full.
The pooled difference of 22 hides 88 frames whose classifications changed.
The receipt sums the original per-update CPU-run wall times for scheduled
frames. It excludes the cost of serving a cached answer, and provides no
online timing or evidence that an old box identifies the same 3D entity.

```sh
python "$suite/score_laval_query_interval.py" "$LAVAL" \
  benchmarks/receipts/v3/laval-semantics query-interval.json
```

[Per-sequence paired outcomes and source hashes](../../benchmarks/receipts/v3/laval-semantics/query-interval.json)

### Long-running publication with two concurrent readers

A single process replays the same 37 verified samples for 100 or 200 cycles.
Each cycle advances timestamps and supplies fresh observation IDs; the owner
and scene store persist across cycles. This exercises bounded history and
allocator behavior on a static scene. The 200-cycle run crosses the owner's
4,096-ID duplicate detection window. Sequence diversity is still 37 views.
The renderer packs buffers and the machine reader validates owner metadata.
The first cycle checks the external reference and later cycles compare each
reader to the expected owner update. Final geometry hashes agree across
versions for both run lengths. The final shared scene also matches the owner's
mesh and contributing observations.

| 7,400 updates | Frames/s | CPU seconds | Writer p95 | Render p95 | Machine p95 | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| surface-owner | 171.3 | 43.31 | 6.95 ms | 7.04 ms | 6.98 ms | 140.12 MiB |
| shared scene | 170.1 | 43.62 | 7.01 ms | 7.09 ms | 7.04 ms | 139.01 MiB |

Both readers consumed every revision in all four processes. The 3,700-update
pair ran reconstruction baseline then shared-state; the 7,400-update pair ran shared-state then v2. One process per
version per length limits timing precision. Each ran on CPUs 5–7 with a
separate CPU semantic workload on CPUs 0–3. Warmup and history filling are
included. No GPU work is involved in these publication paths.

```sh
PYTHONPATH="$CHECKOUT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 5-7 \
  .venv/bin/python benchmarks/surface_mesh/bench_recorded_publication.py \
  "$SAMPLES" "$OUT" --cycles 200 --scene-store
```

Use the reconstruction baseline checkout on PYTHONPATH and omit `--scene-store` for the owner run.
[Per-cycle RSS, latency, throughput and final mesh hashes](../../benchmarks/receipts/v3/tabletop-endurance/)

For the paced endurance run, append `--scene-store --rate-hz 15 --cycles 1461`
to the single-process shared-state harness command (replace the earlier cycle count).
This schedules 54,057 updates over just over one hour on the monotonic clock,
under a 512 MiB service limit with swap disabled. Each frame is due at its
original scheduled time even after a stall. The receipt reports frame-start
lag, the number of publications later than the next scheduled frame, both
reader counts, per-cycle resident memory, peak RSS and final geometry checks.
The paced shared-state replay completed 1,461 cycles in 3,603.746 seconds (15.0002
updates/s). All 54,057 publications finished before the next scheduled frame.
Start lag was 0.065 ms at p95 and 4.944 ms at maximum. Decode-to-publication
p95 was 7.695 ms. The render and machine readers each consumed 54,057 revisions
through revision 54,057, with decode-to-read p95 of 7.757 and 7.719 ms.
The final published mesh and contributing observations matched the owner.

Cycle-end VmRSS rose from 112.48 to 147.39 MiB (+34.91 MiB). The full
cycle-end range was 36.62 MiB, with a maximum sample of 149.10 MiB.
Linux getrusage reported 147.76 MiB peak RSS separately. Sampling includes
the measurement harness and its timing lists. The process used 347.86 CPU
seconds and exited with status 0. The observer recorded zero cgroup OOM
events. This is repeated local CPU replay of 37 measured tabletop frames
with two in-process readers. Sensor acquisition, GPU inference, network
transport and physical display are outside the measured interval.
[Per-cycle samples, final mesh hashes](../../benchmarks/receipts/v3/tabletop-endurance/v3-hour.json)
and [service exit](../../benchmarks/receipts/v3/tabletop-endurance/v3-hour-exit.json).

A separate deterministic reader check replayed the 128 saved COCO128
inventories with an eight-entry change history. A reader polling every
publication received 128 changes in 128 reads. A reader polling every eight
received all 128 in 16 reads. Polling every nine triggered 14 explicit
resnapshots, followed by two contiguous changes at the final read. At every
read, the returned snapshot matched the source image digest and the saved
inventory. This checks recovery at a known revision gap. The concurrent
tabletop runs above measure scheduling and latency.

```sh
PYTHONPATH=. python benchmarks/semantics/check_reader_history.py \
  "$COCO/coco128.zip" benchmarks/receipts/v3/coco128 > history.json
cmp history.json benchmarks/receipts/v3/coco128-queries/history.json
```

### Shared versus duplicated reconstruction (E2)

Both modes must deliver a render buffer and a machine query before the next
frame starts. In shared mode one shared-state owner integrates the frame and publishes
a snapshot to both worker threads. In duplicated mode each thread decodes
the same input, integrates it in a separate reconstructor, publishes to its
own store, and produces one output. The transform, resolution, observation
history policy, CPU affinity (5–7) and thread limits match. For each of the
37 revisions, all ten processes returned identical render-buffer hashes and
machine metadata (revision, owner version, readiness, mesh sizes and evidence
count). The in-process comparison excludes network transfer and display.

| Five-process median | Shared | Duplicated |
|---|---:|---:|
| Decode/integrate calls per run | 37 | 74 |
| Compressed bytes requested per run | 21,851,875 | 43,703,750 |
| Process CPU time | 244 ms | 496 ms |
| Wall time | 244 ms | 307 ms |
| Time until both outputs, p95 | 8.96 ms | 11.89 ms |
| Peak process RSS | 111.5 MiB | 136.1 MiB |

Five pairs alternated order, starting with shared mode. Across runs paired by
order, shared mode used less CPU time and memory in every pair. Compressed
bytes count logical file reads; the warm page cache can serve those reads.
The per-frame barrier and render digest computation differ from the
latest-revision publication benchmark. Use these timings within this pair
of modes.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 5-7 \
  .venv/bin/python benchmarks/surface_mesh/bench_shared_computation.py "$SAMPLES" shared "$OUT"
```

Use `duplicated` for the independent pair of reconstructors.
[Per-frame output hashes, queries and latency for ten runs](../../benchmarks/receipts/v3/shared-computation/)

### Task-conditioned observability against Vicon (E4)

Score every non-initial optimizer update in the archived three-action Laval
graph capture (21 Clock hard, 15 Clock full, 32 Cookiejar). Each task queries
the object origin defined by the common frame-zero Vicon alignment. The
depth task uses its camera Z coordinate; the position task uses its XYZ
location. Ground truth at the source keyframe supplies the outcome: absolute
depth error or Euclidean position error ≤10 mm. Threshold and tasks are
fixed across policies. A full-pose decision uses the standard Schur gate. A
task-row decision requires connection to the prior and local observability
of all requested Jacobian rows. These decisions use the stored graph
linearization and the initial alignment only.

| Task / policy | Correct accept | False accept | False reject | Correct reject |
|---|---:|---:|---:|---:|
| Depth, unconditional | 42 | 26 | 0 | 0 |
| Depth, full pose | 12 | 2 | 30 | 24 |
| Depth, task rows | 12 | 2 | 30 | 24 |
| XYZ, unconditional | 15 | 53 | 0 | 0 |
| XYZ, full pose | 10 | 4 | 5 | 49 |
| XYZ, task rows | 10 | 4 | 5 | 49 |

The two gates agree on every update for both tasks. Gating reduces erroneous
acceptances and also discards accurate estimates, especially on depth.
This capture supplies no evidence of improved task acceptance over the full
pose gate. Counts describe 68 selected optimizer updates, with repeated
observations of each object. They do not estimate frame-level population
recall, operator success or observation acquisition time.

```sh
OPENBLAS_NUM_THREADS=1 "$BT_VENV/bin/python" \
  benchmarks/competitors/2026-11-21-public-suite/bench_task_gates.py \
  "$OBSERVABILITY" "$CAPTURES" "$LAVAL" "$OUT"
```

[Per-update errors, acceptances and input hashes](../../benchmarks/receipts/v3/task-gates.json)

### Revision-aware dispatch in the SO-101 simulator (E5)

Nine fresh SIRA MuJoCo environments reconstruct the same tabletop cloud
(hash identical across trials). Each simulation starts with the same selected
inspection point and one valid plan. Before dispatch, the script either
makes no change, publishes an unrelated fixed simulation-world reference,
or selects another measured point. Three policies receive identical events.
Cached execution uses the original command. Revision-wide invalidation
replans after any scene revision. Dependency-aware execution checks the
plan against the current snapshot before dispatch. All use the same
80-step approach, 70 mm above the selected point. Success requires controller
acknowledgement and an endpoint within 15 mm of the currently requested goal.

| Policy | Successful / 3 | Stale commands | Replans | Unnecessary replans |
|---|---:|---:|---:|---:|
| Cached | 2 | 1 | 0 | 0 |
| Any scene revision | 3 | 0 | 2 | 1 |
| Plan dependencies | 3 | 0 | 1 | 0 |

With the target changed, the cached endpoint missed the requested goal by
183.1 mm. Replanning gave a 2.6 mm error. All trials advanced simulation
time by 0.32 s. This is a deterministic intervention test with scripted
operator input and a known simulator world frame. It does not quantify
human workload, physical execution or wall-clock recovery time.

```sh
MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$SIRA_PYTHON" benchmarks/planning/bench_so101_revision.py \
  "$SIRA/examples/single_cup_coffee_config.json" "$OUT"
```

The archived run used host revision `e6f4cce40d4b6da6e88b2bec82cba0a63259928f` before the SIRA package rename, with MuJoCo 3.3.0. The current script imports `sira`.
[Per-trial selections, decisions, endpoints and simulation times](../../benchmarks/receipts/v3/so101-planning.json)

A separate three-policy check resets the scene after planning, rebuilds the
same measured tabletop from the stationary simulator, and selects the alternate
vertex. Entity ID, scene ID and numeric revision (2) match the old plan, but
the epoch advances from 0 to 1. The planning API reports
`scene_scope_changed`. Cached dispatch missed the current goal by 183.10 mm.
Both full-cursor comparison and dependency revalidation replanned and
reached within 2.57 mm. To reproduce, add `--events reset_and_reselect`
to the command above with a new output path.
[Pre-reset and dispatch cursors, source hashes and measured endpoints](../../benchmarks/receipts/v3/so101-reset.json)

### Human and machine interface consistency (E3)

Replay the three archived Laval graph captures through the shared-state publication API.
For each admitted update, parse the actual viewer PLY and the machine JSON.
Check the scene cursor, entity, coordinate frame, pose matrix, observation
and geometry owner revision against the original optimizer capture. Compare
every rendered XYZ to its measured inlier in camera coordinates. This last
check uses the source NPZ instead of relying on agreement between two
serializations produced by the same application.

| Sequence | Optimizer updates | Admitted publications checked | Vertices checked |
|---|---:|---:|---:|
| Clock hard | 22 | 4 | 42 |
| Clock full | 16 | 7 | 102 |
| Cookiejar | 33 | 3 | 31 |

All 14 publications agreed on pose and provenance. Across 175 vertices the
largest absolute coordinate discrepancy was 6.04e-16 m. Deliberately pairing
the previous exported view with the current machine query produced different
cursors in all 11 available consecutive pairs. This is a constructed
one-publication delay; it gives no estimate of lag frequency in a live viewer.
These PLYs represent admitted sparse inliers. The graph captures were
recorded in the historical evaluation.

```sh
for action in clock-hard clock-full cookiejar; do
  mkdir -p "$OUT/$action"
  OPENBLAS_NUM_THREADS=1 .venv/bin/python examples/replay_graph_updates.py \
    "$OBSERVABILITY" "$CAPTURES/$action/graph-feedback.json" --geometry-dir "$OUT/$action" \
    > "$OUT/$action/machine.jsonl" || exit 1
done
.venv/bin/python benchmarks/competitors/2026-11-21-public-suite/check_interface_replay.py \
  "$OUT" "$CAPTURES" "$OUT/verification.json"
```

[Rendered geometry, machine outputs and source checks](../../benchmarks/receipts/v3/interface-replay/)

### Multi-category image inventory protocol

COCO128 provides 128 annotated COCO training images for a complementary
development test of full-scene inventory. Use all images in filename order.
The model receives each RGB image and the full-image detection prompt alone.
Publish its candidates into one SceneStore and issue exact case-insensitive
category queries for all 80 labels at the current revision. The VLM-off
control queries an empty semantic state. A missing answer denotes unknown.
Score presence using unique labels per image and localization by maximum
one-to-one matching of same-class boxes at IoU ≥0.5. Report unmatched in-
vocabulary predictions and out-of-vocabulary predictions separately. The
latter have incomplete reference coverage. No synonyms or score thresholds
are fitted to this collection. Model training overlap is possible.

Use the [COCO128 image and annotation archive](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip)
and the [v8.3.0 category map](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.0/ultralytics/cfg/datasets/coco128.yaml).
Their SHA-256 hashes are respectively
`61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e`
and `5e5fdd672914b033e0a1fcbda3e16310cf9d9007f64f6b0666392c001a03ed13`.
The Linux replay uses CPUs 4–5, a 3500 MiB cgroup maximum and zero swap.
The timed interval includes compressed RGB input, inference, publication
and 80 category queries. Scoring and annotation reads follow the timed interval.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 taskset -c 4-5 \
  "$FLORENCE_PYTHON" benchmarks/semantics/bench_coco_inventory.py \
  coco128.zip coco128.yaml frames.jsonl summary.json
```

All 128 images completed. Of 362 annotated (image, category) pairs, 282
returned at least one exact-category candidate (77.9% recall). Of the 304
positive category queries, 282 corresponded to an annotated class on the
same image (92.8% precision). The empty semantic control returned zero
positive queries. Among 929 annotated instances, 564 matched distinct
same-class predictions at IoU ≥0.5 (60.7% recall). There were 718 in-
vocabulary predictions and 343 other labels. A returned class can therefore
be correct at image level while individual detections still miss the object.

The annotations span 71 categories; 67 received at least one supported exact
answer. Averaging recall equally over the 71 annotated categories gives
75.0%. For example, dining table was retrieved on two of ten annotated
images, remote on one of five, and cell phone on one of five. These counts
describe exact query names. Run the verifier with `--by-category PATH` to
reproduce the [full category breakdown](../../benchmarks/receipts/v3/coco128/by-category.json).

The first full inventory and its 80 category queries took 4.18 s from local
model load start. All images together had frame-update p50/p95 of 3.32/6.26 s
on this CPU setup. SAM2 and depth grounding were outside this RGB inventory
experiment. All image and annotation hashes and both policy totals were
rechecked against the original archive. Use
`benchmarks/semantics/verify_coco_inventory.py` with the archive, config,
compressed journal and summary to repeat the check.
[Per-image boxes and measured totals](../../benchmarks/receipts/v3/coco128/)

### Reading an already published semantic inventory

Replay the 128 recorded COCO inventories in five fresh CPU processes. For each
publication, query all 80 categories in class-ID order. Each timed read acquires
the current snapshot and materializes the matching regions. Outside the timed
interval, verify the cursor, RGB digest and category counts against the inference
receipt. Each run contains 10,240 reads, including 304 that returned a candidate.
On CPU 6, the within-run read p95 ranged from 1.23 to 1.28 µs; among positive
queries alone it ranged from 1.71 to 1.95 µs. Publishing a prepared observation
had p95 of 16.29–18.08 µs. These are single-reader, warm, in-process timings on
one image source, including Python timer overhead. The seconds-scale inference
time above applies when a new image must be interpreted.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 6 "$FLORENCE_PYTHON" \
  benchmarks/semantics/bench_inventory_queries.py coco128.zip coco128.yaml \
  benchmarks/receipts/v3/coco128 "$OUT/run-1.jsonl.gz"
```

[All 51,200 read times, per-class hit counts and publication times](../../benchmarks/receipts/v3/coco128-queries/)

### Object reconstruction from streaming odometry

For each sparse trajectory, fuse the measured owner-mask depth in two arms.
The estimated-pose arm uses the archived streaming CPU transforms. The Vicon
control uses reference transforms from the same source frames. Both invert
the current-from-initial camera transform to integrate in frame-zero camera
coordinates. Missing estimates exclude the same frames in both arms,
including from the Vicon control. Erode masks by one pixel, back-project
every retained depth in [0.1, 2.0] m, and fuse at 4 mm. Retire each frame's
contribution immediately after integration: these finished trajectories have
no pending pose corrections. The map has a 250,000-voxel limit. Require
support from at least two frames and select up to 1,500 points. The scoring
mesh uses 100,000 samples with seed 17 and the frame-zero Vicon gauge.
Each arm ran in a fresh CPU process under a 1 GiB cgroup with swap disabled.
Vicon gives a reference-pose control, with the same measured depth noise,
visibility limits and masks as the estimated-pose arm.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$BT_VENV/bin/python" \
  benchmarks/competitors/2026-11-21-public-suite/score_sparse_surfaces.py \
  "$LAVAL/$ACTION" "benchmarks/receipts/v3/laval-sparse/$ACTION/frames.jsonl" \
  "$MODE" "$OUT/$ACTION/$MODE"
```

Use `sparse` and `vicon` for MODE. The historical Point2Pose surface
experiment admits promoted keyframes according to its own policy.

| Sequence | Integrated frames | Depth samples | Sparse / Vicon F1 at 10 mm (%) | Sparse / Vicon forward p95 (mm) |
|---|---:|---:|---:|---:|
| Clock hard | 86 | 1,427,700 | 69.77 / 80.37 | 25.24 / 10.66 |
| Clock full | 205 | 3,957,114 | 40.92 / 94.55 | 84.67 / 10.03 |
| Cookiejar | 296 | 4,667,010 | 34.10 / 97.12 | 179.46 / 9.87 |

The table scores the 1,500 selected points in every arm. Selection matters:
on Cookiejar the full supported clouds had forward p95 of 183.96 mm with
sparse poses and 121.29 mm with Vicon poses. On Clock hard this full-cloud
metric favored the sparse arm (59.28 versus 86.64 mm), even though its
selected cloud had lower F1. Across six processes the highest peak RSS was
448 MiB, including scoring. Reopening all six selected clouds and rescoring
them reproduced all five reported budgeted metrics at stored precision.
Pass `--verify-selected` to the same command to repeat this check.
[Selected point clouds, support counts, frame indices and metrics](../../benchmarks/receipts/v3/laval-sparse-surfaces/)

### Reference-frame interval ablation for streaming CPU odometry

The sparse tracker normally composes one relative pose per usable frame.
A second policy retains a reference for eight frame indices and also saves
the latest usable reference. If tracking the older reference fails, try the
latest one. After a successful fallback, promote the current usable frame.
This retains at most two grayscale reference images and two sets of 128
features. The interval was chosen as a fixed ablation and applied unchanged
on all three development sequences. Depth inputs, masks, initialization, PnP
settings and scoring are identical to the one-reference experiment. On Clock
hard the refactored default reproduced every original pose, unavailable
status, correspondence count and inlier count across all 203 frames.

Append `--reference-interval 8` to the streaming CPU replay command above.

| Sequence | Post-initial poses (both) | Strict hits, interval 1 / 8 | Mean translation error, interval 1 / 8 |
|---|---:|---:|---:|
| Clock hard | 85/202 | 14 / 14 | 22.1 / 49.8 mm |
| Clock full | 204/204 | 8 / 7 | 101.2 / 300.0 mm |
| Cookiejar | 295/295 | 31 / 24 | 139.2 / 265.2 mm |

The eight-frame reference increased mean translation error on all three
sequences and yielded the same or fewer strict successes. Its tracking p95
was 17.89 ms on Clock hard and 22.48 ms on Clock full. Tracker process peaks
ranged from 200.8 to 208.6 MiB. Interval one remains the default.
[Trajectories, RSS and independent Vicon scoring](../../benchmarks/receipts/v3/laval-sparse-anchor8/)

### Matched pose-publication regression

Replayed the same three captured Laval graphs with the baseline full-pose gate
(e9dc396) and the shared-state gate (d177219). Each run verified the capture and
reduced-matrix digests and the source and current frame indices. Across 71
optimizer records, 34 were connected non-initial updates. All 34 produced
identical ranks, decision reasons and bitwise 6×6 marginal-information
matrices. Both versions admitted the same four Clock-hard, seven Clock-full
and three Cookiejar poses, with identical transforms. Fixed roots and
disconnected records retain their recorded connectivity status. This
regression covers pose admission given recorded optimizer outputs; it
does not rerun the upstream neural correspondence frontend.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python \
  benchmarks/competitors/2026-11-21-public-suite/check_pose_publication_regression.py \
  "$CHECKOUT" "$OBSERVABILITY" "$CAPTURES" "$OUT"
```

[Both checkouts' complete decision records](../../benchmarks/receipts/v3/pose-publication/)

### Installation and Python compatibility

At d177219, local source checkouts passed all 127 tests on CPython 3.10.12,
3.11.15 and 3.12.13. Each pure-Python backend run passed 126 tests and skipped
the native-only case. The 3.10 run used NumPy 1.26.0, SciPy 1.11.4, OpenCV
4.8.0 and Pillow 10.0.0; the 3.11 run used NumPy 2.4.6, SciPy 1.17.1,
OpenCV 5.1.0 and Pillow 13.0.0. Both environments executed the installed
`evidencescene scene-demo` command. A separate clean Python 3.12 wheel
install executed the dual-interface demo and both exploration help commands
without PyTorch. The same wheel in the vision environment ran Florence plus
SAM 2 on the registered Clock-full RGB-D image; the PNG and query shared
the revision and 39,577 supported depth pixels for the returned chair.

On Clock-full frame 23, both installed RGB exploration commands reproduced
the archived bfloat16 candidates exactly. The default single-image command
reproduced the float32 candidates. The exported PNG carried the same cursor,
image digest and precision as its API observation. [Installed-wheel checks](../../benchmarks/receipts/v3/cpu-precision/installed.json)

### CPU pose tracking evaluation

The fixed edge-refined CPU candidate scores .8790 vs .8555 on nine YCBInEOAT sequences with reference masks and .8919 vs .8682 with cached SAM 2 masks. These are equal-sequence means of failure-inclusive ADD AUC to 100 mm. In the predicted-mask condition the CPU candidate returned 7,408 of 7,440 post-initial poses, with zero rotation errors over 90°. Composed-native BundleTrack returned 7,366, including one over 90°. The same CPU configuration essentially ties the three-sequence Laval Vicon mean (.8748 vs .8741) and trails by .0560 on Clock-hard. Three independently evaluated DexYCB objects yielded .9725 vs .9246 against their archived single-object BundleTrack runs. They share a short camera sequence. The SDK now defaults to the edge-refined multiview backend. [Methods, limitations, trajectories, and SDK invocation](../../benchmarks/replacements/dense-rgbd-odometry/README.md#full-paired-evaluation)

On a private Colab T4 the edge-refined CPU SDK and a fresh composed-native BundleTrack replay processed the same 663 bleach0 frames and returned 658 and 655 post-initial poses. Failure-inclusive ADD AUC was .8362 vs .7150. Full registered update latency was 57.55 vs 230.61 ms at the median and 110.80 vs 284.27 ms at the 95th percentile. The corresponding process peaks were 148 and 2,690 MiB RSS, with 0 and 3,446 MiB sampled GPU allocation. This deployment comparison covers one complete sequence. Algorithm and execution device vary together in that T4 comparison. [Colab resources and independently rescored trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/colab-t4/paired-score.json)

### CUDA pose tracking on matched hardware

Separate processes ran the edge-refined SDK on the Ryzen 7 9800X3D CPU and on the RTX 5090, with the same decoded inputs and initialization gauge. On all 663 reference-mask bleach0 frames, the median update fell from 12.98 to 8.21 ms and p95 from 21.62 to 18.35 ms. Both returned 658/662 poses and scored .83618 ADD AUC. Peak process RSS was 137/435 MiB and sampled process GPU memory was 0/514 MiB for CPU/CUDA. Timings exclude initialization, mask generation, decoding and fusion. [Resource measurements and trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/5090-cuda/paired-score.json)

Across nine YCBInEOAT sequences, CUDA SDK / archived BundleTrack CUDA mean ADD AUC was .8864/.8555 with reference masks and .8918/.8682 with shared SAM 2 masks. Both GPU implementations ran on the same host in different sessions. The SDK led on 7/9 and 8/9 sequences, respectively. With SAM 2 masks, the five-object cluster interval for the paired mean AUC difference included zero. Each condition scored 7,440 post-initial frames. Reference-mask bleach-hard shows a material device-dependent trajectory change at frame 343. [Per-device results and per-sequence deltas](../../benchmarks/replacements/dense-rgbd-odometry/receipts/cuda-device-comparison.json)

On the three 1080p Laval sequences, CUDA returned all 701 post-initial poses and averaged .8747 ADD AUC against .8741 for archived BundleTrack. Clock-hard favored BundleTrack (.8436/.8958) and Cookiejar favored the CUDA SDK (.8639/.8133). On the three DexYCB objects from one 74-frame action the means were .9725/.9246.

### Independent three-way replay on Tesla T4

Three isolated processes replayed the same 663 reference-mask bleach0 frames sequentially on one private Colab Tesla T4. Update timing excludes decoding, mask generation, initialization and downstream fusion. Memory is peak worker RSS and sampled GPU allocation. Independent scoring checked all timestamps and pose hashes, aligned each trajectory at frame zero and assigned zero to missing post-initial poses.

| Implementation | ADD AUC | Poses | Rotation >90° | p50 (ms) | p95 (ms) | Peak RSS (MiB) | Sampled GPU (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene CPU | 0.83618 | 658/662 | 0 | 50.34 | 92.89 | 148 | 0 |
| EvidenceScene CUDA | 0.83618 | 658/662 | 0 | 31.79 | 64.82 | 461 | 114 |
| BundleTrack CUDA | 0.71928 | 655/662 | 0 | 228.99 | 275.85 | 2719 | 2750 |

[Trajectories and scoring](../../benchmarks/replacements/dense-rgbd-odometry/receipts/colab-cuda/paired-score.json)

### Tracking update latency with bounded image operations

On a shared RTX 5090 the SDK at 693dcc2 reproduced every archived CUDA pose and abstention from the 28 inspected conditions, totalling 16,408 frame records. The optimized implementation uses mask bounds and the spatial footprints of image operators. Alternating four fresh processes on Clock-hard gave median update times of 38.13 ms before and 27.65 ms after, with p95 of 49.58 and 38.99 ms. On reference-mask bleach0 the corresponding medians were 7.98 and 6.52 ms, with p95 of 17.26 and 17.01 ms. A tighter crop that passed all sampled Laval frames changed corner selection in synthetic repeated textures and was discarded. The earlier three-way Colab results use the preceding implementation. The nine reserved YCB-M scene groups remain unopened. [Matched timings and trajectory hashes](../../benchmarks/replacements/dense-rgbd-odometry/receipts/transfer-optimization/)

### Pose agreement under repeated texture

On nine procedural half-turns with asymmetric color or depth cues, the optional appearance/depth check supported all nine default CUDA poses although every rotation error exceeded 179.99°. A separate multiple-hypothesis experiment selected 43/45 clean asymmetric poses (maximum error 0.225°), but returned three severe errors among 44/45 noisy asymmetric poses. On a subsequent tilted and partly occluded plane stress it selected 19/24 asymmetric poses and withheld all 24 physically ambiguous ones. On 77 real development pairs spaced 15 frames apart the experiment scored 0.87016 failure-inclusive ADD AUC against 0.88010 for the primary. These results do not qualify the experiment for the default tracking path. [Frozen variants, all poses and failures](../../benchmarks/replacements/dense-rgbd-odometry/receipts/rotation-alias/)

### Depth uncertainty and the first usable reference

A sparse depth median beat archived BundleTrack on 24/28 development conditions, one more than the default. Its equal-condition mean AUC increased from 0.89874 to 0.89996. Across two additional preregistered development scenes it reproduced the default's 336/1,466 scorable frames and 0.20938 failure-inclusive ADD AUC. A directional depth filter also led on 24/28 conditions yet lost 0.11628 AUC on reference-mask bleach0. Neither result establishes general superiority. In a separate initialization experiment, ranking the existing Shi–Tomasi responses at depth-supported pixels added three first-visible initializations on those two scenes, gained zero scorable later frames and lost 465 raw pose returns. Two subsequent scenes, evaluated after freezing the candidates, yielded exactly 480/1,830 scorable frames and 0.24216 AUC for all initialization policies. The production SDK retains its existing measurement and initialization policies. [Scores, poses, frozen partitions and source patches](../../benchmarks/replacements/dense-rgbd-odometry/receipts/sparse-depth-precision/)

### Colab trajectory repeatability

Three T4 bleach0 replays used the same native library and binding digests. BundleTrack returned the same 655 post-initial poses by frame index and scored 0.71504, 0.71928 and 0.69960 ADD AUC. For each post-initial frame with all three poses, we compared all pairs in the same frame-zero object gauge. The largest translation spread was 4.64 mm and the largest rotation spread was 4.49°. Across three CPU SDK runs, and separately across two CUDA SDK runs, all 663 pose and status records agreed exactly. Older resource records identify the recording, timestamps and source artifacts. Only the latest run also bound the decoded observation digest at each worker. These repeated trials cover one recording. [Scores and trajectory hashes](../../benchmarks/replacements/dense-rgbd-odometry/receipts/colab-ycb-suite/bleach0-t4-repeats.json)

### Independent Colab cracker-box reorientation replay

On a separate private Colab Tesla T4, all three implementations replayed the same 375 reference-mask cracker-box reorientation frames. This recording was selected because the archived BundleTrack trajectory was more accurate. Independent rescoring gave 0.92949 ADD AUC for EvidenceScene CUDA and 0.93843 for fresh BundleTrack CUDA, with 374/374 and 373/374 poses. Their median registered update times were 47.87 and 208.03 ms. The SDK used the bounded image operations. The resource receipts bind all three processes to one VM boot and their decoded inputs to the local scoring copy. [All trajectories and measurements](../../benchmarks/replacements/dense-rgbd-odometry/receipts/colab-cracker/)

| Implementation | ADD AUC | Poses | Rotation >90° | p50 ms | p95 ms | RSS MiB | GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EvidenceScene CPU | 0.92931 | 374/374 | 0 | 90.04 | 176.35 | 146 | 0 |
| EvidenceScene CUDA | 0.92949 | 374/374 | 0 | 47.87 | 98.82 | 454 | 116 |
| BundleTrack CUDA | 0.93843 | 373/374 | 0 | 208.03 | 289.13 | 2499 | 5084 |

## Paired Tesla T4 tracking across the reference-mask suite

On the nine YCBInEOAT development recordings with reference masks, the CUDA SDK scored higher than BundleTrack on 7 and lower on 2. BundleTrack led on cracker-box reorientation (0.9384 versus 0.9295) and the hard bleach recording (0.8922 versus 0.8898). The descriptive 95% percentile interval for the mean paired AUC difference, resampling the five object identities, was [0.0145, 0.0564]. All three backends replayed identical inputs in isolated processes on one private Tesla T4. Each recording receives equal weight in the mean ADD AUC. Missing estimates contribute zero across 7,440 post-initial frames. Timing uses the 7,412 post-initial frames on which all three backends ran an update. Each time column gives the median of nine recording-level quantiles. Measurements exclude image decoding and mask generation.

| Backend | ADD AUC | Published | Rotation >90° | p50 ms | p95 ms | Peak RSS MiB | Sampled GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| EvidenceScene CPU | 0.8790 | 7402 | 0 | 72.94 | 147.64 | 155 | 0 |
| EvidenceScene CUDA | 0.8864 | 7402 | 0 | 34.91 | 81.34 | 454 | 120 |
| BundleTrack CUDA | 0.8499 | 7364 | 0 | 242.64 | 308.44 | 3298 | 5710 |

[Trajectory and resource receipts](../../benchmarks/replacements/dense-rgbd-odometry/receipts/colab-ycb-suite/reference-summary.json)

### Publication criteria and current matched tracking results

The release comparison requires the same frozen SDK to gain at least 0.01 recording-weighted ADD AUC on each of the reserved DexYCB and moving-camera evaluations. The lower paired 95% confidence bound must exceed zero. Pose coverage must reach native BundleTrack’s coverage, and the fraction of published rotations wrong by more than 90° must be at most native’s fraction. Both final evaluations are reserved. [Protocol and split definitions](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/transfer-protocol.md)

Each development row below includes every registered target from four actions and two cameras on the same Colab T4 and VM boot. Counts are SDK / native. Missing poses earn zero AUC. Each cohort contains two subjects.

| Development tracks | Frozen SDK | Recording-weighted AUC difference | Published poses | Severe rotations | End-to-end frames/s | Paired evidence |
|---|---|---:|---:|---:|---:|---|
| Original 30 | Gap-only recovery, 4fa9dd7 | +0.01692 | 1,936 / 1,965 | 0 / 15 | 10.97 / 3.01 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-occlusion-original/) |
| Next 38 | Measured gap recovery, 5224e1c | −0.00164 | 2,246 / 2,251 | 0 / 0 | 13.26 / 3.17 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-verified-gap/) |
| Next 38 | Local background calibration and target bearings, b77ebca | +0.02334 | 2,317 / 2,251 | 0 / 0 | 12.53 / 3.17 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-bearing/) |
| Further 36 | Gap-only recovery, 4fa9dd7 | −0.02712 | 2,407 / 2,572 | 0 / 87 | 10.22 / 2.94 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-occlusion/) |
| Further 36 | Local background calibration and target bearings, b77ebca | −0.02712 | 2,407 / 2,572 | 0 / 87 | 11.52 / 2.94 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-bearing-transfer/) |
| Further 36 | Measured grasp motion, 2da2880 | −0.01492 | 2,460 / 2,572 | 0 / 87 | 9.34 / 2.94 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-motion/) |
| Original 30 (previously inspected) | Combined SDK, 0bfaf9e | +0.01815 | 1,940 / 1,965 | 0 / 15 | 9.41 / 3.01 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-combined-original/) |
| Next 38 (previously inspected) | Combined SDK, 0bfaf9e | +0.02700 | 2,335 / 2,251 | 0 / 0 | 9.11 / 3.17 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-combined-second/) |
| Further 36 (previously inspected) | Combined SDK, 0bfaf9e | −0.01492 | 2,460 / 2,572 | 0 / 87 | 8.23 / 2.94 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-combined-third/) |
| New 34 | Combined SDK, 0bfaf9e | +0.00665 | 2,238 / 2,301 | 0 / 0 | 8.91 / 3.00 | [Raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-integrated-recovery/) |

On the four previously unopened actions (34 tracks), the combined SDK's paired 95% interval was +0.00559 to +0.00771. The four recording-level AUC differences were +0.00434, +0.00683, −0.03801 and +0.05342. The interval resamples just two subjects. Accuracy fell short of the 0.01 release threshold and the SDK returned 63 fewer of 2,430 labeled poses. On grasped targets alone the AUC difference was −0.01973 (497 versus 558 of 572 poses). The SDK's steady update p50/p95 was 53.3/217.9 ms versus 201.6/314.8 ms for native, with sampled peak GPU memory of 324 versus 3,402 MiB. [Recording, subgroup and systems evidence](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-integrated-recovery/summary.json)

On the local RTX 5090, adding measured grasp support (c7b7c72) to 0bfaf9e recovered 8, 0, 26 and 2 additional poses on the 30-, 38-, 36- and 34-track cohorts, respectively. Both candidates returned zero rotations wrong by more than 90° across the 138 tracks. The 36-track cohort supplied most of the gain and informed the design. [Original 30](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-hand-original/summary.json) · [Next 38](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-hand/summary.json) · [Further 36](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-hand-grasps/summary.json) · [Latest 34](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-hand-fresh/summary.json)

A later SDK (a2ee3f3) initialized a separate object map from the visible surface after a grasp and required a second observation of the grasp motion to confirm its original coordinate frame. On the inspected drill it returned 71/73 labeled poses versus 36 for c7b7c72, raising ADD AUC from 0.44891 to 0.56926. Among the 35 additional poses, the largest centroid error was below 100 mm and every rotation error was below 90°. Across all 34 development tracks, the local RTX 5090 replay returned 2,275/2,430 poses with zero severe rotations and 0.90038 track-mean ADD AUC. In the separate local study, fitting a rigid transform to matching color and depth from the partially visible surfaces introduced 31 severe rotations on the drill. [SDK trajectories and diagnostic controls](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-grasp-submap/inspected-grasps/) · [All 34 tracks](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-submap-fresh/summary.json)

On the same six inspected grasp streams, a further candidate (11ae0ab) compared hand-motion hypotheses against measured object surfaces on the GPU. It added 15 poses across two marker views and one clamp view. Every pose previously returned by a2ee3f3 stayed identical; none of the 15 additional poses exceeded 100 mm centroid error or 90° rotation error. These six streams informed the design. The complete 138-track local replay of its parent a2ee3f3 returned 1,948, 2,335, 2,488 and 2,275 labeled poses on the 30-, 38-, 36- and 34-track cohorts, respectively, with zero severe rotations. [Six-stream trajectories and independent scoring](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/grasp-shape-consensus/inspected-grasps/) · [Parent scores on the 36-track cohort](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-submap-grasps/summary.json)

The subsequent replay of 11ae0ab on all 138 open DexYCB tracks recovered 11 poses on the 36-track cohort and four on the 34-track cohort. It produced exactly the same poses and abstentions as its parent on the 30- and 38-track cohorts. Across all four, every previously published matrix was identical, and no additional pose exceeded 100 mm centroid error or 90° rotation error. Median centroid errors on the added poses were 34.1 and 58.8 mm, respectively. All 15 gains came from recordings inspected during development. [36-track audit](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-shape-consensus-grasps/recovery-audit.json) · [34-track audit](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-shape-consensus-fresh/recovery-audit.json) · [Original 30](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-shape-consensus-original/recovery-audit.json) · [Next 38](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-shape-consensus/recovery-audit.json)

Verification against earlier grasp observations (081a1d1) added 28 poses on one previously inspected marker and preserved all other poses and abstentions on the 138 opened DexYCB tracks. The added poses had a median centroid error of 19.5 mm and a median rotation error of 31.5°. The following accuracy comparison pairs the local RTX 5090 SDK trajectories with archived T4 native trajectories after checking every input and trajectory digest. Each cohort contains four actions and two subjects. Only the 38-track cohort met all the preregistered numerical criteria on these development data. [Scorer](../../benchmarks/replacements/dense-rgbd-odometry/compare_dex_development_accuracy.py) [Frame audit](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-grasp-dense-grasps/recovery-audit.json)

| Opened tracks | Recording-mean AUC gain | Subject-cluster 95% interval | SDK / native poses | SDK / native >90° | Evidence |
|---:|---:|---:|---:|---:|---|
| 30 | +0.02164 | [+0.00668, +0.03659] | 1,948 / 1,965 | 0 / 15 | [Paired scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-grasp-dense-original/archived-native-accuracy.json) |
| 38 | +0.02700 | [+0.00293, +0.05106] | 2,335 / 2,251 | 0 / 0 | [Paired scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-grasp-dense/archived-native-accuracy.json) |
| 36 | +0.00860 | [+0.00259, +0.01460] | 2,527 / 2,572 | 0 / 87 | [Paired scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-grasp-dense-grasps/archived-native-accuracy.json) |
| 34 | +0.01090 | [+0.00553, +0.01626] | 2,279 / 2,301 | 0 / 0 | [Paired scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-grasp-dense-fresh/archived-native-accuracy.json) |

The integrated material-and-silhouette SDK (9316da3) completed the same 138 opened tracks. Compared with 11ae0ab it added 32 poses on the 36-track cohort, revised three existing poses on the first cohort and one on the last, and removed none. Against native, the recording-weighted AUC gain was positive on all four cohorts, with coverage deficits of 17, 41 and 22 labeled poses on three. The SDK ran locally and the native reference ran on T4. These rows compare accuracy only.

| Opened tracks | Recording-mean AUC gain | Subject-cluster 95% interval | SDK / native poses | SDK / native >90° | Evidence |
|---:|---:|---:|---:|---:|---|
| 30 | +0.02199 | [+0.00668, +0.03729] | 1,948 / 1,965 | 0 / 15 | [Paired scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-material-silhouette-original/archived-native-accuracy.json) |
| 38 | +0.02700 | [+0.00293, +0.05106] | 2,335 / 2,251 | 0 / 0 | [Paired scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-material-silhouette/archived-native-accuracy.json) |
| 36 | +0.00934 | [+0.00259, +0.01609] | 2,531 / 2,572 | 0 / 87 | [Paired scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-material-silhouette-grasps/archived-native-accuracy.json) |
| 34 | +0.01109 | [+0.00553, +0.01665] | 2,279 / 2,301 | 0 / 0 | [Paired scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-material-silhouette-fresh/archived-native-accuracy.json) |

The small-surface initialization experiment (b8f3faf) uses measured color, range and a foreground boundary to establish a gauge when the standard initializers abstain. On the opened foam-brick recording it scored 70 of 73 post-initial poses, at 0.95557 failure-inclusive ADD AUC. Both the preceding SDK and native returned zero scorable poses. On all 138 opened DexYCB tracks it added the gauge and 70 labeled poses, preserved every existing pose, and introduced zero severe rotations. The 34-track cohort reached 2,349/2,430 poses versus native 2,301/2,430 and a recording-balanced AUC difference of +0.04095. The two-subject bootstrap interval was [+0.00553, +0.07637]. The 30-, 38- and 36-track cohorts had identical trajectories to 9316da3. Two of four opened cohorts meet the accuracy and reliability criteria. Original and third cohorts remain 17 and 41 poses behind native. Measurements in this paragraph compare local SDK accuracy to archived native T4 accuracy. [Frame-level change audit](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-compact-gauge-fresh/recovery-audit.json) [Native comparison](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-compact-gauge-fresh/archived-native-accuracy.json)

The same small-surface SDK completed all 28 established development regression conditions. Its equal-condition AUC was 0.90113 versus 0.86274 for archived native, with 16,318 versus 16,176 of 16,380 post-initial poses and zero versus one severe rotation. It led on 24 conditions. Reference and generated masks for the same nine YCB sequences are repeated conditions in this aggregate. [Independent original-label rescore](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-patch-gauge/independent-audit.json)

A per-frame comparison across these 138 opened DexYCB tracks found four SDK poses with centroid error above 100 mm. All four came from frames 34–37 of the same clamp recording. The native comparator exceeded 100 mm on 156 poses across these cohorts. The SDK had zero rotations above 90° across all four cohorts. On the 36-track cohort the SDK gained +0.01813 recording-balanced AUC on jointly published poses and +0.00555 on SDK-only poses. Native-only poses cost the SDK 0.01434. These measurements identify both a translation failure during contact and a coverage deficit worth addressing. [Paired error decomposition](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-compact-gauge-grasps/paired-error-components.json)

The DexYCB and moving-camera development replays measure single-camera object pose tracking with a supplied target mask on every frame. Both workers receive the same decoded RGB, depth, camera intrinsics and target mask. The native adapter passes the current mask to the pinned tracker at each update. The scorer uses the reference object poses and CAD model after inference. End-to-end throughput here starts with decoding the benchmark inputs and excludes producing their segmentation. [DexYCB replay](../../benchmarks/replacements/dense-rgbd-odometry/replay_dex_observations.py) [Moving-camera replay](../../benchmarks/replacements/dense-rgbd-odometry/ycbm_validation.py)

The integrated GPU tracker (0bfaf9e) completed a paired native BundleTrack comparison across all ten opened moving-camera YCB-M recordings on one Colab T4. Of 210 registered object slots, 61 became visible. With the first-visible gauge, the SDK gained +0.47659 recording-balanced AUC with a recording-cluster 95% interval of [+0.30542, +0.62959]. On many tracks native first returned a pose one frame later. Conditional on the first jointly published reference, the difference was +0.05440 [+0.01275, +0.08939]. This analysis covered 56 tracks and 9,164 subsequent labeled frames. The SDK returned 8,397 poses and native returned 8,214, with zero and nine rotations above 90°, respectively. Five visible tracks had no common anchor, and the secondary analysis excluded 919 labeled post-initial frames altogether. Native led by 0.08592 AUC on the SDK’s worst recording under both alignments. All ten recordings had previously been opened for development. [Complete trajectories, original-data alignment and scoring](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/matched-t4/integrated-all-open/common-start.json)

Across the eight recordings with end-to-end timing for both workers, the SDK processed 5.04 decoded frames/s versus 2.84 for native across the same 8,155 calls. Across all ten recordings, steady update latency was 85.2 ms versus 286.3 ms at p50 and 470.5 ms versus 408.6 ms at p95. Sampled peak worker GPU memory was 666 versus 7,382 MiB. Peak worker RSS was 1,613,796 versus 3,199,248 KiB. The SDK has a longer update tail on this workload. [Timing boundaries and recording coverage](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/matched-t4/integrated-all-open/runtime-boundaries.json)

On the original cohort’s inspected wood-block view, the supplied mask stayed identical while all 333 initially measured target rays returned an exterior surface at least 30 mm closer for 26 consecutive frames. None matched the initial range and color. The annotated object pose stayed fixed. EvidenceScene abstained on all 26 frames. Native returned 25 poses, with a median centroid error of 64.8 mm and median rotation error of 36.4°. Those returns contribute to native coverage under the primary scoring rule. [Both raw trajectory hashes, measured rays and per-frame reference errors](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-compact-gauge-original/wood-block-visibility.json)

A contact-consistency check (2872be1) compared each disputed primary pose against two disjoint sets of target points measured near the fingertips. On the same 138 opened DexYCB tracks it revised exactly three poses, all in the clamp sequence. Centroid errors fell from 139 to 30 mm, 180 to 34 mm, and 234 to 44 mm. The fourth large translation error remained at 290 mm. No poses were added or removed. On the 36-track cohort the recording-balanced difference versus native was +0.00999981, below the specified +0.01000 threshold. Coverage was 2,531 versus 2,572. The preceding small-surface initializer also preserved every pose row on all ten opened local moving-camera recordings. [Per-frame before-and-after scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-contact-contradiction-grasps/recovery-audit.json) [Moving-camera control and candidate trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/measured-patch-gauge/)

The partial-grasp candidate (2c7f977) requires at least two independently established grasp observations to agree on an object pose. It uses only hand joints with sensor-supported range and checks the contact surface in both directions. Against 2872be1 it added four poses on a marker and one on a clamp across all 138 opened tracks. No previously published pose changed or disappeared. Rotation errors on the five additions were 42–49°, with centroid errors of 19–61 mm. All four cohorts now exceed the +0.01 recording-balanced AUC target against archived native, with positive lower two-subject bootstrap bounds. Gains on the 30-, 38-, 36- and 34-track cohorts are +0.02199, +0.02700, +0.01162 and +0.04095. Coverage differences are −17, +84, −36 and +48 poses. The SDK has zero severe rotations on all four cohorts. Only the 38- and 34-track cohorts meet all accuracy and reliability thresholds. Local RTX 5090 poses and archived T4 native poses supply this accuracy comparison. [Grasp additions and pose geometry](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-partial-material-grasps/recovery-audit.json) [Paired native comparison](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-partial-material-grasps/archived-native-accuracy.json)

Profiling two slow development streams identified CPU descriptor matching during camera-motion recovery. The CUDA implementation (14c83fd) uses the same mutual-neighbour and distance-ratio rules in bounded tiles. On 15 image pairs it produced identical matches and reduced median matching time from 31.3 ms to 1.33 ms on the local RTX 5090. Across two complete marker and sugar-box replays per implementation, run in alternating order, all pose rows were identical. Throughput across 688 calls per implementation increased from 17.95 to 20.33 frames/s. The marker’s two p95 update times fell from 118.4 and 112.5 ms to 83.8 and 86.9 ms. The sugar box went from 118.7 and 121.8 ms to 97.3 and 98.1 ms. This comparison measures two SDK implementations on the RTX 5090. [Paired raw trajectories, hardware and timing](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/cuda-background-matches/stream-results.json)

With the GPU hand detector verified on a Colab T4, the earlier grasp-submap candidate (a2ee3f3) gained +0.00669 recording-balanced AUC over native on 34 opened DexYCB tracks, with a two-subject 95% interval of [+0.00559, +0.00779]. The SDK returned 2,239/2,430 poses versus 2,301/2,430, with zero severe rotations for both. End-to-end throughput was 6.79 versus 3.00 frames/s, steady update p95 was 241.6 versus 314.8 ms, and sampled peak worker GPU memory was 354 versus 3,402 MiB. This candidate fell short of the accuracy and coverage thresholds. [Paired T4 trajectories, worker identities and scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-grasp-submap/)

A later SDK (d84e819) kept observations from independently verified grasps and checked newly proposed motion against measured color and depth in both directions. On the same six inspected streams it added 29 marker poses and three clamp poses over 11ae0ab. The marker view went from 35/75 to 64/75, raising failure-inclusive AUC from 0.42040 to 0.70783. The clamp view went from 49/69 to 52/69, raising AUC from 0.50074 to 0.51528. All previously returned poses were identical. The three added clamp poses had center errors of 52–61 mm and rotation errors of 44–52°. All six streams had zero severe rotations. These examples informed the design and the scores quantify that development step. [Archived trajectories, original-data scorer and per-frame errors](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-grasp-material/inspected-grasps/)

An independent rescore of the grasp-submap SDK on the 28 development conditions yielded 0.90113 equal-condition ADD AUC versus 0.86274 for the native reference, with 16,318 versus 16,176 labeled poses and zero versus one severe rotation. These conditions include both reference and generated masks on the same nine YCB sequences. [All paired scores and trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-grasp-submap/independent-audit.json)

On one inspected moving-camera recording, 79 foreground depth pixels were available in the scissors’ first view. The combined SDK initialized but returned zero of the following 159 labeled poses. A separate candidate (6a09bbd) constrained the possible target volume with two depth-backed silhouettes, then used a third view to check the predicted silhouette, target ranges and alternative rotations before initializing a measured map. It returned 131/159 poses and 0.73746 ADD AUC on the local GPU. The archived T4 native run returned 143/159 at 0.64087. Both had zero severe rotations. The recording informed development. [Trajectories and independent rescore](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-silhouette-link/inspected-scissors/)

Across all ten opened moving-camera development recordings, 6a09bbd returned 8,453 of 10,083 labeled poses. Its parent (0bfaf9e) returned 8,266. Frame-weighted ADD AUC rose from 0.68724 to 0.70650, with zero rotations wrong by more than 90° for either tracker. A comparison of all 210 target streams found changes on three. The scissors accounted for 131 additional poses. An extra-large clamp gained 53 poses in one recording and three in another. In that second recording the candidate also revised 166 previously returned clamp poses, raising the track AUC from 0.70670 to 0.87066. The other eight recordings had identical pose rows throughout. These are comparisons between SDK candidates on opened data. [Scores and raw trajectories for all ten recordings](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-silhouette-link/moving-camera/)

Independent rescoring of the same sparse-depth change on the 28 core development conditions reproduced the parent’s accuracy, coverage and severe-error counts on every condition. The equal-condition mean AUC was 0.90113 versus 0.86274 for the archived native reference. The SDK returned 16,318/16,380 poses with zero severe rotations, compared with 16,176 and one severe rotation for native. [Independent per-condition rescore](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-silhouette-link/independent-audit.json)

The 38-track gain for b77ebca came from one previously inspected marker with texture and no measured target depth. The same frozen implementation had an AUC difference of −0.02712 on the separate 36 tracks (paired 95% interval −0.05683 to +0.00259). On four subsequently inspected grasped tracks, a separate experimental SDK (2da2880) used measured optical flow and cross-view surface checks to recover 47 additional poses. Its count rose from 119 to 166 of 288, with zero rotations wrong by more than 90°. Native returned 267, including 65 such errors. The four-track experiment informed development. [Per-track independently rescored trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/visible-motion-hypotheses/inspected-grasps/scores.json)

All 104 previously opened DexYCB tracks were also replayed locally on the RTX 5090 with 2da2880 and the sparse-origin SDK control. The motion change recovered 6, 18 and 53 additional labeled poses on the 30-, 38- and 36-track cohorts respectively. Both arms had zero severe rotations across all three cohorts. A follow-up requiring two absolute depth-supported flow estimates and a consecutive-frame check (dea085f) reproduced exactly the same poses and abstentions as 2da2880 on all four inspected grasp tracks. [Original cohort](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-motion-original/summary.json) · [Second cohort](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-motion/summary.json) · [Third cohort](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-motion-grasps/summary.json)

On the T4, the 36-track grasp-motion SDK recovered 53 labeled poses. The paired 95% interval for its recording-weighted AUC difference against native was −0.03243 to +0.00259. Grasped targets account for 101 of its 112 fewer publications (458 versus 559 of 580), with zero severe rotations versus 65. Peak sampled process GPU memory over the full cohort was 318 versus 4,556 MiB. Both arms counted every decoded frame in throughput. [Grasped subgroup and resource measurements](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-motion/summary.json)

On the grasped subgroup, the 446 frames with both outputs contributed +0.01645 to the recording-weighted AUC difference. The 113 native-only frames contributed −0.08481 and 12 SDK-only frames contributed +0.00894. Native-only marker frames in the two cameras had median centroid errors of 25 and 23 mm, with median full rotation errors of 165° and 118°. In one camera the marker's long-axis direction was off by a median 68°, and in the other by 12°. All of these returns count in the primary metric. [Per-track pose and availability decomposition](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-motion/availability-and-geometry.json)

For the 36-track sparse-origin replay, the 2,400 frames where both methods produced poses contributed +0.01162 to the overall recording-weighted AUC difference. Seven SDK-only poses contributed +0.00116, and 172 native-only poses contributed −0.03990. Neither tracker returned a pose on 21 frames. On grasped objects the common-pose contribution was +0.00019 and the native-only contribution was −0.10426. The scorer reproduces the full paired difference from the raw trajectories and original annotations. [Per-track decomposition](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-sparse-origin/paired-coverage.json)

#### Pose tracking development on stored geometry

A Vicon intervention on the inspected Clock-hard development recording raised CPU ADD AUC from .84365 to .96557 when correcting the poses used to store previous observations. Supplying only the true current pose as the motion prediction yielded .84141. An observation-only CUDA implementation using a bounded volumetric surface model reached .88528 on Clock-hard against .89581 for the archived BundleTrack trajectory, with all 202 post-initial poses. It also improved Clock-full and regressed on Cookiejar relative to the production tracker. These experiments provide development evidence. The official DexYCB comparison remains sealed. [Per-condition evidence and controlled interventions](../../benchmarks/replacements/dense-rgbd-odometry/README.md#how-much-laval-drift-comes-from-stored-views)

The frozen textured-volume experiment led the archived native comparator in 24/28 development conditions, compared with 23/28 for the SDK control. Their equal-condition mean AUCs were .90139 and .89874. Each returned 16,310/16,380 scored poses and zero severe rotations. Separate first-visible moving-camera checks found substantial unavailability during depth-sparse initialization. [Per-condition scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/textured-volume/all-conditions.json) · [Prospective transfer results](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/summary.json)

On two further preregistered YCB-M development recordings, the ordinary SDK had zero scorable post-initial poses on both. Spatially sampled metric-depth initialization returned 589/810 poses with zero rotations above 90° on one and 660/984 with 101 such errors on the other. An earlier recording also exposed 103 severe errors among 365 returns. The strict measured-link verifier withheld all poses on these three recordings. On the pudding box, 172 of 178 later visible frames had fewer than 20 usable first-to-current correspondences and the other six lacked target depth coverage. These checks identify sparse-pixel correspondence and confident failures as release blockers. [Paired development scores and trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/summary.json) · [Frozen publication criteria](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/transfer-protocol.md)

A development recheck at b2e39a9 normalized object exposure and tracked backward from actual depth readings into the first RGB image. It retained the independent held-out image-cell reprojection check. Across the seven objects of the recording with 103 severe errors, it returned 614/1,294 poses with zero severe errors and frame-mean AUC 0.39599, up from 365 and 0.03679. For the pudding box alone, the earlier initializer returned 102/178 poses, 101 with rotation error above 90°. The new link returned 170/178 with zero such errors; the preceding strict verifier returned zero. These recordings informed the diagnosis. Independent comparison with the native backend is still required. [Per-target development scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/006_008_011_021_035_037_052/exposure-link-score.json)

Across all eight opened moving-camera development recordings, b2e39a9 returned 5,324/8,321 scorable poses and zero rotations above 90°. The earlier spatially sampled initializer returned 4,737 with 204 severe errors. The ordinary SDK returned 655 with zero severe errors. Their frame-weighted failure-inclusive ADD AUCs were 0.54096, 0.30952 and 0.07073 respectively. On the separate 28 previously used conditions, an independent calculation from the archived candidate and native trajectories, original references and object geometry reproduced both arms' AUC and failure counts. The candidate led the archived native comparator on 24/28, with equal-condition mean 0.90139 versus 0.86274. Several conditions share physical recordings. [Independent 28-condition rescore](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/exposure-link/independent-rescore.json) · [Moving-camera evidence](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/summary.json)

On the final two prospectively registered development recordings, frozen 62e2685 returned 551/927 and 576/835 scorable poses, with zero severe rotations in each case. Its failure-inclusive ADD AUC was 0.46260 and 0.48267. The ordinary SDK returned 92 and zero poses, respectively. Verification without the explicitly labeled metric depth prior returned 551 and zero. On the earlier 1,098-frame case both variants still abstained at the first visible frame; later estimates had no first-visible gauge for scoring. The paired native comparison uses a separate T4 replay. [Paired scores and method definitions](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/summary.json)

The dedicated Colab T4 completed all 42 registered target pairs in the two earlier prospective recordings, including 12 visible tracks. In 004_007_024_037_040_052, pinned native BundleTrack returned 898/995 scorable poses and reached 0.72388 frame-weighted ADD AUC. The sparse calibration candidate (3157f78) returned 677/995 and reached 0.45154. Each had zero published rotations above 90°. On 005_008_019_025_036_051 both arms first returned poses after the required reference frame and therefore scored zero on all 1,098 labeled frames. Across those recordings the pooled within-recording post-initial median tracker update was 42.7 and 46.7 ms for the SDK and 279.5 and 296.2 ms for native. Sampled peak GPU memory was 572–578 MiB for the SDK and 6,288–6,360 MiB for native. This older harness measured individual tracker calls; model-loading overhead affected initialization, and the metrics exclude tracker construction and input decoding. The earlier candidate loses accuracy and coverage on the first recording. [Both groups, device and timing receipts](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/matched-t4/sparse-calibration/summary.json)

The four preregistered DexYCB development actions contain 30 object-camera tracks, including eight views of the grasped object. A diagnostic that always returns its first pose scores 0.86885 track-mean ADD AUC overall, 0.50819 on the grasped tracks and 1.00000 on the remaining 22. Across the eight grasped tracks, the median of each track's maximum relative rotation is 76.15° and the median maximum displacement of the model centroid is 0.367 m. The annotated poses of the other objects remain stationary in these clips. Report grasped and all-object performance together when interpreting the paired experiment. [Frozen observation roster and per-track motion](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/stationary-diagnostic.json)

On the first complete recording in the next matched T4 experiment (003_009_036_040_052_061), both frozen verification candidates returned 551/927 scorable poses and 0.46260 frame-weighted ADD AUC. Native BundleTrack returned 415/927 and 0.38748. All three had zero severe rotations. The metric-prior candidate processed 10.29 frames/s from decoding to pose delivery, compared with 2.77 frames/s for native, and returned 5.90 versus 1.20 scorable post-initial poses per elapsed second. The median cold start to first output was 6.99 versus 7.48 s. On the second recording (005_007_010_019_051), 62e2685 returned 576/835 poses and reached 0.48267 AUC. Both native and b2e39a9 first returned poses after the required reference frame and scored zero on the recording. Throughput on the second recording was 8.86 frames/s for 62e2685 and 2.83 for full-audit native. The two frozen recordings contain 1,762 scored frames and eleven visible tracks. Neither method produced a scorable rotation above 90°. The nine reserved recordings remain independent of these results. [Same-device accuracy, time and memory for both recordings](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/matched-t4/metric-prior/summary.json)

On the 30 local development DexYCB tracks, the frozen metric-prior SDK scored 0.77205 track-mean AUC overall and 0.79308 on the eight grasped tracks. The all-object score is below the stationary diagnostic, while the grasped score exceeds it. A separate direct stationary-evidence experiment achieved 0.77285 and 0.79345 respectively, with the same 1,705/2,134 scorable poses and zero severe rotations in both runs. This small change does not resolve the coverage deficit. Two zero-score targets had no object-mask pixels in any image. Two others had 184 and 718 mask pixels in the first image, with four and five usable image corners respectively. Their visibility and missing poses remain in the primary denominator. [All local SDK scores, digests and trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-witness/summary.json)

The subsequent moving-camera experiment used a background motion proposal only when independent foreground appearance and measured range supported that pose. On the ten opened recordings, periodically checking this proposal recovered 6,778/10,083 scorable poses but introduced four severe rotations on one foam-brick track. At frame 124 the estimate jumped 93.09° in one frame while the reference changed 2.12°. A temporal verifier checked surprising rotations against the previous measured target, recovered that update from 22 held-out correspondences and discarded contradictory map updates. Across the ten recordings the guarded tracker returned 6,745/10,083 poses and zero severe rotations, compared with 6,451 and zero for 62e2685. The frame-weighted AUCs were 0.56839 and 0.52892. This is a development recheck. [All moving-camera scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/summary.json)

A further development experiment filled gaps in the image-corner detector by selecting spatially separated gradient responses inside the original measured target mask. It increased the local CUDA track-mean ADD AUC from 0.77205 to 0.84234 and coverage from 1,705 to 1,869 of 2,134 labeled frames. The eight grasped-object results were identical at 0.79308 AUC and 494/568 poses. All gains came from ungrasped objects, including two visible targets with no previously scorable poses. There were zero published rotations above 90° in both arms. [Local trajectories and per-object results](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-support/summary.json)

Independent rescoring of all 28 development conditions for the temporal verifier gave 0.90139 equal-condition ADD AUC and 16,310/16,380 published poses, with zero severe rotations. Archived native BundleTrack scored 0.86274 and published 16,176 poses with one severe rotation. The verifier led on 24 conditions. These conditions include previously inspected recordings. [Independent per-condition scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/observed-motion-check/independent-audit.json)

Combining temporal verification with small-target initialization retained 1,869/2,134 poses in the four-action local DexYCB development check and scored 0.84221 track-mean AUC. The grasped-object subgroup remained at 494/568 poses and 0.79308 AUC. An additional four actions with different cameras were registered before collecting outcomes to test transfer against native BundleTrack. [Combined implementation and raw local trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-verified/)

Across all ten opened moving-camera groups, the combined candidate scored 0.53905 frame-weighted ADD AUC and returned 6,357/10,083 poses. Its temporal-verification parent scored 0.56839 and returned 6,745/10,083. Both had zero severe rotations. On two recordings, the combined tracker initialized the tomato can and mug on frame zero and returned no later poses. The parent recovered a measured link on frame one and frame three respectively. Those first-frame masks contained only 60 measured depths among 2,894 target pixels and 243 among 3,204. This regression prevents promoting the combined candidate based on its DexYCB development gains. [All 10 recordings, including per-object trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/summary.json)

On the complete matched-T4 DexYCB development cohort (four actions, two cameras, 30 registered object tracks), the metric-prior SDK scored 0.77205 track-mean ADD AUC and pinned full-audit BundleTrack scored 0.84925. They published 1,705 and 1,965 poses among 2,134 labeled frames. The SDK lost on all four recording-weighted all-object comparisons, with a mean paired difference of −0.07101. On the eight grasped tracks it scored 0.79308 versus 0.81720. The SDK had zero severe rotations and BundleTrack had 15, all on grasped objects. Equal hardware and decoded inputs yielded 14.71 versus 3.01 end-to-end frames/s, 35.45 versus 211.38 ms median post-initial update time, and 186 versus 4,746 MiB peak sampled process GPU memory. These timings include the native full-audit output mode. The two subjects and four actions constitute development evidence. [All per-recording effects, counts and runtime distributions](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-metric-prior/summary.json)

The independent 28-condition audit for the combined candidate found 24 wins over archived native BundleTrack with equal-condition AUC 0.90101 versus 0.86274. It published 16,310/16,380 poses with zero severe rotations. The earlier temporal verifier scored 0.90139 on the same conditions. This suite did not expose the 388-pose loss found by the separate ten-recording moving-camera experiment. [Per-condition recomputation](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/verified-support/independent-audit.json)

The sparse-gradient follow-up kept the measured first image in its original camera gauge and required a separate metric link to a later image before publishing subsequent poses. It recovered all 388 lost poses across the ten moving-camera development groups, returning 6,745/10,083, with zero severe rotations and 0.56951 frame-weighted AUC. A separate grasped-object recovery that immediately reseeded the primary map added only one pose on the 30 DexYCB development tracks (1,870/2,134). [Moving-camera evidence](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/summary.json) [Grasped-object recheck](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-surface/summary.json)

A same-T4 replay of the earlier metric-prior SDK on the two previously inspected recordings reused the exact native trajectories. On 004_007_024_037_040_052 the SDK scored 0.49185 with 631/995 published poses versus 0.72388 with 898/995 for native. On 005_008_019_025_036_051 both scored zero across 1,098 labeled frames because neither anchored a trajectory at the first visible image. Neither recording contained a severe published rotation. These losses accompany the SDK wins on the next two groups. [Paired raw trajectories and scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/matched-t4/metric-prior-on-earlier-groups/)

On the local CUDA four-action DexYCB recheck, the tracker that kept verified gap estimates separate from the primary map recovered 39 more poses, all on a grasped target. It scored 0.85537 track-mean ADD AUC across all 30 tracks and 0.84245 on the eight grasped tracks, versus 0.84221 and 0.79308 for its local control. Coverage rose from 1,869 to 1,908 of 2,134; both runs had zero rotations wrong by more than 90°. The additional poses came from one camera view of one action. [Exact implementation, raw trajectories and per-track scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-gap/)

The native online-pose output mode processed the two matched-T4 moving-camera groups at 3.06 and 3.10 frames/s, versus 2.77 and 2.83 in full-audit mode and 10.29 and 8.86 for the matched SDK. Online native used 6,148 and 6,174 MiB peak sampled process GPU memory. Native scored 0.38749 and zero in online mode, with the same 415/927 and 0/835 coverage as full audit. Individual trajectories differed between the native runs, including a maximum 15.27° relative rotation difference on the three tracks initialized at the first visible frame. A single replay per mode cannot separate native run variability from the effect of output mode. [Matched mode sensitivity](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/matched-t4/native-online-output/summary.json) [Trajectory comparison](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/matched-t4/native-online-output/output-mode-differences.json)

Across the ten opened moving-camera recordings, gap recovery returned 6,758/10,083 poses at 0.57046 frame-weighted ADD AUC. A subsequent candidate calibrated the original and horizontally reflected depth predictions using distinct patches of measured background range. On 005_008_019_025_036_051, three of four eligible patches agreed on scale. Each of the six targets acquired a separately verified first-camera link from measured target depth in frame one. This yielded 1,034/1,098 scorable poses and 0.69955 AUC on a recording where the previous SDK and native BundleTrack both scored zero. Across all ten recordings the calibrated candidate returned 7,792/10,083 poses at 0.64664 AUC, with zero severe rotations. Its 30 local DexYCB development results were identical to its parent's aggregate 0.85537 AUC, 1,908 published poses and zero severe rotations. These are development results; the matched cloud replay of the calibrated candidate is scheduled separately. [All moving-camera scores and raw trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/) [DexYCB comparison](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-scale/summary.json)

An independent scorer read the original moving-camera annotations and model vertices and reproduced the ten-recording results for the calibrated candidate. On the recovered recording, publishing a fixed pose in every frame scores 0.04357 AUC against the candidate’s 0.69955. In the separate 28-condition development suite the calibrated candidate led native BundleTrack in 24 conditions, with equal-condition AUC 0.90101 versus 0.86274, coverage 16,310 versus 16,176 of 16,380, and zero versus one published rotation error above 90°. [Independent moving-camera scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/independent-scale/independent-moving-camera.json) [All 28 paired conditions](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/independent-scale/independent-audit.json)

On the four additional DexYCB development actions registered before collecting outcomes, the temporal-verification and small-target candidate (9cba6d5) scored 0.79955 track-mean ADD AUC against 0.80179 for full-audit BundleTrack. The recording-weighted difference was −0.00337. The SDK returned 2,241 of 2,694 labeled poses and native returned 2,251. Both had zero severe rotations. On the grasped objects the SDK returned all 568 poses at 0.88175 AUC against 554 poses at 0.86662. Across all 38 tracks on the same Colab T4 and VM boot, SDK and native throughput was 13.23 and 3.17 decoded frames/s, with 556 and 4,400 MiB peak sampled GPU memory respectively. The all-object accuracy and coverage criteria remain unmet on this cohort. [All trajectories, recording-level results and systems measurements](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-verified-support/)

Independently splitting the 38-track recording-weighted difference by paired frame availability gave −0.00141 AUC on poses published by both trackers, +0.00396 on SDK-only poses and −0.00592 on native-only poses. Both trackers published 2,227 of the same labeled poses, only the SDK published 14, only native published 24, and neither returned a scorable pose on 429. On the most affected ungrasped track, 17 native-only poses explained the deficit. On the most affected grasped track, the common poses accounted for −0.10368 AUC despite two additional SDK poses. Improvement therefore requires both reacquisition and more accurate poses during continuous tracking. [Per-track contributions](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-verified-support/coverage-and-common-pose-effects.json)

The preregistered gap-recovery candidate (5224e1c) returned five more poses on the same 38 development streams. Its track-mean ADD AUC was 0.80138 versus native 0.80179. The recording-weighted difference was −0.00164, with 2,246 versus 2,251 poses among 2,694 labeled frames. Both methods had zero severe rotations. Grasped-object results were unchanged at 0.88175 versus 0.86662. Throughput was 13.26 versus 3.17 decoded frames/s. The all-object accuracy and coverage criteria remain unmet. [Paired Colab trajectories and scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-verified-gap/)

Retaining the original image bearings after an initially valid sparse metric map lost its target recovered 465 additional labeled poses across ten opened moving-camera recordings. Gains occurred in three recordings. The other seven had identical pose rows. This increased frame-weighted AUC from 0.64664 to 0.68660 and coverage from 7,792 to 8,257 of 10,083, with zero severe rotations. On the original 30 local DexYCB development tracks the sparse-origin candidate retained the integrated SDK’s 0.85537 track-mean AUC and 1,908/2,134 coverage. [Per-recording scores and raw outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/sparse-anchor-bridge/moving-camera/) [DexYCB development replay](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-sparse-bridge/)

The matched Colab T4 replay of the calibrated SDK and archived native trajectories on four development recordings is complete. On 003_009_036_040_052_061 the SDK scored 0.62327 AUC with 615/927 poses versus native 0.38748 with 415. On 005_007_010_019_051 it scored 0.48067 with 569/835 versus native zero. On 004_007_024_037_040_052 it trailed with 0.50364 and 635/995 versus native 0.72388 and 898. On 005_008_019_025_036_051 it reached 0.69955 with 1,034/1,098 versus native zero. All eight arms recorded zero severe rotations. [Per-recording trajectories, metrics and timing](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/matched-t4/range-patch-calibration/)

A further experiment addresses smooth, confidently wrong rotations. On the inspected mug track from action 20200813_154029, the earlier SDK placed a connected part of the mug in front of measured background ranges even when image colors appeared to agree. The experimental SDK compared competing motions on the GPU using independent range samples and carried a correction forward only after confirming it on two successive observations. Track AUC rose from 0.68868 to 0.80963. Archived native scored 0.77806 on this track. The candidate still reached 88.5° error on frame 36 before correcting. The full development cohorts and the previously registered additional actions determine whether this correction generalizes. [Frame errors and trajectory](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/free-space-pose/development-mug.json)

On the original 30 DexYCB development tracks, the integrated SDK scored 0.85537 track-mean ADD AUC versus 0.84925 for pinned full-audit BundleTrack on the same Colab T4 and VM boot. The recording-weighted advantage across four actions was 0.00327, below the 0.01 criterion. The SDK returned 1,908/2,134 poses versus 1,965 and had zero rotations wrong by more than 90° versus 15. It processed 11.80 versus 3.01 decoded frames/s, with 186 versus 4,746 MiB peak sampled process GPU memory. On the eight grasped tracks its recording-weighted advantage was 0.02525, with 533 versus 552 of 568 poses. Only two subjects contributed to the estimate. [Matched trajectories, runtime distributions and recording-level comparisons](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-integrated-sdk/)

The free-space correction improved one mug on the 38-track cohort, reducing to a 0.00318 gain in track-mean AUC across that cohort. It reduced track-mean AUC by 0.00099 on the original 30 tracks. On the 295 labeled Cookiejar frames, AUC fell from 0.88418 to 0.66035 and 54 published rotations exceeded 90°, against zero for its parent and for native. We rejected this change. Across the ten opened moving-camera recordings it matched its parent’s 8,257/10,083 published poses and 0.68660 frame-weighted AUC. [Independent per-condition scoring](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/free-space-pose/independent-audit.json) [Ten recording results](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/free-space-pose/moving-camera/summary.json)

On an inspected foam-brick track, part of the target mask covered a distinctly more distant surface continuous with the background. Removing only those externally corroborated depth returns increased coverage from 39 to 71 of 71 labeled frames but introduced 21 severe rotations. Estimating object axes from measured rectangular surfaces and withholding unresolved orientations yielded 63/71 poses at 0.79543 AUC with zero severe rotations. Native returned 69/71 at 0.74084 AUC with 15 severe rotations. This single object guided development. [Four ablations and raw trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-object-axes/inspected-foam-brick/)

On the third preregistered DexYCB development cohort, the sparse-origin SDK trailed pinned native BundleTrack by 0.02712 recording-weighted ADD AUC. The subject-cluster bootstrap interval was [−0.05683, +0.00259]. The 36 tracks covered four actions and two cameras. Among 2,600 labeled frames, the SDK returned 2,407 poses with zero severe rotations. Native returned 2,572 with 87 severe rotations. Among the 580 grasped-object frames, the SDK returned 411 versus 559 for native, with a recording-weighted AUC difference of −0.10171. On the same Colab T4 and VM boot, throughput was 11.72 versus 2.94 decoded frames/s and peak sampled process GPU memory was 188 versus 4,556 MiB. The largest losses were on two views of a marker being picked up and rotated. Native continued publishing through much of that motion, with 31 and 34 severe rotations respectively. The SDK stopped returning poses before the object finished rotating. [All scores, timing and paired trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-sparse-origin/)

The second preregistered candidate on these 36 tracks, the free-space correction, trailed native by 0.02678 recording-weighted AUC. It returned the same 2,407 poses, again with zero severe rotations. Elsewhere, the experimental measured-axis tracker increased coverage to 1,932/2,134 on the original 30 tracks, then lost ten poses and incurred four severe rotations on the 38-track cohort. Its 28-condition audit recorded 34 severe rotations, eight on full Clock and 26 on the tomato can with generated masks. Neither change qualifies for promotion. The separate candidate that can use these shape estimates only after the primary tracker abstains was frozen before opening the third cohort's results. [Second same-T4 comparison](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-free-space/) [Measured-axis audit](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-object-axes/independent-audit.json)

At frame 36 of the grasped-marker action, the annotated rotation from the preceding frame was about 95°. Its axis was about 13° from the longest principal axis of the object mesh. The long axis itself tilted about 19°, and the mesh centroid moved about 11 mm. On camera 932122061900, projecting the preceding target through the annotated transform found two forward depth correspondences within 8 mm among 447 source rays. The reverse projection found ten among 670. The other camera yielded 20 forward and 32 reverse correspondences. This diagnoses weak direct depth support for that single-frame rotation. The registered scoring includes the entire rotation in both trackers’ errors. [Motion increments and directional sensor counts](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-sparse-origin/marker-motion/)

Restricting shape and appearance recovery to missing primary poses raised the original local 30-track mean from 0.85537 to 0.86630 and recovered 28 labeled poses. Every existing pose was identical to the primary SDK. The separate 38-track replay was unchanged. On the third matched-T4 cohort this candidate also returned the same 2,407 poses with zero severe rotations and the same −0.02712 recording-weighted difference against native. Its throughput decreased from 11.72 to 10.22 frames/s, with peak sampled GPU memory increasing from 188 to 202 MiB. [Matched T4 evidence for the gap-only SDK](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-occlusion/) [Original local replay](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-occlusion-original/) [Second local replay](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-occlusion/)

Seven of eight tracks on which both methods returned zero scorable poses across the original 30 and the next 38 contained no target pixels in any frame. One track on camera 839512060362 contained a visible marker with no target depth in any frame. A local prototype calibrated two image-derived depth estimates on measured background cells near the target. When target-pixel correspondences agreed with the independently measured camera motion across plausible depths, it returned a camera-relative pose with explicit evidence of the unmeasured target range. On the inspected marker, independent scoring gave 71/71 post-initial poses, 0.99907 ADD AUC and zero severe rotations. Using the target correspondences and alternative depth surfaces without the external camera estimate yielded 28/71 at 0.38181. [Both trajectories and independently recomputed scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-bearing-inspected/)

On the 38-track Colab T4 comparison, the calibrated bearing candidate gained 0.02334 recording-weighted AUC over native, with a subject-cluster 95% interval of [0.00293, 0.04374]. It returned 2,317/2,694 labeled poses versus 2,251, with zero severe rotations for both. On grasped objects it returned 568/568 versus 554 at a recording-weighted advantage of 0.01513. Across all tracks, throughput was 12.53 versus 3.17 frames/s and sampled peak GPU memory was 496 versus 4,400 MiB. The 71-pose gain over the preceding SDK came from the inspected marker with no measured foreground ranges. The cohort guided this design and contains only two subjects. [Colab worker identities, complete trajectories and scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-bearing/)

A range-supported optical-flow diagnostic exposed a false recovery during a grasp of the marker. Following consecutive measurements recovered all 75 labeled poses in one view but introduced 34 rotations wrong by more than 90°. Two paths with different edges still produced eight severe errors because both passed through the same misleading image. Requiring different intermediate images eliminated the eight errors in that diagnostic. The corresponding SDK implementation, which also restricts which observations may anchor a path, recovered only one additional pose among the four inspected marker and clamp streams. [Archived diagnostic and SDK trajectories](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/contact-range-motion/inspected-grasps/)

A second SDK (c7b7c72) estimated hand landmarks from RGB on the GPU, required observed hand and object motion to establish attachment, and used measured object depth for translation. Across the four inspected grasp streams it returned 192/288 poses, up from 166, with zero severe rotations in both cases. Native returned 267, including 65 severe rotations. The earlier SDK's clamp centroid was already 290 mm off at its last available pose in one camera. The hand experiment verifies the anchor against the initial measured object geometry before using it for recovery. [Independent scores and raw SDK outputs](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/measured-grasp-support/inspected-grasps/sdk-scores.json)

The exact CUDA matcher at `14c83fd` also reproduced its parent’s entire pose stream across all four opened DexYCB cohorts on the RTX 5090. Direct comparison of archived trajectories covered 138 targets and 9,996 entries, including first frames and abstentions. There were zero added, removed or changed poses. Both SDKs used identical decoded observations on each paired stream. This extends the numerical check beyond the two selected timing streams. The full-roster comparison with native still has coverage deficits in two cohorts. [Per-cohort counts and trajectory archive hashes](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/cuda-sift-pose-parity.json)

### Prospective DexYCB transfer on four more grasp recordings

The preregistered SDK `34bd46a` and pinned native BundleTrack ran on the same Tesla T4 on all 32 targets from eight camera clips across four new development actions (two cameras per action). Both received the same public observations and supplied masks. The recording-balanced failure-inclusive AUC difference was +0.00208. Its subject-cluster bootstrap interval was [+0.00104, +0.00313] with only two independent subjects. Two of four action differences were negative. The grasped-only difference was −0.00471 [−0.01036, +0.00094]. The all-object gain fell below the preregistered +0.01 threshold. [Scores, individual action effects and GPU identities](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-grasp-silhouette-transfer/summary.json)

| Measurement | EvidenceScene | BundleTrack |
|---|---:|---:|
| Published / 2,300 labeled postinitial poses | 2,237 | 2,287 |
| Published rotations wrong by more than 90° | 0 | 28 |
| Published centroids wrong by more than 100 mm | 0 | 0 |
| End-to-end stream FPS | 6.50 | 2.90 |
| Steady update p50 / p95, ms | 74 / 272 | 207 / 302 |
| Grasped-only steady update p95, ms | 874 | 331 |
| Highest sampled worker GPU allocation, MiB | 324 | 3,402 |

In one scissors view the SDK published 18 of 71 poses and native published 67. In the other view of the same action the counts were 71 and 67. On the 49 native-only frames in the first camera the target had a median of 1,993 mask pixels and 985 interior pixels with measured depth. Native’s median centroid and rotation errors on those frames were 30 mm and 81°. Substantial target surface was still visible in much of the gap. This view warrants a test of reacquisition under motion and a change of viewpoint. [Per-frame observations and aligned errors](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-grasp-silhouette-transfer/grasp-scissors-visibility.json) · [All-target paired geometry](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-grasp-silhouette-transfer/paired-geometry.json)

An initialization diagnostic on those 32 targets tested local depth-plane completion. In the difficult scissors view, the median absolute difference between the sensor depth and the frontmost sampled reference-model depth within one pixel was 93 mm over 386 checked rays in frame zero. Only 104 were within 10 mm. The other camera’s median was 15 mm over 1,786 rays. Extending the strongest surrounding plane into the mask still gave a 66 mm median difference in the difficult view. The diagnostic supports treating the initial ranges as unreliable and retaining a bearing-only observation when depth cannot be verified. The tracker did not receive reference models or fitted poses. [All 32 initialization checks and reproduction script](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-grasp-silhouette-transfer/initial-support-plane.json)

Repeating depth measurements during a stable initial view also failed to resolve this error. On the difficult scissors stream, eight consecutive frames passed the mask-overlap and appearance checks. Among the same 364 rays with a repeated depth mode and a reference-model match, the first reading’s median absolute discrepancy was 99 mm and the repeated estimate’s was 106 mm. Repeated depth alone would have confirmed incorrect ranges. [All-target repeated-range check](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-grasp-silhouette-transfer/repeated-initial-ranges.json)

Restricting the initial depth to rays with a clear foreground depth step selected four reference-matched rays on the difficult view. Three were within 10 mm. Accumulating eight distinct rays across the compatible prefix gave a 57 mm median discrepancy. Their image spread along the minor principal axis was only 1.1 pixels. These rays provide little constraint on rotation about the long axis of the initial silhouette. [Foreground depth-step measurements for both views and all other registered targets](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-grasp-silhouette-transfer/foreground-depth-steps.json)

The next preregistered SDK `9316da3` produced the same pose results across this fifth cohort. Its measured grasp-material change did not recover the missing scissors poses. All 32 native trajectories were byte-identical to the first comparison on the same T4 and VM boot. The SDK again delivered 6.50 FPS, with 256 ms steady p95 overall and 862 ms for grasped objects. [Second candidate’s complete paired scores](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-material-silhouette-transfer/summary.json) · [Comparison of both SDKs’ raw poses](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-material-silhouette-transfer/paired-sdk-change-audit.json)

The dominant surrounding surface at initialization supplied a candidate normal for the edge-on scissors. In the difficult camera, comparison with the later measured foreground normal after ground-truth rotation gave an unsigned difference of 0.5–3.2° at sampled frames 52–68, but 70.9° at frame 32. Even choosing the best of four rotation signs using the reference, the plane and silhouette axes alone gave 55.4° error at frame 64. A normal can check part of a rotation. Its agreement alone would still permit a wrong pose. This is an observability diagnostic with offline access to references. [All registered targets and unsigned orientation hypotheses](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-grasp-silhouette-transfer/support-orientation.json)

A sensor-only attempt to choose the rotation compared rectified silhouette occupancy and color at 72 in-plane angles in both normal directions. Orientation was measurable for 261 sampled target frames under the diagnostic’s plane and projection checks. Against independently held scoring poses, 60 proposals were wrong by more than 90°. In the difficult scissors camera all seven proposed late orientations were wrong by more than 90°. The SDK continues to abstain on this evidence. [Orientation errors and selection margins on the complete development cohort](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/matched-t4-grasp-silhouette-transfer/planar-material-orientations.json)

The RTX 5090 replay of the exact CUDA descriptor matcher (`14c83fd`) also finished on all ten opened YCB-M recordings. Both SDKs returned identical pose arrays across 210 registered object slots, 61 of them visible. Direct comparison of the archived streams checked 35,511 entries, including 26,827 missing poses or never-visible slots’ empty frame entries. This establishes numerical parity across these moving-camera development streams. The paired native timing claim still requires the registered hardware comparison. [Raw streams, per-scene scores and summary](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/moving-camera/cuda-sift-all-open/)

On the RTX 5090 the latest CUDA candidate (`14c83fd`) and the earlier `34bd46a` produced identical poses on all 32 targets of the fifth DexYCB cohort. Neither recovered the edge-on scissors gap. Comparing the latest local trajectories with archived T4 native trajectories on the same decoded inputs gave +0.00171 AUC, with 2,237 versus 2,287 published poses. This comparison measures accuracy only. Comparing the same parent SDK across the two environments found numerical differences in 2,045 of 2,332 pose entries and identical publication decisions. The largest track-AUC difference was −0.01477 on the other scissors view. The two runs also used different replay instrumentation. The paired T4 result remains the source for the same-device comparison. [Trajectory archives, independent scores and per-track environment comparison](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-cuda-sift-fifth/)

A grasp-recovery ablation on five opened DexYCB cohorts rejected rigid hand motion as a sufficient pose signal. After correction with a continuously oriented measured surface normal, 25 of 92 provisional poses had centroid errors above 100 mm and 17 had rotation errors above 90°. Checking the current observation against the original foreground removed these large errors in this study. The remaining 22 poses all came from the inspected scissors view. The integrated candidate at `00e6fd9` also checks competing rotations. The comparison with point re-detection, all proposed poses, independent scores and reproduction commands are archived. [Grasp-recovery study](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/verified-planar-grasp/README.md)

The integrated SDK candidate `00e6fd9` recovered seven additional annotated poses in the 32-target RTX 5090 replay. All seven were in the inspected edge-on scissors view. Independent scoring measured a median centroid error of 58.1 mm, median rotation error of 15.7°, and zero errors above 100 mm or 90° among the added poses. The other published poses were identical to the parent SDK. The recording-balanced accuracy difference against archived native trajectories was +0.00272 [+0.00104, +0.00441], and coverage was 2,244 versus 2,287 of 2,300. This leaves a 43-pose deficit and misses the +0.01 development target. This is a cross-device accuracy comparison. [Both SDK trajectories and independent audit](../../benchmarks/replacements/dense-rgbd-odometry/receipts/anchor-drift-development/dex-development/local-dex-planar-grasp-fifth/)
