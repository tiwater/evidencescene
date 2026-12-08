# EvidenceScene Preprint (Main Text + Appendices)

> **EvidenceScene: An Evidence-Aware Spatial State Runtime for Robot Manipulation**

EvidenceScene reconstructs a workspace through time. An operator inspects measured geometry and selects a point in 3D. A planning agent can query the same point at the same revision, follow the object across observations and check what changed after an edit. The main text evaluates agreement between these interfaces, the cost of sharing reconstruction and the effect on planning. The appendices document the tracking algorithms, implementation and component benchmarks.

## Version 0.13.0

Version `0.13.0` resets pre-1.0 versioning (`4.13.0 -> 0.13.0`), restores general-purpose robot-agent positioning (*EvidenceScene: The Spatial Engine for Robot Agents*), and delivers a strictly orthogonal clean-cut Python SDK with first-class MVCC geometric robot state:
- **First-class MVCC geometric robot (`RobotSpec` / `RobotState`, zero URDF/IK):** Static hardware morphology (`upsert_robot` / `open_scene(..., robot=...)`, persisted across `reset()`) and cursor-pinned dynamic kinematics (`update_robot` and atomic frame-synced `robot_state` on `ingest_frames`/`track_step` with bidirectional `held_entity_id ↔ entity_lifecycles` sync) eliminate repeated per-query robot arguments and unlock 1-arg `check_clearance(waypoints)`, `WholeArmTrajectoryQuery`, and 1-arg held-item `propose_drop_slots("tray")`.
- **Closed `6 + 10 + 12 + 6 + 3` orthogonal surface (zero `**options`):** Pure-stdlib Layer-0 algebraic specs across `protocol/robot.py`, `requests.py`, `queries.py`, and 17 frozen Receipt dataclasses (`receipts.py`) replace string-switched megamethods with typed unions (`update_entity`, `upsert_fixture`, `update_region_memory`, `check_clearance`, `verify`, `measure_precision`), move `keep_upright`/`max_tilt_rad` onto per-query `propose_contacts`, strip NLP task verbs, and purge internal tuning knobs from public Layer-0 specs.
- **Pure-physics hardening:** Surface receptacle `floor_z_m` anchoring to top supporting surface, ray-confirmed robot-link capsule self-clearing in `check_clearance`, and consistent `far_plane_free_at` handling across underside gaps, OBB ray visibility, 4D tracking, precision mating, and drop slots. [Current PDF](evidencescene.pdf) · [Python Quickstart](../../docs/python-quickstart.md) · [Developer Guide](../../docs/v4-developer-guide.md)

## Version 4.12.0 (historical pre-reset tag)

V4.11–v4.12.0 hardened pure-physics perception & manipulation across the spatial engine:
- **Pure-physics perception & manipulation hardening:** Mask-hint vs. unhinted 3D cluster deduplication (retiring prior anonymous `obj_N`/`res_XXXX` shadow ghosts cleanly while preserving concave-container containment), calibrated `query_pixels` (3D world XYZ + camera-oriented PCA surface normals + honest validity tags), exact 2D Minkowski oriented rigid-body footprint wall & obstacle SDF with optimal placement yaw (`item_yaw_rad` / `recommended_yaw_rad` / `footprint_wall_clearance_m`), bounded `mark_entity_held` OBB offsets + `R_eff` preservation on 3D position-only swept-clearance waypoints (`es-2r7`), hinge-aligned Z-band slab aggregation + edge-on continuity for 75–100° doors (`es-017`), pure-geometry `anti_split_3d` annotation + honest `SAM3ConceptSegmenter.segment_concepts`, and `preferred_reach_range_m` reach-comfort scoring.
- **Hot-path performance & architectural purity:** 49× faster Minkowski `propose_drop_slots` (`555.9 -> 11.4 ms` p50 via rotated-frame X-sorted float32 SDF & `scipy.ndimage` Tier-3 stacking), 2× faster contact synthesis (`23.7 -> 12.1 ms` p50 via single-pass ROI backprojection & cached geometry reuse), deterministic crowded-pile unmerging, lazy surfel serialization, extracted leaf `volumetric/clearance_primitives.py`, and static anti-cheat benchmark/simulator token guards in `tools/check_arch.py`.
- **Verification:** **408 consolidated domain tests passed** (3 skipped without GPU) in core zero-ML `.venv` (zero version-stamped `test_v*` files; 7 legacy harness tests relocated under `benchmarks/replacements/dense-rgbd-odometry/tests/`), full pure-Python parity (`EVIDENCESCENE_DISABLE_NATIVE=1`), live RTX 4090 D perception tests in `.venv-perception`, and strict inter+intra-package DAG checks. [Current PDF](evidencescene.pdf) · [Python Quickstart](../../docs/python-quickstart.md) · [Developer Guide](../../docs/v4-developer-guide.md)

## Version 4.10.1

V4.6–v4.10.1 harden manipulation grounding under sparse stereo, occlusion, and long-horizon eviction while introducing optional decoupled front-end perception adapters (`evidencescene/perception/`, zero core ML dependencies):
- **Core spatial engine hardening (v4.6–v4.10.1):** Sparse-stereo calibrated mask ray-plane projection in `register_receptacle` (`union_with_bounds=False` circular footprint preservation + recessed container cavity height), standing-object 2D-mask parallax cone validation with actionable `ReobservationHint`, Path 1 `<= 6 mm` 8-connected self-silhouette collar (eliminating 1–2 px mask-vs-depth rim self-collisions while excluding taller walls and `exclude_obbs`), canonicalized affordance intents, narrowed `jaw_width` rejection accounting, reach-limited Stage A/B guard, terminal goal-radius swept-clearance exclusion (`collision_phase` + `distance_to_goal_m`), lightweight 5 mm archived region baselines before RGB-D byte eviction (with fail-closed `before_cursor_evicted`), bounded auto-entity LRU eviction, and viewpoint-invariant 3D revolute articulation.
- **Optional perception adapters (`evidencescene/perception/`):** Commercial ONNX **C-Fast-FoundationStereo** (`FastFoundationStereoEstimator`) with exact ImageNet normalization and fail-closed batched `B=2` L-R consistency `valid_mask` gating (`0.96 mm` vs `21.17 mm` StereoSGBM MAE; `98.4%` occlusion rejection), plus **SAM 3** (`SAM3ConceptSegmenter` + O(1)-VRAM `SAM3VideoMaskTracker`, matching/beating oracle GT masks on YCBInEOAT `bleach0`/`cracker`/`mustard` with flat `2.74 GiB` VRAM).
- **Verification:** **449 passed, 3 skipped** in core zero-ML `.venv`, **6/6 passed** live-GPU perception tests in `.venv-perception`, and strict inter+intra-package DAG checks (`tools/check_arch.py`). [Current PDF](evidencescene.pdf) · [SAM 3 + Stereo A/B Receipt](../../benchmarks/receipts/v4/sam3-fast-stereo-ab.json) · [Developer Guide](../../docs/v4-developer-guide.md)

## Version 4.5.0

V4.5 consolidates EvidenceScene as a **modular, strictly layered Stateful Spatial State Service** (`SceneService` / `SceneHTTPServer` / thin `SceneClient`) backed by one single-owner MVCC `SceneStore` with **two-level cursors** (`full_observation` vs. `ephemeral_substep` + O(1) `last_full_observation_cursor`), pure-stdlib Layer-0 request schemas (`evidencescene/protocol/requests.py`), pure-leaf volumetric pillars (`evidencescene/volumetric/ -> primitives`), and modularized manipulation-grounding packages (`evidencescene/spatial_relations/`, `evidencescene/affordance/`, `evidencescene/spatial_runtime/`). Major v4.1–v4.5 manipulation grounding capabilities include unified 6-DoF grasp synthesis (`rim_pinch`, tall-object standing-shaft parallax correction, reach-aware Stage A/B finger-pad validation, and deterministic `GraspRejectionTracker` precedence), persistent multi-station receptacle memory (`merge_region_observation` + overhead RGB ray-plane projection), reach-constrained `slot_tier` drop slots & occlusion-honest receptacle stability, VO-epoch SE(3) articulated fixture persistence, and vectorized 48-capsule self-exclusion (~0.7 ms). The full test suite passes **414 tests** (1 skipped) with strict inter+intra-package DAG and module-size guardrails (`tools/check_arch.py --report-sizes`). [Current PDF](evidencescene.pdf) · [Service architecture](../../docs/architecture/evidencescene-service-architecture.md) · [v4 CPU measurements](../../docs/benchmarks/v4-synthetic-cpu.json)

## Version 4.0.0

V3 established the shared reconstruction for operators and agents. V4 development began with the demands of competitive long-horizon manipulation benchmarks. Meeting those demands required tracking object motion and support across actions, resolving thin foreground geometry for precise manipulation, and formalizing EvidenceScene as a **stateful spatial state service** (`SceneService` / `SceneHTTPServer` / thin `SceneClient`) with four orthogonal client planes (`writer`, strictly read-only `queries`, `viewer`, and reactive `watcher`) supporting both zero-copy in-process embedding and multi-process daemon deployment (`evidencescene serve` with POSIX shared-memory / raw binary RGB-D framing and SSE watch streams). The manuscript uses placement under occlusion and a 4 mm-wide rod against a moving background to explain why later steps need both kinds of evidence. Its v4 component CPU measurements use synthetic inputs at commit `ef35d916` (24 milestone tests on a Ryzen 9 9950X), and the full stateful-service suite passes 355 tests across all four transports (in-process, TCP HTTP+SHM, TCP HTTP+binary, and Unix domain socket+SHM) with strict static DAG, Phase-1 contract-freeze locks, and thin-client purity (`tools/check_arch.py`). [Current PDF](evidencescene.pdf) · [Service architecture](../../docs/architecture/evidencescene-service-architecture.md) · [v4 CPU measurements](../../docs/benchmarks/v4-synthetic-cpu.json)

## Shared spatial state

The manuscript reports how an operator can select a measured vertex and how a planning agent checks that selection before dispatch. It includes six paired-policy SIRA simulator runs, the unchanged-target control and two YCB development replays. [Current manuscript](evidencescene.pdf) · [Tagged v3.2.0rc1 paper](https://github.com/tiwater/evidencescene/releases/download/v3.2.0rc1/evidencescene.pdf) · [SIRA endpoints](../../docs/benchmarks/sira-retarget.json)

## Scope and evidence status

A subsequent SIRA experiment compares a fresh object read, full reassessment and dependency revalidation across ten scripted conditions. The 90 trials include missed commands and missed opportunities under uncertain cylinder rotation. [Paired dispatch outcomes and physical protocol](../../benchmarks/receipts/sira-dispatch/)

The SIRA runs use a simulated arm and scripted selections. The two candidate tracking replays use reference masks and first-frame alignment on previously opened YCB recordings. Historical experiments use the split, mask source, hardware and metric stated in their tables. Physical task success and comparative operator workload remain open.

The rc3 evaluation compares the optional oriented-texture tracker, the SDK default and archived BundleTrack on all nine YCBInEOAT reference-mask recordings. [Scores and trajectories](../../benchmarks/receipts/oriented-texture-ycb/) A subsequent replay measured both SDK modes and the rebuilt comparator sequentially on the same Colab T4. [Same-device scores and timings](../../benchmarks/receipts/rc3-paired-t4/)

The rc2 evaluation adds same-GPU masked Open3D odometry, paired SDK handoff timings and an end-to-end browser integration trial. [Recorded results](../../benchmarks/receipts/v3.2-rc2/)

The v3.3 update adds revision-pinned 3D spatial relations (`evidencescene.spatial_relations`) and layered 3D structural affordances (`evidencescene.affordance`, backed by the dataset-derived 41-archetype catalog `evidencescene/data/default_affordance_catalog.json` and lightweight Route-B `project_2d_part_hints_to_3d` hooks), including frozen-code blinded transport panels (12/12 TP, 4/4 TN, 0 FP, 8/8 withheld-views unknown), LIBERO-Pro Long 6/6 recovery under unavailable second destination requery with 0 actions on occlusion controls, and 2/2 hollow-bowl rim grasps on seen and held-out layouts. Physical target-hardware receipts remain an explicit open deployment blocker.

The claims in this preprint are supported by the figures and tables
vendored here and by the benchmark evidence directory under `benchmarks/`.

## Build

From this directory:

```sh
tectonic main.tex
cp main.pdf evidencescene.pdf
```

The build is self-contained: all figures and table fragments used by
`main.tex` are checked in under this directory or `../figures/`. The checked-in
PDF is `evidencescene.pdf`.

Build verification: single-column A4 (`evidencescene.cls`), no overfull boxes, no undefined references.
`\sloppy` is enabled because several code identifiers are long; underfull-box
warnings are typographic only.

## Assets

| Asset | Role |
| --- | --- |
| `pose-table.tex` | YCBInEOAT reference-mask development comparison |
| `ycb-full-suite-table.tex` | Full 9/9 official YCBInEOAT suite + FoundationPose CAD + bootstrap CIs |
| `laval-real-unified-2x2-table.tex` | Real-video 1080p Laval unified 2×2 factorial & FoundationPose comparison |
| `fork-reference-table.tex` | Laval Vicon B/P/F comparison |
| `anchor-admission-table.tex` | G/R/M graph interventions |
| `surface-transaction-table.tex` | G/M + S factorial |
| `budget-transfer-table.tex` | 1,500-point selector transfer |
| `../figures/fig_cookiejar_paradox.pdf` | availability--surface paradox |
| `../figures/fig_graph_ablation.pdf` | global-graph switch ablation |
| `../figures/fig_surface_interaction.pdf` | M x S interaction |
| `../figures/fig_surface_cdf.pdf` | reference-pose surface counterfactual |
| `../figures/fig_budget_transfer.pdf` | selector coverage transfer |

The five figure PDFs and `budget-transfer-table.tex` are vendored under
`papers/` so that the manuscript builds without external experiment directories
at compile time.

## Evidence map

The benchmark receipts and replay scripts are organized under `benchmarks/` in
the EvidenceScene repository. The most relevant study bundles are:

- `laval-fork-development-20261030/` — F/G/R/M/S scores, graph audits, surface
  transactions, and the original figure scripts.
- `reference-pose-surface-counterfactual-20261101/` — native vs. reference-pose
  surface attribution.
- `existing-point-budget-selection-transfer-20261101/` — selector transfer and
  latency.
- `composed-native-retention-public-20261101/` — native BundleTrack repair
  comparison (see the native evidence receipt referenced by the paper).
- `sam-gpu-window-cpu-overlap-20261102/` and
  `request-evidence-deduplication-20261102/` — bit-exact runtime ablations.
- `performance-claim-audit-20261101/` — claim-level verification entry point.

Those directories contain the per-frame scores, input receipts, source patches,
and replay scripts. They are large (the full tree is multi-gigabyte), so this
repository vendors only the derived assets needed to build the manuscript.

## Older material

`detailed-evidence.tex` and `detailed-evidence.pdf` preserve the earlier,
maximally cautious development report. They are not the current submission and
are retained for provenance. Some table fragments in this directory
(e.g., `bundletrack-count-values-table.tex`) are unused by `main.tex` and are
kept as evidence artifacts.

## Pinned upstream versions

- BundleTrack: `ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1`
- Point2Pose: `51856226610df75e5c06e8de545bd27f7c4ba99c`
- Project page: <https://tiwater.github.io/evidencescene/>

## Regenerating from evidence

The checked-in tables are the review copy. They can be regenerated offline from
the vendored receipts:

```sh
cd ../..
make tables
```

`benchmarks/receipts/` contains the ten score files needed by
`generate_table.py` and `generate_generated_mask_table.py`; both generators
verify the SHA-256 digest of every receipt before rendering. Raw multi-gigabyte
bag recordings are excluded from git; only the derived assets and JSON receipts
are checked in. Do not regenerate a table
from a changed receipt without recording the new source identity in the paper.
