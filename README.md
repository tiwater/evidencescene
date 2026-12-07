<div align="center">

# EvidenceScene: The Spatial Engine for Robot Agents

**Tiwater · v4.5.0**<br>
[research@tiwater.com](mailto:research@tiwater.com)

[**Interactive 3D Project Page & Videos**](https://tiwater.github.io/evidencescene/) • [**Technical Report (PDF)**](https://tiwater.github.io/evidencescene/assets/papers/evidencescene.pdf) • [**Developer Guide (v4.5)**](docs/v4-developer-guide.md) • [**Service Architecture**](docs/architecture/evidencescene-service-architecture.md) • [**Quick Start**](#-installation--quick-start) • [**Benchmarks**](https://tiwater.github.io/evidencescene/benchmark/) • [**Release history**](https://github.com/tiwater/evidencescene/releases) • [**License (AGPL-3.0 / Commercial)**](LICENSING.md)

</div>

---

EvidenceScene is a **stateful spatial state service** that gives a robot operator and a planning agent a common, revision-pinned reference for objects, measured 3D geometry, physical relations, and supporting observations. Multiple producers (calibrated RGB-D cameras, 4D trackers, robot controllers, and human operators) write into one authoritative `SceneStore`, while 3D viewers, planning agents, and reactive watchers read and subscribe concurrently—either embedded zero-copy in-process or via a standalone local daemon (`evidencescene serve`). The host application renders the scene and controls the robot.

## Change the inspection point before the robot moves

[Try the operator–agent handoff in your browser](https://tiwater.github.io/evidencescene/demo/). The browser replays recorded choices on a reconstructed tabletop after SIRA has planned an approach. SIRA can ask EvidenceScene whether the selection is still current and use the revised point before sending the arm command.

In the SIRA SO-101 simulator, a scripted operator moved the inspection point **181 mm**. We ran the change in both directions and measured the arm’s final distance from the intended inspection position, 70 mm above the latest selection.

| Selection after planning | Execute cached coordinates | Recheck before motion |
| --- | ---: | ---: |
| Unchanged | 2.6 mm | 2.6 mm |
| Left to right | 183.1 mm | 2.5 mm |
| Right to left | 182.9 mm | 2.6 mm |

Each pair starts from the same arm position and the same measured selections. Both policies issue one approach command. The results include the planner decisions, commanded positions and final arm positions for all six runs. [Inspect the recorded runs](docs/benchmarks/sira-retarget.json) · [Read the experiment code](examples/sira_retarget.py)

<details>
<summary>Rerun with an existing SIRA checkout</summary>

The current run used a SIRA working tree with the Python package under `src/sira`. The JSON records the SHA-256 of the driver, configuration, example and runtime. With a matching SIRA checkout alongside EvidenceScene and EGL available, run these commands from the EvidenceScene root.

```sh
python -m pip install -e . -e '../sira[mujoco]' 'mujoco==3.3.0'
MUJOCO_GL=egl python examples/sira_retarget.py \
  ../sira/examples/single_cup_coffee_config.json /tmp/sira-retarget.json
```

</details>

**When is rereading the object enough?** All three dispatch policies followed the operator’s edits in a second SIRA experiment. When a cylinder’s axial rotation became unobservable, rereading its latest pose sent six off-axis commands 39.6 mm from their targets. Task-dependent revalidation withheld those six and three that would have succeeded. It released all nine center approaches. Full reassessment made the same release decisions and recomputed the tabletop plan three extra times when an unrelated object moved. [All 90 simulated trials and physical evaluation protocol](benchmarks/receipts/sira-dispatch/)

**Interactive handoff latency.** In v3.2.0rc2 a decoded two-camera capture reached planner revalidation in 27.40 ms at p95, down from 56.76 ms on the previous build across 100 paired repetitions. The geometry, colors and selected targets matched on every pair. A separate SO-101 simulator trial timed the host’s browser click through local HTTP and planner revalidation. All 40 delayed clicks were rejected. [Measurements and reproduction commands](benchmarks/receipts/v3.2-rc2/)

**Cost of serving two readers.** On 37 recorded tabletop frames, the viewer and agent received matching results under shared and independent reconstruction. In five paired runs, sharing reconstruction reduced median process CPU time from 496 to 244 ms. Median run-level p95 for delivering both outputs fell from 11.89 to 8.96 ms. [Paired measurements](benchmarks/receipts/v3/shared-computation/)

**Tracking speed.** In an earlier CUDA benchmark on one Tesla T4, BundleTrack’s p95 tracking update took **2.9–4.5× as long** as EvidenceScene’s across nine YCBInEOAT development recordings with reference masks. EvidenceScene had higher ADD AUC on seven and lower ADD AUC on two. This comparison times paired tracking updates with BundleTrack’s `full_audit` configuration. [Protocol and per-recording results](benchmarks/replacements/dense-rgbd-odometry/receipts/colab-ycb-suite/)

## Shared spatial state

[Inspect one measured object and two agent decisions](https://tiwater.github.io/evidencescene/#shared-spatial-state). From a v3.2.0rc3 or main checkout, run `python examples/shared_object.py` from the checkout to repeat both queries on the archived simulated RGB-D inputs. The host supplied the entity ID, pose and shape class.

EvidenceScene gives a human viewer and a planning agent access to one scene. A viewer can render measured vertices and submit the vertex the operator picked. The agent can ask whether that point is usable and check it again immediately before action. Every decision carries the scene ID, epoch and revision it used.

In the **v3.2 release candidate**, try the handoff with a synthetic RGB-D tabletop. Pick a vertex, then revise the selection and watch the agent invalidate the old plan. Omit `--interactive` for a scripted JSON trace. Both modes run using the EvidenceScene package alone. [v3.2.0rc3 release notes](https://github.com/tiwater/evidencescene/releases/tag/v3.2.0rc3)

```sh
evidencescene scene-handoff --interactive
```

In your application, share one runtime between the viewer and the agent. Send the cursor from the displayed view with the operator's pick. Pass the resulting commit cursor to the agent if it needs to assess that exact selection.

```python
view = runtime.surface_target_view("fixed_tabletop")
# Render view["points_m"] in view["frame_id"] and retain the clicked vertex index.
pick = runtime.select_surface_target(
    entity_id=view["entity_id"], point_index=clicked_index,
    expected_cursor=view["cursor"], reviewer_id=operator_id, reason="inspect surface",
)
if pick["ok"]:
    plan = runtime.assess_spatial_requirements(
        task_mode="selected_point", expected_cursor=pick["cursor"],
        reference_clock_id=sensor_clock_id, reference_ns=now_in_sensor_clock(),
    )
    if "assessment_id" in plan:
        try:
            check = runtime.revalidate_spatial_requirements(
                plan["assessment_id"], reference_clock_id=sensor_clock_id,
                reference_ns=now_in_sensor_clock(),
            )
            if check["decision"] == "target_available":
                use_inspection_target(check["scene_point_m"])
        finally:
            runtime.release_assessment(plan["assessment_id"])
```

A solid-mesh viewer can also submit the hit entity and its scene-frame `target_xyz_m` with the displayed cursor. If the nearest measured sample on that entity is farther than 28 mm away, the SDK returns `no_measured_hit` and preserves the selection. The supported high-level tasks are `body_grasp`, `handle_grasp`, `inspect_point` and `selected_point`. An unrecognized mode raises `ValueError`.

On `evidencescene.spatial_state.RevisionConflict`, refresh the view and ask the operator to confirm the point on the new geometry. An agent receiving `invalidate_plan` discards its old target. A `hold` decision lets it wait for new evidence. Pass the current time in the observation clock when checking freshness on a live system.

Embed `EvidenceSceneRuntime` from `evidencescene.spatial_runtime` and call
`runtime.snapshot()` to read a committed view in process. Surface vertices,
colors and triangle indices are available directly on
`snapshot.surfaces[owner_id]`. Applications own rendering and network transport.
The spatial API publishes registered static surfaces from the existing
reconstructor. A reader can pin a scene revision and use its mesh, frame, owner
version and observation provenance together. Run the example in the development
environment to write a PLY for a 3D viewer and a machine-readable JSON query
with matching scene cursors.

```sh
evidencescene scene-demo /tmp/evidencescene-shared-surface
```

`SceneStore.publish_pose` accepts an entity transform in the scene frame, the
producer's Schur gate report and its clock-tagged observation. Read the accepted
pose from `snapshot.entity_poses[entity_id]`. Rejected updates leave the prior
revision and observation time intact. Supply an `ObjectSurface` via `geometry=` to bind measured entity-frame
points, support counts and observation IDs to the same pose revision. Omitting
geometry clears that binding. Poll `store.changes_since(cursor)` for changes and the matching snapshot.
When `resnapshot_required` is true, rebuild the consumer view from that
snapshot and advance its cursor. Publishers can mark a historical correction
with `cause="historical_correction"`. In-process readers can call
`store.wait_for_changes(cursor, timeout=seconds)` to sleep until a commit or reset.
It returns the same change batch as polling, including an empty batch on timeout.
Readers render or plan after the call returns. EvidenceScene owns spatial evidence,
Skill Runtime owns robot capabilities, and SIRA owns planning and orchestration.

- [Original project brief](EvidenceScene-v3.0.md)
- [Repository-grounded architecture and migration](docs/architecture/evidencescene-v3.md)
- [Verified scope, integration gaps and reproducible contract findings](docs/documentation-audit-v3.md)
- [Benchmarks, protocols and per-frame evidence](docs/benchmarks/v3-baseline.md)

## Spatial relations & layered 3D structural affordances (v3.3)

Built directly on `SceneStore` with strict DAG isolation (zero VLM, task, or robot-kinematics coupling), **v3.3** extends EvidenceScene from pose/surface tracking into verifiable manipulation readiness:

- **Generic 3D spatial relations (`evidencescene.spatial_relations`)**: Evaluates calibrated multi-view surface continuity (including cross-camera 3D reprojection), gripper detachment/retention, concave-container and flat-support containment with multi-object incremental cursor diffs, multi-slot free-space packing, and 3D grasp-geometry certification (table clearance, jaw width, and ray-occlusion-filtered approach corridors).
- **Layered 3D structural affordances (`evidencescene.affordance`)**:
  - **Route A (class-agnostic 3D geometry)**: Extracts hollow rims + exact off-center `grasp_offset_from_center_xy_m`, protruding handles, tapered necks, observer-relative directional sub-regions (`front`/`back`/`left`/`right`/`center`), SVD 3D plane-normal auto-axes, and prismatic/revolute articulation states directly from calibrated RGB-D heightfields.
  - **Dataset-derived prior catalog**: Decoupled versioned catalog [`evidencescene/data/default_affordance_catalog.json`](evidencescene/data/default_affordance_catalog.json) compiled via [`tools/build_affordance_catalog.py`](tools/build_affordance_catalog.py) from open YCB, GSO, PartNet-Mobility, 3D AffordanceNet, UMD, and LVIS taxonomies (**41 everyday physical archetypes / 336 aliases**), distinguishing `strict` low-variance physical contradiction gates from non-blocking `advisory` categories, plus runtime open-vocabulary JSON registration.
  - **Lightweight Route-B hooks**: `project_2d_part_hints_to_3d` and `query_entity_affordances(..., avoid_parts, part_regions_3d, external_part_scores)` project upstream 2D VLM/mask hints (`knob`, `button`, `handle`, `blade`, `liquid`) into denoised 3D regions to certify `rotate_control`, `press_control`, and safe `grasp_handle` proposals (e.g., forbidding `rim`/`interior` on a water-filled mug).

```python
from evidencescene.affordance import AffordanceAnalyzer, project_2d_part_hints_to_3d
from evidencescene.spatial_relations import SpatialRelationEvaluator

evaluator = SpatialRelationEvaluator("workcell")
r0 = evaluator.register_baseline(views, regions={"basket": {"mode": "concave_container", "camera_id": "agentview"}}, entity_bindings={"akita black bowl": ("agentview", bowl_uv)})
analyzer = AffordanceAnalyzer(evaluator)

# Class-agnostic hollow rim grasp with exact offset for centered placement
verdict = analyzer.query_entity_affordances("akita black bowl", cursor=r0)
# Lightweight Route-B: project a 2D VLM stove-knob hint into denoised 3D and certify rotate_control
parts_3d = project_2d_part_hints_to_3d(views, {"knob": {"camera_id": "agentview", "point_uv": knob_uv}})
knob = analyzer.query_entity_affordances("stove knob", intent="turn", part_regions_3d=parts_3d, cursor=r0)
```

<div align="center">
  <img src="docs/architecture/figures/v33-affordance-architecture.svg" alt="EvidenceScene v3.3 Layered 3D Affordance Architecture" width="94%"/>
</div>

### Closed-loop manipulation verification (LIBERO-Pro & blinded transport panels)

Across frozen-code LIBERO-Pro simulator evaluations paired with SIRA (`evidencescene/spatial_relations.py` SHA-256 `4b3169d2...`, `evidencescene/affordance.py` SHA-256 `08cd934a...`; zero oracle leakage; physical target-hardware receipts remain open before GA):

| Evaluation | Condition | Outcome |
| --- | --- | --- |
| **Blinded transport panels** (new + regression) | Calibrated RGB-D containment + withheld-views control | **12/12 TP, 4/4 TN, 0 FP, 0 FN**; withheld-views **8/8 `unknown`** |
| **LIBERO-Pro Long 6-episode recovery** (`10_0/1/7 × L30/31`) | Second VLM destination requery **unavailable** | **`0/6` (no requery) → `3/6` (online VLM) → `4/6` (v3.2rc4) → `5/6` (v3.2rc5) → `6/6` (v3.3 + conflict recovery)**; occlusion controls **0 actions** |
| **Hollow-vessel rim grasp + offset drop** (`libero_spatial_0`) | Seen `L30` + untouched held-out `L31` | **2/2 native `1.0`** (`grasp_rim` + `grasp_offset_from_center_xy_m`) |
| **Directional sub-regions & Route-B knob** (`10_5`, `10_2`, `10_3`) | Pure RGB-D caddy `back`/`front`, 2D→3D stove knob, SVD drawer normal | `caddy` `back`/`front` certified; `stove knob` certified `rotate_control`; cabinet face normal auto-estimated via SVD |

## Measured & persistent static surface topology

`evidencescene.surface` exports `reconstruct_planar_surface`,
`reconstruct_organized_surface`, `reconstruct_rgbd_surface`,
`PersistentPlanarSurfaceReconstructor`, and
`PersistentMultiPlaneSurfaceReconstructor` for bounded local and multi-frame
persistent static triangle meshes. Single-observation APIs preserve exact source
positions/RGB and observation lineage; `PersistentPlanarSurfaceReconstructor`
and `PersistentMultiPlaneSurfaceReconstructor` fuse successive calibrated RGB-D
or common-frame observations across single or multiple planes (such as a
countertop plus backsplash), viewpoints, and temporary occlusions with versioned
snapshots, deterministic seam arbitration, physics-weighted fusion, C11/SIMD
dirty-tile incremental meshing, reversible recent pose corrections, and explicit
duplicate/frame/calibration/reset semantics while keeping unknown regions open.
No host-application, simulation, or browser dependency is required. See
[the API guide](docs/measured-surfaces.md) for contracts and limitations.


[![Recorded four-camera view beside the solid robot and workspace models](docs/assets/videos/pouring-preview.jpg)](https://tiwater.github.io/evidencescene/demo/replay.html)

**Bimanual pouring twin.** Inspect the robot links, carton and cup at the same instant as the four cameras. The replay uses robot CAD and dimensioned object models in the calibrated table frame.

## Tracking and reconstruction components

The runtime can publish estimates from the following RGB-D tracking, observability and surface components.

1. **Pure-Sensor Multiview RGB-D Pose Tracking (`evidencescene.tracking`):** CPU/CUDA tracker (`MultiviewRgbdBackend`) combining coupled 3D surface-normal ICP, sparse optical-flow landmarks, edge refinement, bounded 72³ Lab+TSDF volumetric anchoring, sparse Frame-0 initialization bridging, background scene-motion linking, grasp reacquisition, and optional revision-aware measured gap recovery with zero external neural checkpoints required in the default path.
2. **Schur-Complement Factor-Graph Observability (`evidencescene.observability`):** Causal admission gates ($F + G + R + M$) evaluate marginal pose conditioning via the Schur complement before committing keyframes, paired with subspace-projected Schur observability regularization (`project_schur_observable_subspace`) to clamp unobservable DoFs on symmetric or partially observed objects to the prior while updating observable DoFs cleanly.
3. **Lineage-Indexed Revisable Surfel Map & 2D Grid Primitives (`evidencescene.surface`):** Binds every fused 3D surfel to its originating keyframe lineage (`RevisableSurfelMap`, with native multi-view per-voxel RGB fusion), executing atomic surface-history rebuilds ($S$) when historical poses are revised, applying a two-stage `support10/coarse12mm` selector that raises 10-view surface corroboration ($C_{10}$) from `40.57%` to **`85.10%`** (`+44.53 pp`), and providing C11/AVX-512 primitives for 2D air-gap height-grid clustering (`cluster_height_grid_2d`), bounded incremental streaming (`BoundedVoxelSlotGrid`), and persistent single/multi-plane surface reconstruction (`PersistentPlanarSurfaceReconstructor`, `PersistentMultiPlaneSurfaceReconstructor`, `ESTM` binary mesh codec).
4. **Portable C11/SIMD Acceleration & $O(\text{runs})$ RLE Algebra (`evidencescene._native`, `evidencescene.runtime`):** Portable runtime x86_64 SIMD dispatch (`AVX-512` / `AVX2` / scalar via `simd_isa()`) delivers a **`171.59x` geometric-mean speed-up** across the `kernel-v1` microbenchmark suite over baseline `04a1b6b`, overlaps CPU registration and hash preparation inside the SAM 2 GPU propagation window, and computes mask geometry directly on run-length intervals in $O(R)$ time, cutting exclusive host wrapper overhead by **`72.9%`** with deterministic parity.
5. **Calibrated 3D Spatial Relations (`evidencescene.spatial_relations`):** Revision-pinned `SpatialRelationEvaluator` certifying surface continuity (stationary & moving-camera 3D reprojection), detachment/retention, concave & planar containment with incremental cursor diffs, multi-slot free-space packing, and 3D grasp/approach-corridor clearance.
6. **Layered 3D Structural Affordances & Dataset Catalog (`evidencescene.affordance`, `evidencescene/data/default_affordance_catalog.json`):** Class-agnostic 3D geometry extraction (hollow rims + offset vectors, protruding handles, tapered necks, SVD plane normals, directional sub-regions, prismatic & revolute articulation) layered under a dataset-derived 41-archetype physical prior catalog (YCB/GSO/PartNet-Mobility/3D AffordanceNet/UMD/LVIS) with strict conflict interception, candidate discovery, and lightweight 2D→3D part-projection hooks (`project_2d_part_hints_to_3d`, `avoid_parts`).

<div align="center">
  <img src="docs/assets/figures/fig_v4_spatial_engine_arch.svg" alt="EvidenceScene v4.5 Modular 5-Layer Spatial Engine Architecture" width="96%"/>
</div>

---

## 📊 Quantitative Results

The [benchmark page](https://tiwater.github.io/evidencescene/benchmark/) reports the v3.2.0rc3 texture tracker, the rc2 handoff, the stable release, same-T4 comparisons against tracking-only BundleTrack, and the SIRA simulator handoff. The rc2 candidate has two measured YCBInEOAT recordings. In v3.2.0rc3, the optional textured-object tracker uses up to four retained views and matches the direction of printed edges. Select it with `MultiviewRgbdBackend(edge_refinement="oriented_texture", volumetric_anchor=False)`. [Current same-T4 comparison](benchmarks/receipts/rc3-paired-t4/) · [Edge and anchor ablation](benchmarks/receipts/oriented-texture-ycb/)

### v3.1 Pure-Sensor Release Verification (NVIDIA L4, Zero Neural Checkpoints)

Verified on Google Colab NVIDIA L4 against frozen commit `ac9b4fee` (`MultiviewRgbdBackend(edge_refinement=True, volumetric_anchor=True, device="cuda")`, with non-commercial `native/bundletrack` removed). See [v3.1 Colab L4 receipts](benchmarks/receipts/v3.1-colab-l4/README.md) for full provenance, per-sequence breakdowns, and `Vol. Off` ablations.

| Benchmark Suite | Scope & Masks | EvidenceScene v3.1 (`Vol. On`) | Comparator / Ablation | Poses / Denom. | $>90^\circ$ | $p_{50}$ (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Laval Vicon `clock-hard`** | Causal Frame-0-box SAM 2.1 | **0.9075** | `0.8800` BT Online / `0.8936` BT T4 (`0.8451` Vol. Off) | **202/202** | **0** | 85.83 |
| **Laval Vicon `clock-full`** | Causal Frame-0-box SAM 2.1 | **0.9329** | `0.9131` BT T4 (`0.9270` Vol. Off) | **204/204** | **0** | 95.28 |
| **Laval Vicon `cookiejar`** | Causal Frame-0-box SAM 2.1 | **0.8785** | `0.8111` BT T4 (`0.8837` Vol. Off) | **295/295** | **0** | 95.06 |
| **Laval 3-Seq Mean** | Higher AUC on 3/3 vs. BundleTrack | **0.9063** | `0.8726` BT T4 (`+0.0337`) | **701/701** | **0** | — |
| **YCBInEOAT (9/9)** | Reference masks (higher AUC on 7/9) | **0.8835** | `0.8499` BT T4 (`+0.0336`; `0.8878` Vol. Off) | **7,405/7,440** | **0** | 55.62 (26.89 Off) |
| **Reserved YCB-M (9/9 unseen)** | Official `reserved_test` (43 vis / 26 init) | **0.4848** fw / **0.4881** trk | `0.4809` fw / `0.4841` trk (Vol. Off) | **4,057/7,388** | 4 (0.10%) | 61.39 (11.64 FPS) |
| **DexYCB `s0` Subj. 03** | Official unseen `s0` (20 acts × 8 cams = 160 clips) | **0.8514** all / **0.6852** grasped | 632/632 all tracks, 160/160 grasped (`points.xyz`) | 41,251/45,096 | 453 (1.10%) | 50.00 (16.24 FPS) |

---

## 🛠️ Installation & Quick Start

EvidenceScene v4.5 runs as a **modular, strictly layered Stateful Spatial State Service** ([architecture spec](docs/architecture/evidencescene-service-architecture.md) · [v4.5 developer guide](docs/v4-developer-guide.md)) backed by one MVCC `SceneStore` with two-level observation/substep cursors, pure-stdlib Layer-0 request contracts (`evidencescene/protocol/requests.py`), strict inter+intra-package DAG + module-size guardrails (`tools/check_arch.py --report-sizes`), and **414 automated tests** across zero-copy in-process embedding (`SceneClient.in_process`) and standalone multi-client daemon mode (`evidencescene serve` + `SceneClient.connect`) over four orthogonal planes (`writer`, `queries`, `viewer`, `watcher`).

Download the [v3.1.0 stable release](https://github.com/tiwater/evidencescene/releases/tag/v3.1.0) or the [v3.2.0rc3 prerelease](https://github.com/tiwater/evidencescene/releases/tag/v3.2.0rc3) with the interactive operator and agent handoff.

**Requirements:** Python $\ge 3.10$, NumPy $\ge 1.26$, SciPy $\ge 1.11$, OpenCV $\ge 4.8$, Pillow $\ge 10$.

```bash
git clone https://github.com/tiwater/evidencescene.git
cd evidencescene
pip install -e ".[dev]"
pytest

# Run the multi-client stateful service example (camera producer + viewer + agent + live SSE watcher)
python examples/v4_stateful_service.py

# Or start a long-lived service daemon (TCP HTTP/SSE or Unix socket with POSIX SHM RGB-D)
evidencescene serve --host 127.0.0.1 --port 8765 --scene-id cell_01

# Select a measured tabletop point, revise it and inspect the agent’s decision
evidencescene scene-handoff --interactive
```

### Tracking and reconstruction primitives

```python
import numpy as np
from evidencescene.primitives.image_mask import encode_mask_rle, rle_area, rle_iou
from evidencescene.observability import build_se3_landmark_jacobians, evaluate_schur_observability_gate
from evidencescene.surface import (
    RevisableSurfelMap,
    build_prepared_scene_object_prior,
    fuse_prior_with_measured_surface,
)

# 0. Stage-0 Preparation Prior (e.g., SAM 3D Objects + Sim(3) Metric Depth Anchoring)
front_depth_pts = np.array([[-0.03, -0.02, 0.0], [0.03, -0.02, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.06]])
unscaled_prior_pts = np.vstack([front_depth_pts * 2.5, np.array([[0.0, 0.0, -0.15]])])  # includes unseen back side
prior = build_prepared_scene_object_prior(
    "carton", unscaled_prior_pts, front_depth_pts,
    prior_source="sam3d_objects", correspondences=np.column_stack([np.arange(4), np.arange(4)]),
)

# 1. O(runs) Run-Length Mask Algebra
mask = np.zeros((480, 640), dtype=bool)
mask[120:260, 200:380] = True
rle = encode_mask_rle(mask)
assert rle_area(rle) == 140 * 180 and rle_iou(rle, rle) == 1.0

# 2. Schur-Complement Factor-Graph Observability Gate (F + G + R)
pose0, pose1 = np.eye(4), np.eye(4)
pose1[:3, 3] = [0.04, -0.02, 0.55]
landmarks = {0: np.array([-0.03, -0.02, 0.01]), 1: np.array([0.03, -0.01, -0.02]), 2: np.array([0.0, 0.04, 0.02])}
obs = [(0, lid, 0.002) for lid in landmarks] + [(1, lid, 0.002) for lid in landmarks]
ax, ay, _, _ = build_se3_landmark_jacobians(
    world_from_camera_poses={0: pose0, 1: pose1},
    landmarks_world_m=landmarks,
    pose_landmark_observations=obs,
    prior_pose_ids=(0,),
)
gate = evaluate_schur_observability_gate(pose_jacobian_ax=ax, landmark_jacobian_ay=ay, candidate_pose_index=1)
assert gate.admitted and gate.marginal_pose_rank == 6

# 3. Lineage-Indexed Revisable Surfel Reconstruction + Evidence-First Prior Fusion
surfel_map = RevisableSurfelMap(voxel_size_m=0.005, maximum_voxels=50_000, maximum_live_bytes=16 * 1024 * 1024)
surfel_map.update({"kf_0": ("chest", front_depth_pts), "kf_1": ("head", front_depth_pts)})
points_m, obs_support, cam_support = surfel_map.snapshot(minimum_observation_support=2, maximum_point_count=1500)
hybrid = fuse_prior_with_measured_surface(points_m, obs_support, cam_support, prior)
```

---

## ⏱️ Benchmarks & Reproducibility

```bash
make perf                 # Run deterministic kernel-v1 microbenchmark suite (7 hot paths with SHA-256 parity checks)
make benchmark-versions   # Compare pre-optimization baseline (04a1b6b) against HEAD
make tables               # Regenerate LaTeX benchmark tables from SHA-256 verified receipts in benchmarks/receipts/
make paper                # Compile unified arXiv preprint PDF (papers/evidencescene/main.tex)
make leaderboard          # Refresh the public benchmark page from the checked-in measurement records
```

For registered RGB-D tracking, `ObjectCentricObservationSession(masks=masks)` creates an edge- and volume-refined `MultiviewRgbdBackend` for each session. With the CUDA 12 extra installed (`pip install 'evidencescene[cuda12]'`) it uses CUDA when available and otherwise runs on CPU. For a direct stream of registered observations, instantiate `MultiviewRgbdBackend()` and call `track_registered(frame)`.

The default backend reports `tracking_gauge_reference` on each result and retained snapshot. It is null until a pose can be initialized. Once established, it identifies the observation defining the camera-local coordinates by backend frame ID, sensor timestamps and input evidence hash. When the first observation lacks usable depth, initialization can occur later.

---

## 📂 Repository Structure

```text
evidencescene/
├── evidencescene/          # Stateful Spatial State Service (protocol, client, service, volumetric, surface, tracking, observability, primitives, affordance, spatial_relations, spatial_runtime, spatial_state)
├── benchmarks/             # SHA-256 verified evaluation receipts, kernel-v1 suite, and Colab/competitor harnesses
├── papers/                 # LaTeX sources & compiled Technical Report PDF
├── docs/                   # Developer guide, architecture specs & interactive WebGL 3D project page
├── examples/               # Multi-client stateful service, SIRA retargeting, and tabletop examples
└── tests/                  # Unit, service-transport, and regression test suite
```

## 🔖 Citation

```bibtex
@techreport{tiwater2026evidencescene,
  title       = {{EvidenceScene}: The Spatial Engine for Robot Agents},
  author      = {{Tiwater}},
  institution = {{Tiwater}},
  type        = {Technical Report},
  number      = {v4.0.0},
  year        = {2026},
  url         = {https://tiwater.github.io/evidencescene/}
}
```

### Explore an RGB view

The installed `evidencescene-explore` command uses a locally cached model to produce image
regions and category labels. Each candidate belongs to a source observation
and model revision. Use `snapshot.find_candidates("chair")` to query the
pinned view before a 3D association exists. A new observation from the same
camera replaces its candidate list. This example was exercised with
Transformers 4.49.0 and PyTorch 2.13.0 in the local CPU vision environment. Install the vision extra and cache the pinned model before running offline.

```sh
python -m pip install '.[vision]'
huggingface-cli download microsoft/Florence-2-base-ft --revision f6c1a25888ffc1d945ee8a1a77ac833c7303d46e
evidencescene-explore frame.png --category chair
```

For a timestamped JSONL sequence, use `evidencescene-explore-sequence MANIFEST`
with the same category or phrase. Source-checkout wrappers remain available
in `examples/`. For registered depth grounding, the tested SAM 2 source
revision was `2b90b9f5ceec907a1c18123530e92e794ad901a4`; cache the
`sam2.1_hiera_tiny.pt` file from `facebook/sam2.1-hiera-tiny` at revision
`de431c4043854a71d810e17995dfe596bf101a5`.

For a mask produced by prompting a segmenter with one candidate box, call
`store.ground_candidate` with the source snapshot cursor, camera source ID,
observation ID and candidate index. Supply registered metric depth, camera
intrinsics, calibration and mask identifiers, and the optical frame name.
The candidate's `surface_location` reports the median camera-frame XYZ and
valid pixel count from the mask inside the box (default depth range 0.15–3 m).
Insufficient depth leaves the category queryable with an unknown location.
A persistent object ID and a committed object pose require separate evidence.

To predict SAM 2.1 masks for matching Florence boxes and query their visible
surface locations, use the same frame's registered Laval depth archive and
rectified calibration. The example reads only the archive's uint16
`depth_mm` array and computes a new mask for each matching box. Run it in a
vision environment with SAM 2 and the cached `facebook/sam2.1-hiera-tiny` weights.

```sh
PYTHONPATH=. python examples/explore_rgb.py sample/0.png --category chair \
  --depth-npz sam-owner/masks/000000.npz --camera sample/camera.json
```

When the RGB view has registered depth, planners can query camera-frame points
even when no category matches. Pass the same depth pixels and sensor-specific
depth limits to the snapshot that supplied the observation ID.

```python
result = snapshot.free_space_at_points(
    view.source_id, view.observation_id, camera_points_m, depth_mm,
    minimum_depth_m=0.15, maximum_depth_m=3.0, uncertainty_m=0.02,
)
```

Each `observed_free` point lies in front of all four nearby depth samples by
more than the requested margin at that observation. Missing rays, points at
or behind the visible surface, and out-of-range points return `unknown`.
Clearance along a continuous path requires additional evidence.

Use `--locate "clock"` to ask Florence for image regions matching a phrase,
including objects missed by its unprompted detector. Both exploration examples
retain the query on each resulting candidate. With registered depth, SAM 2
segments the proposed boxes before computing their visible surface locations.
A phrase supplied by the caller does not independently establish the tracked
entity's category. Empty results indicate that the model proposed no region.

Both RGB exploration commands default to float32 on CPU. Pass
`--cpu-precision bfloat16` to use CPU autocast for Florence. Observations,
category evidence and exported PNG metadata record the precision. Older
observations can have an unspecified precision. The [CPU comparison](benchmarks/receipts/v3/cpu-precision/)
records timing and prediction changes on the benchmark host.

Add `--scene-caption` to either RGB exploration example for a short Florence
description of the entire image. Detection, phrase grounding and captioning
reuse one Florence visual encoding of that frame. Each prompt still runs
its own text generation. Cropped regions use their own image features.
The caption stays with the camera observation and model revision,
including when a category query returns no candidates. An exported evidence
PNG displays and embeds the same caption. For a location or entity query,
use the separately indexed regions and their mask, depth or tracker evidence.

Use `--category chair --describe` for a Florence region description of each
chair candidate. With `--category chair --mentions black`, the query returns
descriptions containing the word “black”. In Python the equivalent query is
`snapshot.find_candidates("chair", mentions="black")`. Matches report what
the model said about that image region, including any errors or negations.

Add `--evidence-png view.png` to draw exactly the query matches on the source
image. Each box shows the observation-local candidate index from the JSON
and the camera-frame median depth when available. The PNG's `EvidenceScene`
metadata records the scene cursor, source, RGB digest and displayed indices.

After inspecting a source region, an operator can revise its category using
the cursor and index returned by the query. Both readers can pin the returned
revision. The candidate retains its original model label, region description
and depth support, alongside the latest reviewer's identifier and reason.

```python
updated = store.correct_candidate_label(
    snapshot.cursor, view.source_id, view.observation_id, index,
    label="stool", reviewer_id="operator-1", reason="Seat has no backrest",
)
matches = updated.find_candidates("stool")
```

Clients that may lose a write response can call `store.submit_label_correction`
with the same arguments and a `transaction_id`. The receipt is the committed
scene cursor. Retry with the original expected cursor and identical arguments.
IDs are scoped to the scene epoch and reviewer. Receipts are available while
their change fits in the store's bounded history. A reset clears that window.

To compare two detections from one image, pass their observation-local indices
with `--compare-depth FIRST SECOND` and the registered depth and calibration
arguments above. The result includes both mask references, the pinned cursor,
and the signed difference in median optical-axis depths (second minus first,
in metres). Missing depth or incompatible camera geometry yields an unknown
order. The comparison describes measured visible surfaces in the camera view.

If the acquisition timestamp is known, pass `--sensor-clock` and
`--observation-ns` with the RGB input. A planning client can evaluate a
matched view or a committed entity pose with
`observation_freshness(view, reference_ns=now, reference_clock_id=clock, maximum_age_ns=budget)`
from `evidencescene.spatial_state`. The result reports the age in nanoseconds
when the reference and source times are comparable. An untimed RGB input,
a different clock domain, or a reference before acquisition yields `unknown`.

For successive timed results from one camera on the same clock, the latest
view uses acquisition order. A late VLM result with an earlier timestamp
raises `RevisionConflict`, including when the producer retries with the current
scene cursor. Equal timestamps allow same-frame refinements. Views with no
comparable clock still follow the order of successful commits.

For continuous RGB exploration, run
`PYTHONPATH=. python examples/explore_sequence.py views.jsonl --category chair`.
Each input line describes one image, e.g.
`{"image":"0.png","source_id":"left","sensor_clock_id":"camera","observation_ns":100}`.
Image paths are relative to the manifest. Clock and timestamp may both be omitted.
The model is loaded once. Each output line contains the new observation and the
matches across the latest views of all cameras at that scene revision.
Add `--include-history` to also query superseded camera views. Each past
match includes its observation time and the last scene cursor where that
view was current. In Python, `snapshot.past_candidates("chair")` yields the
same evidence. Supply `entity_id` to restrict it to regions previously
linked to a tracked identity. Repeated labels alone do not establish identity.

For a sequence with registered depth, add `depth_npz` and `camera` paths to
each RGB-D record. The optional `camera_frame` names its optical frame and
defaults to `<source_id>_optical`. The sequence loads SAM 2 on the first
matching RGB-D record, reuses its weights and recomputes image embeddings and
masks for each new view. RGB-only records can appear in the same manifest.

Use `store.retire_entity(snapshot.cursor, entity_id)` when an entity's lifetime
ends. The new snapshot removes its pose and local geometry together and records
the retirement revision in `retired_entities`. The change stream carries the
previous geometry reference. Active and retired identities share the per-epoch
`max_entities` budget. An epoch reset releases those identity reservations.

`SceneStore(max_semantic_text_bytes=...)` bounds the aggregate UTF-8 text
payload of current and retained past camera views (default 4 MiB). It counts descriptions,
labels, model and observation identifiers, mask and calibration references,
and human review metadata. `view.text_bytes` reports one view's contribution.
Current views have priority within that budget. Oldest past views are evicted
when the aggregate text budget or the `max_history` view count is exceeded.
`snapshot.evicted_semantic_views` counts dropped views in the current epoch.

If a tracker or reviewer establishes a correspondence, use
`store.associate_candidate(cursor, source_id, observation_id, index, entity_id=..., association_source=..., evidence_id=...)`.
The candidate's `association` identifies the evidence and the entity in its
scene epoch. Resolve its ID in the same snapshot's `entity_poses` for the
committed pose, or `retired_entities` for its retirement revision. A new
frame needs its own correspondence even when the category matches.

For a tracked object, `snapshot.entity_poses[entity_id].surface_points_in_scene()`
returns its bound surfels in scene coordinates, or `None` when geometry is
unavailable. The development example's `export_entity(snapshot, entity_id,
ply_path)` writes those points as a viewer-ready PLY and returns a query record.
The same record is embedded in the PLY header, including the transform,
entity revision, geometry version and contributing observation IDs.

For a tracked object's same-frame mask registered to RGB, call
`view.match_owner_mask(mask, mask_id=..., minimum_iou=..., minimum_margin=...)`.
It excludes regions proposed from the same mask (by source ID or packed-pixel digest),
then compares the remaining candidate rectangles and reports the two highest
intersection-over-union scores. A unique winner meeting both thresholds returns
its index, which the producer can pass to `associate_candidate` with the
tracked entity ID and mask evidence. An ambiguous or weak overlap leaves the
candidate index unknown.

Use `--owner-mask-npz` with a registered binary `mask` array to run a second
Florence detection pass on the mask's bounding rectangle. Full-image proposals
remain queryable. Each local proposal records the crop bounds, mask digest and
its box in full-image pixel coordinates. Overlapping proposals may describe the
same object and require association before counting entities.

`snapshot.entity_category(entity_id)` returns the category evidence associated
with an active entity across the latest camera views. Its status is `unknown`
without an associated label, `consistent` when labels agree after case and
whitespace normalization, and `conflict` when they differ. Each claim retains
its association, original label spelling, observation time, model version and
any operator correction. The scene-frame object PLY includes this query.

A tracker can call `store.report_pose_unavailable(...)` with a clock-tagged
observation and reason when it explicitly loses an active entity. In the new
snapshot `is_active(entity_id)` stays true, semantic associations remain
queryable, and `unavailable_poses[entity_id]` explains the missing pose.
Publishing a newly admitted pose restores its binding in one revision.

`examples/replay_graph_updates.py OBSERVABILITY_DIR ACTION/graph-feedback.json`
replays an archived Laval graph capture into the spatial pose API. It verifies
the capture and reduced-matrix digests, evaluates the Schur gate for connected
non-root poses, and emits one JSON line per optimizer update with the scene
cursor. The transform comes from the optimized source keyframe, which can
precede the frame that triggered the update. Its replay clock uses one
nanosecond per source frame index solely to preserve logical ordering.

For a local observability query, add `--task-jacobian rows.json`. Each row
of the JSON array describes one task coordinate's derivative in the same
rotation-then-translation tangent frame as the optimizer. For example,
`[[0,0,0,0,0,1]]` checks sensitivity along the local translation Z coordinate.
For an admitted entity the planner can call
`snapshot.task_observability(entity_id, rows)` to obtain the assessment, scene
cursor, pose revision and source observation. To require both directional
support and freshness, use
`snapshot.assess_spatial_requirements(entity_id, rows, reference_clock_id=clock, reference_ns=now, maximum_age_ns=age)`.
The reference time must use the acquisition clock. An expired observation
fails the age requirement. Incomparable clocks yield an unknown assessment.
The result retains the gradients, age limit, evidence and missing requirements.
Before acting, pass that result to
`store.snapshot().revalidate_spatial_requirements(previous, reference_clock_id=clock, reference_ns=now)`.
An unrelated edit preserves the pose reference, while elapsed time can still
expire it. A replacement pose requires task gradients evaluated at the new
linearization. Revalidation compares the pinned pose revision directly, so
it also works with the snapshot returned after change-history eviction.
A tracking-loss revision reports
the recorded reason. For connected updates the replay output includes the gradient's relative projection
onto the null space, numerical cutoffs, and the matrix digest. The assessment also reports one local model standard deviation
per observable coordinate, computed by propagating the graph's marginalized
information through its task gradient. Supply `maximum_model_stddev` to
`assess_spatial_requirements` (or `--maximum-model-stddev` in replay) to
limit these deviations. For three unit translation gradients in metres,
`[0.005, 0.005, 0.005]` requests at most 5 mm per coordinate. Unobservable
directions carry no finite precision estimate. The values assume the graph's
residual noise model and local linearization. Physical accuracy requires
independent calibration and evaluation.

For a Laval development comparison, pass the replay JSONL with task
requirements, original `graph-feedback.json`, and Laval action directory to
`benchmarks/competitors/2026-11-21-public-suite/check_laval_task_errors.py`
using the GTSAM replay interpreter. The checker verifies the published
source pose, compares it to the frame-zero-aligned Vicon reference, and
projects the optimizer's local SE(3) error through each declared gradient.
It reports admitted source keyframes only. Multiple coordinates from the
same trajectory do not provide independent calibration samples.

Add `--geometry-dir DIR` to the graph replay to publish each accepted
keyframe's finite, positive-depth registration inliers with its optimized
pose. Each PLY contains that frame's sparse measurements in camera coordinates
and the matching query record. The attached entity-frame surface refers to the
verified optimizer input digest. Each point has one frame of support.

With the optional vision environment, pass `--laval-action ACTION_DIR` to
join keyframe detections to the same scene as the captured graph poses. The
example checks the decoded RGB, metric depth, eroded tracking mask and
rectified intrinsics against the native tracker input before running Florence.
Use `--locate clock` to include proposals prompted by the word “clock”. For a
unique mask match, the selected region carries the median 3D position of
valid tracker-mask pixels inside its box. Its optical frame and calibration
are the ones used in the replay. The output reports the image candidates
and mask match even when the entity category stays unknown. The example uses
an IoU threshold of 0.5 and requires a 0.1 gap over the next box. These are
development settings. When exporting PLY, the category query uses the same
revision as the machine output.

For a live 3D viewer, pass `--live-ply latest.ply` to the graph replay.
A worker exports a pinned snapshot outside the perception loop and atomically
replaces the file. While it writes, the producer retains at most one pending
snapshot for export. New submissions replace that pending snapshot. At exit,
the replay drains the worker and reports the written and skipped counts and
last exported cursor. Readers can check the cursor in the PLY header against
their machine query. Use `--geometry-dir` when every admitted update is needed.

Add `--reviewer OPERATOR_ID` together with `--laval-action` in a graphical
Matplotlib environment to inspect the RGB evidence beside its rotatable
measured 3D points. Enter the corrected category and reason, then select
**Apply correction** to publish a revision. Closing the window skips the edit.
Double-click an isolated measured point in the 3D panel, enter a reason and
choose **Save picked point** to select a target. Rotate or zoom if multiple
vertices fall within the picking radius. The scene retains one selection,
including the reviewed geometry version, vertex, entity-frame coordinates,
source observations and operator. Query `snapshot.selected_surface_target()`
for its position under the current pose. Pose loss or retirement leaves its
current scene coordinates unknown. A new selection replaces the previous one.
The following JSON output and optional PLY export both use the resulting cursor.
Both clients call `entity_category(entity_id, include_review_history=True)`.
After a camera replaces its view, an associated human correction remains
available while that view is retained. Its evidence records the observation
time, reviewer, correction commit and last cursor where the view was current.
A disagreeing current label yields a conflict. A planner can supply
`required_category="clock"` to `assess_spatial_requirements` to make the
label a task dependency. Revalidating the resulting assessment checks the
associated labels and retained reviews at the new cursor even when the pose
revision stays the same. An unknown or conflicting category leaves the label
condition unresolved. The age limit on this call applies to the pose; category
evidence carries its own observation times. The replay client accepts
`--required-category clock` alongside its task and RGB options.
For current camera evidence
alone, use the default `entity_category(entity_id)` query.

For a reference planning client, pass `--inspect-point X Y Z` (metres in the
entity frame) to the graph replay with a maximum frame lag. By default the
client differentiates the three scene coordinates of that point at each pose
in the optimizer's inverse-pose right tangent. Optional model deviation limits
on these rows are in metres. An explicit task Jacobian overrides those rows. The client checks
freshness, task directions and any required category at the current cursor
before transforming the point into the scene frame. A changed pose invalidates
the old local plan; missing evidence withholds its target. The JSON records the
planned and checked cursors. The returned position is a spatial planning input
for that snapshot. Robot reachability and motion execution belong to the caller.

For active observation selection, supply `--observation-models models.json`
and `--observation-times-ms costs.json`. The second file maps the same IDs
to estimated acquisition times in milliseconds. The reference client picks
the cheapest single candidate predicted to satisfy all task rows and precision
limits, provided the current freshness and category requirements hold. Ties
use the candidate ID. A satisfied task needs no acquisition. Each decision
retains the snapshot cursor and unmet row indices alongside the full forecasts.
The prediction assumes a successful independent measurement at this pose.

With `--reviewer` and `--maximum-frame-lag`, omit explicit task rows and XYZ
to plan for the point picked in the viewer. The planner derives its XYZ task
rows at each new pose and checks the selection commit on every revalidation.
Picking again invalidates earlier plans even when the object pose stayed fixed.

`PYTHONPATH=. python examples/grasp_requirements.py` compares two grasp
contracts on the same pinned cup pose. Each contract asks for a grasp center
and the two independent tilt directions of the cylinder axis. The fixture
leaves rotation about that axis unobserved. A centered body grasp retains
local support while a handle offset by 5 cm has an unsupported lateral
coordinate. Both outputs include the task Jacobian and the source evidence.
The caller supplies the grasp centers and axis. The example evaluates local
pose support; contact mechanics, collision checks and execution remain with
the manipulation planner.

Add `--inspection-radius-m 0.005` to execute a read-only surface inspection
at the checked target. The result reports the nearest measured vertex,
distance in metres, contributing observation IDs, and support within the
requested radius. A stale target or missing local measurement returns unknown.
A historical correction can move surface evidence away from the original
picked point, even if the pose still satisfies its task requirements.

The optional `examples/so101_inspection.py SIM_CONFIG OUTPUT.json` exercises
the execution boundary with SIRA's MuJoCo SO-101 host driver. In an
environment with MuJoCo 3.3.0 and the SIRA host package, set `PYTHONPATH` to the
EvidenceScene root and the SIRA `src` directory. Use the SIRA
`examples/single_cup_coffee_config.json` configuration. The fixture picks
two reconstructed tabletop vertices via the operator selection API, rechecks
the plan on the simulator clock, and dispatches a 7 cm overhead approach to
the simulator only. It verifies a 15 mm end-effector tolerance from robot
state and checks that a stale selection produces no motion command.
The tabletop/world transform is a known fixed fixture prior. The vertex
inputs are scripted. This experiment covers simulated reaching.

---

## 📄 Licensing

**EvidenceScene** is dual-licensed by **Tiwater** (see [`LICENSING.md`](LICENSING.md)):

| License | Intended Use | Terms |
| :--- | :--- | :--- |
| **[GNU AGPL-3.0](LICENSE)** | Universities, research institutions, personal study, and AGPL-3.0 open-source projects | Free to use, modify, and distribute under the copyleft terms of GNU AGPL-3.0 |
| **[Tiwater Commercial License](LICENSING.md)** | Closed-source commercial robots, hardware shipping, proprietary production deployments, OEM/SDK integration, and hosted services | Commercial agreement without AGPL-3.0 source-disclosure obligations — contact [research@tiwater.com](mailto:research@tiwater.com) |

Copyright © 2026 Tiwater.
