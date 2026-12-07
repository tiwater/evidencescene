# Getting Started & Developer Guide (EvidenceScene v4.13.0)

> Looking for copy-pasteable Code-as-Policies (CaP) recipes and return schemas? Start with the [**CaP Quick-Reference Guide (`docs/cap-guide.md`)**](cap-guide.md).

EvidenceScene is a **stateful spatial state service** (**One Spatial State, Two Interfaces**).

Instead of wrapping a camera feed in a stateless frame-diff helper, EvidenceScene maintains a **live, versioned spatial state** (`SceneStore`) with two-level observation/substep cursors that multiple asynchronous clients share concurrently:
- **Producers** push calibrated RGB-D frames, 4D tracking updates, robot held/released events, and operator target selections (`scene.writer`).
- **Planning agents** (such as SIRA) issue strictly read-only, cursor-pinned spatial queries on demand (`scene.queries`).
- **Human 3D viewers** read geometry, surfels, and 2D projections at their own display rate (`scene.viewer`).
- **Reactive subscribers** watch committed revisions and 4D physical events (`scene.watcher`).

One thin client SDK (`evidencescene.client.SceneClient`) works identically in **both deployment modes**:
1. **Embedded mode (`SceneClient.in_process(service)`)**: zero-copy, sub-millisecond in-process execution for simulators, CaP runtimes, and unit tests.
2. **Service daemon mode (`evidencescene serve` + `SceneClient.connect(...)`)**: long-lived HTTP/1.1 + Unix-Socket + SSE service with POSIX shared-memory (`shm`) or raw binary RGB-D transport for multi-process robots.

---

## 1. Quick Start (5 minutes)

Install in a Python 3.10+ environment and run the multi-client example:

```sh
python -m pip install -e ".[dev]"
python examples/v4_stateful_service.py
```

`examples/v4_stateful_service.py` starts a real `SceneHTTPServer`, attaches three separate clients (`camera_driver`, `human_viewer`, and `planning_agent`) to one shared scene, streams live commits via SSE (`scene.watcher.watch`), rejects a stale read via `expected_cursor` -> `RevisionConflict`, and computes a cross-action displacement (`+29.9 mm` along world X).

To also export a revision-tagged PLY point cloud for inspection in MeshLab / CloudCompare:

```sh
python examples/v4_scene_changes.py /tmp/block.ply
```

To run EvidenceScene as a standalone local daemon:

```sh
# TCP HTTP/SSE daemon (POSIX SHM RGB-D automatically enabled on localhost)
evidencescene serve --host 127.0.0.1 --port 8765 --scene-id cell_01 --frame-id world

# Or Unix domain socket daemon
evidencescene serve --unix-socket /tmp/evidencescene.sock --scene-id cell_01

# Check live health & active scenes from another terminal
evidencescene status --url http://127.0.0.1:8765
```

---

## 2. Choose Embedded vs. Service Daemon Mode

| Use case | How to connect | RGB-D transport |
| --- | --- | --- |
| In-process simulator / SIRA / pytest | `service = SceneService(); client = SceneClient.in_process(service)` | Zero-copy in-process NumPy references |
| Same-host multi-process robot (camera driver + viewer + agent) | `evidencescene serve --unix-socket /tmp/es.sock` + `SceneClient.connect("unix:///tmp/es.sock")` (or `http://127.0.0.1:8765`) | Zero-copy POSIX Shared Memory (`application/vnd.evidencescene.frames+shm+json`) |
| Cross-host workstation / remote viewer or planner | `evidencescene serve --host 0.0.0.0 --port 8765` + `SceneClient.connect("http://<host>:8765")` | Raw length-prefixed binary framing (`application/vnd.evidencescene.frames+bin`) |

> **Thin client purity & modular DAG:** Importing `evidencescene.client` or `evidencescene.protocol` (including shared Layer-0 request specs in `evidencescene.protocol.requests`) never imports `cv2`, `scipy`, `torch`, or any server perception module. Both inter-package and intra-package acyclic DAGs plus module line-count guardrails across `protocol/`, `volumetric/`, `spatial_relations/`, `affordance/`, and `spatial_runtime/` are statically enforced by `tools/check_arch.py`.

---

## 3. Working with the Four Service Planes

Every live scene handle (`scene = client.open_scene("cell_01", frame_id="world", if_exists="attach")`) exposes four orthogonal planes:

### Plane 1: Write (`scene.writer`) — Producers, Robot State & Operator Edits

Supply synchronized calibrated RGB-D frames via `CalibratedRGBDFrame` (aligned `rgb_u8` `H×W×3`, metric optical-axis `depth_m` `H×W` float meters, `intrinsics_3x3`, `world_from_camera_4x4` in OpenCV X-right / Y-down / Z-forward axes into Z-up world frame, optional OpenCV Brown-Conrady `distortion_coeffs`, `valid_mask`, `exclude_mask`, and clock-tagged `sensor_clock_id` + `observation_ns`):

```python
from evidencescene import CalibratedRGBDFrame, SceneClient, SceneService

service = SceneService()
client = SceneClient.in_process(service)
scene = client.open_scene("cell_01", frame_id="world", if_exists="attach")

frame = CalibratedRGBDFrame(
    camera_id="overhead",
    rgb_u8=rgb,
    depth_m=depth_m,
    intrinsics_3x3=K,
    world_from_camera_4x4=T_world_from_cam,
    sensor_clock_id="camera",
    observation_ns=capture_ns,
)
before = scene.writer.ingest_frames(
    [frame],
    enable_entity_graph=True,
    enable_clearance_field=True,
    enable_tracking=True,
    transaction_id="capture-001",  # Optional idempotency key for network retries
)
```

Other Write-plane operations on the same shared scene:
- `scene.writer.ingest_frames(frames, ...)` — atomic multi-view ingestion updating wide-room adaptive surfels (with per-stage `ingest_timing_ms` telemetry), volumetric entity graph (`entity_graph_mode="auto"|"mask_free"|"mask_assisted"|"hybrid"`, bounded auto-entity LRU eviction across `ingest_frames` / `track_step` / `track_step_fast`, zone-tagged unmasked residuals, vectorized 48-capsule `robot_link_capsules_world` self-exclusion in ~0.7 ms, oblique scanline bridging, and honest `monocular_2d_table_contacts` fallback), and 3D clearance field (with $O(N)$ isolated-voxel stereo denoising).
- `scene.writer.track_step(...)` / `scene.writer.track_step_fast(...)` — 30 Hz 4D ROI tracking + intruder / mid-flight-drop / post-release-roll events (`track_step_fast` commits `cursor_kind="ephemeral_substep"` with an O(1) `last_full_observation_cursor` back-pointer so depth/clearance queries stay aligned with zero skew).
- `scene.writer.merge_region_observation(region_id, frames, ...)` — fuses close-up wrist RGB-D or overhead RGB-only observations into persistent multi-station receptacle interior memory (`clear_region_observation` resets). Before sliding-window RGB-D byte eviction, lightweight 5 mm region baselines are archived automatically so long-horizon relocation/ROI comparisons remain available (or fail closed with `decision="unknown"` / `reason="before_cursor_evicted"`).
- `scene.writer.select_surface_target(...)` — provenance-tagged human operator 3D target selection.
- `scene.writer.bind_entity(...)` — binds a semantic entity ID using depth-consistent foreground patch colors and atomically promotes any matching anonymous Pillar 1 `obj_*` cluster to the same ID; `register_region(...)` / `register_receptacle(..., mask_bool_hw=..., union_with_bounds=False)` (with sparse-stereo calibrated mask ray-plane fusion, circular footprint preservation without square-corner inflation, and recessed cavity height support) / `register_prismatic_fixture(...)` / `register_revolute_fixture(...)` / `reanchor_revolute_fixture(...)` persist regions & articulation baselines in `SceneStore` (bare `reset()` clears them; base-move / VO epoch resets transform fixtures rigidly via SE(3)).
- `scene.writer.mark_entity_held(..., effector_pose_se3=...)` — records held state and persists the tool-local OBB for automatic `swept_clearance(..., held_obb="auto")` lever-arm protection; plus `mark_entity_released(...)`, `mark_entity_relocated(..., verify=True)`, `publish_entity_lifecycle(...)`, `register_affordance_anchor(...)`.
- `scene.pin_cursor(cursor, label=...)` / `scene.unpin_cursor(cursor)` — pins up to `max_pinned_cursors` milestone revisions (default `8`) against snapshot, RGB-D, and clearance-field sliding-window eviction for long-horizon tasks.
- Use `PlaneHint.horizontal(height_z_m)` (or `{"height_z_m": z}`) to specify a horizontal tabletop without manual sign negation; `CalibratedRGBDFrame` enforces keyword-only `depth_m` / `rgb_u8` / `intrinsics_3x3` / `world_from_camera_4x4` so argument swaps fail fast.

### Plane 2: Query (`scene.queries`) — Read-Only, Cursor-Pinned Spatial Verdicts

All Query-plane methods are **strictly read-only and lock-free** (they never mutate `SceneStore` or bump `cursor.revision`) and return a normalized response envelope (`cursor`, `decision`, `reason`, `contract_version`, `protocol_version`):

| Spatial Question | Method on `scene.queries` |
| --- | --- |
| Calibrated 2D pixel → 3D world point + PCA surface normal | `query_pixels(queries=[{"camera_id", "u", "v", "patch_radius_px"}], cursor=...)` (exact calibrated ray + depth-inlier PCA normal + honest `validity`: `valid` / `invalid_depth` / `out_of_bounds` / `excluded_mask` / `camera_not_found`) |
| Current/historical 3D entities, support & containment | `entity_states(at_cursor=... \| expected_cursor=...)` (exact 3D mask-hint vs. unhinted cluster deduplication retires shadow `obj_N` / `res_XXXX` ghosts) |
| Ground-truth-free Schur-gated RGB-D visual odometry alignment | `align_vo_frame(frame, at_cursor=... \| expected_cursor=...)` (auto-refreshes static reference on cursor advance for mobile wide-baseline moves; strict rank-6 abstention on blank walls) |
| What physically changed across an action (`before -> after`)? | `scene_delta(before_cursor, after_cursor)` |
| Did a millimeter-scale 3D ROI change (background-immune + signed height/direction)? | `local_roi_change(center, radius_m, before_cursor=..., after_cursor=...)` (`metrics.signed_height_delta_m`, `metrics.volume_change_direction`) |
| Is a 3D swept tool + held-object trajectory clear, blocked, or unknown? | `swept_clearance(waypoints, tool_capsule, held_obb="auto" \| obb, exclude_support_plane_m=..., robot_link_capsules_world=..., use_merged_region_memory=True, exclude_goal_radius_m=0.0, exclude_target_xyz_m=...)` (bounds stale `mark_entity_held` OBB offsets, preserves `R_eff` on 3D position-only waypoints, reports `collision_phase` `"transit"` vs `"terminal_target"` + `distance_to_goal_m`, and denoises isolated stereo spikes) |
| Is the pre-grasp tool tip free or occupied / did a lift evacuate the site? | `tool_tip_clearance(...)` and `lift_evacuation(...)` |
| Measure thin 1–15 mm rod/rim/bore/slot/ledge & verify mating alignment | `bimodal_foreground(...)` (`foreground_centroid_xyz_m`, `foreground_top_z_m`, core-aware outer wrist-mask tolerance), `precision_feature(...)` (auto-fallback on unknown `expected_kind`), `mating_alignment(..., female_feature_or_roi=feature \| [center, r] \| {"roi_center_xyz_m", "radius_m"})` |
| Cross-check a robot contact receipt against measured geometry | `verify_contact(contact, surface_tol_m=0.022, free_margin_m=0.028, ...)` |
| 3D structural affordances (`best_proposal`), 6-DoF `rim_pinch` & reach-aware grasps | `entity_affordances(..., entity_mask_by_camera=..., mask_hints=...)` (canonicalized intents, standing-object 2D mask parallax cone validation, `<=6 mm` Path 1 self-rim collar isolation, 16-sector hollow `rim_pinch`, reach-limited Stage A `vertical_proximal` + Stage B `tilted_approach` 3D finger-pad checks, deterministic `GraspRejectionTracker` lattice, actionable `ReobservationHint` on missing geometry) |
| Tiered drop slots, relocation, receptacle stability & RGB XY refinement | `propose_drop_slots(...)` (exact 2D Minkowski oriented footprint wall & obstacle SDF, `item_yaw_rad` / `recommended_yaw_rad`, `slot_tier` + reach circles/bounds), `verify_relocation(...)` (uses archived 5 mm baselines or fails closed `before_cursor_evicted`), `verify_receptacle_stability(...)`, `refine_entity_xy_from_overhead_rgb(...)` |
| Containment, grasp retention & articulation | `region_containment(...)`, `grasp_retention(...)`, `prismatic_articulation(...)`, `revolute_articulation(...)` (hinge-aligned Z-band slab for 75–100° edge-on doors + 3D plane-normal SVD + VO SE(3) persistence) |
| Task-conditioned observability & revision-aware plan revalidation | `assess_spatial_requirements(...)`, `revalidate_spatial_requirements(...)`, `evaluate_viewpoints(...)` |

### Plane 3: View (`scene.viewer`) — Human 3D Visualization & Picking

```python
with SceneClient.connect("http://127.0.0.1:8765") as ui_client:
    v_scene = ui_client.get_scene("cell_01")
    cloud = v_scene.viewer.surfels()
    paired = v_scene.queries.entity_states(expected_cursor=cloud["cursor"])
    overlay = v_scene.viewer.project_active_entities("overhead", at_cursor=cloud["cursor"])
```

The viewer reads at its own frame rate and sends operator selections back through `scene.writer.select_surface_target(..., expected_cursor=cloud["cursor"])`.

### Plane 4: Watch (`scene.watcher`) — Live Revisions & 4D Physical Events

```python
with SceneClient.connect("http://127.0.0.1:8765") as agent_client:
    a_scene = agent_client.get_scene("cell_01")
    for batch in a_scene.watcher.watch(from_cursor=a_scene.cursor, timeout_s=10.0):
        if batch.resnapshot_required:
            snap = a_scene.queries.snapshot()
        else:
            print("Committed:", batch.cursor, "changes:", len(batch.changes), "4D events:", batch.dynamic_events)
```

Over HTTP/Unix sockets, `watch(...)` streams Server-Sent Events (`GET /v1/scenes/{id}/watch`), and `wait_for_changes(...)` supports long-polling (`GET /v1/scenes/{id}/changes?epoch=E&revision=R&wait_s=5`).

---

## 4. Consistency, Eviction & Epistemic Guarantees

1. **Three explicit read modes**:
   - **Latest** (default): evaluates against committed HEAD and returns the answering `cursor`.
   - **Historical (`at_cursor=cursor`)**: evaluates against retained past snapshot & retained RGB-D/clearance data. If history was evicted or the scene was reset, fails closed with `RevisionConflict` (HTTP `409`).
   - **Optimistic HEAD assertion (`expected_cursor=cursor`)**: fails with `RevisionConflict` carrying the live `cursor` if any producer or operator advanced the scene.
2. **Write idempotency (`transaction_id`)**: Retrying a command with the same `transaction_id` and identical parameters returns the original cached receipt; reusing the same `transaction_id` with different parameters raises `RevisionConflict`.
3. **Epistemic honesty**: Unobserved or occluded regions return `unknown` / `occluded_unknown` — never silently treated as `clear` or `disappeared_observed_free`. Mask-free entity IDs are strictly monotonic per scene epoch.
4. **Backward compatibility**: Direct in-process `EvidenceSceneRuntime`, `SpatialRelationEvaluator`, and `AffordanceAnalyzer` remain supported; `SceneService.get_runtime(scene_id)` provides direct access during incremental host migration.

---

## 5. Optional Front-End Perception Adapters (`evidencescene.perception`)

Core `evidencescene` has **zero neural-network dependencies**. When upstream pipelines need denser stereo depth on low-texture surfaces or single-pass open-vocabulary masks without a two-stage `Grounding DINO -> SAM 2` cascade, `evidencescene.perception` provides lazy-loaded optional adapters:

### 5.1 C-Fast-FoundationStereo ONNX + Fail-Closed `valid_mask` (`evidencescene[stereo]`)

Uses NVIDIA's commercially licensed `nvidia/C-Fast-FoundationStereo` dynamic-H×W ONNX export (`onnxruntime-gpu`, zero research-only PyTorch source dependency) with exact ImageNet normalization and fail-closed `valid_mask` gating (`remove_invisible` + batched `B=2` Left-Right consistency + disparity-gradient flying-pixel filtering):

```python
from evidencescene.perception import FastFoundationStereoEstimator

stereo = FastFoundationStereoEstimator(check_lr_consistency=True)
frame, depth_res = stereo.to_calibrated_frame(
    left_rgb_or_ir,
    right_rgb_or_ir,
    camera_id="stereo_head",
    intrinsics_3x3=K,
    baseline_m=0.06,
    world_from_camera_4x4=T_world_from_cam,
    observation_ns=capture_ns,
)
# `frame.valid_mask` masks out ~98–99% of binocularly occluded pixels so ES stays fail-closed!
scene.writer.ingest_frames([frame], enable_entity_graph=True)
```

### 5.2 SAM 3 Promptable Concept Segmentation & O(1)-VRAM Video Tracking (`evidencescene[sam3]`)

Wraps Hugging Face `transformers >= 5.0` (`facebook/sam3`, gated HF repo under Meta's SAM License):

```python
from evidencescene.perception import SAM3ConceptSegmenter, SAM3VideoMaskTracker
from evidencescene.primitives import SAM2ObservationSession

# 1. Single-pass open-vocabulary text -> crisp mask for ES affordances / receptacles
seg = SAM3ConceptSegmenter(local_files_only=True)
res = seg.segment_text(rgb_u8, "brown cardboard box", threshold=0.35)
aff = scene.queries.entity_affordances(
    "box_0",
    entity_mask_by_camera=res.to_entity_mask_by_camera("stereo_head"),
)

# 2. O(1)-VRAM streaming video tracker drop-in compatible with SAM2ObservationSession
tracker = SAM3VideoMaskTracker(local_files_only=True, keep_non_cond_frames=16)
sam_session = SAM2ObservationSession(tracker, maximum_frames=None)
```

Single-image CLI exploration also supports `--backend sam3` directly:

```sh
evidencescene-explore frame.png --backend sam3 --locate "white bleach bottle" \
  --depth-npz depth.npz --camera camera.json
```

See the RTX 4090 D A/B receipt in [`benchmarks/receipts/v4/sam3-fast-stereo-ab.json`](../benchmarks/receipts/v4/sam3-fast-stereo-ab.json) and reproducible runner [`benchmarks/exp_sam3_and_fast_stereo_ab.py`](../benchmarks/exp_sam3_and_fast_stereo_ab.py).

---

## 6. Architecture & Reference Links

- [CaP Quick-Reference & Recipes](cap-guide.md)
- [Stateful Service Architecture Specification](architecture/evidencescene-service-architecture.md)
- [Measured Surfaces Guide](measured-surfaces.md)
- [Multi-Client Stateful Service Example](../examples/v4_stateful_service.py)
- [Stateful Service & Wire Protocol Test Suite](../tests/test_service_and_protocol.py)
