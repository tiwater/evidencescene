# Python SDK Quickstart & Recipes for EvidenceScene (v0.13.0)

**EvidenceScene** is a **pure-physics, shared stateful 4D spatial state engine** for robot stacks—equally usable from **TAMP / MoveIt planners**, **ROS 2 nodes**, **VLA / RL controllers**, **teleoperation HUDs**, and **Code-as-Policies (CaP)** Python scripts. It fuses calibrated multi-camera RGB-D streams (+ optional 2D masks and first-class geometric robot state) into **millimeter-accurate, revision-pinned, fail-closed 3D verdicts** in single-digit milliseconds on CPU—with **zero core neural dependencies**, **zero URDF/IK coupling**, and **zero unobserved-space fabrication**.

---

## Why Call EvidenceScene Instead of Rolling Ad-Hoc Depth Heuristics

| Manipulation Step | Fragile Ad-Hoc Depth / BBox Hack | EvidenceScene 1-Call Equivalent | Verified CPU p50 (Ryzen 9 9950X) |
| :--- | :--- | :--- | ---: |
| **Pixel → 3D point + normal** | Single-pixel `depth[v, u]` hits holes, edges, or robot arm; no normal | `scene.queries.query_pixels([PixelQueryItem(...)])` — inlier-filtered ray + camera-oriented PCA normal + `entity_id` + `height_above_support_m` | **0.40 ms** (8 pts) |
| **Zoomed ROI inspection** | Uncalibrated image crops lose intrinsics & entity mapping | `scene.queries.observe_roi(...)` / `scene.viewer.observe_roi(...)` — clamped bbox, exact `crop_intrinsics_3x3`, depth quantiles, `entities_in_roi`, optional PNG | **< 1.0 ms** |
| **3D entity list + masks** | Ad-hoc connected components duplicate masked objects as `obj_N` ghosts | `scene.writer.ingest_frames(..., config=IngestConfig(...), robot_state=RobotState(...), mask_hints=...)` (`auto`→`hybrid`) — atomic robot+scene commit, exact 3D dedup | **20.7 ms** (2×320×240, P1+P2+P4) |
| **6-DoF contacts / push / bimanual** | Top-down centroid plunge hits table, bowl rim, or neighbor | `scene.queries.propose_contacts(eid, contact_mode="auto"\|"antipodal"\|"rim_pinch"\|"handle_wrap"\|"normal_press"\|"planar_push", keep_upright=..., max_tilt_rad=...)` | **12.1 ms** |
| **Drop / packing slot** | Heuristic box center clips walls or collides with packed items | `scene.queries.propose_drop_slots("tray", item="mug")` — auto-resolves held item & robot reach, 2D Minkowski wall & obstacle SDF, optimal yaw | **11.4 ms** (40×28 cm + stack) |
| **3D swept & whole-arm clearance** | Straight-line motion hits shelves, doors, or swings elbow/carried item into obstacles | `scene.queries.check_clearance(waypoints)` or `check_clearance(SweptPathQuery\|CorridorQuery\|ToolTipQuery\|WholeArmTrajectoryQuery)` — tri-state `clear`/`blocked`/`unknown` | **0.20 ms** |
| **Door / drawer angle** | 2D edge heuristic breaks on edge-on 85° doors or arm occlusion | `scene.queries.query_articulation(fid, kind="auto", hinge_xyz_m=..., axis_xyz=..., before_cursor=...)` — read-only stateless OR registered 3D tracking | **4.4 ms** |
| **Post-action verification** | Pixel diff confuses occlusion with object removal | `scene.queries.changes(before_cur, after_cur)` / `scene.queries.verify(RelocationCheck\|StabilityCheck\|ContainmentCheck\|GraspRetentionCheck\|SeparationCheck\|LiftEvacuationCheck\|ContactCheck\|SurfaceContinuityCheck)` | **0.15 – 4.2 ms** |

---

## Core Contract: First-Class Geometric Robot, Typed Specs & Frozen Receipts

EvidenceScene models operating robot(s) as **first-class MVCC geometric citizens** (`RobotSpec` static hardware geometry + `RobotState` dynamic world link capsules, base pose, effector poses, and held entities) using **pure Cartesian geometry only** (zero URDF/MJCF/IK inside ES):

```python
from evidencescene import (
    CalibratedRGBDFrame, Capsule3D, DropSlotQueryParams, EffectorSpec, EffectorState,
    EntityMaskHint2D, HoldEntity, IngestConfig, PixelQueryItem, PlaneHint,
    ReceptacleSpec, ReleaseEntity, RelocationCheck, RevoluteFixtureSpec,
    RobotSpec, RobotState, SceneClient, SceneService, StabilityCheck,
    SweptPathQuery, WholeArmTrajectoryQuery,
)

# Register static robot morphology once on open_scene (or via scene.writer.upsert_robot)
robot = RobotSpec(
    robot_id="default",
    effectors={
        "default": EffectorSpec(
            tool_capsules_local=(Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.08), radius_m=0.020),),
            max_jaw_width_m=0.085,
            open_jaw_span_m=0.080,
            reachable_radius_m=0.75,
            preferred_reach_range_m=(0.25, 0.62),
        )
    },
)

# Embedded zero-copy (in-process) — OR SceneClient.connect("http://127.0.0.1:8765") for daemon mode
client = SceneClient.in_process(SceneService())
scene = client.open_scene("workspace", frame_id="world", robot=robot, if_exists="attach")
```

Every `scene.writer`, `scene.queries`, and `scene.viewer` method returns a **pure, immutable frozen Receipt dataclass** exposing:
- `receipt.cursor: SceneCursor` — ONE canonical MVCC cursor (`scene_id`, `epoch`, `revision`)
- `receipt.status: str` — ONE canonical verdict/status string (e.g. `"ok"`, `"ready"`, `"clear"`, `"blocked"`, `"unknown"`, `"verified"`, `"stable"`, `"open"`, `"closed"`)
- `receipt.to_dict() -> dict[str, Any]` — clean JSON-serializable serialization whenever a downstream protocol needs plain dicts
- `receipt.reobservation_hint` — actionable viewpoint recommendation whenever `status == "unknown"`

---

## The 7 Canonical Python SDK Recipes

### 1. Ingest Synchronized RGB-D + Atomic Frame-Synced `RobotState` & 2D Masks

Supplying `robot_state` to `ingest_frames` (or `track_step`) commits the synchronized robot link capsules, base pose, effector poses, and held-entity bindings in the **exact same MVCC `revision + 1`**. When omitted on a subsequent tick, the prior `robot_states` carry forward automatically; high-rate frameless proprioception updates flow via `scene.writer.update_robot(RobotState(...))`.

```python
frame = CalibratedRGBDFrame(
    camera_id="overhead",
    rgb_u8=rgb_hw3,                       # uint8 (H, W, 3)
    depth_m=depth_hw_m,                   # float32/float64 optical-axis meters (H, W)
    intrinsics_3x3=K_3x3,                 # calibrated pinhole intrinsics
    world_from_camera_4x4=T_world_cam,    # 4x4 SE(3), OpenCV (+X right, +Y down, +Z forward) -> Z-up world
    valid_mask=valid_hw,                  # optional bool (H, W): False = stereo occlusion / dropout
    exclude_mask=robot_mask_hw,           # optional bool (H, W): True = robot pixels
    sensor_clock_id="sim_clock",
    observation_ns=timestamp_ns,
)

ing = scene.writer.ingest_frames(
    [frame],
    config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, enable_tracking=True),
    robot_state=RobotState(
        base_pose_xyyaw=(robot_x, robot_y, robot_yaw),
        link_capsules_world=arm_capsules,
        effectors={"default": EffectorState(pose_se3=T_world_eef, jaw_width_m=0.08)},
    ),
    plane_hint=PlaneHint.horizontal(table_z_m),
    mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=item_mask, entity_id_hint="mug")],
)
cur = ing.cursor
ents = scene.queries.entities(expected_cursor=cur)
states = ents.entity_states_3d            # 3D OBBs, projected bboxes, top-level "label_ambiguity"
lifecycles = ents.entity_lifecycles       # multi-station lifecycles
tracks = ents.entity_tracks               # 4D trajectory tracks
support_z = ents.support_plane_z_m
ambiguous = ents.ambiguous_entity_ids     # inspect with observe_roi if non-empty
```

### 2. Backproject 2D Pixels (`query_pixels`) & Inspect Zoomed ROIs (`observe_roi`)

Use `query_pixels` whenever a detector or operator supplies `(camera_id, u, v)` image targets, and `observe_roi` to inspect a clamped pixel region with exact crop intrinsics, depth quantiles, and overlapping 3D entities.

```python
px = scene.queries.query_pixels(
    [
        PixelQueryItem(camera_id="overhead", u=312, v=204, patch_radius_px=2),
        PixelQueryItem(camera_id="wrist",    u=140, v=96,  patch_radius_px=3),
    ],
    at_cursor=cur,
)
for item in px.results:
    if item["validity"] == "valid":
        xyz = item["world_xyz_m"]               # [x, y, z] in world meters along exact calibrated ray
        normal = item["normal_xyz"]             # [nx, ny, nz] camera-oriented PCA surface normal (or None)
        eid = item["entity_id"]                 # enclosing tracked 3D entity ID (or None)
        h_sup = item["height_above_support_m"]  # height above support plane in meters (or None)
    else:
        # Honest fail-closed status: "invalid_depth" | "out_of_bounds" | "excluded_mask" | "camera_not_found"
        pass

roi = scene.queries.observe_roi("overhead", bbox_px=[120, 80, 260, 220], zoom=2.0, at_cursor=cur)
# roi.crop_intrinsics_3x3, roi.valid_depth_fraction, roi.depth_quantiles_m, roi.entities_in_roi
# Use scene.viewer.observe_roi(...) for an embedded base64 PNG crop (roi.rgb_png_b64).
```

### 3. Synthesize Ranked Top-K 6-DoF Contact Candidates (Batch-IK Ready)

`propose_contacts` automatically reads the registered MVCC `RobotSpec` + `RobotState` (jaw dimensions, soft reach range, and arm capsules) at `at_cursor`, accepts **pure geometric `contact_mode`** values plus **per-query physical constraints** (`keep_upright=True`, `max_tilt_rad=0.35`), and emits ranked diverse Top-K candidates (`max_candidates=8`) for downstream URDF/IK filtering:

```python
contacts = scene.queries.propose_contacts(
    "mug",
    contact_mode="auto",                     # "auto" | "antipodal" | "rim_pinch" | "handle_wrap" | "normal_press" | "planar_push"
    keep_upright=True,                       # per-query physical constraint (NOT baked into static RobotSpec!)
    max_tilt_rad=0.35,                       # optional approach tilt cap in radians
    max_candidates=8,                        # diverse Top-K candidates for downstream batch-IK filtering
    expected_cursor=cur,
)
if contacts.status == "ready" and contacts.best_candidate is not None:
    p = contacts.best_candidate
    grasp_xyz = p["grasp_xyz_m"]
    pregrasp_xyz = p["pregrasp_xyz_m"]
    approach_axis = p["approach_axis_xyz"]   # unit 3D approach direction (+Z column of grasp_pose_4x4)
    jaw_axis = p["jaw_axis_xyz"]             # unit 3D jaw-closing axis (+X column of grasp_pose_4x4)
    jaw_open_m = p["required_jaw_width_m"]
elif contacts.status == "unknown" and contacts.reobservation_hint:
    # Move active camera to contacts.reobservation_hint["recommended_viewpoint_xyz_m"] before retrying
    pass
```

### 4. Propose Exact 2D Minkowski Drop Slots (1–2 Arg Ergonomics)

When the robot is registered and holding an item, `propose_drop_slots("tray")` automatically resolves the held entity footprint, robot reach envelope, and arm link capsules! You can also pass `item="mug"` or `item=(0.14, 0.05)` directly, plus an optional `DropSlotQueryParams` for stacking/packing/directional free-space options:

```python
# Optional write-plane registration (recommended for persistent multi-step cavity memory):
scene.writer.upsert_receptacle(
    ReceptacleSpec(
        receptacle_id="tray",
        mode="tray",                         # "container" | "surface" | "tray" / "auto"
        camera_id="overhead",
        union_with_bounds=False,             # preserves circular/curved footprint without square inflation
    ),
    mask_bool_hw=tray_mask,                  # optional exact 2D mask (or set bounds_xy_m on ReceptacleSpec)
)

# 1–2 arg ergonomics (auto-uses registered RobotSpec reach & held item if item is omitted!):
ds = scene.queries.propose_drop_slots(
    "tray",
    item=(0.14, 0.05),                       # OR item="mug", OR omit when holding an entity!
    spec=DropSlotQueryParams(packing_mode="auto", allow_stable_stacking=False),
)
if ds.status == "ok" and ds.best_slot is not None:
    slot = ds.best_slot
    drop_xyz = slot["drop_xyz_m"]
    release_z = slot["release_z_m"]
    support_z = slot["support_surface_z_m"]
    place_yaw = slot["recommended_yaw_rad"]
    tier = slot["slot_tier"]                 # "bare_surface" | "tight_bare_fallback" | "stacked_fallback"
```

### 5. Certify 3D Swept Effector & Whole-Arm Trajectory Clearance

After grasping, call `scene.writer.update_entity("mug", HoldEntity(effector_pose_se3=T_world_eef))` (or set `held_entity_id="mug"` in `update_robot` — both stay atomically synced in `SceneStore`!). Then `check_clearance` accepts bare `waypoints`, `SweptPathQuery`, `CorridorQuery`, `ToolTipQuery`, or `WholeArmTrajectoryQuery`:

```python
scene.writer.update_entity("mug", HoldEntity(effector_pose_se3=T_world_eef))

# 1-arg ergonomics: auto-resolves RobotSpec tool_capsules_local, held_obb="auto", & live arm capsules!
clr = scene.queries.check_clearance([eef_start_xyz, transit_via_xyz, drop_approach_xyz])

# Or explicit SweptPathQuery options (support-plane & terminal goal-radius exclusion):
clr = scene.queries.check_clearance(
    SweptPathQuery(
        waypoints=(eef_start_xyz, transit_via_xyz, drop_approach_xyz),
        exclude_support_plane_m=0.020,
        exclude_goal_radius_m=0.035,
        safety_margin_m=0.008,
    )
)

# Or whole-arm swept clearance over a sequence of FK world-frame link-capsule frames:
arm_clr = scene.queries.check_clearance(
    WholeArmTrajectoryQuery(link_capsule_frames=fk_capsule_frames_along_q_traj)
)
if clr.status == "clear" and arm_clr.status == "clear":
    pass  # Safe to execute trajectory
elif clr.status == "blocked":
    # Inspect clr.collision_phase ("transit" | "terminal_target"), clr.first_blocking_xyz_m, clr.blocking_entity_id
    pass
else:
    # status == "unknown": blind pocket along path — reobserve clr.reobservation_hint!
    pass
```

### 6. Track Articulated Fixtures (Doors / Drawers) & Verify Action Outcomes

```python
# Unified read-only articulation query (works statelessly from entity_states_3d + before_cursor OR registered fixtures):
art = scene.queries.query_articulation(
    "cabinet_door",
    kind="auto",                             # "auto" | "revolute" | "prismatic"
    hinge_xyz_m=hinge_xyz,
    axis_xyz=(0.0, 0.0, 1.0),
    before_cursor=before_cur,
)
# art.kind, art.status, art.state, art.opening_angle_rad, art.opening_m, art.contact_xyz_m, art.pull_direction_xyz

# Optional write-plane fixture registration for viewpoint-invariant Z-slab tracking across long horizons:
scene.writer.upsert_fixture(
    RevoluteFixtureSpec(
        fixture_id="cabinet_door", camera_id="front", pixel_uv=(u, v), hinge_xyz_m=hinge_xyz, hinge_axis="z"
    )
)
door = scene.queries.query_articulation("cabinet_door")

# Pre/post physical verification (unified `changes` and typed `verify(...)` — zero string-switched kwargs!)
delta = scene.queries.changes(before_cur, after_cur)
reloc = scene.queries.verify(RelocationCheck(entity_id="mug", region_id="tray", before_cursor=before_cur))
stab  = scene.queries.verify(StabilityCheck(region_id="tray"))
# Check reloc.passed / reloc.status / reloc.details and stab.passed / stab.status / stab.details
```

### 7. Respect Epistemic `unknown` & Optimistic Concurrency (`RevisionConflict`)

1. **Never treat `status == "unknown"` as `"clear"` or `"verified"`.** Follow `receipt.reobservation_hint["recommended_viewpoint_xyz_m"]` or move the wrist camera to observe the occluded pocket.
2. **Pin long-horizon baselines** (`scene.pin_cursor(start_cur, label="episode_start")`) so sliding-window RGB-D retention never evicts your `before_cursor` during multi-step tasks.
3. **Read at exact revisions**: pass `expected_cursor=cur` to fail fast on stale reads (`RevisionConflict`), or `at_cursor=past_cur` to query a retained historical revision (including historical `robot_states`!) without mutating HEAD.

---

## Common Parameter Pitfalls (Quick Checklist)

| Common Mistake | Correct EvidenceScene v0.13.0 Usage |
| :--- | :--- |
| `SceneClient.remote(url)` or `client.create_scene(id)` | `SceneClient.connect(url)` and `client.open_scene(scene_id, frame_id="world", robot=RobotSpec(...))` |
| `EntityMaskHint2D(camera_id=..., mask=...)` | `EntityMaskHint2D(camera_id=..., mask_bool_hw=mask_hw, entity_id_hint="...")` |
| Passing NLP verbs like `intent="pour"` or putting `keep_upright` on `GripperSpec` | Pass pure geometric `contact_mode="auto"\|"antipodal"\|"rim_pinch"\|"handle_wrap"\|"normal_press"\|"planar_push"` + `keep_upright=True, max_tilt_rad=...` directly on `propose_contacts(...)` |
| Indexing a receipt as a dict (`res["cursor"]` or `res["decision"]`) | Access typed attributes directly (`res.cursor`, `res.status`) or serialize explicitly via `res.to_dict()` |
| Passing OpenCV pose into `CalibratedCameraObservation` without convention | Always prefer `CalibratedRGBDFrame(...)` (always OpenCV), or explicitly set `camera_convention="opencv"` on `CalibratedCameraObservation` |
| Forgetting to release a carried entity after placing | Call `scene.writer.update_entity(eid, ReleaseEntity(release_xyz_m=drop_xyz))` (or set `held_entity_id=None` in `update_robot`) so subsequent `check_clearance` stops sweeping the placed object |
