# Code-as-Policies (CaP) Guide for EvidenceScene (v4.12.0)

**EvidenceScene** is the **Plane-2 pure-physics Spatial State Engine** for Code-as-Policies (CaP) robot agents. It converts raw calibrated multi-camera RGB-D (+ optional 2D masks and robot link capsules) into **millimeter-accurate, revision-pinned, fail-closed 3D verdicts** in single-digit milliseconds on CPU—with **zero neural dependencies** in core and **zero unobserved-space fabrication**.

---

## Why Generated CaP Code Should Always Call EvidenceScene (Not Roll Raw Depth Hacks)

| Manipulation Step | Fragile DIY Depth / BBox Hack | EvidenceScene 1-Call Equivalent | Verified CPU p50 (Ryzen 9 9950X) |
| :--- | :--- | :--- | ---: |
| **Pixel → 3D point + normal** | Single-pixel `depth[v, u]` hits holes, edges, or robot arm; no normal | `scene.queries.query_pixels(...)` — inlier-filtered ray + camera-oriented PCA normal + honest `validity` | **0.40 ms** (8 pts) |
| **3D entity list + masks** | Ad-hoc connected components duplicate masked objects as `obj_N` ghosts | `scene.writer.ingest_frames(..., mask_hints=..., entity_graph_mode="hybrid")` — exact 3D dedup & support/containment graph | **20.7 ms** (2×320×240, P1+P2+P4) |
| **6-DoF grasp synthesis** | Top-down centroid plunge hits table, bowl rim, or neighbor | `scene.queries.entity_affordances(eid, intent="pick", ...)` — 6-DoF `rim_pinch`, standing parallax, reach Stage A/B, jaw & neighbor checks | **12.1 ms** |
| **Drop / packing slot** | Heuristic box center clips walls or collides with packed items | `scene.queries.propose_drop_slots(rid, item_footprint_xy_m=(dx, dy), ...)` — exact 2D Minkowski wall & obstacle SDF + optimal placement yaw | **11.4 ms** (40×28 cm + stack) |
| **3D swept path check** | Straight-line motion hits shelves, doors, or swings carried item into obstacles | `scene.queries.swept_clearance(waypoints, tool_capsule, held_obb="auto")` — tri-state `clear`/`blocked`/`unknown` + `collision_phase` | **0.20 ms** |
| **Door / drawer angle** | 2D edge heuristic breaks on edge-on 85° doors or arm occlusion | `scene.queries.revolute_articulation(fid)` / `prismatic_articulation(fid)` — Z-band slab + 3D plane-normal SVD + bimodal fail-closed | **4.4 ms** |
| **Did the action work?** | Pixel diff confuses occlusion with object removal | `scene.queries.scene_delta(before_cur, after_cur)` / `verify_relocation(...)` / `verify_receptacle_stability(...)` | **0.15 – 4.2 ms** |

---

## Core Contract: One Scene Handle, Two Planes for CaP

```python
from evidencescene import CalibratedRGBDFrame, PlaneHint, SceneClient, SceneService
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D

# Embedded zero-copy (in-process) — OR SceneClient.connect("http://127.0.0.1:8765") for daemon mode
client = SceneClient.in_process(SceneService())
scene = client.open_scene("workspace", frame_id="world", if_exists="attach")
```

Every query returns a plain JSON-serializable `dict` with **`cursor`**, **`decision`**, **`reason`**, and (whenever `decision == "unknown"`) an actionable **`reobservation_hint`**.

---

## The 7 Canonical CaP Recipes

### 1. Ingest Synchronized RGB-D + Optional 2D Masks & Robot Capsules

Use `entity_graph_mode="hybrid"` whenever you have optional VLM/SAM 3 masks: accepted masked entities automatically deduplicate overlapping anonymous `obj_N` / `res_XXXX` clusters in 3D (retiring prior shadow ghosts cleanly), while genuinely unmasked objects still surface as `res_XXXX`.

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
    plane_hint=PlaneHint.horizontal(table_z_m),
    mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=carrot_mask, entity_id_hint="carrot")],
    entity_graph_mode="hybrid",
    robot_link_capsules_world=arm_capsules,   # strips unmasked arm/hand points from all pillars
    enable_entity_graph=True,
    enable_clearance_field=True,
    enable_tracking=True,
)
cur = ing["cursor"]
entities = scene.queries.entity_states(expected_cursor=cur)["entity_states_3d"]
```

### 2. Backproject Arbitrary 2D Pixels → 3D Coordinates & Surface Normals

Use `query_pixels` whenever VLM/keypoint code proposes `(camera_id, u, v)` image targets (e.g., buttons, switches, handles, cloth corners, or custom placement spots).

```python
px = scene.queries.query_pixels(
    queries=[
        {"camera_id": "overhead", "u": 312, "v": 204, "patch_radius_px": 2},
        {"camera_id": "wrist",    "u": 140, "v": 96,  "patch_radius_px": 3},
    ],
    cursor=cur,
)
for item in px["results"]:
    if item["validity"] == "valid":
        xyz = item["world_xyz_m"]    # [x, y, z] in world meters along exact calibrated ray
        normal = item["normal_xyz"]  # [nx, ny, nz] camera-oriented PCA surface normal (or None if degenerate)
        depth = item["depth_m"]
    else:
        # Honest fail-closed status: "invalid_depth" | "out_of_bounds" | "excluded_mask" | "camera_not_found"
        pass
```

### 3. Synthesize a Collision-Checked, Reach-Aware 6-DoF Grasp

Always check `aff["decision"] == "ready"` and read `aff["best_proposal"]`. EvidenceScene automatically selects among solid body pinch, hollow-vessel 16-sector `rim_pinch`, tapered `grasp_neck`, protruding `grasp_handle`, thin-edge pinch, and reach-limited tilted approaches.

```python
aff = scene.queries.entity_affordances(
    "carrot",
    intent="pick",                           # canonicalizes "pick" | "grasp" | "lift" | "pull" | "push" | ...
    max_jaw_width_m=0.080,
    finger_thickness_m=0.015,
    base_xy_m=(robot_x, robot_y),            # optional robot base XY for reachability
    r_vertical_max_m=0.75,                   # optional vertical-approach reach limit
    preferred_reach_range_m=(0.25, 0.62),    # optional comfort annulus (avoids wrist singularities)
    max_approach_tilt_rad=0.65,              # enables Stage B tilted approach beyond vertical reach
    expected_cursor=cur,
)
if aff["decision"] == "ready":
    p = aff["best_proposal"]
    grasp_xyz = p["grasp_xyz_m"]
    pregrasp_xyz = p["pregrasp_xyz_m"]
    approach_axis = p["approach_axis_xyz"]   # unit 3D approach direction
    jaw_axis = p["jaw_axis_xyz"]             # unit 3D jaw-closing axis
    jaw_open_m = p["required_jaw_width_m"]
elif aff["decision"] == "unknown" and aff.get("reobservation_hint"):
    # Move active camera to aff["reobservation_hint"]["recommended_viewpoint_xyz_m"] before retrying
    pass
```

### 4. Register a Receptacle & Propose Exact 2D Minkowski Drop Slots

Pass the carried item's 2D footprint `(dx, dy)` (or `item_entity_id`) and let EvidenceScene compute exact oriented rigid-body wall clearance, obstacle SDF clearance, optimal placement yaw (`recommended_yaw_rad`), and progressive tiers (`floor_balanced` → `floor_tight` → `stacked_stable`).

```python
scene.writer.register_receptacle(
    "tray",
    mask_bool_hw=tray_mask,             # optional exact 2D mask (or bounds_xy_m=(x0, x1, y0, y1))
    camera_id="overhead",
    mode="container",                   # "container" (strict no-overhang) | "surface" (open plate/mat)
    union_with_bounds=False,            # preserves circular/curved footprint without square inflation
)

ds = scene.queries.propose_drop_slots(
    "tray",
    item_footprint_xy_m=(0.14, 0.05),   # OR item_entity_id="carrot"
    packing_mode="balanced",            # "balanced" | "tight"
    allow_tight_fallback=True,
    allow_stable_stacking=False,
    reachable_circles_xy_m=[{"center_xy_m": (robot_x, robot_y), "max_radius_m": 0.72}],
)
if ds["decision"] == "ok" and ds["slots"]:
    slot = ds["slots"][0]
    drop_xyz = slot["drop_xyz_m"]
    release_z = slot["release_z_m"]
    place_yaw = slot["recommended_yaw_rad"]
    wall_clr = slot["footprint_wall_clearance_m"]
```

### 5. Certify 3D Swept Trajectory Clearance (Arm + Carried Object)

After grasping, call `mark_entity_held(eid, effector_pose_se3=T_eff)` once. Subsequent `swept_clearance(..., held_obb="auto")` automatically sweeps the carried object's rigid 3D OBB—even for 3D `[x, y, z]` position-only waypoints (preserving the held effector orientation `R_eff`) or full `4×4` SE(3) waypoints, and clamping stale OBB offsets automatically.

```python
scene.writer.mark_entity_held("carrot", effector_pose_se3=T_world_eef)

tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.08), radius_m=0.020)
clr = scene.queries.swept_clearance(
    waypoints=[eef_start_xyz, transit_via_xyz, drop_approach_xyz],   # (3,) or (4, 4) SE(3)
    tool_capsule=tool_cap,
    held_obb="auto",
    exclude_support_plane_m=0.020,       # ignore tabletop beneath low transits
    exclude_goal_radius_m=0.035,         # distinguish transit obstacles from intended terminal contact
    safety_margin_m=0.008,
)
if clr["decision"] == "clear":
    pass  # Execute trajectory
elif clr["decision"] == "blocked":
    # Inspect clr["collision_phase"] ("transit" | "terminal_target"), clr["first_blocking_xyz_m"], clr["blocking_entity_id"]
    pass
else:
    # clr["decision"] == "unknown": blind pocket along path — reobserve clr["reobservation_hint"]!
    pass
```

### 6. Track Articulated Fixtures (Doors / Drawers) & Verify Action Outcomes

```python
# Register once at baseline, then query viewpoint-invariant 3D angle (handles 75-100 deg edge-on doors via Z-slab)
scene.writer.register_revolute_fixture(
    "cabinet_door", camera_id="front", panel_pixel_uv=(u, v), hinge_xyz_m=hinge_xyz, hinge_axis="z"
)
door = scene.queries.revolute_articulation("cabinet_door")
# door["decision"] in ("closed", "open", "unknown"), door["opening_angle_rad"], door["swing_approach_xyz_m"]

# Pre/post physical verification (never confuses occlusion with disappearance!)
delta = scene.queries.scene_delta(before_cur, after_cur)
reloc = scene.queries.verify_relocation("carrot", region_id="tray", before_cursor=before_cur)
stab  = scene.queries.verify_receptacle_stability("tray")  # verifies tray did not slide/tip under robot occlusion
```

### 7. Respect Epistemic `unknown` & Optimistic Concurrency (`RevisionConflict`)

1. **Never treat `decision == "unknown"` as `"clear"` or `"verified"`.** Follow `reobservation_hint["recommended_viewpoint_xyz_m"]` or move the wrist camera to observe the occluded pocket.
2. **Pin long-horizon baselines** (`scene.pin_cursor(start_cur, label="episode_start")`) so sliding-window RGB-D retention never evicts your `before_cursor` during multi-step tasks.
3. **Read at exact revisions**: pass `expected_cursor=cur` to fail fast on stale reads (`RevisionConflict`), or `at_cursor=past_cur` to query a retained historical revision without mutating HEAD.

---

## Common Parameter Pitfalls (Quick Checklist for Generated Code)

| Common Mistake | Correct EvidenceScene Parameter |
| :--- | :--- |
| `SceneClient.remote(url)` or `client.create_scene(id)` | `SceneClient.connect(url)` and `client.open_scene(scene_id, frame_id="world", if_exists="attach")` |
| `EntityMaskHint2D(camera_id=..., mask=...)` | `EntityMaskHint2D(camera_id=..., mask_bool_hw=mask_hw, entity_id_hint="...")` |
| Passing OpenCV pose into `CalibratedCameraObservation` without convention | Always prefer `CalibratedRGBDFrame(...)` (always OpenCV), or explicitly set `camera_convention="opencv"` on `CalibratedCameraObservation` |
| Passing `outer_bounds_xy_m=` to `register_receptacle` | Pass `bounds_xy_m=(x0, x1, y0, y1)` and/or `mask_bool_hw=` + `camera_id=` |
| Passing `panel_xyz_m=` to `register_revolute_fixture` | Pass `camera_id=..., panel_pixel_uv=(u, v), hinge_xyz_m=(x, y, z)` |
| Forgetting to release a carried entity after placing | Call `scene.writer.mark_entity_released(eid, release_xyz_m=drop_xyz)` so subsequent `swept_clearance(..., held_obb="auto")` stops sweeping the placed object |
