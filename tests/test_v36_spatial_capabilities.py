"""Unit and failure-mode tests for EvidenceScene v3.6.0 spatial capabilities.

Covers:
1. Multi-station entity lifecycle (`in_fov_verified`, `remembered_out_of_fov`,
   `held_by_effector`, `relocated_verified`, `missing_after_revisit`, `unknown`)
   including revisit occlusion vs clear-ray penetration and SceneStore publication.
2. Pure-geometry 2D projection (`project_active_entities`) for active/remembered
   entities, measured affordances, and external 3D trajectory preview points
   across OpenGL and OpenCV cameras (zero rendering).
3. Large-travel prismatic articulation (`max_travel_m=0.45`, 0.38 m travel),
   strict robot `exclude_mask` / `valid_mask` enforcement, and cross-base
   multi-view dual-door revolute articulation without resetting epoch.
4. Small 3D-ROI micro-change verification (`assess_local_roi_change`) for 3-8 cm
   features (depth, appearance, normal tilt, moving camera) with mandatory ray
   visibility gate (occluded / masked / out-of-FOV -> `decision="unknown"`).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.spatial.transform as st

import evidencescene
from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.spatial_relations import (
    ENTITY_LIFECYCLE_STATES,
    CalibratedCameraObservation,
    EntityLifecycleRecord,
    SpatialRelationEvaluator,
    quat_wxyz_to_rotation_matrix,
)
from evidencescene.spatial_state import RevisionConflict, SceneStore


def _look_at_quat_opengl(
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float, float]:
    """Compute OpenGL camera quaternion (w, x, y, z) where -Z points from cam_pos to target."""
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - pos
    fwd /= np.linalg.norm(fwd)
    z_axis = -fwd  # OpenGL camera +Z points backward
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(up / np.linalg.norm(up), z_axis))) > 0.98:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    qx, qy, qz, qw = st.Rotation.from_matrix(rot).as_quat()
    return (float(qw), float(qx), float(qy), float(qz))


def _render_scene(
    *,
    camera_id: str,
    observation_id: str,
    cam_pos: tuple[float, float, float],
    cam_quat_wxyz: tuple[float, float, float, float],
    intrinsics: np.ndarray,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    oriented_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], np.ndarray, tuple[int, int, int]]] = (),
    observation_ns: int = 100,
    camera_role: str = "head",
    camera_convention: str = "opengl",
    valid_mask: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
    width: int = 128,
    height: int = 128,
    table_z: float = 0.0,
) -> CalibratedCameraObservation:
    """Exact ray-cast synthetic calibrated RGB-D renderer supporting AABBs and rotated OBBs."""
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    if camera_convention == "opengl":
        dirs_cam = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], axis=-1)
    else:
        dirs_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    rot = quat_wxyz_to_rotation_matrix(cam_quat_wxyz)
    origin = np.asarray(cam_pos, dtype=np.float64)
    dirs_w = dirs_cam @ rot.T  # Note: unit along camera Z, so t == optical depth z_cam!

    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = (float(table_z) - origin[2]) / dirs_w[..., 2]
    t_best = np.where((t_plane > 0.05) & np.isfinite(t_plane), t_plane, 4.0)
    rgb = np.full((height, width, 3), 180, dtype=np.uint8)

    for (x0, x1, y0, y1, z0, z1), color in boxes:
        bmin, bmax = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (bmin - origin) / dirs_w
            t1 = (bmax - origin) / dirs_w
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = np.asarray(color, dtype=np.uint8)

    for center, half_ext, rot_wo, color in oriented_boxes:
        c_arr = np.asarray(center, dtype=np.float64)
        he = np.asarray(half_ext, dtype=np.float64)
        R = np.asarray(rot_wo, dtype=np.float64).reshape(3, 3)
        orig_loc = (origin - c_arr) @ R
        dirs_loc = dirs_w @ R
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (-he - orig_loc) / dirs_loc
            t1 = (he - orig_loc) / dirs_loc
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = np.asarray(color, dtype=np.uint8)

    return CalibratedCameraObservation(
        camera_id=camera_id,
        observation_id=observation_id,
        rgb=rgb,
        depth_m=t_best,
        intrinsics_matrix=intrinsics,
        camera_position_m=cam_pos,
        camera_quaternion_wxyz=cam_quat_wxyz,
        sensor_clock_id="rig",
        observation_ns=observation_ns,
        camera_convention=camera_convention,
        min_depth_m=0.05,
        max_depth_m=5.0,
        valid_mask=valid_mask,
        exclude_mask=exclude_mask,
        camera_role=camera_role,
    )


def _find_box_center_uv(obs: CalibratedCameraObservation, world_xyz: tuple[float, float, float]) -> tuple[int, int]:
    proj = obs.project_world_to_pixel(world_xyz)
    assert proj is not None
    return (int(round(proj[0])), int(round(proj[1])))


def test_entity_lifecycle_multistation_leave_revisit_occluded_and_clear_missing() -> None:
    """Verify full multi-station lifecycle transitions and zero-fabrication invariants."""
    k = np.array([[150.0, 0.0, 64.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]])
    mug_box = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.09), (210, 65, 55))
    station1 = (0.0, 0.0, 0.0)
    station2 = (1.6, 0.2, 1.57)

    cam_s1 = (0.0, -0.45, 0.55)
    q_s1 = _look_at_quat_opengl(cam_s1, (0.0, 0.0, 0.05))
    v0 = _render_scene(
        camera_id="head",
        observation_id="obs_s1_0",
        cam_pos=cam_s1,
        cam_quat_wxyz=q_s1,
        intrinsics=k,
        boxes=[mug_box],
        observation_ns=100,
    )
    uv_mug = _find_box_center_uv(v0, (0.0, 0.0, 0.09))

    ev = SpatialRelationEvaluator("ws_lifecycle")
    r0 = ev.register_baseline(
        {"head": v0},
        entity_bindings={"mug": ("head", uv_mug)},
        station_xyyaw=station1,
    )
    lc0 = ev.get_entity_lifecycle("mug", cursor=r0)
    assert lc0.state == "in_fov_verified"
    assert lc0.last_verified_cursor == r0
    assert lc0.last_station_xyyaw == station1
    assert lc0.age_revisions == 0
    assert lc0.fov_status == "in_fov"
    assert lc0.world_xyz_m is not None
    orig_xyz = lc0.world_xyz_m

    # 1. Mobile base drives/turns away to Station 2 -> mug leaves FOV -> `remembered_out_of_fov`
    cam_s2 = (1.6, 0.2, 0.55)
    q_s2 = _look_at_quat_opengl(cam_s2, (1.6, 1.0, 0.05))
    v_away = _render_scene(
        camera_id="head",
        observation_id="obs_s2_away",
        cam_pos=cam_s2,
        cam_quat_wxyz=q_s2,
        intrinsics=k,
        boxes=[],
        observation_ns=200,
    )
    r1 = ev.ingest_observations({"head": v_away}, station_xyyaw=station2)
    lc1 = ev.get_entity_lifecycle("mug", cursor=r1)
    assert lc1.state == "remembered_out_of_fov"
    assert lc1.fov_status == "out_of_fov"
    assert lc1.last_verified_cursor == r0
    assert lc1.last_station_xyyaw == station1
    assert lc1.age_revisions == r1.revision - r0.revision and lc1.age_revisions > 0
    assert lc1.world_xyz_m == orig_xyz  # Preserves last verified 3D position honestly!

    # 2. Revisit Station 1 while a foreground arm/door blocks line-of-sight -> MUST return `unknown`!
    occluder = ((-0.12, 0.12, -0.26, -0.18, 0.0, 0.40), (70, 70, 75))
    v_occ = _render_scene(
        camera_id="head",
        observation_id="obs_s1_occ",
        cam_pos=cam_s1,
        cam_quat_wxyz=q_s1,
        intrinsics=k,
        boxes=[occluder],  # Even though mug isn't behind it, foreground blocks the ray!
        observation_ns=300,
    )
    r2 = ev.ingest_observations({"head": v_occ}, station_xyyaw=station1)
    lc2 = ev.get_entity_lifecycle("mug", cursor=r2)
    assert lc2.state == "unknown"
    assert lc2.fov_status == "occluded"
    assert lc2.last_verified_cursor == r0
    assert lc2.age_revisions == r2.revision - r0.revision and lc2.age_revisions > lc1.age_revisions

    # 3. Revisit Station 1 where robot exclude_mask covers the mug region -> MUST return `unknown` (`masked`)!
    excl = np.zeros((128, 128), dtype=bool)
    excl[max(0, uv_mug[1] - 10) : uv_mug[1] + 11, max(0, uv_mug[0] - 10) : uv_mug[0] + 11] = True
    v_masked = _render_scene(
        camera_id="head",
        observation_id="obs_s1_masked",
        cam_pos=cam_s1,
        cam_quat_wxyz=q_s1,
        intrinsics=k,
        boxes=[],
        exclude_mask=excl,
        observation_ns=400,
    )
    r3 = ev.ingest_observations({"head": v_masked}, station_xyyaw=station1)
    lc3 = ev.get_entity_lifecycle("mug", cursor=r3)
    assert lc3.state == "unknown"
    assert lc3.fov_status == "masked"
    assert lc3.age_revisions == r3.revision - r0.revision and lc3.age_revisions > lc2.age_revisions

    # 4. Revisit Station 1 with UNOCCLUDED view where mug is gone -> clear depth ray hits tabletop -> `missing_after_revisit`!
    v_gone = _render_scene(
        camera_id="head",
        observation_id="obs_s1_gone",
        cam_pos=cam_s1,
        cam_quat_wxyz=q_s1,
        intrinsics=k,
        boxes=[],
        observation_ns=500,
    )
    r4 = ev.ingest_observations({"head": v_gone}, station_xyyaw=station1)
    lc4 = ev.get_entity_lifecycle("mug", cursor=r4)
    assert lc4.state == "missing_after_revisit"
    assert lc4.fov_status == "in_fov"
    assert lc4.last_verified_cursor == r0
    assert lc4.age_revisions == r4.revision - r0.revision and lc4.age_revisions > lc3.age_revisions
    assert lc4.to_dict()["state"] == "missing_after_revisit"

    # 5. SceneStore direct atomic lifecycle publication + reset epoch isolation
    store = SceneStore("ws_store_lc")
    s0 = store.snapshot()
    rec = EntityLifecycleRecord(
        entity_id="item_a",
        state="remembered_out_of_fov",
        world_xyz_m=(0.1, 0.2, 0.3),
        last_verified_cursor=s0.cursor,
        last_station_xyyaw=station1,
        age_revisions=2,
        fov_status="out_of_fov",
    )
    s1 = store.publish_entity_lifecycle(s0.cursor, rec)
    assert s1.entity_lifecycles["item_a"].state == "remembered_out_of_fov"
    s2 = store.reset(s1.cursor)
    assert len(s2.entity_lifecycles) == 0

    ev.reset()
    with pytest.raises(RevisionConflict):
        ev.get_entity_lifecycle("mug", cursor=r4)


def test_entity_lifecycle_held_by_effector_and_relocated_no_fabrication() -> None:
    """Held entities survive navigation; relocation refuses fabrication under occlusion and verifies when visible."""
    k = np.array([[150.0, 0.0, 64.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]])
    cup_s1 = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.08), (50, 140, 210))
    station1 = (0.0, 0.0, 0.0)
    station2 = (1.2, 0.0, 0.0)
    cam_s1 = (0.0, -0.45, 0.55)
    q_s1 = _look_at_quat_opengl(cam_s1, (0.0, 0.0, 0.04))

    v0 = _render_scene(
        camera_id="head",
        observation_id="h0",
        cam_pos=cam_s1,
        cam_quat_wxyz=q_s1,
        intrinsics=k,
        boxes=[cup_s1],
        observation_ns=100,
    )
    ev = SpatialRelationEvaluator("ws_held_reloc")
    r0 = ev.register_baseline(
        {"head": v0},
        entity_bindings={"cup": ("head", _find_box_center_uv(v0, (0.0, 0.0, 0.08)))},
        station_xyyaw=station1,
    )

    # Mark held and navigate to Station 2 where cup's old location is out of FOV
    held = ev.mark_entity_held("cup", effector_id="right_arm", cursor=r0, station_xyyaw=station1)
    assert held.state == "held_by_effector"

    cam_s2 = (1.2, -0.45, 0.55)
    q_s2 = _look_at_quat_opengl(cam_s2, (1.2, 0.0, 0.04))
    cup_s2 = ((1.17, 1.23, -0.03, 0.03, 0.0, 0.08), (50, 140, 210))
    blocker = ((1.10, 1.30, -0.25, -0.18, 0.0, 0.35), (80, 80, 80))

    v_s2_occ = _render_scene(
        camera_id="head",
        observation_id="h1_occ",
        cam_pos=cam_s2,
        cam_quat_wxyz=q_s2,
        intrinsics=k,
        boxes=[cup_s2, blocker],
        observation_ns=200,
    )
    r1 = ev.ingest_observations({"head": v_s2_occ}, station_xyyaw=station2)
    assert ev.get_entity_lifecycle("cup", cursor=r1).state == "held_by_effector"

    # Attempt to mark relocated while destination is occluded -> MUST NOT fabricate `relocated_verified`!
    reloc_occ = ev.mark_entity_relocated("cup", (1.20, 0.0, 0.08), cursor=r1, station_xyyaw=station2, verify=True)
    assert reloc_occ.state == "unknown"
    assert reloc_occ.fov_status == "occluded"

    # Now view Station 2 clearly -> mark relocated -> `relocated_verified`!
    v_s2_clear = _render_scene(
        camera_id="head",
        observation_id="h2_clear",
        cam_pos=cam_s2,
        cam_quat_wxyz=q_s2,
        intrinsics=k,
        boxes=[cup_s2],
        observation_ns=300,
    )
    r2 = ev.ingest_observations({"head": v_s2_clear}, station_xyyaw=station2)
    reloc_ok = ev.mark_entity_relocated("cup", (1.20, 0.0, 0.08), cursor=r2, station_xyyaw=station2, verify=True)
    assert reloc_ok.state == "relocated_verified"
    assert reloc_ok.last_verified_cursor == ev.store.snapshot().cursor
    assert reloc_ok.last_station_xyyaw == station2
    assert reloc_ok.age_revisions == 0
    assert reloc_ok.fov_status == "in_fov"


def test_project_active_entities_geometry_affordances_and_trajectory_preview() -> None:
    """Pure-geometry 2D projection returns exact pixels, frustum, depth, occlusion, and trajectory previews."""
    k = np.array([[150.0, 0.0, 64.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]])
    cam_pos = (0.0, 0.0, 0.65)
    cam_q_gl = (1.0, 0.0, 0.0, 0.0)  # OpenGL straight down (-Z)
    box_a = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.08), (200, 90, 70))
    canopy = ((0.06, 0.16, -0.06, 0.06, 0.24, 0.28), (60, 60, 65))

    excl = np.zeros((128, 128), dtype=bool)
    excl[56:72, 16:32] = True  # Robot arm mask around world x ~ -0.15

    v0 = _render_scene(
        camera_id="overhead",
        observation_id="p0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q_gl,
        intrinsics=k,
        boxes=[box_a, canopy],
        exclude_mask=excl,
        observation_ns=100,
    )
    ev = SpatialRelationEvaluator("ws_proj")
    r0 = ev.register_baseline(
        {"overhead": v0},
        entity_bindings={"block": ("overhead", _find_box_center_uv(v0, (0.0, 0.0, 0.08)))},
        station_xyyaw=(0.0, 0.0, 0.0),
    )
    # Register an out-of-FOV remembered entity + a measured affordance anchor
    ev.register_entity_lifecycle(
        "remote_mug",
        (2.5, 0.0, 0.05),
        state="remembered_out_of_fov",
        fov_status="out_of_fov",
        cursor=r0,
    )
    analyzer = AffordanceAnalyzer(ev)
    ev.register_affordance_anchor("block:grasp", (0.0, 0.0, 0.08), entity_id="block", kind="grasp_top", cursor=r0)

    # Trajectory preview query points covering all 5 geometric occlusion states!
    traj = {
        "on_block_top": (0.0, 0.0, 0.08),        # visible_surface
        "hover_waypoint": (0.0, 0.0, 0.22),      # free_space (14cm above block)
        "under_canopy": (0.11, 0.0, 0.05),       # occluded (under z=0.28 canopy)
        "under_robot_mask": (-0.17, 0.0, 0.0),   # masked (exclude_mask=True)
        "behind_camera": (0.0, 0.0, 1.20),       # out_of_frustum (behind camera z=0.65)
    }
    proj = analyzer.project_active_entities(v0, include_affordances=True, query_points_xyz_m=traj)
    assert proj.image_width == 128 and proj.image_height == 128

    ent_by_id = {e.point_id: e for e in proj.entities}
    assert ent_by_id["block"].in_frustum is True
    assert ent_by_id["block"].lifecycle_state == "in_fov_verified"
    assert ent_by_id["block"].occlusion_status == "visible_surface"
    assert ent_by_id["block"].pixel_uv is not None
    assert abs(ent_by_id["block"].pixel_uv[0] - 64.0) <= 1.5
    assert abs(ent_by_id["block"].pixel_uv[1] - 64.0) <= 1.5

    assert ent_by_id["remote_mug"].in_frustum is False
    assert ent_by_id["remote_mug"].lifecycle_state == "remembered_out_of_fov"
    assert ent_by_id["remote_mug"].occlusion_status == "out_of_frustum"

    assert len(proj.affordances) >= 1
    assert proj.affordances[0].point_id == "block:grasp"
    assert proj.affordances[0].affordance_kind == "grasp_top"

    q_by_id = {q.point_id: q for q in proj.query_points}
    assert q_by_id["on_block_top"].occlusion_status == "visible_surface"
    assert q_by_id["hover_waypoint"].occlusion_status == "free_space"
    assert q_by_id["under_canopy"].occlusion_status == "occluded"
    assert q_by_id["under_robot_mask"].occlusion_status == "masked"
    assert q_by_id["behind_camera"].occlusion_status == "out_of_frustum"
    assert q_by_id["behind_camera"].pixel_uv is None

    # `include_affordances=False` omits affordances; sequence query_points auto-indexed
    proj_no_aff = ev.project_active_entities(v0, include_affordances=False, query_points_xyz_m=[(0.0, 0.0, 0.22)])
    assert len(proj_no_aff.affordances) == 0
    assert proj_no_aff.query_points[0].point_id == "query_0"
    assert proj_no_aff.query_points[0].occlusion_status == "free_space"

    # Also verify OpenCV camera convention produces identical pixel coordinates
    cam_q_cv = (0.0, 1.0, 0.0, 0.0)  # OpenCV R=diag(1,-1,-1) looking straight down (-Z)
    v_cv = _render_scene(
        camera_id="overhead_cv",
        observation_id="p_cv",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q_cv,
        intrinsics=k,
        boxes=[box_a],
        camera_convention="opencv",
        observation_ns=150,
    )
    proj_cv = ev.project_active_entities(v_cv, include_affordances=False, query_points_xyz_m=[(0.0, 0.0, 0.08)])
    assert proj_cv.query_points[0].in_frustum is True
    assert proj_cv.query_points[0].occlusion_status == "visible_surface"
    assert proj_cv.query_points[0].pixel_uv == pytest.approx((64.0, 64.0), abs=0.5)
    assert isinstance(proj_cv.to_dict()["entities"], list)


def test_large_travel_prismatic_articulation_038m_and_exclude_mask() -> None:
    """`assess_prismatic_articulation` supports `max_travel_m=0.45` (0.38 m pull) and strictly honors `exclude_mask`."""
    k = np.array([[130.0, 0.0, 64.0], [0.0, 130.0, 64.0], [0.0, 0.0, 1.0]])
    cam_pos = (0.95, -0.35, 0.55)
    cam_q = _look_at_quat_opengl(cam_pos, (0.15, 0.0, 0.08))

    drawer_closed = ((-0.30, 0.00, -0.10, 0.10, 0.0, 0.14), (150, 120, 85))
    drawer_pulled_38cm = ((-0.30, 0.38, -0.10, 0.10, 0.0, 0.14), (150, 120, 85))

    v0 = _render_scene(
        camera_id="front",
        observation_id="pr0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[drawer_closed],
        observation_ns=100,
    )
    uv_closed = _find_box_center_uv(v0, (0.00, 0.0, 0.07))

    ev = SpatialRelationEvaluator("ws_prismatic_45cm")
    r0 = ev.register_baseline({"front": v0})
    analyzer = AffordanceAnalyzer(ev)
    assert analyzer.register_prismatic_fixture(
        "deep_drawer",
        camera_id="front",
        front_face_pixel_uv=uv_closed,
        pull_normal_xy=(1.0, 0.0),
        cursor=r0,
    )

    v1 = _render_scene(
        camera_id="front",
        observation_id="pr1_38cm",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[drawer_pulled_38cm],
        observation_ns=200,
    )
    r1 = ev.ingest_observations({"front": v1})

    # Default `max_travel_m=0.45` measures the 0.38 m extension accurately!
    st1 = analyzer.assess_prismatic_articulation("deep_drawer", cursor=r1)
    assert st1.decision == "open", st1
    assert st1.extension_m is not None and 0.35 <= st1.extension_m <= 0.41
    assert st1.metrics["max_travel_m"] == pytest.approx(0.45)

    # Narrow `max_travel_m=0.20` caps search window and cannot see the 0.38 m front face
    st1_capped = analyzer.assess_prismatic_articulation("deep_drawer", cursor=r1, max_travel_m=0.20)
    assert st1_capped.decision == "unknown"

    # Robot arm parked right in front of closed drawer (x=0.20), excluded via `exclude_mask` -> must NOT fake +0.20m open!
    robot_arm_box = ((0.18, 0.24, -0.14, 0.14, 0.0, 0.22), (40, 40, 45))
    v_arm_raw = _render_scene(
        camera_id="front",
        observation_id="pr2_arm",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[drawer_closed, robot_arm_box],
        observation_ns=300,
    )
    pw_arm = v_arm_raw.depth_to_world()
    arm_mask = (pw_arm[..., 0] >= 0.16) & (pw_arm[..., 0] <= 0.26) & (pw_arm[..., 2] >= 0.01)
    v_arm_masked = _render_scene(
        camera_id="front",
        observation_id="pr2_arm_masked",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[drawer_closed, robot_arm_box],
        exclude_mask=arm_mask,
        observation_ns=300,
    )
    r2 = ev.ingest_observations({"front": v_arm_masked})
    st2 = analyzer.assess_prismatic_articulation("deep_drawer", cursor=r2)
    # Arm pixels are completely excluded; drawer is occluded behind arm -> honest `unknown`, NOT false 0.24m `open`!
    assert st2.decision == "unknown", st2


def test_dual_door_revolute_cross_base_multiview_independent_angles_without_epoch_reset() -> None:
    """Two adjacent cabinet doors track independent opening angles across mobile base stations without resetting epoch."""
    k = np.array([[140.0, 0.0, 64.0], [0.0, 140.0, 64.0], [0.0, 0.0, 1.0]])

    def _door_obb(
        hinge_xy: tuple[float, float],
        width_m: float,
        base_dir_rad: float,
        delta_rad: float,
        color: tuple[int, int, int],
    ):
        ang = base_dir_rad + delta_rad
        hx, hy = hinge_xy
        # Panel extends from hinge along angle `ang` by `width_m`, thickness 0.02 m, height [0.02, 0.26]
        cx = hx + 0.5 * width_m * np.cos(ang)
        cy = hy + 0.5 * width_m * np.sin(ang)
        cz = 0.14
        R = np.array(
            [
                [np.cos(ang), -np.sin(ang), 0.0],
                [np.sin(ang), np.cos(ang), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return ((cx, cy, cz), (0.5 * width_m, 0.012, 0.12), R, color)

    hinge_L = (0.0, -0.22, 0.14)
    hinge_R = (0.0, +0.22, 0.14)
    # Left door closed: extends from y=-0.22 toward +Y (ang0 = +pi/2), width 0.21m
    # Right door closed: extends from y=+0.22 toward -Y (ang0 = -pi/2), width 0.21m
    cab_sides = [
        ((-0.25, 0.0, -0.25, -0.22, 0.0, 0.28), (110, 95, 80)),
        ((-0.25, 0.0, 0.22, 0.25, 0.0, 0.28), (110, 95, 80)),
    ]

    # Station 1: centered in front of cabinet, both doors closed (0 rad)
    cam_s1 = (0.85, 0.0, 0.45)
    q_s1 = _look_at_quat_opengl(cam_s1, (0.0, 0.0, 0.14))
    doors_closed = [
        _door_obb(hinge_L[:2], 0.21, +np.pi / 2, 0.0, (180, 140, 100)),
        _door_obb(hinge_R[:2], 0.21, -np.pi / 2, 0.0, (170, 130, 95)),
    ]
    v0 = _render_scene(
        camera_id="head",
        observation_id="dd0",
        cam_pos=cam_s1,
        cam_quat_wxyz=q_s1,
        intrinsics=k,
        boxes=cab_sides,
        oriented_boxes=doors_closed,
        observation_ns=100,
    )
    ev = SpatialRelationEvaluator("ws_dual_doors")
    r0 = ev.register_baseline({"head": v0}, station_xyyaw=(0.0, 0.0, 0.0))
    analyzer = AffordanceAnalyzer(ev)
    assert analyzer.register_revolute_fixture(
        "door_left",
        camera_id="head",
        panel_pixel_uv=_find_box_center_uv(v0, (0.01, -0.09, 0.14)),
        hinge_xyz_m=hinge_L,
        hinge_axis="z",
        cursor=r0,
    )
    assert analyzer.register_revolute_fixture(
        "door_right",
        camera_id="head",
        panel_pixel_uv=_find_box_center_uv(v0, (0.01, +0.09, 0.14)),
        hinge_xyz_m=hinge_R,
        hinge_axis="z",
        cursor=r0,
    )
    assert analyzer.assess_revolute_articulation("door_left", cursor=r0).decision == "closed"
    assert analyzer.assess_revolute_articulation("door_right", cursor=r0).decision == "closed"

    # Station 2 (base moved to side-left, SAME epoch=0!): door_left opens -1.15 rad (~66 deg outward toward +X), door_right stays closed!
    cam_s2 = (0.75, -0.30, 0.50)
    q_s2 = _look_at_quat_opengl(cam_s2, (0.08, 0.0, 0.14))
    doors_left_open = [
        _door_obb(hinge_L[:2], 0.21, +np.pi / 2, -1.15, (180, 140, 100)),
        _door_obb(hinge_R[:2], 0.21, -np.pi / 2, 0.0, (170, 130, 95)),
    ]
    v1 = _render_scene(
        camera_id="head_s2",
        observation_id="dd1",
        cam_pos=cam_s2,
        cam_quat_wxyz=q_s2,
        intrinsics=k,
        boxes=cab_sides,
        oriented_boxes=doors_left_open,
        observation_ns=200,
    )
    r1 = ev.ingest_observations({"head_s2": v1}, station_xyyaw=(0.25, -0.30, 0.35))
    assert r1.epoch == r0.epoch  # No epoch reset!
    st_L1 = analyzer.assess_revolute_articulation("door_left", cursor=r1)
    st_R1 = analyzer.assess_revolute_articulation("door_right", cursor=r1)
    assert st_L1.decision == "open", st_L1
    assert st_L1.opening_angle_rad is not None and 0.95 <= abs(st_L1.opening_angle_rad) <= 1.35
    assert st_R1.decision == "closed", st_R1
    assert st_R1.opening_angle_rad is not None and abs(st_R1.opening_angle_rad) <= 0.14

    # Station 3 (base moved to side-right, SAME epoch=0!): door_right also opens +1.35 rad (~77 deg outward toward +X)!
    cam_s3 = (0.75, +0.30, 0.50)
    q_s3 = _look_at_quat_opengl(cam_s3, (0.08, 0.0, 0.14))
    doors_both_open = [
        _door_obb(hinge_L[:2], 0.21, +np.pi / 2, -1.15, (180, 140, 100)),
        _door_obb(hinge_R[:2], 0.21, -np.pi / 2, +1.35, (170, 130, 95)),
    ]
    v2 = _render_scene(
        camera_id="head_s3",
        observation_id="dd2",
        cam_pos=cam_s3,
        cam_quat_wxyz=q_s3,
        intrinsics=k,
        boxes=cab_sides,
        oriented_boxes=doors_both_open,
        observation_ns=300,
    )
    r2 = ev.ingest_observations({"head_s3": v2}, station_xyyaw=(0.25, +0.30, -0.35))
    assert r2.epoch == r0.epoch
    st_L2 = analyzer.assess_revolute_articulation("door_left", cursor=r2)
    st_R2 = analyzer.assess_revolute_articulation("door_right", cursor=r2)
    assert st_L2.decision == "open", st_L2
    assert st_L2.opening_angle_rad is not None and 0.95 <= abs(st_L2.opening_angle_rad) <= 1.35
    assert st_R2.decision == "open", st_R2
    assert st_R2.opening_angle_rad is not None and 1.15 <= abs(st_R2.opening_angle_rad) <= 1.55


def test_local_roi_change_micro_features_and_mandatory_visibility_gate() -> None:
    """Small 3-8 cm 3D-ROI detects depth, appearance, and normal micro-changes and returns `unknown` when occluded/masked/out-of-FOV."""
    k = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 64.0], [0.0, 0.0, 1.0]])
    cam_pos = (0.0, 0.0, 0.45)
    cam_q = (1.0, 0.0, 0.0, 0.0)
    roi_center = (0.0, 0.0, 0.025)
    roi_radius = 0.030  # 6 cm diameter micro-ROI

    # Small 3 cm switch/knob on panel
    knob_off = ((-0.015, 0.015, -0.015, 0.015, 0.0, 0.020), (80, 85, 90))
    knob_raised = ((-0.015, 0.015, -0.015, 0.015, 0.0, 0.036), (80, 85, 90))  # +16 mm depth shift
    knob_lit = ((-0.015, 0.015, -0.015, 0.015, 0.0, 0.020), (240, 60, 40))    # Pure color/indicator change

    v_before = _render_scene(
        camera_id="wrist",
        observation_id="roi_0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[knob_off],
        observation_ns=100,
    )
    ev = SpatialRelationEvaluator("ws_local_roi")
    r_before = ev.register_baseline({"wrist": v_before})

    # 1. Identical scene -> `unchanged`
    v_same = _render_scene(
        camera_id="wrist",
        observation_id="roi_same",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[knob_off],
        observation_ns=200,
    )
    r_same = ev.ingest_observations({"wrist": v_same})
    ver_same = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_same)
    assert ver_same.decision == "unchanged", ver_same
    assert ver_same.before_visibility == "visible" and ver_same.after_visibility == "visible"

    # 2. Small 16 mm depth shift inside 6 cm ROI -> `changed`
    v_depth = _render_scene(
        camera_id="wrist",
        observation_id="roi_depth",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[knob_raised],
        observation_ns=300,
    )
    r_depth = ev.ingest_observations({"wrist": v_depth})
    ver_depth = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_depth)
    assert ver_depth.decision == "changed", ver_depth
    assert ver_depth.depth_delta_m is not None and ver_depth.depth_delta_m >= 0.012

    # 3. Pure appearance/color change (e.g. LED / liquid) at identical depth -> `changed`
    v_app = _render_scene(
        camera_id="wrist",
        observation_id="roi_app",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[knob_lit],
        observation_ns=400,
    )
    r_app = ev.ingest_observations({"wrist": v_app})
    ver_app = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_app)
    assert ver_app.decision == "changed", ver_app
    assert ver_app.appearance_delta is not None and ver_app.appearance_delta >= 0.14

    # 4. Pure 3D normal tilt (flat 5 cm toggle plate at 0 deg vs tilted 35 deg about Y) -> `changed`
    flat_toggle = ((0.0, 0.0, 0.025), (0.026, 0.026, 0.003), np.eye(3), (80, 85, 90))
    v_flat = _render_scene(
        camera_id="wrist",
        observation_id="roi_flat",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[],
        oriented_boxes=[flat_toggle],
        observation_ns=450,
    )
    r_flat = ev.ingest_observations({"wrist": v_flat})
    R_tilt = st.Rotation.from_euler("y", 35.0, degrees=True).as_matrix()
    tilted_toggle = ((0.0, 0.0, 0.025), (0.026, 0.026, 0.003), R_tilt, (80, 85, 90))
    v_tilt = _render_scene(
        camera_id="wrist",
        observation_id="roi_tilt",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[],
        oriented_boxes=[tilted_toggle],
        observation_ns=500,
    )
    r_tilt = ev.ingest_observations({"wrist": v_tilt})
    ver_tilt = ev.assess_local_roi_change(
        roi_center,
        roi_radius,
        before_cursor=r_flat,
        after_cursor=r_tilt,
        depth_change_threshold_m=0.10,  # Force normal check to drive decision
        appearance_change_threshold=0.95,
    )
    assert ver_tilt.decision == "changed", ver_tilt
    assert ver_tilt.normal_delta_deg is not None and ver_tilt.normal_delta_deg >= 20.0

    # 5. Moving camera between before and after still detects real change (`world_3d` mode)
    cam_moved = (0.12, -0.10, 0.44)
    q_moved = _look_at_quat_opengl(cam_moved, roi_center)
    v_moved_lit = _render_scene(
        camera_id="wrist",
        observation_id="roi_moved",
        cam_pos=cam_moved,
        cam_quat_wxyz=q_moved,
        intrinsics=k,
        boxes=[knob_lit],
        observation_ns=550,
    )
    r_moved = ev.ingest_observations({"wrist": v_moved_lit})
    ver_moved = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_moved)
    assert ver_moved.decision == "changed", ver_moved
    assert ver_moved.metrics["comparison_mode"] == "world_3d"

    # 6. MANDATORY VISIBILITY GATE: Foreground occluder in `after_cursor` -> MUST return `unknown`!
    hand_occluder = ((-0.08, 0.08, -0.08, 0.08, 0.16, 0.22), (120, 100, 90))
    v_occ = _render_scene(
        camera_id="wrist",
        observation_id="roi_occ",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[knob_raised, hand_occluder],
        observation_ns=600,
    )
    r_occ = ev.ingest_observations({"wrist": v_occ})
    ver_occ = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_occ)
    assert ver_occ.decision == "unknown", ver_occ
    assert ver_occ.before_visibility == "visible"
    assert ver_occ.after_visibility == "occluded"
    assert ver_occ.reobservation_hint is not None

    # 7. MANDATORY VISIBILITY GATE: Occluded in `before_cursor` -> MUST return `unknown`!
    ver_occ_before = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_occ, after_cursor=r_depth)
    assert ver_occ_before.decision == "unknown", ver_occ_before
    assert ver_occ_before.before_visibility == "occluded"

    # 8. MANDATORY VISIBILITY GATE: Masked by robot `exclude_mask` -> MUST return `unknown`!
    roi_excl = np.ones((128, 128), dtype=bool)
    v_mask = _render_scene(
        camera_id="wrist",
        observation_id="roi_mask",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[knob_raised],
        exclude_mask=roi_excl,
        observation_ns=700,
    )
    r_mask = ev.ingest_observations({"wrist": v_mask})
    ver_mask = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_mask)
    assert ver_mask.decision == "unknown", ver_mask
    assert ver_mask.after_visibility == "masked"

    # 9. MANDATORY VISIBILITY GATE: Out-of-FOV in `after_cursor` -> MUST return `unknown`!
    v_oof = _render_scene(
        camera_id="wrist",
        observation_id="roi_oof",
        cam_pos=(1.5, 1.5, 0.45),
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[],
        observation_ns=800,
    )
    r_oof = ev.ingest_observations({"wrist": v_oof})
    ver_oof = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_oof)
    assert ver_oof.decision == "unknown", ver_oof
    assert ver_oof.after_visibility == "out_of_fov"


def test_v36_version_and_lifecycle_constants() -> None:
    major, minor = (int(p) for p in evidencescene.__version__.split(".")[:2])
    assert (major, minor) >= (3, 6)
    assert ENTITY_LIFECYCLE_STATES >= frozenset(
        {
            "in_fov_verified",
            "remembered_out_of_fov",
            "held_by_effector",
            "relocated_verified",
            "missing_after_revisit",
            "unknown",
        }
    )
    assert "post_release_settling" in ENTITY_LIFECYCLE_STATES


def test_scenestore_lifecycle_sync_and_changes_since() -> None:
    """Adversarial (a): SceneStore.snapshot().entity_lifecycles and changes_since() stay 100% synced (no split-brain)."""
    k = np.array([[150.0, 0.0, 64.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]])
    mug_box = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.09), (210, 65, 55))
    cam_s1 = (0.0, -0.45, 0.55)
    q_s1 = _look_at_quat_opengl(cam_s1, (0.0, 0.0, 0.05))
    v0 = _render_scene(
        camera_id="head",
        observation_id="sync_0",
        cam_pos=cam_s1,
        cam_quat_wxyz=q_s1,
        intrinsics=k,
        boxes=[mug_box],
        observation_ns=100,
    )
    ev = SpatialRelationEvaluator("ws_sync_store")
    c_start = ev.store.snapshot().cursor
    r0 = ev.register_baseline(
        {"head": v0},
        entity_bindings={"mug": ("head", _find_box_center_uv(v0, (0.0, 0.0, 0.09)))},
        station_xyyaw=(0.0, 0.0, 0.0),
    )

    # Immediately visible inside SceneStore.snapshot() AND changes_since(c_start)!
    snap0 = ev.store.snapshot()
    assert snap0.cursor == r0
    assert "mug" in snap0.entity_lifecycles
    assert snap0.entity_lifecycles["mug"].state == "in_fov_verified"
    assert snap0.entity_lifecycles["mug"] == ev.get_entity_lifecycle("mug", cursor=r0)
    batch0 = ev.store.changes_since(c_start)
    assert any(ch.kind == "entity_lifecycle" and ch.subject_id == "mug" for ch in batch0.changes)

    # Move base away -> SceneStore receives `remembered_out_of_fov` change atomically
    cam_away = (2.0, 0.0, 0.55)
    q_away = _look_at_quat_opengl(cam_away, (2.0, 1.0, 0.05))
    v_away = _render_scene(
        camera_id="head",
        observation_id="sync_1",
        cam_pos=cam_away,
        cam_quat_wxyz=q_away,
        intrinsics=k,
        boxes=[],
        observation_ns=200,
    )
    r1 = ev.ingest_observations({"head": v_away}, station_xyyaw=(2.0, 0.0, 1.57))
    snap1 = ev.store.snapshot()
    assert snap1.cursor == r1
    assert snap1.entity_lifecycles["mug"].state == "remembered_out_of_fov"
    batch1 = ev.store.changes_since(r0)
    assert any(ch.kind == "entity_lifecycle" and ch.subject_id == "mug" for ch in batch1.changes)

    # Explicit hold -> SceneStore immediately publishes `held_by_effector`
    held = ev.mark_entity_held("mug", effector_id="arm_l")
    snap2 = ev.store.snapshot()
    assert snap2.entity_lifecycles["mug"] == held
    assert snap2.entity_lifecycles["mug"].state == "held_by_effector"
    batch2 = ev.store.changes_since(r1)
    assert any(ch.kind == "entity_lifecycle" and ch.subject_id == "mug" for ch in batch2.changes)

    # Explicit release back at Station 1 (empty) -> SceneStore updates to `missing_after_revisit`
    v_empty = _render_scene(
        camera_id="head",
        observation_id="sync_2",
        cam_pos=cam_s1,
        cam_quat_wxyz=q_s1,
        intrinsics=k,
        boxes=[],
        observation_ns=300,
    )
    r3 = ev.ingest_observations({"head": v_empty}, station_xyyaw=(0.0, 0.0, 0.0))
    rel = ev.mark_entity_released("mug", cursor=r3)
    assert rel.state == "missing_after_revisit"
    assert ev.store.snapshot().entity_lifecycles["mug"].state == "missing_after_revisit"
    assert any(ch.kind == "entity_lifecycle" and ch.subject_id == "mug" for ch in ev.store.changes_since(r3).changes)


def test_relocation_rejects_empty_tabletop_foreign_object_unverified_and_preserves_cursor() -> None:
    """Adversarial (b): Empty tabletop/foreign object rejected, verify=False never verified, OOF never dirties cursor/xyz."""
    k = np.array([[150.0, 0.0, 64.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]])
    blue_cup = ((-0.12, -0.04, -0.04, 0.04, 0.0, 0.08), (40, 110, 220))
    green_box = ((0.06, 0.14, -0.04, 0.04, 0.0, 0.08), (40, 210, 50))
    cam_pos = (0.0, -0.45, 0.55)
    cam_q = _look_at_quat_opengl(cam_pos, (0.0, 0.0, 0.04))

    v0 = _render_scene(
        camera_id="head",
        observation_id="rel_0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[blue_cup, green_box],
        observation_ns=100,
    )
    ev = SpatialRelationEvaluator("ws_reloc_adv")
    station0 = (0.0, 0.0, 0.0)
    r0 = ev.register_baseline(
        {"head": v0},
        entity_bindings={"cup": ("head", _find_box_center_uv(v0, (-0.08, 0.0, 0.08)))},
        station_xyyaw=station0,
    )
    orig_lc = ev.get_entity_lifecycle("cup", cursor=r0)
    orig_bound_lab = ev.bound_entities["cup"].mean_lab

    # 1. `verify=False` MUST NOT label `relocated_verified` and must NOT mix unverified xyz with old verified cursor!
    unver = ev.mark_entity_relocated("cup", (0.50, 0.50, 0.08), verify=False)
    assert unver.state == "unknown"
    assert unver.world_xyz_m == orig_lc.world_xyz_m
    assert unver.last_verified_cursor == orig_lc.last_verified_cursor
    assert unver.metrics["proposed_world_xyz_m"] == [0.50, 0.50, 0.08]

    # 2. `verify=True` pointing at EMPTY gray tabletop (0.0, 0.12, 0.0) where depth matches z=0.0 -> REJECTED!
    empty_tbl = ev.mark_entity_relocated("cup", (0.0, 0.12, 0.0), verify=True)
    assert empty_tbl.state == "unknown"
    assert empty_tbl.reason == "relocated_surface_appearance_mismatch"
    assert empty_tbl.world_xyz_m == orig_lc.world_xyz_m
    assert empty_tbl.last_verified_cursor == orig_lc.last_verified_cursor
    assert ev.bound_entities["cup"].mean_lab == orig_bound_lab  # Bound signature NOT overwritten!

    # 3. `verify=True` pointing at FOREIGN green box (0.10, 0.0, 0.08) -> REJECTED!
    foreign = ev.mark_entity_relocated("cup", (0.10, 0.0, 0.08), verify=True)
    assert foreign.state == "unknown"
    assert foreign.reason == "relocated_surface_appearance_mismatch"
    assert foreign.world_xyz_m == orig_lc.world_xyz_m
    assert ev.bound_entities["cup"].mean_lab == orig_bound_lab

    # Also test explicit pixel_uv on foreign green box -> REJECTED!
    uv_green = _find_box_center_uv(v0, (0.10, 0.0, 0.08))
    foreign_px = ev.mark_entity_relocated("cup", (0.10, 0.0, 0.08), camera_id="head", pixel_uv=uv_green, verify=True)
    assert foreign_px.state == "unknown"
    assert foreign_px.reason == "relocated_surface_appearance_mismatch"
    assert ev.bound_entities["cup"].mean_lab == orig_bound_lab

    # 4. `verify=True` pointing at OUT-OF-FOV point -> NEVER overwrites verified `world_xyz_m` with dirty unverified xyz!
    oof = ev.mark_entity_relocated("cup", (3.5, 3.5, 0.08), verify=True)
    assert oof.state == "remembered_out_of_fov"
    assert oof.fov_status == "out_of_fov"
    assert oof.world_xyz_m == orig_lc.world_xyz_m
    assert oof.last_verified_cursor == orig_lc.last_verified_cursor
    assert oof.last_station_xyyaw == station0
    assert oof.metrics["proposed_world_xyz_m"] == [3.5, 3.5, 0.08]


def test_local_roi_background_isolation_and_3cam_noisy_outlier_rejection() -> None:
    """Adversarial (c): Background behind thin peg never leaks into ROI; 1 noisy cam of 3 never triggers false positive."""
    k = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 64.0], [0.0, 0.0, 1.0]])
    # Thin 2.4 cm elevated peg at z in [0.11, 0.15] (11+ cm ABOVE the z=0 background table!)
    peg = ((-0.012, 0.012, -0.012, 0.012, 0.11, 0.15), (90, 95, 100))
    roi_center = (0.0, 0.0, 0.13)
    roi_radius = 0.032

    cam0_pos = (0.0, 0.0, 0.50)
    cam0_q = (1.0, 0.0, 0.0, 0.0)
    cam1_pos = (0.16, -0.06, 0.48)
    cam1_q = _look_at_quat_opengl(cam1_pos, roi_center)
    cam2_pos = (-0.16, 0.06, 0.48)
    cam2_q = _look_at_quat_opengl(cam2_pos, roi_center)

    # Background block on tabletop far behind the peg (z in [0.0, 0.03]) changes color/presence!
    bg_before = ((-0.15, 0.15, -0.15, 0.15, 0.0, 0.02), (30, 30, 180))
    bg_after = ((-0.15, 0.15, -0.15, 0.15, 0.0, 0.05), (240, 220, 30))  # +3cm depth & huge color shift BEHIND peg!

    v0_b = _render_scene(camera_id="c0", observation_id="bg0_b", cam_pos=cam0_pos, cam_quat_wxyz=cam0_q, intrinsics=k, boxes=[peg, bg_before], observation_ns=100)
    v1_b = _render_scene(camera_id="c1", observation_id="bg1_b", cam_pos=cam1_pos, cam_quat_wxyz=cam1_q, intrinsics=k, boxes=[peg, bg_before], observation_ns=100)
    v2_b = _render_scene(camera_id="c2", observation_id="bg2_b", cam_pos=cam2_pos, cam_quat_wxyz=cam2_q, intrinsics=k, boxes=[peg, bg_before], observation_ns=100)

    ev = SpatialRelationEvaluator("ws_roi_adv")
    r_before = ev.register_baseline({"c0": v0_b, "c1": v1_b, "c2": v2_b})

    # 1. Background behind thin peg changes drastically while peg itself is untouched -> MUST remain `unchanged`!
    v0_a = _render_scene(camera_id="c0", observation_id="bg0_a", cam_pos=cam0_pos, cam_quat_wxyz=cam0_q, intrinsics=k, boxes=[peg, bg_after], observation_ns=200)
    r_bg = ev.ingest_observations({"c0": v0_a}, preserve_other_cameras=False)
    ver_bg = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_bg, camera_ids=["c0"])
    assert ver_bg.decision == "unchanged", ver_bg
    assert ver_bg.depth_delta_m is not None and ver_bg.depth_delta_m < 0.002

    # 2. Moving viewpoint with drastic background change behind stationary peg -> MUST remain `unchanged`!
    cam_shift = (0.10, -0.08, 0.49)
    q_shift = _look_at_quat_opengl(cam_shift, roi_center)
    v0_moved = _render_scene(camera_id="c0", observation_id="bg0_mv", cam_pos=cam_shift, cam_quat_wxyz=q_shift, intrinsics=k, boxes=[peg, bg_after], observation_ns=250)
    r_mv = ev.ingest_observations({"c0": v0_moved}, preserve_other_cameras=False)
    ver_mv = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_mv, camera_ids=["c0"])
    assert ver_mv.decision == "unchanged", ver_mv

    # 3. 3 cameras observe stationary peg, ONLY c2 has a noisy depth+RGB glitch inside the peg ROI -> MUST stay `unchanged`!
    v0_clean = _render_scene(camera_id="c0", observation_id="n0", cam_pos=cam0_pos, cam_quat_wxyz=cam0_q, intrinsics=k, boxes=[peg, bg_before], observation_ns=300)
    v1_clean = _render_scene(camera_id="c1", observation_id="n1", cam_pos=cam1_pos, cam_quat_wxyz=cam1_q, intrinsics=k, boxes=[peg, bg_before], observation_ns=300)
    peg_glitch = ((-0.012, 0.012, -0.012, 0.012, 0.11, 0.172), (250, 20, 20))  # Fake glitch ONLY on c2!
    v2_noisy = _render_scene(camera_id="c2", observation_id="n2", cam_pos=cam2_pos, cam_quat_wxyz=cam2_q, intrinsics=k, boxes=[peg_glitch, bg_before], observation_ns=300)
    r_3cam_noisy = ev.ingest_observations({"c0": v0_clean, "c1": v1_clean, "c2": v2_noisy}, preserve_other_cameras=False)
    ver_3cam = ev.assess_local_roi_change(roi_center, roi_radius, before_cursor=r_before, after_cursor=r_3cam_noisy)
    assert ver_3cam.decision == "unchanged", ver_3cam
    assert ver_3cam.metrics["agreeing_changed_cameras"] == 1
    assert ver_3cam.metrics["evaluated_camera_count"] == 3
    assert set(ver_3cam.metrics["per_camera"].keys()) == {"c0", "c1", "c2"}
    assert ver_3cam.metrics["per_camera"]["c2"]["changed"] is True
    assert ver_3cam.metrics["per_camera"]["c0"]["changed"] is False

    # 4. 2-camera 1-vs-1 conflict (c0 clean, c2 noisy) -> conservatively returns `unknown` with `multi_view_conflict=True`!
    ver_2cam_tie = ev.assess_local_roi_change(
        roi_center, roi_radius, before_cursor=r_before, after_cursor=r_3cam_noisy, camera_ids=["c0", "c2"]
    )
    assert ver_2cam_tie.decision == "unknown", ver_2cam_tie
    assert ver_2cam_tie.metrics["multi_view_conflict"] is True


def test_multiview_lifecycle_conflict_downgrades_to_unknown_and_runtime_wiring() -> None:
    """Adversarial (d): Multi-view lifecycle conflict -> `unknown`; EvidenceSceneRuntime exposes lifecycle/projection/ROI cleanly."""
    from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput

    k = np.array([[150.0, 0.0, 64.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]])
    mug = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.09), (210, 65, 55))
    cam_a = (0.0, -0.45, 0.55)
    q_a = _look_at_quat_opengl(cam_a, (0.0, 0.0, 0.05))
    cam_b = (0.45, 0.0, 0.55)
    q_b = _look_at_quat_opengl(cam_b, (0.0, 0.0, 0.05))

    va0 = _render_scene(camera_id="cam_a", observation_id="mv_a0", cam_pos=cam_a, cam_quat_wxyz=q_a, intrinsics=k, boxes=[mug], observation_ns=100)
    vb0 = _render_scene(camera_id="cam_b", observation_id="mv_b0", cam_pos=cam_b, cam_quat_wxyz=q_b, intrinsics=k, boxes=[mug], observation_ns=100)
    ev = SpatialRelationEvaluator("ws_mv_conflict")
    ev.register_baseline(
        {"cam_a": va0, "cam_b": vb0},
        entity_bindings={"mug": ("cam_a", _find_box_center_uv(va0, (0.0, 0.0, 0.09)))},
    )

    # Conflict 1: cam_a sees clear empty space (`clear_missing`) while cam_b sees foreground occluder (`saw_occluded`)!
    occ_for_b = ((0.18, 0.24, -0.15, 0.15, 0.0, 0.35), (75, 75, 80))
    va1_empty = _render_scene(camera_id="cam_a", observation_id="mv_a1", cam_pos=cam_a, cam_quat_wxyz=q_a, intrinsics=k, boxes=[], observation_ns=200)
    vb1_occ = _render_scene(camera_id="cam_b", observation_id="mv_b1", cam_pos=cam_b, cam_quat_wxyz=q_b, intrinsics=k, boxes=[occ_for_b], observation_ns=200)
    r1 = ev.ingest_observations({"cam_a": va1_empty, "cam_b": vb1_occ})
    lc_conf1 = ev.get_entity_lifecycle("mug", cursor=r1)
    assert lc_conf1.state == "unknown", lc_conf1
    assert lc_conf1.metrics.get("multi_view_conflict") is True

    # Conflict 2: cam_a sees clear empty space while cam_b still sees the mug (`verified`) -> MUST downgrade to `unknown`!
    vb2_still = _render_scene(camera_id="cam_b", observation_id="mv_b2", cam_pos=cam_b, cam_quat_wxyz=q_b, intrinsics=k, boxes=[mug], observation_ns=300)
    va2_empty = _render_scene(camera_id="cam_a", observation_id="mv_a2", cam_pos=cam_a, cam_quat_wxyz=q_a, intrinsics=k, boxes=[], observation_ns=300)
    r2 = ev.ingest_observations({"cam_a": va2_empty, "cam_b": vb2_still})
    lc_conf2 = ev.get_entity_lifecycle("mug", cursor=r2)
    assert lc_conf2.state == "unknown", lc_conf2
    assert lc_conf2.metrics.get("multi_view_conflict") is True

    # EvidenceSceneRuntime unified wiring check (lifecycle + pure-geometry projection + local ROI + reset)
    rt = EvidenceSceneRuntime("ws_rt_v361", voxel_size_m=0.008)
    h, w = 80, 100
    K_rt = np.array([[150.0, 0.0, 50.0], [0.0, 150.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = np.array(
        [
            [0.0, 1.0, 0.0, 0.30],
            [1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.60],
            [0.0, 0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )
    rgb0 = np.full((h, w, 3), 160, dtype=np.uint8)
    dep0 = np.full((h, w), 0.60, dtype=np.float32)
    dep0[34:46, 44:56] = 0.56  # Small 4cm-tall knob at (0.30, 0.00, 0.04)
    rgb0[34:46, 44:56] = np.array([70, 80, 90], dtype=np.uint8)
    f0 = RGBDFrameInput(camera_id="top", rgb_u8=rgb0, depth_m=dep0, intrinsics_3x3=K_rt, world_from_camera_4x4=T_wc)
    s0 = rt.ingest_rgbd_bundle(
        [f0],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        evidence_source="simulator",
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
        station_xyyaw=(0.0, 0.0, 0.0),
    )

    pub = rt.publish_entity_lifecycle("knob_0", (0.30, 0.00, 0.04), state="in_fov_verified", observing_camera_id="top")
    assert pub["lifecycle"]["state"] == "in_fov_verified"
    assert rt.store.snapshot().entity_lifecycles["knob_0"].state == "in_fov_verified"
    got = rt.get_entity_lifecycles(entity_id="knob_0")
    assert got["lifecycle"]["state"] == "in_fov_verified"

    rt.register_affordance_anchor("knob_0:turn", (0.30, 0.00, 0.04), entity_id="knob_0", kind="rotary_knob")
    proj_rt = rt.project_active_entities("top", include_affordances=True, query_points_xyz_m={"hover": (0.30, 0.00, 0.18)})
    assert any(e["point_id"] == "knob_0" and e["occlusion_status"] == "visible_surface" for e in proj_rt["entities"])
    assert any(a["point_id"] == "knob_0:turn" for a in proj_rt["affordances"])
    assert proj_rt["query_points"][0]["occlusion_status"] == "free_space"

    # Raise knob by +18 mm and verify runtime `assess_local_roi_change` detects it!
    rgb1 = rgb0.copy()
    dep1 = dep0.copy()
    dep1[34:46, 44:56] = 0.542
    f1 = RGBDFrameInput(camera_id="top", rgb_u8=rgb1, depth_m=dep1, intrinsics_3x3=K_rt, world_from_camera_4x4=T_wc)
    s1 = rt.ingest_rgbd_bundle(
        [f1],
        clock_id="sim-clk",
        observation_ns=20_000_000,
        evidence_source="simulator",
        stride=1,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
    )
    roi_rt = rt.assess_local_roi_change(
        (0.30, 0.00, 0.045),
        0.030,
        before_cursor=s0["cursor"],
        after_cursor=s1["cursor"],
    )
    assert roi_rt["decision"] == "changed", roi_rt
    assert roi_rt["depth_delta_m"] is not None and roi_rt["depth_delta_m"] >= 0.015

    # Reset clears lifecycles and rejects pre-reset ROI cursor with RevisionConflict
    rt.reset(reason="boundary")
    assert rt.get_entity_lifecycles()["lifecycles"] == {}
    with pytest.raises(RevisionConflict):
        rt.assess_local_roi_change((0.30, 0.00, 0.045), 0.030, before_cursor=s0["cursor"])
