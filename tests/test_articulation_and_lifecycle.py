"""Multi-station entity lifecycles, 2D projection, local 3D ROI micro-change, and prismatic/revolute articulation."""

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
import math
import time
from evidencescene.client import SceneClient
from evidencescene.protocol import (
    IngestConfig,
    ReanchorFixtureSpec,
    RevoluteFixtureSpec,
    RobotState,
)
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric.clearance_field import Capsule3D, mask_points_in_world_capsules
from evidencescene.volumetric.entity_graph import CalibratedViewAdapter, build_volumetric_entity_graph
from evidencescene.spatial_runtime import Capsule3D, OrientedBox3D, PlaneHint
from evidencescene.spatial_state import EntityLifecycleRecord, SceneCapacityError, SceneStore
import os
from evidencescene.service import SceneService
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    SupportingObservation,
    quat_wxyz_to_rotation_matrix,
    reconstruct_region_from_rgbd,
)
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D
from dataclasses import replace
from scipy import ndimage
from evidencescene.spatial_relations.geometry import _inward_inset_polygon_xy
from evidencescene.spatial_runtime import EntityMaskHint2D, PlaneHint
from evidencescene.volumetric import Capsule3D
from evidencescene.volumetric.tracking_4d import _scan_workspace_clusters
from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd

from evidencescene.protocol.requests import ArticulationQueryParams


# --- Consolidated from test_v36_spatial_capabilities.py ---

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
    assert analyzer.assess_revolute_articulation("door_left", cursor=r0).decision == "unavailable"
    r0_reg = ev.store.snapshot().cursor
    assert analyzer.assess_revolute_articulation("door_left", cursor=r0_reg).decision == "closed"
    assert analyzer.assess_revolute_articulation("door_right", cursor=r0_reg).decision == "closed"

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

    # The knob at z=0.04 is genuinely measured by `top` (depth 0.56 m from a camera at
    # z=0.60), so a verified state is corroborable here and `fov_status` must be stated
    # explicitly rather than defaulted.
    pub = rt.publish_entity_lifecycle(
        "knob_0",
        (0.30, 0.00, 0.04),
        state="in_fov_verified",
        fov_status="in_fov",
        observing_camera_id="top",
    )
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



# --- Consolidated from test_v45_rim_pinch_vo_fixtures_and_capsules.py ---

def _look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _se3_from_xyyaw(dx: float, dy: float, dz: float, yaw_deg: float) -> np.ndarray:
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[0, 3], T[1, 3], T[2, 3] = dx, dy, dz
    return T


def _render_textured_door_room(
    camera_id: str,
    *,
    T_wc_true: np.ndarray,
    T_wc_reported: np.ndarray | None = None,
    hinge_w: tuple[float, float, float],
    door_len: float = 0.28,
    door_h: float = 0.38,
    door_open_deg: float = 0.0,
    pose_source: str = "calibrated_known",
    blank_room: bool = False,
    width: int = 240,
    height: int = 180,
    fx: float = 220.0,
    fy: float = 220.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, tuple[int, int] | None]:
    """Raytrace a textured 3D static room (high SIFT + 6-DoF Schur observability) plus a rotating hinged door panel."""
    cx_p, cy_p = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx_p], [0.0, fy, cy_p], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.asarray(T_wc_true, dtype=np.float64).reshape(4, 4)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx_p) / fx, (vv - cy_p) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    if blank_room:
        # Pure featureless plane (Schur rank < 6, zero SIFT texture -> guaranteed VO abstention!)
        depth = np.full((height, width), 1.5, dtype=np.float32)
        rgb = np.full((height, width, 3), 180, dtype=np.uint8)
        return (
            CalibratedRGBDFrame(
                camera_id=camera_id,
                rgb_u8=rgb,
                depth_m=depth,
                intrinsics_3x3=K,
                world_from_camera_4x4=T if T_wc_reported is None else T_wc_reported,
                pose_source=pose_source,
                observation_ns=observation_ns,
            ),
            None,
        )

    # Richly textured non-planar static 3D blocks + floor + back/side walls -> full 6-DoF Schur rank = 6!
    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (0.0 - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    hit_x = ori[0] + t_best * dirs_w[:, 0]
    hit_y = ori[1] + t_best * dirs_w[:, 1]
    hit_z = np.zeros_like(hit_x)
    base_col = np.full((len(dirs_w), 3), (150, 155, 160), dtype=np.float64)

    static_boxes = [
        # Left back wall + right angled cabinet + overhead beam + 4 textured floor/table landmarks
        ((-0.65, -0.35, 0.55, 0.95, 0.0, 0.72), (165, 115, 80)),
        ((-0.25, 0.15, 0.75, 1.05, 0.0, 0.65), (95, 145, 175)),
        ((0.75, 1.15, 0.45, 0.95, 0.0, 0.70), (145, 165, 95)),
        ((-0.55, -0.25, 0.05, 0.35, 0.0, 0.34), (195, 90, 95)),
        ((0.80, 1.05, -0.15, 0.18, 0.0, 0.36), (110, 120, 195)),
        ((-0.15, 0.25, 0.25, 0.55, 0.0, 0.26), (185, 155, 70)),
        # Door jamb pillar right at hinge
        ((hinge_w[0] - 0.06, hinge_w[0], hinge_w[1] - 0.04, hinge_w[1] + 0.04, 0.0, door_h + 0.06), (120, 95, 75)),
    ]
    for (x0, x1, y0, y1, z0, z1), col in static_boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        px = ori[0] + tmin * dirs_w[:, 0]
        py = ori[1] + tmin * dirs_w[:, 1]
        pz = ori[2] + tmin * dirs_w[:, 2]
        hit_x = np.where(hit, px, hit_x)
        hit_y = np.where(hit, py, hit_y)
        hit_z = np.where(hit, pz, hit_z)
        base_col[hit] = col

    # Add deterministic multi-frequency 3D world-locked texture pattern so SIFT finds abundant high-contrast keypoints!
    fin_hit = np.isfinite(hit_x) & np.isfinite(hit_y) & np.isfinite(hit_z)
    hx_s = np.where(fin_hit, hit_x, 0.0)
    hy_s = np.where(fin_hit, hit_y, 0.0)
    hz_s = np.where(fin_hit, hit_z, 0.0)
    tex = np.where(
        fin_hit,
        42.0 * np.sin(38.0 * hx_s + 21.0 * hy_s) * np.cos(33.0 * hy_s - 29.0 * hz_s)
        + 28.0 * np.cos(67.0 * hx_s - 53.0 * hz_s) * np.sin(59.0 * hy_s + 41.0 * hx_s)
        + 18.0 * np.sign(np.sin(24.0 * hx_s) * np.sin(24.0 * hy_s) * np.cos(24.0 * hz_s + 0.4)),
        0.0,
    )
    rgb = np.clip(base_col + tex[:, None] * np.array([1.0, 0.85, 0.70]), 15, 245).astype(np.uint8)

    # Intersect rotating door panel (thickness 2.4 cm, hinged at `hinge_w`, rotated by `-door_open_deg` toward front -Y)
    ang = math.radians(-door_open_deg)  # closed along +X; swings toward camera (-Y)
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux
    h0 = np.asarray(hinge_w, dtype=np.float64)
    # Transform rays into door-local frame (x along panel, y normal to panel, z vertical)
    R_d = np.array([[ux, nx, 0.0], [uy, ny, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ori_l = (ori - h0) @ R_d
    dirs_l = dirs_w @ R_d
    inv_dl = np.where(np.abs(dirs_l) > 1e-9, 1.0 / np.where(np.abs(dirs_l) > 1e-9, dirs_l, 1.0), np.inf)
    dmin = np.array([0.0, -0.012, 0.01], dtype=np.float64)
    dmax = np.array([door_len, 0.012, door_h], dtype=np.float64)
    t1d = (dmin - ori_l) * inv_dl
    t2d = (dmax - ori_l) * inv_dl
    tmind = np.max(np.minimum(t1d, t2d), axis=1)
    tmaxd = np.min(np.maximum(t1d, t2d), axis=1)
    hit_door = (tmaxd >= np.maximum(tmind, 0.05)) & (tmind < t_best)
    t_best = np.where(hit_door, tmind, t_best)
    rgb[hit_door] = (205, 165, 115)

    # Compute pixel UV of the door panel center point for registration
    mid_w = h0 + np.array([0.55 * door_len * ux, 0.55 * door_len * uy, 0.50 * door_h], dtype=np.float64)
    T_inv = np.linalg.inv(T)
    mid_c = T_inv[:3, :3] @ mid_w + T_inv[:3, 3]
    panel_uv: tuple[int, int] | None = None
    if mid_c[2] > 0.05:
        u_m = int(round(fx * mid_c[0] / mid_c[2] + cx_p))
        v_m = int(round(fy * mid_c[1] / mid_c[2] + cy_p))
        if 3 <= u_m < width - 3 and 3 <= v_m < height - 3:
            panel_uv = (u_m, v_m)

    depth_m = np.where(np.isfinite(t_best) & (t_best <= 4.5), t_best, 0.0).reshape(height, width).astype(np.float32)
    return (
        CalibratedRGBDFrame(
            camera_id=camera_id,
            rgb_u8=rgb.reshape(height, width, 3),
            depth_m=depth_m,
            intrinsics_3x3=K,
            world_from_camera_4x4=T if T_wc_reported is None else np.asarray(T_wc_reported, dtype=np.float64).reshape(4, 4),
            pose_source=pose_source,
            observation_ns=observation_ns,
        ),
        panel_uv,
    )


def test_v45_es_pnh_revolute_fixture_persists_across_vo_epoch_advance_and_abstain_reanchor() -> None:
    """es-pnh: SE(3) fixture transform across VO-admitted epoch advance (< 2 deg error) + explicit vo_abstained & fast re-anchor."""
    hinge_0 = (0.32, 0.28, 0.02)
    T_cam0 = _look_at((0.28, -0.58, 0.42), (0.35, 0.35, 0.22))

    # Epoch 0: closed door (0 deg)
    f0, uv0 = _render_textured_door_room("head", T_wc_true=T_cam0, hinge_w=hinge_0, door_open_deg=0.0, observation_ns=1_000_000)
    assert uv0 is not None

    # Base moves rigidly by (+0.14 m X, +0.06 m Y, +8 deg yaw) -> local epoch-1 coordinate frame shifts by inv(T_base)!
    T_base_motion = _se3_from_xyyaw(0.14, 0.06, 0.0, 8.0)
    T_new_from_old = np.linalg.inv(T_base_motion)
    T_cam1_true_in_old = T_base_motion @ T_cam0
    # In epoch-1 base-centric frame, camera is again at nominal `T_cam0`!
    T_cam1_nominal_in_new = T_cam0.copy()
    # VO query carries noisy prior near T_cam1_true_in_old (with slight 3 cm / 2 deg drift) OR nominal pose:
    # Here we test realistic base-centric VO alignment: frame arrives with `T_cam1_nominal_in_new`, VO aligns to `T_cam1_true_in_old`!
    f1_vo, _ = _render_textured_door_room(
        "head",
        T_wc_true=T_cam1_true_in_old,
        T_wc_reported=T_cam1_nominal_in_new,
        hinge_w=hinge_0,
        door_open_deg=38.0,
        pose_source="noisy_odometry",
        observation_ns=2_000_000,
    )
    f1_ingest, _ = _render_textured_door_room(
        "head",
        T_wc_true=T_cam1_true_in_old,
        T_wc_reported=T_cam1_nominal_in_new,
        hinge_w=hinge_0,
        door_open_deg=38.0,
        pose_source="calibrated_known",
        observation_ns=2_100_000,
    )

    # Expected hinge in epoch-1 base-centric frame
    h1_expected = T_new_from_old[:3, :3] @ np.asarray(hinge_0) + T_new_from_old[:3, 3]

    # Epoch 2: featureless blank frame triggers VO abstention; then ingest open 45 deg door and re-anchor!
    f2_blank, _ = _render_textured_door_room(
        "head",
        T_wc_true=T_cam1_true_in_old,
        T_wc_reported=T_cam1_nominal_in_new,
        hinge_w=hinge_0,
        pose_source="noisy_odometry",
        blank_room=True,
        observation_ns=3_000_000,
    )
    f2_ingest, _ = _render_textured_door_room(
        "head",
        T_wc_true=T_cam1_true_in_old,
        T_wc_reported=T_cam1_nominal_in_new,
        hinge_w=hinge_0,
        door_open_deg=45.0,
        pose_source="calibrated_known",
        observation_ns=3_100_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        scene = client.open_scene("es_pnh_door_vo")
        scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        reg = scene.writer.upsert_fixture(
            RevoluteFixtureSpec(
                fixture_id="room_door",
                camera_id="head",
                pixel_uv=uv0,
                hinge_xyz_m=hinge_0,
                hinge_axis="z",
                baseline_state="closed",
            )
        )
        assert reg.status == "registered" and reg.data["registered"] is True
        q0 = scene.queries.query_articulation("room_door")
        assert q0.status == "closed" and q0.opening_angle_rad is not None and abs(q0.opening_angle_rad) <= math.radians(2.0)

        # 1. VO admitted across move_base epoch advance (epoch 0 -> epoch 1)
        al1 = scene.queries.align_vo_frame(f1_vo)
        assert al1.method == "rgbd_icp_sift", al1
        rst1 = scene.reset(reason="move_base")
        assert rst1.cursor.epoch == 1
        assert rst1.data["fixture_bridge_status"] == "transformed_vo_admitted", rst1
        assert "room_door" in rst1.data["preserved_fixtures"]

        scene.writer.ingest_frames(
            [f1_ingest],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        q1 = scene.queries.query_articulation("room_door")
        assert q1.status in ("partially_open", "open"), q1
        assert q1.metrics["vo_transformed"] is True
        assert q1.hinge_xyz_m is not None
        hinge_err = float(np.linalg.norm(np.asarray(q1.hinge_xyz_m) - h1_expected))
        assert hinge_err <= 0.030, f"Transformed hinge error {hinge_err:.4f} m too large: {q1.hinge_xyz_m} vs {h1_expected}"
        assert q1.opening_angle_rad is not None
        ang_err_deg = abs(math.degrees(abs(q1.opening_angle_rad)) - 38.0)
        assert ang_err_deg <= 2.0, f"Expected < 2 deg opening angle error after VO transform, got {ang_err_deg:.2f} deg ({q1})"

        # 2. VO abstains on epoch reset (epoch 1 -> epoch 2) -> explicit reason='epoch_reset_vo_abstained' + fast re-anchor!
        al2 = scene.queries.align_vo_frame(f2_blank)
        assert al2.method == "abstained", al2
        rst2 = scene.reset(reason="move_base")
        assert rst2.cursor.epoch == 2
        assert rst2.data["fixture_bridge_status"] == "epoch_reset_vo_abstained", rst2

        scene.writer.ingest_frames(
            [f2_ingest],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        q2_ab = scene.queries.query_articulation("room_door")
        assert q2_ab.status == "unknown", q2_ab
        assert q2_ab.reason == "epoch_reset_vo_abstained", q2_ab

        # Fast seed-based re-anchoring (preserving fixture_id & closed baseline state)
        p_closed_ep1 = T_new_from_old[:3, :3] @ np.array([hinge_0[0] + 0.16, hinge_0[1], hinge_0[2] + 0.18]) + T_new_from_old[:3, 3]
        n_closed_ep1 = T_new_from_old[:3, :3] @ np.array([0.0, -1.0, 0.0])
        ra = scene.writer.upsert_fixture(
            ReanchorFixtureSpec(
                fixture_id="room_door",
                hinge_xyz_m=tuple(float(v) for v in h1_expected.tolist()),
                panel_xyz_m=tuple(float(v) for v in p_closed_ep1.tolist()),
                closed_panel_normal_xyz=tuple(float(v) for v in n_closed_ep1.tolist()),
            )
        )
        assert ra.data["reanchored"] is True and ra.data["baseline_state"] == "closed", ra
        q2_ok = scene.queries.query_articulation("room_door")
        assert q2_ok.status == "open", q2_ok
        assert q2_ok.metrics["reanchored"] is True
        assert q2_ok.opening_angle_rad is not None
        ang2_err = abs(math.degrees(abs(q2_ok.opening_angle_rad)) - 45.0)
        assert ang2_err <= 2.0, f"Expected < 2 deg error after fast re-anchor, got {ang2_err:.2f} deg ({q2_ok})"
    finally:
        client.close()



# --- Consolidated from test_v47_lru_eviction_revolute_and_swept_clearance.py ---

def _v47_lru_eviction_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _render_boxes_and_rot_boxes(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    rot_boxes: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, tuple[int, int, int], str]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 240.0,
    fy: float = 240.0,
    plane_z: float | None = 0.0,
    mount: str = "head",
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated pinhole raytracer supporting AABBs and yaw-rotated OBBs."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v47_lru_eviction_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    if plane_z is not None:
        dz = dirs_w[:, 2]
        t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    else:
        t_best = np.full(len(dirs_w), np.inf, dtype=np.float64)
    rgb = np.full((len(dirs_w), 3), (176, 178, 182), dtype=np.uint8)
    tag_ids = np.full(len(dirs_w), -1, dtype=np.int32)
    tag_names: list[str] = []
    tag_to_id: dict[str, int] = {}

    def _tid(tag: str) -> int:
        if tag not in tag_to_id:
            tag_to_id[tag] = len(tag_names)
            tag_names.append(tag)
        return tag_to_id[tag]

    for (x0, x1, y0, y1, z0, z1), col, tag in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best) & (tmin <= max_depth_m)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    for (bcx, bcy), (hx, hy), (z0, z1), yaw_rad, col, tag in rot_boxes:
        ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
        rel_o = ori - np.array([bcx, bcy, 0.0], dtype=np.float64)
        ori_l = np.array([ca * rel_o[0] + sa * rel_o[1], -sa * rel_o[0] + ca * rel_o[1], rel_o[2]], dtype=np.float64)
        dirs_l = np.column_stack(
            [
                ca * dirs_w[:, 0] + sa * dirs_w[:, 1],
                -sa * dirs_w[:, 0] + ca * dirs_w[:, 1],
                dirs_w[:, 2],
            ]
        )
        inv_dl = np.where(np.abs(dirs_l) > 1e-9, 1.0 / np.where(np.abs(dirs_l) > 1e-9, dirs_l, 1.0), np.inf)
        bmin_l = np.array([-hx, -hy, z0], dtype=np.float64)
        bmax_l = np.array([hx, hy, z1], dtype=np.float64)
        t1 = (bmin_l - ori_l) * inv_dl
        t2 = (bmax_l - ori_l) * inv_dl
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best) & (tmin <= max_depth_m)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    depth_m = np.where(np.isfinite(t_best) & (t_best <= max_depth_m), t_best, 0.0).reshape(height, width).astype(np.float32)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=0.03,
        max_depth_m=max_depth_m,
        mount=mount,
        observation_ns=observation_ns,
    )
    return frame, masks


def _door_rot_box(
    hinge_xy: tuple[float, float],
    length_m: float,
    thickness_m: float,
    z_range: tuple[float, float],
    angle_rad: float,
    rgb: tuple[int, int, int],
    tag: str,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, tuple[int, int, int], str]:
    """Create a yaw-rotated door panel box radiating from ``hinge_xy`` along ``angle_rad``."""
    cx = hinge_xy[0] + 0.5 * length_m * math.cos(angle_rad)
    cy = hinge_xy[1] + 0.5 * length_m * math.sin(angle_rad)
    return ((cx, cy), (0.5 * length_m, 0.5 * thickness_m), z_range, angle_rad, rgb, tag)


def test_v47_es_ojb_viewpoint_invariant_revolute_static_subtraction_radial_continuity_and_bimodal() -> None:
    """es-ojb (P1): static side-wall subtraction, <5 deg viewpoint invariance, robot capsule filter, radial continuity & bimodal fail-closed."""
    hinge = (0.30, 0.20, 0.20)
    door_len = 0.22
    door_t = 0.022
    z_rng = (0.04, 0.36)

    # Static outer cabinet side wall sitting near hinge at ~105 deg (front-left) + rear cabinet side wall (-90 deg)
    # Without baseline static subtraction, shifting camera toward the side wall caused false-positive open (>100 deg)!
    front_side_wall = _door_rot_box(
        hinge[:2], 0.24, 0.024, z_rng, math.radians(-105.0), (135, 130, 125), "static_side_wall"
    )
    rear_side_wall = _door_rot_box(
        hinge[:2], 0.24, 0.024, z_rng, math.radians(90.0), (130, 125, 120), "rear_cabinet_wall"
    )
    closed_door = _door_rot_box(hinge[:2], door_len, door_t, z_rng, 0.0, (195, 155, 105), "door")
    # Open door swung 52 deg outward toward -Y (`angle = -52 deg`, toward camera!)
    open_door_52 = _door_rot_box(hinge[:2], door_len, door_t, z_rng, math.radians(-52.0), (195, 155, 105), "door")

    # Viewpoints simulating large lateral base translations (+/- 30 cm in X)
    vp_center = ((0.38, -0.52, 0.24), (0.38, 0.18, 0.20))
    vp_left = ((0.06, -0.48, 0.24), (0.36, 0.16, 0.20))
    vp_right = ((0.68, -0.48, 0.24), (0.36, 0.16, 0.20))

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Untouched closed door adjacent to static side walls across 3 widely separated viewpoints
        sc = client.open_scene("v47_ojb_cabinet")
        f_base, m_base = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=vp_center[0],
            target=vp_center[1],
            rot_boxes=[closed_door, front_side_wall, rear_side_wall],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=1_000_000,
        )
        sc.writer.ingest_frames(
            [f_base],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ys_d, xs_d = np.nonzero(m_base["door"])
        reg = sc.writer.upsert_fixture(
            RevoluteFixtureSpec(
                fixture_id="right_door",
                camera_id="head",
                pixel_uv=(int(np.median(xs_d)), int(np.median(ys_d))),
                hinge_xyz_m=hinge,
                hinge_axis="z",
                baseline_state="closed",
            )
        )
        assert reg.status == "registered" and reg.data["registered"] is True

        closed_angles_deg: list[float] = []
        for idx_v, (cp, tgt) in enumerate((vp_center, vp_left, vp_right), start=1):
            f_v, _ = _render_boxes_and_rot_boxes(
                "head",
                cam_pos=cp,
                target=tgt,
                rot_boxes=[closed_door, front_side_wall, rear_side_wall],
                width=240,
                height=190,
                fx=270.0,
                fy=270.0,
                observation_ns=(idx_v + 1) * 1_000_000,
            )
            sc.writer.ingest_frames(
                [f_v],
                config=IngestConfig(enable_entity_graph=False),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            q_cl = sc.queries.query_articulation("right_door")
            assert q_cl.status == "closed", f"Closed door false-reported open at vp {idx_v}: {q_cl}"
            assert q_cl.opening_angle_rad is not None
            ang_deg = math.degrees(abs(float(q_cl.opening_angle_rad)))
            assert ang_deg <= 5.0, f"Closed door angle {ang_deg:.2f} deg exceeded 5 deg: {q_cl}"
            closed_angles_deg.append(ang_deg)
        assert (max(closed_angles_deg) - min(closed_angles_deg)) <= 5.0

        # (b) Door swung open 52 deg across 3 camera translations + robot arm inside the arc at -90 deg (masked by capsule!)
        arm_box = ((0.285, 0.315, 0.015, 0.045, 0.14, 0.26), (50, 90, 210), "robot_arm")
        arm_cap = Capsule3D((0.30, 0.015, 0.20), (0.30, 0.045, 0.20), 0.024)
        open_angles_deg: list[float] = []
        for idx_v, (cp, tgt) in enumerate((vp_center, vp_left, vp_right), start=1):
            f_op, _ = _render_boxes_and_rot_boxes(
                "head",
                cam_pos=cp,
                target=tgt,
                boxes=[arm_box],
                rot_boxes=[open_door_52, front_side_wall, rear_side_wall],
                width=240,
                height=190,
                fx=270.0,
                fy=270.0,
                observation_ns=(idx_v + 10) * 1_000_000,
            )
            sc.writer.ingest_frames(
                [f_op],
                config=IngestConfig(enable_entity_graph=False),
                plane_hint=PlaneHint.horizontal(0.0),
                robot_state=RobotState(link_capsules_world=(arm_cap,)),
            )
            q_op = sc.queries.query_articulation("right_door")
            assert q_op.status == "open", f"Open 52 deg door failed at vp {idx_v}: {q_op}"
            assert q_op.opening_angle_rad is not None
            ang_deg = math.degrees(abs(float(q_op.opening_angle_rad)))
            assert abs(ang_deg - 52.0) <= 5.0, f"Expected ~52 deg at vp {idx_v}, got {ang_deg:.2f} deg: {q_op}"
            assert q_op.metrics["robot_capsule_filtered_points"] > 0
            open_angles_deg.append(ang_deg)
        assert (max(open_angles_deg) - min(open_angles_deg)) <= 5.0, open_angles_deg

        # (c) Disconnected small wall patch ONLY at r_lever (no radial continuity from hinge) -> fail closed `unknown`!
        # Register clean baseline with only closed door, then replace door with a tiny detached post at r_lever & 60 deg!
        sc_disc = client.open_scene("v47_ojb_disconnected")
        f_c0, m_c0 = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=vp_center[0],
            target=vp_center[1],
            rot_boxes=[closed_door],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=1_000_000,
        )
        sc_disc.writer.ingest_frames(
            [f_c0],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ys_c0, xs_c0 = np.nonzero(m_c0["door"])
        assert sc_disc.writer.upsert_fixture(
            RevoluteFixtureSpec(
                fixture_id="door_disc",
                camera_id="head",
                pixel_uv=(int(np.median(xs_c0)), int(np.median(ys_c0))),
                hinge_xyz_m=hinge,
                hinge_axis="z",
                baseline_state="closed",
            )
        ).data["registered"]
        # Tiny detached post strictly at r_lever=0.11 m, angle=-60 deg (zero continuity from hinge!)
        px_d = hinge[0] + 0.11 * math.cos(math.radians(-60.0))
        py_d = hinge[1] + 0.11 * math.sin(math.radians(-60.0))
        detached_post = ((px_d - 0.015, px_d + 0.015, py_d - 0.015, py_d + 0.015, 0.04, 0.36), (140, 140, 140), "post")
        f_disc, _ = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=vp_center[0],
            target=vp_center[1],
            boxes=[detached_post],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=2_000_000,
        )
        sc_disc.writer.ingest_frames(
            [f_disc],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        q_disc = sc_disc.queries.query_articulation("door_disc")
        assert q_disc.status == "unknown", q_disc
        assert q_disc.reobservation_hint is not None

        # (d) Genuinely bimodal ambiguous continuous panels (two equal blades at -30 deg and -85 deg, neither at baseline) -> unknown!
        blade_a = _door_rot_box(hinge[:2], door_len, door_t, z_rng, math.radians(-30.0), (195, 155, 105), "b1")
        blade_b = _door_rot_box(hinge[:2], door_len, door_t, z_rng, math.radians(-85.0), (195, 155, 105), "b2")
        f_bimodal, _ = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=(0.56, -0.46, 0.24),
            target=(0.35, 0.08, 0.20),
            rot_boxes=[blade_a, blade_b],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=3_000_000,
        )
        sc_disc.writer.ingest_frames(
            [f_bimodal],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        q_bi = sc_disc.queries.query_articulation("door_disc")
        assert q_bi.status == "unknown", q_bi
        assert q_bi.reason == "revolute_panel_ambiguous_bimodal_clusters", q_bi
        assert q_bi.reobservation_hint is not None
    finally:
        client.close()



# --- Consolidated from test_v4_phase2_quality.py ---

def _look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x
    T[:3, 1] = y
    T[:3, 2] = z
    T[:3, 3] = c
    return T


def _rot_mat_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n)


def _render_opencv(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    obbs: list[tuple[tuple[float, float, float], tuple[float, float, float], np.ndarray, tuple[int, int, int]]] = (),
    hollow_rims: list[tuple[tuple[float, float, float], float, float, float, tuple[int, int, int]]] = (),
    width: int = 240,
    height: int = 180,
    fx: float = 210.0,
    fy: float = 210.0,
    plane_z: float | None = 0.0,
    plane_rgb: tuple[int, int, int] = (160, 160, 165),
    exclude_mask: np.ndarray | None = None,
) -> tuple[RGBDFrameInput, list[np.ndarray]]:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at_opencv(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    o_w = T[:3, 3]
    n_rays = len(dirs_w)

    best_t = np.full((n_rays,), np.inf, dtype=np.float64)
    best_rgb = np.full((n_rays, 3), plane_rgb, dtype=np.uint8)
    best_owner = np.full((n_rays,), -1, dtype=np.int32)

    def _update(t_hit: np.ndarray, valid: np.ndarray, col: tuple[int, int, int], owner: int) -> None:
        better = valid & (t_hit > 0.03) & (t_hit < best_t) & (t_hit < 5.0)
        if np.any(better):
            best_t[better] = t_hit[better]
            best_rgb[better] = np.asarray(col, dtype=np.uint8)
            best_owner[better] = owner

    if plane_z is not None:
        dz = dirs_w[:, 2]
        ok = np.abs(dz) > 1e-8
        t_p = np.where(ok, (float(plane_z) - o_w[2]) / np.where(ok, dz, 1.0), np.inf)
        _update(t_p, ok & (t_p > 0.03), plane_rgb, -1)

    def _box_hits(o_l: np.ndarray, d_l: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inv_d = np.where(np.abs(d_l) > 1e-12, 1.0 / np.where(np.abs(d_l) > 1e-12, d_l, 1.0), np.inf)
        t0 = (bmin[None, :] - o_l[None, :]) * inv_d
        t1 = (bmax[None, :] - o_l[None, :]) * inv_d
        tmin = np.minimum(t0, t1)
        tmax = np.maximum(t0, t1)
        par = np.abs(d_l) <= 1e-12
        out_p = par & ((o_l[None, :] < bmin[None, :]) | (o_l[None, :] > bmax[None, :]))
        tmin = np.where(par, -np.inf, tmin)
        tmax = np.where(par, np.inf, tmax)
        t_enter = np.max(tmin, axis=1)
        t_exit = np.min(tmax, axis=1)
        hit = (~np.any(out_p, axis=1)) & (t_exit >= np.maximum(t_enter, 0.03))
        t_hit = np.where(t_enter > 0.03, t_enter, t_exit)
        return t_hit, hit

    for idx, ((x0, x1, y0, y1, z0, z1), col) in enumerate(boxes):
        th, h = _box_hits(o_w, dirs_w, np.array([x0, y0, z0], dtype=np.float64), np.array([x1, y1, z1], dtype=np.float64))
        _update(th, h, col, idx)

    for idx, (c_xyz, h_xyz, R_o, col) in enumerate(obbs):
        c = np.asarray(c_xyz, dtype=np.float64)
        hh = np.asarray(h_xyz, dtype=np.float64)
        R = np.asarray(R_o, dtype=np.float64)
        th, h = _box_hits(R.T @ (o_w - c), dirs_w @ R, -hh, hh)
        _update(th, h, col, len(boxes) + idx)

    for idx, (bc_t, r_out, r_in, h_m, col) in enumerate(hollow_rims):
        bc = np.asarray(bc_t, dtype=np.float64)
        z_top = bc[2] + float(h_m)
        z_bot = bc[2]
        oid = len(boxes) + len(obbs) + idx
        dz = dirs_w[:, 2]
        ok_top = np.abs(dz) > 1e-9
        t_top = np.where(ok_top, (z_top - o_w[2]) / np.where(ok_top, dz, 1.0), np.inf)
        pt_top = o_w[None, :] + t_top[:, None] * dirs_w
        r_top = np.hypot(pt_top[:, 0] - bc[0], pt_top[:, 1] - bc[1])
        _update(t_top, ok_top & (t_top > 0.03) & (r_top >= r_in) & (r_top <= r_out), col, oid)
        oc_xy = o_w[:2] - bc[:2]
        d_xy = dirs_w[:, :2]
        A = d_xy[:, 0] ** 2 + d_xy[:, 1] ** 2
        B = 2.0 * (d_xy[:, 0] * oc_xy[0] + d_xy[:, 1] * oc_xy[1])
        for rr in (r_out, r_in):
            C = float(oc_xy[0] ** 2 + oc_xy[1] ** 2) - float(rr) ** 2
            disc = B * B - 4.0 * A * C
            ok = (disc >= 0.0) & (A > 1e-12)
            sq = np.sqrt(np.maximum(disc, 0.0))
            for sgn in (-1.0, 1.0):
                tc = np.where(ok, (-B + sgn * sq) / np.where(ok, 2.0 * A, 1.0), np.inf)
                zh = o_w[2] + tc * dirs_w[:, 2]
                _update(tc, ok & (tc > 0.03) & (zh >= z_bot) & (zh <= z_top), col, oid)

    depth_hw = np.where(np.isfinite(best_t), best_t, 0.0).reshape(height, width).astype(np.float32)
    rgb_hw = best_rgb.reshape(height, width, 3)
    owner_hw = best_owner.reshape(height, width)
    n_objs = len(boxes) + len(obbs) + len(hollow_rims)
    masks = [(owner_hw == i) for i in range(n_objs)]
    frame = RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=rgb_hw,
        depth_m=depth_hw,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        exclude_mask=exclude_mask,
    )
    return frame, masks


def _frame_to_obs(
    frame: RGBDFrameInput,
    *,
    observation_id: str,
    observation_ns: int = 100,
    camera_role: str = "static",
    clock_id: str = "rig",
) -> CalibratedCameraObservation:
    T = np.asarray(frame.world_from_camera_4x4, dtype=np.float64)
    q = _rot_mat_to_quat_wxyz(T[:3, :3])
    return CalibratedCameraObservation(
        camera_id=frame.camera_id,
        observation_id=observation_id,
        rgb=frame.rgb_u8,
        depth_m=frame.depth_m,
        intrinsics_matrix=frame.intrinsics_3x3,
        camera_position_m=(float(T[0, 3]), float(T[1, 3]), float(T[2, 3])),
        camera_quaternion_wxyz=q,
        sensor_clock_id=clock_id,
        observation_ns=observation_ns,
        camera_role=camera_role,
        camera_convention="opencv",
        exclude_mask=frame.exclude_mask,
    )


def test_wave2_revolute_plane_normal_cross_view_invariance() -> None:
    """Wave 2-1: 3D plane-normal fit eliminates front/back thickness angular drift across cameras (<= 1.0 deg)."""
    hinge = (0.0, -0.20, 0.16)
    width_m = 0.28
    half_thick = 0.014  # 2.8 cm thick door -> front vs back ray angle differs by ~5 deg without plane fit!

    def _door_obb(delta_rad: float):
        ang = 0.5 * math.pi + delta_rad  # closed extends along +Y
        cx = hinge[0] + 0.5 * width_m * math.cos(ang)
        cy = hinge[1] + 0.5 * width_m * math.sin(ang)
        R = np.array(
            [[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return ((cx, cy, 0.16), (0.5 * width_m, half_thick, 0.12), R, (175, 135, 95))

    # Closed baseline observed from front camera (+X side)
    f0, m0 = _render_opencv(
        "cam_front",
        cam_pos=(0.70, -0.05, 0.24),
        target=(0.0, -0.06, 0.16),
        obbs=[_door_obb(0.0)],
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
    )
    vs0, us0 = np.nonzero(m0[0])
    uv0 = (int(np.median(us0)), int(np.median(vs0)))
    ev = SpatialRelationEvaluator("rev_plane_ws")
    r0 = ev.register_baseline({"cam_front": _frame_to_obs(f0, observation_id="r0", observation_ns=100)})
    az = AffordanceAnalyzer(ev)
    assert az.register_revolute_fixture("door", camera_id="cam_front", panel_pixel_uv=uv0, hinge_xyz_m=hinge, cursor=r0)

    # Door swung open -82 deg (-1.4312 rad) toward +X, viewed from TWO opposite sides (left sees +Y face, right sees -Y face)!
    true_rad = math.radians(-82.0)
    f_side_a, _ = _render_opencv(
        "cam_a",
        cam_pos=(0.25, +0.42, 0.22),
        target=(0.14, -0.18, 0.16),
        obbs=[_door_obb(true_rad)],
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
    )
    f_side_b, _ = _render_opencv(
        "cam_b",
        cam_pos=(0.25, -0.78, 0.22),
        target=(0.14, -0.18, 0.16),
        obbs=[_door_obb(true_rad)],
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
    )
    r1 = ev.ingest_observations(
        {
            "cam_a": _frame_to_obs(f_side_a, observation_id="r1a", observation_ns=200),
            "cam_b": _frame_to_obs(f_side_b, observation_id="r1b", observation_ns=200),
        }
    )
    va = az.assess_revolute_articulation("door", cursor=r1, camera_ids=["cam_a"], publish_anchors=False)
    vb = az.assess_revolute_articulation("door", cursor=r1, camera_ids=["cam_b"], publish_anchors=False)
    assert va.decision == "open" and vb.decision == "open"
    assert va.metrics["angle_estimation_mode"] == "panel_plane_normal_3d", va.metrics
    assert vb.metrics["angle_estimation_mode"] == "panel_plane_normal_3d", vb.metrics
    drift_deg = abs(math.degrees(va.opening_angle_rad - vb.opening_angle_rad))
    assert drift_deg <= 1.0, f"Cross-camera thick-door drift {drift_deg:.2f} deg > 1.0 deg!"
    assert abs(math.degrees(va.opening_angle_rad) - (-82.0)) <= 1.5



# --- Consolidated from test_cap_physics_contracts.py ---

def test_es_017_edge_on_85deg_revolute_door_and_bimodal_fail_closed():
    """es-017: 85 deg edge-on vertical door resolves cleanly via Z-band slab; bimodal clutter stays unknown."""
    _, _, scene = open_in_process_scene("es_017_door")
    hinge = (0.0, 0.0, 0.20)
    r_lever = 0.18
    # Closed door extends along +X from hinge (x in [0.0, 0.22], y in [-0.012, 0.012], z in [0.04, 0.36])
    closed_boxes = [
        {"id": "door", "bounds": (0.0, 0.22, -0.012, 0.012, 0.04, 0.36), "rgb": (150, 110, 80)},
        {"id": "cabinet_side", "bounds": (-0.03, 0.0, 0.0, 0.26, 0.04, 0.36), "rgb": (120, 120, 120)},
    ]
    # Front-ish camera looking roughly along +Y so an 85-deg open door swings nearly edge-on toward camera
    cam_pos = (0.04, -0.68, 0.26)
    target = (0.08, 0.0, 0.20)
    f_closed, _ = render_box_scene_rgbd(
        camera_id="cam_front",
        cam_pos=cam_pos,
        target=target,
        boxes=closed_boxes,
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        observation_ns=1_000_000_000,
    )
    scene.writer.ingest_frames(
        [f_closed],
        config=IngestConfig(stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    proj_panel = f_closed.project_world_to_pixel((r_lever, 0.0, 0.20))
    assert proj_panel is not None
    scene.writer.upsert_fixture(
        RevoluteFixtureSpec(
            fixture_id="door_right",
            camera_id="cam_front",
            pixel_uv=(int(round(proj_panel[0])), int(round(proj_panel[1]))),
            hinge_xyz_m=hinge,
            hinge_axis="z",
            baseline_state="closed",
        )
    )

    # Open door to -85 deg (swinging outward toward -Y, nearly edge-on to cam_front at y=-0.68!)
    ang_open = -math.radians(85.0)
    c_a, s_a = math.cos(ang_open), math.sin(ang_open)
    panel_ctr = (0.11 * c_a, 0.11 * s_a, 0.20)
    open_boxes = [
        {
            "id": "door",
            "center": panel_ctr,
            "extents": (0.22, 0.020, 0.32),
            "yaw_rad": ang_open,
            "rgb": (150, 110, 80),
        },
        {"id": "cabinet_side", "bounds": (-0.03, 0.0, 0.0, 0.26, 0.04, 0.36), "rgb": (120, 120, 120)},
    ]
    f_open, _ = render_box_scene_rgbd(
        camera_id="cam_front",
        cam_pos=cam_pos,
        target=target,
        boxes=open_boxes,
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        observation_ns=2_000_000_000,
    )
    # Blank a horizontal stripe right around z=0.20 (the old 6 cm ribbon!) to verify Z-band slab recovery!
    # Middle rows of the 160px image cover z ~ 0.20 m.
    d_mod = f_open.depth_m.copy()
    d_mod[70:92, :] = 0.0
    f_open_sparse = replace(f_open, depth_m=d_mod)
    scene.writer.ingest_frames(
        [f_open_sparse],
        config=IngestConfig(stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    verdict = scene.queries.query_articulation("door_right")
    assert verdict.status == "open", verdict
    assert verdict.opening_angle_rad is not None
    assert abs(float(verdict.opening_angle_rad) - ang_open) < math.radians(8.0), verdict

    # Bimodal ambiguity control: two competing blades at -30 deg and -85 deg MUST still fail closed!
    ang_b = -math.radians(30.0)
    bimodal_boxes = [
        *open_boxes,
        {
            "id": "phantom_blade",
            "center": (0.11 * math.cos(ang_b), 0.11 * math.sin(ang_b), 0.20),
            "extents": (0.22, 0.020, 0.32),
            "yaw_rad": ang_b,
            "rgb": (150, 110, 80),
        },
    ]
    f_bi, _ = render_box_scene_rgbd(
        camera_id="cam_front",
        cam_pos=(0.30, -0.70, 0.35),
        target=(0.06, -0.06, 0.20),
        boxes=bimodal_boxes,
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        observation_ns=3_000_000_000,
    )
    scene.writer.ingest_frames(
        [f_bi],
        config=IngestConfig(stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    v_bi = scene.queries.query_articulation("door_right")
    assert v_bi.status == "unknown", v_bi
    assert v_bi.reason == "revolute_panel_ambiguous_bimodal_clusters"


def test_read_only_query_articulation_revolute_prismatic_stateless_and_registered() -> None:
    """Unified read-only query_articulation works statelessly from entity_states_3d + before_cursor AND delegates registered fixtures."""
    svc, _, scene = open_in_process_scene("unified_artic_ro")
    try:
        # 1. Stateless Revolute Door: closed -> swung open 50 deg around vertical hinge at (0.0, 0.0, 0.18)
        hinge = (0.0, 0.0, 0.18)
        closed_boxes = [
            {"id": "door_panel", "center": (0.11, 0.0, 0.18), "extents": (0.22, 0.024, 0.28), "yaw_rad": 0.0, "rgb": (175, 130, 85)},
            {"id": "drawer_box", "center": (-0.22, 0.0, 0.08), "extents": (0.14, 0.12, 0.10), "yaw_rad": 0.0, "rgb": (95, 125, 175)},
        ]
        f0, m0 = render_box_scene_rgbd(
            camera_id="cam_front",
            cam_pos=(0.0, -0.78, 0.36),
            target=(-0.04, 0.0, 0.14),
            boxes=closed_boxes,
            width=200,
            height=160,
            fx=210.0,
            fy=210.0,
            observation_ns=1_000_000_000,
        )
        r0 = scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["door_panel"], entity_id_hint="door_panel"),
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["drawer_box"], entity_id_hint="drawer_box"),
            ],
        )
        c0 = r0.cursor

        # Single-frame unregistered query: honest unknown status, valid 3D contact_xyz_m & pull_direction_xyz!
        q_door0 = scene.queries.query_articulation("door_panel", ArticulationQueryParams(hinge_xyz_m=hinge, axis_xyz=(0.0, 0.0, 1.0)))
        assert q_door0.kind == "revolute" and q_door0.registered is False
        assert q_door0.status == "unknown"
        assert q_door0.contact_xyz_m is not None and q_door0.pull_direction_xyz is not None
        assert abs(q_door0.pull_direction_xyz[1]) > 0.85

        q_drw0 = scene.queries.query_articulation("drawer_box", ArticulationQueryParams(kind="prismatic", axis_xyz=(0.0, -1.0, 0.0)))
        assert q_drw0.kind == "prismatic" and q_drw0.status == "unknown"
        assert q_drw0.contact_xyz_m is not None and q_drw0.pull_direction_xyz is not None and q_drw0.pull_direction_xyz[1] < -0.9

        # Frame 1: door swings open -50 deg toward camera; drawer pulls out -0.11 m toward camera!
        ang = -math.radians(50.0)
        open_boxes = [
            {
                "id": "door_panel",
                "center": (0.11 * math.cos(ang), 0.11 * math.sin(ang), 0.18),
                "extents": (0.22, 0.024, 0.28),
                "yaw_rad": ang,
                "rgb": (175, 130, 85),
            },
            {
                "id": "drawer_box",
                "center": (-0.22, -0.11, 0.08),
                "extents": (0.14, 0.12, 0.10),
                "yaw_rad": 0.0,
                "rgb": (95, 125, 175),
            },
        ]
        f1, m1 = render_box_scene_rgbd(
            camera_id="cam_front",
            cam_pos=(0.0, -0.78, 0.36),
            target=(-0.04, -0.05, 0.14),
            boxes=open_boxes,
            width=200,
            height=160,
            fx=210.0,
            fy=210.0,
            observation_ns=2_000_000_000,
        )
        scene.writer.ingest_frames(
            [f1],
            config=IngestConfig(enable_entity_graph=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m1["door_panel"], entity_id_hint="door_panel"),
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m1["drawer_box"], entity_id_hint="drawer_box"),
            ],
        )
        # Stateless revolute delta with before_cursor (works with shorthand cursor too!)
        q_door1 = scene.queries.query_articulation("door_panel", ArticulationQueryParams(hinge_xyz_m=hinge, axis_xyz=(0.0, 0.0, 1.0), before_cursor={"epoch": c0.epoch, "revision": c0.revision}))
        assert q_door1.kind == "revolute" and q_door1.status == "open", q_door1
        assert q_door1.opening_angle_rad is not None
        assert abs(math.degrees(q_door1.opening_angle_rad) - 50.0) <= 10.0, q_door1

        # Stateless prismatic delta with before_cursor
        q_drw1 = scene.queries.query_articulation("drawer_box", ArticulationQueryParams(kind="prismatic", axis_xyz=(0.0, -1.0, 0.0), before_cursor=c0))
        assert q_drw1.kind == "prismatic" and q_drw1.status == "open", q_drw1
        assert q_drw1.opening_m is not None
        assert abs(float(q_drw1.opening_m) - 0.11) <= 0.025, q_drw1

        # Missing unknown fixture -> honest unavailable
        q_miss = scene.queries.query_articulation("nonexistent_hinge")
        assert q_miss.status == "unavailable"
    finally:
        svc.shutdown()


