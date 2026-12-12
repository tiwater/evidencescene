"""Pillar 2 3D swept clearance, held-OBB bounds, robot link capsules, far-plane semantics, unified frames, and tool-tip clearance."""

from __future__ import annotations

import math
import numpy as np
import pytest
from tests._scene_helpers import assert_unverified_contact

from evidencescene.spatial_runtime import EvidenceSceneRuntime, RGBDFrameInput
from evidencescene.volumetric.clearance_field import Capsule3D
from evidencescene.volumetric.entity_graph import OrientedBox3D
import cv2
from evidencescene.contact_verification import CalibratedDepthRayView
from evidencescene.primitives.calibrated_frame import (
    LIFT_EVACUATION_CONTRACT_VERSION,
    TOOL_TIP_CLEARANCE_CONTRACT_VERSION,
    clear_undistort_remap_cache,
    get_undistort_remap_cache_stats,
)
from evidencescene.spatial_relations import CalibratedCameraObservation
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.spatial_state import RevisionConflict
from evidencescene.volumetric import CalibratedViewAdapter
from dataclasses import replace
import os
import time
from _latency_budget import latency_budget_scale
from typing import Sequence
from evidencescene.contact_verification import ContactObservationInput
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    reconstruct_region_from_rgbd,
)
from scipy.spatial.transform import Rotation as _Rot
from evidencescene.spatial_state import EntityLifecycleRecord, RevisionConflict
from evidencescene.volumetric import (
    Capsule3D,
    OrientedBox3D,
    PrecisionFeature3D,
)
from typing import Any
from evidencescene.client import SceneClient
from evidencescene.protocol import (
    CorridorQuery,
    GripperSpec,
    HoldEntity,
    IngestConfig,
    ReceptacleSpec,
    RegionMergeParams,
    ReleaseEntity,
    RobotState,
    SweptPathQuery,
    ToolTipQuery,
    TrackConfig,
    WholeArmTrajectoryQuery,
)
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric import EntityMaskHint2D
from evidencescene.volumetric.clearance_field import Capsule3D, mask_points_in_world_capsules
from evidencescene.volumetric.entity_graph import CalibratedViewAdapter, build_volumetric_entity_graph
from evidencescene.spatial_runtime import Capsule3D, OrientedBox3D, PlaneHint
from evidencescene.spatial_state import EntityLifecycleRecord, SceneCapacityError, SceneCursor, SceneStore
from evidencescene.primitives import CalibratedRGBDFrame
from evidencescene.spatial_runtime import Capsule3D, PlaneHint
from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.service import SceneService
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    SupportingObservation,
    quat_wxyz_to_rotation_matrix,
    reconstruct_region_from_rgbd,
)
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D
from scipy import ndimage
from evidencescene.spatial_relations.geometry import _inward_inset_polygon_xy
from evidencescene.spatial_runtime import EntityMaskHint2D, PlaneHint
from evidencescene.volumetric import Capsule3D
from evidencescene.volumetric.tracking_4d import _scan_workspace_clusters
from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

from evidencescene.protocol.requests import ContactProposalParams


# --- Consolidated from test_v4_clearance_hardening.py ---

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


def _render_frame(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    width: int = 160,
    height: int = 160,
    fx: float = 200.0,
    fy: float = 200.0,
    plane_z: float = 0.0,
    exclude_mask: np.ndarray | None = None,
) -> RGBDFrameInput:
    cx, cy = 0.5 * width, 0.5 * height
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at_opencv(cam_pos, target)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    dirs_w = dirs_c @ T[:3, :3].T
    origin = T[:3, 3]

    nz = dirs_w[..., 2]
    hit_p = nz < -1e-6
    t_p = np.where(hit_p, (plane_z - origin[2]) / np.where(hit_p, nz, -1.0), np.inf)
    best_t = np.where(hit_p & (t_p > 0.05) & (t_p < 4.5), t_p, np.inf)
    rgb = np.full((height, width, 3), 140, dtype=np.uint8)

    for (x0, x1, y0, y1, z0, z1), col in boxes:
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), 1e12)
        t0 = (bmin[None, None, :] - origin[None, None, :]) * inv_d
        t1 = (bmax[None, None, :] - origin[None, None, :]) * inv_d
        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < best_t) & (tmin < 4.5)
        best_t = np.where(hit, tmin, best_t)
        rgb[hit] = col

    depth = np.where(np.isfinite(best_t), best_t, np.nan).astype(np.float32)
    return RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        exclude_mask=exclude_mask,
    )


def test_exclude_initial_tool_volume_clears_unmasked_gripper_self_voxels_without_hiding_obstacles_or_blind_pockets():
    """Opt-in exclude_initial_tool_volume avoids waypoints[0] gripper self-block while staying physically honest."""
    # Simulated unmasked gripper pixels at waypoints[0] = (-0.12, 0.0, 0.22) + external wall at x = +0.14
    gripper_self_box = ((-0.14, -0.10, -0.02, 0.02, 0.20, 0.24), (80, 80, 90))
    external_wall = ((0.12, 0.18, -0.08, 0.08, 0.0, 0.34), (210, 60, 40))

    f0 = _render_frame(
        "overhead",
        cam_pos=(0.0, -0.45, 0.80),
        target=(0.0, 0.0, 0.16),
        boxes=[gripper_self_box, external_wall],
    )
    rt = EvidenceSceneRuntime(frame_id="world")
    rt.ingest_frames([f0], clock_id="rig", observation_ns=10_000_000, stride=1, enable_entity_graph=False, enable_clearance_field=True)

    tool_cap = Capsule3D((0.0, 0.0, -0.01), (0.0, 0.0, 0.01), radius_m=0.022)
    wp_start = (-0.12, 0.0, 0.22)
    wp_clear_end = (0.04, 0.0, 0.22)
    wp_wall_end = (0.15, 0.0, 0.22)

    # 1. Default (exclude_initial_tool_volume=False): unmasked gripper at waypoints[0] triggers step-0 self-block
    v_default = rt.check_swept_clearance([wp_start, wp_clear_end], tool_cap, step_m=0.01)
    assert v_default.decision == "blocked", v_default
    assert v_default.safe_travel_fraction == 0.0, v_default
    assert v_default.metrics["excluded_tool_voxel_count"] == 0

    # 2. Opt-in (exclude_initial_tool_volume=True): excludes gripper self-voxels at waypoints[0] -> clear!
    v_clear = rt.check_swept_clearance(
        [wp_start, wp_clear_end],
        tool_cap,
        step_m=0.01,
        exclude_initial_tool_volume=True,
    )
    assert v_clear.decision == "clear", v_clear
    assert v_clear.safe_travel_fraction == 1.0
    assert v_clear.metrics["excluded_tool_voxel_count"] > 0

    # 3. Safety negative control: downstream external obstacle is STILL strictly caught as `blocked`!
    v_blocked = rt.check_swept_clearance(
        [wp_start, wp_wall_end],
        tool_cap,
        step_m=0.01,
        exclude_initial_tool_volume=True,
    )
    assert v_blocked.decision == "blocked", v_blocked
    assert v_blocked.safe_travel_distance_m > 0.10, v_blocked
    assert v_blocked.first_blocking_xyz_m is not None and v_blocked.first_blocking_xyz_m[0] >= 0.10

    # 4. Safety negative control: unobserved blind pocket at waypoints[0] (exclude_mask, 0 self-voxels)
    #    MUST STILL report `unknown` + reobservation_hint even when exclude_initial_tool_volume=True!
    excl_all = np.ones((160, 160), dtype=np.bool_)
    f_blind = _render_frame(
        "overhead",
        cam_pos=(0.0, -0.45, 0.80),
        target=(0.0, 0.0, 0.16),
        boxes=[],
        exclude_mask=excl_all,
    )
    rt_blind = EvidenceSceneRuntime(frame_id="world")
    rt_blind.ingest_frames([f_blind], clock_id="rig", observation_ns=10_000_000, stride=1, enable_entity_graph=False, enable_clearance_field=True)
    v_blind = rt_blind.check_swept_clearance(
        [wp_start, wp_clear_end],
        tool_cap,
        step_m=0.01,
        exclude_initial_tool_volume=True,
    )
    assert v_blind.decision == "unknown", v_blind
    assert v_blind.metrics["excluded_tool_voxel_count"] == 0
    assert v_blind.reobservation_hint is not None


def test_held_obb_frame_world_vs_tool_and_large_offset_warning():
    """Verify held_obb_frame='world' conversion, tool-frame >0.5m warning, and strict obstacle detection."""
    # Place scene far from origin (x=0.60, y=0.20) so a world-frame OBB has norm > 0.63m > 0.5m!
    held_world_xyz = (0.60, 0.20, 0.24)
    held_box = ((0.58, 0.62, 0.18, 0.22, 0.21, 0.27), (40, 160, 210))
    obstacle_pillar = ((0.79, 0.85, 0.15, 0.25, 0.0, 0.36), (220, 50, 40))

    f0 = _render_frame(
        "cam",
        cam_pos=(0.68, -0.35, 0.88),
        target=(0.68, 0.14, 0.18),
        boxes=[held_box, obstacle_pillar],
    )
    rt = EvidenceSceneRuntime(frame_id="world")
    rt.ingest_frames([f0], clock_id="rig", observation_ns=10_000_000, stride=1, enable_entity_graph=False, enable_clearance_field=True)

    # World-frame OrientedBox3D of the carried object (e.g. directly from Pillar 1 st3d.obb)
    held_obb_world = OrientedBox3D(
        center_xyz_m=held_world_xyz,
        extents_xyz_m=(0.04, 0.04, 0.06),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(0.0, 0.0, 1.0),
        up_alignment_cos=1.0,
    )
    # Tool pose rotated 90 deg around Z at waypoints[0] = (0.60, 0.20, 0.26)
    c90, s90 = math.cos(0.5 * math.pi), math.sin(0.5 * math.pi)
    T0 = np.array(
        [
            [c90, -s90, 0.0, 0.60],
            [s90, c90, 0.0, 0.20],
            [0.0, 0.0, 1.0, 0.26],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_clear = T0.copy()
    T_clear[1, 3] = 0.02  # Move along -Y in clear corridor
    T_hit = T0.copy()
    T_hit[0, 3] = 0.82    # Move along +X straight into obstacle_pillar

    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), radius_m=0.015)

    # 1. Mis-passing world-frame OBB under default held_obb_frame='tool' triggers non-silent metric warning!
    v_mis = rt.check_swept_clearance([T0, T_clear], tool_cap, held_obb=held_obb_world, step_m=0.01)
    assert v_mis.metrics["held_obb_frame"] == "tool"
    assert v_mis.metrics["held_obb_local_offset_m"] > 0.5
    assert "held_obb_frame_warning" in v_mis.metrics
    assert "held_obb_frame='world'" in v_mis.metrics["held_obb_frame_warning"]

    # 2. Explicit held_obb_frame='world' cleanly converts to tool-local relative to waypoints[0] -> clear!
    v_world_clear = rt.check_swept_clearance(
        [T0, T_clear],
        tool_cap,
        held_obb=held_obb_world,
        held_obb_frame="world",
        step_m=0.01,
    )
    assert v_world_clear.decision == "clear", v_world_clear
    assert v_world_clear.metrics["held_obb_frame"] == "world"
    assert v_world_clear.metrics["held_obb_local_offset_m"] < 0.05
    assert "held_obb_frame_warning" not in v_world_clear.metrics

    # 3. Same held_obb_frame='world' sweeping into external obstacle_pillar -> strictly blocked!
    v_world_blocked = rt.check_swept_clearance(
        [T0, T_hit],
        tool_cap,
        held_obb=held_obb_world,
        held_obb_frame="world",
        step_m=0.01,
    )
    assert v_world_blocked.decision == "blocked", v_world_blocked
    assert v_world_blocked.first_blocking_xyz_m is not None and v_world_blocked.first_blocking_xyz_m[0] >= 0.77

    # 4. Invalid held_obb_frame raises ValueError immediately
    with pytest.raises(ValueError, match="held_obb_frame"):
        rt.check_swept_clearance([T0, T_clear], tool_cap, held_obb=held_obb_world, held_obb_frame="camera")



# --- Consolidated from test_v4_unified_frame_and_tool_clearance.py ---

def _overhead_T(x: float = 0.0, y: float = 0.0, z: float = 0.70) -> np.ndarray:
    """OpenCV camera at (x, y, z) looking straight down (-Z world = +Z cam, +X cam = +X world, +Y cam = -Y world)."""
    return np.array(
        [
            [1.0, 0.0, 0.0, x],
            [0.0, -1.0, 0.0, y],
            [0.0, 0.0, -1.0, z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _render_overhead_boxes(
    *,
    width: int = 180,
    height: int = 140,
    fx: float = 200.0,
    fy: float = 200.0,
    cam_xyz: tuple[float, float, float] = (0.0, 0.0, 0.70),
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    table_z: float = 0.0,
    distortion_coeffs: tuple[float, ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render an overhead RGB-D image, optionally applying exact forward Brown-Conrady lens distortion."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _overhead_T(*cam_xyz)

    u_grid, v_grid = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    if distortion_coeffs:
        # For each raw distorted pixel (u_d, v_d), compute its exact undistorted normalized ray (x_n, y_n)!
        pts_d = np.stack([u_grid.ravel(), v_grid.ravel()], axis=-1).astype(np.float64).reshape(-1, 1, 2)
        undist_norm = cv2.undistortPoints(pts_d, K, np.asarray(distortion_coeffs, dtype=np.float64)).reshape(height, width, 2)
        xn = undist_norm[:, :, 0]
        yn = undist_norm[:, :, 1]
    else:
        xn = (u_grid - cx) / fx
        yn = (v_grid - cy) / fy

    # Ray directions in world frame: R @ [xn, yn, 1]^T; depth Z_cam == ray parameter t!
    dirs_w = np.stack([xn, -yn, -np.ones_like(xn)], axis=-1)
    o = T[:3, 3]

    depth = np.full((height, width), float(o[2] - table_z), dtype=np.float64)
    rgb = np.full((height, width, 3), 170, dtype=np.uint8)

    for (x0, x1, y0, y1, z0, z1), color in boxes:
        tmin = np.full((height, width), 0.05, dtype=np.float64)
        tmax = np.full((height, width), 3.0, dtype=np.float64)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = dirs_w[:, :, ax]
            o_ax = float(o[ax])
            safe = np.abs(d_ax) > 1e-9
            inv_d = np.where(safe, 1.0 / np.where(safe, d_ax, 1.0), 0.0)
            t1 = np.where(safe, (b0 - o_ax) * inv_d, np.where((o_ax >= b0) & (o_ax <= b1), -np.inf, np.inf))
            t2 = np.where(safe, (b1 - o_ax) * inv_d, np.where((o_ax >= b0) & (o_ax <= b1), np.inf, np.inf))
            tmin = np.maximum(tmin, np.minimum(t1, t2))
            tmax = np.minimum(tmax, np.maximum(t1, t2))
        hit = (tmax >= tmin) & (tmin < depth)
        if np.any(hit):
            depth = np.where(hit, tmin, depth)
            rgb[hit] = np.array(color, dtype=np.uint8)

    return rgb, depth.astype(np.float32), K, T


def test_es_12o_unified_frame_convergence_across_all_four_models() -> None:
    """CalibratedRGBDFrame seamlessly bridges RGBDFrameInput, CalibratedCameraObservation,
    CalibratedViewAdapter, and CalibratedDepthRayView (including OpenGL -> OpenCV canonicalization).
    """
    rgb, dep, K, T = _render_overhead_boxes(
        width=120,
        height=96,
        boxes=[((-0.04, 0.04, -0.04, 0.04, 0.0, 0.06), (210, 60, 50))],
    )
    cf = CalibratedRGBDFrame(
        camera_id="head",
        rgb_u8=rgb,
        depth_m=dep,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        mount="head",
        observation_id="obs_0",
        sensor_clock_id="sim",
        observation_ns=100,
    )

    # Round-trip all 4 legacy/specialized frame models through CalibratedRGBDFrame
    rgbd_in = RGBDFrameInput.from_calibrated_frame(cf)
    obs = CalibratedCameraObservation.from_calibrated_frame(cf)
    vol_v = CalibratedViewAdapter.from_calibrated_frame(cf)
    ray_v = CalibratedDepthRayView.from_calibrated_frame(cf)

    for obj in (rgbd_in, obs, vol_v, ray_v):
        back = CalibratedRGBDFrame.from_any(obj)
        assert back.camera_id == "head"
        assert np.allclose(back.world_from_optical_4x4, T, atol=1e-6)
        assert np.allclose(back.intrinsics_3x3, K, atol=1e-6)
        assert np.allclose(back.depth_m, dep, atol=1e-5)

    # OpenGL convention CalibratedCameraObservation (+X right, +Y up, -Z forward, identity quat looking down)
    obs_gl = CalibratedCameraObservation(
        camera_id="gl_top",
        observation_id="gl_0",
        rgb=rgb,
        depth_m=dep,
        intrinsics_matrix=K,
        camera_position_m=(0.0, 0.0, 0.70),
        camera_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
        sensor_clock_id="sim",
        observation_ns=100,
        camera_convention="opengl",
    )
    cf_gl = obs_gl.to_calibrated_frame()
    assert cf_gl.camera_convention == "opencv"
    assert np.allclose(cf_gl.world_from_optical_4x4, T, atol=1e-6)

    # EvidenceSceneRuntime.ingest_frames directly accepts CalibratedRGBDFrame AND CalibratedCameraObservation!
    rt = EvidenceSceneRuntime("world", scene_id="unified_frame_test")
    s1 = rt.ingest_frames([cf], clock_id="sim", observation_ns=100, stride=1, enable_entity_graph=True)
    assert s1["cursor"]["revision"] == 1
    assert len(s1["entity_states_3d"]) == 1
    s2 = rt.ingest_frames([obs_gl], clock_id="sim", observation_ns=200, stride=1, enable_entity_graph=True)
    assert s2["cursor"]["revision"] == 2
    assert len(s2["entity_states_3d"]) == 1


def test_es_12o_brown_conrady_distortion_cached_remap_and_3d_metric_recovery() -> None:
    """Brown-Conrady distortion_coeffs rectifies accurately into 3D world space using signature-cached remap tables,
    while undistorted frames incur zero remap cache calls.
    """
    clear_undistort_remap_cache()
    dist = (-0.38, 0.14, 0.004, -0.003, 0.0)
    true_cx, true_cy = 0.20, 0.13
    box = ((true_cx - 0.03, true_cx + 0.03, true_cy - 0.03, true_cy + 0.03, 0.0, 0.06), (220, 55, 50))
    rgb_d, dep_d, K, T = _render_overhead_boxes(
        width=200,
        height=160,
        fx=210.0,
        fy=210.0,
        boxes=[box],
        distortion_coeffs=dist,
    )
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    # 1. Undistorted frame incurs ZERO remap cache activity
    rt_zero = EvidenceSceneRuntime("world")
    rt_zero.ingest_frames(
        [RGBDFrameInput("cam0", rgb_d, dep_d, K, T, distortion_coeffs=(0.0, 0.0, 0.0, 0.0))],
        clock_id="sim",
        observation_ns=100,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    assert get_undistort_remap_cache_stats() == {"entries": 0, "max_entries": 128, "hits": 0, "misses": 0}
    # Without undistortion, strong barrel distortion biases off-center 3D position by > 1.2 cm!
    raw_st = next(iter(rt_zero.snapshot().entity_states_3d.values()))
    raw_err = float(np.hypot(raw_st.obb.center_xyz_m[0] - true_cx, raw_st.obb.center_xyz_m[1] - true_cy))
    assert raw_err > 0.010, f"Expected noticeable distortion bias without undistortion, got {raw_err:.4f} m"

    # 2. With distortion_coeffs: 1st call builds remap table (1 miss), next 4 calls reuse cached table (4 hits)!
    rt_rect = EvidenceSceneRuntime("world")
    for k in range(5):
        fr = CalibratedRGBDFrame(
            camera_id="cam0",
            rgb_u8=rgb_d,
            depth_m=dep_d,
            intrinsics_3x3=K,
            world_from_camera_4x4=T,
            distortion_coeffs=dist,
        )
        rt_rect.ingest_frames(
            [fr],
            clock_id="sim",
            observation_ns=100 + k * 33_000_000,
            stride=1,
            plane_hint=plane,
            enable_entity_graph=True,
            enable_clearance_field=False,
        )
    stats = get_undistort_remap_cache_stats()
    assert stats["misses"] == 1 and stats["hits"] == 4 and stats["entries"] == 1, stats

    rect_st = next(iter(rt_rect.snapshot().entity_states_3d.values()))
    rect_err = float(np.hypot(rect_st.obb.center_xyz_m[0] - true_cx, rect_st.obb.center_xyz_m[1] - true_cy))
    assert rect_err <= 0.006, f"Rectified 3D centroid error too large: {rect_err:.5f} m (raw={raw_err:.5f} m)"


def test_es_12o_verify_tool_tip_clearance_tri_state_conflict_and_historical_cursor() -> None:
    """verify_tool_tip_clearance strictly distinguishes observed_free / occupied / occluded_unknown / multi_view_conflict."""
    rt = EvidenceSceneRuntime("world", scene_id="tool_tip_ws")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    box = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.07), (210, 60, 50))
    canopy = ((0.10, 0.22, -0.06, 0.06, 0.24, 0.26), (70, 75, 85))
    rgb1, dep1, K1, T1 = _render_overhead_boxes(boxes=[box, canopy])
    f1 = CalibratedRGBDFrame("head", depth_m=dep1, intrinsics_3x3=K1, world_from_camera_4x4=T1, rgb_u8=rgb1, mount="head")
    s1 = rt.ingest_frames([f1], clock_id="sim", observation_ns=100, stride=1, plane_hint=plane, enable_entity_graph=False)
    cur1 = s1["cursor"]

    # 1. Occupied: tool center directly at measured box top (0.0, 0.0, 0.07)
    occ = rt.verify_tool_tip_clearance((0.0, 0.0, 0.070))
    assert occ["contract_version"] == TOOL_TIP_CLEARANCE_CONTRACT_VERSION
    assert occ["state"] == "occupied", occ
    assert abs(occ["ray_gap_m"]) <= 0.008
    assert occ["hardware_approval"] is False

    # 2. Observed free: tool center hovering in mid-air at z = 0.22 (15 cm above box top!)
    free = rt.verify_tool_tip_clearance((0.0, 0.0, 0.220))
    assert free["state"] == "observed_free", free
    assert free["ray_gap_m"] >= 0.14
    assert free["delta_to_surface_m"][2] <= -0.14

    # 3. Occluded unknown: tool center underneath elevated canopy at (0.16, 0.0, 0.08) -> NEVER fabricated!
    occl = rt.verify_tool_tip_clearance((0.16, 0.0, 0.080))
    assert occl["state"] == "occluded_unknown", occl
    assert "head" in occl["occluded_cameras"]

    # 4. Out of view -> occluded_unknown
    oof = rt.verify_tool_tip_clearance((2.5, 2.5, 0.05))
    assert oof["state"] == "occluded_unknown"
    assert "head" in oof["out_of_view_cameras"]

    # 5. Multi-view conflict: cam_a sees occupied box at (0, 0, 0.07), cam_b sees empty table (observed_free)
    rgb_empty, dep_empty, K_e, T_e = _render_overhead_boxes(boxes=[])
    f_occ = CalibratedRGBDFrame("cam_a", depth_m=dep1, intrinsics_3x3=K1, world_from_camera_4x4=T1, rgb_u8=rgb1, mount="head")
    f_free = CalibratedRGBDFrame("cam_b", depth_m=dep_empty, intrinsics_3x3=K_e, world_from_camera_4x4=T_e, rgb_u8=rgb_empty, mount="fixed")
    s2 = rt.ingest_frames([f_occ, f_free], clock_id="sim", observation_ns=200, stride=1, plane_hint=plane, enable_entity_graph=False)
    conf = rt.verify_tool_tip_clearance((0.0, 0.0, 0.070))
    assert conf["state"] == "multi_view_conflict", conf
    assert conf["conflicting_cameras"]

    # 6. Historical retained cursor rev 1 still cleanly verifies against rev 1 views!
    hist_occ = rt.verify_tool_tip_clearance((0.0, 0.0, 0.070), cursor=cur1)
    assert hist_occ["state"] == "occupied"
    assert hist_occ["cursor"]["revision"] == 1

    # 7. Epoch reset fails closed with RevisionConflict
    rt.reset(reason="episode_end")
    with pytest.raises(RevisionConflict):
        rt.verify_tool_tip_clearance((0.0, 0.0, 0.070), cursor=s2["cursor"])


def test_es_12o_verify_lift_evacuation_observed_free_occupied_occluded_and_wrist_occupancy() -> None:
    """verify_lift_evacuation strictly distinguishes observed_free (vacated), occupied (remained),
    occluded_unknown (arm occluding site), and optional wrist near-field occupancy.
    """
    rt = EvidenceSceneRuntime("world", scene_id="lift_evac_ws")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    obj_box = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.07), (210, 60, 50))
    arm_occluder = ((-0.08, 0.08, -0.08, 0.08, 0.22, 0.28), (90, 95, 105))

    rgb_pre, dep_pre, K_h, T_h = _render_overhead_boxes(boxes=[obj_box])
    rgb_vac, dep_vac, _, _ = _render_overhead_boxes(boxes=[])
    rgb_occ, dep_occ, _, _ = _render_overhead_boxes(boxes=[arm_occluder])

    # Wrist camera looking down from z=0.30 toward tool center at z=0.19 (expected depth = 0.11 m)
    rgb_w_full = np.full((120, 160, 3), 180, dtype=np.uint8)
    dep_w_full = np.full((120, 160), 0.12, dtype=np.float32)  # Object held 12 cm from wrist cam
    dep_w_empty = np.full((120, 160), 0.45, dtype=np.float32)  # Empty background 45 cm away
    K_w = np.array([[160.0, 0.0, 80.0], [0.0, 160.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_w = _overhead_T(0.0, 0.0, 0.30)

    # Rev 1: pre-grasp baseline with object sitting at (0.0, 0.0, 0.07)
    s_pre = rt.ingest_frames(
        [CalibratedRGBDFrame("head", depth_m=dep_pre, intrinsics_3x3=K_h, world_from_camera_4x4=T_h, rgb_u8=rgb_pre, mount="head")],
        clock_id="sim",
        observation_ns=100,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=False,
    )
    c_pre = s_pre["cursor"]

    # Rev 2: object cleanly lifted away -> fixed head sees observed_free AND wrist sees occupied!
    s_lifted = rt.ingest_frames(
        [
            CalibratedRGBDFrame("head", depth_m=dep_vac, intrinsics_3x3=K_h, world_from_camera_4x4=T_h, rgb_u8=rgb_vac, mount="head"),
            CalibratedRGBDFrame("wrist", depth_m=dep_w_full, intrinsics_3x3=K_w, world_from_camera_4x4=T_w, rgb_u8=rgb_w_full, mount="wrist"),
        ],
        clock_id="sim",
        observation_ns=200,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=False,
    )
    evac_ok = rt.verify_lift_evacuation(
        (0.0, 0.0, 0.07),
        before_cursor=c_pre,
        after_cursor=s_lifted["cursor"],
        wrist_camera_id="wrist",
        tool_center_after_xyz_m=(0.0, 0.0, 0.19),
    )
    assert evac_ok["contract_version"] == LIFT_EVACUATION_CONTRACT_VERSION
    assert evac_ok["state"] == "observed_free", evac_ok
    assert evac_ok["evacuated_cameras"] == ["head"]
    assert evac_ok["wrist_occupancy"]["state"] == "occupied"
    assert evac_ok["hardware_approval"] is False

    # Rev 3: object stayed on tabletop -> fixed head sees occupied AND wrist sees observed_free!
    s_left = rt.ingest_frames(
        [
            CalibratedRGBDFrame("head", depth_m=dep_pre, intrinsics_3x3=K_h, world_from_camera_4x4=T_h, rgb_u8=rgb_pre, mount="head"),
            CalibratedRGBDFrame("wrist", depth_m=dep_w_empty, intrinsics_3x3=K_w, world_from_camera_4x4=T_w, rgb_u8=rgb_w_full, mount="wrist"),
        ],
        clock_id="sim",
        observation_ns=300,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=False,
    )
    evac_stay = rt.verify_lift_evacuation(
        (0.0, 0.0, 0.07),
        before_cursor=c_pre,
        after_cursor=s_left["cursor"],
        wrist_camera_id="wrist",
        tool_center_after_xyz_m=(0.0, 0.0, 0.19),
    )
    assert evac_stay["state"] == "occupied", evac_stay
    assert evac_stay["remained_cameras"] == ["head"]
    assert evac_stay["wrist_occupancy"]["state"] == "observed_free"

    # Rev 4: forearm moved over site -> MUST report occluded_unknown (NEVER fabricate observed_free!)
    s_occl = rt.ingest_frames(
        [
            CalibratedRGBDFrame("head", depth_m=dep_occ, intrinsics_3x3=K_h, world_from_camera_4x4=T_h, rgb_u8=rgb_occ, mount="head"),
            CalibratedRGBDFrame("wrist", depth_m=dep_w_full, intrinsics_3x3=K_w, world_from_camera_4x4=T_w, rgb_u8=rgb_w_full, mount="wrist"),
        ],
        clock_id="sim",
        observation_ns=400,
        stride=1,
        plane_hint=plane,
        enable_entity_graph=False,
    )
    evac_occ = rt.verify_lift_evacuation(
        (0.0, 0.0, 0.07),
        before_cursor=c_pre,
        after_cursor=s_occl["cursor"],
        wrist_camera_id="wrist",
        tool_center_after_xyz_m=(0.0, 0.0, 0.19),
    )
    assert evac_occ["state"] == "occluded_unknown", evac_occ
    assert evac_occ["occluded_cameras"] == ["head"]
    assert evac_occ["wrist_occupancy"]["state"] == "occupied"

    # Cross-epoch reset fails closed with RevisionConflict
    rt.reset(reason="episode_end")
    with pytest.raises(RevisionConflict):
        rt.verify_lift_evacuation((0.0, 0.0, 0.07), before_cursor=c_pre)



# --- Consolidated from test_v4_m3_clearance_and_precision.py ---

def _v4_m3_clearance_look_at_opencv(cam_pos: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """Return 4x4 ``world_from_camera`` in OpenCV convention (+Z forward, +Y down, +X right)."""
    pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    tgt = np.asarray(target, dtype=np.float64).reshape(3)
    up_v = np.asarray(up, dtype=np.float64).reshape(3)
    z_axis = tgt - pos
    z_axis /= np.linalg.norm(z_axis)
    if abs(float(np.dot(z_axis, up_v))) > 0.995:
        up_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up_v)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = pos
    return T


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _render_raycast_frame(
    *,
    camera_id: str,
    width: int,
    height: int,
    fx: float,
    fy: float,
    world_from_camera: np.ndarray,
    plane_z: float | None = 0.0,
    plane_rgb: tuple[int, int, int] = (170, 170, 175),
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    obbs: Sequence[tuple[tuple[float, float, float], tuple[float, float, float], np.ndarray, tuple[int, int, int]]] = (),
    cylinders: Sequence[tuple[tuple[float, float, float], tuple[float, float, float], float, tuple[int, int, int]]] = (),
    hollow_rims: Sequence[tuple[tuple[float, float, float], float, float, float, tuple[int, int, int]]] = (),
    bore_plates: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[float, float], float, float, tuple[int, int, int], tuple[int, int, int]]] = (),
    slot_blocks: Sequence[tuple[tuple[float, float, float], tuple[float, float, float], np.ndarray, float, float, float, tuple[int, int, int], tuple[int, int, int]]] = (),
    exclude_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> RGBDFrameInput:
    """Exact analytic ray-casting OpenCV RGB-D frame synthesizer.

    Primitives:
    - ``boxes``: ``((x0, x1, y0, y1, z0, z1), rgb)``
    - ``obbs``: ``(center_xyz, half_extents_xyz, rot_3x3, rgb)``
    - ``cylinders``: ``(p0_xyz, p1_xyz, radius_m, rgb)`` (finite solid cylinder)
    - ``hollow_rims``: ``(base_center_xyz, outer_r, inner_r, height_m, rgb)`` (vertical hollow tube/rim)
    - ``bore_plates``: ``((x0, x1, y0, y1, z0, z1), (hx, hy), hole_r, hole_depth, plate_rgb, bore_floor_rgb)``
    - ``slot_blocks``: ``(center_xyz, half_extents_xyz, rot_3x3, slot_width, slot_len, slot_depth, block_rgb, floor_rgb)``
    """
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    # Camera-frame unit-z ray directions (so ray parameter t == OpenCV camera depth z_cam!)
    dx_c = (uu - cx) / fx
    dy_c = (vv - cy) / fy
    dz_c = np.ones_like(dx_c)
    dirs_c = np.stack([dx_c, dy_c, dz_c], axis=-1).reshape(-1, 3)  # (N, 3)

    R_wc = world_from_camera[:3, :3]
    o_w = world_from_camera[:3, 3]
    dirs_w = dirs_c @ R_wc.T  # (N, 3) — note: t is exact OpenCV Z depth!
    n_rays = len(dirs_w)

    best_t = np.full((n_rays,), np.inf, dtype=np.float64)
    best_rgb = np.zeros((n_rays, 3), dtype=np.uint8)

    def _update(t_hit: np.ndarray, valid: np.ndarray, rgb_col: tuple[int, int, int]) -> None:
        better = valid & (t_hit > 0.03) & (t_hit < best_t)
        if np.any(better):
            best_t[better] = t_hit[better]
            best_rgb[better] = np.asarray(rgb_col, dtype=np.uint8)

    # 1. Background horizontal plane
    if plane_z is not None:
        dz = dirs_w[:, 2]
        ok = np.abs(dz) > 1e-8
        t_p = np.where(ok, (float(plane_z) - o_w[2]) / np.where(ok, dz, 1.0), np.inf)
        _update(t_p, ok & (t_p > 0.03), plane_rgb)

    # Helper for axis-aligned box ray intersection in a local frame
    def _intersect_box_local(
        o_l: np.ndarray, d_l: np.ndarray, bmin: np.ndarray, bmax: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        inv_d = np.where(np.abs(d_l) > 1e-12, 1.0 / np.where(np.abs(d_l) > 1e-12, d_l, 1.0), np.inf)
        t0 = (bmin[None, :] - o_l[None, :]) * inv_d
        t1 = (bmax[None, :] - o_l[None, :]) * inv_d
        tmin = np.minimum(t0, t1)
        tmax = np.maximum(t0, t1)
        # Handle rays parallel to slab
        par = np.abs(d_l) <= 1e-12
        outside_par = par & ((o_l[None, :] < bmin[None, :]) | (o_l[None, :] > bmax[None, :]))
        tmin = np.where(par, -np.inf, tmin)
        tmax = np.where(par, np.inf, tmax)
        t_enter = np.max(tmin, axis=1)
        t_exit = np.min(tmax, axis=1)
        hit = (~np.any(outside_par, axis=1)) & (t_exit >= np.maximum(t_enter, 0.03))
        t_hit = np.where(t_enter > 0.03, t_enter, t_exit)
        return t_hit, t_exit, hit

    # 2. Axis-aligned boxes
    for bounds, rgb_c in boxes:
        x0, x1, y0, y1, z0, z1 = bounds
        t_hit, _, hit = _intersect_box_local(
            o_w,
            dirs_w,
            np.array([x0, y0, z0], dtype=np.float64),
            np.array([x1, y1, z1], dtype=np.float64),
        )
        _update(t_hit, hit, rgb_c)

    # 3. Oriented boxes (OBBs)
    for c_xyz, h_xyz, rot, rgb_c in obbs:
        c = np.asarray(c_xyz, dtype=np.float64)
        h = np.asarray(h_xyz, dtype=np.float64)
        R = np.asarray(rot, dtype=np.float64)
        o_l = R.T @ (o_w - c)
        d_l = dirs_w @ R
        t_hit, _, hit = _intersect_box_local(o_l, d_l, -h, h)
        _update(t_hit, hit, rgb_c)

    # 4. Finite solid cylinders (rods / curved arc segments)
    for p0_t, p1_t, rad, rgb_c in cylinders:
        p0 = np.asarray(p0_t, dtype=np.float64)
        p1 = np.asarray(p1_t, dtype=np.float64)
        ax = p1 - p0
        length = float(np.linalg.norm(ax))
        ax_u = ax / max(length, 1e-9)
        oc = o_w - p0
        d_dot_a = dirs_w @ ax_u
        oc_dot_a = float(np.dot(oc, ax_u))
        d_perp = dirs_w - d_dot_a[:, None] * ax_u[None, :]
        oc_perp = oc - oc_dot_a * ax_u
        A = np.sum(d_perp * d_perp, axis=1)
        B = 2.0 * (d_perp @ oc_perp)
        C = float(np.dot(oc_perp, oc_perp)) - float(rad) ** 2
        disc = B * B - 4.0 * A * C
        ok = (disc >= 0.0) & (A > 1e-12)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_c1 = np.where(ok, (-B - sq) / np.where(ok, 2.0 * A, 1.0), np.inf)
        t_c2 = np.where(ok, (-B + sq) / np.where(ok, 2.0 * A, 1.0), np.inf)
        for tc in (t_c1, t_c2):
            proj = oc_dot_a + tc * d_dot_a
            hit_c = ok & (tc > 0.03) & (proj >= 0.0) & (proj <= length)
            _update(tc, hit_c, rgb_c)
        # Endcaps
        for cap_s, cap_p in ((0.0, p0), (length, p1)):
            ok_cap = np.abs(d_dot_a) > 1e-9
            t_cap = np.where(ok_cap, (cap_s - oc_dot_a) / np.where(ok_cap, d_dot_a, 1.0), np.inf)
            pt_cap = o_w[None, :] + t_cap[:, None] * dirs_w
            r2_cap = np.sum((pt_cap - cap_p[None, :]) ** 2, axis=1)
            _update(t_cap, ok_cap & (t_cap > 0.03) & (r2_cap <= float(rad) ** 2), rgb_c)

    # 5. Hollow circular rims (annular top ring + outer/inner cylindrical walls)
    for base_c, r_out, r_in, h_m, rgb_c in hollow_rims:
        bc = np.asarray(base_c, dtype=np.float64)
        z_top = bc[2] + float(h_m)
        z_bot = bc[2]
        # Top annular rim ring
        dz = dirs_w[:, 2]
        ok_top = np.abs(dz) > 1e-9
        t_top = np.where(ok_top, (z_top - o_w[2]) / np.where(ok_top, dz, 1.0), np.inf)
        pt_top = o_w[None, :] + t_top[:, None] * dirs_w
        r_top = np.hypot(pt_top[:, 0] - bc[0], pt_top[:, 1] - bc[1])
        _update(t_top, ok_top & (t_top > 0.03) & (r_top >= r_in) & (r_top <= r_out), rgb_c)
        # Outer & inner vertical cylinder walls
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
                z_hit = o_w[2] + tc * dirs_w[:, 2]
                _update(tc, ok & (tc > 0.03) & (z_hit >= z_bot) & (z_hit <= z_top), rgb_c)

    # 6. Flat plate with recessed circular bore hole
    for bounds, (hx, hy), h_rad, h_depth, plate_rgb, floor_rgb in bore_plates:
        x0, x1, y0, y1, z0, z1 = bounds
        dz = dirs_w[:, 2]
        ok_z = np.abs(dz) > 1e-9
        # Top face minus circular bore opening
        t_top = np.where(ok_z, (z1 - o_w[2]) / np.where(ok_z, dz, 1.0), np.inf)
        pt_top = o_w[None, :] + t_top[:, None] * dirs_w
        in_plate = (pt_top[:, 0] >= x0) & (pt_top[:, 0] <= x1) & (pt_top[:, 1] >= y0) & (pt_top[:, 1] <= y1)
        r_hole = np.hypot(pt_top[:, 0] - hx, pt_top[:, 1] - hy)
        _update(t_top, ok_z & in_plate & (r_hole >= h_rad), plate_rgb)
        # Bore floor at z1 - h_depth
        z_floor = z1 - float(h_depth)
        t_fl = np.where(ok_z, (z_floor - o_w[2]) / np.where(ok_z, dz, 1.0), np.inf)
        pt_fl = o_w[None, :] + t_fl[:, None] * dirs_w
        r_fl = np.hypot(pt_fl[:, 0] - hx, pt_fl[:, 1] - hy)
        _update(t_fl, ok_z & (r_fl <= h_rad), floor_rgb)
        # Bore interior cylindrical wall
        oc_xy = o_w[:2] - np.array([hx, hy], dtype=np.float64)
        d_xy = dirs_w[:, :2]
        A = d_xy[:, 0] ** 2 + d_xy[:, 1] ** 2
        B = 2.0 * (d_xy[:, 0] * oc_xy[0] + d_xy[:, 1] * oc_xy[1])
        C = float(oc_xy[0] ** 2 + oc_xy[1] ** 2) - float(h_rad) ** 2
        disc = B * B - 4.0 * A * C
        ok = (disc >= 0.0) & (A > 1e-12)
        sq = np.sqrt(np.maximum(disc, 0.0))
        for sgn in (-1.0, 1.0):
            tc = np.where(ok, (-B + sgn * sq) / np.where(ok, 2.0 * A, 1.0), np.inf)
            zh = o_w[2] + tc * dirs_w[:, 2]
            _update(tc, ok & (tc > 0.03) & (zh >= z_floor) & (zh <= z1), floor_rgb)

    # 7. Slotted block (top plane minus rectangular slot + recessed groove floor + inner slot walls)
    for c_xyz, h_xyz, rot, s_width, s_len, s_depth, blk_rgb, fl_rgb in slot_blocks:
        c = np.asarray(c_xyz, dtype=np.float64)
        h = np.asarray(h_xyz, dtype=np.float64)
        R = np.asarray(rot, dtype=np.float64)
        o_l = R.T @ (o_w - c)
        d_l = dirs_w @ R
        ok_dlz = np.abs(d_l[:, 2]) > 1e-9
        # Top face at +h[2], excluding slot (|x| <= s_len/2 and |y| <= s_width/2)
        t_top = np.where(ok_dlz, (h[2] - o_l[2]) / np.where(ok_dlz, d_l[:, 2], 1.0), np.inf)
        p_top = o_l[None, :] + t_top[:, None] * d_l
        in_blk = (np.abs(p_top[:, 0]) <= h[0]) & (np.abs(p_top[:, 1]) <= h[1])
        in_slot = (np.abs(p_top[:, 0]) <= 0.5 * s_len) & (np.abs(p_top[:, 1]) <= 0.5 * s_width)
        _update(t_top, ok_dlz & in_blk & (~in_slot), blk_rgb)
        # Recessed groove floor at h[2] - s_depth
        z_fl = h[2] - float(s_depth)
        t_fl = np.where(ok_dlz, (z_fl - o_l[2]) / np.where(ok_dlz, d_l[:, 2], 1.0), np.inf)
        p_fl = o_l[None, :] + t_fl[:, None] * d_l
        in_fl = (np.abs(p_fl[:, 0]) <= 0.5 * s_len) & (np.abs(p_fl[:, 1]) <= 0.5 * s_width)
        _update(t_fl, ok_dlz & in_fl, fl_rgb)
        # Side walls of slot at y = +/- s_width/2
        ok_dly = np.abs(d_l[:, 1]) > 1e-9
        for yw in (-0.5 * s_width, 0.5 * s_width):
            tw = np.where(ok_dly, (yw - o_l[1]) / np.where(ok_dly, d_l[:, 1], 1.0), np.inf)
            pw = o_l[None, :] + tw[:, None] * d_l
            in_w = (np.abs(pw[:, 0]) <= 0.5 * s_len) & (pw[:, 2] >= z_fl) & (pw[:, 2] <= h[2])
            _update(tw, ok_dly & in_w, fl_rgb)

    depth_hw = np.where(np.isfinite(best_t), best_t, 0.0).reshape(height, width).astype(np.float32)
    rgb_hw = best_rgb.reshape(height, width, 3)
    return RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=rgb_hw,
        depth_m=depth_hw,
        intrinsics_3x3=K,
        world_from_camera_4x4=world_from_camera,
        valid_mask=valid_mask,
        exclude_mask=exclude_mask,
    )


def _se3(xyz: Sequence[float], rot: np.ndarray | None = None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if rot is not None:
        T[:3, :3] = rot
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def test_swept_clearance_clear_hinged_flap_overhead_cabinet_curved_pipe_and_cavity() -> None:
    """Pillar 2: Clear corridor vs hinged flap, overhead cabinet, curved obstacle, cavity, rotating held_obb, and dynamic carving."""
    rt = EvidenceSceneRuntime(frame_id="world")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    cam_l = _v4_m3_clearance_look_at_opencv((-0.45, -0.55, 0.72), (0.0, 0.0, 0.08))
    cam_r = _v4_m3_clearance_look_at_opencv((0.45, -0.55, 0.72), (0.0, 0.0, 0.08))
    cam_top = _v4_m3_clearance_look_at_opencv((0.0, 0.25, 0.85), (0.0, 0.0, 0.08))

    # Scene geometry:
    # 1. Target block at (-0.18, 0.0, 0.04) — will be excluded when grasped (`exclude_entity_ids`)
    # 2. Tilted hinged lid/flap hanging overhead at (0.0, 0.0, 0.23) tilted 32 deg about Y
    # 3. Curved obstacle (3-segment arc) at y = +0.16
    # 4. Side post at (0.14, -0.09, 0.12) that collides ONLY when held_obb rotates mid-SLERP!
    target_box = ((-0.21, -0.15, -0.03, 0.03, 0.0, 0.08), (210, 50, 50))
    flap_obb = ((0.0, 0.0, 0.235), (0.07, 0.08, 0.008), _rot_y(32.0), (140, 110, 80))
    post_box = ((0.12, 0.16, -0.11, -0.07, 0.0, 0.18), (50, 140, 210))
    curved_cyls = [
        ((-0.08, 0.16, 0.10), (0.00, 0.13, 0.12), 0.016, (60, 180, 90)),
        ((0.00, 0.13, 0.12), (0.08, 0.16, 0.10), 0.016, (60, 180, 90)),
    ]

    frames = [
        _render_raycast_frame(
            camera_id=cid,
            width=160,
            height=120,
            fx=145.0,
            fy=145.0,
            world_from_camera=T_wc,
            boxes=[target_box, post_box],
            obbs=[flap_obb],
            cylinders=curved_cyls,
        )
        for cid, T_wc in (("cam_l", cam_l), ("cam_r", cam_r), ("cam_top", cam_top))
    ]
    snap = rt.ingest_frames(
        frames,
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=True,
    )
    assert snap["schema_version"] == 2
    assert snap["cursor"]["revision"] == 1
    assert snap["clearance_field_ref"] is not None
    assert rt.clearance_field.occupied_voxel_count > 100

    tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.11), radius_m=0.018)

    # (a) Clear 3D swept path safely underneath flap & away from post/curve -> MUST be `clear`!
    wp_clear = [
        (-0.14, -0.18, 0.09),
        (0.00, -0.18, 0.09),
        (0.04, -0.18, 0.09),
    ]
    ver_clear = rt.check_swept_clearance(wp_clear, tool_cap, cursor=snap["cursor"])
    assert ver_clear.decision == "clear", ver_clear
    assert ver_clear.safe_travel_fraction == pytest.approx(1.0, abs=1e-4)
    assert ver_clear.safe_travel_distance_m == pytest.approx(ver_clear.total_path_length_m, abs=1e-4)
    assert ver_clear.observed_free_ratio >= 0.85
    assert ver_clear.first_blocking_segment is None
    assert ver_clear.reobservation_hint is None

    # (b) Overhead hinged flap collision: upper capsule end (+11 cm) clips the tilted flap at z=0.235!
    wp_flap = [
        (-0.18, 0.0, 0.15),
        (-0.11, 0.0, 0.15),  # segment 0 clear (> 4 cm from tilted flap edge at x=-0.063)
        (0.10, 0.0, 0.15),   # segment 1 sweeps right under tilted flap -> upper capsule hits flap!
    ]
    ver_flap = rt.check_swept_clearance(wp_flap, tool_cap)
    assert ver_flap.decision == "blocked", ver_flap
    assert ver_flap.first_blocking_segment == 1
    assert ver_flap.first_blocking_xyz_m is not None
    assert abs(ver_flap.first_blocking_xyz_m[0]) <= 0.10
    assert 0.18 <= ver_flap.first_blocking_xyz_m[2] <= 0.28
    assert 0.0 < ver_flap.safe_travel_distance_m < ver_flap.total_path_length_m

    # (c) Curved cylinder obstacle collision along lateral sweep
    wp_curve = [
        (-0.14, 0.14, 0.09),
        (0.14, 0.14, 0.09),
    ]
    ver_curve = rt.check_swept_clearance(wp_curve, tool_cap)
    assert ver_curve.decision == "blocked", ver_curve
    assert ver_curve.first_blocking_xyz_m is not None
    assert 0.09 <= ver_curve.first_blocking_xyz_m[1] <= 0.20

    # (d) Rotating long held_obb via SE(3) SLERP!
    # Tool pivots in place at (0.04, -0.02, 0.11) from yaw=0 (+X bar points to (0.19, -0.02), clears post at y in [-0.11,-0.07])
    # to yaw=-90 deg (+X bar points along -Y to (0.04, -0.17), ALSO clears post at x in [0.12, 0.16]!).
    # At mid-SLERP yaw=-45 deg, bar sweeps right through the post at (0.14, -0.09, 0.11)!
    held_bar = OrientedBox3D(
        center_xyz_m=(0.075, 0.0, 0.0),
        extents_xyz_m=(0.15, 0.020, 0.020),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(1.0, 0.0, 0.0),
        up_alignment_cos=0.0,
    )
    compact_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.04), radius_m=0.012)
    T_start = _se3((0.04, -0.02, 0.11), _rot_z(0.0))
    T_end = _se3((0.04, -0.02, 0.11), _rot_z(-90.0))
    # Verify BOTH endpoints individually are clear:
    assert rt.check_swept_clearance([T_start], compact_cap, held_bar).decision == "clear"
    assert rt.check_swept_clearance([T_end], compact_cap, held_bar).decision == "clear"
    # Sweeping T_start -> T_end MUST catch mid-SLERP collision with post!
    ver_slerp = rt.check_swept_clearance([T_start, T_end], compact_cap, held_bar, step_m=0.008)
    assert ver_slerp.decision == "blocked", ver_slerp
    assert ver_slerp.first_blocking_xyz_m is not None
    assert 0.10 <= ver_slerp.first_blocking_xyz_m[0] <= 0.18
    assert -0.13 <= ver_slerp.first_blocking_xyz_m[1] <= -0.05

    # (e) `exclude_entity_ids`: identify entity near target_box (-0.18, 0.0, 0.04) and ignore it!
    states = rt.get_entity_states()["entity_states_3d"]
    target_eid = min(
        states.keys(),
        key=lambda k: math.hypot(states[k]["obb"]["center_xyz_m"][0] + 0.18, states[k]["obb"]["center_xyz_m"][1]),
    )
    wp_to_target = [(-0.18, -0.14, 0.06), (-0.18, 0.0, 0.06)]
    assert rt.check_swept_clearance(wp_to_target, compact_cap).decision == "blocked"
    ver_ex = rt.check_swept_clearance(wp_to_target, compact_cap, exclude_entity_ids=[target_eid])
    assert ver_ex.decision in ("clear", "unknown"), ver_ex
    assert ver_ex.decision != "blocked"

    # (f) Dynamic free-space carving: remove post & flap & curve in revision 2 -> corridor flips blocked -> clear!
    frames_empty = [
        _render_raycast_frame(
            camera_id=cid,
            width=160,
            height=120,
            fx=145.0,
            fy=145.0,
            world_from_camera=T_wc,
            boxes=[],
        )
        for cid, T_wc in (("cam_l", cam_l), ("cam_r", cam_r), ("cam_top", cam_top))
    ]
    rt.ingest_frames(
        frames_empty,
        clock_id="sim-clk",
        observation_ns=20_000_000,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=True,
    )
    ver_carved = rt.check_swept_clearance(wp_flap, tool_cap)
    assert ver_carved.decision == "clear", ver_carved
    assert ver_carved.safe_travel_fraction == pytest.approx(1.0, abs=1e-4)

    # (g) U-shaped cavity / alcove: centerline insertion is clear, lateral sidewall contact is blocked!
    cav_left = ((-0.08, -0.055, -0.06, 0.08, 0.0, 0.14), (160, 120, 100))
    cav_right = ((0.055, 0.08, -0.06, 0.08, 0.0, 0.14), (160, 120, 100))
    cav_back = ((-0.08, 0.08, 0.055, 0.08, 0.0, 0.14), (160, 120, 100))
    rt_cav = EvidenceSceneRuntime(frame_id="world")
    snap_cav = rt_cav.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid,
                width=160,
                height=120,
                fx=145.0,
                fy=145.0,
                world_from_camera=T_wc,
                boxes=[cav_left, cav_right, cav_back],
            )
            for cid, T_wc in (("cam_l", cam_l), ("cam_r", cam_r), ("cam_top", cam_top))
        ],
        clock_id="sim-clk",
        observation_ns=30_000_000,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=True,
    )
    slim_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.05), radius_m=0.012)
    ver_cav_ok = rt_cav.check_swept_clearance([(0.0, -0.14, 0.07), (0.0, 0.01, 0.07)], slim_cap)
    assert ver_cav_ok.decision == "clear", ver_cav_ok
    ver_cav_hit = rt_cav.check_swept_clearance([(0.0, 0.0, 0.07), (0.05, 0.0, 0.07)], slim_cap)
    assert ver_cav_hit.decision == "blocked", ver_cav_hit
    assert ver_cav_hit.blocking_entity_id is not None
    # Verify JSON-clean serialization and stale-cursor rejection (`RevisionConflict`)
    d_ver = ver_cav_hit.to_dict()
    assert d_ver["decision"] == "blocked" and d_ver["cursor"]["revision"] == 1
    stale = dict(snap_cav["cursor"])
    stale["revision"] = 999
    with pytest.raises(RevisionConflict):
        rt_cav.check_swept_clearance([(0.0, 0.0, 0.07)], slim_cap, expected_cursor=stale)


def test_swept_clearance_mandatory_conservative_unknown_on_occluded_blind_pocket() -> None:
    """HARD RED LINE (Pillar 2): Occluded blind pocket behind screen MUST return `unknown` (NEVER `clear`) and cap safe travel."""
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    # Single front-oblique camera looking in +X/+Y toward a tall opaque screen at x in [-0.01, +0.01], y in [-0.14, +0.14], z in [0.0, 0.30]
    cam_front = _v4_m3_clearance_look_at_opencv((-0.45, 0.0, 0.36), (0.05, 0.0, 0.10))
    cam_back = _v4_m3_clearance_look_at_opencv((0.55, 0.0, 0.36), (0.05, 0.0, 0.10))
    screen = ((-0.01, 0.01, -0.14, 0.14, 0.0, 0.30), (120, 120, 130))
    hidden_block = ((0.12, 0.18, -0.04, 0.04, 0.0, 0.15), (220, 40, 40))

    tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.05), radius_m=0.015)

    # Path starts in fully observed free space in front of screen (-0.18 -> -0.08 at y=0.22, clear!),
    # then goes around the side (x=+0.15, y=0.22 -> clear!), then sweeps INTO the blind shadow behind screen (x=+0.15, y=0.0)!
    waypoints = [
        (-0.18, 0.22, 0.09),
        (0.15, 0.22, 0.09),   # seg 0: passes beside the screen in clearly observed free space
        (0.15, 0.00, 0.09),   # seg 1: enters deep geometric shadow behind the screen!
    ]

    for scenario_name, extra_boxes in (("empty_blind_pocket", []), ("hidden_obstacle_in_blind_pocket", [hidden_block])):
        rt = EvidenceSceneRuntime(frame_id="world")
        f_front = _render_raycast_frame(
            camera_id="cam_front",
            width=160,
            height=120,
            fx=150.0,
            fy=150.0,
            world_from_camera=cam_front,
            boxes=[screen, *extra_boxes],
        )
        rt.ingest_frames(
            [f_front],
            clock_id="sim-clk",
            observation_ns=10_000_000,
            plane_hint=plane,
            enable_entity_graph=False,
            enable_clearance_field=True,
        )
        ver = rt.check_swept_clearance(waypoints, tool_cap, unknown_policy="conservative")
        assert ver.decision == "unknown", f"{scenario_name} MUST return unknown, never clear! Got: {ver}"
        assert ver.safe_travel_distance_m < ver.total_path_length_m, ver
        assert ver.safe_travel_fraction < 0.90, ver
        assert ver.first_blocking_segment is not None
        assert ver.reobservation_hint is not None
        assert "unobserved_swept_corridor_volume" in ver.reobservation_hint["missing_evidence"]

        # Out-of-FOV endpoint MUST also return `unknown` (never `clear`)!
        ver_oof = rt.check_swept_clearance([(-0.18, 0.22, 0.09), (0.85, 0.95, 0.12)], tool_cap)
        assert ver_oof.decision == "unknown", ver_oof
        assert ver_oof.reobservation_hint is not None

        # Now add the rear camera that resolves the blind pocket!
        f_back = _render_raycast_frame(
            camera_id="cam_back",
            width=160,
            height=120,
            fx=150.0,
            fy=150.0,
            world_from_camera=cam_back,
            boxes=[screen, *extra_boxes],
        )
        rt.ingest_frames(
            [f_front, f_back],
            clock_id="sim-clk",
            observation_ns=20_000_000,
            plane_hint=plane,
            enable_entity_graph=False,
            enable_clearance_field=True,
        )
        ver_after = rt.check_swept_clearance(waypoints, tool_cap, unknown_policy="conservative")
        if scenario_name == "empty_blind_pocket":
            assert ver_after.decision == "clear", ver_after
            assert ver_after.safe_travel_fraction == pytest.approx(1.0, abs=1e-4)
        else:
            assert ver_after.decision == "blocked", ver_after
            assert ver_after.first_blocking_segment == 1

    # Also verify `exclude_mask` masking a corridor region does NOT create phantom obstacles OR fake free space -> `unknown`!
    rt_mask = EvidenceSceneRuntime(frame_id="world")
    cam_top = _v4_m3_clearance_look_at_opencv((0.0, 0.0, 0.65), (0.0, 0.0, 0.0))
    ex_mask = np.zeros((120, 160), dtype=bool)
    ex_mask[35:85, 65:125] = True  # Robot arm masking the right half of corridor
    f_masked = _render_raycast_frame(
        camera_id="top",
        width=160,
        height=120,
        fx=150.0,
        fy=150.0,
        world_from_camera=cam_top,
        boxes=[],
        exclude_mask=ex_mask,
    )
    rt_mask.ingest_frames(
        [f_masked],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    ver_m = rt_mask.check_swept_clearance([(-0.14, 0.0, 0.10), (0.12, 0.0, 0.10)], tool_cap)
    assert ver_m.decision == "unknown", ver_m
    assert ver_m.reobservation_hint is not None


def _frame_to_cal_obs(
    fr: RGBDFrameInput,
    *,
    observation_id: str,
    observation_ns: int,
    camera_role: str = "static",
    calibration_id: str | None = None,
) -> CalibratedCameraObservation:
    """Convert an OpenCV ``RGBDFrameInput`` into ``CalibratedCameraObservation``."""
    T = np.asarray(fr.world_from_camera_4x4, dtype=np.float64)
    qx, qy, qz, qw = _Rot.from_matrix(T[:3, :3]).as_quat()
    q_wxyz = (float(qw), float(qx), float(qy), float(qz))
    return CalibratedCameraObservation(
        camera_id=fr.camera_id,
        observation_id=observation_id,
        camera_role=camera_role,
        rgb=np.asarray(fr.rgb_u8, dtype=np.uint8),
        depth_m=np.asarray(fr.depth_m, dtype=np.float64),
        intrinsics_matrix=np.asarray(fr.intrinsics_3x3, dtype=np.float64),
        camera_position_m=tuple(float(v) for v in T[:3, 3]),
        camera_quaternion_wxyz=q_wxyz,
        camera_convention="opencv",
        observation_ns=int(observation_ns),
        sensor_clock_id="sim-clk",
        valid_mask=fr.valid_mask,
        exclude_mask=fr.exclude_mask,
    )


def test_field_bug1_relocated_verified_region_containment_and_pillar1_edges() -> None:
    """Field Bug #1 (RoboCasa365 WeighIngredients T35): `mark_entity_relocated(..., verify=True)` must
    propagate cleanly to `assess_region_containment` AND Pillar 1 `contained_in` edges without fabricating
    under occlusion or unverified relocations."""
    cam_ov = _v4_m3_clearance_look_at_opencv((0.0, -0.52, 0.62), (0.0, 0.0, 0.04))
    cam_wr = _v4_m3_clearance_look_at_opencv((0.17, 0.0, 0.45), (0.17, 0.0, 0.04))

    # Scale platform (`support_surface`) at x in [0.10, 0.24], y in [-0.07, 0.07], z in [0.0, 0.025]
    scale_box = ((0.10, 0.24, -0.07, 0.07, 0.0, 0.025), (180, 185, 190))
    # Red food box initially OUTSIDE scale at x in [-0.21, -0.15], y in [-0.03, 0.03], z in [0.0, 0.06]
    food_outside = ((-0.21, -0.15, -0.03, 0.03, 0.0, 0.060), (215, 45, 40))
    # Same red food box relocated ONTO scale platform: x in [0.14, 0.20], y in [-0.03, 0.03], z in [0.025, 0.085]
    food_on_scale = ((0.14, 0.20, -0.03, 0.03, 0.025, 0.085), (215, 45, 40))

    def _obs_bundle(boxes_list, *, obs_ns: int, tag: str) -> dict[str, CalibratedCameraObservation]:
        f_ov = _render_raycast_frame(
            camera_id="overview",
            width=160,
            height=120,
            fx=145.0,
            fy=145.0,
            world_from_camera=cam_ov,
            boxes=boxes_list,
        )
        f_wr = _render_raycast_frame(
            camera_id="wrist",
            width=160,
            height=120,
            fx=145.0,
            fy=145.0,
            world_from_camera=cam_wr,
            boxes=boxes_list,
        )
        return {
            "overview": _frame_to_cal_obs(f_ov, observation_id=f"ov_{tag}", observation_ns=obs_ns, camera_role="static"),
            "wrist": _frame_to_cal_obs(f_wr, observation_id=f"wr_{tag}", observation_ns=obs_ns, camera_role="wrist"),
        }

    ev = SpatialRelationEvaluator("robocasa_weigh_t35", workspace_bounds_xy_m=(-0.35, 0.35, -0.25, 0.25))
    b0 = _obs_bundle([scale_box, food_outside], obs_ns=100_000_000, tag="t0")
    r0 = ev.register_baseline(b0)
    reg = reconstruct_region_from_rgbd(
        b0["overview"],
        ev._latest_record.supporting["overview"],
        region_id="scale_platform",
        mode="support_surface",
        seed_world_xyz=(0.17, 0.0, 0.025),
        workspace_bounds_xy_m=(-0.35, 0.35, -0.25, 0.25),
    )
    assert reg is not None
    ev.register_region(reg, cursor=r0)

    # Bind `food_box` at its baseline outside location
    proj_out = b0["overview"].project_world_to_pixel(np.array([-0.18, 0.0, 0.060]))
    assert proj_out is not None
    bound0 = ev.bind_entity("food_box", "overview", (int(round(proj_out[0])), int(round(proj_out[1]))), cursor=r0)
    assert bound0 is not None

    # Frame 1 (still outside): must report `no` (`requested_entity_confirmed_stationary_outside_region`)
    b1 = _obs_bundle([scale_box, food_outside], obs_ns=200_000_000, tag="t1")
    r1 = ev.ingest_observations(b1)
    ver_out = ev.assess_region_containment("food_box", region_id="scale_platform", cursor=r1)
    assert ver_out.decision == "no", ver_out
    assert ver_out.reason == "requested_entity_confirmed_stationary_outside_region"

    # Frame 2 (placed ON scale): call `mark_entity_relocated(..., verify=True)` -> `relocated_verified`,
    # then IMMEDIATELY call `assess_region_containment` -> MUST return `yes` (NOT false `no`!)
    b2 = _obs_bundle([scale_box, food_on_scale], obs_ns=300_000_000, tag="t2")
    r2 = ev.ingest_observations(b2)
    lc_reloc = ev.mark_entity_relocated("food_box", (0.17, 0.0, 0.085), cursor=r2, verify=True)
    assert lc_reloc.state == "relocated_verified", lc_reloc

    ver_in = ev.assess_region_containment("food_box", region_id="scale_platform")
    assert ver_in.decision == "yes", f"Relocated-verified entity on scale MUST return yes! Got: {ver_in}"
    assert "relocated_verified" in ver_in.reason

    # Anti-fabrication guard (a): If scale is now OCCLUDED from BOTH overview and wrist cameras -> MUST NOT return `yes`!
    occluder = ((0.02, 0.30, -0.32, 0.12, 0.26, 0.34), (60, 60, 65))
    b3_occ = _obs_bundle([scale_box, food_on_scale, occluder], obs_ns=400_000_000, tag="t3_occ")
    ev.ingest_observations(b3_occ)
    ver_occ = ev.assess_region_containment("food_box", region_id="scale_platform")
    assert ver_occ.decision == "unknown", f"Occluded relocated entity must NEVER fabricate yes! Got: {ver_occ}"

    # Anti-fabrication guard (b): Entity moved back OUTSIDE scale + `mark_entity_relocated(verify=False)` with fake scale xyz -> MUST return `no`!
    b4_gone = _obs_bundle([scale_box, food_outside], obs_ns=500_000_000, tag="t4_gone")
    r4 = ev.ingest_observations(b4_gone)
    lc_unver = ev.mark_entity_relocated("food_box", (0.17, 0.0, 0.085), cursor=r4, verify=False)
    assert lc_unver.state == "unknown", lc_unver
    ver_gone = ev.assess_region_containment("food_box", region_id="scale_platform")
    assert ver_gone.decision == "no", f"Removed entity with unverified fake relocation MUST return no! Got: {ver_gone}"

    # Anti-fabrication guard (c): Concave container (`bowl`) — inside bowl -> `yes`, hovering above rim -> `no`!
    cam_bowl_ov = _v4_m3_clearance_look_at_opencv((0.0, -0.48, 0.62), (0.0, 0.0, 0.05))
    cam_bowl_wr = _v4_m3_clearance_look_at_opencv((0.18, 0.0, 0.48), (0.18, 0.0, 0.05))
    bowl_rim = ((0.18, 0.0, 0.0), 0.095, 0.068, 0.075, (200, 200, 210))
    cube_out = ((-0.20, -0.15, -0.025, 0.025, 0.0, 0.045), (220, 50, 45))
    cube_in = ((0.155, 0.205, -0.025, 0.025, 0.0, 0.045), (220, 50, 45))
    cube_hover = ((0.155, 0.205, -0.025, 0.025, 0.145, 0.190), (220, 50, 45))

    def _bowl_bundle(cube_boxes, *, obs_ns: int, tag: str) -> dict[str, CalibratedCameraObservation]:
        f0 = _render_raycast_frame(
            camera_id="ov", width=160, height=120, fx=145.0, fy=145.0,
            world_from_camera=cam_bowl_ov, boxes=cube_boxes, hollow_rims=[bowl_rim],
        )
        f1 = _render_raycast_frame(
            camera_id="wr", width=160, height=120, fx=145.0, fy=145.0,
            world_from_camera=cam_bowl_wr, boxes=cube_boxes, hollow_rims=[bowl_rim],
        )
        return {
            "ov": _frame_to_cal_obs(f0, observation_id=f"bov_{tag}", observation_ns=obs_ns, camera_role="static"),
            "wr": _frame_to_cal_obs(f1, observation_id=f"bwr_{tag}", observation_ns=obs_ns, camera_role="wrist"),
        }

    ev_b = SpatialRelationEvaluator("robocasa_bowl", workspace_bounds_xy_m=(-0.35, 0.35, -0.25, 0.25))
    bb0 = _bowl_bundle([cube_out], obs_ns=100_000_000, tag="b0")
    rb0 = ev_b.register_baseline(bb0)
    bowl_reg = reconstruct_region_from_rgbd(
        bb0["wr"],
        ev_b._latest_record.supporting["wr"],
        region_id="bowl",
        mode="concave_container",
        seed_world_xyz=(0.18, 0.0, 0.06),
        workspace_bounds_xy_m=(-0.35, 0.35, -0.25, 0.25),
    )
    assert bowl_reg is not None
    ev_b.register_region(bowl_reg, cursor=rb0)
    p_co = bb0["ov"].project_world_to_pixel(np.array([-0.175, 0.0, 0.045]))
    assert p_co is not None
    assert ev_b.bind_entity("cube", "ov", (int(round(p_co[0])), int(round(p_co[1]))), cursor=rb0) is not None

    # Relocate into bowl + verify -> `yes`
    rb1 = ev_b.ingest_observations(_bowl_bundle([cube_in], obs_ns=200_000_000, tag="b1"))
    assert ev_b.mark_entity_relocated("cube", (0.18, 0.0, 0.045), cursor=rb1, verify=True).state == "relocated_verified"
    assert ev_b.assess_region_containment("cube", region_id="bowl").decision == "yes"

    # Relocate hovering 10 cm ABOVE bowl rim -> `no` (never passes `in_z`!)
    rb2 = ev_b.ingest_observations(_bowl_bundle([cube_hover], obs_ns=300_000_000, tag="b2"))
    assert ev_b.mark_entity_relocated("cube", (0.18, 0.0, 0.190), cursor=rb2, verify=True).state == "relocated_verified"
    assert ev_b.assess_region_containment("cube", region_id="bowl").decision == "no"

    # Part B: Pillar 1 `contained_in` edge preserves relocated-verified semantic ID across a 38 cm jump!
    rt_p1 = EvidenceSceneRuntime(frame_id="world")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    cam_l = _v4_m3_clearance_look_at_opencv((-0.38, -0.45, 0.65), (0.0, 0.0, 0.04))
    cam_r = _v4_m3_clearance_look_at_opencv((0.38, -0.45, 0.65), (0.0, 0.0, 0.04))
    cam_t = _v4_m3_clearance_look_at_opencv((0.0, 0.15, 0.72), (0.0, 0.0, 0.04))
    # Frame 1: cube outside at x=-0.175, bowl at x=+0.18
    rt_p1.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid, width=160, height=120, fx=145.0, fy=145.0,
                world_from_camera=T_wc, boxes=[cube_out], hollow_rims=[bowl_rim],
            )
            for cid, T_wc in (("cl", cam_l), ("cr", cam_r), ("ct", cam_t))
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    # Commit `relocated_verified` lifecycle at (0.18, 0.0, 0.045) inside the bowl (35.5 cm jump!)
    cur_p1 = rt_p1.snapshot().cursor
    rt_p1.store.commit_bundle(
        cur_p1,
        entity_lifecycles={
            "food_box": EntityLifecycleRecord(
                entity_id="food_box",
                state="relocated_verified",
                world_xyz_m=(0.18, 0.0, 0.045),
                last_verified_cursor=cur_p1,
                age_revisions=0,
                fov_status="in_fov",
                observing_camera_id="ct",
                reason="relocated_surface_verified_in_fov",
            )
        },
        cause="physical_motion",
    )
    # Frame 2: cube physically inside bowl -> Pillar 1 binds cluster to `food_box` and emits `contained_in` edge!
    rt_p1.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid, width=160, height=120, fx=145.0, fy=145.0,
                world_from_camera=T_wc, boxes=[cube_in], hollow_rims=[bowl_rim],
            )
            for cid, T_wc in (("cl", cam_l), ("cr", cam_r), ("ct", cam_t))
        ],
        clock_id="sim-clk",
        observation_ns=20_000_000,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    est = rt_p1.get_entity_states()
    assert "food_box" in est["entity_states_3d"], est["entity_states_3d"].keys()
    con_edges = [e for e in est["relation_edges"] if e["relation"] == "contained_in" and e["subject_id"] == "food_box"]
    assert len(con_edges) >= 1, f"Expected Pillar 1 contained_in edge for relocated food_box! Got: {est['relation_edges']}"

    # Anti-fabrication for Pillar 1: if cube is REMOVED (empty bowl!), verified anchor at empty center MUST NOT hijack the bowl!
    rt_p1.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid, width=160, height=120, fx=145.0, fy=145.0,
                world_from_camera=T_wc, boxes=[], hollow_rims=[bowl_rim],
            )
            for cid, T_wc in (("cl", cam_l), ("cr", cam_r), ("ct", cam_t))
        ],
        clock_id="sim-clk",
        observation_ns=30_000_000,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    est_empty = rt_p1.get_entity_states()
    assert not any(
        e["relation"] == "contained_in" and e["subject_id"] == "food_box" for e in est_empty["relation_edges"]
    ), est_empty["relation_edges"]


def test_field_bug2_held_object_self_obstruction_clearance_and_narrow_shelf() -> None:
    """Field Bug #2 (RoboCasa365 held spice bottle / narrow shelf 0-step hesitations):
    Both `check_swept_clearance` AND `assess_approach_clearance` must exclude carried held-object
    self-voxels from external obstacles while strictly checking swept collision against external
    narrow shelf walls and keeping blind pockets honestly `unknown`."""
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    cam_l = _v4_m3_clearance_look_at_opencv((-0.42, -0.52, 0.68), (0.0, 0.0, 0.14))
    cam_r = _v4_m3_clearance_look_at_opencv((0.42, -0.52, 0.68), (0.0, 0.0, 0.14))
    cam_top = _v4_m3_clearance_look_at_opencv((0.0, 0.35, 0.78), (0.0, 0.0, 0.14))

    # Held spice bottle physically sitting right at gripper start pose (-0.18, 0.0, 0.14)
    # Dimensions: 4.8 cm x 4.8 cm x 10 cm (x in [-0.204, -0.156], y in [-0.024, +0.024], z in [0.09, 0.19])
    held_bottle_box = ((-0.204, -0.156, -0.024, 0.024, 0.090, 0.190), (205, 90, 35))
    held_obb = OrientedBox3D(
        center_xyz_m=(0.0, 0.0, 0.0),
        extents_xyz_m=(0.050, 0.050, 0.102),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(0.0, 0.0, 1.0),
        up_alignment_cos=1.0,
    )
    tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.04), p1_local_m=(0.0, 0.0, 0.10), radius_m=0.015)

    # Shelf walls:
    # (1) Wide-enough shelf: walls at y = +/- 0.095 (19 cm clear width vs 5 cm bottle -> CLEAR!)
    wide_walls = [
        ((-0.02, 0.16, -0.13, -0.095, 0.0, 0.26), (130, 115, 95)),
        ((-0.02, 0.16, 0.095, 0.13, 0.0, 0.26), (130, 115, 95)),
    ]
    # (2) Too-narrow shelf: walls at y = +/- 0.030 (6 cm gap vs 5 cm bottle + 8 mm margin -> BLOCKED at shelf!)
    narrow_walls = [
        ((-0.02, 0.16, -0.09, -0.030, 0.0, 0.26), (130, 115, 95)),
        ((-0.02, 0.16, 0.030, 0.09, 0.0, 0.26), (130, 115, 95)),
    ]
    wps_into_shelf = [(-0.18, 0.0, 0.14), (0.08, 0.0, 0.14)]

    # --- Part A: `check_swept_clearance` ---
    rt_wide = EvidenceSceneRuntime(frame_id="world")
    rt_wide.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid, width=160, height=120, fx=145.0, fy=145.0,
                world_from_camera=T_wc, boxes=[held_bottle_box, *wide_walls],
            )
            for cid, T_wc in (("cam_l", cam_l), ("cam_r", cam_r), ("cam_top", cam_top))
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=True,
    )
    # Without held exclusion, the bottle's own voxels at (-0.18, 0, 0.14) self-block at step 0!
    ver_self_hit = rt_wide.check_swept_clearance(
        wps_into_shelf, tool_cap, held_obb, exclude_initial_held_volume=False
    )
    assert ver_self_hit.decision == "blocked" and ver_self_hit.safe_travel_distance_m <= 0.02, ver_self_hit

    # With default initial held-volume / `held_entity_ids` exclusion: ZERO 0-step self-block -> CLEAR!
    ver_wide_clear = rt_wide.check_swept_clearance(
        wps_into_shelf, tool_cap, held_obb, held_entity_ids=["spice_bottle"]
    )
    assert ver_wide_clear.decision == "clear", ver_wide_clear
    assert ver_wide_clear.safe_travel_fraction == pytest.approx(1.0, abs=1e-4)
    assert ver_wide_clear.metrics["excluded_held_voxel_count"] > 0

    # Narrow shelf: carried `held_obb` MUST STILL collide with external narrow shelf walls (NOT at step 0!)
    rt_narrow = EvidenceSceneRuntime(frame_id="world")
    rt_narrow.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid, width=160, height=120, fx=145.0, fy=145.0,
                world_from_camera=T_wc, boxes=[held_bottle_box, *narrow_walls],
            )
            for cid, T_wc in (("cam_l", cam_l), ("cam_r", cam_r), ("cam_top", cam_top))
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=True,
    )
    ver_narrow = rt_narrow.check_swept_clearance(
        wps_into_shelf, tool_cap, held_obb, held_entity_ids=["spice_bottle"]
    )
    assert ver_narrow.decision == "blocked", ver_narrow
    assert ver_narrow.safe_travel_distance_m >= 0.08, f"Should travel up to narrow shelf entrance, not 0-step! Got: {ver_narrow}"
    assert ver_narrow.first_blocking_xyz_m is not None and ver_narrow.first_blocking_xyz_m[0] >= -0.05

    # Blind pocket behind opaque screen while carrying bottle -> MUST STILL return `unknown` (never `clear`!)
    cam_single = _v4_m3_clearance_look_at_opencv((-0.45, 0.0, 0.36), (0.05, 0.0, 0.14))
    screen = ((-0.04, -0.02, -0.14, 0.14, 0.0, 0.30), (110, 110, 120))
    rt_blind = EvidenceSceneRuntime(frame_id="world")
    rt_blind.ingest_frames(
        [
            _render_raycast_frame(
                camera_id="front", width=160, height=120, fx=145.0, fy=145.0,
                world_from_camera=cam_single, boxes=[held_bottle_box, screen],
            )
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    # Path detours around screen into occluded shadow behind it while carrying bottle
    ver_blind = rt_blind.check_swept_clearance(
        [(-0.18, 0.0, 0.14), (-0.18, 0.22, 0.14), (0.12, 0.22, 0.14), (0.12, 0.0, 0.14)],
        tool_cap,
        held_obb,
        held_entity_ids=["spice_bottle"],
    )
    assert ver_blind.decision == "unknown", ver_blind
    assert ver_blind.reobservation_hint is not None

    # --- Part B: `SpatialRelationEvaluator.assess_approach_clearance` ---
    def _eval_views(boxes_list, *, obs_ns: int, tag: str) -> dict[str, CalibratedCameraObservation]:
        return {
            cid: _frame_to_cal_obs(
                _render_raycast_frame(
                    camera_id=cid, width=160, height=120, fx=145.0, fy=145.0,
                    world_from_camera=T_wc, boxes=boxes_list,
                ),
                observation_id=f"{cid}_{tag}",
                observation_ns=obs_ns,
                camera_role="static",
            )
            for cid, T_wc in (("cam_l", cam_l), ("cam_r", cam_r), ("cam_top", cam_top))
        }

    ev = SpatialRelationEvaluator("robocasa_held_approach")
    ev.register_baseline(_eval_views([held_bottle_box, *wide_walls], obs_ns=100_000_000, tag="open"))

    # Without held exclusion: bottle sitting right at start (-0.18, 0, 0.14) falsely blocks at 0 steps!
    ver_app_raw = ev.assess_approach_clearance(
        (-0.18, 0.0, 0.14),
        (0.08, 0.0, 0.14),
        corridor_radius_m=0.025,
        auto_exclude_held_lifecycle=False,
    )
    assert ver_app_raw.decision == "blocked" and ver_app_raw.max_safe_distance_m <= 0.02, ver_app_raw

    # With explicit `held_obb` OR `held_entity_ids`: bottle self-points ignored -> `clear`!
    ver_app_obb = ev.assess_approach_clearance(
        (-0.18, 0.0, 0.14),
        (0.08, 0.0, 0.14),
        corridor_radius_m=0.025,
        held_obb=held_obb,
        held_entity_ids=["spice_bottle"],
    )
    assert ver_app_obb.decision == "clear", ver_app_obb
    assert ver_app_obb.metrics["excluded_held_hit_count"] > 0

    # A declaration alone must preserve the measured obstacle.
    ev.mark_entity_held("spice_bottle", effector_id="right_hand")
    ver_app_auto = ev.assess_approach_clearance(
        (-0.18, 0.0, 0.14),
        (0.08, 0.0, 0.14),
        corridor_radius_m=0.025,
    )
    assert ver_app_auto.decision == "blocked", ver_app_auto
    assert "spice_bottle" not in ver_app_auto.metrics["excluded_held_entity_ids"]

    # External blocking wall ahead in the corridor -> STILL returns `blocked` at the real wall (not 0-step!)
    wall_ahead = ((0.00, 0.04, -0.10, 0.10, 0.0, 0.25), (150, 90, 90))
    ev.ingest_observations(_eval_views([held_bottle_box, wall_ahead], obs_ns=200_000_000, tag="wall"))
    ver_app_wall = ev.assess_approach_clearance(
        (-0.18, 0.0, 0.14),
        (0.08, 0.0, 0.14),
        corridor_radius_m=0.025,
        held_obb=held_obb,
        held_entity_ids=["spice_bottle"],
    )
    assert ver_app_wall.decision == "blocked", ver_app_wall
    assert ver_app_wall.max_safe_distance_m >= 0.08, ver_app_wall
    assert ver_app_wall.first_obstacle_xyz_m is not None and ver_app_wall.first_obstacle_xyz_m[0] >= -0.06


def test_swept_clearance_blocked_dominates_exclude_mask_unknown_prefix() -> None:
    """Pillar 2 regression (RoboColiseum v3.5): head-camera `exclude_mask` over `waypoints[0]`
    makes seg 0 start `unknown` at alpha=0.0, which MUST NOT mask measured physical collisions
    later in the same segment or subsequent segments (`blocked > unknown > clear`), while keeping
    `safe_travel_distance_m` conservatively capped at `min(first_unknown_dist, first_collision_dist)`."""
    cam_head = _v4_m3_clearance_look_at_opencv((0.0, -0.55, 0.72), (0.0, 0.0, 0.08))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    # Front face at y = -0.02 is directly visible to `cam_head` and intersects the swept capsule at y = 0.0
    wall_box = ((0.06, 0.14, -0.02, 0.06, 0.0, 0.22), (200, 60, 50))
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.05), radius_m=0.018)

    def _build_exclude_mask_over_point(frame: RGBDFrameInput, world_pt: tuple[float, float, float], pad_px: int = 18) -> np.ndarray:
        h, w = frame.depth_m.shape
        T_inv = np.linalg.inv(frame.world_from_camera_4x4)
        p_cam = T_inv[:3, :3] @ np.asarray(world_pt, dtype=np.float64) + T_inv[:3, 3]
        K = frame.intrinsics_3x3
        uc = int(round(p_cam[0] * K[0, 0] / p_cam[2] + K[0, 2]))
        vc = int(round(p_cam[1] * K[1, 1] / p_cam[2] + K[1, 2]))
        mask = np.zeros((h, w), dtype=bool)
        mask[max(0, vc - pad_px) : min(h, vc + pad_px + 1), max(0, uc - pad_px) : min(w, uc + pad_px + 1)] = True
        return mask

    wp0 = (-0.18, 0.0, 0.10)
    wp_mid = (-0.06, 0.0, 0.10)
    wp_hit = (0.12, 0.0, 0.10)

    # Scene 1: head camera with robot-arm `exclude_mask` covering `waypoints[0]` + physical obstacle ahead!
    raw_obs = _render_raycast_frame(
        camera_id="head",
        width=200,
        height=150,
        fx=180.0,
        fy=180.0,
        world_from_camera=cam_head,
        boxes=[wall_box],
    )
    excl = _build_exclude_mask_over_point(raw_obs, wp0, pad_px=20)
    masked_obs = RGBDFrameInput(
        camera_id=raw_obs.camera_id,
        rgb_u8=raw_obs.rgb_u8,
        depth_m=raw_obs.depth_m,
        intrinsics_3x3=raw_obs.intrinsics_3x3,
        world_from_camera_4x4=raw_obs.world_from_camera_4x4,
        mount=raw_obs.mount,
        exclude_mask=excl,
    )
    rt = EvidenceSceneRuntime(frame_id="world")
    rt.ingest_frames(
        [masked_obs],
        clock_id="clk",
        observation_ns=100_000_000,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=True,
    )

    # Case A: multi-segment (seg 0 starts in exclude_mask -> unknown; seg 1 collides with wall_box!)
    ver_multi = rt.check_swept_clearance([wp0, wp_mid, wp_hit], tool_cap, step_m=0.010)
    assert ver_multi.decision == "blocked", ver_multi
    assert ver_multi.first_blocking_segment == 1, ver_multi
    assert ver_multi.first_blocking_xyz_m is not None, ver_multi
    assert 0.04 <= ver_multi.first_blocking_xyz_m[0] <= 0.16, ver_multi.first_blocking_xyz_m
    assert ver_multi.blocking_entity_id is not None, ver_multi
    assert ver_multi.safe_travel_distance_m == pytest.approx(0.0, abs=1e-6), ver_multi
    assert ver_multi.safe_travel_fraction == pytest.approx(0.0, abs=1e-6), ver_multi
    assert ver_multi.reobservation_hint is None, ver_multi
    assert ver_multi.segments[0].status == "unknown"
    assert ver_multi.segments[1].status == "blocked" and ver_multi.segments[1].occupied_voxel_count > 0

    # Case B: single-segment (seg 0 starts in exclude_mask at alpha=0.0 AND hits wall_box later in seg 0!)
    ver_single = rt.check_swept_clearance([wp0, wp_hit], tool_cap, step_m=0.010)
    assert ver_single.decision == "blocked", ver_single
    assert ver_single.first_blocking_segment == 0, ver_single
    assert ver_single.first_blocking_xyz_m is not None, ver_single
    assert ver_single.blocking_entity_id is not None, ver_single
    assert ver_single.safe_travel_distance_m == pytest.approx(0.0, abs=1e-6), ver_single
    assert ver_single.safe_travel_fraction == pytest.approx(0.0, abs=1e-6), ver_single
    assert ver_single.reobservation_hint is None, ver_single

    # Case C (Control): no physical obstacle ahead -> exclude_mask over wp0 MUST still stay `unknown` (never `clear`!)
    raw_clear = _render_raycast_frame(
        camera_id="head",
        width=200,
        height=150,
        fx=180.0,
        fy=180.0,
        world_from_camera=cam_head,
        boxes=[],
    )
    masked_clear = RGBDFrameInput(
        camera_id=raw_clear.camera_id,
        rgb_u8=raw_clear.rgb_u8,
        depth_m=raw_clear.depth_m,
        intrinsics_3x3=raw_clear.intrinsics_3x3,
        world_from_camera_4x4=raw_clear.world_from_camera_4x4,
        mount=raw_clear.mount,
        exclude_mask=_build_exclude_mask_over_point(raw_clear, wp0, pad_px=20),
    )
    rt_clear = EvidenceSceneRuntime(frame_id="world")
    rt_clear.ingest_frames(
        [masked_clear],
        clock_id="clk",
        observation_ns=100_000_000,
        plane_hint=plane,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    ver_ctrl = rt_clear.check_swept_clearance([wp0, wp_mid, wp_hit], tool_cap, step_m=0.010)
    assert ver_ctrl.decision == "unknown", ver_ctrl
    assert ver_ctrl.safe_travel_distance_m == pytest.approx(0.0, abs=1e-6), ver_ctrl
    assert ver_ctrl.reobservation_hint is not None, ver_ctrl


def test_es_rv0_historical_swept_clearance_never_leaks_newer_field() -> None:
    """es-rv0: Historical check_swept_clearance at a revision committed without a clearance field
    MUST evaluate strictly from that revision's retained RGB-D views (never leaking a newer field)
    and raise RevisionConflict if those historical views have been evicted.
    """
    cam_top = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.60],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    box_40 = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.040), (200, 70, 50))
    f_box = _render_raycast_frame(camera_id="overhead", width=96, height=96, fx=120.0, fy=120.0, world_from_camera=cam_top, plane_z=0.0, boxes=[box_40])
    f_empty = _render_raycast_frame(camera_id="overhead", width=96, height=96, fx=120.0, fy=120.0, world_from_camera=cam_top, plane_z=0.0, boxes=[])
    wps = [(-0.01, 0.0, 0.041), (0.01, 0.0, 0.041)]
    cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.001), 0.008)

    # Case 1: Box at R1 (enable_clearance_field=False) -> Empty at R2 (enable_clearance_field=True)
    rt1 = EvidenceSceneRuntime(frame_id="world")
    r1 = rt1.ingest_frames([f_box], clock_id="cam", observation_ns=0, enable_entity_graph=False, enable_clearance_field=False)["cursor"]
    r2 = rt1.ingest_frames([f_empty], clock_id="cam", observation_ns=1_000_000, enable_entity_graph=False, enable_clearance_field=True)["cursor"]
    v_r1_hist = rt1.check_swept_clearance(wps, cap, cursor=r1)
    v_r2_now = rt1.check_swept_clearance(wps, cap, cursor=r2)
    assert v_r1_hist.decision == "blocked", f"R1 historical had box, must stay blocked: {v_r1_hist}"
    assert v_r2_now.decision == "clear", f"R2 head is empty, must be clear: {v_r2_now}"

    # Case 2: Reverse — Empty at R1 (enable_clearance_field=False) -> Box at R2 (enable_clearance_field=True)
    rt2 = EvidenceSceneRuntime(frame_id="world")
    r1_b = rt2.ingest_frames([f_empty], clock_id="cam", observation_ns=0, enable_entity_graph=False, enable_clearance_field=False)["cursor"]
    r2_b = rt2.ingest_frames([f_box], clock_id="cam", observation_ns=1_000_000, enable_entity_graph=False, enable_clearance_field=True)["cursor"]
    assert rt2.check_swept_clearance(wps, cap, cursor=r1_b).decision == "clear"
    assert rt2.check_swept_clearance(wps, cap, cursor=r2_b).decision == "blocked"

    # Case 3: Control — Box at R1 with explicit clearance field -> Empty at R2 with explicit clearance field
    rt3 = EvidenceSceneRuntime(frame_id="world")
    r1_c = rt3.ingest_frames([f_box], clock_id="cam", observation_ns=0, enable_entity_graph=False, enable_clearance_field=True)["cursor"]
    r2_c = rt3.ingest_frames([f_empty], clock_id="cam", observation_ns=1_000_000, enable_entity_graph=False, enable_clearance_field=True)["cursor"]
    assert rt3.check_swept_clearance(wps, cap, cursor=r1_c).decision == "blocked"
    assert rt3.check_swept_clearance(wps, cap, cursor=r2_c).decision == "clear"

    # Case 4: Evicted R1 RGB-D views without clearance field -> RevisionConflict (fail-closed!)
    rt4 = EvidenceSceneRuntime(frame_id="world", max_retained_rgbd_revisions=1)
    r1_d = rt4.ingest_frames([f_box], clock_id="cam", observation_ns=0, enable_entity_graph=False, enable_clearance_field=False)["cursor"]
    rt4.ingest_frames([f_empty], clock_id="cam", observation_ns=1_000_000, enable_entity_graph=False, enable_clearance_field=True)
    with pytest.raises(RevisionConflict):
        rt4.check_swept_clearance(wps, cap, cursor=r1_d)



# --- Consolidated from test_v411_wrist_guard_and_thin_handle_clearance.py ---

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


def _v411_wrist_guard_render_frame(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 220.0,
    fy: float = 220.0,
    plane_z: float = 0.0,
    mount: str = "head",
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
    return_box_masks: bool = False,
) -> Any:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)
    hit_id = np.full((len(dirs_w),), -1, dtype=np.int32)

    for b_idx, ((x0, x1, y0, y1, z0, z1), col) in enumerate(boxes):
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        hit_id[hit] = b_idx

    depth = np.where(
        np.isfinite(t_best) & (t_best >= min_depth_m) & (t_best <= max_depth_m),
        t_best,
        np.nan,
    ).reshape(height, width).astype(np.float32)

    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        camera_convention="opencv",
        mount=mount,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        observation_ns=observation_ns,
        sensor_clock_id="sim",
    )
    if return_box_masks:
        hit_hw = hit_id.reshape(height, width)
        masks = [(hit_hw == i) for i in range(len(boxes))]
        return frame, masks
    return frame


def test_v411_tool_tip_clearance_thin_handle_hollow_rim_and_empty_air_honesty() -> None:
    """Item 2: jaw-span/any_span detects thin hollow mug handle without hiding empty-air misses or foreground occluders."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("thin_handle_clearance")

    # Hollow mug handle loop at z = 0.135..0.145 with a 24 mm open hole centered at (0.0, 0.0, 0.14):
    # Two thin 6 mm handle struts at x = -0.015..-0.009 and x = +0.009..+0.015 (open air at x in [-0.009, +0.009])!
    # Tabletop sits 14 cm behind at z = 0.0.
    handle_left = ((-0.016, -0.010, -0.018, 0.018, 0.136, 0.144), (210, 80, 60))
    handle_right = ((0.010, 0.016, -0.018, 0.018, 0.136, 0.144), (210, 80, 60))
    tc_handle = (0.0, 0.0, 0.140)
    tc_empty_miss = (0.085, 0.0, 0.140)

    f_wrist = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(0.0, 0.0, 0.44),
        target=(0.0, 0.0, 0.0),
        boxes=[handle_left, handle_right],
        width=240,
        height=240,
        fx=320.0,
        fy=320.0,
        mount="wrist",
        observation_ns=10_000_000,
    )
    # Inject a single stray flying-pixel noise spike right at tc_empty_miss to verify single-pixel noise immunity!
    proj_miss = f_wrist.project_world_to_pixel(tc_empty_miss)
    assert proj_miss is not None
    depth_noisy = f_wrist.depth_m.copy()
    depth_noisy[int(round(proj_miss[1])), int(round(proj_miss[0]))] = float(proj_miss[2])
    f_wrist_noisy = CalibratedRGBDFrame(
        camera_id=f_wrist.camera_id,
        rgb_u8=f_wrist.rgb_u8,
        depth_m=depth_noisy,
        intrinsics_3x3=f_wrist.intrinsics_3x3,
        world_from_camera_4x4=f_wrist.world_from_camera_4x4,
        camera_convention="opencv",
        mount="wrist",
        observation_ns=10_000_000,
        sensor_clock_id="sim",
    )

    scene.writer.ingest_frames(
        [f_wrist_noisy],
        config=IngestConfig(
            enable_entity_graph=False,
            enable_clearance_field=False,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
    )

    # 1. Default `center_median` mode shoots through the open 20 mm handle loop -> `observed_free` (v4.0/v4.1 compat!)
    res_med = scene.queries.check_clearance(ToolTipQuery(tool_center_xyz_m=tc_handle))
    assert res_med.status == "observed_free", res_med
    assert res_med.data["foreground_occupancy_mode"] == "center_median"

    # 2. `foreground_occupancy_mode="any_span"` with `jaw_span_m=0.040` catches the thin handle bars -> `occupied`!
    res_span = scene.queries.check_clearance(
        ToolTipQuery(
            tool_center_xyz_m=tc_handle,
            foreground_occupancy_mode="any_span",
            jaw_span_m=0.040,
        )
    )
    assert res_span.status == "occupied", res_span
    assert res_span.data["foreground_occupancy_mode"] == "any_span"
    assert res_span.data["views"]["wrist"]["aperture_hit_pixels"] >= 3, res_span.data["views"]["wrist"]

    # 3. Passing `jaw_span_m` alone also activates the jaw-span foreground check cleanly!
    res_span_auto = scene.queries.check_clearance(
        ToolTipQuery(tool_center_xyz_m=tc_handle, jaw_span_m=0.040)
    )
    assert res_span_auto.status == "occupied", res_span_auto

    # 4. Directional `jaw_axis_world`: X-axis bridges the two handle bars -> `occupied`;
    #    Y-axis runs purely along the open central slot (x=0, with tight surface_tol_m=0.006) -> `observed_free`!
    res_ax_x = scene.queries.check_clearance(
        ToolTipQuery(
            tool_center_xyz_m=tc_handle,
            foreground_occupancy_mode="any_span",
            jaw_span_m=0.040,
            jaw_axis_world=(1.0, 0.0, 0.0),
            surface_tol_m=0.012,
        )
    )
    assert res_ax_x.status == "occupied", res_ax_x

    res_ax_y = scene.queries.check_clearance(
        ToolTipQuery(
            tool_center_xyz_m=tc_handle,
            foreground_occupancy_mode="any_span",
            jaw_span_m=0.040,
            jaw_axis_world=(0.0, 1.0, 0.0),
            surface_tol_m=0.006,
            min_foreground_pixels=3,
        )
    )
    assert res_ax_y.status == "observed_free", res_ax_y

    # 5. Real empty-air miss (+ single-pixel depth spike!) MUST still report `observed_free`!
    res_miss = scene.queries.check_clearance(
        ToolTipQuery(
            tool_center_xyz_m=tc_empty_miss,
            foreground_occupancy_mode="any_span",
            jaw_span_m=0.045,
            min_foreground_pixels=3,
        )
    )
    assert res_miss.status == "observed_free", res_miss

    # 6. Foreground occluder strictly in front of the handle (at z = 0.28 m) MUST still report `occluded_unknown`!
    occluder = ((-0.08, 0.08, -0.08, 0.08, 0.27, 0.29), (90, 90, 90))
    f_occ = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(0.0, 0.0, 0.44),
        target=(0.0, 0.0, 0.0),
        boxes=[handle_left, handle_right, occluder],
        width=240,
        height=240,
        fx=320.0,
        fy=320.0,
        mount="wrist",
        observation_ns=40_000_000,
    )
    scene.writer.ingest_frames(
        [f_occ],
        config=IngestConfig(
            enable_entity_graph=False,
            enable_clearance_field=False,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    res_occ = scene.queries.check_clearance(
        ToolTipQuery(
            tool_center_xyz_m=tc_handle,
            foreground_occupancy_mode="any_span",
            jaw_span_m=0.045,
        )
    )
    assert res_occ.status == "occluded_unknown", res_occ



# --- Consolidated from test_v45_rim_pinch_vo_fixtures_and_capsules.py ---

def _v45_rim_pinch_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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


def _render_hollow_bowl_or_boxes(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    elliptical_bowls: list[tuple[tuple[float, float, float, float, float, float, float], tuple[int, int, int]]] = (),
    width: int = 240,
    height: int = 190,
    fx: float = 280.0,
    fy: float = 280.0,
    plane_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    """Analytical raytracer supporting AABB boxes + elliptical hollow bowls `(cx, cy, a_outer, b_outer, wall_t, z0, z1)`."""
    cx_p, cy_p = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx_p], [0.0, fy, cy_p], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v45_rim_pinch_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx_p) / fx, (vv - cy_p) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (178, 180, 184), dtype=np.uint8)

    for (x0, x1, y0, y1, z0, z1), col in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col

    for (bcx, bcy, a_out, b_out, wt, z0, z1), col in elliptical_bowls:
        a_in = max(0.01, a_out - wt)
        b_in = max(0.01, b_out - wt)
        # Intersect top rim annulus (z = z1) + inner bottom disk (z = z0 + 0.008) + outer & inner elliptical walls
        for z_pl, r_lo_scale, r_hi_scale in ((z1, 1.0, 1.0), (z0 + 0.008, 0.0, 1.0)):
            valid_d = np.abs(dz) > 1e-6
            t_pl = np.where(valid_d, (z_pl - ori[2]) / np.where(valid_d, dz, 1.0), np.inf)
            px = ori[0] + t_pl * dirs_w[:, 0] - bcx
            py = ori[1] + t_pl * dirs_w[:, 1] - bcy
            q_out = (px / a_out) ** 2 + (py / b_out) ** 2
            q_in = (px / a_in) ** 2 + (py / b_in) ** 2
            if r_lo_scale > 0.5:
                in_reg = (q_out <= 1.0) & (q_in >= 1.0)
            else:
                in_reg = q_in <= 1.0
            hit = valid_d & (t_pl > 0.03) & in_reg & (t_pl < t_best)
            t_best = np.where(hit, t_pl, t_best)
            rgb[hit] = col
        # Elliptical outer and inner cylindrical walls
        for ax_e, bx_e in ((a_out, b_out), (a_in, b_in)):
            ox, oy = (ori[0] - bcx) / ax_e, (ori[1] - bcy) / bx_e
            dx_e, dy_e = dirs_w[:, 0] / ax_e, dirs_w[:, 1] / bx_e
            qa = dx_e * dx_e + dy_e * dy_e
            qb = 2.0 * (ox * dx_e + oy * dy_e)
            qc = ox * ox + oy * oy - 1.0
            disc = qb * qb - 4.0 * qa * qc
            ok_q = (qa > 1e-12) & (disc >= 0.0)
            sd = np.sqrt(np.maximum(disc, 0.0))
            for sgn in (-1.0, 1.0):
                t_c = np.where(ok_q, (-qb + sgn * sd) / np.where(ok_q, 2.0 * qa, 1.0), np.inf)
                zc = ori[2] + t_c * dirs_w[:, 2]
                hit = ok_q & (t_c > 0.03) & (zc >= z0) & (zc <= z1) & (t_c < t_best)
                t_best = np.where(hit, t_c, t_best)
                rgb[hit] = col

    depth_m = np.where(np.isfinite(t_best) & (t_best <= 4.0), t_best, 0.0).reshape(height, width).astype(np.float32)
    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=0.03,
        max_depth_m=4.0,
        observation_ns=observation_ns,
    )


def test_v45_es_aau_multi_finger_capsules_and_wide_room_latency() -> None:
    """es-aau: 48 articulated hand capsules (< 5 ms, zero T01 self-voxel false positives, >= 3 cm real obstacle kept) + wide-room <= 100 ms p50."""
    # 1. >= 40 (48) articulated hand + arm capsules over 180k points: overhead < 5 ms!
    rng = np.random.default_rng(7)
    pts_180k = rng.uniform([-2.0, -2.0, 0.0], [2.0, 2.0, 2.0], size=(180_000, 3))
    hand_center = np.array([0.20, 0.00, 0.22], dtype=np.float64)
    hand_caps: list[Capsule3D] = []
    # 5 fingers x 3 phalanges + 3 thumb + palm + wrist + 28 forearm/arm links = 48 capsules!
    for f_i in range(5):
        fy = -0.04 + 0.02 * f_i
        for seg in range(3):
            p0 = (float(hand_center[0] + 0.025 * seg), float(hand_center[1] + fy), float(hand_center[2] - 0.015 * seg))
            p1 = (float(hand_center[0] + 0.025 * (seg + 1)), float(hand_center[1] + fy), float(hand_center[2] - 0.015 * (seg + 1)))
            hand_caps.append(Capsule3D(p0_local_m=p0, p1_local_m=p1, radius_m=0.009))
    for i in range(33):
        p0 = (float(hand_center[0] - 0.02 * (i + 1)), float(hand_center[1] + 0.005 * (i % 3 - 1)), float(hand_center[2] + 0.012 * i))
        p1 = (float(hand_center[0] - 0.02 * (i + 2)), float(hand_center[1] + 0.005 * (i % 3 - 1)), float(hand_center[2] + 0.012 * (i + 1)))
        hand_caps.append(Capsule3D(p0_local_m=p0, p1_local_m=p1, radius_m=0.018))
    assert len(hand_caps) == 48

    ts_cap: list[float] = []
    for _ in range(7):
        t0 = time.perf_counter()
        _ = mask_points_in_world_capsules(pts_180k, hand_caps, pad_m=0.020)
        ts_cap.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(ts_cap)) < 5.0, f"48-capsule filtering over 180k pts exceeded 5 ms: p50={np.median(ts_cap):.2f} ms"

    # 2. T01 splayed-finger self-voxel vs real obstacle >= 3 cm away:
    #    - splayed_finger_bleed box sits ~1.0–1.5 cm from finger capsules (inside 2.0 cm self-bleed margin -> filtered!)
    #    - real_obstacle box sits >= 5 cm ahead along +Y (outside self-bleed margin -> preserved!)
    splayed_bleed = ((0.205, 0.245, -0.02, 0.02, 0.185, 0.215), (140, 140, 145))
    real_obs = ((0.18, 0.26, 0.12, 0.20, 0.0, 0.30), (210, 60, 50))
    f_h = _render_hollow_bowl_or_boxes(
        "cam_h",
        cam_pos=(0.22, -0.45, 0.65),
        target=(0.22, 0.04, 0.15),
        boxes=[splayed_bleed, real_obs],
        observation_ns=1_000_000,
    )
    client = SceneClient.in_process(SceneService())
    try:
        sc = client.open_scene("es_aau_hand_caps")
        sc.writer.ingest_frames(
            [f_h],
            config=IngestConfig(
                stride=1,
                enable_entity_graph=True,
                enable_clearance_field=True,
            ),
            robot_state=RobotState(link_capsules_world=tuple(hand_caps)),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.018)
        T0 = np.eye(4, dtype=np.float64)
        T0[:3, 3] = [0.22, 0.00, 0.22]
        # Moving AWAY from real obstacle (along -Y): MUST NOT false-block at step 0 on splayed fingers!
        #
        # The observability gate is deliberately left at its honest default: this test
        # isolates COLLISION behaviour, so it asserts the absence of a false `blocked`.
        # A corridor that is merely under-observed must report `unknown` (never `clear`),
        # which is not a false block -- so `min_observed_free_ratio` must NOT be zeroed
        # to force a `clear` verdict out of absent evidence.
        T_clear = np.eye(4, dtype=np.float64)
        T_clear[:3, 3] = [0.22, -0.10, 0.22]
        v_clear = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(T0, T_clear),
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="allow_unknown_with_ratio",
            )
        )
        assert v_clear.status != "blocked", v_clear
        if v_clear.status == "clear":
            assert v_clear.safe_travel_fraction is not None and v_clear.safe_travel_fraction >= 0.99
        else:
            assert v_clear.status == "unknown", v_clear
            assert v_clear.reobservation_hint is not None, v_clear

        # Moving INTO real obstacle (along +Y): MUST still block on real obstacle!
        # `blocked` strictly dominates `unknown`, so this holds under any evidence policy.
        T_hit = np.eye(4, dtype=np.float64)
        T_hit[:3, 3] = [0.22, 0.18, 0.22]
        v_hit = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(T0, T_hit),
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="allow_unknown_with_ratio",
            )
        )
        assert v_hit.status == "blocked", v_hit
        assert v_hit.safe_travel_fraction is not None and v_hit.safe_travel_fraction < 0.85
    finally:
        client.close()

    # 3. Wide multi-camera room (3 x 480x640, ~180k surfels) under unmerge_crowded_clusters="auto": p50 <= 100 ms!
    def _make_wide_view(cid: str, cam_pos: tuple[float, float, float], seed: int) -> CalibratedViewAdapter:
        r = np.random.default_rng(seed)
        H, W = 480, 640
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = cam_pos
        T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -0.5, 0.866], [0.0, -0.866, -0.5]], dtype=np.float64)
        depth = np.full((H, W), 2.0, dtype=np.float32)
        rgb = r.integers(40, 220, size=(H, W, 3), dtype=np.uint8)
        for k in range(12):
            y0, x0 = 40 + (k // 4) * 130, 40 + (k % 4) * 145
            depth[y0 : y0 + 90, x0 : x0 + 110] = 1.15 + 0.08 * (k % 3) + r.uniform(-0.015, 0.015, size=(90, 110))
            rgb[y0 : y0 + 90, x0 : x0 + 110] = r.integers(30, 230, size=(1, 1, 3), dtype=np.uint8)
            rgb[y0 + 20 : y0 + 70, x0 + 25 : x0 + 85] = r.integers(30, 230, size=(1, 1, 3), dtype=np.uint8)
        return CalibratedViewAdapter(camera_id=cid, rgb_u8=rgb, depth_m=depth, intrinsics_3x3=K, world_from_camera_4x4=T)

    wide_views = [_make_wide_view(f"wide_{i}", (i * 0.6 - 0.6, -1.2, 1.4), i) for i in range(3)]
    ts_vg: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = build_volumetric_entity_graph(
            wide_views,
            support_plane_z_m=0.0,
            stride=1,
            unmerge_crowded_clusters="auto",
            robot_link_capsules_world=hand_caps,
        )
        ts_vg.append((time.perf_counter() - t0) * 1000.0)
    p50_vg = float(np.median(ts_vg))
    graph_budget_ms = 100.0 * latency_budget_scale()
    assert p50_vg <= graph_budget_ms, f"Wide-room volumetric_graph_ms p50 exceeded {graph_budget_ms:g} ms: {p50_vg:.1f} ms ({ts_vg})"



# --- Consolidated from test_v451_far_plane_and_thin_utensil.py ---

def _v451_far_plane_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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


def _render_open_backdrop_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    table_xy: tuple[float, float, float, float] | None = (0.04, 0.36, -0.16, 0.16),
    plane_z: float = 0.0,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    width: int = 240,
    height: int = 190,
    fx: float = 250.0,
    fy: float = 250.0,
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    backdrop_value: float = float("nan"),
    posinf_top_rows: int = 0,
    far_plane_is_free_space: bool = False,
    exclude_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    """Analytical pinhole raytracer with finite tabletop island surrounded by open sky (NaN / +inf / 0.0)."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v451_far_plane_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    t_best = np.full(len(dirs_w), np.inf, dtype=np.float64)
    rgb = np.full((len(dirs_w), 3), (32, 36, 44), dtype=np.uint8)

    if table_xy is not None:
        tx0, tx1, ty0, ty1 = table_xy
        dz = dirs_w[:, 2]
        t_pl = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
        hx = ori[0] + t_pl * dirs_w[:, 0]
        hy = ori[1] + t_pl * dirs_w[:, 1]
        in_table = (t_pl >= min_depth_m) & (t_pl <= max_depth_m) & (hx >= tx0) & (hx <= tx1) & (hy >= ty0) & (hy <= ty1)
        t_best = np.where(in_table, t_pl, t_best)
        rgb[in_table] = (182, 184, 188)

    for (x0, x1, y0, y1, z0, z1), col in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best) & (tmin <= max_depth_m)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col

    hit_finite = np.isfinite(t_best) & (t_best <= max_depth_m)
    depth_m = np.where(hit_finite, t_best, backdrop_value).reshape(height, width).astype(np.float32)
    if posinf_top_rows > 0:
        sky_top = ~hit_finite.reshape(height, width)
        sky_top[posinf_top_rows:, :] = False
        depth_m[sky_top] = np.float32(np.inf)

    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        mount="head",
        valid_mask=valid_mask,
        exclude_mask=exclude_mask,
        observation_ns=observation_ns,
        far_plane_is_free_space=far_plane_is_free_space,
    )


def _make_pose_at(xyz: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def test_v451_open_backdrop_far_plane_free_space_semantics() -> None:
    """es-cib AC #1: default fail-closed vs opt-in open-backdrop far-plane free space + obstacle priority."""
    # Small floating tabletop around x=[0.08, 0.34], y=[-0.12, 0.12] seen from a low oblique head camera:
    # the air above the cube (z=0.10..0.32) projects directly onto raw NaN/+inf open sky (>60% of frame).
    cube = ((0.18, 0.23, -0.025, 0.025, 0.0, 0.055), (220, 60, 48))
    cam_pos = (-0.28, -0.22, 0.22)
    target = (0.20, 0.0, 0.06)
    table_xy = (0.08, 0.34, -0.12, 0.12)

    f_default = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=float("nan"),
        posinf_top_rows=45,
        far_plane_is_free_space=False,
        observation_ns=1_000_000,
    )
    # Confirm significant NaN/+inf backdrop AND finite foreground exist
    nan_or_inf_ratio = float(np.mean(np.isnan(f_default.depth_m) | np.isposinf(f_default.depth_m)))
    assert nan_or_inf_ratio >= 0.55, f"Expected open backdrop with >=55% NaN/+inf, got {nan_or_inf_ratio:.2f}"
    assert int(np.count_nonzero(np.isfinite(f_default.depth_m))) >= 1000

    f_optin = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=float("nan"),
        posinf_top_rows=45,
        far_plane_is_free_space=True,
        observation_ns=2_000_000,
    )
    # Same open-backdrop scene WITH a real foreground obstacle directly across the approach/swept corridor!
    blocker = ((0.185, 0.225, -0.04, 0.04, 0.14, 0.17), (55, 130, 215))
    f_blocked = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube, blocker],
        backdrop_value=float("nan"),
        posinf_top_rows=45,
        far_plane_is_free_space=True,
        observation_ns=3_000_000,
    )

    # Overhead corridor from z=0.28 down to z=0.10 directly above cube (projects onto open sky!)
    corr_start = (0.205, 0.0, 0.20)
    corr_end = (0.205, 0.0, 0.10)
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.015)

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Default far_plane_is_free_space=False -> strictly fail-closed (`unknown`)!
        sc_def = client.open_scene("v451_fp_default")
        sc_def.writer.ingest_frames(
            [f_default],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )

        app_def = sc_def.queries.check_clearance(
            CorridorQuery(start_xyz_m=corr_start, target_xyz_m=corr_end, corridor_radius_m=0.018)
        )
        assert app_def.status == "unknown", app_def
        assert app_def.metrics["far_plane_free_space_used"] is False
        assert app_def.metrics["fabricated_depth"] is False

        sw_def = sc_def.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)),
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="conservative",
            )
        )
        assert sw_def.status == "unknown", sw_def
        assert sw_def.metrics["far_plane_free_space_used"] is False
        assert sw_def.metrics["observed_free_far_plane_probes"] == 0
        assert sw_def.metrics["fabricated_depth"] is False

        aff_def = sc_def.queries.propose_contacts("cube", ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.08), seed_world_xyz_m=(0.205, 0.0, 0.045), support_plane_z_m=0.0))
        assert aff_def.status != "ready", f"Default fail-closed must NOT certify open-sky grasp: {aff_def}"

        # (b1) Opt-in via frame flag far_plane_is_free_space=True -> clear & ready!
        sc_opt = client.open_scene("v451_fp_optin_frame")
        sc_opt.writer.ingest_frames(
            [f_optin],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )

        app_opt = sc_opt.queries.check_clearance(
            CorridorQuery(start_xyz_m=corr_start, target_xyz_m=corr_end, corridor_radius_m=0.018)
        )
        assert app_opt.status == "clear", app_opt
        assert app_opt.metrics["far_plane_free_space_used"] is True
        assert app_opt.metrics["observed_free_far_plane_samples"] > 0
        assert app_opt.metrics["fabricated_depth"] is False

        sw_opt = sc_opt.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)),
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="conservative",
            )
        )
        assert sw_opt.status == "clear", sw_opt
        assert sw_opt.observed_free_ratio is not None and sw_opt.observed_free_ratio >= 0.99
        assert sw_opt.metrics["far_plane_free_space_used"] is True
        assert sw_opt.metrics["observed_free_far_plane_probes"] > 0
        assert sw_opt.metrics["fabricated_depth"] is False

        # Out-of-FOV corridor above the top of the camera frustum MUST stay fail-closed (`unknown`)!
        sw_oof = sc_opt.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_make_pose_at((0.205, 0.0, 0.32)), _make_pose_at((0.205, 0.0, 0.25))),
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="conservative",
            )
        )
        assert sw_oof.status == "unknown", sw_oof

        aff_opt = sc_opt.queries.propose_contacts("cube", ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.08), seed_world_xyz_m=(0.205, 0.0, 0.045), support_plane_z_m=0.0))
        assert_unverified_contact(aff_opt)
        assert len(aff_opt.candidates) >= 1
        assert aff_opt.candidates[0]["neighbor_clearance_decision"] == "clear"
        assert aff_opt.metrics["far_plane_free_space_used"] is True
        assert aff_opt.metrics["fabricated_depth"] is False

        # (b2) Opt-in via batch override `ingest_frames(..., far_plane_is_free_space=True)` on a default frame!
        sc_batch = client.open_scene("v451_fp_optin_batch")
        sc_batch.writer.ingest_frames(
            [f_default],
            config=IngestConfig(
                enable_entity_graph=True,
                far_plane_is_free_space=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        app_batch = sc_batch.queries.check_clearance(
            CorridorQuery(start_xyz_m=corr_start, target_xyz_m=corr_end, corridor_radius_m=0.018)
        )
        assert app_batch.status == "clear", app_batch
        sw_batch = sc_batch.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)),
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="conservative",
            )
        )
        assert sw_batch.status == "clear", sw_batch
        assert sw_batch.metrics["far_plane_free_space_used"] is True

        # (b3) Cache invalidation: toggling far_plane_is_free_space False -> True on identical depth buffer updates snapshot!
        sc_def.writer.ingest_frames(
            [f_default],
            config=IngestConfig(
                clock_id="evidencescene-clock",
                observation_ns=2_500_000,
                enable_entity_graph=True,
                far_plane_is_free_space=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sw_toggled = sc_def.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)),
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="conservative",
            )
        )
        assert sw_toggled.status == "clear", sw_toggled
        assert sw_toggled.metrics["far_plane_free_space_used"] is True

        # (c) Real foreground obstacle intersecting corridor STILL returns `blocked` even when far_plane_is_free_space=True!
        sc_blk = client.open_scene("v451_fp_blocked")
        sc_blk.writer.ingest_frames(
            [f_blocked],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )

        app_blk = sc_blk.queries.check_clearance(
            CorridorQuery(start_xyz_m=corr_start, target_xyz_m=corr_end, corridor_radius_m=0.018)
        )
        assert app_blk.status == "blocked", app_blk
        assert app_blk.metrics["fabricated_depth"] is False

        sw_blk = sc_blk.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)),
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="conservative",
            )
        )
        assert sw_blk.status == "blocked", sw_blk
        assert sw_blk.metrics["fabricated_depth"] is False
    finally:
        client.close()


def test_v451_far_plane_fail_closed_controls_dropout_exclude_and_dead_frame() -> None:
    """es-cib safety controls: 0.0 dropout, exclude_mask, and all-NaN dead frames MUST stay fail-closed."""
    cube = ((0.18, 0.23, -0.025, 0.025, 0.0, 0.055), (220, 60, 48))
    cam_pos = (-0.28, -0.22, 0.22)
    target = (0.20, 0.0, 0.06)
    table_xy = (0.08, 0.34, -0.12, 0.12)
    corr_start = (0.205, 0.0, 0.20)
    corr_end = (0.205, 0.0, 0.10)
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.015)

    # Control 1: 0.0 depth dropout pixels (NOT raw NaN/+inf) even with far_plane_is_free_space=True -> MUST stay unknown!
    f_zero_drop = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=0.0,
        far_plane_is_free_space=True,
        observation_ns=1_000_000,
    )

    # Control 2: exclude_mask=True across upper image (robot arm occluding sky) -> MUST stay unknown!
    excl = np.zeros((190, 240), dtype=np.bool_)
    excl[:130, :] = True
    f_excluded = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        backdrop_value=float("nan"),
        exclude_mask=excl,
        far_plane_is_free_space=True,
        observation_ns=2_000_000,
    )

    # Control 3: All-NaN dead/dropped depth frame (0 finite foreground pixels) -> MUST stay unknown!
    f_dead_nan = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=None,
        boxes=[],
        backdrop_value=float("nan"),
        far_plane_is_free_space=True,
        observation_ns=3_000_000,
    )
    assert int(np.count_nonzero(np.isfinite(f_dead_nan.depth_m))) == 0

    client = SceneClient.in_process(SceneService())
    try:
        # 1. 0.0 dropout stays strictly unknown
        sc_z = client.open_scene("v451_ctrl_zero_dropout")
        sc_z.writer.ingest_frames(
            [f_zero_drop],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        assert sc_z.queries.check_clearance(CorridorQuery(corr_start, corr_end)).status == "unknown"
        sw_z = sc_z.queries.check_clearance(
            SweptPathQuery(waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)), tool_capsule=tool_cap, held_obb=None)
        )
        assert sw_z.status == "unknown", sw_z
        assert sw_z.metrics["observed_free_far_plane_probes"] == 0

        # 2. exclude_mask=True stays strictly unknown
        sc_e = client.open_scene("v451_ctrl_exclude_mask")
        sc_e.writer.ingest_frames(
            [f_excluded],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        assert sc_e.queries.check_clearance(CorridorQuery(corr_start, corr_end)).status == "unknown"
        sw_e = sc_e.queries.check_clearance(
            SweptPathQuery(waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)), tool_capsule=tool_cap, held_obb=None)
        )
        assert sw_e.status == "unknown", sw_e
        assert sw_e.metrics["observed_free_far_plane_probes"] == 0

        # 3. All-NaN dead frame stays strictly unknown AND does not carve previously observed obstacles!
        sc_d = client.open_scene("v451_ctrl_dead_nan")
        sc_d.writer.ingest_frames(
            [f_dead_nan],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        assert sc_d.queries.check_clearance(CorridorQuery(corr_start, corr_end)).status == "unknown"
        sw_d = sc_d.queries.check_clearance(
            SweptPathQuery(waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)), tool_capsule=tool_cap, held_obb=None)
        )
        assert sw_d.status == "unknown", sw_d
        assert sw_d.metrics["observed_free_far_plane_probes"] == 0

        # Also verify dead all-NaN frame ingested AFTER a real blocked scene does NOT carve away the real obstacle!
        blocker = ((0.185, 0.225, -0.04, 0.04, 0.14, 0.17), (55, 130, 215))
        f_real_blk = _render_open_backdrop_scene(
            "head",
            cam_pos=cam_pos,
            target=target,
            table_xy=table_xy,
            boxes=[cube, blocker],
            backdrop_value=float("nan"),
            far_plane_is_free_space=True,
            observation_ns=4_000_000,
        )
        f_dead_after = _render_open_backdrop_scene(
            "head_2",
            cam_pos=cam_pos,
            target=target,
            table_xy=None,
            boxes=[],
            backdrop_value=float("nan"),
            far_plane_is_free_space=True,
            observation_ns=5_000_000,
        )
        sc_carve = client.open_scene("v451_ctrl_dead_no_carve")
        sc_carve.writer.ingest_frames(
            [f_real_blk],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc_carve.writer.ingest_frames(
            [f_dead_after],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sw_after_dead = sc_carve.queries.check_clearance(
            SweptPathQuery(waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)), tool_capsule=tool_cap, held_obb=None)
        )
        assert sw_after_dead.status == "blocked", sw_after_dead
    finally:
        client.close()


def test_far_plane_invalid_mask_negative_and_out_of_range_depth_fail_closed() -> None:
    """Under far_plane_is_free_space=True, only valid raw NaN/+inf rays certify clear; masked/invalid depth stays unknown."""
    cube = ((0.18, 0.23, -0.025, 0.025, 0.0, 0.055), (220, 60, 48))
    cam_pos = (-0.28, -0.22, 0.22)
    target = (0.20, 0.0, 0.06)
    table_xy = (0.08, 0.34, -0.12, 0.12)
    corr_start = (0.205, 0.0, 0.20)
    corr_end = (0.205, 0.0, 0.10)
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.015)

    # Reference frame with finite tabletop + cube foreground and open backdrop so valid foreground count is >> 16
    f_ref = _render_open_backdrop_scene(
        "head",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[cube],
        max_depth_m=4.0,
        backdrop_value=float("nan"),
        far_plane_is_free_space=True,
        observation_ns=1_000_000,
    )
    fg_mask = np.isfinite(f_ref.depth_m) & (f_ref.depth_m >= f_ref.min_depth_m) & (f_ref.depth_m <= f_ref.max_depth_m)
    assert int(np.count_nonzero(fg_mask)) >= 1000
    all_valid = np.ones_like(fg_mask, dtype=bool)
    # Foreground pixels remain valid so has_verified_finite_foreground_depth() stays True,
    # while open-backdrop pixels are explicitly marked valid_mask=False.
    fg_only_valid = fg_mask.copy()

    positive_cases = [
        ("pos_valid_nan", float("nan"), all_valid, 10_000_000),
        ("pos_valid_posinf", float("inf"), all_valid, 20_000_000),
    ]
    negative_cases = [
        ("neg_masked_nan", float("nan"), fg_only_valid, 30_000_000),
        ("neg_masked_posinf", float("inf"), fg_only_valid, 40_000_000),
        ("neg_neginf", float("-inf"), all_valid, 50_000_000),
        ("neg_negative_finite", -0.5, all_valid, 60_000_000),
        ("neg_out_of_range_gt_max_depth", 6.0, all_valid, 70_000_000),
    ]

    client = SceneClient.in_process(SceneService())
    try:
        for name, backdrop_val, vmask, ts_ns in positive_cases:
            frame = _render_open_backdrop_scene(
                "head",
                cam_pos=cam_pos,
                target=target,
                table_xy=table_xy,
                boxes=[cube],
                max_depth_m=4.0,
                backdrop_value=backdrop_val,
                far_plane_is_free_space=True,
                valid_mask=vmask,
                observation_ns=ts_ns,
            )
            sc = client.open_scene(f"fp_ctrl_{name}")
            sc.writer.ingest_frames(
                [frame],
                config=IngestConfig(enable_entity_graph=False),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            corr = sc.queries.check_clearance(
                CorridorQuery(start_xyz_m=corr_start, target_xyz_m=corr_end, corridor_radius_m=0.018)
            )
            assert corr.status == "clear", (name, corr)
            assert corr.metrics["far_plane_free_space_used"] is True, (name, corr.metrics)
            assert corr.metrics["observed_free_far_plane_samples"] > 0, (name, corr.metrics)
            assert corr.metrics["fabricated_depth"] is False, (name, corr.metrics)

            sw = sc.queries.check_clearance(
                SweptPathQuery(
                    waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)),
                    tool_capsule=tool_cap,
                    held_obb=None,
                    unknown_policy="conservative",
                )
            )
            assert sw.status == "clear", (name, sw)
            assert sw.metrics["far_plane_free_space_used"] is True, (name, sw.metrics)
            assert sw.metrics["observed_free_far_plane_probes"] > 0, (name, sw.metrics)
            assert sw.metrics["fabricated_depth"] is False, (name, sw.metrics)

        for name, backdrop_val, vmask, ts_ns in negative_cases:
            frame = _render_open_backdrop_scene(
                "head",
                cam_pos=cam_pos,
                target=target,
                table_xy=table_xy,
                boxes=[cube],
                max_depth_m=4.0,
                backdrop_value=backdrop_val,
                far_plane_is_free_space=True,
                valid_mask=vmask,
                observation_ns=ts_ns,
            )
            sc = client.open_scene(f"fp_ctrl_{name}")
            sc.writer.ingest_frames(
                [frame],
                config=IngestConfig(enable_entity_graph=False),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            corr = sc.queries.check_clearance(
                CorridorQuery(start_xyz_m=corr_start, target_xyz_m=corr_end, corridor_radius_m=0.018)
            )
            assert corr.status == "unknown", (name, corr)
            assert corr.metrics["far_plane_free_space_used"] is False, (name, corr.metrics)
            assert corr.metrics["observed_free_far_plane_samples"] == 0, (name, corr.metrics)
            assert corr.metrics["fabricated_depth"] is False, (name, corr.metrics)

            sw = sc.queries.check_clearance(
                SweptPathQuery(
                    waypoints=(_make_pose_at(corr_start), _make_pose_at(corr_end)),
                    tool_capsule=tool_cap,
                    held_obb=None,
                    unknown_policy="conservative",
                )
            )
            assert sw.status == "unknown", (name, sw)
            assert sw.metrics["far_plane_free_space_used"] is False, (name, sw.metrics)
            assert sw.metrics["observed_free_far_plane_probes"] == 0, (name, sw.metrics)
            assert sw.metrics["fabricated_depth"] is False, (name, sw.metrics)
    finally:
        client.close()


def test_clearance_unknown_cause_disambiguation_and_camera_mount_awareness() -> None:
    """ClearanceReceipt natively disambiguates out_of_camera_fov / foreground_occlusion / depth_dropout / no_observation and camera mount capability."""
    # Foreground opaque barrier wall at x in [0.12, 0.16], y in [-0.14, 0.14], z in [0.0, 0.24]
    # Seen from fixed_world camera at (-0.30, 0.0, 0.20) looking toward (0.25, 0.0, 0.10):
    # - Space strictly behind wall (x=0.28, y=0.0, z=0.10) is in-FOV and shadowed -> foreground_occlusion
    # - Space far outside frustum (x=0.25, y=0.95, z=0.60) is outside FOV -> out_of_camera_fov
    # - Open sky with NaN depth under far_plane_is_free_space=False (x=0.25, y=0.0, z=0.26) -> depth_dropout
    wall = ((0.12, 0.16, -0.14, 0.14, 0.0, 0.24), (95, 115, 145))
    cam_pos = (-0.30, 0.0, 0.20)
    target = (0.25, 0.0, 0.10)
    table_xy = (0.04, 0.45, -0.22, 0.22)

    f_fixed_base = _render_open_backdrop_scene(
        "fixed_cam",
        cam_pos=cam_pos,
        target=target,
        table_xy=table_xy,
        boxes=[wall],
        backdrop_value=float("nan"),
        far_plane_is_free_space=False,
        observation_ns=1_000_000,
    )
    f_fixed = replace(f_fixed_base, mount="fixed_world")
    f_wrist = replace(
        _render_open_backdrop_scene(
            "wrist_cam",
            cam_pos=(-0.28, -0.02, 0.20),
            target=target,
            table_xy=table_xy,
            boxes=[wall],
            backdrop_value=float("nan"),
            far_plane_is_free_space=False,
            observation_ns=1_000_000,
        ),
        mount="wrist",
    )

    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.025), 0.012)
    occ_start, occ_end = (0.28, -0.02, 0.10), (0.28, 0.02, 0.10)
    oof_start, oof_end = (0.25, 0.90, 0.65), (0.25, 0.96, 0.65)
    drop_start, drop_end = (0.25, -0.02, 0.28), (0.25, 0.02, 0.28)
    clear_start, clear_end = (0.02, -0.02, 0.12), (0.02, 0.02, 0.12)

    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as srv:
        client = SceneClient.connect(srv.url, use_shm=True)
        try:
            # 1. Empty scene (no ingested observations) -> no_observation, camera_repositioning_supported=False
            sc_empty = client.open_scene("clr_cause_empty")
            sw_empty = sc_empty.queries.check_clearance(
                SweptPathQuery(waypoints=(_make_pose_at(clear_start), _make_pose_at(clear_end)), tool_capsule=tool_cap, held_obb=None)
            )
            assert sw_empty.status == "unknown", sw_empty
            assert sw_empty.unknown_cause == "no_observation", sw_empty
            assert sw_empty.camera_repositioning_supported is False
            assert sw_empty.reobservation_hint is not None
            assert sw_empty.reobservation_hint["unknown_cause"] == "no_observation"
            assert sw_empty.reobservation_hint["camera_repositioning_supported"] is False
            assert sw_empty.reobservation_hint["recommended_camera_role"] is None

            tt_empty = sc_empty.queries.check_clearance(ToolTipQuery(tool_center_xyz_m=clear_start))
            assert tt_empty.unknown_cause == "no_observation"
            assert tt_empty.camera_repositioning_supported is False

            # 2. Fixed-only rig (mount="fixed_world"): disambiguates all 3 projective causes & suppresses mobile hints
            sc_fixed = client.open_scene("clr_cause_fixed")
            sc_fixed.writer.ingest_frames(
                [f_fixed],
                config=IngestConfig(enable_entity_graph=False, enable_clearance_field=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )

            # 2a. Clear baseline -> unknown_cause=None, camera_repositioning_supported=False
            sw_clr = sc_fixed.queries.check_clearance(
                SweptPathQuery(waypoints=(_make_pose_at(clear_start), _make_pose_at(clear_end)), tool_capsule=tool_cap, held_obb=None)
            )
            assert sw_clr.status == "clear", sw_clr
            assert sw_clr.unknown_cause is None
            assert sw_clr.camera_repositioning_supported is False

            # 2b. Foreground occlusion behind opaque wall (SweptPathQuery + WholeArmTrajectoryQuery + CorridorQuery + ToolTipQuery)
            sw_occ = sc_fixed.queries.check_clearance(
                SweptPathQuery(waypoints=(_make_pose_at(occ_start), _make_pose_at(occ_end)), tool_capsule=tool_cap, held_obb=None)
            )
            assert sw_occ.status == "unknown", sw_occ
            assert sw_occ.unknown_cause == "foreground_occlusion", sw_occ
            assert sw_occ.camera_repositioning_supported is False
            assert sw_occ.reobservation_hint is not None
            assert sw_occ.reobservation_hint["unknown_cause"] == "foreground_occlusion"
            assert sw_occ.reobservation_hint["camera_repositioning_supported"] is False
            assert sw_occ.reobservation_hint["recommended_camera_role"] is None
            assert sw_occ.reobservation_hint["recommended_camera_id"] is None
            assert sw_occ.reobservation_hint["recommended_viewpoint_xyz_m"] is None

            wa_occ = sc_fixed.queries.check_clearance(
                WholeArmTrajectoryQuery(
                    link_capsule_frames=(
                        (Capsule3D(occ_start, (occ_start[0], occ_start[1], occ_start[2] + 0.03), 0.012),),
                        (Capsule3D(occ_end, (occ_end[0], occ_end[1], occ_end[2] + 0.03), 0.012),),
                    ),
                    held_obb=None,
                )
            )
            assert wa_occ.status == "unknown", wa_occ
            assert wa_occ.unknown_cause == "foreground_occlusion", wa_occ
            assert wa_occ.camera_repositioning_supported is False
            assert wa_occ.reobservation_hint is not None
            assert wa_occ.reobservation_hint["recommended_camera_role"] is None

            corr_occ = sc_fixed.queries.check_clearance(
                CorridorQuery(start_xyz_m=occ_start, target_xyz_m=occ_end, corridor_radius_m=0.012)
            )
            assert corr_occ.status == "unknown", corr_occ
            assert corr_occ.unknown_cause == "foreground_occlusion", corr_occ
            assert corr_occ.camera_repositioning_supported is False
            assert corr_occ.reobservation_hint is not None
            assert corr_occ.reobservation_hint["recommended_camera_role"] is None

            tt_occ = sc_fixed.queries.check_clearance(ToolTipQuery(tool_center_xyz_m=occ_start))
            assert tt_occ.status == "occluded_unknown", tt_occ
            assert tt_occ.unknown_cause == "foreground_occlusion", tt_occ
            assert tt_occ.camera_repositioning_supported is False

            # 2c. Out of camera FOV
            sw_oof = sc_fixed.queries.check_clearance(
                SweptPathQuery(waypoints=(_make_pose_at(oof_start), _make_pose_at(oof_end)), tool_capsule=tool_cap, held_obb=None)
            )
            assert sw_oof.status == "unknown", sw_oof
            assert sw_oof.unknown_cause == "out_of_camera_fov", sw_oof
            assert sw_oof.camera_repositioning_supported is False
            assert sw_oof.reobservation_hint is not None
            assert sw_oof.reobservation_hint["unknown_cause"] == "out_of_camera_fov"

            corr_oof = sc_fixed.queries.check_clearance(
                CorridorQuery(start_xyz_m=oof_start, target_xyz_m=oof_end, corridor_radius_m=0.012)
            )
            assert corr_oof.status == "unknown", corr_oof
            assert corr_oof.unknown_cause == "out_of_camera_fov", corr_oof
            assert corr_oof.camera_repositioning_supported is False

            tt_oof = sc_fixed.queries.check_clearance(ToolTipQuery(tool_center_xyz_m=oof_start))
            assert tt_oof.status == "occluded_unknown", tt_oof
            assert tt_oof.unknown_cause == "out_of_camera_fov", tt_oof
            assert tt_oof.camera_repositioning_supported is False

            # 2d. Depth dropout (in-FOV NaN without far_plane_is_free_space=True)
            sw_drop = sc_fixed.queries.check_clearance(
                SweptPathQuery(waypoints=(_make_pose_at(drop_start), _make_pose_at(drop_end)), tool_capsule=tool_cap, held_obb=None)
            )
            assert sw_drop.status == "unknown", sw_drop
            assert sw_drop.unknown_cause == "depth_dropout", sw_drop
            assert sw_drop.camera_repositioning_supported is False

            corr_drop = sc_fixed.queries.check_clearance(
                CorridorQuery(start_xyz_m=drop_start, target_xyz_m=drop_end, corridor_radius_m=0.012)
            )
            assert corr_drop.status == "unknown", corr_drop
            assert corr_drop.unknown_cause == "depth_dropout", corr_drop

            tt_drop = sc_fixed.queries.check_clearance(ToolTipQuery(tool_center_xyz_m=drop_start))
            assert tt_drop.status == "occluded_unknown", tt_drop
            assert tt_drop.unknown_cause == "depth_dropout", tt_drop

            # 3. Mobile/wrist camera present -> camera_repositioning_supported=True and actionable wrist hint populated
            sc_mob = client.open_scene("clr_cause_wrist")
            sc_mob.writer.ingest_frames(
                [f_fixed, f_wrist],
                config=IngestConfig(enable_entity_graph=False, enable_clearance_field=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            sw_mob = sc_mob.queries.check_clearance(
                SweptPathQuery(waypoints=(_make_pose_at(occ_start), _make_pose_at(occ_end)), tool_capsule=tool_cap, held_obb=None)
            )
            assert sw_mob.status == "unknown", sw_mob
            assert sw_mob.unknown_cause == "foreground_occlusion"
            assert sw_mob.camera_repositioning_supported is True
            assert sw_mob.reobservation_hint is not None
            assert sw_mob.reobservation_hint["camera_repositioning_supported"] is True
            assert sw_mob.reobservation_hint["recommended_camera_role"] == "wrist"
            assert sw_mob.reobservation_hint["recommended_camera_id"] == "wrist_cam"
            assert sw_mob.reobservation_hint["recommended_viewpoint_xyz_m"] is not None

            corr_mob = sc_mob.queries.check_clearance(
                CorridorQuery(start_xyz_m=occ_start, target_xyz_m=occ_end, corridor_radius_m=0.012)
            )
            assert corr_mob.status == "unknown"
            assert corr_mob.unknown_cause == "foreground_occlusion"
            assert corr_mob.camera_repositioning_supported is True
            assert corr_mob.reobservation_hint is not None
            assert corr_mob.reobservation_hint["recommended_camera_role"] == "wrist"
            assert corr_mob.reobservation_hint["recommended_camera_id"] == "wrist_cam"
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


def _pose_at(xyz: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def test_v47_es_7vr_held_obb_spatial_cluster_exclusion_and_merged_region_free_space() -> None:
    """es-7vr (P1): spatial held-OBB cluster exclusion across ID churn + merged-region free-space fusion when shadowed."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        # --- Part (a): Re-clustered auto-entity `obj_*` overlapping rigidly transformed held_obb at waypoints[0] ---
        # Bowl carried near TCP=(0.18, 0.0, 0.28), shifted 1.8 cm downward in live depth (re-clustered as `obj_0`, NOT `bowl`!)
        held_bowl_live = ((0.125, 0.235, -0.055, 0.055, 0.205, 0.275), (210, 120, 70), "live_bowl")
        far_wall = ((0.44, 0.48, -0.14, 0.14, 0.0, 0.40), (90, 120, 180), "far_wall")
        f_held, _ = _render_boxes_and_rot_boxes(
            "head",
            cam_pos=(0.25, -0.58, 0.42),
            target=(0.28, 0.0, 0.22),
            boxes=[held_bowl_live, far_wall],
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=1_000_000,
        )
        sc_h = client.open_scene("v47_7vr_held_spatial")
        sc_h.writer.ingest_frames(
            [f_held],
            config=IngestConfig(
                enable_entity_graph=True,
                enable_clearance_field=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        # Confirm live bowl was auto-clustered as `obj_*` (NOT `bowl`!)
        ents = sc_h.queries.entities().entity_states_3d
        assert "bowl" not in ents and any(k.startswith("obj_") for k in ents), ents

        tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.04), 0.016)
        held_obb_local = OrientedBox3D(
            center_xyz_m=(0.0, 0.0, -0.025),
            extents_xyz_m=(0.10, 0.10, 0.065),
            rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            principal_axis_xyz=(1.0, 0.0, 0.0),
            up_alignment_cos=0.0,
        )

        # Short forward sweep into open air: MUST be `clear` (zero self-block from re-clustered `obj_*`!)
        sw_clear = sc_h.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_pose_at((0.18, 0.0, 0.28)), _pose_at((0.28, 0.0, 0.28))),
                tool_capsule=tool_cap,
                held_obb=held_obb_local,
                held_entity_ids=("bowl",),
                held_obb_frame="tool",
                unknown_policy="conservative",
            )
        )
        assert sw_clear.status == "clear", sw_clear
        assert len(sw_clear.metrics["spatial_excluded_held_entity_ids"]) >= 1
        assert sw_clear.metrics["excluded_held_voxel_count"] > 0

        # Longer sweep colliding with real `far_wall` at x=0.44: MUST still strictly return `blocked`!
        sw_blk = sc_h.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_pose_at((0.18, 0.0, 0.28)), _pose_at((0.42, 0.0, 0.28))),
                tool_capsule=tool_cap,
                held_obb=held_obb_local,
                held_entity_ids=("bowl",),
                held_obb_frame="tool",
                unknown_policy="conservative",
            )
        )
        assert sw_blk.status == "blocked", sw_blk

        # --- Part (b): Recessed cavity shadowed after `update_region_memory` (`use_merged_region_memory=True` vs `False`) ---
        # Deep bin/shelf cavity x=[0.14, 0.36], y=[-0.10, 0.10], floor=0.0, tall rim=0.14
        bx0, bx1, by0, by1 = 0.14, 0.36, -0.10, 0.10
        wt = 0.016
        bin_walls = [
            ((bx0, bx1, by0, by0 + wt, 0.0, 0.14), (95, 115, 155), "wall"),
            ((bx0, bx1, by1 - wt, by1, 0.0, 0.14), (95, 115, 155), "wall"),
            ((bx0, bx0 + wt, by0 + wt, by1 - wt, 0.0, 0.14), (95, 115, 155), "wall"),
            ((bx1 - wt, bx1, by0 + wt, by1 - wt, 0.0, 0.14), (95, 115, 155), "wall"),
        ]
        # Low oblique fixed camera cannot see inside the tall-walled recessed cavity (occluded by front wall!)
        f_fixed, _ = _render_boxes_and_rot_boxes(
            "fixed_head",
            cam_pos=(0.25, -0.45, 0.24),
            target=(0.25, 0.0, 0.08),
            boxes=bin_walls,
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=1_000_000,
        )
        # Close-up overhead wrist camera peeks straight into the empty cavity!
        f_wrist_empty, _ = _render_boxes_and_rot_boxes(
            "wrist",
            cam_pos=(0.25, 0.0, 0.42),
            target=(0.25, 0.0, 0.0),
            boxes=bin_walls,
            width=200,
            height=170,
            fx=250.0,
            fy=250.0,
            mount="wrist",
            observation_ns=2_000_000,
        )
        sc_m = client.open_scene("v47_7vr_merged_cavity")
        sc_m.writer.ingest_frames(
            [f_fixed],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc_m.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="fridge_shelf",
                mode="container",
                bounds_xy_m=(bx0, bx1, by0, by1),
                floor_z_m=0.0,
                rim_z_m=0.14,
                wall_peel_m=0.018,
            )
        )
        # Merge close-up unobstructed wrist scan into `fridge_shelf`
        m_res = sc_m.writer.update_region_memory(
            RegionMergeParams(
                region_id="fridge_shelf",
                update_clearance_field=True,
                update_entity_graph=False,
            ),
            [f_wrist_empty],
        )
        assert m_res.data["visible_cavity_fraction"] >= 0.85, m_res

        # Re-ingest ONLY the fixed oblique camera (recessed interior is now shadowed from fixed camera!)
        f_fixed_2, _ = _render_boxes_and_rot_boxes(
            "fixed_head",
            cam_pos=(0.25, -0.45, 0.24),
            target=(0.25, 0.0, 0.08),
            boxes=bin_walls,
            width=240,
            height=190,
            fx=270.0,
            fy=270.0,
            observation_ns=3_000_000,
        )
        sc_m.writer.ingest_frames(
            [f_fixed_2],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )

        # Swept insertion down into the shadowed recessed cavity (z=0.12 -> z=0.04)
        ins_wps = [_pose_at((0.25, 0.0, 0.12)), _pose_at((0.25, 0.0, 0.04))]
        ins_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.014)

        # Internal-knob ablation: use_merged_region_memory=False -> strictly fail-closed `unknown` (cavity shadowed!)
        sw_nomem = svc.get_runtime(sc_m.scene_id).check_swept_clearance(
            ins_wps,
            ins_cap,
            use_merged_region_memory=False,
        )
        assert sw_nomem.decision == "unknown", sw_nomem
        assert sw_nomem.metrics["used_merged_region_memory"] is False

        # Public SDK default (merged region memory enabled) -> `clear` using persisted calibrated wrist views (fabricated_depth=False)!
        sw_mem = sc_m.queries.check_clearance(
            SweptPathQuery(waypoints=ins_wps, tool_capsule=ins_cap, held_obb=None)
        )
        assert sw_mem.status == "clear", sw_mem
        assert sw_mem.metrics["used_merged_region_memory"] is True
        assert sw_mem.metrics["merged_region_free_probes"] > 0
        assert "fridge_shelf" in sw_mem.metrics["merged_region_ids_used"]
        assert sw_mem.metrics["fabricated_depth"] is False

        # Now place a REAL obstacle inside the cavity during close-up merge -> MUST strictly return `blocked`!
        inner_obs = ((0.22, 0.28, -0.03, 0.03, 0.0, 0.085), (210, 60, 50), "inner_obs")
        f_wrist_occ, _ = _render_boxes_and_rot_boxes(
            "wrist",
            cam_pos=(0.25, 0.0, 0.42),
            target=(0.25, 0.0, 0.0),
            boxes=[*bin_walls, inner_obs],
            width=200,
            height=170,
            fx=250.0,
            fy=250.0,
            mount="wrist",
            observation_ns=4_000_000,
        )
        sc_m.writer.update_region_memory(
            RegionMergeParams(
                region_id="fridge_shelf",
                replace=True,
                update_clearance_field=True,
                update_entity_graph=False,
            ),
            [f_wrist_occ],
        )
        sw_occ = sc_m.queries.check_clearance(
            SweptPathQuery(waypoints=ins_wps, tool_capsule=ins_cap, held_obb=None)
        )
        assert sw_occ.status == "blocked", sw_occ
    finally:
        client.close()



# --- Consolidated from test_v410_sparse_stereo_receptacle_parallax_and_swept_goal.py ---

def _look_at_world_from_camera(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= max(1e-9, float(np.linalg.norm(z_axis)))
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis /= max(1e-9, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(z_axis, x_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = pos
    return T


def _v410_sparse_stereo_pose_at(xyz: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64).reshape(3)
    return T


def _render_scene(
    camera_id: str,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    floor_z: float = 0.0,
    floor_bounds_xy: tuple[float, float, float, float] | None = None,
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    disks: Sequence[tuple[tuple[float, float], float, float, tuple[int, int, int], str]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 250.0,
    fy: float = 250.0,
    mount: str = "head",
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray], np.ndarray]:
    """Ray-cast tabletop, AABBs, and horizontal circular disks; return `(frame, masks, world_pts_hw3)`."""
    T_wc = _look_at_world_from_camera(cam_pos, target)
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    d_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
    d_w = d_cam @ T_wc[:3, :3].T
    o_w = T_wc[:3, 3]

    t_best = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    hit_id = np.full((height, width), -1, dtype=np.int32)
    labels: list[str] = []

    dz = d_w[..., 2]
    down = dz < -1e-6
    t_fl = np.where(down, (float(floor_z) - o_w[2]) / np.where(down, dz, -1.0), np.inf)
    fl_hit = down & (t_fl > 0.04) & (t_fl < t_best)
    if floor_bounds_xy is not None:
        fx0, fx1, fy0, fy1 = floor_bounds_xy
        px_f = o_w[0] + t_fl * d_w[..., 0]
        py_f = o_w[1] + t_fl * d_w[..., 1]
        fl_hit &= (px_f >= fx0) & (px_f <= fx1) & (py_f >= fy0) & (py_f <= fy1)
    t_best = np.where(fl_hit, t_fl, t_best)
    rgb[fl_hit] = (178, 174, 168)

    for (dcx, dcy), dr, dz_m, color, lbl in disks:
        lid = len(labels)
        labels.append(lbl)
        t_d = np.where(down, (float(dz_m) - o_w[2]) / np.where(down, dz, -1.0), np.inf)
        px = o_w[0] + t_d * d_w[..., 0] - float(dcx)
        py = o_w[1] + t_d * d_w[..., 1] - float(dcy)
        ok_d = down & (t_d > 0.04) & (t_d < t_best) & ((px * px + py * py) <= float(dr) ** 2)
        t_best = np.where(ok_d, t_d, t_best)
        rgb[ok_d] = color
        hit_id[ok_d] = lid

    for (x0, x1, y0, y1, z0, z1), color, lbl in boxes:
        lid = len(labels)
        labels.append(lbl)
        tmin = np.full((height, width), -np.inf, dtype=np.float64)
        tmax = np.full((height, width), np.inf, dtype=np.float64)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = d_w[..., ax]
            safe_d = np.where(np.abs(d_ax) > 1e-12, d_ax, 1e-12)
            t0 = (b0 - o_w[ax]) / safe_d
            t1 = (b1 - o_w[ax]) / safe_d
            tmin = np.maximum(tmin, np.minimum(t0, t1))
            tmax = np.minimum(tmax, np.maximum(t0, t1))
        ok = (tmax >= np.maximum(tmin, 0.04)) & (tmin < t_best)
        t_best = np.where(ok, np.maximum(tmin, 0.04), t_best)
        rgb[ok] = color
        hit_id[ok] = lid

    depth_m = np.where(np.isfinite(t_best), t_best, 0.0).astype(np.float32)
    world_pts = o_w[None, None, :] + np.where(np.isfinite(t_best), t_best, 0.0)[..., None] * d_w
    masks = {lbl: (hit_id == idx) for idx, lbl in enumerate(labels)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        min_depth_m=0.03,
        max_depth_m=3.0,
        mount=mount,
        observation_ns=int(observation_ns),
    )
    return frame, masks, world_pts


def test_v410_es_7x6_swept_clearance_terminal_target_exclusion_and_collision_phase() -> None:
    """es-7x6 (P1): terminal grasp-target exclusion & collision_phase ('transit' vs 'terminal_target')."""
    # Scene: unbound target bottle at (0.30, 0.0, 0.0..0.07) + midway transit pillar at (0.14, 0.0, 0.0..0.14)
    target_obj = ((0.275, 0.325, -0.025, 0.025, 0.0, 0.072), (220, 95, 65), "target")
    transit_pillar = ((0.12, 0.16, -0.03, 0.03, 0.0, 0.14), (85, 115, 185), "pillar")
    f_sc, _, _ = _render_scene(
        "head",
        cam_pos=(0.22, -0.56, 0.50),
        target=(0.22, 0.0, 0.09),
        floor_z=0.0,
        boxes=[target_obj, transit_pillar],
        observation_ns=1_000_000,
    )
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.045), 0.016)

    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        sc = client.open_scene("v410_7x6_swept")
        sc.writer.ingest_frames(
            [f_sc],
            config=IngestConfig(
                stride=1,
                enable_entity_graph=True,
                enable_clearance_field=True,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
        )

        # Approach arcing OVER the transit pillar (z=0.21) then descending straight onto the unbound target at (0.30, 0.0, 0.06)
        wps_clean_approach = [
            _v410_sparse_stereo_pose_at((0.08, 0.0, 0.21)),
            _v410_sparse_stereo_pose_at((0.30, 0.0, 0.20)),
            _v410_sparse_stereo_pose_at((0.30, 0.0, 0.06)),
        ]
        # (a) Without exclude_goal_radius_m -> hits the target itself, classified as `terminal_target`!
        v_term = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=wps_clean_approach,
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="conservative",
            )
        )
        assert v_term.status == "blocked", v_term
        assert v_term.collision_phase == "terminal_target", v_term
        assert v_term.distance_to_goal_m is not None and v_term.distance_to_goal_m <= 0.06
        assert v_term.metrics["collision_phase"] == "terminal_target"

        # (b) With exclude_goal_radius_m=0.065 -> intentional terminal target volume excluded, returns `clear`!
        v_clear = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=wps_clean_approach,
                tool_capsule=tool_cap,
                held_obb=None,
                exclude_goal_radius_m=0.065,
                exclude_target_xyz_m=(0.30, 0.0, 0.055),
                unknown_policy="conservative",
            )
        )
        assert v_clear.status == "clear", v_clear
        assert v_clear.collision_phase is None
        assert v_clear.distance_to_goal_m is None
        assert v_clear.metrics["excluded_goal_voxel_count"] > 0

        # (c) Low transit trajectory smashing into the midway pillar at x=0.14 EVEN WITH exclude_goal_radius_m=0.065
        # MUST remain strictly `blocked` with `collision_phase == "transit"`!
        wps_transit_hit = [
            _v410_sparse_stereo_pose_at((0.05, 0.0, 0.11)),
            _v410_sparse_stereo_pose_at((0.30, 0.0, 0.11)),
            _v410_sparse_stereo_pose_at((0.30, 0.0, 0.06)),
        ]
        v_transit = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=wps_transit_hit,
                tool_capsule=tool_cap,
                held_obb=None,
                exclude_goal_radius_m=0.065,
                exclude_target_xyz_m=(0.30, 0.0, 0.055),
                unknown_policy="conservative",
            )
        )
        assert v_transit.status == "blocked", v_transit
        assert v_transit.collision_phase == "transit", v_transit
        assert v_transit.distance_to_goal_m is not None and v_transit.distance_to_goal_m >= 0.12
        assert v_transit.metrics["collision_phase"] == "transit"
    finally:
        client.close()



# --- Consolidated from test_v4_phase2_quality.py ---

def _v4_phase2_quality_look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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
    T = _v4_phase2_quality_look_at_opencv(cam_pos, target)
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


def test_wave1b_start_pose_robot_exclude_mask_and_sor_stereo_denoising() -> None:
    """Wave 1B: robot-masked start pose clears without hiding obstacles/blind pockets; isolated stereo spikes denoised."""
    wp0 = (-0.14, 0.0, 0.16)
    wp_clear = (0.10, 0.0, 0.16)
    wp_wall = (0.16, 0.0, 0.16)
    gripper_box = ((-0.165, -0.115, -0.025, 0.025, 0.14, 0.22), (70, 75, 85))
    ext_wall = ((0.14, 0.18, -0.08, 0.08, 0.0, 0.30), (210, 55, 45))
    tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.05), radius_m=0.022)

    # 1. Physical robot gripper rendered at wp0 AND masked by exclude_mask -> clear corridor MUST be `clear`!
    f_raw, masks_raw = _render_opencv(
        "cam_l",
        cam_pos=(-0.38, -0.52, 0.68),
        target=(0.0, 0.0, 0.12),
        boxes=[gripper_box, ext_wall],
        width=200,
        height=160,
        fx=180.0,
        fy=180.0,
    )
    robot_mask = masks_raw[0]
    f_masked = RGBDFrameInput(
        camera_id=f_raw.camera_id,
        rgb_u8=f_raw.rgb_u8,
        depth_m=f_raw.depth_m,
        intrinsics_3x3=f_raw.intrinsics_3x3,
        world_from_camera_4x4=f_raw.world_from_camera_4x4,
        exclude_mask=robot_mask,
    )
    rt = EvidenceSceneRuntime(frame_id="world")
    rt.ingest_frames(
        [f_masked],
        clock_id="clk",
        observation_ns=10_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        stride=1,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    v_ok = rt.check_swept_clearance([wp0, wp_clear], tool_cap, step_m=0.01)
    assert v_ok.decision == "clear", v_ok
    assert v_ok.safe_travel_fraction == pytest.approx(1.0, abs=1e-4)
    assert v_ok.metrics["self_masked_start_probe_count"] > 0

    # Negative control: downstream external wall is STILL strictly caught as `blocked`!
    v_blk = rt.check_swept_clearance([wp0, wp_wall], tool_cap, step_m=0.01)
    assert v_blk.decision == "blocked", v_blk
    assert v_blk.safe_travel_distance_m > 0.15

    # 2. Isolated single-voxel stereo depth spike floating in mid-air MUST be denoised!
    f_clean, _ = _render_opencv(
        "stereo",
        cam_pos=(0.0, -0.55, 0.65),
        target=(0.0, 0.0, 0.10),
        boxes=[],
        width=200,
        height=150,
        fx=180.0,
        fy=180.0,
    )
    noisy_depth = f_clean.depth_m.copy()
    # Inject a single flying stereo pixel right on the path at world ~(0.0, 0.0, 0.16)
    T_inv = np.linalg.inv(f_clean.world_from_camera_4x4)
    p_mid_cam = T_inv[:3, :3] @ np.array([0.0, 0.0, 0.16]) + T_inv[:3, 3]
    u_sp = int(round(p_mid_cam[0] * f_clean.intrinsics_3x3[0, 0] / p_mid_cam[2] + f_clean.intrinsics_3x3[0, 2]))
    v_sp = int(round(p_mid_cam[1] * f_clean.intrinsics_3x3[1, 1] / p_mid_cam[2] + f_clean.intrinsics_3x3[1, 2]))
    noisy_depth[v_sp, u_sp] = float(p_mid_cam[2])
    f_noisy = RGBDFrameInput(
        camera_id="stereo",
        rgb_u8=f_clean.rgb_u8,
        depth_m=noisy_depth,
        intrinsics_3x3=f_clean.intrinsics_3x3,
        world_from_camera_4x4=f_clean.world_from_camera_4x4,
    )
    rt_s = EvidenceSceneRuntime(frame_id="world")
    rt_s.ingest_frames(
        [f_noisy],
        clock_id="clk",
        observation_ns=20_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        stride=1,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    v_den = rt_s.check_swept_clearance([(-0.14, 0.0, 0.16), (0.14, 0.0, 0.16)], tool_cap, step_m=0.01)
    assert v_den.metrics["denoised_isolated_voxel_count"] >= 1
    assert v_den.decision == "clear", v_den


@pytest.mark.parametrize("transport_mode", ["in_process", "http_binary"])
def test_robot_link_capsules_self_exclusion_and_real_obstacles(transport_mode: str) -> None:
    """Part 2 P0: robot_link_capsules_world removes unmasked robot links across Pillars 1/2/4 while keeping real obstacles/intruders."""
    from evidencescene.server import SceneHTTPServer

    carton = ((-0.18, -0.10, -0.04, 0.04, 0.0, 0.08), (210, 65, 50))
    wall_obs = ((0.19, 0.25, -0.06, 0.06, 0.0, 0.28), (110, 120, 130))
    robot_arm_t0 = ((-0.03, 0.03, -0.03, 0.03, 0.14, 0.24), (80, 90, 100))
    robot_arm_t1 = ((0.01, 0.07, 0.02, 0.08, 0.14, 0.24), (80, 90, 100))
    foreign_intruder = ((-0.18, -0.10, 0.10, 0.16, 0.0, 0.10), (40, 210, 60))

    cap_t0 = [{"p0_xyz_m": [0.0, 0.0, 0.12], "p1_xyz_m": [0.0, 0.0, 0.26], "radius_m": 0.06}]
    cap_t1 = [{"p0_xyz_m": [0.04, 0.05, 0.12], "p1_xyz_m": [0.04, 0.05, 0.26], "radius_m": 0.06}]

    def _mk_pair(boxes, obs_ns: int):
        f_l, _ = _render_opencv("cam_l", cam_pos=(-0.48, -0.52, 0.62), target=(0.02, 0.04, 0.08), boxes=boxes, width=200, height=160, fx=200.0, fy=200.0)
        f_r, _ = _render_opencv("cam_r", cam_pos=(0.48, -0.52, 0.62), target=(0.02, 0.04, 0.08), boxes=boxes, width=200, height=160, fx=200.0, fy=200.0)
        return [
            CalibratedRGBDFrame(
                camera_id=f.camera_id,
                rgb_u8=f.rgb_u8,
                depth_m=f.depth_m,
                intrinsics_3x3=f.intrinsics_3x3,
                world_from_camera_4x4=f.world_from_camera_4x4,
                sensor_clock_id="clk",
                observation_ns=obs_ns,
            )
            for f in (f_l, f_r)
        ]

    svc = SceneService()
    server: SceneHTTPServer | None = None
    try:
        if transport_mode == "http_binary":
            server = SceneHTTPServer(svc, host="127.0.0.1", port=0)
            server.start_background()
            client = SceneClient.connect(server.url, use_shm=False)
        else:
            client = SceneClient.in_process(svc)

        sc = client.open_scene(f"capsules_{transport_mode}")
        r0 = sc.writer.ingest_frames(
            _mk_pair([carton, wall_obs, robot_arm_t0], 10_000_000),
            config=IngestConfig(
                stride=2,
                enable_entity_graph=True,
                enable_clearance_field=True,
                enable_tracking=True,
            ),
            robot_state=RobotState(link_capsules_world=tuple(cap_t0)),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        # 1. No phantom robot-link entity near (0, 0, 0.19) in Pillar 1 entity_states_3d!
        ents = r0.entity_states_3d
        for eid, st in ents.items():
            c = st["obb"]["center_xyz_m"]
            assert not (abs(c[0]) < 0.05 and abs(c[1]) < 0.05 and c[2] > 0.12), f"Phantom robot entity {eid}: {c}"
        assert any(st["obb"]["center_xyz_m"][0] < -0.08 for st in ents.values()), ents
        assert r0.ingest_timing_ms["robot_capsule_count"] == 1

        # 2. Turn-0 swept clearance: moving from robot arm origin into free space is CLEAR (no self-block!),
        #    while moving into the real wall obstacle at x=+0.22 is STRICTLY BLOCKED!
        tool_cap = {"p0_local_m": [0.0, 0.0, -0.03], "p1_local_m": [0.0, 0.0, 0.03], "radius_m": 0.025}
        v_free = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[0.0, 0.0, 0.18], [0.0, 0.12, 0.18]],
                tool_capsule=tool_cap,
                held_obb=None,
                exclude_support_plane_m=0.015,
                unknown_policy="allow_unknown_with_ratio",
                min_observed_free_ratio=0.5,
            )
        )
        assert v_free.status == "clear", v_free

        v_wall = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[0.0, 0.0, 0.18], [0.22, 0.0, 0.18]],
                tool_capsule=tool_cap,
                held_obb=None,
                exclude_support_plane_m=0.015,
            )
        )
        assert v_wall.status == "blocked", v_wall

        # 3. Robot arm moves at T1 with updated robot_state -> ZERO false intruder or perturbation!
        tr1 = sc.writer.track_step(
            _mk_pair([carton, wall_obs, robot_arm_t1], 40_000_000),
            config=TrackConfig(detect_intruders=True),
            robot_state=RobotState(link_capsules_world=tuple(cap_t1)),
        )
        ev_kinds_1 = [e["kind"] for e in tr1.events]
        assert "intruder_interference" not in ev_kinds_1, tr1
        assert "external_perturbation" not in ev_kinds_1, tr1
        assert tr1.intruder_verdict is not None and tr1.intruder_verdict["detected"] is False, tr1.intruder_verdict

        # 4. Real foreign intruder appears outside robot_link_capsules_world -> MUST still trigger intruder_interference!
        tr2 = sc.writer.track_step(
            _mk_pair([carton, wall_obs, robot_arm_t1, foreign_intruder], 70_000_000),
            config=TrackConfig(detect_intruders=True),
            robot_state=RobotState(link_capsules_world=tuple(cap_t1)),
        )
        ev_kinds_2 = [e["kind"] for e in tr2.events]
        assert "intruder_interference" in ev_kinds_2, tr2
        assert tr2.intruder_verdict is not None and tr2.intruder_verdict["detected"] is True, tr2.intruder_verdict
        client.close()
    finally:
        if server is not None:
            server.stop()
        else:
            svc.shutdown()



# --- Consolidated from test_cap_physics_contracts.py ---

def test_es_2r7_mark_entity_held_bounds_stale_offset_and_preserves_reff_on_pos_only_waypoints():
    """es-2r7: (1) stale OBB far from TCP never embeds a phantom lever arm; (2) 3D pos-only waypoints preserve R_eff."""
    svc, _, scene = open_in_process_scene("es_2r7_scene")
    # Place an elongated horizontal bar at (0.0, 0.0, 0.03) and an obstacle pillar at (0.25, 0.14, 0.12)
    boxes = [
        {"id": "bar", "bounds": (-0.09, 0.09, -0.02, 0.02, 0.0, 0.04), "rgb": (200, 50, 50)},
        {"id": "pillar", "bounds": (0.22, 0.28, 0.06, 0.12, 0.0, 0.28), "rgb": (50, 180, 70)},
    ]
    f0, masks0 = render_box_scene_rgbd(
        camera_id="cam_top",
        cam_pos=(0.05, -0.55, 0.72),
        target=(0.08, 0.02, 0.05),
        boxes=boxes,
        observation_ns=1_000_000_000,
    )
    scene.writer.ingest_frames(
        [f0],
        config=IngestConfig(
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            enable_clearance_field=True,
            stride=1,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=masks0["bar"], entity_id_hint="bar")],
    )

    # Case A: Stale entity OBB is ~26 cm away from effector TCP -> offset MUST be clamped (no phantom 26 cm lever arm)
    T_stale = np.eye(4, dtype=np.float64)
    T_stale[:3, 3] = [0.26, 0.0, 0.15]
    rec_stale = scene.writer.update_entity("bar", HoldEntity(effector_pose_se3=T_stale))
    lc_stale = rec_stale.data["lifecycle"]
    local_stale = lc_stale["metrics"]["held_obb_tool_local"]
    assert float(np.linalg.norm(local_stale["center_xyz_m"])) <= 1e-6
    assert lc_stale["metrics"].get("held_obb_offset_clamped") is True

    # Release and re-grasp bar accurately with a 90-deg Z-rotated effector pose R_eff!
    scene.writer.update_entity("bar", ReleaseEntity(release_xyz_m=(0.0, 0.0, 0.03), settling=False))
    # In world frame, bar extends along X ([-0.09, +0.09]) and is narrow along Y ([-0.02, +0.02]).
    # Effector at (0.0, 0.0, 0.03) rotated +90 deg around Z: in tool frame, bar extends along tool -Y.
    # If check_swept_clearance ignores R_eff on 3D position-only waypoints (uses R_wp = I), it falsely
    # rotates the bar 90 deg in world so its 18 cm long axis sticks out along world Y (+0.09 m) -> FALSE COLLISION
    # with the pillar at y in [0.06, 0.12] when sweeping along x=[0.0 -> 0.25], y=0.0, z=0.14!
    T_rot90 = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.03],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scene.writer.update_entity("bar", HoldEntity(effector_pose_se3=T_rot90))
    tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.05), radius_m=0.015)

    from tests._scene_helpers import publish_verified_payload
    publish_verified_payload(svc, scene, "bar")
    # Sweep with 3D position-only waypoints keeping y=0.0 (bar stays along X, y half-extent = 0.02 m,
    # pillar starts at y=0.06 m -> 4 cm real gap -> MUST BE CLEAR!).
    v_clear = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=[[0.0, 0.0, 0.14], [0.25, 0.0, 0.14]],
            tool_capsule=tool_cap,
            held_obb="auto",
            held_entity_ids=("bar",),
            exclude_support_plane_m=0.02,
            safety_margin_m=0.005,
        )
    )
    assert v_clear.status == "clear", v_clear

    # Now sweep at y=0.045 (only 1.5 cm from pillar, bar y half-extent 0.02 m -> MUST BE BLOCKED!).
    v_blk = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=[[0.0, 0.045, 0.14], [0.25, 0.045, 0.14]],
            tool_capsule=tool_cap,
            held_obb="auto",
            held_entity_ids=("bar",),
            exclude_support_plane_m=0.02,
            safety_margin_m=0.005,
        )
    )
    assert v_blk.status == "blocked", v_blk


def test_self_robot_capsules_never_false_block_approach_clearance_or_entity_affordances():
    """Stored robot_link_capsules_world must never false-block approach_clearance or entity_affordances."""
    target_box = {"id": "target_item", "bounds": (0.27, 0.33, 0.03, 0.07, 0.0, 0.04), "rgb": (220, 120, 40)}
    # Robot finger sitting along the oblique camera ray from (0.0, -0.35, 0.35) toward corridor (0.30, 0.05, 0.11):
    # t=0.86 along ray => (0.258, -0.006, 0.144), XY dist 0.070 m <= vertical corridor hit tol 0.085 m.
    finger_box = {"id": "robot_finger", "bounds": (0.248, 0.268, -0.016, 0.004, 0.125, 0.175), "rgb": (90, 90, 95)}
    finger_cap = Capsule3D(p0_local_m=(0.258, -0.006, 0.125), p1_local_m=(0.258, -0.006, 0.175), radius_m=0.018)

    f_oblique, masks_obl = render_box_scene_rgbd(
        camera_id="cam_oblique",
        cam_pos=(0.0, -0.35, 0.35),
        target=(0.30, 0.05, 0.06),
        boxes=[target_box, finger_box],
        observation_ns=1_000_000_000,
    )
    f_side, _ = render_box_scene_rgbd(
        camera_id="cam_side",
        cam_pos=(0.30, 0.45, 0.48),
        target=(0.30, 0.05, 0.04),
        boxes=[target_box, finger_box],
        observation_ns=1_000_000_000,
    )

    # A) Without robot_link_capsules_world, the finger along the oblique ray genuinely blocks the approach corridor.
    svc_a, _, scene_a = open_in_process_scene("self_cap_no_caps")
    try:
        scene_a.writer.ingest_frames(
            [f_oblique],
            config=IngestConfig(
                enable_entity_graph=True,
                enable_clearance_field=True,
                stride=1,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="cam_oblique", mask_bool_hw=masks_obl["target_item"], entity_id_hint="target_item")],
        )
        v_no_cap = scene_a.queries.check_clearance(CorridorQuery((0.30, 0.05, 0.14), (0.30, 0.05, 0.055)))
        assert v_no_cap.status == "blocked", v_no_cap
    finally:
        svc_a.shutdown()

    # B) Single oblique camera + robot_state capsules supplied ONLY at ingest_frames:
    #    MUST NOT return false "blocked" -> returns honest "unknown" (self-occluded) with reobservation hint!
    svc_b, _, scene_b = open_in_process_scene("self_cap_single_cam")
    try:
        scene_b.writer.ingest_frames(
            [f_oblique],
            config=IngestConfig(
                enable_entity_graph=True,
                enable_clearance_field=True,
                stride=1,
            ),
            robot_state=RobotState(link_capsules_world=(finger_cap,)),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="cam_oblique", mask_bool_hw=masks_obl["target_item"], entity_id_hint="target_item")],
        )
        v_self_occ = scene_b.queries.check_clearance(CorridorQuery((0.30, 0.05, 0.14), (0.30, 0.05, 0.055)))
        assert v_self_occ.status == "unknown", v_self_occ
        assert v_self_occ.metrics["excluded_robot_capsule_hit_count"] >= 1, v_self_occ.metrics
        assert v_self_occ.metrics["self_robot_occluded_sample_count"] >= 1, v_self_occ.metrics

        aff_self_occ = scene_b.queries.propose_contacts("target_item", ContactProposalParams(seed_world_xyz_m=(0.30, 0.05, 0.02), entity_mask_by_camera={"cam_oblique": masks_obl["target_item"]}))
        assert aff_self_occ.status == "unknown", aff_self_occ
        assert aff_self_occ.reobservation_hint is not None
        assert aff_self_occ.metrics["excluded_robot_capsule_hit_count"] >= 1, aff_self_occ.metrics

        # Explicit empty-capsules RobotState update must restore unexcluded behavior ("blocked").
        scene_b.writer.update_robot(RobotState(link_capsules_world=()))
        v_opt_out = scene_b.queries.check_clearance(CorridorQuery((0.30, 0.05, 0.14), (0.30, 0.05, 0.055)))
        assert v_opt_out.status == "blocked", v_opt_out
    finally:
        svc_b.shutdown()

    # C) Two cameras (self-occluded oblique + unoccluded side) + stored capsules from ingest_frames:
    #    cam_oblique self-robot pixels do NOT poison cam_side -> approach "clear" & affordances "ready"!
    svc_c, _, scene_c = open_in_process_scene("self_cap_two_cam")
    try:
        scene_c.writer.ingest_frames(
            [f_oblique, f_side],
            config=IngestConfig(
                enable_entity_graph=True,
                enable_clearance_field=True,
                stride=1,
            ),
            robot_state=RobotState(link_capsules_world=(finger_cap,)),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="cam_oblique", mask_bool_hw=masks_obl["target_item"], entity_id_hint="target_item")],
        )
        v_two_cam = scene_c.queries.check_clearance(CorridorQuery((0.30, 0.05, 0.14), (0.30, 0.05, 0.055)))
        assert v_two_cam.status == "clear", v_two_cam
        assert v_two_cam.metrics["excluded_robot_capsule_hit_count"] >= 1, v_two_cam.metrics

        aff_two_cam = scene_c.queries.propose_contacts("target_item", ContactProposalParams(seed_world_xyz_m=(0.30, 0.05, 0.02)))
        assert_unverified_contact(aff_two_cam, "tool_geometry_unavailable")
        assert len(aff_two_cam.candidates) >= 1
    finally:
        svc_c.shutdown()

    # D) Real external overhanging obstacle outside robot_link_capsules_world MUST still return "blocked"!
    shelf_bar = {"id": "shelf_bar", "bounds": (0.285, 0.315, 0.035, 0.065, 0.095, 0.125), "rgb": (50, 160, 80)}
    f_obl_blk, _ = render_box_scene_rgbd(
        camera_id="cam_oblique",
        cam_pos=(0.0, -0.35, 0.35),
        target=(0.30, 0.05, 0.06),
        boxes=[target_box, finger_box, shelf_bar],
        observation_ns=2_000_000_000,
    )
    f_side_blk, _ = render_box_scene_rgbd(
        camera_id="cam_side",
        cam_pos=(0.30, 0.45, 0.48),
        target=(0.30, 0.05, 0.04),
        boxes=[target_box, finger_box, shelf_bar],
        observation_ns=2_000_000_000,
    )
    svc_d, _, scene_d = open_in_process_scene("self_cap_real_obstacle")
    try:
        scene_d.writer.ingest_frames(
            [f_obl_blk, f_side_blk],
            config=IngestConfig(
                enable_entity_graph=True,
                enable_clearance_field=True,
                stride=1,
            ),
            robot_state=RobotState(link_capsules_world=(finger_cap,)),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        v_real_blk = scene_d.queries.check_clearance(CorridorQuery((0.30, 0.05, 0.14), (0.30, 0.05, 0.055)))
        assert v_real_blk.status == "blocked", v_real_blk
    finally:
        svc_d.shutdown()


def test_swept_clearance_honors_stored_robot_capsules_without_resending():
    """check_swept_clearance must pass stored eff_robot_capsules on both head and historical paths."""
    arm_box = {"id": "arm_link", "bounds": (0.10, 0.14, -0.02, 0.02, 0.06, 0.18), "rgb": (100, 105, 115)}
    arm_cap = Capsule3D(p0_local_m=(0.12, 0.0, 0.06), p1_local_m=(0.12, 0.0, 0.18), radius_m=0.025)
    f0, _ = render_box_scene_rgbd(
        camera_id="cam_a",
        cam_pos=(0.0, -0.50, 0.55),
        target=(0.12, 0.0, 0.08),
        boxes=[arm_box],
        observation_ns=1_000_000_000,
    )
    f0_side, _ = render_box_scene_rgbd(
        camera_id="cam_b",
        cam_pos=(0.12, 0.50, 0.55),
        target=(0.12, 0.0, 0.08),
        boxes=[arm_box],
        observation_ns=1_000_000_000,
    )
    f1, _ = render_box_scene_rgbd(
        camera_id="cam_a",
        cam_pos=(0.0, -0.50, 0.55),
        target=(0.12, 0.0, 0.08),
        boxes=[arm_box],
        observation_ns=2_000_000_000,
    )
    f1_side, _ = render_box_scene_rgbd(
        camera_id="cam_b",
        cam_pos=(0.12, 0.50, 0.55),
        target=(0.12, 0.0, 0.08),
        boxes=[arm_box],
        observation_ns=2_000_000_000,
    )
    svc, _, scene = open_in_process_scene("stored_rcaps_swept")
    try:
        # Ingest frame 0 WITHOUT capsules so the clearance snapshot retains arm_box voxels;
        # then ingest frame 1 WITH capsules so MVCC RobotState stores arm_cap at rev 2.
        r0 = scene.writer.ingest_frames(
            [f0, f0_side],
            config=IngestConfig(enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        c_hist = r0.cursor
        tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.04), radius_m=0.015)

        # Before capsules are registered, sweeping past arm_box is blocked.
        v_pre = scene.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[0.02, 0.0, 0.12], [0.22, 0.0, 0.12]],
                tool_capsule=tool_cap,
                held_obb=None,
                exclude_support_plane_m=0.02,
                safety_margin_m=0.005,
            )
        )
        assert v_pre.status == "blocked", v_pre

        # Register robot_state capsules on ingest_frames with enable_clearance_field=False so
        # the retained clearance snapshot still has snap.robot_link_capsules_world == () while
        # rev 2 MVCC RobotState stores [arm_cap]: exercises volumetric_queries passing
        # cursor-pinned eff_robot_capsules to check_swept_clearance!
        r1 = scene.writer.ingest_frames(
            [f1, f1_side],
            config=IngestConfig(enable_clearance_field=False, stride=1),
            robot_state=RobotState(link_capsules_world=(arm_cap,)),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        c_with_caps = r1.cursor
        # Head cursor path (volumetric_queries.py)
        v_head = scene.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[0.02, 0.0, 0.12], [0.22, 0.0, 0.12]],
                tool_capsule=tool_cap,
                held_obb=None,
                exclude_support_plane_m=0.02,
                safety_margin_m=0.005,
            )
        )
        assert v_head.status != "blocked", v_head
        assert v_head.metrics["excluded_robot_capsule_voxel_count"] >= 1, v_head.metrics

        # MVCC time-travel accuracy: historical c_hist (rev 1, before arm_cap existed) must NOT
        # retroactively leak future rev-2 robot capsules!
        v_pre_hist = scene.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[0.02, 0.0, 0.12], [0.22, 0.0, 0.12]],
                tool_capsule=tool_cap,
                held_obb=None,
                exclude_support_plane_m=0.02,
                safety_margin_m=0.005,
            ),
            at_cursor=c_hist,
        )
        assert v_pre_hist.status == "blocked", v_pre_hist

        # Advance head past c_with_caps and verify historical cursor c_with_caps STILL honors
        # its cursor-pinned MVCC robot capsules without resending!
        scene.writer.update_robot(RobotState(link_capsules_world=()))
        v_hist = scene.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[0.02, 0.0, 0.12], [0.22, 0.0, 0.12]],
                tool_capsule=tool_cap,
                held_obb=None,
                exclude_support_plane_m=0.02,
                safety_margin_m=0.005,
            ),
            at_cursor=c_with_caps,
        )
        assert v_hist.status != "blocked", v_hist
        assert v_hist.metrics["excluded_robot_capsule_voxel_count"] >= 1, v_hist.metrics
    finally:
        svc.shutdown()


def test_swept_clearance_self_robot_capsule_lift_clears_without_hiding_occluders_or_blind_pockets() -> None:
    """Probes inside active_robot_caps with camera ray confirmation clear vertical lifts/transits without clearing blind pockets or occluded links."""
    from evidencescene.volumetric import OrientedBox3D

    # Geometry modeled after vertical lift + held transit above a grasped bowl:
    # - held bowl at [0.20, -0.06, 0.04..0.072]
    # - robot wrist + forearm column directly above the gripper at [0.20, -0.06, 0.065..0.24]
    bowl_box = ((0.165, 0.235, -0.095, -0.025, 0.038, 0.072), (55, 115, 210))
    arm_box = ((0.165, 0.235, -0.095, -0.025, 0.065, 0.240), (95, 100, 110))
    arm_caps = [
        Capsule3D(p0_local_m=(0.20, -0.06, 0.065), p1_local_m=(0.20, -0.06, 0.145), radius_m=0.050),
        Capsule3D(p0_local_m=(0.20, -0.06, 0.145), p1_local_m=(0.20, -0.06, 0.245), radius_m=0.050),
    ]
    bowl_obb = OrientedBox3D(
        center_xyz_m=(0.20, -0.06, 0.055),
        extents_xyz_m=(0.070, 0.070, 0.034),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(1.0, 0.0, 0.0),
        up_alignment_cos=1.0,
    )
    tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.04), radius_m=0.020)
    lift_transit_wps = [
        [0.20, -0.06, 0.058],
        [0.20, -0.06, 0.145],
        [0.28, 0.10, 0.145],
    ]

    # Case 1: Open-backdrop vertical lift + held transit through robot wrist/forearm -> CLEAR!
    f_lift = _render_open_backdrop_scene(
        "cam_open",
        cam_pos=(0.58, -0.28, 0.52),
        target=(0.22, 0.00, 0.10),
        table_xy=None,
        boxes=[bowl_box, arm_box],
        far_plane_is_free_space=True,
        observation_ns=1_000_000,
    )
    svc1, _, sc1 = open_in_process_scene("self_rcap_lift_clear")
    try:
        sc1.writer.ingest_frames(
            [f_lift],
            config=IngestConfig(
                enable_entity_graph=False,
                enable_clearance_field=True,
                stride=1,
            ),
            robot_state=RobotState(link_capsules_world=tuple(arm_caps)),
        )
        v_clear = sc1.queries.check_clearance(
            SweptPathQuery(
                waypoints=lift_transit_wps,
                tool_capsule=tool_cap,
                held_obb=bowl_obb,
                held_obb_frame="world",
                unknown_policy="conservative",
                safety_margin_m=0.005,
            )
        )
        assert v_clear.status == "clear", v_clear
        assert v_clear.safe_travel_fraction is not None and float(v_clear.safe_travel_fraction) >= 0.999, v_clear
        assert int(v_clear.metrics["self_robot_capsule_cleared_probe_count"]) > 0, v_clear.metrics
    finally:
        svc1.shutdown()

    # Case 2: Opaque external wall BETWEEN camera (y=-0.52) and upper robot forearm (y=-0.06, z=0.09..0.24)
    # -> ray hits external screen, NOT robot capsule -> MUST stay `unknown` (NEVER `clear`)!
    front_screen = ((0.10, 0.30, -0.32, -0.28, 0.09, 0.32), (190, 80, 60))
    f_occ = _render_open_backdrop_scene(
        "cam_open",
        cam_pos=(0.20, -0.52, 0.42),
        target=(0.22, 0.00, 0.10),
        table_xy=None,
        boxes=[bowl_box, arm_box, front_screen],
        far_plane_is_free_space=True,
        observation_ns=2_000_000,
    )
    svc2, _, sc2 = open_in_process_scene("self_rcap_occluded_by_wall")
    try:
        sc2.writer.ingest_frames(
            [f_occ],
            config=IngestConfig(
                enable_entity_graph=False,
                enable_clearance_field=True,
                stride=1,
            ),
            robot_state=RobotState(link_capsules_world=tuple(arm_caps)),
        )
        v_occ = sc2.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[0.20, -0.06, 0.058], [0.20, -0.06, 0.145]],
                tool_capsule=tool_cap,
                held_obb=bowl_obb,
                held_obb_frame="world",
                unknown_policy="conservative",
                safety_margin_m=0.005,
            )
        )
        assert v_occ.status == "unknown", v_occ
        assert v_occ.safe_travel_fraction is not None and float(v_occ.safe_travel_fraction) < 0.85, v_occ
    finally:
        svc2.shutdown()

    # Case 3: Blind depth shadow BEHIND the robot arm (outside arm_caps!) MUST stay `unknown`!
    wide_arm = ((0.10, 0.30, -0.10, -0.04, 0.06, 0.24), (95, 100, 110))
    wide_arm_caps = [
        Capsule3D(p0_local_m=(0.12, -0.07, 0.15), p1_local_m=(0.28, -0.07, 0.15), radius_m=0.09),
    ]
    f_shadow = _render_open_backdrop_scene(
        "cam_full",
        cam_pos=(0.20, -0.52, 0.22),
        target=(0.20, 0.05, 0.12),
        table_xy=(-0.20, 0.60, -0.30, 0.40),
        boxes=[wide_arm],
        far_plane_is_free_space=False,
        observation_ns=3_000_000,
    )
    svc3, _, sc3 = open_in_process_scene("self_rcap_blind_shadow_behind")
    try:
        sc3.writer.ingest_frames(
            [f_shadow],
            config=IngestConfig(
                enable_entity_graph=False,
                enable_clearance_field=True,
                stride=1,
            ),
            robot_state=RobotState(link_capsules_world=tuple(wide_arm_caps)),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        # Path runs at y=+0.12 (19 cm behind the arm, strictly inside its depth shadow, outside wide_arm_caps!)
        v_shadow = sc3.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[0.14, 0.12, 0.10], [0.26, 0.12, 0.10]],
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="conservative",
                safety_margin_m=0.005,
            )
        )
        assert v_shadow.status == "unknown", v_shadow
    finally:
        svc3.shutdown()

    # Case 4: Fake/bogus robot capsule in unobserved 0.0-depth blind space (far_plane_is_free_space=False) -> `unknown`!
    f_blind = _render_open_backdrop_scene(
        "cam_blind",
        cam_pos=(0.20, -0.52, 0.42),
        target=(0.22, 0.00, 0.10),
        table_xy=None,
        boxes=[],
        backdrop_value=0.0,
        far_plane_is_free_space=False,
        observation_ns=4_000_000,
    )
    svc4, _, sc4 = open_in_process_scene("self_rcap_fake_in_blind")
    try:
        sc4.writer.ingest_frames(
            [f_blind],
            config=IngestConfig(
                enable_entity_graph=False,
                enable_clearance_field=True,
                stride=1,
            ),
            robot_state=RobotState(link_capsules_world=tuple(arm_caps)),
        )
        v_blind = sc4.queries.check_clearance(
            SweptPathQuery(
                waypoints=[[0.20, -0.06, 0.058], [0.20, -0.06, 0.145]],
                tool_capsule=tool_cap,
                held_obb=None,
                unknown_policy="conservative",
            )
        )
        assert v_blind.status == "unknown", v_blind
        assert int(v_blind.metrics["self_robot_capsule_cleared_probe_count"]) == 0, v_blind.metrics
    finally:
        svc4.shutdown()

    # Case 5: Real external obstacle along transit segment after lift -> lift seg 0 `clear`, overall `blocked`!
    transit_pillar = ((0.22, 0.27, 0.01, 0.06, 0.00, 0.22), (210, 50, 45))
    f_blk = _render_open_backdrop_scene(
        "cam_open",
        cam_pos=(0.58, -0.28, 0.52),
        target=(0.22, 0.00, 0.10),
        table_xy=None,
        boxes=[bowl_box, arm_box, transit_pillar],
        far_plane_is_free_space=True,
        observation_ns=5_000_000,
    )
    svc5, _, sc5 = open_in_process_scene("self_rcap_transit_blocked")
    try:
        sc5.writer.ingest_frames(
            [f_blk],
            config=IngestConfig(
                enable_entity_graph=False,
                enable_clearance_field=True,
                stride=1,
            ),
            robot_state=RobotState(link_capsules_world=tuple(arm_caps)),
        )
        v_blk = sc5.queries.check_clearance(
            SweptPathQuery(
                waypoints=lift_transit_wps,
                tool_capsule=tool_cap,
                held_obb=bowl_obb,
                held_obb_frame="world",
                unknown_policy="conservative",
                safety_margin_m=0.005,
            )
        )
        assert v_blk.status == "blocked", v_blk
        assert v_blk.segments[0]["status"] == "clear", v_blk.segments
    finally:
        svc5.shutdown()





def test_capture_registered_robot_depth_excludes_only_matching_returns():
    from dataclasses import replace

    raw_depth = np.array([[.50, .499, .45, .53], [.50, .50, .50, np.nan]], dtype=np.float32)
    reference_depth = np.array([[.50, .50, .5, .50], [np.nan, .50, .50, np.nan]], dtype=np.float32)
    excluded = np.zeros_like(raw_depth, dtype=bool)
    excluded[1, 1] = True
    frame = CalibratedRGBDFrame(
        "cam", depth_m=raw_depth, intrinsics_3x3=np.eye(3), world_from_camera_4x4=np.eye(4),
        observation_id="exposure", observation_ns=100, sensor_clock_id="camera-clock", exclude_mask=excluded,
    )
    reference = replace(frame, depth_m=reference_depth, exclude_mask=None)
    result = frame.with_robot_depth_reference(reference, robot_id="R", effector_id="A")
    # Closer foregrounds (even 1 mm), deeper environment and rays without CAD
    # retain their measured occupancy. Previously masked rays stay masked.
    assert np.array_equal(result.exclude_mask, frame.exclude_mask)
    assert result.robot_surface_masks[("R", "A")].tolist() == [[True, False, False, False], [False, False, True, False]]
    assert np.array_equal(frame.depth_m, result.depth_m, equal_nan=True)
    for wrong in [
        replace(reference, observation_ns=101), replace(reference, sensor_clock_id="other"),
        replace(reference, observation_id="later"), replace(reference, camera_id="other"),
        replace(reference, pose_source="unknown"), replace(reference, already_rectified=True),
        replace(reference, intrinsics_3x3=np.diag([2., 1., 1.])),
    ]:
        assert frame.with_robot_depth_reference(wrong, robot_id="R", effector_id="A") is frame


def test_robot_surface_scope_preserves_raw_sibling_foreground_and_pinned_occupancy():
    from evidencescene.volumetric.clearance_field import VolumetricClearanceField

    field = VolumetricClearanceField(min_voxel_neighbors=0)
    depth = np.full((24, 24), .503, dtype=np.float32)
    owner = ("default", "left")
    view = CalibratedViewAdapter(
        "cam", np.zeros((24, 24, 3), np.uint8), depth,
        np.array([[300., 0, 12], [0, 300., 12], [0, 0, 1]]), np.eye(4),
        robot_surface_masks={owner: np.ones_like(depth, dtype=bool)},
    )
    original = field.integrate_views([view], stride=2)
    def query(version, scope):
        return field.check_swept_clearance(
            [[0, 0, .503], [.006, 0, .503]], Capsule3D((0, 0, 0), (0, 0, .001), .004),
            field_version=version, surface_owner=scope,
        )
    at_start = query(original, None)
    assert at_start.decision == "blocked"
    assert at_start.first_collision_path_distance_m == 0.0
    capsule = Capsule3D((0, 0, 0), (0, 0, .001), .004)
    blocked = field.check_swept_clearance([[-.10, 0, .503], [0, 0, .503]], capsule)
    assert blocked.decision == "blocked"
    assert blocked.safe_travel_distance_m == blocked.first_unobserved_path_distance_m == 0.0
    assert .05 < blocked.first_collision_path_distance_m <= .10
    clear = field.check_swept_clearance([[0, 0, .45], [0, 0, .46]], capsule)
    assert clear.decision == "clear"
    assert clear.first_collision_path_distance_m is clear.first_unobserved_path_distance_m is None
    assert query(original, ("default", "right")).decision == "blocked"
    result = query(original, owner)
    assert result.decision == "unknown"
    assert result.metrics["excluded_observed_robot_surface_voxel_count"] > 0
    # An unsampled contact pixel falls inside the same voxel as the arm.
    mixed = np.ones_like(depth, dtype=bool)
    mixed[13, 13] = False
    new = field.integrate_views([replace(view, robot_surface_masks={owner: mixed})], stride=2)
    assert query(new, owner).decision == "blocked"
    assert query(original, owner).decision == "unknown"
