"""Regression tests for check_swept_clearance tool-self exclusion and held_obb_frame contract."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evidencescene.spatial_runtime import EvidenceSceneRuntime, RGBDFrameInput
from evidencescene.volumetric.clearance_field import Capsule3D
from evidencescene.volumetric.entity_graph import OrientedBox3D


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
