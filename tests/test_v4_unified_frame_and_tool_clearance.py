"""Regression tests for es-12o: unified CalibratedRGBDFrame contract, cached Brown-Conrady
lens undistortion, and task-neutral tool-tip clearance & post-lift evacuation operators.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from evidencescene import CalibratedRGBDFrame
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
