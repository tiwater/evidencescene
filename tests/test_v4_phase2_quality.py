"""Phase 2 Quality & Geometry Robustness regression suite (Waves 1 & 2).

Covers all field-feedback quality upgrades under the frozen Phase 1 Stateful Service contract:
- Wave 1A: oblique 240x180 scanline clustering, hybrid unmasked residual recovery, roi_bounds_m clipping.
- Wave 1B: start-pose robot exclude_mask clearance handling + isolated-voxel stereo denoising.
- Wave 1C: BimodalForegroundProfile centroid/top_z, dict-ROI mating_alignment, signed local_roi_change,
  and side-grasp / elevated-shelf grasp_retention under robot exclude_mask.
- Wave 2: revolute 3D plane-normal fit (front/back cross-view invariance), flat-top cube vs thin_wall,
  dark-tray shadow & hollow-rim relocation verification + cross-ID matching, and honest
  monocular_2d_table_contact fallback on sparse stereo dropouts.
"""

from __future__ import annotations

import math
import os
import time

import numpy as np


def _latency_budget_scale() -> float:
    raw = os.environ.get("EVIDENCESCENE_BUDGET_SCALE")
    if raw:
        return max(1.0, float(raw))
    in_ci = os.environ.get("CI", "").lower() in ("1", "true", "yes") or os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if not in_ci:
        return 1.0
    return 4.5 if os.environ.get("EVIDENCESCENE_DISABLE_NATIVE") == "1" else 3.5
import pytest

from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.client import SceneClient
from evidencescene.service import SceneService
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    SupportingObservation,
    quat_wxyz_to_rotation_matrix,
    reconstruct_region_from_rgbd,
)
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D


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


# ---------------------------------------------------------------------------
# Wave 1A: Oblique 240x180 scanline clustering, hybrid mode, roi_bounds_m
# ---------------------------------------------------------------------------


def test_wave1a_oblique_240x180_clustering_hybrid_residual_and_roi_clipping() -> None:
    """Wave 1A: oblique 12 cm cube stays 1 entity, hybrid recovers unmasked objects, roi_bounds_m clips far wall."""
    # Oblique camera at low elevation where vertical scanline spacing on flat cube top > 14 mm at stride=2!
    cube_a = ((-0.06, 0.06, -0.06, 0.06, 0.0, 0.12), (210, 60, 50))
    cube_b = ((0.11, 0.19, -0.04, 0.04, 0.0, 0.08), (45, 165, 90))
    far_wall = ((-0.60, 0.60, 0.85, 0.95, 0.0, 0.50), (140, 140, 150))

    # 1. Single 12x12x12 cm cube at oblique 240x180 -> MUST remain 1 single cluster (no scanline slicing!)
    f_one, _ = _render_opencv(
        "oblique",
        cam_pos=(0.0, -0.78, 0.34),
        target=(0.0, 0.0, 0.06),
        boxes=[cube_a],
        width=240,
        height=180,
        fx=185.0,
        fy=185.0,
    )
    rt1 = EvidenceSceneRuntime(frame_id="world")
    rt1.ingest_frames(
        [f_one],
        clock_id="clk",
        observation_ns=10_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        stride=2,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    st1 = rt1.get_entity_states()["entity_states_3d"]
    assert len(st1) == 1, f"Oblique 12 cm cube over-segmented into {len(st1)} entities: {st1}"
    ext = sorted(next(iter(st1.values()))["obb"]["extents_xyz_m"])
    assert ext[-1] >= 0.095, f"Expected full cube span >= 9.5 cm, got {ext}"

    # 2. Two cubes + far wall: roi_bounds_m clips far wall AND keeps both cubes cleanly separated!
    f_two, masks_two = _render_opencv(
        "oblique",
        cam_pos=(0.02, -0.78, 0.42),
        target=(0.04, 0.05, 0.06),
        boxes=[cube_a, cube_b, far_wall],
        width=240,
        height=180,
        fx=185.0,
        fy=185.0,
    )
    roi = ((-0.35, 0.35), (-0.35, 0.35), (-0.02, 0.35))
    rt2 = EvidenceSceneRuntime(frame_id="world")
    rt2.ingest_frames(
        [f_two],
        clock_id="clk",
        observation_ns=20_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        roi_bounds_m=roi,
        stride=2,
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    st2 = rt2.get_entity_states()["entity_states_3d"]
    assert len(st2) == 2, f"Expected exactly 2 cubes (far wall clipped), got {len(st2)}: {st2}"
    for s in st2.values():
        assert s["obb"]["center_xyz_m"][1] <= 0.35

    # 3. Hybrid mode via SceneClient: mask hint covers ONLY cube_a, cube_b recovered as unmasked residual!
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("hybrid_test")
    mask_a = EntityMaskHint2D(camera_id="oblique", mask_bool_hw=masks_two[0], entity_id_hint="cube_a")
    snap_h = scene.writer.ingest_frames(
        [f_two],
        clock_id="clk",
        observation_ns=30_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        roi_bounds_m=roi,
        mask_hints=[mask_a],
        entity_graph_mode="hybrid",
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    assert snap_h["volumetric_graph"]["residual_unmasked_entity_count"] >= 1
    assert snap_h["volumetric_graph"]["roi_clipped"] is True
    ents = scene.queries.entity_states()["entity_states_3d"]
    assert "cube_a" in ents
    assert len(ents) == 2, ents
    residuals = [v for k, v in ents.items() if k != "cube_a"]
    assert len(residuals) == 1 and "rgbd_residual_unmasked" in residuals[0]["provenance_sources"]


# ---------------------------------------------------------------------------
# Wave 1B: Start-pose robot exclude_mask & SOR single-voxel stereo denoising
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Wave 1C: Bimodal profile centroid/top_z, dict ROI mating, signed ROI change,
#          and side-grasp / elevated-shelf grasp_retention
# ---------------------------------------------------------------------------


def test_wave1c_bimodal_centroid_dict_mating_signed_roi_and_side_grasp_retention() -> None:
    """Wave 1C: Bimodal to_dict fields, dict-ROI mating_alignment, signed local_roi_change, side-grasp retention."""
    # 1. BimodalForegroundProfile.to_dict() + SceneClient dict ROI mating_alignment
    rod_box = ((-0.03, 0.03, -0.004, 0.004, 0.116, 0.124), (200, 200, 205))
    f_p, _ = _render_opencv(
        "wrist",
        cam_pos=(0.0, -0.05, 0.45),
        target=(0.0, 0.0, 0.12),
        boxes=[rod_box],
        width=200,
        height=200,
        fx=320.0,
        fy=320.0,
        plane_z=0.04,
    )
    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("wave1c_prec")
    sc.writer.ingest_frames(
        [f_p],
        clock_id="clk",
        observation_ns=10_000_000,
        plane_hint=PlaneHint.horizontal(0.04),
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    prof = sc.queries.bimodal_foreground((0.0, 0.0, 0.12), 0.035)
    assert prof["foreground_centroid_xyz_m"] is not None
    assert prof["foreground_top_z_m"] is not None
    assert abs(prof["foreground_top_z_m"] - 0.124) <= 0.004
    # Dict ROI mating_alignment acceptance (no TypeError / ValueError)
    male_feat = sc.queries.precision_feature((0.0, 0.0, 0.12), 0.035, expected_kind="thin_rod")
    assert male_feat is not None
    mat = sc.queries.mating_alignment(
        male_feat,
        {"roi_center_xyz_m": [0.0, 0.0, 0.12], "radius_m": 0.035},
    )
    assert mat["decision"] in ("aligned", "misaligned", "seated", "blocked", "unknown")

    # 2. Signed local_roi_change: added object vs shadow jitter vs removed object
    f_empty, _ = _render_opencv(
        "top",
        cam_pos=(0.0, -0.10, 0.55),
        target=(0.0, 0.0, 0.02),
        boxes=[],
        width=160,
        height=160,
        fx=220.0,
        fy=220.0,
        plane_z=0.0,
        plane_rgb=(180, 180, 180),
    )
    f_shadow, _ = _render_opencv(
        "top",
        cam_pos=(0.0, -0.10, 0.55),
        target=(0.0, 0.0, 0.02),
        boxes=[],
        width=160,
        height=160,
        fx=220.0,
        fy=220.0,
        plane_z=0.0,
        plane_rgb=(75, 75, 80),  # Shadow darkening ONLY, zero geometry change
    )
    f_drop, _ = _render_opencv(
        "top",
        cam_pos=(0.0, -0.10, 0.55),
        target=(0.0, 0.0, 0.02),
        boxes=[((-0.025, 0.025, -0.025, 0.025, 0.0, 0.045), (210, 60, 50))],
        width=160,
        height=160,
        fx=220.0,
        fy=220.0,
        plane_z=0.0,
        plane_rgb=(180, 180, 180),
    )
    rt_roi = EvidenceSceneRuntime(frame_id="world")
    c0 = rt_roi.ingest_frames([f_empty], clock_id="clk", observation_ns=10, enable_entity_graph=False, enable_clearance_field=False)["cursor"]
    c1 = rt_roi.ingest_frames([f_shadow], clock_id="clk", observation_ns=20, enable_entity_graph=False, enable_clearance_field=False)["cursor"]
    c2 = rt_roi.ingest_frames([f_drop], clock_id="clk", observation_ns=30, enable_entity_graph=False, enable_clearance_field=False)["cursor"]

    v_shad = rt_roi.assess_local_roi_change((0.0, 0.0, 0.015), 0.055, before_cursor=c0, after_cursor=c1)
    assert v_shad["decision"] == "changed", v_shad
    assert v_shad["metrics"]["volume_change_direction"] == "appearance_only_jitter", v_shad
    assert v_shad["metrics"]["geometric_change_confirmed"] is False

    v_add = rt_roi.assess_local_roi_change((0.0, 0.0, 0.025), 0.055, before_cursor=c0, after_cursor=c2)
    assert v_add["decision"] == "changed", v_add
    assert v_add["metrics"]["volume_change_direction"] == "added_or_raised", v_add
    assert v_add["metrics"]["signed_height_delta_m"] >= 0.030
    assert v_add["metrics"]["geometric_change_confirmed"] is True

    v_rem = rt_roi.assess_local_roi_change((0.0, 0.0, 0.025), 0.055, before_cursor=c2, after_cursor=c0)
    assert v_rem["decision"] == "changed", v_rem
    assert v_rem["metrics"]["volume_change_direction"] == "removed_or_lowered", v_rem
    assert v_rem["metrics"]["signed_height_delta_m"] <= -0.030

    # 3. Side-grasp / elevated-shelf grasp_retention with robot exclude_mask carving under TCP
    shelf = ((-0.25, 0.25, -0.15, 0.15, 0.40, 0.42), (140, 130, 120))
    bottle_init = ((-0.025, 0.025, -0.025, 0.025, 0.42, 0.50), (200, 60, 50))
    # Lifted +4 cm & side-grasped around its vertical center z = 0.50 m (object spans [0.46, 0.54]!)
    bottle_held = ((-0.025, 0.025, -0.025, 0.025, 0.46, 0.54), (200, 60, 50))
    # Robot arm masking directly BELOW TCP (0.0, 0.0, 0.50) at z in [0.43, 0.48]!
    robot_arm_below = ((-0.035, 0.035, -0.055, -0.026, 0.43, 0.485), (70, 70, 80))

    f_base, _ = _render_opencv(
        "side",
        cam_pos=(0.0, -0.65, 0.62),
        target=(0.0, 0.0, 0.48),
        boxes=[shelf, bottle_init],
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        plane_z=0.0,
    )
    f_lifted_raw, masks_l = _render_opencv(
        "side",
        cam_pos=(0.0, -0.65, 0.62),
        target=(0.0, 0.0, 0.48),
        boxes=[shelf, bottle_held, robot_arm_below],
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        plane_z=0.0,
    )
    f_lifted = RGBDFrameInput(
        camera_id="side",
        rgb_u8=f_lifted_raw.rgb_u8,
        depth_m=f_lifted_raw.depth_m,
        intrinsics_3x3=f_lifted_raw.intrinsics_3x3,
        world_from_camera_4x4=f_lifted_raw.world_from_camera_4x4,
        exclude_mask=masks_l[2],
    )
    f_empty_grasp_raw, masks_e = _render_opencv(
        "side",
        cam_pos=(0.0, -0.65, 0.62),
        target=(0.0, 0.0, 0.48),
        boxes=[shelf],  # Bottle dropped away!
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        plane_z=0.0,
    )
    f_empty_grasp = RGBDFrameInput(
        camera_id="side",
        rgb_u8=f_empty_grasp_raw.rgb_u8,
        depth_m=f_empty_grasp_raw.depth_m,
        intrinsics_3x3=f_empty_grasp_raw.intrinsics_3x3,
        world_from_camera_4x4=f_empty_grasp_raw.world_from_camera_4x4,
        exclude_mask=np.zeros((160, 200), dtype=bool),
    )

    ev = SpatialRelationEvaluator("side_grasp_ws")
    r0 = ev.register_baseline({"side": _frame_to_obs(f_base, observation_id="b0", observation_ns=100)})
    r1 = ev.ingest_observations(
        {"side": _frame_to_obs(f_lifted, observation_id="b1", observation_ns=200)},
        reference_poses_xyz_m={"ee_tcp": (0.0, 0.0, 0.50)},
    )
    ret_held = ev.assess_grasp_retention("bottle", reference_id="ee_tcp", cursor=r1)
    assert ret_held.decision == "yes", ret_held

    r2 = ev.ingest_observations(
        {"side": _frame_to_obs(f_empty_grasp, observation_id="b2", observation_ns=300)},
        reference_poses_xyz_m={"ee_tcp": (0.0, 0.0, 0.55)},
    )
    ret_empty = ev.assess_grasp_retention("bottle", reference_id="ee_tcp", cursor=r2)
    assert ret_empty.decision == "no", ret_empty


# ---------------------------------------------------------------------------
# Wave 2: Revolute 3D plane-normal fit, flat-top cube vs thin_wall,
#         dark-tray/hollow-rim/cross-ID relocation, monocular_2d_table_contact
# ---------------------------------------------------------------------------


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


def test_wave2_precision_flat_top_cube_not_thin_wall() -> None:
    """Wave 2-2: 6.8x6.8x4 cm flat-top cube classifies as `planar_ledge` (never `thin_wall` 0.001 m)."""
    cube = ((-0.034, 0.034, -0.034, 0.034, 0.0, 0.040), (190, 120, 70))
    f0, _ = _render_opencv(
        "top",
        cam_pos=(0.0, -0.04, 0.48),
        target=(0.0, 0.0, 0.04),
        boxes=[cube],
        width=240,
        height=240,
        fx=360.0,
        fy=360.0,
        plane_z=0.0,
    )
    rt = EvidenceSceneRuntime(frame_id="world")
    rt.ingest_frames(
        [f0],
        clock_id="clk",
        observation_ns=10_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    feat_auto = rt.measure_precision_feature((0.0, 0.0, 0.040), 0.045, expected_kind=None)
    assert feat_auto is not None
    assert feat_auto.kind == "planar_ledge", feat_auto
    assert feat_auto.primary_size_m >= 0.040, feat_auto

    # Explicit expected_kind="thin_wall" on single-sided horizontal cube top MUST reject honestly (None)
    feat_wall = rt.measure_precision_feature((0.0, 0.0, 0.040), 0.045, expected_kind="thin_wall")
    assert feat_wall is None, feat_wall


def test_wave2_relocation_dark_tray_hollow_rim_and_cross_id() -> None:
    """Wave 2-3: relocation verifies under dark-tray shadow & hollow rim, rejects empty/foreign, reports cross-ID."""
    # 1. Bright orange block moved onto dark shadowed tray (large Lab L drop, consistent chroma)
    blk_bright = ((-0.14, -0.08, -0.03, 0.03, 0.0, 0.06), (225, 130, 45))
    blk_shadow = ((0.09, 0.15, -0.03, 0.03, 0.0, 0.06), (120, 68, 22))
    # Hollow blue rim moved to (0.0, 0.14, 0.05) — center pixel sees empty tabletop at z=0!
    rim_init = ((0.0, -0.14, 0.0), 0.042, 0.032, 0.055, (45, 105, 210))
    rim_moved = ((0.0, 0.14, 0.0), 0.042, 0.032, 0.055, (45, 105, 210))
    rim_foreign = ((0.14, 0.14, 0.0), 0.042, 0.032, 0.055, (50, 200, 60))

    f0, m0 = _render_opencv(
        "head",
        cam_pos=(0.0, -0.45, 0.68),
        target=(0.0, 0.0, 0.04),
        boxes=[blk_bright],
        hollow_rims=[rim_init],
        width=240,
        height=200,
        fx=240.0,
        fy=240.0,
    )
    vs_b, us_b = np.nonzero(m0[0])
    vs_r, us_r = np.nonzero(m0[1])
    # Pick a solid pixel on the rim ring itself for initial binding
    uv_b = (int(np.median(us_b)), int(np.median(vs_b)))
    uv_r = (int(us_r[0]), int(vs_r[0]))

    f1, _ = _render_opencv(
        "head",
        cam_pos=(0.0, -0.45, 0.68),
        target=(0.0, 0.0, 0.04),
        boxes=[blk_shadow],
        hollow_rims=[rim_moved, rim_foreign],
        width=240,
        height=200,
        fx=240.0,
        fy=240.0,
    )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("reloc_w2")
    sc.writer.ingest_frames(
        [f0],
        clock_id="clk",
        observation_ns=10_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    sc.writer.bind_entity("orange_blk", "head", uv_b)
    sc.writer.bind_entity("blue_bowl", "head", uv_r)

    sc.writer.ingest_frames(
        [f1],
        clock_id="clk",
        observation_ns=20_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    # 1a. Dark-tray shadowed orange block -> relocated_verified + cross-ID Pillar 1 match (even at strict 0.60)!
    lc_blk = sc.writer.mark_entity_relocated(
        "orange_blk", (0.12, 0.0, 0.06), verify=True, min_appearance_similarity=0.60
    )["lifecycle"]
    assert lc_blk["state"] == "relocated_verified", lc_blk
    assert lc_blk["metrics"].get("matched_entity_id") is not None

    # 1b. Hollow blue rim (center (0.0, 0.14, 0.055) is empty air!) -> verified via hollow_rim_annulus!
    lc_rim = sc.writer.mark_entity_relocated(
        "blue_bowl", (0.0, 0.14, 0.055), verify=True, min_appearance_similarity=0.60
    )["lifecycle"]
    assert lc_rim["state"] == "relocated_verified", lc_rim
    assert lc_rim["metrics"]["verification_mode"] == "hollow_rim_annulus"

    # 1c. Anti-spoof: empty air above tabletop MUST still reject as observed_free!
    lc_air = sc.writer.mark_entity_relocated(
        "blue_bowl", (-0.12, 0.14, 0.055), verify=True, min_appearance_similarity=0.60
    )["lifecycle"]
    assert lc_air["state"] == "unknown" and lc_air["reason"] == "relocated_point_observed_free", lc_air

    # 1d. Anti-spoof: foreign green hollow rim MUST still reject as appearance mismatch!
    lc_for = sc.writer.mark_entity_relocated(
        "blue_bowl", (0.14, 0.14, 0.055), verify=True, min_appearance_similarity=0.60
    )["lifecycle"]
    assert lc_for["state"] == "unknown" and lc_for["reason"] == "relocated_surface_appearance_mismatch", lc_for


def test_wave2_sparse_stereo_honest_monocular_2d_table_contact() -> None:
    """Wave 2-4: missing stereo depth inside a 2D mask yields honest monocular_2d_table_contact without fake 3D Z."""
    obj = ((0.06, 0.14, -0.04, 0.04, 0.0, 0.08), (210, 80, 60))
    f_raw, masks = _render_opencv(
        "stereo_cam",
        cam_pos=(0.0, -0.58, 0.56),
        target=(0.0, 0.0, 0.04),
        boxes=[obj],
        width=200,
        height=160,
        fx=200.0,
        fy=200.0,
        plane_z=0.0,
    )
    # Simulate total stereo dropout inside the object's 2D mask (depth = NaN on object pixels!)
    dep_drop = f_raw.depth_m.copy()
    dep_drop[masks[0]] = np.nan
    f_drop = RGBDFrameInput(
        camera_id="stereo_cam",
        rgb_u8=f_raw.rgb_u8,
        depth_m=dep_drop,
        intrinsics_3x3=f_raw.intrinsics_3x3,
        world_from_camera_4x4=f_raw.world_from_camera_4x4,
    )
    hint = EntityMaskHint2D(camera_id="stereo_cam", mask_bool_hw=masks[0], entity_id_hint="glossy_cup")
    rt = EvidenceSceneRuntime(frame_id="world")
    snap = rt.ingest_frames(
        [f_drop],
        clock_id="clk",
        observation_ns=10_000_000,
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[hint],
        entity_graph_mode="mask_assisted",
        enable_entity_graph=True,
        enable_clearance_field=False,
    )
    # Must NOT fabricate a fake verified 3D OBB in entity_states_3d!
    assert "glossy_cup" not in rt.get_entity_states()["entity_states_3d"]
    egm = snap["volumetric_graph"]
    assert egm["monocular_2d_table_contact_count"] == 1, egm
    mc = egm["monocular_2d_table_contacts"][0]
    assert mc["entity_id_hint"] == "glossy_cup"
    assert mc["observability"] == "monocular_2d_table_contact"
    assert mc["height_z_observed"] is False
    cx, cy, cz = mc["contact_xyz_m"]
    assert abs(cz - 0.0) <= 1e-4
    # Calibrated bottom-edge ray intersection should hit the front base of the object around x~0.10, y~-0.04!
    assert 0.03 <= cx <= 0.17 and -0.10 <= cy <= 0.05, mc


def test_wave3_hot_query_latency_and_correctness_3x512() -> None:
    """Wave 3: 3x512x512 ROI-projected hot queries stay fast while preserving exact decisions."""
    w, h = 512, 512
    fx = fy = 440.0
    bin_walls = [
        ((-0.10, 0.10, 0.16, 0.18, 0.0, 0.10), (130, 120, 110)),
        ((-0.10, 0.10, 0.34, 0.36, 0.0, 0.10), (130, 120, 110)),
        ((-0.10, -0.08, 0.16, 0.36, 0.0, 0.10), (130, 120, 110)),
        ((0.08, 0.10, 0.16, 0.36, 0.0, 0.10), (130, 120, 110)),
    ]
    mug_init = ((-0.16, -0.10, -0.03, 0.03, 0.0, 0.09), (210, 60, 50))
    mug_in = ((-0.03, 0.03, 0.23, 0.29, 0.0, 0.09), (210, 60, 50))
    hinge = (0.18, -0.18, 0.14)

    def _door(delta: float):
        ang = 0.5 * math.pi + delta
        cx = hinge[0] + 0.12 * math.cos(ang)
        cy = hinge[1] + 0.12 * math.sin(ang)
        R = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
        return ((cx, cy, 0.14), (0.12, 0.012, 0.11), R, (165, 130, 95))

    cams = [
        ("cam_l", (-0.52, -0.58, 0.68), (0.0, 0.06, 0.08), "static"),
        ("cam_r", (0.52, -0.58, 0.68), (0.0, 0.06, 0.08), "static"),
        ("wrist", (0.0, 0.26, 0.42), (0.0, 0.26, 0.04), "wrist"),
    ]

    def _mk(boxes, obbs, t_ns, tag):
        out, mm = {}, {}
        for cid, cp, tgt, role in cams:
            fr, ms = _render_opencv(cid, cam_pos=cp, target=tgt, boxes=boxes, obbs=obbs, width=w, height=h, fx=fx, fy=fy)
            out[cid] = _frame_to_obs(fr, observation_id=f"{tag}_{cid}", observation_ns=t_ns, camera_role=role)
            mm[cid] = ms
        return out, mm

    obs0, m0 = _mk(bin_walls + [mug_init], [_door(0.0)], 100, "r0")
    obs1, _ = _mk(bin_walls + [mug_in], [_door(1.15)], 200, "r1")
    vs_m, us_m = np.nonzero(m0["cam_l"][4])
    vs_d, us_d = np.nonzero(m0["cam_l"][5])
    ev = SpatialRelationEvaluator("w3_512", workspace_bounds_xy_m=(-0.45, 0.45, -0.40, 0.45))
    r0 = ev.register_baseline(obs0, entity_bindings={"mug": ("cam_l", (int(np.median(us_m)), int(np.median(vs_m))))})
    sup = SupportingObservation(
        camera_id="cam_l", observation_id="r0_cam_l", sensor_clock_id="rig", observation_ns=100, publication_ns=100, revision=r0.revision, epoch=r0.epoch
    )
    reg = reconstruct_region_from_rgbd(obs0["cam_l"], sup, region_id="bin_0", mode="concave_container", seed_world_xyz=(0.0, 0.26, 0.05))
    assert reg is not None
    ev.register_region(reg, cursor=r0)
    az = AffordanceAnalyzer(ev)
    assert az.register_revolute_fixture("door", camera_id="cam_l", panel_pixel_uv=(int(np.median(us_d)), int(np.median(vs_d))), hinge_xyz_m=hinge, cursor=r0)
    r1 = ev.ingest_observations(obs1, reference_poses_xyz_m={"ee_tcp": (0.0, 0.26, 0.24)})

    checks = [
        ("region_containment", lambda: ev.assess_region_containment("mug", region_id="bin_0", cursor=r1), "yes", 60.0),
        ("revolute_articulation", lambda: az.assess_revolute_articulation("door", cursor=r1, publish_anchors=False), "open", 25.0),
        ("entity_affordances", lambda: az.query_entity_affordances("mug", cursor=r0, publish_anchors=False), "ready", 50.0),
        ("grasp_retention", lambda: ev.assess_grasp_retention("mug", reference_id="ee_tcp", region_id="bin_0", cursor=r1), "no", 35.0),
    ]
    for name, fn, expected_dec, budget_ms in checks:
        ts = []
        res = None
        for _ in range(5):
            t0 = time.perf_counter()
            res = fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        assert res is not None and res.decision == expected_dec, (name, res)
        scale = _latency_budget_scale()
        assert float(np.median(ts)) <= budget_ms * scale, f"{name} p50={np.median(ts):.2f} ms > {budget_ms * scale:.1f} ms"


def test_part2_robocoliseum_wide_room_g2_adaptive_surfel_no_crash_and_timing() -> None:
    """Part 2 P0: G2 3-camera wide-room (640x400 + 2x1280x1056) ingests without 36k voxel crash & reports timing."""
    rng = np.random.default_rng(7)

    def _wide_room_frame(cam_id: str, w: int, h: int, cam_pos: tuple[float, float, float], target: tuple[float, float, float], mount: str):
        fx = fy = float(w) * 0.72
        cx, cy = w * 0.5, h * 0.5
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = _look_at_opencv(cam_pos, target)
        # Synthesize dense metric wide-room floor + back wall + 2 cartons in vectorized NumPy
        uu = (np.arange(w, dtype=np.float64) - cx) / fx
        vv = (np.arange(h, dtype=np.float64) - cy) / fy
        ug, vg = np.meshgrid(uu, vv)
        dirs_c = np.stack([ug, vg, np.ones_like(ug)], axis=-1)
        dirs_w = dirs_c @ T[:3, :3].T
        ori = T[:3, 3]
        # Floor z = 0.0
        dz = dirs_w[..., 2]
        t_floor = np.where(dz < -1e-4, -ori[2] / np.where(dz < -1e-4, dz, -1.0), np.inf)
        # Back wall y = 1.6
        dy = dirs_w[..., 1]
        t_wall = np.where(dy > 1e-4, (1.6 - ori[1]) / np.where(dy > 1e-4, dy, 1.0), np.inf)
        t_hit = np.minimum(t_floor, t_wall)
        # Clamp valid room depth inside [0.25, 2.35] so surfels see full wide-room footprint
        depth = np.where(np.isfinite(t_hit) & (t_hit > 0.20) & (t_hit < 2.35), t_hit, np.nan).astype(np.float32)
        rgb = np.full((h, w, 3), 155, dtype=np.uint8)
        rgb[t_wall < t_floor] = (180, 175, 165)
        # Add two carton patches on floor
        rgb[h // 3 : h // 2, w // 3 : w // 2] = (195, 145, 95)
        depth[h // 3 : h // 2, w // 3 : w // 2] = np.minimum(
            np.nan_to_num(depth[h // 3 : h // 2, w // 3 : w // 2], nan=1.2), 1.05
        ).astype(np.float32)
        noise = rng.normal(0.0, 0.002, size=depth.shape).astype(np.float32)
        depth = np.where(np.isfinite(depth), depth + noise, np.nan)
        return CalibratedRGBDFrame(
            camera_id=cam_id,
            rgb_u8=rgb,
            depth_m=depth,
            intrinsics_3x3=K,
            world_from_camera_4x4=T,
            mount=mount,
            sensor_clock_id="g2_clk",
            observation_ns=10_000_000,
        )

    frames = [
        _wide_room_frame("head", 640, 400, (0.0, -0.8, 1.35), (0.0, 0.8, 0.4), "head"),
        _wide_room_frame("left_wrist", 1280, 1056, (-0.35, -0.4, 0.95), (-0.1, 0.7, 0.3), "wrist"),
        _wide_room_frame("right_wrist", 1280, 1056, (0.35, -0.4, 0.95), (0.1, 0.7, 0.3), "wrist"),
    ]
    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("g2_wide_room")
    res = sc.writer.ingest_frames(
        frames,
        stride=3,
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=True,
        enable_tracking=True,
    )
    assert res["cursor"]["revision"] == 1
    timing = res.get("ingest_timing_ms")
    assert isinstance(timing, dict), res
    for key in (
        "backproject_ms",
        "surfel_ms",
        "planar_ms",
        "volumetric_graph_ms",
        "clearance_field_ms",
        "tracking_ms",
        "hash_and_commit_ms",
        "total_ms",
        "surfel_voxel_size_m",
        "surfel_voxel_budget",
        "surfel_input_points",
    ):
        assert key in timing and timing[key] >= 0, (key, timing)
    assert timing["surfel_voxel_budget"] >= 65_536


@pytest.mark.parametrize("transport_mode", ["in_process", "http_binary"])
def test_part2_robocoliseum_robot_link_capsules_self_exclusion_and_real_obstacles(transport_mode: str) -> None:
    """Part 2 P0: robot_link_capsules_world removes unmasked robot links across Pillars 1/2/4 while keeping real obstacles/intruders."""
    from evidencescene import SceneHTTPServer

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
            stride=2,
            plane_hint=PlaneHint.horizontal(0.0),
            robot_link_capsules_world=cap_t0,
            enable_entity_graph=True,
            enable_clearance_field=True,
            enable_tracking=True,
        )
        # 1. No phantom robot-link entity near (0, 0, 0.19) in Pillar 1 entity_states_3d!
        ents = r0["entity_states_3d"]
        for eid, st in ents.items():
            c = st["obb"]["center_xyz_m"]
            assert not (abs(c[0]) < 0.05 and abs(c[1]) < 0.05 and c[2] > 0.12), f"Phantom robot entity {eid}: {c}"
        assert any(st["obb"]["center_xyz_m"][0] < -0.08 for st in ents.values()), ents
        assert r0["ingest_timing_ms"]["robot_capsule_count"] == 1

        # 2. Turn-0 swept clearance: moving from robot arm origin into free space is CLEAR (no self-block!),
        #    while moving into the real wall obstacle at x=+0.22 is STRICTLY BLOCKED!
        tool_cap = {"p0_local_m": [0.0, 0.0, -0.03], "p1_local_m": [0.0, 0.0, 0.03], "radius_m": 0.025}
        v_free = sc.queries.swept_clearance(
            [[0.0, 0.0, 0.18], [0.0, 0.12, 0.18]],
            tool_cap,
            exclude_support_plane_m=0.015,
            unknown_policy="allow_unknown_with_ratio",
            min_observed_free_ratio=0.5,
        )
        assert v_free["decision"] == "clear", v_free

        v_wall = sc.queries.swept_clearance(
            [[0.0, 0.0, 0.18], [0.22, 0.0, 0.18]],
            tool_cap,
            exclude_support_plane_m=0.015,
        )
        assert v_wall["decision"] == "blocked", v_wall

        # 3. Robot arm moves at T1 with updated robot_link_capsules_world -> ZERO false intruder or perturbation!
        tr1 = sc.writer.track_step(
            _mk_pair([carton, wall_obs, robot_arm_t1], 40_000_000),
            robot_link_capsules_world=cap_t1,
            detect_intruders=True,
        )
        ev_kinds_1 = [e["kind"] for e in tr1.get("events", [])]
        assert "intruder_interference" not in ev_kinds_1, tr1
        assert "external_perturbation" not in ev_kinds_1, tr1
        assert tr1["intruder_verdict"]["detected"] is False, tr1["intruder_verdict"]

        # 4. Real foreign intruder appears outside robot_link_capsules_world -> MUST still trigger intruder_interference!
        tr2 = sc.writer.track_step(
            _mk_pair([carton, wall_obs, robot_arm_t1, foreign_intruder], 70_000_000),
            robot_link_capsules_world=cap_t1,
            detect_intruders=True,
        )
        ev_kinds_2 = [e["kind"] for e in tr2.get("events", [])]
        assert "intruder_interference" in ev_kinds_2, tr2
        assert tr2["intruder_verdict"]["detected"] is True, tr2["intruder_verdict"]
        client.close()
    finally:
        if server is not None:
            server.stop()
        else:
            svc.shutdown()


def test_part2_robocoliseum_wide_baseline_vo_cursor_refresh_and_blank_wall_abstention() -> None:
    """Part 2 P0: VO refreshes static reference across base moves & aligns 15cm+10deg room drift, while blank wall abstains."""
    from scipy.spatial.transform import Rotation as _R

    def _render_textured_room_corner(cam_T: np.ndarray, *, blank: bool = False, obs_ns: int = 0, pose_source: str = "calibrated_known", reported_T: np.ndarray | None = None):
        w, h = 320, 240
        fx = fy = 260.0
        cx, cy = w * 0.5, h * 0.5
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        uu = (np.arange(w, dtype=np.float64) - cx) / fx
        vv = (np.arange(h, dtype=np.float64) - cy) / fy
        ug, vg = np.meshgrid(uu, vv)
        dirs_c = np.stack([ug, vg, np.ones_like(ug)], axis=-1)
        dirs_w = dirs_c @ cam_T[:3, :3].T
        ori = cam_T[:3, 3]
        if blank:
            # Pure single featureless vertical wall y = 2.2 (rank-deficient!)
            dy = dirs_w[..., 1]
            t_w = np.where(dy > 1e-4, (2.2 - ori[1]) / np.where(dy > 1e-4, dy, 1.0), np.inf)
            depth = np.where(np.isfinite(t_w) & (t_w > 0.2) & (t_w < 3.8), t_w, np.nan).astype(np.float32)
            rgb = np.full((h, w, 3), 185, dtype=np.uint8)
        else:
            # 3 orthogonal room planes (floor z=0, back wall y=2.5, side wall x=2.0) + room crate (rank-6 geometry!)
            dz = dirs_w[..., 2]
            dy = dirs_w[..., 1]
            dx = dirs_w[..., 0]
            t_z = np.where(dz < -1e-4, (0.0 - ori[2]) / np.where(dz < -1e-4, dz, -1.0), np.inf)
            t_y = np.where(dy > 1e-4, (2.5 - ori[1]) / np.where(dy > 1e-4, dy, 1.0), np.inf)
            t_x = np.where(dx > 1e-4, (2.0 - ori[0]) / np.where(dx > 1e-4, dx, 1.0), np.inf)
            t_hit = np.minimum(np.minimum(t_z, t_y), t_x)
            valid = np.isfinite(t_hit) & (t_hit > 0.2) & (t_hit < 3.8)
            depth = np.where(valid, t_hit, np.nan).astype(np.float32)
            pts_w = ori[None, None, :] + dirs_w * np.nan_to_num(t_hit, nan=0.0)[..., None]
            # Rich deterministic spatial texture anchored to world coordinates (world-consistent across viewpoints!)
            pat_a = np.sin(11.0 * pts_w[..., 0]) * np.cos(13.0 * pts_w[..., 1]) * np.sin(9.0 * pts_w[..., 2] + 0.5)
            pat_b = np.cos(23.0 * pts_w[..., 0] + 17.0 * pts_w[..., 1] - 19.0 * pts_w[..., 2])
            pat_c = ((np.floor(pts_w[..., 0] * 7.0) + np.floor(pts_w[..., 1] * 7.0) + np.floor(pts_w[..., 2] * 7.0)) % 2) * 2.0 - 1.0
            r_ch = np.clip(128.0 + 55.0 * pat_a + 35.0 * pat_b + 25.0 * pat_c, 10, 245)
            g_ch = np.clip(128.0 - 45.0 * pat_a + 50.0 * pat_b - 20.0 * pat_c, 10, 245)
            b_ch = np.clip(128.0 + 30.0 * pat_a - 40.0 * pat_b + 45.0 * pat_c, 10, 245)
            rgb = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8)
        return CalibratedRGBDFrame(
            camera_id="g2_head",
            rgb_u8=rgb,
            depth_m=depth,
            intrinsics_3x3=K,
            world_from_camera_4x4=reported_T if reported_T is not None else cam_T,
            mount="head",
            sensor_clock_id="clk",
            observation_ns=obs_ns,
            pose_source=pose_source,
        )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("vo_wbc_room")

    # Rev 1: robot starts in another zone (x=-1.5)
    T_rev1 = _look_at_opencv((-1.5, -1.2, 1.3), (-0.8, 1.2, 0.6))
    sc.writer.ingest_frames(
        [_render_textured_room_corner(T_rev1, obs_ns=10_000_000)],
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    # Trigger VO once so _vo_adapter populates with Rev 1 first!
    sc.queries.align_vo_frame(_render_textured_room_corner(T_rev1, obs_ns=15_000_000, pose_source="calibrated_known"))

    # Rev 2: robot drives 2.0 m across the room to near the textured corner (2.0-2.6 m away)
    T_rev2 = _look_at_opencv((0.4, 0.3, 1.2), (1.7, 2.2, 0.5))
    sc.writer.ingest_frames(
        [_render_textured_room_corner(T_rev2, obs_ns=30_000_000)],
        enable_entity_graph=False,
        enable_clearance_field=False,
    )

    # Rev 3 query: camera moves +12 cm, +4 deg AND odometry prior has +15 cm translation + 10 deg yaw error!
    T_true = _look_at_opencv((0.52, 0.36, 1.22), (1.72, 2.22, 0.48))
    T_noisy = T_true.copy()
    dR = _R.from_euler("xyz", [2.0, -1.5, 10.0], degrees=True).as_matrix()
    T_noisy[:3, :3] = dR @ T_true[:3, :3]
    T_noisy[:3, 3] = T_true[:3, 3] + np.array([0.11, -0.09, 0.05])
    f_q = _render_textured_room_corner(T_true, obs_ns=50_000_000, pose_source="noisy_odometry", reported_T=T_noisy)

    al = sc.queries.align_vo_frame(f_q)
    assert al["method"] == "rgbd_icp_sift", al
    assert al["observability_rank"] == 6, al
    T_est = np.asarray(al["world_from_camera_4x4"], dtype=np.float64)
    pos_err = float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3]))
    rot_err = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(T_est[:3, :3].T @ T_true[:3, :3]) - 1.0), -1.0, 1.0))))
    assert pos_err < 0.04 and rot_err < 2.5, f"VO alignment error too high: {pos_err:.4f}m, {rot_err:.2f}deg"

    # Anti-spoof: blank featureless single wall MUST STILL abstain (Schur rank < 6)!
    f_blank = _render_textured_room_corner(T_true, blank=True, obs_ns=60_000_000, pose_source="noisy_odometry", reported_T=T_noisy)
    al_blank = sc.queries.align_vo_frame(f_blank)
    assert al_blank["method"] == "abstained", al_blank
    assert int(al_blank["observability_rank"] or 0) < 6, al_blank


def test_part2_robocoliseum_precision_unknown_kind_and_high_wrist_mask_ratio() -> None:
    """Part 2 P1: unknown expected_kind auto-falls back cleanly; wrist-jaw outer masking preserves visible coin core."""
    coin = ((-0.015, 0.015, -0.015, 0.015, 0.0, 0.008), (210, 185, 70))
    f_raw, _ = _render_opencv(
        "wrist",
        cam_pos=(0.0, -0.04, 0.28),
        target=(0.0, 0.0, 0.004),
        boxes=[coin],
        width=240,
        height=240,
        fx=320.0,
        fy=320.0,
        plane_z=0.0,
    )
    h, w = f_raw.depth_m.shape
    # Outer wrist jaws mask 75% of the outer ROI disk while leaving central coin core cleanly unmasked!
    yy, xx = np.ogrid[:h, :w]
    dist_c = np.hypot(xx - 120.0, yy - 120.0)
    jaw_mask = dist_c > 24.0  # inner 24px radius clear, outer ROI masked (>70% masked for radius=0.045m!)
    f_jaw = CalibratedRGBDFrame(
        camera_id="wrist",
        rgb_u8=f_raw.rgb_u8,
        depth_m=f_raw.depth_m,
        intrinsics_3x3=f_raw.intrinsics_3x3,
        world_from_camera_4x4=f_raw.world_from_camera_4x4,
        exclude_mask=jaw_mask,
        mount="wrist",
        sensor_clock_id="clk",
        observation_ns=10_000_000,
    )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("precision_p1")
    sc.writer.ingest_frames([f_jaw], enable_entity_graph=False, enable_clearance_field=False)

    # 1. Bimodal foreground with >70% outer wrist-jaw masking + clear coin core succeeds!
    fg = sc.queries.bimodal_foreground([0.0, 0.0, 0.004], 0.045)
    assert fg["observability"] == "sufficient", fg
    assert fg["foreground_top_z_m"] is not None and abs(fg["foreground_top_z_m"] - 0.008) <= 0.004, fg

    # 2. Unknown expected_kind="coin" auto-falls back cleanly instead of raising ValueError!
    pf = sc.queries.precision_feature([0.0, 0.0, 0.004], 0.045, expected_kind="coin")
    assert pf is not None, "Expected auto-fallback precision feature instead of None/ValueError"
    assert pf["metrics"].get("expected_kind_fallback") is True, pf
    assert pf["metrics"].get("requested_expected_kind") == "coin", pf

    # 3. Anti-spoof: masking the central seam core MUST still return occluded/unknown!
    core_mask = dist_c <= 42.0
    f_masked_core = CalibratedRGBDFrame(
        camera_id="wrist",
        rgb_u8=f_raw.rgb_u8,
        depth_m=f_raw.depth_m,
        intrinsics_3x3=f_raw.intrinsics_3x3,
        world_from_camera_4x4=f_raw.world_from_camera_4x4,
        exclude_mask=core_mask,
        mount="wrist",
        sensor_clock_id="clk",
        observation_ns=20_000_000,
    )
    sc.writer.ingest_frames([f_masked_core], enable_entity_graph=False, enable_clearance_field=False)
    fg_masked = sc.queries.bimodal_foreground([0.0, 0.0, 0.004], 0.045)
    assert fg_masked["observability"] in ("occluded", "unknown"), fg_masked


