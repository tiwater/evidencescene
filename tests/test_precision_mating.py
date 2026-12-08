"""Pillar 3 bimodal 3-4 mm foreground isolation, precision primitives, and coaxial/ring-on-rod mating alignment."""

from __future__ import annotations

from dataclasses import replace
import math
import os
import time
from typing import Sequence
import numpy as np
import pytest
from evidencescene.contact_verification import ContactObservationInput
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    reconstruct_region_from_rgbd,
)
from scipy.spatial.transform import Rotation as _Rot
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.spatial_state import EntityLifecycleRecord, RevisionConflict
from evidencescene.volumetric import (
    CalibratedViewAdapter,
    Capsule3D,
    OrientedBox3D,
    PrecisionFeature3D,
    extract_bimodal_foreground,
)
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
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D


# --- Consolidated from test_v4_m3_clearance_and_precision.py ---

def _latency_budget_scale() -> float:
    raw = os.environ.get("EVIDENCESCENE_BUDGET_SCALE")
    if raw:
        return max(1.0, float(raw))
    in_ci = os.environ.get("CI", "").lower() in ("1", "true", "yes") or os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if not in_ci:
        return 1.0
    return 4.5 if os.environ.get("EVIDENCESCENE_DISABLE_NATIVE") == "1" else 3.5


def _look_at_opencv(cam_pos: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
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


@pytest.mark.parametrize("axis", [0, 1], ids=["right_edge", "bottom_edge"])
def test_foreground_contradiction_requires_a_complete_pixel_window(axis: int) -> None:
    height, width = 16, 24
    intrinsics = np.array([[100.0, 0.0, 12.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]])
    front = CalibratedViewAdapter(
        camera_id="front",
        rgb_u8=np.zeros((height, width, 3), dtype=np.uint8),
        depth_m=np.ones((height, width), dtype=np.float32),
        intrinsics_3x3=intrinsics,
        world_from_camera_4x4=np.eye(4),
    )
    edge_intrinsics = intrinsics.copy()
    edge_intrinsics[axis, 2] = (width, height)[axis] - 1.2
    edge = replace(
        front, camera_id="edge", intrinsics_3x3=edge_intrinsics,
        depth_m=np.full((height, width), 1.04, dtype=np.float32),
    )
    center = np.array([0.0, 0.0, 1.0])
    profile = extract_bimodal_foreground([front, edge], center, 0.06)
    points = profile.foreground_points_xyz_m

    # The second camera's rounded center is on its last pixel. One pixel
    # inward, the same deeper surface supplies a complete contradiction.
    interior = center.copy()
    interior[axis] -= 1.0 / intrinsics[axis, axis]
    assert np.isclose(points, center).all(axis=1).any()
    assert not np.isclose(points, interior).all(axis=1).any()


def test_bimodal_foreground_4mm_rod_and_3mm_rim_background_shift_immunity() -> None:
    """HARD RED LINE (Pillar 3): 4 mm rod & 3 mm rim under ±50 mm bg shifts + color flips -> <= 1.5 mm drift & 0% false change."""
    cam_w0 = _look_at_opencv((0.0, -0.06, 0.52), (0.0, 0.0, 0.12))
    cam_w1 = _look_at_opencv((0.07, 0.05, 0.51), (0.0, 0.0, 0.12))
    plane_hint = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    # --- (a) 4 mm diameter thin rod at z = 0.120 m, 60 mm long along X ---
    rod_center = (0.0, 0.0, 0.120)
    rod_cyl = ((-0.030, 0.0, 0.120), (0.030, 0.0, 0.120), 0.002, (205, 205, 210))
    bg_scenarios = [
        ("baseline_blue", 0.070, (20, 35, 195)),      # 50 mm behind rod
        ("shift_minus_50mm_yellow", 0.020, (245, 230, 20)),  # -50 mm shift + bright yellow flip!
        ("shift_plus_50mm_magenta", 0.095, (235, 30, 210)),  # +75 mm closer (inside 35 mm sphere!) + magenta flip!
    ]

    rt_rod = EvidenceSceneRuntime(frame_id="world")
    rod_centers_measured: list[np.ndarray] = []
    rod_cursors: list[dict] = []

    for idx, (tag, bg_z, bg_rgb) in enumerate(bg_scenarios):
        frames = [
            _render_raycast_frame(
                camera_id=cid,
                width=240,
                height=240,
                fx=380.0,
                fy=380.0,
                world_from_camera=T_wc,
                plane_z=bg_z,
                plane_rgb=bg_rgb,
                cylinders=[rod_cyl],
            )
            for cid, T_wc in (("wrist_a", cam_w0), ("wrist_b", cam_w1))
        ]
        snap = rt_rod.ingest_frames(
            frames,
            clock_id="sim-clk",
            observation_ns=(idx + 1) * 10_000_000,
            plane_hint=plane_hint,
            enable_entity_graph=False,
            enable_clearance_field=False,
        )
        rod_cursors.append(snap["cursor"])

        prof = rt_rod.extract_bimodal_foreground(rod_center, 0.032)
        assert prof.is_bimodal is True, f"{tag}: expected bimodal foreground profile, got {prof}"
        assert prof.observability == "sufficient", prof
        assert prof.fg_bg_separation_m is not None and prof.fg_bg_separation_m >= 0.020

        feat = rt_rod.measure_precision_feature(rod_center, 0.032, expected_kind="thin_rod")
        assert feat is not None, tag
        assert feat.kind == "thin_rod"
        assert abs(feat.primary_size_m - 0.004) <= 0.0020, f"{tag}: diameter={feat.primary_size_m}"
        assert abs(feat.axis_unit_xyz[0]) >= 0.98
        rod_centers_measured.append(np.asarray(feat.center_xyz_m, dtype=np.float64))

        # Auto-classification (`expected_kind=None`) must also recognize `thin_rod`!
        feat_auto = rt_rod.measure_precision_feature(rod_center, 0.032, expected_kind=None)
        assert feat_auto is not None and feat_auto.kind == "thin_rod"

    # Assert center drift across ALL ±50 mm background shifts + color flips <= 1.5 mm!
    for i in range(1, len(rod_centers_measured)):
        drift_m = float(np.linalg.norm(rod_centers_measured[i] - rod_centers_measured[0]))
        assert drift_m <= 0.0015, f"4 mm rod center drift {drift_m*1000:.3f} mm > 1.5 mm!"
        # AND `assess_local_roi_change` MUST report 0% false change (`unchanged`)!
        roi_ver = rt_rod.assess_local_roi_change(
            rod_center,
            0.032,
            before_cursor=rod_cursors[0],
            after_cursor=rod_cursors[i],
        )
        assert roi_ver["decision"] == "unchanged", f"False change on 4 mm rod bg shift {i}: {roi_ver}"

    # --- (b) 3 mm thin circular bowl rim (outer_r=31.5 mm, inner_r=28.5 mm, top at z=0.120 m) ---
    rim_center = (0.0, 0.0, 0.120)
    rim_spec = ((0.0, 0.0, 0.090), 0.0315, 0.0285, 0.030, (220, 215, 200))
    rt_rim = EvidenceSceneRuntime(frame_id="world")
    rim_centers_measured: list[np.ndarray] = []
    rim_cursors: list[dict] = []

    for idx, (tag, bg_z, bg_rgb) in enumerate(
        (
            ("rim_bg_070", 0.070, (25, 40, 180)),
            ("rim_bg_020", 0.020, (240, 225, 30)),
            ("rim_bg_090", 0.090, (230, 35, 195)),
        )
    ):
        frames = [
            _render_raycast_frame(
                camera_id=cid,
                width=240,
                height=240,
                fx=380.0,
                fy=380.0,
                world_from_camera=T_wc,
                plane_z=bg_z,
                plane_rgb=bg_rgb,
                hollow_rims=[rim_spec],
            )
            for cid, T_wc in (("wrist_a", cam_w0), ("wrist_b", cam_w1))
        ]
        snap = rt_rim.ingest_frames(
            frames,
            clock_id="sim-clk",
            observation_ns=(idx + 1) * 10_000_000,
            plane_hint=plane_hint,
            enable_entity_graph=False,
            enable_clearance_field=False,
        )
        rim_cursors.append(snap["cursor"])
        prof = rt_rim.extract_bimodal_foreground(rim_center, 0.042)
        assert prof.is_bimodal is True, f"{tag}: {prof}"
        feat = rt_rim.measure_precision_feature(rim_center, 0.042, expected_kind="rim_ring")
        assert feat is not None, tag
        assert feat.metrics["cavity_verified"] is True, feat
        assert abs(feat.primary_size_m - 0.060) <= 0.004, feat
        rim_centers_measured.append(np.asarray(feat.center_xyz_m, dtype=np.float64))

    for i in range(1, len(rim_centers_measured)):
        drift_m = float(np.linalg.norm(rim_centers_measured[i] - rim_centers_measured[0]))
        assert drift_m <= 0.0015, f"3 mm rim center drift {drift_m*1000:.3f} mm > 1.5 mm!"
        roi_ver = rt_rim.assess_local_roi_change(
            rim_center,
            0.036,
            before_cursor=rim_cursors[0],
            after_cursor=rim_cursors[i],
        )
        assert roi_ver["decision"] == "unchanged", f"False change on 3 mm rim bg shift {i}: {roi_ver}"

    # --- (c) Continuous 45-deg sloped surface with NO depth step MUST NOT trigger false bimodality ---
    rt_ramp = EvidenceSceneRuntime(frame_id="world")
    cam_oblique = _look_at_opencv((0.28, 0.0, 0.32), (0.0, 0.0, 0.0))
    f_ramp = _render_raycast_frame(
        camera_id="oblique",
        width=240,
        height=240,
        fx=380.0,
        fy=380.0,
        world_from_camera=cam_oblique,
        plane_z=0.0,
    )
    rt_ramp.ingest_frames(
        [f_ramp],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    prof_ramp = rt_ramp.extract_bimodal_foreground((0.0, 0.0, 0.0), 0.035)
    assert prof_ramp.is_bimodal is False, f"Continuous 45-deg ramp must be unimodal! Got {prof_ramp}"


def test_precision_primitives_thin_wall_bore_hole_and_slot_groove() -> None:
    """Pillar 3: Verify thin_wall, bore_hole (with flat-dark-disk anti-spoof), and rotated slot_groove."""
    plane_hint = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    # (a) 6 mm thin vertical wall viewed from opposing side cameras
    rt_wall = EvidenceSceneRuntime(frame_id="world")
    cam_pos_y = _look_at_opencv((0.0, 0.42, 0.14), (0.0, 0.0, 0.12))
    cam_neg_y = _look_at_opencv((0.0, -0.42, 0.14), (0.0, 0.0, 0.12))
    wall_box = ((-0.035, 0.035, -0.003, 0.003, 0.08, 0.16), (185, 190, 195))
    rt_wall.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid,
                width=240,
                height=240,
                fx=380.0,
                fy=380.0,
                world_from_camera=T_wc,
                plane_z=-0.20,
                boxes=[wall_box],
            )
            for cid, T_wc in (("side_pos", cam_pos_y), ("side_neg", cam_neg_y))
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    feat_wall = rt_wall.measure_precision_feature((0.0, 0.0, 0.12), 0.035, expected_kind="thin_wall")
    assert feat_wall is not None
    assert feat_wall.kind == "thin_wall"
    assert feat_wall.observability == "verified"
    assert abs(feat_wall.primary_size_m - 0.006) <= 0.002, feat_wall
    assert abs(feat_wall.axis_unit_xyz[1]) >= 0.98, feat_wall

    # (b) 20 mm diameter bore hole, 25 mm deep in a plate at z = 0.100 m
    rt_bore = EvidenceSceneRuntime(frame_id="world")
    cam_b0 = _look_at_opencv((0.0, -0.03, 0.50), (0.0, 0.0, 0.10))
    cam_b1 = _look_at_opencv((0.04, 0.03, 0.50), (0.0, 0.0, 0.10))
    bore_plate = ((-0.05, 0.05, -0.05, 0.05, 0.05, 0.100), (0.004, -0.003), 0.010, 0.025, (190, 190, 195), (45, 45, 50))
    rt_bore.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid,
                width=240,
                height=240,
                fx=380.0,
                fy=380.0,
                world_from_camera=T_wc,
                plane_z=0.0,
                bore_plates=[bore_plate],
            )
            for cid, T_wc in (("b0", cam_b0), ("b1", cam_b1))
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    feat_bore = rt_bore.measure_precision_feature((0.0, 0.0, 0.100), 0.028, expected_kind="bore_hole")
    assert feat_bore is not None
    assert feat_bore.kind == "bore_hole"
    assert feat_bore.metrics["cavity_verified"] is True, feat_bore
    assert feat_bore.observability == "verified"
    assert math.hypot(feat_bore.center_xyz_m[0] - 0.004, feat_bore.center_xyz_m[1] + 0.003) <= 0.0018, feat_bore
    assert abs(feat_bore.primary_size_m - 0.020) <= 0.0025, feat_bore
    assert feat_bore.secondary_size_m is not None and abs(feat_bore.secondary_size_m - 0.025) <= 0.003, feat_bore

    # Anti-spoof flat dark circle decoy (zero depth recess -> cavity_verified MUST be False!)
    rt_decoy = EvidenceSceneRuntime(frame_id="world")
    flat_plate = ((-0.05, 0.05, -0.05, 0.05, 0.05, 0.100), (0.0, 0.0), 0.010, 0.0, (190, 190, 195), (10, 10, 10))
    rt_decoy.ingest_frames(
        [
            _render_raycast_frame(
                camera_id="b0",
                width=240,
                height=240,
                fx=380.0,
                fy=380.0,
                world_from_camera=cam_b0,
                plane_z=0.0,
                bore_plates=[flat_plate],
            )
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    feat_decoy = rt_decoy.measure_precision_feature((0.0, 0.0, 0.100), 0.028, expected_kind="bore_hole")
    assert feat_decoy is not None
    assert feat_decoy.metrics["cavity_verified"] is False, feat_decoy

    # (c) 10 mm wide, 50 mm long, 15 mm deep groove rotated 30 deg in XY
    rt_slot = EvidenceSceneRuntime(frame_id="world")
    rot30 = _rot_z(30.0)
    slot_blk = ((0.0, 0.0, 0.080), (0.045, 0.045, 0.020), rot30, 0.010, 0.052, 0.015, (195, 195, 200), (60, 65, 70))
    rt_slot.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid,
                width=240,
                height=240,
                fx=380.0,
                fy=380.0,
                world_from_camera=T_wc,
                plane_z=0.0,
                slot_blocks=[slot_blk],
            )
            for cid, T_wc in (("s0", cam_b0), ("s1", cam_b1))
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    feat_slot = rt_slot.measure_precision_feature((0.0, 0.0, 0.100), 0.032, expected_kind="slot_groove")
    assert feat_slot is not None
    assert feat_slot.kind == "slot_groove"
    assert feat_slot.observability == "verified"
    assert abs(feat_slot.primary_size_m - 0.010) <= 0.0020, feat_slot
    assert feat_slot.secondary_size_m is not None and abs(feat_slot.secondary_size_m - 0.015) <= 0.0025, feat_slot
    assert feat_slot.secondary_axis_xyz is not None
    expected_dir = rot30[:, 0]
    cos_dir = abs(float(np.dot(np.asarray(feat_slot.secondary_axis_xyz), expected_dir)))
    assert math.degrees(math.acos(min(1.0, cos_dir))) <= 5.0, feat_slot


def test_mating_alignment_coaxial_misaligned_seated_blocked_and_occluded_seam_gate() -> None:
    """HARD RED LINE (Pillar 3): Coaxial, misaligned, seated+contact, rim-jammed blocked, slot mating, and occluded-seam unknown."""
    rt = EvidenceSceneRuntime(frame_id="world")
    plane_hint = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    cam0 = _look_at_opencv((0.0, -0.04, 0.48), (0.0, 0.0, 0.10))
    cam1 = _look_at_opencv((0.05, 0.03, 0.48), (0.0, 0.0, 0.10))

    bore_plate = ((-0.05, 0.05, -0.05, 0.05, 0.05, 0.100), (0.0, 0.0), 0.010, 0.025, (190, 190, 195), (50, 50, 55))
    frames_vis = [
        _render_raycast_frame(
            camera_id=cid,
            width=240,
            height=240,
            fx=380.0,
            fy=380.0,
            world_from_camera=T_wc,
            plane_z=0.0,
            bore_plates=[bore_plate],
        )
        for cid, T_wc in (("c0", cam0), ("c1", cam1))
    ]
    rt.ingest_frames(
        frames_vis,
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    female_bore = rt.measure_precision_feature((0.0, 0.0, 0.100), 0.028, expected_kind="bore_hole")
    assert female_bore is not None and female_bore.metrics["cavity_verified"] is True

    # 1. Coaxial pre-insertion peg -> `aligned`
    ver_aligned = rt.assess_mating_alignment(
        {"tip_xyz_m": (0.0004, -0.0003, 0.105), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.016},
        female_bore,
        max_radial_error_m=0.003,
        max_tilt_deg=4.0,
    )
    assert ver_aligned.decision == "aligned", ver_aligned
    assert ver_aligned.radial_offset_m is not None and ver_aligned.radial_offset_m <= 0.0018
    assert ver_aligned.axial_tilt_deg is not None and ver_aligned.axial_tilt_deg <= 2.0
    assert ver_aligned.estimated_clearance_m is not None and abs(ver_aligned.estimated_clearance_m - 0.002) <= 0.0015

    # 2. Lateral misalignment (6 mm radial error) -> `misaligned`
    ver_lat = rt.assess_mating_alignment(
        {"tip_xyz_m": (0.006, 0.0, 0.104), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.016},
        female_bore,
    )
    assert ver_lat.decision == "misaligned", ver_lat
    assert ver_lat.radial_offset_m is not None and ver_lat.radial_offset_m >= 0.0045

    # 3. Axial tilt misalignment (9 deg) -> `misaligned`
    tilt_rad = math.radians(9.0)
    ver_tilt = rt.assess_mating_alignment(
        {"tip_xyz_m": (0.0, 0.0, 0.104), "axis_unit_xyz": (math.sin(tilt_rad), 0.0, -math.cos(tilt_rad)), "diameter_m": 0.016},
        female_bore,
    )
    assert ver_tilt.decision == "misaligned", ver_tilt
    assert ver_tilt.axial_tilt_deg is not None and ver_tilt.axial_tilt_deg >= 7.5

    # 4. Seated at target depth (20 mm) + `contact_verification.v1` confirmed surface contact -> `seated`!
    contact_floor = ContactObservationInput(
        contact_point_xyz_m=(0.0, 0.0, 0.075),
        post_stop_state="sustained_preload",
        push_direction_xyz=(0.0, 0.0, -1.0),
        setpoint_lag_xyz_m=(0.0, 0.0, -0.004),
        observation_ns=10_000_000,
    )
    ver_seated = rt.assess_mating_alignment(
        {"tip_xyz_m": (0.0003, 0.0002, 0.080), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.016},
        female_bore,
        target_insertion_depth_m=0.020,
        depth_tolerance_m=0.0025,
        contact_receipt=contact_floor,
    )
    assert ver_seated.decision == "seated", ver_seated
    assert ver_seated.contact_corroboration == "expected_surface_contact"
    assert ver_seated.insertion_depth_m is not None and abs(ver_seated.insertion_depth_m - 0.020) <= 0.002

    # 5. Rim-jammed shallow peg (depth 2 mm << target 20 mm) with premature preload contact -> `blocked`!
    contact_rim = ContactObservationInput(
        contact_point_xyz_m=(0.011, 0.0, 0.100),
        post_stop_state="sustained_preload",
        push_direction_xyz=(0.0, 0.0, -1.0),
        setpoint_lag_xyz_m=(0.0, 0.0, -0.004),
        observation_ns=10_000_000,
    )
    ver_jam = rt.assess_mating_alignment(
        {"tip_xyz_m": (0.0005, 0.0, 0.098), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.016},
        female_bore,
        target_insertion_depth_m=0.020,
        depth_tolerance_m=0.0025,
        contact_receipt=contact_rim,
    )
    assert ver_jam.decision == "blocked", ver_jam
    assert ver_jam.contact_corroboration == "expected_surface_contact"
    assert "premature_contact" in ver_jam.reason

    # 6. HARD RED LINE: Occluded mating seam MUST return `unknown` — NEVER `seated`, even with contact_receipt!
    gripper_occluder = ((-0.08, 0.08, -0.08, 0.08, 0.22, 0.28), (70, 70, 80))
    frames_occ = [
        _render_raycast_frame(
            camera_id=cid,
            width=240,
            height=240,
            fx=380.0,
            fy=380.0,
            world_from_camera=T_wc,
            plane_z=0.0,
            bore_plates=[bore_plate],
            boxes=[gripper_occluder],
        )
        for cid, T_wc in (("c0", cam0), ("c1", cam1))
    ]
    rt.ingest_frames(
        frames_occ,
        clock_id="sim-clk",
        observation_ns=20_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    ver_occ = rt.assess_mating_alignment(
        {"tip_xyz_m": (0.0, 0.0, 0.080), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.016},
        female_bore,
        target_insertion_depth_m=0.020,
        contact_receipt=contact_floor,
    )
    assert ver_occ.decision == "unknown", f"Occluded mating seam MUST return unknown, never seated! Got {ver_occ}"
    assert ver_occ.reobservation_hint is not None

    # Also test masked mating seam (`exclude_mask` covering seam) -> MUST return `unknown`!
    seam_mask = np.ones((240, 240), dtype=bool)
    frames_masked = [
        _render_raycast_frame(
            camera_id=cid,
            width=240,
            height=240,
            fx=380.0,
            fy=380.0,
            world_from_camera=T_wc,
            plane_z=0.0,
            bore_plates=[bore_plate],
            exclude_mask=seam_mask,
        )
        for cid, T_wc in (("c0", cam0), ("c1", cam1))
    ]
    rt.ingest_frames(
        frames_masked,
        clock_id="sim-clk",
        observation_ns=30_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    ver_masked = rt.assess_mating_alignment(
        {"tip_xyz_m": (0.0, 0.0, 0.080), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.016},
        female_bore,
        target_insertion_depth_m=0.020,
        contact_receipt=contact_floor,
    )
    assert ver_masked.decision == "unknown", ver_masked
    assert ver_masked.reobservation_hint is not None

    # 7. Slot mating alignment: offset along slot direction is `aligned`, offset across slot width is `misaligned`!
    rt_slot = EvidenceSceneRuntime(frame_id="world")
    slot_blk = ((0.0, 0.0, 0.080), (0.045, 0.045, 0.020), np.eye(3), 0.010, 0.052, 0.015, (195, 195, 200), (60, 65, 70))
    rt_slot.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid,
                width=240,
                height=240,
                fx=380.0,
                fy=380.0,
                world_from_camera=T_wc,
                plane_z=0.0,
                slot_blocks=[slot_blk],
            )
            for cid, T_wc in (("c0", cam0), ("c1", cam1))
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    female_slot = rt_slot.measure_precision_feature((0.0, 0.0, 0.100), 0.032, expected_kind="slot_groove")
    assert female_slot is not None
    # Along slot axis (+X by 10 mm, Y=0.3 mm) -> aligned!
    ver_s_ok = rt_slot.assess_mating_alignment(
        {"tip_xyz_m": (0.010, 0.0003, 0.104), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.006},
        female_slot,
        max_radial_error_m=0.0025,
    )
    assert ver_s_ok.decision == "aligned", ver_s_ok
    # Across slot width (Y=6 mm) -> misaligned!
    ver_s_bad = rt_slot.assess_mating_alignment(
        {"tip_xyz_m": (0.000, 0.006, 0.104), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.006},
        female_slot,
        max_radial_error_m=0.0025,
    )
    assert ver_s_bad.decision == "misaligned", ver_s_bad

    # 8. On-the-fly ROI tuple + PrecisionFeature3D male input + serialization + stale cursor rejection
    male_rod_feat = PrecisionFeature3D(
        kind="thin_rod",
        center_xyz_m=(0.0002, -0.0001, 0.125),
        axis_unit_xyz=(0.0, 0.0, 1.0),
        secondary_axis_xyz=(1.0, 0.0, 0.0),
        primary_size_m=0.006,
        secondary_size_m=0.040,
        fit_rmse_m=0.0003,
        inlier_count=40,
        observability="verified",
        cursor=rt_slot.snapshot().cursor,
    )
    ver_otf = rt_slot.assess_mating_alignment(
        male_rod_feat,
        ((0.0, 0.0, 0.100), 0.032),
        female_expected_kind="slot_groove",
        max_radial_error_m=0.0025,
    )
    assert ver_otf.decision == "aligned", ver_otf
    assert ver_otf.to_dict()["decision"] == "aligned"
    stale_cur = {"scene_id": rt_slot.snapshot().cursor.scene_id, "epoch": rt_slot.snapshot().cursor.epoch, "revision": 99}
    with pytest.raises(RevisionConflict):
        rt_slot.measure_precision_feature((0.0, 0.0, 0.100), 0.032, expected_cursor=stale_cur)
    with pytest.raises(RevisionConflict):
        rt_slot.assess_mating_alignment(male_rod_feat, female_slot, expected_cursor=stale_cur)


def test_mating_requires_a_current_opening_and_physical_fit() -> None:
    rt = EvidenceSceneRuntime(frame_id="world")
    plate = (-0.05, 0.05, -0.05, 0.05, 0.05, 0.10)
    plate_rgb = (190, 190, 195)
    bore = (plate, (0.0, 0.0), 0.010, 0.025, plate_rgb, (50, 50, 55))
    roi = ((0.0, 0.0, 0.10), 0.028)
    aligned_peg = {"tip_xyz_m": (0.0, 0.0, 0.080), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.016}

    def ingest_plate(timestamp, **geometry):
        frames = [
            _render_raycast_frame(
                camera_id=cid, width=240, height=240, fx=380.0, fy=380.0,
                world_from_camera=_look_at_opencv(position, roi[0]), plane_z=0.0, **geometry,
            )
            for cid, position in (("left", (0.0, -0.04, 0.48)), ("right", (0.05, 0.03, 0.48)))
        ]
        rt.ingest_frames(frames, clock_id="fixture", observation_ns=timestamp,
                         enable_entity_graph=False, enable_clearance_field=False)

    ingest_plate(10_000_000, bore_plates=[bore])
    opening = rt.measure_precision_feature(*roi, expected_kind="bore_hole")
    assert opening is not None and opening.observability == "verified"
    assert rt.assess_mating_alignment(aligned_peg, opening, target_insertion_depth_m=0.020).decision == "seated"
    oversized = {**aligned_peg, "diameter_m": 0.030}
    for target in (None, 0.020):
        verdict = rt.assess_mating_alignment(oversized, opening, target_insertion_depth_m=target)
        assert verdict.decision == "blocked"
        assert verdict.estimated_clearance_m < 0
    # Axis offset lies within the caller's 3 mm tolerance but outside the measured radial clearance.
    offset = {**aligned_peg, "tip_xyz_m": (0.0028, 0.0, 0.080)}
    verdict = rt.assess_mating_alignment(offset, opening, target_insertion_depth_m=0.020)
    assert verdict.estimated_clearance_m < verdict.radial_offset_m <= 0.003
    assert verdict.decision == "misaligned"

    rod = replace(opening, kind="thin_rod", primary_size_m=0.016, secondary_size_m=0.040)
    assert rt.assess_mating_alignment(replace(rod, observability="partial"), opening).decision == "unknown"
    ingest_plate(15_000_000, bore_plates=[bore])
    assert rt.assess_mating_alignment(rod, roi).reason == "male_mating_feature_stale"

    ingest_plate(20_000_000, boxes=[(plate, plate_rgb)])
    partial = rt.measure_precision_feature(*roi, expected_kind="bore_hole")
    assert partial is not None and partial.metrics["cavity_verified"] is False
    for target_feature in (opening, partial, roi):
        verdict = rt.assess_mating_alignment(aligned_peg, target_feature, target_insertion_depth_m=0.020)
        assert verdict.decision == "unknown"
        assert verdict.reobservation_hint and verdict.insertion_depth_m is None


def test_mating_symmetric_ring_on_stationary_thin_rod_and_seam_visibility_gate() -> None:
    """es-doi: Symmetric mating role supports held ring/cup-handle over stationary thin_rod with seam visibility gate."""
    rt = EvidenceSceneRuntime(frame_id="world")
    rod_geom = (
        np.array([0.0, 0.0, 0.06], dtype=np.float64),
        np.array([0.0, 0.0, 0.12], dtype=np.float64),
        0.005,  # 10 mm diameter, 60 mm tall rod (free tip at z=0.12 m)
        (195, 130, 70),
    )
    roi = ((0.0, 0.0, 0.09), 0.042)
    cams = (("left", (-0.20, -0.26, 0.30)), ("right", (0.20, -0.26, 0.30)))

    def ingest_rod(timestamp: int, *, boxes: list | None = None) -> None:
        frames = [
            _render_raycast_frame(
                camera_id=cid,
                width=220,
                height=220,
                fx=340.0,
                fy=340.0,
                world_from_camera=_look_at_opencv(pos, roi[0]),
                plane_z=0.0,
                cylinders=[rod_geom],
                boxes=boxes or [],
            )
            for cid, pos in cams
        ]
        rt.ingest_frames(
            frames,
            clock_id="fixture",
            observation_ns=timestamp,
            enable_entity_graph=False,
            enable_clearance_field=False,
        )

    ingest_rod(10_000_000)
    stationary_rod = rt.measure_precision_feature(*roi, expected_kind="thin_rod")
    assert stationary_rod is not None and stationary_rod.observability == "verified"
    assert stationary_rod.kind == "thin_rod"
    assert abs(stationary_rod.primary_size_m - 0.010) <= 0.004

    rod_tip_z = stationary_rod.center_xyz_m[2] + 0.5 * float(stationary_rod.secondary_size_m or 0.06)

    # 1. Held ring (22 mm inner diameter) coaxially hovering 5 mm above free rod tip -> `aligned`
    ring_pre = {
        "center_xyz_m": (stationary_rod.center_xyz_m[0], stationary_rod.center_xyz_m[1], rod_tip_z + 0.005),
        "axis_unit_xyz": (0.0, 0.0, -1.0),
        "inner_diameter_m": 0.022,
    }
    v_pre = rt.assess_mating_alignment(ring_pre, stationary_rod, target_insertion_depth_m=0.020)
    assert v_pre.decision == "aligned", v_pre
    assert v_pre.estimated_clearance_m is not None and v_pre.estimated_clearance_m > 0.004
    assert v_pre.metrics["mating_role"] == "ring_on_stationary_rod"

    # 2. Ring slid 25 mm down onto the stationary rod -> `seated`
    ring_seated = {**ring_pre, "center_xyz_m": (stationary_rod.center_xyz_m[0], stationary_rod.center_xyz_m[1], rod_tip_z - 0.025)}
    v_seat = rt.assess_mating_alignment(ring_seated, stationary_rod, target_insertion_depth_m=0.020)
    assert v_seat.decision == "seated", v_seat
    assert v_seat.insertion_depth_m is not None and v_seat.insertion_depth_m >= 0.020

    # 3. Laterally offset ring -> `misaligned`
    ring_off = {**ring_seated, "center_xyz_m": (stationary_rod.center_xyz_m[0] + 0.009, stationary_rod.center_xyz_m[1], rod_tip_z - 0.025)}
    v_mis = rt.assess_mating_alignment(ring_off, stationary_rod, target_insertion_depth_m=0.020)
    assert v_mis.decision == "misaligned", v_mis

    # 4. Undersized ring (6 mm inner diameter < 10 mm rod diameter) -> HARD BLOCKED (`est_clearance < 0`)
    ring_small = {**ring_seated, "inner_diameter_m": 0.006}
    v_blk = rt.assess_mating_alignment(ring_small, stationary_rod, target_insertion_depth_m=0.020)
    assert v_blk.decision == "blocked", v_blk
    assert v_blk.reason == "male_feature_exceeds_opening_size"
    assert v_blk.estimated_clearance_m is not None and v_blk.estimated_clearance_m < 0.0

    # 5. Occluder canopy blocking the actual mating seam -> unconditionally `unknown` (NEVER `seated`!)
    occluder = ((-0.12, 0.12, -0.18, -0.06, 0.06, 0.24), (80, 85, 95))
    ingest_rod(20_000_000, boxes=[occluder])
    v_occ = rt.assess_mating_alignment(ring_seated, stationary_rod, target_insertion_depth_m=0.020)
    assert v_occ.decision == "unknown", v_occ
    assert v_occ.reobservation_hint is not None


def test_mating_cross_revision_preobserved_stationary_feature_reuse_and_shift_rejection() -> None:
    """es-doi: Pre-observed stationary PrecisionFeature3D (R_pre -> R_approach) is reusable within the same epoch
    when unshifted, and fails closed (`unknown`) if the anchor moves or across epoch reset.
    """
    # Part A: Pre-observed stationary bore_hole reused across R_pre -> R_approach (including with peg approaching!)
    rt_b = EvidenceSceneRuntime(frame_id="world")
    plate = (-0.05, 0.05, -0.05, 0.05, 0.05, 0.10)
    plate_rgb = (190, 190, 195)
    bore = (plate, (0.0, 0.0), 0.010, 0.025, plate_rgb, (50, 50, 55))
    roi_b = ((0.0, 0.0, 0.10), 0.028)
    cams_b = (("left", (0.0, -0.04, 0.48)), ("right", (0.05, 0.03, 0.48)))

    def ingest_bore(ts: int, *, bore_plates=None, cylinders=None) -> None:
        frames = [
            _render_raycast_frame(
                camera_id=cid,
                width=240,
                height=240,
                fx=380.0,
                fy=380.0,
                world_from_camera=_look_at_opencv(pos, roi_b[0]),
                plane_z=0.0,
                bore_plates=bore_plates or [],
                cylinders=cylinders or [],
            )
            for cid, pos in cams_b
        ]
        rt_b.ingest_frames(frames, clock_id="fixture", observation_ns=ts, enable_entity_graph=False, enable_clearance_field=False)

    # R_pre (rev 1): cleanly observe stationary bore_hole before approach
    ingest_bore(10_000_000, bore_plates=[bore])
    pre_bore = rt_b.measure_precision_feature(*roi_b, expected_kind="bore_hole")
    assert pre_bore is not None and pre_bore.observability == "verified"

    # R_approach (rev 2): robot peg approaches & enters the bore (same epoch, stationary bore unshifted!)
    approaching_peg_cyl = (
        np.array([0.0, 0.0, 0.082], dtype=np.float64),
        np.array([0.0, 0.0, 0.135], dtype=np.float64),
        0.007,
        (210, 80, 60),
    )
    ingest_bore(20_000_000, bore_plates=[bore], cylinders=[approaching_peg_cyl])
    assert rt_b.snapshot().cursor.revision == 2
    peg_pose = {"tip_xyz_m": (0.0, 0.0, 0.080), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.014}
    v_reuse = rt_b.assess_mating_alignment(peg_pose, pre_bore, target_insertion_depth_m=0.020)
    assert v_reuse.decision == "seated", v_reuse
    assert v_reuse.metrics.get("stationary_feature_reused_cross_revision") is True

    # R_shifted (rev 3): stationary plate shifts vertically by +25 mm -> MUST reject stale anchor (`unknown`)!
    shifted_plate = (-0.05, 0.05, -0.05, 0.05, 0.075, 0.125)
    shifted_bore = (shifted_plate, (0.0, 0.0), 0.010, 0.025, plate_rgb, (50, 50, 55))
    ingest_bore(30_000_000, bore_plates=[shifted_bore])
    v_shift = rt_b.assess_mating_alignment(peg_pose, pre_bore, target_insertion_depth_m=0.020)
    assert v_shift.decision == "unknown", v_shift

    # Cross-epoch after reset -> MUST reject as `female_mating_feature_stale`!
    rt_b.reset(reason="episode_reset")
    ingest_bore(40_000_000, bore_plates=[bore])
    v_ep = rt_b.assess_mating_alignment(peg_pose, pre_bore, target_insertion_depth_m=0.020)
    assert v_ep.decision == "unknown" and v_ep.reason == "female_mating_feature_stale", v_ep

    # Part B: Pre-observed stationary thin_rod reused across R_pre -> R_approach and rejected when shifted
    rt_r = EvidenceSceneRuntime(frame_id="world")
    rod0 = (np.array([0.0, 0.0, 0.06]), np.array([0.0, 0.0, 0.12]), 0.005, (195, 130, 70))
    rod_moved = (np.array([0.04, 0.0, 0.06]), np.array([0.04, 0.0, 0.12]), 0.005, (195, 130, 70))
    roi_r = ((0.0, 0.0, 0.09), 0.042)
    cams_r = (("left", (-0.20, -0.26, 0.30)), ("right", (0.20, -0.26, 0.30)))

    def ingest_r(ts: int, cyl) -> None:
        frames = [
            _render_raycast_frame(
                camera_id=cid,
                width=220,
                height=220,
                fx=340.0,
                fy=340.0,
                world_from_camera=_look_at_opencv(pos, roi_r[0]),
                plane_z=0.0,
                cylinders=[cyl],
            )
            for cid, pos in cams_r
        ]
        rt_r.ingest_frames(frames, clock_id="fixture", observation_ns=ts, enable_entity_graph=False, enable_clearance_field=False)

    ingest_r(10_000_000, rod0)
    pre_rod = rt_r.measure_precision_feature(*roi_r, expected_kind="thin_rod")
    assert pre_rod is not None and pre_rod.observability == "verified"

    ingest_r(20_000_000, rod0)
    assert rt_r.snapshot().cursor.revision == 2
    tip_z = pre_rod.center_xyz_m[2] + 0.5 * float(pre_rod.secondary_size_m or 0.06)
    ring_pose = {
        "center_xyz_m": (pre_rod.center_xyz_m[0], pre_rod.center_xyz_m[1], tip_z - 0.025),
        "axis_unit_xyz": (0.0, 0.0, -1.0),
        "inner_diameter_m": 0.022,
    }
    vr_reuse = rt_r.assess_mating_alignment(ring_pose, pre_rod, target_insertion_depth_m=0.020)
    assert vr_reuse.decision == "seated", vr_reuse
    assert vr_reuse.metrics.get("stationary_feature_reused_cross_revision") is True

    # Shift rod sideways by 4 cm -> MUST fail closed (`unknown`)
    ingest_r(30_000_000, rod_moved)
    vr_moved = rt_r.assess_mating_alignment(ring_pose, pre_rod, target_insertion_depth_m=0.020)
    assert vr_moved.decision == "unknown", vr_moved


def test_m3_clearance_and_precision_latency_budget() -> None:
    """Enforce RFC CPU latency budgets for Pillars 2 & 3 over 30 iterations."""
    plane_hint = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    # --- Pillar 2: 20-waypoint (0.60 m path, 10 mm step) swept query with capsule + held_obb ---
    rt_p2 = EvidenceSceneRuntime(frame_id="world")
    cam_l = _look_at_opencv((-0.45, -0.50, 0.72), (0.0, 0.0, 0.08))
    cam_r = _look_at_opencv((0.45, -0.50, 0.72), (0.0, 0.0, 0.08))
    obs_boxes = [
        ((-0.24, -0.18, 0.08, 0.14, 0.0, 0.14), (200, 60, 60)),
        ((0.18, 0.25, 0.06, 0.14, 0.0, 0.16), (60, 160, 200)),
        ((-0.05, 0.05, 0.14, 0.22, 0.0, 0.12), (70, 190, 90)),
    ]
    rt_p2.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid,
                width=160,
                height=120,
                fx=145.0,
                fy=145.0,
                world_from_camera=T_wc,
                boxes=obs_boxes,
            )
            for cid, T_wc in (("cam_l", cam_l), ("cam_r", cam_r))
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )

    # 20 waypoints spanning 0.60 m arc in XY at z=0.14 m with smooth yaw rotation
    xs = np.linspace(-0.28, 0.28, 20)
    ys = -0.14 + 0.06 * np.sin(np.linspace(0.0, math.pi, 20))
    wps_20 = [_se3((float(x), float(y), 0.14), _rot_z(float(i * 4.5))) for i, (x, y) in enumerate(zip(xs, ys))]
    cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, 0.09), radius_m=0.016)
    held = OrientedBox3D(
        center_xyz_m=(0.0, 0.0, -0.025),
        extents_xyz_m=(0.055, 0.035, 0.035),
        rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        principal_axis_xyz=(1.0, 0.0, 0.0),
        up_alignment_cos=0.0,
    )
    # Warmup (builds KD-tree)
    for _ in range(3):
        v = rt_p2.check_swept_clearance(wps_20, cap, held, step_m=0.010)
        assert v.decision == "clear", v
    t_swept: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        v = rt_p2.check_swept_clearance(wps_20, cap, held, step_m=0.010)
        t_swept.append((time.perf_counter() - t0) * 1000.0)
        assert v.decision == "clear"
    p50_swept = float(np.percentile(t_swept, 50))
    p95_swept = float(np.percentile(t_swept, 95))

    # Incremental clearance field update latency (`integrate_views` per RGB-D bundle)
    vol_views_p2 = list(rt_p2.clearance_field._views_by_cam.values())
    t_upd: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        rt_p2.clearance_field.integrate_views(vol_views_p2, stride=2, carve_free_space=True)
        t_upd.append((time.perf_counter() - t0) * 1000.0)
    p50_upd = float(np.percentile(t_upd, 50))
    p95_upd = float(np.percentile(t_upd, 95))

    # --- Pillar 3: bimodal foreground, precision feature, mating alignment ---
    rt_p3 = EvidenceSceneRuntime(frame_id="world")
    cam_w0 = _look_at_opencv((0.0, -0.05, 0.50), (0.0, 0.0, 0.11))
    cam_w1 = _look_at_opencv((0.06, 0.04, 0.50), (0.0, 0.0, 0.11))
    rod = ((-0.030, 0.0, 0.120), (0.030, 0.0, 0.120), 0.002, (205, 205, 210))
    bore = ((-0.05, 0.05, -0.05, 0.05, 0.05, 0.100), (0.0, 0.0), 0.010, 0.025, (190, 190, 195), (45, 45, 50))
    rt_p3.ingest_frames(
        [
            _render_raycast_frame(
                camera_id=cid,
                width=240,
                height=240,
                fx=380.0,
                fy=380.0,
                world_from_camera=T_wc,
                plane_z=0.050,
                cylinders=[rod],
                bore_plates=[bore],
            )
            for cid, T_wc in (("w0", cam_w0), ("w1", cam_w1))
        ],
        clock_id="sim-clk",
        observation_ns=10_000_000,
        plane_hint=plane_hint,
        enable_entity_graph=False,
        enable_clearance_field=False,
    )
    female_bore = rt_p3.measure_precision_feature((0.0, 0.0, 0.100), 0.028, expected_kind="bore_hole")
    assert female_bore is not None

    for _ in range(3):
        rt_p3.extract_bimodal_foreground((0.0, 0.0, 0.120), 0.030)
        rt_p3.measure_precision_feature((0.0, 0.0, 0.120), 0.030, expected_kind="thin_rod")
        rt_p3.assess_mating_alignment({"tip_xyz_m": (0.0, 0.0, 0.104), "axis_unit_xyz": (0.0, 0.0, -1.0)}, female_bore)

    t_bi, t_feat, t_mate = [], [], []
    for _ in range(30):
        t0 = time.perf_counter()
        rt_p3.extract_bimodal_foreground((0.0, 0.0, 0.120), 0.030)
        t_bi.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rt_p3.measure_precision_feature((0.0, 0.0, 0.120), 0.030, expected_kind="thin_rod")
        t_feat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rt_p3.assess_mating_alignment({"tip_xyz_m": (0.0, 0.0, 0.104), "axis_unit_xyz": (0.0, 0.0, -1.0)}, female_bore)
        t_mate.append((time.perf_counter() - t0) * 1000.0)

    p50_bi, p95_bi = float(np.percentile(t_bi, 50)), float(np.percentile(t_bi, 95))
    p50_feat, p95_feat = float(np.percentile(t_feat, 50)), float(np.percentile(t_feat, 95))
    p50_mate, p95_mate = float(np.percentile(t_mate, 50)), float(np.percentile(t_mate, 95))

    print(
        f"\n[M3 Latency CPU] field_update: p50={p50_upd:.3f}ms p95={p95_upd:.3f}ms | "
        f"swept_20wp: p50={p50_swept:.3f}ms p95={p95_swept:.3f}ms | "
        f"bimodal_fg: p50={p50_bi:.3f}ms p95={p95_bi:.3f}ms | "
        f"precision_feat: p50={p50_feat:.3f}ms p95={p95_feat:.3f}ms | "
        f"mating_align: p50={p50_mate:.3f}ms p95={p95_mate:.3f}ms"
    )
    scale = _latency_budget_scale()
    assert p50_upd <= 3.0 * scale, f"field_update p50 exceeded: {p50_upd:.3f}ms (scale={scale}x)"
    assert p50_swept <= 2.0 * scale and p95_swept <= 5.0 * scale, f"swept_20wp budget exceeded: p50={p50_swept:.3f}, p95={p95_swept:.3f} (scale={scale}x)"
    assert p50_bi <= 1.8 * scale, f"bimodal_fg p50 exceeded: {p50_bi:.3f}ms (scale={scale}x)"
    assert p50_feat <= 2.5 * scale, f"precision_feat p50 exceeded: {p50_feat:.3f}ms (scale={scale}x)"
    assert p50_mate <= 3.5 * scale and p95_mate <= 8.0 * scale, f"mating_align budget exceeded: p50={p50_mate:.3f}, p95={p95_mate:.3f} (scale={scale}x)"


def test_es_qq8_two_solid_rods_rejected_as_incompatible_mating_roles() -> None:
    """es-qq8: Two measured solid rods MUST NEVER be treated as ring-on-rod with positive clearance or aligned/seated."""
    rt = EvidenceSceneRuntime(frame_id="world")
    bot_rod = (np.array([0.0, 0.0, 0.06]), np.array([0.0, 0.0, 0.12]), 0.005, (190, 120, 60))
    top_rod = (np.array([0.0, 0.0, 0.13]), np.array([0.0, 0.0, 0.19]), 0.008, (70, 130, 195))
    cams = (("left", (-0.20, -0.26, 0.22)), ("right", (0.20, -0.26, 0.22)))
    frames = [
        _render_raycast_frame(
            camera_id=cid,
            width=280,
            height=280,
            fx=420.0,
            fy=420.0,
            world_from_camera=_look_at_opencv(pos, (0.0, 0.0, 0.125)),
            plane_z=0.0,
            cylinders=[bot_rod, top_rod],
        )
        for cid, pos in cams
    ]
    rt.ingest_frames(frames, clock_id="cam", observation_ns=10_000_000, enable_entity_graph=False, enable_clearance_field=False)
    feat_bot = rt.measure_precision_feature((0.0, 0.0, 0.09), 0.033, expected_kind="thin_rod")
    feat_top = rt.measure_precision_feature((0.0, 0.0, 0.16), 0.033, expected_kind="thin_rod")
    assert feat_bot.observability == "verified" and feat_bot.kind == "thin_rod"
    assert feat_top.observability == "verified" and feat_top.kind == "thin_rod"

    # Two solid rods -> MUST be blocked with NO positive clearance!
    ver = rt.assess_mating_alignment(feat_top, feat_bot, target_insertion_depth_m=0.015)
    assert ver.decision == "blocked", ver
    assert ver.estimated_clearance_m is None, ver
    assert "incompatible_mating_roles" in ver.reason, ver

    # Solid peg mapping without inner_diameter_m / opening kind against stationary thin_rod -> also blocked!
    ver_map_solid = rt.assess_mating_alignment(
        {"tip_xyz_m": (0.0, 0.0, 0.125), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.016},
        feat_bot,
        target_insertion_depth_m=0.015,
    )
    assert ver_map_solid.decision == "blocked", ver_map_solid
    assert ver_map_solid.estimated_clearance_m is None

    # Positive control: genuine ring opening mapping (with inner_diameter_m) over stationary bottom rod -> aligned!
    ver_ring_ok = rt.assess_mating_alignment(
        {"center_xyz_m": (0.0, 0.0, 0.125), "axis_unit_xyz": (0.0, 0.0, -1.0), "inner_diameter_m": 0.022},
        feat_bot,
        target_insertion_depth_m=0.015,
    )
    assert ver_ring_ok.decision == "aligned", ver_ring_ok
    assert ver_ring_ok.estimated_clearance_m is not None and ver_ring_ok.estimated_clearance_m > 0.003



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
    from evidencescene.protocol import ForegroundQuery, IngestConfig, MatingAlignmentQuery, PrecisionFeatureQuery

    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("wave1c_prec")
    sc.writer.ingest_frames(
        [f_p],
        config=IngestConfig(
            clock_id="clk",
            observation_ns=10_000_000,
            enable_entity_graph=False,
            enable_clearance_field=False,
        ),
        plane_hint=PlaneHint.horizontal(0.04),
    )
    prof_r = sc.queries.measure_precision(ForegroundQuery(roi_center_xyz_m=(0.0, 0.0, 0.12), radius_m=0.035))
    prof = prof_r.foreground
    assert prof is not None
    assert prof["foreground_centroid_xyz_m"] is not None
    assert prof["foreground_top_z_m"] is not None
    assert abs(prof["foreground_top_z_m"] - 0.124) <= 0.004
    # Dict ROI mating_alignment acceptance (no TypeError / ValueError)
    male_r = sc.queries.measure_precision(
        PrecisionFeatureQuery(roi_center_xyz_m=(0.0, 0.0, 0.12), radius_m=0.035, expected_kind="thin_rod")
    )
    assert male_r.feature is not None
    mat = sc.queries.measure_precision(
        MatingAlignmentQuery(
            male_pose_or_feature=male_r.feature,
            female_feature_or_roi={"roi_center_xyz_m": [0.0, 0.0, 0.12], "radius_m": 0.035},
        )
    )
    assert mat.status in ("aligned", "misaligned", "seated", "blocked", "unknown")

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


def test_precision_unknown_kind_and_high_wrist_mask_ratio() -> None:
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

    from evidencescene.protocol import ForegroundQuery, IngestConfig, PrecisionFeatureQuery

    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("precision_p1")
    sc.writer.ingest_frames([f_jaw], config=IngestConfig(enable_entity_graph=False, enable_clearance_field=False))

    # 1. Bimodal foreground with >70% outer wrist-jaw masking + clear coin core succeeds!
    fg_r = sc.queries.measure_precision(ForegroundQuery(roi_center_xyz_m=(0.0, 0.0, 0.004), radius_m=0.045))
    fg = fg_r.foreground
    assert fg is not None and fg["observability"] == "sufficient", fg_r
    assert fg["foreground_top_z_m"] is not None and abs(fg["foreground_top_z_m"] - 0.008) <= 0.004, fg

    # 2. Unknown expected_kind="coin" auto-falls back cleanly instead of raising ValueError!
    pf_r = sc.queries.measure_precision(
        PrecisionFeatureQuery(roi_center_xyz_m=(0.0, 0.0, 0.004), radius_m=0.045, expected_kind="coin")
    )
    assert pf_r.feature is not None, "Expected auto-fallback precision feature instead of None/ValueError"
    assert pf_r.metrics.get("expected_kind_fallback") is True, pf_r
    assert pf_r.metrics.get("requested_expected_kind") == "coin", pf_r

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
    sc.writer.ingest_frames([f_masked_core], config=IngestConfig(enable_entity_graph=False, enable_clearance_field=False))
    fg_masked_r = sc.queries.measure_precision(ForegroundQuery(roi_center_xyz_m=(0.0, 0.0, 0.004), radius_m=0.045))
    assert fg_masked_r.foreground is not None and fg_masked_r.foreground["observability"] in ("occluded", "unknown"), fg_masked_r

