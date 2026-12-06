"""Adversarial & latency tests for EvidenceScene v4 M3 (v4.0.0b1) — Pillars 2 & 3.

Covers EVERY M3 Exit Gate and Hard Red Line:
- Pillar 2 (Multi-Frame 3D Swept Collision & Tri-State Clearance Field):
  1. Clear 3D swept path positively carved free vs hinged flap/lid overhang,
     curved obstacle, cavity alcove, and rotating SE(3) SLERP ``held_obb``.
  2. ``exclude_entity_ids``, robot ``exclude_mask``, and dynamic multi-frame
     free-space carving when an obstacle is removed.
  3. HARD RED LINE: Unobserved / occluded blind pockets (empty OR containing
     hidden obstacles), out-of-FOV paths, and masked blind zones MUST cap
     ``safe_travel_distance_m`` and return ``decision="unknown"`` +
     ``reobservation_hint`` under ``unknown_policy="conservative"`` — NEVER
     silently returning ``"clear"``.
- Pillar 3 (Sub-Centimeter 1-15 mm Bimodal Foreground & Precision Mating):
  4. HARD RED LINE: 4 mm thin rod and 3 mm thin circular bowl rim under
     ±50 mm background depth shifts AND drastic RGB color flips MUST maintain
     center drift <= 1.5 mm AND 0% false change in ``assess_local_roi_change``.
     Continuous 45-deg sloped ramps must NOT falsely trigger bimodality.
  5. Sub-cm primitive fitting for ``thin_wall``, ``bore_hole`` (with interior
     cavity verification rejecting flat dark paint decoys), and ``slot_groove``.
  6. HARD RED LINE: ``assess_mating_alignment`` coaxiality, tilt, insertion
     depth, cross-modal ``contact_verification.v1`` (``seated`` vs premature
     rim-jammed ``blocked``), slot alignment, AND mandatory occluded-seam
     gate (occluded/masked mating seam MUST return ``decision="unknown"``,
     NEVER ``"seated"`` even with preload contact receipt).
  7. CPU latency benchmarks enforcing all RFC p50/p95 budgets.
"""

from __future__ import annotations

from dataclasses import replace
import math
import os
import time
from typing import Sequence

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
    Capsule3D,
    OrientedBox3D,
    PrecisionFeature3D,
)


# ---------------------------------------------------------------------------
# Calibrated OpenCV Ray-Casting RGB-D Synthesizer (Boxes, OBBs, Cylinders,
# Bore Plates, Slotted Blocks, Hollow Rims, Tilted Ramps)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Pillar 2 Tests: 3D Swept Collision & Tri-State Clearance Field
# ---------------------------------------------------------------------------


def test_swept_clearance_clear_hinged_flap_overhead_cabinet_curved_pipe_and_cavity() -> None:
    """Pillar 2: Clear corridor vs hinged flap, overhead cabinet, curved obstacle, cavity, rotating held_obb, and dynamic carving."""
    rt = EvidenceSceneRuntime(frame_id="world")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    cam_l = _look_at_opencv((-0.45, -0.55, 0.72), (0.0, 0.0, 0.08))
    cam_r = _look_at_opencv((0.45, -0.55, 0.72), (0.0, 0.0, 0.08))
    cam_top = _look_at_opencv((0.0, 0.25, 0.85), (0.0, 0.0, 0.08))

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
    cam_front = _look_at_opencv((-0.45, 0.0, 0.36), (0.05, 0.0, 0.10))
    cam_back = _look_at_opencv((0.55, 0.0, 0.36), (0.05, 0.0, 0.10))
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
    cam_top = _look_at_opencv((0.0, 0.0, 0.65), (0.0, 0.0, 0.0))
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


# ---------------------------------------------------------------------------
# Pillar 3 Tests: Sub-cm Bimodal Foreground & Precision Mating Geometry
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Latency Benchmark Test (All Pillar 2 & Pillar 3 CPU Latency Targets)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Live RoboCasa365 Field Bug Regression Tests (M3 Field Hardening)
# ---------------------------------------------------------------------------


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
    cam_ov = _look_at_opencv((0.0, -0.52, 0.62), (0.0, 0.0, 0.04))
    cam_wr = _look_at_opencv((0.17, 0.0, 0.45), (0.17, 0.0, 0.04))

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
    cam_bowl_ov = _look_at_opencv((0.0, -0.48, 0.62), (0.0, 0.0, 0.05))
    cam_bowl_wr = _look_at_opencv((0.18, 0.0, 0.48), (0.18, 0.0, 0.05))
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
    cam_l = _look_at_opencv((-0.38, -0.45, 0.65), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.38, -0.45, 0.65), (0.0, 0.0, 0.04))
    cam_t = _look_at_opencv((0.0, 0.15, 0.72), (0.0, 0.0, 0.04))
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
    cam_l = _look_at_opencv((-0.42, -0.52, 0.68), (0.0, 0.0, 0.14))
    cam_r = _look_at_opencv((0.42, -0.52, 0.68), (0.0, 0.0, 0.14))
    cam_top = _look_at_opencv((0.0, 0.35, 0.78), (0.0, 0.0, 0.14))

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
    cam_single = _look_at_opencv((-0.45, 0.0, 0.36), (0.05, 0.0, 0.14))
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

    # With automatic `mark_entity_held("spice_bottle")` lifecycle (zero caller arg changes!) -> `clear`!
    ev.mark_entity_held("spice_bottle", effector_id="right_hand")
    ver_app_auto = ev.assess_approach_clearance(
        (-0.18, 0.0, 0.14),
        (0.08, 0.0, 0.14),
        corridor_radius_m=0.025,
    )
    assert ver_app_auto.decision == "clear", ver_app_auto
    assert "spice_bottle" in ver_app_auto.metrics["excluded_held_entity_ids"]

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
    cam_head = _look_at_opencv((0.0, -0.55, 0.72), (0.0, 0.0, 0.08))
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


