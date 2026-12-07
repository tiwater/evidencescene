"""EvidenceScene v4.5 test suite: es-s9w, es-pnh, and es-aau.

Verifies over both ``SceneClient.in_process`` and live ``SceneHTTPServer`` (POSIX SHM & binary wire):
- [P1 / es-s9w]:
  1. Wide hollow vessels (e.g. 25 cm x 20 cm x 14.5 cm bowl exceeding max_jaw_width_m / open_jaw_span_m)
     yield ranked table-safe thin-wall rim-pinch 6-DoF grasp proposals (``grasp_mode="rim_pinch"``) with
     ``wall_thickness_m``, ``rim_tangent_xyz``, ``radial_inward_normal_xyz``, ``pinch_z_m``,
     ``support_clearance_m > 0``, and right-handed ``grasp_pose_4x4`` straddling the rim wall.
  2. Solid wide blocks with NO concave rim fail closed (``decision="insufficient_grasp_geometry"``,
     ``ungraspable_exceeds_jaw_width=True``).
- [P1 / es-pnh]:
  1. When ``align_vo_frame`` admits a rigid SE(3) transform across a base-move epoch advance, registered
     revolute fixtures automatically transform into the new epoch frame and measure door opening angle
     with < 2 deg error.
  2. When VO abstains on an epoch reset, ``revolute_articulation`` reports explicit
     ``reason="epoch_reset_vo_abstained"`` and supports fast re-anchoring via ``reanchor_revolute_fixture``
     or inline seed hints without losing fixture registration.
- [P2 / es-aau]:
  1. Multi-finger articulated hand filtering accepts >= 40 (48) ``robot_link_capsules_world`` with < 5 ms
     overhead over 180k points, eliminating T01 initial-pose splayed-finger self-voxel false positives
     while preserving real obstacle clearance (>= 3 cm).
  2. Wide multi-camera rooms (~180k surfels) keep ``volumetric_graph_ms <= 100 ms`` p50 under
     ``unmerge_crowded_clusters="auto"`` with zero regression in crowded-pile unmerging.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric.clearance_field import Capsule3D, mask_points_in_world_capsules
from evidencescene.volumetric.entity_graph import CalibratedViewAdapter, build_volumetric_entity_graph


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
    T = _look_at(cam_pos, target)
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


def test_v45_es_s9w_wide_hollow_vessel_rim_pinch_vs_solid_wide_block() -> None:
    """es-s9w: 25 cm x 20 cm x 14.5 cm wide hollow bowl gets ranked rim_pinch 6-DoF grasps; solid wide block fails closed."""
    # Wide elliptical hollow bowl: 25 cm x 20 cm x 14.5 cm, thin 1.0 cm rim wall (exceeds 9.5 cm jaw span!)
    bowl_cx, bowl_cy = 0.42, 0.00
    wide_bowl = ((bowl_cx, bowl_cy, 0.125, 0.100, 0.010, 0.0, 0.145), (210, 195, 175))
    f_b1 = _render_hollow_bowl_or_boxes(
        "cam_top",
        cam_pos=(0.40, -0.18, 0.72),
        target=(bowl_cx, bowl_cy, 0.07),
        elliptical_bowls=[wide_bowl],
        observation_ns=1_000_000,
    )
    f_b2 = _render_hollow_bowl_or_boxes(
        "cam_side",
        cam_pos=(0.12, -0.28, 0.56),
        target=(bowl_cx, bowl_cy, 0.07),
        elliptical_bowls=[wide_bowl],
        observation_ns=1_000_000,
    )

    # Solid wide block with identical 25 cm x 20 cm x 14.5 cm footprint and NO concave rim!
    solid_block = ((bowl_cx - 0.125, bowl_cx + 0.125, bowl_cy - 0.100, bowl_cy + 0.100, 0.0, 0.145), (150, 120, 95))
    f_s1 = _render_hollow_bowl_or_boxes(
        "cam_top",
        cam_pos=(0.40, -0.18, 0.72),
        target=(bowl_cx, bowl_cy, 0.07),
        boxes=[solid_block],
        observation_ns=2_000_000,
    )
    f_s2 = _render_hollow_bowl_or_boxes(
        "cam_side",
        cam_pos=(0.12, -0.28, 0.56),
        target=(bowl_cx, bowl_cy, 0.07),
        boxes=[solid_block],
        observation_ns=2_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # 1. Wide 25 cm hollow bowl with prior="bowl" + base_xy_m=(0, 0) + open_jaw_span_m=0.095 -> ready + rim_pinch!
        sc_b = client.open_scene("es_s9w_wide_bowl")
        sc_b.writer.ingest_frames([f_b1, f_b2], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True, enable_clearance_field=True)
        aff = sc_b.queries.entity_affordances(
            "wide_bowl",
            prior_label_or_spec_id="bowl",
            seed_world_xyz_m=(bowl_cx, bowl_cy, 0.075),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.095,
            open_jaw_span_m=0.095,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.45,
        )
        assert aff["decision"] == "ready", aff
        assert aff["ungraspable_exceeds_jaw_width"] is False
        best = aff["proposals"][0]
        assert best["grasp_mode"] == "rim_pinch", best
        assert best["wall_thickness_m"] is not None and 0.004 <= best["wall_thickness_m"] <= 0.025
        assert best["support_clearance_m"] is not None and best["support_clearance_m"] > 0.05
        assert best["pinch_z_m"] < 0.145
        assert best["rim_tangent_xyz"] is not None and best["radial_inward_normal_xyz"] is not None
        tan_v = np.asarray(best["rim_tangent_xyz"], dtype=np.float64)
        in_v = np.asarray(best["radial_inward_normal_xyz"], dtype=np.float64)
        assert abs(float(np.dot(tan_v, in_v))) <= 1e-3
        T_g = np.asarray(best["grasp_pose_4x4"], dtype=np.float64)
        assert abs(float(np.linalg.det(T_g[:3, :3])) - 1.0) <= 1e-3
        # +X jaw axis must straddle thin rim wall along radial normal; +Z approach descends along wall
        assert abs(float(np.dot(T_g[:3, 0], in_v))) >= 0.95
        assert abs(float(T_g[2, 2]) + 1.0) <= 1e-3
        # Must pick an accessible near-side rim arc inside r_vertical_max_m=0.45 m
        assert math.hypot(best["grasp_xyz_m"][0], best["grasp_xyz_m"][1]) <= 0.45 + 1e-3

        # 2. Same wide bowl passing ONLY open_jaw_span_m=0.095 (no max_jaw_width_m) -> still ready + rim_pinch!
        aff_oj = sc_b.queries.entity_affordances(
            "wide_bowl",
            seed_world_xyz_m=(bowl_cx, bowl_cy, 0.075),
            support_plane_z_m=0.0,
            open_jaw_span_m=0.095,
        )
        assert aff_oj["decision"] == "ready" and aff_oj["proposals"][0]["grasp_mode"] == "rim_pinch"

        # 3. Solid wide block (25 cm x 20 cm x 14.5 cm, NO concave rim) -> MUST fail closed!
        sc_s = client.open_scene("es_s9w_solid_block")
        sc_s.writer.ingest_frames([f_s1, f_s2], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        aff_s = sc_s.queries.entity_affordances(
            "solid_block",
            seed_world_xyz_m=(bowl_cx, bowl_cy, 0.075),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.095,
            open_jaw_span_m=0.095,
        )
        assert aff_s["decision"] == "insufficient_grasp_geometry", aff_s
        assert aff_s["ungraspable_exceeds_jaw_width"] is True
        assert aff_s["proposals"] == []
    finally:
        client.close()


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
        scene.writer.ingest_frames([f0], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        reg = scene.writer.register_revolute_fixture(
            "room_door",
            camera_id="head",
            panel_pixel_uv=uv0,
            hinge_xyz_m=hinge_0,
            hinge_axis="z",
            baseline_state="closed",
        )
        assert reg["registered"] is True
        q0 = scene.queries.revolute_articulation("room_door")
        assert q0["decision"] == "closed" and abs(q0["opening_angle_rad"]) <= math.radians(2.0)

        # 1. VO admitted across move_base epoch advance (epoch 0 -> epoch 1)
        al1 = scene.queries.align_vo_frame(f1_vo)
        assert al1["method"] == "rgbd_icp_sift", al1
        rst1 = scene.reset(reason="move_base")
        assert rst1["cursor"]["epoch"] == 1
        assert rst1["fixture_bridge_status"] == "transformed_vo_admitted", rst1
        assert "room_door" in rst1["preserved_fixtures"]

        scene.writer.ingest_frames([f1_ingest], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        q1 = scene.queries.revolute_articulation("room_door")
        assert q1["decision"] in ("partially_open", "open"), q1
        assert q1["metrics"]["vo_transformed"] is True
        assert q1["hinge_xyz_m"] is not None
        hinge_err = float(np.linalg.norm(np.asarray(q1["hinge_xyz_m"]) - h1_expected))
        assert hinge_err <= 0.030, f"Transformed hinge error {hinge_err:.4f} m too large: {q1['hinge_xyz_m']} vs {h1_expected}"
        ang_err_deg = abs(math.degrees(abs(q1["opening_angle_rad"])) - 38.0)
        assert ang_err_deg <= 2.0, f"Expected < 2 deg opening angle error after VO transform, got {ang_err_deg:.2f} deg ({q1})"

        # 2. VO abstains on epoch reset (epoch 1 -> epoch 2) -> explicit reason='epoch_reset_vo_abstained' + fast re-anchor!
        al2 = scene.queries.align_vo_frame(f2_blank)
        assert al2["method"] == "abstained", al2
        rst2 = scene.reset(reason="move_base")
        assert rst2["cursor"]["epoch"] == 2
        assert rst2["fixture_bridge_status"] == "epoch_reset_vo_abstained", rst2

        scene.writer.ingest_frames([f2_ingest], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        q2_ab = scene.queries.revolute_articulation("room_door")
        assert q2_ab["decision"] == "unknown", q2_ab
        assert q2_ab["reason"] == "epoch_reset_vo_abstained", q2_ab

        # Fast seed-based re-anchoring (preserving fixture_id & closed baseline state)
        p_closed_ep1 = T_new_from_old[:3, :3] @ np.array([hinge_0[0] + 0.16, hinge_0[1], hinge_0[2] + 0.18]) + T_new_from_old[:3, 3]
        n_closed_ep1 = T_new_from_old[:3, :3] @ np.array([0.0, -1.0, 0.0])
        ra = scene.writer.reanchor_revolute_fixture(
            "room_door",
            hinge_xyz_m=h1_expected.tolist(),
            panel_xyz_m=p_closed_ep1.tolist(),
            closed_panel_normal_xyz=n_closed_ep1.tolist(),
        )
        assert ra["reanchored"] is True and ra["baseline_state"] == "closed", ra
        q2_ok = scene.queries.revolute_articulation("room_door")
        assert q2_ok["decision"] == "open", q2_ok
        assert q2_ok["metrics"]["reanchored"] is True
        ang2_err = abs(math.degrees(abs(q2_ok["opening_angle_rad"])) - 45.0)
        assert ang2_err <= 2.0, f"Expected < 2 deg error after fast re-anchor, got {ang2_err:.2f} deg ({q2_ok})"
    finally:
        client.close()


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
            plane_hint=PlaneHint.horizontal(0.0),
            stride=1,
            enable_entity_graph=True,
            enable_clearance_field=True,
            robot_link_capsules_world=hand_caps,
        )
        tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.018)
        T0 = np.eye(4, dtype=np.float64)
        T0[:3, 3] = [0.22, 0.00, 0.22]
        # Moving AWAY from real obstacle (along -Y): MUST NOT false-block at step 0 on splayed fingers!
        T_clear = np.eye(4, dtype=np.float64)
        T_clear[:3, 3] = [0.22, -0.10, 0.22]
        v_clear = sc.queries.swept_clearance(
            [T0, T_clear],
            tool_cap,
            robot_link_capsules_world=hand_caps,
            unknown_policy="allow_unknown_with_ratio",
            min_observed_free_ratio=0.0,
        )
        assert v_clear["decision"] == "clear", v_clear
        assert v_clear["safe_travel_fraction"] >= 0.99

        # Moving INTO real obstacle (along +Y): MUST still block on real obstacle!
        T_hit = np.eye(4, dtype=np.float64)
        T_hit[:3, 3] = [0.22, 0.18, 0.22]
        v_hit = sc.queries.swept_clearance(
            [T0, T_hit],
            tool_cap,
            robot_link_capsules_world=hand_caps,
            unknown_policy="allow_unknown_with_ratio",
            min_observed_free_ratio=0.0,
        )
        assert v_hit["decision"] == "blocked", v_hit
        assert v_hit["safe_travel_fraction"] < 0.85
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
    assert p50_vg <= 100.0, f"Wide-room volumetric_graph_ms p50 exceeded 100 ms: {p50_vg:.1f} ms ({ts_vg})"


@pytest.mark.parametrize("use_shm", [True, False])
def test_v45_http_daemon_and_shm_parity(use_shm: bool) -> None:
    """Live SceneHTTPServer + POSIX SHM / binary wire parity for es-s9w, es-pnh, and es-aau."""
    wide_bowl = ((0.40, 0.00, 0.125, 0.100, 0.010, 0.0, 0.145), (210, 195, 175))
    f_b1 = _render_hollow_bowl_or_boxes("cam_top", cam_pos=(0.38, -0.18, 0.72), target=(0.40, 0.0, 0.07), elliptical_bowls=[wide_bowl], observation_ns=1_000_000)
    f_b2 = _render_hollow_bowl_or_boxes("cam_side", cam_pos=(0.10, -0.28, 0.56), target=(0.40, 0.0, 0.07), elliptical_bowls=[wide_bowl], observation_ns=1_000_000)

    hinge_0 = (0.32, 0.28, 0.02)
    T_cam0 = _look_at((0.28, -0.58, 0.42), (0.35, 0.35, 0.22))
    T_base_motion = _se3_from_xyyaw(0.12, 0.04, 0.0, 6.0)
    T_cam1_true = T_base_motion @ T_cam0
    f_d0, uv0 = _render_textured_door_room("head", T_wc_true=T_cam0, hinge_w=hinge_0, door_open_deg=0.0, observation_ns=1_000_000)
    assert uv0 is not None
    f_d1_vo, _ = _render_textured_door_room("head", T_wc_true=T_cam1_true, T_wc_reported=T_cam0, hinge_w=hinge_0, door_open_deg=36.0, pose_source="noisy_odometry", observation_ns=2_000_000)
    f_d1_in, _ = _render_textured_door_room("head", T_wc_true=T_cam1_true, T_wc_reported=T_cam0, hinge_w=hinge_0, door_open_deg=36.0, pose_source="calibrated_known", observation_ns=2_100_000)

    caps_44 = [
        Capsule3D((0.10 + 0.01 * i, -0.25, 0.30), (0.12 + 0.01 * i, -0.24, 0.32), 0.010)
        for i in range(44)
    ]

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=use_shm)
        try:
            # 1. es-s9w + es-aau (44 capsules) over HTTP
            sc_b = client.open_scene(f"v45_http_bowl_{int(use_shm)}")
            sc_b.writer.ingest_frames(
                [f_b1, f_b2],
                plane_hint=PlaneHint.horizontal(0.0),
                stride=1,
                enable_entity_graph=True,
                enable_clearance_field=True,
                robot_link_capsules_world=caps_44,
            )
            aff = sc_b.queries.entity_affordances(
                "wide_bowl",
                prior_label_or_spec_id="bowl",
                seed_world_xyz_m=(0.40, 0.0, 0.075),
                support_plane_z_m=0.0,
                max_jaw_width_m=0.095,
                open_jaw_span_m=0.095,
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.45,
            )
            assert aff["decision"] == "ready"
            assert aff["proposals"][0]["grasp_mode"] == "rim_pinch"
            assert aff["proposals"][0]["wall_thickness_m"] is not None
            assert aff["proposals"][0]["rim_tangent_xyz"] is not None
            assert aff["proposals"][0]["radial_inward_normal_xyz"] is not None

            # 2. es-pnh over HTTP (VO admitted + move_base reset + revolute_articulation < 2 deg error)
            sc_d = client.open_scene(f"v45_http_door_{int(use_shm)}")
            sc_d.writer.ingest_frames([f_d0], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
            assert sc_d.writer.register_revolute_fixture("room_door", camera_id="head", panel_pixel_uv=uv0, hinge_xyz_m=hinge_0)["registered"] is True
            al = sc_d.queries.align_vo_frame(f_d1_vo)
            assert al["method"] == "rgbd_icp_sift", al
            rst = sc_d.reset(reason="move_base")
            assert rst["fixture_bridge_status"] == "transformed_vo_admitted"
            sc_d.writer.ingest_frames([f_d1_in], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
            q1 = sc_d.queries.revolute_articulation("room_door")
            assert q1["decision"] in ("partially_open", "open"), q1
            assert abs(math.degrees(abs(q1["opening_angle_rad"])) - 36.0) <= 2.0
        finally:
            client.close()
