"""6-DoF grasp synthesis, rim-pinch, standing parallax, reach envelopes, mask collars, and geometric contact modes."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pytest
from scipy import ndimage

from tests._scene_helpers import assert_unverified_contact

from evidencescene import (
    GripperSpec,
    IngestConfig,
    InvalidRequestError,
    PlaneHint,
    ReachCapabilitySpec,
    SceneClient,
    TrackConfig,
)
from evidencescene.affordance import (
    CONTACT_MODES,
    GRASP_FRAME_CONVENTION,
    AffordanceAnalyzer,
    validate_contact_mode,
)
from evidencescene.spatial_relations import CalibratedCameraObservation, reconstruct_entity_geometry_from_rgbd
from evidencescene.volumetric import EntityMaskHint2D
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneService

from evidencescene.protocol.requests import ContactProposalParams


# --- Consolidated from test_v41_part_a_grasp_and_receptacles.py ---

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


def _render_frame(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    spheres: list[tuple[tuple[float, float, float], float, tuple[int, int, int]]] = (),
    hollow_cyls: list[tuple[tuple[float, float, float], float, float, float, tuple[int, int, int]]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 220.0,
    fy: float = 220.0,
    plane_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    # Floor plane z = plane_z
    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)

    # Axis-aligned boxes
    for (x0, x1, y0, y1, z0, z1), col in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col

    # Spheres (center, radius, color)
    for sc, rad, col in spheres:
        oc = ori - np.asarray(sc, dtype=np.float64)
        a = np.sum(dirs_w * dirs_w, axis=1)
        b = 2.0 * (dirs_w @ oc)
        c_v = float(np.dot(oc, oc) - rad * rad)
        disc = b * b - 4.0 * a * c_v
        ok = disc >= 0.0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        t_hit = np.where(ok, (-b - sq) / (2.0 * a), np.inf)
        hit = ok & (t_hit > 0.05) & (t_hit < t_best)
        t_best = np.where(hit, t_hit, t_best)
        rgb[hit] = col

    # Hollow upright open-top cylinders: (center_xy_base_z, outer_r, inner_r, height, color)
    for (hc_x, hc_y, hc_z0), r_out, r_in, h_cyl, col in hollow_cyls:
        z_top = hc_z0 + h_cyl
        # Top annular rim at z = z_top
        t_rim = np.where(dz < -1e-5, (z_top - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
        p_rim = ori[None, :] + dirs_w * np.where(np.isfinite(t_rim), t_rim, 0.0)[:, None]
        rr = np.hypot(p_rim[:, 0] - hc_x, p_rim[:, 1] - hc_y)
        hit_rim = np.isfinite(t_rim) & (t_rim > 0.05) & (t_rim < t_best) & (rr >= r_in) & (rr <= r_out)
        t_best = np.where(hit_rim, t_rim, t_best)
        rgb[hit_rim] = col
        # Outer cylindrical wall
        dx_d, dy_d = dirs_w[:, 0], dirs_w[:, 1]
        ox_c, oy_c = ori[0] - hc_x, ori[1] - hc_y
        aa = dx_d * dx_d + dy_d * dy_d
        bb = 2.0 * (dx_d * ox_c + dy_d * oy_c)
        cc = ox_c * ox_c + oy_c * oy_c - r_out * r_out
        disc = bb * bb - 4.0 * aa * cc
        ok_w = (aa > 1e-10) & (disc >= 0.0)
        sq_w = np.sqrt(np.where(ok_w, disc, 0.0))
        t_w = np.where(ok_w, (-bb - sq_w) / np.where(ok_w, 2.0 * aa, 1.0), np.inf)
        zw = ori[2] + t_w * dz
        hit_w = ok_w & (t_w > 0.05) & (t_w < t_best) & (zw >= hc_z0) & (zw <= z_top)
        t_best = np.where(hit_w, t_w, t_best)
        rgb[hit_w] = col

    depth = np.where(np.isfinite(t_best) & (t_best > 0.05) & (t_best < 4.0), t_best, np.nan).reshape(height, width).astype(np.float32)
    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        camera_convention="opencv",
        observation_ns=observation_ns,
        sensor_clock_id="sim",
    )


def test_p0_1_thin_edge_pinch_6dof_frame_and_jaw_width_overflow() -> None:
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("grasp_thin_and_wide")

    # 1. Thin fork (16 mm wide x 130 mm long x 12 mm tall) + 2. Wide solid block (140 x 140 x 60 mm)
    fork_box = ((-0.16, -0.03, -0.008, 0.008, 0.0, 0.012), (210, 185, 60))
    wide_box = ((0.06, 0.20, -0.07, 0.07, 0.0, 0.060), (195, 70, 55))
    f_l = _render_frame("cam_l", cam_pos=(-0.22, -0.35, 0.55), target=(0.02, 0.0, 0.02), boxes=[fork_box, wide_box])
    f_r = _render_frame("cam_r", cam_pos=(0.24, 0.32, 0.55), target=(0.02, 0.0, 0.02), boxes=[fork_box, wide_box])
    scene.writer.ingest_frames(
        [f_l, f_r],
        config=IngestConfig(stride=1, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )

    # Thin fork -> thin_edge_pinch with right-handed 6-DoF pose under plus_z_approach_plus_x_jaw
    res_fork = scene.queries.propose_contacts("fork", ContactProposalParams(seed_world_xyz_m=(-0.095, 0.0, 0.008), gripper_override=GripperSpec(
            max_jaw_width_m=0.080,
            finger_thickness_m=0.014,
            min_grasp_depth_m=0.008,
        )))
    assert_unverified_contact(res_fork)
    assert res_fork.ungraspable_exceeds_jaw_width is False
    assert res_fork.metrics["grasp_frame_convention"] == GRASP_FRAME_CONVENTION
    best = res_fork.best_candidate
    assert best is not None
    assert best["grasp_frame_convention"] == GRASP_FRAME_CONVENTION
    assert best["grasp_mode"] == "thin_edge_pinch"
    assert best["neighbor_clearance_decision"] == "clear"
    T = np.asarray(best["grasp_pose_4x4"], dtype=np.float64)
    assert T.shape == (4, 4)
    assert abs(float(np.linalg.det(T[:3, :3])) - 1.0) < 1e-4
    # +Z column is approach (0, 0, -1); +X jaw closing axis is perpendicular to fork's X-elongated axis (so |x_col[1]| > 0.8)
    assert abs(T[2, 2] - (-1.0)) < 1e-4
    assert abs(T[1, 0]) > 0.85

    # Wide solid block with explicit max_jaw_width_m=0.080 -> ungraspable_exceeds_jaw_width=True
    res_wide = scene.queries.propose_contacts("wide_block", ContactProposalParams(seed_world_xyz_m=(0.13, 0.0, 0.055), gripper_override=GripperSpec(
            max_jaw_width_m=0.080,
            finger_thickness_m=0.015,
        )))
    assert res_wide.status == "insufficient_grasp_geometry"
    assert res_wide.ungraspable_exceeds_jaw_width is True
    assert res_wide.reason == "ungraspable_exceeds_jaw_width"
    assert res_wide.candidates == ()

    # Tweak #1 backward compatibility: omitting max_jaw_width_m NEVER triggers ungraspable_exceeds_jaw_width
    res_wide_default = scene.queries.propose_contacts("wide_block", ContactProposalParams(seed_world_xyz_m=(0.13, 0.0, 0.055)))
    assert res_wide_default.ungraspable_exceeds_jaw_width is False


def test_p0_1_hollow_rim_narrow_jaw_neighbor_pruning_and_unchecked_fallback() -> None:
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("grasp_hollow_neighbor")

    # 16 cm diameter hollow bowl (outer r=0.080, inner r=0.068 -> 12 mm wall) +
    # 3D overhanging neighbor obstacle above +X rim (blocks pregrasp/shank in 3D ClearanceField!)
    bowl = ((0.0, 0.0, 0.0), 0.080, 0.068, 0.075, (220, 140, 40))
    overhang_bar = ((0.065, 0.125, -0.045, 0.045, 0.165, 0.195), (100, 110, 130))
    f_top = _render_frame("top", cam_pos=(0.0, -0.04, 0.62), target=(0.02, 0.0, 0.04), boxes=[overhang_bar], hollow_cyls=[bowl])
    f_side = _render_frame("side", cam_pos=(-0.30, -0.25, 0.52), target=(0.02, 0.0, 0.04), boxes=[overhang_bar], hollow_cyls=[bowl])
    scene.writer.ingest_frames(
        [f_top, f_side],
        config=IngestConfig(stride=1, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )

    # 16 cm bowl with max_jaw_width_m=0.080 MUST still yield rim_pinch (12 mm wall fits 80 mm jaw!)
    res = scene.queries.propose_contacts("large_bowl", ContactProposalParams(seed_world_xyz_m=(0.0, 0.0, 0.070), gripper_override=GripperSpec(
            max_jaw_width_m=0.080,
            finger_thickness_m=0.014,
            min_grasp_depth_m=0.014,
        )))
    assert_unverified_contact(res)
    assert res.ungraspable_exceeds_jaw_width is False
    best = res.best_candidate
    assert best is not None
    assert best["grasp_mode"] == "rim_pinch"
    assert best["neighbor_clearance_decision"] == "clear"
    # Selected rim grasp must stay away from the +X neighbor obstacle (x < 0.065)
    assert best["grasp_xyz_m"][0] < 0.065
    assert res.metrics["neighbor_clearance_checked"] is True

    # Flanking 3D clutter along +/-X next to a 4 cm target cube: ClearanceField MUST prune the colliding
    # X-closing jaw yaw (neighbor_blocked_count >= 1) and rotate the gripper to close cleanly along Y!
    scene_clutter = client.open_scene("grasp_clutter_yaw")
    target_cube = ((-0.020, 0.020, -0.020, 0.020, 0.0, 0.055), (210, 60, 50))
    flank_pos = ((0.036, 0.080, -0.035, 0.035, 0.0, 0.11), (90, 110, 140))
    flank_neg = ((-0.080, -0.036, -0.035, 0.035, 0.0, 0.11), (90, 110, 140))
    fc1 = _render_frame("c1", cam_pos=(0.0, -0.35, 0.55), target=(0.0, 0.0, 0.03), boxes=[target_cube, flank_pos, flank_neg])
    fc2 = _render_frame("c2", cam_pos=(0.0, 0.35, 0.55), target=(0.0, 0.0, 0.03), boxes=[target_cube, flank_pos, flank_neg])
    scene_clutter.writer.ingest_frames(
        [fc1, fc2],
        config=IngestConfig(stride=1, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    res_clutter = scene_clutter.queries.propose_contacts("cube", ContactProposalParams(seed_world_xyz_m=(0.0, 0.0, 0.050), gripper_override=GripperSpec(
            max_jaw_width_m=0.080,
            finger_thickness_m=0.015,
        )))
    assert_unverified_contact(res_clutter)
    assert res_clutter.metrics["neighbor_blocked_count"] >= 1
    assert res_clutter.best_candidate is not None
    T_cl = np.asarray(res_clutter.best_candidate["grasp_pose_4x4"], dtype=np.float64)
    assert abs(T_cl[1, 0]) > 0.85  # jaw-closing +X rotated to clear Y corridor!

    # Tweak #1: when enable_clearance_field=False, degrade cleanly to neighbor_clearance_decision="unchecked"
    scene_nocf = client.open_scene("grasp_no_cf")
    scene_nocf.writer.ingest_frames(
        [f_top, f_side],
        config=IngestConfig(stride=1, enable_clearance_field=False),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    res_nocf = scene_nocf.queries.propose_contacts("large_bowl", ContactProposalParams(seed_world_xyz_m=(0.0, 0.0, 0.070), gripper_override=GripperSpec(max_jaw_width_m=0.080)))
    assert_unverified_contact(res_nocf)
    assert res_nocf.best_candidate is not None
    assert res_nocf.best_candidate["neighbor_clearance_decision"] == "unchecked"
    assert res_nocf.best_candidate["neighbor_clearance_m"] is None


def test_p0_1_spherical_deep_wrap_on_fruit() -> None:
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("grasp_fruit")

    apple = ((0.0, 0.0, 0.032), 0.032, (215, 45, 40))
    f1 = _render_frame("c1", cam_pos=(-0.22, -0.28, 0.50), target=(0.0, 0.0, 0.03), spheres=[apple])
    f2 = _render_frame("c2", cam_pos=(0.24, 0.22, 0.50), target=(0.0, 0.0, 0.03), spheres=[apple])
    scene.writer.ingest_frames(
        [f1, f2],
        config=IngestConfig(stride=1, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )

    res = scene.queries.propose_contacts("apple", ContactProposalParams(seed_world_xyz_m=(0.0, 0.0, 0.055), gripper_override=GripperSpec(
            max_jaw_width_m=0.080,
            min_grasp_depth_m=0.018,
        )))
    assert_unverified_contact(res)
    best = res.best_candidate
    assert best is not None
    assert best["grasp_mode"] == "spherical_deep_wrap"
    # Deep equatorial wrap must sit well below top crown (0.064 m)
    assert best["grasp_xyz_m"][2] <= 0.044
    assert best["neighbor_clearance_decision"] == "clear"
    assert best["grasp_pose_4x4"] is not None



# --- Consolidated from test_v42_part_b_unmerge_grasp_z_and_stacking.py ---

def _v42_part_b_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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


def _render_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    spheres: list[tuple[tuple[float, float, float], float, tuple[int, int, int]]] = (),
    rings: list[tuple[tuple[float, float], float, float, float, float, tuple[int, int, int]]] = (),
    wedges: list[tuple[tuple[float, float, float, float], float, float, tuple[int, int, int]]] = (),
    width: int = 220,
    height: int = 180,
    fx: float = 260.0,
    fy: float = 260.0,
    plane_z: float = 0.0,
    mount: str = "head",
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    """Analytical calibrated raytracer supporting boxes, spheres, hollow rings, and steep triangular wedges."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v42_part_b_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)

    # Axis-aligned boxes
    for (x0, x1, y0, y1, z0, z1), col in boxes:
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

    # Solid spheres: ((cx, cy, cz), radius, rgb)
    for center, radius, col in spheres:
        oc = ori[None, :] - np.asarray(center, dtype=np.float64)[None, :]
        a = np.sum(dirs_w * dirs_w, axis=1)
        b = 2.0 * np.sum(oc * dirs_w, axis=1)
        c_val = np.sum(oc * oc, axis=1) - float(radius) ** 2
        disc = b * b - 4.0 * a * c_val
        valid_s = disc >= 0.0
        sqrt_d = np.sqrt(np.maximum(disc, 0.0))
        t_hit = (-b - sqrt_d) / (2.0 * a)
        hit = valid_s & (t_hit >= min_depth_m) & (t_hit < t_best)
        t_best = np.where(hit, t_hit, t_best)
        rgb[hit] = col

    # Hollow cylindrical bowls/cups: ((cx, cy), r_in, r_out, z_floor, z_rim, rgb)
    for (rcx, rcy), r_in, r_out, z_fl, z_rm, col in rings:
        # Approximate hollow bowl with top ring + outer/inner cylindrical walls + inner floor disk
        for z_top, r0, r1 in ((z_rm, r_in, r_out), (z_fl + 0.008, 0.0, r_out)):
            t_pl = np.where(dz < -1e-5, (z_top - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
            p_pl = ori[None, :] + t_pl[:, None] * dirs_w
            rr = np.hypot(p_pl[:, 0] - rcx, p_pl[:, 1] - rcy)
            hit = (t_pl >= min_depth_m) & (t_pl < t_best) & (rr >= r0) & (rr <= r1)
            t_best = np.where(hit, t_pl, t_best)
            rgb[hit] = col
        # Vertical cylinder shells (outer and inner wall)
        ox, oy = ori[0] - rcx, ori[1] - rcy
        a_xy = dirs_w[:, 0] ** 2 + dirs_w[:, 1] ** 2
        b_xy = 2.0 * (ox * dirs_w[:, 0] + oy * dirs_w[:, 1])
        for rad in (r_out, r_in):
            c_xy = ox * ox + oy * oy - rad * rad
            disc = b_xy * b_xy - 4.0 * a_xy * c_xy
            ok_c = (a_xy > 1e-9) & (disc >= 0.0)
            sq = np.sqrt(np.maximum(disc, 0.0))
            for sgn in (-1.0, 1.0):
                t_c = (-b_xy + sgn * sq) / np.where(a_xy > 1e-9, 2.0 * a_xy, 1.0)
                z_c = ori[2] + t_c * dirs_w[:, 2]
                hit = ok_c & (t_c >= min_depth_m) & (t_c < t_best) & (z_c >= z_fl) & (z_c <= z_rm)
                t_best = np.where(hit, t_c, t_best)
                rgb[hit] = col

    # Steep triangular-ridge wedges (for unstable slope testing): ((x0, x1, y0, y1), z_base, z_peak, rgb)
    for (wx0, wx1, wy0, wy1), z_base, z_peak, col in wedges:
        # Two sloped roof planes meeting at a razor-sharp central X ridge x_mid = 0.5*(wx0+wx1)
        x_mid = 0.5 * (wx0 + wx1)
        half_w = max(1e-4, 0.5 * (wx1 - wx0))
        slope = (z_peak - z_base) / half_w
        # Left slope: z = z_base + slope * (x - wx0) -> dz_ray*t - slope*dx_ray*t = z_base - ori_z + slope*(ori_x - wx0)
        denom_l = dirs_w[:, 2] - slope * dirs_w[:, 0]
        t_l = np.where(np.abs(denom_l) > 1e-6, (z_base - ori[2] + slope * (ori[0] - wx0)) / np.where(np.abs(denom_l) > 1e-6, denom_l, 1.0), np.inf)
        p_l = ori[None, :] + t_l[:, None] * dirs_w
        hit_l = (t_l >= min_depth_m) & (t_l < t_best) & (p_l[:, 0] >= wx0) & (p_l[:, 0] <= x_mid) & (p_l[:, 1] >= wy0) & (p_l[:, 1] <= wy1)
        t_best = np.where(hit_l, t_l, t_best)
        rgb[hit_l] = col
        # Right slope: z = z_peak - slope * (x - x_mid) -> dz_ray*t + slope*dx_ray*t = z_peak - ori_z - slope*(ori_x - x_mid)
        denom_r = dirs_w[:, 2] + slope * dirs_w[:, 0]
        t_r = np.where(np.abs(denom_r) > 1e-6, (z_peak - ori[2] - slope * (ori[0] - x_mid)) / np.where(np.abs(denom_r) > 1e-6, denom_r, 1.0), np.inf)
        p_r = ori[None, :] + t_r[:, None] * dirs_w
        hit_r = (t_r >= min_depth_m) & (t_r < t_best) & (p_r[:, 0] >= x_mid) & (p_r[:, 0] <= wx1) & (p_r[:, 1] >= wy0) & (p_r[:, 1] <= wy1)
        t_best = np.where(hit_r, t_r, t_best)
        rgb[hit_r] = col

    depth = np.where(
        np.isfinite(t_best) & (t_best >= min_depth_m) & (t_best <= max_depth_m),
        t_best,
        np.nan,
    ).reshape(height, width).astype(np.float32)

    return CalibratedRGBDFrame(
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


def _assert_explicit_grasp_z_fields(prop: dict, *, expected_top_z: float, tol_top: float = 0.010) -> None:
    assert prop["top_surface_z_m"] is not None, prop
    assert prop["pinch_z_m"] is not None, prop
    assert prop["grasp_depth_below_top_m"] is not None, prop
    assert abs(float(prop["pinch_z_m"]) - float(prop["grasp_xyz_m"][2])) < 1e-6, prop
    assert abs(float(prop["top_surface_z_m"]) - expected_top_z) <= tol_top, (prop, expected_top_z)
    expected_depth = float(prop["top_surface_z_m"]) - float(prop["pinch_z_m"])
    assert float(prop["grasp_depth_below_top_m"]) >= 0.0, prop
    assert abs(float(prop["grasp_depth_below_top_m"]) - expected_depth) <= 1e-5, prop


def test_v42_p0_2_explicit_grasp_z_fields_across_modes() -> None:
    """P0-2a: Verify top_surface_z_m, pinch_z_m, and grasp_depth_below_top_m across all grasp modes."""
    svc = SceneService()
    client = SceneClient.in_process(svc)

    # 1. Solid body top-down (6.0 cm tall block) + thin utensil (1.6 cm tall) + sphere (6.4 cm dia) + hollow bowl (6.5 cm rim)
    scene = client.open_scene("grasp_z_modes")
    solid_box = ((-0.18, -0.13, -0.025, 0.025, 0.0, 0.060), (45, 195, 75))
    thin_fork = ((-0.03, 0.11, -0.011, 0.011, 0.0, 0.016), (205, 185, 50))
    apple_sphere = ((0.0, 0.14, 0.032), 0.032, (220, 45, 45))
    bowl_ring = ((0.18, 0.0), 0.044, 0.058, 0.0, 0.065, (65, 130, 215))

    f_top = _render_scene(
        "overhead",
        cam_pos=(0.0, -0.10, 0.65),
        target=(0.0, 0.04, 0.02),
        boxes=[solid_box, thin_fork],
        spheres=[apple_sphere],
        rings=[bowl_ring],
        width=280,
        height=220,
        fx=320.0,
        fy=320.0,
        observation_ns=10_000_000,
    )
    f_ob = _render_scene(
        "front",
        cam_pos=(0.0, -0.45, 0.38),
        target=(0.0, 0.04, 0.02),
        boxes=[solid_box, thin_fork],
        spheres=[apple_sphere],
        rings=[bowl_ring],
        width=280,
        height=220,
        fx=320.0,
        fy=320.0,
        observation_ns=10_000_000,
    )
    scene.writer.ingest_frames(
        [f_top, f_ob],
        config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )

    # Check solid body top-down (propose_contacts AND embedded grasp_geometry)
    aff_solid = scene.queries.propose_contacts("solid_blk", ContactProposalParams(seed_world_xyz_m=(-0.155, 0.0, 0.055), gripper_override=GripperSpec(max_jaw_width_m=0.085), include_grasp_geometry=True))
    assert_unverified_contact(aff_solid)
    assert aff_solid.best_candidate is not None
    _assert_explicit_grasp_z_fields(aff_solid.best_candidate, expected_top_z=0.060)
    assert float(aff_solid.best_candidate["grasp_depth_below_top_m"]) >= 0.014
    for pr in aff_solid.candidates:
        _assert_explicit_grasp_z_fields(pr, expected_top_z=0.060)

    gg_solid = aff_solid.grasp_geometry
    assert gg_solid is not None and gg_solid["status"] == "ready", gg_solid
    _assert_explicit_grasp_z_fields(gg_solid, expected_top_z=0.060)

    # Check thin-edge pinch
    aff_thin = scene.queries.propose_contacts("thin_utensil", ContactProposalParams(seed_world_xyz_m=(0.04, 0.0, 0.014), gripper_override=GripperSpec(max_jaw_width_m=0.085)))
    assert_unverified_contact(aff_thin)
    assert aff_thin.best_candidate is not None
    assert aff_thin.best_candidate["grasp_mode"] == "thin_edge_pinch", aff_thin.best_candidate
    _assert_explicit_grasp_z_fields(aff_thin.best_candidate, expected_top_z=0.016, tol_top=0.006)
    assert float(aff_thin.best_candidate["grasp_depth_below_top_m"]) > 0.001

    # Check spherical deep wrap
    aff_sph = scene.queries.propose_contacts("apple", ContactProposalParams(seed_world_xyz_m=(0.0, 0.14, 0.055), gripper_override=GripperSpec(max_jaw_width_m=0.085)))
    assert_unverified_contact(aff_sph)
    assert aff_sph.best_candidate is not None
    assert aff_sph.best_candidate["grasp_mode"] == "spherical_deep_wrap", aff_sph.best_candidate
    _assert_explicit_grasp_z_fields(aff_sph.best_candidate, expected_top_z=0.064, tol_top=0.010)
    assert float(aff_sph.best_candidate["grasp_depth_below_top_m"]) >= 0.018

    # Check hollow rim pinch
    aff_bowl = scene.queries.propose_contacts("bowl", ContactProposalParams(seed_world_xyz_m=(0.18, 0.0, 0.055), gripper_override=GripperSpec(max_jaw_width_m=0.085)))
    assert_unverified_contact(aff_bowl)
    assert aff_bowl.best_candidate is not None
    assert aff_bowl.best_candidate["grasp_mode"] == "rim_pinch", aff_bowl.best_candidate
    _assert_explicit_grasp_z_fields(aff_bowl.best_candidate, expected_top_z=0.065, tol_top=0.008)
    assert float(aff_bowl.best_candidate["grasp_depth_below_top_m"]) >= 0.012



# --- Consolidated from test_v43_parallax_reach_and_mask_receptacle.py ---

def _v43_parallax_reach_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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


def _render_v43_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    rot_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], float, tuple[int, int, int], str]] = (),
    cylinders: list[
        tuple[tuple[float, float, float], tuple[float, float, float], float, float, tuple[int, int, int], str]
    ] = (),
    width: int = 240,
    height: int = 190,
    fx: float = 280.0,
    fy: float = 280.0,
    plane_z: float = 0.0,
    mount: str = "head",
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated raytracer supporting AABBs, yaw-rotated boxes, and tilted cylinders with per-tag masks.

    - ``boxes``: ``((x0, x1, y0, y1, z0, z1), rgb, tag)``
    - ``rot_boxes``: ``((cx, cy, z0), (lx, ly, lz), yaw_rad, rgb, tag)``
    - ``cylinders``: ``(base_xyz, axis_xyz_unit, radius_m, length_m, rgb, tag)``
    """
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v43_parallax_reach_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (178, 180, 184), dtype=np.uint8)
    tag_ids = np.full(len(dirs_w), -1, dtype=np.int32)
    tag_names: list[str] = []
    tag_to_id: dict[str, int] = {}

    def _tid(tag: str) -> int:
        if tag not in tag_to_id:
            tag_to_id[tag] = len(tag_names)
            tag_names.append(tag)
        return tag_to_id[tag]

    # Axis-aligned boxes
    for (x0, x1, y0, y1, z0, z1), col, tag in boxes:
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
        tag_ids[hit] = _tid(tag)

    # Yaw-rotated solid boxes
    for (bx, by, bz0), (lx, ly, lz), yaw, col, tag in rot_boxes:
        ca, sa = math.cos(-yaw), math.sin(-yaw)
        R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        o_loc = R @ (ori - np.array([bx, by, bz0], dtype=np.float64))
        d_loc = dirs_w @ R.T
        inv_d = np.where(np.abs(d_loc) > 1e-9, 1.0 / np.where(np.abs(d_loc) > 1e-9, d_loc, 1.0), np.inf)
        bmin = np.array([-0.5 * lx, -0.5 * ly, 0.0], dtype=np.float64)
        bmax = np.array([0.5 * lx, 0.5 * ly, lz], dtype=np.float64)
        t1 = (bmin - o_loc) * inv_d
        t2 = (bmax - o_loc) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    # Arbitrary-axis finite cylinders (base_xyz, unit axis, radius, length)
    for base_xyz, axis_xyz, rad, length, col, tag in cylinders:
        u = np.asarray(axis_xyz, dtype=np.float64)
        u /= max(1e-9, float(np.linalg.norm(u)))
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(u[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e1 = np.cross(ref, u)
        e1 /= max(1e-9, float(np.linalg.norm(e1)))
        e2 = np.cross(u, e1)
        R_c = np.vstack([e1, e2, u])  # world -> cyl local (z along axis, 0..length)
        o_l = R_c @ (ori - np.asarray(base_xyz, dtype=np.float64))
        d_l = dirs_w @ R_c.T

        # Side wall: (ox + t dx)^2 + (oy + t dy)^2 = rad^2, 0 <= oz + t dz <= length
        a = d_l[:, 0] ** 2 + d_l[:, 1] ** 2
        b = 2.0 * (o_l[0] * d_l[:, 0] + o_l[1] * d_l[:, 1])
        c = o_l[0] ** 2 + o_l[1] ** 2 - rad * rad
        disc = b * b - 4.0 * a * c
        valid = (a > 1e-10) & (disc >= 0.0)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_side = np.full(len(dirs_w), np.inf, dtype=np.float64)
        for sign in (-1.0, 1.0):
            tc = np.where(valid, (-b + sign * sq) / np.where(valid, 2.0 * a, 1.0), np.inf)
            zc = o_l[2] + tc * d_l[:, 2]
            ok = valid & (tc >= min_depth_m) & (zc >= 0.0) & (zc <= length)
            t_side = np.where(ok & (tc < t_side), tc, t_side)

        # Top & bottom end caps
        t_cap = np.full(len(dirs_w), np.inf, dtype=np.float64)
        for z_end in (length, 0.0):
            ok_z = np.abs(d_l[:, 2]) > 1e-8
            tc = np.where(ok_z, (z_end - o_l[2]) / np.where(ok_z, d_l[:, 2], 1.0), np.inf)
            px = o_l[0] + tc * d_l[:, 0]
            py = o_l[1] + tc * d_l[:, 1]
            ok = ok_z & (tc >= min_depth_m) & ((px * px + py * py) <= rad * rad + 1e-9)
            t_cap = np.where(ok & (tc < t_cap), tc, t_cap)

        t_cyl = np.minimum(t_side, t_cap)
        hit = (t_cyl >= min_depth_m) & (t_cyl < t_best)
        t_best = np.where(hit, t_cyl, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    depth_m = np.where(np.isfinite(t_best) & (t_best <= max_depth_m), t_best, 0.0).reshape(height, width).astype(np.float32)
    rgb_img = rgb.reshape(height, width, 3)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb_img,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        mount=mount,
        observation_ns=observation_ns,
    )
    return frame, masks


def test_v43_p0_1_tall_standing_vertical_cylinder_parallax_correction() -> None:
    """Single-side oblique tall vertical bottle/cylinder gets parallax-corrected base contact & centered grasp."""
    true_xy = (0.30, 0.00)
    frame, _ = _render_v43_scene(
        "front_oblique",
        cam_pos=(0.30, -0.52, 0.23),
        target=(0.30, 0.00, 0.08),
        boxes=[((-0.40, 1.00, 0.65, 0.70, 0.0, 0.70), (200, 200, 205), "back_wall")],
        cylinders=[
            ((true_xy[0], true_xy[1], 0.0), (0.0, 0.0, 1.0), 0.032, 0.16, (45, 165, 95), "bottle"),
        ],
    )
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("v43_p01_vert")
    try:
        scene.writer.ingest_frames(
            [frame],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        states = scene.queries.entities().entity_states_3d
        assert len(states) >= 1
        # Select the bottle entity (near x=0.30, y=0.00; exclude distant back wall)
        eid = min(
            states.keys(),
            key=lambda k: math.hypot(
                states[k]["obb"]["center_xyz_m"][0] - true_xy[0],
                states[k]["obb"]["center_xyz_m"][1] - true_xy[1],
            ),
        )
        st = states[eid]
        assert st["parallax_corrected"] is True
        assert st["base_contact_xy_m"] is not None
        assert st["standing_axis_xyz"] is not None
        assert math.hypot(st["base_contact_xy_m"][0] - true_xy[0], st["base_contact_xy_m"][1] - true_xy[1]) <= 0.012
        assert st["standing_axis_xyz"][2] >= 0.98

        aff_on = scene.queries.propose_contacts(eid, ContactProposalParams(include_grasp_geometry=True))
        assert_unverified_contact(aff_on)
        bp_on = aff_on.best_candidate
        assert bp_on is not None
        assert bp_on["parallax_corrected"] is True
        assert bp_on["base_contact_xy_m"] is not None
        assert bp_on["standing_axis_xyz"] is not None
        err_on = math.hypot(bp_on["grasp_xyz_m"][0] - true_xy[0], bp_on["grasp_xyz_m"][1] - true_xy[1])
        assert err_on <= 0.012, f"Parallax-corrected grasp should be centered, got {bp_on['grasp_xyz_m']} (err={err_on:.4f})"
        # 4x4 poses stay strictly aligned with parallax-corrected grasp/pregrasp XYZ
        g_pose = bp_on["grasp_pose_4x4"]
        p_pose = bp_on["pregrasp_pose_4x4"]
        assert abs(g_pose[0][3] - bp_on["grasp_xyz_m"][0]) < 1e-4
        assert abs(g_pose[1][3] - bp_on["grasp_xyz_m"][1]) < 1e-4
        assert abs(p_pose[0][3] - bp_on["pregrasp_xyz_m"][0]) < 1e-4
        assert abs(p_pose[1][3] - bp_on["pregrasp_xyz_m"][1]) < 1e-4

        gg_on = aff_on.grasp_geometry
        assert gg_on is not None and gg_on["status"] == "ready"
        assert gg_on["parallax_corrected"] is True
        assert math.hypot(gg_on["grasp_xyz_m"][0] - true_xy[0], gg_on["grasp_xyz_m"][1] - true_xy[1]) <= 0.012

        # Internal ablation: parallax_correction=False on AffordanceAnalyzer disables shift
        aff_off = svc._scenes[scene.scene_id].affordance.query_entity_affordances(eid, parallax_correction=False)
        assert aff_off.decision == "ready"
        assert aff_off.best_proposal is not None
        assert aff_off.best_proposal.parallax_corrected is False
        err_off = math.hypot(
            aff_off.best_proposal.grasp_xyz_m[0] - true_xy[0],
            aff_off.best_proposal.grasp_xyz_m[1] - true_xy[1],
        )
        assert err_on < err_off, f"Expected parallax correction ({err_on:.4f}) to beat raw ({err_off:.4f})"
    finally:
        client.close()


def test_v43_p0_1_leaning_shaft_and_thin_carton_no_overshoot() -> None:
    """Leaning shaft tracks centerline evaluated AT pinch_z_m; thin rectangular carton never overshoots."""
    # Part A: 16 cm cylinder leaning 18 deg toward +x (base at x=0.30, top at x=0.352)
    tilt_rad = math.radians(18.0)
    axis_lean = (math.sin(tilt_rad), 0.0, math.cos(tilt_rad))
    slope_x = math.tan(tilt_rad)
    base_xy = (0.30, 0.00)
    f_lean, _ = _render_v43_scene(
        "oblique_lean",
        cam_pos=(0.32, -0.50, 0.34),
        target=(0.32, 0.00, 0.08),
        cylinders=[
            ((base_xy[0], base_xy[1], 0.0), axis_lean, 0.025, 0.165, (205, 85, 55), "leaning_bottle"),
        ],
    )
    client_lean = SceneClient.in_process(SceneService())
    scene_lean = client_lean.open_scene("v43_p01_lean")
    try:
        scene_lean.writer.ingest_frames(
            [f_lean],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        states = scene_lean.queries.entities().entity_states_3d
        eid = next(iter(states.keys()))
        st = states[eid]
        assert st["parallax_corrected"] is True
        assert math.hypot(st["base_contact_xy_m"][0] - base_xy[0], st["base_contact_xy_m"][1] - base_xy[1]) <= 0.015
        assert st["standing_axis_xyz"][0] >= 0.20, f"Expected +x lean axis, got {st['standing_axis_xyz']}"

        aff = scene_lean.queries.propose_contacts(eid, ContactProposalParams(gripper_override=GripperSpec(min_grasp_depth_m=0.055)))
        assert_unverified_contact(aff)
        bp = aff.best_candidate
        assert bp is not None
        assert bp["parallax_corrected"] is True
        pinch_z = float(bp["pinch_z_m"])
        expected_x_at_pinch = base_xy[0] + pinch_z * slope_x
        top_x_approx = base_xy[0] + 0.155 * slope_x
        err_shaft = abs(bp["grasp_xyz_m"][0] - expected_x_at_pinch)
        assert err_shaft <= 0.012, (
            f"Grasp X {bp['grasp_xyz_m'][0]:.4f} should match leaning shaft at pinch_z={pinch_z:.3f} "
            f"({expected_x_at_pinch:.4f}), not raw top ({top_x_approx:.4f})"
        )
        assert abs(bp["grasp_xyz_m"][1] - base_xy[1]) <= 0.012
    finally:
        client_lean.close()

    # Part B: Thin 3 cm x 14 cm standing rectangular carton viewed from elevated oblique camera facing wide side
    carton_xy = (0.30, 0.00)
    f_carton, _ = _render_v43_scene(
        "oblique_carton",
        cam_pos=(0.30, -0.46, 0.44),
        target=(0.30, 0.00, 0.07),
        boxes=[
            ((0.23, 0.37, -0.015, 0.015, 0.0, 0.15), (220, 175, 60), "thin_carton"),
        ],
    )
    client_carton = SceneClient.in_process(SceneService())
    scene_carton = client_carton.open_scene("v43_p01_carton")
    try:
        scene_carton.writer.ingest_frames(
            [f_carton],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        states_c = scene_carton.queries.entities().entity_states_3d
        cid = next(iter(states_c.keys()))
        st_c = states_c[cid]
        assert abs(st_c["base_contact_xy_m"][1] - carton_xy[1]) <= 0.009, (
            f"Thin carton base_contact_xy_m overshot: {st_c['base_contact_xy_m']}"
        )
        aff_c = scene_carton.queries.propose_contacts(cid)
        assert_unverified_contact(aff_c)
        bp_c = aff_c.best_candidate
        assert bp_c is not None
        assert abs(bp_c["grasp_xyz_m"][1] - carton_xy[1]) <= 0.009, (
            f"Thin carton grasp overshot Y: {bp_c['grasp_xyz_m']}"
        )
    finally:
        client_carton.close()



# --- Consolidated from test_v44_slot_tier_rgb_ray_plane_and_stability.py ---

def _v44_slot_tier_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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


def _v44_slot_tier_render_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    width: int = 240,
    height: int = 190,
    fx: float = 280.0,
    fy: float = 280.0,
    plane_z: float = 0.0,
    mount: str = "head",
    zero_depth: bool = False,
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated pinhole raytracer returning (CalibratedRGBDFrame, {tag: bool_mask_hw})."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v44_slot_tier_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (178, 180, 184), dtype=np.uint8)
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
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    if zero_depth:
        depth_m = np.zeros((height, width), dtype=np.float32)
    else:
        depth_m = np.where(np.isfinite(t_best) & (t_best <= max_depth_m), t_best, 0.0).reshape(height, width).astype(np.float32)
    rgb_img = rgb.reshape(height, width, 3)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb_img,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        mount=mount,
        observation_ns=observation_ns,
    )
    return frame, masks


def test_v44_es_2j2_reach_aware_6dof_grasp_proximal_tilted_and_unreachable() -> None:
    """es-2j2: Reach-aware proximal level grasp, table-safe tilted 6-DoF cone, and fail-closed unreachable."""
    # (a) 1.1 cm-thin radially oriented utensil centered at r=0.46 m, proximal end inside r_vertical_max_m=0.42 m
    fork_prox = ((0.390, 0.530, -0.008, 0.008, 0.0, 0.011), (195, 198, 205), "fork_prox")
    f_a, _ = _v44_slot_tier_render_scene(
        "cam_a",
        cam_pos=(0.45, -0.22, 0.62),
        target=(0.46, 0.0, 0.005),
        boxes=[fork_prox],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=1_000_000,
    )

    # (b) 1.1 cm-thin radially oriented utensil strictly beyond r_vertical_max_m=0.42 m (x in [0.435, 0.545])
    fork_tilt = ((0.435, 0.545, -0.008, 0.008, 0.0, 0.011), (195, 198, 205), "fork_tilt")
    f_b, _ = _v44_slot_tier_render_scene(
        "cam_b",
        cam_pos=(0.48, -0.22, 0.62),
        target=(0.49, 0.0, 0.005),
        boxes=[fork_tilt],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=2_000_000,
    )

    # (c) Compact 6 cm cube at r=0.47 m (needs >= 5 cm inward wrist pullback via tilted 6-DoF approach)
    cube_far = ((0.440, 0.500, -0.030, 0.030, 0.0, 0.060), (215, 70, 55), "cube_far")
    f_c, _ = _v44_slot_tier_render_scene(
        "cam_c",
        cam_pos=(0.46, -0.26, 0.66),
        target=(0.47, 0.0, 0.030),
        boxes=[cube_far],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=3_000_000,
    )

    # (d) Far cube at r=0.65 m (strictly beyond max tilted reach 0.42 + 0.125*sin(0.55) ≈ 0.485 m)
    cube_unreach = ((0.620, 0.680, -0.030, 0.030, 0.0, 0.060), (70, 175, 95), "cube_unreach")
    f_d, _ = _v44_slot_tier_render_scene(
        "cam_d",
        cam_pos=(0.64, -0.26, 0.66),
        target=(0.65, 0.0, 0.030),
        boxes=[cube_unreach],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=4_000_000,
    )

    # (e) Tangentially oriented 1.1 cm-thin utensil at r=0.47 m: tilting along narrow axis WOULD smash open finger into table!
    fork_tang = ((0.462, 0.478, -0.070, 0.070, 0.0, 0.011), (195, 198, 205), "fork_tang")
    f_e, _ = _v44_slot_tier_render_scene(
        "cam_e",
        cam_pos=(0.46, -0.22, 0.62),
        target=(0.47, 0.0, 0.005),
        boxes=[fork_tang],
        width=260,
        height=200,
        fx=320.0,
        fy=320.0,
        observation_ns=5_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Proximal zero-tilt level grasp inside r_vertical_max_m
        sc_a = client.open_scene("v44_2j2_prox")
        sc_a.writer.ingest_frames(
            [f_a],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_a = sc_a.queries.propose_contacts("fork_prox", ContactProposalParams(seed_world_xyz_m=(0.46, 0.0, 0.006), gripper_override=GripperSpec(max_jaw_width_m=0.080, open_jaw_span_m=0.060, wrist_to_tcp_m=0.125), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.42,
                max_approach_tilt_rad=0.55,
                open_jaw_span_m=0.060,
                wrist_to_tcp_m=0.125,
            ), support_plane_z_m=0.0))
        assert_unverified_contact(aff_a)
        p_a = aff_a.candidates[0]
        assert p_a["reach_mode"] == "vertical_proximal", p_a
        assert math.hypot(p_a["grasp_xyz_m"][0], p_a["grasp_xyz_m"][1]) <= 0.42 + 1e-4
        assert abs(p_a["approach_axis_xyz"][2] + 1.0) <= 1e-3
        assert p_a["support_clearance_m"] is not None and p_a["support_clearance_m"] >= 0.0015
        T_a = np.asarray(p_a["grasp_pose_4x4"], dtype=np.float64)
        assert abs(float(np.linalg.det(T_a[:3, :3])) - 1.0) <= 1e-3

        # (b) Tilted 6-DoF approach on 1.1 cm utensil beyond r_vertical_max_m: jaw orthogonal to radial tilt!
        sc_b = client.open_scene("v44_2j2_thin_tilt")
        sc_b.writer.ingest_frames(
            [f_b],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_b = sc_b.queries.propose_contacts("fork_tilt", ContactProposalParams(seed_world_xyz_m=(0.49, 0.0, 0.006), gripper_override=GripperSpec(max_jaw_width_m=0.080, open_jaw_span_m=0.060, wrist_to_tcp_m=0.125), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.42,
                max_approach_tilt_rad=0.60,
                open_jaw_span_m=0.060,
                wrist_to_tcp_m=0.125,
            ), support_plane_z_m=0.0))
        assert_unverified_contact(aff_b)
        p_b = aff_b.candidates[0]
        assert p_b["reach_mode"] == "tilted_approach", p_b
        T_b = np.asarray(p_b["grasp_pose_4x4"], dtype=np.float64)
        assert abs(float(np.linalg.det(T_b[:3, :3])) - 1.0) <= 1e-3
        # Jaw axis (+X column) must stay level (Z component ~0) so neither finger smashes the table!
        assert abs(float(T_b[2, 0])) <= 0.05, f"Expected level jaw axis orthogonal to tilt, got X_z={T_b[2, 0]}"
        assert p_b["support_clearance_m"] is not None and p_b["support_clearance_m"] >= 0.0015
        assert p_b["grasp_xyz_m"][2] <= 0.0115
        g_b = np.asarray(p_b["grasp_xyz_m"], dtype=np.float64)
        z_b = np.asarray(p_b["approach_axis_xyz"], dtype=np.float64)
        wrist_b = g_b - 0.125 * z_b
        assert math.hypot(float(wrist_b[0]), float(wrist_b[1])) <= 0.42 + 1e-3

        # (c) Compact 6 cm cube at r=0.47 m: tilted 6-DoF pulls wrist inward >= 4 cm into r <= 0.42 m
        sc_c = client.open_scene("v44_2j2_cube_tilt")
        sc_c.writer.ingest_frames(
            [f_c],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_c = sc_c.queries.propose_contacts("cube_far", ContactProposalParams(seed_world_xyz_m=(0.47, 0.0, 0.030), gripper_override=GripperSpec(max_jaw_width_m=0.085, open_jaw_span_m=0.075, wrist_to_tcp_m=0.125), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.42,
                max_approach_tilt_rad=0.55,
                open_jaw_span_m=0.075,
                wrist_to_tcp_m=0.125,
            ), support_plane_z_m=0.0))
        assert_unverified_contact(aff_c)
        p_c = aff_c.candidates[0]
        assert p_c["reach_mode"] == "tilted_approach", p_c
        T_c = np.asarray(p_c["grasp_pose_4x4"], dtype=np.float64)
        assert abs(float(np.linalg.det(T_c[:3, :3])) - 1.0) <= 1e-3
        g_c = np.asarray(p_c["grasp_xyz_m"], dtype=np.float64)
        z_c = np.asarray(p_c["approach_axis_xyz"], dtype=np.float64)
        wrist_c = g_c - 0.125 * z_c
        r_g_c = math.hypot(float(g_c[0]), float(g_c[1]))
        r_w_c = math.hypot(float(wrist_c[0]), float(wrist_c[1]))
        assert r_g_c - r_w_c >= 0.040, f"Expected >= 4 cm inward wrist pullback, got {r_g_c - r_w_c:.4f} m"
        assert r_w_c <= 0.42 + 1e-3
        assert p_c["support_clearance_m"] is not None and p_c["support_clearance_m"] >= 0.015

        # (d) Far target at r=0.65 m -> coarse reach annotates `outside_coarse_reach` without censoring pure-geometry Top-K
        sc_d = client.open_scene("v44_2j2_unreach")
        sc_d.writer.ingest_frames(
            [f_d],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_d = sc_d.queries.propose_contacts("cube_unreach", ContactProposalParams(seed_world_xyz_m=(0.65, 0.0, 0.030), gripper_override=GripperSpec(max_jaw_width_m=0.085, wrist_to_tcp_m=0.125), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.42,
                max_approach_tilt_rad=0.55,
                wrist_to_tcp_m=0.125,
            ), include_grasp_geometry=True, support_plane_z_m=0.0))
        assert_unverified_contact(aff_d)
        assert len(aff_d.candidates) >= 1
        assert all(c["reach_mode"] == "outside_coarse_reach" for c in aff_d.candidates), aff_d.candidates
        assert aff_d.metrics.get("filtered_out_by_reach_count") == 0
        gg_d = aff_d.grasp_geometry
        assert gg_d is not None and gg_d["status"] == "ready", gg_d
        assert gg_d["reach_mode"] == "outside_coarse_reach"
        assert gg_d["metrics"].get("within_coarse_reach_envelope") is False

        # (e) Tangentially oriented 1.1 cm utensil at r=0.47 m: table-smashing tilts stay excluded, vertical pure-geometry stays annotated
        sc_e = client.open_scene("v44_2j2_tang_unreach")
        sc_e.writer.ingest_frames(
            [f_e],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_e = sc_e.queries.propose_contacts("fork_tang", ContactProposalParams(seed_world_xyz_m=(0.47, 0.0, 0.006), gripper_override=GripperSpec(max_jaw_width_m=0.080, open_jaw_span_m=0.075, wrist_to_tcp_m=0.125), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.42,
                max_approach_tilt_rad=0.55,
                open_jaw_span_m=0.075,
                wrist_to_tcp_m=0.125,
            ), support_plane_z_m=0.0))
        assert_unverified_contact(aff_e)
        assert len(aff_e.candidates) >= 1
        assert all(c["reach_mode"] == "outside_coarse_reach" for c in aff_e.candidates), aff_e.candidates
        assert all(float(c["support_clearance_m"]) >= 0.0 for c in aff_e.candidates), aff_e.candidates
    finally:
        client.close()


def test_v441_ephemeral_cursor_affordance_skew_and_unreachable_precedence() -> None:
    """v4.4.1 hardening: no OBB-vs-depth skew when at_cursor=None after ephemeral track_step_fast, and unreachable > jaw-overflow when item fits jaw."""
    # Exact SIRA live sequence: 4 cm cube at x=0.55 -> track_step_fast(retain_frames=False) shifts cube to x=0.57, y=0.01
    box_t0 = ((0.53, 0.57, -0.02, 0.02, 0.0, 0.04), (210, 65, 50), "obj_0")
    box_t1 = ((0.55, 0.59, -0.01, 0.03, 0.0, 0.04), (210, 65, 50), "obj_0")
    oversized = ((0.20, 0.32, -0.06, 0.06, 0.0, 0.06), (60, 140, 210), "wide_box")

    f1, _ = _v44_slot_tier_render_scene("cam", cam_pos=(0.56, -0.24, 0.65), target=(0.56, 0.0, 0.02), boxes=[box_t0], observation_ns=1_000_000)
    f2, _ = _v44_slot_tier_render_scene("cam", cam_pos=(0.56, -0.24, 0.65), target=(0.56, 0.0, 0.02), boxes=[box_t1], observation_ns=2_000_000)
    f_wide, _ = _v44_slot_tier_render_scene("cam", cam_pos=(0.26, -0.24, 0.65), target=(0.26, 0.0, 0.03), boxes=[oversized], observation_ns=3_000_000)

    client = SceneClient.in_process(SceneService())
    try:
        scene = client.open_scene("v441_ephem_skew")
        r1 = scene.writer.ingest_frames(
            [f1],
            config=IngestConfig(enable_entity_graph=True, enable_tracking=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        full_cur = r1.cursor
        eids = list(scene.queries.entities().entity_states_3d.keys())
        assert len(eids) >= 1
        eid = eids[0]

        tf = scene.writer.track_step(
            [f2],
            config=TrackConfig(fast=True, observation_ns=2_000_000, retain_frames=False),
        )
        assert tf.cursor_kind == "ephemeral_substep" and tf.pinnable is False

        # 1. at_cursor=None (latest head is ephemeral!) -> steps back consistently to full_cur (NO OBB-vs-depth skew!)
        aff_default = scene.queries.propose_contacts(eid, ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.08), include_grasp_geometry=True))
        assert aff_default.status == "ready", aff_default
        assert aff_default.cursor.revision == full_cur.revision
        assert aff_default.metrics.get("resolved_from_ephemeral_cursor") is True

        # 2. Same call with tight coarse vertical envelope (r_vertical_max_m=0.12, max_approach_tilt_rad=0.0) retains pure-geometry Top-K (NEVER unreachable or insufficient_grasp_geometry!)
        aff_unr = scene.queries.propose_contacts(eid, ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.08), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.12,
                max_approach_tilt_rad=0.0,
            )))
        assert aff_unr.status == "ready", aff_unr
        assert len(aff_unr.candidates) >= 1
        assert all(c["reach_mode"] == "outside_coarse_reach" for c in aff_unr.candidates), aff_unr.candidates
        assert aff_unr.metrics.get("resolved_from_ephemeral_cursor") is True

        # 3. Embedded grasp_geometry with at_cursor=None also steps back consistently to full_cur
        gg_default = aff_default.grasp_geometry
        assert gg_default is not None and gg_default["status"] == "ready", gg_default
        assert gg_default["cursor"]["revision"] == full_cur.revision
        assert gg_default["metrics"].get("resolved_from_ephemeral_cursor") is True

        # 4. True oversized 12 cm box with max_jaw_width_m=0.08 STILL honestly reports insufficient_grasp_geometry!
        sc_w = client.open_scene("v441_oversized")
        sc_w.writer.ingest_frames(
            [f_wide],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_w = sc_w.queries.propose_contacts("wide_box", ContactProposalParams(seed_world_xyz_m=(0.26, 0.0, 0.03), gripper_override=GripperSpec(max_jaw_width_m=0.08), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.12,
                max_approach_tilt_rad=0.0,
            ), support_plane_z_m=0.0))
        assert aff_w.status == "insufficient_grasp_geometry", aff_w
        assert aff_w.ungraspable_exceeds_jaw_width is True
    finally:
        client.close()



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
        # 1. Wide 25 cm hollow bowl with base_xy_m=(0, 0) + open_jaw_span_m=0.095 -> ready + rim_pinch!
        sc_b = client.open_scene("es_s9w_wide_bowl")
        sc_b.writer.ingest_frames(
            [f_b1, f_b2],
            config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff = sc_b.queries.propose_contacts("wide_bowl", ContactProposalParams(seed_world_xyz_m=(bowl_cx, bowl_cy, 0.075), gripper_override=GripperSpec(max_jaw_width_m=0.095, open_jaw_span_m=0.095), reach_override=ReachCapabilitySpec(base_xy_m=(0.0, 0.0), r_vertical_max_m=0.45, open_jaw_span_m=0.095), support_plane_z_m=0.0))
        assert_unverified_contact(aff)
        assert aff.ungraspable_exceeds_jaw_width is False
        best = aff.candidates[0]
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
        aff_oj = sc_b.queries.propose_contacts("wide_bowl", ContactProposalParams(seed_world_xyz_m=(bowl_cx, bowl_cy, 0.075), gripper_override=GripperSpec(open_jaw_span_m=0.095), support_plane_z_m=0.0))
        assert_unverified_contact(aff_oj)
        assert aff_oj.candidates[0]["grasp_mode"] == "rim_pinch"

        # 3. Solid wide block (25 cm x 20 cm x 14.5 cm, NO concave rim) -> MUST fail closed!
        sc_s = client.open_scene("es_s9w_solid_block")
        sc_s.writer.ingest_frames(
            [f_s1, f_s2],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_s = sc_s.queries.propose_contacts("solid_block", ContactProposalParams(seed_world_xyz_m=(bowl_cx, bowl_cy, 0.075), gripper_override=GripperSpec(max_jaw_width_m=0.095, open_jaw_span_m=0.095), support_plane_z_m=0.0))
        assert aff_s.status == "insufficient_grasp_geometry", aff_s
        assert aff_s.ungraspable_exceeds_jaw_width is True
        assert aff_s.candidates == ()
    finally:
        client.close()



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


def _render_tabletop_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    width: int = 280,
    height: int = 220,
    fx: float = 340.0,
    fy: float = 340.0,
    plane_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    return _render_open_backdrop_scene(
        camera_id,
        cam_pos=cam_pos,
        target=target,
        table_xy=(-2.0, 2.0, -2.0, 2.0),
        plane_z=plane_z,
        boxes=boxes,
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        backdrop_value=0.0,
        observation_ns=observation_ns,
    )


def test_v451_es_2j2_thin_utensil_proximal_and_oblique_tilted_refinement() -> None:
    """es-cib AC #2: Stage A proximal margin & Stage B oblique/fitted tilted grasp on 1.13 cm utensils."""
    # Case 1 (Stage A — vertical_proximal):
    # Thin 1.13 cm radially oriented utensil centered at x=0.455 m (length 16 cm -> extends from x=0.375 to 0.535,
    # wait: test the TIGHT boundary specifically! A 1.13 cm fork centered at r=0.455 m whose proximal end only
    # reaches inward to r=0.445 m — just 5 mm inside r_vertical_max_m=0.450 m!).
    # Wait: width 0.020 m (y=[-0.010, 0.010]), length 0.020 m? No, utensil length ~0.16 m with handle tip at x=0.445:
    # center x=0.525? Better: utensil length 0.14 m angled ~78 deg so center is at r=0.455 m and proximal handle
    # extends inward just to x=0.444 m (6 mm inside r_vmax=0.450 m -> previously missed by 0.004 m + mean pull!).
    # Specifically, place an elongated 12 cm utensil centered at (0.455, 0.0) slightly canted so its proximal end
    # sits at r=0.445 m (only 5 mm inside r_vmax=0.450 m!):
    # Let x span [0.444, 0.466] -> no, x span [0.444, 0.544] has center 0.494; wait: to have center ~0.455 AND
    # proximal tip at ~0.445, that's a 2.0 cm radial extent — which is a thin utensil oriented ~80° off radial,
    # e.g. x in [0.445, 0.465] (center x=0.455), y in [-0.075, 0.075] (length 15 cm, minor width 2.0 cm, h=1.13 cm)!
    # Let's check r at the middle of the proximal edge (x=0.445, y=0.0): r = 0.445 m <= 0.450 m - 0.0015 m = 0.4485 m!
    utensil_stage_a = ((0.445, 0.465, -0.075, 0.075, 0.0, 0.0113), (195, 198, 205))
    f_stage_a = _render_tabletop_scene(
        "overhead",
        cam_pos=(0.35, -0.18, 0.62),
        target=(0.455, 0.0, 0.006),
        boxes=[utensil_stage_a],
        observation_ns=1_000_000,
    )

    # Case 2 (Stage B — tilted_approach on thin 1.13 cm utensil with min_u parallel to radial at r=0.469 m):
    # Centered at (0.469, 0.0), tangential length 16 cm (y in [-0.080, 0.080]), minor width 1.6 cm (x in [0.461, 0.477]),
    # height 1.13 cm -> ALL pixels have r >= 0.461 m > r_vertical_max_m = 0.450 m, AND min_u = (1, 0) is strictly radial!
    utensil_stage_b = ((0.461, 0.477, -0.080, 0.080, 0.0, 0.0113), (195, 198, 205))
    f_stage_b = _render_tabletop_scene(
        "overhead",
        cam_pos=(0.36, -0.18, 0.62),
        target=(0.469, 0.0, 0.006),
        boxes=[utensil_stage_b],
        observation_ns=2_000_000,
    )

    # Case 3 (Honest fail-closed unreachable via table-collision gate):
    # Same thin 1.13 cm tangential utensil at r=0.500 m under r_vertical_max_m=0.450 m
    # (5.0 cm overshoot -> theta ~= 25.3 deg is within max_tilt=0.45 rad, YET physically collides with table!)
    utensil_far = ((0.492, 0.508, -0.080, 0.080, 0.0, 0.0113), (195, 198, 205))
    f_far = _render_tabletop_scene(
        "overhead",
        cam_pos=(0.39, -0.18, 0.62),
        target=(0.500, 0.0, 0.006),
        boxes=[utensil_far],
        observation_ns=3_000_000,
    )

    gripper_spec = GripperSpec(
        max_jaw_width_m=0.074,
        open_jaw_span_m=0.074,
        finger_thickness_m=0.014,
        finger_pad_length_m=0.035,
        wrist_to_tcp_m=0.125,
    )
    reach_spec = ReachCapabilitySpec(
        base_xy_m=(0.0, 0.0),
        r_vertical_max_m=0.450,
        max_approach_tilt_rad=0.45,
        open_jaw_span_m=0.074,
        finger_pad_length_m=0.035,
        wrist_to_tcp_m=0.125,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # Stage A: vertical_proximal succeeds inside r_vertical_max_m=0.450 m
        sc_a = client.open_scene("v451_utensil_stage_a")
        sc_a.writer.ingest_frames(
            [f_stage_a],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_a = sc_a.queries.propose_contacts("utensil_a", ContactProposalParams(seed_world_xyz_m=(0.455, 0.0, 0.006), gripper_override=gripper_spec, reach_override=reach_spec, support_plane_z_m=0.0))
        assert_unverified_contact(aff_a)
        top_a = aff_a.candidates[0]
        assert top_a["reach_mode"] == "vertical_proximal", top_a
        gx_a, gy_a, gz_a = top_a["grasp_xyz_m"]
        assert math.hypot(gx_a, gy_a) <= 0.450 + 1e-4, f"Proximal grasp must lie within r_vmax: {top_a['grasp_xyz_m']}"
        assert float(top_a["support_clearance_m"]) >= 0.0015, top_a
        assert gz_a > 0.0015

        # Stage B: tilted_approach succeeds on thin 1.13 cm tangential utensil at r=0.469 m via oblique/fitted jaw
        sc_b = client.open_scene("v451_utensil_stage_b")
        sc_b.writer.ingest_frames(
            [f_stage_b],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_b = sc_b.queries.propose_contacts("utensil_b", ContactProposalParams(seed_world_xyz_m=(0.469, 0.0, 0.006), gripper_override=gripper_spec, reach_override=reach_spec, support_plane_z_m=0.0))
        assert_unverified_contact(aff_b)
        top_b = aff_b.candidates[0]
        assert top_b["reach_mode"] == "tilted_approach", top_b
        assert float(top_b["support_clearance_m"]) >= 0.0015, top_b
        assert float(top_b["required_jaw_width_m"]) <= 0.074 + 1e-6
        pose_b = np.asarray(top_b["grasp_pose_4x4"], dtype=np.float64)
        assert pose_b.shape == (4, 4)
        assert abs(float(np.linalg.det(pose_b[:3, :3])) - 1.0) < 1e-4
        # Approach axis must tilt outward so wrist pulls inward within r_vertical_max_m
        ax_b = np.asarray(top_b["approach_axis_xyz"], dtype=np.float64)
        assert ax_b[0] > 0.05 and ax_b[2] < -0.5

        # Stage C: beyond coarse vertical+tilt envelope retains pure-geometry Top-K annotated `outside_coarse_reach` for downstream exact IK
        sc_far = client.open_scene("v451_utensil_far")
        sc_far.writer.ingest_frames(
            [f_far],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_far = sc_far.queries.propose_contacts("utensil_far", ContactProposalParams(seed_world_xyz_m=(0.500, 0.0, 0.006), gripper_override=gripper_spec, reach_override=reach_spec, support_plane_z_m=0.0))
        assert_unverified_contact(aff_far)
        assert len(aff_far.candidates) >= 1
        assert all(c["reach_mode"] == "outside_coarse_reach" for c in aff_far.candidates), aff_far.candidates
    finally:
        client.close()



# --- Consolidated from test_v48_intent_canonicalizer_and_eviction_safety.py ---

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


def _v48_intent_canonicalizer_render_scene(
    camera_id: str,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    spheres: Sequence[tuple[tuple[float, float, float], float, tuple[int, int, int], str]] = (),
    cylinders: Sequence[tuple[tuple[float, float], float, float, float, float, tuple[int, int, int], str]] = (),
    floor_z: float = 0.0,
    width: int = 180,
    height: int = 140,
    fx: float = 220.0,
    fy: float = 220.0,
    mount: str = "head",
    observation_ns: int = 1_000_000,
    salt_px: int = 0,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Ray-cast AABBs, spheres, and hollow/solid cylinders onto a planar tabletop."""
    T_wc = _look_at_world_from_camera(cam_pos, target)
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    d_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
    d_w = d_cam @ T_wc[:3, :3].T
    o_w = T_wc[:3, 3]

    t_best = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 215, dtype=np.uint8)
    hit_id = np.full((height, width), -1, dtype=np.int32)
    labels: list[str] = []

    # Tabletop floor
    dz = d_w[..., 2]
    floor_ok = dz < -1e-6
    t_fl = np.where(floor_ok, (float(floor_z) - o_w[2]) / np.where(floor_ok, dz, -1.0), np.inf)
    fl_hit = floor_ok & (t_fl > 0.04) & (t_fl < t_best)
    t_best = np.where(fl_hit, t_fl, t_best)
    rgb[fl_hit] = (178, 174, 168)

    # AABBs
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

    # Spheres (for domed fruit / spherical_deep_wrap tests)
    for (sx, sy, sz), rad, color, lbl in spheres:
        lid = len(labels)
        labels.append(lbl)
        oc = o_w - np.array([sx, sy, sz], dtype=np.float64)
        a = np.sum(d_w * d_w, axis=-1)
        b = 2.0 * np.sum(d_w * oc[None, None, :], axis=-1)
        c = float(np.dot(oc, oc) - rad * rad)
        disc = b * b - 4.0 * a * c
        valid = disc >= 0.0
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_s = (-b - sq) / np.maximum(2.0 * a, 1e-12)
        ok = valid & (t_s > 0.04) & (t_s < t_best)
        t_best = np.where(ok, t_s, t_best)
        rgb[ok] = color
        hit_id[ok] = lid

    # Hollow or solid vertical cylinders: ((cx, cy), r_in, r_out, z0, z1, color, lbl)
    for (cx_c, cy_c), r_in, r_out, z0, z1, color, lbl in cylinders:
        lid = len(labels)
        labels.append(lbl)
        ox, oy = o_w[0] - cx_c, o_w[1] - cy_c
        dx_r, dy_r, dz_r = d_w[..., 0], d_w[..., 1], d_w[..., 2]
        # Top annular ring z = z1
        top_ok = dz_r < -1e-6
        t_top = np.where(top_ok, (z1 - o_w[2]) / np.where(top_ok, dz_r, -1.0), np.inf)
        px_t = ox + t_top * dx_r
        py_t = oy + t_top * dy_r
        r2_t = px_t * px_t + py_t * py_t
        hit_top = top_ok & (t_top > 0.04) & (t_top < t_best) & (r2_t >= r_in * r_in) & (r2_t <= r_out * r_out)
        t_best = np.where(hit_top, t_top, t_best)
        rgb[hit_top] = color
        hit_id[hit_top] = lid
        # Bottom interior floor (for hollow cylinders at z0 + 0.008)
        if r_in > 1e-4:
            z_fl_c = z0 + 0.008
            t_in = np.where(top_ok, (z_fl_c - o_w[2]) / np.where(top_ok, dz_r, -1.0), np.inf)
            px_i = ox + t_in * dx_r
            py_i = oy + t_in * dy_r
            r2_i = px_i * px_i + py_i * py_i
            hit_in = top_ok & (t_in > 0.04) & (t_in < t_best) & (r2_i <= r_in * r_in)
            t_best = np.where(hit_in, t_in, t_best)
            rgb[hit_in] = (max(0, color[0] - 25), max(0, color[1] - 25), max(0, color[2] - 25))
            hit_id[hit_in] = lid
        # Outer & inner cylindrical walls
        a2 = dx_r * dx_r + dy_r * dy_r
        b2 = 2.0 * (ox * dx_r + oy * dy_r)
        for r_wall in (r_out, r_in):
            if r_wall <= 1e-4:
                continue
            c2 = ox * ox + oy * oy - r_wall * r_wall
            disc = b2 * b2 - 4.0 * a2 * c2
            ok_d = (disc >= 0.0) & (a2 > 1e-12)
            sq = np.sqrt(np.maximum(disc, 0.0))
            for sign in (-1.0, 1.0):
                tw = (-b2 + sign * sq) / np.where(ok_d, 2.0 * a2, 1.0)
                zw = o_w[2] + tw * dz_r
                hw = ok_d & (tw > 0.04) & (tw < t_best) & (zw >= z0) & (zw <= z1)
                t_best = np.where(hw, tw, t_best)
                rgb[hw] = color
                hit_id[hw] = lid

    if salt_px:
        rgb[0, 0, 0] = int((salt_px * 37 + 11) % 251)
        rgb[0, 1, 1] = int((salt_px * 53 + 7) % 251)

    depth_m = np.where(np.isfinite(t_best), t_best, 0.0).astype(np.float32)
    masks = {lbl: (hit_id == idx) for idx, lbl in enumerate(labels)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        min_depth_m=0.03,
        max_depth_m=2.5,
        mount=mount,
        observation_ns=int(observation_ns),
    )
    return frame, masks


def test_v48_es_e1p_contact_mode_validation_constraints_and_all_synthesizers() -> None:
    """v0.13.0 geometric contact_mode validation, max_tilt_rad/keep_upright constraints, and all contact synthesizers."""
    # 1. Pure geometric CONTACT_MODES + validate_contact_mode (zero NLP/task verb aliases)
    assert CONTACT_MODES == frozenset(
        {"auto", "antipodal", "rim_pinch", "handle_wrap", "normal_press", "planar_push"}
    )
    for mode in sorted(CONTACT_MODES):
        assert validate_contact_mode(mode) == mode
        assert validate_contact_mode(f"  {mode.upper()}  ") == mode
    assert validate_contact_mode(None) == "auto"
    assert validate_contact_mode("") == "auto"

    for bad_mode in (
        "pour",
        "mug_handle",
        "pull_drawer",
        "push_button",
        "pick",
        "grasp",
        "grasp_rim",
        "grasp_handle",
        "transport_liquid",
        "turn",
        "press",
        "push",
        "pull",
        "slide",
        "grasp the green bowl by its rim for nesting",
    ):
        with pytest.raises(ValueError, match="Unsupported contact_mode"):
            validate_contact_mode(bad_mode)

    # 2. End-to-end 3D synthesis across rim_pinch, handle_wrap, antipodal, normal_press, and physical constraints
    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        # (a) Hollow bowl -> rim_pinch across "auto" & explicit "rim_pinch"
        sc_bowl = client.open_scene("v48_e1p_bowl")
        f_bowl, m_bowl = _v48_intent_canonicalizer_render_scene(
            "head",
            cam_pos=(0.0, -0.10, 0.56),
            target=(0.0, 0.0, 0.03),
            cylinders=[((0.0, 0.0), 0.056, 0.068, 0.0, 0.062, (60, 180, 90), "bowl")],
            observation_ns=1_000_000,
        )
        sc_bowl.writer.ingest_frames(
            [f_bowl],
            config=IngestConfig(stride=1, enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ys_b, xs_b = np.nonzero(m_bowl["bowl"])
        sc_bowl.writer.bind_entity("green_bowl", camera_id="head", pixel_uv=(int(np.median(xs_b)), int(np.median(ys_b))))

        # An invalid contact_mode is now rejected at SPEC CONSTRUCTION, so a generated
        # script fails where the mistake is written rather than at the call. The client
        # keeps its own guard for payloads that bypass the spec (raw HTTP), but it is no
        # longer reachable through the typed SDK.
        with pytest.raises(ValueError, match="contact_mode must be one of"):
            ContactProposalParams(contact_mode="pour")

        for mode in ("auto", "rim_pinch"):
            ver = sc_bowl.queries.propose_contacts("green_bowl", ContactProposalParams(contact_mode=mode, gripper_override=GripperSpec(max_jaw_width_m=0.080)))
            assert_unverified_contact(ver)
            assert ver.contact_mode == mode
            assert ver.metrics["contact_mode"] == mode
            assert any(p["grasp_mode"] == "rim_pinch" for p in ver.candidates), ver.candidates

        # (b) Mug with protruding +X handle -> handle_wrap AND keep_upright=True physical constraint
        sc_mug = client.open_scene("v48_e1p_mug")
        handle_box = ((0.038, 0.072, -0.010, 0.010, 0.025, 0.078), (225, 110, 165), "handle")
        f_mug, m_mug = _v48_intent_canonicalizer_render_scene(
            "head",
            cam_pos=(0.0, -0.10, 0.56),
            target=(0.0, 0.0, 0.04),
            boxes=[handle_box],
            cylinders=[((0.0, 0.0), 0.030, 0.040, 0.0, 0.088, (225, 110, 165), "mug")],
            observation_ns=2_000_000,
        )
        sc_mug.writer.ingest_frames(
            [f_mug],
            config=IngestConfig(stride=1, enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ys_m, xs_m = np.nonzero(m_mug["mug"])
        sc_mug.writer.bind_entity("pink_cup", camera_id="head", pixel_uv=(int(np.median(xs_m)), int(np.median(ys_m))))

        silhouette = sc_mug.queries.propose_contacts("pink_cup", ContactProposalParams(contact_mode="handle_wrap"))
        assert silhouette.status == "unknown" and not silhouette.candidates
        # Opposing camera returns observe the two pad faces of the narrow rectangular handle.
        frames = [f_mug]
        masks = {"head": m_mug["mug"] | m_mug["handle"]}
        for cid, y in (("front", -.35), ("rear", .35)):
            frm, ms = _v48_intent_canonicalizer_render_scene(
                cid, cam_pos=(.055, y, .09), target=(.055, 0., .063), boxes=[handle_box],
                cylinders=[((0., 0.), .030, .040, 0., .088, (225,110,165), "mug")],
                observation_ns=2_000_000,
            )
            frames.append(frm)
            masks[cid] = ms["mug"] | ms["handle"]
        from evidencescene.volumetric import EntityMaskHint2D
        sc_mug.writer.ingest_frames(frames, config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.), mask_hints=[
                EntityMaskHint2D(camera_id=cid, mask_bool_hw=mask, entity_id_hint="pink_cup",
                                 concept_label="vessel", observed_instance_mask=True)
                for cid, mask in masks.items()])
        ver_h = sc_mug.queries.propose_contacts("pink_cup", ContactProposalParams(contact_mode="handle_wrap"))
        assert_unverified_contact(ver_h)
        assert ver_h.contact_mode == "handle_wrap"
        assert ver_h.metrics["contact_mode"] == "handle_wrap"
        assert ver_h.best_candidate is not None
        assert ver_h.best_candidate["affordance_type"] == "grasp_handle", ver_h.best_candidate
        assert ver_h.best_candidate["grasp_mode"] == "handle_radial"

        ver_up = sc_mug.queries.propose_contacts("pink_cup", ContactProposalParams(contact_mode="auto", keep_upright=True, max_tilt_rad=0.15))
        assert_unverified_contact(ver_up)
        assert ver_up.metrics["keep_upright"] is True
        assert ver_up.metrics["max_tilt_rad"] == pytest.approx(0.15)
        assert ver_up.best_candidate is not None
        assert ver_up.best_candidate["grasp_mode"] == "handle_radial", ver_up.best_candidate

        # (c) Thin flat coin / disk -> thin_edge_pinch across "auto" & "antipodal"
        sc_coin = client.open_scene("v48_e1p_coin")
        coin_box = ((-0.016, 0.016, -0.016, 0.016, 0.0, 0.012), (225, 195, 70), "coin")
        f_coin, m_coin = _v48_intent_canonicalizer_render_scene(
            "head",
            cam_pos=(0.0, -0.06, 0.42),
            target=(0.0, 0.0, 0.006),
            boxes=[coin_box],
            observation_ns=3_000_000,
        )
        sc_coin.writer.ingest_frames(
            [f_coin],
            config=IngestConfig(stride=1, enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ys_c, xs_c = np.nonzero(m_coin["coin"])
        sc_coin.writer.bind_entity("gold_coin", camera_id="head", pixel_uv=(int(np.median(xs_c)), int(np.median(ys_c))))

        for mode in ("auto", "antipodal"):
            ver = sc_coin.queries.propose_contacts("gold_coin", ContactProposalParams(contact_mode=mode))
            assert_unverified_contact(ver)
            assert ver.contact_mode == mode
            assert ver.metrics["contact_mode"] == mode
            assert any(p["grasp_mode"] == "thin_edge_pinch" for p in ver.candidates), ver.candidates

        # (d) Domed spherical fruit -> spherical_deep_wrap across "auto" & "antipodal"
        sc_fruit = client.open_scene("v48_e1p_fruit")
        f_fruit, m_fruit = _v48_intent_canonicalizer_render_scene(
            "head",
            cam_pos=(0.0, -0.10, 0.50),
            target=(0.0, 0.0, 0.03),
            spheres=[((0.0, 0.0, 0.032), 0.032, (210, 50, 45), "apple")],
            observation_ns=4_000_000,
        )
        sc_fruit.writer.ingest_frames(
            [f_fruit],
            config=IngestConfig(stride=1, enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ys_f, xs_f = np.nonzero(m_fruit["apple"])
        sc_fruit.writer.bind_entity("red_apple", camera_id="head", pixel_uv=(int(np.median(xs_f)), int(np.median(ys_f))))

        for mode in ("auto", "antipodal"):
            ver = sc_fruit.queries.propose_contacts("red_apple", ContactProposalParams(contact_mode=mode))
            assert_unverified_contact(ver)
            assert ver.contact_mode == mode
            assert any(p["grasp_mode"] == "spherical_deep_wrap" for p in ver.candidates), ver.candidates

        # (e) Functional controls via Route-B part_regions_3d using pure geometric contact_modes
        ev_c = svc._scenes["v48_e1p_coin"].evaluator
        an_c = AffordanceAnalyzer(ev_c)
        ctrl_pts = np.array([[0.0, 0.0, 0.012], [0.005, 0.0, 0.012], [-0.005, 0.0, 0.012], [0.0, 0.005, 0.012]], dtype=np.float64)
        v_turn = an_c.query_entity_affordances("gold_coin", contact_mode="antipodal", part_regions_3d={"knob": ctrl_pts})
        assert v_turn.decision == "ready" and v_turn.best_proposal is not None
        assert v_turn.contact_mode == "antipodal"
        assert v_turn.best_proposal.affordance_type == "rotate_control"
        assert v_turn.metrics["contact_mode"] == "antipodal"

        v_press = an_c.query_entity_affordances("gold_coin", contact_mode="normal_press", part_regions_3d={"button": ctrl_pts})
        assert v_press.decision == "ready" and v_press.best_proposal is not None
        assert v_press.contact_mode == "normal_press"
        assert v_press.best_proposal.affordance_type == "press_control"
        assert v_press.best_proposal.reason == "external_part_region_normal_press_certified"
        assert v_press.metrics["contact_mode"] == "normal_press"

        # (f) max_tilt_rad physical constraint gates tilted-approach proposals when upright tilt limit is tight
        sc_tilt = client.open_scene("v48_e1p_max_tilt")
        far_cube = ((0.440, 0.500, -0.030, 0.030, 0.0, 0.060), (215, 70, 55), "cube_far")
        f_far, _ = _v44_slot_tier_render_scene(
            "cam_far",
            cam_pos=(0.46, -0.26, 0.66),
            target=(0.47, 0.0, 0.030),
            boxes=[far_cube],
            width=260,
            height=200,
            fx=320.0,
            fy=320.0,
            observation_ns=5_000_000,
        )
        sc_tilt.writer.ingest_frames(
            [f_far],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        reach_far = ReachCapabilitySpec(
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.42,
            max_approach_tilt_rad=0.55,
            open_jaw_span_m=0.075,
            wrist_to_tcp_m=0.125,
        )
        res_tilt_ok = sc_tilt.queries.propose_contacts("cube_far", ContactProposalParams(seed_world_xyz_m=(0.47, 0.0, 0.030), max_tilt_rad=0.55, gripper_override=GripperSpec(max_jaw_width_m=0.085, open_jaw_span_m=0.075, wrist_to_tcp_m=0.125), reach_override=reach_far, support_plane_z_m=0.0))
        assert_unverified_contact(res_tilt_ok)
        assert res_tilt_ok.best_candidate is not None
        assert res_tilt_ok.best_candidate["reach_mode"] == "tilted_approach"

        res_tilt_strict = sc_tilt.queries.propose_contacts("cube_far", ContactProposalParams(seed_world_xyz_m=(0.47, 0.0, 0.030), max_tilt_rad=0.05, gripper_override=GripperSpec(max_jaw_width_m=0.085, open_jaw_span_m=0.075, wrist_to_tcp_m=0.125), reach_override=reach_far, support_plane_z_m=0.0))
        # Tight max_tilt_rad excludes tilted_approach candidates while retaining vertical pure-geometry candidates (annotated outside_coarse_reach)
        assert_unverified_contact(res_tilt_strict)
        assert len(res_tilt_strict.candidates) >= 1
        assert all(c["reach_mode"] == "outside_coarse_reach" for c in res_tilt_strict.candidates), res_tilt_strict.candidates
        assert all(
            math.acos(max(-1.0, min(1.0, -float(c["approach_axis_xyz"][2])))) <= 0.05 + 1e-4
            for c in res_tilt_strict.candidates
        )
    finally:
        client.close()



# --- Consolidated from test_v410_sparse_stereo_receptacle_parallax_and_swept_goal.py ---

def _v410_sparse_stereo_look_at_world_from_camera(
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


def _v410_sparse_stereo_render_scene(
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
    T_wc = _v410_sparse_stereo_look_at_world_from_camera(cam_pos, target)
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


def test_v410_es_q56_standing_parallax_cone_guard_and_reobservation_hint() -> None:
    """es-q56 (P1): reject sparse-stereo standing-object air-miss outside mask cone & emit hint on geom=None."""
    z_sup = 0.765
    # True standing 20 cm bottle at (-0.22, -0.08, 0.765..0.965) viewed obliquely from (-0.22, -0.68, 1.24)
    cam_pos = (-0.22, -0.68, 1.24)
    cam_tgt = (-0.22, -0.02, 0.85)
    true_bottle = ((-0.252, -0.188, -0.112, -0.048, z_sup, z_sup + 0.20), (225, 90, 145), "bottle")
    # Displaced sparse-stereo ghost cluster +14.5 cm BEHIND true base at (-0.22, +0.065, 0.77..0.812)
    ghost_cluster = ((-0.246, -0.194, 0.042, 0.088, z_sup, z_sup + 0.045), (225, 90, 145), "ghost")

    f_true, m_true, _ = _v410_sparse_stereo_render_scene(
        "head",
        cam_pos=cam_pos,
        target=cam_tgt,
        floor_z=z_sup,
        boxes=[true_bottle],
        mount="head",
        observation_ns=1_000_000,
    )
    f_ghost, m_ghost, _ = _v410_sparse_stereo_render_scene(
        "head",
        cam_pos=cam_pos,
        target=cam_tgt,
        floor_z=z_sup,
        boxes=[ghost_cluster],
        mount="head",
        observation_ns=1_000_000,
    )
    # Build sparse-stereo frame: calibrated 2D silhouette is the standing bottle (`m_bottle`),
    # while stereo depth inside `m_bottle` matched ONLY the displaced ghost cluster +14.5 cm behind!
    m_bottle = m_true["bottle"]
    sparse_air_depth = f_ghost.depth_m.copy()
    sparse_air_depth[m_bottle & (~m_ghost["ghost"])] = 0.0
    f_sparse_air = CalibratedRGBDFrame(
        camera_id="head",
        rgb_u8=f_true.rgb_u8,
        depth_m=sparse_air_depth,
        intrinsics_3x3=f_true.intrinsics_3x3,
        world_from_camera_4x4=f_true.world_from_camera_4x4,
        min_depth_m=0.03,
        max_depth_m=3.0,
        mount="fixed_world",
        observation_ns=1_000_000,
    )
    # Add a mobile wrist camera (looking elsewhere) so reobservation_hint can recommend it
    f_wrist_far, _, _ = _v410_sparse_stereo_render_scene(
        "wrist",
        cam_pos=(0.35, -0.25, 1.10),
        target=(0.35, 0.0, 0.80),
        floor_z=z_sup,
        mount="wrist",
        observation_ns=1_000_000,
    )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        # (a) Displaced sparse-stereo standing bottle MUST fail closed (never `ready` in empty air!)
        sc_air = client.open_scene("v410_q56_air_miss")
        sc_air.writer.ingest_frames(
            [f_sparse_air, f_wrist_far],
            config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=False),
            plane_hint=PlaneHint.horizontal(z_sup),
        )
        ver_air = sc_air.queries.propose_contacts("res_0007", ContactProposalParams(contact_mode="auto", seed_world_xyz_m=(-0.22, 0.065, z_sup + 0.025), entity_mask_by_camera={"head": m_bottle}, support_plane_z_m=z_sup))
        assert ver_air.status == "unknown", f"Air-miss falsely certified ready: {ver_air}"
        assert ver_air.reason == "standing_object_parallax_mask_base_mismatch", ver_air
        assert ver_air.metrics["parallax_mask_cone_consistent"] is False
        assert ver_air.metrics["mask_base_to_cluster_gap_m"] >= 0.08
        assert ver_air.reobservation_hint is not None
        assert ver_air.reobservation_hint["recommended_camera_id"] == "wrist"
        # Hint must steer back toward the true bottle base (~y=-0.08), NOT the displaced +0.065 ghost!
        assert ver_air.reobservation_hint["recommended_viewpoint_xyz_m"][1] < -0.02

        # (b) Valid body depth supports geometry reconstruction at the corrected center.
        sc_ok = client.open_scene("v410_q56_valid_standing")
        sc_ok.writer.ingest_frames(
            [f_true, f_wrist_far],
            config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=False),
            plane_hint=PlaneHint.horizontal(z_sup),
        )
        ver_ok = sc_ok.queries.propose_contacts("standing_target", ContactProposalParams(contact_mode="auto", seed_world_xyz_m=(-0.22, -0.08, z_sup + 0.10), entity_mask_by_camera={"head": m_bottle}, support_plane_z_m=z_sup))
        assert_unverified_contact(ver_ok)
        assert ver_ok.metrics["parallax_mask_cone_consistent"] is True

        # (c) Lying-down 18 cm bottle along +Y (reconstructed points touch base contact!) also certifies cleanly
        lying_bottle = ((-0.25, -0.19, -0.08, 0.10, z_sup, z_sup + 0.055), (225, 90, 145), "lying")
        f_lie, m_lie, _ = _v410_sparse_stereo_render_scene(
            "head",
            cam_pos=cam_pos,
            target=cam_tgt,
            floor_z=z_sup,
            boxes=[lying_bottle],
            mount="head",
            observation_ns=2_000_000,
        )
        sc_lie = client.open_scene("v410_q56_lying_bottle")
        sc_lie.writer.ingest_frames(
            [f_lie],
            config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=False),
            plane_hint=PlaneHint.horizontal(z_sup),
        )
        ver_lie = sc_lie.queries.propose_contacts("fallen_bottle", ContactProposalParams(contact_mode="auto", seed_world_xyz_m=(-0.22, 0.01, z_sup + 0.03), entity_mask_by_camera={"head": m_lie["lying"]}, support_plane_z_m=z_sup))
        assert_unverified_contact(ver_lie)
        assert ver_lie.metrics["parallax_mask_cone_consistent"] is True

        # (d) Zero depth inside target mask (`geom is None`) ALWAYS populates actionable `reobservation_hint`!
        zero_depth = f_true.depth_m.copy()
        zero_depth[m_bottle] = 0.0
        f_zero = CalibratedRGBDFrame(
            camera_id="head",
            rgb_u8=f_true.rgb_u8,
            depth_m=zero_depth,
            intrinsics_3x3=f_true.intrinsics_3x3,
            world_from_camera_4x4=f_true.world_from_camera_4x4,
            min_depth_m=0.03,
            max_depth_m=3.0,
            mount="fixed_world",
            observation_ns=1_000_000,
        )
        sc_z = client.open_scene("v410_q56_geom_none")
        sc_z.writer.ingest_frames(
            [f_zero, f_wrist_far],
            config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=False),
            plane_hint=PlaneHint.horizontal(z_sup),
        )
        ver_none = sc_z.queries.propose_contacts("missing_bottle", ContactProposalParams(contact_mode="auto", seed_world_xyz_m=(-0.22, -0.08, z_sup + 0.06), entity_mask_by_camera={"head": m_bottle}, support_plane_z_m=z_sup))
        assert ver_none.status == "unknown", ver_none
        assert ver_none.reason == "entity_3d_geometry_not_reconstructible", ver_none
        assert ver_none.reobservation_hint is not None, ver_none
        assert ver_none.reobservation_hint["recommended_camera_id"] == "wrist"
        assert len(ver_none.reobservation_hint["recommended_viewpoint_xyz_m"]) == 3
    finally:
        client.close()



# --- Consolidated from test_v4101_mask_collar_jaw_and_reach_guard.py ---

def _v4101_mask_collar_look_at_world_from_camera(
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


def _v4101_mask_collar_render_scene(
    camera_id: str,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    floor_z: float = 0.0,
    cylinders: Sequence[tuple[tuple[float, float], float, float, float, tuple[int, int, int], str]] = (),
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    width: int = 280,
    height: int = 220,
    fx: float = 360.0,
    fy: float = 360.0,
    mount: str = "head",
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Ray-cast tabletop, vertical cylinders `((cx, cy), r, z0, z1, rgb, label)`, and AABBs."""
    T_wc = _v4101_mask_collar_look_at_world_from_camera(cam_pos, target)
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
    t_best = np.where(fl_hit, t_fl, t_best)
    rgb[fl_hit] = (178, 174, 168)

    for (ccx, ccy), rad, z0_c, z1_c, color, lbl in cylinders:
        lid = len(labels)
        labels.append(lbl)
        ox = o_w[0] - float(ccx)
        oy = o_w[1] - float(ccy)
        dx = d_w[..., 0]
        dy = d_w[..., 1]
        a = dx * dx + dy * dy
        b = 2.0 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - float(rad) ** 2
        disc = b * b - 4.0 * a * c
        valid_q = (a > 1e-12) & (disc >= 0.0)
        sq = np.sqrt(np.maximum(disc, 0.0))
        a_safe = np.where(valid_q, a, 1.0)
        t1 = (-b - sq) / (2.0 * a_safe)
        t2 = (-b + sq) / (2.0 * a_safe)
        for t_cand in (t1, t2):
            zc = o_w[2] + t_cand * dz
            hit_side = valid_q & (t_cand > 0.04) & (t_cand < t_best) & (zc >= float(z0_c)) & (zc <= float(z1_c))
            t_best = np.where(hit_side, t_cand, t_best)
            rgb[hit_side] = color
            hit_id[hit_side] = lid
        # Top cap
        t_cap = np.where(down, (float(z1_c) - o_w[2]) / np.where(down, dz, -1.0), np.inf)
        px_c = ox + t_cap * dx
        py_c = oy + t_cap * dy
        hit_cap = down & (t_cap > 0.04) & (t_cap < t_best) & ((px_c * px_c + py_c * py_c) <= float(rad) ** 2)
        t_best = np.where(hit_cap, t_cap, t_best)
        rgb[hit_cap] = color
        hit_id[hit_cap] = lid

    for (x0, x1, y0, y1, z0, z1), color, lbl in boxes:
        lid = len(labels)
        labels.append(lbl)
        inv_d = np.where(np.abs(d_w) > 1e-9, 1.0 / np.where(np.abs(d_w) > 1e-9, d_w, 1.0), np.inf)
        tx0 = (x0 - o_w[0]) * inv_d[..., 0]
        tx1 = (x1 - o_w[0]) * inv_d[..., 0]
        ty0 = (y0 - o_w[1]) * inv_d[..., 1]
        ty1 = (y1 - o_w[1]) * inv_d[..., 1]
        tz0 = (z0 - o_w[2]) * inv_d[..., 2]
        tz1 = (z1 - o_w[2]) * inv_d[..., 2]
        t_enter = np.maximum(np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1)), np.minimum(tz0, tz1))
        t_exit = np.minimum(np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1)), np.maximum(tz0, tz1))
        hit_b = (t_exit >= np.maximum(t_enter, 0.04)) & (t_enter < t_best)
        t_hit = np.where(t_enter >= 0.04, t_enter, t_exit)
        hit_b &= t_hit < t_best
        t_best = np.where(hit_b, t_hit, t_best)
        rgb[hit_b] = color
        hit_id[hit_b] = lid

    depth_m = np.where(np.isfinite(t_best), t_best, 0.0).astype(np.float32)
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
    masks = {lbl: (hit_id == idx) for idx, lbl in enumerate(labels)}
    return frame, masks


def test_es_niz_isolated_cylinder_mask_offset_and_multicam_certified_centered() -> None:
    """Isolated 16 cm cylinder (r=24mm, 43.2cm << 58cm reach) with 1-2 px mask offset + multi-cam stays centered."""
    cyl_xy = (0.432, 0.0)
    cyl_r = 0.024
    cyl_h = 0.160
    cylinders = [
        (cyl_xy, cyl_r, 0.0, cyl_h, (60, 140, 210), "target_cyl"),
        # Distant neighbor 34 cm away (must not interfere)
        ((0.432, 0.340), 0.030, 0.0, 0.140, (190, 90, 70), "far_neighbor"),
    ]
    f_high, m_high = _v4101_mask_collar_render_scene(
        "cam_high",
        cam_pos=(0.02, 0.0, 0.68),
        target=(0.432, 0.0, 0.08),
        cylinders=cylinders,
        mount="head",
    )
    f_left, _ = _v4101_mask_collar_render_scene(
        "cam_left",
        cam_pos=(0.30, 0.36, 0.38),
        target=(0.432, 0.0, 0.08),
        cylinders=cylinders,
        mount="head",
    )
    f_right, _ = _v4101_mask_collar_render_scene(
        "cam_right",
        cam_pos=(0.30, -0.36, 0.38),
        target=(0.432, 0.0, 0.08),
        cylinders=cylinders,
        mount="head",
    )
    exact_mask = m_high["target_cyl"]
    assert int(np.sum(exact_mask)) >= 120

    # Variant A: 1-px eroded mask (classic tight 2D segmenter boundary vs depth)
    eroded_1px = ndimage.binary_erosion(exact_mask, structure=np.ones((3, 3), dtype=bool), iterations=1)
    # Variant B: 2-px laterally shifted mask (2D-to-depth calibration / mask offset)
    shifted_2px = np.zeros_like(exact_mask)
    shifted_2px[:, 2:] = exact_mask[:, :-2]

    for tag, offset_mask in (("eroded_1px", eroded_1px), ("shifted_2px", shifted_2px)):
        # 1. Direct geometry check: zero self-rim cells leaked into non_entity_obs around isolated cylinder
        obs_views = [CalibratedCameraObservation.from_calibrated_frame(f) for f in (f_high, f_left, f_right)]
        geom, (zmax, obs, entity_mask, gx0, gy0) = reconstruct_entity_geometry_from_rgbd(
            obs_views,
            entity_id="target_cyl",
            seed_world_xyz_m=(cyl_xy[0], cyl_xy[1], 0.12),
            support_plane_z_m=0.0,
            entity_mask_by_camera={"cam_high": offset_mask},
        )
        assert geom is not None, tag
        assert geom.parallax_corrected is True, (tag, geom)
        leaked = obs & (~entity_mask) & (zmax > 0.10)
        ix_l, iy_l = np.where(leaked)
        if len(ix_l) > 0:
            wx_l = gx0 + (ix_l + 0.5) * 0.003
            wy_l = gy0 + (iy_l + 0.5) * 0.003
            near_leaked = int(np.sum(np.hypot(wx_l - cyl_xy[0], wy_l - cyl_xy[1]) <= 0.10))
        else:
            near_leaked = 0
        assert near_leaked == 0, f"{tag}: leaked {near_leaked} self-rim cells into non_entity_obs"

        # 2. Full SceneService propose_contacts with reach envelope (r=43.2cm << r_vertical_max_m=58cm)
        client = SceneClient.in_process(SceneService())
        try:
            sc = client.open_scene(f"es_niz_{tag}")
            sc.writer.ingest_frames(
                [f_high, f_left, f_right],
                config=IngestConfig(enable_entity_graph=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            aff = sc.queries.propose_contacts("target_cyl", ContactProposalParams(seed_world_xyz_m=(cyl_xy[0], cyl_xy[1], 0.12), entity_mask_by_camera={"cam_high": offset_mask}, gripper_override=GripperSpec(
                    max_jaw_width_m=0.080,
                    open_jaw_span_m=0.080,
                    finger_thickness_m=0.015,
                    wrist_to_tcp_m=0.125,
                ), reach_override=ReachCapabilitySpec(
                    base_xy_m=(0.0, 0.0),
                    r_vertical_max_m=0.58,
                    max_approach_tilt_rad=0.45,
                    open_jaw_span_m=0.080,
                    wrist_to_tcp_m=0.125,
                ), support_plane_z_m=0.0))
            assert_unverified_contact(aff)
            top = aff.candidates[0]
            assert top["reason"] == "contact_region_unresolved", (tag, top)
            assert top["parallax_corrected"] is True, (tag, top)
            assert top["reach_mode"] == "vertical_center", (tag, top)
            err_xy = math.hypot(float(top["grasp_xyz_m"][0]) - cyl_xy[0], float(top["grasp_xyz_m"][1]) - cyl_xy[1])
            assert err_xy <= 0.006, f"{tag}: grasp drifted off-center by {err_xy * 1000:.1f} mm ({top['grasp_xyz_m']})"
            assert int(aff.metrics.get("rejected_jaw_width", 0)) == 0, (tag, aff.metrics)
        finally:
            client.close()


def test_es_niz_genuine_close_neighbors_blocked_not_jaw_width_and_no_stage_a_hijack() -> None:
    """Genuine close neighbors remain strictly blocked, never increment rejected_jaw_width, and never trigger Stage A."""
    cyl_xy = (0.432, 0.0)
    cyl_r = 0.024
    cyl_h = 0.160
    # 4 surrounding neighbor blocks at an 8 mm air gap from the cylinder surface (tighter than 15 mm finger + 4 mm margin)
    gap = 0.008
    d_in = cyl_r + gap
    d_out = d_in + 0.030
    cx, cy = cyl_xy
    neighbor_boxes = [
        ((cx + d_in, cx + d_out, cy - 0.045, cy + 0.045, 0.0, cyl_h), (195, 80, 70), "nb_px"),
        ((cx - d_out, cx - d_in, cy - 0.045, cy + 0.045, 0.0, cyl_h), (195, 80, 70), "nb_nx"),
        ((cx - 0.045, cx + 0.045, cy + d_in, cy + d_out, 0.0, cyl_h), (195, 80, 70), "nb_py"),
        ((cx - 0.045, cx + 0.045, cy - d_out, cy - d_in, 0.0, cyl_h), (195, 80, 70), "nb_ny"),
    ]
    f_high, m_high = _v4101_mask_collar_render_scene(
        "cam_high",
        cam_pos=(0.08, 0.0, 0.72),
        target=(cx, cy, 0.08),
        cylinders=[(cyl_xy, cyl_r, 0.0, cyl_h, (60, 140, 210), "target_cyl")],
        boxes=neighbor_boxes,
        mount="head",
    )
    f_left, _ = _v4101_mask_collar_render_scene(
        "cam_left",
        cam_pos=(0.30, 0.36, 0.44),
        target=(cx, cy, 0.08),
        cylinders=[(cyl_xy, cyl_r, 0.0, cyl_h, (60, 140, 210), "target_cyl")],
        boxes=neighbor_boxes,
        mount="head",
    )

    client = SceneClient.in_process(SceneService())
    try:
        sc = client.open_scene("es_niz_close_neighbors")
        sc.writer.ingest_frames(
            [f_high, f_left],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff = sc.queries.propose_contacts("target_cyl", ContactProposalParams(seed_world_xyz_m=(cx, cy, 0.14), entity_mask_by_camera={"cam_high": m_high["target_cyl"]}, gripper_override=GripperSpec(
                max_jaw_width_m=0.080,
                open_jaw_span_m=0.080,
                finger_thickness_m=0.015,
                wrist_to_tcp_m=0.125,
            ), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.58,
                max_approach_tilt_rad=0.45,
                open_jaw_span_m=0.080,
                wrist_to_tcp_m=0.125,
            ), support_plane_z_m=0.0))
        assert aff.status == "blocked", aff
        assert aff.reason == "lateral_jaw_clearance_blocked_by_neighboring_obstacle", aff
        assert aff.candidates == (), aff
        assert aff.ungraspable_exceeds_jaw_width is False, aff
        assert int(aff.metrics.get("rejected_jaw_width", 0)) == 0, aff.metrics

        # Positive control: truly oversized block (> max_jaw_width_m) still sets rejected_jaw_width >= 1
        wide_box = ((0.37, 0.49, -0.06, 0.06, 0.0, 0.07), (80, 175, 95), "wide_block")
        f_wide, m_wide = _v4101_mask_collar_render_scene(
            "cam_high",
            cam_pos=(0.08, 0.0, 0.72),
            target=(0.43, 0.0, 0.04),
            boxes=[wide_box],
            mount="head",
        )
        sc_w = client.open_scene("es_niz_true_jaw_overflow")
        sc_w.writer.ingest_frames(
            [f_wide],
            config=IngestConfig(enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_w = sc_w.queries.propose_contacts("wide_block", ContactProposalParams(seed_world_xyz_m=(0.43, 0.0, 0.04), entity_mask_by_camera={"cam_high": m_wide["wide_block"]}, gripper_override=GripperSpec(
                max_jaw_width_m=0.080,
                open_jaw_span_m=0.080,
            ), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.58,
                max_approach_tilt_rad=0.45,
                open_jaw_span_m=0.080,
            ), support_plane_z_m=0.0))
        assert aff_w.status == "insufficient_grasp_geometry", aff_w
        assert aff_w.reason == "ungraspable_exceeds_jaw_width", aff_w
        assert aff_w.ungraspable_exceeds_jaw_width is True, aff_w
        assert int(aff_w.metrics.get("rejected_jaw_width", 0)) >= 1, aff_w.metrics
    finally:
        client.close()


def test_es_niz_path1_collar_excludes_taller_walls_and_exclude_obbs() -> None:
    """Path 1 self-silhouette collar never absorbs touching taller walls or known exclude_obbs neighbors."""
    cx, cy = 0.40, 0.0
    cyl_r = 0.025
    cyl_h = 0.100
    taller_wall = ((cx + cyl_r, cx + cyl_r + 0.04, cy - 0.08, cy + 0.08, 0.0, 0.22), (160, 160, 165), "tall_wall")
    same_h_nb = ((cx - 0.04, cx + 0.04, cy + cyl_r, cy + cyl_r + 0.05, 0.0, cyl_h), (200, 140, 60), "known_nb")
    f_high, m_high = _v4101_mask_collar_render_scene(
        "cam_high",
        cam_pos=(0.06, -0.10, 0.68),
        target=(cx, cy, 0.06),
        cylinders=[((cx, cy), cyl_r, 0.0, cyl_h, (60, 140, 210), "target_cyl")],
        boxes=[taller_wall, same_h_nb],
        mount="head",
    )
    nb_obb = {
        "center_xyz_m": [cx, cy + cyl_r + 0.025, 0.5 * cyl_h],
        "extents_xyz_m": [0.08, 0.05, cyl_h],
        "rotation_3x3": np.eye(3).tolist(),
    }
    geom, (_, _, entity_mask, gx0, gy0) = reconstruct_entity_geometry_from_rgbd(
        [CalibratedCameraObservation.from_calibrated_frame(f_high)],
        entity_id="target_cyl",
        seed_world_xyz_m=(cx, cy, 0.08),
        support_plane_z_m=0.0,
        entity_mask_by_camera={"cam_high": m_high["target_cyl"]},
        exclude_obbs=[nb_obb],
    )
    assert geom is not None
    ix, iy = np.where(entity_mask)
    wx = gx0 + (ix + 0.5) * 0.003
    wy = gy0 + (iy + 0.5) * 0.003
    # Neither the touching taller wall (+x > cx + cyl_r + 3mm) nor the touching exclude_obb (+y > cy + cyl_r + 3mm) is absorbed
    assert float(wx.max()) <= cx + cyl_r + 0.0035, f"Taller wall leaked into entity_mask: max_x={wx.max():.4f}"
    assert float(wy.max()) <= cy + cyl_r + 0.0035, f"exclude_obb neighbor leaked into entity_mask: max_y={wy.max():.4f}"
    assert geom.top_z_m <= cyl_h + 0.012, geom



# --- Consolidated from test_v4110_sam3_anti_split_and_rim_comfort.py ---

def _look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - c
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_w))) > 0.99:
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-9)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = c
    return T


def _render_boxes_and_bowls(
    camera_id: str,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    boxes: list[dict[str, Any]] = (),
    elliptical_bowls: list[dict[str, Any]] = (),
    width: int = 160,
    height: int = 120,
    fov_deg: float = 55.0,
    table_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Ray-cast tabletop, axis-aligned/yawed boxes, and hollow elliptical bowls with per-object 2D masks."""
    f = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    K = np.array([[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _look_at_opencv(cam_pos, target)
    R_wc = T_wc[:3, :3]
    o = T_wc[:3, 3]

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64) + 0.5, np.arange(height, dtype=np.float64) + 0.5)
    d_cam = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)
    d_w = d_cam @ R_wc.T  # ray parameterization: p(t) = o + t * d_w, where t == optical z_cam!

    depth = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    label_id = np.full((height, width), -1, dtype=np.int32)

    # Intersect tabletop plane z = table_z
    dz = d_w[..., 2]
    hit_tbl = dz < -1e-6
    t_tbl = np.where(hit_tbl, (table_z - o[2]) / np.where(hit_tbl, dz, -1.0), np.inf)
    valid_tbl = hit_tbl & (t_tbl > 0.05) & (t_tbl < depth)
    depth[valid_tbl] = t_tbl[valid_tbl]
    rgb[valid_tbl] = (205, 200, 192)

    names: list[str] = []

    # Solid axis-aligned / yawed boxes
    for box in boxes:
        oid = len(names)
        names.append(str(box["name"]))
        cx, cy, cz = box["center"]
        sx, sy, sz = box["extents"]
        yaw = math.radians(float(box.get("yaw_deg", 0.0)))
        c_y, s_y = math.cos(-yaw), math.sin(-yaw)
        R_inv = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        o_loc = R_inv @ (o - np.array([cx, cy, cz], dtype=np.float64))
        d_loc = d_w @ R_inv.T
        half = np.array([0.5 * sx, 0.5 * sy, 0.5 * sz], dtype=np.float64)
        inv_d = np.where(np.abs(d_loc) > 1e-9, 1.0 / np.where(np.abs(d_loc) > 1e-9, d_loc, 1.0), 1e12)
        t0 = (-half - o_loc) * inv_d
        t1 = (half - o_loc) * inv_d
        t_enter = np.max(np.minimum(t0, t1), axis=-1)
        t_exit = np.min(np.maximum(t0, t1), axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter < depth)
        t_hit = np.where(t_enter > 0.05, t_enter, t_exit)
        hit &= (t_hit > 0.05) & (t_hit < depth)
        depth[hit] = t_hit[hit]
        rgb[hit] = tuple(int(v) for v in box.get("color", (160, 120, 90)))
        label_id[hit] = oid

    # Hollow elliptical bowls (outer wall + floor + inner cavity)
    for bowl in elliptical_bowls:
        oid = len(names)
        names.append(str(bowl["name"]))
        bx, by = float(bowl["cx"]), float(bowl["cy"])
        rx, ry = float(bowl["rx"]), float(bowl["ry"])
        wall_t = float(bowl["wall_t"])
        z0, z1 = float(bowl["z0"]), float(bowl["z1"])
        floor_z = z0 + min(0.012, 0.25 * (z1 - z0))
        color = tuple(int(v) for v in bowl.get("color", (210, 195, 175)))
        rx_in = max(0.01, rx - wall_t)
        ry_in = max(0.01, ry - wall_t)

        # Sample dense ray march near the bowl AABB for crisp rim + inner wall + floor geometry
        t_lo = max(0.05, float(np.linalg.norm(o - np.array([bx, by, 0.5 * (z0 + z1)]))) - max(rx, ry, z1 - z0) - 0.15)
        t_hi = float(np.linalg.norm(o - np.array([bx, by, 0.5 * (z0 + z1)]))) + max(rx, ry, z1 - z0) + 0.15
        # Intersect outer box first to restrict work
        o_b = o - np.array([bx, by, 0.5 * (z0 + z1)])
        half_b = np.array([rx + 0.005, ry + 0.005, 0.5 * (z1 - z0) + 0.005])
        inv_d = np.where(np.abs(d_w) > 1e-9, 1.0 / np.where(np.abs(d_w) > 1e-9, d_w, 1.0), 1e12)
        tb0 = (-half_b - o_b) * inv_d
        tb1 = (half_b - o_b) * inv_d
        te = np.maximum(np.max(np.minimum(tb0, tb1), axis=-1), t_lo)
        tx = np.minimum(np.min(np.maximum(tb0, tb1), axis=-1), t_hi)
        cand = tx > te
        ys_c, xs_c = np.nonzero(cand)
        if len(ys_c) > 0:
            n_steps = 96
            ts_grid = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)[None, :]
            te_c = te[ys_c, xs_c][:, None]
            tx_c = tx[ys_c, xs_c][:, None]
            t_s = te_c + ts_grid * (tx_c - te_c)
            dc = d_w[ys_c, xs_c]
            px = o[0] + t_s * dc[:, 0:1] - bx
            py = o[1] + t_s * dc[:, 1:2] - by
            pz = o[2] + t_s * dc[:, 2:3]
            in_outer = ((px / rx) ** 2 + (py / ry) ** 2 <= 1.0) & (pz >= z0) & (pz <= z1)
            in_cavity = ((px / rx_in) ** 2 + (py / ry_in) ** 2 < 1.0) & (pz > floor_z)
            solid = in_outer & (~in_cavity)
            any_hit = np.any(solid, axis=1)
            if np.any(any_hit):
                first_k = np.argmax(solid[any_hit], axis=1)
                t_best = t_s[any_hit, first_k]
                yy = ys_c[any_hit]
                xx = xs_c[any_hit]
                closer = t_best < depth[yy, xx]
                yy, xx, t_best = yy[closer], xx[closer], t_best[closer]
                depth[yy, xx] = t_best
                rgb[yy, xx] = color
                label_id[yy, xx] = oid

    depth_f32 = np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)
    masks = {name: (label_id == idx) for idx, name in enumerate(names)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_f32,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        sensor_clock_id="sim",
        observation_ns=observation_ns,
    )
    return frame, masks


def test_v4110_es_isv_reach_spec_validation_and_rim_pinch_comfort() -> None:
    """Close hollow bowl escapes <0.21 m inner base singularity and honors preferred_reach_range_m."""
    # 1. ReachCapabilitySpec round-trip & validation
    spec = ReachCapabilitySpec(base_xy_m=(0.0, 0.0), r_vertical_max_m=0.50, preferred_reach_range_m=(0.26, 0.40))
    payload = spec.to_payload()
    assert payload["preferred_reach_range_m"] == [0.26, 0.40]
    assert ReachCapabilitySpec.from_payload(payload) == spec
    with pytest.raises(ValueError):
        ReachCapabilitySpec.from_payload({"preferred_reach_range_m": [0.40, 0.25]})
    with pytest.raises(ValueError):
        ReachCapabilitySpec.from_payload({"preferred_reach_range_m": [-0.05, 0.30]})

    # 2. Close bowl at r = 0.28 m (rim_radius = 0.10 m -> inner rim at r = 0.18 m < 0.21 m singularity!)
    bowl_close = {"name": "pot", "cx": 0.28, "cy": 0.0, "rx": 0.105, "ry": 0.100, "wall_t": 0.010, "z0": 0.0, "z1": 0.125}
    f1, _ = _render_boxes_and_bowls(
        "cam_top",
        cam_pos=(0.28, -0.18, 0.68),
        target=(0.28, 0.0, 0.06),
        elliptical_bowls=[bowl_close],
        observation_ns=1_000_000,
    )
    f2, _ = _render_boxes_and_bowls(
        "cam_side",
        cam_pos=(0.02, -0.26, 0.52),
        target=(0.28, 0.0, 0.06),
        elliptical_bowls=[bowl_close],
        observation_ns=1_000_000,
    )

    # 3. Very close bowl at r = 0.20 m (inner rim at 0.10 m, outer rim at 0.30 m)
    bowl_vclose = {"name": "vclose_pot", "cx": 0.20, "cy": 0.0, "rx": 0.105, "ry": 0.100, "wall_t": 0.010, "z0": 0.0, "z1": 0.125}
    fv1, _ = _render_boxes_and_bowls(
        "cam_top",
        cam_pos=(0.20, -0.18, 0.68),
        target=(0.20, 0.0, 0.06),
        elliptical_bowls=[bowl_vclose],
        observation_ns=2_000_000,
    )
    fv2, _ = _render_boxes_and_bowls(
        "cam_side",
        cam_pos=(-0.05, -0.26, 0.52),
        target=(0.20, 0.0, 0.06),
        elliptical_bowls=[bowl_vclose],
        observation_ns=2_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        sc = client.open_scene("es_isv_close_bowl")
        sc.writer.ingest_frames(
            [f1, f2],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )

        # 1. Without preferred_reach_range_m: zero hardcoded 0.22 m cutoff so compact desktop arms
        #    (e.g. SO-101) can legitimately pick near-side arcs inside 0.14-0.22 m!
        aff_none = sc.queries.propose_contacts("pot", ContactProposalParams(seed_world_xyz_m=(0.28, 0.0, 0.06), gripper_override=GripperSpec(max_jaw_width_m=0.095, open_jaw_span_m=0.095), reach_override=ReachCapabilitySpec(base_xy_m=(0.0, 0.0), r_vertical_max_m=0.50, open_jaw_span_m=0.095), support_plane_z_m=0.0))
        assert_unverified_contact(aff_none)
        best_none = aff_none.candidates[0]
        assert best_none["grasp_mode"] == "rim_pinch", best_none
        r_none = math.hypot(best_none["grasp_xyz_m"][0], best_none["grasp_xyz_m"][1])
        assert r_none <= 0.23, f"Without preferred_reach_range_m, near-side rim should remain selectable, got r={r_none:.4f} m"

        # 2. Explicit Franka/UR-style preferred_reach_range_m=(0.26, 0.42) steers rim_pinch cleanly out of <0.22 m!
        aff_pref = sc.queries.propose_contacts("pot", ContactProposalParams(seed_world_xyz_m=(0.28, 0.0, 0.06), gripper_override=GripperSpec(max_jaw_width_m=0.095, open_jaw_span_m=0.095), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.50,
                preferred_reach_range_m=(0.26, 0.42),
                open_jaw_span_m=0.095,
            ), support_plane_z_m=0.0))
        assert_unverified_contact(aff_pref)
        assert aff_pref.metrics["preferred_reach_range_m"] == [0.26, 0.42]
        best_pref = aff_pref.candidates[0]
        assert best_pref["grasp_mode"] == "rim_pinch"
        r_pref = math.hypot(best_pref["grasp_xyz_m"][0], best_pref["grasp_xyz_m"][1])
        assert 0.25 <= r_pref <= 0.42, f"Expected rim_pinch inside [0.26, 0.42] m, got r={r_pref:.4f} m"

        # 3. Very close bowl (center r=0.20 m, inner rim 0.10 m, outer rim 0.30 m):
        #    robot declaring preferred_reach_range_m=(0.24, 0.40) escapes to outer arc >= 0.24 m,
        #    while a desktop arm declaring preferred_reach_range_m=(0.14, 0.22) selects the compact near-mid arc!
        sc_vc = client.open_scene("es_isv_very_close_bowl")
        sc_vc.writer.ingest_frames(
            [fv1, fv2],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        aff_large = sc_vc.queries.propose_contacts("vclose_pot", ContactProposalParams(seed_world_xyz_m=(0.20, 0.0, 0.06), gripper_override=GripperSpec(max_jaw_width_m=0.095, open_jaw_span_m=0.095), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.50,
                preferred_reach_range_m=(0.24, 0.40),
                open_jaw_span_m=0.095,
            ), support_plane_z_m=0.0))
        assert_unverified_contact(aff_large)
        r_large = math.hypot(aff_large.candidates[0]["grasp_xyz_m"][0], aff_large.candidates[0]["grasp_xyz_m"][1])
        assert r_large >= 0.24, f"Expected preferred_reach_range_m=(0.24,0.40) to pick outer arc >=0.24 m, got r={r_large:.4f} m"

        aff_desktop = sc_vc.queries.propose_contacts("vclose_pot", ContactProposalParams(seed_world_xyz_m=(0.20, 0.0, 0.06), gripper_override=GripperSpec(max_jaw_width_m=0.095, open_jaw_span_m=0.095), reach_override=ReachCapabilitySpec(
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.32,
                preferred_reach_range_m=(0.14, 0.22),
                open_jaw_span_m=0.095,
            ), support_plane_z_m=0.0))
        assert_unverified_contact(aff_desktop)
        r_desk = math.hypot(aff_desktop.candidates[0]["grasp_xyz_m"][0], aff_desktop.candidates[0]["grasp_xyz_m"][1])
        assert 0.13 <= r_desk <= 0.23, f"Expected desktop arm preferred range [0.14,0.22] m, got r={r_desk:.4f} m"
    finally:
        client.close()


def test_jaw_axis_xyz_contact_modes_planar_push_and_bimanual_pair_proposals() -> None:
    """AffordanceProposal exposes unit jaw_axis_xyz; geometric contact_modes reject NLP verbs; planar_push & bimanual pair synthesis work."""
    from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd

    assert validate_contact_mode("handle_wrap") == "handle_wrap"
    assert validate_contact_mode("planar_push") == "planar_push"
    assert validate_contact_mode("normal_press") == "normal_press"
    for verb in ("pull", "pull_open", "slide", "push"):
        with pytest.raises(ValueError, match="Unsupported contact_mode"):
            validate_contact_mode(verb)

    svc, _, scene = open_in_process_scene("cap_p0_p2_aff")
    try:
        boxes = [
            {"id": "small_bar", "bounds": (-0.18, -0.08, -0.02, 0.02, 0.0, 0.045), "rgb": (220, 80, 50)},
            {"id": "wide_block", "bounds": (0.04, 0.22, -0.08, 0.08, 0.0, 0.075), "rgb": (65, 165, 95)},
        ]
        f_a, m_a = render_box_scene_rgbd(
            camera_id="cam_a",
            cam_pos=(-0.22, -0.45, 0.62),
            target=(0.0, 0.0, 0.03),
            boxes=boxes,
            width=220,
            height=180,
            fx=250.0,
            fy=250.0,
            observation_ns=1_000_000_000,
        )
        f_b, m_b = render_box_scene_rgbd(
            camera_id="cam_b",
            cam_pos=(0.24, 0.42, 0.62),
            target=(0.0, 0.0, 0.03),
            boxes=boxes,
            width=220,
            height=180,
            fx=250.0,
            fy=250.0,
            observation_ns=1_000_000_000,
        )
        scene.writer.ingest_frames(
            [f_a, f_b],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_a", mask_bool_hw=m_a["small_bar"], entity_id_hint="small_bar"),
                EntityMaskHint2D(camera_id="cam_b", mask_bool_hw=m_b["small_bar"], entity_id_hint="small_bar"),
                EntityMaskHint2D(camera_id="cam_a", mask_bool_hw=m_a["wide_block"], entity_id_hint="wide_block"),
                EntityMaskHint2D(camera_id="cam_b", mask_bool_hw=m_b["wide_block"], entity_id_hint="wide_block"),
            ],
        )

        # 1. jaw_axis_xyz present, unit length, orthogonal to approach_axis_xyz, matches T[:3, 0]
        aff = scene.queries.propose_contacts("small_bar", ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.085)))
        assert aff.status == "ready" and aff.best_candidate is not None
        p = aff.best_candidate
        assert "jaw_axis_xyz" in p and p["jaw_axis_xyz"] is not None
        j_ax = np.asarray(p["jaw_axis_xyz"], dtype=np.float64)
        a_ax = np.asarray(p["approach_axis_xyz"], dtype=np.float64)
        T = np.asarray(p["grasp_pose_4x4"], dtype=np.float64)
        assert np.linalg.norm(j_ax) == pytest.approx(1.0, abs=1e-4)
        assert abs(float(np.dot(j_ax, a_ax))) < 1e-4
        assert np.allclose(j_ax, T[:3, 0], atol=1e-4)

        # 2. Pure-3D planar push contact opposite push_target_xy_m
        aff_push = scene.queries.propose_contacts("small_bar", ContactProposalParams(contact_mode="planar_push", push_target_xy_m=(0.05, 0.0)))
        assert_unverified_contact(aff_push)
        assert aff_push.best_candidate is not None
        pp = aff_push.best_candidate
        assert pp["affordance_type"] == "planar_push" and pp["grasp_mode"] == "planar_push"
        assert pp["approach_axis_xyz"][0] > 0.95
        assert pp["grasp_xyz_m"][0] < -0.14  # Back face opposite +X push target
        assert pp["pregrasp_xyz_m"][0] < pp["grasp_xyz_m"][0]

        # 3. Opposing bimanual pair proposals when ungraspable_exceeds_jaw_width=True
        aff_wide = scene.queries.propose_contacts("wide_block", ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.060)))
        assert aff_wide.status == "insufficient_grasp_geometry", aff_wide
        assert aff_wide.ungraspable_exceeds_jaw_width is True
        bi_pairs = aff_wide.metrics.get("bimanual_pair_proposals")
        assert isinstance(bi_pairs, list) and len(bi_pairs) >= 1, aff_wide.metrics
        bp0 = bi_pairs[0]
        assert bp0["separation_m"] >= 0.12
        assert np.dot(bp0["left_approach_axis_xyz"], bp0["right_approach_axis_xyz"]) == pytest.approx(-1.0, abs=1e-3)
    finally:
        svc.shutdown()


def test_flat_beveled_object_lower_skirt_never_false_blocks_lateral_jaw_clearance() -> None:
    """An isolated flat object's <=8 mm lower skirt/bevel must not false-block assess_grasp_geometry, while real neighbors still block."""
    from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd

    # Isolated flat utensil-like object: 24 mm tall narrow body + 6 mm tall outer bevel/skirt
    # (below geometry.py's 8 mm entity_mask cutoff, so skirt stays outside entity_mask!).
    # With grasp_depth_below_top_m=0.015 -> safe_grasp_z = max(0.009, 0.008) = 0.009 m ->
    # safe_grasp_z - 0.010 = -0.001 m < 0.006 m skirt! Must NOT trigger lateral_jaw_clearance_blocked!
    bevel_boxes = [
        {"id": "flat_core", "bounds": (-0.012, 0.012, -0.012, 0.012, 0.0, 0.024), "rgb": (205, 195, 180)},
        {"id": "flat_skirt", "bounds": (-0.036, 0.036, -0.036, 0.036, 0.0, 0.006), "rgb": (195, 185, 170)},
    ]
    f0, m0 = render_box_scene_rgbd(
        camera_id="cam_top",
        cam_pos=(0.0, -0.35, 0.58),
        target=(0.0, 0.0, 0.012),
        boxes=bevel_boxes,
        width=220,
        height=180,
        fx=250.0,
        fy=250.0,
        observation_ns=1_000_000_000,
    )
    svc, _, scene = open_in_process_scene("flat_skirt_jaw_clear")
    try:
        scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=m0["flat_core"] | m0["flat_skirt"], entity_id_hint="flat_utensil"),
            ],
        )
        res = scene.queries.propose_contacts("flat_utensil", ContactProposalParams(seed_world_xyz_m=(0.0, 0.0, 0.012), entity_mask_by_camera={"cam_top": m0["flat_core"] | m0["flat_skirt"]}, gripper_override=GripperSpec(max_jaw_width_m=0.080, finger_thickness_m=0.012), include_grasp_geometry=True))
        assert res.status == "ready", res
        assert res.grasp_geometry is not None and res.grasp_geometry["status"] == "ready", res.grasp_geometry

        # Stress low-clearance skirt threshold directly on SpatialRelationEvaluator.assess_grasp_geometry
        ev = svc._scenes[scene.scene_id].evaluator
        gg = ev.assess_grasp_geometry(
            "flat_utensil",
            seed_world_xyz_m=(0.0, 0.0, 0.012),
            entity_mask_by_camera={"cam_top": m0["flat_core"] | m0["flat_skirt"]},
            max_jaw_width_m=0.080,
            finger_thickness_m=0.012,
            grasp_depth_below_top_m=0.015,
            min_support_clearance_m=0.008,
        )
        assert gg.decision == "ready", gg
        assert gg.jaw_clearance_m is not None and gg.jaw_clearance_m >= 0.004

        # Control: compact 24x24 mm flat object surrounded on all sides at 18 mm by 35 mm walls -> MUST block!
        walled_boxes = [
            {"id": "flat_sq", "bounds": (-0.012, 0.012, -0.012, 0.012, 0.0, 0.024), "rgb": (205, 195, 180)},
            {"id": "wall_pos", "bounds": (-0.05, 0.05, 0.018, 0.050, 0.0, 0.035), "rgb": (80, 120, 190)},
            {"id": "wall_neg", "bounds": (-0.05, 0.05, -0.050, -0.018, 0.0, 0.035), "rgb": (80, 120, 190)},
            {"id": "wall_x1", "bounds": (0.018, 0.050, -0.050, 0.050, 0.0, 0.035), "rgb": (80, 120, 190)},
            {"id": "wall_x0", "bounds": (-0.050, -0.018, -0.050, 0.050, 0.0, 0.035), "rgb": (80, 120, 190)},
        ]
        f1, m1 = render_box_scene_rgbd(
            camera_id="cam_top",
            cam_pos=(0.0, -0.35, 0.58),
            target=(0.0, 0.0, 0.012),
            boxes=walled_boxes,
            width=220,
            height=180,
            fx=250.0,
            fy=250.0,
            observation_ns=2_000_000_000,
        )
        scene.writer.ingest_frames(
            [f1],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=m1["flat_sq"], entity_id_hint="flat_sq"),
            ],
        )
        res_blk = scene.queries.propose_contacts("flat_sq", ContactProposalParams(seed_world_xyz_m=(0.0, 0.0, 0.012), entity_mask_by_camera={"cam_top": m1["flat_sq"]}, gripper_override=GripperSpec(max_jaw_width_m=0.080, finger_thickness_m=0.012), include_grasp_geometry=True))
        assert res_blk.grasp_geometry is not None and res_blk.grasp_geometry["status"] == "blocked", res_blk.grasp_geometry
        assert res_blk.grasp_geometry["reason"] == "lateral_jaw_clearance_blocked_by_neighboring_obstacle"

        gg_blk = ev.assess_grasp_geometry(
            "flat_sq",
            seed_world_xyz_m=(0.0, 0.0, 0.012),
            entity_mask_by_camera={"cam_top": m1["flat_sq"]},
            max_jaw_width_m=0.080,
            finger_thickness_m=0.012,
            grasp_depth_below_top_m=0.015,
            min_support_clearance_m=0.008,
        )
        assert gg_blk.decision == "blocked", gg_blk
        assert gg_blk.reason == "lateral_jaw_clearance_blocked_by_neighboring_obstacle"
    finally:
        svc.shutdown()


def test_overhang_horizontal_side_approach_and_handle_side_radial_es_oun() -> None:
    """Regression for es-oun: objects under overhangs get collision-free horizontal 6-DoF grasps while fully boxed objects stay blocked."""
    from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd

    svc, client, sc = open_in_process_scene("es_oun_overhang")
    try:
        # 1. Vertical object sitting directly underneath a low shelf/brew-head overhang (blocks vertical -Z, open in front -Y/+X)
        overhang_boxes = [
            {"id": "target_cup", "bounds": (-0.028, 0.028, -0.028, 0.028, 0.0, 0.110), "rgb": (210, 155, 95)},
            {"id": "shelf_overhang", "bounds": (-0.10, 0.10, -0.10, 0.10, 0.135, 0.210), "rgb": (60, 65, 72)},
        ]
        f_front, m_front = render_box_scene_rgbd(
            camera_id="cam_front",
            cam_pos=(0.0, -0.45, 0.12),
            target=(0.0, 0.0, 0.06),
            boxes=overhang_boxes,
            width=220,
            height=180,
            fx=240.0,
            fy=240.0,
            observation_ns=1_000_000_000,
        )
        f_side, m_side = render_box_scene_rgbd(
            camera_id="cam_side",
            cam_pos=(0.45, -0.18, 0.12),
            target=(0.0, 0.0, 0.06),
            boxes=overhang_boxes,
            width=220,
            height=180,
            fx=240.0,
            fy=240.0,
            observation_ns=1_000_000_000,
        )
        sc.writer.ingest_frames(
            [f_front, f_side],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_front["target_cup"], entity_id_hint="target_cup"),
                EntityMaskHint2D(camera_id="cam_side", mask_bool_hw=m_side["target_cup"], entity_id_hint="target_cup"),
            ],
        )
        res = sc.queries.propose_contacts("target_cup", ContactProposalParams(contact_mode="auto", gripper_override=GripperSpec(max_jaw_width_m=0.090, finger_thickness_m=0.012)))
        assert res.status == "ready", res
        assert res.best_candidate is not None
        assert res.best_candidate["approach_mode"] == "side_radial", res.best_candidate
        app = res.best_candidate["approach_axis_xyz"]
        assert abs(float(app[2])) < 0.2, f"Expected horizontal side approach under overhang, got {app}"
        p4 = np.asarray(res.best_candidate["grasp_pose_4x4"], dtype=np.float64)
        assert p4.shape == (4, 4) and abs(float(np.linalg.det(p4[:3, :3])) - 1.0) < 1e-4

        # 2. Control: object enclosed by overhang + 4 tight surrounding walls MUST remain blocked/unknown (never fabricated)
        sc_blk = client.open_scene("es_oun_enclosed")
        enclosed_boxes = [
            {"id": "boxed_obj", "bounds": (-0.025, 0.025, -0.025, 0.025, 0.0, 0.100), "rgb": (210, 155, 95)},
            {"id": "roof", "bounds": (-0.09, 0.09, -0.09, 0.09, 0.125, 0.180), "rgb": (60, 65, 72)},
            {"id": "w_front", "bounds": (-0.09, 0.09, -0.075, -0.040, 0.0, 0.125), "rgb": (70, 90, 130)},
            {"id": "w_back", "bounds": (-0.09, 0.09, 0.040, 0.075, 0.0, 0.125), "rgb": (70, 90, 130)},
            {"id": "w_left", "bounds": (-0.075, -0.040, -0.075, 0.075, 0.0, 0.125), "rgb": (70, 90, 130)},
            {"id": "w_right", "bounds": (0.040, 0.075, -0.075, 0.075, 0.0, 0.125), "rgb": (70, 90, 130)},
        ]
        f_b, m_b = render_box_scene_rgbd(
            camera_id="cam_front",
            cam_pos=(0.0, -0.45, 0.12),
            target=(0.0, 0.0, 0.06),
            boxes=enclosed_boxes,
            width=220,
            height=180,
            fx=240.0,
            fy=240.0,
            observation_ns=2_000_000_000,
        )
        sc_blk.writer.ingest_frames(
            [f_b],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_b["boxed_obj"], entity_id_hint="boxed_obj")],
        )
        res_blk = sc_blk.queries.propose_contacts("boxed_obj", ContactProposalParams(contact_mode="auto", seed_world_xyz_m=(0.0, 0.0, 0.05), gripper_override=GripperSpec(max_jaw_width_m=0.090, finger_thickness_m=0.012)))
        assert res_blk.status in ("blocked", "unknown"), res_blk
        assert not res_blk.candidates
    finally:
        svc.shutdown()


def test_handle_wrap_and_keep_upright_horizontal_side_grasp_respects_max_tilt_rad() -> None:
    """Regression from realman-midair-pour-v3:
    1. Horizontal side grasps under `handle_wrap` / `keep_upright=True` measure tilt from horizontal (`abs(asin(az))`),
       so tight `max_tilt_rad=0.08` preserves level side approaches instead of treating them as 90-deg top-down tilts.
    2. When `max_tilt_rad` eliminates all surviving jaw-feasible proposals (e.g., `contact_mode='auto', keep_upright=False`),
       the verdict honestly reports `decision='blocked', reason='all_grasp_proposals_filtered_by_max_tilt_rad'`
       with `ungraspable_exceeds_jaw_width=False` instead of misreporting jaw-width overflow.
    """
    from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd

    svc, _client, sc = open_in_process_scene("es_side_tilt_upright")
    try:
        overhang_boxes = [
            {"id": "carafe_like", "bounds": (-0.028, 0.028, -0.028, 0.028, 0.0, 0.110), "rgb": (210, 155, 95)},
            {"id": "dripper_overhang", "bounds": (-0.10, 0.10, -0.10, 0.10, 0.135, 0.210), "rgb": (60, 65, 72)},
        ]
        f_front, m_front = render_box_scene_rgbd(
            camera_id="cam_front", cam_pos=(0.0, -0.45, 0.12), target=(0.0, 0.0, 0.06),
            boxes=overhang_boxes, width=220, height=180, fx=240.0, fy=240.0, observation_ns=1_000_000_000,
        )
        f_side, m_side = render_box_scene_rgbd(
            camera_id="cam_side", cam_pos=(0.45, -0.18, 0.12), target=(0.0, 0.0, 0.06),
            boxes=overhang_boxes, width=220, height=180, fx=240.0, fy=240.0, observation_ns=1_000_000_000,
        )
        sc.writer.ingest_frames(
            [f_front, f_side],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_front["carafe_like"], entity_id_hint="carafe_like", concept_label="vessel", observed_instance_mask=True),
                EntityMaskHint2D(camera_id="cam_side", mask_bool_hw=m_side["carafe_like"], entity_id_hint="carafe_like", concept_label="vessel", observed_instance_mask=True),
            ],
        )

        # A plain cuboid below an overhang has no observed handle.
        handle = sc.queries.propose_contacts("carafe_like", ContactProposalParams(contact_mode="handle_wrap", keep_upright=True))
        assert not handle.candidates
        assert handle.metrics.get("used_entity_mask") is True, handle
        assert handle.status == "unknown" and handle.reobservation_hint

        # Body contact preserves the horizontal approach under the same tilt constraint.
        res_ok = sc.queries.propose_contacts("carafe_like", ContactProposalParams(contact_mode="antipodal", keep_upright=True, max_tilt_rad=0.08, gripper_override=GripperSpec(max_jaw_width_m=0.090, finger_thickness_m=0.012)))
        assert res_ok.status == "ready" and len(res_ok.candidates) >= 1, res_ok
        assert abs(float(res_ok.best_candidate["approach_axis_xyz"][2])) <= 0.08 + 1e-4
        corridors = set()
        for candidate in res_ok.candidates:
            approach = candidate["approach_clearance"]
            assert approach["candidate_id"] == candidate["candidate_id"]
            measured = np.subtract(approach["target_xyz_m"], approach["start_xyz_m"])
            planned = np.subtract(candidate["grasp_xyz_m"], candidate["pregrasp_xyz_m"])
            assert np.dot(measured, planned) > .99 * np.linalg.norm(measured) * np.linalg.norm(planned)
            corridors.add(tuple(approach["start_xyz_m"]))
        assert len(corridors) > 1
        opening = res_ok.best_candidate
        assert opening["required_jaw_width_m"] == pytest.approx(opening["measured_contact_span_m"] + .008)
        assert opening["preferred_open_jaw_width_m"] == pytest.approx(opening["measured_contact_span_m"] + .014)
        from evidencescene import ContactCandidateBinding

        replay = sc.queries.check_clearance(ContactCandidateBinding(opening["candidate_id"], res_ok.cursor))
        assert replay.status == "clear"
        assert opening["suggested_open_jaw_width_m"] == pytest.approx(replay.excluded_contact_region["open_jaw_span_m"], abs=0.5e-6)
        assert opening["required_jaw_width_m"] <= opening["suggested_open_jaw_width_m"] <= .09


        # Negative control: auto + keep_upright=False + max_tilt_rad=0.08 enforces top-down tilt and reports honest reason
        res_filt = sc.queries.propose_contacts("carafe_like", ContactProposalParams(contact_mode="auto", keep_upright=False, max_tilt_rad=0.08, gripper_override=GripperSpec(max_jaw_width_m=0.090, finger_thickness_m=0.012)))
        assert res_filt.status == "blocked", res_filt
        assert res_filt.reason == "all_grasp_proposals_filtered_by_max_tilt_rad", res_filt
        assert res_filt.ungraspable_exceeds_jaw_width is False
        assert int((res_filt.metrics or {}).get("rejected_max_tilt_rad", 0)) >= 1
    finally:
        svc.shutdown()


def test_occluded_back_vessel_directional_protruding_handle_detection() -> None:
    """`sira-zzc`: partially back-occluded carafe/vessel detects narrow protruding handle lobe (-X) while rejecting bare cylinders & boxes."""
    from evidencescene.affordance.parts import detect_protruding_handle_geometry

    pitch = 0.003
    gx0, gy0 = 0.44, 0.14
    nx, ny = 70, 70
    xs = gx0 + (np.arange(nx)[:, None] + 0.5) * pitch
    ys = gy0 + (np.arange(ny)[None, :] + 0.5) * pitch

    # 1. Back-occluded vessel body (x in [0.515, 0.585], diameter 110mm) + protruding -X handle (x in [0.474, 0.515], width 20mm)
    cx_b, cy_b = 0.568, 0.240
    body = ((xs - cx_b) ** 2 + (ys - cy_b) ** 2 <= 0.055 ** 2) & (xs <= 0.585)
    handle = (xs >= 0.474) & (xs <= 0.518) & (np.abs(ys - 0.258) <= 0.010)
    mask_carafe = body | handle
    zmax_carafe = np.where(mask_carafe, 1.025, 0.861)
    h_res = detect_protruding_handle_geometry(
        zmax_carafe, mask_carafe, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=0.861,
    )
    assert h_res is not None and h_res.is_detected is True, h_res
    assert h_res.handle_direction_xy[0] < -0.9 and abs(h_res.handle_direction_xy[1]) < 0.25
    assert abs(h_res.handle_center_xyz_m[0] - 0.484) < 0.012
    assert abs(h_res.handle_center_xyz_m[1] - 0.258) < 0.010
    assert h_res.handle_width_m <= 0.036

    # 2. Negative control A: bare small cup/cylinder (diameter 66mm, no handle) -> is_detected=False
    mask_cup = ((xs - 0.525) ** 2 + (ys - 0.240) ** 2 <= 0.033 ** 2)
    h_cup = detect_protruding_handle_geometry(
        np.where(mask_cup, 1.02, 0.861), mask_cup, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=0.861,
    )
    assert h_cup is None or h_cup.is_detected is False, h_cup

    # 3. Negative control B: symmetric rectangular box (110mm x 110mm) -> is_detected=False
    mask_box = (np.abs(xs - 0.540) <= 0.055) & (np.abs(ys - 0.240) <= 0.055)
    h_box = detect_protruding_handle_geometry(
        np.where(mask_box, 1.02, 0.861), mask_box, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=0.861,
    )
    assert h_box is None or h_box.is_detected is False, h_box







def test_sparse_convex_cube_corner_is_not_a_protruding_handle():
    from evidencescene.affordance.parts import detect_protruding_handle_geometry

    x, y = np.indices((43, 43))
    square = (x >= 1) & (x <= 41) & (y >= 1) & (y <= 41)
    # A 12 cm square with fewer measured cells along one edge.
    samples = np.random.default_rng(17).random(square.shape) < (0.2 + 0.4 * x / 42)
    measured = square & samples
    feature = detect_protruding_handle_geometry(
        np.where(measured, 0.12, 0), measured, gx0=0, gy0=0, pitch_m=0.003, support_plane_z_m=0,
    )
    assert feature is None or not feature.is_detected


def test_handle_reobservation_discloses_simultaneous_views_and_preserves_the_sole_witness():
    """es-7sd: one camera must not be cycled between mutually incompatible pad faces."""
    from types import SimpleNamespace

    from evidencescene.affordance.handle_reobservation import _handle_contact_reobservation

    handle = SimpleNamespace(handle_center_xyz_m=(0.50, 0.0, 0.30), handle_direction_xy=(1.0, 0.0),
                             handle_width_m=0.030)

    def view(camera_id, position, role="mobile"):
        return SimpleNamespace(camera_id=camera_id, camera_role=role, camera_position_m=position)

    # Side -1 is witnessed by `observer` alone; `standby` is closer to nothing but can see the missing side.
    witnesses = [{"-1": ["observer"]}]
    observer, standby = view("observer", (0.50, -0.569, 0.335)), view("standby", (0.50, 1.149, 0.335))
    plan = _handle_contact_reobservation("carafe", handle, witnesses, {"observer": observer, "standby": standby})
    assert plan.camera_id == "standby", plan  # the sole witness of the observed face is preserved
    assert plan.viewpoint is not None and plan.region_id == "carafe:handle_contact_side_+1"
    assert plan.unobserved_centroid is not None
    assert plan.missing_evidence == ("opposing_handle_contact_surface_side_+1:carafe",)
    assert "same scene cursor" in plan.advice and plan.repositioning_supported is True

    # With only the sole witness movable, moving it would discard the face it already sees.
    alone = _handle_contact_reobservation("carafe", handle, witnesses, {"observer": observer})
    assert alone.camera_id is None and alone.viewpoint is None
    assert "would discard" in alone.advice and alone.repositioning_supported is True

    # Nothing witnessed yet: the nearest movable camera is recommended for the first missing face.
    both = _handle_contact_reobservation("carafe", handle, [{}], {"observer": observer, "standby": standby})
    assert both.camera_id == "observer"
    # The remaining camera/side pairs stay available as ranked alternatives for an unreachable driver.
    assert {a.camera_id for a in both.alternatives} == {"observer", "standby"}
    assert all(a.viewpoint_xyz_m is not None and a.reposition_distance_m >= 0.0 for a in both.alternatives)
    assert "does not certify reachability" in both.advice
    assert both.missing_evidence == (
        "opposing_handle_contact_surface_side_-1:carafe", "opposing_handle_contact_surface_side_+1:carafe")

    # No movable camera at all is typed unavailability, not a fabricated recommendation.
    fixed = _handle_contact_reobservation("carafe", handle, witnesses, {"head": view("head", (0.0, 0.0, 1.0), "head")})
    assert fixed.camera_id is None and fixed.viewpoint is None
    assert fixed.repositioning_supported is False and "No movable calibrated camera" in fixed.advice


def test_handle_reobservation_refuses_a_viewpoint_when_the_pad_space_is_occupied():
    """After a grasp the pads fill the outward space, so no view can witness that contact face."""
    from types import SimpleNamespace

    from evidencescene.affordance.handle_reobservation import _handle_contact_reobservation

    handle = SimpleNamespace(handle_center_xyz_m=(0.50, 0.0, 0.30), handle_direction_xy=(1.0, 0.0),
                             handle_width_m=0.030)
    view = SimpleNamespace(camera_id="wrist", camera_role="wrist", camera_position_m=(0.50, 0.40, 0.335))

    plan = _handle_contact_reobservation("carafe", handle, [{"-1": ["wrist"]}], {"wrist": view},
                                         occupied_sides=[[-1, 1]])
    assert plan.occupied_missing is True
    assert plan.camera_id is None and plan.viewpoint is None
    assert "already occupied" in plan.advice and "verify the hold" in plan.advice

    # A side whose pad space is still open keeps an actionable recommendation.
    open_side = _handle_contact_reobservation("carafe", handle, [{}], {"wrist": view}, occupied_sides=[[-1]])
    assert open_side.occupied_missing is False and open_side.camera_id == "wrist"
