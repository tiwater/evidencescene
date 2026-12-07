"""EvidenceScene v4.3 test suite: Tall-Object Parallax, Reach-Constrained Drop Slots & Mask/Polygon Receptacles.

Verifies over ``SceneClient.in_process`` and live ``SceneHTTPServer`` (both POSIX SHM and binary wire):
- P0-1: Tall standing-object 3D base-contact & shaft-axis estimation + parallax-corrected ``pinch_z``
  localization on vertical cylinders, leaning shafts, and thin standing cartons (zero overshoot), plus
  ``parallax_correction=False`` opt-out.
- P0-2: Workspace-reach-constrained ``propose_drop_slots`` with ``reachable_xy_bounds_m`` and
  ``reachable_circles_xy_m`` (union across arms + intersection with bounds), applying to both floor and
  ``allow_stable_stacking`` slots and failing closed with ``decision="unreachable"`` when no collision-free
  slot lies within reach.
- P1-3: Mask- and polygon-driven exact 3D ``register_receptacle`` on 45°-rotated containers, driving exact
  polygon interior containment and wall-margin distance in ``propose_drop_slots`` and polygon-masked
  volume integration in ``verify_relocation`` (ignoring objects placed in coarse AABB corners outside the
  rotated walls), plus fail-closed error on invalid/empty masks.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint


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
    T = _look_at(cam_pos, target)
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


def _rotated_bin_boxes(
    *,
    center_xy: tuple[float, float],
    outer_side_m: float,
    wall_t_m: float,
    wall_h_m: float,
    yaw_rad: float,
    floor_z_m: float = 0.0,
    col: tuple[int, int, int] = (75, 115, 175),
    tag: str = "bin",
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float, tuple[int, int, int], str]]:
    """Build 4 rotated walls + thin bottom liner for a hollow rotated square/diamond container."""
    cx, cy = center_xy
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
    half_off = 0.5 * (outer_side_m - wall_t_m)
    inner_len = outer_side_m - 2.0 * wall_t_m

    def _to_world(lx: float, ly: float) -> tuple[float, float]:
        return (cx + ca * lx - sa * ly, cy + sa * lx + ca * ly)

    out = []
    # Two full-length walls along local X (at y = +/- half_off)
    for sy in (-half_off, half_off):
        wx, wy = _to_world(0.0, sy)
        out.append(((wx, wy, floor_z_m), (outer_side_m, wall_t_m, wall_h_m), yaw_rad, col, tag))
    # Two inner-span walls along local Y (at x = +/- half_off)
    for sx in (-half_off, half_off):
        wx, wy = _to_world(sx, 0.0)
        out.append(((wx, wy, floor_z_m), (wall_t_m, inner_len, wall_h_m), yaw_rad, col, tag))
    # Thin bottom floor sheet (3 mm) so bin mask covers the whole container silhouette cleanly
    out.append(((cx, cy, floor_z_m), (inner_len, inner_len, 0.003), yaw_rad, (95, 130, 185), tag))
    return out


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
    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v43_p01_vert")
    try:
        scene.writer.ingest_frames([frame], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        states = scene.queries.entity_states()["entity_states_3d"]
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

        aff_on = scene.queries.entity_affordances(eid, parallax_correction=True)
        assert aff_on["decision"] == "ready"
        bp_on = aff_on["best_proposal"]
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

        gg_on = scene.queries.grasp_geometry(eid, parallax_correction=True)
        assert gg_on["decision"] == "ready"
        assert gg_on["parallax_corrected"] is True
        assert math.hypot(gg_on["grasp_xyz_m"][0] - true_xy[0], gg_on["grasp_xyz_m"][1] - true_xy[1]) <= 0.012

        # Opt-out parallax_correction=False disables shift and reports parallax_corrected=False
        aff_off = scene.queries.entity_affordances(eid, parallax_correction=False)
        assert aff_off["decision"] == "ready"
        assert aff_off["best_proposal"]["parallax_corrected"] is False
        err_off = math.hypot(
            aff_off["best_proposal"]["grasp_xyz_m"][0] - true_xy[0],
            aff_off["best_proposal"]["grasp_xyz_m"][1] - true_xy[1],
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
        scene_lean.writer.ingest_frames([f_lean], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        states = scene_lean.queries.entity_states()["entity_states_3d"]
        eid = next(iter(states.keys()))
        st = states[eid]
        assert st["parallax_corrected"] is True
        assert math.hypot(st["base_contact_xy_m"][0] - base_xy[0], st["base_contact_xy_m"][1] - base_xy[1]) <= 0.015
        assert st["standing_axis_xyz"][0] >= 0.20, f"Expected +x lean axis, got {st['standing_axis_xyz']}"

        aff = scene_lean.queries.entity_affordances(eid, min_grasp_depth_m=0.055, parallax_correction=True)
        assert aff["decision"] == "ready"
        bp = aff["best_proposal"]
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
        scene_carton.writer.ingest_frames([f_carton], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        states_c = scene_carton.queries.entity_states()["entity_states_3d"]
        cid = next(iter(states_c.keys()))
        st_c = states_c[cid]
        assert abs(st_c["base_contact_xy_m"][1] - carton_xy[1]) <= 0.009, (
            f"Thin carton base_contact_xy_m overshot: {st_c['base_contact_xy_m']}"
        )
        aff_c = scene_carton.queries.entity_affordances(cid, parallax_correction=True)
        assert aff_c["decision"] == "ready"
        bp_c = aff_c["best_proposal"]
        assert abs(bp_c["grasp_xyz_m"][1] - carton_xy[1]) <= 0.009, (
            f"Thin carton grasp overshot Y: {bp_c['grasp_xyz_m']}"
        )
    finally:
        client_carton.close()


def test_v43_p0_2_workspace_reach_constrained_drop_slots() -> None:
    """Reachable XY bounds & dual-arm reach circles constrain floor & stacked drop slots and fail closed as unreachable."""
    # Wide open tray/bin spanning x in [0.10, 0.42], y in [-0.14, 0.14], with obstacle on left side x in [0.14, 0.20]
    bin_walls = [
        ((0.10, 0.42, -0.14, -0.125, 0.0, 0.07), (90, 95, 110), "bin"),
        ((0.10, 0.42, 0.125, 0.14, 0.0, 0.07), (90, 95, 110), "bin"),
        ((0.10, 0.115, -0.125, 0.125, 0.0, 0.07), (90, 95, 110), "bin"),
        ((0.405, 0.42, -0.125, 0.125, 0.0, 0.07), (90, 95, 110), "bin"),
    ]
    obs_left = [((0.13, 0.21, -0.05, 0.05, 0.0, 0.055), (200, 75, 65), "left_block")]

    f_ov, _ = _render_v43_scene(
        "overhead",
        cam_pos=(0.26, 0.00, 0.85),
        target=(0.26, 0.00, 0.02),
        boxes=bin_walls + obs_left,
    )
    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v43_p02_reach")
    try:
        scene.writer.ingest_frames([f_ov], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        scene.writer.register_receptacle(
            "wide_bin",
            mode="container",
            bounds_xy_m=(0.10, 0.42, -0.14, 0.14),
            floor_z_m=0.0,
            rim_z_m=0.07,
            wall_peel_m=0.018,
        )

        # Unconstrained best slot naturally prefers the wide open far-right half (x > 0.26)
        unconstrained = scene.queries.propose_drop_slots("wide_bin", item_footprint_xy_m=(0.04, 0.04), max_slots=4)
        assert unconstrained["decision"] == "ok"
        assert unconstrained["best_slot"]["drop_xyz_m"][0] > 0.26
        assert unconstrained["metrics"]["reach_filter_applied"] is False

        # 1. Rectangular reachable_xy_bounds_m forces all slots strictly into x <= 0.25
        bounded = scene.queries.propose_drop_slots(
            "wide_bin",
            item_footprint_xy_m=(0.04, 0.04),
            max_slots=4,
            reachable_xy_bounds_m=(0.0, 0.25, -0.20, 0.20),
        )
        assert bounded["decision"] == "ok"
        assert len(bounded["slots"]) >= 1
        assert all(s["drop_xyz_m"][0] <= 0.25 + 1e-5 for s in bounded["slots"])
        assert bounded["metrics"]["reach_filter_applied"] is True
        assert bounded["metrics"]["reachable_cell_count"] > 0
        assert bounded["metrics"]["filtered_out_by_reach_count"] > 0

        # 2. Dual-arm union reachable_circles_xy_m (with min_radius_m + max_radius_m)
        circles = [
            {"center_xy_m": [0.0, -0.22], "max_radius_m": 0.34, "min_radius_m": 0.18},
            {"center_xy_m": [0.0, 0.22], "max_radius_m": 0.34, "min_radius_m": 0.18},
        ]
        dual_arm = scene.queries.propose_drop_slots(
            "wide_bin",
            item_footprint_xy_m=(0.04, 0.04),
            max_slots=4,
            reachable_circles_xy_m=circles,
        )
        assert dual_arm["decision"] == "ok"
        for s in dual_arm["slots"]:
            sx, sy = s["drop_xyz_m"][0], s["drop_xyz_m"][1]
            in_left = 0.18 - 1e-4 <= math.hypot(sx - 0.0, sy - (-0.22)) <= 0.34 + 1e-4
            in_right = 0.18 - 1e-4 <= math.hypot(sx - 0.0, sy - 0.22) <= 0.34 + 1e-4
            assert in_left or in_right, f"Slot {(sx, sy)} escaped dual-arm reach union"

        # 3. Completely unreachable cavity -> fail closed with decision="unreachable"
        unreach_far = scene.queries.propose_drop_slots(
            "wide_bin",
            item_footprint_xy_m=(0.04, 0.04),
            reachable_circles_xy_m=[{"center_xy_m": [-0.50, 0.0], "max_radius_m": 0.10}],
        )
        assert unreach_far["decision"] == "unreachable"
        assert unreach_far["slots"] == []
        assert unreach_far["metrics"]["reach_filter_applied"] is True
        assert unreach_far["metrics"]["reachable_cell_count"] == 0
        assert unreach_far["metrics"]["filtered_out_by_reach_count"] > 0

        # 4. Partially reachable bin where reachable slice is completely occupied by a flat-top block:
        #    (a) floor-only fails closed as "unreachable" (open floor exists only outside reach)
        #    (b) allow_stable_stacking=True yields a stacked slot strictly INSIDE reach!
        full_left = [((0.118, 0.25, -0.122, 0.122, 0.0, 0.045), (190, 120, 60), "flat_slab")]
        f_slab, _ = _render_v43_scene(
            "overhead",
            cam_pos=(0.26, 0.00, 0.85),
            target=(0.26, 0.00, 0.02),
            boxes=bin_walls + full_left,
            observation_ns=2_000_000,
        )
        scene.writer.ingest_frames([f_slab], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        floor_unreach = scene.queries.propose_drop_slots(
            "wide_bin",
            item_footprint_xy_m=(0.04, 0.04),
            reachable_xy_bounds_m=(0.0, 0.24, -0.20, 0.20),
            allow_stable_stacking=False,
        )
        assert floor_unreach["decision"] == "unreachable"
        assert floor_unreach["metrics"]["reachable_cell_count"] > 0
        assert floor_unreach["metrics"]["filtered_out_by_reach_count"] > 0

        stacked_reach = scene.queries.propose_drop_slots(
            "wide_bin",
            item_footprint_xy_m=(0.04, 0.04),
            reachable_xy_bounds_m=(0.0, 0.24, -0.20, 0.20),
            allow_stable_stacking=True,
            max_stack_height_m=0.14,
        )
        assert stacked_reach["decision"] == "ok"
        assert all(s["is_stacked"] is True for s in stacked_reach["slots"])
        assert all(s["drop_xyz_m"][0] <= 0.24 + 1e-5 for s in stacked_reach["slots"])
    finally:
        client.close()


def test_v43_p1_3_mask_and_polygon_exact_3d_register_receptacle() -> None:
    """45-deg rotated diamond bin registered via mask or polygon enforces exact polygon drop slots & relocation."""
    bin_ctr = (0.30, 0.00)
    outer_side = 0.24
    wall_t = 0.020
    wall_h = 0.075
    yaw = math.radians(45.0)
    bin_rot = _rotated_bin_boxes(
        center_xy=bin_ctr,
        outer_side_m=outer_side,
        wall_t_m=wall_t,
        wall_h_m=wall_h,
        yaw_rad=yaw,
    )

    f_before, masks_before = _render_v43_scene(
        "overhead",
        cam_pos=(0.30, 0.00, 0.85),
        target=(0.30, 0.00, 0.02),
        rot_boxes=bin_rot,
        observation_ns=1_000_000,
    )
    bin_mask = masks_before["bin"]
    assert int(bin_mask.sum()) > 200

    # Compute exact diamond outer vertices for polygon_xy_m parity test
    half_s = 0.5 * outer_side
    ca, sa = math.cos(yaw), math.sin(yaw)
    diamond_poly = [
        (bin_ctr[0] + ca * lx - sa * ly, bin_ctr[1] + sa * lx + ca * ly)
        for lx, ly in ((-half_s, -half_s), (half_s, -half_s), (half_s, half_s), (-half_s, half_s))
    ]

    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v43_p13_rot_bin")
    try:
        r0 = scene.writer.ingest_frames([f_before], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        before_cur = r0["cursor"]

        # 1. Register via calibrated 2D pixel mask (auto wall-peeling along rotated polygon edges!)
        reg_mask = scene.writer.register_receptacle(
            "rot_bin_mask",
            mode="container",
            mask_bool_hw=bin_mask,
            camera_id="overhead",
        )
        rec_m = reg_mask["receptacle"]
        assert rec_m["outer_polygon_xy_m"] is not None and len(rec_m["outer_polygon_xy_m"]) >= 4
        assert rec_m["interior_polygon_xy_m"] is not None and len(rec_m["interior_polygon_xy_m"]) >= 4
        assert rec_m["rim_z_m"] >= 0.060
        assert rec_m["wall_thickness_m"] >= 0.015

        # 1b. Loose/dilated mask bleeding ~3 cm onto surrounding tabletop snaps onto true raised 3D rim walls!
        from scipy import ndimage as _ndimage

        loose_mask = _ndimage.binary_dilation(bin_mask, iterations=9)
        reg_loose = scene.writer.register_receptacle(
            "rot_bin_loose_mask",
            mode="container",
            mask_bool_hw=loose_mask,
            camera_id="overhead",
        )
        rec_l = reg_loose["receptacle"]
        assert rec_l["outer_polygon_xy_m"] is not None
        assert rec_l["interior_polygon_xy_m"] is not None
        # Outer bounds stay snapped to true bin (~0.34 m diagonal span), NOT bloated by the 9-px tabletop halo
        ob_l = rec_l["outer_bounds_xy_m"]
        assert (ob_l[1] - ob_l[0]) <= 0.365 and (ob_l[3] - ob_l[2]) <= 0.365

        # 2. Register via explicit polygon_xy_m
        reg_poly = scene.writer.register_receptacle(
            "rot_bin_poly",
            mode="container",
            polygon_xy_m=diamond_poly,
        )
        rec_p = reg_poly["receptacle"]
        assert rec_p["outer_polygon_xy_m"] is not None and len(rec_p["outer_polygon_xy_m"]) == 4
        assert rec_p["interior_polygon_xy_m"] is not None and len(rec_p["interior_polygon_xy_m"]) == 4

        # 3. Empty/invalid mask fails closed with ValueError
        with pytest.raises(ValueError):
            scene.writer.register_receptacle(
                "bad_bin",
                mode="container",
                mask_bool_hw=np.zeros_like(bin_mask, dtype=bool),
                camera_id="overhead",
            )

        # 4. Drop slots strictly obey the 45°-rotated inner diamond (never spill into AABB corners!)
        for rid in ("rot_bin_mask", "rot_bin_loose_mask", "rot_bin_poly"):
            slots_v = scene.queries.propose_drop_slots(
                rid,
                item_footprint_xy_m=(0.036, 0.036),
                max_slots=6,
                packing_mode="tight",
            )
            assert slots_v["decision"] == "ok"
            assert slots_v["metrics"]["has_interior_polygon"] is True
            assert len(slots_v["slots"]) >= 4
            for s in slots_v["slots"]:
                dx = s["drop_xyz_m"][0] - bin_ctr[0]
                dy = s["drop_xyz_m"][1] - bin_ctr[1]
                # Rotate back into diamond local frame
                lx = ca * dx + sa * dy
                ly = -sa * dx + ca * dy
                assert abs(lx) <= (half_s - wall_t) + 0.005, f"Slot {s['drop_xyz_m']} violated rotated X wall (lx={lx:.4f})"
                assert abs(ly) <= (half_s - wall_t) + 0.005, f"Slot {s['drop_xyz_m']} violated rotated Y wall (ly={ly:.4f})"

        # 5. Place an object in the coarse AABB corner OUTSIDE the rotated diamond wall:
        #    AABB spans x in [0.13, 0.47], y in [-0.17, 0.17]; point (0.415, 0.115) is INSIDE the AABB
        #    and even inside the coarse interior AABB corner, but strictly OUTSIDE the rotated wall (lx=0.163 > 0.12)!
        outside_box = [((0.395, 0.435, 0.095, 0.135, 0.0, 0.055), (220, 60, 60), "corner_decoy")]
        f_outside, _ = _render_v43_scene(
            "overhead",
            cam_pos=(0.30, 0.00, 0.85),
            target=(0.30, 0.00, 0.02),
            boxes=outside_box,
            rot_boxes=bin_rot,
            observation_ns=2_000_000,
        )
        scene.writer.ingest_frames([f_outside], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        for rid in ("rot_bin_mask", "rot_bin_poly"):
            ver_out = scene.queries.verify_relocation("decoy_cube", region_id=rid, before_cursor=before_cur)
            assert ver_out["decision"] == "not_present", (
                f"Object in AABB corner outside rotated {rid} must NOT verify: {ver_out}"
            )
            assert ver_out["metrics"]["has_interior_polygon"] is True

        # 6. Place an object strictly INSIDE the rotated diamond cavity -> MUST verify!
        inside_box = [((0.275, 0.325, -0.025, 0.025, 0.003, 0.058), (60, 210, 80), "target_cube")]
        f_inside, _ = _render_v43_scene(
            "overhead",
            cam_pos=(0.30, 0.00, 0.85),
            target=(0.30, 0.00, 0.02),
            boxes=inside_box,
            rot_boxes=bin_rot,
            observation_ns=3_000_000,
        )
        scene.writer.ingest_frames([f_inside], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        for rid in ("rot_bin_mask", "rot_bin_poly"):
            ver_in = scene.queries.verify_relocation("target_cube", region_id=rid, before_cursor=before_cur)
            assert ver_in["decision"] == "verified", f"Object inside rotated {rid} should verify: {ver_in}"
            assert ver_in["added_volume_cm3"] >= 10.0
    finally:
        client.close()


@pytest.mark.parametrize("use_shm", [True, False])
def test_v43_http_daemon_and_shm_parity(use_shm: bool) -> None:
    """Full HTTP daemon + POSIX SHM / binary-wire parity for all three ES v4.3 primitives."""
    bin_rot = _rotated_bin_boxes(
        center_xy=(0.30, 0.16),
        outer_side_m=0.22,
        wall_t_m=0.018,
        wall_h_m=0.070,
        yaw_rad=math.radians(45.0),
    )
    f_ov, masks_ov = _render_v43_scene(
        "overhead",
        cam_pos=(0.30, 0.16, 0.82),
        target=(0.30, 0.16, 0.02),
        rot_boxes=bin_rot,
        observation_ns=1_000_000,
    )
    f_bot, _ = _render_v43_scene(
        "front_oblique",
        cam_pos=(0.30, -0.66, 0.24),
        target=(0.30, -0.14, 0.08),
        boxes=[((-0.40, 1.00, 0.65, 0.70, 0.0, 0.70), (200, 200, 205), "back_wall")],
        cylinders=[((0.30, -0.14, 0.0), (0.0, 0.0, 1.0), 0.030, 0.155, (50, 175, 100), "bottle")],
        observation_ns=1_000_000,
    )

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=use_shm)
        try:
            scene = client.open_scene(f"v43_http_shm_{int(use_shm)}")
            # Ingest tall bottle from single oblique view & check P0-1 over HTTP
            scene.writer.ingest_frames([f_bot], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            states = scene.queries.entity_states()["entity_states_3d"]
            bot_id = min(
                states.keys(),
                key=lambda k: math.hypot(
                    states[k]["obb"]["center_xyz_m"][0] - 0.30,
                    states[k]["obb"]["center_xyz_m"][1] - (-0.14),
                ),
            )
            assert states[bot_id]["parallax_corrected"] is True
            assert states[bot_id]["base_contact_xy_m"] is not None
            assert (
                math.hypot(states[bot_id]["base_contact_xy_m"][0] - 0.30, states[bot_id]["base_contact_xy_m"][1] - (-0.14))
                <= 0.012
            )
            aff = scene.queries.entity_affordances(bot_id, parallax_correction=True)
            assert aff["decision"] == "ready"
            assert aff["best_proposal"]["parallax_corrected"] is True

            # Ingest rotated diamond bin & register via zero-copy SHM / binary mask_bool_hw (no frames!)
            scene.writer.ingest_frames([f_ov], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            reg = scene.writer.register_receptacle(
                "rot_bin_http",
                mode="container",
                mask_bool_hw=masks_ov["bin"],
                camera_id="overhead",
            )
            assert reg["receptacle"]["outer_polygon_xy_m"] is not None
            assert reg["receptacle"]["interior_polygon_xy_m"] is not None

            # P0-2 reach-constrained drop slots over HTTP
            slots_ok = scene.queries.propose_drop_slots(
                "rot_bin_http",
                item_footprint_xy_m=(0.035, 0.035),
                reachable_xy_bounds_m=(0.0, 0.32, 0.0, 0.35),
                reachable_circles_xy_m=[{"center_xy_m": [0.0, 0.16], "max_radius_m": 0.33}],
            )
            assert slots_ok["decision"] == "ok"
            assert slots_ok["metrics"]["reach_filter_applied"] is True
            assert slots_ok["metrics"]["has_interior_polygon"] is True
            for s in slots_ok["slots"]:
                assert s["drop_xyz_m"][0] <= 0.32 + 1e-5
                assert math.hypot(s["drop_xyz_m"][0], s["drop_xyz_m"][1] - 0.16) <= 0.33 + 1e-4

            slots_unreach = scene.queries.propose_drop_slots(
                "rot_bin_http",
                item_footprint_xy_m=(0.035, 0.035),
                reachable_circles_xy_m=[{"center_xy_m": [-0.5, 0.0], "max_radius_m": 0.1}],
            )
            assert slots_unreach["decision"] == "unreachable"
            assert slots_unreach["metrics"]["reach_filter_applied"] is True
        finally:
            client.close()
