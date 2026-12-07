"""ES v4.10.1 regression tests for es-niz.

1. `reconstruct_entity_geometry_from_rgbd` Path 1 (`entity_mask_by_camera`):
   Absorbs directly 8-connected same-height continuation cells in a tight self-silhouette
   collar (<= 1-2 cells / <= 6 mm around the masked core, excluding taller walls and
   `exclude_obbs`) so a 1-2 px mask-vs-depth offset and unmasked multi-camera backside
   views of an isolated standing cylinder never leak its own rim into `non_entity_obs`.
2. `grasp_pipeline.py`:
   Matches `"jaw_width"` (never substring `"jaw"`) so
   `lateral_jaw_clearance_blocked_by_neighboring_obstacle` never increments
   `rejected_jaw_width` or masquerades as `ungraspable_exceeds_jaw_width`.
3. `grasp_6dof.py`:
   Guards Stage A (`vertical_proximal`) + Stage B (`tilted_approach`) so compact objects
   well inside `r_vertical_max_m` are never dragged off-center with `parallax_corrected=False`
   when Step 4 rejects for non-reach reasons.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import ndimage

from evidencescene.client import SceneClient
from evidencescene.primitives import CalibratedRGBDFrame
from evidencescene.service import SceneService
from evidencescene.spatial_relations import CalibratedCameraObservation, reconstruct_entity_geometry_from_rgbd
from evidencescene.spatial_runtime import PlaneHint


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


def _render_scene(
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
    f_high, m_high = _render_scene(
        "cam_high",
        cam_pos=(0.02, 0.0, 0.68),
        target=(0.432, 0.0, 0.08),
        cylinders=cylinders,
        mount="head",
    )
    f_left, _ = _render_scene(
        "cam_left",
        cam_pos=(0.30, 0.36, 0.38),
        target=(0.432, 0.0, 0.08),
        cylinders=cylinders,
        mount="head",
    )
    f_right, _ = _render_scene(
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

        # 2. Full SceneService entity_affordances with reach envelope (r=43.2cm << r_vertical_max_m=58cm)
        client = SceneClient.in_process(SceneService())
        try:
            sc = client.open_scene(f"es_niz_{tag}")
            sc.writer.ingest_frames([f_high, f_left, f_right], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            aff = sc.queries.entity_affordances(
                "target_cyl",
                seed_world_xyz_m=(cyl_xy[0], cyl_xy[1], 0.12),
                support_plane_z_m=0.0,
                entity_mask_by_camera={"cam_high": offset_mask},
                max_jaw_width_m=0.080,
                open_jaw_span_m=0.080,
                finger_thickness_m=0.015,
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.58,
                max_approach_tilt_rad=0.45,
                wrist_to_tcp_m=0.125,
                parallax_correction=True,
                check_neighbor_clearance=True,
            )
            assert aff["decision"] == "ready", (tag, aff)
            top = aff["proposals"][0]
            assert top["reason"] == "3d_grasp_geometry_and_approach_corridor_certified", (tag, top)
            assert top["parallax_corrected"] is True, (tag, top)
            assert top["reach_mode"] == "vertical_center", (tag, top)
            err_xy = math.hypot(float(top["grasp_xyz_m"][0]) - cyl_xy[0], float(top["grasp_xyz_m"][1]) - cyl_xy[1])
            assert err_xy <= 0.006, f"{tag}: grasp drifted off-center by {err_xy * 1000:.1f} mm ({top['grasp_xyz_m']})"
            assert int(aff["metrics"].get("rejected_jaw_width", 0)) == 0, (tag, aff["metrics"])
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
    f_high, m_high = _render_scene(
        "cam_high",
        cam_pos=(0.08, 0.0, 0.72),
        target=(cx, cy, 0.08),
        cylinders=[(cyl_xy, cyl_r, 0.0, cyl_h, (60, 140, 210), "target_cyl")],
        boxes=neighbor_boxes,
        mount="head",
    )
    f_left, _ = _render_scene(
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
        sc.writer.ingest_frames([f_high, f_left], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        aff = sc.queries.entity_affordances(
            "target_cyl",
            seed_world_xyz_m=(cx, cy, 0.14),
            support_plane_z_m=0.0,
            entity_mask_by_camera={"cam_high": m_high["target_cyl"]},
            max_jaw_width_m=0.080,
            open_jaw_span_m=0.080,
            finger_thickness_m=0.015,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.58,
            max_approach_tilt_rad=0.45,
            wrist_to_tcp_m=0.125,
            parallax_correction=True,
            check_neighbor_clearance=True,
        )
        assert aff["decision"] == "blocked", aff
        assert aff["reason"] == "lateral_jaw_clearance_blocked_by_neighboring_obstacle", aff
        assert aff["proposals"] == [], aff
        assert aff["ungraspable_exceeds_jaw_width"] is False, aff
        assert int(aff["metrics"].get("rejected_jaw_width", 0)) == 0, aff["metrics"]

        # Positive control: truly oversized block (> max_jaw_width_m) still sets rejected_jaw_width >= 1
        wide_box = ((0.37, 0.49, -0.06, 0.06, 0.0, 0.07), (80, 175, 95), "wide_block")
        f_wide, m_wide = _render_scene(
            "cam_high",
            cam_pos=(0.08, 0.0, 0.72),
            target=(0.43, 0.0, 0.04),
            boxes=[wide_box],
            mount="head",
        )
        sc_w = client.open_scene("es_niz_true_jaw_overflow")
        sc_w.writer.ingest_frames([f_wide], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        aff_w = sc_w.queries.entity_affordances(
            "wide_block",
            seed_world_xyz_m=(0.43, 0.0, 0.04),
            support_plane_z_m=0.0,
            entity_mask_by_camera={"cam_high": m_wide["wide_block"]},
            max_jaw_width_m=0.080,
            open_jaw_span_m=0.080,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.58,
            max_approach_tilt_rad=0.45,
            check_neighbor_clearance=True,
        )
        assert aff_w["decision"] == "insufficient_grasp_geometry", aff_w
        assert aff_w["reason"] == "ungraspable_exceeds_jaw_width", aff_w
        assert aff_w["ungraspable_exceeds_jaw_width"] is True, aff_w
        assert int(aff_w["metrics"].get("rejected_jaw_width", 0)) >= 1, aff_w["metrics"]
    finally:
        client.close()


def test_es_niz_path1_collar_excludes_taller_walls_and_exclude_obbs() -> None:
    """Path 1 self-silhouette collar never absorbs touching taller walls or known exclude_obbs neighbors."""
    cx, cy = 0.40, 0.0
    cyl_r = 0.025
    cyl_h = 0.100
    taller_wall = ((cx + cyl_r, cx + cyl_r + 0.04, cy - 0.08, cy + 0.08, 0.0, 0.22), (160, 160, 165), "tall_wall")
    same_h_nb = ((cx - 0.04, cx + 0.04, cy + cyl_r, cy + cyl_r + 0.05, 0.0, cyl_h), (200, 140, 60), "known_nb")
    f_high, m_high = _render_scene(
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
