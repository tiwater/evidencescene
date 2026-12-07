"""ES v4.10 regression tests for es-4b8, es-q56, and es-7x6.

1. `es-4b8`: `register_receptacle(mask_bool_hw=...)` sparse-stereo partial-hull fusion via
   calibrated mask ray-plane projection (preserving opening width & circularity without AABB
   square-corner inflation, `fabricated_depth=False`, `partial_3d_coverage=True` + hint) and
   recessed container cavity height preservation (`floor_z_m < support_plane_z_m`).
2. `es-q56`: `query_entity_affordances` standing-object sparse-stereo parallax base-to-top
   cone validation (never certifying `ready` in empty air behind true base while allowing
   valid standing & lying-down objects) and actionable `reobservation_hint` when `geom is None`.
3. `es-7x6`: `check_swept_clearance` optional terminal grasp-target exclusion
   (`exclude_goal_radius_m`, `exclude_target_xyz_m`) and `collision_phase`
   (`"transit"` vs `"terminal_target"`) + `distance_to_goal_m`.
4. Live `SceneHTTPServer` POSIX SHM and binary wire parity for all three ES v4.10 fixes.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pytest

from evidencescene.client import SceneClient
from evidencescene.primitives import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import Capsule3D, PlaneHint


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


def _polygon_area_xy(poly: Sequence[Sequence[float]]) -> float:
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _pose_at(xyz: Sequence[float]) -> np.ndarray:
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


def test_v410_es_4b8_sparse_stereo_partial_hull_fusion_circular_and_recessed_cavity() -> None:
    """es-4b8 (P1): sparse-stereo partial-wall depth preserves box/plate opening & recessed containers keep cavity height."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        # (a) 20 x 14 cm open box on z=0.765 tabletop with rim z=0.845; sparse stereo has depth ONLY on left 4.5 cm wall!
        bx0, bx1, by0, by1 = -0.26, -0.06, -0.07, 0.07
        z_sup, z_rim = 0.765, 0.845
        wt = 0.014
        box_walls = [
            ((bx0, bx0 + wt, by0, by1, z_sup, z_rim), (165, 130, 90), "w_left"),
            ((bx1 - wt, bx1, by0, by1, z_sup, z_rim), (165, 130, 90), "w_right"),
            ((bx0 + wt, bx1 - wt, by0, by0 + wt, z_sup, z_rim), (165, 130, 90), "w_front"),
            ((bx0 + wt, bx1 - wt, by1 - wt, by1, z_sup, z_rim), (165, 130, 90), "w_back"),
        ]
        f_full, m_full, wpts = _render_scene(
            "head",
            cam_pos=(-0.16, -0.28, 1.38),
            target=(-0.16, 0.0, 0.80),
            floor_z=z_sup,
            boxes=box_walls,
            observation_ns=1_000_000,
        )
        # Full 2D segmentation mask of the box (including dark interior via hole closing)
        m_box = m_full["w_left"] | m_full["w_right"] | m_full["w_front"] | m_full["w_back"]
        from scipy import ndimage

        m_box = ndimage.binary_fill_holes(m_box)
        # Simulate sparse-stereo dropout: ONLY left 4.5 cm sliver (`x <= bx0 + 0.045`) has triangulated depth!
        sparse_depth = f_full.depth_m.copy()
        drop_mask = m_box & (wpts[..., 0] > (bx0 + 0.045))
        sparse_depth[drop_mask] = 0.0
        f_sparse = CalibratedRGBDFrame(
            camera_id=f_full.camera_id,
            rgb_u8=f_full.rgb_u8,
            depth_m=sparse_depth,
            intrinsics_3x3=f_full.intrinsics_3x3,
            world_from_camera_4x4=f_full.world_from_camera_4x4,
            min_depth_m=0.03,
            max_depth_m=3.0,
            mount="head",
            observation_ns=1_000_000,
        )
        sc = client.open_scene("v410_4b8_sparse_box")
        sc.writer.ingest_frames([f_sparse], plane_hint=PlaneHint.horizontal(z_sup), stride=1, enable_entity_graph=False)
        reg = sc.writer.register_receptacle(
            "dest_box",
            mode="container",
            mask_bool_hw=m_box,
            camera_id="head",
            rim_z_m=z_rim,
            support_plane_z_m=z_sup,
        )
        rec = reg["receptacle"]
        ob = rec["outer_bounds_xy_m"]
        assert (ob[1] - ob[0]) >= 0.16, f"Box collapsed in X to {ob[1] - ob[0]:.3f} m: {rec}"
        assert (ob[3] - ob[2]) >= 0.11, f"Box collapsed in Y to {ob[3] - ob[2]:.3f} m: {rec}"
        assert rec["metrics"]["partial_3d_coverage"] is True, rec["metrics"]
        assert rec["metrics"]["mask_projection_fused"] is True, rec["metrics"]
        assert rec["metrics"]["fabricated_depth"] is False, rec["metrics"]
        assert rec["metrics"]["reobservation_hint"] is not None, rec["metrics"]
        assert rec["cavity_height_m"] >= 0.06, rec

        # Empty sparse-stereo box must NOT falsely report `full` in propose_drop_slots!
        slots_sparse = sc.queries.propose_drop_slots("dest_box", item_footprint_xy_m=(0.05, 0.05))
        assert slots_sparse["decision"] != "full", f"Empty 20x14cm box falsely reported full: {slots_sparse}"

        # (b) Sparse-stereo circular plate with 75% depth dropout preserves circularity (NO square inflation!)
        cx_p, cy_p, rad_p = 0.22, 0.0, 0.12
        f_pl, m_pl, wp_pl = _render_scene(
            "head",
            cam_pos=(cx_p, cy_p - 0.02, 0.62),
            target=(cx_p, cy_p, 0.008),
            floor_z=0.0,
            disks=[((cx_p, cy_p), rad_p, 0.008, (238, 240, 244), "plate")],
            observation_ns=2_000_000,
        )
        sp_pl_depth = f_pl.depth_m.copy()
        sp_pl_depth[m_pl["plate"] & (wp_pl[..., 0] > cx_p - 0.04)] = 0.0
        f_pl_sp = CalibratedRGBDFrame(
            camera_id="head",
            rgb_u8=f_pl.rgb_u8,
            depth_m=sp_pl_depth,
            intrinsics_3x3=f_pl.intrinsics_3x3,
            world_from_camera_4x4=f_pl.world_from_camera_4x4,
            min_depth_m=0.03,
            max_depth_m=3.0,
            mount="head",
            observation_ns=2_000_000,
        )
        sc_pl = client.open_scene("v410_4b8_sparse_circle")
        sc_pl.writer.ingest_frames([f_pl_sp], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=False)
        rec_pl = sc_pl.writer.register_receptacle(
            "sparse_plate",
            mode="surface",
            mask_bool_hw=m_pl["plate"],
            camera_id="head",
            center_world_xyz_m=(cx_p, cy_p, 0.008),
            half_extents_xy_m=(rad_p, rad_p),
            floor_z_m=0.008,
        )["receptacle"]
        assert rec_pl["metrics"]["partial_3d_coverage"] is True
        assert rec_pl["metrics"]["mask_projection_fused"] is True
        assert rec_pl["metrics"]["bounds_unioned"] is False
        area_ratio = _polygon_area_xy(rec_pl["outer_polygon_xy_m"]) / (math.pi * rad_p * rad_p)
        assert 0.88 <= area_ratio <= 1.08, f"Sparse circular plate lost circularity: ratio={area_ratio:.4f}"

        # (c) Floor-recessed container (`floor_z_m < support_plane_z_m`) preserves non-zero cavity height!
        # Dustbin beside tabletop (tabletop z=0.765 for x<0.05; dustbin interior recessed down to z=0.48!)
        dx0, dx1, dy0, dy1 = 0.12, 0.34, -0.11, 0.11
        z_tab, z_bin_fl = 0.765, 0.48
        bin_boxes = [
            ((dx0, dx1, dy0, dy1, z_bin_fl - 0.02, z_bin_fl), (45, 45, 50), "bin_floor"),
            ((dx0, dx0 + 0.016, dy0, dy1, z_bin_fl, z_tab), (50, 50, 55), "bw0"),
            ((dx1 - 0.016, dx1, dy0, dy1, z_bin_fl, z_tab), (50, 50, 55), "bw1"),
            ((dx0 + 0.016, dx1 - 0.016, dy0, dy0 + 0.016, z_bin_fl, z_tab), (50, 50, 55), "bw2"),
            ((dx0 + 0.016, dx1 - 0.016, dy1 - 0.016, dy1, z_bin_fl, z_tab), (50, 50, 55), "bw3"),
        ]
        f_bin, m_bin, _ = _render_scene(
            "head",
            cam_pos=(0.23, -0.10, 1.38),
            target=(0.23, 0.0, 0.65),
            floor_z=z_tab,
            floor_bounds_xy=(-0.60, 0.08, -0.50, 0.50),
            boxes=bin_boxes,
            observation_ns=3_000_000,
        )
        m_dustbin = m_bin["bin_floor"] | m_bin["bw0"] | m_bin["bw1"] | m_bin["bw2"] | m_bin["bw3"]
        sc_bin = client.open_scene("v410_4b8_recessed_dustbin")
        sc_bin.writer.ingest_frames([f_bin], plane_hint=PlaneHint.horizontal(z_tab), stride=1, enable_entity_graph=False)

        # (c1) Mask-inferred recessed dustbin (no explicit floor_z_m!)
        rec_bin_m = sc_bin.writer.register_receptacle(
            "dustbin_mask",
            mode="container",
            mask_bool_hw=m_dustbin,
            camera_id="head",
            support_plane_z_m=z_tab,
        )["receptacle"]
        assert rec_bin_m["floor_z_m"] < z_tab - 0.15, rec_bin_m
        assert rec_bin_m["rim_z_m"] >= z_tab - 0.02, rec_bin_m
        assert rec_bin_m["cavity_height_m"] >= 0.22, rec_bin_m
        assert rec_bin_m["metrics"]["recessed_container"] is True

        # (c2) Explicit bounds + recessed floor_z_m < support_plane_z_m (without rim_z_m)
        rec_bin_b = sc_bin.writer.register_receptacle(
            "dustbin_bounds",
            mode="container",
            bounds_xy_m=(dx0, dx1, dy0, dy1),
            floor_z_m=z_bin_fl,
            support_plane_z_m=z_tab,
        )["receptacle"]
        assert abs(rec_bin_b["floor_z_m"] - z_bin_fl) <= 0.01, rec_bin_b
        assert rec_bin_b["rim_z_m"] >= z_tab - 0.01, rec_bin_b
        assert rec_bin_b["cavity_height_m"] >= 0.25, rec_bin_b
    finally:
        client.close()


def test_v410_es_q56_standing_parallax_cone_guard_and_reobservation_hint() -> None:
    """es-q56 (P1): reject sparse-stereo standing-object air-miss outside mask cone & emit hint on geom=None."""
    z_sup = 0.765
    # True standing 20 cm bottle at (-0.22, -0.08, 0.765..0.965) viewed obliquely from (-0.22, -0.68, 1.24)
    cam_pos = (-0.22, -0.68, 1.24)
    cam_tgt = (-0.22, -0.02, 0.85)
    true_bottle = ((-0.252, -0.188, -0.112, -0.048, z_sup, z_sup + 0.20), (225, 90, 145), "bottle")
    # Displaced sparse-stereo ghost cluster +14.5 cm BEHIND true base at (-0.22, +0.065, 0.77..0.812)
    ghost_cluster = ((-0.246, -0.194, 0.042, 0.088, z_sup, z_sup + 0.045), (225, 90, 145), "ghost")

    f_true, m_true, _ = _render_scene(
        "head",
        cam_pos=cam_pos,
        target=cam_tgt,
        floor_z=z_sup,
        boxes=[true_bottle],
        mount="head",
        observation_ns=1_000_000,
    )
    f_ghost, m_ghost, _ = _render_scene(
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
    f_wrist_far, _, _ = _render_scene(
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
            plane_hint=PlaneHint.horizontal(z_sup),
            stride=1,
            enable_entity_graph=False,
        )
        ver_air = sc_air.queries.entity_affordances(
            "res_0007",
            intent="grasp",
            seed_world_xyz_m=(-0.22, 0.065, z_sup + 0.025),
            entity_mask_by_camera={"head": m_bottle},
            support_plane_z_m=z_sup,
            parallax_correction=True,
            check_neighbor_clearance=False,
        )
        assert ver_air["decision"] == "unknown", f"Air-miss falsely certified ready: {ver_air}"
        assert ver_air["reason"] == "standing_object_parallax_mask_base_mismatch", ver_air
        assert ver_air["metrics"]["parallax_mask_cone_consistent"] is False
        assert ver_air["metrics"]["mask_base_to_cluster_gap_m"] >= 0.08
        assert ver_air["reobservation_hint"] is not None
        assert ver_air["reobservation_hint"]["recommended_camera_id"] == "wrist"
        # Hint must steer back toward the true bottle base (~y=-0.08), NOT the displaced +0.065 ghost!
        assert ver_air["reobservation_hint"]["recommended_viewpoint_xyz_m"][1] < -0.02

        # (b) Same standing bottle WITH valid body depth certifies cleanly (`decision == "ready"`)
        sc_ok = client.open_scene("v410_q56_valid_standing")
        sc_ok.writer.ingest_frames(
            [f_true, f_wrist_far],
            plane_hint=PlaneHint.horizontal(z_sup),
            stride=1,
            enable_entity_graph=False,
        )
        ver_ok = sc_ok.queries.entity_affordances(
            "pink_bottle",
            intent="grasp",
            seed_world_xyz_m=(-0.22, -0.08, z_sup + 0.10),
            entity_mask_by_camera={"head": m_bottle},
            support_plane_z_m=z_sup,
            parallax_correction=True,
            check_neighbor_clearance=False,
            enforce_prior_consistency=False,
        )
        assert ver_ok["decision"] == "ready", ver_ok
        assert ver_ok["metrics"]["parallax_mask_cone_consistent"] is True

        # (c) Lying-down 18 cm bottle along +Y (reconstructed points touch base contact!) also certifies cleanly
        lying_bottle = ((-0.25, -0.19, -0.08, 0.10, z_sup, z_sup + 0.055), (225, 90, 145), "lying")
        f_lie, m_lie, _ = _render_scene(
            "head",
            cam_pos=cam_pos,
            target=cam_tgt,
            floor_z=z_sup,
            boxes=[lying_bottle],
            mount="head",
            observation_ns=2_000_000,
        )
        sc_lie = client.open_scene("v410_q56_lying_bottle")
        sc_lie.writer.ingest_frames([f_lie], plane_hint=PlaneHint.horizontal(z_sup), stride=1, enable_entity_graph=False)
        ver_lie = sc_lie.queries.entity_affordances(
            "fallen_bottle",
            intent="grasp",
            seed_world_xyz_m=(-0.22, 0.01, z_sup + 0.03),
            entity_mask_by_camera={"head": m_lie["lying"]},
            support_plane_z_m=z_sup,
            parallax_correction=True,
            check_neighbor_clearance=False,
        )
        assert ver_lie["decision"] == "ready", ver_lie
        assert ver_lie["metrics"]["parallax_mask_cone_consistent"] is True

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
        sc_z.writer.ingest_frames([f_zero, f_wrist_far], plane_hint=PlaneHint.horizontal(z_sup), stride=1, enable_entity_graph=False)
        ver_none = sc_z.queries.entity_affordances(
            "missing_bottle",
            intent="grasp",
            seed_world_xyz_m=(-0.22, -0.08, z_sup + 0.06),
            entity_mask_by_camera={"head": m_bottle},
            support_plane_z_m=z_sup,
            check_neighbor_clearance=False,
        )
        assert ver_none["decision"] == "unknown", ver_none
        assert ver_none["reason"] == "entity_3d_geometry_not_reconstructible", ver_none
        assert ver_none["reobservation_hint"] is not None, ver_none
        assert ver_none["reobservation_hint"]["recommended_camera_id"] == "wrist"
        assert len(ver_none["reobservation_hint"]["recommended_viewpoint_xyz_m"]) == 3
    finally:
        client.close()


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
            plane_hint=PlaneHint.horizontal(0.0),
            stride=1,
            enable_entity_graph=True,
            enable_clearance_field=True,
        )

        # Approach arcing OVER the transit pillar (z=0.21) then descending straight onto the unbound target at (0.30, 0.0, 0.06)
        wps_clean_approach = [
            _pose_at((0.08, 0.0, 0.21)),
            _pose_at((0.30, 0.0, 0.20)),
            _pose_at((0.30, 0.0, 0.06)),
        ]
        # (a) Without exclude_goal_radius_m -> hits the target itself, classified as `terminal_target`!
        v_term = sc.queries.swept_clearance(
            wps_clean_approach,
            tool_cap,
            unknown_policy="conservative",
        )
        assert v_term["decision"] == "blocked", v_term
        assert v_term["collision_phase"] == "terminal_target", v_term
        assert v_term["distance_to_goal_m"] is not None and v_term["distance_to_goal_m"] <= 0.06
        assert v_term["metrics"]["collision_phase"] == "terminal_target"

        # (b) With exclude_goal_radius_m=0.065 -> intentional terminal target volume excluded, returns `clear`!
        v_clear = sc.queries.swept_clearance(
            wps_clean_approach,
            tool_cap,
            exclude_goal_radius_m=0.065,
            exclude_target_xyz_m=(0.30, 0.0, 0.055),
            unknown_policy="conservative",
        )
        assert v_clear["decision"] == "clear", v_clear
        assert v_clear["collision_phase"] is None
        assert v_clear["distance_to_goal_m"] is None
        assert v_clear["metrics"]["excluded_goal_voxel_count"] > 0

        # (c) Low transit trajectory smashing into the midway pillar at x=0.14 EVEN WITH exclude_goal_radius_m=0.065
        # MUST remain strictly `blocked` with `collision_phase == "transit"`!
        wps_transit_hit = [
            _pose_at((0.05, 0.0, 0.11)),
            _pose_at((0.30, 0.0, 0.11)),
            _pose_at((0.30, 0.0, 0.06)),
        ]
        v_transit = sc.queries.swept_clearance(
            wps_transit_hit,
            tool_cap,
            exclude_goal_radius_m=0.065,
            exclude_target_xyz_m=(0.30, 0.0, 0.055),
            unknown_policy="conservative",
        )
        assert v_transit["decision"] == "blocked", v_transit
        assert v_transit["collision_phase"] == "transit", v_transit
        assert v_transit["distance_to_goal_m"] is not None and v_transit["distance_to_goal_m"] >= 0.12
        assert v_transit["metrics"]["collision_phase"] == "transit"
    finally:
        client.close()


@pytest.mark.parametrize("use_shm", [False, True])
def test_v410_http_shm_and_binary_wire_parity(use_shm: bool) -> None:
    """Live SceneHTTPServer POSIX SHM & binary wire parity for ES v4.10 (es-4b8, es-q56, es-7x6)."""
    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=use_shm)
        try:
            # 1. es-4b8 over HTTP: sparse-stereo box mask + recessed container
            z_sup, z_rim = 0.765, 0.845
            bx0, bx1, by0, by1 = -0.26, -0.06, -0.07, 0.07
            wt = 0.014
            box_walls = [
                ((bx0, bx0 + wt, by0, by1, z_sup, z_rim), (165, 130, 90), "w0"),
                ((bx1 - wt, bx1, by0, by1, z_sup, z_rim), (165, 130, 90), "w1"),
                ((bx0 + wt, bx1 - wt, by0, by0 + wt, z_sup, z_rim), (165, 130, 90), "w2"),
                ((bx0 + wt, bx1 - wt, by1 - wt, by1, z_sup, z_rim), (165, 130, 90), "w3"),
            ]
            f_b, m_b, wp_b = _render_scene(
                "head",
                cam_pos=(-0.16, -0.28, 1.38),
                target=(-0.16, 0.0, 0.80),
                floor_z=z_sup,
                boxes=box_walls,
                observation_ns=1_000_000,
            )
            from scipy import ndimage

            m_box = ndimage.binary_fill_holes(m_b["w0"] | m_b["w1"] | m_b["w2"] | m_b["w3"])
            sp_d = f_b.depth_m.copy()
            sp_d[m_box & (wp_b[..., 0] > bx0 + 0.045)] = 0.0
            f_b_sp = CalibratedRGBDFrame(
                camera_id="head",
                rgb_u8=f_b.rgb_u8,
                depth_m=sp_d,
                intrinsics_3x3=f_b.intrinsics_3x3,
                world_from_camera_4x4=f_b.world_from_camera_4x4,
                min_depth_m=0.03,
                max_depth_m=3.0,
                mount="head",
                observation_ns=1_000_000,
            )
            sc1 = client.open_scene(f"v410_http_4b8_{int(use_shm)}")
            sc1.writer.ingest_frames([f_b_sp], plane_hint=PlaneHint.horizontal(z_sup), stride=1, enable_entity_graph=False)
            rec = sc1.writer.register_receptacle(
                "box_http",
                mode="container",
                mask_bool_hw=m_box,
                camera_id="head",
                rim_z_m=z_rim,
                support_plane_z_m=z_sup,
            )["receptacle"]
            assert (rec["outer_bounds_xy_m"][1] - rec["outer_bounds_xy_m"][0]) >= 0.16
            assert rec["metrics"]["partial_3d_coverage"] is True
            assert rec["metrics"]["mask_projection_fused"] is True

            # 2. es-q56 over HTTP: entity_affordances with entity_mask_by_camera over SHM/binary rejects air-miss!
            cam_p, cam_t = (-0.22, -0.68, 1.24), (-0.22, -0.02, 0.85)
            f_tr, m_tr, _ = _render_scene(
                "head",
                cam_pos=cam_p,
                target=cam_t,
                floor_z=z_sup,
                boxes=[((-0.252, -0.188, -0.112, -0.048, z_sup, z_sup + 0.20), (225, 90, 145), "bottle")],
                observation_ns=2_000_000,
            )
            f_gh, m_gh, _ = _render_scene(
                "head",
                cam_pos=cam_p,
                target=cam_t,
                floor_z=z_sup,
                boxes=[((-0.246, -0.194, 0.042, 0.088, z_sup, z_sup + 0.045), (225, 90, 145), "ghost")],
                observation_ns=2_000_000,
            )
            mb = m_tr["bottle"]
            ad = f_gh.depth_m.copy()
            ad[mb & (~m_gh["ghost"])] = 0.0
            f_air = CalibratedRGBDFrame(
                camera_id="head",
                rgb_u8=f_tr.rgb_u8,
                depth_m=ad,
                intrinsics_3x3=f_tr.intrinsics_3x3,
                world_from_camera_4x4=f_tr.world_from_camera_4x4,
                min_depth_m=0.03,
                max_depth_m=3.0,
                mount="head",
                observation_ns=2_000_000,
            )
            sc2 = client.open_scene(f"v410_http_q56_{int(use_shm)}")
            sc2.writer.ingest_frames([f_air], plane_hint=PlaneHint.horizontal(z_sup), stride=1, enable_entity_graph=False)
            ver_air = sc2.queries.entity_affordances(
                "res_http",
                intent="grasp",
                seed_world_xyz_m=(-0.22, 0.065, z_sup + 0.025),
                entity_mask_by_camera={"head": mb},
                support_plane_z_m=z_sup,
                parallax_correction=True,
                check_neighbor_clearance=False,
            )
            assert ver_air["decision"] == "unknown", ver_air
            assert ver_air["reason"] == "standing_object_parallax_mask_base_mismatch"
            assert ver_air["reobservation_hint"] is not None

            # 3. es-7x6 over HTTP: terminal exclusion & collision_phase wire parity
            target_obj = ((0.275, 0.325, -0.025, 0.025, 0.0, 0.072), (220, 95, 65), "target")
            f_sw, _, _ = _render_scene(
                "head",
                cam_pos=(0.22, -0.52, 0.48),
                target=(0.22, 0.0, 0.08),
                floor_z=0.0,
                boxes=[target_obj],
                observation_ns=3_000_000,
            )
            sc3 = client.open_scene(f"v410_http_7x6_{int(use_shm)}")
            sc3.writer.ingest_frames([f_sw], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)
            cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.045), 0.016)
            wps = [_pose_at((0.08, 0.0, 0.22)), _pose_at((0.30, 0.0, 0.20)), _pose_at((0.30, 0.0, 0.06))]

            v_blk = sc3.queries.swept_clearance(wps, cap, unknown_policy="conservative")
            assert v_blk["decision"] == "blocked" and v_blk["collision_phase"] == "terminal_target"
            assert v_blk["distance_to_goal_m"] is not None and v_blk["distance_to_goal_m"] <= 0.06

            v_clr = sc3.queries.swept_clearance(
                wps,
                cap,
                exclude_goal_radius_m=0.065,
                exclude_target_xyz_m=(0.30, 0.0, 0.055),
                unknown_policy="conservative",
            )
            assert v_clr["decision"] == "clear" and v_clr["collision_phase"] is None
            assert v_clr["metrics"]["excluded_goal_voxel_count"] > 0
        finally:
            client.close()
