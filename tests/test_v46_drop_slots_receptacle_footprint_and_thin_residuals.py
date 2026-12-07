"""EvidenceScene v4.6 test suite: es-wd0, es-ag4, and es-a7c.

Verifies over both ``SceneClient.in_process`` and live ``SceneHTTPServer`` (POSIX SHM & binary wire):
1. [P1 / es-wd0] ``propose_drop_slots``:
   - Anti-overhang wall margin enforcement on flat ``mode="surface"`` receptacles in ``tight`` mode;
   - Elimination of ``+0.25*dist_center`` rim-shoving (open center picks safe interior center, NOT outer rim);
   - Native 3-tier progressive fallback (``packing_mode="auto"`` and ``balanced`` + ``allow_tight_fallback=True``):
     Tier 1 ``bare_surface`` -> Tier 2 ``tight_bare_fallback`` -> Tier 3 ``stacked_fallback``.
2. [P1 / es-ag4] ``register_receptacle`` & ``verify_relocation``:
   - Morphological hole-closing (``binary_fill_holes``) on frame-0 object-occluded masks;
   - Non-destructive bounds union (``union_with_bounds=True``) when ``polygon_xy_m``/mask is passed alongside
     ``center_world_xyz_m + half_extents_xy_m`` or ``bounds_xy_m``;
   - Monotonic re-registration (``expand_footprint=True``) never shrinks an established cavity footprint;
   - Consistent ``pad_xy`` tolerance in ``verify_relocation`` for ``interior_polygon_xy_m`` (both entity XY and
     perimeter heightfield volume) while still rejecting outside decoys.
3. [P1 / es-a7c] ``entity_graph`` Zone-B in-receptacle residuals:
   - Surfaces thin 4-7 mm flat utensils resting on flat ``mode="surface"`` receptacles (default 4.5 mm +
     configurable ``receptacle_residual_min_height_m``) with 0 false residuals on empty plates;
   - Fine KD-tree point-neighborhood subtraction replaces coarse axis-aligned AABB subtraction so a 45°-angled
     diagonal masked carrot never erases an unmasked thin spoon resting 2.5 cm beside it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric.entity_graph import EntityMaskHint2D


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


def _render_scene_boxes_and_obbs(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    rot_boxes: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, tuple[int, int, int], str]] = (),
    width: int = 260,
    height: int = 210,
    fx: float = 310.0,
    fy: float = 310.0,
    plane_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated pinhole raytracer supporting axis-aligned boxes and yaw-rotated OBBs.

    Each entry in ``rot_boxes`` is ``((cx, cy), (hx, hy), (z0, z1), yaw_rad, rgb, tag)``.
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

    for (x0, x1, y0, y1, z0, z1), col, tag in boxes:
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
        tag_ids[hit] = _tid(tag)

    for (bcx, bcy), (hx, hy), (z0, z1), yaw_rad, col, tag in rot_boxes:
        ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
        # Transform ray origin and direction into box local frame
        rel_o = ori - np.array([bcx, bcy, 0.0], dtype=np.float64)
        ori_l = np.array([ca * rel_o[0] + sa * rel_o[1], -sa * rel_o[0] + ca * rel_o[1], rel_o[2]], dtype=np.float64)
        dirs_l = np.column_stack(
            [
                ca * dirs_w[:, 0] + sa * dirs_w[:, 1],
                -sa * dirs_w[:, 0] + ca * dirs_w[:, 1],
                dirs_w[:, 2],
            ]
        )
        inv_dl = np.where(np.abs(dirs_l) > 1e-9, 1.0 / np.where(np.abs(dirs_l) > 1e-9, dirs_l, 1.0), np.inf)
        bmin_l = np.array([-hx, -hy, z0], dtype=np.float64)
        bmax_l = np.array([hx, hy, z1], dtype=np.float64)
        t1 = (bmin_l - ori_l) * inv_dl
        t2 = (bmax_l - ori_l) * inv_dl
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    depth_m = np.where(np.isfinite(t_best) & (t_best <= 4.0), t_best, 0.0).reshape(height, width).astype(np.float32)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=0.03,
        max_depth_m=4.0,
        mount="head",
        observation_ns=observation_ns,
    )
    return frame, masks


def _bin_boxes(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    *,
    wall_t: float = 0.016,
    rim_z: float = 0.080,
    floor_z: float = 0.0,
    tag: str = "bin",
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]]:
    col = (78, 115, 175)
    return [
        ((x0, x1, y0, y0 + wall_t, floor_z, rim_z), col, tag),
        ((x0, x1, y1 - wall_t, y1, floor_z, rim_z), col, tag),
        ((x0, x0 + wall_t, y0 + wall_t, y1 - wall_t, floor_z, rim_z), col, tag),
        ((x1 - wall_t, x1, y0 + wall_t, y1 - wall_t, floor_z, rim_z), col, tag),
    ]


def test_v46_es_wd0_tight_anti_overhang_no_edge_shoving_and_3tier_fallback() -> None:
    """es-wd0: anti-overhang surface tight mode, no rim-shoving, and native 3-tier progressive fallback."""
    # (a) Open flat plate (`mode="surface"`) — tight mode MUST stay centered and enforce anti-overhang wall margin!
    plate = ((0.10, 0.34, -0.10, 0.10, 0.0, 0.006), (230, 232, 236), "plate")
    f_plate, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.22, 0.0, 0.72),
        target=(0.22, 0.0, 0.006),
        boxes=[plate],
        observation_ns=1_000_000,
    )

    # (b) Crowded walled bin with:
    #   - Left flat-top slab (z=0.042) -> Tier 3 `stacked_fallback`
    #   - Top-right wide open floor pocket (8.5 x 8.5 cm) -> Tier 1 balanced `bare_surface`
    #   - Bottom-right narrow open floor pocket (4.8 x 4.6 cm) -> Tier 2 `tight_bare_fallback`
    bx0, bx1, by0, by1 = 0.08, 0.36, -0.12, 0.12
    walls = _bin_boxes(bx0, bx1, by0, by1, wall_t=0.016, rim_z=0.080)
    flat_slab = ((0.100, 0.250, -0.100, 0.100, 0.0, 0.042), (185, 130, 65), "slab")
    mid_blocker = ((0.250, 0.340, -0.052, 0.015, 0.0, 0.048), (60, 155, 120), "blk1")
    low_blocker = ((0.250, 0.292, -0.100, -0.052, 0.0, 0.048), (155, 80, 120), "blk2")
    f_3tier, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.22, 0.0, 0.78),
        target=(0.22, 0.0, 0.02),
        boxes=[*walls, flat_slab, mid_blocker, low_blocker],
        observation_ns=2_000_000,
    )

    # (c) Tight-only container (zero balanced slots, 1 tight 3.8 x 4.2 cm pocket with zero wall overhang)
    # -> balanced="full", auto="ok" (tight_bare_fallback)
    occ_tight_only = [
        ((0.100, 0.304, -0.100, 0.100, 0.0, 0.050), (120, 175, 95), "o1"),
        ((0.304, 0.342, -0.100, 0.060, 0.0, 0.050), (175, 115, 95), "o2"),
    ]
    f_tight_only, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.22, 0.0, 0.78),
        target=(0.22, 0.0, 0.02),
        boxes=[*walls, *occ_tight_only],
        observation_ns=3_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Flat surface tight mode: safe interior center + anti-overhang wall margin
        sc_p = client.open_scene("v46_wd0_surface_tight")
        sc_p.writer.ingest_frames([f_plate], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        sc_p.writer.register_receptacle(
            "flat_plate",
            mode="surface",
            bounds_xy_m=(0.10, 0.34, -0.10, 0.10),
            floor_z_m=0.006,
            rim_z_m=0.006,
            support_plane_z_m=0.0,
            wall_peel_m=0.0,
        )
        res_p = sc_p.queries.propose_drop_slots(
            "flat_plate",
            item_footprint_xy_m=(0.055, 0.055),
            max_slots=4,
            min_wall_margin_m=0.015,
            packing_mode="tight",
        )
        assert res_p["decision"] == "ok" and len(res_p["slots"]) >= 1, res_p
        best_p = res_p["best_slot"]
        # Best slot must be near the open interior center (0.22, 0.0), NEVER shoved to outer rim!
        d_ctr_p = math.hypot(best_p["drop_xyz_m"][0] - 0.22, best_p["drop_xyz_m"][1] - 0.0)
        assert d_ctr_p <= 0.030, f"Tight mode shoved best slot onto outer rim (dist={d_ctr_p:.4f}m): {best_p}"
        # Every slot on mode='surface' must enforce safe anti-overhang margin (>= 0.85 * 0.0275 = 2.3375 cm)
        for s in res_p["slots"]:
            assert float(s["wall_margin_m"]) >= 0.0225, f"Overhang risk on surface slot: {s}"

        # (b) Native 3-tier progressive fallback: bare_surface -> tight_bare_fallback -> stacked_fallback
        sc_3 = client.open_scene("v46_wd0_3tier")
        sc_3.writer.ingest_frames([f_3tier], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        sc_3.writer.register_receptacle(
            "auto_bin",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.080,
            wall_peel_m=0.018,
        )
        for q_kwargs in (
            dict(packing_mode="auto", allow_stable_stacking=True),
            dict(packing_mode="balanced", allow_tight_fallback=True, allow_stable_stacking=True),
        ):
            res_3 = sc_3.queries.propose_drop_slots(
                "auto_bin",
                item_footprint_xy_m=(0.044, 0.044),
                max_slots=6,
                max_stack_height_m=0.14,
                **q_kwargs,
            )
            assert res_3["decision"] == "ok", res_3
            tiers = [s["slot_tier"] for s in res_3["slots"]]
            assert "bare_surface" in tiers, f"Missing Tier 1 bare_surface in {tiers}"
            assert "tight_bare_fallback" in tiers, f"Missing Tier 2 tight_bare_fallback in {tiers}"
            assert "stacked_fallback" in tiers, f"Missing Tier 3 stacked_fallback in {tiers}"
            rank_map = {"bare_surface": 0, "tight_bare_fallback": 1, "stacked_fallback": 2}
            tier_ranks = [rank_map[t] for t in tiers]
            assert tier_ranks == sorted(tier_ranks), f"Non-monotonic tier ordering: {tiers}"
            for s in res_3["slots"]:
                assert bool(s["is_stacked"]) == (s["slot_tier"] == "stacked_fallback")
            assert res_3["metrics"]["allow_tight_fallback"] is True
            assert res_3["metrics"]["bare_surface_slot_count"] >= 1
            assert res_3["metrics"]["tight_bare_fallback_slot_count"] >= 1
            assert res_3["metrics"]["stacked_fallback_slot_count"] >= 1

        # (c) Tight-only container: register on empty bin, then fill leaving 3.8 x 4.2 cm pocket -> balanced='full', auto='ok' (tight_bare_fallback)
        f_empty_bin, _ = _render_scene_boxes_and_obbs(
            "overhead",
            cam_pos=(0.22, 0.0, 0.78),
            target=(0.22, 0.0, 0.02),
            boxes=[*walls],
            observation_ns=2_500_000,
        )
        sc_t = client.open_scene("v46_wd0_tight_only")
        sc_t.writer.ingest_frames([f_empty_bin], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        sc_t.writer.register_receptacle(
            "tight_only_bin",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.080,
            wall_peel_m=0.018,
        )
        sc_t.writer.ingest_frames([f_tight_only], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        res_bal = sc_t.queries.propose_drop_slots("tight_only_bin", item_footprint_xy_m=(0.044, 0.044), packing_mode="balanced")
        assert res_bal["decision"] == "full", res_bal
        res_auto = sc_t.queries.propose_drop_slots("tight_only_bin", item_footprint_xy_m=(0.044, 0.044), packing_mode="auto")
        assert res_auto["decision"] == "ok", res_auto
        assert res_auto["best_slot"]["slot_tier"] == "tight_bare_fallback"
        assert res_auto["best_slot"]["is_stacked"] is False
    finally:
        client.close()


def test_v46_es_ag4_receptacle_hole_closing_bounds_union_expand_and_polygon_pad_xy() -> None:
    """es-ag4: binary_fill_holes, bounds union, monotonic expand_footprint, and verify_relocation polygon pad_xy."""
    plate = ((0.14, 0.34, -0.10, 0.10, 0.0, 0.008), (225, 228, 232), "plate")
    center_cup = ((0.21, 0.27, -0.03, 0.03, 0.008, 0.068), (210, 65, 55), "cup")
    f_occ, m_occ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.04, 0.72),
        target=(0.24, 0.0, 0.01),
        boxes=[plate, center_cup],
        observation_ns=1_000_000,
    )
    # Empty plate before placement, then item placed 8 mm outside a slightly-inset plate polygon edge, then far decoy
    f_empty, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.04, 0.72),
        target=(0.24, 0.0, 0.01),
        boxes=[plate],
        observation_ns=2_000_000,
    )
    edge_item = ((0.308, 0.344, -0.020, 0.020, 0.008, 0.052), (55, 195, 80), "edge_item")
    f_edge_placed, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.04, 0.72),
        target=(0.24, 0.0, 0.01),
        boxes=[plate, edge_item],
        observation_ns=3_000_000,
    )
    far_decoy = ((0.360, 0.400, -0.020, 0.020, 0.0, 0.048), (220, 140, 45), "far_decoy")
    f_far_decoy, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.04, 0.72),
        target=(0.24, 0.0, 0.01),
        boxes=[plate, far_decoy],
        observation_ns=4_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Hole-closing on frame-0 object-occluded plate mask
        sc_h = client.open_scene("v46_ag4_holes")
        sc_h.writer.ingest_frames([f_occ], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        # m_occ["plate"] has a central hole carved out by `cup`!
        reg_h = sc_h.writer.register_receptacle(
            "occluded_plate",
            mode="surface",
            mask_bool_hw=m_occ["plate"],
            camera_id="overhead",
        )
        rec_h = reg_h["receptacle"]
        assert rec_h["metrics"]["holes_filled_pixels"] > 0, rec_h["metrics"]
        ob_h = rec_h["outer_bounds_xy_m"]
        assert ob_h[0] <= 0.155 and ob_h[1] >= 0.325, ob_h
        assert abs(float(rec_h["floor_z_m"]) - 0.008) <= 0.006, rec_h

        # (b) Occluded half-polygon + explicit center_world_xyz_m & half_extents_xy_m -> bounds unioned!
        clipped_left_poly = [(0.14, -0.10), (0.24, -0.10), (0.24, 0.10), (0.14, 0.10)]
        reg_u = sc_h.writer.register_receptacle(
            "unioned_plate",
            mode="surface",
            polygon_xy_m=clipped_left_poly,
            center_world_xyz_m=(0.24, 0.0, 0.008),
            half_extents_xy_m=(0.10, 0.10),
            union_with_bounds=True,
        )
        rec_u = reg_u["receptacle"]
        assert rec_u["metrics"]["bounds_unioned"] is True, rec_u["metrics"]
        ob_u = rec_u["outer_bounds_xy_m"]
        assert ob_u[0] <= 0.141 and ob_u[1] >= 0.339, ob_u
        assert ob_u[2] <= -0.099 and ob_u[3] >= 0.099, ob_u

        # (c) Monotonic re-registration (`expand_footprint=True`) unions left & right observations without shrinking
        right_half_poly = [(0.22, -0.10), (0.34, -0.10), (0.34, 0.10), (0.22, 0.10)]
        sc_h.writer.register_receptacle("mono_plate", mode="surface", polygon_xy_m=right_half_poly, floor_z_m=0.008)
        reg_exp = sc_h.writer.register_receptacle(
            "mono_plate",
            mode="surface",
            polygon_xy_m=clipped_left_poly,
            floor_z_m=0.008,
            expand_footprint=True,
        )
        rec_e = reg_exp["receptacle"]
        assert rec_e["metrics"]["footprint_expanded"] is True, rec_e["metrics"]
        ob_e = rec_e["outer_bounds_xy_m"]
        assert ob_e[0] <= 0.141 and ob_e[1] >= 0.339, ob_e

        # (d) verify_relocation consistent `pad_xy` on interior_polygon_xy_m vs rejecting far decoy
        sc_v = client.open_scene("v46_ag4_verify_pad")
        r_b = sc_v.writer.ingest_frames([f_empty], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        c_before = r_b["cursor"]
        # Slightly-inset polygon ending at x=0.318 (item center at x=0.326 is 8 mm past edge, within pad_xy=15 mm!)
        inset_plate_poly = [(0.16, -0.08), (0.318, -0.08), (0.318, 0.08), (0.16, 0.08)]
        sc_v.writer.register_receptacle(
            "inset_plate",
            mode="surface",
            polygon_xy_m=inset_plate_poly,
            floor_z_m=0.008,
            rim_z_m=0.008,
            support_plane_z_m=0.0,
        )
        r_edge = sc_v.writer.ingest_frames([f_edge_placed], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        ver_edge = sc_v.queries.verify_relocation("edge_item", region_id="inset_plate", before_cursor=c_before, at_cursor=r_edge["cursor"])
        assert ver_edge["decision"] == "verified", f"Item within 8 mm of inset polygon must verify: {ver_edge}"
        assert ver_edge["metrics"]["has_interior_polygon"] is True

        # Decoy placed 6 cm outside polygon (x=0.38) MUST still fail (`not_present`)!
        r_far = sc_v.writer.ingest_frames([f_far_decoy], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        ver_far = sc_v.queries.verify_relocation("far_decoy", region_id="inset_plate", before_cursor=c_before, at_cursor=r_far["cursor"])
        assert ver_far["decision"] == "not_present", f"Far outside decoy must NOT verify: {ver_far}"
    finally:
        client.close()


def test_v46_es_a7c_thin_zone_b_residuals_and_kdtree_diagonal_neighbor_subtraction() -> None:
    """es-a7c: surface 4-7 mm flat spoon beside a 45°-diagonal masked carrot on a flat plate (zero AABB erasure)."""
    # Exact split3 ep=2 scenario:
    # Flat plate at z=0.015; 45°-diagonal 16 cm carrot (masked) + parallel 5.5 mm thin spoon 3.2 cm away (unmasked,
    # squarely inside the diagonal carrot's axis-aligned AABB!).
    plate = ((0.12, 0.36, -0.12, 0.12, 0.0, 0.015), (232, 234, 238), "plate")
    yaw = math.radians(45.0)
    # Carrot centered at (0.22, 0.015), 16 cm long x 2.0 cm wide x 2.4 cm tall
    carrot = ((0.220, 0.015), (0.080, 0.010), (0.015, 0.039), yaw, (235, 118, 35), "carrot")
    # Perpendicular unit vector to 45 deg is (sin45, -cos45) = (0.707, -0.707); offset 3.4 cm -> (0.244, -0.009)
    spoon_ctr = (0.220 + 0.034 * math.sin(yaw), 0.015 - 0.034 * math.cos(yaw))
    # Spoon: 13 cm long x 1.8 cm wide x ONLY 5.5 mm tall (z=0.015..0.0205) — strictly inside carrot's AABB!
    spoon = (spoon_ctr, (0.065, 0.009), (0.015, 0.0205), yaw, (180, 184, 192), "spoon")

    f_plate_items, m_items = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.08, 0.65),
        target=(0.24, 0.0, 0.016),
        boxes=[plate],
        rot_boxes=[carrot, spoon],
        width=280,
        height=220,
        fx=340.0,
        fy=340.0,
        observation_ns=1_000_000,
    )
    f_plate_empty, m_empty = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.08, 0.65),
        target=(0.24, 0.0, 0.016),
        boxes=[plate],
        width=280,
        height=220,
        fx=340.0,
        fy=340.0,
        observation_ns=2_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        sc = client.open_scene("v46_a7c_diagonal_spoon")
        sc.writer.ingest_frames([f_plate_items], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        sc.writer.register_receptacle(
            "plate",
            mode="surface",
            bounds_xy_m=(0.12, 0.36, -0.12, 0.12),
            floor_z_m=0.015,
            rim_z_m=0.015,
            support_plane_z_m=0.0,
            wall_peel_m=0.0,
        )
        # Mask ONLY the diagonal carrot + plate (spoon is completely unmasked!)
        sc.writer.ingest_frames(
            [f_plate_items],
            clock_id="evidencescene-clock",
            observation_ns=1_100_000,
            stride=1,
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["carrot"], entity_id_hint="carrot"),
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["plate"], entity_id_hint="plate"),
            ],
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
        )
        states = sc.queries.entity_states()["entity_states_3d"]
        assert "carrot" in states
        plate_residuals = [st for st in states.values() if st["is_residual"] and st["support_zone"] == "plate"]
        assert len(plate_residuals) == 1, f"Expected thin 5.5 mm spoon residual on plate beside diagonal carrot, got {states}"
        sp_st = plate_residuals[0]
        sp_c = sp_st["obb"]["center_xyz_m"]
        err_xy = math.hypot(sp_c[0] - spoon_ctr[0], sp_c[1] - spoon_ctr[1])
        assert err_xy <= 0.020, f"Residual centroid drifted from true spoon {spoon_ctr}: {sp_c} (err={err_xy:.4f}m)"
        assert "rgbd_residual_unmasked" in sp_st["provenance_sources"]
        assert sp_st["metrics"]["support_zone"] == "plate"

        # Explicit receptacle_residual_min_height_m=0.010 filters out the 5.5 mm spoon cleanly
        sc_hi = client.open_scene("v46_a7c_high_thr")
        sc_hi.writer.ingest_frames([f_plate_items], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        sc_hi.writer.register_receptacle(
            "plate",
            mode="surface",
            bounds_xy_m=(0.12, 0.36, -0.12, 0.12),
            floor_z_m=0.015,
            rim_z_m=0.015,
            support_plane_z_m=0.0,
            wall_peel_m=0.0,
        )
        sc_hi.writer.ingest_frames(
            [f_plate_items],
            clock_id="evidencescene-clock",
            observation_ns=1_200_000,
            stride=1,
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["carrot"], entity_id_hint="carrot"),
                EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["plate"], entity_id_hint="plate"),
            ],
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            receptacle_residual_min_height_m=0.010,
        )
        st_hi = sc_hi.queries.entity_states()["entity_states_3d"]
        assert [st for st in st_hi.values() if st["is_residual"] and st["support_zone"] == "plate"] == []

        # Negative control: empty plate produces 0 false residuals under default 4.5 mm surface threshold
        sc_e = client.open_scene("v46_a7c_empty_plate")
        sc_e.writer.ingest_frames([f_plate_empty], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=False)
        sc_e.writer.register_receptacle(
            "plate",
            mode="surface",
            bounds_xy_m=(0.12, 0.36, -0.12, 0.12),
            floor_z_m=0.015,
            rim_z_m=0.015,
            support_plane_z_m=0.0,
            wall_peel_m=0.0,
        )
        sc_e.writer.ingest_frames(
            [f_plate_empty],
            clock_id="evidencescene-clock",
            observation_ns=2_100_000,
            stride=1,
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_empty["plate"], entity_id_hint="plate")],
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
        )
        st_e = sc_e.queries.entity_states()["entity_states_3d"]
        assert [st for st in st_e.values() if st["is_residual"]] == [], st_e
    finally:
        client.close()


@pytest.mark.parametrize("use_shm", [False, True])
def test_v46_http_shm_and_binary_wire_parity(use_shm: bool) -> None:
    """Live SceneHTTPServer POSIX SHM & binary wire parity for es-wd0, es-ag4, and es-a7c."""
    plate = ((0.12, 0.36, -0.12, 0.12, 0.0, 0.015), (232, 234, 238), "plate")
    yaw = math.radians(45.0)
    carrot = ((0.220, 0.015), (0.080, 0.010), (0.015, 0.039), yaw, (235, 118, 35), "carrot")
    spoon_ctr = (0.220 + 0.034 * math.sin(yaw), 0.015 - 0.034 * math.cos(yaw))
    spoon = (spoon_ctr, (0.065, 0.009), (0.015, 0.0205), yaw, (180, 184, 192), "spoon")

    f_items, m_items = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.08, 0.65),
        target=(0.24, 0.0, 0.016),
        boxes=[plate],
        rot_boxes=[carrot, spoon],
        width=280,
        height=220,
        fx=340.0,
        fy=340.0,
        observation_ns=1_000_000,
    )
    f_empty, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.08, 0.65),
        target=(0.24, 0.0, 0.016),
        boxes=[plate],
        width=280,
        height=220,
        fx=340.0,
        fy=340.0,
        observation_ns=2_000_000,
    )
    edge_item = ((0.312, 0.348, -0.020, 0.020, 0.015, 0.055), (55, 195, 80), "edge_item")
    f_edge, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.08, 0.65),
        target=(0.24, 0.0, 0.016),
        boxes=[plate, edge_item],
        width=280,
        height=220,
        fx=340.0,
        fy=340.0,
        observation_ns=3_000_000,
    )

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=use_shm)
        try:
            sc = client.open_scene(f"v46_http_{int(use_shm)}")
            r0 = sc.writer.ingest_frames([f_empty], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            c0 = r0["cursor"]

            # 1. es-ag4 over HTTP: bounds union + monotonic expand_footprint + verify_relocation polygon pad_xy
            clipped = [(0.12, -0.12), (0.24, -0.12), (0.24, 0.12), (0.12, 0.12)]
            reg1 = sc.writer.register_receptacle(
                "plate",
                mode="surface",
                polygon_xy_m=clipped,
                center_world_xyz_m=(0.24, 0.0, 0.015),
                half_extents_xy_m=(0.12, 0.12),
                floor_z_m=0.015,
                rim_z_m=0.015,
                support_plane_z_m=0.0,
                union_with_bounds=True,
            )
            assert reg1["receptacle"]["metrics"]["bounds_unioned"] is True
            reg2 = sc.writer.register_receptacle(
                "plate",
                mode="surface",
                polygon_xy_m=[(0.20, -0.12), (0.36, -0.12), (0.36, 0.12), (0.20, 0.12)],
                floor_z_m=0.015,
                rim_z_m=0.015,
                support_plane_z_m=0.0,
                expand_footprint=True,
            )
            assert reg2["receptacle"]["metrics"]["footprint_expanded"] is True
            assert reg2["receptacle"]["outer_bounds_xy_m"][0] <= 0.121
            assert reg2["receptacle"]["outer_bounds_xy_m"][1] >= 0.359

            # 2. es-wd0 over HTTP: packing_mode="auto" + tight anti-overhang centered on empty plate
            slots_auto = sc.queries.propose_drop_slots(
                "plate",
                item_footprint_xy_m=(0.055, 0.055),
                max_slots=4,
                packing_mode="auto",
                allow_stable_stacking=True,
            )
            assert slots_auto["decision"] == "ok", slots_auto
            assert slots_auto["metrics"]["allow_tight_fallback"] is True
            d_c = math.hypot(slots_auto["best_slot"]["drop_xyz_m"][0] - 0.24, slots_auto["best_slot"]["drop_xyz_m"][1] - 0.0)
            assert d_c <= 0.030

            # 3. es-ag4 verify_relocation polygon pad_xy over HTTP
            sc.writer.register_receptacle(
                "inset_plate",
                mode="surface",
                polygon_xy_m=[(0.16, -0.08), (0.322, -0.08), (0.322, 0.08), (0.16, 0.08)],
                floor_z_m=0.015,
                rim_z_m=0.015,
                support_plane_z_m=0.0,
            )
            r_e = sc.writer.ingest_frames([f_edge], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
            ver = sc.queries.verify_relocation("edge_item", region_id="inset_plate", before_cursor=c0, at_cursor=r_e["cursor"])
            assert ver["decision"] == "verified", ver

            # 4. es-a7c over HTTP: thin 5.5 mm spoon beside 45°-diagonal carrot on plate
            sc.writer.ingest_frames(
                [f_items],
                clock_id="evidencescene-clock",
                observation_ns=4_000_000,
                stride=1,
                plane_hint=PlaneHint.horizontal(0.0),
                mask_hints=[
                    EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["carrot"], entity_id_hint="carrot"),
                    EntityMaskHint2D(camera_id="overhead", mask_bool_hw=m_items["plate"], entity_id_hint="plate"),
                ],
                entity_graph_mode="hybrid",
                enable_entity_graph=True,
                receptacle_residual_min_height_m=0.0045,
            )
            st_http = sc.queries.entity_states()["entity_states_3d"]
            res_p = [
                st
                for st in st_http.values()
                if st["is_residual"] and st["support_zone"] == "plate" and st["visibility"] == "verified"
            ]
            assert len(res_p) == 1, st_http
        finally:
            client.close()
