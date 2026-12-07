"""ES v4.11.2 / es-y92 regression tests: pure-2D Minkowski rigid-body footprint wall clearance & optimal yaw in propose_drop_slots."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evidencescene import CalibratedRGBDFrame, PlaneHint, SceneClient, SceneHTTPServer, SceneService
from evidencescene.protocol.requests import DropSlotQueryParams
from evidencescene.spatial_relations.geometry import _points_in_polygon_and_edge_dist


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


def _render_boxes(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    width: int = 240,
    height: int = 200,
    fx: float = 300.0,
    fy: float = 300.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (0.0 - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (185, 185, 188), dtype=np.uint8)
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

    depth_m = np.where(np.isfinite(t_best) & (t_best <= 4.0), t_best, 0.0).reshape(height, width).astype(np.float32)
    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        sensor_clock_id="sim",
        observation_ns=observation_ns,
    )


def _walled_box(x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.014, rim_z: float = 0.09) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    col = (145, 110, 75)
    return [
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), col),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), col),
        ((x0, x0 + wall_t, y0 + wall_t, y1 - wall_t, 0.0, rim_z), col),
        ((x1 - wall_t, x1, y0 + wall_t, y1 - wall_t, 0.0, rim_z), col),
    ]


def _verify_all_corners_inside_box(
    drop_xy: tuple[float, float],
    dx: float,
    dy: float,
    yaw: float,
    bounds: tuple[float, float, float, float],
    *,
    tol: float = 1e-4,
) -> None:
    x0, x1, y0, y1 = bounds
    hx, hy = 0.5 * dx, 0.5 * dy
    c, s = math.cos(yaw), math.sin(yaw)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            px = drop_xy[0] + sx * hx * c - sy * hy * s
            py = drop_xy[1] + sx * hx * s + sy * hy * c
            assert x0 - tol <= px <= x1 + tol, f"X overhang: corner {px:.5f} outside [{x0:.5f}, {x1:.5f}]"
            assert y0 - tol <= py <= y1 + tol, f"Y overhang: corner {py:.5f} outside [{y0:.5f}, {y1:.5f}]"


def test_v4112_es_y92_elongated_item_minkowski_wall_clearance_and_optimal_yaw() -> None:
    """Reproduces RoboDojo 16.2x5.6 cm item in 16.8x16.8 cm container: zero wall overhang across balanced/tight/auto + optimal yaw."""
    # Exact 16.8 x 16.8 cm interior cavity: in_x in [0.000, 0.168], in_y in [0.000, 0.168]
    wall_t = 0.016
    bx0, bx1, by0, by1 = -wall_t, 0.168 + wall_t, -wall_t, 0.168 + wall_t
    walls = _walled_box(bx0, bx1, by0, by1, wall_t=wall_t, rim_z=0.09)
    in_bounds = (0.0, 0.168, 0.0, 0.168)

    f_empty = _render_boxes("overhead", cam_pos=(0.084, 0.084, 0.65), target=(0.084, 0.084, 0.02), boxes=walls, observation_ns=1_000_000)
    # Obstacle occupying left strip x in [0.002, 0.056] -> only yaw=pi/2 (long axis along Y) fits on right!
    obs_left = ((0.002, 0.056, 0.004, 0.164, 0.0, 0.055), (60, 150, 190))
    f_left_occ = _render_boxes("overhead", cam_pos=(0.084, 0.084, 0.65), target=(0.084, 0.084, 0.02), boxes=[*walls, obs_left], observation_ns=2_000_000)
    # Obstacle occupying bottom strip y in [0.002, 0.056] -> only yaw=0 (long axis along X) fits on top!
    obs_bot = ((0.004, 0.164, 0.002, 0.056, 0.0, 0.055), (190, 80, 60))
    f_bot_occ = _render_boxes("overhead", cam_pos=(0.084, 0.084, 0.65), target=(0.084, 0.084, 0.02), boxes=[*walls, obs_bot], observation_ns=3_000_000)

    # DropSlotQueryParams round-trip for item_yaw_rad
    qp = DropSlotQueryParams(region_id="box", item_footprint_xy_m=(0.162, 0.056), item_yaw_rad=0.5)
    assert DropSlotQueryParams.from_payload(qp.to_payload()) == qp

    client = SceneClient.in_process(SceneService())
    try:
        sc = client.open_scene("es_y92_robodojo_box")
        sc.writer.ingest_frames([f_empty], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        sc.writer.register_receptacle(
            "box168",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.09,
            wall_peel_m=wall_t,
        )

        # 1. Fixed item_yaw_rad=0.0 (16.2 cm along X): EVERY slot in balanced, tight, and auto MUST center X in [0.081, 0.087]!
        for mode in ("balanced", "tight", "auto"):
            res = sc.queries.propose_drop_slots(
                "box168",
                item_footprint_xy_m=(0.162, 0.056),
                item_yaw_rad=0.0,
                packing_mode=mode,
                max_slots=4,
            )
            assert res["decision"] == "ok" and len(res["slots"]) >= 1, (mode, res)
            assert res["metrics"]["footprint_minkowski_enforced"] is True
            assert res["metrics"]["footprint_exceeds_receptacle"] is False
            for s in res["slots"]:
                assert s["footprint_wall_clearance_m"] >= -1e-5, (mode, s)
                assert abs(s["recommended_yaw_rad"] - 0.0) <= 1e-4
                _verify_all_corners_inside_box((s["drop_xyz_m"][0], s["drop_xyz_m"][1]), 0.162, 0.056, 0.0, in_bounds)

        # 2. Fixed item_yaw_rad=pi/2 (16.2 cm along Y): EVERY slot MUST center Y in [0.081, 0.087]!
        res_90 = sc.queries.propose_drop_slots(
            "box168",
            item_footprint_xy_m=(0.162, 0.056),
            item_yaw_rad=0.5 * math.pi,
            packing_mode="tight",
            max_slots=4,
        )
        assert res_90["decision"] == "ok"
        for s in res_90["slots"]:
            assert s["footprint_wall_clearance_m"] >= -1e-5
            _verify_all_corners_inside_box((s["drop_xyz_m"][0], s["drop_xyz_m"][1]), 0.162, 0.056, 0.5 * math.pi, in_bounds)

        # 3. Left obstacle blocks x in [0.002, 0.056]: free yaw MUST pick yaw ≈ pi/2 on the open right strip!
        sc.writer.ingest_frames([f_left_occ], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        res_left = sc.queries.propose_drop_slots(
            "box168",
            item_footprint_xy_m=(0.162, 0.056),
            packing_mode="auto",
            max_slots=2,
        )
        assert res_left["decision"] == "ok" and res_left["best_slot"] is not None, res_left
        bs_l = res_left["best_slot"]
        assert abs(math.sin(bs_l["recommended_yaw_rad"])) >= 0.99, bs_l
        assert bs_l["footprint_wall_clearance_m"] >= -1e-5, bs_l
        assert bs_l["drop_xyz_m"][0] >= 0.056 + 0.025, bs_l
        _verify_all_corners_inside_box(
            (bs_l["drop_xyz_m"][0], bs_l["drop_xyz_m"][1]), 0.162, 0.056, bs_l["recommended_yaw_rad"], in_bounds
        )
        # Fixed yaw=0.0 on the SAME left-blocked box MUST fail closed in balanced (collides with left obstacle!)
        res_left_0 = sc.queries.propose_drop_slots(
            "box168",
            item_footprint_xy_m=(0.162, 0.056),
            item_yaw_rad=0.0,
            packing_mode="balanced",
        )
        assert res_left_0["decision"] == "full", res_left_0

        # 4. Bottom obstacle blocks y in [0.002, 0.056]: free yaw MUST pick yaw ≈ 0.0 on the open top strip!
        sc.writer.ingest_frames([f_bot_occ], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        res_bot = sc.queries.propose_drop_slots(
            "box168",
            item_footprint_xy_m=(0.162, 0.056),
            packing_mode="auto",
            max_slots=2,
        )
        assert res_bot["decision"] == "ok" and res_bot["best_slot"] is not None, res_bot
        bs_b = res_bot["best_slot"]
        assert abs(math.cos(bs_b["recommended_yaw_rad"])) >= 0.99, bs_b
        assert bs_b["footprint_wall_clearance_m"] >= -1e-5, bs_b
        assert bs_b["drop_xyz_m"][1] >= 0.056 + 0.025, bs_b
        _verify_all_corners_inside_box(
            (bs_b["drop_xyz_m"][0], bs_b["drop_xyz_m"][1]), 0.162, 0.056, bs_b["recommended_yaw_rad"], in_bounds
        )
    finally:
        client.close()


def test_v4112_es_y92_tight_fit_grid_snap_diagonal_only_oversized_and_rotated_polygon() -> None:
    """Verifies grid-quantization-free tight fit, diagonal-only fit, oversized fail-closed, and 30-deg rotated polygon alignment."""
    # 1. Tight 16.4 x 16.4 cm interior box (only +1 mm per side for 16.2 cm object; 8 mm grid pitch!)
    wall_t = 0.016
    bx0, bx1, by0, by1 = -wall_t, 0.164 + wall_t, -wall_t, 0.164 + wall_t
    walls = _walled_box(bx0, bx1, by0, by1, wall_t=wall_t, rim_z=0.09)
    f_box = _render_boxes("overhead", cam_pos=(0.082, 0.082, 0.65), target=(0.082, 0.082, 0.02), boxes=walls, observation_ns=1_000_000)

    # 2. 18 x 8 cm rectangular interior polygon rotated +30 deg in world XY
    rot_ang = math.radians(30.0)
    ca, sa = math.cos(rot_ang), math.sin(rot_ang)
    pcx, pcy = 0.08, 0.08
    local_corners = [(-0.09, -0.04), (0.09, -0.04), (0.09, 0.04), (-0.09, 0.04)]
    rot_poly = tuple((pcx + lx * ca - ly * sa, pcy + lx * sa + ly * ca) for lx, ly in local_corners)
    f_open = _render_boxes("overhead", cam_pos=(0.08, 0.08, 0.65), target=(0.08, 0.08, 0.0), boxes=[], observation_ns=2_000_000)

    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as srv:
        client = SceneClient.connect(srv.url)
        try:
            # --- Box 16.4 x 16.4 cm tests over live HTTP ---
            sc = client.open_scene("es_y92_tight_and_diag")
            sc.writer.ingest_frames([f_box], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
            sc.writer.register_receptacle(
                "box164",
                mode="container",
                bounds_xy_m=(bx0, bx1, by0, by1),
                floor_z_m=0.0,
                rim_z_m=0.09,
                wall_peel_m=wall_t,
            )

            # (a) 16.2 x 5.6 cm fits with +1 mm clearance despite 8 mm grid pitch (no quantization rejection!)
            res_tight = sc.queries.propose_drop_slots("box164", item_footprint_xy_m=(0.162, 0.056), item_yaw_rad=0.0, packing_mode="balanced")
            assert res_tight["decision"] == "ok", res_tight
            bs = res_tight["best_slot"]
            assert bs["footprint_wall_clearance_m"] >= -1e-5
            _verify_all_corners_inside_box((bs["drop_xyz_m"][0], bs["drop_xyz_m"][1]), 0.162, 0.056, 0.0, (0.0, 0.164, 0.0, 0.164))

            # (b) 17.6 x 5.2 cm does NOT fit at yaw=0.0 (17.6 > 16.4), but DOES fit diagonally at 45 deg!
            #     (0.5*(17.6+5.2)*0.7071 = 8.06 cm < 8.20 cm!)
            res_axis_fail = sc.queries.propose_drop_slots("box164", item_footprint_xy_m=(0.176, 0.052), item_yaw_rad=0.0, packing_mode="auto")
            assert res_axis_fail["decision"] == "full"
            assert res_axis_fail["reason"] == "item_footprint_exceeds_receptacle_interior"
            assert res_axis_fail["metrics"]["footprint_exceeds_receptacle"] is True

            res_diag = sc.queries.propose_drop_slots("box164", item_footprint_xy_m=(0.176, 0.052), packing_mode="auto")
            assert res_diag["decision"] == "ok", res_diag
            bs_d = res_diag["best_slot"]
            assert abs(math.sin(2.0 * bs_d["recommended_yaw_rad"])) >= 0.99, bs_d  # ±45 deg!
            assert bs_d["footprint_wall_clearance_m"] >= -1e-5
            _verify_all_corners_inside_box(
                (bs_d["drop_xyz_m"][0], bs_d["drop_xyz_m"][1]), 0.176, 0.052, bs_d["recommended_yaw_rad"], (0.0, 0.164, 0.0, 0.164)
            )

            # (c) 22.0 x 8.0 cm exceeds 16.4 x 16.4 cm at EVERY orientation -> fail closed even in auto + stacking!
            res_over = sc.queries.propose_drop_slots(
                "box164",
                item_footprint_xy_m=(0.220, 0.080),
                packing_mode="auto",
                allow_stable_stacking=True,
            )
            assert res_over["decision"] == "full"
            assert res_over["reason"] == "item_footprint_exceeds_receptacle_interior"
            assert res_over["metrics"]["footprint_exceeds_receptacle"] is True

            # --- 30-deg rotated 18 x 8 cm interior polygon ---
            sc_p = client.open_scene("es_y92_rot_poly")
            sc_p.writer.ingest_frames([f_open], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
            sc_p.writer.register_receptacle(
                "tray30",
                mode="container",
                polygon_xy_m=rot_poly,
                floor_z_m=0.0,
                rim_z_m=0.06,
                wall_peel_m=0.0,
            )
            # Fixed yaw=0.0 does NOT fit a 16x5 cm item inside a 30-deg rotated 18x8 cm tray!
            res_p0 = sc_p.queries.propose_drop_slots("tray30", item_footprint_xy_m=(0.160, 0.050), item_yaw_rad=0.0, packing_mode="auto")
            assert res_p0["decision"] == "full" and res_p0["reason"] == "item_footprint_exceeds_receptacle_interior"

            # Free yaw discovers the 30-deg polygon principal edge angle!
            res_pfree = sc_p.queries.propose_drop_slots("tray30", item_footprint_xy_m=(0.160, 0.050), packing_mode="auto")
            assert res_pfree["decision"] == "ok", res_pfree
            bs_p = res_pfree["best_slot"]
            ang_diff = min(abs(bs_p["recommended_yaw_rad"] - rot_ang), math.pi - abs(bs_p["recommended_yaw_rad"] - rot_ang))
            assert ang_diff <= math.radians(2.0), f"Expected ~30 deg yaw, got {math.degrees(bs_p['recommended_yaw_rad']):.2f} deg"
            assert bs_p["footprint_wall_clearance_m"] >= -1e-5
            # Verify all 4 rotated corners lie strictly inside rot_poly
            hx, hy = 0.080, 0.025
            cy_p, sy_p = math.cos(bs_p["recommended_yaw_rad"]), math.sin(bs_p["recommended_yaw_rad"])
            corners = np.array(
                [
                    [bs_p["drop_xyz_m"][0] + sx * hx * cy_p - sy * hy * sy_p, bs_p["drop_xyz_m"][1] + sx * hx * sy_p + sy * hy * cy_p]
                    for sx in (-1.0, 1.0)
                    for sy in (-1.0, 1.0)
                ],
                dtype=np.float64,
            )
            in_p, _ = _points_in_polygon_and_edge_dist(corners, rot_poly)
            assert bool(np.all(in_p)), f"Corners escaped rotated polygon: {corners}"
        finally:
            client.close()
