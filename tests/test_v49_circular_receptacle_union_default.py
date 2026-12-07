"""ES v4.9 regression tests for es-1wp: default `union_with_bounds=False` in `register_receptacle`.

Verifies that:
1. Passing a circular `mask_bool_hw` or circular `polygon_xy_m` alongside coarse circumscribing
   AABB bounds (`center_world_xyz_m + half_extents_xy_m` or `bounds_xy_m`) preserves a circular
   polygon hull (`area / (pi * r^2) <= 1.08`), rejects circumscribing corner points
   `(cx + 0.88*r, cy + 0.88*r)` as strictly outside, and prevents Silent False Completions in
   `verify_relocation` for items resting on tabletop corners outside the circular rim.
2. Explicit opt-in `union_with_bounds=True` still preserves rectangular union behavior for
   rectangular bins/trays.
3. Live `SceneHTTPServer` POSIX SHM and binary wire parity enforce `union_with_bounds=False`
   by default and honor explicit `union_with_bounds=True`.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pytest

from evidencescene.client import SceneClient
from evidencescene.primitives import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_relations.geometry import _points_in_polygon_and_edge_dist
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


def _polygon_area_xy(poly: Sequence[Sequence[float]]) -> float:
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _render_plate_scene(
    camera_id: str,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    plate_center: tuple[float, float],
    plate_radius: float,
    plate_z: float = 0.008,
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 260.0,
    fy: float = 260.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    T_wc = _look_at_world_from_camera(cam_pos, target)
    cx_p, cy_p = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx_p], [0.0, fy, cy_p], [0.0, 0.0, 1.0]], dtype=np.float64)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    d_cam = np.stack([(us - cx_p) / fx, (vs - cy_p) / fy, np.ones_like(us)], axis=-1)
    d_w = d_cam @ T_wc[:3, :3].T
    o_w = T_wc[:3, 3]

    t_best = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    hit_id = np.full((height, width), -1, dtype=np.int32)
    labels: list[str] = ["plate"]

    dz = d_w[..., 2]
    down = dz < -1e-6
    t_fl = np.where(down, (0.0 - o_w[2]) / np.where(down, dz, -1.0), np.inf)
    fl_hit = down & (t_fl > 0.04) & (t_fl < t_best)
    t_best = np.where(fl_hit, t_fl, t_best)
    rgb[fl_hit] = (176, 172, 166)

    # Circular flat plate disk at z = plate_z
    t_pl = np.where(down, (float(plate_z) - o_w[2]) / np.where(down, dz, -1.0), np.inf)
    px = o_w[0] + t_pl * d_w[..., 0] - float(plate_center[0])
    py = o_w[1] + t_pl * d_w[..., 1] - float(plate_center[1])
    pl_hit = down & (t_pl > 0.04) & (t_pl < t_best) & ((px * px + py * py) <= float(plate_radius) ** 2)
    t_best = np.where(pl_hit, t_pl, t_best)
    rgb[pl_hit] = (238, 240, 244)
    hit_id[pl_hit] = 0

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
    masks = {lbl: (hit_id == idx) for idx, lbl in enumerate(labels)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        min_depth_m=0.03,
        max_depth_m=2.5,
        mount="head",
        observation_ns=int(observation_ns),
    )
    return frame, masks


def test_v49_es_1wp_circular_mask_and_polygon_default_no_square_inflation() -> None:
    """es-1wp (P1): default union_with_bounds=False preserves circular hull & rejects corner SFC; opt-in True unions."""
    cx, cy, r = 0.24, 0.0, 0.12
    circle_area = math.pi * r * r
    corner_pt = (cx + 0.88 * r, cy + 0.88 * r)  # radial distance = 1.244*r -> strictly outside circle, inside AABB!
    inside_pt = (cx + 0.40 * r, cy - 0.10 * r)

    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        sc = client.open_scene("v49_1wp_circle")
        f_empty, m_empty = _render_plate_scene(
            "overhead",
            cam_pos=(cx, cy - 0.02, 0.62),
            target=(cx, cy, 0.008),
            plate_center=(cx, cy),
            plate_radius=r,
            observation_ns=1_000_000,
        )
        r0 = sc.writer.ingest_frames([f_empty], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        before_cur = r0["cursor"]

        # 1. Circular mask + circumscribing AABB bounds using DEFAULT union_with_bounds=False
        reg_def = sc.writer.register_receptacle(
            "circular_plate",
            mode="surface",
            mask_bool_hw=m_empty["plate"],
            camera_id="overhead",
            center_world_xyz_m=(cx, cy, 0.008),
            half_extents_xy_m=(r, r),
        )
        rec_def = reg_def["receptacle"]
        assert rec_def["metrics"]["bounds_unioned"] is False, rec_def["metrics"]
        poly_def = rec_def["outer_polygon_xy_m"]
        assert poly_def is not None and len(poly_def) >= 8, poly_def
        ratio_def = _polygon_area_xy(poly_def) / circle_area
        assert 0.85 <= ratio_def <= 1.08, f"Expected circular hull ratio <=1.08, got {ratio_def:.4f}"

        # Circumscribing corner point (cx + 0.88*r, cy + 0.88*r) MUST be strictly outside circular hull!
        in_corner, dist_corner = _points_in_polygon_and_edge_dist(
            np.array([[corner_pt[0], corner_pt[1]], [inside_pt[0], inside_pt[1]]], dtype=np.float64),
            poly_def,
        )
        assert bool(in_corner[0]) is False and float(dist_corner[0]) >= 0.020, (in_corner, dist_corner)
        assert bool(in_corner[1]) is True, (in_corner, dist_corner)

        # 2. Item sitting on the tabletop at the circumscribing corner MUST NOT verify (zero SFC!)
        corner_item = (
            (corner_pt[0] - 0.014, corner_pt[0] + 0.014, corner_pt[1] - 0.014, corner_pt[1] + 0.014, 0.0, 0.036),
            (225, 85, 55),
            "corner_item",
        )
        f_corner, _ = _render_plate_scene(
            "overhead",
            cam_pos=(cx, cy - 0.02, 0.62),
            target=(cx, cy, 0.008),
            plate_center=(cx, cy),
            plate_radius=r,
            boxes=[corner_item],
            observation_ns=2_000_000,
        )
        r_corner = sc.writer.ingest_frames([f_corner], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        v_corner = sc.queries.verify_relocation("tomato", region_id="circular_plate", before_cursor=before_cur, at_cursor=r_corner["cursor"])
        assert v_corner["decision"] == "not_present", f"Phantom square-corner SFC triggered: {v_corner}"

        # 3. Item resting inside the circular plate DOES verify cleanly
        inside_item = (
            (inside_pt[0] - 0.016, inside_pt[0] + 0.016, inside_pt[1] - 0.016, inside_pt[1] + 0.016, 0.008, 0.044),
            (225, 85, 55),
            "inside_item",
        )
        f_inside, _ = _render_plate_scene(
            "overhead",
            cam_pos=(cx, cy - 0.02, 0.62),
            target=(cx, cy, 0.008),
            plate_center=(cx, cy),
            plate_radius=r,
            boxes=[inside_item],
            observation_ns=3_000_000,
        )
        r_inside = sc.writer.ingest_frames([f_inside], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        v_inside = sc.queries.verify_relocation("tomato", region_id="circular_plate", before_cursor=before_cur, at_cursor=r_inside["cursor"])
        assert v_inside["decision"] == "verified", v_inside

        # 4. Circular explicit `polygon_xy_m` + circumscribing `bounds_xy_m` with default union_with_bounds=False
        circ_poly = [
            (cx + r * math.cos(2.0 * math.pi * k / 24.0), cy + r * math.sin(2.0 * math.pi * k / 24.0))
            for k in range(24)
        ]
        reg_poly = sc.writer.register_receptacle(
            "circular_poly_plate",
            mode="surface",
            polygon_xy_m=circ_poly,
            bounds_xy_m=(cx - r, cx + r, cy - r, cy + r),
            floor_z_m=0.008,
        )["receptacle"]
        assert reg_poly["metrics"]["bounds_unioned"] is False
        assert _polygon_area_xy(reg_poly["outer_polygon_xy_m"]) / circle_area <= 1.02
        in_c2, _ = _points_in_polygon_and_edge_dist(
            np.array([[corner_pt[0], corner_pt[1]]], dtype=np.float64),
            reg_poly["outer_polygon_xy_m"],
        )
        assert bool(in_c2[0]) is False

        # 5. Explicit opt-in `union_with_bounds=True` still preserves rectangular union behavior!
        reg_opt = sc.writer.register_receptacle(
            "rect_opt_in_tray",
            mode="surface",
            polygon_xy_m=circ_poly,
            bounds_xy_m=(cx - r, cx + r, cy - r, cy + r),
            floor_z_m=0.008,
            union_with_bounds=True,
        )["receptacle"]
        assert reg_opt["metrics"]["bounds_unioned"] is True
        ratio_opt = _polygon_area_xy(reg_opt["outer_polygon_xy_m"]) / circle_area
        assert ratio_opt >= 1.24, f"Expected rectangular union ratio ~1.273, got {ratio_opt:.4f}"
        in_c3, _ = _points_in_polygon_and_edge_dist(
            np.array([[corner_pt[0], corner_pt[1]]], dtype=np.float64),
            reg_opt["outer_polygon_xy_m"],
        )
        assert bool(in_c3[0]) is True
    finally:
        client.close()


@pytest.mark.parametrize("use_shm", [False, True])
def test_v49_http_shm_and_binary_wire_default_union_with_bounds_false(use_shm: bool) -> None:
    """Live SceneHTTPServer POSIX SHM & binary wire parity for es-1wp default union_with_bounds=False."""
    cx, cy, r = 0.24, 0.0, 0.12
    circle_area = math.pi * r * r
    corner_pt = (cx + 0.88 * r, cy + 0.88 * r)
    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=use_shm)
        try:
            sc = client.open_scene(f"v49_http_1wp_{int(use_shm)}")
            f0, m0 = _render_plate_scene(
                "overhead",
                cam_pos=(cx, cy - 0.02, 0.62),
                target=(cx, cy, 0.008),
                plate_center=(cx, cy),
                plate_radius=r,
                observation_ns=1_000_000,
            )
            sc.writer.ingest_frames([f0], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=False)

            rec_def = sc.writer.register_receptacle(
                "plate_http_default",
                mode="surface",
                mask_bool_hw=m0["plate"],
                camera_id="overhead",
                center_world_xyz_m=(cx, cy, 0.008),
                half_extents_xy_m=(r, r),
            )["receptacle"]
            assert rec_def["metrics"]["bounds_unioned"] is False
            assert _polygon_area_xy(rec_def["outer_polygon_xy_m"]) / circle_area <= 1.08
            in_def, _ = _points_in_polygon_and_edge_dist(
                np.array([[corner_pt[0], corner_pt[1]]], dtype=np.float64),
                rec_def["outer_polygon_xy_m"],
            )
            assert bool(in_def[0]) is False

            rec_true = sc.writer.register_receptacle(
                "plate_http_union_true",
                mode="surface",
                mask_bool_hw=m0["plate"],
                camera_id="overhead",
                center_world_xyz_m=(cx, cy, 0.008),
                half_extents_xy_m=(r, r),
                union_with_bounds=True,
            )["receptacle"]
            assert rec_true["metrics"]["bounds_unioned"] is True
            assert _polygon_area_xy(rec_true["outer_polygon_xy_m"]) / circle_area >= 1.24
            in_true, _ = _points_in_polygon_and_edge_dist(
                np.array([[corner_pt[0], corner_pt[1]]], dtype=np.float64),
                rec_true["outer_polygon_xy_m"],
            )
            assert bool(in_true[0]) is True
        finally:
            client.close()
