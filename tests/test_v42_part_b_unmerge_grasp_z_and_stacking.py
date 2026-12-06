"""EvidenceScene v4.2 Part B test suite: Grasp Z Semantics, Crowded-Pile Unmerging & Dense-Pile Drop Slots.

Verifies over both ``SceneClient.in_process`` and remote ``SceneHTTPServer``:
- P0-2a: Explicit world-frame ``top_surface_z_m``, ``pinch_z_m`` (== ``grasp_xyz_m[2]``), and
  ``grasp_depth_below_top_m`` on every ``AffordanceProposal`` / ``best_proposal`` across solid body,
  thin-edge pinch, spherical wrap, and hollow-rim grasp modes (plus ``grasp_geometry``).
- P0-2b: Crowded-pile 3D cluster unmerging in both ``ingest_frames(..., unmerge_crowded_clusters=...)``
  and ``merge_region_observation(..., unmerge_crowded_clusters=True)`` for:
    (1) touching differently-colored objects (0 mm gap),
    (2) touching same-color objects of different heights,
    (3) touching same-color domed objects separated by a height valley,
  while NEVER over-splitting single solid uniform boxes or concave bowls.
- P1-3: Dense-pile ``propose_drop_slots`` with ``packing_mode="tight"`` and optional flat-top
  ``allow_stable_stacking=True`` capped by ``max_stack_height_m``, rejecting steep unstable slopes
  and still failing closed with ``occluded_unknown`` on occluded cavities.
"""

from __future__ import annotations

import numpy as np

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
    T = _look_at(cam_pos, target)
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


def _bin_wall_boxes(
    x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.016, rim_z: float = 0.140, color=(85, 115, 165)
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    return [
        ((x0, x0 + wall_t, y0, y1, 0.0, rim_z), color),
        ((x1 - wall_t, x1, y0, y1, 0.0, rim_z), color),
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), color),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), color),
    ]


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
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=True,
    )

    # Check solid body top-down (entity_affordances AND grasp_geometry)
    aff_solid = scene.queries.entity_affordances("solid_blk", seed_world_xyz_m=(-0.155, 0.0, 0.055), max_jaw_width_m=0.085)
    assert aff_solid["decision"] == "ready" and aff_solid["best_proposal"] is not None, aff_solid
    _assert_explicit_grasp_z_fields(aff_solid["best_proposal"], expected_top_z=0.060)
    assert float(aff_solid["best_proposal"]["grasp_depth_below_top_m"]) >= 0.014
    for pr in aff_solid["proposals"]:
        _assert_explicit_grasp_z_fields(pr, expected_top_z=0.060)

    gg_solid = scene.queries.grasp_geometry("solid_blk", seed_world_xyz_m=(-0.155, 0.0, 0.055), max_jaw_width_m=0.085)
    assert gg_solid["decision"] == "ready", gg_solid
    _assert_explicit_grasp_z_fields(gg_solid, expected_top_z=0.060)

    # Check thin-edge pinch
    aff_thin = scene.queries.entity_affordances("thin_utensil", seed_world_xyz_m=(0.04, 0.0, 0.014), max_jaw_width_m=0.085)
    assert aff_thin["decision"] == "ready" and aff_thin["best_proposal"] is not None, aff_thin
    assert aff_thin["best_proposal"]["grasp_mode"] == "thin_edge_pinch", aff_thin["best_proposal"]
    _assert_explicit_grasp_z_fields(aff_thin["best_proposal"], expected_top_z=0.016, tol_top=0.006)
    assert float(aff_thin["best_proposal"]["grasp_depth_below_top_m"]) > 0.001

    # Check spherical deep wrap
    aff_sph = scene.queries.entity_affordances("apple", seed_world_xyz_m=(0.0, 0.14, 0.055), max_jaw_width_m=0.085)
    assert aff_sph["decision"] == "ready" and aff_sph["best_proposal"] is not None, aff_sph
    assert aff_sph["best_proposal"]["grasp_mode"] == "spherical_deep_wrap", aff_sph["best_proposal"]
    _assert_explicit_grasp_z_fields(aff_sph["best_proposal"], expected_top_z=0.064, tol_top=0.010)
    assert float(aff_sph["best_proposal"]["grasp_depth_below_top_m"]) >= 0.018

    # Check hollow rim pinch
    aff_bowl = scene.queries.entity_affordances("bowl", seed_world_xyz_m=(0.18, 0.0, 0.055), max_jaw_width_m=0.085)
    assert aff_bowl["decision"] == "ready" and aff_bowl["best_proposal"] is not None, aff_bowl
    assert aff_bowl["best_proposal"]["grasp_mode"] == "hollow_rim_pinch", aff_bowl["best_proposal"]
    _assert_explicit_grasp_z_fields(aff_bowl["best_proposal"], expected_top_z=0.065, tol_top=0.008)
    assert float(aff_bowl["best_proposal"]["grasp_depth_below_top_m"]) >= 0.012


def test_v42_p0_2_crowded_pile_unmerging_color_height_and_dome_valleys() -> None:
    """P0-2b: Crowded-pile 3D cluster unmerging splits touching multi-color, multi-height, and domed piles without over-splitting singles."""
    svc = SceneService()
    client = SceneClient.in_process(svc)

    # --- (a) 3 touching differently-colored cubes (0 mm gap!) inside a registered bin ---
    scene_bin = client.open_scene("pile_bin_color")
    bx0, bx1, by0, by1 = 0.00, 0.22, -0.09, 0.09
    bin_walls = _bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.014, rim_z=0.130)
    # 3 touching 4.5 cm cubes flush side-by-side (0 mm gap!): red, blue, green
    cube_red = ((0.035, 0.080, -0.024, 0.024, 0.0, 0.050), (225, 45, 45))
    cube_blue = ((0.080, 0.125, -0.024, 0.024, 0.0, 0.050), (45, 75, 225))
    cube_green = ((0.125, 0.170, -0.024, 0.024, 0.0, 0.050), (45, 210, 75))

    f_wr = _render_scene(
        "wrist",
        cam_pos=(0.11, -0.02, 0.40),
        target=(0.11, 0.0, 0.02),
        boxes=[*bin_walls, cube_red, cube_blue, cube_green],
        width=240,
        height=190,
        fx=300.0,
        fy=300.0,
        mount="wrist",
        observation_ns=10_000_000,
    )
    scene_bin.writer.ingest_frames(
        [f_wr],
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=True,
        unmerge_crowded_clusters="off",
    )
    scene_bin.writer.register_receptacle(
        "pile_bin",
        mode="container",
        bounds_xy_m=(bx0, bx1, by0, by1),
        floor_z_m=0.0,
        rim_z_m=0.130,
        wall_peel_m=0.018,
    )

    # With unmerge_crowded_clusters=False -> naive 2D CC merges all 3 touching cubes into 1 blob!
    m_off = scene_bin.writer.merge_region_observation(
        "pile_bin",
        [f_wr],
        replace=True,
        unmerge_crowded_clusters=False,
        observation_ns=20_000_000,
    )
    assert len(m_off["interior_entity_ids"]) == 1, f"Expected 1 merged blob when unmerging off, got {m_off}"

    # With unmerge_crowded_clusters=True (default!) -> cleanly unmerges into 3 distinct graspable entities!
    m_on = scene_bin.writer.merge_region_observation(
        "pile_bin",
        [f_wr],
        replace=True,
        unmerge_crowded_clusters=True,
        observation_ns=30_000_000,
    )
    assert len(m_on["interior_entity_ids"]) == 3, f"Expected 3 unmerged cubes, got {m_on}"
    states = scene_bin.queries.entity_states()["entity_states_3d"]
    xs = sorted(float(states[eid]["obb"]["center_xyz_m"][0]) for eid in m_on["interior_entity_ids"])
    for got_x, exp_x in zip(xs, (0.0575, 0.1025, 0.1475)):
        assert abs(got_x - exp_x) <= 0.014, (xs, (0.0575, 0.1025, 0.1475))
    for eid in m_on["interior_entity_ids"]:
        assert "rgbd_pile_unmerged" in states[eid]["provenance_sources"], states[eid]["provenance_sources"]
        aff = scene_bin.queries.entity_affordances(eid, max_jaw_width_m=0.085, check_neighbor_clearance=False)
        assert aff["decision"] == "ready" and aff["best_proposal"] is not None, (eid, aff)
        _assert_explicit_grasp_z_fields(aff["best_proposal"], expected_top_z=0.050, tol_top=0.010)

    # Also verify ingest_frames(..., unmerge_crowded_clusters="auto") unmerges touching tabletop cubes
    scene_tbl = client.open_scene("pile_table_auto")
    f_tbl = _render_scene(
        "overhead",
        cam_pos=(0.10, -0.05, 0.48),
        target=(0.10, 0.0, 0.02),
        boxes=[cube_red, cube_blue, cube_green],
        width=240,
        height=190,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_tbl.writer.ingest_frames([f_tbl], plane_hint=PlaneHint.horizontal(0.0), unmerge_crowded_clusters="off")
    assert len(scene_tbl.queries.entity_states()["entity_states_3d"]) == 1

    scene_tbl.reset(reason="check_auto_unmerge")
    scene_tbl.writer.ingest_frames([f_tbl], plane_hint=PlaneHint.horizontal(0.0), unmerge_crowded_clusters="auto")
    tbl_states = scene_tbl.queries.entity_states()["entity_states_3d"]
    assert len(tbl_states) == 3, list(tbl_states.keys())
    assert all("rgbd_pile_unmerged" in st["provenance_sources"] for st in tbl_states.values())

    # --- (b) 2 touching SAME-COLOR blocks of DIFFERENT heights (0 mm gap!) ---
    scene_h = client.open_scene("pile_same_color_height")
    beige = (195, 175, 145)
    tall_blk = ((-0.055, -0.005, -0.025, 0.025, 0.0, 0.085), beige)
    short_blk = ((-0.005, 0.045, -0.025, 0.025, 0.0, 0.042), beige)
    f_h = _render_scene(
        "overhead",
        cam_pos=(0.0, -0.04, 0.48),
        target=(0.0, 0.0, 0.03),
        boxes=[tall_blk, short_blk],
        width=240,
        height=190,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_h.writer.ingest_frames([f_h], plane_hint=PlaneHint.horizontal(0.0), unmerge_crowded_clusters="auto")
    h_states = scene_h.queries.entity_states()["entity_states_3d"]
    assert len(h_states) == 2, f"Expected 2 height-step unmerged same-color blocks, got {len(h_states)}"
    assert all("rgbd_pile_unmerged" in st["provenance_sources"] for st in h_states.values())

    # --- (c) 2 touching SAME-COLOR domed spheres of IDENTICAL height ---
    scene_d = client.open_scene("pile_same_color_domes")
    s1 = ((-0.028, 0.0, 0.029), 0.029, (210, 50, 50))
    s2 = ((0.028, 0.0, 0.029), 0.029, (210, 50, 50))
    f_d = _render_scene(
        "overhead",
        cam_pos=(0.0, -0.02, 0.46),
        target=(0.0, 0.0, 0.02),
        spheres=[s1, s2],
        width=240,
        height=190,
        fx=310.0,
        fy=310.0,
        observation_ns=10_000_000,
    )
    scene_d.writer.ingest_frames([f_d], plane_hint=PlaneHint.horizontal(0.0), unmerge_crowded_clusters="auto")
    d_states = scene_d.queries.entity_states()["entity_states_3d"]
    assert len(d_states) == 2, f"Expected 2 valley-unmerged same-color spheres, got {len(d_states)}"
    assert all("rgbd_pile_unmerged" in st["provenance_sources"] for st in d_states.values())

    # --- (d) Anti-over-segmentation negative guards: single large solid block & single concave bowl stay 1 entity! ---
    scene_single = client.open_scene("pile_negative_guards")
    single_box = ((-0.16, -0.04, -0.045, 0.045, 0.0, 0.070), (140, 165, 200))
    single_bowl = ((0.12, 0.0), 0.052, 0.068, 0.0, 0.068, (200, 120, 60))
    f_s = _render_scene(
        "overhead",
        cam_pos=(0.0, -0.10, 0.58),
        target=(0.0, 0.0, 0.03),
        boxes=[single_box],
        rings=[single_bowl],
        width=260,
        height=200,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_single.writer.ingest_frames([f_s], plane_hint=PlaneHint.horizontal(0.0), unmerge_crowded_clusters="always")
    s_states = scene_single.queries.entity_states()["entity_states_3d"]
    assert len(s_states) == 2, f"Single box + single bowl must stay 2 entities (zero over-splitting), got {len(s_states)}"
    assert all("rgbd_pile_unmerged" not in st["provenance_sources"] for st in s_states.values())


def test_v42_p1_3_dense_pile_tight_packing_and_stable_stacking() -> None:
    """P1-3: Dense-pile propose_drop_slots tight packing, flat-top stable stacking, height cap, slope rejection, and occlusion honesty."""
    svc = SceneService()
    client = SceneClient.in_process(svc)

    bx0, bx1, by0, by1 = 0.00, 0.22, -0.11, 0.11
    bin_walls = _bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.016, rim_z=0.135)
    # Interior bounds after wall_peel_m=0.020: x in [0.02, 0.20], y in [-0.09, 0.09] (18 x 18 cm)

    # --- (a) Tight floor packing finds a narrow 3.4 cm corner gap where balanced mode returns "full" ---
    scene_tight = client.open_scene("drop_tight")
    # Fill bin interior except a ~3.4 cm x 4.0 cm open corner at x in [0.165, 0.200], y in [0.048, 0.090]
    occ_blocks = [
        ((0.020, 0.165, -0.090, 0.090, 0.0, 0.055), (120, 175, 95)),
        ((0.165, 0.200, -0.090, 0.048, 0.0, 0.055), (175, 115, 95)),
    ]
    f_tight = _render_scene(
        "overhead",
        cam_pos=(0.11, 0.0, 0.50),
        target=(0.11, 0.0, 0.02),
        boxes=[*bin_walls, *occ_blocks],
        width=240,
        height=200,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_tight.writer.ingest_frames([f_tight], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_clearance_field=True)
    scene_tight.writer.register_receptacle(
        "tight_bin", mode="container", bounds_xy_m=(bx0, bx1, by0, by1), floor_z_m=0.0, rim_z_m=0.135, wall_peel_m=0.020
    )

    bal = scene_tight.queries.propose_drop_slots("tight_bin", item_footprint_xy_m=(0.042, 0.042), packing_mode="balanced")
    assert bal["decision"] == "full", bal

    tight = scene_tight.queries.propose_drop_slots("tight_bin", item_footprint_xy_m=(0.042, 0.042), packing_mode="tight")
    assert tight["decision"] == "ok" and tight["best_slot"] is not None, tight
    bs_t = tight["best_slot"]
    assert bs_t["is_stacked"] is False
    assert bs_t["placement_mode"] == "floor"
    assert bs_t["support_surface_z_m"] is not None and bs_t["support_surface_z_m"] <= 0.015
    assert bs_t["drop_xyz_m"][0] >= 0.165 and bs_t["drop_xyz_m"][1] >= 0.048, bs_t

    # --- (b) & (c) 100% floor-covered flat-top bin -> stable stacking works & respects max_stack_height_m ---
    scene_stack = client.open_scene("drop_stack")
    full_floor_flat = ((0.018, 0.202, -0.092, 0.092, 0.0, 0.055), (110, 150, 200))
    f_stack = _render_scene(
        "overhead",
        cam_pos=(0.11, 0.0, 0.50),
        target=(0.11, 0.0, 0.02),
        boxes=[*bin_walls, full_floor_flat],
        width=240,
        height=200,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_stack.writer.ingest_frames([f_stack], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_clearance_field=True)
    scene_stack.writer.register_receptacle(
        "stack_bin", mode="container", bounds_xy_m=(bx0, bx1, by0, by1), floor_z_m=0.0, rim_z_m=0.135, wall_peel_m=0.020
    )

    no_stack = scene_stack.queries.propose_drop_slots(
        "stack_bin", item_footprint_xy_m=(0.044, 0.044), packing_mode="tight", allow_stable_stacking=False
    )
    assert no_stack["decision"] == "full", no_stack

    stacked = scene_stack.queries.propose_drop_slots(
        "stack_bin", item_footprint_xy_m=(0.044, 0.044), packing_mode="tight", allow_stable_stacking=True, max_slots=4
    )
    assert stacked["decision"] == "ok" and len(stacked["slots"]) >= 2, stacked
    bs_s = stacked["best_slot"]
    assert bs_s["is_stacked"] is True
    assert bs_s["placement_mode"] == "stable_stack"
    assert abs(float(bs_s["support_surface_z_m"]) - 0.055) <= 0.008, bs_s
    assert abs(float(bs_s["drop_xyz_m"][2]) - (float(bs_s["support_surface_z_m"]) + 0.015)) <= 0.002, bs_s
    assert float(bs_s["release_z_m"]) >= float(bs_s["support_surface_z_m"]) + 0.045, bs_s
    assert stacked["metrics"]["stacked_slot_count"] == len(stacked["slots"])

    # Height cap enforcement: max_stack_height_m=0.045 rejects 0.055 m surface -> "full"
    capped = scene_stack.queries.propose_drop_slots(
        "stack_bin",
        item_footprint_xy_m=(0.044, 0.044),
        packing_mode="tight",
        allow_stable_stacking=True,
        max_stack_height_m=0.045,
    )
    assert capped["decision"] == "full", capped

    # --- (d) Steep unstable slopes (45+ deg ridged wedges) MUST be rejected even with allow_stable_stacking=True ---
    scene_slope = client.open_scene("drop_slope_reject")
    # Three steep sawtooth ridges spanning the entire bin interior (rise 4.5 cm over 3 cm half-width -> 56 deg!)
    steep_wedges = [
        ((0.018, 0.080, -0.092, 0.092), 0.030, 0.080, (190, 90, 90)),
        ((0.080, 0.140, -0.092, 0.092), 0.030, 0.080, (190, 90, 90)),
        ((0.140, 0.202, -0.092, 0.092), 0.030, 0.080, (190, 90, 90)),
    ]
    f_slope = _render_scene(
        "overhead",
        cam_pos=(0.11, 0.0, 0.50),
        target=(0.11, 0.0, 0.02),
        boxes=bin_walls,
        wedges=steep_wedges,
        width=240,
        height=200,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_slope.writer.ingest_frames([f_slope], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True, enable_clearance_field=True)
    scene_slope.writer.register_receptacle(
        "slope_bin", mode="container", bounds_xy_m=(bx0, bx1, by0, by1), floor_z_m=0.0, rim_z_m=0.135, wall_peel_m=0.020
    )
    slope_res = scene_slope.queries.propose_drop_slots(
        "slope_bin", item_footprint_xy_m=(0.044, 0.044), packing_mode="tight", allow_stable_stacking=True
    )
    assert slope_res["decision"] == "full", f"Steep unstable slopes must be rejected, got {slope_res}"

    # --- (e) Occluded tall bin MUST still fail closed with occluded_unknown even with stacking+tight ---
    scene_occ = client.open_scene("drop_occluded")
    f_occ = _render_scene(
        "fixed_low",
        cam_pos=(0.11, -0.68, 0.22),
        target=(0.11, 0.0, 0.06),
        boxes=[*bin_walls, full_floor_flat],
        width=220,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=10_000_000,
    )
    scene_occ.writer.ingest_frames([f_occ], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
    scene_occ.writer.register_receptacle(
        "occ_bin", mode="container", bounds_xy_m=(bx0, bx1, by0, by1), floor_z_m=0.0, rim_z_m=0.135, wall_peel_m=0.020
    )
    occ_res = scene_occ.queries.propose_drop_slots(
        "occ_bin", item_footprint_xy_m=(0.044, 0.044), packing_mode="tight", allow_stable_stacking=True
    )
    assert occ_res["decision"] == "occluded_unknown", occ_res


def test_v42_part_b_http_daemon_parity() -> None:
    """Verify full remote SceneHTTPServer parity across all ES v4.2 Part B endpoints and fields."""
    bx0, bx1, by0, by1 = 0.00, 0.22, -0.10, 0.10
    bin_walls = _bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.015, rim_z=0.135)
    cube_r = ((0.038, 0.082, -0.022, 0.022, 0.0, 0.052), (225, 45, 45))
    cube_b = ((0.082, 0.126, -0.022, 0.022, 0.0, 0.052), (45, 75, 225))
    cube_g = ((0.126, 0.170, -0.022, 0.022, 0.0, 0.052), (45, 210, 75))
    full_flat = ((0.018, 0.202, -0.082, 0.082, 0.0, 0.052), (110, 150, 200))

    f_pile = _render_scene(
        "wrist",
        cam_pos=(0.11, -0.02, 0.42),
        target=(0.11, 0.0, 0.02),
        boxes=[*bin_walls, cube_r, cube_b, cube_g],
        width=240,
        height=190,
        fx=300.0,
        fy=300.0,
        mount="wrist",
        observation_ns=10_000_000,
    )
    f_full = _render_scene(
        "overhead",
        cam_pos=(0.11, 0.0, 0.48),
        target=(0.11, 0.0, 0.02),
        boxes=[*bin_walls, full_flat],
        width=240,
        height=190,
        fx=300.0,
        fy=300.0,
        mount="head",
        observation_ns=30_000_000,
    )

    with SceneHTTPServer(host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=False)
        scene = client.open_scene("http_v42_b")

        # 1. ingest_frames + merge_region_observation unmerging over HTTP
        scene.writer.ingest_frames(
            [f_pile],
            plane_hint=PlaneHint.horizontal(0.0),
            enable_entity_graph=True,
            enable_clearance_field=True,
            unmerge_crowded_clusters="auto",
        )
        scene.writer.register_receptacle(
            "http_bin", mode="container", bounds_xy_m=(bx0, bx1, by0, by1), floor_z_m=0.0, rim_z_m=0.135, wall_peel_m=0.018
        )
        mr = scene.writer.merge_region_observation(
            "http_bin", [f_pile], replace=True, unmerge_crowded_clusters=True, observation_ns=20_000_000
        )
        assert mr["ok"] is True and len(mr["interior_entity_ids"]) == 3, mr

        # 2. Explicit grasp Z fields over HTTP
        aff = scene.queries.entity_affordances(
            mr["interior_entity_ids"][0], max_jaw_width_m=0.085, check_neighbor_clearance=False
        )
        assert aff["decision"] == "ready" and aff["best_proposal"] is not None, aff
        _assert_explicit_grasp_z_fields(aff["best_proposal"], expected_top_z=0.052, tol_top=0.010)

        # 3. Stable stacking + tight packing over HTTP
        scene.writer.clear_region_observation("http_bin")
        scene.writer.ingest_frames([f_full], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        slots = scene.queries.propose_drop_slots(
            "http_bin",
            item_footprint_xy_m=(0.042, 0.042),
            packing_mode="tight",
            allow_stable_stacking=True,
            max_stack_height_m=0.12,
        )
        assert slots["decision"] == "ok" and slots["best_slot"] is not None, slots
        assert slots["best_slot"]["is_stacked"] is True
        assert slots["best_slot"]["placement_mode"] == "stable_stack"
        assert abs(float(slots["best_slot"]["support_surface_z_m"]) - 0.052) <= 0.008


def test_v42_p0_tracking_4d_frame0_flat_topped_and_thin_objects() -> None:
    """P0 regression (wt_92ks79p6ft63): Frame-0 ingest(enable_tracking=True) + track_step_fast must NEVER
    self-reject flat-topped (>6.5 cm) or thin (<1.5 cm) objects as occlusion_reentry_rejected_foreign_object,
    while preserving strict occlusion-reentry foreign-object rejection after real occlusion."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("track_flat_and_thin")

    # Purely overhead view: only top surfaces are visible (z_min == z_max == top_z!)
    # 1) Flat-topped 8.5 cm tall box (z_min=0.085 > old 0.065 extrusion cutoff!)
    tall_flat_box = ((-0.16, -0.10, -0.03, 0.03, 0.0, 0.085), (45, 190, 70))
    # 2) Thin 1.2 cm flat utensil / board (height < 1.5 cm!)
    thin_board = ((0.06, 0.16, -0.015, 0.015, 0.0, 0.012), (220, 175, 45))

    def _ov_frame(boxes, obs_ns: int) -> CalibratedRGBDFrame:
        return _render_scene(
            "overhead",
            cam_pos=(0.0, 0.0, 0.62),
            target=(0.0, 0.0, 0.0),
            boxes=boxes,
            width=240,
            height=190,
            fx=300.0,
            fy=300.0,
            mount="head",
            observation_ns=obs_ns,
        )

    # Frame 0: ingest_frames(..., enable_tracking=True) must seed BOTH entities cleanly into entity_tracks_4d!
    r0 = scene.writer.ingest_frames(
        [_ov_frame([tall_flat_box, thin_board], obs_ns=10_000_000)],
        plane_hint=PlaneHint.horizontal(0.0),
        enable_entity_graph=True,
        enable_clearance_field=True,
        enable_tracking=True,
    )
    states0 = scene.queries.entity_states()["entity_states_3d"]
    lcs0 = scene.queries.entity_lifecycles()["lifecycles"]
    assert len(states0) == 2, states0.keys()
    for eid in states0:
        assert lcs0[eid]["state"] == "in_fov_verified", (eid, lcs0[eid])
        assert lcs0[eid]["reason"] != "occlusion_reentry_rejected_foreign_object", (eid, lcs0[eid])
        tr0 = scene.queries.entity_track(eid)
        assert tr0 is not None and tr0.get("track") is not None and len(tr0["track"]["samples"]) >= 1, (eid, tr0)

    # Frame 1: track_step_fast stationary -> BOTH remain in_fov_verified & tracked with high geometry similarity!
    tf1 = scene.writer.track_step_fast(
        [_ov_frame([tall_flat_box, thin_board], obs_ns=43_000_000)],
        observation_ns=43_000_000,
        stride=2,
    )
    assert len(tf1["tracked_entities"]) == 2, tf1
    lcs1 = scene.queries.entity_lifecycles()["lifecycles"]
    for eid in states0:
        assert lcs1[eid]["state"] == "in_fov_verified", (eid, lcs1[eid])
        assert lcs1[eid]["metrics"]["geometry_similarity"] >= 0.70, (eid, lcs1[eid])

    # Frame 2: track_step_fast with tall_flat_box displaced +3.5 cm in Y -> emits planar_displacement!
    tall_moved = ((-0.16, -0.10, 0.005, 0.065, 0.0, 0.085), (45, 190, 70))
    tf2 = scene.writer.track_step_fast(
        [_ov_frame([tall_moved, thin_board], obs_ns=76_000_000)],
        observation_ns=76_000_000,
        stride=2,
    )
    tall_eid = next(eid for eid, st in states0.items() if float(st["obb"]["center_xyz_m"][0]) < 0.0)
    assert any(ev["kind"] == "planar_displacement" and ev["entity_id"] == tall_eid for ev in tf2["events"]), tf2["events"]

    # Frame 3 & 4: Real occlusion followed by foreign blue box swap -> STILL strictly rejects!
    blocker = ((-0.26, 0.02, -0.12, 0.15, 0.30, 0.36), (90, 90, 95))
    scene.writer.track_step_fast([_ov_frame([tall_moved, thin_board, blocker], obs_ns=109_000_000)], observation_ns=109_000_000, stride=2)
    assert scene.queries.entity_lifecycles()["lifecycles"][tall_eid]["fov_status"] == "occluded"

    foreign_blue = ((-0.16, -0.10, 0.005, 0.065, 0.0, 0.085), (30, 55, 225))
    scene.writer.track_step_fast([_ov_frame([foreign_blue, thin_board], obs_ns=142_000_000)], observation_ns=142_000_000, stride=2)
    lc_after_swap = scene.queries.entity_lifecycles()["lifecycles"][tall_eid]
    assert lc_after_swap["state"] == "unknown" and lc_after_swap["reason"] == "occlusion_reentry_rejected_foreign_object", lc_after_swap


def test_v421_verify_relocation_sparse_stereo_zero_valid_depth_fails_closed() -> None:
    """v4.2.1 polish (wt_s6zdpely80hz): verify_relocation must fail closed to occluded_unknown + reobservation_hint
    when a far-edge cavity has 0 valid stereo depth points (valid_mask=False or far-background dropout), even if
    pre-drop baseline region memory existed."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("sparse_stereo_dustbin")

    # Far-edge dustbin at x in [-0.63, -0.47], y in [-0.08, 0.08]
    bx0, bx1, by0, by1 = -0.63, -0.47, -0.08, 0.08
    bin_walls = _bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.014, rim_z=0.140)
    bottle_in = ((-0.57, -0.53, -0.02, 0.02, 0.0, 0.11), (40, 180, 220))

    # 1. Baseline observation + pre-drop wrist peek merged into region memory
    f_before = _render_scene(
        "head",
        cam_pos=(-0.55, -0.02, 0.56),
        target=(-0.55, 0.0, 0.02),
        boxes=bin_walls,
        observation_ns=10_000_000,
    )
    scene.writer.ingest_frames([f_before], plane_hint=PlaneHint.horizontal(0.0))
    scene.writer.register_receptacle(
        "dustbin",
        mode="container",
        bounds_xy_m=(bx0, bx1, by0, by1),
        floor_z_m=0.0,
        rim_z_m=0.140,
        wall_peel_m=0.016,
    )
    m_pre = scene.writer.merge_region_observation("dustbin", [f_before], observation_ns=15_000_000)
    c_before = m_pre["cursor"]

    # 2. Case A: Post-drop sparse-stereo frame where valid_mask=False across the ENTIRE cavity interior!
    f_after_raw = _render_scene(
        "head",
        cam_pos=(-0.55, -0.02, 0.56),
        target=(-0.55, 0.0, 0.02),
        boxes=[*bin_walls, bottle_in],
        observation_ns=30_000_000,
    )
    invalid_mask = np.zeros(f_after_raw.depth_m.shape, dtype=np.bool_)
    f_after_invalid = CalibratedRGBDFrame(
        camera_id=f_after_raw.camera_id,
        rgb_u8=f_after_raw.rgb_u8,
        depth_m=f_after_raw.depth_m,
        intrinsics_3x3=f_after_raw.intrinsics_3x3,
        world_from_camera_4x4=f_after_raw.world_from_camera_4x4,
        camera_convention="opencv",
        mount="head",
        valid_mask=invalid_mask,
        observation_ns=30_000_000,
        sensor_clock_id="sim",
    )
    scene.writer.ingest_frames([f_after_invalid], plane_hint=PlaneHint.horizontal(0.0))
    v_invalid = scene.queries.verify_relocation("bottle", region_id="dustbin", before_cursor=c_before)
    assert v_invalid["decision"] == "occluded_unknown", v_invalid
    assert v_invalid["visible_cavity_fraction"] < 0.15, v_invalid
    assert v_invalid["metrics"]["observed_interior_fraction"] == 0.0, v_invalid
    assert v_invalid["reobservation_hint"] is not None, v_invalid

    # 3. Case B: Far-background stereo depth bleed behind cavity (valid_mask=True, but depth=1.8m >> floor_z, 0 interior hits!)
    f_bg_bleed = CalibratedRGBDFrame(
        camera_id=f_after_raw.camera_id,
        rgb_u8=f_after_raw.rgb_u8,
        depth_m=np.full_like(f_after_raw.depth_m, 1.80, dtype=np.float32),
        intrinsics_3x3=f_after_raw.intrinsics_3x3,
        world_from_camera_4x4=f_after_raw.world_from_camera_4x4,
        camera_convention="opencv",
        mount="head",
        observation_ns=50_000_000,
        sensor_clock_id="sim",
    )
    scene.writer.ingest_frames([f_bg_bleed], plane_hint=PlaneHint.horizontal(0.0))
    v_bleed = scene.queries.verify_relocation("bottle", region_id="dustbin", before_cursor=c_before)
    assert v_bleed["decision"] == "occluded_unknown", v_bleed
    assert v_bleed["metrics"]["observed_interior_fraction"] == 0.0, v_bleed
    assert v_bleed["reobservation_hint"] is not None, v_bleed

    # 4. Control: Clean unobstructed empty view DOES observe cavity floor -> accurately returns "not_present"!
    f_clean_empty = _render_scene(
        "head",
        cam_pos=(-0.55, -0.02, 0.56),
        target=(-0.55, 0.0, 0.02),
        boxes=bin_walls,
        observation_ns=70_000_000,
    )
    scene.writer.ingest_frames([f_clean_empty], plane_hint=PlaneHint.horizontal(0.0))
    v_empty = scene.queries.verify_relocation("bottle", region_id="dustbin", before_cursor=c_before)
    assert v_empty["decision"] == "not_present", v_empty
    assert v_empty["metrics"]["observed_interior_fraction"] >= 0.70, v_empty


