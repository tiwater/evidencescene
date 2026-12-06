"""EvidenceScene v4.1 Part A test suite: 3D Grasp Synthesis & First-Class ReceptacleModel3D.

Verifies all Part A P0 primitives and backward-compatibility invariants over both
``SceneClient.in_process`` and remote ``SceneHTTPServer``:
- P0-1: thin_edge_pinch, spherical_deep_wrap, hollow_rim_pinch surviving narrow jaw,
  explicit 6-DoF ``grasp_pose_4x4`` (``plus_z_approach_plus_x_jaw``), ClearanceField
  neighbor obstacle pruning, ``unchecked`` fallback when ``enable_clearance_field=False``,
  and ``ungraspable_exceeds_jaw_width`` gate only when ``max_jaw_width_m`` is explicitly passed.
- P0-2: unified ``register_region`` / ``register_receptacle`` (with outer wall peeling &
  center/half-extents aliases), ``propose_drop_slots`` (``ok`` / ``full`` / ``occluded_unknown``
  / ``unknown_region``), whole-cavity ``verify_relocation`` (corner roll, pinned ``before_cursor``,
  robot capsule exclusion, cross-ID association, fail-closed ``occluded_unknown``), and reset clear.
"""

from __future__ import annotations

import math
import threading

import numpy as np

from evidencescene.affordance import GRASP_FRAME_CONVENTION
from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric import Capsule3D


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


def _bin_wall_boxes(
    x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.016, rim_z: float = 0.085, color=(90, 120, 165)
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    return [
        ((x0, x0 + wall_t, y0, y1, 0.0, rim_z), color),
        ((x1 - wall_t, x1, y0, y1, 0.0, rim_z), color),
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), color),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), color),
    ]


def test_p0_1_thin_edge_pinch_6dof_frame_and_jaw_width_overflow() -> None:
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("grasp_thin_and_wide")

    # 1. Thin fork (16 mm wide x 130 mm long x 12 mm tall) + 2. Wide solid block (140 x 140 x 60 mm)
    fork_box = ((-0.16, -0.03, -0.008, 0.008, 0.0, 0.012), (210, 185, 60))
    wide_box = ((0.06, 0.20, -0.07, 0.07, 0.0, 0.060), (195, 70, 55))
    f_l = _render_frame("cam_l", cam_pos=(-0.22, -0.35, 0.55), target=(0.02, 0.0, 0.02), boxes=[fork_box, wide_box])
    f_r = _render_frame("cam_r", cam_pos=(0.24, 0.32, 0.55), target=(0.02, 0.0, 0.02), boxes=[fork_box, wide_box])
    scene.writer.ingest_frames([f_l, f_r], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)

    # Thin fork -> thin_edge_pinch with right-handed 6-DoF pose under plus_z_approach_plus_x_jaw
    res_fork = scene.queries.entity_affordances(
        "fork",
        seed_world_xyz_m=(-0.095, 0.0, 0.008),
        max_jaw_width_m=0.080,
        finger_thickness_m=0.014,
        min_grasp_depth_m=0.008,
        check_neighbor_clearance=True,
    )
    assert res_fork["decision"] == "ready"
    assert res_fork["ungraspable_exceeds_jaw_width"] is False
    assert res_fork["grasp_frame_convention"] == GRASP_FRAME_CONVENTION
    best = res_fork["best_proposal"]
    assert best is not None
    assert best["grasp_mode"] == "thin_edge_pinch"
    assert best["neighbor_clearance_decision"] == "clear"
    T = np.asarray(best["grasp_pose_4x4"], dtype=np.float64)
    assert T.shape == (4, 4)
    assert abs(float(np.linalg.det(T[:3, :3])) - 1.0) < 1e-4
    # +Z column is approach (0, 0, -1); +X jaw closing axis is perpendicular to fork's X-elongated axis (so |x_col[1]| > 0.8)
    assert abs(T[2, 2] - (-1.0)) < 1e-4
    assert abs(T[1, 0]) > 0.85

    # Wide solid block with explicit max_jaw_width_m=0.080 -> ungraspable_exceeds_jaw_width=True
    res_wide = scene.queries.entity_affordances(
        "wide_block",
        seed_world_xyz_m=(0.13, 0.0, 0.055),
        max_jaw_width_m=0.080,
        finger_thickness_m=0.015,
        check_neighbor_clearance=True,
    )
    assert res_wide["decision"] == "insufficient_grasp_geometry"
    assert res_wide["ungraspable_exceeds_jaw_width"] is True
    assert res_wide["reason"] == "ungraspable_exceeds_jaw_width"
    assert res_wide["proposals"] == []

    # Tweak #1 backward compatibility: omitting max_jaw_width_m NEVER triggers ungraspable_exceeds_jaw_width
    res_wide_default = scene.queries.entity_affordances(
        "wide_block",
        seed_world_xyz_m=(0.13, 0.0, 0.055),
        check_neighbor_clearance=True,
    )
    assert res_wide_default["ungraspable_exceeds_jaw_width"] is False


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
    scene.writer.ingest_frames([f_top, f_side], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)

    # 16 cm bowl with max_jaw_width_m=0.080 MUST still yield hollow_rim_pinch (12 mm wall fits 80 mm jaw!)
    res = scene.queries.entity_affordances(
        "large_bowl",
        seed_world_xyz_m=(0.0, 0.0, 0.070),
        max_jaw_width_m=0.080,
        finger_thickness_m=0.014,
        min_grasp_depth_m=0.014,
        check_neighbor_clearance=True,
    )
    assert res["decision"] == "ready"
    assert res["ungraspable_exceeds_jaw_width"] is False
    best = res["best_proposal"]
    assert best is not None
    assert best["grasp_mode"] == "hollow_rim_pinch"
    assert best["neighbor_clearance_decision"] == "clear"
    # Selected rim grasp must stay away from the +X neighbor obstacle (x < 0.065)
    assert best["grasp_xyz_m"][0] < 0.065
    assert res["metrics"]["neighbor_clearance_checked"] is True

    # Flanking 3D clutter along +/-X next to a 4 cm target cube: ClearanceField MUST prune the colliding
    # X-closing jaw yaw (neighbor_blocked_count >= 1) and rotate the gripper to close cleanly along Y!
    scene_clutter = client.open_scene("grasp_clutter_yaw")
    target_cube = ((-0.020, 0.020, -0.020, 0.020, 0.0, 0.055), (210, 60, 50))
    flank_pos = ((0.036, 0.080, -0.035, 0.035, 0.0, 0.11), (90, 110, 140))
    flank_neg = ((-0.080, -0.036, -0.035, 0.035, 0.0, 0.11), (90, 110, 140))
    fc1 = _render_frame("c1", cam_pos=(0.0, -0.35, 0.55), target=(0.0, 0.0, 0.03), boxes=[target_cube, flank_pos, flank_neg])
    fc2 = _render_frame("c2", cam_pos=(0.0, 0.35, 0.55), target=(0.0, 0.0, 0.03), boxes=[target_cube, flank_pos, flank_neg])
    scene_clutter.writer.ingest_frames([fc1, fc2], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)
    res_clutter = scene_clutter.queries.entity_affordances(
        "cube",
        seed_world_xyz_m=(0.0, 0.0, 0.050),
        max_jaw_width_m=0.080,
        finger_thickness_m=0.015,
        check_neighbor_clearance=True,
    )
    assert res_clutter["decision"] == "ready"
    assert res_clutter["metrics"]["neighbor_blocked_count"] >= 1
    T_cl = np.asarray(res_clutter["best_proposal"]["grasp_pose_4x4"], dtype=np.float64)
    assert abs(T_cl[1, 0]) > 0.85  # jaw-closing +X rotated to clear Y corridor!

    # Tweak #1: when enable_clearance_field=False, degrade cleanly to neighbor_clearance_decision="unchecked"
    scene_nocf = client.open_scene("grasp_no_cf")
    scene_nocf.writer.ingest_frames([f_top, f_side], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=False)
    res_nocf = scene_nocf.queries.entity_affordances(
        "large_bowl",
        seed_world_xyz_m=(0.0, 0.0, 0.070),
        max_jaw_width_m=0.080,
        check_neighbor_clearance=True,
    )
    assert res_nocf["decision"] == "ready"
    assert res_nocf["best_proposal"]["neighbor_clearance_decision"] == "unchecked"
    assert res_nocf["best_proposal"]["neighbor_clearance_m"] is None


def test_p0_1_spherical_deep_wrap_on_fruit() -> None:
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("grasp_fruit")

    apple = ((0.0, 0.0, 0.032), 0.032, (215, 45, 40))
    f1 = _render_frame("c1", cam_pos=(-0.22, -0.28, 0.50), target=(0.0, 0.0, 0.03), spheres=[apple])
    f2 = _render_frame("c2", cam_pos=(0.24, 0.22, 0.50), target=(0.0, 0.0, 0.03), spheres=[apple])
    scene.writer.ingest_frames([f1, f2], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)

    res = scene.queries.entity_affordances(
        "apple",
        seed_world_xyz_m=(0.0, 0.0, 0.055),
        max_jaw_width_m=0.080,
        min_grasp_depth_m=0.018,
        check_neighbor_clearance=True,
    )
    assert res["decision"] == "ready"
    best = res["best_proposal"]
    assert best is not None
    assert best["grasp_mode"] == "spherical_deep_wrap"
    # Deep equatorial wrap must sit well below top crown (0.064 m)
    assert best["grasp_xyz_m"][2] <= 0.044
    assert best["neighbor_clearance_decision"] == "clear"
    assert best["grasp_pose_4x4"] is not None


def test_p0_2_receptacle_wall_peel_drop_slots_occlusion_and_reset() -> None:
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("receptacle_slots")

    bin_walls = _bin_wall_boxes(-0.14, 0.14, -0.11, 0.11, wall_t=0.016, rim_z=0.085)
    existing_item = ((-0.105, -0.025, -0.045, 0.045, 0.0, 0.055), (210, 80, 60))

    f0 = _render_frame("top", cam_pos=(0.0, -0.03, 0.68), target=(0.0, 0.0, 0.03), boxes=bin_walls)
    scene.writer.ingest_frames([f0], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)

    # Tweak #2: register_receptacle using center_world_xyz_m + half_extents_xy_m aliases
    reg_res = scene.writer.register_receptacle(
        "bin_a",
        mode="container",
        center_world_xyz_m=(0.0, 0.0, 0.0),
        half_extents_xy_m=(0.14, 0.11),
        floor_z_m=0.0,
        rim_z_m=0.085,
    )
    rec_model = reg_res["receptacle"]
    assert rec_model["mode"] == "container"
    assert rec_model["wall_thickness_m"] >= 0.010
    assert rec_model["interior_bounds_xy_m"][0] > rec_model["outer_bounds_xy_m"][0]
    assert rec_model["interior_bounds_xy_m"][1] < rec_model["outer_bounds_xy_m"][1]

    # Also verify register_region(mode="container") syncs into ReceptacleModel3D identically
    reg2 = scene.writer.register_region(
        {
            "region_id": "bin_alias",
            "center_world_xyz_m": (0.0, 0.0, 0.0),
            "half_extents_xy_m": (0.14, 0.11),
            "floor_z_m": 0.0,
            "rim_z_m": 0.085,
        },
        mode="container",
    )
    assert reg2["receptacle"]["mode"] == "container"
    assert reg2["receptacle"]["wall_thickness_m"] >= 0.010

    # Place an existing obstacle in the -X half of the bin -> drop slots must steer into +X clear half!
    f1 = _render_frame("top", cam_pos=(0.0, -0.03, 0.68), target=(0.0, 0.0, 0.03), boxes=bin_walls + [existing_item], observation_ns=2_000_000)
    scene.writer.ingest_frames([f1], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)

    slots_res = scene.queries.propose_drop_slots("bin_a", item_footprint_xy_m=(0.04, 0.04), max_slots=3)
    assert slots_res["decision"] == "ok"
    assert slots_res["best_slot"] is not None
    assert slots_res["best_slot"] == slots_res["slots"][0]
    assert slots_res["best_slot"]["drop_xyz_m"][0] > 0.015  # strictly avoids -X obstacle!
    assert slots_res["best_slot"]["release_z_m"] > 0.095  # clears 85 mm bin rim!
    assert slots_res["hardware_approval"] is False

    # Occlude the bin completely with an overhead blocker -> fail closed with occluded_unknown + hint
    occluder = ((-0.22, 0.22, -0.18, 0.18, 0.24, 0.27), (60, 60, 65))
    f_occ = _render_frame("top", cam_pos=(0.0, -0.03, 0.68), target=(0.0, 0.0, 0.03), boxes=bin_walls + [occluder], observation_ns=3_000_000)
    scene.writer.ingest_frames([f_occ], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)
    occ_slots = scene.queries.propose_drop_slots("bin_a")
    assert occ_slots["decision"] == "occluded_unknown"
    assert occ_slots["best_slot"] is None
    assert occ_slots["reobservation_hint"] is not None

    # Unknown region returns unknown_region
    unk_slots = scene.queries.propose_drop_slots("nonexistent_bin")
    assert unk_slots["decision"] == "unknown_region"
    assert unk_slots["best_slot"] is None

    # Reset atomically clears ReceptacleModel3D
    scene.reset()
    post_reset = scene.queries.propose_drop_slots("bin_a")
    assert post_reset["decision"] == "unknown_region"


def test_p0_2_whole_cavity_verify_relocation_corner_roll_pinned_cursor_and_occlusion() -> None:
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("reloc_cavity")

    bin_walls = _bin_wall_boxes(-0.14, 0.14, -0.11, 0.11, wall_t=0.016, rim_z=0.085)
    f_empty = _render_frame("top", cam_pos=(0.0, -0.02, 0.66), target=(0.0, 0.0, 0.03), boxes=bin_walls, observation_ns=1_000_000)
    r0 = scene.writer.ingest_frames([f_empty], plane_hint=PlaneHint.horizontal(0.0), stride=1)
    before_cur = r0["cursor"]
    scene.pin_cursor(before_cur, label="pre_drop")
    scene.writer.register_receptacle(
        "bin_a",
        mode="container",
        bounds_xy_m=(-0.14, 0.14, -0.11, 0.11),
        floor_z_m=0.0,
        rim_z_m=0.085,
    )

    # Case 1: Empty bin with ONLY a hovering robot arm inside capsule -> must NOT false-positive!
    robot_arm_box = ((-0.03, 0.03, -0.03, 0.03, 0.06, 0.14), (80, 90, 100))
    robot_caps = [Capsule3D((0.0, 0.0, 0.05), (0.0, 0.0, 0.15), 0.055)]
    f_rob_only = _render_frame(
        "top", cam_pos=(0.0, -0.02, 0.66), target=(0.0, 0.0, 0.03), boxes=bin_walls + [robot_arm_box], observation_ns=2_000_000
    )
    scene.writer.ingest_frames([f_rob_only], plane_hint=PlaneHint.horizontal(0.0), stride=1, robot_link_capsules_world=robot_caps)
    v_rob = scene.queries.verify_relocation(
        "red_cube",
        region_id="bin_a",
        before_cursor=before_cur,
        robot_link_capsules_world=robot_caps,
    )
    assert v_rob["decision"] == "not_present"
    assert v_rob["added_volume_cm3"] < 3.0

    # Case 2: Small 4 cm cube rolls all the way into far +X/+Y corner (>10 cm from bin center!)
    corner_cube = ((0.075, 0.115, 0.045, 0.085, 0.0, 0.042), (220, 40, 40))
    f_rolled = _render_frame(
        "top", cam_pos=(0.0, -0.02, 0.66), target=(0.0, 0.0, 0.03), boxes=bin_walls + [corner_cube], observation_ns=3_000_000
    )
    scene.writer.ingest_frames([f_rolled], plane_hint=PlaneHint.horizontal(0.0), stride=1)
    v_ok = scene.queries.verify_relocation(
        "red_cube",
        region_id="bin_a",
        before_cursor=before_cur,
        min_added_volume_cm3=3.0,
        allow_cross_id_association=True,
    )
    assert v_ok["decision"] == "verified"
    assert v_ok["added_volume_cm3"] >= 20.0
    assert v_ok["visible_cavity_fraction"] > 0.6
    assert v_ok["cross_id_associated"] is True
    assert v_ok["matched_centroid_xyz_m"] is not None
    assert v_ok["matched_centroid_xyz_m"][0] > 0.065
    assert v_ok["matched_centroid_xyz_m"][1] > 0.035

    # mark_entity_relocated(whole_cavity_verify=True) commits relocated_verified
    lc_res = scene.writer.mark_entity_relocated(
        "red_cube",
        region_id="bin_a",
        before_cursor=before_cur,
        whole_cavity_verify=True,
    )
    assert lc_res["lifecycle"]["state"] == "relocated_verified"

    # Case 3: External occluder covers empty bin without positive volume -> fail-closed occluded_unknown + hint
    occluder = ((-0.22, 0.22, -0.18, 0.18, 0.25, 0.28), (50, 50, 55))
    f_occ = _render_frame(
        "top", cam_pos=(0.0, -0.02, 0.66), target=(0.0, 0.0, 0.03), boxes=bin_walls + [occluder], observation_ns=4_000_000
    )
    scene.writer.ingest_frames([f_occ], plane_hint=PlaneHint.horizontal(0.0), stride=1)
    v_occ = scene.queries.verify_relocation("red_cube", region_id="bin_a", before_cursor=before_cur)
    assert v_occ["decision"] == "occluded_unknown"
    assert v_occ["visible_cavity_fraction"] < 0.35
    assert v_occ["reobservation_hint"] is not None


def test_part_a_full_http_daemon_parity() -> None:
    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as server:
        client = SceneClient.connect(server.url, use_shm=False)
        try:
            scene = client.open_scene("http_part_a")
            bin_walls = _bin_wall_boxes(-0.14, 0.14, -0.11, 0.11, wall_t=0.016, rim_z=0.085)
            fork_box = ((-0.12, -0.01, 0.16, 0.176, 0.0, 0.012), (210, 185, 60))
            f0 = _render_frame("top", cam_pos=(0.0, 0.02, 0.68), target=(0.0, 0.03, 0.03), boxes=bin_walls + [fork_box], observation_ns=1_000_000)
            r0 = scene.writer.ingest_frames([f0], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)
            before_cur = r0["cursor"]
            scene.pin_cursor(before_cur, label="http_baseline")

            # 1. entity_affordances over HTTP
            aff_http = scene.queries.entity_affordances(
                "fork",
                seed_world_xyz_m=(-0.065, 0.168, 0.008),
                max_jaw_width_m=0.080,
                min_grasp_depth_m=0.008,
                check_neighbor_clearance=True,
            )
            assert aff_http["decision"] == "ready"
            assert aff_http["best_proposal"]["grasp_mode"] == "thin_edge_pinch"
            assert aff_http["best_proposal"]["grasp_pose_4x4"] is not None

            # 2. register_receptacle + propose_drop_slots over HTTP
            reg_http = scene.writer.register_receptacle(
                "bin_http",
                mode="container",
                center_world_xyz_m=(0.0, 0.0, 0.0),
                half_extents_xy_m=(0.14, 0.11),
                floor_z_m=0.0,
                rim_z_m=0.085,
            )
            assert reg_http["receptacle"]["wall_thickness_m"] >= 0.010

            slots_http = scene.queries.propose_drop_slots("bin_http", item_footprint_xy_m=(0.04, 0.04), max_slots=3)
            assert slots_http["decision"] == "ok"
            assert slots_http["best_slot"] is not None

            # 3. verify_relocation over HTTP with pinned before_cursor
            dropped = ((0.06, 0.10, -0.07, -0.03, 0.0, 0.045), (210, 50, 50))
            f1 = _render_frame("top", cam_pos=(0.0, 0.02, 0.68), target=(0.0, 0.03, 0.03), boxes=bin_walls + [dropped], observation_ns=2_000_000)
            scene.writer.ingest_frames([f1], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_clearance_field=True)
            rel_http = scene.queries.verify_relocation("fork", region_id="bin_http", before_cursor=before_cur)
            assert rel_http["decision"] == "verified"
            assert rel_http["added_volume_cm3"] >= 15.0
        finally:
            client.close()
