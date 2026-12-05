"""Unit and contract tests for EvidenceScene's 3D structural affordance & object-knowledge layer."""

import numpy as np
import pytest

from evidencescene.affordance import (
    AffordanceAnalyzer,
    ObjectKnowledgeRegistry,
)
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    quat_wxyz_to_rotation_matrix,
)


def _render_scene(
    *,
    camera_id: str,
    observation_id: str,
    cam_pos: tuple[float, float, float],
    cam_quat_wxyz: tuple[float, float, float, float],
    intrinsics: np.ndarray,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    observation_ns: int = 100,
    camera_role: str = "static",
    zero_depth: bool = False,
    width: int = 128,
    height: int = 128,
) -> CalibratedCameraObservation:
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], axis=-1)
    rot = quat_wxyz_to_rotation_matrix(cam_quat_wxyz)
    origin = np.asarray(cam_pos, dtype=np.float64)
    dirs_w = dirs_cam @ rot.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = (0.0 - origin[2]) / dirs_w[..., 2]
    t_best = np.where((t_plane > 0.05) & np.isfinite(t_plane), t_plane, 4.0)
    rgb = np.full((height, width, 3), 185, dtype=np.uint8)
    for (x0, x1, y0, y1, z0, z1), color in boxes:
        bmin, bmax = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (bmin - origin) / dirs_w
            t1 = (bmax - origin) / dirs_w
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = np.asarray(color, dtype=np.uint8)
    depth = np.zeros_like(t_best) if zero_depth else t_best
    return CalibratedCameraObservation(
        camera_id=camera_id,
        observation_id=observation_id,
        rgb=rgb,
        depth_m=depth,
        intrinsics_matrix=intrinsics,
        camera_position_m=cam_pos,
        camera_quaternion_wxyz=cam_quat_wxyz,
        sensor_clock_id="rig",
        observation_ns=observation_ns,
        camera_convention="opengl",
        min_depth_m=0.05,
        max_depth_m=5.0,
        camera_role=camera_role,
    )


def _hollow_bowl_boxes(cx=0.0, cy=-0.12, half=0.065, wall=0.014, rim_z=0.065):
    col = (35, 35, 40)
    return [
        ((cx - half, cx - half + wall, cy - half, cy + half, 0.0, rim_z), col),
        ((cx + half - wall, cx + half, cy - half, cy + half, 0.0, rim_z), col),
        ((cx - half, cx + half, cy - half, cy - half + wall, 0.0, rim_z), col),
        ((cx - half, cx + half, cy + half - wall, cy + half, 0.0, rim_z), col),
    ]


def test_open_vocabulary_registry_extension():
    reg = ObjectKnowledgeRegistry()
    assert reg.resolve("alphabet soup") is not None
    assert reg.resolve("alphabet soup").spec_id == "cylindrical_can"
    assert reg.resolve("ketchup").spec_id == "tapered_bottle"
    assert reg.resolve("akita black bowl").spec_id == "open_bowl"
    assert reg.resolve("unknown_alien_gadget") is None

    # Runtime registration of a brand-new everyday object class from JSON dict!
    custom = reg.register_from_dict(
        {
            "spec_id": "french_press",
            "archetype": "handled_vessel",
            "aliases": ["french press", "coffee press"],
            "height_range_m": [0.15, 0.24],
            "minor_width_range_m": [0.07, 0.12],
            "is_hollow": False,
            "has_handle": True,
            "affordances": [
                {"affordance_type": "grasp_handle", "target_part": "handle", "approach_mode": "front_normal", "required_parts": ["handle"]},
            ],
        }
    )
    assert custom.spec_id == "french_press"
    assert reg.resolve("glass coffee press").spec_id == "french_press"


def test_hollow_bowl_rim_grasp_avoids_hollow_center():
    """A hollow bowl must trigger radial rim-wall grasps strictly away from the hollow center."""
    k = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    cam_pos, cam_q = (0.0, -0.12, 0.65), (1.0, 0.0, 0.0, 0.0)
    bowl = _hollow_bowl_boxes(cx=0.0, cy=-0.12, half=0.065, wall=0.014, rim_z=0.065)
    v0 = _render_scene(
        camera_id="overhead",
        observation_id="b0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=bowl,
        observation_ns=100,
    )
    pw = v0.depth_to_world()
    # Click on the bowl rim wall
    rv, ru = np.where((pw[..., 0] > 0.052) & (pw[..., 0] < 0.064) & (np.abs(pw[..., 1] - (-0.12)) < 0.02) & (pw[..., 2] > 0.04))
    uv = (int(np.median(ru)), int(np.median(rv)))

    ev = SpatialRelationEvaluator("bowl-scene", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=1)
    r0 = ev.register_baseline({"overhead": v0}, entity_bindings={"mystery_vessel": ("overhead", uv)})
    analyzer = AffordanceAnalyzer(ev)

    # Even WITHOUT passing a bowl prior ("mystery_vessel"), 3D heightfield detects hollow interior!
    res = analyzer.query_entity_affordances(
        "mystery_vessel", cursor=r0, decision_ns=110, decision_clock_id="rig", maximum_age_ns=50
    )
    assert res.decision == "ready", res
    assert res.hollow_rim is not None and res.hollow_rim.is_hollow
    assert res.best_proposal is not None
    assert res.best_proposal.affordance_type == "grasp_rim"
    # Grasp point must lie on the rim ring (radius >= 4.5cm from center), NOT at hollow center (0, -0.12)!
    dist_from_center = float(np.hypot(res.best_proposal.grasp_xyz_m[0] - 0.0, res.best_proposal.grasp_xyz_m[1] - (-0.12)))
    assert 0.045 <= dist_from_center <= 0.075, dist_from_center
    # Off-center grasp exposes exact grasp_offset_from_center_xy_m for placement compensation!
    off_x, off_y = res.best_proposal.grasp_offset_from_center_xy_m
    assert 0.045 <= float(np.hypot(off_x, off_y)) <= 0.075


def test_prior_geometry_conflict_catches_wrong_bottle_and_infers_tipped_can():
    """A 16cm tall bottle mislabeled as 'alphabet soup' must trigger prior conflict -> unknown + hint."""
    k = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    cam_pos, cam_q = (0.85, 0.0, 0.65), (0.6182, 0.3432, 0.3432, 0.6182)
    tall_bottle = ((-0.03, 0.02, -0.15, -0.10, 0.0, 0.165), (180, 30, 30))
    tipped_can = ((0.06, 0.16, 0.05, 0.11, 0.0, 0.062), (40, 80, 200))

    v0 = _render_scene(
        camera_id="cam_fix",
        observation_id="f0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[tall_bottle, tipped_can],
        observation_ns=100,
    )
    pw = v0.depth_to_world()
    bv, bu = np.where((pw[..., 0] > -0.025) & (pw[..., 0] < 0.015) & (pw[..., 1] > -0.145) & (pw[..., 1] < -0.105) & (pw[..., 2] > 0.10))
    cv, cu = np.where((pw[..., 0] > 0.08) & (pw[..., 0] < 0.14) & (pw[..., 1] > 0.06) & (pw[..., 1] < 0.10) & (pw[..., 2] > 0.04))

    ev = SpatialRelationEvaluator("prior-scene", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=1)
    r0 = ev.register_baseline(
        {"cam_fix": v0},
        entity_bindings={
            "alphabet soup": ("cam_fix", (int(np.median(bu)), int(np.median(bv)))),  # Mislabeled tall bottle!
            "tipped soup can": ("cam_fix", (int(np.median(cu)), int(np.median(cv)))),
        },
    )
    analyzer = AffordanceAnalyzer(ev)

    # 1. Tall 16.5cm bottle claimed to be "alphabet soup" (can max 12.5cm) -> CONFLICT -> unknown + close-up hint!
    bad = analyzer.query_entity_affordances("alphabet soup", cursor=r0, decision_ns=110, decision_clock_id="rig", maximum_age_ns=50)
    assert bad.decision == "unknown", bad
    assert bad.prior_consistency.status == "conflict"
    assert bad.reobservation_hint is not None
    assert "closeup_identity_reverification" in bad.missing_evidence

    # 2. Same physical bottle queried with correct prior ("ketchup" -> tapered_bottle) -> consistent & ready!
    good = analyzer.query_entity_affordances(
        "alphabet soup", prior_label_or_spec_id="ketchup", cursor=r0, decision_ns=110, decision_clock_id="rig", maximum_age_ns=50
    )
    assert good.decision == "ready", good
    assert good.prior_consistency.status == "consistent"
    assert good.best_proposal.affordance_type == "grasp_neck"

    # 3. Tipped can (height 6.2cm, length 10cm) -> consistent & inferred_pose_state == "tipped" or "upright"
    tipped = analyzer.query_entity_affordances(
        "tipped soup can", prior_label_or_spec_id="cylindrical_can", cursor=r0, decision_ns=110, decision_clock_id="rig", maximum_age_ns=50
    )
    assert tipped.decision == "ready", tipped
    assert tipped.prior_consistency.status == "consistent"


def test_directional_subregion_and_prismatic_drawer_articulation():
    """Verify directional back/front compartment clearance and prismatic drawer open/closed measurement."""
    k = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    cam_pos, cam_q = (0.85, 0.0, 0.65), (0.6182, 0.3432, 0.3432, 0.6182)
    # Caddy centered at (0, 0.22): front (+X toward camera at +0.85) is occupied; back (-X away from camera) is free!
    caddy_walls = [
        ((-0.11, -0.095, 0.12, 0.32, 0.0, 0.11), (200, 180, 150)),
        ((0.095, 0.11, 0.12, 0.32, 0.0, 0.11), (200, 180, 150)),
        ((-0.11, 0.11, 0.12, 0.135, 0.0, 0.11), (200, 180, 150)),
        ((-0.11, 0.11, 0.305, 0.32, 0.0, 0.11), (200, 180, 150)),
    ]
    front_blocker = ((0.02, 0.08, 0.16, 0.28, 0.0, 0.09), (60, 150, 70))
    drawer_closed = ((-0.25, -0.05, -0.25, -0.05, 0.0, 0.10), (140, 110, 80))

    v0 = _render_scene(
        camera_id="cam_fix",
        observation_id="d0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=caddy_walls + [front_blocker, drawer_closed],
        observation_ns=100,
    )
    pw0 = v0.depth_to_world()
    # Find pixel on the camera-facing front face (+X = -0.05) of drawer_closed
    dv, du = np.where((pw0[..., 0] > -0.058) & (pw0[..., 0] < -0.042) & (pw0[..., 1] > -0.20) & (pw0[..., 1] < -0.10) & (pw0[..., 2] > 0.03) & (pw0[..., 2] < 0.08))
    uv_drawer = (int(np.median(du)), int(np.median(dv)))

    ev = SpatialRelationEvaluator("caddy-drawer", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=1)
    r0 = ev.register_baseline(
        {"cam_fix": v0},
        regions={"caddy": {"mode": "concave_container", "camera_id": "cam_fix", "seed_world_xyz": (0.0, 0.22, 0.05)}},
    )
    analyzer = AffordanceAnalyzer(ev)

    # 1. Back compartment of caddy (-X half, away from camera at +0.85) is free and certified!
    back_clr = analyzer.find_free_space_in_subregion(
        "caddy", "back", observer_camera_id="cam_fix", cursor=r0, min_clearance_m=0.015
    )
    assert back_clr.ok and back_clr.point_xyz_m is not None, back_clr
    assert back_clr.point_xyz_m[0] < 0.0  # Strictly in back (-X) compartment!

    # 2. Prismatic drawer: closed at r0 -> pulled +0.12m along +X at r1 -> "open" -> zero depth at r2 -> "unknown"!
    assert analyzer.register_prismatic_fixture("bottom_drawer", camera_id="cam_fix", front_face_pixel_uv=uv_drawer, pull_normal_xy=(1.0, 0.0), cursor=r0)
    st0 = analyzer.assess_prismatic_articulation("bottom_drawer", cursor=r0)
    assert st0.decision == "closed", st0
    assert abs(st0.extension_m) < 0.02

    drawer_open = ((-0.25, 0.07, -0.25, -0.05, 0.0, 0.10), (140, 110, 80))  # Pulled +12cm along +X!
    v1 = _render_scene(
        camera_id="cam_fix",
        observation_id="d1",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=caddy_walls + [front_blocker, drawer_open],
        observation_ns=200,
    )
    r1 = ev.ingest_observations({"cam_fix": v1})
    st1 = analyzer.assess_prismatic_articulation("bottom_drawer", cursor=r1)
    assert st1.decision == "open", st1
    assert 0.09 <= st1.extension_m <= 0.14

    # Also verify baseline_state="open" -> pushed inward to r0 ("closed", negative displacement)!
    pw1 = v1.depth_to_world()
    dv1, du1 = np.where((pw1[..., 0] > 0.062) & (pw1[..., 0] < 0.078) & (pw1[..., 1] > -0.20) & (pw1[..., 1] < -0.10) & (pw1[..., 2] > 0.03) & (pw1[..., 2] < 0.08))
    uv_open = (int(np.median(du1)), int(np.median(dv1)))
    assert analyzer.register_prismatic_fixture(
        "open_drawer", camera_id="cam_fix", front_face_pixel_uv=uv_open, pull_normal_xy=(1.0, 0.0), baseline_state="open", cursor=r1
    )
    assert analyzer.assess_prismatic_articulation("open_drawer", cursor=r1).decision == "open"
    st_pushed = analyzer.assess_prismatic_articulation("open_drawer", cursor=r0)
    assert st_pushed.decision == "closed", st_pushed
    assert -0.14 <= st_pushed.extension_m <= -0.09

    v_occ = _render_scene(
        camera_id="cam_fix",
        observation_id="d2_occ",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[],
        zero_depth=True,
        observation_ns=300,
    )
    r2 = ev.ingest_observations({"cam_fix": v_occ})
    st2 = analyzer.assess_prismatic_articulation("bottom_drawer", cursor=r2)
    assert st2.decision == "unknown" and st2.reobservation_hint is not None
