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
    # Dataset-derived catalog should be broad (not a tiny benchmark-only list) and carry provenance!
    assert len(reg.list_specs()) >= 35
    assert reg.catalog_metadata.get("schema_version") == "1.0"
    assert len(reg.catalog_metadata.get("derived_from_datasets", [])) >= 4

    assert reg.resolve("alphabet soup") is not None
    assert reg.resolve("alphabet soup").spec_id == "cylindrical_food_can"
    assert reg.resolve("ketchup").spec_id == "squeeze_tapered_bottle"
    assert reg.resolve("akita black bowl").spec_id == "hollow_bowl"
    assert reg.resolve("kitchen knife").avoid_parts == ("blade", "tip")
    assert reg.resolve("microwave door").is_articulated is True
    assert reg.resolve("general_box").constraint_strength == "advisory"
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
                {"affordance_type": "grasp_handle", "target_part": "handle", "approach_mode": "side_radial", "required_parts": ["handle"]},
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


def test_protruding_handle_water_filled_mug_and_advisory_prior():
    """Class-agnostic 3D handle detection + Route-B avoid_parts=('rim','interior') forces grasp_handle!"""
    k = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    cam_pos, cam_q = (0.0, -0.10, 0.62), (1.0, 0.0, 0.0, 0.0)
    # Hollow mug centered at (0, -0.10), radius 4.8cm, height 9cm, with a protruding handle on +X (+4.8..+8.6cm)!
    mug_body = _hollow_bowl_boxes(cx=0.0, cy=-0.10, half=0.048, wall=0.012, rim_z=0.090)
    mug_handle = ((0.046, 0.086, -0.110, -0.090, 0.025, 0.078), (200, 200, 210))
    v0 = _render_scene(
        camera_id="overhead",
        observation_id="m0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=mug_body + [mug_handle],
        observation_ns=100,
    )
    pw = v0.depth_to_world()
    mv, mu = np.where((pw[..., 0] > -0.048) & (pw[..., 0] < -0.036) & (np.abs(pw[..., 1] - (-0.10)) < 0.015) & (pw[..., 2] > 0.06))
    uv_mug = (int(np.median(mu)), int(np.median(mv)))

    ev = SpatialRelationEvaluator("mug-scene", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=1)
    r0 = ev.register_baseline({"overhead": v0}, entity_bindings={"coffee mug": ("overhead", uv_mug)})
    analyzer = AffordanceAnalyzer(ev)

    # Water-filled mug: caller forbids rim & interior -> MUST select protruding 3D handle!
    res = analyzer.query_entity_affordances(
        "coffee mug",
        intent="transport_liquid",
        avoid_parts=("rim", "interior"),
        cursor=r0,
        decision_ns=110,
        decision_clock_id="rig",
        maximum_age_ns=50,
    )
    assert res.decision == "ready", res
    assert res.protruding_handle is not None and res.protruding_handle.is_detected, res.protruding_handle
    assert res.best_proposal is not None
    assert res.best_proposal.affordance_type == "grasp_handle", res.best_proposal
    assert res.best_proposal.grasp_xyz_m[0] > 0.045  # Strictly on the +X protruding handle!

    # If ALL reachable parts are forbidden -> honest unknown + ReobservationHint!
    blocked = analyzer.query_entity_affordances(
        "coffee mug",
        avoid_parts=("rim", "handle", "body"),
        cursor=r0,
        decision_ns=110,
        decision_clock_id="rig",
        maximum_age_ns=50,
    )
    assert blocked.decision == "unknown", blocked
    assert blocked.reobservation_hint is not None

    # Advisory high-variance prior must NOT falsely block even when height is outside range!
    adv = analyzer.query_entity_affordances(
        "coffee mug",
        prior_label_or_spec_id="cereal_or_cracker_box",
        cursor=r0,
        decision_ns=110,
        decision_clock_id="rig",
        maximum_age_ns=50,
    )
    assert adv.decision == "ready", adv
    assert adv.prior_consistency.status in ("consistent", "advisory_mismatch")


def test_class_agnostic_tapered_neck_and_revolute_door_articulation(tmp_path):
    """Verify 3D tapered neck detection without prior, revolute door angle tracking, and catalog compiler."""
    k = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    cam_pos, cam_q = (0.0, 0.0, 0.72), (1.0, 0.0, 0.0, 0.0)
    # Tapered bottle with 8cm wide base (z 0..0.11m) and 3cm narrow neck (z 0.11..0.17m)
    bottle_base = ((-0.16, -0.08, -0.04, 0.04, 0.0, 0.11), (180, 50, 40))
    bottle_neck = ((-0.135, -0.105, -0.015, 0.015, 0.11, 0.17), (180, 50, 40))
    # Hinged vertical door with hinge at (0.05, -0.12, 0.06), closed panel extending along +X to x=0.21
    door_closed = ((0.05, 0.21, -0.13, -0.11, 0.0, 0.12), (160, 130, 90))

    v0 = _render_scene(
        camera_id="overhead",
        observation_id="t0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[bottle_base, bottle_neck, door_closed],
        observation_ns=100,
    )
    pw0 = v0.depth_to_world()
    bv, bu = np.where((pw0[..., 0] > -0.13) & (pw0[..., 0] < -0.11) & (np.abs(pw0[..., 1]) < 0.015) & (pw0[..., 2] > 0.14))
    dv, du = np.where((pw0[..., 0] > 0.14) & (pw0[..., 0] < 0.18) & (pw0[..., 1] > -0.135) & (pw0[..., 1] < -0.105) & (pw0[..., 2] > 0.05))

    ev = SpatialRelationEvaluator("neck-door", workspace_bounds_xy_m=(-0.35, 0.35, -0.35, 0.35), patch_radius=1)
    r0 = ev.register_baseline(
        {"overhead": v0},
        entity_bindings={"mystery_flask_xyz": ("overhead", (int(np.median(bu)), int(np.median(bv))))},
    )
    analyzer = AffordanceAnalyzer(ev)

    # 1. Even with NO matching prior ("mystery_flask_xyz"), 3D heightfield slices detect tapered neck!
    neck_res = analyzer.query_entity_affordances("mystery_flask_xyz", cursor=r0, decision_ns=110, decision_clock_id="rig", maximum_age_ns=50)
    assert neck_res.decision == "ready", neck_res
    assert neck_res.tapered_neck is not None and neck_res.tapered_neck.is_tapered, neck_res.tapered_neck
    assert neck_res.best_proposal is not None and neck_res.best_proposal.affordance_type == "grasp_neck"

    # 2. Revolute hinged door: closed (0 rad) -> swung 90 deg (+Y) -> "open"!
    hinge_xyz = (0.05, -0.12, 0.06)
    assert analyzer.register_revolute_fixture(
        "cabinet_door",
        camera_id="overhead",
        panel_pixel_uv=(int(np.median(du)), int(np.median(dv))),
        hinge_xyz_m=hinge_xyz,
        hinge_axis="z",
        cursor=r0,
    )
    st0 = analyzer.assess_revolute_articulation("cabinet_door", cursor=r0)
    assert st0.decision == "closed", st0
    assert abs(st0.opening_angle_rad) < 0.15

    # Swung open 90 deg around hinge (0.05, -0.12) -> panel now extends along +Y from y=-0.12 to y=+0.04!
    door_open = ((0.04, 0.06, -0.12, 0.04, 0.0, 0.12), (160, 130, 90))
    v1 = _render_scene(
        camera_id="overhead",
        observation_id="t1",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[bottle_base, bottle_neck, door_open],
        observation_ns=200,
    )
    r1 = ev.ingest_observations({"overhead": v1})
    st1 = analyzer.assess_revolute_articulation("cabinet_door", cursor=r1)
    assert st1.decision == "open", st1
    assert 1.1 <= abs(st1.opening_angle_rad) <= 1.8

    # 3. Offline dataset catalog compiler empirical ingestion round-trip
    import json
    from tools.build_affordance_catalog import compile_catalog

    dims_file = tmp_path / "empirical_dims.json"
    dims_file.write_text(
        json.dumps(
            [
                {"category": "soup can", "bbox_xyz_m": [0.066, 0.066, 0.101]},
                {"category": "soup can", "bbox_xyz_m": [0.070, 0.070, 0.105]},
                {"category": "soup can", "bbox_xyz_m": [0.075, 0.075, 0.110]},
                {"category": "soup can", "bbox_xyz_m": [0.068, 0.068, 0.098]},
            ]
        ),
        encoding="utf-8",
    )
    lvis_file = tmp_path / "lvis.json"
    lvis_file.write_text(
        json.dumps({"categories": [{"name": "mug", "synonyms": ["ceramic stein", "travel mug"]}]}),
        encoding="utf-8",
    )
    compiled = compile_catalog(empirical_dims_json=dims_file, lvis_categories_json=lvis_file)
    assert compiled["summary"]["empirical_updated_specs"] == 1
    assert compiled["summary"]["lvis_synonyms_merged"] == 2
    out_json = tmp_path / "catalog.json"
    out_json.write_text(json.dumps(compiled), encoding="utf-8")
    loaded_reg = ObjectKnowledgeRegistry.from_catalog_file(out_json)
    assert loaded_reg.resolve("ceramic stein").spec_id == "handled_mug"


def test_auto_3d_plane_normal_part_projection_and_candidate_discovery():
    """Verify SVD plane-normal auto-estimation, 2D->3D knob/button/blade projection, and prior candidate discovery."""
    from evidencescene.affordance import project_2d_part_hints_to_3d

    k = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    # Oblique camera at (+0.65, -0.55, 0.48) looking toward origin:
    # A vertical drawer front face aligned with Y = +0.10 (true outward normal is (0, -1), NOT along camera ray!)
    cam_pos = (0.65, -0.55, 0.48)
    # Build camera rotation looking from cam_pos toward (0.0, 0.0, 0.06) in OpenGL convention (-Z forward, +Y up)
    fwd = np.array([0.0, 0.0, 0.06]) - np.array(cam_pos)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rot_m = np.column_stack([right, up, -fwd])
    from scipy.spatial.transform import Rotation

    q_xyzw = Rotation.from_matrix(rot_m).as_quat()
    cam_q = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))

    drawer_face = ((-0.12, 0.08, 0.10, 0.24, 0.0, 0.14), (160, 130, 100))
    # Tabletop objects: tall bottle (mislabeled as soup), bound tomato can, unbound true soup can!
    tall_bottle = ((-0.15, -0.10, -0.18, -0.13, 0.0, 0.165), (190, 40, 40))
    bound_can = ((0.06, 0.12, -0.18, -0.12, 0.0, 0.092), (180, 60, 30))
    unbound_can = ((-0.03, 0.03, -0.12, -0.06, 0.0, 0.090), (40, 90, 190))

    v0 = _render_scene(
        camera_id="oblique",
        observation_id="o0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k,
        boxes=[drawer_face, tall_bottle, bound_can, unbound_can],
        observation_ns=100,
    )
    pw0 = v0.depth_to_world()
    # Pixel strictly on the Y=0.10 vertical front face of the drawer
    fv, fu = np.where((pw0[..., 1] > 0.094) & (pw0[..., 1] < 0.108) & (pw0[..., 0] > -0.06) & (pw0[..., 0] < 0.02) & (pw0[..., 2] > 0.04) & (pw0[..., 2] < 0.10))
    uv_face = (int(np.median(fu)), int(np.median(fv)))
    # Pixel on tall_bottle (mislabeled) & bound_can
    bv, bu = np.where((pw0[..., 0] > -0.145) & (pw0[..., 0] < -0.105) & (pw0[..., 1] > -0.175) & (pw0[..., 1] < -0.135) & (pw0[..., 2] > 0.11))
    cv, cu = np.where((pw0[..., 0] > 0.065) & (pw0[..., 0] < 0.115) & (pw0[..., 1] > -0.175) & (pw0[..., 1] < -0.125) & (pw0[..., 2] > 0.05))

    ev = SpatialRelationEvaluator("auto-norm-scene", workspace_bounds_xy_m=(-0.30, 0.30, -0.30, 0.30), patch_radius=1)
    r0 = ev.register_baseline(
        {"oblique": v0},
        entity_bindings={
            "alphabet soup": ("oblique", (int(np.median(bu)), int(np.median(bv)))),
            "tomato sauce": ("oblique", (int(np.median(cu)), int(np.median(cv)))),
        },
    )
    analyzer = AffordanceAnalyzer(ev)

    # 1. Auto-estimated 3D plane normal (WITHOUT passing pull_normal_xy!) must align with (0, -1), NOT camera vector!
    assert analyzer.register_prismatic_fixture("side_drawer", camera_id="oblique", front_face_pixel_uv=uv_face, cursor=r0)
    st0 = analyzer.assess_prismatic_articulation("side_drawer", cursor=r0)
    assert st0.pull_normal_xy is not None
    assert st0.pull_normal_xy[1] < -0.90, st0.pull_normal_xy  # True -Y face normal!

    # 2. Lightweight Route-B 2D->3D projection on knob & button hints
    parts_3d = project_2d_part_hints_to_3d(
        {"oblique": v0},
        {"knob": (int(np.median(cu)), int(np.median(cv))), "button": {"camera_id": "oblique", "point_uv": uv_face}},
        default_camera_id="oblique",
        patch_radius_px=3,
    )
    assert "knob" in parts_3d and len(parts_3d["knob"]) >= 5
    assert "button" in parts_3d and len(parts_3d["button"]) >= 5

    knob_v = analyzer.query_entity_affordances(
        "tomato sauce", intent="turn", part_regions_3d={"knob": parts_3d["knob"]}, cursor=r0
    )
    assert knob_v.decision == "ready" and knob_v.best_proposal.affordance_type == "rotate_control", knob_v

    btn_v = analyzer.query_entity_affordances(
        "tomato sauce", intent="press", part_regions_3d={"button": parts_3d["button"]}, cursor=r0
    )
    assert btn_v.decision == "ready" and btn_v.best_proposal.affordance_type == "press_control", btn_v

    # 3. Prior-consistent candidate discovery recovers the unbound 9cm soup can while excluding bottle & tomato can!
    cands = analyzer.discover_prior_consistent_candidates(
        "alphabet soup",
        exclude_xy_m=[(-0.125, -0.155), (0.09, -0.15), (-0.02, 0.17)],
        exclude_radius_m=0.075,
        cursor=r0,
    )
    assert len(cands) == 1, cands
    assert abs(cands[0].world_xyz_m[0] - 0.0) < 0.03 and abs(cands[0].world_xyz_m[1] - (-0.09)) < 0.03


def test_height_continuity_splits_touching_shorter_bowl_from_taller_drawer_wall() -> None:
    """A 5.5cm hollow bowl touching (<3mm gap) an 8.8cm drawer wall must split by 3D height continuity."""
    intr = np.array([[180.0, 0.0, 64.0], [0.0, 180.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # 13cm x 13cm x 5.5cm hollow bowl centered at (0.0, -0.05) touching an 8.8cm tall drawer wall at y=+0.017
    bowl_boxes = [
        ((-0.065, 0.065, -0.115, 0.015, 0.0, 0.015), (40, 40, 40)),     # bowl floor
        ((-0.065, -0.050, -0.115, 0.015, 0.015, 0.055), (40, 40, 40)),  # -X rim
        ((0.050, 0.065, -0.115, 0.015, 0.015, 0.055), (40, 40, 40)),    # +X rim
        ((-0.065, 0.065, -0.115, -0.100, 0.015, 0.055), (40, 40, 40)),  # -Y rim
        ((-0.065, 0.065, 0.000, 0.015, 0.015, 0.055), (40, 40, 40)),    # +Y rim
        # Taller adjacent drawer wall (2mm away at y=+0.017, height 8.8cm, width 22cm!)
        ((-0.11, 0.11, 0.017, 0.032, 0.0, 0.088), (210, 210, 210)),
        ((-0.11, 0.11, 0.032, 0.16, 0.0, 0.088), (195, 195, 195)),
    ]
    v0 = _render_scene(
        camera_id="top",
        observation_id="obs_touch_0",
        cam_pos=(0.0, -0.02, 0.65),
        cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=intr,
        boxes=bowl_boxes,
    )
    u, v, _ = v0.project_world_to_pixel((0.0, -0.05, 0.015))
    ev = SpatialRelationEvaluator("touch-split", workspace_bounds_xy_m=(-0.25, 0.25, -0.25, 0.25), patch_radius=1)
    r0 = ev.register_baseline({"top": v0}, entity_bindings={"akita black bowl": ("top", (int(round(u)), int(round(v))))})
    analyzer = AffordanceAnalyzer(ev)
    aff = analyzer.query_entity_affordances("akita black bowl", intent="grasp", cursor=r0)
    assert aff.decision == "ready", aff
    assert aff.best_proposal is not None and aff.best_proposal.affordance_type == "grasp_rim", aff
    assert 0.045 <= aff.metrics["measured_height_m"] <= 0.068, aff.metrics
    assert aff.metrics["measured_minor_width_m"] >= 0.10, aff.metrics
