"""Fixture and spatial-relation contract tests for EvidenceScene.

The first three tests lock the low-level registered-depth and freshness contracts
referenced by downstream orchestrators. The remaining tests verify the generic,
task-agnostic ``SpatialRelationEvaluator`` primitives across static and moving
cameras, concave containers and flat support surfaces, multi-object incremental
revisions, grasp separation/retention, and approach-corridor clearance.
"""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    quat_wxyz_to_rotation_matrix,
)
from evidencescene.spatial_state import (
    RegisteredDepth,
    RevisionConflict,
    SceneStore,
    SemanticObservation,
    observation_freshness,
)


@pytest.mark.parametrize(
    "camera,fx,surface_mm", [("fixed", 19, 870), ("wrist", 31, 1430)]
)
def test_drop_point_visibility_after_change_and_delayed_delivery(
    camera, fx, surface_mm
):
    store = SceneStore("fixture")
    pixels = np.full((11, 13), surface_mm, dtype=np.uint16)
    k = (fx, fx + 4, 5.5, 4.5)
    point_z = surface_mm / 1000 - 0.09
    point = [(7.25 - k[2]) * point_z / k[0], (3.25 - k[3]) * point_z / k[1], point_z]

    def view(frame, stamp, depth):
        binding = RegisteredDepth(camera, "K", sha256(depth.tobytes()).hexdigest(), k)
        return SemanticObservation(
            camera, frame, "fixture", "1", 13, 11, (), camera, stamp, binding
        )

    def query(snapshot, frame, depth):
        return snapshot.free_space_at_points(
            camera,
            frame,
            [point],
            depth,
            minimum_depth_m=0.1,
            maximum_depth_m=3,
            uncertainty_m=0.02,
        )

    first = view("a", 100, pixels)
    prior = store.publish_semantics(store.snapshot().cursor, first)
    assert query(prior, "a", pixels)["samples"][0]["status"] == "observed_free"
    # A nearer surface blocks this ray, although most of the scene is unchanged.
    obstructed = pixels.copy()
    obstructed[3:5, 7:9] -= 200
    second = view("b", 120, obstructed)
    cur = store.publish_semantics(prior.cursor, second)
    measured = query(cur, "b", obstructed)
    assert (
        measured["samples"][0]["status"] == "unknown"
        and measured["observation_ns"] == 120
    )
    assert measured["cursor"] == cur.cursor and measured["observation_id"] == "b"
    # The old positive observation arrives after the obstruction.
    with pytest.raises(RevisionConflict):
        store.publish_semantics(cur.cursor, first)
    with pytest.raises(RevisionConflict):
        query(cur, "b", pixels)
    assert store.snapshot().cursor == cur.cursor
    missing = np.zeros_like(pixels)
    lost = store.publish_semantics(cur.cursor, view("c", 145, missing))
    assert query(lost, "c", missing)["samples"][0]["status"] == "unknown"
    new = store.publish_semantics(lost.cursor, view("d", 160, pixels))
    assert query(new, "d", pixels)["samples"][0]["status"] == "observed_free"
    reset = store.reset(new.cursor)
    with pytest.raises(RevisionConflict):
        query(reset, "d", pixels)


@pytest.mark.parametrize(
    "age,clock,expected",
    [
        (9, "rgb", "fresh"),
        (11, "rgb", "stale"),
        (-1, "rgb", "unknown"),
        (0, "host", "unknown"),
    ],
)
def test_decision_uses_acquisition_clock_even_if_revision_just_published(
    age, clock, expected
):
    store = SceneStore("fixture")
    view = SemanticObservation("rgb", "a", "fixture", "1", 8, 8, (), "rgb", 100)
    start = store.publish_semantics(store.snapshot().cursor, view)
    updated = store.publish_semantics(
        start.cursor, replace(view, scene_caption="reviewed")
    )
    assert updated.cursor.revision > start.cursor.revision
    assert (
        observation_freshness(
            updated.semantic_views["rgb"],
            reference_ns=100 + age,
            reference_clock_id=clock,
            maximum_age_ns=10,
        ).status
        == expected
    )


def test_observation_acquired_before_deadline_but_published_after_decision():
    # Time values are controlled fixture events in one clock domain.
    store = SceneStore("fixture")
    first = SemanticObservation("rgb", "old", "fixture", "1", 8, 8, (), "rig", 10)
    prior = store.publish_semantics(store.snapshot().cursor, first)
    incoming = replace(first, observation_id="new", observation_ns=95)
    decision_ns, publication_ns = 100, 110
    at_decision = store.snapshot()
    assert (
        observation_freshness(
            at_decision.semantic_views["rgb"],
            reference_ns=decision_ns,
            reference_clock_id="rig",
            maximum_age_ns=20,
        ).status
        == "stale"
    )
    later = store.publish_semantics(prior.cursor, incoming)
    assert (
        observation_freshness(
            later.semantic_views["rgb"],
            reference_ns=publication_ns,
            reference_clock_id="rig",
            maximum_age_ns=20,
        ).status
        == "fresh"
    )
    assert later.cursor.revision == at_decision.cursor.revision + 1
    assert at_decision.semantic_views["rgb"].observation_id == "old"


def _render_synthetic_rgbd(
    *,
    camera_id: str,
    observation_id: str,
    cam_pos: tuple[float, float, float],
    cam_quat_wxyz: tuple[float, float, float, float],
    intrinsics: np.ndarray,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    table_z: float = 0.0,
    sensor_clock_id: str = "rig",
    observation_ns: int | None = 1000,
    camera_role: str = "static",
    zero_depth_rect: tuple[int, int, int, int] | None = None,
    width: int = 128,
    height: int = 128,
) -> CalibratedCameraObservation:
    """Deterministic pinhole ray-box renderer in OpenGL coordinates for unit contract tests."""
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], axis=-1)
    rot = quat_wxyz_to_rotation_matrix(cam_quat_wxyz)
    origin = np.asarray(cam_pos, dtype=np.float64)
    dirs_w = dirs_cam @ rot.T

    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = (table_z - origin[2]) / dirs_w[..., 2]
    t_best = np.where((t_plane > 0.05) & np.isfinite(t_plane), t_plane, 4.0)
    rgb = np.full((height, width, 3), 185, dtype=np.uint8)

    for (x0, x1, y0, y1, z0, z1), color in boxes:
        bounds_min = np.array([x0, y0, z0], dtype=np.float64)
        bounds_max = np.array([x1, y1, z1], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (bounds_min - origin) / dirs_w
            t1 = (bounds_max - origin) / dirs_w
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = np.asarray(color, dtype=np.uint8)

    depth_m = t_best.copy()
    if zero_depth_rect is not None:
        rx0, ry0, rx1, ry1 = zero_depth_rect
        depth_m[ry0:ry1, rx0:rx1] = 0.0
    return CalibratedCameraObservation(
        camera_id=camera_id,
        observation_id=observation_id,
        rgb=rgb,
        depth_m=depth_m,
        intrinsics_matrix=intrinsics,
        camera_position_m=cam_pos,
        camera_quaternion_wxyz=cam_quat_wxyz,
        sensor_clock_id=sensor_clock_id,
        observation_ns=observation_ns,
        camera_convention="opengl",
        min_depth_m=0.05,
        max_depth_m=5.0,
        camera_role=camera_role,
    )


def _container_walls_boxes(cx=0.0, cy=0.26, half=0.095, wall=0.015, rim_z=0.14):
    w_col = (220, 220, 220)
    return [
        ((cx - half, cx - half + wall, cy - half, cy + half, 0.0, rim_z), w_col),
        ((cx + half - wall, cx + half, cy - half, cy + half, 0.0, rim_z), w_col),
        ((cx - half, cx + half, cy - half, cy - half + wall, 0.0, rim_z), w_col),
        ((cx - half, cx + half, cy + half - wall, cy + half, 0.0, rim_z), w_col),
    ]


def _overview_pose():
    return (0.8966, 0.0, 0.65), (0.6182, 0.3432, 0.3432, 0.6182)


def _overhead_pose(x=0.0, y=0.26, z=0.40):
    return (x, y, z), (1.0, 0.0, 0.0, 0.0)


def test_spatial_relations_separation_containment_clearance_reobs_and_freshness():
    k_fix = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    k_w = np.array([[90.0, 0.0, 64.0], [0.0, 90.0, 64.0], [0.0, 0.0, 1.0]])
    fix_pos, fix_q = _overview_pose()
    container = _container_walls_boxes()
    obj_a_init = ((-0.08, -0.02, -0.18, -0.12, 0.0, 0.09), (30, 80, 200))
    obj_b_init = ((0.06, 0.12, -0.16, -0.10, 0.0, 0.08), (200, 140, 30))

    v_fix_0 = _render_synthetic_rgbd(
        camera_id="cam_overview",
        observation_id="f0",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=container + [obj_a_init, obj_b_init],
        observation_ns=100,
        camera_role="static",
    )
    v_w_0 = _render_synthetic_rgbd(
        camera_id="cam_mobile",
        observation_id="w0",
        cam_pos=_overhead_pose(-0.05, -0.15, 0.42)[0],
        cam_quat_wxyz=_overhead_pose()[1],
        intrinsics=k_w,
        boxes=container + [obj_a_init, obj_b_init],
        observation_ns=100,
        camera_role="wrist",
    )
    pw0 = v_fix_0.depth_to_world()
    pa_v, pa_u = np.where(
        (pw0[..., 0] > -0.07) & (pw0[..., 0] < -0.03) & (pw0[..., 1] > -0.17) & (pw0[..., 1] < -0.13) & (pw0[..., 2] > 0.05)
    )
    pb_v, pb_u = np.where(
        (pw0[..., 0] > 0.07) & (pw0[..., 0] < 0.11) & (pw0[..., 1] > -0.15) & (pw0[..., 1] < -0.11) & (pw0[..., 2] > 0.04)
    )
    uv_a = (int(np.median(pa_u)), int(np.median(pa_v)))
    uv_b = (int(np.median(pb_u)), int(np.median(pb_v)))

    ev = SpatialRelationEvaluator("generic-scene", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=2)
    ev.register_baseline(
        {"cam_overview": v_fix_0, "cam_mobile": v_w_0},
        regions={"bin_0": {"mode": "concave_container", "camera_id": "cam_overview"}},
        entity_bindings={"obj_a": ("cam_overview", uv_a), "obj_b": ("cam_overview", uv_b)},
        publication_ns_override=105,
    )
    assert ev.region("bin_0") is not None
    assert 0.12 <= ev.region("bin_0").rim_z_m <= 0.16

    # 1. Withheld post-baseline observations -> explicitly unknown (never guesses)
    withheld = ev.assess_region_containment(
        "obj_a", region_id="bin_0", decision_ns=120, decision_clock_id="rig", maximum_age_ns=50
    )
    assert withheld.decision == "unknown"
    assert "post_baseline_rgbd" in withheld.missing_evidence

    # 2. Still held / jammed ABOVE rim -> separated="no", retained="yes", inside="no"
    obj_a_jammed = ((-0.03, 0.03, 0.23, 0.29, 0.17, 0.25), (30, 80, 200))
    v_fix_jam = _render_synthetic_rgbd(
        camera_id="cam_overview",
        observation_id="f1_jam",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=container + [obj_a_jammed, obj_b_init],
        observation_ns=200,
        camera_role="static",
    )
    v_w_jam = _render_synthetic_rgbd(
        camera_id="cam_mobile",
        observation_id="w1_jam",
        cam_pos=_overhead_pose(0.0, 0.26, 0.36)[0],
        cam_quat_wxyz=_overhead_pose()[1],
        intrinsics=k_w,
        boxes=container + [obj_a_jammed, obj_b_init],
        observation_ns=200,
        camera_role="wrist",
    )
    r_jam = ev.ingest_observations(
        {"cam_overview": v_fix_jam, "cam_mobile": v_w_jam},
        reference_poses_xyz_m={"ee_tcp": (0.0, 0.26, 0.265)},
        publication_ns_override=205,
    )
    sep_jam = ev.assess_entity_separation(
        "obj_a", reference_id="ee_tcp", region_id="bin_0", cursor=r_jam, decision_ns=210, decision_clock_id="rig", maximum_age_ns=50
    )
    ret_jam = ev.assess_grasp_retention(
        "obj_a", reference_id="ee_tcp", region_id="bin_0", cursor=r_jam, decision_ns=210, decision_clock_id="rig", maximum_age_ns=50
    )
    cont_jam = ev.assess_region_containment(
        "obj_a", region_id="bin_0", cursor=r_jam, decision_ns=210, decision_clock_id="rig", maximum_age_ns=50
    )
    assert sep_jam.decision == "no", sep_jam
    assert ret_jam.decision == "yes", ret_jam
    assert cont_jam.decision == "no", cont_jam

    # 3. Object placed inside bin_0, but mobile camera is looking away -> unknown + ReobservationHint
    obj_a_inside = ((-0.055, -0.005, 0.22, 0.27, 0.0, 0.09), (30, 80, 200))
    v_fix_in = _render_synthetic_rgbd(
        camera_id="cam_overview",
        observation_id="f2_in",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=container + [obj_a_inside, obj_b_init],
        observation_ns=300,
        camera_role="static",
    )
    v_w_side = _render_synthetic_rgbd(
        camera_id="cam_mobile",
        observation_id="w2_side",
        cam_pos=_overhead_pose(-0.28, -0.28, 0.38)[0],
        cam_quat_wxyz=_overhead_pose()[1],
        intrinsics=k_w,
        boxes=container + [obj_a_inside, obj_b_init],
        observation_ns=300,
        camera_role="wrist",
    )
    r_ambig = ev.ingest_observations(
        {"cam_overview": v_fix_in, "cam_mobile": v_w_side},
        reference_poses_xyz_m={"ee_tcp": (-0.28, -0.28, 0.285)},
        publication_ns_override=305,
    )
    cont_ambig = ev.assess_region_containment(
        "obj_a", region_id="bin_0", cursor=r_ambig, decision_ns=310, decision_clock_id="rig", maximum_age_ns=50
    )
    assert cont_ambig.decision == "unknown"
    assert cont_ambig.reobservation_hint is not None
    assert cont_ambig.reobservation_hint.recommended_viewpoint_xyz_m is not None

    # 4. Re-observation at recommended viewpoint -> revision trajectory unknown -> yes
    rx, ry, rz = cont_ambig.reobservation_hint.recommended_viewpoint_xyz_m
    v_fix_reobs = _render_synthetic_rgbd(
        camera_id="cam_overview",
        observation_id="f3_reobs",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=container + [obj_a_inside, obj_b_init],
        observation_ns=400,
        camera_role="static",
    )
    v_w_reobs = _render_synthetic_rgbd(
        camera_id="cam_mobile",
        observation_id="w3_reobs",
        cam_pos=_overhead_pose(rx, ry, rz + 0.05)[0],
        cam_quat_wxyz=_overhead_pose()[1],
        intrinsics=k_w,
        boxes=container + [obj_a_inside, obj_b_init],
        observation_ns=400,
        camera_role="wrist",
    )
    r_reobs = ev.ingest_observations(
        {"cam_overview": v_fix_reobs, "cam_mobile": v_w_reobs},
        reference_poses_xyz_m={"ee_tcp": (rx, ry, rz - 0.05)},
        publication_ns_override=405,
    )
    sep_ok = ev.assess_entity_separation(
        "obj_a",
        reference_id="ee_tcp",
        region_id="bin_0",
        cursor=r_reobs,
        decision_ns=410,
        decision_clock_id="rig",
        maximum_age_ns=50,
    )
    cont_ok = ev.assess_region_containment(
        "obj_a",
        region_id="bin_0",
        cursor=r_reobs,
        decision_ns=410,
        decision_clock_id="rig",
        maximum_age_ns=50,
        supersedes_revision=r_ambig.revision,
    )
    assert sep_ok.decision == "yes", sep_ok
    assert cont_ok.decision == "yes", cont_ok
    assert cont_ok.supersedes_revision == r_ambig.revision

    # 5. Surface continuity for obj_b (stationary) and obj_a (vacated) + region free-space clearance
    cont_b = ev.assess_surface_continuity("obj_b", cursor=r_reobs, decision_ns=410, decision_clock_id="rig", maximum_age_ns=50)
    cont_a = ev.assess_surface_continuity("obj_a", cursor=r_reobs, decision_ns=410, decision_clock_id="rig", maximum_age_ns=50)
    assert cont_b.status == "stationary"
    assert cont_a.status == "vacated"

    clr = ev.find_free_space_in_region("bin_0", cursor=r_reobs, decision_ns=410, decision_clock_id="rig", maximum_age_ns=50)
    assert clr.ok and clr.decision == "yes" and clr.point_xyz_m is not None
    assert clr.clearance_m is not None and clr.clearance_m >= 0.025

    # 6. Incremental multi-object placement: place obj_b into bin_0 already holding obj_a!
    obj_b_inside = ((0.015, 0.065, 0.23, 0.28, 0.0, 0.08), (200, 140, 30))
    v_fix_2 = _render_synthetic_rgbd(
        camera_id="cam_overview",
        observation_id="f4_obj2",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=container + [obj_a_inside, obj_b_inside],
        observation_ns=500,
        camera_role="static",
    )
    v_w_2 = _render_synthetic_rgbd(
        camera_id="cam_mobile",
        observation_id="w4_obj2",
        cam_pos=_overhead_pose(rx, ry, rz + 0.05)[0],
        cam_quat_wxyz=_overhead_pose()[1],
        intrinsics=k_w,
        boxes=container + [obj_a_inside, obj_b_inside],
        observation_ns=500,
        camera_role="wrist",
    )
    r_obj2 = ev.ingest_observations(
        {"cam_overview": v_fix_2, "cam_mobile": v_w_2},
        reference_poses_xyz_m={"ee_tcp": (rx, ry, rz - 0.05)},
        publication_ns_override=505,
    )
    cont_b_inc = ev.assess_region_containment(
        "obj_b",
        region_id="bin_0",
        cursor=r_obj2,
        compare_against_cursor=r_reobs,
        decision_ns=510,
        decision_clock_id="rig",
        maximum_age_ns=50,
    )
    assert cont_b_inc.decision == "yes", cont_b_inc
    assert cont_b_inc.metrics["compare_against_revision"] == r_reobs.revision

    # 7. Freshness / clock domain enforcement & reset RevisionConflict
    stale = ev.assess_region_containment(
        "obj_a", region_id="bin_0", cursor=r_reobs, decision_ns=1000, decision_clock_id="rig", maximum_age_ns=50
    )
    assert stale.decision == "unknown" and stale.freshness_status == "stale"

    wrong_clk = ev.assess_entity_separation(
        "obj_a", reference_id="ee_tcp", region_id="bin_0", cursor=r_reobs, decision_ns=410, decision_clock_id="host", maximum_age_ns=50
    )
    assert wrong_clk.decision == "unknown" and wrong_clk.freshness_status == "unknown"

    ev.reset()
    with pytest.raises(RevisionConflict):
        ev.assess_region_containment("obj_a", region_id="bin_0", cursor=r_reobs)


def test_full_depth_occlusion_returns_unknown_not_no():
    """Zeroed depth across all views must abstain ('unknown'), never falsely claim empty ('no')."""
    k_fix = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    fix_pos, fix_q = _overview_pose()
    v0 = _render_synthetic_rgbd(
        camera_id="cam_fix",
        observation_id="f0",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_container_walls_boxes(),
        observation_ns=100,
    )
    ev = SpatialRelationEvaluator("occ-scene", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45))
    ev.register_baseline({"cam_fix": v0}, regions={"bin": {"mode": "concave_container", "camera_id": "cam_fix"}})
    v_occ = _render_synthetic_rgbd(
        camera_id="cam_fix",
        observation_id="f1_occ",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_container_walls_boxes(),
        zero_depth_rect=(0, 0, 128, 128),
        observation_ns=200,
    )
    r_occ = ev.ingest_observations({"cam_fix": v_occ})
    verdict = ev.assess_region_containment("obj", region_id="bin", cursor=r_occ)
    assert verdict.decision == "unknown", verdict
    assert verdict.reason == "region_depth_occluded_or_missing"
    assert verdict.reobservation_hint is not None


def test_bumped_displaced_container_refuses_false_positive():
    """If the container itself is pushed away and the object lands in its old footprint, abstain ('unknown') instead of FP."""
    k_fix = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    k_w = np.array([[90.0, 0.0, 64.0], [0.0, 90.0, 64.0], [0.0, 0.0, 1.0]])
    fix_pos, fix_q = _overview_pose()
    obj_init = ((-0.08, -0.02, -0.18, -0.12, 0.0, 0.09), (30, 80, 200))

    v_f0 = _render_synthetic_rgbd(
        camera_id="cam_fix",
        observation_id="f0",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_container_walls_boxes(cx=0.0, cy=0.22) + [obj_init],
        observation_ns=100,
    )
    pw0 = v_f0.depth_to_world()
    pv, pu = np.where((pw0[..., 0] > -0.07) & (pw0[..., 0] < -0.03) & (pw0[..., 1] > -0.17) & (pw0[..., 1] < -0.13) & (pw0[..., 2] > 0.05))
    ev = SpatialRelationEvaluator("bumped-scene", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=2)
    ev.register_baseline(
        {"cam_fix": v_f0},
        regions={"basket": {"mode": "concave_container", "camera_id": "cam_fix"}},
        entity_bindings={"obj": ("cam_fix", (int(np.median(pu)), int(np.median(pv))))},
    )

    # Robot bumped basket +12cm along +Y (cy=0.34), leaving obj sitting in old footprint (cy=0.22)!
    obj_in_old_spot = ((-0.03, 0.03, 0.19, 0.25, 0.0, 0.09), (30, 80, 200))
    v_f1 = _render_synthetic_rgbd(
        camera_id="cam_fix",
        observation_id="f1",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_container_walls_boxes(cx=0.0, cy=0.34) + [obj_in_old_spot],
        observation_ns=200,
    )
    v_w1 = _render_synthetic_rgbd(
        camera_id="cam_w",
        observation_id="w1",
        cam_pos=_overhead_pose(0.0, 0.22, 0.40)[0],
        cam_quat_wxyz=_overhead_pose()[1],
        intrinsics=k_w,
        boxes=_container_walls_boxes(cx=0.0, cy=0.34) + [obj_in_old_spot],
        observation_ns=200,
        camera_role="wrist",
    )
    r1 = ev.ingest_observations({"cam_fix": v_f1, "cam_w": v_w1})
    verdict = ev.assess_region_containment("obj", region_id="basket", cursor=r1)
    assert verdict.decision == "unknown", verdict
    assert verdict.reason == "region_boundary_shifted_or_displaced_since_baseline"
    assert verdict.reobservation_hint is not None


def test_grasp_geometry_refines_edge_click_eliminates_wall_bias_and_checks_blocks():
    """Verify 3D grasp synthesis rescues low-edge/front-wall clicks and rejects oversized or blocked grasps."""
    k_fix = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    fix_pos, fix_q = _overview_pose()
    # 1. Low flat box (like cream cheese: 6x10x3.4cm) + tall can (6x6x10cm) + oversized wide block (14x14x6cm)
    flat_box = ((-0.08, -0.02, -0.22, -0.12, 0.0, 0.034), (40, 110, 210))
    tall_can = ((0.06, 0.12, -0.18, -0.12, 0.0, 0.100), (200, 60, 50))
    wide_block = ((-0.12, 0.02, 0.12, 0.26, 0.0, 0.060), (140, 140, 140))

    v0 = _render_synthetic_rgbd(
        camera_id="cam_fix",
        observation_id="f0",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=[flat_box, tall_can, wide_block],
        observation_ns=100,
    )
    pw0 = v0.depth_to_world()
    # Intentionally pick a terrible FRONT-BOTTOM EDGE pixel on flat_box (near x=-0.02, low z!)
    fb_v, fb_u = np.where(
        (pw0[..., 0] > -0.026) & (pw0[..., 0] < -0.018) & (pw0[..., 1] > -0.21) & (pw0[..., 1] < -0.13) & (pw0[..., 2] > 0.008) & (pw0[..., 2] < 0.024)
    )
    assert len(fb_u) > 0
    uv_flat_edge = (int(fb_u[0]), int(fb_v[0]))

    # Intentionally pick a terrible FRONT VERTICAL WALL pixel on tall_can (at x=0.12, z~0.045 — 5.5cm below lid!)
    tc_v, tc_u = np.where(
        (pw0[..., 0] > 0.114) & (pw0[..., 0] < 0.124) & (pw0[..., 1] > -0.17) & (pw0[..., 1] < -0.13) & (pw0[..., 2] > 0.035) & (pw0[..., 2] < 0.065)
    )
    assert len(tc_u) > 0
    uv_can_wall = (int(tc_u[0]), int(tc_v[0]))

    wb_v, wb_u = np.where(
        (pw0[..., 0] > -0.08) & (pw0[..., 0] < -0.02) & (pw0[..., 1] > 0.16) & (pw0[..., 1] < 0.22) & (pw0[..., 2] > 0.04)
    )
    uv_wide = (int(np.median(wb_u)), int(np.median(wb_v)))

    ev = SpatialRelationEvaluator("grasp-scene", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=1)
    r0 = ev.register_baseline(
        {"cam_fix": v0},
        entity_bindings={
            "flat_box": ("cam_fix", uv_flat_edge),
            "tall_can": ("cam_fix", uv_can_wall),
            "wide_block": ("cam_fix", uv_wide),
        },
    )

    # A. Flat box edge click -> refined strictly centered on box top AND table-cleared (>= 0.018m above table!)
    g_flat = ev.assess_grasp_geometry(
        "flat_box", cursor=r0, decision_ns=110, decision_clock_id="rig", maximum_age_ns=50, min_support_clearance_m=0.018
    )
    assert g_flat.decision == "ready", g_flat
    assert g_flat.grasp_xyz_m is not None and g_flat.table_clearance_m is not None
    assert g_flat.table_clearance_m >= 0.018 - 1e-6
    assert abs(g_flat.grasp_xyz_m[0] - (-0.05)) < 0.012
    assert abs(g_flat.grasp_xyz_m[1] - (-0.17)) < 0.015

    # B. Tall can front-wall click -> refined onto centered top lid (not front wall x=0.12, z=0.045!)
    g_can = ev.assess_grasp_geometry(
        "tall_can", cursor=r0, decision_ns=110, decision_clock_id="rig", maximum_age_ns=50
    )
    assert g_can.decision == "ready", g_can
    assert g_can.entity_geometry is not None
    assert g_can.entity_geometry.top_z_m >= 0.090
    assert abs(g_can.grasp_xyz_m[0] - 0.09) < 0.012
    assert abs(g_can.grasp_xyz_m[1] - (-0.15)) < 0.012

    # C. Oversized wide block (14cm > 8cm max jaw width) -> explicitly blocked!
    g_wide = ev.assess_grasp_geometry(
        "wide_block", cursor=r0, max_jaw_width_m=0.080, decision_ns=110, decision_clock_id="rig", maximum_age_ns=50
    )
    assert g_wide.decision == "blocked"
    assert g_wide.reason == "object_minor_width_exceeds_max_jaw_width"

    # D. Overhanging shelf directly above flat_box -> vertical approach corridor blocked!
    shelf = ((-0.12, 0.02, -0.25, -0.10, 0.11, 0.14), (120, 90, 60))
    v_overhang = _render_synthetic_rgbd(
        camera_id="cam_fix",
        observation_id="f1_overhang",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=[flat_box, tall_can, shelf],
        observation_ns=200,
    )
    r_ov = ev.ingest_observations({"cam_fix": v_overhang})
    g_ov = ev.assess_grasp_geometry(
        "flat_box", cursor=r_ov, decision_ns=210, decision_clock_id="rig", maximum_age_ns=50
    )
    assert g_ov.decision == "blocked", g_ov
    assert g_ov.reason == "vertical_approach_corridor_blocked"

    # E. Stale observation -> explicitly unknown!
    g_stale = ev.assess_grasp_geometry(
        "flat_box", cursor=r0, decision_ns=500, decision_clock_id="rig", maximum_age_ns=50
    )
    assert g_stale.decision == "unknown" and g_stale.freshness_status == "stale"


def test_wrinkled_liner_dropped_outside_returns_verified_no():
    """Empty container with elevated interior liner + object dropped outside must return 'no', not 'unknown'."""
    k_fix = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    k_w = np.array([[90.0, 0.0, 64.0], [0.0, 90.0, 64.0], [0.0, 0.0, 1.0]])
    fix_pos, fix_q = _overview_pose()
    container = _container_walls_boxes()
    # Elevated wrinkled cloth liner already inside the empty container at baseline (z=0.04m > table+0.03m!)
    liner_fold = ((-0.07, 0.07, 0.19, 0.33, 0.0, 0.042), (240, 240, 235))
    obj_init = ((-0.08, -0.02, -0.18, -0.12, 0.0, 0.09), (30, 110, 220))
    obj_dropped_out = ((0.14, 0.20, 0.10, 0.16, 0.0, 0.09), (30, 110, 220))

    v_fix_0 = _render_synthetic_rgbd(
        camera_id="cam_fix",
        observation_id="f0",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=container + [liner_fold, obj_init],
        observation_ns=100,
        camera_role="static",
    )
    v_w_0 = _render_synthetic_rgbd(
        camera_id="cam_w",
        observation_id="w0",
        cam_pos=_overhead_pose(0.0, 0.26, 0.42)[0],
        cam_quat_wxyz=_overhead_pose()[1],
        intrinsics=k_w,
        boxes=container + [liner_fold, obj_init],
        observation_ns=100,
        camera_role="wrist",
    )
    pw0 = v_fix_0.depth_to_world()
    pv, pu = np.where((pw0[..., 0] > -0.07) & (pw0[..., 0] < -0.03) & (pw0[..., 1] > -0.17) & (pw0[..., 1] < -0.13) & (pw0[..., 2] > 0.05))
    uv = (int(np.median(pu)), int(np.median(pv)))

    ev = SpatialRelationEvaluator("liner-scene", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=2)
    ev.register_baseline(
        {"cam_fix": v_fix_0, "cam_w": v_w_0},
        regions={"basket": {"mode": "concave_container", "camera_id": "cam_fix"}},
        entity_bindings={"milk": ("cam_fix", uv)},
    )

    v_fix_1 = _render_synthetic_rgbd(
        camera_id="cam_fix",
        observation_id="f1",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=container + [liner_fold, obj_dropped_out],
        observation_ns=200,
        camera_role="static",
    )
    v_w_1 = _render_synthetic_rgbd(
        camera_id="cam_w",
        observation_id="w1",
        cam_pos=_overhead_pose(0.0, 0.26, 0.42)[0],
        cam_quat_wxyz=_overhead_pose()[1],
        intrinsics=k_w,
        boxes=container + [liner_fold, obj_dropped_out],
        observation_ns=200,
        camera_role="wrist",
    )
    r1 = ev.ingest_observations({"cam_fix": v_fix_1, "cam_w": v_w_1})
    verdict = ev.assess_region_containment("milk", region_id="basket", cursor=r1)
    assert verdict.decision == "no", verdict
    assert verdict.metrics["overhead_delta_above_baseline_cm2"] < 5.0


def test_moving_camera_world_reprojection_and_flat_support_surface():
    """Verify moving-camera continuity (no fixed camera!) and flat support-surface placement (e.g. plate/stove)."""
    k_head = np.array([[150.0, 0.0, 64.0], [0.0, 150.0, 64.0], [0.0, 0.0, 1.0]])
    plate = ((-0.10, 0.10, 0.14, 0.34, 0.0, 0.015), (245, 245, 245))
    cup_init = ((-0.12, -0.05, -0.12, -0.05, 0.0, 0.09), (210, 40, 40))
    distractor = ((0.10, 0.17, -0.12, -0.05, 0.0, 0.08), (40, 180, 70))

    # Pose 1: head camera at (+0.02, 0.05, 0.72) looking down
    v0 = _render_synthetic_rgbd(
        camera_id="head_rgbd",
        observation_id="h0",
        cam_pos=(0.02, 0.05, 0.72),
        cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=k_head,
        boxes=[plate, cup_init, distractor],
        observation_ns=100,
        camera_role="head",
    )
    pw0 = v0.depth_to_world()
    cv_c, cu_c = np.where((pw0[..., 0] > -0.11) & (pw0[..., 0] < -0.06) & (pw0[..., 1] > -0.11) & (pw0[..., 1] < -0.06) & (pw0[..., 2] > 0.05))
    cv_d, cu_d = np.where((pw0[..., 0] > 0.11) & (pw0[..., 0] < 0.16) & (pw0[..., 1] > -0.11) & (pw0[..., 1] < -0.06) & (pw0[..., 2] > 0.05))

    ev = SpatialRelationEvaluator("mobile-head", workspace_bounds_xy_m=(-0.35, 0.35, -0.35, 0.45), patch_radius=2)
    ev.register_baseline(
        {"head_rgbd": v0},
        regions={"plate": {"mode": "support_surface", "camera_id": "head_rgbd", "seed_world_xyz": (0.0, 0.24, 0.015)}},
        entity_bindings={
            "cup": ("head_rgbd", (int(np.median(cu_c)), int(np.median(cv_c)))),
            "distractor": ("head_rgbd", (int(np.median(cu_d)), int(np.median(cv_d)))),
        },
    )
    assert ev.region("plate") is not None and ev.region("plate").mode == "support_surface"

    # Pose 2: head camera MOVED to (-0.05, 0.10, 0.68)! Cup moved onto plate; distractor stayed put.
    cup_on_plate = ((-0.03, 0.04, 0.20, 0.27, 0.015, 0.105), (210, 40, 40))
    v1 = _render_synthetic_rgbd(
        camera_id="head_rgbd",
        observation_id="h1",
        cam_pos=(-0.05, 0.10, 0.68),
        cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=k_head,
        boxes=[plate, cup_on_plate, distractor],
        observation_ns=200,
        camera_role="head",
    )
    r1 = ev.ingest_observations({"head_rgbd": v1})

    # Moving-camera world reprojection detects distractor stationary & cup vacated!
    c_dist = ev.assess_surface_continuity("distractor", cursor=r1)
    c_cup = ev.assess_surface_continuity("cup", cursor=r1)
    assert c_dist.status == "stationary", c_dist
    assert c_dist.metrics["continuity_mode"] == "world_reprojection"
    assert c_cup.status == "vacated", c_cup

    # World-frame heightfield diff confirms cup is now on the flat plate!
    on_plate = ev.assess_region_containment("cup", region_id="plate", cursor=r1)
    assert on_plate.relation == "on_support_surface"
    assert on_plate.decision == "yes", on_plate


def test_approach_corridor_clearance_clear_blocked_and_unobserved():
    """Verify 3D cylindrical approach corridor checking for bounded navigation / arm approach."""
    k_cam = np.array([[140.0, 0.0, 64.0], [0.0, 140.0, 64.0], [0.0, 0.0, 1.0]])
    # Camera overhead looking down at table z=0
    v_clear = _render_synthetic_rgbd(
        camera_id="head",
        observation_id="c0",
        cam_pos=(0.0, 0.0, 0.80),
        cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=k_cam,
        boxes=[],
        observation_ns=100,
        camera_role="head",
    )
    ev = SpatialRelationEvaluator("approach-scene")
    r_clear = ev.ingest_observations({"head": v_clear})
    res_clear = ev.assess_approach_clearance(
        (-0.20, 0.0, 0.20), (0.20, 0.0, 0.20), cursor=r_clear, corridor_radius_m=0.02, step_m=0.04
    )
    assert res_clear.decision == "clear", res_clear
    assert res_clear.requested_distance_m == pytest.approx(.40)
    assert res_clear.max_safe_distance_m == pytest.approx(.36)
    assert res_clear.metrics["unsampled_terminal_distance_m"] == pytest.approx(.04)

    # Place tall obstacle pillar at x=0.0, y=0.0, z in [0, 0.30] blocking corridor midway!
    pillar = ((-0.04, 0.04, -0.04, 0.04, 0.0, 0.30), (150, 90, 40))
    v_blocked = _render_synthetic_rgbd(
        camera_id="head",
        observation_id="c1",
        cam_pos=(0.0, 0.0, 0.80),
        cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=k_cam,
        boxes=[pillar],
        observation_ns=200,
        camera_role="head",
    )
    r_blocked = ev.ingest_observations({"head": v_blocked})
    res_blocked = ev.assess_approach_clearance(
        (-0.20, 0.0, 0.20), (0.20, 0.0, 0.20), cursor=r_blocked, corridor_radius_m=0.02, step_m=0.02, safety_margin_m=0.03
    )
    assert res_blocked.decision == "blocked", res_blocked
    assert res_blocked.first_obstacle_xyz_m is not None
    witness = res_blocked.metrics["first_blocking_surface"]
    assert np.allclose(res_blocked.first_obstacle_xyz_m, v_blocked.backproject_pixel(*witness["pixel_xy"]))
    assert not np.allclose(res_blocked.first_obstacle_xyz_m,res_blocked.metrics["first_blocking_sample"]["xyz_m"])
    assert 0.08 <= res_blocked.max_safe_distance_m <= 0.16

    # Missing depth over corridor -> explicitly unknown with ReobservationHint!
    v_missing = _render_synthetic_rgbd(
        camera_id="head",
        observation_id="c2",
        cam_pos=(0.0, 0.0, 0.80),
        cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=k_cam,
        boxes=[],
        zero_depth_rect=(0, 0, 128, 128),
        observation_ns=300,
        camera_role="head",
    )
    r_missing = ev.ingest_observations({"head": v_missing})
    res_missing = ev.assess_approach_clearance((-0.20, 0.0, 0.20), (0.20, 0.0, 0.20), cursor=r_missing)
    assert res_missing.decision == "unknown" and res_missing.reobservation_hint is not None


@pytest.mark.parametrize("explicit_bind", [True, False])
def test_two_cursor_retention_requires_observed_motion_of_bound_patch(explicit_bind):
    from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
    from evidencescene.server import SceneService
    from evidencescene import (
        EffectorState,
        GraspRetentionCheck,
        RobotState,
        SceneClient,
    )

    scene = SceneClient.in_process(SceneService()).open_scene("observed_motion")
    texture = np.random.default_rng(340).integers(30, 220, (9, 9, 3), dtype=np.uint8)
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = .65
    K = np.array([[100., 0., 40.], [0., 100., 30.], [0., 0., 1.]])
    second_texture = np.random.default_rng(52).integers(80, 150, (13, 13, 3), dtype=np.uint8)
    def ingest(tick, target_u, eff_u, *, duplicate=False, mask=False, jaw_only=False, claimed_hold=False, pose_observed=True, second_patch=False):
        depth = np.full((60, 80), .65, dtype=np.float32)
        rgb = np.zeros((60, 80, 3), dtype=np.uint8)
        excluded = np.zeros((60, 80), dtype=bool)
        for u in [target_u, 65 if duplicate else None]:
            if u is None:
                continue
            depth[21:40, u-9:u+10] = .50
            rgb[26:35, u-4:u+5] = texture
            if mask:
                excluded[26:35, u-4:u+5] = True
        if second_patch:
            # A separate, less contrasted region on the same measured object remains visible.
            depth[21:40, target_u+8:target_u+23] = .50
            rgb[24:37, target_u+9:target_u+22] = second_texture
        frame = CalibratedRGBDFrame(camera_id="fixed", rgb_u8=rgb, depth_m=depth,
            intrinsics_3x3=K, world_from_camera_4x4=camera, exclude_mask=excluded,
            observation_id=f"capture-{tick}", observation_ns=tick, sensor_clock_id="rig")
        pose = np.eye(4)
        pose[:3, 3] = [(eff_u-40)*.005, 0., .16]
        eff = EffectorState(jaw_width_m=.03) if jaw_only else EffectorState(pose_se3=pose, pose_observed=pose_observed)
        if claimed_hold:
            eff = EffectorState(pose_se3=pose, held_entity_id="part")
        robot = RobotState(effectors={"tool": eff}, timestamp_ns=tick, clock_id="rig")
        from evidencescene.volumetric import EntityMaskHint2D
        hints = [] if target_u is None or explicit_bind else [
            EntityMaskHint2D("fixed", mask_bool_hw=depth < .55, entity_id_hint="part", concept_label="part",
                             observed_instance_mask=True)
        ]
        return scene.writer.ingest_frames([frame], robot_state=robot, mask_hints=hints).cursor
    ingest(100, None, 32)
    baseline = ingest(200, 32, 32)
    if explicit_bind:
        baseline = scene.writer.bind_entity("part", "fixed", (32, 30)).cursor
    query = GraspRetentionCheck(entity_id="part", reference_id="tool", compare_against_cursor=baseline,
                                require_observed_comotion=True)
    for after, expected in [
        (ingest(300, 40, 40), "yes"),
        (ingest(400, 32, 40), "no"),
        (ingest(500, 32, 32), "unknown"),
        (ingest(600, 40, 40, duplicate=True), "unknown"),
        (ingest(700, 40, 40, mask=True, claimed_hold=True), "unknown"),
        (ingest(800, 40, 40, jaw_only=True), "unknown"),
        (ingest(900, 40, 40, pose_observed=False), "unknown"),
    ]:
        result = scene.queries.verify(query, at_cursor=after, effector_id="tool")
        assert result.status == expected, result.to_dict()
        if expected == "unknown":
            assert result.reobservation_hint is not None

    if not explicit_bind:
        start = ingest(1000, 32, 46, second_patch=True)
        end = ingest(1100, 40, 54, mask=True, second_patch=True)
        measured = scene.queries.verify(replace(query, compare_against_cursor=start), at_cursor=end, effector_id="tool")
        assert measured.status == "yes", (measured.reason, measured.metrics)
        assert len(set(measured.metrics["observation_ids"])) == 2


def test_rgbd_feature_motion_requires_independent_exposures_and_owned_surfaces():
    from types import SimpleNamespace
    from evidencescene.spatial_relations.patch_correspondence import measured_surface_mask, observed_feature_comotion, owned_surface
    from evidencescene.volumetric.clearance_primitives import _pack_voxel_keys

    texture = np.random.default_rng(74).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    surfaces = {}
    owners = {}

    def observe(revision, shift):
        rgb = np.zeros((100, 140, 3), dtype=np.uint8)
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        mask[16:80, 20+shift:84+shift] = True
        rgb[mask] = texture.reshape(-1, 3)
        view = CalibratedCameraObservation(
            camera_id="fixed", observation_id=str(revision), observation_ns=revision, sensor_clock_id="camera",
            rgb=rgb, depth_m=np.where(mask, 0.5, 0.8), intrinsics_matrix=np.array([[200, 0, 70], [0, 200, 50], [0, 0, 1]]),
            camera_position_m=(0, 0, 0), camera_quaternion_wxyz=(1, 0, 0, 0), camera_convention="opencv",
            observed_entity_masks={"part": mask},
        )
        pose = np.eye(4)
        pose[0, 3] = shift * 0.5 / 200
        eff = {"pose_se3": pose, "pose_clock_id": "camera", "pose_timestamp_ns": revision}
        pts = view.depth_to_world()[mask]
        surfaces[revision] = {"part": pts}
        owners[revision] = {"part": np.unique(_pack_voxel_keys(np.floor(pts / .008)))}
        state = SimpleNamespace(visibility="verified", is_residual=False, metrics={})
        snapshot = SimpleNamespace(entity_states_3d={"part": state}, robot_states={"bot": {"effectors": {"arm": eff}}})
        return SimpleNamespace(cursor=revision, views={"fixed": view}, snapshot=snapshot)

    a, b = observe(1, 0), observe(2, 12)
    field = SimpleNamespace(voxel_size_m=.008, snapshot_entity_surface_points=surfaces.get,
                            snapshot_entity_voxel_keys=owners.get)
    runtime = SimpleNamespace(resolve_clearance_field_for_cursor=lambda cur: (field, cur))
    def measure():
        return observed_feature_comotion(runtime, a, b, "part", "bot", "arm", .005, 4)
    surface = owned_surface(runtime, b, "part")
    observed = b.views["fixed"]
    recovered = measured_surface_mask(observed, surface, .005)
    np.testing.assert_array_equal(recovered, observed.observed_entity_masks["part"])
    occluding_depth = observed.depth_m.copy()
    occluding_depth[30:40, 50:60] -= .025
    hidden = measured_surface_mask(replace(observed, depth_m=occluding_depth), surface, .005)
    assert not hidden[30:40, 50:60].any()
    assert measure()["comoving_surface_points"] >= 3
    eff = b.snapshot.robot_states["bot"]["effectors"]["arm"]
    eff["pose_timestamp_ns"] = 1
    assert measure() is None
    eff["pose_timestamp_ns"] = 2
    eff["pose_se3"][0, 3] = 0
    assert measure() is None
    eff["pose_se3"][0, 3] = .03
    owners[2]["neighbor"] = owners[2]["part"]
    assert measure() is None
