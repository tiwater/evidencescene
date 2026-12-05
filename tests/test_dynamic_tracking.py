"""Unit, disturbance-resilience, and latency tests for EvidenceScene v3.4 dynamic tracking."""

from __future__ import annotations

import numpy as np

from evidencescene.dynamic_tracking import DynamicEntityTracker
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    quat_wxyz_to_rotation_matrix,
)


def _render_box_scene(
    *,
    observation_id: str,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    observation_ns: int = 1_000_000_000,
    width: int = 256,
    height: int = 256,
    cam_pos: tuple[float, float, float] = (0.0, 0.0, 0.85),
    cam_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> CalibratedCameraObservation:
    intr = np.array([[280.0, 0.0, width / 2.0], [0.0, 280.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    fx, fy, cx, cy = intr[0, 0], intr[1, 1], intr[0, 2], intr[1, 2]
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
    return CalibratedCameraObservation(
        camera_id="top",
        observation_id=observation_id,
        rgb=rgb,
        depth_m=t_best,
        intrinsics_matrix=intr,
        camera_position_m=cam_pos,
        camera_quaternion_wxyz=cam_quat_wxyz,
        sensor_clock_id="sim",
        observation_ns=observation_ns,
        camera_convention="opengl",
        min_depth_m=0.05,
        max_depth_m=5.0,
        camera_role="static",
    )


def test_dynamic_tracker_stationary_local_move_and_wide_reacquire() -> None:
    """Fast ROI tracker detects stationary -> local push with velocity -> far relocation across table."""
    red_mug = ((-0.12, -0.04, -0.10, -0.02, 0.0, 0.08), (210, 40, 40))
    blue_plate = ((0.06, 0.20, 0.04, 0.18, 0.0, 0.03), (45, 75, 200))

    v0 = _render_box_scene(observation_id="f0", boxes=[red_mug, blue_plate], observation_ns=1_000_000_000)
    tracker = DynamicEntityTracker(workspace_bounds_xy_m=(-0.35, 0.35, -0.35, 0.35), support_plane_z_m=0.0)
    tpl = tracker.register_entity("red mug", {"top": v0}, anchor_xyz_m=(-0.08, -0.06, 0.08))
    assert tpl is not None and tpl.expected_point_count > 50

    # Frame 1: stationary
    v1 = _render_box_scene(observation_id="f1", boxes=[red_mug, blue_plate], observation_ns=1_100_000_000)
    st1 = tracker.track_entity_fast("red mug", {"top": v1})
    assert st1.state == "stationary", st1
    assert st1.position_xyz_m is not None
    assert abs(st1.position_xyz_m[0] - (-0.08)) < 0.015
    assert st1.intruder_detected is False
    assert st1.latency_ms < 25.0

    # Frame 2: pushed +6cm in X over 0.2s -> moved with positive X velocity!
    red_mug_shifted = ((-0.06, 0.02, -0.10, -0.02, 0.0, 0.08), (210, 40, 40))
    v2 = _render_box_scene(observation_id="f2", boxes=[red_mug_shifted, blue_plate], observation_ns=1_300_000_000)
    st2 = tracker.track_entity_fast("red mug", {"top": v2})
    assert st2.state == "moved", st2
    assert st2.position_xyz_m is not None
    assert abs(st2.position_xyz_m[0] - (-0.02)) < 0.015
    assert st2.velocity_xyz_mps is not None and st2.velocity_xyz_mps[0] > 0.15
    assert st2.intruder_detected is False  # Relocated tracked object must NOT trigger false intruder alert!

    # Frame 3: pushed far away (24 cm across table to (-0.18, +0.16)) -> wide workspace re-acquisition!
    red_mug_far = ((-0.22, -0.14, 0.12, 0.20, 0.0, 0.08), (210, 40, 40))
    v3 = _render_box_scene(observation_id="f3", boxes=[red_mug_far, blue_plate], observation_ns=1_600_000_000)
    st3 = tracker.track_entity_fast("red mug", {"top": v3})
    assert st3.state == "moved", st3
    assert st3.position_xyz_m is not None
    assert abs(st3.position_xyz_m[0] - (-0.18)) < 0.020
    assert abs(st3.position_xyz_m[1] - 0.16) < 0.020
    assert st3.metrics.get("search_mode") == "wide_reacquire"


def test_dynamic_intruder_hand_is_masked_and_robot_arm_is_excluded() -> None:
    """Human hand hovering over target triggers occluded_or_interfered without pose hijack; robot arm does not."""
    green_box = ((-0.05, 0.03, -0.04, 0.04, 0.0, 0.07), (40, 185, 65))
    v0 = _render_box_scene(observation_id="h0", boxes=[green_box], observation_ns=1_000_000_000)

    tracker = DynamicEntityTracker(workspace_bounds_xy_m=(-0.35, 0.35, -0.35, 0.35), support_plane_z_m=0.0)
    tracker.register_entity("green box", {"top": v0}, anchor_xyz_m=(-0.01, 0.0, 0.07))

    # Case A: Known robot gripper moves above workspace at (0.15, -0.12, 0.16) -> MUST NOT flag intruder!
    robot_gripper = ((0.11, 0.19, -0.16, -0.08, 0.14, 0.24), (235, 235, 235))
    v_rob = _render_box_scene(observation_id="h_rob", boxes=[green_box, robot_gripper], observation_ns=1_100_000_000)
    intr_rob = tracker.detect_dynamic_intruders({"top": v_rob}, robot_ee_xyz_m=(0.15, -0.12, 0.16))
    assert intr_rob.detected is False, intr_rob

    # Case B: Human hand/forearm enters over the green box (floating at z=0.14..0.24, skin-toned)
    human_hand = ((-0.09, 0.10, -0.07, 0.06, 0.14, 0.24), (220, 175, 145))
    v_hand = _render_box_scene(observation_id="h_hand", boxes=[green_box, human_hand], observation_ns=1_200_000_000)
    st_hand = tracker.track_entity_fast("green box", {"top": v_hand}, robot_ee_xyz_m=(0.15, -0.12, 0.20))
    assert st_hand.intruder_detected is True, st_hand
    assert st_hand.state == "occluded_or_interfered", st_hand
    assert st_hand.position_xyz_m is None  # Must NOT hijack pose onto the human hand!
    assert st_hand.needs_reobservation is True and st_hand.reobservation_hint is not None


def test_in_gripper_snatch_detection_and_relocation_reacquire() -> None:
    """When human snatches object out of moving gripper, tracker flags lost_from_gripper and reacquires it."""
    yellow_can = ((-0.10, -0.02, -0.04, 0.04, 0.0, 0.09), (230, 200, 35))
    v0 = _render_box_scene(observation_id="s0", boxes=[yellow_can], observation_ns=1_000_000_000)

    tracker = DynamicEntityTracker(workspace_bounds_xy_m=(-0.35, 0.35, -0.35, 0.35), support_plane_z_m=0.0)
    tracker.register_entity("yellow can", {"top": v0}, anchor_xyz_m=(-0.06, 0.0, 0.09))
    tracker.mark_in_gripper("yellow can", ee_xyz_m=(-0.06, 0.0, 0.22), observation_ns=1_100_000_000)

    # Frame 1: in-flight transport with gripper securely closed around can (width=4.5cm)
    v_fly = _render_box_scene(observation_id="s1", boxes=[], observation_ns=1_200_000_000)
    st_fly = tracker.track_entity_fast(
        "yellow can",
        {"top": v_fly},
        robot_ee_xyz_m=(0.04, 0.05, 0.24),
        gripper_width_m=0.045,
    )
    assert st_fly.state == "in_gripper", st_fly
    assert st_fly.lost_from_gripper is False

    # Frame 2: human snatches can out of gripper (width drops to 0.0005m) and sets it at (+0.16, -0.14)!
    yellow_can_reloc = ((0.12, 0.20, -0.18, -0.10, 0.0, 0.09), (230, 200, 35))
    v_snatch = _render_box_scene(observation_id="s2", boxes=[yellow_can_reloc], observation_ns=1_300_000_000)
    st_snatch = tracker.track_entity_fast(
        "yellow can",
        {"top": v_snatch},
        robot_ee_xyz_m=(0.06, 0.06, 0.24),
        gripper_width_m=0.0005,
    )
    assert st_snatch.lost_from_gripper is True, st_snatch
    assert st_snatch.state == "moved", st_snatch
    assert st_snatch.position_xyz_m is not None
    assert abs(st_snatch.position_xyz_m[0] - 0.16) < 0.020
    assert abs(st_snatch.position_xyz_m[1] - (-0.14)) < 0.020
    assert st_snatch.reason == "object_lost_from_gripper_reacquired_on_surface"

    # Frame 3: snatched and removed completely from table while human hand is gone -> honest missing!
    tracker.mark_in_gripper("yellow can", ee_xyz_m=(0.16, -0.14, 0.22), observation_ns=1_400_000_000)
    v_gone = _render_box_scene(observation_id="s3", boxes=[], observation_ns=1_500_000_000)
    st_gone = tracker.track_entity_fast(
        "yellow can",
        {"top": v_gone},
        robot_ee_xyz_m=(0.10, -0.05, 0.24),
        gripper_width_m=0.0004,
    )
    assert st_gone.lost_from_gripper is True
    assert st_gone.state == "missing"
    assert st_gone.needs_reobservation is True


def test_register_from_evaluator_and_fast_path_latency() -> None:
    """Seeding tracker directly from SpatialRelationEvaluator runs in single-digit ms per step."""
    purple_cup = ((-0.08, 0.00, -0.04, 0.04, 0.0, 0.085), (150, 45, 190))
    v0 = _render_box_scene(observation_id="e0", boxes=[purple_cup], observation_ns=2_000_000_000)
    u, v, _ = v0.project_world_to_pixel((-0.04, 0.0, 0.085))
    ev = SpatialRelationEvaluator("dyn-eval", workspace_bounds_xy_m=(-0.35, 0.35, -0.35, 0.35), patch_radius=1)
    r0 = ev.register_baseline({"top": v0}, entity_bindings={"purple cup": ("top", (int(round(u)), int(round(v))))})

    tracker = DynamicEntityTracker(workspace_bounds_xy_m=(-0.35, 0.35, -0.35, 0.35))
    tpls = tracker.register_from_evaluator(ev, ["purple cup"], cursor=r0)
    assert "purple cup" in tpls

    latencies = []
    for idx in range(5):
        vi = _render_box_scene(observation_id=f"e_{idx+1}", boxes=[purple_cup], observation_ns=2_050_000_000 + idx * 50_000_000)
        verdict = tracker.track_entity_fast("purple cup", {"top": vi})
        assert verdict.state == "stationary"
        latencies.append(verdict.latency_ms)
    assert float(np.median(latencies)) < 15.0, latencies
