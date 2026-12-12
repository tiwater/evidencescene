"""Plane-2 contract tests for dual-hypothesis pre-confirmation probe clearance & atomic attachment reconciliation.

Covers all 7 architectural acceptance classes plus robot-occluded per-axis OBB & handle non-split physics:
  1. Observed guarded separation clears (including occluded handle curve retained from prior exposure),
     and unconfirmed probe travel is strictly capped at <= 0.12 m before re-observation.
  2. Wrong target blocks (when touching another object) or fails closed (when touching nothing).
  3. Foreign obstacle strictly inside target OBB blocks (zero OBB carving, both masked and unmasked).
  4. Increased penetration into stationary target and descending into support both block.
  5. Ambiguous (`label_ambiguity=True` or multi-candidate), slipping, and unilateral pushing fail closed;
     synchronized pulling/lifting co-motion atomically commits `held_by_effector`, is idempotent,
     and leaves `query_scene_delta` strictly read-only.
  6. Stale (non-monotonic timestamp), replayed (`observation_id` reuse), or unsynchronized robot pose
     receipts are rejected and never trigger attachment transitions.
  7. Open-jaw release, explicit release (`held_entity_id=None`), and scene `reset()` cleanly invalidate
     `held_by_effector` and clear prior epoch attachment/voxel state.
  8. Robot-occluded per-axis OBB preservation & exact prior-surface handle reclaim prevent spurious
     `res_*` handle splits even when another axis grows slightly while the occluded axis shrinks.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pytest

from tests._scene_helpers import assert_unverified_contact

from evidencescene import (
    EffectorSpec,
    EffectorState,
    IngestConfig,
    ParallelJawPadCalibration,
    PlaneHint,
    RobotSpec,
    RobotState,
    SceneClient,
    SweptPathQuery,
)
from evidencescene.volumetric.probe_clearance import _signed_box_sdf_points
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneService
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D, OrientedBox3D

from evidencescene.protocol.requests import ContactProposalParams, SceneOpenParams


def _look_at_opencv(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z_axis = t - c
    z_axis /= np.linalg.norm(z_axis)
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = c
    return T


def _render_scene_frame(
    camera_id: str,
    cam_pos: Sequence[float],
    target: Sequence[float],
    *,
    boxes: Sequence[dict[str, Any]],
    width: int = 220,
    height: int = 160,
    fx: float = 220.0,
    fy: float = 220.0,
    table_z: float = 0.90,
    table_rgb: tuple[int, int, int] = (145, 142, 138),
    observation_ns: int = 1_000_000_000,
    observation_id: str = "obs_0",
    clock_id: str = "sim_clk",
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Exact analytic raycast RGB-D frame renderer with per-box ground-truth visibility masks."""
    T_wc = _look_at_opencv(cam_pos, target)
    cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    dirs_w = dirs_cam @ T_wc[:3, :3].T
    orig = T_wc[:3, 3]

    best_t = np.full((height, width), np.inf, dtype=np.float64)
    best_id = np.full((height, width), -1, dtype=np.int32)
    rgb = np.full((height, width, 3), table_rgb, dtype=np.uint8)

    # Tabletop horizontal plane hit
    dz = dirs_w[..., 2]
    plane_ok = dz < -1e-6
    t_plane = np.where(plane_ok, (float(table_z) - orig[2]) / np.where(plane_ok, dz, -1.0), np.inf)
    hit_plane = plane_ok & (t_plane > 0.05) & (t_plane < 3.5)
    best_t = np.where(hit_plane, t_plane, best_t)

    # Axis-aligned boxes with optional deterministic texture pattern
    for bi, box in enumerate(boxes):
        b_lo = np.asarray(box["lo"], dtype=np.float64)
        b_hi = np.asarray(box["hi"], dtype=np.float64)
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        t0 = (b_lo - orig) * inv_d
        t1 = (b_hi - orig) * inv_d
        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < best_t) & (tmin < 3.5)
        if np.any(hit):
            best_t = np.where(hit, tmin, best_t)
            best_id = np.where(hit, bi, best_id)
            base_c = np.asarray(box["rgb"], dtype=np.int32)
            if box.get("textured"):
                hit_pts = orig[None, None, :] + dirs_w * np.where(hit, tmin, 0.0)[..., None]
                pat = (
                    ((np.floor(hit_pts[..., 0] * 140.0).astype(np.int32) + np.floor(hit_pts[..., 1] * 140.0).astype(np.int32)
                      + np.floor(hit_pts[..., 2] * 140.0).astype(np.int32)) & 1) * 45
                    - 22
                )
                col = np.clip(base_c[None, None, :] + pat[..., None], 0, 255).astype(np.uint8)
                rgb = np.where(hit[..., None], col, rgb)
            else:
                rgb = np.where(hit[..., None], base_c.astype(np.uint8), rgb)

    # Convert ray parameter t (along camera z_cam=1 ray) directly to camera-Z depth
    depth_m = np.where(np.isfinite(best_t), best_t, np.nan).astype(np.float32)
    masks: dict[str, np.ndarray] = {}
    for bi, box in enumerate(boxes):
        masks[str(box["id"])] = best_id == bi

    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        observation_id=observation_id,
        sensor_clock_id=clock_id,
        observation_ns=int(observation_ns),
        mount="fixed",
        pose_source="calibrated_known",
    )
    return frame, masks


def _se3_trans(xyz: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def _make_robot_spec(max_jaw: float = 0.08) -> RobotSpec:
    return RobotSpec(
        robot_id="arm0",
        effectors={
            "ee0": EffectorSpec(
                max_jaw_width_m=max_jaw,
                tool_capsules_local=(Capsule3D((-0.08, 0.0, 0.0), (0.0, 0.0, 0.0), 0.020),),
            )
        },
    )


def _make_calibrated_robot_spec(
    max_jaw: float = 0.08,
    *,
    pad_width_y_m: float = 0.026,
    pad_length_z_m: float = 0.044,
    finger_thickness_m: float = 0.012,
    contact_tol_m: float = 0.006,
    tool_capsules_local: tuple[Capsule3D, ...] = (Capsule3D((-0.08, 0.0, 0.0), (0.0, 0.0, 0.0), 0.020),),
) -> RobotSpec:
    return RobotSpec(
        robot_id="arm0",
        effectors={
            "ee0": EffectorSpec(
                max_jaw_width_m=max_jaw,
                tool_capsules_local=tool_capsules_local,
                jaw_pad_calibration=ParallelJawPadCalibration(
                    pad_width_y_m=pad_width_y_m,
                    pad_length_z_m=pad_length_z_m,
                    finger_thickness_m=finger_thickness_m,
                    contact_tol_m=contact_tol_m,
                ),
            )
        },
    )


def _open_scene(name: str, *, robot: RobotSpec | None = None):
    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene(name, SceneOpenParams(robot=robot))
    return svc, client, sc


def _obb_from_dict(d: dict[str, Any]) -> OrientedBox3D:
    return OrientedBox3D(
        center_xyz_m=tuple(float(v) for v in d["center_xyz_m"]),
        extents_xyz_m=tuple(float(v) for v in d["extents_xyz_m"]),
        rotation_3x3=tuple(tuple(float(x) for x in r) for r in d["rotation_3x3"]),
        principal_axis_xyz=tuple(float(v) for v in d["principal_axis_xyz"]),
        up_alignment_cos=float(d["up_alignment_cos"]),
    )


def _vessel_boxes(*, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, z0: float = 0.90) -> list[dict[str, Any]]:
    """Generic handled vessel matching realistic handle + bottom-curve geometry."""
    return [
        {
            "id": "body",
            "lo": (0.510 + dx, 0.205 + dy, z0 + dz),
            "hi": (0.608 + dx, 0.295 + dy, z0 + 0.172 + dz),
            "rgb": (65, 55, 50),
            "textured": True,
        },
        {
            "id": "handle_bar",
            "lo": (0.474 + dx, 0.245 + dy, z0 + 0.053 + dz),
            "hi": (0.486 + dx, 0.257 + dy, z0 + 0.115 + dz),
            "rgb": (190, 195, 200),
        },
        {
            "id": "handle_bottom",
            "lo": (0.480 + dx, 0.244 + dy, z0 + 0.020 + dz),
            "hi": (0.512 + dx, 0.256 + dy, z0 + 0.036 + dz),
            "rgb": (70, 68, 65),
        },
        {
            "id": "handle_top",
            "lo": (0.480 + dx, 0.244 + dy, z0 + 0.112 + dz),
            "hi": (0.512 + dx, 0.256 + dy, z0 + 0.126 + dz),
            "rgb": (70, 68, 65),
        },
    ]


def test_01_observed_guarded_separation_clear_and_prefix_cap() -> None:
    """Arch Class 1: guarded separation clears (incl. occluded handle curve retained from s0) & caps unconfirmed prefix <= 0.12 m."""
    svc, client, sc = _open_scene("probe_class_1", robot=_make_robot_spec())
    try:
        boxes_s0 = _vessel_boxes()
        f0, m0 = _render_scene_frame(
            "cam_front",
            (0.08, -0.05, 1.32),
            (0.52, 0.25, 0.98),
            boxes=boxes_s0,
            observation_ns=1_000_000_000,
            observation_id="obs_s0_front",
        )
        f0_side, m0_side = _render_scene_frame(
            "cam_side",
            (0.45, -0.22, 1.24),
            (0.52, 0.25, 0.98),
            boxes=boxes_s0,
            observation_ns=1_000_000_000,
            observation_id="obs_s0_side",
        )
        full_m0 = m0["body"] | m0["handle_bar"] | m0["handle_bottom"] | m0["handle_top"]
        full_m0_side = m0_side["body"] | m0_side["handle_bar"] | m0_side["handle_bottom"] | m0_side["handle_top"]
        sc.writer.ingest_frames(
            [f0, f0_side],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=full_m0, entity_id_hint="vessel", concept_label="vessel"),
                EntityMaskHint2D(camera_id="cam_side", mask_bool_hw=full_m0_side, entity_id_hint="vessel", concept_label="vessel"),
            ],
        )

        # s1: gripper approaches & closes on handle bar; 2D mask drops handle_bar AND handle_bottom,
        # while an unmasked finger capsule sits right at the handle and occludes handle_bottom!
        gripper_box = {
            "id": "gripper_vis",
            "lo": (0.435, 0.232, 0.955),
            "hi": (0.476, 0.268, 0.995),
            "rgb": (90, 95, 105),
        }
        boxes_s1 = [*boxes_s0, gripper_box]
        f1, m1 = _render_scene_frame(
            "cam_front",
            (0.08, -0.05, 1.32),
            (0.52, 0.25, 0.98),
            boxes=boxes_s1,
            observation_ns=2_000_000_000,
            observation_id="obs_s1_front",
        )
        f1_side, m1_side = _render_scene_frame(
            "cam_side",
            (0.45, -0.22, 1.24),
            (0.52, 0.25, 0.98),
            boxes=boxes_s1,
            observation_ns=2_000_000_000,
            observation_id="obs_s1_side",
        )
        # Mask drops BOTH handle_bar and handle_bottom (simulating close-up SAM split at s1!)
        body_only_m1 = m1["body"] | m1["handle_top"]
        body_only_m1_side = m1_side["body"] | m1_side["handle_top"]
        t0_tcp = np.array([0.468, 0.251, 0.972], dtype=np.float64)
        robot_cap_s1 = Capsule3D((0.40, 0.251, 0.972), (0.468, 0.251, 0.972), 0.018)
        sc.writer.ingest_frames(
            [f1, f1_side],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0",
                timestamp_ns=2_000_000_000,
                clock_id="sim_clk",
                link_capsules_world=(robot_cap_s1,),
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0_tcp), jaw_width_m=0.025)},
            ),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=body_only_m1, entity_id_hint="vessel", concept_label="vessel"),
                EntityMaskHint2D(camera_id="cam_side", mask_bool_hw=body_only_m1_side, entity_id_hint="vessel", concept_label="vessel"),
            ],
        )

        ents = sc.queries.entities().entity_states_3d
        assert "vessel" in ents
        # No spurious residual split off for the handle bar!
        res_near_handle = [
            eid for eid, st in ents.items()
            if eid.startswith("res_") and float(np.linalg.norm(np.array(st["obb"]["center_xyz_m"]) - np.array([0.480, 0.251, 0.984]))) < 0.06
        ]
        assert not res_near_handle, f"Spurious handle residual split off: {res_near_handle}"

        # Guarded separation diag_lift_out: [-0.09, 0.0, +0.025] (length ~0.0934 m <= 0.12 m)
        tool_cap = Capsule3D((-0.07, 0.0, 0.0), (0.012, 0.0, 0.0), 0.018)
        wp0 = _se3_trans(t0_tcp)
        wp1 = _se3_trans(t0_tcp + np.array([-0.09, 0.0, 0.025]))
        vessel_obb = _obb_from_dict(ents["vessel"]["obb"])

        # A) With explicit held_obb + default exclude_initial_held_volume=True
        v_short = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(wp0, wp1),
                tool_capsule=tool_cap,
                held_obb=vessel_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="vessel",
                exclude_support_plane_m=0.018,
                safety_margin_m=0.006,
            ),
            robot_id="arm0",
            effector_id="ee0",
        )
        assert v_short.status == "clear", v_short.to_dict()
        assert v_short.safe_travel_distance_m >= 0.090, v_short.to_dict()
        dp = v_short.metrics["dual_hypothesis_probe"]
        assert dp["active"] is True
        assert dp["stationary_branch"]["decision"] == "clear"
        assert dp["carried_branch"]["decision"] == "clear"

        # B) With held_obb=None (auto-derived rigidly from vessel.obb)
        v_auto = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(wp0, wp1),
                tool_capsule=tool_cap,
                proposed_payload_entity_id="vessel",
                exclude_support_plane_m=0.018,
                safety_margin_m=0.006,
            ),
            robot_id="arm0",
            effector_id="ee0",
        )
        assert v_auto.status == "clear", v_auto.to_dict()

        # C) Long unconfirmed path (> 0.12 m, staying strictly inside camera FOV) MUST cap common
        #    certified prefix at <= 0.12 m and return unknown!
        wp_long = _se3_trans(t0_tcp + np.array([-0.15, 0.0, 0.035]))
        v_long = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(wp0, wp_long),
                tool_capsule=tool_cap,
                held_obb=vessel_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="vessel",
                exclude_support_plane_m=0.018,
                safety_margin_m=0.006,
            ),
            robot_id="arm0",
            effector_id="ee0",
        )
        assert v_long.status == "unknown", v_long.to_dict()
        assert v_long.safe_travel_distance_m <= 0.12001, v_long.to_dict()
        assert v_long.safe_travel_distance_m >= 0.115, v_long.to_dict()
        assert v_long.reason == "pre_confirmation_probe_requires_reobservation_after_prefix"
        assert v_long.unknown_cause == "unproven_continuous_clearance"
        assert v_long.metrics["dual_hypothesis_probe"]["prefix_capped_for_reobservation"] is True
    finally:
        client.close()
        svc.shutdown()


def test_02_wrong_target_blocks_or_fails_closed() -> None:
    """Arch Class 2: wrong proposed_payload_entity_id blocks on actual touched entity or fails closed in free air."""
    svc, client, sc = _open_scene("probe_class_2", robot=_make_robot_spec())
    try:
        boxes = [
            {"id": "block_a", "lo": (0.48, 0.12, 0.90), "hi": (0.56, 0.20, 0.99), "rgb": (200, 65, 55)},
            {"id": "block_b", "lo": (0.48, -0.18, 0.90), "hi": (0.56, -0.10, 0.99), "rgb": (55, 110, 210)},
        ]
        f0, m0 = _render_scene_frame(
            "cam_front",
            (0.05, 0.0, 1.35),
            (0.52, 0.0, 0.95),
            boxes=boxes,
            observation_ns=1_000_000_000,
            observation_id="obs_wt_0",
        )
        sc.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["block_a"], entity_id_hint="block_a", concept_label="block_a"),
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["block_b"], entity_id_hint="block_b", concept_label="block_b"),
            ],
        )
        ents = sc.queries.entities().entity_states_3d
        obb_b = _obb_from_dict(ents["block_b"]["obb"])
        tool_cap = Capsule3D((-0.06, 0.0, 0.0), (0.010, 0.0, 0.0), 0.018)

        # Subcase 2a: tool touches block_a, caller mistakenly proposes block_b -> MUST block on block_a at d=0!
        t_on_a = np.array([0.468, 0.16, 0.95], dtype=np.float64)
        v_wrong = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t_on_a), _se3_trans(t_on_a + np.array([-0.08, 0.0, 0.02]))),
                tool_capsule=tool_cap,
                held_obb=obb_b,
                held_obb_frame="world",
                proposed_payload_entity_id="block_b",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_wrong.status == "blocked", v_wrong.to_dict()
        assert v_wrong.blocking_entity_id == "block_a", v_wrong.to_dict()
        assert v_wrong.safe_travel_distance_m == pytest.approx(0.0, abs=1e-4)

        # Subcase 2b: tool in empty free air proposing distant block_b -> MUST fail closed (never clear)!
        t_air = np.array([0.34, 0.0, 1.04], dtype=np.float64)
        v_air = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t_air), _se3_trans(t_air + np.array([-0.06, 0.0, 0.02]))),
                tool_capsule=tool_cap,
                proposed_payload_entity_id="block_b",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_air.status == "unknown", v_air.to_dict()
        assert v_air.safe_travel_distance_m == pytest.approx(0.0, abs=1e-4)
        assert v_air.reason == "proposed_payload_not_in_initial_contact"

        # Subcase 2c: non-existent entity ID -> fails closed
        v_missing = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t_on_a), _se3_trans(t_on_a + np.array([-0.06, 0.0, 0.02]))),
                tool_capsule=tool_cap,
                proposed_payload_entity_id="nonexistent_item",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_missing.status == "unknown", v_missing.to_dict()
        assert v_missing.safe_travel_distance_m == pytest.approx(0.0, abs=1e-4)
    finally:
        client.close()
        svc.shutdown()


def test_03_foreign_obstacle_strictly_inside_target_obb_blocks_zero_obb_carving() -> None:
    """Arch Class 3: foreign obstacle strictly within target OBB blocks (zero OBB carving, masked AND unmasked)."""
    svc, client, sc = _open_scene("probe_class_3", robot=_make_robot_spec())
    try:
        # U-shaped target ("bracket") whose axis-aligned OBB strictly encloses its central interior bay!
        arm_l = {"id": "arm_l", "lo": (0.46, -0.08, 0.90), "hi": (0.60, -0.05, 0.99), "rgb": (70, 120, 180)}
        arm_r = {"id": "arm_r", "lo": (0.46, 0.05, 0.90), "hi": (0.60, 0.08, 0.99), "rgb": (70, 120, 180)}
        arm_back = {"id": "arm_back", "lo": (0.57, -0.05, 0.90), "hi": (0.60, 0.05, 0.99), "rgb": (70, 120, 180)}
        foreign_peg = {"id": "peg", "lo": (0.505, -0.015, 0.90), "hi": (0.535, 0.015, 1.00), "rgb": (220, 60, 45)}

        # Subcase 3a: Single tick with masked bracket + masked foreign peg strictly inside bracket OBB
        f0, m0 = _render_scene_frame(
            "cam_top_oblique",
            (0.18, -0.10, 1.48),
            (0.53, 0.0, 0.95),
            boxes=[arm_l, arm_r, arm_back, foreign_peg],
            observation_ns=1_000_000_000,
            observation_id="obs_obb_0",
        )
        bracket_m0 = m0["arm_l"] | m0["arm_r"] | m0["arm_back"]
        sc.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_top_oblique", mask_bool_hw=bracket_m0, entity_id_hint="bracket", concept_label="bracket"),
                EntityMaskHint2D(camera_id="cam_top_oblique", mask_bool_hw=m0["peg"], entity_id_hint="peg", concept_label="peg"),
            ],
        )
        ents0 = sc.queries.entities().entity_states_3d
        bracket_obb = _obb_from_dict(ents0["bracket"]["obb"])
        peg_center = np.array([[0.520, 0.0, 0.950]], dtype=np.float64)
        peg_sdf = float(_signed_box_sdf_points(peg_center, bracket_obb.center_array(), bracket_obb.rotation_matrix(), 0.5 * bracket_obb.extents_array())[0])
        assert peg_sdf < -0.020, f"Expected peg strictly inside bracket OBB, got sdf={peg_sdf:.4f}"

        tool_cap = Capsule3D((-0.05, 0.0, 0.0), (0.010, 0.0, 0.0), 0.016)
        t0 = np.array([0.452, -0.065, 0.95], dtype=np.float64)
        # Pulling -X +Z sweeps bracket's OBB across the embedded foreign peg -> MUST BLOCK (zero OBB carving!)
        v_masked = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([-0.08, 0.0, 0.02]))),
                tool_capsule=tool_cap,
                held_obb=bracket_obb,
                held_obb_frame="world",
                exclude_initial_held_volume=True,
                proposed_payload_entity_id="bracket",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_masked.status == "blocked", v_masked.to_dict()
        assert v_masked.metrics["dual_hypothesis_probe"]["carried_branch"]["decision"] == "blocked"

        # Subcase 3b: Multi-tick s0 (bracket alone) -> s1 (UNMASKED foreign peg inserted strictly inside bracket s0 OBB!)
        # Neither prior-surface reclaim nor persistent voxel keys may swallow the unmasked foreign peg!
        svc2, client2, sc2 = _open_scene("probe_class_3_unmasked", robot=_make_robot_spec())
        try:
            fa, ma = _render_scene_frame(
                "cam_top_oblique",
                (0.18, -0.10, 1.48),
                (0.53, 0.0, 0.95),
                boxes=[arm_l, arm_r, arm_back],
                observation_ns=1_000_000_000,
                observation_id="obs_u0",
            )
            sc2.writer.ingest_frames(
                [fa],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_top_oblique", mask_bool_hw=(ma["arm_l"] | ma["arm_r"] | ma["arm_back"]), entity_id_hint="bracket", concept_label="bracket"),
                ],
            )
            fb, mb = _render_scene_frame(
                "cam_top_oblique",
                (0.18, -0.10, 1.48),
                (0.53, 0.0, 0.95),
                boxes=[arm_l, arm_r, arm_back, foreign_peg],
                observation_ns=2_000_000_000,
                observation_id="obs_u1",
            )
            # Only bracket is masked; foreign_peg is COMPLETELY UNMASKED!
            sc2.writer.ingest_frames(
                [fb],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_top_oblique", mask_bool_hw=(mb["arm_l"] | mb["arm_r"] | mb["arm_back"]), entity_id_hint="bracket", concept_label="bracket"),
                ],
            )
            ents_b = sc2.queries.entities().entity_states_3d
            bracket_obb_b = _obb_from_dict(ents_b["bracket"]["obb"])
            v_unmasked = sc2.queries.check_clearance(
                SweptPathQuery(
                    waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([-0.08, 0.0, 0.02]))),
                    tool_capsule=tool_cap,
                    held_obb=bracket_obb_b,
                    held_obb_frame="world",
                    exclude_initial_held_volume=True,
                    proposed_payload_entity_id="bracket",
                    exclude_support_plane_m=0.015,
                    safety_margin_m=0.006,
                )
            )
            assert v_unmasked.status == "blocked", v_unmasked.to_dict()
        finally:
            client2.close()
            svc2.shutdown()
    finally:
        client.close()
        svc.shutdown()


def test_04_increased_penetration_and_support_descent_block() -> None:
    """Arch Class 4: moving deeper into stationary target OR descending into support strictly blocks."""
    svc, client, sc = _open_scene("probe_class_4", robot=_make_robot_spec())
    try:
        boxes = [{"id": "block", "lo": (0.48, -0.04, 0.90), "hi": (0.58, 0.04, 0.99), "rgb": (180, 95, 65)}]
        f0, m0 = _render_scene_frame(
            "cam_front",
            (0.05, -0.08, 1.32),
            (0.52, 0.0, 0.95),
            boxes=boxes,
            observation_ns=1_000_000_000,
            observation_id="obs_pen_0",
        )
        sc.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["block"], entity_id_hint="block", concept_label="block"),
            ],
        )
        ents = sc.queries.entities().entity_states_3d
        block_obb = _obb_from_dict(ents["block"]["obb"])
        tool_cap = Capsule3D((-0.06, 0.0, 0.0), (0.012, 0.0, 0.0), 0.016)
        t0 = np.array([0.466, 0.0, 0.95], dtype=np.float64)

        # 4a: Pushing +X deeper INTO stationary target MUST block!
        v_push = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([0.05, 0.0, 0.0]))),
                tool_capsule=tool_cap,
                held_obb=block_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="block",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_push.status == "blocked", v_push.to_dict()
        assert v_push.safe_travel_distance_m <= 0.015, v_push.to_dict()
        assert v_push.metrics["dual_hypothesis_probe"]["stationary_branch"]["decision"] == "blocked"

        # 4b: Descending -Z into support plane MUST block even when exclude_support_plane_m is set!
        v_down = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([-0.04, 0.0, -0.025]))),
                tool_capsule=tool_cap,
                held_obb=block_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="block",
                exclude_support_plane_m=0.020,
                safety_margin_m=0.006,
            )
        )
        assert v_down.status == "blocked", v_down.to_dict()
        assert v_down.metrics["dual_hypothesis_probe"]["carried_branch"]["decision"] == "blocked"
    finally:
        client.close()
        svc.shutdown()


def test_05_ambiguous_slipping_and_pushing_fail_closed_while_pull_lift_commits_atomically() -> None:
    """Arch Class 5: label_ambiguity, multi-candidate, pushing & slip fail closed; pulling/lifting commits atomically & delta stays read-only."""
    # 5a: label_ambiguity=True fails closed on BOTH probe and attachment reconciliation
    svc_amb, cli_amb, sc_amb = _open_scene("probe_class_5a_ambig", robot=_make_robot_spec())
    try:
        blk = [{"id": "blk", "lo": (0.48, -0.05, 0.90), "hi": (0.58, 0.05, 0.99), "rgb": (175, 110, 65), "textured": True}]
        f0, m0 = _render_scene_frame(
            "cam_front", (0.05, 0.0, 1.32), (0.52, 0.0, 0.95), boxes=blk,
            observation_ns=1_000_000_000, observation_id="amb_0",
        )
        ys, xs = np.nonzero(m0["blk"])
        x_mid = int(np.median(xs))
        m_left = m0["blk"].copy()
        m_left[:, x_mid + 2 :] = False
        m_right = m0["blk"].copy()
        m_right[:, : x_mid - 2] = False
        t0 = np.array([0.466, 0.0, 0.95], dtype=np.float64)
        sc_amb.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0), jaw_width_m=0.030)},
            ),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_left, entity_id_hint="blk_l", concept_label="blk"),
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_right, entity_id_hint="blk_r", concept_label="blk"),
            ],
        )
        ents_a = sc_amb.queries.entities().entity_states_3d
        assert ents_a["blk_l"]["label_ambiguity"] is True

        v_amb = sc_amb.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([-0.08, 0.0, 0.025]))),
                tool_capsule=Capsule3D((-0.06, 0.0, 0.0), (0.012, 0.0, 0.0), 0.016),
                proposed_payload_entity_id="blk_l",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_amb.status == "unknown", v_amb.to_dict()
        assert v_amb.reason == "proposed_payload_unverified_or_ambiguous"
        assert v_amb.safe_travel_distance_m == pytest.approx(0.0, abs=1e-4)
    finally:
        cli_amb.close()
        svc_amb.shutdown()

    # 5b: Multi-candidate co-motion (two blocks moving together beside effector) MUST fail closed!
    svc_mc, cli_mc, sc_mc = _open_scene("probe_class_5b_multi", robot=_make_robot_spec())
    try:
        b0 = [
            {"id": "cand_1", "lo": (0.48, -0.055, 0.90), "hi": (0.56, -0.005, 0.99), "rgb": (200, 75, 55), "textured": True},
            {"id": "cand_2", "lo": (0.48, 0.005, 0.90), "hi": (0.56, 0.055, 0.99), "rgb": (65, 130, 210), "textured": True},
        ]
        f0, m0 = _render_scene_frame(
            "cam_front", (0.05, 0.0, 1.32), (0.52, 0.0, 0.96), boxes=b0,
            observation_ns=1_000_000_000, observation_id="mc_0",
        )
        t0 = np.array([0.468, 0.0, 0.95], dtype=np.float64)
        sc_mc.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0), jaw_width_m=0.030)},
            ),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["cand_1"], entity_id_hint="cand_1", concept_label="cand_1"),
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["cand_2"], entity_id_hint="cand_2", concept_label="cand_2"),
            ],
        )
        delta = np.array([-0.07, 0.0, 0.03], dtype=np.float64)
        b1 = [
            {"id": "cand_1", "lo": (0.48 + delta[0], -0.055, 0.90 + delta[2]), "hi": (0.56 + delta[0], -0.005, 0.99 + delta[2]), "rgb": (200, 75, 55), "textured": True},
            {"id": "cand_2", "lo": (0.48 + delta[0], 0.005, 0.90 + delta[2]), "hi": (0.56 + delta[0], 0.055, 0.99 + delta[2]), "rgb": (65, 130, 210), "textured": True},
        ]
        f1, m1 = _render_scene_frame(
            "cam_front", (0.05, 0.0, 1.32), (0.52, 0.0, 0.96), boxes=b1,
            observation_ns=2_000_000_000, observation_id="mc_1",
        )
        sc_mc.writer.ingest_frames(
            [f1],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=2_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + delta), jaw_width_m=0.030)},
            ),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m1["cand_1"], entity_id_hint="cand_1", concept_label="cand_1"),
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m1["cand_2"], entity_id_hint="cand_2", concept_label="cand_2"),
            ],
        )
        snap_mc = sc_mc.queries.snapshot()
        assert snap_mc.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert all(lc.get("state") != "held_by_effector" for lc in snap_mc.entity_lifecycles.values())
    finally:
        cli_mc.close()
        svc_mc.shutdown()

    # 5c: Unilateral tabletop pushing (+X from outside, delta_z=0) MUST fail closed;
    # 5d: Calibrated bilateral pad grasp + guarded lift/pull atomically commits held_by_effector!
    svc_p, cli_p, sc_p = _open_scene("probe_class_5c_push", robot=_make_calibrated_robot_spec(max_jaw=0.08))
    try:
        def _render_bilateral_pair(boxes_cur: list[dict[str, Any]], *, obs_ns: int, prefix: str):
            fl, ml = _render_scene_frame(
                "cam_left", (0.16, -0.22, 1.24), (0.52, 0.0, 0.94), boxes=boxes_cur,
                width=240, height=180, fx=260.0, fy=260.0,
                observation_ns=obs_ns, observation_id=f"{prefix}_l",
            )
            fr, mr = _render_scene_frame(
                "cam_right", (0.88, -0.22, 1.24), (0.52, 0.0, 0.94), boxes=boxes_cur,
                width=240, height=180, fx=260.0, fy=260.0,
                observation_ns=obs_ns, observation_id=f"{prefix}_r",
            )
            return [fl, fr], [
                EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=ml["crate"], entity_id_hint="crate", concept_label="crate"),
                EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=mr["crate"], entity_id_hint="crate", concept_label="crate"),
            ]

        # 30 mm-wide (along TCP +X jaw axis) x 24 mm x 70 mm block resting on z=0.90
        blk0 = [{"id": "crate", "lo": (0.505, -0.012, 0.90), "hi": (0.535, 0.012, 0.97), "rgb": (195, 130, 55), "textured": True}]
        t_push0 = np.array([0.485, 0.0, 0.935], dtype=np.float64)
        frames0, hints0 = _render_bilateral_pair(blk0, obs_ns=1_000_000_000, prefix="push_0")
        sc_p.writer.ingest_frames(
            frames0,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t_push0), jaw_width_m=0.030)},
            ),
            mask_hints=hints0,
        )
        # Push +0.06 m along +X from outside the block (unilateral, delta_z=0, no bilateral pad contact)
        dp_push = np.array([0.06, 0.0, 0.0], dtype=np.float64)
        blk1 = [{"id": "crate", "lo": (0.505 + dp_push[0], -0.012, 0.90), "hi": (0.535 + dp_push[0], 0.012, 0.97), "rgb": (195, 130, 55), "textured": True}]
        frames1, hints1 = _render_bilateral_pair(blk1, obs_ns=2_000_000_000, prefix="push_1")
        sc_p.writer.ingest_frames(
            frames1,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=2_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t_push0 + dp_push), jaw_width_m=0.030)},
            ),
            mask_hints=hints1,
        )
        snap_p = sc_p.queries.snapshot()
        assert snap_p.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_p.entity_lifecycles.get("crate", {}).get("state") != "held_by_effector"

        # Now seat calibrated opposing pads bilaterally onto the 30 mm block center (x=0.580) at t=3s,
        # then execute guarded pull+lift ([-0.06, 0, +0.035]) at t=4s -> atomically commits held_by_effector!
        t_grasp0 = np.array([0.520 + dp_push[0], 0.0, 0.935], dtype=np.float64)
        frames1g, hints1g = _render_bilateral_pair(blk1, obs_ns=3_000_000_000, prefix="grasp_1")
        sc_p.writer.ingest_frames(
            frames1g,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=3_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t_grasp0), jaw_width_m=0.030)},
            ),
            mask_hints=hints1g,
        )
        cur_before_pull = sc_p.queries.snapshot().cursor
        dp_pull = np.array([-0.06, 0.0, 0.035], dtype=np.float64)
        blk2 = [
            {
                "id": "crate",
                "lo": (0.505 + dp_push[0] + dp_pull[0], -0.012, 0.90 + dp_pull[2]),
                "hi": (0.535 + dp_push[0] + dp_pull[0], 0.012, 0.97 + dp_pull[2]),
                "rgb": (195, 130, 55),
                "textured": True,
            }
        ]
        frames2, hints2 = _render_bilateral_pair(blk2, obs_ns=4_000_000_000, prefix="pull_2")
        r2 = sc_p.writer.ingest_frames(
            frames2,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=4_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t_grasp0 + dp_pull), jaw_width_m=0.030)},
            ),
            mask_hints=hints2,
        )
        snap_held = sc_p.queries.snapshot()
        assert snap_held.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] == "crate"
        lc_crate = snap_held.entity_lifecycles["crate"]
        assert lc_crate["state"] == "held_by_effector"
        assert lc_crate["reason"] == "reconciled_observed_comotion_and_retention"
        from evidencescene.client.scene_client import Scene
        from evidencescene.protocol.claims import ENTITY, EffectorRef, EntityRef, Holds, PartialMatches

        snap = Scene(sc_p).snapshot()
        eff = EffectorRef("arm0", "ee0")
        ref = EntityRef(sc_p.scene_id, snap.cursor.epoch, "crate")
        fact = snap.evaluate(Holds(eff, ref))
        assert fact.is_supported and fact.evidence[0]["attachment_evidence"]["entity_id"] == "crate"
        members = snap.find(Holds(eff, ENTITY))
        assert isinstance(members, PartialMatches) and ref in members.known_matches
        att_ev = lc_crate["metrics"]["attachment_evidence"]
        assert att_ev["entity_id"] == "crate" and att_ev["effector_id"] == "ee0"
        assert att_ev["exposure_interval_ns"] == [3_000_000_000, 4_000_000_000]
        assert att_ev["bilateral_pad_contact_before"]["ok"] is True
        assert att_ev["bilateral_pad_contact_after"]["ok"] is True
        assert att_ev["after_cursor"] == r2.cursor.to_dict()

        # Verify scene changes/delta query stays strictly read-only (does not mutate cursor or lifecycle)
        delta_rec = sc_p.queries.changes(before_cursor=cur_before_pull)
        assert delta_rec.cursor == snap_held.cursor
        assert sc_p.queries.snapshot().cursor == snap_held.cursor

        # Idempotent on static re-observation at same pose
        frames2_rep, hints2_rep = _render_bilateral_pair(blk2, obs_ns=5_000_000_000, prefix="pull_2_static")
        sc_p.writer.ingest_frames(
            frames2_rep,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=5_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t_grasp0 + dp_pull), jaw_width_m=0.030)},
            ),
            mask_hints=hints2_rep,
        )
        snap_idem = sc_p.queries.snapshot()
        assert snap_idem.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] == "crate"
        assert snap_idem.entity_lifecycles["crate"]["state"] == "held_by_effector"

        # 5e: Observed slip (effector moves -0.08 m away while crate stays stationary) invalidates held_by_effector!
        frames3_slip, hints3_slip = _render_bilateral_pair(blk2, obs_ns=6_000_000_000, prefix="slip_3")
        sc_p.writer.ingest_frames(
            frames3_slip,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=6_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t_grasp0 + dp_pull + np.array([-0.08, 0.0, 0.04])), jaw_width_m=0.030)},
            ),
            mask_hints=hints3_slip,
        )
        snap_slip = sc_p.queries.snapshot()
        assert snap_slip.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_slip.entity_lifecycles["crate"]["state"] != "held_by_effector"
        assert snap_slip.entity_lifecycles["crate"]["reason"].startswith("attachment_invalidated_slip:")
    finally:
        cli_p.close()
        svc_p.shutdown()


def test_06_stale_or_replayed_receipt_rejected() -> None:
    """Arch Class 6: stale non-monotonic timestamps, replayed observation_id, or unsynced/unobserved poses never commit attachment."""
    svc, client, sc = _open_scene("probe_class_6", robot=_make_robot_spec())
    try:
        blk0 = [{"id": "mug", "lo": (0.48, -0.04, 0.90), "hi": (0.56, 0.04, 0.99), "rgb": (70, 145, 195), "textured": True}]
        t0 = np.array([0.465, 0.0, 0.95], dtype=np.float64)
        f0, m0 = _render_scene_frame(
            "cam_front", (0.05, -0.05, 1.32), (0.52, 0.0, 0.95), boxes=blk0,
            observation_ns=1_000_000_000, observation_id="exp_s0",
        )
        sc.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0), jaw_width_m=0.030)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["mug"], entity_id_hint="mug", concept_label="mug")],
        )
        # Advance clock to t=3s with stationary frame
        f_stat, m_stat = _render_scene_frame(
            "cam_front", (0.05, -0.05, 1.32), (0.52, 0.0, 0.95), boxes=blk0,
            observation_ns=3_000_000_000, observation_id="exp_s1_stat",
        )
        sc.writer.ingest_frames(
            [f_stat],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=3_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0), jaw_width_m=0.030)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_stat["mug"], entity_id_hint="mug", concept_label="mug")],
        )

        dp = np.array([-0.08, 0.0, 0.03], dtype=np.float64)
        blk_moved = [{"id": "mug", "lo": (0.48 + dp[0], -0.04, 0.90 + dp[2]), "hi": (0.56 + dp[0], 0.04, 0.99 + dp[2]), "rgb": (70, 145, 195), "textured": True}]

        # 6a: Stale out-of-order timestamp (2s < 3s already committed!) -> REJECTED (raises ValueError or drops)!
        f_stale, m_stale = _render_scene_frame(
            "cam_front", (0.05, -0.05, 1.32), (0.52, 0.0, 0.95), boxes=blk_moved,
            observation_ns=2_000_000_000, observation_id="exp_stale",
        )
        with pytest.raises(ValueError, match="predates"):
            sc.writer.ingest_frames(
                [f_stale],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=2_000_000_000, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp), jaw_width_m=0.030)},
                ),
                mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_stale["mug"], entity_id_hint="mug", concept_label="mug")],
            )
        # Also test non-monotonic equal timestamp (3s == 3s) -> MUST NOT commit attachment!
        f_eq, m_eq = _render_scene_frame(
            "cam_front", (0.05, -0.05, 1.32), (0.52, 0.0, 0.95), boxes=blk_moved,
            observation_ns=3_000_000_000, observation_id="exp_equal_ts",
        )
        sc.writer.ingest_frames(
            [f_eq],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=3_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp), jaw_width_m=0.030)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_eq["mug"], entity_id_hint="mug", concept_label="mug")],
        )
        assert sc.queries.snapshot().robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None

        # 6b: Replayed observation_id ("exp_s0") even with newer timestamp (4s) -> REJECTED!
        f_replay, m_replay = _render_scene_frame(
            "cam_front", (0.05, -0.05, 1.32), (0.52, 0.0, 0.95), boxes=blk_moved,
            observation_ns=4_000_000_000, observation_id="exp_s0",
        )
        sc.writer.ingest_frames(
            [f_replay],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=4_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp), jaw_width_m=0.030)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_replay["mug"], entity_id_hint="mug", concept_label="mug")],
        )
        assert sc.queries.snapshot().robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None

        # 6c: Unsynchronized RobotState timestamp (5s frame vs 4.5s robot) & pose_observed=False -> REJECTED!
        f_unsync, m_unsync = _render_scene_frame(
            "cam_front", (0.05, -0.05, 1.32), (0.52, 0.0, 0.95), boxes=blk_moved,
            observation_ns=5_000_000_000, observation_id="exp_unsync",
        )
        sc.writer.ingest_frames(
            [f_unsync],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=4_500_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp), jaw_width_m=0.030)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_unsync["mug"], entity_id_hint="mug", concept_label="mug")],
        )
        assert sc.queries.snapshot().robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None

        f_unobs, m_unobs = _render_scene_frame(
            "cam_front", (0.05, -0.05, 1.32), (0.52, 0.0, 0.95), boxes=blk_moved,
            observation_ns=6_000_000_000, observation_id="exp_unobs",
        )
        sc.writer.ingest_frames(
            [f_unobs],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=6_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp), jaw_width_m=0.030, pose_observed=False)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_unobs["mug"], entity_id_hint="mug", concept_label="mug")],
        )
        assert sc.queries.snapshot().robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
    finally:
        client.close()
        svc.shutdown()


def test_07_release_open_jaw_and_reset_cleanly_invalidate_held_by_effector() -> None:
    """Arch Class 7: open-jaw release (even before retract), explicit release, and reset() cleanly invalidate held_by_effector."""
    svc, client, sc = _open_scene("probe_class_7", robot=_make_calibrated_robot_spec(max_jaw=0.08))
    try:
        def _render_jar_pair(boxes_cur: list[dict[str, Any]], *, obs_ns: int, prefix: str):
            fl, ml = _render_scene_frame(
                "cam_left", (0.16, -0.22, 1.24), (0.52, 0.0, 0.94), boxes=boxes_cur,
                width=240, height=180, fx=260.0, fy=260.0,
                observation_ns=obs_ns, observation_id=f"{prefix}_l",
            )
            fr, mr = _render_scene_frame(
                "cam_right", (0.88, -0.22, 1.24), (0.52, 0.0, 0.94), boxes=boxes_cur,
                width=240, height=180, fx=260.0, fy=260.0,
                observation_ns=obs_ns, observation_id=f"{prefix}_r",
            )
            return [fl, fr], [
                EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=ml["jar"], entity_id_hint="jar", concept_label="jar"),
                EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=mr["jar"], entity_id_hint="jar", concept_label="jar"),
            ]

        blk0 = [{"id": "jar", "lo": (0.505, -0.012, 0.90), "hi": (0.535, 0.012, 0.97), "rgb": (80, 165, 95), "textured": True}]
        t0 = np.array([0.520, 0.0, 0.935], dtype=np.float64)
        f0s, h0s = _render_jar_pair(blk0, obs_ns=1_000_000_000, prefix="rel_0")
        sc.writer.ingest_frames(
            f0s,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0), jaw_width_m=0.030)},
            ),
            mask_hints=h0s,
        )
        dp = np.array([-0.06, 0.0, 0.030], dtype=np.float64)
        blk1 = [{"id": "jar", "lo": (0.505 + dp[0], -0.012, 0.90 + dp[2]), "hi": (0.535 + dp[0], 0.012, 0.97 + dp[2]), "rgb": (80, 165, 95), "textured": True}]
        f1s, h1s = _render_jar_pair(blk1, obs_ns=2_000_000_000, prefix="rel_1")
        sc.writer.ingest_frames(
            f1s,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=2_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp), jaw_width_m=0.030)},
            ),
            mask_hints=h1s,
        )
        assert sc.queries.snapshot().entity_lifecycles["jar"]["state"] == "held_by_effector"

        # 7a: Open jaws wide (0.030 -> 0.080 >= 0.90 * max_jaw) at SAME pose -> immediately invalidates!
        f2s, h2s = _render_jar_pair(blk1, obs_ns=3_000_000_000, prefix="rel_2_open")
        sc.writer.ingest_frames(
            f2s,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=3_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp), jaw_width_m=0.080)},
            ),
            mask_hints=h2s,
        )
        snap_open = sc.queries.snapshot()
        assert snap_open.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_open.entity_lifecycles["jar"]["state"] != "held_by_effector"
        assert snap_open.entity_lifecycles["jar"]["reason"] == "attachment_invalidated_open_jaw_release"

        # Re-establish hold via another lift, then test 7b explicit release & 7c reset()!
        dp2 = np.array([-0.05, 0.0, 0.030], dtype=np.float64)
        blk3 = [{"id": "jar", "lo": (0.505 + dp[0] + dp2[0], -0.012, 0.90 + dp[2] + dp2[2]), "hi": (0.535 + dp[0] + dp2[0], 0.012, 0.97 + dp[2] + dp2[2]), "rgb": (80, 165, 95), "textured": True}]
        # First re-close at blk1 then lift to blk3
        f2bs, h2bs = _render_jar_pair(blk1, obs_ns=4_000_000_000, prefix="rel_3_close")
        sc.writer.ingest_frames(
            f2bs,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=4_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp), jaw_width_m=0.030)},
            ),
            mask_hints=h2bs,
        )
        f3s, h3s = _render_jar_pair(blk3, obs_ns=5_000_000_000, prefix="rel_4_lift")
        sc.writer.ingest_frames(
            f3s,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=5_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp + dp2), jaw_width_m=0.030)},
            ),
            mask_hints=h3s,
        )
        assert sc.queries.snapshot().entity_lifecycles["jar"]["state"] == "held_by_effector"

        # 7b: Explicit release via held_entity_id=None must NOT be immediately re-attached on the same tick!
        f4s, h4s = _render_jar_pair(blk3, obs_ns=6_000_000_000, prefix="rel_5_explicit")
        sc.writer.ingest_frames(
            f4s,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=6_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp + dp2), jaw_width_m=0.030, held_entity_id=None)},
            ),
            mask_hints=h4s,
        )
        snap_exp = sc.queries.snapshot()
        assert snap_exp.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_exp.entity_lifecycles["jar"]["state"] != "held_by_effector"

        # 7c: Scene reset() while held cleanly clears held_by_effector, robot_states & advances epoch!
        f5s, h5s = _render_jar_pair(blk3, obs_ns=7_000_000_000, prefix="rel_6_rehold")
        sc.writer.ingest_frames(
            f5s,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=7_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans(t0 + dp + dp2), jaw_width_m=0.030, held_entity_id="jar")},
            ),
            mask_hints=h5s,
        )
        assert sc.queries.snapshot().entity_lifecycles["jar"]["state"] == "held_by_effector"
        old_epoch = sc.queries.snapshot().cursor.epoch
        sc.reset(reason="explicit_reset")
        snap_rst = sc.queries.snapshot()
        assert snap_rst.cursor.epoch == old_epoch + 1
        assert snap_rst.entity_lifecycles == {}
        assert all(
            eff.get("held_entity_id") is None
            for rs in snap_rst.robot_states.values()
            for eff in (rs.get("effectors") or {}).values()
        )
    finally:
        client.close()
        svc.shutdown()


def test_08_robot_occlusion_per_axis_obb_preserved_when_z_grows_and_x_shrinks() -> None:
    """Per-axis robot-occlusion OBB preservation fires even when Z grows while X shrinks, preventing handle shrinkage."""
    from evidencescene.volumetric.entity_graph import build_volumetric_entity_graph
    from evidencescene.volumetric.graph_types import CalibratedViewAdapter

    boxes_s0 = _vessel_boxes()
    f0, m0 = _render_scene_frame(
        "cam_front", (0.08, -0.05, 1.32), (0.52, 0.25, 0.98), boxes=boxes_s0,
        observation_ns=1_000_000_000, observation_id="obb_s0",
    )
    v0 = CalibratedViewAdapter.from_calibrated_frame(f0)
    full_m0 = m0["body"] | m0["handle_bar"] | m0["handle_bottom"] | m0["handle_top"]
    g0 = build_volumetric_entity_graph(
        [v0],
        mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=full_m0, entity_id_hint="vessel", concept_label="vessel")],
        support_plane_z_m=0.90,
        clustering_mode="hybrid",
        voxel_size_m=0.008,
        stride=1,
    )
    st0 = g0.entity_states_3d["vessel"]
    c0, R0, h0 = st0.obb.center_array(), st0.obb.rotation_matrix(), 0.5 * st0.obb.extents_array()
    x_span_0 = float(2.0 * np.sum(np.abs(R0[0, :]) * h0))
    assert x_span_0 >= 0.120, st0.obb.extents_xyz_m

    # s1: robot finger capsule occludes the handle (-X side), AND a small top cap grows Z (+3 cm!)
    # so total volume would GROW even though X shrank!
    top_cap = {"id": "top_cap", "lo": (0.535, 0.230, 1.072), "hi": (0.585, 0.270, 1.102), "rgb": (70, 62, 58)}
    robot_vis = {"id": "robot_finger", "lo": (0.455, 0.232, 0.945), "hi": (0.495, 0.268, 1.015), "rgb": (100, 105, 115)}
    f1, m1 = _render_scene_frame(
        "cam_front", (0.08, -0.05, 1.32), (0.52, 0.25, 0.98), boxes=[*boxes_s0, top_cap, robot_vis],
        observation_ns=2_000_000_000, observation_id="obb_s1",
    )
    v1 = CalibratedViewAdapter.from_calibrated_frame(f1)
    # 2D mask includes body + top_cap (Z grows ~3cm) while missing the robot-occluded handle bar (-X shrinks!)
    m1_body_tall = m1["body"] | m1["top_cap"]
    rcap = Capsule3D((0.460, 0.250, 0.950), (0.492, 0.250, 1.010), 0.022)
    g1 = build_volumetric_entity_graph(
        [v1],
        mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m1_body_tall, entity_id_hint="vessel", concept_label="vessel")],
        support_plane_z_m=0.90,
        prev_states=g0.entity_states_3d,
        prev_entity_surface_points=g0.entity_surface_points,
        robot_link_capsules_world=(rcap,),
        clustering_mode="hybrid",
        voxel_size_m=0.008,
        stride=1,
    )
    st1 = g1.entity_states_3d["vessel"]
    assert "robot_occlusion_obb_preserved" in st1.provenance_sources, st1.provenance_sources
    c1, R1, h1 = st1.obb.center_array(), st1.obb.rotation_matrix(), 0.5 * st1.obb.extents_array()
    x_span_1 = float(2.0 * np.sum(np.abs(R1[0, :]) * h1))
    assert x_span_1 >= x_span_0 - 0.002, f"X extent shrank under robot occlusion: {x_span_0:.4f} -> {x_span_1:.4f}"


def test_09_elevated_hotplate_and_alcove_wall_strict_separation_vs_pushback() -> None:
    """Elevated hotplate + adjacent alcove back-wall grazing clears on strict separation (diag_lift_out & lift_then_out) and blocks on pushback."""
    svc, client, sc = _open_scene("probe_class_9_alcove", robot=_make_robot_spec())
    try:
        hotplate = {"id": "hotplate", "lo": (0.48, 0.16, 0.90), "hi": (0.66, 0.34, 0.932), "rgb": (55, 58, 62)}
        alcove_wall = {"id": "alcove_wall", "lo": (0.613, 0.16, 0.932), "hi": (0.66, 0.34, 1.18), "rgb": (48, 50, 55)}
        vessel = _vessel_boxes(z0=0.932)
        all_boxes = [hotplate, alcove_wall, *vessel]
        f0, m0 = _render_scene_frame(
            "cam_front", (0.04, -0.08, 1.38), (0.53, 0.25, 1.02), boxes=all_boxes,
            observation_ns=1_000_000_000, observation_id="alc_0_f",
        )
        f0_s, m0_s = _render_scene_frame(
            "cam_side", (0.42, -0.26, 1.28), (0.53, 0.25, 1.02), boxes=all_boxes,
            observation_ns=1_000_000_000, observation_id="alc_0_s",
        )
        vm0 = m0["body"] | m0["handle_bar"] | m0["handle_bottom"] | m0["handle_top"]
        vm0_s = m0_s["body"] | m0_s["handle_bar"] | m0_s["handle_bottom"] | m0_s["handle_top"]
        sc.writer.ingest_frames(
            [f0, f0_s],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=vm0, entity_id_hint="vessel", concept_label="vessel"),
                EntityMaskHint2D(camera_id="cam_side", mask_bool_hw=vm0_s, entity_id_hint="vessel", concept_label="vessel"),
            ],
        )
        ents = sc.queries.entities().entity_states_3d
        vessel_obb = _obb_from_dict(ents["vessel"]["obb"])
        t0 = np.array([0.456, 0.251, 1.000], dtype=np.float64)
        tool_cap = Capsule3D((-0.07, 0.0, 0.0), (0.012, 0.0, 0.0), 0.018)

        # A) diag_lift_out [-0.09, 0, +0.025] separates cleanly from BOTH elevated hotplate AND alcove back wall!
        v_diag = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([-0.09, 0.0, 0.025]))),
                tool_capsule=tool_cap,
                held_obb=vessel_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="vessel",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_diag.status == "clear", v_diag.to_dict()

        # B) Multi-segment out-and-lift [-0.04, 0, +0.015] -> [-0.09, 0, +0.025] also clears hotplate & alcove wall!
        v_lto = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(
                    _se3_trans(t0),
                    _se3_trans(t0 + np.array([-0.04, 0.0, 0.015])),
                    _se3_trans(t0 + np.array([-0.09, 0.0, 0.025])),
                ),
                tool_capsule=tool_cap,
                held_obb=vessel_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="vessel",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_lto.status == "clear", v_lto.to_dict()

        # C) Pushing +X back into alcove wall MUST block!
        v_back = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([0.04, 0.0, 0.01]))),
                tool_capsule=tool_cap,
                held_obb=vessel_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="vessel",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_back.status == "blocked", v_back.to_dict()
    finally:
        client.close()
        svc.shutdown()


def test_10_pregrasp_tool_envelope_excludes_own_surface_owner_only_never_sibling_arm() -> None:
    """sira-fhry: querying effector's own parked robot_surface_masks do not self-block pregrasp while sibling arm pixels strictly block."""
    from dataclasses import replace as _dc_replace

    tool_caps = (Capsule3D((0.0, 0.0, -0.10), (0.0, 0.0, 0.0), 0.024),)
    bimanual_spec = RobotSpec(
        robot_id="default",
        effectors={
            "right_arm": EffectorSpec(max_jaw_width_m=0.085, tool_capsules_local=tool_caps),
            "left_arm": EffectorSpec(max_jaw_width_m=0.085, tool_capsules_local=tool_caps),
        },
    )
    svc, client, sc = _open_scene("pregrasp_surface_owner_isolation", robot=bimanual_spec)
    try:
        # Cup with an overhead shelf so horizontal side grasps are synthesized;
        # right_arm parked gripper sits right behind the +X side-approach pregrasp (-X of cup),
        # while left_arm parked gripper sits right behind the -X side-approach pregrasp (+X of cup)!
        cup = {"id": "cup", "lo": (0.48, -0.17, 0.90), "hi": (0.55, -0.10, 0.99), "rgb": (175, 130, 85)}
        overhead_shelf = {"id": "shelf", "lo": (0.42, -0.25, 1.03), "hi": (0.64, -0.02, 1.08), "rgb": (85, 88, 92)}
        right_parked = {"id": "right_parked", "lo": (0.30, -0.165, 0.925), "hi": (0.375, -0.105, 0.985), "rgb": (70, 75, 82)}
        left_parked = {"id": "left_parked", "lo": (0.655, -0.165, 0.925), "hi": (0.73, -0.105, 0.985), "rgb": (75, 80, 88)}

        f_raw, m_raw = _render_scene_frame(
            "cam_front",
            (0.02, -0.58, 1.24),
            (0.51, -0.135, 0.95),
            boxes=[cup, overhead_shelf, right_parked, left_parked],
            width=240,
            height=180,
            fx=220.0,
            fy=220.0,
            observation_ns=1_000_000_000,
            observation_id="fhry_0",
        )
        f_raw2, m_raw2 = _render_scene_frame(
            "cam_right",
            (1.00, -0.58, 1.24),
            (0.51, -0.135, 0.95),
            boxes=[cup, overhead_shelf, right_parked, left_parked],
            width=240,
            height=180,
            fx=220.0,
            fy=220.0,
            observation_ns=1_000_000_000,
            observation_id="fhry_0_r",
        )
        f_with_owners = _dc_replace(
            f_raw,
            robot_surface_masks={
                ("default", "right_arm"): m_raw["right_parked"],
                ("default", "left_arm"): m_raw["left_parked"],
            },
        )
        f_with_owners2 = _dc_replace(
            f_raw2,
            robot_surface_masks={
                ("default", "right_arm"): m_raw2["right_parked"],
                ("default", "left_arm"): m_raw2["left_parked"],
            },
        )
        sc.writer.ingest_frames(
            [f_with_owners, f_with_owners2],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_raw["cup"], entity_id_hint="cup", concept_label="cup"),
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_raw["shelf"], entity_id_hint="shelf", concept_label="shelf"),
                EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=m_raw2["cup"], entity_id_hint="cup", concept_label="cup"),
                EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=m_raw2["shelf"], entity_id_hint="shelf", concept_label="shelf"),
            ],
        )

        # Direct ClearanceField verification at pregrasp pose overlapping right_parked (+X approach = +Z_tool along +X)
        # Pose has +Z_tool = (1, 0, 0), so capsule z in [-0.10, 0.0] extends along X in [0.31, 0.41] right through right_parked!
        T_pre_pos_x = np.array(
            [
                [0.0, 0.0, 1.0, 0.41],
                [-1.0, 0.0, 0.0, -0.135],
                [0.0, -1.0, 0.0, 0.955],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        rt = svc._get_scene("pregrasp_surface_owner_isolation").runtime
        cf, cf_ver = rt.resolve_clearance_field_for_cursor(sc.queries.snapshot().cursor)
        cup_obb = _obb_from_dict(sc.queries.entities().entity_states_3d["cup"]["obb"])

        # 1. Without surface_owner -> right_parked blocks the pregrasp!
        r_none = cf.evaluate_tool_pose_clearance(
            T_pre_pos_x, tool_caps, field_version=cf_ver, exclude_entity_obb=cup_obb, support_plane_z_m=0.90
        )
        assert r_none["decision"] == "blocked", r_none

        # 2. Querying for right_arm -> right_arm's OWN parked pixels are excluded -> clear / self_occluded_in_fov!
        r_self = cf.evaluate_tool_pose_clearance(
            T_pre_pos_x,
            tool_caps,
            field_version=cf_ver,
            exclude_entity_obb=cup_obb,
            support_plane_z_m=0.90,
            surface_owner=("default", "right_arm"),
        )
        assert r_self["decision"] in ("clear", "self_occluded_in_fov"), r_self
        assert r_self["in_fov_all"] is True

        # 3. Querying for sibling left_arm -> right_arm's parked pixels are NOT excluded -> STRICTLY BLOCKS!
        r_sibling = cf.evaluate_tool_pose_clearance(
            T_pre_pos_x,
            tool_caps,
            field_version=cf_ver,
            exclude_entity_obb=cup_obb,
            support_plane_z_m=0.90,
            surface_owner=("default", "left_arm"),
        )
        assert r_sibling["decision"] == "blocked", r_sibling

        # 4. End-to-end propose_contacts via SceneClient:
        #    right_arm MUST keep the +X approach candidate (app_x > 0.7) while blocking -X (where sibling left_arm sits!),
        #    and left_arm MUST keep the -X approach candidate (app_x < -0.7) while blocking +X (where sibling right_arm sits!)!
        pc_right = sc.queries.propose_contacts("cup", ContactProposalParams(contact_mode="auto", robot_id="default", effector_id="right_arm"))
        assert_unverified_contact(pc_right)
        r_app_xs = [float(c["approach_axis_xyz"][0]) for c in pc_right.candidates]
        assert any(ax > 0.90 for ax in r_app_xs), f"right_arm lost +X approach to self-mask: {r_app_xs}"
        assert not any(ax < -0.90 for ax in r_app_xs), f"right_arm ignored sibling left_arm obstacle: {r_app_xs}"

        pc_left = sc.queries.propose_contacts("cup", ContactProposalParams(contact_mode="auto", robot_id="default", effector_id="left_arm"))
        assert_unverified_contact(pc_left)
        l_app_xs = [float(c["approach_axis_xyz"][0]) for c in pc_left.candidates]
        assert any(ax < -0.90 for ax in l_app_xs), f"left_arm lost -X approach to self-mask: {l_app_xs}"
        assert not any(ax > 0.90 for ax in l_app_xs), f"left_arm ignored sibling right_arm obstacle: {l_app_xs}"
    finally:
        client.close()
        svc.shutdown()


def test_11_parallel_independently_moving_body_cannot_bind_held_by_effector() -> None:
    """Arch negative control (Counterexample 1): a nearby parallel-moving body MUST NEVER bind held_by_effector.

    Covers:
      11a. Direct reconciler unit check: verified 20 mm cube centered 40 mm lateral to TCP (30 mm air gap),
           jaw=None, no RobotSpec, both moving parallel +60 mm along +X via volumetric fallback.
      11b. Host-level SceneClient end-to-end with no RobotSpec and jaw_width_m=None.
      11c. Host-level SceneClient WITH RobotSpec + closed jaw (both 30 mm and wide 68 mm jaw) moving
           parallel +60 mm along +X OR parallel +60 mm along +Z across a 30 mm air gap.
      11d. Host-level SceneClient WITH RobotSpec + closed jaw right beside TCP (8 mm gap), moving
           strictly parallel/perpendicular (+60 mm along +X, push_cos == 0, delta_z == 0, rot == 0).
    """
    from evidencescene.spatial_runtime.attachment_reconciler import reconcile_observed_attachments
    from evidencescene.spatial_state import EntityLifecycleRecord, SceneCursor, SpatialSnapshot
    from evidencescene.volumetric.graph_types import ObjectState3D

    # --- 11a: Direct unit check reproducing exact arch counterexample ---
    def _mock_cube_state(cx: float, cy: float, cz: float, cur: SceneCursor) -> ObjectState3D:
        return ObjectState3D(
            concept_label="cube",
            entity_id="cube",
            obb=OrientedBox3D(
                center_xyz_m=(cx, cy, cz),
                extents_xyz_m=(0.020, 0.020, 0.020),
                rotation_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                principal_axis_xyz=(0.0, 0.0, 1.0),
                up_alignment_cos=1.0,
            ),
            height=0.020,
            surface_ref=None,
            voxel_count=64,
            mean_lab=(50.0, 0.0, 0.0),
            lab_hist=(1.0,),
            supported_by=(),
            contained_in=(),
            visibility="verified",
            observing_camera_ids=("cam_front",),
            last_verified_cursor=cur,
            provenance_sources=("unit_test",),
            is_residual=False,
        )

    class _FakeView:
        def __init__(self, obs_id: str, obs_ns: int) -> None:
            self.observation_id = obs_id
            self.sensor_clock_id = "sim_clk"
            self.observation_ns = obs_ns
            self.rgb_u8 = np.zeros((16, 16, 3), dtype=np.uint8)
            self.depth_m = np.full((16, 16), 0.8, dtype=np.float32)

    cur0 = SceneCursor(scene_id="s_par_unit", epoch=1, revision=1)
    cur1 = SceneCursor(scene_id="s_par_unit", epoch=1, revision=2)
    t0_u = np.array([0.50, 0.00, 0.95], dtype=np.float64)
    t1_u = np.array([0.56, 0.00, 0.95], dtype=np.float64)
    rs0_u = {
        "arm0": {
            "effectors": {
                "ee0": {
                    "pose_se3": _se3_trans(t0_u).tolist(),
                    "pose_observed": True,
                    "pose_clock_id": "sim_clk",
                    "pose_timestamp_ns": 1_000_000_000,
                    "jaw_width_m": None,
                    "held_entity_id": None,
                }
            }
        }
    }
    rs1_u = {
        "arm0": {
            "effectors": {
                "ee0": {
                    "pose_se3": _se3_trans(t1_u).tolist(),
                    "pose_observed": True,
                    "pose_clock_id": "sim_clk",
                    "pose_timestamp_ns": 2_000_000_000,
                    "jaw_width_m": None,
                    "held_entity_id": None,
                }
            }
        }
    }
    st0_u = _mock_cube_state(0.50, 0.04, 0.95, cur0)
    st1_u = _mock_cube_state(0.56, 0.04, 0.95, cur1)
    snap0_u = SpatialSnapshot(
        cursor=cur0,
        frame_id="world",
        published_monotonic_ns=1_000_000_000,
        publication_clock_id="sim_clk",
        surfaces={},
        entity_states_3d={"cube": st0_u},
        robot_states=rs0_u,
    )
    rs_upd, lc_upd = reconcile_observed_attachments(
        cur_head=snap0_u,
        next_cursor=cur1,
        prior_records=[(snap0_u, {"cam_front": _FakeView("obs_u0", 1_000_000_000)}, 1_000_000_000)],
        after_views={"cam_front": _FakeView("obs_u1", 2_000_000_000)},
        after_states={"cube": st1_u},
        after_entity_pts={"cube": np.array([[0.56, 0.03, 0.95]], dtype=np.float64)},
        after_lifecycles={
            "cube": EntityLifecycleRecord(
                entity_id="cube",
                state="in_fov_verified",
                world_xyz_m=(0.56, 0.04, 0.95),
                last_verified_cursor=cur1,
            )
        },
        after_robot_states=rs1_u,
        robot_specs={},
        clock_id="sim_clk",
        obs_ns=2_000_000_000,
        seen_observation_ids=frozenset({"obs_u0"}),
    )
    assert rs_upd == {}, f"Parallel air-gap body falsely mutated robot_state: {rs_upd}"
    assert lc_upd == {}, f"Parallel air-gap body falsely committed held_by_effector: {lc_upd}"

    # --- 11b: Host-level SceneClient end-to-end (no RobotSpec, jaw_width_m=None, 20 mm cube 40 mm lateral) ---
    svc_b, cli_b, sc_b = _open_scene("neg_ctrl_11b_no_spec", robot=None)
    try:
        # 20 mm cube centered at (0.50, 0.04, 0.91); TCP at (0.50, 0.00, 0.91) -> 30 mm lateral air gap
        cube0 = [{"id": "cube", "lo": (0.49, 0.03, 0.90), "hi": (0.51, 0.05, 0.92), "rgb": (205, 85, 65)}]
        cube1 = [{"id": "cube", "lo": (0.55, 0.03, 0.90), "hi": (0.57, 0.05, 0.92), "rgb": (205, 85, 65)}]
        f0, m0 = _render_scene_frame(
            "cam_front", (0.28, -0.18, 1.15), (0.53, 0.04, 0.91), boxes=cube0,
            width=260, height=200, fx=320.0, fy=320.0,
            observation_ns=1_000_000_000, observation_id="par11b_0",
        )
        f1, m1 = _render_scene_frame(
            "cam_front", (0.28, -0.18, 1.15), (0.53, 0.04, 0.91), boxes=cube1,
            width=260, height=200, fx=320.0, fy=320.0,
            observation_ns=2_000_000_000, observation_id="par11b_1",
        )
        sc_b.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans((0.50, 0.00, 0.91)), jaw_width_m=None)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["cube"], entity_id_hint="cube", concept_label="cube")],
        )
        sc_b.writer.ingest_frames(
            [f1],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=2_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans((0.56, 0.00, 0.91)), jaw_width_m=None)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m1["cube"], entity_id_hint="cube", concept_label="cube")],
        )
        snap_b = sc_b.queries.snapshot()
        ents_b = sc_b.queries.entities().entity_states_3d
        assert "cube" in ents_b and ents_b["cube"]["visibility"] == "verified", ents_b
        assert ents_b["cube"]["obb"]["center_xyz_m"][0] >= 0.54, ents_b["cube"]["obb"]
        assert snap_b.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_b.entity_lifecycles.get("cube", {}).get("state") != "held_by_effector"
    finally:
        cli_b.close()
        svc_b.shutdown()

    # --- 11c: Host-level WITH RobotSpec + closed jaw across 30 mm air gap (BOTH +X parallel AND +Z parallel lift!) ---
    for label_c, jaw_val, delta_c in (
        ("x_parallel_jaw30", 0.030, np.array([0.06, 0.0, 0.0])),
        ("z_parallel_jaw30", 0.030, np.array([0.0, 0.0, 0.06])),
        ("z_parallel_jaw68", 0.068, np.array([0.0, 0.0, 0.06])),
    ):
        svc_c, cli_c, sc_c = _open_scene(f"neg_ctrl_11c_{label_c}", robot=_make_robot_spec(max_jaw=0.08))
        try:
            c0 = [{"id": "cube", "lo": (0.49, 0.03, 0.90), "hi": (0.51, 0.05, 0.92), "rgb": (195, 115, 55), "textured": True}]
            c1 = [
                {
                    "id": "cube",
                    "lo": (0.49 + delta_c[0], 0.03 + delta_c[1], 0.90 + delta_c[2]),
                    "hi": (0.51 + delta_c[0], 0.05 + delta_c[1], 0.92 + delta_c[2]),
                    "rgb": (195, 115, 55),
                    "textured": True,
                }
            ]
            f0, m0 = _render_scene_frame(
                "cam_front", (0.28, -0.18, 1.15), (0.52, 0.04, 0.93), boxes=c0,
                width=260, height=200, fx=320.0, fy=320.0,
                observation_ns=1_000_000_000, observation_id=f"par11c_{label_c}_0",
            )
            f1, m1 = _render_scene_frame(
                "cam_front", (0.28, -0.18, 1.15), (0.52, 0.04, 0.93), boxes=c1,
                width=260, height=200, fx=320.0, fy=320.0,
                observation_ns=2_000_000_000, observation_id=f"par11c_{label_c}_1",
            )
            tcp0 = np.array([0.50, 0.00, 0.91], dtype=np.float64)
            sc_c.writer.ingest_frames(
                [f0],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans(tcp0), jaw_width_m=jaw_val)},
                ),
                mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["cube"], entity_id_hint="cube", concept_label="cube")],
            )
            sc_c.writer.ingest_frames(
                [f1],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=2_000_000_000, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans(tcp0 + delta_c), jaw_width_m=jaw_val)},
                ),
                mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m1["cube"], entity_id_hint="cube", concept_label="cube")],
            )
            snap_c = sc_c.queries.snapshot()
            ents_c = sc_c.queries.entities().entity_states_3d
            assert "cube" in ents_c and ents_c["cube"]["visibility"] == "verified", f"{label_c}: {ents_c}"
            assert snap_c.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None, f"{label_c}: {snap_c.entity_lifecycles}"
            assert snap_c.entity_lifecycles.get("cube", {}).get("state") != "held_by_effector", label_c
        finally:
            cli_c.close()
            svc_c.shutdown()

    # --- 11d: Hardest negative control — block right beside TCP (8 mm lateral), strictly perpendicular +X motion ---
    svc_d, cli_d, sc_d = _open_scene("neg_ctrl_11d_perp_close", robot=_make_robot_spec(max_jaw=0.08))
    try:
        # 40 mm block right beside TCP (y in [0.008, 0.048], TCP y=0.000 -> d_eff = 0.008 m, touching tool capsule)
        # Moving strictly parallel +60 mm along +X (push_cos == 0, delta_z == 0, rot == 0) MUST STILL fail closed!
        b0 = [{"id": "blk", "lo": (0.48, 0.008, 0.90), "hi": (0.52, 0.048, 0.96), "rgb": (85, 165, 120), "textured": True}]
        b1 = [{"id": "blk", "lo": (0.54, 0.008, 0.90), "hi": (0.58, 0.048, 0.96), "rgb": (85, 165, 120), "textured": True}]
        f0, m0 = _render_scene_frame(
            "cam_front", (0.20, -0.20, 1.20), (0.53, 0.025, 0.93), boxes=b0,
            observation_ns=1_000_000_000, observation_id="par11d_0",
        )
        f1, m1 = _render_scene_frame(
            "cam_front", (0.20, -0.20, 1.20), (0.53, 0.025, 0.93), boxes=b1,
            observation_ns=2_000_000_000, observation_id="par11d_1",
        )
        sc_d.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans((0.50, 0.00, 0.93)), jaw_width_m=0.030)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["blk"], entity_id_hint="blk", concept_label="blk")],
        )
        sc_d.writer.ingest_frames(
            [f1],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            robot_state=RobotState(
                robot_id="arm0", timestamp_ns=2_000_000_000, clock_id="sim_clk",
                effectors={"ee0": EffectorState(pose_se3=_se3_trans((0.56, 0.00, 0.93)), jaw_width_m=0.030)},
            ),
            mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m1["blk"], entity_id_hint="blk", concept_label="blk")],
        )
        snap_d = sc_d.queries.snapshot()
        ents_d = sc_d.queries.entities().entity_states_3d
        assert "blk" in ents_d and ents_d["blk"]["visibility"] == "verified", ents_d
        assert ents_d["blk"]["obb"]["center_xyz_m"][0] >= 0.54, ents_d["blk"]["obb"]
        assert snap_d.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_d.entity_lifecycles.get("blk", {}).get("state") != "held_by_effector"
    finally:
        cli_d.close()
        svc_d.shutdown()


def test_12_voxel_ownership_never_expands_across_empty_space_onto_unlabeled_obstacle() -> None:
    """Arch negative control (Counterexample 2): entity voxel ownership MUST NOT expand across empty space.

    Covers:
      12a. Direct unit check on build_voronoi_entity_voxel_keys: 5 mm grid, one target point at 0 and
           unassigned occupied voxels at 20 mm and 30 mm (plus 5 mm / 10 mm) -> strictly [True, False, False],
           plus contested multi-entity cell fail-closed veto.
      12b. Stationary occlusion retention keeps exact prior target keys only, never claiming new unowned voxels.
      12c. Host-level SceneClient end-to-end: close UNLABELED obstacle positioned 20 mm from target's surface
           remains in other_occ_xyz and strictly BLOCKS proposed_payload_entity_id sweep into it.
    """
    from evidencescene.volumetric.clearance_primitives import _pack_voxel_keys
    from evidencescene.volumetric.probe_clearance import build_voronoi_entity_voxel_keys

    # --- 12a: Exact arch counterexample on 5 mm grid ---
    vox_5mm = 0.005
    inv_5 = 1.0 / vox_5mm
    pts_20_30 = np.array([[0.0, 0.0, 0.0], [0.020, 0.0, 0.0], [0.030, 0.0, 0.0]], dtype=np.float64)
    keys_20_30 = _pack_voxel_keys(np.floor(pts_20_30 * inv_5).astype(np.int32))
    out_20_30 = build_voronoi_entity_voxel_keys(
        keys_20_30,
        pts_20_30,
        {"target": np.array([[0.0, 0.0, 0.0]], dtype=np.float64)},
        {},
        voxel_size_m=vox_5mm,
    )
    assert np.isin(keys_20_30, out_20_30["target"]).tolist() == [True, False, False]

    # Even 1-voxel (5 mm) and 2-voxel (10 mm) unassigned neighbors must NOT be absorbed across empty space!
    pts_5_10 = np.array([[0.0, 0.0, 0.0], [0.005, 0.0, 0.0], [0.010, 0.0, 0.0]], dtype=np.float64)
    keys_5_10 = _pack_voxel_keys(np.floor(pts_5_10 * inv_5).astype(np.int32))
    out_5_10 = build_voronoi_entity_voxel_keys(
        keys_5_10,
        pts_5_10,
        {"target": np.array([[0.0, 0.0, 0.0]], dtype=np.float64)},
        {},
        voxel_size_m=vox_5mm,
    )
    assert np.isin(keys_5_10, out_5_10["target"]).tolist() == [True, False, False]

    # Contested multi-entity cell fail-closed veto: touching foreign surface in same cell is NEVER owned by target!
    out_contested = build_voronoi_entity_voxel_keys(
        keys_20_30,
        pts_20_30,
        {
            "target": np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
            "foreign": np.array([[0.0, 0.0, 0.0], [0.020, 0.0, 0.0]], dtype=np.float64),
        },
        {},
        voxel_size_m=vox_5mm,
    )
    assert "target" not in out_contested or not np.isin(keys_20_30[0], out_contested["target"])
    assert np.isin(keys_20_30, out_contested["foreign"]).tolist() == [False, True, False]

    # --- 12b: Stationary occlusion retention keeps exact prior target keys ONLY, never absorbs new 20 mm voxel ---
    pts_occ = np.array([[-0.005, 0.0, 0.0], [0.0, 0.0, 0.0], [0.020, 0.0, 0.0]], dtype=np.float64)
    keys_occ = _pack_voxel_keys(np.floor(pts_occ * inv_5).astype(np.int32))
    prev_target_keys = keys_occ[:2].copy()
    out_occ = build_voronoi_entity_voxel_keys(
        keys_occ,
        pts_occ,
        {"target": np.array([[0.0, 0.0, 0.0]], dtype=np.float64)},
        {},
        voxel_size_m=vox_5mm,
        prev_entity_voxel_keys={"target": prev_target_keys},
    )
    assert np.isin(keys_occ, out_occ["target"]).tolist() == [True, True, False]

    # --- 12c: Host-level SceneClient end-to-end with close UNLABELED obstacle 20 mm from target ---
    svc, client, sc = _open_scene("neg_ctrl_12c_close_unlabeled_obs", robot=_make_robot_spec())
    try:
        # Target block: x in [0.52, 0.56], y in [-0.025, 0.025], z in [0.90, 0.97]
        # Close UNLABELED obstacle (no mask hint!): x in [0.488, 0.500], y in [-0.010, 0.010], z in [0.915, 0.955]
        # Exact air gap between target (-X face at 0.520) and unlabeled obstacle (+X face at 0.500) is 20 mm!
        boxes = [
            {"id": "target", "lo": (0.520, -0.025, 0.900), "hi": (0.560, 0.025, 0.970), "rgb": (70, 130, 200)},
            {"id": "unlabeled_pin", "lo": (0.488, -0.010, 0.915), "hi": (0.500, 0.010, 0.955), "rgb": (210, 65, 65)},
        ]
        f0, m0 = _render_scene_frame(
            "cam_front", (0.12, -0.18, 1.24), (0.52, 0.0, 0.94), boxes=boxes,
            width=260, height=200, fx=280.0, fy=280.0,
            observation_ns=1_000_000_000, observation_id="unlab_0",
        )
        f1, m1 = _render_scene_frame(
            "cam_right", (0.76, -0.22, 1.22), (0.52, 0.0, 0.94), boxes=boxes,
            width=260, height=200, fx=280.0, fy=280.0,
            observation_ns=1_000_000_000, observation_id="unlab_0_r",
        )
        # Mask ONLY target; leave unlabeled_pin completely unmasked!
        sc.writer.ingest_frames(
            [f0, f1],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["target"], entity_id_hint="target", concept_label="target"),
                EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=m1["target"], entity_id_hint="target", concept_label="target"),
            ],
        )
        # Verify at the ClearanceField snapshot level that unlabeled_pin voxels are NOT owned by target!
        rt = svc._get_scene("neg_ctrl_12c_close_unlabeled_obs").runtime
        cf, cf_ver = rt.resolve_clearance_field_for_cursor(sc.queries.snapshot().cursor)
        target_keys = cf.snapshot_entity_voxel_keys(field_version=cf_ver).get("target", np.empty(0, dtype=np.int64))
        with cf._snap_lock:
            snap_cf = cf._snapshots[cf_ver]
            all_keys = snap_cf.voxel_keys
            all_xyz = snap_cf.voxel_xyz
        pin_mask = (
            (all_xyz[:, 0] >= 0.484)
            & (all_xyz[:, 0] <= 0.504)
            & (np.abs(all_xyz[:, 1]) <= 0.015)
            & (all_xyz[:, 2] >= 0.912)
            & (all_xyz[:, 2] <= 0.960)
        )
        assert int(np.sum(pin_mask)) >= 3, "Expected occupied voxels on the close 20 mm unlabeled obstacle"
        pin_keys = all_keys[pin_mask]
        assert not np.any(np.isin(pin_keys, target_keys)), (
            "Target voxel ownership expanded across 20 mm empty space onto close unlabeled obstacle!"
        )

        # Verify end-to-end proposed_payload_entity_id probe sweeping -X into the 20 mm unlabeled pin strictly BLOCKS!
        ents = sc.queries.entities().entity_states_3d
        assert ents["target"]["visibility"] == "verified", ents["target"]
        target_obb = _obb_from_dict(ents["target"]["obb"])
        # Tool grasps target from +X side (away from unlabeled_pin), and tries to sweep -X through unlabeled_pin!
        t0 = np.array([0.572, 0.0, 0.94], dtype=np.float64)
        tool_cap = Capsule3D((0.0, 0.0, 0.0), (0.06, 0.0, 0.0), 0.014)
        # Positive control: withdrawing +X/+Z AWAY from unlabeled_pin clears!
        v_away = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([0.05, 0.0, 0.02]))),
                tool_capsule=tool_cap,
                held_obb=target_obb,
                held_obb_frame="world",
                exclude_initial_held_volume=True,
                proposed_payload_entity_id="target",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.005,
            )
        )
        assert v_away.status == "clear", v_away.to_dict()

        v_into_pin = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([-0.06, 0.0, 0.01]))),
                tool_capsule=tool_cap,
                held_obb=target_obb,
                held_obb_frame="world",
                exclude_initial_held_volume=True,
                proposed_payload_entity_id="target",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.005,
            )
        )
        assert v_into_pin.status == "blocked", v_into_pin.to_dict()
        assert v_into_pin.metrics["dual_hypothesis_probe"]["carried_branch"]["decision"] == "blocked", v_into_pin.to_dict()
    finally:
        client.close()
        svc.shutdown()


def test_13_caller_exclude_entity_ids_cannot_bypass_probe_or_carve_foreign_occupancy() -> None:
    """Plane-2 authority boundary: caller exclude_entity_ids cannot bypass proposed_payload_entity_id or carve foreign OBB interior.

    Covers:
      13a. Passing exclude_entity_ids=('block',) alongside proposed_payload_entity_id='block' pushing
           into target MUST still run the dual-hypothesis probe and return blocked (never false clear).
      13b. Passing exclude_entity_ids=('block',) alongside proposed_payload_entity_id='block' at 15 cm
           offset in free space MUST still fail closed as unknown / 0.0 m (never false clear).
      13c. Passing exclude_entity_ids=('bracket', 'foreign_peg') alongside proposed_payload_entity_id='bracket'
           MUST NOT carve foreign_peg inside bracket's OBB -> strictly blocked.
      13d. Even standalone exclude_entity_ids=('bracket',) without proposed_payload_entity_id uses exact
           measured voxel keys (never OBB carving), so foreign_peg strictly inside bracket's OBB still blocks!
    """
    # --- 13a & 13b: block target push-through and 15 cm offset ---
    svc, client, sc = _open_scene("neg_ctrl_13ab_excl_bypass", robot=_make_robot_spec())
    try:
        boxes = [{"id": "block", "lo": (0.48, -0.04, 0.90), "hi": (0.58, 0.04, 0.99), "rgb": (180, 95, 65)}]
        f0, m0 = _render_scene_frame(
            "cam_front",
            (0.05, -0.08, 1.32),
            (0.52, 0.0, 0.95),
            boxes=boxes,
            observation_ns=1_000_000_000,
            observation_id="excl_ab_0",
        )
        sc.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["block"], entity_id_hint="block", concept_label="block"),
            ],
        )
        ents = sc.queries.entities().entity_states_3d
        block_obb = _obb_from_dict(ents["block"]["obb"])
        tool_cap = Capsule3D((-0.06, 0.0, 0.0), (0.012, 0.0, 0.0), 0.016)
        t_front = np.array([0.466, 0.0, 0.95], dtype=np.float64)

        # 13a: Pushing into block with exclude_entity_ids=('block',) + proposed_payload_entity_id='block'
        v_push = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t_front), _se3_trans(t_front + np.array([0.05, 0.0, 0.0]))),
                tool_capsule=tool_cap,
                held_obb=block_obb,
                held_obb_frame="world",
                exclude_entity_ids=("block",),
                proposed_payload_entity_id="block",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_push.status == "blocked", v_push.to_dict()
        assert v_push.safe_travel_distance_m <= 0.015, v_push.to_dict()
        assert "dual_hypothesis_probe" in v_push.metrics, v_push.to_dict()

        # 13b: 15 cm offset in free air with exclude_entity_ids=('block',) + proposed_payload_entity_id='block'
        t_offset = np.array([0.466, -0.15, 0.95], dtype=np.float64)
        v_off = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t_offset), _se3_trans(t_offset + np.array([-0.05, 0.0, 0.0]))),
                tool_capsule=tool_cap,
                held_obb=block_obb,
                held_obb_frame="world",
                exclude_entity_ids=("block",),
                proposed_payload_entity_id="block",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_off.status == "unknown", v_off.to_dict()
        assert v_off.safe_travel_distance_m == pytest.approx(0.0, abs=1e-4), v_off.to_dict()
        assert "dual_hypothesis_probe" in v_off.metrics, v_off.to_dict()

        # 13f: Direct ES authority control (4090/t1g#6usa wt_2miid4gqnhjp): caller-supplied held_entity_ids=('block',)
        # BEFORE any HoldEntity MUST NOT bypass dual-hypothesis probe or label 'block' as confirmed_held_entity_ids!
        v_push_caller_held = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t_front), _se3_trans(t_front + np.array([0.05, 0.0, 0.0]))),
                tool_capsule=tool_cap,
                held_obb=block_obb,
                held_obb_frame="world",
                held_entity_ids=("block",),
                exclude_entity_ids=("block",),
                proposed_payload_entity_id="block",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            ),
            robot_id="arm0",
            effector_id="ee0",
        )
        assert v_push_caller_held.status == "blocked", v_push_caller_held.to_dict()
        assert v_push_caller_held.safe_travel_distance_m <= 0.015, v_push_caller_held.to_dict()
        assert v_push_caller_held.metrics.get("confirmed_held_entity_ids", []) == [], v_push_caller_held.metrics
        assert "dual_hypothesis_probe" in v_push_caller_held.metrics, v_push_caller_held.to_dict()

        v_off_caller_held = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t_offset), _se3_trans(t_offset + np.array([-0.05, 0.0, 0.0]))),
                tool_capsule=tool_cap,
                held_obb=block_obb,
                held_obb_frame="world",
                held_entity_ids=("block",),
                exclude_entity_ids=("block",),
                proposed_payload_entity_id="block",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            ),
            robot_id="arm0",
            effector_id="ee0",
        )
        assert v_off_caller_held.status == "unknown", v_off_caller_held.to_dict()
        assert v_off_caller_held.safe_travel_distance_m == pytest.approx(0.0, abs=1e-4), v_off_caller_held.to_dict()

        # 13g: Other dispatch branches (WholeArmTrajectoryQuery & CorridorQuery) sharing owner/caller merge
        # MUST NOT label caller-supplied held_entity_ids as confirmed_held_entity_ids before HoldEntity!
        from evidencescene import CorridorQuery, WholeArmTrajectoryQuery

        v_wa_unconf = sc.queries.check_clearance(
            WholeArmTrajectoryQuery(
                link_capsule_frames=(
                    (Capsule3D((0.34, 0.0, 0.95), (0.44, 0.0, 0.95), 0.015),),
                    (Capsule3D((0.36, 0.0, 0.97), (0.46, 0.0, 0.97), 0.015),),
                ),
                held_entity_ids=("block",),
                exclude_support_plane_m=0.015,
            ),
            robot_id="arm0",
            effector_id="ee0",
        )
        assert v_wa_unconf.metrics.get("confirmed_held_entity_ids", []) == [], v_wa_unconf.metrics
        assert "block" in v_wa_unconf.metrics.get("caller_excluded_entity_ids", []), v_wa_unconf.metrics

        v_corr_unconf = sc.queries.check_clearance(
            CorridorQuery(
                start_xyz_m=(0.35, 0.0, 0.95),
                target_xyz_m=(0.45, 0.0, 0.95),
                held_entity_ids=("block",),
            ),
            robot_id="arm0",
            effector_id="ee0",
        )
        assert v_corr_unconf.metrics.get("confirmed_held_entity_ids", []) == [], v_corr_unconf.metrics
        assert "block" in v_corr_unconf.metrics.get("caller_excluded_entity_ids", []), v_corr_unconf.metrics

        # 13e: Positive control — once attachment is genuinely confirmed (held_by_effector), the valid
        # confirmed-hold path removes self hits while preserving occluded space.
        from evidencescene import HoldEntity

        sc.writer.update_entity("block", HoldEntity(robot_id="arm0", effector_id="ee0"))
        declared = sc.queries.check_clearance(
            CorridorQuery(start_xyz_m=(0.35, 0.0, 0.95), target_xyz_m=(0.45, 0.0, 0.95)),
            robot_id="arm0", effector_id="ee0",
        )
        assert declared.metrics["confirmed_held_entity_ids"] == []
        from tests._scene_helpers import publish_verified_payload
        publish_verified_payload(svc, sc, "block")
        v_confirmed = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t_front), _se3_trans(t_front + np.array([-0.06, 0.0, 0.03]))),
                tool_capsule=tool_cap,
                held_obb=block_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="block",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            ),
            robot_id="arm0",
            effector_id="ee0",
        )
        assert v_confirmed.status == "unknown", v_confirmed.to_dict()
        assert v_confirmed.unknown_cause == "foreground_occlusion"
        assert v_confirmed.metrics["excluded_held_voxel_count"] > 0
        assert "block" in v_confirmed.metrics.get("confirmed_held_entity_ids", []), v_confirmed.metrics
        assert v_confirmed.metrics.get("caller_excluded_entity_ids", []) == [], v_confirmed.metrics

        v_corr_conf = sc.queries.check_clearance(
            CorridorQuery(
                start_xyz_m=(0.35, 0.0, 0.95),
                target_xyz_m=(0.45, 0.0, 0.95),
            ),
            robot_id="arm0",
            effector_id="ee0",
        )
        assert "block" in v_corr_conf.metrics.get("confirmed_held_entity_ids", []), v_corr_conf.metrics
        assert v_corr_conf.metrics.get("caller_excluded_entity_ids", []) == [], v_corr_conf.metrics
    finally:
        client.close()
        svc.shutdown()

    # --- 13c & 13d: Concave bracket with foreign_peg strictly inside its OBB ---
    svc2, cli2, sc2 = _open_scene("neg_ctrl_13cd_concave_excl", robot=_make_robot_spec())
    try:
        arm_l = {"id": "arm_l", "lo": (0.48, -0.09, 0.90), "hi": (0.60, -0.06, 0.99), "rgb": (85, 130, 190)}
        arm_r = {"id": "arm_r", "lo": (0.48, 0.06, 0.90), "hi": (0.60, 0.09, 0.99), "rgb": (85, 130, 190)}
        arm_back = {"id": "arm_back", "lo": (0.57, -0.09, 0.90), "hi": (0.60, 0.09, 0.99), "rgb": (85, 130, 190)}
        foreign_peg = {"id": "foreign_peg", "lo": (0.515, -0.015, 0.90), "hi": (0.545, 0.015, 0.985), "rgb": (215, 65, 65)}
        f_b, m_b = _render_scene_frame(
            "cam_top_oblique",
            (0.18, -0.10, 1.48),
            (0.53, 0.0, 0.95),
            boxes=[arm_l, arm_r, arm_back, foreign_peg],
            observation_ns=1_000_000_000,
            observation_id="excl_cd_0",
        )
        sc2.writer.ingest_frames(
            [f_b],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(
                    camera_id="cam_top_oblique",
                    mask_bool_hw=(m_b["arm_l"] | m_b["arm_r"] | m_b["arm_back"]),
                    entity_id_hint="bracket",
                    concept_label="bracket",
                ),
                EntityMaskHint2D(
                    camera_id="cam_top_oblique",
                    mask_bool_hw=m_b["foreign_peg"],
                    entity_id_hint="foreign_peg",
                    concept_label="peg",
                ),
            ],
        )
        ents2 = sc2.queries.entities().entity_states_3d
        bracket_obb = _obb_from_dict(ents2["bracket"]["obb"])
        t0 = np.array([0.472, -0.075, 0.95], dtype=np.float64)
        tool_cap = Capsule3D((-0.06, 0.0, 0.0), (0.012, 0.0, 0.0), 0.015)

        # 13c: proposed_payload_entity_id='bracket' + exclude_entity_ids=('bracket', 'foreign_peg') MUST still block!
        v_probe_excl = sc2.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([-0.08, 0.0, 0.02]))),
                tool_capsule=tool_cap,
                held_obb=bracket_obb,
                held_obb_frame="world",
                exclude_initial_held_volume=True,
                exclude_entity_ids=("bracket", "foreign_peg"),
                proposed_payload_entity_id="bracket",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_probe_excl.status == "blocked", v_probe_excl.to_dict()
        assert v_probe_excl.metrics["dual_hypothesis_probe"]["carried_branch"]["decision"] == "blocked"

        # 13d: Standalone exclude_entity_ids=('bracket',) without proposed_payload_entity_id MUST NOT carve foreign_peg!
        t_peg_start = np.array([0.46, 0.0, 0.95], dtype=np.float64)
        t_peg_end = np.array([0.55, 0.0, 0.95], dtype=np.float64)
        v_standalone_excl = sc2.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t_peg_start), _se3_trans(t_peg_end)),
                tool_capsule=Capsule3D((0.0, 0.0, 0.0), (0.01, 0.0, 0.0), 0.012),
                exclude_entity_ids=("bracket",),
                exclude_support_plane_m=0.015,
                safety_margin_m=0.005,
            )
        )
        assert v_standalone_excl.status == "blocked", v_standalone_excl.to_dict()
    finally:
        cli2.close()
        svc2.shutdown()


def test_14_arch_reconciler_negative_controls_air_gap_uncalibrated_stale_jaw_and_contested_corridor() -> None:
    """Arch evidence-boundary negative controls (4090/t1k#xs0j wt_yn0soa4707iq):
      14a. Exact probe.py repro: supported block at z=0.90 translating -60 mm in Y with 22 mm face distance
           (20 mm radius capsule, 2 mm physical air gap, jaw=30 mm) — tested BOTH uncalibrated AND with
           40 mm pad calibration -> MUST NEVER commit held_by_effector.
      14b. Uncalibrated hardware (jaw_pad_calibration=None) even on centered bilateral lift -> MUST stay unknown.
      14c. Stale jaw telemetry (partial EffectorState write omitting jaw_width_m at t=2s) -> MUST fail closed.
      14d. Contested jaw-corridor foreign occupancy -> MUST fail closed.
      14e. Unilateral single-pad contact (only +X pad touches block, -X pad in empty air) -> MUST fail closed.
      14f. Supported synchronous horizontal translation (delta_z=0, TCP at center) -> MUST fail closed.
    """
    # --- 14a: Exact probe.py repro (both uncalibrated AND calibrated pad_width_y_m=0.040 matching 20 mm radius) ---
    for label_a, spec_a in (
        ("uncalibrated", _make_robot_spec(max_jaw=0.08)),
        ("calibrated_40mm_pad", _make_calibrated_robot_spec(max_jaw=0.08, pad_width_y_m=0.040, pad_length_z_m=0.040)),
    ):
        svc_a, cli_a, sc_a = _open_scene(f"neg_14a_{label_a}", robot=spec_a)
        try:
            for i, y in enumerate((0.0, -0.06), 1):
                box = {"id": "blk", "lo": (0.48, y + 0.022, 0.90), "hi": (0.52, y + 0.062, 0.96), "rgb": (85, 165, 120), "textured": True}
                f, masks = _render_scene_frame(
                    "cam_front", (0.20, -0.20, 1.20), (0.53, 0.0, 0.93), boxes=[box],
                    observation_ns=i * 10**9, observation_id=f"case14a_{label_a}_{i}",
                )
                sc_a.writer.ingest_frames(
                    [f],
                    config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                    plane_hint=PlaneHint.horizontal(0.90),
                    robot_state=RobotState(
                        robot_id="arm0", timestamp_ns=i * 10**9, clock_id="sim_clk",
                        effectors={"ee0": EffectorState(pose_se3=_se3_trans((0.50, y, 0.93)), jaw_width_m=0.030)},
                    ),
                    mask_hints=[EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=masks["blk"], entity_id_hint="blk", concept_label="blk")],
                )
            snap_a = sc_a.queries.snapshot()
            assert snap_a.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None, label_a
            assert snap_a.entity_lifecycles.get("blk", {}).get("state") != "held_by_effector", label_a
        finally:
            cli_a.close()
            svc_a.shutdown()

    def _render_pair_14(boxes_cur: list[dict[str, Any]], *, obs_ns: int, prefix: str):
        fl, ml = _render_scene_frame(
            "cam_left", (0.16, -0.22, 1.24), (0.52, 0.0, 0.94), boxes=boxes_cur,
            width=240, height=180, fx=260.0, fy=260.0,
            observation_ns=obs_ns, observation_id=f"{prefix}_l",
        )
        fr, mr = _render_scene_frame(
            "cam_right", (0.88, -0.22, 1.24), (0.52, 0.0, 0.94), boxes=boxes_cur,
            width=240, height=180, fx=260.0, fy=260.0,
            observation_ns=obs_ns, observation_id=f"{prefix}_r",
        )
        return [fl, fr], ml, mr

    # --- 14b: Uncalibrated hardware (jaw_pad_calibration=None) on genuine bilateral lift -> stays unknown ---
    svc_b, cli_b, sc_b = _open_scene("neg_14b_uncal", robot=_make_robot_spec(max_jaw=0.08))
    try:
        dp_lift = np.array([-0.05, 0.0, 0.035], dtype=np.float64)
        for i, d_cur in enumerate((np.zeros(3), dp_lift), 1):
            blk = [{"id": "blk", "lo": (0.505 + d_cur[0], -0.012, 0.90 + d_cur[2]), "hi": (0.535 + d_cur[0], 0.012, 0.97 + d_cur[2]), "rgb": (195, 130, 55), "textured": True}]
            fs, ml, mr = _render_pair_14(blk, obs_ns=i * 10**9, prefix=f"uncal_{i}")
            sc_b.writer.ingest_frames(
                fs,
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=i * 10**9, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans(np.array([0.520, 0.0, 0.935]) + d_cur), jaw_width_m=0.030)},
                ),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=ml["blk"], entity_id_hint="blk", concept_label="blk"),
                    EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=mr["blk"], entity_id_hint="blk", concept_label="blk"),
                ],
            )
        snap_b = sc_b.queries.snapshot()
        assert snap_b.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_b.entity_lifecycles.get("blk", {}).get("state") != "held_by_effector"
    finally:
        cli_b.close()
        svc_b.shutdown()

    # --- 14c: Stale jaw telemetry (t=2s omits jaw_width_m -> stale jaw carried forward from t=1s) ---
    svc_c, cli_c, sc_c = _open_scene("neg_14c_stale_jaw", robot=_make_calibrated_robot_spec(max_jaw=0.08))
    try:
        dp_lift = np.array([-0.05, 0.0, 0.035], dtype=np.float64)
        for i, (d_cur, jaw_cur) in enumerate(((np.zeros(3), 0.030), (dp_lift, None)), 1):
            blk = [{"id": "blk", "lo": (0.505 + d_cur[0], -0.012, 0.90 + d_cur[2]), "hi": (0.535 + d_cur[0], 0.012, 0.97 + d_cur[2]), "rgb": (195, 130, 55), "textured": True}]
            fs, ml, mr = _render_pair_14(blk, obs_ns=i * 10**9, prefix=f"stalejaw_{i}")
            sc_c.writer.ingest_frames(
                fs,
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=i * 10**9, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans(np.array([0.520, 0.0, 0.935]) + d_cur), jaw_width_m=jaw_cur)},
                ),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=ml["blk"], entity_id_hint="blk", concept_label="blk"),
                    EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=mr["blk"], entity_id_hint="blk", concept_label="blk"),
                ],
            )
        snap_c = sc_c.queries.snapshot()
        eff_c = snap_c.robot_states["arm0"]["effectors"]["ee0"]
        assert eff_c["jaw_width_m"] == pytest.approx(0.030)
        assert eff_c["jaw_timestamp_ns"] == 1_000_000_000  # preserved stale timestamp, never advanced!
        assert eff_c["held_entity_id"] is None
        assert snap_c.entity_lifecycles.get("blk", {}).get("state") != "held_by_effector"
    finally:
        cli_c.close()
        svc_c.shutdown()

    # --- 14d: Contested jaw-corridor foreign occupancy ---
    svc_d, cli_d, sc_d = _open_scene("neg_14d_contested", robot=_make_calibrated_robot_spec(max_jaw=0.08))
    try:
        dp_lift = np.array([-0.05, 0.0, 0.035], dtype=np.float64)
        for i, d_cur in enumerate((np.zeros(3), dp_lift), 1):
            boxes_d = [
                {"id": "blk", "lo": (0.505 + d_cur[0], -0.012, 0.90 + d_cur[2]), "hi": (0.535 + d_cur[0], 0.012, 0.97 + d_cur[2]), "rgb": (195, 130, 55), "textured": True},
                # Unlabeled foreign obstacle directly inside the calibrated jaw corridor (y in [-0.018, -0.012])!
                {"id": "foreign_chip", "lo": (0.514 + d_cur[0], -0.018, 0.925 + d_cur[2]), "hi": (0.526 + d_cur[0], -0.012, 0.950 + d_cur[2]), "rgb": (220, 50, 50)},
            ]
            fs, ml, mr = _render_pair_14(boxes_d, obs_ns=i * 10**9, prefix=f"cont_{i}")
            sc_d.writer.ingest_frames(
                fs,
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=i * 10**9, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans(np.array([0.520, 0.0, 0.935]) + d_cur), jaw_width_m=0.030)},
                ),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=ml["blk"], entity_id_hint="blk", concept_label="blk"),
                    EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=mr["blk"], entity_id_hint="blk", concept_label="blk"),
                ],
            )
        snap_d = sc_d.queries.snapshot()
        assert snap_d.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_d.entity_lifecycles.get("blk", {}).get("state") != "held_by_effector"
    finally:
        cli_d.close()
        svc_d.shutdown()

    # --- 14e: Unilateral single-pad contact (TCP shifted -15 mm so only +X pad grazes block, -X pad in empty air) ---
    svc_e, cli_e, sc_e = _open_scene("neg_14e_unilateral", robot=_make_calibrated_robot_spec(max_jaw=0.08))
    try:
        dp_lift = np.array([-0.05, 0.0, 0.035], dtype=np.float64)
        for i, d_cur in enumerate((np.zeros(3), dp_lift), 1):
            blk = [{"id": "blk", "lo": (0.505 + d_cur[0], -0.012, 0.90 + d_cur[2]), "hi": (0.535 + d_cur[0], 0.012, 0.97 + d_cur[2]), "rgb": (195, 130, 55), "textured": True}]
            fs, ml, mr = _render_pair_14(blk, obs_ns=i * 10**9, prefix=f"unil_{i}")
            # TCP at x=0.490: +X pad at 0.505 touches block, -X pad at 0.475 is in empty air!
            sc_e.writer.ingest_frames(
                fs,
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=i * 10**9, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans(np.array([0.490, 0.0, 0.935]) + d_cur), jaw_width_m=0.030)},
                ),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=ml["blk"], entity_id_hint="blk", concept_label="blk"),
                    EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=mr["blk"], entity_id_hint="blk", concept_label="blk"),
                ],
            )
        snap_e = sc_e.queries.snapshot()
        assert snap_e.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_e.entity_lifecycles.get("blk", {}).get("state") != "held_by_effector"
    finally:
        cli_e.close()
        svc_e.shutdown()

    # --- 14f: Supported synchronous object translating horizontally (delta_z=0, TCP centered at object) ---
    svc_f, cli_f, sc_f = _open_scene("neg_14f_supported_sync", robot=_make_calibrated_robot_spec(max_jaw=0.08))
    try:
        dp_horiz = np.array([-0.06, 0.0, 0.0], dtype=np.float64)
        for i, d_cur in enumerate((np.zeros(3), dp_horiz), 1):
            blk = [{"id": "blk", "lo": (0.505 + d_cur[0], -0.012, 0.90), "hi": (0.535 + d_cur[0], 0.012, 0.97), "rgb": (195, 130, 55), "textured": True}]
            fs, ml, mr = _render_pair_14(blk, obs_ns=i * 10**9, prefix=f"sync_{i}")
            sc_f.writer.ingest_frames(
                fs,
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=i * 10**9, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans(np.array([0.520, 0.0, 0.935]) + d_cur), jaw_width_m=0.030)},
                ),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=ml["blk"], entity_id_hint="blk", concept_label="blk"),
                    EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=mr["blk"], entity_id_hint="blk", concept_label="blk"),
                ],
            )
        snap_f = sc_f.queries.snapshot()
        assert snap_f.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
        assert snap_f.entity_lifecycles.get("blk", {}).get("state") != "held_by_effector"
    finally:
        cli_f.close()
        svc_f.shutdown()


def test_15_closed_loop_enclosure_proof_positive_and_negative_controls() -> None:
    """Arch same-host positive/negative controls for calibrated closed-loop mechanical enclosure proof (wt_yn0soa4707iq):
      15a. Positive control: enclosed closed D-handle lifted +Z into verified top strut -> narrows stationary_branch
           and clears carried_branch over full slack envelope, while NEVER committing held_by_effector.
      15b. Carried-branch invariance: close unmasked foreign obstacle above vessel still BLOCKS even when enclosure proven!
      15c. Negative control: slippable open L-hook (missing top strut) -> fails closed (keeps both hypotheses).
      15d. Negative control: unseen/occluded top strut (hidden behind foreground occluder) -> fails closed.
      15e. Negative control: stale jaw telemetry (omitted jaw_width_m on second tick) -> fails closed.
      15f. Negative control: uncalibrated hardware (jaw_pad_calibration=None) -> fails closed.
      15g. Negative control: slippable straight -X pull with flat parallel fingers off un-flanged bar -> fails closed.
    """
    # TCP frame: +X_tcp = +Y_world (jaw opening), +Y_tcp = +Z_world (along vertical bar), +Z_tcp = +X_world (tips into loop)
    def _handle_grasp_pose(xyz: Sequence[float]) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        T[:3, 1] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        T[:3, 2] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        T[:3, 3] = np.asarray(xyz, dtype=np.float64)
        return T

    def _d_handle_boxes(*, include_top_strut: bool = True, extra_boxes: Sequence[dict[str, Any]] = ()) -> list[dict[str, Any]]:
        out = [
            {"id": "body", "lo": (0.515, -0.045, 0.900), "hi": (0.605, 0.045, 1.060), "rgb": (70, 62, 58), "textured": True},
            {"id": "handle_bar", "lo": (0.470, -0.008, 0.930), "hi": (0.484, 0.008, 1.030), "rgb": (70, 62, 58), "textured": True},
            {"id": "bottom_strut", "lo": (0.470, -0.008, 0.930), "hi": (0.520, 0.008, 0.944), "rgb": (70, 62, 58), "textured": True},
        ]
        if include_top_strut:
            out.append({"id": "top_strut", "lo": (0.470, -0.008, 1.016), "hi": (0.520, 0.008, 1.030), "rgb": (70, 62, 58), "textured": True})
        out.extend(extra_boxes)
        return out

    tool_cap = Capsule3D((0.0, 0.0, -0.050), (0.0, 0.0, 0.018), 0.010)
    p0 = np.array([0.477, 0.0, 0.996], dtype=np.float64)
    T0 = _handle_grasp_pose(p0)
    T_lift = _handle_grasp_pose(p0 + np.array([0.0, 0.0, 0.045]))
    T_pull_x = _handle_grasp_pose(p0 + np.array([-0.045, 0.0, 0.0]))

    def _run_enclosure_case(
        scene_name: str,
        *,
        robot_spec: RobotSpec,
        boxes: list[dict[str, Any]],
        target_part_ids: tuple[str, ...],
        waypoints: tuple[np.ndarray, ...],
        stale_jaw: bool = False,
    ):
        svc, cli, sc = _open_scene(scene_name, robot=robot_spec)
        try:
            def _ingest_tick(obs_ns: int, oid: str, jaw_w: float | None):
                fl, ml = _render_scene_frame(
                    "cam_left", (0.36, -0.34, 1.12), (0.52, 0.0, 0.98), boxes=boxes,
                    width=260, height=200, fx=280.0, fy=280.0,
                    observation_ns=obs_ns, observation_id=f"{oid}_l",
                )
                fr, mr = _render_scene_frame(
                    "cam_right", (0.36, 0.34, 1.12), (0.52, 0.0, 0.98), boxes=boxes,
                    width=260, height=200, fx=280.0, fy=280.0,
                    observation_ns=obs_ns, observation_id=f"{oid}_r",
                )
                mask_l = np.zeros_like(ml["body"], dtype=bool)
                mask_r = np.zeros_like(mr["body"], dtype=bool)
                for pid in target_part_ids:
                    if pid in ml:
                        mask_l |= ml[pid]
                    if pid in mr:
                        mask_r |= mr[pid]
                sc.writer.ingest_frames(
                    [fl, fr],
                    config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                    plane_hint=PlaneHint.horizontal(0.90),
                    robot_state=RobotState(
                        robot_id="arm0", timestamp_ns=obs_ns, clock_id="sim_clk",
                        effectors={"ee0": EffectorState(pose_se3=T0, jaw_width_m=jaw_w)},
                    ),
                    mask_hints=[
                        EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=mask_l, entity_id_hint="vessel", concept_label="vessel"),
                        EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=mask_r, entity_id_hint="vessel", concept_label="vessel"),
                    ],
                )

            _ingest_tick(1_000_000_000, f"{scene_name}_0", 0.016)
            if stale_jaw:
                _ingest_tick(2_000_000_000, f"{scene_name}_1", None)

            ents = sc.queries.entities().entity_states_3d
            vessel_obb = _obb_from_dict(ents["vessel"]["obb"])
            verdict = sc.queries.check_clearance(
                SweptPathQuery(
                    waypoints=waypoints,
                    tool_capsule=tool_cap,
                    held_obb=vessel_obb,
                    held_obb_frame="world",
                    exclude_initial_held_volume=True,
                    proposed_payload_entity_id="vessel",
                    exclude_support_plane_m=0.015,
                    safety_margin_m=0.005,
                ),
                robot_id="arm0",
                effector_id="ee0",
            )
            snap_after = sc.queries.snapshot()
            return verdict, snap_after
        finally:
            cli.close()
            svc.shutdown()

    cal_spec = _make_calibrated_robot_spec(
        max_jaw=0.08,
        pad_width_y_m=0.024,
        pad_length_z_m=0.036,
        finger_thickness_m=0.010,
        contact_tol_m=0.006,
        tool_capsules_local=(tool_cap,),
    )
    uncal_spec = RobotSpec(
        robot_id="arm0",
        effectors={"ee0": EffectorSpec(max_jaw_width_m=0.08, tool_capsules_local=(tool_cap,))},
    )

    # 15a: Positive control — enclosed closed D-handle lifted +Z into verified top strut!
    v_enc, snap_enc = _run_enclosure_case(
        "encl_15a_positive",
        robot_spec=cal_spec,
        boxes=_d_handle_boxes(include_top_strut=True),
        target_part_ids=("body", "handle_bar", "top_strut", "bottom_strut"),
        waypoints=(T0, T_lift),
    )
    dhp_a = v_enc.metrics["dual_hypothesis_probe"]
    assert dhp_a["closed_loop_enclosure"]["proven"] is True, dhp_a
    assert dhp_a["closed_loop_enclosure"]["mode"] == "closed_loop_strut_interlock", dhp_a
    assert dhp_a["stationary_branch_narrowed_by_enclosure"] is True, dhp_a
    assert dhp_a["stationary_branch"]["decision"] == "blocked", dhp_a
    assert v_enc.status == "clear", v_enc.to_dict()
    assert v_enc.reason == "dual_hypothesis_probe_closed_loop_enclosure_certified"
    # Probe-specific mechanical constraint MUST NEVER commit rigid held_by_effector!
    assert snap_enc.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
    assert snap_enc.entity_lifecycles.get("vessel", {}).get("state") != "held_by_effector"

    # 15b: Carried-branch invariance — unmasked foreign obstacle 10 mm above vessel body STILL BLOCKS!
    overhead_bar = {"id": "overhead_bar", "lo": (0.535, -0.025, 1.070), "hi": (0.585, 0.025, 1.095), "rgb": (210, 65, 65)}
    v_blk, _ = _run_enclosure_case(
        "encl_15b_carried_blocks",
        robot_spec=cal_spec,
        boxes=_d_handle_boxes(include_top_strut=True, extra_boxes=(overhead_bar,)),
        target_part_ids=("body", "handle_bar", "top_strut", "bottom_strut"),
        waypoints=(T0, T_lift),
    )
    dhp_b = v_blk.metrics["dual_hypothesis_probe"]
    assert dhp_b["closed_loop_enclosure"]["proven"] is True, dhp_b
    assert v_blk.status == "blocked", v_blk.to_dict()
    assert dhp_b["carried_branch"]["decision"] == "blocked", dhp_b
    assert v_blk.safe_travel_distance_m <= 0.015, v_blk.to_dict()

    # 15c: Negative control — slippable open L-hook (missing top strut) -> fails closed!
    v_open, _ = _run_enclosure_case(
        "encl_15c_slippable_open",
        robot_spec=cal_spec,
        boxes=_d_handle_boxes(include_top_strut=False),
        target_part_ids=("body", "handle_bar", "bottom_strut"),
        waypoints=(T0, T_lift),
    )
    dhp_c = v_open.metrics["dual_hypothesis_probe"]
    assert dhp_c["closed_loop_enclosure"]["proven"] is False, dhp_c
    assert dhp_c["closed_loop_enclosure"]["reason"] == "missing_or_unobserved_closing_strut", dhp_c
    assert dhp_c["stationary_branch_narrowed_by_enclosure"] is False, dhp_c

    # 15d: Negative control — unseen/occluded top strut (opaque baffles hide ONLY top strut from BOTH cameras)!
    baffle_l = {"id": "baffle_l", "lo": (0.468, -0.068, 1.025), "hi": (0.505, -0.048, 1.060), "rgb": (130, 130, 135)}
    baffle_r = {"id": "baffle_r", "lo": (0.468, 0.048, 1.025), "hi": (0.505, 0.068, 1.060), "rgb": (130, 130, 135)}
    v_occ, _ = _run_enclosure_case(
        "encl_15d_unseen_strut",
        robot_spec=cal_spec,
        boxes=_d_handle_boxes(include_top_strut=True, extra_boxes=(baffle_l, baffle_r)),
        target_part_ids=("body", "handle_bar", "top_strut", "bottom_strut"),
        waypoints=(T0, T_lift),
    )
    dhp_d = v_occ.metrics["dual_hypothesis_probe"]
    assert dhp_d["closed_loop_enclosure"]["proven"] is False, dhp_d
    assert dhp_d["closed_loop_enclosure"]["reason"] == "missing_or_unobserved_closing_strut", dhp_d
    assert dhp_d["stationary_branch_narrowed_by_enclosure"] is False, dhp_d
    assert v_occ.status in ("blocked", "unknown"), v_occ.to_dict()

    # 15e: Negative control — stale jaw telemetry -> fails closed!
    v_stale, _ = _run_enclosure_case(
        "encl_15e_stale_jaw",
        robot_spec=cal_spec,
        boxes=_d_handle_boxes(include_top_strut=True),
        target_part_ids=("body", "handle_bar", "top_strut", "bottom_strut"),
        waypoints=(T0, T_lift),
        stale_jaw=True,
    )
    dhp_e = v_stale.metrics["dual_hypothesis_probe"]
    assert dhp_e["closed_loop_enclosure"]["proven"] is False, dhp_e
    assert dhp_e["closed_loop_enclosure"]["reason"] == "stale_jaw_or_pose_camera_skew", dhp_e
    assert dhp_e["stationary_branch_narrowed_by_enclosure"] is False, dhp_e
    assert v_stale.status == "blocked", v_stale.to_dict()

    # 15f: Negative control — uncalibrated hardware (jaw_pad_calibration=None) -> fails closed!
    v_uncal, _ = _run_enclosure_case(
        "encl_15f_uncalibrated",
        robot_spec=uncal_spec,
        boxes=_d_handle_boxes(include_top_strut=True),
        target_part_ids=("body", "handle_bar", "top_strut", "bottom_strut"),
        waypoints=(T0, T_lift),
    )
    dhp_f = v_uncal.metrics["dual_hypothesis_probe"]
    assert dhp_f["closed_loop_enclosure"]["proven"] is False, dhp_f
    assert dhp_f["closed_loop_enclosure"]["reason"] == "missing_jaw_pad_calibration", dhp_f
    assert dhp_f["stationary_branch_narrowed_by_enclosure"] is False, dhp_f
    assert v_uncal.status == "blocked", v_uncal.to_dict()

    # 15g: Negative control — slippable straight -X pull with flat parallel fingers off un-flanged straight bar!
    v_slip, _ = _run_enclosure_case(
        "encl_15g_slippable_axial_pull",
        robot_spec=cal_spec,
        boxes=_d_handle_boxes(include_top_strut=True),
        target_part_ids=("body", "handle_bar", "top_strut", "bottom_strut"),
        waypoints=(T0, T_pull_x),
    )
    dhp_g = v_slip.metrics["dual_hypothesis_probe"]
    assert dhp_g["closed_loop_enclosure"]["proven"] is False, dhp_g
    assert dhp_g["closed_loop_enclosure"]["reason"] == "slippable_along_probe_direction", dhp_g
    assert dhp_g["stationary_branch_narrowed_by_enclosure"] is False, dhp_g

    # 15h: A redundant collinear midpoint on the identical straight lift must keep the same proof!
    T_mid = _handle_grasp_pose(p0 + np.array([0.0, 0.0, 0.0225]))
    v_collinear, _ = _run_enclosure_case(
        "encl_15h_collinear_midpoint",
        robot_spec=cal_spec,
        boxes=_d_handle_boxes(include_top_strut=True),
        target_part_ids=("body", "handle_bar", "top_strut", "bottom_strut"),
        waypoints=(T0, T_mid, T_lift),
    )
    dhp_h = v_collinear.metrics["dual_hypothesis_probe"]
    assert dhp_h["closed_loop_enclosure"]["proven"] is True, dhp_h
    assert dhp_h["closed_loop_enclosure"]["mode"] == "closed_loop_strut_interlock", dhp_h
    assert dhp_h["stationary_branch_narrowed_by_enclosure"] is True, dhp_h
    assert v_collinear.status == "clear", v_collinear.to_dict()

    # 15i: A genuinely kinked path needs its own evidence and must name the blocking path constraint.
    T_kink = _handle_grasp_pose(p0 + np.array([0.0, 0.020, 0.0225]))
    v_kink, _ = _run_enclosure_case(
        "encl_15i_kinked_path",
        robot_spec=cal_spec,
        boxes=_d_handle_boxes(include_top_strut=True),
        target_part_ids=("body", "handle_bar", "top_strut", "bottom_strut"),
        waypoints=(T0, T_kink, T_lift),
    )
    dhp_i = v_kink.metrics["dual_hypothesis_probe"]
    assert dhp_i["closed_loop_enclosure"]["proven"] is False, dhp_i
    assert dhp_i["closed_loop_enclosure"]["reason"] == "enclosure_path_unsupported", dhp_i
    assert dhp_i["closed_loop_enclosure"]["violated_path_constraint"] == "waypoint_off_the_straight_segment", dhp_i
    assert dhp_i["stationary_branch_narrowed_by_enclosure"] is False, dhp_i
    assert v_kink.status != "clear", v_kink.to_dict()


def test_16_odd_stride_entity_voxel_ownership_prevents_carried_self_collision_without_dilation() -> None:
    """Odd ClearanceField stride (480x480 -> eff_st=3) vs large-mask st=2 must own 100% of masked pixels without dilating onto a 20 mm unlabeled obstacle."""
    svc, client, sc = _open_scene("odd_stride_ownership_16", robot=_make_robot_spec())
    try:
        vessel = _vessel_boxes(z0=0.90)
        # Unlabeled foreign obstacle positioned 20 mm clear of vessel's +Y wall (vessel y_hi = 0.295 -> obs y_lo = 0.315)
        foreign_obs = {"id": "foreign_obs", "lo": (0.50, 0.315, 0.90), "hi": (0.58, 0.365, 1.06), "rgb": (205, 70, 65)}
        all_boxes = [*vessel, foreign_obs]
        # 480x480 yields ClearanceField eff_st = ceil(sqrt(230400/26000)) = 3 (odd!),
        # while the close camera renders vessel mask > 4000 px so pile_clustering uses st = 2 (even!).
        f0, m0 = _render_scene_frame(
            "cam_front", (0.14, 0.05, 1.18), (0.53, 0.25, 0.98), boxes=all_boxes,
            width=480, height=480, fx=520.0, fy=520.0,
            observation_ns=1_000_000_000, observation_id="odd16_f0",
        )
        f1, m1 = _render_scene_frame(
            "cam_side", (0.36, -0.14, 1.16), (0.53, 0.25, 0.98), boxes=all_boxes,
            width=480, height=480, fx=520.0, fy=520.0,
            observation_ns=1_000_000_000, observation_id="odd16_s0",
        )
        vm0 = m0["body"] | m0["handle_bar"] | m0["handle_bottom"] | m0["handle_top"]
        vm1 = m1["body"] | m1["handle_bar"] | m1["handle_bottom"] | m1["handle_top"]
        assert int(np.count_nonzero(vm0)) > 4000, f"Expected >4000 px mask to trigger st=2 vs eff_st=3, got {int(np.count_nonzero(vm0))}"
        sc.writer.ingest_frames(
            [f0, f1],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=2),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=vm0, entity_id_hint="vessel", concept_label="vessel", observed_instance_mask=True),
                EntityMaskHint2D(camera_id="cam_side", mask_bool_hw=vm1, entity_id_hint="vessel", concept_label="vessel", observed_instance_mask=True),
            ],
        )
        ents = sc.queries.entities().entity_states_3d
        vessel_obb = _obb_from_dict(ents["vessel"]["obb"])
        t0 = np.array([0.456, 0.251, 0.970], dtype=np.float64)
        tool_cap = Capsule3D((-0.07, 0.0, 0.0), (0.012, 0.0, 0.0), 0.018)

        # A) Straight -X pull + mild lift MUST clear carried_branch (zero self-collision on odd-stride voxels!)
        v_clear = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([-0.08, 0.0, 0.025]))),
                tool_capsule=tool_cap,
                held_obb=vessel_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="vessel",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        dhp_c = v_clear.metrics["dual_hypothesis_probe"]
        assert dhp_c["carried_branch"]["decision"] == "clear", v_clear.to_dict()
        assert v_clear.status == "clear", v_clear.to_dict()

        # B) Sweeping +Y into the 20 mm unlabeled foreign obstacle MUST STILL STRICTLY BLOCK!
        v_blk = sc.queries.check_clearance(
            SweptPathQuery(
                waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([0.0, 0.06, 0.02]))),
                tool_capsule=tool_cap,
                held_obb=vessel_obb,
                held_obb_frame="world",
                proposed_payload_entity_id="vessel",
                exclude_support_plane_m=0.015,
                safety_margin_m=0.006,
            )
        )
        assert v_blk.status == "blocked", v_blk.to_dict()
        assert v_blk.metrics["dual_hypothesis_probe"]["carried_branch"]["decision"] == "blocked", v_blk.to_dict()
    finally:
        client.close()
        svc.shutdown()


def test_17_alcove_verified_masked_entity_stays_verified_and_still_rejects_foreign_swap() -> None:
    """Stationary verified masked vessel inside an enclosing alcove stays `in_fov_verified` across revisions 1..5, while a post-occlusion foreign swap still fails closed."""
    svc, client, sc = _open_scene("alcove_tracking_17", robot=_make_robot_spec())
    try:
        hotplate = {"id": "hotplate", "lo": (0.47, 0.16, 0.90), "hi": (0.67, 0.34, 0.932), "rgb": (55, 58, 62)}
        alcove_back = {"id": "alcove_back", "lo": (0.610, 0.16, 0.932), "hi": (0.67, 0.34, 1.24), "rgb": (48, 52, 58)}
        alcove_top = {"id": "alcove_top", "lo": (0.47, 0.16, 1.15), "hi": (0.67, 0.34, 1.24), "rgb": (52, 56, 62)}
        vessel = _vessel_boxes(z0=0.932)
        alcove_boxes = [hotplate, alcove_back, alcove_top, *vessel]

        # 5 consecutive revisions with tracking enabled: must NEVER degrade to occlusion_reentry_rejected_foreign_object
        for rev_i in range(1, 6):
            ns_i = rev_i * 1_000_000_000
            f_f, m_f = _render_scene_frame(
                "cam_front", (0.04, -0.06, 1.30), (0.54, 0.25, 1.02), boxes=alcove_boxes,
                observation_ns=ns_i, observation_id=f"alc17_f_{rev_i}",
            )
            f_s, m_s = _render_scene_frame(
                "cam_side", (0.40, -0.24, 1.24), (0.54, 0.25, 1.02), boxes=alcove_boxes,
                observation_ns=ns_i, observation_id=f"alc17_s_{rev_i}",
            )
            vm_f = m_f["body"] | m_f["handle_bar"] | m_f["handle_bottom"] | m_f["handle_top"]
            vm_s = m_s["body"] | m_s["handle_bar"] | m_s["handle_bottom"] | m_s["handle_top"]
            sc.writer.ingest_frames(
                [f_f, f_s],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, enable_tracking=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=vm_f, entity_id_hint="vessel", concept_label="vessel", observed_instance_mask=True),
                    EntityMaskHint2D(camera_id="cam_side", mask_bool_hw=vm_s, entity_id_hint="vessel", concept_label="vessel", observed_instance_mask=True),
                ],
            )
            snap_i = sc.queries.snapshot()
            lc_v = snap_i.entity_lifecycles.get("vessel")
            assert lc_v is not None and lc_v["state"] == "in_fov_verified", f"rev={rev_i} degraded: {lc_v}"
            assert snap_i.entity_states_3d["vessel"]["visibility"] == "verified", f"rev={rev_i}"

        # Rev 6: Occlude vessel completely with a foreground screen
        screen = {"id": "screen", "lo": (0.34, 0.04, 0.90), "hi": (0.40, 0.42, 1.26), "rgb": (140, 140, 145)}
        f_occ_f, _ = _render_scene_frame(
            "cam_front", (0.04, -0.06, 1.30), (0.54, 0.25, 1.02), boxes=[*alcove_boxes, screen],
            observation_ns=6_000_000_000, observation_id="alc17_f_6",
        )
        f_occ_s, _ = _render_scene_frame(
            "cam_side", (0.40, -0.24, 1.24), (0.54, 0.25, 1.02), boxes=[*alcove_boxes, screen],
            observation_ns=6_000_000_000, observation_id="alc17_s_6",
        )
        sc.writer.ingest_frames(
            [f_occ_f, f_occ_s],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, enable_tracking=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[],
        )
        snap_occ = sc.queries.snapshot()
        assert snap_occ.entity_lifecycles["vessel"]["state"] == "unknown", snap_occ.entity_lifecycles["vessel"]

        # Rev 7: Remove screen and swap in a genuinely different small bright-red block WITH a spoofed "vessel" mask hint
        foreign_blk = {"id": "foreign_blk", "lo": (0.52, 0.23, 0.932), "hi": (0.56, 0.27, 0.972), "rgb": (225, 35, 30)}
        swap_boxes = [hotplate, alcove_back, alcove_top, foreign_blk]
        f_sw_f, m_sw_f = _render_scene_frame(
            "cam_front", (0.04, -0.06, 1.30), (0.54, 0.25, 1.02), boxes=swap_boxes,
            observation_ns=7_000_000_000, observation_id="alc17_f_7",
        )
        f_sw_s, m_sw_s = _render_scene_frame(
            "cam_side", (0.40, -0.24, 1.24), (0.54, 0.25, 1.02), boxes=swap_boxes,
            observation_ns=7_000_000_000, observation_id="alc17_s_7",
        )
        sc.writer.ingest_frames(
            [f_sw_f, f_sw_s],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, enable_tracking=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_sw_f["foreign_blk"], entity_id_hint="vessel", concept_label="vessel", observed_instance_mask=True),
                EntityMaskHint2D(camera_id="cam_side", mask_bool_hw=m_sw_s["foreign_blk"], entity_id_hint="vessel", concept_label="vessel", observed_instance_mask=True),
            ],
        )
        snap_sw = sc.queries.snapshot()
        lc_sw = snap_sw.entity_lifecycles["vessel"]
        assert lc_sw["state"] == "unknown", lc_sw
        assert lc_sw["reason"] == "occlusion_reentry_rejected_foreign_object", lc_sw
    finally:
        client.close()
        svc.shutdown()


def test_18_stationary_elevated_residuals_do_not_clone_across_revisions() -> None:
    """Stationary elevated unmasked background fixtures (Step 5b grounded-extended) stay stably matched and never clone `res_*` copies across 8 revisions."""
    svc, client, sc = _open_scene("residual_dedup_18", robot=None)
    try:
        # Masked foreground block + two stationary elevated unmasked background fixtures (vgap in [0.08, 0.14] <= 0.16)
        fg_blk = {"id": "fg_blk", "lo": (0.48, -0.04, 0.90), "hi": (0.56, 0.04, 0.98), "rgb": (55, 130, 210)}
        bg_ledge_a = {"id": "bg_a", "lo": (0.72, -0.24, 1.00), "hi": (0.78, -0.14, 1.12), "rgb": (125, 115, 105)}
        bg_ledge_b = {"id": "bg_b", "lo": (0.72, 0.12, 1.02), "hi": (0.78, 0.22, 1.14), "rgb": (105, 120, 130)}
        boxes = [fg_blk, bg_ledge_a, bg_ledge_b]
        # Brief transient occluder on rev 4 covering bg_ledge_a only
        transient_occ = {"id": "occ", "lo": (0.58, -0.28, 0.90), "hi": (0.62, -0.10, 1.18), "rgb": (150, 150, 155)}

        res_counts: list[int] = []
        for rev_i in range(1, 9):
            cur_boxes = [*boxes, transient_occ] if rev_i == 4 else boxes
            f_i, m_i = _render_scene_frame(
                "cam_front", (0.05, 0.0, 1.24), (0.65, 0.0, 1.00), boxes=cur_boxes,
                observation_ns=rev_i * 1_000_000_000, observation_id=f"res18_{rev_i}",
            )
            sc.writer.ingest_frames(
                [f_i],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, enable_tracking=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m_i["fg_blk"], entity_id_hint="fg_blk", concept_label="fg_blk", observed_instance_mask=True),
                ],
            )
            ents_i = sc.queries.entities().entity_states_3d
            res_ids = sorted(k for k in ents_i if k.startswith("res_"))
            res_counts.append(len(res_ids))
            # Verify no two surviving res_* entities duplicate the same 3D centroid within 35 mm!
            for idx_a in range(len(res_ids)):
                ca = np.asarray(ents_i[res_ids[idx_a]]["obb"]["center_xyz_m"], dtype=np.float64)
                for idx_b in range(idx_a + 1, len(res_ids)):
                    cb = np.asarray(ents_i[res_ids[idx_b]]["obb"]["center_xyz_m"], dtype=np.float64)
                    assert float(np.linalg.norm(ca - cb)) > 0.035, (
                        f"rev={rev_i} duplicate residuals {res_ids[idx_a]} & {res_ids[idx_b]} at {ca} vs {cb}"
                    )
        assert res_counts[0] >= 2, f"Expected >=2 background residuals, got {res_counts}"
        assert res_counts[-1] == res_counts[0], f"Residual count grew across revisions: {res_counts}"
    finally:
        client.close()
        svc.shutdown()


def test_19_multi_concept_enclosing_fixture_overlap_preserves_handle_wrap_and_keeps_peer_ambiguity() -> None:
    """Prompting an enclosing alcove fixture alongside a handled vessel preserves `handle_wrap` ready proposals (even with overlapping parent mask) while keeping same-concept/peer splits ambiguous."""
    hotplate = {"id": "hotplate", "lo": (0.47, 0.16, 0.90), "hi": (0.69, 0.34, 0.932), "rgb": (55, 58, 62)}
    alcove_back = {"id": "alcove_back", "lo": (0.615, 0.16, 0.932), "hi": (0.69, 0.34, 1.24), "rgb": (48, 52, 58)}
    alcove_top = {"id": "alcove_top", "lo": (0.47, 0.16, 1.15), "hi": (0.69, 0.34, 1.24), "rgb": (52, 56, 62)}
    # Compact carafe body seated inside the alcove + protruding vertical D-handle along -X
    vessel = [
        {"id": "body", "lo": (0.530, 0.215, 0.932), "hi": (0.605, 0.285, 1.095), "rgb": (75, 115, 165)},
        {"id": "handle_top", "lo": (0.462, 0.242, 1.055), "hi": (0.532, 0.258, 1.072), "rgb": (35, 38, 42)},
        {"id": "handle_bottom", "lo": (0.462, 0.242, 0.955), "hi": (0.532, 0.258, 0.972), "rgb": (35, 38, 42)},
        {"id": "handle_bar", "lo": (0.462, 0.242, 0.955), "hi": (0.480, 0.258, 1.072), "rgb": (35, 38, 42)},
    ]
    all_boxes = [hotplate, alcove_back, alcove_top, *vessel]

    # 3 cameras: left-front, right-front, and front-elevated so both +Y and -Y sides of the handle have clear pad space
    cam_specs = [
        ("cam_left", (0.28, 0.54, 1.06), (0.50, 0.25, 1.01)),
        ("cam_right", (0.28, -0.04, 1.06), (0.50, 0.25, 1.01)),
        ("cam_front", (0.10, 0.25, 1.26), (0.54, 0.25, 1.01)),
    ]
    frames = []
    masks_by_cam = {}
    for cid, pos, tgt in cam_specs:
        fr, mk = _render_scene_frame(
            cid, pos, tgt, boxes=all_boxes,
            width=360, height=300, fx=420.0, fy=420.0,
            observation_ns=1_000_000_000, observation_id=f"mc19_{cid}",
        )
        frames.append(fr)
        masks_by_cam[cid] = mk

    for mode_lbl, include_vessel_in_fixture_mask in (("disjoint_fixture", False), ("over_inclusive_fixture", True)):
        svc, client, sc = _open_scene(f"mc19_{mode_lbl}", robot=_make_robot_spec())
        try:
            hints = []
            for cid, _, _ in cam_specs:
                mk = masks_by_cam[cid]
                vm = mk["body"] | mk["handle_bar"] | mk["handle_bottom"] | mk["handle_top"]
                fm = mk["hotplate"] | mk["alcove_back"] | mk["alcove_top"]
                if include_vessel_in_fixture_mask:
                    fm = fm | vm
                hints.append(
                    EntityMaskHint2D(camera_id=cid, mask_bool_hw=vm, entity_id_hint="handled_vessel", concept_label="handled_vessel", observed_instance_mask=True)
                )
                hints.append(
                    EntityMaskHint2D(camera_id=cid, mask_bool_hw=fm, entity_id_hint="enclosing_fixture", concept_label="enclosing_fixture", observed_instance_mask=True)
                )
            sc.writer.ingest_frames(
                frames,
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                mask_hints=hints,
            )
            ents_res = sc.queries.entities()
            assert ents_res.ambiguous_entity_ids == (), f"{mode_lbl}: unexpected ambiguity {ents_res.ambiguous_entity_ids}"
            assert ents_res.entity_states_3d["handled_vessel"]["label_ambiguity"] is False, mode_lbl
            assert ents_res.entity_states_3d["handled_vessel"]["concept_label"] == "handled_vessel", mode_lbl

            # The two observed sides support handle synthesis. The exact pad footprint still needs evidence.
            cq = sc.queries.propose_contacts("handled_vessel", ContactProposalParams(contact_mode="handle_wrap", robot_id="arm0", effector_id="ee0"))
            assert_unverified_contact(cq)
            assert len(cq.candidates) >= 1

            # 2) Extracting handled_vessel out of the alcove must clear (no parent mask contesting child voxels!),
            #    while pushing +X back into alcove_back must strictly block!
            v_obb = _obb_from_dict(ents_res.entity_states_3d["handled_vessel"]["obb"])
            t0 = np.array([0.445, 0.250, 1.010], dtype=np.float64)
            tool_cap = Capsule3D((-0.07, 0.0, 0.0), (0.012, 0.0, 0.0), 0.018)
            v_out = sc.queries.check_clearance(
                SweptPathQuery(
                    waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([-0.08, 0.0, 0.025]))),
                    tool_capsule=tool_cap,
                    held_obb=v_obb,
                    held_obb_frame="world",
                    proposed_payload_entity_id="handled_vessel",
                    exclude_support_plane_m=0.015,
                    safety_margin_m=0.006,
                )
            )
            assert v_out.status == "clear", f"{mode_lbl}: {v_out.to_dict()}"
            v_back = sc.queries.check_clearance(
                SweptPathQuery(
                    waypoints=(_se3_trans(t0), _se3_trans(t0 + np.array([0.04, 0.0, 0.01]))),
                    tool_capsule=tool_cap,
                    held_obb=v_obb,
                    held_obb_frame="world",
                    proposed_payload_entity_id="handled_vessel",
                    exclude_support_plane_m=0.015,
                    safety_margin_m=0.006,
                )
            )
            assert v_back.status == "blocked", f"{mode_lbl}: {v_back.to_dict()}"
        finally:
            client.close()
            svc.shutdown()

    # Negative control: same-base-label split (even at enclosing scale) MUST STILL trigger label_ambiguity=True!
    svc_n, client_n, sc_n = _open_scene("mc19_neg_same_label", robot=None)
    try:
        mk_f = masks_by_cam["cam_front"]
        vm_f = mk_f["body"] | mk_f["handle_bar"] | mk_f["handle_bottom"] | mk_f["handle_top"]
        fm_f = mk_f["hotplate"] | mk_f["alcove_back"] | mk_f["alcove_top"] | vm_f
        sc_n.writer.ingest_frames(
            [frames[2]],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=False, stride=1),
            plane_hint=PlaneHint.horizontal(0.90),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=fm_f, entity_id_hint="same_obj", concept_label="same_obj", observed_instance_mask=True),
                EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=vm_f, entity_id_hint="same_obj_1", concept_label="same_obj", observed_instance_mask=True),
            ],
        )
        ents_n = sc_n.queries.entities()
        assert set(ents_n.ambiguous_entity_ids) == {"same_obj", "same_obj_1"}, ents_n
    finally:
        client_n.close()
        svc_n.shutdown()


def test_20_arch_counterexamples_pad_air_gap_partial_strut_gaps_and_depth_separated_edges() -> None:
    """Arch counterexamples (wt_cpo7v36wvv5x): separated jaw apertures, partial strut gaps, junction gaps, depth-separated 2D-overlapping edges, and split walls MUST fail closed."""
    from evidencescene.protocol.robot import ParallelJawPadCalibration

    # 20a: Separated jaw apertures (30 mm block; 30 mm binds, 30.5/32/34/38/46 mm leave unbound!)
    pad_cal_a = ParallelJawPadCalibration(
        pad_width_y_m=0.026, pad_length_z_m=0.036, finger_thickness_m=0.012, contact_tol_m=0.006,
    )
    spec_a = RobotSpec(
        robot_id="arm0",
        effectors={
            "ee0": EffectorSpec(
                max_jaw_width_m=0.08,
                tool_capsules_local=(Capsule3D((0.0, 0.0, -0.05), (0.0, 0.0, 0.01), 0.015),),
                jaw_pad_calibration=pad_cal_a,
            )
        },
    )
    for jaw_w, expect_bound in (
        (0.030, True),
        (0.0305, False),
        (0.032, False),
        (0.034, False),
        (0.038, False),
        (0.046, False),
    ):
        svc_a, cli_a, sc_a = _open_scene(f"pad_gap_{int(round(jaw_w * 10000))}", robot=spec_a)
        try:
            b0 = [{"id": "crate", "lo": (0.485, -0.015, 0.90), "hi": (0.515, 0.015, 0.96), "rgb": (65, 130, 195), "textured": True}]
            b1 = [{"id": "crate", "lo": (0.485, -0.015, 0.955), "hi": (0.515, 0.015, 1.015), "rgb": (65, 130, 195), "textured": True}]
            f0, m0 = _render_scene_frame(
                "cam_front", (0.20, -0.22, 1.24), (0.50, 0.0, 0.95), boxes=b0,
                observation_ns=1_000_000_000, observation_id=f"pg20_{jaw_w}_f0",
            )
            f0_b, m0_b = _render_scene_frame(
                "cam_back", (0.76, 0.22, 1.24), (0.50, 0.0, 0.95), boxes=b0,
                observation_ns=1_000_000_000, observation_id=f"pg20_{jaw_w}_b0",
            )
            f1, m1 = _render_scene_frame(
                "cam_front", (0.20, -0.22, 1.24), (0.50, 0.0, 0.95), boxes=b1,
                observation_ns=2_000_000_000, observation_id=f"pg20_{jaw_w}_f1",
            )
            f1_b, m1_b = _render_scene_frame(
                "cam_back", (0.76, 0.22, 1.24), (0.50, 0.0, 0.95), boxes=b1,
                observation_ns=2_000_000_000, observation_id=f"pg20_{jaw_w}_b1",
            )
            sc_a.writer.ingest_frames(
                [f0, f0_b],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans((0.50, 0.0, 0.935)), jaw_width_m=jaw_w)},
                ),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m0["crate"], entity_id_hint="crate", concept_label="crate"),
                    EntityMaskHint2D(camera_id="cam_back", mask_bool_hw=m0_b["crate"], entity_id_hint="crate", concept_label="crate"),
                ],
            )
            sc_a.writer.ingest_frames(
                [f1, f1_b],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=2_000_000_000, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans((0.50, 0.0, 0.990)), jaw_width_m=jaw_w)},
                ),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=m1["crate"], entity_id_hint="crate", concept_label="crate"),
                    EntityMaskHint2D(camera_id="cam_back", mask_bool_hw=m1_b["crate"], entity_id_hint="crate", concept_label="crate"),
                ],
            )
            snap_a = sc_a.queries.snapshot()
            held_a = snap_a.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"]
            lc_state_a = snap_a.entity_lifecycles.get("crate", {}).get("state")
            if expect_bound:
                assert held_a == "crate" and lc_state_a == "held_by_effector", f"jaw_w={jaw_w}: {held_a}, {lc_state_a}"
            else:
                assert held_a is None and lc_state_a != "held_by_effector", f"jaw_w={jaw_w} falsely bound separated block: {held_a}, {lc_state_a}"
        finally:
            cli_a.close()
            svc_a.shutdown()

    # 20b: Closed-loop 3D continuity controls (partial strut gaps, junction gaps, depth-separated 2D-overlapping edges, split opposing wall)
    def _handle_pose(pos_w: np.ndarray) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        T[:3, 3] = pos_w
        return T

    pad_cal_b = ParallelJawPadCalibration(
        pad_width_y_m=0.028, pad_length_z_m=0.036, finger_thickness_m=0.010, contact_tol_m=0.006,
    )
    tool_cap_b = Capsule3D((0.0, 0.0, -0.050), (0.0, 0.0, 0.018), 0.010)
    spec_b = RobotSpec(
        robot_id="arm0",
        effectors={"ee0": EffectorSpec(max_jaw_width_m=0.08, tool_capsules_local=(tool_cap_b,), jaw_pad_calibration=pad_cal_b)},
    )
    p0_b = np.array([0.477, 0.0, 0.996], dtype=np.float64)
    T0_b = _handle_pose(p0_b)
    T_lift_b = _handle_pose(p0_b + np.array([0.0, 0.0, 0.045]))

    def _base_loop() -> list[dict[str, Any]]:
        return [
            {"id": "body", "lo": (0.516, -0.048, 0.900), "hi": (0.616, 0.048, 1.060), "rgb": (78, 128, 185), "textured": True},
            {"id": "handle_bar", "lo": (0.470, -0.008, 0.954), "hi": (0.484, 0.008, 1.030), "rgb": (70, 62, 58), "textured": True},
            {"id": "bottom_strut", "lo": (0.470, -0.008, 0.954), "hi": (0.520, 0.008, 0.968), "rgb": (70, 62, 58), "textured": True},
            {"id": "top_strut", "lo": (0.470, -0.008, 1.016), "hi": (0.520, 0.008, 1.030), "rgb": (70, 62, 58), "textured": True},
        ]

    def _eval_loop(name: str, boxes: list[dict[str, Any]]) -> Any:
        svc_b, cli_b, sc_b = _open_scene(name, robot=spec_b)
        try:
            fl, ml = _render_scene_frame(
                "cam_left", (0.36, -0.34, 1.12), (0.52, 0.0, 0.98), boxes=boxes,
                width=260, height=200, fx=280.0, fy=280.0, observation_ns=1_000_000_000, observation_id=f"{name}_l",
            )
            fr, mr = _render_scene_frame(
                "cam_right", (0.36, 0.34, 1.12), (0.52, 0.0, 0.98), boxes=boxes,
                width=260, height=200, fx=280.0, fy=280.0, observation_ns=1_000_000_000, observation_id=f"{name}_r",
            )
            mask_l = np.zeros_like(next(iter(ml.values())), dtype=bool)
            mask_r = np.zeros_like(next(iter(mr.values())), dtype=bool)
            for b in boxes:
                mask_l |= ml[b["id"]]
                mask_r |= mr[b["id"]]
            sc_b.writer.ingest_frames(
                [fl, fr],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=T0_b, jaw_width_m=0.016)},
                ),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=mask_l, entity_id_hint="vessel", concept_label="vessel"),
                    EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=mask_r, entity_id_hint="vessel", concept_label="vessel"),
                ],
            )
            v_obb = _obb_from_dict(sc_b.queries.entities().entity_states_3d["vessel"]["obb"])
            return sc_b.queries.check_clearance(
                SweptPathQuery(
                    waypoints=(T0_b, T_lift_b),
                    tool_capsule=tool_cap_b,
                    held_obb=v_obb,
                    held_obb_frame="world",
                    proposed_payload_entity_id="vessel",
                    exclude_support_plane_m=0.015,
                    safety_margin_m=0.006,
                ),
                robot_id="arm0",
                effector_id="ee0",
            )
        finally:
            cli_b.close()
            svc_b.shutdown()

    # Positive control: unbroken 3D closed loop still certifies!
    v_ok = _eval_loop("loop20_solid", _base_loop())
    assert v_ok.status == "clear" and v_ok.metrics["dual_hypothesis_probe"]["closed_loop_enclosure"]["proven"] is True

    # Partial top-strut gaps (4 mm, 8 mm, 12 mm, 16 mm, 20 mm) MUST ALL fail closed!
    for gap_m in (0.004, 0.008, 0.012, 0.016, 0.020):
        bxs = _base_loop()
        top = bxs.pop()
        bxs.extend([
            dict(top, id="top_l", hi=(0.500 - 0.5 * gap_m, 0.008, 1.030)),
            dict(top, id="top_r", lo=(0.500 + 0.5 * gap_m, -0.008, 1.016)),
        ])
        v_g = _eval_loop(f"loop20_gap_{int(round(gap_m * 1000))}", bxs)
        dhp_g = v_g.metrics["dual_hypothesis_probe"]
        assert v_g.status == "blocked" and dhp_g["closed_loop_enclosure"]["proven"] is False, f"gap={gap_m}: {dhp_g}"
        assert dhp_g["stationary_branch_narrowed_by_enclosure"] is False

    # 4 mm gaps at bar junction and body junction MUST fail closed!
    bxs_bj = _base_loop()
    top_bj = bxs_bj.pop()
    bxs_bj.append(dict(top_bj, lo=(0.488, -0.008, 1.016)))
    v_bj = _eval_loop("loop20_bar_junc_4mm", bxs_bj)
    assert v_bj.status == "blocked" and v_bj.metrics["dual_hypothesis_probe"]["closed_loop_enclosure"]["proven"] is False

    bxs_wj = _base_loop()
    top_wj = bxs_wj.pop()
    bxs_wj.append(dict(top_wj, hi=(0.512, 0.008, 1.030)))
    v_wj = _eval_loop("loop20_body_junc_4mm", bxs_wj)
    assert v_wj.status == "blocked" and v_wj.metrics["dual_hypothesis_probe"]["closed_loop_enclosure"]["proven"] is False

    # Depth-separated edges overlapping by 12 mm in 2D (b, s) projection (4 mm & 8 mm gap along Y / jaw depth) MUST fail closed!
    for y_gap_m in (0.004, 0.008):
        bxs_ds = _base_loop()
        top_ds = bxs_ds.pop()
        bxs_ds.extend([
            dict(top_ds, id="top_dl", lo=(0.470, -0.008 - 0.5 * y_gap_m, 1.016), hi=(0.506, -0.5 * y_gap_m, 1.030)),
            dict(top_ds, id="top_dr", lo=(0.494, 0.5 * y_gap_m, 1.016), hi=(0.520, 0.008 + 0.5 * y_gap_m, 1.030)),
        ])
        v_ds = _eval_loop(f"loop20_depth_sep_{int(round(y_gap_m * 1000))}", bxs_ds)
        dhp_ds = v_ds.metrics["dual_hypothesis_probe"]
        assert v_ds.status == "blocked" and dhp_ds["closed_loop_enclosure"]["proven"] is False, f"y_gap={y_gap_m}: {dhp_ds}"

    # Split opposing body wall (8 mm horizontal gap disconnecting +b and -b strut arrivals) MUST fail closed!
    bxs_sb = _base_loop()
    body_sb = bxs_sb.pop(0)
    bxs_sb.insert(0, dict(body_sb, id="body", hi=(0.616, 0.048, 0.980)))
    bxs_sb.insert(1, dict(body_sb, id="body_hi", lo=(0.516, -0.048, 0.988)))
    v_sb = _eval_loop("loop20_split_body", bxs_sb)
    assert v_sb.status == "blocked" and v_sb.metrics["dual_hypothesis_probe"]["closed_loop_enclosure"]["proven"] is False


def test_21_opaque_finger_occlusion_pad_load_attribution_and_identical_camera_negative_control() -> None:
    """Arch acceptance (wt_e2p02hzfzh01): opaque fingers rendered in depth before self-masking, identical-camera clamped vs independently-moving pair, pre-closure attribution, observable-gap contradiction, broken handle, and deformed curved vessel."""
    from dataclasses import replace as _dc_replace
    from evidencescene.protocol.robot import ParallelJawPadCalibration

    def _handle_pose(pos_w: np.ndarray) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        # TCP +X = world +Y (jaw axis), TCP +Y = world +Z (bar axis), TCP +Z = world +X (toward body)
        T[:3, :3] = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        T[:3, 3] = pos_w
        return T

    pad_cal = ParallelJawPadCalibration(
        pad_width_y_m=0.022,
        pad_length_z_m=0.022,
        finger_thickness_m=0.012,
        contact_tol_m=0.006,
        min_bilateral_pad_load_n=1.0,
    )
    tool_cap = Capsule3D((0.0, 0.0, -0.050), (0.0, 0.0, 0.011), 0.010)
    spec = RobotSpec(
        robot_id="arm0",
        effectors={"ee0": EffectorSpec(max_jaw_width_m=0.08, tool_capsules_local=(tool_cap,), jaw_pad_calibration=pad_cal)},
    )

    def _vessel_loop(dz: float = 0.0, *, top_gap_m: float = 0.0) -> list[dict[str, Any]]:
        out = [
            {"id": "body", "lo": (0.516, -0.048, 0.900 + dz), "hi": (0.616, 0.048, 1.060 + dz), "rgb": (78, 128, 185), "textured": True},
            {"id": "handle_bar", "lo": (0.470, -0.008, 0.954 + dz), "hi": (0.484, 0.008, 1.030 + dz), "rgb": (70, 62, 58), "textured": True},
            {"id": "bottom_strut", "lo": (0.470, -0.008, 0.954 + dz), "hi": (0.520, 0.008, 0.968 + dz), "rgb": (70, 62, 58), "textured": True},
        ]
        if top_gap_m > 0.0:
            out.append({"id": "top_l", "lo": (0.470, -0.008, 1.016 + dz), "hi": (0.500 - 0.5 * top_gap_m, 0.008, 1.030 + dz), "rgb": (70, 62, 58), "textured": True})
            out.append({"id": "top_r", "lo": (0.500 + 0.5 * top_gap_m, -0.008, 1.016 + dz), "hi": (0.520, 0.008, 1.030 + dz), "rgb": (70, 62, 58), "textured": True})
        else:
            out.append({"id": "top_strut", "lo": (0.470, -0.008, 1.016 + dz), "hi": (0.520, 0.008, 1.030 + dz), "rgb": (70, 62, 58), "textured": True})
        return out

    def _opaque_finger_boxes(tcp_w: np.ndarray, half_gap_m: float) -> list[dict[str, Any]]:
        # Opaque physical fingers spanning the exact calibrated pad footprint in world coordinates:
        # TCP X -> world Y, TCP Y -> world Z, TCP Z -> world X
        px, py, pz = float(tcp_w[0]), float(tcp_w[1]), float(tcp_w[2])
        hy, hz, ft = 0.5 * pad_cal.pad_width_y_m + 0.001, 0.5 * pad_cal.pad_length_z_m + 0.001, pad_cal.finger_thickness_m
        return [
            {"id": "finger_neg", "lo": (px - hz, py - half_gap_m - ft, pz - hy), "hi": (px + hz, py - half_gap_m, pz + hy), "rgb": (35, 35, 40)},
            {"id": "finger_pos", "lo": (px - hz, py + half_gap_m, pz - hy), "hi": (px + hz, py + half_gap_m + ft, pz + hy), "rgb": (35, 35, 40)},
        ]

    p1 = np.array([0.477, 0.0, 0.992], dtype=np.float64)
    p2 = p1 + np.array([0.0, 0.0, 0.045], dtype=np.float64)
    T1 = _handle_pose(p1)
    T2 = _handle_pose(p2)

    def _render_pair(obs_ns: int, oid: str, *, dz: float, finger_tcp: np.ndarray | None, finger_hg: float, top_gap_m: float = 0.0):
        v_boxes = _vessel_loop(dz=dz, top_gap_m=top_gap_m)
        f_boxes = _opaque_finger_boxes(finger_tcp, finger_hg) if finger_tcp is not None else []
        all_b = [*v_boxes, *f_boxes]
        v_ids = tuple(b["id"] for b in v_boxes)
        out_frames, out_hints = [], []
        for cid, cpos in (("cam_left", (0.42, -0.34, 1.08)), ("cam_right", (0.42, 0.34, 1.08))):
            fr, mk = _render_scene_frame(
                cid, cpos, (0.52, 0.0, 0.99), boxes=all_b,
                width=260, height=340, fx=280.0, fy=280.0,
                observation_ns=obs_ns, observation_id=f"{oid}_{cid}",
            )
            vm = np.zeros_like(mk["body"], dtype=bool)
            for pid in v_ids:
                vm |= mk[pid]
            if f_boxes:
                fm = mk["finger_neg"] | mk["finger_pos"]
                # Opaque fingers were rendered directly into depth BEFORE self-masking!
                assert int(np.count_nonzero(fm)) >= 40, f"{oid}_{cid} expected rendered opaque finger pixels"
                fr = _dc_replace(
                    fr,
                    exclude_mask=fm,
                    robot_surface_masks={("arm0", "ee0"): fm},
                )
            out_frames.append(fr)
            out_hints.append(EntityMaskHint2D(camera_id=cid, mask_bool_hw=vm, entity_id_hint="vessel", concept_label="vessel", observed_instance_mask=True))
        return out_frames, out_hints

    # Pre-render BIT-FOR-BIT IDENTICAL RGB-D frames for s0 (pre-closure open), s1 (clamped opaque fingers), s2 (lifted opaque fingers)
    f_s0, h_s0 = _render_pair(1_000_000_000, "op21_s0", dz=0.0, finger_tcp=None, finger_hg=0.034)
    f_s1, h_s1 = _render_pair(2_000_000_000, "op21_s1", dz=0.0, finger_tcp=p1, finger_hg=0.008)
    f_s2, h_s2 = _render_pair(3_000_000_000, "op21_s2", dz=0.045, finger_tcp=p2, finger_hg=0.008)

    def _run_sequence(
        scene_id: str,
        *,
        jaw_s0: float = 0.068,
        loads_s1: tuple[float, float] | None,
        loads_s2: tuple[float, float] | None,
        retention: str | None = None,
        frames_s0=f_s0,
        hints_s0=h_s0,
        frames_s1=f_s1,
        hints_s1=h_s1,
        frames_s2=f_s2,
        hints_s2=h_s2,
    ):
        svc, cli, sc = _open_scene(scene_id, robot=spec)
        try:
            # s0: pre-closure
            sc.writer.ingest_frames(
                frames_s0,
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=1_000_000_000, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=T1, jaw_width_m=jaw_s0, pad_contact_loads_n=(0.0, 0.0))},
                ),
                mask_hints=hints_s0,
            )
            # s1: clamped with opaque rendered fingers self-occluding the pad corridor
            sc.writer.ingest_frames(
                frames_s1,
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=2_000_000_000, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=T1, jaw_width_m=0.016, pad_contact_loads_n=loads_s1)},
                ),
                mask_hints=hints_s1,
            )
            snap_s1 = sc.queries.snapshot()
            v_obb_s1 = _obb_from_dict(sc.queries.entities().entity_states_3d["vessel"]["obb"])
            probe_s1 = sc.queries.check_clearance(
                SweptPathQuery(
                    waypoints=(T1, T2),
                    tool_capsule=tool_cap,
                    held_obb=v_obb_s1,
                    held_obb_frame="world",
                    proposed_payload_entity_id="vessel",
                    exclude_support_plane_m=0.015,
                    safety_margin_m=0.006,
                ),
                robot_id="arm0",
                effector_id="ee0",
            )
            # s2: lifted 45 mm with opaque rendered fingers still self-occluding the pad corridor
            sc.writer.ingest_frames(
                frames_s2,
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=3_000_000_000, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=T2, jaw_width_m=0.016, pad_contact_loads_n=loads_s2)},
                ),
                mask_hints=hints_s2,
            )
            snap_s2 = sc.queries.snapshot()
            if retention:
                from evidencescene import Scene
                from evidencescene.protocol.claims import EffectorRef, EntityRef, Retained

                effector = EffectorRef("arm0", "ee0")
                ref = EntityRef(sc.scene_id, snap_s2.cursor.epoch, "vessel")
                retained = Retained(effector, ref, snap_s2.cursor)
                # Continue the lift with the pads still hidden. In the release
                # control the fingers open away from the stationary vessel, then
                # close and pick up the same vessel again.
                sequence = [(4, 0.090, 0.090, 0.016), (5, 0.090, 0.090, 0.016)]
                if retention == "release":
                    sequence = [(4, 0.045, 0.045, 0.080), (5, 0.045, 0.045, 0.068),
                                (6, 0.045, 0.045, 0.016), (7, 0.090, 0.090, 0.016)]
                for index, (tick, vessel_z, tool_z, width) in enumerate(sequence):
                    ns = (tick + (4 if retention == "gap" and index else 0)) * 10**9
                    tcp = p1 + [-0.105 if retention == "release" and index == 0 else 0, 0, tool_z]
                    frames, hints = _render_pair(ns, f"{scene_id}_{tick}", dz=vessel_z,
                                                 finger_tcp=tcp, finger_hg=width / 2)
                    loads = None if retention == "missing_load" and index == 0 else (4.5, 4.5)
                    sc.writer.ingest_frames(
                        frames, config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                        plane_hint=PlaneHint.horizontal(0.90),
                        robot_state=RobotState(robot_id="arm0", timestamp_ns=ns, clock_id="sim_clk",
                                               effectors={"ee0": EffectorState(pose_se3=_handle_pose(tcp),
                                                   jaw_width_m=width, pad_contact_loads_n=loads)}),
                        mask_hints=hints,
                    )
                result = Scene(sc).snapshot().evaluate(retained)
                expected = {"observed": "supported", "gap": "unknown", "missing_load": "unknown", "release": "refuted"}
                assert result.status == expected[retention], (result, sc.queries.snapshot().entity_lifecycles["vessel"])
                if retention in ("gap", "missing_load"):
                    assert result.reobservation_hint["cursor"].revision > snap_s2.cursor.revision
                    if retention == "gap":
                        assert result.reobservation_hint["missing_evidence"] == "uninterrupted_sensor_sampling"
                if retention == "observed":
                    assert result.evidence[0]["measured_intervals"] == 2
                    assert result.evidence[0]["max_sample_gap_ns"] == 10**9
                if retention == "release":
                    assert result.reason == "observed_separation_in_interval"
                    assert sc.queries.snapshot().entity_lifecycles["vessel"]["attachment_verified"]
            return snap_s1, probe_s1, snap_s2
        finally:
            cli.close()
            svc.shutdown()

    # 21a: Positive control — opaque fingers occlude corridor (corridor_points==0), calibrated bilateral pad loads + pre-closure attribution!
    s1_pos, pr_pos, s2_pos = _run_sequence("op21_pos", loads_s1=(4.5, 4.5), loads_s2=(4.5, 4.5), retention="observed")
    for case in ("gap", "missing_load", "release"):
        _run_sequence("op21_" + case, loads_s1=(4.5, 4.5), loads_s2=(4.5, 4.5), retention=case)
    assert s1_pos.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None, "s1 alone must not commit before motion"
    encl_pos = pr_pos.metrics["dual_hypothesis_probe"]["closed_loop_enclosure"]
    assert encl_pos["bilateral_contact"]["corridor_points"] == 0, f"Expected opaque finger occlusion corridor_points==0: {encl_pos}"
    assert encl_pos["bilateral_contact"]["contact_source"] == "calibrated_bilateral_load_with_preclosure_attribution", encl_pos
    assert encl_pos["proven"] is True and pr_pos.status == "clear", pr_pos.to_dict()
    assert s2_pos.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] == "vessel", s2_pos.robot_states
    assert s2_pos.entity_lifecycles["vessel"]["state"] == "held_by_effector", s2_pos.entity_lifecycles["vessel"]

    # 21b: Identical-camera negative controls (EXACT SAME RGB-D frames f_s0/f_s1/f_s2 — missing/zero/unilateral/stale load or no closure history!)
    for tag, jaw0, l1, l2, exp_probe_rsn in (
        ("no_load", 0.068, None, None, "pad_footprint_self_occluded_unobservable"),
        ("zero_load", 0.068, (0.0, 0.0), (0.0, 0.0), "pad_footprint_self_occluded_unobservable"),
        ("unilateral_load", 0.068, (4.5, 0.0), (4.5, 0.0), "pad_footprint_self_occluded_unobservable"),
        ("stale_s2_load", 0.068, (4.5, 4.5), None, None),
        ("no_closure_hist", 0.016, (4.5, 4.5), (4.5, 4.5), "pad_load_missing_preclosure_attribution"),
    ):
        _, pr_neg, s2_neg = _run_sequence(f"op21_neg_{tag}", jaw_s0=jaw0, loads_s1=l1, loads_s2=l2)
        assert s2_neg.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None, f"{tag} falsely bound!"
        assert s2_neg.entity_lifecycles.get("vessel", {}).get("state") != "held_by_effector", f"{tag} falsely bound!"
        if exp_probe_rsn is not None:
            encl_neg = pr_neg.metrics["dual_hypothesis_probe"]["closed_loop_enclosure"]
            assert encl_neg["proven"] is False and encl_neg["reason"] == exp_probe_rsn, f"{tag}: {encl_neg}"
            assert pr_neg.status == "blocked", f"{tag}: {pr_neg.to_dict()}"

    # 21c: Broken handle (8 mm top-strut gap) WITH opaque fingers + pre-closure + bilateral pad loads STILL fails closed!
    f_b0, h_b0 = _render_pair(1_000_000_000, "op21_br0", dz=0.0, finger_tcp=None, finger_hg=0.034, top_gap_m=0.008)
    f_b1, h_b1 = _render_pair(2_000_000_000, "op21_br1", dz=0.0, finger_tcp=p1, finger_hg=0.008, top_gap_m=0.008)
    f_b2, h_b2 = _render_pair(3_000_000_000, "op21_br2", dz=0.045, finger_tcp=p2, finger_hg=0.008, top_gap_m=0.008)
    _, pr_brk, _ = _run_sequence(
        "op21_broken_handle", loads_s1=(4.5, 4.5), loads_s2=(4.5, 4.5),
        frames_s0=f_b0, hints_s0=h_b0, frames_s1=f_b1, hints_s1=h_b1, frames_s2=f_b2, hints_s2=h_b2,
    )
    encl_brk = pr_brk.metrics["dual_hypothesis_probe"]["closed_loop_enclosure"]
    assert pr_brk.status == "blocked" and encl_brk["proven"] is False, encl_brk
    assert encl_brk["reason"] == "missing_or_unobserved_closing_strut", encl_brk

    # 21d: Observable air gap (30 mm block in 34 mm open jaw, NO opaque finger occlusion) MUST STILL fail closed EVEN WITH fake bilateral loads!
    pad_cal_g = ParallelJawPadCalibration(
        pad_width_y_m=0.026, pad_length_z_m=0.036, finger_thickness_m=0.012, contact_tol_m=0.006, min_bilateral_pad_load_n=1.0,
    )
    spec_g = RobotSpec(
        robot_id="arm0",
        effectors={"ee0": EffectorSpec(max_jaw_width_m=0.08, tool_capsules_local=(Capsule3D((0.0, 0.0, -0.05), (0.0, 0.0, 0.01), 0.015),), jaw_pad_calibration=pad_cal_g)},
    )
    svc_g, cli_g, sc_g = _open_scene("op21_obs_gap_fake_load", robot=spec_g)
    try:
        bg0 = [{"id": "crate", "lo": (0.485, -0.015, 0.90), "hi": (0.515, 0.015, 0.96), "rgb": (65, 130, 195), "textured": True}]
        bg1 = [{"id": "crate", "lo": (0.485, -0.015, 0.955), "hi": (0.515, 0.015, 1.015), "rgb": (65, 130, 195), "textured": True}]
        for idx_g, (ns_g, boxes_g, z_tcp_g, jw_g, lds_g) in enumerate((
            (1_000_000_000, bg0, 0.935, 0.068, (0.0, 0.0)),
            (2_000_000_000, bg0, 0.935, 0.034, (5.0, 5.0)),
            (3_000_000_000, bg1, 0.990, 0.034, (5.0, 5.0)),
        )):
            ff, mf = _render_scene_frame("cam_front", (0.20, -0.22, 1.24), (0.50, 0.0, 0.95), boxes=boxes_g, observation_ns=ns_g, observation_id=f"og_{idx_g}_f")
            fb, mb = _render_scene_frame("cam_back", (0.76, 0.22, 1.24), (0.50, 0.0, 0.95), boxes=boxes_g, observation_ns=ns_g, observation_id=f"og_{idx_g}_b")
            sc_g.writer.ingest_frames(
                [ff, fb],
                config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                plane_hint=PlaneHint.horizontal(0.90),
                robot_state=RobotState(
                    robot_id="arm0", timestamp_ns=ns_g, clock_id="sim_clk",
                    effectors={"ee0": EffectorState(pose_se3=_se3_trans((0.50, 0.0, z_tcp_g)), jaw_width_m=jw_g, pad_contact_loads_n=lds_g)},
                ),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_front", mask_bool_hw=mf["crate"], entity_id_hint="crate", concept_label="crate"),
                    EntityMaskHint2D(camera_id="cam_back", mask_bool_hw=mb["crate"], entity_id_hint="crate", concept_label="crate"),
                ],
            )
        snap_g = sc_g.queries.snapshot()
        assert snap_g.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"] is None
    finally:
        cli_g.close()
        svc_g.shutdown()

    # 21e: Deformed/compressible curved vessel (60 mm pre-closure squeezed to 40 mm with opaque fingers: pre-closure width must NOT false-trigger backing conflict!)
    for tag_c, lds_c, expect_held_c in (("deformed_pos", (4.0, 4.0), True), ("deformed_no_load", None, False)):
        svc_c, cli_c, sc_c = _open_scene(f"op21_{tag_c}", robot=spec_g)
        try:
            # s0: 60 mm wide cup (x in [0.470, 0.530]), jaw wide open at 0.074
            cup0 = [{"id": "cup", "lo": (0.470, -0.025, 0.90), "hi": (0.530, 0.025, 0.99), "rgb": (175, 130, 85), "textured": True}]
            # s1 & s2: cup deformed to 40 mm (x in [0.480, 0.520]) between opaque fingers at half_gap = 0.020!
            def _cup_fingers(z_c: float) -> list[dict[str, Any]]:
                return [
                    {"id": "f_neg", "lo": (0.468, -0.014, z_c - 0.019), "hi": (0.480, 0.014, z_c + 0.019), "rgb": (35, 35, 40)},
                    {"id": "f_pos", "lo": (0.520, -0.014, z_c - 0.019), "hi": (0.532, 0.014, z_c + 0.019), "rgb": (35, 35, 40)},
                ]
            cup1 = [{"id": "cup", "lo": (0.480, -0.025, 0.90), "hi": (0.520, 0.025, 0.99), "rgb": (175, 130, 85), "textured": True}, *_cup_fingers(0.945)]
            cup2 = [{"id": "cup", "lo": (0.480, -0.025, 0.955), "hi": (0.520, 0.025, 1.045), "rgb": (175, 130, 85), "textured": True}, *_cup_fingers(1.000)]
            for idx_c, (ns_c, b_c, z_tc, jw_c, l_c, has_f) in enumerate((
                (1_000_000_000, cup0, 0.945, 0.074, (0.0, 0.0), False),
                (2_000_000_000, cup1, 0.945, 0.040, lds_c, True),
                (3_000_000_000, cup2, 1.000, 0.040, lds_c, True),
            )):
                frs_c, hts_c = [], []
                for cid_c, cp_c in (("cam_front", (0.20, -0.22, 1.24)), ("cam_back", (0.76, 0.22, 1.24))):
                    fr_c, mk_c = _render_scene_frame(cid_c, cp_c, (0.50, 0.0, 0.96), boxes=b_c, observation_ns=ns_c, observation_id=f"{tag_c}_{idx_c}_{cid_c}")
                    if has_f:
                        fm_c = mk_c["f_neg"] | mk_c["f_pos"]
                        fr_c = _dc_replace(fr_c, exclude_mask=fm_c, robot_surface_masks={("arm0", "ee0"): fm_c})
                    frs_c.append(fr_c)
                    hts_c.append(EntityMaskHint2D(camera_id=cid_c, mask_bool_hw=mk_c["cup"], entity_id_hint="cup", concept_label="cup", observed_instance_mask=True))
                sc_c.writer.ingest_frames(
                    frs_c,
                    config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
                    plane_hint=PlaneHint.horizontal(0.90),
                    robot_state=RobotState(
                        robot_id="arm0", timestamp_ns=ns_c, clock_id="sim_clk",
                        effectors={"ee0": EffectorState(pose_se3=_se3_trans((0.50, 0.0, z_tc)), jaw_width_m=jw_c, pad_contact_loads_n=l_c)},
                    ),
                    mask_hints=hts_c,
                )
            snap_c = sc_c.queries.snapshot()
            held_c = snap_c.robot_states["arm0"]["effectors"]["ee0"]["held_entity_id"]
            if expect_held_c:
                assert held_c == "cup" and snap_c.entity_lifecycles["cup"]["state"] == "held_by_effector", snap_c.entity_lifecycles
            else:
                assert held_c is None and snap_c.entity_lifecycles.get("cup", {}).get("state") != "held_by_effector", snap_c.entity_lifecycles
        finally:
            cli_c.close()
            svc_c.shutdown()
