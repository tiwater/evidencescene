"""Candidate-bound terminal clearance agrees with a certified affordance candidate.

A solid tool capsule overlaps the target at the grasp pose, so an unbound swept query
reports ``terminal_target``. Binding the same pregrasp→grasp segment to the certified
candidate excludes only that target's contact region inside the jaw envelope.
"""

from __future__ import annotations

import numpy as np

from evidencescene import (
    ContactCandidateBinding,
    EffectorSpec,
    IngestConfig,
    PlaneHint,
    RobotSpec,
    SceneClient,
    SweptPathQuery,
)
from evidencescene.server import SceneService
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D
from tests.test_v016_plane2_fixes import _render_raycast_boxes

from evidencescene.protocol.requests import ContactProposalParams
from evidencescene.protocol.types import GRASP_FRAME_CONVENTION


def _open_block_scene(*, entity_id: str = "block", concept_label: str | None = None, scene_id: str = "bound_terminal"):
    label = entity_id if concept_label is None else concept_label
    tool_cap = Capsule3D(p0_local_m=(0.0, 0.0, 0.0), p1_local_m=(0.0, 0.0, -0.055), radius_m=0.020)
    robot_spec = RobotSpec(
        robot_id="bot",
        effectors={
            "arm": EffectorSpec(
                max_jaw_width_m=0.08,
                finger_thickness_m=0.012,
                tool_capsules_local=(tool_cap,),
            )
        },
    )
    frame, masks = _render_raycast_boxes(
        "fixed_cam",
        cam_pos=(0.0, -0.45, 0.18),
        target=(0.0, 0.0, 0.00),
        boxes=[
            {"name": "block", "center": (0.0, 0.0, 0.015), "extents": (0.09, 0.028, 0.030), "color": (215, 110, 35)},
        ],
        width=240,
        height=180,
        fx=280.0,
        fy=280.0,
        camera_role="fixed",
    )
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene(scene_id)
    scene.writer.upsert_robot(robot_spec)
    scene.writer.ingest_frames(
        [frame],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D(
                "fixed_cam",
                mask_bool_hw=masks["block"],
                entity_id_hint=entity_id,
                concept_label=label,
                observed_instance_mask=True,
            ),
        ],
    )
    return svc, scene


def _certified_candidate(scene, entity_id: str = "block"):
    receipt = scene.queries.propose_contacts(entity_id, ContactProposalParams(contact_mode="antipodal", robot_id="bot", effector_id="arm", support_plane_z_m=0.0))
    assert receipt.status == "ready", (receipt.status, receipt.reason, receipt.metrics)
    best = receipt.best_candidate
    assert best is not None
    assert best["approach_clearance"]["decision"] == "clear"
    cid = str(best["candidate_id"])
    assert len(cid) == 64 and all(c in "0123456789abcdef" for c in cid)
    assert best["approach_clearance"]["candidate_id"] == cid
    return receipt, best, cid


def test_bound_terminal_clearance_matches_certified_candidate_and_rejects_controls() -> None:
    _, scene = _open_block_scene()
    receipt, best, cid = _certified_candidate(scene)
    binding = ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="block")
    pre = np.asarray(best["pregrasp_pose_4x4"], dtype=np.float64)
    grasp = np.asarray(best["grasp_pose_4x4"], dtype=np.float64)

    bound = scene.queries.check_clearance(
        binding,
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert bound.status == "clear", bound.to_dict()
    assert bound.candidate_id == cid
    region = bound.excluded_contact_region
    assert region is not None
    assert region["entity_id"] == "block"
    assert int(region["excluded_voxel_count"]) > 0

    explicit = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(pre.tolist(), grasp.tolist()),
            contact_candidate=binding,
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert explicit.status == "clear", explicit.to_dict()
    assert explicit.candidate_id == cid

    unbound = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(pre.tolist(), grasp.tolist()),
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert unbound.status == "blocked", unbound.to_dict()
    assert unbound.blocking_entity_id == "block"
    assert unbound.collision_phase == "terminal_target"
    assert unbound.candidate_id is None

    jaw = grasp[:3, 0]
    jaw = jaw / max(1e-9, float(np.linalg.norm(jaw)))
    shifted = grasp.copy()
    shifted[:3, 3] = grasp[:3, 3] + 0.014 * jaw
    penetrated = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(pre.tolist(), shifted.tolist()),
            contact_candidate=binding,
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert penetrated.status == "blocked", penetrated.to_dict()
    assert penetrated.blocking_entity_id == "block"

    lateral_pre = pre.copy()
    lateral_grasp = grasp.copy()
    lateral_pre[1, 3] += 0.05
    lateral_grasp[1, 3] += 0.05
    lateral = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(lateral_pre.tolist(), lateral_grasp.tolist()),
            contact_candidate=binding,
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert lateral.status == "unknown", lateral.to_dict()
    assert lateral.unknown_cause == "invalid_contact_candidate_binding"

    stale_cursor = type(receipt.cursor)(
        receipt.cursor.scene_id,
        int(receipt.cursor.epoch),
        int(receipt.cursor.revision) + 1,
    )
    stale = scene.queries.check_clearance(
        ContactCandidateBinding(candidate_id=cid, cursor=stale_cursor, entity_id="block"),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert stale.status == "unknown", stale.to_dict()
    assert stale.unknown_cause == "stale_contact_candidate_cursor"

    missing = scene.queries.check_clearance(
        ContactCandidateBinding(candidate_id="0" * 64, cursor=receipt.cursor, entity_id="block"),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert missing.status == "unknown", missing.to_dict()
    assert missing.unknown_cause == "invalid_contact_candidate_binding"

    mismatched = scene.queries.check_clearance(
        ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="other_block"),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert mismatched.status == "unknown", mismatched.to_dict()
    assert mismatched.unknown_cause == "invalid_contact_candidate_binding"

    high = grasp.copy()
    high[2, 3] = 0.180
    occluded = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(high.tolist(), pre.tolist(), grasp.tolist()),
            contact_candidate=binding,
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert occluded.status == "unknown", occluded.to_dict()
    assert occluded.status != "clear"
    assert occluded.unknown_cause in {
        "out_of_camera_fov",
        "foreground_occlusion",
        "robot_self_occlusion",
        "depth_dropout",
        "no_observation",
        "unproven_continuous_clearance",
    }


def test_ik_drift_is_unknown_with_pose_delta_and_penetration_stays_blocked() -> None:
    """A waypoint that misses the certified grasp is not a collision with the target.

    Shifting the whole approach by 22 mm exceeds the 15 mm certified-pose gate. The solid
    capsule still overlaps the target, and the receipt must say unknown plus the measured
    delta. A 14 mm jaw shift stays inside that gate and is a real finger penetration.
    """
    _, scene = _open_block_scene()
    receipt, best, cid = _certified_candidate(scene)
    binding = ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="block")
    pre = np.asarray(best["pregrasp_pose_4x4"], dtype=np.float64)
    grasp = np.asarray(best["grasp_pose_4x4"], dtype=np.float64)

    drift_pre = pre.copy()
    drift_grasp = grasp.copy()
    drift_pre[2, 3] += 0.022
    drift_grasp[2, 3] += 0.022
    drift = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(drift_pre.tolist(), drift_grasp.tolist()),
            contact_candidate=binding,
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert drift.status == "unknown", drift.to_dict()
    assert drift.unknown_cause == "invalid_contact_candidate_binding"
    assert str(drift.reason).startswith("terminal_waypoint_position_mismatch")
    assert drift.blocking_entity_id is None
    assert drift.collision_phase is None
    assert float(drift.metrics["terminal_goal_position_error_m"]) >= 0.020

    jaw = grasp[:3, 0]
    jaw = jaw / max(1e-9, float(np.linalg.norm(jaw)))
    shifted = grasp.copy()
    shifted[:3, 3] = grasp[:3, 3] + 0.014 * jaw
    penetrated = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(pre.tolist(), shifted.tolist()),
            contact_candidate=binding,
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert penetrated.status == "blocked", penetrated.to_dict()
    assert penetrated.blocking_entity_id == "block"
    assert float(penetrated.metrics["terminal_goal_position_error_m"]) <= 0.015


def test_display_label_is_not_the_store_id_and_frame_convention_is_on_the_receipt() -> None:
    """The mask label and the store id stay distinct, and a foreign frame convention cannot certify."""
    svc, scene = _open_block_scene(entity_id="obj_1", concept_label="labeled_block", scene_id="identity_scene")
    listed = scene.queries.entities()
    state = dict(listed.entity_states_3d["obj_1"])
    assert state["concept_label"] == "labeled_block"
    assert "labeled_block" not in listed.entity_states_3d

    receipt, best, cid = _certified_candidate(scene, "obj_1")
    assert best["grasp_frame_convention"] == GRASP_FRAME_CONVENTION
    binding = ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="obj_1")
    bound = scene.queries.check_clearance(binding, robot_id="bot", effector_id="arm", at_cursor=receipt.cursor)
    assert bound.status == "clear", bound.to_dict()
    assert bound.excluded_contact_region is not None
    assert bound.excluded_contact_region["entity_id"] == "obj_1"
    assert bound.excluded_contact_region["frame_convention"] == GRASP_FRAME_CONVENTION
    assert bound.metrics["grasp_frame_convention"] == GRASP_FRAME_CONVENTION

    pre = np.asarray(best["pregrasp_pose_4x4"], dtype=np.float64)
    grasp = np.asarray(best["grasp_pose_4x4"], dtype=np.float64)
    unbound = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(pre.tolist(), grasp.tolist()),
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert unbound.status == "blocked", unbound.to_dict()
    assert unbound.blocking_entity_id == "obj_1"

    by_label = scene.queries.check_clearance(
        ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="labeled_block"),
        robot_id="bot",
        effector_id="arm",
        at_cursor=receipt.cursor,
    )
    assert by_label.status == "unknown", by_label.to_dict()
    assert by_label.unknown_cause == "invalid_contact_candidate_binding"

    labeled = scene.queries.propose_contacts(
        "labeled_block",
        ContactProposalParams(contact_mode="antipodal", robot_id="bot", effector_id="arm", support_plane_z_m=0.0),
    )
    assert labeled.status != "ready"

    managed = svc._scenes[receipt.cursor.scene_id]
    stored = managed.runtime.store.lookup_contact_candidate(receipt.cursor, cid)
    assert stored is not None
    assert stored["grasp_frame_convention"] == GRASP_FRAME_CONVENTION
    stored["grasp_frame_convention"] = "minus_z_approach_plus_y_jaw"
    managed.runtime.store.register_contact_candidates(receipt.cursor, {cid: stored})
    foreign = scene.queries.check_clearance(binding, robot_id="bot", effector_id="arm", at_cursor=receipt.cursor)
    assert foreign.status == "unknown", foreign.to_dict()
    assert foreign.reason == "grasp_frame_convention_mismatch"
    assert foreign.blocking_entity_id is None
    assert foreign.collision_phase is None
