"""Candidate-bound terminal clearance agrees with a certified affordance candidate.

A solid tool capsule overlaps the target at the grasp pose, so an unbound swept query
reports ``terminal_target``. Binding the same pregrasp→grasp segment to the certified
candidate excludes only that target's contact region inside the jaw envelope.
"""

from __future__ import annotations

import numpy as np

from evidencescene import ContactCandidateBinding, SweptPathQuery
from evidencescene.protocol.requests import ContactProposalParams
from evidencescene.protocol.types import GRASP_FRAME_CONVENTION
from tests.failure_scenes import certified_candidate as _certified_candidate
from tests.failure_scenes import open_block_scene as _open_block_scene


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


def test_bound_payload_hits_table_and_jaw_proposals_keep_their_geometry() -> None:
    from evidencescene import GripperSpec

    _, scene = _open_block_scene()
    bindings = []
    for opening in (0.05, 0.08, 0.05):
        receipt = scene.queries.propose_contacts(
            "block", ContactProposalParams(
                contact_mode="antipodal", robot_id="bot", effector_id="arm",
                support_plane_z_m=0.0, gripper_override=GripperSpec(open_jaw_span_m=opening),
            ),
        )
        best = receipt.best_candidate
        assert best["approach_clearance"]["decision"] == "clear"
        bindings.append(ContactCandidateBinding(best["candidate_id"], receipt.cursor, "block"))
    assert bindings[0] == bindings[2]
    assert bindings[0] != bindings[1]
    for binding, opening in zip(bindings, (0.05, 0.08, 0.05)):
        empty = scene.queries.check_clearance(binding, robot_id="bot", effector_id="arm")
        assert empty.excluded_contact_region["open_jaw_span_m"] == opening
    payload = {
        "center_xyz_m": [0, 0, 0], "extents_xyz_m": [0.30] * 3,
        "rotation_3x3": np.eye(3).tolist(), "principal_axis_xyz": [1, 0, 0],
        "up_alignment_cos": 1.0,
    }
    proposal, best, cid = _certified_candidate(scene)
    query = SweptPathQuery(
        waypoints=(best["pregrasp_pose_4x4"], best["grasp_pose_4x4"]),
        contact_candidate=ContactCandidateBinding(cid, proposal.cursor, "block"),
        held_obb=payload, exclude_initial_held_volume=False,
        support_plane_z_m=0.0, exclude_support_plane_m=0.015,
    )
    collision = scene.queries.check_clearance(query, robot_id="bot", effector_id="arm")
    assert collision.candidate_id == cid
    assert collision.status == "blocked", collision.to_dict()


def test_bound_contact_uses_snapshot_relations_and_keeps_independent_occupancy():
    """Hold geometry fixed while changing ownership of one measured corridor voxel."""
    from dataclasses import replace

    from evidencescene.volumetric.clearance_primitives import _pack_voxel_keys

    service, scene = _open_block_scene()
    runtime = service._scenes[scene.scene_id].runtime
    head = runtime.store.snapshot()
    residual = replace(head.entity_states_3d["block"], entity_id="fragment", concept_label=None, is_residual=True)
    rejected = replace(residual, entity_id="loose")
    runtime.store.commit_bundle(head.cursor, entity_states_3d={"fragment": residual, "loose": rejected}, relation_edges=[{
        "subject_id": "fragment", "object_id": "block", "relation": "contained_in",
        "confidence": 0.98, "overlap_xy_ratio": 0.98, "vertical_gap_m": 0.005,
        "observability": "verified",
    }, {
        "subject_id": "loose", "object_id": "block", "relation": "contained_in",
        "overlap_xy_ratio": 0.1, "vertical_gap_m": 0.005, "observability": "verified",
    }])
    receipt, best, cid = _certified_candidate(scene)
    binding = ContactCandidateBinding(cid, receipt.cursor, "block")
    field = runtime._clearance_field
    original = field._snapshots[field.version]
    pose = np.asarray(best["grasp_pose_4x4"])
    half_open = best["suggested_open_jaw_width_m"] / 2
    baseline = scene.queries.check_clearance(binding, robot_id="bot", effector_id="arm")
    count = baseline.excluded_contact_region["excluded_voxel_count"]
    # The two points are both inside the envelope. Only the second intersects the finger margin.
    for x, expected in ((0.0, "clear"), (half_open - 0.001, "blocked")):
        xyz = np.array([[x, 0.0, -0.031]]) @ pose[:3, :3].T + pose[:3, 3]
        key = _pack_voxel_keys(np.floor(xyz / field.voxel_size_m).astype(np.int64))
        assert key[0] not in original.voxel_keys
        for owner in (None, "block", "independent", "fragment", "loose", "shared"):
            for use_candidate_keys in ((False,) if owner == "block" else (False, True)):
                ownership = dict(original.entity_voxel_keys)
                if use_candidate_keys:
                    ownership.pop("block")
                if owner == "shared":
                    ownership["fragment"] = ownership["independent"] = key
                elif owner:
                    ownership[owner] = np.union1d(ownership.get(owner, np.empty(0, dtype=np.int64)), key)
                field._snapshots[field.version] = replace(
                    original, voxel_keys=np.concatenate((original.voxel_keys, key)),
                    voxel_xyz=np.concatenate((original.voxel_xyz, xyz)), entity_voxel_keys=ownership,
                )
                result = scene.queries.check_clearance(binding, robot_id="bot", effector_id="arm")
                assert result.status == expected, (owner, x, result.to_dict())
                region = result.excluded_contact_region
                assert "fragment" in region["attached_entity_ids"] and "loose" not in region["attached_entity_ids"]
                assert region["attached_excluded_voxels"] == 0
                assert region["excluded_voxel_count"] == count


def test_publication_requires_attributed_contact_and_a_clear_bound_sweep():
    from dataclasses import replace

    from evidencescene import GripperSpec

    service, scene = _open_block_scene()
    rt = service._scenes[scene.scene_id].runtime
    params = ContactProposalParams(contact_mode="antipodal", robot_id="bot", effector_id="arm")
    ready = scene.queries.propose_contacts("block", params)
    assert ready.status == "ready"
    for cand in ready.candidates:
        binding = ContactCandidateBinding(cand["candidate_id"], ready.cursor, "block")
        replay = scene.queries.check_clearance(binding, robot_id="bot", effector_id="arm", at_cursor=ready.cursor)
        assert replay.status == "clear"

    # A consuming effector cannot inherit another effector's certified geometry.
    wrong = scene.queries.check_clearance(SweptPathQuery(
        waypoints=(), tool_capsule={"p0_local_m": [0, 0, 0], "p1_local_m": [0, 0, -0.05], "radius_m": 0.02},
        contact_candidate=binding,
    ), robot_id="bot", effector_id="other")
    assert wrong.status == "unknown" and wrong.reason == "contact_candidate_effector_mismatch"

    # A narrower opening still fits the measured block but violates the swept finger margin.
    narrow = scene.queries.propose_contacts("block", replace(params, gripper_override=GripperSpec(open_jaw_span_m=0.039)))
    assert narrow.status == "blocked"
    assert narrow.best_candidate["approach_clearance"]["first_obstacle_xyz_m"]
    assert rt.store.lookup_contact_candidate(narrow.cursor, narrow.best_candidate["candidate_id"]) is None

    field = rt._clearance_field
    original = field._snapshots[field.version]
    # Keep the occupied field and entity geometry intact. The measured contact faces
    # can no longer be attributed to this target at the point of certification.
    field._snapshots[field.version] = replace(original, entity_surface_pts={})
    missing = scene.queries.propose_contacts("block", params)
    assert missing.status == "unknown" and missing.reason == "contact_region_unresolved"
    assert missing.reobservation_hint and missing.missing_evidence
    assert all(c["approach_clearance"]["decision"] == "unknown" for c in missing.candidates)
    bound = [scene.queries.check_clearance(ContactCandidateBinding(c["candidate_id"], missing.cursor),
                                           robot_id="bot", effector_id="arm") for c in missing.candidates]
    assert any(r.status == "unknown" and r.attachment_dependent is True and r.reobservation_hint for r in bound)
    ambiguous_block = next(r for r in bound if r.status == "blocked" and r.attachment_dependent)
    assert "block" in ambiguous_block.excluded_contact_region["unresolved_surface_entity_ids"]
    # Give the very same occupied return a second, independently identified owner.
    # The path is blocked in both cases, but the independent witness changes why.
    from evidencescene.volumetric.clearance_primitives import _pack_voxel_keys
    xyz = np.asarray(ambiguous_block.first_blocking_xyz_m).reshape(1, 3)
    key = _pack_voxel_keys(np.floor(xyz / field.voxel_size_m))
    field._snapshots[field.version] = replace(field._snapshots[field.version],
                                              entity_voxel_keys={**original.entity_voxel_keys, "obstacle": key})
    independent = scene.queries.check_clearance(ContactCandidateBinding(ambiguous_block.candidate_id, missing.cursor),
                                                robot_id="bot", effector_id="arm")
    assert independent.status == "blocked" and independent.attachment_dependent is False
    for r in bound:
        assert r.excluded_contact_region["attribution_status"] == "unresolved"
        assert r.excluded_contact_region["excluded_voxel_count"] == 0



def test_older_service_cannot_supply_a_positive_contact_certificate(monkeypatch):
    import pytest
    from evidencescene.protocol.errors import ServiceTransportError

    _, scene = _open_block_scene()
    ready, _, cid = _certified_candidate(scene)
    queries = scene.queries
    original_call = queries._call

    def old_response(*args, **kwargs):
        raw = dict(original_call(*args, **kwargs))
        raw.pop("contact_certification", None)
        return raw

    monkeypatch.setattr(queries, "_call", old_response)
    with pytest.raises(ServiceTransportError, match="contact patch"):
        queries.propose_contacts("block", ContactProposalParams(contact_mode="antipodal", robot_id="bot", effector_id="arm"))
    with pytest.raises(ServiceTransportError, match="contact patch"):
        queries.check_clearance(ContactCandidateBinding(cid, ready.cursor), robot_id="bot", effector_id="arm")
