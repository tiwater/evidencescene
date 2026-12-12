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
    assert collision.metrics["blocking_body"] == "payload"
    # Raise the support plane to intersect the tool without a payload.
    from dataclasses import replace
    support = scene.queries.check_clearance(replace(query, held_obb=None, support_plane_z_m=0.11,
                                                     exclude_support_plane_m=None),
                                            robot_id="bot", effector_id="arm")
    assert support.status == "blocked" and support.blocking_entity_id is None
    assert support.metrics["blocking_surface"] == "support_plane" and support.metrics["blocking_body"] == "tool"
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
                if result.status == "blocked" and owner in (None, "shared"):
                    assert result.blocking_entity_id is None
                    expected_surface = "contested_measured_surface" if owner == "shared" else "unattributed_measured_surface"
                    assert result.metrics["blocking_surface"] == expected_surface
                region = result.excluded_contact_region
                assert "fragment" in region["attached_entity_ids"] and "loose" not in region["attached_entity_ids"]
                assert region["attached_excluded_voxels"] == 0
                assert region["excluded_voxel_count"] == count


def test_free_aperture_recovers_an_independently_replayable_grasp():
    from dataclasses import replace
    from evidencescene import EffectorSpec, GripperSpec, RobotSpec

    _, scene = _open_block_scene()
    arm = EffectorSpec(
        max_jaw_width_m=0.08, finger_thickness_m=0.012,
        tool_capsules_local=({"p0_local_m": (0, 0, 0), "p1_local_m": (0, 0, -0.055), "radius_m": 0.020},),
        jaw_pad_calibration={"pad_width_y_m": 0.014, "pad_length_z_m": 0.045, "finger_thickness_m": 0.012,
                             "z_center_local_m": -0.020, "aperture_offset_m": -0.0035},
    )
    scene.writer.upsert_robot(RobotSpec(robot_id="bot", effectors={"arm": arm}))
    params = ContactProposalParams(contact_mode="antipodal", robot_id="bot", effector_id="arm")
    narrow = scene.queries.propose_contacts("block", replace(params, gripper_override=GripperSpec(open_jaw_span_m=0.05)))
    assert narrow.status == "blocked"
    free = scene.queries.propose_contacts("block", params)
    assert free.status == "ready"
    assert free.best_candidate["suggested_open_jaw_width_m"] == arm.max_jaw_width_m
    for receipt, status, aperture in ((narrow, "blocked", 0.05), (free, "clear", arm.max_jaw_width_m)):
        bound = ContactCandidateBinding(receipt.best_candidate["candidate_id"], receipt.cursor, "block")
        replay = scene.queries.check_clearance(bound, robot_id="bot", effector_id="arm", at_cursor=receipt.cursor)
        assert replay.status == status
        assert replay.excluded_contact_region["open_jaw_span_m"] == aperture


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
    assert narrow.metrics["contact_certification_outcomes"]["terminal_sweep_blocked"] > 0
    assert narrow.status == "blocked"
    assert narrow.best_candidate["approach_clearance"]["first_obstacle_xyz_m"]
    failed = ContactCandidateBinding(narrow.best_candidate["candidate_id"], narrow.cursor, "block")
    replay = scene.queries.check_clearance(failed, robot_id="bot", effector_id="arm")
    assert replay.status == "blocked"
    assert replay.metrics["contact_candidate_binding_status"] == "contact_candidate_terminal_sweep_blocked"
    assert replay.metrics["contact_certification_outcome"] == "terminal_sweep_blocked"
    assert replay.excluded_contact_region["excluded_voxel_count"] > 0
    approach_metrics = narrow.best_candidate["approach_clearance"]["metrics"]
    assert approach_metrics["excluded_contact_voxel_count"] == replay.excluded_contact_region["excluded_voxel_count"]
    assert approach_metrics["blocking_surface"] == replay.metrics["blocking_surface"]
    assert replay.first_blocking_xyz_m == tuple(narrow.best_candidate["approach_clearance"]["first_obstacle_xyz_m"])
    relaxed = scene.queries.check_clearance(SweptPathQuery(waypoints=(), contact_candidate=failed, safety_margin_m=0.0),
                                            robot_id="bot", effector_id="arm")
    assert relaxed.status in ("blocked", "unknown")

    too_small = scene.queries.propose_contacts("block", replace(params, gripper_override=GripperSpec(open_jaw_span_m=0.01)))
    assert too_small.status == "blocked" and too_small.reason == "jaw_opening_below_contact_span"
    assert too_small.reobservation_hint is None

    field = rt._clearance_field
    original = field._snapshots[field.version]
    # Keep the occupied field and entity geometry intact. The measured contact faces
    # can no longer be attributed to this target at the point of certification.
    field._snapshots[field.version] = replace(original, entity_surface_pts={})
    missing = scene.queries.propose_contacts("block", params)
    assert missing.status == "unknown" and missing.reason == "contact_region_unresolved"
    assert missing.missing_evidence == ("target_surface_attribution_missing",)
    assert missing.reobservation_hint["camera_repositioning_supported"] is False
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
        assert r.excluded_contact_region["missing_evidence"] == list(missing.missing_evidence)
        assert r.excluded_contact_region["attribution_status"] == "unresolved"
        assert r.excluded_contact_region["excluded_voxel_count"] == 0



def test_inconclusive_coarse_neighborhood_uses_measured_tool_sweep(monkeypatch):
    from dataclasses import replace
    from evidencescene import GripperSpec

    service, scene = _open_block_scene()
    field = service._scenes[scene.scene_id].runtime._clearance_field
    monkeypatch.setattr(field, "evaluate_grasp_proposals_clearance",
                        lambda proposals, **kwargs: [("unknown", None)] * len(proposals))
    params = ContactProposalParams(contact_mode="antipodal", robot_id="bot", effector_id="arm")
    result = scene.queries.propose_contacts("block", params)
    assert result.status == "ready" and not result.missing_evidence and not result.reobservation_hint
    assert result.best_candidate["neighbor_clearance_decision"] == "unknown"
    bound = ContactCandidateBinding(result.best_candidate["candidate_id"], result.cursor, "block")
    clear = scene.queries.check_clearance(bound, robot_id="bot", effector_id="arm")
    assert clear.status == "clear" and clear.excluded_contact_region["excluded_voxel_count"] > 0

    narrow = scene.queries.propose_contacts("block", replace(params, gripper_override=GripperSpec(open_jaw_span_m=0.039)))
    assert narrow.status == "blocked"


def test_contact_observation_locates_missing_or_contested_face():
    from types import SimpleNamespace

    from evidencescene.service._contact_candidates import _contact_observation_hint
    from evidencescene.volumetric.clearance_primitives import _pack_voxel_keys
    from evidencescene.volumetric.terminal_contact_clearance import measured_contact_patch

    service, scene = _open_block_scene()
    receipt, _, cid = _certified_candidate(scene)
    runtime = service._scenes[scene.scene_id].runtime
    record = runtime.store.lookup_contact_candidate(receipt.cursor, cid)
    pose = np.asarray(record["grasp_pose_4x4"])
    points = record["reconstructed_target_surface_pts_w"]
    negative = (points - pose[:3, 3]) @ pose[:3, 0] < 0
    voxel = runtime._clearance_field.voxel_size_m
    no_foreign_keys = np.empty(0, dtype=np.int64)

    def measure(surface, foreign=no_foreign_keys):
        return measured_contact_patch(record, surface, foreign, voxel, None)

    assert measure(points).keys.size > 0
    partial = measure(points[negative])
    assert partial.keys.size == 0 and partial.missing == ("positive_jaw_target_surface_unobserved",)
    contested = measure(points, _pack_voxel_keys(np.floor(points[~negative] / voxel)))
    assert contested.keys.size == 0 and contested.missing == ("positive_jaw_competing_owner",)
    np.testing.assert_allclose(contested.focus_world, partial.focus_world)
    local_focus = (partial.focus_world - pose[:3, 3]) @ pose[:3, :3]
    np.testing.assert_allclose(local_focus[0], record["measured_contact_span_m"] / 2, atol=1e-7)
    view = SimpleNamespace(camera_id="hand_camera", camera_role="wrist", camera_position_m=(0.0, 0.0, 0.4),
                           min_depth_m=0.05, max_depth_m=2.0)
    hint = _contact_observation_hint(partial, SimpleNamespace(grasp_xyz_m=tuple(pose[:3, 3])), "block", (view,))
    assert hint.recommended_camera_id == "hand_camera"
    direction = np.subtract(hint.recommended_viewpoint_xyz_m, hint.unobserved_centroid_xyz_m)
    np.testing.assert_allclose(direction / np.linalg.norm(direction), pose[:3, 0], atol=1e-6)


def test_contact_observation_camera_choice_does_not_depend_on_view_order():
    from types import SimpleNamespace

    from evidencescene.service._contact_candidates import _contact_observation_hint
    from evidencescene.volumetric.terminal_contact_clearance import ContactPatchMeasurement

    focus = (0.50, 0.10, 0.30)
    outward = (0.0, 1.0, 0.0)

    def camera(camera_id, distance):
        return SimpleNamespace(camera_id=camera_id, camera_role="mobile",
                               camera_position_m=(focus[0], focus[1], focus[2] + distance),
                               min_depth_m=0.1, max_depth_m=1.0)

    def hint(*views):
        measurement = ContactPatchMeasurement(
            np.empty(0, dtype=np.int64), ("positive_jaw_target_surface_unobserved",),
            focus_world=focus, outward_world=outward,
        )
        return _contact_observation_hint(measurement, SimpleNamespace(grasp_xyz_m=focus), "block", views)

    # An out-of-range camera must not hide an in-range one, whichever order it arrives in.
    outside, inside = camera("outside", 1.2), camera("inside", 0.3)
    forward, reverse = hint(outside, inside), hint(inside, outside)
    assert forward.recommended_camera_id == reverse.recommended_camera_id == "inside"
    assert forward.recommended_viewpoint_xyz_m == reverse.recommended_viewpoint_xyz_m
    np.testing.assert_allclose(forward.recommended_viewpoint_xyz_m, (focus[0], focus[1] + 0.3, focus[2]), atol=1e-9)
    assert forward.camera_repositioning_supported is True

    # With two eligible cameras the named camera and requested standoff stay order-independent.
    near, far = camera("a_near", 0.3), camera("b_far", 0.6)
    first, second = hint(near, far), hint(far, near)
    assert first.recommended_camera_id == second.recommended_camera_id == "a_near"
    assert first.recommended_viewpoint_xyz_m == second.recommended_viewpoint_xyz_m
    # The driver keeps a recourse when the primary viewpoint is unreachable for it.
    assert [a.camera_id for a in first.alternatives] == ["b_far"]
    assert [a.camera_id for a in second.alternatives] == ["b_far"]
    assert "does not certify reachability" in first.reason

    # No depth-eligible calibrated view: stay unknown and advertise no unusable move.
    unreachable = hint(outside)
    assert unreachable.recommended_camera_id is None and unreachable.recommended_viewpoint_xyz_m is None
    assert "depth range" in unreachable.reason
    assert unreachable.unknown_cause == "positive_jaw_target_surface_unobserved"
    assert unreachable.camera_repositioning_supported is True


def test_view_and_approach_constraints_recover_a_certified_path_around_a_separate_object():
    from dataclasses import replace
    from evidencescene import GripperSpec, IngestConfig, SceneClient
    from evidencescene.service import SceneService
    from tests._scene_helpers import render_box_scene_rgbd

    target = (0.55, 0.0, 0.25)
    obstacle = (0.45, -0.15, 0.275)
    boxes = [dict(id="target", center=target, extents=(0.06,) * 3),
             dict(id="obstacle", center=obstacle, extents=(0.05, 0.05, 0.07))]
    frames = []
    for camera, position, yaw in [("front", (0, 0, 0.85), 0), ("side", (0.55, -0.55, 0.85), np.pi / 3)]:
        look_at = np.add(position, (0.55 * np.cos(yaw), 0.55 * np.sin(yaw), -0.80))
        frame, _ = render_box_scene_rgbd(camera_id=camera, cam_pos=position, target=look_at, boxes=boxes,
                                         width=240, height=180, fx=220, fy=220)
        frames.append(frame)
    params = ContactProposalParams(effector_id="arm", seed_world_xyz_m=target, gripper_override=GripperSpec(
        max_jaw_width_m=0.16, finger_thickness_m=0.015, finger_pad_length_m=0.045,
        min_grasp_depth_m=0.012, wrist_to_tcp_m=0.125,
    ))
    with SceneClient.in_process(SceneService()) as client:
        scene = client.open_scene("recover_contact")
        config = IngestConfig(stride=1, enable_clearance_field=True, enable_entity_graph=True)
        scene.writer.ingest_frames(frames[:1], config=config)
        states = scene.queries.entities().entity_states_3d

        def nearest(xyz):
            return min(states, key=lambda e: np.linalg.norm(np.subtract(states[e]["obb"]["center_xyz_m"], xyz)))

        entity, other = nearest(target), nearest(obstacle)
        assert entity != other
        overhead = replace(params, max_tilt_rad=0.1)
        first = scene.queries.propose_contacts(entity, overhead)
        assert first.status == "unknown" and first.reobservation_hint
        lateral = scene.queries.propose_contacts(entity, params)
        assert lateral.status == "ready" and lateral.best_candidate["grasp_mode"] == "body_side_radial"
        scene.writer.ingest_frames(frames, config=config)
        recovered = scene.queries.propose_contacts(entity, overhead)
        assert recovered.status == "ready" and recovered.cursor.revision > lateral.cursor.revision

        for result in (lateral, recovered):
            candidate = result.best_candidate
            binding = ContactCandidateBinding(candidate["candidate_id"], result.cursor, entity)
            clear = scene.queries.check_clearance(binding, effector_id="arm", at_cursor=result.cursor)
            assert clear.status == "clear" and clear.excluded_contact_region["excluded_voxel_count"] > 0
            pre, grasp = candidate["pregrasp_pose_4x4"], candidate["grasp_pose_4x4"]
            detour = np.array(pre, copy=True)
            detour[:3, 3] = obstacle
            query = SweptPathQuery(waypoints=(detour.tolist(), pre, grasp), contact_candidate=binding)
            blocked = scene.queries.check_clearance(query, effector_id="arm", at_cursor=result.cursor)
            assert blocked.status == "blocked" and blocked.blocking_entity_id == other
            assert blocked.metrics["blocking_surface"] == "attributed_measured_surface"
            assert blocked.metrics["blocking_body"] == "tool"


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


def test_verified_attachment_removes_an_unsatisfiable_reobservation_demand():
    """Once ES verified the attachment, the pads cover the faces, so no view can re-certify them."""
    from types import SimpleNamespace

    from evidencescene.service._attachment_evidence import (
        VERIFIED_REASON,
        suppress_reobservation_when_attachment_verified,
        verified_attachment_at,
    )

    held = {
        "state": "held_by_effector", "attachment_verified": True, "effector_id": "arm",
        "reason": "reconciled_observed_comotion_and_retention",
        "metrics": {"robot_id": "bot", "attachment_evidence": {"entity_id": "block"}},
    }
    snapshot = SimpleNamespace(entity_lifecycles={"block": held})
    assert verified_attachment_at(snapshot, "block", "bot", "arm")["robot_id"] == "bot"
    # A different effector, a declared-only binding or an absent record never qualifies.
    assert verified_attachment_at(snapshot, "block", "bot", "other") is None
    assert verified_attachment_at(snapshot, "missing", "bot", "arm") is None
    declared = SimpleNamespace(entity_lifecycles={"block": {**held, "attachment_verified": False}})
    assert verified_attachment_at(declared, "block", "bot", "arm") is None

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Verdict:
        reason: str
        metrics: dict
        missing_evidence: tuple
        reobservation_hint: object

    verdict = _Verdict(reason="opposing_handle_contacts_require_reobservation", metrics={"a": 1},
                       missing_evidence=("opposing_handle_contact_surfaces_and_pad_space:block",),
                       reobservation_hint=object())
    out = suppress_reobservation_when_attachment_verified(verdict, snapshot, "block", "bot", "arm")
    assert out is not verdict and out.reason == VERIFIED_REASON
    assert out.missing_evidence == () and out.reobservation_hint is None
    assert out.metrics["verified_attachment"]["lifecycle_reason"] == "reconciled_observed_comotion_and_retention"

    # An unrelated verdict and an unverified entity are returned untouched.
    other = _Verdict(reason="all_grasp_proposals_blocked_by_neighbors", metrics={}, missing_evidence=(),
                     reobservation_hint=None)
    assert suppress_reobservation_when_attachment_verified(other, snapshot, "block", "bot", "arm") is other
    assert suppress_reobservation_when_attachment_verified(verdict, declared, "block", "bot", "arm") is verdict


def test_contact_observation_offers_every_unresolved_face_as_an_alternative():
    """Both jaw faces unobserved means two observations are possible, not one."""
    from types import SimpleNamespace

    from evidencescene.service._contact_candidates import _contact_observation_hint
    from evidencescene.volumetric.terminal_contact_clearance import ContactPatchMeasurement

    focus = (0.50, 0.10, 0.30)
    measurement = ContactPatchMeasurement(
        np.empty(0, dtype=np.int64),
        ("negative_jaw_target_surface_unobserved", "positive_jaw_target_surface_unobserved"),
        focus_world=focus, outward_world=(0.0, 1.0, 0.0),
        unresolved_faces=(
            ("negative_jaw_target_surface_unobserved", focus, (0.0, 1.0, 0.0)),
            ("positive_jaw_target_surface_unobserved", (0.50, 0.06, 0.30), (0.0, -1.0, 0.0)),
        ),
    )
    view = SimpleNamespace(camera_id="hand_camera", camera_role="wrist", camera_position_m=(0.50, 0.10, 0.60),
                           min_depth_m=0.05, max_depth_m=2.0)
    hint = _contact_observation_hint(measurement, SimpleNamespace(grasp_xyz_m=focus), "block", (view,))
    assert hint.recommended_camera_id == "hand_camera"
    assert len(hint.alternatives) == 1
    served = {a.serves for a in hint.alternatives} | {hint.unknown_cause}
    assert served == {"negative_jaw_target_surface_unobserved", "positive_jaw_target_surface_unobserved"}
    alternative = hint.alternatives[0]
    targets = {cause: point for cause, point, _ in measurement.unresolved_faces}
    assert alternative.look_at_xyz_m == targets[alternative.serves]
    assert hint.unobserved_centroid_xyz_m == targets[hint.unknown_cause]
    expected = (0.50, 0.06 - np.hypot(0.30, 0.04), 0.30) if alternative.serves.startswith("positive") else (0.50, 0.40, 0.30)
    np.testing.assert_allclose(alternative.viewpoint_xyz_m, expected, atol=1e-6)
