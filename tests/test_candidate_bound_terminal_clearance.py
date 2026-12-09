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


def _open_block_scene():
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
    scene = client.open_scene("bound_terminal")
    scene.writer.upsert_robot(robot_spec)
    scene.writer.ingest_frames(
        [frame],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[
            EntityMaskHint2D(
                "fixed_cam",
                mask_bool_hw=masks["block"],
                entity_id_hint="block",
                concept_label="block",
                observed_instance_mask=True,
            ),
        ],
    )
    return scene


def _certified_candidate(scene):
    receipt = scene.queries.propose_contacts("block", ContactProposalParams(contact_mode="antipodal", robot_id="bot", effector_id="arm", support_plane_z_m=0.0))
    assert receipt.status == "ready", (receipt.status, receipt.reason, receipt.metrics)
    best = receipt.best_candidate
    assert best is not None
    assert best["approach_clearance"]["decision"] == "clear"
    cid = str(best["candidate_id"])
    assert len(cid) == 64 and all(c in "0123456789abcdef" for c in cid)
    assert best["approach_clearance"]["candidate_id"] == cid
    return receipt, best, cid


def test_bound_terminal_clearance_matches_certified_candidate_and_rejects_controls() -> None:
    scene = _open_block_scene()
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
