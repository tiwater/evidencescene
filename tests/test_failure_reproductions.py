"""Reproduce each historical consumer failure, then prove the corrected result.

A case is not a unit test of a helper. It builds the scene that failed, shows that the
old entry point still fails in the recorded way, and shows that the corrected entry
point is right by a measurement: an entity id, a voxel count, a pose error in metres,
a frame name, or a retained cursor. Status strings alone are not the proof.

The public imports are the ones a consumer writes. If a Layer-0 type drops off the
package root, these scenes fail at import.

Cases
  FR-1  Affordance says the approach is clear; the solid swept capsule reports
        terminal_target on the target itself.
  FR-2  An IK drift of the certified grasp looks like that same collision.
  FR-3  A display label and the store id are different strings for one object.
  FR-4  A grasp-frame convention the record does not declare is read as a collision.
  FR-5  open_scene keywords that a caller filters are dropped, and the scene opens
        on defaults with no error.
"""

from __future__ import annotations

import numpy as np

from evidencescene import (
    ContactCandidateBinding,
    IngestConfig,
    PlaneHint,
    RoiChangeQuery,
    SceneClient,
    SceneOpenParams,
    SweptPathQuery,
)
from evidencescene.server import SceneService
from evidencescene.protocol.types import GRASP_FRAME_CONVENTION
from tests.failure_scenes import certified_candidate, open_block_scene
from tests.test_v016_plane2_fixes import _render_raycast_boxes


def _poses(best):
    pre = np.asarray(best["pregrasp_pose_4x4"], dtype=np.float64)
    grasp = np.asarray(best["grasp_pose_4x4"], dtype=np.float64)
    return pre, grasp


def _clear(scene, query, cursor):
    return scene.queries.check_clearance(query, robot_id="bot", effector_id="arm", at_cursor=cursor)


def test_fr1_terminal_target_is_reproduced_and_certified_contact_is_proved() -> None:
    _, scene = open_block_scene()
    receipt, best, cid = certified_candidate(scene)
    pre, grasp = _poses(best)
    binding = ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="block")

    # The failure: the same pregrasp→grasp segment, swept as a solid capsule.
    failed = _clear(
        scene,
        SweptPathQuery(
            waypoints=(pre.tolist(), grasp.tolist()),
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        receipt.cursor,
    )
    assert failed.status == "blocked", failed.to_dict()
    assert failed.collision_phase == "terminal_target"
    assert failed.blocking_entity_id == "block"
    assert failed.candidate_id is None

    # The proof: the identical waypoints, bound to that candidate, exclude only its contact.
    proved = _clear(scene, SweptPathQuery(
        waypoints=(pre.tolist(), grasp.tolist()),
        contact_candidate=binding,
        exclude_support_plane_m=0.015,
        support_plane_z_m=0.0,
    ), receipt.cursor)
    assert proved.status == "clear", proved.to_dict()
    assert proved.candidate_id == cid
    region = proved.excluded_contact_region
    assert region is not None
    assert region["entity_id"] == "block"
    assert int(region["excluded_voxel_count"]) > 0
    assert region["frame_convention"] == GRASP_FRAME_CONVENTION
    assert float(proved.metrics["terminal_goal_position_error_m"]) <= 0.015


def test_fr2_ik_drift_is_reproduced_as_a_collision_and_proved_by_the_pose_error() -> None:
    _, scene = open_block_scene(scene_id="ik_drift")
    receipt, best, cid = certified_candidate(scene)
    pre, grasp = _poses(best)
    binding = ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="block")
    drift_pre = pre.copy()
    drift_grasp = grasp.copy()
    drift_pre[2, 3] += 0.022
    drift_grasp[2, 3] += 0.022

    # The failure: those drifted waypoints, unbound, are a terminal collision with the block.
    failed = _clear(
        scene,
        SweptPathQuery(
            waypoints=(drift_pre.tolist(), drift_grasp.tolist()),
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        receipt.cursor,
    )
    assert failed.status == "blocked", failed.to_dict()
    assert failed.blocking_entity_id == "block"
    assert failed.collision_phase == "terminal_target"

    # The proof: the same waypoints, bound, name the 22 mm miss and do not call it a collision.
    proved = _clear(
        scene,
        SweptPathQuery(
            waypoints=(drift_pre.tolist(), drift_grasp.tolist()),
            contact_candidate=binding,
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        receipt.cursor,
    )
    pose_error_m = float(proved.metrics["terminal_goal_position_error_m"])
    assert proved.status == "unknown", proved.to_dict()
    assert proved.blocking_entity_id is None
    assert proved.collision_phase is None
    assert abs(pose_error_m - 0.022) <= 0.003

    # A shift inside the 15 mm gate that drives a finger into the body is still a collision.
    jaw = grasp[:3, 0]
    jaw = jaw / max(1e-9, float(np.linalg.norm(jaw)))
    penetrated_grasp = grasp.copy()
    penetrated_grasp[:3, 3] = grasp[:3, 3] + 0.014 * jaw
    penetrated = _clear(
        scene,
        SweptPathQuery(
            waypoints=(pre.tolist(), penetrated_grasp.tolist()),
            contact_candidate=binding,
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        receipt.cursor,
    )
    assert penetrated.status == "blocked", penetrated.to_dict()
    assert penetrated.blocking_entity_id == "block"
    assert float(penetrated.metrics["terminal_goal_position_error_m"]) <= 0.015


def test_fr3_display_label_is_not_reported_as_the_blocking_id() -> None:
    _, scene = open_block_scene(entity_id="obj_1", concept_label="labeled_block", scene_id="label_vs_id")
    listed = scene.queries.entities()
    state = dict(listed.entity_states_3d["obj_1"])
    assert state["concept_label"] == "labeled_block"
    assert "labeled_block" not in listed.entity_states_3d

    receipt, best, cid = certified_candidate(scene, "obj_1")
    pre, grasp = _poses(best)

    # The failure shape: a consumer that reads the label cannot find it as the blocking id.
    failed = _clear(
        scene,
        SweptPathQuery(
            waypoints=(pre.tolist(), grasp.tolist()),
            exclude_support_plane_m=0.015,
            support_plane_z_m=0.0,
        ),
        receipt.cursor,
    )
    assert failed.status == "blocked"
    assert failed.blocking_entity_id == "obj_1"
    assert failed.blocking_entity_id != state["concept_label"]

    # The proof: the bound query names the same store id, and the label does not bind.
    proved = _clear(
        scene,
        ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="obj_1"),
        receipt.cursor,
    )
    assert proved.status == "clear", proved.to_dict()
    assert proved.excluded_contact_region["entity_id"] == "obj_1"
    labeled = _clear(
        scene,
        ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="labeled_block"),
        receipt.cursor,
    )
    assert labeled.status == "unknown"
    assert labeled.unknown_cause == "invalid_contact_candidate_binding"


def test_fr4_foreign_frame_convention_is_not_reported_as_a_collision() -> None:
    svc, scene = open_block_scene(scene_id="frame_convention")
    receipt, best, cid = certified_candidate(scene)
    binding = ContactCandidateBinding(candidate_id=cid, cursor=receipt.cursor, entity_id="block")

    # The proof on the honest record: the convention is on the candidate and on the receipt.
    proved = _clear(scene, binding, receipt.cursor)
    assert proved.status == "clear", proved.to_dict()
    assert best["grasp_frame_convention"] == GRASP_FRAME_CONVENTION
    assert proved.excluded_contact_region["frame_convention"] == GRASP_FRAME_CONVENTION

    # The failure: a record that names a different convention used to be interpreted in the
    # hardcoded frame and came back blocked. Rewriting that one field and re-querying the
    # same waypoints must stay unknown, with no blocking entity.
    managed = svc._scenes[receipt.cursor.scene_id]
    stored = managed.runtime.store.lookup_contact_candidate(receipt.cursor, cid)
    assert stored["grasp_frame_convention"] == GRASP_FRAME_CONVENTION
    stored["grasp_frame_convention"] = "minus_z_approach_plus_y_jaw"
    managed.runtime.store.register_contact_candidates(receipt.cursor, {cid: stored})
    failed = _clear(scene, binding, receipt.cursor)
    assert failed.status == "unknown", failed.to_dict()
    assert failed.reason == "grasp_frame_convention_mismatch"
    assert failed.blocking_entity_id is None
    assert failed.collision_phase is None


def test_fr5_filtered_open_scene_keywords_change_retention_and_frame_when_passed_as_a_spec() -> None:
    """The old flat keywords were dropped by a caller that filters unknown names.

    Opening with no spec is that failure: frame id falls back to ``world`` and the
    default retention keeps every ingest. Opening with SceneOpenParams must show up
    on the snapshot frame id, and a one-revision budget must make the oldest RGB-D
    pair unavailable while a larger budget keeps the same pair.
    """
    frames = [
        _render_raycast_boxes(
            "fixed_cam",
            cam_pos=(0.0, -0.45, 0.55),
            target=(0.0, 0.0, 0.0),
            boxes=[{"name": "box", "center": (0.0, 0.0, 0.04), "extents": (0.08, 0.08, 0.08), "color": (180, 80, 40)}],
            width=160,
            height=120,
            fx=180.0,
            fy=180.0,
            observation_ns=1_000_000_000 * (i + 1),
            observation_id=f"obs_{i}",
        )[0]
        for i in range(3)
    ]
    roi = RoiChangeQuery(center_xyz_m=(0.0, 0.0, 0.04), radius_m=0.08)
    svc = SceneService()
    client = SceneClient.in_process(svc)

    bare = client.open_scene("bare_defaults")
    assert bare.queries.snapshot().frame_id == "world"

    short = client.open_scene(
        "short_memory",
        SceneOpenParams(frame_id="table_frame", max_retained_rgbd_revisions=1),
    )
    assert short.queries.snapshot().frame_id == "table_frame"
    short_cursors = [
        short.writer.ingest_frames(
            [frame],
            config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=False),
            plane_hint=PlaneHint.horizontal(0.0),
        ).cursor
        for frame in frames
    ]
    short_roi = short.queries.changes(short_cursors[0], short_cursors[-1], roi=roi)
    assert short_roi.roi_change is not None
    assert short_roi.roi_change["status"] == "unavailable"

    long = client.open_scene(
        "long_memory",
        SceneOpenParams(frame_id="table_frame", max_retained_rgbd_revisions=4),
    )
    long_cursors = [
        long.writer.ingest_frames(
            [frame],
            config=IngestConfig(stride=1, enable_entity_graph=False, enable_clearance_field=False),
            plane_hint=PlaneHint.horizontal(0.0),
        ).cursor
        for frame in frames
    ]
    long_roi = long.queries.changes(long_cursors[0], long_cursors[-1], roi=roi)
    assert long_roi.roi_change is not None
    assert long_roi.roi_change["status"] != "unavailable"
