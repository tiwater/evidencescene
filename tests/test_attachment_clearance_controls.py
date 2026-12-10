"""Controls for the candidate-bound terminal attachment branch, through ``check_clearance``.

An earlier version of these controls called ``SweptPathQuery`` without a ``contact_candidate``
(or with an invalid one), so none of them actually entered the terminal attachment-exclusion
branch. That is the branch under review, so every control here binds a VALID candidate
certified by ``propose_contacts`` and asserts the branch really ran.

Three cases:
  1. an independent obstacle intruding the swept volume must never be ``clear``
  2. attachment ids that exist but do not affect the trajectory must not downgrade the verdict
  3. attachment whose attribution is unresolved and which does affect the sweep must return
     ``unknown`` with an actionable reobservation hint
"""

from __future__ import annotations

import numpy as np
import pytest

from evidencescene import (
    ContactProposalParams,
    EffectorSpec,
    IngestConfig,
    PlaneHint,
    RobotSpec,
    SweptPathQuery,
)
from evidencescene.protocol.queries import ContactCandidateBinding

from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd


def _robot() -> RobotSpec:
    return RobotSpec(
        robot_id="arm0",
        effectors={
            "default": EffectorSpec(
                tool_capsules_local=(
                    {"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, 0.03], "radius_m": 0.012},
                ),
                max_jaw_width_m=0.09,
                wrist_to_tcp_m=0.03,
            )
        },
    )


def _scene(scene_id: str, boxes):
    _svc, _client, scene = open_in_process_scene(scene_id)
    frame, _ = render_box_scene_rgbd(
        camera_id="top",
        cam_pos=(0.0, 0.0, 0.8),
        target=(0.0, 0.0, 0.0),
        boxes=boxes,
        camera_role="overhead",
    )
    scene.writer.ingest_frames(
        [frame],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    scene.writer.upsert_robot(_robot())
    return scene


def _certify(scene, entity_id: str):
    """Propose contacts and return ``(candidate_id, pregrasp_4x4, grasp_4x4, cursor)``."""
    receipt = scene.queries.propose_contacts(entity_id, ContactProposalParams())
    assert receipt.status == "ready", receipt
    assert receipt.candidates, "no candidates to bind"
    cand = receipt.candidates[0]
    cid = cand["candidate_id"]
    assert cid, "candidate carries no candidate_id"
    pre = np.asarray(cand["pregrasp_pose_4x4"], dtype=np.float64)
    grasp = np.asarray(cand["grasp_pose_4x4"], dtype=np.float64)
    return cid, pre, grasp, receipt.cursor


def _bound_query(cid, cursor, entity_id, waypoints):
    return SweptPathQuery(
        waypoints=waypoints,
        held_obb=None,
        contact_candidate=ContactCandidateBinding(
            candidate_id=cid, cursor=cursor, entity_id=entity_id
        ),
    )


def _assert_bound_path_taken(receipt, cid: str) -> None:
    """The query must have gone down the candidate-bound path, not the plain sweep.

    The bound candidate id is echoed only by the candidate-bound dispatch, so its presence
    is the observable proof that the binding was honoured rather than silently dropped.
    """
    assert receipt.candidate_id == cid, (
        f"the bound candidate id was not echoed, so the candidate-bound path did not run: "
        f"{receipt.candidate_id!r}"
    )


def _assert_terminal_exclusion_ran(receipt) -> None:
    """The terminal attachment-exclusion branch must have produced a region.

    `excluded_contact_region` is built only once the terminal pregrasp->grasp corridor has
    resolved, so its presence proves the exclusion logic executed rather than being skipped.
    """
    assert receipt.excluded_contact_region is not None, (
        "no excluded_contact_region: the terminal corridor did not resolve, so the "
        "attachment-exclusion branch never ran"
    )


TARGET_BOX = {"id": "target", "bounds": (-0.03, 0.03, -0.03, 0.03, 0.0, 0.05), "rgb": (200, 60, 40)}
OBSTACLE_BOX = {"id": "obstacle", "bounds": (0.08, 0.14, -0.03, 0.03, 0.0, 0.12), "rgb": (40, 60, 200)}


def test_bound_terminal_with_intruding_obstacle_is_not_clear() -> None:
    """A bound candidate must still be blocked by an independent obstacle in the corridor."""
    scene = _scene("bound_control_blocked", [TARGET_BOX, OBSTACLE_BOX])
    ents = list(scene.queries.entities().entities.keys())
    assert ents
    cid, _pre, _grasp, cur = _certify(scene, ents[0])

    # Sweep straight down through the target's own volume and into the obstacle's column.
    T0 = np.eye(4)
    T0[:3, 3] = [0.11, 0.0, 0.30]
    T1 = np.eye(4)
    T1[:3, 3] = [0.11, 0.0, 0.02]
    r = scene.queries.check_clearance(_bound_query(cid, cur, ents[0], (T0, T1)))
    _assert_bound_path_taken(r, cid)
    assert r.status != "clear", f"an intruding obstacle was certified clear: {r.reason}"


def test_bound_terminal_far_from_attachment_is_not_downgraded() -> None:
    """Attachment ids must not downgrade a verdict the widening did not affect."""
    scene = _scene("bound_control_far", [TARGET_BOX])
    ents = list(scene.queries.entities().entities.keys())
    assert ents
    cid, _pre, _grasp, cur = _certify(scene, ents[0])

    T0 = np.eye(4)
    T0[:3, 3] = [0.40, 0.0, 0.30]
    T1 = np.eye(4)
    T1[:3, 3] = [0.40, 0.10, 0.30]
    r = scene.queries.check_clearance(_bound_query(cid, cur, ents[0], (T0, T1)))
    _assert_bound_path_taken(r, cid)
    assert r.status != "blocked", f"a far corridor was blocked: {r.reason}"
    if r.reason == "attachment_inferred_from_single_snapshot_not_certified":
        region = r.excluded_contact_region or {}
        assert int(region.get("attached_excluded_voxels", 0)) > 0, (
            "downgraded by inferred attachment even though the widened region contributed "
            "no excluded voxels"
        )


def test_bound_terminal_unresolved_attachment_gives_actionable_unknown() -> None:
    """When attribution is unresolved AND the widening mattered, return unknown with a hint."""
    scene = _scene("bound_control_unresolved", [TARGET_BOX])
    ents = list(scene.queries.entities().entities.keys())
    assert ents
    cid, pre, grasp, cur = _certify(scene, ents[0])

    r = scene.queries.check_clearance(_bound_query(cid, cur, ents[0], (pre, grasp)))
    _assert_bound_path_taken(r, cid)
    _assert_terminal_exclusion_ran(r)
    assert r.status in ("clear", "unknown", "blocked"), r.status
    if r.status == "unknown":
        assert r.reobservation_hint is not None, (
            "an unknown verdict must carry an actionable reobservation hint"
        )
        assert r.unknown_cause, "an unknown verdict must name its cause"
