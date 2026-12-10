"""Controls through the formal ``check_clearance`` entry for attachment widening.

The widening in the candidate-bound terminal path has two failure modes that a unit test on
the resolver cannot see:

  1. an unattached independent obstacle that actually intrudes the swept volume must never
     be reported ``clear``
  2. an obstacle far from the trajectory must not be downgraded merely because attachment
     ids were inferred -- the downgrade must fire only when the widening was load-bearing

Both are exercised here through the public entry point.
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


def _scene(scene_id: str):
    _svc, _client, scene = open_in_process_scene(scene_id)
    frame, _ = render_box_scene_rgbd(
        camera_id="top",
        cam_pos=(0.0, 0.0, 0.8),
        target=(0.0, 0.0, 0.0),
        boxes=[{"id": "blk", "bounds": (-0.03, 0.03, -0.03, 0.03, 0.0, 0.05), "rgb": (200, 60, 40)}],
        camera_role="overhead",
    )
    scene.writer.ingest_frames(
        [frame],
        config=IngestConfig(stride=1, enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    scene.writer.upsert_robot(_robot())
    return scene


def test_unattached_obstacle_intruding_the_swept_volume_is_not_clear() -> None:
    """An independent obstacle in the corridor must block, whatever the attachment logic says."""
    scene = _scene("attach_control_blocked")
    ents = list(scene.queries.entities().entities.keys())
    assert ents
    T0 = np.eye(4)
    T0[:3, 3] = [0.0, 0.0, 0.20]
    T1 = np.eye(4)
    T1[:3, 3] = [0.0, 0.0, 0.055]  # straight down into the box on the table
    r = scene.queries.check_clearance(SweptPathQuery(waypoints=(T0, T1), held_obb=None))
    assert r.status != "clear", f"a corridor through a measured obstacle was certified clear: {r.reason}"


def test_far_obstacle_is_not_downgraded_by_inferred_attachment() -> None:
    """Attachment ids alone must not downgrade a verdict the widening did not affect."""
    scene = _scene("attach_control_far")
    ents = list(scene.queries.entities().entities.keys())
    assert ents
    # A corridor well away from every measured object.
    T0 = np.eye(4)
    T0[:3, 3] = [0.35, 0.0, 0.30]
    T1 = np.eye(4)
    T1[:3, 3] = [0.35, 0.10, 0.30]
    r = scene.queries.check_clearance(SweptPathQuery(waypoints=(T0, T1), held_obb=None))
    assert r.status != "blocked", f"a far corridor was blocked: {r.reason}"
    if r.reason == "attachment_inferred_from_single_snapshot_not_certified":
        pytest.fail(
            "a far corridor was downgraded by inferred attachment even though the widened "
            "region contributed no excluded voxels"
        )


def test_binding_rejects_an_unknown_candidate_id() -> None:
    """A binding to a candidate that was never certified must fail closed, not clear."""
    scene = _scene("attach_control_unknown_candidate")
    ents = list(scene.queries.entities().entities.keys())
    assert ents
    cur = scene.queries.snapshot().cursor
    T0 = np.eye(4)
    T0[:3, 3] = [0.0, 0.0, 0.20]
    T1 = np.eye(4)
    T1[:3, 3] = [0.0, 0.0, 0.06]
    r = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=(T0, T1),
            held_obb=None,
            contact_candidate=ContactCandidateBinding(
                candidate_id="0" * 64, cursor=cur, entity_id=ents[0]
            ),
        )
    )
    assert r.status != "clear", (
        f"an uncertified candidate binding produced clear: {r.reason}"
    )
