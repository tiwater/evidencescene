"""Calibrated scenes shared by failure-reproduction tests.

These builders are not tests. A test reproduces a historical failure on the old entry
point and proves the corrected entry with measurements from the same scene.
"""

from __future__ import annotations

from evidencescene import (
    EffectorSpec,
    IngestConfig,
    PlaneHint,
    RobotSpec,
    SceneClient,
)
from evidencescene.protocol.requests import ContactProposalParams
from evidencescene.server import SceneService
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D
from tests.test_v016_plane2_fixes import _render_raycast_boxes


def open_block_scene(*, entity_id: str = "block", concept_label: str | None = None, scene_id: str = "bound_terminal"):
    """One fixed camera looking at a flat block on a table, ingested through SceneClient."""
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


def certified_candidate(scene, entity_id: str = "block"):
    """The public propose_contacts receipt for one antipodal candidate whose approach is clear."""
    receipt = scene.queries.propose_contacts(
        entity_id,
        ContactProposalParams(
            contact_mode="antipodal",
            robot_id="bot",
            effector_id="arm",
            support_plane_z_m=0.0,
        ),
    )
    if receipt.status != "ready" or receipt.best_candidate is None:
        raise AssertionError((receipt.status, receipt.reason, receipt.metrics))
    best = receipt.best_candidate
    if best["approach_clearance"]["decision"] != "clear":
        raise AssertionError(best["approach_clearance"])
    return receipt, best, str(best["candidate_id"])
