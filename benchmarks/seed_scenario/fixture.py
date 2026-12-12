"""Analytic seed-scenario fixture: a carafe with a protruding handle on a table.

Public-SDK only on the EvidenceScene side: the caller opens a scene, ingests the returned
frames and queries it. The RGB-D frames come from the repository's analytic box renderer in
``tests/_scene_helpers.py`` (a development dependency, not part of the installed package).

Known limitation, measured on this fixture: the analytic handle bar is NOT yet recognised as a
protruding handle by the 3D detector, so ``handle_wrap`` answers
``approach_corridor_unobserved_requires_reobservation`` and ``auto`` answers
``contact_region_unresolved`` with body-only candidates. This module is therefore a scaffold for
the seed-scenario repro, not a reproduction of the RM75 handle case; the handle geometry needs
tuning against a shape the detector accepts.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from evidencescene import IngestConfig, PlaneHint, SceneClient
from evidencescene.server import SceneService
from evidencescene.volumetric import EntityMaskHint2D
from tests._scene_helpers import render_box_scene_rgbd

ENTITY_ID = "carafe"
CARAFE_BOXES: tuple[dict[str, Any], ...] = (
    {"id": ENTITY_ID, "bounds": (-0.030, 0.030, -0.030, 0.030, 0.0, 0.110), "rgb": (210, 155, 95)},
    {"id": "handle", "bounds": (0.030, 0.075, -0.008, 0.008, 0.040, 0.080), "rgb": (205, 150, 90)},
)
CAMERAS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("cam_front", (0.0, -0.45, 0.12), (0.0, 0.0, 0.06)),
    ("cam_side", (0.45, -0.18, 0.12), (0.0, 0.0, 0.06)),
)


def carafe_frames(*, observation_ns: int = 1_000_000_000) -> tuple[list[Any], list[EntityMaskHint2D]]:
    """Render the carafe scene from both cameras and return ``(frames, mask_hints)``."""
    frames: list[Any] = []
    hints: list[EntityMaskHint2D] = []
    for camera_id, cam_pos, target in CAMERAS:
        frame, masks = render_box_scene_rgbd(
            camera_id=camera_id, cam_pos=cam_pos, target=target, boxes=list(CARAFE_BOXES),
            width=220, height=180, fx=240.0, fy=240.0, observation_ns=observation_ns,
        )
        frames.append(frame)
        hints.append(EntityMaskHint2D(
            camera_id=camera_id,
            mask_bool_hw=np.asarray(masks[ENTITY_ID], dtype=bool) | np.asarray(masks["handle"], dtype=bool),
            entity_id_hint=ENTITY_ID, concept_label="vessel", observed_instance_mask=True,
        ))
    return frames, hints


def build_carafe_scene(scene_id: str = "seed_scenario", *, observation_ns: int = 1_000_000_000):
    """Open an in-process scene, ingest the carafe frames and return ``(service, client, scene, cursor)``."""
    service = SceneService()
    client = SceneClient.in_process(service)
    scene = client.open_scene(scene_id)
    frames, hints = carafe_frames(observation_ns=observation_ns)
    receipt = scene.writer.ingest_frames(
        frames,
        config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=hints,
    )
    return service, client, scene, receipt.cursor


def close_scene(service: SceneService) -> None:
    """Shut the fixture's service down."""
    service.shutdown()


__all__: Sequence[str] = ("CARAFE_BOXES", "CAMERAS", "ENTITY_ID", "build_carafe_scene", "carafe_frames", "close_scene")
