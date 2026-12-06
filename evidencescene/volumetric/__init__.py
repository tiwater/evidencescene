"""EvidenceScene v4 Volumetric 3D Entity Graph & Automatic pre->post SceneStateDiff (Pillar 1).

Strictly pure lower-middle layer in the EvidenceScene DAG:
- Zero VLM / LLM / semantic planner coupling
- Zero task / benchmark / simulator coupling
- Zero image rendering
- Zero unobserved-state fabrication (occluded / out-of-FOV entities report ``occluded_unknown``)
"""

from __future__ import annotations

from evidencescene.volumetric.entity_graph import (
    DELTA_CLASSES,
    ENTITY_VISIBILITY_STATES,
    VOLUMETRIC_RELATIONS,
    CalibratedViewAdapter,
    EntityMaskHint2D,
    HeightDistribution3D,
    ObjectState3D,
    ObjectStateDelta,
    OrientedBox3D,
    SceneStateDiff,
    VolumetricEntityGraphResult,
    VolumetricRelationEdge,
    build_volumetric_entity_graph,
    compute_scene_delta,
    fit_oriented_box_3d,
)

__all__ = [
    "CalibratedViewAdapter",
    "DELTA_CLASSES",
    "ENTITY_VISIBILITY_STATES",
    "EntityMaskHint2D",
    "HeightDistribution3D",
    "ObjectState3D",
    "ObjectStateDelta",
    "OrientedBox3D",
    "SceneStateDiff",
    "VOLUMETRIC_RELATIONS",
    "VolumetricEntityGraphResult",
    "VolumetricRelationEdge",
    "build_volumetric_entity_graph",
    "compute_scene_delta",
    "fit_oriented_box_3d",
]
