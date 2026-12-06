"""EvidenceScene v4 Volumetric Spatial Engine (Pillars 1, 2 & 3).

Strictly pure leaf subpackage in the EvidenceScene DAG:
- Pillar 1 (``entity_graph``): Dual-mode 3D volumetric entity graph + automatic ``SceneStateDiff``
- Pillar 2 (``clearance_field``): Multi-frame 3D swept collision & tri-state clearance field
- Pillar 3 (``precision_mating``): Sub-centimeter (1-15 mm) bimodal foreground & precision mating geometry

Zero VLM / LLM / task / benchmark / simulator coupling, zero image rendering, zero fabrication.
"""

from __future__ import annotations

from evidencescene.volumetric.clearance_field import (
    CLEARANCE_DECISIONS,
    UNKNOWN_POLICIES,
    Capsule3D,
    SweptCollisionVerdict,
    SweptSegmentResult,
    VolumetricClearanceField,
)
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
from evidencescene.volumetric.precision_mating import (
    MATING_DECISIONS,
    PRECISION_FEATURE_KINDS,
    BimodalForegroundProfile,
    MatingAlignmentVerdict,
    PrecisionFeature3D,
    assess_mating_alignment,
    extract_bimodal_foreground,
    measure_precision_feature,
)

__all__ = [
    "BimodalForegroundProfile",
    "CLEARANCE_DECISIONS",
    "CalibratedViewAdapter",
    "Capsule3D",
    "DELTA_CLASSES",
    "ENTITY_VISIBILITY_STATES",
    "EntityMaskHint2D",
    "HeightDistribution3D",
    "MATING_DECISIONS",
    "MatingAlignmentVerdict",
    "ObjectState3D",
    "ObjectStateDelta",
    "OrientedBox3D",
    "PRECISION_FEATURE_KINDS",
    "PrecisionFeature3D",
    "SceneStateDiff",
    "SweptCollisionVerdict",
    "SweptSegmentResult",
    "UNKNOWN_POLICIES",
    "VOLUMETRIC_RELATIONS",
    "VolumetricClearanceField",
    "VolumetricEntityGraphResult",
    "VolumetricRelationEdge",
    "assess_mating_alignment",
    "build_volumetric_entity_graph",
    "compute_scene_delta",
    "extract_bimodal_foreground",
    "fit_oriented_box_3d",
    "measure_precision_feature",
]
