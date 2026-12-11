"""EvidenceScene v4 Volumetric Spatial Engine (Pillars 1, 2, 3 & 4).

Strictly pure leaf subpackage in the EvidenceScene DAG:
- Pillar 1 (``entity_graph``): Dual-mode 3D volumetric entity graph + automatic ``SceneStateDiff``
- Pillar 2 (``clearance_field``): Multi-frame 3D swept collision & tri-state clearance field
- Pillar 3 (``precision_mating``): Sub-centimeter (1-15 mm) bimodal foreground & precision mating geometry
- Pillar 4 (``tracking_4d``, ``visual_odometry``): True 4D cross-time tracking & Schur-gated RGB-D VO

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
    mask_points_in_world_capsules,
    normalize_world_capsules,
)
from evidencescene.volumetric.graph_types import (
    OBB_EXTENT_PROVENANCES,
    OBB_EXTENT_UNDERDETERMINED,
)
from evidencescene.volumetric.entity_graph import (
    ANTI_SPLIT_3D_MODES,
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
    deduplicate_cavity_entities_3d,
    detect_and_merge_3d_split_masks,
    estimate_standing_shaft_3d,
    fit_oriented_box_3d,
    project_rgb_mask_to_plane,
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
from evidencescene.volumetric.tracking_4d import (
    DYNAMIC_EVENT_KINDS,
    DynamicEvent4D,
    DynamicTracker4D,
    EntityTrack4D,
    IntruderAlert4D,
    TrackingStepReceipt,
    TrackSample4D,
    obb_geometry_similarity,
)
from evidencescene.volumetric.visual_odometry import (
    VO_METHODS,
    VO_OBSERVABILITY_STATUSES,
    VO_POSE_SOURCES,
    ExternalVOEstimator,
    RgbdVisualOdometryAdapter,
    VOFrameAlignment,
)

__all__ = [
    "ANTI_SPLIT_3D_MODES",
    "BimodalForegroundProfile",
    "CLEARANCE_DECISIONS",
    "CalibratedViewAdapter",
    "Capsule3D",
    "DELTA_CLASSES",
    "DYNAMIC_EVENT_KINDS",
    "DynamicEvent4D",
    "DynamicTracker4D",
    "ENTITY_VISIBILITY_STATES",
    "OBB_EXTENT_PROVENANCES",
    "OBB_EXTENT_UNDERDETERMINED",
    "EntityMaskHint2D",
    "EntityTrack4D",
    "ExternalVOEstimator",
    "HeightDistribution3D",
    "IntruderAlert4D",
    "MATING_DECISIONS",
    "MatingAlignmentVerdict",
    "ObjectState3D",
    "ObjectStateDelta",
    "OrientedBox3D",
    "PRECISION_FEATURE_KINDS",
    "PrecisionFeature3D",
    "RgbdVisualOdometryAdapter",
    "SceneStateDiff",
    "SweptCollisionVerdict",
    "SweptSegmentResult",
    "TrackSample4D",
    "TrackingStepReceipt",
    "UNKNOWN_POLICIES",
    "VOFrameAlignment",
    "VO_METHODS",
    "VO_OBSERVABILITY_STATUSES",
    "VO_POSE_SOURCES",
    "VOLUMETRIC_RELATIONS",
    "VolumetricClearanceField",
    "VolumetricEntityGraphResult",
    "VolumetricRelationEdge",
    "assess_mating_alignment",
    "build_volumetric_entity_graph",
    "compute_scene_delta",
    "deduplicate_cavity_entities_3d",
    "detect_and_merge_3d_split_masks",
    "estimate_standing_shaft_3d",
    "extract_bimodal_foreground",
    "fit_oriented_box_3d",
    "mask_points_in_world_capsules",
    "measure_precision_feature",
    "normalize_world_capsules",
    "obb_geometry_similarity",
    "project_rgb_mask_to_plane",
]
