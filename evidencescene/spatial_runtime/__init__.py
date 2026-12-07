"""Core EvidenceScene Spatial State Runtime (perception + SceneStore owner).

Layered package architecture (zero-breaking façade over ``evidencescene.spatial_runtime``):
- :mod:`evidencescene.spatial_runtime.types`: calibrated RGB-D inputs, plane/entity hints, and SE(3)/voxel helpers.
- :mod:`evidencescene.spatial_runtime.rgbd_pool`: bounded RGB-D retention, cursor pinning, and ClearanceField resolution.
- :mod:`evidencescene.spatial_runtime.ingest_pipeline`: multi-camera RGB-D frame & bundle ingestion.
- :mod:`evidencescene.spatial_runtime.serialization`: snapshot serialization, observability gates, and viewpoint ranking.
- :mod:`evidencescene.spatial_runtime.verification_ops`: contact/tool/lift verification, lifecycles, and ROI projection.
- :mod:`evidencescene.spatial_runtime.volumetric_queries`: entity states, scene deltas, swept clearance, precision mating.
- :mod:`evidencescene.spatial_runtime.tracking_ops`: 4D tracking, VO alignment, and fixture SE(3) re-anchoring.
- :mod:`evidencescene.spatial_runtime.region_ops`: multi-station region merging and overhead RGB refinement.
- :mod:`evidencescene.spatial_runtime.runtime`: :class:`EvidenceSceneRuntime` façade.
"""

from __future__ import annotations

from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    MeasuredAffordanceAnchor,
    ReceptacleModel3D,
    WorkspaceRegion3D,
)
from evidencescene.spatial_runtime.runtime import EvidenceSceneRuntime
from evidencescene.spatial_runtime.types import (
    EntityObservationHint,
    PlaneHint,
    RGBDFrameInput,
    _coerce_rectified_frame,
    _estimate_dominant_horizontal_plane_z,
    _normalize_se3,
    _rgbd_buffer_sample_sig,
    _voxel_colors_and_visibility,
)
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    RevisionConflict,
    SceneCapacityError,
    SceneCursor,
    SceneStore,
    SpatialSnapshot,
)
from evidencescene.volumetric import (
    CalibratedViewAdapter,
    Capsule3D,
    DynamicEvent4D,
    EntityMaskHint2D,
    EntityTrack4D,
    MatingAlignmentVerdict,
    OrientedBox3D,
    PrecisionFeature3D,
    SceneStateDiff,
    SweptCollisionVerdict,
    TrackingStepReceipt,
    VOFrameAlignment,
    VolumetricClearanceField,
    build_volumetric_entity_graph,
    mask_points_in_world_capsules,
    normalize_world_capsules,
)

__all__ = [
    "CalibratedCameraObservation",
    "CalibratedRGBDFrame",
    "CalibratedViewAdapter",
    "Capsule3D",
    "DynamicEvent4D",
    "EntityLifecycleRecord",
    "EntityMaskHint2D",
    "EntityObservationHint",
    "EntityTrack4D",
    "EvidenceSceneRuntime",
    "MatingAlignmentVerdict",
    "MeasuredAffordanceAnchor",
    "OrientedBox3D",
    "PlaneHint",
    "PrecisionFeature3D",
    "RGBDFrameInput",
    "ReceptacleModel3D",
    "RevisionConflict",
    "SceneCapacityError",
    "SceneCursor",
    "SceneStateDiff",
    "SceneStore",
    "SpatialSnapshot",
    "SweptCollisionVerdict",
    "TrackingStepReceipt",
    "VOFrameAlignment",
    "VolumetricClearanceField",
    "WorkspaceRegion3D",
    "build_volumetric_entity_graph",
    "mask_points_in_world_capsules",
    "normalize_world_capsules",
]
