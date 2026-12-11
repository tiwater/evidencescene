"""Generic revisioned 3D spatial-relation, continuity, and clearance queries.

Layered package architecture (zero-breaking façade over ``evidencescene.spatial_relations``):
- :mod:`evidencescene.spatial_relations.types`: immutable verdicts, geometry, region, and receptacle datatypes.
- :mod:`evidencescene.spatial_relations.camera`: calibrated RGB-D camera observations & projection math.
- :mod:`evidencescene.spatial_relations.geometry`: polygon insets, heightfields, and 3D entity/region reconstruction.
- :mod:`evidencescene.spatial_relations.roi_projection`: snapshot 3D->2D entity projection & local ROI change checks.
- :mod:`evidencescene.spatial_relations.receptacles`: baseline, region, receptacle registration & interior memory.
- :mod:`evidencescene.spatial_relations.containment`: region containment, support surfaces, and free-space search.
- :mod:`evidencescene.spatial_relations.drop_slots`: cavity visibility and ranked 3D drop-slot synthesis.
- :mod:`evidencescene.spatial_relations.relocation_stability`: relocation & receptacle stability certification.
- :mod:`evidencescene.spatial_relations.grasp_and_approach`: approach corridors and single-entity grasp geometry.
- :mod:`evidencescene.spatial_relations.continuity`: surface continuity, separation, and grasp retention.
- :mod:`evidencescene.spatial_relations.lifecycle`: entity lifecycle state machine & measured affordance anchors.
- :mod:`evidencescene.spatial_relations.evaluator`: :class:`SpatialRelationEvaluator` façade.
"""

from __future__ import annotations

from evidencescene.spatial_relations.camera import (
    CalibratedCameraObservation,
    depth_m_to_uint16_mm,
    quat_wxyz_to_rotation_matrix,
)
from evidencescene.spatial_relations.evaluator import SpatialRelationEvaluator
from evidencescene.spatial_relations.geometry import (
    _convex_hull_2d_ccw,
    _inward_inset_polygon_xy,
    _is_convex_ccw_polygon,
    _normalize_obb_spec,
    _normalize_polygon_xy,
    _normalize_station_xyyaw,
    _obb_xy_mask_on_grid,
    _points_in_polygon_and_edge_dist,
    _polygon_centroid_xy,
    _polygon_signed_area_xy,
    _ray_segments_min_dist_to_capsule,
    _relocation_appearance_similarity,
    _stations_close,
    build_world_heightfield,
    compute_lab_signature,
    estimate_local_support_plane_z,
    estimate_support_plane_z,
    extract_surface_clusters,
    infer_workspace_bounds_xy,
    lab_appearance_similarity,
    reconstruct_entity_geometry_from_rgbd,
    reconstruct_region_from_rgbd,
)
from evidencescene.spatial_relations.roi_projection import (
    _inspect_local_roi_view_impl,
    evaluate_local_roi_change_views,
    project_snapshot_entities,
)
from evidencescene.spatial_relations.types import (
    ENTITY_FOV_STATUSES,
    ENTITY_LIFECYCLE_STATES,
    ActiveEntitiesProjection,
    ApproachClearanceVerdict,
    BoundEntitySurface,
    DropSlot3D,
    DropSlotProposalVerdict,
    EntityGeometry3D,
    EntityLifecycleRecord,
    FreshnessAudit,
    GraspGeometryVerdict,
    LocalROIChangeVerdict,
    AlternativeViewpoint,
    MeasuredAffordanceAnchor,
    ProjectedPoint2D,
    ReceptacleModel3D,
    ReceptacleStabilityVerdict,
    RegionClearanceVerdict,
    RegionInteriorMemory3D,
    RelocationVerificationVerdict,
    ReobservationHint,
    SpatialRelationVerdict,
    SupportingObservation,
    SurfaceCluster3D,
    SurfaceContinuityVerdict,
    WorkspaceRegion3D,
    _PublishedRevisionRecord,
    _normalize_receptacle_modes,
    _shaft_xy_at_z,
)

__all__ = [
    "ActiveEntitiesProjection",
    "ApproachClearanceVerdict",
    "BoundEntitySurface",
    "CalibratedCameraObservation",
    "DropSlot3D",
    "DropSlotProposalVerdict",
    "ENTITY_FOV_STATUSES",
    "ENTITY_LIFECYCLE_STATES",
    "EntityGeometry3D",
    "EntityLifecycleRecord",
    "FreshnessAudit",
    "GraspGeometryVerdict",
    "LocalROIChangeVerdict",
    "AlternativeViewpoint",
    "MeasuredAffordanceAnchor",
    "ProjectedPoint2D",
    "ReceptacleModel3D",
    "ReceptacleStabilityVerdict",
    "RegionClearanceVerdict",
    "RegionInteriorMemory3D",
    "RelocationVerificationVerdict",
    "ReobservationHint",
    "SpatialRelationEvaluator",
    "SpatialRelationVerdict",
    "SupportingObservation",
    "SurfaceCluster3D",
    "SurfaceContinuityVerdict",
    "WorkspaceRegion3D",
    "build_world_heightfield",
    "compute_lab_signature",
    "depth_m_to_uint16_mm",
    "estimate_local_support_plane_z",
    "estimate_support_plane_z",
    "evaluate_local_roi_change_views",
    "extract_surface_clusters",
    "infer_workspace_bounds_xy",
    "lab_appearance_similarity",
    "project_snapshot_entities",
    "quat_wxyz_to_rotation_matrix",
    "reconstruct_entity_geometry_from_rgbd",
    "reconstruct_region_from_rgbd",
]
