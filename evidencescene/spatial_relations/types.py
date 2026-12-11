"""Core immutable verdict, geometry, region, receptacle, and lifecycle datatypes for spatial relations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.spatial_state import (
    ENTITY_FOV_STATUSES,
    ENTITY_LIFECYCLE_STATES,
    EntityLifecycleRecord,
    MeasuredAffordanceAnchor,
    ObservationFreshness,
    SceneCursor,
    SpatialSnapshot,
)

from evidencescene.protocol.types import wire_fields


@dataclass(frozen=True)
class SupportingObservation:
    camera_id: str
    observation_id: str
    sensor_clock_id: str
    observation_ns: int | None
    publication_ns: int | None
    revision: int
    epoch: int



@dataclass(frozen=True)
class AlternativeViewpoint:
    """One ranked alternative to a hint's primary recommendation.

    Ranked by ``reposition_distance_m``. ``viewpoint_xyz_m`` and ``look_at_xyz_m`` are both in
    ``frame`` (world by default), so a driver can turn the pair into a pose or an ROI request.
    ``serves`` names the missing-evidence entry this viewpoint observes, so a driver that cannot
    reach one face can still pick an alternative that observes another.
    EvidenceScene never certifies that a viewpoint is reachable or IK-feasible; the driver
    chooses among the alternatives it can actually reach.
    """

    camera_id: str | None
    camera_role: str | None
    viewpoint_xyz_m: tuple[float, float, float]
    reposition_distance_m: float
    look_at_xyz_m: tuple[float, float, float] | None = None
    frame: str = "world"
    serves: str | None = None


@dataclass(frozen=True)
class ReobservationHint:
    """Read-only observation suggestion; never triggers robot actuation.

    ``recommended_*`` carries the primary suggestion and ``alternatives`` the remaining ranked
    candidates, so a driver that cannot reach the primary one is not left without recourse. No
    candidate at all is the explicit pair ``recommended_viewpoint_xyz_m is None`` and
    ``alternatives == ()``; ``reason`` then says what is missing. The hint belongs to the
    verdict's cursor, so a driver that has advanced the scene must re-query rather than reuse it.
    """

    missing_evidence: tuple[str, ...]
    target_entity_id: str | None
    region_id: str | None
    recommended_camera_role: str | None
    recommended_camera_id: str | None
    recommended_viewpoint_xyz_m: tuple[float, float, float] | None
    reason: str
    unknown_cause: str | None = None
    camera_repositioning_supported: bool | None = None
    unobserved_centroid_xyz_m: tuple[float, float, float] | None = None
    alternatives: tuple[AlternativeViewpoint, ...] = ()



@dataclass(frozen=True)
class SpatialRelationVerdict:
    relation: str
    decision: str  # "yes" | "no" | "unknown" | "unavailable"
    entity_id: str
    related_id: str
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    supersedes_revision: int | None = None

    def to_dict(self) -> dict[str, Any]:
        # `wire_fields` is asdict()-equivalent but recurses through each
        # child's own `to_dict()` instead of re-expanding it from field names.
        return wire_fields(self)



@dataclass(frozen=True)
class SurfaceContinuityVerdict:
    entity_id: str
    status: str  # "stationary" | "vacated" | "occluded" | "changed" | "unknown" | "unavailable"
    camera_id: str | None
    pixel_uv: tuple[int, int] | None
    world_xyz_m: tuple[float, float, float] | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None

    def to_dict(self) -> dict[str, Any]:
        # `wire_fields` is asdict()-equivalent but recurses through each
        # child's own `to_dict()` instead of re-expanding it from field names.
        return wire_fields(self)



@dataclass(frozen=True)
class RegionClearanceVerdict:
    ok: bool
    decision: str  # "yes" | "unknown" | "unavailable"
    region_id: str
    point_xyz_m: tuple[float, float, float] | None
    certifying_camera_id: str | None
    pixel_uv: tuple[int, int] | None
    clearance_m: float | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        # `wire_fields` is asdict()-equivalent but recurses through each
        # child's own `to_dict()` instead of re-expanding it from field names.
        return wire_fields(self)



@dataclass(frozen=True)
class ApproachClearanceVerdict:
    decision: str  # "clear" | "blocked" | "unknown" | "unavailable"
    start_xyz_m: tuple[float, float, float]
    target_xyz_m: tuple[float, float, float]
    requested_distance_m: float
    max_safe_distance_m: float
    first_obstacle_xyz_m: tuple[float, float, float] | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False
    unknown_cause: str | None = None
    camera_repositioning_supported: bool = False

    def to_dict(self) -> dict[str, Any]:
        # `wire_fields` is asdict()-equivalent but recurses through each
        # child's own `to_dict()` instead of re-expanding it from field names.
        return wire_fields(self)



@dataclass(frozen=True)
class EntityGeometry3D:
    """Multi-view fused 3D surface geometry of a single tabletop/workspace entity."""

    entity_id: str
    support_plane_z_m: float
    base_z_m: float
    top_z_m: float
    height_m: float
    bounds_xyz_m: tuple[float, float, float, float, float, float]  # x0, x1, y0, y1, z0, z1
    extents_xyz_m: tuple[float, float, float]  # dx, dy, dz
    centroid_xyz_m: tuple[float, float, float]
    top_centroid_xyz_m: tuple[float, float, float]
    minor_width_m: float
    major_length_m: float
    principal_axis_yaw_rad: float
    area_cm2: float
    point_count: int
    raw_seed_xyz_m: tuple[float, float, float]
    base_contact_xy_m: tuple[float, float] | None = None
    standing_axis_xyz: tuple[float, float, float] | None = None
    parallax_corrected: bool = False



def _shaft_xy_at_z(geom: EntityGeometry3D, z_m: float) -> tuple[float, float] | None:
    """Evaluate the fitted 3D standing-shaft centerline XY at height ``z_m``."""
    if geom.base_contact_xy_m is None or geom.standing_axis_xyz is None:
        return None
    ax, ay, az = geom.standing_axis_xyz
    if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)) or abs(az) < 0.25:
        return None
    dz = max(0.0, float(z_m) - float(geom.support_plane_z_m))
    return (
        float(geom.base_contact_xy_m[0] + dz * (ax / az)),
        float(geom.base_contact_xy_m[1] + dz * (ay / az)),
    )



@dataclass(frozen=True)
class GraspGeometryVerdict:
    """Revisioned, collision- and clearance-checked 3D grasp geometry verdict."""

    decision: str  # "ready" | "blocked" | "unknown" | "unavailable" | "unreachable"
    entity_id: str
    entity_geometry: EntityGeometry3D | None
    grasp_xyz_m: tuple[float, float, float] | None
    safe_top_reference_xyz_m: tuple[float, float, float] | None
    pregrasp_xyz_m: tuple[float, float, float] | None
    grasp_yaw_rad: float | None
    table_clearance_m: float | None
    jaw_clearance_m: float | None
    refinement_shift_m: float | None
    approach_clearance: ApproachClearanceVerdict | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False
    top_surface_z_m: float | None = None
    pinch_z_m: float | None = None
    grasp_depth_below_top_m: float | None = None
    base_contact_xy_m: tuple[float, float] | None = None
    standing_axis_xyz: tuple[float, float, float] | None = None
    parallax_corrected: bool = False
    reach_mode: str = "vertical_center"
    support_clearance_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        # `wire_fields` is asdict()-equivalent but recurses through each
        # child's own `to_dict()` instead of re-expanding it from field names.
        return wire_fields(self)



@dataclass(frozen=True)
class WorkspaceRegion3D:
    """Reconstructed or declared 3D spatial region (concave container or flat support surface)."""

    region_id: str
    mode: str  # "concave_container" | "support_surface"
    support_plane_z_m: float
    floor_z_m: float
    rim_z_m: float
    outer_bounds_xy_m: tuple[float, float, float, float]  # x0, x1, y0, y1
    interior_bounds_xy_m: tuple[float, float, float, float]  # x0, x1, y0, y1
    center_xy_m: tuple[float, float]
    source_observation: SupportingObservation



def _is_auto_rim_mode(raw_mode: str | None) -> bool:
    """Return True when receptacle mode should infer concave container vs flat surface from 3D rim height."""
    return str(raw_mode or "").strip().lower() in ("tray", "auto")


def _normalize_receptacle_modes(raw_mode: str | None) -> tuple[str, str]:
    """Normalize receptacle/region mode aliases into ``(receptacle_mode, workspace_region_mode)``."""
    m = str(raw_mode or "surface").strip().lower()
    if m in ("container", "concave_container", "bin", "box", "basket", "drawer", "sink", "bowl", "tray_concave"):
        return ("container", "concave_container")
    return ("surface", "support_surface")



@dataclass(frozen=True)
class ReceptacleModel3D:
    """First-class persistent 3D container or surface receptacle model stored in MVCC SceneStore."""

    receptacle_id: str
    mode: str  # "container" | "surface"
    outer_bounds_xy_m: tuple[float, float, float, float]
    interior_bounds_xy_m: tuple[float, float, float, float]
    center_xy_m: tuple[float, float]
    wall_thickness_m: float
    floor_z_m: float
    rim_z_m: float
    support_plane_z_m: float
    cavity_height_m: float
    open_top: bool = True
    baseline_cursor: SceneCursor | None = None
    source_entity_id: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    outer_polygon_xy_m: tuple[tuple[float, float], ...] | None = None
    interior_polygon_xy_m: tuple[tuple[float, float], ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



@dataclass
class RegionInteriorMemory3D:
    """MVCC-scoped persistent multi-view interior cavity memory for a registered ReceptacleModel3D."""

    region_id: str
    interior_bounds_xy_m: tuple[float, float, float, float]
    floor_z_m: float
    rim_z_m: float
    pitch_m: float
    zmax_grid: np.ndarray
    obs_mask: np.ndarray
    views: dict[str, CalibratedCameraObservation]
    observation_cursor: SceneCursor
    observation_ns: int | None = None
    max_age_revisions: int | None = None
    interior_entity_ids: tuple[str, ...] = ()
    merged_voxel_count: int = 0



@dataclass(frozen=True)
class DropSlot3D:
    """Collision-free, wall-cleared interior placement slot inside a ReceptacleModel3D."""

    slot_index: int
    drop_xyz_m: tuple[float, float, float]
    release_z_m: float
    wall_margin_m: float
    clearance_m: float
    visibility: str  # "visible" | "unknown"
    score: float
    certifying_camera_id: str | None = None
    is_stacked: bool = False
    placement_mode: str = "floor"  # "floor" | "stable_stack"
    support_surface_z_m: float = 0.0
    slot_tier: str = "bare_surface"  # "bare_surface" | "tight_bare_fallback" | "stacked_fallback"
    recommended_yaw_rad: float | None = None
    footprint_wall_clearance_m: float | None = None

    def __post_init__(self) -> None:
        if self.support_surface_z_m is None:
            object.__setattr__(self, "support_surface_z_m", round(float(self.drop_xyz_m[2]) - 0.015, 5))
        else:
            object.__setattr__(self, "support_surface_z_m", float(self.support_surface_z_m))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



@dataclass(frozen=True)
class DropSlotProposalVerdict:
    """Ranked interior placement slots verdict for a registered receptacle or region."""

    decision: str  # "ok" | "full" | "unreachable" | "occluded_unknown" | "unknown_region"
    region_id: str
    slots: tuple[DropSlot3D, ...]
    visible_cavity_fraction: float
    receptacle: ReceptacleModel3D | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    @property
    def best_slot(self) -> DropSlot3D | None:
        return self.slots[0] if self.slots else None

    def to_dict(self) -> dict[str, Any]:
        out = wire_fields(self)
        out["best_slot"] = asdict(self.slots[0]) if self.slots else None
        return out



@dataclass(frozen=True)
class RelocationVerificationVerdict:
    """Whole-cavity volumetric relocation verification verdict with fail-closed occlusion handling."""

    decision: str  # "verified" | "not_present" | "occluded_unknown" | "unknown" | "unavailable"
    entity_id: str
    region_id: str | None
    added_volume_cm3: float
    visible_cavity_fraction: float
    matched_entity_id: str | None
    matched_centroid_xyz_m: tuple[float, float, float] | None
    cross_id_associated: bool
    before_cursor: SceneCursor | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        # `wire_fields` is asdict()-equivalent but recurses through each
        # child's own `to_dict()` instead of re-expanding it from field names.
        return wire_fields(self)



@dataclass(frozen=True)
class ReceptacleStabilityVerdict:
    """Pre-release receptacle/entity occlusion vs genuine rigid-displacement verification verdict."""

    decision: str  # "stable" | "displaced" | "occluded" | "unavailable"
    region_id: str | None
    entity_id: str | None
    displacement_xyz_m: tuple[float, float, float] | None
    displacement_norm_m: float | None
    visible_envelope_fraction: float
    robot_occluded_fraction: float
    extent_consistency_xy: tuple[float, float] | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        # `wire_fields` is asdict()-equivalent but recurses through each
        # child's own `to_dict()` instead of re-expanding it from field names.
        return wire_fields(self)



@dataclass(frozen=True)
class SurfaceCluster3D:
    cluster_id: str
    world_centroid_m: tuple[float, float, float]
    world_bounds_m: tuple[float, float, float, float, float, float]  # x0, x1, y0, y1, z0, z1
    pixel_bbox: tuple[int, int, int, int] | None  # x0, y0, x1, y1 when from a single image
    area_cm2: float
    point_count: int
    mean_lab: tuple[float, float, float]
    lab_hist: tuple[float, ...]
    source_camera: str
    source_observation_id: str



@dataclass(frozen=True)
class BoundEntitySurface:
    entity_id: str
    camera_id: str
    calibration_id: str
    pixel_uv: tuple[int, int]
    world_xyz_m: tuple[float, float, float]
    patch_rgb: np.ndarray
    patch_depth_m: np.ndarray
    patch_radius: int
    mean_lab: tuple[float, float, float]
    lab_hist: tuple[float, ...]
    cluster: SurfaceCluster3D | None
    source_observation: SupportingObservation
    has_rgb: bool = True



@dataclass(frozen=True)
class ProjectedPoint2D:
    """Pure geometric 2D projection of a 3D entity, affordance anchor, or external query point."""

    point_id: str
    kind: str  # "entity" | "affordance" | "query_point"
    world_xyz_m: tuple[float, float, float]
    pixel_uv: tuple[float, float] | None
    in_frustum: bool
    camera_depth_m: float | None
    measured_depth_m: float | None
    occlusion_status: str  # "visible_surface" | "free_space" | "occluded" | "masked" | "out_of_frustum" | "unknown"
    entity_id: str | None = None
    lifecycle_state: str | None = None
    affordance_kind: str | None = None
    age_revisions: int | None = None
    last_verified_cursor: SceneCursor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": self.point_id,
            "kind": self.kind,
            "world_xyz_m": list(self.world_xyz_m),
            "pixel_uv": list(self.pixel_uv) if self.pixel_uv is not None else None,
            "in_frustum": bool(self.in_frustum),
            "camera_depth_m": float(self.camera_depth_m) if self.camera_depth_m is not None else None,
            "measured_depth_m": float(self.measured_depth_m) if self.measured_depth_m is not None else None,
            "occlusion_status": self.occlusion_status,
            "entity_id": self.entity_id,
            "lifecycle_state": self.lifecycle_state,
            "affordance_kind": self.affordance_kind,
            "age_revisions": self.age_revisions,
            "last_verified_cursor": asdict(self.last_verified_cursor) if self.last_verified_cursor is not None else None,
            "metadata": dict(self.metadata),
        }



@dataclass(frozen=True)
class ActiveEntitiesProjection:
    """Structured pure-geometry 2D projection bundle for a calibrated camera (zero rendering)."""

    camera_id: str
    observation_id: str
    image_width: int
    image_height: int
    scene_cursor: SceneCursor
    entities: tuple[ProjectedPoint2D, ...]
    affordances: tuple[ProjectedPoint2D, ...]
    query_points: tuple[ProjectedPoint2D, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "observation_id": self.observation_id,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "scene_cursor": asdict(self.scene_cursor),
            "entities": [item.to_dict() for item in self.entities],
            "affordances": [item.to_dict() for item in self.affordances],
            "query_points": [item.to_dict() for item in self.query_points],
        }



@dataclass(frozen=True)
class LocalROIChangeVerdict:
    """Evidence-gated micro-change verdict for a small 3D-ROI sphere across two revisions."""

    decision: str  # "changed" | "unchanged" | "unknown" | "unavailable"
    roi_center_xyz_m: tuple[float, float, float]
    radius_m: float
    before_cursor: SceneCursor
    after_cursor: SceneCursor
    before_visibility: str  # "visible" | "occluded" | "out_of_fov" | "masked" | "unknown"
    after_visibility: str  # "visible" | "occluded" | "out_of_fov" | "masked" | "unknown"
    depth_delta_m: float | None
    appearance_delta: float | None
    normal_delta_deg: float | None
    corroborating_cameras: tuple[str, ...]
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = wire_fields(self)
        # ONE canonical envelope key at every depth.
        if "scene_cursor" in d:
            d["cursor"] = d.pop("scene_cursor")
        if "decision" in d:
            d["status"] = d.pop("decision")
        return d




@dataclass
class FreshnessAudit:
    total_checks: int = 0
    fresh_checks: int = 0
    stale_checks: int = 0
    uncomparable_clock_checks: int = 0
    invalid_time_checks: int = 0

    def record(self, result: ObservationFreshness) -> None:
        self.total_checks += 1
        if result.status == "fresh":
            self.fresh_checks += 1
        elif result.status == "stale":
            self.stale_checks += 1
        elif result.reason == "different_clock_domains":
            self.uncomparable_clock_checks += 1
        else:
            self.invalid_time_checks += 1

    @property
    def out_of_window_count(self) -> int:
        return self.stale_checks + self.uncomparable_clock_checks + self.invalid_time_checks

    def to_dict(self) -> dict[str, int]:
        return {
            "total_checks": self.total_checks,
            "fresh_checks": self.fresh_checks,
            "stale_checks": self.stale_checks,
            "uncomparable_clock_checks": self.uncomparable_clock_checks,
            "invalid_time_checks": self.invalid_time_checks,
            "out_of_window_count": self.out_of_window_count,
        }



@dataclass(frozen=True)
class _PublishedRevisionRecord:
    cursor: SceneCursor
    snapshot: SpatialSnapshot
    views: dict[str, CalibratedCameraObservation]
    depth_mm: dict[str, np.ndarray]
    publication_ns: dict[str, int]
    supporting: dict[str, SupportingObservation]
    reference_poses_xyz_m: dict[str, tuple[float, float, float]]
    station_xyyaw: tuple[float, float, float] | None = None
    updated_cameras: tuple[str, ...] = ()
    camera_stations: dict[str, tuple[float, float, float] | None] = field(default_factory=dict)
    verified_depth: dict[str, VerifiedDepthBuffer] = field(default_factory=dict)

    def depth_for_query(self, cam_id: str) -> VerifiedDepthBuffer | np.ndarray:
        vbuf = self.verified_depth.get(cam_id)
        raw = self.depth_mm[cam_id]
        if vbuf is not None and raw is vbuf.pixels:
            return vbuf
        return raw

