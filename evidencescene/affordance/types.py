"""Core immutable datatypes, 6-DoF grasp frame helpers, and structured rejection tracker for affordances."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from typing import Any

import numpy as np

from evidencescene.spatial_relations import (
    ApproachClearanceVerdict,
    EntityGeometry3D,
    ReobservationHint,
    SupportingObservation,
)
from evidencescene.spatial_state import SceneCursor

from evidencescene.protocol.robot import ParallelJawPadCalibration
from evidencescene.protocol.types import GRASP_FRAME_CONVENTION, wire_fields


@dataclass
class PartContactSamples:
    """Query-local calibrated pad width and measured part/parent pixel intersections."""

    pad_calibration: ParallelJawPadCalibration
    parent_surface_masks: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class HollowRimGeometry3D:
    """Rim ring geometry with an explicitly sourced interior-floor claim.

    ``center_floor_z_m`` and ``depression_m`` are published ONLY when the interior floor was
    measured. A missing centre, a support-plane hypothesis or free space under the mouth
    never masquerades as a measured floor depth: the source names the case and the bound
    carries what observed free space alone can support.
    """

    center_xy_m: tuple[float, float]
    rim_radius_m: float
    rim_z_m: float
    center_floor_z_m: float | None
    depression_m: float | None
    wall_thickness_m: float
    is_hollow: bool
    center_floor_source: str = "unobserved"
    recess_depth_lower_bound_m: float | None = None
    assumed_floor_z_m: float | None = None


CENTER_FLOOR_SOURCES = (
    "measured_entity_interior",
    "measured_observed_core",
    "free_space_bound",
    "support_plane_hypothesis",
    "unobserved",
)


@dataclass(frozen=True)
class ProtrudingHandleGeometry3D:
    """Class-agnostic 3D protruding handle detected radially off an entity's core body."""

    core_center_xy_m: tuple[float, float]
    core_radius_m: float
    handle_center_xyz_m: tuple[float, float, float]
    handle_direction_xy: tuple[float, float]
    protrusion_length_m: float
    handle_width_m: float
    is_detected: bool


@dataclass(frozen=True)
class TaperedNeckGeometry3D:
    """Class-agnostic 3D verification of whether an entity tapers to a narrower top neck."""

    upper_width_m: float
    lower_width_m: float
    taper_ratio: float
    neck_z_m: float
    is_tapered: bool


@dataclass(frozen=True)
class PriorConsistencyVerdict:
    status: str  # "consistent" | "conflict" | "advisory_mismatch" | "no_prior"
    spec_id: str | None
    inferred_pose_state: str  # "upright" | "tipped" | "flat" | "unknown"
    conflicts: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_grasp_pose_4x4(
    origin_xyz: tuple[float, float, float],
    approach_axis_xyz: tuple[float, float, float] = (0.0, 0.0, -1.0),
    jaw_axis_xyz: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> tuple[tuple[float, float, float, float], ...]:
    """Build a right-handed 4x4 SE(3) grasp frame under ``plus_z_approach_plus_x_jaw``.

    Convention:
      - ``+Z`` column = unit approach axis pointing from pregrasp toward the target surface.
      - ``+X`` column = unit jaw-closing axis orthogonal to ``+Z``.
      - ``+Y`` column = ``Z x X`` (guarantees right-handed ``det(R) = +1``).
    """
    z_vec = np.asarray(approach_axis_xyz, dtype=np.float64).reshape(3)
    zn = float(np.linalg.norm(z_vec))
    z_ax = (z_vec / zn) if zn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    x_in = np.asarray(jaw_axis_xyz, dtype=np.float64).reshape(3)
    x_proj = x_in - float(np.dot(x_in, z_ax)) * z_ax
    xn = float(np.linalg.norm(x_proj))
    if xn <= 1e-6:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(fallback, z_ax))) > 0.95:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_proj = fallback - float(np.dot(fallback, z_ax)) * z_ax
        xn = max(1e-9, float(np.linalg.norm(x_proj)))
    x_ax = x_proj / xn
    y_ax = np.cross(z_ax, x_ax)
    yn = max(1e-9, float(np.linalg.norm(y_ax)))
    y_ax = y_ax / yn

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_ax
    T[:3, 1] = y_ax
    T[:3, 2] = z_ax
    T[:3, 3] = np.asarray(origin_xyz, dtype=np.float64).reshape(3)
    return tuple(tuple(round(float(v), 6) for v in row) for row in T)


def jaw_aperture_fields(span_m, minimum_m, preferred_m, limit_m):
    """Separate geometric span, fitting gate, preferred approach opening, and bounded suggestion."""
    suggested = min(float(preferred_m), float(limit_m)) if minimum_m <= limit_m else None
    return {"measured_contact_span_m": float(span_m), "required_jaw_width_m": float(minimum_m),
            "preferred_open_jaw_width_m": float(preferred_m), "suggested_open_jaw_width_m": suggested}


@dataclass(frozen=True)
class AffordanceProposal:
    affordance_type: str
    target_part: str
    approach_mode: str
    grasp_xyz_m: tuple[float, float, float]
    safe_top_reference_xyz_m: tuple[float, float, float]
    pregrasp_xyz_m: tuple[float, float, float]
    jaw_yaw_rad: float
    required_jaw_width_m: float
    clearance_m: float
    table_clearance_m: float
    score: float
    reason: str
    entity_center_xy_m: tuple[float, float] | None = None
    grasp_offset_from_center_xy_m: tuple[float, float] = (0.0, 0.0)
    grasp_mode: str = "body_top_down"
    approach_axis_xyz: tuple[float, float, float] = (0.0, 0.0, -1.0)
    jaw_axis_xyz: tuple[float, float, float] | None = None
    grasp_frame_convention: str = GRASP_FRAME_CONVENTION
    grasp_pose_4x4: tuple[tuple[float, float, float, float], ...] | None = None
    pregrasp_pose_4x4: tuple[tuple[float, float, float, float], ...] | None = None
    neighbor_clearance_decision: str = "unchecked"
    neighbor_clearance_m: float | None = None
    top_surface_z_m: float | None = None
    pinch_z_m: float | None = None
    grasp_depth_below_top_m: float | None = None
    base_contact_xy_m: tuple[float, float] | None = None
    standing_axis_xyz: tuple[float, float, float] | None = None
    parallax_corrected: bool = False
    reach_mode: str = "vertical_center"  # "vertical_center" | "vertical_proximal" | "tilted_approach"
    support_clearance_m: float | None = None
    wall_thickness_m: float | None = None
    rim_tangent_xyz: tuple[float, float, float] | None = None
    radial_inward_normal_xyz: tuple[float, float, float] | None = None

    approach_clearance: ApproachClearanceVerdict | None = None
    measured_contact_span_m: float | None = None
    preferred_open_jaw_width_m: float | None = None
    suggested_open_jaw_width_m: float | None = None
    candidate_id: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.jaw_yaw_rad)):
            raise ValueError("AffordanceProposal.jaw_yaw_rad must be finite")
        z_vec = np.asarray(self.approach_axis_xyz, dtype=np.float64).reshape(3)
        if not np.isfinite(z_vec).all():
            raise ValueError("AffordanceProposal.approach_axis_xyz must contain finite values")
        if self.jaw_axis_xyz is not None:
            j = np.asarray(self.jaw_axis_xyz, dtype=np.float64).reshape(3)
            if not np.isfinite(j).all():
                raise ValueError("AffordanceProposal.jaw_axis_xyz must contain finite values")
            jn = float(np.linalg.norm(j))
            if jn > 1e-6:
                j = j / jn
                object.__setattr__(self, "jaw_axis_xyz", (round(float(j[0]), 6), round(float(j[1]), 6), round(float(j[2]), 6)))
                return
        if self.grasp_pose_4x4 is not None:
            gp = self.grasp_pose_4x4
            j = np.array([float(gp[0][0]), float(gp[1][0]), float(gp[2][0])], dtype=np.float64)
            jn = float(np.linalg.norm(j))
            if np.isfinite(j).all() and jn > 1e-6:
                j = j / jn
                object.__setattr__(self, "jaw_axis_xyz", (round(float(j[0]), 6), round(float(j[1]), 6), round(float(j[2]), 6)))
                return
        zn = float(np.linalg.norm(z_vec))
        z_ax = (z_vec / zn) if zn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if self.approach_mode == "side_radial" and abs(float(z_ax[2])) < 0.2:
            x_in = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            x_in = np.array([float(np.cos(self.jaw_yaw_rad)), float(np.sin(self.jaw_yaw_rad)), 0.0], dtype=np.float64)
        x_proj = x_in - float(np.dot(x_in, z_ax)) * z_ax
        xn = float(np.linalg.norm(x_proj))
        if xn <= 1e-6:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(fallback, z_ax))) > 0.95:
                fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_proj = fallback - float(np.dot(fallback, z_ax)) * z_ax
            xn = max(1e-9, float(np.linalg.norm(x_proj)))
        x_ax = x_proj / xn
        object.__setattr__(self, "jaw_axis_xyz", (round(float(x_ax[0]), 6), round(float(x_ax[1]), 6), round(float(x_ax[2]), 6)))



def compute_contact_candidate_id(
    scene_cursor: SceneCursor | dict[str, Any],
    entity_id: str,
    candidate: AffordanceProposal | dict[str, Any],
) -> str:
    """Compute canonical deterministic SHA-256 ``candidate_id`` bound to ``scene_cursor`` & ``entity_id``."""
    cur_d = (
        {"scene_id": scene_cursor.scene_id, "epoch": int(scene_cursor.epoch), "revision": int(scene_cursor.revision)}
        if isinstance(scene_cursor, SceneCursor)
        else {
            "scene_id": str(scene_cursor["scene_id"]),
            "epoch": int(scene_cursor["epoch"]),
            "revision": int(scene_cursor["revision"]),
        }
    )
    if isinstance(candidate, dict):
        identity = [
            cur_d,
            str(entity_id),
            candidate["affordance_type"],
            candidate["target_part"],
            candidate["grasp_xyz_m"],
            candidate["pregrasp_xyz_m"],
            candidate["approach_mode"],
            candidate["grasp_pose_4x4"],
            candidate["pregrasp_pose_4x4"],
            candidate["jaw_yaw_rad"],
            candidate["required_jaw_width_m"],
        ]
    else:
        identity = [
            cur_d,
            str(entity_id),
            candidate.affordance_type,
            candidate.target_part,
            candidate.grasp_xyz_m,
            candidate.pregrasp_xyz_m,
            candidate.approach_mode,
            candidate.grasp_pose_4x4,
            candidate.pregrasp_pose_4x4,
            candidate.jaw_yaw_rad,
            candidate.required_jaw_width_m,
        ]
    return hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class AffordanceQueryVerdict:
    decision: str  # "ready" | "blocked" | "unknown" | "unavailable" | "insufficient_grasp_geometry" | "unreachable"
    entity_id: str
    contact_mode: str
    entity_geometry: EntityGeometry3D | None
    hollow_rim: HollowRimGeometry3D | None
    prior_consistency: PriorConsistencyVerdict
    proposals: tuple[AffordanceProposal, ...]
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
    protruding_handle: ProtrudingHandleGeometry3D | None = None
    tapered_neck: TaperedNeckGeometry3D | None = None
    ungraspable_exceeds_jaw_width: bool = False
    grasp_frame_convention: str = GRASP_FRAME_CONVENTION

    @property
    def best_proposal(self) -> AffordanceProposal | None:
        return self.proposals[0] if self.proposals else None

    def to_dict(self) -> dict[str, Any]:
        out = wire_fields(self)
        for candidate in out["proposals"]:
            key = candidate.get("candidate_id") or compute_contact_candidate_id(out["scene_cursor"], self.entity_id, candidate)
            candidate["candidate_id"] = key
            if candidate["approach_clearance"] is not None:
                candidate["approach_clearance"]["candidate_id"] = key
        out["best_proposal"] = out["proposals"][0] if self.proposals else None
        if self.proposals:
            out["approach_clearance"] = out["best_proposal"]["approach_clearance"]
        return out


@dataclass(frozen=True)
class PrismaticArticulationVerdict:
    decision: str  # "closed" | "partially_open" | "open" | "unknown" | "unavailable"
    fixture_id: str
    extension_m: float | None
    pull_normal_xy: tuple[float, float] | None
    front_face_xyz_m: tuple[float, float, float] | None
    pull_approach_xyz_m: tuple[float, float, float] | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        # `wire_fields` is asdict()-equivalent but recurses through each
        # child's own `to_dict()` instead of re-expanding it from field names.
        return wire_fields(self)


@dataclass(frozen=True)
class RevoluteArticulationVerdict:
    decision: str  # "closed" | "partially_open" | "open" | "unknown" | "unavailable"
    fixture_id: str
    opening_angle_rad: float | None
    hinge_xyz_m: tuple[float, float, float] | None
    panel_point_xyz_m: tuple[float, float, float] | None
    swing_approach_xyz_m: tuple[float, float, float] | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        # `wire_fields` is asdict()-equivalent but recurses through each
        # child's own `to_dict()` instead of re-expanding it from field names.
        return wire_fields(self)


@dataclass(frozen=True)
class PriorConsistentCandidate3D:
    """A tabletop 3D foreground cluster whose measured geometry matches a requested ObjectAffordanceSpec."""

    candidate_id: str
    camera_id: str
    pixel_uv: tuple[int, int]
    world_xyz_m: tuple[float, float, float]
    entity_geometry: EntityGeometry3D
    hollow_rim: HollowRimGeometry3D | None
    prior_consistency: PriorConsistencyVerdict
    reobservation_hint: ReobservationHint
    score: float



class GraspRejectionTracker:
    """Structured rejection-reason lattice tracking why candidate grasps were eliminated.

    Replaces ad-hoc boolean flags with explicit per-category counts so empty-proposal
    verdicts follow a single deterministic physical precedence order.
    """

    def __init__(self) -> None:
        self.jaw_width: int = 0
        self.reach_envelope: int = 0
        self.support_collision: int = 0
        self.neighbor_collision: int = 0
        self.approach_blocked: int = 0
        self.forbidden_part: int = 0

    def record(self, reason: str, count: int = 1) -> None:
        if count <= 0:
            return
        if hasattr(self, reason):
            setattr(self, reason, int(getattr(self, reason)) + int(count))

    def to_metrics(self) -> dict[str, int]:
        return {
            "rejected_jaw_width": int(self.jaw_width),
            "rejected_reach_envelope": int(self.reach_envelope),
            "rejected_support_collision": int(self.support_collision),
            "rejected_neighbor_collision": int(self.neighbor_collision),
            "rejected_approach_blocked": int(self.approach_blocked),
            "rejected_forbidden_part": int(self.forbidden_part),
        }
