"""Evidence-grounded 3D structural affordances and extensible object knowledge.

Bridges raw 3D geometry (:mod:`evidencescene.spatial_relations`) and high-level
orchestrator intent without hardcoding benchmark/task rules:

- **Extensible declarative object priors** (:class:`ObjectAffordanceSpec`,
  :class:`ObjectKnowledgeRegistry`): ships with universal physical archetypes
  (prisms, cylinders, tapered bottles, hollow vessels, handled vessels, planar
  supports, concave/compartmented receptacles, prismatic drawers, hinged doors)
  and supports runtime registration of open-vocabulary specs (e.g., authored by
  an operator or synthesized on-the-fly by a VLM).
- **Geometry-vs-prior consistency** (:class:`PriorConsistencyVerdict`): compares
  measured 3D dimensions and hollowness against claimed object priors to flag
  physical contradictions (such as a tall bottle mislabeled as a short can)
  before actuation, and infers upright vs. tipped functional pose state.
- **3D structural affordance synthesis** (:class:`AffordanceAnalyzer`):
  - Hollow-vessel rim detection & radial rim-wall grasp synthesis (straddling a
    bowl's thin wall instead of plunging into its hollow center).
  - Body / neck / top-centered grasps with table, lateral-jaw, and vertical
    approach-corridor certification.
  - Canonical directional sub-regions (``front``, ``back``, ``left``, ``right``,
    ``center``) derived from observer-to-region geometry for compartmented
    containers and fixtures.
  - Prismatic articulation state tracking (``extension_m``, ``closed`` /
    ``partially_open`` / ``open``) and front-normal pull/push affordance axes.

Every query is pinned to a :class:`SceneCursor`, enforces acquisition freshness
and registered depth verification, and emits read-only :class:`ReobservationHint`
suggestions when required functional parts are occluded or contradictory.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.spatial_relations import (
    ApproachClearanceVerdict,
    CalibratedCameraObservation,
    EntityGeometry3D,
    RegionClearanceVerdict,
    ReobservationHint,
    SpatialRelationEvaluator,
    SupportingObservation,
    WorkspaceRegion3D,
    estimate_support_plane_z,
    reconstruct_entity_geometry_from_rgbd,
)
from evidencescene.spatial_state import SceneCursor


@dataclass(frozen=True)
class AffordanceSpec:
    """Declarative specification for one physical interaction mode on an object archetype."""

    affordance_type: str  # "grasp_body" | "grasp_rim" | "grasp_neck" | "grasp_handle" | "place_inside" | "place_on" | "pull_open" | "push_close"
    target_part: str  # "body" | "rim" | "neck" | "handle" | "interior" | "top_surface" | "front_face"
    approach_mode: str = "top_down"  # "top_down" | "radial_rim" | "front_normal"
    preferred_grasp_depth_m: float = 0.018
    required_parts: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AffordanceSpec:
        return cls(
            affordance_type=str(data["affordance_type"]),
            target_part=str(data["target_part"]),
            approach_mode=str(data.get("approach_mode", "top_down")),
            preferred_grasp_depth_m=float(data.get("preferred_grasp_depth_m", 0.018)),
            required_parts=tuple(str(p) for p in data.get("required_parts", ())),
        )


@dataclass(frozen=True)
class ObjectAffordanceSpec:
    """Extensible, JSON-serializable structural prior and affordance schema for an object class."""

    spec_id: str
    archetype: str
    aliases: tuple[str, ...] = ()
    height_range_m: tuple[float, float] | None = None
    minor_width_range_m: tuple[float, float] | None = None
    major_length_range_m: tuple[float, float] | None = None
    is_hollow: bool = False
    has_handle: bool = False
    is_articulated: bool = False
    articulation_axis: str | None = None  # "prismatic_front_normal" | "revolute_hinge"
    affordances: tuple[AffordanceSpec, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObjectAffordanceSpec:
        def _rng(key: str) -> tuple[float, float] | None:
            v = data.get(key)
            if v is None:
                return None
            if len(v) != 2:
                raise ValueError(f"{key} must be a 2-element [min_m, max_m] sequence")
            lo, hi = float(v[0]), float(v[1])
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid range for {key}: {(lo, hi)}")
            return (lo, hi)

        return cls(
            spec_id=str(data["spec_id"]),
            archetype=str(data.get("archetype", data["spec_id"])),
            aliases=tuple(str(a).strip().lower() for a in data.get("aliases", ()) if str(a).strip()),
            height_range_m=_rng("height_range_m"),
            minor_width_range_m=_rng("minor_width_range_m"),
            major_length_range_m=_rng("major_length_range_m"),
            is_hollow=bool(data.get("is_hollow", False)),
            has_handle=bool(data.get("has_handle", False)),
            is_articulated=bool(data.get("is_articulated", False)),
            articulation_axis=str(data["articulation_axis"]) if data.get("articulation_axis") is not None else None,
            affordances=tuple(AffordanceSpec.from_dict(a) for a in data.get("affordances", ())),
        )


def _builtin_archetype_specs() -> tuple[ObjectAffordanceSpec, ...]:
    """Universal everyday physical geometry archetypes (zero benchmark/task hardcoding)."""
    return (
        ObjectAffordanceSpec(
            spec_id="flat_box",
            archetype="solid_prism",
            aliases=("box", "butter", "cream cheese", "pudding", "book", "carton_flat", "brick"),
            height_range_m=(0.015, 0.075),
            minor_width_range_m=(0.025, 0.110),
            major_length_range_m=(0.045, 0.220),
            affordances=(
                AffordanceSpec("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.016),
            ),
        ),
        ObjectAffordanceSpec(
            spec_id="tall_carton",
            archetype="solid_prism",
            aliases=("milk", "juice", "carton", "tall_box"),
            height_range_m=(0.110, 0.240),
            minor_width_range_m=(0.040, 0.095),
            major_length_range_m=(0.040, 0.110),
            affordances=(
                AffordanceSpec("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.022),
            ),
        ),
        ObjectAffordanceSpec(
            spec_id="cylindrical_can",
            archetype="solid_cylinder",
            aliases=("can", "soup", "sauce_can", "tomato sauce", "jar", "tin"),
            height_range_m=(0.055, 0.125),
            minor_width_range_m=(0.045, 0.105),
            major_length_range_m=(0.045, 0.105),
            affordances=(
                AffordanceSpec("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.020),
            ),
        ),
        ObjectAffordanceSpec(
            spec_id="tapered_bottle",
            archetype="tapered_bottle",
            aliases=("bottle", "ketchup", "bbq", "dressing", "wine", "flask"),
            height_range_m=(0.125, 0.300),
            minor_width_range_m=(0.025, 0.095),
            major_length_range_m=(0.030, 0.110),
            affordances=(
                AffordanceSpec("grasp_neck", "neck", "top_down", preferred_grasp_depth_m=0.024),
                AffordanceSpec("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.040),
            ),
        ),
        ObjectAffordanceSpec(
            spec_id="open_bowl",
            archetype="hollow_vessel",
            aliases=("bowl", "ramekin", "dish_deep"),
            height_range_m=(0.030, 0.110),
            minor_width_range_m=(0.075, 0.220),
            major_length_range_m=(0.075, 0.220),
            is_hollow=True,
            affordances=(
                AffordanceSpec("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.015, required_parts=("rim",)),
                AffordanceSpec("place_inside", "interior", "top_down"),
            ),
        ),
        ObjectAffordanceSpec(
            spec_id="handled_mug",
            archetype="handled_vessel",
            aliases=("mug", "cup", "teacup", "pitcher"),
            height_range_m=(0.065, 0.160),
            minor_width_range_m=(0.055, 0.120),
            major_length_range_m=(0.065, 0.150),
            is_hollow=True,
            has_handle=True,
            affordances=(
                AffordanceSpec("grasp_rim", "rim", "radial_rim", preferred_grasp_depth_m=0.018, required_parts=("rim",)),
                AffordanceSpec("grasp_handle", "handle", "front_normal", preferred_grasp_depth_m=0.015, required_parts=("handle",)),
                AffordanceSpec("grasp_body", "body", "top_down", preferred_grasp_depth_m=0.022),
            ),
        ),
        ObjectAffordanceSpec(
            spec_id="planar_plate",
            archetype="planar_support",
            aliases=("plate", "tray", "platter", "cutting board", "stove"),
            height_range_m=(0.005, 0.045),
            minor_width_range_m=(0.120, 0.360),
            major_length_range_m=(0.120, 0.360),
            affordances=(
                AffordanceSpec("place_on", "top_surface", "top_down"),
            ),
        ),
        ObjectAffordanceSpec(
            spec_id="open_basket",
            archetype="concave_receptacle",
            aliases=("basket", "bin", "crate", "tote", "sink"),
            height_range_m=(0.080, 0.260),
            minor_width_range_m=(0.140, 0.450),
            major_length_range_m=(0.140, 0.450),
            is_hollow=True,
            affordances=(
                AffordanceSpec("place_inside", "interior", "top_down"),
            ),
        ),
        ObjectAffordanceSpec(
            spec_id="compartmented_caddy",
            archetype="compartmented_receptacle",
            aliases=("caddy", "organizer", "rack", "compartment"),
            height_range_m=(0.060, 0.240),
            minor_width_range_m=(0.120, 0.400),
            major_length_range_m=(0.120, 0.400),
            is_hollow=True,
            affordances=(
                AffordanceSpec("place_inside", "interior", "top_down"),
            ),
        ),
        ObjectAffordanceSpec(
            spec_id="prismatic_drawer",
            archetype="articulated_prismatic",
            aliases=("drawer", "sliding_tray"),
            is_articulated=True,
            has_handle=True,
            articulation_axis="prismatic_front_normal",
            affordances=(
                AffordanceSpec("pull_open", "front_face", "front_normal", required_parts=("front_face",)),
                AffordanceSpec("push_close", "front_face", "front_normal", required_parts=("front_face",)),
                AffordanceSpec("place_inside", "interior", "top_down"),
            ),
        ),
    )


class ObjectKnowledgeRegistry:
    """Extensible registry mapping open-vocabulary labels or spec IDs to structural priors."""

    def __init__(self, *, load_builtins: bool = True) -> None:
        self._specs: dict[str, ObjectAffordanceSpec] = {}
        if load_builtins:
            for spec in _builtin_archetype_specs():
                self.register(spec)

    def register(self, spec: ObjectAffordanceSpec) -> None:
        self._specs[spec.spec_id.strip().lower()] = spec

    def register_from_dict(self, payload: Mapping[str, Any]) -> ObjectAffordanceSpec:
        spec = ObjectAffordanceSpec.from_dict(payload)
        self.register(spec)
        return spec

    def list_specs(self) -> list[str]:
        return sorted(self._specs.keys())

    def get(self, spec_id: str) -> ObjectAffordanceSpec | None:
        return self._specs.get(spec_id.strip().lower())

    def resolve(self, label_or_spec_id: str | None) -> ObjectAffordanceSpec | None:
        """Resolve an exact ``spec_id`` or longest matching generic alias phrase; returns None if unknown."""
        if not label_or_spec_id:
            return None
        norm = re.sub(r"[^a-z0-9]+", " ", label_or_spec_id.strip().lower()).strip()
        if not norm:
            return None
        if norm in self._specs:
            return self._specs[norm]
        # Prefer longest exact phrase match among aliases (e.g. "tomato sauce" before "sauce")
        best_spec: ObjectAffordanceSpec | None = None
        best_len = 0
        padded = f" {norm} "
        for spec in self._specs.values():
            for alias in spec.aliases:
                al_norm = re.sub(r"[^a-z0-9]+", " ", alias.lower()).strip()
                if al_norm and f" {al_norm} " in padded and len(al_norm) > best_len:
                    best_len = len(al_norm)
                    best_spec = spec
        return best_spec


@dataclass(frozen=True)
class HollowRimGeometry3D:
    center_xy_m: tuple[float, float]
    rim_radius_m: float
    rim_z_m: float
    center_floor_z_m: float
    depression_m: float
    wall_thickness_m: float
    is_hollow: bool


@dataclass(frozen=True)
class PriorConsistencyVerdict:
    status: str  # "consistent" | "conflict" | "no_prior"
    spec_id: str | None
    inferred_pose_state: str  # "upright" | "tipped" | "flat" | "unknown"
    conflicts: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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


@dataclass(frozen=True)
class AffordanceQueryVerdict:
    decision: str  # "ready" | "blocked" | "unknown" | "unavailable"
    entity_id: str
    intent: str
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

    @property
    def best_proposal(self) -> AffordanceProposal | None:
        return self.proposals[0] if self.proposals else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        return asdict(self)


def detect_hollow_rim_geometry(
    zmax: np.ndarray,
    entity_mask: np.ndarray,
    *,
    gx0: float,
    gy0: float,
    pitch_m: float,
    support_plane_z_m: float,
) -> HollowRimGeometry3D | None:
    """Detect whether a 3D foreground cluster is a hollow vessel and extract its 3D rim ring."""
    ixs, iys = np.where(entity_mask)
    if len(ixs) < 25:
        return None
    wx = gx0 + (ixs + 0.5) * pitch_m
    wy = gy0 + (iys + 0.5) * pitch_m
    zs = zmax[ixs, iys]
    cx = 0.5 * (float(wx.min()) + float(wx.max()))
    cy = 0.5 * (float(wy.min()) + float(wy.max()))
    rs = np.hypot(wx - cx, wy - cy)
    r_max = float(np.percentile(rs, 95))
    if r_max < 0.030:
        return None

    perim = rs >= 0.58 * r_max
    inner = rs <= 0.38 * r_max
    rim_z = float(np.percentile(zs[perim], 80)) if perim.any() else float(np.percentile(zs, 85))
    if inner.sum() >= 6:
        center_z = float(np.percentile(zs[inner], 50))
    else:
        # Interior cells completely below support_z + 0.008 (empty hollow hole!)
        center_z = support_plane_z_m
    depression = max(0.0, rim_z - center_z)
    # Also check ring radius from high rim cells
    rim_band = zs >= (rim_z - 0.015)
    rim_r = float(np.median(rs[rim_band])) if rim_band.any() else 0.85 * r_max
    # Estimate wall thickness from radial spread of the rim band
    if int(rim_band.sum()) >= 8:
        wall_t = float(np.clip(np.percentile(rs[rim_band], 90) - np.percentile(rs[rim_band], 10), 0.006, 0.030))
    else:
        wall_t = 0.012
    is_hollow = depression >= 0.014 and r_max >= 0.042
    return HollowRimGeometry3D(
        center_xy_m=(cx, cy),
        rim_radius_m=rim_r,
        rim_z_m=rim_z,
        center_floor_z_m=center_z,
        depression_m=depression,
        wall_thickness_m=wall_t,
        is_hollow=is_hollow,
    )


def check_prior_consistency(
    geom: EntityGeometry3D,
    spec: ObjectAffordanceSpec | None,
    *,
    hollow_rim: HollowRimGeometry3D | None = None,
    tolerance_m: float = 0.018,
) -> PriorConsistencyVerdict:
    """Check whether measured 3D geometry is physically consistent with a claimed ObjectAffordanceSpec."""
    if spec is None:
        pose_state = "flat" if geom.height_m < 0.045 else "upright"
        return PriorConsistencyVerdict(
            status="no_prior",
            spec_id=None,
            inferred_pose_state=pose_state,
            metrics={"height_m": geom.height_m, "minor_width_m": geom.minor_width_m, "major_length_m": geom.major_length_m},
        )

    conflicts: list[str] = []
    pose_state = "upright"

    # Check if the object might be tipped on its side (height matches width range, major length matches height range!)
    tipped_match = False
    if spec.height_range_m is not None and spec.minor_width_range_m is not None:
        h_lo, h_hi = spec.height_range_m
        w_lo, w_hi = spec.minor_width_range_m
        if (w_lo - tolerance_m <= geom.height_m <= w_hi + tolerance_m) and (
            h_lo - tolerance_m <= geom.major_length_m <= h_hi + tolerance_m
        ):
            tipped_match = True

    if spec.height_range_m is not None:
        h_lo, h_hi = spec.height_range_m
        if geom.height_m < h_lo - tolerance_m:
            if tipped_match:
                pose_state = "tipped"
            else:
                conflicts.append(f"height_{geom.height_m:.3f}m_below_prior_min_{h_lo:.3f}m")
        elif geom.height_m > h_hi + tolerance_m:
            conflicts.append(f"height_{geom.height_m:.3f}m_above_prior_max_{h_hi:.3f}m")

    if spec.minor_width_range_m is not None and not tipped_match:
        w_lo, w_hi = spec.minor_width_range_m
        if geom.minor_width_m < w_lo - tolerance_m:
            conflicts.append(f"minor_width_{geom.minor_width_m:.3f}m_below_prior_min_{w_lo:.3f}m")
        elif geom.minor_width_m > w_hi + tolerance_m:
            conflicts.append(f"minor_width_{geom.minor_width_m:.3f}m_above_prior_max_{w_hi:.3f}m")

    if spec.major_length_range_m is not None and not tipped_match:
        l_lo, l_hi = spec.major_length_range_m
        if geom.major_length_m < l_lo - tolerance_m:
            conflicts.append(f"major_length_{geom.major_length_m:.3f}m_below_prior_min_{l_lo:.3f}m")
        elif geom.major_length_m > l_hi + tolerance_m:
            conflicts.append(f"major_length_{geom.major_length_m:.3f}m_above_prior_max_{l_hi:.3f}m")

    if pose_state == "upright" and geom.height_m < 0.045:
        pose_state = "flat"

    status = "conflict" if conflicts else "consistent"
    return PriorConsistencyVerdict(
        status=status,
        spec_id=spec.spec_id,
        inferred_pose_state=pose_state,
        conflicts=tuple(conflicts),
        metrics={
            "measured_height_m": geom.height_m,
            "measured_minor_width_m": geom.minor_width_m,
            "measured_major_length_m": geom.major_length_m,
            "prior_height_range_m": spec.height_range_m,
            "prior_minor_width_range_m": spec.minor_width_range_m,
            "detected_hollow": hollow_rim.is_hollow if hollow_rim else False,
        },
    )


class AffordanceAnalyzer:
    """Evidence-grounded 3D affordance, sub-region, and articulation query layer over SpatialRelationEvaluator."""

    def __init__(
        self,
        evaluator: SpatialRelationEvaluator,
        *,
        registry: ObjectKnowledgeRegistry | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.registry = registry if registry is not None else ObjectKnowledgeRegistry()
        self._prismatic_baselines: dict[str, tuple[tuple[float, float, float], tuple[float, float], int, str]] = {}

    def register_prior(self, spec: ObjectAffordanceSpec) -> None:
        """Register or override an ObjectAffordanceSpec at runtime."""
        self.registry.register(spec)

    def register_prior_from_dict(self, payload: Mapping[str, Any]) -> ObjectAffordanceSpec:
        """Register an open-vocabulary ObjectAffordanceSpec from a JSON/dict payload."""
        return self.registry.register_from_dict(payload)

    def resolve_directional_subregion(
        self,
        region_id: str,
        direction: str,
        *,
        observer_camera_id: str | None = None,
        cursor: SceneCursor | None = None,
    ) -> WorkspaceRegion3D | None:
        """Partition a registered 3D region into a canonical directional sub-region.

        ``direction`` is one of ``"front" | "back" | "left" | "right" | "center"``
        defined in the horizontal plane relative to the observer camera looking toward
        the region center (``forward = normalize(region_xy - cam_xy)``, ``right = forward x +Z``).
        """
        if direction not in ("front", "back", "left", "right", "center"):
            raise ValueError("direction must be 'front', 'back', 'left', 'right', or 'center'")
        base = self.evaluator.region(region_id)
        rec = self.evaluator._resolve_record(cursor)
        if base is None or rec is None:
            return None
        in_x0, in_x1, in_y0, in_y1 = base.interior_bounds_xy_m
        cx, cy = base.center_xy_m
        if direction == "center":
            return base

        cam_id = observer_camera_id if (observer_camera_id and observer_camera_id in rec.views) else self.evaluator._select_primary_camera(rec)
        cam_pos = np.asarray(rec.views[cam_id].camera_position_m[:2], dtype=np.float64)
        fwd = np.asarray([cx, cy], dtype=np.float64) - cam_pos
        norm = float(np.linalg.norm(fwd))
        fwd = fwd / norm if norm > 1e-6 else np.array([-1.0, 0.0], dtype=np.float64)
        # In world XY with +Z up: right = (fwd_y, -fwd_x)
        right = np.array([fwd[1], -fwd[0]], dtype=np.float64)

        # Snap to dominant cardinal axis of the region's bounding box for clean rectangular sub-bounds
        vec = {"back": fwd, "front": -fwd, "right": right, "left": -right}[direction]
        sub_x0, sub_x1, sub_y0, sub_y1 = in_x0, in_x1, in_y0, in_y1
        if abs(vec[0]) >= abs(vec[1]):
            if vec[0] >= 0:
                sub_x0 = cx
            else:
                sub_x1 = cx
        else:
            if vec[1] >= 0:
                sub_y0 = cy
            else:
                sub_y1 = cy
        sub_cx, sub_cy = 0.5 * (sub_x0 + sub_x1), 0.5 * (sub_y0 + sub_y1)
        sub_id = f"{region_id}:{direction}"
        sub = WorkspaceRegion3D(
            region_id=sub_id,
            mode=base.mode,
            support_plane_z_m=base.support_plane_z_m,
            floor_z_m=base.floor_z_m,
            rim_z_m=base.rim_z_m,
            outer_bounds_xy_m=(sub_x0 - 0.015, sub_x1 + 0.015, sub_y0 - 0.015, sub_y1 + 0.015),
            interior_bounds_xy_m=(sub_x0, sub_x1, sub_y0, sub_y1),
            center_xy_m=(sub_cx, sub_cy),
            source_observation=base.source_observation,
        )
        self.evaluator.register_region(sub, cursor=rec.cursor)
        return sub

    def find_free_space_in_subregion(
        self,
        region_id: str,
        direction: str,
        *,
        observer_camera_id: str | None = None,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        min_clearance_m: float = 0.015,
        require_post_baseline: bool = False,
    ) -> RegionClearanceVerdict:
        """Find certified free placement clearance inside a named directional sub-compartment."""
        sub = self.resolve_directional_subregion(
            region_id, direction, observer_camera_id=observer_camera_id, cursor=cursor
        )
        if sub is None:
            cur = self.evaluator.store.snapshot().cursor
            return RegionClearanceVerdict(
                ok=False,
                decision="unavailable",
                region_id=f"{region_id}:{direction}",
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="parent_region_not_initialized",
                missing_evidence=(f"region_geometry:{region_id}",),
            )
        return self.evaluator.find_free_space_in_region(
            sub.region_id,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            min_clearance_m=min_clearance_m,
            require_post_baseline=require_post_baseline,
        )

    def register_prismatic_fixture(
        self,
        fixture_id: str,
        *,
        camera_id: str,
        front_face_pixel_uv: tuple[int, int],
        pull_normal_xy: tuple[float, float] | None = None,
        baseline_state: str = "closed",
        cursor: SceneCursor | None = None,
    ) -> bool:
        """Register a prismatic articulated fixture (e.g. drawer front face) at baseline."""
        if baseline_state not in ("closed", "open"):
            raise ValueError("baseline_state must be 'closed' or 'open'")
        rec = self.evaluator._resolve_record(cursor)
        if rec is None or camera_id not in rec.views:
            return False
        view = rec.views[camera_id]
        u, v = int(front_face_pixel_uv[0]), int(front_face_pixel_uv[1])
        h, w = view.depth_m.shape
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            return False
        pw = view.depth_to_world()
        val = view.effective_valid_mask()
        patch_v = val[v - 2 : v + 3, u - 2 : u + 3]
        if not patch_v.any():
            return False
        pts = pw[v - 2 : v + 3, u - 2 : u + 3][patch_v]
        face_xyz = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])), float(np.median(pts[:, 2])))

        if pull_normal_xy is not None:
            n_vec = np.asarray(pull_normal_xy, dtype=np.float64).reshape(2)
        else:
            # Default outward normal: horizontal vector from face toward the observing camera!
            n_vec = np.asarray(view.camera_position_m[:2], dtype=np.float64) - np.asarray(face_xyz[:2], dtype=np.float64)
        norm = float(np.linalg.norm(n_vec))
        if norm < 1e-6:
            return False
        n_unit = (float(n_vec[0] / norm), float(n_vec[1] / norm))
        self._prismatic_baselines[str(fixture_id)] = (face_xyz, n_unit, rec.cursor.epoch, baseline_state)
        return True

    def assess_prismatic_articulation(
        self,
        fixture_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        closed_threshold_m: float = 0.025,
        open_threshold_m: float = 0.080,
    ) -> PrismaticArticulationVerdict:
        """Measure signed 3D prismatic extension along a registered fixture's pull normal."""
        rec = self.evaluator._resolve_record(cursor)
        if rec is None or fixture_id not in self._prismatic_baselines:
            cur = self.evaluator.store.snapshot().cursor
            return PrismaticArticulationVerdict(
                decision="unavailable",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=None,
                front_face_xyz_m=None,
                pull_approach_xyz_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="prismatic_fixture_not_registered",
                missing_evidence=(f"prismatic_baseline:{fixture_id}",),
            )

        base_xyz, n_unit, base_epoch, baseline_state = self._prismatic_baselines[fixture_id]
        if base_epoch != rec.cursor.epoch:
            return PrismaticArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=n_unit,
                front_face_xyz_m=None,
                pull_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="fixture_baseline_from_prior_epoch",
                missing_evidence=(f"prismatic_baseline:{fixture_id}",),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self.evaluator._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return PrismaticArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=n_unit,
                front_face_xyz_m=None,
                pull_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_articulation_query",
                missing_evidence=tuple(fresh_missing),
                metrics=fresh_metrics,
            )

        self.evaluator._verify_registered_depths(rec, active_cams)

        # Collect 3D points along the horizontal corridor centered on base_xyz along ±n_unit
        n_arr = np.asarray(n_unit, dtype=np.float64)
        t_arr = np.array([-n_arr[1], n_arr[0]], dtype=np.float64)
        base_xy = np.asarray(base_xyz[:2], dtype=np.float64)
        base_z = float(base_xyz[2])

        proj_vals: list[float] = []
        pts_hit: list[np.ndarray] = []
        for cam in active_cams:
            view = rec.views[cam]
            pw = view.depth_to_world()
            val = view.effective_valid_mask()
            if not val.any():
                continue
            pts = pw[val]
            dz = np.abs(pts[:, 2] - base_z)
            dxy = pts[:, :2] - base_xy
            lat = np.abs(dxy @ t_arr)
            along = dxy @ n_arr
            along_lo, along_hi = (-0.22, 0.04) if baseline_state == "open" else (-0.04, 0.22)
            sel = (dz <= 0.030) & (lat <= 0.035) & (along >= along_lo) & (along <= along_hi)
            if sel.any():
                proj_vals.extend(along[sel].tolist())
                pts_hit.append(pts[sel])

        if len(proj_vals) < 10:
            return PrismaticArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=n_unit,
                front_face_xyz_m=None,
                pull_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="articulated_front_face_occluded_or_missing_depth",
                missing_evidence=(f"front_face_depth:{fixture_id}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"front_face_depth:{fixture_id}",),
                    target_entity_id=fixture_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        float(base_xyz[0] + 0.25 * n_unit[0]),
                        float(base_xyz[1] + 0.25 * n_unit[1]),
                        float(base_z + 0.12),
                    ),
                    reason="Position camera in front of fixture normal to measure prismatic displacement.",
                ),
                metrics=fresh_metrics,
            )

        # Front-most measured face along pull normal (90th percentile rejects stray outliers)
        ext_m = float(np.percentile(proj_vals, 90))
        cur_face_xyz = (
            float(base_xyz[0] + ext_m * n_unit[0]),
            float(base_xyz[1] + ext_m * n_unit[1]),
            base_z,
        )
        approach_xyz = (
            float(cur_face_xyz[0] + 0.10 * n_unit[0]),
            float(cur_face_xyz[1] + 0.10 * n_unit[1]),
            base_z,
        )
        if baseline_state == "open":
            if ext_m <= -open_threshold_m:
                state = "closed"
            elif ext_m <= -closed_threshold_m:
                state = "partially_open"
            else:
                state = "open"
        else:
            if ext_m < closed_threshold_m:
                state = "closed"
            elif ext_m < open_threshold_m:
                state = "partially_open"
            else:
                state = "open"

        return PrismaticArticulationVerdict(
            decision=state,
            fixture_id=fixture_id,
            extension_m=ext_m,
            pull_normal_xy=n_unit,
            front_face_xyz_m=cur_face_xyz,
            pull_approach_xyz_m=approach_xyz,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=f"prismatic_front_face_extension_measured_{state}",
            metrics={**fresh_metrics, "extension_m": ext_m, "face_sample_count": len(proj_vals)},
        )

    def query_entity_affordances(
        self,
        entity_id: str,
        *,
        intent: str = "grasp",
        prior_label_or_spec_id: str | None = None,
        prior_spec: ObjectAffordanceSpec | None = None,
        enforce_prior_consistency: bool = True,
        cursor: SceneCursor | None = None,
        seed_world_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        max_jaw_width_m: float = 0.080,
        finger_thickness_m: float = 0.015,
        min_support_clearance_m: float = 0.018,
        approach_height_m: float = 0.085,
    ) -> AffordanceQueryVerdict:
        """Synthesize evidence-grounded 3D affordance proposals for ``entity_id``.

        - Automatically detects hollow vessels (bowls/cups) directly from 3D heightfields
          and generates radial rim-wall grasps straddling the thin rim instead of plunging
          into the hollow center.
        - Checks measured 3D dimensions against any matched/supplied ``ObjectAffordanceSpec``;
          when ``enforce_prior_consistency=True`` and a physical conflict is detected (e.g.,
          a 16 cm bottle mislabeled as a 9 cm can), abstains with ``decision="unknown"`` and
          a read-only ``ReobservationHint`` before actuation.
        """
        rec = self.evaluator._resolve_record(cursor)
        empty_prior = PriorConsistencyVerdict(status="no_prior", spec_id=None, inferred_pose_state="unknown")
        if rec is None:
            cur = self.evaluator.store.snapshot().cursor
            return AffordanceQueryVerdict(
                decision="unavailable",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=None,
                hollow_rim=None,
                prior_consistency=empty_prior,
                proposals=(),
                approach_clearance=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_published_scene_revision",
                missing_evidence=("scene_observation",),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self.evaluator._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return AffordanceQueryVerdict(
                decision="unknown",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=None,
                hollow_rim=None,
                prior_consistency=empty_prior,
                proposals=(),
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_affordance_query",
                missing_evidence=tuple(fresh_missing),
                metrics=fresh_metrics,
            )

        self.evaluator._verify_registered_depths(rec, active_cams)

        # Resolve 3D seed
        raw_seed = seed_world_xyz_m
        if raw_seed is None:
            if entity_id not in self.evaluator._bound_entities:
                return AffordanceQueryVerdict(
                    decision="unknown",
                    entity_id=entity_id,
                    intent=intent,
                    entity_geometry=None,
                    hollow_rim=None,
                    prior_consistency=empty_prior,
                    proposals=(),
                    approach_clearance=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="entity_not_bound_and_no_seed_provided",
                    missing_evidence=(f"entity_binding:{entity_id}",),
                    metrics=fresh_metrics,
                )
            b_status, b_reason, _, _, b_xyz, _ = self.evaluator._evaluate_bound_entity(rec, entity_id)
            if b_status != "stationary" or b_xyz is None:
                bound = self.evaluator._bound_entities[entity_id]
                return AffordanceQueryVerdict(
                    decision="unknown",
                    entity_id=entity_id,
                    intent=intent,
                    entity_geometry=None,
                    hollow_rim=None,
                    prior_consistency=empty_prior,
                    proposals=(),
                    approach_clearance=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=f"bound_entity_not_stationary:{b_status}:{b_reason}",
                    missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                    reobservation_hint=ReobservationHint(
                        missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                        target_entity_id=entity_id,
                        region_id=None,
                        recommended_camera_role="mobile",
                        recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                        recommended_viewpoint_xyz_m=(bound.world_xyz_m[0], bound.world_xyz_m[1], bound.world_xyz_m[2] + 0.22),
                        reason="Re-observe target entity surface before synthesizing affordances.",
                    ),
                    metrics=fresh_metrics,
                )
            raw_seed = b_xyz

        primary_cam = self.evaluator._select_primary_camera(rec)
        first_region = next(iter(self.evaluator._regions.values()), None)
        support_z = (
            first_region.support_plane_z_m
            if first_region is not None
            else estimate_support_plane_z(
                rec.views[primary_cam].depth_to_world()[rec.views[primary_cam].effective_valid_mask()],
                workspace_xy=self.evaluator._workspace_bounds_xy_m,
            )
        )

        pitch = 0.003
        geom, (zmax, obs, entity_mask, gx0, gy0) = reconstruct_entity_geometry_from_rgbd(
            list(rec.views.values()),
            entity_id=entity_id,
            seed_world_xyz_m=raw_seed,
            support_plane_z_m=support_z,
            search_radius_m=0.14,
            pitch_m=pitch,
        )
        if geom is None:
            return AffordanceQueryVerdict(
                decision="unknown",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=None,
                hollow_rim=None,
                prior_consistency=empty_prior,
                proposals=(),
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="entity_3d_geometry_not_reconstructible",
                missing_evidence=(f"entity_3d_depth:{entity_id}",),
                metrics=fresh_metrics,
            )

        hollow = detect_hollow_rim_geometry(
            zmax, entity_mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=support_z
        )
        spec = prior_spec if prior_spec is not None else self.registry.resolve(prior_label_or_spec_id or entity_id)
        prior_verdict = check_prior_consistency(geom, spec, hollow_rim=hollow)

        # Physical contradiction gate: measured 3D dimensions disagree with claimed object prior!
        if enforce_prior_consistency and prior_verdict.status == "conflict":
            return AffordanceQueryVerdict(
                decision="unknown",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=geom,
                hollow_rim=hollow,
                prior_consistency=prior_verdict,
                proposals=(),
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason=f"measured_geometry_conflicts_with_claimed_object_prior:{';'.join(prior_verdict.conflicts)}",
                missing_evidence=("closeup_identity_reverification",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("closeup_identity_reverification",),
                    target_entity_id=entity_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        geom.top_centroid_xyz_m[0],
                        geom.top_centroid_xyz_m[1],
                        geom.top_z_m + 0.18,
                    ),
                    reason="Measured 3D dimensions contradict claimed object category; inspect close-up to re-verify identity before grasping.",
                ),
                metrics={**fresh_metrics, **prior_verdict.metrics},
            )

        # Synthesize structural affordances!
        use_rim = bool((spec is not None and spec.is_hollow) or (hollow is not None and hollow.is_hollow))
        proposals: list[AffordanceProposal] = []
        best_approach: ApproachClearanceVerdict | None = None

        if use_rim and hollow is not None and intent in ("grasp", "grasp_rim"):
            # Radial rim-wall grasps around the hollow vessel perimeter!
            non_entity_obs = obs & (~entity_mask) & (zmax > support_z + 0.015)
            obs_ix, obs_iy = np.where(non_entity_obs)
            obs_xy = (
                np.column_stack([gx0 + (obs_ix + 0.5) * pitch, gy0 + (obs_iy + 0.5) * pitch])
                if len(obs_ix) > 0
                else np.zeros((0, 2), dtype=np.float64)
            )
            cx_r, cy_r = hollow.center_xy_m
            grasp_depth = 0.015
            safe_z = max(hollow.rim_z_m - grasp_depth, support_z + min_support_clearance_m)
            t_clr = safe_z - support_z
            outer_pad_offset = 0.5 * hollow.wall_thickness_m + 0.5 * finger_thickness_m + 0.005

            for deg in range(0, 360, 30):
                theta = float(np.deg2rad(deg))
                ux, uy = float(np.cos(theta)), float(np.sin(theta))
                rx = cx_r + hollow.rim_radius_m * ux
                ry = cy_r + hollow.rim_radius_m * uy
                # Outer finger sits just outside the rim wall; inner finger sits inside the hollow cavity!
                p_out = np.array([rx + outer_pad_offset * ux, ry + outer_pad_offset * uy], dtype=np.float64)
                out_clr = (
                    float(np.min(np.linalg.norm(obs_xy - p_out, axis=1))) - 0.5 * finger_thickness_m
                    if len(obs_xy) > 0
                    else 0.10
                )
                if out_clr < 0.005:
                    continue
                pre_xyz = (float(rx), float(ry), float(hollow.rim_z_m + approach_height_m))
                app = self.evaluator.assess_approach_clearance(
                    pre_xyz,
                    (float(rx), float(ry), float(hollow.rim_z_m + 0.018)),
                    cursor=rec.cursor,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    corridor_radius_m=0.018,
                    step_m=0.020,
                    safety_margin_m=0.012,
                )
                if app.decision != "clear":
                    continue
                if best_approach is None:
                    best_approach = app
                proposals.append(
                    AffordanceProposal(
                        affordance_type="grasp_rim",
                        target_part="rim",
                        approach_mode="radial_rim",
                        grasp_xyz_m=(float(rx), float(ry), float(safe_z)),
                        safe_top_reference_xyz_m=(float(rx), float(ry), float(safe_z + grasp_depth)),
                        pregrasp_xyz_m=pre_xyz,
                        jaw_yaw_rad=theta,
                        required_jaw_width_m=float(min(max_jaw_width_m, hollow.wall_thickness_m + 0.025)),
                        clearance_m=float(out_clr),
                        table_clearance_m=float(t_clr),
                        score=float(out_clr),
                        reason="radial_rim_wall_grasp_certified_avoiding_hollow_center",
                        entity_center_xy_m=(float(cx_r), float(cy_r)),
                        grasp_offset_from_center_xy_m=(float(rx - cx_r), float(ry - cy_r)),
                    )
                )
            proposals.sort(key=lambda p: p.score, reverse=True)
            if proposals:
                return AffordanceQueryVerdict(
                    decision="ready",
                    entity_id=entity_id,
                    intent=intent,
                    entity_geometry=geom,
                    hollow_rim=hollow,
                    prior_consistency=prior_verdict,
                    proposals=tuple(proposals),
                    approach_clearance=best_approach,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="hollow_vessel_rim_grasp_affordance_certified",
                    metrics={**fresh_metrics, **prior_verdict.metrics, "rim_radius_m": hollow.rim_radius_m},
                )

        # Standard solid body / neck grasp via evaluator.assess_grasp_geometry
        g_depth = 0.022 if (spec is not None and spec.archetype == "tapered_bottle") else 0.018
        g_verdict = self.evaluator.assess_grasp_geometry(
            entity_id,
            cursor=rec.cursor,
            seed_world_xyz_m=raw_seed,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            max_jaw_width_m=max_jaw_width_m,
            finger_thickness_m=finger_thickness_m,
            grasp_depth_below_top_m=g_depth,
            min_support_clearance_m=min_support_clearance_m,
            approach_height_m=approach_height_m,
        )
        if g_verdict.decision == "ready" and g_verdict.grasp_xyz_m is not None and g_verdict.safe_top_reference_xyz_m is not None and g_verdict.pregrasp_xyz_m is not None:
            aff_type = "grasp_neck" if (spec is not None and spec.archetype == "tapered_bottle") else "grasp_body"
            part_name = "neck" if aff_type == "grasp_neck" else "body"
            prop = AffordanceProposal(
                affordance_type=aff_type,
                target_part=part_name,
                approach_mode="top_down",
                grasp_xyz_m=g_verdict.grasp_xyz_m,
                safe_top_reference_xyz_m=g_verdict.safe_top_reference_xyz_m,
                pregrasp_xyz_m=g_verdict.pregrasp_xyz_m,
                jaw_yaw_rad=float(g_verdict.grasp_yaw_rad or 0.0),
                required_jaw_width_m=float(min(max_jaw_width_m, geom.minor_width_m + 0.015)),
                clearance_m=float(g_verdict.jaw_clearance_m or 0.0),
                table_clearance_m=float(g_verdict.table_clearance_m or 0.0),
                score=float(g_verdict.jaw_clearance_m or 0.0),
                reason=g_verdict.reason,
                entity_center_xy_m=(float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])),
                grasp_offset_from_center_xy_m=(
                    float(g_verdict.grasp_xyz_m[0] - geom.centroid_xyz_m[0]),
                    float(g_verdict.grasp_xyz_m[1] - geom.centroid_xyz_m[1]),
                ),
            )
            return AffordanceQueryVerdict(
                decision="ready",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=geom,
                hollow_rim=hollow,
                prior_consistency=prior_verdict,
                proposals=(prop,),
                approach_clearance=g_verdict.approach_clearance,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason=f"{aff_type}_affordance_certified",
                metrics={**fresh_metrics, **prior_verdict.metrics, **g_verdict.metrics},
            )

        return AffordanceQueryVerdict(
            decision=g_verdict.decision,
            entity_id=entity_id,
            intent=intent,
            entity_geometry=geom,
            hollow_rim=hollow,
            prior_consistency=prior_verdict,
            proposals=(),
            approach_clearance=g_verdict.approach_clearance,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=g_verdict.reason,
            missing_evidence=g_verdict.missing_evidence,
            reobservation_hint=g_verdict.reobservation_hint,
            metrics={**fresh_metrics, **prior_verdict.metrics, **g_verdict.metrics},
        )


__all__ = [
    "AffordanceAnalyzer",
    "AffordanceProposal",
    "AffordanceQueryVerdict",
    "AffordanceSpec",
    "HollowRimGeometry3D",
    "ObjectAffordanceSpec",
    "ObjectKnowledgeRegistry",
    "PriorConsistencyVerdict",
    "PrismaticArticulationVerdict",
    "check_prior_consistency",
    "detect_hollow_rim_geometry",
]
