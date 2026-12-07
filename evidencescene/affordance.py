"""Evidence-grounded 3D structural affordances and dataset-derived object knowledge.

Layered two-tier architecture bridging raw 3D geometry
(:mod:`evidencescene.spatial_relations`) and orchestrator intent without
hardcoding benchmark/task rules:

- **Lower layer — Class-Agnostic 3D Geometric Affordance Extraction (Route A)**:
  Operates directly on EvidenceScene's measured 3D surfaces and heightfields
  without requiring an object label:
  - Hollow-vessel rim detection & radial rim-wall grasps (:class:`HollowRimGeometry3D`).
  - Protruding handle detection (:class:`ProtrudingHandleGeometry3D`, e.g., mug/pitcher/pan
    handles extending beyond the core body perimeter).
  - Tapered neck verification (:class:`TaperedNeckGeometry3D`).
  - Top-down body grasps with table, lateral-jaw, and vertical approach-corridor certification.
  - Canonical observer-relative directional sub-regions (``front``, ``back``, ``left``,
    ``right``, ``center``).
  - Articulated fixture state tracking for both prismatic sliding joints
    (:class:`PrismaticArticulationVerdict`) and revolute hinged doors/lids
    (:class:`RevoluteArticulationVerdict`).
- **Upper layer — Dataset-Derived Physical Knowledge Catalog**:
  Loaded from versioned JSON catalog packs (default:
  ``evidencescene/data/default_affordance_catalog.json``, compiled from open
  YCB / GSO / PartNet-Mobility / 3D AffordanceNet / UMD / LVIS taxonomies via
  ``tools/build_affordance_catalog.py``) plus runtime open-vocabulary registration.
  Acts strictly as a **physical verifier, variance-aware filter, and functional
  ranker** on top of measured 3D geometry — never replacing 3D observability.
- **Route-B Extension Hooks**:
  :meth:`AffordanceAnalyzer.query_entity_affordances` accepts optional
  ``avoid_parts``, ``part_regions_3d``, and ``external_part_scores`` so future
  learned 3D affordance / liquid-state / semantic-part backends plug straight
  into the same safety-certified 3D proposal contract (e.g., forbidding ``rim``
  and ``interior`` on a water-filled mug to force ``grasp_handle``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.spatial_relations import (
    ActiveEntitiesProjection,
    ApproachClearanceVerdict,
    CalibratedCameraObservation,
    EntityGeometry3D,
    MeasuredAffordanceAnchor,
    RegionClearanceVerdict,
    ReobservationHint,
    SpatialRelationEvaluator,
    SupportingObservation,
    WorkspaceRegion3D,
    estimate_support_plane_z,
    reconstruct_entity_geometry_from_rgbd,
)
from evidencescene.spatial_state import SceneCursor


def default_catalog_path() -> Path:
    """Return the path to the packaged dataset-derived 3D affordance catalog JSON."""
    return Path(__file__).resolve().parent / "data" / "default_affordance_catalog.json"


@dataclass(frozen=True)
class AffordanceSpec:
    """Declarative specification for one physical interaction mode on an object archetype."""

    affordance_type: str  # "grasp_body" | "grasp_rim" | "grasp_neck" | "grasp_handle" | "place_inside" | "place_on" | "pull_open" | "push_close" | "swing_open" | ...
    target_part: str  # "body" | "rim" | "neck" | "handle" | "interior" | "top_surface" | "front_face" | "lid" | ...
    approach_mode: str = "top_down"  # "top_down" | "radial_rim" | "side_radial" | "front_normal"
    preferred_grasp_depth_m: float = 0.018
    required_parts: tuple[str, ...] = ()
    intents: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AffordanceSpec:
        return cls(
            affordance_type=str(data["affordance_type"]),
            target_part=str(data["target_part"]),
            approach_mode=str(data.get("approach_mode", "top_down")),
            preferred_grasp_depth_m=float(data.get("preferred_grasp_depth_m", 0.018)),
            required_parts=tuple(str(p) for p in data.get("required_parts", ())),
            intents=tuple(str(i).strip().lower() for i in data.get("intents", ()) if str(i).strip()),
        )


@dataclass(frozen=True)
class ObjectAffordanceSpec:
    """Extensible, JSON-serializable structural prior and affordance schema for an object class."""

    spec_id: str
    archetype: str
    aliases: tuple[str, ...] = ()
    domain: str = "general"
    height_range_m: tuple[float, float] | None = None
    minor_width_range_m: tuple[float, float] | None = None
    major_length_range_m: tuple[float, float] | None = None
    constraint_strength: str = "strict"  # "strict" | "advisory"
    is_hollow: bool = False
    has_handle: bool = False
    is_articulated: bool = False
    articulation_axis: str | None = None  # "prismatic_front_normal" | "revolute_vertical_hinge" | ...
    articulation_range: tuple[float, float] | None = None
    avoid_parts: tuple[str, ...] = ()
    affordances: tuple[AffordanceSpec, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObjectAffordanceSpec:
        def _rng(key: str, *, allow_negative: bool = False) -> tuple[float, float] | None:
            v = data.get(key)
            if v is None:
                return None
            if len(v) != 2:
                raise ValueError(f"{key} must be a 2-element [min, max] sequence")
            lo, hi = float(v[0]), float(v[1])
            if (not allow_negative and lo < 0) or hi < lo:
                raise ValueError(f"Invalid range for {key}: {(lo, hi)}")
            return (lo, hi)

        strength = str(data.get("constraint_strength", "strict")).strip().lower()
        if strength not in ("strict", "advisory"):
            raise ValueError(f"constraint_strength must be 'strict' or 'advisory', got {strength!r}")

        return cls(
            spec_id=str(data["spec_id"]),
            archetype=str(data.get("archetype", data["spec_id"])),
            aliases=tuple(str(a).strip().lower() for a in data.get("aliases", ()) if str(a).strip()),
            domain=str(data.get("domain", "general")),
            height_range_m=_rng("height_range_m"),
            minor_width_range_m=_rng("minor_width_range_m"),
            major_length_range_m=_rng("major_length_range_m"),
            constraint_strength=strength,
            is_hollow=bool(data.get("is_hollow", False)),
            has_handle=bool(data.get("has_handle", False)),
            is_articulated=bool(data.get("is_articulated", False)),
            articulation_axis=str(data["articulation_axis"]) if data.get("articulation_axis") is not None else None,
            articulation_range=_rng("articulation_range", allow_negative=True),
            avoid_parts=tuple(str(p).strip().lower() for p in data.get("avoid_parts", ()) if str(p).strip()),
            affordances=tuple(AffordanceSpec.from_dict(a) for a in data.get("affordances", ())),
            provenance=dict(data.get("provenance", {})),
        )


class ObjectKnowledgeRegistry:
    """Extensible registry mapping open-vocabulary labels or spec IDs to dataset-derived physical priors."""

    def __init__(
        self,
        *,
        load_builtins: bool = True,
        catalog_path: str | Path | None = None,
    ) -> None:
        self._specs: dict[str, ObjectAffordanceSpec] = {}
        self._catalog_metadata: dict[str, Any] = {}
        if catalog_path is not None:
            self.load_catalog_file(catalog_path)
        elif load_builtins:
            default_path = default_catalog_path()
            if default_path.is_file():
                self.load_catalog_file(default_path)

    @classmethod
    def from_catalog_file(cls, path: str | Path) -> ObjectKnowledgeRegistry:
        """Create a registry populated exclusively from a JSON catalog pack."""
        return cls(load_builtins=False, catalog_path=path)

    @property
    def catalog_metadata(self) -> dict[str, Any]:
        return dict(self._catalog_metadata)

    def load_catalog_file(self, path: str | Path) -> int:
        """Load and register all specs from a versioned JSON catalog pack."""
        p = Path(path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            specs_raw = payload
        else:
            specs_raw = payload.get("specs", [])
            self._catalog_metadata = {
                k: v for k, v in payload.items() if k != "specs"
            }
        count = 0
        for item in specs_raw:
            self.register(ObjectAffordanceSpec.from_dict(item))
            count += 1
        return count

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
        raw_key = label_or_spec_id.strip().lower()
        if raw_key in self._specs:
            return self._specs[raw_key]
        norm = re.sub(r"[^a-z0-9]+", " ", raw_key).strip()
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


GRASP_FRAME_CONVENTION = "plus_z_approach_plus_x_jaw"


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


def _evaluate_6dof_finger_pads_world(
    grasp_xyz: tuple[float, float, float],
    approach_axis_xyz: tuple[float, float, float],
    jaw_axis_xyz: tuple[float, float, float],
    *,
    open_jaw_span_m: float,
    closed_jaw_span_m: float,
    finger_thickness_m: float,
    finger_pad_length_m: float,
    support_plane_z_m: float,
    entity_mask: np.ndarray,
    zmax: np.ndarray,
    gx0: float,
    gy0: float,
    pitch_m: float,
    obs_xy: np.ndarray,
    pad_width_m: float = 0.014,
    tip_overhang_m: float = 0.002,
    min_support_pad_clearance_m: float = 0.0015,
) -> tuple[bool, float, float, tuple[float, float, float], tuple[float, float, float], str]:
    """Explicitly validate BOTH open & closed left/right 3D finger-pad boxes against table, object, and neighbors.

    Returns ``(ok, support_clearance_m, neighbor_clearance_m, x_ax_unit, z_ax_unit, reason)``.
    """
    z_vec = np.asarray(approach_axis_xyz, dtype=np.float64).reshape(3)
    zn = float(np.linalg.norm(z_vec))
    z_ax = (z_vec / zn) if zn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    x_in = np.asarray(jaw_axis_xyz, dtype=np.float64).reshape(3)
    x_proj = x_in - float(np.dot(x_in, z_ax)) * z_ax
    xn = float(np.linalg.norm(x_proj))
    if xn <= 1e-6:
        return False, -1.0, 0.0, (1.0, 0.0, 0.0), (float(z_ax[0]), float(z_ax[1]), float(z_ax[2])), "degenerate_jaw_axis"
    x_ax = x_proj / xn
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= max(1e-9, float(np.linalg.norm(y_ax)))

    g = np.asarray(grasp_xyz, dtype=np.float64).reshape(3)
    x_t = (float(x_ax[0]), float(x_ax[1]), float(x_ax[2]))
    z_t = (float(z_ax[0]), float(z_ax[1]), float(z_ax[2]))

    # 1. Check all 8 corners of BOTH open-jaw and closed-jaw left & right 3D finger-pad boxes against support plane
    eff_open = max(float(open_jaw_span_m), float(closed_jaw_span_m) + 0.008)
    eff_closed = max(0.004, float(closed_jaw_span_m))
    f_t = max(0.004, float(finger_thickness_m))
    pad_l = max(0.015, float(finger_pad_length_m))
    half_pw = 0.5 * max(0.006, float(pad_width_m))
    tip_ov = max(0.0, float(tip_overhang_m))

    min_corner_z = float("inf")
    open_pad_probes: list[np.ndarray] = []
    for span in (eff_open, eff_closed):
        half_s = 0.5 * span
        for side in (-1.0, 1.0):
            sx_pair = (side * half_s, side * (half_s + f_t))
            for sx in sx_pair:
                for sy in (-half_pw, half_pw):
                    for sz in (-pad_l, tip_ov):
                        cz = float(g[2] + sx * x_ax[2] + sy * y_ax[2] + sz * z_ax[2])
                        if cz < min_corner_z:
                            min_corner_z = cz
            if span == eff_open:
                s_mid = side * (half_s + 0.5 * f_t)
                open_pad_probes.append(g + s_mid * x_ax)
                open_pad_probes.append(g + s_mid * x_ax - 0.45 * pad_l * z_ax)

    sup_clr = float(min_corner_z - float(support_plane_z_m))
    if sup_clr < float(min_support_pad_clearance_m):
        return False, sup_clr, 0.0, x_t, z_t, "finger_pad_collides_with_support_plane"

    # 2. Check object-volume engagement: BOTH closed fingertips must straddle observed entity height (no floating over 1cm fork!)
    nx_g, ny_g = entity_mask.shape
    ix_g = int(math.floor((g[0] - gx0) / pitch_m))
    iy_g = int(math.floor((g[1] - gy0) / pitch_m))
    local_zs: list[float] = []
    for di in range(-2, 3):
        for dj in range(-2, 3):
            ii, jj = ix_g + di, iy_g + dj
            if 0 <= ii < nx_g and 0 <= jj < ny_g and entity_mask[ii, jj]:
                zv = float(zmax[ii, jj])
                if math.isfinite(zv):
                    local_zs.append(zv)
    if not local_zs:
        return False, sup_clr, 0.0, x_t, z_t, "grasp_point_misses_entity_volume"
    local_top_z = float(max(local_zs))
    tip_l_z = float(g[2] + 0.5 * eff_closed * x_ax[2])
    tip_r_z = float(g[2] - 0.5 * eff_closed * x_ax[2])
    if max(tip_l_z, tip_r_z) > (local_top_z + 0.004):
        return False, sup_clr, 0.0, x_t, z_t, "tilted_finger_lifts_above_object_volume"
    if min(tip_l_z, tip_r_z) < (float(support_plane_z_m) + float(min_support_pad_clearance_m)):
        return False, sup_clr, 0.0, x_t, z_t, "closed_finger_collides_with_support_plane"

    # 3. Check open-jaw finger pads against non-entity neighbor obstacles
    if len(obs_xy) > 0:
        min_nb = float("inf")
        for pr_p in open_pad_probes:
            d_nb = float(np.min(np.linalg.norm(obs_xy - pr_p[:2], axis=1))) - 0.5 * f_t
            if d_nb < min_nb:
                min_nb = d_nb
        if min_nb < 0.003:
            return False, sup_clr, min_nb, x_t, z_t, "open_finger_pad_blocked_by_neighbor"
        nb_clr = float(min_nb)
    else:
        nb_clr = 0.10

    return True, sup_clr, nb_clr, x_t, z_t, "ok"


@dataclass(frozen=True)
class AffordanceQueryVerdict:
    decision: str  # "ready" | "blocked" | "unknown" | "unavailable" | "insufficient_grasp_geometry" | "unreachable"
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
    protruding_handle: ProtrudingHandleGeometry3D | None = None
    tapered_neck: TaperedNeckGeometry3D | None = None
    ungraspable_exceeds_jaw_width: bool = False
    grasp_frame_convention: str = GRASP_FRAME_CONVENTION

    @property
    def best_proposal(self) -> AffordanceProposal | None:
        return self.proposals[0] if self.proposals else None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["best_proposal"] = asdict(self.proposals[0]) if self.proposals else None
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
        return asdict(self)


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
        return asdict(self)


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


def _fit_revolute_panel_tangent_xy(
    pts_w: np.ndarray,
    hinge_xyz: Sequence[float],
    ref_angle_rad: float,
    r_lever: float,
    panel_z_m: float,
    *,
    min_points: int = 24,
) -> tuple[float, tuple[float, float], float, float] | None:
    """Fit a vertical 3D plane (SVD normal) to door-panel points near the hinge-to-panel ray.

    Because the front and back faces of a rigid door panel are parallel planes, the fitted
    horizontal tangent direction perpendicular to the panel normal is invariant to door
    thickness (±t/2) and camera viewpoint — eliminating cross-camera angular drift.

    Returns ``(tangent_angle_rad, normal_xy, span_m, plane_rmse_m)`` or ``None`` if the
    observed patch is too small, non-planar, or not a vertical door face (e.g. thin top edge).
    """
    if len(pts_w) < min_points:
        return None
    h_xy = np.asarray(hinge_xyz[:2], dtype=np.float64)
    u_arc = np.array([math.cos(ref_angle_rad), math.sin(ref_angle_rad)], dtype=np.float64)
    n_arc = np.array([-u_arc[1], u_arc[0]], dtype=np.float64)
    dxy = pts_w[:, :2] - h_xy[None, :]
    along = dxy @ u_arc
    perp = np.abs(dxy @ n_arc)
    dz = np.abs(pts_w[:, 2] - float(panel_z_m))
    r_lo = max(0.03, 0.25 * float(r_lever))
    r_hi = min(max(0.20, 1.8 * float(r_lever)), float(r_lever) + 0.12)
    sel = (dz <= 0.085) & (along >= r_lo) & (along <= r_hi) & (perp <= 0.036)
    panel = pts_w[sel]
    if len(panel) < min_points:
        return None
    mean_p = panel.mean(axis=0)
    centered = panel - mean_p[None, :]
    cov = (centered.T @ centered) / float(len(centered))
    evals, evecs = np.linalg.eigh(cov)
    if float(evals[1]) <= 1e-8 or (float(evals[0]) / max(float(evals[1]), 1e-12)) > 0.08:
        return None
    n_3d = evecs[:, 0].astype(np.float64)
    # Require a vertical door panel face (normal nearly horizontal, |n_z| <= 0.35)
    if abs(float(n_3d[2])) > 0.35:
        return None
    n_xy_norm = float(math.hypot(float(n_3d[0]), float(n_3d[1])))
    if n_xy_norm < 1e-6:
        return None
    n_xy = np.array([float(n_3d[0]) / n_xy_norm, float(n_3d[1]) / n_xy_norm], dtype=np.float64)
    t_xy = np.array([-n_xy[1], n_xy[0]], dtype=np.float64)
    if float(np.dot(t_xy, u_arc)) < 0.0:
        t_xy = -t_xy
    cos_align = float(np.clip(np.dot(t_xy, u_arc), -1.0, 1.0))
    if math.acos(cos_align) > 0.28:
        return None
    proj_t = (panel[:, :2] - mean_p[None, :2]) @ t_xy
    span_t = float(np.percentile(proj_t, 95) - np.percentile(proj_t, 5))
    if span_t < 0.050:
        return None
    proj_n = centered @ n_3d
    rmse_m = float(np.sqrt(np.mean(proj_n ** 2)))
    if rmse_m > 0.014:
        return None
    return float(math.atan2(t_xy[1], t_xy[0])), (float(n_xy[0]), float(n_xy[1])), span_t, rmse_m


def _dominant_angular_cluster_median(angles: Sequence[float], *, half_width_rad: float = 0.15) -> float:
    """Return the median of the densest angular cluster within ``±half_width_rad`` (robust to adjacent doors/walls)."""
    arr = np.sort(np.asarray(angles, dtype=np.float64))
    n = len(arr)
    if n == 0:
        raise ValueError("angles must be non-empty")
    if n <= 3:
        return float(np.median(arr))
    width = 2.0 * max(0.02, float(half_width_rad))
    best_lo = 0
    best_hi = 0
    best_count = 0
    j = 0
    for i in range(n):
        limit = arr[i] + width
        while j < n and arr[j] <= limit:
            j += 1
        cnt = j - i
        if cnt > best_count:
            best_count = cnt
            best_lo = i
            best_hi = j
    return float(np.median(arr[best_lo:best_hi]))


def estimate_local_surface_normal_3d(
    views: Sequence[CalibratedCameraObservation],
    center_xyz_m: tuple[float, float, float],
    observer_camera_pos_m: tuple[float, float, float],
    *,
    radius_m: float = 0.045,
) -> tuple[float, float, float] | None:
    """Fit a local 3D surface normal via SVD on valid depth neighbors oriented toward observer."""
    c = np.asarray(center_xyz_m, dtype=np.float64).reshape(3)
    cam = np.asarray(observer_camera_pos_m, dtype=np.float64).reshape(3)
    pts_list: list[np.ndarray] = []
    for view in views:
        pw = view.depth_to_world()
        val = view.effective_valid_mask()
        if not val.any():
            continue
        pts = pw[val]
        d = np.linalg.norm(pts - c, axis=1)
        sel = d <= radius_m
        if sel.any():
            pts_list.append(pts[sel])
    if not pts_list:
        return None
    all_pts = np.vstack(pts_list)
    if len(all_pts) < 12:
        return None
    centered = all_pts - all_pts.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    if len(s) < 3 or s[1] < 1e-4:
        return None
    # Require reasonable local planarity (thickness along normal << tangent spread)
    if float(s[2] / s[1]) > 0.35:
        return None
    n3 = vt[2].astype(np.float64)
    n3_norm = float(np.linalg.norm(n3))
    if n3_norm < 1e-6:
        return None
    n3 /= n3_norm
    if float(np.dot(n3, cam - c)) < 0.0:
        n3 = -n3
    return (float(n3[0]), float(n3[1]), float(n3[2]))


def estimate_local_surface_normal_xy(
    views: Sequence[CalibratedCameraObservation],
    center_xyz_m: tuple[float, float, float],
    observer_camera_pos_m: tuple[float, float, float],
    *,
    radius_m: float = 0.050,
) -> tuple[float, float] | None:
    """Estimate the outward horizontal normal of a vertical fixture front face (drawer/door) via 3D plane SVD."""
    n3 = estimate_local_surface_normal_3d(views, center_xyz_m, observer_camera_pos_m, radius_m=radius_m)
    if n3 is None or abs(n3[2]) > 0.65:
        return None
    nxy = np.array([n3[0], n3[1]], dtype=np.float64)
    nxy_norm = float(np.linalg.norm(nxy))
    if nxy_norm < 1e-4:
        return None
    nxy /= nxy_norm
    return (float(nxy[0]), float(nxy[1]))


def project_2d_part_hints_to_3d(
    views: Mapping[str, CalibratedCameraObservation],
    part_hints_2d: Mapping[str, Any],
    *,
    default_camera_id: str | None = None,
    patch_radius_px: int = 4,
) -> dict[str, np.ndarray]:
    """De-project 2D part masks, bounding boxes, or (u,v) keypoints into denoised 3D world point clouds.

    Lightweight Route-B bridge allowing any upstream VLM or 2D part detector to ground
    fine functional parts (e.g., ``knob``, ``button``, ``handle``, ``blade``, ``liquid``)
    into EvidenceScene's 3D world frame for safety-certified affordance synthesis.

    Each entry in ``part_hints_2d`` may be:
    - a 2D boolean mask ``np.ndarray`` (uses ``default_camera_id``)
    - a ``(u, v)`` pixel tuple (extracts a ``±patch_radius_px`` window)
    - a ``(u0, v0, u1, v1)`` pixel bounding box tuple
    - a dict with optional ``"camera_id"`` plus one of ``"mask"``, ``"bbox"``,
      ``"point_uv"``, or ``"normalized_point"`` (0..1000 top-left origin).
    """
    if not views or not part_hints_2d:
        return {}
    fallback_cam = default_camera_id if (default_camera_id in views) else next(iter(views.keys()))
    pw_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _get_view_3d(cam_id: str) -> tuple[CalibratedCameraObservation, np.ndarray, np.ndarray] | None:
        if cam_id not in views:
            return None
        v = views[cam_id]
        if cam_id not in pw_cache:
            pw_cache[cam_id] = (v.depth_to_world(), v.effective_valid_mask())
        pw, val = pw_cache[cam_id]
        return v, pw, val

    out: dict[str, np.ndarray] = {}
    for part_name, hint in part_hints_2d.items():
        pname = str(part_name).strip().lower()
        if not pname or hint is None:
            continue
        cam_id = fallback_cam
        mask_2d: np.ndarray | None = None
        bbox: tuple[int, int, int, int] | None = None
        pt_uv: tuple[int, int] | None = None
        norm_pt: tuple[float, float] | None = None

        if isinstance(hint, Mapping):
            cam_id = str(hint.get("camera_id") or fallback_cam)
            if "mask" in hint and hint["mask"] is not None:
                mask_2d = np.asarray(hint["mask"], dtype=bool)
            elif "bbox" in hint and hint["bbox"] is not None:
                b = hint["bbox"]
                bbox = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            elif "point_uv" in hint and hint["point_uv"] is not None:
                pt = hint["point_uv"]
                pt_uv = (int(round(float(pt[0]))), int(round(float(pt[1]))))
            elif "normalized_point" in hint and hint["normalized_point"] is not None:
                np_pt = hint["normalized_point"]
                norm_pt = (float(np_pt[0]), float(np_pt[1]))
        elif isinstance(hint, np.ndarray) and hint.ndim == 2:
            mask_2d = hint.astype(bool)
        elif isinstance(hint, (tuple, list)) and len(hint) == 2:
            pt_uv = (int(round(float(hint[0]))), int(round(float(hint[1]))))
        elif isinstance(hint, (tuple, list)) and len(hint) == 4:
            bbox = (int(hint[0]), int(hint[1]), int(hint[2]), int(hint[3]))
        else:
            continue

        resolved = _get_view_3d(cam_id)
        if resolved is None:
            continue
        view, pw, val = resolved
        h, w = view.depth_m.shape
        if norm_pt is not None:
            pt_uv = (
                int(np.clip(round(norm_pt[0] * (w - 1) / 1000.0), 0, w - 1)),
                int(np.clip(round(norm_pt[1] * (h - 1) / 1000.0), 0, h - 1)),
            )

        if mask_2d is not None:
            if mask_2d.shape != (h, w):
                continue
            sel = val & mask_2d
        elif bbox is not None:
            u0 = max(0, min(w - 1, bbox[0]))
            v0 = max(0, min(h - 1, bbox[1]))
            u1 = max(u0 + 1, min(w, bbox[2]))
            v1 = max(v0 + 1, min(h, bbox[3]))
            sel = np.zeros((h, w), dtype=bool)
            sel[v0:v1, u0:u1] = val[v0:v1, u0:u1]
        elif pt_uv is not None:
            u, v_px = pt_uv
            u0 = max(0, u - patch_radius_px)
            u1 = min(w, u + patch_radius_px + 1)
            v0 = max(0, v_px - patch_radius_px)
            v1 = min(h, v_px + patch_radius_px + 1)
            sel = np.zeros((h, w), dtype=bool)
            sel[v0:v1, u0:u1] = val[v0:v1, u0:u1]
        else:
            continue

        if not sel.any():
            continue
        pts = pw[sel].reshape(-1, 3)
        # Spatial MAD denoising to reject background bleed-through pixels
        med = np.median(pts, axis=0)
        dists = np.linalg.norm(pts - med, axis=1)
        mad = float(np.median(dists))
        keep = dists <= max(0.030, 2.5 * mad)
        denoised = pts[keep] if keep.any() else pts
        if len(denoised) >= 1:
            out[pname] = denoised.astype(np.float64)
    return out


def detect_protruding_handle_geometry(
    zmax: np.ndarray,
    entity_mask: np.ndarray,
    *,
    gx0: float,
    gy0: float,
    pitch_m: float,
    support_plane_z_m: float,
    hollow_rim: HollowRimGeometry3D | None = None,
) -> ProtrudingHandleGeometry3D | None:
    """Detect a class-agnostic 3D protruding handle extending radially off an entity's core body."""
    ixs, iys = np.where(entity_mask)
    if len(ixs) < 25:
        return None
    wx = gx0 + (ixs + 0.5) * pitch_m
    wy = gy0 + (iys + 0.5) * pitch_m
    zs = zmax[ixs, iys]

    # Use median XY as robust core center (resists being pulled strongly toward a thin handle)
    cx = float(np.median(wx))
    cy = float(np.median(wy))
    if hollow_rim is not None and hollow_rim.is_hollow:
        # Refine core center using inner-75% points near the vessel core
        rs0 = np.hypot(wx - cx, wy - cy)
        core_sel = rs0 <= float(np.percentile(rs0, 75))
        if int(core_sel.sum()) >= 12:
            cx = 0.5 * (float(wx[core_sel].min()) + float(wx[core_sel].max()))
            cy = 0.5 * (float(wy[core_sel].min()) + float(wy[core_sel].max()))

    dx = wx - cx
    dy = wy - cy
    rs = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)  # [-pi, pi]

    n_bins = 24
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    bin_r95 = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        in_b = (ang >= bin_edges[b]) & (ang < bin_edges[b + 1])
        if int(in_b.sum()) >= 2:
            bin_r95[b] = float(np.percentile(rs[in_b], 95))
    valid_bins = np.isfinite(bin_r95)
    if int(valid_bins.sum()) < 8:
        return None

    r_core = float(np.median(bin_r95[valid_bins]))
    if r_core < 0.022:
        return None

    excess = np.where(valid_bins, bin_r95 - r_core, -1.0)
    peak_b = int(np.argmax(excess))
    peak_excess = float(excess[peak_b])
    min_protrusion = 0.016
    if peak_excess < min_protrusion:
        return ProtrudingHandleGeometry3D(
            core_center_xy_m=(cx, cy),
            core_radius_m=r_core,
            handle_center_xyz_m=(cx, cy, float(np.median(zs))),
            handle_direction_xy=(1.0, 0.0),
            protrusion_length_m=max(0.0, peak_excess),
            handle_width_m=0.0,
            is_detected=False,
        )

    # Check that protrusion is localized (<= 7 angular bins ~ 105 deg, rejecting symmetric rectangular boxes)
    protruding_bins = valid_bins & ((bin_r95 - r_core) >= 0.012)
    if int(protruding_bins.sum()) > 7:
        return ProtrudingHandleGeometry3D(
            core_center_xy_m=(cx, cy),
            core_radius_m=r_core,
            handle_center_xyz_m=(cx, cy, float(np.median(zs))),
            handle_direction_xy=(1.0, 0.0),
            protrusion_length_m=peak_excess,
            handle_width_m=0.0,
            is_detected=False,
        )

    # Reject symmetric two-sided elongation (a box has equal excess at peak_b and opposite peak_b + 12)
    opp_b = (peak_b + n_bins // 2) % n_bins
    opp_excess = float(max(excess[opp_b], excess[(opp_b - 1) % n_bins], excess[(opp_b + 1) % n_bins]))
    if opp_excess >= 0.65 * peak_excess:
        return ProtrudingHandleGeometry3D(
            core_center_xy_m=(cx, cy),
            core_radius_m=r_core,
            handle_center_xyz_m=(cx, cy, float(np.median(zs))),
            handle_direction_xy=(1.0, 0.0),
            protrusion_length_m=peak_excess,
            handle_width_m=0.0,
            is_detected=False,
        )

    peak_theta = 0.5 * (float(bin_edges[peak_b]) + float(bin_edges[peak_b + 1]))
    ux, uy = float(np.cos(peak_theta)), float(np.sin(peak_theta))
    tx, ty = -uy, ux
    along = dx * ux + dy * uy
    lat = np.abs(dx * tx + dy * ty)
    handle_sel = (along >= r_core + 0.005) & (lat <= 0.040)
    if int(handle_sel.sum()) < 4:
        return None

    hx = float(np.median(wx[handle_sel]))
    hy = float(np.median(wy[handle_sel]))
    hz = float(np.percentile(zs[handle_sel], 85))
    h_width = float(np.clip(2.0 * np.percentile(lat[handle_sel], 85), 0.008, 0.045))
    protrusion_len = float(np.percentile(along[handle_sel], 95) - r_core)
    is_det = protrusion_len >= min_protrusion and h_width <= 0.042 and (hz - support_plane_z_m) >= 0.020
    return ProtrudingHandleGeometry3D(
        core_center_xy_m=(cx, cy),
        core_radius_m=r_core,
        handle_center_xyz_m=(hx, hy, hz),
        handle_direction_xy=(ux, uy),
        protrusion_length_m=protrusion_len,
        handle_width_m=h_width,
        is_detected=is_det,
    )


def detect_tapered_neck_geometry(
    zmax: np.ndarray,
    entity_mask: np.ndarray,
    *,
    gx0: float,
    gy0: float,
    pitch_m: float,
    support_plane_z_m: float,
) -> TaperedNeckGeometry3D | None:
    """Measure from 3D heightfield slices whether an object tapers to a narrower upper neck."""
    ixs, iys = np.where(entity_mask)
    if len(ixs) < 25:
        return None
    wx = gx0 + (ixs + 0.5) * pitch_m
    wy = gy0 + (iys + 0.5) * pitch_m
    zs = zmax[ixs, iys]
    top_z = float(np.percentile(zs, 98))
    h = top_z - support_plane_z_m
    if h < 0.095:
        return None
    upper = zs >= (support_plane_z_m + 0.72 * h)
    lower = (zs >= (support_plane_z_m + 0.20 * h)) & (zs <= (support_plane_z_m + 0.65 * h))
    if int(upper.sum()) < 6 or int(lower.sum()) < 10:
        return None

    def _span(mask: np.ndarray) -> float:
        pts = np.column_stack([wx[mask], wy[mask]])
        centered = pts - pts.mean(axis=0)
        cov = (centered.T @ centered) / max(len(pts) - 1, 1)
        _, vecs = np.linalg.eigh(cov)
        proj = centered @ vecs
        s0 = float(np.percentile(proj[:, 0], 95) - np.percentile(proj[:, 0], 5))
        s1 = float(np.percentile(proj[:, 1], 95) - np.percentile(proj[:, 1], 5))
        return 0.5 * (s0 + s1)

    u_w = _span(upper)
    l_w = _span(lower)
    if l_w < 0.025:
        return None
    ratio = float(u_w / l_w)
    return TaperedNeckGeometry3D(
        upper_width_m=u_w,
        lower_width_m=l_w,
        taper_ratio=ratio,
        neck_z_m=float(top_z - 0.14 * h),
        is_tapered=(ratio <= 0.78 and u_w <= 0.055),
    )


def detect_hollow_rim_geometry(
    zmax: np.ndarray,
    entity_mask: np.ndarray,
    *,
    gx0: float,
    gy0: float,
    pitch_m: float,
    support_plane_z_m: float,
) -> HollowRimGeometry3D | None:
    """Detect whether a 3D foreground cluster is a hollow vessel and extract its 3D rim ring.

    Handles both circular and elliptical/wide vessels (e.g., 25 cm mixing bowls) by evaluating
    per-sector radial profiles so elliptical eccentricity never inflates wall thickness or hides
    an interior cavity depression.
    """
    ixs, iys = np.where(entity_mask)
    if len(ixs) < 25:
        return None
    wx = gx0 + (ixs + 0.5) * pitch_m
    wy = gy0 + (iys + 0.5) * pitch_m
    zs = zmax[ixs, iys]
    cx = 0.5 * (float(wx.min()) + float(wx.max()))
    cy = 0.5 * (float(wy.min()) + float(wy.max()))
    dx = wx - cx
    dy = wy - cy
    rs = np.hypot(dx, dy)
    r_max = float(np.percentile(rs, 95))
    if r_max < 0.030:
        return None

    # Normalize radial coordinates per-sector so elliptical vessels (a != b) stay cleanly separated into rim vs interior
    angs = np.arctan2(dy, dx)
    n_sec = 16
    sec_ids = np.floor(((angs + math.pi) / (2.0 * math.pi)) * n_sec).astype(np.int32) % n_sec
    r_norm = np.zeros_like(rs)
    for sid in range(n_sec):
        sm = sec_ids == sid
        if int(np.sum(sm)) >= 3:
            r_sec_max = max(0.015, float(np.percentile(rs[sm], 95)))
            r_norm[sm] = rs[sm] / r_sec_max
        elif np.any(sm):
            r_norm[sm] = rs[sm] / max(r_max, 1e-4)

    perim = r_norm >= 0.60
    inner = r_norm <= 0.42
    rim_z = float(np.percentile(zs[perim], 80)) if perim.any() else float(np.percentile(zs, 85))
    if inner.sum() >= 6:
        center_z = float(np.percentile(zs[inner], 50))
    else:
        # Interior cells completely below support_z + 0.008 (empty hollow hole!)
        center_z = support_plane_z_m
    depression = max(0.0, rim_z - center_z)
    rim_band = zs >= (rim_z - 0.018)
    rim_r = float(np.median(rs[rim_band])) if rim_band.any() else 0.85 * r_max

    # Measure true thin-wall thickness per angular sector (immune to elliptical aspect ratio!)
    sec_wall_ts: list[float] = []
    for sid in range(n_sec):
        sm = rim_band & (sec_ids == sid)
        if int(np.sum(sm)) >= 3:
            r_s = rs[sm]
            w_s = float(np.percentile(r_s, 90) - np.percentile(r_s, 10)) + float(pitch_m)
            sec_wall_ts.append(float(np.clip(w_s, 0.005, 0.040)))
    if sec_wall_ts:
        wall_t = float(np.clip(float(np.median(sec_wall_ts)), 0.005, 0.035))
    elif int(rim_band.sum()) >= 8:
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

    if not conflicts:
        status = "consistent"
    elif spec.constraint_strength == "advisory":
        status = "advisory_mismatch"
    else:
        status = "conflict"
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
            "constraint_strength": spec.constraint_strength,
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
        self._local_prismatic_baselines: dict[str, tuple[tuple[float, float, float], tuple[float, float], int, str]] = {}
        self._local_revolute_baselines: dict[
            str,
            tuple[
                tuple[float, float, float],  # hinge_xyz_m
                tuple[float, float, float],  # baseline_panel_xyz_m
                str,  # axis ("z" | "horizontal")
                int,  # epoch
                str,  # baseline_state ("closed" | "open")
                tuple[float, float] | None,  # outward door_front_xy (when disambiguated)
            ],
        ] = {}

    @property
    def _prismatic_baselines(self) -> dict[str, Any]:
        store = getattr(self.evaluator, "store", None)
        if store is not None and hasattr(store, "_aux_prismatic_baselines"):
            return store._aux_prismatic_baselines
        return self._local_prismatic_baselines

    @property
    def _revolute_baselines(self) -> dict[str, Any]:
        store = getattr(self.evaluator, "store", None)
        if store is not None and hasattr(store, "_aux_revolute_baselines"):
            return store._aux_revolute_baselines
        return self._local_revolute_baselines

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
            # Auto-estimate true vertical front-face outward normal via local 3D plane SVD!
            svd_n = estimate_local_surface_normal_xy(
                list(rec.views.values()),
                face_xyz,
                view.camera_position_m,
                radius_m=0.055,
            )
            if svd_n is not None:
                n_vec = np.asarray(svd_n, dtype=np.float64)
            else:
                # Fallback outward normal: horizontal vector from face toward the observing camera
                n_vec = np.asarray(view.camera_position_m[:2], dtype=np.float64) - np.asarray(face_xyz[:2], dtype=np.float64)
        norm = float(np.linalg.norm(n_vec))
        if norm < 1e-6:
            return False
        n_unit = (float(n_vec[0] / norm), float(n_vec[1] / norm))
        self._prismatic_baselines[str(fixture_id)] = (face_xyz, n_unit, rec.cursor.epoch, baseline_state)
        self.evaluator.register_affordance_anchor(
            f"{fixture_id}:front_face",
            face_xyz,
            entity_id=str(fixture_id),
            kind="prismatic_front_face",
            cursor=rec.cursor,
            metadata={"pull_normal_xy": list(n_unit), "baseline_state": baseline_state},
        )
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
        max_travel_m: float = 0.45,
        camera_ids: Sequence[str] | None = None,
        publish_anchors: bool = True,
    ) -> PrismaticArticulationVerdict:
        """Measure signed 3D prismatic extension along a registered fixture's pull normal."""
        if not np.isfinite(max_travel_m) or float(max_travel_m) <= 0.0:
            raise ValueError("max_travel_m must be a positive finite float")
        travel = max(0.05, float(max_travel_m))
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

        pri_entry = self._prismatic_baselines[fixture_id]
        pri_meta: dict[str, Any] = {}
        if len(pri_entry) >= 5 and isinstance(pri_entry[4], Mapping):
            base_xyz, n_unit, base_epoch, baseline_state, raw_pm = pri_entry[:5]
            pri_meta = dict(raw_pm)
        else:
            base_xyz, n_unit, base_epoch, baseline_state = pri_entry[:4]
        if pri_meta.get("status") == "epoch_reset_vo_abstained":
            return PrismaticArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=n_unit,
                front_face_xyz_m=base_xyz,
                pull_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="epoch_reset_vo_abstained",
                missing_evidence=(f"prismatic_reanchor:{fixture_id}",),
                metrics={"fixture_status": "epoch_reset_vo_abstained", "prior_epoch": int(base_epoch), "current_epoch": int(rec.cursor.epoch)},
            )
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

        active_cams = self.evaluator._active_camera_ids_for_record(
            rec,
            camera_ids=camera_ids,
            prefer_current_station=True,
        )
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
            along_lo, along_hi = (-travel, 0.04) if baseline_state == "open" else (-0.04, travel)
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

        if publish_anchors:
            self.evaluator.register_affordance_anchor(
                f"{fixture_id}:front_face",
                cur_face_xyz,
                entity_id=str(fixture_id),
                kind="prismatic_front_face",
                cursor=rec.cursor,
                metadata={"extension_m": round(ext_m, 5), "state": state},
            )
            self.evaluator.register_affordance_anchor(
                f"{fixture_id}:pull_approach",
                approach_xyz,
                entity_id=str(fixture_id),
                kind="prismatic_pull_approach",
                cursor=rec.cursor,
                metadata={"extension_m": round(ext_m, 5), "state": state},
            )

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
            metrics={
                **fresh_metrics,
                "extension_m": ext_m,
                "max_travel_m": travel,
                "face_sample_count": len(proj_vals),
                "active_cameras": list(active_cams),
            },
        )

    def register_revolute_fixture(
        self,
        fixture_id: str,
        *,
        camera_id: str,
        panel_pixel_uv: tuple[int, int],
        hinge_xyz_m: tuple[float, float, float],
        hinge_axis: str = "z",
        baseline_state: str = "closed",
        cursor: SceneCursor | None = None,
    ) -> bool:
        """Register a revolute hinged fixture (cabinet/microwave door or lid) at baseline."""
        if hinge_axis not in ("z", "horizontal"):
            raise ValueError("hinge_axis must be 'z' or 'horizontal'")
        if baseline_state not in ("closed", "open"):
            raise ValueError("baseline_state must be 'closed' or 'open'")
        rec = self.evaluator._resolve_record(cursor)
        if rec is None or camera_id not in rec.views:
            return False
        view = rec.views[camera_id]
        u, v = int(panel_pixel_uv[0]), int(panel_pixel_uv[1])
        h, w = view.depth_m.shape
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            return False
        pw = view.depth_to_world()
        val = view.effective_valid_mask()
        patch_v = val[v - 2 : v + 3, u - 2 : u + 3]
        if not patch_v.any():
            return False
        pts = pw[v - 2 : v + 3, u - 2 : u + 3][patch_v]
        panel_xyz = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])), float(np.median(pts[:, 2])))
        hinge_t = (float(hinge_xyz_m[0]), float(hinge_xyz_m[1]), float(hinge_xyz_m[2]))
        lever = float(np.linalg.norm(np.asarray(panel_xyz[:2]) - np.asarray(hinge_t[:2]))) if hinge_axis == "z" else float(np.linalg.norm(np.asarray(panel_xyz) - np.asarray(hinge_t)))
        if lever < 0.03:
            return False
        door_front_xy: tuple[float, float] | None = None
        base_plane_ang: float | None = None
        if hinge_axis == "z":
            v0_xy = np.asarray(panel_xyz[:2], dtype=np.float64) - np.asarray(hinge_t[:2], dtype=np.float64)
            v0_n = float(np.linalg.norm(v0_xy))
            if v0_n > 1e-6:
                ang0_ray = float(math.atan2(v0_xy[1], v0_xy[0]))
                if baseline_state == "closed":
                    perp = np.array([-v0_xy[1] / v0_n, v0_xy[0] / v0_n], dtype=np.float64)
                    to_cam_xy = np.asarray(view.camera_position_m[:2], dtype=np.float64) - np.asarray(panel_xyz[:2], dtype=np.float64)
                    proj_front = float(np.dot(to_cam_xy, perp))
                    if abs(proj_front) >= 0.05:
                        if proj_front < 0.0:
                            perp = -perp
                        door_front_xy = (float(perp[0]), float(perp[1]))
                if val.any():
                    fit0 = _fit_revolute_panel_tangent_xy(pw[val], hinge_t, ang0_ray, lever, panel_xyz[2])
                    if fit0 is not None:
                        base_plane_ang = fit0[0]
        self._revolute_baselines[str(fixture_id)] = (
            hinge_t,
            panel_xyz,
            hinge_axis,
            rec.cursor.epoch,
            baseline_state,
            door_front_xy,
            base_plane_ang,
        )
        self.evaluator.register_affordance_anchor(
            f"{fixture_id}:hinge",
            hinge_t,
            entity_id=str(fixture_id),
            kind="revolute_hinge",
            cursor=rec.cursor,
            metadata={"hinge_axis": hinge_axis, "baseline_state": baseline_state},
        )
        self.evaluator.register_affordance_anchor(
            f"{fixture_id}:panel_point",
            panel_xyz,
            entity_id=str(fixture_id),
            kind="revolute_panel_point",
            cursor=rec.cursor,
            metadata={"hinge_axis": hinge_axis, "baseline_state": baseline_state},
        )
        return True

    def reanchor_revolute_fixture(
        self,
        fixture_id: str,
        *,
        hinge_xyz_m: Sequence[float] | None = None,
        camera_id: str | None = None,
        panel_pixel_uv: Sequence[int] | None = None,
        panel_xyz_m: Sequence[float] | None = None,
        closed_panel_normal_xyz: Sequence[float] | None = None,
        hinge_axis: str | None = None,
        baseline_state: str | None = None,
        preserve_baseline_state: bool = True,
        cursor: SceneCursor | None = None,
    ) -> dict[str, Any]:
        """Fast seed/plane/pixel re-anchoring of a registered revolute fixture after an unaligned epoch reset (es-pnh)."""
        fid = str(fixture_id)
        rec = self.evaluator._resolve_record(cursor)
        if rec is None:
            return {"reanchored": False, "fixture_id": fid, "reason": "no_published_scene_revision"}
        old_entry = self._revolute_baselines.get(fid)
        old_hinge: tuple[float, float, float] | None = None
        old_panel: tuple[float, float, float] | None = None
        old_axis = "z"
        old_base_state = "closed"
        old_df: tuple[float, float] | None = None
        old_meta: dict[str, Any] = {}
        if old_entry is not None:
            old_hinge = old_entry[0]
            old_panel = old_entry[1]
            old_axis = str(old_entry[2])
            old_base_state = str(old_entry[4])
            if len(old_entry) >= 6:
                old_df = old_entry[5]
            if len(old_entry) >= 8 and isinstance(old_entry[7], Mapping):
                old_meta = dict(old_entry[7])

        eff_axis = str(hinge_axis) if hinge_axis is not None else old_axis
        eff_state = (
            old_base_state
            if (preserve_baseline_state and baseline_state is None and old_entry is not None)
            else str(baseline_state or old_base_state)
        )
        eff_hinge = (
            (float(hinge_xyz_m[0]), float(hinge_xyz_m[1]), float(hinge_xyz_m[2]))
            if hinge_xyz_m is not None
            else old_hinge
        )
        if eff_hinge is None:
            return {"reanchored": False, "fixture_id": fid, "reason": "missing_hinge_xyz_m"}

        # Resolve panel 3D reference from pixel UV, explicit 3D seed, or existing panel point
        eff_panel: tuple[float, float, float] | None = None
        base_plane_ang: float | None = None
        door_front_xy: tuple[float, float] | None = old_df
        if camera_id is not None and panel_pixel_uv is not None and str(camera_id) in rec.views:
            ok_reg = self.register_revolute_fixture(
                fid,
                camera_id=str(camera_id),
                panel_pixel_uv=(int(panel_pixel_uv[0]), int(panel_pixel_uv[1])),
                hinge_xyz_m=eff_hinge,
                hinge_axis=eff_axis,
                baseline_state=eff_state,
                cursor=rec.cursor,
            )
            if ok_reg:
                reg_entry = self._revolute_baselines[fid]
                reg_meta = dict(reg_entry[7]) if (len(reg_entry) >= 8 and isinstance(reg_entry[7], Mapping)) else {}
                reg_meta.update({"status": "active", "reanchored": True, "vo_transformed": False})
                if closed_panel_normal_xyz is not None:
                    cn = np.asarray(closed_panel_normal_xyz, dtype=np.float64).reshape(3)
                    cn_n = float(np.linalg.norm(cn))
                    if cn_n > 1e-6:
                        cn = cn / cn_n
                        reg_meta["closed_panel_normal_xyz"] = (round(float(cn[0]), 6), round(float(cn[1]), 6), round(float(cn[2]), 6))
                self._revolute_baselines[fid] = (*reg_entry[:7], reg_meta)
                return {
                    "reanchored": True,
                    "fixture_id": fid,
                    "cursor": rec.cursor.to_dict(),
                    "hinge_xyz_m": list(reg_entry[0]),
                    "panel_point_xyz_m": list(reg_entry[1]),
                    "baseline_state": eff_state,
                    "reason": "reanchored_from_pixel_and_hinge",
                }
            return {"reanchored": False, "fixture_id": fid, "reason": "reanchor_pixel_depth_invalid"}

        if panel_xyz_m is not None:
            eff_panel = (float(panel_xyz_m[0]), float(panel_xyz_m[1]), float(panel_xyz_m[2]))
        elif old_panel is not None:
            eff_panel = old_panel
        else:
            return {"reanchored": False, "fixture_id": fid, "reason": "missing_panel_reference"}

        lever = (
            float(math.hypot(eff_panel[0] - eff_hinge[0], eff_panel[1] - eff_hinge[1]))
            if eff_axis == "z"
            else float(np.linalg.norm(np.asarray(eff_panel) - np.asarray(eff_hinge)))
        )
        if lever < 0.03:
            return {"reanchored": False, "fixture_id": fid, "reason": "reanchor_lever_too_short"}

        closed_norm_3d: tuple[float, float, float] | None = None
        if closed_panel_normal_xyz is not None:
            cn = np.asarray(closed_panel_normal_xyz, dtype=np.float64).reshape(3)
            cn_n = float(np.linalg.norm(cn))
            if cn_n > 1e-6:
                cn = cn / cn_n
                closed_norm_3d = (round(float(cn[0]), 6), round(float(cn[1]), 6), round(float(cn[2]), 6))
                n2 = float(math.hypot(float(cn[0]), float(cn[1])))
                if n2 > 1e-6:
                    door_front_xy = (float(cn[0] / n2), float(cn[1] / n2))
        if eff_axis == "z":
            v0_xy = np.asarray(eff_panel[:2], dtype=np.float64) - np.asarray(eff_hinge[:2], dtype=np.float64)
            ang0_ray = float(math.atan2(v0_xy[1], v0_xy[0]))
            # Refine closed panel tangent plane directly from current epoch depth if visible
            for vw in rec.views.values():
                val = vw.effective_valid_mask()
                if val.any():
                    fit0 = _fit_revolute_panel_tangent_xy(vw.depth_to_world()[val], eff_hinge, ang0_ray, lever, eff_panel[2])
                    if fit0 is not None:
                        base_plane_ang = fit0[0]
                        break
        new_meta = {
            **old_meta,
            "status": "active",
            "reanchored": True,
            "vo_transformed": False,
            "hinge_axis_xyz": (0.0, 0.0, 1.0) if eff_axis == "z" else (1.0, 0.0, 0.0),
            "closed_panel_normal_xyz": closed_norm_3d,
        }
        self._revolute_baselines[fid] = (
            eff_hinge,
            eff_panel,
            eff_axis,
            int(rec.cursor.epoch),
            eff_state,
            door_front_xy,
            base_plane_ang,
            new_meta,
        )
        self.evaluator.register_affordance_anchor(
            f"{fid}:hinge",
            eff_hinge,
            entity_id=fid,
            kind="revolute_hinge",
            cursor=rec.cursor,
            metadata={"hinge_axis": eff_axis, "baseline_state": eff_state, "reanchored": True},
        )
        return {
            "reanchored": True,
            "fixture_id": fid,
            "cursor": rec.cursor.to_dict(),
            "hinge_xyz_m": list(eff_hinge),
            "panel_point_xyz_m": list(eff_panel),
            "baseline_state": eff_state,
            "reason": "reanchored_from_3d_seed",
        }

    def assess_revolute_articulation(
        self,
        fixture_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        closed_threshold_rad: float = 0.14,
        open_threshold_rad: float = 0.45,
        max_opening_angle_rad: float = 2.4,
        camera_ids: Sequence[str] | None = None,
        publish_anchors: bool = True,
        reanchor_hinge_xyz_m: Sequence[float] | None = None,
        reanchor_panel_xyz_m: Sequence[float] | None = None,
        reanchor_panel_pixel_uv: Sequence[int] | None = None,
        reanchor_camera_id: str | None = None,
        reanchor_closed_panel_normal_xyz: Sequence[float] | None = None,
    ) -> RevoluteArticulationVerdict:
        """Measure 3D swing angle of a registered revolute door/lid around its hinge axis."""
        rec = self.evaluator._resolve_record(cursor)
        if rec is None or fixture_id not in self._revolute_baselines:
            cur = self.evaluator.store.snapshot().cursor
            return RevoluteArticulationVerdict(
                decision="unavailable",
                fixture_id=fixture_id,
                opening_angle_rad=None,
                hinge_xyz_m=None,
                panel_point_xyz_m=None,
                swing_approach_xyz_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="revolute_fixture_not_registered",
                missing_evidence=(f"revolute_baseline:{fixture_id}",),
            )

        rev_entry = self._revolute_baselines[fixture_id]
        base_plane_ang: float | None = None
        rev_meta: dict[str, Any] = {}
        if len(rev_entry) >= 8 and isinstance(rev_entry[7], Mapping):
            hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state, door_front_xy, base_plane_ang, raw_rm = rev_entry[:8]
            rev_meta = dict(raw_rm)
        elif len(rev_entry) >= 7:
            hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state, door_front_xy, base_plane_ang = rev_entry[:7]
        elif len(rev_entry) == 6:
            hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state, door_front_xy = rev_entry
        else:
            hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state = rev_entry
            door_front_xy = None

        # Inline fast re-anchoring if caller passed seed/pixel hints after an unaligned epoch reset
        has_inline_reanchor = any(
            v is not None
            for v in (reanchor_hinge_xyz_m, reanchor_panel_xyz_m, reanchor_panel_pixel_uv, reanchor_closed_panel_normal_xyz)
        )
        if (rev_meta.get("status") == "epoch_reset_vo_abstained" or base_epoch != rec.cursor.epoch) and has_inline_reanchor:
            ra_res = self.reanchor_revolute_fixture(
                fixture_id,
                hinge_xyz_m=reanchor_hinge_xyz_m,
                camera_id=reanchor_camera_id,
                panel_pixel_uv=reanchor_panel_pixel_uv,
                panel_xyz_m=reanchor_panel_xyz_m,
                closed_panel_normal_xyz=reanchor_closed_panel_normal_xyz,
                cursor=rec.cursor,
            )
            if ra_res.get("reanchored"):
                rev_entry = self._revolute_baselines[fixture_id]
                hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state, door_front_xy, base_plane_ang, raw_rm = rev_entry[:8]
                rev_meta = dict(raw_rm)

        if rev_meta.get("status") == "epoch_reset_vo_abstained":
            return RevoluteArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                opening_angle_rad=None,
                hinge_xyz_m=hinge_xyz,
                panel_point_xyz_m=None,
                swing_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="epoch_reset_vo_abstained",
                missing_evidence=(f"revolute_reanchor:{fixture_id}",),
                metrics={
                    "fixture_status": "epoch_reset_vo_abstained",
                    "prior_epoch": int(base_epoch),
                    "current_epoch": int(rec.cursor.epoch),
                },
            )
        if base_epoch != rec.cursor.epoch:
            return RevoluteArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                opening_angle_rad=None,
                hinge_xyz_m=hinge_xyz,
                panel_point_xyz_m=None,
                swing_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="fixture_baseline_from_prior_epoch",
                missing_evidence=(f"revolute_baseline:{fixture_id}",),
            )

        active_cams = self.evaluator._active_camera_ids_for_record(
            rec,
            camera_ids=camera_ids,
            prefer_current_station=True,
        )
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self.evaluator._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return RevoluteArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                opening_angle_rad=None,
                hinge_xyz_m=hinge_xyz,
                panel_point_xyz_m=None,
                swing_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_revolute_query",
                missing_evidence=tuple(fresh_missing),
                metrics=fresh_metrics,
            )

        self.evaluator._verify_registered_depths(rec, active_cams)

        # Sample points along the arc swept by base_panel_xyz around hinge_xyz at lever radius r_lever
        h_arr = np.asarray(hinge_xyz, dtype=np.float64)
        b_arr = np.asarray(base_panel_xyz, dtype=np.float64)
        max_ang = max(0.3, float(max_opening_angle_rad))
        angle_estimation_mode = "hinge_arc_median"
        panel_plane_metrics: dict[str, Any] = {}
        if hinge_axis == "z":
            v0 = b_arr[:2] - h_arr[:2]
            r_lever = float(np.linalg.norm(v0))
            ang0 = float(np.arctan2(v0[1], v0[0]))
            angle_chunks: list[np.ndarray] = []
            panel_cand_chunks: list[np.ndarray] = []
            r_hi_band = min(max(0.20, 1.8 * r_lever), r_lever + 0.12)
            r_lo_band = max(0.03, 0.25 * r_lever)
            arc_aabb = (
                float(h_arr[0] - r_hi_band),
                float(h_arr[0] + r_hi_band),
                float(h_arr[1] - r_hi_band),
                float(h_arr[1] + r_hi_band),
                float(base_panel_xyz[2] - 0.095),
                float(base_panel_xyz[2] + 0.095),
            )
            for cam in active_cams:
                view = rec.views[cam]
                roi = view.project_aabb_to_pixel_roi(arc_aabb, pad_px=4)
                if roi is None:
                    continue
                v0r, v1r, u0r, u1r = roi
                pts, _, _ = view.backproject_roi(v0r, v1r, u0r, u1r)
                if len(pts) == 0:
                    continue
                dz = np.abs(pts[:, 2] - base_panel_xyz[2])
                dxy = pts[:, :2] - h_arr[:2]
                rs = np.hypot(dxy[:, 0], dxy[:, 1])
                panel_band = (dz <= 0.085) & (rs >= r_lo_band) & (rs <= r_hi_band)
                if door_front_xy is not None:
                    f_arr = np.asarray(door_front_xy, dtype=np.float64)
                    panel_band &= (dxy @ f_arr) >= -0.045
                if panel_band.any():
                    p_band = pts[panel_band]
                    panel_cand_chunks.append(p_band)
                    # Restrict arc sampling to the same narrow band around lever radius & panel height
                    dz_b = dz[panel_band]
                    rs_b = rs[panel_band]
                    dxy_b = dxy[panel_band]
                    sel = (dz_b <= 0.030) & (np.abs(rs_b - r_lever) <= 0.025)
                    if door_front_xy is not None:
                        sel &= (dxy_b @ f_arr) >= -0.035
                    if sel.any():
                        cur_ang = np.arctan2(dxy_b[sel, 1], dxy_b[sel, 0])
                        delta = np.arctan2(np.sin(cur_ang - ang0), np.cos(cur_ang - ang0))
                        arc_sel = np.abs(delta) <= max_ang
                        if arc_sel.any():
                            angle_chunks.append(delta[arc_sel])
            angles_arr = np.concatenate(angle_chunks) if angle_chunks else np.empty((0,), dtype=np.float64)
            if len(angles_arr) < 8:
                return RevoluteArticulationVerdict(
                    decision="unknown",
                    fixture_id=fixture_id,
                    opening_angle_rad=None,
                    hinge_xyz_m=hinge_xyz,
                    panel_point_xyz_m=None,
                    swing_approach_xyz_m=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="revolute_panel_occluded_or_missing_depth",
                    missing_evidence=(f"revolute_panel_depth:{fixture_id}",),
                    reobservation_hint=ReobservationHint(
                        missing_evidence=(f"revolute_panel_depth:{fixture_id}",),
                        target_entity_id=fixture_id,
                        region_id=None,
                        recommended_camera_role="mobile",
                        recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                        recommended_viewpoint_xyz_m=(base_panel_xyz[0], base_panel_xyz[1], base_panel_xyz[2] + 0.25),
                        reason="Re-observe hinged panel arc around hinge axis to measure opening angle.",
                    ),
                    metrics=fresh_metrics,
                )
            # Pick the dominant angular cluster (robust to adjacent doors or cabinet side panels)
            delta_ang_arc = _dominant_angular_cluster_median(angles_arr, half_width_rad=0.15)
            cur_ang_world = ang0 + delta_ang_arc
            delta_ang = delta_ang_arc
            # Refine with viewpoint-invariant 3D plane-normal SVD fit on the door panel face!
            if panel_cand_chunks:
                all_panel_cand = np.vstack(panel_cand_chunks)
                fit_p = _fit_revolute_panel_tangent_xy(
                    all_panel_cand,
                    hinge_xyz,
                    cur_ang_world,
                    r_lever,
                    base_panel_xyz[2],
                )
                if fit_p is not None:
                    cur_ang_plane, norm_xy, span_t, rmse_p = fit_p
                    ang0_ref = base_plane_ang if base_plane_ang is not None else ang0
                    delta_plane = float(math.atan2(math.sin(cur_ang_plane - ang0_ref), math.cos(cur_ang_plane - ang0_ref)))
                    if abs(delta_plane) <= max_ang + 0.15:
                        delta_ang = delta_plane
                        cur_ang_world = cur_ang_plane
                        angle_estimation_mode = "panel_plane_normal_3d"
                        panel_plane_metrics = {
                            "arc_angle_rad": round(delta_ang_arc, 5),
                            "panel_normal_xy": [round(norm_xy[0], 5), round(norm_xy[1], 5)],
                            "panel_span_m": round(span_t, 5),
                            "panel_plane_rmse_m": round(rmse_p, 5),
                        }
            cur_pt = (
                float(hinge_xyz[0] + r_lever * np.cos(cur_ang_world)),
                float(hinge_xyz[1] + r_lever * np.sin(cur_ang_world)),
                float(base_panel_xyz[2]),
            )
            # Tangent approach point 8cm off the panel along the swing tangent
            tang_sign = 1.0 if delta_ang >= 0.0 else -1.0
            tx, ty = -np.sin(cur_ang_world) * tang_sign, np.cos(cur_ang_world) * tang_sign
            approach_pt = (float(cur_pt[0] + 0.08 * tx), float(cur_pt[1] + 0.08 * ty), float(cur_pt[2]))
            arc_sample_count = int(len(angles_arr))
        else:
            # Horizontal hinge (lid lifting in vertical plane containing hinge -> base_panel)
            v0_xy = b_arr[:2] - h_arr[:2]
            xy_norm = float(np.linalg.norm(v0_xy))
            if xy_norm < 1e-6:
                u_xy = np.array([1.0, 0.0], dtype=np.float64)
            else:
                u_xy = v0_xy / xy_norm
            r_lever = float(np.hypot(xy_norm, b_arr[2] - h_arr[2]))
            ang0 = float(np.arctan2(b_arr[2] - h_arr[2], xy_norm))
            t_xy = np.array([-u_xy[1], u_xy[0]], dtype=np.float64)
            angle_chunks_h: list[np.ndarray] = []
            r_box = r_lever + 0.05
            lid_aabb = (
                float(h_arr[0] - r_box),
                float(h_arr[0] + r_box),
                float(h_arr[1] - r_box),
                float(h_arr[1] + r_box),
                float(h_arr[2] - r_box),
                float(h_arr[2] + r_box),
            )
            for cam in active_cams:
                view = rec.views[cam]
                roi = view.project_aabb_to_pixel_roi(lid_aabb, pad_px=4)
                if roi is None:
                    continue
                v0r, v1r, u0r, u1r = roi
                pts, _, _ = view.backproject_roi(v0r, v1r, u0r, u1r)
                if len(pts) == 0:
                    continue
                dxy = pts[:, :2] - h_arr[:2]
                lat = np.abs(dxy @ t_xy)
                rad_xy = dxy @ u_xy
                dz = pts[:, 2] - h_arr[2]
                rs = np.hypot(rad_xy, dz)
                sel = (lat <= 0.035) & (np.abs(rs - r_lever) <= 0.025)
                if sel.any():
                    cur_ang = np.arctan2(dz[sel], rad_xy[sel])
                    delta = np.arctan2(np.sin(cur_ang - ang0), np.cos(cur_ang - ang0))
                    arc_sel = np.abs(delta) <= max_ang
                    if arc_sel.any():
                        angle_chunks_h.append(delta[arc_sel])
            angles_arr_h = np.concatenate(angle_chunks_h) if angle_chunks_h else np.empty((0,), dtype=np.float64)
            if len(angles_arr_h) < 8:
                return RevoluteArticulationVerdict(
                    decision="unknown",
                    fixture_id=fixture_id,
                    opening_angle_rad=None,
                    hinge_xyz_m=hinge_xyz,
                    panel_point_xyz_m=None,
                    swing_approach_xyz_m=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="revolute_lid_occluded_or_missing_depth",
                    missing_evidence=(f"revolute_panel_depth:{fixture_id}",),
                    metrics=fresh_metrics,
                )
            delta_ang = _dominant_angular_cluster_median(angles_arr_h, half_width_rad=0.15)
            cur_ang_world = ang0 + delta_ang
            cur_pt = (
                float(hinge_xyz[0] + r_lever * np.cos(cur_ang_world) * u_xy[0]),
                float(hinge_xyz[1] + r_lever * np.cos(cur_ang_world) * u_xy[1]),
                float(hinge_xyz[2] + r_lever * np.sin(cur_ang_world)),
            )
            approach_pt = (cur_pt[0], cur_pt[1], float(cur_pt[2] + 0.08))
            arc_sample_count = int(len(angles_arr_h))

        mag = abs(delta_ang)
        if baseline_state == "open":
            if mag >= open_threshold_rad:
                state = "closed"
            elif mag >= closed_threshold_rad:
                state = "partially_open"
            else:
                state = "open"
        else:
            if mag < closed_threshold_rad:
                state = "closed"
            elif mag < open_threshold_rad:
                state = "partially_open"
            else:
                state = "open"

        if publish_anchors:
            self.evaluator.register_affordance_anchor(
                f"{fixture_id}:panel_point",
                cur_pt,
                entity_id=str(fixture_id),
                kind="revolute_panel_point",
                cursor=rec.cursor,
                metadata={"opening_angle_rad": round(delta_ang, 5), "state": state},
            )
            self.evaluator.register_affordance_anchor(
                f"{fixture_id}:swing_approach",
                approach_pt,
                entity_id=str(fixture_id),
                kind="revolute_swing_approach",
                cursor=rec.cursor,
                metadata={"opening_angle_rad": round(delta_ang, 5), "state": state},
            )

        return RevoluteArticulationVerdict(
            decision=state,
            fixture_id=fixture_id,
            opening_angle_rad=delta_ang,
            hinge_xyz_m=hinge_xyz,
            panel_point_xyz_m=cur_pt,
            swing_approach_xyz_m=approach_pt,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=f"revolute_opening_angle_measured_{state}",
            metrics={
                **fresh_metrics,
                "opening_angle_rad": delta_ang,
                "angle_estimation_mode": angle_estimation_mode,
                **panel_plane_metrics,
                "arc_sample_count": arc_sample_count,
                "active_cameras": list(active_cams),
                "fixture_epoch": int(base_epoch),
                "vo_transformed": bool(rev_meta.get("vo_transformed", False)),
                "reanchored": bool(rev_meta.get("reanchored", False)),
                "hinge_axis_xyz": list(
                    rev_meta.get("hinge_axis_xyz") or ((0.0, 0.0, 1.0) if hinge_axis == "z" else (1.0, 0.0, 0.0))
                ),
                "closed_panel_normal_xyz": (
                    list(rev_meta["closed_panel_normal_xyz"])
                    if rev_meta.get("closed_panel_normal_xyz") is not None
                    else ([round(float(door_front_xy[0]), 6), round(float(door_front_xy[1]), 6), 0.0] if door_front_xy is not None else None)
                ),
            },
        )

    def query_entity_affordances(
        self,
        entity_id: str,
        *,
        intent: str = "grasp",
        prior_label_or_spec_id: str | None = None,
        prior_spec: ObjectAffordanceSpec | None = None,
        enforce_prior_consistency: bool = True,
        avoid_parts: Sequence[str] = (),
        part_regions_3d: Mapping[str, np.ndarray] | None = None,
        external_part_scores: Mapping[str, float] | None = None,
        cursor: SceneCursor | None = None,
        seed_world_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        max_jaw_width_m: float | None = None,
        finger_thickness_m: float = 0.015,
        min_grasp_depth_m: float = 0.012,
        min_support_clearance_m: float = 0.018,
        approach_height_m: float = 0.085,
        check_neighbor_clearance: bool = True,
        clearance_field: Any | None = None,
        clearance_field_version: int | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        entity_mask_by_camera: Mapping[str, np.ndarray] | None = None,
        entity_obb: Any | None = None,
        support_plane_z_m: float | None = None,
        publish_anchors: bool = True,
        use_merged_region_memory: bool = True,
        parallax_correction: bool = True,
        base_xy_m: Sequence[float] | None = None,
        r_vertical_max_m: float | None = None,
        max_approach_tilt_rad: float = 0.0,
        open_jaw_span_m: float | None = None,
        finger_pad_length_m: float = 0.045,
        wrist_to_tcp_m: float = 0.125,
    ) -> AffordanceQueryVerdict:
        """Synthesize evidence-grounded 3D affordance proposals for ``entity_id``.

        Layered Route-A + Route-B-compatible contract:
        1. **Class-agnostic 3D geometry (Route A)** extracts hollow rims, protruding
           handles, tapered necks, and solid graspable bodies directly from RGB-D
           heightfields — working even for unknown/novel objects.
        2. **Dataset-derived catalog prior** validates physical dimensions (strict
           conflict gate for low-variance classes; non-blocking advisory for
           high-variance classes) and contributes default ``avoid_parts`` & intent ranking.
        3. **Route-B hooks** (``avoid_parts``, ``part_regions_3d``, ``external_part_scores``)
           let callers or future learned 3D affordance backends forbid specific parts
           (e.g., ``avoid_parts=("rim", "interior")`` on a water-filled mug to force
           ``grasp_handle``) or supply external 3D part point clouds while preserving
           identical table-clearance & approach-corridor safety guarantees.
        """
        rec = self.evaluator._resolve_record(cursor)
        ephemeral_fallback_metrics: dict[str, Any] = {}
        if (
            rec is not None
            and self.evaluator._runtime is not None
            and hasattr(self.evaluator._runtime, "is_ephemeral_cursor")
            and self.evaluator._runtime.is_ephemeral_cursor(rec.cursor)
        ):
            orig_ephem_cur = rec.cursor
            full_cur = self.evaluator._runtime.resolve_full_observation_cursor(orig_ephem_cur)
            if full_cur is not None and full_cur != orig_ephem_cur:
                full_rec = self.evaluator._resolve_record(full_cur)
                if full_rec is not None:
                    rec = full_rec
                    ephemeral_fallback_metrics = {
                        "resolved_from_ephemeral_cursor": True,
                        "requested_ephemeral_cursor": orig_ephem_cur.to_dict(),
                        "resolved_full_observation_cursor": rec.cursor.to_dict(),
                    }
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
                snap_rec = self.evaluator.store.snapshot_at(rec.cursor)
                st_p1 = (
                    snap_rec.entity_states_3d.get(entity_id)
                    if snap_rec is not None and snap_rec.entity_states_3d
                    else None
                )
                p1_vis = getattr(st_p1, "visibility", "unknown") if st_p1 is not None else "unknown"
                p1_mem_ok = (
                    use_merged_region_memory
                    and st_p1 is not None
                    and p1_vis == "occluded"
                    and hasattr(st_p1, "obb")
                    and self.evaluator.find_merged_region_memory_for_point(
                        st_p1.obb.center_xyz_m,
                        target_cursor=rec.cursor,
                        live_views=rec.views,
                    )
                    is not None
                )
                if (
                    st_p1 is not None
                    and (p1_vis in ("verified", "partial") or p1_mem_ok)
                    and hasattr(st_p1, "obb")
                ):
                    raw_seed = tuple(float(v) for v in st_p1.obb.center_xyz_m)
                else:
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
            else:
                b_status, b_reason, _, _, b_xyz, _ = self.evaluator._evaluate_bound_entity(rec, entity_id)
                if b_status != "stationary" or b_xyz is None:
                    bound = self.evaluator._bound_entities[entity_id]
                    if (
                        use_merged_region_memory
                        and b_status in ("occluded", "out_of_fov", "unknown")
                        and self.evaluator.find_merged_region_memory_for_point(
                            bound.world_xyz_m,
                            target_cursor=rec.cursor,
                            live_views=rec.views,
                        )
                        is not None
                    ):
                        raw_seed = tuple(float(v) for v in bound.world_xyz_m)
                    else:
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
                else:
                    raw_seed = b_xyz

        primary_cam = self.evaluator._select_primary_camera(rec)
        ctx = self.evaluator._resolve_pillar1_entity_and_support(
            rec,
            entity_id,
            raw_seed,
            cursor_supplied=bool(cursor is not None or ephemeral_fallback_metrics),
            explicit_entity_obb=entity_obb,
            explicit_support_plane_z_m=support_plane_z_m,
        )
        support_z = float(ctx["support_z"])
        resolved_obb = ctx["entity_obb"]
        exclude_obbs = ctx["exclude_obbs"]
        recon_views, merged_region_id = self.evaluator.augment_views_with_region_memory(
            list(rec.views.values()),
            raw_seed,
            target_cursor=rec.cursor,
            live_views=rec.views,
            use_merged_region_memory=use_merged_region_memory,
        )
        isolation_metrics = {
            "support_z_m": round(support_z, 5),
            "support_z_source": ctx["support_z_source"],
            "pillar1_entity_id": ctx["pillar1_entity_id"],
            "obb_source": ctx["obb_source"],
            "used_entity_mask": bool(entity_mask_by_camera),
            "used_entity_obb": resolved_obb is not None,
            "used_merged_region_memory": merged_region_id is not None,
            "merged_region_id": merged_region_id,
            **ephemeral_fallback_metrics,
        }

        pitch = 0.003
        eff_search_r = 0.14
        if resolved_obb is not None and hasattr(resolved_obb, "extents_xyz_m"):
            obb_xy_span = max(float(resolved_obb.extents_xyz_m[0]), float(resolved_obb.extents_xyz_m[1]))
            eff_search_r = max(0.14, min(0.32, 0.65 * obb_xy_span + 0.05))
        geom, (zmax, obs, entity_mask, gx0, gy0) = reconstruct_entity_geometry_from_rgbd(
            recon_views,
            entity_id=entity_id,
            seed_world_xyz_m=raw_seed,
            support_plane_z_m=support_z,
            search_radius_m=eff_search_r,
            pitch_m=pitch,
            entity_mask_by_camera=entity_mask_by_camera,
            entity_obb=resolved_obb,
            exclude_obbs=exclude_obbs,
        )
        # If an unboxed wide vessel (e.g. 25 cm bowl) hit the default 0.14 m crop border, widen once automatically
        if (
            geom is not None
            and eff_search_r < 0.24
            and max(float(geom.major_length_m), float(geom.minor_width_m)) >= 0.21
        ):
            w_geom, w_grid = reconstruct_entity_geometry_from_rgbd(
                recon_views,
                entity_id=entity_id,
                seed_world_xyz_m=raw_seed,
                support_plane_z_m=support_z,
                search_radius_m=0.26,
                pitch_m=pitch,
                entity_mask_by_camera=entity_mask_by_camera,
                entity_obb=resolved_obb,
                exclude_obbs=exclude_obbs,
            )
            if w_geom is not None:
                geom, (zmax, obs, entity_mask, gx0, gy0) = w_geom, w_grid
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
        handle = detect_protruding_handle_geometry(
            zmax, entity_mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=support_z, hollow_rim=hollow
        )
        neck = detect_tapered_neck_geometry(
            zmax, entity_mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=support_z
        )
        spec = prior_spec if prior_spec is not None else self.registry.resolve(prior_label_or_spec_id or entity_id)
        prior_verdict = check_prior_consistency(geom, spec, hollow_rim=hollow)

        # Physical contradiction gate: measured 3D dimensions disagree with a strict object prior!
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
                metrics={**fresh_metrics, **prior_verdict.metrics, **isolation_metrics},
                protruding_handle=handle,
                tapered_neck=neck,
            )

        # Merge forbidden parts from caller (e.g. liquid-filled cup -> avoid "rim", "interior") + dataset prior (e.g. knife -> avoid "blade")
        blocked_parts = {str(p).strip().lower() for p in avoid_parts if str(p).strip()}
        if spec is not None:
            blocked_parts.update(spec.avoid_parts)
        ext_scores = {str(k).strip().lower(): float(v) for k, v in (external_part_scores or {}).items()}
        ext_regions = {str(k).strip().lower(): np.asarray(v, dtype=np.float64) for k, v in (part_regions_3d or {}).items()}

        # Collect 3D points of forbidden Route-B regions (if provided) so we reject grasps too close to dangerous parts (e.g. knife blade)
        forbidden_pts_list = [
            pts.reshape(-1, 3) for pname, pts in ext_regions.items() if pname in blocked_parts and pts.size >= 3
        ]
        forbidden_pts = np.vstack(forbidden_pts_list) if forbidden_pts_list else np.zeros((0, 3), dtype=np.float64)

        def _near_forbidden(xyz: tuple[float, float, float], min_dist_m: float = 0.025) -> bool:
            if len(forbidden_pts) == 0:
                return False
            d = float(np.min(np.linalg.norm(forbidden_pts - np.asarray(xyz, dtype=np.float64), axis=1)))
            return d < min_dist_m

        non_entity_obs = obs & (~entity_mask) & (zmax > support_z + 0.015)
        obs_ix, obs_iy = np.where(non_entity_obs)
        obs_xy = (
            np.column_stack([gx0 + (obs_ix + 0.5) * pitch, gy0 + (obs_iy + 0.5) * pitch])
            if len(obs_ix) > 0
            else np.zeros((0, 2), dtype=np.float64)
        )

        strict_jaw_gate = (max_jaw_width_m is not None) or (open_jaw_span_m is not None)
        eff_max_jaw_m = (
            float(max_jaw_width_m)
            if max_jaw_width_m is not None
            else (float(open_jaw_span_m) if open_jaw_span_m is not None else 0.085)
        )
        eff_min_depth_m = max(0.004, float(min_grasp_depth_m))
        saw_jaw_width_overflow = False

        proposals: list[AffordanceProposal] = []
        best_approach: ApproachClearanceVerdict | None = None
        intent_norm = str(intent).strip().lower()

        # 0. Precision functional controls from Route-B part_regions_3d (knobs/dials & buttons/switches)
        knob_key = next((k for k in ("knob", "dial") if k in ext_regions and k not in blocked_parts and ext_regions[k].size >= 3), None)
        if knob_key is not None and intent_norm in ("turn", "rotate", "use", "grasp", "rotate_control"):
            k_pts = ext_regions[knob_key].reshape(-1, 3)
            kx, ky, kz = float(np.median(k_pts[:, 0])), float(np.median(k_pts[:, 1])), float(np.percentile(k_pts[:, 2], 80))
            if not _near_forbidden((kx, ky, kz)):
                span_xy = float(np.clip(np.hypot(np.ptp(k_pts[:, 0]), np.ptp(k_pts[:, 1])), 0.015, eff_max_jaw_m))
                safe_z = max(kz - 0.008, support_z + 0.008)
                pre_xyz = (kx, ky, float(kz + approach_height_m))
                app = self.evaluator.assess_approach_clearance(
                    pre_xyz,
                    (kx, ky, float(kz + 0.025)),
                    cursor=rec.cursor,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    corridor_radius_m=0.015,
                    step_m=0.020,
                    safety_margin_m=0.010,
                )
                if app.decision == "clear":
                    if best_approach is None:
                        best_approach = app
                    proposals.append(
                        AffordanceProposal(
                            affordance_type="rotate_control",
                            target_part=knob_key,
                            approach_mode="top_down",
                            grasp_xyz_m=(kx, ky, safe_z),
                            safe_top_reference_xyz_m=(kx, ky, float(safe_z + 0.008)),
                            pregrasp_xyz_m=pre_xyz,
                            jaw_yaw_rad=0.0,
                            required_jaw_width_m=float(min(eff_max_jaw_m, span_xy + 0.015)),
                            clearance_m=0.05,
                            table_clearance_m=float(safe_z - support_z),
                            score=float(0.40 + ext_scores.get(knob_key, 0.0) * 0.20),
                            reason="external_part_region_rotary_knob_certified",
                            entity_center_xy_m=(kx, ky),
                            grasp_offset_from_center_xy_m=(0.0, 0.0),
                            grasp_mode="control",
                            approach_axis_xyz=(0.0, 0.0, -1.0),
                            top_surface_z_m=float(max(kz, safe_z)),
                            pinch_z_m=float(safe_z),
                            grasp_depth_below_top_m=round(max(0.0, float(max(kz, safe_z)) - float(safe_z)), 6),
                        )
                    )

        btn_key = next((k for k in ("button", "switch") if k in ext_regions and k not in blocked_parts and ext_regions[k].size >= 3), None)
        if btn_key is not None and intent_norm in ("press", "push", "use", "press_control"):
            b_pts = ext_regions[btn_key].reshape(-1, 3)
            bx, by, bz = float(np.median(b_pts[:, 0])), float(np.median(b_pts[:, 1])), float(np.median(b_pts[:, 2]))
            if not _near_forbidden((bx, by, bz)):
                n3 = estimate_local_surface_normal_3d(
                    list(rec.views.values()),
                    (bx, by, bz),
                    rec.views[primary_cam].camera_position_m,
                    radius_m=0.045,
                ) or (0.0, 0.0, 1.0)
                pre_xyz = (float(bx + 0.07 * n3[0]), float(by + 0.07 * n3[1]), float(bz + 0.07 * n3[2]))
                app = self.evaluator.assess_approach_clearance(
                    pre_xyz,
                    (float(bx + 0.015 * n3[0]), float(by + 0.015 * n3[1]), float(bz + 0.015 * n3[2])),
                    cursor=rec.cursor,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    corridor_radius_m=0.015,
                    step_m=0.020,
                    safety_margin_m=0.010,
                )
                if app.decision == "clear":
                    if best_approach is None:
                        best_approach = app
                    proposals.append(
                        AffordanceProposal(
                            affordance_type="press_control",
                            target_part=btn_key,
                            approach_mode="front_normal",
                            grasp_xyz_m=(bx, by, bz),
                            safe_top_reference_xyz_m=(bx, by, bz),
                            pregrasp_xyz_m=pre_xyz,
                            jaw_yaw_rad=float(np.arctan2(n3[1], n3[0])),
                            required_jaw_width_m=0.0,
                            clearance_m=0.05,
                            table_clearance_m=float(bz - support_z),
                            score=float(0.40 + ext_scores.get(btn_key, 0.0) * 0.20),
                            reason="external_part_region_push_button_certified",
                            entity_center_xy_m=(bx, by),
                            grasp_offset_from_center_xy_m=(0.0, 0.0),
                            grasp_mode="control",
                            approach_axis_xyz=(-float(n3[0]), -float(n3[1]), -float(n3[2])),
                            top_surface_z_m=float(bz),
                            pinch_z_m=float(bz),
                            grasp_depth_below_top_m=0.0,
                        )
                    )

        # 1. Protruding handle grasp (class-agnostic 3D geometry OR Route-B "handle" region)
        if "handle" not in blocked_parts and intent_norm in ("grasp", "grasp_handle", "pour", "transport", "transport_liquid", "use"):
            h_xyz: tuple[float, float, float] | None = None
            h_dir: tuple[float, float] = (1.0, 0.0)
            h_width = 0.020
            h_center_xy = (float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1]))
            h_reason = "protruding_handle_3d_grasp_certified"

            if "handle" in ext_regions and ext_regions["handle"].size >= 3:
                h_pts = ext_regions["handle"].reshape(-1, 3)
                h_xyz = (float(np.median(h_pts[:, 0])), float(np.median(h_pts[:, 1])), float(np.percentile(h_pts[:, 2], 75)))
                dv = np.array([h_xyz[0] - h_center_xy[0], h_xyz[1] - h_center_xy[1]], dtype=np.float64)
                dn = float(np.linalg.norm(dv))
                if dn > 1e-4:
                    h_dir = (float(dv[0] / dn), float(dv[1] / dn))
                h_reason = "external_part_region_handle_grasp_certified"
            elif handle is not None and handle.is_detected:
                h_xyz = handle.handle_center_xyz_m
                h_dir = handle.handle_direction_xy
                h_width = handle.handle_width_m
                h_center_xy = handle.core_center_xy_m

            if h_xyz is not None and not _near_forbidden(h_xyz):
                h_req_jaw = float(h_width + 0.012)
                if strict_jaw_gate and h_req_jaw > eff_max_jaw_m:
                    saw_jaw_width_overflow = True
                else:
                    safe_z = max(h_xyz[2] - max(0.012, eff_min_depth_m), support_z + min_support_clearance_m)
                    t_clr = safe_z - support_z
                    pre_xyz = (h_xyz[0], h_xyz[1], float(h_xyz[2] + approach_height_m))
                    app = self.evaluator.assess_approach_clearance(
                        pre_xyz,
                        (h_xyz[0], h_xyz[1], float(h_xyz[2] + 0.018)),
                        cursor=rec.cursor,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        maximum_age_ns=maximum_age_ns,
                        corridor_radius_m=0.018,
                        step_m=0.020,
                        safety_margin_m=0.012,
                    )
                    if app.decision == "clear":
                        if best_approach is None:
                            best_approach = app
                        h_yaw = float(np.arctan2(h_dir[1], h_dir[0]))
                        p_xy = np.array([h_xyz[0], h_xyz[1]], dtype=np.float64)
                        out_clr = (
                            float(np.min(np.linalg.norm(obs_xy - p_xy, axis=1))) - 0.5 * finger_thickness_m
                            if len(obs_xy) > 0
                            else 0.10
                        )
                        base_score = max(0.01, float(out_clr))
                        ext_handle = "handle" in ext_regions and ext_regions["handle"].size >= 3
                        if intent_norm in ("pour", "transport_liquid", "grasp_handle", "use") or "rim" in blocked_parts or ext_handle:
                            intent_boost = 0.25
                        elif spec is not None and not spec.has_handle:
                            intent_boost = -0.05
                        else:
                            intent_boost = 0.05
                        ext_boost = ext_scores.get("handle", 0.0) * 0.20
                        proposals.append(
                            AffordanceProposal(
                                affordance_type="grasp_handle",
                                target_part="handle",
                                approach_mode="side_radial",
                                grasp_xyz_m=(float(h_xyz[0]), float(h_xyz[1]), float(safe_z)),
                                safe_top_reference_xyz_m=(float(h_xyz[0]), float(h_xyz[1]), float(safe_z + 0.012)),
                                pregrasp_xyz_m=pre_xyz,
                                jaw_yaw_rad=h_yaw,
                                required_jaw_width_m=float(min(eff_max_jaw_m, h_width + 0.022)),
                                clearance_m=float(out_clr),
                                table_clearance_m=float(t_clr),
                                score=float(base_score + intent_boost + ext_boost),
                                reason=h_reason,
                                entity_center_xy_m=h_center_xy,
                                grasp_offset_from_center_xy_m=(float(h_xyz[0] - h_center_xy[0]), float(h_xyz[1] - h_center_xy[1])),
                                grasp_mode="handle_radial",
                                approach_axis_xyz=(0.0, 0.0, -1.0),
                                top_surface_z_m=float(max(h_xyz[2], safe_z)),
                                pinch_z_m=float(safe_z),
                                grasp_depth_below_top_m=round(max(0.0, float(max(h_xyz[2], safe_z)) - float(safe_z)), 6),
                            )
                        )

        # 2. Hollow-vessel thin-wall rim-pinch 6-DoF grasps (class-agnostic 3D hollow detection, es-s9w):
        #    Snaps directly onto measured 3D rim arc points per angular sector (working on circular & elliptical
        #    wide vessels up to 30+ cm diameter), verifies open/closed 3D finger-pad table clearance and inner-cavity
        #    hollowness, and prefers accessible near-base rim arcs when `base_xy_m` is provided.
        use_rim = bool((spec is not None and spec.is_hollow) or (hollow is not None and hollow.is_hollow))
        if use_rim and hollow is not None and "rim" not in blocked_parts and intent_norm in ("grasp", "grasp_rim", "transport"):
            rim_jaw_cap = float(min(eff_max_jaw_m, float(open_jaw_span_m))) if open_jaw_span_m is not None else float(eff_max_jaw_m)
            if strict_jaw_gate and float(hollow.wall_thickness_m + 0.006) > rim_jaw_cap:
                saw_jaw_width_overflow = True
            else:
                cx_r, cy_r = hollow.center_xy_m
                grasp_depth = max(0.015, eff_min_depth_m)
                ent_ix_r, ent_iy_r = np.where(entity_mask)
                ent_wx_r = gx0 + (ent_ix_r + 0.5) * pitch
                ent_wy_r = gy0 + (ent_iy_r + 0.5) * pitch
                ent_wz_r = zmax[ent_ix_r, ent_iy_r]
                rim_band_m = ent_wz_r >= (float(hollow.rim_z_m) - 0.020)
                rb_wx = ent_wx_r[rim_band_m]
                rb_wy = ent_wy_r[rim_band_m]
                rb_wz = ent_wz_r[rim_band_m]
                rb_ang = np.arctan2(rb_wy - cy_r, rb_wx - cx_r) if len(rb_wx) > 0 else np.zeros((0,), dtype=np.float64)
                rb_rad = np.hypot(rb_wx - cx_r, rb_wy - cy_r) if len(rb_wx) > 0 else np.zeros((0,), dtype=np.float64)

                rim_pad_len = max(0.015, float(finger_pad_length_m))
                rim_open_span = (
                    float(open_jaw_span_m)
                    if open_jaw_span_m is not None
                    else float(min(eff_max_jaw_m, max(hollow.wall_thickness_m + 0.024, 0.045)))
                )
                n_rim_sec = 16
                half_sec_rad = math.pi / float(n_rim_sec)
                nx_z, ny_z = zmax.shape
                ent_r_ctr_rim = (
                    math.hypot(float(cx_r) - float(base_xy_m[0]), float(cy_r) - float(base_xy_m[1]))
                    if base_xy_m is not None
                    else 0.0
                )

                for s_idx in range(n_rim_sec):
                    theta = float(s_idx * (2.0 * math.pi / float(n_rim_sec)))
                    if theta > math.pi:
                        theta -= 2.0 * math.pi
                    ux, uy = float(math.cos(theta)), float(math.sin(theta))
                    if len(rb_wx) > 0:
                        d_ang = np.abs((rb_ang - theta + math.pi) % (2.0 * math.pi) - math.pi)
                        in_sec = d_ang <= (half_sec_rad * 1.15)
                    else:
                        in_sec = np.zeros((0,), dtype=bool)

                    if int(np.sum(in_sec)) >= 3:
                        sec_r = rb_rad[in_sec]
                        sec_z = rb_wz[in_sec]
                        r_med = float(np.median(sec_r))
                        rx = float(cx_r + r_med * ux)
                        ry = float(cy_r + r_med * uy)
                        loc_rim_z = float(np.percentile(sec_z, 80.0))
                        loc_wall_t = float(
                            np.clip(float(np.percentile(sec_r, 90.0) - np.percentile(sec_r, 10.0)) + pitch, 0.005, 0.035)
                        )
                    else:
                        rx = float(cx_r + hollow.rim_radius_m * ux)
                        ry = float(cy_r + hollow.rim_radius_m * uy)
                        loc_rim_z = float(hollow.rim_z_m)
                        loc_wall_t = float(hollow.wall_thickness_m)

                    if strict_jaw_gate and (loc_wall_t + 0.006) > rim_jaw_cap:
                        continue

                    safe_z = max(loc_rim_z - grasp_depth, support_z + min_support_clearance_m)
                    t_clr = float(safe_z - support_z)
                    if t_clr < 0.002:
                        continue
                    if _near_forbidden((rx, ry, safe_z)):
                        continue

                    outer_pad_offset = 0.5 * loc_wall_t + 0.5 * finger_thickness_m + 0.005
                    p_out = np.array([rx + outer_pad_offset * ux, ry + outer_pad_offset * uy], dtype=np.float64)
                    out_clr = (
                        float(np.min(np.linalg.norm(obs_xy - p_out, axis=1))) - 0.5 * finger_thickness_m
                        if len(obs_xy) > 0
                        else 0.10
                    )
                    if out_clr < 0.005:
                        continue

                    # Verify inner cavity finger pad clears the interior (hollow below rim lip)
                    inner_off = 0.5 * loc_wall_t + 0.5 * finger_thickness_m + 0.004
                    ix_in = int(math.floor((rx - inner_off * ux - gx0) / pitch))
                    iy_in = int(math.floor((ry - inner_off * uy - gy0) / pitch))
                    if 0 <= ix_in < nx_z and 0 <= iy_in < ny_z and obs[ix_in, iy_in]:
                        z_in = float(zmax[ix_in, iy_in])
                        if math.isfinite(z_in) and z_in > (loc_rim_z - 0.006):
                            continue

                    # Verify open/closed 3D finger-pad boxes strictly clear support plane
                    pad_ok_r, pad_sup_r, _, x_r_u, z_r_u, _ = _evaluate_6dof_finger_pads_world(
                        (rx, ry, float(safe_z)),
                        (0.0, 0.0, -1.0),
                        (ux, uy, 0.0),
                        open_jaw_span_m=max(rim_open_span, loc_wall_t + 0.012),
                        closed_jaw_span_m=loc_wall_t,
                        finger_thickness_m=finger_thickness_m,
                        finger_pad_length_m=rim_pad_len,
                        support_plane_z_m=support_z,
                        entity_mask=entity_mask,
                        zmax=zmax,
                        gx0=gx0,
                        gy0=gy0,
                        pitch_m=pitch,
                        obs_xy=obs_xy,
                    )
                    if not pad_ok_r:
                        continue

                    pre_xyz = (float(rx), float(ry), float(loc_rim_z + approach_height_m))
                    app = self.evaluator.assess_approach_clearance(
                        pre_xyz,
                        (float(rx), float(ry), float(loc_rim_z + 0.018)),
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

                    rim_boost = 0.15 if hollow.is_hollow else 0.0
                    ext_boost = ext_scores.get("rim", 0.0) * 0.20
                    prox_bonus = 0.0
                    rim_reach_mode = "vertical_center"
                    if base_xy_m is not None:
                        r_rim = math.hypot(rx - float(base_xy_m[0]), ry - float(base_xy_m[1]))
                        prox_bonus = float(np.clip(0.06 * (ent_r_ctr_rim - r_rim) / max(hollow.rim_radius_m, 0.04), -0.06, 0.06))
                        if r_vertical_max_m is not None and ent_r_ctr_rim > float(r_vertical_max_m) and r_rim <= float(r_vertical_max_m) + 1e-4:
                            rim_reach_mode = "vertical_proximal"

                    g_pose_r = _build_grasp_pose_4x4((rx, ry, float(safe_z)), z_r_u, x_r_u)
                    p_pose_r = _build_grasp_pose_4x4(pre_xyz, z_r_u, x_r_u)
                    rad_in_n = (round(-ux, 6), round(-uy, 6), 0.0)
                    rim_tan = (round(-uy, 6), round(ux, 6), 0.0)
                    proposals.append(
                        AffordanceProposal(
                            affordance_type="grasp_rim",
                            target_part="rim",
                            approach_mode="radial_rim",
                            grasp_xyz_m=(round(float(rx), 5), round(float(ry), 5), round(float(safe_z), 5)),
                            safe_top_reference_xyz_m=(round(float(rx), 5), round(float(ry), 5), round(float(loc_rim_z), 5)),
                            pregrasp_xyz_m=(round(pre_xyz[0], 5), round(pre_xyz[1], 5), round(pre_xyz[2], 5)),
                            jaw_yaw_rad=theta,
                            required_jaw_width_m=float(min(eff_max_jaw_m, loc_wall_t + 0.020)),
                            clearance_m=float(out_clr),
                            table_clearance_m=float(t_clr),
                            score=float(out_clr + rim_boost + ext_boost + prox_bonus),
                            reason="radial_rim_wall_grasp_certified_avoiding_hollow_center",
                            entity_center_xy_m=(float(cx_r), float(cy_r)),
                            grasp_offset_from_center_xy_m=(round(float(rx - cx_r), 5), round(float(ry - cy_r), 5)),
                            grasp_mode="rim_pinch",
                            approach_axis_xyz=(0.0, 0.0, -1.0),
                            grasp_pose_4x4=g_pose_r,
                            pregrasp_pose_4x4=p_pose_r,
                            top_surface_z_m=float(max(loc_rim_z, safe_z)),
                            pinch_z_m=round(float(safe_z), 5),
                            grasp_depth_below_top_m=round(max(0.0, float(max(loc_rim_z, safe_z)) - float(safe_z)), 6),
                            reach_mode=rim_reach_mode,
                            support_clearance_m=round(float(pad_sup_r), 5),
                            wall_thickness_m=round(float(loc_wall_t), 5),
                            rim_tangent_xyz=rim_tan,
                            radial_inward_normal_xyz=rad_in_n,
                        )
                    )

        # 3. Thin-edge pinch (forks, utensils, flat boards) & Spherical deep wrap (fruits, compact convex objects)
        is_hollow_active = bool(hollow is not None and hollow.is_hollow and "rim" not in blocked_parts)
        is_tapered = bool((neck is not None and neck.is_tapered) or (spec is not None and spec.archetype == "tapered_bottle"))
        aspect_xy = float(geom.major_length_m) / max(float(geom.minor_width_m), 1e-3)
        is_thin_or_flat = (
            not is_hollow_active
            and not is_tapered
            and (
                float(geom.height_m) <= 0.030
                or (float(geom.height_m) <= 0.038 and aspect_xy >= 2.0)
            )
        )
        # Detect domed/rounded compact fruit-like object directly from the measured 3D heightfield
        is_spherical_convex = False
        if (
            not is_hollow_active
            and not is_tapered
            and not is_thin_or_flat
            and 0.032 <= float(geom.height_m) <= 0.140
            and aspect_xy <= 1.48
        ):
            e_ix, e_iy = np.where(entity_mask)
            if len(e_ix) >= 12:
                e_xs = gx0 + (e_ix + 0.5) * pitch
                e_ys = gy0 + (e_iy + 0.5) * pitch
                e_zs = zmax[e_ix, e_iy]
                r_dist = np.hypot(e_xs - float(geom.centroid_xyz_m[0]), e_ys - float(geom.centroid_xyz_m[1]))
                r_max = max(1e-4, float(np.percentile(r_dist, 95)))
                inner_z = e_zs[r_dist <= 0.45 * r_max]
                outer_z = e_zs[r_dist >= 0.72 * r_max]
                domed = bool(
                    len(inner_z) >= 3
                    and len(outer_z) >= 4
                    and (float(np.median(inner_z)) - float(np.median(outer_z))) >= 0.004
                )
                hw_ratio = float(geom.height_m) / max(float(geom.minor_width_m), 1e-3)
                is_spherical_convex = domed or (0.62 <= hw_ratio <= 1.38 and aspect_xy <= 1.30)

        # 3a. Thin-edge pinch synthesis (forks, knives, thin ~80 mm boards)
        if is_thin_or_flat and "body" not in blocked_parts and intent_norm in ("grasp", "transport", "use"):
            req_thin_w = float(geom.minor_width_m + 0.006)
            if strict_jaw_gate and req_thin_w > eff_max_jaw_m:
                # Check if thin board is elevated above support plane enough for a side-edge vertical straddle
                elev_clr = float(geom.base_z_m - support_z)
                if elev_clr >= (finger_thickness_m + 0.005) and (float(geom.height_m) + 0.008) <= eff_max_jaw_m:
                    cx_t, cy_t = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
                    minor_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
                    ux, uy = math.cos(minor_yaw), math.sin(minor_yaw)
                    edge_x = cx_t + 0.5 * float(geom.minor_width_m) * ux
                    edge_y = cy_t + 0.5 * float(geom.minor_width_m) * uy
                    edge_z = float(0.5 * (geom.base_z_m + geom.top_z_m))
                    if not _near_forbidden((edge_x, edge_y, edge_z)):
                        pre_xyz = (float(edge_x + approach_height_m * ux), float(edge_y + approach_height_m * uy), edge_z)
                        proposals.append(
                            AffordanceProposal(
                                affordance_type="grasp_body",
                                target_part="body",
                                approach_mode="side_radial",
                                grasp_xyz_m=(edge_x, edge_y, edge_z),
                                safe_top_reference_xyz_m=(edge_x, edge_y, float(geom.top_z_m)),
                                pregrasp_xyz_m=pre_xyz,
                                jaw_yaw_rad=minor_yaw,
                                required_jaw_width_m=float(min(eff_max_jaw_m, geom.height_m + 0.012)),
                                clearance_m=float(elev_clr),
                                table_clearance_m=float(edge_z - support_z),
                                score=float(0.14 + ext_scores.get("body", 0.0) * 0.20),
                                reason="thin_edge_side_straddle_certified",
                                entity_center_xy_m=(cx_t, cy_t),
                                grasp_offset_from_center_xy_m=(float(edge_x - cx_t), float(edge_y - cy_t)),
                                grasp_mode="thin_edge_pinch",
                                approach_axis_xyz=(-ux, -uy, 0.0),
                                top_surface_z_m=float(max(geom.top_z_m, edge_z)),
                                pinch_z_m=float(edge_z),
                                grasp_depth_below_top_m=round(max(0.0, float(max(geom.top_z_m, edge_z)) - float(edge_z)), 6),
                            )
                        )
                else:
                    saw_jaw_width_overflow = True
            else:
                cx_t, cy_t = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
                minor_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
                # For thin forks/utensils resting on a table, engage down to half-height (clamped safely above table)
                thin_table_floor = min(float(min_support_clearance_m), max(0.004, 0.35 * float(geom.height_m)))
                safe_z = max(float(geom.top_z_m) - max(eff_min_depth_m, 0.55 * float(geom.height_m)), support_z + thin_table_floor)
                safe_z = min(safe_z, float(geom.top_z_m) - 0.002) if float(geom.height_m) > 0.004 else float(geom.top_z_m)
                pre_xyz = (cx_t, cy_t, float(geom.top_z_m + approach_height_m))
                if not _near_forbidden((cx_t, cy_t, safe_z)):
                    app = self.evaluator.assess_approach_clearance(
                        pre_xyz,
                        (cx_t, cy_t, float(geom.top_z_m + 0.015)),
                        cursor=rec.cursor,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        maximum_age_ns=maximum_age_ns,
                        corridor_radius_m=0.018,
                        step_m=0.020,
                        safety_margin_m=0.010,
                    )
                    if app.decision == "clear":
                        if best_approach is None:
                            best_approach = app
                        for yaw_off_deg in (0.0, 15.0, -15.0):
                            cand_yaw = float(minor_yaw + math.radians(yaw_off_deg))
                            ux, uy = math.cos(cand_yaw), math.sin(cand_yaw)
                            half_span = 0.5 * float(geom.minor_width_m) + 0.5 * finger_thickness_m + 0.004
                            p_pos = np.array([cx_t + half_span * ux, cy_t + half_span * uy], dtype=np.float64)
                            p_neg = np.array([cx_t - half_span * ux, cy_t - half_span * uy], dtype=np.float64)
                            if len(obs_xy) > 0:
                                clr_l = float(np.min(np.linalg.norm(obs_xy - p_pos, axis=1))) - 0.5 * finger_thickness_m
                                clr_r = float(np.min(np.linalg.norm(obs_xy - p_neg, axis=1))) - 0.5 * finger_thickness_m
                                jaw_clr = min(clr_l, clr_r)
                            else:
                                jaw_clr = 0.10
                            if jaw_clr < 0.003:
                                continue
                            yaw_pen = 0.0 if yaw_off_deg == 0.0 else 0.015
                            proposals.append(
                                AffordanceProposal(
                                    affordance_type="grasp_body",
                                    target_part="body",
                                    approach_mode="top_down",
                                    grasp_xyz_m=(cx_t, cy_t, float(safe_z)),
                                    safe_top_reference_xyz_m=(cx_t, cy_t, float(geom.top_z_m)),
                                    pregrasp_xyz_m=pre_xyz,
                                    jaw_yaw_rad=cand_yaw,
                                    required_jaw_width_m=float(min(eff_max_jaw_m, geom.minor_width_m + 0.012)),
                                    clearance_m=float(jaw_clr),
                                    table_clearance_m=float(safe_z - support_z),
                                    score=float(jaw_clr + 0.12 - yaw_pen + ext_scores.get("body", 0.0) * 0.20),
                                    reason="thin_edge_pinch_certified",
                                    entity_center_xy_m=(cx_t, cy_t),
                                    grasp_offset_from_center_xy_m=(0.0, 0.0),
                                    grasp_mode="thin_edge_pinch",
                                    approach_axis_xyz=(0.0, 0.0, -1.0),
                                    top_surface_z_m=float(max(geom.top_z_m, safe_z)),
                                    pinch_z_m=float(safe_z),
                                    grasp_depth_below_top_m=round(max(0.0, float(max(geom.top_z_m, safe_z)) - float(safe_z)), 6),
                                    base_contact_xy_m=geom.base_contact_xy_m,
                                    standing_axis_xyz=geom.standing_axis_xyz,
                                    parallax_corrected=False,
                                )
                            )

        # 3b. Spherical deep wrap synthesis (fruits, balls, compact convex objects)
        if is_spherical_convex and "body" not in blocked_parts and intent_norm in ("grasp", "transport", "use"):
            req_sph_w = float(geom.minor_width_m + 0.006)
            if strict_jaw_gate and req_sph_w > eff_max_jaw_m:
                saw_jaw_width_overflow = True
            else:
                cx_s, cy_s = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
                deep_d = max(eff_min_depth_m, 0.45 * float(geom.height_m))
                safe_z = max(float(geom.top_z_m) - deep_d, support_z + min(float(min_support_clearance_m), 0.014))
                sph_parallax = False
                if parallax_correction and geom.parallax_corrected and not (hollow is not None and hollow.is_hollow):
                    from evidencescene.spatial_relations import _shaft_xy_at_z

                    sh_xy = _shaft_xy_at_z(geom, safe_z)
                    if sh_xy is not None:
                        cx_s, cy_s = float(sh_xy[0]), float(sh_xy[1])
                        sph_parallax = True
                pre_xyz = (cx_s, cy_s, float(geom.top_z_m + approach_height_m))
                if not _near_forbidden((cx_s, cy_s, safe_z)):
                    app = self.evaluator.assess_approach_clearance(
                        pre_xyz,
                        (cx_s, cy_s, float(geom.top_z_m + 0.018)),
                        cursor=rec.cursor,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        maximum_age_ns=maximum_age_ns,
                        corridor_radius_m=0.020,
                        step_m=0.020,
                        safety_margin_m=0.010,
                    )
                    if app.decision == "clear":
                        if best_approach is None:
                            best_approach = app
                        base_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
                        for deg in (0.0, 45.0, 90.0, 135.0):
                            cand_yaw = float(base_yaw + math.radians(deg))
                            ux, uy = math.cos(cand_yaw), math.sin(cand_yaw)
                            half_span = 0.5 * float(geom.minor_width_m) + 0.5 * finger_thickness_m + 0.005
                            p_pos = np.array([cx_s + half_span * ux, cy_s + half_span * uy], dtype=np.float64)
                            p_neg = np.array([cx_s - half_span * ux, cy_s - half_span * uy], dtype=np.float64)
                            if len(obs_xy) > 0:
                                clr_l = float(np.min(np.linalg.norm(obs_xy - p_pos, axis=1))) - 0.5 * finger_thickness_m
                                clr_r = float(np.min(np.linalg.norm(obs_xy - p_neg, axis=1))) - 0.5 * finger_thickness_m
                                jaw_clr = min(clr_l, clr_r)
                            else:
                                jaw_clr = 0.10
                            if jaw_clr < 0.004:
                                continue
                            proposals.append(
                                AffordanceProposal(
                                    affordance_type="grasp_body",
                                    target_part="body",
                                    approach_mode="top_down",
                                    grasp_xyz_m=(cx_s, cy_s, float(safe_z)),
                                    safe_top_reference_xyz_m=(cx_s, cy_s, float(geom.top_z_m)),
                                    pregrasp_xyz_m=pre_xyz,
                                    jaw_yaw_rad=cand_yaw,
                                    required_jaw_width_m=float(min(eff_max_jaw_m, geom.minor_width_m + 0.015)),
                                    clearance_m=float(jaw_clr),
                                    table_clearance_m=float(safe_z - support_z),
                                    score=float(jaw_clr + 0.08 + ext_scores.get("body", 0.0) * 0.20),
                                    reason="spherical_deep_wrap_certified",
                                    entity_center_xy_m=(cx_s, cy_s),
                                    grasp_offset_from_center_xy_m=(0.0, 0.0),
                                    grasp_mode="spherical_deep_wrap",
                                    approach_axis_xyz=(0.0, 0.0, -1.0),
                                    top_surface_z_m=float(max(geom.top_z_m, safe_z)),
                                    pinch_z_m=float(safe_z),
                                    grasp_depth_below_top_m=round(max(0.0, float(max(geom.top_z_m, safe_z)) - float(safe_z)), 6),
                                    base_contact_xy_m=geom.base_contact_xy_m,
                                    standing_axis_xyz=geom.standing_axis_xyz,
                                    parallax_corrected=bool(sph_parallax),
                                )
                            )

        # 4. Standard solid body / tapered neck grasp via evaluator.assess_grasp_geometry
        # Skip plunging into hollow bowl centers unless rim is explicitly forbidden AND body fits inside max jaw width!
        aff_type = "grasp_neck" if is_tapered else "grasp_body"
        part_name = "neck" if is_tapered else "body"
        allow_body_candidate = (
            part_name not in blocked_parts
            and not (hollow is not None and hollow.is_hollow and "rim" not in blocked_parts and proposals)
        )
        g_verdict = None
        if allow_body_candidate:
            body_span_m = float(neck.upper_width_m) if (is_tapered and neck is not None and neck.is_tapered) else float(geom.minor_width_m)
            if strict_jaw_gate and (body_span_m + 0.006) > eff_max_jaw_m:
                saw_jaw_width_overflow = True
            else:
                g_depth = max(eff_min_depth_m, 0.022 if is_tapered else 0.018)
                g_verdict = self.evaluator.assess_grasp_geometry(
                    entity_id,
                    cursor=rec.cursor,
                    seed_world_xyz_m=raw_seed,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    max_jaw_width_m=eff_max_jaw_m,
                    finger_thickness_m=finger_thickness_m,
                    grasp_depth_below_top_m=g_depth,
                    min_support_clearance_m=min_support_clearance_m,
                    approach_height_m=approach_height_m,
                    entity_mask_by_camera=entity_mask_by_camera,
                    entity_obb=resolved_obb,
                    support_plane_z_m=support_z,
                    use_merged_region_memory=use_merged_region_memory,
                    parallax_correction=parallax_correction,
                )
                if (
                    g_verdict.decision == "ready"
                    and g_verdict.grasp_xyz_m is not None
                    and g_verdict.safe_top_reference_xyz_m is not None
                    and g_verdict.pregrasp_xyz_m is not None
                    and not _near_forbidden(g_verdict.grasp_xyz_m)
                ):
                    if best_approach is None:
                        best_approach = g_verdict.approach_clearance
                    ext_boost = ext_scores.get(part_name, 0.0) * 0.20
                    g_mode = "neck_pinch" if is_tapered else "body_top_down"
                    base_yaw_b = float(g_verdict.grasp_yaw_rad or 0.0)
                    # Include primary jaw yaw + orthogonal yaw (if major length fits jaw) so neighbor pruning has alternates
                    yaw_candidates: list[tuple[float, float]] = [(base_yaw_b, body_span_m)]
                    if (not strict_jaw_gate or float(geom.major_length_m + 0.006) <= eff_max_jaw_m) and float(geom.major_length_m) <= eff_max_jaw_m:
                        yaw_candidates.append((float(base_yaw_b + 0.5 * math.pi), float(geom.major_length_m)))
                    for idx_y, (cyaw, cspan) in enumerate(yaw_candidates):
                        proposals.append(
                            AffordanceProposal(
                                affordance_type=aff_type,
                                target_part=part_name,
                                approach_mode="top_down",
                                grasp_xyz_m=g_verdict.grasp_xyz_m,
                                safe_top_reference_xyz_m=g_verdict.safe_top_reference_xyz_m,
                                pregrasp_xyz_m=g_verdict.pregrasp_xyz_m,
                                jaw_yaw_rad=cyaw,
                                required_jaw_width_m=float(min(eff_max_jaw_m, cspan + 0.015)),
                                clearance_m=float(g_verdict.jaw_clearance_m or 0.0),
                                table_clearance_m=float(g_verdict.table_clearance_m or 0.0),
                                score=float((g_verdict.jaw_clearance_m or 0.0) + ext_boost - (0.01 if idx_y > 0 else 0.0)),
                                reason=g_verdict.reason,
                                entity_center_xy_m=(float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])),
                                grasp_offset_from_center_xy_m=(
                                    float(g_verdict.grasp_xyz_m[0] - geom.centroid_xyz_m[0]),
                                    float(g_verdict.grasp_xyz_m[1] - geom.centroid_xyz_m[1]),
                                ),
                                grasp_mode=g_mode,
                                approach_axis_xyz=(0.0, 0.0, -1.0),
                                top_surface_z_m=float(
                                    max(
                                        g_verdict.entity_geometry.top_z_m
                                        if g_verdict.entity_geometry is not None
                                        else geom.top_z_m,
                                        g_verdict.grasp_xyz_m[2],
                                    )
                                ),
                                pinch_z_m=float(g_verdict.grasp_xyz_m[2]),
                                grasp_depth_below_top_m=round(
                                    max(
                                        0.0,
                                        float(
                                            max(
                                                g_verdict.entity_geometry.top_z_m
                                                if g_verdict.entity_geometry is not None
                                                else geom.top_z_m,
                                                g_verdict.grasp_xyz_m[2],
                                            )
                                        )
                                        - float(g_verdict.grasp_xyz_m[2]),
                                    ),
                                    6,
                                ),
                                base_contact_xy_m=(
                                    g_verdict.base_contact_xy_m
                                    if g_verdict.base_contact_xy_m is not None
                                    else geom.base_contact_xy_m
                                ),
                                standing_axis_xyz=(
                                    g_verdict.standing_axis_xyz
                                    if g_verdict.standing_axis_xyz is not None
                                    else geom.standing_axis_xyz
                                ),
                                parallax_corrected=bool(g_verdict.parallax_corrected),
                            )
                        )
                elif strict_jaw_gate and g_verdict is not None and "jaw" in str(g_verdict.reason).lower():
                    saw_jaw_width_overflow = True

        # 4b. Reach-aware 6-DoF grasp synthesis (es-2j2):
        #     When robot reach capability `(base_xy_m, r_vertical_max_m)` is provided and target exceeds
        #     vertical wrist reach, natively synthesize:
        #       (a) zero-tilt level proximal-end grasps inside `r_vertical_max_m` on elongated objects;
        #       (b) table-safe tilted 6-DoF approach cones (preferring jaw axis orthogonal to radial tilt!)
        #           explicitly validating BOTH open & closed left/right 3D finger-pad boxes against
        #           `support_plane_z_m`, 3D object volume, and neighbor obstacles.
        reach_constrained = (base_xy_m is not None) and (r_vertical_max_m is not None)
        reach_filtered_count = 0
        reach_metrics: dict[str, Any] = {"reach_constrained": bool(reach_constrained)}
        if reach_constrained:
            bx_r, by_r = float(base_xy_m[0]), float(base_xy_m[1])  # type: ignore[index]
            r_vmax = max(0.05, float(r_vertical_max_m))  # type: ignore[arg-type]
            max_tilt = max(0.0, min(math.radians(60.0), float(max_approach_tilt_rad)))
            eff_pad_len = max(0.015, float(finger_pad_length_m))
            eff_wrist_tcp = max(eff_pad_len + 0.055, float(wrist_to_tcp_m))
            eff_open_span = (
                float(open_jaw_span_m)
                if open_jaw_span_m is not None
                else float(min(eff_max_jaw_m, max(geom.minor_width_m + 0.024, 0.045)))
            )
            ent_r_ctr = math.hypot(float(geom.centroid_xyz_m[0]) - bx_r, float(geom.centroid_xyz_m[1]) - by_r)
            reach_metrics.update(
                {
                    "base_xy_m": [round(bx_r, 5), round(by_r, 5)],
                    "r_vertical_max_m": round(r_vmax, 5),
                    "max_approach_tilt_rad": round(max_tilt, 5),
                    "open_jaw_span_m": round(eff_open_span, 5),
                    "finger_pad_length_m": round(eff_pad_len, 5),
                    "wrist_to_tcp_m": round(eff_wrist_tcp, 5),
                    "entity_radial_distance_m": round(ent_r_ctr, 5),
                }
            )

            # Filter standard vertical proposals by vertical reach radius
            in_reach_std: list[AffordanceProposal] = []
            for pr in proposals:
                r_pr = math.hypot(float(pr.grasp_xyz_m[0]) - bx_r, float(pr.grasp_xyz_m[1]) - by_r)
                if r_pr <= r_vmax + 1e-4:
                    in_reach_std.append(pr)
                else:
                    reach_filtered_count += 1
            proposals = in_reach_std

            # If entity center (or all standard proposals) exceeds vertical wrist reach, run Stage A + Stage B!
            if (not proposals or ent_r_ctr > r_vmax) and "body" not in blocked_parts and intent_norm in ("grasp", "transport", "use"):
                e_ix, e_iy = np.where(entity_mask)
                if len(e_ix) > 0:
                    ewx = gx0 + (e_ix + 0.5) * pitch
                    ewy = gy0 + (e_iy + 0.5) * pitch
                    ewz = zmax[e_ix, e_iy]
                    er_all = np.hypot(ewx - bx_r, ewy - by_r)

                    # Object principal axes for cross-section width measurement
                    maj_yaw = float(geom.principal_axis_yaw_rad)
                    maj_u = np.array([math.cos(maj_yaw), math.sin(maj_yaw)], dtype=np.float64)
                    min_u = np.array([-maj_u[1], maj_u[0]], dtype=np.float64)
                    min_yaw = float(maj_yaw + 0.5 * math.pi)
                    pts_ent_xy = np.column_stack([ewx, ewy])

                    def _local_cross_width(pt_xy: np.ndarray, jaw_dir_xy: np.ndarray) -> float:
                        rel = pts_ent_xy - pt_xy[None, :]
                        along_jaw = rel @ jaw_dir_xy
                        perp_dir = np.array([-jaw_dir_xy[1], jaw_dir_xy[0]], dtype=np.float64)
                        along_perp = rel @ perp_dir
                        band = np.abs(along_perp) <= 0.015
                        if int(np.sum(band)) < 3:
                            return float(geom.minor_width_m)
                        vals = along_jaw[band]
                        return float(max(0.008, float(np.percentile(vals, 96) - np.percentile(vals, 4)) + pitch))

                    def _safe_pinch_z_for_local_top(loc_top_z: float) -> float:
                        loc_h = max(0.004, loc_top_z - support_z)
                        if loc_h <= 0.025:
                            # Thin utensil/fork resting on table: pinch mid-height strictly above table
                            t_fl = min(float(min_support_clearance_m), max(0.004, 0.35 * loc_h))
                            sz_v = max(loc_top_z - max(eff_min_depth_m, 0.55 * loc_h), support_z + t_fl)
                            return min(sz_v, loc_top_z - 0.002) if loc_h > 0.004 else loc_top_z
                        return max(loc_top_z - max(eff_min_depth_m, 0.018), support_z + float(min_support_clearance_m))

                    # Stage A: Proximal reachable-end zero-tilt level grasp (`vertical_proximal`)
                    # Only grab an off-center proximal end on elongated objects (utensils/tools/handles) or near the core
                    is_elongated_reach = bool(
                        geom.major_length_m >= 0.085 and geom.major_length_m >= 1.6 * max(0.010, geom.minor_width_m)
                    )
                    prox_sel = er_all <= (r_vmax - 0.004)
                    if np.any(prox_sel):
                        prox_idx = np.flatnonzero(prox_sel)
                        # Sort candidates from furthest safe proximal point inward so we grab securely inside the shaft, not a razor tip
                        order_p = prox_idx[np.argsort(er_all[prox_idx])[::-1]]
                        tried_prox_xy: list[tuple[float, float]] = []
                        prox_added = 0
                        for idx_p in order_p:
                            if prox_added >= 2:
                                break
                            px_c, py_c = float(ewx[idx_p]), float(ewy[idx_p])
                            if any(math.hypot(px_c - tx, py_c - ty) < 0.018 for tx, ty in tried_prox_xy):
                                continue
                            # Require solid local support (>= 4 entity cells within 1.2 cm)
                            d_loc = np.hypot(ewx - px_c, ewy - py_c)
                            loc_mask = d_loc <= 0.012
                            if int(np.sum(loc_mask)) < 4:
                                continue
                            # Snap candidate to local shaft centerline across minor axis
                            loc_pts = pts_ent_xy[loc_mask]
                            px_m = float(np.mean(loc_pts[:, 0]))
                            py_m = float(np.mean(loc_pts[:, 1]))
                            if math.hypot(px_m - bx_r, py_m - by_r) > (r_vmax - 0.002):
                                continue
                            off_ctr_p = math.hypot(px_m - float(geom.centroid_xyz_m[0]), py_m - float(geom.centroid_xyz_m[1]))
                            if not is_elongated_reach and off_ctr_p > 0.35 * max(0.02, float(geom.major_length_m)):
                                continue
                            tried_prox_xy.append((px_m, py_m))
                            loc_top = float(np.percentile(ewz[loc_mask], 90))
                            gz_p = _safe_pinch_z_for_local_top(loc_top)
                            loc_w = _local_cross_width(np.array([px_m, py_m], dtype=np.float64), min_u)
                            if strict_jaw_gate and (loc_w + 0.006) > eff_max_jaw_m:
                                continue
                            if _near_forbidden((px_m, py_m, gz_p)):
                                continue
                            pad_ok, pad_sup_clr, pad_nb_clr, x_u, z_u, _ = _evaluate_6dof_finger_pads_world(
                                (px_m, py_m, gz_p),
                                (0.0, 0.0, -1.0),
                                (float(min_u[0]), float(min_u[1]), 0.0),
                                open_jaw_span_m=eff_open_span,
                                closed_jaw_span_m=loc_w,
                                finger_thickness_m=finger_thickness_m,
                                finger_pad_length_m=eff_pad_len,
                                support_plane_z_m=support_z,
                                entity_mask=entity_mask,
                                zmax=zmax,
                                gx0=gx0,
                                gy0=gy0,
                                pitch_m=pitch,
                                obs_xy=obs_xy,
                            )
                            if not pad_ok:
                                continue
                            pre_p = (px_m, py_m, float(loc_top + approach_height_m))
                            app_p = self.evaluator.assess_approach_clearance(
                                pre_p,
                                (px_m, py_m, float(loc_top + 0.018)),
                                cursor=rec.cursor,
                                decision_ns=decision_ns,
                                decision_clock_id=decision_clock_id,
                                maximum_age_ns=maximum_age_ns,
                                corridor_radius_m=0.018,
                                step_m=0.020,
                                safety_margin_m=0.010,
                            )
                            if app_p.decision != "clear":
                                continue
                            if best_approach is None:
                                best_approach = app_p
                            g_pose_p = _build_grasp_pose_4x4((px_m, py_m, gz_p), z_u, x_u)
                            p_pose_p = _build_grasp_pose_4x4(pre_p, z_u, x_u)
                            proposals.append(
                                AffordanceProposal(
                                    affordance_type="grasp_body",
                                    target_part="body",
                                    approach_mode="top_down",
                                    grasp_xyz_m=(round(px_m, 5), round(py_m, 5), round(gz_p, 5)),
                                    safe_top_reference_xyz_m=(round(px_m, 5), round(py_m, 5), round(loc_top, 5)),
                                    pregrasp_xyz_m=(round(pre_p[0], 5), round(pre_p[1], 5), round(pre_p[2], 5)),
                                    jaw_yaw_rad=min_yaw,
                                    required_jaw_width_m=float(min(eff_max_jaw_m, loc_w + 0.012)),
                                    clearance_m=float(pad_nb_clr),
                                    table_clearance_m=float(gz_p - support_z),
                                    score=float(pad_nb_clr + 0.28 + ext_scores.get("body", 0.0) * 0.20),
                                    reason="reach_aware_proximal_level_grasp_certified",
                                    entity_center_xy_m=(float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])),
                                    grasp_offset_from_center_xy_m=(
                                        round(px_m - float(geom.centroid_xyz_m[0]), 5),
                                        round(py_m - float(geom.centroid_xyz_m[1]), 5),
                                    ),
                                    grasp_mode="thin_edge_pinch" if is_thin_or_flat else "body_top_down",
                                    approach_axis_xyz=(0.0, 0.0, -1.0),
                                    grasp_pose_4x4=g_pose_p,
                                    pregrasp_pose_4x4=p_pose_p,
                                    top_surface_z_m=float(max(loc_top, gz_p)),
                                    pinch_z_m=float(gz_p),
                                    grasp_depth_below_top_m=round(max(0.0, float(max(loc_top, gz_p)) - float(gz_p)), 6),
                                    base_contact_xy_m=geom.base_contact_xy_m,
                                    standing_axis_xyz=geom.standing_axis_xyz,
                                    parallax_corrected=False,
                                    reach_mode="vertical_proximal",
                                    support_clearance_m=round(float(pad_sup_clr), 5),
                                )
                            )
                            prox_added += 1

                    # Stage B: Table-safe tilted 6-DoF approach cone (`tilted_approach`)
                    if max_tilt > 0.02:
                        # Anchor candidates: entity center (parallax-corrected if tall) + optional proximal shaft anchor for elongated objects
                        anchors_xy: list[tuple[float, float, bool]] = []
                        c_gx, c_gy = float(geom.top_centroid_xyz_m[0]), float(geom.top_centroid_xyz_m[1])
                        if parallax_correction and geom.parallax_corrected:
                            from evidencescene.spatial_relations import _shaft_xy_at_z

                            sh_a = _shaft_xy_at_z(geom, _safe_pinch_z_for_local_top(float(geom.top_z_m)))
                            if sh_a is not None:
                                c_gx, c_gy = float(sh_a[0]), float(sh_a[1])
                        anchors_xy.append((c_gx, c_gy, True))
                        # For elongated objects (utensils/handles), also allow an inset proximal shaft anchor
                        if is_elongated_reach:
                            r_min_ent = float(np.min(er_all))
                            prox_ord = np.argsort(er_all)
                            for pi in prox_ord[:40]:
                                ax_p, ay_p = float(ewx[pi]), float(ewy[pi])
                                if float(er_all[pi]) < r_min_ent + 0.012:
                                    continue
                                d_lp = np.hypot(ewx - ax_p, ewy - ay_p)
                                loc_m_p = d_lp <= 0.012
                                if int(np.sum(loc_m_p)) >= 4 and math.hypot(ax_p - c_gx, ay_p - c_gy) >= 0.025:
                                    ax_pm = float(np.mean(ewx[loc_m_p]))
                                    ay_pm = float(np.mean(ewy[loc_m_p]))
                                    anchors_xy.append((ax_pm, ay_pm, False))
                                    break

                        for ax_c, ay_c, is_center_anchor in anchors_xy:
                            r_a = math.hypot(ax_c - bx_r, ay_c - by_r)
                            if r_a < 1e-4:
                                continue
                            sin_req = (r_a - r_vmax) / eff_wrist_tcp
                            if sin_req > math.sin(max_tilt) + 1e-6:
                                continue
                            u_rad = np.array([(ax_c - bx_r) / r_a, (ay_c - by_r) / r_a], dtype=np.float64)
                            u_ortho = np.array([-u_rad[1], u_rad[0]], dtype=np.float64)
                            d_loc_a = np.hypot(ewx - ax_c, ewy - ay_c)
                            loc_m_a = d_loc_a <= 0.018
                            loc_top_a = float(np.percentile(ewz[loc_m_a], 90)) if np.any(loc_m_a) else float(geom.top_z_m)
                            gz_a = _safe_pinch_z_for_local_top(loc_top_a)
                            if _near_forbidden((ax_c, ay_c, gz_a)):
                                continue

                            theta_lo = max(0.08, math.asin(max(0.0, min(0.999, sin_req))) + 0.03)
                            theta_lo = min(theta_lo, max_tilt)
                            theta_grid = sorted(
                                {
                                    round(theta_lo, 4),
                                    round(min(max_tilt, theta_lo + 0.08), 4),
                                    round(max_tilt, 4),
                                }
                            )
                            # Candidate jaw axes: STRICTLY prefer jaw axis orthogonal to radial tilt (`x_ax_z == 0`, level fingers!)
                            jaw_cands = [
                                (u_ortho, True),  # strictly orthogonal to tilt -> zero finger Z-skew!
                                (min_u, False),   # object's narrow axis (only accepted if 3D pad check clears table + engages object!)
                            ]
                            found_tilt_for_anchor = False
                            for theta in theta_grid:
                                if found_tilt_for_anchor:
                                    break
                                st_h, ct_h = math.sin(theta), math.cos(theta)
                                z_ax_c = (float(st_h * u_rad[0]), float(st_h * u_rad[1]), float(-ct_h))
                                # Verify wrist actually pulls inside r_vertical_max_m
                                w_x = ax_c - eff_wrist_tcp * z_ax_c[0]
                                w_y = ay_c - eff_wrist_tcp * z_ax_c[1]
                                r_wrist = math.hypot(w_x - bx_r, w_y - by_r)
                                if r_wrist > r_vmax + 1e-4:
                                    continue

                                for j_xy, is_ortho_jaw in jaw_cands:
                                    loc_w_j = _local_cross_width(np.array([ax_c, ay_c], dtype=np.float64), j_xy)
                                    if loc_w_j > eff_max_jaw_m - 0.004:
                                        continue
                                    # Try deepest bite first; for thin objects, also allow raising pinch Z slightly
                                    # inside the object's observed height to clear tilted finger-pad width above table
                                    gz_cands = [gz_a]
                                    if (loc_top_a - support_z) <= 0.035:
                                        z_pad_lift = support_z + 0.0025 + 0.007 * abs(st_h) + 0.002 * abs(ct_h)
                                        gz_alt = min(loc_top_a - 0.0015, max(gz_a, z_pad_lift))
                                        if gz_alt > gz_a + 0.0005 and gz_alt <= loc_top_a - 0.001:
                                            gz_cands.append(float(gz_alt))
                                    pad_hit = None
                                    for gz_try in gz_cands:
                                        if _near_forbidden((ax_c, ay_c, gz_try)):
                                            continue
                                        pad_ok, pad_sup_clr, pad_nb_clr, x_u, z_u, _ = _evaluate_6dof_finger_pads_world(
                                            (ax_c, ay_c, gz_try),
                                            z_ax_c,
                                            (float(j_xy[0]), float(j_xy[1]), 0.0),
                                            open_jaw_span_m=eff_open_span,
                                            closed_jaw_span_m=loc_w_j,
                                            finger_thickness_m=finger_thickness_m,
                                            finger_pad_length_m=eff_pad_len,
                                            support_plane_z_m=support_z,
                                            entity_mask=entity_mask,
                                            zmax=zmax,
                                            gx0=gx0,
                                            gy0=gy0,
                                            pitch_m=pitch,
                                            obs_xy=obs_xy,
                                        )
                                        if pad_ok:
                                            pad_hit = (gz_try, pad_sup_clr, pad_nb_clr, x_u, z_u)
                                            break
                                    if pad_hit is None:
                                        continue
                                    gz_sel, pad_sup_clr, pad_nb_clr, x_u, z_u = pad_hit
                                    end_dist = max(0.025, (loc_top_a + 0.022 - gz_sel) / max(0.25, -z_u[2]))
                                    pre_dist = max(float(approach_height_m), end_dist + 0.045)
                                    pre_t = (
                                        float(ax_c - pre_dist * z_u[0]),
                                        float(ay_c - pre_dist * z_u[1]),
                                        float(gz_sel - pre_dist * z_u[2]),
                                    )
                                    end_t = (
                                        float(ax_c - end_dist * z_u[0]),
                                        float(ay_c - end_dist * z_u[1]),
                                        float(gz_sel - end_dist * z_u[2]),
                                    )
                                    app_t = self.evaluator.assess_approach_clearance(
                                        pre_t,
                                        end_t,
                                        cursor=rec.cursor,
                                        decision_ns=decision_ns,
                                        decision_clock_id=decision_clock_id,
                                        maximum_age_ns=maximum_age_ns,
                                        corridor_radius_m=0.018,
                                        step_m=0.020,
                                        safety_margin_m=0.010,
                                    )
                                    if app_t.decision != "clear":
                                        continue
                                    if best_approach is None:
                                        best_approach = app_t
                                    g_pose_t = _build_grasp_pose_4x4((ax_c, ay_c, gz_sel), z_u, x_u)
                                    p_pose_t = _build_grasp_pose_4x4(pre_t, z_u, x_u)
                                    ortho_bonus = 0.06 if is_ortho_jaw else 0.0
                                    center_bonus = 0.04 if is_center_anchor else 0.0
                                    proposals.append(
                                        AffordanceProposal(
                                            affordance_type="grasp_body",
                                            target_part="body",
                                            approach_mode="tilted_6dof",
                                            grasp_xyz_m=(round(ax_c, 5), round(ay_c, 5), round(gz_sel, 5)),
                                            safe_top_reference_xyz_m=(round(ax_c, 5), round(ay_c, 5), round(loc_top_a, 5)),
                                            pregrasp_xyz_m=(round(pre_t[0], 5), round(pre_t[1], 5), round(pre_t[2], 5)),
                                            jaw_yaw_rad=float(math.atan2(x_u[1], x_u[0])),
                                            required_jaw_width_m=float(min(eff_max_jaw_m, loc_w_j + 0.012)),
                                            clearance_m=float(pad_nb_clr),
                                            table_clearance_m=float(gz_sel - support_z),
                                            score=float(
                                                pad_nb_clr
                                                + ortho_bonus
                                                + center_bonus
                                                + 0.10
                                                - 0.08 * theta
                                                + ext_scores.get("body", 0.0) * 0.20
                                            ),
                                            reason="reach_aware_tilted_6dof_grasp_certified",
                                            entity_center_xy_m=(float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])),
                                            grasp_offset_from_center_xy_m=(
                                                round(ax_c - float(geom.centroid_xyz_m[0]), 5),
                                                round(ay_c - float(geom.centroid_xyz_m[1]), 5),
                                            ),
                                            grasp_mode="tilted_approach",
                                            approach_axis_xyz=(round(z_u[0], 6), round(z_u[1], 6), round(z_u[2], 6)),
                                            grasp_pose_4x4=g_pose_t,
                                            pregrasp_pose_4x4=p_pose_t,
                                            top_surface_z_m=float(max(loc_top_a, gz_sel)),
                                            pinch_z_m=float(gz_sel),
                                            grasp_depth_below_top_m=round(max(0.0, float(max(loc_top_a, gz_sel)) - float(gz_sel)), 6),
                                            base_contact_xy_m=geom.base_contact_xy_m,
                                            standing_axis_xyz=geom.standing_axis_xyz,
                                            parallax_corrected=bool(parallax_correction and geom.parallax_corrected),
                                            reach_mode="tilted_approach",
                                            support_clearance_m=round(float(pad_sup_clr), 5),
                                        )
                                    )
                                    found_tilt_for_anchor = True
                                    break
            reach_metrics["filtered_out_by_reach_count"] = int(reach_filtered_count)

        # 5. Populate explicit 6-DoF grasp_pose_4x4 / pregrasp_pose_4x4 and run optional ClearanceField neighbor check
        neighbor_blocked_count = 0
        clearance_checked = False
        if proposals:
            if check_neighbor_clearance and clearance_field is not None and hasattr(clearance_field, "evaluate_grasp_proposals_clearance"):
                cf_inputs = []
                for pr in proposals:
                    if pr.grasp_pose_4x4 is not None:
                        j_ax = (
                            float(pr.grasp_pose_4x4[0][0]),
                            float(pr.grasp_pose_4x4[1][0]),
                            float(pr.grasp_pose_4x4[2][0]),
                        )
                    elif pr.approach_mode == "side_radial" and abs(pr.approach_axis_xyz[2]) < 0.2:
                        j_ax = (0.0, 0.0, 1.0)
                    else:
                        j_ax = (math.cos(pr.jaw_yaw_rad), math.sin(pr.jaw_yaw_rad), 0.0)
                    cf_inputs.append(
                        {
                            "grasp_xyz_m": pr.grasp_xyz_m,
                            "pregrasp_xyz_m": pr.pregrasp_xyz_m,
                            "jaw_axis_xyz": j_ax,
                            "approach_axis_xyz": pr.approach_axis_xyz,
                            "required_jaw_width_m": pr.required_jaw_width_m,
                            "finger_thickness_m": float(finger_thickness_m),
                            "grasp_mode": pr.grasp_mode,
                        }
                    )
                cf_results = clearance_field.evaluate_grasp_proposals_clearance(
                    cf_inputs,
                    field_version=clearance_field_version,
                    exclude_entity_obb=resolved_obb,
                    exclude_bounds_xyz=geom.bounds_xyz_m,
                    support_plane_z_m=support_z,
                    support_clearance_margin_m=min(0.012, max(0.004, float(min_support_clearance_m) - 0.002)),
                    robot_link_capsules_world=robot_link_capsules_world,
                )
                clearance_checked = any(dec != "unchecked" for dec, _ in cf_results)
            else:
                cf_results = [("unchecked", None) for _ in proposals]

            enriched: list[AffordanceProposal] = []
            for pr, (nc_dec, nc_clr) in zip(proposals, cf_results):
                if nc_dec == "blocked":
                    neighbor_blocked_count += 1
                    continue
                if pr.grasp_pose_4x4 is not None and pr.pregrasp_pose_4x4 is not None:
                    g_pose = pr.grasp_pose_4x4
                    p_pose = pr.pregrasp_pose_4x4
                else:
                    if pr.approach_mode == "side_radial" and abs(pr.approach_axis_xyz[2]) < 0.2:
                        j_ax = (0.0, 0.0, 1.0)
                    else:
                        j_ax = (math.cos(pr.jaw_yaw_rad), math.sin(pr.jaw_yaw_rad), 0.0)
                    g_pose = _build_grasp_pose_4x4(pr.grasp_xyz_m, pr.approach_axis_xyz, j_ax)
                    p_pose = _build_grasp_pose_4x4(pr.pregrasp_xyz_m, pr.approach_axis_xyz, j_ax)
                # Prefer positively clearance-verified proposals over unknown-neighbor proposals
                nc_bonus = 0.05 if nc_dec == "clear" else (-0.03 if nc_dec == "unknown" else 0.0)
                eff_clr = float(min(pr.clearance_m, nc_clr)) if nc_clr is not None else float(pr.clearance_m)
                pinch_z_val = float(pr.grasp_xyz_m[2])
                raw_top_z = (
                    float(pr.top_surface_z_m)
                    if pr.top_surface_z_m is not None
                    else float(max(pr.safe_top_reference_xyz_m[2], pinch_z_val))
                )
                top_z_val = max(round(raw_top_z, 6), pinch_z_val)
                depth_below_val = round(max(0.0, top_z_val - pinch_z_val), 6)
                eff_sup_clr = (
                    round(float(pr.support_clearance_m), 5)
                    if pr.support_clearance_m is not None
                    else round(max(0.0, float(pr.table_clearance_m)), 5)
                )
                enriched.append(
                    AffordanceProposal(
                        affordance_type=pr.affordance_type,
                        target_part=pr.target_part,
                        approach_mode=pr.approach_mode,
                        grasp_xyz_m=pr.grasp_xyz_m,
                        safe_top_reference_xyz_m=pr.safe_top_reference_xyz_m,
                        pregrasp_xyz_m=pr.pregrasp_xyz_m,
                        jaw_yaw_rad=pr.jaw_yaw_rad,
                        required_jaw_width_m=pr.required_jaw_width_m,
                        clearance_m=eff_clr,
                        table_clearance_m=pr.table_clearance_m,
                        score=float(pr.score + nc_bonus),
                        reason=pr.reason,
                        entity_center_xy_m=pr.entity_center_xy_m,
                        grasp_offset_from_center_xy_m=pr.grasp_offset_from_center_xy_m,
                        grasp_mode=pr.grasp_mode,
                        approach_axis_xyz=pr.approach_axis_xyz,
                        grasp_frame_convention=GRASP_FRAME_CONVENTION,
                        grasp_pose_4x4=g_pose,
                        pregrasp_pose_4x4=p_pose,
                        neighbor_clearance_decision=nc_dec,
                        neighbor_clearance_m=round(float(nc_clr), 5) if nc_clr is not None else None,
                        top_surface_z_m=top_z_val,
                        pinch_z_m=pinch_z_val,
                        grasp_depth_below_top_m=depth_below_val,
                        base_contact_xy_m=(
                            pr.base_contact_xy_m if pr.base_contact_xy_m is not None else geom.base_contact_xy_m
                        ),
                        standing_axis_xyz=(
                            pr.standing_axis_xyz if pr.standing_axis_xyz is not None else geom.standing_axis_xyz
                        ),
                        parallax_corrected=bool(pr.parallax_corrected),
                        reach_mode=str(pr.reach_mode or "vertical_center"),
                        support_clearance_m=eff_sup_clr,
                        wall_thickness_m=pr.wall_thickness_m,
                        rim_tangent_xyz=pr.rim_tangent_xyz,
                        radial_inward_normal_xyz=pr.radial_inward_normal_xyz,
                    )
                )
            proposals = enriched

        if reach_constrained:
            _reach_rank = {"vertical_center": 0, "vertical_proximal": 1, "tilted_approach": 2}
            proposals.sort(key=lambda p: (_reach_rank.get(p.reach_mode, 3), -p.score))
        else:
            proposals.sort(key=lambda p: p.score, reverse=True)
        if proposals:
            top_prop = proposals[0]
            if publish_anchors:
                self.evaluator.set_entity_affordance_anchors(
                    entity_id,
                    [
                        MeasuredAffordanceAnchor(
                            anchor_id=f"{entity_id}:{top_prop.affordance_type}:grasp",
                            entity_id=str(entity_id),
                            kind=str(top_prop.affordance_type),
                            world_xyz_m=top_prop.grasp_xyz_m,
                            cursor=rec.cursor,
                            metadata={"target_part": top_prop.target_part, "grasp_mode": top_prop.grasp_mode, "score": round(float(top_prop.score), 4)},
                        ),
                        MeasuredAffordanceAnchor(
                            anchor_id=f"{entity_id}:{top_prop.affordance_type}:pregrasp",
                            entity_id=str(entity_id),
                            kind=f"{top_prop.affordance_type}_approach",
                            world_xyz_m=top_prop.pregrasp_xyz_m,
                            cursor=rec.cursor,
                            metadata={"target_part": top_prop.target_part, "grasp_mode": top_prop.grasp_mode, "score": round(float(top_prop.score), 4)},
                        ),
                    ],
                )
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
                reason=f"{top_prop.affordance_type}_affordance_certified",
                metrics={
                    **fresh_metrics,
                    **prior_verdict.metrics,
                    **(g_verdict.metrics if g_verdict is not None else {}),
                    "rim_radius_m": hollow.rim_radius_m if hollow is not None else None,
                    "handle_detected": bool(handle is not None and handle.is_detected),
                    "tapered_neck_detected": bool(neck is not None and neck.is_tapered),
                    "avoid_parts": sorted(blocked_parts),
                    "neighbor_clearance_checked": clearance_checked,
                    "neighbor_blocked_count": neighbor_blocked_count,
                    "grasp_frame_convention": GRASP_FRAME_CONVENTION,
                    "base_contact_xy_m": list(geom.base_contact_xy_m) if geom.base_contact_xy_m is not None else None,
                    "standing_axis_xyz": list(geom.standing_axis_xyz) if geom.standing_axis_xyz is not None else None,
                    "parallax_corrected": bool(top_prop.parallax_corrected),
                    "reach_mode": top_prop.reach_mode,
                    "support_clearance_m": top_prop.support_clearance_m,
                    "wall_thickness_m": top_prop.wall_thickness_m,
                    "rim_tangent_xyz": list(top_prop.rim_tangent_xyz) if top_prop.rim_tangent_xyz is not None else None,
                    "radial_inward_normal_xyz": (
                        list(top_prop.radial_inward_normal_xyz) if top_prop.radial_inward_normal_xyz is not None else None
                    ),
                    **reach_metrics,
                    **isolation_metrics,
                },
                protruding_handle=handle,
                tapered_neck=neck,
                ungraspable_exceeds_jaw_width=False,
                grasp_frame_convention=GRASP_FRAME_CONVENTION,
            )

        # If reach-constrained and valid vertical proposals were filtered out solely by reach — OR target
        # exceeds vertical reach while fitting inside max_jaw_width_m — fail closed with `decision="unreachable"`
        # BEFORE jaw-width fallback.
        if (
            reach_constrained
            and neighbor_blocked_count == 0
            and (
                reach_filtered_count > 0
                or (ent_r_ctr > r_vmax - 1e-4 and float(geom.minor_width_m) <= float(eff_max_jaw_m) - 0.002)
            )
        ):
            return AffordanceQueryVerdict(
                decision="unreachable",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=geom,
                hollow_rim=hollow,
                prior_consistency=prior_verdict,
                proposals=(),
                approach_clearance=best_approach,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="no_reachable_table_safe_grasp_within_workspace_envelope",
                missing_evidence=(),
                metrics={
                    **fresh_metrics,
                    **prior_verdict.metrics,
                    "grasp_frame_convention": GRASP_FRAME_CONVENTION,
                    "base_contact_xy_m": list(geom.base_contact_xy_m) if geom.base_contact_xy_m is not None else None,
                    "standing_axis_xyz": list(geom.standing_axis_xyz) if geom.standing_axis_xyz is not None else None,
                    **reach_metrics,
                    **isolation_metrics,
                },
                protruding_handle=handle,
                tapered_neck=neck,
                ungraspable_exceeds_jaw_width=False,
                grasp_frame_convention=GRASP_FRAME_CONVENTION,
            )

        # Explicit jaw-width overflow verdict when caller passed max_jaw_width_m and ZERO modes fit
        if strict_jaw_gate and saw_jaw_width_overflow and neighbor_blocked_count == 0 and not blocked_parts:
            return AffordanceQueryVerdict(
                decision="insufficient_grasp_geometry",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=geom,
                hollow_rim=hollow,
                prior_consistency=prior_verdict,
                proposals=(),
                approach_clearance=g_verdict.approach_clearance if g_verdict is not None else None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="ungraspable_exceeds_jaw_width",
                missing_evidence=(),
                metrics={
                    **fresh_metrics,
                    **prior_verdict.metrics,
                    "max_jaw_width_m": float(eff_max_jaw_m),
                    "measured_minor_width_m": round(float(geom.minor_width_m), 5),
                    "measured_height_m": round(float(geom.height_m), 5),
                    "grasp_frame_convention": GRASP_FRAME_CONVENTION,
                    **isolation_metrics,
                },
                protruding_handle=handle,
                tapered_neck=neck,
                ungraspable_exceeds_jaw_width=True,
                grasp_frame_convention=GRASP_FRAME_CONVENTION,
            )

        if neighbor_blocked_count > 0:
            return AffordanceQueryVerdict(
                decision="blocked",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=geom,
                hollow_rim=hollow,
                prior_consistency=prior_verdict,
                proposals=(),
                approach_clearance=best_approach,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="all_grasp_proposals_blocked_by_neighbors",
                missing_evidence=(),
                metrics={
                    **fresh_metrics,
                    **prior_verdict.metrics,
                    "neighbor_clearance_checked": clearance_checked,
                    "neighbor_blocked_count": neighbor_blocked_count,
                    "grasp_frame_convention": GRASP_FRAME_CONVENTION,
                    "base_contact_xy_m": list(geom.base_contact_xy_m) if geom.base_contact_xy_m is not None else None,
                    "standing_axis_xyz": list(geom.standing_axis_xyz) if geom.standing_axis_xyz is not None else None,
                    "parallax_corrected": False,
                    **isolation_metrics,
                },
                protruding_handle=handle,
                tapered_neck=neck,
                ungraspable_exceeds_jaw_width=False,
                grasp_frame_convention=GRASP_FRAME_CONVENTION,
            )

        if reach_constrained and (reach_filtered_count > 0 or ent_r_ctr > r_vmax - 1e-4):
            return AffordanceQueryVerdict(
                decision="unreachable",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=geom,
                hollow_rim=hollow,
                prior_consistency=prior_verdict,
                proposals=(),
                approach_clearance=best_approach,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="no_reachable_table_safe_grasp_within_workspace_envelope",
                missing_evidence=(),
                metrics={
                    **fresh_metrics,
                    **prior_verdict.metrics,
                    "grasp_frame_convention": GRASP_FRAME_CONVENTION,
                    "base_contact_xy_m": list(geom.base_contact_xy_m) if geom.base_contact_xy_m is not None else None,
                    "standing_axis_xyz": list(geom.standing_axis_xyz) if geom.standing_axis_xyz is not None else None,
                    **reach_metrics,
                    **isolation_metrics,
                },
                protruding_handle=handle,
                tapered_neck=neck,
                ungraspable_exceeds_jaw_width=False,
                grasp_frame_convention=GRASP_FRAME_CONVENTION,
            )

        # No certified proposal survived (e.g., forbidden parts excluded rim/body and handle is occluded)
        if blocked_parts:
            return AffordanceQueryVerdict(
                decision="unknown",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=geom,
                hollow_rim=hollow,
                prior_consistency=prior_verdict,
                proposals=(),
                approach_clearance=g_verdict.approach_clearance if g_verdict is not None else None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason=f"no_allowed_graspable_part_visible_given_avoid_parts:{','.join(sorted(blocked_parts))}",
                missing_evidence=(f"unoccluded_safe_part:{entity_id}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"unoccluded_safe_part:{entity_id}",),
                    target_entity_id=entity_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        geom.centroid_xyz_m[0],
                        geom.centroid_xyz_m[1],
                        geom.top_z_m + 0.22,
                    ),
                    reason="No allowed functional part (e.g., handle) is observable from current views; inspect around the object before grasping.",
                ),
                metrics={**fresh_metrics, **prior_verdict.metrics, "avoid_parts": sorted(blocked_parts)},
                protruding_handle=handle,
                tapered_neck=neck,
            )

        return AffordanceQueryVerdict(
            decision=g_verdict.decision if g_verdict is not None else "blocked",
            entity_id=entity_id,
            intent=intent,
            entity_geometry=geom,
            hollow_rim=hollow,
            prior_consistency=prior_verdict,
            proposals=(),
            approach_clearance=g_verdict.approach_clearance if g_verdict is not None else None,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=g_verdict.reason if g_verdict is not None else "no_feasible_affordance_proposal",
            missing_evidence=g_verdict.missing_evidence if g_verdict is not None else (),
            reobservation_hint=g_verdict.reobservation_hint if g_verdict is not None else None,
            metrics={**fresh_metrics, **prior_verdict.metrics, **(g_verdict.metrics if g_verdict is not None else {})},
            protruding_handle=handle,
            tapered_neck=neck,
        )

    def discover_prior_consistent_candidates(
        self,
        prior_label_or_spec_id: str | None = None,
        *,
        prior_spec: ObjectAffordanceSpec | None = None,
        exclude_xy_m: Sequence[tuple[float, float]] = (),
        exclude_radius_m: float = 0.065,
        exclude_registered_regions: bool = True,
        cursor: SceneCursor | None = None,
        pitch_m: float = 0.004,
        min_height_m: float = 0.020,
        max_candidates: int = 8,
    ) -> list[PriorConsistentCandidate3D]:
        """Segment tabletop 3D foreground clusters and return those physically consistent with a prior.

        Purely geometric and oracle-free: enables upstream orchestrators (e.g., SIRA) to
        run evidence-guided visual re-verification or closed-loop recovery when an initial
        VLM grounding triggers a ``prior_consistency.status == "conflict"``.
        """
        rec = self.evaluator._resolve_record(cursor)
        spec = prior_spec if prior_spec is not None else self.registry.resolve(prior_label_or_spec_id)
        if rec is None or spec is None:
            return []

        primary_cam = self.evaluator._select_primary_camera(rec)
        primary_view = rec.views[primary_cam]
        first_region = next(iter(self.evaluator._regions.values()), None)
        support_z = (
            first_region.support_plane_z_m
            if first_region is not None
            else estimate_support_plane_z(
                primary_view.depth_to_world()[primary_view.effective_valid_mask()],
                workspace_xy=self.evaluator._workspace_bounds_xy_m,
            )
        )

        x0, x1, y0, y1 = self.evaluator._workspace_bounds_xy_m
        nx = max(16, int(np.ceil((x1 - x0) / pitch_m)))
        ny = max(16, int(np.ceil((y1 - y0) / pitch_m)))
        zmax = np.full((nx, ny), -np.inf, dtype=np.float64)
        obs = np.zeros((nx, ny), dtype=bool)
        for view in rec.views.values():
            pw = view.depth_to_world()
            val = view.effective_valid_mask()
            if not val.any():
                continue
            pts = pw[val]
            in_ws = (
                (pts[:, 0] >= x0)
                & (pts[:, 0] < x1)
                & (pts[:, 1] >= y0)
                & (pts[:, 1] < y1)
                & (pts[:, 2] >= support_z - 0.02)
                & (pts[:, 2] <= support_z + 0.30)
            )
            pts = pts[in_ws]
            if len(pts) == 0:
                continue
            ix = np.clip(((pts[:, 0] - x0) / pitch_m).astype(np.int32), 0, nx - 1)
            iy = np.clip(((pts[:, 1] - y0) / pitch_m).astype(np.int32), 0, ny - 1)
            np.maximum.at(zmax, (ix, iy), pts[:, 2])
            obs[ix, iy] = True

        fg = obs & (zmax > support_z + min_height_m)
        if exclude_registered_regions:
            gx_grid = x0 + (np.arange(nx) + 0.5) * pitch_m
            gy_grid = y0 + (np.arange(ny) + 0.5) * pitch_m
            GX, GY = np.meshgrid(gx_grid, gy_grid, indexing="ij")
            for reg in self.evaluator._regions.values():
                if ":" in reg.region_id:
                    continue
                rx0, rx1, ry0, ry1 = reg.outer_bounds_xy_m
                fg &= ~((GX >= rx0 - 0.015) & (GX <= rx1 + 0.015) & (GY >= ry0 - 0.015) & (GY <= ry1 + 0.015))

        if not fg.any():
            return []

        # Morphological closing slightly bridges sparse depth pixels without merging distinct objects
        grouped = ndimage.binary_dilation(fg, iterations=1)
        labels, n_comp = ndimage.label(grouped)
        candidates: list[PriorConsistentCandidate3D] = []
        mobile_cam = self.evaluator._select_mobile_camera_id(rec)

        for cid in range(1, n_comp + 1):
            comp_mask = (labels == cid) & fg
            if int(comp_mask.sum()) < 14:
                continue
            ixs, iys = np.where(comp_mask)
            cx = float(np.median(x0 + (ixs + 0.5) * pitch_m))
            cy = float(np.median(y0 + (iys + 0.5) * pitch_m))
            cz = float(np.percentile(zmax[ixs, iys], 85))
            if any(float(np.hypot(cx - ex, cy - ey)) < exclude_radius_m for ex, ey in exclude_xy_m):
                continue

            geom, (lzmax, _, lmask, lgx0, lgy0) = reconstruct_entity_geometry_from_rgbd(
                list(rec.views.values()),
                entity_id=f"cand_{cid}",
                seed_world_xyz_m=(cx, cy, cz),
                support_plane_z_m=support_z,
                search_radius_m=0.13,
                pitch_m=0.003,
            )
            if geom is None:
                continue
            hollow = detect_hollow_rim_geometry(
                lzmax, lmask, gx0=lgx0, gy0=lgy0, pitch_m=0.003, support_plane_z_m=support_z
            )
            p_verdict = check_prior_consistency(geom, spec, hollow_rim=hollow)
            if p_verdict.status != "consistent":
                continue

            # Score by closeness to the midpoint of the prior's expected height & footprint ranges
            err = 0.0
            if spec.height_range_m is not None:
                h_mid = 0.5 * (spec.height_range_m[0] + spec.height_range_m[1])
                h_half = max(0.015, 0.5 * (spec.height_range_m[1] - spec.height_range_m[0]))
                err += abs(geom.height_m - h_mid) / h_half
            if spec.minor_width_range_m is not None:
                w_mid = 0.5 * (spec.minor_width_range_m[0] + spec.minor_width_range_m[1])
                w_half = max(0.015, 0.5 * (spec.minor_width_range_m[1] - spec.minor_width_range_m[0]))
                err += abs(geom.minor_width_m - w_mid) / w_half
            if spec.major_length_range_m is not None:
                l_mid = 0.5 * (spec.major_length_range_m[0] + spec.major_length_range_m[1])
                l_half = max(0.015, 0.5 * (spec.major_length_range_m[1] - spec.major_length_range_m[0]))
                err += abs(geom.major_length_m - l_mid) / l_half
            score = float(1.0 / (1.0 + err))

            # Pick an actual observed foreground pixel on the candidate's surface in primary_view
            # (avoids 1px oblique top-rim overshoot onto background behind the object!)
            p_pw = primary_view.depth_to_world()
            p_val = primary_view.effective_valid_mask()
            on_obj = (
                p_val
                & (np.hypot(p_pw[..., 0] - geom.centroid_xyz_m[0], p_pw[..., 1] - geom.centroid_xyz_m[1]) <= max(0.035, 0.5 * geom.major_length_m))
                & (p_pw[..., 2] >= support_z + 0.015)
            )
            if on_obj.any():
                ov, ou = np.where(on_obj)
                target_pt = np.asarray(geom.top_centroid_xyz_m, dtype=np.float64)
                d_surf = np.linalg.norm(p_pw[ov, ou] - target_pt, axis=1)
                best_idx = int(np.argmin(d_surf))
                uv = (
                    int(np.clip(int(ou[best_idx]), self.evaluator.patch_radius, primary_view.image_width - self.evaluator.patch_radius - 1)),
                    int(np.clip(int(ov[best_idx]), self.evaluator.patch_radius, primary_view.image_height - self.evaluator.patch_radius - 1)),
                )
            else:
                u, v, _ = primary_view.project_world_to_pixel(geom.top_centroid_xyz_m)
                uv = (
                    int(np.clip(round(u), self.evaluator.patch_radius, primary_view.image_width - self.evaluator.patch_radius - 1)),
                    int(np.clip(round(v), self.evaluator.patch_radius, primary_view.image_height - self.evaluator.patch_radius - 1)),
                )
            hint = ReobservationHint(
                missing_evidence=(f"visual_identity_reverification:{spec.spec_id}",),
                target_entity_id=f"cand_{cid}",
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=mobile_cam,
                recommended_viewpoint_xyz_m=(
                    geom.top_centroid_xyz_m[0],
                    geom.top_centroid_xyz_m[1],
                    geom.top_z_m + 0.18,
                ),
                reason=f"Physically consistent 3D tabletop candidate for {spec.spec_id}; inspect close-up to confirm identity.",
            )
            candidates.append(
                PriorConsistentCandidate3D(
                    candidate_id=f"cand_{cid}",
                    camera_id=primary_cam,
                    pixel_uv=uv,
                    world_xyz_m=geom.top_centroid_xyz_m,
                    entity_geometry=geom,
                    hollow_rim=hollow,
                    prior_consistency=p_verdict,
                    reobservation_hint=hint,
                    score=score,
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:max_candidates]

    def project_active_entities(
        self,
        camera_obs: CalibratedCameraObservation,
        *,
        include_affordances: bool = True,
        query_points_xyz_m: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
        cursor: SceneCursor | None = None,
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.025,
        occluder_margin_m: float = 0.020,
        patch_radius_px: int = 1,
    ) -> ActiveEntitiesProjection:
        """Delegate pure-geometry 2D projection to the underlying ``SpatialRelationEvaluator``."""
        return self.evaluator.project_active_entities(
            camera_obs,
            include_affordances=include_affordances,
            query_points_xyz_m=query_points_xyz_m,
            cursor=cursor,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            occluder_margin_m=occluder_margin_m,
            patch_radius_px=patch_radius_px,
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
    "PriorConsistentCandidate3D",
    "PrismaticArticulationVerdict",
    "ProtrudingHandleGeometry3D",
    "RevoluteArticulationVerdict",
    "TaperedNeckGeometry3D",
    "check_prior_consistency",
    "default_catalog_path",
    "detect_hollow_rim_geometry",
    "detect_protruding_handle_geometry",
    "detect_tapered_neck_geometry",
    "estimate_local_surface_normal_3d",
    "estimate_local_surface_normal_xy",
    "project_2d_part_hints_to_3d",
]
