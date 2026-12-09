"""Pure-stdlib Layer-0 algebraic query specs for Clearance, Verification, and Precision Metrology.

Replaces string-switched megamethods and untyped ``**options`` kwargs with closed, strongly-typed
frozen dataclass unions so future capabilities add new Spec types without mutating SDK signatures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

from evidencescene.protocol.types import SceneCursor


def _freeze_mappings(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): _freeze_mappings(v) for k, v in obj.items()})
    if isinstance(obj, tuple):
        return tuple(_freeze_mappings(v) for v in obj)
    if isinstance(obj, list):
        return [_freeze_mappings(v) for v in obj]
    return obj

_ALLOWED_UNKNOWN_POLICIES: frozenset[str] = frozenset({"conservative", "allow_unknown_with_ratio"})
_DEFAULT_LIFT_FIXED_ROLES: tuple[str, ...] = (
    "fixed",
    "fixed_world",
    "head",
    "overhead",
    "static",
    "overview",
    "side",
    "third_person",
)
_DEFAULT_TOOL_TIP_ROLES: tuple[str, ...] = ("tool_facing", "wrist", "eye_in_hand")


def _req_finite(name: str, val: Any) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _req_pos(name: str, val: Any) -> float:
    f = _req_finite(name, val)
    if f <= 0.0:
        raise ValueError(f"{name} must be positive, got {val!r}")
    return f


def _req_nonneg(name: str, val: Any) -> float:
    f = _req_finite(name, val)
    if f < 0.0:
        raise ValueError(f"{name} must be non-negative, got {val!r}")
    return f


def _req_ratio(name: str, val: Any) -> float:
    """Validate an epistemic evidence-coverage threshold.

    Every caller of this helper is a fail-closed gate (``min_observed_free_ratio``,
    ``min_valid_fraction``, ``min_visible_envelope_fraction``,
    ``min_extent_consistency_ratio``), so ``0.0`` is rejected: it would let a caller
    disable the gate entirely and obtain a positive verdict from zero evidence.
    """
    f = _req_finite(name, val)
    if f <= 0.0 or f > 1.0:
        raise ValueError(f"{name} must be in (0.0, 1.0]; a zero threshold would disable the evidence gate, got {val!r}")
    return f


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Expected finite float, got {val!r}")
    return f


def _opt_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"Expected integer, got bool {val!r}")
    return int(val)


def _req_nonneg_int(name: str, val: Any) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a non-negative integer, got bool {val!r}")
    iv = int(val)
    if iv < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return iv


def _opt_str(val: Any) -> str | None:
    return str(val) if val is not None else None


def _opt_xyz(val: Sequence[Any] | None) -> tuple[float, float, float] | None:
    if val is None:
        return None
    if len(val) != 3:
        raise ValueError(f"Expected 3-element XYZ vector, got {val!r}")
    x, y, z = float(val[0]), float(val[1]), float(val[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"XYZ vector must be finite, got {val!r}")
    return (x, y, z)


def _norm_capsule(item: Any) -> Mapping[str, Any]:
    if hasattr(item, "to_dict") and callable(item.to_dict):
        return _freeze_mappings(dict(item.to_dict()))
    if isinstance(item, Mapping):
        return _freeze_mappings(dict(item))
    raise TypeError(f"Unsupported capsule type: {type(item).__name__}")


def _ser_capsule(item: Any) -> dict[str, Any]:
    if hasattr(item, "to_dict") and callable(item.to_dict):
        return dict(item.to_dict())
    if isinstance(item, Mapping):
        return dict(item)
    raise TypeError(f"Unsupported capsule type: {type(item).__name__}")


def _norm_tool_capsule(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            raise ValueError("tool_capsule cannot be an empty sequence; pass None to auto-resolve from RobotSpec")
        if not isinstance(val[0], (int, float)):
            return tuple(_norm_capsule(c) for c in val)
    return _norm_capsule(val)


def _ser_tool_capsule(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        if not val:
            return []
        if not isinstance(val[0], (int, float)):
            return [_ser_capsule(c) for c in val]
    return _ser_capsule(val)


def _norm_obb(val: Any) -> Any:
    if val is None or isinstance(val, str):
        return val
    if hasattr(val, "to_dict") and callable(val.to_dict):
        return _freeze_mappings(dict(val.to_dict()))
    if isinstance(val, Mapping):
        return _freeze_mappings(dict(val))
    return val


def _ser_obb(val: Any) -> Any:
    if val is None or isinstance(val, str):
        return val
    if hasattr(val, "to_dict") and callable(val.to_dict):
        return dict(val.to_dict())
    if isinstance(val, Mapping):
        return dict(val)
    return val


def _norm_opt_cursor(val: Any) -> Any:
    if val is None:
        return None
    if hasattr(val, "to_dict") and callable(val.to_dict):
        return _freeze_mappings(dict(val.to_dict()))
    if isinstance(val, Mapping):
        return _freeze_mappings(dict(val))
    raise TypeError(f"Unsupported cursor type: {type(val).__name__}")


def _ser_cursor(val: Any) -> dict[str, Any] | None:
    if val is None:
        return None
    if hasattr(val, "to_dict") and callable(val.to_dict):
        return dict(val.to_dict())
    if isinstance(val, Mapping):
        return dict(val)
    raise TypeError(f"Unsupported cursor type: {type(val).__name__}")


def _norm_se3_or_xyz(val: Any) -> Any:
    raw = val.tolist() if hasattr(val, "tolist") and callable(val.tolist) else val
    if isinstance(raw, (list, tuple)) and len(raw) == 4 and isinstance(raw[0], (list, tuple)):
        rows: list[tuple[float, float, float, float]] = []
        for row in raw:
            if not isinstance(row, (list, tuple)) or len(row) != 4:
                raise ValueError(f"Expected 4x4 SE(3) matrix with 4-element rows, got {val!r}")
            vals = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            if not all(math.isfinite(v) for v in vals):
                raise ValueError("SE(3) matrix must contain finite entries")
            rows.append(vals)
        return tuple(rows)
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        vals3 = (float(raw[0]), float(raw[1]), float(raw[2]))
        if not all(math.isfinite(v) for v in vals3):
            raise ValueError(f"3D waypoint must be finite, got {val!r}")
        return vals3
    raise ValueError(f"Expected 4x4 SE(3) matrix or 3D xyz waypoint, got {val!r}")


def _ser_waypoints(waypoints: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for wp in waypoints:
        if hasattr(wp, "tolist") and callable(wp.tolist):
            out.append(wp.tolist())
        elif isinstance(wp, (list, tuple)):
            out.append([list(r) if isinstance(r, (list, tuple)) else float(r) for r in wp])
        else:
            out.append(wp)
    return out


# ------------------------------------------------------------------
# 1. Clearance Queries (for SceneQueries.check_clearance)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class ContactCandidateBinding:
    """Binds a terminal clearance segment to one certified affordance candidate & cursor.

    Authorizes intended contact ONLY with the target entity's measured surface voxels
    strictly inside ``candidate_id``'s 3D jaw/contact envelope along its certified
    ``pregrasp -> grasp`` approach segment on ``cursor``. Transit segments, any other
    entity, target surfaces outside the envelope, unbound waypoints, and stale cursors
    remain unexcluded.
    """

    candidate_id: str
    cursor: SceneCursor
    entity_id: str | None = None

    def __post_init__(self) -> None:
        cid = str(self.candidate_id or "").strip()
        if not cid:
            raise ValueError("ContactCandidateBinding.candidate_id must be a non-empty string")
        object.__setattr__(self, "candidate_id", cid)
        if self.cursor is None:
            raise ValueError("ContactCandidateBinding.cursor is required")
        cur_obj = self.cursor if isinstance(self.cursor, SceneCursor) else SceneCursor.from_any(self.cursor)
        object.__setattr__(self, "cursor", cur_obj)
        if self.entity_id is not None:
            eid = str(self.entity_id).strip()
            object.__setattr__(self, "entity_id", eid or None)

    def to_payload(self) -> dict[str, Any]:
        return {
            "query_kind": "contact_candidate",
            "candidate_id": self.candidate_id,
            "cursor": self.cursor.to_dict(),
            "entity_id": self.entity_id,
        }

    def to_binding_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "cursor": self.cursor.to_dict(),
            "entity_id": self.entity_id,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ContactCandidateBinding:
        raw_cur = payload.get("cursor")
        if raw_cur is None:
            raise ValueError("ContactCandidateBinding payload requires 'cursor'")
        return cls(
            candidate_id=str(payload.get("candidate_id", "")),
            cursor=SceneCursor.from_any(raw_cur),
            entity_id=_opt_str(payload.get("entity_id")),
        )


def _norm_contact_candidate(val: Any) -> ContactCandidateBinding | None:
    if val is None or isinstance(val, ContactCandidateBinding):
        return val
    if isinstance(val, Mapping):
        return ContactCandidateBinding.from_payload(val)
    raise TypeError(f"Unsupported contact_candidate type: {type(val).__name__}")


@dataclass(frozen=True)
class SweptPathQuery:
    """Continuous 3D swept-volume clearance along effector waypoints.

    When ``tool_capsule`` is ``None``, ``SceneService`` auto-resolves the registered
    ``RobotSpec.effectors[effector_id].tool_capsules_local``; when ``held_obb == "auto"``,
    it auto-sweeps the effector's currently held entity OBB.
    """

    waypoints: tuple[Any, ...]
    tool_capsule: Any = None
    held_obb: Any = "auto"
    step_m: float = 0.015
    safety_margin_m: float = 0.008
    held_obb_frame: str = "tool"
    held_entity_ids: tuple[str, ...] = ()
    exclude_entity_ids: tuple[str, ...] = ()
    exclude_initial_held_volume: bool = True
    exclude_initial_tool_volume: bool = False
    held_exclusion_radius_m: float | None = None
    unknown_policy: str = "conservative"
    min_observed_free_ratio: float = 0.85
    ray_free_margin_m: float = 0.012
    exclude_support_plane_m: float | None = None
    support_plane_z_m: float | None = None
    exclude_goal_radius_m: float = 0.0
    exclude_target_xyz_m: tuple[float, float, float] | None = None
    max_robot_camera_skew_ns: int = 100_000_000
    proposed_payload_entity_id: str | None = None
    contact_candidate: ContactCandidateBinding | None = None

    def __post_init__(self) -> None:
        norm_wps = tuple(_norm_se3_or_xyz(wp) for wp in self.waypoints)
        object.__setattr__(self, "waypoints", norm_wps)
        if self.tool_capsule is not None:
            object.__setattr__(self, "tool_capsule", _norm_tool_capsule(self.tool_capsule))
        if self.held_obb is not None:
            object.__setattr__(self, "held_obb", _norm_obb(self.held_obb))
        object.__setattr__(self, "step_m", _req_pos("step_m", self.step_m))
        object.__setattr__(self, "safety_margin_m", _req_nonneg("safety_margin_m", self.safety_margin_m))
        if str(self.held_obb_frame) not in ("world", "tool"):
            raise ValueError(f"Unsupported held_obb_frame {self.held_obb_frame!r}; expected 'world' or 'tool'")
        if str(self.unknown_policy) not in _ALLOWED_UNKNOWN_POLICIES:
            raise ValueError(
                f"Unsupported unknown_policy {self.unknown_policy!r}; expected one of {sorted(_ALLOWED_UNKNOWN_POLICIES)}"
            )
        object.__setattr__(
            self,
            "min_observed_free_ratio",
            _req_ratio("min_observed_free_ratio", self.min_observed_free_ratio),
        )
        object.__setattr__(self, "ray_free_margin_m", _req_nonneg("ray_free_margin_m", self.ray_free_margin_m))
        if self.held_exclusion_radius_m is not None:
            object.__setattr__(
                self,
                "held_exclusion_radius_m",
                _req_nonneg("held_exclusion_radius_m", self.held_exclusion_radius_m),
            )
        if self.exclude_support_plane_m is not None:
            object.__setattr__(
                self,
                "exclude_support_plane_m",
                _req_nonneg("exclude_support_plane_m", self.exclude_support_plane_m),
            )
        if self.support_plane_z_m is not None:
            object.__setattr__(self, "support_plane_z_m", _req_finite("support_plane_z_m", self.support_plane_z_m))
        object.__setattr__(self, "exclude_goal_radius_m", _req_nonneg("exclude_goal_radius_m", self.exclude_goal_radius_m))
        object.__setattr__(self, "held_entity_ids", tuple(str(x) for x in self.held_entity_ids))
        object.__setattr__(self, "exclude_entity_ids", tuple(str(x) for x in self.exclude_entity_ids))
        if self.exclude_target_xyz_m is not None:
            object.__setattr__(self, "exclude_target_xyz_m", _opt_xyz(self.exclude_target_xyz_m))
        object.__setattr__(
            self,
            "max_robot_camera_skew_ns",
            _req_nonneg_int("max_robot_camera_skew_ns", self.max_robot_camera_skew_ns),
        )
        if self.proposed_payload_entity_id is not None:
            pid = str(self.proposed_payload_entity_id).strip()
            object.__setattr__(self, "proposed_payload_entity_id", pid or None)
        if self.contact_candidate is not None:
            object.__setattr__(self, "contact_candidate", _norm_contact_candidate(self.contact_candidate))

    def to_payload(self) -> dict[str, Any]:
        return {
            "query_kind": "swept_path",
            "waypoints": _ser_waypoints(self.waypoints),
            "tool_capsule": _ser_tool_capsule(self.tool_capsule),
            "held_obb": _ser_obb(self.held_obb),
            "step_m": float(self.step_m),
            "safety_margin_m": float(self.safety_margin_m),
            "held_obb_frame": str(self.held_obb_frame),
            "held_entity_ids": list(self.held_entity_ids),
            "exclude_entity_ids": list(self.exclude_entity_ids),
            "exclude_initial_held_volume": bool(self.exclude_initial_held_volume),
            "exclude_initial_tool_volume": bool(self.exclude_initial_tool_volume),
            "held_exclusion_radius_m": _opt_float(self.held_exclusion_radius_m),
            "unknown_policy": str(self.unknown_policy),
            "min_observed_free_ratio": float(self.min_observed_free_ratio),
            "ray_free_margin_m": float(self.ray_free_margin_m),
            "exclude_support_plane_m": _opt_float(self.exclude_support_plane_m),
            "support_plane_z_m": _opt_float(self.support_plane_z_m),
            "exclude_goal_radius_m": float(self.exclude_goal_radius_m),
            "exclude_target_xyz_m": list(self.exclude_target_xyz_m) if self.exclude_target_xyz_m is not None else None,
            "max_robot_camera_skew_ns": int(self.max_robot_camera_skew_ns),
            "proposed_payload_entity_id": self.proposed_payload_entity_id,
            "contact_candidate": self.contact_candidate.to_binding_dict() if self.contact_candidate is not None else None,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SweptPathQuery:
        return cls(
            waypoints=tuple(payload.get("waypoints") or ()),
            tool_capsule=payload.get("tool_capsule"),
            held_obb=payload.get("held_obb", "auto"),
            step_m=float(payload.get("step_m", 0.015)),
            safety_margin_m=float(payload.get("safety_margin_m", 0.008)),
            held_obb_frame=str(payload.get("held_obb_frame", "tool")),
            held_entity_ids=tuple(str(x) for x in (payload.get("held_entity_ids") or ())),
            exclude_entity_ids=tuple(str(x) for x in (payload.get("exclude_entity_ids") or ())),
            exclude_initial_held_volume=bool(payload.get("exclude_initial_held_volume", True)),
            exclude_initial_tool_volume=bool(payload.get("exclude_initial_tool_volume", False)),
            held_exclusion_radius_m=_opt_float(payload.get("held_exclusion_radius_m")),
            unknown_policy=str(payload.get("unknown_policy", "conservative")),
            min_observed_free_ratio=float(payload.get("min_observed_free_ratio", 0.85)),
            ray_free_margin_m=float(payload.get("ray_free_margin_m", 0.012)),
            exclude_support_plane_m=_opt_float(payload.get("exclude_support_plane_m")),
            support_plane_z_m=_opt_float(payload.get("support_plane_z_m")),
            exclude_goal_radius_m=float(payload.get("exclude_goal_radius_m", 0.0)),
            exclude_target_xyz_m=_opt_xyz(payload.get("exclude_target_xyz_m")),
            max_robot_camera_skew_ns=int(payload.get("max_robot_camera_skew_ns", 100_000_000)),
            proposed_payload_entity_id=payload.get("proposed_payload_entity_id"),
            contact_candidate=_norm_contact_candidate(payload.get("contact_candidate")),
        )


@dataclass(frozen=True)
class CorridorQuery:
    """Linear 3D approach corridor clearance from ``start_xyz_m`` to ``target_xyz_m``."""

    start_xyz_m: tuple[float, float, float]
    target_xyz_m: tuple[float, float, float]
    corridor_radius_m: float = 0.025
    step_m: float = 0.020
    safety_margin_m: float = 0.030
    held_entity_ids: tuple[str, ...] = ()
    exclude_entity_ids: tuple[str, ...] = ()
    held_obb: Any = None
    held_exclusion_radius_m: float | None = None
    auto_exclude_held_lifecycle: bool = True
    decision_ns: int | None = None
    decision_clock_id: str | None = None
    maximum_age_ns: int | None = None
    max_robot_camera_skew_ns: int = 100_000_000

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_xyz_m", _opt_xyz(self.start_xyz_m))
        object.__setattr__(self, "target_xyz_m", _opt_xyz(self.target_xyz_m))
        object.__setattr__(self, "corridor_radius_m", _req_nonneg("corridor_radius_m", self.corridor_radius_m))
        object.__setattr__(self, "step_m", _req_pos("step_m", self.step_m))
        object.__setattr__(self, "safety_margin_m", _req_nonneg("safety_margin_m", self.safety_margin_m))
        if self.held_obb is not None:
            object.__setattr__(self, "held_obb", _norm_obb(self.held_obb))
        if self.held_exclusion_radius_m is not None:
            object.__setattr__(
                self,
                "held_exclusion_radius_m",
                _req_nonneg("held_exclusion_radius_m", self.held_exclusion_radius_m),
            )
        object.__setattr__(self, "held_entity_ids", tuple(str(x) for x in self.held_entity_ids))
        object.__setattr__(self, "exclude_entity_ids", tuple(str(x) for x in self.exclude_entity_ids))
        object.__setattr__(
            self,
            "max_robot_camera_skew_ns",
            _req_nonneg_int("max_robot_camera_skew_ns", self.max_robot_camera_skew_ns),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "query_kind": "corridor",
            "start_xyz_m": list(self.start_xyz_m),
            "target_xyz_m": list(self.target_xyz_m),
            "corridor_radius_m": float(self.corridor_radius_m),
            "step_m": float(self.step_m),
            "safety_margin_m": float(self.safety_margin_m),
            "held_entity_ids": list(self.held_entity_ids),
            "exclude_entity_ids": list(self.exclude_entity_ids),
            "held_obb": _ser_obb(self.held_obb),
            "held_exclusion_radius_m": _opt_float(self.held_exclusion_radius_m),
            "auto_exclude_held_lifecycle": bool(self.auto_exclude_held_lifecycle),
            "decision_ns": _opt_int(self.decision_ns),
            "decision_clock_id": _opt_str(self.decision_clock_id),
            "maximum_age_ns": _opt_int(self.maximum_age_ns),
            "max_robot_camera_skew_ns": int(self.max_robot_camera_skew_ns),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CorridorQuery:
        s = _opt_xyz(payload["start_xyz_m"])
        t = _opt_xyz(payload["target_xyz_m"])
        assert s is not None and t is not None
        return cls(
            start_xyz_m=s,
            target_xyz_m=t,
            corridor_radius_m=float(payload.get("corridor_radius_m", 0.025)),
            step_m=float(payload.get("step_m", 0.020)),
            safety_margin_m=float(payload.get("safety_margin_m", 0.030)),
            held_entity_ids=tuple(str(x) for x in (payload.get("held_entity_ids") or ())),
            exclude_entity_ids=tuple(str(x) for x in (payload.get("exclude_entity_ids") or ())),
            held_obb=payload.get("held_obb"),
            held_exclusion_radius_m=_opt_float(payload.get("held_exclusion_radius_m")),
            auto_exclude_held_lifecycle=bool(payload.get("auto_exclude_held_lifecycle", True)),
            decision_ns=_opt_int(payload.get("decision_ns")),
            decision_clock_id=_opt_str(payload.get("decision_clock_id")),
            maximum_age_ns=_opt_int(payload.get("maximum_age_ns")),
            max_robot_camera_skew_ns=int(payload.get("max_robot_camera_skew_ns", 100_000_000)),
        )


@dataclass(frozen=True)
class ToolTipQuery:
    """Near-field pre-grasp tool-tip occupancy check (auto-uses registered effector pose if omitted)."""

    tool_center_xyz_m: tuple[float, float, float] | None = None
    camera_ids: tuple[str, ...] | None = None
    patch_radius_px: int = 2
    surface_tol_m: float = 0.030
    free_gap_threshold_m: float = 0.035
    occluder_tol_m: float = 0.025
    min_valid_fraction: float = 0.50
    prefer_camera_roles: tuple[str, ...] = _DEFAULT_TOOL_TIP_ROLES
    foreground_occupancy_mode: str = "center_median"
    jaw_span_m: float | None = None
    jaw_axis_world: tuple[float, float, float] | None = None
    min_foreground_pixels: int = 3

    def __post_init__(self) -> None:
        if self.tool_center_xyz_m is not None:
            object.__setattr__(self, "tool_center_xyz_m", _opt_xyz(self.tool_center_xyz_m))
        if self.camera_ids is not None:
            object.__setattr__(self, "camera_ids", tuple(str(c) for c in self.camera_ids))
        if isinstance(self.patch_radius_px, bool) or int(self.patch_radius_px) < 0:
            raise ValueError(f"patch_radius_px must be a non-negative integer, got {self.patch_radius_px!r}")
        object.__setattr__(self, "patch_radius_px", int(self.patch_radius_px))
        object.__setattr__(self, "surface_tol_m", _req_nonneg("surface_tol_m", self.surface_tol_m))
        object.__setattr__(self, "free_gap_threshold_m", _req_nonneg("free_gap_threshold_m", self.free_gap_threshold_m))
        object.__setattr__(self, "occluder_tol_m", _req_nonneg("occluder_tol_m", self.occluder_tol_m))
        object.__setattr__(self, "min_valid_fraction", _req_ratio("min_valid_fraction", self.min_valid_fraction))
        object.__setattr__(self, "prefer_camera_roles", tuple(str(r) for r in self.prefer_camera_roles))
        if self.jaw_span_m is not None:
            object.__setattr__(self, "jaw_span_m", _req_pos("jaw_span_m", self.jaw_span_m))
        if self.jaw_axis_world is not None:
            object.__setattr__(self, "jaw_axis_world", _opt_xyz(self.jaw_axis_world))
        if isinstance(self.min_foreground_pixels, bool) or int(self.min_foreground_pixels) < 1:
            raise ValueError(f"min_foreground_pixels must be >= 1, got {self.min_foreground_pixels!r}")
        object.__setattr__(self, "min_foreground_pixels", int(self.min_foreground_pixels))

    def to_payload(self) -> dict[str, Any]:
        return {
            "query_kind": "tool_tip",
            "tool_center_xyz_m": list(self.tool_center_xyz_m) if self.tool_center_xyz_m is not None else None,
            "camera_ids": list(self.camera_ids) if self.camera_ids is not None else None,
            "patch_radius_px": int(self.patch_radius_px),
            "surface_tol_m": float(self.surface_tol_m),
            "free_gap_threshold_m": float(self.free_gap_threshold_m),
            "occluder_tol_m": float(self.occluder_tol_m),
            "min_valid_fraction": float(self.min_valid_fraction),
            "prefer_camera_roles": list(self.prefer_camera_roles),
            "foreground_occupancy_mode": str(self.foreground_occupancy_mode),
            "jaw_span_m": _opt_float(self.jaw_span_m),
            "jaw_axis_world": list(self.jaw_axis_world) if self.jaw_axis_world is not None else None,
            "min_foreground_pixels": int(self.min_foreground_pixels),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ToolTipQuery:
        cams = payload.get("camera_ids")
        return cls(
            tool_center_xyz_m=_opt_xyz(payload.get("tool_center_xyz_m")),
            camera_ids=tuple(str(c) for c in cams) if cams is not None else None,
            patch_radius_px=int(payload.get("patch_radius_px", 2)),
            surface_tol_m=float(payload.get("surface_tol_m", 0.030)),
            free_gap_threshold_m=float(payload.get("free_gap_threshold_m", 0.035)),
            occluder_tol_m=float(payload.get("occluder_tol_m", 0.025)),
            min_valid_fraction=float(payload.get("min_valid_fraction", 0.50)),
            prefer_camera_roles=tuple(str(r) for r in payload.get("prefer_camera_roles", _DEFAULT_TOOL_TIP_ROLES)),
            foreground_occupancy_mode=str(payload.get("foreground_occupancy_mode", "center_median")),
            jaw_span_m=_opt_float(payload.get("jaw_span_m")),
            jaw_axis_world=_opt_xyz(payload.get("jaw_axis_world")),
            min_foreground_pixels=int(payload.get("min_foreground_pixels", 3)),
        )


def _ser_se3_or_xyz(val: Any) -> Any:
    return _norm_se3_or_xyz(val)


@dataclass(frozen=True)
class WholeArmTrajectoryQuery:
    """Whole-arm swept clearance over a sequence of FK world-frame link-capsule frames.

    Notes on interpolation & chord-cutting:
      - All frames in ``link_capsule_frames`` MUST contain the same non-zero number of
        capsules ordered consistently along the kinematic chain; mismatched counts fail
        fast with ``ValueError`` / ``InvalidRequestError``.
      - Consecutive keyframes are linearly interpolated per capsule endpoint. Because
        linear endpoint interpolation chord-cuts rotational arcs by ``0.5 * L * (1 - cos(theta/2))``,
        callers should densify FK keyframes so per-step link rotation stays within
        ``max_link_rotation_rad`` (default ``0.65`` rad ≈ 37°). Under conservative policy,
        exceeding this bound fails closed to ``unknown`` rather than fabricating ``clear``.
      - To sweep a carried object rigidly with the wrist/TCP, supply both ``held_obb``
        (explicit OBB or entity ID string) and per-frame ``effector_poses_world`` (same
        length as ``link_capsule_frames``). Registered held entities are auto-excluded
        from static occupancy when ``auto_exclude_held_lifecycle=True``.
    """

    link_capsule_frames: tuple[tuple[Mapping[str, Any], ...], ...]
    held_obb: Any = None
    effector_poses_world: tuple[Any, ...] | None = None
    held_entity_ids: tuple[str, ...] = ()
    held_exclusion_radius_m: float = 0.0
    exclude_initial_held_volume: bool = True
    held_obb_frame: str = "world"
    auto_exclude_held_lifecycle: bool = True
    max_link_rotation_rad: float = 0.65
    safety_margin_m: float = 0.008
    step_m: float = 0.025
    unknown_policy: str = "conservative"
    min_observed_free_ratio: float = 0.85
    ray_free_margin_m: float = 0.012
    exclude_entity_ids: tuple[str, ...] = ()
    exclude_support_plane_m: float | None = None
    support_plane_z_m: float | None = None
    exclude_goal_radius_m: float = 0.0
    exclude_target_xyz_m: tuple[float, float, float] | None = None
    max_robot_camera_skew_ns: int = 100_000_000
    depth_self_mask_capsules: tuple[Mapping[str, Any], ...] | None = None
    obstacle_capsules_world: tuple[Mapping[str, Any], ...] = ()
    check_sibling_arms: bool = True
    contact_candidate: ContactCandidateBinding | None = None

    def __post_init__(self) -> None:
        norm_frames = tuple(tuple(_norm_capsule(c) for c in frame) for frame in self.link_capsule_frames)
        if not norm_frames:
            raise ValueError("WholeArmTrajectoryQuery requires at least one link_capsule_frames entry")
        n_links = len(norm_frames[0])
        if n_links <= 0:
            raise ValueError("WholeArmTrajectoryQuery frames must each contain at least one capsule")
        for idx, fr in enumerate(norm_frames):
            if len(fr) != n_links:
                raise ValueError(
                    f"WholeArmTrajectoryQuery frame {idx} has {len(fr)} capsules, expected {n_links} "
                    "(all keyframes must share an identical kinematic link-capsule count)"
                )
        object.__setattr__(self, "link_capsule_frames", norm_frames)
        if self.held_obb is not None:
            object.__setattr__(self, "held_obb", _norm_obb(self.held_obb))
        if self.effector_poses_world is not None:
            norm_poses = tuple(_ser_se3_or_xyz(p) for p in self.effector_poses_world)
            if len(norm_poses) != len(norm_frames):
                raise ValueError(
                    f"effector_poses_world length ({len(norm_poses)}) must equal "
                    f"link_capsule_frames length ({len(norm_frames)})"
                )
            object.__setattr__(self, "effector_poses_world", norm_poses)
        if self.held_obb is not None and self.effector_poses_world is None:
            raise ValueError(
                "WholeArmTrajectoryQuery requires effector_poses_world (matching link_capsule_frames) "
                "when sweeping a carried held_obb"
            )
        if str(self.held_obb_frame) not in ("world", "tool"):
            raise ValueError(f"Unsupported held_obb_frame {self.held_obb_frame!r}; expected 'world' or 'tool'")
        if str(self.unknown_policy) not in _ALLOWED_UNKNOWN_POLICIES:
            raise ValueError(
                f"Unsupported unknown_policy {self.unknown_policy!r}; expected one of {sorted(_ALLOWED_UNKNOWN_POLICIES)}"
            )
        object.__setattr__(self, "held_exclusion_radius_m", _req_nonneg("held_exclusion_radius_m", self.held_exclusion_radius_m))
        object.__setattr__(self, "max_link_rotation_rad", _req_pos("max_link_rotation_rad", self.max_link_rotation_rad))
        object.__setattr__(self, "safety_margin_m", _req_nonneg("safety_margin_m", self.safety_margin_m))
        object.__setattr__(self, "step_m", _req_pos("step_m", self.step_m))
        object.__setattr__(self, "min_observed_free_ratio", _req_ratio("min_observed_free_ratio", self.min_observed_free_ratio))
        object.__setattr__(self, "ray_free_margin_m", _req_nonneg("ray_free_margin_m", self.ray_free_margin_m))
        if self.exclude_support_plane_m is not None:
            object.__setattr__(
                self,
                "exclude_support_plane_m",
                _req_nonneg("exclude_support_plane_m", self.exclude_support_plane_m),
            )
        if self.support_plane_z_m is not None:
            object.__setattr__(self, "support_plane_z_m", _req_finite("support_plane_z_m", self.support_plane_z_m))
        object.__setattr__(self, "exclude_goal_radius_m", _req_nonneg("exclude_goal_radius_m", self.exclude_goal_radius_m))
        object.__setattr__(self, "held_entity_ids", tuple(str(x) for x in self.held_entity_ids))
        object.__setattr__(self, "exclude_entity_ids", tuple(str(x) for x in self.exclude_entity_ids))
        if self.exclude_target_xyz_m is not None:
            object.__setattr__(self, "exclude_target_xyz_m", _opt_xyz(self.exclude_target_xyz_m))
        object.__setattr__(
            self,
            "max_robot_camera_skew_ns",
            _req_nonneg_int("max_robot_camera_skew_ns", self.max_robot_camera_skew_ns),
        )
        if self.depth_self_mask_capsules is not None:
            object.__setattr__(
                self,
                "depth_self_mask_capsules",
                tuple(_norm_capsule(c) for c in self.depth_self_mask_capsules),
            )
        object.__setattr__(
            self,
            "obstacle_capsules_world",
            tuple(_norm_capsule(c) for c in (self.obstacle_capsules_world or ())),
        )
        object.__setattr__(self, "check_sibling_arms", bool(self.check_sibling_arms))
        if self.contact_candidate is not None:
            object.__setattr__(self, "contact_candidate", _norm_contact_candidate(self.contact_candidate))

    def to_payload(self) -> dict[str, Any]:
        return {
            "query_kind": "whole_arm",
            "link_capsule_frames": [[dict(c) for c in frame] for frame in self.link_capsule_frames],
            "held_obb": _ser_obb(self.held_obb),
            "effector_poses_world": (
                [[list(r) for r in p] if isinstance(p[0], tuple) else list(p) for p in self.effector_poses_world]
                if self.effector_poses_world is not None
                else None
            ),
            "held_entity_ids": list(self.held_entity_ids),
            "held_exclusion_radius_m": float(self.held_exclusion_radius_m),
            "exclude_initial_held_volume": bool(self.exclude_initial_held_volume),
            "held_obb_frame": str(self.held_obb_frame),
            "auto_exclude_held_lifecycle": bool(self.auto_exclude_held_lifecycle),
            "max_link_rotation_rad": float(self.max_link_rotation_rad),
            "safety_margin_m": float(self.safety_margin_m),
            "step_m": float(self.step_m),
            "unknown_policy": str(self.unknown_policy),
            "min_observed_free_ratio": float(self.min_observed_free_ratio),
            "ray_free_margin_m": float(self.ray_free_margin_m),
            "exclude_entity_ids": list(self.exclude_entity_ids),
            "exclude_support_plane_m": _opt_float(self.exclude_support_plane_m),
            "support_plane_z_m": _opt_float(self.support_plane_z_m),
            "exclude_goal_radius_m": float(self.exclude_goal_radius_m),
            "exclude_target_xyz_m": list(self.exclude_target_xyz_m) if self.exclude_target_xyz_m is not None else None,
            "max_robot_camera_skew_ns": int(self.max_robot_camera_skew_ns),
            "depth_self_mask_capsules": (
                [dict(c) for c in self.depth_self_mask_capsules]
                if self.depth_self_mask_capsules is not None
                else None
            ),
            "obstacle_capsules_world": [dict(c) for c in self.obstacle_capsules_world],
            "check_sibling_arms": bool(self.check_sibling_arms),
            "contact_candidate": self.contact_candidate.to_binding_dict() if self.contact_candidate is not None else None,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> WholeArmTrajectoryQuery:
        raw_poses = payload.get("effector_poses_world")
        raw_dmask = payload.get("depth_self_mask_capsules")
        raw_obs = payload.get("obstacle_capsules_world")
        return cls(
            link_capsule_frames=tuple(tuple(_ser_capsule(c) for c in fr) for fr in payload["link_capsule_frames"]),
            held_obb=payload.get("held_obb"),
            effector_poses_world=tuple(_ser_se3_or_xyz(p) for p in raw_poses) if raw_poses is not None else None,
            held_entity_ids=tuple(str(x) for x in (payload.get("held_entity_ids") or ())),
            held_exclusion_radius_m=float(payload.get("held_exclusion_radius_m", 0.0)),
            exclude_initial_held_volume=bool(payload.get("exclude_initial_held_volume", True)),
            held_obb_frame=str(payload.get("held_obb_frame", "world")),
            auto_exclude_held_lifecycle=bool(payload.get("auto_exclude_held_lifecycle", True)),
            max_link_rotation_rad=float(payload.get("max_link_rotation_rad", 0.65)),
            safety_margin_m=float(payload.get("safety_margin_m", 0.008)),
            step_m=float(payload.get("step_m", 0.025)),
            unknown_policy=str(payload.get("unknown_policy", "conservative")),
            min_observed_free_ratio=float(payload.get("min_observed_free_ratio", 0.85)),
            ray_free_margin_m=float(payload.get("ray_free_margin_m", 0.012)),
            exclude_entity_ids=tuple(str(x) for x in (payload.get("exclude_entity_ids") or ())),
            exclude_support_plane_m=_opt_float(payload.get("exclude_support_plane_m")),
            support_plane_z_m=_opt_float(payload.get("support_plane_z_m")),
            exclude_goal_radius_m=float(payload.get("exclude_goal_radius_m", 0.0)),
            exclude_target_xyz_m=_opt_xyz(payload.get("exclude_target_xyz_m")),
            max_robot_camera_skew_ns=int(payload.get("max_robot_camera_skew_ns", 100_000_000)),
            depth_self_mask_capsules=(
                tuple(_ser_capsule(c) for c in raw_dmask) if raw_dmask is not None else None
            ),
            obstacle_capsules_world=tuple(_ser_capsule(c) for c in (raw_obs or ())),
            check_sibling_arms=bool(payload.get("check_sibling_arms", True)),
            contact_candidate=_norm_contact_candidate(payload.get("contact_candidate")),
        )


ClearanceQuery = SweptPathQuery | CorridorQuery | ToolTipQuery | WholeArmTrajectoryQuery | ContactCandidateBinding


def parse_clearance_query(payload: Mapping[str, Any]) -> ClearanceQuery:
    kind = str(payload.get("query_kind", "")).strip().lower()
    if kind == "swept_path":
        return SweptPathQuery.from_payload(payload)
    if kind == "contact_candidate":
        return SweptPathQuery(waypoints=(), held_obb=None, contact_candidate=ContactCandidateBinding.from_payload(payload))
    if kind == "corridor":
        return CorridorQuery.from_payload(payload)
    if kind == "tool_tip":
        return ToolTipQuery.from_payload(payload)
    if kind == "whole_arm":
        return WholeArmTrajectoryQuery.from_payload(payload)
    raise ValueError(
        f"Unsupported clearance query_kind {kind!r}; expected 'swept_path', 'contact_candidate', 'corridor', 'tool_tip', or 'whole_arm'"
    )


# ------------------------------------------------------------------
# 2. Verification Checks (for SceneQueries.verify)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class ContactCheck:
    """Cross-modal verification of a proprioceptive/FT contact receipt against measured 3D geometry.

    ``expect_contact`` states which physical outcome the caller is verifying. Without it
    ``passed`` would be ill-defined: ``expected_surface_contact`` (contact corroborated)
    and ``consistent_free_motion`` (no contact occurred) are opposite physical results,
    so collapsing both into ``passed=True`` hides the distinction from the consumer.
    Every ``unobserved_*`` verdict stays ``passed=False`` regardless of the expectation.
    """

    contact: Any
    surface_tol_m: float = 0.022
    free_margin_m: float = 0.028
    expect_contact: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.contact, Mapping):
            object.__setattr__(self, "contact", _freeze_mappings(self.contact))
        object.__setattr__(self, "surface_tol_m", _req_nonneg("surface_tol_m", self.surface_tol_m))
        object.__setattr__(self, "free_margin_m", _req_nonneg("free_margin_m", self.free_margin_m))
        object.__setattr__(self, "expect_contact", bool(self.expect_contact))

    def to_payload(self) -> dict[str, Any]:
        if hasattr(self.contact, "to_dict") and callable(self.contact.to_dict):
            c: Any = dict(self.contact.to_dict())
        elif isinstance(self.contact, Mapping):
            c = dict(self.contact)
        else:
            c = self.contact
        return {
            "kind": "contact",
            "contact": c,
            "surface_tol_m": float(self.surface_tol_m),
            "free_margin_m": float(self.free_margin_m),
            "expect_contact": bool(self.expect_contact),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ContactCheck:
        return cls(
            contact=payload["contact"],
            surface_tol_m=float(payload.get("surface_tol_m", 0.022)),
            free_margin_m=float(payload.get("free_margin_m", 0.028)),
            expect_contact=bool(payload.get("expect_contact", True)),
        )


@dataclass(frozen=True)
class RelocationCheck:
    """Whole-cavity volumetric relocation verification with cross-ID association."""

    entity_id: str
    region_id: str | None = None
    target_xyz_m: tuple[float, float, float] | None = None
    before_cursor: Any = None
    min_added_volume_cm3: float = 3.0
    allow_cross_id_association: bool = True

    def __post_init__(self) -> None:
        if self.target_xyz_m is not None:
            object.__setattr__(self, "target_xyz_m", _opt_xyz(self.target_xyz_m))
        if self.before_cursor is not None:
            object.__setattr__(self, "before_cursor", _norm_opt_cursor(self.before_cursor))
        object.__setattr__(self, "min_added_volume_cm3", _req_nonneg("min_added_volume_cm3", self.min_added_volume_cm3))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "relocation",
            "entity_id": str(self.entity_id),
            "region_id": _opt_str(self.region_id),
            "target_xyz_m": list(self.target_xyz_m) if self.target_xyz_m is not None else None,
            "before_cursor": _ser_cursor(self.before_cursor),
            "min_added_volume_cm3": float(self.min_added_volume_cm3),
            "allow_cross_id_association": bool(self.allow_cross_id_association),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RelocationCheck:
        return cls(
            entity_id=str(payload["entity_id"]),
            region_id=_opt_str(payload.get("region_id")),
            target_xyz_m=_opt_xyz(payload.get("target_xyz_m")),
            before_cursor=_norm_opt_cursor(payload.get("before_cursor")),
            min_added_volume_cm3=float(payload.get("min_added_volume_cm3", 3.0)),
            allow_cross_id_association=bool(payload.get("allow_cross_id_association", True)),
        )


@dataclass(frozen=True)
class StabilityCheck:
    """Pre-release receptacle/entity stability check distinguishing displacement from occlusion."""

    region_id: str | None = None
    entity_id: str | None = None
    camera_id: str | None = None
    displacement_threshold_m: float = 0.020
    min_visible_envelope_fraction: float = 0.65
    min_extent_consistency_ratio: float = 0.72

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "displacement_threshold_m",
            _req_nonneg("displacement_threshold_m", self.displacement_threshold_m),
        )
        object.__setattr__(
            self,
            "min_visible_envelope_fraction",
            _req_ratio("min_visible_envelope_fraction", self.min_visible_envelope_fraction),
        )
        object.__setattr__(
            self,
            "min_extent_consistency_ratio",
            _req_ratio("min_extent_consistency_ratio", self.min_extent_consistency_ratio),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "receptacle_stability",
            "region_id": _opt_str(self.region_id),
            "entity_id": _opt_str(self.entity_id),
            "camera_id": _opt_str(self.camera_id),
            "displacement_threshold_m": float(self.displacement_threshold_m),
            "min_visible_envelope_fraction": float(self.min_visible_envelope_fraction),
            "min_extent_consistency_ratio": float(self.min_extent_consistency_ratio),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> StabilityCheck:
        return cls(
            region_id=_opt_str(payload.get("region_id")),
            entity_id=_opt_str(payload.get("entity_id")),
            camera_id=_opt_str(payload.get("camera_id")),
            displacement_threshold_m=float(payload.get("displacement_threshold_m", 0.020)),
            min_visible_envelope_fraction=float(payload.get("min_visible_envelope_fraction", 0.65)),
            min_extent_consistency_ratio=float(payload.get("min_extent_consistency_ratio", 0.72)),
        )


@dataclass(frozen=True)
class ContainmentCheck:
    """Verify whether ``entity_id`` is geometrically contained inside ``region_id``."""

    entity_id: str
    region_id: str
    compare_against_cursor: Any = None
    require_post_baseline: bool = True
    supersedes_revision: int | None = None
    decision_ns: int | None = None
    decision_clock_id: str | None = None
    maximum_age_ns: int | None = None

    def __post_init__(self) -> None:
        if self.compare_against_cursor is not None:
            object.__setattr__(self, "compare_against_cursor", _norm_opt_cursor(self.compare_against_cursor))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "containment",
            "entity_id": str(self.entity_id),
            "region_id": str(self.region_id),
            "compare_against_cursor": _ser_cursor(self.compare_against_cursor),
            "require_post_baseline": bool(self.require_post_baseline),
            "supersedes_revision": _opt_int(self.supersedes_revision),
            "decision_ns": _opt_int(self.decision_ns),
            "decision_clock_id": _opt_str(self.decision_clock_id),
            "maximum_age_ns": _opt_int(self.maximum_age_ns),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ContainmentCheck:
        return cls(
            entity_id=str(payload["entity_id"]),
            region_id=str(payload["region_id"]),
            compare_against_cursor=_norm_opt_cursor(payload.get("compare_against_cursor")),
            require_post_baseline=bool(payload.get("require_post_baseline", True)),
            supersedes_revision=_opt_int(payload.get("supersedes_revision")),
            decision_ns=_opt_int(payload.get("decision_ns")),
            decision_clock_id=_opt_str(payload.get("decision_clock_id")),
            maximum_age_ns=_opt_int(payload.get("maximum_age_ns")),
        )


@dataclass(frozen=True)
class GraspRetentionCheck:
    """Inspect measured surfaces around the effector.

    Two evidence levels, selected by ``require_observed_comotion``:

    * ``False`` (default) -- retention is the logical inverse of
      :meth:`assess_entity_separation` over its probe-based free-space evidence, so
      ``"unknown"``/``"unavailable"`` propagate unchanged and no positive verdict is
      reachable without measured probes. It does **not** establish that the effector
      actually moved while holding the entity.
    * ``True`` -- additionally requires independent RGB-D patch correspondence across
      ``compare_against_cursor`` and synchronized effector poses at both observations.
      A stationary effector, an untextured surface or ambiguous matches yield
      ``unknown``. Supply ``compare_against_cursor`` and an effector ID in this mode.
    """

    entity_id: str
    reference_id: str | None = None
    reference_pose_xyz_m: tuple[float, float, float] | None = None
    region_id: str | None = None
    compare_against_cursor: Any = None
    decision_ns: int | None = None
    decision_clock_id: str | None = None
    maximum_age_ns: int | None = None

    require_observed_comotion: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.require_observed_comotion, bool):
            raise ValueError("require_observed_comotion must be boolean")
        if self.reference_pose_xyz_m is not None:
            object.__setattr__(self, "reference_pose_xyz_m", _opt_xyz(self.reference_pose_xyz_m))
        if self.compare_against_cursor is not None:
            object.__setattr__(self, "compare_against_cursor", _norm_opt_cursor(self.compare_against_cursor))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "grasp_retention",
            "require_observed_comotion": self.require_observed_comotion,
            "entity_id": str(self.entity_id),
            "reference_id": _opt_str(self.reference_id),
            "reference_pose_xyz_m": list(self.reference_pose_xyz_m) if self.reference_pose_xyz_m is not None else None,
            "region_id": _opt_str(self.region_id),
            "compare_against_cursor": _ser_cursor(self.compare_against_cursor),
            "decision_ns": _opt_int(self.decision_ns),
            "decision_clock_id": _opt_str(self.decision_clock_id),
            "maximum_age_ns": _opt_int(self.maximum_age_ns),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> GraspRetentionCheck:
        return cls(
            entity_id=str(payload["entity_id"]),
            require_observed_comotion=payload.get("require_observed_comotion", False),
            reference_id=_opt_str(payload.get("reference_id")),
            reference_pose_xyz_m=_opt_xyz(payload.get("reference_pose_xyz_m")),
            region_id=_opt_str(payload.get("region_id")),
            compare_against_cursor=_norm_opt_cursor(payload.get("compare_against_cursor")),
            decision_ns=_opt_int(payload.get("decision_ns")),
            decision_clock_id=_opt_str(payload.get("decision_clock_id")),
            maximum_age_ns=_opt_int(payload.get("maximum_age_ns")),
        )


@dataclass(frozen=True)
class SeparationCheck:
    """Verify whether ``entity_id`` has cleanly separated from the robot effector (auto-uses RobotState)."""

    entity_id: str
    reference_id: str | None = None
    reference_pose_xyz_m: tuple[float, float, float] | None = None
    region_id: str | None = None
    compare_against_cursor: Any = None
    supersedes_revision: int | None = None
    decision_ns: int | None = None
    decision_clock_id: str | None = None
    maximum_age_ns: int | None = None

    def __post_init__(self) -> None:
        if self.reference_pose_xyz_m is not None:
            object.__setattr__(self, "reference_pose_xyz_m", _opt_xyz(self.reference_pose_xyz_m))
        if self.compare_against_cursor is not None:
            object.__setattr__(self, "compare_against_cursor", _norm_opt_cursor(self.compare_against_cursor))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "separation",
            "entity_id": str(self.entity_id),
            "reference_id": _opt_str(self.reference_id),
            "reference_pose_xyz_m": list(self.reference_pose_xyz_m) if self.reference_pose_xyz_m is not None else None,
            "region_id": _opt_str(self.region_id),
            "compare_against_cursor": _ser_cursor(self.compare_against_cursor),
            "supersedes_revision": _opt_int(self.supersedes_revision),
            "decision_ns": _opt_int(self.decision_ns),
            "decision_clock_id": _opt_str(self.decision_clock_id),
            "maximum_age_ns": _opt_int(self.maximum_age_ns),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SeparationCheck:
        return cls(
            entity_id=str(payload["entity_id"]),
            reference_id=_opt_str(payload.get("reference_id")),
            reference_pose_xyz_m=_opt_xyz(payload.get("reference_pose_xyz_m")),
            region_id=_opt_str(payload.get("region_id")),
            compare_against_cursor=_norm_opt_cursor(payload.get("compare_against_cursor")),
            supersedes_revision=_opt_int(payload.get("supersedes_revision")),
            decision_ns=_opt_int(payload.get("decision_ns")),
            decision_clock_id=_opt_str(payload.get("decision_clock_id")),
            maximum_age_ns=_opt_int(payload.get("maximum_age_ns")),
        )


@dataclass(frozen=True)
class LiftEvacuationCheck:
    """Verify whether a prior support/pick site was positively evacuated between two cursors."""

    reference_point_xyz_m: tuple[float, float, float]
    before_cursor: Any = None
    after_cursor: Any = None
    camera_ids: tuple[str, ...] | None = None
    fixed_camera_roles: tuple[str, ...] = _DEFAULT_LIFT_FIXED_ROLES
    wrist_camera_id: str | None = None
    tool_center_after_xyz_m: tuple[float, float, float] | None = None
    patch_radius_px: int = 2
    evacuation_threshold_m: float = 0.025
    stay_tolerance_m: float = 0.018
    occlusion_threshold_m: float = 0.025
    min_valid_fraction: float = 0.50

    def __post_init__(self) -> None:
        object.__setattr__(self, "reference_point_xyz_m", _opt_xyz(self.reference_point_xyz_m))
        if self.before_cursor is not None:
            object.__setattr__(self, "before_cursor", _norm_opt_cursor(self.before_cursor))
        if self.after_cursor is not None:
            object.__setattr__(self, "after_cursor", _norm_opt_cursor(self.after_cursor))
        if self.camera_ids is not None:
            object.__setattr__(self, "camera_ids", tuple(str(c) for c in self.camera_ids))
        object.__setattr__(self, "fixed_camera_roles", tuple(str(r) for r in self.fixed_camera_roles))
        if self.tool_center_after_xyz_m is not None:
            object.__setattr__(self, "tool_center_after_xyz_m", _opt_xyz(self.tool_center_after_xyz_m))
        if isinstance(self.patch_radius_px, bool) or int(self.patch_radius_px) < 0:
            raise ValueError(f"patch_radius_px must be a non-negative integer, got {self.patch_radius_px!r}")
        object.__setattr__(self, "patch_radius_px", int(self.patch_radius_px))
        object.__setattr__(self, "evacuation_threshold_m", _req_nonneg("evacuation_threshold_m", self.evacuation_threshold_m))
        object.__setattr__(self, "stay_tolerance_m", _req_nonneg("stay_tolerance_m", self.stay_tolerance_m))
        object.__setattr__(self, "occlusion_threshold_m", _req_nonneg("occlusion_threshold_m", self.occlusion_threshold_m))
        object.__setattr__(self, "min_valid_fraction", _req_ratio("min_valid_fraction", self.min_valid_fraction))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "lift_evacuation",
            "reference_point_xyz_m": list(self.reference_point_xyz_m),
            "before_cursor": _ser_cursor(self.before_cursor),
            "after_cursor": _ser_cursor(self.after_cursor),
            "camera_ids": list(self.camera_ids) if self.camera_ids is not None else None,
            "fixed_camera_roles": list(self.fixed_camera_roles),
            "wrist_camera_id": _opt_str(self.wrist_camera_id),
            "tool_center_after_xyz_m": list(self.tool_center_after_xyz_m) if self.tool_center_after_xyz_m is not None else None,
            "patch_radius_px": int(self.patch_radius_px),
            "evacuation_threshold_m": float(self.evacuation_threshold_m),
            "stay_tolerance_m": float(self.stay_tolerance_m),
            "occlusion_threshold_m": float(self.occlusion_threshold_m),
            "min_valid_fraction": float(self.min_valid_fraction),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LiftEvacuationCheck:
        rp = _opt_xyz(payload["reference_point_xyz_m"])
        assert rp is not None
        cams = payload.get("camera_ids")
        return cls(
            reference_point_xyz_m=rp,
            before_cursor=_norm_opt_cursor(payload.get("before_cursor")),
            after_cursor=_norm_opt_cursor(payload.get("after_cursor")),
            camera_ids=tuple(str(c) for c in cams) if cams is not None else None,
            fixed_camera_roles=tuple(str(r) for r in payload.get("fixed_camera_roles", _DEFAULT_LIFT_FIXED_ROLES)),
            wrist_camera_id=_opt_str(payload.get("wrist_camera_id")),
            tool_center_after_xyz_m=_opt_xyz(payload.get("tool_center_after_xyz_m")),
            patch_radius_px=int(payload.get("patch_radius_px", 2)),
            evacuation_threshold_m=float(payload.get("evacuation_threshold_m", 0.025)),
            stay_tolerance_m=float(payload.get("stay_tolerance_m", 0.018)),
            occlusion_threshold_m=float(payload.get("occlusion_threshold_m", 0.025)),
            min_valid_fraction=float(payload.get("min_valid_fraction", 0.50)),
        )


@dataclass(frozen=True)
class SurfaceContinuityCheck:
    """Verify whether a bound entity's measured surface patch remained stationary."""

    entity_id: str
    decision_ns: int | None = None
    decision_clock_id: str | None = None
    maximum_age_ns: int | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "surface_continuity",
            "entity_id": str(self.entity_id),
            "decision_ns": _opt_int(self.decision_ns),
            "decision_clock_id": _opt_str(self.decision_clock_id),
            "maximum_age_ns": _opt_int(self.maximum_age_ns),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SurfaceContinuityCheck:
        return cls(
            entity_id=str(payload["entity_id"]),
            decision_ns=_opt_int(payload.get("decision_ns")),
            decision_clock_id=_opt_str(payload.get("decision_clock_id")),
            maximum_age_ns=_opt_int(payload.get("maximum_age_ns")),
        )


VerificationCheck = (
    ContactCheck
    | RelocationCheck
    | StabilityCheck
    | ContainmentCheck
    | GraspRetentionCheck
    | SeparationCheck
    | LiftEvacuationCheck
    | SurfaceContinuityCheck
)

_VERIFICATION_MAP: dict[str, type[Any]] = {
    "contact": ContactCheck,
    "relocation": RelocationCheck,
    "receptacle_stability": StabilityCheck,
    "containment": ContainmentCheck,
    "grasp_retention": GraspRetentionCheck,
    "separation": SeparationCheck,
    "lift_evacuation": LiftEvacuationCheck,
    "surface_continuity": SurfaceContinuityCheck,
}


def parse_verification_check(payload: Mapping[str, Any]) -> VerificationCheck:
    kind = str(payload.get("kind", "")).strip().lower()
    cls = _VERIFICATION_MAP.get(kind)
    if cls is None:
        raise ValueError(f"Unsupported verification check kind {kind!r}; expected one of {sorted(_VERIFICATION_MAP)}")
    return cls.from_payload(payload)


# ------------------------------------------------------------------
# 3. Precision Metrology Queries (for SceneQueries.measure_precision)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class ForegroundQuery:
    """Bimodal millimeter-scale foreground isolation inside a local 3D ROI."""

    roi_center_xyz_m: tuple[float, float, float]
    radius_m: float
    camera_ids: tuple[str, ...] | None = None
    min_separation_m: float = 0.004
    min_foreground_pixels: int = 12
    occluder_margin_m: float = 0.015

    def __post_init__(self) -> None:
        object.__setattr__(self, "roi_center_xyz_m", _opt_xyz(self.roi_center_xyz_m))
        object.__setattr__(self, "radius_m", _req_pos("radius_m", self.radius_m))
        if self.camera_ids is not None:
            object.__setattr__(self, "camera_ids", tuple(str(c) for c in self.camera_ids))
        object.__setattr__(self, "min_separation_m", _req_nonneg("min_separation_m", self.min_separation_m))
        if isinstance(self.min_foreground_pixels, bool) or int(self.min_foreground_pixels) < 1:
            raise ValueError(f"min_foreground_pixels must be >= 1, got {self.min_foreground_pixels!r}")
        object.__setattr__(self, "min_foreground_pixels", int(self.min_foreground_pixels))
        object.__setattr__(self, "occluder_margin_m", _req_nonneg("occluder_margin_m", self.occluder_margin_m))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "foreground",
            "roi_center_xyz_m": list(self.roi_center_xyz_m),
            "radius_m": float(self.radius_m),
            "camera_ids": list(self.camera_ids) if self.camera_ids is not None else None,
            "min_separation_m": float(self.min_separation_m),
            "min_foreground_pixels": int(self.min_foreground_pixels),
            "occluder_margin_m": float(self.occluder_margin_m),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ForegroundQuery:
        c = _opt_xyz(payload["roi_center_xyz_m"])
        assert c is not None
        cams = payload.get("camera_ids")
        return cls(
            roi_center_xyz_m=c,
            radius_m=float(payload["radius_m"]),
            camera_ids=tuple(str(x) for x in cams) if cams is not None else None,
            min_separation_m=float(payload.get("min_separation_m", 0.004)),
            min_foreground_pixels=int(payload.get("min_foreground_pixels", 12)),
            occluder_margin_m=float(payload.get("occluder_margin_m", 0.015)),
        )


@dataclass(frozen=True)
class PrecisionFeatureQuery:
    """Measure a thin 3D geometric primitive (rod, rim, bore hole, slot, planar ledge)."""

    roi_center_xyz_m: tuple[float, float, float]
    radius_m: float
    expected_kind: str | None = None
    camera_ids: tuple[str, ...] | None = None
    min_separation_m: float = 0.004

    def __post_init__(self) -> None:
        object.__setattr__(self, "roi_center_xyz_m", _opt_xyz(self.roi_center_xyz_m))
        object.__setattr__(self, "radius_m", _req_pos("radius_m", self.radius_m))
        if self.camera_ids is not None:
            object.__setattr__(self, "camera_ids", tuple(str(c) for c in self.camera_ids))
        object.__setattr__(self, "min_separation_m", _req_nonneg("min_separation_m", self.min_separation_m))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "feature",
            "roi_center_xyz_m": list(self.roi_center_xyz_m),
            "radius_m": float(self.radius_m),
            "expected_kind": _opt_str(self.expected_kind),
            "camera_ids": list(self.camera_ids) if self.camera_ids is not None else None,
            "min_separation_m": float(self.min_separation_m),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PrecisionFeatureQuery:
        c = _opt_xyz(payload["roi_center_xyz_m"])
        assert c is not None
        cams = payload.get("camera_ids")
        return cls(
            roi_center_xyz_m=c,
            radius_m=float(payload["radius_m"]),
            expected_kind=_opt_str(payload.get("expected_kind")),
            camera_ids=tuple(str(x) for x in cams) if cams is not None else None,
            min_separation_m=float(payload.get("min_separation_m", 0.004)),
        )


@dataclass(frozen=True)
class MatingAlignmentQuery:
    """Measure coaxial/insertion alignment between a male feature/pose and a female feature/ROI."""

    male_pose_or_feature: Any
    female_feature_or_roi: Any
    max_radial_error_m: float = 0.003
    max_tilt_deg: float = 4.0
    target_insertion_depth_m: float | None = None
    depth_tolerance_m: float = 0.0025
    contact_receipt: Any = None
    female_expected_kind: str = "bore_hole"
    occluder_margin_m: float = 0.015
    stationary_anchor_shift_tol_m: float = 0.008

    def __post_init__(self) -> None:
        if isinstance(self.male_pose_or_feature, Mapping):
            object.__setattr__(self, "male_pose_or_feature", _freeze_mappings(self.male_pose_or_feature))
        if isinstance(self.female_feature_or_roi, Mapping):
            object.__setattr__(self, "female_feature_or_roi", _freeze_mappings(self.female_feature_or_roi))
        if isinstance(self.contact_receipt, Mapping):
            object.__setattr__(self, "contact_receipt", _freeze_mappings(self.contact_receipt))
        object.__setattr__(self, "max_radial_error_m", _req_nonneg("max_radial_error_m", self.max_radial_error_m))
        object.__setattr__(self, "max_tilt_deg", _req_nonneg("max_tilt_deg", self.max_tilt_deg))
        if self.target_insertion_depth_m is not None:
            object.__setattr__(
                self,
                "target_insertion_depth_m",
                _req_finite("target_insertion_depth_m", self.target_insertion_depth_m),
            )
        object.__setattr__(self, "depth_tolerance_m", _req_nonneg("depth_tolerance_m", self.depth_tolerance_m))
        object.__setattr__(self, "occluder_margin_m", _req_nonneg("occluder_margin_m", self.occluder_margin_m))
        object.__setattr__(
            self,
            "stationary_anchor_shift_tol_m",
            _req_nonneg("stationary_anchor_shift_tol_m", self.stationary_anchor_shift_tol_m),
        )

    def to_payload(self) -> dict[str, Any]:
        if hasattr(self.male_pose_or_feature, "to_dict") and callable(self.male_pose_or_feature.to_dict):
            m: Any = dict(self.male_pose_or_feature.to_dict())
        elif isinstance(self.male_pose_or_feature, Mapping):
            m = dict(self.male_pose_or_feature)
        else:
            m = self.male_pose_or_feature
        if hasattr(self.female_feature_or_roi, "to_dict") and callable(self.female_feature_or_roi.to_dict):
            f: Any = dict(self.female_feature_or_roi.to_dict())
        elif isinstance(self.female_feature_or_roi, Mapping):
            f = dict(self.female_feature_or_roi)
        else:
            f = self.female_feature_or_roi
        if hasattr(self.contact_receipt, "to_dict") and callable(self.contact_receipt.to_dict):
            cr: Any = dict(self.contact_receipt.to_dict())
        elif isinstance(self.contact_receipt, Mapping):
            cr = dict(self.contact_receipt)
        else:
            cr = self.contact_receipt
        return {
            "kind": "alignment",
            "male_pose_or_feature": m,
            "female_feature_or_roi": f,
            "max_radial_error_m": float(self.max_radial_error_m),
            "max_tilt_deg": float(self.max_tilt_deg),
            "target_insertion_depth_m": _opt_float(self.target_insertion_depth_m),
            "depth_tolerance_m": float(self.depth_tolerance_m),
            "contact_receipt": cr,
            "female_expected_kind": str(self.female_expected_kind or "bore_hole"),
            "occluder_margin_m": float(self.occluder_margin_m),
            "stationary_anchor_shift_tol_m": float(self.stationary_anchor_shift_tol_m),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> MatingAlignmentQuery:
        return cls(
            male_pose_or_feature=payload["male_pose_or_feature"],
            female_feature_or_roi=payload["female_feature_or_roi"],
            max_radial_error_m=float(payload.get("max_radial_error_m", 0.003)),
            max_tilt_deg=float(payload.get("max_tilt_deg", 4.0)),
            target_insertion_depth_m=_opt_float(payload.get("target_insertion_depth_m")),
            depth_tolerance_m=float(payload.get("depth_tolerance_m", 0.0025)),
            contact_receipt=payload.get("contact_receipt"),
            female_expected_kind=str(payload.get("female_expected_kind") or "bore_hole"),
            occluder_margin_m=float(payload.get("occluder_margin_m", 0.015)),
            stationary_anchor_shift_tol_m=float(payload.get("stationary_anchor_shift_tol_m", 0.008)),
        )


PrecisionQuery = ForegroundQuery | PrecisionFeatureQuery | MatingAlignmentQuery


def parse_precision_query(payload: Mapping[str, Any]) -> PrecisionQuery:
    kind = str(payload.get("kind", "feature")).strip().lower()
    if kind == "foreground":
        return ForegroundQuery.from_payload(payload)
    if kind == "feature":
        return PrecisionFeatureQuery.from_payload(payload)
    if kind == "alignment":
        return MatingAlignmentQuery.from_payload(payload)
    raise ValueError(f"Unsupported precision query kind {kind!r}; expected 'foreground', 'feature', or 'alignment'")


__all__ = [
    "ClearanceQuery",
    "ContactCandidateBinding",
    "ContactCheck",
    "ContainmentCheck",
    "CorridorQuery",
    "ForegroundQuery",
    "GraspRetentionCheck",
    "LiftEvacuationCheck",
    "MatingAlignmentQuery",
    "PrecisionFeatureQuery",
    "PrecisionQuery",
    "RelocationCheck",
    "SeparationCheck",
    "StabilityCheck",
    "SurfaceContinuityCheck",
    "SweptPathQuery",
    "ToolTipQuery",
    "VerificationCheck",
    "WholeArmTrajectoryQuery",
    "parse_clearance_query",
    "parse_precision_query",
    "parse_verification_check",
]
