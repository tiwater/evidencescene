"""Pure-stdlib Layer-0 geometric robot morphology & dynamic kinematic state specs.

EvidenceScene treats operating robot(s) as first-class geometric citizens of the MVCC scene
using pure Cartesian primitives ONLY (zero URDF/MJCF parsing, zero joint-space FK/IK, and
zero motor actuation ownership):
  - ``RobotSpec`` / ``EffectorSpec``: static physical hardware dimensions & coarse reach bounds.
  - ``RobotState`` / ``EffectorState``: dynamic cursor-pinned world link capsules, base pose,
    effector SE(3) poses, jaw openings, and held-entity bindings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any


def _freeze_mappings(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): _freeze_mappings(v) for k, v in obj.items()})
    if isinstance(obj, tuple):
        return tuple(_freeze_mappings(v) for v in obj)
    if isinstance(obj, list):
        return [_freeze_mappings(v) for v in obj]
    return obj


class _UnsetType:
    """Sentinel distinguishing omitted partial-update fields from explicit ``None`` values."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False


UNSET = _UnsetType()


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


def _opt_pos(name: str, val: Any) -> float | None:
    return _req_pos(name, val) if val is not None else None


def _opt_nonneg(name: str, val: Any) -> float | None:
    return _req_nonneg(name, val) if val is not None else None


def _opt_float(val: Any) -> float | None:
    return float(val) if val is not None else None


def _opt_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"Expected integer, got bool {val!r}")
    return int(val)


def _opt_str(val: Any) -> str | None:
    return str(val) if val is not None else None


def _opt_xy(val: Sequence[Any] | None) -> tuple[float, float] | None:
    if val is None:
        return None
    if len(val) != 2:
        raise ValueError(f"Expected 2-element XY coordinate, got {val!r}")
    x, y = float(val[0]), float(val[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"XY coordinates must be finite, got {val!r}")
    return (x, y)


def _opt_xyz(val: Sequence[Any] | None) -> tuple[float, float, float] | None:
    if val is None:
        return None
    if len(val) != 3:
        raise ValueError(f"Expected 3-element XYZ/XYYaw vector, got {val!r}")
    x, y, z = float(val[0]), float(val[1]), float(val[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"3D vector must be finite, got {val!r}")
    return (x, y, z)


def _opt_bounds4(val: Sequence[Any] | None) -> tuple[float, float, float, float] | None:
    if val is None:
        return None
    if len(val) != 4:
        raise ValueError(f"Expected 4-element XY bounds, got {val!r}")
    out = (float(val[0]), float(val[1]), float(val[2]), float(val[3]))
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"XY bounds must be finite, got {val!r}")
    return out


def _opt_range(val: Sequence[Any] | None) -> tuple[float, float] | None:
    if val is None:
        return None
    if len(val) != 2:
        raise ValueError(f"preferred_reach_range_m must have length 2, got {val!r}")
    lo, hi = float(val[0]), float(val[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < lo:
        raise ValueError(f"preferred_reach_range_m must satisfy 0 <= min <= max (finite), got {(lo, hi)!r}")
    return (lo, hi)


def _serialize_capsule(item: Any) -> Mapping[str, Any]:
    if hasattr(item, "to_dict") and callable(item.to_dict):
        return _freeze_mappings(dict(item.to_dict()))
    if isinstance(item, Mapping):
        return _freeze_mappings(dict(item))
    raise TypeError(f"Unsupported capsule entry type: {type(item).__name__}")


def _serialize_capsules_tuple(value: Sequence[Any] | None) -> tuple[Mapping[str, Any], ...]:
    if not value:
        return ()
    return tuple(_serialize_capsule(item) for item in value)


def _normalize_se3_opt(val: Any) -> tuple[tuple[float, float, float, float], ...] | None:
    if val is None:
        return None
    rows = val.tolist() if hasattr(val, "tolist") and callable(val.tolist) else list(val)
    if len(rows) != 4:
        raise ValueError(f"Expected 4x4 SE(3) matrix, got {len(rows)} rows")
    out: list[tuple[float, float, float, float]] = []
    for row in rows:
        if len(row) != 4:
            raise ValueError(f"Expected 4x4 SE(3) matrix row of length 4, got {len(row)}")
        vals = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("SE(3) matrix must contain finite entries")
        out.append(vals)
    return tuple(out)


@dataclass(frozen=True)
class GripperSpec:
    """Pure static physical end-effector geometry (per-query overrides or effector profile)."""

    max_jaw_width_m: float | None = None
    open_jaw_span_m: float | None = None
    finger_thickness_m: float = 0.015
    finger_pad_length_m: float = 0.045
    min_grasp_depth_m: float = 0.012
    wrist_to_tcp_m: float = 0.125
    tool_capsules_local: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_jaw_width_m", _opt_pos("max_jaw_width_m", self.max_jaw_width_m))
        object.__setattr__(self, "open_jaw_span_m", _opt_pos("open_jaw_span_m", self.open_jaw_span_m))
        object.__setattr__(self, "finger_thickness_m", _req_pos("finger_thickness_m", self.finger_thickness_m))
        object.__setattr__(self, "finger_pad_length_m", _req_nonneg("finger_pad_length_m", self.finger_pad_length_m))
        object.__setattr__(self, "min_grasp_depth_m", _req_nonneg("min_grasp_depth_m", self.min_grasp_depth_m))
        object.__setattr__(self, "wrist_to_tcp_m", _req_nonneg("wrist_to_tcp_m", self.wrist_to_tcp_m))
        object.__setattr__(self, "tool_capsules_local", _serialize_capsules_tuple(self.tool_capsules_local))

    def to_payload(self) -> dict[str, Any]:
        return {
            "max_jaw_width_m": _opt_float(self.max_jaw_width_m),
            "open_jaw_span_m": _opt_float(self.open_jaw_span_m),
            "finger_thickness_m": float(self.finger_thickness_m),
            "finger_pad_length_m": float(self.finger_pad_length_m),
            "min_grasp_depth_m": float(self.min_grasp_depth_m),
            "wrist_to_tcp_m": float(self.wrist_to_tcp_m),
            "tool_capsules_local": [dict(c) for c in self.tool_capsules_local],
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> GripperSpec:
        return cls(
            max_jaw_width_m=_opt_float(payload.get("max_jaw_width_m")),
            open_jaw_span_m=_opt_float(payload.get("open_jaw_span_m")),
            finger_thickness_m=float(payload.get("finger_thickness_m", 0.015)),
            finger_pad_length_m=float(payload.get("finger_pad_length_m", 0.045)),
            min_grasp_depth_m=float(payload.get("min_grasp_depth_m", 0.012)),
            wrist_to_tcp_m=float(payload.get("wrist_to_tcp_m", 0.125)),
            tool_capsules_local=_serialize_capsules_tuple(payload.get("tool_capsules_local")),
        )


@dataclass(frozen=True)
class ReachCapabilitySpec:
    """Coarse reach bounds used for soft candidate ranking and drop-slot reach filtering."""

    base_xy_m: tuple[float, float] | None = None
    r_vertical_max_m: float | None = None
    preferred_reach_range_m: tuple[float, float] | None = None
    max_approach_tilt_rad: float = 0.0
    open_jaw_span_m: float | None = None
    finger_pad_length_m: float = 0.045
    wrist_to_tcp_m: float = 0.125

    def __post_init__(self) -> None:
        if self.base_xy_m is not None:
            object.__setattr__(self, "base_xy_m", _opt_xy(self.base_xy_m))
        object.__setattr__(self, "r_vertical_max_m", _opt_pos("r_vertical_max_m", self.r_vertical_max_m))
        if self.preferred_reach_range_m is not None:
            object.__setattr__(self, "preferred_reach_range_m", _opt_range(self.preferred_reach_range_m))
        tilt = _req_nonneg("max_approach_tilt_rad", self.max_approach_tilt_rad)
        if tilt > math.pi + 1e-6:
            raise ValueError(f"max_approach_tilt_rad must be in [0, pi], got {tilt!r}")
        object.__setattr__(self, "max_approach_tilt_rad", tilt)
        object.__setattr__(self, "open_jaw_span_m", _opt_pos("open_jaw_span_m", self.open_jaw_span_m))
        object.__setattr__(self, "finger_pad_length_m", _req_nonneg("finger_pad_length_m", self.finger_pad_length_m))
        object.__setattr__(self, "wrist_to_tcp_m", _req_nonneg("wrist_to_tcp_m", self.wrist_to_tcp_m))

    def to_payload(self) -> dict[str, Any]:
        return {
            "base_xy_m": [float(self.base_xy_m[0]), float(self.base_xy_m[1])] if self.base_xy_m is not None else None,
            "r_vertical_max_m": _opt_float(self.r_vertical_max_m),
            "preferred_reach_range_m": (
                [float(self.preferred_reach_range_m[0]), float(self.preferred_reach_range_m[1])]
                if self.preferred_reach_range_m is not None
                else None
            ),
            "max_approach_tilt_rad": float(self.max_approach_tilt_rad),
            "open_jaw_span_m": _opt_float(self.open_jaw_span_m),
            "finger_pad_length_m": float(self.finger_pad_length_m),
            "wrist_to_tcp_m": float(self.wrist_to_tcp_m),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ReachCapabilitySpec:
        return cls(
            base_xy_m=_opt_xy(payload.get("base_xy_m")),
            r_vertical_max_m=_opt_float(payload.get("r_vertical_max_m")),
            preferred_reach_range_m=_opt_range(payload.get("preferred_reach_range_m")),
            max_approach_tilt_rad=float(payload.get("max_approach_tilt_rad", 0.0)),
            open_jaw_span_m=_opt_float(payload.get("open_jaw_span_m")),
            finger_pad_length_m=float(payload.get("finger_pad_length_m", 0.045)),
            wrist_to_tcp_m=float(payload.get("wrist_to_tcp_m", 0.125)),
        )


@dataclass(frozen=True)
class ParallelJawPadCalibration:
    """Calibrated opposing inner jaw-pad contact surfaces in TCP frame (opening along TCP +X).

    Matches ``EffectorState.jaw_axis_world`` (TCP +X). For synchronized aperture ``w = jaw_width_m``,
    the two opposing inner contact pad faces lie on ``x_local = ±(0.5 * aperture_scale * w + aperture_offset_m)``,
    spanning ``y_local in [y_center_local_m ± 0.5 * pad_width_y_m]`` and
    ``z_local in [z_center_local_m ± 0.5 * pad_length_z_m]``, with outward finger backing thickness
    ``finger_thickness_m`` and calibrated pad-to-surface spatial error bound ``contact_tol_m``.
    """

    pad_width_y_m: float
    pad_length_z_m: float
    finger_thickness_m: float = 0.012
    y_center_local_m: float = 0.0
    z_center_local_m: float = 0.0
    aperture_scale: float = 1.0
    aperture_offset_m: float = 0.0
    contact_tol_m: float = 0.006
    min_bilateral_pad_load_n: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "pad_width_y_m", _req_pos("pad_width_y_m", self.pad_width_y_m))
        object.__setattr__(self, "pad_length_z_m", _req_pos("pad_length_z_m", self.pad_length_z_m))
        object.__setattr__(self, "finger_thickness_m", _req_pos("finger_thickness_m", self.finger_thickness_m))
        for fname in ("y_center_local_m", "z_center_local_m", "aperture_offset_m"):
            v = float(getattr(self, fname))
            if not math.isfinite(v):
                raise ValueError(f"{fname} must be finite, got {v!r}")
            object.__setattr__(self, fname, v)
        object.__setattr__(self, "aperture_scale", _req_pos("aperture_scale", self.aperture_scale))
        tol = _req_pos("contact_tol_m", self.contact_tol_m)
        if tol > 0.020:
            raise ValueError(f"contact_tol_m ({tol}) must be <= 0.020 m")
        object.__setattr__(self, "contact_tol_m", tol)
        object.__setattr__(
            self,
            "min_bilateral_pad_load_n",
            _req_pos("min_bilateral_pad_load_n", self.min_bilateral_pad_load_n),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "pad_width_y_m": float(self.pad_width_y_m),
            "pad_length_z_m": float(self.pad_length_z_m),
            "finger_thickness_m": float(self.finger_thickness_m),
            "y_center_local_m": float(self.y_center_local_m),
            "z_center_local_m": float(self.z_center_local_m),
            "aperture_scale": float(self.aperture_scale),
            "aperture_offset_m": float(self.aperture_offset_m),
            "contact_tol_m": float(self.contact_tol_m),
            "min_bilateral_pad_load_n": float(self.min_bilateral_pad_load_n),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ParallelJawPadCalibration:
        return cls(
            pad_width_y_m=float(payload["pad_width_y_m"]),
            pad_length_z_m=float(payload["pad_length_z_m"]),
            finger_thickness_m=float(payload.get("finger_thickness_m", 0.012)),
            y_center_local_m=float(payload.get("y_center_local_m", 0.0)),
            z_center_local_m=float(payload.get("z_center_local_m", 0.0)),
            aperture_scale=float(payload.get("aperture_scale", 1.0)),
            aperture_offset_m=float(payload.get("aperture_offset_m", 0.0)),
            contact_tol_m=float(payload.get("contact_tol_m", 0.006)),
            min_bilateral_pad_load_n=float(payload.get("min_bilateral_pad_load_n", 0.5)),
        )


@dataclass(frozen=True)
class EffectorSpec:
    """Static geometric profile for one end-effector on a ``RobotSpec``."""

    tool_capsules_local: tuple[Any, ...] = ()
    max_jaw_width_m: float | None = None
    open_jaw_span_m: float | None = None
    finger_thickness_m: float = 0.015
    finger_pad_length_m: float = 0.045
    min_grasp_depth_m: float = 0.012
    wrist_to_tcp_m: float = 0.125
    r_vertical_max_m: float | None = None
    preferred_reach_range_m: tuple[float, float] | None = None
    max_approach_tilt_rad: float = 0.0
    reachable_radius_m: float | None = None
    min_reach_radius_m: float | None = None
    reachable_xy_bounds_local_m: tuple[float, float, float, float] | None = None
    jaw_pad_calibration: ParallelJawPadCalibration | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tool_capsules_local", _serialize_capsules_tuple(self.tool_capsules_local))
        object.__setattr__(self, "max_jaw_width_m", _opt_pos("max_jaw_width_m", self.max_jaw_width_m))
        object.__setattr__(self, "open_jaw_span_m", _opt_pos("open_jaw_span_m", self.open_jaw_span_m))
        object.__setattr__(self, "finger_thickness_m", _req_pos("finger_thickness_m", self.finger_thickness_m))
        object.__setattr__(self, "finger_pad_length_m", _req_nonneg("finger_pad_length_m", self.finger_pad_length_m))
        object.__setattr__(self, "min_grasp_depth_m", _req_nonneg("min_grasp_depth_m", self.min_grasp_depth_m))
        object.__setattr__(self, "wrist_to_tcp_m", _req_nonneg("wrist_to_tcp_m", self.wrist_to_tcp_m))
        object.__setattr__(self, "r_vertical_max_m", _opt_pos("r_vertical_max_m", self.r_vertical_max_m))
        if self.preferred_reach_range_m is not None:
            object.__setattr__(self, "preferred_reach_range_m", _opt_range(self.preferred_reach_range_m))
        tilt = _req_nonneg("max_approach_tilt_rad", self.max_approach_tilt_rad)
        if tilt > math.pi + 1e-6:
            raise ValueError(f"max_approach_tilt_rad must be in [0, pi], got {tilt!r}")
        object.__setattr__(self, "max_approach_tilt_rad", tilt)
        rmax = _opt_pos("reachable_radius_m", self.reachable_radius_m)
        rmin = _opt_nonneg("min_reach_radius_m", self.min_reach_radius_m)
        if rmax is not None and rmin is not None and rmin > rmax:
            raise ValueError(f"min_reach_radius_m ({rmin}) cannot exceed reachable_radius_m ({rmax})")
        object.__setattr__(self, "reachable_radius_m", rmax)
        object.__setattr__(self, "min_reach_radius_m", rmin)
        if self.reachable_xy_bounds_local_m is not None:
            object.__setattr__(self, "reachable_xy_bounds_local_m", _opt_bounds4(self.reachable_xy_bounds_local_m))
        if self.jaw_pad_calibration is not None:
            if isinstance(self.jaw_pad_calibration, ParallelJawPadCalibration):
                pass
            elif isinstance(self.jaw_pad_calibration, Mapping):
                object.__setattr__(
                    self, "jaw_pad_calibration", ParallelJawPadCalibration.from_payload(self.jaw_pad_calibration)
                )
            else:
                raise TypeError(
                    f"jaw_pad_calibration must be ParallelJawPadCalibration or mapping, got {type(self.jaw_pad_calibration).__name__}"
                )

    def to_gripper_spec(self) -> GripperSpec:
        return GripperSpec(
            max_jaw_width_m=self.max_jaw_width_m,
            open_jaw_span_m=self.open_jaw_span_m,
            finger_thickness_m=self.finger_thickness_m,
            finger_pad_length_m=self.finger_pad_length_m,
            min_grasp_depth_m=self.min_grasp_depth_m,
            wrist_to_tcp_m=self.wrist_to_tcp_m,
            tool_capsules_local=self.tool_capsules_local,
        )

    def to_reach_spec(self, *, base_xy_m: tuple[float, float] | None = None) -> ReachCapabilitySpec:
        return ReachCapabilitySpec(
            base_xy_m=base_xy_m,
            r_vertical_max_m=self.r_vertical_max_m,
            preferred_reach_range_m=self.preferred_reach_range_m,
            max_approach_tilt_rad=self.max_approach_tilt_rad,
            open_jaw_span_m=self.open_jaw_span_m,
            finger_pad_length_m=self.finger_pad_length_m,
            wrist_to_tcp_m=self.wrist_to_tcp_m,
        )

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "tool_capsules_local": [dict(c) for c in self.tool_capsules_local],
            "max_jaw_width_m": _opt_float(self.max_jaw_width_m),
            "open_jaw_span_m": _opt_float(self.open_jaw_span_m),
            "finger_thickness_m": float(self.finger_thickness_m),
            "finger_pad_length_m": float(self.finger_pad_length_m),
            "min_grasp_depth_m": float(self.min_grasp_depth_m),
            "wrist_to_tcp_m": float(self.wrist_to_tcp_m),
            "r_vertical_max_m": _opt_float(self.r_vertical_max_m),
            "preferred_reach_range_m": list(self.preferred_reach_range_m) if self.preferred_reach_range_m is not None else None,
            "max_approach_tilt_rad": float(self.max_approach_tilt_rad),
            "reachable_radius_m": _opt_float(self.reachable_radius_m),
            "min_reach_radius_m": _opt_float(self.min_reach_radius_m),
            "reachable_xy_bounds_local_m": (
                list(self.reachable_xy_bounds_local_m) if self.reachable_xy_bounds_local_m is not None else None
            ),
        }
        if self.jaw_pad_calibration is not None:
            out["jaw_pad_calibration"] = self.jaw_pad_calibration.to_payload()
        return out

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> EffectorSpec:
        raw_pad = payload.get("jaw_pad_calibration")
        pad_cal = (
            raw_pad
            if isinstance(raw_pad, ParallelJawPadCalibration)
            else (ParallelJawPadCalibration.from_payload(raw_pad) if isinstance(raw_pad, Mapping) else None)
        )
        return cls(
            tool_capsules_local=_serialize_capsules_tuple(payload.get("tool_capsules_local")),
            max_jaw_width_m=_opt_float(payload.get("max_jaw_width_m")),
            open_jaw_span_m=_opt_float(payload.get("open_jaw_span_m")),
            finger_thickness_m=float(payload.get("finger_thickness_m", 0.015)),
            finger_pad_length_m=float(payload.get("finger_pad_length_m", 0.045)),
            min_grasp_depth_m=float(payload.get("min_grasp_depth_m", 0.012)),
            wrist_to_tcp_m=float(payload.get("wrist_to_tcp_m", 0.125)),
            r_vertical_max_m=_opt_float(payload.get("r_vertical_max_m")),
            preferred_reach_range_m=_opt_range(payload.get("preferred_reach_range_m")),
            max_approach_tilt_rad=float(payload.get("max_approach_tilt_rad", 0.0)),
            reachable_radius_m=_opt_float(payload.get("reachable_radius_m")),
            min_reach_radius_m=_opt_float(payload.get("min_reach_radius_m")),
            reachable_xy_bounds_local_m=_opt_bounds4(payload.get("reachable_xy_bounds_local_m")),
            jaw_pad_calibration=pad_cal,
        )


@dataclass(frozen=True)
class RobotSpec:
    """Static Cartesian morphology profile for an operating robot registered in ``SceneStore``."""

    robot_id: str = "default"
    effectors: Mapping[str, EffectorSpec] = field(default_factory=lambda: MappingProxyType({"default": EffectorSpec()}))

    def __post_init__(self) -> None:
        rid = str(self.robot_id).strip()
        if not rid:
            raise ValueError("robot_id must be a non-empty string")
        object.__setattr__(self, "robot_id", rid)
        norm: dict[str, EffectorSpec] = {}
        for eid, es in (self.effectors or {}).items():
            if isinstance(es, EffectorSpec):
                norm[str(eid)] = es
            elif isinstance(es, Mapping):
                norm[str(eid)] = EffectorSpec.from_payload(es)
            else:
                raise TypeError(f"Unsupported effector spec for {eid!r}: {type(es).__name__}")
        if not norm:
            norm["default"] = EffectorSpec()
        object.__setattr__(self, "effectors", MappingProxyType(norm))

    def effector(self, effector_id: str = "default") -> EffectorSpec | None:
        if effector_id in self.effectors:
            return self.effectors[effector_id]
        if effector_id == "default" and len(self.effectors) == 1:
            return next(iter(self.effectors.values()))
        return None

    def to_payload(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "effectors": {eid: es.to_payload() for eid, es in self.effectors.items()},
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RobotSpec:
        raw_eff = payload.get("effectors") or {}
        effs = {str(k): EffectorSpec.from_payload(v) for k, v in raw_eff.items()}
        return cls(robot_id=str(payload.get("robot_id", "default")), effectors=effs)


@dataclass(frozen=True)
class EffectorState:
    """Dynamic world-frame state of one robot end-effector pinned at a ``SceneCursor``.

    Partial-update semantics (RFC 7396 merge-patch):
      - ``pose_se3=None`` / ``jaw_width_m=None`` preserve previously stored values.
      - ``pose_observed=False`` keeps a derived pose available for geometry while
        excluding it from measured effector-motion evidence.
      - ``held_entity_id=UNSET`` (default) preserves the previously stored held binding so
        high-rate pose streaming ``EffectorState(pose_se3=T)`` never silently releases a held item.
      - ``held_entity_id=None`` explicitly releases any currently held entity.
      - ``held_entity_id="<id>"`` atomically binds ``<id>`` as held by this effector.
    """

    pose_se3: tuple[tuple[float, float, float, float], ...] | None = None
    jaw_width_m: float | None = None
    held_entity_id: str | None | _UnsetType = UNSET
    link_capsules_world: tuple[Mapping[str, Any], ...] | None = None

    pose_observed: bool = True
    pad_contact_loads_n: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.pose_observed, bool):
            raise ValueError("pose_observed must be a boolean")
        if self.pose_se3 is not None:
            object.__setattr__(self, "pose_se3", _normalize_se3_opt(self.pose_se3))
        if self.jaw_width_m is not None:
            object.__setattr__(self, "jaw_width_m", _req_nonneg("jaw_width_m", self.jaw_width_m))
        if self.held_entity_id is not UNSET and self.held_entity_id is not None:
            hid = str(self.held_entity_id).strip()
            if not hid:
                raise ValueError("held_entity_id must be a non-empty string, None (to release), or UNSET (to preserve)")
            object.__setattr__(self, "held_entity_id", hid)
        if self.link_capsules_world is not None:
            object.__setattr__(self, "link_capsules_world", _serialize_capsules_tuple(self.link_capsules_world))
        if self.pad_contact_loads_n is not None:
            raw_l = self.pad_contact_loads_n
            if len(raw_l) != 2:
                raise ValueError(f"pad_contact_loads_n must be a 2-tuple (neg_x_n, pos_x_n), got {raw_l!r}")
            f_neg = _req_nonneg("pad_contact_loads_n[0]", raw_l[0])
            f_pos = _req_nonneg("pad_contact_loads_n[1]", raw_l[1])
            object.__setattr__(self, "pad_contact_loads_n", (f_neg, f_pos))

    @property
    def position_xyz_m(self) -> tuple[float, float, float] | None:
        if self.pose_se3 is None:
            return None
        return (float(self.pose_se3[0][3]), float(self.pose_se3[1][3]), float(self.pose_se3[2][3]))

    @property
    def jaw_axis_world(self) -> tuple[float, float, float] | None:
        if self.pose_se3 is None:
            return None
        return (float(self.pose_se3[0][0]), float(self.pose_se3[1][0]), float(self.pose_se3[2][0]))

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pose_se3": [list(row) for row in self.pose_se3] if self.pose_se3 is not None else None,
            "jaw_width_m": _opt_float(self.jaw_width_m),
        }
        if not self.pose_observed:
            out["pose_observed"] = False
        if self.held_entity_id is not UNSET:
            out["held_entity_id"] = self.held_entity_id
        if self.link_capsules_world is not None:
            out["link_capsules_world"] = [dict(c) for c in self.link_capsules_world]
        if self.pad_contact_loads_n is not None:
            out["pad_contact_loads_n"] = [float(self.pad_contact_loads_n[0]), float(self.pad_contact_loads_n[1])]
        return out

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> EffectorState:
        held: str | None | _UnsetType = (
            _opt_str(payload.get("held_entity_id")) if "held_entity_id" in payload else UNSET
        )
        raw_caps = payload.get("link_capsules_world")
        caps = _serialize_capsules_tuple(raw_caps) if raw_caps is not None else None
        raw_loads = payload.get("pad_contact_loads_n")
        loads = (float(raw_loads[0]), float(raw_loads[1])) if raw_loads is not None else None
        return cls(
            pose_se3=_normalize_se3_opt(payload.get("pose_se3")),
            jaw_width_m=_opt_float(payload.get("jaw_width_m")),
            held_entity_id=held,
            pose_observed=payload.get("pose_observed", True),
            link_capsules_world=caps,
            pad_contact_loads_n=loads,
        )


@dataclass(frozen=True)
class RobotState:
    """Dynamic world-frame Cartesian kinematics of an operating robot pinned at a ``SceneCursor``.

    Partial-update semantics:
      - ``base_pose_xyyaw=None`` preserves the prior base pose.
      - ``link_capsules_world=None`` (default) preserves prior world link capsules; passing
        ``link_capsules_world=()`` explicitly clears them.
      - Omitted effector IDs in ``effectors`` preserve their prior state; included effectors
        merge per ``EffectorState`` semantics.
    """

    robot_id: str = "default"
    base_pose_xyyaw: tuple[float, float, float] | None = None
    link_capsules_world: tuple[Mapping[str, Any], ...] | None = None
    effectors: Mapping[str, EffectorState] = field(default_factory=lambda: MappingProxyType({}))
    timestamp_ns: int | None = None
    clock_id: str | None = None

    def __post_init__(self) -> None:
        rid = str(self.robot_id).strip()
        if not rid:
            raise ValueError("robot_id must be a non-empty string")
        object.__setattr__(self, "robot_id", rid)
        if self.base_pose_xyyaw is not None:
            object.__setattr__(self, "base_pose_xyyaw", _opt_xyz(self.base_pose_xyyaw))
        if self.link_capsules_world is not None:
            object.__setattr__(self, "link_capsules_world", _serialize_capsules_tuple(self.link_capsules_world))
        norm: dict[str, EffectorState] = {}
        for eid, st in (self.effectors or {}).items():
            if isinstance(st, EffectorState):
                norm[str(eid)] = st
            elif isinstance(st, Mapping):
                norm[str(eid)] = EffectorState.from_payload(st)
            else:
                raise TypeError(f"Unsupported effector state for {eid!r}: {type(st).__name__}")
        if self.timestamp_ns is not None:
            object.__setattr__(self, "timestamp_ns", _opt_int(self.timestamp_ns))
        object.__setattr__(self, "effectors", MappingProxyType(norm))

    def effector(self, effector_id: str = "default") -> EffectorState | None:
        if effector_id in self.effectors:
            return self.effectors[effector_id]
        if effector_id == "default" and len(self.effectors) == 1:
            return next(iter(self.effectors.values()))
        return None

    @property
    def held_entity_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    st.held_entity_id
                    for st in self.effectors.values()
                    if isinstance(st.held_entity_id, str) and st.held_entity_id
                }
            )
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "base_pose_xyyaw": list(self.base_pose_xyyaw) if self.base_pose_xyyaw is not None else None,
            "link_capsules_world": (
                [dict(c) for c in self.link_capsules_world] if self.link_capsules_world is not None else None
            ),
            "effectors": {eid: st.to_payload() for eid, st in self.effectors.items()},
            "timestamp_ns": _opt_int(self.timestamp_ns),
            "clock_id": _opt_str(self.clock_id),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RobotState:
        raw_eff = payload.get("effectors") or {}
        effs = {str(k): EffectorState.from_payload(v) for k, v in raw_eff.items()}
        raw_caps = payload.get("link_capsules_world")
        caps = _serialize_capsules_tuple(raw_caps) if raw_caps is not None else None
        return cls(
            robot_id=str(payload.get("robot_id", "default")),
            base_pose_xyyaw=_opt_xyz(payload.get("base_pose_xyyaw")),
            link_capsules_world=caps,
            effectors=effs,
            timestamp_ns=_opt_int(payload.get("timestamp_ns")),
            clock_id=_opt_str(payload.get("clock_id")),
        )


__all__ = [
    "EffectorSpec",
    "EffectorState",
    "GripperSpec",
    "ParallelJawPadCalibration",
    "ReachCapabilitySpec",
    "RobotSpec",
    "RobotState",
    "UNSET",
]
