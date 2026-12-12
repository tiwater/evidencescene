"""Declarative, pure-stdlib Layer-0 write & scene parameter specs for EvidenceScene v0.14.0.

Contains ONLY caller-meaningful scene and physical parameters (zero internal algorithmic
tuning knobs and zero heavy perception or numerical dependencies).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

from evidencescene.protocol.errors import InvalidRequestError
from evidencescene.protocol.types import SceneCursor


def _freeze_mappings(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): _freeze_mappings(v) for k, v in obj.items()})
    if isinstance(obj, tuple):
        return tuple(_freeze_mappings(v) for v in obj)
    if isinstance(obj, list):
        return [_freeze_mappings(v) for v in obj]
    return obj

CONTACT_MODES: frozenset[str] = frozenset(
    {
        "auto",
        "antipodal",
        "rim_pinch",
        "handle_wrap",
        "normal_press",
        "planar_push",
    }
)
# Closed vocabularies for spec enum fields. Each is exported so a code generator can
# discover the legal values instead of guessing them, and each is enforced at spec
# CONSTRUCTION time so an invalid value fails where it is written, not at the call.
ARTICULATION_KINDS: frozenset[str] = frozenset({"auto", "revolute", "prismatic"})
SCENE_IF_EXISTS: frozenset[str] = frozenset({"attach", "error"})
# Entity lifecycle vocabularies. They live in Layer 0 so a spec can reject an invalid
# value where it is written, rather than at the store. `spatial_state.records` imports
# these instead of defining its own, so there is exactly one source of truth.
ENTITY_LIFECYCLE_STATES: frozenset[str] = frozenset(
    {
        "in_fov_verified",
        "remembered_out_of_fov",
        "held_by_effector",
        "post_release_settling",
        "relocated_verified",
        "missing_after_revisit",
        "unknown",
    }
)
ENTITY_FOV_STATUSES: frozenset[str] = frozenset(
    {"in_fov", "out_of_fov", "occluded", "masked", "unknown"}
)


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


def _opt_str(val: Any) -> str | None:
    return str(val) if val is not None else None


def _opt_xy(val: Sequence[Any] | None) -> tuple[float, float] | None:
    if val is None:
        return None
    if len(val) != 2:
        raise ValueError(f"Expected 2-element XY vector, got {val!r}")
    x, y = float(val[0]), float(val[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"XY vector must be finite, got {val!r}")
    return (x, y)


def _opt_xyz(val: Sequence[Any] | None) -> tuple[float, float, float] | None:
    if val is None:
        return None
    if len(val) != 3:
        raise ValueError(f"Expected 3-element XYZ vector, got {val!r}")
    x, y, z = float(val[0]), float(val[1]), float(val[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"XYZ vector must be finite, got {val!r}")
    return (x, y, z)


def _require_xyz(field_name: str, value: Any) -> tuple[float, float, float]:
    message = f"{field_name} must contain exactly 3 finite XYZ coordinates"
    try:
        if isinstance(value, (str, bytes, Mapping)):
            raise ValueError(message)
        xyz = _opt_xyz(value)
    except (ValueError, TypeError, IndexError, OverflowError) as exc:
        raise InvalidRequestError(message) from exc
    if xyz is None:
        raise InvalidRequestError(message)
    return xyz


def _opt_uv(val: Sequence[Any] | None) -> tuple[int, int] | None:
    if val is None:
        return None
    if len(val) != 2:
        raise ValueError(f"Expected 2-element pixel UV, got {val!r}")
    return (int(val[0]), int(val[1]))


def _opt_bounds4(val: Sequence[Any] | None) -> tuple[float, float, float, float] | None:
    if val is None:
        return None
    if len(val) != 4:
        raise ValueError(f"Expected 4-element XY bounds, got {val!r}")
    out = (float(val[0]), float(val[1]), float(val[2]), float(val[3]))
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"XY bounds must be finite, got {val!r}")
    return out


def _opt_se3(val: Any) -> tuple[tuple[float, float, float, float], ...] | None:
    if val is None:
        return None
    rows = val.tolist() if hasattr(val, "tolist") and callable(val.tolist) else list(val)
    if len(rows) != 4:
        raise ValueError(f"Expected 4x4 SE(3) matrix, got {len(rows)} rows")
    out: list[tuple[float, float, float, float]] = []
    for r in rows:
        if len(r) != 4:
            raise ValueError(f"Expected 4x4 SE(3) matrix row of length 4, got {len(r)}")
        vals = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("SE(3) matrix must contain finite entries")
        out.append(vals)
    return tuple(out)


@dataclass(frozen=True)
class PlaneHint:
    """Optional measured/calibrated support-plane prior in the scene frame.

    Plane equation is ``n . p + offset_m = 0``. For a horizontal support plane at height
    ``z = height_z_m`` with upward normal ``(0, 0, 1)``, supply ``height_z_m=z`` directly
    and ``offset_m`` is computed automatically as ``-height_z_m``.

    This is a Layer-0 value type: pure stdlib, so a thin client can construct and send it
    without importing any geometry kernel.
    """

    owner_id: str = "tabletop"
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    offset_m: float = 0.0  # n . p + offset_m = 0
    rmse_m: float = 0.002
    height_z_m: float | None = None

    def __post_init__(self) -> None:
        n = (float(self.normal[0]), float(self.normal[1]), float(self.normal[2]))
        object.__setattr__(self, "normal", n)
        if self.height_z_m is not None:
            hz = float(self.height_z_m)
            if not math.isfinite(hz):
                raise ValueError("PlaneHint.height_z_m must be finite")
            object.__setattr__(self, "height_z_m", hz)
            # For n = (nx, ny, nz) passing through (0, 0, height_z_m): nz * height_z_m + offset_m = 0
            nz = n[2] if abs(n[2]) > 1e-9 else 1.0
            object.__setattr__(self, "offset_m", -nz * hz)
        else:
            off = float(self.offset_m)
            object.__setattr__(self, "offset_m", off)
            if abs(n[0]) < 1e-9 and abs(n[1]) < 1e-9 and abs(n[2]) > 1e-9:
                object.__setattr__(self, "height_z_m", -off / n[2])

    @classmethod
    def horizontal(cls, height_z_m: float, *, owner_id: str = "tabletop", rmse_m: float = 0.002) -> PlaneHint:
        """Construct a horizontal Z-up support plane at ``z = height_z_m`` without manual sign negation."""
        return cls(owner_id=owner_id, normal=(0.0, 0.0, 1.0), height_z_m=float(height_z_m), rmse_m=float(rmse_m))

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner_id": str(self.owner_id),
            "normal": [float(v) for v in self.normal],
            "offset_m": float(self.offset_m),
            "rmse_m": float(self.rmse_m),
            "height_z_m": None if self.height_z_m is None else float(self.height_z_m),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PlaneHint:
        n = payload.get("normal", (0.0, 0.0, 1.0))
        hz = payload.get("height_z_m")
        return cls(
            owner_id=str(payload.get("owner_id", "tabletop")),
            normal=(float(n[0]), float(n[1]), float(n[2])),
            offset_m=float(payload.get("offset_m", 0.0)),
            rmse_m=float(payload.get("rmse_m", 0.002)),
            height_z_m=None if hz is None else float(hz),
        )


@dataclass(frozen=True)
class IngestConfig:
    """Caller-meaningful volumetric pipeline, timing, and MVCC options for ``SceneWriter.ingest_frames``."""

    clock_id: str | None = None
    observation_ns: int | None = None
    evidence_source: str = "sensor"
    observation_tag: str | None = None
    stride: int = 3
    enable_entity_graph: bool = True
    enable_clearance_field: bool = True
    enable_tracking: bool = False
    detect_intruders: bool = True
    tracking_entity_ids: tuple[str, ...] | None = None
    entity_graph_mode: str = "auto"
    far_plane_is_free_space: bool | None = None
    drop_stale_observation: bool = False
    invalidate_free_history: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.stride, bool) or int(self.stride) < 1:
            raise ValueError(f"IngestConfig.stride must be an integer >= 1, got {self.stride!r}")
        object.__setattr__(self, "stride", int(self.stride))
        if self.tracking_entity_ids is not None:
            object.__setattr__(self, "tracking_entity_ids", tuple(str(x) for x in self.tracking_entity_ids))
        egm = str(self.entity_graph_mode or "auto").strip().lower()
        if egm not in ("auto", "hybrid", "mask_free", "mask_assisted"):
            raise ValueError(
                f"Unsupported entity_graph_mode {egm!r}; expected 'auto', 'hybrid', 'mask_free', or 'mask_assisted'"
            )
        object.__setattr__(self, "entity_graph_mode", egm)

    def to_payload(self) -> dict[str, Any]:
        return {
            "clock_id": self.clock_id,
            "observation_ns": _opt_int(self.observation_ns),
            "evidence_source": str(self.evidence_source),
            "observation_tag": self.observation_tag,
            "stride": int(self.stride),
            "enable_entity_graph": bool(self.enable_entity_graph),
            "enable_clearance_field": bool(self.enable_clearance_field),
            "enable_tracking": bool(self.enable_tracking),
            "detect_intruders": bool(self.detect_intruders),
            "tracking_entity_ids": list(self.tracking_entity_ids) if self.tracking_entity_ids is not None else None,
            "entity_graph_mode": str(self.entity_graph_mode),
            "far_plane_is_free_space": (
                bool(self.far_plane_is_free_space) if self.far_plane_is_free_space is not None else None
            ),
            "drop_stale_observation": bool(self.drop_stale_observation),
            "invalidate_free_history": bool(self.invalidate_free_history),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> IngestConfig:
        t_ids = payload.get("tracking_entity_ids")
        fp = payload.get("far_plane_is_free_space")
        return cls(
            clock_id=_opt_str(payload.get("clock_id")),
            observation_ns=_opt_int(payload.get("observation_ns")),
            evidence_source=str(payload.get("evidence_source", "sensor")),
            observation_tag=_opt_str(payload.get("observation_tag")),
            stride=int(payload.get("stride", 3)),
            enable_entity_graph=bool(payload.get("enable_entity_graph", True)),
            enable_clearance_field=bool(payload.get("enable_clearance_field", True)),
            enable_tracking=bool(payload.get("enable_tracking", False)),
            detect_intruders=bool(payload.get("detect_intruders", True)),
            tracking_entity_ids=tuple(str(x) for x in t_ids) if t_ids is not None else None,
            entity_graph_mode=str(payload.get("entity_graph_mode", "auto")),
            far_plane_is_free_space=bool(fp) if fp is not None else None,
            drop_stale_observation=bool(payload.get("drop_stale_observation", False)),
            invalidate_free_history=bool(payload.get("invalidate_free_history", False)),
        )


@dataclass(frozen=True)
class TrackConfig:
    """Tracking options for ``SceneWriter.track_step`` (full or sub-step ``fast=True``)."""

    clock_id: str | None = None
    observation_ns: int | None = None
    entity_ids: tuple[str, ...] | None = None
    detect_intruders: bool | None = None
    fast: bool = False
    roi_radius_m: float = 0.18
    stride: int = 4
    retain_frames: bool = False

    def __post_init__(self) -> None:
        if self.entity_ids is not None:
            object.__setattr__(self, "entity_ids", tuple(str(x) for x in self.entity_ids))
        object.__setattr__(self, "roi_radius_m", _req_pos("roi_radius_m", self.roi_radius_m))
        if isinstance(self.stride, bool) or int(self.stride) < 1:
            raise ValueError(f"TrackConfig.stride must be an integer >= 1, got {self.stride!r}")
        object.__setattr__(self, "stride", int(self.stride))

    @property
    def effective_detect_intruders(self) -> bool:
        if self.detect_intruders is not None:
            return bool(self.detect_intruders)
        return not bool(self.fast)

    def to_payload(self) -> dict[str, Any]:
        return {
            "clock_id": self.clock_id,
            "observation_ns": _opt_int(self.observation_ns),
            "entity_ids": list(self.entity_ids) if self.entity_ids is not None else None,
            "detect_intruders": bool(self.detect_intruders) if self.detect_intruders is not None else None,
            "fast": bool(self.fast),
            "roi_radius_m": float(self.roi_radius_m),
            "stride": int(self.stride),
            "retain_frames": bool(self.retain_frames),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> TrackConfig:
        eids = payload.get("entity_ids")
        fast = bool(payload.get("fast", False))
        raw_di = payload.get("detect_intruders")
        return cls(
            clock_id=_opt_str(payload.get("clock_id")),
            observation_ns=_opt_int(payload.get("observation_ns")),
            entity_ids=tuple(str(x) for x in eids) if eids is not None else None,
            detect_intruders=bool(raw_di) if raw_di is not None else None,
            fast=fast,
            roi_radius_m=float(payload.get("roi_radius_m", 0.18)),
            stride=int(payload.get("stride", 4)),
            retain_frames=bool(payload.get("retain_frames", False)),
        )


# ------------------------------------------------------------------
# Entity State Transition Specs (for SceneWriter.update_entity)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class HoldEntity:
    """Bind an entity as held by a robot effector (syncs RobotState + entity_lifecycles)."""

    robot_id: str = "default"
    effector_id: str = "default"
    effector_pose_se3: tuple[tuple[float, float, float, float], ...] | None = None

    def __post_init__(self) -> None:
        if self.effector_pose_se3 is not None:
            object.__setattr__(self, "effector_pose_se3", _opt_se3(self.effector_pose_se3))

    def to_payload(self) -> dict[str, Any]:
        return {
            "transition": "hold",
            "robot_id": str(self.robot_id),
            "effector_id": str(self.effector_id),
            "effector_pose_se3": [list(r) for r in self.effector_pose_se3] if self.effector_pose_se3 is not None else None,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> HoldEntity:
        return cls(
            robot_id=str(payload.get("robot_id", "default")),
            effector_id=str(payload.get("effector_id", "default")),
            effector_pose_se3=_opt_se3(payload.get("effector_pose_se3")),
        )


@dataclass(frozen=True)
class ReleaseEntity:
    """Release a held entity from a robot effector (syncs RobotState + entity_lifecycles)."""

    robot_id: str = "default"
    effector_id: str = "default"
    release_xyz_m: tuple[float, float, float] | None = None
    settling: bool = True

    def __post_init__(self) -> None:
        if self.release_xyz_m is not None:
            object.__setattr__(self, "release_xyz_m", _opt_xyz(self.release_xyz_m))

    def to_payload(self) -> dict[str, Any]:
        return {
            "transition": "release",
            "robot_id": str(self.robot_id),
            "effector_id": str(self.effector_id),
            "release_xyz_m": list(self.release_xyz_m) if self.release_xyz_m is not None else None,
            "settling": bool(self.settling),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ReleaseEntity:
        return cls(
            robot_id=str(payload.get("robot_id", "default")),
            effector_id=str(payload.get("effector_id", "default")),
            release_xyz_m=_opt_xyz(payload.get("release_xyz_m")),
            settling=bool(payload.get("settling", True)),
        )


@dataclass(frozen=True)
class RelocateEntity:
    """Record (and optionally volumetrically verify) relocation of an entity to a new pose or region."""

    world_xyz_m: tuple[float, float, float] | None = None
    camera_id: str | None = None
    pixel_uv: tuple[int, int] | None = None
    station_xyyaw: tuple[float, float, float] | None = None
    verify: bool = True
    surface_tol_m: float = 0.025
    occlude_margin_m: float = 0.015
    min_appearance_similarity: float = 0.35
    region_id: str | None = None
    whole_cavity_verify: bool = False
    min_added_volume_cm3: float = 3.0
    robot_id: str = "default"
    effector_id: str = "default"

    def __post_init__(self) -> None:
        if self.world_xyz_m is not None:
            object.__setattr__(self, "world_xyz_m", _opt_xyz(self.world_xyz_m))
        if self.pixel_uv is not None:
            object.__setattr__(self, "pixel_uv", _opt_uv(self.pixel_uv))
        if self.station_xyyaw is not None:
            object.__setattr__(self, "station_xyyaw", _opt_xyz(self.station_xyyaw))

    def to_payload(self) -> dict[str, Any]:
        return {
            "transition": "relocate",
            "world_xyz_m": list(self.world_xyz_m) if self.world_xyz_m is not None else None,
            "camera_id": _opt_str(self.camera_id),
            "pixel_uv": list(self.pixel_uv) if self.pixel_uv is not None else None,
            "station_xyyaw": list(self.station_xyyaw) if self.station_xyyaw is not None else None,
            "verify": bool(self.verify),
            "surface_tol_m": float(self.surface_tol_m),
            "occlude_margin_m": float(self.occlude_margin_m),
            "min_appearance_similarity": float(self.min_appearance_similarity),
            "region_id": _opt_str(self.region_id),
            "whole_cavity_verify": bool(self.whole_cavity_verify),
            "min_added_volume_cm3": float(self.min_added_volume_cm3),
            "robot_id": str(self.robot_id),
            "effector_id": str(self.effector_id),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RelocateEntity:
        return cls(
            world_xyz_m=_opt_xyz(payload.get("world_xyz_m")),
            camera_id=_opt_str(payload.get("camera_id")),
            pixel_uv=_opt_uv(payload.get("pixel_uv")),
            station_xyyaw=_opt_xyz(payload.get("station_xyyaw")),
            verify=bool(payload.get("verify", True)),
            surface_tol_m=float(payload.get("surface_tol_m", 0.025)),
            occlude_margin_m=float(payload.get("occlude_margin_m", 0.015)),
            min_appearance_similarity=float(payload.get("min_appearance_similarity", 0.35)),
            region_id=_opt_str(payload.get("region_id")),
            whole_cavity_verify=bool(payload.get("whole_cavity_verify", False)),
            min_added_volume_cm3=float(payload.get("min_added_volume_cm3", 3.0)),
            robot_id=str(payload.get("robot_id", "default")),
            effector_id=str(payload.get("effector_id", "default")),
        )


@dataclass(frozen=True)
class LifecycleUpdate:
    """Explicit entity lifecycle publication.

    ``state`` and ``fov_status`` default to ``"unknown"``. They must never default to a
    verified value: ``in_fov_verified`` / ``relocated_verified`` are engine-derived
    conclusions, and the runtime corroborates them against retained calibrated views
    before accepting the write. A caller that cannot supply such evidence publishes a
    non-verified state.
    """

    world_xyz_m: tuple[float, float, float] | None = None
    state: str = "unknown"
    fov_status: str = "unknown"
    observing_camera_id: str | None = None
    effector_id: str | None = None
    station_xyyaw: tuple[float, float, float] | None = None
    reason: str = "runtime_lifecycle_update"
    metrics: Mapping[str, Any] | None = None
    cause: str = "observation"

    def __post_init__(self) -> None:
        if str(self.state) not in ENTITY_LIFECYCLE_STATES:
            raise ValueError(
                f"LifecycleUpdate.state must be one of {sorted(ENTITY_LIFECYCLE_STATES)}, "
                f"got {self.state!r}"
            )
        if str(self.fov_status) not in ENTITY_FOV_STATUSES:
            raise ValueError(
                f"LifecycleUpdate.fov_status must be one of {sorted(ENTITY_FOV_STATUSES)}, "
                f"got {self.fov_status!r}"
            )
        if self.world_xyz_m is not None:
            object.__setattr__(self, "world_xyz_m", _opt_xyz(self.world_xyz_m))
        if self.station_xyyaw is not None:
            object.__setattr__(self, "station_xyyaw", _opt_xyz(self.station_xyyaw))
        if self.metrics is not None:
            object.__setattr__(self, "metrics", _freeze_mappings(self.metrics))

    def to_payload(self) -> dict[str, Any]:
        return {
            "transition": "lifecycle",
            "world_xyz_m": list(self.world_xyz_m) if self.world_xyz_m is not None else None,
            "state": str(self.state),
            "fov_status": str(self.fov_status),
            "observing_camera_id": _opt_str(self.observing_camera_id),
            "effector_id": _opt_str(self.effector_id),
            "station_xyyaw": list(self.station_xyyaw) if self.station_xyyaw is not None else None,
            "reason": str(self.reason),
            "metrics": dict(self.metrics) if self.metrics is not None else None,
            "cause": str(self.cause),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LifecycleUpdate:
        m = payload.get("metrics")
        return cls(
            world_xyz_m=_opt_xyz(payload.get("world_xyz_m")),
            state=str(payload.get("state", "unknown")),
            fov_status=str(payload.get("fov_status", "unknown")),
            observing_camera_id=_opt_str(payload.get("observing_camera_id")),
            effector_id=_opt_str(payload.get("effector_id")),
            station_xyyaw=_opt_xyz(payload.get("station_xyyaw")),
            reason=str(payload.get("reason", "runtime_lifecycle_update")),
            metrics=dict(m) if isinstance(m, Mapping) else None,
            cause=str(payload.get("cause", "observation")),
        )


EntityUpdateSpec = HoldEntity | ReleaseEntity | RelocateEntity | LifecycleUpdate


def parse_entity_update(payload: Mapping[str, Any]) -> EntityUpdateSpec:
    kind = str(payload.get("transition", "")).strip().lower()
    if kind == "hold":
        return HoldEntity.from_payload(payload)
    if kind == "release":
        return ReleaseEntity.from_payload(payload)
    if kind == "relocate":
        return RelocateEntity.from_payload(payload)
    if kind == "lifecycle":
        return LifecycleUpdate.from_payload(payload)
    raise ValueError(f"Unsupported entity update transition {kind!r}; expected 'hold', 'release', 'relocate', or 'lifecycle'")


# ------------------------------------------------------------------
# Persistent Workspace Geometry Specs (Receptacles, Region Memory, Fixtures)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class ReceptacleSpec:
    """Declarative geometry and mode spec for ``SceneWriter.upsert_receptacle``."""

    receptacle_id: str
    mode: str = "container"
    bounds_xy_m: tuple[float, float, float, float] | None = None
    center_world_xyz_m: tuple[float, float, float] | None = None
    half_extents_xy_m: tuple[float, float] | None = None
    floor_z_m: float | None = None
    rim_z_m: float | None = None
    support_plane_z_m: float | None = None
    entity_id: str | None = None
    seed_world_xyz_m: tuple[float, float, float] | None = None
    wall_peel_m: float | None = None
    polygon_xy_m: tuple[tuple[float, float], ...] | None = None
    camera_id: str | None = None
    union_with_bounds: bool = False
    expand_footprint: bool = False

    def __post_init__(self) -> None:
        rid = str(self.receptacle_id).strip()
        if not rid:
            raise ValueError("ReceptacleSpec.receptacle_id must be a non-empty string")
        object.__setattr__(self, "receptacle_id", rid)
        if self.bounds_xy_m is not None:
            object.__setattr__(self, "bounds_xy_m", _opt_bounds4(self.bounds_xy_m))
        if self.center_world_xyz_m is not None:
            object.__setattr__(self, "center_world_xyz_m", _opt_xyz(self.center_world_xyz_m))
        if self.half_extents_xy_m is not None:
            he = _opt_xy(self.half_extents_xy_m)
            assert he is not None
            if he[0] <= 0.0 or he[1] <= 0.0:
                raise ValueError(f"half_extents_xy_m must be positive, got {he!r}")
            object.__setattr__(self, "half_extents_xy_m", he)
        if self.floor_z_m is not None:
            object.__setattr__(self, "floor_z_m", _req_finite("floor_z_m", self.floor_z_m))
        if self.rim_z_m is not None:
            object.__setattr__(self, "rim_z_m", _req_finite("rim_z_m", self.rim_z_m))
        if self.support_plane_z_m is not None:
            object.__setattr__(self, "support_plane_z_m", _req_finite("support_plane_z_m", self.support_plane_z_m))
        if self.wall_peel_m is not None:
            object.__setattr__(self, "wall_peel_m", _req_nonneg("wall_peel_m", self.wall_peel_m))
        if self.seed_world_xyz_m is not None:
            object.__setattr__(self, "seed_world_xyz_m", _opt_xyz(self.seed_world_xyz_m))
        if self.polygon_xy_m is not None:
            pts = tuple(_opt_xy(p) for p in self.polygon_xy_m)
            object.__setattr__(self, "polygon_xy_m", pts)

    def to_payload(self) -> dict[str, Any]:
        return {
            "receptacle_id": str(self.receptacle_id),
            "mode": str(self.mode),
            "bounds_xy_m": list(self.bounds_xy_m) if self.bounds_xy_m is not None else None,
            "center_world_xyz_m": list(self.center_world_xyz_m) if self.center_world_xyz_m is not None else None,
            "half_extents_xy_m": list(self.half_extents_xy_m) if self.half_extents_xy_m is not None else None,
            "floor_z_m": _opt_float(self.floor_z_m),
            "rim_z_m": _opt_float(self.rim_z_m),
            "support_plane_z_m": _opt_float(self.support_plane_z_m),
            "entity_id": _opt_str(self.entity_id),
            "seed_world_xyz_m": list(self.seed_world_xyz_m) if self.seed_world_xyz_m is not None else None,
            "wall_peel_m": _opt_float(self.wall_peel_m),
            "polygon_xy_m": (
                [[float(pt[0]), float(pt[1])] for pt in self.polygon_xy_m]
                if self.polygon_xy_m is not None
                else None
            ),
            "camera_id": _opt_str(self.camera_id),
            "union_with_bounds": bool(self.union_with_bounds),
            "expand_footprint": bool(self.expand_footprint),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ReceptacleSpec:
        raw_poly = payload.get("polygon_xy_m")
        poly = tuple((float(pt[0]), float(pt[1])) for pt in raw_poly) if raw_poly is not None else None
        return cls(
            receptacle_id=str(payload["receptacle_id"]),
            mode=str(payload.get("mode", "container")),
            bounds_xy_m=_opt_bounds4(payload.get("bounds_xy_m")),
            center_world_xyz_m=_opt_xyz(payload.get("center_world_xyz_m")),
            half_extents_xy_m=_opt_xy(payload.get("half_extents_xy_m")),
            floor_z_m=_opt_float(payload.get("floor_z_m")),
            rim_z_m=_opt_float(payload.get("rim_z_m")),
            support_plane_z_m=_opt_float(payload.get("support_plane_z_m")),
            entity_id=_opt_str(payload.get("entity_id")),
            seed_world_xyz_m=_opt_xyz(payload.get("seed_world_xyz_m")),
            wall_peel_m=_opt_float(payload.get("wall_peel_m")),
            polygon_xy_m=poly,
            camera_id=_opt_str(payload.get("camera_id")),
            union_with_bounds=bool(payload.get("union_with_bounds", False)),
            expand_footprint=bool(payload.get("expand_footprint", False)),
        )


@dataclass(frozen=True)
class RegionMergeParams:
    """Merge close-up frames into persistent interior memory for a receptacle."""

    region_id: str
    replace: bool = False
    max_age_revisions: int | None = None
    update_entity_graph: bool = True
    update_clearance_field: bool = True
    plane_z_m: float | None = None
    dedup_radius_m: float = 0.045
    clock_id: str | None = None
    observation_ns: int | None = None

    def __post_init__(self) -> None:
        rid = str(self.region_id).strip()
        if not rid:
            raise ValueError("RegionMergeParams.region_id must be a non-empty string")
        object.__setattr__(self, "region_id", rid)
        if self.max_age_revisions is not None:
            mar = _opt_int(self.max_age_revisions)
            assert mar is not None
            if mar < 0:
                raise ValueError(f"max_age_revisions must be non-negative, got {mar!r}")
            object.__setattr__(self, "max_age_revisions", mar)
        if self.plane_z_m is not None:
            object.__setattr__(self, "plane_z_m", _req_finite("plane_z_m", self.plane_z_m))
        object.__setattr__(self, "dedup_radius_m", _req_nonneg("dedup_radius_m", self.dedup_radius_m))

    def to_payload(self) -> dict[str, Any]:
        return {
            "op": "merge",
            "region_id": str(self.region_id),
            "replace": bool(self.replace),
            "max_age_revisions": _opt_int(self.max_age_revisions),
            "update_entity_graph": bool(self.update_entity_graph),
            "update_clearance_field": bool(self.update_clearance_field),
            "plane_z_m": _opt_float(self.plane_z_m),
            "dedup_radius_m": float(self.dedup_radius_m),
            "clock_id": self.clock_id,
            "observation_ns": _opt_int(self.observation_ns),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RegionMergeParams:
        return cls(
            region_id=str(payload["region_id"]),
            replace=bool(payload.get("replace", False)),
            max_age_revisions=_opt_int(payload.get("max_age_revisions")),
            update_entity_graph=bool(payload.get("update_entity_graph", True)),
            update_clearance_field=bool(payload.get("update_clearance_field", True)),
            plane_z_m=_opt_float(payload.get("plane_z_m")),
            dedup_radius_m=float(payload.get("dedup_radius_m", 0.045)),
            clock_id=_opt_str(payload.get("clock_id")),
            observation_ns=_opt_int(payload.get("observation_ns")),
        )


@dataclass(frozen=True)
class RegionClearParams:
    """Clear persisted interior memory and region clearance voxels for ``region_id``."""

    region_id: str

    def to_payload(self) -> dict[str, Any]:
        return {"op": "clear", "region_id": str(self.region_id)}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RegionClearParams:
        return cls(region_id=str(payload["region_id"]))


RegionMemorySpec = RegionMergeParams | RegionClearParams


def parse_region_memory(payload: Mapping[str, Any]) -> RegionMemorySpec:
    op = str(payload.get("op", "merge")).strip().lower()
    if op == "merge":
        return RegionMergeParams.from_payload(payload)
    if op == "clear":
        return RegionClearParams.from_payload(payload)
    raise ValueError(f"Unsupported region memory op {op!r}; expected 'merge' or 'clear'")


@dataclass(frozen=True)
class PrismaticFixtureSpec:
    """Register a 1-DoF prismatic (sliding drawer/panel) articulated fixture."""

    fixture_id: str
    camera_id: str
    pixel_uv: tuple[int, int]
    pull_normal_xy: tuple[float, float]
    baseline_state: str = "closed"

    def __post_init__(self) -> None:
        object.__setattr__(self, "pixel_uv", _opt_uv(self.pixel_uv))
        object.__setattr__(self, "pull_normal_xy", _opt_xy(self.pull_normal_xy))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "prismatic",
            "fixture_id": str(self.fixture_id),
            "camera_id": str(self.camera_id),
            "pixel_uv": list(self.pixel_uv),
            "pull_normal_xy": list(self.pull_normal_xy),
            "baseline_state": str(self.baseline_state),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PrismaticFixtureSpec:
        uv = _opt_uv(payload["pixel_uv"])
        pn = _opt_xy(payload["pull_normal_xy"])
        assert uv is not None and pn is not None
        return cls(
            fixture_id=str(payload["fixture_id"]),
            camera_id=str(payload["camera_id"]),
            pixel_uv=uv,
            pull_normal_xy=pn,
            baseline_state=str(payload.get("baseline_state", "closed")),
        )


@dataclass(frozen=True)
class RevoluteFixtureSpec:
    """Register a 1-DoF revolute (hinged door/lid) articulated fixture."""

    fixture_id: str
    camera_id: str
    pixel_uv: tuple[int, int]
    hinge_xyz_m: tuple[float, float, float]
    hinge_axis: str = "z"
    baseline_state: str = "closed"

    def __post_init__(self) -> None:
        object.__setattr__(self, "pixel_uv", _opt_uv(self.pixel_uv))
        object.__setattr__(self, "hinge_xyz_m", _opt_xyz(self.hinge_xyz_m))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "revolute",
            "fixture_id": str(self.fixture_id),
            "camera_id": str(self.camera_id),
            "pixel_uv": list(self.pixel_uv),
            "hinge_xyz_m": list(self.hinge_xyz_m),
            "hinge_axis": str(self.hinge_axis),
            "baseline_state": str(self.baseline_state),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RevoluteFixtureSpec:
        uv = _opt_uv(payload["pixel_uv"])
        hinge = _opt_xyz(payload["hinge_xyz_m"])
        assert uv is not None and hinge is not None
        return cls(
            fixture_id=str(payload["fixture_id"]),
            camera_id=str(payload["camera_id"]),
            pixel_uv=uv,
            hinge_xyz_m=hinge,
            hinge_axis=str(payload.get("hinge_axis", "z")),
            baseline_state=str(payload.get("baseline_state", "closed")),
        )


@dataclass(frozen=True)
class ReanchorFixtureSpec:
    """Re-anchor an existing revolute fixture after base relocation or VO epoch abstention."""

    fixture_id: str
    hinge_xyz_m: tuple[float, float, float] | None = None
    camera_id: str | None = None
    panel_pixel_uv: tuple[int, int] | None = None
    panel_xyz_m: tuple[float, float, float] | None = None
    closed_panel_normal_xyz: tuple[float, float, float] | None = None
    hinge_axis: str | None = None
    baseline_state: str | None = None
    preserve_baseline_state: bool = True

    def __post_init__(self) -> None:
        if self.hinge_xyz_m is not None:
            object.__setattr__(self, "hinge_xyz_m", _opt_xyz(self.hinge_xyz_m))
        if self.panel_pixel_uv is not None:
            object.__setattr__(self, "panel_pixel_uv", _opt_uv(self.panel_pixel_uv))
        if self.panel_xyz_m is not None:
            object.__setattr__(self, "panel_xyz_m", _opt_xyz(self.panel_xyz_m))
        if self.closed_panel_normal_xyz is not None:
            object.__setattr__(self, "closed_panel_normal_xyz", _opt_xyz(self.closed_panel_normal_xyz))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "reanchor_revolute",
            "fixture_id": str(self.fixture_id),
            "hinge_xyz_m": list(self.hinge_xyz_m) if self.hinge_xyz_m is not None else None,
            "camera_id": self.camera_id,
            "panel_pixel_uv": list(self.panel_pixel_uv) if self.panel_pixel_uv is not None else None,
            "panel_xyz_m": list(self.panel_xyz_m) if self.panel_xyz_m is not None else None,
            "closed_panel_normal_xyz": list(self.closed_panel_normal_xyz) if self.closed_panel_normal_xyz is not None else None,
            "hinge_axis": self.hinge_axis,
            "baseline_state": self.baseline_state,
            "preserve_baseline_state": bool(self.preserve_baseline_state),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ReanchorFixtureSpec:
        return cls(
            fixture_id=str(payload["fixture_id"]),
            hinge_xyz_m=_opt_xyz(payload.get("hinge_xyz_m")),
            camera_id=_opt_str(payload.get("camera_id")),
            panel_pixel_uv=_opt_uv(payload.get("panel_pixel_uv")),
            panel_xyz_m=_opt_xyz(payload.get("panel_xyz_m")),
            closed_panel_normal_xyz=_opt_xyz(payload.get("closed_panel_normal_xyz")),
            hinge_axis=_opt_str(payload.get("hinge_axis")),
            baseline_state=_opt_str(payload.get("baseline_state")),
            preserve_baseline_state=bool(payload.get("preserve_baseline_state", True)),
        )


FixtureSpec = PrismaticFixtureSpec | RevoluteFixtureSpec | ReanchorFixtureSpec


def parse_fixture_spec(payload: Mapping[str, Any]) -> FixtureSpec:
    kind = str(payload.get("kind", "")).strip().lower()
    if kind == "prismatic":
        return PrismaticFixtureSpec.from_payload(payload)
    if kind == "revolute":
        return RevoluteFixtureSpec.from_payload(payload)
    if kind == "reanchor_revolute":
        return ReanchorFixtureSpec.from_payload(payload)
    raise ValueError(f"Unsupported fixture spec kind {kind!r}; expected 'prismatic', 'revolute', or 'reanchor_revolute'")


# ------------------------------------------------------------------
# Core Query Parameter Specs (Pixels, ROI Change, Drop Slots)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class PixelQueryItem:
    """Single calibrated 2D pixel backprojection query item."""

    camera_id: str
    u: float
    v: float
    patch_radius_px: int = 2

    def __post_init__(self) -> None:
        cid = str(self.camera_id).strip()
        if not cid:
            raise ValueError("PixelQueryItem.camera_id must be a non-empty string")
        object.__setattr__(self, "camera_id", cid)
        object.__setattr__(self, "u", _req_finite("u", self.u))
        object.__setattr__(self, "v", _req_finite("v", self.v))
        if isinstance(self.patch_radius_px, bool) or int(self.patch_radius_px) < 0:
            raise ValueError(f"patch_radius_px must be a non-negative integer, got {self.patch_radius_px!r}")
        object.__setattr__(self, "patch_radius_px", int(self.patch_radius_px))

    def to_payload(self) -> dict[str, Any]:
        return {
            "camera_id": str(self.camera_id),
            "u": float(self.u),
            "v": float(self.v),
            "patch_radius_px": int(self.patch_radius_px),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PixelQueryItem:
        return cls(
            camera_id=str(payload["camera_id"]),
            u=float(payload["u"]),
            v=float(payload["v"]),
            patch_radius_px=int(payload.get("patch_radius_px", 2)),
        )


@dataclass(frozen=True)
class RoiChangeQuery:
    """Declarative local 3D ROI micro-change query attached to ``SceneQueries.changes``."""

    center_xyz_m: tuple[float, float, float]
    radius_m: float
    camera_ids: tuple[str, ...] | None = None
    depth_change_threshold_m: float = 0.006
    appearance_change_threshold: float = 0.14
    normal_change_threshold_deg: float = 12.0
    min_visible_pixels: int = 8
    occluder_margin_m: float = 0.015

    def __post_init__(self) -> None:
        object.__setattr__(self, "center_xyz_m", _require_xyz("center_xyz_m", self.center_xyz_m))
        object.__setattr__(self, "radius_m", _req_pos("radius_m", self.radius_m))
        if self.camera_ids is not None:
            object.__setattr__(self, "camera_ids", tuple(str(c) for c in self.camera_ids))
        object.__setattr__(
            self,
            "depth_change_threshold_m",
            _req_nonneg("depth_change_threshold_m", self.depth_change_threshold_m),
        )
        app_thr = _req_nonneg("appearance_change_threshold", self.appearance_change_threshold)
        if app_thr > 1.0:
            raise ValueError(
                f"appearance_change_threshold must be in [0.0, 1.0] (1 - Lab similarity), got {app_thr!r}"
            )
        object.__setattr__(self, "appearance_change_threshold", app_thr)
        norm_thr = _req_nonneg("normal_change_threshold_deg", self.normal_change_threshold_deg)
        if norm_thr > 180.0:
            raise ValueError(f"normal_change_threshold_deg must be in [0.0, 180.0], got {norm_thr!r}")
        object.__setattr__(self, "normal_change_threshold_deg", norm_thr)
        if isinstance(self.min_visible_pixels, bool) or int(self.min_visible_pixels) < 1:
            raise ValueError(f"min_visible_pixels must be >= 1, got {self.min_visible_pixels!r}")
        object.__setattr__(self, "min_visible_pixels", int(self.min_visible_pixels))
        object.__setattr__(self, "occluder_margin_m", _req_nonneg("occluder_margin_m", self.occluder_margin_m))

    def to_payload(self) -> dict[str, Any]:
        return {
            "center_xyz_m": list(self.center_xyz_m),
            "radius_m": float(self.radius_m),
            "camera_ids": list(self.camera_ids) if self.camera_ids is not None else None,
            "depth_change_threshold_m": float(self.depth_change_threshold_m),
            "appearance_change_threshold": float(self.appearance_change_threshold),
            "normal_change_threshold_deg": float(self.normal_change_threshold_deg),
            "min_visible_pixels": int(self.min_visible_pixels),
            "occluder_margin_m": float(self.occluder_margin_m),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> RoiChangeQuery:
        cams = payload.get("camera_ids")
        return cls(
            center_xyz_m=payload.get("center_xyz_m"),
            radius_m=float(payload["radius_m"]),
            camera_ids=tuple(str(x) for x in cams) if cams is not None else None,
            depth_change_threshold_m=float(payload.get("depth_change_threshold_m", 0.006)),
            appearance_change_threshold=float(payload.get("appearance_change_threshold", 0.14)),
            normal_change_threshold_deg=float(payload.get("normal_change_threshold_deg", 12.0)),
            min_visible_pixels=int(payload.get("min_visible_pixels", 8)),
            occluder_margin_m=float(payload.get("occluder_margin_m", 0.015)),
        )


@dataclass(frozen=True)
class DropSlotQueryParams:
    """Declarative request contract for ``SceneQueries.propose_drop_slots`` (incl. directional/region free space)."""

    region_id: str | None = None
    item_footprint_xy_m: tuple[float, float] | None = None
    item_entity_id: str | None = None
    item_yaw_rad: float | None = None
    max_slots: int = 4
    min_wall_margin_m: float = 0.015
    min_clearance_m: float = 0.020
    allow_stable_stacking: bool = False
    max_stack_height_m: float | None = None
    packing_mode: str = "balanced"
    allow_tight_fallback: bool = False
    reachable_xy_bounds_m: tuple[float, float, float, float] | None = None
    reachable_circles_xy_m: tuple[dict[str, Any], ...] | None = None
    direction: str | None = None
    include_free_space: bool = False
    observer_camera_id: str | None = None
    require_post_baseline: bool = False

    def __post_init__(self) -> None:
        if self.item_footprint_xy_m is not None:
            fp = _opt_xy(self.item_footprint_xy_m)
            assert fp is not None
            if fp[0] <= 0.0 or fp[1] <= 0.0:
                raise ValueError(f"item_footprint_xy_m must be positive, got {fp!r}")
            object.__setattr__(self, "item_footprint_xy_m", fp)
        if self.item_yaw_rad is not None:
            object.__setattr__(self, "item_yaw_rad", _req_finite("item_yaw_rad", self.item_yaw_rad))
        if isinstance(self.max_slots, bool) or int(self.max_slots) < 1:
            raise ValueError(f"max_slots must be an integer >= 1, got {self.max_slots!r}")
        object.__setattr__(self, "max_slots", int(self.max_slots))
        object.__setattr__(self, "min_wall_margin_m", _req_nonneg("min_wall_margin_m", self.min_wall_margin_m))
        object.__setattr__(self, "min_clearance_m", _req_nonneg("min_clearance_m", self.min_clearance_m))
        if self.max_stack_height_m is not None:
            object.__setattr__(self, "max_stack_height_m", _req_pos("max_stack_height_m", self.max_stack_height_m))
        if self.reachable_xy_bounds_m is not None:
            object.__setattr__(self, "reachable_xy_bounds_m", _opt_bounds4(self.reachable_xy_bounds_m))
        if self.reachable_circles_xy_m is not None:
            norm_c = self.normalize_circles(self.reachable_circles_xy_m)
            object.__setattr__(
                self,
                "reachable_circles_xy_m",
                tuple(_freeze_mappings(c) for c in norm_c) if norm_c is not None else None,
            )
        if self.direction is not None:
            d_norm = str(self.direction).strip().lower()
            if d_norm not in ("front", "back", "left", "right", "center"):
                raise ValueError(
                    f"Unsupported direction {d_norm!r}; expected 'front', 'back', 'left', 'right', or 'center'"
                )
            object.__setattr__(self, "direction", d_norm)
        pack_mode = str(self.packing_mode or "balanced").strip().lower()
        if pack_mode not in ("balanced", "tight", "auto"):
            raise ValueError(f"Unsupported packing_mode {pack_mode!r}; expected 'balanced', 'tight', or 'auto'")
        object.__setattr__(self, "packing_mode", pack_mode)
        if pack_mode == "auto":
            object.__setattr__(self, "allow_tight_fallback", True)

    @staticmethod
    def normalize_circles(circles: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]] | None:
        if circles is None:
            return None
        out: list[dict[str, Any]] = []
        for c in circles:
            cd = dict(c)
            if "center_xy_m" in cd and cd["center_xy_m"] is not None:
                cxy = cd["center_xy_m"]
                cd["center_xy_m"] = [float(cxy[0]), float(cxy[1])]
            if "max_radius_m" in cd and cd["max_radius_m"] is not None:
                cd["max_radius_m"] = float(cd["max_radius_m"])
            if "min_radius_m" in cd and cd["min_radius_m"] is not None:
                cd["min_radius_m"] = float(cd["min_radius_m"])
            out.append(cd)
        return out

    def to_payload(self) -> dict[str, Any]:
        return {
            "region_id": _opt_str(self.region_id),
            "item_footprint_xy_m": list(self.item_footprint_xy_m) if self.item_footprint_xy_m is not None else None,
            "item_entity_id": self.item_entity_id,
            "item_yaw_rad": _opt_float(self.item_yaw_rad),
            "max_slots": int(self.max_slots),
            "min_wall_margin_m": float(self.min_wall_margin_m),
            "min_clearance_m": float(self.min_clearance_m),
            "allow_stable_stacking": bool(self.allow_stable_stacking),
            "max_stack_height_m": _opt_float(self.max_stack_height_m),
            "packing_mode": str(self.packing_mode),
            "allow_tight_fallback": bool(self.allow_tight_fallback),
            "reachable_xy_bounds_m": list(self.reachable_xy_bounds_m) if self.reachable_xy_bounds_m is not None else None,
            "reachable_circles_xy_m": self.normalize_circles(self.reachable_circles_xy_m),
            "direction": _opt_str(self.direction),
            "include_free_space": bool(self.include_free_space),
            "observer_camera_id": _opt_str(self.observer_camera_id),
            "require_post_baseline": bool(self.require_post_baseline),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> DropSlotQueryParams:
        raw_circles = cls.normalize_circles(payload.get("reachable_circles_xy_m"))
        return cls(
            region_id=_opt_str(payload.get("region_id")),
            item_footprint_xy_m=_opt_xy(payload.get("item_footprint_xy_m")),
            item_entity_id=_opt_str(payload.get("item_entity_id")),
            item_yaw_rad=_opt_float(payload.get("item_yaw_rad")),
            max_slots=int(payload.get("max_slots", 4)),
            min_wall_margin_m=float(payload.get("min_wall_margin_m", 0.015)),
            min_clearance_m=float(payload.get("min_clearance_m", 0.020)),
            allow_stable_stacking=bool(payload.get("allow_stable_stacking", False)),
            max_stack_height_m=_opt_float(payload.get("max_stack_height_m")),
            packing_mode=str(payload.get("packing_mode", "balanced") or "balanced"),
            allow_tight_fallback=bool(payload.get("allow_tight_fallback", False)),
            reachable_xy_bounds_m=_opt_bounds4(payload.get("reachable_xy_bounds_m")),
            reachable_circles_xy_m=tuple(raw_circles) if raw_circles is not None else None,
            direction=_opt_str(payload.get("direction")),
            include_free_space=bool(payload.get("include_free_space", False)),
            observer_camera_id=_opt_str(payload.get("observer_camera_id")),
            require_post_baseline=bool(payload.get("require_post_baseline", False)),
        )


@dataclass(frozen=True)
class ContactProposalParams:
    """Layer-0 spec for ``SceneQueries.propose_contacts``.

    ``propose_contacts`` used to take 22 flat keyword-only parameters -- the only Plane-2
    method that did not use a spec object, while ``check_clearance`` / ``verify`` /
    ``measure_precision`` all take closed frozen dataclass unions. Cursor arguments stay
    on the method: they are the MVCC envelope, not proposal parameters.
    """

    contact_mode: str = "auto"
    keep_upright: bool = False
    max_tilt_rad: float | None = None
    max_candidates: int = 8
    robot_id: str = "default"
    effector_id: str = "default"
    gripper_override: Any = None
    reach_override: Any = None
    include_grasp_geometry: bool = False
    seed_world_xyz_m: tuple[float, float, float] | None = None
    push_target_xy_m: tuple[float, float] | None = None
    entity_obb: Any = None
    support_plane_z_m: float | None = None
    avoid_parts: tuple[str, ...] = ()
    part_regions_3d: Mapping[str, Any] | None = None
    external_part_scores: Mapping[str, Any] | None = None
    prior_label_or_spec_id: str | None = None
    prior_spec: Mapping[str, Any] | None = None
    entity_mask_by_camera: Mapping[str, Any] | None = None
    mask_hints: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if str(self.contact_mode) not in CONTACT_MODES:
            raise ValueError(
                f"ContactProposalParams.contact_mode must be one of {sorted(CONTACT_MODES)}, "
                f"got {self.contact_mode!r}"
            )
        if self.seed_world_xyz_m is not None:
            object.__setattr__(self, "seed_world_xyz_m", _opt_xyz(self.seed_world_xyz_m))
        if self.push_target_xy_m is not None:
            object.__setattr__(self, "push_target_xy_m", _opt_xy(self.push_target_xy_m))
        object.__setattr__(self, "avoid_parts", tuple(str(x) for x in self.avoid_parts))
        object.__setattr__(self, "mask_hints", tuple(self.mask_hints))
        for name in ("part_regions_3d", "external_part_scores", "prior_spec", "entity_mask_by_camera"):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, _freeze_mappings(val))

    def to_payload(self) -> dict[str, Any]:
        return {
            "contact_mode": str(self.contact_mode),
            "keep_upright": bool(self.keep_upright),
            "max_tilt_rad": None if self.max_tilt_rad is None else float(self.max_tilt_rad),
            "max_candidates": int(self.max_candidates),
            "robot_id": str(self.robot_id),
            "effector_id": str(self.effector_id),
            "gripper_override": self.gripper_override,
            "reach_override": self.reach_override,
            "include_grasp_geometry": bool(self.include_grasp_geometry),
            "seed_world_xyz_m": list(self.seed_world_xyz_m) if self.seed_world_xyz_m is not None else None,
            "push_target_xy_m": list(self.push_target_xy_m) if self.push_target_xy_m is not None else None,
            "entity_obb": self.entity_obb,
            "support_plane_z_m": None if self.support_plane_z_m is None else float(self.support_plane_z_m),
            "avoid_parts": list(self.avoid_parts),
            "part_regions_3d": None if self.part_regions_3d is None else dict(self.part_regions_3d),
            "external_part_scores": None if self.external_part_scores is None else dict(self.external_part_scores),
            "prior_label_or_spec_id": _opt_str(self.prior_label_or_spec_id),
            "prior_spec": None if self.prior_spec is None else dict(self.prior_spec),
            "entity_mask_by_camera": None if self.entity_mask_by_camera is None else dict(self.entity_mask_by_camera),
            "mask_hints": list(self.mask_hints),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ContactProposalParams:
        return cls(
            contact_mode=str(payload.get("contact_mode", "auto")),
            keep_upright=bool(payload.get("keep_upright", False)),
            max_tilt_rad=_opt_float(payload.get("max_tilt_rad")),
            max_candidates=int(payload.get("max_candidates", 8)),
            robot_id=str(payload.get("robot_id", "default")),
            effector_id=str(payload.get("effector_id", "default")),
            gripper_override=payload.get("gripper_override"),
            reach_override=payload.get("reach_override"),
            include_grasp_geometry=bool(payload.get("include_grasp_geometry", False)),
            seed_world_xyz_m=_opt_xyz(payload.get("seed_world_xyz_m")),
            push_target_xy_m=_opt_xy(payload.get("push_target_xy_m")),
            entity_obb=payload.get("entity_obb"),
            support_plane_z_m=_opt_float(payload.get("support_plane_z_m")),
            avoid_parts=tuple(str(x) for x in (payload.get("avoid_parts") or ())),
            part_regions_3d=payload.get("part_regions_3d"),
            external_part_scores=payload.get("external_part_scores"),
            prior_label_or_spec_id=_opt_str(payload.get("prior_label_or_spec_id")),
            prior_spec=payload.get("prior_spec"),
            entity_mask_by_camera=payload.get("entity_mask_by_camera"),
            mask_hints=tuple(payload.get("mask_hints") or ()),
        )



@dataclass(frozen=True)
class ArticulationQueryParams:
    """Layer-0 spec for ``SceneQueries.query_articulation``.

    ``query_articulation`` used to take 13 flat keyword-only parameters, six of them bare
    numeric thresholds. Cursor arguments ``at_cursor`` / ``expected_cursor`` stay on the
    method (MVCC envelope); ``before_cursor`` is a domain cursor -- the prior observation
    the articulation is measured against -- so it belongs here.
    """

    kind: str = "auto"
    hinge_xyz_m: tuple[float, float, float] | None = None
    axis_xyz: tuple[float, float, float] | None = None
    before_cursor: Any = None
    closed_threshold_rad: float = 0.14
    open_threshold_rad: float = 0.45
    max_opening_angle_rad: float = 2.4
    closed_threshold_m: float = 0.025
    open_threshold_m: float = 0.080
    max_travel_m: float = 0.45
    camera_ids: tuple[str, ...] | None = None
    robot_id: str = "default"

    def __post_init__(self) -> None:
        if str(self.kind) not in ARTICULATION_KINDS:
            raise ValueError(
                f"ArticulationQueryParams.kind must be one of {sorted(ARTICULATION_KINDS)}, "
                f"got {self.kind!r}"
            )
        if self.hinge_xyz_m is not None:
            object.__setattr__(self, "hinge_xyz_m", _opt_xyz(self.hinge_xyz_m))
        if self.axis_xyz is not None:
            object.__setattr__(self, "axis_xyz", _opt_xyz(self.axis_xyz))
        if self.camera_ids is not None:
            object.__setattr__(self, "camera_ids", tuple(str(c) for c in self.camera_ids))

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": str(self.kind),
            "hinge_xyz_m": list(self.hinge_xyz_m) if self.hinge_xyz_m is not None else None,
            "axis_xyz": list(self.axis_xyz) if self.axis_xyz is not None else None,
            "before_cursor": self.before_cursor,
            "closed_threshold_rad": float(self.closed_threshold_rad),
            "open_threshold_rad": float(self.open_threshold_rad),
            "max_opening_angle_rad": float(self.max_opening_angle_rad),
            "closed_threshold_m": float(self.closed_threshold_m),
            "open_threshold_m": float(self.open_threshold_m),
            "max_travel_m": float(self.max_travel_m),
            "camera_ids": list(self.camera_ids) if self.camera_ids is not None else None,
            "robot_id": str(self.robot_id),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ArticulationQueryParams:
        return cls(
            kind=str(payload.get("kind", "auto")),
            hinge_xyz_m=_opt_xyz(payload.get("hinge_xyz_m")),
            axis_xyz=_opt_xyz(payload.get("axis_xyz")),
            before_cursor=payload.get("before_cursor"),
            closed_threshold_rad=float(payload.get("closed_threshold_rad", 0.14)),
            open_threshold_rad=float(payload.get("open_threshold_rad", 0.45)),
            max_opening_angle_rad=float(payload.get("max_opening_angle_rad", 2.4)),
            closed_threshold_m=float(payload.get("closed_threshold_m", 0.025)),
            open_threshold_m=float(payload.get("open_threshold_m", 0.080)),
            max_travel_m=float(payload.get("max_travel_m", 0.45)),
            camera_ids=(tuple(str(c) for c in payload["camera_ids"]) if payload.get("camera_ids") is not None else None),
            robot_id=str(payload.get("robot_id", "default")),
        )



@dataclass(frozen=True)
class SceneResetParams:
    """Start an epoch with optional optimistic concurrency and fixture-frame transfer."""

    expected_cursor: SceneCursor | None = None
    reason: str = "explicit_reset"
    epoch_transform_4x4: Sequence[Sequence[float]] | None = None
    preserve_fixtures: bool | None = None


@dataclass(frozen=True)
class SceneOpenParams:
    """Layer-0 spec for ``SceneClient.open_scene``.

    ``open_scene`` used to take 10 flat keyword-only parameters, seven of them storage and
    voxelisation tuning knobs. Grouping them keeps the connection-level call readable and
    makes the scene-construction options a closed, versionable set.
    """

    frame_id: str = "world"
    robot: Any = None
    if_exists: str = "attach"
    voxel_size_m: float | None = None
    max_points: int | None = None
    planar_cell_size_m: float | None = None
    max_retained_rgbd_revisions: int | None = None
    max_retained_rgbd_bytes: int | None = None
    max_retained_rgbd_window_ns: int | None = None
    max_pinned_cursors: int | None = None

    def __post_init__(self) -> None:
        if str(self.if_exists) not in SCENE_IF_EXISTS:
            raise ValueError(
                f"SceneOpenParams.if_exists must be one of {sorted(SCENE_IF_EXISTS)}, "
                f"got {self.if_exists!r}"
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "frame_id": str(self.frame_id),
            "robot": self.robot,
            "if_exists": str(self.if_exists),
            "voxel_size_m": self.voxel_size_m,
            "max_points": self.max_points,
            "planar_cell_size_m": self.planar_cell_size_m,
            "max_retained_rgbd_revisions": self.max_retained_rgbd_revisions,
            "max_retained_rgbd_bytes": self.max_retained_rgbd_bytes,
            "max_retained_rgbd_window_ns": self.max_retained_rgbd_window_ns,
            "max_pinned_cursors": self.max_pinned_cursors,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SceneOpenParams:
        return cls(
            frame_id=str(payload.get("frame_id", "world")),
            robot=payload.get("robot"),
            if_exists=str(payload.get("if_exists", "attach")),
            voxel_size_m=_opt_float(payload.get("voxel_size_m")),
            max_points=payload.get("max_points"),
            planar_cell_size_m=_opt_float(payload.get("planar_cell_size_m")),
            max_retained_rgbd_revisions=payload.get("max_retained_rgbd_revisions"),
            max_retained_rgbd_bytes=payload.get("max_retained_rgbd_bytes"),
            max_retained_rgbd_window_ns=payload.get("max_retained_rgbd_window_ns"),
            max_pinned_cursors=payload.get("max_pinned_cursors"),
        )



__all__ = [
    "ARTICULATION_KINDS",
    "ENTITY_FOV_STATUSES",
    "ENTITY_LIFECYCLE_STATES",
    "ArticulationQueryParams",
    "SCENE_IF_EXISTS",
    "SceneOpenParams",
    "SceneResetParams",
    "ContactProposalParams",
    "CONTACT_MODES",
    "DropSlotQueryParams",
    "EntityUpdateSpec",
    "FixtureSpec",
    "HoldEntity",
    "IngestConfig",
    "LifecycleUpdate",
    "PixelQueryItem",
    "PrismaticFixtureSpec",
    "ReanchorFixtureSpec",
    "ReceptacleSpec",
    "RegionClearParams",
    "RegionMemorySpec",
    "RegionMergeParams",
    "ReleaseEntity",
    "RelocateEntity",
    "RevoluteFixtureSpec",
    "RoiChangeQuery",
    "TrackConfig",
    "parse_entity_update",
    "parse_fixture_spec",
    "parse_region_memory",
]
