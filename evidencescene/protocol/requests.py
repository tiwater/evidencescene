"""Declarative, pure-stdlib Layer-0 write & scene parameter specs for EvidenceScene v0.13.0.

Contains ONLY caller-meaningful scene and physical parameters (zero internal algorithmic
tuning knobs and zero heavy perception or numerical dependencies).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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


def _opt_float(val: Any) -> float | None:
    return float(val) if val is not None else None


def _opt_int(val: Any) -> int | None:
    return int(val) if val is not None else None


def _opt_str(val: Any) -> str | None:
    return str(val) if val is not None else None


def _opt_xy(val: Sequence[Any] | None) -> tuple[float, float] | None:
    if val is None:
        return None
    return (float(val[0]), float(val[1]))


def _opt_xyz(val: Sequence[Any] | None) -> tuple[float, float, float] | None:
    if val is None:
        return None
    return (float(val[0]), float(val[1]), float(val[2]))


def _opt_uv(val: Sequence[Any] | None) -> tuple[int, int] | None:
    if val is None:
        return None
    return (int(val[0]), int(val[1]))


def _opt_bounds4(val: Sequence[Any] | None) -> tuple[float, float, float, float] | None:
    if val is None:
        return None
    if len(val) != 4:
        raise ValueError(f"Expected 4-element XY bounds, got {val!r}")
    return (float(val[0]), float(val[1]), float(val[2]), float(val[3]))


def _opt_se3(val: Any) -> tuple[tuple[float, float, float, float], ...] | None:
    if val is None:
        return None
    rows = val.tolist() if hasattr(val, "tolist") and callable(val.tolist) else list(val)
    if len(rows) != 4:
        raise ValueError(f"Expected 4x4 SE(3) matrix, got {len(rows)} rows")
    return tuple((float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in rows)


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
            "detect_intruders": self.effective_detect_intruders,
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
            detect_intruders=bool(raw_di) if raw_di is not None else (not fast),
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
    """Explicit entity lifecycle publication."""

    world_xyz_m: tuple[float, float, float] | None = None
    state: str = "in_fov_verified"
    fov_status: str = "in_fov"
    observing_camera_id: str | None = None
    effector_id: str | None = None
    station_xyyaw: tuple[float, float, float] | None = None
    reason: str = "runtime_lifecycle_update"
    metrics: Mapping[str, Any] | None = None
    cause: str = "observation"

    def __post_init__(self) -> None:
        if self.world_xyz_m is not None:
            object.__setattr__(self, "world_xyz_m", _opt_xyz(self.world_xyz_m))
        if self.station_xyyaw is not None:
            object.__setattr__(self, "station_xyyaw", _opt_xyz(self.station_xyyaw))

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
            state=str(payload.get("state", "in_fov_verified")),
            fov_status=str(payload.get("fov_status", "in_fov")),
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
        if self.bounds_xy_m is not None:
            object.__setattr__(self, "bounds_xy_m", _opt_bounds4(self.bounds_xy_m))
        if self.center_world_xyz_m is not None:
            object.__setattr__(self, "center_world_xyz_m", _opt_xyz(self.center_world_xyz_m))
        if self.half_extents_xy_m is not None:
            object.__setattr__(self, "half_extents_xy_m", _opt_xy(self.half_extents_xy_m))
        if self.seed_world_xyz_m is not None:
            object.__setattr__(self, "seed_world_xyz_m", _opt_xyz(self.seed_world_xyz_m))
        if self.polygon_xy_m is not None:
            object.__setattr__(self, "polygon_xy_m", tuple((float(p[0]), float(p[1])) for p in self.polygon_xy_m))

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
    depth_change_threshold_m: float = 0.008
    appearance_change_threshold: float = 8.0
    normal_change_threshold_deg: float = 18.0
    min_visible_pixels: int = 12
    occluder_margin_m: float = 0.015

    def __post_init__(self) -> None:
        object.__setattr__(self, "center_xyz_m", _opt_xyz(self.center_xyz_m))
        if self.camera_ids is not None:
            object.__setattr__(self, "camera_ids", tuple(str(c) for c in self.camera_ids))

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
        c = _opt_xyz(payload["center_xyz_m"])
        assert c is not None
        cams = payload.get("camera_ids")
        return cls(
            center_xyz_m=c,
            radius_m=float(payload["radius_m"]),
            camera_ids=tuple(str(x) for x in cams) if cams is not None else None,
            depth_change_threshold_m=float(payload.get("depth_change_threshold_m", 0.008)),
            appearance_change_threshold=float(payload.get("appearance_change_threshold", 8.0)),
            normal_change_threshold_deg=float(payload.get("normal_change_threshold_deg", 18.0)),
            min_visible_pixels=int(payload.get("min_visible_pixels", 12)),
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
            object.__setattr__(self, "item_footprint_xy_m", _opt_xy(self.item_footprint_xy_m))
        if self.reachable_xy_bounds_m is not None:
            object.__setattr__(self, "reachable_xy_bounds_m", _opt_bounds4(self.reachable_xy_bounds_m))
        if self.reachable_circles_xy_m is not None:
            norm_c = self.normalize_circles(self.reachable_circles_xy_m)
            object.__setattr__(self, "reachable_circles_xy_m", tuple(norm_c) if norm_c is not None else None)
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


__all__ = [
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
