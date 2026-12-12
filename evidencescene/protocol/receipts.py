"""Layer-0 pure-stdlib frozen Receipt dataclasses for EvidenceScene v0.14.0.

Every public ``SceneWriter``, ``SceneQueries``, and ``SceneViewer`` method returns a typed,
immutable Receipt dataclass exposing:
  - ``cursor: SceneCursor`` (ONE canonical MVCC revision cursor — never ``scene_cursor``)
  - ``status: str`` (ONE canonical verdict/status vocabulary — never duplicate ``decision``)
  - ``.to_dict() -> dict[str, Any]`` and ``@classmethod from_dict(...)``
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import math
from types import MappingProxyType
from typing import Any

from evidencescene.protocol.types import SceneCursor, freeze_mappings, json_sanitize


def _empty_mapping() -> Mapping[str, Any]:
    return MappingProxyType({})


class _FrozenReceiptBase:
    """Base mixin enforcing read-only ``MappingProxyType`` immutability on all receipt mappings."""

    def __post_init__(self) -> None:
        for f in fields(self):  # type: ignore[arg-type]
            val = getattr(self, f.name)
            if isinstance(val, Mapping):
                object.__setattr__(self, f.name, freeze_mappings(val))
            elif isinstance(val, tuple) and val:
                if any(isinstance(item, (Mapping, list, tuple)) for item in val):
                    object.__setattr__(self, f.name, tuple(freeze_mappings(item) for item in val))


def _parse_cursor(
    payload: Mapping[str, Any],
    *,
    default_scene_id: str = "",
) -> SceneCursor:
    raw = payload.get("cursor")
    if raw is None:
        raw = payload.get("scene_cursor")
    if raw is None and isinstance(payload.get("snapshot"), Mapping):
        raw = payload["snapshot"].get("cursor")
    if raw is not None:
        return SceneCursor.from_any(raw, default_scene_id=default_scene_id or None)
    return SceneCursor(scene_id=str(default_scene_id), epoch=0, revision=0)


def _parse_opt_cursor(
    raw: Any,
    *,
    default_scene_id: str = "",
) -> SceneCursor | None:
    if raw is None:
        return None
    return SceneCursor.from_any(raw, default_scene_id=default_scene_id or None)


def _opt_float(val: Any) -> float | None:
    return float(val) if val is not None else None


def _opt_int(val: Any) -> int | None:
    return int(val) if val is not None else None


def _opt_xyz(val: Any) -> tuple[float, float, float] | None:
    if val is None:
        return None
    return (float(val[0]), float(val[1]), float(val[2]))


def _opt_hw(val: Any) -> tuple[int, int] | None:
    if val is None:
        return None
    return (int(val[0]), int(val[1]))


def _clean_data_dict(payload: Mapping[str, Any], *, drop_keys: frozenset[str] = frozenset()) -> dict[str, Any]:
    skip = drop_keys | {"cursor", "scene_cursor", "decision"}
    return {str(k): json_sanitize(v) for k, v in payload.items() if str(k) not in skip}


def _extract_status(payload: Mapping[str, Any], default: str = "ok") -> str:
    st = payload.get("status")
    dec = payload.get("decision")
    if dec is not None and (st is None or (str(st) == "ok" and str(dec) != "ok")):
        return str(dec)
    if st is not None:
        return str(st)
    if payload.get("verdict") is not None:
        return str(payload["verdict"])
    if payload.get("state") is not None:
        return str(payload["state"])
    return default


@dataclass(frozen=True)
class WriteReceipt(_FrozenReceiptBase):
    """Typed receipt for scene mutations and operator commands."""

    cursor: SceneCursor
    status: str = "ok"
    subject_id: str | None = None
    data: Mapping[str, Any] = field(default_factory=_empty_mapping)
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "subject_id": self.subject_id,
            "data": json_sanitize(self.data),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> WriteReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        status = _extract_status(payload, default="ok")
        subj = (
            payload.get("subject_id")
            or payload.get("robot_id")
            or payload.get("entity_id")
            or payload.get("fixture_id")
            or payload.get("region_id")
            or payload.get("anchor_id")
            or payload.get("spec_id")
        )
        metrics = dict(payload.get("metrics") or {})
        if isinstance(payload.get("data"), Mapping) and set(payload.keys()) <= {
            "cursor",
            "status",
            "subject_id",
            "data",
            "metrics",
        }:
            data = dict(payload["data"])
        else:
            data = _clean_data_dict(payload, drop_keys=frozenset({"status", "subject_id", "metrics"}))
        return cls(
            cursor=cur,
            status=status,
            subject_id=str(subj) if subj is not None else None,
            data=data,
            metrics=metrics,
        )


@dataclass(frozen=True)
class IngestReceipt(_FrozenReceiptBase):
    """Typed receipt for ``SceneWriter.ingest_frames``."""

    cursor: SceneCursor
    status: str = "ok"
    stale_dropped: bool = False
    support_plane_z_m: float = 0.0
    support_planes: tuple[Mapping[str, Any], ...] = ()
    entity_states_3d: Mapping[str, Any] = field(default_factory=_empty_mapping)
    entity_lifecycles: Mapping[str, Any] = field(default_factory=_empty_mapping)
    relation_edges: tuple[Mapping[str, Any], ...] = ()
    volumetric_graph: Mapping[str, Any] | None = None
    tracking: Mapping[str, Any] | None = None
    ingest_timing_ms: Mapping[str, Any] = field(default_factory=_empty_mapping)
    reference_poses_xyz_m: Mapping[str, Any] = field(default_factory=_empty_mapping)
    evicted_auto_entity_count: int = 0
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "stale_dropped": bool(self.stale_dropped),
            "support_plane_z_m": float(self.support_plane_z_m),
            "support_planes": [json_sanitize(pl) for pl in self.support_planes],
            "entity_states_3d": json_sanitize(self.entity_states_3d),
            "entity_lifecycles": json_sanitize(self.entity_lifecycles),
            "relation_edges": [json_sanitize(e) for e in self.relation_edges],
            "volumetric_graph": json_sanitize(self.volumetric_graph),
            "tracking": json_sanitize(self.tracking),
            "ingest_timing_ms": json_sanitize(self.ingest_timing_ms),
            "reference_poses_xyz_m": json_sanitize(self.reference_poses_xyz_m),
            "evicted_auto_entity_count": int(self.evicted_auto_entity_count),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> IngestReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        stale = bool(payload.get("stale_dropped", False))
        status = str(payload.get("status") or ("stale_dropped" if stale else "ok"))
        edges_raw = payload.get("relation_edges") or ()
        metrics = dict(payload.get("metrics") or {})
        for extra_k in (
            "total_surfels",
            "corroborated_surfels",
            "cameras_used",
            "observation_tag",
            "evidence_source",
            "rig_observability",
            "accepted_cameras",
            "rejected_cameras",
            "entity_count_3d",
            "vo_alignments",
        ):
            if extra_k in payload and extra_k not in metrics:
                metrics[extra_k] = json_sanitize(payload[extra_k])
        return cls(
            cursor=cur,
            status=status,
            stale_dropped=stale,
            support_plane_z_m=float(payload.get("support_plane_z_m", 0.0) or 0.0),
            support_planes=tuple(dict(pl) for pl in (payload.get("support_planes") or ())),
            entity_states_3d=dict(payload.get("entity_states_3d") or {}),
            entity_lifecycles=dict(payload.get("entity_lifecycles") or {}),
            relation_edges=tuple(dict(e) for e in edges_raw),
            volumetric_graph=dict(payload["volumetric_graph"]) if isinstance(payload.get("volumetric_graph"), Mapping) else None,
            tracking=dict(payload["tracking"]) if isinstance(payload.get("tracking"), Mapping) else None,
            ingest_timing_ms=dict(payload.get("ingest_timing_ms") or {}),
            reference_poses_xyz_m=dict(payload.get("reference_poses_xyz_m") or {}),
            evicted_auto_entity_count=int(payload.get("evicted_auto_entity_count", 0) or 0),
            reason=str(payload.get("reason", "")),
            metrics=metrics,
        )


@dataclass(frozen=True)
class TrackReceipt(_FrozenReceiptBase):
    """Typed receipt for ``SceneWriter.track_step`` (full or sub-step ``fast=True``)."""

    cursor: SceneCursor
    status: str = "ok"
    entity_tracks: Mapping[str, Any] = field(default_factory=_empty_mapping)
    events: tuple[Mapping[str, Any], ...] = ()
    intruder_verdict: Mapping[str, Any] | None = None
    cursor_kind: str = "full_observation"
    pinnable: bool = True
    latency_ms: float = 0.0
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "entity_tracks": json_sanitize(self.entity_tracks),
            "events": [json_sanitize(ev) for ev in self.events],
            "intruder_verdict": json_sanitize(self.intruder_verdict),
            "cursor_kind": str(self.cursor_kind),
            "pinnable": bool(self.pinnable),
            "latency_ms": float(self.latency_ms),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> TrackReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        metrics = dict(payload.get("metrics") or {})
        stale = bool(payload.get("stale_dropped") or metrics.get("stale_dropped", False))
        status = str(payload.get("status") or ("stale_dropped" if stale else "ok"))
        tracks = payload.get("entity_tracks")
        if tracks is None:
            tracks = payload.get("tracks") or {}
        iv = payload.get("intruder_verdict")
        ckind = str(payload.get("cursor_kind", "full_observation"))
        pinnable = bool(payload.get("pinnable", ckind != "ephemeral_substep"))
        lat = payload.get("latency_ms")
        if lat is None:
            lat = metrics.get("latency_ms", 0.0)
        return cls(
            cursor=cur,
            status=status,
            entity_tracks=dict(tracks),
            events=tuple(dict(ev) for ev in (payload.get("events") or ())),
            intruder_verdict=dict(iv) if isinstance(iv, Mapping) else None,
            cursor_kind=ckind,
            pinnable=pinnable,
            latency_ms=float(lat or 0.0),
            reason=str(payload.get("reason", "")),
            metrics=metrics,
        )


@dataclass(frozen=True)
class ReceptacleReceipt(_FrozenReceiptBase):
    """Typed receipt for ``SceneWriter.upsert_receptacle``."""

    cursor: SceneCursor
    status: str = "ok"
    receptacle_id: str = ""
    receptacle: Mapping[str, Any] = field(default_factory=_empty_mapping)
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "receptacle_id": str(self.receptacle_id),
            "receptacle": json_sanitize(self.receptacle),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> ReceptacleReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        rec_obj = payload.get("receptacle")
        rec_d = dict(rec_obj) if isinstance(rec_obj, Mapping) else {}
        rid = str(payload.get("receptacle_id") or rec_d.get("receptacle_id") or "")
        metrics = dict(payload.get("metrics") or rec_d.get("metrics") or {})
        return cls(
            cursor=cur,
            status=_extract_status(payload, default="ok"),
            receptacle_id=rid,
            receptacle=rec_d,
            reason=str(payload.get("reason", "")),
            metrics=metrics,
        )


_SNAPSHOT_PROMOTED_KEYS = frozenset(
    {
        "status",
        "frame_id",
        "support_plane_z_m",
        "entity_states_3d",
        "entity_lifecycles",
        "robot_specs",
        "robot_states",
        "relation_edges",
        "cameras_used",
        "data",
    }
)


@dataclass(frozen=True)
class SnapshotReceipt(_FrozenReceiptBase):
    """Typed receipt for ``SceneQueries.snapshot`` and ``SceneViewer.snapshot``."""

    cursor: SceneCursor
    status: str = "ok"
    frame_id: str = "world"
    support_plane_z_m: float = 0.0
    entity_states_3d: Mapping[str, Any] = field(default_factory=_empty_mapping)
    entity_lifecycles: Mapping[str, Any] = field(default_factory=_empty_mapping)
    robot_specs: Mapping[str, Any] = field(default_factory=_empty_mapping)
    robot_states: Mapping[str, Any] = field(default_factory=_empty_mapping)
    relation_edges: tuple[Mapping[str, Any], ...] = ()
    cameras_used: tuple[str, ...] = ()
    data: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "frame_id": str(self.frame_id),
            "support_plane_z_m": float(self.support_plane_z_m),
            "entity_states_3d": json_sanitize(self.entity_states_3d),
            "entity_lifecycles": json_sanitize(self.entity_lifecycles),
            "robot_specs": json_sanitize(self.robot_specs),
            "robot_states": json_sanitize(self.robot_states),
            "relation_edges": [json_sanitize(e) for e in self.relation_edges],
            "cameras_used": list(self.cameras_used),
            "data": json_sanitize(self.data),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> SnapshotReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        if isinstance(payload.get("data"), Mapping) and set(payload.keys()) <= (
            _SNAPSHOT_PROMOTED_KEYS | {"cursor", "scene_cursor", "decision"}
        ):
            extra_data = dict(payload["data"])
        else:
            extra_data = _clean_data_dict(payload, drop_keys=_SNAPSHOT_PROMOTED_KEYS)
        return cls(
            cursor=cur,
            status=_extract_status(payload, default="ok"),
            frame_id=str(payload.get("frame_id", "world")),
            support_plane_z_m=float(payload.get("support_plane_z_m", 0.0) or 0.0),
            entity_states_3d=dict(payload.get("entity_states_3d") or {}),
            entity_lifecycles=dict(payload.get("entity_lifecycles") or {}),
            robot_specs=dict(payload.get("robot_specs") or {}),
            robot_states=dict(payload.get("robot_states") or {}),
            relation_edges=tuple(dict(e) for e in (payload.get("relation_edges") or ())),
            cameras_used=tuple(str(c) for c in (payload.get("cameras_used") or ())),
            data=extra_data,
        )


@dataclass(frozen=True)
class EntitiesReceipt(_FrozenReceiptBase):
    """Typed receipt for unified ``SceneQueries.entities`` (states + lifecycles + tracks)."""

    cursor: SceneCursor
    status: str = "ok"
    entities: Mapping[str, Any] = field(default_factory=_empty_mapping)
    entity_states_3d: Mapping[str, Any] = field(default_factory=_empty_mapping)
    entity_lifecycles: Mapping[str, Any] = field(default_factory=_empty_mapping)
    entity_tracks: Mapping[str, Any] = field(default_factory=_empty_mapping)
    support_plane_z_m: float | None = None
    support_planes: tuple[Mapping[str, Any], ...] = ()
    camera_ids: tuple[str, ...] = ()
    ambiguous_entity_ids: tuple[str, ...] = ()
    relation_edges: tuple[Mapping[str, Any], ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "entities": json_sanitize(self.entities),
            "entity_states_3d": json_sanitize(self.entity_states_3d),
            "entity_lifecycles": json_sanitize(self.entity_lifecycles),
            "entity_tracks": json_sanitize(self.entity_tracks),
            "support_plane_z_m": self.support_plane_z_m,
            "support_planes": [json_sanitize(pl) for pl in self.support_planes],
            "camera_ids": list(self.camera_ids),
            "ambiguous_entity_ids": list(self.ambiguous_entity_ids),
            "relation_edges": [json_sanitize(e) for e in self.relation_edges],
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> EntitiesReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        return cls(
            cursor=cur,
            status=_extract_status(payload, default="ok"),
            entities=dict(payload.get("entities") or {}),
            entity_states_3d=dict(payload.get("entity_states_3d") or {}),
            entity_lifecycles=dict(payload.get("entity_lifecycles") or {}),
            entity_tracks=dict(payload.get("entity_tracks") or {}),
            support_plane_z_m=_opt_float(payload.get("support_plane_z_m")),
            support_planes=tuple(dict(pl) for pl in (payload.get("support_planes") or ())),
            camera_ids=tuple(str(c) for c in (payload.get("camera_ids") or ())),
            ambiguous_entity_ids=tuple(str(c) for c in (payload.get("ambiguous_entity_ids") or ())),
            relation_edges=tuple(dict(e) for e in (payload.get("relation_edges") or ())),
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class ChangeReceipt(_FrozenReceiptBase):
    """Typed receipt for unified ``SceneQueries.changes`` (entity delta + optional local ROI change)."""

    cursor: SceneCursor
    status: str = "ok"
    before_cursor: SceneCursor | None = None
    after_cursor: SceneCursor | None = None
    entity_deltas: Mapping[str, Any] = field(default_factory=_empty_mapping)
    changed_entity_ids: tuple[str, ...] = ()
    unobserved_entity_ids: tuple[str, ...] = ()
    moved_entity_ids: tuple[str, ...] = ()
    appeared_entity_ids: tuple[str, ...] = ()
    disappeared_entity_ids: tuple[str, ...] = ()
    relation_edges_added: tuple[Mapping[str, Any], ...] = ()
    relation_edges_removed: tuple[Mapping[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()
    ephemeral_cursor_used: bool = False
    reason: str = ""
    roi_change: Mapping[str, Any] | None = None
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "before_cursor": self.before_cursor.to_dict() if self.before_cursor is not None else None,
            "after_cursor": self.after_cursor.to_dict() if self.after_cursor is not None else None,
            "entity_deltas": json_sanitize(self.entity_deltas),
            "changed_entity_ids": list(self.changed_entity_ids),
            "unobserved_entity_ids": list(self.unobserved_entity_ids),
            "moved_entity_ids": list(self.moved_entity_ids),
            "appeared_entity_ids": list(self.appeared_entity_ids),
            "disappeared_entity_ids": list(self.disappeared_entity_ids),
            "relation_edges_added": [json_sanitize(e) for e in self.relation_edges_added],
            "relation_edges_removed": [json_sanitize(e) for e in self.relation_edges_removed],
            "warnings": list(self.warnings),
            "ephemeral_cursor_used": bool(self.ephemeral_cursor_used),
            "reason": str(self.reason),
            "roi_change": json_sanitize(self.roi_change),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> ChangeReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        roi_raw = payload.get("roi_change")
        return cls(
            cursor=cur,
            status=_extract_status(payload, default="ok"),
            before_cursor=_parse_opt_cursor(payload.get("before_cursor"), default_scene_id=default_scene_id),
            after_cursor=_parse_opt_cursor(payload.get("after_cursor"), default_scene_id=default_scene_id),
            entity_deltas=dict(payload.get("entity_deltas") or {}),
            changed_entity_ids=tuple(str(x) for x in (payload.get("changed_entity_ids") or ())),
            unobserved_entity_ids=tuple(str(x) for x in (payload.get("unobserved_entity_ids") or ())),
            moved_entity_ids=tuple(str(x) for x in (payload.get("moved_entity_ids") or ())),
            appeared_entity_ids=tuple(str(x) for x in (payload.get("appeared_entity_ids") or ())),
            disappeared_entity_ids=tuple(str(x) for x in (payload.get("disappeared_entity_ids") or ())),
            relation_edges_added=tuple(dict(e) for e in (payload.get("relation_edges_added") or ())),
            relation_edges_removed=tuple(dict(e) for e in (payload.get("relation_edges_removed") or ())),
            warnings=tuple(str(w) for w in (payload.get("warnings") or ())),
            ephemeral_cursor_used=bool(payload.get("ephemeral_cursor_used", False)),
            reason=str(payload.get("reason", "")),
            roi_change=dict(roi_raw) if isinstance(roi_raw, Mapping) else None,
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class PixelsReceipt(_FrozenReceiptBase):
    """Typed receipt for ``SceneQueries.query_pixels``."""

    cursor: SceneCursor
    status: str = "ok"
    results: tuple[Mapping[str, Any], ...] = ()
    valid_count: int = 0
    query_count: int = 0
    support_plane_z_m: float | None = None
    latency_ms: float = 0.0
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    ray_plane: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            **({"ray_plane": json_sanitize(self.ray_plane)} if self.ray_plane is not None else {}),
            "results": [json_sanitize(r) for r in self.results],
            "valid_count": int(self.valid_count),
            "query_count": int(self.query_count),
            "support_plane_z_m": self.support_plane_z_m,
            "latency_ms": float(self.latency_ms),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> PixelsReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        results = tuple(dict(r) for r in (payload.get("results") or ()))
        return cls(
            cursor=cur,
            status=_extract_status(payload, default="ok"),
            results=results,
            ray_plane=payload.get("ray_plane"),
            valid_count=int(payload.get("valid_count", sum(1 for r in results if r.get("validity") == "valid"))),
            query_count=int(payload.get("query_count", len(results))),
            support_plane_z_m=_opt_float(payload.get("support_plane_z_m")),
            latency_ms=float(payload.get("latency_ms", 0.0) or 0.0),
            reason=str(payload.get("reason", "")),
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class RoiObservationReceipt(_FrozenReceiptBase):
    """Typed receipt for ``SceneQueries.observe_roi`` and ``SceneViewer.observe_roi``."""

    cursor: SceneCursor
    status: str = "ok"
    camera_id: str = ""
    image_size_hw: tuple[int, int] | None = None
    bbox_px: tuple[float, float, float, float] | None = None
    zoom: float = 1.0
    crop_size_hw: tuple[int, int] | None = None
    crop_intrinsics_3x3: tuple[tuple[float, ...], ...] | None = None
    valid_depth_fraction: float = 0.0
    depth_quantiles_m: Mapping[str, float] | None = None
    entities_in_roi: tuple[Mapping[str, Any], ...] = ()
    available_camera_ids: tuple[str, ...] = ()
    observability: str = "unknown"
    mean_lab: tuple[float, float, float] | None = None
    dominant_color: str = "unknown"
    reference_similarity: Mapping[str, Any] | None = None
    surface_keypoints_2d: tuple[Mapping[str, Any], ...] = ()
    surface_keypoints_3d_m: tuple[Mapping[str, Any], ...] = ()
    keypoints_status: str = "unknown"
    symbol_readout: Mapping[str, Any] | None = None
    shape_descriptors: Mapping[str, Any] | None = None
    rgb_png_b64: str | None = None
    latency_ms: float = 0.0
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "camera_id": str(self.camera_id),
            "image_size_hw": list(self.image_size_hw) if self.image_size_hw is not None else None,
            "bbox_px": list(self.bbox_px) if self.bbox_px is not None else None,
            "zoom": float(self.zoom),
            "crop_size_hw": list(self.crop_size_hw) if self.crop_size_hw is not None else None,
            "crop_intrinsics_3x3": [list(row) for row in self.crop_intrinsics_3x3] if self.crop_intrinsics_3x3 is not None else None,
            "valid_depth_fraction": float(self.valid_depth_fraction),
            "depth_quantiles_m": json_sanitize(self.depth_quantiles_m),
            "entities_in_roi": [json_sanitize(e) for e in self.entities_in_roi],
            "available_camera_ids": list(self.available_camera_ids),
            "observability": str(self.observability),
            "mean_lab": [float(v) for v in self.mean_lab] if self.mean_lab is not None else None,
            "dominant_color": str(self.dominant_color),
            "reference_similarity": json_sanitize(self.reference_similarity) if self.reference_similarity is not None else None,
            "surface_keypoints_2d": [json_sanitize(k) for k in self.surface_keypoints_2d],
            "surface_keypoints_3d_m": [json_sanitize(k) for k in self.surface_keypoints_3d_m],
            "keypoints_status": str(self.keypoints_status),
            "symbol_readout": json_sanitize(self.symbol_readout) if self.symbol_readout is not None else None,
            "shape_descriptors": json_sanitize(self.shape_descriptors) if self.shape_descriptors is not None else None,
            "rgb_png_b64": self.rgb_png_b64,
            "latency_ms": float(self.latency_ms),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> RoiObservationReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        bb = payload.get("bbox_px")
        bb_t = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])) if bb is not None and len(bb) == 4 else None
        km = payload.get("crop_intrinsics_3x3")
        km_t = tuple(tuple(float(v) for v in row) for row in km) if km is not None else None
        dq = payload.get("depth_quantiles_m")
        ents = payload.get("entities_in_roi")
        if ents is None:
            ents = payload.get("entities") or ()
        raw_zoom = payload.get("zoom")
        ml = payload.get("mean_lab")
        ml_t = (float(ml[0]), float(ml[1]), float(ml[2])) if isinstance(ml, (list, tuple)) and len(ml) >= 3 else None
        rsim = payload.get("reference_similarity")
        sread = payload.get("symbol_readout")
        sdesc = payload.get("shape_descriptors")
        return cls(
            cursor=cur,
            status=_extract_status(payload, default="ok"),
            camera_id=str(payload.get("camera_id", "")),
            image_size_hw=_opt_hw(payload.get("image_size_hw")),
            bbox_px=bb_t,
            zoom=float(raw_zoom) if raw_zoom is not None else 1.0,
            crop_size_hw=_opt_hw(payload.get("crop_size_hw")),
            crop_intrinsics_3x3=km_t,
            valid_depth_fraction=float(payload.get("valid_depth_fraction", 0.0) or 0.0),
            depth_quantiles_m={str(k): float(v) for k, v in dq.items()} if isinstance(dq, Mapping) else None,
            entities_in_roi=tuple(dict(e) for e in ents),
            available_camera_ids=tuple(str(c) for c in (payload.get("available_camera_ids") or ())),
            observability=str(payload.get("observability") or "unknown"),
            mean_lab=ml_t,
            dominant_color=str(payload.get("dominant_color") or "unknown"),
            reference_similarity=dict(rsim) if isinstance(rsim, Mapping) else None,
            surface_keypoints_2d=tuple(dict(k) for k in (payload.get("surface_keypoints_2d") or ())),
            surface_keypoints_3d_m=tuple(dict(k) for k in (payload.get("surface_keypoints_3d_m") or ())),
            keypoints_status=str(payload.get("keypoints_status") or "unknown"),
            symbol_readout=dict(sread) if isinstance(sread, Mapping) else None,
            shape_descriptors=dict(sdesc) if isinstance(sdesc, Mapping) else None,
            rgb_png_b64=payload.get("rgb_png_b64"),
            latency_ms=float(payload.get("latency_ms", 0.0) or 0.0),
            reason=str(payload.get("reason", "")),
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class ContactProposalsReceipt(_FrozenReceiptBase):
    """Contact candidates and grasp geometry at the pinned cursor.

    The contact_certification_outcomes metric counts tested candidates by outcome.
    A candidate's approach_clearance.metrics reports its contact_certification_outcome
    and the binding, excluded voxel count and collision witness from its terminal sweep,
    when evaluated. A blocked candidate can be replayed for diagnosis.
    """

    cursor: SceneCursor
    status: str = "unknown"
    entity_id: str = ""
    contact_mode: str = "auto"
    best_candidate: Mapping[str, Any] | None = None
    candidates: tuple[Mapping[str, Any], ...] = ()
    grasp_geometry: Mapping[str, Any] | None = None
    bimanual_candidates: tuple[Mapping[str, Any], ...] = ()
    entity_geometry: Mapping[str, Any] | None = None
    hollow_rim: Mapping[str, Any] | None = None
    protruding_handle: Mapping[str, Any] | None = None
    tapered_neck: Mapping[str, Any] | None = None
    prior_consistency: Mapping[str, Any] | None = None
    approach_clearance: Mapping[str, Any] | None = None
    ungraspable_exceeds_jaw_width: bool = False
    freshness_status: str = "fresh"
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: Mapping[str, Any] | None = None
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "entity_id": str(self.entity_id),
            "contact_mode": str(self.contact_mode),
            "best_candidate": json_sanitize(self.best_candidate),
            "candidates": [json_sanitize(c) for c in self.candidates],
            "grasp_geometry": json_sanitize(self.grasp_geometry),
            "bimanual_candidates": [json_sanitize(b) for b in self.bimanual_candidates],
            "entity_geometry": json_sanitize(self.entity_geometry),
            "hollow_rim": json_sanitize(self.hollow_rim),
            "protruding_handle": json_sanitize(self.protruding_handle),
            "tapered_neck": json_sanitize(self.tapered_neck),
            "prior_consistency": json_sanitize(self.prior_consistency),
            "approach_clearance": json_sanitize(self.approach_clearance),
            "ungraspable_exceeds_jaw_width": bool(self.ungraspable_exceeds_jaw_width),
            "freshness_status": str(self.freshness_status),
            "missing_evidence": list(self.missing_evidence),
            "reobservation_hint": json_sanitize(self.reobservation_hint),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> ContactProposalsReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        status = _extract_status(payload, default="unknown")
        raw_cands = payload.get("candidates")
        if raw_cands is None:
            raw_cands = payload.get("proposals") or ()
        cands = tuple(dict(c) for c in raw_cands)
        has_best_key = "best_candidate" in payload or "best_proposal" in payload
        best = payload.get("best_candidate")
        if best is None:
            best = payload.get("best_proposal")
        if not has_best_key and best is None and cands:
            best = cands[0]
        bm = payload.get("bimanual_candidates")
        if bm is None:
            bm = payload.get("bimanual_proposals") or ()

        def _opt_map(k: str) -> dict[str, Any] | None:
            v = payload.get(k)
            return dict(v) if isinstance(v, Mapping) else None

        return cls(
            cursor=cur,
            status=status,
            entity_id=str(payload.get("entity_id", "")),
            contact_mode=str(payload.get("contact_mode", "auto")),
            best_candidate=dict(best) if isinstance(best, Mapping) else None,
            candidates=cands,
            grasp_geometry=_opt_map("grasp_geometry"),
            bimanual_candidates=tuple(dict(b) for b in bm),
            entity_geometry=_opt_map("entity_geometry"),
            hollow_rim=_opt_map("hollow_rim"),
            protruding_handle=_opt_map("protruding_handle"),
            tapered_neck=_opt_map("tapered_neck"),
            prior_consistency=_opt_map("prior_consistency"),
            approach_clearance=_opt_map("approach_clearance"),
            ungraspable_exceeds_jaw_width=bool(payload.get("ungraspable_exceeds_jaw_width", False)),
            freshness_status=str(payload.get("freshness_status", "fresh")),
            missing_evidence=tuple(str(m) for m in (payload.get("missing_evidence") or ())),
            reobservation_hint=_opt_map("reobservation_hint"),
            reason=str(payload.get("reason", "")),
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class DropSlotsReceipt(_FrozenReceiptBase):
    """Typed receipt for unified ``SceneQueries.propose_drop_slots`` (slots + optional free-space summary)."""

    cursor: SceneCursor
    status: str = "unknown"
    region_id: str = ""
    receptacle: Mapping[str, Any] | None = None
    best_slot: Mapping[str, Any] | None = None
    slots: tuple[Mapping[str, Any], ...] = ()
    free_space: Mapping[str, Any] | None = None
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: Mapping[str, Any] | None = None
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "region_id": str(self.region_id),
            "receptacle": json_sanitize(self.receptacle),
            "best_slot": json_sanitize(self.best_slot),
            "slots": [json_sanitize(s) for s in self.slots],
            "free_space": json_sanitize(self.free_space),
            "missing_evidence": list(self.missing_evidence),
            "reobservation_hint": json_sanitize(self.reobservation_hint),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> DropSlotsReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        status = _extract_status(payload, default="unknown")
        slots = tuple(dict(s) for s in (payload.get("slots") or ()))
        best = payload.get("best_slot")
        if "best_slot" not in payload and best is None and slots:
            best = slots[0]
        rec = payload.get("receptacle")
        fs = payload.get("free_space")
        rh = payload.get("reobservation_hint")
        return cls(
            cursor=cur,
            status=status,
            region_id=str(payload.get("region_id", "")),
            receptacle=dict(rec) if isinstance(rec, Mapping) else None,
            best_slot=dict(best) if isinstance(best, Mapping) else None,
            slots=slots,
            free_space=dict(fs) if isinstance(fs, Mapping) else None,
            missing_evidence=tuple(str(m) for m in (payload.get("missing_evidence") or ())),
            reobservation_hint=dict(rh) if isinstance(rh, Mapping) else None,
            reason=str(payload.get("reason", "")),
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class ClearanceReceipt(_FrozenReceiptBase):
    """Tri-state clearance at the receipt cursor.

    For a bound sweep, attachment_dependent is true when the intended surface is
    unresolved and there is no independent collision witness. A blocked path can
    still have this flag when only the finger margin encounters material in the
    unresolved region. All occupied cells participate in the clearance decision.
    Older services can omit the field. On services advertising bound_collision_witness_v1,
    metrics.blocking_body identifies the tool or payload and metrics.blocking_surface
    identifies the measured surface or support plane for a collision in a bound sweep.
    """

    cursor: SceneCursor
    status: str = "unknown"
    safe_travel_fraction: float | None = None
    safe_travel_distance_m: float | None = None
    total_path_length_m: float | None = None
    min_clearance_m: float | None = None
    observed_free_ratio: float | None = None
    first_blocking_segment: int | None = None
    first_blocking_xyz_m: tuple[float, float, float] | None = None
    blocking_entity_id: str | None = None
    collision_phase: str | None = None
    distance_to_goal_m: float | None = None
    unknown_cause: str | None = None
    camera_repositioning_supported: bool = False
    segments: tuple[Mapping[str, Any], ...] = ()
    reobservation_hint: Mapping[str, Any] | None = None
    reason: str = ""
    data: Mapping[str, Any] = field(default_factory=_empty_mapping)
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    first_collision_path_distance_m: float | None = None
    first_unobserved_path_distance_m: float | None = None
    candidate_id: str | None = None
    excluded_contact_region: Mapping[str, Any] | None = None
    attachment_dependent: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "first_collision_path_distance_m": self.first_collision_path_distance_m,
            "first_unobserved_path_distance_m": self.first_unobserved_path_distance_m,
            "safe_travel_fraction": self.safe_travel_fraction,
            "safe_travel_distance_m": self.safe_travel_distance_m,
            "total_path_length_m": self.total_path_length_m,
            "min_clearance_m": self.min_clearance_m,
            "observed_free_ratio": self.observed_free_ratio,
            "first_blocking_segment": self.first_blocking_segment,
            "first_blocking_xyz_m": list(self.first_blocking_xyz_m) if self.first_blocking_xyz_m is not None else None,
            "blocking_entity_id": self.blocking_entity_id,
            "collision_phase": self.collision_phase,
            "distance_to_goal_m": self.distance_to_goal_m,
            "unknown_cause": self.unknown_cause,
            "camera_repositioning_supported": bool(self.camera_repositioning_supported),
            "candidate_id": self.candidate_id,
            "excluded_contact_region": json_sanitize(self.excluded_contact_region),
            "attachment_dependent": self.attachment_dependent,
            "segments": [json_sanitize(s) for s in self.segments],
            "reobservation_hint": json_sanitize(self.reobservation_hint),
            "reason": str(self.reason),
            "data": json_sanitize(self.data),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> ClearanceReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        status = _extract_status(payload, default="unknown")
        rh = payload.get("reobservation_hint")
        known = frozenset(
            {
                "status",
                "decision",
                "first_collision_path_distance_m",
                "first_unobserved_path_distance_m",
                "safe_travel_fraction",
                "safe_travel_distance_m",
                "total_path_length_m",
                "min_clearance_m",
                "observed_free_ratio",
                "first_blocking_segment",
                "first_blocking_xyz_m",
                "blocking_entity_id",
                "collision_phase",
                "distance_to_goal_m",
                "unknown_cause",
                "camera_repositioning_supported",
                "candidate_id",
                "excluded_contact_region",
                "attachment_dependent",
                "segments",
                "reobservation_hint",
                "reason",
                "metrics",
                "data",
            }
        )
        data = (
            dict(payload["data"])
            if isinstance(payload.get("data"), Mapping) and set(payload.keys()) <= (known | {"cursor", "scene_cursor"})
            else _clean_data_dict(payload, drop_keys=known)
        )
        metrics = dict(payload.get("metrics") or {})
        col_phase = payload.get("collision_phase")
        if col_phase is None:
            col_phase = metrics.get("collision_phase")
        dist_goal = payload.get("distance_to_goal_m")
        if dist_goal is None:
            dist_goal = metrics.get("distance_to_goal_m")
        u_cause = payload.get("unknown_cause")
        if u_cause is None:
            u_cause = metrics.get("unknown_cause")
        if u_cause is None and isinstance(rh, Mapping):
            u_cause = rh.get("unknown_cause")
        can_reposition = payload.get("camera_repositioning_supported")
        if can_reposition is None:
            can_reposition = metrics.get("camera_repositioning_supported")
        if can_reposition is None and isinstance(rh, Mapping):
            can_reposition = rh.get("camera_repositioning_supported")
        cand_id = payload.get("candidate_id")
        excl_reg = payload.get("excluded_contact_region")
        return cls(
            cursor=cur,
            status=status,
            first_collision_path_distance_m=_opt_float(payload.get("first_collision_path_distance_m")),
            first_unobserved_path_distance_m=_opt_float(payload.get("first_unobserved_path_distance_m")),
            safe_travel_fraction=_opt_float(payload.get("safe_travel_fraction")),
            safe_travel_distance_m=_opt_float(payload.get("safe_travel_distance_m")),
            total_path_length_m=_opt_float(payload.get("total_path_length_m")),
            min_clearance_m=_opt_float(payload.get("min_clearance_m")),
            observed_free_ratio=_opt_float(payload.get("observed_free_ratio")),
            first_blocking_segment=_opt_int(payload.get("first_blocking_segment")),
            first_blocking_xyz_m=_opt_xyz(payload.get("first_blocking_xyz_m")),
            blocking_entity_id=str(payload["blocking_entity_id"]) if payload.get("blocking_entity_id") is not None else None,
            collision_phase=str(col_phase) if col_phase is not None else None,
            distance_to_goal_m=_opt_float(dist_goal),
            unknown_cause=str(u_cause) if u_cause is not None else None,
            camera_repositioning_supported=bool(can_reposition) if can_reposition is not None else False,
            candidate_id=str(cand_id) if cand_id is not None else None,
            attachment_dependent=payload.get("attachment_dependent"),
            excluded_contact_region=dict(excl_reg) if isinstance(excl_reg, Mapping) else None,
            segments=tuple(dict(s) for s in (payload.get("segments") or ())),
            reobservation_hint=dict(rh) if isinstance(rh, Mapping) else None,
            reason=str(payload.get("reason", "")),
            data=data,
            metrics=metrics,
        )


@dataclass(frozen=True)
class ArticulationReceipt(_FrozenReceiptBase):
    """Typed receipt for unified read-only ``SceneQueries.query_articulation``."""

    cursor: SceneCursor
    status: str = "unknown"
    fixture_id: str = ""
    kind: str = "unknown"
    state: str = "unknown"
    opening_m: float | None = None
    opening_angle_rad: float | None = None
    opening_angle_deg: float | None = None
    hinge_xyz_m: tuple[float, float, float] | None = None
    axis_xyz: tuple[float, float, float] | None = None
    contact_xyz_m: tuple[float, float, float] | None = None
    pull_direction_xyz: tuple[float, float, float] | None = None
    approach_xyz_m: tuple[float, float, float] | None = None
    registered: bool = False
    confidence: float = 0.0
    freshness_status: str = "fresh"
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: Mapping[str, Any] | None = None
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "fixture_id": str(self.fixture_id),
            "kind": str(self.kind),
            "state": str(self.state),
            "opening_m": self.opening_m,
            "opening_angle_rad": self.opening_angle_rad,
            "opening_angle_deg": self.opening_angle_deg,
            "hinge_xyz_m": list(self.hinge_xyz_m) if self.hinge_xyz_m is not None else None,
            "axis_xyz": list(self.axis_xyz) if self.axis_xyz is not None else None,
            "contact_xyz_m": list(self.contact_xyz_m) if self.contact_xyz_m is not None else None,
            "pull_direction_xyz": list(self.pull_direction_xyz) if self.pull_direction_xyz is not None else None,
            "approach_xyz_m": list(self.approach_xyz_m) if self.approach_xyz_m is not None else None,
            "registered": bool(self.registered),
            "confidence": float(self.confidence),
            "freshness_status": str(self.freshness_status),
            "missing_evidence": list(self.missing_evidence),
            "reobservation_hint": json_sanitize(self.reobservation_hint),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> ArticulationReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        status = _extract_status(payload, default="unknown")
        state = str(payload["state"]) if payload.get("state") is not None else status
        rad = _opt_float(payload.get("opening_angle_rad"))
        deg = _opt_float(
            payload.get("opening_angle_deg") if payload.get("opening_angle_deg") is not None else payload.get("angle_deg")
        )
        if deg is None and rad is not None:
            deg = round(math.degrees(rad), 4)
        elif rad is None and deg is not None:
            rad = round(math.radians(deg), 6)
        opening_m = _opt_float(
            payload.get("opening_m")
            if payload.get("opening_m") is not None
            else (payload.get("extension_m") if payload.get("extension_m") is not None else payload.get("displacement_m"))
        )
        rh = payload.get("reobservation_hint")
        return cls(
            cursor=cur,
            status=status,
            fixture_id=str(payload.get("fixture_id", "")),
            kind=str(payload.get("kind", "unknown")),
            state=state,
            opening_m=opening_m,
            opening_angle_rad=rad,
            opening_angle_deg=deg,
            hinge_xyz_m=_opt_xyz(payload.get("hinge_xyz_m")),
            axis_xyz=_opt_xyz(payload.get("axis_xyz")),
            contact_xyz_m=_opt_xyz(payload.get("contact_xyz_m")),
            pull_direction_xyz=_opt_xyz(payload.get("pull_direction_xyz")),
            approach_xyz_m=_opt_xyz(payload.get("approach_xyz_m")),
            registered=bool(payload.get("registered", False)),
            confidence=float(payload.get("confidence", 0.0) or 0.0),
            freshness_status=str(payload.get("freshness_status", "fresh")),
            missing_evidence=tuple(str(m) for m in (payload.get("missing_evidence") or ())),
            reobservation_hint=dict(rh) if isinstance(rh, Mapping) else None,
            reason=str(payload.get("reason", "")),
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class VerificationReceipt(_FrozenReceiptBase):
    """Typed receipt for unified post-action verification ``SceneQueries.verify``."""

    cursor: SceneCursor
    status: str = "unknown"
    kind: str = ""
    passed: bool = False
    # ``None`` means "no calibrated confidence was produced for this verdict". It must
    # NEVER be synthesized from ``passed``: a boolean outcome carries no magnitude of
    # evidential support, so defaulting to 1.0/0.0 would fabricate a confidence claim.
    confidence: float | None = None
    reason: str = ""
    details: Mapping[str, Any] = field(default_factory=_empty_mapping)
    reobservation_hint: Mapping[str, Any] | None = None
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "kind": str(self.kind),
            "passed": bool(self.passed),
            "confidence": None if self.confidence is None else float(self.confidence),
            "reason": str(self.reason),
            "details": json_sanitize(self.details),
            "reobservation_hint": json_sanitize(self.reobservation_hint),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> VerificationReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        rh = payload.get("reobservation_hint")
        raw_conf = payload.get("confidence")
        return cls(
            cursor=cur,
            status=_extract_status(payload, default="unknown"),
            kind=str(payload.get("kind", "")),
            passed=bool(payload.get("passed", False)),
            confidence=None if raw_conf is None else float(raw_conf),
            reason=str(payload.get("reason", "")),
            details=dict(payload.get("details") or {}),
            reobservation_hint=dict(rh) if isinstance(rh, Mapping) else None,
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class PrecisionReceipt(_FrozenReceiptBase):
    """Typed receipt for unified ``SceneQueries.measure_precision`` (foreground, feature, alignment)."""

    cursor: SceneCursor
    status: str = "ok"
    kind: str = "feature"
    feature: Mapping[str, Any] | None = None
    alignment: Mapping[str, Any] | None = None
    foreground: Mapping[str, Any] | None = None
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "kind": str(self.kind),
            "feature": json_sanitize(self.feature),
            "alignment": json_sanitize(self.alignment),
            "foreground": json_sanitize(self.foreground),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> PrecisionReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        feat = payload.get("feature")
        aln = payload.get("alignment")
        fg = payload.get("foreground")
        return cls(
            cursor=cur,
            status=_extract_status(payload, default="ok"),
            kind=str(payload.get("kind", "feature")),
            feature=dict(feat) if isinstance(feat, Mapping) else None,
            alignment=dict(aln) if isinstance(aln, Mapping) else None,
            foreground=dict(fg) if isinstance(fg, Mapping) else None,
            reason=str(payload.get("reason", "")),
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class VoAlignmentReceipt(_FrozenReceiptBase):
    """Typed receipt for ``SceneQueries.align_vo_frame``."""

    cursor: SceneCursor
    status: str = "unknown"
    camera_id: str = ""
    method: str = "abstained"
    accepted: bool = False
    aligned_world_from_camera_4x4: tuple[tuple[float, ...], ...] | None = None
    observability_status: str = "unknown"
    observability_rank: int | None = None
    inlier_count: int = 0
    residual_rmse_m: float | None = None
    correction_delta_m: float | None = None
    correction_delta_deg: float | None = None
    drift_bound_m: float | None = None
    latency_ms: float = 0.0
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "camera_id": str(self.camera_id),
            "method": str(self.method),
            "accepted": bool(self.accepted),
            "aligned_world_from_camera_4x4": (
                [list(row) for row in self.aligned_world_from_camera_4x4]
                if self.aligned_world_from_camera_4x4 is not None
                else None
            ),
            "observability_status": str(self.observability_status),
            "observability_rank": self.observability_rank,
            "inlier_count": int(self.inlier_count),
            "residual_rmse_m": self.residual_rmse_m,
            "correction_delta_m": self.correction_delta_m,
            "correction_delta_deg": self.correction_delta_deg,
            "drift_bound_m": self.drift_bound_m,
            "latency_ms": float(self.latency_ms),
            "reason": str(self.reason),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> VoAlignmentReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        mat = payload.get("aligned_world_from_camera_4x4")
        if mat is None:
            mat = payload.get("world_from_camera_4x4")
        mat_t = tuple(tuple(float(v) for v in row) for row in mat) if mat is not None else None
        method = str(payload.get("method") or ("abstained" if mat_t is None else "known_extrinsics"))
        if "accepted" in payload:
            accepted = bool(payload["accepted"])
        else:
            accepted = method != "abstained" and mat_t is not None
        status = str(payload.get("status") or ("aligned" if accepted else "abstained"))
        metrics = dict(payload.get("metrics") or {})
        return cls(
            cursor=cur,
            status=status,
            camera_id=str(payload.get("camera_id", "")),
            method=method,
            accepted=accepted,
            aligned_world_from_camera_4x4=mat_t,
            observability_status=str(payload.get("observability_status", "unknown")),
            observability_rank=_opt_int(payload.get("observability_rank")),
            inlier_count=int(payload.get("inlier_count", 0) or 0),
            residual_rmse_m=_opt_float(payload.get("residual_rmse_m")),
            correction_delta_m=_opt_float(payload.get("correction_delta_m")),
            correction_delta_deg=_opt_float(payload.get("correction_delta_deg")),
            drift_bound_m=_opt_float(payload.get("drift_bound_m")),
            latency_ms=float(payload.get("latency_ms", 0.0) or 0.0),
            reason=str(payload.get("reason", "")),
            metrics=metrics,
        )


@dataclass(frozen=True)
class ViewerReceipt(_FrozenReceiptBase):
    """Typed receipt for ``SceneViewer`` read-only visualization queries."""

    cursor: SceneCursor
    status: str = "ok"
    data: Mapping[str, Any] = field(default_factory=_empty_mapping)
    metrics: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "data": json_sanitize(self.data),
            "metrics": json_sanitize(self.metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> ViewerReceipt:
        cur = _parse_cursor(payload, default_scene_id=default_scene_id)
        if isinstance(payload.get("data"), Mapping) and set(payload.keys()) <= {"cursor", "status", "data", "metrics"}:
            data = dict(payload["data"])
        else:
            data = _clean_data_dict(payload, drop_keys=frozenset({"status", "metrics"}))
        return cls(
            cursor=cur,
            status=_extract_status(payload, default="ok"),
            data=data,
            metrics=dict(payload.get("metrics") or {}),
        )


@dataclass(frozen=True)
class PinnedCursorsReceipt(_FrozenReceiptBase):
    """Typed receipt for ``SceneHandle.pinned_cursors``.

    This used to return a bare ``list[dict[str, Any]]``, so the handle plane was the one
    read that escaped the frozen-Receipt contract.
    """

    cursor: SceneCursor
    status: str = "ok"
    pinned_cursors: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "pinned_cursors": json_sanitize(self.pinned_cursors),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> PinnedCursorsReceipt:
        raw = payload.get("pinned_cursors") or ()
        items = tuple(dict(item) for item in raw if isinstance(item, Mapping))
        return cls(
            cursor=_parse_cursor(payload, default_scene_id=default_scene_id),
            status=_extract_status(payload, default="ok"),
            pinned_cursors=items,
        )



__all__ = [
    "ArticulationReceipt",
    "ChangeReceipt",
    "ClearanceReceipt",
    "ContactProposalsReceipt",
    "DropSlotsReceipt",
    "EntitiesReceipt",
    "IngestReceipt",
    "PinnedCursorsReceipt",
    "PixelsReceipt",
    "PrecisionReceipt",
    "ReceptacleReceipt",
    "RoiObservationReceipt",
    "SnapshotReceipt",
    "TrackReceipt",
    "VerificationReceipt",
    "ViewerReceipt",
    "VoAlignmentReceipt",
    "WriteReceipt",
]
