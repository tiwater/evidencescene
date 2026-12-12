"""Canonical transport-agnostic data contracts for EvidenceScene Stateful Service."""

from __future__ import annotations

import copy

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

PROTOCOL_VERSION = "es.service.v2"


class _BoundSceneId(str):
    """Transport address for an opened scene. Keep public IDs plain strings."""

    def __new__(cls, scene_id: str, created_at_ns: int):
        address = super().__new__(cls, scene_id)
        address.created_at_ns = created_at_ns
        return address

    def __getnewargs__(self):
        return str(self), self.created_at_ns



# Closed clearance vocabularies. They are wire-level concepts, so they live in Layer 0;
# `volumetric.clearance_primitives` imports them from here rather than defining its own,
# which keeps exactly one source of truth AND keeps `describe_surface()` Layer-0 pure.
CLEARANCE_DECISIONS: frozenset[str] = frozenset({"clear", "blocked", "unknown"})
CLEARANCE_UNKNOWN_CAUSES: frozenset[str] = frozenset(
    {
        "out_of_camera_fov",
        "foreground_occlusion",
        "robot_self_occlusion",
        "depth_dropout",
        "no_observation",
        "robot_state_unsynchronized",
        "missing_sibling_robot_geometry",
        "unverified_payload",
        "unproven_continuous_clearance",
        "stale_contact_candidate_cursor",
        "invalid_contact_candidate_binding",
    }
)
BOUND_BLOCKING_SURFACES = frozenset({
    "support_plane", "attributed_measured_surface", "unattributed_measured_surface", "contested_measured_surface",
})
BOUND_BLOCKING_BODIES = frozenset({"tool", "payload"})
UNKNOWN_POLICIES: frozenset[str] = frozenset({"conservative", "allow_unknown_with_ratio"})
HELD_OBB_FRAMES: frozenset[str] = frozenset({"tool", "world"})

# Published grasp frame. +Z is the approach from pregrasp toward the surface, +X closes the jaw.
GRASP_FRAME_CONVENTION = "plus_z_approach_plus_x_jaw"



def to_wire_dict(obj: Any) -> Any:
    """Recursively serialize, preferring each object's own ``to_dict()``.

    Semantics are deliberately identical to ``dataclasses.asdict()`` -- dict/list/tuple
    types are preserved, mapping keys are NOT stringified, and leaf values are deep-copied
    -- so it is a drop-in replacement. The only difference is that a nested dataclass with
    its own ``to_dict()`` is serialized through it instead of being re-expanded from its
    field names, which is what ``asdict()`` does and what silently discards a child's
    serialization contract.

    Audited: for every verdict type that nests a child with a ``to_dict()``,
    ``wire_fields(self) == asdict(self)``.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        to_dict = getattr(obj, "to_dict", None)
        if callable(to_dict):
            return to_dict()
        return {f.name: to_wire_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return type(obj)((k, to_wire_dict(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_wire_dict(v) for v in obj)
    return copy.deepcopy(obj)


def wire_fields(obj: Any) -> dict[str, Any]:
    """Serialize a dataclass's OWN fields, recursing into children via their ``to_dict()``.

    Safe to call from inside that object's own ``to_dict()``: it never re-enters
    ``obj.to_dict()``, so there is no recursion.
    """
    return {f.name: to_wire_dict(getattr(obj, f.name)) for f in fields(obj)}


def freeze_mappings(obj: Any) -> Any:
    """Recursively wrap nested mappings in read-only ``MappingProxyType`` views."""
    if isinstance(obj, Mapping):
        return MappingProxyType({str(k): freeze_mappings(v) for k, v in obj.items()})
    if isinstance(obj, tuple):
        return tuple(freeze_mappings(v) for v in obj)
    if isinstance(obj, list):
        return [freeze_mappings(v) for v in obj]
    return obj


@dataclass(frozen=True)
class SceneCursor:
    """Monotonic MVCC version identifier for one committed scene revision."""

    scene_id: str
    epoch: int
    revision: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": str(self.scene_id),
            "epoch": int(self.epoch),
            "revision": int(self.revision),
        }

    @classmethod
    def from_any(
        cls,
        value: SceneCursor | Mapping[str, Any],
        *,
        default_scene_id: str | None = None,
    ) -> SceneCursor:
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            raw = value.get("cursor", value) if "cursor" in value and isinstance(value.get("cursor"), Mapping) else value
            if "epoch" in raw and "revision" in raw:
                raw_sid = raw.get("scene_id")
                if raw_sid is not None and str(raw_sid).strip():
                    return cls(
                        scene_id=str(raw_sid),
                        epoch=int(raw["epoch"]),
                        revision=int(raw["revision"]),
                    )
                if default_scene_id is not None and str(default_scene_id).strip():
                    return cls(
                        scene_id=str(default_scene_id),
                        epoch=int(raw["epoch"]),
                        revision=int(raw["revision"]),
                    )
        raise ValueError(f"Expected SceneCursor or cursor mapping, got {type(value).__name__}")


@dataclass(frozen=True)
class ServiceHealth:
    """Typed result of ``SceneClient.health``.

    Deliberately NOT a ``Receipt``: health is a connection-level liveness probe with no
    scene cursor, so the one-cursor-per-receipt invariant does not apply. It is still a
    frozen typed value rather than a bare ``dict[str, Any]``.
    """

    status: str = "ok"
    protocol_version: str = ""
    api_version: str = ""
    capabilities: tuple[str, ...] = ()
    scene_count: int = 0
    scene_ids: tuple[str, ...] = ()
    uptime_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": str(self.status),
            "protocol_version": str(self.protocol_version),
            "api_version": str(self.api_version),
            "capabilities": list(self.capabilities),
            "scene_count": int(self.scene_count),
            "scene_ids": list(self.scene_ids),
            "uptime_s": float(self.uptime_s),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ServiceHealth:
        if not isinstance(payload, Mapping):
            raise TypeError(f"health payload must be a mapping, got {type(payload).__name__}")
        caps = payload.get("capabilities") or ()
        ids = payload.get("scene_ids") or ()
        return cls(
            status=str(payload.get("status", "ok")),
            protocol_version=str(payload.get("protocol_version", "")),
            api_version=str(payload.get("api_version", "")),
            capabilities=tuple(str(c) for c in caps),
            scene_count=int(payload.get("scene_count", 0) or 0),
            scene_ids=tuple(str(i) for i in ids),
            uptime_s=float(payload.get("uptime_s", 0.0) or 0.0),
        )


@dataclass(frozen=True)
class SceneInfo:
    """Metadata and operational summary of a live managed scene."""

    scene_id: str
    frame_id: str
    cursor: SceneCursor
    created_at_ns: int
    active_watchers: int = 0
    stats: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "stats", freeze_mappings(dict(self.stats or {})))

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": str(self.scene_id),
            "frame_id": str(self.frame_id),
            "cursor": self.cursor.to_dict(),
            "created_at_ns": int(self.created_at_ns),
            "active_watchers": int(self.active_watchers),
            "stats": json_sanitize(self.stats),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SceneInfo:
        return cls(
            scene_id=str(payload["scene_id"]),
            frame_id=str(payload["frame_id"]),
            cursor=SceneCursor.from_any(payload["cursor"]),
            created_at_ns=int(payload.get("created_at_ns", 0)),
            active_watchers=int(payload.get("active_watchers", 0)),
            stats=dict(payload.get("stats", {})),
        )


@dataclass(frozen=True)
class ChangeRecord:
    """One committed SceneStore change record in wire format."""

    cursor: SceneCursor
    kind: str
    subject_id: str
    cause: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "kind": str(self.kind),
            "subject_id": str(self.subject_id),
            "cause": str(self.cause),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ChangeRecord:
        return cls(
            cursor=SceneCursor.from_any(payload["cursor"]),
            kind=str(payload["kind"]),
            subject_id=str(payload["subject_id"]),
            cause=str(payload["cause"]),
        )


@dataclass(frozen=True)
class ChangeEventBatch:
    """Contiguous change and 4D dynamic-event batch emitted by the Watch plane."""

    cursor: SceneCursor
    resnapshot_required: bool
    changes: tuple[ChangeRecord, ...] = ()
    dynamic_events: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "dynamic_events",
            tuple(freeze_mappings(dict(ev)) for ev in (self.dynamic_events or ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "resnapshot_required": bool(self.resnapshot_required),
            "changes": [c.to_dict() for c in self.changes],
            "dynamic_events": [json_sanitize(ev) for ev in self.dynamic_events],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ChangeEventBatch:
        return cls(
            cursor=SceneCursor.from_any(payload["cursor"]),
            resnapshot_required=bool(payload.get("resnapshot_required", False)),
            changes=tuple(ChangeRecord.from_dict(c) for c in payload.get("changes", ())),
            dynamic_events=tuple(dict(ev) for ev in payload.get("dynamic_events", ())),
        )


def json_sanitize(obj: Any) -> Any:
    """Convert EvidenceScene values into strict RFC 8259 JSON-compatible Python types."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, SceneCursor):
        return obj.to_dict()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    # Handle NumPy scalars and arrays without statically importing numpy.
    type_mod = type(obj).__module__
    if type_mod == "numpy" or type_mod.startswith("numpy."):
        if hasattr(obj, "tolist"):
            return json_sanitize(obj.tolist())
        if hasattr(obj, "item"):
            return json_sanitize(obj.item())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return json_sanitize(obj.to_dict())
    if hasattr(obj, "to_payload") and callable(obj.to_payload):
        return json_sanitize(obj.to_payload())
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: json_sanitize(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [json_sanitize(v) for v in obj]
    return obj
