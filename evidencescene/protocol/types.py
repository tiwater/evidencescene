"""Canonical transport-agnostic data contracts for EvidenceScene Stateful Service."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
import math
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "es.service.v1"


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
class SceneInfo:
    """Metadata and operational summary of a live managed scene."""

    scene_id: str
    frame_id: str
    cursor: SceneCursor
    created_at_ns: int
    active_watchers: int = 0
    stats: dict[str, Any] = field(default_factory=dict)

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
    dynamic_events: tuple[dict[str, Any], ...] = ()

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
    if is_dataclass(obj) and not isinstance(obj, type):
        return json_sanitize(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [json_sanitize(v) for v in obj]
    return obj
