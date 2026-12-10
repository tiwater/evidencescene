"""Layer-0 observation batch types for ``Scene.observe``.

A producer publishes a nonempty batch of typed observations. A camera frame, a robot
reading, or several synchronized samples can form a batch; samples from independent
producers may arrive separately. Each sample identifies its source, clock and time.

The producer need not know what an effector holds: an effector reading identifies the robot
and effector only, and inferring the held entity is the engine's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from evidencescene.protocol.frame_wire import WireFrame
from evidencescene.protocol.robot import RobotState
from evidencescene.protocol.types import SceneCursor, json_sanitize


# ----------------------------------------------------------------------------------
# Ingest mode
# ----------------------------------------------------------------------------------

INGEST_MODES: frozenset[str] = frozenset({"full", "track"})

# FULL retains submitted frames subject to retention limits. TRACK is valid only for
# batches containing frames and makes no keyframe retention promise.
INGEST_MODE_FULL = "full"
INGEST_MODE_TRACK = "track"


# ----------------------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameObservation:
    """One calibrated camera exposure in a batch."""

    frame: WireFrame
    source_id: str = ""
    clock_id: str = ""
    observation_ns: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.frame, WireFrame):
            raise ValueError(
                f"FrameObservation.frame must be a WireFrame, got {type(self.frame).__name__}"
            )
        object.__setattr__(self, "source_id", str(self.source_id or self.frame.camera_id or ""))
        object.__setattr__(self, "clock_id", str(self.clock_id or self.frame.sensor_clock_id or ""))
        if self.observation_ns is None:
            object.__setattr__(self, "observation_ns", self.frame.observation_ns)

    def to_payload(self) -> dict[str, Any]:
        to_dict = getattr(self.frame, "to_dict", None)
        if not callable(to_dict):
            raise TypeError(
                f"FrameObservation.frame of type {type(self.frame).__name__} has no to_dict(), "
                "so it cannot be encoded for the wire. WireFrame carries numpy buffers and is "
                "transported through the binary envelope, not a JSON payload; build the "
                "observation for an in-process call, or encode the frame first."
            )
        return {
            "kind": "frame",
            "source_id": self.source_id,
            "clock_id": self.clock_id,
            "observation_ns": self.observation_ns,
            "frame": to_dict(),
        }


@dataclass(frozen=True)
class RobotObservation:
    """One robot reading in a batch.

    Identifies the robot and its effectors. It deliberately carries no held-entity claim:
    the producer need not know what an effector holds.
    """

    robot_state: RobotState
    source_id: str = ""
    clock_id: str = ""
    observation_ns: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.robot_state, RobotState):
            raise ValueError(
                f"RobotObservation.robot_state must be a RobotState, got "
                f"{type(self.robot_state).__name__}"
            )
        object.__setattr__(self, "source_id", str(self.source_id or self.robot_state.robot_id or ""))
        object.__setattr__(self, "clock_id", str(self.clock_id or self.robot_state.clock_id or ""))
        if self.observation_ns is None:
            object.__setattr__(self, "observation_ns", self.robot_state.timestamp_ns)

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "robot_state",
            "source_id": self.source_id,
            "clock_id": self.clock_id,
            "observation_ns": self.observation_ns,
            "robot_state": (
                self.robot_state.to_dict()
                if hasattr(self.robot_state, "to_dict")
                else self.robot_state
            ),
        }


Observation = FrameObservation | RobotObservation

OBSERVATION_KINDS: frozenset[str] = frozenset({"frame", "robot_state"})


def parse_observation(payload: Mapping[str, Any]) -> Observation:
    """Build the right observation variant from a wire payload."""
    kind = str(payload.get("kind", "")).strip()
    if kind == "frame":
        raw = payload.get("frame")
        if not isinstance(raw, WireFrame):
            from_dict = getattr(WireFrame, "from_dict", None)
            if not callable(from_dict):
                raise ValueError(
                    "a frame observation payload must carry a WireFrame instance: WireFrame has "
                    "no from_dict(), so a JSON frame object cannot be decoded here. Frames cross "
                    "the wire through the binary envelope."
                )
            raw = from_dict(raw)
        frame = raw
        return FrameObservation(
            frame=frame,
            source_id=str(payload.get("source_id", "")),
            clock_id=str(payload.get("clock_id", "")),
            observation_ns=payload.get("observation_ns"),
        )
    if kind == "robot_state":
        raw = payload.get("robot_state")
        state = raw if isinstance(raw, RobotState) else RobotState.from_payload(raw)  # type: ignore[arg-type]
        return RobotObservation(
            robot_state=state,
            source_id=str(payload.get("source_id", "")),
            clock_id=str(payload.get("clock_id", "")),
            observation_ns=payload.get("observation_ns"),
        )
    raise ValueError(
        f"observation kind must be one of {sorted(OBSERVATION_KINDS)}, got {kind!r}"
    )


# ----------------------------------------------------------------------------------
# Receipt
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservationReceipt:
    """What one ``Scene.observe`` batch established.

    Carries the published cursor and a reference per submitted observation, so a caller can
    tell which samples were published together.
    """

    cursor: SceneCursor
    status: str = "ok"
    mode: str = INGEST_MODE_FULL
    observation_refs: tuple[Mapping[str, Any], ...] = ()
    frame_count: int = 0
    robot_reading_count: int = 0
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if str(self.mode) not in INGEST_MODES:
            raise ValueError(
                f"ObservationReceipt.mode must be one of {sorted(INGEST_MODES)}, got {self.mode!r}"
            )
        object.__setattr__(self, "observation_refs", tuple(dict(r) for r in self.observation_refs))
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor.to_dict(),
            "status": str(self.status),
            "mode": str(self.mode),
            "observation_refs": [json_sanitize(dict(r)) for r in self.observation_refs],
            "frame_count": int(self.frame_count),
            "robot_reading_count": int(self.robot_reading_count),
            "reason": str(self.reason),
            "metrics": json_sanitize(dict(self.metrics)),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, default_scene_id: str = "") -> ObservationReceipt:
        raw_cur = payload.get("cursor")
        if isinstance(raw_cur, SceneCursor):
            cur = raw_cur
        else:
            cur = SceneCursor.from_any(raw_cur, default_scene_id=default_scene_id or None)
        return cls(
            cursor=cur,
            status=str(payload.get("status", "ok")),
            mode=str(payload.get("mode", INGEST_MODE_FULL)),
            observation_refs=tuple(dict(r) for r in (payload.get("observation_refs") or ())),
            frame_count=int(payload.get("frame_count", 0) or 0),
            robot_reading_count=int(payload.get("robot_reading_count", 0) or 0),
            reason=str(payload.get("reason", "")),
            metrics=dict(payload.get("metrics") or {}),
        )


__all__ = [
    "INGEST_MODES",
    "INGEST_MODE_FULL",
    "INGEST_MODE_TRACK",
    "OBSERVATION_KINDS",
    "FrameObservation",
    "Observation",
    "ObservationReceipt",
    "RobotObservation",
    "parse_observation",
]
