"""Typed error hierarchy shared across SceneStore, SceneService, and SceneClient."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from evidencescene.protocol.types import SceneCursor, json_sanitize


class SceneStateError(ValueError):
    """Failure carrying the cursor of the snapshot against which the operation was checked."""

    default_code: str = "scene_state_error"
    default_status_code: int = 400

    def __init__(
        self,
        message: str,
        *,
        cursor: SceneCursor | None = None,
        code: str | None = None,
        status_code: int | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.cursor = cursor
        self.code = str(code or self.default_code)
        self.status_code = int(status_code if status_code is not None else self.default_status_code)
        self.details = dict(details) if details else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": str(self),
                "cursor": self.cursor.to_dict() if self.cursor is not None else None,
                "details": json_sanitize(self.details),
            }
        }


class RevisionConflict(SceneStateError):
    """The expected scene cursor, requested historical snapshot, or owner version is obsolete/evicted."""

    default_code = "revision_conflict"
    default_status_code = 409


class SceneCapacityError(SceneStateError):
    """The candidate update would exceed configured bounded scene capacity."""

    default_code = "capacity_exceeded"
    default_status_code = 507


class SceneNotFoundError(SceneStateError):
    """Requested scene_id does not exist on the service."""

    default_code = "scene_not_found"
    default_status_code = 404


class SceneAlreadyExistsError(SceneStateError):
    """A scene with the given scene_id already exists and if_exists='error'."""

    default_code = "scene_already_exists"
    default_status_code = 409


class InvalidRequestError(SceneStateError):
    """Malformed service command or query arguments."""

    default_code = "invalid_request"
    default_status_code = 400


class ServiceTransportError(RuntimeError):
    """Transport-level error communicating with an EvidenceScene service."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str = "transport_error",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.details = dict(details) if details else {}


_ERROR_CLASSES: dict[str, type[SceneStateError]] = {
    "revision_conflict": RevisionConflict,
    "capacity_exceeded": SceneCapacityError,
    "scene_not_found": SceneNotFoundError,
    "scene_already_exists": SceneAlreadyExistsError,
    "invalid_request": InvalidRequestError,
    "scene_state_error": SceneStateError,
}


def error_from_payload(status_code: int, payload: Mapping[str, Any] | None) -> Exception:
    """Reconstruct a typed EvidenceScene exception from a wire error payload."""
    err = payload.get("error", payload) if isinstance(payload, Mapping) else {}
    if not isinstance(err, Mapping):
        err = {}
    code = str(err.get("code") or "")
    message = str(err.get("message") or f"EvidenceScene service error (HTTP {status_code})")
    raw_cursor = err.get("cursor")
    cursor = SceneCursor.from_any(raw_cursor) if isinstance(raw_cursor, Mapping) else None
    details = err.get("details") if isinstance(err.get("details"), Mapping) else None

    cls = _ERROR_CLASSES.get(code)
    if cls is None:
        if status_code == 409:
            cls = RevisionConflict
        elif status_code == 404:
            cls = SceneNotFoundError
        elif status_code == 507:
            cls = SceneCapacityError
        elif status_code == 400:
            cls = InvalidRequestError
        else:
            return ServiceTransportError(message, status_code=status_code, code=code or "http_error", details=details)
    return cls(message, cursor=cursor, code=code or cls.default_code, status_code=status_code, details=details)
