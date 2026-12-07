"""Transport and dispatch protocols decoupling thin clients from service hosts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from evidencescene.protocol.types import ChangeEventBatch, SceneCursor


@runtime_checkable
class LocalServiceDispatch(Protocol):
    """Protocol implemented by an in-process SceneService for zero-copy LocalTransport."""

    def health(self) -> dict[str, Any]: ...
    def list_scenes(self) -> list[dict[str, Any]]: ...
    def open_scene(self, payload: Mapping[str, Any]) -> dict[str, Any]: ...
    def get_scene_info(self, scene_id: str) -> dict[str, Any]: ...
    def reset_scene(self, scene_id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]: ...
    def close_scene(self, scene_id: str) -> dict[str, Any]: ...
    def dispatch_write(
        self,
        scene_id: str,
        action: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any: ...
    def dispatch_query(
        self,
        scene_id: str,
        query_name: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any: ...
    def dispatch_view(self, scene_id: str, view_name: str, payload: Mapping[str, Any]) -> Any: ...
    def changes_since(self, scene_id: str, cursor: SceneCursor | Mapping[str, Any]) -> ChangeEventBatch: ...
    def wait_for_changes(
        self,
        scene_id: str,
        cursor: SceneCursor | Mapping[str, Any],
        *,
        timeout_s: float | None = 5.0,
    ) -> ChangeEventBatch: ...
    def watch(
        self,
        scene_id: str,
        from_cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float = 1.0,
        stop_event: Any = None,
    ) -> Iterator[ChangeEventBatch]: ...


@runtime_checkable
class ServiceTransport(Protocol):
    """Transport abstraction used by SceneClient (LocalTransport or HttpTransport)."""

    @property
    def is_local(self) -> bool: ...

    def health(self) -> dict[str, Any]: ...
    def list_scenes(self) -> list[dict[str, Any]]: ...
    def open_scene(self, payload: Mapping[str, Any]) -> dict[str, Any]: ...
    def get_scene_info(self, scene_id: str) -> dict[str, Any]: ...
    def reset_scene(self, scene_id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]: ...
    def close_scene(self, scene_id: str) -> dict[str, Any]: ...
    def write(
        self,
        scene_id: str,
        action: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any: ...
    def query(
        self,
        scene_id: str,
        query_name: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any: ...
    def view(self, scene_id: str, view_name: str, payload: Mapping[str, Any]) -> Any: ...
    def changes_since(self, scene_id: str, cursor: SceneCursor) -> ChangeEventBatch: ...
    def wait_for_changes(self, scene_id: str, cursor: SceneCursor, *, timeout_s: float | None = 5.0) -> ChangeEventBatch: ...
    def watch(
        self,
        scene_id: str,
        from_cursor: SceneCursor | None = None,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float = 1.0,
        stop_event: Any = None,
    ) -> Iterator[ChangeEventBatch]: ...
    def close(self) -> None: ...
