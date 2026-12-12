"""Transports for EvidenceScene thin client: zero-copy LocalTransport and HttpTransport (TCP/Unix/SHM/SSE)."""

from __future__ import annotations

from evidencescene.protocol.types import _BoundSceneId

from collections.abc import Iterator, Mapping, Sequence
import http.client
import json
import math
import socket
import threading
from typing import Any
from urllib.parse import quote, urlencode, urlparse

from evidencescene.protocol.errors import ServiceTransportError, error_from_payload
from evidencescene.protocol.frame_wire import (
    BINARY_FRAMES_MIME,
    SHM_FRAMES_MIME,
    encode_binary_envelope,
    open_shm_envelope,
)
from evidencescene.protocol.transport import LocalServiceDispatch
from evidencescene.protocol.types import PROTOCOL_VERSION, ChangeEventBatch, SceneCursor, json_sanitize


class LocalTransport:
    """In-process zero-copy transport dispatching directly to a local ``SceneService``."""

    def __init__(self, service: LocalServiceDispatch) -> None:
        self._service = service
        self._verify_protocol_version()

    def _verify_protocol_version(self) -> None:
        """Fail closed on a version mismatch.

        `LocalServiceDispatch` is a structural Protocol, so any object with matching
        method names is accepted. In-process client and server normally share one
        `PROTOCOL_VERSION` constant, but an application pinning an old wheel for its
        controller while upgrading the service half must not silently misread responses.
        """
        try:
            health = self._service.health()
        except Exception as exc:  # pragma: no cover - defensive
            raise ServiceTransportError(f"Cannot verify local service protocol version: {exc}") from exc
        if not isinstance(health, Mapping):
            raise ServiceTransportError(
                "Local service health() must return a mapping carrying 'protocol_version'"
            )
        server_proto = health.get("protocol_version")
        if str(server_proto) != PROTOCOL_VERSION:
            raise ServiceTransportError(
                f"Protocol version mismatch with local service: server={server_proto!r}, "
                f"client={PROTOCOL_VERSION!r}"
            )

    @property
    def is_local(self) -> bool:
        return True

    def health(self) -> dict[str, Any]:
        return self._service.health()

    def list_scenes(self) -> list[dict[str, Any]]:
        return self._service.list_scenes()

    def open_scene(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._service.open_scene(payload)

    def get_scene_info(self, scene_id: str) -> dict[str, Any]:
        return self._service.get_scene_info(scene_id)

    def reset_scene(self, scene_id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._service.reset_scene(scene_id, payload)

    def close_scene(self, scene_id: str) -> dict[str, Any]:
        return self._service.close_scene(scene_id)

    def write(
        self,
        scene_id: str,
        action: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any:
        return self._service.dispatch_write(scene_id, action, payload, frames=frames, mask_hints=mask_hints)

    def query(
        self,
        scene_id: str,
        query_name: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any:
        return self._service.dispatch_query(scene_id, query_name, payload, frames=frames, mask_hints=mask_hints)

    def view(self, scene_id: str, view_name: str, payload: Mapping[str, Any]) -> Any:
        return self._service.dispatch_view(scene_id, view_name, payload)

    def changes_since(self, scene_id: str, cursor: SceneCursor) -> ChangeEventBatch:
        return self._service.changes_since(scene_id, cursor)

    def wait_for_changes(self, scene_id: str, cursor: SceneCursor, *, timeout_s: float | None = 5.0) -> ChangeEventBatch:
        return self._service.wait_for_changes(scene_id, cursor, timeout_s=timeout_s)

    def watch(
        self,
        scene_id: str,
        from_cursor: SceneCursor | None = None,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float = 0.5,
        stop_event: Any = None,
    ) -> Iterator[ChangeEventBatch]:
        return self._service.watch(
            scene_id,
            from_cursor=from_cursor,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            stop_event=stop_event,
        )

    def close(self) -> None:
        return


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


class HttpTransport:
    """HTTP/1.1 + Unix-Socket + POSIX-SHM/Binary + SSE client transport (stdlib only)."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 30.0,
        use_shm: bool | None = None,
    ) -> None:
        raw_url = str(base_url).strip().rstrip("/")
        if not raw_url:
            raise ValueError("base_url must be a non-empty http:// or unix:// URL")
        self._base_url = raw_url
        self._timeout_s = float(timeout_s)
        self._unix_socket: str | None = None
        self._host: str = "127.0.0.1"
        self._port: int = 8765
        self._scheme: str = "http"

        if raw_url.startswith("unix://"):
            self._scheme = "unix"
            self._unix_socket = raw_url[len("unix://") :]
            is_local_host = True
        else:
            parsed = urlparse(raw_url)
            if parsed.scheme not in ("http", "https"):
                raise ValueError(f"Unsupported EvidenceScene transport scheme: {parsed.scheme!r}")
            self._scheme = parsed.scheme
            self._host = parsed.hostname or "127.0.0.1"
            self._port = int(parsed.port or (443 if self._scheme == "https" else 80))
            is_local_host = self._host in ("127.0.0.1", "localhost", "::1")

        # Default to zero-copy POSIX SHM for same-host RGB-D transfers; binary framing for remote hosts.
        self._use_shm = bool(is_local_host) if use_shm is None else bool(use_shm)
        self._closed = threading.Event()
        self._active_conns_lock = threading.Lock()
        self._active_conns: set[http.client.HTTPConnection] = set()

    def _register_conn(self, conn: http.client.HTTPConnection) -> None:
        with self._active_conns_lock:
            self._active_conns.add(conn)

    def _unregister_conn(self, conn: http.client.HTTPConnection) -> None:
        with self._active_conns_lock:
            self._active_conns.discard(conn)

    @property
    def is_local(self) -> bool:
        return False

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def use_shm(self) -> bool:
        return self._use_shm

    def _open_conn(self, *, timeout_s: float | None = None) -> http.client.HTTPConnection:
        eff_timeout = self._timeout_s if timeout_s is None else float(timeout_s)
        if self._scheme == "unix":
            assert self._unix_socket is not None
            return _UnixHTTPConnection(self._unix_socket, timeout=eff_timeout)
        if self._scheme == "https":
            return http.client.HTTPSConnection(self._host, self._port, timeout=eff_timeout)
        return http.client.HTTPConnection(self._host, self._port, timeout=eff_timeout)

    def _send(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        content_type: str = "application/json",
        timeout_s: float | None = None,
    ) -> Any:
        headers = {
            "Accept": "application/json",
            "X-EvidenceScene-Protocol": PROTOCOL_VERSION,
        }
        if body is not None:
            headers["Content-Type"] = content_type
            headers["Content-Length"] = str(len(body))
        conn = self._open_conn(timeout_s=timeout_s)
        self._register_conn(conn)
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            status = int(resp.status)
            server_proto = (resp.getheader("X-EvidenceScene-Protocol") or "").strip()
        except (OSError, http.client.HTTPException) as exc:
            raise ServiceTransportError(f"Transport error talking to {self._base_url}: {exc}") from exc
        finally:
            self._unregister_conn(conn)
            conn.close()

        # Fail closed: an ABSENT header is a mismatch, not a pass. A proxy or a future
        # server that drops the header must not silently disable version negotiation.
        if server_proto != PROTOCOL_VERSION:
            raise ServiceTransportError(
                f"Protocol version mismatch with {self._base_url}: server={server_proto or '<absent>'!r}, "
                f"client={PROTOCOL_VERSION!r}"
            )

        parsed: Any = None
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                parsed = {"error": {"message": raw.decode("utf-8", errors="replace")}}
        if status >= 400:
            raise error_from_payload(status, parsed if isinstance(parsed, Mapping) else None)
        # The body carries its own protocol_version; validate it too, so a response that
        # slipped past the header check cannot be misread by an old client.
        if isinstance(parsed, Mapping):
            body_proto = parsed.get("protocol_version")
            if body_proto is not None and str(body_proto) != PROTOCOL_VERSION:
                raise ServiceTransportError(
                    f"Protocol version mismatch in response body from {self._base_url}: "
                    f"server={body_proto!r}, client={PROTOCOL_VERSION!r}"
                )
        return parsed

    def _send_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        body = (
            json.dumps(json_sanitize(dict(payload)), separators=(",", ":"), allow_nan=False).encode("utf-8")
            if payload is not None
            else None
        )
        return self._send(method, path, body=body, content_type="application/json", timeout_s=timeout_s)

    @staticmethod
    def _scene_path(scene_id: str, *suffix: str) -> str:
        parts = ["v2", "scenes", quote(str(scene_id), safe=""), *(quote(s, safe="") for s in suffix)]
        if isinstance(scene_id, _BoundSceneId):
            parts[1:1] = ["instances", str(scene_id.created_at_ns)]
        return "/" + "/".join(parts)

    def health(self) -> dict[str, Any]:
        return self._send_json("GET", "/v2/health")

    def list_scenes(self) -> list[dict[str, Any]]:
        res = self._send_json("GET", "/v2/scenes")
        return list(res.get("scenes", []))

    def open_scene(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._send_json("POST", "/v2/scenes", payload)

    def get_scene_info(self, scene_id: str) -> dict[str, Any]:
        return self._send_json("GET", self._scene_path(scene_id))

    def reset_scene(self, scene_id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._send_json("POST", self._scene_path(scene_id, "reset"), payload or {})

    def close_scene(self, scene_id: str) -> dict[str, Any]:
        return self._send_json("DELETE", self._scene_path(scene_id))

    def write(
        self,
        scene_id: str,
        action: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any:
        path = self._scene_path(scene_id, "write", action)
        if frames is not None or mask_hints:
            eff_frames = frames or ()
            if self._use_shm:
                with open_shm_envelope(eff_frames, payload, mask_hints=mask_hints) as manifest:
                    return self._send("POST", path, body=manifest, content_type=SHM_FRAMES_MIME)
            encoded = encode_binary_envelope(eff_frames, payload, mask_hints=mask_hints)
            return self._send("POST", path, body=encoded, content_type=BINARY_FRAMES_MIME)
        return self._send_json("POST", path, payload)

    def query(
        self,
        scene_id: str,
        query_name: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any:
        path = self._scene_path(scene_id, "query", query_name)
        if frames is not None or mask_hints:
            eff_frames = frames or ()
            if self._use_shm:
                with open_shm_envelope(eff_frames, payload, mask_hints=mask_hints) as manifest:
                    return self._send("POST", path, body=manifest, content_type=SHM_FRAMES_MIME)
            encoded = encode_binary_envelope(eff_frames, payload, mask_hints=mask_hints)
            return self._send("POST", path, body=encoded, content_type=BINARY_FRAMES_MIME)
        return self._send_json("POST", path, payload)

    def view(self, scene_id: str, view_name: str, payload: Mapping[str, Any]) -> Any:
        return self._send_json("POST", self._scene_path(scene_id, "view", view_name), payload)

    def changes_since(self, scene_id: str, cursor: SceneCursor) -> ChangeEventBatch:
        qs = urlencode({"epoch": cursor.epoch, "revision": cursor.revision})
        raw = self._send_json("GET", f"{self._scene_path(scene_id, 'changes')}?{qs}")
        return ChangeEventBatch.from_dict(raw)

    def wait_for_changes(self, scene_id: str, cursor: SceneCursor, *, timeout_s: float | None = 5.0) -> ChangeEventBatch:
        if timeout_s is None:
            wait_val = 5.0
        else:
            wait_val = float(timeout_s)
            if not math.isfinite(wait_val) or wait_val < 0.0:
                raise ValueError(f"timeout_s must be finite and >= 0 (got {timeout_s})")
        qs = urlencode({"epoch": cursor.epoch, "revision": cursor.revision, "wait_s": wait_val})
        raw = self._send_json(
            "GET",
            f"{self._scene_path(scene_id, 'changes')}?{qs}",
            timeout_s=max(self._timeout_s, wait_val + 5.0),
        )
        return ChangeEventBatch.from_dict(raw)

    def watch(
        self,
        scene_id: str,
        from_cursor: SceneCursor | None = None,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float = 0.5,
        stop_event: Any = None,
    ) -> Iterator[ChangeEventBatch]:
        poll_val = float(poll_interval_s)
        if not math.isfinite(poll_val) or poll_val < 0.0:
            raise ValueError(f"poll_interval_s must be finite and >= 0 (got {poll_interval_s})")
        params: dict[str, Any] = {"poll_s": max(0.05, poll_val)}
        if from_cursor is not None:
            params["epoch"] = from_cursor.epoch
            params["revision"] = from_cursor.revision
        if timeout_s is not None:
            t_val = float(timeout_s)
            if not math.isfinite(t_val) or t_val < 0.0:
                raise ValueError(f"timeout_s must be finite and >= 0 (got {timeout_s})")
            params["timeout_s"] = max(0.05, t_val)
        path = f"{self._scene_path(scene_id, 'watch')}?{urlencode(params)}"
        sock_timeout = max(5.0, poll_val * 4.0 + 2.0)
        conn = self._open_conn(timeout_s=sock_timeout)
        self._register_conn(conn)
        try:
            conn.request(
                "GET",
                path,
                headers={"Accept": "text/event-stream", "X-EvidenceScene-Protocol": PROTOCOL_VERSION},
            )
            resp = conn.getresponse()
            server_proto = (resp.getheader("X-EvidenceScene-Protocol") or "").strip()
            if server_proto != PROTOCOL_VERSION:
                raise ServiceTransportError(
                    f"Protocol version mismatch with {self._base_url}: server={server_proto or '<absent>'!r}, "
                    f"client={PROTOCOL_VERSION!r}"
                )
            if resp.status >= 400:
                raw = resp.read()
                parsed: Any = None
                if raw:
                    try:
                        parsed = json.loads(raw.decode("utf-8"))
                    except json.JSONDecodeError:
                        parsed = {"error": {"message": raw.decode("utf-8", errors="replace")}}
                raise error_from_payload(int(resp.status), parsed if isinstance(parsed, Mapping) else None)

            event_name: str | None = None
            data_lines: list[str] = []
            while not self._closed.is_set() and (stop_event is None or not stop_event.is_set()):
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if event_name == "changes" and data_lines:
                        payload = json.loads("\n".join(data_lines))
                        yield ChangeEventBatch.from_dict(payload)
                    event_name = None
                    data_lines = []
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
        except (OSError, http.client.HTTPException) as exc:
            if not self._closed.is_set() and (stop_event is None or not stop_event.is_set()):
                raise ServiceTransportError(f"Watch stream interrupted on {self._base_url}: {exc}") from exc
        finally:
            self._unregister_conn(conn)
            conn.close()

    def close(self) -> None:
        self._closed.set()
        with self._active_conns_lock:
            conns = list(self._active_conns)
        for conn in conns:
            try:
                sock = getattr(conn, "sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                conn.close()
            except Exception:
                pass
