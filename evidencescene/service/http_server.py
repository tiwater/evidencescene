"""Multithreaded HTTP/1.1 + Unix-Socket + SSE + Binary/SHM server for SceneService.

Uses Python standard library only (zero third-party web framework dependencies):
  - ``GET  /v1/health``
  - ``GET  /v1/scenes`` | ``POST /v1/scenes``
  - ``GET  /v1/scenes/<id>`` | ``POST /v1/scenes/<id>/reset`` | ``DELETE /v1/scenes/<id>``
  - ``POST /v1/scenes/<id>/write/<action>``  (JSON, raw binary RGB-D, or POSIX SHM manifest)
  - ``POST /v1/scenes/<id>/query/<query>``   (cursor-pinned read-only spatial queries)
  - ``GET|POST /v1/scenes/<id>/view/<view>`` (human 3D viewer geometry & projections)
  - ``GET  /v1/scenes/<id>/changes?epoch=&revision=[&wait_s=]``
  - ``GET  /v1/scenes/<id>/watch?epoch=&revision=`` (Server-Sent Events ``text/event-stream``)
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
from socketserver import ThreadingMixIn, UnixStreamServer
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from evidencescene.protocol.errors import (
    InvalidRequestError,
    SceneStateError,
)
from evidencescene.protocol.frame_wire import (
    BINARY_FRAMES_MIME,
    SHM_FRAMES_MIME,
    decode_binary_envelope,
    decode_shm_envelope,
)
from evidencescene.protocol.types import SceneCursor, json_sanitize
from evidencescene.service.scene_service import SceneService


def _make_handler(service: SceneService, server_stop: threading.Event) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(json_sanitize(payload), separators=(",", ":"), allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_error_exc(self, exc: Exception) -> None:
            if isinstance(exc, SceneStateError):
                self._send_json(exc.status_code, exc.to_dict())
            elif isinstance(exc, (ValueError, KeyError, TypeError)):
                err = InvalidRequestError(str(exc))
                self._send_json(err.status_code, err.to_dict())
            else:
                self._send_json(
                    500,
                    {"error": {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}", "cursor": None}},
                )

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return b""
            return self.rfile.read(length)

        def _read_json_body(self) -> dict[str, Any]:
            raw = self._read_body()
            if not raw:
                return {}
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise InvalidRequestError("JSON request body must be an object")
            return data

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            parts = [unquote(seg) for seg in parsed.path.strip("/").split("/") if seg]
            qs = parse_qs(parsed.query)
            try:
                if parts == ["v1", "health"]:
                    self._send_json(200, service.health())
                    return
                if parts == ["v1", "scenes"]:
                    self._send_json(200, {"scenes": service.list_scenes()})
                    return
                if len(parts) == 3 and parts[:2] == ["v1", "scenes"]:
                    self._send_json(200, service.get_scene_info(parts[2]))
                    return
                if len(parts) == 5 and parts[:2] == ["v1", "scenes"] and parts[3] == "view":
                    scene_id, view_name = parts[2], parts[4]
                    payload: dict[str, Any] = {}
                    if "entity_id" in qs:
                        payload["entity_id"] = qs["entity_id"][0]
                    if "epoch" in qs and "revision" in qs:
                        payload["at_cursor"] = {
                            "scene_id": scene_id,
                            "epoch": int(qs["epoch"][0]),
                            "revision": int(qs["revision"][0]),
                        }
                    self._send_json(200, service.dispatch_view(scene_id, view_name, payload))
                    return
                if len(parts) == 4 and parts[:2] == ["v1", "scenes"] and parts[3] == "changes":
                    scene_id = parts[2]
                    if "epoch" not in qs or "revision" not in qs:
                        raise InvalidRequestError("Query parameters 'epoch' and 'revision' are required")
                    cursor = SceneCursor(scene_id, int(qs["epoch"][0]), int(qs["revision"][0]))
                    wait_s_raw = qs.get("wait_s")
                    if wait_s_raw is not None:
                        wait_s = max(0.0, min(60.0, float(wait_s_raw[0])))
                        batch = service.wait_for_changes(scene_id, cursor, timeout_s=wait_s, stop_event=server_stop)
                    else:
                        batch = service.changes_since(scene_id, cursor)
                    self._send_json(200, batch.to_dict())
                    return
                if len(parts) == 4 and parts[:2] == ["v1", "scenes"] and parts[3] == "watch":
                    scene_id = parts[2]
                    info = service.get_scene_info(scene_id)
                    if "epoch" in qs and "revision" in qs:
                        start_cur = SceneCursor(scene_id, int(qs["epoch"][0]), int(qs["revision"][0]))
                    else:
                        start_cur = SceneCursor.from_any(info["cursor"])
                    timeout_s = float(qs["timeout_s"][0]) if "timeout_s" in qs else None
                    poll_s = float(qs["poll_s"][0]) if "poll_s" in qs else 0.5
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.close_connection = True

                    # Initial handshake event with the subscription's starting cursor.
                    hello = json.dumps({"cursor": start_cur.to_dict()}, separators=(",", ":"), allow_nan=False)
                    self.wfile.write(f"event: ready\ndata: {hello}\n\n".encode("utf-8"))
                    self.wfile.flush()

                    deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
                    cur = start_cur
                    while not server_stop.is_set() and not service.is_shutdown:
                        wait_s = max(0.05, min(2.0, poll_s))
                        if deadline is not None:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                break
                            wait_s = min(wait_s, rem)
                        try:
                            batch = service.wait_for_changes(scene_id, cur, timeout_s=wait_s, stop_event=server_stop)
                        except SceneStateError:
                            break
                        if batch.resnapshot_required or batch.changes or batch.cursor != cur:
                            cur = batch.cursor
                            data = json.dumps(batch.to_dict(), separators=(",", ":"), allow_nan=False)
                            try:
                                self.wfile.write(f"event: changes\ndata: {data}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                break
                        else:
                            try:
                                self.wfile.write(b": heartbeat\n\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                break
                        if deadline is not None and time.monotonic() >= deadline:
                            break
                    return

                self._send_json(404, {"error": {"code": "not_found", "message": f"Unknown route: {parsed.path}"}})
            except Exception as exc:
                self._send_error_exc(exc)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            parts = [unquote(seg) for seg in parsed.path.strip("/").split("/") if seg]
            ctype = (self.headers.get("Content-Type") or "application/json").split(";", 1)[0].strip().lower()
            try:
                if parts == ["v1", "scenes"]:
                    body = self._read_json_body()
                    self._send_json(200, service.open_scene(body))
                    return
                if len(parts) == 4 and parts[:2] == ["v1", "scenes"] and parts[3] == "reset":
                    body = self._read_json_body()
                    self._send_json(200, service.reset_scene(parts[2], body))
                    return
                if len(parts) == 5 and parts[:2] == ["v1", "scenes"] and parts[3] == "write":
                    scene_id, action = parts[2], parts[4]
                    if ctype == BINARY_FRAMES_MIME:
                        raw = self._read_body()
                        frames, masks, meta = decode_binary_envelope(raw)
                        res = service.dispatch_write(scene_id, action, meta, frames=frames, mask_hints=masks)
                    elif ctype == SHM_FRAMES_MIME:
                        raw = self._read_body()
                        frames, masks, meta = decode_shm_envelope(raw)
                        res = service.dispatch_write(scene_id, action, meta, frames=frames, mask_hints=masks)
                    else:
                        body = self._read_json_body()
                        res = service.dispatch_write(scene_id, action, body)
                    self._send_json(200, res)
                    return
                if len(parts) == 5 and parts[:2] == ["v1", "scenes"] and parts[3] == "query":
                    scene_id, query_name = parts[2], parts[4]
                    if ctype == BINARY_FRAMES_MIME:
                        raw = self._read_body()
                        frames, masks, meta = decode_binary_envelope(raw)
                        res = service.dispatch_query(scene_id, query_name, meta, frames=frames, mask_hints=masks)
                    elif ctype == SHM_FRAMES_MIME:
                        raw = self._read_body()
                        frames, masks, meta = decode_shm_envelope(raw)
                        res = service.dispatch_query(scene_id, query_name, meta, frames=frames, mask_hints=masks)
                    else:
                        body = self._read_json_body()
                        res = service.dispatch_query(scene_id, query_name, body)
                    self._send_json(200, res)
                    return
                if len(parts) == 5 and parts[:2] == ["v1", "scenes"] and parts[3] == "view":
                    scene_id, view_name = parts[2], parts[4]
                    body = self._read_json_body()
                    res = service.dispatch_view(scene_id, view_name, body)
                    self._send_json(200, res)
                    return

                self._send_json(404, {"error": {"code": "not_found", "message": f"Unknown route: {parsed.path}"}})
            except Exception as exc:
                self._send_error_exc(exc)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            parts = [unquote(seg) for seg in parsed.path.strip("/").split("/") if seg]
            try:
                if len(parts) == 3 and parts[:2] == ["v1", "scenes"]:
                    self._send_json(200, service.close_scene(parts[2]))
                    return
                self._send_json(404, {"error": {"code": "not_found", "message": f"Unknown route: {parsed.path}"}})
            except Exception as exc:
                self._send_error_exc(exc)

    return _Handler


class _ThreadedTCPHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _ThreadedUnixHTTPServer(ThreadingMixIn, UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self) -> None:
        super().server_bind()
        self.server_name = "localhost"
        self.server_port = 0


class SceneHTTPServer:
    """Long-lived HTTP/SSE/SHM service host for an EvidenceScene ``SceneService``."""

    def __init__(
        self,
        service: SceneService | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        unix_socket: str | Path | None = None,
    ) -> None:
        self.service = service if service is not None else SceneService()
        self._stop_event = threading.Event()
        self._unix_socket = Path(unix_socket) if unix_socket is not None else None
        handler = _make_handler(self.service, self._stop_event)
        if self._unix_socket is not None:
            self._unix_socket.parent.mkdir(parents=True, exist_ok=True)
            if self._unix_socket.exists():
                self._unix_socket.unlink()
            self._httpd: Any = _ThreadedUnixHTTPServer(str(self._unix_socket), handler)
            self._url = f"unix://{self._unix_socket}"
        else:
            self._httpd = _ThreadedTCPHTTPServer((str(host), int(port)), handler)
            bound_host, bound_port = self._httpd.server_address[:2]
            self._url = f"http://{bound_host}:{bound_port}"
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return self._url

    @property
    def port(self) -> int | None:
        if self._unix_socket is not None:
            return None
        return int(self._httpd.server_address[1])

    def serve_forever(self, poll_interval: float = 0.2) -> None:
        try:
            self._httpd.serve_forever(poll_interval=poll_interval)
        finally:
            self.stop()

    def start_background(self) -> str:
        if self._thread is not None and self._thread.is_alive():
            return self._url
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="evidencescene-http-server",
            daemon=True,
        )
        self._thread.start()
        return self._url

    def stop(self) -> None:
        self._stop_event.set()
        self.service.shutdown()
        try:
            self._httpd.shutdown()
        except Exception:
            pass
        try:
            self._httpd.server_close()
        except Exception:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._unix_socket is not None and self._unix_socket.exists():
            try:
                os.unlink(self._unix_socket)
            except OSError:
                pass

    def __enter__(self) -> SceneHTTPServer:
        self.start_background()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()
