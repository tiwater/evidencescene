"""Standalone HTTP Server for EvidenceScene v3 (One Spatial State, Two Interfaces).

Serves BOTH:
  - Machine Spatial State API (`/v1/snapshot`, `/v1/surfaces/<id>.estm`, `/v1/changes`,
    `/v1/assess`, `/v1/revalidate`, `/v1/evaluate_viewpoints`, `/v1/select_surface`,
    `/v1/ingest/rgbd`, `/v1/sync`, `/v1/reset`)
  - Human Visual Interface (`/viewer` + `/static/*`) consuming the exact same
    `SceneCursor` and `ESTM` binary surface mesh, with optional robot kinematics
    overlay proxied from an attached robot/sensor host (`--sensor-host`).

Pure Python stdlib `http.server` + NumPy/EvidenceScene (zero extra web framework deps).
"""

from __future__ import annotations

import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse
import urllib.error
import urllib.request

import numpy as np

from evidencescene._accel import native_enabled
from evidencescene.service.runtime import (
    EntityObservationHint,
    EvidenceSceneRuntime,
    PlaneHint,
    RGBDFrameInput,
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


def decode_rgbd_bundle_json(payload: Mapping[str, Any]) -> tuple[
    list[RGBDFrameInput],
    str,
    int,
    str,
    int,
    tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None,
    PlaneHint | None,
    list[EntityObservationHint],
]:
    """Decode transport-independent JSON/base64 calibrated RGB-D bundle."""
    frames: list[RGBDFrameInput] = []
    for item in payload.get("frames") or []:
        h = int(item["height"])
        w = int(item["width"])
        rgb_bytes = base64.b64decode(item["rgb_u8_b64"])
        depth_bytes = base64.b64decode(item["depth_f32_b64"])
        rgb_u8 = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((h, w, 3)).copy()
        depth_m = np.frombuffer(depth_bytes, dtype=np.float32).reshape((h, w)).astype(np.float64)
        K = np.asarray(item["K"], dtype=np.float64).reshape((3, 3))
        T = np.asarray(item["world_from_camera"], dtype=np.float64).reshape((4, 4))
        frames.append(
            RGBDFrameInput(
                camera_id=str(item["camera_id"]),
                rgb_u8=rgb_u8,
                depth_m=depth_m,
                intrinsics_3x3=K,
                world_from_camera_4x4=T,
                mount=str(item.get("mount") or "fixed_world"),
                fovy_deg=float(item.get("fovy_deg", 60.0)),
                aspect=float(item.get("aspect", w / max(1, h))),
            )
        )

    clock_id = str(payload.get("clock_id") or "sensor-clock")
    observation_ns = int(payload.get("observation_ns") or time.monotonic_ns())
    evidence_source = str(payload.get("evidence_source") or "sensor")
    stride = max(1, int(payload.get("stride", 3)))

    roi_raw = payload.get("roi_bounds_m")
    roi_bounds = None
    if isinstance(roi_raw, (list, tuple)) and len(roi_raw) == 3:
        roi_bounds = (
            (float(roi_raw[0][0]), float(roi_raw[0][1])),
            (float(roi_raw[1][0]), float(roi_raw[1][1])),
            (float(roi_raw[2][0]), float(roi_raw[2][1])),
        )

    plane_raw = payload.get("plane_hint")
    plane_hint = None
    if isinstance(plane_raw, Mapping):
        n = plane_raw.get("normal") or (0.0, 0.0, 1.0)
        plane_hint = PlaneHint(
            owner_id=str(plane_raw.get("owner_id") or "tabletop"),
            normal=(float(n[0]), float(n[1]), float(n[2])),
            offset_m=float(plane_raw.get("offset_m", 0.0)),
            rmse_m=float(plane_raw.get("rmse_m", 0.002)),
        )

    entity_hints: list[EntityObservationHint] = []
    for eh in payload.get("entity_hints") or []:
        entity_hints.append(
            EntityObservationHint(
                entity_id=str(eh["entity_id"]),
                scene_from_entity_4x4=np.asarray(eh["scene_from_entity"], dtype=np.float64).reshape((4, 4)),
                shape_class=str(eh.get("shape_class") or "box"),
                crop_radius_xy_m=float(eh.get("crop_radius_xy_m", 0.055)),
                crop_half_z_m=float(eh.get("crop_half_z_m", 0.065)),
                source_id=str(eh.get("source_id") or "rgbd-multi-camera"),
            )
        )
    return frames, clock_id, observation_ns, evidence_source, stride, roi_bounds, plane_hint, entity_hints


class EvidenceSceneHTTPApp:
    """Thread-safe controller backing the EvidenceScene v3 HTTP service."""

    def __init__(
        self,
        runtime: EvidenceSceneRuntime,
        *,
        sensor_host_url: str | None = None,
    ) -> None:
        self.runtime = runtime
        self.sensor_host_url = (sensor_host_url or "").strip().rstrip("/") or None
        self._sync_lock = threading.RLock()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._last_host_step_seq: int | None = None
        self._last_host_reset_seq: int | None = None
        self._last_sync_mono = 0.0
        self._cached_kinematics: dict[str, Any] | None = None
        self._cached_kinematics_mono = 0.0

    def _http_get_json(self, url: str, timeout: float = 8.0) -> dict[str, Any]:
        with self._opener.open(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_robot_kinematics(self, *, force: bool = False) -> dict[str, Any] | None:
        """Fetch live authoritative 4x4 link/mesh transforms from attached robot host (if configured)."""
        if not self.sensor_host_url:
            return None
        now = time.monotonic()
        if not force and self._cached_kinematics is not None and (now - self._cached_kinematics_mono) < 0.06:
            return self._cached_kinematics
        try:
            kin = self._http_get_json(f"{self.sensor_host_url}/robot/kinematics", timeout=3.0)
            self._cached_kinematics = kin
            self._cached_kinematics_mono = now
            return kin
        except Exception:  # noqa: BLE001
            return self._cached_kinematics

    def fetch_robot_asset(self, rel_path: str) -> tuple[bytes, str, str] | None:
        """Proxy validated robot STL mesh assets from attached robot host."""
        if not self.sensor_host_url:
            return None
        cleaned = (rel_path or "").strip().lstrip("/")
        if not cleaned or ".." in Path(cleaned).parts:
            return None
        url = f"{self.sensor_host_url}/assets/robot/{cleaned}"
        try:
            with self._opener.open(url, timeout=8.0) as resp:
                data = resp.read()
                mime = resp.headers.get("Content-Type") or "application/octet-stream"
                etag = resp.headers.get("ETag") or ""
                return data, mime, etag
        except Exception:  # noqa: BLE001
            return None

    def sync_from_sensor_host(self, *, force: bool = False) -> dict[str, Any]:
        """Pull latest calibrated RGB-D bundle from `--sensor-host` when host scene changes."""
        if not self.sensor_host_url:
            return self.runtime.snapshot_dict()

        with self._sync_lock:
            now = time.monotonic()
            # Fast-path check: inspect lightweight kinematics step_seq before fetching full RGB-D
            if not force and self._last_host_step_seq is not None and (now - self._last_sync_mono) < 0.25:
                return self.runtime.snapshot_dict()

            kin = self.fetch_robot_kinematics(force=True)
            if kin is not None:
                h_step = int(kin.get("step_seq", -1))
                h_reset = int(kin.get("reset_seq", 0))
                if self._last_host_reset_seq is not None and h_reset != self._last_host_reset_seq:
                    self.runtime.reset(reason="sensor_host_epoch_reset")
                    self._last_host_step_seq = None
                self._last_host_reset_seq = h_reset
                if not force and self._last_host_step_seq is not None and h_step == self._last_host_step_seq:
                    self._last_sync_mono = now
                    return self.runtime.snapshot_dict()

            bundle = self._http_get_json(f"{self.sensor_host_url}/sensors/rgbd", timeout=12.0)
            b_reset = int(bundle.get("reset_seq", 0))
            if self._last_host_reset_seq is not None and b_reset != self._last_host_reset_seq:
                self.runtime.reset(reason="sensor_host_epoch_reset")
            self._last_host_reset_seq = b_reset

            frames, clock_id, obs_ns, ev_src, stride, roi, plane_hint, entity_hints = decode_rgbd_bundle_json(bundle)
            snap_dict = self.runtime.ingest_rgbd_bundle(
                frames,
                clock_id=clock_id,
                observation_ns=obs_ns,
                evidence_source=ev_src,
                stride=stride,
                roi_bounds_m=roi,
                plane_hint=plane_hint,
                entity_hints=entity_hints,
            )
            if bundle.get("step_seq") is not None:
                self._last_host_step_seq = int(bundle["step_seq"])
            self._last_sync_mono = time.monotonic()
            return snap_dict

    def get_snapshot(self, *, refresh: bool = False) -> dict[str, Any]:
        if self.sensor_host_url:
            try:
                return self.sync_from_sensor_host(force=refresh)
            except Exception:  # noqa: BLE001
                return self.runtime.snapshot_dict()
        return self.runtime.snapshot_dict()

    def health(self) -> dict[str, Any]:
        snap = self.runtime.store.snapshot()
        return {
            "status": "ok",
            "service": "evidencescene-v3",
            "native_acceleration": bool(native_enabled()),
            "frame_id": self.runtime.frame_id,
            "sensor_host_url": self.sensor_host_url,
            "cursor": {
                "scene_id": snap.cursor.scene_id,
                "epoch": int(snap.cursor.epoch),
                "revision": int(snap.cursor.revision),
            },
        }


def _read_static(rel: str) -> tuple[bytes, str] | None:
    cleaned = (rel or "").strip().lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        return None
    root = _STATIC_DIR.resolve()
    cand = (root / cleaned).resolve()
    try:
        cand.relative_to(root)
    except ValueError:
        return None
    if not cand.is_file():
        return None
    return cand.read_bytes(), _STATIC_MIME.get(cand.suffix.lower(), "application/octet-stream")


def create_evidencescene_server(
    app: EvidenceSceneHTTPApp,
    *,
    host: str = "127.0.0.1",
    port: int = 8895,
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP server exposing EvidenceScene's Machine API and Human Viewer."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = 200,
            *,
            cache_control: str = "no-store",
            etag: str = "",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", cache_control)
            self.send_header("Access-Control-Allow-Origin", "*")
            if etag:
                self.send_header("ETag", etag)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8")) if raw.strip() else {}

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)

            if path in ("/", "/viewer"):
                asset = _read_static("viewer.html")
                if asset is None:
                    self._send_json({"error": "viewer.html not installed"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                else:
                    self._send_bytes(asset[0], asset[1])
                return

            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                asset = _read_static(rel)
                if asset is None:
                    self._send_json({"error": f"Static asset not found: {rel}"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_bytes(asset[0], asset[1], cache_control="public, max-age=60")
                return

            if path == "/v1/health":
                self._send_json(app.health())
                return

            if path == "/v1/snapshot":
                refresh = (qs.get("refresh") or ["0"])[0] in ("1", "true", "yes")
                self._send_json(app.get_snapshot(refresh=refresh))
                return

            if path == "/v1/surfels":
                if app.sensor_host_url and not app.runtime.store.snapshot().entity_poses:
                    app.get_snapshot(refresh=True)
                self._send_json(app.runtime.surfels_payload())
                return

            if path.startswith("/v1/surfaces/") and path.endswith(".estm"):
                owner_id = path[len("/v1/surfaces/") : -len(".estm")]
                if app.sensor_host_url and owner_id not in app.runtime.store.snapshot().surfaces:
                    app.get_snapshot(refresh=True)
                res = app.runtime.surface_estm(owner_id)
                if res is None:
                    self._send_json({"error": f"Surface {owner_id!r} not committed"}, HTTPStatus.NOT_FOUND)
                else:
                    raw, cur = res
                    etag = f'"{cur["scene_id"][:8]}-{cur["epoch"]}-{cur["revision"]}"'
                    self._send_bytes(raw, "application/octet-stream", etag=etag)
                return

            if path == "/v1/changes":
                scene_id = (qs.get("scene_id") or [""])[0]
                epoch = int((qs.get("epoch") or ["0"])[0])
                revision = int((qs.get("revision") or ["0"])[0])
                self._send_json(app.runtime.changes_since(scene_id=scene_id, epoch=epoch, revision=revision))
                return

            if path == "/v1/robot/kinematics":
                kin = app.fetch_robot_kinematics(force=(qs.get("force") or ["0"])[0] in ("1", "true"))
                if kin is None:
                    self._send_json({"available": False, "meshes": [], "zones": {}})
                else:
                    self._send_json({"available": True, **kin})
                return

            if path.startswith("/v1/robot/assets/"):
                rel = path[len("/v1/robot/assets/") :]
                asset = app.fetch_robot_asset(rel)
                if asset is None:
                    self._send_json({"error": f"Robot asset not found: {rel}"}, HTTPStatus.NOT_FOUND)
                else:
                    data, mime, etag = asset
                    if etag and self.headers.get("If-None-Match") == etag:
                        self.send_response(HTTPStatus.NOT_MODIFIED)
                        self.send_header("ETag", etag)
                        self.end_headers()
                        return
                    self._send_bytes(data, mime, cache_control="public, max-age=3600", etag=etag)
                return

            self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path.rstrip("/") or "/"
            try:
                body = self._read_json()
                if path == "/v1/ingest/rgbd":
                    frames, clock_id, obs_ns, ev_src, stride, roi, plane_hint, entity_hints = decode_rgbd_bundle_json(body)
                    self._send_json(
                        app.runtime.ingest_rgbd_bundle(
                            frames,
                            clock_id=clock_id,
                            observation_ns=obs_ns,
                            evidence_source=ev_src,
                            stride=stride,
                            roi_bounds_m=roi,
                            plane_hint=plane_hint,
                            entity_hints=entity_hints,
                            observation_tag=body.get("observation_tag"),
                        )
                    )
                    return

                if path == "/v1/sync":
                    self._send_json(app.sync_from_sensor_host(force=True))
                    return

                if path == "/v1/reset":
                    self._send_json(app.runtime.reset(reason=str(body.get("reason") or "http_reset")))
                    return

                if path == "/v1/assess":
                    if app.sensor_host_url:
                        app.get_snapshot(refresh=bool(body.get("refresh", True)))
                    self._send_json(
                        app.runtime.assess_spatial_requirements(
                            entity_id=str(body.get("entity_id") or "red_cylinder"),
                            task_mode=str(body.get("task_mode") or "body_grasp"),
                            reference_clock_id=body.get("reference_clock_id"),
                            reference_ns=int(body["reference_ns"]) if body.get("reference_ns") is not None else None,
                            max_age_ms=float(body.get("max_age_ms", 2000.0)),
                            max_stddev_m=float(body["max_stddev_m"]) if body.get("max_stddev_m") is not None else None,
                            entity_point_m=body.get("entity_point_m"),
                        )
                    )
                    return

                if path == "/v1/revalidate":
                    self._send_json(
                        app.runtime.revalidate_spatial_requirements(
                            str(body.get("assessment_id") or ""),
                            reference_clock_id=body.get("reference_clock_id"),
                            reference_ns=int(body["reference_ns"]) if body.get("reference_ns") is not None else None,
                        )
                    )
                    return

                if path == "/v1/evaluate_viewpoints":
                    self._send_json(
                        app.runtime.evaluate_viewpoints(
                            str(body.get("assessment_id") or ""),
                            candidates_xyz_m=body.get("candidates_xyz_m"),
                            reference_xyz_m=body.get("reference_xyz_m"),
                        )
                    )
                    return

                if path == "/v1/select_surface":
                    if app.sensor_host_url and not app.runtime.store.snapshot().entity_poses:
                        app.get_snapshot(refresh=True)
                    self._send_json(
                        app.runtime.select_surface_target(
                            entity_id=str(body.get("entity_id") or "auto"),
                            point_index=int(body["point_index"]) if body.get("point_index") is not None else None,
                            target_xyz_m=body.get("target_xyz_m"),
                            reviewer_id=str(body.get("reviewer_id") or "operator"),
                            reason=str(body.get("reason") or "human_surface_selection"),
                        )
                    )
                    return

                self._send_json({"error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)
