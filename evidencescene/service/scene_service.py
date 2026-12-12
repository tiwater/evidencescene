"""Authoritative multi-scene Stateful Spatial State Service host.

Each managed scene owns ONE ``EvidenceSceneRuntime``, ONE ``SpatialRelationEvaluator``,
and ONE ``AffordanceAnalyzer`` backed by a single MVCC ``SceneStore`` (zero split-brain
shadow state). Exposes four orthogonal service planes — Write, Query, View, and Watch —
usable identically via zero-copy in-process ``LocalTransport`` or ``SceneHTTPServer``.
"""

from __future__ import annotations

from evidencescene.protocol.types import _BoundSceneId

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
import copy
from contextlib import contextmanager
import hashlib
import json
import threading
import time
from typing import Any

import numpy as np

from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.protocol.errors import (
    InvalidRequestError,
    RevisionConflict,
    SceneAlreadyExistsError,
    SceneCapacityError,
    SceneNotFoundError,
)
from evidencescene.protocol.types import (
    PROTOCOL_VERSION,
    ChangeEventBatch,
    ChangeRecord,
    SceneCursor,
    SceneInfo,
    json_sanitize,
)
from evidencescene.service._coercion import (
    ResolvedRobotContext,
    normalize_envelope,
    parse_optional_cursor,
    resolve_read_cursors,
    resolve_robot_context,
)
from evidencescene.service._query_dispatch import execute_query_action
from evidencescene.service._write_dispatch import execute_write_action
from evidencescene.spatial_relations import SpatialRelationEvaluator
from evidencescene.spatial_runtime import EvidenceSceneRuntime

_MAX_IDEMPOTENCY_ENTRIES = 512
_SERVICE_CAPABILITIES: tuple[str, ...] = (
    "mvcc_robot",
    "rgb_ray_plane_projection",
    "whole_arm_clearance",
    "bound_collision_witness_v1",
    "closed_typed_sdk",
    "shm_frames",
    "sse_watch",
)


class _InFlightTx:
    """Coordination slot deduplicating concurrent duplicate ``transaction_id`` writes."""

    __slots__ = ("digest", "epoch", "event", "receipt", "error")

    def __init__(self, digest: str, epoch: int) -> None:
        self.digest = digest
        self.epoch = epoch
        self.event = threading.Event()
        self.receipt: Any = None
        self.error: BaseException | None = None


class ManagedScene:
    """Single-owner authoritative bundle of runtime, relation evaluator, and affordance analyzer."""

    def __init__(self, runtime: EvidenceSceneRuntime, *, part_observer=None) -> None:
        self.runtime = runtime
        self.evaluator: SpatialRelationEvaluator = runtime.create_relation_evaluator()
        self.affordance: AffordanceAnalyzer = AffordanceAnalyzer(self.evaluator, part_observer=part_observer)
        self.created_at_ns: int = time.monotonic_ns()
        self.close_event = threading.Event()
        self._watcher_lock = threading.Lock()
        self._active_watchers: int = 0
        self._lifecycle = threading.Condition()
        self._writers = 0
        self._changing = False
        self._tx_lock = threading.Lock()
        self._tx_epoch: int = runtime.snapshot().cursor.epoch
        self._tx_receipts: OrderedDict[str, tuple[str, Any]] = OrderedDict()
        self._tx_inflight: dict[str, _InFlightTx] = {}

    @property
    def scene_id(self) -> str:
        return self.runtime.scene_id

    @property
    def active_watchers(self) -> int:
        with self._watcher_lock:
            return self._active_watchers

    @contextmanager
    def writing(self, epoch: int):
        with self._lifecycle:
            self._lifecycle.wait_for(lambda: not self._changing)
            cursor = self.runtime.snapshot().cursor
            if self.close_event.is_set() or cursor.epoch != epoch:
                raise RevisionConflict("Scene changed before write", cursor=cursor)
            self._writers += 1
        try:
            yield
        finally:
            with self._lifecycle:
                self._writers -= 1
                self._lifecycle.notify_all()

    @contextmanager
    def changing_epoch(self):
        # Drain active writers without serializing independent writes with each other.
        with self._lifecycle:
            self._lifecycle.wait_for(lambda: not self._changing)
            if self.close_event.is_set():
                raise SceneNotFoundError(f"Scene {self.scene_id!r} closed")
            self._changing = True
            try:
                self._lifecycle.wait_for(lambda: not self._writers)
                yield
            finally:
                self._changing = False
                self._lifecycle.notify_all()

    def inc_watchers(self) -> None:
        with self._watcher_lock:
            self._active_watchers += 1

    def dec_watchers(self) -> None:
        with self._watcher_lock:
            self._active_watchers = max(0, self._active_watchers - 1)

    def mark_closed(self) -> None:
        self.close_event.set()
        self.runtime.store.notify_waiters()

    def info(self) -> SceneInfo:
        snap = self.runtime.snapshot()
        return SceneInfo(
            scene_id=snap.cursor.scene_id,
            frame_id=snap.frame_id,
            cursor=snap.cursor,
            created_at_ns=self.created_at_ns,
            active_watchers=self.active_watchers,
            stats={
                "instance_routing": True,
                "rgbd_retention": self.runtime.rgbd_retention_stats(),
                "clearance_field_cache": self.runtime.clearance_field_cache_stats(),
                "concurrency": self.runtime.concurrency_stats(),
                "entity_count_3d": len(snap.entity_states_3d),
                "lifecycle_count": len(snap.entity_lifecycles),
                "track_count_4d": len(snap.entity_tracks_4d),
                "surface_count": len(snap.surfaces),
                "robot_count": len(snap.robot_specs),
            },
        )


class SceneService:
    """Stateful multi-scene Spatial State Service hosting Write, Query, View, and Watch planes."""

    def __init__(self, *, max_scenes: int = 32, part_observer=None) -> None:
        self._part_observer = part_observer
        if type(max_scenes) is not int or max_scenes <= 0:
            raise ValueError("max_scenes must be a positive integer")
        self._max_scenes = max_scenes
        self._lock = threading.RLock()
        self._scenes: dict[str, ManagedScene] = {}
        self._epoch_floor = 0
        self._shutdown_event = threading.Event()
        self._started_at_ns = time.monotonic_ns()

    @property
    def is_shutdown(self) -> bool:
        return self._shutdown_event.is_set()

    def health(self) -> dict[str, Any]:
        with self._lock:
            scene_ids = sorted(self._scenes.keys())
        return {
            "status": "ok" if not self._shutdown_event.is_set() else "shutting_down",
            "protocol_version": PROTOCOL_VERSION,
            "api_version": "v2",
            "capabilities": list(_SERVICE_CAPABILITIES),
            "scene_count": len(scene_ids),
            "scene_ids": scene_ids,
            "uptime_s": round((time.monotonic_ns() - self._started_at_ns) / 1e9, 3),
        }

    def list_scenes(self) -> list[dict[str, Any]]:
        with self._lock:
            scenes = list(self._scenes.values())
        return [sc.info().to_dict() for sc in scenes]

    def open_scene(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        opts = dict(payload or {})
        raw_id = opts.get("scene_id")
        scene_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else None
        if_exists = str(opts.get("if_exists", "attach")).strip().lower()
        if if_exists not in ("attach", "error"):
            raise InvalidRequestError("if_exists must be 'attach' or 'error'")

        with self._lock:
            if self._shutdown_event.is_set():
                raise InvalidRequestError("SceneService is shutting down")
            if scene_id is not None and scene_id in self._scenes:
                if if_exists == "error":
                    existing = self._scenes[scene_id]
                    raise SceneAlreadyExistsError(
                        f"Scene {scene_id!r} already exists",
                        cursor=existing.runtime.snapshot().cursor,
                    )
                return self._scenes[scene_id].info().to_dict()
            if len(self._scenes) >= self._max_scenes:
                raise SceneCapacityError(f"Active scene limit ({self._max_scenes}) reached")

            frame_id = str(opts.get("frame_id", "world"))
            rt_kwargs: dict[str, Any] = {"initial_epoch": self._epoch_floor}
            for key, caster in (
                ("voxel_size_m", float),
                ("max_points", int),
                ("planar_cell_size_m", float),
                ("max_retained_rgbd_revisions", int),
                ("max_retained_rgbd_bytes", int),
                ("max_retained_rgbd_window_ns", int),
                ("max_pinned_cursors", int),
            ):
                if opts.get(key) is not None:
                    rt_kwargs[key] = caster(opts[key])
            runtime = EvidenceSceneRuntime(frame_id=frame_id, scene_id=scene_id, **rt_kwargs)
            if opts.get("robot") is not None:
                runtime.upsert_robot(opts["robot"])
            managed = ManagedScene(runtime, part_observer=self._part_observer)
            self._scenes[managed.scene_id] = managed
            return managed.info().to_dict()

    def _get_scene(self, scene_id: str) -> ManagedScene:
        with self._lock:
            scene = self._scenes.get(str(scene_id))
        if scene is None or scene.close_event.is_set():
            raise SceneNotFoundError(f"Scene {scene_id!r} not found")
        if isinstance(scene_id, _BoundSceneId) and scene.created_at_ns != scene_id.created_at_ns:
            raise RevisionConflict("Scene instance has changed", cursor=scene.runtime.snapshot().cursor)
        return scene

    def get_runtime(self, scene_id: str) -> EvidenceSceneRuntime:
        """Return the underlying in-process ``EvidenceSceneRuntime`` for a managed scene."""
        return self._get_scene(scene_id).runtime

    def get_scene_info(self, scene_id: str) -> dict[str, Any]:
        return self._get_scene(scene_id).info().to_dict()

    def reset_scene(self, scene_id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        scene = self._get_scene(scene_id)
        with scene.changing_epoch():
            return self._reset_managed(scene, dict(payload or {}))

    def _reset_managed(self, scene: ManagedScene, opts: dict[str, Any]) -> dict[str, Any]:
        exp_cur = parse_optional_cursor(opts.get("expected_cursor"), default_scene_id=scene.scene_id)
        reason = str(opts.get("reason", "explicit_reset"))
        receipt = scene.runtime.reset(
            reason=reason,
            epoch_transform_4x4=opts.get("epoch_transform_4x4"),
            preserve_fixtures=opts.get("preserve_fixtures"),
            expected_cursor=exp_cur,
        )
        scene.evaluator.clear_local_caches()
        reset_cur = (
            SceneCursor.from_any(receipt["cursor"], default_scene_id=scene.scene_id)
            if isinstance(receipt, Mapping) and isinstance(receipt.get("cursor"), Mapping)
            else scene.runtime.snapshot().cursor
        )
        with scene._tx_lock:
            if scene._tx_epoch < reset_cur.epoch:
                scene._tx_epoch = reset_cur.epoch
                scene._tx_receipts.clear()
                scene._tx_inflight.clear()
        return normalize_envelope(receipt, reset_cur, default_status="reset")

    def close_scene(self, scene_id: str) -> dict[str, Any]:
        scene = self._get_scene(scene_id)
        with scene.changing_epoch():
            with self._lock:
                if self._scenes.get(scene_id) is not scene:
                    raise SceneNotFoundError(f"Scene {scene_id!r} closed")
                cur = scene.runtime.snapshot().cursor
                # One high-water mark avoids retaining unbounded per-name tombstones.
                self._epoch_floor = max(self._epoch_floor, cur.epoch + 1)
                del self._scenes[str(scene_id)]
                scene.mark_closed()
        return {"status": "closed", "scene_id": cur.scene_id, "cursor": cur.to_dict(), "protocol_version": PROTOCOL_VERSION}

    def shutdown(self) -> None:
        """Gracefully close all scenes and wake all blocked watch subscribers."""
        self._shutdown_event.set()
        with self._lock:
            scenes = list(self._scenes.values())
            self._scenes.clear()
        for scene in scenes:
            scene.mark_closed()

    def local_client(self) -> Any:
        """Create a zero-copy in-process ``SceneClient`` bound to this service."""
        from evidencescene.client.scene_client import SceneClient

        return SceneClient.in_process(self)

    # ------------------------------------------------------------------
    # Consistency, Robot Context, Envelope & Idempotency Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_optional_cursor(raw: Any, *, default_scene_id: str | None = None) -> SceneCursor | None:
        return parse_optional_cursor(raw, default_scene_id=default_scene_id)

    @staticmethod
    def _resolve_robot_context(
        scene: ManagedScene,
        at_cur: SceneCursor | None,
        *,
        robot_id: str = "default",
        effector_id: str = "default",
    ) -> ResolvedRobotContext:
        return resolve_robot_context(scene, at_cur, robot_id=robot_id, effector_id=effector_id)

    @staticmethod
    def _normalize_envelope(
        result: Any,
        fallback_cursor: SceneCursor,
        *,
        default_status: str = "ok",
    ) -> Any:
        return normalize_envelope(result, fallback_cursor, default_status=default_status)

    @staticmethod
    def _hash_array_into(h: Any, tag: str, arr: Any) -> None:
        if arr is None:
            h.update(f"|{tag}:none".encode("utf-8"))
            return
        np_arr = np.ascontiguousarray(arr)
        h.update(f"|{tag}:{np_arr.shape}:{np_arr.dtype.str}:".encode("utf-8"))
        h.update(memoryview(np_arr).cast("B"))

    @classmethod
    def _request_digest(
        cls,
        action: str,
        payload: Mapping[str, Any],
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> str:
        clean = {k: v for k, v in payload.items() if k != "transaction_id"}
        h = hashlib.sha256()
        h.update(action.encode("utf-8"))
        h.update(b"\0")
        h.update(json.dumps(json_sanitize(clean), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        if frames:
            for fr in frames:
                is_map = isinstance(fr, Mapping)
                get_f = (lambda k, d=None: fr.get(k, d)) if is_map else (lambda k, d=None: getattr(fr, k, d))
                meta = {
                    "camera_id": get_f("camera_id", ""),
                    "observation_id": get_f("observation_id"),
                    "sensor_clock_id": get_f("sensor_clock_id"),
                    "pose_source": get_f("pose_source"),
                    "camera_convention": get_f("camera_convention"),
                    "distortion_coeffs": get_f("distortion_coeffs"),
                    "already_rectified": get_f("already_rectified"),
                    "fovy_deg": get_f("fovy_deg"),
                    "aspect": get_f("aspect"),
                    "observation_ns": get_f("observation_ns"),
                    "mount": get_f("mount", ""),
                    "world_from_camera_4x4": get_f("world_from_camera_4x4"),
                    "camera_position_m": get_f("camera_position_m"),
                    "camera_quaternion_wxyz": get_f("camera_quaternion_wxyz"),
                    "intrinsics_3x3": get_f("intrinsics_3x3"),
                    "min_depth_m": get_f("min_depth_m"),
                    "max_depth_m": get_f("max_depth_m"),
                    "far_plane_is_free_space": get_f("far_plane_is_free_space"),
                }
                h.update(b"|frame:")
                h.update(json.dumps(json_sanitize(meta), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
                for owner, mask in sorted((get_f("robot_surface_masks") or {}).items()):
                    cls._hash_array_into(h, json.dumps(list(owner)), mask)
                cls._hash_array_into(h, "depth", get_f("depth_m"))
                cls._hash_array_into(h, "rgb", get_f("rgb_u8"))
                cls._hash_array_into(h, "valid", get_f("valid_mask"))
                cls._hash_array_into(h, "excl", get_f("exclude_mask"))
        if mask_hints:
            for mh in mask_hints:
                is_map = isinstance(mh, Mapping)
                get_m = (lambda k, d=None: mh.get(k, d)) if is_map else (lambda k, d=None: getattr(mh, k, d))
                m_meta = {
                    "camera_id": get_m("camera_id", ""),
                    "bbox_xyxy": get_m("bbox_xyxy"),
                    "hint_id": get_m("hint_id", ""),
                    "source_id": get_m("source_id", ""),
                    "entity_id_hint": get_m("entity_id_hint"),
                    "concept_label": get_m("concept_label"),
                    "mask_derivation": get_m("mask_derivation"),
                    "observed_instance_mask": get_m("observed_instance_mask", False),
                    "confidence": get_m("confidence", 1.0),
                }
                h.update(b"|mask:")
                h.update(json.dumps(json_sanitize(m_meta), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
                cls._hash_array_into(h, "mask_bool_hw", get_m("mask_bool_hw"))
        return h.hexdigest()

    def _run_idempotent(
        self,
        scene: ManagedScene,
        action: str,
        payload: Mapping[str, Any],
        fn: Any,
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any:
        tx_id_raw = payload.get("transaction_id")
        if tx_id_raw is None or not str(tx_id_raw).strip():
            return fn()
        tx_id = str(tx_id_raw).strip()
        digest = self._request_digest(action, payload, frames=frames, mask_hints=mask_hints)

        while True:
            cur_epoch = scene.runtime.snapshot().cursor.epoch
            wait_entry: _InFlightTx | None = None
            leader_entry: _InFlightTx | None = None
            with scene._tx_lock:
                if cur_epoch < scene._tx_epoch:
                    raise RevisionConflict("Scene reset during transaction registration", cursor=scene.runtime.snapshot().cursor)
                if scene._tx_epoch < cur_epoch:
                    scene._tx_epoch = cur_epoch
                    scene._tx_receipts.clear()
                    scene._tx_inflight.clear()
                existing = scene._tx_receipts.get(tx_id)
                if existing is not None:
                    prev_digest, prev_receipt = existing
                    if prev_digest != digest:
                        raise RevisionConflict(
                            f"transaction_id {tx_id!r} was already committed with different parameters",
                            cursor=scene.runtime.snapshot().cursor,
                        )
                    scene._tx_receipts.move_to_end(tx_id)
                    return copy.deepcopy(prev_receipt)
                inflight = scene._tx_inflight.get(tx_id)
                if inflight is not None:
                    if inflight.digest != digest:
                        raise RevisionConflict(
                            f"transaction_id {tx_id!r} is already in flight with different parameters",
                            cursor=scene.runtime.snapshot().cursor,
                        )
                    wait_entry = inflight
                else:
                    leader_entry = _InFlightTx(digest, cur_epoch)
                    scene._tx_inflight[tx_id] = leader_entry

            if wait_entry is not None:
                wait_entry.event.wait()
                if wait_entry.error is not None:
                    raise wait_entry.error
                return copy.deepcopy(wait_entry.receipt)

            assert leader_entry is not None
            try:
                receipt = fn()
            except BaseException as exc:
                with scene._tx_lock:
                    leader_entry.error = exc
                    if scene._tx_inflight.get(tx_id) is leader_entry:
                        scene._tx_inflight.pop(tx_id, None)
                    leader_entry.event.set()
                raise

            receipt_cur = receipt.get("cursor") if isinstance(receipt, Mapping) else None
            receipt_epoch = (
                int(receipt_cur["epoch"])
                if isinstance(receipt_cur, Mapping) and "epoch" in receipt_cur
                else cur_epoch
            )
            stored_copy = copy.deepcopy(receipt)
            with scene._tx_lock:
                new_epoch = scene.runtime.snapshot().cursor.epoch
                if scene._tx_epoch != new_epoch:
                    scene._tx_epoch = new_epoch
                    scene._tx_receipts.clear()
                    scene._tx_inflight.clear()
                if receipt_epoch == new_epoch:
                    scene._tx_receipts[tx_id] = (digest, stored_copy)
                    while len(scene._tx_receipts) > _MAX_IDEMPOTENCY_ENTRIES:
                        scene._tx_receipts.popitem(last=False)
                leader_entry.receipt = stored_copy
                if scene._tx_inflight.get(tx_id) is leader_entry:
                    scene._tx_inflight.pop(tx_id, None)
                leader_entry.event.set()
            return receipt

    # ------------------------------------------------------------------
    # Plane 1 & Plane 2: Closed Orthogonal Write / Query Dispatch
    # ------------------------------------------------------------------

    def dispatch_write(
        self,
        scene_id: str,
        action: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any:
        scene = self._get_scene(scene_id)
        p = dict(payload or {})
        epoch = scene.runtime.snapshot().cursor.epoch

        def commit():
            with scene.writing(epoch):
                return execute_write_action(scene, action, p, frames=frames, mask_hints=mask_hints)

        return self._run_idempotent(
            scene,
            action,
            p,
            commit,
            frames=frames,
            mask_hints=mask_hints,
        )

    def dispatch_query(
        self,
        scene_id: str,
        query_name: str,
        payload: Mapping[str, Any] | None = None,
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any:
        scene = self._get_scene(scene_id)
        p = dict(payload or {})
        return execute_query_action(scene, query_name, p, frames=frames, mask_hints=mask_hints)

    # ------------------------------------------------------------------
    # Plane 3: Human Viewer / Projection Dispatch
    # ------------------------------------------------------------------

    def dispatch_view(self, scene_id: str, view_name: str, payload: Mapping[str, Any] | None = None) -> Any:
        scene = self._get_scene(scene_id)
        p = dict(payload or {})
        rt = scene.runtime
        default_cur = rt.snapshot().cursor

        def _wrap_view(res: Any, cur_hint: SceneCursor | None = None) -> Any:
            return normalize_envelope(res, cur_hint or default_cur)

        if view_name == "snapshot":
            at_cur, exp_cur = resolve_read_cursors(scene, p)
            return _wrap_view(rt.snapshot_dict(cursor=at_cur, expected_cursor=exp_cur), at_cur)

        if view_name == "surfels":
            at_cur, exp_cur = resolve_read_cursors(scene, p)
            head_cur = rt.snapshot().cursor
            if at_cur is not None and at_cur != head_cur:
                raise InvalidRequestError(
                    "surfels view only supports the current HEAD revision",
                    cursor=head_cur,
                )
            return _wrap_view(rt.surfels_payload(expected_cursor=exp_cur))

        if view_name == "surface_target_view":
            at_cur, exp_cur = resolve_read_cursors(scene, p)
            res = rt.surface_target_view(
                str(p["entity_id"]), cursor=at_cur or exp_cur,
                include_voxel_components=bool(p.get("include_voxel_components", False)),
            )
            return _wrap_view(res, at_cur or exp_cur)

        if view_name == "views_metadata":
            at_cur, exp_cur = resolve_read_cursors(scene, p)
            return _wrap_view(rt.get_views_metadata(cursor=at_cur, expected_cursor=exp_cur), at_cur)

        if view_name == "project_active_entities":
            at_cur, exp_cur = resolve_read_cursors(scene, p)
            res = rt.project_active_entities(
                p["camera_obs_or_id"],
                include_affordances=bool(p.get("include_affordances", True)),
                query_points_xyz_m=p.get("query_points_xyz_m"),
                expected_cursor=exp_cur,
                cursor=at_cur,
                surface_tol_m=float(p.get("surface_tol_m", 0.025)),
                free_margin_m=float(p.get("free_margin_m", 0.018)),
                occluder_margin_m=float(p.get("occluder_margin_m", 0.015)),
                patch_radius_px=int(p.get("patch_radius_px", 2)),
            )
            return _wrap_view(res, at_cur)

        if view_name == "observe_roi":
            at_cur, exp_cur = resolve_read_cursors(scene, p)
            res = rt.observe_roi(
                str(p["camera_id"]),
                bbox_px=p.get("bbox_px"),
                zoom=float(p.get("zoom", 1.0)),
                include_rgb_crop=bool(p.get("include_rgb_crop", True)),
                reference_rgb_patch=p.get("reference_rgb_patch"),
                reference_lab=p.get("reference_lab"),
                read_symbols=bool(p.get("read_symbols", False)),
                max_keypoints=int(p.get("max_keypoints", 12)),
                at_cursor=at_cur,
                expected_cursor=exp_cur,
            )
            return _wrap_view(res, at_cur)

        raise InvalidRequestError(f"Unknown view endpoint: {view_name!r}")

    # ------------------------------------------------------------------
    # Plane 4: Reactive Watch / Subscription Plane
    # ------------------------------------------------------------------

    @staticmethod
    def _to_batch(raw: Mapping[str, Any]) -> ChangeEventBatch:
        return ChangeEventBatch(
            cursor=SceneCursor.from_any(raw["cursor"]),
            resnapshot_required=bool(raw.get("resnapshot_required", False)),
            changes=tuple(ChangeRecord.from_dict(c) for c in raw.get("changes", ())),
            dynamic_events=tuple(dict(ev) for ev in raw.get("dynamic_events", ())),
        )

    def changes_since(self, scene_id: str, cursor: SceneCursor | Mapping[str, Any]) -> ChangeEventBatch:
        scene = self._get_scene(scene_id)
        parsed = SceneCursor.from_any(cursor, default_scene_id=scene.scene_id)
        return self._to_batch(scene.runtime.changes_since(parsed))

    def wait_for_changes(
        self,
        scene_id: str,
        cursor: SceneCursor | Mapping[str, Any],
        *,
        timeout_s: float | None = 5.0,
        stop_event: Any = None,
    ) -> ChangeEventBatch:
        scene = self._get_scene(scene_id)
        parsed = SceneCursor.from_any(cursor, default_scene_id=scene.scene_id)

        class _CombinedStop:
            def __init__(self, a: threading.Event, b: threading.Event, c: Any) -> None:
                self._a = a
                self._b = b
                self._c = c

            def is_set(self) -> bool:
                return self._a.is_set() or self._b.is_set() or (self._c is not None and self._c.is_set())

        combined = _CombinedStop(self._shutdown_event, scene.close_event, stop_event)
        scene.inc_watchers()
        try:
            raw = scene.runtime.wait_for_changes(parsed, timeout=timeout_s, stop_event=combined)
            return self._to_batch(raw)
        finally:
            scene.dec_watchers()

    def watch(
        self,
        scene_id: str,
        from_cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float = 0.5,
        stop_event: Any = None,
    ) -> Iterator[ChangeEventBatch]:
        """Yield live committed change batches for ``scene_id`` until stopped, closed, or timed out."""
        scene = self._get_scene(scene_id)
        cursor = (
            SceneCursor.from_any(from_cursor, default_scene_id=scene.scene_id)
            if from_cursor is not None
            else scene.runtime.snapshot().cursor
        )
        deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None
        poll_s = max(0.02, float(poll_interval_s))

        while not self._shutdown_event.is_set() and not scene.close_event.is_set():
            if stop_event is not None and stop_event.is_set():
                break
            wait_s = poll_s
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                wait_s = min(wait_s, rem)
            try:
                batch = self.wait_for_changes(scene_id, cursor, timeout_s=wait_s, stop_event=stop_event)
            except SceneNotFoundError:
                break
            if batch.resnapshot_required or batch.changes or batch.cursor != cursor:
                cursor = batch.cursor
                yield batch
                if batch.resnapshot_required:
                    continue
            if deadline is not None and time.monotonic() >= deadline:
                break
