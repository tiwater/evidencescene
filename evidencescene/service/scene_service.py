"""Authoritative multi-scene Stateful Spatial State Service host.

Each managed scene owns ONE ``EvidenceSceneRuntime``, ONE ``SpatialRelationEvaluator``,
and ONE ``AffordanceAnalyzer`` backed by a single MVCC ``SceneStore`` (zero split-brain
shadow state). Exposes four orthogonal service planes — Write, Query, View, and Watch —
usable identically via zero-copy in-process ``LocalTransport`` or ``SceneHTTPServer``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
import hashlib
import json
import threading
import time
from typing import Any

import numpy as np

from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.contact_verification import ContactObservationInput
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.protocol.errors import (
    InvalidRequestError,
    RevisionConflict,
    SceneAlreadyExistsError,
    SceneCapacityError,
    SceneNotFoundError,
    SceneStateError,
)
from evidencescene.protocol.frame_wire import WireFrame, WireMaskHint
from evidencescene.protocol.requests import (
    DropSlotQueryParams,
    ReachCapabilitySpec,
    ReanchorRevoluteParams,
    ReceptacleStabilityParams,
    RegionMergeParams,
)
from evidencescene.protocol.types import (
    PROTOCOL_VERSION,
    ChangeEventBatch,
    ChangeRecord,
    SceneCursor,
    SceneInfo,
    json_sanitize,
)
from evidencescene.spatial_relations import (
    SpatialRelationEvaluator,
    SupportingObservation,
    WorkspaceRegion3D,
)
from evidencescene.spatial_runtime import EntityObservationHint, EvidenceSceneRuntime, PlaneHint
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D, OrientedBox3D, PrecisionFeature3D

_MAX_IDEMPOTENCY_ENTRIES = 512


def _coerce_frame(raw: Any) -> CalibratedRGBDFrame:
    if isinstance(raw, CalibratedRGBDFrame):
        return raw
    if isinstance(raw, WireFrame):
        if raw.world_from_camera_4x4 is not None:
            return CalibratedRGBDFrame(
                camera_id=raw.camera_id,
                rgb_u8=raw.rgb_u8,
                depth_m=raw.depth_m,
                intrinsics_3x3=raw.intrinsics_3x3,
                world_from_camera_4x4=raw.world_from_camera_4x4,
                distortion_coeffs=raw.distortion_coeffs,
                already_rectified=raw.already_rectified,
                camera_convention=raw.camera_convention,
                mount=raw.mount,
                valid_mask=raw.valid_mask,
                exclude_mask=raw.exclude_mask,
                fovy_deg=raw.fovy_deg,
                aspect=raw.aspect,
                pose_source=raw.pose_source,
                observation_id=raw.observation_id,
                sensor_clock_id=raw.sensor_clock_id,
                observation_ns=raw.observation_ns,
                min_depth_m=raw.min_depth_m,
                max_depth_m=raw.max_depth_m,
                far_plane_is_free_space=raw.far_plane_is_free_space,
            )
        return CalibratedRGBDFrame.from_pose_quat(
            camera_id=raw.camera_id,
            rgb_u8=raw.rgb_u8,
            depth_m=raw.depth_m,
            intrinsics_3x3=raw.intrinsics_3x3,
            camera_position_m=raw.camera_position_m,
            camera_quaternion_wxyz=raw.camera_quaternion_wxyz,
            distortion_coeffs=raw.distortion_coeffs,
            already_rectified=raw.already_rectified,
            camera_convention=raw.camera_convention,
            mount=raw.mount,
            valid_mask=raw.valid_mask,
            exclude_mask=raw.exclude_mask,
            pose_source=raw.pose_source,
            observation_id=raw.observation_id or "",
            sensor_clock_id=raw.sensor_clock_id or "evidencescene-clock",
            observation_ns=raw.observation_ns,
            min_depth_m=raw.min_depth_m,
            max_depth_m=raw.max_depth_m,
            far_plane_is_free_space=raw.far_plane_is_free_space,
        )
    if isinstance(raw, Mapping):
        rgb_arr = np.asarray(raw["rgb_u8"], dtype=np.uint8) if raw.get("rgb_u8") is not None else None
        if raw.get("depth_m") is not None:
            depth_arr = np.asarray(raw["depth_m"], dtype=np.float32)
        elif rgb_arr is not None:
            depth_arr = np.zeros(rgb_arr.shape[:2], dtype=np.float32)
        else:
            raise ValueError(f"Frame {raw.get('camera_id')!r} requires depth_m or rgb_u8")
        if raw.get("world_from_camera_4x4") is not None:
            return CalibratedRGBDFrame(
                camera_id=str(raw["camera_id"]),
                rgb_u8=rgb_arr,
                depth_m=depth_arr,
                intrinsics_3x3=np.asarray(raw["intrinsics_3x3"], dtype=np.float64).reshape(3, 3),
                world_from_camera_4x4=np.asarray(raw["world_from_camera_4x4"], dtype=np.float64).reshape(4, 4),
                distortion_coeffs=tuple(float(v) for v in raw.get("distortion_coeffs", ())),
                already_rectified=bool(raw.get("already_rectified", False)),
                camera_convention=str(raw.get("camera_convention", "opencv")),
                mount=str(raw.get("mount", "fixed_world")),
                valid_mask=np.asarray(raw["valid_mask"], dtype=np.bool_) if raw.get("valid_mask") is not None else None,
                exclude_mask=np.asarray(raw["exclude_mask"], dtype=np.bool_) if raw.get("exclude_mask") is not None else None,
                fovy_deg=float(raw.get("fovy_deg", 60.0)),
                aspect=float(raw.get("aspect", 1.7778)),
                pose_source=str(raw.get("pose_source", "calibrated_known")),
                observation_id=raw.get("observation_id"),
                sensor_clock_id=raw.get("sensor_clock_id"),
                observation_ns=int(raw["observation_ns"]) if raw.get("observation_ns") is not None else None,
                min_depth_m=float(raw.get("min_depth_m", 0.05)),
                max_depth_m=float(raw.get("max_depth_m", 5.0)),
                far_plane_is_free_space=bool(raw.get("far_plane_is_free_space", False)),
            )
    return CalibratedRGBDFrame.from_any(raw)


def _coerce_mask_hint(raw: Any) -> EntityMaskHint2D:
    if isinstance(raw, EntityMaskHint2D):
        return raw
    if isinstance(raw, WireMaskHint):
        return EntityMaskHint2D(
            camera_id=raw.camera_id,
            mask_bool_hw=raw.mask_bool_hw,
            bbox_xyxy=raw.bbox_xyxy,
            hint_id=raw.hint_id,
            source_id=raw.source_id,
            entity_id_hint=raw.entity_id_hint,
            confidence=raw.confidence,
        )
    if isinstance(raw, Mapping):
        bbox = raw.get("bbox_xyxy")
        mask = raw.get("mask_bool_hw")
        return EntityMaskHint2D(
            camera_id=str(raw["camera_id"]),
            mask_bool_hw=np.asarray(mask, dtype=np.bool_) if mask is not None else None,
            bbox_xyxy=tuple(float(v) for v in bbox) if bbox is not None else None,
            hint_id=str(raw.get("hint_id", "")),
            source_id=str(raw.get("source_id", "external_2d_detector")),
            entity_id_hint=raw.get("entity_id_hint"),
            confidence=float(raw.get("confidence", 1.0)),
        )
    raise InvalidRequestError(f"Unsupported mask_hint type: {type(raw).__name__}")


def _coerce_plane_hint(raw: Any) -> PlaneHint | None:
    if raw is None or isinstance(raw, PlaneHint):
        return raw
    if isinstance(raw, Mapping):
        normal = raw.get("normal", (0.0, 0.0, 1.0))
        height_z = raw.get("height_z_m")
        if height_z is not None:
            return PlaneHint(
                owner_id=str(raw.get("owner_id", "tabletop")),
                normal=(float(normal[0]), float(normal[1]), float(normal[2])),
                height_z_m=float(height_z),
                rmse_m=float(raw.get("rmse_m", 0.002)),
            )
        return PlaneHint(
            owner_id=str(raw.get("owner_id", "tabletop")),
            normal=(float(normal[0]), float(normal[1]), float(normal[2])),
            offset_m=float(raw.get("offset_m", 0.0)),
            rmse_m=float(raw.get("rmse_m", 0.002)),
        )
    raise InvalidRequestError(f"Unsupported plane_hint type: {type(raw).__name__}")


def _coerce_entity_hint(raw: Any) -> EntityObservationHint:
    if isinstance(raw, EntityObservationHint):
        return raw
    if isinstance(raw, Mapping):
        return EntityObservationHint(
            entity_id=str(raw["entity_id"]),
            scene_from_entity_4x4=np.asarray(raw["scene_from_entity_4x4"], dtype=np.float64).reshape(4, 4),
            shape_class=str(raw.get("shape_class", "box")),
            crop_radius_xy_m=float(raw.get("crop_radius_xy_m", 0.055)),
            crop_half_z_m=float(raw.get("crop_half_z_m", 0.065)),
            source_id=str(raw.get("source_id", "rgbd-multi-camera")),
        )
    raise InvalidRequestError(f"Unsupported entity_hint type: {type(raw).__name__}")


def _coerce_capsule(raw: Any) -> Capsule3D:
    if isinstance(raw, Capsule3D):
        return raw
    if isinstance(raw, Mapping):
        p0 = raw["p0_xyz_m"] if "p0_xyz_m" in raw else raw["p0_local_m"]
        p1 = raw["p1_xyz_m"] if "p1_xyz_m" in raw else raw["p1_local_m"]
        return Capsule3D(
            p0_local_m=(float(p0[0]), float(p0[1]), float(p0[2])),
            p1_local_m=(float(p1[0]), float(p1[1]), float(p1[2])),
            radius_m=float(raw["radius_m"]),
        )
    raise InvalidRequestError(f"Unsupported tool_capsule type: {type(raw).__name__}")


def _coerce_world_capsules(raw: Any) -> tuple[Capsule3D, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, (Capsule3D, Mapping)):
        return (_coerce_capsule(raw),)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(_coerce_capsule(item) for item in raw)
    raise InvalidRequestError(f"Unsupported robot_link_capsules_world type: {type(raw).__name__}")


def _coerce_obb(raw: Any) -> OrientedBox3D | None:
    if raw is None or isinstance(raw, OrientedBox3D):
        return raw
    if isinstance(raw, Mapping):
        c = raw["center_xyz_m"]
        e = raw["extents_xyz_m"]
        rot = raw.get("rotation_3x3", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        pa = raw.get("principal_axis_xyz", (0.0, 0.0, 1.0))
        return OrientedBox3D(
            center_xyz_m=(float(c[0]), float(c[1]), float(c[2])),
            extents_xyz_m=(float(e[0]), float(e[1]), float(e[2])),
            rotation_3x3=tuple(tuple(float(v) for v in row) for row in rot),
            principal_axis_xyz=(float(pa[0]), float(pa[1]), float(pa[2])),
            up_alignment_cos=float(raw.get("up_alignment_cos", 1.0)),
        )
    raise InvalidRequestError(f"Unsupported oriented_box type: {type(raw).__name__}")


def _coerce_precision_feature(raw: Any) -> PrecisionFeature3D | Mapping[str, Any]:
    if isinstance(raw, PrecisionFeature3D):
        return raw
    if isinstance(raw, Mapping) and all(
        k in raw for k in ("kind", "center_xyz_m", "axis_unit_xyz", "primary_size_m", "observability")
    ):
        c = raw["center_xyz_m"]
        ax = raw["axis_unit_xyz"]
        sec = raw.get("secondary_axis_xyz")
        cur_raw = raw.get("cursor")
        return PrecisionFeature3D(
            kind=str(raw["kind"]),
            center_xyz_m=(float(c[0]), float(c[1]), float(c[2])),
            axis_unit_xyz=(float(ax[0]), float(ax[1]), float(ax[2])),
            secondary_axis_xyz=(float(sec[0]), float(sec[1]), float(sec[2])) if sec is not None else None,
            primary_size_m=float(raw["primary_size_m"]),
            secondary_size_m=float(raw["secondary_size_m"]) if raw.get("secondary_size_m") is not None else None,
            fit_rmse_m=float(raw.get("fit_rmse_m", 0.0)),
            inlier_count=int(raw.get("inlier_count", 0)),
            observability=str(raw["observability"]),
            cursor=SceneCursor.from_any(cur_raw) if cur_raw is not None else None,
            metrics=dict(raw.get("metrics", {})),
        )
    if isinstance(raw, Mapping):
        return raw
    raise InvalidRequestError(f"Unsupported precision feature payload: {type(raw).__name__}")


def _coerce_workspace_region(raw: Any, fallback_cursor: SceneCursor) -> WorkspaceRegion3D:
    if isinstance(raw, WorkspaceRegion3D):
        return raw
    if isinstance(raw, Mapping):
        obs_raw = raw.get("source_observation")
        if isinstance(obs_raw, SupportingObservation):
            src_obs = obs_raw
        elif isinstance(obs_raw, Mapping):
            src_obs = SupportingObservation(
                camera_id=str(obs_raw.get("camera_id", "service")),
                observation_id=str(obs_raw.get("observation_id", "registered")),
                sensor_clock_id=str(obs_raw.get("sensor_clock_id", "service")),
                observation_ns=int(obs_raw["observation_ns"]) if obs_raw.get("observation_ns") is not None else None,
                publication_ns=int(obs_raw["publication_ns"]) if obs_raw.get("publication_ns") is not None else None,
                revision=int(obs_raw.get("revision", fallback_cursor.revision)),
                epoch=int(obs_raw.get("epoch", fallback_cursor.epoch)),
            )
        else:
            src_obs = SupportingObservation(
                camera_id="service",
                observation_id="registered",
                sensor_clock_id="service",
                observation_ns=None,
                publication_ns=None,
                revision=fallback_cursor.revision,
                epoch=fallback_cursor.epoch,
            )
        if "outer_bounds_xy_m" in raw:
            outer = raw["outer_bounds_xy_m"]
        elif "bounds_xy_m" in raw:
            outer = raw["bounds_xy_m"]
        elif "center_world_xyz_m" in raw and "half_extents_xy_m" in raw:
            c_w = raw["center_world_xyz_m"]
            h_xy = raw["half_extents_xy_m"]
            outer = (
                float(c_w[0]) - abs(float(h_xy[0])),
                float(c_w[0]) + abs(float(h_xy[0])),
                float(c_w[1]) - abs(float(h_xy[1])),
                float(c_w[1]) + abs(float(h_xy[1])),
            )
        else:
            raise InvalidRequestError("Workspace region requires outer_bounds_xy_m, bounds_xy_m, or (center_world_xyz_m + half_extents_xy_m)")
        inner = raw.get("interior_bounds_xy_m", outer)
        center = raw.get("center_xy_m", (0.5 * (float(outer[0]) + float(outer[1])), 0.5 * (float(outer[2]) + float(outer[3]))))
        c_z_fallback = float(raw["center_world_xyz_m"][2]) if "center_world_xyz_m" in raw else 0.0
        floor_z = float(raw.get("floor_z_m", c_z_fallback))
        return WorkspaceRegion3D(
            region_id=str(raw.get("region_id", raw.get("receptacle_id", "region"))),
            mode=str(raw.get("mode", "flat_surface")),
            support_plane_z_m=float(raw.get("support_plane_z_m", floor_z)),
            floor_z_m=floor_z,
            rim_z_m=float(raw.get("rim_z_m", floor_z)),
            outer_bounds_xy_m=(float(outer[0]), float(outer[1]), float(outer[2]), float(outer[3])),
            interior_bounds_xy_m=(float(inner[0]), float(inner[1]), float(inner[2]), float(inner[3])),
            center_xy_m=(float(center[0]), float(center[1])),
            source_observation=src_obs,
        )
    raise InvalidRequestError(f"Unsupported workspace region payload: {type(raw).__name__}")


def _coerce_contact(raw: Any) -> ContactObservationInput | Mapping[str, Any]:
    if isinstance(raw, (ContactObservationInput, Mapping)):
        return raw
    raise InvalidRequestError(f"Unsupported contact payload: {type(raw).__name__}")


def _serialize_bound_entity(bound: Any, cursor: SceneCursor) -> dict[str, Any]:
    if bound is None:
        return {"cursor": cursor.to_dict(), "bound": None}
    return {
        "cursor": cursor.to_dict(),
        "bound": {
            "entity_id": str(bound.entity_id),
            "camera_id": str(bound.camera_id),
            "calibration_id": str(bound.calibration_id),
            "pixel_uv": [int(bound.pixel_uv[0]), int(bound.pixel_uv[1])],
            "world_xyz_m": [float(v) for v in bound.world_xyz_m],
            "patch_radius": int(bound.patch_radius),
            "mean_lab": [float(v) for v in bound.mean_lab],
            "source_observation": json_sanitize(bound.source_observation),
        },
    }


class ManagedScene:
    """Single-owner authoritative bundle of runtime, relation evaluator, and affordance analyzer."""

    def __init__(self, runtime: EvidenceSceneRuntime) -> None:
        self.runtime = runtime
        self.evaluator: SpatialRelationEvaluator = runtime.create_relation_evaluator()
        self.affordance: AffordanceAnalyzer = AffordanceAnalyzer(self.evaluator)
        self.created_at_ns: int = time.monotonic_ns()
        self.close_event = threading.Event()
        self._watcher_lock = threading.Lock()
        self._active_watchers: int = 0
        self._tx_lock = threading.Lock()
        self._tx_epoch: int = runtime.snapshot().cursor.epoch
        self._tx_receipts: OrderedDict[str, tuple[str, Any]] = OrderedDict()

    @property
    def scene_id(self) -> str:
        return self.runtime.scene_id

    @property
    def active_watchers(self) -> int:
        with self._watcher_lock:
            return self._active_watchers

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
                "rgbd_retention": self.runtime.rgbd_retention_stats(),
                "clearance_field_cache": self.runtime.clearance_field_cache_stats(),
                "concurrency": self.runtime.concurrency_stats(),
                "entity_count_3d": len(snap.entity_states_3d),
                "lifecycle_count": len(snap.entity_lifecycles),
                "track_count_4d": len(snap.entity_tracks_4d),
                "surface_count": len(snap.surfaces),
            },
        )


class SceneService:
    """Stateful multi-scene Spatial State Service hosting Write, Query, View, and Watch planes."""

    def __init__(self, *, max_scenes: int = 32) -> None:
        if type(max_scenes) is not int or max_scenes <= 0:
            raise ValueError("max_scenes must be a positive integer")
        self._max_scenes = max_scenes
        self._lock = threading.RLock()
        self._scenes: dict[str, ManagedScene] = {}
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
            rt_kwargs: dict[str, Any] = {}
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
            managed = ManagedScene(runtime)
            self._scenes[managed.scene_id] = managed
            return managed.info().to_dict()

    def _get_scene(self, scene_id: str) -> ManagedScene:
        with self._lock:
            scene = self._scenes.get(str(scene_id))
        if scene is None or scene.close_event.is_set():
            raise SceneNotFoundError(f"Scene {scene_id!r} not found")
        return scene

    def get_runtime(self, scene_id: str) -> EvidenceSceneRuntime:
        """Return the underlying in-process ``EvidenceSceneRuntime`` for a managed scene."""
        return self._get_scene(scene_id).runtime

    def get_scene_info(self, scene_id: str) -> dict[str, Any]:
        return self._get_scene(scene_id).info().to_dict()

    def reset_scene(self, scene_id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        scene = self._get_scene(scene_id)
        opts = dict(payload or {})
        expected = opts.get("expected_cursor")
        if expected is not None:
            exp_cur = SceneCursor.from_any(expected)
            head = scene.runtime.snapshot().cursor
            if exp_cur != head:
                raise RevisionConflict("Scene changed before reset", cursor=head)
        reason = str(opts.get("reason", "explicit_reset"))
        receipt = scene.runtime.reset(
            reason=reason,
            epoch_transform_4x4=opts.get("epoch_transform_4x4"),
            preserve_fixtures=opts.get("preserve_fixtures"),
        )
        with scene._tx_lock:
            scene._tx_epoch = scene.runtime.snapshot().cursor.epoch
            scene._tx_receipts.clear()
        return json_sanitize(receipt)

    def close_scene(self, scene_id: str) -> dict[str, Any]:
        with self._lock:
            scene = self._scenes.pop(str(scene_id), None)
        if scene is None:
            raise SceneNotFoundError(f"Scene {scene_id!r} not found")
        cur = scene.runtime.snapshot().cursor
        scene.mark_closed()
        return {"status": "closed", "scene_id": cur.scene_id, "cursor": cur.to_dict()}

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
    # Consistency & Idempotency Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_optional_cursor(raw: Any, *, default_scene_id: str | None = None) -> SceneCursor | None:
        if raw is None:
            return None
        return SceneCursor.from_any(raw, default_scene_id=default_scene_id)

    def _resolve_read_cursors(
        self,
        scene: ManagedScene,
        payload: Mapping[str, Any],
    ) -> tuple[SceneCursor | None, SceneCursor | None]:
        at_cur = self._parse_optional_cursor(
            payload.get("at_cursor", payload.get("cursor")),
            default_scene_id=scene.scene_id,
        )
        exp_cur = self._parse_optional_cursor(
            payload.get("expected_cursor"),
            default_scene_id=scene.scene_id,
        )
        if at_cur is not None and exp_cur is not None and at_cur != exp_cur:
            raise InvalidRequestError(
                "at_cursor and expected_cursor cannot refer to different revisions",
                cursor=scene.runtime.snapshot().cursor,
            )
        head = scene.runtime.snapshot().cursor
        if exp_cur is not None and exp_cur != head:
            raise RevisionConflict(
                f"Expected cursor {exp_cur.to_dict()} does not match head {head.to_dict()}",
                cursor=head,
            )
        if at_cur is not None:
            # Verify retained snapshot availability immediately so every query fails closed consistently.
            scene.runtime.snapshot_at(at_cur)
        return at_cur, exp_cur

    @staticmethod
    def _request_digest(action: str, payload: Mapping[str, Any], frames: Sequence[Any] | None = None) -> str:
        clean = {k: v for k, v in payload.items() if k != "transaction_id"}
        h = hashlib.sha256()
        h.update(action.encode("utf-8"))
        h.update(b"\0")
        h.update(json.dumps(json_sanitize(clean), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        if frames:
            for fr in frames:
                cid = getattr(fr, "camera_id", None) or (fr.get("camera_id") if isinstance(fr, Mapping) else "")
                obs_ns = getattr(fr, "observation_ns", None) if not isinstance(fr, Mapping) else fr.get("observation_ns")
                h.update(f"|{cid}:{obs_ns}".encode("utf-8"))
        return h.hexdigest()

    def _run_idempotent(
        self,
        scene: ManagedScene,
        action: str,
        payload: Mapping[str, Any],
        fn: Any,
        *,
        frames: Sequence[Any] | None = None,
    ) -> Any:
        tx_id_raw = payload.get("transaction_id")
        if tx_id_raw is None or not str(tx_id_raw).strip():
            return fn()
        tx_id = str(tx_id_raw).strip()
        digest = self._request_digest(action, payload, frames=frames)
        cur_epoch = scene.runtime.snapshot().cursor.epoch
        with scene._tx_lock:
            if scene._tx_epoch != cur_epoch:
                scene._tx_epoch = cur_epoch
                scene._tx_receipts.clear()
            existing = scene._tx_receipts.get(tx_id)
            if existing is not None:
                prev_digest, prev_receipt = existing
                if prev_digest != digest:
                    raise RevisionConflict(
                        f"transaction_id {tx_id!r} was already committed with different parameters",
                        cursor=scene.runtime.snapshot().cursor,
                    )
                scene._tx_receipts.move_to_end(tx_id)
                return prev_receipt

        receipt = fn()
        with scene._tx_lock:
            new_epoch = scene.runtime.snapshot().cursor.epoch
            if scene._tx_epoch != new_epoch:
                scene._tx_epoch = new_epoch
                scene._tx_receipts.clear()
            scene._tx_receipts[tx_id] = (digest, receipt)
            while len(scene._tx_receipts) > _MAX_IDEMPOTENCY_ENTRIES:
                scene._tx_receipts.popitem(last=False)
        return receipt

    # ------------------------------------------------------------------
    # Plane 1: Write / Command Dispatch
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

        def _exec() -> Any:
            rt = scene.runtime
            ev = scene.evaluator
            aff = scene.affordance

            if action == "ingest_frames":
                raw_frames = frames if frames is not None else p.get("frames", ())
                coerced_frames = [_coerce_frame(f) for f in raw_frames]
                raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
                coerced_masks = [_coerce_mask_hint(m) for m in raw_masks]
                coerced_entity_hints = [_coerce_entity_hint(h) for h in p.get("entity_hints", ())]
                eff_poses = None
                if p.get("effector_poses_world") is not None:
                    eff_poses = {
                        str(k): np.asarray(v, dtype=np.float64)
                        for k, v in p["effector_poses_world"].items()
                    }
                roi = p.get("roi_bounds_m")
                roi_t = (
                    (
                        (float(roi[0][0]), float(roi[0][1])),
                        (float(roi[1][0]), float(roi[1][1])),
                        (float(roi[2][0]), float(roi[2][1])),
                    )
                    if roi is not None
                    else None
                )
                st_raw = p.get("station_xyyaw")
                station_t = (float(st_raw[0]), float(st_raw[1]), float(st_raw[2])) if st_raw is not None else None
                res = rt.ingest_frames(
                    coerced_frames,
                    clock_id=p.get("clock_id"),
                    observation_ns=int(p["observation_ns"]) if p.get("observation_ns") is not None else None,
                    evidence_source=str(p.get("evidence_source", "sensor")),
                    stride=int(p.get("stride", 3)),
                    roi_bounds_m=roi_t,
                    plane_hint=_coerce_plane_hint(p.get("plane_hint")),
                    entity_hints=coerced_entity_hints,
                    mask_hints=coerced_masks,
                    enable_entity_graph=bool(p.get("enable_entity_graph", True)),
                    enable_clearance_field=bool(p.get("enable_clearance_field", True)),
                    enable_tracking=bool(p.get("enable_tracking", False)),
                    effector_poses_world=eff_poses,
                    robot_link_capsules_world=_coerce_world_capsules(p.get("robot_link_capsules_world")),
                    detect_intruders=bool(p.get("detect_intruders", True)),
                    tracking_entity_ids=p.get("tracking_entity_ids"),
                    entity_graph_voxel_size_m=float(p.get("entity_graph_voxel_size_m", 0.008)),
                    entity_graph_min_points=int(p.get("entity_graph_min_points", 16)),
                    entity_graph_max_entities=int(p.get("entity_graph_max_entities", 32)),
                    entity_graph_mode=str(p.get("entity_graph_mode", "auto")),
                    observation_tag=p.get("observation_tag"),
                    station_xyyaw=station_t,
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                    drop_stale_observation=bool(p.get("drop_stale_observation", False)),
                    camera_fusion_policy=str(p.get("camera_fusion_policy", "auto")),
                    unmerge_crowded_clusters=p.get("unmerge_crowded_clusters", "auto"),
                    far_plane_is_free_space=(
                        bool(p["far_plane_is_free_space"]) if p.get("far_plane_is_free_space") is not None else None
                    ),
                    receptacle_residual_min_height_m=(
                        float(p["receptacle_residual_min_height_m"])
                        if p.get("receptacle_residual_min_height_m") is not None
                        else None
                    ),
                    anti_split_3d=p.get("anti_split_3d", "annotate"),
                )
                return json_sanitize(res)

            if action == "track_step":
                raw_frames = frames if frames is not None else p.get("frames", ())
                coerced_frames = [_coerce_frame(f) for f in raw_frames]
                eff_poses = None
                if p.get("effector_poses_world") is not None:
                    eff_poses = {
                        str(k): np.asarray(v, dtype=np.float64)
                        for k, v in p["effector_poses_world"].items()
                    }
                res = rt.track_step(
                    coerced_frames,
                    clock_id=p.get("clock_id"),
                    observation_ns=int(p["observation_ns"]) if p.get("observation_ns") is not None else None,
                    entity_ids=p.get("entity_ids"),
                    effector_poses_world=eff_poses,
                    robot_link_capsules_world=_coerce_world_capsules(p.get("robot_link_capsules_world")),
                    detect_intruders=bool(p.get("detect_intruders", True)),
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                    cursor=self._parse_optional_cursor(p.get("cursor")),
                )
                return json_sanitize(res)

            if action == "track_step_fast":
                raw_frames = frames if frames is not None else p.get("frames", ())
                coerced_frames = [_coerce_frame(f) for f in raw_frames]
                eff_poses = None
                if p.get("effector_poses_world") is not None:
                    eff_poses = {
                        str(k): np.asarray(v, dtype=np.float64)
                        for k, v in p["effector_poses_world"].items()
                    }
                res = rt.track_step_fast(
                    coerced_frames,
                    clock_id=p.get("clock_id"),
                    observation_ns=int(p["observation_ns"]) if p.get("observation_ns") is not None else None,
                    entity_ids=p.get("entity_ids"),
                    effector_poses_world=eff_poses,
                    robot_link_capsules_world=_coerce_world_capsules(p.get("robot_link_capsules_world")),
                    roi_radius_m=float(p.get("roi_radius_m", 0.18)),
                    stride=int(p.get("stride", 4)),
                    retain_frames=bool(p.get("retain_frames", False)),
                    detect_intruders=bool(p.get("detect_intruders", False)),
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                    cursor=self._parse_optional_cursor(p.get("cursor")),
                )
                return json_sanitize(res)

            if action == "select_surface_target":
                res = rt.select_surface_target(
                    entity_id=str(p["entity_id"]),
                    point_index=int(p["point_index"]) if p.get("point_index") is not None else None,
                    target_xyz_m=p.get("target_xyz_m"),
                    reviewer_id=str(p.get("reviewer_id", "operator")),
                    reason=str(p.get("reason", "operator_selection")),
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                )
                return json_sanitize(res)

            if action == "bind_entity":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                uv = p["pixel_uv"]
                st_raw = p.get("station_xyyaw")
                station_t = (float(st_raw[0]), float(st_raw[1]), float(st_raw[2])) if st_raw is not None else None
                bound = ev.bind_entity(
                    str(p["entity_id"]),
                    str(p["camera_id"]),
                    (int(uv[0]), int(uv[1])),
                    cursor=at_cur,
                    station_xyyaw=station_t,
                )
                return _serialize_bound_entity(bound, rt.snapshot().cursor)

            if action == "register_region":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                region = _coerce_workspace_region(p["region"], at_cur or rt.snapshot().cursor)
                receptacle = ev.register_region(
                    region,
                    mode=p.get("mode"),
                    wall_peel_m=float(p["wall_peel_m"]) if p.get("wall_peel_m") is not None else None,
                    cursor=at_cur,
                )
                return {
                    "cursor": rt.snapshot().cursor.to_dict(),
                    "region_id": region.region_id,
                    "receptacle_id": receptacle.receptacle_id,
                    "receptacle": json_sanitize(receptacle),
                }

            if action == "register_receptacle":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
                receptacle = ev.register_receptacle(
                    str(p["receptacle_id"]),
                    mode=str(p.get("mode", "container")),
                    bounds_xy_m=p.get("bounds_xy_m"),
                    center_world_xyz_m=p.get("center_world_xyz_m"),
                    half_extents_xy_m=p.get("half_extents_xy_m"),
                    floor_z_m=float(p["floor_z_m"]) if p.get("floor_z_m") is not None else None,
                    rim_z_m=float(p["rim_z_m"]) if p.get("rim_z_m") is not None else None,
                    support_plane_z_m=float(p["support_plane_z_m"]) if p.get("support_plane_z_m") is not None else None,
                    entity_id=p.get("entity_id"),
                    seed_world_xyz_m=p.get("seed_world_xyz_m"),
                    wall_peel_m=float(p["wall_peel_m"]) if p.get("wall_peel_m") is not None else None,
                    cursor=at_cur,
                    mask_bool_hw=p.get("mask_bool_hw"),
                    camera_id=p.get("camera_id"),
                    mask_hints=raw_masks,
                    polygon_xy_m=p.get("polygon_xy_m"),
                    union_with_bounds=bool(p.get("union_with_bounds", False)),
                    expand_footprint=bool(p.get("expand_footprint", False)),
                )
                return {
                    "cursor": rt.snapshot().cursor.to_dict(),
                    "receptacle_id": receptacle.receptacle_id,
                    "region_id": receptacle.receptacle_id,
                    "receptacle": json_sanitize(receptacle),
                }

            if action == "merge_region_observation":
                raw_frames = frames if frames is not None else p.get("frames", ())
                coerced_frames = [_coerce_frame(f) for f in raw_frames]
                raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
                coerced_masks = [_coerce_mask_hint(m) for m in raw_masks]
                spec = RegionMergeParams.from_payload(p)
                res = rt.merge_region_observation(
                    spec.region_id,
                    coerced_frames,
                    evaluator=ev,
                    robot_link_capsules_world=_coerce_world_capsules(p.get("robot_link_capsules_world")),
                    replace=spec.replace,
                    max_age_revisions=spec.max_age_revisions,
                    mask_hints=coerced_masks,
                    update_entity_graph=spec.update_entity_graph,
                    update_clearance_field=spec.update_clearance_field,
                    unmerge_crowded_clusters=spec.unmerge_crowded_clusters,
                    plane_z_m=spec.plane_z_m,
                    dedup_radius_m=spec.dedup_radius_m,
                    clock_id=spec.clock_id,
                    observation_ns=spec.observation_ns,
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                )
                return json_sanitize(res)

            if action == "clear_region_observation":
                res = rt.clear_region_observation(
                    str(p["region_id"]),
                    evaluator=ev,
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                )
                return json_sanitize(res)

            if action == "publish_entity_lifecycle":
                res = rt.publish_entity_lifecycle(
                    str(p["entity_id"]),
                    p.get("world_xyz_m"),
                    state=str(p.get("state", "in_fov_verified")),
                    station_xyyaw=p.get("station_xyyaw"),
                    fov_status=str(p.get("fov_status", "in_fov")),
                    observing_camera_id=p.get("observing_camera_id"),
                    effector_id=p.get("effector_id"),
                    reason=str(p.get("reason", "runtime_lifecycle_update")),
                    metrics=p.get("metrics"),
                    cause=str(p.get("cause", "observation")),
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                )
                return json_sanitize(res)

            if action == "mark_entity_held":
                eff_pose_raw = p.get("effector_pose_se3")
                eff_pose = np.asarray(eff_pose_raw, dtype=np.float64) if eff_pose_raw is not None else None
                res = rt.mark_entity_held(
                    str(p["entity_id"]),
                    effector_id=str(p.get("effector_id", "default_effector")),
                    effector_pose_se3=eff_pose,
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                    cursor=self._parse_optional_cursor(p.get("cursor")),
                )
                return {
                    "cursor": rt.snapshot().cursor.to_dict(),
                    "lifecycle": json_sanitize(res),
                }

            if action == "mark_entity_released":
                res = rt.mark_entity_released(
                    str(p["entity_id"]),
                    release_xyz_m=p.get("release_xyz_m"),
                    settling=bool(p.get("settling", True)),
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                    cursor=self._parse_optional_cursor(p.get("cursor")),
                )
                return {
                    "cursor": rt.snapshot().cursor.to_dict(),
                    "lifecycle": json_sanitize(res),
                }

            if action == "pin_cursor":
                res = rt.pin_cursor(p["cursor"], label=p.get("label"))
                return json_sanitize(res)

            if action == "unpin_cursor":
                res = rt.unpin_cursor(p["cursor"])
                return json_sanitize(res)

            if action == "mark_entity_relocated":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                uv_raw = p.get("pixel_uv")
                uv_t = (int(uv_raw[0]), int(uv_raw[1])) if uv_raw is not None else None
                st_raw = p.get("station_xyyaw")
                station_t = (float(st_raw[0]), float(st_raw[1]), float(st_raw[2])) if st_raw is not None else None
                rec = ev.mark_entity_relocated(
                    str(p["entity_id"]),
                    p.get("world_xyz_m"),
                    camera_id=p.get("camera_id"),
                    pixel_uv=uv_t,
                    cursor=at_cur,
                    station_xyyaw=station_t,
                    verify=bool(p.get("verify", True)),
                    surface_tol_m=float(p.get("surface_tol_m", 0.025)),
                    occlude_margin_m=float(p.get("occlude_margin_m", 0.015)),
                    min_appearance_similarity=float(p.get("min_appearance_similarity", 0.35)),
                    region_id=p.get("region_id"),
                    before_cursor=self._parse_optional_cursor(p.get("before_cursor")),
                    whole_cavity_verify=bool(p.get("whole_cavity_verify", False)),
                    min_added_volume_cm3=float(p.get("min_added_volume_cm3", 3.0)),
                    robot_link_capsules_world=_coerce_world_capsules(p.get("robot_link_capsules_world")),
                )
                return {
                    "cursor": rt.snapshot().cursor.to_dict(),
                    "lifecycle": json_sanitize(rec),
                }

            if action == "register_affordance_anchor":
                res = rt.register_affordance_anchor(
                    str(p["anchor_id"]),
                    p["world_xyz_m"],
                    entity_id=p.get("entity_id"),
                    kind=str(p.get("kind", "affordance")),
                    metadata=p.get("metadata"),
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                )
                return json_sanitize(res)

            if action == "clear_affordance_anchors":
                res = rt.clear_affordance_anchors(
                    entity_id=p.get("entity_id"),
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                )
                return json_sanitize(res)

            if action == "register_affordance_prior":
                spec_raw = p["spec"]
                if isinstance(spec_raw, Mapping):
                    spec = aff.register_prior_from_dict(spec_raw)
                else:
                    aff.register_prior(spec_raw)
                    spec = spec_raw
                return {"cursor": rt.snapshot().cursor.to_dict(), "spec_id": str(spec.spec_id)}

            if action == "register_prismatic_fixture":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                uv = p["front_face_pixel_uv"]
                pn = p["pull_normal_xy"]
                res = aff.register_prismatic_fixture(
                    str(p["fixture_id"]),
                    camera_id=str(p["camera_id"]),
                    front_face_pixel_uv=(int(uv[0]), int(uv[1])),
                    pull_normal_xy=(float(pn[0]), float(pn[1])),
                    baseline_state=str(p.get("baseline_state", "closed")),
                    cursor=at_cur,
                )
                return {"cursor": rt.snapshot().cursor.to_dict(), "registered": bool(res)}

            if action == "register_revolute_fixture":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                uv = p["panel_pixel_uv"]
                hinge = p["hinge_xyz_m"]
                res = aff.register_revolute_fixture(
                    str(p["fixture_id"]),
                    camera_id=str(p["camera_id"]),
                    panel_pixel_uv=(int(uv[0]), int(uv[1])),
                    hinge_xyz_m=(float(hinge[0]), float(hinge[1]), float(hinge[2])),
                    hinge_axis=str(p.get("hinge_axis", "z")),
                    baseline_state=str(p.get("baseline_state", "closed")),
                    cursor=at_cur,
                )
                return {"cursor": rt.snapshot().cursor.to_dict(), "registered": bool(res)}

            if action == "reanchor_revolute_fixture":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                spec = ReanchorRevoluteParams.from_payload(p)
                res = aff.reanchor_revolute_fixture(
                    spec.fixture_id,
                    hinge_xyz_m=spec.hinge_xyz_m,
                    camera_id=spec.camera_id,
                    panel_pixel_uv=spec.panel_pixel_uv,
                    panel_xyz_m=spec.panel_xyz_m,
                    closed_panel_normal_xyz=spec.closed_panel_normal_xyz,
                    hinge_axis=spec.hinge_axis,
                    baseline_state=spec.baseline_state,
                    preserve_baseline_state=spec.preserve_baseline_state,
                    cursor=at_cur,
                )
                return res

            raise InvalidRequestError(f"Unknown write action: {action!r}")

        return self._run_idempotent(scene, action, p, _exec, frames=frames)

    # ------------------------------------------------------------------
    # Plane 2: Read-Only, Cursor-Pinned Query Dispatch
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_query_envelope(result: Any, fallback_cursor: SceneCursor) -> Any:
        """Ensure every query verdict dict carries canonical top-level cursor, decision, reason & contract_version."""
        clean = json_sanitize(result)
        if not isinstance(clean, dict):
            return clean
        out = dict(clean)
        if out.get("cursor") is None:
            for alt_key in ("scene_cursor", "after_cursor"):
                cand = out.get(alt_key)
                if isinstance(cand, Mapping) and all(k in cand for k in ("scene_id", "epoch", "revision")):
                    out["cursor"] = dict(cand)
                    break
            else:
                out["cursor"] = fallback_cursor.to_dict()
        if "decision" not in out:
            if "verdict" in out:
                out["decision"] = out["verdict"]
            elif "state" in out:
                out["decision"] = out["state"]
            elif "status" in out:
                out["decision"] = out["status"]
            elif "observability_status" in out and "method" in out:
                out["decision"] = "abstained" if out["method"] == "abstained" else "aligned"
            elif "observability" in out:
                out["decision"] = out["observability"]
        if "reason" not in out:
            out["reason"] = str(out.get("detail") or "ok")
        out.setdefault("contract_version", PROTOCOL_VERSION)
        out["protocol_version"] = PROTOCOL_VERSION
        return out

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
        rt = scene.runtime
        ev = scene.evaluator
        aff = scene.affordance
        default_cur = rt.snapshot().cursor

        def _wrap(res: Any, cur_hint: SceneCursor | None = None) -> Any:
            return self._normalize_query_envelope(res, cur_hint or default_cur)

        if query_name == "snapshot":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            return _wrap(rt.snapshot_dict(cursor=at_cur, expected_cursor=exp_cur), at_cur)

        if query_name == "pinned_cursors":
            return _wrap({"pinned_cursors": rt.pinned_cursors()}, default_cur)

        if query_name == "entity_states":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            return _wrap(
                rt.get_entity_states(
                    entity_id=p.get("entity_id"),
                    cursor=at_cur,
                    expected_cursor=exp_cur,
                    include_projected_bboxes=bool(p.get("include_projected_bboxes", True)),
                ),
                at_cur,
            )

        if query_name == "entity_lifecycles":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            return _wrap(
                rt.get_entity_lifecycles(
                    entity_id=p.get("entity_id"),
                    states=p.get("states"),
                    cursor=at_cur,
                    expected_cursor=exp_cur,
                ),
                at_cur,
            )

        if query_name == "entity_track":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.get_entity_track(str(p["entity_id"]), expected_cursor=exp_cur, cursor=at_cur)
            return _wrap({"cursor": (at_cur or rt.snapshot().cursor).to_dict(), "track": res}, at_cur)

        if query_name == "align_vo_frame":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            raw_frames = frames if frames is not None else p.get("frames")
            if raw_frames:
                fr = _coerce_frame(raw_frames[0])
            elif p.get("frame") is not None:
                fr = _coerce_frame(p["frame"])
            else:
                raise InvalidRequestError("align_vo_frame requires a calibrated RGB-D frame")
            res = rt.align_vo_frame(
                fr,
                dynamic_entities=p.get("dynamic_entities"),
                expected_cursor=exp_cur,
                cursor=at_cur,
            )
            return _wrap(res, at_cur or rt.snapshot().cursor)

        if query_name == "scene_delta":
            res = rt.compute_scene_delta(
                p["before_cursor"],
                p.get("after_cursor"),
                entity_ids=p.get("entity_ids"),
                translation_threshold_m=float(p.get("translation_threshold_m", 0.012)),
                rotation_threshold_deg=float(p.get("rotation_threshold_deg", 8.0)),
                lift_threshold_m=float(p.get("lift_threshold_m", 0.015)),
            )
            return _wrap(res)

        if query_name == "local_roi_change":
            res = rt.assess_local_roi_change(
                p["roi_center_xyz_m"],
                float(p["radius_m"]),
                before_cursor=p.get("before_cursor"),
                after_cursor=p.get("after_cursor"),
                camera_ids=p.get("camera_ids"),
                depth_change_threshold_m=float(p.get("depth_change_threshold_m", 0.008)),
                appearance_change_threshold=float(p.get("appearance_change_threshold", 8.0)),
                normal_change_threshold_deg=float(p.get("normal_change_threshold_deg", 18.0)),
                min_visible_pixels=int(p.get("min_visible_pixels", 12)),
                occluder_margin_m=float(p.get("occluder_margin_m", 0.015)),
            )
            return _wrap(res)

        if query_name == "swept_clearance":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            raw_cap = p["tool_capsule"]
            if isinstance(raw_cap, (list, tuple)) and raw_cap and isinstance(raw_cap[0], (Mapping, Capsule3D)):
                cap: Any = [_coerce_capsule(c) for c in raw_cap]
            else:
                cap = _coerce_capsule(raw_cap)
            raw_held = p.get("held_obb")
            coerced_held: Any = raw_held if isinstance(raw_held, str) else _coerce_obb(raw_held)
            ex_sup = p.get("exclude_support_plane_m")
            sup_z = p.get("support_plane_z_m")
            res = rt.check_swept_clearance(
                p["waypoints"],
                cap,
                held_obb=coerced_held,
                expected_cursor=exp_cur,
                cursor=at_cur,
                step_m=float(p.get("step_m", 0.010)),
                safety_margin_m=float(p.get("safety_margin_m", 0.008)),
                exclude_entity_ids=tuple(p.get("exclude_entity_ids", ())),
                held_entity_ids=tuple(p.get("held_entity_ids", ())),
                held_exclusion_radius_m=(
                    float(p["held_exclusion_radius_m"]) if p.get("held_exclusion_radius_m") is not None else None
                ),
                exclude_initial_held_volume=bool(p.get("exclude_initial_held_volume", True)),
                exclude_initial_tool_volume=bool(p.get("exclude_initial_tool_volume", False)),
                held_obb_frame=str(p.get("held_obb_frame", "tool")),
                auto_exclude_held_lifecycle=bool(p.get("auto_exclude_held_lifecycle", True)),
                unknown_policy=str(p.get("unknown_policy", "conservative")),
                min_observed_free_ratio=float(p.get("min_observed_free_ratio", 0.85)),
                ray_free_margin_m=float(p.get("ray_free_margin_m", 0.012)),
                exclude_support_plane_m=float(ex_sup) if ex_sup is not None else None,
                support_plane_z_m=float(sup_z) if sup_z is not None else None,
                robot_link_capsules_world=_coerce_world_capsules(p.get("robot_link_capsules_world")),
                use_merged_region_memory=bool(p.get("use_merged_region_memory", True)),
                exclude_goal_radius_m=float(p.get("exclude_goal_radius_m", 0.0)),
                exclude_target_xyz_m=p.get("exclude_target_xyz_m"),
            )
            return _wrap(res, at_cur)

        if query_name == "tool_tip_clearance":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            raw_span = p.get("jaw_span_m")
            res = rt.verify_tool_tip_clearance(
                p["tool_center_xyz_m"],
                cursor=at_cur,
                expected_cursor=exp_cur,
                camera_ids=p.get("camera_ids"),
                patch_radius_px=int(p.get("patch_radius_px", 2)),
                surface_tol_m=float(p.get("surface_tol_m", 0.015)),
                free_gap_threshold_m=float(p.get("free_gap_threshold_m", 0.015)),
                occluder_tol_m=float(p.get("occluder_tol_m", 0.015)),
                min_valid_fraction=float(p.get("min_valid_fraction", 0.35)),
                prefer_camera_roles=tuple(p.get("prefer_camera_roles", ("wrist", "eye_in_hand"))),
                foreground_occupancy_mode=str(p.get("foreground_occupancy_mode", "center_median")),
                jaw_span_m=float(raw_span) if raw_span is not None else None,
                jaw_axis_world=p.get("jaw_axis_world"),
                min_foreground_pixels=int(p.get("min_foreground_pixels", 3)),
            )
            return _wrap(res, at_cur)

        if query_name == "lift_evacuation":
            res = rt.verify_lift_evacuation(
                p["reference_point_xyz_m"],
                before_cursor=p.get("before_cursor"),
                after_cursor=p.get("after_cursor"),
                camera_ids=p.get("camera_ids"),
                fixed_camera_roles=tuple(p.get("fixed_camera_roles", ("head", "overhead", "fixed_world", "side", "third_person"))),
                wrist_camera_id=p.get("wrist_camera_id"),
                tool_center_after_xyz_m=p.get("tool_center_after_xyz_m"),
                patch_radius_px=int(p.get("patch_radius_px", 2)),
                evacuation_threshold_m=float(p.get("evacuation_threshold_m", 0.018)),
                stay_tolerance_m=float(p.get("stay_tolerance_m", 0.012)),
                occlusion_threshold_m=float(p.get("occlusion_threshold_m", 0.015)),
                min_valid_fraction=float(p.get("min_valid_fraction", 0.35)),
            )
            return _wrap(res)

        if query_name == "bimodal_foreground":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.extract_bimodal_foreground(
                p["roi_center_xyz_m"],
                float(p["radius_m"]),
                expected_cursor=exp_cur,
                cursor=at_cur,
                camera_ids=p.get("camera_ids"),
                min_separation_m=float(p.get("min_separation_m", 0.004)),
                min_foreground_pixels=int(p.get("min_foreground_pixels", 12)),
                occluder_margin_m=float(p.get("occluder_margin_m", 0.015)),
            )
            return _wrap(res, at_cur)

        if query_name == "precision_feature":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.measure_precision_feature(
                p["roi_center_xyz_m"],
                float(p["radius_m"]),
                expected_kind=p.get("expected_kind"),
                expected_cursor=exp_cur,
                cursor=at_cur,
                camera_ids=p.get("camera_ids"),
                min_separation_m=float(p.get("min_separation_m", 0.004)),
            )
            return _wrap(res, at_cur) if res is not None else None

        if query_name == "mating_alignment":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            male = _coerce_precision_feature(p["male_pose_or_feature"])
            female_raw = p["female_feature_or_roi"]
            if isinstance(female_raw, (list, tuple)) and len(female_raw) == 2:
                female: Any = (female_raw[0], float(female_raw[1]))
            elif (
                isinstance(female_raw, Mapping)
                and "kind" not in female_raw
                and "radius_m" in female_raw
                and ("roi_center_xyz_m" in female_raw or "center_xyz_m" in female_raw)
            ):
                ctr_raw = female_raw.get("roi_center_xyz_m", female_raw.get("center_xyz_m"))
                female = (ctr_raw, float(female_raw["radius_m"]))
            else:
                female = _coerce_precision_feature(female_raw)
            contact = _coerce_contact(p["contact_receipt"]) if p.get("contact_receipt") is not None else None
            res = rt.assess_mating_alignment(
                male,
                female,
                expected_cursor=exp_cur,
                cursor=at_cur,
                max_radial_error_m=float(p.get("max_radial_error_m", 0.003)),
                max_tilt_deg=float(p.get("max_tilt_deg", 4.0)),
                target_insertion_depth_m=(
                    float(p["target_insertion_depth_m"]) if p.get("target_insertion_depth_m") is not None else None
                ),
                depth_tolerance_m=float(p.get("depth_tolerance_m", 0.0025)),
                contact_receipt=contact,
                female_expected_kind=p.get("female_expected_kind") or "bore_hole",
                occluder_margin_m=float(p.get("occluder_margin_m", 0.015)),
                stationary_anchor_shift_tol_m=float(p.get("stationary_anchor_shift_tol_m", 0.008)),
            )
            return _wrap(res, at_cur)

        if query_name == "verify_contact":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.verify_contact(
                _coerce_contact(p["contact"]),
                surface_tol_m=float(p.get("surface_tol_m", 0.022)),
                free_margin_m=float(p.get("free_margin_m", 0.028)),
                expected_cursor=exp_cur,
                cursor=at_cur,
            )
            return _wrap(res, at_cur)

        # Evaluator & Affordance queries backed by the SAME SceneStore
        if query_name == "surface_continuity":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = ev.assess_surface_continuity(
                str(p["entity_id"]),
                cursor=at_cur,
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
            )
            return _wrap(res, at_cur)

        if query_name == "entity_separation":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = ev.assess_entity_separation(
                str(p["entity_id"]),
                reference_id=str(p.get("reference_id", "gripper")),
                reference_pose_xyz_m=p.get("reference_pose_xyz_m"),
                region_id=p.get("region_id"),
                cursor=at_cur,
                compare_against_cursor=self._parse_optional_cursor(p.get("compare_against_cursor")),
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                supersedes_revision=p.get("supersedes_revision"),
            )
            return _wrap(res, at_cur)

        if query_name == "grasp_retention":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = ev.assess_grasp_retention(
                str(p["entity_id"]),
                reference_id=str(p.get("reference_id", "gripper")),
                reference_pose_xyz_m=p.get("reference_pose_xyz_m"),
                region_id=p.get("region_id"),
                cursor=at_cur,
                compare_against_cursor=self._parse_optional_cursor(p.get("compare_against_cursor")),
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
            )
            return _wrap(res, at_cur)

        if query_name == "region_containment":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = ev.assess_region_containment(
                str(p["entity_id"]),
                region_id=str(p["region_id"]),
                cursor=at_cur,
                compare_against_cursor=self._parse_optional_cursor(p.get("compare_against_cursor")),
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                require_post_baseline=bool(p.get("require_post_baseline", False)),
                supersedes_revision=p.get("supersedes_revision"),
            )
            return _wrap(res, at_cur)

        def _eff_robot_capsules() -> Any:
            raw_rc = p.get("robot_link_capsules_world")
            if raw_rc is not None:
                return _coerce_world_capsules(raw_rc)
            return rt._last_robot_link_capsules_world or None

        if query_name == "propose_drop_slots":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            cf, cf_ver = rt.resolve_clearance_field_for_cursor(at_cur)
            spec = DropSlotQueryParams.from_payload(p)
            res = ev.propose_drop_slots(
                spec.region_id,
                item_footprint_xy_m=spec.item_footprint_xy_m,
                item_entity_id=spec.item_entity_id,
                item_yaw_rad=spec.item_yaw_rad,
                max_slots=spec.max_slots,
                min_wall_margin_m=spec.min_wall_margin_m,
                min_clearance_m=spec.min_clearance_m,
                allow_stable_stacking=spec.allow_stable_stacking,
                max_stack_height_m=spec.max_stack_height_m,
                packing_mode=spec.packing_mode,
                allow_tight_fallback=spec.allow_tight_fallback,
                cursor=at_cur,
                clearance_field=cf,
                clearance_field_version=cf_ver,
                robot_link_capsules_world=_eff_robot_capsules(),
                use_merged_region_memory=spec.use_merged_region_memory,
                reachable_xy_bounds_m=spec.reachable_xy_bounds_m,
                reachable_circles_xy_m=spec.reachable_circles_xy_m,
            )
            return _wrap(res, at_cur)

        if query_name == "verify_relocation":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = ev.verify_relocation(
                str(p["entity_id"]),
                region_id=p.get("region_id"),
                target_xyz_m=p.get("target_xyz_m"),
                before_cursor=self._parse_optional_cursor(p.get("before_cursor")),
                cursor=at_cur,
                min_added_volume_cm3=float(p.get("min_added_volume_cm3", 3.0)),
                allow_cross_id_association=bool(p.get("allow_cross_id_association", True)),
                robot_link_capsules_world=_eff_robot_capsules(),
                use_merged_region_memory=bool(p.get("use_merged_region_memory", True)),
            )
            return _wrap(res, at_cur)

        if query_name == "refine_entity_xy_from_overhead_rgb":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            raw_frames = frames if frames is not None else p.get("frames", ())
            coerced_frames = [_coerce_frame(f) for f in raw_frames]
            raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
            res = rt.refine_entity_xy_from_overhead_rgb(
                coerced_frames,
                mask_hints=raw_masks,
                plane_z_m=float(p["plane_z_m"]) if p.get("plane_z_m") is not None else None,
                region_id=p.get("region_id"),
                entity_id=p.get("entity_id"),
                dedup_radius_m=float(p.get("dedup_radius_m", 0.045)),
                evaluator=ev,
                cursor=at_cur,
                expected_cursor=exp_cur,
            )
            return _wrap(res, at_cur)

        if query_name == "verify_receptacle_stability":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
            spec = ReceptacleStabilityParams.from_payload(p)
            res = ev.verify_receptacle_stability(
                region_id=spec.region_id,
                entity_id=spec.entity_id,
                robot_link_capsules_world=_eff_robot_capsules(),
                mask_bool_hw=p.get("mask_bool_hw"),
                camera_id=spec.camera_id,
                mask_hints=raw_masks,
                displacement_threshold_m=spec.displacement_threshold_m,
                min_visible_envelope_fraction=spec.min_visible_envelope_fraction,
                min_extent_consistency_ratio=spec.min_extent_consistency_ratio,
                cursor=at_cur,
            )
            return _wrap(res, at_cur)

        if query_name == "free_space_in_region":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = ev.find_free_space_in_region(
                str(p["region_id"]),
                cursor=at_cur,
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                min_clearance_m=float(p.get("min_clearance_m", 0.04)),
                require_post_baseline=bool(p.get("require_post_baseline", False)),
                packing_slots=int(p.get("packing_slots", 1)),
            )
            return _wrap(res, at_cur)

        if query_name == "free_space_in_subregion":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = aff.find_free_space_in_subregion(
                str(p["region_id"]),
                str(p["direction"]),
                observer_camera_id=p.get("observer_camera_id"),
                cursor=at_cur,
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                min_clearance_m=float(p.get("min_clearance_m", 0.04)),
                require_post_baseline=bool(p.get("require_post_baseline", False)),
            )
            return _wrap(res, at_cur)

        if query_name == "approach_clearance":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = ev.assess_approach_clearance(
                p["start_xyz_m"],
                p["target_xyz_m"],
                cursor=at_cur,
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                corridor_radius_m=float(p.get("corridor_radius_m", 0.025)),
                step_m=float(p.get("step_m", 0.015)),
                safety_margin_m=float(p.get("safety_margin_m", 0.010)),
                held_entity_ids=tuple(p.get("held_entity_ids", ())),
                exclude_entity_ids=tuple(p.get("exclude_entity_ids", ())),
                held_obb=_coerce_obb(p.get("held_obb")),
                held_exclusion_radius_m=float(p.get("held_exclusion_radius_m", 0.02)),
                auto_exclude_held_lifecycle=bool(p.get("auto_exclude_held_lifecycle", True)),
                robot_link_capsules_world=_eff_robot_capsules(),
            )
            return _wrap(res, at_cur)

        if query_name == "grasp_geometry":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            reach = ReachCapabilitySpec.from_payload(p)
            res = ev.assess_grasp_geometry(
                str(p["entity_id"]),
                cursor=at_cur,
                seed_world_xyz_m=p.get("seed_world_xyz_m"),
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                max_jaw_width_m=float(p.get("max_jaw_width_m", 0.085)),
                jaw_margin_m=float(p.get("jaw_margin_m", 0.010)),
                finger_thickness_m=float(p.get("finger_thickness_m", 0.012)),
                grasp_depth_below_top_m=float(p.get("grasp_depth_below_top_m", 0.015)),
                min_support_clearance_m=float(p.get("min_support_clearance_m", 0.008)),
                approach_height_m=float(p.get("approach_height_m", 0.10)),
                corridor_radius_m=float(p.get("corridor_radius_m", 0.025)),
                entity_obb=_coerce_obb(p.get("entity_obb")),
                support_plane_z_m=p.get("support_plane_z_m"),
                use_merged_region_memory=bool(p.get("use_merged_region_memory", True)),
                parallax_correction=bool(p.get("parallax_correction", True)),
                base_xy_m=reach.base_xy_m,
                r_vertical_max_m=reach.r_vertical_max_m,
                preferred_reach_range_m=reach.preferred_reach_range_m,
                max_approach_tilt_rad=reach.max_approach_tilt_rad,
                open_jaw_span_m=reach.open_jaw_span_m,
                finger_pad_length_m=reach.finger_pad_length_m,
                wrist_to_tcp_m=reach.wrist_to_tcp_m,
                robot_link_capsules_world=_eff_robot_capsules(),
            )
            return _wrap(res, at_cur)

        if query_name == "entity_affordances":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            check_nc = bool(p.get("check_neighbor_clearance", True))
            cf_cur = rt.resolve_full_observation_cursor(at_cur) if rt.is_ephemeral_cursor(at_cur) else at_cur
            cf, cf_ver = rt.resolve_clearance_field_for_cursor(cf_cur) if check_nc else (None, None)
            max_jaw_raw = p.get("max_jaw_width_m")
            reach = ReachCapabilitySpec.from_payload(p)
            eff_entity_masks: dict[str, np.ndarray] = {}
            raw_emb = p.get("entity_mask_by_camera")
            if isinstance(raw_emb, Mapping):
                for cid_e, m_e in raw_emb.items():
                    if m_e is not None:
                        eff_entity_masks[str(cid_e)] = np.asarray(m_e, dtype=bool)
            raw_mhints = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
            if raw_mhints:
                rec_m = ev._resolve_record(at_cur)
                views_m = rec_m.views if rec_m is not None else {}
                for mh in raw_mhints:
                    mh_cid = str(mh.get("camera_id") if isinstance(mh, Mapping) else getattr(mh, "camera_id", "")).strip()
                    mh_mask = mh.get("mask_bool_hw") if isinstance(mh, Mapping) else getattr(mh, "mask_bool_hw", None)
                    mh_bbox = mh.get("bbox_xyxy") if isinstance(mh, Mapping) else getattr(mh, "bbox_xyxy", None)
                    if not mh_cid and len(views_m) == 1:
                        mh_cid = next(iter(views_m.keys()))
                    if mh_cid and mh_mask is not None:
                        eff_entity_masks[mh_cid] = np.asarray(mh_mask, dtype=bool)
                    elif mh_cid and mh_bbox is not None and len(mh_bbox) == 4 and mh_cid in views_m:
                        h_d, w_d = views_m[mh_cid].depth_m.shape
                        x0_b = max(0, min(w_d - 1, int(round(float(mh_bbox[0])))))
                        y0_b = max(0, min(h_d - 1, int(round(float(mh_bbox[1])))))
                        x1_b = max(x0_b + 1, min(w_d, int(round(float(mh_bbox[2])))))
                        y1_b = max(y0_b + 1, min(h_d, int(round(float(mh_bbox[3])))))
                        m_b = np.zeros((h_d, w_d), dtype=bool)
                        m_b[y0_b:y1_b, x0_b:x1_b] = True
                        eff_entity_masks[mh_cid] = m_b
            res = aff.query_entity_affordances(
                str(p["entity_id"]),
                intent=str(p.get("intent", "grasp")),
                prior_label_or_spec_id=p.get("prior_label_or_spec_id"),
                enforce_prior_consistency=bool(p.get("enforce_prior_consistency", True)),
                avoid_parts=tuple(p.get("avoid_parts", ())),
                part_regions_3d=p.get("part_regions_3d"),
                external_part_scores=p.get("external_part_scores"),
                cursor=at_cur,
                seed_world_xyz_m=p.get("seed_world_xyz_m"),
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                max_jaw_width_m=float(max_jaw_raw) if max_jaw_raw is not None else None,
                finger_thickness_m=float(p.get("finger_thickness_m", 0.015)),
                min_grasp_depth_m=float(p.get("min_grasp_depth_m", 0.012)),
                min_support_clearance_m=float(p.get("min_support_clearance_m", 0.008)),
                approach_height_m=float(p.get("approach_height_m", 0.10)),
                check_neighbor_clearance=check_nc,
                clearance_field=cf,
                clearance_field_version=cf_ver,
                robot_link_capsules_world=_eff_robot_capsules(),
                entity_mask_by_camera=eff_entity_masks or None,
                entity_obb=_coerce_obb(p.get("entity_obb")),
                support_plane_z_m=p.get("support_plane_z_m"),
                publish_anchors=bool(p.get("publish_anchors", False)),
                use_merged_region_memory=bool(p.get("use_merged_region_memory", True)),
                parallax_correction=bool(p.get("parallax_correction", True)),
                base_xy_m=reach.base_xy_m,
                r_vertical_max_m=reach.r_vertical_max_m,
                preferred_reach_range_m=reach.preferred_reach_range_m,
                max_approach_tilt_rad=reach.max_approach_tilt_rad,
                open_jaw_span_m=reach.open_jaw_span_m,
                finger_pad_length_m=reach.finger_pad_length_m,
                wrist_to_tcp_m=reach.wrist_to_tcp_m,
                push_target_xy_m=p.get("push_target_xy_m"),
            )
            return _wrap(res, at_cur)

        if query_name == "discover_prior_candidates":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = aff.discover_prior_consistent_candidates(
                p.get("prior_label_or_spec_id"),
                exclude_xy_m=p.get("exclude_xy_m"),
                exclude_radius_m=float(p.get("exclude_radius_m", 0.055)),
                exclude_registered_regions=bool(p.get("exclude_registered_regions", True)),
                cursor=at_cur,
                pitch_m=float(p.get("pitch_m", 0.015)),
                min_height_m=float(p.get("min_height_m", 0.015)),
                max_candidates=int(p.get("max_candidates", 6)),
            )
            return _wrap({"cursor": (at_cur or rt.snapshot().cursor).to_dict(), "candidates": res}, at_cur)

        if query_name == "prismatic_articulation":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            res = aff.assess_prismatic_articulation(
                str(p["fixture_id"]),
                cursor=at_cur,
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                closed_threshold_m=float(p.get("closed_threshold_m", 0.025)),
                open_threshold_m=float(p.get("open_threshold_m", 0.080)),
                max_travel_m=float(p.get("max_travel_m", 0.45)),
                camera_ids=p.get("camera_ids"),
                publish_anchors=bool(p.get("publish_anchors", False)),
            )
            return _wrap(res, at_cur)

        if query_name == "revolute_articulation":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            ra_uv = p.get("reanchor_panel_pixel_uv")
            res = aff.assess_revolute_articulation(
                str(p["fixture_id"]),
                cursor=at_cur,
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                closed_threshold_rad=float(p.get("closed_threshold_rad", 0.14)),
                open_threshold_rad=float(p.get("open_threshold_rad", 0.45)),
                max_opening_angle_rad=float(p.get("max_opening_angle_rad", 2.4)),
                camera_ids=p.get("camera_ids"),
                publish_anchors=bool(p.get("publish_anchors", False)),
                reanchor_hinge_xyz_m=p.get("reanchor_hinge_xyz_m", p.get("hinge_xyz_m")),
                reanchor_panel_xyz_m=p.get("reanchor_panel_xyz_m"),
                reanchor_panel_pixel_uv=(int(ra_uv[0]), int(ra_uv[1])) if ra_uv is not None else None,
                reanchor_camera_id=p.get("reanchor_camera_id"),
                reanchor_closed_panel_normal_xyz=p.get("reanchor_closed_panel_normal_xyz"),
                robot_link_capsules_world=_eff_robot_capsules(),
            )
            return _wrap(res, at_cur)

        if query_name == "query_articulation":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            bef_cur = self._parse_optional_cursor(p.get("before_cursor"), default_scene_id=scene.scene_id)
            res = aff.query_articulation(
                str(p["fixture_id"]),
                kind=str(p.get("kind", "auto")),
                hinge_xyz_m=p.get("hinge_xyz_m"),
                axis_xyz=p.get("axis_xyz"),
                before_cursor=bef_cur,
                cursor=at_cur,
                decision_ns=p.get("decision_ns"),
                decision_clock_id=p.get("decision_clock_id"),
                maximum_age_ns=p.get("maximum_age_ns"),
                closed_threshold_rad=float(p.get("closed_threshold_rad", 0.14)),
                open_threshold_rad=float(p.get("open_threshold_rad", 0.45)),
                closed_threshold_m=float(p.get("closed_threshold_m", 0.025)),
                open_threshold_m=float(p.get("open_threshold_m", 0.080)),
                robot_link_capsules_world=_eff_robot_capsules(),
            )
            return _wrap(res, at_cur)

        if query_name == "assess_spatial_requirements":
            _, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.assess_spatial_requirements(
                entity_id=str(p.get("entity_id", "red_cylinder")),
                task_mode=str(p.get("task_mode", "body_grasp")),
                reference_clock_id=p.get("reference_clock_id"),
                reference_ns=p.get("reference_ns"),
                max_age_ms=float(p.get("max_age_ms", 250.0)),
                max_stddev_m=float(p.get("max_stddev_m", 0.015)),
                entity_point_m=p.get("entity_point_m"),
                expected_cursor=exp_cur,
            )
            return _wrap(res)

        if query_name == "revalidate_spatial_requirements":
            res = rt.revalidate_spatial_requirements(
                str(p["assessment_id"]),
                reference_clock_id=p.get("reference_clock_id"),
                reference_ns=p.get("reference_ns"),
            )
            return _wrap(res)

        if query_name == "evaluate_viewpoints":
            res = rt.evaluate_viewpoints(
                str(p["assessment_id"]),
                candidates_xyz_m=p["candidates_xyz_m"],
                reference_xyz_m=p.get("reference_xyz_m"),
            )
            return _wrap(res)

        if query_name == "query_pixels":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.query_pixels(
                p.get("queries") or (),
                at_cursor=at_cur,
                expected_cursor=exp_cur,
            )
            return _wrap(res, at_cur)

        if query_name == "observe_roi":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.observe_roi(
                str(p["camera_id"]),
                bbox_px=p.get("bbox_px"),
                zoom=float(p.get("zoom", 1.0)),
                include_rgb_crop=bool(p.get("include_rgb_crop", False)),
                at_cursor=at_cur,
                expected_cursor=exp_cur,
            )
            return _wrap(res, at_cur)

        if query_name == "release_assessment":
            rt.release_assessment(str(p["assessment_id"]))
            return _wrap({"released": True, "assessment_id": str(p["assessment_id"])})

        raise InvalidRequestError(f"Unknown query: {query_name!r}")

    # ------------------------------------------------------------------
    # Plane 3: Human Viewer / Projection Dispatch
    # ------------------------------------------------------------------

    def dispatch_view(self, scene_id: str, view_name: str, payload: Mapping[str, Any] | None = None) -> Any:
        scene = self._get_scene(scene_id)
        p = dict(payload or {})
        rt = scene.runtime

        if view_name == "snapshot":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            return json_sanitize(rt.snapshot_dict(cursor=at_cur, expected_cursor=exp_cur))

        if view_name == "surfels":
            _, exp_cur = self._resolve_read_cursors(scene, p)
            return json_sanitize(rt.surfels_payload(expected_cursor=exp_cur))

        if view_name == "surface_target_view":
            _, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.surface_target_view(str(p["entity_id"]))
            if exp_cur is not None and SceneCursor.from_any(res["cursor"]) != exp_cur:
                raise RevisionConflict("Scene changed while fetching surface target view", cursor=rt.snapshot().cursor)
            return json_sanitize(res)

        if view_name == "views_metadata":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            return json_sanitize(rt.get_views_metadata(cursor=at_cur, expected_cursor=exp_cur))

        if view_name == "project_active_entities":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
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
            return json_sanitize(res)

        if view_name == "observe_roi":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.observe_roi(
                str(p["camera_id"]),
                bbox_px=p.get("bbox_px"),
                zoom=float(p.get("zoom", 1.0)),
                include_rgb_crop=bool(p.get("include_rgb_crop", True)),
                at_cursor=at_cur,
                expected_cursor=exp_cur,
            )
            return json_sanitize(res)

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
        parsed = SceneCursor.from_any(cursor)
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
        parsed = SceneCursor.from_any(cursor)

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
        cursor = SceneCursor.from_any(from_cursor) if from_cursor is not None else scene.runtime.snapshot().cursor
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
            batch = self.wait_for_changes(scene_id, cursor, timeout_s=wait_s, stop_event=stop_event)
            if batch.resnapshot_required or batch.changes or batch.cursor != cursor:
                cursor = batch.cursor
                yield batch
                if batch.resnapshot_required:
                    continue
            if deadline is not None and time.monotonic() >= deadline:
                break
