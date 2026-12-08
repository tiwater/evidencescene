"""Authoritative multi-scene Stateful Spatial State Service host.

Each managed scene owns ONE ``EvidenceSceneRuntime``, ONE ``SpatialRelationEvaluator``,
and ONE ``AffordanceAnalyzer`` backed by a single MVCC ``SceneStore`` (zero split-brain
shadow state). Exposes four orthogonal service planes — Write, Query, View, and Watch —
usable identically via zero-copy in-process ``LocalTransport`` or ``SceneHTTPServer``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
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
from evidencescene.protocol.queries import (
    ContactCheck,
    ContainmentCheck,
    CorridorQuery,
    ForegroundQuery,
    GraspRetentionCheck,
    LiftEvacuationCheck,
    MatingAlignmentQuery,
    PrecisionFeatureQuery,
    RelocationCheck,
    SeparationCheck,
    StabilityCheck,
    SurfaceContinuityCheck,
    SweptPathQuery,
    ToolTipQuery,
    WholeArmTrajectoryQuery,
    parse_clearance_query,
    parse_precision_query,
    parse_verification_check,
)
from evidencescene.protocol.requests import (
    CONTACT_MODES,
    DropSlotQueryParams,
    HoldEntity,
    IngestConfig,
    LifecycleUpdate,
    PrismaticFixtureSpec,
    ReanchorFixtureSpec,
    ReceptacleSpec,
    RegionClearParams,
    RegionMergeParams,
    ReleaseEntity,
    RelocateEntity,
    RevoluteFixtureSpec,
    RoiChangeQuery,
    TrackConfig,
    parse_entity_update,
    parse_fixture_spec,
    parse_region_memory,
)
from evidencescene.protocol.robot import (
    EffectorSpec,
    EffectorState,
    GripperSpec,
    ReachCapabilitySpec,
    RobotSpec,
    RobotState,
)
from evidencescene.protocol.types import (
    PROTOCOL_VERSION,
    ChangeEventBatch,
    ChangeRecord,
    SceneCursor,
    SceneInfo,
    json_sanitize,
)
from evidencescene.spatial_relations import SpatialRelationEvaluator
from evidencescene.spatial_runtime import EntityObservationHint, EvidenceSceneRuntime, PlaneHint
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D, OrientedBox3D, PrecisionFeature3D

_MAX_IDEMPOTENCY_ENTRIES = 512


@dataclass(frozen=True)
class _ResolvedRobotContext:
    """Cursor-pinned MVCC robot morphology + kinematics resolved at a specific snapshot."""

    robot_id: str
    effector_id: str
    robot_spec: RobotSpec | None
    robot_state: RobotState | None
    effector_spec: EffectorSpec | None
    effector_state: EffectorState | None
    link_capsules_world: tuple[Capsule3D, ...] | None
    base_pose_xyyaw: tuple[float, float, float] | None
    base_xy_m: tuple[float, float] | None
    held_entity_id: str | None
    reachable_circles_xy_m: list[dict[str, Any]] | None
    reachable_xy_bounds_m: tuple[float, float, float, float] | None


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


def _coerce_roi_bounds(raw: Any) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    if raw is None:
        return None
    return (
        (float(raw[0][0]), float(raw[0][1])),
        (float(raw[1][0]), float(raw[1][1])),
        (float(raw[2][0]), float(raw[2][1])),
    )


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
    raise InvalidRequestError(f"Unsupported capsule type: {type(raw).__name__}")


def _coerce_world_capsules(raw: Any) -> tuple[Capsule3D, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, (Capsule3D, Mapping)):
        return (_coerce_capsule(raw),)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(_coerce_capsule(item) for item in raw)
    raise InvalidRequestError(f"Unsupported world capsules type: {type(raw).__name__}")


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


def _coerce_contact(raw: Any) -> ContactObservationInput | Mapping[str, Any]:
    if isinstance(raw, (ContactObservationInput, Mapping)):
        return raw
    raise InvalidRequestError(f"Unsupported contact payload: {type(raw).__name__}")


def _serialize_bound_entity(bound: Any, cursor: SceneCursor) -> dict[str, Any]:
    if bound is None:
        return {"cursor": cursor.to_dict(), "status": "not_bound", "bound": None}
    return {
        "cursor": cursor.to_dict(),
        "status": "ok",
        "entity_id": str(bound.entity_id),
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


def _transform_local_xy_bounds(
    bounds_local: tuple[float, float, float, float],
    base_xyyaw: tuple[float, float, float] | None,
) -> tuple[float, float, float, float]:
    lx0, lx1, ly0, ly1 = (float(v) for v in bounds_local)
    if base_xyyaw is None:
        return (lx0, lx1, ly0, ly1)
    bx, by, yaw = (float(v) for v in base_xyyaw)
    c, s = math.cos(yaw), math.sin(yaw)
    xs: list[float] = []
    ys: list[float] = []
    for x_l in (lx0, lx1):
        for y_l in (ly0, ly1):
            xs.append(bx + c * x_l - s * y_l)
            ys.append(by + s * x_l + c * y_l)
    return (min(xs), max(xs), min(ys), max(ys))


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
                "robot_count": len(snap.robot_specs),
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
                managed_existing = self._scenes[scene_id]
                if opts.get("robot") is not None:
                    managed_existing.runtime.upsert_robot(opts["robot"])
                return managed_existing.info().to_dict()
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
            if opts.get("robot") is not None:
                runtime.upsert_robot(opts["robot"])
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
        return self._normalize_envelope(receipt, scene.runtime.snapshot().cursor, default_status="reset")

    def close_scene(self, scene_id: str) -> dict[str, Any]:
        with self._lock:
            scene = self._scenes.pop(str(scene_id), None)
        if scene is None:
            raise SceneNotFoundError(f"Scene {scene_id!r} not found")
        cur = scene.runtime.snapshot().cursor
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
            scene.runtime.snapshot_at(at_cur)
        return at_cur, exp_cur

    @staticmethod
    def _resolve_robot_context(
        scene: ManagedScene,
        at_cur: SceneCursor | None,
        *,
        robot_id: str = "default",
        effector_id: str = "default",
    ) -> _ResolvedRobotContext:
        """Resolve cursor-pinned MVCC ``RobotSpec`` & ``RobotState`` at ``at_cur`` (zero mutable shadow state)."""
        rt = scene.runtime
        snap = rt.snapshot_at(at_cur) if at_cur is not None else rt.snapshot()
        rid = str(robot_id or "default")
        eid = str(effector_id or "default")

        raw_spec = snap.robot_specs.get(rid)
        if raw_spec is None and len(snap.robot_specs) == 1:
            raw_spec = next(iter(snap.robot_specs.values()))
        rspec = (
            raw_spec
            if isinstance(raw_spec, RobotSpec)
            else (RobotSpec.from_payload(raw_spec) if isinstance(raw_spec, Mapping) else None)
        )

        raw_state = snap.robot_states.get(rid)
        if raw_state is None and len(snap.robot_states) == 1:
            raw_state = next(iter(snap.robot_states.values()))
        rstate = (
            raw_state
            if isinstance(raw_state, RobotState)
            else (RobotState.from_payload(raw_state) if isinstance(raw_state, Mapping) else None)
        )

        eff_spec = rspec.effector(eid) if rspec is not None else None
        eff_state = rstate.effector(eid) if rstate is not None else None

        caps: tuple[Capsule3D, ...] | None = None
        if snap.robot_states:
            if rstate is not None and rstate.link_capsules_world:
                caps = _coerce_world_capsules(rstate.link_capsules_world)
            else:
                all_caps: list[Capsule3D] = []
                for st_v in snap.robot_states.values():
                    if isinstance(st_v, Mapping) and st_v.get("link_capsules_world"):
                        coerced = _coerce_world_capsules(st_v["link_capsules_world"])
                        if coerced:
                            all_caps.extend(coerced)
                caps = tuple(all_caps)
        elif snap.cursor == rt.snapshot().cursor and rt._last_robot_link_capsules_world:
            caps = tuple(rt._last_robot_link_capsules_world)

        base_xyyaw = (
            rstate.base_pose_xyyaw
            if (rstate is not None and rstate.base_pose_xyyaw is not None)
            else snap.station_xyyaw
        )
        base_xy = (float(base_xyyaw[0]), float(base_xyyaw[1])) if base_xyyaw is not None else None

        held_id: str | None = eff_state.held_entity_id if eff_state is not None else None
        if held_id is None:
            for lc_eid, lc in snap.entity_lifecycles.items():
                if lc.state == "held_by_effector" and (lc.effector_id in (None, eid) or len(snap.entity_lifecycles) == 1):
                    held_id = str(lc_eid)
                    break
            if held_id is None:
                held_all = [str(k) for k, v in snap.entity_lifecycles.items() if v.state == "held_by_effector"]
                if len(held_all) == 1:
                    held_id = held_all[0]

        reach_circles: list[dict[str, Any]] | None = None
        reach_bounds: tuple[float, float, float, float] | None = None
        if eff_spec is not None:
            if eff_spec.reachable_radius_m is not None and base_xy is not None:
                c_dict: dict[str, Any] = {
                    "center_xy_m": [base_xy[0], base_xy[1]],
                    "max_radius_m": float(eff_spec.reachable_radius_m),
                }
                if eff_spec.min_reach_radius_m is not None:
                    c_dict["min_radius_m"] = float(eff_spec.min_reach_radius_m)
                reach_circles = [c_dict]
            if eff_spec.reachable_xy_bounds_local_m is not None:
                reach_bounds = _transform_local_xy_bounds(eff_spec.reachable_xy_bounds_local_m, base_xyyaw)

        return _ResolvedRobotContext(
            robot_id=rid,
            effector_id=eid,
            robot_spec=rspec,
            robot_state=rstate,
            effector_spec=eff_spec,
            effector_state=eff_state,
            link_capsules_world=caps,
            base_pose_xyyaw=base_xyyaw,
            base_xy_m=base_xy,
            held_entity_id=held_id,
            reachable_circles_xy_m=reach_circles,
            reachable_xy_bounds_m=reach_bounds,
        )

    @staticmethod
    def _normalize_envelope(
        result: Any,
        fallback_cursor: SceneCursor,
        *,
        default_status: str = "ok",
    ) -> Any:
        """Emit ONE canonical ``cursor`` (no ``scene_cursor``) and ONE canonical ``status`` (no ``decision``)."""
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
        out.pop("scene_cursor", None)

        raw_dec = out.pop("decision", None)
        cur_st = out.get("status")
        if raw_dec is not None and (cur_st is None or (str(cur_st) == "ok" and str(raw_dec) != "ok")):
            out["status"] = raw_dec
        elif cur_st is None:
            if out.get("verdict") is not None:
                out["status"] = out["verdict"]
            elif out.get("state") is not None:
                out["status"] = out["state"]
            elif "observability_status" in out and "method" in out:
                out["status"] = "abstained" if out["method"] == "abstained" else "aligned"
            elif out.get("observability") is not None:
                out["status"] = out["observability"]
            elif bool(out.get("stale_dropped", False)):
                out["status"] = "stale_dropped"
            else:
                out["status"] = default_status

        if "reason" not in out:
            out["reason"] = str(out.get("detail") or "ok")
        out["protocol_version"] = PROTOCOL_VERSION
        return out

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
    # Plane 1: Write / Command Dispatch (Closed Orthogonal Set)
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

        def _wrap_write(res: Any) -> Any:
            return self._normalize_envelope(res, scene.runtime.snapshot().cursor)

        def _exec() -> Any:
            rt = scene.runtime
            ev = scene.evaluator
            aff = scene.affordance

            if action == "upsert_robot":
                raw_spec = p.get("robot_spec", p)
                res = rt.upsert_robot(
                    raw_spec,
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                )
                return _wrap_write(res)

            if action == "update_robot":
                raw_state = p.get("robot_state", p)
                res = rt.update_robot(
                    raw_state,
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                    cursor=self._parse_optional_cursor(p.get("at_cursor", p.get("cursor"))),
                )
                return _wrap_write(res)

            if action == "ingest_frames":
                cfg = IngestConfig.from_payload(p)
                raw_frames = frames if frames is not None else p.get("frames", ())
                coerced_frames = [_coerce_frame(f) for f in raw_frames]
                raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
                coerced_masks = [_coerce_mask_hint(m) for m in raw_masks]
                coerced_entity_hints = [_coerce_entity_hint(h) for h in p.get("entity_hints", ())]
                res = rt.ingest_frames(
                    coerced_frames,
                    clock_id=cfg.clock_id,
                    observation_ns=cfg.observation_ns,
                    evidence_source=cfg.evidence_source,
                    stride=cfg.stride,
                    roi_bounds_m=_coerce_roi_bounds(p.get("roi_bounds_m")),
                    plane_hint=_coerce_plane_hint(p.get("plane_hint")),
                    entity_hints=coerced_entity_hints,
                    mask_hints=coerced_masks,
                    enable_entity_graph=cfg.enable_entity_graph,
                    enable_clearance_field=cfg.enable_clearance_field,
                    enable_tracking=cfg.enable_tracking,
                    robot_state=p.get("robot_state"),
                    detect_intruders=cfg.detect_intruders,
                    tracking_entity_ids=cfg.tracking_entity_ids,
                    entity_graph_mode=cfg.entity_graph_mode,
                    observation_tag=cfg.observation_tag,
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                    drop_stale_observation=cfg.drop_stale_observation,
                    far_plane_is_free_space=cfg.far_plane_is_free_space,
                )
                return _wrap_write(res)

            if action == "track_step":
                cfg = TrackConfig.from_payload(p)
                raw_frames = frames if frames is not None else p.get("frames", ())
                coerced_frames = [_coerce_frame(f) for f in raw_frames]
                at_cur = self._parse_optional_cursor(p.get("at_cursor", p.get("cursor")))
                exp_cur = self._parse_optional_cursor(p.get("expected_cursor"))
                if cfg.fast:
                    res = rt.track_step_fast(
                        coerced_frames,
                        clock_id=cfg.clock_id,
                        observation_ns=cfg.observation_ns,
                        entity_ids=cfg.entity_ids,
                        robot_state=p.get("robot_state"),
                        roi_radius_m=cfg.roi_radius_m,
                        stride=cfg.stride,
                        retain_frames=cfg.retain_frames,
                        detect_intruders=cfg.effective_detect_intruders,
                        expected_cursor=exp_cur,
                        cursor=at_cur,
                    )
                else:
                    res = rt.track_step(
                        coerced_frames,
                        clock_id=cfg.clock_id,
                        observation_ns=cfg.observation_ns,
                        entity_ids=cfg.entity_ids,
                        robot_state=p.get("robot_state"),
                        detect_intruders=cfg.effective_detect_intruders,
                        expected_cursor=exp_cur,
                        cursor=at_cur,
                    )
                return _wrap_write(res)

            if action == "update_region_memory":
                spec = parse_region_memory(p)
                exp_cur = self._parse_optional_cursor(p.get("expected_cursor"))
                if isinstance(spec, RegionClearParams):
                    res = rt.clear_region_observation(
                        spec.region_id,
                        evaluator=ev,
                        expected_cursor=exp_cur,
                    )
                    return _wrap_write(res)
                assert isinstance(spec, RegionMergeParams)
                raw_frames = frames if frames is not None else p.get("frames", ())
                coerced_frames = [_coerce_frame(f) for f in raw_frames]
                raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
                coerced_masks = [_coerce_mask_hint(m) for m in raw_masks]
                rs_raw = p.get("robot_state")
                if rs_raw is not None:
                    rs_obj = rs_raw if isinstance(rs_raw, RobotState) else RobotState.from_payload(rs_raw)
                    rcaps = _coerce_world_capsules(rs_obj.link_capsules_world) if rs_obj.link_capsules_world else None
                else:
                    rcaps = self._resolve_robot_context(scene, None).link_capsules_world
                res = rt.merge_region_observation(
                    spec.region_id,
                    coerced_frames,
                    evaluator=ev,
                    robot_link_capsules_world=rcaps,
                    replace=spec.replace,
                    max_age_revisions=spec.max_age_revisions,
                    mask_hints=coerced_masks,
                    update_entity_graph=spec.update_entity_graph,
                    update_clearance_field=spec.update_clearance_field,
                    plane_z_m=spec.plane_z_m,
                    dedup_radius_m=spec.dedup_radius_m,
                    clock_id=spec.clock_id,
                    observation_ns=spec.observation_ns,
                    expected_cursor=exp_cur,
                )
                return _wrap_write(res)

            if action == "bind_entity":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                uv = p["pixel_uv"]
                st_xyyaw = p.get("station_xyyaw")
                bound = ev.bind_entity(
                    str(p["entity_id"]),
                    str(p["camera_id"]),
                    (int(uv[0]), int(uv[1])),
                    cursor=at_cur,
                    station_xyyaw=tuple(float(v) for v in st_xyyaw) if st_xyyaw is not None else None,
                )
                return _wrap_write(_serialize_bound_entity(bound, rt.snapshot().cursor))

            if action == "update_entity":
                eid = str(p["entity_id"])
                upd = parse_entity_update(p)
                at_cur = self._parse_optional_cursor(p.get("at_cursor", p.get("cursor")), default_scene_id=scene.scene_id)
                exp_cur = self._parse_optional_cursor(p.get("expected_cursor"), default_scene_id=scene.scene_id)

                if isinstance(upd, HoldEntity):
                    eff_pose = np.asarray(upd.effector_pose_se3, dtype=np.float64) if upd.effector_pose_se3 is not None else None
                    rec = rt.mark_entity_held(
                        eid,
                        effector_id=upd.effector_id,
                        robot_id=upd.robot_id,
                        effector_pose_se3=eff_pose,
                        expected_cursor=exp_cur,
                        cursor=at_cur,
                    )
                    return _wrap_write({"cursor": rt.snapshot().cursor.to_dict(), "entity_id": eid, "lifecycle": json_sanitize(rec)})

                if isinstance(upd, ReleaseEntity):
                    rec = rt.mark_entity_released(
                        eid,
                        release_xyz_m=upd.release_xyz_m,
                        settling=upd.settling,
                        expected_cursor=exp_cur,
                        cursor=at_cur,
                    )
                    return _wrap_write({"cursor": rt.snapshot().cursor.to_dict(), "entity_id": eid, "lifecycle": json_sanitize(rec)})

                if isinstance(upd, RelocateEntity):
                    r_at_cur, _ = self._resolve_read_cursors(scene, p)
                    rctx = self._resolve_robot_context(scene, r_at_cur, robot_id=upd.robot_id, effector_id=upd.effector_id)
                    rec = ev.mark_entity_relocated(
                        eid,
                        upd.world_xyz_m,
                        camera_id=upd.camera_id,
                        pixel_uv=upd.pixel_uv,
                        cursor=r_at_cur,
                        station_xyyaw=upd.station_xyyaw if upd.station_xyyaw is not None else rctx.base_pose_xyyaw,
                        verify=upd.verify,
                        surface_tol_m=upd.surface_tol_m,
                        occlude_margin_m=upd.occlude_margin_m,
                        min_appearance_similarity=upd.min_appearance_similarity,
                        region_id=upd.region_id,
                        before_cursor=self._parse_optional_cursor(p.get("before_cursor"), default_scene_id=scene.scene_id),
                        whole_cavity_verify=upd.whole_cavity_verify,
                        min_added_volume_cm3=upd.min_added_volume_cm3,
                        robot_link_capsules_world=rctx.link_capsules_world,
                    )
                    return _wrap_write({"cursor": rt.snapshot().cursor.to_dict(), "entity_id": eid, "lifecycle": json_sanitize(rec)})

                assert isinstance(upd, LifecycleUpdate)
                res = rt.publish_entity_lifecycle(
                    eid,
                    upd.world_xyz_m,
                    state=upd.state,
                    station_xyyaw=upd.station_xyyaw,
                    fov_status=upd.fov_status,
                    observing_camera_id=upd.observing_camera_id,
                    effector_id=upd.effector_id,
                    reason=upd.reason,
                    metrics=upd.metrics,
                    cause=upd.cause,
                    expected_cursor=exp_cur,
                )
                return _wrap_write(res)

            if action == "upsert_receptacle":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                spec = ReceptacleSpec.from_payload(p)
                raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
                receptacle = ev.register_receptacle(
                    spec.receptacle_id,
                    mode=spec.mode,
                    bounds_xy_m=spec.bounds_xy_m,
                    center_world_xyz_m=spec.center_world_xyz_m,
                    half_extents_xy_m=spec.half_extents_xy_m,
                    floor_z_m=spec.floor_z_m,
                    rim_z_m=spec.rim_z_m,
                    support_plane_z_m=spec.support_plane_z_m,
                    entity_id=spec.entity_id,
                    seed_world_xyz_m=spec.seed_world_xyz_m,
                    wall_peel_m=spec.wall_peel_m,
                    cursor=at_cur,
                    mask_bool_hw=p.get("mask_bool_hw"),
                    camera_id=spec.camera_id,
                    mask_hints=raw_masks,
                    polygon_xy_m=spec.polygon_xy_m,
                    union_with_bounds=spec.union_with_bounds,
                    expand_footprint=spec.expand_footprint,
                )
                return _wrap_write(
                    {
                        "cursor": rt.snapshot().cursor.to_dict(),
                        "receptacle_id": receptacle.receptacle_id,
                        "receptacle": json_sanitize(receptacle),
                    }
                )

            if action == "upsert_fixture":
                at_cur, _ = self._resolve_read_cursors(scene, p)
                fspec = parse_fixture_spec(p)
                if isinstance(fspec, PrismaticFixtureSpec):
                    ok = aff.register_prismatic_fixture(
                        fspec.fixture_id,
                        camera_id=fspec.camera_id,
                        front_face_pixel_uv=fspec.pixel_uv,
                        pull_normal_xy=fspec.pull_normal_xy,
                        baseline_state=fspec.baseline_state,
                        cursor=at_cur,
                    )
                    return _wrap_write(
                        {
                            "cursor": rt.snapshot().cursor.to_dict(),
                            "status": "registered" if ok else "failed",
                            "fixture_id": fspec.fixture_id,
                            "kind": "prismatic",
                            "registered": bool(ok),
                        }
                    )
                if isinstance(fspec, RevoluteFixtureSpec):
                    ok = aff.register_revolute_fixture(
                        fspec.fixture_id,
                        camera_id=fspec.camera_id,
                        panel_pixel_uv=fspec.pixel_uv,
                        hinge_xyz_m=fspec.hinge_xyz_m,
                        hinge_axis=fspec.hinge_axis,
                        baseline_state=fspec.baseline_state,
                        cursor=at_cur,
                    )
                    return _wrap_write(
                        {
                            "cursor": rt.snapshot().cursor.to_dict(),
                            "status": "registered" if ok else "failed",
                            "fixture_id": fspec.fixture_id,
                            "kind": "revolute",
                            "registered": bool(ok),
                        }
                    )
                assert isinstance(fspec, ReanchorFixtureSpec)
                res = aff.reanchor_revolute_fixture(
                    fspec.fixture_id,
                    hinge_xyz_m=fspec.hinge_xyz_m,
                    camera_id=fspec.camera_id,
                    panel_pixel_uv=fspec.panel_pixel_uv,
                    panel_xyz_m=fspec.panel_xyz_m,
                    closed_panel_normal_xyz=fspec.closed_panel_normal_xyz,
                    hinge_axis=fspec.hinge_axis,
                    baseline_state=fspec.baseline_state,
                    preserve_baseline_state=fspec.preserve_baseline_state,
                    cursor=at_cur,
                )
                return _wrap_write(res)

            if action == "select_surface_target":
                res = rt.select_surface_target(
                    entity_id=str(p["entity_id"]),
                    point_index=int(p["point_index"]) if p.get("point_index") is not None else None,
                    target_xyz_m=p.get("target_xyz_m"),
                    reviewer_id=str(p.get("reviewer_id", "operator")),
                    reason=str(p.get("reason", "operator_selection")),
                    expected_cursor=self._parse_optional_cursor(p.get("expected_cursor")),
                )
                return _wrap_write(res)

            if action == "pin_cursor":
                return _wrap_write(rt.pin_cursor(p["cursor"], label=p.get("label")))

            if action == "unpin_cursor":
                return _wrap_write(rt.unpin_cursor(p["cursor"]))

            raise InvalidRequestError(f"Unknown write action: {action!r}")

        return self._run_idempotent(scene, action, p, _exec, frames=frames)

    # ------------------------------------------------------------------
    # Plane 2: Read-Only, Cursor-Pinned Query Dispatch (Closed 12 + pinned_cursors)
    # ------------------------------------------------------------------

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

        def _wrap(res: Any, cur_hint: SceneCursor | None = None, *, default_status: str = "ok") -> Any:
            return self._normalize_envelope(res, cur_hint or default_cur, default_status=default_status)

        if query_name == "pinned_cursors":
            return _wrap({"pinned_cursors": rt.pinned_cursors()}, default_cur)

        if query_name == "snapshot":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            return _wrap(rt.snapshot_dict(cursor=at_cur, expected_cursor=exp_cur), at_cur)

        if query_name == "entities":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            eid = p.get("entity_id")
            states_filter = p.get("states")
            include_lc = bool(p.get("include_lifecycles", True))
            include_tr = bool(p.get("include_tracks", True))
            st_raw = rt.get_entity_states(
                entity_id=eid,
                cursor=at_cur,
                expected_cursor=exp_cur,
                include_projected_bboxes=bool(p.get("include_projected_bboxes", True)),
            )
            eff_cur = SceneCursor.from_any(st_raw["cursor"], default_scene_id=scene.scene_id)
            if eid is not None:
                st_val = st_raw.get("entity_state")
                states_map = {str(eid): st_val} if st_val is not None else {}
            else:
                states_map = dict(st_raw.get("entity_states_3d") or {})

            lifecycles_map: dict[str, Any] = {}
            if include_lc:
                lc_raw = rt.get_entity_lifecycles(
                    entity_id=eid,
                    states=states_filter,
                    cursor=at_cur,
                    expected_cursor=exp_cur,
                )
                if eid is not None:
                    lc_val = lc_raw.get("lifecycle")
                    if lc_val is not None and (states_filter is None or lc_val.get("state") in set(states_filter)):
                        lifecycles_map = {str(eid): lc_val}
                else:
                    lifecycles_map = dict(lc_raw.get("lifecycles") or {})

            tracks_map: dict[str, Any] = {}
            if include_tr:
                snap = rt.snapshot_at(at_cur) if at_cur is not None else rt.snapshot()
                if eid is not None:
                    tr_obj = snap.entity_tracks_4d.get(str(eid))
                    if tr_obj is not None:
                        tracks_map[str(eid)] = json_sanitize(tr_obj)
                else:
                    for k_tr, tr_obj in snap.entity_tracks_4d.items():
                        tracks_map[str(k_tr)] = json_sanitize(tr_obj)

            if states_filter is not None:
                allowed_ids = set(lifecycles_map.keys())
                states_map = {k: v for k, v in states_map.items() if k in allowed_ids}
                tracks_map = {k: v for k, v in tracks_map.items() if k in allowed_ids}
                all_ids = sorted(allowed_ids)
            else:
                all_ids = sorted(set(states_map.keys()) | set(lifecycles_map.keys()) | set(tracks_map.keys()))

            merged = {
                k: {
                    "state": states_map.get(k),
                    "lifecycle": lifecycles_map.get(k),
                    "track": tracks_map.get(k),
                }
                for k in all_ids
            }
            return _wrap(
                {
                    "cursor": eff_cur.to_dict(),
                    "status": "ok",
                    "entities": merged,
                    "entity_states_3d": states_map,
                    "entity_lifecycles": lifecycles_map,
                    "entity_tracks": tracks_map,
                    "support_plane_z_m": st_raw.get("support_plane_z_m"),
                    "camera_ids": list(st_raw.get("camera_ids") or ()),
                    "ambiguous_entity_ids": list(st_raw.get("ambiguous_entity_ids") or ()),
                    "relation_edges": list(st_raw.get("relation_edges") or ()),
                },
                eff_cur,
            )

        if query_name == "query_pixels":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.query_pixels(p.get("queries") or (), at_cursor=at_cur, expected_cursor=exp_cur)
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

        if query_name == "changes":
            bef = p.get("before_cursor")
            aft = p.get("after_cursor")
            roi_raw = p.get("roi")
            roi_spec = RoiChangeQuery.from_payload(roi_raw) if isinstance(roi_raw, Mapping) else None
            if bef is None and roi_spec is None:
                raise InvalidRequestError("changes requires before_cursor and/or roi=RoiChangeQuery(...)")

            out: dict[str, Any] = {
                "status": "ok",
                "before_cursor": bef,
                "after_cursor": aft,
                "entity_deltas": {},
                "changed_entity_ids": [],
                "unobserved_entity_ids": [],
                "moved_entity_ids": [],
                "appeared_entity_ids": [],
                "disappeared_entity_ids": [],
                "relation_edges_added": [],
                "relation_edges_removed": [],
                "warnings": [],
                "ephemeral_cursor_used": False,
                "reason": "ok",
                "roi_change": None,
                "metrics": {},
            }
            cur_hint: SceneCursor | None = None

            if bef is not None:
                diff = json_sanitize(
                    rt.compute_scene_delta(
                        bef,
                        aft,
                        entity_ids=p.get("entity_ids"),
                        translation_threshold_m=float(p.get("translation_threshold_m", 0.012)),
                        rotation_threshold_deg=float(p.get("rotation_threshold_deg", 8.0)),
                        lift_threshold_m=float(p.get("lift_threshold_m", 0.015)),
                    )
                )
                deltas = dict(diff.get("entity_deltas") or {})
                moved: list[str] = []
                appeared: list[str] = []
                disappeared: list[str] = []
                for d_eid, d_val in deltas.items():
                    dc = str((d_val or {}).get("delta_class", ""))
                    if dc in (
                        "translated",
                        "rotated",
                        "translated_and_rotated",
                        "lifted",
                        "placed_in",
                        "placed_on",
                        "removed_from",
                        "moved",
                        "shifted",
                    ):
                        moved.append(str(d_eid))
                    elif dc == "appeared":
                        appeared.append(str(d_eid))
                    elif dc in ("disappeared", "disappeared_observed_free"):
                        disappeared.append(str(d_eid))
                out.update(
                    {
                        "cursor": diff.get("after_cursor"),
                        "before_cursor": diff.get("before_cursor"),
                        "after_cursor": diff.get("after_cursor"),
                        "entity_deltas": deltas,
                        "changed_entity_ids": list(diff.get("changed_entity_ids") or ()),
                        "unobserved_entity_ids": list(diff.get("unobserved_entity_ids") or ()),
                        "moved_entity_ids": sorted(moved),
                        "appeared_entity_ids": sorted(appeared),
                        "disappeared_entity_ids": sorted(disappeared),
                        "relation_edges_added": list(diff.get("support_edges_added") or ())
                        + list(diff.get("containment_edges_added") or ()),
                        "relation_edges_removed": list(diff.get("support_edges_removed") or ())
                        + list(diff.get("containment_edges_removed") or ()),
                        "warnings": list(diff.get("warnings") or ()),
                        "ephemeral_cursor_used": bool(diff.get("ephemeral_cursor_used", False)),
                        "reason": str(diff.get("reason", "ok")),
                        "metrics": {"latency_ms": diff.get("latency_ms", 0.0)},
                    }
                )
                if isinstance(diff.get("after_cursor"), Mapping):
                    cur_hint = SceneCursor.from_any(diff["after_cursor"], default_scene_id=scene.scene_id)

            if roi_spec is not None:
                roi_res = self._normalize_envelope(
                    rt.assess_local_roi_change(
                        roi_spec.center_xyz_m,
                        roi_spec.radius_m,
                        before_cursor=bef,
                        after_cursor=aft,
                        camera_ids=roi_spec.camera_ids,
                        depth_change_threshold_m=roi_spec.depth_change_threshold_m,
                        appearance_change_threshold=roi_spec.appearance_change_threshold,
                        normal_change_threshold_deg=roi_spec.normal_change_threshold_deg,
                        min_visible_pixels=roi_spec.min_visible_pixels,
                        occluder_margin_m=roi_spec.occluder_margin_m,
                    ),
                    cur_hint or default_cur,
                )
                out["roi_change"] = roi_res
                if bef is None:
                    out["status"] = roi_res.get("status", "unknown")
                    out["cursor"] = roi_res.get("cursor")
                    out["before_cursor"] = roi_res.get("before_cursor")
                    out["after_cursor"] = roi_res.get("after_cursor")
                    out["reason"] = roi_res.get("reason", "ok")
                    if isinstance(roi_res.get("cursor"), Mapping):
                        cur_hint = SceneCursor.from_any(roi_res["cursor"], default_scene_id=scene.scene_id)
                elif not out["entity_deltas"] and roi_res.get("status") in ("changed", "unchanged", "unknown", "unavailable"):
                    out["status"] = roi_res["status"]

            return _wrap(out, cur_hint)

        if query_name == "check_clearance":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            rctx = self._resolve_robot_context(
                scene,
                at_cur,
                robot_id=str(p.get("robot_id", "default")),
                effector_id=str(p.get("effector_id", "default")),
            )
            q_obj = parse_clearance_query(p) if "query_kind" in p else SweptPathQuery.from_payload(p)

            if isinstance(q_obj, SweptPathQuery):
                if q_obj.tool_capsule is not None:
                    raw_cap = q_obj.tool_capsule
                    if isinstance(raw_cap, (list, tuple)) and raw_cap and isinstance(raw_cap[0], (Mapping, Capsule3D)):
                        cap: Any = [_coerce_capsule(c) for c in raw_cap]
                    else:
                        cap = _coerce_capsule(raw_cap)
                elif rctx.effector_spec is not None:
                    if rctx.effector_spec.tool_capsules_local:
                        cap = [_coerce_capsule(c) for c in rctx.effector_spec.tool_capsules_local]
                    else:
                        span = rctx.effector_spec.open_jaw_span_m or rctx.effector_spec.max_jaw_width_m or 0.06
                        cap = Capsule3D(
                            p0_local_m=(0.0, 0.0, 0.0),
                            p1_local_m=(0.0, 0.0, -float(rctx.effector_spec.wrist_to_tcp_m)),
                            radius_m=max(0.020, 0.5 * float(span)),
                        )
                else:
                    raise InvalidRequestError(
                        "SweptPathQuery requires tool_capsule or a registered RobotSpec "
                        "(via open_scene(robot=...) or writer.upsert_robot(...))"
                    )
                coerced_held: Any = q_obj.held_obb if isinstance(q_obj.held_obb, str) else _coerce_obb(q_obj.held_obb)
                eff_held_ids = tuple(
                    dict.fromkeys([*q_obj.held_entity_ids, *([rctx.held_entity_id] if rctx.held_entity_id else [])])
                )
                res = rt.check_swept_clearance(
                    q_obj.waypoints,
                    cap,
                    held_obb=coerced_held,
                    expected_cursor=exp_cur,
                    cursor=at_cur,
                    step_m=q_obj.step_m,
                    safety_margin_m=q_obj.safety_margin_m,
                    exclude_entity_ids=q_obj.exclude_entity_ids,
                    held_entity_ids=eff_held_ids,
                    held_exclusion_radius_m=q_obj.held_exclusion_radius_m,
                    exclude_initial_held_volume=q_obj.exclude_initial_held_volume,
                    exclude_initial_tool_volume=q_obj.exclude_initial_tool_volume,
                    held_obb_frame=q_obj.held_obb_frame,
                    auto_exclude_held_lifecycle=True,
                    unknown_policy=q_obj.unknown_policy,
                    min_observed_free_ratio=q_obj.min_observed_free_ratio,
                    ray_free_margin_m=q_obj.ray_free_margin_m,
                    exclude_support_plane_m=q_obj.exclude_support_plane_m,
                    support_plane_z_m=q_obj.support_plane_z_m,
                    robot_link_capsules_world=rctx.link_capsules_world,
                    exclude_goal_radius_m=q_obj.exclude_goal_radius_m,
                    exclude_target_xyz_m=q_obj.exclude_target_xyz_m,
                )
                return _wrap(res, at_cur)

            if isinstance(q_obj, CorridorQuery):
                eff_held_ids = tuple(
                    dict.fromkeys([*q_obj.held_entity_ids, *([rctx.held_entity_id] if rctx.held_entity_id else [])])
                )
                res = ev.assess_approach_clearance(
                    q_obj.start_xyz_m,
                    q_obj.target_xyz_m,
                    cursor=at_cur,
                    decision_ns=q_obj.decision_ns,
                    decision_clock_id=q_obj.decision_clock_id,
                    maximum_age_ns=q_obj.maximum_age_ns,
                    corridor_radius_m=q_obj.corridor_radius_m,
                    step_m=q_obj.step_m,
                    safety_margin_m=q_obj.safety_margin_m,
                    held_entity_ids=eff_held_ids,
                    exclude_entity_ids=q_obj.exclude_entity_ids,
                    held_obb=_coerce_obb(q_obj.held_obb),
                    held_exclusion_radius_m=q_obj.held_exclusion_radius_m,
                    auto_exclude_held_lifecycle=q_obj.auto_exclude_held_lifecycle,
                    robot_link_capsules_world=rctx.link_capsules_world,
                )
                return _wrap(res, at_cur)

            if isinstance(q_obj, ToolTipQuery):
                tool_ctr = q_obj.tool_center_xyz_m
                if tool_ctr is None and rctx.effector_state is not None:
                    tool_ctr = rctx.effector_state.position_xyz_m
                if tool_ctr is None:
                    raise InvalidRequestError(
                        "ToolTipQuery requires tool_center_xyz_m or a registered RobotState effector pose"
                    )
                jaw_span = q_obj.jaw_span_m
                if jaw_span is None and rctx.effector_state is not None and rctx.effector_state.jaw_width_m is not None:
                    jaw_span = rctx.effector_state.jaw_width_m
                if jaw_span is None and rctx.effector_spec is not None:
                    jaw_span = rctx.effector_spec.open_jaw_span_m or rctx.effector_spec.max_jaw_width_m
                jaw_axis = q_obj.jaw_axis_world
                if jaw_axis is None and rctx.effector_state is not None:
                    jaw_axis = rctx.effector_state.jaw_axis_world
                res = rt.verify_tool_tip_clearance(
                    tool_ctr,
                    cursor=at_cur,
                    expected_cursor=exp_cur,
                    camera_ids=q_obj.camera_ids,
                    patch_radius_px=q_obj.patch_radius_px,
                    surface_tol_m=q_obj.surface_tol_m,
                    free_gap_threshold_m=q_obj.free_gap_threshold_m,
                    occluder_tol_m=q_obj.occluder_tol_m,
                    min_valid_fraction=q_obj.min_valid_fraction,
                    prefer_camera_roles=q_obj.prefer_camera_roles,
                    foreground_occupancy_mode=q_obj.foreground_occupancy_mode,
                    jaw_span_m=jaw_span,
                    jaw_axis_world=jaw_axis,
                    min_foreground_pixels=q_obj.min_foreground_pixels,
                )
                return _wrap(res, at_cur)

            assert isinstance(q_obj, WholeArmTrajectoryQuery)
            res = rt.check_whole_arm_clearance(
                q_obj.link_capsule_frames,
                expected_cursor=exp_cur,
                cursor=at_cur,
                step_m=q_obj.step_m,
                safety_margin_m=q_obj.safety_margin_m,
                exclude_entity_ids=q_obj.exclude_entity_ids,
                unknown_policy=q_obj.unknown_policy,
                min_observed_free_ratio=q_obj.min_observed_free_ratio,
                ray_free_margin_m=q_obj.ray_free_margin_m,
                exclude_support_plane_m=q_obj.exclude_support_plane_m,
                support_plane_z_m=q_obj.support_plane_z_m,
                robot_link_capsules_world=rctx.link_capsules_world,
                exclude_goal_radius_m=q_obj.exclude_goal_radius_m,
                exclude_target_xyz_m=q_obj.exclude_target_xyz_m,
            )
            return _wrap(res, at_cur)

        if query_name == "propose_contacts":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            cmode = str(p.get("contact_mode", "auto") or "auto").strip().lower()
            if cmode not in CONTACT_MODES:
                raise InvalidRequestError(
                    f"Unsupported contact_mode {cmode!r}; expected one of {sorted(CONTACT_MODES)}"
                )
            rctx = self._resolve_robot_context(
                scene,
                at_cur,
                robot_id=str(p.get("robot_id", "default")),
                effector_id=str(p.get("effector_id", "default")),
            )
            base_g = rctx.effector_spec.to_gripper_spec() if rctx.effector_spec is not None else GripperSpec()
            raw_go = p.get("gripper_override")
            gripper = GripperSpec.from_payload(raw_go) if isinstance(raw_go, Mapping) else base_g

            base_r = (
                rctx.effector_spec.to_reach_spec(base_xy_m=rctx.base_xy_m)
                if rctx.effector_spec is not None
                else ReachCapabilitySpec(base_xy_m=rctx.base_xy_m)
            )
            raw_ro = p.get("reach_override")
            if isinstance(raw_ro, Mapping):
                ro_obj = ReachCapabilitySpec.from_payload(raw_ro)
                reach = ReachCapabilitySpec(
                    base_xy_m=ro_obj.base_xy_m if ro_obj.base_xy_m is not None else base_r.base_xy_m,
                    r_vertical_max_m=ro_obj.r_vertical_max_m if ro_obj.r_vertical_max_m is not None else base_r.r_vertical_max_m,
                    preferred_reach_range_m=(
                        ro_obj.preferred_reach_range_m
                        if ro_obj.preferred_reach_range_m is not None
                        else base_r.preferred_reach_range_m
                    ),
                    max_approach_tilt_rad=ro_obj.max_approach_tilt_rad,
                    open_jaw_span_m=ro_obj.open_jaw_span_m if ro_obj.open_jaw_span_m is not None else base_r.open_jaw_span_m,
                    finger_pad_length_m=ro_obj.finger_pad_length_m,
                    wrist_to_tcp_m=ro_obj.wrist_to_tcp_m,
                )
            else:
                reach = base_r

            open_jaw_span = gripper.open_jaw_span_m if gripper.open_jaw_span_m is not None else reach.open_jaw_span_m
            finger_pad_len = gripper.finger_pad_length_m if isinstance(raw_go, Mapping) else reach.finger_pad_length_m
            wrist_to_tcp = gripper.wrist_to_tcp_m if isinstance(raw_go, Mapping) else reach.wrist_to_tcp_m

            keep_upright = bool(p.get("keep_upright", False))
            max_tilt_rad = float(p["max_tilt_rad"]) if p.get("max_tilt_rad") is not None else None
            max_candidates = max(1, int(p.get("max_candidates", 8)))

            cf_cur = rt.resolve_full_observation_cursor(at_cur) if rt.is_ephemeral_cursor(at_cur) else at_cur
            cf, cf_ver = rt.resolve_clearance_field_for_cursor(cf_cur)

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

            entity_id = str(p["entity_id"])
            entity_obb = _coerce_obb(p.get("entity_obb"))
            res = aff.query_entity_affordances(
                entity_id,
                contact_mode=cmode,
                max_tilt_rad=max_tilt_rad,
                keep_upright=keep_upright,
                avoid_parts=tuple(p.get("avoid_parts", ())),
                part_regions_3d=p.get("part_regions_3d"),
                external_part_scores=p.get("external_part_scores"),
                cursor=at_cur,
                seed_world_xyz_m=p.get("seed_world_xyz_m"),
                max_jaw_width_m=gripper.max_jaw_width_m,
                finger_thickness_m=gripper.finger_thickness_m,
                min_grasp_depth_m=gripper.min_grasp_depth_m,
                min_support_clearance_m=0.008,
                approach_height_m=0.10,
                check_neighbor_clearance=True,
                clearance_field=cf,
                clearance_field_version=cf_ver,
                robot_link_capsules_world=rctx.link_capsules_world,
                entity_mask_by_camera=eff_entity_masks or None,
                entity_obb=entity_obb,
                support_plane_z_m=p.get("support_plane_z_m"),
                publish_anchors=False,
                base_xy_m=reach.base_xy_m,
                r_vertical_max_m=reach.r_vertical_max_m,
                preferred_reach_range_m=reach.preferred_reach_range_m,
                max_approach_tilt_rad=reach.max_approach_tilt_rad,
                open_jaw_span_m=open_jaw_span,
                finger_pad_length_m=finger_pad_len,
                wrist_to_tcp_m=wrist_to_tcp,
                push_target_xy_m=p.get("push_target_xy_m"),
            )
            env = _wrap(res, at_cur)
            if isinstance(env, dict):
                if "proposals" in env:
                    env["candidates"] = list(env.pop("proposals"))[:max_candidates]
                elif isinstance(env.get("candidates"), list):
                    env["candidates"] = env["candidates"][:max_candidates]
                if "best_proposal" in env:
                    env["best_candidate"] = env.pop("best_proposal")
                if env.get("best_candidate") is None and env.get("candidates"):
                    env["best_candidate"] = env["candidates"][0]
                if bool(p.get("include_grasp_geometry", False)):
                    gg_raw = ev.assess_grasp_geometry(
                        entity_id,
                        cursor=at_cur,
                        seed_world_xyz_m=p.get("seed_world_xyz_m"),
                        max_jaw_width_m=float(gripper.max_jaw_width_m if gripper.max_jaw_width_m is not None else 0.085),
                        finger_thickness_m=float(gripper.finger_thickness_m),
                        min_support_clearance_m=0.008,
                        approach_height_m=0.10,
                        entity_mask_by_camera=eff_entity_masks or None,
                        entity_obb=entity_obb,
                        support_plane_z_m=p.get("support_plane_z_m"),
                        base_xy_m=reach.base_xy_m,
                        r_vertical_max_m=reach.r_vertical_max_m,
                        preferred_reach_range_m=reach.preferred_reach_range_m,
                        max_approach_tilt_rad=reach.max_approach_tilt_rad,
                        open_jaw_span_m=open_jaw_span,
                        finger_pad_length_m=finger_pad_len,
                        wrist_to_tcp_m=wrist_to_tcp,
                        robot_link_capsules_world=rctx.link_capsules_world,
                    )
                    env["grasp_geometry"] = _wrap(gg_raw, at_cur)
            return env

        if query_name == "propose_drop_slots":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            rctx = self._resolve_robot_context(
                scene,
                at_cur,
                robot_id=str(p.get("robot_id", "default")),
                effector_id=str(p.get("effector_id", "default")),
            )
            cf, cf_ver = rt.resolve_clearance_field_for_cursor(at_cur)
            raw_spec = dict(p.get("spec") or {}) if isinstance(p.get("spec"), Mapping) else dict(p)
            region_id = str(p.get("region_id") or raw_spec.get("region_id") or "").strip()
            if not region_id:
                raise InvalidRequestError("propose_drop_slots requires a non-empty region_id")
            raw_spec["region_id"] = region_id
            spec = DropSlotQueryParams.from_payload(raw_spec)

            eff_item_eid = spec.item_entity_id
            eff_item_fp = spec.item_footprint_xy_m
            raw_item = p.get("item")
            if isinstance(raw_item, str) and raw_item.strip():
                eff_item_eid = raw_item.strip()
            elif isinstance(raw_item, (list, tuple)) and len(raw_item) == 2:
                eff_item_fp = (float(raw_item[0]), float(raw_item[1]))
            if eff_item_eid is None and eff_item_fp is None and rctx.held_entity_id is not None:
                eff_item_eid = rctx.held_entity_id

            eff_reach_bounds = (
                spec.reachable_xy_bounds_m if spec.reachable_xy_bounds_m is not None else rctx.reachable_xy_bounds_m
            )
            eff_reach_circles = (
                list(spec.reachable_circles_xy_m)
                if spec.reachable_circles_xy_m is not None
                else rctx.reachable_circles_xy_m
            )

            target_region_id = region_id
            free_space_payload: dict[str, Any] | None = None
            if spec.direction is not None:
                fs_sub = aff.find_free_space_in_subregion(
                    region_id,
                    spec.direction,
                    observer_camera_id=spec.observer_camera_id,
                    cursor=at_cur,
                    min_clearance_m=spec.min_clearance_m,
                    require_post_baseline=spec.require_post_baseline,
                )
                free_space_payload = _wrap(fs_sub, at_cur)
                sub_rid = f"{region_id}:{spec.direction}"
                if ev.region(sub_rid) is not None:
                    target_region_id = sub_rid
            elif spec.include_free_space:
                fs_reg = ev.find_free_space_in_region(
                    region_id,
                    cursor=at_cur,
                    min_clearance_m=spec.min_clearance_m,
                    require_post_baseline=spec.require_post_baseline,
                    packing_slots=spec.max_slots,
                )
                free_space_payload = _wrap(fs_reg, at_cur)

            res = ev.propose_drop_slots(
                target_region_id,
                item_footprint_xy_m=eff_item_fp,
                item_entity_id=eff_item_eid,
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
                robot_link_capsules_world=rctx.link_capsules_world,
                reachable_xy_bounds_m=eff_reach_bounds,
                reachable_circles_xy_m=eff_reach_circles,
            )
            env = _wrap(res, at_cur)
            if isinstance(env, dict) and free_space_payload is not None:
                env["free_space"] = free_space_payload
            return env

        if query_name == "query_articulation":
            at_cur, _ = self._resolve_read_cursors(scene, p)
            rctx = self._resolve_robot_context(
                scene,
                at_cur,
                robot_id=str(p.get("robot_id", "default")),
            )
            bef_cur = self._parse_optional_cursor(p.get("before_cursor"), default_scene_id=scene.scene_id)
            res = aff.query_articulation(
                str(p["fixture_id"]),
                kind=str(p.get("kind", "auto")),
                hinge_xyz_m=p.get("hinge_xyz_m"),
                axis_xyz=p.get("axis_xyz"),
                before_cursor=bef_cur,
                cursor=at_cur,
                closed_threshold_rad=float(p.get("closed_threshold_rad", 0.14)),
                open_threshold_rad=float(p.get("open_threshold_rad", 0.45)),
                max_opening_angle_rad=float(p.get("max_opening_angle_rad", 2.4)),
                closed_threshold_m=float(p.get("closed_threshold_m", 0.025)),
                open_threshold_m=float(p.get("open_threshold_m", 0.080)),
                max_travel_m=float(p.get("max_travel_m", 0.45)),
                camera_ids=p.get("camera_ids"),
                publish_anchors=False,
                robot_link_capsules_world=rctx.link_capsules_world,
            )
            return _wrap(res, at_cur)

        if query_name == "verify":
            chk = parse_verification_check(p)
            kind = str(p.get("kind", "")).strip().lower()
            at_cur: SceneCursor | None = None
            raw_res: Any = None
            robot_id = str(p.get("robot_id", "default"))
            effector_id = str(p.get("effector_id", "default"))

            if isinstance(chk, ContactCheck):
                at_cur, exp_cur = self._resolve_read_cursors(scene, p)
                raw_res = rt.verify_contact(
                    _coerce_contact(chk.contact),
                    surface_tol_m=chk.surface_tol_m,
                    free_margin_m=chk.free_margin_m,
                    expected_cursor=exp_cur,
                    cursor=at_cur,
                )
            elif isinstance(chk, RelocationCheck):
                at_cur, _ = self._resolve_read_cursors(scene, p)
                rctx = self._resolve_robot_context(scene, at_cur, robot_id=robot_id, effector_id=effector_id)
                raw_res = ev.verify_relocation(
                    chk.entity_id,
                    region_id=chk.region_id,
                    target_xyz_m=chk.target_xyz_m,
                    before_cursor=self._parse_optional_cursor(chk.before_cursor, default_scene_id=scene.scene_id),
                    cursor=at_cur,
                    min_added_volume_cm3=chk.min_added_volume_cm3,
                    allow_cross_id_association=chk.allow_cross_id_association,
                    robot_link_capsules_world=rctx.link_capsules_world,
                )
            elif isinstance(chk, StabilityCheck):
                at_cur, _ = self._resolve_read_cursors(scene, p)
                rctx = self._resolve_robot_context(scene, at_cur, robot_id=robot_id, effector_id=effector_id)
                raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
                raw_res = ev.verify_receptacle_stability(
                    region_id=chk.region_id,
                    entity_id=chk.entity_id,
                    robot_link_capsules_world=rctx.link_capsules_world,
                    mask_bool_hw=p.get("mask_bool_hw"),
                    camera_id=chk.camera_id,
                    mask_hints=raw_masks,
                    displacement_threshold_m=chk.displacement_threshold_m,
                    min_visible_envelope_fraction=chk.min_visible_envelope_fraction,
                    min_extent_consistency_ratio=chk.min_extent_consistency_ratio,
                    cursor=at_cur,
                )
            elif isinstance(chk, ContainmentCheck):
                at_cur, _ = self._resolve_read_cursors(scene, p)
                raw_res = ev.assess_region_containment(
                    chk.entity_id,
                    region_id=chk.region_id,
                    cursor=at_cur,
                    compare_against_cursor=self._parse_optional_cursor(chk.compare_against_cursor, default_scene_id=scene.scene_id),
                    decision_ns=chk.decision_ns,
                    decision_clock_id=chk.decision_clock_id,
                    maximum_age_ns=chk.maximum_age_ns,
                    require_post_baseline=chk.require_post_baseline,
                    supersedes_revision=chk.supersedes_revision,
                )
            elif isinstance(chk, GraspRetentionCheck):
                at_cur, _ = self._resolve_read_cursors(scene, p)
                rctx = self._resolve_robot_context(scene, at_cur, robot_id=robot_id, effector_id=effector_id)
                ref_pose = chk.reference_pose_xyz_m
                if ref_pose is None and rctx.effector_state is not None:
                    ref_pose = rctx.effector_state.position_xyz_m
                raw_res = ev.assess_grasp_retention(
                    chk.entity_id,
                    reference_id=str(chk.reference_id or effector_id),
                    reference_pose_xyz_m=ref_pose,
                    region_id=chk.region_id,
                    cursor=at_cur,
                    compare_against_cursor=self._parse_optional_cursor(chk.compare_against_cursor, default_scene_id=scene.scene_id),
                    decision_ns=chk.decision_ns,
                    decision_clock_id=chk.decision_clock_id,
                    maximum_age_ns=chk.maximum_age_ns,
                )
            elif isinstance(chk, SeparationCheck):
                at_cur, _ = self._resolve_read_cursors(scene, p)
                rctx = self._resolve_robot_context(scene, at_cur, robot_id=robot_id, effector_id=effector_id)
                ref_pose = chk.reference_pose_xyz_m
                if ref_pose is None and rctx.effector_state is not None:
                    ref_pose = rctx.effector_state.position_xyz_m
                raw_res = ev.assess_entity_separation(
                    chk.entity_id,
                    reference_id=str(chk.reference_id or effector_id),
                    reference_pose_xyz_m=ref_pose,
                    region_id=chk.region_id,
                    cursor=at_cur,
                    compare_against_cursor=self._parse_optional_cursor(chk.compare_against_cursor, default_scene_id=scene.scene_id),
                    decision_ns=chk.decision_ns,
                    decision_clock_id=chk.decision_clock_id,
                    maximum_age_ns=chk.maximum_age_ns,
                    supersedes_revision=chk.supersedes_revision,
                )
            elif isinstance(chk, LiftEvacuationCheck):
                aft_cur = self._parse_optional_cursor(chk.after_cursor, default_scene_id=scene.scene_id)
                tool_after = chk.tool_center_after_xyz_m
                if tool_after is None and chk.wrist_camera_id is not None:
                    rctx = self._resolve_robot_context(scene, aft_cur, robot_id=robot_id, effector_id=effector_id)
                    if rctx.effector_state is not None:
                        tool_after = rctx.effector_state.position_xyz_m
                raw_res = rt.verify_lift_evacuation(
                    chk.reference_point_xyz_m,
                    before_cursor=chk.before_cursor,
                    after_cursor=chk.after_cursor,
                    camera_ids=chk.camera_ids,
                    fixed_camera_roles=chk.fixed_camera_roles,
                    wrist_camera_id=chk.wrist_camera_id,
                    tool_center_after_xyz_m=tool_after,
                    patch_radius_px=chk.patch_radius_px,
                    evacuation_threshold_m=chk.evacuation_threshold_m,
                    stay_tolerance_m=chk.stay_tolerance_m,
                    occlusion_threshold_m=chk.occlusion_threshold_m,
                    min_valid_fraction=chk.min_valid_fraction,
                )
            elif isinstance(chk, SurfaceContinuityCheck):
                at_cur, _ = self._resolve_read_cursors(scene, p)
                raw_res = ev.assess_surface_continuity(
                    chk.entity_id,
                    cursor=at_cur,
                    decision_ns=chk.decision_ns,
                    decision_clock_id=chk.decision_clock_id,
                    maximum_age_ns=chk.maximum_age_ns,
                )

            norm = _wrap(raw_res, at_cur, default_status="unknown")
            st = str(norm.get("status", "unknown")) if isinstance(norm, Mapping) else "unknown"
            passed_map = {
                "contact": st in ("expected_surface_contact", "consistent_free_motion"),
                "relocation": st in ("verified", "yes"),
                "receptacle_stability": st == "stable",
                "containment": st == "yes",
                "grasp_retention": st == "yes",
                "separation": st == "yes",
                "lift_evacuation": st == "observed_free",
                "surface_continuity": st == "stationary",
            }
            passed = bool(passed_map.get(kind, False))
            raw_conf = norm.get("confidence") if isinstance(norm, Mapping) else None
            if raw_conf is None and isinstance(norm, Mapping):
                raw_conf = (norm.get("metrics") or {}).get("confidence")
            conf = float(raw_conf) if raw_conf is not None else (1.0 if passed else 0.0)
            details = (
                {
                    k: v
                    for k, v in norm.items()
                    if k not in ("cursor", "status", "reason", "reobservation_hint", "metrics", "protocol_version")
                }
                if isinstance(norm, Mapping)
                else {}
            )
            return _wrap(
                {
                    "cursor": norm.get("cursor") if isinstance(norm, Mapping) else default_cur.to_dict(),
                    "status": st,
                    "kind": kind,
                    "passed": passed,
                    "confidence": conf,
                    "reason": str(norm.get("reason", "")) if isinstance(norm, Mapping) else "",
                    "details": details,
                    "reobservation_hint": norm.get("reobservation_hint") if isinstance(norm, Mapping) else None,
                    "metrics": dict(norm.get("metrics") or {}) if isinstance(norm, Mapping) else {},
                },
                at_cur,
            )

        if query_name == "measure_precision":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            pq = parse_precision_query(p)

            if isinstance(pq, ForegroundQuery):
                res = rt.extract_bimodal_foreground(
                    pq.roi_center_xyz_m,
                    pq.radius_m,
                    expected_cursor=exp_cur,
                    cursor=at_cur,
                    camera_ids=pq.camera_ids,
                    min_separation_m=pq.min_separation_m,
                    min_foreground_pixels=pq.min_foreground_pixels,
                    occluder_margin_m=pq.occluder_margin_m,
                )
                norm = _wrap(res, at_cur)
                return _wrap(
                    {
                        "cursor": norm.get("cursor"),
                        "status": norm.get("status", "ok"),
                        "kind": "foreground",
                        "foreground": norm,
                        "feature": None,
                        "alignment": None,
                        "reason": norm.get("reason", "ok"),
                        "metrics": dict(norm.get("metrics") or {}),
                    },
                    at_cur,
                )

            if isinstance(pq, PrecisionFeatureQuery):
                res = rt.measure_precision_feature(
                    pq.roi_center_xyz_m,
                    pq.radius_m,
                    expected_kind=pq.expected_kind,
                    expected_cursor=exp_cur,
                    cursor=at_cur,
                    camera_ids=pq.camera_ids,
                    min_separation_m=pq.min_separation_m,
                )
                if res is None:
                    return _wrap(
                        {
                            "cursor": (at_cur or rt.snapshot().cursor).to_dict(),
                            "status": "unavailable",
                            "kind": "feature",
                            "foreground": None,
                            "feature": None,
                            "alignment": None,
                            "reason": "no_precision_feature_detected",
                            "metrics": {},
                        },
                        at_cur,
                    )
                norm = _wrap(res, at_cur)
                return _wrap(
                    {
                        "cursor": norm.get("cursor"),
                        "status": norm.get("status", "ok"),
                        "kind": "feature",
                        "foreground": None,
                        "feature": norm,
                        "alignment": None,
                        "reason": norm.get("reason", "ok"),
                        "metrics": dict(norm.get("metrics") or {}),
                    },
                    at_cur,
                )

            assert isinstance(pq, MatingAlignmentQuery)
            male = _coerce_precision_feature(pq.male_pose_or_feature)
            female_raw = pq.female_feature_or_roi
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
            contact = _coerce_contact(pq.contact_receipt) if pq.contact_receipt is not None else None
            res = rt.assess_mating_alignment(
                male,
                female,
                expected_cursor=exp_cur,
                cursor=at_cur,
                max_radial_error_m=pq.max_radial_error_m,
                max_tilt_deg=pq.max_tilt_deg,
                target_insertion_depth_m=pq.target_insertion_depth_m,
                depth_tolerance_m=pq.depth_tolerance_m,
                contact_receipt=contact,
                female_expected_kind=pq.female_expected_kind,
                occluder_margin_m=pq.occluder_margin_m,
                stationary_anchor_shift_tol_m=pq.stationary_anchor_shift_tol_m,
            )
            norm = _wrap(res, at_cur)
            return _wrap(
                {
                    "cursor": norm.get("cursor"),
                    "status": norm.get("status", "unknown"),
                    "kind": "alignment",
                    "foreground": None,
                    "feature": None,
                    "alignment": norm,
                    "reason": norm.get("reason", "ok"),
                    "metrics": dict(norm.get("metrics") or {}),
                },
                at_cur,
            )

        raise InvalidRequestError(f"Unknown query: {query_name!r}")

    # ------------------------------------------------------------------
    # Plane 3: Human Viewer / Projection Dispatch
    # ------------------------------------------------------------------

    def dispatch_view(self, scene_id: str, view_name: str, payload: Mapping[str, Any] | None = None) -> Any:
        scene = self._get_scene(scene_id)
        p = dict(payload or {})
        rt = scene.runtime
        default_cur = rt.snapshot().cursor

        def _wrap_view(res: Any, cur_hint: SceneCursor | None = None) -> Any:
            return self._normalize_envelope(res, cur_hint or default_cur)

        if view_name == "snapshot":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            return _wrap_view(rt.snapshot_dict(cursor=at_cur, expected_cursor=exp_cur), at_cur)

        if view_name == "surfels":
            _, exp_cur = self._resolve_read_cursors(scene, p)
            return _wrap_view(rt.surfels_payload(expected_cursor=exp_cur))

        if view_name == "surface_target_view":
            _, exp_cur = self._resolve_read_cursors(scene, p)
            res = rt.surface_target_view(str(p["entity_id"]))
            if exp_cur is not None and SceneCursor.from_any(res["cursor"]) != exp_cur:
                raise RevisionConflict("Scene changed while fetching surface target view", cursor=rt.snapshot().cursor)
            return _wrap_view(res)

        if view_name == "views_metadata":
            at_cur, exp_cur = self._resolve_read_cursors(scene, p)
            return _wrap_view(rt.get_views_metadata(cursor=at_cur, expected_cursor=exp_cur), at_cur)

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
            return _wrap_view(res, at_cur)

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
