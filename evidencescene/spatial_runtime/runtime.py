"""Core EvidenceSceneRuntime façade composing perception, retention, volumetric, and tracking mixins."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from evidencescene.observability.factor_graph_observability import (
    evaluate_schur_observability_gate,
)
from evidencescene.spatial_runtime.ingest_pipeline import IngestPipelineMixin
from evidencescene.spatial_runtime.region_ops import RegionOpsMixin
from evidencescene.spatial_runtime.rgbd_pool import RgbdPoolMixin
from evidencescene.spatial_runtime.robot_ops import RobotOpsMixin
from evidencescene.spatial_runtime.serialization import SerializationObservabilityMixin
from evidencescene.spatial_runtime.tracking_ops import TrackingVoMixin
from evidencescene.spatial_runtime.types import _normalize_se3
from evidencescene.spatial_runtime.verification_ops import VerificationLifecycleMixin
from evidencescene.spatial_runtime.volumetric_queries import VolumetricQueriesMixin
from evidencescene.spatial_state import SceneCursor, SceneStore
from evidencescene.surface.measured_mesh import SurfaceMeshConfig
from evidencescene.surface.object_surface_fusion import RevisableSurfelMap
from evidencescene.surface.persistent_static_surface import (
    PersistentPlanarSurfaceConfig,
    PersistentPlanarSurfaceReconstructor,
)
from evidencescene.volumetric import (
    DynamicTracker4D,
    RgbdVisualOdometryAdapter,
    VolumetricClearanceField,
)


class EvidenceSceneRuntime(
    RgbdPoolMixin,
    RobotOpsMixin,
    IngestPipelineMixin,
    SerializationObservabilityMixin,
    VerificationLifecycleMixin,
    VolumetricQueriesMixin,
    TrackingVoMixin,
    RegionOpsMixin,
):
    """Stateful spatial runtime managing perception ingestion, retention, volumetric queries, and 4D tracking."""

    def __init__(
        self,
        frame_id: str = "sim_world",
        *,
        scene_id: str | None = None,
        initial_epoch: int = 0,
        voxel_size_m: float = 0.009,
        max_points: int = 4200,
        planar_cell_size_m: float = 0.020,
        max_retained_rgbd_revisions: int = 32,
        max_retained_rgbd_bytes: int = 96 * 1024 * 1024,
        max_retained_rgbd_window_ns: int | None = None,
        max_pinned_cursors: int = 8,
    ) -> None:
        self._frame_id = str(frame_id)
        self._voxel_size_m = float(voxel_size_m)
        self._max_points = int(max_points)
        self._max_retained_rgbd_revisions = max(1, int(max_retained_rgbd_revisions))
        self._max_pinned_cursors = max(1, int(max_pinned_cursors))
        if type(max_retained_rgbd_bytes) is not int or max_retained_rgbd_bytes <= 0:
            raise ValueError("max_retained_rgbd_bytes must be a positive integer")
        if max_retained_rgbd_window_ns is not None and (
            type(max_retained_rgbd_window_ns) is not int or max_retained_rgbd_window_ns < 0
        ):
            raise ValueError("max_retained_rgbd_window_ns must be None or a non-negative integer")
        self._max_retained_rgbd_bytes = int(max_retained_rgbd_bytes)
        self._max_retained_rgbd_window_ns = max_retained_rgbd_window_ns
        # Strict lock acquisition order: _mapping_lock -> _vo_lock -> _tracking_lock -> _lock
        self._mapping_lock = threading.RLock()
        self._vo_lock = threading.RLock()
        self._tracking_lock = threading.RLock()
        self._lock = threading.RLock()
        self._store = SceneStore(self._frame_id, scene_id=scene_id, initial_epoch=initial_epoch)
        self._planar_cfg = PersistentPlanarSurfaceConfig(
            mesh=SurfaceMeshConfig(
                cell_size_m=float(planar_cell_size_m),
                maximum_edge_m=float(planar_cell_size_m) * 2.5,
                maximum_plane_residual_m=0.014,
                maximum_normal_step_m=0.014,
                minimum_support=16,
            ),
            min_observations_to_commit=1,
            weighting_mode="sensor_physics",
            enable_free_space_carving=False,
        )
        self._planar = PersistentPlanarSurfaceReconstructor(config=self._planar_cfg)
        self._clearance_field = VolumetricClearanceField(
            voxel_size_m=min(0.008, float(voxel_size_m)),
            max_retained_versions=self._max_retained_rgbd_revisions,
        )
        self._tracker_4d = DynamicTracker4D()
        self._vo_adapter = RgbdVisualOdometryAdapter(schur_gate_fn=evaluate_schur_observability_gate)
        self._last_support_plane_z_m: float = 0.0
        self._last_support_planes: tuple[dict[str, Any], ...] = ()
        self._support_planes_by_cursor: dict[tuple[int, int], tuple[float, tuple[dict[str, Any], ...]]] = {}
        self._geom_epoch = 1
        self._geom_version = 0
        self._ingest_seq = 0
        self._next_entity_seq = 0
        self._published_entity_xyz: dict[str, tuple[float, float, float]] = {}
        self._entity_measured_primitives: dict[str, dict[str, Any]] = {}
        self._pinned_assessments: dict[str, dict[str, Any]] = {}
        self._assessment_sequence = 0
        self._source_tag = "evidencescene.runtime"
        self._concurrency_counters: dict[str, int] = {
            "mapping_commits": 0,
            "track_commits": 0,
            "vo_alignments": 0,
            "mapping_rebased_commits": 0,
            "track_rebased_commits": 0,
            "revision_conflicts": 0,
            "stale_mapping_dropped": 0,
            "stale_tracking_dropped": 0,
            "vo_abstained_drops": 0,
            "evicted_auto_entities": 0,
        }
        self._clear_observation_metadata()


    def _clear_observation_metadata(self) -> None:
        self._last_clock_id = "evidencescene-clock"
        self._last_obs_ns = 0
        self._last_mapping_obs_ns_by_clock: dict[str, int] = {}
        self._last_track_obs_ns_by_clock: dict[str, int] = {}
        self._seen_source_observation_ids: set[str] = set()
        self._last_wall_ms = 0.0
        self._last_cameras: list[dict[str, Any]] = []
        self._last_cameras_used: list[str] = []
        self._last_surfels: list[list[float]] | None = []
        self._last_surfels_raw: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._last_corroborated = 0
        self._last_total_surfels = 0
        self._last_rig_observability: dict[str, Any] = {
            "status": "unknown",
            "rank": 0,
            "required_rank": 6,
            "min_translational_sv": None,
            "condition_number": None,
            "reason": "no_observations",
            "detail": "No calibrated RGB-D observations ingested yet.",
        }
        self._last_ray_views: list[Any] = []
        self._last_camera_views: dict[str, Any] = {}
        self._last_volumetric_views: list[CalibratedViewAdapter] = []
        self._vo_last_ref_cursor: SceneCursor | None = None
        self._last_vo_epoch_bridge: dict[str, Any] | None = None
        self._prev_epoch_vo_ref_views: list[CalibratedViewAdapter] = []
        self._prev_epoch_vo_dyn: dict[str, Any] = {}
        self._epoch_fixture_snapshots: dict[int, dict[str, Any]] = {}
        self._last_robot_link_capsules_world: tuple[Capsule3D, ...] = ()
        # Deduplicated, reference-counted RGB-D history ring buffer bounded by count, bytes, and time window
        self._rgbd_views_by_cursor: dict[tuple[int, int], dict[str, Any]] = {}
        self._rgbd_meta_by_cursor: dict[tuple[int, int], tuple[int, dict[str, int]]] = {}
        self._rgbd_record_meta_by_cursor: dict[tuple[int, int], dict[str, Any]] = {}
        self._rgbd_view_order: deque[tuple[int, int]] = deque()
        self._rgbd_buf_pool: dict[int, dict[str, Any]] = {}
        self._rgbd_buf_by_sig: dict[tuple[Any, ...], list[int]] = {}
        self._rgbd_buf_seq = 0
        self._retained_rgbd_bytes = 0
        self._rgbd_evicted_revisions = 0
        self._rgbd_evicted_for_count = 0
        self._rgbd_evicted_for_bytes = 0
        self._rgbd_evicted_for_window = 0
        self._rgbd_shared_hits = 0
        self._rgbd_total_stored_obs = 0
        self._rgbd_evicted_any = False
        self._pinned_cursors: dict[tuple[int, int], dict[str, Any]] = {}
        self._ephemeral_cursor_keys: set[tuple[int, int]] = set()
        self._evidence_source = "unknown"


    @property
    def store(self) -> SceneStore:
        return self._store


    @property
    def scene_id(self) -> str:
        return self._store.scene_id


    @property
    def frame_id(self) -> str:
        return self._frame_id


    @property
    def clearance_field(self) -> VolumetricClearanceField:
        return self._clearance_field


    @property
    def tracker_4d(self) -> DynamicTracker4D:
        return self._tracker_4d


    @property
    def vo_adapter(self) -> RgbdVisualOdometryAdapter:
        return self._vo_adapter


    def _advance_entity_seq_locked(self, entity_ids: Any) -> None:
        nxt = self._next_entity_seq
        for raw_eid in entity_ids:
            eid = str(raw_eid)
            for pfx in ("obj_", "res_"):
                if eid.startswith(pfx):
                    tail = eid[len(pfx):]
                    if tail.isdigit():
                        cand = int(tail) + 1
                        if cand > nxt:
                            nxt = cand
        self._next_entity_seq = nxt


    def reset(
        self,
        *,
        reason: str = "explicit_reset",
        epoch_transform_4x4: Any | None = None,
        preserve_fixtures: bool | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically advance scene epoch and clear persistent surface + assessment caches.

        When advancing across a mobile-base / VO epoch boundary (admitted ``align_vo_frame``,
        explicit ``epoch_transform_4x4``, ``preserve_fixtures=True``, or base-move ``reason``),
        automatically preserves and rigidly transforms registered revolute/prismatic fixtures
        into the new epoch frame (or marks them ``epoch_reset_vo_abstained`` for fast re-anchoring
        if VO abstained).
        """
        with self._mapping_lock, self._vo_lock, self._tracking_lock, self._lock:
            old_head = self._store.snapshot()
            if expected_cursor is not None:
                self._require_cursor(old_head, expected_cursor)
            old_epoch = int(old_head.cursor.epoch)
            next_epoch = old_epoch + 1
            old_rev = dict(self._store.revolute_baselines)
            old_pri = dict(self._store.prismatic_baselines)
            old_vo_views = list(self._last_volumetric_views)
            if not old_vo_views and self._last_camera_views:
                old_vo_views = self._to_volumetric_views(self._last_camera_views) or []
            old_dyn = dict(old_head.entity_states_3d)
            bridge = self._last_vo_epoch_bridge
            bridge_matches = bridge is not None and int(bridge.get("epoch", -1)) == old_epoch
            reason_l = str(reason or "").strip().lower()
            is_base_move_reason = any(
                tok in reason_l for tok in ("move_base", "base_move", "station", "vo", "relocat", "transit", "advance")
            )
            if preserve_fixtures is not None:
                keep_fixtures = bool(preserve_fixtures)
            else:
                keep_fixtures = bool(epoch_transform_4x4 is not None or bridge_matches or is_base_move_reason)

            fixture_bridge_status = "cleared"
            preserved_fixture_ids: list[str] = []
            pre_rev: dict[str, Any] = {}
            pre_pri: dict[str, Any] = {}
            pending_vo_views: list[Any] = []
            pending_vo_dyn: dict[str, Any] = {}
            pending_ep_snap: dict[str, Any] | None = None
            if keep_fixtures and (old_rev or old_pri):
                if epoch_transform_4x4 is not None:
                    T_exp = _normalize_se3(epoch_transform_4x4)
                    pre_rev, pre_pri = self._transform_fixture_baselines_se3(
                        old_rev, old_pri, T_exp, next_epoch, vo_aligned=True
                    )
                    fixture_bridge_status = "transformed_explicit_se3"
                    preserved_fixture_ids = sorted(set(pre_rev.keys()) | set(pre_pri.keys()))
                elif bridge_matches and bridge is not None and bool(bridge.get("admitted")) and bridge.get("T_new_from_old") is not None:
                    pre_rev, pre_pri = self._transform_fixture_baselines_se3(
                        old_rev, old_pri, bridge["T_new_from_old"], next_epoch, vo_aligned=True
                    )
                    pending_vo_views = old_vo_views
                    pending_vo_dyn = old_dyn
                    pending_ep_snap = {
                        "old_rev": old_rev,
                        "old_pri": old_pri,
                        "vo_camera_id": bridge.get("camera_id"),
                        "T_old_from_cam": bridge.get("T_old_from_cam"),
                        "T_in_vo": bridge.get("T_in"),
                        "vo_abstained": False,
                        "refined": False,
                    }
                    fixture_bridge_status = "transformed_vo_admitted"
                    preserved_fixture_ids = sorted(set(pre_rev.keys()) | set(pre_pri.keys()))
                else:
                    pre_rev, pre_pri = self._mark_fixture_baselines_vo_abstained(old_rev, old_pri, next_epoch)
                    pending_vo_views = old_vo_views
                    pending_vo_dyn = old_dyn
                    pending_ep_snap = {
                        "old_rev": old_rev,
                        "old_pri": old_pri,
                        "vo_abstained": True,
                        "refined": False,
                    }
                    fixture_bridge_status = "epoch_reset_vo_abstained"
                    preserved_fixture_ids = sorted(set(pre_rev.keys()) | set(pre_pri.keys()))

            snap = self._store.reset(
                old_head.cursor,
                preserved_revolute_baselines=pre_rev or None,
                preserved_prismatic_baselines=pre_pri or None,
            )
            new_epoch = int(snap.cursor.epoch)
            self._planar.reset(reason=reason)
            self._clearance_field.reset()
            self._tracker_4d.reset()
            self._vo_adapter.reset()
            self._last_support_plane_z_m = 0.0
            self._last_support_planes = ()
            self._support_planes_by_cursor.clear()
            self._geom_epoch += 1
            self._geom_version = 0
            self._next_entity_seq = 0
            self._pinned_assessments.clear()
            self._published_entity_xyz.clear()
            self._entity_measured_primitives.clear()
            self._clear_observation_metadata()
            self._last_vo_epoch_bridge = None
            self._prev_epoch_vo_ref_views = pending_vo_views
            self._prev_epoch_vo_dyn = pending_vo_dyn
            if pending_ep_snap is not None:
                self._epoch_fixture_snapshots[new_epoch] = pending_ep_snap
            elif not keep_fixtures:
                self._epoch_fixture_snapshots.clear()

            return {
                "status": "reset",
                "reason": reason,
                "cursor": self._cursor_dict(snap.cursor),
                "preserved_fixtures": preserved_fixture_ids,
                "fixture_bridge_status": fixture_bridge_status,
            }

