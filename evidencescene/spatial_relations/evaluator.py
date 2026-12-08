"""Core SpatialRelationEvaluator façade composing domain query mixins over SceneStore."""

from __future__ import annotations

from collections import deque
import math
from time import monotonic_ns
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.containment import ContainmentMixin
from evidencescene.spatial_relations.continuity import ContinuityMixin
from evidencescene.spatial_relations.drop_slots import DropSlotsMixin
from evidencescene.spatial_relations.geometry import (
    _normalize_station_xyyaw,
    compute_lab_signature,
    estimate_support_plane_z,
    infer_workspace_bounds_xy,
    lab_appearance_similarity,
)
from evidencescene.spatial_relations.grasp_and_approach import GraspApproachMixin
from evidencescene.spatial_relations.lifecycle import LifecycleRoiMixin
from evidencescene.spatial_relations.receptacles import ReceptacleRegistryMixin
from evidencescene.spatial_relations.relocation_stability import RelocationStabilityMixin
from evidencescene.spatial_relations.types import (
    BoundEntitySurface,
    FreshnessAudit,
    ReceptacleModel3D,
    RegionInteriorMemory3D,
    SurfaceCluster3D,
    SupportingObservation,
    WorkspaceRegion3D,
    _PublishedRevisionRecord,
)
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    MeasuredAffordanceAnchor,
    ObservationFreshness,
    RegisteredDepth,
    RevisionConflict,
    SceneCursor,
    SceneStore,
    SemanticObservation,
    SpatialSnapshot,
    observation_freshness,
)


class SpatialRelationEvaluator(
    ReceptacleRegistryMixin,
    ContainmentMixin,
    DropSlotsMixin,
    RelocationStabilityMixin,
    GraspApproachMixin,
    ContinuityMixin,
    LifecycleRoiMixin,
):
    """Generic revisioned 3D spatial-relation and continuity evaluator over ``SceneStore``."""

    def __init__(
        self,
        scene_id: str | None = None,
        *,
        store: SceneStore | None = None,
        runtime: Any | None = None,
        workspace_bounds_xy_m: tuple[float, float, float, float] | None = None,
        patch_radius: int = 4,
        color_tolerance: float = 4.0,
        depth_tolerance_m: float = 0.005,
        max_retained_revisions: int = 64,
    ) -> None:
        if store is not None:
            self.store = store
        elif runtime is not None and hasattr(runtime, "store"):
            self.store = runtime.store
        else:
            self.store = SceneStore(str(scene_id) if scene_id is not None else "world")
        self.scene_id = str(scene_id) if scene_id is not None else self.store.scene_id
        self._runtime = runtime
        self._explicit_workspace_bounds = workspace_bounds_xy_m
        self.patch_radius = int(patch_radius)
        self.color_tolerance = float(color_tolerance)
        self.depth_tolerance_m = float(depth_tolerance_m)
        self.freshness_audit = FreshnessAudit()
        self._max_retained_revisions = max(1, int(max_retained_revisions))
        self._history_verdicts: deque[SpatialRelationVerdict] = deque(maxlen=2048)
        self._history_epoch: int = int(self.store.snapshot().cursor.epoch)

    def clear_local_caches(self) -> None:
        """Clear epoch-local verdict history and freshness audit counters."""
        self._history_verdicts.clear()
        self.freshness_audit = FreshnessAudit()
        self._history_epoch = int(self.store.snapshot().cursor.epoch)

    def _sync_local_epoch(self) -> None:
        cur_ep = int(self.store.snapshot().cursor.epoch)
        if cur_ep != self._history_epoch:
            self._history_verdicts.clear()
            self.freshness_audit = FreshnessAudit()
            self._history_epoch = cur_ep


    @staticmethod
    def _coerce_cursor(cursor: SceneCursor | Mapping[str, Any]) -> SceneCursor:
        if isinstance(cursor, SceneCursor):
            return cursor
        return SceneCursor(str(cursor["scene_id"]), int(cursor["epoch"]), int(cursor["revision"]))


    @property
    def _regions(self) -> Mapping[str, WorkspaceRegion3D]:
        return self.store._aux_regions


    @property
    def _receptacles(self) -> Mapping[str, ReceptacleModel3D]:
        return self.store._aux_receptacles


    @property
    def _region_baseline_heightfields(self) -> Mapping[str, tuple[np.ndarray, np.ndarray]]:
        return self.store._aux_region_baseline_heightfields


    @property
    def _region_cursor_baselines(self) -> dict[tuple[str, int, int], dict[str, Any]]:
        return self.store._aux_region_cursor_baselines


    @property
    def _region_interiors(self) -> Mapping[str, RegionInteriorMemory3D]:
        return self.store._aux_region_interiors


    @property
    def _bound_entities(self) -> Mapping[str, BoundEntitySurface]:
        return self.store._aux_bound_entities


    @property
    def _baseline_clusters(self) -> list[SurfaceCluster3D]:
        return self.store._aux_baseline_clusters


    @_baseline_clusters.setter
    def _baseline_clusters(self, value: Sequence[SurfaceCluster3D]) -> None:
        self.store._aux_baseline_clusters[:] = list(value)


    @property
    def _workspace_bounds_xy_m(self) -> tuple[float, float, float, float] | None:
        if self._explicit_workspace_bounds is not None:
            return self._explicit_workspace_bounds
        bounds = self.store._aux_workspace_bounds_xy_m
        if bounds is not None:
            return bounds
        rec = self._resolve_record(None)
        if rec is not None and rec.views:
            inferred = infer_workspace_bounds_xy(rec.views)
            self.store._aux_workspace_bounds_xy_m = inferred
            return inferred
        return None


    @_workspace_bounds_xy_m.setter
    def _workspace_bounds_xy_m(self, value: tuple[float, float, float, float] | None) -> None:
        self.store._aux_workspace_bounds_xy_m = value


    @property
    def _latest_record(self) -> _PublishedRevisionRecord | None:
        return self._resolve_record(None)


    @property
    def _baseline_record(self) -> _PublishedRevisionRecord | None:
        base_cur = self.store.baseline_cursor()
        if base_cur is None:
            return None
        return self._resolve_record(base_cur)


    def _publish_retained_views(
        self,
        snap: SpatialSnapshot,
        prep: Mapping[str, Any],
        *,
        is_baseline: bool = False,
    ) -> None:
        """Retain calibrated views & VerifiedDepthBuffers in the single authoritative pool (zero private shadow copy)."""
        views: dict[str, CalibratedCameraObservation] = prep["views"]
        obs_ns_vals = [int(v.observation_ns) for v in views.values() if v.observation_ns is not None]
        max_obs_ns = max(obs_ns_vals) if obs_ns_vals else None
        if self._runtime is not None and hasattr(self._runtime, "register_external_rgbd_views"):
            self._runtime.register_external_rgbd_views(
                snap.cursor,
                views,
                verified_depth=prep["verified_depth"],
                publication_ns=prep["publication_ns"],
                supporting=prep["supporting"],
                reference_poses_xyz_m=prep["reference_poses_xyz_m"],
                updated_cameras=prep["updated_cameras"],
                camera_stations=prep["camera_stations"],
                observation_ns=max_obs_ns,
            )
            if is_baseline or self.store.baseline_cursor() is None:
                self.store.set_baseline_cursor(snap.cursor)
        else:
            self.store.store_view_record(
                snap.cursor,
                {
                    "views": dict(views),
                    "depth_mm": dict(prep["depth_mm"]),
                    "verified_depth": dict(prep["verified_depth"]),
                    "publication_ns": dict(prep["publication_ns"]),
                    "supporting": dict(prep["supporting"]),
                    "reference_poses_xyz_m": dict(prep["reference_poses_xyz_m"]),
                    "updated_cameras": tuple(prep["updated_cameras"]),
                    "camera_stations": dict(prep["camera_stations"]),
                },
                max_retained=self._max_retained_revisions,
                is_baseline=is_baseline,
            )


    @property
    def regions(self) -> dict[str, WorkspaceRegion3D]:
        return dict(self._regions)


    def region(
        self,
        region_id: str,
        *,
        cursor: SceneCursor | None = None,
        snapshot: SpatialSnapshot | None = None,
    ) -> WorkspaceRegion3D | None:
        if snapshot is not None:
            return snapshot.regions.get(region_id)
        if cursor is not None:
            snap = self.store.snapshot_at(self._coerce_cursor(cursor))
            return snap.regions.get(region_id) if snap is not None else None
        return self._regions.get(region_id)


    @property
    def bound_entities(self) -> dict[str, BoundEntitySurface]:
        return dict(self._bound_entities)


    @property
    def entity_lifecycles(self) -> dict[str, EntityLifecycleRecord]:
        return self.list_entity_lifecycles()


    @property
    def affordance_anchors(self) -> dict[str, MeasuredAffordanceAnchor]:
        return dict(self.store.snapshot().affordance_anchors)


    @property
    def station_xyyaw(self) -> tuple[float, float, float] | None:
        return self.store.snapshot().station_xyyaw


    @property
    def baseline_clusters(self) -> tuple[SurfaceCluster3D, ...]:
        return tuple(self._baseline_clusters)


    @property
    def verdict_history(self) -> tuple[SpatialRelationVerdict, ...]:
        self._sync_local_epoch()
        return tuple(self._history_verdicts)


    def _prepare_bundle(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        reference_poses_xyz_m: Mapping[str, tuple[float, float, float]] | None = None,
        publication_ns_override: int | None = None,
        preserve_other_cameras: bool = True,
        station_xyyaw: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        if not views:
            raise ValueError("At least one CalibratedCameraObservation is required")
        head = self.store.snapshot()
        next_cursor = SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)
        norm_station = _normalize_station_xyyaw(station_xyyaw)
        depth_mm_map: dict[str, np.ndarray] = {}
        verified_depth_map: dict[str, VerifiedDepthBuffer] = {}
        pub_ns_map: dict[str, int] = {}
        supp_map: dict[str, SupportingObservation] = {}
        stored_views: dict[str, CalibratedCameraObservation] = {}
        stored_refs: dict[str, tuple[float, float, float]] = {}
        cam_stations: dict[str, tuple[float, float, float] | None] = {}
        effective_station = norm_station
        latest_rec = self._resolve_record(None) if preserve_other_cameras else None
        if preserve_other_cameras and latest_rec is not None and latest_rec.cursor.epoch == head.cursor.epoch:
            stored_views.update(latest_rec.views)
            depth_mm_map.update(latest_rec.depth_mm)
            verified_depth_map.update(latest_rec.verified_depth)
            pub_ns_map.update(latest_rec.publication_ns)
            supp_map.update(latest_rec.supporting)
            stored_refs.update(latest_rec.reference_poses_xyz_m)
            cam_stations.update(latest_rec.camera_stations)
            if effective_station is None:
                effective_station = head.station_xyyaw if head.station_xyyaw is not None else latest_rec.station_xyyaw

        if reference_poses_xyz_m:
            for ref_id, xyz in reference_poses_xyz_m.items():
                arr = np.asarray(xyz, dtype=np.float64).reshape(3)
                if not np.isfinite(arr).all():
                    raise ValueError(f"Invalid 3D reference pose for {ref_id!r}")
                stored_refs[str(ref_id)] = (float(arr[0]), float(arr[1]), float(arr[2]))

        sem_obs_list: list[SemanticObservation] = []
        updated_cam_ids: list[str] = []
        for cam_id, view in views.items():
            if cam_id != view.camera_id:
                raise ValueError(f"Camera key {cam_id!r} mismatches view.camera_id {view.camera_id!r}")
            sem_obs, vbuf = view.to_semantic_observation_verified()
            sem_obs_list.append(sem_obs)
            pub_ns = int(publication_ns_override) if publication_ns_override is not None else monotonic_ns()
            stored_views[cam_id] = view
            depth_mm_map[cam_id] = vbuf.pixels
            verified_depth_map[cam_id] = vbuf
            pub_ns_map[cam_id] = pub_ns
            cam_stations[cam_id] = effective_station
            updated_cam_ids.append(str(cam_id))
            supp_map[cam_id] = SupportingObservation(
                camera_id=cam_id,
                observation_id=view.observation_id,
                sensor_clock_id=view.sensor_clock_id,
                observation_ns=view.observation_ns,
                publication_ns=pub_ns,
                revision=next_cursor.revision,
                epoch=next_cursor.epoch,
            )

        return {
            "head": head,
            "next_cursor": next_cursor,
            "sem_obs_list": sem_obs_list,
            "views": stored_views,
            "depth_mm": depth_mm_map,
            "verified_depth": verified_depth_map,
            "publication_ns": pub_ns_map,
            "supporting": supp_map,
            "reference_poses_xyz_m": stored_refs,
            "station_xyyaw": effective_station,
            "updated_cameras": tuple(updated_cam_ids),
            "camera_stations": cam_stations,
        }


    def _build_bound_entity_from_views(
        self,
        entity_id: str,
        camera_id: str,
        pixel_uv: tuple[int, int],
        views: Mapping[str, CalibratedCameraObservation],
        supporting: Mapping[str, SupportingObservation],
    ) -> BoundEntitySurface | None:
        if camera_id not in views:
            return None
        view = views[camera_id]
        u, v = int(pixel_uv[0]), int(pixel_uv[1])
        h, w = view.depth_m.shape
        r = self.patch_radius
        if not (r <= u < w - r and r <= v < h - r):
            return None
        patch_d = view.depth_m[v - r : v + r + 1, u - r : u + r + 1]
        valid_p = view.effective_valid_mask()[v - r : v + r + 1, u - r : u + r + 1]
        if not valid_p.all():
            return None
        pw = view.depth_to_world()
        xyz = tuple(float(c) for c in pw[v, u])
        patch_rgb = view.rgb[v - r : v + r + 1, u - r : u + r + 1].copy()
        z_center = float(patch_d[r, r])
        same_surf = np.abs(patch_d - z_center) <= 0.025
        fg_rgb = patch_rgb[same_surf] if int(np.sum(same_surf)) >= 3 else patch_rgb.reshape(-1, 3)
        mean_lab, lab_hist = compute_lab_signature(fg_rgb)
        matched_cluster = None
        best_d = 0.08
        for cl in self._baseline_clusters:
            d_xy = float(np.hypot(cl.world_centroid_m[0] - xyz[0], cl.world_centroid_m[1] - xyz[1]))
            if d_xy < best_d:
                best_d = d_xy
                matched_cluster = cl
        return BoundEntitySurface(
            entity_id=str(entity_id),
            camera_id=camera_id,
            calibration_id=view.calibration_id,
            pixel_uv=(u, v),
            world_xyz_m=xyz,
            patch_rgb=patch_rgb,
            patch_depth_m=patch_d.copy(),
            patch_radius=r,
            mean_lab=mean_lab,
            lab_hist=lab_hist,
            cluster=matched_cluster,
            source_observation=supporting[camera_id],
            has_rgb=bool(getattr(view, "has_rgb", True)),
        )


    def bind_entity(
        self,
        entity_id: str,
        camera_id: str,
        pixel_uv: tuple[int, int],
        *,
        cursor: SceneCursor | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
        expected_cursor: SceneCursor | None = None,
        _commit_lifecycle: bool = True,
    ) -> BoundEntitySurface | None:
        """Bind an entity identity to a calibrated 3D surface patch at the specified revision."""
        rec = self._resolve_record(cursor)
        if rec is None or camera_id not in rec.views:
            return None
        eid = str(entity_id)
        head = self.store.snapshot()
        prev_lc = head.entity_lifecycles.get(eid)
        bound = self._build_bound_entity_from_views(eid, camera_id, pixel_uv, rec.views, rec.supporting)
        if bound is None:
            return None
        if not _commit_lifecycle:
            base_cur = self._coerce_cursor(expected_cursor) if expected_cursor is not None else head.cursor
            self.store.commit_bundle(
                base_cur,
                bound_entities={eid: bound},
                cause="observation",
            )
            return bound
        eff_station = _normalize_station_xyyaw(station_xyyaw) if station_xyyaw is not None else rec.station_xyyaw
        moved_dist = (
            float(np.linalg.norm(np.asarray(bound.world_xyz_m, dtype=np.float64) - np.asarray(prev_lc.world_xyz_m, dtype=np.float64)))
            if prev_lc is not None and prev_lc.world_xyz_m is not None
            else 0.0
        )
        head_rec = self._resolve_record(head.cursor) if rec.cursor != head.cursor else rec
        same_obs_as_head = rec.cursor == head.cursor or (
            head_rec is not None
            and len(head_rec.views) == len(rec.views)
            and all(
                cid in head_rec.views
                and getattr(head_rec.views[cid], "observation_id", None) == getattr(rec.views[cid], "observation_id", None)
                for cid in rec.views
            )
        )
        if same_obs_as_head:
            lc_state = "relocated_verified" if (prev_lc is not None and (prev_lc.state == "held_by_effector" or moved_dist >= 0.04)) else "in_fov_verified"
            draft = EntityLifecycleRecord(
                entity_id=eid,
                state=lc_state,
                world_xyz_m=bound.world_xyz_m,
                last_verified_cursor=rec.cursor,
                last_station_xyyaw=eff_station,
                age_revisions=0,
                fov_status="in_fov",
                observing_camera_id=camera_id,
                reason="entity_bound_relocated" if lc_state == "relocated_verified" else "entity_bound_in_fov",
                metrics={"pixel_uv": [bound.pixel_uv[0], bound.pixel_uv[1]], "displacement_m": round(moved_dist, 5)},
            )
            self._commit_entity_lifecycle(
                rec,
                draft,
                newly_verified=True,
                bound_entities={eid: bound},
                expected_cursor=expected_cursor,
            )
        else:
            # Historical observation binding: preserve the true source cursor `rec.cursor` and
            # verify against CURRENT head evidence BEFORE ever marking `in_fov_verified`!
            bound_from_meta = {
                "bound_from_cursor": {
                    "scene_id": rec.cursor.scene_id,
                    "epoch": int(rec.cursor.epoch),
                    "revision": int(rec.cursor.revision),
                },
                "bound_observation_id": str(rec.views[camera_id].observation_id),
                "bound_camera_id": str(camera_id),
                "bound_pixel_uv": [bound.pixel_uv[0], bound.pixel_uv[1]],
            }
            hist_seed = EntityLifecycleRecord(
                entity_id=eid,
                state="in_fov_verified",
                world_xyz_m=bound.world_xyz_m,
                last_verified_cursor=rec.cursor,
                last_station_xyyaw=eff_station,
                age_revisions=max(0, int(head.cursor.revision) - int(rec.cursor.revision)),
                fov_status="in_fov",
                observing_camera_id=camera_id,
                reason="entity_bound_from_historical_observation",
                metrics={**bound_from_meta, "displacement_m": round(moved_dist, 5)},
            )
            if head_rec is not None:
                active_cams = self._active_camera_ids_for_record(head_rec, prefer_current_station=True)
                evaluated = self._evaluate_single_entity_lifecycle(
                    head_rec,
                    hist_seed,
                    active_cam_ids=active_cams,
                    bound_override=bound,
                )
                cur_supported = evaluated.state in ("in_fov_verified", "relocated_verified") and evaluated.age_revisions == 0
                draft = EntityLifecycleRecord(
                    entity_id=evaluated.entity_id,
                    state=evaluated.state,
                    world_xyz_m=evaluated.world_xyz_m,
                    last_verified_cursor=evaluated.last_verified_cursor if cur_supported else rec.cursor,
                    last_station_xyyaw=evaluated.last_station_xyyaw,
                    age_revisions=0 if cur_supported else max(0, int(head.cursor.revision) - int(rec.cursor.revision)),
                    fov_status=evaluated.fov_status,
                    observing_camera_id=evaluated.observing_camera_id,
                    effector_id=evaluated.effector_id,
                    reason=evaluated.reason,
                    metrics={**dict(evaluated.metrics), **bound_from_meta},
                )
                self._commit_entity_lifecycle(
                    head_rec,
                    draft,
                    newly_verified=cur_supported,
                    bound_entities={eid: bound},
                    expected_cursor=expected_cursor,
                )
            else:
                draft = EntityLifecycleRecord(
                    entity_id=eid,
                    state="unknown",
                    world_xyz_m=bound.world_xyz_m,
                    last_verified_cursor=rec.cursor,
                    last_station_xyyaw=eff_station,
                    age_revisions=max(0, int(head.cursor.revision) - int(rec.cursor.revision)),
                    fov_status="unknown",
                    observing_camera_id=None,
                    reason="historical_bind_without_current_views",
                    metrics=dict(hist_seed.metrics),
                )
                self._commit_entity_lifecycle(
                    None,
                    draft,
                    newly_verified=False,
                    bound_entities={eid: bound},
                    expected_cursor=expected_cursor,
                )
        return bound


    def ingest_observations(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        reference_poses_xyz_m: Mapping[str, tuple[float, float, float]] | None = None,
        publication_ns_override: int | None = None,
        preserve_other_cameras: bool = True,
        station_xyyaw: tuple[float, float, float] | None = None,
    ) -> SceneCursor:
        """Atomically publish a multi-camera RGB-D bundle and refresh all lifecycles in one ``revision + 1``."""
        prep = self._prepare_bundle(
            views,
            reference_poses_xyz_m=reference_poses_xyz_m,
            publication_ns_override=publication_ns_override,
            preserve_other_cameras=preserve_other_cameras,
            station_xyyaw=station_xyyaw,
        )
        head: SpatialSnapshot = prep["head"]
        next_cur: SceneCursor = prep["next_cursor"]
        prep_views: dict[str, CalibratedCameraObservation] = prep["views"]

        if self._workspace_bounds_xy_m is None:
            self._workspace_bounds_xy_m = (
                self._explicit_workspace_bounds
                if self._explicit_workspace_bounds is not None
                else infer_workspace_bounds_xy(prep_views)
            )

        # Evaluate all tracked entity lifecycles against an uncommitted preview snapshot so the
        # entire multi-camera + multi-entity tick commits atomically in a single `revision + 1`!
        refreshed_lifecycles: dict[str, EntityLifecycleRecord] | None = None
        if head.entity_lifecycles:
            preview_snap = self.store.preview_semantic_snapshot(head.cursor, prep["sem_obs_list"])
            preview_rec = _PublishedRevisionRecord(
                cursor=next_cur,
                snapshot=preview_snap,
                views=prep_views,
                depth_mm=prep["depth_mm"],
                publication_ns=prep["publication_ns"],
                supporting=prep["supporting"],
                reference_poses_xyz_m=prep["reference_poses_xyz_m"],
                station_xyyaw=prep["station_xyyaw"],
                updated_cameras=prep["updated_cameras"],
                camera_stations=prep["camera_stations"],
                verified_depth=prep["verified_depth"],
            )
            active_cams = self._active_camera_ids_for_record(preview_rec, prefer_current_station=True)
            refreshed_lifecycles = {}
            for eid, prev in head.entity_lifecycles.items():
                draft = self._evaluate_single_entity_lifecycle(preview_rec, prev, active_cam_ids=active_cams)
                newly_verified = draft.state in ("in_fov_verified", "relocated_verified") and draft.age_revisions == 0
                if newly_verified:
                    last_cur: SceneCursor | None = next_cur
                    age_rev = 0
                else:
                    last_cur = draft.last_verified_cursor
                    if last_cur is not None and (last_cur.scene_id != next_cur.scene_id or last_cur.epoch != next_cur.epoch):
                        last_cur = None
                    age_rev = max(0, int(next_cur.revision) - int(last_cur.revision)) if last_cur is not None else 0
                refreshed_lifecycles[eid] = EntityLifecycleRecord(
                    entity_id=draft.entity_id,
                    state=draft.state,
                    world_xyz_m=draft.world_xyz_m,
                    last_verified_cursor=last_cur,
                    last_station_xyyaw=draft.last_station_xyyaw,
                    age_revisions=age_rev,
                    fov_status=draft.fov_status,
                    observing_camera_id=draft.observing_camera_id,
                    effector_id=draft.effector_id,
                    reason=draft.reason,
                    metrics=dict(draft.metrics),
                )

        snap = self.store.commit_bundle(
            head.cursor,
            semantic_views=prep["sem_obs_list"],
            entity_lifecycles=refreshed_lifecycles,
            station_xyyaw=prep["station_xyyaw"],
            cause="observation",
        )
        self._publish_retained_views(snap, prep, is_baseline=False)
        return snap.cursor


    def reset(self) -> SceneCursor:
        """Reset the underlying SceneStore epoch (and attached runtime if any), invalidating prior queries."""
        if self._runtime is not None and hasattr(self._runtime, "reset"):
            self._runtime.reset(reason="evaluator_reset")
            self.clear_local_caches()
            return self.store.snapshot().cursor
        snap = self.store.reset(self.store.snapshot().cursor)
        self.clear_local_caches()
        return snap.cursor


    def _select_primary_camera(self, rec: _PublishedRevisionRecord) -> str:
        """Pick a static/overview camera if present, else the first published camera."""
        for cam_id, v in rec.views.items():
            if v.camera_role in ("static", "overview", "head"):
                return cam_id
        for cam_id, v in rec.views.items():
            if v.camera_role != "wrist":
                return cam_id
        return next(iter(rec.views))


    def _select_mobile_camera_id(self, rec: _PublishedRevisionRecord) -> str | None:
        for cam_id, v in rec.views.items():
            if v.camera_role in ("wrist", "mobile", "head"):
                return cam_id
        return None


    def _resolve_record(self, cursor: SceneCursor | Mapping[str, Any] | None) -> _PublishedRevisionRecord | None:
        head = self.store.snapshot()
        if cursor is None:
            snap = head
        else:
            q_cur = self._coerce_cursor(cursor)
            if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                raise RevisionConflict(
                    "Queried cursor belongs to a different or reset scene epoch",
                    cursor=head.cursor,
                )
            snap = head if q_cur == head.cursor else self.store.snapshot_at(q_cur)
            if snap is None:
                return None
        if not snap.semantic_views:
            return None
        bundle = (
            self._runtime.get_retained_record_for_snapshot(snap)
            if self._runtime is not None and hasattr(self._runtime, "get_retained_record_for_snapshot")
            else self.store.lookup_view_record_for_snapshot(snap)
        )
        if bundle is None or not bundle.get("views"):
            return None
        return _PublishedRevisionRecord(
            cursor=snap.cursor,
            snapshot=snap,
            views=bundle["views"],
            depth_mm=bundle["depth_mm"],
            publication_ns=bundle["publication_ns"],
            supporting=bundle["supporting"],
            reference_poses_xyz_m=bundle.get("reference_poses_xyz_m", {}),
            station_xyyaw=snap.station_xyyaw,
            updated_cameras=tuple(bundle.get("updated_cameras", tuple(bundle["views"].keys()))),
            camera_stations=bundle.get("camera_stations", {}),
            verified_depth=bundle.get("verified_depth", {}),
        )


    def _resolve_depth_aligned_record(
        self,
        cursor: SceneCursor | Mapping[str, Any] | None,
    ) -> tuple[_PublishedRevisionRecord | None, dict[str, Any]]:
        """Resolve a depth-aligned full-observation record, stepping back cleanly past ephemeral substeps."""
        rec = self._resolve_record(cursor)
        if rec is None:
            return None, {}
        snap_is_ephem = getattr(rec.snapshot, "cursor_kind", "full_observation") == "ephemeral_substep"
        rt_is_ephem = (
            self._runtime is not None
            and hasattr(self._runtime, "is_ephemeral_cursor")
            and self._runtime.is_ephemeral_cursor(rec.cursor)
        )
        if not (snap_is_ephem or rt_is_ephem):
            return rec, {}
        orig_ephem_cur = rec.cursor
        full_cur = getattr(rec.snapshot, "last_full_observation_cursor", None)
        if full_cur is None and self._runtime is not None and hasattr(self._runtime, "resolve_full_observation_cursor"):
            full_cur = self._runtime.resolve_full_observation_cursor(orig_ephem_cur)
        if full_cur is not None and full_cur != orig_ephem_cur:
            full_rec = self._resolve_record(full_cur)
            if full_rec is not None:
                return full_rec, {
                    "resolved_from_ephemeral_cursor": True,
                    "requested_ephemeral_cursor": orig_ephem_cur.to_dict(),
                    "resolved_full_observation_cursor": full_rec.cursor.to_dict(),
                }
        return rec, {}


    def _verify_registered_depths(self, rec: _PublishedRevisionRecord, camera_ids: Sequence[str]) -> None:
        for cam in camera_ids:
            sem = rec.snapshot.semantic_views.get(cam)
            if sem is None or sem.registered_depth is None:
                raise ValueError(f"Missing registered depth for camera {cam!r}")
            sem.registered_depth.verified_pixels(
                rec.depth_for_query(cam),
                (rec.views[cam].image_height, rec.views[cam].image_width),
                cursor=rec.cursor,
            )


    def _check_freshness(
        self,
        rec: _PublishedRevisionRecord,
        camera_ids: Sequence[str],
        *,
        decision_ns: int | None,
        decision_clock_id: str | None,
        maximum_age_ns: int | None,
    ) -> tuple[str, list[str], dict[str, Any]]:
        if decision_ns is None or decision_clock_id is None or maximum_age_ns is None:
            return "fresh", [], {"freshness_enforced": False}
        worst = "fresh"
        missing: list[str] = []
        ages: dict[str, int | None] = {}
        reasons: dict[str, str] = {}
        for cam in camera_ids:
            sem = rec.snapshot.semantic_views.get(cam)
            if sem is None:
                worst = "unknown"
                missing.append(f"missing_camera_view:{cam}")
                continue
            fr = observation_freshness(
                sem,
                reference_ns=decision_ns,
                reference_clock_id=decision_clock_id,
                maximum_age_ns=maximum_age_ns,
            )
            self.freshness_audit.record(fr)
            ages[cam] = fr.age_ns
            reasons[cam] = fr.reason
            if fr.status != "fresh":
                if fr.status == "stale" and worst != "unknown":
                    worst = "stale"
                else:
                    worst = "unknown"
                missing.append(f"{cam}:{fr.reason}")
        return worst, missing, {"freshness_enforced": True, "ages_ns": ages, "freshness_reasons": reasons}


    def _evaluate_bound_entity(
        self,
        rec: _PublishedRevisionRecord,
        entity_id: str,
        *,
        bound_override: BoundEntitySurface | None = None,
    ) -> tuple[str, str, str | None, tuple[int, int] | None, tuple[float, float, float] | None, dict[str, Any]]:
        """Evaluate bound entity continuity across stationary OR moving/alternate calibrated cameras.

        Returns ``(status, reason, camera_id, pixel_uv, world_xyz_m, metrics)`` where status is
        ``"stationary" | "vacated" | "occluded" | "changed" | "unknown"``.
        """
        bound = bound_override if bound_override is not None else rec.snapshot.bound_entities.get(entity_id)
        if bound is None:
            return "unknown", "entity_not_bound", None, None, None, {}

        # Path A: Fast, sub-millimeter stationary registered RGB-D patch check when calibration matches!
        # If the bound camera is masked/occluded and alternate cameras exist, fall through to Path B.
        path_a_fallback: (
            tuple[str, str, str | None, tuple[int, int] | None, tuple[float, float, float] | None, dict[str, Any]] | None
        ) = None
        view = rec.views.get(bound.camera_id)
        if view is not None and view.calibration_id == bound.calibration_id:
            self._verify_registered_depths(rec, [bound.camera_id])
            u, v = bound.pixel_uv
            r = bound.patch_radius
            h, w = view.depth_m.shape
            if r <= u < w - r and r <= v < h - r:
                cur_rgb = view.rgb[v - r : v + r + 1, u - r : u + r + 1]
                cur_d = view.depth_m[v - r : v + r + 1, u - r : u + r + 1]
                cur_val = view.effective_valid_mask()[v - r : v + r + 1, u - r : u + r + 1]
                if not cur_val.all():
                    path_a_fallback = ("occluded", "invalid_or_masked_current_depth", bound.camera_id, None, None, {})
                else:
                    use_rgb = bool(getattr(bound, "has_rgb", True)) and bool(getattr(view, "has_rgb", True))
                    depth_err = np.abs(cur_d - bound.patch_depth_m)
                    if use_rgb:
                        color_err = np.max(np.abs(cur_rgb.astype(np.float64) - bound.patch_rgb.astype(np.float64)), axis=-1)
                        agrees = (color_err <= self.color_tolerance) & (depth_err <= self.depth_tolerance_m)
                    else:
                        agrees = depth_err <= self.depth_tolerance_m
                    agree_frac = float(np.mean(agrees))
                    center_ok = bool(agrees[r, r])
                    receded_frac = float(np.mean((cur_d - bound.patch_depth_m) > 0.012))
                    occluded_frac = float(np.mean((bound.patch_depth_m - cur_d) > 0.015))
                    metrics = {
                        "continuity_mode": "stationary_registered_patch",
                        "agree_fraction": agree_frac,
                        "center_ok": center_ok,
                        "receded_fraction": receded_frac,
                        "occluded_fraction": occluded_frac,
                        "appearance_checked": use_rgb,
                    }
                    if center_ok and agree_frac >= 0.85:
                        pw = view.depth_to_world()
                        return (
                            "stationary",
                            "stationary_surface_confirmed",
                            bound.camera_id,
                            (u, v),
                            tuple(float(c) for c in pw[v, u]),
                            metrics,
                        )
                    if receded_frac >= 0.60:
                        return "vacated", "source_surface_vacated", bound.camera_id, (u, v), None, metrics
                    if occluded_frac >= 0.50:
                        path_a_fallback = ("occluded", "source_surface_occluded", bound.camera_id, (u, v), None, metrics)
                    else:
                        return "changed", "target_appearance_or_depth_changed", bound.camera_id, (u, v), None, metrics
            if path_a_fallback is not None and len(rec.views) <= 1:
                return path_a_fallback

        # Path B: Camera moved or alternate calibrated view — reproject bound world_xyz_m into active views!
        target_xyz = np.asarray(bound.world_xyz_m, dtype=np.float64)
        best_stationary: tuple[float, str, tuple[int, int], tuple[float, float, float], dict[str, Any]] | None = None
        saw_vacated: tuple[str, dict[str, Any]] | None = None
        saw_occluded: tuple[str, dict[str, Any]] | None = None
        for cam_id, cam_view in rec.views.items():
            if path_a_fallback is not None and cam_id == bound.camera_id:
                continue
            proj = cam_view.project_world_to_pixel(target_xyz)
            if proj is None:
                continue
            uf, vf, z_exp = proj
            u_i, v_i = int(round(uf)), int(round(vf))
            r = self.patch_radius
            if not (r <= u_i < cam_view.image_width - r and r <= v_i < cam_view.image_height - r):
                continue
            self._verify_registered_depths(rec, [cam_id])
            patch_val = cam_view.effective_valid_mask()[v_i - r : v_i + r + 1, u_i - r : u_i + r + 1]
            if not patch_val.all():
                continue
            obs_d = cam_view.depth_m[v_i - r : v_i + r + 1, u_i - r : u_i + r + 1]
            z_med = float(np.median(obs_d))
            dz = z_med - z_exp
            # Query SpatialSnapshot.free_space_at_points directly at the bound 3D point!
            fs = rec.snapshot.free_space_at_points(
                cam_id,
                cam_view.observation_id,
                cam_view.world_to_optical(target_xyz.reshape(1, 3)),
                rec.depth_for_query(cam_id),
                minimum_depth_m=cam_view.min_depth_m,
                maximum_depth_m=cam_view.max_depth_m,
                uncertainty_m=0.015,
            )
            fs_status = fs["samples"][0]["status"]
            if fs_status == "observed_free" and dz > 0.015:
                saw_vacated = (
                    cam_id,
                    {"continuity_mode": "world_reprojection", "camera_id": cam_id, "depth_delta_m": dz, "free_space_status": fs_status},
                )
                continue
            if dz < -0.020:
                saw_occluded = (
                    cam_id,
                    {"continuity_mode": "world_reprojection", "camera_id": cam_id, "depth_delta_m": dz},
                )
                continue
            if abs(dz) <= 0.015:
                use_rgb_b = bool(getattr(bound, "has_rgb", True)) and bool(getattr(cam_view, "has_rgb", True))
                if use_rgb_b:
                    patch_rgb = cam_view.rgb[v_i - r : v_i + r + 1, u_i - r : u_i + r + 1]
                    m_lab, h_lab = compute_lab_signature(patch_rgb.reshape(-1, 3))
                    sim_val: float | None = lab_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                    rank_score = float(sim_val)
                    matched_app = sim_val >= 0.65
                else:
                    sim_val = None
                    rank_score = 0.65
                    matched_app = True
                if matched_app:
                    pw = cam_view.depth_to_world()
                    cur_xyz = tuple(float(c) for c in pw[v_i, u_i])
                    if best_stationary is None or rank_score > best_stationary[0]:
                        best_stationary = (
                            rank_score,
                            cam_id,
                            (u_i, v_i),
                            cur_xyz,
                            {
                                "continuity_mode": "world_reprojection",
                                "camera_id": cam_id,
                                "depth_delta_m": dz,
                                "appearance_similarity": sim_val,
                                "appearance_checked": use_rgb_b,
                            },
                        )

        if best_stationary is not None and saw_vacated is not None:
            return (
                "unknown",
                "multi_view_continuity_conflict",
                best_stationary[1],
                None,
                None,
                {
                    "continuity_mode": "world_reprojection",
                    "stationary_camera_id": best_stationary[1],
                    "vacated_camera_id": saw_vacated[0],
                    "stationary_metrics": best_stationary[4],
                    "vacated_metrics": saw_vacated[1],
                },
            )
        if best_stationary is not None:
            _, cam_id, uv, xyz, m = best_stationary
            return "stationary", "world_reprojection_surface_confirmed", cam_id, uv, xyz, m
        if saw_vacated is not None:
            return "vacated", "world_reprojection_surface_vacated", saw_vacated[0], None, None, saw_vacated[1]
        if saw_occluded is not None:
            return "occluded", "world_reprojection_surface_occluded", saw_occluded[0], None, None, saw_occluded[1]
        if path_a_fallback is not None:
            return path_a_fallback
        return "unknown", "bound_entity_out_of_view_or_changed", None, None, None, {"continuity_mode": "world_reprojection"}

