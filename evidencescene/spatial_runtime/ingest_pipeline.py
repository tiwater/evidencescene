"""Multi-camera RGB-D frame & bundle ingestion pipeline (surfels, planar meshes, volumetric graph, ClearanceField)."""

from __future__ import annotations

from dataclasses import replace as _dc_replace
import hashlib
import math
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as _ScipyRotation

from evidencescene.contact_verification import CalibratedDepthRayView
from evidencescene.observability.factor_graph_observability import (
    build_se3_landmark_jacobians,
    evaluate_schur_observability_gate,
)
from evidencescene.primitives.calibrated_frame import (
    CalibratedRGBDFrame,
    get_undistort_remap_cache_stats,
)
from evidencescene.spatial_runtime.types import (
    EntityObservationHint,
    PlaneHint,
    RGBDFrameInput,
    _coerce_rectified_frame,
    _estimate_dominant_horizontal_plane_z,
    _normalize_se3,
    _rgbd_buffer_sample_sig,
    _voxel_colors_and_visibility,
)
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    GeometryRef,
    ObjectSurface,
    PoseBundleItem,
    PoseTangent,
    RegisteredDepth,
    RevisionConflict,
    SceneCursor,
    SemanticObservation,
    SurfaceBundleItem,
    UnavailablePoseBundleItem,
    VerifiedDepthBuffer,
    _UNSET,
)
from evidencescene.surface.object_surface_fusion import RevisableSurfelMap, _pack_3d_keys
from evidencescene.volumetric import (
    CalibratedViewAdapter,
    EntityMaskHint2D,
    EntityTrack4D,
    TrackingStepReceipt,
    build_volumetric_entity_graph,
    mask_points_in_world_capsules,
    normalize_world_capsules,
)


class IngestPipelineMixin:
    """Mixin implementing calibrated RGB-D frame and multi-camera bundle ingestion."""

    def ingest_frames(
        self,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        evidence_source: str = "sensor",
        stride: int = 3,
        roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        plane_hint: PlaneHint | None = None,
        entity_hints: Sequence[EntityObservationHint] = (),
        mask_hints: Sequence[EntityMaskHint2D] = (),
        enable_entity_graph: bool = True,
        enable_clearance_field: bool = True,
        enable_tracking: bool = False,
        effector_poses_world: Mapping[str, np.ndarray | Sequence[float]] | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        robot_state: Any | None = None,
        detect_intruders: bool = True,
        tracking_entity_ids: Sequence[str] | None = None,
        entity_graph_voxel_size_m: float = 0.008,
        entity_graph_min_points: int = 16,
        entity_graph_max_entities: int = 32,
        entity_graph_mode: str = "auto",
        observation_tag: str | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        drop_stale_observation: bool = False,
        camera_fusion_policy: str = "auto",
        unmerge_crowded_clusters: str | bool = "auto",
        far_plane_is_free_space: bool | None = None,
        receptacle_residual_min_height_m: float | None = None,
        anti_split_3d: str | bool = "annotate",
    ) -> dict[str, Any]:
        """Commit a synchronized acquisition. Timestamped frames can supply the bundle clock and time."""
        if clock_id is None or observation_ns is None:
            if clock_id is not None or observation_ns is not None:
                raise ValueError("Supply clock_id and observation_ns together, or timestamp every frame.")
            if not frames:
                raise ValueError("At least one calibrated RGB-D frame is required")
            for frame in frames:
                if not isinstance(frame, CalibratedRGBDFrame) or frame.observation_ns is None or not frame.sensor_clock_id:
                    raise ValueError("Supply clock_id and observation_ns, or set sensor_clock_id and observation_ns on every frame.")
                if clock_id is None:
                    clock_id, observation_ns = frame.sensor_clock_id, frame.observation_ns
                elif (frame.sensor_clock_id, frame.observation_ns) != (clock_id, observation_ns):
                    raise ValueError("Frames must share one capture clock and timestamp, or receive an explicit bundle time.")
        return self.ingest_rgbd_bundle(
            frames,
            clock_id=clock_id,
            observation_ns=observation_ns,
            evidence_source=evidence_source,
            stride=stride,
            roi_bounds_m=roi_bounds_m,
            plane_hint=plane_hint,
            entity_hints=entity_hints,
            mask_hints=mask_hints,
            enable_entity_graph=enable_entity_graph,
            enable_clearance_field=enable_clearance_field,
            enable_tracking=enable_tracking,
            effector_poses_world=effector_poses_world,
            robot_link_capsules_world=robot_link_capsules_world,
            robot_state=robot_state,
            detect_intruders=detect_intruders,
            tracking_entity_ids=tracking_entity_ids,
            entity_graph_voxel_size_m=entity_graph_voxel_size_m,
            entity_graph_min_points=entity_graph_min_points,
            entity_graph_max_entities=entity_graph_max_entities,
            entity_graph_mode=entity_graph_mode,
            observation_tag=observation_tag,
            station_xyyaw=station_xyyaw,
            expected_cursor=expected_cursor,
            drop_stale_observation=drop_stale_observation,
            camera_fusion_policy=camera_fusion_policy,
            unmerge_crowded_clusters=unmerge_crowded_clusters,
            far_plane_is_free_space=far_plane_is_free_space,
            receptacle_residual_min_height_m=receptacle_residual_min_height_m,
            anti_split_3d=anti_split_3d,
        )


    def ingest_rgbd_bundle(
        self,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        clock_id: str,
        observation_ns: int,
        evidence_source: str = "sensor",
        stride: int = 3,
        roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        plane_hint: PlaneHint | None = None,
        entity_hints: Sequence[EntityObservationHint] = (),
        mask_hints: Sequence[EntityMaskHint2D] = (),
        enable_entity_graph: bool = False,
        enable_clearance_field: bool = False,
        enable_tracking: bool = False,
        effector_poses_world: Mapping[str, np.ndarray | Sequence[float]] | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        robot_state: Any | None = None,
        detect_intruders: bool = True,
        tracking_entity_ids: Sequence[str] | None = None,
        entity_graph_voxel_size_m: float = 0.008,
        entity_graph_min_points: int = 16,
        entity_graph_max_entities: int = 32,
        entity_graph_mode: str = "auto",
        observation_tag: str | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        drop_stale_observation: bool = False,
        camera_fusion_policy: str = "auto",
        unmerge_crowded_clusters: str | bool = "auto",
        far_plane_is_free_space: bool | None = None,
        receptacle_residual_min_height_m: float | None = None,
        anti_split_3d: str | bool = "annotate",
    ) -> dict[str, Any]:
        """Ingest one calibrated multi-camera RGB-D bundle and atomically commit one ``revision + 1``."""
        t0 = time.monotonic()
        t_ingest_perf0 = time.perf_counter()
        if not frames:
            raise ValueError("At least one calibrated RGB-D frame is required")

        frames = [_coerce_rectified_frame(fr) for fr in frames]
        if far_plane_is_free_space is not None:
            fp_flag = bool(far_plane_is_free_space)
            frames = [_dc_replace(fr, far_plane_is_free_space=fp_flag) for fr in frames]
        safe_obs_ns = int(observation_ns)
        if safe_obs_ns < 0:
            raise ValueError("RGB-D observation predates the last committed time on its clock")
        eff_clock_id = str(clock_id)
        norm_robot_capsules, effector_poses_world, station_xyyaw = self._resolve_ingest_robot_inputs(
            robot_state,
            robot_link_capsules_world,
            effector_poses_world,
            station_xyyaw,
            bundle_clock_id=eff_clock_id,
            bundle_observation_ns=safe_obs_ns,
        )

        if len({frame.camera_id for frame in frames}) != len(frames):
            raise ValueError("Each RGB-D frame in a bundle must have a distinct camera ID")

        # Up-front strict validation of poses, intrinsics, image shapes & depth bounds BEFORE mutating any subsystem!
        for fr in frames:
            _normalize_se3(fr.world_from_camera_4x4)
            k_chk = np.asarray(fr.intrinsics_3x3, dtype=np.float64)
            if k_chk.shape != (3, 3) or not np.isfinite(k_chk).all() or k_chk[0, 0] <= 0.0 or k_chk[1, 1] <= 0.0:
                raise ValueError(f"Invalid 3x3 camera intrinsics matrix for camera {fr.camera_id!r}")
            rgb_chk = np.asarray(fr.rgb_u8)
            dep_chk = np.asarray(fr.depth_m)
            if rgb_chk.ndim != 3 or rgb_chk.shape[2] != 3 or dep_chk.ndim != 2 or dep_chk.shape != rgb_chk.shape[:2]:
                raise ValueError(f"RGB and depth shapes must match for camera {fr.camera_id!r}")
            r_min = float(getattr(fr, "min_depth_m", 0.03))
            r_max = float(getattr(fr, "max_depth_m", 4.00))
            if not (math.isfinite(r_min) and math.isfinite(r_max) and 0.0 < r_min < r_max):
                raise ValueError(f"Invalid depth range bounds for camera {fr.camera_id!r}")

        eff_clock_id = str(clock_id)
        # Early stale-clock & expected_cursor check BEFORE VO alignment or any stateful subsystem mutation
        with self._lock:
            pre_head = self._store.snapshot()
            if expected_cursor is not None:
                try:
                    self._require_cursor(pre_head, expected_cursor)
                except RevisionConflict:
                    self._concurrency_counters["revision_conflicts"] += 1
                    raise
            prev_map_ns_pre = self._last_mapping_obs_ns_by_clock.get(eff_clock_id)
            store_clk_ns = [
                int(sem.observation_ns)
                for sem in pre_head.semantic_views.values()
                if sem.sensor_clock_id == eff_clock_id and sem.observation_ns is not None
            ]
            max_known_ns = max(
                [*([] if prev_map_ns_pre is None else [int(prev_map_ns_pre)]), *store_clk_ns],
                default=None,
            )
            if max_known_ns is not None and safe_obs_ns < max_known_ns:
                if drop_stale_observation:
                    self._concurrency_counters["stale_mapping_dropped"] += 1
                    stale_out = self._serialize_snapshot_locked(pre_head)
                    stale_out["stale_dropped"] = True
                    return stale_out
                raise ValueError("RGB-D observation predates the last committed time on its clock")

        # Pillar 4: Schur-observability-gated RGB-D VO alignment for any non-calibrated frame!
        # Runs under `_vo_lock` WITHOUT holding `_lock`, and has zero VO overhead when all frames are calibrated.
        vo_alignments_commit: dict[str, VOFrameAlignment] | None = None
        vo_epoch: int | None = None
        if any(getattr(fr, "pose_source", "calibrated_known") != "calibrated_known" for fr in frames):
            with self._lock:
                snap_vo = self._store.snapshot()
                self._require_cursor(snap_vo, expected_cursor)
                vo_epoch = int(snap_vo.cursor.epoch)
                vo_ref_views = list(self._last_volumetric_views)
                vo_cam_views_fallback = None if vo_ref_views else dict(self._last_camera_views)
            if not vo_ref_views and vo_cam_views_fallback:
                vo_ref_views = self._to_volumetric_views(vo_cam_views_fallback) or []
            with self._vo_lock:
                if (self._vo_adapter.static_map_size == 0 or self._vo_last_ref_cursor != snap_vo.cursor) and vo_ref_views:
                    for ref_v in vo_ref_views:
                        self._vo_adapter.register_static_reference(
                            ref_v,
                            ref_v.world_from_camera_4x4,
                            dynamic_entities=snap_vo.entity_states_3d,
                        )
                    self._vo_last_ref_cursor = snap_vo.cursor
                aligned_frames: list[RGBDFrameInput] = []
                vo_alignments_commit = {}
                abstained_count = 0
                for fr in frames:
                    psrc = str(getattr(fr, "pose_source", "calibrated_known"))
                    T_in = _normalize_se3(fr.world_from_camera_4x4)
                    v_ad = CalibratedViewAdapter(
                        camera_id=fr.camera_id,
                        rgb_u8=np.asarray(fr.rgb_u8, dtype=np.uint8),
                        depth_m=np.asarray(fr.depth_m, dtype=np.float32),
                        intrinsics_3x3=np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
                        world_from_camera_4x4=T_in,
                        min_depth_m=float(getattr(fr, "min_depth_m", 0.03)),
                        max_depth_m=float(getattr(fr, "max_depth_m", 4.00)),
                        valid_mask=fr.valid_mask,
                        exclude_mask=fr.exclude_mask,
                        camera_role=str(getattr(fr, "mount", "fixed_world")),
                    )
                    al = self._vo_adapter.align_frame(
                        v_ad,
                        pose_source=psrc,
                        dynamic_entities=snap_vo.entity_states_3d,
                    )
                    vo_alignments_commit[fr.camera_id] = al
                    if al.method == "abstained":
                        abstained_count += 1
                        # HARD RED LINE: Never fuse rank-deficient/abstained frames into surfels or poses!
                        continue
                    T_eff = al.pose_matrix() if al.pose_matrix() is not None else T_in
                    aligned_frames.append(
                        _dc_replace(
                            fr,
                            world_from_camera_4x4=T_eff,
                            pose_source=psrc,
                        )
                    )
            if not aligned_frames:
                # Every frame abstained -> record VO receipts without touching surfels, poses, or clearance!
                with self._lock:
                    cur_ab = self._store.snapshot()
                    self._concurrency_counters["vo_alignments"] += len(vo_alignments_commit)
                    self._concurrency_counters["vo_abstained_drops"] += abstained_count
                    if expected_cursor is not None:
                        self._require_cursor(cur_ab, expected_cursor)
                    elif cur_ab.cursor.epoch != snap_vo.cursor.epoch:
                        raise RevisionConflict("Scene reset during VO alignment", cursor=cur_ab.cursor)
                    snap_ab = self._store.commit_bundle(
                        cur_ab.cursor,
                        vo_alignments=vo_alignments_commit,
                        cause="observation",
                    )
                    result = self._serialize_snapshot_locked(snap_ab)
                    result["capture_status"] = "pose_unresolved"
                    return result
            with self._lock:
                self._concurrency_counters["vo_alignments"] += len(vo_alignments_commit)
                self._concurrency_counters["vo_abstained_drops"] += abstained_count
            frames = aligned_frames

        norm_station: tuple[float, float, float] | None | object = _UNSET
        if station_xyyaw is not None:
            st_arr = np.asarray(station_xyyaw, dtype=np.float64).reshape(3)
            if not np.isfinite(st_arr).all():
                raise ValueError("station_xyyaw must contain finite (x, y, yaw) values")
            norm_station = (float(st_arr[0]), float(st_arr[1]), float(st_arr[2]))

        ingest_epoch = vo_epoch if vo_epoch is not None else int(pre_head.cursor.epoch)
        t_bp0 = time.perf_counter()
        step = max(1, int(stride))
        fusion_policy = str(camera_fusion_policy or "auto").strip().lower()
        obs_by_cam: dict[str, tuple[str, np.ndarray]] = {}
        world_from_cam_map: dict[int, np.ndarray] = {}
        cameras_meta: list[dict[str, Any]] = []
        cam_world_points: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        fixed_plane_points: list[np.ndarray] = []
        wrist_cam_ids: list[str] = []
        fixed_cam_ids: list[str] = []
        ray_views_bundle: list[Any] = []
        prepared_frames: list[dict[str, Any]] = []

        for cam_idx, fr in enumerate(frames):
            rgb_full = np.asarray(fr.rgb_u8, dtype=np.uint8)
            depth_f32_full = np.asarray(fr.depth_m, dtype=np.float32)
            mount_norm = str(fr.mount).strip().lower()
            is_wrist_cam = mount_norm in ("wrist", "eye_in_hand", "hand", "mobile_wrist")
            if is_wrist_cam:
                wrist_cam_ids.append(str(fr.camera_id))
            else:
                fixed_cam_ids.append(str(fr.camera_id))

            raw_min_d = float(getattr(fr, "min_depth_m", 0.03))
            raw_max_d = float(getattr(fr, "max_depth_m", 4.00))
            if is_wrist_cam and fusion_policy in ("auto", "near_field_priority"):
                cam_step = max(1, min(step, 2))
                cam_min_d = max(0.025, min(raw_min_d, 0.05))
                cam_max_d = min(raw_max_d, 0.65 if fusion_policy == "near_field_priority" else 0.90)
                surfel_max_d = cam_max_d
            else:
                cam_step = step
                cam_min_d = max(0.03, raw_min_d)
                cam_max_d = raw_max_d
                surfel_max_d = min(raw_max_d, 2.4)

            rgb = rgb_full[::cam_step, ::cam_step]
            depth = depth_f32_full[::cam_step, ::cam_step].astype(np.float64, copy=False)
            K = np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
            T = _normalize_se3(fr.world_from_camera_4x4)
            eff_mask_full = fr.valid_mask
            if fr.exclude_mask is not None:
                excl_b = np.asarray(fr.exclude_mask, dtype=bool)
                eff_mask_full = (~excl_b) if eff_mask_full is None else (np.asarray(eff_mask_full, dtype=bool) & (~excl_b))
            ray_views_bundle.append(
                CalibratedDepthRayView(
                    camera_id=str(fr.camera_id),
                    depth_m=depth_f32_full,
                    intrinsics_3x3=K.copy(),
                    world_from_camera_4x4=T.copy(),
                    valid_mask=eff_mask_full,
                )
            )
            qx, qy, qz, qw = _ScipyRotation.from_matrix(T[:3, :3]).as_quat()
            prepared_frames.append(
                {
                    "camera_id": str(fr.camera_id),
                    "observation_id": f"{observation_tag or 'rgbd'}_{safe_obs_ns}_{fr.camera_id}",
                    "rgb_u8": rgb_full,
                    "depth_f32": depth_f32_full,
                    "K": K,
                    "T": T,
                    "pos": (float(T[0, 3]), float(T[1, 3]), float(T[2, 3])),
                    "quat_wxyz": (float(qw), float(qx), float(qy), float(qz)),
                    "valid_mask": fr.valid_mask,
                    "exclude_mask": fr.exclude_mask,
                    "camera_role": str(fr.mount),
                    "min_depth_m": cam_min_d,
                    "max_depth_m": cam_max_d,
                    "far_plane_is_free_space": bool(getattr(fr, "far_plane_is_free_space", False)),
                }
            )
            world_from_cam_map[cam_idx] = T
            cameras_meta.append(
                {
                    "name": str(fr.camera_id),
                    "mount": str(fr.mount),
                    "pos_m": [round(float(v), 4) for v in T[:3, 3].tolist()],
                    "T_world_cam": [[round(float(x), 5) for x in row] for row in T.tolist()],
                    "fovy_deg": round(float(fr.fovy_deg), 2),
                    "aspect": round(float(fr.aspect), 4),
                }
            )

            valid = np.isfinite(depth) & (depth >= cam_min_d) & (depth <= surfel_max_d)
            if eff_mask_full is not None:
                valid &= np.asarray(eff_mask_full, dtype=bool)[::cam_step, ::cam_step]
            v_idx, u_idx = np.nonzero(valid)
            if len(v_idx) == 0:
                continue
            z = depth[v_idx, u_idx]
            x = (u_idx.astype(np.float64) * float(cam_step) - K[0, 2]) * z / K[0, 0]
            y = (v_idx.astype(np.float64) * float(cam_step) - K[1, 2]) * z / K[1, 1]
            pts_cam = np.column_stack((x, y, z))
            pts_world = pts_cam @ T[:3, :3].T + T[:3, 3]
            cols_u8 = rgb[v_idx, u_idx]

            if roi_bounds_m is not None:
                (x0, x1), (y0, y1), (z0, z1) = roi_bounds_m
                roi = (
                    (pts_world[:, 0] >= x0)
                    & (pts_world[:, 0] <= x1)
                    & (pts_world[:, 1] >= y0)
                    & (pts_world[:, 1] <= y1)
                    & (pts_world[:, 2] >= z0)
                    & (pts_world[:, 2] <= z1)
                )
                pts_roi = np.ascontiguousarray(pts_world[roi], dtype=np.float64)
                cols_roi_u8 = np.ascontiguousarray(cols_u8[roi], dtype=np.uint8)
            else:
                pts_roi = np.ascontiguousarray(pts_world, dtype=np.float64)
                cols_roi_u8 = np.ascontiguousarray(cols_u8, dtype=np.uint8)

            if norm_robot_capsules and len(pts_roi) > 0:
                in_robot = mask_points_in_world_capsules(pts_roi, norm_robot_capsules)
                if np.any(in_robot):
                    keep_env = ~in_robot
                    pts_roi = np.ascontiguousarray(pts_roi[keep_env], dtype=np.float64)
                    cols_roi_u8 = np.ascontiguousarray(cols_roi_u8[keep_env], dtype=np.uint8)

            if len(pts_roi) == 0:
                continue

            obs_by_cam[fr.camera_id] = (fr.camera_id, pts_roi)
            cam_world_points.append((fr.camera_id, pts_roi, cols_roi_u8, T))
            if not is_wrist_cam:
                fixed_plane_points.append(pts_roi)
        backproject_ms = (time.perf_counter() - t_bp0) * 1000.0

        # 1. Multi-camera surfel fusion via EvidenceScene RevisableSurfelMap (lock-free, wide-room adaptive!)
        t_smap0 = time.perf_counter()
        surfel_voxel_m = float(self._voxel_size_m)
        total_in_pts = sum(len(p_arr) for _, p_arr in obs_by_cam.values())
        smap_obs_by_cam: dict[str, tuple[str, np.ndarray]] = obs_by_cam
        if obs_by_cam and total_in_pts > 40_000:
            p_min = np.min([p_arr.min(axis=0) for _, p_arr in obs_by_cam.values()], axis=0)
            p_max = np.max([p_arr.max(axis=0) for _, p_arr in obs_by_cam.values()], axis=0)
            spans = np.sort(np.maximum(p_max - p_min, 0.05))
            est_area = float(spans[1] * spans[2] + 0.5 * spans[0] * (spans[1] + spans[2]))
            if (est_area / max(surfel_voxel_m * surfel_voxel_m, 1e-6)) > 48_000.0:
                surfel_voxel_m = max(surfel_voxel_m, math.sqrt(est_area / 48_000.0))
        if obs_by_cam and total_in_pts > 180_000:
            decim = max(2, int(math.ceil(float(total_in_pts) / 180_000.0)))
            smap_obs_by_cam = {
                cid: (cid, np.ascontiguousarray(p_arr[::decim], dtype=np.float64))
                for cid, (_, p_arr) in obs_by_cam.items()
                if len(p_arr) > 0
            }
        smap_in_pts = sum(len(p_arr) for _, p_arr in smap_obs_by_cam.values())
        smap_max_voxels = max(65_536, min(262_144, smap_in_pts + 8_192))
        smap_max_bytes = max(64_000_000, smap_max_voxels * 512)
        smap: RevisableSurfelMap | None = None
        for _attempt in range(5):
            cand_smap = RevisableSurfelMap(
                voxel_size_m=surfel_voxel_m,
                maximum_voxels=smap_max_voxels,
                maximum_live_bytes=smap_max_bytes,
            )
            if not smap_obs_by_cam:
                smap = cand_smap
                break
            try:
                cand_smap.update(smap_obs_by_cam)
                smap = cand_smap
                break
            except ValueError as exc:
                msg = str(exc).lower()
                if ("budget" in msg or "voxel" in msg) and _attempt < 4:
                    surfel_voxel_m *= 1.6
                    smap_max_voxels = min(262_144, max(smap_max_voxels, int(smap_max_voxels * 1.5)))
                    smap_max_bytes = max(64_000_000, smap_max_voxels * 512)
                    continue
                raise
        assert smap is not None
        pts, support, cam_counts, vkeys = smap.snapshot(
            minimum_observation_support=1,
            maximum_point_count=self._max_points,
            include_voxel_keys=True,
        )
        total_surfels = int(len(pts))
        corroborated_count = int(np.sum(cam_counts >= 2)) if len(cam_counts) else 0

        inv_surfel_voxel = 1.0 / surfel_voxel_m
        surfel_rgb_arr, visible_voxels = _voxel_colors_and_visibility(cam_world_points, vkeys, inv_surfel_voxel)
        surfels_raw = (pts, surfel_rgb_arr, cam_counts)
        surfel_ms = (time.perf_counter() - t_smap0) * 1000.0

        # 2. Multi-camera rig 6-DoF Schur observability across corroborated landmarks (lock-free!)
        rig_obs: dict[str, Any] = {
            "status": "not_observable",
            "rank": 0,
            "required_rank": 6,
            "min_translational_sv": None,
            "condition_number": None,
            "reason": "insufficient_landmarks_or_cameras",
            "detail": "Rig evaluation requires at least 8 voxels shared by two or more cameras.",
        }
        if corroborated_count >= 8 and len(visible_voxels) == len(frames):
            corr_mask = cam_counts >= 2
            lm_pts = pts[corr_mask]
            sel_idx = np.linspace(0, len(lm_pts) - 1, min(16, len(lm_pts)), dtype=int)
            landmarks_map = {int(i): lm_pts[j] for i, j in enumerate(sel_idx)}
            pose_lm_obs = [
                (cam_i, lm_i, 1.0)
                for cam_i, frame in enumerate(frames)
                for lm_i, seen in enumerate(visible_voxels[frame.camera_id][corr_mask][sel_idx]) if seen
            ]
            ax, ay, _, _ = build_se3_landmark_jacobians(
                world_from_camera_poses=world_from_cam_map,
                landmarks_world_m=landmarks_map,
                pose_landmark_observations=pose_lm_obs,
                prior_pose_ids=(0,),
            )
            reports = [
                evaluate_schur_observability_gate(
                    pose_jacobian_ax=ax, landmark_jacobian_ay=ay,
                    candidate_pose_index=i, required_pose_rank=6,
                )
                for i in range(1, len(frames))
            ]
            rep = min(reports, key=lambda report: (report.admitted, report.marginal_pose_rank))
            rig_obs = {
                "status": "observable" if rep.admitted else "not_observable",
                "rank": int(rep.marginal_pose_rank),
                "required_rank": 6,
                "min_translational_sv": round(float(rep.translational_min_singular_value), 5),
                "condition_number": round(float(rep.translational_condition_number), 2),
                "reason": str(rep.reason),
                "detail": f"Schur 6-DoF marginal rank={rep.marginal_pose_rank}/6 across {len(world_from_cam_map)} calibrated RGB-D cameras",
            }

        # 3. Heavy mapping compute under `_mapping_lock` WITHOUT holding `_lock` so 30 Hz `track_step` & readers never stall!
        eff_clock_id = str(clock_id)
        with self._mapping_lock:
            with self._lock:
                base_head = self._store.snapshot()
                if base_head.cursor.epoch != ingest_epoch:
                    self._concurrency_counters["revision_conflicts"] += 1
                    raise RevisionConflict("Scene reset during RGB-D ingestion", cursor=base_head.cursor)
                if expected_cursor is not None:
                    try:
                        self._require_cursor(base_head, expected_cursor)
                    except RevisionConflict:
                        self._concurrency_counters["revision_conflicts"] += 1
                        raise
                prev_map_ns = self._last_mapping_obs_ns_by_clock.get(eff_clock_id)
                store_clk_ns_in = [
                    int(sem.observation_ns)
                    for sem in base_head.semantic_views.values()
                    if sem.sensor_clock_id == eff_clock_id and sem.observation_ns is not None
                ]
                max_known_in = max(
                    [*([] if prev_map_ns is None else [int(prev_map_ns)]), *store_clk_ns_in],
                    default=None,
                )
                if max_known_in is not None and safe_obs_ns < max_known_in:
                    if drop_stale_observation:
                        self._concurrency_counters["stale_mapping_dropped"] += 1
                        stale_out = self._serialize_snapshot_locked(base_head)
                        stale_out["stale_dropped"] = True
                        return stale_out
                    raise ValueError("RGB-D observation predates the last committed time on its clock")
                next_ingest_seq = self._ingest_seq + 1
                geom_epoch = self._geom_epoch
                geom_version_cursor = self._geom_version
                min_next_entity_seq = int(self._next_entity_seq)
                published_xyz_snap = dict(self._published_entity_xyz)
                receptacle_bounds_snap: list[tuple[float, float, float, float]] = []
                registered_receptacles_snap: list[dict[str, Any]] = []
                for rec_id, rec_obj in list(base_head.receptacles.items()):
                    ib = getattr(rec_obj, "interior_bounds_xy_m", None)
                    ob = getattr(rec_obj, "outer_bounds_xy_m", None) or ib
                    if ib is not None and len(ib) == 4 and ob is not None and len(ob) == 4:
                        ib_t = tuple(float(v) for v in ib)
                        ob_t = tuple(float(v) for v in ob)
                        receptacle_bounds_snap.append(ib_t)
                        registered_receptacles_snap.append(
                            {
                                "receptacle_id": str(rec_id),
                                "mode": str(getattr(rec_obj, "mode", "surface")),
                                "outer_bounds_xy_m": ob_t,
                                "interior_bounds_xy_m": ib_t,
                                "outer_polygon_xy_m": getattr(rec_obj, "outer_polygon_xy_m", None),
                                "interior_polygon_xy_m": getattr(rec_obj, "interior_polygon_xy_m", None),
                                "floor_z_m": float(getattr(rec_obj, "floor_z_m", getattr(rec_obj, "support_plane_z_m", 0.0))),
                                "rim_z_m": float(getattr(rec_obj, "rim_z_m", getattr(rec_obj, "floor_z_m", 0.0))),
                                "support_plane_z_m": float(getattr(rec_obj, "support_plane_z_m", 0.0)),
                                "wall_thickness_m": float(getattr(rec_obj, "wall_thickness_m", 0.0)),
                            }
                        )
                for reg_id, reg_obj in list(base_head.regions.items()):
                    if reg_id not in base_head.receptacles:
                        ib = getattr(reg_obj, "interior_bounds_xy_m", None)
                        ob = getattr(reg_obj, "outer_bounds_xy_m", None) or ib
                        if ib is not None and len(ib) == 4 and ob is not None and len(ob) == 4:
                            ib_t = tuple(float(v) for v in ib)
                            ob_t = tuple(float(v) for v in ob)
                            receptacle_bounds_snap.append(ib_t)
                            raw_rm = str(getattr(reg_obj, "mode", "surface")).strip().lower()
                            norm_rm = "container" if raw_rm in ("container", "concave_container") else "surface"
                            registered_receptacles_snap.append(
                                {
                                    "receptacle_id": str(reg_id),
                                    "mode": norm_rm,
                                    "outer_bounds_xy_m": ob_t,
                                    "interior_bounds_xy_m": ib_t,
                                    "outer_polygon_xy_m": None,
                                    "interior_polygon_xy_m": None,
                                    "floor_z_m": float(getattr(reg_obj, "floor_z_m", getattr(reg_obj, "support_plane_z_m", 0.0))),
                                    "rim_z_m": float(getattr(reg_obj, "rim_z_m", getattr(reg_obj, "floor_z_m", 0.0))),
                                    "support_plane_z_m": float(getattr(reg_obj, "support_plane_z_m", 0.0)),
                                    "wall_thickness_m": max(0.0, 0.5 * ((ob_t[1] - ob_t[0]) - (ib_t[1] - ib_t[0]))),
                                }
                            )

            cloud_hash = hashlib.sha256(
                f"{next_ingest_seq}:{total_surfels}:{corroborated_count}:{safe_obs_ns}".encode("utf-8")
            ).hexdigest()[:16]
            obs_id = observation_tag or f"rgbd-seq-{next_ingest_seq}-{cloud_hash}"

            # 3a. Persistent measured planar surface (support tabletop) — runs outside `_lock`!
            t_planar0 = time.perf_counter()
            fixed_anchor_plane_z: float | None = None
            if plane_hint is not None:
                p_owner = plane_hint.owner_id
                p_norm = np.asarray(plane_hint.normal, dtype=np.float64)
                p_norm = p_norm / max(1e-9, float(np.linalg.norm(p_norm)))
                p_off = float(plane_hint.offset_m)
                p_rmse = float(plane_hint.rmse_m)
            else:
                p_owner = "tabletop"
                # When fixed overhead + moving wrist cameras fuse together under "auto", anchor global
                # support plane estimation on fixed overhead points so near-field wrist views never drift it.
                use_fixed_anchor = bool(fixed_plane_points and wrist_cam_ids and fusion_policy != "uniform")
                plane_src = np.vstack(fixed_plane_points) if use_fixed_anchor else pts
                est_z = _estimate_dominant_horizontal_plane_z(plane_src)
                if use_fixed_anchor and est_z is not None:
                    fixed_anchor_plane_z = float(est_z)
                p_norm = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                p_off = -float(est_z) if est_z is not None else 0.0
                p_rmse = 0.004

            plane_z = -p_off / p_norm[2] if abs(p_norm[2]) > 0.5 else 0.0
            for cam_name, c_pts, c_rgb_u8, c_T in cam_world_points:
                dist_plane = np.abs(c_pts @ p_norm + p_off)
                p_mask = dist_plane <= 0.014
                p_count = int(np.sum(p_mask))
                if p_count >= 16:
                    self._planar.integrate_points(
                        c_pts[p_mask],
                        c_rgb_u8[p_mask],
                        plane_normal=p_norm,
                        plane_offset_m=p_off,
                        plane_support_count=p_count,
                        plane_rmse_m=p_rmse,
                        coordinate_frame=self._frame_id,
                        timestamp_ns=safe_obs_ns,
                        observation_id=f"{obs_id}:{cam_name}",
                        camera_id=cam_name,
                        frame_from_camera=c_T,
                    )

            pose_items: list[PoseBundleItem] = []
            unavailable_items: list[UnavailablePoseBundleItem] = []
            staged_xyz: dict[str, tuple[float, float, float]] = {}
            staged_primitives: dict[str, dict[str, Any]] = {}

            surf_snap = self._planar.snapshot(reference_timestamp_ns=safe_obs_ns)

            # 3b. Fixed support surface entity (`fixed_tabletop`) for surface-point picking & assessment
            table_mask = (np.abs(pts @ p_norm + p_off) <= 0.014) if len(pts) else np.zeros((0,), dtype=bool)
            table_pts = pts[table_mask] if len(pts) else np.zeros((0, 3), dtype=np.float64)
            table_sup = np.maximum(1, cam_counts[table_mask].astype(np.int64)) if len(table_pts) else np.zeros((0,), dtype=np.int64)
            geom_version_cursor += 1
            table_surf = (
                ObjectSurface.from_points(
                    "fixed_tabletop",
                    GeometryRef("evidencescene-rgbd", geom_epoch, geom_version_cursor),
                    (obs_id,),
                    table_pts,
                    table_sup,
                )
                if len(table_pts)
                else None
            )
            prior_gate = getattr(self, "_cached_identity_prior_gate", None)
            if prior_gate is None:
                prior_gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
                self._cached_identity_prior_gate = prior_gate
            pose_items.append(
                PoseBundleItem(
                    entity_id="fixed_tabletop",
                    scene_from_entity=np.eye(4, dtype=np.float64),
                    frame_id=self._frame_id,
                    gate=prior_gate,
                    source_id="calibrated_scene_frame",
                    observation_id=obs_id,
                    sensor_clock_id=eff_clock_id,
                    observation_ns=safe_obs_ns,
                    geometry=table_surf,
                    cause="observation",
                    tangent=PoseTangent("entity_from_scene", "right"),
                )
            )

            # 3c. Dynamic tabletop entities with real point-to-plane SE(3) observability gating
            for hint in entity_hints:
                eid = str(hint.entity_id)
                T_se = _normalize_se3(hint.scene_from_entity_4x4)
                pos = T_se[:3, 3]
                rot = T_se[:3, :3]
                shape = str(hint.shape_class or "box").lower()

                if len(pts):
                    rel_w = pts - pos[None, :]
                    r_xy = np.hypot(rel_w[:, 0], rel_w[:, 1])
                    ent_mask = (
                        (r_xy <= float(hint.crop_radius_xy_m))
                        & (np.abs(rel_w[:, 2]) <= float(hint.crop_half_z_m))
                        & (pts[:, 2] >= plane_z + 0.005)
                    )
                    ent_pts_w = pts[ent_mask]
                    ent_sup = np.maximum(1, cam_counts[ent_mask].astype(np.int64))
                    ent_rgb = surfel_rgb_arr[ent_mask] if len(surfel_rgb_arr) == len(pts) else None
                else:
                    ent_pts_w = np.zeros((0, 3), dtype=np.float64)
                    ent_sup = np.zeros((0,), dtype=np.int64)
                    ent_rgb = None

                if len(ent_pts_w) < 4:
                    if base_head.is_active(eid):
                        unavailable_items.append(
                            UnavailablePoseBundleItem(
                                entity_id=eid,
                                source_id=hint.source_id,
                                observation_id=obs_id,
                                sensor_clock_id=eff_clock_id,
                                observation_ns=safe_obs_ns,
                                reason="insufficient_visible_surfels",
                            )
                        )
                    continue

                ent_pts_local = (ent_pts_w - pos[None, :]) @ rot
                inv_sigma = 1.0 / 0.004
                w_obs_v = np.sqrt(ent_sup.astype(np.float64)) * inv_sigma
                if shape == "cylinder":
                    top_m = ent_pts_local[:, 2] >= 0.022
                    nr = np.hypot(ent_pts_local[:, 0], ent_pts_local[:, 1])
                    keep_j = top_m | (nr >= 1e-4)
                    if int(np.sum(keep_j)) < 5:
                        continue
                    pl = ent_pts_local[keep_j]
                    wo = w_obs_v[keep_j]
                    tm = top_m[keep_j]
                    nr_k = np.where(tm, 1.0, nr[keep_j])
                    n_loc = np.zeros_like(pl)
                    n_loc[tm, 2] = 1.0
                    n_loc[~tm, 0] = pl[~tm, 0] / nr_k[~tm]
                    n_loc[~tm, 1] = pl[~tm, 1] / nr_k[~tm]
                else:
                    if len(ent_pts_local) < 5:
                        continue
                    pl = ent_pts_local
                    wo = w_obs_v
                    ax_idx = np.argmax(np.abs(pl), axis=1)
                    n_loc = np.zeros_like(pl)
                    row_arange = np.arange(len(pl))
                    n_loc[row_arange, ax_idx] = np.where(pl[row_arange, ax_idx] >= 0.0, 1.0, -1.0)
                rot_rows = np.cross(pl, n_loc)
                A_ent = np.hstack([rot_rows, n_loc]) * wo[:, None]
                req_rank = 5 if shape == "cylinder" else 6
                gate = evaluate_schur_observability_gate(
                    pose_jacobian_ax=A_ent,
                    candidate_pose_index=0,
                    required_pose_rank=req_rank,
                )
                if not gate.admitted:
                    if base_head.is_active(eid):
                        unavailable_items.append(
                            UnavailablePoseBundleItem(
                                entity_id=eid,
                                source_id=hint.source_id,
                                observation_id=obs_id,
                                sensor_clock_id=eff_clock_id,
                                observation_ns=safe_obs_ns,
                                reason=str(gate.reason),
                            )
                        )
                    continue

                prev_xyz = published_xyz_snap.get(eid)
                cur_xyz = (float(pos[0]), float(pos[1]), float(pos[2]))
                cause = "physical_motion" if (prev_xyz is not None and math.dist(prev_xyz, cur_xyz) > 0.005) else "observation"
                staged_xyz[eid] = cur_xyz

                mean_rgb = (
                    [round(float(c), 3) for c in np.median(ent_rgb, axis=0).tolist()]
                    if (ent_rgb is not None and len(ent_rgb))
                    else [0.75, 0.78, 0.82]
                )
                if shape == "cylinder":
                    r_loc = np.hypot(ent_pts_local[:, 0], ent_pts_local[:, 1])
                    staged_primitives[eid] = {
                        "shape": "cylinder",
                        "radius_m": round(max(0.012, float(np.percentile(r_loc, 85))), 4),
                        "z_min_m": round(float(np.percentile(ent_pts_local[:, 2], 5)), 4),
                        "z_max_m": round(float(np.percentile(ent_pts_local[:, 2], 95)), 4),
                        "mean_rgb": mean_rgb,
                        "measured_points": int(len(ent_pts_local)),
                    }
                else:
                    p_lo = np.percentile(ent_pts_local, 5, axis=0)
                    p_hi = np.percentile(ent_pts_local, 95, axis=0)
                    staged_primitives[eid] = {
                        "shape": "box",
                        "min_m": [round(float(v), 4) for v in p_lo.tolist()],
                        "max_m": [round(float(v), 4) for v in p_hi.tolist()],
                        "mean_rgb": mean_rgb,
                        "measured_points": int(len(ent_pts_local)),
                    }

                geom_version_cursor += 1
                ent_surf = ObjectSurface.from_points(
                    eid,
                    GeometryRef("evidencescene-rgbd", geom_epoch, geom_version_cursor),
                    (obs_id,),
                    ent_pts_local,
                    ent_sup,
                )
                pose_items.append(
                    PoseBundleItem(
                        entity_id=eid,
                        scene_from_entity=T_se,
                        frame_id=self._frame_id,
                        gate=gate,
                        source_id=hint.source_id,
                        observation_id=obs_id,
                        sensor_clock_id=eff_clock_id,
                        observation_ns=safe_obs_ns,
                        geometry=ent_surf,
                        cause=cause,
                        tangent=PoseTangent("scene_from_entity", "right"),
                    )
                )

            # 3d. Pillars 1, 2 & 4: Dual-mode 3D volumetric entity graph + selective clearance field + optional atomic 4D tracking
            # Skipped completely when all flags are False (zero v4 overhead on legacy `ingest_rgbd_bundle`!).
            planar_ms = (time.perf_counter() - t_planar0) * 1000.0
            volumetric_graph_ms = 0.0
            tracking_ms = 0.0
            clearance_field_ms = 0.0
            vol_enabled = bool(enable_entity_graph) or bool(mask_hints)
            clearance_enabled = bool(enable_clearance_field)
            tracking_enabled = bool(enable_tracking)
            vol_states: Mapping[str, Any] | None = None
            vol_edges = None
            vol_metrics: dict[str, Any] | None = None
            clearance_ref: GeometryRef | object = _UNSET
            vol_views: list[CalibratedViewAdapter] | None = None
            new_support_z: float | None = None
            new_support_planes: tuple[dict[str, Any], ...] = ()
            track_step_res: dict[str, Any] | None = None
            track_prov_next_cur: SceneCursor | None = None
            track_t0 = time.perf_counter()

            if vol_enabled or clearance_enabled or tracking_enabled:
                vol_views = [
                    CalibratedViewAdapter(
                        camera_id=pf["camera_id"],
                        rgb_u8=pf["rgb_u8"],
                        depth_m=pf["depth_f32"],
                        intrinsics_3x3=pf["K"],
                        world_from_camera_4x4=pf["T"],
                        min_depth_m=float(pf.get("min_depth_m", 0.03)),
                        max_depth_m=float(pf.get("max_depth_m", 4.00)),
                        valid_mask=pf["valid_mask"],
                        exclude_mask=pf["exclude_mask"],
                        camera_role=str(pf.get("camera_role", "fixed_world")),
                        far_plane_is_free_space=bool(pf.get("far_plane_is_free_space", False)),
                    )
                    for pf in prepared_frames
                ]
                next_cur = SceneCursor(base_head.cursor.scene_id, base_head.cursor.epoch, base_head.cursor.revision + 1)
                if vol_enabled:
                    t_vg0 = time.perf_counter()
                    verified_anchors = {
                        eid: lc.world_xyz_m
                        for eid, lc in base_head.entity_lifecycles.items()
                        if lc.state in ("in_fov_verified", "relocated_verified")
                        and lc.world_xyz_m is not None
                        and lc.fov_status == "in_fov"
                    }
                    reach_envelopes = self._extract_reach_envelopes_locked(
                        base_head,
                        incoming_robot_state=robot_state,
                        effector_poses_world=effector_poses_world,
                    )
                    vol_res = build_volumetric_entity_graph(
                        vol_views,
                        mask_hints=mask_hints,
                        support_plane_z_m=(
                            plane_z
                            if plane_hint is not None
                            else fixed_anchor_plane_z
                        ),
                        prev_states=base_head.entity_states_3d,
                        verified_entity_anchors=verified_anchors or None,
                        cursor=next_cur,
                        voxel_size_m=float(entity_graph_voxel_size_m),
                        stride=max(1, min(step, 2)),
                        min_cluster_points=int(entity_graph_min_points),
                        max_entities=int(entity_graph_max_entities),
                        min_next_entity_seq=min_next_entity_seq,
                        roi_bounds_m=roi_bounds_m,
                        clustering_mode=str(entity_graph_mode),
                        robot_link_capsules_world=norm_robot_capsules or None,
                        unmerge_crowded_clusters=unmerge_crowded_clusters,
                        receptacle_bounds_xy=receptacle_bounds_snap,
                        registered_receptacles=registered_receptacles_snap,
                        receptacle_residual_min_height_m=receptacle_residual_min_height_m,
                        anti_split_3d=anti_split_3d,
                        reach_envelopes=reach_envelopes or None,
                    )
                    volumetric_graph_ms = (time.perf_counter() - t_vg0) * 1000.0
                    vol_states = vol_res.entity_states_3d
                    vol_edges = vol_res.relation_edges
                    vol_metrics = {"mode": vol_res.mode, "latency_ms": round(vol_res.latency_ms, 4), **dict(vol_res.metrics)}
                    new_support_z = float(vol_res.support_plane_z_m)
                    new_support_planes = tuple(dict(pl) for pl in (vol_res.support_planes or ()))

                if vol_enabled or tracking_enabled:
                    t_tr0 = time.perf_counter()
                    eff_support_z = (
                        float(new_support_z)
                        if new_support_z is not None
                        else (float(plane_z) if plane_hint is not None else float(self._last_support_plane_z_m))
                    )
                    with self._tracking_lock:
                        has_prior_tracked = bool(
                            base_head.entity_states_3d
                            or base_head.entity_tracks_4d
                            or base_head.entity_lifecycles
                            or self._tracker_4d.background_seeded
                        )
                        if vol_enabled and vol_states is not None and (not tracking_enabled or not has_prior_tracked):
                            self._tracker_4d.sync_from_entity_states(vol_states, support_plane_z_m=eff_support_z)
                        elif vol_enabled and vol_states is not None and mask_hints:
                            # Explicitly mask-hinted entities added on later frames are intentional targets, not intruders.
                            mask_hint_ids = {
                                str(h.entity_id_hint)
                                for h in mask_hints
                                if getattr(h, "entity_id_hint", None)
                            }
                            explicit_states = {
                                eid: st for eid, st in vol_states.items() if eid in mask_hint_ids
                            }
                            if explicit_states:
                                self._tracker_4d.sync_from_entity_states(explicit_states, support_plane_z_m=eff_support_z)
                        seeded_clusters: list[dict[str, Any]] | None = None
                        if not self._tracker_4d.background_seeded and vol_views:
                            seeded_clusters = self._tracker_4d.seed_static_background(
                                vol_views,
                                support_plane_z_m=eff_support_z,
                                robot_link_capsules_world=norm_robot_capsules or None,
                            )
                        if tracking_enabled:
                            track_t0 = time.perf_counter()
                            track_prov_next_cur = next_cur
                            if has_prior_tracked:
                                prev_states_for_track = dict(base_head.entity_states_3d)
                                if vol_states is not None:
                                    retired_ids = set(vol_metrics.get("dedup_retired_ids", ()) if vol_metrics else ())
                                    for vst in vol_states.values():
                                        pr_id = getattr(vst, "promoted_from_residual_id", None)
                                        if pr_id:
                                            retired_ids.add(str(pr_id))
                                    for rid_dedup in retired_ids:
                                        prev_states_for_track.pop(rid_dedup, None)
                                if vol_states is not None and mask_hints:
                                    for h in mask_hints:
                                        hid = getattr(h, "entity_id_hint", None)
                                        if hid and str(hid) in vol_states:
                                            prev_states_for_track[str(hid)] = vol_states[str(hid)]
                            else:
                                prev_states_for_track = dict(vol_states) if vol_states is not None else dict(base_head.entity_states_3d)
                            track_step_res = self._tracker_4d.step(
                                vol_views,
                                next_cursor=next_cur,
                                observation_ns=safe_obs_ns,
                                sensor_clock_id=eff_clock_id,
                                prev_tracks=base_head.entity_tracks_4d,
                                prev_states_3d=prev_states_for_track,
                                prev_lifecycles=base_head.entity_lifecycles,
                                entity_ids=tracking_entity_ids,
                                effector_poses_world=effector_poses_world,
                                detect_intruders=detect_intruders,
                                support_plane_z_m=eff_support_z,
                                precomputed_ws_clusters=seeded_clusters,
                                robot_link_capsules_world=norm_robot_capsules or None,
                            )
                            if vol_enabled and vol_states is not None:
                                if has_prior_tracked:
                                    # Sync any newly persistent Pillar 1 entities after intruder check completes.
                                    self._tracker_4d.sync_from_entity_states(vol_states, support_plane_z_m=eff_support_z)
                                # Keep full-resolution Pillar 1 ObjectState3D for entities segmented this tick,
                                # and never resurrect entities that Pillar 1 observed gone or the tracker marked
                                # `missing_after_revisit`.
                                lc_updates = track_step_res.get("lifecycle_updates") or {}
                                merged_st = dict(vol_states)
                                retired_shadow_ids = set(vol_metrics.get("dedup_retired_ids", ()) if vol_metrics else ())
                                for vst in vol_states.values():
                                    pr_id = getattr(vst, "promoted_from_residual_id", None)
                                    if pr_id:
                                        retired_shadow_ids.add(str(pr_id))
                                for teid, tst in track_step_res["states_3d"].items():
                                    if teid in merged_st or teid in retired_shadow_ids:
                                        continue
                                    lc_u = lc_updates.get(teid)
                                    lc_st = lc_u.get("state") if isinstance(lc_u, Mapping) else None
                                    if lc_st == "missing_after_revisit":
                                        continue
                                    if teid in base_head.entity_states_3d:
                                        is_held = (lc_st in ("held_by_effector", "attached_to_effector")) or (
                                            getattr(tst, "visibility", None) == "held"
                                        )
                                        is_relocalized = bool(isinstance(lc_u, Mapping) and lc_u.get("newly_verified"))
                                        if not (is_held or is_relocalized):
                                            continue
                                    merged_st[teid] = tst
                                vol_states = merged_st
                            else:
                                vol_states = dict(track_step_res["states_3d"])
                    tracking_ms = (time.perf_counter() - t_tr0) * 1000.0

                if clearance_enabled:
                    t_cf0 = time.perf_counter()
                    cf_ver = self._clearance_field.integrate_views(
                        vol_views,
                        stride=max(1, min(step, 2)),
                        carve_free_space=True,
                        replace_views=False,
                        robot_link_capsules_world=norm_robot_capsules or None,
                    )
                    clearance_field_ms = (time.perf_counter() - t_cf0) * 1000.0
                    clearance_ref = GeometryRef("clearance-field", geom_epoch, cf_ver)

            # Precompute coarse RGB-D signatures & RegisteredDepth digests outside `_lock` so `_lock` hold stays <0.2 ms!
            t_commit0 = time.perf_counter()
            from evidencescene.spatial_relations import SupportingObservation
            from evidencescene.spatial_relations.camera import (
                compute_camera_calibration_id,
                masked_depth_m_to_uint16_mm,
            )

            for pf in prepared_frames:
                pf["observation_id"] = f"{observation_tag or 'rgbd'}_{next_ingest_seq}_{safe_obs_ns}_{pf['camera_id']}"
                vm_b = np.asarray(pf["valid_mask"], dtype=np.bool_) if pf["valid_mask"] is not None else None
                em_b = np.asarray(pf["exclude_mask"], dtype=np.bool_) if pf["exclude_mask"] is not None else None
                pf["vm_b"] = vm_b
                pf["em_b"] = em_b
                pf["sig"] = _rgbd_buffer_sample_sig(pf["rgb_u8"], pf["depth_f32"], vm_b, em_b)

            # Fast O(1) pool peek to avoid redundant uint16/SHA-256 on identical repeated frames
            with self._lock:
                for pf in prepared_frames:
                    hit_mm = self._peek_rgbd_depth_digest_locked(
                        rgb_u8=pf["rgb_u8"],
                        depth_f32=pf["depth_f32"],
                        vm_b=pf["vm_b"],
                        em_b=pf["em_b"],
                        sig=pf["sig"],
                        min_depth_m=pf["min_depth_m"],
                        max_depth_m=pf["max_depth_m"],
                    )
                    if hit_mm is not None:
                        pf["depth_mm_bytes"], pf["depth_mm_sha256"] = hit_mm
                    else:
                        pf["depth_mm_bytes"] = None
                        pf["depth_mm_sha256"] = None

            sem_obs_list: list[SemanticObservation] = []
            for pf in prepared_frames:
                if pf["depth_mm_bytes"] is None or pf["depth_mm_sha256"] is None:
                    mm_bytes = masked_depth_m_to_uint16_mm(
                        pf["depth_f32"],
                        min_depth_m=pf["min_depth_m"],
                        max_depth_m=pf["max_depth_m"],
                        valid_mask=pf["vm_b"],
                        exclude_mask=pf["em_b"],
                    ).tobytes()
                    mm_sha = hashlib.sha256(mm_bytes).hexdigest()
                    pf["depth_mm_bytes"] = mm_bytes
                    pf["depth_mm_sha256"] = mm_sha
                K_mat = pf["K"]
                h_fr, w_fr = pf["depth_f32"].shape[:2]
                cal_id = compute_camera_calibration_id(
                    K_mat,
                    pf["pos"],
                    pf["quat_wxyz"],
                    image_height=int(h_fr),
                    image_width=int(w_fr),
                    camera_convention="opencv",
                )
                pf["cal_id"] = cal_id
                sem_obs_list.append(
                    SemanticObservation(
                        source_id=pf["camera_id"],
                        observation_id=pf["observation_id"],
                        model_id="evidencescene-runtime-rgbd",
                        model_revision="4.0",
                        image_width=int(w_fr),
                        image_height=int(h_fr),
                        candidates=(),
                        sensor_clock_id=eff_clock_id,
                        observation_ns=safe_obs_ns,
                        registered_depth=RegisteredDepth(
                            camera_frame=pf["camera_id"],
                            calibration_id=cal_id,
                            depth_mm_sha256=pf["depth_mm_sha256"],
                            intrinsics=(float(K_mat[0, 0]), float(K_mat[1, 1]), float(K_mat[0, 2]), float(K_mat[1, 2])),
                        ),
                    )
                )

            # 3e. Sub-millisecond atomic SceneStore commit under `_lock` (rebases cleanly if `track_step` advanced head!)
            tracking_receipt_dict: dict[str, Any] | None = None
            with self._lock:
                cur_head = self._store.snapshot()
                if cur_head.cursor.epoch != ingest_epoch:
                    self._concurrency_counters["revision_conflicts"] += 1
                    raise RevisionConflict("Scene reset during RGB-D ingestion", cursor=cur_head.cursor)
                if expected_cursor is not None:
                    try:
                        self._require_cursor(cur_head, expected_cursor)
                    except RevisionConflict:
                        self._concurrency_counters["revision_conflicts"] += 1
                        raise
                rebased = cur_head.cursor != base_head.cursor
                if rebased:
                    self._concurrency_counters["mapping_rebased_commits"] += 1
                    # Non-clobbering rebase: preserve fresher 3D entity states written by concurrent fast `track_step`
                    if vol_enabled and vol_states is not None:
                        merged_vol = dict(vol_states)
                        for eid, tr in cur_head.entity_tracks_4d.items():
                            if (
                                isinstance(tr, EntityTrack4D)
                                and tr.samples
                                and int(tr.samples[-1].revision) > int(base_head.cursor.revision)
                                and eid in cur_head.entity_states_3d
                            ):
                                merged_vol[eid] = cur_head.entity_states_3d[eid]
                        vol_states = merged_vol
                    if unavailable_items:
                        unavailable_items = [u for u in unavailable_items if cur_head.is_active(u.entity_id)]

                final_next_cur = SceneCursor(cur_head.cursor.scene_id, cur_head.cursor.epoch, cur_head.cursor.revision + 1)

                # Stage VO-bridged fixture baseline refinement (committed atomically inside commit_bundle)
                ep_snap_info = self._epoch_fixture_snapshots.get(int(cur_head.cursor.epoch))
                staged_rev_e: dict[str, Any] | None = None
                staged_pri_e: dict[str, Any] | None = None
                if ep_snap_info is not None and not ep_snap_info.get("refined"):
                    staged_rev_e = ep_snap_info.get("pending_rev")
                    staged_pri_e = ep_snap_info.get("pending_pri")
                    if (
                        not ep_snap_info.get("vo_abstained")
                        and ep_snap_info.get("T_old_from_cam") is not None
                        and ep_snap_info.get("vo_camera_id") is not None
                    ):
                        vo_cid = str(ep_snap_info["vo_camera_id"])
                        matched_pf = next((pf for pf in prepared_frames if str(pf["camera_id"]) == vo_cid), None)
                        if matched_pf is not None:
                            T_actual_new = np.asarray(matched_pf["T"], dtype=np.float64).reshape(4, 4)
                            T_in_vo = np.asarray(ep_snap_info["T_in_vo"], dtype=np.float64).reshape(4, 4)
                            if float(np.max(np.abs(T_actual_new - T_in_vo))) > 1e-5:
                                T_exact = T_actual_new @ np.linalg.inv(
                                    np.asarray(ep_snap_info["T_old_from_cam"], dtype=np.float64).reshape(4, 4)
                                )
                                staged_rev_e, staged_pri_e = self._transform_fixture_baselines_se3(
                                    ep_snap_info["old_rev"],
                                    ep_snap_info["old_pri"],
                                    T_exact,
                                    int(cur_head.cursor.epoch),
                                    vo_aligned=True,
                                )

                # Prepare optional atomic 4D tracking updates for the exact same commit revision!
                tracks_commit: dict[str, Any] | None = None
                lc_commit: dict[str, EntityLifecycleRecord] | None = None
                commit_cause = "observation"
                if track_step_res is not None:
                    if track_step_res["events"]:
                        commit_cause = "physical_motion"
                    tracks_commit = dict(track_step_res["tracks"]) if track_step_res["tracks"] else None
                    if rebased and tracks_commit:
                        for eid, tr in list(tracks_commit.items()):
                            head_tr = cur_head.entity_tracks_4d.get(eid)
                            if (
                                isinstance(head_tr, EntityTrack4D)
                                and head_tr.samples
                                and int(head_tr.samples[-1].revision) > int(base_head.cursor.revision)
                                and (
                                    not isinstance(tr, EntityTrack4D)
                                    or not tr.samples
                                    or int(head_tr.samples[-1].observation_ns) >= int(tr.samples[-1].observation_ns)
                                )
                            ):
                                tracks_commit[eid] = head_tr
                            elif (
                                track_prov_next_cur is not None
                                and isinstance(tr, EntityTrack4D)
                                and tr.samples
                                and int(tr.samples[-1].revision) == int(track_prov_next_cur.revision)
                            ):
                                new_samples = (*tr.samples[:-1], _dc_replace(tr.samples[-1], revision=int(final_next_cur.revision)))
                                tracks_commit[eid] = _dc_replace(tr, samples=new_samples)
                    eff_st_commit = norm_station if norm_station is not _UNSET else cur_head.station_xyyaw
                    lc_map: dict[str, EntityLifecycleRecord] = {}
                    for eid, upd in track_step_res["lifecycle_updates"].items():
                        prev_lc = cur_head.entity_lifecycles.get(eid)
                        base_lc = base_head.entity_lifecycles.get(eid)
                        # Preserve fresher lifecycle transitions committed concurrently during rebase.
                        if rebased and prev_lc is not None and prev_lc != base_lc:
                            head_tr = cur_head.entity_tracks_4d.get(eid)
                            head_tr_newer = (
                                isinstance(head_tr, EntityTrack4D)
                                and bool(head_tr.samples)
                                and int(head_tr.samples[-1].observation_ns) > safe_obs_ns
                            )
                            if prev_lc.state in ("held_by_effector", "post_release_settling") or head_tr_newer:
                                continue
                        newly_ver = bool(
                            upd.get(
                                "newly_verified",
                                upd["state"] in ("in_fov_verified", "relocated_verified", "post_release_settling"),
                            )
                        )
                        last_cur = final_next_cur if newly_ver else (prev_lc.last_verified_cursor if prev_lc is not None else None)
                        age_rev = 0 if newly_ver else (max(0, final_next_cur.revision - last_cur.revision) if last_cur is not None else 0)
                        lc_map[eid] = EntityLifecycleRecord(
                            entity_id=eid,
                            state=str(upd["state"]),
                            world_xyz_m=upd.get("world_xyz_m"),
                            last_verified_cursor=last_cur,
                            last_station_xyyaw=eff_st_commit,
                            age_revisions=age_rev,
                            fov_status=str(upd.get("fov_status", "unknown")),
                            observing_camera_id=upd.get("observing_camera_id"),
                            effector_id=upd.get("effector_id"),
                            reason=str(upd.get("reason", "")),
                            metrics=dict(upd.get("metrics", {})),
                        )
                    lc_commit = lc_map or None

                surface_items: list[SurfaceBundleItem] = []
                prev_surf = cur_head.surfaces.get(p_owner)
                if surf_snap.ready and (
                    prev_surf is None
                    or (surf_snap.epoch, surf_snap.version) > (prev_surf.reference.owner_epoch, prev_surf.reference.owner_version)
                ):
                    surface_items.append(
                        SurfaceBundleItem(
                            owner_id=p_owner,
                            source=surf_snap,
                            sensor_clock_id=eff_clock_id,
                            cause="observation",
                        )
                    )

                rs_delta, rs_lc, rs_tr, _, pending_releases = self._reconcile_tracker_drops_and_robot_state_locked(
                    cur_head,
                    lc_commit,
                    robot_state,
                    bundle_clock_id=eff_clock_id,
                    bundle_observation_ns=safe_obs_ns,
                )
                if rs_lc:
                    lc_commit = {**(lc_commit or {}), **rs_lc}
                if rs_tr:
                    tracks_commit = {**(tracks_commit or {}), **rs_tr}

                (
                    states_for_commit,
                    replace_states_for_commit,
                    lc_for_commit,
                    replace_lc_for_commit,
                    tracks_for_commit,
                    replace_tracks_for_commit,
                    edges_for_commit,
                    evicted_auto_ids,
                ) = self._compact_auto_entities_locked(
                    cur_head,
                    entity_states_3d=vol_states,
                    replace_entity_states_3d=vol_enabled,
                    entity_lifecycles=lc_commit,
                    entity_tracks_4d=tracks_commit,
                    relation_edges=vol_edges,
                )

                snap = self._store.commit_bundle(
                    cur_head.cursor,
                    surfaces=surface_items,
                    poses=pose_items,
                    unavailable_poses=unavailable_items,
                    semantic_views=sem_obs_list,
                    entity_lifecycles=lc_for_commit,
                    replace_entity_lifecycles=replace_lc_for_commit,
                    entity_states_3d=states_for_commit,
                    replace_entity_states_3d=replace_states_for_commit,
                    relation_edges=edges_for_commit,
                    entity_tracks_4d=tracks_for_commit,
                    replace_entity_tracks_4d=replace_tracks_for_commit,
                    clearance_field_ref=clearance_ref,
                    vo_alignments=vo_alignments_commit,
                    station_xyyaw=norm_station,
                    robot_states=rs_delta,
                    prismatic_baselines=staged_pri_e,
                    revolute_baselines=staged_rev_e,
                    cause=commit_cause,
                )
                self._apply_evicted_auto_entities_locked(evicted_auto_ids)
                if ep_snap_info is not None and not ep_snap_info.get("refined"):
                    ep_snap_info["pending_rev"] = None
                    ep_snap_info["pending_pri"] = None
                    ep_snap_info["refined"] = True
                if self._prev_epoch_vo_ref_views:
                    self._prev_epoch_vo_ref_views = []
                    self._prev_epoch_vo_dyn = {}
                if self._store.baseline_cursor() is None:
                    self._store.set_baseline_cursor(snap.cursor)
                pub_ns = int(snap.published_monotonic_ns)
                cal_views_bundle: dict[str, Any] = {}
                buf_ids_bundle: dict[str, int] = {}
                vbufs_bundle: dict[str, VerifiedDepthBuffer] = {}
                pub_ns_bundle: dict[str, int] = {}
                supporting_bundle: dict[str, SupportingObservation] = {}
                cam_stations_bundle: dict[str, Any] = {}
                try:
                    for pf in prepared_frames:
                        obs_obj, bid, vbuf = self._dedup_pin_rgbd_view_locked(
                            camera_id=pf["camera_id"],
                            observation_id=pf["observation_id"],
                            rgb_u8=pf["rgb_u8"],
                            depth_f32=pf["depth_f32"],
                            intrinsics_3x3=pf["K"],
                            camera_position_m=pf["pos"],
                            camera_quaternion_wxyz=pf["quat_wxyz"],
                            sensor_clock_id=eff_clock_id,
                            observation_ns=safe_obs_ns,
                            valid_mask=pf["vm_b"],
                            exclude_mask=pf["em_b"],
                            camera_role=pf["camera_role"],
                            min_depth_m=pf["min_depth_m"],
                            max_depth_m=pf["max_depth_m"],
                            far_plane_is_free_space=bool(pf.get("far_plane_is_free_space", False)),
                            precomputed_sig=pf["sig"],
                            precomputed_depth_mm_bytes=pf["depth_mm_bytes"],
                            precomputed_depth_mm_sha256=pf["depth_mm_sha256"],
                        )
                        cid = pf["camera_id"]
                        cal_views_bundle[cid] = obs_obj
                        buf_ids_bundle[cid] = bid
                        vbufs_bundle[cid] = vbuf
                        pub_ns_bundle[cid] = pub_ns
                        cam_stations_bundle[cid] = snap.station_xyyaw
                        supporting_bundle[cid] = SupportingObservation(
                            camera_id=cid,
                            observation_id=pf["observation_id"],
                            sensor_clock_id=eff_clock_id,
                            observation_ns=safe_obs_ns,
                            publication_ns=pub_ns,
                            revision=int(snap.cursor.revision),
                            epoch=int(snap.cursor.epoch),
                        )
                except Exception:
                    self._release_buf_ids_locked(buf_ids_bundle)
                    raise

                self._ingest_seq = next_ingest_seq
                self._geom_version = geom_version_cursor
                prev_clock_id = self._last_clock_id
                self._last_clock_id = eff_clock_id
                self._last_mapping_obs_ns_by_clock[eff_clock_id] = max(
                    int(self._last_mapping_obs_ns_by_clock.get(eff_clock_id, -1)),
                    safe_obs_ns,
                )
                if track_step_res is not None:
                    self._last_track_obs_ns_by_clock[eff_clock_id] = max(
                        int(self._last_track_obs_ns_by_clock.get(eff_clock_id, -1)),
                        safe_obs_ns,
                    )
                    self._concurrency_counters["track_commits"] += 1
                    tr_receipt = TrackingStepReceipt(
                        cursor=snap.cursor,
                        tracks=tracks_commit or {},
                        events=track_step_res["events"],
                        intruder_verdict=track_step_res["intruder_verdict"],
                        latency_ms=(time.perf_counter() - track_t0) * 1000.0,
                        metrics={
                            "cause": commit_cause,
                            "tracked_entity_count": len(tracks_commit or {}),
                            "compute_ms": round(float(track_step_res["latency_ms"]), 4),
                            "rebased": rebased,
                            "atomic_with_ingest": True,
                        },
                    )
                    tracking_receipt_dict = tr_receipt.to_dict()
                self._last_obs_ns = max(self._last_obs_ns, safe_obs_ns) if eff_clock_id == prev_clock_id else safe_obs_ns
                self._evidence_source = str(evidence_source)
                self._last_ray_views = ray_views_bundle
                if new_support_z is not None:
                    self._last_support_plane_z_m = new_support_z
                if new_support_planes:
                    self._last_support_planes = new_support_planes
                self._support_planes_by_cursor[(int(snap.cursor.epoch), int(snap.cursor.revision))] = (
                    float(self._last_support_plane_z_m),
                    self._last_support_planes,
                )
                if len(self._support_planes_by_cursor) > 256:
                    for old_k in sorted(self._support_planes_by_cursor.keys())[: len(self._support_planes_by_cursor) - 256]:
                        self._support_planes_by_cursor.pop(old_k, None)
                if vol_enabled:
                    if vol_metrics is not None and "next_entity_seq" in vol_metrics:
                        self._next_entity_seq = max(self._next_entity_seq, int(vol_metrics["next_entity_seq"]))
                    if vol_states:
                        self._advance_entity_seq_locked(vol_states.keys())
                if staged_xyz:
                    self._advance_entity_seq_locked(staged_xyz.keys())
                self._published_entity_xyz.update(staged_xyz)
                self._entity_measured_primitives.update(staged_primitives)
                self._last_cameras = cameras_meta
                self._last_cameras_used = list(obs_by_cam.keys())
                self._last_camera_views = dict(cal_views_bundle)
                if vol_views is not None:
                    self._last_volumetric_views = list(vol_views)
                else:
                    self._last_volumetric_views = []
                self._last_robot_link_capsules_world = (
                    self._snapshot_robot_capsules_locked(snap) if snap.robot_states else norm_robot_capsules
                )
                ref_poses_xyz: dict[str, tuple[float, float, float]] = {}
                if effector_poses_world:
                    for ref_id, raw_pose in effector_poses_world.items():
                        arr_p = np.asarray(raw_pose, dtype=np.float64)
                        if arr_p.shape == (4, 4):
                            xyz_p = arr_p[:3, 3]
                        elif arr_p.size >= 3:
                            xyz_p = arr_p.reshape(-1)[:3]
                        else:
                            continue
                        if np.isfinite(xyz_p).all():
                            ref_poses_xyz[str(ref_id)] = (float(xyz_p[0]), float(xyz_p[1]), float(xyz_p[2]))
                self._store_rgbd_views_locked(
                    snap.cursor,
                    cal_views_bundle,
                    observation_ns=safe_obs_ns,
                    sensor_clock_id=eff_clock_id,
                    buf_ids=buf_ids_bundle,
                    record_meta={
                        "verified_depth": vbufs_bundle,
                        "publication_ns": pub_ns_bundle,
                        "supporting": supporting_bundle,
                        "reference_poses_xyz_m": ref_poses_xyz,
                        "updated_cameras": tuple(cal_views_bundle.keys()),
                        "camera_stations": cam_stations_bundle,
                        "evidence_source": str(evidence_source),
                    },
                )
                self._last_surfels_raw = surfels_raw
                self._last_surfels = None
                self._last_corroborated = corroborated_count
                self._last_total_surfels = total_surfels
                self._last_rig_observability = rig_obs
                self._last_wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
                self._concurrency_counters["mapping_commits"] += 1
                ser_meta = (
                    dict(self._entity_measured_primitives),
                    self._evidence_source,
                    self._last_clock_id,
                    self._last_obs_ns,
                    list(self._last_cameras_used),
                    list(self._last_cameras),
                    dict(self._last_rig_observability),
                    self._last_total_surfels,
                    self._last_corroborated,
                    self._last_wall_ms,
                )
            # Execute DynamicTracker4D mutations OUTSIDE `_lock` under `_tracking_lock` (strict lock order).
            if pending_releases or evicted_auto_ids:
                with self._tracking_lock:
                    for rel_eid, rel_xyz in pending_releases:
                        self._tracker_4d.notify_released(rel_eid, anchor_xyz_m=rel_xyz)
                    if evicted_auto_ids:
                        self._tracker_4d.evict_entities(evicted_auto_ids)
            # Serialize JSON snapshot OUTSIDE `_lock` so concurrent `track_step` & readers never wait!
            out_dict = self._serialize_snapshot_with_meta(snap, ser_meta)
            out_dict["support_plane_z_m"] = float(self._last_support_plane_z_m)
            out_dict["support_planes"] = [dict(pl) for pl in self._last_support_planes]
            out_dict["reference_poses_xyz_m"] = {k: list(v) for k, v in ref_poses_xyz.items()}
            out_dict["evicted_auto_entity_count"] = int(len(evicted_auto_ids))
            if vol_metrics is not None:
                vol_metrics["evicted_auto_entity_count"] = int(len(evicted_auto_ids))
                out_dict["volumetric_graph"] = vol_metrics
            if tracking_receipt_dict is not None:
                out_dict["tracking"] = tracking_receipt_dict
            hash_and_commit_ms = (time.perf_counter() - t_commit0) * 1000.0
            total_ingest_ms = (time.perf_counter() - t_ingest_perf0) * 1000.0
            out_dict["ingest_timing_ms"] = {
                "backproject_ms": round(backproject_ms, 3),
                "surfel_ms": round(surfel_ms, 3),
                "planar_ms": round(planar_ms, 3),
                "volumetric_graph_ms": round(volumetric_graph_ms, 3),
                "clearance_field_ms": round(clearance_field_ms, 3),
                "tracking_ms": round(tracking_ms, 3),
                "hash_and_commit_ms": round(hash_and_commit_ms, 3),
                "total_ms": round(total_ingest_ms, 3),
                "surfel_voxel_size_m": round(float(surfel_voxel_m), 5),
                "surfel_voxel_budget": int(smap_max_voxels),
                "surfel_input_points": int(smap_in_pts),
                "robot_capsule_count": int(len(norm_robot_capsules)),
            }
            return out_dict

