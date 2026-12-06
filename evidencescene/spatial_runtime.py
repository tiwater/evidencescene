"""Core EvidenceScene v3 Spatial State Runtime (perception + SceneStore owner).

Owns:
- Calibrated multi-camera RGB-D backprojection and voxel corroboration
  (`RevisableSurfelMap`)
- Persistent incremental planar surface meshing (`PersistentPlanarSurfaceReconstructor`)
  committed into `SceneStore.publish_surface`
- SE(3) observability-gated entity pose & surface publication (`SceneStore.publish_pose`
  / `report_pose_unavailable`)
- Task-conditioned observability assessment (`assess_spatial_requirements`),
  revision-aware revalidation (`revalidate_spatial_requirements`),
  active-perception forecasting (`evaluate_observation`), and provenance-tagged
  operator surface target selection (`select_surface_point`)

Zero dependencies on SIRA, LLMs, or specific simulators.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import math
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from evidencescene.observability.factor_graph_observability import (
    build_se3_landmark_jacobians,
    evaluate_schur_observability_gate,
)
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    GeometryRef,
    MeasuredAffordanceAnchor,
    ObjectSurface,
    PoseBundleItem,
    PoseTangent,
    RevisionConflict,
    SceneCursor,
    SceneStore,
    SpatialSnapshot,
    SurfaceBundleItem,
    UnavailablePoseBundleItem,
    _UNSET,
)
from evidencescene.surface.measured_mesh import SurfaceMeshConfig
from evidencescene.surface.object_surface_fusion import RevisableSurfelMap, _pack_3d_keys
from evidencescene.surface.persistent_static_surface import (
    PersistentPlanarSurfaceConfig,
    PersistentPlanarSurfaceReconstructor,
)
from evidencescene.volumetric import (
    BimodalForegroundProfile,
    CalibratedViewAdapter,
    Capsule3D,
    DynamicEvent4D,
    DynamicTracker4D,
    EntityMaskHint2D,
    EntityTrack4D,
    MatingAlignmentVerdict,
    OrientedBox3D,
    PrecisionFeature3D,
    RgbdVisualOdometryAdapter,
    SceneStateDiff,
    SweptCollisionVerdict,
    TrackingStepReceipt,
    VOFrameAlignment,
    VolumetricClearanceField,
    assess_mating_alignment as _assess_mating_alignment_impl,
    build_volumetric_entity_graph,
    compute_scene_delta as _compute_scene_delta_impl,
    extract_bimodal_foreground as _extract_bimodal_foreground_impl,
    measure_precision_feature as _measure_precision_feature_impl,
)


@dataclass(frozen=True)
class RGBDFrameInput:
    """One calibrated RGB-D camera frame in the scene frame."""

    camera_id: str
    rgb_u8: np.ndarray  # HxWx3 uint8
    depth_m: np.ndarray  # HxW float64/float32 metric depth
    intrinsics_3x3: np.ndarray  # 3x3 pinhole K
    world_from_camera_4x4: np.ndarray  # 4x4 SE(3) (OpenCV pinhole +Z forward, +Y down)
    mount: str = "fixed_world"
    fovy_deg: float = 60.0
    aspect: float = 1.7778
    valid_mask: np.ndarray | None = None
    exclude_mask: np.ndarray | None = None
    pose_source: str = "calibrated_known"  # "calibrated_known" | "noisy_odometry" | "unknown"


@dataclass(frozen=True)
class PlaneHint:
    """Optional measured/calibrated support-plane prior in the scene frame."""

    owner_id: str = "tabletop"
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    offset_m: float = 0.0  # n . p + offset_m = 0
    rmse_m: float = 0.002


@dataclass(frozen=True)
class EntityObservationHint:
    """Optional tracked entity pose/extent cue supplied by an upstream tracker or simulator."""

    entity_id: str
    scene_from_entity_4x4: np.ndarray
    shape_class: str = "box"  # "cylinder" | "box" | "general"
    crop_radius_xy_m: float = 0.055
    crop_half_z_m: float = 0.065
    source_id: str = "rgbd-multi-camera"


def _normalize_se3(mat: Any) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    out = np.eye(4, dtype=np.float64)
    u, _, vt = np.linalg.svd(arr[:3, :3])
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1.0
        rot = u @ vt
    out[:3, :3] = rot
    out[:3, 3] = arr[:3, 3]
    return out


def _estimate_dominant_horizontal_plane_z(pts: np.ndarray) -> float | None:
    """Estimate dominant horizontal support plane height from observed 3D points (1cm bin)."""
    if len(pts) < 20:
        return None
    z = pts[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    if not (math.isfinite(z_min) and math.isfinite(z_max)):
        return None
    if z_max - z_min < 0.005:
        return float(np.median(z))
    bins = max(4, min(200, int(math.ceil((z_max - z_min) / 0.01))))
    hist, edges = np.histogram(z, bins=bins)
    peak = int(np.argmax(hist))
    lo, hi = float(edges[peak]) - 0.008, float(edges[peak + 1]) + 0.008
    inliers = z[(z >= lo) & (z <= hi)]
    return float(np.median(inliers)) if len(inliers) >= 20 else float(np.median(z))


def _voxel_colors_and_visibility(cam_world_points, vkeys, inv_voxel):
    # Group raw pixels and published voxels in one compact index. Keep each
    # camera's original pixel-order summation and count-weighted RGB mean.
    total_surfels = len(vkeys)
    surfel_rgb_arr = np.empty((total_surfels, 3), dtype=float)
    visible_voxels = {}
    if total_surfels:
        keys = [np.floor(points * inv_voxel).astype(np.int64)
                for _, points, _, _ in cam_world_points]
        all_keys = np.concatenate([vkeys, *keys])
        packed, _ = _pack_3d_keys(all_keys)
        if packed is None:
            _, inverse = np.unique(all_keys, axis=0, return_inverse=True)
        else:
            _, inverse = np.unique(packed, return_inverse=True)
        inverse = inverse.reshape(-1)
        published = inverse[:total_surfels]
        size = int(inverse.max()) + 1
        sums = np.zeros((total_surfels, 3))
        counts = np.zeros(total_surfels, dtype=np.int64)
        offset = total_surfels
        for camera_id, _, colors, _ in cam_world_points:
            slots = inverse[offset:offset + len(colors)]
            offset += len(colors)
            weights = np.bincount(slots, minlength=size)[published]
            counts += weights
            visible_voxels[camera_id] = weights > 0
            for channel in range(3):
                channel_sum = np.bincount(slots, weights=colors[:, channel] / 255., minlength=size)
                sums[:, channel] += channel_sum[published]
        surfel_rgb_arr[:] = [0.35, 0.55, 0.72]
        np.divide(sums, counts[:, None], out=surfel_rgb_arr, where=counts[:, None] > 0)
    return surfel_rgb_arr, visible_voxels


class EvidenceSceneRuntime:
    """Thread-safe EvidenceScene v3 Spatial State Runtime.

    Maintains a single `SceneStore` commit boundary shared between:
      - Machine Spatial State API (`snapshot_dict`, `assess_spatial_requirements`,
        `revalidate_spatial_requirements`, `evaluate_viewpoints`, `changes_since`)
      - Visualization data interface (`snapshot`, `snapshot_dict`, `surfels_payload`,
        `select_surface_target`)
    """

    def __init__(
        self,
        frame_id: str = "sim_world",
        *,
        voxel_size_m: float = 0.009,
        max_points: int = 4200,
        planar_cell_size_m: float = 0.020,
        max_retained_rgbd_revisions: int = 32,
    ) -> None:
        self._frame_id = str(frame_id)
        self._voxel_size_m = float(voxel_size_m)
        self._max_points = int(max_points)
        self._max_retained_rgbd_revisions = max(1, int(max_retained_rgbd_revisions))
        self._lock = threading.RLock()
        self._store = SceneStore(self._frame_id)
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
        self._clearance_field = VolumetricClearanceField(voxel_size_m=min(0.008, float(voxel_size_m)))
        self._tracker_4d = DynamicTracker4D()
        self._vo_adapter = RgbdVisualOdometryAdapter(schur_gate_fn=evaluate_schur_observability_gate)
        self._last_support_plane_z_m: float = 0.0
        self._geom_epoch = 1
        self._geom_version = 0
        self._ingest_seq = 0
        self._published_entity_xyz: dict[str, tuple[float, float, float]] = {}
        self._entity_measured_primitives: dict[str, dict[str, Any]] = {}
        self._pinned_assessments: dict[str, dict[str, Any]] = {}
        self._assessment_sequence = 0
        self._source_tag = "evidencescene.runtime"
        self._clear_observation_metadata()

    def _clear_observation_metadata(self) -> None:
        self._last_clock_id = "evidencescene-clock"
        self._last_obs_ns = 0
        self._last_wall_ms = 0.0
        self._last_cameras: list[dict[str, Any]] = []
        self._last_cameras_used: list[str] = []
        self._last_surfels: list[list[float]] = []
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
        self._rgbd_views_by_cursor: dict[tuple[int, int], dict[str, Any]] = {}
        self._rgbd_view_order: deque[tuple[int, int]] = deque()
        self._evidence_source = "unknown"

    def _store_rgbd_views_locked(self, cursor: SceneCursor, views: Mapping[str, Any]) -> None:
        if not views:
            return
        key = (int(cursor.epoch), int(cursor.revision))
        if key not in self._rgbd_views_by_cursor:
            self._rgbd_view_order.append(key)
        self._rgbd_views_by_cursor[key] = dict(views)
        while len(self._rgbd_views_by_cursor) > self._max_retained_rgbd_revisions and self._rgbd_view_order:
            oldest = self._rgbd_view_order.popleft()
            if oldest != key:
                self._rgbd_views_by_cursor.pop(oldest, None)

    def _lookup_rgbd_views_locked(self, cursor: SceneCursor) -> dict[str, Any] | None:
        epoch = int(cursor.epoch)
        rev = int(cursor.revision)
        best_rev: int | None = None
        for ep, cap_rev in self._rgbd_views_by_cursor.keys():
            if ep == epoch and cap_rev <= rev:
                if best_rev is None or cap_rev > best_rev:
                    best_rev = cap_rev
        if best_rev is None:
            return None
        return self._rgbd_views_by_cursor[(epoch, best_rev)]

    @property
    def store(self) -> SceneStore:
        return self._store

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

    def reset(self, *, reason: str = "explicit_reset") -> dict[str, Any]:
        """Atomically advance scene epoch and clear persistent surface + assessment caches."""
        with self._lock:
            snap = self._store.reset(self._store.snapshot().cursor)
            self._planar.reset(reason=reason)
            self._clearance_field.reset()
            self._tracker_4d.reset()
            self._vo_adapter.reset()
            self._last_support_plane_z_m = 0.0
            self._geom_epoch += 1
            self._geom_version = 0
            self._pinned_assessments.clear()
            self._published_entity_xyz.clear()
            self._entity_measured_primitives.clear()
            self._clear_observation_metadata()
            return {
                "status": "reset",
                "reason": reason,
                "cursor": self._cursor_dict(snap.cursor),
            }

    def ingest_frames(
        self,
        frames: Sequence[RGBDFrameInput],
        *,
        clock_id: str,
        observation_ns: int,
        evidence_source: str = "sensor",
        stride: int = 3,
        roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        plane_hint: PlaneHint | None = None,
        entity_hints: Sequence[EntityObservationHint] = (),
        mask_hints: Sequence[EntityMaskHint2D] = (),
        enable_entity_graph: bool = True,
        enable_clearance_field: bool = True,
        entity_graph_voxel_size_m: float = 0.008,
        entity_graph_min_points: int = 16,
        entity_graph_max_entities: int = 32,
        observation_tag: str | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Canonical v4 entrypoint: atomically ingest RGB-D frames + volumetric entity graph + clearance field in one ``revision + 1``."""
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
            entity_graph_voxel_size_m=entity_graph_voxel_size_m,
            entity_graph_min_points=entity_graph_min_points,
            entity_graph_max_entities=entity_graph_max_entities,
            observation_tag=observation_tag,
            station_xyyaw=station_xyyaw,
            expected_cursor=expected_cursor,
        )

    def ingest_rgbd_bundle(
        self,
        frames: Sequence[RGBDFrameInput],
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
        entity_graph_voxel_size_m: float = 0.008,
        entity_graph_min_points: int = 16,
        entity_graph_max_entities: int = 32,
        observation_tag: str | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ingest one calibrated multi-camera RGB-D bundle and atomically commit one ``revision + 1``."""
        t0 = time.monotonic()
        if not frames:
            raise ValueError("At least one calibrated RGB-D frame is required")

        if len({frame.camera_id for frame in frames}) != len(frames):
            raise ValueError("Each RGB-D frame in a bundle must have a distinct camera ID")

        # Pillar 4: Schur-observability-gated RGB-D VO alignment for any non-calibrated frame!
        # Zero VO overhead when all frames have `pose_source == "calibrated_known"` (default).
        vo_alignments_commit: dict[str, VOFrameAlignment] | None = None
        if any(getattr(fr, "pose_source", "calibrated_known") != "calibrated_known" for fr in frames):
            with self._lock:
                snap_vo = self._store.snapshot()
                self._require_cursor(snap_vo, expected_cursor)
                if self._vo_adapter.static_map_size == 0 and self._last_volumetric_views:
                    for ref_v in self._last_volumetric_views:
                        self._vo_adapter.register_static_reference(
                            ref_v,
                            ref_v.world_from_camera_4x4,
                            dynamic_entities=snap_vo.entity_states_3d,
                        )
                aligned_frames: list[RGBDFrameInput] = []
                vo_alignments_commit = {}
                for fr in frames:
                    psrc = str(getattr(fr, "pose_source", "calibrated_known"))
                    T_in = _normalize_se3(fr.world_from_camera_4x4)
                    v_ad = CalibratedViewAdapter(
                        camera_id=fr.camera_id,
                        rgb_u8=np.asarray(fr.rgb_u8, dtype=np.uint8),
                        depth_m=np.asarray(fr.depth_m),
                        intrinsics_3x3=np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
                        world_from_camera_4x4=T_in,
                        valid_mask=fr.valid_mask,
                        exclude_mask=fr.exclude_mask,
                    )
                    al = self._vo_adapter.align_frame(
                        v_ad,
                        pose_source=psrc,
                        dynamic_entities=snap_vo.entity_states_3d,
                    )
                    vo_alignments_commit[fr.camera_id] = al
                    if al.method == "abstained":
                        # HARD RED LINE: Never fuse rank-deficient/abstained frames into surfels or poses!
                        continue
                    T_eff = al.pose_matrix() if al.pose_matrix() is not None else T_in
                    aligned_frames.append(
                        RGBDFrameInput(
                            camera_id=fr.camera_id,
                            rgb_u8=fr.rgb_u8,
                            depth_m=fr.depth_m,
                            intrinsics_3x3=fr.intrinsics_3x3,
                            world_from_camera_4x4=T_eff,
                            mount=fr.mount,
                            fovy_deg=fr.fovy_deg,
                            aspect=fr.aspect,
                            valid_mask=fr.valid_mask,
                            exclude_mask=fr.exclude_mask,
                            pose_source=psrc,
                        )
                    )
                if not aligned_frames:
                    # Every frame abstained -> record VO receipts without touching surfels, poses, or clearance!
                    snap_ab = self._store.commit_bundle(
                        snap_vo.cursor,
                        vo_alignments=vo_alignments_commit,
                        cause="observation",
                    )
                    return self._serialize_snapshot_locked(snap_ab)
            frames = aligned_frames
        norm_station: tuple[float, float, float] | None | object = _UNSET
        if station_xyyaw is not None:
            st_arr = np.asarray(station_xyyaw, dtype=np.float64).reshape(3)
            if not np.isfinite(st_arr).all():
                raise ValueError("station_xyyaw must contain finite (x, y, yaw) values")
            norm_station = (float(st_arr[0]), float(st_arr[1]), float(st_arr[2]))
        ingest_epoch = self._store.snapshot().cursor.epoch
        inv_voxel = 1.0 / self._voxel_size_m
        step = max(1, int(stride))
        obs_by_cam: dict[str, tuple[str, np.ndarray]] = {}
        world_from_cam_map: dict[int, np.ndarray] = {}
        cameras_meta: list[dict[str, Any]] = []
        cam_world_points: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        ray_views_bundle: list[Any] = []
        cal_views_bundle: dict[str, Any] = {}
        from scipy.spatial.transform import Rotation as _ScipyRotation
        from evidencescene.contact_verification import CalibratedDepthRayView
        from evidencescene.spatial_relations import CalibratedCameraObservation

        for cam_idx, fr in enumerate(frames):
            rgb = np.asarray(fr.rgb_u8, dtype=np.uint8)[::step, ::step]
            depth = np.asarray(fr.depth_m, dtype=np.float64)[::step, ::step]
            K = np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
            T = _normalize_se3(fr.world_from_camera_4x4)
            eff_mask_full = fr.valid_mask
            if fr.exclude_mask is not None:
                excl_b = np.asarray(fr.exclude_mask, dtype=bool)
                eff_mask_full = (~excl_b) if eff_mask_full is None else (np.asarray(eff_mask_full, dtype=bool) & (~excl_b))
            ray_views_bundle.append(
                CalibratedDepthRayView(
                    camera_id=str(fr.camera_id),
                    depth_m=np.asarray(fr.depth_m, dtype=np.float32),
                    intrinsics_3x3=K.copy(),
                    world_from_camera_4x4=T.copy(),
                    valid_mask=eff_mask_full,
                )
            )
            qx, qy, qz, qw = _ScipyRotation.from_matrix(T[:3, :3]).as_quat()
            cal_views_bundle[str(fr.camera_id)] = CalibratedCameraObservation(
                camera_id=str(fr.camera_id),
                observation_id=f"{observation_tag or 'rgbd'}_{int(observation_ns)}_{fr.camera_id}",
                rgb=np.asarray(fr.rgb_u8, dtype=np.uint8),
                depth_m=np.asarray(fr.depth_m, dtype=np.float64),
                intrinsics_matrix=K.copy(),
                camera_position_m=(float(T[0, 3]), float(T[1, 3]), float(T[2, 3])),
                camera_quaternion_wxyz=(float(qw), float(qx), float(qy), float(qz)),
                sensor_clock_id=str(clock_id),
                observation_ns=int(observation_ns),
                camera_convention="opencv",
                min_depth_m=0.04,
                max_depth_m=2.60,
                valid_mask=fr.valid_mask,
                exclude_mask=fr.exclude_mask,
                camera_role=str(fr.mount),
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
            h, w = depth.shape
            uu = np.arange(0, w * step, step, dtype=np.float64)
            vv = np.arange(0, h * step, step, dtype=np.float64)
            u_grid, v_grid = np.meshgrid(uu, vv)

            valid = np.isfinite(depth) & (depth > 0.04) & (depth < 2.4)
            if eff_mask_full is not None:
                valid &= np.asarray(eff_mask_full, dtype=bool)[::step, ::step]
            z = depth[valid]
            x = (u_grid[valid] - K[0, 2]) * z / K[0, 0]
            y = (v_grid[valid] - K[1, 2]) * z / K[1, 1]
            pts_cam = np.column_stack((x, y, z))
            pts_world = pts_cam @ T[:3, :3].T + T[:3, 3]
            cols_u8 = rgb[valid]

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

            if len(pts_roi) == 0:
                continue

            obs_by_cam[fr.camera_id] = (fr.camera_id, pts_roi)
            cam_world_points.append((fr.camera_id, pts_roi, cols_roi_u8, T))

        # 1. Multi-camera surfel fusion via EvidenceScene RevisableSurfelMap
        smap = RevisableSurfelMap(
            voxel_size_m=self._voxel_size_m,
            maximum_voxels=36000,
            maximum_live_bytes=32_000_000,
        )
        if obs_by_cam:
            smap.update(obs_by_cam)
        pts, support, cam_counts, vkeys = smap.snapshot(
            minimum_observation_support=1,
            maximum_point_count=self._max_points,
            include_voxel_keys=True,
        )
        total_surfels = int(len(pts))
        corroborated_count = int(np.sum(cam_counts >= 2)) if len(cam_counts) else 0

        surfel_rgb_arr, visible_voxels = _voxel_colors_and_visibility(cam_world_points, vkeys, inv_voxel)
        surfels_out = [
            [round(x, 4), round(y, 4), round(z, 4), round(r, 3), round(g, 3), round(b, 3), count]
            for (x, y, z), (r, g, b), count in zip(pts.tolist(), surfel_rgb_arr.tolist(), cam_counts.tolist())
        ]

        # 2. Multi-camera rig 6-DoF Schur observability across corroborated landmarks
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
            # The first camera fixes the gauge. Report the weakest remaining
            # camera so a disconnected camera cannot inherit another's rank.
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

        # 3. Atomic commit into PersistentPlanarSurfaceReconstructor + SceneStore
        with self._lock:
            head = self._store.snapshot()
            if head.cursor.epoch != ingest_epoch:
                raise RevisionConflict("Scene reset during RGB-D ingestion", cursor=head.cursor)
            safe_obs_ns = int(observation_ns)
            if safe_obs_ns < 0 or (clock_id == self._last_clock_id and safe_obs_ns < self._last_obs_ns):
                raise ValueError("RGB-D observation predates the last committed time on its clock")
            self._ingest_seq += 1
            self._last_clock_id = str(clock_id)
            self._last_obs_ns = safe_obs_ns
            self._evidence_source = str(evidence_source)
            self._last_ray_views = ray_views_bundle

            cloud_hash = hashlib.sha256(
                f"{self._ingest_seq}:{total_surfels}:{corroborated_count}:{safe_obs_ns}".encode("utf-8")
            ).hexdigest()[:16]
            obs_id = observation_tag or f"rgbd-seq-{self._ingest_seq}-{cloud_hash}"

            # 3a. Persistent measured planar surface (support tabletop)
            if plane_hint is not None:
                p_owner = plane_hint.owner_id
                p_norm = np.asarray(plane_hint.normal, dtype=np.float64)
                p_norm = p_norm / max(1e-9, float(np.linalg.norm(p_norm)))
                p_off = float(plane_hint.offset_m)
                p_rmse = float(plane_hint.rmse_m)
            else:
                p_owner = "tabletop"
                est_z = _estimate_dominant_horizontal_plane_z(pts)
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

            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            surface_items: list[SurfaceBundleItem] = []
            pose_items: list[PoseBundleItem] = []
            unavailable_items: list[UnavailablePoseBundleItem] = []
            staged_xyz: dict[str, tuple[float, float, float]] = {}
            staged_primitives: dict[str, dict[str, Any]] = {}
            geom_version_cursor = self._geom_version

            surf_snap = self._planar.snapshot(reference_timestamp_ns=safe_obs_ns)
            prev_surf = head.surfaces.get(p_owner)
            if surf_snap.ready and (
                prev_surf is None
                or (surf_snap.epoch, surf_snap.version) > (prev_surf.reference.owner_epoch, prev_surf.reference.owner_version)
            ):
                surface_items.append(
                    SurfaceBundleItem(
                        owner_id=p_owner,
                        source=surf_snap,
                        sensor_clock_id=self._last_clock_id,
                        cause="observation",
                    )
                )

            # 3b. Fixed support surface entity (`fixed_tabletop`) for surface-point picking & assessment
            table_mask = (np.abs(pts @ p_norm + p_off) <= 0.014) if len(pts) else np.zeros((0,), dtype=bool)
            table_pts = pts[table_mask] if len(pts) else np.zeros((0, 3), dtype=np.float64)
            table_sup = np.maximum(1, cam_counts[table_mask].astype(np.int64)) if len(table_pts) else np.zeros((0,), dtype=np.int64)
            geom_version_cursor += 1
            table_surf = (
                ObjectSurface.from_points(
                    "fixed_tabletop",
                    GeometryRef("evidencescene-rgbd", self._geom_epoch, geom_version_cursor),
                    (obs_id,),
                    table_pts,
                    table_sup,
                )
                if len(table_pts)
                else None
            )
            prior_gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
            pose_items.append(
                PoseBundleItem(
                    entity_id="fixed_tabletop",
                    scene_from_entity=np.eye(4, dtype=np.float64),
                    frame_id=self._frame_id,
                    gate=prior_gate,
                    source_id="calibrated_scene_frame",
                    observation_id=obs_id,
                    sensor_clock_id=self._last_clock_id,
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
                    if head.is_active(eid):
                        unavailable_items.append(
                            UnavailablePoseBundleItem(
                                entity_id=eid,
                                source_id=hint.source_id,
                                observation_id=obs_id,
                                sensor_clock_id=self._last_clock_id,
                                observation_ns=safe_obs_ns,
                                reason="insufficient_visible_surfels",
                            )
                        )
                    continue

                ent_pts_local = (ent_pts_w - pos[None, :]) @ rot
                rows_jac: list[np.ndarray] = []
                inv_sigma = 1.0 / 0.004
                for p_loc, sup_val in zip(ent_pts_local, ent_sup.tolist()):
                    w_obs = math.sqrt(float(sup_val)) * inv_sigma
                    if shape == "cylinder":
                        if p_loc[2] >= 0.022:
                            n_loc = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                        else:
                            nr = math.hypot(float(p_loc[0]), float(p_loc[1]))
                            if nr < 1e-4:
                                continue
                            n_loc = np.array([float(p_loc[0]) / nr, float(p_loc[1]) / nr, 0.0], dtype=np.float64)
                    else:
                        ax_idx = int(np.argmax(np.abs(p_loc)))
                        n_loc = np.zeros(3, dtype=np.float64)
                        n_loc[ax_idx] = 1.0 if p_loc[ax_idx] >= 0.0 else -1.0
                    rot_row = np.cross(p_loc, n_loc)
                    rows_jac.append((w_obs * np.concatenate([rot_row, n_loc])).astype(np.float64))

                if len(rows_jac) < 5:
                    continue
                A_ent = np.vstack(rows_jac)
                req_rank = 5 if shape == "cylinder" else 6
                gate = evaluate_schur_observability_gate(
                    pose_jacobian_ax=A_ent,
                    candidate_pose_index=0,
                    required_pose_rank=req_rank,
                )
                if not gate.admitted:
                    if head.is_active(eid):
                        unavailable_items.append(
                            UnavailablePoseBundleItem(
                                entity_id=eid,
                                source_id=hint.source_id,
                                observation_id=obs_id,
                                sensor_clock_id=self._last_clock_id,
                                observation_ns=safe_obs_ns,
                                reason=str(gate.reason),
                            )
                        )
                    continue

                prev_xyz = self._published_entity_xyz.get(eid)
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
                    GeometryRef("evidencescene-rgbd", self._geom_epoch, geom_version_cursor),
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
                        sensor_clock_id=self._last_clock_id,
                        observation_ns=safe_obs_ns,
                        geometry=ent_surf,
                        cause=cause,
                        tangent=PoseTangent("scene_from_entity", "right"),
                    )
                )

            # 3d. Pillars 1 & 2: Dual-mode 3D volumetric entity graph + multi-frame clearance field
            vol_enabled = bool(enable_entity_graph) or bool(mask_hints)
            clearance_enabled = bool(enable_clearance_field)
            vol_states = None
            vol_edges = None
            vol_metrics: dict[str, Any] | None = None
            clearance_ref: GeometryRef | object = _UNSET
            vol_views: list[CalibratedViewAdapter] = [
                CalibratedViewAdapter(
                    camera_id=fr.camera_id,
                    rgb_u8=np.asarray(fr.rgb_u8, dtype=np.uint8),
                    depth_m=np.asarray(fr.depth_m),
                    intrinsics_3x3=np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
                    world_from_camera_4x4=_normalize_se3(fr.world_from_camera_4x4),
                    valid_mask=fr.valid_mask,
                    exclude_mask=fr.exclude_mask,
                )
                for fr in frames
            ]
            if vol_enabled or clearance_enabled:
                if vol_enabled:
                    next_cur = SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)
                    # Pass strictly verified lifecycle anchors (`in_fov_verified` / `relocated_verified` only;
                    # NEVER unverified/occluded/remembered_out_of_fov) so relocated entities preserve their
                    # semantic ID in Pillar 1 `contained_in` / `supported_by` edges even across large moves.
                    verified_anchors = {
                        eid: lc.world_xyz_m
                        for eid, lc in head.entity_lifecycles.items()
                        if lc.state in ("in_fov_verified", "relocated_verified")
                        and lc.world_xyz_m is not None
                        and lc.fov_status == "in_fov"
                    }
                    vol_res = build_volumetric_entity_graph(
                        vol_views,
                        mask_hints=mask_hints,
                        support_plane_z_m=plane_z if plane_hint is not None else None,
                        prev_states=head.entity_states_3d,
                        verified_entity_anchors=verified_anchors or None,
                        cursor=next_cur,
                        voxel_size_m=float(entity_graph_voxel_size_m),
                        stride=max(1, min(step, 2)),
                        min_cluster_points=int(entity_graph_min_points),
                        max_entities=int(entity_graph_max_entities),
                    )
                    vol_states = vol_res.entity_states_3d
                    vol_edges = vol_res.relation_edges
                    vol_metrics = {"mode": vol_res.mode, "latency_ms": round(vol_res.latency_ms, 4), **dict(vol_res.metrics)}
                    self._last_support_plane_z_m = float(vol_res.support_plane_z_m)
                    self._tracker_4d.sync_from_entity_states(vol_states, support_plane_z_m=self._last_support_plane_z_m)
                if clearance_enabled:
                    cf_ver = self._clearance_field.integrate_views(
                        vol_views,
                        stride=max(1, min(step, 2)),
                        carve_free_space=True,
                        replace_views=False,
                    )
                    clearance_ref = GeometryRef("clearance-field", self._geom_epoch, cf_ver)

            # Single atomic SceneStore transaction (`revision + 1`) for surface + poses + volumetric graph + clearance + VO + station!
            snap = self._store.commit_bundle(
                head.cursor,
                surfaces=surface_items,
                poses=pose_items,
                unavailable_poses=unavailable_items,
                entity_states_3d=vol_states,
                replace_entity_states_3d=vol_enabled,
                relation_edges=vol_edges,
                clearance_field_ref=clearance_ref,
                vo_alignments=vo_alignments_commit,
                station_xyyaw=norm_station,
                cause="observation",
            )
            self._geom_version = geom_version_cursor
            self._published_entity_xyz.update(staged_xyz)
            self._entity_measured_primitives.update(staged_primitives)
            self._last_cameras = cameras_meta
            self._last_cameras_used = list(obs_by_cam.keys())
            self._last_camera_views = dict(cal_views_bundle)
            self._last_volumetric_views = list(vol_views)
            self._store_rgbd_views_locked(snap.cursor, cal_views_bundle)
            self._last_surfels = surfels_out
            self._last_corroborated = corroborated_count
            self._last_total_surfels = total_surfels
            self._last_rig_observability = rig_obs
            self._last_wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
            out_dict = self._serialize_snapshot_locked(snap)
            if vol_metrics is not None:
                out_dict["volumetric_graph"] = vol_metrics
            return out_dict

    # ------------------------------------------------------------------
    # Unified Human & Machine Read Interfaces (Same Committed Cursor)
    # ------------------------------------------------------------------

    @staticmethod
    def _cursor_dict(cursor: SceneCursor) -> dict[str, Any]:
        return {
            "scene_id": str(cursor.scene_id),
            "epoch": int(cursor.epoch),
            "revision": int(cursor.revision),
        }

    def _serialize_selected_target(self, snap: SpatialSnapshot) -> dict[str, Any] | None:
        sel = snap.selected_surface_target()
        if sel is None:
            return None
        return {
            "entity_id": sel.selection.entity_id,
            "point_index": int(sel.selection.point_index),
            "entity_point_m": [round(float(v), 5) for v in sel.selection.entity_point_m],
            "scene_point_m": [round(float(v), 5) for v in sel.scene_point_m] if sel.scene_point_m else None,
            "support": int(sel.selection.support),
            "reviewer_id": sel.selection.reviewer_id,
            "reason": sel.selection.reason,
            "source_cursor": self._cursor_dict(sel.selection.source_cursor),
            "committed_cursor": self._cursor_dict(sel.selection.committed_cursor),
            "geometry_ref": asdict(sel.selection.geometry),
            "observation_ids": list(sel.selection.observation_ids),
        }

    @staticmethod
    def _require_cursor(snap: SpatialSnapshot, expected: SceneCursor | Mapping[str, Any] | None) -> None:
        if expected is None:
            return
        if isinstance(expected, Mapping):
            expected = SceneCursor(**expected)
        if (not isinstance(expected, SceneCursor) or type(expected.epoch) is not int
                or type(expected.revision) is not int or expected != snap.cursor):
            raise RevisionConflict("Refresh the scene before using this revision", cursor=snap.cursor)

    def surface_target_view(self, entity_id: str) -> dict[str, Any]:
        """Return indexed scene-frame vertices for picking from a single committed revision."""
        with self._lock:
            snap = self._store.snapshot()
            pose = snap.entity_poses.get(entity_id)
            geometry = pose.geometry if pose is not None else None
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "frame_id": snap.frame_id,
                "entity_id": entity_id,
                "geometry_ref": asdict(geometry.reference) if geometry is not None else None,
                "observation_ids": list(geometry.observation_ids) if geometry is not None else [],
                "points_m": pose.surface_points_in_scene().tolist() if geometry is not None else [],
                "selected_surface_target": self._serialize_selected_target(snap),
            }

    def _serialize_snapshot_locked(self, snap: SpatialSnapshot) -> dict[str, Any]:
        surfaces: dict[str, dict[str, Any]] = {}
        for oid, surf in snap.surfaces.items():
            surfaces[oid] = {
                "owner_id": oid,
                "ready": bool(surf.ready),
                "reason": str(surf.reason),
                "frame_id": str(surf.frame_id),
                "vertex_count": int(len(surf.vertices_m)),
                "triangle_count": int(len(surf.triangles)),
                "sensor_clock_id": str(surf.sensor_clock_id),
                "oldest_contributing_ns": surf.oldest_contributing_ns,
                "newest_contributing_ns": surf.newest_contributing_ns,
                "geometry_ref": {
                    "owner_id": surf.reference.owner_id,
                    "owner_epoch": int(surf.reference.owner_epoch),
                    "owner_version": int(surf.reference.owner_version),
                },
            }

        entities: dict[str, dict[str, Any]] = {}
        for eid, pose in snap.entity_poses.items():
            mat = pose.scene_from_entity
            criteria = pose.admission.criteria if pose.admission is not None else None
            required_rank = criteria.required_pose_rank if criteria is not None else None
            rank_status = "unknown"
            if required_rank is not None:
                rank_status = "sufficient" if pose.marginal_pose_rank >= required_rank else "insufficient"
            entities[eid] = {
                "entity_id": eid,
                "entity_revision": int(pose.revision),
                "lifecycle": "active",
                "source_id": pose.source_id,
                "observation_id": pose.observation_id,
                "sensor_clock_id": pose.sensor_clock_id,
                "observation_ns": int(pose.observation_ns),
                "world_m": [round(float(v), 5) for v in mat[:3, 3].tolist()],
                "scene_from_entity": [[round(float(x), 5) for x in row] for row in mat.tolist()],
                "surface_points_count": int(len(pose.geometry.points_m)) if pose.geometry is not None else 0,
                "measured_primitive": deepcopy(self._entity_measured_primitives.get(eid)),
                "geometry_ref": {
                    "owner_id": pose.geometry.reference.owner_id,
                    "owner_epoch": int(pose.geometry.reference.owner_epoch),
                    "owner_version": int(pose.geometry.reference.owner_version),
                }
                if pose.geometry is not None
                else None,
                "observability": {
                    "status": rank_status,
                    "rank": int(pose.marginal_pose_rank),
                    "required_rank": required_rank,
                    "reason": pose.admission_reason,
                    "tangent": {
                        "transform": pose.admission.tangent.transform,
                        "perturbation_side": pose.admission.tangent.perturbation_side,
                        "order": pose.admission.tangent.order,
                    }
                    if pose.admission and pose.admission.tangent
                    else None,
                },
            }

        unavailable = {
            eid: {
                "entity_id": eid,
                "revision": int(u.revision),
                "source_id": u.source_id,
                "observation_id": u.observation_id,
                "sensor_clock_id": u.sensor_clock_id,
                "observation_ns": int(u.observation_ns),
                "reason": u.reason,
            }
            for eid, u in snap.unavailable_poses.items()
        }
        obs_ns = max((int(p.observation_ns) for p in snap.entity_poses.values()), default=self._last_obs_ns)
        return {
            "schema_version": int(snap.schema_version),
            "perception_owner": "evidencescene",
            "engine": "evidencescene.v4.SpatialStateRuntime",
            "evidence_source": self._evidence_source,
            "cursor": self._cursor_dict(snap.cursor),
            "frame_id": str(snap.frame_id),
            "clock_id": self._last_clock_id,
            "observation_ns": int(obs_ns),
            "published_monotonic_ns": int(snap.published_monotonic_ns),
            "publication_clock_id": str(snap.publication_clock_id),
            "surfaces": surfaces,
            "entities": entities,
            "unavailable_poses": unavailable,
            "retired_entities": {k: int(v) for k, v in snap.retired_entities.items()},
            "selected_surface_target": self._serialize_selected_target(snap),
            "entity_lifecycles": {eid: rec.to_dict() for eid, rec in snap.entity_lifecycles.items()},
            "affordance_anchors": {aid: anc.to_dict() for aid, anc in snap.affordance_anchors.items()},
            "station_xyyaw": list(snap.station_xyyaw) if snap.station_xyyaw is not None else None,
            "entity_states_3d": {
                eid: (val.to_dict() if hasattr(val, "to_dict") else val)
                for eid, val in snap.entity_states_3d.items()
            },
            "relation_edges": [
                edge.to_dict() if hasattr(edge, "to_dict") else edge
                for edge in snap.relation_edges
            ],
            "entity_tracks_4d": {
                eid: (val.to_dict() if hasattr(val, "to_dict") else val)
                for eid, val in snap.entity_tracks_4d.items()
            },
            "clearance_field_ref": asdict(snap.clearance_field_ref) if snap.clearance_field_ref is not None else None,
            "vo_alignments": {
                cid: (val.to_dict() if hasattr(val, "to_dict") else val)
                for cid, val in snap.vo_alignments.items()
            },
            "cameras_used": list(self._last_cameras_used),
            "cameras": deepcopy(self._last_cameras),
            "observability": deepcopy(self._last_rig_observability),
            "total_surfels": int(self._last_total_surfels),
            "corroborated_surfels": int(self._last_corroborated),
            "corroborated_ratio": round(self._last_corroborated / max(1, self._last_total_surfels), 3),
            "wall_ms": float(self._last_wall_ms),
        }

    def snapshot_dict(self) -> dict[str, Any]:
        """Return canonical Schema v2 SpatialSnapshot JSON (strictly additive superset of v1)."""
        with self._lock:
            return self._serialize_snapshot_locked(self._store.snapshot())

    def snapshot(self) -> SpatialSnapshot:
        """Read a committed snapshot, including its geometry, directly in process."""
        with self._lock:
            return self._store.snapshot()

    def surfels_payload(self) -> dict[str, Any]:
        """Return optional raw corroborated RGB-D surfels pinned to current cursor."""
        with self._lock:
            snap = self._store.snapshot()
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "voxel_size_m": self._voxel_size_m,
                "total_surfels": int(self._last_total_surfels),
                "corroborated_surfels": int(self._last_corroborated),
                "surfels": [row.copy() for row in self._last_surfels],
            }

    def changes_since(self, *, scene_id: str, epoch: int, revision: int) -> dict[str, Any]:
        """Query contiguous revision changes or signal `resnapshot_required`."""
        batch = self._store.changes_since(SceneCursor(str(scene_id), int(epoch), int(revision)))
        return {
            "cursor": self._cursor_dict(batch.snapshot.cursor),
            "resnapshot_required": bool(batch.resnapshot_required),
            "changes": [
                {
                    "cursor": self._cursor_dict(c.cursor),
                    "kind": str(c.kind),
                    "subject_id": str(c.subject_id),
                    "cause": str(c.cause),
                }
                for c in batch.changes
            ],
        }

    # ------------------------------------------------------------------
    # Task-Conditioned Observability, Revalidation, Active Perception & Selection
    # ------------------------------------------------------------------

    @staticmethod
    def _point_jacobian_for_tangent(transform: np.ndarray, pt_local: np.ndarray, tangent: PoseTangent | None) -> np.ndarray:
        return (tangent or PoseTangent("entity_from_scene", "right")).point_jacobian(transform, pt_local)

    @classmethod
    def _build_task_jacobian(
        cls,
        transform: np.ndarray,
        task_mode: str,
        entity_point_m: Sequence[float] | None = None,
        tangent: PoseTangent | None = None,
    ) -> tuple[np.ndarray, list[float]]:
        mode = str(task_mode or "body_grasp").strip().lower()
        if mode == "handle_grasp":
            pt = np.array(entity_point_m if entity_point_m is not None else [0.028, 0.0, 0.0], dtype=float)
        else:
            pt = np.array(entity_point_m if entity_point_m is not None else [0.0, 0.0, 0.0], dtype=float)

        pt_jac = cls._point_jacobian_for_tangent(transform, pt, tangent)
        if mode in ("body_grasp", "handle_grasp"):
            if tangent is not None and tangent.transform == "scene_from_entity" and tangent.perturbation_side == "right":
                angular_rows = np.array(
                    [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                    dtype=float,
                )
            else:
                direction = transform[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=float)
                x, y, z = direction
                axis_rows = np.array([[0.0, -z, y, 0.0, 0.0, 0.0], [z, 0.0, -x, 0.0, 0.0, 0.0], [-y, x, 0.0, 0.0, 0.0, 0.0]])
                basis = np.eye(3)[int(np.argmin(np.abs(direction)))]
                first = np.cross(direction, basis)
                first /= np.linalg.norm(first)
                angular_rows = np.stack((first, np.cross(direction, first))) @ axis_rows
            rows = np.vstack([pt_jac, angular_rows])
        else:
            rows = pt_jac
        scene_pt = (transform[:3, :3] @ pt + transform[:3, 3]).tolist()
        return rows, [round(float(v), 5) for v in scene_pt]

    def assess_spatial_requirements(
        self,
        *,
        entity_id: str = "red_cylinder",
        task_mode: str = "body_grasp",
        reference_clock_id: str | None = None,
        reference_ns: int | None = None,
        max_age_ms: float = 2000.0,
        max_stddev_m: float | None = None,
        entity_point_m: Sequence[float] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate task-conditioned observability (ker(H) <= ker(J_task)) & freshness."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            clock_id = str(reference_clock_id or self._last_clock_id)
            ref_ns = int(self._last_obs_ns if reference_ns is None else reference_ns)
            max_age_ns = max(0, round(float(max_age_ms) * 1e6))
            mode = str(task_mode).strip().lower()
            if mode not in ("body_grasp", "handle_grasp", "inspect_point", "selected_point"):
                raise ValueError(f"Unsupported spatial task mode: {task_mode!r}")

            if mode == "selected_point":
                if snap.selected_point is None:
                    return {
                        "status": "unknown",
                        "detail": "No operator surface target selected yet; call select_surface_target first.",
                        "cursor": self._cursor_dict(snap.cursor),
                    }
                limits = [float(max_stddev_m)] * 3 if max_stddev_m is not None else None
                assessment = snap.assess_selected_point(
                    reference_ns=ref_ns,
                    reference_clock_id=clock_id,
                    maximum_age_ns=max_age_ns,
                    maximum_model_stddev=limits,
                )
                if assessment is None:
                    eid = snap.selected_point.entity_id
                    unavailable = snap.unavailable_poses.get(eid)
                    return {
                        "status": "unavailable_evidence", "entity_id": eid,
                        "cursor": self._cursor_dict(snap.cursor), "scene_point_m": None,
                        "detail": unavailable.reason if unavailable is not None else "entity_absent",
                    }
                sel_tgt = snap.selected_surface_target()
                scene_pt = [round(float(v), 5) for v in sel_tgt.scene_point_m] if sel_tgt and sel_tgt.scene_point_m else None
                resolved_entity = snap.selected_point.entity_id
                resolved_pt = list(snap.selected_point.entity_point_m)
            else:
                if entity_id not in snap.entity_poses:
                    unavail = snap.unavailable_poses.get(entity_id)
                    return {
                        "status": "unknown" if unavail is None else "unavailable_evidence",
                        "entity_id": entity_id,
                        "detail": unavail.reason if unavail is not None else f"Entity {entity_id!r} not in committed snapshot",
                        "cursor": self._cursor_dict(snap.cursor),
                    }
                pose = snap.entity_poses[entity_id]
                pose_tangent = (
                    pose.admission.tangent
                    if pose.admission and pose.admission.tangent
                    else PoseTangent("entity_from_scene", "right")
                )
                rows, scene_pt = self._build_task_jacobian(pose.scene_from_entity, mode, entity_point_m, tangent=pose_tangent)
                limits = [float(max_stddev_m)] * len(rows) if max_stddev_m is not None else None
                assessment = snap.assess_spatial_requirements(
                    entity_id,
                    rows,
                    reference_ns=ref_ns,
                    reference_clock_id=clock_id,
                    maximum_age_ns=max_age_ns,
                    maximum_model_stddev=limits,
                    required_tangent=pose_tangent,
                )
                resolved_entity = entity_id
                resolved_pt = (
                    list(entity_point_m)
                    if entity_point_m is not None
                    else ([0.028, 0.0, 0.0] if mode == "handle_grasp" else [0.0, 0.0, 0.0])
                )

            self._assessment_sequence += 1
            aid = f"assess-{snap.cursor.scene_id}-{snap.cursor.epoch}-{snap.cursor.revision}-{self._assessment_sequence}"
            self._pinned_assessments[aid] = {
                "assessment": assessment,
                "snapshot": snap,
                "entity_id": resolved_entity,
                "task_mode": mode,
                "entity_point_m": resolved_pt,
            }
            obs_eval = assessment.evidence.assessment
            return {
                "assessment_id": aid,
                "entity_id": resolved_entity,
                "task_mode": mode,
                "status": str(assessment.status),
                "cursor": self._cursor_dict(snap.cursor),
                "pose_revision": int(assessment.evidence.pose_revision),
                "freshness": {
                    "status": assessment.freshness.status,
                    "reason": assessment.freshness.reason,
                    "age_ms": round(assessment.freshness.age_ns / 1e6, 2) if assessment.freshness.age_ns is not None else None,
                },
                "observability": {
                    "status": "sufficient" if assessment.status == "satisfied" else ("insufficient" if assessment.status == "unsatisfied" else "unknown"),
                    "rank": int(obs_eval.pose_rank) if obs_eval is not None else None,
                    "status_by_row": list(obs_eval.status_by_row) if obs_eval is not None else [],
                    "model_stddev_by_row": [
                        round(float(v), 6) if v is not None else None
                        for v in (obs_eval.model_stddev_by_row if obs_eval is not None else ())
                    ],
                },
                "missing_evidence": list(assessment.missing_evidence),
                "scene_point_m": scene_pt if assessment.status == "satisfied" else None,
                "detail": f"task_mode={mode}, status={assessment.status}, missing={list(assessment.missing_evidence)}",
            }

    def release_assessment(self, assessment_id: str) -> bool:
        """Release a completed or superseded plan's pinned snapshot."""
        with self._lock:
            return self._pinned_assessments.pop(assessment_id, None) is not None

    def revalidate_spatial_requirements(
        self,
        assessment_id: str,
        *,
        reference_clock_id: str | None = None,
        reference_ns: int | None = None,
    ) -> dict[str, Any]:
        """Revalidate a pinned assessment against the current committed SceneStore snapshot."""
        with self._lock:
            rec = self._pinned_assessments.get(str(assessment_id or ""))
            if rec is None:
                return {
                    "decision": "invalidate_plan",
                    "status": "unknown",
                    "reason": "unknown_assessment_id",
                    "resnapshot_required": True,
                    "detail": f"Assessment {assessment_id!r} was cleared (e.g. after epoch reset) or does not exist.",
                }
            prev = rec["assessment"]
            snap = self._store.snapshot()
            clock_id = str(reference_clock_id or self._last_clock_id)
            ref_ns = int(self._last_obs_ns if reference_ns is None else reference_ns)
            check = snap.revalidate_spatial_requirements(prev, reference_clock_id=clock_id, reference_ns=ref_ns)
            scene_pt = None
            if check.status == "satisfied":
                decision = "target_available"
                pose = snap.entity_poses[prev.evidence.entity_id]
                pt = np.asarray(rec["entity_point_m"], dtype=float)
                scene_pt = [round(float(v), 5) for v in (pose.scene_from_entity[:3, :3] @ pt + pose.scene_from_entity[:3, 3]).tolist()]
            elif check.reason in ("task_requires_new_linearization", "scene_scope_changed", "entity_retired", "surface_selection_changed"):
                decision = "invalidate_plan"
            else:
                decision = "hold"
            resnap = check.reason in ("scene_scope_changed",)
            return {
                "assessment_id": assessment_id,
                "decision": decision,
                "status": str(check.status),
                "reason": str(check.reason),
                "resnapshot_required": resnap,
                "planned_cursor": self._cursor_dict(prev.evidence.cursor),
                "cursor": self._cursor_dict(check.cursor),
                "scene_point_m": scene_pt,
                "missing_evidence": list(check.assessment.missing_evidence) if check.assessment is not None else [check.reason],
                "detail": f"decision={decision}, reason={check.reason}, status={check.status}",
            }

    def evaluate_viewpoints(
        self,
        assessment_id: str,
        *,
        candidates_xyz_m: Sequence[Sequence[float]] | None = None,
        reference_xyz_m: Sequence[float] | None = None,
        clamp_fn: Callable[[float, float, float], tuple[float, float, float]] | None = None,
    ) -> dict[str, Any]:
        """Active perception forecast via EvidenceScene v3 `evaluate_observation` (H + B^T B)."""
        with self._lock:
            rec = self._pinned_assessments.get(str(assessment_id or ""))
            if rec is None:
                return {"status": "unknown", "reason": "unknown_assessment_id", "selected_candidate": None}
            req = rec["assessment"]
            snap = rec["snapshot"]
            eid = rec["entity_id"]
            if eid not in snap.entity_poses:
                return {"status": "unknown", "reason": "entity_absent", "selected_candidate": None}
            pose = snap.entity_poses[eid]
            ent_xyz = pose.scene_from_entity[:3, 3]
            ref_xyz = np.asarray(reference_xyz_m, dtype=float) if reference_xyz_m is not None else ent_xyz + np.array([-0.08, 0.0, 0.18])

            if candidates_xyz_m:
                raw_cands = [(f"view_cand_{i}", tuple(float(v) for v in xyz[:3])) for i, xyz in enumerate(candidates_xyz_m)]
            else:
                raw_cands = [
                    ("view_left_closeup", (float(ent_xyz[0] - 0.04), float(ent_xyz[1] + 0.09), float(ent_xyz[2] + 0.12))),
                    ("view_right_closeup", (float(ent_xyz[0] - 0.04), float(ent_xyz[1] - 0.09), float(ent_xyz[2] + 0.12))),
                    ("view_top_closeup", (float(ent_xyz[0] - 0.02), float(ent_xyz[1]), float(ent_xyz[2] + 0.16))),
                ]

            tangent = (
                pose.admission.tangent
                if pose.admission and pose.admission.tangent
                else PoseTangent("entity_from_scene", "right")
            )
            target_local = np.asarray(rec["entity_point_m"], dtype=float)
            J_feat = self._point_jacobian_for_tangent(pose.scene_from_entity, target_local, tangent)
            evaluated: list[dict[str, Any]] = []
            eligible: list[tuple[float, str, list[float]]] = []

            for cid, raw_xyz in raw_cands:
                cx, cy, cz = clamp_fn(*raw_xyz) if clamp_fn is not None else raw_xyz
                cand_xyz = np.array([cx, cy, cz], dtype=float)
                dist_to_obj = max(0.08, float(np.linalg.norm(cand_xyz - ent_xyz)))
                motion_m = float(np.linalg.norm(cand_xyz - ref_xyz))
                sigma_m = 0.003 * (dist_to_obj / 0.15)
                horiz_offset = float(np.hypot(cand_xyz[0] - ent_xyz[0], cand_xyz[1] - ent_xyz[1]))
                if horiz_offset < 0.045:
                    B = np.vstack([J_feat[2:3] / sigma_m, J_feat[0:2] / (sigma_m * 1.6)])
                else:
                    B = J_feat / sigma_m

                fc = snap.evaluate_observation(req, candidate_id=cid, tangent=tangent, whitened_pose_jacobian=B)
                pred = fc.predicted
                unmet: list[int] = []
                if pred is not None:
                    limits = req.maximum_model_stddev
                    for i, st in enumerate(pred.status_by_row):
                        dev = pred.model_stddev_by_row[i]
                        if st != "observable" or (limits is not None and (dev is None or dev > limits[i])):
                            unmet.append(i)
                meets = pred is not None and not unmet and req.freshness.status == "fresh"
                if meets:
                    eligible.append((motion_m, cid, [round(cx, 4), round(cy, 4), round(cz, 4)]))
                evaluated.append(
                    {
                        "candidate_id": cid,
                        "ee_xyz_m": [round(cx, 4), round(cy, 4), round(cz, 4)],
                        "estimated_motion_m": round(motion_m, 4),
                        "standoff_m": round(dist_to_obj, 4),
                        "forecast_reason": fc.reason,
                        "predicted_rank": int(pred.pose_rank) if pred is not None else None,
                        "predicted_status_by_row": list(pred.status_by_row) if pred is not None else [],
                        "unmet_task_rows": unmet if pred is not None else None,
                        "predicted_to_meet_requirements": meets,
                    }
                )

            selected_id = None
            selected_xyz = None
            if req.status == "satisfied":
                reason = "already_satisfied"
            elif eligible:
                _, selected_id, selected_xyz = min(eligible, key=lambda x: x[0])
                reason = "least_motion_wrist_viewpoint_meeting_requirements"
            else:
                reason = "no_single_candidate_meets_requirements"

            return {
                "assessment_id": assessment_id,
                "cursor": self._cursor_dict(snap.cursor),
                "current_status": str(req.status),
                "selected_candidate": selected_id,
                "recommended_ee_xyz_m": selected_xyz,
                "reason": reason,
                "candidates": evaluated,
            }

    def select_surface_target(
        self,
        *,
        entity_id: str = "auto",
        point_index: int | None = None,
        target_xyz_m: Sequence[float] | None = None,
        reviewer_id: str = "operator",
        reason: str = "human_surface_selection",
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Commit a measured vertex. Coordinate picks must fall within 28 mm of a sample."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            if target_xyz_m is not None:
                xyz = np.asarray(target_xyz_m, dtype=float)
                if xyz.shape != (3,) or not np.isfinite(xyz).all():
                    raise ValueError("A scene target must have three finite coordinates")
            eid = str(entity_id or "fixed_tabletop")
            if eid == "auto" and target_xyz_m is not None and len(target_xyz_m) >= 3:
                tgt = np.asarray([float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])], dtype=float)
                best_eid, best_dist = "fixed_tabletop", 1e9
                dynamic_ids = [k for k in snap.entity_poses.keys() if k != "fixed_tabletop"]
                for cand_eid in [*dynamic_ids, "fixed_tabletop"]:
                    cand_pose = snap.entity_poses.get(cand_eid)
                    if cand_pose is None or cand_pose.geometry is None or not len(cand_pose.geometry.points_m):
                        continue
                    pts_sc = cand_pose.surface_points_in_scene()
                    if pts_sc is None or not len(pts_sc):
                        continue
                    dmin = float(np.linalg.norm(pts_sc - tgt[None, :], axis=1).min())
                    if cand_eid != "fixed_tabletop" and dmin <= 0.028:
                        best_eid, best_dist = cand_eid, dmin
                        break
                    if dmin < best_dist:
                        best_eid, best_dist = cand_eid, dmin
                eid = best_eid

            pose = snap.entity_poses.get(eid)
            if pose is None or pose.geometry is None or not len(pose.geometry.points_m):
                return {"ok": False, "status": "missing_object", "detail": f"Entity {eid!r} has no measured surface points"}

            point_count = len(pose.geometry.points_m)
            if point_index is not None:
                if expected_cursor is not None and (type(point_index) is not int or not 0 <= point_index < point_count):
                    raise ValueError("Point index must identify a vertex in the viewed geometry")
                idx = max(0, min(point_count - 1, int(point_index)))
            elif target_xyz_m is not None and len(target_xyz_m) >= 3:
                tgt = np.asarray([float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])], dtype=float)
                distances = np.linalg.norm(pose.surface_points_in_scene() - tgt, axis=1)
                idx = int(distances.argmin())
                if distances[idx] > 0.028:
                    return {"ok": False, "status": "no_measured_hit", "cursor": self._cursor_dict(snap.cursor),
                            "distance_m": float(distances[idx]), "max_distance_m": 0.028}
            else:
                idx = point_count // 2

            new_snap = self._store.select_surface_point(
                snap.cursor,
                eid,
                idx,
                reviewer_id=str(reviewer_id or "operator"),
                reason=str(reason or "human_surface_selection"),
            )
            return {
                "ok": True,
                "status": "selected",
                "cursor": self._cursor_dict(new_snap.cursor),
                "selected_surface_target": self._serialize_selected_target(new_snap),
            }

    def verify_contact_event(
        self,
        contact: Any,
        *,
        surface_tol_m: float = 0.022,
        free_margin_m: float = 0.028,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read-only cross-modal check of a host contact receipt against current 3D scene evidence."""
        from evidencescene.contact_verification import verify_contact_against_snapshot

        with self._lock:
            snap = self._store.snapshot()
            ray_views = list(self._last_ray_views)
            ev_src = self._evidence_source if self._evidence_source != "unknown" else None
        result = verify_contact_against_snapshot(
            snap,
            contact,
            ray_views=ray_views,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            expected_cursor=expected_cursor,
            evidence_source_override=ev_src,
        )
        return result.to_dict()

    def verify_contact(
        self,
        contact: Any,
        *,
        surface_tol_m: float = 0.022,
        free_margin_m: float = 0.028,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Canonical v4 alias for :meth:`verify_contact_event` (`contact_verification.v1`)."""
        return self.verify_contact_event(
            contact,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            expected_cursor=expected_cursor,
        )

    def create_relation_evaluator(self, **kwargs: Any) -> Any:
        """Create a :class:`SpatialRelationEvaluator` backed by this runtime's authoritative ``SceneStore``."""
        from evidencescene.spatial_relations import SpatialRelationEvaluator

        return SpatialRelationEvaluator(self._frame_id, runtime=self, **kwargs)

    # ------------------------------------------------------------------
    # EvidenceScene v4 Pillar 5: Unified Single-Store Runtime Entrypoints
    # (Lifecycle, Anchors, Pure-Geometry 2D Projection, Local 3D-ROI)
    # ------------------------------------------------------------------

    def publish_entity_lifecycle(
        self,
        entity_id: str,
        world_xyz_m: Sequence[float] | None,
        *,
        state: str = "in_fov_verified",
        station_xyyaw: Sequence[float] | None = None,
        fov_status: str = "in_fov",
        observing_camera_id: str | None = None,
        effector_id: str | None = None,
        reason: str = "runtime_lifecycle_update",
        metrics: Mapping[str, Any] | None = None,
        cause: str = "observation",
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically publish an entity lifecycle record into the authoritative `SceneStore`."""
        from evidencescene.spatial_state import EntityLifecycleRecord

        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            next_cur = SceneCursor(snap.cursor.scene_id, snap.cursor.epoch, snap.cursor.revision + 1)
            prev = snap.entity_lifecycles.get(str(entity_id))
            newly_verified = str(state) in ("in_fov_verified", "relocated_verified")
            xyz_t = (
                tuple(float(v) for v in np.asarray(world_xyz_m, dtype=np.float64).reshape(3))
                if world_xyz_m is not None
                else (prev.world_xyz_m if prev is not None else None)
            )
            if newly_verified:
                last_cur: SceneCursor | None = next_cur
                age_rev = 0
            elif prev is not None and (world_xyz_m is None or xyz_t == prev.world_xyz_m):
                last_cur = prev.last_verified_cursor
                age_rev = (
                    max(0, int(next_cur.revision) - int(last_cur.revision))
                    if (last_cur is not None and last_cur.epoch == next_cur.epoch)
                    else 0
                )
            else:
                # Never pair an unverified new coordinate with an older verified cursor.
                last_cur = None
                age_rev = 0
            eff_station = (
                tuple(float(v) for v in np.asarray(station_xyyaw, dtype=np.float64).reshape(3))
                if station_xyyaw is not None
                else (snap.station_xyyaw if newly_verified else (prev.last_station_xyyaw if prev is not None else snap.station_xyyaw))
            )
            record = EntityLifecycleRecord(
                entity_id=str(entity_id),
                state=str(state),
                world_xyz_m=xyz_t,
                last_verified_cursor=last_cur,
                last_station_xyyaw=eff_station,
                age_revisions=age_rev,
                fov_status=str(fov_status),
                observing_camera_id=observing_camera_id,
                effector_id=effector_id,
                reason=str(reason),
                metrics=dict(metrics) if metrics else {},
            )
            new_snap = self._store.publish_entity_lifecycle(snap.cursor, record, cause=cause)
            return {
                "cursor": self._cursor_dict(new_snap.cursor),
                "lifecycle": record.to_dict(),
            }

    def get_entity_lifecycles(
        self,
        *,
        entity_id: str | None = None,
        states: Sequence[str] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read current entity lifecycle records directly from the authoritative `SceneStore`."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            allowed = set(states) if states is not None else None
            if entity_id is not None:
                rec = snap.entity_lifecycles.get(str(entity_id))
                return {
                    "cursor": self._cursor_dict(snap.cursor),
                    "lifecycle": rec.to_dict() if rec is not None else None,
                }
            items = {
                eid: rec.to_dict()
                for eid, rec in snap.entity_lifecycles.items()
                if allowed is None or rec.state in allowed
            }
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "lifecycles": items,
            }

    def register_affordance_anchor(
        self,
        anchor_id: str,
        world_xyz_m: Sequence[float],
        *,
        entity_id: str | None = None,
        kind: str = "affordance",
        metadata: Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically publish a measured 3D affordance anchor into the authoritative `SceneStore`."""
        arr = np.asarray(world_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError("world_xyz_m must contain finite 3D coordinates")
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            anchor = MeasuredAffordanceAnchor(
                anchor_id=str(anchor_id),
                entity_id=str(entity_id) if entity_id is not None else None,
                kind=str(kind),
                world_xyz_m=(float(arr[0]), float(arr[1]), float(arr[2])),
                cursor=snap.cursor,
                metadata=dict(metadata) if metadata else {},
            )
            if snap.affordance_anchors.get(anchor.anchor_id) != anchor:
                self._store.publish_affordance_anchors(snap.cursor, {anchor.anchor_id: anchor})
            return anchor.to_dict()

    def clear_affordance_anchors(
        self,
        entity_id: str | None = None,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically clear measured 3D affordance anchors from the authoritative `SceneStore`."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            if not snap.affordance_anchors:
                return {"cursor": self._cursor_dict(snap.cursor), "cleared": 0}
            if entity_id is None:
                cleared = len(snap.affordance_anchors)
                new_snap = self._store.publish_affordance_anchors(snap.cursor, clear=True)
            else:
                eid = str(entity_id)
                remove_ids = [k for k, v in snap.affordance_anchors.items() if v.entity_id == eid]
                if not remove_ids:
                    return {"cursor": self._cursor_dict(snap.cursor), "cleared": 0}
                cleared = len(remove_ids)
                new_snap = self._store.publish_affordance_anchors(snap.cursor, remove_ids=remove_ids)
            return {"cursor": self._cursor_dict(new_snap.cursor), "cleared": cleared}

    def project_active_entities(
        self,
        camera_obs_or_id: Any,
        *,
        include_affordances: bool = True,
        query_points_xyz_m: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.025,
        occluder_margin_m: float = 0.020,
        patch_radius_px: int = 1,
    ) -> dict[str, Any]:
        """Pure-geometry 2D projection directly over `SceneStore` snapshot (zero rendering, zero sidecar)."""
        from evidencescene.spatial_relations import CalibratedCameraObservation, project_snapshot_entities

        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            if isinstance(camera_obs_or_id, str):
                if camera_obs_or_id not in self._last_camera_views:
                    raise KeyError(f"Unknown calibrated camera_id {camera_obs_or_id!r} in runtime")
                cam_obs = self._last_camera_views[camera_obs_or_id]
            elif isinstance(camera_obs_or_id, CalibratedCameraObservation):
                cam_obs = camera_obs_or_id
            else:
                raise TypeError("camera_obs_or_id must be a camera_id string or CalibratedCameraObservation")
        proj = project_snapshot_entities(
            snap,
            cam_obs,
            include_affordances=include_affordances,
            query_points_xyz_m=query_points_xyz_m,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            occluder_margin_m=occluder_margin_m,
            patch_radius_px=patch_radius_px,
        )
        return proj.to_dict()

    def assess_local_roi_change(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        before_cursor: SceneCursor | Mapping[str, Any],
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        depth_change_threshold_m: float = 0.006,
        appearance_change_threshold: float = 0.14,
        normal_change_threshold_deg: float = 12.0,
        min_visible_pixels: int = 8,
        occluder_margin_m: float = 0.015,
    ) -> dict[str, Any]:
        """Read-only small 3D-ROI micro-change evaluation directly over retained RGB-D views (zero sidecar)."""
        from evidencescene.spatial_relations import evaluate_local_roi_change_views

        def _parse_cur(raw: SceneCursor | Mapping[str, Any]) -> SceneCursor:
            return raw if isinstance(raw, SceneCursor) else SceneCursor(str(raw["scene_id"]), int(raw["epoch"]), int(raw["revision"]))

        with self._lock:
            snap = self._store.snapshot()
            b_cur = _parse_cur(before_cursor)
            a_cur = _parse_cur(after_cursor) if after_cursor is not None else snap.cursor
            if b_cur.scene_id != snap.cursor.scene_id or b_cur.epoch != snap.cursor.epoch:
                raise RevisionConflict("before_cursor belongs to a different or reset scene epoch", cursor=snap.cursor)
            if a_cur.scene_id != snap.cursor.scene_id or a_cur.epoch != snap.cursor.epoch:
                raise RevisionConflict("after_cursor belongs to a different or reset scene epoch", cursor=snap.cursor)
            b_views = self._lookup_rgbd_views_locked(b_cur)
            a_views = self._lookup_rgbd_views_locked(a_cur)
            if not b_views or not a_views:
                return {
                    "decision": "unavailable",
                    "roi_center_xyz_m": [float(v) for v in np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)],
                    "radius_m": float(radius_m),
                    "before_cursor": self._cursor_dict(b_cur),
                    "after_cursor": self._cursor_dict(a_cur),
                    "before_visibility": "unknown",
                    "after_visibility": "unknown",
                    "reason": "missing_ingested_rgbd_views_for_cursor",
                }
            b_views_copy = dict(b_views)
            a_views_copy = dict(a_views)
        ver = evaluate_local_roi_change_views(
            b_views_copy,
            a_views_copy,
            roi_center_xyz_m,
            radius_m,
            before_cursor=b_cur,
            after_cursor=a_cur,
            camera_ids=camera_ids,
            depth_change_threshold_m=depth_change_threshold_m,
            appearance_change_threshold=appearance_change_threshold,
            normal_change_threshold_deg=normal_change_threshold_deg,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
        )
        return ver.to_dict()

    # ------------------------------------------------------------------
    # EvidenceScene v4 Pillar 1: Volumetric Entity Graph & SceneStateDiff
    # ------------------------------------------------------------------

    @staticmethod
    def _to_volumetric_views(views_map: Mapping[str, Any] | None) -> list[CalibratedViewAdapter] | None:
        if not views_map:
            return None
        from evidencescene.spatial_relations import quat_wxyz_to_rotation_matrix

        out: list[CalibratedViewAdapter] = []
        for cid, v in views_map.items():
            T_wc = np.eye(4, dtype=np.float64)
            rot = quat_wxyz_to_rotation_matrix(v.camera_quaternion_wxyz)
            if str(getattr(v, "camera_convention", "opencv")).lower() == "opengl":
                rot = rot @ np.diag([1.0, -1.0, -1.0])
            T_wc[:3, :3] = rot
            T_wc[:3, 3] = np.asarray(v.camera_position_m, dtype=np.float64).reshape(3)
            out.append(
                CalibratedViewAdapter(
                    camera_id=str(cid),
                    rgb_u8=np.asarray(v.rgb, dtype=np.uint8),
                    depth_m=np.asarray(v.depth_m),
                    intrinsics_3x3=np.asarray(v.intrinsics_matrix, dtype=np.float64).reshape(3, 3),
                    world_from_camera_4x4=T_wc,
                    min_depth_m=float(v.min_depth_m),
                    max_depth_m=float(v.max_depth_m),
                    valid_mask=v.valid_mask,
                    exclude_mask=v.exclude_mask,
                )
            )
        return out

    def get_entity_states(
        self,
        *,
        entity_id: str | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read committed 3D volumetric entity states and relation edges from ``SceneStore``."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            if entity_id is not None:
                st = snap.entity_states_3d.get(str(entity_id))
                return {
                    "cursor": self._cursor_dict(snap.cursor),
                    "entity_state": st.to_dict() if hasattr(st, "to_dict") else st,
                }
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "entity_states_3d": {
                    eid: (st.to_dict() if hasattr(st, "to_dict") else st)
                    for eid, st in snap.entity_states_3d.items()
                },
                "relation_edges": [
                    e.to_dict() if hasattr(e, "to_dict") else e
                    for e in snap.relation_edges
                ],
            }

    def compute_scene_delta(
        self,
        before_cursor: SceneCursor | Mapping[str, Any],
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        entity_ids: Sequence[str] | None = None,
        translation_threshold_m: float = 0.012,
        rotation_threshold_deg: float = 8.0,
        lift_threshold_m: float = 0.015,
    ) -> SceneStateDiff:
        """Compute automatic evidence-gated ``pre -> post`` volumetric ``SceneStateDiff``.

        Enforces calibrated depth-ray occlusion honesty: entities occluded, masked, or
        out-of-FOV at ``after_cursor`` report ``delta_class="occluded_unknown"`` and are
        never misclassified as disappeared.
        """
        def _parse_cur(raw: SceneCursor | Mapping[str, Any]) -> SceneCursor:
            return raw if isinstance(raw, SceneCursor) else SceneCursor(str(raw["scene_id"]), int(raw["epoch"]), int(raw["revision"]))

        with self._lock:
            head = self._store.snapshot()
            b_cur = _parse_cur(before_cursor)
            a_cur = _parse_cur(after_cursor) if after_cursor is not None else head.cursor
            if b_cur.scene_id != head.cursor.scene_id or b_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("before_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            if a_cur.scene_id != head.cursor.scene_id or a_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("after_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            b_snap = self._store.snapshot_at(b_cur)
            a_snap = self._store.snapshot_at(a_cur)
            if b_snap is None or a_snap is None:
                raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            after_views_raw = self._lookup_rgbd_views_locked(a_cur)
            after_views_copy = dict(after_views_raw) if after_views_raw else None

        vol_after_views = self._to_volumetric_views(after_views_copy)
        return _compute_scene_delta_impl(
            b_snap.entity_states_3d,
            a_snap.entity_states_3d,
            before_cursor=b_cur,
            after_cursor=a_cur,
            before_edges=b_snap.relation_edges,
            after_edges=a_snap.relation_edges,
            after_views=vol_after_views,
            entity_ids=entity_ids,
            translation_threshold_m=translation_threshold_m,
            rotation_threshold_deg=rotation_threshold_deg,
            lift_threshold_m=lift_threshold_m,
        )

    # ------------------------------------------------------------------
    # EvidenceScene v4 Pillars 2 & 3: 3D Swept Clearance Field &
    # Sub-Centimeter Bimodal Foreground / Precision Mating Geometry
    # ------------------------------------------------------------------

    def check_swept_clearance(
        self,
        waypoints: Sequence[np.ndarray | Sequence[float]],
        tool_capsule: Capsule3D | Sequence[Capsule3D],
        held_obb: OrientedBox3D | None = None,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        step_m: float = 0.010,
        safety_margin_m: float = 0.008,
        exclude_entity_ids: Sequence[str] = (),
        held_entity_ids: Sequence[str] = (),
        held_exclusion_radius_m: float | None = None,
        exclude_initial_held_volume: bool = True,
        auto_exclude_held_lifecycle: bool = True,
        unknown_policy: str = "conservative",
        min_observed_free_ratio: float = 0.85,
        ray_free_margin_m: float = 0.012,
    ) -> SweptCollisionVerdict:
        """Read-only tri-state 3D swept collision & clearance check over fused multi-frame geometry.

        Excludes self-voxels belonging to ``held_entity_ids`` (and any entity currently in
        ``state=="held_by_effector"`` when ``auto_exclude_held_lifecycle=True``) plus the
        initial-pose ``held_obb`` at ``waypoints[0]`` so carried objects never self-block at step 0,
        while strictly sweeping ``held_obb`` against ALL external scene obstacles.

        Under ``unknown_policy="conservative"`` (default), any unobserved/occluded blind pocket
        along the swept trajectory caps ``safe_travel_distance_m`` and returns ``decision="unknown"``
        with a read-only ``reobservation_hint`` — never silently reporting ``"clear"``.
        """
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            if self._clearance_field.occupied_voxel_count == 0 and (self._last_volumetric_views or self._last_camera_views):
                lazy_views = list(self._last_volumetric_views) or self._to_volumetric_views(self._last_camera_views)
                if lazy_views:
                    self._clearance_field.integrate_views(lazy_views, stride=2, carve_free_space=False)
            entity_states = snap.entity_states_3d
            eff_held_ids: list[str] = [str(e) for e in held_entity_ids]
            if auto_exclude_held_lifecycle:
                for eid, lc in snap.entity_lifecycles.items():
                    if lc.state == "held_by_effector" and eid not in eff_held_ids:
                        eff_held_ids.append(eid)
            cur = snap.cursor
            return self._clearance_field.check_swept_clearance(
                waypoints,
                tool_capsule,
                held_obb,
                cursor=cur,
                step_m=step_m,
                safety_margin_m=safety_margin_m,
                exclude_entity_ids=exclude_entity_ids,
                held_entity_ids=eff_held_ids,
                held_exclusion_radius_m=held_exclusion_radius_m,
                exclude_initial_held_volume=exclude_initial_held_volume,
                entity_states_3d=entity_states,
                unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio,
                ray_free_margin_m=ray_free_margin_m,
            )

    def extract_bimodal_foreground(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        min_separation_m: float = 0.004,
        min_foreground_pixels: int = 12,
        occluder_margin_m: float = 0.015,
    ) -> BimodalForegroundProfile:
        """Full-resolution (stride=1) 1-15 mm bimodal foreground isolation inside a 3D ROI sphere."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            vol_views = list(self._last_volumetric_views)
            views_copy = None if vol_views else dict(self._last_camera_views)
        if not vol_views and views_copy:
            vol_views = self._to_volumetric_views(views_copy) or []
        return _extract_bimodal_foreground_impl(
            vol_views,
            roi_center_xyz_m,
            radius_m,
            cursor=snap.cursor,
            camera_ids=camera_ids,
            min_separation_m=min_separation_m,
            min_foreground_pixels=min_foreground_pixels,
            occluder_margin_m=occluder_margin_m,
        )

    def measure_precision_feature(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        expected_kind: str | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        min_separation_m: float = 0.004,
    ) -> PrecisionFeature3D | None:
        """Measure a sub-centimeter (1-15 mm) thin rod, wall, rim, bore hole, or slot groove."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            vol_views = list(self._last_volumetric_views)
            views_copy = None if vol_views else dict(self._last_camera_views)
        if not vol_views and views_copy:
            vol_views = self._to_volumetric_views(views_copy) or []
        return _measure_precision_feature_impl(
            vol_views,
            roi_center_xyz_m,
            radius_m,
            expected_kind=expected_kind,
            cursor=snap.cursor,
            camera_ids=camera_ids,
            min_separation_m=min_separation_m,
        )

    def assess_mating_alignment(
        self,
        male_pose_or_feature: PrecisionFeature3D | Mapping[str, Any],
        female_feature_or_roi: PrecisionFeature3D | tuple[Sequence[float], float],
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        max_radial_error_m: float = 0.003,
        max_tilt_deg: float = 4.0,
        target_insertion_depth_m: float | None = None,
        depth_tolerance_m: float = 0.0025,
        contact_receipt: Any | None = None,
        female_expected_kind: str = "bore_hole",
        occluder_margin_m: float = 0.015,
    ) -> MatingAlignmentVerdict:
        """Assess peg-in-hole / slot coaxiality & depth with optional ``contact_verification.v1`` cross-check.

        Hard epistemic rule: occluded mating seams unconditionally return ``decision="unknown"``.
        """
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            vol_views = list(self._last_volumetric_views)
            views_copy = None if vol_views else dict(self._last_camera_views)
        if not vol_views and views_copy:
            vol_views = self._to_volumetric_views(views_copy) or []
        contact_verdict = None
        if contact_receipt is not None:
            contact_verdict = self.verify_contact_event(contact_receipt, expected_cursor=snap.cursor)
        return _assess_mating_alignment_impl(
            vol_views,
            male_pose_or_feature,
            female_feature_or_roi,
            cursor=snap.cursor,
            max_radial_error_m=max_radial_error_m,
            max_tilt_deg=max_tilt_deg,
            target_insertion_depth_m=target_insertion_depth_m,
            depth_tolerance_m=depth_tolerance_m,
            contact_verdict=contact_verdict,
            female_expected_kind=female_expected_kind,
            occluder_margin_m=occluder_margin_m,
        )

    # ------------------------------------------------------------------
    # EvidenceScene v4 Pillar 4: Unified 4D Cross-Time Entity Tracking &
    # Ground-Truth-Free Schur-Gated RGB-D Visual Odometry
    # ------------------------------------------------------------------

    def mark_entity_held(
        self,
        entity_id: str,
        *,
        effector_id: str = "default_effector",
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Atomically record ``entity_id`` as ``held_by_effector`` in ``SceneStore``."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eid = str(entity_id)
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, req_cursor)
            prev = head.entity_lifecycles.get(eid)
            prev_st = head.entity_states_3d.get(eid)
            prev_xyz = (
                prev.world_xyz_m
                if prev is not None and prev.world_xyz_m is not None
                else (tuple(float(v) for v in prev_st.obb.center_xyz_m) if prev_st is not None and hasattr(prev_st, "obb") else None)
            )
            rec = EntityLifecycleRecord(
                entity_id=eid,
                state="held_by_effector",
                world_xyz_m=prev_xyz,
                last_verified_cursor=prev.last_verified_cursor if prev is not None else head.cursor,
                last_station_xyyaw=head.station_xyyaw,
                age_revisions=0,
                fov_status="in_fov",
                observing_camera_id=None,
                effector_id=str(effector_id),
                reason="entity_marked_held_by_effector",
            )
            self._store.commit_bundle(head.cursor, entity_lifecycles={eid: rec}, cause="physical_motion")
            return rec

    def mark_entity_released(
        self,
        entity_id: str,
        *,
        release_xyz_m: Sequence[float] | None = None,
        settling: bool = True,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Atomically transition ``entity_id`` out of ``held_by_effector`` into ``post_release_settling`` (or ``unknown``)."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eid = str(entity_id)
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, req_cursor)
            prev = head.entity_lifecycles.get(eid)
            prev_st = head.entity_states_3d.get(eid)
            if release_xyz_m is not None:
                arr = np.asarray(release_xyz_m, dtype=np.float64).reshape(3)
                rel_xyz: tuple[float, float, float] | None = (float(arr[0]), float(arr[1]), float(arr[2]))
            elif prev is not None and prev.world_xyz_m is not None:
                rel_xyz = prev.world_xyz_m
            elif prev_st is not None and hasattr(prev_st, "obb"):
                rel_xyz = tuple(float(v) for v in prev_st.obb.center_xyz_m)
            else:
                rel_xyz = None
            new_state = "post_release_settling" if settling else "unknown"
            rec = EntityLifecycleRecord(
                entity_id=eid,
                state=new_state,
                world_xyz_m=rel_xyz,
                last_verified_cursor=prev.last_verified_cursor if prev is not None else head.cursor,
                last_station_xyyaw=head.station_xyyaw,
                age_revisions=0,
                fov_status="in_fov" if rel_xyz is not None else "unknown",
                observing_camera_id=None,
                effector_id=None,
                reason="entity_released_entering_post_release_settling" if settling else "entity_released_pending_observation",
            )
            if settling:
                self._tracker_4d.notify_released(eid, anchor_xyz_m=rel_xyz)
            prev_tr = head.entity_tracks_4d.get(eid)
            tracks_upd = None
            if prev_tr is not None and isinstance(prev_tr, EntityTrack4D):
                tracks_upd = {
                    eid: EntityTrack4D(
                        entity_id=eid,
                        samples=prev_tr.samples,
                        current_velocity_xyz_mps=prev_tr.current_velocity_xyz_mps,
                        is_settling=bool(settling),
                        recent_events=prev_tr.recent_events,
                        metrics=prev_tr.metrics,
                    )
                }
            self._store.commit_bundle(
                head.cursor,
                entity_lifecycles={eid: rec},
                entity_tracks_4d=tracks_upd,
                cause="physical_motion",
            )
            return rec

    def align_vo_frame(
        self,
        frame: RGBDFrameInput,
        *,
        dynamic_entities: Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> VOFrameAlignment:
        """Run read-only Schur-gated RGB-D visual odometry alignment for a single frame."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            if self._vo_adapter.static_map_size == 0 and self._last_volumetric_views:
                for ref_v in self._last_volumetric_views:
                    self._vo_adapter.register_static_reference(
                        ref_v,
                        ref_v.world_from_camera_4x4,
                        dynamic_entities=snap.entity_states_3d,
                    )
            dyn = dynamic_entities if dynamic_entities is not None else snap.entity_states_3d
            T_in = _normalize_se3(frame.world_from_camera_4x4)
            v_ad = CalibratedViewAdapter(
                camera_id=frame.camera_id,
                rgb_u8=np.asarray(frame.rgb_u8, dtype=np.uint8),
                depth_m=np.asarray(frame.depth_m),
                intrinsics_3x3=np.asarray(frame.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
                world_from_camera_4x4=T_in,
                valid_mask=frame.valid_mask,
                exclude_mask=frame.exclude_mask,
            )
            return self._vo_adapter.align_frame(
                v_ad,
                pose_source=str(getattr(frame, "pose_source", "calibrated_known")),
                dynamic_entities=dyn,
                update_reference_on_success=False,
            )

    def track_step(
        self,
        frames: Sequence[RGBDFrameInput],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str, np.ndarray | Sequence[float]] | None = None,
        detect_intruders: bool = True,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> TrackingStepReceipt:
        """Fast-path 4D cross-time tracking tick committed atomically in one ``SceneStore`` revision (`revision + 1`)."""
        if not frames:
            raise ValueError("track_step requires at least one RGBDFrameInput")
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eff_clock = str(clock_id or self._last_clock_id)
        eff_ns = int(observation_ns) if observation_ns is not None else None

        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, req_cursor)
            next_cur = SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)

            # Optional VO gating for any non-calibrated streaming frame
            vo_commit: dict[str, VOFrameAlignment] | None = None
            vol_views: list[CalibratedViewAdapter] = []
            has_vo = any(getattr(fr, "pose_source", "calibrated_known") != "calibrated_known" for fr in frames)
            if has_vo and self._vo_adapter.static_map_size == 0 and self._last_volumetric_views:
                for ref_v in self._last_volumetric_views:
                    self._vo_adapter.register_static_reference(
                        ref_v,
                        ref_v.world_from_camera_4x4,
                        dynamic_entities=head.entity_states_3d,
                    )
            for fr in frames:
                T_in = _normalize_se3(fr.world_from_camera_4x4)
                psrc = str(getattr(fr, "pose_source", "calibrated_known"))
                v_ad = CalibratedViewAdapter(
                    camera_id=fr.camera_id,
                    rgb_u8=np.asarray(fr.rgb_u8, dtype=np.uint8),
                    depth_m=np.asarray(fr.depth_m),
                    intrinsics_3x3=np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
                    world_from_camera_4x4=T_in,
                    valid_mask=fr.valid_mask,
                    exclude_mask=fr.exclude_mask,
                )
                if psrc != "calibrated_known":
                    al = self._vo_adapter.align_frame(
                        v_ad,
                        pose_source=psrc,
                        dynamic_entities=head.entity_states_3d,
                        update_reference_on_success=False,
                    )
                    if vo_commit is None:
                        vo_commit = {}
                    vo_commit[fr.camera_id] = al
                    if al.method == "abstained":
                        continue
                    T_eff = al.pose_matrix()
                    if T_eff is not None:
                        v_ad = CalibratedViewAdapter(
                            camera_id=fr.camera_id,
                            rgb_u8=v_ad.rgb_u8,
                            depth_m=v_ad.depth_m,
                            intrinsics_3x3=v_ad.intrinsics_3x3,
                            world_from_camera_4x4=T_eff,
                            valid_mask=fr.valid_mask,
                            exclude_mask=fr.exclude_mask,
                        )
                vol_views.append(v_ad)

            if not vol_views:
                # Every frame abstained by Schur VO -> record VO receipts only without mutating tracks/states!
                snap_ab = self._store.commit_bundle(head.cursor, vo_alignments=vo_commit, cause="observation")
                return TrackingStepReceipt(
                    cursor=snap_ab.cursor,
                    tracks=snap_ab.entity_tracks_4d,
                    events=(),
                    intruder_verdict=self._tracker_4d.step(
                        [],
                        next_cursor=snap_ab.cursor,
                        observation_ns=eff_ns,
                        sensor_clock_id=eff_clock,
                        prev_tracks=snap_ab.entity_tracks_4d,
                        prev_states_3d=snap_ab.entity_states_3d,
                        prev_lifecycles=snap_ab.entity_lifecycles,
                        entity_ids=(),
                        detect_intruders=False,
                    )["intruder_verdict"],
                    latency_ms=0.0,
                    metrics={"vo_all_abstained": True},
                )

            step_res = self._tracker_4d.step(
                vol_views,
                next_cursor=next_cur,
                observation_ns=eff_ns,
                sensor_clock_id=eff_clock,
                prev_tracks=head.entity_tracks_4d,
                prev_states_3d=head.entity_states_3d,
                prev_lifecycles=head.entity_lifecycles,
                entity_ids=entity_ids,
                effector_poses_world=effector_poses_world,
                detect_intruders=detect_intruders,
                support_plane_z_m=self._last_support_plane_z_m,
            )

            # Build atomic EntityLifecycleRecord updates
            lc_commit: dict[str, EntityLifecycleRecord] = {}
            for eid, upd in step_res["lifecycle_updates"].items():
                prev_lc = head.entity_lifecycles.get(eid)
                newly_ver = bool(upd.get("newly_verified", upd["state"] in ("in_fov_verified", "relocated_verified", "post_release_settling")))
                last_cur = next_cur if newly_ver else (prev_lc.last_verified_cursor if prev_lc is not None else None)
                age_rev = 0 if newly_ver else (max(0, next_cur.revision - last_cur.revision) if last_cur is not None else 0)
                lc_commit[eid] = EntityLifecycleRecord(
                    entity_id=eid,
                    state=str(upd["state"]),
                    world_xyz_m=upd.get("world_xyz_m"),
                    last_verified_cursor=last_cur,
                    last_station_xyyaw=head.station_xyyaw,
                    age_revisions=age_rev,
                    fov_status=str(upd.get("fov_status", "unknown")),
                    observing_camera_id=upd.get("observing_camera_id"),
                    effector_id=upd.get("effector_id"),
                    reason=str(upd.get("reason", "")),
                    metrics=dict(upd.get("metrics", {})),
                )

            cause = "physical_motion" if step_res["events"] else "observation"
            snap = self._store.commit_bundle(
                head.cursor,
                entity_lifecycles=lc_commit or None,
                entity_states_3d=step_res["states_3d"] or None,
                entity_tracks_4d=step_res["tracks"] or None,
                vo_alignments=vo_commit,
                cause=cause,
            )
            self._last_volumetric_views = list(vol_views)
            if eff_ns is not None:
                self._last_obs_ns = eff_ns
            self._last_clock_id = eff_clock
            return TrackingStepReceipt(
                cursor=snap.cursor,
                tracks=step_res["tracks"],
                events=step_res["events"],
                intruder_verdict=step_res["intruder_verdict"],
                latency_ms=float(step_res["latency_ms"]),
                metrics={"cause": cause, "tracked_entity_count": len(step_res["tracks"])},
            )

    def get_entity_track(
        self,
        entity_id: str,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntityTrack4D | None:
        """Read the authoritative 4D trajectory track for ``entity_id`` from ``SceneStore``."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            tr = snap.entity_tracks_4d.get(str(entity_id))
            return tr if isinstance(tr, EntityTrack4D) else None
