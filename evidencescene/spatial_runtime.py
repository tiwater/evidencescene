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
from dataclasses import asdict, dataclass, replace as _dc_replace
from types import MappingProxyType
import hashlib
import math
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as _ScipyRotation

from evidencescene.contact_verification import CalibratedDepthRayView
from evidencescene.observability.factor_graph_observability import (
    build_se3_landmark_jacobians,
    evaluate_schur_observability_gate,
)
from evidencescene.primitives.calibrated_frame import (
    LIFT_EVACUATION_CONTRACT_VERSION,
    TOOL_TIP_CLEARANCE_CONTRACT_VERSION,
    CalibratedRGBDFrame,
    assess_lift_site_evacuation as _assess_lift_site_evacuation_impl,
    assess_tool_tip_depth_clearance as _assess_tool_tip_depth_clearance_impl,
    get_undistort_remap_cache_stats,
    has_nonzero_distortion,
    normalize_distortion_coeffs,
    undistort_rgbd_frame,
)
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    GeometryRef,
    MeasuredAffordanceAnchor,
    ObjectSurface,
    PoseBundleItem,
    PoseTangent,
    RegisteredDepth,
    RevisionConflict,
    SceneCapacityError,
    SceneCursor,
    SceneStore,
    SemanticObservation,
    SpatialSnapshot,
    SurfaceBundleItem,
    UnavailablePoseBundleItem,
    VerifiedDepthBuffer,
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
    mask_points_in_world_capsules,
    measure_precision_feature as _measure_precision_feature_impl,
    normalize_world_capsules,
)


@dataclass(frozen=True)
class RGBDFrameInput:
    """Backward-compatible calibrated RGB-D camera frame input (converged with ``CalibratedRGBDFrame``)."""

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
    distortion_coeffs: tuple[float, ...] | Sequence[float] | None = None
    already_rectified: bool = False

    def to_calibrated_frame(self) -> CalibratedRGBDFrame:
        return CalibratedRGBDFrame(
            camera_id=self.camera_id,
            rgb_u8=self.rgb_u8,
            depth_m=self.depth_m,
            intrinsics_3x3=self.intrinsics_3x3,
            world_from_camera_4x4=self.world_from_camera_4x4,
            distortion_coeffs=normalize_distortion_coeffs(self.distortion_coeffs),
            already_rectified=self.already_rectified,
            camera_convention="opencv",
            mount=self.mount,
            valid_mask=self.valid_mask,
            exclude_mask=self.exclude_mask,
            fovy_deg=self.fovy_deg,
            aspect=self.aspect,
            pose_source=self.pose_source,
        )

    @classmethod
    def from_calibrated_frame(cls, frame: Any) -> RGBDFrameInput:
        cf = CalibratedRGBDFrame.from_any(frame).rectified()
        rgb = cf.rgb_u8 if cf.rgb_u8 is not None else np.zeros((cf.height, cf.width, 3), dtype=np.uint8)
        return cls(
            camera_id=cf.camera_id,
            rgb_u8=rgb,
            depth_m=cf.depth_m,
            intrinsics_3x3=cf.intrinsics_3x3,
            world_from_camera_4x4=cf.world_from_optical_4x4,
            mount=cf.mount,
            fovy_deg=cf.fovy_deg,
            aspect=cf.aspect,
            valid_mask=cf.valid_mask,
            exclude_mask=cf.exclude_mask,
            pose_source=cf.pose_source,
            distortion_coeffs=(),
            already_rectified=True,
        )


def _coerce_rectified_frame(fr: Any) -> RGBDFrameInput:
    """Normalize any calibrated camera frame contract and rectify distortion ONCE via cached remap."""
    if isinstance(fr, RGBDFrameInput):
        if fr.already_rectified or not has_nonzero_distortion(fr.distortion_coeffs):
            return fr
        rgb_r, dep_r, vm_r, em_r, K_r, did_rect = undistort_rgbd_frame(
            fr.rgb_u8,
            fr.depth_m,
            fr.intrinsics_3x3,
            fr.distortion_coeffs,
            valid_mask=fr.valid_mask,
            exclude_mask=fr.exclude_mask,
        )
        if not did_rect or rgb_r is None:
            return fr
        return RGBDFrameInput(
            camera_id=fr.camera_id,
            rgb_u8=rgb_r,
            depth_m=dep_r,
            intrinsics_3x3=K_r,
            world_from_camera_4x4=fr.world_from_camera_4x4,
            mount=fr.mount,
            fovy_deg=fr.fovy_deg,
            aspect=fr.aspect,
            valid_mask=vm_r,
            exclude_mask=em_r,
            pose_source=fr.pose_source,
            distortion_coeffs=(),
            already_rectified=True,
        )
    return RGBDFrameInput.from_calibrated_frame(fr)


@dataclass(frozen=True)
class PlaneHint:
    """Optional measured/calibrated support-plane prior in the scene frame.

    Plane equation is ``n . p + offset_m = 0``. For a horizontal support plane at height
    ``z = height_z_m`` with upward normal ``(0, 0, 1)``, supply ``height_z_m=z`` directly
    and ``offset_m`` is computed automatically as ``-height_z_m``.
    """

    owner_id: str = "tabletop"
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    offset_m: float = 0.0  # n . p + offset_m = 0
    rmse_m: float = 0.002
    height_z_m: float | None = None

    def __post_init__(self) -> None:
        n = (float(self.normal[0]), float(self.normal[1]), float(self.normal[2]))
        object.__setattr__(self, "normal", n)
        if self.height_z_m is not None:
            hz = float(self.height_z_m)
            if not math.isfinite(hz):
                raise ValueError("PlaneHint.height_z_m must be finite")
            object.__setattr__(self, "height_z_m", hz)
            # For n = (nx, ny, nz) passing through (0, 0, height_z_m): nz * height_z_m + offset_m = 0
            nz = n[2] if abs(n[2]) > 1e-9 else 1.0
            object.__setattr__(self, "offset_m", -nz * hz)
        else:
            off = float(self.offset_m)
            object.__setattr__(self, "offset_m", off)
            if abs(n[0]) < 1e-9 and abs(n[1]) < 1e-9 and abs(n[2]) > 1e-9:
                object.__setattr__(self, "height_z_m", -off / n[2])

    @classmethod
    def horizontal(cls, height_z_m: float, *, owner_id: str = "tabletop", rmse_m: float = 0.002) -> PlaneHint:
        """Construct a horizontal Z-up support plane at ``z = height_z_m`` without manual sign negation."""
        return cls(owner_id=owner_id, normal=(0.0, 0.0, 1.0), height_z_m=float(height_z_m), rmse_m=float(rmse_m))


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
    r_in = arr[:3, :3]
    if float(np.max(np.abs(r_in.T @ r_in - np.eye(3)))) < 1e-5 and float(np.linalg.det(r_in)) > 0.0:
        rot = r_in
    else:
        u, _, vt = np.linalg.svd(r_in)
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


def _rgbd_buffer_sample_sig(
    rgb_u8: np.ndarray,
    depth_f32: np.ndarray,
    valid_mask: np.ndarray | None,
    exclude_mask: np.ndarray | None,
) -> tuple[Any, ...]:
    """Sub-10us coarse content signature for deduplicating repeated RGB-D observations."""
    h, w = int(depth_f32.shape[0]), int(depth_f32.shape[1])
    st = max(1, min(32, max(h, w) // 16))
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(np.ascontiguousarray(rgb_u8[::st, ::st]).data)
    hasher.update(np.ascontiguousarray(depth_f32[::st, ::st]).data)
    if valid_mask is not None:
        hasher.update(b"V1")
        hasher.update(np.ascontiguousarray(valid_mask[::st, ::st], dtype=np.bool_).data)
    else:
        hasher.update(b"V0")
    if exclude_mask is not None:
        hasher.update(b"E1")
        hasher.update(np.ascontiguousarray(exclude_mask[::st, ::st], dtype=np.bool_).data)
    else:
        hasher.update(b"E0")
    return (h, w, str(depth_f32.dtype), valid_mask is not None, exclude_mask is not None, hasher.digest())


class EvidenceSceneRuntime:
    """Thread-safe EvidenceScene v4 Spatial State Runtime.

    Maintains a single `SceneStore` commit boundary shared between:
      - Machine Spatial State API (`snapshot_dict`, `assess_spatial_requirements`,
        `revalidate_spatial_requirements`, `evaluate_viewpoints`, `changes_since`)
      - Visualization data interface (`snapshot`, `snapshot_dict`, `surfels_payload`,
        `select_surface_target`)
      - Concurrent multi-producer volumetric mapping, Schur-gated VO, and 4D tracking
        with fine-grained lock separation (`_mapping_lock < _vo_lock < _tracking_lock < _lock`).
    """

    def __init__(
        self,
        frame_id: str = "sim_world",
        *,
        scene_id: str | None = None,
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
        self._store = SceneStore(self._frame_id, scene_id=scene_id)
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
        }
        self._clear_observation_metadata()

    def _clear_observation_metadata(self) -> None:
        self._last_clock_id = "evidencescene-clock"
        self._last_obs_ns = 0
        self._last_mapping_obs_ns_by_clock: dict[str, int] = {}
        self._last_track_obs_ns_by_clock: dict[str, int] = {}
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

    def _peek_rgbd_depth_digest_locked(
        self,
        *,
        rgb_u8: np.ndarray,
        depth_f32: np.ndarray,
        vm_b: np.ndarray | None,
        em_b: np.ndarray | None,
        sig: tuple[Any, ...],
    ) -> tuple[bytes, str] | None:
        cand_ids = self._rgbd_buf_by_sig.get(sig)
        if not cand_ids:
            return None
        for bid in cand_ids:
            entry = self._rgbd_buf_pool.get(bid)
            if entry is None or "depth_mm_bytes" not in entry or "depth_mm_sha256" not in entry:
                continue
            if not np.array_equal(entry["depth_m"], depth_f32, equal_nan=True):
                continue
            if not np.array_equal(entry["rgb"], rgb_u8):
                continue
            if (vm_b is None) != (entry["valid_mask"] is None):
                continue
            if vm_b is not None and not np.array_equal(entry["valid_mask"], vm_b):
                continue
            if (em_b is None) != (entry["exclude_mask"] is None):
                continue
            if em_b is not None and not np.array_equal(entry["exclude_mask"], em_b):
                continue
            return entry["depth_mm_bytes"], entry["depth_mm_sha256"]
        return None

    def _dedup_pin_rgbd_view_locked(
        self,
        *,
        camera_id: str,
        observation_id: str,
        rgb_u8: np.ndarray,
        depth_f32: np.ndarray,
        intrinsics_3x3: np.ndarray,
        camera_position_m: tuple[float, float, float],
        camera_quaternion_wxyz: tuple[float, float, float, float],
        sensor_clock_id: str,
        observation_ns: int,
        valid_mask: np.ndarray | None,
        exclude_mask: np.ndarray | None,
        camera_role: str,
        camera_convention: str = "opencv",
        min_depth_m: float = 0.04,
        max_depth_m: float = 2.60,
        precomputed_sig: tuple[Any, ...] | None = None,
        precomputed_depth_mm_bytes: bytes | None = None,
        precomputed_depth_mm_sha256: str | None = None,
    ) -> tuple[Any, int, VerifiedDepthBuffer]:
        """Deduplicate identical immutable RGB-D arrays across revisions via fast signature + exact check."""
        from evidencescene.spatial_relations import CalibratedCameraObservation, depth_m_to_uint16_mm

        vm_b = np.asarray(valid_mask, dtype=np.bool_) if valid_mask is not None else None
        em_b = np.asarray(exclude_mask, dtype=np.bool_) if exclude_mask is not None else None
        sig = precomputed_sig if precomputed_sig is not None else _rgbd_buffer_sample_sig(rgb_u8, depth_f32, vm_b, em_b)

        cand_ids = self._rgbd_buf_by_sig.get(sig)
        if cand_ids:
            for bid in cand_ids:
                entry = self._rgbd_buf_pool.get(bid)
                if entry is None:
                    continue
                if not np.array_equal(entry["depth_m"], depth_f32, equal_nan=True):
                    continue
                if not np.array_equal(entry["rgb"], rgb_u8):
                    continue
                if (vm_b is None) != (entry["valid_mask"] is None):
                    continue
                if vm_b is not None and not np.array_equal(entry["valid_mask"], vm_b):
                    continue
                if (em_b is None) != (entry["exclude_mask"] is None):
                    continue
                if em_b is not None and not np.array_equal(entry["exclude_mask"], em_b):
                    continue
                # Exact content match: share pinned read-only arrays at zero extra byte cost!
                entry["refcount"] += 1
                self._rgbd_shared_hits += 1
                k_ro = np.array(intrinsics_3x3, dtype=np.float64, copy=True)
                k_ro.setflags(write=False)
                obs = CalibratedCameraObservation.from_shared_buffers(
                    camera_id=camera_id,
                    observation_id=observation_id,
                    rgb=entry["rgb"],
                    depth_m=entry["depth_m"],
                    intrinsics_matrix=k_ro,
                    camera_position_m=camera_position_m,
                    camera_quaternion_wxyz=camera_quaternion_wxyz,
                    sensor_clock_id=sensor_clock_id,
                    observation_ns=observation_ns,
                    camera_convention=camera_convention,
                    min_depth_m=min_depth_m,
                    max_depth_m=max_depth_m,
                    valid_mask=entry["valid_mask"],
                    exclude_mask=entry["exclude_mask"],
                    camera_role=camera_role,
                )
                mm_bytes = entry.get("depth_mm_bytes")
                mm_sha = entry.get("depth_mm_sha256")
                if mm_bytes is None or mm_sha is None:
                    if precomputed_depth_mm_bytes is not None and precomputed_depth_mm_sha256 is not None:
                        mm_bytes = precomputed_depth_mm_bytes
                        mm_sha = precomputed_depth_mm_sha256
                    else:
                        mm_bytes = depth_m_to_uint16_mm(entry["depth_m"]).tobytes()
                        mm_sha = hashlib.sha256(mm_bytes).hexdigest()
                    entry["depth_mm_bytes"] = mm_bytes
                    entry["depth_mm_sha256"] = mm_sha
                vbuf = VerifiedDepthBuffer(
                    camera_frame=camera_id,
                    calibration_id=obs.calibration_id,
                    depth_mm_sha256=mm_sha,
                    image_shape=(obs.image_height, obs.image_width),
                    _data=mm_bytes,
                    observation_id=observation_id,
                )
                return obs, bid, vbuf

        # Novel frame: copy once into immutable read-only buffers and charge bytes once in pool
        obs = CalibratedCameraObservation(
            camera_id=camera_id,
            observation_id=observation_id,
            rgb=rgb_u8,
            depth_m=depth_f32,
            intrinsics_matrix=intrinsics_3x3,
            camera_position_m=camera_position_m,
            camera_quaternion_wxyz=camera_quaternion_wxyz,
            sensor_clock_id=sensor_clock_id,
            observation_ns=observation_ns,
            camera_convention=camera_convention,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            valid_mask=vm_b,
            exclude_mask=em_b,
            camera_role=camera_role,
        )
        if precomputed_depth_mm_bytes is not None and precomputed_depth_mm_sha256 is not None:
            mm_bytes = precomputed_depth_mm_bytes
            mm_sha = precomputed_depth_mm_sha256
        else:
            mm_bytes = depth_m_to_uint16_mm(obs.depth_m).tobytes()
            mm_sha = hashlib.sha256(mm_bytes).hexdigest()
        self._rgbd_buf_seq += 1
        bid = self._rgbd_buf_seq
        nbytes = obs.payload_bytes
        self._rgbd_buf_pool[bid] = {
            "sig": sig,
            "rgb": obs.rgb,
            "depth_m": obs.depth_m,
            "valid_mask": obs.valid_mask,
            "exclude_mask": obs.exclude_mask,
            "depth_mm_bytes": mm_bytes,
            "depth_mm_sha256": mm_sha,
            "nbytes": nbytes,
            "refcount": 1,
        }
        self._rgbd_buf_by_sig.setdefault(sig, []).append(bid)
        self._retained_rgbd_bytes += nbytes
        vbuf = VerifiedDepthBuffer(
            camera_frame=camera_id,
            calibration_id=obs.calibration_id,
            depth_mm_sha256=mm_sha,
            image_shape=(obs.image_height, obs.image_width),
            _data=mm_bytes,
            observation_id=observation_id,
        )
        return obs, bid, vbuf

    def _release_rgbd_revision_locked(self, rev_key: tuple[int, int]) -> None:
        self._rgbd_views_by_cursor.pop(rev_key, None)
        self._rgbd_record_meta_by_cursor.pop(rev_key, None)
        meta = self._rgbd_meta_by_cursor.pop(rev_key, None)
        if meta is None:
            return
        _, buf_ids = meta
        for bid in buf_ids.values():
            entry = self._rgbd_buf_pool.get(bid)
            if entry is None:
                continue
            entry["refcount"] -= 1
            if entry["refcount"] <= 0:
                self._retained_rgbd_bytes = max(0, self._retained_rgbd_bytes - int(entry["nbytes"]))
                sig = entry["sig"]
                self._rgbd_buf_pool.pop(bid, None)
                sig_list = self._rgbd_buf_by_sig.get(sig)
                if sig_list is not None:
                    try:
                        sig_list.remove(bid)
                    except ValueError:
                        pass
                    if not sig_list:
                        self._rgbd_buf_by_sig.pop(sig, None)

    def _store_rgbd_views_locked(
        self,
        cursor: SceneCursor,
        views: Mapping[str, Any],
        *,
        observation_ns: int | None = None,
        buf_ids: Mapping[str, int] | None = None,
        record_meta: Mapping[str, Any] | None = None,
    ) -> None:
        if not views:
            return
        key = (int(cursor.epoch), int(cursor.revision))
        obs_ns_val = int(observation_ns) if observation_ns is not None else int(self._last_obs_ns)
        if key in self._rgbd_views_by_cursor:
            self._release_rgbd_revision_locked(key)
        else:
            self._rgbd_view_order.append(key)
        self._rgbd_views_by_cursor[key] = dict(views)
        self._rgbd_meta_by_cursor[key] = (obs_ns_val, dict(buf_ids) if buf_ids is not None else {})
        if record_meta is not None:
            self._rgbd_record_meta_by_cursor[key] = dict(record_meta)
        self._rgbd_total_stored_obs += len(views)

        # Deterministic oldest-first eviction honoring:
        #   1) max_retained_rgbd_revisions
        #   2) max_retained_rgbd_window_ns (if configured)
        #   3) max_retained_rgbd_bytes (never evicting the newest committed revision or pinned cursors)
        self._evict_rgbd_views_locked(protect_key=key, newest_obs_ns=obs_ns_val)

    def _evict_rgbd_views_locked(
        self,
        *,
        protect_key: tuple[int, int] | None = None,
        newest_obs_ns: int | None = None,
    ) -> None:
        pinned_rgbd_keys = {
            entry["rgbd_key"]
            for entry in self._pinned_cursors.values()
            if entry.get("rgbd_key") is not None
        }
        obs_ns_val = int(newest_obs_ns) if newest_obs_ns is not None else int(self._last_obs_ns)
        while len(self._rgbd_views_by_cursor) > 1 and self._rgbd_view_order:
            # Find oldest unpinned, unprotected retained RGB-D key
            evict_idx: int | None = None
            oldest: tuple[int, int] | None = None
            for idx, cand in enumerate(self._rgbd_view_order):
                if cand not in self._rgbd_views_by_cursor:
                    evict_idx = idx
                    oldest = cand
                    break
                if cand == protect_key or cand in pinned_rgbd_keys:
                    continue
                evict_idx = idx
                oldest = cand
                break
            if evict_idx is None or oldest is None:
                break
            if oldest not in self._rgbd_views_by_cursor:
                del self._rgbd_view_order[evict_idx]
                continue
            unpinned_count = sum(1 for k in self._rgbd_views_by_cursor if k not in pinned_rgbd_keys)
            evict_reason: str | None = None
            if unpinned_count > self._max_retained_rgbd_revisions:
                evict_reason = "count"
            elif self._max_retained_rgbd_window_ns is not None:
                oldest_meta = self._rgbd_meta_by_cursor.get(oldest)
                if oldest_meta is not None and (obs_ns_val - oldest_meta[0]) > self._max_retained_rgbd_window_ns:
                    evict_reason = "window"
            if evict_reason is None and self._retained_rgbd_bytes > self._max_retained_rgbd_bytes:
                evict_reason = "bytes"
            if evict_reason is None:
                break
            del self._rgbd_view_order[evict_idx]
            self._release_rgbd_revision_locked(oldest)
            self._rgbd_evicted_revisions += 1
            self._rgbd_evicted_any = True
            if evict_reason == "count":
                self._rgbd_evicted_for_count += 1
            elif evict_reason == "window":
                self._rgbd_evicted_for_window += 1
            else:
                self._rgbd_evicted_for_bytes += 1

    def _find_rgbd_key_for_snapshot_locked(self, snap: SpatialSnapshot) -> tuple[int, int] | None:
        if not snap.semantic_views:
            return None
        ep = int(snap.cursor.epoch)
        rev = int(snap.cursor.revision)
        for cap_rev in sorted((r for (c_ep, r) in self._rgbd_views_by_cursor.keys() if c_ep == ep and r <= rev), reverse=True):
            views = self._rgbd_views_by_cursor.get((ep, cap_rev))
            if views and all(
                cid in views and getattr(views[cid], "observation_id", None) == sem.observation_id
                for cid, sem in snap.semantic_views.items()
            ):
                return (ep, cap_rev)
        return None

    def is_ephemeral_cursor(self, cursor: SceneCursor | Mapping[str, Any] | None) -> bool:
        """Return True if ``cursor`` came from a non-retained ephemeral substep (e.g., ``track_step_fast(retain_frames=False)``)."""
        if cursor is None:
            return False
        if isinstance(cursor, Mapping):
            if str(cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep":
                return True
            if cursor.get("pinnable") is False:
                return True
            raw = cursor.get("cursor", cursor)
        else:
            raw = cursor
        try:
            q_cur = self._parse_cursor(raw)
        except Exception:
            return False
        with self._lock:
            snap = self._store.snapshot_at(q_cur)
            if snap is not None and getattr(snap, "cursor_kind", "full_observation") == "ephemeral_substep":
                return True
            return (int(q_cur.epoch), int(q_cur.revision)) in self._ephemeral_cursor_keys

    def resolve_full_observation_cursor(self, cursor: SceneCursor | Mapping[str, Any] | None = None) -> SceneCursor | None:
        """Resolve ``cursor`` to the latest revision-aligned full-observation cursor with retained RGB-D views."""
        with self._lock:
            head = self._store.snapshot()
            snap = head if cursor is None else self._store.snapshot_at(self._parse_cursor(cursor))
            if snap is None:
                return None
            key = (int(snap.cursor.epoch), int(snap.cursor.revision))
            is_ephem = getattr(snap, "cursor_kind", "full_observation") == "ephemeral_substep" or (
                key in self._ephemeral_cursor_keys
            )
            if not is_ephem:
                return snap.cursor
            ptr = getattr(snap, "last_full_observation_cursor", None)
            if ptr is not None and self._store.snapshot_at(ptr) is not None:
                return ptr
            rgbd_key = self._find_rgbd_key_for_snapshot_locked(snap)
            if rgbd_key is not None:
                cand = SceneCursor(scene_id=snap.cursor.scene_id, epoch=int(rgbd_key[0]), revision=int(rgbd_key[1]))
                if self._store.snapshot_at(cand) is not None:
                    return cand
            ep = int(snap.cursor.epoch)
            for r in range(int(snap.cursor.revision) - 1, 0, -1):
                if (ep, r) in self._ephemeral_cursor_keys:
                    continue
                cand = SceneCursor(scene_id=snap.cursor.scene_id, epoch=ep, revision=r)
                if self._store.snapshot_at(cand) is not None:
                    return cand
            return snap.cursor

    def pin_cursor(
        self,
        cursor: SceneCursor | Mapping[str, Any],
        *,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Pin a retained milestone cursor against snapshot, RGB-D, and clearance-field eviction."""
        is_ephem_hint = isinstance(cursor, Mapping) and (
            str(cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
            or cursor.get("pinnable") is False
        )
        raw_cur = cursor.get("cursor", cursor) if isinstance(cursor, Mapping) else cursor
        q_cur = self._parse_cursor(raw_cur)
        with self._lock:
            head = self._store.snapshot()
            if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("Cannot pin cursor from a different or reset scene epoch", cursor=head.cursor)
            key = (int(q_cur.epoch), int(q_cur.revision))
            if is_ephem_hint or key in self._ephemeral_cursor_keys:
                return {
                    "pinned": False,
                    "cursor": self._cursor_dict(q_cur),
                    "label": str(label) if label is not None else None,
                    "cursor_kind": "ephemeral_substep",
                    "pinnable": False,
                    "reason": "ephemeral_substep_cursor_not_pinnable",
                    "pinned_count": len(self._pinned_cursors),
                    "max_pinned_cursors": self._max_pinned_cursors,
                }
            snap = self._store.snapshot_at(q_cur)
            if snap is None:
                raise RevisionConflict("Cannot pin cursor: snapshot has been evicted from SceneStore", cursor=head.cursor)
            if key in self._pinned_cursors:
                entry = self._pinned_cursors[key]
                if label is not None:
                    entry["label"] = str(label)
                    self._store.pin_snapshot(q_cur, label=label, max_pins=self._max_pinned_cursors)
                return {
                    "pinned": True,
                    "cursor": self._cursor_dict(q_cur),
                    "label": entry["label"],
                    "cursor_kind": "full_observation",
                    "pinnable": True,
                    "reason": "cursor_pinned",
                    "pinned_count": len(self._pinned_cursors),
                    "max_pinned_cursors": self._max_pinned_cursors,
                }
            if len(self._pinned_cursors) >= self._max_pinned_cursors:
                raise SceneCapacityError(
                    f"Pinned cursor limit ({self._max_pinned_cursors}) reached; unpin an existing cursor first",
                    cursor=head.cursor,
                )
            rgbd_key = self._find_rgbd_key_for_snapshot_locked(snap)
            if snap.semantic_views and rgbd_key is None:
                raise RevisionConflict(
                    "Cannot pin cursor: retained RGB-D views for this revision have already been evicted",
                    cursor=head.cursor,
                )
            cf_ver: int | None = None
            if snap.clearance_field_ref is not None:
                cand_ver = int(snap.clearance_field_ref.owner_version)
                if not self._clearance_field.pin_version(cand_ver):
                    raise RevisionConflict(
                        f"Cannot pin cursor: clearance field version {cand_ver} has already been evicted",
                        cursor=head.cursor,
                    )
                cf_ver = cand_ver
            try:
                self._store.pin_snapshot(q_cur, label=label, max_pins=self._max_pinned_cursors)
            except Exception:
                if cf_ver is not None:
                    self._clearance_field.unpin_version(cf_ver)
                raise
            self._pinned_cursors[key] = {
                "cursor": q_cur,
                "rgbd_key": rgbd_key,
                "clearance_version": cf_ver,
                "label": str(label) if label is not None else None,
            }
            return {
                "pinned": True,
                "cursor": self._cursor_dict(q_cur),
                "label": self._pinned_cursors[key]["label"],
                "cursor_kind": "full_observation",
                "pinnable": True,
                "reason": "cursor_pinned",
                "pinned_count": len(self._pinned_cursors),
                "max_pinned_cursors": self._max_pinned_cursors,
            }

    def unpin_cursor(self, cursor: SceneCursor | Mapping[str, Any]) -> dict[str, Any]:
        """Release a pinned milestone cursor so bounded eviction can reclaim it if needed."""
        q_cur = self._parse_cursor(cursor)
        with self._lock:
            head = self._store.snapshot()
            key = (int(q_cur.epoch), int(q_cur.revision))
            entry = self._pinned_cursors.pop(key, None)
            if entry is not None:
                if entry.get("clearance_version") is not None:
                    self._clearance_field.unpin_version(int(entry["clearance_version"]))
                self._store.unpin_snapshot(q_cur)
                self._evict_rgbd_views_locked()
            return {
                "unpinned": entry is not None,
                "cursor": self._cursor_dict(q_cur),
                "head_cursor": self._cursor_dict(head.cursor),
                "pinned_count": len(self._pinned_cursors),
                "max_pinned_cursors": self._max_pinned_cursors,
            }

    def pinned_cursors(self) -> list[dict[str, Any]]:
        """List currently pinned milestone cursors in the active scene epoch."""
        with self._lock:
            return [
                {
                    "cursor": self._cursor_dict(entry["cursor"]),
                    "label": entry["label"],
                }
                for _, entry in sorted(self._pinned_cursors.items())
            ]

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

    def rgbd_retention_stats(self) -> dict[str, Any]:
        """Return live RGB-D history retention budget, sharing, time-window, and eviction metrics."""
        with self._lock:
            obs_times = [m[0] for m in self._rgbd_meta_by_cursor.values()]
            window_span = (max(obs_times) - min(obs_times)) if len(obs_times) >= 2 else 0
            return {
                "retained_revisions": len(self._rgbd_views_by_cursor),
                "max_retained_revisions": int(self._max_retained_rgbd_revisions),
                "pinned_revisions": len(self._pinned_cursors),
                "max_pinned_cursors": int(self._max_pinned_cursors),
                "unique_buffers": len(self._rgbd_buf_pool),
                "retained_bytes": int(self._retained_rgbd_bytes),
                "max_retained_bytes": int(self._max_retained_rgbd_bytes),
                "retained_window_ns": int(window_span),
                "max_retained_window_ns": self._max_retained_rgbd_window_ns,
                "evicted_revisions": int(self._rgbd_evicted_revisions),
                "evicted_for_count": int(self._rgbd_evicted_for_count),
                "evicted_for_bytes": int(self._rgbd_evicted_for_bytes),
                "evicted_for_window": int(self._rgbd_evicted_for_window),
                "shared_observation_hits": int(self._rgbd_shared_hits),
                "total_stored_observations": int(self._rgbd_total_stored_obs),
            }

    def clearance_field_cache_stats(self) -> dict[str, Any]:
        """Return clearance-field selective invalidation, cache reuse, and snapshot retention metrics."""
        return self._clearance_field.cache_stats()

    def concurrency_stats(self) -> dict[str, int]:
        """Return multi-producer commit, rebase, conflict, and stale-drop counters."""
        with self._lock:
            return dict(self._concurrency_counters)

    @staticmethod
    def _obs_to_ray_view(cam_id: str, view: Any) -> CalibratedDepthRayView:
        rot = _ScipyRotation.from_quat(
            [
                float(view.camera_quaternion_wxyz[1]),
                float(view.camera_quaternion_wxyz[2]),
                float(view.camera_quaternion_wxyz[3]),
                float(view.camera_quaternion_wxyz[0]),
            ]
        ).as_matrix()
        if str(getattr(view, "camera_convention", "opencv")).lower() == "opengl":
            rot = rot @ np.diag([1.0, -1.0, -1.0])
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = rot
        T_wc[:3, 3] = np.asarray(view.camera_position_m, dtype=np.float64).reshape(3)
        eff_mask = view.valid_mask
        excl_mask = getattr(view, "exclude_mask", None)
        if excl_mask is not None:
            excl_bool = np.asarray(excl_mask, dtype=bool)
            eff_mask = (~excl_bool) if eff_mask is None else (np.asarray(eff_mask, dtype=bool) & (~excl_bool))
        return CalibratedDepthRayView(
            camera_id=str(cam_id),
            depth_m=np.asarray(view.depth_m, dtype=np.float64),
            intrinsics_3x3=np.asarray(view.intrinsics_matrix, dtype=np.float64).reshape(3, 3),
            world_from_camera_4x4=T_wc,
            min_depth_m=float(getattr(view, "min_depth_m", 0.04)),
            max_depth_m=float(getattr(view, "max_depth_m", 5.0)),
            valid_mask=eff_mask,
        )

    def _get_retained_record_for_snapshot_locked(self, snap: SpatialSnapshot) -> dict[str, Any] | None:
        head = self._store.snapshot()
        if snap.cursor.scene_id != head.cursor.scene_id or snap.cursor.epoch != head.cursor.epoch:
            return None
        if not snap.semantic_views:
            return None
        ep = int(snap.cursor.epoch)
        rev = int(snap.cursor.revision)
        candidates = sorted(
            (cap_rev for (c_ep, cap_rev) in self._rgbd_views_by_cursor.keys() if c_ep == ep and cap_rev <= rev),
            reverse=True,
        )
        if not candidates:
            return self._store.lookup_view_record_for_snapshot(snap)

        def _assemble_single(cap_rev: int) -> dict[str, Any] | None:
            key = (ep, cap_rev)
            views = self._rgbd_views_by_cursor.get(key)
            if not views:
                return None
            if not all(
                cid in views and getattr(views[cid], "observation_id", None) == sem.observation_id
                for cid, sem in snap.semantic_views.items()
            ):
                return None
            meta = self._rgbd_record_meta_by_cursor.get(key, {})
            vbufs = dict(meta.get("verified_depth", {}))
            depth_mm_map = {cid: vbuf.pixels for cid, vbuf in vbufs.items()}
            for cid, v in views.items():
                if cid not in depth_mm_map:
                    depth_mm_map[cid] = v.depth_mm
            return {
                "views": dict(views),
                "depth_mm": depth_mm_map,
                "verified_depth": vbufs,
                "publication_ns": dict(meta.get("publication_ns", {})),
                "supporting": dict(meta.get("supporting", {})),
                "reference_poses_xyz_m": dict(meta.get("reference_poses_xyz_m", {})),
                "updated_cameras": tuple(meta.get("updated_cameras", tuple(views.keys()))),
                "camera_stations": dict(meta.get("camera_stations", {})),
                "evidence_source": meta.get("evidence_source"),
            }

        fast = _assemble_single(candidates[0])
        if fast is not None:
            return fast

        merged_views: dict[str, Any] = {}
        merged_dmm: dict[str, Any] = {}
        merged_vbuf: dict[str, Any] = {}
        merged_pub: dict[str, int] = {}
        merged_supp: dict[str, Any] = {}
        merged_refs: dict[str, Any] = {}
        merged_cam_st: dict[str, Any] = {}
        merged_ev_src: str | None = None
        newest_meta = self._rgbd_record_meta_by_cursor.get((ep, candidates[0]), {})
        updated_cams = tuple(newest_meta.get("updated_cameras", ()))
        for cap_rev in candidates:
            key = (ep, cap_rev)
            e_views = self._rgbd_views_by_cursor.get(key, {})
            e_meta = self._rgbd_record_meta_by_cursor.get(key, {})
            if not merged_refs and e_meta.get("reference_poses_xyz_m"):
                merged_refs = dict(e_meta["reference_poses_xyz_m"])
            for cid, sem in snap.semantic_views.items():
                if cid in merged_views:
                    continue
                v = e_views.get(cid)
                if v is not None and getattr(v, "observation_id", None) == sem.observation_id:
                    merged_views[cid] = v
                    if merged_ev_src is None and e_meta.get("evidence_source") is not None:
                        merged_ev_src = str(e_meta["evidence_source"])
                    vbuf = e_meta.get("verified_depth", {}).get(cid)
                    if vbuf is not None:
                        merged_vbuf[cid] = vbuf
                        merged_dmm[cid] = vbuf.pixels
                    else:
                        merged_dmm[cid] = v.depth_mm
                    if cid in e_meta.get("publication_ns", {}):
                        merged_pub[cid] = e_meta["publication_ns"][cid]
                    if cid in e_meta.get("supporting", {}):
                        merged_supp[cid] = e_meta["supporting"][cid]
                    if cid in e_meta.get("camera_stations", {}):
                        merged_cam_st[cid] = e_meta["camera_stations"][cid]
            if len(merged_views) == len(snap.semantic_views):
                break
        if not merged_views:
            return self._store.lookup_view_record_for_snapshot(snap)
        return {
            "views": merged_views,
            "depth_mm": merged_dmm,
            "verified_depth": merged_vbuf,
            "publication_ns": merged_pub,
            "supporting": merged_supp,
            "reference_poses_xyz_m": merged_refs,
            "updated_cameras": updated_cams or tuple(merged_views.keys()),
            "camera_stations": merged_cam_st,
            "evidence_source": merged_ev_src,
        }

    def get_retained_record_for_snapshot(self, snap: SpatialSnapshot) -> dict[str, Any] | None:
        """Return retained calibrated RGB-D views and pinned ``VerifiedDepthBuffer``s for ``snap``."""
        with self._lock:
            return self._get_retained_record_for_snapshot_locked(snap)

    def register_external_rgbd_views(
        self,
        cursor: SceneCursor,
        views: Mapping[str, Any],
        *,
        verified_depth: Mapping[str, VerifiedDepthBuffer],
        publication_ns: Mapping[str, int],
        supporting: Mapping[str, Any],
        reference_poses_xyz_m: Mapping[str, Any] | None = None,
        updated_cameras: Sequence[str] = (),
        camera_stations: Mapping[str, Any] | None = None,
        observation_ns: int | None = None,
        evidence_source: str | None = None,
    ) -> None:
        """Register calibrated RGB-D views committed through a shared ``SpatialRelationEvaluator`` into the single pool."""
        # Precompute coarse content signatures outside `_lock` so both write paths share the exact same byte-budgeted pool.
        prepped: list[dict[str, Any]] = []
        for cid, v in views.items():
            rgb_u8 = np.asarray(v.rgb, dtype=np.uint8)
            depth_f32 = np.asarray(v.depth_m, dtype=np.float32)
            vm_b = np.asarray(v.valid_mask, dtype=np.bool_) if getattr(v, "valid_mask", None) is not None else None
            em_b = np.asarray(v.exclude_mask, dtype=np.bool_) if getattr(v, "exclude_mask", None) is not None else None
            sig = _rgbd_buffer_sample_sig(rgb_u8, depth_f32, vm_b, em_b)
            vbuf_in = verified_depth.get(cid)
            prepped.append(
                {
                    "cid": str(cid),
                    "view": v,
                    "rgb_u8": rgb_u8,
                    "depth_f32": depth_f32,
                    "vm_b": vm_b,
                    "em_b": em_b,
                    "sig": sig,
                    "mm_bytes": getattr(vbuf_in, "_data", None) if vbuf_in is not None else None,
                    "mm_sha": getattr(vbuf_in, "depth_mm_sha256", None) if vbuf_in is not None else None,
                }
            )

        with self._lock:
            head = self._store.snapshot()
            if cursor.scene_id != head.cursor.scene_id or cursor.epoch != head.cursor.epoch:
                return
            obs_ns_val = int(observation_ns) if observation_ns is not None else int(self._last_obs_ns)
            pooled_views: dict[str, Any] = {}
            pooled_buf_ids: dict[str, int] = {}
            pooled_vbufs: dict[str, VerifiedDepthBuffer] = {}
            for item in prepped:
                cid = item["cid"]
                v = item["view"]
                obs_obj, bid, vbuf = self._dedup_pin_rgbd_view_locked(
                    camera_id=cid,
                    observation_id=str(v.observation_id),
                    rgb_u8=item["rgb_u8"],
                    depth_f32=item["depth_f32"],
                    intrinsics_3x3=np.asarray(v.intrinsics_matrix, dtype=np.float64),
                    camera_position_m=tuple(float(x) for x in v.camera_position_m[:3]),
                    camera_quaternion_wxyz=tuple(float(x) for x in v.camera_quaternion_wxyz[:4]),
                    sensor_clock_id=str(v.sensor_clock_id),
                    observation_ns=int(v.observation_ns),
                    valid_mask=item["vm_b"],
                    exclude_mask=item["em_b"],
                    camera_role=str(getattr(v, "camera_role", "fixed_world")),
                    camera_convention=str(getattr(v, "camera_convention", "opencv")),
                    min_depth_m=float(getattr(v, "min_depth_m", 0.04)),
                    max_depth_m=float(getattr(v, "max_depth_m", 2.60)),
                    precomputed_sig=item["sig"],
                    precomputed_depth_mm_bytes=item["mm_bytes"],
                    precomputed_depth_mm_sha256=item["mm_sha"],
                )
                pooled_views[cid] = obs_obj
                pooled_buf_ids[cid] = bid
                pooled_vbufs[cid] = vbuf
            record_meta = {
                "verified_depth": pooled_vbufs,
                "publication_ns": dict(publication_ns),
                "supporting": dict(supporting),
                "reference_poses_xyz_m": dict(reference_poses_xyz_m or {}),
                "updated_cameras": tuple(updated_cameras) if updated_cameras else tuple(pooled_views.keys()),
                "camera_stations": dict(camera_stations or {}),
                "evidence_source": str(evidence_source) if evidence_source is not None else None,
            }
            self._store_rgbd_views_locked(
                cursor,
                pooled_views,
                observation_ns=obs_ns_val,
                buf_ids=pooled_buf_ids,
                record_meta=record_meta,
            )
            self._last_camera_views = dict(pooled_views)
            self._last_ray_views = [self._obs_to_ray_view(cid, v) for cid, v in pooled_views.items()]
            self._last_volumetric_views = self._to_volumetric_views(pooled_views) or []

    def _ray_views_for_snapshot_locked(self, snap: SpatialSnapshot) -> list[CalibratedDepthRayView] | None:
        head = self._store.snapshot()
        if snap.cursor == head.cursor and self._last_ray_views:
            return list(self._last_ray_views)
        if not snap.semantic_views:
            return []
        rec = self._get_retained_record_for_snapshot_locked(snap)
        if rec is None or not rec.get("views"):
            return None
        return [self._obs_to_ray_view(cid, v) for cid, v in rec["views"].items()]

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

    def resolve_clearance_field_for_cursor(
        self,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> tuple[VolumetricClearanceField | None, int | None]:
        """Return ``(clearance_field, version)`` for ``cursor`` if enabled and retained, else ``(None, None)``."""
        with self._lock:
            head = self._store.snapshot()
            if cursor is not None:
                q_cur = (
                    cursor
                    if isinstance(cursor, SceneCursor)
                    else SceneCursor(str(cursor["scene_id"]), int(cursor["epoch"]), int(cursor["revision"]))
                )
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    return (None, None)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    return (None, None)
            else:
                snap = head
            if snap.clearance_field_ref is not None:
                ver = int(snap.clearance_field_ref.owner_version)
                if self._clearance_field.has_version(ver):
                    return (self._clearance_field, ver)
                return (None, None)
            return (None, None)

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

    @staticmethod
    def _transform_fixture_baselines_se3(
        rev_map: Mapping[str, Any],
        pri_map: Mapping[str, Any],
        T_new_from_old: np.ndarray,
        new_epoch: int,
        *,
        vo_aligned: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Rigidly transform registered revolute & prismatic fixture baselines into ``new_epoch`` via SE(3)."""
        T = np.asarray(T_new_from_old, dtype=np.float64).reshape(4, 4)
        R = T[:3, :3]
        t = T[:3, 3]
        new_rev: dict[str, Any] = {}
        for fid, entry in rev_map.items():
            if len(entry) >= 8 and isinstance(entry[7], Mapping):
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy, base_plane_ang, old_meta = entry[:8]
                meta = dict(old_meta)
            elif len(entry) >= 7:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy, base_plane_ang = entry[:7]
                meta = {}
            elif len(entry) == 6:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy = entry
                base_plane_ang = None
                meta = {}
            else:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state = entry[:5]
                door_front_xy = None
                base_plane_ang = None
                meta = {}

            h_new = R @ np.asarray(hinge_xyz, dtype=np.float64).reshape(3) + t
            p_new = R @ np.asarray(base_panel_xyz, dtype=np.float64).reshape(3) + t
            df_new: tuple[float, float] | None = None
            closed_norm_3d: tuple[float, float, float] | None = None
            if door_front_xy is not None:
                v_df = R @ np.array([float(door_front_xy[0]), float(door_front_xy[1]), 0.0], dtype=np.float64)
                n3 = float(np.linalg.norm(v_df))
                if n3 > 1e-6:
                    v_df_u = v_df / n3
                    closed_norm_3d = (round(float(v_df_u[0]), 6), round(float(v_df_u[1]), 6), round(float(v_df_u[2]), 6))
                n2 = float(math.hypot(float(v_df[0]), float(v_df[1])))
                if n2 > 1e-6:
                    df_new = (float(v_df[0] / n2), float(v_df[1] / n2))
            ang_new: float | None = None
            if base_plane_ang is not None:
                v_tan = R @ np.array([math.cos(float(base_plane_ang)), math.sin(float(base_plane_ang)), 0.0], dtype=np.float64)
                if math.hypot(float(v_tan[0]), float(v_tan[1])) > 1e-6:
                    ang_new = float(math.atan2(float(v_tan[1]), float(v_tan[0])))
            old_axis_3d = meta.get("hinge_axis_xyz")
            if old_axis_3d is None:
                old_axis_3d = (0.0, 0.0, 1.0) if hinge_axis == "z" else (1.0, 0.0, 0.0)
            ax_new = R @ np.asarray(old_axis_3d, dtype=np.float64).reshape(3)
            ax_n = float(np.linalg.norm(ax_new))
            if ax_n > 1e-6:
                ax_new = ax_new / ax_n
            meta.update(
                {
                    "status": "active",
                    "vo_transformed": bool(vo_aligned),
                    "transformed_from_epoch": int(old_ep),
                    "hinge_axis_xyz": (round(float(ax_new[0]), 6), round(float(ax_new[1]), 6), round(float(ax_new[2]), 6)),
                    "closed_panel_normal_xyz": closed_norm_3d,
                }
            )
            new_rev[str(fid)] = (
                (float(h_new[0]), float(h_new[1]), float(h_new[2])),
                (float(p_new[0]), float(p_new[1]), float(p_new[2])),
                str(hinge_axis),
                int(new_epoch),
                str(baseline_state),
                df_new,
                ang_new,
                meta,
            )

        new_pri: dict[str, Any] = {}
        for fid, entry in pri_map.items():
            if len(entry) >= 5 and isinstance(entry[4], Mapping):
                face_xyz, n_unit, old_ep, baseline_state, old_meta = entry[:5]
                pmeta = dict(old_meta)
            else:
                face_xyz, n_unit, old_ep, baseline_state = entry[:4]
                pmeta = {}
            f_new = R @ np.asarray(face_xyz, dtype=np.float64).reshape(3) + t
            n_rot = R @ np.array([float(n_unit[0]), float(n_unit[1]), 0.0], dtype=np.float64)
            n_len = float(math.hypot(float(n_rot[0]), float(n_rot[1])))
            n_new = (float(n_rot[0] / n_len), float(n_rot[1] / n_len)) if n_len > 1e-6 else (float(n_unit[0]), float(n_unit[1]))
            pmeta.update({"status": "active", "vo_transformed": bool(vo_aligned), "transformed_from_epoch": int(old_ep)})
            new_pri[str(fid)] = (
                (float(f_new[0]), float(f_new[1]), float(f_new[2])),
                n_new,
                int(new_epoch),
                str(baseline_state),
                pmeta,
            )
        return new_rev, new_pri

    @staticmethod
    def _mark_fixture_baselines_vo_abstained(
        rev_map: Mapping[str, Any],
        pri_map: Mapping[str, Any],
        new_epoch: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Preserve registered fixtures across an unaligned epoch reset with explicit ``epoch_reset_vo_abstained`` status."""
        new_rev: dict[str, Any] = {}
        for fid, entry in rev_map.items():
            if len(entry) >= 8 and isinstance(entry[7], Mapping):
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy, base_plane_ang, old_meta = entry[:8]
                meta = dict(old_meta)
            elif len(entry) >= 7:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy, base_plane_ang = entry[:7]
                meta = {}
            elif len(entry) == 6:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy = entry
                base_plane_ang = None
                meta = {}
            else:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state = entry[:5]
                door_front_xy = None
                base_plane_ang = None
                meta = {}
            meta.update(
                {
                    "status": "epoch_reset_vo_abstained",
                    "vo_transformed": False,
                    "prior_epoch": int(old_ep),
                    "pending_epoch": int(new_epoch),
                }
            )
            new_rev[str(fid)] = (
                hinge_xyz,
                base_panel_xyz,
                str(hinge_axis),
                int(old_ep),
                str(baseline_state),
                door_front_xy,
                base_plane_ang,
                meta,
            )

        new_pri: dict[str, Any] = {}
        for fid, entry in pri_map.items():
            if len(entry) >= 5 and isinstance(entry[4], Mapping):
                face_xyz, n_unit, old_ep, baseline_state, old_meta = entry[:5]
                pmeta = dict(old_meta)
            else:
                face_xyz, n_unit, old_ep, baseline_state = entry[:4]
                pmeta = {}
            pmeta.update(
                {
                    "status": "epoch_reset_vo_abstained",
                    "vo_transformed": False,
                    "prior_epoch": int(old_ep),
                    "pending_epoch": int(new_epoch),
                }
            )
            new_pri[str(fid)] = (face_xyz, n_unit, int(old_ep), str(baseline_state), pmeta)
        return new_rev, new_pri

    def reset(
        self,
        *,
        reason: str = "explicit_reset",
        epoch_transform_4x4: Any | None = None,
        preserve_fixtures: bool | None = None,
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
            old_epoch = int(old_head.cursor.epoch)
            old_rev = dict(self._store._aux_revolute_baselines)
            old_pri = dict(self._store._aux_prismatic_baselines)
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

            snap = self._store.reset(old_head.cursor)
            new_epoch = int(snap.cursor.epoch)
            self._planar.reset(reason=reason)
            self._clearance_field.reset()
            self._tracker_4d.reset()
            self._vo_adapter.reset()
            self._last_support_plane_z_m = 0.0
            self._geom_epoch += 1
            self._geom_version = 0
            self._next_entity_seq = 0
            self._pinned_assessments.clear()
            self._published_entity_xyz.clear()
            self._entity_measured_primitives.clear()
            self._clear_observation_metadata()
            self._last_vo_epoch_bridge = None

            fixture_bridge_status = "cleared"
            preserved_fixture_ids: list[str] = []
            if keep_fixtures and (old_rev or old_pri):
                self._prev_epoch_vo_ref_views = old_vo_views
                self._prev_epoch_vo_dyn = old_dyn
                if epoch_transform_4x4 is not None:
                    T_exp = _normalize_se3(epoch_transform_4x4)
                    t_rev, t_pri = self._transform_fixture_baselines_se3(
                        old_rev, old_pri, T_exp, new_epoch, vo_aligned=True
                    )
                    self._store._aux_revolute_baselines.update(t_rev)
                    self._store._aux_prismatic_baselines.update(t_pri)
                    fixture_bridge_status = "transformed_explicit_se3"
                    preserved_fixture_ids = sorted(set(t_rev.keys()) | set(t_pri.keys()))
                elif bridge_matches and bridge is not None and bool(bridge.get("admitted")) and bridge.get("T_new_from_old") is not None:
                    t_rev, t_pri = self._transform_fixture_baselines_se3(
                        old_rev, old_pri, bridge["T_new_from_old"], new_epoch, vo_aligned=True
                    )
                    self._store._aux_revolute_baselines.update(t_rev)
                    self._store._aux_prismatic_baselines.update(t_pri)
                    self._epoch_fixture_snapshots[new_epoch] = {
                        "old_rev": old_rev,
                        "old_pri": old_pri,
                        "vo_camera_id": bridge.get("camera_id"),
                        "T_old_from_cam": bridge.get("T_old_from_cam"),
                        "T_in_vo": bridge.get("T_in"),
                        "vo_abstained": False,
                        "refined": False,
                    }
                    fixture_bridge_status = "transformed_vo_admitted"
                    preserved_fixture_ids = sorted(set(t_rev.keys()) | set(t_pri.keys()))
                else:
                    a_rev, a_pri = self._mark_fixture_baselines_vo_abstained(old_rev, old_pri, new_epoch)
                    self._store._aux_revolute_baselines.update(a_rev)
                    self._store._aux_prismatic_baselines.update(a_pri)
                    self._epoch_fixture_snapshots[new_epoch] = {
                        "old_rev": old_rev,
                        "old_pri": old_pri,
                        "vo_abstained": True,
                        "refined": False,
                    }
                    fixture_bridge_status = "epoch_reset_vo_abstained"
                    preserved_fixture_ids = sorted(set(a_rev.keys()) | set(a_pri.keys()))
            else:
                self._prev_epoch_vo_ref_views = []
                self._prev_epoch_vo_dyn = {}
                self._epoch_fixture_snapshots.clear()

            return {
                "status": "reset",
                "reason": reason,
                "cursor": self._cursor_dict(snap.cursor),
                "preserved_fixtures": preserved_fixture_ids,
                "fixture_bridge_status": fixture_bridge_status,
            }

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
    ) -> dict[str, Any]:
        """Ingest one calibrated multi-camera RGB-D bundle and atomically commit one ``revision + 1``."""
        t0 = time.monotonic()
        t_ingest_perf0 = time.perf_counter()
        if not frames:
            raise ValueError("At least one calibrated RGB-D frame is required")

        frames = [_coerce_rectified_frame(fr) for fr in frames]
        norm_robot_capsules = normalize_world_capsules(robot_link_capsules_world)

        if len({frame.camera_id for frame in frames}) != len(frames):
            raise ValueError("Each RGB-D frame in a bundle must have a distinct camera ID")

        safe_obs_ns = int(observation_ns)
        if safe_obs_ns < 0:
            raise ValueError("RGB-D observation predates the last committed time on its clock")

        # Pillar 4: Schur-observability-gated RGB-D VO alignment for any non-calibrated frame!
        # Runs under `_vo_lock` WITHOUT holding `_lock`, and has zero VO overhead when all frames are calibrated.
        vo_alignments_commit: dict[str, VOFrameAlignment] | None = None
        if any(getattr(fr, "pose_source", "calibrated_known") != "calibrated_known" for fr in frames):
            with self._lock:
                snap_vo = self._store.snapshot()
                self._require_cursor(snap_vo, expected_cursor)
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

        ingest_epoch = self._store.snapshot().cursor.epoch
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
        pts_r = np.round(pts, 4)
        rgb_r = np.round(surfel_rgb_arr, 3)
        surfels_out = [
            [x, y, z, r, g, b, count]
            for (x, y, z), (r, g, b), count in zip(pts_r.tolist(), rgb_r.tolist(), cam_counts.tolist())
        ]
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
                if prev_map_ns is not None and safe_obs_ns < prev_map_ns:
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
                for rec_id, rec_obj in self._store._aux_receptacles.items():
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
                for reg_id, reg_obj in self._store._aux_regions.items():
                    if reg_id not in self._store._aux_receptacles:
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
            prior_gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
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
                    )
                    volumetric_graph_ms = (time.perf_counter() - t_vg0) * 1000.0
                    vol_states = vol_res.entity_states_3d
                    vol_edges = vol_res.relation_edges
                    vol_metrics = {"mode": vol_res.mode, "latency_ms": round(vol_res.latency_ms, 4), **dict(vol_res.metrics)}
                    new_support_z = float(vol_res.support_plane_z_m)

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
                                for teid, tst in track_step_res["states_3d"].items():
                                    if teid in merged_st:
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
            from evidencescene.spatial_relations import SupportingObservation, depth_m_to_uint16_mm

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
                    )
                    if hit_mm is not None:
                        pf["depth_mm_bytes"], pf["depth_mm_sha256"] = hit_mm
                    else:
                        pf["depth_mm_bytes"] = None
                        pf["depth_mm_sha256"] = None

            sem_obs_list: list[SemanticObservation] = []
            for pf in prepared_frames:
                if pf["depth_mm_bytes"] is None or pf["depth_mm_sha256"] is None:
                    mm_bytes = depth_m_to_uint16_mm(pf["depth_f32"]).tobytes()
                    mm_sha = hashlib.sha256(mm_bytes).hexdigest()
                    pf["depth_mm_bytes"] = mm_bytes
                    pf["depth_mm_sha256"] = mm_sha
                K_mat = pf["K"]
                cal_payload = np.concatenate(
                    [
                        K_mat.ravel(),
                        np.asarray(pf["pos"], dtype=np.float64),
                        np.asarray(pf["quat_wxyz"], dtype=np.float64),
                    ]
                )
                cal_id = hashlib.sha256(cal_payload.tobytes()).hexdigest()
                pf["cal_id"] = cal_id
                h_fr, w_fr = pf["depth_f32"].shape[:2]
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

                # Reconcile VO-bridged fixture baselines against actual first-frame extrinsics in a new epoch (es-pnh)
                ep_snap_info = self._epoch_fixture_snapshots.get(int(cur_head.cursor.epoch))
                if ep_snap_info is not None and not ep_snap_info.get("refined"):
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
                                t_rev_e, t_pri_e = self._transform_fixture_baselines_se3(
                                    ep_snap_info["old_rev"],
                                    ep_snap_info["old_pri"],
                                    T_exact,
                                    int(cur_head.cursor.epoch),
                                    vo_aligned=True,
                                )
                                self._store._aux_revolute_baselines.update(t_rev_e)
                                self._store._aux_prismatic_baselines.update(t_pri_e)
                    ep_snap_info["refined"] = True
                if self._prev_epoch_vo_ref_views:
                    self._prev_epoch_vo_ref_views = []
                    self._prev_epoch_vo_dyn = {}

                # Prepare optional atomic 4D tracking updates for the exact same commit revision!
                tracks_commit: dict[str, Any] | None = None
                lc_commit: dict[str, EntityLifecycleRecord] | None = None
                commit_cause = "observation"
                if track_step_res is not None:
                    if track_step_res["events"]:
                        commit_cause = "physical_motion"
                    tracks_commit = dict(track_step_res["tracks"]) if track_step_res["tracks"] else None
                    if rebased and tracks_commit and track_prov_next_cur is not None:
                        from dataclasses import replace as _dc_replace

                        for eid, tr in list(tracks_commit.items()):
                            if isinstance(tr, EntityTrack4D) and tr.samples and int(tr.samples[-1].revision) == int(track_prov_next_cur.revision):
                                new_samples = (*tr.samples[:-1], _dc_replace(tr.samples[-1], revision=int(final_next_cur.revision)))
                                tracks_commit[eid] = _dc_replace(tr, samples=new_samples)
                    eff_st_commit = norm_station if norm_station is not _UNSET else cur_head.station_xyyaw
                    lc_map: dict[str, EntityLifecycleRecord] = {}
                    for eid, upd in track_step_res["lifecycle_updates"].items():
                        prev_lc = cur_head.entity_lifecycles.get(eid)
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

                snap = self._store.commit_bundle(
                    cur_head.cursor,
                    surfaces=surface_items,
                    poses=pose_items,
                    unavailable_poses=unavailable_items,
                    semantic_views=sem_obs_list,
                    entity_lifecycles=lc_commit,
                    entity_states_3d=vol_states,
                    replace_entity_states_3d=vol_enabled,
                    relation_edges=vol_edges,
                    entity_tracks_4d=tracks_commit,
                    clearance_field_ref=clearance_ref,
                    vo_alignments=vo_alignments_commit,
                    station_xyyaw=norm_station,
                    cause=commit_cause,
                )
                if self._store.baseline_cursor() is None:
                    self._store.set_baseline_cursor(snap.cursor)
                pub_ns = int(snap.published_monotonic_ns)
                cal_views_bundle: dict[str, Any] = {}
                buf_ids_bundle: dict[str, int] = {}
                vbufs_bundle: dict[str, VerifiedDepthBuffer] = {}
                pub_ns_bundle: dict[str, int] = {}
                supporting_bundle: dict[str, SupportingObservation] = {}
                cam_stations_bundle: dict[str, Any] = {}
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

                self._ingest_seq = next_ingest_seq
                self._geom_version = geom_version_cursor
                self._last_clock_id = eff_clock_id
                self._last_mapping_obs_ns_by_clock[eff_clock_id] = safe_obs_ns
                if track_step_res is not None:
                    self._last_track_obs_ns_by_clock[eff_clock_id] = safe_obs_ns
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
                self._last_obs_ns = max(self._last_obs_ns, safe_obs_ns) if eff_clock_id == self._last_clock_id else safe_obs_ns
                self._evidence_source = str(evidence_source)
                self._last_ray_views = ray_views_bundle
                if new_support_z is not None:
                    self._last_support_plane_z_m = new_support_z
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
                self._last_robot_link_capsules_world = norm_robot_capsules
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
                self._last_surfels = surfels_out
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
            # Serialize JSON snapshot OUTSIDE `_lock` so concurrent `track_step` & readers never wait!
            out_dict = self._serialize_snapshot_with_meta(snap, ser_meta)
            out_dict["support_plane_z_m"] = float(self._last_support_plane_z_m)
            out_dict["reference_poses_xyz_m"] = {k: list(v) for k, v in ref_poses_xyz.items()}
            if vol_metrics is not None:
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
        return self._serialize_snapshot_with_meta(
            snap,
            (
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
            ),
        )

    def _serialize_snapshot_with_meta(
        self,
        snap: SpatialSnapshot,
        meta: tuple[Any, ...],
    ) -> dict[str, Any]:
        (
            primitives_map,
            ev_source,
            clock_id_val,
            last_obs_ns_val,
            cams_used,
            cams_meta,
            rig_obs,
            tot_surf,
            corr_surf,
            wall_ms_val,
        ) = meta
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
                "measured_primitive": deepcopy(primitives_map.get(eid)),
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
        obs_ns = max((int(p.observation_ns) for p in snap.entity_poses.values()), default=last_obs_ns_val)
        return {
            "schema_version": int(snap.schema_version),
            "perception_owner": "evidencescene",
            "engine": "evidencescene.v4.SpatialStateRuntime",
            "evidence_source": ev_source,
            "cursor": self._cursor_dict(snap.cursor),
            "frame_id": str(snap.frame_id),
            "clock_id": clock_id_val,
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
            "cameras_used": list(cams_used),
            "cameras": deepcopy(cams_meta),
            "observability": deepcopy(rig_obs),
            "total_surfels": int(tot_surf),
            "corroborated_surfels": int(corr_surf),
            "corroborated_ratio": round(corr_surf / max(1, tot_surf), 3),
            "wall_ms": float(wall_ms_val),
        }

    def snapshot_dict(
        self,
        *,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return canonical Schema v2 SpatialSnapshot JSON (strictly additive superset of v1)."""
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Requested snapshot cursor belongs to a different or reset epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            else:
                snap = head
            meta = (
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
        return self._serialize_snapshot_with_meta(snap, meta)

    def snapshot(self) -> SpatialSnapshot:
        """Read a committed snapshot, including its geometry, directly in process."""
        with self._lock:
            return self._store.snapshot()

    def snapshot_at(self, cursor: SceneCursor | Mapping[str, Any]) -> SpatialSnapshot:
        """Read a retained historical snapshot pinned to ``cursor``, failing closed if evicted."""
        with self._lock:
            head = self._store.snapshot()
            q_cur = self._parse_cursor(cursor)
            if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("Requested snapshot cursor belongs to a different or reset epoch", cursor=head.cursor)
            snap = self._store.snapshot_at(q_cur)
            if snap is None:
                raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            return snap

    def surfels_payload(
        self,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return optional raw corroborated RGB-D surfels pinned to current cursor."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "voxel_size_m": self._voxel_size_m,
                "total_surfels": int(self._last_total_surfels),
                "corroborated_surfels": int(self._last_corroborated),
                "surfels": [row.copy() for row in self._last_surfels],
            }

    def _serialize_change_batch(self, batch: Any, since_cursor: SceneCursor) -> dict[str, Any]:
        snap = batch.snapshot
        dynamic_events: list[dict[str, Any]] = []
        if not batch.resnapshot_required and snap.entity_tracks_4d:
            seen_ids: set[str] = set()
            for track in snap.entity_tracks_4d.values():
                for ev in getattr(track, "recent_events", ()):
                    ev_cur = getattr(ev, "cursor", None)
                    if (
                        ev_cur is not None
                        and ev_cur.scene_id == since_cursor.scene_id
                        and ev_cur.epoch == since_cursor.epoch
                        and ev_cur.revision > since_cursor.revision
                    ):
                        ev_id = str(getattr(ev, "event_id", ""))
                        if ev_id not in seen_ids:
                            seen_ids.add(ev_id)
                            dynamic_events.append(ev.to_dict() if hasattr(ev, "to_dict") else dict(ev))
        return {
            "cursor": self._cursor_dict(snap.cursor),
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
            "dynamic_events": dynamic_events,
        }

    def changes_since(
        self,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        scene_id: str | None = None,
        epoch: int | None = None,
        revision: int | None = None,
    ) -> dict[str, Any]:
        """Query contiguous revision changes or signal `resnapshot_required`."""
        if cursor is not None:
            parsed = self._parse_cursor(cursor)
        elif scene_id is not None and epoch is not None and revision is not None:
            parsed = SceneCursor(str(scene_id), int(epoch), int(revision))
        else:
            raise ValueError("Provide cursor or (scene_id, epoch, revision)")
        batch = self._store.changes_since(parsed)
        return self._serialize_change_batch(batch, parsed)

    def wait_for_changes(
        self,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        scene_id: str | None = None,
        epoch: int | None = None,
        revision: int | None = None,
        timeout: float | None = 5.0,
        stop_event: Any = None,
    ) -> dict[str, Any]:
        """Block up to ``timeout`` seconds for the next committed revision or reset."""
        if cursor is not None:
            parsed = self._parse_cursor(cursor)
        elif scene_id is not None and epoch is not None and revision is not None:
            parsed = SceneCursor(str(scene_id), int(epoch), int(revision))
        else:
            raise ValueError("Provide cursor or (scene_id, epoch, revision)")
        batch = self._store.wait_for_changes(parsed, timeout=timeout, stop_event=stop_event)
        return self._serialize_change_batch(batch, parsed)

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

    @staticmethod
    def _parse_cursor(raw: SceneCursor | Mapping[str, Any]) -> SceneCursor:
        if isinstance(raw, SceneCursor):
            return raw
        return SceneCursor(str(raw["scene_id"]), int(raw["epoch"]), int(raw["revision"]))

    def verify_contact_event(
        self,
        contact: Any,
        *,
        surface_tol_m: float = 0.022,
        free_margin_m: float = 0.028,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read-only cross-modal check of a host contact receipt against current or retained historical 3D evidence."""
        from evidencescene.contact_verification import verify_contact_against_snapshot

        q_cur: SceneCursor | None = None
        if cursor is not None and expected_cursor is not None:
            c1 = self._parse_cursor(cursor)
            c2 = self._parse_cursor(expected_cursor)
            if c1 != c2:
                raise RevisionConflict("Conflicting cursor and expected_cursor supplied", cursor=self._store.snapshot().cursor)
            q_cur = c1
        elif cursor is not None:
            q_cur = self._parse_cursor(cursor)
        elif expected_cursor is not None:
            q_cur = self._parse_cursor(expected_cursor)

        with self._lock:
            head = self._store.snapshot()
            if q_cur is None:
                snap = head
                rec = self._get_retained_record_for_snapshot_locked(head)
                ray_views = self._ray_views_for_snapshot_locked(head)
                if ray_views is None:
                    ray_views = list(self._last_ray_views)
                verify_expected: SceneCursor | None = None
            else:
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict(
                        "Expected cursor belongs to a different or reset scene epoch",
                        cursor=head.cursor,
                    )
                snap = head if q_cur == head.cursor else self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict(
                        f"Requested cursor revision {q_cur.revision} is unavailable or evicted from SceneStore",
                        cursor=head.cursor,
                    )
                rec = self._get_retained_record_for_snapshot_locked(snap)
                ray_views = self._ray_views_for_snapshot_locked(snap)
                if ray_views is None:
                    raise RevisionConflict(
                        f"Retained RGB-D ray views for revision {q_cur.revision} have been evicted",
                        cursor=head.cursor,
                    )
                verify_expected = q_cur
            rec_ev_src = rec.get("evidence_source") if rec is not None else None
            if rec_ev_src is not None:
                ev_src = str(rec_ev_src) if str(rec_ev_src) != "unknown" else None
            elif snap.cursor == head.cursor:
                ev_src = self._evidence_source if self._evidence_source != "unknown" else None
            else:
                ev_src = None
        result = verify_contact_against_snapshot(
            snap,
            contact,
            ray_views=ray_views,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            expected_cursor=verify_expected,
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
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Canonical v4 alias for :meth:`verify_contact_event` (`contact_verification.v1`)."""
        return self.verify_contact_event(
            contact,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            expected_cursor=expected_cursor,
            cursor=cursor,
        )

    def verify_tool_tip_clearance(
        self,
        tool_center_xyz_m: Sequence[float],
        *,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        patch_radius_px: int = 2,
        surface_tol_m: float = 0.030,
        free_gap_threshold_m: float = 0.035,
        occluder_tol_m: float = 0.025,
        min_valid_fraction: float = 0.5,
        prefer_camera_roles: Sequence[str] = ("tool_facing", "wrist"),
        foreground_occupancy_mode: str = "center_median",
        jaw_span_m: float | None = None,
        jaw_axis_world: Sequence[float] | None = None,
        min_foreground_pixels: int = 3,
    ) -> dict[str, Any]:
        """Task-neutral read-only tool-tip local depth-patch clearance check over retained calibrated views.

        Strictly distinguishes ``observed_free``, ``occupied``, ``occluded_unknown``,
        ``marginal_free``, and ``multi_view_conflict``. Supports retained historical cursors.
        """
        q_cur: SceneCursor | None = None
        if cursor is not None and expected_cursor is not None:
            c1 = self._parse_cursor(cursor)
            c2 = self._parse_cursor(expected_cursor)
            if c1 != c2:
                raise RevisionConflict("Conflicting cursor and expected_cursor supplied", cursor=self._store.snapshot().cursor)
            q_cur = c1
        elif cursor is not None:
            q_cur = self._parse_cursor(cursor)
        elif expected_cursor is not None:
            q_cur = self._parse_cursor(expected_cursor)

        with self._lock:
            head = self._store.snapshot()
            ev_src = self._evidence_source
            if q_cur is None:
                snap = head
            else:
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                snap = head if q_cur == head.cursor else self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict(
                        f"Requested cursor revision {q_cur.revision} is unavailable or evicted from SceneStore",
                        cursor=head.cursor,
                    )
            rec = self._get_retained_record_for_snapshot_locked(snap)
            if rec is None or not rec.get("views"):
                if q_cur is not None and snap.semantic_views:
                    raise RevisionConflict(
                        f"Retained RGB-D views for revision {q_cur.revision} have been evicted",
                        cursor=head.cursor,
                    )
                views_map: dict[str, Any] = dict(self._last_camera_views) if snap.cursor == head.cursor else {}
            else:
                views_map = dict(rec["views"])
            snap_cur_dict = self._cursor_dict(snap.cursor)

        allowed = set(camera_ids) if camera_ids is not None else None
        cal_frames = [
            CalibratedRGBDFrame.from_any(v)
            for cid, v in views_map.items()
            if allowed is None or cid in allowed
        ]
        return _assess_tool_tip_depth_clearance_impl(
            tool_center_xyz_m,
            cal_frames,
            cursor=snap_cur_dict,
            patch_radius_px=patch_radius_px,
            surface_tol_m=surface_tol_m,
            free_gap_threshold_m=free_gap_threshold_m,
            occluder_tol_m=occluder_tol_m,
            min_valid_fraction=min_valid_fraction,
            prefer_camera_roles=prefer_camera_roles,
            foreground_occupancy_mode=foreground_occupancy_mode,
            jaw_span_m=jaw_span_m,
            jaw_axis_world=jaw_axis_world,
            min_foreground_pixels=min_foreground_pixels,
            evidence_source=ev_src,
        )

    def verify_lift_evacuation(
        self,
        reference_point_xyz_m: Sequence[float],
        *,
        before_cursor: SceneCursor | Mapping[str, Any],
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        fixed_camera_roles: Sequence[str] = ("fixed", "fixed_world", "head", "overhead", "static", "overview"),
        wrist_camera_id: str | None = None,
        tool_center_after_xyz_m: Sequence[float] | None = None,
        patch_radius_px: int = 2,
        evacuation_threshold_m: float = 0.025,
        stay_tolerance_m: float = 0.018,
        occlusion_threshold_m: float = 0.025,
        min_valid_fraction: float = 0.5,
    ) -> dict[str, Any]:
        """Task-neutral post-lift in-place evacuation check comparing retained ``before_cursor`` vs ``after_cursor``.

        Strictly distinguishes ``observed_free`` (site positively vacated), ``occupied`` (object
        remained in place), ``occluded_unknown`` (arm/gripper occluded site or missing depth), and
        ``multi_view_conflict``. Optional ``wrist_camera_id`` reports near-field wrist occupancy.
        """
        with self._lock:
            head = self._store.snapshot()
            ev_src = self._evidence_source
            b_cur = self._parse_cursor(before_cursor)
            a_cur = self._parse_cursor(after_cursor) if after_cursor is not None else head.cursor
            if b_cur.scene_id != head.cursor.scene_id or b_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("before_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            if a_cur.scene_id != head.cursor.scene_id or a_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("after_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            b_snap = head if b_cur == head.cursor else self._store.snapshot_at(b_cur)
            a_snap = head if a_cur == head.cursor else self._store.snapshot_at(a_cur)
            if b_snap is None or a_snap is None:
                raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            b_rec = self._get_retained_record_for_snapshot_locked(b_snap)
            a_rec = self._get_retained_record_for_snapshot_locked(a_snap)
            b_views = dict(b_rec["views"]) if (b_rec is not None and b_rec.get("views")) else {}
            a_views = dict(a_rec["views"]) if (a_rec is not None and a_rec.get("views")) else {}
            evicted_hint = bool(self._rgbd_evicted_any and (not b_views or not a_views))
            b_cur_dict = self._cursor_dict(b_cur)
            a_cur_dict = self._cursor_dict(a_cur)

        if not b_views or not a_views:
            ref_arr = np.asarray(reference_point_xyz_m, dtype=np.float64).reshape(3)
            return {
                "contract_version": LIFT_EVACUATION_CONTRACT_VERSION,
                "state": "occluded_unknown",
                "before_cursor": b_cur_dict,
                "after_cursor": a_cur_dict,
                "reference_point_xyz_m": [round(float(v), 6) for v in ref_arr.tolist()],
                "evacuated_cameras": [],
                "remained_cameras": [],
                "occluded_cameras": [],
                "cameras": {},
                "wrist_occupancy": None,
                "reason": "evicted_rgbd_views_for_cursor" if evicted_hint else "missing_ingested_rgbd_views_for_cursor",
                "evidence_source": ev_src,
                "hardware_approval": False,
            }

        allowed = set(camera_ids) if camera_ids is not None else None
        b_frames = {
            cid: CalibratedRGBDFrame.from_any(v)
            for cid, v in b_views.items()
            if allowed is None or cid in allowed
        }
        a_frames = {
            cid: CalibratedRGBDFrame.from_any(v)
            for cid, v in a_views.items()
            if allowed is None or cid in allowed or cid == wrist_camera_id
        }
        return _assess_lift_site_evacuation_impl(
            reference_point_xyz_m,
            b_frames,
            a_frames,
            before_cursor=b_cur_dict,
            after_cursor=a_cur_dict,
            fixed_camera_roles=fixed_camera_roles,
            wrist_camera_id=wrist_camera_id,
            tool_center_after_xyz_m=tool_center_after_xyz_m,
            patch_radius_px=patch_radius_px,
            evacuation_threshold_m=evacuation_threshold_m,
            stay_tolerance_m=stay_tolerance_m,
            occlusion_threshold_m=occlusion_threshold_m,
            min_valid_fraction=min_valid_fraction,
            evidence_source=ev_src,
        )

    def create_relation_evaluator(self, **kwargs: Any) -> Any:
        """Create a :class:`SpatialRelationEvaluator` backed by this runtime's authoritative ``SceneStore``."""
        from evidencescene.spatial_relations import SpatialRelationEvaluator

        return SpatialRelationEvaluator(self.scene_id, runtime=self, **kwargs)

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
            self._advance_entity_seq_locked((str(entity_id),))
            return {
                "cursor": self._cursor_dict(new_snap.cursor),
                "lifecycle": record.to_dict(),
            }

    def get_entity_lifecycles(
        self,
        *,
        entity_id: str | None = None,
        states: Sequence[str] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read committed entity lifecycle records directly from the authoritative `SceneStore`."""
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Requested cursor belongs to a different or reset epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            else:
                snap = head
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
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.025,
        occluder_margin_m: float = 0.020,
        patch_radius_px: int = 1,
    ) -> dict[str, Any]:
        """Pure-geometry 2D projection directly over `SceneStore` snapshot (zero rendering, zero sidecar)."""
        from evidencescene.spatial_relations import CalibratedCameraObservation, project_snapshot_entities

        req_cursor = cursor if cursor is not None else expected_cursor
        with self._lock:
            head = self._store.snapshot()
            if req_cursor is None:
                snap = head
            else:
                q_cur = self._parse_cursor(req_cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                snap = head if q_cur == head.cursor else self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            if isinstance(camera_obs_or_id, str):
                rec = self._get_retained_record_for_snapshot_locked(snap)
                if rec is None:
                    if snap.cursor == head.cursor and not snap.semantic_views:
                        views_map = self._last_camera_views
                    else:
                        raise RevisionConflict(
                            f"Retained RGB-D views for cursor revision {snap.cursor.revision} have been evicted",
                            cursor=head.cursor,
                        )
                else:
                    views_map = rec["views"]
                if camera_obs_or_id not in views_map:
                    raise KeyError(f"Unknown calibrated camera_id {camera_obs_or_id!r} in runtime")
                cam_obs = views_map[camera_obs_or_id]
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
            b_ephem = (int(b_cur.epoch), int(b_cur.revision)) in self._ephemeral_cursor_keys or (
                isinstance(before_cursor, Mapping)
                and (
                    str(before_cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
                    or before_cursor.get("pinnable") is False
                )
            )
            a_ephem = (int(a_cur.epoch), int(a_cur.revision)) in self._ephemeral_cursor_keys or (
                isinstance(after_cursor, Mapping)
                and (
                    str(after_cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
                    or after_cursor.get("pinnable") is False
                )
            )
            if b_ephem or a_ephem:
                return {
                    "decision": "unknown",
                    "roi_center_xyz_m": [float(v) for v in np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)],
                    "radius_m": float(radius_m),
                    "before_cursor": self._cursor_dict(b_cur),
                    "after_cursor": self._cursor_dict(a_cur),
                    "before_visibility": "unknown",
                    "after_visibility": "unknown",
                    "reason": "ephemeral_substep_cursor_frames_not_retained",
                    "missing_evidence": ["retained_rgbd_frames_for_cursor"],
                    "metrics": {
                        "ephemeral_cursor_used": True,
                        "before_cursor_ephemeral": bool(b_ephem),
                        "after_cursor_ephemeral": bool(a_ephem),
                    },
                }
            b_views = self._lookup_rgbd_views_locked(b_cur)
            a_views = self._lookup_rgbd_views_locked(a_cur)
            if not b_views or not a_views:
                evicted_hint = bool(self._rgbd_evicted_any and (not b_views or not a_views))
                return {
                    "decision": "unavailable",
                    "roi_center_xyz_m": [float(v) for v in np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)],
                    "radius_m": float(radius_m),
                    "before_cursor": self._cursor_dict(b_cur),
                    "after_cursor": self._cursor_dict(a_cur),
                    "before_visibility": "unknown",
                    "after_visibility": "unknown",
                    "reason": "evicted_rgbd_views_for_cursor" if evicted_hint else "missing_ingested_rgbd_views_for_cursor",
                    "metrics": {"evicted": evicted_hint},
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
                    camera_role=str(getattr(v, "camera_role", "fixed_world")),
                )
            )
        return out

    def get_entity_states(
        self,
        *,
        entity_id: str | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        include_projected_bboxes: bool = True,
    ) -> dict[str, Any]:
        """Read committed 3D volumetric entity states and relation edges from ``SceneStore``."""
        def _ser_state(st_obj: Any) -> Any:
            d = st_obj.to_dict() if hasattr(st_obj, "to_dict") else (dict(st_obj) if isinstance(st_obj, Mapping) else st_obj)
            if isinstance(d, dict) and not include_projected_bboxes:
                d = {k: v for k, v in d.items() if k != "projected_bboxes_by_cam"}
            return d

        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Requested cursor belongs to a different or reset epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            else:
                snap = head
            if entity_id is not None:
                st = snap.entity_states_3d.get(str(entity_id))
                return {
                    "cursor": self._cursor_dict(snap.cursor),
                    "entity_state": _ser_state(st),
                }
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "entity_states_3d": {
                    eid: _ser_state(st)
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
        """Compare two ingest results or scene cursors and return their volumetric changes.

        Enforces calibrated depth-ray occlusion honesty: entities occluded, masked, or
        out-of-FOV at ``after_cursor`` report ``delta_class="occluded_unknown"`` and are
        never misclassified as disappeared.
        """
        b_ephem_hint = isinstance(before_cursor, Mapping) and (
            str(before_cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
            or before_cursor.get("pinnable") is False
        )
        a_ephem_hint = isinstance(after_cursor, Mapping) and (
            str(after_cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
            or after_cursor.get("pinnable") is False
        )
        if isinstance(before_cursor, Mapping):
            before_cursor = before_cursor.get("cursor", before_cursor)
        if isinstance(after_cursor, Mapping):
            after_cursor = after_cursor.get("cursor", after_cursor)
        with self._lock:
            head = self._store.snapshot()
            b_cur = self._parse_cursor(before_cursor)
            a_cur = self._parse_cursor(after_cursor) if after_cursor is not None else head.cursor
            if b_cur.scene_id != head.cursor.scene_id or b_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("before_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            if a_cur.scene_id != head.cursor.scene_id or a_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("after_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            b_ephem = b_ephem_hint or ((int(b_cur.epoch), int(b_cur.revision)) in self._ephemeral_cursor_keys)
            a_ephem = a_ephem_hint or ((int(a_cur.epoch), int(a_cur.revision)) in self._ephemeral_cursor_keys)
            b_snap = self._store.snapshot_at(b_cur)
            a_snap = self._store.snapshot_at(a_cur)
            if b_snap is None or a_snap is None:
                raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            needs_ray_check = any(eid not in a_snap.entity_states_3d for eid in b_snap.entity_states_3d.keys())
            after_views_copy = None
            if needs_ray_check:
                after_views_raw = self._lookup_rgbd_views_locked(a_cur)
                after_views_copy = dict(after_views_raw) if after_views_raw else None

        vol_after_views = self._to_volumetric_views(after_views_copy) if after_views_copy else None
        diff = _compute_scene_delta_impl(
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
        if b_ephem or a_ephem:
            from dataclasses import replace as _dc_replace

            ephem_warns: list[str] = []
            if b_ephem:
                ephem_warns.append("before_cursor_is_ephemeral_substep")
            if a_ephem:
                ephem_warns.append("after_cursor_is_ephemeral_substep")
            diff = _dc_replace(
                diff,
                warnings=tuple(ephem_warns),
                ephemeral_cursor_used=True,
                reason="ephemeral_substep_cursor_warning",
            )
        return diff

    # ------------------------------------------------------------------
    # EvidenceScene v4 Pillars 2 & 3: 3D Swept Clearance Field &
    # Sub-Centimeter Bimodal Foreground / Precision Mating Geometry
    # ------------------------------------------------------------------

    def get_views_metadata(
        self,
        *,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Public read-only view/supporting-observation metadata for ``cursor`` (eliminates private record lookups)."""
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Requested cursor belongs to a different or reset epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            else:
                snap = head
            rec = self._get_retained_record_for_snapshot_locked(snap)
            if snap.semantic_views and rec is None:
                raise RevisionConflict("Retained RGB-D views for requested cursor have been evicted", cursor=head.cursor)
            views = rec.get("views", {}) if rec is not None else {}
            supporting = rec.get("supporting", {}) if rec is not None else {}
            ref_poses = rec.get("reference_poses_xyz_m", {}) if rec is not None else {}
            cam_info = {}
            for cid, v in views.items():
                cam_info[str(cid)] = {
                    "camera_id": str(cid),
                    "observation_id": str(getattr(v, "observation_id", "")),
                    "calibration_id": str(getattr(v, "calibration_id", "")),
                    "camera_convention": str(getattr(v, "camera_convention", "opencv")),
                    "image_height": int(getattr(v, "image_height", 0)),
                    "image_width": int(getattr(v, "image_width", 0)),
                    "sensor_clock_id": str(getattr(v, "sensor_clock_id", "")),
                    "observation_ns": getattr(v, "observation_ns", None),
                }
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "camera_ids": sorted(cam_info.keys()),
                "cameras": cam_info,
                "supporting": {
                    str(cid): (asdict(sup) if hasattr(sup, "__dataclass_fields__") else sup)
                    for cid, sup in supporting.items()
                },
                "reference_poses_xyz_m": {str(k): [float(x) for x in v] for k, v in ref_poses.items()},
                "station_xyyaw": list(snap.station_xyyaw) if snap.station_xyyaw is not None else None,
                "support_plane_z_m": float(self._last_support_plane_z_m),
            }

    def check_swept_clearance(
        self,
        waypoints: Sequence[np.ndarray | Sequence[float]],
        tool_capsule: Capsule3D | Sequence[Capsule3D],
        held_obb: OrientedBox3D | str | None = None,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        step_m: float = 0.010,
        safety_margin_m: float = 0.008,
        exclude_entity_ids: Sequence[str] = (),
        held_entity_ids: Sequence[str] = (),
        held_exclusion_radius_m: float | None = None,
        exclude_initial_held_volume: bool = True,
        exclude_initial_tool_volume: bool = False,
        held_obb_frame: str = "tool",
        auto_exclude_held_lifecycle: bool = True,
        unknown_policy: str = "conservative",
        min_observed_free_ratio: float = 0.85,
        ray_free_margin_m: float = 0.012,
        exclude_support_plane_m: float | None = None,
        support_plane_z_m: float | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
    ) -> SweptCollisionVerdict:
        """Read-only tri-state 3D swept collision & clearance check over fused multi-frame geometry.

        Frame contract:
        - ``tool_capsule`` is always in the **tool-local frame**.
        - ``held_obb`` is interpreted in the **tool-local frame** by default
          (``held_obb_frame="tool"``). Pass ``held_obb_frame="world"`` when supplying a
          world-frame ``ObjectState3D.obb`` so it is rigidly converted to tool-local coordinates
          relative to ``waypoints[0]``.

        Excludes self-voxels belonging to ``held_entity_ids`` (and any entity currently in
        ``state=="held_by_effector"`` when ``auto_exclude_held_lifecycle=True``) plus the
        initial-pose ``held_obb`` at ``waypoints[0]`` so carried objects never self-block at step 0,
        while strictly sweeping ``held_obb`` against ALL external scene obstacles. Setting
        ``exclude_initial_tool_volume=True`` (opt-in, default ``False``) additionally excludes
        static voxels strictly inside ``tool_capsule`` at ``waypoints[0]`` (e.g. unmasked wrist
        camera views of the gripper) without hiding downstream obstacles or unobserved blind pockets.

        Under ``unknown_policy="conservative"`` (default), any unobserved/occluded blind pocket
        along the swept trajectory caps ``safe_travel_distance_m`` and returns ``decision="unknown"``
        with a read-only ``reobservation_hint`` — never silently reporting ``"clear"``.
        """
        def _parse_cur(raw: SceneCursor | Mapping[str, Any]) -> SceneCursor:
            return raw if isinstance(raw, SceneCursor) else SceneCursor(str(raw["scene_id"]), int(raw["epoch"]), int(raw["revision"]))

        target_field_version: int | None = None
        lazy_views: list[CalibratedViewAdapter] | None = None
        ephemeral_views: list[CalibratedViewAdapter] | None = None
        cf_voxel_size_m = float(self._clearance_field.voxel_size_m)
        with self._lock:
            head = self._store.snapshot()
            if expected_cursor is not None:
                self._require_cursor(head, expected_cursor)
                snap = head
            elif cursor is not None:
                q_cur = _parse_cur(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Queried cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                hist_snap = self._store.snapshot_at(q_cur)
                if hist_snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
                snap = hist_snap
            else:
                snap = head

            if snap.clearance_field_ref is not None:
                target_field_version = int(snap.clearance_field_ref.owner_version)
                if not self._clearance_field.has_version(target_field_version):
                    raise RevisionConflict(
                        f"Clearance field version {target_field_version} for cursor revision {snap.cursor.revision} has been evicted",
                        cursor=head.cursor,
                    )
            elif snap.cursor == head.cursor and self._clearance_field.occupied_voxel_count == 0:
                if self._last_volumetric_views or self._last_camera_views:
                    lazy_views = list(self._last_volumetric_views) or self._to_volumetric_views(self._last_camera_views)
            else:
                # Snapshot committed without a clearance field (historical or head after clearance_field=False):
                # NEVER silently fall back to a newer/different revision's clearance field!
                hist_views = self._lookup_rgbd_views_locked(snap.cursor)
                if not hist_views:
                    raise RevisionConflict(
                        "Requested historical cursor has no retained clearance field or RGB-D views",
                        cursor=head.cursor,
                    )
                ephemeral_views = self._to_volumetric_views(hist_views)
                if not ephemeral_views:
                    raise RevisionConflict(
                        "Requested historical cursor has no usable RGB-D depth views for swept clearance",
                        cursor=head.cursor,
                    )
            entity_states = snap.entity_states_3d
            eff_held_ids: list[str] = [str(e) for e in held_entity_ids]
            if auto_exclude_held_lifecycle:
                for eid, lc in snap.entity_lifecycles.items():
                    if lc.state == "held_by_effector" and eid not in eff_held_ids:
                        eff_held_ids.append(eid)
            resolved_held_obb: OrientedBox3D | None = None if isinstance(held_obb, str) else held_obb
            resolved_held_obb_frame = str(held_obb_frame)
            auto_held_obb_entity: str | None = None
            if isinstance(held_obb, str):
                if held_obb.strip().lower() != "auto":
                    raise ValueError(f"Unsupported held_obb string mode {held_obb!r}; expected 'auto', OrientedBox3D, or None")
                for cand_eid in eff_held_ids:
                    lc = snap.entity_lifecycles.get(cand_eid)
                    if lc is None:
                        continue
                    raw_local = (lc.metrics or {}).get("held_obb_tool_local")
                    if isinstance(raw_local, Mapping):
                        c_l = raw_local["center_xyz_m"]
                        e_l = raw_local["extents_xyz_m"]
                        rot_l = raw_local.get("rotation_3x3", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
                        pa_l = raw_local.get("principal_axis_xyz", (0.0, 0.0, 1.0))
                        resolved_held_obb = OrientedBox3D(
                            center_xyz_m=(float(c_l[0]), float(c_l[1]), float(c_l[2])),
                            extents_xyz_m=(float(e_l[0]), float(e_l[1]), float(e_l[2])),
                            rotation_3x3=tuple(tuple(float(v) for v in row) for row in rot_l),
                            principal_axis_xyz=(float(pa_l[0]), float(pa_l[1]), float(pa_l[2])),
                            up_alignment_cos=float(raw_local.get("up_alignment_cos", 1.0)),
                        )
                        resolved_held_obb_frame = "tool"
                        auto_held_obb_entity = cand_eid
                        break
                    st_h = entity_states.get(cand_eid)
                    if st_h is not None and hasattr(st_h, "obb"):
                        resolved_held_obb = st_h.obb
                        resolved_held_obb_frame = "world"
                        auto_held_obb_entity = cand_eid
                        break
            eff_support_z = (
                float(support_plane_z_m)
                if support_plane_z_m is not None
                else float(self._last_support_plane_z_m)
            )
            stored_robot_capsules = self._last_robot_link_capsules_world
            cur = snap.cursor

        query_robot_capsules = normalize_world_capsules(robot_link_capsules_world)
        eff_robot_capsules = query_robot_capsules if robot_link_capsules_world is not None else stored_robot_capsules

        if ephemeral_views is not None:
            ephemeral_cf = VolumetricClearanceField(voxel_size_m=cf_voxel_size_m)
            ep_stride = 1 if max((max(v.depth_m.shape[:2]) for v in ephemeral_views), default=0) <= 160 else 2
            ep_ver = ephemeral_cf.integrate_views(
                ephemeral_views,
                stride=ep_stride,
                carve_free_space=True,
                replace_views=True,
                robot_link_capsules_world=eff_robot_capsules or None,
            )
            verdict = ephemeral_cf.check_swept_clearance(
                waypoints,
                tool_capsule,
                resolved_held_obb,
                cursor=cur,
                field_version=ep_ver,
                step_m=step_m,
                safety_margin_m=safety_margin_m,
                exclude_entity_ids=exclude_entity_ids,
                held_entity_ids=eff_held_ids,
                held_exclusion_radius_m=held_exclusion_radius_m,
                exclude_initial_held_volume=exclude_initial_held_volume,
                exclude_initial_tool_volume=exclude_initial_tool_volume,
                held_obb_frame=resolved_held_obb_frame,
                entity_states_3d=entity_states,
                unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio,
                ray_free_margin_m=ray_free_margin_m,
                exclude_support_plane_m=exclude_support_plane_m,
                support_plane_z_m=eff_support_z if exclude_support_plane_m is not None else None,
                robot_link_capsules_world=query_robot_capsules or None,
            )
            if isinstance(held_obb, str):
                verdict = _dc_replace(
                    verdict,
                    metrics=MappingProxyType({**dict(verdict.metrics), "auto_held_obb_entity_id": auto_held_obb_entity}),
                )
            return verdict

        if lazy_views:
            with self._mapping_lock:
                if self._clearance_field.occupied_voxel_count == 0:
                    target_field_version = self._clearance_field.integrate_views(
                        lazy_views,
                        stride=2,
                        carve_free_space=False,
                        robot_link_capsules_world=eff_robot_capsules or None,
                    )

        try:
            verdict = self._clearance_field.check_swept_clearance(
                waypoints,
                tool_capsule,
                resolved_held_obb,
                cursor=cur,
                field_version=target_field_version,
                step_m=step_m,
                safety_margin_m=safety_margin_m,
                exclude_entity_ids=exclude_entity_ids,
                held_entity_ids=eff_held_ids,
                held_exclusion_radius_m=held_exclusion_radius_m,
                exclude_initial_held_volume=exclude_initial_held_volume,
                exclude_initial_tool_volume=exclude_initial_tool_volume,
                held_obb_frame=resolved_held_obb_frame,
                entity_states_3d=entity_states,
                unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio,
                ray_free_margin_m=ray_free_margin_m,
                exclude_support_plane_m=exclude_support_plane_m,
                support_plane_z_m=eff_support_z if exclude_support_plane_m is not None else None,
                robot_link_capsules_world=query_robot_capsules or None,
            )
            if isinstance(held_obb, str):
                verdict = _dc_replace(
                    verdict,
                    metrics=MappingProxyType({**dict(verdict.metrics), "auto_held_obb_entity_id": auto_held_obb_entity}),
                )
            return verdict
        except KeyError as exc:
            raise RevisionConflict(str(exc), cursor=self._store.snapshot().cursor) from exc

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
        stationary_anchor_shift_tol_m: float = 0.008,
    ) -> MatingAlignmentVerdict:
        """Assess peg-in-hole / slot / ring-on-rod coaxiality & depth with optional ``contact_verification.v1`` cross-check.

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
            stationary_anchor_shift_tol_m=stationary_anchor_shift_tol_m,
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
        effector_pose_se3: np.ndarray | Sequence[Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Atomically record ``entity_id`` as ``held_by_effector`` in ``SceneStore``.

        When ``effector_pose_se3`` (4x4 world-from-effector SE(3)) is provided and the
        entity has a known 3D OBB in ``SceneStore``, computes and persists the rigid
        tool-local ``held_obb_tool_local`` so subsequent ``check_swept_clearance(..., held_obb="auto")``
        calls protect the carried object's full lever arm automatically.
        """
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eid = str(entity_id)
        with self._tracking_lock, self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, req_cursor)
            prev = head.entity_lifecycles.get(eid)
            prev_st = head.entity_states_3d.get(eid)
            prev_xyz = (
                prev.world_xyz_m
                if prev is not None and prev.world_xyz_m is not None
                else (tuple(float(v) for v in prev_st.obb.center_xyz_m) if prev_st is not None and hasattr(prev_st, "obb") else None)
            )
            if prev_st is None and prev_xyz is not None and head.entity_states_3d:
                # Fallback: match nearest Pillar 1 verified entity OBB enclosing prev_xyz within 6 cm
                p_arr = np.asarray(prev_xyz, dtype=np.float64)
                best_d = 0.06
                for cand_st in head.entity_states_3d.values():
                    if getattr(cand_st, "visibility", "unknown") not in ("verified", "partial"):
                        continue
                    c_w = np.asarray(cand_st.obb.center_xyz_m, dtype=np.float64)
                    d_c = float(np.linalg.norm(p_arr - c_w))
                    if d_c <= best_d:
                        best_d = d_c
                        prev_st = cand_st

            rec_metrics: dict[str, Any] = {}
            if effector_pose_se3 is not None:
                T_eff = _normalize_se3(effector_pose_se3)
                rec_metrics["effector_pose_se3"] = T_eff.tolist()
                if prev_st is not None and hasattr(prev_st, "obb"):
                    obb_w = prev_st.obb
                    R_eff = T_eff[:3, :3]
                    t_eff = T_eff[:3, 3]
                    c_local = R_eff.T @ (np.asarray(obb_w.center_xyz_m, dtype=np.float64) - t_eff)
                    R_local = R_eff.T @ np.asarray(obb_w.rotation_3x3, dtype=np.float64).reshape(3, 3)
                    pa_local = R_eff.T @ np.asarray(obb_w.principal_axis_xyz, dtype=np.float64).reshape(3)
                    pa_norm = float(np.linalg.norm(pa_local))
                    if pa_norm > 1e-9:
                        pa_local = pa_local / pa_norm
                    rec_metrics["held_obb_tool_local"] = {
                        "center_xyz_m": [float(v) for v in c_local],
                        "extents_xyz_m": [float(v) for v in obb_w.extents_xyz_m],
                        "rotation_3x3": [[float(v) for v in row] for row in R_local],
                        "principal_axis_xyz": [float(v) for v in pa_local],
                        "up_alignment_cos": float(abs(pa_local[2])),
                    }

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
                metrics=rec_metrics,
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
        with self._tracking_lock, self._lock:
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
        frame: RGBDFrameInput | CalibratedRGBDFrame,
        *,
        dynamic_entities: Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> VOFrameAlignment:
        """Run read-only Schur-gated RGB-D visual odometry alignment for a single frame (lock-free w.r.t. `_lock`)."""
        frame = _coerce_rectified_frame(frame)
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            vo_ref_views = list(self._last_volumetric_views)
            vo_cam_views_fallback = None if vo_ref_views else dict(self._last_camera_views)
            dyn = dynamic_entities if dynamic_entities is not None else snap.entity_states_3d
            prev_ep_vo_views = list(self._prev_epoch_vo_ref_views) if not vo_ref_views and not vo_cam_views_fallback else []
            prev_ep_vo_dyn = dict(self._prev_epoch_vo_dyn) if prev_ep_vo_views else {}
        if not vo_ref_views and vo_cam_views_fallback:
            vo_ref_views = self._to_volumetric_views(vo_cam_views_fallback) or []
        used_prev_epoch_vo_ref = False
        if not vo_ref_views and prev_ep_vo_views:
            vo_ref_views = prev_ep_vo_views
            if dynamic_entities is None:
                dyn = prev_ep_vo_dyn
            used_prev_epoch_vo_ref = True
        T_in = _normalize_se3(frame.world_from_camera_4x4)
        v_ad = CalibratedViewAdapter(
            camera_id=frame.camera_id,
            rgb_u8=np.asarray(frame.rgb_u8, dtype=np.uint8),
            depth_m=np.asarray(frame.depth_m, dtype=np.float32),
            intrinsics_3x3=np.asarray(frame.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
            world_from_camera_4x4=T_in,
            min_depth_m=float(getattr(frame, "min_depth_m", 0.03)),
            max_depth_m=float(getattr(frame, "max_depth_m", 4.00)),
            valid_mask=frame.valid_mask,
            exclude_mask=frame.exclude_mask,
            camera_role=str(getattr(frame, "mount", "fixed_world")),
        )
        with self._vo_lock:
            if (self._vo_adapter.static_map_size == 0 or self._vo_last_ref_cursor != snap.cursor) and vo_ref_views:
                if used_prev_epoch_vo_ref:
                    self._vo_adapter.reset()
                for ref_v in vo_ref_views:
                    self._vo_adapter.register_static_reference(
                        ref_v,
                        ref_v.world_from_camera_4x4,
                        dynamic_entities=dyn,
                    )
                self._vo_last_ref_cursor = snap.cursor
            al = self._vo_adapter.align_frame(
                v_ad,
                pose_source=str(getattr(frame, "pose_source", "calibrated_known")),
                dynamic_entities=dyn,
                update_reference_on_success=False,
            )
        with self._lock:
            self._concurrency_counters["vo_alignments"] += 1
            if al.method == "abstained":
                self._concurrency_counters["vo_abstained_drops"] += 1
                self._last_vo_epoch_bridge = {
                    "epoch": int(snap.cursor.epoch),
                    "admitted": False,
                    "camera_id": str(frame.camera_id),
                    "T_old_from_cam": None,
                    "T_in": T_in,
                    "T_new_from_old": None,
                }
            else:
                T_aligned = al.pose_matrix()
                if T_aligned is not None:
                    T_new_from_old = T_in @ np.linalg.inv(T_aligned)
                    self._last_vo_epoch_bridge = {
                        "epoch": int(snap.cursor.epoch),
                        "admitted": True,
                        "camera_id": str(frame.camera_id),
                        "T_old_from_cam": T_aligned,
                        "T_in": T_in,
                        "T_new_from_old": T_new_from_old,
                    }
                    # Ordering B (`reset_scene` -> `align_vo_frame` -> `ingest_frames`): promote pending fixtures now!
                    ep_info = self._epoch_fixture_snapshots.get(int(snap.cursor.epoch))
                    if ep_info is not None and ep_info.get("vo_abstained"):
                        t_rev_b, t_pri_b = self._transform_fixture_baselines_se3(
                            ep_info["old_rev"],
                            ep_info["old_pri"],
                            T_new_from_old,
                            int(snap.cursor.epoch),
                            vo_aligned=True,
                        )
                        self._store._aux_revolute_baselines.update(t_rev_b)
                        self._store._aux_prismatic_baselines.update(t_pri_b)
                        ep_info.update(
                            {
                                "vo_abstained": False,
                                "vo_camera_id": str(frame.camera_id),
                                "T_old_from_cam": T_aligned,
                                "T_in_vo": T_in,
                                "refined": False,
                            }
                        )
        return al

    def track_step(
        self,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str, np.ndarray | Sequence[float]] | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        detect_intruders: bool = True,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> TrackingStepReceipt:
        """Fast-path 4D cross-time tracking tick committed atomically in one ``SceneStore`` revision (`revision + 1`).

        Decoupled from slow mapping & VO locks: snapshots head state briefly under ``_lock``,
        runs fast ROI tracking & intruder detection under ``_tracking_lock`` WITHOUT holding
        ``_lock``, and rebases cleanly if background mapping advanced head revision while tracking ran.
        """
        t_wall0 = time.perf_counter()
        if not frames:
            raise ValueError("track_step requires at least one RGBDFrameInput")
        frames = [_coerce_rectified_frame(fr) for fr in frames]
        norm_robot_capsules = normalize_world_capsules(robot_link_capsules_world)
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eff_ns = int(observation_ns) if observation_ns is not None else None

        # Step 1: Optional VO alignment under `_vo_lock` (never blocking `_lock` or `_mapping_lock`)
        has_vo = any(getattr(fr, "pose_source", "calibrated_known") != "calibrated_known" for fr in frames)
        vo_commit: dict[str, VOFrameAlignment] | None = None
        vol_views: list[CalibratedViewAdapter] = []

        if has_vo:
            with self._lock:
                vo_snap = self._store.snapshot()
                self._require_cursor(vo_snap, req_cursor)
                vo_ref_views = list(self._last_volumetric_views)
                vo_cam_views_fallback = None if vo_ref_views else dict(self._last_camera_views)
            if not vo_ref_views and vo_cam_views_fallback:
                vo_ref_views = self._to_volumetric_views(vo_cam_views_fallback) or []
            abstained_cnt = 0
            with self._vo_lock:
                if (self._vo_adapter.static_map_size == 0 or self._vo_last_ref_cursor != vo_snap.cursor) and vo_ref_views:
                    for ref_v in vo_ref_views:
                        self._vo_adapter.register_static_reference(
                            ref_v,
                            ref_v.world_from_camera_4x4,
                            dynamic_entities=vo_snap.entity_states_3d,
                        )
                    self._vo_last_ref_cursor = vo_snap.cursor
                for fr in frames:
                    T_in = _normalize_se3(fr.world_from_camera_4x4)
                    psrc = str(getattr(fr, "pose_source", "calibrated_known"))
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
                    if psrc != "calibrated_known":
                        al = self._vo_adapter.align_frame(
                            v_ad,
                            pose_source=psrc,
                            dynamic_entities=vo_snap.entity_states_3d,
                            update_reference_on_success=False,
                        )
                        if vo_commit is None:
                            vo_commit = {}
                        vo_commit[fr.camera_id] = al
                        if al.method == "abstained":
                            abstained_cnt += 1
                            continue
                        T_eff = al.pose_matrix()
                        if T_eff is not None:
                            v_ad = CalibratedViewAdapter(
                                camera_id=fr.camera_id,
                                rgb_u8=v_ad.rgb_u8,
                                depth_m=v_ad.depth_m,
                                intrinsics_3x3=v_ad.intrinsics_3x3,
                                world_from_camera_4x4=T_eff,
                                min_depth_m=v_ad.min_depth_m,
                                max_depth_m=v_ad.max_depth_m,
                                valid_mask=fr.valid_mask,
                                exclude_mask=fr.exclude_mask,
                                camera_role=v_ad.camera_role,
                            )
                    vol_views.append(v_ad)
            with self._lock:
                if vo_commit:
                    self._concurrency_counters["vo_alignments"] += len(vo_commit)
                self._concurrency_counters["vo_abstained_drops"] += abstained_cnt
        else:
            for fr in frames:
                T_in = _normalize_se3(fr.world_from_camera_4x4)
                vol_views.append(
                    CalibratedViewAdapter(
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
                )

        # Step 2: Fast-path tracking compute under `_tracking_lock` WITHOUT holding `_lock`!
        with self._tracking_lock:
            with self._lock:
                base_head = self._store.snapshot()
                if req_cursor is not None:
                    try:
                        self._require_cursor(base_head, req_cursor)
                    except RevisionConflict:
                        self._concurrency_counters["revision_conflicts"] += 1
                        raise
                eff_clock = str(clock_id or self._last_clock_id)
                support_z_snap = float(self._last_support_plane_z_m)
                prev_tr_ns = self._last_track_obs_ns_by_clock.get(eff_clock)
                if eff_ns is not None and prev_tr_ns is not None and eff_ns < prev_tr_ns and req_cursor is None:
                    self._concurrency_counters["stale_tracking_dropped"] += 1
                    stale_iv = self._tracker_4d.step(
                        [],
                        next_cursor=base_head.cursor,
                        observation_ns=eff_ns,
                        sensor_clock_id=eff_clock,
                        prev_tracks=base_head.entity_tracks_4d,
                        prev_states_3d=base_head.entity_states_3d,
                        prev_lifecycles=base_head.entity_lifecycles,
                        entity_ids=(),
                        detect_intruders=False,
                    )["intruder_verdict"]
                    return TrackingStepReceipt(
                        cursor=base_head.cursor,
                        tracks=base_head.entity_tracks_4d,
                        events=(),
                        intruder_verdict=stale_iv,
                        latency_ms=(time.perf_counter() - t_wall0) * 1000.0,
                        metrics={"stale_dropped": True, "tracked_entity_count": len(base_head.entity_tracks_4d)},
                    )

            if not vol_views:
                # Every frame abstained by Schur VO -> record VO receipts only without mutating tracks/states!
                with self._lock:
                    cur_ab = self._store.snapshot()
                    if req_cursor is not None:
                        self._require_cursor(cur_ab, req_cursor)
                    elif cur_ab.cursor.epoch != base_head.cursor.epoch:
                        raise RevisionConflict("Scene reset during tracking step", cursor=cur_ab.cursor)
                    snap_ab = self._store.commit_bundle(cur_ab.cursor, vo_alignments=vo_commit, cause="observation")
                iv_ab = self._tracker_4d.step(
                    [],
                    next_cursor=snap_ab.cursor,
                    observation_ns=eff_ns,
                    sensor_clock_id=eff_clock,
                    prev_tracks=snap_ab.entity_tracks_4d,
                    prev_states_3d=snap_ab.entity_states_3d,
                    prev_lifecycles=snap_ab.entity_lifecycles,
                    entity_ids=(),
                    detect_intruders=False,
                )["intruder_verdict"]
                return TrackingStepReceipt(
                    cursor=snap_ab.cursor,
                    tracks=snap_ab.entity_tracks_4d,
                    events=(),
                    intruder_verdict=iv_ab,
                    latency_ms=(time.perf_counter() - t_wall0) * 1000.0,
                    metrics={"vo_all_abstained": True},
                )

            prov_next_cur = SceneCursor(base_head.cursor.scene_id, base_head.cursor.epoch, base_head.cursor.revision + 1)
            step_res = self._tracker_4d.step(
                vol_views,
                next_cursor=prov_next_cur,
                observation_ns=eff_ns,
                sensor_clock_id=eff_clock,
                prev_tracks=base_head.entity_tracks_4d,
                prev_states_3d=base_head.entity_states_3d,
                prev_lifecycles=base_head.entity_lifecycles,
                entity_ids=entity_ids,
                effector_poses_world=effector_poses_world,
                detect_intruders=detect_intruders,
                support_plane_z_m=support_z_snap,
                robot_link_capsules_world=norm_robot_capsules or None,
            )

            # Step 3: Sub-millisecond atomic commit under `_lock` (clean non-blocking rebase if mapping advanced head!)
            cause = "physical_motion" if step_res["events"] else "observation"
            rebased = False
            with self._lock:
                cur_head = self._store.snapshot()
                if cur_head.cursor.epoch != base_head.cursor.epoch:
                    self._concurrency_counters["revision_conflicts"] += 1
                    raise RevisionConflict("Scene reset during tracking step", cursor=cur_head.cursor)
                if req_cursor is not None:
                    try:
                        self._require_cursor(cur_head, req_cursor)
                    except RevisionConflict:
                        self._concurrency_counters["revision_conflicts"] += 1
                        raise
                final_next_cur = SceneCursor(cur_head.cursor.scene_id, cur_head.cursor.epoch, cur_head.cursor.revision + 1)
                tracks_commit = dict(step_res["tracks"]) if step_res["tracks"] else None
                if cur_head.cursor != base_head.cursor:
                    rebased = True
                    self._concurrency_counters["track_rebased_commits"] += 1
                    # Keep latest TrackSample4D cursor aligned with exact committed revision
                    if tracks_commit:
                        from dataclasses import replace as _dc_replace

                        for eid, tr in list(tracks_commit.items()):
                            if isinstance(tr, EntityTrack4D) and tr.samples and int(tr.samples[-1].revision) == int(prov_next_cur.revision):
                                new_samples = (*tr.samples[:-1], _dc_replace(tr.samples[-1], revision=int(final_next_cur.revision)))
                                tracks_commit[eid] = _dc_replace(tr, samples=new_samples)

                lc_commit: dict[str, EntityLifecycleRecord] = {}
                for eid, upd in step_res["lifecycle_updates"].items():
                    prev_lc = cur_head.entity_lifecycles.get(eid)
                    newly_ver = bool(upd.get("newly_verified", upd["state"] in ("in_fov_verified", "relocated_verified", "post_release_settling")))
                    last_cur = final_next_cur if newly_ver else (prev_lc.last_verified_cursor if prev_lc is not None else None)
                    age_rev = 0 if newly_ver else (max(0, final_next_cur.revision - last_cur.revision) if last_cur is not None else 0)
                    lc_commit[eid] = EntityLifecycleRecord(
                        entity_id=eid,
                        state=str(upd["state"]),
                        world_xyz_m=upd.get("world_xyz_m"),
                        last_verified_cursor=last_cur,
                        last_station_xyyaw=cur_head.station_xyyaw,
                        age_revisions=age_rev,
                        fov_status=str(upd.get("fov_status", "unknown")),
                        observing_camera_id=upd.get("observing_camera_id"),
                        effector_id=upd.get("effector_id"),
                        reason=str(upd.get("reason", "")),
                        metrics=dict(upd.get("metrics", {})),
                    )

                states_commit: dict[str, Any] | None = None
                if step_res["states_3d"] or base_head.entity_states_3d:
                    states_commit = dict(step_res["states_3d"])
                    if rebased and cur_head.entity_states_3d:
                        for ceid, cst in cur_head.entity_states_3d.items():
                            if ceid not in base_head.entity_states_3d and ceid not in states_commit and ceid not in lc_commit:
                                states_commit[ceid] = cst

                snap = self._store.commit_bundle(
                    cur_head.cursor,
                    entity_lifecycles=lc_commit or None,
                    entity_states_3d=states_commit,
                    entity_tracks_4d=tracks_commit,
                    vo_alignments=vo_commit,
                    cause=cause,
                )
                self._last_volumetric_views = list(vol_views)
                if eff_ns is not None:
                    self._last_track_obs_ns_by_clock[eff_clock] = eff_ns
                    self._last_obs_ns = max(self._last_obs_ns, eff_ns) if eff_clock == self._last_clock_id else eff_ns
                self._last_clock_id = eff_clock
                self._concurrency_counters["track_commits"] += 1

            total_ms = (time.perf_counter() - t_wall0) * 1000.0
            return TrackingStepReceipt(
                cursor=snap.cursor,
                tracks=tracks_commit or {},
                events=step_res["events"],
                intruder_verdict=step_res["intruder_verdict"],
                latency_ms=total_ms,
                metrics={
                    "cause": cause,
                    "tracked_entity_count": len(tracks_commit or {}),
                    "compute_ms": round(float(step_res["latency_ms"]), 4),
                    "rebased": rebased,
                },
            )

    def track_step_fast(
        self,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str, np.ndarray | Sequence[float]] | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        roi_radius_m: float = 0.18,
        stride: int = 4,
        retain_frames: bool = False,
        detect_intruders: bool = False,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ultra-low-latency (<2 ms p95) mid-primitive sub-step tracking tick.

        Skips surfel, planar, clearance-field rebuild, and RGB-D buffer copying (when
        ``retain_frames=False``) while strictly preserving the latest committed surfels,
        ``VolumetricClearanceField``, ``ReceptacleModel3D`` registry, and full entity graph so
        subsequent ``swept_clearance`` / ``entity_affordances`` / ``propose_drop_slots`` queries
        remain fully backed. Emits ``mid_flight_drop``, ``post_release_settled``, and
        ``planar_displacement`` physical events into ``SceneStore`` and ``scene.watcher``.
        """
        t_wall0 = time.perf_counter()
        if not frames:
            raise ValueError("track_step_fast requires at least one calibrated RGB-D frame")
        frames = [_coerce_rectified_frame(fr) for fr in frames]
        norm_robot_capsules = normalize_world_capsules(robot_link_capsules_world)
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eff_ns = int(observation_ns) if observation_ns is not None else None

        vol_views: list[CalibratedViewAdapter] = []
        for fr in frames:
            T_in = _normalize_se3(fr.world_from_camera_4x4)
            vol_views.append(
                CalibratedViewAdapter(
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
            )

        with self._tracking_lock:
            with self._lock:
                base_head = self._store.snapshot()
                if req_cursor is not None:
                    self._require_cursor(base_head, req_cursor)
                eff_clock = str(clock_id or self._last_clock_id)
                support_z_snap = float(self._last_support_plane_z_m)

            prov_next_cur = SceneCursor(base_head.cursor.scene_id, base_head.cursor.epoch, base_head.cursor.revision + 1)
            step_res = self._tracker_4d.step(
                vol_views,
                next_cursor=prov_next_cur,
                observation_ns=eff_ns,
                sensor_clock_id=eff_clock,
                prev_tracks=base_head.entity_tracks_4d,
                prev_states_3d=base_head.entity_states_3d,
                prev_lifecycles=base_head.entity_lifecycles,
                entity_ids=entity_ids,
                effector_poses_world=effector_poses_world,
                detect_intruders=bool(detect_intruders),
                support_plane_z_m=support_z_snap,
                robot_link_capsules_world=norm_robot_capsules or None,
                fast_mode=True,
                roi_radius_m=float(roi_radius_m),
                stride=max(1, int(stride)),
            )

            cause = "physical_motion" if step_res["events"] else "observation"
            with self._lock:
                cur_head = self._store.snapshot()
                if cur_head.cursor.epoch != base_head.cursor.epoch:
                    self._concurrency_counters["revision_conflicts"] += 1
                    raise RevisionConflict("Scene reset during fast tracking step", cursor=cur_head.cursor)
                if req_cursor is not None:
                    self._require_cursor(cur_head, req_cursor)
                final_next_cur = SceneCursor(cur_head.cursor.scene_id, cur_head.cursor.epoch, cur_head.cursor.revision + 1)
                tracks_commit = dict(step_res["tracks"]) if step_res["tracks"] else None
                lc_commit: dict[str, EntityLifecycleRecord] = {}
                for eid, upd in step_res["lifecycle_updates"].items():
                    prev_lc = cur_head.entity_lifecycles.get(eid)
                    newly_ver = bool(upd.get("newly_verified", upd["state"] in ("in_fov_verified", "relocated_verified", "post_release_settling")))
                    last_cur = final_next_cur if newly_ver else (prev_lc.last_verified_cursor if prev_lc is not None else None)
                    age_rev = 0 if newly_ver else (max(0, final_next_cur.revision - last_cur.revision) if last_cur is not None else 0)
                    lc_commit[eid] = EntityLifecycleRecord(
                        entity_id=eid,
                        state=str(upd["state"]),
                        world_xyz_m=upd.get("world_xyz_m"),
                        last_verified_cursor=last_cur,
                        last_station_xyyaw=cur_head.station_xyyaw,
                        age_revisions=age_rev,
                        fov_status=str(upd.get("fov_status", "unknown")),
                        observing_camera_id=upd.get("observing_camera_id"),
                        effector_id=upd.get("effector_id"),
                        reason=str(upd.get("reason", "")),
                        metrics=dict(upd.get("metrics", {})),
                    )
                # Strictly preserve all existing entity states while merging tracked updates
                states_commit: dict[str, Any] | None = None
                if step_res["states_3d"]:
                    states_commit = dict(cur_head.entity_states_3d)
                    states_commit.update(step_res["states_3d"])
                has_mutation = bool(lc_commit) or (states_commit is not None) or (tracks_commit is not None)
                if has_mutation:
                    snap = self._store.commit_bundle(
                        cur_head.cursor,
                        entity_lifecycles=lc_commit or None,
                        entity_states_3d=states_commit,
                        entity_tracks_4d=tracks_commit,
                        cursor_kind="full_observation" if bool(retain_frames) else "ephemeral_substep",
                        cause=cause,
                    )
                    self._concurrency_counters["track_commits"] += 1
                    if not retain_frames:
                        self._ephemeral_cursor_keys.add((int(snap.cursor.epoch), int(snap.cursor.revision)))
                else:
                    snap = cur_head
                if retain_frames:
                    self._last_volumetric_views = list(vol_views)
                cursor_kind = "full_observation" if bool(retain_frames) else "ephemeral_substep"
                is_pinnable = bool(retain_frames)
                if eff_ns is not None:
                    self._last_track_obs_ns_by_clock[eff_clock] = eff_ns
                    self._last_obs_ns = max(self._last_obs_ns, eff_ns) if eff_clock == self._last_clock_id else eff_ns
                self._last_clock_id = eff_clock

        total_ms = (time.perf_counter() - t_wall0) * 1000.0
        tracked_summary: dict[str, dict[str, Any]] = {}
        for eid, tr in (tracks_commit or {}).items():
            last_s = tr.samples[-1] if tr.samples else None
            prev_s = tr.samples[-2] if len(tr.samples) >= 2 else None
            disp_m = (
                float(np.linalg.norm(np.asarray(last_s.centroid_xyz_m) - np.asarray(prev_s.centroid_xyz_m)))
                if (last_s is not None and prev_s is not None)
                else 0.0
            )
            tracked_summary[eid] = {
                "center_xyz_m": [round(float(v), 5) for v in last_s.centroid_xyz_m] if last_s is not None else None,
                "velocity_xyz_mps": (
                    [round(float(v), 5) for v in tr.current_velocity_xyz_mps]
                    if tr.current_velocity_xyz_mps is not None
                    else None
                ),
                "displacement_m": round(disp_m, 5),
                "state": last_s.lifecycle_state if last_s is not None else "unknown",
                "is_settling": bool(tr.is_settling),
            }
        return {
            "cursor": self._cursor_dict(snap.cursor),
            "cursor_kind": cursor_kind,
            "pinnable": is_pinnable,
            "events": [e.to_dict() for e in step_res["events"]],
            "tracked_entities": tracked_summary,
            "tracks": {eid: tr.to_dict() for eid, tr in (tracks_commit or {}).items()},
            "intruder_verdict": step_res["intruder_verdict"].to_dict(),
            "latency_ms": round(float(total_ms), 4),
            "metrics": {
                "fast_path": True,
                "cursor_kind": cursor_kind,
                "pinnable": is_pinnable,
                "empty_scene_noop": not has_mutation,
                "cause": cause,
                "tracked_entity_count": len(tracked_summary),
                "compute_ms": round(float(step_res["latency_ms"]), 4),
                "retained_frames": bool(retain_frames),
                "preserved_clearance_field": snap.clearance_field_ref is not None,
                "preserved_surface_count": len(snap.surfaces),
                "stride": max(1, int(stride)),
                "roi_radius_m": float(roi_radius_m),
            },
        }

    def merge_region_observation(
        self,
        region_id: str,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        evaluator: Any | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        replace: bool = False,
        max_age_revisions: int | None = None,
        mask_hints: Sequence[EntityMaskHint2D] = (),
        update_entity_graph: bool = True,
        update_clearance_field: bool = True,
        unmerge_crowded_clusters: bool = True,
        plane_z_m: float | None = None,
        dedup_radius_m: float = 0.045,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fuse close-up/wrist calibrated RGB-D or RGB-only frames into persistent interior memory for ``region_id``.

        - For calibrated RGB-D frames: fuses interior heightfields, views, 3D entities, and non-robot
          clearance voxels into ``RegionInteriorMemory3D`` & ``VolumetricClearanceField``.
        - For calibrated RGB-only frames (all-zero/missing ``depth_m`` + ``mask_hints``): projects 2D
          masks onto ``plane_z_m`` (defaulting to receptacle ``floor_z_m``) via calibrated ray-plane
          intersection with explicit provenance ``depth_source="calibrated_rgb_ray_plane"`` and
          ``fabricated_depth=False`` (NEVER injecting synthetic depth into voxels or heightfields!).
        - Applies label-agnostic cross-camera 3D cavity deduplication (``<= dedup_radius_m``, default 4.5 cm).
        """
        from dataclasses import replace as _dc_replace
        from evidencescene.spatial_relations import CalibratedCameraObservation, _points_in_polygon_and_edge_dist
        from evidencescene.volumetric.entity_graph import (
            HeightDistribution3D,
            ObjectState3D,
            OrientedBox3D,
            deduplicate_cavity_entities_3d,
            project_rgb_mask_to_plane,
        )

        if not frames:
            raise ValueError("merge_region_observation requires at least one calibrated frame")
        rid = str(region_id)
        coerced_frames = [_coerce_rectified_frame(fr) for fr in frames]
        norm_robot_capsules = normalize_world_capsules(robot_link_capsules_world)
        ev = evaluator if evaluator is not None else self.create_relation_evaluator()

        with self._lock:
            base_head = self._store.snapshot()
            if expected_cursor is not None:
                self._require_cursor(base_head, expected_cursor)
            receptacle = ev.get_receptacle(rid)
            if receptacle is None:
                return {
                    "ok": False,
                    "decision": "unknown_region",
                    "cursor": self._cursor_dict(base_head.cursor),
                    "region_id": rid,
                    "visible_cavity_fraction": 0.0,
                    "observed_cells": 0,
                    "total_cells": 0,
                    "merged_voxel_count": 0,
                    "interior_entity_ids": [],
                    "observation_revision": None,
                    "replaced": bool(replace),
                    "depth_source": "none",
                    "fabricated_depth": False,
                    "rgb_only_frame_count": 0,
                    "rgb_ray_plane_entity_ids": [],
                    "deduplicated_count": 0,
                    "reason": f"region_or_receptacle_not_registered:{rid}",
                }
            eff_clock = str(clock_id or self._last_clock_id)
            eff_ns = int(observation_ns) if observation_ns is not None else self._last_obs_ns
            geom_epoch = self._geom_epoch
            min_next_entity_seq = int(self._next_entity_seq)

        in_x0, in_x1, in_y0, in_y1 = receptacle.interior_bounds_xy_m
        floor_z = float(receptacle.floor_z_m)
        rim_z = float(receptacle.rim_z_m)
        z_lo = floor_z - 0.025
        z_hi = max(rim_z + 0.14, floor_z + 0.22)
        eff_plane_z = float(plane_z_m) if plane_z_m is not None else floor_z

        views_by_cam: dict[str, CalibratedCameraObservation] = {}
        vol_views: list[CalibratedViewAdapter] = []
        rgb_only_frames_by_cam: dict[str, tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = {}
        interior_pts_chunks: list[np.ndarray] = []

        for fr in coerced_frames:
            rgb_u8 = np.asarray(fr.rgb_u8, dtype=np.uint8)
            depth_f32 = np.asarray(fr.depth_m, dtype=np.float32)
            K = np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
            T = _normalize_se3(fr.world_from_camera_4x4)
            mount_norm = str(fr.mount).strip().lower()
            is_wrist = mount_norm in ("wrist", "eye_in_hand", "hand", "mobile_wrist", "tool_facing")
            raw_min_d = float(getattr(fr, "min_depth_m", 0.03))
            raw_max_d = float(getattr(fr, "max_depth_m", 4.00))
            cam_min_d = max(0.025, min(raw_min_d, 0.05)) if is_wrist else max(0.03, raw_min_d)
            cam_max_d = min(raw_max_d, 1.20) if is_wrist else raw_max_d
            vm_b = np.asarray(fr.valid_mask, dtype=np.bool_) if fr.valid_mask is not None else None
            em_b = np.asarray(fr.exclude_mask, dtype=np.bool_) if fr.exclude_mask is not None else None

            # Check whether frame carries valid metric depth or is RGB-only (all-zero/invalid depth_m)
            st = 1 if max(depth_f32.shape[:2]) <= 240 else 2
            d_sub = depth_f32[::st, ::st].astype(np.float64, copy=False)
            val = np.isfinite(d_sub) & (d_sub >= cam_min_d) & (d_sub <= cam_max_d)
            if vm_b is not None:
                val &= vm_b[::st, ::st]
            if em_b is not None:
                val &= ~em_b[::st, ::st]
            vs, us = np.nonzero(val)
            if len(vs) == 0:
                rgb_only_frames_by_cam[str(fr.camera_id)] = (fr, K, T, rgb_u8)
                continue

            qx, qy, qz, qw = _ScipyRotation.from_matrix(T[:3, :3]).as_quat()
            views_by_cam[str(fr.camera_id)] = CalibratedCameraObservation(
                camera_id=str(fr.camera_id),
                observation_id=f"region_merge_{rid}_{eff_ns}_{fr.camera_id}",
                rgb=rgb_u8,
                depth_m=depth_f32,
                intrinsics_matrix=K,
                camera_position_m=(float(T[0, 3]), float(T[1, 3]), float(T[2, 3])),
                camera_quaternion_wxyz=(float(qw), float(qx), float(qy), float(qz)),
                sensor_clock_id=eff_clock,
                observation_ns=eff_ns,
                camera_convention="opencv",
                min_depth_m=cam_min_d,
                max_depth_m=cam_max_d,
                valid_mask=vm_b,
                exclude_mask=em_b,
                camera_role=str(fr.mount),
            )
            vol_views.append(
                CalibratedViewAdapter(
                    camera_id=str(fr.camera_id),
                    rgb_u8=rgb_u8,
                    depth_m=depth_f32,
                    intrinsics_3x3=K,
                    world_from_camera_4x4=T,
                    min_depth_m=cam_min_d,
                    max_depth_m=cam_max_d,
                    valid_mask=vm_b,
                    exclude_mask=em_b,
                    camera_role=str(fr.mount),
                )
            )
            zs = d_sub[vs, us]
            xc = (us.astype(np.float64) * st - K[0, 2]) * zs / K[0, 0]
            yc = (vs.astype(np.float64) * st - K[1, 2]) * zs / K[1, 1]
            pts_w = np.column_stack((xc, yc, zs)) @ T[:3, :3].T + T[:3, 3]
            in_cav = (
                (pts_w[:, 0] >= in_x0)
                & (pts_w[:, 0] <= in_x1)
                & (pts_w[:, 1] >= in_y0)
                & (pts_w[:, 1] <= in_y1)
                & (pts_w[:, 2] >= z_lo)
                & (pts_w[:, 2] <= z_hi)
            )
            if np.any(in_cav):
                interior_pts_chunks.append(pts_w[in_cav])

        interior_pts = (
            np.vstack(interior_pts_chunks)
            if interior_pts_chunks
            else np.empty((0, 3), dtype=np.float64)
        )

        # Calibrated RGB-only ray-plane projection (zero fabricated depth!)
        rgb_plane_states: dict[str, ObjectState3D] = {}
        rgb_seq_offset = 0
        if rgb_only_frames_by_cam and mask_hints:
            next_cur_rgb = SceneCursor(
                base_head.cursor.scene_id,
                base_head.cursor.epoch,
                base_head.cursor.revision + 1,
            )
            for mh in mask_hints:
                mh_cid = str(mh.get("camera_id") if isinstance(mh, Mapping) else getattr(mh, "camera_id", ""))
                if not mh_cid and len(rgb_only_frames_by_cam) == 1:
                    mh_cid = next(iter(rgb_only_frames_by_cam.keys()))
                if mh_cid not in rgb_only_frames_by_cam:
                    continue
                _, K_r, T_r, rgb_r = rgb_only_frames_by_cam[mh_cid]
                m_mask = mh.get("mask_bool_hw") if isinstance(mh, Mapping) else getattr(mh, "mask_bool_hw", None)
                m_bbox = mh.get("bbox_xyxy") if isinstance(mh, Mapping) else getattr(mh, "bbox_xyxy", None)
                m_eid_hint = mh.get("entity_id_hint") if isinstance(mh, Mapping) else getattr(mh, "entity_id_hint", None)
                proj = project_rgb_mask_to_plane(
                    K_r,
                    T_r,
                    eff_plane_z,
                    mask_bool_hw=m_mask,
                    bbox_xyxy=m_bbox,
                    rgb_u8=rgb_r,
                )
                if not proj.get("valid", False):
                    continue
                px_w, py_w = proj["center_xy_m"]
                if receptacle.interior_polygon_xy_m is not None and len(receptacle.interior_polygon_xy_m) >= 3:
                    in_p, ed_p = _points_in_polygon_and_edge_dist(
                        np.array([[px_w, py_w]], dtype=np.float64),
                        receptacle.interior_polygon_xy_m,
                    )
                    if not (bool(in_p[0]) or float(ed_p[0]) <= 0.012):
                        continue
                else:
                    if not ((in_x0 - 0.010) <= px_w <= (in_x1 + 0.010) and (in_y0 - 0.010) <= py_w <= (in_y1 + 0.010)):
                        continue
                cand_eid = str(m_eid_hint).strip() if m_eid_hint is not None and str(m_eid_hint).strip() else ""
                if not cand_eid or cand_eid in rgb_plane_states:
                    cand_eid = f"ent_{min_next_entity_seq + rgb_seq_offset:04d}"
                    while cand_eid in rgb_plane_states:
                        rgb_seq_offset += 1
                        cand_eid = f"ent_{min_next_entity_seq + rgb_seq_offset:04d}"
                    rgb_seq_offset += 1
                dx_p, dy_p = proj["extents_xy_m"]
                yaw_p = float(proj["yaw_rad"])
                cy_r, sy_r = math.cos(yaw_p), math.sin(yaw_p)
                rot_3x3 = (
                    (cy_r, -sy_r, 0.0),
                    (sy_r, cy_r, 0.0),
                    (0.0, 0.0, 1.0),
                )
                rgb_obb = OrientedBox3D(
                    center_xyz_m=(px_w, py_w, eff_plane_z),
                    extents_xyz_m=(dx_p, dy_p, 0.0),
                    rotation_3x3=rot_3x3,
                    principal_axis_xyz=(cy_r, sy_r, 0.0),
                    up_alignment_cos=1.0,
                )
                rgb_h = HeightDistribution3D(
                    z_min_m=eff_plane_z,
                    z_p10_m=eff_plane_z,
                    z_p50_m=eff_plane_z,
                    z_p90_m=eff_plane_z,
                    z_max_m=eff_plane_z,
                    support_plane_z_m=floor_z,
                    clearance_above_support_m=round(max(0.0, eff_plane_z - floor_z), 5),
                )
                rgb_plane_states[cand_eid] = ObjectState3D(
                    entity_id=cand_eid,
                    obb=rgb_obb,
                    height=rgb_h,
                    surface_ref=None,
                    voxel_count=0,
                    mean_lab=proj["mean_lab"],
                    lab_hist=proj["lab_hist"],
                    supported_by=(rid,),
                    contained_in=(rid,),
                    visibility="partial",
                    observing_camera_ids=(mh_cid,),
                    last_verified_cursor=next_cur_rgb,
                    provenance_sources=("calibrated_rgb_ray_plane", "merged_region_observation", f"region:{rid}"),
                    metrics={
                        "depth_source": "calibrated_rgb_ray_plane",
                        "fabricated_depth": False,
                        "assumed_plane_z_m": round(eff_plane_z, 5),
                        "ray_plane_pixel_count": int(proj["pixel_count"]),
                        "merged_region_id": rid,
                        "entity_id_hint": str(m_eid_hint) if m_eid_hint is not None else None,
                        "support_zone": str(rid),
                    },
                    base_contact_xy_m=(px_w, py_w),
                    standing_axis_xyz=(0.0, 0.0, 1.0),
                    parallax_corrected=False,
                    support_zone=str(rid),
                )

        # Fail closed cleanly when ONLY RGB-only frames were passed with no valid mask projection (zero depth fabrication!)
        if not views_by_cam and not rgb_plane_states:
            return {
                "ok": False,
                "decision": "no_valid_observation",
                "cursor": self._cursor_dict(base_head.cursor),
                "region_id": rid,
                "visible_cavity_fraction": 0.0,
                "observed_cells": 0,
                "total_cells": 0,
                "merged_voxel_count": 0,
                "interior_entity_ids": [],
                "observation_revision": None,
                "replaced": bool(replace),
                "depth_source": "calibrated_rgb_ray_plane" if rgb_only_frames_by_cam else "none",
                "fabricated_depth": False,
                "rgb_only_frame_count": len(rgb_only_frames_by_cam),
                "rgb_ray_plane_entity_ids": [],
                "deduplicated_count": 0,
                "reason": "rgb_only_frame_missing_valid_mask_or_plane_projection",
            }

        with self._mapping_lock:
            merged_vox_cnt = 0
            clearance_ref: GeometryRef | object = _UNSET
            if update_clearance_field and vol_views:
                cf_ver, merged_vox_cnt = self._clearance_field.integrate_region_points(
                    rid,
                    interior_pts,
                    views=vol_views,
                    carve_region=True,
                    replace=bool(replace),
                    robot_link_capsules_world=norm_robot_capsules or None,
                )
                clearance_ref = GeometryRef("clearance-field", geom_epoch, cf_ver)

            interior_states_tagged: dict[str, Any] = {}
            existing_interior_ids: set[str] = set()
            dedup_merges: list[dict[str, Any]] = []
            if update_entity_graph:
                cav_dx = max(1e-3, in_x1 - in_x0)
                cav_dy = max(1e-3, in_y1 - in_y0)
                existing_interior: dict[str, Any] = {}
                for peid, pst in base_head.entity_states_3d.items():
                    if not hasattr(pst, "obb") or pst.obb is None:
                        continue
                    if str(peid) == (receptacle.source_entity_id or ""):
                        continue
                    pc = pst.obb.center_xyz_m
                    ext_p = pst.obb.extents_array()
                    # Exclude container walls / shell clusters spanning the bin exterior
                    if max(float(ext_p[0]), float(ext_p[1])) >= 0.72 * max(cav_dx, cav_dy):
                        continue
                    if (
                        (in_x0 + 0.002) <= pc[0] <= (in_x1 - 0.002)
                        and (in_y0 + 0.002) <= pc[1] <= (in_y1 - 0.002)
                        and (floor_z - 0.01) <= pc[2] <= (rim_z + 0.12)
                    ):
                        existing_interior[str(peid)] = pst
                        existing_interior_ids.add(str(peid))

                if vol_views:
                    depth_cam_set = {v.camera_id for v in vol_views}
                    depth_masks = [
                        m
                        for m in (mask_hints or ())
                        if str(m.get("camera_id") if isinstance(m, Mapping) else getattr(m, "camera_id", "")) in depth_cam_set
                    ]
                    next_cur = SceneCursor(
                        base_head.cursor.scene_id,
                        base_head.cursor.epoch,
                        base_head.cursor.revision + 1,
                    )
                    roi_cav = ((in_x0, in_x1), (in_y0, in_y1), (z_lo, z_hi))
                    vol_res = build_volumetric_entity_graph(
                        vol_views,
                        mask_hints=depth_masks,
                        support_plane_z_m=floor_z,
                        prev_states=None if replace else (existing_interior or None),
                        cursor=next_cur,
                        voxel_size_m=0.006,
                        stride=1,
                        min_cluster_points=10,
                        max_entities=16,
                        min_next_entity_seq=min_next_entity_seq,
                        roi_bounds_m=roi_cav,
                        clustering_mode="hybrid" if depth_masks else "mask_free",
                        robot_link_capsules_world=norm_robot_capsules or None,
                        unmerge_crowded_clusters="always" if bool(unmerge_crowded_clusters) else "off",
                        receptacle_bounds_xy=(receptacle.interior_bounds_xy_m,),
                    )
                    for ieid, ist in vol_res.entity_states_3d.items():
                        if getattr(ist, "visibility", "unknown") not in ("verified", "partial"):
                            continue
                        new_contained = tuple(sorted(set((*ist.contained_in, rid))))
                        new_prov = tuple(dict.fromkeys((*ist.provenance_sources, "merged_region_observation", f"region:{rid}")))
                        new_metrics = {**dict(ist.metrics), "merged_region_id": rid, "support_zone": str(rid)}
                        interior_states_tagged[str(ieid)] = _dc_replace(
                            ist,
                            contained_in=new_contained,
                            provenance_sources=new_prov,
                            metrics=new_metrics,
                            support_zone=str(rid),
                        )
                elif not replace:
                    # RGB-only merge preserves existing verified interior entities and deduplicates against them!
                    interior_states_tagged.update(existing_interior)

                # Merge RGB-only ray-plane detections & run label-agnostic cross-camera 3D cavity deduplication
                for reid, rst in rgb_plane_states.items():
                    if reid not in interior_states_tagged:
                        interior_states_tagged[reid] = rst
                    else:
                        alt_id = f"{reid}_rgb"
                        interior_states_tagged[alt_id] = _dc_replace(rst, entity_id=alt_id)

                if len(interior_states_tagged) > 1 and float(dedup_radius_m) > 0.0:
                    interior_states_tagged, dedup_merges = deduplicate_cavity_entities_3d(
                        interior_states_tagged,
                        dedup_radius_m=float(dedup_radius_m),
                    )

            with self._lock:
                cur_head = self._store.snapshot()
                if cur_head.cursor.epoch != base_head.cursor.epoch:
                    self._concurrency_counters["revision_conflicts"] += 1
                    raise RevisionConflict("Scene reset during merge_region_observation", cursor=cur_head.cursor)
                if expected_cursor is not None:
                    self._require_cursor(cur_head, expected_cursor)

                states_commit: dict[str, Any] | None = None
                if update_entity_graph:
                    merged_states = dict(cur_head.entity_states_3d)
                    for old_ieid in existing_interior_ids:
                        if old_ieid not in interior_states_tagged:
                            merged_states.pop(old_ieid, None)
                    merged_states.update(interior_states_tagged)
                    states_commit = merged_states
                    self._advance_entity_seq_locked(interior_states_tagged.keys())

                has_mutation = (states_commit is not None) or (clearance_ref is not _UNSET)
                if has_mutation:
                    snap = self._store.commit_bundle(
                        cur_head.cursor,
                        entity_states_3d=states_commit,
                        replace_entity_states_3d=bool(states_commit is not None),
                        clearance_field_ref=clearance_ref,
                        cause="observation",
                    )
                else:
                    snap = cur_head

                if interior_states_tagged:
                    depth_backed_for_tracker = {
                        k: v
                        for k, v in interior_states_tagged.items()
                        if str(v.metrics.get("depth_source", "")) != "calibrated_rgb_ray_plane"
                    }
                    if depth_backed_for_tracker:
                        with self._tracking_lock:
                            self._tracker_4d.sync_from_entity_states(
                                depth_backed_for_tracker,
                                support_plane_z_m=floor_z,
                            )

                if views_by_cam:
                    mem, vis_frac, obs_cells, total_cells = ev.record_region_interior_memory(
                        rid,
                        receptacle,
                        views_by_cam,
                        cursor=snap.cursor,
                        observation_ns=eff_ns,
                        replace=bool(replace),
                        max_age_revisions=max_age_revisions,
                        robot_link_capsules_world=norm_robot_capsules or None,
                        interior_entity_ids=sorted(interior_states_tagged.keys()),
                        merged_voxel_count=merged_vox_cnt,
                    )
                    obs_rev: int | None = int(mem.observation_cursor.revision)
                else:
                    vis_frac, obs_cells, total_cells = 0.0, 0, 0
                    obs_rev = int(snap.cursor.revision)

        if views_by_cam and rgb_plane_states:
            d_source = "hybrid_rgbd_and_rgb_ray_plane"
        elif rgb_plane_states:
            d_source = "calibrated_rgb_ray_plane"
        else:
            d_source = "rgbd"

        cavity_detections = [
            {
                "entity_id": str(eid_c),
                "center_xyz_m": [round(float(v), 5) for v in st_c.obb.center_xyz_m],
                "center_xy_m": [round(float(st_c.obb.center_xyz_m[0]), 5), round(float(st_c.obb.center_xyz_m[1]), 5)],
                "observing_camera_ids": list(st_c.observing_camera_ids),
                "depth_source": str(st_c.metrics.get("depth_source", "rgbd")),
                "fabricated_depth": False,
                "deduplicated_entity_ids": list(st_c.metrics.get("deduplicated_entity_ids", [])),
            }
            for eid_c, st_c in sorted(interior_states_tagged.items())
        ]
        rgb_surviving_ids = sorted(
            eid_c
            for eid_c, st_c in interior_states_tagged.items()
            if str(st_c.metrics.get("depth_source", "")) == "calibrated_rgb_ray_plane"
        )
        return {
            "ok": True,
            "decision": "merged",
            "cursor": self._cursor_dict(snap.cursor),
            "region_id": rid,
            "visible_cavity_fraction": round(float(vis_frac), 4),
            "observed_cells": int(obs_cells),
            "total_cells": int(total_cells),
            "merged_voxel_count": int(merged_vox_cnt),
            "interior_entity_ids": sorted(interior_states_tagged.keys()),
            "observation_revision": obs_rev,
            "replaced": bool(replace),
            "depth_source": d_source,
            "fabricated_depth": False,
            "assumed_plane_z_m": round(eff_plane_z, 5) if rgb_plane_states else None,
            "rgb_only_frame_count": len(rgb_only_frames_by_cam),
            "rgb_ray_plane_entity_ids": rgb_surviving_ids,
            "deduplicated_count": len(dedup_merges),
            "deduplicated_merges": dedup_merges,
            "cavity_detections": cavity_detections,
            "reason": "region_interior_merged_rgb_ray_plane" if d_source == "calibrated_rgb_ray_plane" else "region_interior_merged",
        }

    def refine_entity_xy_from_overhead_rgb(
        self,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        mask_hints: Sequence[Any] = (),
        plane_z_m: float | None = None,
        region_id: str | None = None,
        entity_id: str | None = None,
        dedup_radius_m: float = 0.045,
        evaluator: Any | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read-only calibrated RGB-only overhead ray-plane XY refinement with label-agnostic 3D cavity deduplication.

        Accepts calibrated RGB frames (including all-zero/missing ``depth_m``) and 2D ``mask_hints``,
        intersects rays with ``z = plane_z_m`` (explicit or inferred from ``entity_id`` / ``region_id`` /
        support plane), deduplicates cross-camera detections within ``dedup_radius_m`` (default 4.5 cm)
        regardless of label, and NEVER fabricates depth or mutates ``SceneStore`` / ``ClearanceField``.
        """
        from evidencescene.spatial_relations import _points_in_polygon_and_edge_dist
        from evidencescene.volumetric.entity_graph import project_rgb_mask_to_plane

        if not frames:
            raise ValueError("refine_entity_xy_from_overhead_rgb requires at least one calibrated frame")
        coerced_frames = [_coerce_rectified_frame(fr) for fr in frames]
        ev = evaluator if evaluator is not None else self.create_relation_evaluator()

        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Queried cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            else:
                snap = head
            fallback_plane_z = float(self._last_support_plane_z_m)

        receptacle = ev.get_receptacle(str(region_id)) if region_id is not None else None
        if region_id is not None and receptacle is None:
            return {
                "decision": "unknown_region",
                "cursor": self._cursor_dict(snap.cursor),
                "entity_id": entity_id,
                "region_id": str(region_id),
                "assumed_plane_z_m": None,
                "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False,
                "refined_xy_m": None,
                "refined_xyz_m": None,
                "detections": [],
                "deduplicated_count": 0,
                "rejected_count": 0,
                "reason": f"region_or_receptacle_not_registered:{region_id}",
            }

        target_st = snap.entity_states_3d.get(str(entity_id)) if entity_id is not None else None
        if plane_z_m is not None:
            eff_plane_z = float(plane_z_m)
        elif target_st is not None and hasattr(target_st, "height") and target_st.height is not None:
            eff_plane_z = float(target_st.height.z_max_m)
        elif receptacle is not None:
            eff_plane_z = float(receptacle.floor_z_m)
        else:
            eff_plane_z = fallback_plane_z

        frames_by_cam: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for fr in coerced_frames:
            K = np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
            T = _normalize_se3(fr.world_from_camera_4x4)
            rgb = np.asarray(fr.rgb_u8, dtype=np.uint8) if fr.rgb_u8 is not None else np.zeros((1, 1, 3), dtype=np.uint8)
            frames_by_cam[str(fr.camera_id)] = (K, T, rgb)

        raw_dets: list[dict[str, Any]] = []
        rejected_count = 0
        for idx_h, mh in enumerate(mask_hints or ()):
            mh_cid = str(mh.get("camera_id") if isinstance(mh, Mapping) else getattr(mh, "camera_id", ""))
            if not mh_cid and len(frames_by_cam) == 1:
                mh_cid = next(iter(frames_by_cam.keys()))
            if mh_cid not in frames_by_cam:
                rejected_count += 1
                continue
            K_c, T_c, rgb_c = frames_by_cam[mh_cid]
            m_mask = mh.get("mask_bool_hw") if isinstance(mh, Mapping) else getattr(mh, "mask_bool_hw", None)
            m_bbox = mh.get("bbox_xyxy") if isinstance(mh, Mapping) else getattr(mh, "bbox_xyxy", None)
            m_label = mh.get("entity_id_hint") if isinstance(mh, Mapping) else getattr(mh, "entity_id_hint", None)
            m_conf = float(mh.get("confidence", 1.0) if isinstance(mh, Mapping) else getattr(mh, "confidence", 1.0))
            proj = project_rgb_mask_to_plane(
                K_c,
                T_c,
                eff_plane_z,
                mask_bool_hw=m_mask,
                bbox_xyxy=m_bbox,
                rgb_u8=rgb_c,
            )
            if not proj.get("valid", False):
                rejected_count += 1
                continue
            px, py = proj["center_xy_m"]
            if receptacle is not None:
                in_x0, in_x1, in_y0, in_y1 = receptacle.interior_bounds_xy_m
                if receptacle.interior_polygon_xy_m is not None and len(receptacle.interior_polygon_xy_m) >= 3:
                    in_p, ed_p = _points_in_polygon_and_edge_dist(
                        np.array([[px, py]], dtype=np.float64),
                        receptacle.interior_polygon_xy_m,
                    )
                    if not (bool(in_p[0]) or float(ed_p[0]) <= 0.012):
                        rejected_count += 1
                        continue
                elif not ((in_x0 - 0.010) <= px <= (in_x1 + 0.010) and (in_y0 - 0.010) <= py <= (in_y1 + 0.010)):
                    rejected_count += 1
                    continue
            raw_dets.append(
                {
                    "det_index": idx_h,
                    "camera_id": mh_cid,
                    "label": str(m_label) if m_label is not None and str(m_label).strip() else None,
                    "confidence": m_conf,
                    "center_xy_m": [px, py],
                    "center_xyz_m": [px, py, round(eff_plane_z, 5)],
                    "extents_xy_m": list(proj["extents_xy_m"]),
                    "yaw_rad": proj["yaw_rad"],
                    "pixel_count": int(proj["pixel_count"]),
                }
            )

        # Label-agnostic spatial deduplication across all cameras/detections (<= dedup_radius_m)
        rad = max(0.0, float(dedup_radius_m))
        raw_dets.sort(key=lambda d: (-int(d["pixel_count"]), -float(d["confidence"]), int(d["det_index"])))
        clusters: list[dict[str, Any]] = []
        dedup_count = 0
        for det in raw_dets:
            dx_d, dy_d = float(det["center_xy_m"][0]), float(det["center_xy_m"][1])
            hit_idx: int | None = None
            best_d = rad + 1e-9
            for ci, cl in enumerate(clusters):
                dist_c = math.hypot(dx_d - float(cl["center_xy_m"][0]), dy_d - float(cl["center_xy_m"][1]))
                if dist_c <= rad and dist_c < best_d:
                    best_d = dist_c
                    hit_idx = ci
            if hit_idx is None:
                clusters.append(
                    {
                        "center_xy_m": [dx_d, dy_d],
                        "center_xyz_m": [dx_d, dy_d, round(eff_plane_z, 5)],
                        "extents_xy_m": list(det["extents_xy_m"]),
                        "yaw_rad": float(det["yaw_rad"]),
                        "pixel_count": int(det["pixel_count"]),
                        "observing_camera_ids": [det["camera_id"]],
                        "source_labels": [det["label"]] if det["label"] is not None else [],
                        "entity_id_hint": det["label"],
                        "depth_source": "calibrated_rgb_ray_plane",
                        "fabricated_depth": False,
                    }
                )
            else:
                dedup_count += 1
                cl = clusters[hit_idx]
                w0 = float(max(1, int(cl["pixel_count"])))
                w1 = float(max(1, int(det["pixel_count"])))
                mx = (w0 * cl["center_xy_m"][0] + w1 * dx_d) / (w0 + w1)
                my = (w0 * cl["center_xy_m"][1] + w1 * dy_d) / (w0 + w1)
                cl["center_xy_m"] = [round(mx, 5), round(my, 5)]
                cl["center_xyz_m"] = [round(mx, 5), round(my, 5), round(eff_plane_z, 5)]
                cl["pixel_count"] = int(w0 + w1)
                if det["camera_id"] not in cl["observing_camera_ids"]:
                    cl["observing_camera_ids"].append(det["camera_id"])
                if det["label"] is not None and det["label"] not in cl["source_labels"]:
                    cl["source_labels"].append(det["label"])

        # Cross-link surviving detections against existing scene entities in cavity (label-agnostic <= dedup_radius_m)
        if snap.entity_states_3d:
            for cl in clusters:
                cx_c, cy_c = cl["center_xy_m"]
                best_eid: str | None = None
                best_ed = rad + 1e-9
                for se_id, se_st in snap.entity_states_3d.items():
                    if receptacle is not None and str(se_id) == (receptacle.source_entity_id or ""):
                        continue
                    if not hasattr(se_st, "obb") or se_st.obb is None:
                        continue
                    sc = se_st.obb.center_xyz_m
                    ed = math.hypot(cx_c - float(sc[0]), cy_c - float(sc[1]))
                    if ed <= rad and ed < best_ed:
                        best_ed = ed
                        best_eid = str(se_id)
                cl["matched_entity_id"] = best_eid

        if not clusters:
            return {
                "decision": "no_valid_projection",
                "cursor": self._cursor_dict(snap.cursor),
                "entity_id": entity_id,
                "region_id": region_id,
                "assumed_plane_z_m": round(eff_plane_z, 5),
                "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False,
                "refined_xy_m": None,
                "refined_xyz_m": None,
                "detections": [],
                "deduplicated_count": 0,
                "rejected_count": int(rejected_count),
                "reason": "no_valid_calibrated_rgb_ray_plane_projection",
            }

        # Pick best detection for requested entity_id (if supplied), else highest-evidence cluster
        chosen_det = clusters[0]
        if entity_id is not None:
            eid_s = str(entity_id)
            by_label = [c for c in clusters if eid_s in c.get("source_labels", []) or c.get("matched_entity_id") == eid_s]
            if by_label:
                chosen_det = by_label[0]
            elif target_st is not None and hasattr(target_st, "obb") and target_st.obb is not None:
                tc = target_st.obb.center_xyz_m
                chosen_det = min(
                    clusters,
                    key=lambda c: math.hypot(c["center_xy_m"][0] - float(tc[0]), c["center_xy_m"][1] - float(tc[1])),
                )

        return {
            "decision": "refined",
            "cursor": self._cursor_dict(snap.cursor),
            "entity_id": entity_id,
            "region_id": region_id,
            "assumed_plane_z_m": round(eff_plane_z, 5),
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
            "refined_xy_m": list(chosen_det["center_xy_m"]),
            "refined_xyz_m": list(chosen_det["center_xyz_m"]),
            "detections": clusters,
            "deduplicated_count": int(dedup_count),
            "rejected_count": int(rejected_count),
            "reason": "calibrated_rgb_ray_plane_xy_refined",
        }

    def clear_region_observation(
        self,
        region_id: str,
        *,
        evaluator: Any | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Explicitly clear persisted interior memory and region clearance voxels for ``region_id``."""
        rid = str(region_id)
        ev = evaluator if evaluator is not None else self.create_relation_evaluator()
        with self._mapping_lock:
            prev_ver = self._clearance_field.version
            new_ver = self._clearance_field.clear_region_voxels(rid)
            with self._lock:
                cur_head = self._store.snapshot()
                if expected_cursor is not None:
                    self._require_cursor(cur_head, expected_cursor)
                cleared_mem = ev.clear_region_interior_memory(rid)
                if new_ver != prev_ver:
                    snap = self._store.commit_bundle(
                        cur_head.cursor,
                        clearance_field_ref=GeometryRef("clearance-field", self._geom_epoch, new_ver),
                        cause="observation",
                    )
                else:
                    snap = cur_head
        return {
            "ok": True,
            "cursor": self._cursor_dict(snap.cursor),
            "region_id": rid,
            "cleared": bool(cleared_mem or new_ver != prev_ver),
            "reason": "region_interior_cleared" if (cleared_mem or new_ver != prev_ver) else "region_interior_already_empty",
        }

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
