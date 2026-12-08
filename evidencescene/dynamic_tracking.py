"""EvidenceScene v3.4: Fast-path dynamic 3D entity tracking & intruder/hand exclusion.

Provides low-latency (< 10 ms) ROI-cropped 3D tracking, velocity estimation,
dynamic foreground intruder/hand masking, in-gripper snatch/slip detection, and
wide-workspace object re-acquisition over calibrated RGB-D observations.

Architectural ownership:
- EvidenceScene (this module) owns deterministic calibrated 3D tracking,
  intruder exclusion, appearance+geometry template matching, and explicit
  evidence verdicts (``stationary`` / ``moved`` / ``in_gripper`` /
  ``occluded_or_interfered`` / ``missing``).
- Downstream runtime/control (e.g. SIRA) owns trajectory interruption, visual
  servoing control laws, pause-for-intruder policies, and re-grasp scheduling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    ReobservationHint,
    SpatialRelationEvaluator,
    estimate_support_plane_z,
    quat_wxyz_to_rotation_matrix,
    reconstruct_entity_geometry_from_rgbd,
)
from evidencescene.spatial_state import SceneCursor

TrackingState = Literal[
    "stationary",
    "moved",
    "in_gripper",
    "occluded_or_interfered",
    "missing",
]


@dataclass(frozen=True)
class IntruderRegion3D:
    """Detected dynamic foreground intrusion (e.g. human hand/arm) distinct from robot & targets."""

    centroid_xyz_m: tuple[float, float, float]
    bounds_xyz_m: tuple[float, float, float, float, float, float]
    span_xyz_m: tuple[float, float, float]
    pixel_count: int
    camera_id: str
    approaching_entity_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class IntruderDetectionVerdict:
    """Structured receipt from fast dynamic foreground intrusion detection."""

    detected: bool
    intruders: tuple[IntruderRegion3D, ...]
    observation_ns: int | None
    sensor_clock_id: str | None
    latency_ms: float
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrackedEntityTemplate:
    """Compact 3D geometry + color signature captured when registering an entity for fast tracking."""

    entity_id: str
    anchor_xyz_m: tuple[float, float, float]
    radius_xy_m: float
    height_m: float
    support_plane_z_m: float
    mean_rgb: tuple[float, float, float]
    rgb_hist: tuple[float, ...]
    expected_point_count: int


@dataclass(frozen=True)
class EntityTrackingVerdict:
    """Five-state evidence-grounded tracking verdict for streaming disturbance-resilient control."""

    state: TrackingState
    entity_id: str
    position_xyz_m: tuple[float, float, float] | None
    displacement_from_anchor_m: float | None
    displacement_from_prev_m: float | None
    velocity_xyz_mps: tuple[float, float, float] | None
    color_similarity: float
    geometry_similarity: float
    intruder_detected: bool
    intruder_distance_m: float | None
    lost_from_gripper: bool
    needs_reobservation: bool
    reobservation_hint: ReobservationHint | None
    observation_ns: int | None
    sensor_clock_id: str | None
    freshness_status: str
    latency_ms: float
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


def _compute_rgb_histogram(rgb_pixels: np.ndarray, bins: int = 8) -> np.ndarray:
    """Compute a compact normalized 3x8 RGB channel histogram (rotation-invariant)."""
    if rgb_pixels.size == 0:
        return np.zeros(3 * bins, dtype=np.float64)
    arr = np.asarray(rgb_pixels, dtype=np.float64).reshape(-1, 3)
    hists: list[np.ndarray] = []
    for ch in range(3):
        h, _ = np.histogram(arr[:, ch], bins=bins, range=(0.0, 256.0))
        h_f = h.astype(np.float64)
        s = float(h_f.sum())
        if s > 0.0:
            h_f /= s
        hists.append(h_f)
    out = np.concatenate(hists)
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 1e-9 else out


def _color_similarity(
    hist_a: np.ndarray,
    mean_a: tuple[float, float, float],
    rgb_b: np.ndarray,
) -> float:
    """Combine RGB histogram cosine similarity and mean-color proximity in [0, 1]."""
    if rgb_b.size == 0:
        return 0.0
    hist_b = _compute_rgb_histogram(rgb_b)
    cos_sim = float(np.clip(np.dot(hist_a, hist_b), 0.0, 1.0))
    mean_b = np.mean(np.asarray(rgb_b, dtype=np.float64).reshape(-1, 3), axis=0)
    mean_dist = float(np.linalg.norm(np.asarray(mean_a, dtype=np.float64) - mean_b)) / (255.0 * np.sqrt(3.0))
    mean_sim = float(np.clip(1.0 - 1.6 * mean_dist, 0.0, 1.0))
    return float(0.60 * cos_sim + 0.40 * mean_sim)


def _geometry_similarity(
    tpl: TrackedEntityTemplate,
    cand_height_m: float,
    cand_radius_xy_m: float,
) -> float:
    """Compare candidate 3D height and XY footprint radius against template in [0, 1]."""
    h_err = abs(cand_height_m - tpl.height_m) / max(0.035, 0.45 * tpl.height_m)
    r_err = abs(cand_radius_xy_m - tpl.radius_xy_m) / max(0.030, 0.50 * tpl.radius_xy_m)
    h_sim = float(np.clip(1.0 - 0.55 * h_err, 0.0, 1.0))
    r_sim = float(np.clip(1.0 - 0.55 * r_err, 0.0, 1.0))
    return float(0.55 * h_sim + 0.45 * r_sim)


def _backproject_roi(
    view: CalibratedCameraObservation,
    u0: int,
    u1: int,
    v0: int,
    v1: int,
    *,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Back-project ONLY a cropped pixel ROI (with optional stride) to world 3D coordinates.

    Returns ``(world_pts_hw3, rgb_hw3, valid_hw, u_coords_hw, v_coords_hw)``.
    Matches ``CalibratedCameraObservation.depth_to_world()`` to floating-point precision.
    """
    h, w = view.depth_m.shape
    u0 = max(0, min(w - 1, int(u0)))
    u1 = max(u0 + 1, min(w, int(u1)))
    v0 = max(0, min(h - 1, int(v0)))
    v1 = max(v0 + 1, min(h, int(v1)))
    st = max(1, int(stride))

    z = view.depth_m[v0:v1:st, u0:u1:st]
    rgb = view.rgb[v0:v1:st, u0:u1:st]
    valid = np.isfinite(z) & (z >= view.min_depth_m) & (z <= view.max_depth_m)
    if view.valid_mask is not None:
        valid &= view.valid_mask[v0:v1:st, u0:u1:st]

    us = np.arange(u0, u1, st, dtype=np.float64)
    vs = np.arange(v0, v1, st, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    fx, fy, cx, cy = view.intrinsics_tuple
    if view.camera_convention == "opengl":
        pts_cam = np.stack([(uu - cx) * z / fx, -(vv - cy) * z / fy, -z], axis=-1)
    else:
        pts_cam = np.stack([(uu - cx) * z / fx, (vv - cy) * z / fy, z], axis=-1)
    rot = quat_wxyz_to_rotation_matrix(view.camera_quaternion_wxyz)
    trans = np.asarray(view.camera_position_m, dtype=np.float64)
    pts_w = pts_cam @ rot.T + trans
    return pts_w, rgb, valid, uu, vv


def _backproject_indexed_pixels(
    view: CalibratedCameraObservation,
    vs: np.ndarray,
    us: np.ndarray,
) -> np.ndarray:
    """Back-project a sparse 1D list of ``(v, u)`` pixel indices to ``(N, 3)`` world coordinates."""
    if len(vs) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    z = view.depth_m[vs, us].astype(np.float64)
    u_f = us.astype(np.float64)
    v_f = vs.astype(np.float64)
    fx, fy, cx, cy = view.intrinsics_tuple
    if view.camera_convention == "opengl":
        pts_cam = np.column_stack([(u_f - cx) * z / fx, -(v_f - cy) * z / fy, -z])
    else:
        pts_cam = np.column_stack([(u_f - cx) * z / fx, (v_f - cy) * z / fy, z])
    rot = quat_wxyz_to_rotation_matrix(view.camera_quaternion_wxyz)
    trans = np.asarray(view.camera_position_m, dtype=np.float64)
    return pts_cam @ rot.T + trans


def _robot_exclusion_mask(
    pts_w: np.ndarray,
    robot_ee_xyz_m: tuple[float, float, float] | None,
    *,
    ee_radius_m: float = 0.15,
    robot_base_xyz_m: tuple[float, float, float] | None = None,
    arm_points_xyz_m: Sequence[tuple[float, float, float]] = (),
    support_plane_z_m: float | None = None,
) -> np.ndarray:
    """Boolean mask of world points belonging to the known robot gripper, held payload, and upper arm."""
    n = len(pts_w)
    if n == 0 or (robot_ee_xyz_m is None and not arm_points_xyz_m):
        return np.zeros(n, dtype=bool)
    mask = np.zeros(n, dtype=bool)
    if robot_ee_xyz_m is not None:
        ex, ey, ez = float(robot_ee_xyz_m[0]), float(robot_ee_xyz_m[1]), float(robot_ee_xyz_m[2])
        r_xy = np.hypot(pts_w[:, 0] - ex, pts_w[:, 1] - ey)
        # Gripper + held payload cylinder (extends 8cm below TCP for grasped vessels) + wrist/forearm cone
        mask |= (r_xy <= ee_radius_m) & (pts_w[:, 2] >= ez - 0.085)
        mask |= (r_xy <= ee_radius_m + 0.12) & (pts_w[:, 2] >= ez + 0.10)
        # Optional 3D capsule from wrist back to robot base (excludes elbow/upper arm links!)
        if robot_base_xyz_m is not None:
            p0 = np.array([ex, ey, ez + 0.12], dtype=np.float64)
            p1 = np.array(
                [float(robot_base_xyz_m[0]), float(robot_base_xyz_m[1]), float(robot_base_xyz_m[2]) + 0.40],
                dtype=np.float64,
            )
            seg = p1 - p0
            seg_len2 = float(np.dot(seg, seg))
            if seg_len2 > 1e-6:
                t = np.clip(((pts_w - p0) @ seg) / seg_len2, 0.0, 1.0)
                closest = p0[None, :] + t[:, None] * seg[None, :]
                dist_cap = np.linalg.norm(pts_w - closest, axis=1)
                mask |= (dist_cap <= 0.18) & (pts_w[:, 2] >= min(ez, float(robot_base_xyz_m[2])) + 0.06)
        elif support_plane_z_m is not None:
            # Exclude high overhead upper-arm links well above the tabletop manipulation envelope
            mask |= pts_w[:, 2] >= float(support_plane_z_m) + 0.30
    for ap in arm_points_xyz_m:
        ax, ay, az = float(ap[0]), float(ap[1]), float(ap[2])
        mask |= np.linalg.norm(pts_w - np.array([ax, ay, az], dtype=np.float64), axis=1) <= 0.14
    return mask


class DynamicEntityTracker:
    """Low-latency (< 10 ms) ROI 3D tracker & dynamic intruder/hand detector for EvidenceScene v3.4."""

    def __init__(
        self,
        *,
        runtime: Any | None = None,
        workspace_bounds_xy_m: tuple[float, float, float, float] = (-0.50, 0.50, -0.50, 0.50),
        support_plane_z_m: float = 0.0,
        robot_base_xyz_m: tuple[float, float, float] | None = None,
        moved_threshold_m: float = 0.015,
        intruder_depth_jump_m: float = 0.045,
        intruder_min_pixels_fullres: int = 80,
        intruder_min_span_m: float = 0.055,
    ) -> None:
        self._runtime = runtime
        self.workspace_bounds_xy_m = tuple(float(v) for v in workspace_bounds_xy_m)
        self.support_plane_z_m = float(support_plane_z_m)
        self.robot_base_xyz_m = tuple(float(v) for v in robot_base_xyz_m) if robot_base_xyz_m is not None else None
        self.moved_threshold_m = float(moved_threshold_m)
        self.intruder_depth_jump_m = float(intruder_depth_jump_m)
        self.intruder_min_pixels_fullres = int(intruder_min_pixels_fullres)
        self.intruder_min_span_m = float(intruder_min_span_m)

        # Static camera baselines: cam_id -> (ref_depth_hw, cam_pos_3, cam_quat_4)
        self._ref_depths: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._templates: dict[str, TrackedEntityTemplate] = {}
        self._last_xyz: dict[str, tuple[float, float, float]] = {}
        self._last_ns: dict[str, int | None] = {}
        self._last_state: dict[str, TrackingState] = {}
        self._last_intruder_masks: dict[str, np.ndarray] = {}

    def track_step(self, frames: Sequence[Any], **kwargs: Any) -> Any:
        """Forward to ``EvidenceSceneRuntime.track_step`` when attached to a v4 runtime."""
        if self._runtime is None:
            raise RuntimeError("DynamicEntityTracker.track_step requires attaching an EvidenceSceneRuntime via runtime=...")
        return self._runtime.track_step(frames, **kwargs)

    def get_entity_track(self, entity_id: str, **kwargs: Any) -> Any:
        """Forward to ``EvidenceSceneRuntime.get_entity_track`` when attached to a v4 runtime."""
        if self._runtime is None:
            raise RuntimeError("DynamicEntityTracker.get_entity_track requires attaching an EvidenceSceneRuntime via runtime=...")
        return self._runtime.get_entity_track(entity_id, **kwargs)

    @property
    def tracked_entity_ids(self) -> tuple[str, ...]:
        return tuple(self._templates.keys())

    def get_template(self, entity_id: str) -> TrackedEntityTemplate | None:
        return self._templates.get(entity_id)

    def get_last_position(self, entity_id: str) -> tuple[float, float, float] | None:
        return self._last_xyz.get(entity_id)

    def update_static_background(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        exclude_mask_by_camera: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        """Capture or refresh static-camera reference depth buffers for dynamic intruder detection."""
        for cam_id, view in views.items():
            if view.camera_role != "static":
                continue
            d = np.array(view.depth_m, dtype=np.float64, copy=True)
            pos = np.asarray(view.camera_position_m, dtype=np.float64).copy()
            quat = np.asarray(view.camera_quaternion_wxyz, dtype=np.float64).copy()
            if (
                exclude_mask_by_camera is not None
                and cam_id in exclude_mask_by_camera
                and cam_id in self._ref_depths
                and self._ref_depths[cam_id][0].shape == d.shape
            ):
                ex = np.asarray(exclude_mask_by_camera[cam_id], dtype=bool)
                d[ex] = self._ref_depths[cam_id][0][ex]
            self._ref_depths[cam_id] = (d, pos, quat)

    def register_entity(
        self,
        entity_id: str,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        anchor_xyz_m: tuple[float, float, float],
        support_plane_z_m: float | None = None,
        radius_hint_m: float = 0.085,
        height_hint_m: float | None = None,
        robot_ee_xyz_m: tuple[float, float, float] | None = None,
    ) -> TrackedEntityTemplate | None:
        """Register an entity template from a fast ROI crop around ``anchor_xyz_m``."""
        if not self._ref_depths:
            self.update_static_background(views)
        sup_z = float(self.support_plane_z_m if support_plane_z_m is None else support_plane_z_m)
        self.support_plane_z_m = sup_z
        ax, ay, az = (float(anchor_xyz_m[0]), float(anchor_xyz_m[1]), float(anchor_xyz_m[2]))

        all_pts: list[np.ndarray] = []
        all_rgb: list[np.ndarray] = []
        obs_ns: int | None = None
        for view in views.values():
            if obs_ns is None:
                obs_ns = view.observation_ns
            proj = view.project_world_to_pixel((ax, ay, az))
            if proj is None:
                continue
            u, v, z_cam = proj
            fx, fy, _, _ = view.intrinsics_tuple
            r_px_u = int(np.ceil(fx * (radius_hint_m + 0.03) / max(0.15, z_cam))) + 4
            r_px_v = int(np.ceil(fy * (radius_hint_m + 0.03) / max(0.15, z_cam))) + 4
            pts_w, rgb_roi, valid, _, _ = _backproject_roi(
                view, int(u) - r_px_u, int(u) + r_px_u + 1, int(v) - r_px_v, int(v) + r_px_v + 1, stride=1
            )
            if not valid.any():
                continue
            pts = pts_w[valid]
            rgbs = rgb_roi[valid]
            rob_mask = _robot_exclusion_mask(pts, robot_ee_xyz_m)
            d_xy = np.hypot(pts[:, 0] - ax, pts[:, 1] - ay)
            sel = (~rob_mask) & (d_xy <= radius_hint_m) & (pts[:, 2] >= sup_z + 0.008) & (pts[:, 2] <= sup_z + 0.35)
            if sel.any():
                all_pts.append(pts[sel])
                all_rgb.append(rgbs[sel])

        if not all_pts:
            # Fallback geometric template when entity is temporarily sparse
            tpl = TrackedEntityTemplate(
                entity_id=entity_id,
                anchor_xyz_m=(ax, ay, az),
                radius_xy_m=float(max(0.025, min(0.08, radius_hint_m))),
                height_m=float(height_hint_m if height_hint_m is not None else max(0.03, az - sup_z)),
                support_plane_z_m=sup_z,
                mean_rgb=(128.0, 128.0, 128.0),
                rgb_hist=tuple(float(v) for v in np.zeros(24, dtype=np.float64)),
                expected_point_count=0,
            )
            self._templates[entity_id] = tpl
            self._last_xyz[entity_id] = (ax, ay, az)
            self._last_ns[entity_id] = obs_ns
            self._last_state[entity_id] = "stationary"
            return tpl

        pts_cat = np.vstack(all_pts)
        rgb_cat = np.vstack(all_rgb)
        cx = float(np.median(pts_cat[:, 0]))
        cy = float(np.median(pts_cat[:, 1]))
        top_z = float(np.percentile(pts_cat[:, 2], 92))
        height_m = float(height_hint_m if height_hint_m is not None else max(0.015, top_z - sup_z))
        r_est = float(np.percentile(np.hypot(pts_cat[:, 0] - cx, pts_cat[:, 1] - cy), 88))
        r_est = float(np.clip(r_est, 0.020, 0.14))
        mean_rgb_arr = np.mean(rgb_cat.astype(np.float64), axis=0)
        hist = _compute_rgb_histogram(rgb_cat)

        tpl = TrackedEntityTemplate(
            entity_id=entity_id,
            anchor_xyz_m=(cx, cy, top_z),
            radius_xy_m=r_est,
            height_m=height_m,
            support_plane_z_m=sup_z,
            mean_rgb=(float(mean_rgb_arr[0]), float(mean_rgb_arr[1]), float(mean_rgb_arr[2])),
            rgb_hist=tuple(float(v) for v in hist),
            expected_point_count=int(len(pts_cat)),
        )
        self._templates[entity_id] = tpl
        self._last_xyz[entity_id] = (cx, cy, top_z)
        self._last_ns[entity_id] = obs_ns
        self._last_state[entity_id] = "stationary"
        return tpl

    def register_from_evaluator(
        self,
        evaluator: SpatialRelationEvaluator,
        entity_ids: Sequence[str],
        *,
        cursor: SceneCursor | None = None,
        robot_ee_xyz_m: tuple[float, float, float] | None = None,
    ) -> dict[str, TrackedEntityTemplate]:
        """Seed dynamic tracker templates directly from a registered SpatialRelationEvaluator."""
        rec = evaluator._resolve_record(cursor)
        if rec is None:
            return {}
        self.update_static_background(rec.views)
        primary_cam = evaluator._select_primary_camera(rec)
        first_region = next(iter(rec.snapshot.regions.values()), None)
        support_z = (
            float(first_region.support_plane_z_m)
            if first_region is not None
            else float(
                estimate_support_plane_z(
                    rec.views[primary_cam].depth_to_world()[rec.views[primary_cam].effective_valid_mask()],
                    workspace_xy=evaluator._workspace_bounds_xy_m,
                    open_backdrop=bool(getattr(rec.views[primary_cam], "far_plane_is_free_space", False)),
                )
            )
        )
        self.support_plane_z_m = support_z
        out: dict[str, TrackedEntityTemplate] = {}
        for eid in entity_ids:
            bound = rec.snapshot.bound_entities.get(eid)
            if bound is None:
                continue
            geom, _ = reconstruct_entity_geometry_from_rgbd(
                list(rec.views.values()),
                entity_id=eid,
                seed_world_xyz_m=bound.world_xyz_m,
                support_plane_z_m=support_z,
                search_radius_m=0.14,
                pitch_m=0.003,
            )
            if geom is not None:
                r_hint = float(np.clip(0.55 * max(geom.major_length_m, geom.minor_width_m) + 0.015, 0.04, 0.13))
                tpl = self.register_entity(
                    eid,
                    rec.views,
                    anchor_xyz_m=geom.top_centroid_xyz_m,
                    support_plane_z_m=geom.support_plane_z_m,
                    radius_hint_m=r_hint,
                    height_hint_m=geom.height_m,
                    robot_ee_xyz_m=robot_ee_xyz_m,
                )
            else:
                tpl = self.register_entity(
                    eid,
                    rec.views,
                    anchor_xyz_m=bound.world_xyz_m,
                    support_plane_z_m=support_z,
                    robot_ee_xyz_m=robot_ee_xyz_m,
                )
            if tpl is not None:
                out[eid] = tpl
        return out

    def _matches_any_template_surface(
        self,
        pts_w: np.ndarray,
        rgb_pts: np.ndarray,
    ) -> bool:
        """Return True if a foreground-delta cluster is a shifted/relocated tracked object."""
        if not self._templates or len(pts_w) < 6:
            return False
        top_z = float(np.percentile(pts_w[:, 2], 92))
        span_x = float(np.percentile(pts_w[:, 0], 95) - np.percentile(pts_w[:, 0], 5))
        span_y = float(np.percentile(pts_w[:, 1], 95) - np.percentile(pts_w[:, 1], 5))
        cand_r = 0.5 * max(span_x, span_y)
        for tpl in self._templates.values():
            cand_h = max(0.010, top_z - tpl.support_plane_z_m)
            # Reject hovering hands/arms strictly taller than the object's table-resting top or much wider
            if top_z > tpl.support_plane_z_m + tpl.height_m + 0.040:
                continue
            if cand_r > max(0.14, 1.9 * tpl.radius_xy_m):
                continue
            # Match height + color (partial-overlap delta slivers can be narrower than full radius)
            h_err = abs(cand_h - tpl.height_m) / max(0.030, 0.40 * tpl.height_m)
            csim = _color_similarity(np.asarray(tpl.rgb_hist, dtype=np.float64), tpl.mean_rgb, rgb_pts)
            if h_err <= 0.75 and csim >= 0.55:
                return True
        return False

    def detect_dynamic_intruders(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        robot_ee_xyz_m: tuple[float, float, float] | None = None,
        robot_exclusion_radius_m: float = 0.13,
        robot_arm_points_xyz_m: Sequence[tuple[float, float, float]] = (),
        stride: int = 2,
    ) -> IntruderDetectionVerdict:
        """Detect sudden foreground intrusions (e.g. human hands/arms) via fast strided depth diff."""
        t0 = time.perf_counter()
        intruders: list[IntruderRegion3D] = []
        intruder_masks: dict[str, np.ndarray] = {}
        obs_ns: int | None = None
        clock_id: str | None = None
        st = max(1, int(stride))
        x_lo, x_hi, y_lo, y_hi = self.workspace_bounds_xy_m

        for cam_id, view in views.items():
            if obs_ns is None:
                obs_ns = view.observation_ns
                clock_id = view.sensor_clock_id
            h, w = view.depth_m.shape
            full_mask = np.zeros((h, w), dtype=bool)
            intruder_masks[cam_id] = full_mask

            if view.camera_role != "static" or cam_id not in self._ref_depths:
                continue
            ref_d, ref_pos, ref_quat = self._ref_depths[cam_id]
            if ref_d.shape != (h, w):
                continue
            # Ensure camera has not moved since baseline
            if float(np.linalg.norm(np.asarray(view.camera_position_m) - ref_pos)) > 0.005:
                continue
            if abs(float(np.dot(np.asarray(view.camera_quaternion_wxyz), ref_quat))) < 0.9995:
                continue

            cur_s = view.depth_m[::st, ::st]
            ref_s = ref_d[::st, ::st]
            val_s = (
                np.isfinite(cur_s)
                & np.isfinite(ref_s)
                & (cur_s >= view.min_depth_m)
                & (cur_s <= view.max_depth_m)
                & (ref_s >= view.min_depth_m)
                & (ref_s <= view.max_depth_m)
            )
            if view.valid_mask is not None:
                val_s &= view.valid_mask[::st, ::st]

            # Foreground intrusion: depth jumped significantly closer to camera than static baseline
            fg_s = val_s & ((ref_s - cur_s) >= self.intruder_depth_jump_m)
            min_pts_strided = max(8, self.intruder_min_pixels_fullres // (st * st))
            if int(fg_s.sum()) < min_pts_strided:
                continue

            lbl, n_comp = ndimage.label(fg_s)
            for k in range(1, n_comp + 1):
                comp = lbl == k
                cnt_s = int(comp.sum())
                if cnt_s < min_pts_strided:
                    continue
                sv, su = np.where(comp)
                vs = sv * st
                us = su * st
                pts_w = _backproject_indexed_pixels(view, vs, us)
                # Filter to workspace XY and remove known robot arm/gripper
                in_ws = (
                    (pts_w[:, 0] >= x_lo - 0.15)
                    & (pts_w[:, 0] <= x_hi + 0.15)
                    & (pts_w[:, 1] >= y_lo - 0.15)
                    & (pts_w[:, 1] <= y_hi + 0.15)
                    & (pts_w[:, 2] >= self.support_plane_z_m + 0.010)
                )
                rob_m = _robot_exclusion_mask(
                    pts_w,
                    robot_ee_xyz_m,
                    ee_radius_m=robot_exclusion_radius_m,
                    robot_base_xyz_m=self.robot_base_xyz_m,
                    arm_points_xyz_m=robot_arm_points_xyz_m,
                    support_plane_z_m=self.support_plane_z_m,
                )
                keep = in_ws & (~rob_m)
                if int(keep.sum()) < min_pts_strided:
                    continue
                pts_k = pts_w[keep]
                rgb_k = view.rgb[vs[keep], us[keep]]

                # Do NOT misclassify a relocated tracked object resting on the table as a human intruder!
                if self._matches_any_template_surface(pts_k, rgb_k):
                    continue

                bmin = np.percentile(pts_k, 5, axis=0)
                bmax = np.percentile(pts_k, 95, axis=0)
                span = bmax - bmin
                if float(np.max(span)) < self.intruder_min_span_m:
                    continue

                cent = tuple(float(v) for v in np.median(pts_k, axis=0))
                approaching = tuple(
                    eid
                    for eid, exyz in self._last_xyz.items()
                    if float(np.min(np.linalg.norm(pts_k - np.asarray(exyz, dtype=np.float64), axis=1))) <= 0.12
                )
                intruders.append(
                    IntruderRegion3D(
                        centroid_xyz_m=cent,
                        bounds_xyz_m=(
                            float(bmin[0]),
                            float(bmax[0]),
                            float(bmin[1]),
                            float(bmax[1]),
                            float(bmin[2]),
                            float(bmax[2]),
                        ),
                        span_xyz_m=(float(span[0]), float(span[1]), float(span[2])),
                        pixel_count=int(keep.sum()) * st * st,
                        camera_id=cam_id,
                        approaching_entity_ids=approaching,
                    )
                )
                # Paint strided intruder mask back to full-res mask (dilated by stride)
                for dv in range(st):
                    for du in range(st):
                        vv = np.clip(vs[keep] + dv, 0, h - 1)
                        uu = np.clip(us[keep] + du, 0, w - 1)
                        full_mask[vv, uu] = True

        self._last_intruder_masks = intruder_masks
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return IntruderDetectionVerdict(
            detected=bool(intruders),
            intruders=tuple(intruders),
            observation_ns=obs_ns,
            sensor_clock_id=clock_id,
            latency_ms=float(latency_ms),
            reason="dynamic_intruder_detected" if intruders else "clear",
            metrics={
                "intruder_count": len(intruders),
                "total_intruder_pixels": int(sum(r.pixel_count for r in intruders)),
            },
        )

    def _find_best_match_in_roi(
        self,
        tpl: TrackedEntityTemplate,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        center_xyz_m: tuple[float, float, float],
        search_radius_m: float,
        stride: int,
        robot_ee_xyz_m: tuple[float, float, float] | None,
        robot_arm_points_xyz_m: Sequence[tuple[float, float, float]],
        min_color_sim: float,
        min_geom_sim: float,
    ) -> tuple[tuple[float, float, float], float, float, int] | None:
        """Search a fast 2D-projected ROI across views for the best template-matching 3D object cluster."""
        cx_s, cy_s, cz_s = center_xyz_m
        sup_z = tpl.support_plane_z_m
        hist_tpl = np.asarray(tpl.rgb_hist, dtype=np.float64)
        best: tuple[float, tuple[float, float, float], float, float, int] | None = None

        for cam_id, view in views.items():
            proj = view.project_world_to_pixel((cx_s, cy_s, cz_s))
            if proj is None:
                continue
            u, v, z_cam = proj
            fx, fy, _, _ = view.intrinsics_tuple
            r_px_u = int(np.ceil(fx * search_radius_m / max(0.15, z_cam))) + 4
            r_px_v = int(np.ceil(fy * search_radius_m / max(0.15, z_cam))) + 4
            u0, u1 = max(0, int(u) - r_px_u), min(view.image_width, int(u) + r_px_u + 1)
            v0, v1 = max(0, int(v) - r_px_v), min(view.image_height, int(v) + r_px_v + 1)
            if u1 <= u0 + 2 or v1 <= v0 + 2:
                continue

            pts_w, rgb_roi, valid, _, _ = _backproject_roi(view, u0, u1, v0, v1, stride=stride)
            if not valid.any():
                continue
            if cam_id in self._last_intruder_masks and self._last_intruder_masks[cam_id].shape == view.depth_m.shape:
                imask = self._last_intruder_masks[cam_id][v0:v1:stride, u0:u1:stride]
                valid = valid & (~imask)
            if not valid.any():
                continue

            # Filter to elevated object surface inside search cylinder, excluding robot arm
            r_xy = np.hypot(pts_w[..., 0] - cx_s, pts_w[..., 1] - cy_s)
            fg = (
                valid
                & (r_xy <= search_radius_m)
                & (pts_w[..., 2] >= sup_z + 0.008)
                & (pts_w[..., 2] <= sup_z + max(0.28, tpl.height_m + 0.12))
            )
            if robot_ee_xyz_m is not None or robot_arm_points_xyz_m:
                fg_v, fg_u = np.where(fg)
                if len(fg_v) > 0:
                    rob = _robot_exclusion_mask(
                        pts_w[fg_v, fg_u],
                        robot_ee_xyz_m,
                        arm_points_xyz_m=robot_arm_points_xyz_m,
                    )
                    if rob.any():
                        fg[fg_v[rob], fg_u[rob]] = False
            if int(fg.sum()) < max(5, 16 // (stride * stride)):
                continue

            lbl, n_comp = ndimage.label(fg)
            for k in range(1, n_comp + 1):
                comp = lbl == k
                cnt = int(comp.sum())
                if cnt < max(5, 16 // (stride * stride)):
                    continue
                pts_c = pts_w[comp]
                rgb_c = rgb_roi[comp]
                # Reject oversized merged table/cabinet fixtures
                top_z = float(np.percentile(pts_c[:, 2], 92))
                cx = float(np.median(pts_c[:, 0]))
                cy = float(np.median(pts_c[:, 1]))
                cand_r = float(np.percentile(np.hypot(pts_c[:, 0] - cx, pts_c[:, 1] - cy), 88))
                cand_h = max(0.010, top_z - sup_z)
                if cand_r > max(0.16, 2.2 * tpl.radius_xy_m):
                    continue
                gsim = _geometry_similarity(tpl, cand_h, cand_r)
                if gsim < min_geom_sim:
                    continue
                csim = _color_similarity(hist_tpl, tpl.mean_rgb, rgb_c)
                if csim < min_color_sim:
                    continue
                # Slight proximity preference breaks ties between identical copies
                dist_pen = min(0.15, 0.20 * float(np.hypot(cx - cx_s, cy - cy_s)))
                score = 0.55 * csim + 0.45 * gsim - dist_pen
                if best is None or score > best[0]:
                    best = (score, (cx, cy, top_z), csim, gsim, cnt * stride * stride)

        if best is None:
            return None
        return (best[1], best[2], best[3], best[4])

    def mark_in_gripper(self, entity_id: str, ee_xyz_m: tuple[float, float, float], *, observation_ns: int | None = None) -> None:
        """Explicitly record that SIRA has grasped ``entity_id`` so anti-snatch monitoring activates."""
        if entity_id in self._templates:
            self._last_state[entity_id] = "in_gripper"
            self._last_xyz[entity_id] = (float(ee_xyz_m[0]), float(ee_xyz_m[1]), float(ee_xyz_m[2]))
            if observation_ns is not None:
                self._last_ns[entity_id] = observation_ns

    def mark_released(self, entity_id: str) -> None:
        """Clear ``in_gripper`` state after release or snatch/slip abort so visual re-acquisition runs."""
        if entity_id in self._templates and self._last_state.get(entity_id) == "in_gripper":
            self._last_state[entity_id] = "missing"

    def track_entity_fast(
        self,
        entity_id: str,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        robot_ee_xyz_m: tuple[float, float, float] | None = None,
        robot_arm_points_xyz_m: Sequence[tuple[float, float, float]] = (),
        gripper_width_m: float | None = None,
        min_grasp_width_m: float = 0.0025,
        search_radius_m: float = 0.16,
        wide_reacquire_radius_m: float = 0.45,
        intruder_verdict: IntruderDetectionVerdict | None = None,
        decision_ns: int | None = None,
        maximum_age_ns: int | None = None,
    ) -> EntityTrackingVerdict:
        """Fast-path (< 10 ms) 3D entity tracking with intruder exclusion and snatch detection."""
        t0 = time.perf_counter()
        obs_ns: int | None = None
        clock_id: str | None = None
        for v in views.values():
            obs_ns = v.observation_ns
            clock_id = v.sensor_clock_id
            break

        freshness = "fresh"
        if decision_ns is not None and maximum_age_ns is not None and obs_ns is not None:
            if (decision_ns - obs_ns) > maximum_age_ns:
                freshness = "stale"

        tpl = self._templates.get(entity_id)
        if tpl is None:
            return EntityTrackingVerdict(
                state="missing",
                entity_id=entity_id,
                position_xyz_m=None,
                displacement_from_anchor_m=None,
                displacement_from_prev_m=None,
                velocity_xyz_mps=None,
                color_similarity=0.0,
                geometry_similarity=0.0,
                intruder_detected=False,
                intruder_distance_m=None,
                lost_from_gripper=False,
                needs_reobservation=True,
                reobservation_hint=None,
                observation_ns=obs_ns,
                sensor_clock_id=clock_id,
                freshness_status=freshness,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason="entity_not_registered_for_dynamic_tracking",
            )

        intr = (
            intruder_verdict
            if intruder_verdict is not None
            else self.detect_dynamic_intruders(
                views,
                robot_ee_xyz_m=robot_ee_xyz_m,
                robot_arm_points_xyz_m=robot_arm_points_xyz_m,
            )
        )
        prev_xyz = self._last_xyz.get(entity_id, tpl.anchor_xyz_m)
        prev_ns = self._last_ns.get(entity_id)
        was_in_gripper = self._last_state.get(entity_id) == "in_gripper"

        intr_dist: float | None = None
        if intr.intruders:
            intr_dist = float(
                min(
                    np.linalg.norm(np.asarray(reg.centroid_xyz_m) - np.asarray(prev_xyz))
                    for reg in intr.intruders
                )
            )

        # 1. Proprioceptive + in-gripper check (including anti-snatch detection!)
        lost_from_gripper = False
        if was_in_gripper:
            if gripper_width_m is not None and float(gripper_width_m) < min_grasp_width_m:
                # Object was snatched or slipped out of the moving gripper!
                lost_from_gripper = True
            else:
                cur_pos = (
                    (float(robot_ee_xyz_m[0]), float(robot_ee_xyz_m[1]), float(robot_ee_xyz_m[2]))
                    if robot_ee_xyz_m is not None
                    else prev_xyz
                )
                vel = self._compute_velocity(prev_xyz, cur_pos, prev_ns, obs_ns)
                disp_anchor = float(np.linalg.norm(np.asarray(cur_pos) - np.asarray(tpl.anchor_xyz_m)))
                disp_prev = float(np.linalg.norm(np.asarray(cur_pos) - np.asarray(prev_xyz)))
                self._last_xyz[entity_id] = cur_pos
                self._last_ns[entity_id] = obs_ns
                self._last_state[entity_id] = "in_gripper"
                return EntityTrackingVerdict(
                    state="in_gripper",
                    entity_id=entity_id,
                    position_xyz_m=cur_pos,
                    displacement_from_anchor_m=disp_anchor,
                    displacement_from_prev_m=disp_prev,
                    velocity_xyz_mps=vel,
                    color_similarity=1.0,
                    geometry_similarity=1.0,
                    intruder_detected=intr.detected,
                    intruder_distance_m=intr_dist,
                    lost_from_gripper=False,
                    needs_reobservation=False,
                    reobservation_hint=None,
                    observation_ns=obs_ns,
                    sensor_clock_id=clock_id,
                    freshness_status=freshness,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    reason="entity_held_in_gripper",
                )

        # 2. Fast local ROI search around last known pose (skip if just snatched from midair gripper)
        local_match = None
        if not lost_from_gripper:
            local_match = self._find_best_match_in_roi(
                tpl,
                views,
                center_xyz_m=prev_xyz,
                search_radius_m=search_radius_m,
                stride=1,
                robot_ee_xyz_m=robot_ee_xyz_m,
                robot_arm_points_xyz_m=robot_arm_points_xyz_m,
                min_color_sim=0.45,
                min_geom_sim=0.45,
            )

        if local_match is not None:
            new_xyz, csim, gsim, npts = local_match
            disp_anchor = float(np.linalg.norm(np.asarray(new_xyz[:2]) - np.asarray(tpl.anchor_xyz_m[:2])))
            disp_prev = float(np.linalg.norm(np.asarray(new_xyz[:2]) - np.asarray(prev_xyz[:2])))
            vel = self._compute_velocity(prev_xyz, new_xyz, prev_ns, obs_ns)
            state: TrackingState = "moved" if disp_anchor >= self.moved_threshold_m else "stationary"
            self._last_xyz[entity_id] = new_xyz
            self._last_ns[entity_id] = obs_ns
            self._last_state[entity_id] = state
            return EntityTrackingVerdict(
                state=state,
                entity_id=entity_id,
                position_xyz_m=new_xyz,
                displacement_from_anchor_m=disp_anchor,
                displacement_from_prev_m=disp_prev,
                velocity_xyz_mps=vel,
                color_similarity=csim,
                geometry_similarity=gsim,
                intruder_detected=intr.detected,
                intruder_distance_m=intr_dist,
                lost_from_gripper=False,
                needs_reobservation=False,
                reobservation_hint=None,
                observation_ns=obs_ns,
                sensor_clock_id=clock_id,
                freshness_status=freshness,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason="entity_moved_in_local_roi" if state == "moved" else "entity_stationary",
                metrics={"matched_points": npts, "search_mode": "local_roi"},
            )

        # 3. Wide workspace re-acquisition (when pushed far away or snatched & set down elsewhere!)
        ws_cx = 0.5 * (self.workspace_bounds_xy_m[0] + self.workspace_bounds_xy_m[1])
        ws_cy = 0.5 * (self.workspace_bounds_xy_m[2] + self.workspace_bounds_xy_m[3])
        wide_match = self._find_best_match_in_roi(
            tpl,
            views,
            center_xyz_m=(ws_cx, ws_cy, tpl.support_plane_z_m + tpl.height_m),
            search_radius_m=wide_reacquire_radius_m,
            stride=2,
            robot_ee_xyz_m=robot_ee_xyz_m,
            robot_arm_points_xyz_m=robot_arm_points_xyz_m,
            min_color_sim=0.55,
            min_geom_sim=0.50,
        )
        if wide_match is not None:
            new_xyz, csim, gsim, npts = wide_match
            disp_anchor = float(np.linalg.norm(np.asarray(new_xyz[:2]) - np.asarray(tpl.anchor_xyz_m[:2])))
            disp_prev = float(np.linalg.norm(np.asarray(new_xyz[:2]) - np.asarray(prev_xyz[:2])))
            vel = self._compute_velocity(prev_xyz, new_xyz, prev_ns, obs_ns)
            self._last_xyz[entity_id] = new_xyz
            self._last_ns[entity_id] = obs_ns
            self._last_state[entity_id] = "moved"
            return EntityTrackingVerdict(
                state="moved",
                entity_id=entity_id,
                position_xyz_m=new_xyz,
                displacement_from_anchor_m=disp_anchor,
                displacement_from_prev_m=disp_prev,
                velocity_xyz_mps=vel,
                color_similarity=csim,
                geometry_similarity=gsim,
                intruder_detected=intr.detected,
                intruder_distance_m=intr_dist,
                lost_from_gripper=lost_from_gripper,
                needs_reobservation=False,
                reobservation_hint=None,
                observation_ns=obs_ns,
                sensor_clock_id=clock_id,
                freshness_status=freshness,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason=(
                    "object_lost_from_gripper_reacquired_on_surface"
                    if lost_from_gripper
                    else "entity_reacquired_across_workspace"
                ),
                metrics={"matched_points": npts, "search_mode": "wide_reacquire"},
            )

        # 4. Honest abstention: if an active dynamic intruder is in the workspace while the object
        # cannot be found, treat as occluded_or_interfered (the hand may be holding/hiding it at a new spot!).
        interfered = bool(intr.detected)
        final_state: TrackingState = "occluded_or_interfered" if interfered else "missing"
        self._last_state[entity_id] = final_state
        hint = ReobservationHint(
            missing_evidence=(f"dynamic_track:{entity_id}",),
            target_entity_id=entity_id,
            region_id=None,
            recommended_camera_role="mobile",
            recommended_camera_id=None,
            recommended_viewpoint_xyz_m=(
                float(prev_xyz[0]),
                float(prev_xyz[1]),
                float(max(prev_xyz[2] + 0.22, tpl.support_plane_z_m + 0.28)),
            ),
            reason=(
                "Wait for dynamic intruder to clear and re-observe entity."
                if interfered
                else "Entity not found in workspace; widen view or re-observe."
            ),
        )
        return EntityTrackingVerdict(
            state=final_state,
            entity_id=entity_id,
            position_xyz_m=None,
            displacement_from_anchor_m=None,
            displacement_from_prev_m=None,
            velocity_xyz_mps=None,
            color_similarity=0.0,
            geometry_similarity=0.0,
            intruder_detected=intr.detected,
            intruder_distance_m=intr_dist,
            lost_from_gripper=lost_from_gripper,
            needs_reobservation=True,
            reobservation_hint=hint,
            observation_ns=obs_ns,
            sensor_clock_id=clock_id,
            freshness_status=freshness,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            reason=(
                "object_lost_from_gripper_during_intruder_interference"
                if (lost_from_gripper and interfered)
                else (
                    "entity_occluded_by_dynamic_intruder"
                    if interfered
                    else (
                        "object_lost_from_gripper_not_found_in_workspace"
                        if lost_from_gripper
                        else "entity_missing_from_workspace"
                    )
                )
            ),
        )

    @staticmethod
    def _compute_velocity(
        prev_xyz: tuple[float, float, float],
        cur_xyz: tuple[float, float, float],
        prev_ns: int | None,
        cur_ns: int | None,
    ) -> tuple[float, float, float] | None:
        if prev_ns is None or cur_ns is None or cur_ns <= prev_ns:
            return None
        dt = float(cur_ns - prev_ns) * 1e-9
        if dt <= 1e-6:
            return None
        return (
            float((cur_xyz[0] - prev_xyz[0]) / dt),
            float((cur_xyz[1] - prev_xyz[1]) / dt),
            float((cur_xyz[2] - prev_xyz[2]) / dt),
        )


__all__ = [
    "DynamicEntityTracker",
    "EntityTrackingVerdict",
    "IntruderDetectionVerdict",
    "IntruderRegion3D",
    "TrackedEntityTemplate",
    "TrackingState",
]
