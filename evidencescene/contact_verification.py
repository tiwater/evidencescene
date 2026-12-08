"""Read-only cross-modal spatial contact verification (`evidencescene.contact_verification.v1`).

Cross-checks proprioceptive or force/torque contact receipts reported by an external robot host
against EvidenceScene's measured 3D surfaces and calibrated depth-ray visibility.

Ownership invariants:
- Strictly read-only: never issues actuation commands and never mutates `SceneStore` state.
- Zero state fabrication: contacts in occluded or uninspected regions report
  `observability="unknown"` and `verdict="unobserved_occlusion_contact"` rather than
  inventing unobserved surfaces.
- Hardware safety boundary: `hardware_approval` is unconditionally `False`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.spatial.transform as st

from evidencescene.spatial_state import RevisionConflict, SceneCursor, SpatialSnapshot

CONTACT_VERIFICATION_CONTRACT_VERSION = "evidencescene.contact_verification.v1"

VALID_POST_STOP_STATES = frozenset(
    {
        "free_space",
        "sustained_preload",
        "unloaded_kissing",
        "contact_lost",
        "hard_guard_aborted",
    }
)

ACTIVE_CONTACT_STATES = frozenset(
    {
        "sustained_preload",
        "unloaded_kissing",
        "hard_guard_aborted",
    }
)


def _unit_vec3(vec: Sequence[float] | None) -> np.ndarray | None:
    if vec is None or len(vec) != 3:
        return None
    arr = np.asarray([float(vec[0]), float(vec[1]), float(vec[2])], dtype=np.float64)
    if not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        return None
    return arr / norm


def _cursor_to_dict(cursor: SceneCursor | None) -> dict[str, Any] | None:
    if cursor is None:
        return None
    return {
        "scene_id": str(cursor.scene_id),
        "epoch": int(cursor.epoch),
        "revision": int(cursor.revision),
    }


def _check_expected_cursor(
    actual: SceneCursor,
    expected: SceneCursor | Mapping[str, Any] | None,
) -> None:
    if expected is None:
        return
    if isinstance(expected, SceneCursor):
        exp_scene, exp_epoch, exp_rev = expected.scene_id, expected.epoch, expected.revision
    elif isinstance(expected, Mapping):
        exp_scene = str(expected.get("scene_id", actual.scene_id))
        exp_epoch = int(expected["epoch"])
        exp_rev = int(expected["revision"])
    else:
        raise TypeError("expected_cursor must be a SceneCursor or mapping")
    if (str(actual.scene_id), int(actual.epoch), int(actual.revision)) != (
        str(exp_scene),
        int(exp_epoch),
        int(exp_rev),
    ):
        raise RevisionConflict(
            f"Contact verification cursor mismatch: expected ({exp_scene}, {exp_epoch}, {exp_rev}), "
            f"current ({actual.scene_id}, {actual.epoch}, {actual.revision})",
            cursor=actual,
        )


@dataclass(frozen=True)
class CalibratedDepthRayView:
    """Lightweight calibrated depth frame for 3D free-space vs occlusion ray checks."""

    camera_id: str
    depth_m: np.ndarray  # HxW metric depth in meters
    intrinsics_3x3: np.ndarray  # 3x3 pinhole matrix K
    world_from_camera_4x4: np.ndarray  # 4x4 OpenCV camera-to-world SE(3)
    min_depth_m: float = 0.04
    max_depth_m: float = 2.60
    valid_mask: np.ndarray | None = None  # Optional HxW mask excluding robot self-occlusion pixels
    distortion_coeffs: tuple[float, ...] | Sequence[float] | None = None
    already_rectified: bool = False

    def __post_init__(self) -> None:
        if self.distortion_coeffs is not None and not self.already_rectified:
            from evidencescene.primitives.calibrated_frame import (
                has_nonzero_distortion,
                normalize_distortion_coeffs,
                undistort_rgbd_frame,
            )

            coeffs = normalize_distortion_coeffs(self.distortion_coeffs)
            if has_nonzero_distortion(coeffs):
                _, dep_r, vm_r, _, K_r, did_rect = undistort_rgbd_frame(
                    None,
                    np.asarray(self.depth_m),
                    np.asarray(self.intrinsics_3x3, dtype=np.float64),
                    coeffs,
                    valid_mask=self.valid_mask,
                )
                if did_rect:
                    object.__setattr__(self, "depth_m", dep_r)
                    object.__setattr__(self, "intrinsics_3x3", K_r)
                    object.__setattr__(self, "valid_mask", vm_r)
                    object.__setattr__(self, "distortion_coeffs", ())
                    object.__setattr__(self, "already_rectified", True)

    def to_calibrated_frame(self) -> Any:
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame, normalize_distortion_coeffs

        return CalibratedRGBDFrame(
            camera_id=self.camera_id,
            rgb_u8=None,
            depth_m=self.depth_m,
            intrinsics_3x3=self.intrinsics_3x3,
            world_from_camera_4x4=self.world_from_camera_4x4,
            distortion_coeffs=normalize_distortion_coeffs(self.distortion_coeffs),
            already_rectified=self.already_rectified,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
            valid_mask=self.valid_mask,
        )

    @classmethod
    def from_calibrated_frame(cls, frame: Any) -> CalibratedDepthRayView:
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

        cf = CalibratedRGBDFrame.from_any(frame).rectified()
        eff_mask = cf.valid_mask
        if cf.exclude_mask is not None:
            excl_b = np.asarray(cf.exclude_mask, dtype=bool)
            eff_mask = (~excl_b) if eff_mask is None else (np.asarray(eff_mask, dtype=bool) & (~excl_b))
        return cls(
            camera_id=cf.camera_id,
            depth_m=np.asarray(cf.depth_m, dtype=np.float64),
            intrinsics_3x3=cf.intrinsics_3x3,
            world_from_camera_4x4=cf.world_from_optical_4x4,
            min_depth_m=cf.min_depth_m,
            max_depth_m=cf.max_depth_m,
            valid_mask=eff_mask,
            distortion_coeffs=(),
            already_rectified=True,
        )


@dataclass(frozen=True)
class ContactObservationInput:
    """Host-reported contact or guarded-motion outcome to cross-check against 3D perception."""

    contact_point_xyz_m: tuple[float, float, float]
    post_stop_state: str = "sustained_preload"
    push_direction_xyz: tuple[float, float, float] | None = None
    setpoint_lag_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    clipped_axes: tuple[str, ...] = ()
    observer_sensor_status: str = "no_sensor_observer_only"
    expected_target_id: str | None = None
    evidence_source: str = "unknown"
    observation_ns: int = 0

    def __post_init__(self) -> None:
        pt = np.asarray(self.contact_point_xyz_m, dtype=np.float64)
        if pt.shape != (3,) or not np.isfinite(pt).all():
            raise ValueError(f"contact_point_xyz_m must be finite 3D coordinates, got {self.contact_point_xyz_m!r}")
        if self.post_stop_state not in VALID_POST_STOP_STATES:
            raise ValueError(
                f"Invalid post_stop_state {self.post_stop_state!r}; expected one of {sorted(VALID_POST_STOP_STATES)}"
            )
        lag = np.asarray(self.setpoint_lag_xyz_m, dtype=np.float64)
        if lag.shape != (3,) or not np.isfinite(lag).all():
            raise ValueError("setpoint_lag_xyz_m must be finite 3D coordinates")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> ContactObservationInput:
        """Parse a host `ContactActionReceipt` or JSON dictionary into `ContactObservationInput`."""
        raw_pt = (
            payload.get("contact_point_xyz_m")
            or payload.get("eef_pos_m")
            or payload.get("eef_pos")
            or payload.get("measured_xyz_m")
        )
        if raw_pt is None or len(raw_pt) != 3:
            raise ValueError("Mapping must include 3D `contact_point_xyz_m` (or `eef_pos_m`)")
        raw_lag = payload.get("setpoint_lag_xyz_m") or (0.0, 0.0, 0.0)
        lag_t = (float(raw_lag[0]), float(raw_lag[1]), float(raw_lag[2]))
        raw_dir = payload.get("push_direction_xyz") or payload.get("contact_direction_xyz")
        if raw_dir is not None and len(raw_dir) == 3:
            push_dir: tuple[float, float, float] | None = (float(raw_dir[0]), float(raw_dir[1]), float(raw_dir[2]))
        elif np.linalg.norm(lag_t) > 1e-6:
            push_dir = lag_t
        else:
            push_dir = None
        raw_axes = payload.get("clipped_axes") or ()
        return cls(
            contact_point_xyz_m=(float(raw_pt[0]), float(raw_pt[1]), float(raw_pt[2])),
            post_stop_state=str(payload.get("post_stop_state") or "sustained_preload"),
            push_direction_xyz=push_dir,
            setpoint_lag_xyz_m=lag_t,
            clipped_axes=tuple(str(a) for a in raw_axes),
            observer_sensor_status=str(payload.get("observer_sensor_status") or "no_sensor_observer_only"),
            expected_target_id=(
                str(payload["expected_target_id"]) if payload.get("expected_target_id") is not None else None
            ),
            evidence_source=str(payload.get("evidence_source") or "unknown"),
            observation_ns=int(payload.get("observation_ns", 0)),
        )


@dataclass(frozen=True)
class SpatialContactVerification:
    """Provenance-tagged result of cross-checking a contact event against EvidenceScene."""

    verdict: str
    consistent: bool | None
    observability: str
    post_stop_state: str
    nearest_entity_id: str | None
    nearest_surface_distance_m: float | None
    estimated_surface_normal_xyz: tuple[float, float, float] | None
    normal_opposition_cos: float | None
    ray_free_contradiction: bool
    corroborating_cameras: tuple[str, ...]
    recommended_action: str
    detail: str
    cursor: dict[str, Any] | None
    evidence_source: str
    contract_version: str = CONTACT_VERIFICATION_CONTRACT_VERSION
    hardware_approval: bool = False
    reobservation_hint: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "verdict": self.verdict,
            "consistent": self.consistent,
            "observability": self.observability,
            "post_stop_state": self.post_stop_state,
            "nearest_entity_id": self.nearest_entity_id,
            "nearest_surface_distance_m": (
                round(float(self.nearest_surface_distance_m), 5)
                if self.nearest_surface_distance_m is not None
                else None
            ),
            "estimated_surface_normal_xyz": (
                [round(float(v), 5) for v in self.estimated_surface_normal_xyz]
                if self.estimated_surface_normal_xyz is not None
                else None
            ),
            "normal_opposition_cos": (
                round(float(self.normal_opposition_cos), 5)
                if self.normal_opposition_cos is not None
                else None
            ),
            "ray_free_contradiction": bool(self.ray_free_contradiction),
            "corroborating_cameras": list(self.corroborating_cameras),
            "recommended_action": self.recommended_action,
            "detail": self.detail,
            "cursor": self.cursor,
            "evidence_source": self.evidence_source,
            "hardware_approval": False,
            "reobservation_hint": dict(self.reobservation_hint) if self.reobservation_hint is not None else None,
        }


def evaluate_point_ray_observability(
    point_world_xyz_m: Sequence[float],
    ray_views: Sequence[CalibratedDepthRayView],
    *,
    surface_tol_m: float = 0.022,
    free_margin_m: float = 0.028,
    occluder_margin_m: float = 0.025,
    patch_radius_px: int = 1,
) -> dict[str, Any]:
    """Evaluate 3D camera-ray visibility at `point_world_xyz_m` without fabricating geometry.

    Returns:
      - `status`: `"observed_surface"` | `"observed_free"` | `"multi_view_conflict"` | `"occluded_unknown"` | `"unknown"`
      - `surface_cameras`, `free_cameras`, `occluded_cameras`
      - `max_penetration_behind_surface_m`: positive if `point_world_xyz_m` lies behind a measured foreground surface
    """
    pt_w = np.asarray([float(point_world_xyz_m[0]), float(point_world_xyz_m[1]), float(point_world_xyz_m[2])], dtype=np.float64)
    surface_cams: list[str] = []
    free_cams: list[str] = []
    occluded_cams: list[str] = []
    max_behind_m = 0.0

    for rv in ray_views:
        T_wc = np.asarray(rv.world_from_camera_4x4, dtype=np.float64).reshape(4, 4)
        R_wc = T_wc[:3, :3]
        t_wc = T_wc[:3, 3]
        p_cam = R_wc.T @ (pt_w - t_wc)
        z_pt = float(p_cam[2])
        if z_pt < float(rv.min_depth_m) or z_pt > float(rv.max_depth_m):
            continue
        K = np.asarray(rv.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
        u_f = float(K[0, 0] * p_cam[0] / z_pt + K[0, 2])
        v_f = float(K[1, 1] * p_cam[1] / z_pt + K[1, 2])
        dep = np.asarray(rv.depth_m, dtype=np.float64)
        h_px, w_px = int(dep.shape[0]), int(dep.shape[1])
        ui, vi = int(round(u_f)), int(round(v_f))
        if ui < 0 or ui >= w_px or vi < 0 or vi >= h_px:
            continue
        r = max(0, int(patch_radius_px))
        v0, v1 = max(0, vi - r), min(h_px, vi + r + 1)
        u0, u1 = max(0, ui - r), min(w_px, ui + r + 1)
        patch = dep[v0:v1, u0:u1]
        v_mask = np.isfinite(patch) & (patch >= float(rv.min_depth_m)) & (patch <= float(rv.max_depth_m))
        if rv.valid_mask is not None and rv.valid_mask.shape == dep.shape:
            v_mask &= np.asarray(rv.valid_mask[v0:v1, u0:u1], dtype=bool)
        valid = patch[v_mask]
        if len(valid) == 0:
            continue
        z_med = float(np.median(valid))
        z_min = float(np.min(valid))
        z_max = float(np.max(valid))
        if abs(z_pt - z_med) <= float(surface_tol_m):
            surface_cams.append(str(rv.camera_id))
        elif z_pt <= z_min - float(free_margin_m):
            free_cams.append(str(rv.camera_id))
        elif z_pt >= z_max + float(occluder_margin_m):
            occluded_cams.append(str(rv.camera_id))
            max_behind_m = max(max_behind_m, z_pt - z_med)

    # Multi-view free-space contradiction must surface explicitly rather than being swallowed by another view
    if surface_cams and free_cams:
        status = "multi_view_conflict"
    elif free_cams:
        status = "observed_free"
    elif surface_cams:
        status = "observed_surface"
    elif occluded_cams:
        status = "occluded_unknown"
    else:
        status = "unknown"

    return {
        "status": status,
        "surface_cameras": tuple(surface_cams),
        "free_cameras": tuple(free_cams),
        "occluded_cameras": tuple(occluded_cams),
        "multi_view_conflict": bool(surface_cams and free_cams),
        "max_penetration_behind_surface_m": float(max_behind_m),
    }


def _estimate_local_normal(
    points_m: np.ndarray,
    query_xyz: np.ndarray,
    radius_m: float = 0.040,
    *,
    is_closed_entity: bool = False,
    is_tabletop: bool = False,
    camera_positions_m: Sequence[np.ndarray] = (),
) -> tuple[tuple[float, float, float] | None, bool]:
    """Estimate local outward surface normal and whether its +/- sign is geometrically disambiguated."""
    if len(points_m) < 3:
        return None, False
    dists = np.linalg.norm(points_m - query_xyz[None, :], axis=1)
    nbrs = points_m[dists <= float(radius_m)]
    if len(nbrs) < 3:
        k = min(len(points_m), 12)
        nbrs = points_m[np.argsort(dists)[:k]]
    if len(nbrs) < 3:
        return None, False
    centered = nbrs - np.mean(nbrs, axis=0)
    cov = (centered.T @ centered) / max(1, len(centered))
    eigvals, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, int(np.argmin(eigvals))].astype(np.float64)
    n_norm = float(np.linalg.norm(normal))
    if n_norm <= 1e-9:
        return None, False
    normal = normal / n_norm

    # 1. Non-grazing observing `surface_cameras` ray disambiguation (`|cos_incidence| >= 0.15`).
    #    Direct physical visibility proof of which side faces free space — valid for both convex
    #    objects AND concave containers (bowls, open drawers, trays) where interior-median fails.
    if camera_positions_m:
        unit_rays: list[np.ndarray] = []
        for cam_p in camera_positions_m:
            vec = np.asarray(cam_p, dtype=np.float64) - query_xyz
            vn = float(np.linalg.norm(vec))
            if vn > 1e-6:
                unit_rays.append(vec / vn)
        if unit_rays:
            mean_ray = np.mean(np.stack(unit_rays, axis=0), axis=0)
            mr_norm = float(np.linalg.norm(mean_ray))
            if mr_norm > 1e-6:
                mean_ray = mean_ray / mr_norm
                cos_inc = float(np.dot(normal, mean_ray))
                if abs(cos_inc) >= 0.15:
                    if cos_inc < 0.0:
                        normal = -normal
                    return (float(normal[0]), float(normal[1]), float(normal[2])), True

    # 2. Volumetric 3D entity interior fallback: when no non-grazing surface camera observed the face
    #    (e.g., side or back wall under an overhead camera), orient outward away from the body's slab center
    #    using robust [5%, 95%] bounds (unlike median, works even when one sampled face holds >=50% of points).
    if is_closed_entity and len(points_m) >= 8:
        proj_all = (points_m - query_xyz[None, :]) @ normal
        p5, p95 = np.percentile(proj_all, [5, 95])
        span_n = float(p95 - p5)
        mid_proj = 0.5 * float(p5 + p95)
        if span_n >= 0.015 and abs(mid_proj) >= max(0.006, 0.20 * span_n):
            if mid_proj > 0.0:
                normal = -normal
            return (float(normal[0]), float(normal[1]), float(normal[2])), True

    # 3. Calibrated horizontal tabletop upward normal (+Z)
    if is_tabletop and abs(float(normal[2])) >= 0.5:
        if normal[2] < 0.0:
            normal = -normal
        return (float(normal[0]), float(normal[1]), float(normal[2])), True

    # 4. Grazing single-sheet fallback: canonicalize sign, mark orientation ambiguous
    if normal[2] < -1e-6 or (abs(normal[2]) <= 1e-6 and normal[0] < 0.0):
        normal = -normal
    return (float(normal[0]), float(normal[1]), float(normal[2])), False


def _estimate_normal_from_ray_views(
    query_xyz: np.ndarray,
    ray_views: Sequence[CalibratedDepthRayView],
    *,
    surface_camera_ids: Sequence[str],
    surface_tol_m: float = 0.022,
    camera_positions_m: Sequence[np.ndarray] = (),
    patch_radius_px: int = 3,
) -> tuple[tuple[float, float, float] | None, bool]:
    """Estimate local outward surface normal directly from calibrated depth patches of observing surface cameras.

    Used when `SpatialSnapshot` has no measured entity/surface points within `surface_tol_m` of `query_xyz`
    (e.g., `SpatialRelationEvaluator` snapshots or newly appeared obstacles seen only in live depth rays).
    """
    surf_set = {str(cid) for cid in surface_camera_ids}
    if not surf_set:
        return None, False
    pts_chunks: list[np.ndarray] = []
    r = max(1, int(patch_radius_px))
    for rv in ray_views:
        if str(rv.camera_id) not in surf_set:
            continue
        T_wc = np.asarray(rv.world_from_camera_4x4, dtype=np.float64).reshape(4, 4)
        R_wc = T_wc[:3, :3]
        t_wc = T_wc[:3, 3]
        p_cam = R_wc.T @ (query_xyz - t_wc)
        z_pt = float(p_cam[2])
        if z_pt < float(rv.min_depth_m) or z_pt > float(rv.max_depth_m):
            continue
        K = np.asarray(rv.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
        u_f = float(K[0, 0] * p_cam[0] / z_pt + K[0, 2])
        v_f = float(K[1, 1] * p_cam[1] / z_pt + K[1, 2])
        dep = np.asarray(rv.depth_m, dtype=np.float64)
        h_px, w_px = int(dep.shape[0]), int(dep.shape[1])
        ui, vi = int(round(u_f)), int(round(v_f))
        if ui < 0 or ui >= w_px or vi < 0 or vi >= h_px:
            continue
        v0, v1 = max(0, vi - r), min(h_px, vi + r + 1)
        u0, u1 = max(0, ui - r), min(w_px, ui + r + 1)
        patch = dep[v0:v1, u0:u1]
        v_mask = (
            np.isfinite(patch)
            & (patch >= float(rv.min_depth_m))
            & (patch <= float(rv.max_depth_m))
            & (np.abs(patch - z_pt) <= float(surface_tol_m))
        )
        if rv.valid_mask is not None and rv.valid_mask.shape == dep.shape:
            v_mask &= np.asarray(rv.valid_mask[v0:v1, u0:u1], dtype=bool)
        vs, us = np.nonzero(v_mask)
        if len(vs) < 4:
            continue
        zs = patch[vs, us]
        u_abs = (u0 + us).astype(np.float64)
        v_abs = (v0 + vs).astype(np.float64)
        xs = (u_abs - K[0, 2]) * zs / K[0, 0]
        ys = (v_abs - K[1, 2]) * zs / K[1, 1]
        pts_cam = np.column_stack((xs, ys, zs))
        pts_chunks.append(pts_cam @ R_wc.T + t_wc)

    if not pts_chunks:
        return None, False
    pts_all = np.vstack(pts_chunks)
    if len(pts_all) < 6:
        return None, False
    centered = pts_all - np.mean(pts_all, axis=0)
    cov = (centered.T @ centered) / max(1, len(centered))
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Require a non-degenerate planar patch (avoid 1D edges or isotropic corners)
    if float(eigvals[1]) <= 1e-8 or float(eigvals[0]) / max(float(eigvals[1]), 1e-12) > 0.35:
        return None, False
    normal = eigvecs[:, 0].astype(np.float64)
    n_norm = float(np.linalg.norm(normal))
    if n_norm <= 1e-9:
        return None, False
    normal = normal / n_norm

    if camera_positions_m:
        unit_rays: list[np.ndarray] = []
        for cam_p in camera_positions_m:
            vec = np.asarray(cam_p, dtype=np.float64) - query_xyz
            vn = float(np.linalg.norm(vec))
            if vn > 1e-6:
                unit_rays.append(vec / vn)
        if unit_rays:
            mean_ray = np.mean(np.stack(unit_rays, axis=0), axis=0)
            mr_norm = float(np.linalg.norm(mean_ray))
            if mr_norm > 1e-6:
                mean_ray = mean_ray / mr_norm
                cos_inc = float(np.dot(normal, mean_ray))
                if abs(cos_inc) >= 0.15:
                    if cos_inc < 0.0:
                        normal = -normal
                    return (float(normal[0]), float(normal[1]), float(normal[2])), True

    if normal[2] < -1e-6 or (abs(normal[2]) <= 1e-6 and normal[0] < 0.0):
        normal = -normal
    return (float(normal[0]), float(normal[1]), float(normal[2])), False


def _find_nearest_measured_surface(
    snapshot: SpatialSnapshot,
    query_xyz: np.ndarray,
    *,
    preferred_entity_id: str | None = None,
    surface_tol_m: float = 0.022,
    camera_positions_m: Sequence[np.ndarray] = (),
) -> tuple[str | None, float | None, tuple[float, float, float] | None, bool]:
    candidates: list[tuple[str, np.ndarray]] = []
    dynamic_ids = [eid for eid in snapshot.entity_poses.keys() if eid != "fixed_tabletop"]
    ordered_ids = list(dict.fromkeys(([preferred_entity_id] if preferred_entity_id else []) + dynamic_ids + ["fixed_tabletop"]))
    for eid in ordered_ids:
        if eid is None:
            continue
        pose = snapshot.entity_poses.get(eid)
        if pose is None or pose.geometry is None or not len(pose.geometry.points_m):
            continue
        pts_sc = pose.surface_points_in_scene()
        if pts_sc is not None and len(pts_sc) > 0:
            candidates.append((str(eid), np.asarray(pts_sc, dtype=np.float64)))

    for surf_id, msurf in snapshot.surfaces.items():
        snap_obj = getattr(msurf, "snapshot", None)
        verts = getattr(snap_obj, "vertices_m", None)
        if verts is not None and len(verts) > 0:
            candidates.append((f"surface:{surf_id}", np.asarray(verts, dtype=np.float64)))

    best_id: str | None = None
    best_dist: float | None = None
    best_pts: np.ndarray | None = None

    for cid, pts in candidates:
        dmin = float(np.linalg.norm(pts - query_xyz[None, :], axis=1).min())
        # Prefer a dynamic/target entity over `fixed_tabletop` when both are within surface_tol_m
        if best_dist is None:
            best_id, best_dist, best_pts = cid, dmin, pts
        elif (
            best_id in ("fixed_tabletop",)
            and not cid.startswith("fixed_tabletop")
            and not cid.startswith("surface:")
            and dmin <= float(surface_tol_m)
        ):
            best_id, best_dist, best_pts = cid, dmin, pts
        elif dmin < best_dist and not (
            best_id is not None
            and best_id != "fixed_tabletop"
            and not best_id.startswith("surface:")
            and best_dist <= float(surface_tol_m)
            and (cid == "fixed_tabletop" or cid.startswith("surface:"))
        ):
            best_id, best_dist, best_pts = cid, dmin, pts

    if best_pts is not None:
        is_tbl = best_id == "fixed_tabletop"
        is_closed = bool(best_id is not None and not is_tbl and not best_id.startswith("surface:"))
        normal, norm_disambiguated = _estimate_local_normal(
            best_pts,
            query_xyz,
            is_closed_entity=is_closed,
            is_tabletop=is_tbl,
            camera_positions_m=camera_positions_m,
        )
    else:
        normal, norm_disambiguated = None, False
    return best_id, best_dist, normal, norm_disambiguated


def verify_contact_against_snapshot(
    snapshot: SpatialSnapshot,
    contact: ContactObservationInput | Mapping[str, Any],
    *,
    ray_views: Sequence[CalibratedDepthRayView] = (),
    surface_tol_m: float = 0.022,
    free_margin_m: float = 0.028,
    penetration_tol_m: float = 0.030,
    expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    evidence_source_override: str | None = None,
) -> SpatialContactVerification:
    """Verify a host contact receipt against a read-only `SpatialSnapshot` and optional depth rays."""
    _check_expected_cursor(snapshot.cursor, expected_cursor)
    obs = contact if isinstance(contact, ContactObservationInput) else ContactObservationInput.from_mapping(contact)
    query_xyz = np.asarray(obs.contact_point_xyz_m, dtype=np.float64)
    ev_src = str(evidence_source_override or obs.evidence_source or "unknown")
    cur_dict = _cursor_to_dict(snapshot.cursor)

    ray_info = evaluate_point_ray_observability(
        obs.contact_point_xyz_m,
        ray_views,
        surface_tol_m=surface_tol_m,
        free_margin_m=free_margin_m,
    )
    cam_pos_by_id = {
        str(rv.camera_id): np.asarray(rv.world_from_camera_4x4, dtype=np.float64).reshape(4, 4)[:3, 3]
        for rv in ray_views
    }
    surf_cam_ids = ray_info["surface_cameras"]
    # Only cameras that directly observed the surface at `query_xyz` are valid visibility proofs
    # of outward normal orientation; never fall back to occluded or out-of-FOV cameras.
    orient_cam_positions = [cam_pos_by_id[cid] for cid in surf_cam_ids if cid in cam_pos_by_id]
    nearest_id, nearest_dist, surf_normal, norm_disambiguated = _find_nearest_measured_surface(
        snapshot,
        query_xyz,
        preferred_entity_id=obs.expected_target_id,
        surface_tol_m=surface_tol_m,
        camera_positions_m=orient_cam_positions,
    )
    snapshot_surf_normal = surf_normal
    near_surface = nearest_dist is not None and nearest_dist <= float(surface_tol_m)
    ray_status = str(ray_info["status"])
    if not near_surface:
        # Distant snapshot surfaces outside `surface_tol_m` must never supply a contact normal
        # (e.g., an elevated thin peg/rim where live ray-patch normal estimation legitimately abstains).
        if surf_cam_ids:
            surf_normal, norm_disambiguated = _estimate_normal_from_ray_views(
                query_xyz,
                ray_views,
                surface_camera_ids=surf_cam_ids,
                surface_tol_m=surface_tol_m,
                camera_positions_m=orient_cam_positions,
            )
        else:
            surf_normal, norm_disambiguated = None, False
    elif surf_normal is None and surf_cam_ids:
        ray_normal, ray_disamb = _estimate_normal_from_ray_views(
            query_xyz,
            ray_views,
            surface_camera_ids=surf_cam_ids,
            surface_tol_m=surface_tol_m,
            camera_positions_m=orient_cam_positions,
        )
        if ray_normal is not None:
            surf_normal, norm_disambiguated = ray_normal, ray_disamb

    push_u = _unit_vec3(obs.push_direction_xyz)
    norm_u = _unit_vec3(surf_normal)
    opp_cos: float | None = None
    if push_u is not None and norm_u is not None:
        # Positive when push direction opposes outward surface normal (pushing into surface).
        # Preserve signed direction whenever outward normal sign was geometrically disambiguated;
        # only take magnitude on unoriented grazing sheets without 3D interior or camera view.
        opp_cos = float(-np.dot(push_u, norm_u))
        if not norm_disambiguated and opp_cos < 0.0:
            opp_cos = float(abs(opp_cos))

    corroborating_cams: tuple[str, ...] = (
        ray_info["surface_cameras"]
        if ray_info["surface_cameras"]
        else (ray_info["free_cameras"] if ray_info["free_cameras"] else ray_info["occluded_cameras"])
    )

    if obs.post_stop_state in ACTIVE_CONTACT_STATES:
        if ray_status == "multi_view_conflict":
            conflict_cams = tuple(dict.fromkeys([*ray_info["surface_cameras"], *ray_info["free_cameras"]]))
            return SpatialContactVerification(
                verdict="multi_view_ray_conflict",
                consistent=False,
                observability="multi_view_conflict",
                post_stop_state=obs.post_stop_state,
                nearest_entity_id=nearest_id,
                nearest_surface_distance_m=nearest_dist,
                estimated_surface_normal_xyz=surf_normal,
                normal_opposition_cos=opp_cos,
                ray_free_contradiction=True,
                corroborating_cameras=conflict_cams,
                recommended_action="reconcile_multiview_calibration_or_transient_occluder",
                detail=(
                    f"Conflicting multi-view depth rays at {np.round(query_xyz, 4).tolist()}: "
                    f"surface_cameras={list(ray_info['surface_cameras'])} vs "
                    f"free_cameras={list(ray_info['free_cameras'])}."
                ),
                cursor=cur_dict,
                evidence_source=ev_src,
            )
        # Live depth rays explicitly seeing free space through the contact point override stale snapshot surfaces!
        if ray_status == "observed_free":
            stale_note = f" (snapshot still lists stale surface `{nearest_id}`)" if near_surface else ""
            return SpatialContactVerification(
                verdict="unexpected_free_space_obstruction",
                consistent=False,
                observability="observed_free",
                post_stop_state=obs.post_stop_state,
                nearest_entity_id=nearest_id,
                nearest_surface_distance_m=nearest_dist,
                estimated_surface_normal_xyz=surf_normal,
                normal_opposition_cos=opp_cos,
                ray_free_contradiction=True,
                corroborating_cameras=ray_info["free_cameras"],
                recommended_action="reconcile_sensor_or_unseen_snag",
                detail=(
                    f"Host reported `{obs.post_stop_state}` at {np.round(query_xyz, 4).tolist()}, "
                    f"but calibrated depth ray(s) {list(ray_info['free_cameras'])} observed free space{stale_note}."
                ),
                cursor=cur_dict,
                evidence_source=ev_src,
            )
        if near_surface or ray_status == "observed_surface":
            # Reject strongly opposite push direction (pulling away from outward surface normal)
            if opp_cos is not None and opp_cos < -0.35:
                return SpatialContactVerification(
                    verdict="direction_inconsistent_contact",
                    consistent=False,
                    observability="observed_surface",
                    post_stop_state=obs.post_stop_state,
                    nearest_entity_id=nearest_id,
                    nearest_surface_distance_m=nearest_dist,
                    estimated_surface_normal_xyz=surf_normal,
                    normal_opposition_cos=opp_cos,
                    ray_free_contradiction=False,
                    corroborating_cameras=corroborating_cams,
                    recommended_action="verify_contact_frame_and_force_direction",
                    detail=(
                        f"Contact at {np.round(query_xyz, 4).tolist()} is near `{nearest_id or 'depth_ray'}`, "
                        f"but push direction points away from outward surface normal (opp_cos={opp_cos:.3f})."
                    ),
                    cursor=cur_dict,
                    evidence_source=ev_src,
                )
            return SpatialContactVerification(
                verdict="expected_surface_contact",
                consistent=True,
                observability="observed_surface",
                post_stop_state=obs.post_stop_state,
                nearest_entity_id=nearest_id,
                nearest_surface_distance_m=nearest_dist,
                estimated_surface_normal_xyz=surf_normal,
                normal_opposition_cos=opp_cos,
                ray_free_contradiction=False,
                corroborating_cameras=corroborating_cams,
                recommended_action="proceed_compliant_stage",
                detail=(
                    f"Contact at {np.round(query_xyz, 4).tolist()} corroborated by measured surface "
                    f"{nearest_id or 'depth_ray'} (d={nearest_dist if nearest_dist is not None else 0.0:.4f} m)."
                ),
                cursor=cur_dict,
                evidence_source=ev_src,
            )
        return SpatialContactVerification(
            verdict="unobserved_occlusion_contact",
            consistent=None,
            observability="unknown",
            post_stop_state=obs.post_stop_state,
            nearest_entity_id=nearest_id,
            nearest_surface_distance_m=nearest_dist,
            estimated_surface_normal_xyz=surf_normal,
            normal_opposition_cos=opp_cos,
            ray_free_contradiction=False,
            corroborating_cameras=corroborating_cams,
            recommended_action="acquire_unoccluded_view_or_operator_review",
            detail=(
                f"Contact reported at {np.round(query_xyz, 4).tolist()} lies in an occluded or uninspected "
                "region (`observability=unknown`); abstaining from surface fabrication."
            ),
            cursor=cur_dict,
            evidence_source=ev_src,
            reobservation_hint={
                "missing_evidence": ["unoccluded_contact_point_view"],
                "target_entity_id": obs.expected_target_id or nearest_id,
                "region_id": None,
                "recommended_camera_role": "mobile",
                "recommended_camera_id": None,
                "recommended_viewpoint_xyz_m": [
                    round(float(query_xyz[0]), 4),
                    round(float(query_xyz[1]), 4),
                    round(float(query_xyz[2]) + 0.25, 4),
                ],
                "reason": "Contact point lies in occluded or unobserved space; acquire an unoccluded calibrated view.",
            },
        )

    if obs.post_stop_state == "contact_lost":
        if ray_status == "multi_view_conflict":
            obs_mode = "multi_view_conflict"
        elif ray_status == "observed_free":
            obs_mode = "observed_free"
        elif near_surface:
            obs_mode = "observed_surface"
        else:
            obs_mode = "unknown"
        return SpatialContactVerification(
            verdict="surface_yielded_or_separated",
            consistent=True if ray_status == "observed_free" else None,
            observability=obs_mode,
            post_stop_state=obs.post_stop_state,
            nearest_entity_id=nearest_id,
            nearest_surface_distance_m=nearest_dist,
            estimated_surface_normal_xyz=surf_normal,
            normal_opposition_cos=opp_cos,
            ray_free_contradiction=False,
            corroborating_cameras=corroborating_cams,
            recommended_action="reobserve_scene",
            detail="Previously contacted surface yielded, moved, or separated (`contact_lost`); refresh scene observation.",
            cursor=cur_dict,
            evidence_source=ev_src,
        )

    # `post_stop_state == "free_space"`
    behind_m = float(ray_info["max_penetration_behind_surface_m"])
    table_penetration = False
    if nearest_id == "fixed_tabletop" and snapshot_surf_normal is not None and nearest_dist is not None:
        pose_tbl = snapshot.entity_poses.get("fixed_tabletop")
        pts_tbl = pose_tbl.surface_points_in_scene() if pose_tbl is not None else None
        if pts_tbl is not None and len(pts_tbl) > 0:
            z_tbl = float(np.median(pts_tbl[:, 2]))
            xy_d = float(np.min(np.hypot(pts_tbl[:, 0] - query_xyz[0], pts_tbl[:, 1] - query_xyz[1])))
            if xy_d <= 0.035 and query_xyz[2] <= z_tbl - float(penetration_tol_m):
                table_penetration = True
                behind_m = max(behind_m, z_tbl - float(query_xyz[2]))

    if behind_m >= float(penetration_tol_m) and (table_penetration or (near_surface and ray_status == "occluded_unknown")):
        return SpatialContactVerification(
            verdict="unreported_surface_penetration_or_stale_map",
            consistent=False,
            observability="observed_surface" if table_penetration else "unknown",
            post_stop_state=obs.post_stop_state,
            nearest_entity_id=nearest_id,
            nearest_surface_distance_m=nearest_dist,
            estimated_surface_normal_xyz=surf_normal if surf_normal is not None else snapshot_surf_normal,
            normal_opposition_cos=opp_cos,
            ray_free_contradiction=False,
            corroborating_cameras=corroborating_cams,
            recommended_action="verify_contact_sensor_and_refresh_surface",
            detail=(
                f"Host reported `free_space` at {np.round(query_xyz, 4).tolist()}, penetrating "
                f"{behind_m:.4f} m past measured surface `{nearest_id}`."
            ),
            cursor=cur_dict,
            evidence_source=ev_src,
        )

    if ray_status == "multi_view_conflict":
        return SpatialContactVerification(
            verdict="multi_view_ray_conflict",
            consistent=False,
            observability="multi_view_conflict",
            post_stop_state=obs.post_stop_state,
            nearest_entity_id=nearest_id,
            nearest_surface_distance_m=nearest_dist,
            estimated_surface_normal_xyz=surf_normal,
            normal_opposition_cos=opp_cos,
            ray_free_contradiction=False,
            corroborating_cameras=corroborating_cams,
            recommended_action="acquire_unoccluded_view_or_operator_review",
            detail=(
                f"Free-space motion at {np.round(query_xyz, 4).tolist()} cannot be certified because "
                "calibrated cameras disagree (`multi_view_conflict`)."
            ),
            cursor=cur_dict,
            evidence_source=ev_src,
            reobservation_hint={
                "missing_evidence": ["consistent_multi_view_free_space"],
                "target_entity_id": obs.expected_target_id or nearest_id,
                "region_id": None,
                "recommended_camera_role": "mobile",
                "recommended_camera_id": None,
                "recommended_viewpoint_xyz_m": [
                    round(float(query_xyz[0]), 4),
                    round(float(query_xyz[1]), 4),
                    round(float(query_xyz[2]) + 0.25, 4),
                ],
                "reason": "Calibrated cameras disagree on free-space vs surface occupancy; acquire a disambiguating view.",
            },
        )
    if ray_status in ("unknown", "occluded_unknown"):
        return SpatialContactVerification(
            verdict="unobserved_free_motion",
            consistent=None,
            observability="unknown",
            post_stop_state=obs.post_stop_state,
            nearest_entity_id=nearest_id,
            nearest_surface_distance_m=nearest_dist,
            estimated_surface_normal_xyz=surf_normal,
            normal_opposition_cos=opp_cos,
            ray_free_contradiction=False,
            corroborating_cameras=corroborating_cams,
            recommended_action="acquire_unoccluded_view_or_operator_review",
            detail=(
                f"Free-space motion reported at {np.round(query_xyz, 4).tolist()} lies in occluded or "
                "unobserved space (`observability=unknown`); refusing to certify free motion."
            ),
            cursor=cur_dict,
            evidence_source=ev_src,
            reobservation_hint={
                "missing_evidence": ["unoccluded_free_space_view"],
                "target_entity_id": obs.expected_target_id or nearest_id,
                "region_id": None,
                "recommended_camera_role": "mobile",
                "recommended_camera_id": None,
                "recommended_viewpoint_xyz_m": [
                    round(float(query_xyz[0]), 4),
                    round(float(query_xyz[1]), 4),
                    round(float(query_xyz[2]) + 0.25, 4),
                ],
                "reason": "Free-space motion point is occluded or out of FOV; acquire an unoccluded view.",
            },
        )

    obs_free_label = "observed_free" if ray_status == "observed_free" else "observed_surface"
    return SpatialContactVerification(
        verdict="consistent_free_motion",
        consistent=True,
        observability=obs_free_label,
        post_stop_state=obs.post_stop_state,
        nearest_entity_id=nearest_id,
        nearest_surface_distance_m=nearest_dist,
        estimated_surface_normal_xyz=surf_normal,
        normal_opposition_cos=opp_cos,
        ray_free_contradiction=False,
        corroborating_cameras=corroborating_cams,
        recommended_action="none",
        detail="Free-space motion receipt is consistent with current spatial evidence.",
        cursor=cur_dict,
        evidence_source=ev_src,
    )


def verify_contact_against_evaluator(
    evaluator: Any,
    contact: ContactObservationInput | Mapping[str, Any],
    *,
    surface_tol_m: float = 0.022,
    free_margin_m: float = 0.028,
    expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    cursor: SceneCursor | Mapping[str, Any] | None = None,
) -> SpatialContactVerification:
    """Verify a host contact receipt against a `SpatialRelationEvaluator` instance (current or retained historical cursor)."""
    head = evaluator.store.snapshot()
    req_cur = cursor if cursor is not None else expected_cursor
    if req_cur is None:
        snap = head
        rec = evaluator._resolve_record(None) if hasattr(evaluator, "_resolve_record") else getattr(evaluator, "_latest_record", None)
        verify_expected: SceneCursor | Mapping[str, Any] | None = None
    else:
        q_cur = (
            req_cur
            if isinstance(req_cur, SceneCursor)
            else SceneCursor(str(req_cur["scene_id"]), int(req_cur["epoch"]), int(req_cur["revision"]))
        )
        if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
            raise RevisionConflict(
                "Expected cursor belongs to a different or reset scene epoch",
                cursor=head.cursor,
            )
        snap = head if q_cur == head.cursor else evaluator.store.snapshot_at(q_cur)
        if snap is None:
            raise RevisionConflict(
                f"Requested cursor revision {q_cur.revision} is unavailable or evicted from SceneStore",
                cursor=head.cursor,
            )
        rec = evaluator._resolve_record(q_cur) if hasattr(evaluator, "_resolve_record") else getattr(evaluator, "_latest_record", None)
        if snap.semantic_views and rec is None:
            raise RevisionConflict(
                f"Retained RGB-D views for revision {q_cur.revision} have been evicted",
                cursor=head.cursor,
            )
        verify_expected = q_cur
    ray_views: list[CalibratedDepthRayView] = []
    if rec is not None:
        for cam_id, view in rec.views.items():
            qw, qx, qy, qz = view.camera_quaternion_wxyz
            rot = st.Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            if getattr(view, "camera_convention", "opengl") == "opengl":
                # Convert OpenGL camera axes (+X right, +Y up, -Z forward) to OpenCV optical (+X, +Y down, +Z forward)
                rot = rot @ np.diag([1.0, -1.0, -1.0])
            T_wc = np.eye(4, dtype=np.float64)
            T_wc[:3, :3] = rot
            T_wc[:3, 3] = np.asarray(view.camera_position_m, dtype=np.float64)
            eff_mask = view.valid_mask
            excl_mask = getattr(view, "exclude_mask", None)
            if excl_mask is not None:
                excl_bool = np.asarray(excl_mask, dtype=bool)
                eff_mask = (~excl_bool) if eff_mask is None else (np.asarray(eff_mask, dtype=bool) & (~excl_bool))
            ray_views.append(
                CalibratedDepthRayView(
                    camera_id=str(cam_id),
                    depth_m=np.asarray(view.depth_m, dtype=np.float64),
                    intrinsics_3x3=np.asarray(view.intrinsics_matrix, dtype=np.float64),
                    world_from_camera_4x4=T_wc,
                    min_depth_m=float(view.min_depth_m),
                    max_depth_m=float(view.max_depth_m),
                    valid_mask=eff_mask,
                )
            )
    return verify_contact_against_snapshot(
        snap,
        contact,
        ray_views=ray_views,
        surface_tol_m=surface_tol_m,
        free_margin_m=free_margin_m,
        expected_cursor=verify_expected,
    )
