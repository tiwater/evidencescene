"""Pure leaf geometric primitives and ray-carving helpers for 3D volumetric clearance.

Extracted from ``evidencescene.volumetric.clearance_field`` to preserve a strict leaf DAG
inside ``evidencescene.volumetric`` and allow ``entity_graph`` and ``tracking_4d`` to share
capsule/OBB primitives without importing ``VolumetricClearanceField``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    OrientedBox3D,
    _cursor_to_dict,
)

CLEARANCE_DECISIONS = frozenset({"clear", "blocked", "unknown"})
CLEARANCE_UNKNOWN_CAUSES = frozenset(
    {
        "out_of_camera_fov",
        "foreground_occlusion",
        "robot_self_occlusion",
        "depth_dropout",
        "no_observation",
        "robot_state_unsynchronized",
        "missing_sibling_robot_geometry",
        "unproven_continuous_clearance",
    }
)
UNKNOWN_POLICIES = frozenset({"conservative", "allow_unknown_with_ratio"})
HELD_OBB_FRAMES = frozenset({"tool", "world"})
REPOSITIONABLE_CAMERA_ROLES = frozenset(
    {"wrist", "mobile", "hand", "eye_in_hand", "mobile_wrist", "tool_facing", "pan_tilt", "arm"}
)


def is_repositionable_camera_role(role: str | None) -> bool:
    """Return True iff a camera mount/role supports active camera repositioning."""
    return str(role or "").strip().lower() in REPOSITIONABLE_CAMERA_ROLES


def summarize_camera_repositioning(views: Sequence[Any]) -> tuple[bool, str | None, str | None]:
    """Return ``(camera_repositioning_supported, recommended_camera_role, recommended_camera_id)``."""
    for v in views:
        role = str(getattr(v, "camera_role", None) or getattr(v, "mount", None) or "").strip().lower()
        if is_repositionable_camera_role(role):
            cid = getattr(v, "camera_id", None)
            rec_role = (
                "wrist"
                if role in ("wrist", "eye_in_hand", "hand", "mobile_wrist", "tool_facing")
                else "mobile"
            )
            return True, rec_role, (str(cid) if cid is not None else None)
    return False, None, None


def _rays_intersect_world_capsules(
    origin_w: np.ndarray,
    targets_w: np.ndarray,
    capsules: Sequence[Capsule3D],
    *,
    pad_m: float = 0.0,
    ray_margin_m: float = 0.0,
) -> np.ndarray:
    """Return boolean mask ``(M,)`` where segment ``[origin_w, target_i]`` intersects any world capsule."""
    pts = np.asarray(targets_w, dtype=np.float64).reshape(-1, 3)
    m = int(len(pts))
    if m == 0 or not capsules:
        return np.zeros((m,), dtype=bool)
    orig = np.asarray(origin_w, dtype=np.float64).reshape(3)
    vec = pts - orig[None, :]
    if ray_margin_m > 0.0:
        vlen = np.linalg.norm(vec, axis=1)
        safe_vlen = np.where(vlen > 1e-9, vlen, 1.0)
        scale = np.where(vlen > 1e-9, (vlen + float(ray_margin_m)) / safe_vlen, 1.0)
        d1 = vec * scale[:, None]
    else:
        d1 = vec
    a = np.sum(d1 * d1, axis=1)
    safe_a = np.where(a > 1e-12, a, 1.0)
    hit = np.zeros((m,), dtype=bool)
    eps = 1e-12
    pad_f = max(0.0, float(pad_m))

    for cap in capsules:
        rem = np.flatnonzero(~hit)
        if len(rem) == 0:
            break
        q0 = np.asarray(cap.p0_local_m, dtype=np.float64)
        q1 = np.asarray(cap.p1_local_m, dtype=np.float64)
        r_eff = float(cap.radius_m) + pad_f
        r_eff2 = r_eff * r_eff
        d2 = q1 - q0
        r = orig - q0
        e = float(np.dot(d2, d2))
        f = float(np.dot(d2, r))
        d1_r = d1[rem]
        a_r = a[rem]
        sa_r = safe_a[rem]
        c = d1_r @ r
        if e <= eps:
            t = np.zeros((len(rem),), dtype=np.float64)
            s = np.where(a_r > eps, np.clip(-c / sa_r, 0.0, 1.0), 0.0)
        else:
            b = d1_r @ d2
            denom = a_r * e - b * b
            safe_denom = np.where(denom > eps, denom, 1.0)
            s = np.where(denom > eps, np.clip((b * f - c * e) / safe_denom, 0.0, 1.0), 0.0)
            t_nom = b * s + f
            t = np.clip(t_nom / e, 0.0, 1.0)
            s = np.where(t_nom < 0.0, np.where(a_r > eps, np.clip(-c / sa_r, 0.0, 1.0), 0.0), s)
            s = np.where(t_nom > e, np.where(a_r > eps, np.clip((b - c) / sa_r, 0.0, 1.0), 0.0), s)
        c1 = orig[None, :] + s[:, None] * d1_r
        c2 = q0[None, :] + t[:, None] * d2[None, :]
        diff = c1 - c2
        hit[rem] |= np.sum(diff * diff, axis=1) <= r_eff2
    return hit


def _build_clearance_reobservation_hint(
    *,
    query_label: str,
    missing_evidence: Sequence[str],
    unknown_cause: str,
    can_reposition: bool,
    rec_cam_role: str | None,
    rec_cam_id: str | None,
    unobserved_centroid_xyz_m: Sequence[float],
) -> dict[str, Any]:
    """Build structured reobservation hint distinguishing robot self-occlusion from external occlusion."""
    u_ctr = [float(v) for v in unobserved_centroid_xyz_m[:3]]
    is_self_occ = unknown_cause == "robot_self_occlusion"
    if is_self_occ and not can_reposition:
        recovery_action = "reposition_occluding_robot_links_and_reingest"
        hint_reason = (
            f"{query_label} enters space occluded by the robot's own registered links (robot_self_occlusion); "
            "all active cameras are fixed-mount, so move the occluding manipulator links to an unoccluding "
            "posture and re-ingest a fresh SceneCursor to certify the static workspace volume before transit."
        )
    elif is_self_occ and can_reposition:
        recovery_action = "reposition_camera_or_occluding_robot_links"
        hint_reason = (
            f"{query_label} enters space occluded by the robot's own registered links (robot_self_occlusion); "
            "reposition the movable camera or move the occluding manipulator links and re-ingest a fresh "
            "SceneCursor to certify the static workspace volume before transit."
        )
    elif can_reposition:
        recovery_action = "reposition_camera_and_reingest"
        hint_reason = f"Inspect occluded/unobserved blind pocket along {query_label.lower()} before execution."
    else:
        recovery_action = "reobservation_unavailable_fixed_cameras"
        hint_reason = (
            f"{query_label} enters unobserved space ({unknown_cause}); "
            "all active cameras are fixed-mount so active camera repositioning is unavailable."
        )
    return {
        "missing_evidence": list(missing_evidence),
        "target_entity_id": None,
        "region_id": None,
        "recommended_camera_role": rec_cam_role if can_reposition else None,
        "recommended_camera_id": rec_cam_id if can_reposition else None,
        "recommended_viewpoint_xyz_m": (
            [round(u_ctr[0], 4), round(u_ctr[1], 4), round(u_ctr[2] + 0.30, 4)]
            if can_reposition
            else None
        ),
        "recovery_action": recovery_action,
        "reason": hint_reason,
        "unobserved_centroid_xyz_m": [round(v, 5) for v in u_ctr],
        "unknown_cause": unknown_cause,
        "camera_repositioning_supported": can_reposition,
    }


def _classify_unobserved_probes_cause(
    probes_w: np.ndarray,
    views: Sequence[Any],
    *,
    ray_free_margin_m: float = 0.012,
    robot_capsules: Sequence[Capsule3D] = (),
    ray_hit_pad_m: float = 0.018,
) -> tuple[str, dict[str, int]]:
    """Classify unobserved 3D probe points by projective geometry cause across active views.

    Returns ``(unknown_cause, counts_by_cause)`` with closed enum values:
    ``"out_of_camera_fov" | "foreground_occlusion" | "robot_self_occlusion" | "depth_dropout" | "no_observation"``.
    When ``robot_capsules`` is provided, foreground/masked occlusions are partitioned by 3D
    projective surface/ray intersection against ``robot_capsules`` so the robot's own static link
    shadow is distinguished from external foreground obstacles.
    Works on both ``CalibratedViewAdapter`` and ``CalibratedCameraObservation``.
    """
    pts = np.asarray(probes_w, dtype=np.float64).reshape(-1, 3)
    n = int(len(pts))
    if not views or n == 0:
        return "no_observation", {
            "out_of_camera_fov": 0,
            "foreground_occlusion": 0,
            "robot_self_occlusion": 0,
            "depth_dropout": 0,
            "no_observation": n,
        }

    norm_rcaps = tuple(robot_capsules) if robot_capsules else ()
    any_in_fov = np.zeros((n,), dtype=bool)
    any_self_occ = np.zeros((n,), dtype=bool)
    any_ext_fg_occ = np.zeros((n,), dtype=bool)

    for view in views:
        if hasattr(view, "project_world_points") and hasattr(view, "effective_valid_at"):
            u, v, z_exp = view.project_world_points(pts)
            h, w = int(view.height), int(view.width)
            min_d = float(view.min_depth_m)
            max_d = float(view.max_depth_m)
            K = view.intrinsics_3x3
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            T_wc = np.asarray(view.world_from_camera_4x4, dtype=np.float64)
            R_opt_wc = T_wc[:3, :3]
            t_wc = T_wc[:3, 3]
            in_fov = (
                (z_exp >= min_d)
                & (z_exp <= max_d)
                & (u >= 0.0)
                & (u < float(w))
                & (v >= 0.0)
                & (v < float(h))
            )
            if not np.any(in_fov):
                continue
            any_in_fov |= in_fov
            ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
            vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
            z_e = z_exp[in_fov]
            val_eff, z_sampled = view.effective_valid_at(vi, ui)
            fg_depth_occ = val_eff & (z_sampled <= (z_e + float(ray_free_margin_m)))
            excl = getattr(view, "exclude_mask", None)
            excl_s = np.asarray(excl[vi, ui], dtype=np.bool_) if excl is not None else np.zeros((len(ui),), dtype=bool)
        else:
            opt = view.world_to_optical(pts)
            z_exp = opt[:, 2]
            fx, fy, cx, cy = (float(val_k) for val_k in view.intrinsics_tuple)
            h, w = int(view.image_height), int(view.image_width)
            min_d = float(view.min_depth_m)
            max_d = float(view.max_depth_m)
            R_cam_wc = np.asarray(view._rot_wc(), dtype=np.float64)
            R_opt_wc = (
                R_cam_wc @ np.diag([1.0, -1.0, -1.0])
                if getattr(view, "camera_convention", "opencv") == "opengl"
                else R_cam_wc
            )
            t_wc = np.asarray(view.camera_position_m, dtype=np.float64).reshape(3)
            safe_z = np.where(z_exp > 1e-6, z_exp, 1.0)
            u = opt[:, 0] * (fx / safe_z) + cx
            v = opt[:, 1] * (fy / safe_z) + cy
            in_fov = (
                (z_exp >= min_d)
                & (z_exp <= max_d)
                & (u >= 0.0)
                & (u < float(w))
                & (v >= 0.0)
                & (v < float(h))
            )
            if not np.any(in_fov):
                continue
            any_in_fov |= in_fov
            ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
            vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
            z_e = z_exp[in_fov]
            z_sampled = np.asarray(view.depth_m[vi, ui], dtype=np.float64)
            val_eff = np.isfinite(z_sampled) & (z_sampled >= min_d) & (z_sampled <= max_d)
            vm = getattr(view, "valid_mask", None)
            if vm is not None:
                val_eff &= np.asarray(vm[vi, ui], dtype=np.bool_)
            excl = getattr(view, "exclude_mask", None)
            if excl is not None:
                excl_s = np.asarray(excl[vi, ui], dtype=np.bool_)
                val_eff &= ~excl_s
            else:
                excl_s = np.zeros((len(ui),), dtype=bool)
            fg_depth_occ = val_eff & (z_sampled <= (z_e + float(ray_free_margin_m)))

        fg_any = fg_depth_occ | excl_s
        if not np.any(fg_any):
            continue

        if not norm_rcaps or abs(fx) < 1e-9 or abs(fy) < 1e-9:
            any_ext_fg_occ[in_fov] |= fg_any
            continue

        self_occ_v = np.zeros((len(ui),), dtype=bool)
        ext_occ_v = np.zeros((len(ui),), dtype=bool)

        # 1. Unmasked foreground-occluded pixels: check whether the measured surface point q_obs
        #    belongs to the robot's own registered capsules (an external obstacle in front of the
        #    robot unprojects outside robot_capsules and remains external foreground_occlusion).
        if np.any(fg_depth_occ):
            idx_d = np.flatnonzero(fg_depth_occ)
            z_d = z_sampled[idx_d].astype(np.float64)
            x_c = (ui[idx_d].astype(np.float64) - cx) * z_d / fx
            y_c = (vi[idx_d].astype(np.float64) - cy) * z_d / fy
            q_obs = np.column_stack([x_c, y_c, z_d]) @ R_opt_wc.T + t_wc[None, :]
            hit_r = mask_points_in_world_capsules(q_obs, norm_rcaps, pad_m=float(ray_hit_pad_m))
            self_occ_v[idx_d[hit_r]] = True
            ext_occ_v[idx_d[~hit_r]] = True

        # 2. Masked pixels (`exclude_mask`): prefer raw depth surface verification when available,
        #    and fall back to 3D camera-ray vs robot-capsule intersection when masked depth is
        #    zeroed/invalid or dilated around the robot silhouette.
        if np.any(excl_s):
            idx_e = np.flatnonzero(excl_s)
            depth_arr = getattr(view, "depth_m", None)
            if depth_arr is not None:
                z_raw = np.asarray(depth_arr[vi[idx_e], ui[idx_e]], dtype=np.float64)
                val_raw = np.isfinite(z_raw) & (z_raw >= min_d) & (z_raw <= max_d)
                vm_raw = getattr(view, "valid_mask", None)
                if vm_raw is not None:
                    val_raw &= np.asarray(vm_raw[vi[idx_e], ui[idx_e]], dtype=np.bool_)
                front_raw = val_raw & (z_raw <= (z_e[idx_e] + float(ray_free_margin_m)))
            else:
                z_raw = np.zeros((len(idx_e),), dtype=np.float64)
                front_raw = np.zeros((len(idx_e),), dtype=bool)

            if np.any(front_raw):
                loc_f = np.flatnonzero(front_raw)
                idx_f = idx_e[loc_f]
                z_f = z_raw[loc_f]
                x_cf = (ui[idx_f].astype(np.float64) - cx) * z_f / fx
                y_cf = (vi[idx_f].astype(np.float64) - cy) * z_f / fy
                q_raw = np.column_stack([x_cf, y_cf, z_f]) @ R_opt_wc.T + t_wc[None, :]
                hit_rf = mask_points_in_world_capsules(q_raw, norm_rcaps, pad_m=float(ray_hit_pad_m))
                self_occ_v[idx_f[hit_rf]] = True
                ext_occ_v[idx_f[~hit_rf]] = True

            rem_mask = ~front_raw
            if np.any(rem_mask):
                idx_rem = idx_e[rem_mask]
                pts_fov = pts[in_fov]
                hit_ray = _rays_intersect_world_capsules(
                    t_wc,
                    pts_fov[idx_rem],
                    norm_rcaps,
                    pad_m=float(ray_hit_pad_m),
                    ray_margin_m=float(ray_free_margin_m),
                )
                self_occ_v[idx_rem[hit_ray]] = True
                ext_occ_v[idx_rem[~hit_ray]] = True

        any_self_occ[in_fov] |= self_occ_v
        any_ext_fg_occ[in_fov] |= ext_occ_v

    n_self_occ = int(np.count_nonzero(any_in_fov & any_self_occ))
    n_ext_occ = int(np.count_nonzero(any_in_fov & any_ext_fg_occ & (~any_self_occ)))
    n_occ_total = n_self_occ + n_ext_occ
    n_drop = int(np.count_nonzero(any_in_fov & (~any_self_occ) & (~any_ext_fg_occ)))
    n_oof = int(np.count_nonzero(~any_in_fov))
    counts = {
        "out_of_camera_fov": n_oof,
        "foreground_occlusion": n_ext_occ,
        "robot_self_occlusion": n_self_occ,
        "depth_dropout": n_drop,
        "no_observation": 0,
    }
    if n_occ_total > 0 and n_occ_total >= n_oof and n_occ_total >= n_drop:
        if n_self_occ > n_ext_occ:
            return "robot_self_occlusion", counts
        return "foreground_occlusion", counts
    if n_oof > 0 and n_oof >= n_drop:
        return "out_of_camera_fov", counts
    if n_drop > 0:
        return "depth_dropout", counts
    return "no_observation", counts


def robot_capsule_pad_m(voxel_size_m: float) -> float:
    """Unified physical self-exclusion margin around calibrated robot link capsules."""
    return min(0.022, max(0.010, float(voxel_size_m) + 0.010))


@dataclass(frozen=True)
class Capsule3D:
    """Rigid capsule expressed in the tool/effector local frame (or world frame for robot links)."""

    p0_local_m: tuple[float, float, float]
    p1_local_m: tuple[float, float, float]
    radius_m: float

    def __post_init__(self) -> None:
        p0 = np.asarray(self.p0_local_m, dtype=np.float64).reshape(3)
        p1 = np.asarray(self.p1_local_m, dtype=np.float64).reshape(3)
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            raise ValueError("Capsule3D endpoints must contain finite 3D coordinates")
        rad = float(self.radius_m)
        if not math.isfinite(rad) or rad < 0.0:
            raise ValueError("Capsule3D radius_m must be finite and non-negative")
        object.__setattr__(self, "p0_local_m", (float(p0[0]), float(p0[1]), float(p0[2])))
        object.__setattr__(self, "p1_local_m", (float(p1[0]), float(p1[1]), float(p1[2])))
        object.__setattr__(self, "radius_m", rad)

    def spine_samples_local(self, step_m: float = 0.015) -> np.ndarray:
        """Return ``(K, 3)`` points spaced along the capsule spine in local frame."""
        p0 = np.asarray(self.p0_local_m, dtype=np.float64)
        p1 = np.asarray(self.p1_local_m, dtype=np.float64)
        length = float(np.linalg.norm(p1 - p0))
        if length <= 1e-6:
            return p0.reshape(1, 3)
        n = max(2, int(math.ceil(length / max(float(step_m), 0.005))) + 1)
        ts = np.linspace(0.0, 1.0, n)[:, None]
        return (1.0 - ts) * p0[None, :] + ts * p1[None, :]

    def shell_probes_local(self, step_m: float = 0.025) -> np.ndarray:
        """Return compact local points covering spine + radial perimeter for free-space checks."""
        spine = self.spine_samples_local(step_m=step_m)
        if self.radius_m <= 0.004:
            return spine
        r = 0.72 * self.radius_m
        offsets = np.array(
            [
                [r, 0.0, 0.0],
                [-r, 0.0, 0.0],
                [0.0, r, 0.0],
                [0.0, -r, 0.0],
                [0.0, 0.0, r],
                [0.0, 0.0, -r],
            ],
            dtype=np.float64,
        )
        key_idx = sorted({0, len(spine) // 2, len(spine) - 1})
        shells = [spine]
        for idx in key_idx:
            shells.append(spine[idx][None, :] + offsets)
        return np.vstack(shells)

    def to_dict(self) -> dict[str, Any]:
        return {
            "p0_local_m": [round(float(v), 5) for v in self.p0_local_m],
            "p1_local_m": [round(float(v), 5) for v in self.p1_local_m],
            "radius_m": round(float(self.radius_m), 5),
        }


@dataclass(frozen=True)
class SweptSegmentResult:
    """Clearance receipt for one swept segment ``[waypoints[i] -> waypoints[i+1]]``."""

    segment_index: int
    status: str  # "clear" | "blocked" | "unknown"
    min_clearance_m: float | None
    observed_free_ratio: float
    occupied_voxel_count: int
    unobserved_voxel_count: int
    first_contact_xyz_m: tuple[float, float, float] | None
    blocking_entity_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_index": int(self.segment_index),
            "status": self.status,
            "min_clearance_m": round(float(self.min_clearance_m), 5) if self.min_clearance_m is not None else None,
            "observed_free_ratio": round(float(self.observed_free_ratio), 4),
            "occupied_voxel_count": int(self.occupied_voxel_count),
            "unobserved_voxel_count": int(self.unobserved_voxel_count),
            "first_contact_xyz_m": [round(float(v), 5) for v in self.first_contact_xyz_m] if self.first_contact_xyz_m is not None else None,
            "blocking_entity_id": self.blocking_entity_id,
        }


@dataclass(frozen=True)
class SweptCollisionVerdict:
    """Evidence-aware 3D swept collision & tri-state clearance verdict."""

    decision: str  # "clear" | "blocked" | "unknown"
    cursor: Any
    safe_travel_fraction: float
    safe_travel_distance_m: float
    total_path_length_m: float
    min_clearance_m: float | None
    observed_free_ratio: float
    first_blocking_segment: int | None
    first_blocking_xyz_m: tuple[float, float, float] | None
    blocking_entity_id: str | None
    segments: tuple[SweptSegmentResult, ...]
    reobservation_hint: Any | None
    latency_ms: float
    reason: str
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    collision_phase: str | None = None  # "transit" | "terminal_target" | None
    distance_to_goal_m: float | None = None
    unknown_cause: str | None = None  # "out_of_camera_fov" | "foreground_occlusion" | "robot_self_occlusion" | "depth_dropout" | "no_observation" | ... | None
    camera_repositioning_supported: bool = False

    def __post_init__(self) -> None:
        if self.decision not in CLEARANCE_DECISIONS:
            raise ValueError(f"Invalid clearance decision {self.decision!r}")
        if self.unknown_cause is not None and self.unknown_cause not in CLEARANCE_UNKNOWN_CAUSES:
            raise ValueError(f"Invalid unknown_cause {self.unknown_cause!r}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, "camera_repositioning_supported", bool(self.camera_repositioning_supported))

    def to_dict(self) -> dict[str, Any]:
        hint_d = (
            self.reobservation_hint.to_dict()
            if hasattr(self.reobservation_hint, "to_dict")
            else (dict(self.reobservation_hint) if isinstance(self.reobservation_hint, Mapping) else None)
        )
        return {
            "decision": self.decision,
            "cursor": _cursor_to_dict(self.cursor),
            "safe_travel_fraction": round(float(self.safe_travel_fraction), 5),
            "safe_travel_distance_m": round(float(self.safe_travel_distance_m), 5),
            "total_path_length_m": round(float(self.total_path_length_m), 5),
            "min_clearance_m": round(float(self.min_clearance_m), 5) if self.min_clearance_m is not None else None,
            "observed_free_ratio": round(float(self.observed_free_ratio), 4),
            "first_blocking_segment": self.first_blocking_segment,
            "first_blocking_xyz_m": [round(float(v), 5) for v in self.first_blocking_xyz_m] if self.first_blocking_xyz_m is not None else None,
            "blocking_entity_id": self.blocking_entity_id,
            "collision_phase": self.collision_phase,
            "distance_to_goal_m": round(float(self.distance_to_goal_m), 5) if self.distance_to_goal_m is not None else None,
            "unknown_cause": self.unknown_cause,
            "camera_repositioning_supported": bool(self.camera_repositioning_supported),
            "segments": [seg.to_dict() for seg in self.segments],
            "reobservation_hint": hint_d,
            "latency_ms": round(float(self.latency_ms), 4),
            "reason": self.reason,
            "metrics": dict(self.metrics),
        }


def _pack_voxel_keys(ijk: np.ndarray) -> np.ndarray:
    """Pack int32 ``(N, 3)`` voxel coordinates (in ``[-500000, +500000]``) into unique int64 keys."""
    arr = np.asarray(ijk, dtype=np.int64)
    off = 1 << 20
    return ((arr[:, 0] + off) << 42) | ((arr[:, 1] + off) << 21) | (arr[:, 2] + off)


_OFFSETS_27 = np.array(
    [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=np.int32,
)


def _normalize_waypoint_se3(wp: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(wp, dtype=np.float64)
    if arr.shape == (3,):
        if not np.isfinite(arr).all():
            raise ValueError("Waypoint 3D position must be finite")
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = arr
        return T
    if arr.shape == (4, 4):
        if not np.isfinite(arr).all():
            raise ValueError("Waypoint 4x4 SE(3) transform must be finite")
        R_in = arr[:3, :3]
        if float(np.max(np.abs(R_in.T @ R_in - np.eye(3)))) < 1e-5 and float(np.linalg.det(R_in)) > 0.0:
            rot = R_in
        else:
            u, _, vt = np.linalg.svd(R_in)
            rot = u @ vt
            if float(np.linalg.det(rot)) < 0.0:
                u[:, -1] *= -1.0
                rot = u @ vt
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rot
        T[:3, 3] = arr[:3, 3]
        return T
    raise ValueError(f"Waypoint must have shape (3,) or (4, 4), got {arr.shape}")


def _so3_relative_angle_and_axis(
    R0: np.ndarray,
    R1: np.ndarray,
) -> tuple[float, np.ndarray | None]:
    """Return exact SO(3) geodesic angle ``ang in [0, pi]`` and unit axis (when ``ang < pi - 1e-3``).

    Uses ``atan2(||skew(dR)||, (tr(dR) - 1) / 2)`` so small rotations retain full float64 precision
    without the catastrophic cancellation of ``acos((tr(dR) - 1) / 2)``.
    """
    if np.array_equal(R0, R1):
        return 0.0, None
    dR = R0.T @ R1
    v = 0.5 * np.array(
        [dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]],
        dtype=np.float64,
    )
    v_norm = float(np.linalg.norm(v))
    cos_ang = float(np.clip(0.5 * (dR[0, 0] + dR[1, 1] + dR[2, 2] - 1.0), -1.0, 1.0))
    ang = float(math.atan2(v_norm, cos_ang))
    if ang < (math.pi - 1e-3) and v_norm > 0.0:
        return ang, v / v_norm
    return ang, None


def _interpolate_so3_at_alphas(
    R0: np.ndarray,
    R1: np.ndarray,
    alphas: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Interpolate SO(3) geodesic ``R0 -> R1`` at exact ``alphas in [0, 1]``.

    Stably interpolates arbitrarily small rotations (including ``ang <= 1e-5`` rad) via exact
    skew-axis Rodrigues with ``2 * sin(theta / 2)**2`` (no small-angle cancellation), falls back
    to quaternion SLERP near ``pi``, and preserves exact ``R0``/``R1`` at ``alpha == 0``/``1``.
    """
    ang, ax = _so3_relative_angle_and_axis(R0, R1)
    if ang == 0.0:
        rots = np.repeat(R0[None, :, :], len(alphas), axis=0)
    elif ax is not None:
        K = np.array(
            [[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]],
            dtype=np.float64,
        )
        K2 = K @ K
        thetas = alphas * ang
        sin_t = np.sin(thetas)[:, None, None]
        one_minus_cos = (2.0 * (np.sin(0.5 * thetas) ** 2))[:, None, None]
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]
        d_rots = eye3 + sin_t * K[None, :, :] + one_minus_cos * K2[None, :, :]
        rots = R0[None, :, :] @ d_rots
    else:
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1], axis=0)))
        rots = np.asarray(slerp(alphas).as_matrix(), dtype=np.float64)

    if len(alphas) > 0:
        zero_mask = alphas == 0.0
        if np.any(zero_mask):
            rots[zero_mask] = R0
        one_mask = alphas == 1.0
        if np.any(one_mask):
            rots[one_mask] = R1
    return rots, ang


def _interpolate_se3_segment(
    T0: np.ndarray,
    T1: np.ndarray,
    *,
    step_m: float,
    rot_step_rad: float = 0.12,
    held_radius_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Interpolate SE(3) poses along ``[T0 -> T1]`` using linear translation + exact SO(3) geodesic."""
    p0 = T0[:3, 3]
    p1 = T1[:3, 3]
    seg_len = float(np.linalg.norm(p1 - p0))
    R0 = T0[:3, :3]
    R1 = T1[:3, :3]
    ang, _ = _so3_relative_angle_and_axis(R0, R1)

    eff_arc = ang * max(0.0, float(held_radius_m))
    n_trans = int(math.ceil(max(seg_len, eff_arc) / max(float(step_m), 0.003)))
    n_rot = int(math.ceil(ang / max(float(rot_step_rad), 0.02))) if ang > 0.0 else 0
    n_steps = max(1, n_trans, n_rot)
    ts = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)

    rots, _ = _interpolate_so3_at_alphas(R0, R1, ts)
    trans = (1.0 - ts[:, None]) * p0[None, :] + ts[:, None] * p1[None, :]
    trans[0] = p0
    trans[-1] = p1
    return rots, trans, ts, seg_len


def _obb_local_probes_from_parts(
    center_local: np.ndarray,
    rot_local: np.ndarray,
    half_ext: np.ndarray,
) -> np.ndarray:
    """Return 15 representative points (center + 8 corners + 6 face centers) in tool local frame."""
    hx, hy, hz = float(half_ext[0]), float(half_ext[1]), float(half_ext[2])
    local_box = np.array(
        [
            [0.0, 0.0, 0.0],
            [hx, hy, hz],
            [hx, hy, -hz],
            [hx, -hy, hz],
            [hx, -hy, -hz],
            [-hx, hy, hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [-hx, -hy, -hz],
            [hx, 0.0, 0.0],
            [-hx, 0.0, 0.0],
            [0.0, hy, 0.0],
            [0.0, -hy, 0.0],
            [0.0, 0.0, hz],
            [0.0, 0.0, -hz],
        ],
        dtype=np.float64,
    )
    return local_box @ rot_local.T + center_local[None, :]


def _obb_local_probes(obb: OrientedBox3D) -> np.ndarray:
    """Return 15 representative points (center + 8 corners + 6 face centers) in tool local frame."""
    return _obb_local_probes_from_parts(
        obb.center_array(),
        obb.rotation_matrix(),
        0.5 * obb.extents_array(),
    )


def _capsule_sdf_points(pts_world: np.ndarray, a_w: np.ndarray, b_w: np.ndarray, radius_m: float) -> np.ndarray:
    """Signed distance from ``(N, 3)`` world points to a rigid capsule ``(a_w, b_w, radius_m)`` (<=0 inside)."""
    ab = b_w - a_w
    ab_sq = float(np.dot(ab, ab))
    if ab_sq <= 1e-12:
        return np.linalg.norm(pts_world - a_w[None, :], axis=1) - float(radius_m)
    t = np.clip(((pts_world - a_w[None, :]) @ ab) / ab_sq, 0.0, 1.0)
    proj = a_w[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts_world - proj, axis=1) - float(radius_m)


def normalize_world_capsules(
    capsules: Sequence[Capsule3D | Mapping[str, Any]] | None,
) -> tuple[Capsule3D, ...]:
    """Normalize a sequence of world-frame ``Capsule3D`` or dict specs into immutable ``Capsule3D`` tuples."""
    if not capsules:
        return ()
    out: list[Capsule3D] = []
    for item in capsules:
        if isinstance(item, Capsule3D):
            out.append(item)
        elif isinstance(item, Mapping):
            p0 = item.get("p0_xyz_m", item.get("p0_local_m"))
            p1 = item.get("p1_xyz_m", item.get("p1_local_m"))
            if p0 is None or p1 is None or "radius_m" not in item:
                raise ValueError("World capsule mapping requires p0_xyz_m/p1_xyz_m (or p0_local_m/p1_local_m) and radius_m")
            out.append(
                Capsule3D(
                    p0_local_m=(float(p0[0]), float(p0[1]), float(p0[2])),
                    p1_local_m=(float(p1[0]), float(p1[1]), float(p1[2])),
                    radius_m=float(item["radius_m"]),
                )
            )
        else:
            raise TypeError(f"Expected Capsule3D or mapping for robot_link_capsules_world, got {type(item).__name__}")
    return tuple(out)


def mask_points_in_world_capsules(
    pts_world: np.ndarray,
    capsules: Sequence[Capsule3D],
    *,
    pad_m: float = 0.008,
) -> np.ndarray:
    """Return boolean mask ``(N,)`` where True iff world point lies within ``radius_m + pad_m`` of any capsule."""
    n = len(pts_world)
    m = len(capsules)
    if n == 0 or m == 0:
        return np.zeros((n,), dtype=bool)
    hit = np.zeros((n,), dtype=bool)
    pad = max(0.0, float(pad_m))

    a_arr = np.empty((m, 3), dtype=np.float64)
    b_arr = np.empty((m, 3), dtype=np.float64)
    r_arr = np.empty((m,), dtype=np.float64)
    for i, cap in enumerate(capsules):
        a_arr[i] = cap.p0_local_m
        b_arr[i] = cap.p1_local_m
        r_arr[i] = float(cap.radius_m) + pad

    lo_all = np.minimum(a_arr, b_arr) - r_arr[:, None]
    hi_all = np.maximum(a_arr, b_arr) + r_arr[:, None]
    u_lo = lo_all.min(axis=0)
    u_hi = hi_all.max(axis=0)

    in_union = (
        (pts_world[:, 0] >= u_lo[0]) & (pts_world[:, 0] <= u_hi[0])
        & (pts_world[:, 1] >= u_lo[1]) & (pts_world[:, 1] <= u_hi[1])
        & (pts_world[:, 2] >= u_lo[2]) & (pts_world[:, 2] <= u_hi[2])
    )
    if not np.any(in_union):
        return hit

    cand_idx = np.flatnonzero(in_union)
    sub = pts_world[cand_idx]
    k = len(sub)
    if k * m <= 260_000:
        ab = b_arr - a_arr
        ab_len2 = np.sum(ab * ab, axis=1)
        safe_len2 = np.where(ab_len2 > 1e-12, ab_len2, 1.0)
        ap = sub[:, None, :] - a_arr[None, :, :]
        t = np.sum(ap * ab[None, :, :], axis=2) / safe_len2[None, :]
        t = np.where(ab_len2[None, :] > 1e-12, np.clip(t, 0.0, 1.0), 0.0)
        closest = a_arr[None, :, :] + t[:, :, None] * ab[None, :, :]
        diff = sub[:, None, :] - closest
        d2 = np.sum(diff * diff, axis=2)
        r_thr2 = (r_arr + 1e-6) ** 2
        sub_hit = np.any(d2 <= r_thr2[None, :], axis=1)
        if np.any(sub_hit):
            hit[cand_idx[sub_hit]] = True
        return hit

    sub_hit = np.zeros((k,), dtype=bool)
    for i in range(m):
        lo = lo_all[i]
        hi = hi_all[i]
        c_i = (
            (~sub_hit)
            & (sub[:, 0] >= lo[0]) & (sub[:, 0] <= hi[0])
            & (sub[:, 1] >= lo[1]) & (sub[:, 1] <= hi[1])
            & (sub[:, 2] >= lo[2]) & (sub[:, 2] <= hi[2])
        )
        if np.any(c_i):
            idx_i = np.flatnonzero(c_i)
            inside = _capsule_sdf_points(sub[idx_i], a_arr[i], b_arr[i], float(r_arr[i])) <= 1e-6
            if np.any(inside):
                sub_hit[idx_i[inside]] = True
    if np.any(sub_hit):
        hit[cand_idx[sub_hit]] = True
    return hit


def _box_sdf_points(pts_world: np.ndarray, obb_center_w: np.ndarray, obb_rot_w: np.ndarray, half_ext: np.ndarray) -> np.ndarray:
    """Exact unsigned distance from ``(N, 3)`` world points to a rotated 3D box (0 inside)."""
    rel = pts_world - obb_center_w[None, :]
    local = rel @ obb_rot_w
    excess = np.maximum(np.abs(local) - half_ext[None, :], 0.0)
    return np.linalg.norm(excess, axis=1)


def _classify_probes_observed_free_detailed(
    probes_w: np.ndarray,
    views: Sequence[CalibratedViewAdapter],
    *,
    ray_free_margin_m: float = 0.012,
) -> tuple[np.ndarray, int]:
    """Return ``(free_mask, far_plane_free_count)`` where ``free_mask[i]`` is True iff >=1 view certifies probe free."""
    n = len(probes_w)
    if n == 0 or not views:
        return np.zeros((n,), dtype=bool), 0
    free_mask = np.zeros((n,), dtype=bool)
    far_plane_free_count = 0
    for view in views:
        rem_idx = np.flatnonzero(~free_mask)
        if len(rem_idx) == 0:
            break
        u, v, z_exp = view.project_world_points(probes_w[rem_idx])
        h, w = view.height, view.width
        in_fov = (
            (z_exp >= view.min_depth_m)
            & (z_exp <= view.max_depth_m)
            & (u >= 0.0)
            & (u < float(w))
            & (v >= 0.0)
            & (v < float(h))
        )
        if not np.any(in_fov):
            continue
        sub_idx = rem_idx[in_fov]
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        val, z_sampled = view.effective_valid_at(vi, ui)
        if np.any(val):
            z_obs = z_sampled[val]
            z_e = z_exp[in_fov][val]
            carved = z_obs > (z_e + float(ray_free_margin_m))
            if np.any(carved):
                free_mask[sub_idx[val][carved]] = True
        if view.far_plane_is_free_space:
            unval = ~val
            if np.any(unval):
                fp_free = view.far_plane_free_at(vi[unval], ui[unval])
                if np.any(fp_free):
                    newly_free = sub_idx[unval][fp_free]
                    free_mask[newly_free] = True
                    far_plane_free_count += int(len(newly_free))
    return free_mask, far_plane_free_count


def _classify_probes_observed_free(
    probes_w: np.ndarray,
    views: Sequence[CalibratedViewAdapter],
    *,
    ray_free_margin_m: float = 0.012,
) -> np.ndarray:
    """Return boolean mask ``(M,)`` where True iff >=1 calibrated view certifies the probe free."""
    free_mask, _ = _classify_probes_observed_free_detailed(
        probes_w,
        views,
        ray_free_margin_m=ray_free_margin_m,
    )
    return free_mask


def _classify_probes_in_localized_exclude_mask(
    probes_w: np.ndarray,
    views: Sequence[CalibratedViewAdapter],
    *,
    max_depth_behind_m: float = 0.05,
    ray_free_margin_m: float = 0.012,
    max_view_mask_fraction: float = 0.85,
) -> np.ndarray:
    """Identify probes inside ``V_tool(T0)`` projecting onto a localized robot ``exclude_mask``."""
    n = len(probes_w)
    if n == 0 or not views:
        return np.zeros((n,), dtype=bool)
    self_masked = np.zeros((n,), dtype=bool)
    for view in views:
        em = view.exclude_mask
        if em is None:
            continue
        if float(np.mean(em)) >= float(max_view_mask_fraction):
            continue
        rem_idx = np.flatnonzero(~self_masked)
        if len(rem_idx) == 0:
            break
        u, v, z_exp = view.project_world_points(probes_w[rem_idx])
        h, w = view.height, view.width
        in_fov = (
            (z_exp >= view.min_depth_m)
            & (z_exp <= view.max_depth_m)
            & (u >= 0.0)
            & (u < float(w))
            & (v >= 0.0)
            & (v < float(h))
        )
        if not np.any(in_fov):
            continue
        sub_idx = rem_idx[in_fov]
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        in_em = np.asarray(em[vi, ui], dtype=np.bool_)
        if not np.any(in_em):
            continue
        em_idx = sub_idx[in_em]
        z_raw = view.depth_m[vi[in_em], ui[in_em]].astype(np.float64)
        z_e = z_exp[in_fov][in_em]
        valid_raw = np.isfinite(z_raw) & (z_raw >= view.min_depth_m) & (z_raw <= view.max_depth_m)
        if view.valid_mask is not None:
            valid_raw &= np.asarray(view.valid_mask[vi[in_em], ui[in_em]], dtype=np.bool_)
        front_tol = max(0.06, float(max_depth_behind_m))
        core_robot = valid_raw & (z_raw >= (z_e - front_tol)) & (z_raw <= (z_e + float(max_depth_behind_m)))
        if not np.any(core_robot):
            continue
        border_bg = valid_raw & (z_raw > (z_e + float(ray_free_margin_m)))
        confirmed = core_robot | border_bg
        if np.any(confirmed):
            self_masked[em_idx[confirmed]] = True
    return self_masked


def _classify_probes_in_self_robot_capsules(
    probes_w: np.ndarray,
    views: Sequence[CalibratedViewAdapter],
    robot_capsules: Sequence[Capsule3D],
    *,
    probe_strict_pad_m: float = 0.006,
    front_margin_pad_m: float = 0.018,
    ray_hit_pad_m: float = 0.018,
    held_hit_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    robot_confirmed_globally: bool = False,
    max_view_mask_fraction: float = 0.85,
) -> np.ndarray:
    """Certify probes inside ``robot_capsules`` free of external obstacles via calibrated ray confirmation.

    Pure rigid-body + projective-ray physics:
    - A probe strictly inside ``robot_capsules`` (``probe_strict_pad_m``) is certified free iff at
      least one calibrated view directly observes the robot link along that camera ray (the
      unprojected measured surface point ``q_obs`` lies inside ``robot_capsules`` with
      ``ray_hit_pad_m``, or inside ``held_hit_fn`` when robot links are confirmed). This guarantees
      no closer external occluder sits in front of the robot link and never clears blind pockets
      behind the arm, out-of-FOV space, or links hidden behind external walls.
    - A probe in the thin front-of-arm margin shell (``front_margin_pad_m``, absorbing
      ``ray_free_margin_m`` right in front of the robot arm) is certified ONLY when
      ``z_obs >= z_exp - 0.006`` (strictly in front of or on the observed robot front surface).
    """
    n = len(probes_w)
    if n == 0 or not views or not robot_capsules:
        return np.zeros((n,), dtype=bool)
    eff_front_pad = max(float(probe_strict_pad_m), float(front_margin_pad_m))
    in_front = mask_points_in_world_capsules(probes_w, robot_capsules, pad_m=eff_front_pad)
    if not np.any(in_front):
        return np.zeros((n,), dtype=bool)
    cand_all_idx = np.flatnonzero(in_front)
    in_strict_cand = mask_points_in_world_capsules(
        probes_w[cand_all_idx],
        robot_capsules,
        pad_m=float(probe_strict_pad_m),
    )
    cleared_cand = np.zeros((len(cand_all_idx),), dtype=bool)

    for view in views:
        rem_local = np.flatnonzero(~cleared_cand)
        if len(rem_local) == 0:
            break
        pts_rem = probes_w[cand_all_idx[rem_local]]
        u, v, z_exp = view.project_world_points(pts_rem)
        h, w = view.height, view.width
        in_fov = (
            (z_exp >= view.min_depth_m)
            & (z_exp <= view.max_depth_m)
            & (u >= 0.0)
            & (u < float(w))
            & (v >= 0.0)
            & (v < float(h))
        )
        if not np.any(in_fov):
            continue
        fov_local = rem_local[in_fov]
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        z_e = z_exp[in_fov]
        val, z_obs = view.effective_valid_at(vi, ui)
        em = view.exclude_mask
        if em is not None and float(np.mean(em)) < float(max_view_mask_fraction):
            in_em = (~val) & np.asarray(em[vi, ui], dtype=np.bool_)
            if np.any(in_em):
                z_raw = np.asarray(view.depth_m[vi[in_em], ui[in_em]], dtype=np.float64)
                val_raw = np.isfinite(z_raw) & (z_raw >= view.min_depth_m) & (z_raw <= view.max_depth_m)
                if view.valid_mask is not None:
                    val_raw &= np.asarray(view.valid_mask[vi[in_em], ui[in_em]], dtype=np.bool_)
                if np.any(val_raw):
                    em_idx = np.flatnonzero(in_em)[val_raw]
                    val[em_idx] = True
                    z_obs[em_idx] = z_raw[val_raw]
        if not np.any(val):
            continue
        v_local = fov_local[val]
        z_v = z_obs[val]
        z_ev = z_e[val]
        K = view.intrinsics_3x3
        fx = float(K[0, 0])
        fy = float(K[1, 1])
        if abs(fx) < 1e-9 or abs(fy) < 1e-9:
            continue
        cx = float(K[0, 2])
        cy = float(K[1, 2])
        R_wc = view.world_from_camera_4x4[:3, :3]
        t_wc = view.world_from_camera_4x4[:3, 3]
        x_c = (ui[val].astype(np.float64) - cx) * z_v / fx
        y_c = (vi[val].astype(np.float64) - cy) * z_v / fy
        q_obs = np.column_stack([x_c, y_c, z_v]) @ R_wc.T + t_wc[None, :]
        hit_robot = mask_points_in_world_capsules(q_obs, robot_capsules, pad_m=float(ray_hit_pad_m))
        strict_v = in_strict_cand[v_local]
        ok_v = hit_robot & (strict_v | (z_v >= (z_ev - 0.006)))
        if held_hit_fn is not None and (robot_confirmed_globally or bool(np.any(hit_robot))):
            rem_h = strict_v & (~ok_v)
            if np.any(rem_h):
                ok_v[rem_h] = held_hit_fn(q_obs[rem_h])
        if np.any(ok_v):
            cleared_cand[v_local[ok_v]] = True

    out = np.zeros((n,), dtype=bool)
    if np.any(cleared_cand):
        out[cand_all_idx[cleared_cand]] = True
    return out


def _view_calibration_sig(view: CalibratedViewAdapter) -> bytes:
    """Fast 16-byte fingerprint of camera intrinsics, pose, resolution, and valid depth range."""
    h = hashlib.blake2b(digest_size=16)
    h.update(
        f"{view.camera_id}:{view.height}x{view.width}:{view.min_depth_m:.6f}:{view.max_depth_m:.6f}:fp={int(bool(view.far_plane_is_free_space))}".encode("utf-8")
    )
    k = np.ascontiguousarray(view.intrinsics_3x3, dtype=np.float64)
    t = np.ascontiguousarray(view.world_from_camera_4x4, dtype=np.float64)
    h.update(k.data)
    h.update(t.data)
    return h.digest()


def _view_content_sig(view: CalibratedViewAdapter) -> bytes:
    """Fast 16-byte fingerprint of depth + validity/exclusion masks (BLAKE2b, <0.2 ms at 640x480)."""
    h = hashlib.blake2b(digest_size=16)
    d = view.depth_m if view.depth_m.flags["C_CONTIGUOUS"] else np.ascontiguousarray(view.depth_m)
    h.update(str(d.dtype).encode("ascii"))
    h.update(d.data)
    if view.valid_mask is not None:
        vm = view.valid_mask if view.valid_mask.flags["C_CONTIGUOUS"] else np.ascontiguousarray(view.valid_mask, dtype=np.bool_)
        h.update(b"V1")
        h.update(vm.data)
    else:
        h.update(b"V0")
    if view.exclude_mask is not None:
        em = view.exclude_mask if view.exclude_mask.flags["C_CONTIGUOUS"] else np.ascontiguousarray(view.exclude_mask, dtype=np.bool_)
        h.update(b"E1")
        h.update(em.data)
    else:
        h.update(b"E0")
    return h.digest()


def _freeze_view_adapter(view: CalibratedViewAdapter) -> CalibratedViewAdapter:
    """Return an immutable view adapter whose depth/mask buffers cannot be mutated under historical snapshots."""
    depth = view.depth_m
    if depth.flags.writeable:
        depth = np.array(depth, dtype=np.float32, copy=True)
        depth.setflags(write=False)
    vm = view.valid_mask
    if vm is not None and vm.flags.writeable:
        vm = np.array(vm, dtype=np.bool_, copy=True)
        vm.setflags(write=False)
    em = view.exclude_mask
    if em is not None and em.flags.writeable:
        em = np.array(em, dtype=np.bool_, copy=True)
        em.setflags(write=False)
    k = view.intrinsics_3x3
    if k.flags.writeable:
        k = np.array(k, dtype=np.float64, copy=True)
        k.setflags(write=False)
    t = view.world_from_camera_4x4
    if t.flags.writeable:
        t = np.array(t, dtype=np.float64, copy=True)
        t.setflags(write=False)
    if depth is view.depth_m and vm is view.valid_mask and em is view.exclude_mask and k is view.intrinsics_3x3 and t is view.world_from_camera_4x4:
        return view
    return CalibratedViewAdapter(
        camera_id=view.camera_id,
        rgb_u8=view.rgb_u8,
        depth_m=depth,
        intrinsics_3x3=k,
        world_from_camera_4x4=t,
        min_depth_m=view.min_depth_m,
        max_depth_m=view.max_depth_m,
        valid_mask=vm,
        exclude_mask=em,
        camera_role=view.camera_role,
        far_plane_is_free_space=bool(view.far_plane_is_free_space),
    )


@dataclass(frozen=True)
class _ClearanceFieldSnapshot:
    """Immutable versioned clearance-field snapshot supporting historical cursor queries."""

    version: int
    voxel_keys: np.ndarray
    voxel_xyz: np.ndarray
    views_by_cam: Mapping[str, CalibratedViewAdapter]
    denoised_isolated_voxel_count: int = 0
    robot_link_capsules_world: tuple[Capsule3D, ...] = ()
    robot_capsule_filtered_points: int = 0


def _segment_segment_distance_3d(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact 3D distance and closest point pair between finite line segments ``[p0, p1]`` and ``[q0, q1]``."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-12
    if a <= eps and e <= eps:
        c1, c2 = p0, q0
        return float(np.linalg.norm(c1 - c2)), c1, c2
    if a <= eps:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > eps else 0.0
            t_nom = b * s + f
            if t_nom < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t_nom > e:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
            else:
                t = t_nom / e
    c1 = p0 + s * d1
    c2 = q0 + t * d2
    return float(np.linalg.norm(c1 - c2)), c1, c2


def _capsule_capsule_clearance_3d(
    cap_a: Capsule3D,
    cap_b: Capsule3D,
) -> tuple[float, np.ndarray]:
    """Exact signed surface clearance and witness point between two world-frame capsules."""
    p0 = np.asarray(cap_a.p0_local_m, dtype=np.float64)
    p1 = np.asarray(cap_a.p1_local_m, dtype=np.float64)
    q0 = np.asarray(cap_b.p0_local_m, dtype=np.float64)
    q1 = np.asarray(cap_b.p1_local_m, dtype=np.float64)
    dist, c1, c2 = _segment_segment_distance_3d(p0, p1, q0, q1)
    clr = dist - (float(cap_a.radius_m) + float(cap_b.radius_m))
    return clr, 0.5 * (c1 + c2)


def _capsule_obb_clearance_3d(
    cap: Capsule3D,
    obb_c: np.ndarray,
    obb_R: np.ndarray,
    obb_h: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Signed surface clearance and witness point between a world-frame capsule and an OBB."""
    p0 = np.asarray(cap.p0_local_m, dtype=np.float64)
    p1 = np.asarray(cap.p1_local_m, dtype=np.float64)
    seg_len = float(np.linalg.norm(p1 - p0))
    n = 1 if seg_len <= 1e-6 else max(5, int(math.ceil(seg_len / 0.010)) + 1)
    ts = np.linspace(0.0, 1.0, n, dtype=np.float64)
    pts = (1.0 - ts[:, None]) * p0[None, :] + ts[:, None] * p1[None, :]
    d_vals = _box_sdf_points(pts, obb_c, obb_R, obb_h)
    best_i = int(np.argmin(d_vals))
    if n > 2:
        t_lo = float(ts[max(0, best_i - 1)])
        t_hi = float(ts[min(n - 1, best_i + 1)])
        ts_ref = np.linspace(t_lo, t_hi, 9, dtype=np.float64)
        pts_ref = (1.0 - ts_ref[:, None]) * p0[None, :] + ts_ref[:, None] * p1[None, :]
        d_ref = _box_sdf_points(pts_ref, obb_c, obb_R, obb_h)
        best_r = int(np.argmin(d_ref))
        if float(d_ref[best_r]) < float(d_vals[best_i]):
            pts = pts_ref
            d_vals = d_ref
            best_i = best_r
    sp_pt = pts[best_i]
    # Project best spine point onto the OBB surface for an exact witness point
    loc = obb_R.T @ (sp_pt - obb_c)
    clamped = np.clip(loc, -obb_h, obb_h)
    box_pt = obb_c + obb_R @ clamped
    return float(d_vals[best_i]) - float(cap.radius_m), 0.5 * (sp_pt + box_pt)


def _obb_obb_clearance_3d(
    c1: np.ndarray,
    R1: np.ndarray,
    h1: np.ndarray,
    c2: np.ndarray,
    R2: np.ndarray,
    h2: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact 15-axis SAT intersection test + tight signed clearance between two 3D OBBs."""
    t_vec = c2 - c1
    axes: list[np.ndarray] = [R1[:, 0], R1[:, 1], R1[:, 2], R2[:, 0], R2[:, 1], R2[:, 2]]
    for i in range(3):
        for j in range(3):
            cr = np.cross(R1[:, i], R2[:, j])
            cn = float(np.linalg.norm(cr))
            if cn > 1e-6:
                axes.append(cr / cn)
    max_sep = -np.inf
    for ax in axes:
        proj_t = abs(float(np.dot(t_vec, ax)))
        r1 = float(np.sum(h1 * np.abs(R1.T @ ax)))
        r2 = float(np.sum(h2 * np.abs(R2.T @ ax)))
        sep = proj_t - (r1 + r2)
        if sep > max_sep:
            max_sep = sep
    if max_sep <= 0.0:
        # Overlapping OBBs: exact SAT penetration depth (<= 0.0) and midpoint witness
        return float(max_sep), 0.5 * (c1 + c2)
    # Separated OBBs: evaluate symmetric surface probe points against both OBB SDFs
    p1_loc = _obb_local_probes_from_parts(np.zeros((3,), dtype=np.float64), np.eye(3, dtype=np.float64), h1)
    p2_loc = _obb_local_probes_from_parts(np.zeros((3,), dtype=np.float64), np.eye(3, dtype=np.float64), h2)
    p1_w = (R1 @ p1_loc.T).T + c1[None, :]
    p2_w = (R2 @ p2_loc.T).T + c2[None, :]
    d12 = _box_sdf_points(p1_w, c2, R2, h2)
    d21 = _box_sdf_points(p2_w, c1, R1, h1)
    i12 = int(np.argmin(d12))
    i21 = int(np.argmin(d21))
    if float(d12[i12]) <= float(d21[i21]):
        d_est = max(float(max_sep), float(d12[i12]))
        w_pt = p1_w[i12]
    else:
        d_est = max(float(max_sep), float(d21[i21]))
        w_pt = p2_w[i21]
    return d_est, w_pt
