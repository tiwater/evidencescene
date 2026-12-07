"""Multi-frame 3D swept collision & tri-state clearance field (EvidenceScene v4 Pillar 2).

Implements ``VolumetricClearanceField`` and ``check_swept_clearance``:
- Multi-frame voxel occupancy fusion with calibrated depth-ray dynamic free-space carving
  (respecting ``valid_mask`` and ``exclude_mask``).
- Exact swept tool capsule(s) + rotated held-object OBB collision queries along arbitrary
  3D waypoints (translation interpolation + quaternion SLERP for SE(3) waypoints).
- Strict tri-state epistemic clearance (``occupied`` / ``observed_free`` / ``unknown``):
  under the default ``unknown_policy="conservative"``, unobserved/occluded blind pockets
  along a swept path cap ``safe_travel_distance_m`` and return ``decision="unknown"``
  with a structured reobservation hint — never silently reporting ``"clear"``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import math
import threading
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from evidencescene.volumetric.geometry_ops import (
    _backproject_view_points,
    _classify_swept_collision_phase,
    _resolve_swept_goal_exclusion,
)
from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    ObjectState3D,
    OrientedBox3D,
    _cursor_to_dict,
)

CLEARANCE_DECISIONS = frozenset({"clear", "blocked", "unknown"})
UNKNOWN_POLICIES = frozenset({"conservative", "allow_unknown_with_ratio"})
HELD_OBB_FRAMES = frozenset({"tool", "world"})


@dataclass(frozen=True)
class Capsule3D:
    """Rigid capsule expressed in the tool/effector local frame."""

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
        # Attach radial shell probes at endpoints and midpoint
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

    def __post_init__(self) -> None:
        if self.decision not in CLEARANCE_DECISIONS:
            raise ValueError(f"Invalid clearance decision {self.decision!r}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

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
        # Fast path: skip SVD when R_in is already a valid orthonormal rotation matrix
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


def _interpolate_se3_segment(
    T0: np.ndarray,
    T1: np.ndarray,
    *,
    step_m: float,
    rot_step_rad: float = 0.12,
    held_radius_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Interpolate SE(3) poses along ``[T0 -> T1]`` using linear translation + exact SO(3) geodesic (SLERP).

    Returns ``(rots (P, 3, 3), trans (P, 3), alphas (P,), seg_len_m)``.
    """
    p0 = T0[:3, 3]
    p1 = T1[:3, 3]
    seg_len = float(np.linalg.norm(p1 - p0))
    R0 = T0[:3, :3]
    R1 = T1[:3, :3]
    dR = R0.T @ R1
    tr = float(np.clip(0.5 * (dR[0, 0] + dR[1, 1] + dR[2, 2] - 1.0), -1.0, 1.0))
    ang = float(math.acos(tr))

    eff_arc = ang * max(0.0, float(held_radius_m))
    n_trans = int(math.ceil(max(seg_len, eff_arc) / max(float(step_m), 0.003)))
    n_rot = int(math.ceil(ang / max(float(rot_step_rad), 0.02))) if ang > 1e-4 else 0
    n_steps = max(1, n_trans, n_rot)
    ts = np.linspace(0.0, 1.0, n_steps + 1)

    if ang <= 1e-5:
        rots = np.repeat(R0[None, :, :], len(ts), axis=0)
    elif ang < (math.pi - 1e-3):
        # Exact SO(3) geodesic Rodrigues formula R0 @ exp(t * log(R0.T @ R1)) == quaternion SLERP, 40x faster!
        s_ang = math.sin(ang)
        ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64) / (2.0 * s_ang)
        K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
        K2 = K @ K
        thetas = ts * ang
        sin_t = np.sin(thetas)[:, None, None]
        one_minus_cos = (1.0 - np.cos(thetas))[:, None, None]
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]
        d_rots = eye3 + sin_t * K[None, :, :] + one_minus_cos * K2[None, :, :]
        rots = R0[None, :, :] @ d_rots
    else:
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1], axis=0)))
        rots = np.asarray(slerp(ts).as_matrix(), dtype=np.float64)

    trans = (1.0 - ts[:, None]) * p0[None, :] + ts[:, None] * p1[None, :]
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
    """Normalize a sequence of world-frame ``Capsule3D`` or dict specs into immutable ``Capsule3D`` tuples.

    Dict specs may use either ``(p0_xyz_m, p1_xyz_m, radius_m)`` or ``(p0_local_m, p1_local_m, radius_m)``.
    """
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
    """Return boolean mask ``(N,)`` where True iff world point lies within ``radius_m + pad_m`` of any capsule.

    Uses a single global union-AABB prefilter followed by vectorized batched segment SDF so
    articulated multi-finger hand arrays (>= 40–80 capsules) over wide-room point clouds (~180k pts)
    execute in < 2 ms with zero truncation.
    """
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
        # Single vectorized (K, M, 3) segment-distance check (zero Python loop over capsules!)
        ab = b_arr - a_arr  # (M, 3)
        ab_len2 = np.sum(ab * ab, axis=1)  # (M,)
        safe_len2 = np.where(ab_len2 > 1e-12, ab_len2, 1.0)
        ap = sub[:, None, :] - a_arr[None, :, :]  # (K, M, 3)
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
    """Return ``(free_mask, far_plane_free_count)`` where ``free_mask[i]`` is True iff >=1 calibrated view
    positively certifies probe ``i`` as free space via either:
      1. Finite measured depth endpoint strictly behind probe (``z_obs > z_exp + ray_free_margin_m``); or
      2. Explicit open-backdrop far-plane air (``view.far_plane_is_free_space=True``, verified finite
         foreground present in frame, raw pixel is ``NaN``/``+inf``, and not in ``exclude_mask``).

    A point behind an occluding surface, on ``0.0`` dropout, inside an ``exclude_mask``, or outside
    all camera frustums returns ``False`` (unobserved — NEVER assumed free!).
    """
    n = len(probes_w)
    if n == 0 or not views:
        return np.zeros((n,), dtype=bool), 0
    free_mask = np.zeros((n,), dtype=bool)
    far_plane_free_count = 0
    for view in views:
        # Only test points not already positively verified free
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
            # Positive free-space carving: measured depth endpoint lies strictly BEHIND probe!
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
    """Identify probes inside the start-pose tool volume ``V_tool(T0)`` that project onto a
    localized robot ``exclude_mask`` where measured depth confirms a physical robot body at ``T0``.

    Epistemic safety invariants:
    - Skips views with no ``exclude_mask`` or blanket-masked/blind views
      (``mean(exclude_mask) >= max_view_mask_fraction``).
    - NEVER clears pixels where ``exclude_mask`` is False (real walls, obstacles, out-of-FOV).
    - Requires positive confirmation in the view that at least one masked probe inside
      ``V_tool(T0)`` hits a robot surface at/in front of the probe (``z_raw <= z_exp + max_depth_behind_m``)
      or has blanked/invalid depth under the localized mask — rejecting synthetic empty-air masks
      where every masked pixel sees a distant background plane behind ``T0``.
    - Once a physical robot body at ``T0`` is confirmed in that view, dilated mask-border pixels
      around ``V_tool(T0)`` whose raw depth reaches strictly behind the probe
      (``z_raw > z_exp + ray_free_margin_m``) are also recognized as start-pose self-masked border.
    """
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
        # Core robot body: raw depth hits robot surface at/in front of probe, or depth was blanked under mask
        core_robot = (~valid_raw) | (z_raw <= (z_e + float(max_depth_behind_m)))
        if not np.any(core_robot):
            continue
        # Dilated silhouette border around confirmed robot body where raw depth reaches strictly behind probe
        border_bg = valid_raw & (z_raw > (z_e + float(ray_free_margin_m)))
        confirmed = core_robot | border_bg
        if np.any(confirmed):
            self_masked[em_idx[confirmed]] = True
    return self_masked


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


class VolumetricClearanceField:
    """Persistent multi-frame 3D occupancy & tri-state swept clearance field with selective invalidation."""

    def __init__(
        self,
        *,
        voxel_size_m: float = 0.008,
        max_voxels: int = 40000,
        max_retained_versions: int = 32,
        min_voxel_neighbors: int = 2,
        denoise_radius_m: float | None = None,
    ) -> None:
        if not math.isfinite(voxel_size_m) or voxel_size_m <= 0.0:
            raise ValueError("voxel_size_m must be finite and positive")
        self.voxel_size_m = float(voxel_size_m)
        self.max_voxels = max(256, int(max_voxels))
        self.max_retained_versions = max(1, int(max_retained_versions))
        self.min_voxel_neighbors = max(0, int(min_voxel_neighbors))
        self.denoise_radius_m = (
            float(denoise_radius_m)
            if denoise_radius_m is not None
            else max(3.0 * self.voxel_size_m, 0.024)
        )
        self._snap_lock = threading.RLock()
        self._version = 0
        self._voxel_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._voxel_xyz: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._tree: cKDTree | None = None
        self._views_by_cam: dict[str, CalibratedViewAdapter] = {}
        self._cam_voxels: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._view_signatures: dict[str, tuple[bytes, bytes]] = {}
        self._snapshots: dict[int, _ClearanceFieldSnapshot] = {}
        self._snapshot_order: deque[int] = deque()
        self._trees_by_version: dict[int, cKDTree] = {}
        self._pinned_versions: dict[int, int] = {}
        self._last_capsules_sig: bytes = b""
        self._rebuild_count = 0
        self._cache_reuse_count = 0
        self._calibration_invalidations = 0
        self._carved_voxels_total = 0
        self._denoised_voxels_total = 0

    @property
    def version(self) -> int:
        return self._version

    @property
    def occupied_voxel_count(self) -> int:
        return int(len(self._voxel_xyz))

    def has_version(self, field_version: int) -> bool:
        with self._snap_lock:
            return int(field_version) in self._snapshots

    def pin_version(self, field_version: int) -> bool:
        with self._snap_lock:
            ver = int(field_version)
            if ver not in self._snapshots:
                return False
            self._pinned_versions[ver] = self._pinned_versions.get(ver, 0) + 1
            return True

    def unpin_version(self, field_version: int) -> None:
        with self._snap_lock:
            ver = int(field_version)
            cnt = self._pinned_versions.get(ver, 0)
            if cnt <= 1:
                self._pinned_versions.pop(ver, None)
            else:
                self._pinned_versions[ver] = cnt - 1

    def cache_stats(self) -> dict[str, Any]:
        with self._snap_lock:
            return {
                "version": int(self._version),
                "rebuild_count": int(self._rebuild_count),
                "cache_reuse_count": int(self._cache_reuse_count),
                "calibration_invalidations": int(self._calibration_invalidations),
                "carved_voxels_total": int(self._carved_voxels_total),
                "denoised_voxels_total": int(self._denoised_voxels_total),
                "retained_versions": len(self._snapshots),
                "max_retained_versions": int(self.max_retained_versions),
                "occupied_voxel_count": int(len(self._voxel_xyz)),
            }

    def reset(self) -> None:
        with self._snap_lock:
            self._version = 0
            self._voxel_keys = np.empty((0,), dtype=np.int64)
            self._voxel_xyz = np.empty((0, 3), dtype=np.float64)
            self._tree = None
            self._views_by_cam.clear()
            self._cam_voxels.clear()
            self._view_signatures.clear()
            self._snapshots.clear()
            self._snapshot_order.clear()
            self._trees_by_version.clear()
            self._pinned_versions.clear()
            self._last_capsules_sig = b""
            self._rebuild_count = 0
            self._cache_reuse_count = 0
            self._calibration_invalidations = 0
            self._carved_voxels_total = 0
            self._denoised_voxels_total = 0

    def integrate_views(
        self,
        views: Sequence[CalibratedViewAdapter],
        *,
        stride: int = 2,
        carve_free_space: bool = True,
        replace_views: bool = False,
        carve_margin_m: float = 0.020,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
    ) -> int:
        """Selectively fuse changed RGB-D frames, invalidate stale calibrations, and pin an immutable field version."""
        if not views:
            return self._version

        norm_robot_caps = normalize_world_capsules(robot_link_capsules_world)
        if norm_robot_caps:
            cap_arr = np.array(
                [[*c.p0_local_m, *c.p1_local_m, c.radius_m] for c in norm_robot_caps],
                dtype=np.float64,
            )
            caps_sig = hashlib.blake2b(cap_arr.tobytes(), digest_size=16).digest()
        else:
            caps_sig = b""
        caps_changed = caps_sig != self._last_capsules_sig

        incoming_ids = {v.camera_id for v in views}
        removed_cams = (
            [cid for cid in list(self._views_by_cam.keys()) if cid not in incoming_ids]
            if replace_views
            else []
        )

        changed_views: list[CalibratedViewAdapter] = []
        cal_changed_ids: set[str] = set()
        new_sigs: dict[str, tuple[bytes, bytes]] = {}
        for view in views:
            cal_sig = _view_calibration_sig(view)
            content_sig = _view_content_sig(view)
            new_sigs[view.camera_id] = (cal_sig, content_sig)
            prev_sig = self._view_signatures.get(view.camera_id)
            if prev_sig == (cal_sig, content_sig) and not caps_changed:
                continue
            if prev_sig is not None and prev_sig[0] != cal_sig:
                cal_changed_ids.add(view.camera_id)
            changed_views.append(_freeze_view_adapter(view))

        # Static-scene fast path: identical calibrations, payloads & robot capsules reuse exact current version!
        if not changed_views and not removed_cams and not caps_changed and self._version > 0:
            self._cache_reuse_count += 1
            return self._version

        inv_v = 1.0 / self.voxel_size_m
        robot_cap_filtered = 0

        # 1. Remove dropped cameras (if replace_views) and purge voxels from calibration-invalidated cameras
        for cid in removed_cams:
            self._views_by_cam.pop(cid, None)
            self._cam_voxels.pop(cid, None)
            self._view_signatures.pop(cid, None)

        for cid in cal_changed_ids:
            self._cam_voxels.pop(cid, None)
            self._calibration_invalidations += 1

        # 2. Carve stale previously-occupied voxels (across ALL retained cameras) that are positively
        #    observed_free along any changed/new camera's calibrated rays!
        if carve_free_space and changed_views and self._cam_voxels:
            for cid in list(self._cam_voxels.keys()):
                ckeys, cxyz = self._cam_voxels[cid]
                if len(cxyz) == 0:
                    continue
                carved = _classify_probes_observed_free(cxyz, changed_views, ray_free_margin_m=carve_margin_m)
                if np.any(carved):
                    self._carved_voxels_total += int(np.sum(carved))
                    keep = ~carved
                    self._cam_voxels[cid] = (ckeys[keep], cxyz[keep])

        # 3. Backproject ONLY changed views and update their per-camera voxel tables
        for view in changed_views:
            cid = view.camera_id
            self._views_by_cam[cid] = view
            self._view_signatures[cid] = new_sigs[cid]
            eff_st = max(int(stride), int(math.ceil(math.sqrt((view.height * view.width) / 26000.0))))
            pw, _ = _backproject_view_points(view, stride=eff_st)
            if norm_robot_caps and len(pw) > 0:
                rcap_pad = min(0.022, self.voxel_size_m + 0.012) if len(norm_robot_caps) >= 12 else (self.voxel_size_m + 0.008)
                in_rcap = mask_points_in_world_capsules(pw, norm_robot_caps, pad_m=rcap_pad)
                if np.any(in_rcap):
                    robot_cap_filtered += int(np.sum(in_rcap))
                    pw = pw[~in_rcap]
            if len(pw):
                ijk = np.floor(pw * inv_v).astype(np.int32)
                keys = _pack_voxel_keys(ijk)
                uniq_keys, first_idx = np.unique(keys, return_index=True)
                uniq_xyz = pw[first_idx]
                prev_pair = self._cam_voxels.get(cid)
                if prev_pair is not None and len(prev_pair[0]) > 0:
                    all_k = np.concatenate([uniq_keys, prev_pair[0]])
                    all_x = np.vstack([uniq_xyz, prev_pair[1]])
                    mk, mi = np.unique(all_k, return_index=True)
                    self._cam_voxels[cid] = (mk, all_x[mi])
                else:
                    self._cam_voxels[cid] = (uniq_keys, uniq_xyz)
            elif cid not in self._cam_voxels:
                self._cam_voxels[cid] = (np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64))

        return self._commit_merged_snapshot(
            norm_robot_caps=norm_robot_caps,
            caps_sig=caps_sig,
            robot_cap_filtered=robot_cap_filtered,
        )

    def integrate_region_points(
        self,
        region_id: str,
        pts_world: np.ndarray,
        *,
        views: Sequence[CalibratedViewAdapter] = (),
        carve_region: bool = True,
        replace: bool = False,
        carve_margin_m: float = 0.020,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
    ) -> tuple[int, int]:
        """Persist non-robot interior voxels for a registered receptacle without disturbing outside space.

        Voxels are stored under ``__region__:<region_id>`` so subsequent retracted fixed-camera frames
        that are occluded by tall rims preserve them, while any newer camera that directly observes
        the cavity empty automatically carves stale voxels free. Returns ``(field_version, region_voxel_count)``.
        """
        rkey = f"__region__:{str(region_id)}"
        norm_robot_caps = normalize_world_capsules(robot_link_capsules_world)
        if norm_robot_caps:
            cap_arr = np.array(
                [[*c.p0_local_m, *c.p1_local_m, c.radius_m] for c in norm_robot_caps],
                dtype=np.float64,
            )
            caps_sig = hashlib.blake2b(cap_arr.tobytes(), digest_size=16).digest()
        else:
            caps_sig = self._last_capsules_sig

        robot_cap_filtered = 0
        if replace:
            self._cam_voxels.pop(rkey, None)
        elif carve_region and views and rkey in self._cam_voxels:
            ckeys, cxyz = self._cam_voxels[rkey]
            if len(cxyz) > 0:
                carved = _classify_probes_observed_free(cxyz, views, ray_free_margin_m=carve_margin_m)
                if np.any(carved):
                    self._carved_voxels_total += int(np.sum(carved))
                    keep = ~carved
                    self._cam_voxels[rkey] = (ckeys[keep], cxyz[keep])

        pw = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3) if len(pts_world) else np.empty((0, 3), dtype=np.float64)
        if norm_robot_caps and len(pw) > 0:
            in_rcap = mask_points_in_world_capsules(pw, norm_robot_caps, pad_m=self.voxel_size_m + 0.008)
            if np.any(in_rcap):
                robot_cap_filtered += int(np.sum(in_rcap))
                pw = pw[~in_rcap]

        inv_v = 1.0 / self.voxel_size_m
        if len(pw) > 0:
            ijk = np.floor(pw * inv_v).astype(np.int32)
            keys = _pack_voxel_keys(ijk)
            uniq_keys, first_idx = np.unique(keys, return_index=True)
            uniq_xyz = pw[first_idx]
            prev_pair = self._cam_voxels.get(rkey)
            if prev_pair is not None and len(prev_pair[0]) > 0:
                all_k = np.concatenate([uniq_keys, prev_pair[0]])
                all_x = np.vstack([uniq_xyz, prev_pair[1]])
                mk, mi = np.unique(all_k, return_index=True)
                self._cam_voxels[rkey] = (mk, all_x[mi])
            else:
                self._cam_voxels[rkey] = (uniq_keys, uniq_xyz)
        elif rkey not in self._cam_voxels:
            self._cam_voxels[rkey] = (np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64))

        reg_cnt = int(len(self._cam_voxels[rkey][0]))
        ver = self._commit_merged_snapshot(
            norm_robot_caps=norm_robot_caps,
            caps_sig=caps_sig,
            robot_cap_filtered=robot_cap_filtered,
        )
        return ver, reg_cnt

    def clear_region_voxels(self, region_id: str) -> int:
        """Remove persisted interior voxels for ``region_id`` and commit a new field version if changed."""
        rkey = f"__region__:{str(region_id)}"
        if rkey not in self._cam_voxels:
            return self._version
        self._cam_voxels.pop(rkey, None)
        return self._commit_merged_snapshot(
            norm_robot_caps=(),
            caps_sig=self._last_capsules_sig,
            robot_cap_filtered=0,
        )

    def _commit_merged_snapshot(
        self,
        *,
        norm_robot_caps: tuple[Capsule3D, ...],
        caps_sig: bytes,
        robot_cap_filtered: int,
    ) -> int:
        # 4. Merge active per-camera & per-region voxel tables into the immutable version snapshot
        nonempty = [pair for pair in self._cam_voxels.values() if len(pair[0]) > 0]
        if not nonempty:
            merged_keys = np.empty((0,), dtype=np.int64)
            merged_xyz = np.empty((0, 3), dtype=np.float64)
        elif len(nonempty) == 1:
            merged_keys, merged_xyz = nonempty[0][0].copy(), nonempty[0][1].copy()
        else:
            all_keys = np.concatenate([p[0] for p in nonempty])
            all_xyz = np.vstack([p[1] for p in nonempty])
            merged_keys, merged_idx = np.unique(all_keys, return_index=True)
            merged_xyz = all_xyz[merged_idx]

        if len(merged_keys) > self.max_voxels:
            pick = np.linspace(0, len(merged_keys) - 1, self.max_voxels, dtype=np.int64)
            merged_keys = merged_keys[pick]
            merged_xyz = merged_xyz[pick]

        if norm_robot_caps and len(merged_xyz) > 0:
            in_rcap_m = mask_points_in_world_capsules(merged_xyz, norm_robot_caps, pad_m=self.voxel_size_m + 0.008)
            if np.any(in_rcap_m):
                robot_cap_filtered += int(np.sum(in_rcap_m))
                merged_keys = merged_keys[~in_rcap_m]
                merged_xyz = merged_xyz[~in_rcap_m]

        # 5. Fast O(N) two-grid coarse isolated-voxel denoising (~0.3 ms for 10k voxels):
        #    drops isolated 1-2 voxel floating stereo depth spikes without building a KD-tree,
        #    while preserving all real thin rods/walls (>=3 voxels in 3x3x3 neighborhood).
        denoised_count = 0
        if self.min_voxel_neighbors > 0 and len(merged_xyz) > self.min_voxel_neighbors + 1:
            k_req = self.min_voxel_neighbors + 1
            cell_m = max(self.denoise_radius_m, 3.0 * self.voxel_size_m, 0.020)
            inv_c = 1.0 / cell_m
            c_ijk = np.floor(merged_xyz * inv_c).astype(np.int32)
            c_keys = _pack_voxel_keys(c_ijk)
            uniq_ck, inv_ck, cnt_ck = np.unique(c_keys, return_inverse=True, return_counts=True)
            suspect_mask = cnt_ck[inv_ck] < k_req
            if np.any(suspect_mask):
                b_keys = _pack_voxel_keys(np.floor((merged_xyz + 0.5 * cell_m) * inv_c).astype(np.int32))
                _, inv_b, cnt_b = np.unique(b_keys, return_inverse=True, return_counts=True)
                suspect_mask &= cnt_b[inv_b] < k_req
            if np.any(suspect_mask):
                susp_idx = np.flatnonzero(suspect_mask)
                s_ijk = c_ijk[susp_idx]  # (M, 3)
                nbr_ijk = (s_ijk[:, None, :] + _OFFSETS_27[None, :, :]).reshape(-1, 3)
                nbr_keys = _pack_voxel_keys(nbr_ijk)
                pos = np.searchsorted(uniq_ck, nbr_keys)
                pos_c = np.minimum(pos, len(uniq_ck) - 1)
                matched = (pos < len(uniq_ck)) & (uniq_ck[pos_c] == nbr_keys)
                nbr_counts = np.where(matched, cnt_ck[pos_c], 0).reshape(len(susp_idx), 27).sum(axis=1)
                drop_susp = susp_idx[nbr_counts < k_req]
                if len(drop_susp) > 0 and len(drop_susp) < len(merged_xyz):
                    keep_nn = np.ones((len(merged_xyz),), dtype=bool)
                    keep_nn[drop_susp] = False
                    merged_keys = merged_keys[keep_nn]
                    merged_xyz = merged_xyz[keep_nn]
                    denoised_count = int(len(drop_susp))
                    self._denoised_voxels_total += denoised_count

        merged_keys.setflags(write=False)
        merged_xyz.setflags(write=False)

        with self._snap_lock:
            self._voxel_keys = merged_keys
            self._voxel_xyz = merged_xyz
            self._tree = None
            self._last_capsules_sig = caps_sig
            self._version += 1
            self._rebuild_count += 1
            ver = self._version
            snap = _ClearanceFieldSnapshot(
                version=ver,
                voxel_keys=merged_keys,
                voxel_xyz=merged_xyz,
                views_by_cam=MappingProxyType(dict(self._views_by_cam)),
                denoised_isolated_voxel_count=denoised_count,
                robot_link_capsules_world=norm_robot_caps,
                robot_capsule_filtered_points=robot_cap_filtered,
            )
            self._snapshots[ver] = snap
            self._snapshot_order.append(ver)
            while len(self._snapshots) > self.max_retained_versions and self._snapshot_order:
                evict_idx = None
                for idx, cand_v in enumerate(self._snapshot_order):
                    if cand_v != ver and cand_v not in self._pinned_versions:
                        evict_idx = idx
                        break
                if evict_idx is None:
                    break
                old_v = self._snapshot_order[evict_idx]
                del self._snapshot_order[evict_idx]
                self._snapshots.pop(old_v, None)
                self._trees_by_version.pop(old_v, None)
        return ver

    def _get_tree_for_snapshot(self, snap: _ClearanceFieldSnapshot) -> cKDTree | None:
        if len(snap.voxel_xyz) == 0:
            return None
        with self._snap_lock:
            tree = self._trees_by_version.get(snap.version)
        if tree is None:
            # Sliding-midpoint KD-tree (`balanced_tree=False`) avoids degenerate planar splits on
            # tabletop scenes and runs 5-12x faster on bounded-distance queries.
            tree = cKDTree(snap.voxel_xyz, balanced_tree=False, compact_nodes=False, leafsize=24)
            with self._snap_lock:
                if snap.version in self._snapshots:
                    self._trees_by_version[snap.version] = tree
                if snap.version == self._version:
                    self._tree = tree
        return tree

    def _get_tree(self) -> cKDTree | None:
        with self._snap_lock:
            snap = self._snapshots.get(self._version)
        if snap is not None:
            return self._get_tree_for_snapshot(snap)
        if len(self._voxel_xyz) == 0:
            return None
        if self._tree is None:
            self._tree = cKDTree(self._voxel_xyz, balanced_tree=False, compact_nodes=False, leafsize=24)
        return self._tree

    def check_swept_clearance(
        self,
        waypoints: Sequence[np.ndarray | Sequence[float]],
        tool_capsule: Capsule3D | Sequence[Capsule3D],
        held_obb: OrientedBox3D | None = None,
        *,
        cursor: Any | None = None,
        field_version: int | None = None,
        step_m: float = 0.010,
        safety_margin_m: float = 0.008,
        exclude_entity_ids: Sequence[str] = (),
        held_entity_ids: Sequence[str] = (),
        held_exclusion_radius_m: float | None = None,
        exclude_initial_held_volume: bool = True,
        exclude_initial_tool_volume: bool = False,
        held_obb_frame: str = "tool",
        entity_states_3d: Mapping[str, ObjectState3D] | None = None,
        views_override: Sequence[CalibratedViewAdapter] | None = None,
        unknown_policy: str = "conservative",
        min_observed_free_ratio: float = 0.85,
        ray_free_margin_m: float = 0.012,
        exclude_support_plane_m: float | None = None,
        support_plane_z_m: float | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        region_free_memories: Sequence[Mapping[str, Any]] | None = None,
        exclude_goal_radius_m: float = 0.0,
        exclude_target_xyz_m: Sequence[float] | None = None,
    ) -> SweptCollisionVerdict:
        """Evaluate tri-state 3D swept collision & clearance along ``waypoints``.

        Frame contract:
        - ``tool_capsule`` is always expressed in the **tool-local frame**.
        - ``held_obb`` is expressed in the **tool-local frame** by default
          (``held_obb_frame="tool"``). To pass a world-frame ``ObjectState3D.obb``
          directly, set ``held_obb_frame="world"`` so it is rigidly attached to
          ``waypoints[0]`` and converted into the tool-local frame automatically.

        Guarantees:
        - Held-object self-voxels (from ``held_entity_ids``, ``exclude_entity_ids``, and the
          initial-pose ``held_obb`` at ``waypoints[0]``) are excluded from the static external
          obstacle map so a carried object never falsely self-blocks at step 0, while the
          swept ``held_obb`` is rigorously checked against ALL external scene obstacles.
        - When ``exclude_initial_tool_volume=True`` (opt-in, default ``False``), static voxels
          strictly inside the tool capsule(s) at ``waypoints[0]`` are excluded as robot-self
          geometry (e.g. unmasked wrist-camera close-ups of the gripper) without hiding any
          external obstacles along the rest of the trajectory or fabricating free-space inside
          unobserved blind pockets.
        - ``blocked`` when any swept capsule or rotated held OBB comes within ``safety_margin_m``
          of an external measured occupied surface voxel.
        - ``unknown`` (with capped ``safe_travel_distance_m`` and a ``reobservation_hint``)
          whenever an unobserved/occluded blind pocket lies along the path under
          ``unknown_policy="conservative"``.
        - ``clear`` ONLY when every segment is collision-free AND positively verified free
          across calibrated depth rays (``observed_free_ratio >= min_observed_free_ratio``).
        """
        t0 = time.perf_counter()
        if unknown_policy not in UNKNOWN_POLICIES:
            raise ValueError(f"Invalid unknown_policy {unknown_policy!r}; expected one of {sorted(UNKNOWN_POLICIES)}")
        if held_obb_frame not in HELD_OBB_FRAMES:
            raise ValueError(f"Invalid held_obb_frame {held_obb_frame!r}; expected one of {sorted(HELD_OBB_FRAMES)}")
        if not waypoints:
            raise ValueError("At least one waypoint is required")

        capsules = (tool_capsule,) if isinstance(tool_capsule, Capsule3D) else tuple(tool_capsule)
        if not capsules:
            raise ValueError("At least one Capsule3D is required")
        wps = [_normalize_waypoint_se3(wp) for wp in waypoints]

        with self._snap_lock:
            if field_version is not None:
                snap = self._snapshots.get(int(field_version))
                if snap is None:
                    raise KeyError(f"Clearance field version {field_version!r} is not retained")
            else:
                snap = self._snapshots.get(self._version)

        if snap is not None:
            resolved_version = int(snap.version)
            occ_xyz = snap.voxel_xyz
            tree = self._get_tree_for_snapshot(snap)
            active_views = list(views_override) if views_override is not None else list(snap.views_by_cam.values())
        else:
            resolved_version = int(self._version)
            occ_xyz = self._voxel_xyz
            tree = self._get_tree()
            active_views = list(views_override) if views_override is not None else list(self._views_by_cam.values())

        cap_spines = [c.spine_samples_local(step_m=max(step_m, 0.012)) for c in capsules]
        cap_radii = [c.radius_m for c in capsules]
        cap_probes_local = np.vstack([c.shell_probes_local(step_m=max(step_m * 2.0, 0.025)) for c in capsules])

        held_half_ext = 0.5 * held_obb.extents_array() if held_obb is not None else None
        held_bound_r = float(np.linalg.norm(held_half_ext)) if held_half_ext is not None else 0.0
        held_obb_local_offset_m: float | None = None
        held_obb_frame_warning: str | None = None
        if held_obb is not None and held_half_ext is not None:
            if held_obb_frame == "world":
                T0_ref = wps[0]
                R0_ref = T0_ref[:3, :3]
                t0_ref = T0_ref[:3, 3]
                held_c_local: np.ndarray | None = R0_ref.T @ (held_obb.center_array() - t0_ref)
                held_R_local: np.ndarray | None = R0_ref.T @ held_obb.rotation_matrix()
                held_probes_local = _obb_local_probes_from_parts(held_c_local, held_R_local, held_half_ext)
            else:
                held_c_local = held_obb.center_array()
                held_R_local = held_obb.rotation_matrix()
                held_probes_local = _obb_local_probes(held_obb)
            held_obb_local_offset_m = float(np.linalg.norm(held_c_local))
            if held_obb_local_offset_m > 0.5:
                if held_obb_frame == "tool":
                    held_obb_frame_warning = (
                        f"held_obb center offset {held_obb_local_offset_m:.3f}m exceeds 0.5m in 'tool' frame; "
                        "pass held_obb_frame='world' if supplying a world-frame ObjectState3D.obb"
                    )
                else:
                    held_obb_frame_warning = (
                        f"world-frame held_obb center is {held_obb_local_offset_m:.3f}m away from waypoints[0]"
                    )
        else:
            held_c_local = None
            held_R_local = None
            held_probes_local = np.zeros((0, 3), dtype=np.float64)
        all_probes_local = np.vstack([cap_probes_local, held_probes_local]) if len(held_probes_local) else cap_probes_local

        # Build held-object & caller-excluded self-volume filters (applied at initial pose T0 + named entities)
        all_exclude_ids = tuple(dict.fromkeys([*(str(e) for e in exclude_entity_ids), *(str(e) for e in held_entity_ids)]))
        excl_obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        excl_spheres: list[tuple[np.ndarray, float]] = []
        excl_tool_capsules: list[tuple[np.ndarray, np.ndarray, float]] = []
        matched_held_state = False

        if all_exclude_ids and entity_states_3d:
            for eid in all_exclude_ids:
                st = entity_states_3d.get(eid)
                if st is None:
                    continue
                if eid in held_entity_ids:
                    matched_held_state = True
                half_pad = 0.5 * st.obb.extents_array() + self.voxel_size_m + 0.006
                excl_obbs.append((st.obb.center_array(), st.obb.rotation_matrix(), half_pad))

        # Exclude voxels belonging to the carried `held_obb` itself at initial pose T0 = waypoints[0],
        # AND spatially exclude any re-clustered entity overlapping the rigidly transformed `held_obb` at T0
        # regardless of auto-cluster ID churn across move_base / ingest_frames (es-7vr)!
        spatial_excl_ids: list[str] = []
        if held_obb is not None and exclude_initial_held_volume and held_half_ext is not None and held_c_local is not None and held_R_local is not None:
            T0_init = wps[0]
            c0_w = T0_init[:3, :3] @ held_c_local + T0_init[:3, 3]
            R0_w = T0_init[:3, :3] @ held_R_local
            h0_pad = held_half_ext + self.voxel_size_m + 0.012
            excl_obbs.append((c0_w, R0_w, h0_pad))
            if entity_states_3d:
                held_ext_full = 2.0 * held_half_ext
                held_max_ext = float(np.max(held_ext_full))
                held_vol = float(np.prod(np.maximum(held_ext_full, 0.01)))
                ov_pad = max(0.018, self.voxel_size_m + 0.012)
                h0_ov = held_half_ext + ov_pad
                for eid_s, st_s in entity_states_3d.items():
                    if eid_s in all_exclude_ids:
                        continue
                    st_ext = st_s.obb.extents_array()
                    # Never exclude large static furniture/shelves/tables touching the held item
                    if float(np.max(st_ext)) > max(0.35, 1.8 * held_max_ext):
                        continue
                    if float(np.prod(np.maximum(st_ext, 0.01))) > max(0.030, 4.5 * held_vol):
                        continue
                    sc = st_s.obb.center_array()
                    sR = st_s.obb.rotation_matrix()
                    sh = 0.5 * st_ext
                    # Test OBB center + 8 corners against rigidly transformed held_obb at T0
                    c_sdf = float(_box_sdf_points(sc.reshape(1, 3), c0_w, R0_w, h0_ov)[0])
                    if c_sdf <= 0.015:
                        overlaps = True
                    else:
                        corners_loc = np.array(
                            [[sx * sh[0], sy * sh[1], sz * sh[2]] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                            dtype=np.float64,
                        )
                        sample_pts = np.vstack([sc.reshape(1, 3), corners_loc @ sR.T + sc[None, :]])
                        sdfs = _box_sdf_points(sample_pts, c0_w, R0_w, h0_ov)
                        overlaps = float(np.mean(sdfs <= 1e-6)) >= 0.40
                    if overlaps:
                        spatial_excl_ids.append(str(eid_s))
                        excl_obbs.append((sc, sR, sh + self.voxel_size_m + 0.008))

        # Opt-in: exclude voxels belonging to the robot's own tool capsule(s) at initial pose T0 = waypoints[0]
        T0_init = wps[0]
        R0_t, p0_t = T0_init[:3, :3], T0_init[:3, 3]
        start_tool_capsules: list[tuple[np.ndarray, np.ndarray, float]] = []
        for cap in capsules:
            a0_w = R0_t @ np.asarray(cap.p0_local_m, dtype=np.float64) + p0_t
            a1_w = R0_t @ np.asarray(cap.p1_local_m, dtype=np.float64) + p0_t
            r_self_pad = float(cap.radius_m) + max(0.022, self.voxel_size_m + 0.014)
            start_tool_capsules.append((a0_w, a1_w, r_self_pad))
            if exclude_initial_tool_volume:
                r_pad = float(cap.radius_m) + self.voxel_size_m + 0.008
                excl_tool_capsules.append((a0_w, a1_w, r_pad))

        if held_exclusion_radius_m is not None and float(held_exclusion_radius_m) > 0.0:
            excl_spheres.append((wps[0][:3, 3].copy(), float(held_exclusion_radius_m)))
        elif held_entity_ids and held_obb is None and not matched_held_state:
            # Fallback local held-volume sphere around TCP at T0 when held entity is not in entity_states_3d
            excl_spheres.append((wps[0][:3, 3].copy(), max(0.065, max(cap_radii) + 0.040)))

        # If caller supplied held_entity_ids without held_obb and ID churn hid the named entity,
        # also exclude compact auto-clusters centered inside the T0 held sphere.
        if exclude_initial_held_volume and excl_spheres and held_obb is None and entity_states_3d:
            for eid_s, st_s in entity_states_3d.items():
                if eid_s in all_exclude_ids or eid_s in spatial_excl_ids:
                    continue
                is_auto = (eid_s.startswith("obj_") and eid_s[4:].isdigit()) or (eid_s.startswith("res_") and eid_s[4:].isdigit())
                if not is_auto:
                    continue
                st_ext = st_s.obb.extents_array()
                if float(np.max(st_ext)) > 0.30:
                    continue
                sc = st_s.obb.center_array()
                if any(float(np.linalg.norm(sc - cs)) <= max(rs, 0.09) for cs, rs in excl_spheres):
                    spatial_excl_ids.append(str(eid_s))
                    excl_obbs.append((sc, st_s.obb.rotation_matrix(), 0.5 * st_ext + self.voxel_size_m + 0.008))

        effective_exclude_ids = tuple(dict.fromkeys([*all_exclude_ids, *spatial_excl_ids]))

        def _mask_in_held_excluded_volumes(pts_w: np.ndarray) -> np.ndarray:
            if len(pts_w) == 0 or (not excl_obbs and not excl_spheres):
                return np.zeros((len(pts_w),), dtype=bool)
            hit = np.zeros((len(pts_w),), dtype=bool)
            for c_e, R_e, h_e in excl_obbs:
                hit |= _box_sdf_points(pts_w, c_e, R_e, h_e) <= 1e-6
            for c_s, r_s in excl_spheres:
                hit |= np.sum((pts_w - c_s[None, :]) ** 2, axis=1) <= (r_s * r_s)
            return hit

        def _mask_in_tool_excluded_volumes(pts_w: np.ndarray) -> np.ndarray:
            if len(pts_w) == 0 or not excl_tool_capsules:
                return np.zeros((len(pts_w),), dtype=bool)
            hit = np.zeros((len(pts_w),), dtype=bool)
            for a_w, b_w, r_pad in excl_tool_capsules:
                hit |= _capsule_sdf_points(pts_w, a_w, b_w, r_pad) <= 1e-6
            return hit

        def _mask_in_start_tool_volume(pts_w: np.ndarray) -> np.ndarray:
            if len(pts_w) == 0 or not start_tool_capsules:
                return np.zeros((len(pts_w),), dtype=bool)
            hit = np.zeros((len(pts_w),), dtype=bool)
            for a_w, b_w, r_pad in start_tool_capsules:
                hit |= _capsule_sdf_points(pts_w, a_w, b_w, r_pad) <= 1e-6
            return hit

        excluded_held_voxels = 0
        excluded_tool_voxels = 0
        excluded_support_voxels = 0
        excluded_robot_capsule_voxels = 0
        excluded_goal_voxels = 0
        goal_ref_xyz, goal_excl_r, goal_excl_ids = _resolve_swept_goal_exclusion(
            wps[-1][:3, 3],
            exclude_goal_radius_m=exclude_goal_radius_m,
            exclude_target_xyz_m=exclude_target_xyz_m,
            entity_states_3d=entity_states_3d,
        )
        active_robot_caps = normalize_world_capsules(robot_link_capsules_world)
        if snap is not None and snap.robot_link_capsules_world:
            active_robot_caps = tuple(dict.fromkeys([*active_robot_caps, *snap.robot_link_capsules_world]))
        support_z_cutoff: float | None = None
        if exclude_support_plane_m is not None:
            ex_sup_m = float(exclude_support_plane_m)
            if not math.isfinite(ex_sup_m) or ex_sup_m < 0.0:
                raise ValueError("exclude_support_plane_m must be finite and non-negative")
            eff_support_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
            support_z_cutoff = eff_support_z + ex_sup_m

        if (excl_obbs or excl_spheres or excl_tool_capsules or active_robot_caps or support_z_cutoff is not None or goal_excl_r > 0.0) and len(occ_xyz) > 0:
            in_held = _mask_in_held_excluded_volumes(occ_xyz)
            in_tool = _mask_in_tool_excluded_volumes(occ_xyz)
            in_rcap = (
                mask_points_in_world_capsules(
                    occ_xyz,
                    active_robot_caps,
                    pad_m=min(0.022, self.voxel_size_m + 0.012) if len(active_robot_caps) >= 12 else (self.voxel_size_m + 0.008),
                )
                if active_robot_caps
                else np.zeros((len(occ_xyz),), dtype=bool)
            )
            in_support = (
                (occ_xyz[:, 2] <= support_z_cutoff)
                if support_z_cutoff is not None
                else np.zeros((len(occ_xyz),), dtype=bool)
            )
            in_goal = (
                (np.sum((occ_xyz - goal_ref_xyz[None, :]) ** 2, axis=1) <= (goal_excl_r * goal_excl_r))
                if goal_excl_r > 0.0
                else np.zeros((len(occ_xyz),), dtype=bool)
            )
            in_ex = in_held | in_tool | in_rcap | in_support | in_goal
            if np.any(in_ex):
                excluded_held_voxels = int(np.sum(in_held))
                excluded_tool_voxels = int(np.sum(in_tool & (~in_held)))
                excluded_robot_capsule_voxels = int(np.sum(in_rcap & (~in_held) & (~in_tool)))
                excluded_support_voxels = int(np.sum(in_support & (~in_held) & (~in_tool) & (~in_rcap)))
                excluded_goal_voxels = int(np.sum(in_goal & (~in_held) & (~in_tool) & (~in_rcap) & (~in_support)))
                occ_xyz = occ_xyz[~in_ex]
                tree = cKDTree(occ_xyz, balanced_tree=False, compact_nodes=False, leafsize=24) if len(occ_xyz) > 0 else None

        half_vox = 0.5 * self.voxel_size_m
        seg_pairs = [(wps[i], wps[i + 1]) for i in range(len(wps) - 1)] if len(wps) > 1 else [(wps[0], wps[0])]

        def _owner_of_point(pt_w: np.ndarray) -> str | None:
            if not entity_states_3d:
                return None
            best_eid: str | None = None
            best_d = 0.025
            for eid, st in entity_states_3d.items():
                if eid in effective_exclude_ids:
                    continue
                d_b = float(_box_sdf_points(pt_w.reshape(1, 3), st.obb.center_array(), st.obb.rotation_matrix(), 0.5 * st.obb.extents_array())[0])
                if d_b <= best_d:
                    best_d = d_b
                    best_eid = eid
            return best_eid

        # 1. Pre-interpolate ALL segments into contiguous batched arrays for single-shot KD-tree & ray-carving queries!
        seg_meta: list[tuple[int, int, int, np.ndarray, float, float]] = []
        rot_chunks: list[np.ndarray] = []
        trans_chunks: list[np.ndarray] = []
        cursor_p = 0
        total_length = 0.0
        eff_r_rot = max(held_bound_r, max(cap_radii))
        for seg_idx, (T0, T1) in enumerate(seg_pairs):
            rots_s, trans_s, alphas_s, seg_len = _interpolate_se3_segment(
                T0,
                T1,
                step_m=step_m,
                held_radius_m=eff_r_rot,
            )
            n_p = len(alphas_s)
            seg_meta.append((seg_idx, cursor_p, cursor_p + n_p, alphas_s, total_length, seg_len))
            rot_chunks.append(rots_s)
            trans_chunks.append(trans_s)
            cursor_p += n_p
            total_length += seg_len

        rots_all = np.concatenate(rot_chunks, axis=0)  # (P_tot, 3, 3)
        trans_all = np.concatenate(trans_chunks, axis=0)  # (P_tot, 3)
        p_tot = len(trans_all)

        # 2. Single-shot vectorized obstacle clearance across ALL poses in trajectory
        pose_min_clear = np.full((p_tot,), np.inf, dtype=np.float64)
        pose_occ_hits = np.zeros((p_tot,), dtype=np.int32)
        pose_contact_idx = np.full((p_tot,), -1, dtype=np.int64)

        if tree is not None:
            # 2a. Vectorized capsule checks across entire trajectory (1 bounded cKDTree.query per capsule!)
            for spine_loc, rad in zip(cap_spines, cap_radii):
                k_len = len(spine_loc)
                pts_world = np.einsum("pij,kj->pki", rots_all, spine_loc) + trans_all[:, None, :]
                dub = max(0.10, float(rad) + float(safety_margin_m) + half_vox + 0.05)
                dists, idxs = tree.query(pts_world.reshape(-1, 3), k=1, distance_upper_bound=dub)
                clearances = (dists - float(rad) - half_vox).reshape(p_tot, k_len)
                idxs_2d = idxs.reshape(p_tot, k_len)
                c_pose_min = clearances.min(axis=1)
                c_pose_arg = clearances.argmin(axis=1)
                better = c_pose_min < pose_min_clear
                pose_min_clear = np.where(better, c_pose_min, pose_min_clear)
                hits = clearances < float(safety_margin_m)
                pose_occ_hits += np.sum(hits, axis=1, dtype=np.int32)
                hit_poses = np.flatnonzero(np.any(hits, axis=1))
                for pi in hit_poses:
                    if pose_contact_idx[pi] < 0 or better[pi]:
                        c_i = int(idxs_2d[pi, int(c_pose_arg[pi])])
                        if c_i < len(occ_xyz):
                            pose_contact_idx[pi] = c_i

            # 2b. Fast pre-filtered exact rotated held-OBB collision check
            if held_obb is not None and held_half_ext is not None and held_c_local is not None and held_R_local is not None:
                search_r = held_bound_r + float(safety_margin_m) + half_vox + 0.005
                obb_centers_w = np.einsum("pij,j->pi", rots_all, held_c_local) + trans_all
                nn_dists, _ = tree.query(obb_centers_w, k=1, distance_upper_bound=search_r + 0.04)
                # Update lower-bound clearance cleanly for far poses; inspect exact rotated SDF only for near poses!
                near_poses = np.flatnonzero(nn_dists <= search_r)
                far_mask = nn_dists > search_r
                if np.any(far_mask):
                    far_bound = nn_dists[far_mask] - held_bound_r - half_vox
                    pose_min_clear[far_mask] = np.minimum(pose_min_clear[far_mask], far_bound)
                if len(near_poses) > 0:
                    cand_lists = tree.query_ball_point(obb_centers_w[near_poses], r=search_r)
                    for local_i, cand_idxs in enumerate(cand_lists):
                        if not cand_idxs:
                            continue
                        pi = int(near_poses[local_i])
                        cand_pts = occ_xyz[cand_idxs]
                        obb_R_w = rots_all[pi] @ held_R_local
                        d_box = _box_sdf_points(cand_pts, obb_centers_w[pi], obb_R_w, held_half_ext) - half_vox
                        min_j = int(np.argmin(d_box))
                        c_min = float(d_box[min_j])
                        if c_min < pose_min_clear[pi]:
                            pose_min_clear[pi] = c_min
                        hit_b = d_box < float(safety_margin_m)
                        if np.any(hit_b):
                            pose_occ_hits[pi] += int(np.sum(hit_b))
                            pose_contact_idx[pi] = int(cand_idxs[min_j])

        # 3. Single-shot vectorized tri-state positive free-space verification across ALL poses
        probes_all = np.einsum("pij,kj->pki", rots_all, all_probes_local) + trans_all[:, None, :]  # (P_tot, Q, 3)
        n_q = probes_all.shape[1]
        probes_flat = probes_all.reshape(-1, 3)
        free_flat_all, far_plane_free_probes = _classify_probes_observed_free_detailed(
            probes_flat,
            active_views,
            ray_free_margin_m=ray_free_margin_m,
        )
        # Probes strictly inside the initial held-object volume at T0 (or the initial tool capsule at T0
        # when opt-in `exclude_initial_tool_volume=True` actually excluded self-voxels there — never clearing
        # an unobserved blind pocket where 0 self-voxels existed!) are self-cleared so carrying an object or
        # unmasked close-up gripper pixels never trigger a false 0-step `unknown`.
        if (excl_obbs or excl_spheres or (excl_tool_capsules and excluded_tool_voxels > 0) or (goal_excl_r > 0.0 and excluded_goal_voxels > 0)) and np.any(~free_flat_all):
            unfree_idx = np.flatnonzero(~free_flat_all)
            self_occ = _mask_in_held_excluded_volumes(probes_flat[unfree_idx])
            if excl_tool_capsules and excluded_tool_voxels > 0:
                self_occ |= _mask_in_tool_excluded_volumes(probes_flat[unfree_idx])
            if goal_excl_r > 0.0 and excluded_goal_voxels > 0:
                self_occ |= np.sum((probes_flat[unfree_idx] - goal_ref_xyz[None, :]) ** 2, axis=1) <= ((goal_excl_r + 0.010) ** 2)
            if np.any(self_occ):
                free_flat_all[unfree_idx[self_occ]] = True
        # Start-pose robot self-masking: probes strictly inside V_tool(T0) that project onto a localized
        # robot `exclude_mask` OR lie inside caller-supplied `robot_link_capsules_world` (confirmed by
        # measured robot-body points at T0) are self-cleared without touching downstream blind pockets.
        self_masked_start_probes = 0
        if start_tool_capsules and active_views and np.any(~free_flat_all):
            unfree_idx = np.flatnonzero(~free_flat_all)
            in_t0 = _mask_in_start_tool_volume(probes_flat[unfree_idx])
            if np.any(in_t0):
                t0_idx = unfree_idx[in_t0]
                t0_cleared = np.zeros((len(t0_idx),), dtype=bool)
                if any(v.exclude_mask is not None for v in active_views):
                    t0_cleared |= _classify_probes_in_localized_exclude_mask(
                        probes_flat[t0_idx],
                        active_views,
                        max_depth_behind_m=max(0.05, max(cap_radii) + 0.03),
                        ray_free_margin_m=ray_free_margin_m,
                    )
                if active_robot_caps and (
                    excluded_robot_capsule_voxels > 0
                    or (snap is not None and snap.robot_capsule_filtered_points > 0)
                ):
                    t0_cleared |= mask_points_in_world_capsules(
                        probes_flat[t0_idx],
                        active_robot_caps,
                        pad_m=max(0.022, self.voxel_size_m + 0.014),
                    )
                if np.any(t0_cleared):
                    free_flat_all[t0_idx[t0_cleared]] = True
                    self_masked_start_probes = int(np.sum(t0_cleared))
        # When `exclude_support_plane_m` is explicitly opted in, probes inside the tabletop
        # contact band are cleared ONLY if a calibrated ray positively reaches the support surface
        # (never clearing probes behind a foreground occluder!).
        if support_z_cutoff is not None and active_views and np.any(~free_flat_all):
            unfree_idx = np.flatnonzero(~free_flat_all)
            cand_pts = probes_flat[unfree_idx]
            eff_sup_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
            in_band = (cand_pts[:, 2] >= eff_sup_z - 0.015) & (cand_pts[:, 2] <= support_z_cutoff + float(ray_free_margin_m) + 0.005)
            if np.any(in_band):
                band_pts = cand_pts[in_band]
                # Relax margin to negative surface-contact tolerance (-0.015m) ONLY for probes
                # whose Z lies in the excluded support-plane band, proving no occluder sits in front.
                band_visible = _classify_probes_observed_free(
                    band_pts,
                    active_views,
                    ray_free_margin_m=-0.015,
                )
                if np.any(band_visible):
                    free_flat_all[unfree_idx[in_band][band_visible]] = True
        # Merged-region free-space fusion (es-7vr): persisted calibrated close-up views from
        # `merge_region_observation` certify free-space inside registered cavities transiently
        # shadowed by the entering arm/held object (zero fabricated depth; obstacles already checked in Step 2!).
        merged_region_free_probes = 0
        merged_region_ids_used: set[str] = set()
        if region_free_memories and np.any(~free_flat_all):
            for rmem in region_free_memories:
                rviews = rmem.get("views")
                rb = rmem.get("bounds_xyz_m")
                if not rviews or rb is None or len(rb) < 6:
                    continue
                rem_u = np.flatnonzero(~free_flat_all)
                if len(rem_u) == 0:
                    break
                pts_u = probes_flat[rem_u]
                bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in rb[:6])
                in_rb = (
                    (pts_u[:, 0] >= bx0) & (pts_u[:, 0] <= bx1)
                    & (pts_u[:, 1] >= by0) & (pts_u[:, 1] <= by1)
                    & (pts_u[:, 2] >= bz0) & (pts_u[:, 2] <= bz1)
                )
                if not np.any(in_rb):
                    continue
                sub_u = rem_u[in_rb]
                reg_free = _classify_probes_observed_free(
                    probes_flat[sub_u],
                    rviews,
                    ray_free_margin_m=ray_free_margin_m,
                )
                if np.any(reg_free):
                    free_flat_all[sub_u[reg_free]] = True
                    merged_region_free_probes += int(np.sum(reg_free))
                    merged_region_ids_used.add(str(rmem.get("region_id", "")))
        free_by_pose_all = free_flat_all.reshape(p_tot, n_q)

        # 4. Aggregate exact per-segment verdicts & strict tri-state priority (blocked > unknown > clear)
        #    while keeping safe_travel_distance_m conservatively bounded by min(first_unknown, first_collision).
        first_collision_seg: int | None = None
        first_collision_dist: float | None = None
        first_collision_xyz: tuple[float, float, float] | None = None
        first_collision_eid: str | None = None
        first_unknown_seg: int | None = None
        first_unknown_dist: float | None = None
        global_min_clear: float | None = float(pose_min_clear.min()) if np.isfinite(pose_min_clear).any() else None
        total_probes_all = int(free_flat_all.size)
        free_probes_all = int(np.sum(free_flat_all))
        unobserved_pocket_pts: list[np.ndarray] = []
        seg_results: list[SweptSegmentResult] = []

        for seg_idx, p0_i, p1_i, alphas, seg_start_dist, seg_len in seg_meta:
            n_poses = p1_i - p0_i
            seg_c_arr = pose_min_clear[p0_i:p1_i]
            seg_min_clear: float | None = float(seg_c_arr.min()) if np.isfinite(seg_c_arr).any() else None
            seg_hits_arr = pose_occ_hits[p0_i:p1_i]
            seg_occ_hits = int(np.sum(seg_hits_arr))
            seg_first_contact: tuple[float, float, float] | None = None
            seg_block_eid: str | None = None
            seg_blocked_alpha: float | None = None

            hit_local = np.flatnonzero(seg_hits_arr > 0)
            if len(hit_local) > 0:
                first_p_loc = int(hit_local[0])
                seg_blocked_alpha = float(alphas[first_p_loc])
                c_idx = int(pose_contact_idx[p0_i + first_p_loc])
                if c_idx >= 0:
                    contact_pt = occ_xyz[c_idx]
                    seg_first_contact = (float(contact_pt[0]), float(contact_pt[1]), float(contact_pt[2]))
                    seg_block_eid = _owner_of_point(contact_pt)

            free_by_pose = free_by_pose_all[p0_i:p1_i]
            seg_free_count = int(np.sum(free_by_pose))
            seg_total_probes = int(free_by_pose.size)
            seg_unobs_count = seg_total_probes - seg_free_count
            seg_free_ratio = seg_free_count / float(max(1, seg_total_probes))

            pose_free_ratios = np.mean(free_by_pose, axis=1)
            unobs_poses = np.flatnonzero(pose_free_ratios < float(min_observed_free_ratio))
            seg_unobs_alpha = float(alphas[int(unobs_poses[0])]) if len(unobs_poses) else None
            if len(unobs_poses):
                unobs_pts = probes_all[p0_i:p1_i][unobs_poses][~free_by_pose[unobs_poses]]
                if len(unobs_pts):
                    unobserved_pocket_pts.append(unobs_pts)

            if seg_blocked_alpha is not None:
                seg_status = "blocked"
            elif seg_free_ratio < float(min_observed_free_ratio) or seg_unobs_alpha is not None:
                seg_status = "unknown"
            else:
                seg_status = "clear"

            seg_results.append(
                SweptSegmentResult(
                    segment_index=seg_idx,
                    status=seg_status,
                    min_clearance_m=seg_min_clear,
                    observed_free_ratio=seg_free_ratio,
                    occupied_voxel_count=seg_occ_hits,
                    unobserved_voxel_count=seg_unobs_count,
                    first_contact_xyz_m=seg_first_contact,
                    blocking_entity_id=seg_block_eid,
                )
            )

            # Record earliest measured collision across ALL segments (never masked by earlier unknown!)
            if seg_blocked_alpha is not None and first_collision_seg is None:
                prev_alpha = max(0.0, seg_blocked_alpha - (1.0 / max(1, n_poses - 1)))
                first_collision_seg = seg_idx
                first_collision_dist = seg_start_dist + prev_alpha * seg_len
                first_collision_xyz = seg_first_contact
                first_collision_eid = seg_block_eid

            # Record earliest conservative unknown boundary across ALL segments
            if (
                unknown_policy == "conservative"
                and first_unknown_seg is None
                and (seg_free_ratio < float(min_observed_free_ratio) or seg_unobs_alpha is not None)
            ):
                stop_alpha = seg_unobs_alpha if seg_unobs_alpha is not None else 0.0
                prev_alpha = max(0.0, stop_alpha - (1.0 / max(1, n_poses - 1)))
                first_unknown_seg = seg_idx
                first_unknown_dist = seg_start_dist + prev_alpha * seg_len

        overall_free_ratio = free_probes_all / float(max(1, total_probes_all))
        if first_collision_seg is not None:
            # Strict priority: measured physical collision (`blocked`) always dominates `unknown`!
            overall_decision = "blocked"
            overall_reason = "swept_volume_collision_with_measured_surface"
            first_block_seg: int | None = first_collision_seg
            first_block_xyz: tuple[float, float, float] | None = first_collision_xyz
            blocking_eid: str | None = first_collision_eid
            assert first_collision_dist is not None
            if unknown_policy == "conservative" and first_unknown_dist is not None:
                safe_dist = min(first_collision_dist, first_unknown_dist)
            else:
                safe_dist = first_collision_dist
        elif unknown_policy == "conservative" and (
            first_unknown_seg is not None or overall_free_ratio < float(min_observed_free_ratio)
        ):
            overall_decision = "unknown"
            overall_reason = (
                "swept_corridor_enters_unobserved_or_occluded_space"
                if first_unknown_seg is not None
                else "insufficient_observed_free_coverage"
            )
            first_block_seg = first_unknown_seg
            first_block_xyz = None
            blocking_eid = None
            safe_dist = first_unknown_dist if first_unknown_dist is not None else 0.0
        else:
            overall_decision = "clear"
            overall_reason = "swept_corridor_verified_observed_free"
            first_block_seg = None
            first_block_xyz = None
            blocking_eid = None
            safe_dist = total_length

        safe_frac = (safe_dist / total_length) if total_length > 1e-9 else (1.0 if overall_decision == "clear" else 0.0)
        safe_frac = float(np.clip(safe_frac, 0.0, 1.0))

        reobs_hint: dict[str, Any] | None = None
        if overall_decision == "unknown":
            if unobserved_pocket_pts:
                all_u = np.vstack(unobserved_pocket_pts)
                u_ctr = tuple(float(v) for v in np.median(all_u, axis=0))
            else:
                u_ctr = tuple(float(v) for v in wps[min(len(wps) - 1, (first_block_seg or 0) + 1)][:3, 3])
            reobs_hint = {
                "missing_evidence": ["unobserved_swept_corridor_volume"],
                "target_entity_id": None,
                "region_id": None,
                "recommended_camera_role": "mobile",
                "recommended_camera_id": None,
                "recommended_viewpoint_xyz_m": [round(u_ctr[0], 4), round(u_ctr[1], 4), round(u_ctr[2] + 0.30, 4)],
                "reason": "Inspect occluded/unobserved blind pocket along swept trajectory before execution.",
                "unobserved_centroid_xyz_m": [round(v, 5) for v in u_ctr],
            }

        collision_phase, dist_to_goal_m = _classify_swept_collision_phase(
            first_block_xyz if overall_decision == "blocked" else None,
            first_block_seg if overall_decision == "blocked" else None,
            first_collision_dist if overall_decision == "blocked" else None,
            goal_ref_xyz=goal_ref_xyz,
            total_length_m=total_length,
            num_segments=len(seg_pairs),
            exclude_goal_radius_m=goal_excl_r,
            max_capsule_radius_m=max(cap_radii),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        verdict_metrics: dict[str, Any] = {
            "clearance_field_version": resolved_version,
            "occupied_voxel_count": int(len(occ_xyz)),
            "excluded_held_voxel_count": int(excluded_held_voxels),
            "excluded_tool_voxel_count": int(excluded_tool_voxels),
            "excluded_goal_voxel_count": int(excluded_goal_voxels),
            "excluded_goal_entity_ids": sorted(goal_excl_ids),
            "exclude_goal_radius_m": float(goal_excl_r),
            "exclude_target_xyz_m": [round(float(v), 5) for v in goal_ref_xyz] if (exclude_target_xyz_m is not None or goal_excl_r > 0.0) else None,
            "collision_phase": collision_phase,
            "distance_to_goal_m": round(float(dist_to_goal_m), 5) if dist_to_goal_m is not None else None,
            "excluded_robot_capsule_voxel_count": int(
                excluded_robot_capsule_voxels + (snap.robot_capsule_filtered_points if snap is not None else 0)
            ),
            "excluded_support_voxel_count": int(excluded_support_voxels),
            "self_masked_start_probe_count": int(self_masked_start_probes),
            "observed_free_far_plane_probes": int(far_plane_free_probes),
            "far_plane_free_space_used": bool(far_plane_free_probes > 0),
            "merged_region_free_probes": int(merged_region_free_probes),
            "used_merged_region_memory": bool(merged_region_free_probes > 0),
            "merged_region_ids_used": sorted(merged_region_ids_used),
            "spatial_excluded_held_entity_ids": sorted(spatial_excl_ids),
            "fabricated_depth": False,
            "denoised_isolated_voxel_count": int(snap.denoised_isolated_voxel_count) if snap is not None else 0,
            "exclude_support_plane_m": float(exclude_support_plane_m) if exclude_support_plane_m is not None else None,
            "excluded_entity_ids": list(effective_exclude_ids),
            "active_camera_count": len(active_views),
            "unknown_policy": unknown_policy,
            "min_observed_free_ratio": float(min_observed_free_ratio),
            "safety_margin_m": float(safety_margin_m),
            "held_obb_frame": held_obb_frame,
        }
        if held_obb_local_offset_m is not None:
            verdict_metrics["held_obb_local_offset_m"] = round(held_obb_local_offset_m, 5)
        if held_obb_frame_warning is not None:
            verdict_metrics["held_obb_frame_warning"] = held_obb_frame_warning

        return SweptCollisionVerdict(
            decision=overall_decision,
            cursor=cursor,
            safe_travel_fraction=safe_frac,
            safe_travel_distance_m=float(safe_dist),
            total_path_length_m=float(total_length),
            min_clearance_m=global_min_clear,
            observed_free_ratio=overall_free_ratio,
            first_blocking_segment=first_block_seg,
            first_blocking_xyz_m=first_block_xyz,
            blocking_entity_id=blocking_eid,
            segments=tuple(seg_results),
            reobservation_hint=reobs_hint,
            latency_ms=elapsed_ms,
            reason=overall_reason,
            metrics=verdict_metrics,
            collision_phase=collision_phase,
            distance_to_goal_m=dist_to_goal_m,
        )

    def get_occupied_points_world(
        self,
        *,
        field_version: int | None = None,
        exclude_support_z_m: float | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
    ) -> np.ndarray:
        """Return filtered world-frame occupied voxel centers for a retained clearance-field version."""
        with self._snap_lock:
            if field_version is not None:
                snap = self._snapshots.get(int(field_version))
                if snap is None:
                    raise KeyError(f"Clearance field version {field_version!r} is not retained")
            else:
                snap = self._snapshots.get(self._version)
        occ_xyz = snap.voxel_xyz if snap is not None else self._voxel_xyz
        if len(occ_xyz) == 0:
            return np.empty((0, 3), dtype=np.float64)
        keep = np.ones(len(occ_xyz), dtype=bool)
        if exclude_support_z_m is not None:
            keep &= occ_xyz[:, 2] > float(exclude_support_z_m)
        all_caps: list[Capsule3D] = []
        if snap is not None and snap.robot_link_capsules_world:
            all_caps.extend(snap.robot_link_capsules_world)
        if robot_link_capsules_world:
            all_caps.extend(normalize_world_capsules(robot_link_capsules_world))
        if all_caps and np.any(keep):
            in_rob = mask_points_in_world_capsules(occ_xyz[keep], all_caps, pad_m=self.voxel_size_m + 0.008)
            if np.any(in_rob):
                k_idx = np.flatnonzero(keep)
                keep[k_idx[in_rob]] = False
        return occ_xyz[keep].copy()

    def evaluate_grasp_proposals_clearance(
        self,
        proposals: Sequence[Mapping[str, Any]],
        *,
        field_version: int | None = None,
        exclude_entity_obb: OrientedBox3D | None = None,
        exclude_bounds_xyz: tuple[float, float, float, float, float, float] | None = None,
        support_plane_z_m: float | None = None,
        support_clearance_margin_m: float = 0.012,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        safety_margin_m: float = 0.004,
        ray_free_margin_m: float = 0.015,
    ) -> list[tuple[str, float | None]]:
        """Batch-check neighbor obstacle clearance for candidate two-finger 6-DoF grasp proposals.

        Excludes the target entity's own 3D volume (OBB or bounds), support plane below
        ``support_plane_z_m + support_clearance_margin_m``, and ``robot_link_capsules_world`` so
        only genuine external neighbor obstacles are checked. Returns ``(decision, clearance_m)``
        per proposal where ``decision`` is ``"clear" | "blocked" | "unknown" | "unchecked"``.
        """
        if not proposals:
            return []
        with self._snap_lock:
            if field_version is not None:
                snap = self._snapshots.get(int(field_version))
                if snap is None:
                    return [("unchecked", None) for _ in proposals]
            else:
                snap = self._snapshots.get(self._version)
        if snap is None:
            occ_xyz = self._voxel_xyz
            active_views = list(self._views_by_cam.values())
        else:
            occ_xyz = snap.voxel_xyz
            active_views = list(snap.views_by_cam.values())
        if len(occ_xyz) == 0 and not active_views:
            return [("unchecked", None) for _ in proposals]

        neighbor_xyz = occ_xyz
        if len(neighbor_xyz) > 0:
            keep = np.ones(len(neighbor_xyz), dtype=bool)
            if support_plane_z_m is not None:
                keep &= neighbor_xyz[:, 2] > (float(support_plane_z_m) + float(support_clearance_margin_m))
            all_caps: list[Capsule3D] = []
            if snap is not None and snap.robot_link_capsules_world:
                all_caps.extend(snap.robot_link_capsules_world)
            if robot_link_capsules_world:
                all_caps.extend(normalize_world_capsules(robot_link_capsules_world))
            if all_caps and np.any(keep):
                in_rob = mask_points_in_world_capsules(neighbor_xyz[keep], all_caps, pad_m=self.voxel_size_m + 0.008)
                if np.any(in_rob):
                    idx = np.flatnonzero(keep)
                    keep[idx[in_rob]] = False
            if exclude_entity_obb is not None and np.any(keep):
                pad = max(self.voxel_size_m + 0.006, 0.010)
                sdf = _box_sdf_points(
                    neighbor_xyz[keep],
                    exclude_entity_obb.center_array(),
                    exclude_entity_obb.rotation_matrix(),
                    0.5 * exclude_entity_obb.extents_array(),
                )
                in_target = sdf <= pad
                if np.any(in_target):
                    idx = np.flatnonzero(keep)
                    keep[idx[in_target]] = False
            elif exclude_bounds_xyz is not None and np.any(keep):
                x0, x1, y0, y1, z0, z1 = (float(v) for v in exclude_bounds_xyz)
                pad = max(self.voxel_size_m + 0.006, 0.010)
                pts_k = neighbor_xyz[keep]
                in_target = (
                    (pts_k[:, 0] >= x0 - pad)
                    & (pts_k[:, 0] <= x1 + pad)
                    & (pts_k[:, 1] >= y0 - pad)
                    & (pts_k[:, 1] <= y1 + pad)
                    & (pts_k[:, 2] >= z0 - pad)
                    & (pts_k[:, 2] <= z1 + pad)
                )
                if np.any(in_target):
                    idx = np.flatnonzero(keep)
                    keep[idx[in_target]] = False
            neighbor_xyz = neighbor_xyz[keep]

        tree = cKDTree(neighbor_xyz) if len(neighbor_xyz) > 0 else None
        results: list[tuple[str, float | None]] = []
        for prop in proposals:
            g_xyz = np.asarray(prop["grasp_xyz_m"], dtype=np.float64).reshape(3)
            p_xyz = np.asarray(prop["pregrasp_xyz_m"], dtype=np.float64).reshape(3)
            jaw_ax = np.asarray(prop.get("jaw_axis_xyz", (1.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
            j_norm = float(np.linalg.norm(jaw_ax))
            jaw_ax = (jaw_ax / j_norm) if j_norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            app_ax = np.asarray(prop.get("approach_axis_xyz", (0.0, 0.0, -1.0)), dtype=np.float64).reshape(3)
            a_norm = float(np.linalg.norm(app_ax))
            app_ax = (app_ax / a_norm) if a_norm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
            req_w = max(0.006, float(prop.get("required_jaw_width_m", 0.04)))
            f_thick = max(0.004, float(prop.get("finger_thickness_m", 0.015)))
            f_rad = 0.5 * f_thick
            half_span = 0.5 * req_w + f_rad

            # Probe both finger pads at grasp, mid-shank (2 cm back along -approach), and pregrasp approach corridor
            back_2cm = -0.020 * app_ax
            back_4cm = -0.040 * app_ax
            mid_app = 0.5 * (g_xyz + p_xyz)
            probes = np.vstack(
                [
                    g_xyz + half_span * jaw_ax,
                    g_xyz - half_span * jaw_ax,
                    g_xyz + half_span * jaw_ax + back_2cm,
                    g_xyz - half_span * jaw_ax + back_2cm,
                    g_xyz + half_span * jaw_ax + back_4cm,
                    g_xyz - half_span * jaw_ax + back_4cm,
                    mid_app,
                    p_xyz,
                ]
            )
            if tree is not None:
                dists, _ = tree.query(probes, k=1)
                min_clr = float(np.min(dists)) - f_rad
            else:
                min_clr = 0.25

            if min_clr < float(safety_margin_m):
                results.append(("blocked", max(0.0, float(min_clr))))
                continue

            if active_views:
                free_mask = _classify_probes_observed_free(
                    probes,
                    active_views,
                    ray_free_margin_m=float(ray_free_margin_m),
                )
                free_ratio = float(np.mean(free_mask))
                if free_ratio < 0.45:
                    results.append(("unknown", float(min_clr)))
                    continue
            results.append(("clear", float(min_clr)))
        return results
