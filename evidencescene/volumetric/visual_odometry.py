"""Ground-truth-free Schur-observability-gated RGB-D Visual Odometry (EvidenceScene v4 Pillar 4).

Implements ``VOFrameAlignment``, ``ExternalVOEstimator``, and ``RgbdVisualOdometryAdapter``
strictly on existing core dependencies (``numpy``, ``scipy``, ``opencv``) with zero heavy
external VO packages:
- ``pose_source == "calibrated_known"``: instant zero-overhead passthrough (preserves exact
  v3.6.1 latency and determinism).
- ``pose_source in ("noisy_odometry", "unknown")``: static-background RGB-D SIFT mutual
  matching + 3D RANSAC Kabsch + fast point-to-plane ICP refinement against the committed
  static map, strictly gated by the 6-DoF Schur observability rank & condition-number gate.
- **Strict Abstention Red Line**: blank walls, planar featureless tabletops, or rank-deficient
  views (`observability_rank < 6`) unconditionally return ``method="abstained"`` and
  ``observability_status="insufficient"`` so the caller NEVER fuses them into committed surfels
  or entity poses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from evidencescene.volumetric.graph_types import CalibratedViewAdapter, ObjectState3D

VO_METHODS = frozenset({"known_extrinsics", "rgbd_icp_sift", "abstained"})
VO_POSE_SOURCES = frozenset({"calibrated_known", "noisy_odometry", "unknown"})
VO_OBSERVABILITY_STATUSES = frozenset({"sufficient", "insufficient", "unknown"})


@dataclass(frozen=True)
class VOFrameAlignment:
    """Observability-gated RGB-D visual odometry alignment receipt for one camera frame."""

    camera_id: str
    method: str  # "known_extrinsics" | "rgbd_icp_sift" | "abstained"
    world_from_camera_4x4: tuple[tuple[float, ...], ...] | None
    correction_delta_m: float | None
    correction_delta_deg: float | None
    inlier_count: int
    residual_rmse_m: float | None
    observability_status: str  # "sufficient" | "insufficient" | "unknown"
    observability_rank: int | None  # Schur rank in [0, 6]
    drift_bound_m: float | None
    reason: str
    latency_ms: float = 0.0
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.method not in VO_METHODS:
            raise ValueError(f"Invalid VO method {self.method!r}")
        if self.observability_status not in VO_OBSERVABILITY_STATUSES:
            raise ValueError(f"Invalid VO observability_status {self.observability_status!r}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def pose_matrix(self) -> np.ndarray | None:
        if self.world_from_camera_4x4 is None:
            return None
        return np.asarray(self.world_from_camera_4x4, dtype=np.float64).reshape(4, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "method": self.method,
            "world_from_camera_4x4": (
                [[round(float(x), 6) for x in row] for row in self.world_from_camera_4x4]
                if self.world_from_camera_4x4 is not None
                else None
            ),
            "correction_delta_m": round(float(self.correction_delta_m), 5) if self.correction_delta_m is not None else None,
            "correction_delta_deg": round(float(self.correction_delta_deg), 4) if self.correction_delta_deg is not None else None,
            "inlier_count": int(self.inlier_count),
            "residual_rmse_m": round(float(self.residual_rmse_m), 5) if self.residual_rmse_m is not None else None,
            "observability_status": self.observability_status,
            "observability_rank": int(self.observability_rank) if self.observability_rank is not None else None,
            "drift_bound_m": round(float(self.drift_bound_m), 5) if self.drift_bound_m is not None else None,
            "reason": self.reason,
            "latency_ms": round(float(self.latency_ms), 4),
            "metrics": dict(self.metrics),
        }


class ExternalVOEstimator(Protocol):
    """Optional pluggable VO backend protocol for future extensions."""

    def estimate_pose(
        self,
        view: CalibratedViewAdapter,
        prior_world_from_camera: np.ndarray | None,
    ) -> tuple[np.ndarray | None, int, float | None]: ...


def _se3_to_tuple(T: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(x) for x in row) for row in np.asarray(T, dtype=np.float64).reshape(4, 4))


def _se3_delta(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    """Return ``(translation_delta_m, rotation_delta_deg)`` between two 4x4 SE(3) transforms."""
    dt = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
    dR = T_a[:3, :3].T @ T_b[:3, :3]
    tr = float(np.clip(0.5 * (dR[0, 0] + dR[1, 1] + dR[2, 2] - 1.0), -1.0, 1.0))
    return dt, float(math.degrees(math.acos(tr)))


def _kabsch_se3(src_c: np.ndarray, dst_w: np.ndarray) -> np.ndarray:
    """Exact Kabsch SVD rigid alignment mapping ``src_c`` (camera) -> ``dst_w`` (world)."""
    c_src = src_c.mean(axis=0)
    c_dst = dst_w.mean(axis=0)
    H = (src_c - c_src).T @ (dst_w - c_dst)
    u, _, vt = np.linalg.svd(H)
    R = vt.T @ u.T
    if float(np.linalg.det(R)) < 0.0:
        vt[-1, :] *= -1.0
        R = vt.T @ u.T
    t = c_dst - R @ c_src
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _exp_se3(xi: np.ndarray) -> np.ndarray:
    """Exact SE(3) exponential map for 6-vector ``xi = [omega_3, v_3]`` (left perturbation)."""
    w = xi[:3]
    v = xi[3:6]
    theta = float(np.linalg.norm(w))
    T = np.eye(4, dtype=np.float64)
    if theta < 1e-8:
        T[:3, :3] = np.eye(3) + _skew(w)
        T[:3, 3] = v
        return T
    K = _skew(w / theta)
    R = np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)
    T[:3, :3] = R
    T[:3, 3] = v
    return T


def _default_schur_gate(
    pose_jacobian_ax: np.ndarray,
    *,
    required_pose_rank: int = 6,
    minimum_translational_singular_value: float = 0.05,
    maximum_translational_condition_number: float = 500.0,
) -> dict[str, Any]:
    """Pure-NumPy 6-DoF Schur observability rank & translational conditioning gate."""
    A = np.asarray(pose_jacobian_ax, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] != 6 or A.shape[0] < 6 or not np.isfinite(A).all():
        return {
            "admitted": False,
            "marginal_pose_rank": 0,
            "translational_min_singular_value": 0.0,
            "translational_condition_number": float("inf"),
            "reason": "insufficient_jacobian_rows",
        }
    s = np.linalg.svd(A, compute_uv=False)
    s_max = float(s[0]) if len(s) else 0.0
    if s_max <= 1e-12:
        return {
            "admitted": False,
            "marginal_pose_rank": 0,
            "translational_min_singular_value": 0.0,
            "translational_condition_number": float("inf"),
            "reason": "zero_information_matrix",
        }
    # Effective numerical rank threshold tied to conditioning bound: catches noisy planar/dihedral
    # near-singular modes cleanly without letting sensor noise masquerade as full rank-6 geometry!
    tol = max(1e-6, (1.0 / max(float(maximum_translational_condition_number), 10.0)) * s_max)
    rank = int(np.sum(s > tol))
    H = A.T @ A  # 6x6 information matrix ordered [rot_3, trans_3]
    H_rr = H[:3, :3]
    H_rt = H[:3, 3:]
    H_tt = H[3:, 3:]
    # 3x3 marginal translational Schur complement: S_t = H_tt - H_rt^T H_rr^+ H_rt
    S_t = H_tt - H_rt.T @ np.linalg.pinv(H_rr, rcond=1e-6) @ H_rt
    S_t = 0.5 * (S_t + S_t.T)
    ev_t = np.maximum(0.0, np.linalg.eigvalsh(S_t))
    sv_t = np.sqrt(ev_t)
    min_sv = float(sv_t[0])
    max_sv = float(sv_t[-1])
    cond_t = (max_sv / min_sv) if min_sv > 1e-12 else float("inf")
    # Effective translational rank from Schur complement S_t (each unconstrained axis reduces rank by 1)
    t_tol = max(1e-6, (1.0 / max(float(maximum_translational_condition_number), 10.0)) * max_sv) if max_sv > 1e-12 else 1.0
    t_rank = int(np.sum(sv_t > t_tol))
    rank = min(rank, 3 + t_rank)
    admitted = (
        rank >= int(required_pose_rank)
        and min_sv >= float(minimum_translational_singular_value)
        and cond_t <= float(maximum_translational_condition_number)
    )
    if rank < int(required_pose_rank):
        reason = f"schur_rank_deficient:{rank}<{required_pose_rank}"
    elif min_sv < float(minimum_translational_singular_value):
        reason = "schur_translational_information_too_weak"
    elif cond_t > float(maximum_translational_condition_number):
        reason = "schur_translational_ill_conditioned"
    else:
        reason = "schur_observability_gate_admitted"
    return {
        "admitted": bool(admitted),
        "marginal_pose_rank": rank,
        "translational_min_singular_value": min_sv,
        "translational_condition_number": cond_t,
        "reason": reason,
    }


def _extract_depth_points_and_normals_camera(
    view: CalibratedViewAdapter,
    *,
    stride: int = 4,
    dynamic_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized camera-frame 3D point cloud & finite-difference surface normals."""
    h, w = view.height, view.width
    d = np.asarray(view.depth_m, dtype=np.float64)
    val = view.effective_valid_mask()
    if dynamic_mask is not None:
        val = val & (~dynamic_mask)
    K = view.intrinsics_3x3
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    st = max(1, int(stride))
    rad_n = 2
    if h <= 2 * rad_n or w <= 2 * rad_n:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    # Mild 3x3 smoothing strictly for surface normal stability on noisy planar depth
    d_safe = np.where(val, d, 0.0)
    w_safe = val.astype(np.float64)
    d_blur = cv2.boxFilter(d_safe, ddepth=-1, ksize=(3, 3), normalize=False)
    w_blur = cv2.boxFilter(w_safe, ddepth=-1, ksize=(3, 3), normalize=False)
    d_nrm = np.where(w_blur >= 5.0, d_blur / np.maximum(w_blur, 1.0), d)

    vs = np.arange(rad_n, h - rad_n, st, dtype=np.int32)
    us = np.arange(rad_n, w - rad_n, st, dtype=np.int32)
    if len(vs) == 0 or len(us) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    vv, uu = np.meshgrid(vs, us, indexing="ij")
    v_flat = vv.ravel()
    u_flat = uu.ravel()

    ok = (
        val[v_flat, u_flat]
        & val[v_flat, u_flat + rad_n]
        & val[v_flat, u_flat - rad_n]
        & val[v_flat + rad_n, u_flat]
        & val[v_flat - rad_n, u_flat]
    )
    if not np.any(ok):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    vf = v_flat[ok]
    uf = u_flat[ok]

    def _bp(vi: np.ndarray, ui: np.ndarray, depth_arr: np.ndarray) -> np.ndarray:
        z = depth_arr[vi, ui]
        return np.column_stack([(ui.astype(np.float64) - cx) * z / fx, (vi.astype(np.float64) - cy) * z / fy, z])

    p0 = _bp(vf, uf, d)
    px_p = _bp(vf, uf + rad_n, d_nrm)
    px_m = _bp(vf, uf - rad_n, d_nrm)
    py_p = _bp(vf + rad_n, uf, d_nrm)
    py_m = _bp(vf - rad_n, uf, d_nrm)

    # Reject depth discontinuities (flying edges) with depth-adaptive tolerance for room-scale oblique walls
    jump_tol = np.maximum(0.03, 0.03 * np.maximum(p0[:, 2], 0.5))
    jump_ok = (
        (np.abs(px_p[:, 2] - p0[:, 2]) < jump_tol)
        & (np.abs(px_m[:, 2] - p0[:, 2]) < jump_tol)
        & (np.abs(py_p[:, 2] - p0[:, 2]) < jump_tol)
        & (np.abs(py_m[:, 2] - p0[:, 2]) < jump_tol)
    )
    if not np.any(jump_ok):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    p0 = p0[jump_ok]
    dx = px_p[jump_ok] - px_m[jump_ok]
    dy = py_p[jump_ok] - py_m[jump_ok]
    n = np.cross(dy, dx)
    nrm = np.linalg.norm(n, axis=1)
    n_ok = nrm > 1e-8
    if not np.any(n_ok):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    p0 = p0[n_ok]
    n = n[n_ok] / nrm[n_ok, None]
    # Orient normals toward camera origin (-p0)
    flip = np.sum(n * (-p0), axis=1) < 0.0
    n[flip] = -n[flip]
    return p0, n


class RgbdVisualOdometryAdapter:
    """Observability-gated RGB-D visual odometry adapter (SIFT + RANSAC + point-to-plane ICP + Schur gate)."""

    def __init__(
        self,
        *,
        schur_gate_fn: Callable[..., Any] | None = None,
        external_estimator: ExternalVOEstimator | None = None,
        max_map_points: int = 12000,
        min_inliers: int = 12,
        max_residual_rmse_m: float = 0.025,
        minimum_translational_singular_value: float = 0.05,
        maximum_translational_condition_number: float = 60.0,
    ) -> None:
        self._schur_gate_fn = schur_gate_fn
        self._external_estimator = external_estimator
        self.max_map_points = max(512, int(max_map_points))
        self.min_inliers = max(6, int(min_inliers))
        self.max_residual_rmse_m = float(max_residual_rmse_m)
        self.minimum_translational_singular_value = float(minimum_translational_singular_value)
        self.maximum_translational_condition_number = float(maximum_translational_condition_number)
        self._sift_small = cv2.SIFT_create(nfeatures=280)
        self._sift = cv2.SIFT_create(nfeatures=600)
        self._bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self._map_pts_w: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._map_normals_w: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._map_tree: cKDTree | None = None
        self._ref_kp_xyz_w: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._ref_desc: np.ndarray = np.zeros((0, 128), dtype=np.float32)

    def reset(self) -> None:
        self._map_pts_w = np.zeros((0, 3), dtype=np.float64)
        self._map_normals_w = np.zeros((0, 3), dtype=np.float64)
        self._map_tree = None
        self._ref_kp_xyz_w = np.zeros((0, 3), dtype=np.float64)
        self._ref_desc = np.zeros((0, 128), dtype=np.float32)

    @property
    def static_map_size(self) -> int:
        return int(len(self._map_pts_w))

    def _build_dynamic_mask(
        self,
        view: CalibratedViewAdapter,
        T_wc: np.ndarray | None,
        dynamic_entities: Mapping[str, ObjectState3D] | None,
    ) -> np.ndarray | None:
        if not dynamic_entities or T_wc is None:
            return None
        h, w = view.height, view.width
        dyn = np.zeros((h, w), dtype=bool)
        R_cw = T_wc[:3, :3].T
        t_cw = -(R_cw @ T_wc[:3, 3])
        K = view.intrinsics_3x3
        for st in dynamic_entities.values():
            if not hasattr(st, "obb"):
                continue
            ext = st.obb.extents_array()
            # Never mask large room-scale static walls/cabinets/fixtures (> 0.30 m) as dynamic foreground!
            if float(np.max(ext)) > 0.30:
                continue
            c = st.obb.center_array()
            r = 0.65 * float(np.linalg.norm(ext))
            pc = R_cw @ c + t_cw
            if pc[2] <= view.min_depth_m:
                continue
            uf = K[0, 0] * pc[0] / pc[2] + K[0, 2]
            vf = K[1, 1] * pc[1] / pc[2] + K[1, 2]
            ru = int(math.ceil(K[0, 0] * r / pc[2])) + 2
            rv = int(math.ceil(K[1, 1] * r / pc[2])) + 2
            u0, u1 = max(0, int(round(uf)) - ru), min(w, int(round(uf)) + ru + 1)
            v0, v1 = max(0, int(round(vf)) - rv), min(h, int(round(vf)) + rv + 1)
            if u0 < u1 and v0 < v1:
                dyn[v0:v1, u0:u1] = True
        if not np.any(dyn):
            return None
        # Safety guard: if dynamic masks cover > 65% of the image, keep static pixels unmasked
        if float(np.mean(dyn)) > 0.65:
            return None
        return dyn

    def _extract_sift_3d(
        self,
        view: CalibratedViewAdapter,
        *,
        dynamic_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract static-background SIFT 3D camera-frame keypoints & 128-D descriptors."""
        gray = cv2.cvtColor(view.rgb_u8, cv2.COLOR_RGB2GRAY)
        val = view.effective_valid_mask()
        if dynamic_mask is not None:
            val = val & (~dynamic_mask)
        mask_u8 = (val.astype(np.uint8) * 255)
        max_dim = max(view.height, view.width)
        scale = 1.0
        if max_dim > 640:
            scale = 640.0 / float(max_dim)
            sw = max(32, int(round(view.width * scale)))
            sh = max(32, int(round(view.height * scale)))
            gray_det = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
            mask_det = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
        else:
            gray_det = gray
            mask_det = mask_u8
        sift_det = self._sift_small if max_dim <= 320 else self._sift
        kps, desc = sift_det.detectAndCompute(gray_det, mask_det)
        if not kps or desc is None or len(kps) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 128), dtype=np.float32)

        pts_uv = np.array([kp.pt for kp in kps], dtype=np.float64)
        if scale < 1.0:
            pts_uv[:, 0] *= float(view.width) / float(gray_det.shape[1])
            pts_uv[:, 1] *= float(view.height) / float(gray_det.shape[0])
        ui = np.clip(np.rint(pts_uv[:, 0]).astype(np.int32), 0, view.width - 1)
        vi = np.clip(np.rint(pts_uv[:, 1]).astype(np.int32), 0, view.height - 1)
        ok_v, z_v = view.effective_valid_at(vi, ui)
        if dynamic_mask is not None:
            ok_v &= ~dynamic_mask[vi, ui]
        if not np.any(ok_v):
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 128), dtype=np.float32)
        u_ok = pts_uv[ok_v, 0]
        v_ok = pts_uv[ok_v, 1]
        z_ok = z_v[ok_v]
        K = view.intrinsics_3x3
        pts_c = np.column_stack([(u_ok - K[0, 2]) * z_ok / K[0, 0], (v_ok - K[1, 2]) * z_ok / K[1, 1], z_ok])
        return pts_c, np.asarray(desc[ok_v], dtype=np.float32)

    def register_static_reference(
        self,
        view: CalibratedViewAdapter,
        world_from_camera_4x4: np.ndarray,
        *,
        dynamic_entities: Mapping[str, ObjectState3D] | None = None,
    ) -> None:
        """Fuse a verified static calibrated frame into the VO reference map & keyframe ledger."""
        T_wc = np.asarray(world_from_camera_4x4, dtype=np.float64).reshape(4, 4)
        R_wc = T_wc[:3, :3]
        t_wc = T_wc[:3, 3]
        dyn = self._build_dynamic_mask(view, T_wc, dynamic_entities)

        st = max(2, int(math.ceil(math.sqrt((view.height * view.width) / 2400.0))))
        pts_c, nrm_c = _extract_depth_points_and_normals_camera(view, stride=st, dynamic_mask=dyn)
        if len(pts_c) > 0:
            pts_w = pts_c @ R_wc.T + t_wc[None, :]
            nrm_w = nrm_c @ R_wc.T
            if len(self._map_pts_w) > 0:
                self._map_pts_w = np.vstack([self._map_pts_w, pts_w])
                self._map_normals_w = np.vstack([self._map_normals_w, nrm_w])
            else:
                self._map_pts_w = pts_w
                self._map_normals_w = nrm_w
            if len(self._map_pts_w) > self.max_map_points:
                pick = np.linspace(0, len(self._map_pts_w) - 1, self.max_map_points, dtype=np.int64)
                self._map_pts_w = self._map_pts_w[pick]
                self._map_normals_w = self._map_normals_w[pick]
            self._map_tree = cKDTree(self._map_pts_w, balanced_tree=False, compact_nodes=False, leafsize=24)

        kp_c, desc = self._extract_sift_3d(view, dynamic_mask=dyn)
        if len(kp_c) > 0:
            kp_w = kp_c @ R_wc.T + t_wc[None, :]
            if len(self._ref_kp_xyz_w) > 0:
                self._ref_kp_xyz_w = np.vstack([self._ref_kp_xyz_w, kp_w])
                self._ref_desc = np.vstack([self._ref_desc, desc])
            else:
                self._ref_kp_xyz_w = kp_w
                self._ref_desc = desc
            if len(self._ref_kp_xyz_w) > 3600:
                self._ref_kp_xyz_w = self._ref_kp_xyz_w[-3600:]
                self._ref_desc = self._ref_desc[-3600:]

    def _run_schur_gate(self, A_x: np.ndarray) -> dict[str, Any]:
        if self._schur_gate_fn is not None:
            rep = self._schur_gate_fn(
                pose_jacobian_ax=A_x,
                landmark_jacobian_ay=None,
                candidate_pose_index=0,
                required_pose_rank=6,
                minimum_translational_singular_value=self.minimum_translational_singular_value,
                maximum_translational_condition_number=self.maximum_translational_condition_number,
            )
            # Also enforce strict relative SVD rank check so near-degenerate planar modes cannot slip through
            # floating-point machine-epsilon SVD thresholds!
            fallback = _default_schur_gate(
                A_x,
                required_pose_rank=6,
                minimum_translational_singular_value=self.minimum_translational_singular_value,
                maximum_translational_condition_number=self.maximum_translational_condition_number,
            )
            eff_rank = min(int(rep.marginal_pose_rank), int(fallback["marginal_pose_rank"]))
            eff_admitted = bool(rep.admitted and fallback["admitted"] and eff_rank >= 6)
            return {
                "admitted": eff_admitted,
                "marginal_pose_rank": eff_rank,
                "translational_min_singular_value": float(
                    min(rep.translational_min_singular_value, fallback["translational_min_singular_value"])
                ),
                "translational_condition_number": float(
                    max(rep.translational_condition_number, fallback["translational_condition_number"])
                ),
                "reason": str(rep.reason) if not rep.admitted else str(fallback["reason"]),
            }
        return _default_schur_gate(
            A_x,
            required_pose_rank=6,
            minimum_translational_singular_value=self.minimum_translational_singular_value,
            maximum_translational_condition_number=self.maximum_translational_condition_number,
        )

    def align_frame(
        self,
        view: CalibratedViewAdapter,
        *,
        pose_source: str = "calibrated_known",
        dynamic_entities: Mapping[str, ObjectState3D] | None = None,
        update_reference_on_success: bool = True,
    ) -> VOFrameAlignment:
        """Align a calibrated or noisy/unknown-pose RGB-D frame with strict Schur observability gating."""
        t0 = time.perf_counter()
        if pose_source not in VO_POSE_SOURCES:
            raise ValueError(f"Invalid pose_source {pose_source!r}; expected one of {sorted(VO_POSE_SOURCES)}")

        T_prior = np.asarray(view.world_from_camera_4x4, dtype=np.float64).reshape(4, 4)

        # 1. Fast path: known calibrated extrinsics -> zero VO overhead!
        if pose_source == "calibrated_known":
            if update_reference_on_success:
                self.register_static_reference(view, T_prior, dynamic_entities=dynamic_entities)
            return VOFrameAlignment(
                camera_id=view.camera_id,
                method="known_extrinsics",
                world_from_camera_4x4=_se3_to_tuple(T_prior),
                correction_delta_m=0.0,
                correction_delta_deg=0.0,
                inlier_count=0,
                residual_rmse_m=0.0,
                observability_status="sufficient",
                observability_rank=6,
                drift_bound_m=0.0,
                reason="calibrated_known_extrinsics",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 2. Must have an existing committed static reference map to align against
        if self._map_tree is None or len(self._map_pts_w) < 20:
            return VOFrameAlignment(
                camera_id=view.camera_id,
                method="abstained",
                world_from_camera_4x4=None,
                correction_delta_m=None,
                correction_delta_deg=None,
                inlier_count=0,
                residual_rmse_m=None,
                observability_status="unknown",
                observability_rank=0,
                drift_bound_m=None,
                reason="no_committed_static_reference_map",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        dyn = self._build_dynamic_mask(view, T_prior if pose_source == "noisy_odometry" else None, dynamic_entities)

        # 3. Stage A: SIFT mutual matching + 3D RANSAC Kabsch
        T_cur = T_prior.copy() if pose_source == "noisy_odometry" else None
        sift_inlier_src: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        sift_inlier_dst: np.ndarray = np.zeros((0, 3), dtype=np.float64)

        if len(self._ref_desc) >= 6:
            kp_c, desc_c = self._extract_sift_3d(view, dynamic_mask=dyn)
            if len(kp_c) >= 6:
                knn_fwd = self._bf.knnMatch(desc_c, self._ref_desc, k=2)
                cand_q: list[int] = []
                cand_r: list[int] = []
                for pair in knn_fwd:
                    if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                        cand_q.append(pair[0].queryIdx)
                        cand_r.append(pair[0].trainIdx)
                if len(cand_q) < 12:
                    cand_q = []
                    cand_r = []
                    for pair in knn_fwd:
                        if len(pair) == 2 and pair[0].distance < 0.82 * pair[1].distance:
                            cand_q.append(pair[0].queryIdx)
                            cand_r.append(pair[0].trainIdx)
                if len(cand_q) >= 6:
                    src_m = kp_c[cand_q]
                    dst_m = self._ref_kp_xyz_w[cand_r]
                    rng = np.random.default_rng(42)
                    n_m = len(src_m)
                    best_inliers = np.zeros((n_m,), dtype=bool)
                    best_cnt = 0
                    inlier_tol = np.maximum(0.025, 0.022 * np.maximum(src_m[:, 2], 0.5))
                    n_iters = min(120, max(25, n_m * 2))
                    early_stop_cnt = max(24, int(0.60 * n_m))
                    for it_r in range(n_iters):
                        pick = rng.choice(n_m, size=3, replace=False)
                        # Skip near-collinear triplets
                        v1 = src_m[pick[1]] - src_m[pick[0]]
                        v2 = src_m[pick[2]] - src_m[pick[0]]
                        if float(np.linalg.norm(np.cross(v1, v2))) < 1e-4:
                            continue
                        T_h = _kabsch_se3(src_m[pick], dst_m[pick])
                        pred = src_m @ T_h[:3, :3].T + T_h[:3, 3][None, :]
                        errs = np.linalg.norm(pred - dst_m, axis=1)
                        in_m = errs <= inlier_tol
                        cnt = int(np.sum(in_m))
                        if cnt > best_cnt:
                            best_cnt = cnt
                            best_inliers = in_m
                            if it_r >= 18 and best_cnt >= early_stop_cnt:
                                break
                    if best_cnt >= 6:
                        sift_inlier_src = src_m[best_inliers]
                        sift_inlier_dst = dst_m[best_inliers]
                        T_cur = _kabsch_se3(sift_inlier_src, sift_inlier_dst)

        if T_cur is None:
            # Unknown pose AND insufficient textured correspondences -> strict abstention!
            return VOFrameAlignment(
                camera_id=view.camera_id,
                method="abstained",
                world_from_camera_4x4=None,
                correction_delta_m=None,
                correction_delta_deg=None,
                inlier_count=int(len(sift_inlier_src)),
                residual_rmse_m=None,
                observability_status="insufficient",
                observability_rank=0,
                drift_bound_m=None,
                reason="insufficient_textured_correspondences_for_unknown_pose",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 4. Stage B: Fast coarse-to-fine point-to-plane ICP refinement against committed static map
        is_hi_res = max(view.height, view.width) > 320
        icp_target_pts = 720.0 if is_hi_res else 480.0
        icp_cap = 640 if is_hi_res else 420
        st_icp = max(2, int(math.ceil(math.sqrt((view.height * view.width) / icp_target_pts))))
        pts_icp_c, nrm_icp_c = _extract_depth_points_and_normals_camera(view, stride=st_icp, dynamic_mask=dyn)
        icp_J_final = np.zeros((0, 6), dtype=np.float64)
        icp_res_final = np.zeros((0,), dtype=np.float64)
        icp_inliers = 0
        med_z = 1.0

        if len(pts_icp_c) >= 12:
            if len(pts_icp_c) > icp_cap:
                idx_sub = np.linspace(0, len(pts_icp_c) - 1, icp_cap, dtype=np.int64)
                pts_icp_c = pts_icp_c[idx_sub]
                nrm_icp_c = nrm_icp_c[idx_sub]
            med_z = float(np.clip(np.median(pts_icp_c[:, 2]), 0.5, 4.0))
            fine_d = max(0.025, min(0.050, 0.015 * med_z))
            if pose_source == "noisy_odometry" and len(sift_inlier_src) < 12:
                icp_schedule = (0.35, 0.24, 0.16, 0.10, 0.065, 0.045, fine_d, fine_d)
            else:
                icp_schedule = (0.090, 0.060, 0.045, 0.035, fine_d, fine_d)

            for max_d in icp_schedule:
                R_w = T_cur[:3, :3]
                t_w = T_cur[:3, 3]
                p_w = pts_icp_c @ R_w.T + t_w[None, :]
                n_w_cur = nrm_icp_c @ R_w.T
                dists, idxs = self._map_tree.query(p_w, k=1, distance_upper_bound=max_d)
                valid_c = np.isfinite(dists) & (idxs < len(self._map_pts_w))
                if int(np.sum(valid_c)) < 8:
                    break
                p_v = p_w[valid_c]
                q_v = self._map_pts_w[idxs[valid_c]]
                n_q = self._map_normals_w[idxs[valid_c]]
                n_p = n_w_cur[valid_c]
                # Normal agreement filter prevents wrong-side wall correspondences
                min_ncos = 0.55 if max_d > 0.12 else 0.70
                n_ok = np.sum(n_p * n_q, axis=1) >= min_ncos
                if int(np.sum(n_ok)) < 8:
                    break
                p_v = p_v[n_ok]
                q_v = q_v[n_ok]
                n_q = n_q[n_ok]
                res = np.sum((p_v - q_v) * n_q, axis=1)  # signed point-to-plane residual
                # Camera-centered SE(3) Jacobian: R' = exp(w) R, t' = t + dt => dp = w x (p_w - t_w) + dt
                p_rel = p_v - t_w[None, :]
                J = np.hstack([np.cross(p_rel, n_q), n_q])

                # Damped Gauss-Newton step ONLY when ICP system has meaningful constraints
                H = J.T @ J + 1e-4 * np.eye(6, dtype=np.float64)
                g = -(J.T @ res)
                # Also softly include SIFT 3D correspondences during joint ICP optimization when present (vectorized)
                if len(sift_inlier_src) >= 6:
                    sp_w = sift_inlier_src @ R_w.T + t_w[None, :]
                    sp_rel = sp_w - t_w[None, :]
                    s_res = sp_w - sift_inlier_dst
                    w_s = 1.5
                    n_s = len(sp_w)
                    Js_all = np.zeros((n_s, 3, 6), dtype=np.float64)
                    Js_all[:, 0, 1] = sp_rel[:, 2]
                    Js_all[:, 0, 2] = -sp_rel[:, 1]
                    Js_all[:, 1, 0] = -sp_rel[:, 2]
                    Js_all[:, 1, 2] = sp_rel[:, 0]
                    Js_all[:, 2, 0] = sp_rel[:, 1]
                    Js_all[:, 2, 1] = -sp_rel[:, 0]
                    Js_all[:, 0, 3] = 1.0
                    Js_all[:, 1, 4] = 1.0
                    Js_all[:, 2, 5] = 1.0
                    Js_2d = Js_all.reshape(3 * n_s, 6) * w_s
                    H += Js_2d.T @ Js_2d
                    g -= Js_2d.T @ (s_res.reshape(-1) * w_s)
                try:
                    dx = np.linalg.solve(H, g)
                except np.linalg.LinAlgError:
                    break
                max_rot_step = 0.45 if max_d > 0.12 else 0.35
                max_trans_step = 0.40 if max_d > 0.12 else 0.20
                if float(np.linalg.norm(dx[:3])) > max_rot_step or float(np.linalg.norm(dx[3:])) > max_trans_step:
                    break
                T_cur = T_cur.copy()
                T_cur[:3, :3] = _exp_se3(dx)[:3, :3] @ T_cur[:3, :3]
                T_cur[:3, 3] = T_cur[:3, 3] + dx[3:6]
                if float(np.linalg.norm(dx[:3])) < 1e-4 and float(np.linalg.norm(dx[3:])) < 1e-4:
                    break

        # 5. Stage C: Re-evaluate final-pose correspondences, assemble whitened 6-column A_x & enforce SCHUR RANK GATE!
        jac_blocks: list[np.ndarray] = []
        res_blocks: list[np.ndarray] = []
        R_f = T_cur[:3, :3]
        t_f = T_cur[:3, 3]
        admitted_sift_inliers = 0

        if len(sift_inlier_src) >= 6:
            sp_w = sift_inlier_src @ R_f.T + t_f[None, :]
            s_err = np.linalg.norm(sp_w - sift_inlier_dst, axis=1)
            s_tol = np.maximum(0.030, 0.025 * np.maximum(sift_inlier_src[:, 2], 0.5))
            s_in = s_err <= s_tol
            if int(np.sum(s_in)) >= 6:
                sp_in = sp_w[s_in]
                sp_rel_c = sp_in - t_f[None, :]
                admitted_sift_inliers = int(len(sp_in))
                inv_sigma_sift = 1.0 / 0.008
                Js_c = np.zeros((admitted_sift_inliers, 3, 6), dtype=np.float64)
                Js_c[:, 0, 1] = sp_rel_c[:, 2]
                Js_c[:, 0, 2] = -sp_rel_c[:, 1]
                Js_c[:, 1, 0] = -sp_rel_c[:, 2]
                Js_c[:, 1, 2] = sp_rel_c[:, 0]
                Js_c[:, 2, 0] = sp_rel_c[:, 1]
                Js_c[:, 2, 1] = -sp_rel_c[:, 0]
                Js_c[:, 0, 3] = 1.0
                Js_c[:, 1, 4] = 1.0
                Js_c[:, 2, 5] = 1.0
                J_sift = Js_c.reshape(3 * admitted_sift_inliers, 6) * inv_sigma_sift
                jac_blocks.append(J_sift)
                res_blocks.append(s_err[s_in])

        # Re-evaluate fine-scale ICP correspondences at final pose (R_f, t_f)
        if len(pts_icp_c) >= 12:
            fine_d_f = max(0.025, min(0.050, 0.015 * med_z))
            p_w_f = pts_icp_c @ R_f.T + t_f[None, :]
            n_w_f = nrm_icp_c @ R_f.T
            dists_f, idxs_f = self._map_tree.query(p_w_f, k=1, distance_upper_bound=fine_d_f)
            valid_f = np.isfinite(dists_f) & (idxs_f < len(self._map_pts_w))
            if int(np.sum(valid_f)) >= 8:
                p_vf = p_w_f[valid_f]
                q_vf = self._map_pts_w[idxs_f[valid_f]]
                n_qf = self._map_normals_w[idxs_f[valid_f]]
                n_pf = n_w_f[valid_f]
                n_ok_f = np.sum(n_pf * n_qf, axis=1) >= 0.70
                if int(np.sum(n_ok_f)) >= 8:
                    p_vf = p_vf[n_ok_f]
                    q_vf = q_vf[n_ok_f]
                    n_qf = n_qf[n_ok_f]
                    icp_res_final = np.sum((p_vf - q_vf) * n_qf, axis=1)
                    icp_J_final = np.hstack([np.cross(p_vf - t_f[None, :], n_qf), n_qf])
                    icp_inliers = int(len(icp_res_final))

        if len(icp_J_final) >= 8:
            sigma_icp = 0.005
            jac_blocks.append(icp_J_final / sigma_icp)
            res_blocks.append(np.abs(icp_res_final))

        total_inliers = admitted_sift_inliers + icp_inliers
        if not jac_blocks or total_inliers < self.min_inliers:
            return VOFrameAlignment(
                camera_id=view.camera_id,
                method="abstained",
                world_from_camera_4x4=None,
                correction_delta_m=None,
                correction_delta_deg=None,
                inlier_count=total_inliers,
                residual_rmse_m=None,
                observability_status="insufficient",
                observability_rank=0,
                drift_bound_m=None,
                reason="insufficient_vo_inliers",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        A_x = np.vstack(jac_blocks)
        all_res = np.concatenate(res_blocks)
        rmse_m = float(np.sqrt(np.mean(all_res ** 2)))
        gate = self._run_schur_gate(A_x)
        eff_max_rmse = max(self.max_residual_rmse_m, min(0.045, 0.014 * med_z))

        if not gate["admitted"] or rmse_m > eff_max_rmse:
            return VOFrameAlignment(
                camera_id=view.camera_id,
                method="abstained",
                world_from_camera_4x4=None,
                correction_delta_m=None,
                correction_delta_deg=None,
                inlier_count=total_inliers,
                residual_rmse_m=rmse_m,
                observability_status="insufficient",
                observability_rank=int(gate["marginal_pose_rank"]),
                drift_bound_m=None,
                reason=gate["reason"] if not gate["admitted"] else f"vo_residual_rmse_exceeded:{rmse_m:.4f}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                metrics={
                    "sift_inliers": int(admitted_sift_inliers),
                    "icp_inliers": int(icp_inliers),
                    "translational_min_sv": round(float(gate["translational_min_singular_value"]), 5),
                    "translational_cond": round(float(gate["translational_condition_number"]), 3)
                    if math.isfinite(float(gate["translational_condition_number"]))
                    else None,
                },
            )

        # Admitted by Schur rank-6 gate!
        if update_reference_on_success:
            self.register_static_reference(view, T_cur, dynamic_entities=dynamic_entities)
        d_m, d_deg = _se3_delta(T_prior, T_cur)
        drift_bound = 1.0 / max(float(gate["translational_min_singular_value"]), 1e-6)
        return VOFrameAlignment(
            camera_id=view.camera_id,
            method="rgbd_icp_sift",
            world_from_camera_4x4=_se3_to_tuple(T_cur),
            correction_delta_m=d_m,
            correction_delta_deg=d_deg,
            inlier_count=total_inliers,
            residual_rmse_m=rmse_m,
            observability_status="sufficient",
            observability_rank=int(gate["marginal_pose_rank"]),
            drift_bound_m=drift_bound,
            reason="schur_gated_rgbd_vo_admitted",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metrics={
                "sift_inliers": int(admitted_sift_inliers),
                "icp_inliers": int(icp_inliers),
                "translational_min_sv": round(float(gate["translational_min_singular_value"]), 5),
                "translational_cond": round(float(gate["translational_condition_number"]), 3),
            },
        )
