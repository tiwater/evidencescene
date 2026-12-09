"""Fail-closed calibrated multi-view RGB-only stereo & epipolar triangulation for EvidenceScene.

Supports two calibrated metric depth recovery paths when native ``depth_m`` is absent:
  1. Optional rectified neural stereo adapter (e.g. ``FastFoundationStereoEstimator``) for
     near-parallel stereo camera pairs, gated by ``disparity_to_depth_and_valid_mask``.
  2. General calibrated epipolar plane-sweep ZNCC with parabolic sub-plane refinement and
     strict view-to-view (Left-Right) geometric consistency, working across arbitrary
     calibrated camera poses, focal lengths, and resolutions with zero external weights.

Fail-closed invariants:
  - Pixels outside overlapping FOV, behind either camera, in low-texture areas, lacking full
    unexcluded corroborating patch support in either view (``exclude_mask``), failing
    ZNCC/uniqueness thresholds, failing forward-backward geometric consistency, or sitting on
    sharp occlusion discontinuities ALWAYS emit ``depth_m = 0.0`` and ``valid_mask = False``.
  - Paired views MUST share a non-empty ``sensor_clock_id``, carry explicit non-negative
    ``observation_ns`` within ``max_time_skew_ns``, and have ``pose_source == 'calibrated_known'``.
  - Existing valid native depth frames are never overwritten.
"""

from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from evidencescene.perception.fast_foundation_stereo import disparity_to_depth_and_valid_mask
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

DEFAULT_MAX_TIME_SKEW_NS: int = 20_000_000  # 20 ms (< 1 frame at 30 Hz)


def _normalize_se3(mat: Any) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected finite (4, 4) SE(3) matrix, got shape {arr.shape}")
    return arr


@dataclass(frozen=True)
class MultiViewStereoFrameResult:
    """Metric stereo depth + explicit fail-closed validity mask for one calibrated camera."""

    camera_id: str
    depth_m: np.ndarray  # float32 (H, W), 0.0 where valid_mask is False
    valid_mask: np.ndarray  # bool (H, W)
    confidence: np.ndarray  # float32 (H, W) in [0, 1]
    partner_camera_ids: tuple[str, ...]
    valid_fraction: float
    method: str
    latency_ms: float


def _has_valid_native_depth(frame: CalibratedRGBDFrame) -> bool:
    depth = np.asarray(frame.depth_m, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        return False
    min_d = max(1e-4, float(getattr(frame, "min_depth_m", 0.03)))
    max_d = max(min_d, float(getattr(frame, "max_depth_m", 4.0)))
    valid = np.isfinite(depth) & (depth >= min_d) & (depth <= max_d)
    vm = getattr(frame, "valid_mask", None)
    if vm is not None:
        valid &= np.asarray(vm, dtype=np.bool_)
    em = getattr(frame, "exclude_mask", None)
    if em is not None:
        valid &= ~np.asarray(em, dtype=np.bool_)
    return bool(np.any(valid))


def _allowed_support_mask(frame: CalibratedRGBDFrame, shape_hw: tuple[int, int]) -> np.ndarray:
    """Return float32 (H, W) with 1.0 on unexcluded RGB support pixels and 0.0 on excluded pixels."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    em = getattr(frame, "exclude_mask", None)
    if em is None:
        return np.ones((h, w), dtype=np.float32)
    excl = np.asarray(em, dtype=np.bool_)
    if excl.shape != (h, w):
        raise ValueError(f"exclude_mask shape {excl.shape} mismatches RGB shape {(h, w)}")
    return np.ascontiguousarray((~excl).astype(np.float32))


def _downsample_allowed_mask(allowed: np.ndarray, nw: int, nh: int) -> np.ndarray:
    """Conservatively downscale an allowed-pixel mask: any excluded pixel in a bin excludes the bin."""
    excluded_f = (allowed < 0.5).astype(np.float32)
    excl_ds = cv2.resize(excluded_f, (int(nw), int(nh)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray((excl_ds <= 1e-6).astype(np.float32))


def _full_patch_support(allowed: np.ndarray, patch_size: int) -> np.ndarray:
    """Boolean (H, W) where the entire patch_size x patch_size window is in-bounds and unexcluded."""
    p_sz = max(1, int(patch_size) | 1)
    if p_sz == 1:
        return allowed > 0.5
    support = cv2.boxFilter(
        allowed,
        ddepth=cv2.CV_32F,
        ksize=(p_sz, p_sz),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )
    return (allowed > 0.5) & (support > 0.999)


def _frame_pose_calibrated(frame: CalibratedRGBDFrame) -> bool:
    return str(getattr(frame, "pose_source", "calibrated_known") or "").strip().lower() == "calibrated_known"


def _frames_temporally_compatible(
    frame_a: CalibratedRGBDFrame,
    frame_b: CalibratedRGBDFrame,
    *,
    max_time_skew_ns: int = DEFAULT_MAX_TIME_SKEW_NS,
) -> bool:
    """Fail-closed exposure timing and sensor clock compatibility check for stereo triangulation."""
    if isinstance(max_time_skew_ns, bool) or int(max_time_skew_ns) < 0:
        raise ValueError(f"max_time_skew_ns must be a non-negative integer, got {max_time_skew_ns!r}")
    clk_a = str(getattr(frame_a, "sensor_clock_id", "") or "").strip()
    clk_b = str(getattr(frame_b, "sensor_clock_id", "") or "").strip()
    if not clk_a or not clk_b or clk_a != clk_b:
        return False
    obs_a = getattr(frame_a, "observation_ns", None)
    obs_b = getattr(frame_b, "observation_ns", None)
    if obs_a is None or obs_b is None or isinstance(obs_a, bool) or isinstance(obs_b, bool):
        return False
    try:
        ts_a = int(obs_a)
        ts_b = int(obs_b)
    except (TypeError, ValueError):
        return False
    if ts_a < 0 or ts_b < 0:
        return False
    return abs(ts_a - ts_b) <= int(max_time_skew_ns)


def _camera_to_opencv_world_from_cam(frame: CalibratedRGBDFrame) -> np.ndarray:
    T = _normalize_se3(frame.world_from_camera_4x4)
    conv = str(getattr(frame, "camera_convention", "opencv") or "opencv").strip().lower()
    if conv in ("opengl", "mujoco", "blender", "usd"):
        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        return T @ flip
    return T


def _box_mean(img: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.boxFilter(img, ddepth=cv2.CV_32F, ksize=(ksize, ksize), normalize=True, borderType=cv2.BORDER_REPLICATE)


def _scale_intrinsics(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K_s = np.array(K, dtype=np.float64, copy=True)
    K_s[0, 0] *= sx
    K_s[0, 2] *= sx
    K_s[1, 1] *= sy
    K_s[1, 2] *= sy
    return K_s


def _sweep_pair_one_way(
    rgb_a: np.ndarray,
    K_a: np.ndarray,
    allowed_a: np.ndarray,
    rgb_b: np.ndarray,
    K_b: np.ndarray,
    allowed_b: np.ndarray,
    R_ba: np.ndarray,
    t_ba: np.ndarray,
    *,
    inv_depths: np.ndarray,
    patch_size: int,
    min_depth_m: float,
    max_depth_m: float,
    min_texture_std: float,
    min_zncc: float,
    min_uniqueness_margin: float,
    max_mean_rgb_diff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrated fronto-parallel plane-sweep ZNCC from camera A into camera B with patch-support gating."""
    h_a, w_a = rgb_a.shape[:2]
    n_planes = int(inv_depths.shape[0])

    support_a_ok = _full_patch_support(allowed_a, patch_size)
    if not np.any(support_a_ok) or not np.any(allowed_b > 0.5):
        return (
            np.zeros((h_a, w_a), dtype=np.float32),
            np.zeros((h_a, w_a), dtype=np.bool_),
            np.zeros((h_a, w_a), dtype=np.float32),
        )

    ia = rgb_a.astype(np.float32, copy=False)
    ib = rgb_b.astype(np.float32, copy=False)
    mu_a = _box_mean(ia, patch_size)
    var_a_ch = np.maximum(_box_mean(ia * ia, patch_size) - mu_a * mu_a, 0.0)
    var_a_sum = np.sum(var_a_ch, axis=2)
    tex_a_ok = support_a_ok & (var_a_sum >= float(3.0 * (min_texture_std**2)))
    if not np.any(tex_a_ok):
        return (
            np.zeros((h_a, w_a), dtype=np.float32),
            np.zeros((h_a, w_a), dtype=np.bool_),
            np.zeros((h_a, w_a), dtype=np.float32),
        )

    K_a_inv = np.linalg.inv(K_a)
    u_grid = np.broadcast_to(np.arange(w_a, dtype=np.float32)[None, :], (h_a, w_a))
    v_grid = np.broadcast_to(np.arange(h_a, dtype=np.float32)[:, None], (h_a, w_a))

    scores = np.full((n_planes, h_a, w_a), -2.0, dtype=np.float32)
    e3 = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    t_col = t_ba.reshape(3, 1)
    min_var_b = float(3.0 * (min_texture_std**2))
    max_z_b = float(max_depth_m) * 1.75
    eps = 1e-6

    for k in range(n_planes):
        rho = float(inv_depths[k])
        z_k = 1.0 / rho
        M_k = R_ba + rho * (t_col @ e3)
        H_raw = M_k @ K_a_inv
        H_ba = (K_b @ H_raw).astype(np.float64)

        z_b_map = float(z_k) * (
            np.float32(H_raw[2, 0]) * u_grid + np.float32(H_raw[2, 1]) * v_grid + np.float32(H_raw[2, 2])
        )
        cheirality_ok = (z_b_map >= float(min_depth_m)) & (z_b_map <= max_z_b)
        if not np.any(cheirality_ok):
            continue

        # Warp partner allowed-support mask with INTER_LINEAR matching warped_b so every bilinear tap
        # and every pixel inside the patch_size x patch_size ZNCC window is in-bounds and unexcluded.
        inside_w_lin = cv2.warpPerspective(
            allowed_b,
            H_ba,
            (w_a, h_a),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        inside_w = (inside_w_lin > 0.999).astype(np.float32)
        inside_patch = cv2.boxFilter(
            inside_w, ddepth=cv2.CV_32F, ksize=(patch_size, patch_size), normalize=True, borderType=cv2.BORDER_CONSTANT
        )
        fov_ok = (inside_patch > 0.999) & cheirality_ok & tex_a_ok
        if not np.any(fov_ok):
            continue

        warped_b = cv2.warpPerspective(
            ib,
            H_ba,
            (w_a, h_a),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0),
        )
        mu_b = _box_mean(warped_b, patch_size)
        var_b_ch = np.maximum(_box_mean(warped_b * warped_b, patch_size) - mu_b * mu_b, 0.0)
        var_b_sum = np.sum(var_b_ch, axis=2)

        cov_ab = np.sum(_box_mean(ia * warped_b, patch_size) - mu_a * mu_b, axis=2)
        denom = np.sqrt(np.maximum(var_a_sum * var_b_sum, 0.0)) + eps
        zncc = cov_ab / denom

        color_diff = np.mean(np.abs(mu_a - mu_b), axis=2)
        valid_k = fov_ok & (var_b_sum >= min_var_b) & (color_diff <= float(max_mean_rgb_diff))
        scores[k] = np.where(valid_k, zncc, -2.0)

    best_idx = np.argmax(scores, axis=0)
    ys, xs = np.indices((h_a, w_a))
    best_score = scores[best_idx, ys, xs]

    # Sub-plane parabolic interpolation in inverse-depth space
    best_rho = inv_depths[best_idx].astype(np.float32)
    interior = (best_idx > 0) & (best_idx < (n_planes - 1)) & (best_score >= float(min_zncc))
    if np.any(interior):
        idx_m = np.clip(best_idx - 1, 0, n_planes - 1)
        idx_p = np.clip(best_idx + 1, 0, n_planes - 1)
        s_m = scores[idx_m, ys, xs]
        s_0 = best_score
        s_p = scores[idx_p, ys, xs]
        can_interp = interior & (s_m > -1.5) & (s_p > -1.5)
        denom_p = s_m - 2.0 * s_0 + s_p
        safe_denom = np.where(np.abs(denom_p) > 1e-6, denom_p, -1.0)
        delta = np.clip(0.5 * (s_m - s_p) / safe_denom, -0.5, 0.5)
        step_rho = float(inv_depths[1] - inv_depths[0]) if n_planes > 1 else 0.0
        best_rho = np.where(can_interp & (denom_p < -1e-6), best_rho + delta * step_rho, best_rho)

    # Uniqueness gate: reject ambiguous periodic matches with a competing distant peak
    if min_uniqueness_margin > 0.0 and n_planes >= 7:
        k_axis = np.arange(n_planes, dtype=np.int32)[:, None, None]
        distant = np.abs(k_axis - best_idx[None, :, :]) >= 3
        distant_scores = np.where(distant, scores, -2.0)
        second_peak = np.max(distant_scores, axis=0)
        unique_ok = (best_score - second_peak) >= float(min_uniqueness_margin)
    else:
        unique_ok = np.ones((h_a, w_a), dtype=np.bool_)

    valid = support_a_ok & (best_score >= float(min_zncc)) & unique_ok & (best_rho > 1e-5)
    depth_a = np.where(valid, 1.0 / np.maximum(best_rho, 1e-5), 0.0).astype(np.float32)
    valid &= (depth_a >= float(min_depth_m)) & (depth_a <= float(max_depth_m))
    depth_a = np.where(valid, depth_a, 0.0).astype(np.float32)
    conf = np.where(valid, np.clip(best_score, 0.0, 1.0), 0.0).astype(np.float32)
    return depth_a, valid, conf


def _lr_consistent_filter(
    depth_a: np.ndarray,
    valid_a: np.ndarray,
    K_a: np.ndarray,
    depth_b: np.ndarray,
    valid_b: np.ndarray,
    K_b: np.ndarray,
    R_ba: np.ndarray,
    t_ba: np.ndarray,
    *,
    allowed_b: np.ndarray | None = None,
    min_depth_m: float,
    lr_abs_tol_m: float,
    lr_rel_tol: float,
    lr_max_reproj_px: float,
    max_depth_grad_rel: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fail-closed forward-backward geometric consistency check between calibrated view A and view B."""
    h_a, w_a = depth_a.shape
    h_b, w_b = depth_b.shape
    out_valid = np.zeros((h_a, w_a), dtype=np.bool_)
    vs, us = np.nonzero(valid_a)
    if vs.size == 0:
        return np.zeros_like(depth_a, dtype=np.float32), out_valid

    zs = depth_a[vs, us].astype(np.float64)
    fx_a, fy_a, cx_a, cy_a = float(K_a[0, 0]), float(K_a[1, 1]), float(K_a[0, 2]), float(K_a[1, 2])
    fx_b, fy_b, cx_b, cy_b = float(K_b[0, 0]), float(K_b[1, 1]), float(K_b[0, 2]), float(K_b[1, 2])

    xa = (us.astype(np.float64) - cx_a) * zs / fx_a
    ya = (vs.astype(np.float64) - cy_a) * zs / fy_a
    pa = np.column_stack((xa, ya, zs))
    pb = pa @ R_ba.T + t_ba.reshape(1, 3)

    in_front_b = pb[:, 2] >= float(min_depth_m)
    ub = np.where(in_front_b, pb[:, 0] * fx_b / np.maximum(pb[:, 2], 1e-6) + cx_b, -1.0)
    vb = np.where(in_front_b, pb[:, 1] * fy_b / np.maximum(pb[:, 2], 1e-6) + cy_b, -1.0)
    iu_b = np.rint(ub).astype(np.int32)
    iv_b = np.rint(vb).astype(np.int32)
    in_bounds = in_front_b & (iu_b >= 0) & (iu_b < w_b) & (iv_b >= 0) & (iv_b < h_b)

    keep = np.zeros(vs.size, dtype=np.bool_)
    if np.any(in_bounds):
        idx = np.nonzero(in_bounds)[0]
        vb_ok = valid_b[iv_b[idx], iu_b[idx]]
        if allowed_b is not None:
            vb_ok = vb_ok & (allowed_b[iv_b[idx], iu_b[idx]] > 0.5)
        zb_meas = depth_b[iv_b[idx], iu_b[idx]].astype(np.float64)
        zb_exp = pb[idx, 2]
        tol = np.maximum(float(lr_abs_tol_m), float(lr_rel_tol) * zb_exp)
        depth_ok = vb_ok & (np.abs(zb_meas - zb_exp) <= tol)

        # Back-project camera-B measured point into camera A and check pixel reprojection error
        xb_m = (ub[idx] - cx_b) * zb_meas / fx_b
        yb_m = (vb[idx] - cy_b) * zb_meas / fy_b
        pb_m = np.column_stack((xb_m, yb_m, zb_meas))
        pa_back = (pb_m - t_ba.reshape(1, 3)) @ R_ba
        in_front_a = pa_back[:, 2] >= float(min_depth_m)
        ua_back = np.where(in_front_a, pa_back[:, 0] * fx_a / np.maximum(pa_back[:, 2], 1e-6) + cx_a, -1e6)
        va_back = np.where(in_front_a, pa_back[:, 1] * fy_a / np.maximum(pa_back[:, 2], 1e-6) + cy_a, -1e6)
        reproj_err = np.hypot(ua_back - us[idx], va_back - vs[idx])
        keep[idx] = depth_ok & in_front_a & (reproj_err <= float(lr_max_reproj_px))

    out_valid[vs[keep], us[keep]] = True

    if max_depth_grad_rel is not None and float(max_depth_grad_rel) > 0.0 and np.any(out_valid):
        d_clean = np.where(out_valid, depth_a, 0.0)
        v_u8 = out_valid.astype(np.uint8)
        # Only suppress jumps between adjacent valid pixels (preserve genuine object boundaries next to invalid bg)
        gx_l = np.where((v_u8[:, :-1] & v_u8[:, 1:]) > 0, np.abs(d_clean[:, 1:] - d_clean[:, :-1]), 0.0)
        gy_u = np.where((v_u8[:-1, :] & v_u8[1:, :]) > 0, np.abs(d_clean[1:, :] - d_clean[:-1, :]), 0.0)
        max_jump = np.zeros_like(d_clean)
        max_jump[:, 1:] = np.maximum(max_jump[:, 1:], gx_l)
        max_jump[:, :-1] = np.maximum(max_jump[:, :-1], gx_l)
        max_jump[1:, :] = np.maximum(max_jump[1:, :], gy_u)
        max_jump[:-1, :] = np.maximum(max_jump[:-1, :], gy_u)
        out_valid &= max_jump <= (float(max_depth_grad_rel) * np.maximum(d_clean, float(min_depth_m)))

    return np.where(out_valid, depth_a, 0.0).astype(np.float32), out_valid


def _try_rectified_neural_stereo(
    frame_a: CalibratedRGBDFrame,
    frame_b: CalibratedRGBDFrame,
    T_a: np.ndarray,
    T_b: np.ndarray,
    stereo_estimator: Any,
    *,
    min_depth_m: float,
    max_depth_m: float,
    patch_size: int = 7,
    max_time_skew_ns: int = DEFAULT_MAX_TIME_SKEW_NS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Use optional FastFoundationStereoEstimator when two views form a near-parallel stereo pair."""
    if frame_a.rgb_u8 is None or frame_b.rgb_u8 is None:
        return None
    rgb_a = np.asarray(frame_a.rgb_u8, dtype=np.uint8)
    rgb_b = np.asarray(frame_b.rgb_u8, dtype=np.uint8)
    if rgb_a.shape != rgb_b.shape or rgb_a.ndim != 3:
        return None
    h, w = rgb_a.shape[:2]
    K_a = np.asarray(frame_a.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
    K_b = np.asarray(frame_b.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
    T_ba = np.linalg.inv(T_b) @ T_a
    R_ba = T_ba[:3, :3]
    t_ba = T_ba[:3, 3]
    baseline_m = float(np.linalg.norm(t_ba))
    if baseline_m < 0.01:
        return None
    cos_ang = float(np.clip(np.dot(T_a[:3, 2], T_b[:3, 2]), -1.0, 1.0))
    if math.degrees(math.acos(cos_ang)) > 15.0:
        return None
    # Rectify (A as left, B as right; require baseline predominantly along -X in B frame)
    if t_ba[0] > 0.0:
        return None
    if not (
        _frame_pose_calibrated(frame_a)
        and _frame_pose_calibrated(frame_b)
        and _frames_temporally_compatible(frame_a, frame_b, max_time_skew_ns=max_time_skew_ns)
    ):
        return (
            np.zeros((h, w), dtype=np.float32),
            np.zeros((h, w), dtype=np.bool_),
            np.zeros((h, w), dtype=np.float32),
        )
    try:
        R1, R2, P1, P2, _Q, _roi1, _roi2 = cv2.stereoRectify(
            K_a,
            None,
            K_b,
            None,
            (w, h),
            np.ascontiguousarray(R_ba, dtype=np.float64),
            np.ascontiguousarray(t_ba, dtype=np.float64).reshape(3, 1),
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0.0,
        )
        fx_rect = float(P1[0, 0])
        tx_rect = -float(P2[0, 3]) / max(fx_rect, 1e-6)
        if not (math.isfinite(fx_rect) and fx_rect > 0.0 and math.isfinite(tx_rect) and tx_rect > 0.005):
            return None
        map_ax, map_ay = cv2.initUndistortRectifyMap(K_a, None, R1, P1, (w, h), cv2.CV_32FC1)
        map_bx, map_by = cv2.initUndistortRectifyMap(K_b, None, R2, P2, (w, h), cv2.CV_32FC1)

        allowed_a = _allowed_support_mask(frame_a, (h, w))
        allowed_b = _allowed_support_mask(frame_b, (h, w))
        rect_allowed_a = (
            cv2.remap(
                allowed_a,
                map_ax,
                map_ay,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            > 0.999
        ).astype(np.float32)
        rect_allowed_b = (
            cv2.remap(
                allowed_b,
                map_bx,
                map_by,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            > 0.999
        ).astype(np.float32)
        p_sz = max(3, int(patch_size) | 1)
        rect_patch_a_ok = _full_patch_support(rect_allowed_a, p_sz)
        rect_patch_b_ok = _full_patch_support(rect_allowed_b, p_sz)
        if not np.any(rect_patch_a_ok) or not np.any(rect_patch_b_ok):
            return (
                np.zeros((h, w), dtype=np.float32),
                np.zeros((h, w), dtype=np.bool_),
                np.zeros((h, w), dtype=np.float32),
            )

        rect_a = cv2.remap(rgb_a, map_ax, map_ay, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rect_b = cv2.remap(rgb_b, map_bx, map_by, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rect_a_in = np.where(rect_allowed_a[:, :, None] > 0.5, rect_a, 0).astype(np.uint8)
        rect_b_in = np.where(rect_allowed_b[:, :, None] > 0.5, rect_b, 0).astype(np.uint8)
        st = stereo_estimator.estimate_depth(
            rect_a_in,
            rect_b_in,
            fx_px=fx_rect,
            baseline_m=tx_rect,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
        )
        st_valid = np.asarray(st.valid_mask, dtype=np.bool_)
        st_depth = np.asarray(st.depth_m, dtype=np.float32)
        st_disp = getattr(st, "disparity_px", None)
        if st_disp is not None and np.asarray(st_disp).shape == (h, w):
            disp_rect = np.asarray(st_disp, dtype=np.float64)
        else:
            disp_rect = np.where(
                st_valid & (st_depth > 1e-6),
                (fx_rect * tx_rect) / np.maximum(st_depth.astype(np.float64), 1e-6),
                -1.0,
            )
        u_rect = np.broadcast_to(np.arange(w, dtype=np.float64)[None, :], (h, w))
        v_rect = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
        u_r = u_rect - disp_rect
        u_r_lo = np.floor(u_r).astype(np.int32)
        u_r_hi = np.ceil(u_r).astype(np.int32)
        partner_in_bounds = np.isfinite(disp_rect) & (disp_rect > 0.0) & (u_r_lo >= 0) & (u_r_hi < w)
        partner_patch_ok = (
            partner_in_bounds
            & rect_patch_b_ok[v_rect, np.clip(u_r_lo, 0, w - 1)]
            & rect_patch_b_ok[v_rect, np.clip(u_r_hi, 0, w - 1)]
        )
        st_valid_gated = st_valid & rect_patch_a_ok & partner_patch_ok
        if not np.any(st_valid_gated):
            return (
                np.zeros((h, w), dtype=np.float32),
                np.zeros((h, w), dtype=np.bool_),
                np.zeros((h, w), dtype=np.float32),
            )

        # Unwarp rectified depth back to original camera A frame via exact ray mapping
        P1_K = P1[:3, :3]
        K_a_inv = np.linalg.inv(K_a)
        u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        rays_a = (K_a_inv @ np.stack([u_grid, v_grid, np.ones_like(u_grid)], axis=0).reshape(3, -1))
        rays_rect = R1 @ rays_a
        proj_rect = P1_K @ rays_rect
        denom = np.where(np.abs(proj_rect[2]) > 1e-6, proj_rect[2], 1.0)
        ur = (proj_rect[0] / denom).reshape(h, w).astype(np.float32)
        vr = (proj_rect[1] / denom).reshape(h, w).astype(np.float32)
        depth_rect_unwarped = cv2.remap(
            st_depth, ur, vr, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        valid_unwarped = (
            cv2.remap(
                st_valid_gated.astype(np.uint8), ur, vr, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )
            > 0
        )
        in_rect_bounds = (ur >= 0.0) & (ur <= float(w - 1)) & (vr >= 0.0) & (vr <= float(h - 1))
        orig_patch_a_ok = _full_patch_support(allowed_a, p_sz)
        # Convert rectified Z_rect to original camera-A Z_a: p_a = R1^T * (Z_rect * (rays_rect / rays_rect_z))
        z_scale = (1.0 / np.maximum(rays_rect[2], 1e-6)).reshape(h, w).astype(np.float32)
        depth_a = np.where(valid_unwarped, depth_rect_unwarped * z_scale, 0.0).astype(np.float32)
        valid_a = (
            valid_unwarped
            & in_rect_bounds
            & orig_patch_a_ok
            & np.isfinite(depth_a)
            & (depth_a >= min_depth_m)
            & (depth_a <= max_depth_m)
        )
        depth_a = np.where(valid_a, depth_a, 0.0).astype(np.float32)
        conf_a = np.where(valid_a, 0.95, 0.0).astype(np.float32)
        return depth_a, valid_a, conf_a
    except Exception:
        return None


def estimate_multiview_stereo_depth(
    frames: Sequence[CalibratedRGBDFrame],
    *,
    stereo_estimator: Any | None = None,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
    min_baseline_m: float = 0.015,
    max_optical_angle_deg: float = 100.0,
    patch_size: int = 7,
    min_texture_std: float = 3.0,
    min_zncc: float = 0.72,
    min_uniqueness_margin: float = 0.05,
    max_mean_rgb_diff: float = 55.0,
    lr_abs_tol_m: float = 0.015,
    lr_rel_tol: float = 0.035,
    lr_max_reproj_px: float = 1.75,
    max_depth_grad_rel: float | None = 0.08,
    max_sweep_dim: int = 320,
    num_depth_planes: int | None = None,
    max_time_skew_ns: int = DEFAULT_MAX_TIME_SKEW_NS,
) -> dict[str, MultiViewStereoFrameResult]:
    """Estimate fail-closed metric ``depth_m`` and ``valid_mask`` across calibrated RGB-only views.

    Only frames lacking valid native depth are estimated; any partner camera in ``frames``
    with valid calibrated RGB, unexcluded patch support, compatible exposure timing/clock,
    and non-degenerate baseline can serve as a stereo partner.
    """
    if isinstance(max_time_skew_ns, bool) or int(max_time_skew_ns) < 0:
        raise ValueError(f"max_time_skew_ns must be a non-negative integer, got {max_time_skew_ns!r}")
    if len(frames) < 2:
        return {}

    rect_frames = [fr.rectified() if hasattr(fr, "rectified") else fr for fr in frames]
    t_list = [_camera_to_opencv_world_from_cam(fr) for fr in rect_frames]
    k_list = [np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3) for fr in rect_frames]
    rgb_list: list[np.ndarray | None] = [
        None if fr.rgb_u8 is None else np.asarray(fr.rgb_u8, dtype=np.uint8) for fr in rect_frames
    ]
    has_rgb = [rgb is not None and rgb.ndim == 3 and rgb.shape[2] == 3 for rgb in rgb_list]
    allowed_list: list[np.ndarray | None] = [
        _allowed_support_mask(fr, rgb.shape[:2]) if (rgb is not None and has_rgb[idx]) else None
        for idx, (fr, rgb) in enumerate(zip(rect_frames, rgb_list))
    ]
    needs_depth = [has_rgb[idx] and (not _has_valid_native_depth(fr)) for idx, fr in enumerate(rect_frames)]
    if not any(needs_depth):
        return {}

    # Prepare optional working-resolution copies for fast plane sweep (conservative mask downsampling)
    work_rgb: list[np.ndarray | None] = []
    work_k: list[np.ndarray] = []
    work_allowed: list[np.ndarray | None] = []
    for idx, (rgb, K, allowed) in enumerate(zip(rgb_list, k_list, allowed_list)):
        if rgb is None or allowed is None or not has_rgb[idx]:
            work_rgb.append(None)
            work_k.append(K)
            work_allowed.append(None)
            continue
        h, w = rgb.shape[:2]
        m_dim = max(h, w)
        if max_sweep_dim > 0 and m_dim > max_sweep_dim:
            sc = float(max_sweep_dim) / float(m_dim)
            nw, nh = max(16, int(round(w * sc))), max(16, int(round(h * sc)))
            work_rgb.append(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA))
            work_allowed.append(_downsample_allowed_mask(allowed, nw, nh))
            sx, sy = float(nw) / float(w), float(nh) / float(h)
            work_k.append(_scale_intrinsics(K, sx, sy))
        else:
            work_rgb.append(rgb)
            work_k.append(K)
            work_allowed.append(allowed)

    # Pairwise stereo cache so symmetric A<->B sweeps are computed at most once
    best_depth: dict[int, np.ndarray] = {}
    best_conf: dict[int, np.ndarray] = {}
    best_valid: dict[int, np.ndarray] = {}
    partners_by_idx: dict[int, list[str]] = {i: [] for i in range(len(rect_frames))}
    method_by_idx: dict[int, str] = {}
    t_start = time.perf_counter()

    def _accumulate(idx: int, d_full: np.ndarray, v_full: np.ndarray, c_full: np.ndarray, partner_cid: str, method: str) -> None:
        if not np.any(v_full):
            return
        if idx not in best_depth:
            best_depth[idx] = d_full.copy()
            best_valid[idx] = v_full.copy()
            best_conf[idx] = c_full.copy()
            method_by_idx[idx] = method
        else:
            better = v_full & ((~best_valid[idx]) | (c_full > best_conf[idx]))
            best_depth[idx] = np.where(better, d_full, best_depth[idx])
            best_valid[idx] = best_valid[idx] | v_full
            best_conf[idx] = np.where(better, c_full, best_conf[idx])
        if partner_cid not in partners_by_idx[idx]:
            partners_by_idx[idx].append(partner_cid)

    p_sz = max(3, int(patch_size) | 1)
    n = len(rect_frames)
    for i in range(n):
        for j in range(i + 1, n):
            if not (needs_depth[i] or needs_depth[j]):
                continue
            if not (has_rgb[i] and has_rgb[j]):
                continue
            if not (_frame_pose_calibrated(rect_frames[i]) and _frame_pose_calibrated(rect_frames[j])):
                continue
            if not _frames_temporally_compatible(rect_frames[i], rect_frames[j], max_time_skew_ns=max_time_skew_ns):
                continue
            T_i, T_j = t_list[i], t_list[j]
            T_ji = np.linalg.inv(T_j) @ T_i
            R_ji = T_ji[:3, :3]
            t_ji = T_ji[:3, 3]
            baseline_m = float(np.linalg.norm(t_ji))
            if baseline_m < float(min_baseline_m):
                continue
            cos_ang = float(np.clip(np.dot(T_i[:3, 2], T_j[:3, 2]), -1.0, 1.0))
            if math.degrees(math.acos(cos_ang)) > float(max_optical_angle_deg):
                continue

            lo_d = (
                float(min_depth_m)
                if min_depth_m is not None
                else max(
                    0.10,
                    float(getattr(rect_frames[i], "min_depth_m", 0.10)),
                    float(getattr(rect_frames[j], "min_depth_m", 0.10)),
                )
            )
            hi_d = (
                float(max_depth_m)
                if max_depth_m is not None
                else min(
                    3.50,
                    float(getattr(rect_frames[i], "max_depth_m", 3.00)),
                    float(getattr(rect_frames[j], "max_depth_m", 3.00)),
                )
            )
            if hi_d <= lo_d + 1e-3:
                continue

            # Optional neural stereo fast path for near-parallel rectified stereo pairs (either frame order)
            if stereo_estimator is not None:
                neural_handled = False
                if needs_depth[i] and t_ji[0] < 0.0:
                    neural_res = _try_rectified_neural_stereo(
                        rect_frames[i],
                        rect_frames[j],
                        T_i,
                        T_j,
                        stereo_estimator,
                        min_depth_m=lo_d,
                        max_depth_m=hi_d,
                        patch_size=p_sz,
                        max_time_skew_ns=max_time_skew_ns,
                    )
                    if neural_res is not None:
                        _accumulate(i, *neural_res, str(rect_frames[j].camera_id), "rectified_neural_stereo")
                        neural_handled = True
                elif needs_depth[j] and t_ji[0] > 0.0:
                    neural_res = _try_rectified_neural_stereo(
                        rect_frames[j],
                        rect_frames[i],
                        T_j,
                        T_i,
                        stereo_estimator,
                        min_depth_m=lo_d,
                        max_depth_m=hi_d,
                        patch_size=p_sz,
                        max_time_skew_ns=max_time_skew_ns,
                    )
                    if neural_res is not None:
                        _accumulate(j, *neural_res, str(rect_frames[i].camera_id), "rectified_neural_stereo")
                        neural_handled = True
                if neural_handled:
                    continue

            w_rgb_i, w_rgb_j = work_rgb[i], work_rgb[j]
            w_all_i, w_all_j = work_allowed[i], work_allowed[j]
            if w_rgb_i is None or w_rgb_j is None or w_all_i is None or w_all_j is None:
                continue

            # Adaptive inverse-depth sampling so epipolar step is ~0.8-1.0 px
            f_eff = max(float(work_k[i][0, 0]), float(work_k[j][0, 0]))
            est_disp = f_eff * baseline_m * (1.0 / lo_d - 1.0 / hi_d)
            n_planes = int(num_depth_planes) if num_depth_planes is not None else int(np.clip(math.ceil(est_disp * 1.25), 48, 144))
            inv_depths = np.linspace(1.0 / hi_d, 1.0 / lo_d, n_planes, dtype=np.float64)

            d_i_raw, v_i_raw, c_i_raw = _sweep_pair_one_way(
                w_rgb_i, work_k[i], w_all_i, w_rgb_j, work_k[j], w_all_j, R_ji, t_ji,
                inv_depths=inv_depths, patch_size=p_sz, min_depth_m=lo_d, max_depth_m=hi_d,
                min_texture_std=min_texture_std, min_zncc=min_zncc,
                min_uniqueness_margin=min_uniqueness_margin, max_mean_rgb_diff=max_mean_rgb_diff,
            )
            T_ij = np.linalg.inv(T_ji)
            R_ij, t_ij = T_ij[:3, :3], T_ij[:3, 3]
            d_j_raw, v_j_raw, c_j_raw = _sweep_pair_one_way(
                w_rgb_j, work_k[j], w_all_j, w_rgb_i, work_k[i], w_all_i, R_ij, t_ij,
                inv_depths=inv_depths, patch_size=p_sz, min_depth_m=lo_d, max_depth_m=hi_d,
                min_texture_std=min_texture_std, min_zncc=min_zncc,
                min_uniqueness_margin=min_uniqueness_margin, max_mean_rgb_diff=max_mean_rgb_diff,
            )

            for idx_a, d_a_r, v_a_r, c_a_r, k_a, d_b_r, v_b_r, k_b, w_all_b, R_ba, t_ba, partner_idx in (
                (i, d_i_raw, v_i_raw, c_i_raw, work_k[i], d_j_raw, v_j_raw, work_k[j], w_all_j, R_ji, t_ji, j),
                (j, d_j_raw, v_j_raw, c_j_raw, work_k[j], d_i_raw, v_i_raw, work_k[i], w_all_i, R_ij, t_ij, i),
            ):
                if not needs_depth[idx_a]:
                    continue
                d_f, v_f = _lr_consistent_filter(
                    d_a_r, v_a_r, k_a, d_b_r, v_b_r, k_b, R_ba, t_ba,
                    allowed_b=w_all_b, min_depth_m=lo_d, lr_abs_tol_m=lr_abs_tol_m, lr_rel_tol=lr_rel_tol,
                    lr_max_reproj_px=lr_max_reproj_px, max_depth_grad_rel=max_depth_grad_rel,
                )
                rgb_a_full = rgb_list[idx_a]
                all_a_full = allowed_list[idx_a]
                assert rgb_a_full is not None and all_a_full is not None
                orig_h, orig_w = rgb_a_full.shape[:2]
                if d_f.shape != (orig_h, orig_w):
                    d_full = cv2.resize(d_f, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                    v_full = cv2.resize(v_f.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0
                    v_full &= _full_patch_support(all_a_full, p_sz)
                    c_full = cv2.resize(c_a_r, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                    d_full = np.where(v_full, d_full, 0.0).astype(np.float32)
                else:
                    d_full, v_full, c_full = d_f, v_f, c_a_r
                _accumulate(idx_a, d_full, v_full, c_full, str(rect_frames[partner_idx].camera_id), "calibrated_epipolar_zncc")

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    out: dict[str, MultiViewStereoFrameResult] = {}
    for idx, fr in enumerate(rect_frames):
        if not needs_depth[idx]:
            continue
        rgb_i = rgb_list[idx]
        assert rgb_i is not None
        h, w = rgb_i.shape[:2]
        d_out = best_depth.get(idx, np.zeros((h, w), dtype=np.float32))
        v_out = best_valid.get(idx, np.zeros((h, w), dtype=np.bool_))
        c_out = best_conf.get(idx, np.zeros((h, w), dtype=np.float32))
        out[str(fr.camera_id)] = MultiViewStereoFrameResult(
            camera_id=str(fr.camera_id),
            depth_m=np.ascontiguousarray(d_out, dtype=np.float32),
            valid_mask=np.ascontiguousarray(v_out, dtype=np.bool_),
            confidence=np.ascontiguousarray(c_out, dtype=np.float32),
            partner_camera_ids=tuple(partners_by_idx[idx]),
            valid_fraction=float(np.mean(v_out)) if v_out.size > 0 else 0.0,
            method=method_by_idx.get(idx, "uncorroborated_none"),
            latency_ms=round(elapsed_ms, 3),
        )
    return out


def populate_multiview_stereo_frames(
    frames: Sequence[CalibratedRGBDFrame],
    *,
    stereo_estimator: Any | None = None,
    **kwargs: Any,
) -> tuple[list[CalibratedRGBDFrame], dict[str, MultiViewStereoFrameResult]]:
    """Return updated frames with fail-closed metric stereo depth populated for RGB-only views."""
    rect_frames = [fr.rectified() if hasattr(fr, "rectified") else fr for fr in frames]
    results = estimate_multiview_stereo_depth(rect_frames, stereo_estimator=stereo_estimator, **kwargs)
    if not results:
        return rect_frames, {}
    updated: list[CalibratedRGBDFrame] = []
    for fr in rect_frames:
        res = results.get(str(fr.camera_id))
        if res is None:
            updated.append(fr)
            continue
        # Intersect with any caller-provided exclude_mask (never un-exclude masked pixels)
        vm = res.valid_mask
        if getattr(fr, "exclude_mask", None) is not None:
            vm = vm & (~np.asarray(fr.exclude_mask, dtype=np.bool_))
        depth_out = np.where(vm, res.depth_m, 0.0).astype(np.float32)
        updated.append(
            _dc_replace(
                fr,
                depth_m=np.ascontiguousarray(depth_out, dtype=np.float32),
                valid_mask=np.ascontiguousarray(vm, dtype=np.bool_),
            )
        )
    return updated, results
