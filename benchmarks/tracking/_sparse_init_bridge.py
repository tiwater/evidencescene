"""Sparse-depth Frame-0 initialization and backward 3D-to-2D + metric-ray bridge."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ._multiview_registration import (
    View,
    _cross3,
    appearance,
    lift,
    masked_corners,
    samples,
    transform,
)


def _orthonormalize_se3(pose: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(pose[:3, :3])
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3] = pose[:3, 3]
    return out


def is_sparse_initial_support(
    view: View, raw_mask_u8: np.ndarray, raw_depth_m: np.ndarray
) -> bool:
    """Return True only when Frame 0 has sparse metric support relative to its silhouette."""
    if len(view.landmarks) >= 24 and len(view.dense[0]) >= 250:
        return False
    mask_px = int(np.count_nonzero(raw_mask_u8))
    if mask_px < 100:
        return False
    pos_px = int(
        np.count_nonzero(
            (raw_mask_u8 > 0) & np.isfinite(raw_depth_m) & (raw_depth_m > 0)
        )
    )
    return pos_px < 0.30 * mask_px


def _coherent_interior_depth_rays(
    raw_mask_u8: np.ndarray, raw_depth_m: np.ndarray, *, trim_top_pct: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Extract interior (3x3-eroded) depth rays with >=1 neighbor in 5x5 within 12 mm."""
    eroded = cv2.erode(raw_mask_u8, np.ones((3, 3), np.uint8))
    valid = (
        (eroded > 0)
        & np.isfinite(raw_depth_m)
        & (raw_depth_m > 0.1)
        & (raw_depth_m <= 2.0)
    )
    ys, xs = np.nonzero(valid)
    if len(xs) < 4:
        return np.empty((0, 2), np.float64), np.empty((0,), np.float64)
    zs = raw_depth_m[ys, xs].astype(np.float64)

    if trim_top_pct and len(zs) >= 32:
        cap = float(np.percentile(zs, 95.0))
        keep = zs <= cap
        xs, ys, zs = xs[keep], ys[keep], zs[keep]
        if len(zs) < 4:
            return np.empty((0, 2), np.float64), np.empty((0,), np.float64)

    pts2 = np.column_stack((xs, ys)).astype(np.float64)
    pairs = cKDTree(pts2).query_pairs(r=2.9)
    has_neighbor = np.zeros(len(zs), dtype=bool)
    for i, j in pairs:
        if (
            abs(int(xs[i]) - int(xs[j])) <= 2
            and abs(int(ys[i]) - int(ys[j])) <= 2
            and abs(zs[i] - zs[j]) <= 0.012
        ):
            has_neighbor[i] = True
            has_neighbor[j] = True

    if not np.any(has_neighbor):
        return np.empty((0, 2), np.float64), np.empty((0,), np.float64)
    return pts2[has_neighbor], zs[has_neighbor]


def sparse_initial_view(
    gray: np.ndarray,
    raw_mask_u8: np.ndarray,
    raw_depth_m: np.ndarray,
    k: np.ndarray,
    pose: np.ndarray,
) -> View | None:
    """Validate coherent sparse Frame-0 depth + full-mask RGB texture before anchoring gauge."""
    if int(np.count_nonzero(raw_mask_u8)) < 200:
        return None

    # Full-mask RGB trackability check (not restricted to z0 > 0)
    corners = masked_corners(gray, raw_mask_u8)
    if corners is None or len(corners) < 20:
        return None
    c_uv = corners[:, 0]
    if float(np.hypot(np.ptp(c_uv[:, 0]), np.ptp(c_uv[:, 1]))) < 20.0:
        return None

    uv_coh, z_coh = _coherent_interior_depth_rays(
        raw_mask_u8, raw_depth_m, trim_top_pct=True
    )
    if len(z_coh) < 24:
        return None
    if float(np.hypot(np.ptp(uv_coh[:, 0]), np.ptp(uv_coh[:, 1]))) < 8.0:
        return None

    # Dominant depth core must have >= 24 rays and local depth spread < 25 mm
    diffs = np.abs(z_coh[:, None] - z_coh[None, :])
    best_idx = int(np.argmax((diffs <= 0.035).sum(axis=1)))
    med_core = float(np.median(z_coh[diffs[best_idx] <= 0.035]))
    core_keep = np.abs(z_coh - med_core) <= 0.035
    if int(core_keep.sum()) < 24:
        return None
    z_core = z_coh[core_keep]
    if float(np.std(z_core)) >= 0.025:
        return None

    uv_core = uv_coh[core_keep].astype(np.float32)
    xyz = lift(uv_core, z_core, k)
    landmarks = transform(xyz, np.linalg.inv(pose))

    coh_mask = np.zeros_like(raw_mask_u8)
    xs_i = uv_core[:, 0].astype(int)
    ys_i = uv_core[:, 1].astype(int)
    coh_mask[ys_i, xs_i] = 1
    dense = samples(gray, coh_mask, raw_depth_m, k, pose)
    if len(dense[0]) == 0:
        pts_ro = landmarks.astype(np.float64, copy=True)
        blurred = appearance(gray)
        col_ro = blurred[ys_i, xs_i].astype(np.float32, copy=True)
        aux_ro = np.ascontiguousarray(
            np.column_stack((col_ro, np.zeros((len(col_ro), 3), dtype=np.float32))),
            dtype=np.float32,
        )
        pts_ro.setflags(write=False)
        aux_ro.setflags(write=False)
        dense = (pts_ro, aux_ro)

    view = View(gray, uv_core, landmarks, pose)
    view.intrinsics = k.copy()
    view.dense = dense
    view.raw = (gray, coh_mask, raw_depth_m)
    return view


def _match_exposure_iqr(
    gray0: np.ndarray, mask0: np.ndarray, gray1: np.ndarray, mask1: np.ndarray
) -> np.ndarray:
    """Match Frame-0 foreground median and IQR to Frame-1 (handles R200 auto-exposure startup)."""
    p0 = gray0[mask0 > 0].astype(np.float32)
    p1 = gray1[mask1 > 0].astype(np.float32)
    if len(p0) < 16 or len(p1) < 16:
        return gray0
    q25_0, med0, q75_0 = np.percentile(p0, [25.0, 50.0, 75.0])
    q25_1, med1, q75_1 = np.percentile(p1, [25.0, 50.0, 75.0])
    gain = float(np.clip((q75_1 - q25_1) / max(4.0, float(q75_0 - q25_0)), 0.65, 2.2))
    eq = (gray0.astype(np.float32) - float(med0)) * gain + float(med1)
    return np.clip(np.rint(eq), 0, 255).astype(np.uint8)


def _sample_continuous_depth(
    uv: np.ndarray, depth: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly interpolate depth on continuous 2x2 patches, falling back to nearest valid."""
    h, w = depth.shape
    u, v = uv[:, 0], uv[:, 1]
    x0 = np.floor(u).astype(int).clip(0, w - 2)
    y0 = np.floor(v).astype(int).clip(0, h - 2)
    d00 = depth[y0, x0]
    d10 = depth[y0, x0 + 1]
    d01 = depth[y0 + 1, x0]
    d11 = depth[y0 + 1, x0 + 1]
    stack = np.column_stack((d00, d10, d01, d11))
    all_valid = (
        np.all((stack > 0.1) & (stack <= 2.0) & np.isfinite(stack), axis=1)
        & ((stack.max(axis=1) - stack.min(axis=1)) < 0.015)
    )
    ax = u - x0
    ay = v - y0
    bilin = (1.0 - ay) * ((1.0 - ax) * d00 + ax * d10) + ay * (
        (1.0 - ax) * d01 + ax * d11
    )
    xr = np.rint(u).astype(int).clip(0, w - 1)
    yr = np.rint(v).astype(int).clip(0, h - 1)
    nearest = depth[yr, xr]
    near_ok = (nearest > 0.1) & (nearest <= 2.0) & np.isfinite(nearest)
    z_out = np.where(all_valid, bilin, nearest)
    return z_out, (all_valid | near_ok)


def bridge_sparse_to_dense(
    init_raw: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    gray1: np.ndarray,
    support1: np.ndarray,
    depth1: np.ndarray,
    raw_mask1: np.ndarray,
    k: np.ndarray,
    flow_engine,
) -> np.ndarray | None:
    """Solve T_{1<-0} via backward dense 3D-to-2D bearings + coherent metric z0 rays."""
    gray0, raw_mask0, raw_depth0_m, k0 = init_raw
    h, w = gray0.shape
    if gray1.shape != (h, w) or not np.allclose(k, k0, atol=1e-4):
        return None

    # Keep all 5x5-coherent interior Frame-0 rays; Frame-1 mask gating rejects background bleed.
    uv0_z, z0 = _coherent_interior_depth_rays(
        raw_mask0, raw_depth0_m, trim_top_pct=False
    )
    if len(z0) < 16:
        return None

    er1 = cv2.erode((raw_mask1 > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    valid1 = (
        ((support1 > 0) | (er1 > 0))
        & (depth1 > 0.1)
        & (depth1 <= 2.0)
        & np.isfinite(depth1)
    )
    if int(valid1.sum()) < 150:
        return None

    g0_eq = _match_exposure_iqr(gray0, raw_mask0, gray1, raw_mask1)

    union = (raw_mask0 > 0) | (raw_mask1 > 0)
    bx, by, bw, bh = cv2.boundingRect(union.astype(np.uint8))
    if bw < 8 or bh < 8:
        return None
    pad = 96
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(w, bx + bw + pad), min(h, by + bh + pad)
    if (x1 - x0) < min(w, 256):
        cx_b = (x0 + x1) // 2
        half = min(w, 256) // 2
        x0 = max(0, min(w - 2 * half, cx_b - half))
        x1 = min(w, x0 + 2 * half)
    if (y1 - y0) < min(h, 256):
        cy_b = (y0 + y1) // 2
        half = min(h, 256) // 2
        y0 = max(0, min(h - 2 * half, cy_b - half))
        y1 = min(h, y0 + 2 * half)

    g1_roi = np.ascontiguousarray(gray1[y0:y1, x0:x1])
    g0_roi = np.ascontiguousarray(g0_eq[y0:y1, x0:x1])
    if min(g1_roi.shape) < 16:
        return None

    flow_1to0 = flow_engine.calc(g1_roi, g0_roi, None)
    flow_0to1 = flow_engine.calc(g0_roi, g1_roi, None)

    gy, gx = np.nonzero(valid1[::2, ::2])
    grid_uv1 = np.column_stack((gx * 2, gy * 2)).astype(np.float32)
    corners1 = masked_corners(gray1, valid1.astype(np.uint8))
    if corners1 is not None and len(corners1) > 0:
        c_uv1 = np.rint(corners1[:, 0]).astype(np.float32)
        all_uv1 = np.vstack((c_uv1, grid_uv1)) if len(grid_uv1) else c_uv1
        _, uniq_idx = np.unique(all_uv1.astype(np.int32), axis=0, return_index=True)
        src1 = all_uv1[np.sort(uniq_idx)]
    else:
        src1 = grid_uv1

    if len(src1) < 24:
        return None
    if len(src1) > 1200:
        idx = (np.arange(1200) * (len(src1) / 1200.0)).astype(int)
        src1 = src1[idx]

    rh, rw = g1_roi.shape
    src1_roi = src1 - np.array([[x0, y0]], dtype=np.float32)
    ix1 = np.clip(src1_roi[:, 0].astype(int), 0, rw - 1)
    iy1 = np.clip(src1_roi[:, 1].astype(int), 0, rh - 1)
    dis_dst0_roi = src1_roi + flow_1to0[iy1, ix1]

    lk_opts = dict(winSize=(19, 19), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    lk_dst0_roi, st_fw, _ = cv2.calcOpticalFlowPyrLK(
        g1_roi, g0_roi, src1_roi, dis_dst0_roi.copy(), **lk_opts
    )
    lk_back1_roi, st_rv, _ = cv2.calcOpticalFlowPyrLK(
        g0_roi, g1_roi, lk_dst0_roi, src1_roi.copy(), **lk_opts
    )
    lk_fb = np.linalg.norm(lk_back1_roi - src1_roi, axis=1)
    lk_ok = (st_fw.ravel() > 0) & (st_rv.ravel() > 0) & (lk_fb < 1.0)

    dx0_c = np.clip(np.rint(dis_dst0_roi[:, 0]).astype(int), 0, rw - 1)
    dy0_c = np.clip(np.rint(dis_dst0_roi[:, 1]).astype(int), 0, rh - 1)
    dis_back1_roi = dis_dst0_roi + flow_0to1[dy0_c, dx0_c]
    dis_fb = np.linalg.norm(dis_back1_roi - src1_roi, axis=1)
    dis_ok = (~lk_ok) & (dis_fb < 0.85)

    chosen_dst0_roi = np.where(lk_ok[:, None], lk_dst0_roi, dis_dst0_roi)
    dst0 = chosen_dst0_roi + np.array([[x0, y0]], dtype=np.float32)
    u0_i = np.rint(dst0[:, 0]).astype(int)
    v0_i = np.rint(dst0[:, 1]).astype(int)
    in_b0 = (u0_i >= 0) & (u0_i < w) & (v0_i >= 0) & (v0_i < h)
    u0_c, v0_c = u0_i.clip(0, w - 1), v0_i.clip(0, h - 1)
    er0 = cv2.erode((raw_mask0 > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    keep = (lk_ok | dis_ok) & in_b0 & (er0[v0_c, u0_c] > 0)

    if int(keep.sum()) < 24:
        return None

    uv1_k = src1[keep].astype(np.float64)
    uv0_k = dst0[keep].astype(np.float64)
    if float(np.hypot(np.ptp(uv0_k[:, 0]), np.ptp(uv0_k[:, 1]))) < 16.0:
        return None

    z1_k = depth1[uv1_k[:, 1].astype(int), uv1_k[:, 0].astype(int)].astype(np.float64)
    k64 = k.astype(np.float64)
    fx, fy, cx, cy = k64[0, 0], k64[1, 1], k64[0, 2], k64[1, 2]
    P1 = lift(uv1_k, z1_k, k64)
    P0_all_z = lift(uv0_z, z0, k64)

    # Pair coherent z0 rays forward (Frame 0 -> Frame 1) into eroded Frame-1 foreground
    src0_z_roi = (uv0_z - np.array([[x0, y0]], dtype=np.float64)).astype(np.float32)
    in_z_roi = (
        (src0_z_roi[:, 0] >= 0)
        & (src0_z_roi[:, 0] < rw)
        & (src0_z_roi[:, 1] >= 0)
        & (src0_z_roi[:, 1] < rh)
    )
    zx0 = np.clip(np.rint(src0_z_roi[:, 0]).astype(int), 0, rw - 1)
    zy0 = np.clip(np.rint(src0_z_roi[:, 1]).astype(int), 0, rh - 1)
    z_dis_dst1_roi = src0_z_roi + flow_0to1[zy0, zx0]

    z_lk_dst1_roi, z_fw, _ = cv2.calcOpticalFlowPyrLK(
        g0_roi, g1_roi, src0_z_roi, z_dis_dst1_roi.copy(), **lk_opts
    )
    z_lk_back0_roi, z_rv, _ = cv2.calcOpticalFlowPyrLK(
        g1_roi, g0_roi, z_lk_dst1_roi, src0_z_roi.copy(), **lk_opts
    )
    z_lk_fb = np.linalg.norm(z_lk_back0_roi - src0_z_roi, axis=1)
    z_lk_ok = in_z_roi & (z_fw.ravel() > 0) & (z_rv.ravel() > 0) & (z_lk_fb < 1.2)

    zdx1 = np.clip(np.rint(z_dis_dst1_roi[:, 0]).astype(int), 0, rw - 1)
    zdy1 = np.clip(np.rint(z_dis_dst1_roi[:, 1]).astype(int), 0, rh - 1)
    z_dis_fb = np.linalg.norm(
        (z_dis_dst1_roi + flow_1to0[zdy1, zdx1]) - src0_z_roi, axis=1
    )
    z_dis_ok = in_z_roi & (~z_lk_ok) & (z_dis_fb < 1.0)

    z_dst1_roi = np.where(z_lk_ok[:, None], z_lk_dst1_roi, z_dis_dst1_roi)
    z_dst1 = z_dst1_roi.astype(np.float64) + np.array([[x0, y0]], dtype=np.float64)
    zu1 = np.rint(z_dst1[:, 0]).astype(int)
    zv1 = np.rint(z_dst1[:, 1]).astype(int)
    zin1 = (zu1 >= 0) & (zu1 < w) & (zv1 >= 0) & (zv1 < h)
    zu1_c, zv1_c = zu1.clip(0, w - 1), zv1.clip(0, h - 1)
    z1_interp, z1_ok = _sample_continuous_depth(z_dst1, depth1)
    valid_zp = (z_lk_ok | z_dis_ok) & zin1 & (er1[zv1_c, zu1_c] > 0) & z1_ok

    if np.any(valid_zp):
        dz_raw = z0[valid_zp] - z1_interp[valid_zp]
        diffs = np.abs(dz_raw[:, None] - dz_raw[None, :])
        best_i = int(np.argmax((diffs <= 0.020).sum(axis=1)))
        dz_mode = float(np.median(dz_raw[diffs[best_i] <= 0.020]))
        inlier_dz = np.abs(dz_raw - dz_mode) <= 0.035
        zp_indices = np.flatnonzero(valid_zp)[inlier_dz]
        valid_zp = np.zeros_like(valid_zp)
        valid_zp[zp_indices] = True

    P1_z = (
        lift(z_dst1[valid_zp], z1_interp[valid_zp], k64)
        if np.any(valid_zp)
        else np.empty((0, 3), np.float64)
    )
    z0_paired = z0[valid_zp]
    uv0_z_paired = uv0_z[valid_zp]

    # Seed T_{0<-1}
    T_0_from_1 = np.eye(4, dtype=np.float64)
    duv_med = np.median(uv0_k - uv1_k, axis=0)
    mean_z1 = float(np.median(z1_k))
    mean_ray = P1.mean(axis=0)
    mean_ray = mean_ray / max(1e-6, mean_ray[2])

    if len(P1_z) >= 4:
        dz_init = float(np.median(z0_paired - P1_z[:, 2]))
    else:
        su1 = np.clip(np.rint(uv0_z[:, 0] - duv_med[0]).astype(int), 0, w - 1)
        sv1 = np.clip(np.rint(uv0_z[:, 1] - duv_med[1]).astype(int), 0, h - 1)
        ok_s = (
            (er1[sv1, su1] > 0)
            & (depth1[sv1, su1] > 0.1)
            & (depth1[sv1, su1] <= 2.0)
        )
        dz_init = (
            float(np.median(z0[ok_s] - depth1[sv1[ok_s], su1[ok_s]]))
            if int(np.sum(ok_s)) >= 4
            else 0.0
        )

    T_0_from_1[0, 3] = duv_med[0] * mean_z1 / fx + mean_ray[0] * dz_init
    T_0_from_1[1, 3] = duv_med[1] * mean_z1 / fy + mean_ray[1] * dz_init
    T_0_from_1[2, 3] = dz_init

    ok_pnp, rvec, tvec, inliers = cv2.solvePnPRansac(
        P1,
        uv0_k,
        k64,
        None,
        iterationsCount=200,
        reprojectionError=2.5,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if ok_pnp and inliers is not None and len(inliers) >= max(20, int(0.4 * len(P1))):
        R_pnp, _ = cv2.Rodrigues(rvec)
        t_pnp = tvec.ravel()
        ang_pnp = math.degrees(
            math.acos(np.clip((np.trace(R_pnp) - 1.0) * 0.5, -1.0, 1.0))
        )
        if ang_pnp < 25.0 and np.linalg.norm(t_pnp) < 0.15 and len(P1_z) >= 4:
            dz_med = float(np.median(z0_paired - (P1_z @ R_pnp.T + t_pnp)[:, 2]))
            T_0_from_1[:3, :3] = R_pnp
            T_0_from_1[:3, 3] = t_pnp + mean_ray * dz_med

    dy1_map, dx1_map = np.gradient(depth1)
    sigma_uv = 1.5
    sigma_z = 0.008
    huber_k = 1.345

    pose = T_0_from_1.copy()
    n_surf_active = 0
    surf_dz_abs = np.empty((0,), np.float64)
    for it in range(15):
        q = transform(P1, pose)
        qz = np.maximum(0.05, q[:, 2])
        u_pred = fx * q[:, 0] / qz + cx
        v_pred = fy * q[:, 1] / qz + cy
        ru = (u_pred - uv0_k[:, 0]) / sigma_uv
        rv = (v_pred - uv0_k[:, 1]) / sigma_uv

        center = q.mean(axis=0)
        qc = q - center

        gu = (
            np.column_stack((fx / qz, np.zeros_like(qz), -fx * q[:, 0] / (qz * qz)))
            / sigma_uv
        )
        gv = (
            np.column_stack((np.zeros_like(qz), fy / qz, -fy * q[:, 1] / (qz * qz)))
            / sigma_uv
        )
        ju = np.column_stack((_cross3(qc, gu), gu))
        jv = np.column_stack((_cross3(qc, gv), gv))

        err_2d = np.hypot(ru, rv)
        w_uv = np.where(err_2d <= huber_k, 1.0, huber_k / np.maximum(1e-9, err_2d))
        if it >= 5:
            w_uv = np.where(err_2d * sigma_uv > 5.0, 0.0, w_uv)
        sw_uv = np.sqrt(w_uv)

        jac_list = [ju * sw_uv[:, None], jv * sw_uv[:, None]]
        res_list = [ru * sw_uv, rv * sw_uv]

        inv_pose = np.linalg.inv(pose)
        Q1_s = transform(P0_all_z, inv_pose)
        q1z = np.maximum(0.05, Q1_s[:, 2])
        u1_s = fx * Q1_s[:, 0] / q1z + cx
        v1_s = fy * Q1_s[:, 1] / q1z + cy
        ix_s = np.floor(u1_s).astype(int)
        iy_s = np.floor(v1_s).astype(int)
        ok_s = (ix_s >= 1) & (iy_s >= 1) & (ix_s < w - 2) & (iy_s < h - 2)
        ix_c = ix_s.clip(1, w - 3)
        iy_c = iy_s.clip(1, h - 3)
        ok_s &= (
            (er1[iy_c, ix_c] > 0)
            & (depth1[iy_c, ix_c] > 0.1)
            & (depth1[iy_c, ix_c] <= 2.0)
            & (np.abs(dx1_map[iy_c, ix_c]) < 0.012)
            & (np.abs(dy1_map[iy_c, ix_c]) < 0.012)
            & (np.abs(Q1_s[:, 2] - depth1[iy_c, ix_c]) < 0.035)
        )
        n_surf_active = int(ok_s.sum())

        total_z_terms = len(P1_z) + n_surf_active
        if total_z_terms == 0:
            break
        z_weight_boost = min(
            3.5, math.sqrt(max(1.0, len(P1) / max(1.0, 2.0 * total_z_terms)))
        )

        if len(P1_z) > 0:
            qz_pts = transform(P1_z, pose)
            qzc = qz_pts - center
            rz = (qz_pts[:, 2] - z0_paired) / sigma_z
            abs_rz = np.abs(rz)
            w_z = np.where(abs_rz <= huber_k, 1.0, huber_k / np.maximum(1e-9, abs_rz))
            if it >= 4:
                med_res = float(np.median(qz_pts[:, 2] - z0_paired))
                w_z = np.where(
                    np.abs((qz_pts[:, 2] - z0_paired) - med_res) > 0.025, 0.0, w_z
                )
            sw_z = np.sqrt(w_z) * z_weight_boost
            gz = np.zeros_like(qz_pts)
            gz[:, 2] = 1.0 / sigma_z
            jz = np.column_stack((_cross3(qzc, gz), gz))

            qz_z = np.maximum(0.05, qz_pts[:, 2])
            ru_z = (fx * qz_pts[:, 0] / qz_z + cx - uv0_z_paired[:, 0]) / sigma_uv
            rv_z = (fy * qz_pts[:, 1] / qz_z + cy - uv0_z_paired[:, 1]) / sigma_uv
            gu_z = (
                np.column_stack(
                    (fx / qz_z, np.zeros_like(qz_z), -fx * qz_pts[:, 0] / (qz_z * qz_z))
                )
                / sigma_uv
            )
            gv_z = (
                np.column_stack(
                    (np.zeros_like(qz_z), fy / qz_z, -fy * qz_pts[:, 1] / (qz_z * qz_z))
                )
                / sigma_uv
            )
            ju_z = np.column_stack((_cross3(qzc, gu_z), gu_z))
            jv_z = np.column_stack((_cross3(qzc, gv_z), gv_z))
            err_2d_z = np.hypot(ru_z, rv_z)
            sw_uv_z = np.sqrt(
                np.where(err_2d_z <= huber_k, 1.0, huber_k / np.maximum(1e-9, err_2d_z))
            )
            jac_list.extend(
                (ju_z * sw_uv_z[:, None], jv_z * sw_uv_z[:, None], jz * sw_z[:, None])
            )
            res_list.extend((ru_z * sw_uv_z, rv_z * sw_uv_z, rz * sw_z))

        if n_surf_active > 0:
            ax = u1_s[ok_s] - ix_c[ok_s]
            ay = v1_s[ok_s] - iy_c[ok_s]
            ix_v, iy_v = ix_c[ok_s], iy_c[ok_s]
            dx_v, dy_v = dx1_map[iy_v, ix_v], dy1_map[iy_v, ix_v]
            d1_interp = depth1[iy_v, ix_v] + dx_v * ax + dy_v * ay
            q1_v = Q1_s[ok_s]
            q1z_v = q1z[ok_s]
            raw_ds = q1_v[:, 2] - d1_interp
            surf_dz_abs = np.abs(raw_ds)
            rs = raw_ds / sigma_z
            abs_rs = np.abs(rs)
            w_s = np.where(abs_rs <= huber_k, 1.0, huber_k / np.maximum(1e-9, abs_rs))
            sw_s = np.sqrt(w_s) * z_weight_boost

            g1x = -dx_v * fx / q1z_v / sigma_z
            g1y = -dy_v * fy / q1z_v / sigma_z
            g1z = (
                1.0 + (dx_v * fx * q1_v[:, 0] + dy_v * fy * q1_v[:, 1]) / (q1z_v * q1z_v)
            ) / sigma_z
            g1 = np.column_stack((g1x, g1y, g1z))
            g0_s = -(g1 @ pose[:3, :3].T)
            p0c = P0_all_z[ok_s] - center
            js = np.column_stack((_cross3(p0c, g0_s), g0_s))
            jac_list.append(js * sw_s[:, None])
            res_list.append(rs * sw_s)

        J = np.vstack(jac_list)
        r_vec = np.concatenate(res_list)
        step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(6), -J.T @ r_vec)
        rot_norm = float(np.linalg.norm(step[:3]))
        if rot_norm > 0.25:
            step *= 0.25 / rot_norm
        rot = cv2.Rodrigues(step[:3])[0]
        delta = np.eye(4, dtype=np.float64)
        delta[:3, :3] = rot
        delta[:3, 3] = center + step[3:] - rot @ center
        pose = delta @ pose
        if rot_norm < 1e-5 and np.linalg.norm(step[3:]) < 1e-6:
            break

    if max(len(P1_z), n_surf_active) < 8:
        return None

    # Verification gates
    q_final = transform(P1, pose)
    if np.any(q_final[:, 2] <= 0.08):
        return None
    uv_proj = np.column_stack(
        (fx * q_final[:, 0] / q_final[:, 2] + cx, fy * q_final[:, 1] / q_final[:, 2] + cy)
    )
    reproj_err = np.linalg.norm(uv_proj - uv0_k, axis=1)
    if float(np.mean(reproj_err < 2.5)) < 0.65 or float(np.median(reproj_err)) > 2.0:
        return None

    all_dz = []
    if len(P1_z) > 0:
        all_dz.append(np.abs(transform(P1_z, pose)[:, 2] - z0_paired))
    if len(surf_dz_abs) > 0:
        all_dz.append(surf_dz_abs)
    if not all_dz or float(np.median(np.concatenate(all_dz))) > 0.022:
        return None

    # Silhouette overlap verification (including 3px-tolerant overlap for thin structures)
    my1, mx1 = np.nonzero(raw_mask1 > 0)
    z_m1 = np.where(
        (depth1[my1, mx1] > 0.1)
        & (depth1[my1, mx1] <= 2.0)
        & np.isfinite(depth1[my1, mx1]),
        depth1[my1, mx1],
        mean_z1,
    )
    P1_sil = lift(np.column_stack((mx1, my1)).astype(np.float64), z_m1, k64)
    P0_sil = transform(P1_sil, pose)
    u0_s = np.rint(fx * P0_sil[:, 0] / np.maximum(0.05, P0_sil[:, 2]) + cx).astype(int)
    v0_s = np.rint(fy * P0_sil[:, 1] / np.maximum(0.05, P0_sil[:, 2]) + cy).astype(int)
    in_s = (u0_s >= 0) & (u0_s < w) & (v0_s >= 0) & (v0_s < h)
    if not np.any(in_s):
        return None
    proj_mask0 = np.zeros((h, w), dtype=np.uint8)
    proj_mask0[v0_s[in_s], u0_s[in_s]] = 1
    proj_mask0 = cv2.morphologyEx(proj_mask0, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m0_bin = raw_mask0 > 0
    pr_bin = proj_mask0 > 0
    sil_iou = float(
        np.logical_and(m0_bin, pr_bin).sum()
        / max(1, int(np.logical_or(m0_bin, pr_bin).sum()))
    )
    if sil_iou < 0.55:
        k7 = np.ones((7, 7), np.uint8)
        dil0 = cv2.dilate((raw_mask0 > 0).astype(np.uint8), k7) > 0
        dil_p = cv2.dilate(proj_mask0, k7) > 0
        tol_overlap = min(
            float(dil0[pr_bin].mean()) if np.any(pr_bin) else 0.0,
            float(dil_p[m0_bin].mean()) if np.any(m0_bin) else 0.0,
        )
        if tol_overlap < 0.72:
            return None

    T1 = _orthonormalize_se3(np.linalg.inv(pose))
    ang_deg = math.degrees(
        math.acos(np.clip((np.trace(T1[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
    )
    obj_center_1 = P1.mean(axis=0)
    obj_center_0 = transform(obj_center_1[None, :], pose)[0]
    centroid_shift_m = float(np.linalg.norm(obj_center_1 - obj_center_0))
    if ang_deg >= 25.0 or centroid_shift_m >= 0.060:
        return None

    return T1
