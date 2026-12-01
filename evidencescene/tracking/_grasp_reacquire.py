"""Fast pure-sensor depth-bleed conditioning, small-patch initialization, and grasp reacquisition."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ._multiview_registration import (
    View,
    _cross3,
    appearance,
    distance,
    lift,
    rigid,
    samples,
    transform,
)


def zncc_from_stats(st: np.ndarray) -> tuple[float, float]:
    """Return (zncc, min_std) on depth-matched points from a 10-element verification stats row."""
    n = float(st[3])
    if n < 12.0:
        return 0.0, 0.0
    mr = float(st[5]) / n
    mo = float(st[6]) / n
    vr = max(0.0, float(st[7]) / n - mr * mr)
    vo = max(0.0, float(st[8]) / n - mo * mo)
    sr, so = math.sqrt(vr), math.sqrt(vo)
    if min(sr, so) < 1e-3:
        return 0.0, 0.0
    cov = float(st[9]) / n - mr * mo
    return cov / (sr * so), min(sr, so)


def cpu_prepare_verify_frame(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    clean_depth_mm: np.ndarray,
    raw_depth_mm: np.ndarray,
    k: np.ndarray,
):
    raw_u16 = (
        np.ascontiguousarray(raw_depth_mm)
        if raw_depth_mm.dtype == np.uint16
        else np.clip(np.rint(raw_depth_mm), 0, 65535).astype(np.uint16)
    )
    clean_u16 = (
        np.ascontiguousarray(clean_depth_mm)
        if clean_depth_mm.dtype == np.uint16
        else np.clip(np.rint(clean_depth_mm), 0, 65535).astype(np.uint16)
    )
    low = cv2.erode(raw_u16, np.ones((5, 5), np.uint8))
    dil = cv2.dilate(mask_u8, np.ones((9, 9), np.uint8))
    return (low, clean_u16, np.ascontiguousarray(mask_u8, np.uint8), dil, np.ascontiguousarray(rgb, np.uint8), k)


def cpu_eval_poses_rgb(
    pts: np.ndarray,
    rgb_ref: np.ndarray,
    poses: np.ndarray,
    frame_pack,
) -> np.ndarray:
    """CPU reference implementation matching CudaRegistration.eval_poses_rgb."""
    n = int(len(pts))
    m = int(len(poses))
    out = np.zeros((m, 10), dtype=np.float32)
    if n == 0 or m == 0:
        return out
    low_mm, depth_mm, mask_u8, dil_u8, rgb_u8, k = frame_pack
    h, w = depth_mm.shape
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    pts_f = np.asarray(pts, dtype=np.float32)
    rr_f = np.asarray(rgb_ref, dtype=np.float32)
    ly_r_all = (rr_f[:, 0] + rr_f[:, 1] + rr_f[:, 2]) * (1.0 / 3.0)
    yr_all = 0.299 * rr_f[:, 0] + 0.587 * rr_f[:, 1] + 0.114 * rr_f[:, 2]

    for pid in range(m):
        p = np.asarray(poses[pid], dtype=np.float32)
        q = pts_f @ p[:3, :3].T + p[:3, 3]
        z = q[:, 2]
        ok_z = z > 0.05
        if not np.any(ok_z):
            continue
        idx_z = np.flatnonzero(ok_z)
        qz = q[idx_z]
        u = np.rint(fx * qz[:, 0] / qz[:, 2] + cx).astype(np.int32)
        v = np.rint(fy * qz[:, 1] / qz[:, 2] + cy).astype(np.int32)
        in_b = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not np.any(in_b):
            continue
        j = idx_z[in_b]
        u, v, zv = u[in_b], v[in_b], qz[in_b, 2]

        d_obs = depth_mm[v, u]
        m_obs = mask_u8[v, u] > 0
        z_match14 = m_obs & (d_obs > 0) & (np.abs(d_obs.astype(np.float32) * 0.001 - zv) < 0.014)
        if int(z_match14.sum()) >= 8:
            ro14 = rgb_u8[v[z_match14], u[z_match14]].astype(np.float32)
            ly_o = (ro14[:, 0] + ro14[:, 1] + ro14[:, 2]) * (1.0 / 3.0)
            shift_l = float(np.clip(np.mean(ly_o - ly_r_all[j[z_match14]]), -24.0, 24.0))
        else:
            shift_l = 0.0

        lmm = low_mm[v, u]
        seen = lmm > 0
        out[pid, 0] = float(seen.sum())
        free_v = seen & ((lmm.astype(np.float32) * 0.001 - zv - 0.012) > 0.0)
        out[pid, 1] = float(free_v.sum())
        out[pid, 2] = float((free_v & (dil_u8[v, u] == 0)).sum())

        z_match13 = m_obs & (d_obs > 0) & (np.abs(d_obs.astype(np.float32) * 0.001 - zv) < 0.013)
        if np.any(z_match13):
            jm = j[z_match13]
            ro = rgb_u8[v[z_match13], u[z_match13]].astype(np.float32)
            max_c = np.max(np.abs((ro - shift_l) - rr_f[jm]), axis=1)
            yr = yr_all[jm]
            yo = 0.299 * ro[:, 0] + 0.587 * ro[:, 1] + 0.114 * ro[:, 2]
            out[pid, 3] = float(len(jm))
            out[pid, 4] = float((max_c < 32.0).sum())
            out[pid, 5] = float(yr.sum())
            out[pid, 6] = float(yo.sum())
            out[pid, 7] = float((yr * yr).sum())
            out[pid, 8] = float((yo * yo).sum())
            out[pid, 9] = float((yr * yo).sum())
    return out


def filter_depth_bleed(
    mask_u8: np.ndarray,
    depth_mm: np.ndarray,
    ref_z_mm: float | None = None,
    *,
    far_wall_only: bool = False,
) -> np.ndarray:
    """O(N log N) exterior-corroborated bi/tri-modal depth-bleed and far-wall filter."""
    bx, by, bw, bh = cv2.boundingRect(mask_u8)
    if bw < 3 or bh < 3:
        return depth_mm
    h, w = mask_u8.shape
    x0, y0 = max(0, bx - 10), max(0, by - 10)
    x1, y1 = min(w, bx + bw + 10), min(h, by + bh + 10)
    mc = mask_u8[y0:y1, x0:x1] > 0
    dc = depth_mm[y0:y1, x0:x1]
    vy, vx = np.nonzero(mc & (dc > 100))
    if len(vx) < 24:
        return depth_mm

    zs_all = np.rint(dc[vy, vx]).astype(np.int32)
    z_cap = 2000 if ref_z_mm is None else int(min(1850.0, max(1220.0, ref_z_mm + 420.0)))
    in_range = zs_all < z_cap
    if int(in_range.sum()) < 20:
        in_range = zs_all < 2000
        if int(in_range.sum()) < 20:
            return depth_mm

    if float(np.percentile(zs_all, 95) - np.percentile(zs_all, 5)) < 80.0:
        return depth_mm

    zs = zs_all[in_range]
    vx_r, vy_r = vx[in_range], vy[in_range]
    er = cv2.erode(mc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    w_pt = 1.0 + 0.75 * er[vy_r, vx_r].astype(np.float32)
    if ref_z_mm is not None:
        w_pt = w_pt * np.where(np.abs(zs - ref_z_mm) <= 190.0, 2.4, 1.0).astype(np.float32)

    order = np.argsort(zs, kind="mergesort")
    zs_s = zs[order]
    w_s = w_pt[order]
    csum = np.concatenate(([0.0], np.cumsum(w_s, dtype=np.float64)))
    hi_idx = np.searchsorted(zs_s, zs_s + 56, side="right")
    win_scores = csum[hi_idx] - csum[: len(zs_s)]
    best_i = int(np.argmax(win_scores))
    dom_med = float(np.median(zs_s[best_i : hi_idx[best_i]]))

    cleaned = None
    far_wall = (~in_range) | (zs_all > dom_med + 380.0)
    if dom_med < 1450.0 and np.any(far_wall):
        gap_cnt = int(((zs_all > dom_med + 140.0) & (zs_all <= dom_med + 320.0)).sum())
        if gap_cnt <= max(3, int(0.03 * len(zs_all))):
            cleaned = depth_mm.copy()
            cleaned[y0 + vy[far_wall], x0 + vx[far_wall]] = 0

    if far_wall_only:
        return depth_mm if cleaned is None else cleaned

    ext_ring = (~mc) & (dc > 100) & (cv2.dilate(mc.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0)
    if not np.any(ext_ring):
        return depth_mm if cleaned is None else cleaned
    ey, ex = np.nonzero(ext_ring)
    ez = np.rint(dc[ey, ex]).astype(np.int32)
    if len(ex) > 320:
        step_e = np.linspace(0, len(ex) - 1, 320, dtype=int)
        ex, ey, ez = ex[step_e], ey[step_e], ez[step_e]

    for side in (-1, +1):
        collar = ((side * (zs - dom_med)) > 32.0) & ((side * (zs - dom_med)) < 58.0)
        far_out = (side * (zs - dom_med)) >= 58.0
        n_out = int(far_out.sum())
        max_frac = 0.24 if side == -1 else 0.48
        if n_out < 8 or n_out >= max_frac * len(zs):
            continue
        if int(collar.sum()) > 0.06 * len(zs):
            continue
        idx_out = np.flatnonzero(far_out)
        sub_o = (
            idx_out[np.linspace(0, len(idx_out) - 1, 320, dtype=int)]
            if len(idx_out) > 320
            else idx_out
        )
        gx, gy, gz = vx_r[sub_o], vy_r[sub_o], zs[sub_o]
        near_space = ((gx[:, None] - ex[None, :]) ** 2 + (gy[:, None] - ey[None, :]) ** 2) <= 100
        near_z = np.abs(gz[:, None] - ez[None, :]) <= 16
        if float(np.any(near_space & near_z, axis=1).mean()) >= 0.65:
            if cleaned is None:
                cleaned = depth_mm.copy()
            cleaned[y0 + vy_r[idx_out], x0 + vx_r[idx_out]] = 0
    return depth_mm if cleaned is None else cleaned


def has_observed_boundary(
    rgb: np.ndarray | None, mask_u8: np.ndarray, depth_m: np.ndarray
) -> bool:
    """Require real depth/color boundary contrast for tiny (<160px) low-corner patches."""
    if int(mask_u8.sum()) >= 160:
        return True
    contour = (mask_u8 > 0) & (cv2.erode(mask_u8, np.ones((3, 3), np.uint8)) == 0)
    cy, cx = np.nonzero(contour & np.isfinite(depth_m) & (depth_m > 0.1))
    if len(cx) < 4:
        return False
    blur = cv2.GaussianBlur(mask_u8.astype(np.float32), (7, 7), 1.4)
    oy, ox = np.gradient(blur)
    nx, ny = -ox[cy, cx], -oy[cy, cx]
    inv = 1.0 / np.maximum(1e-6, np.hypot(nx, ny))
    nx, ny = nx * inv, ny * inv
    h, w = mask_u8.shape
    ex = np.rint(cx + nx * 4.0).astype(int).clip(0, w - 1)
    ey = np.rint(cy + ny * 4.0).astype(int).clip(0, h - 1)
    zin = depth_m[cy, cx]
    zout = depth_m[ey, ex]
    depth_sep = (zout > 0.1) & (zout > zin + 0.018)
    if rgb is not None:
        cdiff = np.linalg.norm(
            rgb[cy, cx].astype(np.float32) - rgb[ey, ex].astype(np.float32), axis=1
        )
        distinct = (mask_u8[ey, ex] == 0) & (depth_sep | (cdiff > 18.0))
    else:
        distinct = (mask_u8[ey, ex] == 0) & depth_sep
    return int(distinct.sum()) >= 4


def distributed_features_raw(
    gray: np.ndarray, mask_u8: np.ndarray, depth_m: np.ndarray
) -> np.ndarray | None:
    """Select spatially separated Eigen-corner features across a 4x4 grid on raw foreground depth."""
    support = np.asarray(
        (mask_u8 > 0) & np.isfinite(depth_m) & (depth_m > 0.1) & (depth_m < 2.0), np.uint8
    )
    x, y, width, height = cv2.boundingRect(support)
    if width < 3 or height < 3:
        return None
    left, top = max(0, x - 3), max(0, y - 3)
    crop = gray[top : y + height + 3, left : x + width + 3]
    response = cv2.cornerMinEigenVal(crop, 3)[
        y - top : y - top + height, x - left : x - left + width
    ]
    usable = support[y : y + height, x : x + width] > 0
    strength = response[usable]
    if not len(strength) or strength.max() <= 1e-5:
        return None
    v, u = np.nonzero(usable & (response >= max(1e-5, 0.01 * strength.max())))
    if len(u) < 6:
        return None
    cells = np.minimum(3, 4 * v // height) * 4 + np.minimum(3, 4 * u // width)
    order = np.argsort(-response[v, u], kind="stable")
    occupied, selected = set(), []
    for pass_id in (0, 1):
        for i in order:
            cell = int(cells[i])
            if pass_id == 0 and cell in occupied:
                continue
            point = np.array([x + u[i], y + v[i]], dtype=np.float32)
            if all(np.linalg.norm(point - other) >= 3.0 for other in selected):
                selected.append(point)
                occupied.add(cell)
                if len(selected) >= 24:
                    break
        if len(selected) >= 12:
            break
    if len(selected) < 6:
        return None
    xy = np.asarray(selected, np.float32)
    if np.linalg.eigvalsh(np.cov(xy.T))[0] < 1.0:
        return None
    return xy


def sample_surface_rgb(
    rgb: np.ndarray | None,
    gray: np.ndarray,
    mask_u8: np.ndarray,
    depth_m: np.ndarray,
    k: np.ndarray,
    pose: np.ndarray,
    *,
    bbox: tuple[int, int, int, int] | None = None,
    erode_interior: bool = False,
):
    """Build (dense_pair, rgb_samples_f32) on an even-aligned ROI crop with 1px fallback for tiny patches."""
    bx, by, bw, bh = cv2.boundingRect(mask_u8) if bbox is None else bbox
    if bw == 0 or bh == 0:
        return (np.empty((0, 3), np.float64), np.empty((0, 4), np.float32)), np.empty((0, 3), np.float32)
    h, w = gray.shape
    x0, y0 = max(0, (bx - 4) & ~1), max(0, (by - 4) & ~1)
    x1, y1 = min(w, bx + bw + 5), min(h, by + bh + 5)
    g_roi = gray[y0:y1, x0:x1]
    m_roi = mask_u8[y0:y1, x0:x1]
    raw_d_roi = depth_m[y0:y1, x0:x1]
    if erode_interior:
        er_roi = cv2.erode(m_roi, np.ones((3, 3), np.uint8))
        valid_er = er_roi & ((raw_d_roi > 100) if raw_d_roi.dtype == np.uint16 else (raw_d_roi > 0.1))
        if int(valid_er.sum()) >= 35:
            m_roi = er_roi
    k_roi = k.copy()
    k_roi[0, 2] -= x0
    k_roi[1, 2] -= y0
    step_scale = 2 if bw * bh > 28000 else 1
    if step_scale == 2:
        g_roi = g_roi[::2, ::2]
        m_roi = m_roi[::2, ::2]
        raw_d_roi = raw_d_roi[::2, ::2]
        k_roi[:2] *= 0.5
    d_roi = raw_d_roi * 0.001 if raw_d_roi.dtype == np.uint16 else raw_d_roi

    d_samp = samples(g_roi, m_roi, d_roi, k_roi, pose)
    pts, aux = d_samp
    if len(pts) < 35:
        ys, xs = np.nonzero(
            (m_roi > 0) & np.isfinite(d_roi) & (d_roi > 0.1) & (d_roi < 2.0)
        )
        if len(xs) >= 20:
            uv = np.column_stack((xs, ys))
            pts = transform(lift(uv, d_roi[ys, xs], k_roi), np.linalg.inv(pose))
            col = appearance(g_roi)[ys, xs].astype(np.float32)
            aux = np.ascontiguousarray(
                np.column_stack((col, np.zeros((len(col), 3), np.float32))), np.float32
            )
            pts.setflags(write=False)
            aux.setflags(write=False)
            d_samp = (pts, aux)
            if rgb is not None:
                rgb_s = np.ascontiguousarray(
                    rgb[y0 + step_scale * ys, x0 + step_scale * xs], dtype=np.float32
                )
            else:
                g_px = g_roi[ys, xs].astype(np.float32)
                rgb_s = np.ascontiguousarray(np.column_stack((g_px, g_px, g_px)), dtype=np.float32)
            return d_samp, rgb_s
    if len(pts) == 0:
        return d_samp, np.empty((0, 3), np.float32)
    cam_pts = transform(pts, pose)
    uv = np.rint(
        cam_pts[:, :2] / np.maximum(0.02, cam_pts[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
    ).astype(int)
    uc, vc = uv[:, 0].clip(0, w - 1), uv[:, 1].clip(0, h - 1)
    if rgb is not None:
        rgb_s = np.ascontiguousarray(rgb[vc, uc], dtype=np.float32)
    else:
        g_px = gray[vc, uc].astype(np.float32)
        rgb_s = np.ascontiguousarray(np.column_stack((g_px, g_px, g_px)), dtype=np.float32)
    return d_samp, rgb_s


def distributed_measured_view(
    image: np.ndarray,
    rgb: np.ndarray | None,
    raw_mask: np.ndarray,
    raw_depth_m: np.ndarray,
    k: np.ndarray,
    pose: np.ndarray,
) -> View | None:
    """Create a View on dense small/low-corner objects where masked_corners returned <6 corners."""
    mask_px = int((raw_mask > 0).sum())
    valid_d = (raw_mask > 0) & np.isfinite(raw_depth_m) & (raw_depth_m > 0.1) & (raw_depth_m < 2.0)
    pos_px = int(valid_d.sum())
    if mask_px < 20 or pos_px < 24:
        return None
    num_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(valid_d.astype(np.uint8), connectivity=8)
    max_cc = int(cc_stats[1:, cv2.CC_STAT_AREA].max()) if num_cc > 1 else 0
    if max_cc < 20 or (pos_px < int(0.18 * mask_px) and max_cc < 60):
        return None
    if not has_observed_boundary(rgb, raw_mask, raw_depth_m):
        return None
    uv = distributed_features_raw(image, raw_mask, raw_depth_m)
    if uv is None:
        return None
    x, y = np.rint(uv).astype(int).T
    xyz = lift(uv, raw_depth_m[y, x], k)
    view = View(image, uv, transform(xyz, np.linalg.inv(pose)), pose)
    view.intrinsics = k.copy()
    er = cv2.erode(raw_mask, np.ones((3, 3), np.uint8))
    use_m = er if int((er & (raw_depth_m > 0.1)).sum()) >= 30 else raw_mask
    view.dense, _ = sample_surface_rgb(rgb, image, use_m, raw_depth_m, k, pose)
    if len(view.dense[0]) < 20:
        return None
    view.raw = (image, raw_mask, raw_depth_m)
    return view


def mask_2d_elongation(mask_u8: np.ndarray) -> float:
    ys, xs = np.nonzero(mask_u8 > 0)
    if len(xs) < 12:
        return 1.0
    pts2 = np.column_stack((xs, ys)).astype(np.float64)
    sv2 = np.linalg.svd(pts2 - pts2.mean(0), compute_uv=False)
    return float(sv2[0] / max(1.0, sv2[1]))


def verify_static_camera_bg(
    g0: np.ndarray,
    d0_mm: np.ndarray,
    bg0: np.ndarray | None,
    gray: np.ndarray,
    raw_depth_mm: np.ndarray,
    excl_mask: np.ndarray,
) -> bool:
    """Confirm stationary camera on >=35 background RGB-D features outside excl_mask."""
    if bg0 is None or len(bg0) < 40:
        return False
    opts = dict(winSize=(15, 15), maxLevel=2)
    bg1, fw_b, _ = cv2.calcOpticalFlowPyrLK(g0, gray, bg0, None, **opts)
    bg_bk, rv_b, _ = cv2.calcOpticalFlowPyrLK(gray, g0, bg1, None, **opts)
    h, w = gray.shape
    bx, by = np.rint(bg1).astype(int).T
    ok_b = (
        (fw_b.ravel() > 0)
        & (rv_b.ravel() > 0)
        & (np.linalg.norm(bg_bk - bg0, axis=1) < 0.85)
        & (bx >= 0)
        & (bx < w)
        & (by >= 0)
        & (by < h)
    )
    bxc, byc = bx.clip(0, w - 1), by.clip(0, h - 1)
    bx0_r, by0_r = np.rint(bg0).astype(int).T
    bx0, by0 = bx0_r.clip(0, w - 1), by0_r.clip(0, h - 1)
    ok_b &= (excl_mask[byc, bxc] == 0) & (raw_depth_mm[byc, bxc] > 150)
    if int(ok_b.sum()) < 35:
        return False
    bg_shift = float(np.median(np.linalg.norm(bg1[ok_b] - bg0[ok_b], axis=1)))
    bg_dz = float(
        np.median(
            np.abs(
                raw_depth_mm[byc[ok_b], bxc[ok_b]].astype(float)
                - d0_mm[by0[ok_b], bx0[ok_b]].astype(float)
            )
        )
    )
    return bg_shift <= 0.45 and bg_dz <= 4.5


class StaticZeroDepthWitness:
    """Pure-sensor stationary tabletop witness when foreground depth is 0 across Frame 0..t on a static camera."""

    def __init__(self):
        self.ref = None

    def try_step(
        self,
        gray: np.ndarray,
        mask_u8: np.ndarray,
        raw_depth_mm: np.ndarray,
        k: np.ndarray,
    ) -> np.ndarray | None:
        m_px = int(mask_u8.sum())
        h, w = mask_u8.shape
        if m_px < 150 or m_px > int(0.25 * h * w):
            return None
        fg_valid = int(((mask_u8 > 0) & (raw_depth_mm > 100)).sum())
        if self.ref is None:
            if fg_valid > 0:
                return None
            c_fg = cv2.goodFeaturesToTrack(gray, 48, 0.003, 4, mask=mask_u8)
            if c_fg is None or len(c_fg) < 6:
                return None
            dil95 = cv2.dilate(mask_u8, np.ones((95, 95), np.uint8))
            dil5 = cv2.dilate(mask_u8, np.ones((5, 5), np.uint8))
            ring = (dil95 > 0) & (dil5 == 0) & (raw_depth_mm > 150) & (raw_depth_mm < 2200)
            ry, rx = np.nonzero(ring)
            if len(rx) < 120:
                return None
            if len(rx) > 400:
                sub = np.linspace(0, len(rx) - 1, 400, dtype=int)
                rx, ry = rx[sub], ry[sub]
            rpts = lift(np.column_stack((rx, ry)), raw_depth_mm[ry, rx] * 0.001, k)
            rng = np.random.default_rng(0)
            best_in = np.zeros(len(rpts), bool)
            for _ in range(50):
                ids = rng.choice(len(rpts), 3, replace=False)
                nc = np.cross(rpts[ids[1]] - rpts[ids[0]], rpts[ids[2]] - rpts[ids[0]])
                ln = float(np.linalg.norm(nc))
                if ln < 1e-6:
                    continue
                nc /= ln
                inl = np.abs((rpts - rpts[ids[0]]) @ nc) < 0.008
                if inl.sum() > best_in.sum():
                    best_in = inl
            if float(best_in.mean()) < 0.50:
                return None
            z_plane_mm = float(np.median(raw_depth_mm[ry[best_in], rx[best_in]]))
            bg_mask = ((dil5 == 0) & (raw_depth_mm > 150) & (raw_depth_mm < 3000)).astype(np.uint8)
            c_bg = cv2.goodFeaturesToTrack(gray, 160, 0.01, 10, mask=bg_mask)
            if c_bg is None or len(c_bg) < 50:
                return None
            self.ref = (
                gray.copy(),
                mask_u8.copy(),
                raw_depth_mm.copy(),
                c_fg[:, 0],
                c_bg[:, 0],
                z_plane_mm,
            )
            return np.eye(4)

        g0, m0, d0, fg0, bg0, z_plane_mm = self.ref
        excl = cv2.dilate((m0 | mask_u8), np.ones((15, 15), np.uint8))
        if not verify_static_camera_bg(g0, d0, bg0, gray, raw_depth_mm, excl):
            return None
        inter = int((m0 & mask_u8).sum())
        union = int((m0 | mask_u8).sum())
        if inter / max(1, union) < 0.80:
            return None
        dil5 = cv2.dilate(mask_u8, np.ones((5, 5), np.uint8))
        closer = (dil5 > 0) & (raw_depth_mm > 100) & (raw_depth_mm < z_plane_mm - 30.0)
        if int(closer.sum()) > max(4, int(0.03 * m_px)):
            return None
        opts = dict(winSize=(15, 15), maxLevel=2)
        fg1, fw_f, _ = cv2.calcOpticalFlowPyrLK(g0, gray, fg0, None, **opts)
        fg_bk, rv_f, _ = cv2.calcOpticalFlowPyrLK(gray, g0, fg1, None, **opts)
        fx, fy = np.rint(fg1).astype(int).T
        ok_f = (
            (fw_f.ravel() > 0)
            & (rv_f.ravel() > 0)
            & (np.linalg.norm(fg_bk - fg0, axis=1) < 1.0)
            & (fx >= 0)
            & (fx < w)
            & (fy >= 0)
            & (fy < h)
        )
        ok_f &= mask_u8[fy.clip(0, h - 1), fx.clip(0, w - 1)] > 0
        if int(ok_f.sum()) < max(5, int(0.6 * len(fg0))):
            return None
        if float(np.median(np.linalg.norm(fg1[ok_f] - fg0[ok_f], axis=1))) > 0.65:
            return None
        ov = (m0 > 0) & (mask_u8 > 0)
        g_diff = gray[ov].astype(np.float32) - g0[ov].astype(np.float32)
        if float(np.median(np.abs(g_diff - np.median(g_diff)))) > 6.5:
            return None
        return np.eye(4)


def coarse_to_fine_icp(
    seed: np.ndarray,
    dense_views: list,
    gray: np.ndarray,
    mask_u8: np.ndarray,
    depth_m: np.ndarray,
    k: np.ndarray,
) -> np.ndarray:
    src, aux = (np.concatenate(v) for v in zip(*dense_views))
    if len(src) < 18:
        return seed
    if len(src) > 900:
        idx = (np.arange(900) * (len(src) / 900.0)).astype(int)
        src, aux = src[idx], aux[idx]
    ref_c = aux[:, 0]
    n_src = aux[:, 1:].astype(np.float64)
    has_ns = (n_src * n_src).sum(1) > 0.5
    h, w = gray.shape
    bx, by, bw, bh = cv2.boundingRect(mask_u8)
    if not bw:
        return seed
    top, left = max(0, by - 2), max(0, bx - 2)
    bottom, right = min(h, by + bh + 3), min(w, bx + bw + 3)
    intensity = appearance(gray[top:bottom, left:right])
    gy, gx = np.gradient(intensity)
    dy_d, dx_d = np.gradient(depth_m[top:bottom, left:right])
    dcrop = depth_m[top:bottom, left:right]
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    pose = seed.copy()
    for it, z_gate in enumerate((0.038, 0.030, 0.024, 0.018, 0.015, 0.013)):
        pts = transform(src, pose)
        uv = pts[:, :2] / np.maximum(0.02, pts[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
        x, y = np.floor(uv).astype(int).T
        valid = (x >= left + 1) & (y >= top + 1) & (x < right - 2) & (y < bottom - 2)
        xc, yc = x.clip(left + 1, right - 3), y.clip(top + 1, bottom - 3)
        valid &= mask_u8[yc, xc] > 0
        if valid.sum() < 16:
            break
        idv = np.flatnonzero(valid)
        lx, ly = xc[idv] - left, yc[idv] - top
        z0 = dcrop[ly, lx]
        dx, dy = dx_d[ly, lx], dy_d[ly, lx]
        ok = (z0 > 0.1) & (np.abs(pts[idv, 2] - z0) < z_gate) & (np.abs(dx) < 0.015) & (np.abs(dy) < 0.015)
        if ok.sum() < 16:
            break
        idv = idv[ok]
        lx, ly, z0, dx, dy = lx[ok], ly[ok], z0[ok], dx[ok], dy[ok]
        xv, yv = xc[idv], yc[idv]
        tnx = -dx * fx / z0
        tny = -dy * fy / z0
        tnz = 1.0 + ((xv - cx) * dx + (yv - cy) * dy) / z0
        inv_n = 1.0 / np.sqrt(tnx * tnx + tny * tny + tnz * tnz)
        ntx, nty, ntz = tnx * inv_n, tny * inv_n, tnz * inv_n
        nq = n_src[idv] @ pose[:3, :3].T
        has_n = has_ns[idv]
        ndot = nq[:, 0] * ntx + nq[:, 1] * nty + nq[:, 2] * ntz
        keep = (ntz > 0.20) & ((~has_n) | (ndot > 0.50))
        if keep.sum() < 16:
            break
        idv = idv[keep]
        lx, ly, z0, dx, dy = lx[keep], ly[keep], z0[keep], dx[keep], dy[keep]
        ntx, nty, ntz, has_n = ntx[keep], nty[keep], ntz[keep], has_n[keep]
        p, xy = pts[idv], uv[idv]
        ax, ay = (xy - np.column_stack((xc[idv], yc[idv]))).T
        c_obs = (1 - ay) * ((1 - ax) * intensity[ly, lx] + ax * intensity[ly, lx + 1]) + ay * (
            (1 - ax) * intensity[ly + 1, lx] + ax * intensity[ly + 1, lx + 1]
        )
        raw_dc = c_obs - ref_c[idv]
        med_dc = float(np.clip(np.median(raw_dc), -24.0, 24.0)) if len(raw_dc) >= 10 else 0.0
        res_c = (raw_dc - med_dc) / 10.0
        center = p.mean(0)
        pc = p - center
        jx = gx[ly, lx] * fx / p[:, 2]
        jy = gy[ly, lx] * fy / p[:, 2]
        jz = -(jx * p[:, 0] + jy * p[:, 1]) / p[:, 2]
        gc = np.column_stack((jx, jy, jz)) / 10.0
        jc = np.column_stack((_cross3(pc, gc), gc))
        wc = 1.0 / np.sqrt(1.0 + res_c * res_c)
        jacs = [wc[:, None] * jc]
        ress = [wc * res_c]
        if np.any(has_n):
            ntx_s, nty_s, ntz_s = ntx[has_n], nty[has_n], ntz[has_n]
            zt = z0[has_n] + dx[has_n] * ax[has_n] + dy[has_n] * ay[has_n]
            ptx = (xy[has_n, 0] - cx) / fx * zt
            pty = (xy[has_n, 1] - cy) / fy * zt
            ps = p[has_n]
            sigma_d = 0.005 if it < 3 else 0.0035
            res_d = (
                ntx_s * (ptx - ps[:, 0]) + nty_s * (pty - ps[:, 1]) + ntz_s * (zt - ps[:, 2])
            ) / sigma_d
            gd = np.column_stack((-ntx_s, -nty_s, -ntz_s)) / sigma_d
            jd = np.column_stack((_cross3(pc[has_n], gd), gd))
            wd = 1.0 / np.sqrt(1.0 + res_d * res_d)
            jacs.append(wd[:, None] * jd)
            ress.append(wd * res_d)
        jac = np.vstack(jacs)
        rhs = np.concatenate(ress)
        step = np.linalg.lstsq(jac, -rhs, rcond=1e-8)[0]
        rn, tn = float(np.linalg.norm(step[:3])), float(np.linalg.norm(step[3:]))
        max_r = 0.25 if it < 3 else 0.12
        max_t = 0.028 if it < 3 else 0.012
        if rn > max_r:
            step[:3] *= max_r / rn
        if tn > max_t:
            step[3:] *= max_t / tn
        rot = cv2.Rodrigues(step[:3])[0]
        delta = np.eye(4)
        delta[:3, :3], delta[:3, 3] = rot, center + step[3:] - rot @ center
        pose = delta @ pose
        if rn < 0.0005 and tn < 0.0001:
            break
    return pose


def lk_step_proposal(
    anchor_rec, gray: np.ndarray, mask_u8: np.ndarray, depth_m: np.ndarray, k: np.ndarray, velocity: np.ndarray
) -> np.ndarray | None:
    _, _, g0, m0, d0, p0, _, _, _ = anchor_rec
    if d0.dtype == np.uint16:
        d0 = d0 * 0.001
    er0 = cv2.erode(m0, np.ones((3, 3), np.uint8))
    er1 = cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
    if er0.sum() < 16 or er1.sum() < 16:
        return None
    v0_px = g0[m0 > 0].astype(np.float32)
    v1_px = gray[mask_u8 > 0].astype(np.float32)
    q25_0, med0, q75_0 = np.percentile(v0_px, [25, 50, 75])
    q25_1, med1, q75_1 = np.percentile(v1_px, [25, 50, 75])
    gain = float(np.clip((q75_1 - q25_1) / max(4.0, q75_0 - q25_0), 0.7, 1.8))
    g0_eq = np.clip(np.rint((g0.astype(np.float32) - med0) * gain + med1), 0, 255).astype(np.uint8)
    mg0 = np.where(m0 > 0, g0_eq, 128).astype(np.uint8)
    mg1 = np.where(mask_u8 > 0, gray, 128).astype(np.uint8)

    pts0 = distributed_features_raw(g0_eq, er0, d0)
    c0 = cv2.goodFeaturesToTrack(g0_eq, 180, 0.003, 3, mask=er0)
    if c0 is not None:
        pts0 = c0[:, 0] if pts0 is None else np.vstack((pts0, c0[:, 0]))
    if pts0 is None or len(pts0) < 8:
        return None
    x0, y0 = np.rint(pts0).astype(int).T
    d0_min = cv2.erode(d0.astype(np.float32), np.ones((3, 3), np.uint8))
    d0_max = cv2.dilate(d0.astype(np.float32), np.ones((3, 3), np.uint8))
    ok0 = (d0_min[y0, x0] > 0.1) & ((d0_max[y0, x0] - d0_min[y0, x0]) < 0.020)
    pts0 = pts0[ok0]
    if len(pts0) < 8:
        return None

    y_m0, x_m0 = np.nonzero(m0 > 0)
    y_m1, x_m1 = np.nonzero(mask_u8 > 0)
    shift2d = np.array(
        [np.median(x_m1) - np.median(x_m0), np.median(y_m1) - np.median(y_m0)], np.float32
    )

    x0i, y0i = np.rint(pts0).astype(int).T
    s3_all = lift(pts0, d0[y0i, x0i], k)
    pred3 = transform(s3_all, velocity)
    guess_vel = (
        pred3[:, :2] / np.maximum(0.05, pred3[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
    ).astype(np.float32)
    guess_box = (pts0 + shift2d).astype(np.float32)

    d1_min = cv2.erode(depth_m.astype(np.float32), np.ones((3, 3), np.uint8))
    d1_max = cv2.dilate(depth_m.astype(np.float32), np.ones((3, 3), np.uint8))
    h, w = gray.shape
    opts = dict(winSize=(19, 19), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)

    best_pose = None
    best_cnt = 0
    for g_img0, g_img1 in ((mg0, mg1), (g0_eq, gray)):
        for guess in (guess_vel, guess_box):
            dst, fw, _ = cv2.calcOpticalFlowPyrLK(g_img0, g_img1, pts0, guess.copy(), **opts)
            bk, rv, _ = cv2.calcOpticalFlowPyrLK(g_img1, g_img0, dst, pts0.copy(), **opts)
            u1, v1 = np.rint(dst).astype(int).T
            keep = (fw.ravel() > 0) & (rv.ravel() > 0) & (np.linalg.norm(bk - pts0, axis=1) < 1.3)
            keep &= (u1 >= 1) & (u1 < w - 1) & (v1 >= 1) & (v1 < h - 1)
            uc, vc = u1.clip(0, w - 1), v1.clip(0, h - 1)
            keep &= (er1[vc, uc] > 0) & (d1_min[vc, uc] > 0.1) & ((d1_max[vc, uc] - d1_min[vc, uc]) < 0.022)
            if keep.sum() < 8:
                continue
            a = s3_all[keep]
            b = lift(dst[keep], depth_m[vc[keep], uc[keep]], k)
            tol = 0.008 + 0.003 * float(np.median(b[:, 2])) ** 2
            rng = np.random.default_rng(0)
            best_in = np.zeros(len(a), bool)
            for _ in range(80):
                ids = rng.choice(len(a), 3, replace=False)
                if np.linalg.norm(np.cross(a[ids[1]] - a[ids[0]], a[ids[2]] - a[ids[0]])) < tol * tol:
                    continue
                cand = rigid(a[ids], b[ids])
                inl = np.linalg.norm(transform(a, cand) - b, axis=1) < tol
                if inl.sum() > best_in.sum():
                    best_in = inl
            if best_in.sum() >= max(8, int(0.50 * len(a))) and best_in.sum() > best_cnt:
                sv = np.linalg.svd(a[best_in] - a[best_in].mean(0), compute_uv=False)
                if sv[1] >= 0.005:
                    delta = rigid(a[best_in], b[best_in])
                    best_cnt = int(best_in.sum())
                    best_pose = delta @ p0
    return best_pose


def _build_tabletop_planar_prior(
    gray0: np.ndarray, mask0: np.ndarray, clean_d0_m: np.ndarray, raw_d0_mm: np.ndarray, k: np.ndarray, p0: np.ndarray
) -> dict | None:
    """Complete Frame-0 3D planar silhouette when a thin flat object lies on a observed tabletop at grazing/partial depth."""
    ym, xm = np.nonzero(mask0 > 0)
    yc, xc = np.nonzero((mask0 > 0) & (clean_d0_m > 0.1) & (clean_d0_m < 1.8))
    if len(xm) < 120 or len(xc) < 30:
        return None
    bx, by, bw, bh = cv2.boundingRect(mask0)
    partial_or_grazing = (len(xc) < 0.65 * len(xm)) or (min(bw, bh) <= 20)
    if not partial_or_grazing:
        return None
    zc0 = clean_d0_m[yc, xc]
    z_med0 = float(np.median(zc0))
    dom_sel = np.abs(zc0 - z_med0) < 0.045
    if int(dom_sel.sum()) < 24:
        return None
    z_dom = float(np.median(zc0[dom_sel]))
    pc0_dom = lift(np.column_stack((xc[dom_sel], yc[dom_sel])), zc0[dom_sel], k)
    p_anchor = np.median(pc0_dom, axis=0)

    dil81 = cv2.dilate(mask0, np.ones((81, 81), np.uint8))
    dil7 = cv2.dilate(mask0, np.ones((7, 7), np.uint8))
    z_lo_mm = max(150, int((z_dom - 0.14) * 1000.0))
    z_hi_mm = int((z_dom + 0.16) * 1000.0)
    ty, tx = np.nonzero((dil81 > 0) & (dil7 == 0) & (raw_d0_mm > z_lo_mm) & (raw_d0_mm < z_hi_mm))
    if len(tx) < 120:
        return None
    if len(tx) > 480:
        sub = np.linspace(0, len(tx) - 1, 480, dtype=int)
        tx, ty = tx[sub], ty[sub]
    tpts = lift(np.column_stack((tx, ty)), raw_d0_mm[ty, tx] * 0.001, k)
    rng = np.random.default_rng(0)
    best_in = np.zeros(len(tpts), bool)
    for _ in range(60):
        ids = rng.choice(len(tpts), 3, replace=False)
        nc = np.cross(tpts[ids[1]] - tpts[ids[0]], tpts[ids[2]] - tpts[ids[0]])
        ln = float(np.linalg.norm(nc))
        if ln < 1e-6:
            continue
        nc /= ln
        inl = np.abs((tpts - tpts[ids[0]]) @ nc) < 0.0055
        if inl.sum() > best_in.sum():
            best_in = inl
    if float(best_in.mean()) < 0.45:
        return None
    p_tab = tpts[best_in].mean(0)
    _, _, vtt = np.linalg.svd(tpts[best_in] - p_tab, full_matrices=False)
    n_tab = vtt[2]
    if float(n_tab @ p_anchor) > 0:
        n_tab = -n_tab
    heights = (pc0_dom - p_tab) @ n_tab
    h_med = float(np.median(heights))
    if h_med < -0.006 or h_med > 0.024 or float(np.std(heights)) > 0.014:
        return None

    p_plane = p_tab + max(0.003, h_med) * n_tab
    rays = np.column_stack(((xm - k[0, 2]) / k[0, 0], (ym - k[1, 2]) / k[1, 1], np.ones(len(xm))))
    denom = rays @ n_tab
    denom = np.where(np.abs(denom) < 0.08, np.copysign(0.08, denom), denom)
    s_ray = np.clip((p_plane @ n_tab) / denom, z_dom - 0.065, z_dom + 0.085)
    full_cam = rays * s_ray[:, None]
    c0_cam = full_cam.mean(0)
    _, sv0, vt0 = np.linalg.svd(full_cam - c0_cam, full_matrices=False)
    if sv0[0] < 1.35 * max(1e-5, sv0[1]):
        return None
    u0 = vt0[0]
    s0 = (full_cam - c0_cam) @ u0
    g0_m = gray0[ym, xm].astype(np.float32)
    b_hi = float(np.median(g0_m[s0 >= np.percentile(s0, 70)]))
    b_lo = float(np.median(g0_m[s0 <= np.percentile(s0, 30)]))
    b_contrast = abs(b_hi - b_lo)
    if b_hi < b_lo:
        u0 = -u0
        s0 = -s0

    inv_p0 = np.linalg.inv(p0)
    c0_obj = transform(c0_cam[None], inv_p0)[0]
    pos_tip_obj = transform(np.median(full_cam[s0 >= np.percentile(s0, 96)], axis=0)[None], inv_p0)[0]
    neg_tip_obj = transform(np.median(full_cam[s0 <= np.percentile(s0, 4)], axis=0)[None], inv_p0)[0]

    occl_fracs = {}
    for sgn_e, sel_e in ((+1, s0 >= np.percentile(s0, 88)), (-1, s0 <= np.percentile(s0, 12))):
        em = np.zeros_like(mask0)
        em[ym[sel_e], xm[sel_e]] = 1
        ring_e = (cv2.dilate(em, np.ones((15, 15), np.uint8)) > 0) & (mask0 == 0) & (raw_d0_mm > 100)
        ez = raw_d0_mm[ring_e] * 0.001
        occl_fracs[sgn_e] = float((ez < z_dom - 0.030).mean()) if len(ez) >= 20 else 0.0

    return dict(
        c0_obj=c0_obj,
        pos_tip_obj=pos_tip_obj,
        neg_tip_obj=neg_tip_obj,
        u0_cam=u0,
        n0_cam=n_tab,
        b_contrast=b_contrast,
        occl_pos=occl_fracs[+1],
        occl_neg=occl_fracs[-1],
        full_obj=transform(full_cam[:: max(1, len(full_cam) // 350)], inv_p0),
    )


def _try_cylindrical_cap_reacquire(
    origin_rec, gray: np.ndarray, mask_u8: np.ndarray, clean_depth_m: np.ndarray, k: np.ndarray, cur_pack, eval_fn
) -> np.ndarray | None:
    _, _, g0_img, m0, d0, p0, d_samp0, rgb_s0, _ = origin_rec
    if mask_2d_elongation(m0) < 3.5 or mask_2d_elongation(mask_u8) < 2.2:
        return None
    y0, x0 = np.nonzero((m0 > 0) & (d0 > 0.1) & (d0 < 2.0))
    yi, xi = np.nonzero((mask_u8 > 0) & (clean_depth_m > 0.1) & (clean_depth_m < 2.0))
    if len(x0) < 120 or len(xi) < 60:
        return None
    pts0 = transform(lift(np.column_stack((x0, y0)), d0[y0, x0], k), np.linalg.inv(p0))
    c0 = np.median(pts0, axis=0)
    _, sv0, vt0 = np.linalg.svd(pts0 - c0, full_matrices=False)
    if sv0[0] / max(1e-5, sv0[1]) < 2.4:
        return None
    ax0 = vt0[0]
    g0 = g0_img[y0, x0].astype(np.float32)
    s0 = (pts0 - c0) @ ax0
    g0_hi = float(np.median(g0[s0 >= np.percentile(s0, 70)]))
    g0_lo = float(np.median(g0[s0 <= np.percentile(s0, 30)]))
    if abs(g0_hi - g0_lo) < 35.0:
        return None
    if g0_hi > g0_lo:
        ax0 = -ax0

    ptsi_all = lift(np.column_stack((xi, yi)), clean_depth_m[yi, xi], k)
    ci0 = np.median(ptsi_all, axis=0)
    keep_i = np.linalg.norm(ptsi_all - ci0, axis=1) < 0.12
    if int(keep_i.sum()) < 55:
        return None
    ptsi = ptsi_all[keep_i]
    gi = gray[yi[keep_i], xi[keep_i]].astype(np.float32)
    ci = np.median(ptsi, axis=0)
    _, svi, vti = np.linalg.svd(ptsi - ci, full_matrices=False)
    std_i = svi / math.sqrt(len(ptsi))
    if svi[0] / max(1e-5, svi[1]) < 2.2 or std_i[1] > 0.0115 or std_i[1] > 2.3 * max(1e-4, std_i[2]):
        return None
    axi = vti[0]
    si = (ptsi - ci) @ axi
    gi_hi = float(np.median(gi[si >= np.percentile(si, 70)]))
    gi_lo = float(np.median(gi[si <= np.percentile(si, 30)]))
    if abs(gi_hi - gi_lo) < 34.0:
        return None
    if gi_hi > gi_lo:
        axi = -axi

    ax0_cam = p0[:3, :3] @ ax0
    cv_n = float(ax0_cam @ axi)
    if abs(cv_n) > math.cos(math.radians(44.0)):
        return None
    v = np.cross(ax0_cam, axi)
    sv_n = float(np.linalg.norm(v))
    if sv_n < 1e-6:
        r_base = np.eye(3) if cv_n > 0 else cv2.Rodrigues(math.pi * vti[1])[0]
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        r_base = np.eye(3) + vx + (vx @ vx) * ((1.0 - cv_n) / (sv_n * sv_n))

    r_lifted = (cv2.Rodrigues(math.pi * axi)[0] @ r_base) @ p0[:3, :3]
    er_m = cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
    use_m = er_m if int((er_m & (clean_depth_m > 0.1)).sum()) >= 35 else mask_u8
    t_seed = np.eye(4)
    t_seed[:3, :3] = r_lifted
    t_seed[:3, 3] = ci - r_lifted @ c0
    refined = coarse_to_fine_icp(t_seed, [d_samp0], gray, use_m, clean_depth_m, k)
    if abs(float((refined[:3, :3] @ ax0) @ axi)) < math.cos(math.radians(24.0)):
        return None
    st = eval_fn(d_samp0[0], rgb_s0, refined[None].astype(np.float32), cur_pack)[0]
    if st[0] >= 25.0 and (st[1] / max(1.0, st[0])) <= 0.12 and st[3] >= 32.0:
        return refined
    q0 = transform(d_samp0[0], refined)
    uv0 = np.rint(q0[:, :2] / np.maximum(0.05, q0[:, 2:]) * k.diagonal()[:2] + k[:2, 2]).astype(int)
    h, w = mask_u8.shape
    ok0 = (uv0[:, 0] >= 0) & (uv0[:, 0] < w) & (uv0[:, 1] >= 0) & (uv0[:, 1] < h)
    if ok0.any():
        dil7 = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8))
        in_sil = float((dil7[uv0[ok0, 1], uv0[ok0, 0]] > 0).mean())
        n_ref = max(1.0, float(len(d_samp0[0])))
        if (
            in_sil >= 0.65
            and st[0] >= 25.0
            and (st[2] / n_ref) <= 0.06
            and (st[1] / max(1.0, st[0])) <= 0.55
            and st[3] >= 22.0
        ):
            return refined
    return None


def _try_planar_lift_reacquire(
    origin_rec,
    last_anc,
    planar_prior: dict | None,
    gray: np.ndarray,
    mask_u8: np.ndarray,
    clean_depth_m: np.ndarray,
    k: np.ndarray,
    cur_pack,
    eval_fn,
) -> np.ndarray | None:
    _, _, _, m0, _, p0, d_samp0, rgb_s0, _ = origin_rec
    p_prev = last_anc[5] if last_anc is not None else p0
    if mask_2d_elongation(m0) < 1.55 or (len(d_samp0[0]) < 35 and planar_prior is None):
        return None
    er_m = cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
    use_m = er_m if int((er_m & (clean_depth_m > 0.1)).sum()) >= 60 else mask_u8
    yi, xi = np.nonzero((use_m > 0) & (clean_depth_m > 0.1) & (clean_depth_m < 1.6))
    min_px = 750 if planar_prior is not None else 450
    if len(xi) < min_px:
        return None
    if planar_prior is not None and len(xi) < 0.42 * int(mask_u8.sum()):
        return None
    ptsi_all = lift(np.column_stack((xi, yi)), clean_depth_m[yi, xi], k)
    ci0 = np.median(ptsi_all, axis=0)
    keep_i = np.linalg.norm(ptsi_all - ci0, axis=1) < 0.14
    ptsi = ptsi_all[keep_i]
    if len(ptsi) < int(0.8 * min_px):
        return None
    ci = ptsi.mean(0)
    _, sv_i, vt_i = np.linalg.svd(ptsi - ci, full_matrices=False)
    std_i = sv_i / math.sqrt(len(ptsi))
    if planar_prior is not None:
        if std_i[1] < 0.0120 or std_i[2] > 0.0068 or std_i[1] < 2.2 * max(1e-4, std_i[2]) or std_i[0] < 1.20 * std_i[1]:
            return None
    else:
        if std_i[1] < 0.0095 or std_i[2] > 0.0110 or std_i[1] < 1.75 * std_i[2] or std_i[0] < 1.25 * std_i[1]:
            return None

    if planar_prior is not None:
        u0 = planar_prior["u0_cam"]
        n0 = planar_prior["n0_cam"]
        c0_obj = planar_prior["c0_obj"]
        sil_pts_obj = planar_prior["full_obj"]
        ui, ni = vt_i[0], vt_i[2]
        if float(ni @ n0) < 0:
            ni = -ni
        u_prev = (p_prev[:3, :3] @ p0[:3, :3].T) @ u0
        used_brightness_pol = False
        if planar_prior["b_contrast"] >= 20.0:
            si_raw = (ptsi - ci) @ ui
            gi = gray[yi[keep_i], xi[keep_i]].astype(np.float32)
            bi_hi = float(np.median(gi[si_raw >= np.percentile(si_raw, 70)]))
            bi_lo = float(np.median(gi[si_raw <= np.percentile(si_raw, 30)]))
            if abs(bi_hi - bi_lo) >= 18.0:
                used_brightness_pol = True
                if bi_hi < bi_lo:
                    ui = -ui
        if not used_brightness_pol and float(ui @ u_prev) < 0:
            ui = -ui
        r0_t = np.column_stack((u0, np.cross(n0, u0), n0))
        ri_t = np.column_stack((ui, np.cross(ni, ui), ni))
        r_est = (ri_t @ r0_t.T) @ p0[:3, :3]
        t_vec = ci - r_est @ c0_obj
        if planar_prior["occl_pos"] >= 0.50 and planar_prior["occl_neg"] <= 0.25:
            si = (ptsi - ci) @ ui
            pi_pos = np.median(ptsi[si >= np.percentile(si, 96)], axis=0)
            t_vec = pi_pos - r_est @ planar_prior["pos_tip_obj"]
        elif planar_prior["occl_neg"] >= 0.50 and planar_prior["occl_pos"] <= 0.25:
            si = (ptsi - ci) @ ui
            pi_neg = np.median(ptsi[si <= np.percentile(si, 4)], axis=0)
            t_vec = pi_neg - r_est @ planar_prior["neg_tip_obj"]
        ref = np.eye(4)
        ref[:3, :3] = r_est
        ref[:3, 3] = t_vec
        q0 = transform(sil_pts_obj, ref)
        uv0 = np.rint(q0[:, :2] / np.maximum(0.05, q0[:, 2:]) * k.diagonal()[:2] + k[:2, 2]).astype(int)
        h, w = mask_u8.shape
        ok0 = (uv0[:, 0] >= 0) & (uv0[:, 0] < w) & (uv0[:, 1] >= 0) & (uv0[:, 1] < h)
        if not ok0.any():
            return None
        dil7 = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8))
        in_sil = float((dil7[uv0[ok0, 1], uv0[ok0, 0]] > 0).mean())
        return ref if in_sil >= 0.62 else None

    pts0_cam = transform(d_samp0[0], p0)
    c0_cam = pts0_cam.mean(0)
    _, sv_0, vt0 = np.linalg.svd(pts0_cam - c0_cam, full_matrices=False)
    std_0 = sv_0 / math.sqrt(len(pts0_cam))
    if std_0[2] > 0.012 or std_0[1] < 1.5 * max(1e-4, std_0[2]):
        return None
    u0, n0 = vt0[0], vt0[2]
    if float(n0 @ c0_cam) > 0:
        n0 = -n0
    c0_obj = d_samp0[0].mean(0)
    u_prev = (p_prev[:3, :3] @ p0[:3, :3].T) @ u0
    r0_t = np.column_stack((u0, np.cross(n0, u0), n0))
    n_ref0 = max(1.0, float(len(d_samp0[0])))
    dil7 = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8))
    h, w = mask_u8.shape

    # Test world-up normal sign when away from vertical, or all 4 (±u, ±n) near vertical tilt
    ui_def, ni_def = vt_i[0], vt_i[2]
    if float(ni_def @ n0) < 0:
        ni_def = -ni_def
    if float(ui_def @ u_prev) < 0:
        ui_def = -ui_def
    pairs = [(ui_def, ni_def)]
    if abs(float(vt_i[2] @ n0)) < 0.40:
        for su in (+1.0, -1.0):
            for sn in (+1.0, -1.0):
                u_c, n_c = su * vt_i[0], sn * vt_i[2]
                if not (np.allclose(u_c, ui_def) and np.allclose(n_c, ni_def)):
                    pairs.append((u_c, n_c))

    best_ref = None
    best_score = -1e9
    for u_c, n_c in pairs:
        ri_t = np.column_stack((u_c, np.cross(n_c, u_c), n_c))
        r_est = (ri_t @ r0_t.T) @ p0[:3, :3]
        t_seed = np.eye(4)
        t_seed[:3, :3] = r_est
        t_seed[:3, 3] = ci - r_est @ c0_obj
        ref = coarse_to_fine_icp(t_seed, [d_samp0], gray, use_m, clean_depth_m, k)
        q0 = transform(d_samp0[0], ref)
        uv0 = np.rint(q0[:, :2] / np.maximum(0.05, q0[:, 2:]) * k.diagonal()[:2] + k[:2, 2]).astype(int)
        ok0 = (uv0[:, 0] >= 0) & (uv0[:, 0] < w) & (uv0[:, 1] >= 0) & (uv0[:, 1] < h)
        if not ok0.any():
            continue
        in_sil = float((dil7[uv0[ok0, 1], uv0[ok0, 0]] > 0).mean())
        st = eval_fn(d_samp0[0], rgb_s0, ref[None].astype(np.float32), cur_pack)[0]
        if st[0] >= 30.0 and (
            (in_sil >= 0.55 and (st[1] / max(1.0, st[0])) <= 0.14)
            or (
                in_sil >= 0.65
                and (st[1] / max(1.0, st[0])) <= 0.28
                and (st[2] / n_ref0) <= 0.03
                and st[4] >= max(60.0, 0.30 * n_ref0)
            )
        ):
            sc = float(st[4] - 8.0 * st[2] - 1.5 * st[1] + 50.0 * in_sil)
            if sc > best_score:
                best_score = sc
                best_ref = ref
    return best_ref


def _mask_to_u8(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == np.bool_:
        return np.ascontiguousarray(mask).view(np.uint8)
    if mask.dtype == np.uint8:
        return cv2.threshold(np.ascontiguousarray(mask), 0, 1, cv2.THRESH_BINARY)[1]
    return np.ascontiguousarray(mask > 0, dtype=np.uint8)


def _bg_motion_check(
    g0: np.ndarray,
    d0_mm: np.ndarray,
    bg0: np.ndarray | None,
    m0: np.ndarray,
    gray: np.ndarray,
    raw_depth_mm: np.ndarray,
    mask_u8: np.ndarray,
) -> tuple[bool, bool]:
    """Return (is_confirmed_static, is_confirmed_moved) from mutual-LK background RGB-D rays."""
    if bg0 is None or len(bg0) < 35:
        return False, False
    opts = dict(winSize=(15, 15), maxLevel=2)
    bg1, fw_b, _ = cv2.calcOpticalFlowPyrLK(g0, gray, bg0, None, **opts)
    bg_bk, rv_b, _ = cv2.calcOpticalFlowPyrLK(gray, g0, bg1, None, **opts)
    h, w = gray.shape
    bx, by = np.rint(bg1).astype(int).T
    excl = cv2.dilate((m0 | mask_u8), np.ones((15, 15), np.uint8))
    ok_b = (
        (fw_b.ravel() > 0)
        & (rv_b.ravel() > 0)
        & (np.linalg.norm(bg_bk - bg0, axis=1) < 1.0)
        & (bx >= 0)
        & (bx < w)
        & (by >= 0)
        & (by < h)
    )
    bxc, byc = bx.clip(0, w - 1), by.clip(0, h - 1)
    bx0_r, by0_r = np.rint(bg0).astype(int).T
    bx0, by0 = bx0_r.clip(0, w - 1), by0_r.clip(0, h - 1)
    ok_b &= (excl[byc, bxc] == 0) & (raw_depth_mm[byc, bxc] > 150) & (d0_mm[by0, bx0] > 150)
    n_ok = int(ok_b.sum())
    if n_ok < 20:
        return False, False
    shifts = np.linalg.norm(bg1[ok_b] - bg0[ok_b], axis=1)
    dzs = np.abs(
        raw_depth_mm[byc[ok_b], bxc[ok_b]].astype(np.float64)
        - d0_mm[by0[ok_b], bx0[ok_b]].astype(np.float64)
    )
    static_sel = (shifts <= 0.60) & (dzs <= 5.5)
    if int(static_sel.sum()) >= 28:
        st_cells = (byc[ok_b][static_sel] * 4 // h) * 4 + (bxc[ok_b][static_sel] * 4 // w)
        if len(np.unique(st_cells)) >= 5:
            return True, False
    if int(static_sel.sum()) < 16:
        mv_cells = (byc[ok_b] * 4 // h) * 4 + (bxc[ok_b] * 4 // w)
        if len(np.unique(mv_cells)) >= 5 and (
            float(np.median(shifts)) > 1.25 or float(np.median(dzs)) > 8.5
        ):
            return False, True
    return False, False


class PureSensorGraspController:
    """Coordinates depth-bleed conditioning and pure-sensor RGB-D grasp recovery around PatchKeyframes."""

    def __init__(self, tracker, accelerator=None):
        self._tracker = tracker
        self._accelerator = accelerator
        self._prep_fn = (
            accelerator.prepare_verify_frame if accelerator is not None else cpu_prepare_verify_frame
        )
        self._eval_fn = (
            accelerator.eval_poses_rgb if accelerator is not None else cpu_eval_poses_rgb
        )
        self._frame_idx = 0
        self._origin_rec = None
        self._origin_z_mm = None
        self._origin_z_max_m = None
        self._origin_2d_elong = 1.0
        self._origin_bg_corners = None
        self._origin_raw_d_mm = None
        self._origin_er5_yx = None
        self._origin_dil7 = None
        self._origin_planar_prior = None
        self._stationary_streak = 0
        self._was_verified_stationary = False
        self._passerby_holds = 0
        self._anchors = []
        self._untextured_box_hops = 0
        self._saw_empty_mask = False
        self._prev_tracked = False
        self._camera_moved = False
        self._last_camera_static: bool | None = None
        self.last_used_zero_witness = False
        self.last_reacquired = False
        self.reference_checked_pose = None
        self._zero_witness = StaticZeroDepthWitness()

    @property
    def camera_moved(self) -> bool:
        return self._camera_moved

    def mark_camera_moved(self) -> None:
        self._camera_moved = True
        self._last_camera_static = False

    @property
    def has_zero_witness(self) -> bool:
        return self._zero_witness.ref is not None

    def clear_zero_witness(self) -> None:
        self._zero_witness.ref = None

    def check_camera_static(
        self, gray: np.ndarray, raw_depth_mm: np.ndarray, mask_u8: np.ndarray
    ) -> bool:
        if self._camera_moved or self._origin_rec is None or self._origin_bg_corners is None:
            self._last_camera_static = False
            return False
        if self._last_camera_static is not None:
            return self._last_camera_static
        is_st, is_mv = _bg_motion_check(
            self._origin_rec[2],
            self._origin_raw_d_mm,
            self._origin_bg_corners,
            self._origin_rec[3],
            gray,
            raw_depth_mm,
            mask_u8,
        )
        if is_mv:
            self._camera_moved = True
            self._last_camera_static = False
            return False
        self._last_camera_static = is_st
        return is_st

    def is_frame_camera_static(self, frame) -> bool:
        if self._camera_moved or self._origin_rec is None or self._origin_bg_corners is None:
            return False
        if self._last_camera_static is not None:
            return self._last_camera_static
        gray = getattr(self._tracker, "_last_gray", None)
        if gray is None:
            gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        mask_u8 = _mask_to_u8(frame.mask)
        return self.check_camera_static(gray, frame.depth_mm, mask_u8)

    def step_zero_witness(
        self, rgb: np.ndarray, raw_depth_mm: np.ndarray, mask: np.ndarray, k: np.ndarray
    ) -> tuple[np.ndarray | None, bool]:
        self._frame_idx += 1
        self.last_used_zero_witness = False
        self.last_reacquired = False
        if self._zero_witness.ref is None:
            return None, False
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask_u8 = _mask_to_u8(mask)
        zw_pose = self._zero_witness.try_step(gray, mask_u8, raw_depth_mm, k)
        if zw_pose is not None:
            self.last_used_zero_witness = True
            self._prev_tracked = False
            return zw_pose, False
        g0, m0, d0, _, bg0, _ = self._zero_witness.ref
        _, bg_moved = _bg_motion_check(g0, d0, bg0, m0, gray, raw_depth_mm, mask_u8)
        if bg_moved:
            self._camera_moved = True
        self._prev_tracked = False
        return None, bg_moved

    def sync_after_reseed(
        self,
        rgb: np.ndarray,
        raw_depth_mm: np.ndarray,
        mask: np.ndarray,
        k: np.ndarray,
        pose: np.ndarray,
        *,
        frame_idx: int,
        camera_moved: bool,
    ) -> None:
        self._frame_idx = int(frame_idx)
        self._camera_moved = bool(camera_moved)
        self._prev_tracked = True
        gray = getattr(self._tracker, "_last_gray", None)
        if gray is None:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask_u8 = _mask_to_u8(mask)
        bx, by, bw, bh = cv2.boundingRect(mask_u8)
        if bw == 0 or bh == 0:
            return
        cur_dense, cur_rgb_s = sample_surface_rgb(
            rgb, gray, mask_u8, raw_depth_mm, k, pose, bbox=(bx, by, bw, bh), erode_interior=True
        )
        if len(cur_dense[0]) < 18:
            return
        clean_depth_m = raw_depth_mm * 0.001
        depth_pair = (raw_depth_mm, raw_depth_mm)
        rec = (
            max(0, self._frame_idx - 1),
            rgb,
            gray,
            mask_u8,
            clean_depth_m,
            pose.copy(),
            cur_dense,
            cur_rgb_s,
            depth_pair,
        )
        self._origin_rec = rec
        pts_cam0 = transform(cur_dense[0], pose)
        self._origin_z_mm = float(np.median(pts_cam0[:, 2]) * 1000.0)
        self._origin_z_max_m = float(np.percentile(pts_cam0[:, 2], 95))
        self._origin_2d_elong = mask_2d_elongation(mask_u8)
        self._origin_raw_d_mm = raw_depth_mm.copy()
        self._origin_er5_yx = np.nonzero(cv2.erode(mask_u8, np.ones((5, 5), np.uint8)) > 0)
        self._origin_dil7 = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8))
        if not self._camera_moved:
            dil15 = cv2.dilate(mask_u8, np.ones((15, 15), np.uint8))
            bg_m = ((dil15 == 0) & (raw_depth_mm > 150) & (raw_depth_mm < 3000)).astype(np.uint8)
            c_bg = cv2.goodFeaturesToTrack(gray, 160, 0.01, 10, mask=bg_m)
            self._origin_bg_corners = None if c_bg is None else c_bg[:, 0]
            self._origin_planar_prior = _build_tabletop_planar_prior(
                gray, mask_u8, clean_depth_m, raw_depth_mm, k, pose
            )
        self._anchors = [rec]

    def try_moving_cam_textured_lk_step(
        self, rgb: np.ndarray, raw_depth_mm: np.ndarray, mask: np.ndarray, k: np.ndarray
    ) -> np.ndarray | None:
        """Moving-camera fallback when SceneMotionLink abstained: require genuine textured LK + ICP."""
        if self._origin_rec is None or self._saw_empty_mask or not self._anchors:
            return None
        i = self._frame_idx - 1
        tr = self._tracker
        gray = getattr(tr, "_last_gray", None)
        if gray is None:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask_u8 = _mask_to_u8(mask)
        if int((mask_u8 & (raw_depth_mm > 100)).sum()) < 24:
            return None
        cand_anchors = [
            a for a in reversed(self._anchors) if 0 < (i - a[0]) <= 3 and len(a[6][0]) >= 24
        ]
        if not cand_anchors:
            return None
        clean_depth_m = raw_depth_mm * 0.001
        er_m = cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
        use_m = er_m if int((er_m & (raw_depth_mm > 100)).sum()) >= 35 else mask_u8
        cur_pack = self._prep_fn(rgb, mask_u8, raw_depth_mm, raw_depth_mm, k)

        for anc in cand_anchors[:2]:
            gap = i - anc[0]
            p_prev, d_prev, rgb_prev = anc[5], anc[6], anc[7]
            p_lk = lk_step_proposal(
                anc, gray, mask_u8, clean_depth_m, k, tr.velocity if gap == 1 else np.eye(4)
            )
            if p_lk is None:
                continue
            refined = coarse_to_fine_icp(p_lk, [d_prev], gray, use_m, clean_depth_m, k)
            step_deg = math.degrees(distance(refined, p_prev))
            c_p = np.median(transform(d_prev[0], p_prev), axis=0)
            c_n = np.median(transform(d_prev[0], refined), axis=0)
            if step_deg > min(32.0, 18.0 + 7.0 * gap) or float(np.linalg.norm(c_n - c_p)) > min(
                0.08, 0.035 + 0.020 * gap
            ):
                continue
            z_pred = float(np.median(transform(d_prev[0], refined)[:, 2]))
            d_near = np.where(np.abs(clean_depth_m - z_pred) <= 0.18, clean_depth_m, 0.0)
            cur_d_cand, cur_rgb_s = sample_surface_rgb(rgb, gray, use_m, d_near, k, refined)
            if len(cur_d_cand[0]) < 24:
                continue
            anc_pack = self._prep_fn(anc[1], anc[3], anc[8][0], anc[8][1], k)
            fw_s = self._eval_fn(d_prev[0], rgb_prev, refined[None].astype(np.float32), cur_pack)[0]
            rv_s = self._eval_fn(cur_d_cand[0], cur_rgb_s, p_prev[None].astype(np.float32), anc_pack)[0]
            zncc_fw, std_fw = zncc_from_stats(fw_s)
            zncc_rv, std_rv = zncc_from_stats(rv_s)
            if min(std_fw, std_rv) < 9.5 or min(zncc_fw, zncc_rv) < 0.55:
                continue
            fw_free = fw_s[1] / max(1.0, fw_s[0])
            rv_free = rv_s[1] / max(1.0, rv_s[0])
            min_need = max(16.0, 0.16 * min(float(len(d_prev[0])), float(len(cur_d_cand[0]))))
            if fw_free <= 0.08 and rv_free <= 0.08 and fw_s[4] >= min_need and rv_s[4] >= min_need:
                tr.velocity = (refined @ np.linalg.inv(p_prev)) if gap == 1 else np.eye(4)
                tr.pose = refined
                self._reseed_tracker_view(rgb, gray, use_m, clean_depth_m, k, refined)
                rec = (
                    i,
                    rgb,
                    gray,
                    mask_u8,
                    clean_depth_m,
                    refined.copy(),
                    cur_d_cand,
                    cur_rgb_s,
                    (raw_depth_mm, raw_depth_mm),
                )
                self._anchors = (self._anchors + [rec])[-5:]
                self._prev_tracked = True
                self.last_reacquired = True
                return refined
        return None

    def _reseed_tracker_view(
        self, rgb: np.ndarray, gray: np.ndarray, use_m: np.ndarray, clean_depth_m: np.ndarray, k: np.ndarray, pose: np.ndarray
    ) -> None:
        tr = self._tracker
        nv = tr.make_view(gray, use_m, clean_depth_m, k, pose)
        if nv is None:
            nv = distributed_measured_view(gray, rgb, use_m, clean_depth_m, k, pose)
        if nv is not None and len(nv.dense[0]) >= 30:
            if tr.last is not None and tr.views and tr.last is not tr.views[0]:
                tr.last.raw = None
            tr.last = nv

    def step_rgbd(
        self, rgb: np.ndarray, raw_depth_mm: np.ndarray, mask: np.ndarray, k: np.ndarray
    ) -> np.ndarray | None:
        i = self._frame_idx
        self._frame_idx += 1
        self._last_camera_static = None
        self.last_used_zero_witness = False
        self.last_reacquired = False
        tr = self._tracker
        had_forced_sparse = bool(
            getattr(tr, "_sparse_init_forced", False) and tr._sparse_init_raw is not None
        )

        if (
            mask.size >= 1_000_000
            and self._origin_rec is not None
            and self._prev_tracked
            and self._origin_planar_prior is None
            and not self._was_verified_stationary
            and self._anchors
            and (i - self._anchors[-1][0]) < 6
        ):
            pose = tr.update_rgbd(rgb, raw_depth_mm, mask, k)
            if pose is not None and tr.last is not None:
                self._untextured_box_hops = 0
                self._passerby_holds = 0
                self._saw_empty_mask = False
                self._prev_tracked = True
                return pose
            already_updated = True
        else:
            already_updated = False

        mask_u8 = _mask_to_u8(mask)
        bx, by, bw, bh = cv2.boundingRect(mask_u8)
        mask_px = int(cv2.countNonZero(mask_u8[by : by + bh, bx : bx + bw])) if bw > 0 else 0
        ref_z_cur = None if self._camera_moved else self._origin_z_mm
        if self._anchors and (i - self._anchors[-1][0]) <= 3:
            pts_last = transform(self._anchors[-1][6][0], self._anchors[-1][5])
            ref_z_cur = float(np.median(pts_last[:, 2]) * 1000.0)
        need_close_bleed = (
            (self._origin_planar_prior is not None and not self._camera_moved)
            or mask_px < 850
            or (
                mask_px < 4500
                and (self._origin_rec is None or (not self._prev_tracked))
            )
        )
        if need_close_bleed and bw > 0 and not already_updated:
            clean_depth_mm = filter_depth_bleed(mask_u8, raw_depth_mm, ref_z_cur)
        else:
            clean_depth_mm = raw_depth_mm
        clean_depth_m = None

        prev_n_views = len(tr.views)
        prev_last = tr.last
        prev_last_raw = None if prev_last is None else prev_last.raw
        prev_pose = None if tr.pose is None else tr.pose.copy()
        prev_vel = tr.velocity.copy()
        if not already_updated:
            pose = tr.update_rgbd(rgb, clean_depth_mm, mask, k)
        gray = getattr(tr, "_last_gray", None)
        if gray is None:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Guard against collinear-sliver 90-deg roll drift when Frame 0 was a grazing tabletop planar object
        forced_planar_snap = False
        if (
            pose is not None
            and not self._camera_moved
            and self._origin_planar_prior is not None
            and self._origin_rec is not None
        ):
            clean_depth_m = clean_depth_mm * 0.001
            er_p = cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
            use_mp = er_p if int((er_p & (clean_depth_mm > 100)).sum()) >= 60 else mask_u8
            yi_p, xi_p = np.nonzero((use_mp > 0) & (clean_depth_m > 0.1) & (clean_depth_m < 1.6))
            if len(xi_p) >= 750 and len(xi_p) >= 0.42 * mask_px:
                sub_p = (
                    np.linspace(0, len(xi_p) - 1, 360, dtype=int)
                    if len(xi_p) > 360
                    else np.arange(len(xi_p))
                )
                pi_all = lift(
                    np.column_stack((xi_p[sub_p], yi_p[sub_p])),
                    clean_depth_m[yi_p[sub_p], xi_p[sub_p]],
                    k,
                )
                pi_in = pi_all[np.linalg.norm(pi_all - np.median(pi_all, axis=0), axis=1) < 0.14]
                if len(pi_in) >= 200:
                    _, sv_pi, vt_pi = np.linalg.svd(pi_in - pi_in.mean(0), full_matrices=False)
                    std_pi = sv_pi / math.sqrt(len(pi_in))
                    if (
                        std_pi[1] >= 0.0120
                        and std_pi[2] <= 0.0068
                        and std_pi[1] >= 2.2 * max(1e-4, std_pi[2])
                        and std_pi[0] >= 1.20 * std_pi[1]
                    ):
                        p0_ref = self._origin_rec[5]
                        n_pred = (pose[:3, :3] @ np.linalg.inv(p0_ref)[:3, :3]) @ self._origin_planar_prior["n0_cam"]
                        if abs(float(n_pred @ vt_pi[2])) < 0.55:
                            self.check_camera_static(gray, raw_depth_mm, mask_u8)
                            if not self._camera_moved:
                                del tr.views[prev_n_views:]
                                if prev_last is not None:
                                    prev_last.raw = prev_last_raw
                                tr.last = prev_last
                                tr.pose = self._origin_rec[5].copy() if prev_pose is None else prev_pose
                                tr.velocity = prev_vel
                                pose = None
                                forced_planar_snap = True

        if mask_px == 0:
            self._saw_empty_mask = True

        if pose is None and tr.last is None and self._origin_rec is None:
            pose = self._zero_witness.try_step(gray, mask_u8, raw_depth_mm, k)
            if pose is not None:
                self.last_used_zero_witness = True

        if pose is not None and tr.last is not None:
            bbox_cur = (bx, by, bw, bh)
            if (
                (bw * bh > 28000 or self._camera_moved)
                and self._origin_rec is not None
                and self._prev_tracked
                and self._anchors
                and (i - self._anchors[-1][0]) < (3 if self._camera_moved else 4)
                and not self._was_verified_stationary
            ):
                self._untextured_box_hops = 0
                self._passerby_holds = 0
                self._saw_empty_mask = False
                self._prev_tracked = True
                return pose
            cur_dense, cur_rgb_s = sample_surface_rgb(
                rgb, gray, mask_u8, clean_depth_mm, k, pose, bbox=bbox_cur, erode_interior=True
            )
            depth_pair = (clean_depth_mm, raw_depth_mm)
            rec = (i, rgb, gray, mask_u8, clean_depth_mm, pose.copy(), cur_dense, cur_rgb_s, depth_pair)
            if self._origin_rec is None and len(cur_dense[0]) >= 18:
                clean_depth_m = clean_depth_mm * 0.001
                rec = (i, rgb, gray, mask_u8, clean_depth_m, pose.copy(), cur_dense, cur_rgb_s, depth_pair)
                self._origin_rec = rec
                pts_cam0 = transform(cur_dense[0], pose)
                self._origin_z_mm = float(np.median(pts_cam0[:, 2]) * 1000.0)
                self._origin_z_max_m = float(np.percentile(pts_cam0[:, 2], 95))
                self._origin_2d_elong = mask_2d_elongation(mask_u8)
                self._origin_raw_d_mm = raw_depth_mm.copy()
                self._origin_er5_yx = np.nonzero(cv2.erode(mask_u8, np.ones((5, 5), np.uint8)) > 0)
                self._origin_dil7 = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8))
                dil15 = cv2.dilate(mask_u8, np.ones((15, 15), np.uint8))
                bg_m = ((dil15 == 0) & (raw_depth_mm > 150) & (raw_depth_mm < 3000)).astype(np.uint8)
                c_bg = cv2.goodFeaturesToTrack(gray, 160, 0.01, 10, mask=bg_m)
                self._origin_bg_corners = None if c_bg is None else c_bg[:, 0]
                self._origin_planar_prior = _build_tabletop_planar_prior(
                    gray, mask_u8, clean_depth_m, raw_depth_mm, k, pose
                )

            if self._origin_rec is not None and len(cur_dense[0]) >= 10:
                c_org = np.median(transform(self._origin_rec[6][0], self._origin_rec[5]), axis=0)
                c_now = np.median(transform(self._origin_rec[6][0], pose), axis=0)
                c_shift = float(np.linalg.norm(c_now - c_org))
                m0_ref = self._origin_rec[3]
                ey0, ex0 = self._origin_er5_yx
                d_er0 = raw_depth_mm[ey0, ex0]
                vz_m0 = d_er0[d_er0 > 100] * 0.001
                behind_m0 = (
                    float((vz_m0 > self._origin_z_max_m + 0.025).mean()) if len(vz_m0) >= 20 else 1.0
                )
                if c_shift > 0.040 and behind_m0 > 0.15:
                    self._was_verified_stationary = False

                if (
                    (self._stationary_streak >= 10 or self._was_verified_stationary)
                    and math.degrees(distance(pose, self._origin_rec[5])) > 75.0
                    and c_shift < 0.045
                ):
                    cur_pack = self._prep_fn(rgb, mask_u8, clean_depth_mm, raw_depth_mm, k)
                    st_org = self._eval_fn(
                        self._origin_rec[6][0],
                        self._origin_rec[7],
                        self._origin_rec[5][None].astype(np.float32),
                        cur_pack,
                    )[0]
                    if st_org[4] >= 0.55 * len(self._origin_rec[6][0]) and (
                        st_org[1] / max(1.0, st_org[0])
                    ) <= 0.05:
                        pose = self._origin_rec[5].copy()
                        self.reference_checked_pose = pose
                        tr.pose = pose
                        cur_dense, cur_rgb_s = sample_surface_rgb(
                            rgb, gray, mask_u8, clean_depth_mm, k, pose, bbox=bbox_cur, erode_interior=True
                        )
                        rec = (i, rgb, gray, mask_u8, clean_depth_mm, pose.copy(), cur_dense, cur_rgb_s, depth_pair)
                        c_shift = 0.0

                if (
                    self._was_verified_stationary
                    and (c_shift > 0.015 or math.degrees(distance(pose, self._origin_rec[5])) > 10.0)
                    and behind_m0 <= 0.02
                    and self._origin_bg_corners is not None
                ):
                    cont0 = int((mask_u8[by : by + bh, bx : bx + bw] & self._origin_dil7[by : by + bh, bx : bx + bw]).sum()) / max(1, mask_px)
                    d_roi_cur = raw_depth_mm[by : by + bh, bx : bx + bw]
                    m_roi_cur = mask_u8[by : by + bh, bx : bx + bw] > 0
                    vz_cur = d_roi_cur[m_roi_cur & (d_roi_cur > 100)] * 0.001
                    if (
                        cont0 >= 0.94
                        and len(vz_cur) >= 80
                        and float((vz_cur < (self._origin_z_mm * 0.001) - 0.075).mean()) >= 0.50
                    ):
                        excl = cv2.dilate((m0_ref | mask_u8), np.ones((25, 25), np.uint8))
                        if verify_static_camera_bg(
                            self._origin_rec[2],
                            self._origin_raw_d_mm,
                            self._origin_bg_corners,
                            gray,
                            raw_depth_mm,
                            excl,
                        ):
                            pose = self._origin_rec[5].copy()
                            self.reference_checked_pose = pose
                            tr.pose = pose
                            tr.velocity = np.eye(4)
                            cur_dense, cur_rgb_s = sample_surface_rgb(
                                rgb, gray, mask_u8, clean_depth_mm, k, pose, bbox=bbox_cur, erode_interior=True
                            )
                            rec = (i, rgb, gray, mask_u8, clean_depth_mm, pose.copy(), cur_dense, cur_rgb_s, depth_pair)
                            c_shift = 0.0

                if math.degrees(distance(pose, self._origin_rec[5])) < 6.0 and c_shift < 0.012:
                    self._stationary_streak += 1
                    if self._stationary_streak >= 10:
                        self._was_verified_stationary = True
                elif math.degrees(distance(pose, self._origin_rec[5])) > 12.0 or c_shift > 0.025:
                    self._stationary_streak = 0

            if len(cur_dense[0]) >= 18:
                self._anchors = (self._anchors + [rec])[-5:]
            self._untextured_box_hops = 0
            self._passerby_holds = 0
            self._saw_empty_mask = False
            self._prev_tracked = True
            return pose

        # Stationary foreground-passerby permanence (>75mm closer passerby on stationary object & camera)
        if (
            pose is None
            and self._origin_rec is not None
            and (self._stationary_streak >= 10 or self._was_verified_stationary)
            and self._passerby_holds < 20
            and int(mask_u8.sum()) >= 75
            and self._origin_bg_corners is not None
        ):
            m0 = self._origin_rec[3]
            iou0 = int((m0 & mask_u8).sum()) / max(1, int((m0 | mask_u8).sum()))
            dil7_m0 = cv2.dilate(m0, np.ones((7, 7), np.uint8))
            cont0 = int((mask_u8 & dil7_m0).sum()) / max(1, int(mask_u8.sum()))
            if iou0 >= 0.88 or cont0 >= 0.94:
                vz = raw_depth_mm[(mask_u8 > 0) & (raw_depth_mm > 100)] * 0.001
                er0 = cv2.erode(m0, np.ones((5, 5), np.uint8))
                vz_m0 = raw_depth_mm[(er0 > 0) & (raw_depth_mm > 100)] * 0.001
                z0_m = self._origin_z_mm * 0.001
                if (
                    len(vz) >= 50
                    and len(vz_m0) >= 50
                    and float((vz < z0_m - 0.075).mean()) >= 0.45
                    and float((vz <= z0_m + 0.035).mean()) >= 0.95
                    and float((vz_m0 > self._origin_z_max_m + 0.020).mean()) <= 0.02
                ):
                    excl = cv2.dilate((m0 | mask_u8), np.ones((25, 25), np.uint8))
                    if verify_static_camera_bg(
                        self._origin_rec[2],
                        self._origin_raw_d_mm,
                        self._origin_bg_corners,
                        gray,
                        raw_depth_mm,
                        excl,
                    ):
                        pose = self._origin_rec[5].copy()
                        self.reference_checked_pose = pose
                        self._passerby_holds += 1
                        self._prev_tracked = False
                        self.last_reacquired = True
                        return pose

        if pose is None and self._origin_rec is not None:
            self.check_camera_static(gray, raw_depth_mm, mask_u8)
            if self._camera_moved or had_forced_sparse:
                self._prev_tracked = False
                return None

        if (
            pose is None
            and self._origin_rec is not None
            and int((mask_u8 & (clean_depth_mm > 100)).sum()) >= 16
        ):
            if clean_depth_m is None:
                clean_depth_m = clean_depth_mm * 0.001
            cur_pack = self._prep_fn(rgb, mask_u8, clean_depth_mm, raw_depth_mm, k)
            er_m = cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
            use_m = er_m if int((er_m & (clean_depth_mm > 100)).sum()) >= 35 else mask_u8

            # 1. Canonical origin partial/post-occlusion check
            c_icp = coarse_to_fine_icp(
                self._origin_rec[5].copy(), [self._origin_rec[6]], gray, use_m, clean_depth_m, k
            )
            for c_ref in (c_icp, self._origin_rec[5].copy()):
                if math.degrees(distance(c_ref, self._origin_rec[5])) > 35.0:
                    continue
                st_fw = self._eval_fn(
                    self._origin_rec[6][0], self._origin_rec[7], c_ref[None].astype(np.float32), cur_pack
                )[0]
                n0 = max(1.0, float(len(self._origin_rec[6][0])))
                min_seen0 = min(20.0, 0.60 * n0)
                zncc0, min_std0 = zncc_from_stats(st_fw)
                if (
                    st_fw[0] >= min_seen0
                    and (st_fw[1] / max(1.0, st_fw[0])) <= 0.08
                    and (st_fw[2] / n0) <= 0.06
                    and (min_std0 < 16.0 or zncc0 >= 0.48)
                ):
                    if int(mask_u8.sum()) < 160 and st_fw[4] >= 0.55 * n0:
                        pose = c_ref
                    elif st_fw[4] >= max(20.0, 0.32 * n0) or (
                        st_fw[4] >= 46.0 and (st_fw[1] / max(1.0, st_fw[0])) <= 0.04
                    ):
                        pose = c_ref
                if pose is not None:
                    self.reference_checked_pose = pose
                    self._untextured_box_hops = 0
                    self._passerby_holds = 0
                    self._saw_empty_mask = False
                    z_pred1 = float(np.median(transform(self._origin_rec[6][0], pose)[:, 2]))
                    d_near1 = np.where(np.abs(clean_depth_m - z_pred1) <= 0.18, clean_depth_m, 0.0)
                    cur_dense, cur_rgb_s = sample_surface_rgb(
                        rgb, gray, use_m, d_near1, k, pose
                    )
                    if len(cur_dense[0]) >= 18:
                        rec = (
                            i,
                            rgb,
                            gray,
                            mask_u8,
                            clean_depth_m,
                            pose.copy(),
                            cur_dense,
                            cur_rgb_s,
                            (clean_depth_mm, raw_depth_mm),
                        )
                        self._anchors = (self._anchors + [rec])[-5:]
                    break

            # 2. Multi-anchor causal grasp step proposal
            cand_anchors = (
                []
                if (self._saw_empty_mask or forced_planar_snap)
                else [a for a in reversed(self._anchors) if (i - a[0]) <= 5 and len(a[6][0]) >= 18]
            )
            chosen_anchors = []
            for a in cand_anchors:
                if not chosen_anchors or (chosen_anchors[0][0] - a[0]) >= 2:
                    chosen_anchors.append(a)
                if len(chosen_anchors) >= 2:
                    break

            if pose is None and chosen_anchors:
                best_cand = None
                best_val = -1e9
                yy, xx = np.nonzero((use_m > 0) & (clean_depth_m > 0.1) & (clean_depth_m < 2.0))
                c_cur = (
                    np.median(lift(np.column_stack((xx, yy)), clean_depth_m[yy, xx], k), axis=0)
                    if len(xx) >= 18
                    else None
                )
                for anc in chosen_anchors:
                    gap = i - anc[0]
                    p_prev, d_prev, rgb_prev = anc[5], anc[6], anc[7]
                    proposals = []
                    p_lk = lk_step_proposal(
                        anc, gray, mask_u8, clean_depth_m, k, tr.velocity if gap == 1 else np.eye(4)
                    )
                    if p_lk is not None:
                        proposals.append(p_lk)
                    if c_cur is not None:
                        base = (tr.velocity @ p_prev) if gap == 1 else p_prev.copy()
                        c_pred = np.median(transform(d_prev[0], base), axis=0)
                        base_sh = base.copy()
                        base_sh[:3, 3] += c_cur - c_pred
                        proposals.append(base_sh)
                        proposals.append(p_prev.copy())
                        for deg in (15, -15, 28, -28):
                            for ax in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
                                rmat = cv2.Rodrigues(np.radians(deg) * np.asarray(ax, float))[0]
                                dlt = np.eye(4)
                                dlt[:3, :3] = rmat
                                dlt[:3, 3] = c_cur - rmat @ c_cur
                                proposals.append(dlt @ base_sh)
                    if not proposals:
                        continue
                    prop_arr = np.asarray(proposals, dtype=np.float32)
                    stats = self._eval_fn(d_prev[0], rgb_prev, prop_arr, cur_pack)
                    scores_gpu = stats[:, 4] + 0.35 * stats[:, 3] - 4.0 * stats[:, 1] - 5.0 * stats[:, 2]
                    top_ids = np.argsort(-scores_gpu)[:3]
                    if p_lk is not None and 0 not in top_ids:
                        top_ids = np.append(top_ids[:2], 0)

                    anc_pack = None
                    for tid in top_ids:
                        refined = coarse_to_fine_icp(
                            proposals[int(tid)], [d_prev], gray, use_m, clean_depth_m, k
                        )
                        step_deg = math.degrees(distance(refined, p_prev))
                        c_p = np.median(transform(d_prev[0], p_prev), axis=0)
                        c_n = np.median(transform(d_prev[0], refined), axis=0)
                        step_m = float(np.linalg.norm(c_n - c_p))
                        if step_deg > min(44.0, 24.0 + 9.5 * gap) or step_m > min(
                            0.11, 0.045 + 0.028 * gap
                        ):
                            continue
                        z_pred2 = float(np.median(transform(self._origin_rec[6][0], refined)[:, 2]))
                        d_near2 = np.where(np.abs(clean_depth_m - z_pred2) <= 0.18, clean_depth_m, 0.0)
                        cur_d_cand, cur_rgb_s = sample_surface_rgb(
                            rgb, gray, use_m, d_near2, k, refined
                        )
                        if len(cur_d_cand[0]) < 18:
                            continue
                        if anc_pack is None:
                            anc_pack = self._prep_fn(anc[1], anc[3], anc[8][0], anc[8][1], k)
                        fw_s = self._eval_fn(d_prev[0], rgb_prev, refined[None].astype(np.float32), cur_pack)[0]
                        rv_s = self._eval_fn(cur_d_cand[0], cur_rgb_s, p_prev[None].astype(np.float32), anc_pack)[0]
                        zncc_fw, std_fw = zncc_from_stats(fw_s)
                        zncc_rv, std_rv = zncc_from_stats(rv_s)
                        n_prev = float(len(d_prev[0]))
                        n_cur = float(len(cur_d_cand[0]))
                        sv_c = np.linalg.svd(cur_d_cand[0] - cur_d_cand[0].mean(0), compute_uv=False)
                        sv_p = np.linalg.svd(d_prev[0] - d_prev[0].mean(0), compute_uv=False)
                        is_textured = (min(std_fw, std_rv) >= 9.5) and (min(zncc_fw, zncc_rv) >= 0.50)

                        fw_free = fw_s[1] / max(1.0, fw_s[0])
                        rv_free = rv_s[1] / max(1.0, rv_s[0])
                        if min(sv_p[1], sv_c[1]) < 0.0048:
                            max_strip_deg = 16.0 if (fw_free <= 0.03 and rv_free <= 0.03) else 10.0
                            if step_deg > max_strip_deg:
                                continue
                        is_amb_box = (not is_textured) and (self._origin_2d_elong < 2.1)
                        if is_amb_box and (
                            self._untextured_box_hops >= 6
                            or math.degrees(distance(refined, self._origin_rec[5])) > 58.0
                        ):
                            continue

                        min_need = (
                            max(12.0, 0.11 * min(n_prev, n_cur))
                            if (fw_free <= 0.04 and rv_free <= 0.04 and is_textured)
                            else max(12.0, 0.20 * min(n_prev, n_cur))
                        )
                        free_ok = (fw_free <= 0.15 and rv_free <= 0.15) or (
                            min(fw_free, rv_free) <= 0.085
                            and max(fw_free, rv_free) <= 0.45
                            and fw_s[4] >= max(18.0, 0.26 * n_prev)
                            and rv_s[4] >= max(18.0, 0.24 * n_cur)
                        )
                        sv_ok = sv_c[1] >= 0.0045 or (
                            sv_c[1] >= 0.0020 and step_deg <= 16.0 and fw_free <= 0.04 and rv_free <= 0.04
                        )
                        if free_ok and fw_s[4] >= min_need and rv_s[4] >= min_need and sv_ok:
                            val = float(
                                fw_s[4] + rv_s[4] + 20.0 * min(zncc_fw, zncc_rv) - 5.0 * (fw_s[1] + rv_s[1])
                            )
                            if val > best_val:
                                best_val = val
                                best_cand = (
                                    refined,
                                    cur_d_cand,
                                    cur_rgb_s,
                                    is_amb_box,
                                    is_amb_box
                                    or (sv_c[1] < 0.0045)
                                    or (len(d_prev[0]) >= 220)
                                    or (len(getattr(tr, "bank", ())) >= 12),
                                    p_prev,
                                    gap,
                                )

                if best_cand is not None:
                    pose, cur_d_cand, cur_rgb_s, is_amb_box, skip_reseed, p_prev_used, gap_used = best_cand
                    self._untextured_box_hops = (self._untextured_box_hops + 1) if is_amb_box else 0
                    self._passerby_holds = 0
                    if not skip_reseed:
                        tr.velocity = (pose @ np.linalg.inv(p_prev_used)) if gap_used == 1 else np.eye(4)
                        tr.pose = pose
                        self._reseed_tracker_view(rgb, gray, use_m, clean_depth_m, k, pose)
                    rec = (
                        i,
                        rgb,
                        gray,
                        mask_u8,
                        clean_depth_m,
                        pose.copy(),
                        cur_d_cand,
                        cur_rgb_s,
                        (clean_depth_mm, raw_depth_mm),
                    )
                    self._anchors = (self._anchors + [rec])[-5:]

            # 3a. Planar world-up lifted tool reacquisition (runs before cylindrical so flat tools preserve plane normal)
            if pose is None and (
                forced_planar_snap or not self._anchors or (i - self._anchors[-1][0]) >= 4
            ):
                p_pl = _try_planar_lift_reacquire(
                    self._origin_rec,
                    self._anchors[-1] if self._anchors else None,
                    self._origin_planar_prior,
                    gray,
                    mask_u8,
                    clean_depth_m,
                    k,
                    cur_pack,
                    self._eval_fn,
                )
                if p_pl is not None:
                    cur_d_cand, cur_rgb_s = sample_surface_rgb(
                        rgb, gray, use_m, clean_depth_m, k, p_pl
                    )
                    if len(cur_d_cand[0]) >= 35:
                        pose = p_pl
                        self.reference_checked_pose = pose
                        self._saw_empty_mask = False
                        self._passerby_holds = 0
                        if forced_planar_snap:
                            del tr.views[1:]
                        tr.velocity = np.eye(4)
                        tr.pose = pose
                        self._reseed_tracker_view(rgb, gray, use_m, clean_depth_m, k, pose)
                        rec = (
                            i,
                            rgb,
                            gray,
                            mask_u8,
                            clean_depth_m,
                            pose.copy(),
                            cur_d_cand,
                            cur_rgb_s,
                            (clean_depth_mm, raw_depth_mm),
                        )
                        self._anchors = (self._anchors + [rec])[-5:]

            # 3b. Cylindrical cap-polarized lifted reacquisition
            if pose is None and (not self._anchors or (i - self._anchors[-1][0]) >= 3):
                p_cyl = _try_cylindrical_cap_reacquire(
                    self._origin_rec, gray, mask_u8, clean_depth_m, k, cur_pack, self._eval_fn
                )
                if p_cyl is not None:
                    cur_d_cand, cur_rgb_s = sample_surface_rgb(
                        rgb, gray, use_m, clean_depth_m, k, p_cyl
                    )
                    if len(cur_d_cand[0]) >= 25:
                        pose = p_cyl
                        self.reference_checked_pose = pose
                        self._saw_empty_mask = False
                        self._passerby_holds = 0
                        tr.velocity = np.eye(4)
                        tr.pose = pose
                        self._reseed_tracker_view(rgb, gray, use_m, clean_depth_m, k, pose)
                        rec = (
                            i,
                            rgb,
                            gray,
                            mask_u8,
                            clean_depth_m,
                            pose.copy(),
                            cur_d_cand,
                            cur_rgb_s,
                            (clean_depth_mm, raw_depth_mm),
                        )
                        self._anchors = (self._anchors + [rec])[-5:]

        self._prev_tracked = pose is not None
        self.last_reacquired = pose is not None
        return pose

    def close(self) -> None:
        self._origin_rec = None
        self._origin_raw_d_mm = None
        self._origin_er5_yx = None
        self._origin_dil7 = None
        self._origin_bg_corners = None
        self._origin_planar_prior = None
        self._anchors.clear()
        self._zero_witness.ref = None
        self._tracker = None
        self._accelerator = None
