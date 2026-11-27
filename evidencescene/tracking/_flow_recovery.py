"""Recover a rigid motion from bidirectional flow over the remaining visible region."""

import cv2
import numpy as np


def recover_visible_motion(anchor, current, ka, kb):
    a, old, za = anchor
    b, mask, zb = current
    x, y, w, h = cv2.boundingRect(old | mask)
    if min(w, h) < 6:
        return None
    x0, y0 = max(0, x - 16), max(0, y - 16)
    crop = np.s_[y0 : y + h + 16, x0 : x + w + 16]
    ia, ib = np.ascontiguousarray(a[crop]), np.ascontiguousarray(b[crop])
    # Sample the current visible area, including points missed by a coarse lattice.
    v, u = np.nonzero((mask[crop] > 0) & (zb[crop] > 0))
    if len(u) < 30:
        return None
    indices = np.linspace(0, len(u) - 1, min(len(u), 1600), dtype=int)
    uv = np.column_stack((u[indices], v[indices])).astype(np.float32)
    params = dict(winSize=(15, 15), maxLevel=3)
    source, fw, _ = cv2.calcOpticalFlowPyrLK(ib, ia, uv, None, **params)
    back, bw, _ = cv2.calcOpticalFlowPyrLK(ia, ib, source, None, **params)
    origin = np.array([x0, y0], dtype=np.float32)
    source += origin
    valid = (
        fw.ravel().astype(bool)
        & bw.ravel().astype(bool)
        & (np.linalg.norm(uv - back, axis=1) < 0.9)
    )
    uv += origin
    sx, sy = source.round().astype(int).T
    valid &= (sx >= 0) & (sy >= 0) & (sx < a.shape[1]) & (sy < a.shape[0])
    sx, sy = sx.clip(0, a.shape[1] - 1), sy.clip(0, a.shape[0] - 1)
    valid &= (old[sy, sx] > 0) & (za[sy, sx] > 0)
    tx, ty = uv.astype(int).T
    left = (source[valid] - ka[:2, 2]) / ka.diagonal()[:2]
    right = (uv[valid] - kb[:2, 2]) / kb.diagonal()[:2]
    src = np.column_stack((left, np.ones(len(left)))) * za[sy[valid], sx[valid], None]
    dst = np.column_stack((right, np.ones(len(right)))) * zb[ty[valid], tx[valid], None]
    cells = np.floor(uv[valid] / 5).astype(int)
    test = np.sum(cells, axis=1) % 2 == 0
    train = ~test
    if min(train.sum(), test.sum()) < 12:
        return None
    selection = train
    for cutoff in (0.018, 0.010, 0.006, None):
        l, r = src[selection], dst[selection]
        center_l, center_r = l.mean(axis=0), r.mean(axis=0)
        u, singular, v = np.linalg.svd((l - center_l).T @ (r - center_r))
        if singular[1] < 1e-5:
            return None
        rot = v.T @ u.T
        if np.linalg.det(rot) < 0:
            v[-1] *= -1
            rot = v.T @ u.T
        translation = center_r - rot @ center_l
        predicted = src @ rot.T + translation
        error = np.linalg.norm(predicted - dst, axis=1)
        if cutoff is not None:
            selection = train & (error < cutoff)
            if selection.sum() < max(12, 0.4 * train.sum()):
                return None
    projected = (
        predicted[:, :2] / np.maximum(0.01, predicted[:, 2:]) * kb.diagonal()[:2]
        + kb[:2, 2]
    )
    agrees = (
        test & (error < 0.006) & (np.linalg.norm(projected - uv[valid], axis=1) < 2.5)
    )
    if (
        agrees.sum() < max(12, 0.55 * test.sum())
        or len(np.unique(cells[agrees], axis=0)) < 4
    ):
        return None
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rot, translation
    return result
