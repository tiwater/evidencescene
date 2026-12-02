"""Refit a relative translation from earlier metric samples and current image coordinates."""

import numpy as np


def solve_translation(rotated, uv, k):
    xy = (uv - k[:2, 2]) / k.diagonal()[:2]
    n = len(xy)
    jac = np.zeros((n, 2, 3))
    jac[:, 0, 0] = 1.0
    jac[:, 1, 1] = 1.0
    jac[:, :, 2] = -xy
    rhs = xy * rotated[:, 2:] - rotated[:, :2]
    weights = np.ones(n)
    for _ in range(5):
        a = (jac * weights[:, None, None]).reshape(-1, 3)
        b = (rhs * weights[:, None]).ravel()
        t, _, rank, s = np.linalg.lstsq(a, b, rcond=None)
        if rank != 3 or s[-1] < 0.01 * s[0]:
            return None
        points = rotated + t
        if (points[:, 2] <= 0.05).any():
            return None
        error = np.linalg.norm(
            (points[:, :2] / points[:, 2:] - xy) * k.diagonal()[:2], axis=1
        )
        weights = np.sqrt(1.0 / np.maximum(1.0, error / 1.5)) / np.maximum(
            points[:, 2], 0.05
        )
    return t


def refit(previous, current, motion, intrinsics):
    good = previous[:, 2] > 0
    a, b = previous[good], current[good]
    if len(a) < 12:
        return None
    xy = (a[:, :2] - intrinsics[:2, 2]) / intrinsics.diagonal()[:2]
    xyz = np.column_stack((xy, np.ones(len(xy)))) * a[:, 2:] * 0.001
    rotated = xyz @ motion[:3, :3].T
    cells = np.floor(b[:, :2] / 8).astype(int)
    side = cells.sum(axis=1) % 2 == 0
    if min(side.sum(), (~side).sum()) < 6:
        return None
    estimates = []
    for fold in (side, ~side):
        t = solve_translation(rotated[fold], b[fold, :2], intrinsics)
        if t is None:
            return None
        points = rotated[~fold] + t
        if (points[:, 2] <= 0.05).any():
            return None
        pixels = (points[:, :2] / points[:, 2:]) * intrinsics.diagonal()[
            :2
        ] + intrinsics[:2, 2]
        if np.mean(np.linalg.norm(pixels - b[~fold, :2], axis=1) < 2.5) < 0.8:
            return None
        estimates.append(t)
    if np.linalg.norm(estimates[0] - estimates[1]) > 0.015:
        return None
    t = solve_translation(rotated, b[:, :2], intrinsics)
    if t is None:
        return None
    fitted = motion.copy()
    fitted[:3, 3] = t
    return fitted
