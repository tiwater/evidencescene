"""Check whether a returning object's measured surface would occupy visible free space."""

import cupy as cp
import cv2
import numpy as np

from ._multiview_registration import lift


def count_rays(source, target, motion):
    kernel = np.ones((3, 3), np.uint8)
    depth = source.depth_mm
    low = cv2.erode(depth, kernel)
    high = cv2.dilate(depth, kernel)
    interior = cv2.erode(np.uint8(source.mask > 0), kernel) > 0
    y, x = np.nonzero(interior & (low > 0) & (high - low < 15))
    if len(x) < 12:
        return 0, 0
    h, w = depth.shape
    cells = (y // 3) * ((w + 2) // 3) + x // 3
    indices = np.unique(cells, return_index=True)[1]
    if len(indices) > 1024:
        indices = indices[np.linspace(0, len(indices) - 1, 1024, dtype=int)]
    x, y = x[indices], y[indices]
    points = lift(np.column_stack((x, y)), depth[y, x] * 0.001, source.intrinsics)
    warped = cp.asarray(points @ motion[:3, :3].T + motion[:3, 3])
    pixels = warped @ cp.asarray(target.intrinsics.T)
    uv = cp.rint(pixels[:, :2] / cp.maximum(pixels[:, 2, None], 1e-9)).astype(cp.int32)
    xx, yy = uv[:, 0], uv[:, 1]
    valid = (warped[:, 2] > 0) & (xx >= 0) & (yy >= 0) & (xx < w) & (yy < h)
    xx, yy = cp.clip(xx, 0, w - 1), cp.clip(yy, 0, h - 1)
    z = warped[:, 2] * 1000
    # A nearer return can hide the proposed surface. A farther minimum over
    # the pixel footprint exposes free space even allowing projection error.
    nearest = cp.asarray(cv2.erode(target.depth_mm, kernel))[yy, xx]
    target_mask = cv2.dilate(np.uint8(target.mask > 0), np.ones((5, 5), np.uint8))
    on = cp.asarray(target_mask)[yy, xx] > 0
    observed = cp.asarray(target.depth_mm)[yy, xx]
    free = valid & ~on & (nearest > z + 12)
    supported = valid & on & (observed > 0) & (cp.abs(observed - z) < 12)
    return tuple(map(int, cp.stack([free.sum(), supported.sum()]).get()))


def contradicts_reentry(previous, current, motion):
    """Both views must supply more independent contradictory rays than supporting rays."""
    out, support = count_rays(previous, current, motion)
    if out < 12 or out <= support:
        return None
    reverse, old_support = count_rays(current, previous, np.linalg.inv(motion))
    if reverse < 12 or reverse <= old_support:
        return None
    return {
        "forward_free_cells": out,
        "forward_supported_cells": support,
        "reverse_free_cells": reverse,
        "reverse_supported_cells": old_support,
    }
