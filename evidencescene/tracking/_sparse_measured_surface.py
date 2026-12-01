"""Evaluate projected samples against existing nearby native rays without depth interpolation."""

import cv2
import cupy as cp
import numpy as np
from scipy.ndimage import distance_transform_edt

from ._multiview_registration import lift


class SparseSurface:
    def __init__(self, frame):
        self.ready = False
        z = np.asarray(frame.depth_mm, dtype=np.uint16)
        mask = np.asarray(frame.mask > 0, np.uint8)
        h, w = z.shape
        offsets = [
            (y, x) for y in range(-2, 3) for x in range(-2, 3) if x * x + y * y <= 4
        ]
        kernel = np.zeros((5, 5), np.uint8)
        for dy, dx in offsets:
            kernel[dy + 2, dx + 2] = 1
        native = (z > 0) & (mask > 0)
        if native.sum() < 64:
            return
        z32 = z.astype(np.int32)
        padded = np.pad(z32 * mask, 2)
        consistent = np.zeros(z.shape, np.uint8)
        for dy, dx in offsets:
            neighbor = padded[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
            consistent += (neighbor > 0) & (abs(neighbor - z32) < 15)
        y, x = np.nonzero(
            native
            & (cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0)
            & (consistent >= 3)
        )
        if len(x) < 64:
            return
        cells = (y // 3) * ((w + 2) // 3) + x // 3
        ids = np.unique(cells, return_index=True)[1]
        if len(ids) > 1024:
            ids = ids[np.linspace(0, len(ids) - 1, 1024, dtype=int)]
        y, x = y[ids], x[ids]
        held = (x // 7 + 2 * (y // 7)) % 4 == 0
        if min(held.sum(), (~held).sum()) < 12:
            return
        xyz = lift(np.column_stack((x, y)), z[y, x] * 0.001, frame.intrinsics)
        values = np.column_stack((xyz, frame.color_rgb[y, x]))
        self.samples = [
            cp.asarray(values[take], dtype=cp.float32) for take in (~held, held)
        ]
        counts = cv2.filter2D(
            (z > 0).astype(np.float32),
            -1,
            kernel.astype(np.float32),
            borderType=cv2.BORDER_CONSTANT,
        )
        low = cv2.erode(
            np.where(z > 0, z, np.uint16(65535)),
            kernel,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=65535,
        )
        # The surface scorer tests free space against the most conservative observed depth in the disk.
        # Color, object membership and contact depth must all come from the same nearest measured ray.
        distance, nearest = distance_transform_edt(z == 0, return_indices=True)
        ny, nx = nearest
        valid = (distance <= 2.0) & (counts >= 3)
        low[~valid] = 0
        self.low = cp.asarray(low)
        self.depth = cp.asarray(np.where(valid, z[ny, nx], np.uint16(0)))
        self.mask = cp.asarray(np.where(valid, mask[ny, nx], np.uint8(0)))
        self.color = cp.asarray(frame.color_rgb[ny, nx])
        self.intrinsics = np.asarray(frame.intrinsics, np.float32)
        self.ready = True
