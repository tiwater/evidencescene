"""Render observed foreground into its original camera and compare competing orientations."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from ._grasp_support import target_points


def check_origin(initial, frame, k, initial_from_now):
    points = target_points(frame)
    if points is None:
        return None
    h, w = initial.mask.shape
    d = cv2.distanceTransform(np.uint8(initial.mask == 0), cv2.DIST_L2, 3)

    def project(xyz):
        uvw = xyz @ k.T
        uv = np.rint(uvw[:, :2] / np.maximum(0.01, uvw[:, 2:])).astype(int)
        x, y = uv.T
        good = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (xyz[:, 2] > 0.01)
        return x.clip(0, w - 1), y.clip(0, h - 1), good

    xx, yy, _ = project(points)
    colors = frame.color_rgb[yy, xx].astype(float)
    x0, y0, bw, bh = cv2.boundingRect(np.uint8(initial.mask))
    if not bw:
        return None

    def verify(xyz):
        p = xyz @ initial_from_now[:3, :3].T + initial_from_now[:3, 3]
        x, y, inside = project(p)
        overlap = inside & (d[y, x] <= 2.0)
        observed = initial.depth_mm[y, x] * 0.001
        near = overlap & (observed > 0) & (abs(observed - p[:, 2]) < 0.025)
        free = inside & (~overlap) & (observed > 0) & (p[:, 2] < observed + 0.01)
        rgb = np.max(abs(initial.color_rgb[y, x].astype(float) - colors), axis=1) < 45
        geom = float(overlap.mean())
        photo = float((overlap & rgb).mean())
        conflict = float(free.mean())
        cells = np.column_stack(
            (
                np.minimum(3, np.maximum(0, (x - x0) * 4 // bw)),
                np.minimum(3, np.maximum(0, (y - y0) * 4 // bh)),
            )
        )
        coverage = len(np.unique(cells[near & rgb], axis=0))
        return dict(
            overlap=geom,
            photo=photo,
            conflict=conflict,
            measured_cells=coverage,
            matched_depth=int(near.sum()),
            score=geom + photo - conflict,
        )

    selected = verify(points)
    if (
        selected["overlap"] < 0.50
        or selected["photo"] < 0.25
        or selected["conflict"] > 0.20
        or selected["measured_cells"] < 3
    ):
        return dict(absolute=False, **selected)
    center = np.median(points, axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    rival = max(
        verify(
            (points - center) @ Rotation.from_rotvec(a * angle).as_matrix().T + center
        )["score"]
        for a in axes
        for angle in (-np.pi / 2, np.pi / 2, np.pi)
    )
    return dict(absolute=True, rival_margin=selected["score"] - rival, **selected)
