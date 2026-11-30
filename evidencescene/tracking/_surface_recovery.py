"""Recover a missing pose from independently checked pairs of measured target points."""

import cv2
import numpy as np

from ._measured_gauge_link import measured_pixels, normalized_gray
from ._multiview_registration import lift, rigid, transform
from ._scene_motion_link import image_points


def surface_link(previous, current):
    """Estimate current-from-previous using only this object's two sensor observations."""
    before = np.asarray(previous.mask > 0, np.uint8)
    after = np.asarray(current.mask > 0, np.uint8)
    if not before.any() or not after.any():
        return None
    old = normalized_gray(previous.color_rgb, before)
    new = normalized_gray(current.color_rgb, after)
    points = measured_pixels(old, previous.depth_mm * .001, before)
    if len(points) < 12:
        return None

    # The mask centroid initializes flow only. Both directions must agree on
    # pixel location, and a separate set of regions must support a rigid fit.
    old_box = np.array(cv2.boundingRect(before))
    new_box = np.array(cv2.boundingRect(after))
    shift = (new_box[:2] - old_box[:2]) + (new_box[2:] - old_box[2:]) * .5
    # Background is stationary in many manipulation sequences. Do not let
    # its pixels dominate the flow windows that overlap the target boundary.
    masked_old = np.where(before, old, 128).astype(np.uint8)
    masked_new = np.where(after, new, 128).astype(np.uint8)
    options = dict(winSize=(15, 15), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    tracked, ok, _ = cv2.calcOpticalFlowPyrLK(masked_old, masked_new, points, (points + shift).astype(np.float32), **options)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(masked_new, masked_old, tracked, points.copy(), **options)
    x, y = np.rint(tracked).astype(int).T
    h, w = after.shape
    keep = (ok.ravel() > 0) & (rev.ravel() > 0) & (np.linalg.norm(back - points, axis=1) < .8)
    keep &= (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    depth = current.depth_mm.astype(np.float32) * .001
    kernel = np.ones((3, 3), np.uint8)
    keep &= cv2.erode(after, kernel)[y, x] > 0
    minimum = cv2.erode(depth, kernel)
    keep &= (minimum[y, x] > 0) & ((cv2.dilate(depth, kernel) - minimum)[y, x] < .02)
    points, tracked = points[keep], tracked[keep]
    if len(points) < 12:
        return None
    u, v = points.astype(int).T
    src = lift(points, previous.depth_mm[v, u] * .001, previous.intrinsics)
    dst = lift(tracked, depth[y[keep], x[keep]], current.intrinsics)
    cells = np.floor(points / 6).astype(int)
    held = (cells[:, 0] + 2 * cells[:, 1]) % 3 == 0
    if len(np.unique(cells[held], axis=0)) < 3 or len(np.unique(cells[~held], axis=0)) < 4:
        return None
    a, b = src[~held], dst[~held]
    if len(a) < 8:
        return None

    # Small noisy 3-D patches constrain tilt poorly. Reject essentially
    # collinear samples, and check image reprojection as well as metric error.
    limit = .004 + .003 * float(np.median(b[:, 2])) ** 2
    best = np.zeros(len(a), bool)
    rng = np.random.default_rng(0)
    for _ in range(48):
        ids = rng.choice(len(a), 3, replace=False)
        edges = a[ids[1:]] - a[ids[0]]
        if np.linalg.norm(np.cross(*edges)) < limit**2:
            continue
        pose = rigid(a[ids], b[ids])
        good = np.linalg.norm(transform(a, pose) - b, axis=1) < limit
        if good.sum() > best.sum():
            best = good
    if best.sum() < max(6, .65 * len(a)):
        return None
    pose = rigid(a[best], b[best])
    projected = transform(src[held], pose)
    metric = np.linalg.norm(projected - dst[held], axis=1)
    pixel = np.linalg.norm(image_points(projected, current.intrinsics) - tracked[held], axis=1)
    good = (projected[:, 2] > 0) & (metric < limit) & (pixel < 2)
    regions = np.unique(cells[held][good], axis=0)
    if good.mean() < .75 or len(regions) < 3 or np.linalg.matrix_rank(regions - regions.mean(0)) < 2:
        return None
    # Confirm original sensor texture at held-out locations. The masked flow
    # images alone could make a moving segmentation boundary appear textured.
    offsets = np.mgrid[-2:3, -2:3].reshape(2, -1).T
    pu, pv = np.rint(points[held][good]).astype(int).T
    qu, qv = np.rint(tracked[held][good]).astype(int).T
    ax, ay = pu[:, None] + offsets[:, 0], pv[:, None] + offsets[:, 1]
    bx, by = qu[:, None] + offsets[:, 0], qv[:, None] + offsets[:, 1]
    ax, bx = ax.clip(0, w-1), bx.clip(0, w-1)
    ay, by = ay.clip(0, h-1), by.clip(0, h-1)
    valid = (before[ay, ax] > 0) & (after[by, bx] > 0)
    count = valid.sum(axis=1)
    p, q = old[ay, ax], new[by, bx]
    p = (p - (p * valid).sum(axis=1, keepdims=True) / np.maximum(count[:, None], 1)) * valid
    q = (q - (q * valid).sum(axis=1, keepdims=True) / np.maximum(count[:, None], 1)) * valid
    scale = np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1)
    correlation = np.sum(p*q, axis=1) / np.maximum(scale, 1)
    textured = (count >= 16) & (scale >= 36 * count) & (correlation > .7)
    if len(np.unique(cells[held][good][textured], axis=0)) < 3:
        return None
    return pose, dict(method="paired_measured_target_surfaces", source_hash=previous.evidence_hash,
                      target_hash=current.evidence_hash, fit_inliers=int(best.sum()), texture_confirmations=int(textured.sum()),
                      validation_points=int(held.sum()), validated_points=int(good.sum()),
                      median_validation_mm=float(np.median(metric) * 1000),
                      median_validation_px=float(np.median(pixel)))
