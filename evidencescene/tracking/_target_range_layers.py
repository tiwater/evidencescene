"""Identify distant depth layers inside a target mask that connect to measured background."""

import hashlib

import cv2
import numpy as np


def target_ranges(frame, previous):
    depth = frame.depth_mm
    x, y, width, height = cv2.boundingRect(np.asarray(frame.mask, np.uint8))
    if min(width, height) < 4:
        return depth, None
    left, top = max(0, x - 3), max(0, y - 3)
    crop = np.s_[top : y + height + 3, left : x + width + 3]
    z, mask = depth[crop], frame.mask[crop] > 0
    samples = z[mask & (z > 0)]
    if len(samples) < 48:
        return depth, None
    angular_span = max(width / frame.intrinsics[0, 0], height / frame.intrinsics[1, 1])
    ordered = np.sort(samples.astype(np.float32))
    gaps = np.diff(ordered)
    ranks = np.arange(1, len(ordered))
    # A gap wider than the measured target footprint is difficult to explain
    # as contiguous object geometry. It is a proposal only; require temporal
    # and exterior measurements before excluding any reading.
    valid = (
        (gaps > np.maximum(70.0, 1.5 * angular_span * ordered[:-1]))
        & (ranks >= max(24, 0.15 * len(ordered)))
        & (len(ordered) - ranks >= 12)
    )
    cuts = np.flatnonzero(valid)
    if not len(cuts):
        return depth, None
    prev = previous.depth_mm[(previous.mask > 0) & (previous.depth_mm > 0)]
    if len(prev) < 24:
        return depth, None
    prior = float(np.median(prev))
    for cut in cuts:
        near = ordered[: cut + 1]
        target_median = float(np.median(near))
        if abs(target_median - prior) > max(80.0, target_median * angular_span):
            continue
        remote = mask & (z >= ordered[cut + 1])
        outside = (~mask) & (z >= ordered[cut + 1])
        # Check physical range continuity across the supplied mask boundary.
        supported = np.zeros(mask.shape, bool)
        padded = np.pad(np.where(outside, z, 0).astype(np.float32), 2)
        for dy, dx in ((0, 2), (2, 0), (4, 2), (2, 4), (1, 1), (1, 3), (3, 1), (3, 3)):
            neighbor = padded[dy : dy + z.shape[0], dx : dx + z.shape[1]]
            supported |= (
                remote
                & (neighbor > 0)
                & (abs(neighbor - z) < np.maximum(12.0, 0.02 * neighbor))
            )
        if supported.sum() < 4:
            continue
        # Keep spatially isolated far surfaces that have no exterior witness.
        _, labels = cv2.connectedComponents(
            cv2.dilate(np.uint8(remote), np.ones((3, 3), np.uint8))
        )
        witnesses = np.flatnonzero(supported)
        sy, sx = np.unravel_index(witnesses, z.shape)
        cells = np.column_stack((labels[sy, sx], (sy + top) // 4, (sx + left) // 4))
        groups, counts = np.unique(np.unique(cells, axis=0)[:, 0], return_counts=True)
        reject = remote & np.isin(labels, groups[counts >= 3])
        if np.count_nonzero(reject) < 12:
            continue
        selected = depth.copy()
        selected[crop][reject] = 0
        return selected, dict(
            method="separated_target_range_with_exterior_support",
            prior_median_mm=prior,
            retained_layer_max_mm=float(near[-1]),
            distant_layer_min_mm=float(ordered[cut + 1]),
            excluded_readings=int(reject.sum()),
            crop_origin_xy=[left, top],
            crop_shape=list(z.shape),
            excluded_crop_mask_sha256=hashlib.sha256(reject.tobytes()).hexdigest(),
        )
    return depth, None
