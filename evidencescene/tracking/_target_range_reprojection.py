"""Check a proposed camera motion against independent target image tracks and current ranges."""

import numpy as np



def verify_motion(measured, crop_points, first_pixels, intrinsics, first_from_current):
    fold = (np.floor_divide(crop_points, 16).astype(int).sum(axis=1) % 2).astype(bool)
    if min(np.count_nonzero(fold), np.count_nonzero(~fold)) < 6:
        return None
    rays = np.column_stack((measured[:, :2], np.ones(len(measured)))) @ np.linalg.inv(intrinsics).T
    xyz = rays * (measured[:, 2:3] * 0.001)
    first = xyz @ first_from_current[:3, :3].T + first_from_current[:3, 3]
    positive = first[:, 2] > 0
    error = np.full(len(first), np.inf)
    image = first[positive] @ intrinsics.T
    error[positive] = np.linalg.norm(image[:, :2] / image[:, 2:] - first_pixels[positive], axis=1)
    medians = [float(np.median(error[g])) for g in (fold, ~fold)]
    fractions = [float(np.mean(error[g] <= 4)) for g in (fold, ~fold)]
    if max(medians) > 2 or min(fractions) < 0.8:
        return None
    return dict(checked_cells=len(fold), median_reprojection_px=medians,
                fraction_within_four_px=fractions)
