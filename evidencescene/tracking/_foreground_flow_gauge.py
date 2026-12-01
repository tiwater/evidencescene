"""Check a proposed camera motion against independent target image tracks and current ranges."""

import numpy as np

from ._temporal_bearing_recovery import TargetView, tracked_points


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


def verify_flow(first, frame, background, get_model):
    if first is None:
        return None
    current = TargetView.read(frame, 0, None)
    if current is None:
        return None
    seeds = current.seed(np.empty((0, 2)))
    measured = current.sample(seeds)
    keep = measured[:, 2] > 0
    seeds, measured = seeds[keep], measured[keep]
    if len(seeds) < 12:
        return None
    source, keep = tracked_points(current, first, seeds, get_model())
    uv = (source[keep] - first.origin) / first.scale
    first_from_current, _, _, checks = background
    support = verify_motion(measured[keep], seeds[keep], uv, frame.intrinsics, first_from_current)
    if support is None:
        return None
    from ._context_rgbd_flow import WEIGHTS_SHA256

    return np.linalg.inv(first_from_current), dict(
        method="background_motion_verified_by_foreground_flow",
        source_hash=first.digest, target_hash=frame.evidence_hash,
        flow_weights_sha256=WEIGHTS_SHA256, **checks, **support,
    )
