"""Check a proposed camera motion against independent target image tracks and current ranges."""

import cv2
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


def measured_seeds(view, frame):
    """Choose measured foreground rays first, retaining distinct sensor and flow cells."""
    mask = cv2.erode(np.asarray(frame.mask, dtype=np.uint8), np.ones((3, 3), np.uint8))
    y, x = np.nonzero((mask > 0) & (frame.depth_mm > 0))
    pixels = np.column_stack((x, y))
    measured = np.column_stack((pixels, frame.depth_mm[y, x]))
    crop = (pixels * view.scale + view.origin).astype(np.float32)
    ix, iy = np.rint(crop).astype(int).T
    interior = cv2.erode(view.mask, np.ones((3, 3), np.uint8))
    inside = (ix >= 0) & (iy >= 0) & (ix < interior.shape[1]) & (iy < interior.shape[0])
    inside &= interior[iy.clip(0, interior.shape[0]-1), ix.clip(0, interior.shape[1]-1)] > 0
    eligible = np.flatnonzero(inside)
    if not len(eligible):
        return crop[:0], measured[:0]
    gray = cv2.cvtColor(view.image, cv2.COLOR_RGB2GRAY)
    strength = cv2.cornerMinEigenVal(gray, 5)[iy[eligible], ix[eligible]]
    # Keep the strongest available measurement in each four-pixel sensor cell.
    ranked = eligible[np.argsort(-strength, kind="stable")]
    sensor_cells = (y//4)*((mask.shape[1]+3)//4)+x//4
    _, first = np.unique(sensor_cells[ranked], return_index=True)
    ranked = ranked[np.sort(first)]
    flow_cells = (iy//8)*((view.mask.shape[1]+7)//8)+ix//8
    _, first = np.unique(flow_cells[ranked], return_index=True)
    chosen = ranked[first]
    return crop[chosen], measured[chosen]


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
    primary_count = len(seeds)
    extra, extra_ranges = measured_seeds(current, frame)
    if max(primary_count, len(extra)) < 12:
        return None
    samples = np.concatenate((seeds, extra))
    ranges = np.concatenate((measured, extra_ranges))
    source, keep = tracked_points(current, first, samples, get_model())
    first_from_current, _, _, checks = background
    for idx, sampler in ((slice(0, primary_count), "appearance"), (slice(primary_count, None), "measured")):
        valid = keep[idx]
        if valid.sum() < 12:
            continue
        uv = (source[idx][valid] - first.origin) / first.scale
        support = verify_motion(ranges[idx][valid], samples[idx][valid], uv,
                                frame.intrinsics, first_from_current)
        if support is not None:
            break
    else:
        return None
    from ._context_rgbd_flow import WEIGHTS_SHA256

    return np.linalg.inv(first_from_current), dict(
        method="background_motion_verified_by_foreground_flow",
        source_hash=first.digest, target_hash=frame.evidence_hash,
        flow_weights_sha256=WEIGHTS_SHA256, **({"range_sampling": sampler} if sampler == "measured" else {}),
        **checks, **support,
    )
