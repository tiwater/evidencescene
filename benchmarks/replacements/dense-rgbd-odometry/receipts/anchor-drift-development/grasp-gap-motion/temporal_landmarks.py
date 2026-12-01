"""Recover a current pose from previously measured object-fixed foreground tracks."""

from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def indexed(rows):
    rows = np.asarray(rows, dtype=float).reshape(-1, 5)
    keys = rows[:, 0].astype(int) * 1024 + rows[:, 1].astype(int)
    if len(np.unique(keys)) != len(keys):
        raise ValueError("ambiguous foreground track identity")
    return keys, rows[:, 2:]


def project(object_points, pose, k):
    measured = object_points @ pose[:3, :3].T + pose[:3, 3]
    image = measured @ k.T
    return image[:, :2] / np.maximum(image[:, 2:], 1e-6), measured[:, 2]


def pose_fit(points, pixels, k):
    if len(points) < 6:
        return None
    center = points.mean(axis=0)
    xyz = np.ascontiguousarray(points - center)
    ok, r, t, ids = cv2.solvePnPRansac(
        xyz,
        pixels,
        k,
        None,
        iterationsCount=120,
        reprojectionError=2.0,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or ids is None or len(ids) < 6:
        return None
    ids = ids.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[ids], pixels[ids], k, None, r, t)
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(r)[0]
    pose[:3, 3] = t.ravel() - pose[:3, :3] @ center
    return pose


def triangulated(history, pixels, k):
    """Intersect historical camera rays and cross-check corners against disjoint earlier views."""
    seen = np.isfinite(pixels[:, :, 0])
    count = seen.sum(axis=0)
    xy = (np.nan_to_num(pixels) - k[:2, 2]) / k.diagonal()[:2]
    rays = np.concatenate([xy, np.ones((*xy.shape[:2], 1))], axis=2)
    rotations = np.stack([pose[:3, :3] for _, _, pose in history])
    centers = np.stack([-pose[:3, 3] @ pose[:3, :3] for _, _, pose in history])
    rays = rays @ rotations
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    normal = (np.eye(3) - rays[:, :, :, None] * rays[:, :, None, :]) * seen[
        :, :, None, None
    ]
    vectors = (normal @ centers[:, None, :, None])[:, :, :, 0]
    # Split observations by arrival order for each landmark, including gaps.
    times = np.cumsum(seen, axis=0)
    estimates = []
    valid = count >= 6
    for odd in (True, False):
        use = (times % 2 == odd) & seen
        lhs = (normal * use[:, :, None, None]).sum(axis=0)
        rhs = (vectors * use[:, :, None]).sum(axis=0)
        eig = np.linalg.eigvalsh(lhs)
        conditioned = eig[:, 0] > 0.0006 * np.maximum(use.sum(axis=0), 1)
        valid &= conditioned
        pos = np.zeros((len(valid), 3))
        pos[conditioned] = np.linalg.solve(lhs[conditioned], rhs[conditioned, :, None])[
            :, :, 0
        ]
        projections = [project(pos, entry[2], k) for entry in history]
        error = np.linalg.norm(np.stack([a for a, _ in projections]) - pixels, axis=2)
        z = np.stack([b for _, b in projections])
        cross = seen & ~use
        valid &= ((error < 1.5) & (z > 0.1) & cross).sum(axis=0) >= 0.8 * cross.sum(
            axis=0
        )
        estimates.append(pos)
    valid &= np.linalg.norm(estimates[0] - estimates[1], axis=1) < 0.012
    return valid, (estimates[0] + estimates[1]) * 0.5


def propose(history, keys, current, k, triangulate=False):
    if len(history) < 3 or len(keys) < 12:
        return {"stage": "insufficient_history"}
    samples = np.full((len(history), len(keys), 3), np.nan)
    previous_pixels = np.full((len(history), len(keys), 2), np.nan)
    for j, (old_keys, observed, pose) in enumerate(history):
        _, i, old = np.intersect1d(
            keys, old_keys, return_indices=True, assume_unique=True
        )
        previous_pixels[j, i] = observed[old, :2]
        good = observed[old, 2] > 0
        ix = i[good]
        xy = observed[old[good], :2]
        rays = np.column_stack(((xy - k[:2, 2]) / k.diagonal()[:2], np.ones(len(xy))))
        measured = rays * observed[old[good], 2:] * 0.001
        samples[j, ix] = (measured - pose[:3, 3]) @ pose[:3, :3]
    observed = np.isfinite(samples[:, :, 0])
    has_range = observed.sum(axis=0) >= 3
    if not triangulate and has_range.sum() < 12:
        return {"stage": "few_repeated_ranges", "points": int(has_range.sum())}
    world = np.zeros((len(keys), 3))
    usable = np.zeros(len(keys), bool)
    if has_range.any():
        estimates = np.nanmedian(samples[:, has_range], axis=0)
        agree = np.linalg.norm(samples[:, has_range] - estimates, axis=2) < 0.010
        bearings = np.stack([project(estimates, s[2], k)[0] for s in history])
        measurements = previous_pixels[:, has_range]
        sight = np.isfinite(measurements[:, :, 0])
        good = np.linalg.norm(bearings - measurements, axis=2) < 2
        trusted = (
            (agree.sum(axis=0) >= 3)
            & (agree.sum(axis=0) >= 0.7 * observed[:, has_range].sum(axis=0))
            & (good.sum(axis=0) >= 0.8 * sight.sum(axis=0))
        )
        world[has_range] = estimates
        usable[has_range] = trusted
    if triangulate and (~usable).any():
        good, points = triangulated(history, previous_pixels[:, ~usable], k)
        idx = np.flatnonzero(~usable)[good]
        world[idx] = points[good]
        usable[idx] = True
    xyz = world[usable]
    uv = current[usable, :2]
    if len(uv) < 12:
        return {"stage": "inconsistent_history", "points": len(uv)}
    cells = np.floor(uv / 5).astype(int)
    _, take = np.unique(cells, axis=0, return_index=True)
    cells, xyz, uv = cells[take], xyz[take], uv[take]
    folds = (cells[:, 0] + cells[:, 1]) % 2 == 0
    if min(folds.sum(), (~folds).sum()) < 6:
        return {"stage": "few_spatial_cells", "cells": len(cells)}
    candidates = []
    checks = []
    for side in (folds, ~folds):
        pose = pose_fit(xyz[side], uv[side], k)
        if pose is None:
            return {"stage": "pnp_failed", "cells": len(cells)}
        pred, z = project(xyz[~side], pose, k)
        residual = np.linalg.norm(pred - uv[~side], axis=1)
        checks.append(float(np.mean((z > 0) & (residual < 2.5))))
        candidates.append(pose)
    a, b = candidates
    angle = float(np.rad2deg(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()))
    offset = float(np.linalg.norm(((a - b) @ np.r_[np.median(xyz, axis=0), 1.0])[:3]))
    report = {
        "cells": len(cells),
        "checked_fractions": checks,
        "fold_angle_deg": angle,
        "fold_offset_m": offset,
    }
    if min(checks) < 0.8 or angle > 12 or offset > 0.015:
        return {**report, "stage": "disagreement"}
    row = pose_fit(xyz, uv, k)
    if row is None:
        return {**report, "stage": "pnp_failed"}
    return {**report, "stage": "accepted", "pose": row.tolist()}


def recover(observations, poses, k, *, triangulate=False, published=False):
    history = deque(maxlen=12)
    results = {}
    frames = dict(observations)
    for i, pose in enumerate(poses):
        keys, values = indexed(frames.get(i, []))
        if (pose is not None) == published:
            results[i] = propose(history, keys, values, k, triangulate)
        if pose is not None:
            history.append((keys, values, np.asarray(pose)))
    return results
