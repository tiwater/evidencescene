"""Development probe for ambiguity among raw RGB-D feature correspondences."""

import cv2
import numpy as np

from evidencescene.tracking._multiview_registration import lift, transform
from evidencescene.tracking._multiview_witness import descriptors


def features(gray, depth, mask, k):
    uv, desc = descriptors(gray, mask.astype(np.uint8))
    if desc is None:
        return np.empty((0, 3)), None
    x, y = np.rint(uv).astype(int).T
    valid = mask[y, x] & (depth[y, x] > 0)
    return lift(uv[valid], depth[y[valid], x[valid]], k), desc[valid]


def proposals(source, target, rng):
    a, da = source
    b, db = target
    if da is None or db is None or min(len(da), len(db)) < 3:
        return []
    pairs = cv2.BFMatcher().knnMatch(da, db, k=3)
    matches = [
        (m.queryIdx, m.trainIdx)
        for row in pairs
        for m in row
        if m.distance <= row[0].distance * 1.25 + 0.025
    ]
    i, j = np.asarray(matches).T
    src, dst = a[i], b[j]
    from scipy.spatial.distance import cdist

    original = cdist(src, src)
    observed = cdist(dst, dst)
    compatible = (original > 0.006) & (np.abs(original - observed) <= 0.006)

    def fit(x, y):
        u, singular, vh = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
        if singular[1] < 1e-8:
            return None
        pose = np.eye(4)
        pose[:3, :3] = vh.T @ np.diag([1.0, 1.0, np.linalg.det(vh.T @ u.T)]) @ u.T
        pose[:3, 3] = y.mean(0) - pose[:3, :3] @ x.mean(0)
        return pose

    seen = set()
    result = []
    for first in rng.permutation(len(src))[:192]:
        partners = np.flatnonzero(compatible[first])
        if not len(partners):
            continue
        second = rng.choice(partners)
        thirds = partners[compatible[second, partners]]
        if not len(thirds):
            continue
        triple = [first, second, rng.choice(thirds)]
        pose = fit(src[triple], dst[triple])
        if pose is None:
            continue
        # Independent features agreeing with the seed refit the motion in
        # metric space. Group duplicate SIFT keypoints by measured location.
        distances = np.linalg.norm(transform(src, pose) - dst, axis=1)
        inliers = np.flatnonzero(distances < 0.004)
        if len(inliers) < 6:
            continue
        ordered = inliers[np.argsort(distances[inliers])]
        _, unique = np.unique(
            np.rint(src[ordered] * 1000).astype(int), axis=0, return_index=True
        )
        aligned = ordered[unique]
        key = tuple(sorted(aligned))
        if key in seen or len(aligned) < 6:
            continue
        seen.add(key)
        pose = fit(src[aligned], dst[aligned])
        if pose is not None:
            result.append(pose)
    return result


def assess(anchor, current, k, primary):
    gray, z, mask = anchor
    source, target = [features(*frame, k) for frame in (anchor, current)]
    candidates = proposals(source, target, np.random.default_rng(0))
    y, x = np.nonzero(mask & (z > 0))
    if not len(x):
        return None, "unsupported", 0
    subset = np.linspace(0, len(x) - 1, min(4000, len(x)), dtype=int)
    x, y = x[subset], y[subset]
    points = lift(np.stack((x, y), axis=1), z[y, x], k)
    samples = gray[y, x].astype(float)
    h, w = gray.shape

    def loss(pose, frame, check_anchor=False):
        other, depth, support = frame
        pts = transform(points, pose)
        uv = pts[:, :2] / np.maximum(pts[:, 2:], 0.001) * k.diagonal()[:2] + k[:2, 2]
        u, v = np.rint(uv).astype(int).T
        keep = (pts[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        u, v = u.clip(0, w - 1), v.clip(0, h - 1)
        keep &= support[v, u] & (depth[v, u] > 0)
        dz = np.abs(depth[v, u] - pts[:, 2]) / 0.01
        di = np.abs(other[v, u] - samples) / 64
        if check_anchor:
            # Retain ambiguity within plausible RGB-D measurement noise.
            dz = np.maximum(0.0, dz - 0.3)
            di = np.maximum(0.0, di - 6 / 64)
        return np.where(keep, np.minimum(1.0, dz) + np.minimum(1.0, di), 2.0).mean()

    centroid = points.mean(0)

    def distinct(a, b):
        return (
            np.trace(a[:3, :3].T @ b[:3, :3]) < 1 + 2 * np.cos(np.deg2rad(15))
            or np.linalg.norm(transform(centroid, a) - transform(centroid, b)) > 0.01
        )

    # A rigid self-correspondence of the raw anchor can compose with any
    # estimated relative motion, even when cross-view feature matches miss it.
    identity = np.eye(4)
    partial = []
    for symmetry in proposals(source, source, np.random.default_rng(0)):
        if not distinct(identity, symmetry):
            continue
        residual = loss(symmetry, anchor, check_anchor=True)
        if residual <= 0.01:
            return None, "ambiguous_anchor", len(candidates)
        partial.append((residual, symmetry))

    pool = [primary] + candidates
    errors = [loss(p, current) for p in pool]
    # A partial alignment in the raw anchor offers an alternative to test
    # against the current data even when descriptor sampling missed that mode.
    best_direct = pool[int(np.argmin(errors))]
    used = []
    for _, alternative in sorted(partial, key=lambda entry: entry[0]):
        if all(distinct(alt, alternative) for alt in used):
            other_pose = best_direct @ alternative
            pool.append(other_pose)
            errors.append(loss(other_pose, current))
            used.append(alternative)
            if len(used) == 3:
                break
    first = int(np.argmin(errors))
    best = pool[first]
    for p, error in zip(pool, errors, strict=True):
        if distinct(best, p) and error <= errors[first] + 0.01:
            return None, "ambiguous", len(candidates)
    if not candidates:
        return None, "unsupported", 0
    return best, "selected", len(candidates)
