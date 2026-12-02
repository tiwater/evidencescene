"""Recover rigid motion using forward/backward image correspondences with native range at both ends."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from evidencescene.tracking._reciprocal_foreground_pose import disagreement
from pooled_metric_views import lift, run


def rigid(a, b):
    # Batched proper orthogonal Procrustes, accepting planar but noncollinear triples.
    x, y = a.mean(axis=-2), b.mean(axis=-2)
    u, _, vt = np.linalg.svd((a-x[..., None, :]).swapaxes(-1, -2) @ (b-y[..., None, :]))
    v = vt.swapaxes(-1, -2).copy()
    v[..., :, -1] *= np.linalg.det(v @ u.swapaxes(-1, -2))[..., None]
    rotation = v @ u.swapaxes(-1, -2)
    return rotation, y - (rotation @ x[..., None])[..., 0]


def lengths_and_altitudes(points):
    e = points - np.roll(points, 1, axis=1)
    lengths = np.linalg.norm(e, axis=-1)
    area = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=-1)
    return lengths, area / np.maximum(lengths.max(axis=1), 1e-12)


def train(a, b):
    rng = np.random.default_rng(3101)
    if len(a) <= 10:
        ids = np.array(list(combinations(range(len(a)), 3)))
    else:
        # Independent indices are drawn uniformly; duplicate vertices fail the altitude check.
        ids = rng.integers(len(a), size=(128, 3))
    left, right = a[ids], b[ids]
    ls, ah = lengths_and_altitudes(left)
    rs, bh = lengths_and_altitudes(right)
    valid = (ah >= .003) & (bh >= .003) & (np.max(abs(ls-rs), axis=1) <= .008)
    if not valid.any():
        return None
    rotations, translations = rigid(left[valid], right[valid])
    residual = a @ rotations.transpose(0, 2, 1) + translations[:, None] - b
    keep = np.sum(residual**2, axis=-1) <= .006**2
    best = keep[np.argmax(keep.sum(axis=1))]
    if best.sum() < 6:
        return None
    r, t = rigid(a[best], b[best])
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = r, t
    return pose


def agrees(a, b, p, q, k, pose):
    r, t = pose[:3, :3], pose[:3, 3]
    forward, reverse = a @ r.T + t, (b-t) @ r
    ok = (forward[:, 2] > 0) & (reverse[:, 2] > 0) & (np.linalg.norm(forward-b, axis=1) <= .006)
    for xyz, pixel in ((forward, q), (reverse, p)):
        xy = xyz @ k.T
        uv = xy[:, :2] / np.maximum(xy[:, 2:], 1e-12)
        ok &= np.linalg.norm(uv-pixel, axis=1) <= 2.5
    return ok


def fit(data, k):
    measured = data[(data[:, 4] > 0) & (data[:, 5] > 0)]
    detail = dict(pairs=len(data), two_ended=len(measured), validations=[])
    if len(measured) < 12:
        return None, detail
    p, q = measured[:, :2], measured[:, 2:4]
    a, b = lift(p, measured[:, 4], k), lift(q, measured[:, 5], k)
    x, y = np.rint(p).astype(int).T
    fold = (x//7 + 2*(y//7)) % 4 < 2
    if min(fold.sum(), (~fold).sum()) < 6:
        return None, detail
    motions = []
    for mask in (fold, ~fold):
        pose = train(a[mask], b[mask])
        if pose is None:
            return None, detail
        ok = agrees(a[~mask], b[~mask], p[~mask], q[~mask], k, pose)
        detail['validations'].append(dict(held=len(ok), inliers=int(ok.sum()), fraction=float(ok.mean())))
        if ok.sum() < 6 or ok.mean() < .6:
            return None, detail
        motions.append(pose)
    center = np.median(a, axis=0)
    deg, metres = disagreement(*motions, center)
    detail.update(fold_angle_deg=deg, fold_center_m=metres)
    if deg > 5 or metres > .010:
        return None, detail
    return (motions[np.argmax([v['fraction'] for v in detail['validations']])], center), detail


def solve(sources, captures, poses, k):
    edges, admitted = [], []
    for j in sorted(sources):
        fit_result, detail = fit(captures[j], k)
        detail['source'] = j
        edges.append(detail)
        if fit_result is not None:
            motion, point = fit_result
            prior = np.asarray(poses[j])
            detail.update(relative=motion.tolist(), source_pose=prior.tolist())
            center = np.linalg.solve(prior, np.r_[point, 1.])[:3]
            admitted.append((min(v['fraction'] for v in detail['validations']), j, motion @ prior, center))
    admitted.sort(key=lambda entry: (-entry[0], -entry[1]))
    report = dict(edges=edges, fitted_sources=[v[1] for v in admitted])
    for a, b in combinations(admitted, 2):
        if abs(a[1]-b[1]) < 4:
            continue
        angle, distance = disagreement(a[2], b[2], (a[3]+b[3])/2)
        if angle <= 5 and distance <= .010:
            report.update(witnesses=[a[1], b[1]], angle_deg=angle, center_m=distance)
            return a[2].tolist(), report
    return None, report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('mode', choices=['replay','score'])
    run(**vars(parser.parse_args()), solver=solve, receipt='two-ended-range-grasped')
