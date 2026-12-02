"""Verify rigid motion using depth-backed bearings in both temporal directions."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def camera_points(samples, k):
    z = samples[:, 2] * 0.001
    return np.column_stack(
        (
            (samples[:, 0] - k[0, 2]) * z / k[0, 0],
            (samples[:, 1] - k[1, 2]) * z / k[1, 1],
            z,
        )
    )


def project(points, matrix, k):
    xyz = points @ matrix[:3, :3].T + matrix[:3, 3]
    uvw = xyz @ k.T
    return uvw[:, :2] / np.maximum(0.001, uvw[:, 2:]), xyz[:, 2]


def pnp(samples, pixels, usable, k):
    if usable.sum() < 6:
        return None
    points = samples[usable]
    pixels = np.ascontiguousarray(pixels[usable])
    ok, r, t, inliers = cv2.solvePnPRansac(
        points,
        pixels,
        k,
        None,
        iterationsCount=160,
        reprojectionError=2.0,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 6:
        return None
    ix = inliers.ravel()
    r, t = cv2.solvePnPRefineLM(points[ix], pixels[ix], k, None, r, t)
    mat = np.eye(4)
    mat[:3, :3] = cv2.Rodrigues(r)[0]
    mat[:3, 3] = t.ravel()
    return mat


def propose(original, live, k):
    if len(live) < 12:
        return None
    a = np.array([original[int(v[1])][2:] for v in live])
    b = np.array([v[2:] for v in live])
    ca = camera_points(a, k)
    cb = camera_points(b, k)
    cells = np.floor(a[:, :2] / 5).astype(int)
    hold = (cells[:, 0] + 2 * cells[:, 1]) % 3 == 0
    if (
        min(len(np.unique(cells[hold], axis=0)), len(np.unique(cells[~hold], axis=0)))
        < 3
    ):
        return None
    # Start with the zero-motion hypothesis as well as independently fitted forward and reverse PnP.
    # All three go through the same unseen-pixel and range tests.
    hypotheses = [np.eye(4)]
    f = pnp(ca, b[:, :2], (~hold) & (ca[:, 2] > 0), k)
    r = pnp(cb, a[:, :2], (~hold) & (cb[:, 2] > 0), k)
    if f is not None:
        hypotheses.append(f)
    if r is not None:
        hypotheses.append(np.linalg.inv(r))
    ranked = []
    for m in hypotheses:
        forward, za = project(ca, m, k)
        back, zb = project(cb, np.linalg.inv(m), k)
        ef = np.linalg.norm(forward - b[:, :2], axis=1)
        er = np.linalg.norm(back - a[:, :2], axis=1)
        ef[(ca[:, 2] <= 0) | (za <= 0)] = np.inf
        er[(cb[:, 2] <= 0) | (zb <= 0)] = np.inf
        px = np.minimum(ef, er)
        known = (ca[:, 2] > 0) & (cb[:, 2] > 0)
        agrees = known & (abs(za - cb[:, 2]) < 0.020) & (px < 2.0)
        if len(np.unique(cells[agrees], axis=0)) < 3 or not np.any(agrees & hold):
            continue
        checked = hold & np.isfinite(px)
        if (
            checked.sum() < 4
            or (px[checked] < 2.0).mean() < 0.75
            or np.median(px[checked]) > 1.25
        ):
            continue
        if len(np.unique(cells[checked & (px < 2.0)], axis=0)) < 3:
            continue
        # A translationally plausible pose on a straight projected edge can have unobservable roll.
        # Require two-dimensional observed structure in both endpoints.
        good = np.isfinite(px) & (px < 2.0)
        spans = [
            np.linalg.svd(uv - uv.mean(0), compute_uv=False)[1] / np.sqrt(len(uv))
            for uv in (a[good, :2], b[good, :2])
        ]
        if min(spans) < 1.5:
            continue
        ranked.append((float(np.mean(np.minimum(px[np.isfinite(px)], 4.0))), m))
    if not ranked:
        return None
    ranked.sort(key=lambda v: v[0])
    cost, best = ranked[0]
    for val, alt in ranked[1:]:
        if val - cost < 0.5 and Rotation.from_matrix(
            alt[:3, :3] @ best[:3, :3].T
        ).magnitude() > np.deg2rad(15):
            return None
    return best, cost
