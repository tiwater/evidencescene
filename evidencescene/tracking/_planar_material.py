"""Localize a plane-constrained pose with measured grasp, silhouette and observed material."""

import numpy as np
from scipy.spatial import cKDTree


def samples(frame, normal, center):
    y, x = np.nonzero(frame.mask)
    if len(x) < 60:
        return None
    k = frame.intrinsics
    rays = np.column_stack(
        ((x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1], np.ones(len(y)))
    )
    dot = rays @ normal
    if np.min(abs(dot)) < 0.075:
        return None
    z = (normal @ center) / dot
    if z.min() < 0.15 or z.max() > 3:
        return None
    idx = np.linspace(0, len(y) - 1, min(len(y), 360), dtype=int)
    pixels = np.column_stack((x[idx], y[idx]))
    color = frame.color_rgb[y[idx], x[idx]].astype(float)
    raw = frame.depth_mm[y[idx], x[idx]] * 0.001
    return (
        rays[idx] * z[idx, None],
        color,
        (pixels[:, 0] // 4 + 2 * (pixels[:, 1] // 4)) % 3 == 0,
        rays[idx] * raw[:, None],
    )


def embedding(p, c):
    return np.column_stack((p / 0.015, c / 42.0))


def nearest(a, ac, b, bc):
    tree = cKDTree(embedding(b, bc))
    _, ix = tree.query(embedding(a, ac))
    diff = b[ix] - a
    color = np.linalg.norm(ac - bc[ix], axis=1)
    valid = (np.linalg.norm(diff, axis=1) < 0.025) & (color < 65.0)
    return diff, valid


def align(source, current, transform):
    p, c, held, raw = source
    q, d, check, dep = current
    if min(held.sum(), (~held).sum(), check.sum(), (~check).sum()) < 12:
        return None
    rot = transform[:3, :3]
    start = transform[:3, 3]
    x = p @ rot.T
    estimates = []
    # Each initialization uses only fit samples.
    for t in (start.copy(), np.median(q[~check], axis=0) - np.median(x[~held], axis=0)):
        if np.linalg.norm(t - start) > 0.12:
            continue
        for _ in range(5):
            left, ok = nearest(x[~held] + t, c[~held], q[~check], d[~check])
            right, yes = nearest(q[~check], d[~check], x[~held] + t, c[~held])
            if min(ok.sum(), yes.sum()) < 8:
                break
            update = np.median(np.concatenate([left[ok], -right[yes]]), axis=0)
            t = t + update
            if np.linalg.norm(update) < 0.0005:
                break
        if np.linalg.norm(t - start) > 0.12:
            continue
        _, fit_forward = nearest(x[~held] + t, c[~held], q[~check], d[~check])
        _, fit_reverse = nearest(q[~check], d[~check], x[~held] + t, c[~held])
        estimates.append((min(fit_forward.mean(), fit_reverse.mean()), t))
    if not estimates:
        return None
    _, t = max(estimates, key=lambda v: v[0])
    _, ok = nearest(x[held] + t, c[held], q[check], d[check])
    _, yes = nearest(q[check], d[check], x[held] + t, c[held])
    if min(ok.sum(), yes.sum()) < 4:
        return None
    quality = min(ok.mean(), yes.mean())
    cells = [
        len(np.unique(np.floor(arr[keep] / 0.012).astype(int), axis=0))
        for arr, keep in ((q[check], yes), (x[held], ok))
    ]
    # Independent measured-range rays cross-check the estimated surface location.
    vs = (raw[:, 2] > 0) & held
    vt = (dep[:, 2] > 0) & check
    raw_ok = 0
    raw_fraction = 0.0
    if min(vs.sum(), vt.sum()) >= 5:
        _, good = nearest(raw[vs] @ rot.T + t, c[vs], dep[vt], d[vt])
        raw_ok = len(np.unique(np.floor(raw[vs][good] / 0.012).astype(int), axis=0))
        raw_fraction = float(good.mean())
    m = transform.copy()
    m[:3, 3] = t
    flag = quality >= 0.55 and min(cells) >= 4 and raw_ok >= 3
    info = dict(
        held_material_fraction=float(quality),
        held_material_cells=min(cells),
        raw_matched_cells=raw_ok,
        raw_match_fraction=raw_fraction,
        translation_correction_mm=float(1000 * np.linalg.norm(t - start)),
        checked=bool(flag),
    )
    return m, info
