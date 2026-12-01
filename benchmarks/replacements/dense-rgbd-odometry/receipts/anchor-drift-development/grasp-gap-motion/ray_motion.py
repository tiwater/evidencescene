"""Check whether a rigid motion can project observed material trajectories at plausible ranges."""

import numpy as np
from temporal_landmarks import indexed


def directed(p, q, motion, k):
    positive = p[:, 2][p[:, 2] > 0] * 0.001
    if len(positive) >= 6:
        lo, hi = np.percentile(positive, [5, 95])
        lo = max(0.10, lo - 0.05)
        hi = max(lo + 0.10, hi + 0.05)
    else:
        lo, hi = 0.10, 3.0
    rays = np.column_stack(((p[:, :2] - k[:2, 2]) / k.diagonal()[:2], np.ones(len(p))))
    rotated = rays @ motion[:3, :3].T
    ends = []
    valid = np.ones(len(p), bool)
    for z in (lo, hi):
        pt = rotated * z + motion[:3, 3]
        uvw = pt @ k.T
        valid &= uvw[:, 2] > 0.01
        ends.append(uvw[:, :2] / np.maximum(0.01, uvw[:, 2:]))
    delta = ends[1] - ends[0]
    t = ((q[:, :2] - ends[0]) * delta).sum(axis=1) / np.maximum(
        1e-12, (delta * delta).sum(axis=1)
    )
    residual = np.linalg.norm(
        q[:, :2] - ends[0] - np.clip(t, 0, 1)[:, None] * delta, axis=1
    )
    return residual, valid


def correspondences(first, current):
    ka, a = indexed(first)
    kb, b = indexed(current)
    _, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    a, b = a[ia], b[ib]
    if len(a):
        _, i = np.unique(np.floor(a[:, :2] / 4).astype(int), axis=0, return_index=True)
        a, b = a[i], b[i]
        _, i = np.unique(np.floor(b[:, :2] / 4).astype(int), axis=0, return_index=True)
        a, b = a[i], b[i]
    return a, b


def check(a, b, motion, k):
    if len(a) < 6:
        return None
    f, av = directed(a, b, motion, k)
    r, bv = directed(b, a, np.linalg.inv(motion), k)
    err = np.minimum(f, r)
    usable = av & bv
    if usable.sum() < 6:
        return None
    values = err[usable]
    report = {
        "cells": len(values),
        "median_px": float(np.median(values)),
        "over3px": int((values > 3).sum()),
        "over6px": int((values > 6).sum()),
    }

    paired = (a[:, 2] > 0) & (b[:, 2] > 0)
    if paired.sum() >= 6:
        rays = np.column_stack(
            ((a[paired, :2] - k[:2, 2]) / k.diagonal()[:2], np.ones(paired.sum()))
        )
        expected_z = (rays @ motion[2, :3]) * a[paired, 2] + 1000 * motion[2, 3]
        delta = b[paired, 2] - expected_z
        report["depth"] = {
            "cells": len(delta),
            "median_signed_mm": float(np.median(delta)),
            "median_abs_mm": float(np.median(np.abs(delta))),
            "nearer_over25mm": int((delta < -25).sum()),
            "farther_over25mm": int((delta > 25).sum()),
        }
    return report
