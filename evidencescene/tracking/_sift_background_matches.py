"""Exact mutual SIFT descriptor matching on CUDA (bounded tiles) and CPU."""

from __future__ import annotations

import cv2
import numpy as np


def cuda_sift_pairs(query: np.ndarray, reference) -> tuple[np.ndarray, np.ndarray]:
    """Return exact mutual nearest-neighbor indices passing Lowe's 0.75 ratio test."""
    import cupy as cp

    # OpenCV's CV_32F SIFT bins are unsigned byte values stored in float32.
    # All 128 squared differences and their sum therefore fit exactly in float32.
    q = cp.asarray(query, dtype=cp.float32)
    r = reference if isinstance(reference, cp.ndarray) else cp.asarray(reference, dtype=cp.float32)
    q_norm = (q * q).sum(axis=1)
    r_norm = (r * r).sum(axis=1)
    chosen = cp.zeros(len(q), cp.int32)
    first = cp.full(len(q), cp.inf, dtype=cp.float32)
    second = cp.full_like(first, cp.inf)
    reverse = cp.zeros(len(r), cp.int32)
    reverse_distance = cp.full(len(r), cp.inf, dtype=cp.float32)
    # Bound the transient distance matrix even when SIFT keeps tied responses.
    for i in range(0, len(q), 512):
        rows = slice(i, i + 512)
        for j in range(0, len(r), 2048):
            cols = slice(j, j + 2048)
            d = cp.maximum(
                0, q_norm[rows, None] + r_norm[None, cols] - 2 * (q[rows] @ r[cols].T)
            )
            train = cp.arange(d.shape[1])
            winner = cp.argmin(d, axis=0)
            value = d[winner, train]
            better = value < reverse_distance[cols]
            reverse[cols] = cp.where(better, i + winner, reverse[cols])
            reverse_distance[cols] = cp.minimum(reverse_distance[cols], value)
            test = cp.arange(d.shape[0])
            winner = cp.argmin(d, axis=1)
            value = d[test, winner]
            d[test, winner] = cp.inf
            runner_up = d.min(axis=1)
            old_best = first[rows]
            second[rows] = cp.minimum(
                cp.minimum(second[rows], runner_up), cp.maximum(old_best, value)
            )
            chosen[rows] = cp.where(value < old_best, j + winner, chosen[rows])
            first[rows] = cp.minimum(old_best, value)
    # OpenCV returns float32 Euclidean distances; Python applies the ratio in double.
    accepted = cp.sqrt(first).astype(cp.float64) < 0.75 * cp.sqrt(second).astype(
        cp.float64
    )
    accepted &= reverse[chosen] == cp.arange(len(q))
    indices = cp.flatnonzero(accepted)
    return cp.asnumpy(indices), cp.asnumpy(chosen[indices])


def cpu_sift_pairs(query: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CPU reference implementation matching cuda_sift_pairs exactly."""
    matcher = cv2.BFMatcher()
    pairs = matcher.knnMatch(query, reference, k=2)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(reference, query)}
    accepted = [
        a
        for pair in pairs
        if len(pair) == 2
        for a, b in (pair,)
        if a.distance < 0.75 * b.distance and reverse.get(a.trainIdx) == a.queryIdx
    ]
    return (
        np.array([m.queryIdx for m in accepted], dtype=np.int64),
        np.array([m.trainIdx for m in accepted], dtype=np.int64),
    )
