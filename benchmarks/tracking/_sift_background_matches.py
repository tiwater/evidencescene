"""Exact mutual SIFT descriptor matching on CUDA (zero-cuBLAS RawModule) and CPU."""

from __future__ import annotations

import cv2
import numpy as np

_SIFT_CUDA_SOURCE = r"""
extern "C" __global__ void sift_forward_knn2(
    const float* __restrict__ q, int n_q,
    const float* __restrict__ r, int n_r,
    int* __restrict__ out_chosen,
    float* __restrict__ out_best_d)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_q) return;

    const float* qi = q + warp_id * 128 + lane * 4;
    float q0 = qi[0], q1 = qi[1], q2 = qi[2], q3 = qi[3];

    float best_d = 1e38f;
    float second_d = 1e38f;
    int best_j = -1;

    for (int j = 0; j < n_r; ++j) {
        const float* rj = r + j * 128 + lane * 4;
        float d0 = q0 - rj[0];
        float d1 = q1 - rj[1];
        float d2 = q2 - rj[2];
        float d3 = q3 - rj[3];
        float part = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        for (int s = 16; s > 0; s >>= 1) {
            part += __shfl_down_sync(0xffffffff, part, s);
        }
        if (lane == 0) {
            if (part < best_d) {
                second_d = best_d;
                best_d = part;
                best_j = j;
            } else if (part < second_d) {
                second_d = part;
            }
        }
    }
    if (lane == 0) {
        double d1 = (double)sqrtf(best_d);
        double d2 = (double)sqrtf(second_d);
        if (best_j >= 0 && d1 < 0.75 * d2) {
            out_chosen[warp_id] = best_j;
            out_best_d[warp_id] = best_d;
        } else {
            out_chosen[warp_id] = -1;
            out_best_d[warp_id] = 1e38f;
        }
    }
}

extern "C" __global__ void sift_mutual_verify(
    const float* __restrict__ q, int n_q,
    const float* __restrict__ r,
    int* __restrict__ chosen,
    const float* __restrict__ best_d)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_q) return;

    int j = chosen[warp_id];
    if (j < 0) return;

    float d_ij = best_d[warp_id];
    const float* rj = r + j * 128 + lane * 4;
    float r0 = rj[0], r1 = rj[1], r2 = rj[2], r3 = rj[3];

    int beaten = 0;
    for (int k = 0; k < n_q; ++k) {
        if (k == warp_id) continue;
        const float* qk = q + k * 128 + lane * 4;
        float d0 = r0 - qk[0];
        float d1 = r1 - qk[1];
        float d2 = r2 - qk[2];
        float d3 = r3 - qk[3];
        float part = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        for (int s = 16; s > 0; s >>= 1) {
            part += __shfl_down_sync(0xffffffff, part, s);
        }
        if (lane == 0) {
            if (k < warp_id ? (part <= d_ij) : (part < d_ij)) {
                beaten = 1;
            }
        }
        beaten = __shfl_sync(0xffffffff, beaten, 0);
        if (beaten) break;
    }
    if (lane == 0 && beaten) {
        chosen[warp_id] = -1;
    }
}
"""

_SIFT_MODULES: dict[int, tuple[object, object]] = {}


def _get_sift_kernels(cp):
    dev_id = int(cp.cuda.Device().id)
    cached = _SIFT_MODULES.get(dev_id)
    if cached is None:
        mod = cp.RawModule(code=_SIFT_CUDA_SOURCE, options=("--std=c++11",))
        cached = (
            mod.get_function("sift_forward_knn2"),
            mod.get_function("sift_mutual_verify"),
        )
        _SIFT_MODULES[dev_id] = cached
    return cached


def cuda_sift_pairs(query: np.ndarray, reference) -> tuple[np.ndarray, np.ndarray]:
    """Return exact mutual nearest-neighbor indices passing Lowe's 0.75 ratio test."""
    import cupy as cp

    n_q = int(len(query))
    n_r = int(len(reference))
    if n_q == 0 or n_r < 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    fwd_kernel, rev_kernel = _get_sift_kernels(cp)
    q = cp.asarray(np.ascontiguousarray(query, dtype=np.float32))
    r = (
        reference
        if isinstance(reference, cp.ndarray) and reference.flags.c_contiguous and reference.dtype == cp.float32
        else cp.asarray(np.ascontiguousarray(reference, dtype=np.float32))
    )
    chosen = cp.empty(n_q, dtype=cp.int32)
    best_d = cp.empty(n_q, dtype=cp.float32)
    blocks = (n_q + 3) // 4
    fwd_kernel((blocks,), (128,), (q, np.int32(n_q), r, np.int32(n_r), chosen, best_d))
    rev_kernel((blocks,), (128,), (q, np.int32(n_q), r, chosen, best_d))
    chosen_host = chosen.get()
    indices = np.flatnonzero(chosen_host >= 0).astype(np.int64)
    return indices, chosen_host[indices].astype(np.int64)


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
