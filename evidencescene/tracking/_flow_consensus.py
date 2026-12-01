"""Score the original rigid-motion samples together on CUDA, preserving tie order."""

import numpy as np

from ._multiview_registration import rigid, transform


def consensus(source, target, samples):
    import cupy as cp

    # The small 3x3 decompositions use the same NumPy LAPACK path as rigid().
    a, b = source[samples], target[samples]
    center_a, center_b = a.mean(axis=1), b.mean(axis=1)
    covariance = (a - center_a[:, None]).transpose(0, 2, 1) @ (b - center_b[:, None])
    u, singular, vt = np.linalg.svd(covariance)
    rotations = vt.transpose(0, 2, 1) @ u.transpose(0, 2, 1)
    reflected = np.linalg.det(rotations) < 0
    vt[reflected, -1] *= -1
    rotations[reflected] = vt[reflected].transpose(0, 2, 1) @ u[reflected].transpose(0, 2, 1)
    offsets = center_b - (rotations @ center_a[:, :, None]).squeeze(2)
    matrices = np.ascontiguousarray(np.concatenate((rotations, offsets[:, :, None]), axis=2))

    # A single byte per sample and point suffices. Ambiguous comparisons at
    # the strict distance cutoff are repeated with the original arithmetic.
    kernel = cp.ElementwiseKernel(
        "raw float64 source, raw float64 target, raw float64 matrices, int32 count",
        "uint8 flag",
        """
        const int pt = 3 * (i % count);
        const int row = 12 * (i / count);
        double dist2 = 0.;
        for (int axis = 0; axis < 3; ++axis) {
            const int m = row + 4 * axis;
            const double residual = matrices[m] * source[pt] + matrices[m+1] * source[pt+1]
                                + matrices[m+2] * source[pt+2] + matrices[m+3] - target[pt+axis];
            dist2 += residual * residual;
        }
        flag = fabs(dist2 - 0.006 * 0.006) < 1.e-12 ? 2 : dist2 < 0.006 * 0.006;
        """,
        "flow_motion_inlier", options=("--fmad=false",),
    )
    votes = kernel(cp.asarray(source, dtype=cp.float64, order="C"),
                   cp.asarray(target, dtype=cp.float64, order="C"), cp.asarray(matrices),
                   np.int32(len(source)), size=len(samples)*len(source)).get().reshape(len(samples), -1)
    ambiguous = (votes == 2).any(axis=1) | (singular[:, 1] <= singular[:, 0] * 1e-10)
    for i in np.flatnonzero(ambiguous):
        pose = rigid(a[i], b[i])
        votes[i] = np.linalg.norm(transform(source, pose) - target, axis=1) < .006
    return votes[np.argmax(votes.sum(axis=1))].astype(bool)
