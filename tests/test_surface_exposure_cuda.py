import numpy as np
import pytest


def test_cuda_exposure_preserves_numpy_fit_and_validation_residuals():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("requires CUDA")
    from evidencescene.tracking._surface_exposure import (
        correct_exposure,
        exposure_kernel,
    )

    rng = np.random.default_rng(124)
    kernel = exposure_kernel()
    for n in (11, 12, 13, 32, 79, 900):
        x = rng.uniform(-1, 1, (12, n, 7)).astype(np.float32)
        x[:, :, 4] *= 0.03
        x[0, :, 4:6] = (0, 1)
        x[1, ::3, 0] = 5
        x[2, :, 4] = np.float32(0.02)
        x[3, :, 1:4] = 0.375
        for fit in (np.ones(n, bool), rng.random(n) > 0.3):
            expected = x.copy()
            for e in expected:
                usable = (
                    fit
                    & (e[:, 5] > 0)
                    & (np.abs(e[:, 4]) < 0.02)
                    & (np.abs(e[:, 0]) < 5)
                )
                if usable.sum() >= 12:
                    e[:, 1:4] -= np.median(e[usable, 1:4], axis=0)
            actual = correct_exposure(cp.asarray(x), cp.asarray(fit), kernel).get()
            np.testing.assert_array_equal(
                actual.view(np.uint32), expected.view(np.uint32)
            )
