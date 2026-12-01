from types import SimpleNamespace

import numpy as np
import pytest


def test_returning_pose_requires_visible_free_space_in_both_directions():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("requires CUDA")
    from evidencescene.tracking._reentry_free_space import contradicts_reentry

    k = np.array([[100.0, 0, 60], [0, 100.0, 40], [0, 0, 1.0]])

    def frame(x):
        mask = np.zeros((80, 120), bool)
        mask[25:55, x : x + 24] = True
        z = np.full(mask.shape, 1400, np.uint16)
        z[mask] = 800
        return SimpleNamespace(depth_mm=z, mask=mask, intrinsics=k)

    a, b = frame(15), frame(65)
    identity = np.eye(4)
    assert contradicts_reentry(a, a, identity) is None
    assert contradicts_reentry(a, b, identity)["forward_free_cells"] >= 12
    fitted = np.eye(4)
    fitted[0, 3] = 0.4
    assert contradicts_reentry(a, b, fitted) is None
    b.depth_mm[a.mask] = 600
    assert contradicts_reentry(a, b, identity) is None
    b.depth_mm[a.mask] = 0
    assert contradicts_reentry(a, b, identity) is None
