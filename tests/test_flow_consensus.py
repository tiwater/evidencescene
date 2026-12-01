import numpy as np
import pytest

from evidencescene.tracking._flow_consensus import consensus
from evidencescene.tracking._multiview_registration import rigid, transform


@pytest.mark.parametrize("collinear", [False, True])
def test_cuda_consensus_preserves_scalar_inliers_and_first_tie(collinear):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(15)
    source = rng.normal(0, .025, (75, 3)) + [0, 0, .7]
    if collinear:
        source[:, 1:] = [0, .7]
    target = source + [.023, .011, -.002]
    target[25:50, 0] -= .08
    target[50:, 0] -= .16
    target[24, 1] += .006
    homogeneous = [np.arange(i,i+3) for i in (50, 25, 0)]
    samples = np.array(homogeneous + [rng.choice(len(source), 3, replace=False) for _ in range(57)])
    original = [np.linalg.norm(transform(source, rigid(source[s], target[s])) - target, axis=1) < .006
                for s in samples]
    np.testing.assert_array_equal(consensus(source, target, samples), max(original, key=np.sum))
