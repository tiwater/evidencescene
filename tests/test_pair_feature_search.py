import numpy as np
import pytest
from scipy.spatial import cKDTree


def test_cuda_search_preserves_original_neighbors_cutoff_and_ties():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("requires CUDA")
    from evidencescene.tracking._pair_feature_search import PairFeatureSearch
    rng = np.random.default_rng(42)
    features = rng.normal(size=(2001, 5))
    features[:6] = np.array([50., 0, 0, 0, 0])
    queries = np.vstack((rng.normal(size=(513, 5)), features[0], [51.35,0,0,0,0],
                         [100,0,0,0,0], [51.35 - 2e-14, 0,0,0,0]))
    tree = cKDTree(features)
    d, expected = tree.query(queries, k=3)
    search = PairFeatureSearch(features)
    np.testing.assert_array_equal(search.query(queries, 1.35), np.where(d < 1.35, expected, -1))
    assert search.query(queries[:0], 1.35).shape == (0,3)
    np.testing.assert_array_equal(search.query(queries[:16], 1.35), np.where(d[:16] < 1.35, expected[:16], -1))
