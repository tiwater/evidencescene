import numpy as np
import pytest

from evidencescene.tracking._multiview_registration import first_surface_pixels


def test_first_pixel_preserves_cell_order_and_first_observation_on_odd_grid():
    rng = np.random.default_rng(31)
    for height, width in [(1, 1), (3, 3), (17, 7), (479, 641)]:
        x = rng.integers(width, size=1307)
        y = rng.integers(height, size=1307)
        cells = np.column_stack([x // 3, y // 3])
        expected = np.unique(cells, axis=0, return_index=True)[1]
        np.testing.assert_array_equal(first_surface_pixels(x, y, height), expected)


def test_motion_vote_groups_keep_order_counts_and_first_tie_under_wide_ranges():
    pytest.importorskip("cupy")
    from evidencescene.tracking._oriented_surface_pairs import motion_vote_counts

    rng = np.random.default_rng(5)
    keys = rng.integers(-10, 11, size=(99, 7), dtype=np.int64)
    keys = np.concatenate([keys[::-1], keys[3:9], keys])
    extreme = keys.copy()
    extreme[0, 0] = np.iinfo(np.int64).min
    extreme[1, 0] = np.iinfo(np.int64).max
    for rows in (keys, keys.astype(np.int32), keys[:, ::-1], keys[:1], np.zeros_like(keys), extreme):
        _, first, counts = np.unique(rows, axis=0, return_index=True, return_counts=True)
        result = motion_vote_counts(rows)
        np.testing.assert_array_equal(result[0], first)
        np.testing.assert_array_equal(result[1], counts)
