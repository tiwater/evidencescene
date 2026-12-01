from types import SimpleNamespace

import numpy as np

from evidencescene.tracking._stationary_exterior_ranges import StationaryExteriorRanges


def observation(color, depth, mask, stamp):
    return SimpleNamespace(color_rgb=color, depth_mm=depth, mask=mask, color_timestamp_ns=stamp)


def test_rejects_reobserved_exterior_only_under_stationary_camera_and_range_shift():
    rng = np.random.default_rng(28)
    rgb = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    far = np.full((256, 256), 1250, np.uint16)
    empty = np.zeros_like(far, dtype=bool)
    mask = empty.copy()
    mask[48:112, 48:112] = True
    mixed = far.copy()
    mixed[48:112, 48:72] = 800
    for current_rgb, should_filter in ((rgb, True), (np.roll(rgb, 8, axis=1), False)):
        bank = StationaryExteriorRanges()
        original = observation(rgb, far, empty, 1)
        assert bank.observe(original, far)[1] is None
        current = observation(current_rgb, mixed, mask, 2)
        depth, event = bank.observe(current, mixed)
        assert (event is not None) == should_filter
        assert (mixed == 0).sum() == 0
        if should_filter:
            np.testing.assert_array_equal(depth == 0, mask & (mixed == 1250))
        else:
            assert depth is mixed


def test_keeps_contact_with_background_when_target_range_median_is_stable():
    rng = np.random.default_rng(41)
    rgb = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    depth = np.full(rgb.shape[:2], 890, np.uint16)
    bank = StationaryExteriorRanges()
    mask = np.zeros(depth.shape, bool)
    bank.observe(observation(rgb, depth, mask, 1), depth)
    mask = mask.copy()
    mask[35:130, 60:130] = True
    current = depth.copy()
    current[40:125, 64:125] -= 10
    selected, event = bank.observe(observation(rgb, current, mask, 2), current)
    assert selected is current and event is None
