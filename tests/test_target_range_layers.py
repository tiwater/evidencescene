from types import SimpleNamespace

import numpy as np

from evidencescene.tracking._target_range_layers import target_ranges


def observation(depth, mask):
    intrinsics = np.array([[520.0, 0, 32.0], [0, 520.0, 32.0], [0, 0, 1]])
    return SimpleNamespace(depth_mm=depth, mask=mask, intrinsics=intrinsics)


def test_excludes_only_background_connected_to_matching_exterior_ranges():
    mask = np.zeros((64, 64), bool)
    mask[8:56, 8:56] = True
    previous = observation(np.where(mask, 700, 1500).astype(np.uint16), mask)
    depth = previous.depth_mm.copy()
    depth[8:56, 46:56] = 1500
    depth[30:36, 28:36] = 1500
    raw = depth.copy()
    selected, evidence = target_ranges(observation(depth, mask), previous)
    np.testing.assert_array_equal(depth, raw)
    assert evidence["excluded_readings"] == 480
    assert (selected[8:56, 46:56] == 0).all()
    assert (selected[30:36, 28:36] == 1500).all()
    np.testing.assert_array_equal(selected[~mask], depth[~mask])


def test_uncorroborated_layers_leave_all_registered_ranges_intact():
    mask = np.zeros((48, 64), bool)
    mask[6:42, 6:58] = True
    depth = np.where(mask, 700, 0).astype(np.uint16)
    depth[6:35, 42:58] = 1600
    frame = observation(depth, mask)
    selected, evidence = target_ranges(frame, frame)
    assert selected is depth and evidence is None
    depth[~mask] = 1600
    prior = observation(np.full_like(depth, 1200), mask)
    selected, evidence = target_ranges(frame, prior)
    assert selected is depth and evidence is None
