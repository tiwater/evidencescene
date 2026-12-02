import numpy as np
import pytest

from evidencescene.tracking.sparse_rgbd import SparseRgbdTracker


def test_sparse_rgbd_keeps_the_last_usable_reference_through_mask_loss():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(23)
    gray = rng.integers(0, 256, (100, 140), dtype=np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    depth = np.ones(gray.shape, np.float32)
    mask = np.ones(gray.shape, bool)
    tracker = SparseRgbdTracker([[160, 0, 70], [0, 160, 50], [0, 0, 1]], maximum_points=48)
    assert tracker.step(0, rgb, depth, ~mask).current_from_initial is None
    initial = tracker.step(1, rgb, depth, mask)
    np.testing.assert_array_equal(initial.current_from_initial, np.eye(4))
    initial.current_from_initial[:] = 0
    assert tracker.step(2, rgb, depth, ~mask).reason == "insufficient_correspondences"
    shifted = cv2.warpAffine(rgb, np.float32([[1, 0, 2], [0, 1, 0]]), gray.shape[::-1])
    estimate = tracker.step(3, shifted, depth, mask)
    assert estimate.reference_frame == 1 and 6 <= estimate.inliers <= estimate.correspondences <= 48
    np.testing.assert_allclose(estimate.current_from_initial[:3, 3], [2 / 160, 0, 0], atol=.008)
    np.testing.assert_allclose(estimate.current_from_initial[:3, :3], np.eye(3), atol=.008)
    with pytest.raises(ValueError, match="increasing"):
        tracker.step(3, shifted, depth, mask)


def test_multiframe_reference_falls_back_to_latest_on_visibility_change():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(471)
    rgb = rng.integers(0, 256, (100, 140, 3), dtype=np.uint8)
    depth = np.ones(rgb.shape[:2], np.float32)
    left = np.indices(depth.shape)[1] < 65
    tracker = SparseRgbdTracker([[160, 0, 70], [0, 160, 50], [0, 0, 1]], reference_interval=8)
    assert tracker.step(0, rgb, depth, left).reason == "initialized"
    assert tracker.step(1, rgb, depth, np.ones_like(left)).reference_frame == 0
    assert tracker.step(2, rgb, depth, np.ones_like(left)).reference_frame == 0
    changed = tracker.step(3, rgb, depth, ~left)
    assert changed.reference_frame == 2
    np.testing.assert_allclose(changed.current_from_initial, np.eye(4), atol=1e-4)
    assert tracker.step(4, rgb, depth, ~left).reference_frame == 3
