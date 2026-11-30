from types import SimpleNamespace

import cv2
import numpy as np

from evidencescene.tracking._surface_recovery import surface_link


def test_recover_measured_motion_and_reject_mask_only_motion():
    rng = np.random.default_rng(53)
    rgb = cv2.GaussianBlur(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8), (3, 3), .6)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[30:90, 40:110] = True
    intrinsics = np.array([[240., 0, 80.], [0, 240., 60.], [0, 0, 1.]])

    def frame(color, region, key):
        return SimpleNamespace(color_rgb=color, mask=region, depth_mm=(region * 1000).astype(np.uint16),
                               intrinsics=intrinsics, evidence_hash=key)

    orig = frame(rgb, mask, "old")
    moved = frame(np.roll(rgb, 8, axis=1), np.roll(mask, 8, axis=1), "new")
    transform, evidence = surface_link(orig, moved)
    np.testing.assert_allclose(transform[:3, 3], [8/240, 0, 0], atol=.001)
    np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=.001)
    assert evidence["source_hash"] == "old" and evidence["target_hash"] == "new"
    assert evidence["texture_confirmations"] >= 3
    blank = np.full_like(rgb, 128)
    assert surface_link(frame(blank, mask, "a"), frame(blank, moved.mask, "b")) is None
    moved.depth_mm[:] = 0
    assert surface_link(orig, moved) is None
