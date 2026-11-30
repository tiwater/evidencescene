from types import SimpleNamespace

import cv2
import numpy as np

from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend


def test_independent_target_evidence_allows_a_real_quarter_turn():
    size = 128
    rng = np.random.default_rng(12)
    color = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), np.uint8)
    mask[20:108, 20:108] = 1
    depth = np.where(mask,800,0).astype(np.uint16)
    k = np.array([[110.,0,63.5],[0,110.,63.5],[0,0,1.]])
    def frame(rgb, z):
        return SimpleNamespace(color_rgb=rgb, mask=mask, depth_mm=z, intrinsics=k, evidence_hash="hash")
    reference = frame(color,depth)
    current = frame(cv2.rotate(color, cv2.ROTATE_90_CLOCKWISE),depth)
    backend = MultiviewRgbdBackend(device="cpu")
    backend._last_measured_pose = reference, np.eye(4), 0
    estimate = np.eye(4)
    estimate[:2,:2] = [[0,-1],[1,0]]
    accepted, evidence = backend._check_motion(current,estimate)
    np.testing.assert_array_equal(accepted,estimate)
    assert evidence["method"] == "large_motion_confirmed_by_target_reprojection"
    # The same pose cannot be accepted on a frame without supporting depth.
    # Only the last previously published source may be used to restore a map.
    restored = []
    def restore(observation, link, index=None):
        restored.append((observation, index))
        return link[0]
    backend._start_measured_map = restore
    rejected, evidence = backend._check_motion(frame(color,np.zeros_like(depth)),estimate)
    assert rejected is None and evidence["method"] == "unverified_pose_jump"
    assert len(restored) == 1 and restored[0][0] is reference and restored[0][1] == 0
