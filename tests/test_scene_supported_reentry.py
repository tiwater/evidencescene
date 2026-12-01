from types import SimpleNamespace

import cv2
import numpy as np

from evidencescene.tracking._multiview_registration import lift, transform
from evidencescene.tracking._scene_supported_reentry import corroborate, SceneSupportedReentry


def test_direct_target_pose_must_support_the_independent_background_motion():
    k = np.array([[275., 0., 80.], [0., 270., 65.], [0., 0., 1.]])
    x, y = np.meshgrid(np.arange(6)*16+25, np.arange(5)*16+18)
    pixels = np.column_stack((x.ravel(), y.ravel())).astype(float)
    z = 600 + (x.ravel() * 3 + y.ravel() ** 2) % 90
    ranges = np.column_stack((pixels, z))
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.array([.07, -.03, .06]))[0]
    pose[:3, 3] = [.032, -.004, .01]
    xyz = transform(lift(pixels, z*.001, k), pose)
    uvz = xyz @ k.T
    observed = uvz[:, :2] / uvz[:, 2:]
    depths = np.rint(xyz[:, 2]*1000)
    assert corroborate(ranges, pixels, observed, k, pose, depths)["rotation_disagreement_deg"] < .001
    assert corroborate(ranges, pixels, observed, k, np.eye(4), depths) is None
    assert corroborate(ranges, pixels, observed, k, pose, depths+50) is None
    held = (pixels//16).sum(axis=1) % 2 != 0
    slipped = observed.copy()
    slipped[held] += [8, 0]
    assert corroborate(ranges, pixels, slipped, k, pose, depths) is None
    assert corroborate(ranges[:4], pixels[:4], observed[:4], k, pose, depths[:4]) is None


def test_only_three_distinct_measured_views_can_be_retained():
    tracker = SceneSupportedReentry()
    frame = SimpleNamespace(depth_mm=np.full((20, 20), 800), mask=np.ones((20,20), bool))
    pose = np.eye(4)
    for i in range(103):
        tracker.observe(frame, pose, i)
    assert [x.index for x in tracker.windows] == [80, 96] and tracker.latest.index == 102
    pose[0,3] = 5.
    assert tracker.latest.pose[0,3] == 0
    tracker.observe(SimpleNamespace(depth_mm=np.zeros((20, 20)), mask=frame.mask),pose,103)
    assert tracker.latest.index == 102
