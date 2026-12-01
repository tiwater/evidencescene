from types import SimpleNamespace

import numpy as np

from evidencescene.tracking._planar_grasp import PlanarGraspRecovery, plane
from evidencescene.tracking._planar_origin import check_origin


def frame():
    mask = np.zeros((96, 128), np.uint8)
    mask[28:62, 35:86] = 255
    mask[32:38, 67:76] = 0
    rgb = np.random.default_rng(314).integers(0, 255, (*mask.shape, 3), dtype=np.uint8)
    depth = np.full(mask.shape, 1040, np.uint16)
    depth[mask > 0] = 820
    return SimpleNamespace(
        mask=mask,
        color_rgb=rgb,
        depth_mm=depth,
        intrinsics=np.array([[180.0, 0.0, 64.0], [0.0, 180.0, 48.0], [0.0, 0.0, 1.0]]),
        evidence_hash="observation",
    )


def test_observed_plane_requires_two_dimensional_support():
    v = frame()
    result = plane(v.mask > 0, v.depth_mm, v.intrinsics)
    assert result is not None and abs(result[0][2]) > 0.999
    line = np.zeros_like(v.mask, bool)
    line[31, 20:110] = True
    assert plane(line, v.depth_mm, v.intrinsics) is None


def test_origin_accepts_distinctive_measured_material_and_detects_wrong_placement():
    v = frame()
    correct = check_origin(v, v, v.intrinsics, np.eye(4))
    assert correct["absolute"] and correct["rival_margin"] > 0.06
    wrong = np.eye(4)
    wrong[0, 3] = 0.35
    assert not check_origin(v, v, v.intrinsics, wrong)["absolute"]
    v.mask = v.mask > 0
    assert check_origin(v, v, v.intrinsics, np.eye(4)) == correct


def test_recovery_retains_only_bounded_prior_observations_and_requires_an_initial_pose():
    v = frame()
    tracker = PlanarGraspRecovery()
    marker = (None, None, "Right")
    for i in range(1, 15):
        assert tracker.update(v, i, marker, np.eye(4)) is None
    assert tracker.origin is None and not tracker.recent
    for i in range(15):
        assert tracker.update(v, i, marker, np.eye(4)) is None
    assert len(tracker.recent) == 8 and tracker.recent[0][1] == 7
    assert tracker.update(v, 85, marker, None) is None
    assert not tracker.recent and tracker.anchor is None
