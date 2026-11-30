import numpy as np
import pytest

from evidencescene.tracking._grasp_support import GraspSupport


def test_only_observed_co_motion_establishes_an_attachment():
    tracker = GraspSupport.__new__(GraspSupport)
    tracker.geometry = np.array([0., 0., 1., 1.]), .04, "initial"
    tracker.anchor = None
    tracker.references = []
    rng = np.random.default_rng(1)
    hand = rng.uniform(-.04, .04, (21, 3)) + [0., 0., 1.]
    surface = rng.uniform(-.02, .02, (80, 3)) + [0., 0., 1.]
    pose = np.eye(4)
    tracker._observe(hand, "Right", pose, surface, "first")
    tracker._observe(hand, "Right", pose, surface, "still")
    assert tracker.anchor is None
    shifted = pose.copy()
    shifted[0, 3] = .06
    tracker._observe(hand, "Right", shifted, surface + [0.06, 0., 0.], "object-alone")
    assert tracker.anchor is None
    tracker._observe(hand + [.06, 0., 0.], "Right", shifted, surface + [.06, 0., 0.], "together")
    assert tracker.anchor[4:] == ("together", "first")


def test_corrupt_model_rejected_before_detector_initialization(tmp_path):
    weights = tmp_path / "hand.task"
    weights.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="pinned model"):
        GraspSupport(weights)
