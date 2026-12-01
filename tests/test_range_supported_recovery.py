import numpy as np

from evidencescene.tracking._range_supported_recovery import agree


def test_anchor_agreement_is_measured_at_the_object_and_checks_rotation():
    center = np.array([0.4, -0.2, 1.2, 1.0])
    motion = np.eye(4)
    motion[:3, 3] = [0.1, 0.3, -0.2]
    close = motion.copy()
    close[2, 3] += .01
    assert agree(motion, close, center)
    close[2, 3] += .02
    assert not agree(motion, close, center)
    turn = motion.copy()
    turn[:3, :3] = np.diag([-1, -1, 1])
    assert not agree(motion, turn, center)
