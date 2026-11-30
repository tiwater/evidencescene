import numpy as np

from evidencescene.tracking._independent_motion_paths import MotionPath, corroborate


def test_shared_intermediate_observation_cannot_confirm_two_paths():
    center = np.array([0., 0., 1., 1.])
    paths = [
        MotionPath(.2, np.eye(4), ("anchor-a", "occluded", "left")),
        MotionPath(.3, np.eye(4), ("anchor-b", "occluded", "right")),
    ]
    assert corroborate(paths, center) is None
    independent = MotionPath(.4, np.eye(4), ("anchor-c", "clear"))
    first, second = corroborate([*paths, independent], center)
    assert first is paths[0] and second is independent
    independent.pose[0, 3] = .05
    assert corroborate([*paths, independent], center) is None
