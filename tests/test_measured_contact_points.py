import numpy as np

from evidencescene.tracking._grasp_support import contact_triangle


def test_contact_triangle_requires_separate_object_points_that_follow_hand():
    old = np.array([[0., 0., 1.], [.03, 0., 1.], [0., .025, 1.], [0., 0., 0.], [0., 0., 0.]])
    visible = np.array([True, True, True, False, False])
    motion = np.eye(4)
    motion[:3, 3] = [.03, .01, -.02]
    assert contact_triangle((old, visible), (old + motion[:3, 3], visible), motion) == [4, 8, 12]
    assert contact_triangle((old, visible), (old, visible), motion) is None
    old[2] = .5 * (old[0] + old[1])
    assert contact_triangle((old, visible), (old + motion[:3, 3], visible), motion) is None
