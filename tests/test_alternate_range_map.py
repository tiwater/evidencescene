from types import SimpleNamespace

import numpy as np

from evidencescene.tracking._alternate_range_map import AlternateRangeMap


def test_compact_ranges_do_not_allocate_a_second_tracker_and_history_is_bounded():
    model = AlternateRangeMap()
    k = np.array([[300, 0, 16], [0, 300, 12], [0, 0, 1.0]])
    f = SimpleNamespace(depth_mm=np.full((24, 32), 1000, np.uint16),
                        mask=np.ones((24, 32), bool), intrinsics=k)
    for index in range(38):
        assert model.update(f, index, np.eye(4), None) is None
    assert [a[2] for a in model.anchors] == [30, 32, 34, 36]
    assert model.tracker is None
    assert model.update(f, 38, None, None) is None
