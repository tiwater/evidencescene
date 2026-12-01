from types import SimpleNamespace

import numpy as np

from evidencescene.tracking._temporal_bearing_pose import project, triangulated
from evidencescene.tracking._temporal_bearing_recovery import (
    TargetView,
    TemporalBearingRecovery,
)


def test_landmarks_require_metric_parallax_and_consistent_disjoint_views():
    k = np.array([[580, 0, 320], [0, 580, 240], [0, 0, 1.0]])
    xyz = np.array(
        [[-0.1, 0.05, 0.8], [0.05, 0.1, 0.6], [0.01, -0.06, 0.85], [0.03, 0.03, 0.9]]
    )
    poses = []
    for dx in np.linspace(-0.12, 0.12, 12):
        pose = np.eye(4)
        pose[0, 3] = dx
        poses.append((None, None, pose))
    uv = np.stack([project(xyz, row[2], k)[0] for row in poses])
    uv[1:9, 2] = np.nan
    uv[::2, 3, 1] += 8
    valid, points = triangulated(poses, uv, k)
    np.testing.assert_equal(valid, [True, True, False, False])
    np.testing.assert_allclose(points[valid], xyz[valid], atol=1e-10)
    still = [poses[0]] * 12
    uv = np.stack([project(xyz, row[2], k)[0] for row in still])
    assert not triangulated(still, uv, k)[0].any()


def test_bounded_target_observations_preserve_sensor_samples_and_skip_flow_on_known_poses():
    mask = np.zeros((240, 320), bool)
    mask[40:70, 70:110] = True
    depth = np.arange(mask.size, dtype=np.uint16).reshape(mask.shape)
    image = np.zeros((*mask.shape, 3), np.uint8)
    frame = SimpleNamespace(
        mask=mask, depth_mm=depth, color_rgb=image, evidence_hash="sensor"
    )
    view = TargetView.read(frame, 0, np.eye(4))
    uv = np.array([[72, 42], [88, 55], [108, 68]], float)
    np.testing.assert_allclose(
        view.sample(uv * view.scale + view.origin),
        np.column_stack((uv, depth[uv[:, 1].astype(int), uv[:, 0].astype(int)])),
    )
    assert not np.shares_memory(view.depth, depth)

    def unexpected():
        raise AssertionError("flow should not run when the SDK provides a pose")

    state = TemporalBearingRecovery()
    assert state.update(frame, 0, None, unexpected) is None
    for i in range(1, 101):
        assert state.update(frame, i, np.eye(4), unexpected) is None
    assert len(state.recent) == 12 and state.recent[0].index == 89
    assert state.update(frame, 103, None, unexpected) is None
    assert not state.recent
