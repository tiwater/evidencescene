import numpy as np

from evidencescene.tracking._foreground_flow_gauge import verify_motion


def test_independently_moving_foreground_rejects_scene_transform():
    x, y = np.meshgrid(np.arange(6) * 16 + 12, np.arange(5) * 16 + 13)
    pixels = np.column_stack((x.ravel(), y.ravel()))
    k = np.array([[300, 0, 60], [0, 300, 45], [0, 0, 1]])
    z = 1000 + pixels[:, 0]
    measured = np.column_stack((pixels, z))
    pose = np.eye(4)
    pose[0, 3] = 0.05
    dest = pixels + np.column_stack((15000 / z, np.zeros(len(z))))
    assert verify_motion(measured, pixels, dest, k, pose)["checked_cells"] == 30
    assert verify_motion(measured, pixels, dest + [0, 10], k, pose) is None
    half = (pixels // 16).sum(axis=1) % 2 == 0
    inconsistent = dest.copy()
    inconsistent[half] += [7, 0]
    assert verify_motion(measured, pixels, inconsistent, k, pose) is None
    assert verify_motion(measured[half], pixels[half], dest[half], k, pose) is None
    pose[2, 3] = -3
    assert verify_motion(measured, pixels, dest, k, pose) is None


def test_measured_seeds_retain_native_ranges_and_exclude_background():
    from types import SimpleNamespace
    from evidencescene.tracking._foreground_flow_gauge import measured_seeds
    from evidencescene.tracking._temporal_bearing_recovery import TargetView

    mask = np.zeros((80, 96), bool)
    mask[8:72, 12:84] = True
    depth = np.zeros(mask.shape, np.uint16)
    depth[::4, 1::4] = 875
    depth[~mask] = 4000
    frame = SimpleNamespace(mask=mask, depth_mm=depth, color_rgb=np.zeros((80, 96, 3), np.uint8),
                            evidence_hash="test")
    view = TargetView.read(frame, 0, None)
    seeds, measured = measured_seeds(view, frame)
    assert len(seeds) > 12 and np.all(measured[:, 2] == 875)
    np.testing.assert_allclose((seeds - view.origin) / view.scale, measured[:, :2], atol=1e-4)
    assert len(np.unique(measured[:, :2] // 4, axis=0)) == len(measured)
    assert len(np.unique(np.rint(seeds).astype(int) // 8, axis=0)) == len(seeds)
    depth[:] = 0
    assert len(measured_seeds(view, frame)[0]) == 0


def test_three_view_motion_compares_target_points_in_the_original_camera():
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from evidencescene.tracking._foreground_flow_gauge import compare_motion_paths

    frame = SimpleNamespace(depth_mm=np.full((40, 50), 800, np.uint16),
                            mask=np.ones((40, 50), bool),
                            intrinsics=np.array([[300., 0, 25], [0, 300, 20], [0, 0, 1]]))
    a = np.eye(4)
    a[:3, :3] = Rotation.from_rotvec([.21, 0, .07]).as_matrix()
    a[:3, 3] = [.03, -.015, .02]
    b = np.eye(4)
    b[:3, :3] = Rotation.from_rotvec([0, .26, -.03]).as_matrix()
    b[:3, 3] = [.04, .02, -.01]
    assert compare_motion_paths(frame, b @ a, b @ a)["measured_points"] == 1024
    moved = b @ a
    moved[0, 3] += .03
    assert compare_motion_paths(frame, b @ a, moved) is None
    assert compare_motion_paths(frame, a, b) is None
    frame.depth_mm.fill(0)
    assert compare_motion_paths(frame, a, a) is None
