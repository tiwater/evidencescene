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
