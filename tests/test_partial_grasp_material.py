import numpy as np


def test_clipped_hand_reports_only_joints_measured_by_the_sensor():
    from types import SimpleNamespace
    from evidencescene.tracking._partial_grasp_material import partial_measured_hand

    uv = np.array(
        [(x, y) for y in (18, 29, 40) for x in (5, 17, 29, 41, 53, 65, 77)], dtype=float
    )
    uv[[1, 3]] = [[-2, 24], [-9, 32]]
    k = np.array([[240.0, 0.0, 50.0], [0.0, 240.0, 35.0], [0.0, 0.0, 1.0]])
    z = 0.8 + 0.004 * np.sin(np.arange(21))
    xyz = np.column_stack(((uv[:, 0] - 50) * z / 240, (uv[:, 1] - 35) * z / 240, z))
    world = xyz - [0.0, 0.0, 0.8]
    depth = np.zeros((70, 100), np.uint16)
    for n, (x, y) in enumerate(uv.astype(int)):
        if x >= 2 and n != 7:
            depth[y - 2 : y + 3, x - 2 : x + 3] = round(z[n] * 1000)
    frame = SimpleNamespace(mask=np.zeros_like(depth), depth_mm=depth, intrinsics=k)
    measured = partial_measured_hand(frame, uv / [100, 70], world)
    assert measured is not None
    observed = np.isfinite(measured).all(axis=1)
    np.testing.assert_array_equal(np.flatnonzero(~observed), [1, 3, 7])
    np.testing.assert_allclose(measured[observed], xyz[observed], atol=0.001)
    frame.mask[:] = 1
    assert partial_measured_hand(frame, uv / [100, 70], world) is None


def test_material_transfer_needs_agreeing_independent_anchors(monkeypatch):
    from types import SimpleNamespace
    from evidencescene.tracking import _partial_grasp_material as grasp

    rng = np.random.default_rng(16)
    hand = rng.normal(0.0, 0.03, (21, 3)) + [0.0, 0.0, 0.93]
    points = hand[:16].copy()
    colors = np.full((len(points), 3), 100, dtype=np.float32)
    frame = SimpleNamespace(evidence_hash="current")
    landmarks = (None, None, "Right")
    monkeypatch.setattr(grasp, "partial_measured_hand", lambda *args: hand)
    monkeypatch.setattr(grasp, "observed_material", lambda *args: (points, colors))
    state = grasp.PartialGraspMaterial()

    def anchor(index):
        return grasp.ContactView(
            index, hand, "Right", np.eye(4), points, colors, str(index)
        )

    state.anchors = [anchor(5)]
    assert state.update(frame, 8, landmarks, None, False) is None
    state.anchors.append(anchor(6))
    pose, log = state.update(frame, 8, landmarks, None, False)
    np.testing.assert_allclose(pose, np.eye(4), atol=1e-9)
    assert log["attachment_hashes"] == ["5", "6"]
    assert state.update(frame, 9, landmarks, pose, False) is None
    assert [a.index for a in state.anchors] == [5, 6]
    state.anchors[-1].pose[0, 3] = 0.075
    assert state.update(frame, 10, landmarks, None, False) is None
    assert state.update(frame, 11, None, None, False) is None
    assert not state.anchors


def test_contact_texture_cannot_be_replaced_by_range_alone():
    from evidencescene.tracking._partial_grasp_material import material_agreement

    points = np.array([[x * 0.02, y * 0.02, 1.0] for x in range(3) for y in range(3)])
    colors = np.zeros_like(points)
    assert material_agreement(points, colors, points, colors) == 1.0
    assert material_agreement(points, colors, points, colors + 100) == 0.0
    assert material_agreement(points, colors, points + [0.0, 0.3, 0.0], colors) == 0.0
