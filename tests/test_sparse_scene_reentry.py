from types import SimpleNamespace

import numpy as np
import pytest


def test_sparse_lookup_preserves_native_depth_mask_and_color():
    cp = pytest.importorskip("cupy")
    from evidencescene.tracking._multiview_cuda import cuda_available

    if not cuda_available():
        pytest.skip("CUDA unavailable")
    from evidencescene.tracking._sparse_measured_surface import SparseSurface

    h, w = 64, 80
    y, x = np.indices((h, w))
    bits = (x + y) % 2 == 0
    depth = np.where(bits, 700 + x % 7, 0).astype(np.uint16)
    mask = (x >= 8) & (x <= 70) & (y >= 8) & (y <= 55)
    rgb = np.stack((x, y, (x + y) % 255), axis=-1).astype(np.uint8)
    depth[25:38, 32:45] = 0
    frame = SimpleNamespace(
        color_rgb=rgb,
        depth_mm=depth,
        mask=mask,
        intrinsics=np.array([[100.0, 0, 40], [0, 100.0, 32], [0, 0, 1]]),
    )
    s = SparseSurface(frame)
    assert s.ready
    native_z, colors, membership, low = (
        cp.asnumpy(v) for v in (s.depth, s.color, s.mask, s.low)
    )
    assert low[31, 38] == 0 and native_z[31, 38] == 0
    good = low > 0
    ax, ay = colors[:, :, 0][good], colors[:, :, 1][good]
    assert np.all(np.hypot(x[good] - ax, y[good] - ay) <= 2)
    np.testing.assert_array_equal(native_z[good], depth[ay, ax])
    np.testing.assert_array_equal(membership[good], mask[ay, ax])


def test_camera_path_needs_a_published_surface_and_has_bounded_history(monkeypatch):
    pytest.importorskip("cupy")
    from evidencescene.tracking import _camera_surface_reentry as m

    s = m.CameraSurfaceReentry()
    monkeypatch.setattr(
        m.CameraObservation,
        "surface",
        property(lambda self: SimpleNamespace(ready=True)),
    )
    monkeypatch.setattr(
        m.CameraObservation, "alternatives", property(lambda self: object())
    )
    shift = np.eye(4)
    shift[0, 3] = 0.001
    monkeypatch.setattr(
        m.CameraObservation,
        "motion_from",
        lambda self, other, get_model: (
            shift,
            dict(method="synthetic", background_validation_inliers=100),
        ),
    )
    witnessed = False
    monkeypatch.setattr(
        m,
        "compare_surface_motion",
        lambda *args: {"fit": {}, "validation": {}} if witnessed else None,
    )
    pose = np.eye(4)
    for i in range(72):
        frame = SimpleNamespace(evidence_hash=f"ordinary{i}")
        assert s.update(frame, i, pose, None)[0] is None
    assert len(s.surfaces) == 8 and len(s.recent) == 8
    link, edge = s.update(SimpleNamespace(evidence_hash="missing72"), 72, None, None)
    assert (
        link is None
        and edge["local"]["length"] == 1
        and edge["local"]["source_frame_index"] < 72
    )
    assert not s.recent[-1].published_anchor
    witnessed = True
    link, edge = s.update(SimpleNamespace(evidence_hash="missing73"), 73, None, None)
    assert link[1]["path_sha256"] in [r["path_sha256"] for r in edge["paths"]]
    assert link[1]["source_frame_index"] < 72 and not s.recent[-1].published_anchor
    s.clear()
    assert s.update(SimpleNamespace(evidence_hash="missing74"), 74, None, None) == (
        None,
        None,
    )


def test_sparse_camera_composes_only_past_frames_and_preserves_source_gauge(monkeypatch):
    pytest.importorskip("cupy")
    from evidencescene.tracking import _camera_surface_reentry as m

    def translate(value):
        pose = np.eye(4)
        pose[0, 3] = value
        return pose

    calls = []
    def short_links(current, previous, unused):
        calls.append((previous.index, current.index))
        if current.index - previous.index > 3:
            return None
        return translate(.001 * (current.index - previous.index)), dict(
            method="measured", background_validation_inliers=40)

    monkeypatch.setattr(m.CameraObservation, "motion_from", short_links)
    monkeypatch.setattr(m.CameraObservation, "surface", property(
        lambda obs: SimpleNamespace(ready=True, index=obs.index)))
    monkeypatch.setattr(m.CameraObservation, "alternatives", property(lambda obs: None))
    monkeypatch.setattr(m, "compare_surface_motion", lambda source, *args:
                        {"fit": {}, "validation": {}} if source.index == 0 else None)
    state = m.CameraSurfaceReentry()
    record = {}
    for i in range(10):
        primary = translate(5 if i == 0 else -3) if i < 9 else None
        link, ev = state.update(SimpleNamespace(evidence_hash=f"frame-{i}"), i, primary, None)
        assert all(a < b <= i for a, b in calls)
        if ev:
            for edge in ev["edges"]:
                assert all(k in record for k in edge.get("component_edges", []))
                record[edge["edge_sha256"]] = edge
        if i < 8:
            assert not calls
    assert any("component_edges" in edge for edge in record.values())
    assert link[1]["source_frame_index"] == 0
    np.testing.assert_allclose(link[0], translate(5.009))
