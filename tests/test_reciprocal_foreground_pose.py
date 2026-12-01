from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
from evidencescene.tracking import _reciprocal_foreground_pose as recovery


def test_metric_motion_requires_reciprocal_depth_and_held_out_pixel_support():
    rng = np.random.default_rng(731)
    k = np.array([[495., 0., 160.], [0., 490., 120.], [0., 0., 1.]])
    p = rng.uniform([50., 60.], [260., 170.], size=(150, 2))
    depth = rng.integers(500, 880, len(p), dtype=np.uint16)
    xyz = np.column_stack((p, np.ones(len(p)))) @ np.linalg.inv(k).T * (.001*depth[:, None])
    translated = xyz + np.array([.012, -.003, .018])
    image = translated @ k.T
    q = image[:, :2] / image[:, 2:]
    z = np.rint(translated[:, 2]*1000).astype(np.uint16)
    motion, _, support = recovery.metric_motion(k, p, q, depth, z)
    np.testing.assert_allclose(motion[:3, 3], [.012, -.003, .018], atol=1e-5)
    assert min(support) == 1.
    assert recovery.metric_motion(k, p, q, depth, np.zeros_like(z)) is None
    x, y = np.rint(p).astype(int).T
    split = (x//7 + 2*(y//7))%4 == 0
    q[split] += [15., -11.]
    assert recovery.metric_motion(k, p, q, depth, z) is None


def test_a_recovery_requires_two_ordinary_sources_and_never_seeds_itself(monkeypatch):
    state = recovery.ReciprocalForegroundRecovery()
    frame = SimpleNamespace(intrinsics=np.eye(3), evidence_hash="target")
    source = lambda i: SimpleNamespace(index=i, digest=str(i), pose=np.eye(4))
    monkeypatch.setattr(recovery, "crop", lambda frame:(np.zeros((224,224,3)), 1., np.zeros(2)))
    monkeypatch.setattr(recovery, "matched_points", lambda *args:(np.zeros((12,2)),)*4)
    monkeypatch.setattr(recovery, "metric_motion", lambda *args:(np.eye(4), np.array([0.,0.,1.]), [1.]*4))
    state.sources.append(source(0))
    assert state.update(frame, 8, None, lambda: None) is None
    state.sources.append(source(4))
    assert state.update(frame, 8, None, lambda: None, metric_pending=True) is None
    pose, evidence = state.update(frame, 8, None, lambda: None)
    np.testing.assert_array_equal(pose, np.eye(4))
    assert [w["source_frame"] for w in evidence["witnesses"]] == [4, 0]
    assert [s.index for s in state.sources] == [0, 4]
    assert state.update(frame, 21, None, lambda: None) is None
    assert not state.sources


def test_retained_source_has_a_bounded_sample_count():
    frame = SimpleNamespace(color_rgb=np.zeros((200, 200, 3),np.uint8),
                            depth_mm=np.full((200, 200),650,np.uint16),
                            mask=np.ones((200, 200),bool), evidence_hash="large")
    source = recovery.ForegroundSource.observe(frame, 0, np.eye(4))
    assert source.pixels.shape == (16384,2)
    assert source.colors.shape == (16384,3) and source.depths.shape == (16384,)
    assert source.crop.image.shape == (224,224,3)


def test_unresolved_first_pass_reuses_fits_and_admits_other_retained_views(monkeypatch):
    frame = SimpleNamespace(intrinsics=np.eye(3), evidence_hash="current")
    state = recovery.ReciprocalForegroundRecovery()
    for idx in (0, 3, 4, 6, 7):
        state.sources.append(SimpleNamespace(index=idx, digest=str(idx), pose=np.eye(4)))
    monkeypatch.setattr(recovery, "crop", lambda f: (np.zeros((4, 4, 3)), 1., np.zeros(2)))
    calls = []

    def matches(source, *args):
        calls.append(source.index)
        return (np.array([source.index]),)

    def measured(k, indices):
        return (np.eye(4), np.zeros(3), [1.]*4) if indices[0] in (3, 7) else None

    monkeypatch.setattr(recovery, "matched_points", matches)
    monkeypatch.setattr(recovery, "metric_motion", measured)
    _, event = state.update(frame, 8, None, lambda: None)
    assert [w["source_frame"] for w in event["witnesses"]] == [7, 3]
    assert calls == [0, 4, 6, 7, 3]
    assert [s.index for s in state.sources] == [0, 3, 4, 6, 7]


def test_group_screen_keeps_order_bounds_and_falls_back_on_limited_gpu(monkeypatch):
    calls = []

    def screen(group, *args):
        calls.append(group)
        if group[0] == 4:
            raise recovery.torch.cuda.OutOfMemoryError()
        return [group[-1]]

    monkeypatch.setattr(recovery, "_screen_group", screen)
    assert list(recovery._screen_sources(range(9), None, None, None)) == [3, 4, 5, 6, 7, 8]
    assert calls == [[0, 1, 2, 3], [4, 5, 6, 7]]
