from types import SimpleNamespace

import numpy as np
import pytest


def view(mask_dtype=np.uint8):
    y, x = np.indices((144, 192))
    texture = np.uint8((x * 19 + y * 5) % 237)
    rgb = np.stack([texture, 255 - texture, texture // 2], axis=2)
    mask = np.zeros(x.shape, dtype=mask_dtype)
    mask[43:101, 64:122] = 1
    depth = np.where(mask, 500, 800).astype(np.uint16)
    return SimpleNamespace(depth_mm=depth, color_rgb=rgb, mask=mask, evidence_hash="image",
                           intrinsics=np.array([[240., 0, 96], [0, 240., 72], [0, 0, 1.]]))


@pytest.mark.parametrize("dtype", [bool, np.uint8])
def test_occlusion_requires_a_closer_observed_surface(dtype):
    pytest.importorskip("cupy")
    from evidencescene.tracking._visible_surface import observations
    first, now = view(dtype), view(dtype)
    cut = np.s_[43:101, 64:82]
    now.mask[cut] = 0
    now.depth_mm[cut] = 350
    assert observations(first, now)["jointly_visible"] > 100
    now.depth_mm[cut] = 760
    assert observations(first, now) is None
    now = view(dtype)
    first.color_rgb[:] = 120
    now.color_rgb[:] = 120
    assert observations(first, now) is None


def test_recovery_cannot_anchor_itself_or_override_pending_metric_link(monkeypatch):
    pytest.importorskip("cupy")
    from evidencescene.tracking import _visible_surface as module
    sample = view()
    state = module.VisibleSurfaceRecovery()
    monkeypatch.setattr(module, "verify", lambda a,b: {"matched_cells": 10})
    for i in range(10):
        assert state.update(sample, i, np.eye(4), False) is None
    assert len(state.recent) == 5
    assert state.update(sample, 10, None, True) is None
    _, evidence = state.update(sample, 11, None, False)
    assert evidence["source_index"] == 0
    assert [r[0] for r in state.recent] == list(range(5,10))


def test_rival_pose_and_excluded_pixels_are_checked_on_cuda():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("requires CUDA")
    from evidencescene.tracking._visible_surface import verify
    first, now = view(), view()
    # Independently identifiable target texture on a planar measured square.
    rng = np.random.default_rng(12)
    first.color_rgb[43:101,64:122] = rng.integers(0,256,size=(58,58,3),dtype=np.uint8)
    now.color_rgb[:] = first.color_rgb
    assert verify(first, now)["validation"]["rival_margin"] > .06
    first.color_rgb[43:101,64:122] = 120
    now.color_rgb[:] = first.color_rgb
    assert verify(first, now) is None
