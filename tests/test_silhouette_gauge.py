from types import SimpleNamespace

import numpy as np
import pytest

from evidencescene.tracking._silhouette_gauge import SilhouetteGauge


def make_frame(mask, digest):
    y, x = np.indices(mask.shape)
    return SimpleNamespace(mask=mask, intrinsics=np.array([[70., 0, 30], [0, 70., 30], [0, 0, 1]]),
                           color_rgb=np.repeat(((x + y) % 255).astype(np.uint8)[:, :, None], 3, axis=2),
                           depth_mm=np.full(mask.shape, 1000, np.uint16), evidence_hash=digest)


def test_gauge_requires_changed_viewpoint_and_rejects_incompatible_foreground():
    cupy = pytest.importorskip("cupy")
    if not cupy.cuda.is_available():
        pytest.skip("CUDA unavailable")
    mask = np.zeros((64, 64), np.uint8)
    mask[10:38, 10:20] = 1
    first = make_frame(mask, "first")
    origin = SimpleNamespace(first_depth=first.depth_mm, first_mask=mask,
                             evidence="first", intrinsics=first.intrinsics)
    gauge = SilhouetteGauge(origin)
    background = (np.eye(4), None, None, {})
    assert gauge.check(first, background) is None
    assert len(gauge.witnesses) == 1
    assert gauge.check(make_frame(mask, "same-camera"), background) is None
    assert len(gauge.witnesses) == 1
    displaced = np.roll(mask, 34, axis=1)
    moved = np.eye(4)
    moved[0, 3] = .025
    assert gauge.check(make_frame(displaced, "object-moved"), (moved, None, None, {})) is None
    assert len(gauge.witnesses) == 1
