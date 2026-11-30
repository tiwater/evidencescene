from types import SimpleNamespace

import numpy as np
import pytest

from evidencescene.tracking._measured_patch_gauge import MeasuredPatch, verify_patch
from evidencescene.tracking._multiview_cuda import cuda_available


def patch(mask, rgb, depth):
    k = np.array([[280.0, 0.0, 40.0], [0.0, 280.0, 32.0], [0.0, 0.0, 1.0]])
    frame = SimpleNamespace(
        color_rgb=rgb, mask=mask, depth_mm=depth, intrinsics=k, evidence_hash="test"
    )
    return MeasuredPatch(frame)


@pytest.mark.skipif(not cuda_available(), reason="CUDA required")
def test_material_motion_needs_an_observed_boundary_and_loses_on_occlusion():
    y, x = np.mgrid[:64, :80]
    mask = (x >= 32) & (x < 48) & (y >= 24) & (y < 37)
    rng = np.random.default_rng(341)
    color = np.zeros((*mask.shape, 3), np.uint8)
    color[mask] = rng.integers(30, 220, (mask.sum(), 3), dtype=np.uint8)
    depth = np.where(mask, 900 + (x - 32), 1350).astype(np.uint16)
    source = patch(mask, color, depth)
    assert source.ready
    assert verify_patch(source, source, np.eye(4)) is not None
    # This supplied mask now covers a continuous nearer sheet. Its unchanged
    # outline and the stationary background cannot certify the old material.
    flat = patch(mask, color, np.full_like(depth, 700))
    assert not flat.ready
    assert verify_patch(source, flat, np.eye(4)) is None
    moved = np.eye(4)
    moved[0, 3] = 0.045
    assert verify_patch(source, source, moved) is None


@pytest.mark.skipif(not cuda_available(), reason="CUDA required")
def test_matching_camera_motion_is_ambiguous_on_half_turn_symmetric_texture():
    y, x = np.mgrid[:64, :80]
    radius = (x - 40) ** 2 + (y - 32) ** 2
    mask = radius <= 81
    depth = np.where(mask, 900, 1400).astype(np.uint16)
    gray = np.where(mask, 50 + 5 * (radius % 23), 0).astype(np.uint8)
    surface = patch(mask, np.repeat(gray[:, :, None], 3, axis=2), depth)
    assert surface.ready
    assert verify_patch(surface, surface, np.eye(4)) is None
