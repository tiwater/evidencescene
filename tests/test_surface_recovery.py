from types import SimpleNamespace

import cv2
import numpy as np

from evidencescene.tracking._surface_recovery import surface_link


def test_recover_measured_motion_and_reject_mask_only_motion():
    rng = np.random.default_rng(53)
    rgb = cv2.GaussianBlur(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8), (3, 3), .6)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[30:90, 40:110] = True
    intrinsics = np.array([[240., 0, 80.], [0, 240., 60.], [0, 0, 1.]])

    def frame(color, region, key):
        return SimpleNamespace(color_rgb=color, mask=region, depth_mm=(region * 1000).astype(np.uint16),
                               intrinsics=intrinsics, evidence_hash=key)

    orig = frame(rgb, mask, "old")
    moved = frame(np.roll(rgb, 8, axis=1), np.roll(mask, 8, axis=1), "new")
    transform, evidence = surface_link(orig, moved)
    np.testing.assert_allclose(transform[:3, 3], [8/240, 0, 0], atol=.001)
    np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=.001)
    assert evidence["source_hash"] == "old" and evidence["target_hash"] == "new"
    assert evidence["texture_confirmations"] >= 3
    blank = np.full_like(rgb, 128)
    assert surface_link(frame(blank, mask, "a"), frame(blank, moved.mask, "b")) is None
    moved.depth_mm[:] = 0
    assert surface_link(orig, moved) is None


def test_checked_gap_does_not_advance_primary_map(monkeypatch):
    from evidencescene.tracking import MultiviewRgbdBackend
    from evidencescene.tracking import _surface_recovery

    backend = MultiviewRgbdBackend(device="cpu")
    first = SimpleNamespace(mask=np.ones((4,4),bool), depth_mm=np.ones((4,4),np.uint16))
    anchor = np.eye(4)
    backend._last_measured_pose = first, anchor, 0
    step = np.eye(4)
    step[0,3] = .01
    monkeypatch.setattr(_surface_recovery, "surface_link", lambda a,b: (step, {"method":"measured"}))
    try:
        for i in (1,2):
            backend._index = i
            pose, log = backend._recover_gap(first)
            assert pose[0,3] == i*.01
            assert log["source_frame_index"] == i-1 and log["primary_anchor_frame_index"] == 0
            assert backend._last_measured_pose[2] == 0
            np.testing.assert_array_equal(backend._tracker.pose,np.eye(4))
        blank = SimpleNamespace(mask=first.mask,depth_mm=np.zeros_like(first.depth_mm))
        assert backend._recover_gap(blank) == (None,None)
        assert backend._gap_observation[2] == 2
    finally:
        backend.close()


def test_dense_cuda_link_needs_bidirectional_texture_and_range():
    import pytest
    from evidencescene.tracking._multiview_cuda import cuda_available
    from evidencescene.tracking._bidirectional_surface import dense_link

    if not cuda_available():
        pytest.skip("CUDA registration unavailable")
    y, x = np.mgrid[:80,:112]
    rng = np.random.default_rng(912)
    image = cv2.GaussianBlur(rng.integers(0,256,(80,112,3),dtype=np.uint8),(3,3),.7)
    region = (x>30)&(x<74)&(y>20)&(y<59)
    k = np.array([[230.,0,56.],[0,230.,40.],[0,0,1.]])
    def frame(rgb,mask,name):
        return SimpleNamespace(color_rgb=rgb,mask=mask,depth_mm=mask.astype(np.uint16)*800,
                               intrinsics=k,evidence_hash=name)
    first = frame(image,region,"first")
    moved = frame(np.roll(image,7,axis=1),np.roll(region,7,axis=1),"second")
    pose,log = dense_link(first,moved)
    np.testing.assert_allclose(pose[:3,3],[7*.8/230,0,0],atol=.002)
    np.testing.assert_allclose(pose[:3,:3],np.eye(3),atol=.002)
    assert log["source_hash"]=="first" and log["target_hash"]=="second"
    assert min(log[side]["checked_cells"] for side in ("forward","reverse"))>=4
    assert dense_link(first,frame(np.full_like(image,128),moved.mask,"flat")) is None


def test_projected_rays_distinguish_sensor_edge_from_object_crop():
    import pytest
    from evidencescene.tracking._bidirectional_surface import _SAMPLE, TargetSurface
    from evidencescene.tracking._multiview_cuda import cuda_available

    if not cuda_available():
        pytest.skip("CUDA required")
    import cupy as cp

    y, x = np.mgrid[:96, :144]
    mask = (x >= 0) & (x < 32) & (y > 20) & (y < 70)
    frame = SimpleNamespace(
        color_rgb=np.zeros((*mask.shape, 3), np.uint8), mask=mask,
        depth_mm=mask.astype(np.uint16)*1000, evidence_hash="border",
        intrinsics=np.array([[100., 0, 72.], [0, 100., 48.], [0, 0, 1.]]),
    )
    surface = TargetSurface(frame)
    assert surface.touches_edge
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[1, 0, 3] = .6    # All projected rays land in observed background.
    poses[2, 0, 3] = -.6   # All rays leave the camera field of view.
    residuals = surface.errors(surface, poses, 1, cp.RawKernel(_SAMPLE, "sample"), cp)
    np.testing.assert_array_equal(residuals[:,:,6].mean(axis=1), [1., 1., 0.])
    np.testing.assert_array_equal(residuals[:,:,5].mean(axis=1), [1., 0., 0.])


def test_only_coherent_nearer_exterior_depth_can_hide_a_source_ray():
    import cupy as cp
    from types import SimpleNamespace
    from evidencescene.tracking._bidirectional_surface import TargetSurface, _SAMPLE

    mask = np.zeros((76, 112), bool)
    mask[17:60, 16:95] = True
    depth = np.full(mask.shape, 1200, np.uint16)
    depth[mask] = 800
    frame = SimpleNamespace(color_rgb=np.zeros((*mask.shape, 3), np.uint8), mask=mask,
                            depth_mm=depth, evidence_hash="source", intrinsics=np.array(
                                [[200., 0, 56.], [0, 200., 38.], [0, 0, 1.]]))
    source = TargetSurface(frame)
    mask = mask.copy()
    mask[:, 34:70] = False
    depth = depth.copy()
    depth[:, 34:46] = 610
    depth[:, 46:58] = 1100
    depth[:, 58:70] = 0
    frame.mask, frame.depth_mm, frame.evidence_hash = mask, depth, "occluded"
    target = TargetSurface(frame)
    result = source.errors(target, np.eye(4)[None], 1, cp.RawKernel(_SAMPLE, "sample"), cp)
    xyz = source.xyz.get()
    u = np.rint(200 * xyz[:, 0] / xyz[:, 2] + 56).astype(int)
    for region, hidden in (((36, 44), 1), ((48, 56), 0), ((60, 68), 0), ((72, 90), 0)):
        keep = (u >= region[0]) & (u < region[1])
        assert keep.any()
        np.testing.assert_array_equal(result[0, keep, 7], hidden)
