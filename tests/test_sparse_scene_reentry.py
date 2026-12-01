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


@pytest.mark.parametrize("density", [0.0, 0.09, 0.45, 1.0])
def test_cuda_range_footprint_matches_native_scipy_lookup(density):
    cp = pytest.importorskip("cupy")
    from evidencescene.tracking._multiview_cuda import cuda_available

    if not cuda_available():
        pytest.skip("CUDA unavailable")
    import cv2
    from scipy.ndimage import distance_transform_edt
    from evidencescene.tracking._sparse_measured_surface import measured_footprint

    rng = np.random.default_rng(17)
    h, w = 53, 77
    z = rng.integers(660, 690, (h, w), dtype=np.uint16)
    z[rng.random(z.shape) >= density] = 0
    y, x = np.indices(z.shape)
    mask = ((x + 2*y) % 21 < 15).astype(np.uint8)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    good, low, contact, membership, color = measured_footprint(z, mask, rgb)
    disk = ((x[:5,:5]-2)**2 + (y[:5,:5]-2)**2 <= 4).astype(np.uint8)
    counts = cv2.filter2D((z>0).astype(np.float32), -1, disk, borderType=cv2.BORDER_CONSTANT)
    distance, (ny, nx) = distance_transform_edt(z == 0, return_indices=True)
    valid = (distance <= 2) & (counts >= 3)
    expected_low = cv2.erode(np.where(z > 0, z, np.uint16(65535)), disk,
                             borderType=cv2.BORDER_CONSTANT, borderValue=65535)
    np.testing.assert_array_equal(low.get(), np.where(valid, expected_low, 0))
    np.testing.assert_array_equal(contact.get(), np.where(valid, z[ny,nx], 0))
    np.testing.assert_array_equal(membership.get(), np.where(valid, mask[ny,nx], 0))
    np.testing.assert_array_equal(color.get()[valid], rgb[ny,nx][valid])
    padded = np.pad(z.astype(int)*mask, 2)
    neighbors = [padded[dy:dy+h,dx:dx+w] for dy,dx in zip(*np.nonzero(disk))]
    consistent = sum(((near>0) & (abs(near - z)<15)).astype(int) for near in neighbors)
    expected = (z>0) & (cv2.erode(mask,np.ones((3,3),np.uint8))>0) & (consistent>=3)
    np.testing.assert_array_equal(good, expected)


def test_reciprocal_exterior_requires_depth_agreement_in_both_views():
    from evidencescene.tracking._exterior_range_flow import MeasuredExterior, reciprocal_sparse_motion

    rng = np.random.default_rng(77)
    h,w = 240,320
    rgb = rng.integers(0,256,(h,w,3),dtype=np.uint8)
    y,x = np.indices((h,w))
    depth = np.asarray(650 + x//4 + y//8, dtype=np.uint16)
    k = np.array([[350.,0,w/2],[0,350.,h/2],[0,0,1.]])
    def make(color,z):
        return MeasuredExterior(SimpleNamespace(intrinsics=k,color_rgb=color,depth_mm=z,
                                                mask=np.zeros((h,w),bool)))
    first = make(rgb,depth)
    shifted = np.roll(rgb,2,axis=1)
    ranges = np.roll(depth,2,axis=1)
    good = reciprocal_sparse_motion(first, make(shifted,ranges))
    assert good is not None and good[1]["closure_angle_deg"] < 2
    assert good[1]["forward_fit"]["measured_validation_ranges"] >= 6
    assert good[1]["reverse_fit"]["measured_validation_ranges"] >= 6
    assert reciprocal_sparse_motion(first,make(shifted,ranges+80)) is None
