import cv2
import numpy as np
import pytest

from evidencescene.tracking._multiview_edges import edge_samples, refine_edge_pose
from evidencescene.tracking._multiview_registration import (
    direct,
    samples,
    supported_depth,
)


def test_cuda_pose_updates_agree_with_cpu_on_displaced_rgbd():
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not devices:
        pytest.skip("no CUDA device")
    from evidencescene.tracking._multiview_cuda import CudaRegistration

    gpu = CudaRegistration()
    y, x = np.indices((96, 120))
    gray = np.random.default_rng(2).integers(0, 256, x.shape, dtype=np.uint8)
    mask = ((x > 21) & (x < 91) & (y > 17) & (y < 76)).astype(np.uint8)
    depth = 0.65 + 0.0002 * x + 0.0001 * y
    k = np.array([[240.0, 0.0, 60.0], [0.0, 240.0, 48.0], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    seed = pose.copy()
    seed[:3, :3] = cv2.Rodrigues(np.array([0.002, -0.004, 0.005]))[0]
    seed[:3, 3] = [0.002, 0.001, 0.0005]
    views = [samples(gray, mask, depth, k, pose)]
    mm = np.rint(depth * 1000).astype(np.uint16)
    mm[30:34, 44:47] = 0
    cpu_mask, cpu_depth = supported_depth(mask, mm * 0.001)
    cuda_mask, cuda_depth = gpu.prepare_depth(mask, mm)
    np.testing.assert_array_equal(cuda_mask, cpu_mask)
    np.testing.assert_allclose(cuda_depth, cpu_depth, atol=1e-12)
    strip = np.full((1, 11), 700, np.uint16)
    strip[0, 5] = 0
    strip_mask = np.ones(strip.shape, np.uint8)
    actual_strip = gpu.prepare_depth(strip_mask, strip)
    expected_strip = supported_depth(strip_mask, strip * 0.001)
    for actual, expected in zip(actual_strip, expected_strip, strict=True):
        np.testing.assert_allclose(actual, expected)
    for corner in ((0, 0), (80, 60)):
        x0, y0 = corner
        region = np.zeros_like(mask)
        region[y0:y0+36, x0:x0+40] = 1
        region[y0+9:y0+11, x0+10:x0+12] = 0
        for raw_depth in (mm, mm.astype(float) + 0.25):
            expected_mask, expected_z = supported_depth(region, raw_depth * 0.001)
            actual_mask, actual_z = gpu.prepare_depth(region, raw_depth)
            np.testing.assert_array_equal(actual_mask, expected_mask)
            np.testing.assert_allclose(actual_z, expected_z, rtol=0, atol=2e-14)
    reference = direct(seed, views, gray, mask, depth, k)
    measured = gpu.direct(seed, views, gray, mask, depth, k)
    assert not np.allclose(reference, seed)
    np.testing.assert_allclose(measured, reference, atol=1e-7)
    observation = edge_samples(gray, mask, depth, k)
    sources = [(observation[2], observation[3])]
    reference = refine_edge_pose(seed, sources, observation, k)
    measured = gpu.edges(seed, sources, observation, k)
    assert not np.allclose(reference, seed)
    np.testing.assert_allclose(measured, reference, atol=1e-7)
    rng = np.random.default_rng(9)
    descriptors = rng.random((43, 128), dtype=np.float32)
    candidates = descriptors[::-1].copy()
    candidates[1] = candidates[2]  # tied nearest must fail the ratio test
    from evidencescene.tracking._multiview_registration import PatchKeyframes

    expected = PatchKeyframes().match_descriptors(descriptors, candidates)
    actual = gpu.match_descriptors(
        gpu.store_descriptors(descriptors), gpu.store_descriptors(candidates)
    )
    np.testing.assert_array_equal(actual, expected)
    assert min(gpu.calls.values()) > 0


def test_depth_transfers_preserve_unmasked_rows_and_camera_borders():
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not devices:
        pytest.skip("no CUDA device")
    from evidencescene.tracking._multiview_cuda import CudaRegistration
    from evidencescene.tracking._multiview_registration import supported_depth

    gpu = CudaRegistration()
    rng = np.random.default_rng(21)
    depth = rng.integers(500, 950, (51, 83), dtype=np.uint16)
    for ys, xs in ((slice(2, 13), slice(31, 59)), (slice(44, 51), slice(0, 7)), (slice(0), slice(0))):
        mask = np.zeros_like(depth, np.uint8)
        mask[ys, xs] = 1
        for z in (depth[:, ::-1], depth[:, ::-1].astype(float) + .25):
            expected = supported_depth(mask, z * .001)
            actual = gpu.prepare_depth(mask, z)
            np.testing.assert_array_equal(expected[0], actual[0])
            np.testing.assert_array_equal(expected[1], actual[1])


def test_cuda_readonly_cache_and_multiview_pack_slots():
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not devices:
        pytest.skip("no CUDA device")
    from evidencescene.tracking._multiview_cuda import CudaRegistration

    gpu = CudaRegistration()
    writable = np.ones((16, 3), dtype=np.float64)
    readonly = writable.copy()
    readonly.setflags(write=False)
    with gpu.device, cp.cuda.using_allocator(gpu.pool.malloc):
        w1 = gpu._upload_cached(writable, np.float64)
        w2 = gpu._upload_cached(writable, np.float64)
        assert w1 is not w2
        r1 = gpu._upload_cached(readonly, np.float64)
        r2 = gpu._upload_cached(readonly, np.float64)
        assert r1 is r2

    # Verify >4 views fallback concatenation agrees with CPU direct().
    y, x = np.indices((64, 80))
    gray = np.random.default_rng(7).integers(0, 256, x.shape, dtype=np.uint8)
    mask = ((x > 12) & (x < 68) & (y > 10) & (y < 54)).astype(np.uint8)
    depth = 0.65 + 0.0002 * x + 0.0001 * y
    k = np.array([[180.0, 0.0, 40.0], [0.0, 180.0, 32.0], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    seed = pose.copy()
    seed[:3, :3] = cv2.Rodrigues(np.array([0.002, -0.003, 0.004]))[0]
    seed[:3, 3] = [0.001, -0.001, 0.0005]
    view = samples(gray, mask, depth, k, pose)
    views = [view] * 5
    np.testing.assert_allclose(
        gpu.direct(seed, views, gray, mask, depth, k),
        direct(seed, views, gray, mask, depth, k),
        atol=1e-7,
    )


def test_sparse_first_map_recovers_from_disjoint_ranges_after_primary_abstention(monkeypatch):
    from dataclasses import replace

    from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
    from evidencescene.tracking import MultiviewRgbdBackend
    from evidencescene.tracking._multiview_cuda import cuda_available

    if not cuda_available():
        pytest.skip("no CUDA device")
    y, x = np.indices((100, 160))
    rgb = np.random.default_rng(35).integers(0, 256, (100, 160, 3), dtype=np.uint8)
    mask = (x >= 10) & (x < 150) & (y > 10) & (y < 90)
    depth = (600 + 5 * np.sin(x / 13) + 7 * np.cos(y / 11)).astype(np.uint16)
    first = RegisteredBundleTrackInput(
        ("lab", "sparse", "cam", "epoch", "color", "rgbd", "item"),
        1, 1, rgb, np.where(mask & (x < 42), depth, 0), mask,
        np.array([[220., 0, 80.], [0, 220., 50.], [0, 0, 1.]]), "sparse",
    )
    backend = MultiviewRgbdBackend(device="cuda")
    try:
        initial = backend.track_registered(first)
        assert initial["status"] == "candidate"
        assert initial["initial_geometry_evidence"] is None
        # The second measured surface has no overlap with the first one.
        second = replace(first, depth_mm=np.where(mask & (x > 72), depth, 0),
                         color_timestamp_ns=2, depth_timestamp_ns=2)
        # Exercise the fallback regardless of whether the primary solver can
        # solve this synthetic pair from appearance alone.
        monkeypatch.setattr(backend._tracker, "update_rgbd", lambda *args, **kwargs: None)
        recovered = backend.track_registered(second)
        assert recovered["status"] == "candidate"
        link = recovered["metric_link_evidence"]
        assert link["source_hash"] == first.evidence_hash
        assert link["target_hash"] == second.evidence_hash
        assert link["validated_points"] >= 4
        assert recovered["tracking_gauge_reference"] == initial["tracking_gauge_reference"]
        np.testing.assert_allclose(recovered["camera_from_object"], np.eye(4), atol=0.004)
    finally:
        backend.close()


def test_depth_rays_falsify_a_rotation_but_cannot_distinguish_identical_poses():
    from types import SimpleNamespace

    from evidencescene.tracking._multiview_cuda import cuda_available
    if not cuda_available():
        pytest.skip("no CUDA device")
    from evidencescene.tracking._free_space_pose import Surface, validate_correction

    y, x = np.indices((100, 140))
    mask = (x > 15) & (x < 125) & (y > 10) & (y < 90)
    raised = (x > 31) & (x < 52) & (y > 19) & (y < 79)
    depth = np.where(mask, np.where(raised, 540, 600), 950).astype(np.uint16)
    frame = SimpleNamespace(
        mask=mask, depth_mm=depth, color_rgb=np.zeros((*mask.shape, 3), np.uint8)+128,
        intrinsics=np.array([[200., 0, 70], [0, 200., 50], [0, 0, 1.]]),
    )
    surface = Surface(frame)
    correct = np.eye(4)
    wrong = np.diag([-1., -1., 1., 1.])
    check = validate_correction(surface, surface, wrong, correct)
    assert check["forward"]["lower_bound"] > 0
    assert check["reverse"]["improved_cells"] >= 3
    assert validate_correction(surface, surface, correct, wrong) is None
    assert validate_correction(surface, surface, correct, correct) is None
