import cv2
import numpy as np
import pytest

from evidencescene.tracking._multiview_edges import _edge_reference, edge_samples, refine_edge_pose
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

    interior = tuple(values[observation[3]] for values in observation)
    references = [_edge_reference(interior, k, pose, oriented=True)]
    cpu_oriented = refine_edge_pose(seed, references, interior, k)
    assert not np.allclose(seed, cpu_oriented)
    np.testing.assert_allclose(gpu.edges(seed, references, interior, k), cpu_oriented, atol=1e-7)

    # Verify coupled sparse normal priors agree between CPU and CUDA on both direct and edges.
    from evidencescene.tracking._multiview_registration import lift

    sparse_uv = np.column_stack((np.linspace(28.0, 82.0, 16), np.linspace(24.0, 68.0, 16)))
    sparse_z = depth[np.rint(sparse_uv[:, 1]).astype(int), np.rint(sparse_uv[:, 0]).astype(int)]
    sparse_prior = (lift(sparse_uv, sparse_z, k), sparse_uv, sparse_z, k, 1.0)
    np.testing.assert_allclose(
        gpu.direct(seed, views, gray, mask, depth, k, sparse=sparse_prior),
        direct(seed, views, gray, mask, depth, k, sparse=sparse_prior),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        gpu.edges(seed, sources, observation, k, sparse=sparse_prior),
        refine_edge_pose(seed, sources, observation, k, sparse=sparse_prior),
        atol=1e-7,
    )

    # Verify occluder-aware contour filtering drops foreground-occluded boundary pixels
    # while keeping true silhouettes against farther background.
    occ_depth = depth.copy()
    occ_depth[:, :22] = 0.55  # closer external occluder on the left of mask (x > 21)
    occ_obs = edge_samples(gray, mask, occ_depth, k)
    clean_contour_n = int((~observation[3]).sum())
    occ_contour_n = int((~occ_obs[3]).sum())
    assert occ_contour_n < clean_contour_n - 20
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


def test_oblique_surface_normal_icp_and_rebase_cpu_cuda_parity():
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not devices:
        pytest.skip("no CUDA device")
    from evidencescene.tracking._multiview_cuda import CudaRegistration
    from evidencescene.tracking._multiview_registration import rebase_dense

    gpu = CudaRegistration()
    y, x = np.indices((80, 96))
    gray = np.random.default_rng(31).integers(0, 256, x.shape, dtype=np.uint8)
    mask = ((x > 16) & (x < 80) & (y > 14) & (y < 66)).astype(np.uint8)
    # Oblique two-faceted surface + isolated speckle holes + grazing/incompatible outlier normals
    depth = np.where(x < 48, 0.70 + 0.0022 * (x - 48), 0.70 - 0.0018 * (x - 48)) + 0.0008 * (y - 40)
    depth[30, 30] = 0.0
    k = np.array([[220.0, 0.0, 48.0], [0.0, 220.0, 40.0], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    pts, aux = samples(gray, mask, depth, k, pose)
    # Flip a subset of normals to verify normal-compatibility rejection matches CPU & CUDA
    aux_mod = aux.copy()
    aux_mod[:15, 1:] *= -1.0
    aux_mod.setflags(write=False)
    corr = np.eye(4)
    corr[:3, :3] = cv2.Rodrigues(np.array([0.05, -0.04, 0.03]))[0]
    corr[:3, 3] = [0.01, -0.005, 0.002]
    rebased = rebase_dense((pts, aux_mod), corr)
    seed = np.linalg.inv(corr)
    seed[:3, :3] = cv2.Rodrigues(np.array([0.003, -0.002, 0.004]))[0] @ seed[:3, :3]
    seed[:3, 3] += [0.0015, -0.001, 0.0008]
    cpu_pose = direct(seed, [rebased], gray, mask, depth, k)
    cuda_pose = gpu.direct(seed, [rebased], gray, mask, depth, k)
    np.testing.assert_allclose(cuda_pose, cpu_pose, atol=1e-7)


def test_step_symmetric_surface_depth_cpu_cuda_bit_exact_and_step_preservation():
    from evidencescene.tracking._multiview_registration import surface_depth

    # 1. Exact tilted plane in inverse depth: 1/Z(x, y) = w0 + wx*x + wy*y
    yy, xx = np.indices((64, 80))
    inv_z_true = (1.0 / 0.65) + 0.0018 * (xx - 40) - 0.0012 * (yy - 32)
    z_true = 1.0 / inv_z_true
    mask = np.zeros_like(xx, dtype=np.uint8)
    mask[6:58, 8:72] = 1

    # Perturb interior pixel (30, 40) by +1.0 mm quantization spike -> denoised back to z_true!
    z_noisy = z_true.copy()
    z_noisy[30, 40] += 0.001
    denoised = surface_depth(z_noisy, mask, np.array([40]), np.array([30]))[0]
    assert abs(denoised - z_true[30, 40]) < 1e-12

    # 2. Adjacent 6 mm vertical step edge (within <9 mm single-side gate, blocked by inverse-depth 2nd diff!)
    z_step = np.full((64, 80), 0.650, dtype=np.float64)
    z_step[:, 41:] = 0.656
    preserved = surface_depth(z_step, mask, np.array([40]), np.array([30]))[0]
    assert preserved == 0.650

    # 3. Bit-exact CPU vs CUDA parity across conditioned foreground, borders, and out-of-bbox queries
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    if not devices:
        pytest.skip("no CUDA device")
    from evidencescene.tracking._multiview_cuda import CudaRegistration

    gpu = CudaRegistration()
    rng = np.random.default_rng(2026)
    raw_mm = np.rint(z_true * 1000.0).astype(np.uint16) + rng.integers(-1, 2, xx.shape, dtype=np.int16)
    raw_mm[:, 48:] += 6
    raw_u16 = raw_mm.astype(np.uint16)
    cond_mask, cond_depth = gpu.prepare_depth(mask, raw_u16)
    fx, fy = xx.ravel(), yy.ravel()
    expected = surface_depth(cond_depth, cond_mask, fx, fy)
    actual = gpu.sample_depth(cond_depth, cond_mask, fx, fy)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        gpu.sample_depth(cond_depth, cond_mask, np.empty(0, int), np.empty(0, int)),
        np.empty(0, np.float64),
    )


@pytest.mark.parametrize("edges", [False, True])
def test_unified_three_track_backend_cpu_cuda_parity(edges):
    from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
    from evidencescene.tracking import MultiviewRgbdBackend
    from evidencescene.tracking._multiview_cuda import cuda_available
    from test_sparse_init_bridge import _make_texture, _render_textured_plane_object

    if not cuda_available():
        pytest.skip("no CUDA device")

    tex = _make_texture(2026)
    k = np.array([[320.0, 0.0, 160.0], [0.0, 320.0, 120.0], [0.0, 0.0, 1.0]])
    rng = np.random.default_rng(77)

    frames = []
    for i in range(10):
        gt = np.eye(4, dtype=np.float64)
        gt[:3, :3] = cv2.Rodrigues(np.array([0.012 * i, -0.020 * i, 0.015 * i]))[0]
        gt[:3, 3] = [0.008 * i, -0.004 * i, 0.68 - 0.005 * i]
        rgb, depth_mm, mask = _render_textured_plane_object(
            gt, k, tex, exposure=0.60 if i == 0 else 1.0
        )
        if i == 0:
            # Sparse Frame-0 patch -> activates Track 1 sparse_initial_view + Frame-1 bridge
            ys, xs = np.nonzero(mask)
            cy_m, cx_m = int(np.median(ys)) + 8, int(np.median(xs)) + 14
            starved = np.zeros_like(depth_mm)
            starved[cy_m - 3 : cy_m + 4, cx_m - 3 : cx_m + 4] = depth_mm[
                cy_m - 3 : cy_m + 4, cx_m - 3 : cx_m + 4
            ]
            depth_mm = starved
        else:
            # Add +/-1 mm quantization jitter + closer external occluder outside mask
            jitter = rng.integers(-1, 2, depth_mm.shape, dtype=np.int16)
            depth_mm = np.where(mask, np.clip(depth_mm.astype(np.int32) + jitter, 1, 5000), 520).astype(
                np.uint16
            )
        frames.append(
            RegisteredBundleTrackInput(
                ("test", "unified", "cam0", "scene0", "color", "rgbd", "obj0"),
                (i + 1) * 33_333_333,
                (i + 1) * 33_333_333,
                rgb,
                depth_mm,
                mask,
                k,
                f"unified-{i}",
            )
        )

    outputs = {}
    for device in ("cpu", "cuda"):
        cv2.setRNGSeed(0)
        backend = MultiviewRgbdBackend(edge_refinement=edges, device=device)
        try:
            outputs[device] = [backend.track_registered(f) for f in frames]
        finally:
            backend.close()

    for r_cpu, r_gpu in zip(outputs["cpu"], outputs["cuda"], strict=True):
        assert r_cpu["status"] == r_gpu["status"] == "candidate"
        assert r_cpu["tracking_gauge_reference"] == r_gpu["tracking_gauge_reference"]
        assert r_cpu["tracking_gauge_reference"]["backend_frame_id"] == "000000"
        p_cpu = np.asarray(r_cpu["camera_from_object"], dtype=np.float64)
        p_gpu = np.asarray(r_gpu["camera_from_object"], dtype=np.float64)
        np.testing.assert_allclose(p_gpu, p_cpu, atol=2e-4)
