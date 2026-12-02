"""Unit tests for Frame-0 sparse depth initialization and backward 3D-to-2D + metric-ray bridge."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.tracking._multiview_cuda import cuda_available
from evidencescene.tracking._multiview_registration import (
    LandmarkViews,
    rebase_dense,
    supported_depth,
)
from evidencescene.tracking._sparse_init_bridge import (
    is_sparse_initial_support,
    sparse_initial_view,
)


def _render_textured_plane_object(
    pose_cam_from_obj: np.ndarray,
    k: np.ndarray,
    tex: np.ndarray,
    *,
    shape: tuple[int, int] = (240, 320),
    exposure: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a tilted textured 3D box-front in camera coordinates."""
    h, w = shape
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    # Object plane: X in [-0.07, 0.07], Y in [-0.055, 0.055], Z = 0.15 * X (tilted relief)
    R = pose_cam_from_obj[:3, :3]
    t = pose_cam_from_obj[:3, 3]
    # Normal of Z_obj - 0.15 * X_obj = 0 in object frame is n_obj = (-0.15, 0, 1)
    n_obj = np.array([-0.15, 0.0, 1.0], dtype=np.float64)
    n_cam = R @ n_obj
    rhs = float(n_cam @ t)

    yy, xx = np.indices((h, w), dtype=np.float64)
    ray_x = (xx - cx) / fx
    ray_y = (yy - cy) / fy
    denom = n_cam[0] * ray_x + n_cam[1] * ray_y + n_cam[2]
    z_cam = rhs / np.maximum(1e-6, denom)
    p_cam = np.stack((ray_x * z_cam, ray_y * z_cam, z_cam), axis=-1)
    p_obj = (p_cam - t) @ R

    inside = (
        (z_cam > 0.2)
        & (np.abs(p_obj[..., 0]) <= 0.070)
        & (np.abs(p_obj[..., 1]) <= 0.055)
    )
    th, tw = tex.shape
    tu = ((p_obj[..., 0] + 0.070) / 0.140 * (tw - 1)).astype(np.float32)
    tv = ((p_obj[..., 1] + 0.055) / 0.110 * (th - 1)).astype(np.float32)
    mapped = cv2.remap(
        tex,
        tu,
        tv,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=40,
    )
    bg = np.full((h, w), 35.0, dtype=np.float32)
    gray = np.where(inside, mapped * exposure, bg * exposure)
    gray_u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    rgb = np.repeat(gray_u8[:, :, None], 3, axis=2)
    depth_mm = np.where(inside, np.rint(z_cam * 1000.0), 0.0).astype(np.uint16)
    return rgb, depth_mm, inside


def _make_texture(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(50, 230, (48, 64), dtype=np.uint8)
    fine = cv2.resize(coarse, (256, 192), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    # Add crisp geometric markings for rich Shi-Tomasi & SIFT features
    for x in range(24, 240, 36):
        fine[:, x : x + 4] = 240.0
    for y in range(20, 180, 32):
        fine[y : y + 4, :] = 30.0
    return fine


def _rot_err_deg(a: np.ndarray, b: np.ndarray) -> float:
    tr = float(np.trace(a[:3, :3].T @ b[:3, :3]))
    return math.degrees(math.acos(min(1.0, max(-1.0, (tr - 1.0) * 0.5))))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("edges", [False, True])
def test_sparse_frame0_bridges_to_dense_frame1_in_initial_gauge(device, edges):
    if device == "cuda" and not cuda_available():
        pytest.skip("no CUDA device")

    tex = _make_texture(42)
    k = np.array([[320.0, 0.0, 160.0], [0.0, 320.0, 120.0], [0.0, 0.0, 1.0]])
    t0 = np.eye(4, dtype=np.float64)
    t0[:3, 3] = [0.01, -0.01, 0.68]

    poses_gt = []
    for i in range(6):
        p = np.eye(4, dtype=np.float64)
        p[:3, :3] = cv2.Rodrigues(np.array([0.015 * i, -0.025 * i, 0.020 * i]))[0]
        p[:3, 3] = [0.01 + 0.008 * i, -0.01 + 0.005 * i, 0.68 - 0.006 * i]
        poses_gt.append(p)

    cv2.setRNGSeed(0)
    backend = MultiviewRgbdBackend(edge_refinement=edges, device=device)
    try:
        estimates = []
        for i, gt in enumerate(poses_gt):
            rgb, depth_mm, mask = _render_textured_plane_object(
                gt, k, tex, exposure=0.58 if i == 0 else 1.0
            )
            if i == 0:
                # Starve Frame 0 to a single 7x7 = 49 px smooth patch away from grid lines
                ys, xs = np.nonzero(mask)
                cy_m, cx_m = int(np.median(ys)) + 8, int(np.median(xs)) + 14
                starved = np.zeros_like(depth_mm)
                starved[cy_m - 3 : cy_m + 4, cx_m - 3 : cx_m + 4] = depth_mm[
                    cy_m - 3 : cy_m + 4, cx_m - 3 : cx_m + 4
                ]
                # Ensure normal make_view returns None (< 6 corners on starved support)
                sup0, dep0 = supported_depth(mask.astype(np.uint8), starved * 0.001)
                assert LandmarkViews().make_view(rgb[:, :, 0], sup0, dep0, k, np.eye(4)) is None
                depth_mm = starved

            frame = RegisteredBundleTrackInput(
                ("test", "r200", "cam0", "scene0", "color", "rgbd", "obj0"),
                (i + 1) * 33_333_333,
                (i + 1) * 33_333_333,
                rgb,
                depth_mm,
                mask,
                k,
                f"ev-{i}",
            )
            out = backend.track_registered(frame)
            assert out["status"] == "candidate"
            assert out["tracking_gauge_reference"]["backend_frame_id"] == "000000"
            estimates.append(np.asarray(out["camera_from_object"], dtype=np.float64))

        gauge = np.linalg.inv(estimates[0]) @ poses_gt[0]
        for i in range(1, len(poses_gt)):
            pred = estimates[i] @ gauge
            assert _rot_err_deg(pred, poses_gt[i]) < 2.5
            assert float(np.linalg.norm(pred[:3, 3] - poses_gt[i][:3, 3])) < 0.008
    finally:
        backend.close()


def test_rescues_marginal_frame0_when_normal_frame1_wedges():
    tex = _make_texture(99)
    k = np.array([[320.0, 0.0, 160.0], [0.0, 320.0, 120.0], [0.0, 0.0, 1.0]])
    gt0 = np.eye(4, dtype=np.float64)
    gt0[:3, 3] = [0.0, 0.0, 0.70]
    gt1 = np.eye(4, dtype=np.float64)
    gt1[:3, :3] = cv2.Rodrigues(np.array([0.02, -0.04, 0.03]))[0]
    gt1[:3, 3] = [0.012, -0.008, 0.692]

    rgb0, depth0, mask0 = _render_textured_plane_object(gt0, k, tex, exposure=0.55)
    # Give Frame 0 a small 14x14 patch so normal make_view gets 6..12 corners (< 24),
    # which then wedges normal LK/register on Frame 1 due to <8 matches and <30 stride-3 pts.
    ys, xs = np.nonzero(mask0)
    cy_m, cx_m = int(np.median(ys)), int(np.median(xs))
    starved0 = np.zeros_like(depth0)
    starved0[cy_m - 6 : cy_m + 6, cx_m - 6 : cx_m + 6] = depth0[
        cy_m - 6 : cy_m + 6, cx_m - 6 : cx_m + 6
    ]
    sup0, dep0 = supported_depth(mask0.astype(np.uint8), starved0 * 0.001)
    v0 = LandmarkViews().make_view(rgb0[:, :, 0], sup0, dep0, k, np.eye(4))
    assert v0 is not None and 6 <= len(v0.landmarks) < 24

    rgb1, depth1, mask1 = _render_textured_plane_object(gt1, k, tex, exposure=1.0)
    cv2.setRNGSeed(0)
    backend = MultiviewRgbdBackend(device="cpu")
    try:
        f0 = RegisteredBundleTrackInput(
            ("test", "r200", "cam0", "s1", "color", "rgbd", "obj"),
            100, 100, rgb0, starved0, mask0, k, "h0",
        )
        f1 = RegisteredBundleTrackInput(
            ("test", "r200", "cam0", "s1", "color", "rgbd", "obj"),
            200, 200, rgb1, depth1, mask1, k, "h1",
        )
        r0 = backend.track_registered(f0)
        r1 = backend.track_registered(f1)
        assert r0["status"] == "candidate"
        assert r1["status"] == "candidate"
        pred1 = np.asarray(r1["camera_from_object"]) @ gt0
        assert _rot_err_deg(pred1, gt1) < 2.5
        assert float(np.linalg.norm(pred1[:3, 3] - gt1[:3, 3])) < 0.008
    finally:
        backend.close()


def test_abstains_cleanly_on_noisy_scattered_frame0_and_initializes_on_frame1():
    tex = _make_texture(7)
    k = np.array([[320.0, 0.0, 160.0], [0.0, 320.0, 120.0], [0.0, 0.0, 1.0]])
    gt = np.eye(4, dtype=np.float64)
    gt[:3, 3] = [0.0, 0.0, 0.65]
    rgb, depth_mm, mask = _render_textured_plane_object(gt, k, tex)

    # Corrupt Frame 0 with only 12 scattered flyer pixels (must abstain on Frame 0!)
    rng = np.random.default_rng(123)
    ys, xs = np.nonzero(mask)
    pick = rng.choice(len(xs), size=12, replace=False)
    noisy0 = np.zeros_like(depth_mm)
    noisy0[ys[pick], xs[pick]] = rng.integers(550, 950, size=12, dtype=np.uint16)

    backend = MultiviewRgbdBackend(device="cpu")
    try:
        r0 = backend.track_registered(
            RegisteredBundleTrackInput(
                ("test", "r200", "cam0", "s2", "color", "rgbd", "obj"),
                10, 10, rgb, noisy0, mask, k, "f0",
            )
        )
        assert r0["status"] == "not_observable"
        assert r0["camera_from_object"] is None
        assert r0["tracking_gauge_reference"] is None

        r1 = backend.track_registered(
            RegisteredBundleTrackInput(
                ("test", "r200", "cam0", "s2", "color", "rgbd", "obj"),
                20, 20, rgb, depth_mm, mask, k, "f1",
            )
        )
        assert r1["status"] == "candidate"
        assert r1["tracking_gauge_reference"]["backend_frame_id"] == "000001"
        np.testing.assert_allclose(r1["camera_from_object"], np.eye(4))
    finally:
        backend.close()


def test_dense_coverage_small_mask_never_triggers_sparse_bridge():
    rng = np.random.default_rng(31)
    gray = rng.integers(0, 256, (120, 160), dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[40:70, 50:80] = 1  # 900 px small object with 100% depth coverage
    depth_m = np.full((120, 160), 0.72, dtype=np.float64)
    sup, dep = supported_depth(mask, depth_m)
    k = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])
    view = LandmarkViews().make_view(gray, sup, dep, k, np.eye(4))
    assert view is not None
    assert len(view.dense[0]) < 250
    assert not is_sparse_initial_support(view, mask, depth_m)


def test_sparse_initial_view_odd_grid_fallback_preserves_n4_aux_shape():
    tex = _make_texture(11)
    k = np.array([[320.0, 0.0, 160.0], [0.0, 320.0, 120.0], [0.0, 0.0, 1.0]])
    gt = np.eye(4, dtype=np.float64)
    gt[:3, 3] = [0.0, 0.0, 0.68]
    rgb, depth_mm, mask = _render_textured_plane_object(gt, k, tex)
    # Place valid depth ONLY on odd rows & odd cols inside a 15x15 interior box so
    # 5x5 neighbor distance <= 2 px succeeds (>=24 rays), while samples() stride-2
    # starting at even (x0, y0) hits zero pixels and triggers the fallback!
    ys, xs = np.nonzero(mask)
    cy_m = (int(np.median(ys)) // 2) * 2 + 1
    cx_m = (int(np.median(xs)) // 2) * 2 + 1
    odd_depth_m = np.zeros(mask.shape, dtype=np.float64)
    for dy in range(-6, 7, 2):
        for dx in range(-6, 7, 2):
            odd_depth_m[cy_m + dy, cx_m + dx] = depth_mm[cy_m + dy, cx_m + dx] * 0.001
    view = sparse_initial_view(
        rgb[:, :, 0], mask.astype(np.uint8), odd_depth_m, k, np.eye(4)
    )
    assert view is not None
    pts, aux = view.dense
    assert pts.ndim == 2 and pts.shape[1] == 3
    assert aux.shape == (len(pts), 4) and aux.dtype == np.float32
    assert not pts.flags.writeable and not aux.flags.writeable
    corr = np.eye(4)
    corr[:3, :3] = cv2.Rodrigues(np.array([0.03, -0.02, 0.01]))[0]
    r_pts, r_aux = rebase_dense(view.dense, corr)
    assert r_aux.shape == (len(r_pts), 4)
