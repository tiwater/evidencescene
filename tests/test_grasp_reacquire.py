"""Unit tests for pure-sensor depth-bleed filtering, small-patch init, zero-depth witness, and grasp recovery."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.tracking._grasp_reacquire import (
    StaticZeroDepthWitness,
    _build_tabletop_planar_prior,
    cpu_eval_poses_rgb,
    cpu_prepare_verify_frame,
    distributed_measured_view,
    filter_depth_bleed,
    zncc_from_stats,
)
from evidencescene.tracking._multiview_cuda import cuda_available
from evidencescene.tracking._multiview_registration import lift


def test_filter_depth_bleed_strips_exterior_corroborated_modes_and_preserves_ramps():
    h, w = 96, 128
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[32:56, 36:92] = 1

    # 1. Tri-modal thin object on tabletop: true object at 780mm, exterior tabletop bleed at 885mm, closer rim bleed at 620mm
    depth = np.full((h, w), 885, dtype=np.uint16)
    depth[32:56, 36:92] = 780
    # Inject exterior-corroborated farther tabletop bleed on right border (20% of mask)
    depth[32:56, 82:92] = 885
    # Inject exterior-corroborated closer object bleed on top-left corner (10% of mask)
    depth[24:40, 28:44] = 620
    depth[32:38, 36:44] = 620
    # Inject far-wall rays > 2000mm
    depth[40:42, 60:64] = 2450

    orig = depth.copy()
    cleaned = filter_depth_bleed(mask, depth)
    # Caller input is never mutated
    np.testing.assert_array_equal(depth, orig)
    fg_z = cleaned[(mask > 0) & (cleaned > 0)]
    assert len(fg_z) > 800
    assert np.all(fg_z == 780)

    # 2. Continuous sloped ramp spanning 130mm without collar valley is preserved intact
    yy, xx = np.indices((h, w))
    ramp = (720 + (xx - 36) * 2.5).astype(np.uint16)
    cleaned_ramp = filter_depth_bleed(mask, ramp)
    np.testing.assert_array_equal(cleaned_ramp, ramp)


def test_distributed_measured_view_unlocks_low_corner_patch_and_rejects_flat_occluder_sheet():
    h, w = 80, 96
    k = np.array([[220.0, 0.0, 48.0], [0.0, 220.0, 40.0], [0.0, 0.0, 1.0]])
    yy, xx = np.indices((h, w))
    # Smooth gradient blob inside a tiny 11x11 (121px < 160px) patch where goodFeaturesToTrack(minDistance=4) yields <6 corners
    gray = np.clip(110 + 35.0 * np.sin(0.35 * xx) + 35.0 * np.cos(0.35 * yy), 0, 255).astype(np.uint8)
    rgb = np.stack([gray, np.clip(gray + 20, 0, 255).astype(np.uint8), gray], axis=-1)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[34:45, 42:53] = 1

    # Case A: True foreground object 60mm closer than background -> initializes cleanly
    depth_fg = np.where(mask > 0, 0.62, 0.70)
    view_ok = distributed_measured_view(gray, rgb, mask, depth_fg, k, np.eye(4))
    assert view_ok is not None
    assert len(view_ok.pixels) >= 6
    assert len(view_ok.dense[0]) >= 35

    # Case B: Flat uniform closer occluder sheet covering both interior and exterior with identical color & depth -> rejected!
    flat_rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    flat_rgb[34:45, 42:53, 0] = 120 + ((xx[34:45, 42:53] + yy[34:45, 42:53]) % 3) * 2
    depth_sheet = np.full((h, w), 0.50, dtype=np.float64)
    view_bad = distributed_measured_view(flat_rgb[:, :, 0], flat_rgb, mask, depth_sheet, k, np.eye(4))
    assert view_bad is None


def test_static_zero_depth_witness_tracks_stationary_tabletop_and_abstains_on_motion_or_occluder():
    rng = np.random.default_rng(123)
    h, w = 120, 160
    k = np.array([[240.0, 0.0, 80.0], [0.0, 240.0, 60.0], [0.0, 0.0, 1.0]])
    gray = rng.integers(30, 220, (h, w), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[48:68, 66:90] = 1  # 480 px (< 25% of image)

    # Planar tabletop depth everywhere OUTSIDE mask, 0 depth INSIDE mask
    yy, xx = np.indices((h, w))
    table_mm = (780 + 0.4 * (yy - 60)).astype(np.uint16)
    raw_d0 = np.where(mask > 0, 0, table_mm).astype(np.uint16)

    witness = StaticZeroDepthWitness()
    p0 = witness.try_step(gray, mask, raw_d0, k)
    assert p0 is not None
    np.testing.assert_allclose(p0, np.eye(4))

    # Stationary next frame -> publishes I_4
    p1 = witness.try_step(gray.copy(), mask.copy(), raw_d0.copy(), k)
    assert p1 is not None
    np.testing.assert_allclose(p1, np.eye(4))

    # Closer hand occluder entering over target -> abstains immediately
    occ_d = raw_d0.copy()
    occ_d[52:64, 70:86] = 650
    assert witness.try_step(gray, mask, occ_d, k) is None

    # Camera pan of 3 pixels -> abstains immediately
    shifted_gray = np.roll(gray, 3, axis=1)
    assert witness.try_step(shifted_gray, mask, raw_d0, k) is None


def test_eval_poses_rgb_cpu_cuda_parity_and_pool_cleanup():
    if not cuda_available():
        pytest.skip("no CUDA device")
    import cupy as cp
    from evidencescene.tracking._multiview_cuda import CudaRegistration

    rng = np.random.default_rng(42)
    h, w = 96, 128
    k = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 48.0], [0.0, 0.0, 1.0]])
    rgb = rng.integers(25, 220, (h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[24:72, 32:96] = 1
    depth_mm = np.full((h, w), 680, dtype=np.uint16)

    ys, xs = np.nonzero(mask[::2, ::2])
    ux, uy = xs * 2, ys * 2
    pts = lift(np.column_stack((ux, uy)), depth_mm[uy, ux] * 0.001, k).astype(np.float32)
    rgb_ref = rgb[uy, ux].astype(np.float32)

    p_id = np.eye(4, dtype=np.float32)
    p_rot = np.eye(4, dtype=np.float32)
    p_rot[:3, :3] = cv2.Rodrigues(np.array([0.08, -0.06, 0.12]))[0].astype(np.float32)
    p_in_front = np.eye(4, dtype=np.float32)
    p_in_front[2, 3] = -0.045  # 45mm in front of observed 680mm -> rays pass through empty space!
    poses = np.stack([p_id, p_rot, p_in_front], axis=0)

    rgb_shifted = np.clip(rgb.astype(np.int16) + 14, 0, 255).astype(np.uint8)
    cpu_pack = cpu_prepare_verify_frame(rgb_shifted, mask, depth_mm, depth_mm, k)
    cpu_stats = cpu_eval_poses_rgb(pts, rgb_ref, poses, cpu_pack)

    gpu = CudaRegistration()
    gpu_pack = gpu.prepare_verify_frame(rgb_shifted, mask, depth_mm, depth_mm, k)
    gpu_stats = gpu.eval_poses_rgb(pts, rgb_ref, poses, gpu_pack)

    np.testing.assert_allclose(gpu_stats[:, :5], cpu_stats[:, :5], rtol=1e-4, atol=1.0)
    z_cpu, s_cpu = zncc_from_stats(cpu_stats[0])
    z_gpu, s_gpu = zncc_from_stats(gpu_stats[0])
    assert z_cpu > 0.98 and abs(z_cpu - z_gpu) < 1e-4
    assert abs(s_cpu - s_gpu) < 1e-3
    assert gpu_stats[2, 1] > 0.8 * gpu_stats[2, 0]

    del gpu_pack
    gpu.close()
    assert gpu.pool.used_bytes() == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grasp_controller_recovers_post_occlusion_step_and_abstains_on_blackout(device):
    if device == "cuda" and not cuda_available():
        pytest.skip("no CUDA device")
    from test_sparse_init_bridge import _make_texture, _render_textured_plane_object

    tex = _make_texture(99)
    k = np.array([[280.0, 0.0, 160.0], [0.0, 280.0, 120.0], [0.0, 0.0, 1.0]])
    backend = MultiviewRgbdBackend(device=device)
    try:
        # Frame 0: clean initialization
        gt0 = np.eye(4)
        gt0[:3, 3] = [0.0, 0.0, 0.65]
        rgb0, d0, m0 = _render_textured_plane_object(gt0, k, tex)
        r0 = backend.track_registered(
            RegisteredBundleTrackInput(("t", "s", "c", "e", "col", "rgbd", 1), 10, 10, rgb0, d0, m0, k, "h0")
        )
        assert r0["status"] == "candidate"

        # Frame 1: empty mask blackout -> must strictly abstain
        r1 = backend.track_registered(
            RegisteredBundleTrackInput(
                ("t", "s", "c", "e", "col", "rgbd", 1), 20, 20, rgb0, d0, np.zeros_like(m0), k, "h1"
            )
        )
        assert r1["camera_from_object"] is None

        # Frame 2: full closer sloped hand occluder in front with distinct skin appearance -> must abstain
        yy, _ = np.indices(d0.shape)
        skin_rgb = np.full_like(rgb0, [245, 225, 210])
        closer_d = np.where(m0, np.clip(540 + (yy - 100) * 3, 200, 900), d0).astype(np.uint16)
        r2 = backend.track_registered(
            RegisteredBundleTrackInput(
                ("t", "s", "c", "e", "col", "rgbd", 1), 30, 30, skin_rgb, closer_d, m0, k, "h2"
            )
        )
        assert r2["camera_from_object"] is None

        # Frame 3: target reappears near canonical pose with 50% partial occlusion -> recovered accurately!
        m3 = m0.copy()
        ys, _ = np.nonzero(m3)
        m3[int(np.median(ys)) :, :] = False
        r3 = backend.track_registered(
            RegisteredBundleTrackInput(
                ("t", "s", "c", "e", "col", "rgbd", 1), 40, 40, rgb0, d0, m3, k, "h3"
            )
        )
        assert r3["camera_from_object"] is not None
        np.testing.assert_allclose(np.asarray(r3["camera_from_object"]), np.eye(4), atol=0.015)
    finally:
        backend.close()


def test_distributed_measured_view_rejects_scattered_flyers_and_accepts_contiguous_strip():
    h, w = 96, 128
    k = np.array([[240.0, 0.0, 64.0], [0.0, 240.0, 48.0], [0.0, 0.0, 1.0]])
    yy, xx = np.indices((h, w))
    gray = np.clip(110 + 40.0 * np.sin(0.4 * xx) + 35.0 * np.cos(0.4 * yy), 0, 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:50, 30:70] = 1  # 400 px mask

    # Scattered isolated 1px flyer dots (30 isolated pixels, max_cc=1) -> rejected
    d_flyers = np.zeros((h, w), dtype=np.float64)
    d_flyers[41:49:3, 32:68:4] = 0.72
    assert distributed_measured_view(gray, rgb, mask, d_flyers, k, np.eye(4)) is None

    # Contiguous foreground strip (90 px = 22.5% of mask, max_cc=90 >= 60) -> accepted
    d_strip = np.full((h, w), 0.85, dtype=np.float64)
    d_strip[40:50, 30:70] = 0.0
    d_strip[42:48, 32:47] = 0.74
    v_ok = distributed_measured_view(gray, rgb, mask, d_strip, k, np.eye(4))
    assert v_ok is not None
    assert len(v_ok.dense[0]) >= 20


def test_tabletop_planar_prior_completes_grazing_flat_silhouette():
    h, w = 160, 200
    k = np.array([[260.0, 0.0, 100.0], [0.0, 260.0, 80.0], [0.0, 0.0, 1.0]])
    yy, xx = np.indices((h, w))
    # Tilted tabletop plane: n_true = [0, -0.95, 0.31225], p0 = [0, 0.05, 0.80]
    n_true = np.array([0.0, -0.95, math.sqrt(1.0 - 0.95**2)])
    p_plane = np.array([0.0, 0.05, 0.80])
    rays = np.stack(((xx - 100.0) / 260.0, (yy - 80.0) / 260.0, np.ones_like(xx, float)), axis=-1)
    z_table_m = (p_plane @ n_true) / (rays @ n_true)
    raw_d_mm = np.clip(np.rint(z_table_m * 1000.0), 200, 1800).astype(np.uint16)

    # Grazing horizontal tool silhouette (12px tall, 70px wide) elevated 5mm above tabletop, with 40% valid depth
    mask0 = np.zeros((h, w), dtype=np.uint8)
    mask0[84:96, 65:135] = 1
    p_obj = p_plane + 0.005 * n_true
    z_obj_m = (p_obj @ n_true) / (rays @ n_true)
    clean_d0_m = np.zeros((h, w), dtype=np.float64)
    clean_d0_m[85:95, 68:96] = z_obj_m[85:95, 68:96]
    raw_d_mm[85:95, 68:96] = np.rint(z_obj_m[85:95, 68:96] * 1000.0).astype(np.uint16)
    raw_d_mm[84:96, 96:135] = 0

    gray0 = np.full((h, w), 100, dtype=np.uint8)
    gray0[84:96, 65:100] = 45   # dark handle end
    gray0[84:96, 100:135] = 175  # bright blade end

    prior = _build_tabletop_planar_prior(gray0, mask0, clean_d0_m, raw_d_mm, k, np.eye(4))
    assert prior is not None
    assert abs(float(prior["n0_cam"] @ n_true)) > 0.99
    assert float(prior["u0_cam"][0]) > 0.95  # +u0 points toward brighter +X end
    assert prior["b_contrast"] > 100.0
