"""Unit tests for pure-sensor background-motion & target-bearing/depth/silhouette gauge link."""

from __future__ import annotations

import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.tracking._multiview_cuda import cuda_available
from evidencescene.tracking._scene_motion_link import (
    SceneMotionLink,
    has_scene_depth_support,
)
from evidencescene.tracking._sift_background_matches import (
    cpu_sift_pairs,
    cuda_sift_pairs,
)


def _rot_err_deg(a: np.ndarray, b: np.ndarray) -> float:
    tr = float(np.trace(a[:3, :3].T @ b[:3, :3]))
    return math.degrees(math.acos(min(1.0, max(-1.0, (tr - 1.0) * 0.5))))


def _render_rigid_tabletop_scene(
    cam_from_world: np.ndarray,
    k: np.ndarray,
    bg_tex: np.ndarray,
    fg_tex: np.ndarray,
    *,
    shape: tuple[int, int] = (240, 320),
    obj_world_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    exposure: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a 3D textured object sitting in front of a 3D textured background plane."""
    h, w = shape
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    yy, xx = np.indices((h, w), dtype=np.float64)
    rx = (xx - cx) / fx
    ry = (yy - cy) / fy

    # World planes:
    # Background plane: Z_w = 0.92 + 0.08 * X_w  -> normal (-0.08, 0, 1)
    # Object box front: centered at (ox, oy, 0.68), X_obj in [-0.065, 0.065], Y_obj in [-0.055, 0.055]
    R_cw = cam_from_world[:3, :3]
    t_cw = cam_from_world[:3, 3]
    R_wc = R_cw.T
    o_w = -R_wc @ t_cw  # camera center in world coordinates

    d_wx = R_wc[0, 0] * rx + R_wc[0, 1] * ry + R_wc[0, 2]
    d_wy = R_wc[1, 0] * rx + R_wc[1, 1] * ry + R_wc[1, 2]
    d_wz = R_wc[2, 0] * rx + R_wc[2, 1] * ry + R_wc[2, 2]

    # Intersect background plane: Z_w - 0.08 * X_w = 0.92
    bg_num = 0.92 - (o_w[2] - 0.08 * o_w[0])
    bg_den = d_wz - 0.08 * d_wx
    z_bg = bg_num / np.maximum(1e-6, bg_den)
    bg_xw = o_w[0] + z_bg * d_wx
    bg_yw = o_w[1] + z_bg * d_wy

    b_h, b_w = bg_tex.shape
    bu = np.clip(((bg_xw + 0.55) / 1.10 * (b_w - 1)), 0, b_w - 1).astype(np.float32)
    bv = np.clip(((bg_yw + 0.45) / 0.90 * (b_h - 1)), 0, b_h - 1).astype(np.float32)
    bg_img = cv2.remap(bg_tex, bu, bv, interpolation=cv2.INTER_LINEAR)

    # Intersect foreground object plane: Z_w = 0.68 + oz + 0.12 * (X_w - ox)
    ox, oy, oz = obj_world_offset
    fg_num = (0.68 + oz - 0.12 * ox) - (o_w[2] - 0.12 * o_w[0])
    fg_den = d_wz - 0.12 * d_wx
    z_fg = fg_num / np.maximum(1e-6, fg_den)
    fg_xw = o_w[0] + z_fg * d_wx - ox
    fg_yw = o_w[1] + z_fg * d_wy - oy
    inside_fg = (z_fg > 0.2) & (np.abs(fg_xw) <= 0.065) & (np.abs(fg_yw) <= 0.055)

    f_h, f_w = fg_tex.shape
    fu = np.clip(((fg_xw + 0.065) / 0.130 * (f_w - 1)), 0, f_w - 1).astype(np.float32)
    fv = np.clip(((fg_yw + 0.055) / 0.110 * (f_h - 1)), 0, f_h - 1).astype(np.float32)
    fg_img = cv2.remap(fg_tex, fu, fv, interpolation=cv2.INTER_LINEAR)

    gray = np.where(inside_fg, fg_img, bg_img) * exposure
    gray_u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    rgb = np.repeat(gray_u8[:, :, None], 3, axis=2)
    z_cam = np.where(inside_fg, z_fg, z_bg)
    depth_mm = np.clip(np.rint(z_cam * 1000.0), 0, 5000).astype(np.uint16)
    return rgb, depth_mm, inside_fg


def _rich_texture(seed: int, size: tuple[int, int] = (256, 320)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(35, 225, (size[0] // 3, size[1] // 3), dtype=np.uint8)
    img = cv2.resize(base, (size[1], size[0]), interpolation=cv2.INTER_CUBIC).astype(
        np.float32
    )
    for x in range(16, size[1], 28):
        img[:, x : x + 3] = 235.0
    for y in range(14, size[0], 26):
        img[y : y + 3, :] = 25.0
    return img


def test_cuda_and_cpu_sift_pairs_match_exactly():
    rng = np.random.default_rng(107)
    ref = rng.integers(0, 256, (2080, 128), dtype=np.uint8).astype(np.float32)
    query = ref[rng.permutation(len(ref))[:600]].copy()
    query += rng.integers(-4, 5, query.shape)
    query = query.clip(0, 255)
    ref[[2, 2049]] = query[1]
    query[552] = query[0]

    q_cpu, r_cpu = cpu_sift_pairs(query, ref)
    assert len(q_cpu) > 400
    if cuda_available():
        q_gpu, r_gpu = cuda_sift_pairs(query, ref)
        np.testing.assert_array_equal(q_gpu, q_cpu)
        np.testing.assert_array_equal(r_gpu, r_cpu)


def test_background_translation_requires_consistent_object_evidence():
    cv2.setRNGSeed(0)
    rng = np.random.default_rng(912)
    height, width = 240, 320
    rgb = cv2.GaussianBlur(
        rng.integers(0, 256, (height, width, 3), dtype=np.uint8), (3, 3), 0.6
    )
    mask = np.zeros((height, width), np.uint8)
    mask[70:170, 108:208] = 1
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])

    def make_frame(image, region, key):
        return SimpleNamespace(
            color_rgb=image,
            mask=region,
            depth_mm=np.full(region.shape, 1000, np.uint16),
            evidence_hash=key,
            intrinsics=k,
        )

    source = SceneMotionLink(make_frame(rgb, mask, "first"), cuda=cuda_available())
    moved = np.roll(rgb, 6, axis=1)
    moved_mask = np.roll(mask, 6, axis=1)
    result = source.estimate(make_frame(moved, moved_mask, "second"))
    assert result is not None
    pose, log = result
    np.testing.assert_allclose(pose[:3, 3], [6.0 / 300.0, 0.0, 0.0], atol=0.002)
    assert log["target_photometric_regions"] >= 4

    # Independently shifted foreground texture must be rejected
    inconsistent = moved.copy()
    inconsistent[moved_mask > 0] = np.roll(moved, 18, axis=1)[moved_mask > 0]
    assert source.estimate(make_frame(inconsistent, moved_mask, "indep-motion")) is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_zero_foreground_depth_frame0_links_via_background_motion_and_tracks(device):
    if device == "cuda" and not cuda_available():
        pytest.skip("no CUDA device")

    bg_tex = _rich_texture(17, (300, 400))
    fg_tex = _rich_texture(53, (180, 220))
    k = np.array([[310.0, 0.0, 160.0], [0.0, 310.0, 120.0], [0.0, 0.0, 1.0]])

    cam_poses = []
    for i in range(6):
        c = np.eye(4, dtype=np.float64)
        c[:3, :3] = cv2.Rodrigues(np.array([0.012 * i, -0.022 * i, 0.015 * i]))[0]
        c[:3, 3] = [-0.010 * i, 0.006 * i, -0.005 * i]
        cam_poses.append(c)

    cv2.setRNGSeed(0)
    backend = MultiviewRgbdBackend(edge_refinement=True, device=device)
    try:
        estimates = []
        for i, cam_pose in enumerate(cam_poses):
            rgb, depth_mm, mask = _render_rigid_tabletop_scene(
                cam_pose, k, bg_tex, fg_tex, exposure=0.72 if i == 0 else 1.0
            )
            if i == 0:
                # Zero out ALL foreground depth on Frame 0 while keeping background depth
                depth_mm = np.where(mask, 0, depth_mm).astype(np.uint16)
                assert int(np.count_nonzero(depth_mm[mask])) == 0
            elif i == 3:
                # Also drop foreground depth mid-sequence on Frame 3 to test forward gap check
                depth_mm = np.where(mask, 0, depth_mm).astype(np.uint16)

            frame = RegisteredBundleTrackInput(
                ("test", "ycbm", "r200", "scene0", "color", "rgbd", "004_sugar_box"),
                (i + 1) * 33_333_333,
                (i + 1) * 33_333_333,
                rgb,
                depth_mm,
                mask,
                k,
                f"frame-{i}",
            )
            if i == 0:
                assert has_scene_depth_support(frame)
            out = backend.track_registered(frame)
            assert out["status"] == "candidate"
            assert out["tracking_gauge_reference"]["backend_frame_id"] == "000000"
            estimates.append(np.asarray(out["camera_from_object"], dtype=np.float64))

        # Object is stationary in world: true pose in Frame-0 camera gauge is cam_poses[i] @ inv(cam_poses[0])
        for i in range(1, len(cam_poses)):
            expected = cam_poses[i] @ np.linalg.inv(cam_poses[0])
            assert _rot_err_deg(estimates[i], expected) < 2.0
            assert float(np.linalg.norm(estimates[i][:3, 3] - expected[:3, 3])) < 0.008
    finally:
        backend.close()


def test_sparse_three_patch_background_depth_initializes_while_single_patch_abstains():
    bg_tex = _rich_texture(23, (300, 400))
    fg_tex = _rich_texture(61, (180, 220))
    k = np.array([[310.0, 0.0, 160.0], [0.0, 310.0, 120.0], [0.0, 0.0, 1.0]])
    rgb, full_depth, mask = _render_rigid_tabletop_scene(
        np.eye(4), k, bg_tex, fg_tex
    )

    # Single small 3x3 background patch (only 1 cluster) must abstain
    d_one = np.zeros_like(full_depth)
    d_one[20:23, 25:28] = full_depth[20:23, 25:28]
    f_one = RegisteredBundleTrackInput(
        ("t", "y", "r", "s", "c", "rgbd", "o"), 10, 10, rgb, d_one, mask, k, "one"
    )
    assert not has_scene_depth_support(f_one)

    # Three spatially separated coherent background patches (>=4 px each, >=20 px total) succeed
    d_three = np.zeros_like(full_depth)
    d_three[20:23, 25:28] = full_depth[20:23, 25:28]
    d_three[25:28, 280:283] = full_depth[25:28, 280:283]
    d_three[205:208, 150:153] = full_depth[205:208, 150:153]
    f_three = RegisteredBundleTrackInput(
        ("t", "y", "r", "s", "c", "rgbd", "o"), 20, 20, rgb, d_three, mask, k, "three"
    )
    assert has_scene_depth_support(f_three)
