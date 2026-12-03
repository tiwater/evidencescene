"""Parity, orientation-anchoring, and lifecycle tests for VolumetricAnchor."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.tracking._multiview_cuda import cuda_available
from evidencescene.tracking._volumetric_anchor import VolumetricAnchor
from test_sparse_init_bridge import _make_texture, _render_textured_plane_object


def _rot_err_deg(a: np.ndarray, b: np.ndarray) -> float:
    tr = float(np.trace(a[:3, :3].T @ b[:3, :3]))
    return math.degrees(math.acos(min(1.0, max(-1.0, (tr - 1.0) * 0.5))))


def _render_textured_cube(pose: np.ndarray, k: np.ndarray, tex: np.ndarray, *, h=240, w=320):
    """Render two orthogonal textured faces of a 3D box (front + side) with exact Z-buffer."""
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    depth_m = np.full((h, w), np.inf, dtype=np.float64)
    mask = np.zeros((h, w), dtype=np.uint8)
    half = 0.085
    # Two visible faces: front (z = -half) and right (x = +half), forming a 3D corner like a clock body.
    grid = np.linspace(-half, half, 120)
    uu, vv = np.meshgrid(grid, grid)
    faces = [
        (
            np.column_stack((uu.ravel(), vv.ravel(), np.full(uu.size, -half))),
            tex,
        ),
        (
            np.column_stack((np.full(uu.size, half), vv.ravel(), uu.ravel())),
            np.roll(tex, 40, axis=1),
        ),
    ]
    th, tw = tex.shape[:2]
    tu = np.clip(((uu.ravel() + half) / (2 * half) * (tw - 1)).astype(int), 0, tw - 1)
    tv = np.clip(((vv.ravel() + half) / (2 * half) * (th - 1)).astype(int), 0, th - 1)
    for pts_obj, face_tex in faces:
        pts_cam = pts_obj @ pose[:3, :3].T + pose[:3, 3]
        z = pts_cam[:, 2]
        valid = z > 0.1
        pts_cam, z = pts_cam[valid], z[valid]
        u = np.rint(pts_cam[:, 0] / z * k[0, 0] + k[0, 2]).astype(int)
        v = np.rint(pts_cam[:, 1] / z * k[1, 1] + k[1, 2]).astype(int)
        inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z = u[inb], v[inb], z[inb]
        cols = face_tex[tv[valid][inb], tu[valid][inb]]
        order = np.argsort(z)[::-1]
        for idx in order:
            px, py, pz = u[idx], v[idx], z[idx]
            if pz < depth_m[py, px]:
                depth_m[py, px] = pz
                rgb[py, px] = cols[idx]
                mask[py, px] = 1
    depth_mm = np.where(np.isfinite(depth_m), np.rint(depth_m * 1000.0), 0).astype(
        np.uint16
    )
    return rgb, depth_mm, mask


def test_volumetric_anchor_cpu_cuda_parity_and_cleanup():
    if not cuda_available():
        pytest.skip("no CUDA device")
    from evidencescene.tracking._multiview_cuda import CudaRegistration

    tex = _make_texture(901)
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    pose0 = np.eye(4, dtype=np.float64)
    pose0[:3, 3] = [0.0, 0.0, 0.65]
    rgb0, d0, m0 = _render_textured_plane_object(pose0, k, tex)

    pose1 = pose0.copy()
    pose1[:3, :3] = cv2.Rodrigues(np.array([0.04, -0.06, 0.03]))[0]
    pose1[:3, 3] = [0.008, -0.004, 0.645]
    rgb1, d1, m1 = _render_textured_plane_object(pose1, k, tex)

    seed1 = pose1.copy()
    seed1[:3, :3] = cv2.Rodrigues(np.array([0.012, -0.015, 0.009]))[0] @ seed1[:3, :3]
    seed1[:3, 3] += [0.0018, -0.0012, 0.0010]

    accel = CudaRegistration()
    cpu_vol = VolumetricAnchor(accelerator=None)
    gpu_vol = VolumetricAnchor(accelerator=accel)
    try:
        p0_cpu = cpu_vol.refine(np.eye(4), rgb0, m0, d0 * 0.001, k)
        p0_gpu = gpu_vol.refine(np.eye(4), rgb0, m0, d0 * 0.001, k)
        np.testing.assert_allclose(p0_gpu, p0_cpu, atol=1e-12)
        assert len(cpu_vol.views) == len(gpu_vol.views) == 1

        rel_seed = seed1 @ np.linalg.inv(pose0)
        rel_gt = pose1 @ np.linalg.inv(pose0)
        p1_cpu = cpu_vol.refine(rel_seed, rgb1, m1, d1 * 0.001, k)
        p1_gpu = gpu_vol.refine(rel_seed, rgb1, m1, d1 * 0.001, k)
        np.testing.assert_allclose(p1_gpu, p1_cpu, atol=2e-5)
        assert _rot_err_deg(p1_cpu, rel_gt) < _rot_err_deg(rel_seed, rel_gt)
    finally:
        cpu_vol.close()
        gpu_vol.close()
        accel.close()
    assert gpu_vol.field is None and len(gpu_vol.views) == 0


def test_volumetric_anchor_tracks_rotating_3d_corner_cleanly():
    """Verify VolumetricAnchor tracks a multi-view rotating 3D body without drift blowup."""
    tex = _make_texture(4242)
    k = np.array([[320.0, 0.0, 160.0], [0.0, 320.0, 120.0], [0.0, 0.0, 1.0]])
    rng = np.random.default_rng(17)
    base = np.eye(4, dtype=np.float64)
    base[:3, :3] = cv2.Rodrigues(np.array([0.08, -0.45, 0.05]))[0]
    base[:3, 3] = [0.0, 0.0, 0.68]

    frames = []
    gt_rel = []
    for i in range(18):
        angle = 0.045 * i
        pose = base.copy()
        pose[:3, :3] = cv2.Rodrigues(np.array([0.05 * math.sin(angle), angle, 0.03 * math.cos(angle)]))[0] @ base[:3, :3]
        pose[:3, 3] = [0.003 * i, -0.0015 * i, 0.68 - 0.002 * i]
        rgb, d_mm, mask = _render_textured_cube(pose, k, tex)
        jitter = rng.integers(-1, 2, d_mm.shape, dtype=np.int16)
        d_noisy = np.where(mask, np.clip(d_mm.astype(np.int32) + jitter, 1, 5000), 0).astype(np.uint16)
        frames.append(
            RegisteredBundleTrackInput(
                ("test", "vol3d", "cam0", "s0", "color", "rgbd", "clock"),
                (i + 1) * 33_333_333,
                (i + 1) * 33_333_333,
                rgb,
                d_noisy,
                mask,
                k,
                f"v3d-{i}",
            )
        )
        gt_rel.append(pose @ np.linalg.inv(base))

    backend = MultiviewRgbdBackend(edge_refinement=True, volumetric_anchor=True, device="cpu")
    try:
        rot_errs = []
        for frame, gt in zip(frames, gt_rel, strict=True):
            row = backend.track_registered(frame)
            assert row["status"] == "candidate"
            est = np.asarray(row["camera_from_object"], dtype=np.float64)
            rot_errs.append(_rot_err_deg(est, gt))
        assert len(backend._tracker.volume.views) >= 2
        assert max(rot_errs) < 2.5
    finally:
        backend.close()


def test_volume_support_gate_skips_disjoint_view():
    volume = VolumetricAnchor(volume_gate="overlap")
    k = np.array([[100., 0., 16.], [0., 100., 16.], [0., 0., 1.]])
    depth = np.ones((32, 32), dtype=np.float32)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    mask = np.ones((32, 32), dtype=np.uint8)
    volume.refine(np.eye(4), rgb, mask, depth, k)
    assert len(volume.views) == 1
    weight_before = volume.weight.copy()
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.array([0., 0., 0.4]))[0]
    assert np.allclose(volume.refine(pose, rgb, mask, depth + 1., k), pose)
    assert len(volume.views) == 1
    np.testing.assert_array_equal(volume.weight, weight_before)


def test_correspondence_gate_rejects_worse_pose_before_fusing(monkeypatch):
    volume = VolumetricAnchor(volume_gate="correspondences")
    k = np.array([[100., 0., 16.], [0., 100., 16.], [0., 0., 1.]])
    depth = np.ones((32, 32), dtype=np.float32)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    mask = np.ones((32, 32), dtype=np.uint8)
    volume.refine(np.eye(4), rgb, mask, depth, k)
    original_weights = volume.weight.copy()
    seed = np.eye(4)
    seed[:3, :3] = cv2.Rodrigues(np.array([0., 0., 0.4]))[0]
    xyz = np.array([[0., 0., 1.], [0.02, 0., 1.], [0., 0.02, 1.]])
    observed = xyz @ seed[:3, :3].T
    uv = observed[:, :2] * 100. + 16.
    sparse = (xyz, uv, observed[:, 2], k, 1.)

    # The volume proposes translation despite exact sparse reprojection at the seed.
    normal = np.eye(7)
    normal[3, 6] = -0.002
    monkeypatch.setattr(volume, "linearize", lambda pts, center, color: (normal, len(pts), 1.))
    assert np.array_equal(volume.refine(seed, rgb, mask, depth, k, sparse=sparse), seed)
    assert len(volume.views) == 1
    np.testing.assert_array_equal(volume.weight, original_weights)
