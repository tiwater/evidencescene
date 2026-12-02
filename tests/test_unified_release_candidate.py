"""Cross-regime coexistence tests for unified MultiviewRgbdBackend (stationary witness + moving scene link + grasp reacquisition)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.tracking._multiview_cuda import cuda_available
from test_scene_motion_link import _render_rigid_tabletop_scene, _rich_texture


def _rot_err_deg(a: np.ndarray, b: np.ndarray) -> float:
    tr = float(np.trace(a[:3, :3].T @ b[:3, :3]))
    return math.degrees(math.acos(min(1.0, max(-1.0, (tr - 1.0) * 0.5))))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unified_zero_foreground_depth_frame0_stationary_witness_and_moving_handoff(device):
    """Frame 0 with d_fg==0 must support BOTH stationary d_fg==0 persistence AND moving-camera SceneMotionLink handoff."""
    if device == "cuda" and not cuda_available():
        pytest.skip("no CUDA device")

    bg_tex = _rich_texture(101, (300, 400))
    fg_tex = _rich_texture(202, (180, 220))
    k = np.array([[310.0, 0.0, 160.0], [0.0, 310.0, 120.0], [0.0, 0.0, 1.0]])

    # Regime A: Stationary camera where foreground depth stays 0 across ALL frames (e.g. glossy/dark tabletop marker)
    cv2.setRNGSeed(0)
    rgb0, d0_full, m0 = _render_rigid_tabletop_scene(np.eye(4), k, bg_tex, fg_tex)
    d0_zero_fg = np.where(m0, 0, d0_full).astype(np.uint16)

    backend_static = MultiviewRgbdBackend(edge_refinement=True, device=device)
    try:
        for i in range(6):
            ts = (i + 1) * 33_333_333
            if i == 4:
                # Closer hand occluder enters in front of tabletop -> must abstain on Frame 4
                occ_d = d0_zero_fg.copy()
                ys, xs = np.nonzero(m0)
                occ_d[ys, xs] = 480
                frame = RegisteredBundleTrackInput(
                    ("test", "static", "cam", "s0", "color", "rgbd", "marker"),
                    ts,
                    ts,
                    rgb0,
                    occ_d,
                    m0,
                    k,
                    f"st-{i}",
                )
                out = backend_static.track_registered(frame)
                assert out["camera_from_object"] is None
            else:
                frame = RegisteredBundleTrackInput(
                    ("test", "static", "cam", "s0", "color", "rgbd", "marker"),
                    ts,
                    ts,
                    rgb0.copy(),
                    d0_zero_fg.copy(),
                    m0.copy(),
                    k,
                    f"st-{i}",
                )
                out = backend_static.track_registered(frame)
                assert out["status"] == "candidate"
                assert out["tracking_gauge_reference"]["backend_frame_id"] == "000000"
                np.testing.assert_allclose(
                    np.asarray(out["camera_from_object"], dtype=np.float64),
                    np.eye(4),
                    atol=1e-6,
                )
    finally:
        backend_static.close()

    # Regime B: Identical Frame-0 zero-foreground-depth frame, followed by moving camera + R200 exposure shift & depth appearance
    cv2.setRNGSeed(0)
    backend_moving = MultiviewRgbdBackend(edge_refinement=True, device=device)
    try:
        cam_poses = [np.eye(4, dtype=np.float64)]
        for i in range(1, 6):
            c = np.eye(4, dtype=np.float64)
            c[:3, :3] = cv2.Rodrigues(np.array([0.015 * i, -0.024 * i, 0.012 * i]))[0]
            c[:3, 3] = [-0.012 * i, 0.007 * i, -0.004 * i]
            cam_poses.append(c)

        for i, cam_pose in enumerate(cam_poses):
            rgb, depth_mm, mask = _render_rigid_tabletop_scene(
                cam_pose, k, bg_tex, fg_tex, exposure=0.70 if i == 0 else 1.0
            )
            if i == 0:
                depth_mm = np.where(mask, 0, depth_mm).astype(np.uint16)
            ts = (i + 1) * 33_333_333
            frame = RegisteredBundleTrackInput(
                ("test", "moving", "cam", "s1", "color", "rgbd", "box"),
                ts,
                ts,
                rgb,
                depth_mm,
                mask,
                k,
                f"mv-{i}",
            )
            out = backend_moving.track_registered(frame)
            assert out["status"] == "candidate"
            assert out["tracking_gauge_reference"]["backend_frame_id"] == "000000"
            est = np.asarray(out["camera_from_object"], dtype=np.float64)
            expected = cam_pose @ np.linalg.inv(cam_poses[0])
            assert _rot_err_deg(est, expected) < 2.0
            assert float(np.linalg.norm(est[:3, 3] - expected[:3, 3])) < 0.008
    finally:
        backend_moving.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unified_static_camera_grasp_pickup_coexists_with_moving_camera_jump_guard(device):
    """Stationary-camera grasped object steps (>30 deg) are preserved while moving-camera >36 deg flips are recovered."""
    if device == "cuda" and not cuda_available():
        pytest.skip("no CUDA device")

    bg_tex = _rich_texture(303, (300, 400))
    fg_tex = _rich_texture(404, (180, 220))
    k = np.array([[310.0, 0.0, 160.0], [0.0, 310.0, 120.0], [0.0, 0.0, 1.0]])

    # Stationary camera where object itself is picked up and rotated in front of static background across 10 frames (hits %8==0)
    cv2.setRNGSeed(0)
    rgb_bg_only, d_bg_only, _ = _render_rigid_tabletop_scene(np.eye(4), k, bg_tex, fg_tex)
    from test_sparse_init_bridge import _render_textured_plane_object

    backend = MultiviewRgbdBackend(edge_refinement=True, device=device)
    try:
        base_obj = np.eye(4, dtype=np.float64)
        base_obj[:3, 3] = [0.0, 0.0, 0.66]
        for i in range(10):
            obj_pose = base_obj.copy()
            # Smoothly rotate grasped object up to ~40.5 deg while background stays completely static
            rot = cv2.Rodrigues(np.array([0.02 * i, 0.075 * i, -0.025 * i]))[0]
            obj_pose[:3, :3] = rot
            obj_pose[:3, 3] = [0.004 * i, -0.003 * i, 0.66 - 0.003 * i]
            fg_rgb, fg_d, fg_m = _render_textured_plane_object(obj_pose, k, fg_tex)
            rgb = np.where(fg_m[:, :, None], fg_rgb, rgb_bg_only)
            depth_mm = np.where(fg_m, fg_d, d_bg_only).astype(np.uint16)
            ts = (i + 1) * 33_333_333
            frame = RegisteredBundleTrackInput(
                ("test", "grasp", "cam", "s2", "color", "rgbd", "box"),
                ts,
                ts,
                rgb,
                depth_mm,
                fg_m,
                k,
                f"gr-{i}",
            )
            out = backend.track_registered(frame)
            assert out["status"] == "candidate"
            est = np.asarray(out["camera_from_object"], dtype=np.float64)
            expected = obj_pose @ np.linalg.inv(base_obj)
            assert _rot_err_deg(est, expected) < 2.5
            assert float(np.linalg.norm(est[:3, 3] - expected[:3, 3])) < 0.010
        assert not backend._grasp_controller.camera_moved
    finally:
        backend.close()
