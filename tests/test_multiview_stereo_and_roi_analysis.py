"""Tests for calibrated RGB-only multi-view stereo (sira-o7k) and ROI appearance/keypoints/symbols (sira-i2h)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np
import pytest

from evidencescene import (
    IngestConfig,
    PlaneHint,
)
from evidencescene.perception import (
    FastFoundationStereoEstimator,
    dominant_color_from_lab,
    estimate_multiview_stereo_depth,
    populate_multiview_stereo_frames,
)
from evidencescene.service.scene_service import SceneService
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.volumetric import EntityMaskHint2D


def _look_at_opencv(cam_pos: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """Return 4x4 world_from_camera SE(3) in OpenCV convention (+Z forward, +Y down, +X right)."""
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    z_axis = t - c
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, u)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(z_axis, np.array([0.0, 1.0, 0.0]))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = c
    return T


def _textured_world_color(pts_w: np.ndarray, base_rgb: tuple[int, int, int], scale: float = 55.0) -> np.ndarray:
    """Deterministic multi-frequency 3D world-anchored procedural texture (view-consistent across cameras)."""
    x, y, z = pts_w[:, 0], pts_w[:, 1], pts_w[:, 2]
    # Rich non-periodic-looking multi-harmonic 3D albedo so stereo matches uniquely
    p1 = np.sin(scale * x + 1.3 * np.cos(scale * 0.7 * y)) * np.cos(scale * y - 0.9 * np.sin(scale * 0.6 * x))
    p2 = np.sin(scale * 1.73 * x + scale * 1.11 * y + scale * 2.1 * z)
    p3 = np.cos(scale * 2.41 * y - scale * 1.37 * x + scale * 1.9 * z)
    delta = np.column_stack((42.0 * p1 + 24.0 * p2, 36.0 * p2 - 22.0 * p3, 38.0 * p3 + 20.0 * p1))
    base = np.asarray(base_rgb, dtype=np.float64).reshape(1, 3)
    return np.clip(base + delta, 5.0, 250.0).astype(np.uint8)


def render_textured_raycast_scene(
    *,
    camera_id: str,
    cam_pos: Sequence[float],
    target: Sequence[float],
    boxes: Sequence[dict[str, Any]],
    table_z: float = 0.0,
    width: int = 160,
    height: int = 120,
    fx: float = 165.0,
    fy: float = 165.0,
    observation_ns: int = 1_000_000_000,
) -> tuple[CalibratedRGBDFrame, np.ndarray, dict[str, np.ndarray]]:
    """Exact pinhole raycast of a textured tabletop and textured 3D AABB boxes."""
    cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _look_at_opencv(cam_pos, target)
    R_wc, o_w = T_wc[:3, :3], T_wc[:3, 3]

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack(((us - cx) / fx, (vs - cy) / fy, np.ones_like(us)), axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ R_wc.T

    n_pix = width * height
    best_t = np.full(n_pix, np.inf, dtype=np.float64)
    best_rgb = np.full((n_pix, 3), 18, dtype=np.uint8)
    best_id = np.full(n_pix, -1, dtype=np.int32)

    # Tabletop z = table_z (within [-0.9, 0.9] x [-0.9, 0.9])
    dz = dirs_w[:, 2]
    hit_t = np.where(np.abs(dz) > 1e-8, (table_z - o_w[2]) / np.where(np.abs(dz) > 1e-8, dz, 1.0), -1.0)
    pts_t = o_w[None, :] + hit_t[:, None] * dirs_w
    on_table = (hit_t > 0.05) & (np.abs(pts_t[:, 0]) <= 0.95) & (np.abs(pts_t[:, 1]) <= 0.95)
    if np.any(on_table):
        idx = np.nonzero(on_table)[0]
        best_t[idx] = hit_t[idx]
        best_rgb[idx] = _textured_world_color(pts_t[idx], (155, 145, 130), scale=48.0)

    # Ray-AABB intersection for each box
    inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), 1e12)
    for b_idx, box in enumerate(boxes):
        x0, x1, y0, y1, z0, z1 = [float(v) for v in box["bounds"]]
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin[None, :] - o_w[None, :]) * inv_d
        t2 = (bmax[None, :] - o_w[None, :]) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < best_t)
        if np.any(hit):
            idx = np.nonzero(hit)[0]
            best_t[idx] = tmin[idx]
            pts_b = o_w[None, :] + tmin[idx, None] * dirs_w[idx]
            best_rgb[idx] = _textured_world_color(pts_b, tuple(box["rgb"]), scale=72.0)
            best_id[idx] = b_idx

    valid_gt = np.isfinite(best_t)
    # In OpenCV pinhole rays_c has z=1, so depth_m along camera +Z equals ray parameter t directly!
    gt_depth = np.where(valid_gt, best_t, 0.0).reshape(height, width).astype(np.float32)
    rgb_img = best_rgb.reshape(height, width, 3)
    masks = {str(box["id"]): (best_id.reshape(height, width) == i) for i, box in enumerate(boxes)}

    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb_img,
        depth_m=gt_depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        valid_mask=valid_gt.reshape(height, width),
        camera_convention="opencv",
        observation_ns=observation_ns,
    )
    return frame, gt_depth, masks


def test_sira_o7k_calibrated_multiview_stereo_metric_depth_and_fov_fail_closed() -> None:
    """Calibrated RGB-only multi-view stereo recovers metric 3D depth in overlap and fails closed outside overlap."""
    boxes = [
        {"id": "overlap_red", "bounds": (-0.05, 0.05, -0.05, 0.05, 0.0, 0.08), "rgb": (210, 45, 45)},
        # Placed strictly outside cam_right's FOV (only visible from cam_left)
        {"id": "left_only_blue", "bounds": (-0.42, -0.32, -0.05, 0.05, 0.0, 0.08), "rgb": (45, 95, 210)},
    ]
    # Parallel-ish + slightly angled pair: cam_left sees both boxes; cam_right aims right so left_only_blue is out of FOV
    f_left_gt, d_left_gt, masks_left = render_textured_raycast_scene(
        camera_id="cam_left",
        cam_pos=(-0.22, -0.52, 0.56),
        target=(-0.18, 0.0, 0.04),
        boxes=boxes,
    )
    f_right_gt, d_right_gt, masks_right = render_textured_raycast_scene(
        camera_id="cam_right",
        cam_pos=(0.08, -0.52, 0.56),
        target=(0.16, 0.0, 0.04),
        boxes=boxes,
    )
    assert np.count_nonzero(masks_left["overlap_red"]) > 150
    assert np.count_nonzero(masks_right["overlap_red"]) > 150
    assert np.count_nonzero(masks_left["left_only_blue"]) > 150
    assert np.count_nonzero(masks_right["left_only_blue"]) == 0, "left_only_blue must be strictly outside cam_right FOV"

    # Strip depth_m -> RGB-only frames (all-zero depth + all-False valid_mask)
    zero_d = np.zeros_like(d_left_gt)
    false_vm = np.zeros(d_left_gt.shape, dtype=np.bool_)
    f_left_rgb = CalibratedRGBDFrame(
        camera_id="cam_left", rgb_u8=f_left_gt.rgb_u8, depth_m=zero_d,
        intrinsics_3x3=f_left_gt.intrinsics_3x3, world_from_camera_4x4=f_left_gt.world_from_camera_4x4,
        valid_mask=false_vm, camera_convention="opencv", observation_ns=1_000_000_000,
    )
    f_right_rgb = CalibratedRGBDFrame(
        camera_id="cam_right", rgb_u8=f_right_gt.rgb_u8, depth_m=zero_d,
        intrinsics_3x3=f_right_gt.intrinsics_3x3, world_from_camera_4x4=f_right_gt.world_from_camera_4x4,
        valid_mask=false_vm, camera_convention="opencv", observation_ns=1_000_000_000,
    )

    # Single RGB-only view MUST NOT fabricate depth
    assert estimate_multiview_stereo_depth([f_left_rgb]) == {}

    # Multi-view calibrated RGB-only stereo recovers metric depth
    updated, stereo_res = populate_multiview_stereo_frames([f_left_rgb, f_right_rgb])
    assert set(stereo_res.keys()) == {"cam_left", "cam_right"}
    res_l = stereo_res["cam_left"]
    assert res_l.method == "calibrated_epipolar_zncc"
    assert res_l.partner_camera_ids == ("cam_right",)

    # 1. Inside overlapping FOV (overlap_red): high valid coverage & accurate metric depth (< 1.5 cm median error)
    overlap_valid = res_l.valid_mask & masks_left["overlap_red"]
    assert np.count_nonzero(overlap_valid) >= 0.45 * np.count_nonzero(masks_left["overlap_red"])
    err_overlap = np.abs(res_l.depth_m[overlap_valid] - d_left_gt[overlap_valid])
    assert float(np.median(err_overlap)) < 0.015, f"median depth error too large: {np.median(err_overlap)}"

    # 2. Strictly outside overlapping FOV (left_only_blue): FAIL CLOSED — zero fabricated depth!
    out_of_fov_valid = res_l.valid_mask & masks_left["left_only_blue"]
    assert int(np.count_nonzero(out_of_fov_valid)) == 0
    assert float(np.max(res_l.depth_m[masks_left["left_only_blue"]])) == 0.0

    # 3. Ingest populated RGB-only frames into SceneService -> non-empty 3D entity localized accurately!
    svc = SceneService()
    try:
        client = svc.local_client()
        scene = client.open_scene("o7k_mv_stereo")
        ing = scene.writer.ingest_frames(
            updated,
            config=IngestConfig(enable_entity_graph=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=masks_left["overlap_red"], entity_id_hint="overlap_red"),
                EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=masks_right["overlap_red"], entity_id_hint="overlap_red"),
            ],
        )
        ents = scene.queries.entities(at_cursor=ing.cursor).entity_states_3d
        assert "overlap_red" in ents
        center = ents["overlap_red"]["obb"]["center_xyz_m"]
        assert math.dist(center, [0.0, 0.0, 0.04]) < 0.03, f"3D centroid off: {center}"
        # Out-of-overlap pixel query returns invalid / uncorroborated (honest unknown)
        ys_b, xs_b = np.nonzero(masks_left["left_only_blue"])
        px = scene.queries.query_pixels([{"camera_id": "cam_left", "u": int(np.median(xs_b)), "v": int(np.median(ys_b))}])
        assert px.results[0]["validity"] != "valid"
    finally:
        svc.shutdown()


def test_sira_o7k_rectified_neural_stereo_hook_dispatches_and_gates() -> None:
    """Optional FastFoundationStereoEstimator hook is invoked on near-parallel rectified stereo pairs."""
    boxes = [{"id": "box", "bounds": (-0.05, 0.05, -0.05, 0.05, 0.0, 0.08), "rgb": (200, 70, 50)}]
    f_l, d_l, _ = render_textured_raycast_scene(
        camera_id="stereo_l", cam_pos=(-0.04, 0.0, 0.60), target=(-0.04, 0.0, 0.0), boxes=boxes, width=96, height=64
    )
    f_r, _, _ = render_textured_raycast_scene(
        camera_id="stereo_r", cam_pos=(0.04, 0.0, 0.60), target=(0.04, 0.0, 0.0), boxes=boxes, width=96, height=64
    )
    # Build mock ONNX session returning constant valid disparity corresponding to Z=0.56m
    fx = float(f_l.intrinsics_3x3[0, 0])
    disp_val = fx * 0.08 / 0.56

    class _MockOrtSession:
        def run(self, _out, feeds):
            b, _, h, w = feeds["left_image"].shape
            return [np.full((b, 1, h, w), disp_val, dtype=np.float32)]

    est = FastFoundationStereoEstimator(_session=_MockOrtSession(), check_lr_consistency=True)
    zero_d = np.zeros_like(d_l)
    false_vm = np.zeros(d_l.shape, dtype=np.bool_)
    fl_rgb = CalibratedRGBDFrame(
        camera_id="stereo_l", rgb_u8=f_l.rgb_u8, depth_m=zero_d,
        intrinsics_3x3=f_l.intrinsics_3x3, world_from_camera_4x4=f_l.world_from_camera_4x4, valid_mask=false_vm,
        sensor_clock_id="stereo-rig", observation_ns=1_000_000_000,
    )
    fr_rgb = CalibratedRGBDFrame(
        camera_id="stereo_r", rgb_u8=f_r.rgb_u8, depth_m=zero_d,
        intrinsics_3x3=f_r.intrinsics_3x3, world_from_camera_4x4=f_r.world_from_camera_4x4, valid_mask=false_vm,
        sensor_clock_id="stereo-rig", observation_ns=1_000_000_000,
    )

    res = estimate_multiview_stereo_depth([fl_rgb, fr_rgb], stereo_estimator=est)
    assert res["stereo_l"].method == "rectified_neural_stereo"
    assert res["stereo_l"].valid_fraction > 0.5
    assert float(np.median(res["stereo_l"].depth_m[res["stereo_l"].valid_mask])) == pytest.approx(0.56, abs=0.02)

    # Reversed frame order [right, left] still dispatches neural stereo onto stereo_l cleanly
    res_rev = estimate_multiview_stereo_depth([fr_rgb, fl_rgb], stereo_estimator=est)
    assert res_rev["stereo_l"].method == "rectified_neural_stereo"
    assert res_rev["stereo_l"].valid_fraction == pytest.approx(res["stereo_l"].valid_fraction, abs=1e-6)


def test_sira_o7k_negative_controls_exclude_mask_timing_clock_both_paths_and_public_ingestion() -> None:
    """Both epipolar ZNCC and rectified neural stereo fail closed on excluded partners, time skew, and clock mismatch."""
    from dataclasses import replace as _dc_replace

    boxes = [
        {"id": "overlap_red", "bounds": (-0.05, 0.05, -0.05, 0.05, 0.0, 0.08), "rgb": (210, 45, 45)},
        {"id": "left_only_blue", "bounds": (-0.42, -0.32, -0.05, 0.05, 0.0, 0.08), "rgb": (45, 95, 210)},
    ]
    f_l_gt, d_l_gt, masks_l = render_textured_raycast_scene(
        camera_id="cam_left", cam_pos=(-0.22, -0.52, 0.56), target=(-0.18, 0.0, 0.04), boxes=boxes,
    )
    f_r_gt, _, masks_r = render_textured_raycast_scene(
        camera_id="cam_right", cam_pos=(0.08, -0.52, 0.56), target=(0.16, 0.0, 0.04), boxes=boxes,
    )
    zero_d = np.zeros_like(d_l_gt)
    false_vm = np.zeros(d_l_gt.shape, dtype=np.bool_)
    f_l = CalibratedRGBDFrame(
        camera_id="cam_left", rgb_u8=f_l_gt.rgb_u8, depth_m=zero_d,
        intrinsics_3x3=f_l_gt.intrinsics_3x3, world_from_camera_4x4=f_l_gt.world_from_camera_4x4,
        valid_mask=false_vm, camera_convention="opencv",
        sensor_clock_id="rig-clock", observation_ns=1_000_000_000,
    )
    f_r = CalibratedRGBDFrame(
        camera_id="cam_right", rgb_u8=f_r_gt.rgb_u8, depth_m=zero_d,
        intrinsics_3x3=f_r_gt.intrinsics_3x3, world_from_camera_4x4=f_r_gt.world_from_camera_4x4,
        valid_mask=false_vm, camera_convention="opencv",
        sensor_clock_id="rig-clock", observation_ns=1_000_000_000,
    )
    ys_red, xs_red = np.nonzero(masks_l["overlap_red"])
    u_red, v_red = int(np.median(xs_red)), int(np.median(ys_red))

    # --- A. Epipolar ZNCC path negative controls + public SceneService ingestion ---
    # 1. Partner exclude_mask=True everywhere -> 0 valid pixels, 0 entities via public ingest_frames
    upd_excl, res_excl = populate_multiview_stereo_frames(
        [f_l, _dc_replace(f_r, exclude_mask=np.ones(d_l_gt.shape, dtype=np.bool_))]
    )
    assert int(np.count_nonzero(res_excl["cam_left"].valid_mask)) == 0
    assert res_excl["cam_left"].method == "uncorroborated_none"
    assert res_excl["cam_left"].partner_camera_ids == ()

    # 2. Partner partial exclude_mask over overlap_red -> 0 valid pixels on overlap_red in left, tabletop remains valid
    upd_part, res_part = populate_multiview_stereo_frames(
        [f_l, _dc_replace(f_r, exclude_mask=masks_r["overlap_red"])]
    )
    assert int(np.count_nonzero(res_part["cam_left"].valid_mask & masks_l["overlap_red"])) == 0
    assert int(np.count_nonzero(res_part["cam_left"].valid_mask)) > 1000
    # Same partial exclusion holds under downsampled plane sweep (conservative mask downsampling)
    _, res_part_ds = populate_multiview_stereo_frames(
        [f_l, _dc_replace(f_r, exclude_mask=masks_r["overlap_red"])],
        max_sweep_dim=80,
    )
    assert int(np.count_nonzero(res_part_ds["cam_left"].valid_mask & masks_l["overlap_red"])) == 0

    # 3. Source exclude_mask over overlap_red prevents partner from triangulating overlap_red too
    _, res_src_part = populate_multiview_stereo_frames(
        [_dc_replace(f_l, exclude_mask=masks_l["overlap_red"]), f_r]
    )
    assert int(np.count_nonzero(res_src_part["cam_left"].valid_mask & masks_l["overlap_red"])) == 0
    assert int(np.count_nonzero(res_src_part["cam_right"].valid_mask & masks_r["overlap_red"])) == 0

    # 4. Exposure timing skew (+10s) -> 0 valid pixels
    upd_skew, res_skew = populate_multiview_stereo_frames(
        [f_l, _dc_replace(f_r, observation_ns=11_000_000_000)]
    )
    assert int(np.count_nonzero(res_skew["cam_left"].valid_mask)) == 0
    assert int(np.count_nonzero(res_skew["cam_right"].valid_mask)) == 0
    assert res_skew["cam_left"].method == "uncorroborated_none"

    # 5. Mismatched sensor_clock_id -> 0 valid pixels
    upd_clk, res_clk = populate_multiview_stereo_frames(
        [f_l, _dc_replace(f_r, sensor_clock_id="other-clock")]
    )
    assert int(np.count_nonzero(res_clk["cam_left"].valid_mask)) == 0
    assert res_clk["cam_left"].method == "uncorroborated_none"

    # 6. Missing observation_ns=None or uncalibrated pose_source -> 0 valid pixels
    _, res_none = populate_multiview_stereo_frames([f_l, _dc_replace(f_r, observation_ns=None)])
    assert int(np.count_nonzero(res_none["cam_left"].valid_mask)) == 0
    _, res_both_none = populate_multiview_stereo_frames(
        [_dc_replace(f_l, observation_ns=None), _dc_replace(f_r, observation_ns=None)]
    )
    assert int(np.count_nonzero(res_both_none["cam_left"].valid_mask)) == 0
    _, res_uncal = populate_multiview_stereo_frames([f_l, _dc_replace(f_r, pose_source="vo_unaligned")])
    assert int(np.count_nonzero(res_uncal["cam_left"].valid_mask)) == 0

    # 7. Public SceneService ingestion verifies 0 fabricated 3D entities & invalid pixel queries
    svc = SceneService()
    try:
        client = svc.local_client()
        for sid, upd_frames, cfg in (
            ("neg_excl_all", upd_excl, IngestConfig(enable_entity_graph=True, stride=1)),
            ("neg_excl_red", upd_part, IngestConfig(enable_entity_graph=True, stride=1)),
            (
                "neg_skew_10s",
                upd_skew,
                IngestConfig(clock_id="rig-clock", observation_ns=1_000_000_000, enable_entity_graph=True, stride=1),
            ),
            (
                "neg_clock_mismatch",
                upd_clk,
                IngestConfig(clock_id="rig-clock", observation_ns=1_000_000_000, enable_entity_graph=True, stride=1),
            ),
        ):
            scene = client.open_scene(sid)
            ing = scene.writer.ingest_frames(
                upd_frames,
                config=cfg,
                plane_hint=PlaneHint.horizontal(0.0),
                mask_hints=[
                    EntityMaskHint2D(camera_id="cam_left", mask_bool_hw=masks_l["overlap_red"], entity_id_hint="overlap_red"),
                    EntityMaskHint2D(camera_id="cam_right", mask_bool_hw=masks_r["overlap_red"], entity_id_hint="overlap_red"),
                ],
            )
            ents = scene.queries.entities(at_cursor=ing.cursor).entity_states_3d
            assert "overlap_red" not in ents, f"{sid} fabricated overlap_red: {ents}"
            px = scene.queries.query_pixels([{"camera_id": "cam_left", "u": u_red, "v": v_red}])
            assert px.results[0]["validity"] != "valid", f"{sid} returned valid pixel on uncorroborated target"

        # Without explicit bundle time override, public ingest_frames ALSO rejects mismatched timestamps directly
        scene_strict = client.open_scene("neg_skew_strict")
        with pytest.raises(ValueError, match="capture clock and timestamp"):
            scene_strict.writer.ingest_frames(upd_skew, config=IngestConfig(enable_entity_graph=True, stride=1))
    finally:
        svc.shutdown()

    # --- B. Rectified neural stereo path negative controls + public SceneService ingestion ---
    boxes_s = [{"id": "box", "bounds": (-0.05, 0.05, -0.05, 0.05, 0.0, 0.08), "rgb": (200, 70, 50)}]
    sf_l_gt, sd_l, sm_l = render_textured_raycast_scene(
        camera_id="stereo_l", cam_pos=(-0.04, 0.0, 0.60), target=(-0.04, 0.0, 0.0), boxes=boxes_s, width=96, height=64
    )
    sf_r_gt, _, sm_r = render_textured_raycast_scene(
        camera_id="stereo_r", cam_pos=(0.04, 0.0, 0.60), target=(0.04, 0.0, 0.0), boxes=boxes_s, width=96, height=64
    )
    fx_s = float(sf_l_gt.intrinsics_3x3[0, 0])
    disp_val = fx_s * 0.08 / 0.56
    calls = {"count": 0}

    class _CountingMockOrtSession:
        def run(self, _out, feeds):
            calls["count"] += 1
            b, _, h, w = feeds["left_image"].shape
            return [np.full((b, 1, h, w), disp_val, dtype=np.float32)]

    est = FastFoundationStereoEstimator(_session=_CountingMockOrtSession(), check_lr_consistency=True)
    sz = np.zeros_like(sd_l)
    svm = np.zeros(sd_l.shape, dtype=np.bool_)
    sf_l = CalibratedRGBDFrame(
        camera_id="stereo_l", rgb_u8=sf_l_gt.rgb_u8, depth_m=sz,
        intrinsics_3x3=sf_l_gt.intrinsics_3x3, world_from_camera_4x4=sf_l_gt.world_from_camera_4x4,
        valid_mask=svm, sensor_clock_id="stereo-rig", observation_ns=1_000_000_000,
    )
    sf_r = CalibratedRGBDFrame(
        camera_id="stereo_r", rgb_u8=sf_r_gt.rgb_u8, depth_m=sz,
        intrinsics_3x3=sf_r_gt.intrinsics_3x3, world_from_camera_4x4=sf_r_gt.world_from_camera_4x4,
        valid_mask=svm, sensor_clock_id="stereo-rig", observation_ns=1_000_000_000,
    )

    # 1. Partner exclude_mask=True everywhere -> 0 valid pixels (and neural session not even invoked)
    upd_n_excl, res_n_excl = populate_multiview_stereo_frames(
        [sf_l, _dc_replace(sf_r, exclude_mask=np.ones(sd_l.shape, dtype=np.bool_))],
        stereo_estimator=est,
    )
    assert int(np.count_nonzero(res_n_excl["stereo_l"].valid_mask)) == 0
    assert res_n_excl["stereo_l"].method == "uncorroborated_none"
    assert calls["count"] == 0

    # 2. Partner +10s skew, mismatched clock, or missing timestamp -> 0 valid pixels (session not invoked)
    for bad_r in (
        _dc_replace(sf_r, observation_ns=11_000_000_000),
        _dc_replace(sf_r, sensor_clock_id="other-rig"),
        _dc_replace(sf_r, observation_ns=None),
    ):
        _, r_bad = populate_multiview_stereo_frames([sf_l, bad_r], stereo_estimator=est)
        assert int(np.count_nonzero(r_bad["stereo_l"].valid_mask)) == 0
        assert r_bad["stereo_l"].method == "uncorroborated_none"
    assert calls["count"] == 0

    # 3. Partner partial exclude_mask over right-view box -> left box pixels matching into masked right band are invalidated
    right_band_mask = np.zeros(sd_l.shape, dtype=np.bool_)
    right_band_mask[:, :36] = True
    _, res_n_part = populate_multiview_stereo_frames(
        [sf_l, _dc_replace(sf_r, exclude_mask=right_band_mask)],
        stereo_estimator=est,
    )
    assert calls["count"] > 0
    # Left pixel u matches right pixel u_r = u - disp_val (~u - 23.6); for u <= 58, u_r <= 34.4 lies in excluded band!
    assert int(np.count_nonzero(res_n_part["stereo_l"].valid_mask[:, :58])) == 0
    # Unmasked right region (u >= 65 -> u_r >= 41.4, well past patch border 36+3=39) still yields valid stereo pixels
    assert int(np.count_nonzero(res_n_part["stereo_l"].valid_mask[:, 65:])) > 50

    # 4. Ingest neural excluded-partner result through public SceneService -> 0 entities
    svc2 = SceneService()
    try:
        scene_n = svc2.local_client().open_scene("neg_neural_excl")
        ing_n = scene_n.writer.ingest_frames(
            upd_n_excl,
            config=IngestConfig(enable_entity_graph=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="stereo_l", mask_bool_hw=sm_l["box"], entity_id_hint="box"),
                EntityMaskHint2D(camera_id="stereo_r", mask_bool_hw=sm_r["box"], entity_id_hint="box"),
            ],
        )
        assert scene_n.queries.entities(at_cursor=ing_n.cursor).entity_states_3d == {}
    finally:
        svc2.shutdown()


def test_sira_i2h_dominant_color_and_roi_appearance_similarity_keypoints_symbols_and_unknown_controls() -> None:
    """Verify ObjectState3D & observe_roi appearance, reference similarity, cloth corners, symbols, and fail-closed unknown."""
    # 1. Deterministic CIELAB -> dominant_color calibration across canonical colors
    expected_colors = {
        "red": (220, 40, 40),
        "orange": (235, 130, 30),
        "yellow": (235, 220, 40),
        "green": (40, 175, 55),
        "cyan": (40, 195, 210),
        "blue": (40, 85, 220),
        "purple": (140, 50, 190),
        "pink": (240, 145, 180),
        "brown": (130, 75, 40),
        "white": (242, 242, 242),
        "gray": (130, 130, 130),
        "black": (18, 18, 18),
    }
    for label, rgb in expected_colors.items():
        lab = cv2.cvtColor(np.array([[rgb]], dtype=np.uint8), cv2.COLOR_RGB2LAB)[0, 0]
        assert dominant_color_from_lab(lab.tolist()) == label
    assert dominant_color_from_lab(None) == "unknown"
    assert dominant_color_from_lab([0.0, 128.0, 128.0]) == "unknown"

    # 2. Construct calibrated synthetic overhead RGB-D frame containing:
    #    - Red block entity (left)
    #    - Blue diamond deformable cloth patch with 4 crisp corners (center-right)
    #    - Crisp printed white sign "42" (top-right)
    #    - Heavily blurred sign "42" (bottom-left)
    #    - Occluded/invalid-depth region (bottom-right)
    w, h = 240, 180
    K = np.array([[220.0, 0.0, 120.0], [0.0, 220.0, 90.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _look_at_opencv((0.0, 0.0, 0.70), (0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))

    rgb = np.full((h, w, 3), (185, 180, 170), dtype=np.uint8)
    depth = np.full((h, w), 0.70, dtype=np.float32)
    valid_mask = np.ones((h, w), dtype=np.bool_)

    # Red entity [20:70, 25:75] at height +0.06m (z_cam = 0.64m)
    rgb[25:75, 20:70] = (215, 42, 38)
    depth[25:75, 20:70] = 0.64
    red_mask = np.zeros((h, w), dtype=np.bool_)
    red_mask[25:75, 20:70] = True

    # Diamond cloth surface centered at (120, 115) with 4 corners
    cloth_poly = np.array([[120, 82], [154, 115], [120, 148], [86, 115]], dtype=np.int32)
    cv2.fillPoly(rgb, [cloth_poly], (38, 88, 215))
    cloth_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(cloth_mask, [cloth_poly], 1)
    depth[cloth_mask > 0] = 0.68

    # Crisp printed sign "42" in [155:230, 15:65]
    rgb[15:65, 155:230] = (245, 245, 245)
    cv2.putText(rgb, "42", (166, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (15, 15, 15), 3, cv2.LINE_AA)

    # Blurred printed sign "42" in [8:80, 118:168] (non-overlapping with cloth diamond x=[86..154])
    blur_patch = np.full((50, 72, 3), 245, dtype=np.uint8)
    cv2.putText(blur_patch, "42", (10, 37), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (15, 15, 15), 3, cv2.LINE_AA)
    blur_patch = cv2.GaussianBlur(blur_patch, (15, 15), 4.0)
    rgb[118:168, 8:80] = blur_patch

    # Occluded / invalid-depth ROI in [170:230, 115:170]
    valid_mask[115:170, 170:230] = False
    depth[115:170, 170:230] = 0.0

    frame = CalibratedRGBDFrame(
        camera_id="cam_top",
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        valid_mask=valid_mask,
        camera_convention="opencv",
        observation_ns=1_000_000_000,
    )

    svc = SceneService()
    try:
        scene = svc.local_client().open_scene("i2h_roi_scene")
        ing = scene.writer.ingest_frames(
            [frame],
            config=IngestConfig(enable_entity_graph=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=red_mask, entity_id_hint="red_block")],
        )
        ents = scene.queries.entities(at_cursor=ing.cursor).entity_states_3d
        assert ents["red_block"]["dominant_color"] == "red"
        assert len(ents["red_block"]["mean_lab"]) == 3

        # A. Colored ROI + matching vs non-matching reference patch similarity
        ref_red = np.full((24, 24, 3), (215, 42, 38), dtype=np.uint8)
        ref_green = np.full((24, 24, 3), (40, 180, 50), dtype=np.uint8)
        roi_red = scene.queries.observe_roi("cam_top", bbox_px=[22, 27, 68, 73], reference_rgb_patch=ref_red)
        roi_mismatch = scene.queries.observe_roi("cam_top", bbox_px=[22, 27, 68, 73], reference_rgb_patch=ref_green)
        assert roi_red.observability == "verified"
        assert roi_red.dominant_color == "red"
        assert roi_red.mean_lab is not None
        assert roi_red.reference_similarity is not None and roi_red.reference_similarity["status"] == "verified"
        assert roi_red.reference_similarity["score"] > 0.88
        assert roi_mismatch.reference_similarity["score"] < 0.55

        # B. Deformable cloth diamond corners -> accurate 2D + 3D surface keypoints!
        roi_cloth = scene.queries.observe_roi("cam_top", bbox_px=[75, 72, 165, 158])
        assert roi_cloth.observability == "verified"
        assert roi_cloth.keypoints_status == "verified"
        contour_2d = [k for k in roi_cloth.surface_keypoints_2d if k["kind"] == "contour_corner"]
        assert len(contour_2d) >= 4, roi_cloth.surface_keypoints_2d
        assert len(roi_cloth.surface_keypoints_3d_m) >= 4
        # Every true cloth corner must be matched within 4 px in 2D and have valid 3D world height (~0.02 m)
        for tx, ty in cloth_poly:
            d_min = min(math.hypot(k["uv_px"][0] - tx, k["uv_px"][1] - ty) for k in contour_2d)
            assert d_min <= 4.5, f"missed cloth corner {(tx, ty)}, min_dist={d_min}"
        for kp3 in roi_cloth.surface_keypoints_3d_m[:4]:
            assert abs(kp3["xyz_m"][2] - 0.02) < 0.025

        # C. Crisp printed symbol readout
        roi_sym = scene.queries.observe_roi("cam_top", bbox_px=[155, 15, 230, 65], read_symbols=True)
        assert roi_sym.symbol_readout is not None
        assert roi_sym.symbol_readout["status"] == "verified", roi_sym.symbol_readout
        assert roi_sym.symbol_readout["text"] == "42", roi_sym.symbol_readout

        # D. Fail-closed unknown controls: blurred, occluded, and low-resolution crops
        roi_blur = scene.queries.observe_roi("cam_top", bbox_px=[8, 118, 80, 168], read_symbols=True)
        assert roi_blur.symbol_readout is not None and roi_blur.symbol_readout["status"] == "unknown"
        assert roi_blur.symbol_readout["text"] is None

        roi_occ = scene.queries.observe_roi("cam_top", bbox_px=[172, 117, 228, 168], reference_rgb_patch=ref_red, read_symbols=True)
        assert roi_occ.observability == "unknown"
        assert roi_occ.dominant_color == "unknown"
        assert roi_occ.mean_lab is None
        assert roi_occ.surface_keypoints_3d_m == ()
        assert roi_occ.reference_similarity["status"] == "unknown"
        assert roi_occ.symbol_readout["status"] == "unknown"

        roi_lowres = scene.queries.observe_roi("cam_top", bbox_px=[30, 30, 35, 35], reference_rgb_patch=ref_red, read_symbols=True)
        assert roi_lowres.observability == "unknown"
        assert roi_lowres.dominant_color == "unknown"
        assert roi_lowres.surface_keypoints_2d == ()
        assert roi_lowres.reference_similarity["status"] == "unknown"
        assert roi_lowres.symbol_readout["status"] == "unknown"
    finally:
        svc.shutdown()
