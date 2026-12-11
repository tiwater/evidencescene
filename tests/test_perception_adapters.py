"""Optional front-end perception adapters: FastFoundationStereo and SAM 3 concept/video segmentation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from evidencescene.client import SceneClient
from evidencescene.perception import (
    DEFAULT_SAM3_REPO_ID,
    DEFAULT_STEREO_ONNX_FILENAME,
    DEFAULT_STEREO_REPO_ID,
    FastFoundationStereoEstimator,
    SAM3ConceptSegmenter,
    SAM3VideoMaskTracker,
    disparity_to_depth_and_valid_mask,
    prepare_stereo_pair_imagenet,
    prune_sam3_tracker_session,
)
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.primitives.sam2_observation_session import SAM2ObservationSession
from evidencescene.service import SceneService
from evidencescene.spatial_runtime import PlaneHint
import math
from typing import Any
from evidencescene import (
    IngestConfig,
    PlaneHint,
    SceneClient,
)
from evidencescene.volumetric import EntityMaskHint2D
from evidencescene.perception.sam3_segmenter import (
    ConceptDetection,
    ExternalBoxProposal,
    SAM3ConceptSegmenter,
    suppress_cross_concept_splits,
)
from evidencescene.protocol.robot import ReachCapabilitySpec


# --- Consolidated from test_perception_sam3_and_fast_stereo.py ---

from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneService
def test_prepare_stereo_pair_imagenet_handles_ir_grayscale_and_pad32() -> None:
    """Grayscale RealSense IR stereo and non-multiple-of-32 shapes normalize and pad cleanly."""
    left_ir = np.full((100, 150), 128, dtype=np.uint8)
    right_ir = np.full((100, 150), 128, dtype=np.uint8)
    l_nchw, r_nchw, orig_hw = prepare_stereo_pair_imagenet(left_ir, right_ir, pad_multiple=32)
    assert orig_hw == (100, 150)
    assert l_nchw.shape == (1, 3, 128, 160)
    assert r_nchw.shape == (1, 3, 128, 160)
    assert l_nchw.dtype == np.float32
    # Check exact ImageNet normalization on channel 0: (128/255 - 0.485) / 0.229
    expected_r = (128.0 / 255.0 - 0.485) / 0.229
    assert np.allclose(l_nchw[0, 0, :100, :150], expected_r, atol=1e-4)


def test_disparity_to_depth_and_valid_mask_fail_closed_gates() -> None:
    """Verify exact metric conversion, remove_invisible, L-R occlusion rejection, and gradient flying-pixel suppression."""
    h, w = 64, 128
    fx, baseline = 500.0, 0.06  # fx * B = 30.0
    # True plane at Z = 1.0 m -> disp = 30.0 px
    disp_l = np.full((h, w), 30.0, dtype=np.float32)
    disp_r = np.full((h, w), 30.0, dtype=np.float32)

    # Inject a simulated occluded strip in columns 50..59 (right disparity disagrees by +8 px!)
    disp_r[:, 20:30] = 38.0  # corresponds to u_L = u_R + 30 = 50..59
    # Inject a sharp flying-pixel discontinuity spike at col 90
    disp_l[:, 90] = 42.0

    depth_m, valid_mask, lr_err = disparity_to_depth_and_valid_mask(
        disp_l,
        fx_px=fx,
        baseline_m=baseline,
        disparity_right_px=disp_r,
        remove_invisible=True,
        lr_max_diff_px=1.5,
        max_disparity_grad_px=3.0,
        min_depth_m=0.1,
        max_depth_m=3.0,
    )
    assert lr_err is not None
    # 1. Non-overlapping left border u < 30 must be strictly invalid with depth_m == 0.0
    assert not np.any(valid_mask[:, :30])
    assert np.all(depth_m[:, :30] == 0.0)
    # 2. Occluded strip u in 50..59 must be rejected by L-R consistency
    assert not np.any(valid_mask[:, 50:60])
    assert np.all(lr_err[:, 50:60] >= 7.9)
    # 3. Flying-pixel discontinuity around col 90 must be rejected
    assert not np.any(valid_mask[:, 89:92])
    # 4. Clean interior columns (e.g. 35..45, 70..85) stay valid with exact Z = 1.000 m
    assert np.all(valid_mask[:, 35:45])
    assert np.all(valid_mask[:, 70:85])
    assert np.allclose(depth_m[:, 70:85], 1.0, atol=1e-5)


def test_fast_foundation_stereo_estimator_mock_session_and_es_ingestion() -> None:
    """Mock ONNX session exercises batched B=2 L-R consistency, unpadding, and CalibratedRGBDFrame ingestion."""

    class _MockStereoSession:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int, int]] = []

        def get_providers(self) -> list[str]:
            return ["MockExecutionProvider"]

        def run(self, _outputs, feed_dict):
            l_in = feed_dict["left_image"]
            b, _, hh, ww = l_in.shape
            self.calls.append((b, hh, ww))
            # Constant disparity = 20.0 px (Z = fx*B/20 = 0.90 m), except batch item 1 injects
            # an L-R mismatch in the upper-left corner so we verify unpadding + L-R flip indexing!
            out = np.full((b, 1, hh, ww), 20.0, dtype=np.float32)
            if b == 2:
                # Recall out[1, 0, :, ::-1] is disp_R; mismatch at u_R = 40..49 -> u_L = 60..69
                disp_r_unflipped = np.full((hh, ww), 20.0, dtype=np.float32)
                disp_r_unflipped[20:40, 40:50] = 26.0
                out[1, 0] = disp_r_unflipped[:, ::-1]
            return [out]

    mock_sess = _MockStereoSession()
    est = FastFoundationStereoEstimator(check_lr_consistency=True, _session=mock_sess)
    # Non-multiple-of-32 image (90x110 -> padded to 96x128)
    left_rgb = np.full((90, 110, 3), 140, dtype=np.uint8)
    right_rgb = np.full((90, 110, 3), 140, dtype=np.uint8)
    K = np.array([[300.0, 0.0, 54.5], [0.0, 300.0, 44.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera looking straight down from z=0.90m so Z_cam=0.90m lands exactly on tabletop z=0.0m
    T_wc = np.array(
        [
            [1.0, 0.0, 0.0, 0.25],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.90],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    frame, res = est.to_calibrated_frame(
        left_rgb,
        right_rgb,
        camera_id="stereo_head",
        intrinsics_3x3=K,
        baseline_m=0.06,
        world_from_camera_4x4=T_wc,
        observation_ns=1_000_000,
    )
    assert mock_sess.calls == [(2, 96, 128)]
    assert res.depth_m.shape == (90, 110)
    assert res.valid_mask.shape == (90, 110)
    assert not np.any(res.valid_mask[:, :20])  # remove_invisible left border
    assert not np.any(res.valid_mask[20:40, 60:70])  # L-R mismatch properly mapped after unflip+unpad!
    assert np.all(res.valid_mask[50:80, 30:100])
    assert np.allclose(res.depth_m[50:80, 30:100], 0.90, atol=1e-4)
    assert frame.valid_mask is not None and np.array_equal(frame.valid_mask, res.valid_mask)

    # End-to-end ingestion into SceneService succeeds cleanly
    client = SceneClient.in_process(SceneService())
    try:
        sc = client.open_scene("stereo_mock_scene")
        cur = sc.writer.ingest_frames(
            [frame],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        assert cur.cursor.revision >= 1
    finally:
        client.close()


def test_sam3_concept_segmenter_and_bounded_video_tracker_contracts() -> None:
    """Mock SAM 3 image & streaming video contracts verify sorting, O(1) pruning, and SAM2ObservationSession compat."""

    class _MockImgProcessor:
        def __call__(self, images, text, return_tensors="pt", **_kw):
            w, h = images.size
            return {"original_sizes": [[h, w]], "text": text}

        def post_process_instance_segmentation(self, outputs, threshold=0.35, mask_threshold=0.5, target_sizes=None):
            h, w = target_sizes[0]
            m_hi = np.zeros((h, w), dtype=bool)
            m_hi[10:40, 20:50] = True
            m_lo = np.zeros((h, w), dtype=bool)
            m_lo[50:70, 60:80] = True
            # Return intentionally unsorted to verify descending-score ordering
            return [
                {
                    "masks": np.stack([m_lo, m_hi], axis=0),
                    "boxes": np.array([[60.0, 50.0, 80.0, 70.0], [20.0, 10.0, 50.0, 40.0]], dtype=np.float32),
                    "scores": np.array([0.42, 0.93], dtype=np.float32),
                }
            ]

    class _MockImgModel:
        def __call__(self, **_kw):
            return {"ok": True}

    seg = SAM3ConceptSegmenter(_model=_MockImgModel(), _processor=_MockImgProcessor())
    rgb = np.zeros((80, 100, 3), dtype=np.uint8)
    res = seg.segment_text(rgb, "red mug")
    assert len(res.detections) == 2
    assert res.best_detection is not None and res.best_detection.score == pytest.approx(0.93)
    emb = res.to_entity_mask_by_camera("cam_high", best_only=True)
    assert "cam_high" in emb and int(emb["cam_high"].sum()) == 30 * 30
    sem_obs = res.to_semantic_observation(source_id="cam_high", image_bytes_sha256="abc123")
    assert len(sem_obs.candidates) == 2 and sem_obs.candidates[0].query_phrase == "red mug"

    # Mock streaming video session + tracker verifying explicit monotonic frame_idx & O(1) pruning
    class _MockSession:
        def __init__(self) -> None:
            self.processed_frames: dict[int, object] = {}
            self.output_dict_per_obj: dict[int, dict[str, dict[int, object]]] = {
                0: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            }
            self.frames_tracked_per_obj: dict[int, dict[int, object]] = {0: {}}

    class _MockVidProcessor:
        def init_video_session(self, **_kw):
            return _MockSession()

        def __call__(self, images, **_kw):
            w, h = images.size
            return SimpleNamespace(pixel_values=[np.zeros((3, h, w), dtype=np.float32)], original_sizes=[[h, w]])

        def add_inputs_to_inference_session(self, inference_session, frame_idx, obj_ids, input_masks, **_kw):
            inference_session.output_dict_per_obj[0]["cond_frame_outputs"][frame_idx] = input_masks

        def post_process_masks(self, masks_list, original_sizes=None, binarize=True):
            return [masks_list[0]]

    class _MockVidModel:
        def __init__(self) -> None:
            self.seen_frame_indices: list[int] = []

        def __call__(self, inference_session, frame_idx, frame):
            self.seen_frame_indices.append(int(frame_idx))
            inference_session.processed_frames[int(frame_idx)] = frame
            if int(frame_idx) > 0:
                inference_session.output_dict_per_obj[0]["non_cond_frame_outputs"][int(frame_idx)] = object()
                inference_session.frames_tracked_per_obj[0][int(frame_idx)] = True
            h, w = frame.shape[1], frame.shape[2]
            m = np.zeros((1, 1, h, w), dtype=bool)
            m[0, 0, 15:45, 25:55] = True
            return SimpleNamespace(pred_masks=m)

    mock_vid_model = _MockVidModel()
    tracker = SAM3VideoMaskTracker(
        keep_non_cond_frames=4,
        _model=mock_vid_model,
        _processor=_MockVidProcessor(),
    )
    assert tracker.bounded_forward_memory is True

    # Plug directly into SAM2ObservationSession (with maximum_frames=None requiring bounded_forward_memory=True!)
    session_wrap = SAM2ObservationSession(tracker, maximum_frames=None)
    anchor = np.zeros((80, 100), dtype=bool)
    anchor[15:45, 25:55] = True
    K = np.array([[200.0, 0.0, 50.0], [0.0, 200.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth_mm = np.full((80, 100), 800, dtype=np.uint16)

    for i in range(12):
        ts = (i + 1) * 33_333_333
        inp = RegisteredBundleTrackInput(
            stream_key=("test", "e0", "cam", "obj", "calib", "rgb", "depth"),
            color_timestamp_ns=ts,
            depth_timestamp_ns=ts,
            color_rgb=rgb,
            depth_mm=depth_mm,
            mask=anchor,
            intrinsics=K,
            source_evidence_hash=hashlib.sha256(f"f{i}".encode()).hexdigest(),
        )
        out_inp = session_wrap.advance(inp, initialize=(i == 0))
        assert out_inp is not None and int(out_inp.mask.sum()) == 30 * 30

    # Strict monotonic frame indices (never aliased by pruning!)
    assert mock_vid_model.seen_frame_indices == list(range(12))
    # Strict O(1) bounded memory after 12 frames with keep_non_cond_frames=4
    assert len(tracker._session.processed_frames) == 1
    assert len(tracker._session.output_dict_per_obj[0]["non_cond_frame_outputs"]) <= 5
    assert 0 in tracker._session.output_dict_per_obj[0]["cond_frame_outputs"]

    # Standalone prune helper sanity
    assert prune_sam3_tracker_session(tracker._session, 11, keep_non_cond_frames=4) == 0


def _has_live_stereo() -> bool:
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return False
        hf_hub_download(DEFAULT_STEREO_REPO_ID, DEFAULT_STEREO_ONNX_FILENAME, local_files_only=True)
        return True
    except Exception:
        return False


def _has_live_sam3() -> bool:
    try:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Sam3Model, Sam3TrackerVideoModel  # noqa: F401

        if not torch.cuda.is_available():
            return False
        hf_hub_download(DEFAULT_SAM3_REPO_ID, "model.safetensors", local_files_only=True)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_live_stereo(), reason="Live C-Fast-FoundationStereo CUDA ONNX + local weights unavailable")
def test_live_gpu_c_fast_foundation_stereo_accuracy_and_lr_occlusion_gate() -> None:
    """Live RTX GPU test: C-Fast-FoundationStereo ONNX achieves sub-pixel disparity MAE on real textured shift."""
    import cv2

    rng = np.random.default_rng(7)
    h, w, disp_gt = 256, 384, 24
    base = rng.uniform(0, 255, (h // 6, (w + 48) // 6, 3)).astype(np.float32)
    tex = np.clip(cv2.resize(base, (w + 48, h), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)
    left = tex[:, :w]
    right = tex[:, disp_gt : disp_gt + w]

    est = FastFoundationStereoEstimator(local_files_only=True, check_lr_consistency=True)
    res = est.estimate_depth(left, right, fx_px=500.0, baseline_m=0.06)
    assert res.provider == "CUDAExecutionProvider"
    # Interior region away from left non-overlapping border must be >95% valid and within <0.2 px MAE
    interior = res.valid_mask[24:-24, disp_gt + 16 : -24]
    assert float(np.mean(interior)) >= 0.95
    z_gt = 500.0 * 0.06 / disp_gt
    err_mm = np.abs(res.depth_m[24:-24, disp_gt + 16 : -24][interior] - z_gt) * 1000.0
    assert float(np.mean(err_mm)) <= 5.0


@pytest.mark.skipif(not _has_live_sam3(), reason="Live SAM 3 CUDA weights + transformers>=5 unavailable")
def test_live_gpu_sam3_concept_segmenter_and_video_tracker() -> None:
    """Live RTX GPU test: SAM 3 text-prompt segmentation + O(1) VRAM video tracking on real YCB bleach0."""
    ycb_bleach = Path.home() / ".cache/evidencescene-public-ycbineoat/bleach0"
    if not ycb_bleach.is_dir():
        pytest.skip("YCBInEOAT bleach0 cache not present")
    import cv2

    rgb_paths = sorted((ycb_bleach / "rgb").glob("*.png"))[:8]
    gt0 = cv2.imread(str(sorted((ycb_bleach / "gt_mask").glob("*.png"))[0]), cv2.IMREAD_GRAYSCALE) > 0
    rgb0 = cv2.cvtColor(cv2.imread(str(rgb_paths[0])), cv2.COLOR_BGR2RGB)

    seg = SAM3ConceptSegmenter(local_files_only=True)
    res = seg.segment_text(rgb0, "white bleach bottle", threshold=0.35)
    assert res.best_detection is not None
    m0 = res.best_detection.mask_bool_hw
    iou0 = int(np.sum(m0 & gt0)) / max(1, int(np.sum(m0 | gt0)))
    assert iou0 >= 0.80, f"Expected SAM3 bleach0 IoU >= 0.80, got {iou0:.4f}"

    tracker = SAM3VideoMaskTracker(local_files_only=True, keep_non_cond_frames=4)
    for i, rp in enumerate(rgb_paths):
        rgb_i = cv2.cvtColor(cv2.imread(str(rp)), cv2.COLOR_BGR2RGB)
        tracked = tracker.track(image=rgb_i, anchor_mask=(m0 if i == 0 else None))
        assert tracked is not None and tracked.frame_idx == i and int(tracked.mask.sum()) >= 500
    assert len(tracker._session.processed_frames) == 1
    assert len(tracker._session.output_dict_per_obj[0]["non_cond_frame_outputs"]) <= 5



# --- Consolidated from test_v4110_sam3_anti_split_and_rim_comfort.py ---

def _look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - c
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_w))) > 0.99:
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-9)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = c
    return T


def _render_boxes_and_bowls(
    camera_id: str,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    boxes: list[dict[str, Any]] = (),
    elliptical_bowls: list[dict[str, Any]] = (),
    width: int = 160,
    height: int = 120,
    fov_deg: float = 55.0,
    table_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Ray-cast tabletop, axis-aligned/yawed boxes, and hollow elliptical bowls with per-object 2D masks."""
    f = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    K = np.array([[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _look_at_opencv(cam_pos, target)
    R_wc = T_wc[:3, :3]
    o = T_wc[:3, 3]

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64) + 0.5, np.arange(height, dtype=np.float64) + 0.5)
    d_cam = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)
    d_w = d_cam @ R_wc.T  # ray parameterization: p(t) = o + t * d_w, where t == optical z_cam!

    depth = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    label_id = np.full((height, width), -1, dtype=np.int32)

    # Intersect tabletop plane z = table_z
    dz = d_w[..., 2]
    hit_tbl = dz < -1e-6
    t_tbl = np.where(hit_tbl, (table_z - o[2]) / np.where(hit_tbl, dz, -1.0), np.inf)
    valid_tbl = hit_tbl & (t_tbl > 0.05) & (t_tbl < depth)
    depth[valid_tbl] = t_tbl[valid_tbl]
    rgb[valid_tbl] = (205, 200, 192)

    names: list[str] = []

    # Solid axis-aligned / yawed boxes
    for box in boxes:
        oid = len(names)
        names.append(str(box["name"]))
        cx, cy, cz = box["center"]
        sx, sy, sz = box["extents"]
        yaw = math.radians(float(box.get("yaw_deg", 0.0)))
        c_y, s_y = math.cos(-yaw), math.sin(-yaw)
        R_inv = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        o_loc = R_inv @ (o - np.array([cx, cy, cz], dtype=np.float64))
        d_loc = d_w @ R_inv.T
        half = np.array([0.5 * sx, 0.5 * sy, 0.5 * sz], dtype=np.float64)
        inv_d = np.where(np.abs(d_loc) > 1e-9, 1.0 / np.where(np.abs(d_loc) > 1e-9, d_loc, 1.0), 1e12)
        t0 = (-half - o_loc) * inv_d
        t1 = (half - o_loc) * inv_d
        t_enter = np.max(np.minimum(t0, t1), axis=-1)
        t_exit = np.min(np.maximum(t0, t1), axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter < depth)
        t_hit = np.where(t_enter > 0.05, t_enter, t_exit)
        hit &= (t_hit > 0.05) & (t_hit < depth)
        depth[hit] = t_hit[hit]
        rgb[hit] = tuple(int(v) for v in box.get("color", (160, 120, 90)))
        label_id[hit] = oid

    # Hollow elliptical bowls (outer wall + floor + inner cavity)
    for bowl in elliptical_bowls:
        oid = len(names)
        names.append(str(bowl["name"]))
        bx, by = float(bowl["cx"]), float(bowl["cy"])
        rx, ry = float(bowl["rx"]), float(bowl["ry"])
        wall_t = float(bowl["wall_t"])
        z0, z1 = float(bowl["z0"]), float(bowl["z1"])
        floor_z = z0 + min(0.012, 0.25 * (z1 - z0))
        color = tuple(int(v) for v in bowl.get("color", (210, 195, 175)))
        rx_in = max(0.01, rx - wall_t)
        ry_in = max(0.01, ry - wall_t)

        # Sample dense ray march near the bowl AABB for crisp rim + inner wall + floor geometry
        t_lo = max(0.05, float(np.linalg.norm(o - np.array([bx, by, 0.5 * (z0 + z1)]))) - max(rx, ry, z1 - z0) - 0.15)
        t_hi = float(np.linalg.norm(o - np.array([bx, by, 0.5 * (z0 + z1)]))) + max(rx, ry, z1 - z0) + 0.15
        # Intersect outer box first to restrict work
        o_b = o - np.array([bx, by, 0.5 * (z0 + z1)])
        half_b = np.array([rx + 0.005, ry + 0.005, 0.5 * (z1 - z0) + 0.005])
        inv_d = np.where(np.abs(d_w) > 1e-9, 1.0 / np.where(np.abs(d_w) > 1e-9, d_w, 1.0), 1e12)
        tb0 = (-half_b - o_b) * inv_d
        tb1 = (half_b - o_b) * inv_d
        te = np.maximum(np.max(np.minimum(tb0, tb1), axis=-1), t_lo)
        tx = np.minimum(np.min(np.maximum(tb0, tb1), axis=-1), t_hi)
        cand = tx > te
        ys_c, xs_c = np.nonzero(cand)
        if len(ys_c) > 0:
            n_steps = 96
            ts_grid = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)[None, :]
            te_c = te[ys_c, xs_c][:, None]
            tx_c = tx[ys_c, xs_c][:, None]
            t_s = te_c + ts_grid * (tx_c - te_c)
            dc = d_w[ys_c, xs_c]
            px = o[0] + t_s * dc[:, 0:1] - bx
            py = o[1] + t_s * dc[:, 1:2] - by
            pz = o[2] + t_s * dc[:, 2:3]
            in_outer = ((px / rx) ** 2 + (py / ry) ** 2 <= 1.0) & (pz >= z0) & (pz <= z1)
            in_cavity = ((px / rx_in) ** 2 + (py / ry_in) ** 2 < 1.0) & (pz > floor_z)
            solid = in_outer & (~in_cavity)
            any_hit = np.any(solid, axis=1)
            if np.any(any_hit):
                first_k = np.argmax(solid[any_hit], axis=1)
                t_best = t_s[any_hit, first_k]
                yy = ys_c[any_hit]
                xx = xs_c[any_hit]
                closer = t_best < depth[yy, xx]
                yy, xx, t_best = yy[closer], xx[closer], t_best[closer]
                depth[yy, xx] = t_best
                rgb[yy, xx] = color
                label_id[yy, xx] = oid

    depth_f32 = np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)
    masks = {name: (label_id == idx) for idx, name in enumerate(names)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_f32,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        sensor_clock_id="sim",
        observation_ns=observation_ns,
    )
    return frame, masks


def _rect_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.bool_)
    m[y0:y1, x0:x1] = True
    return m


def test_v4110_es_b6w_whole_vs_split_parts_promotion() -> None:
    """Two-tone utensil split ('carrot' 0.738 + 'spoon' 0.531) promotes whole 'spoon' (0.258)."""
    h, w = 100, 140
    m_handle = _rect_mask(h, w, 20, 42, 65, 58)  # 45x16 = 720 px
    m_bowl = _rect_mask(h, w, 66, 38, 102, 62)   # 36x24 = 864 px (1 px seam gap)
    m_whole = m_handle | m_bowl | _rect_mask(h, w, 64, 42, 67, 58)

    cands = [
        ConceptDetection(label="carrot", score=0.738, bbox_xyxy=(20, 42, 65, 58), mask_bool_hw=m_handle),
        ConceptDetection(label="spoon", score=0.531, bbox_xyxy=(66, 38, 102, 62), mask_bool_hw=m_bowl),
        ConceptDetection(label="spoon", score=0.258, bbox_xyxy=(20, 38, 102, 62), mask_bool_hw=m_whole),
    ]
    kept, suppressed = suppress_cross_concept_splits(cands, primary_threshold=0.35, min_whole_score=0.18)
    assert len(kept) == 1
    assert kept[0].label == "spoon"
    assert kept[0].source == "sam3_hybrid_promoted"
    assert kept[0].suppressed_part_count == 2
    assert kept[0].bbox_xyxy == (20, 38, 102, 62)
    comp_labels = {lbl for lbl, _ in kept[0].competing_labels}
    assert comp_labels == {"carrot", "spoon"}
    assert len(suppressed) == 2


def test_v4110_es_b6w_negative_controls_bowl_apple_and_tray() -> None:
    """Negative controls: apple inside bowl AND two separate bowls on a tray are NEVER merged."""
    h, w = 120, 160
    # 1. Apple (20% area) inside bowl (100% area) -> BOTH preserved
    m_bowl = _rect_mask(h, w, 20, 20, 100, 100)   # 6400 px
    m_apple = _rect_mask(h, w, 42, 42, 78, 78)    # 1296 px (~20.2%)
    kept_ba, supp_ba = suppress_cross_concept_splits(
        [
            ConceptDetection(label="bowl", score=0.82, bbox_xyxy=(20, 20, 100, 100), mask_bool_hw=m_bowl),
            ConceptDetection(label="apple", score=0.79, bbox_xyxy=(42, 42, 78, 78), mask_bool_hw=m_apple),
        ]
    )
    assert {d.label for d in kept_ba} == {"bowl", "apple"}
    assert len(supp_ba) == 0

    # 2. Two disconnected bowls (20 px gap) sitting inside a large tray -> ALL THREE preserved
    m_tray = _rect_mask(h, w, 10, 15, 150, 105)    # 12600 px
    m_b1 = _rect_mask(h, w, 15, 20, 70, 100)       # 4400 px
    m_b2 = _rect_mask(h, w, 90, 20, 145, 100)      # 4400 px (20 px gap -> 70% area combined, NOT contiguous!)
    kept_tb, supp_tb = suppress_cross_concept_splits(
        [
            ConceptDetection(label="tray", score=0.75, bbox_xyxy=(10, 15, 150, 105), mask_bool_hw=m_tray),
            ConceptDetection(label="bowl_left", score=0.71, bbox_xyxy=(15, 20, 70, 100), mask_bool_hw=m_b1),
            ConceptDetection(label="bowl_right", score=0.69, bbox_xyxy=(90, 20, 145, 100), mask_bool_hw=m_b2),
        ]
    )
    assert {d.label for d in kept_tb} == {"tray", "bowl_left", "bowl_right"}
    assert len(supp_tb) == 0

    # 3. Cross-concept same-region NMS keeps highest score and logs competing label
    m_mug = _rect_mask(h, w, 30, 30, 70, 70)
    m_cup = _rect_mask(h, w, 32, 31, 69, 69)
    kept_mc, supp_mc = suppress_cross_concept_splits(
        [
            ConceptDetection(label="mug", score=0.85, bbox_xyxy=(30, 30, 70, 70), mask_bool_hw=m_mug),
            ConceptDetection(label="cup", score=0.62, bbox_xyxy=(32, 31, 69, 69), mask_bool_hw=m_cup),
        ]
    )
    assert len(kept_mc) == 1
    assert kept_mc[0].label == "mug"
    assert kept_mc[0].competing_labels == (("cup", 0.62),)
    assert len(supp_mc) == 1 and supp_mc[0].label == "cup"


def test_v4110_es_b6w_segment_concepts_default_honest_and_box_refinement() -> None:
    """Default segment_concepts returns honest masks + overlap/containment metadata without silent drops."""
    h, w = 80, 120
    img = np.zeros((h, w, 3), dtype=np.uint8)
    m_target = _rect_mask(h, w, 15, 20, 45, 50)
    m_handle = _rect_mask(h, w, 15, 20, 30, 50)
    m_head = _rect_mask(h, w, 30, 20, 45, 50)
    m_leak_1 = _rect_mask(h, w, 70, 10, 100, 40)
    m_leak_2 = _rect_mask(h, w, 75, 45, 105, 75)

    class _MockProcessor:
        def __call__(self, *, images=None, text=None, input_boxes=None, input_boxes_labels=None, return_tensors="pt"):
            return {
                "text": text,
                "input_boxes": input_boxes,
                "original_sizes": [[h, w]],
            }

        def post_process_instance_segmentation(self, outputs, *, threshold, mask_threshold, target_sizes):
            masks = outputs["masks"]
            boxes = outputs["boxes"]
            scores = outputs["scores"]
            keep = [i for i, s in enumerate(scores) if s >= threshold]
            return [
                {
                    "masks": np.asarray([masks[i] for i in keep], dtype=bool) if keep else np.zeros((0, h, w), dtype=bool),
                    "boxes": np.asarray([boxes[i] for i in keep], dtype=np.float32) if keep else np.zeros((0, 4), dtype=np.float32),
                    "scores": np.asarray([scores[i] for i in keep], dtype=np.float32) if keep else np.zeros((0,), dtype=np.float32),
                }
            ]

    class _MockModel:
        def __call__(self, *, text=None, input_boxes=None, original_sizes=None):
            if input_boxes is None:
                if text == "carrot":
                    return {"masks": [m_handle], "boxes": [(15, 20, 30, 50)], "scores": [0.74]}
                if text == "spoon":
                    # Whole spoon (0.42) + head (0.53) + low-confidence noise (0.21 < threshold 0.35)
                    return {
                        "masks": [m_head, m_target, m_leak_1],
                        "boxes": [(30, 20, 45, 50), (15, 20, 45, 50), (70, 10, 100, 40)],
                        "scores": [0.53, 0.42, 0.21],
                    }
                # Low-res text prompts return empty
                return {"masks": [], "boxes": [], "scores": []}
            box = input_boxes[0][0]
            # Box prompt near (15, 20, 45, 50) returns the true mask PLUS 2 image-wide exemplar leaks!
            if abs(box[0] - 15.0) < 5.0:
                return {
                    "masks": [m_leak_1, m_target, m_leak_2],
                    "boxes": [(70, 10, 100, 40), (16, 21, 44, 49), (75, 45, 105, 75)],
                    "scores": [0.92, 0.31, 0.88],
                }
            return {"masks": [], "boxes": [], "scores": []}

    seg = SAM3ConceptSegmenter(_model=_MockModel(), _processor=_MockProcessor())

    # 1. Default suppress_splits=False: honest detections strictly >= threshold=0.35, zero silent drops,
    #    pure geometric containment metadata populated (whole spoon contains carrot + spoon head!)
    res_honest = seg.segment_concepts(img, prompts=["carrot", "spoon"], threshold=0.35)
    assert len(res_honest.suppressed_detections) == 0
    assert len(res_honest.detections) == 3  # 0.21 leak NOT fished out; all 3 >=0.35 kept honestly!
    whole_det = [d for d in res_honest.detections if d.bbox_xyxy == (15.0, 20.0, 45.0, 50.0)][0]
    assert set(whole_det.contained_labels) == {"carrot", "spoon"}
    handle_det = [d for d in res_honest.detections if d.label == "carrot"][0]
    assert handle_det.contained_in_labels == ("spoon",)

    # 2. Explicit opt-in suppress_splits=True suppresses the two split parts cleanly
    res_supp = seg.segment_concepts(img, prompts=["carrot", "spoon"], threshold=0.35, suppress_splits=True)
    assert len(res_supp.detections) == 1
    assert res_supp.detections[0].label == "spoon"
    assert res_supp.detections[0].suppressed_part_count == 2

    # 3. ExternalBoxProposal refinement filters Sam3Model visual-exemplar leaks strictly by box IoU
    ext = [
        ExternalBoxProposal(label="red cube", bbox_xyxy=(15, 20, 45, 50), score=0.46, source="gdino"),
        ExternalBoxProposal(label="missed block", bbox_xyxy=(80, 40, 110, 70), score=0.52, source="gdino"),
    ]
    res_ext = seg.segment_concepts(
        img,
        prompts=["red cube", "missed block"],
        threshold=0.35,
        external_proposals=ext,
        allow_box_mask_fallback=True,
    )
    assert len(res_ext.detections) == 2
    by_lbl = {d.label: d for d in res_ext.detections}
    assert by_lbl["red cube"].source == "sam3_box_prompt"
    assert by_lbl["red cube"].bbox_xyxy == (16.0, 21.0, 44.0, 49.0)
    assert by_lbl["red cube"].score == pytest.approx(0.46)
    assert by_lbl["missed block"].source == "external_box_fallback"

    hints = res_ext.to_mask_hints("cam0")
    assert len(hints) == 2
    assert {hm.concept_label for hm in hints} == set(by_lbl)
    assert all(isinstance(hm, EntityMaskHint2D) and hm.camera_id == "cam0" for hm in hints)

    res_strict = seg.segment_concepts(
        img,
        prompts=["red cube", "missed block"],
        external_proposals=ext,
        allow_box_mask_fallback=False,
    )
    assert [d.label for d in res_strict.detections] == ["red cube"]


def test_v4110_es_b6w_live_gpu_sam3_segment_concepts() -> None:
    """Live RTX 4090 D smoke test for SAM3ConceptSegmenter.segment_concepts (auto-skipped without GPU/weights)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not torch.cuda.is_available() or not hasattr(transformers, "Sam3Model"):
        pytest.skip("CUDA + transformers Sam3Model required for live GPU test")

    # Prefer cached YCBInEOAT bleach0 frame if present on host, else a synthetic textured tabletop frame
    ycb_img_path = Path("/home/hugh/tc/evidencescene/data/ycbineoat/bleach0/rgb/000000.png")
    if ycb_img_path.exists():
        from PIL import Image

        rgb_u8 = np.asarray(Image.open(ycb_img_path).convert("RGB"), dtype=np.uint8)
        prompts = ["bleach bottle", "white bottle", "bottle cap"]
        ext = [ExternalBoxProposal(label="bleach bottle", bbox_xyxy=(240, 170, 390, 400), score=0.50)]
    else:
        f, _ = _render_boxes_and_bowls(
            "cam0",
            (0.0, -0.45, 0.55),
            (0.0, 0.0, 0.04),
            boxes=[
                {"name": "red_box", "center": (0.0, 0.0, 0.04), "extents": (0.08, 0.08, 0.08), "color": (210, 40, 35)},
            ],
            width=320,
            height=240,
        )
        rgb_u8 = f.rgb_u8
        prompts = ["red box", "red block"]
        ext = []

    try:
        seg = SAM3ConceptSegmenter(local_files_only=True)
        res = seg.segment_concepts(rgb_u8, prompts=prompts, threshold=0.30, external_proposals=ext)
    except Exception as exc:
        if "local_files_only" in str(exc) or "cannot find the requested files" in str(exc).lower():
            pytest.skip(f"facebook/sam3 weights not cached locally: {exc}")
        raise

    assert res.image_width == rgb_u8.shape[1]
    assert res.image_height == rgb_u8.shape[0]
    assert res.latency_ms > 0.0
    if ycb_img_path.exists():
        assert len(res.detections) >= 1
        assert any(int(np.count_nonzero(d.mask_bool_hw)) >= 500 for d in res.detections)


def test_multiview_3d_consensus_promotes_corroborated_subthreshold_and_blocks_single_view_es_3ls() -> None:
    """Regression for es-3ls: multi-view 3D consensus promotes >=2-view consistent sub-threshold detections while never promoting single-view noise."""
    from tests._scene_helpers import render_box_scene_rgbd
    from evidencescene.perception import ConceptDetection, MultiConceptSegmentationResult, fuse_multiview_concept_mask_hints

    boxes = [
        {"id": "carafe", "bounds": (0.48, 0.58, 0.14, 0.24, 0.0, 0.16), "rgb": (110, 80, 60)},
        {"id": "decoy", "bounds": (0.48, 0.56, -0.14, -0.06, 0.0, 0.10), "rgb": (90, 120, 150)},
    ]
    f0, m0 = render_box_scene_rgbd(camera_id="cam_a", cam_pos=(0.0, 0.04, 0.45), target=(0.52, 0.04, 0.08), boxes=boxes, width=220, height=180, fx=200.0, fy=200.0, observation_ns=1_000_000)
    f1, m1 = render_box_scene_rgbd(camera_id="cam_b", cam_pos=(0.52, -0.45, 0.45), target=(0.52, 0.04, 0.08), boxes=boxes, width=220, height=180, fx=200.0, fy=200.0, observation_ns=1_000_000)

    def _bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
        ys, xs = np.nonzero(mask)
        return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    # Case 1: Both calibrated views detect `carafe` below 0.35 (0.28 + 0.20 -> noisy-OR = 0.424 >= 0.35) at the same 3D volume,
    # while `phantom` only appears in cam_a at 0.29 (single-view noise) -> MUST promote carafe, MUST NOT promote phantom.
    seg_a = MultiConceptSegmentationResult(
        prompts=("glass coffee carafe", "phantom"),
        image_width=200, image_height=160,
        detections=(), suppressed_detections=(), latency_ms=1.0, model_id="mock",
        subthreshold_detections=(
            ConceptDetection(label="glass coffee carafe", score=0.28, bbox_xyxy=_bbox(m0["carafe"]), mask_bool_hw=m0["carafe"]),
            ConceptDetection(label="phantom", score=0.29, bbox_xyxy=_bbox(m0["decoy"]), mask_bool_hw=m0["decoy"]),
        ),
    )
    seg_b = MultiConceptSegmentationResult(
        prompts=("glass coffee carafe", "phantom"),
        image_width=200, image_height=160,
        detections=(), suppressed_detections=(), latency_ms=1.0, model_id="mock",
        subthreshold_detections=(
            ConceptDetection(label="glass coffee carafe", score=0.20, bbox_xyxy=_bbox(m1["carafe"]), mask_bool_hw=m1["carafe"]),
        ),
    )
    hints = fuse_multiview_concept_mask_hints([f0, f1], {"cam_a": seg_a, "cam_b": seg_b})
    carafe_hints = [h for h in hints if h.entity_id_hint == "glass coffee carafe"]
    phantom_hints = [h for h in hints if h.entity_id_hint == "phantom"]
    assert len(carafe_hints) == 2 and {h.camera_id for h in carafe_hints} == {"cam_a", "cam_b"}
    assert all(h.source_id == "sam3_multiview_consensus" and h.confidence >= 0.42 for h in carafe_hints)
    assert len(phantom_hints) == 0

    # Case 2: Spatially disjoint 3D detections with the same label (> 0.09m apart) MUST NOT be fused/promoted
    seg_disjoint_a = MultiConceptSegmentationResult(
        prompts=("mismatch",), image_width=200, image_height=160, detections=(), suppressed_detections=(), latency_ms=1.0, model_id="mock",
        subthreshold_detections=(ConceptDetection(label="mismatch", score=0.28, bbox_xyxy=_bbox(m0["carafe"]), mask_bool_hw=m0["carafe"]),),
    )
    seg_disjoint_b = MultiConceptSegmentationResult(
        prompts=("mismatch",), image_width=200, image_height=160, detections=(), suppressed_detections=(), latency_ms=1.0, model_id="mock",
        subthreshold_detections=(ConceptDetection(label="mismatch", score=0.28, bbox_xyxy=_bbox(m1["decoy"]), mask_bool_hw=m1["decoy"]),),
    )
    assert fuse_multiview_concept_mask_hints([f0, f1], {"cam_a": seg_disjoint_a, "cam_b": seg_disjoint_b}) == []




def test_static_cross_view_crop_uses_peer_rgb_and_symmetric_depth_evidence():
    from dataclasses import replace
    from types import SimpleNamespace
    from evidencescene.perception.sam3_segmenter import _reobserve_single_view_labels
    from evidencescene.volumetric import EntityMaskHint2D

    rgb = np.zeros((144,144,3), np.uint8)
    rgb[62:82,66:80,0] = 255
    base = CalibratedRGBDFrame("a", rgb_u8=rgb, depth_m=np.full((144,144), .5, np.float32),
        intrinsics_3x3=np.array([[100.,0.,72.],[0.,100.,72.],[0.,0.,1.]]), world_from_camera_4x4=np.eye(4),
        observation_ns=42, sensor_clock_id="capture")
    pose = np.eye(4)
    pose[0,3] = .03
    peer = replace(base, camera_id="b", world_from_camera_4x4=pose, rgb_u8=np.roll(rgb,-6,axis=1))
    hint = EntityMaskHint2D("a", mask_bool_hw=rgb[...,0]>0, concept_label="part", entity_id_hint="part",
                            observed_instance_mask=True)
    def detect(crop, label, threshold):
        assert label == "part" and threshold == .35
        return SimpleNamespace(detections=[SimpleNamespace(mask_bool_hw=crop[...,0]>0, score=.8)])

    def observe(frame, detector=detect):
        return _reobserve_single_view_labels({"a":base,"b":frame}, [hint], detector, .35)
    recovered = observe(peer)
    assert len(recovered) == 1 and np.array_equal(recovered[0].mask_bool_hw, peer.rgb_u8[...,0]>0)
    assert recovered[0].mask_derivation == "projected_text_crop" and not recovered[0].observed_instance_mask
    assert not observe(replace(peer, rgb_u8=np.roll(peer.rgb_u8,30,axis=1)))
    assert not observe(replace(peer, observation_ns=43))
    assert not observe(replace(peer, depth_m=peer.depth_m-.02))
    assert not observe(replace(peer, rgb_u8=np.full_like(rgb,255)))  # Surrounding surface swallowed by mask.


def test_nested_same_label_needs_two_distinct_peer_detections_of_shared_surface():
    from dataclasses import replace
    from types import SimpleNamespace
    from evidencescene.perception.sam3_segmenter import (
        ConceptDetection, MultiConceptSegmentationResult, fuse_multiview_concept_mask_hints,
    )

    core = np.zeros((160, 160), bool)
    core[67:80, 68:82] = True
    outer = core.copy()
    outer[67:80, 82:90] = True
    scene = CalibratedRGBDFrame("anchor", rgb_u8=np.zeros((160, 160, 3), np.uint8),
        depth_m=np.full((160, 160), .5, np.float32), intrinsics_3x3=np.array([[100.,0,80],[0,100.,80],[0,0,1.]]),
        world_from_camera_4x4=np.eye(4), observation_ns=100, sensor_clock_id="rig")
    def peer(name, dx, observed):
        rgb = scene.rgb_u8.copy()
        rgb[..., 0] = np.roll(observed, -dx, axis=1)
        pose = np.eye(4)
        pose[0, 3] = dx / 200.
        return replace(scene, camera_id=name, rgb_u8=rgb, world_from_camera_4x4=pose)

    def fuse(small=core, large=outer, small_label='object', views=None, anchor=scene):
        views = views if views is not None else [peer("left", -8, large), peer("right", 8, large)]
        detections = tuple(ConceptDetection(lbl, .80, (60,60,95,95), mask)
                           for lbl,mask in [('object',large),(small_label,small)])
        result = MultiConceptSegmentationResult(('object',), 160, 160, detections, (), .1, 'fixture')
        results = {v.camera_id:replace(result,detections=()) for v in views}
        results['anchor'] = result
        def detect(rgb, label, threshold):
            return SimpleNamespace(detections=[SimpleNamespace(mask_bool_hw=rgb[...,0]>0, score=.9)])
        hints = fuse_multiview_concept_mask_hints([anchor,*views], results, segment_text=detect)
        return [h for h in hints if h.camera_id=='anchor']

    accepted = fuse()
    assert len(accepted) == 1 and np.array_equal(accepted[0].mask_bool_hw, core)
    assert len(fuse(small_label='component')) == 2
    assert len(fuse(small=np.roll(core, 19, axis=1))) == 2
    assert len(fuse(views=[peer('left', -8, core),peer('right',8,core)])) == 2
    assert len(fuse(views=[peer('left', -8, outer),peer('duplicate',-8,outer)])) == 2
    conflicting = replace(peer('right', 8, outer), depth_m=scene.depth_m-.02)
    assert len(fuse(views=[peer('left', -8, outer), conflicting])) == 2
    disconnected = core | np.roll(core, 27, axis=1)
    assert len(fuse(large=disconnected)) == 2

    def depth_seam(frame, shift):
        depth = frame.depth_m.copy()
        depth[np.roll(outer & ~core, -shift, axis=1)] += .025
        return replace(frame, depth_m=depth)
    layered = [depth_seam(peer("left", -8, outer), -8), depth_seam(peer("right", 8, outer), 8)]
    assert len(fuse(views=layered, anchor=depth_seam(scene, 0))) == 2


def test_part_observer_requires_calibrated_parent_body_support_in_distinct_views():
    from dataclasses import replace
    from types import SimpleNamespace
    from evidencescene.perception.part_observations import ObservedPartResolver
    from evidencescene.perception.sam3_segmenter import ConceptDetection
    from evidencescene.spatial_relations.camera import CalibratedCameraObservation
    from evidencescene.spatial_state import SceneCursor

    parent = np.zeros((144, 144), bool)
    parent[51:88, 52:79] = True
    child = np.zeros_like(parent)
    child[66:74, 76:96] = True

    def resolver_result(mode):
        class Detector:
            def segment_text(self, rgb, label, threshold=0.35):
                footprint = (
                    rgb[..., 0] > 0 if label == "vessel handle" else rgb[..., 1] > 0
                )
                if not footprint.any():
                    return SimpleNamespace(detections=[])
                return SimpleNamespace(
                    detections=[ConceptDetection(label, 0.9, (0, 0, 1, 1), footprint)]
                )

        views = {}
        for cid, shift in (("A", 0), ("B", 6)):
            T = np.eye(4)
            T[0, 3] = shift / 200.0
            observed_parent = parent if mode == "unrelated" else parent | child
            rgb = np.zeros((144, 144, 3), np.uint8)
            rgb[..., 0] = np.roll(child, -shift, axis=1)
            rgb[..., 1] = np.roll(observed_parent, -shift, axis=1)
            frame = CalibratedRGBDFrame(
                cid,
                rgb_u8=rgb,
                depth_m=np.full(parent.shape, 0.5, np.float32),
                intrinsics_3x3=np.array(
                    [[100.0, 0, 72.0], [0, 100.0, 72.0], [0, 0, 1.0]]
                ),
                world_from_camera_4x4=T,
                observation_ns=101 if mode == "stale" and cid == "B" else 100,
                sensor_clock_id="rig",
            )
            view = CalibratedCameraObservation.from_calibrated_frame(frame)
            views[cid] = replace(
                view, observed_entity_masks={"parent": np.roll(parent, -shift, axis=1)}
            )
        states = {"parent": SimpleNamespace(concept_label="vessel")}
        if mode == "duplicate":
            states["another"] = SimpleNamespace(concept_label="vessel")
        rec = SimpleNamespace(
            views=views,
            snapshot=SimpleNamespace(entity_states_3d=states),
            cursor=SceneCursor("parts", 1, 4),
        )
        shared = {}
        masks, evidence = ObservedPartResolver(Detector()).resolve(rec, "parent", "handle", parent_surface_masks=shared)
        assert set(shared) == set(masks)
        for camera_id, pixels in shared.items():
            assert pixels.any() and not np.any(pixels & ~masks[camera_id])
        return masks, evidence

    masks, evidence = resolver_result("attached")
    assert set(masks) == {"A", "B"}, evidence
    assert (
        evidence["part_parent_id"] == "parent"
        and evidence["part_observation_cursor"]["revision"] == 4
    )
    for control in ("unrelated", "duplicate", "stale"):
        assert not resolver_result(control)[0], control


def test_concept_segmentation_results_are_memoized_by_request_content(monkeypatch):
    """Re-summarizing an unchanged observation must not re-run concept segmentation."""
    from evidencescene.perception import sam3_segmenter as mod
    from evidencescene.perception.segmentation_cache import (
        clear_concept_segmentation_cache,
        concept_segmentation_cache_stats,
    )

    clear_concept_segmentation_cache()
    baseline = concept_segmentation_cache_stats()
    seg = mod.SAM3ConceptSegmenter(model_id="test-model", device="cpu")
    calls: list[tuple[tuple[str, ...], dict]] = []

    def fake(self, image_rgb, prompts, **kwargs):
        calls.append((tuple(prompts), kwargs))
        mask = np.ones(image_rgb.shape[:2], dtype=bool)
        return mod.MultiConceptSegmentationResult(
            prompts=tuple(prompts), image_width=image_rgb.shape[1], image_height=image_rgb.shape[0],
            detections=(mod.ConceptDetection(label="mug", score=0.9, bbox_xyxy=(0, 0, 4, 4), mask_bool_hw=mask),),
            suppressed_detections=(), latency_ms=1.0, model_id="test-model",
        )

    monkeypatch.setattr(mod.SAM3ConceptSegmenter, "_segment_concepts_uncached", fake)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    first = seg.segment_concepts(image, ["mug"])
    second = seg.segment_concepts(image, ["mug"])
    assert len(calls) == 1
    assert second.detections[0].score == first.detections[0].score
    assert concept_segmentation_cache_stats()["hits"] - baseline["hits"] == 1

    # A caller editing its own copy cannot corrupt what the cache returns later.
    first.detections[0].mask_bool_hw[:] = False
    assert seg.segment_concepts(image, ["mug"]).detections[0].mask_bool_hw.all()

    # Any difference in prompt, threshold or image content is a miss.
    seg.segment_concepts(image, ["bottle"])
    seg.segment_concepts(image, ["mug"], threshold=0.5)
    seg.segment_concepts(np.full((8, 8, 3), 7, dtype=np.uint8), ["mug"])
    assert len(calls) == 4
    assert concept_segmentation_cache_stats()["misses"] - baseline["misses"] == 4
    clear_concept_segmentation_cache()
    assert concept_segmentation_cache_stats()["entries"] == 0
