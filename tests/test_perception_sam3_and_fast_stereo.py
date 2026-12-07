"""Unit, contract, and optional live-GPU integration tests for `evidencescene.perception`.

Core unit tests run in the default zero-neural-dependency `.venv` (pure NumPy/SciPy mocks).
Live GPU tests automatically run when optional runtimes (`onnxruntime` CUDA / `transformers>=5`
SAM 3) and locally cached Hugging Face weights are available, and skip cleanly otherwise.
"""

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


# ---------------------------------------------------------------------------
# 1. Pure-NumPy unit & contract tests (zero ML runtime dependencies)
# ---------------------------------------------------------------------------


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
        cur = sc.writer.ingest_frames([frame], plane_hint=PlaneHint.horizontal(0.0), enable_entity_graph=True)
        assert cur["cursor"]["revision"] >= 1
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


# ---------------------------------------------------------------------------
# 2. Optional live-GPU integration tests (auto-skip when runtimes/weights absent)
# ---------------------------------------------------------------------------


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
