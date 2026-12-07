"""Optional Hugging Face Transformers SAM 3 adapters for EvidenceScene.

Provides two cleanly decoupled, lazy-loaded perception adapters built on Meta's
``facebook/sam3`` weights via ``transformers >= 5.0``:
  1. ``SAM3ConceptSegmenter`` (``Sam3Model`` + ``Sam3Processor``):
     Single-pass Promptable Concept Segmentation (PCS) from open-vocabulary text
     (and optional box prompts) directly into crisp instance masks + boxes + scores,
     eliminating the brittle two-stage Grounding-DINO/Florence -> SAM 2 cascade.
  2. ``SAM3VideoMaskTracker`` (``Sam3TrackerVideoModel`` + ``Sam3TrackerVideoProcessor``):
     Online frame-by-frame streaming video mask tracker with **strict O(1) bounded
     forward memory** (``bounded_forward_memory = True``), explicit monotonic
     ``frame_idx`` progression (avoiding ``transformers`` length-based index aliasing
     after pruning), and drop-in duck-type compatibility with ``SAM2ObservationSession``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any, Sequence

import numpy as np

from evidencescene.spatial_state import ImageCandidate, SemanticObservation

DEFAULT_SAM3_REPO_ID = "facebook/sam3"


@dataclass(frozen=True)
class ConceptDetection:
    """One segmented instance proposed by SAM 3 for an open-vocabulary concept prompt."""

    label: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]
    mask_bool_hw: np.ndarray


@dataclass(frozen=True)
class ConceptSegmentationResult:
    """All segmented instances returned for one RGB frame and concept prompt."""

    prompt: str
    image_width: int
    image_height: int
    detections: tuple[ConceptDetection, ...]
    latency_ms: float
    model_id: str

    @property
    def best_detection(self) -> ConceptDetection | None:
        return self.detections[0] if self.detections else None

    def combined_mask(self) -> np.ndarray:
        """Union boolean mask `(H, W)` across all returned instances."""
        out = np.zeros((self.image_height, self.image_width), dtype=np.bool_)
        for det in self.detections:
            out |= np.asarray(det.mask_bool_hw, dtype=np.bool_)
        return out

    def to_entity_mask_by_camera(self, camera_id: str, *, best_only: bool = True) -> dict[str, np.ndarray]:
        """Format as `entity_mask_by_camera` ready for `SceneClient.queries.entity_affordances`."""
        if not self.detections:
            return {}
        mask = self.detections[0].mask_bool_hw if best_only else self.combined_mask()
        return {str(camera_id): np.ascontiguousarray(mask, dtype=np.bool_)}

    def to_semantic_observation(
        self,
        *,
        source_id: str,
        image_bytes_sha256: str,
        sensor_clock: str | None = None,
        observation_ns: int | None = None,
        model_revision: str = "main",
        inference_precision: str = "cuda_bfloat16",
    ) -> SemanticObservation:
        """Convert into an EvidenceScene `SemanticObservation` compatible with `SceneStore`."""
        candidates = tuple(
            ImageCandidate(
                label=det.label,
                bbox_xyxy=det.bbox_xyxy,
                query_phrase=self.prompt,
            )
            for det in self.detections
        )
        return SemanticObservation(
            source_id=str(source_id),
            observation_id=str(image_bytes_sha256),
            model_id=self.model_id,
            model_revision=str(model_revision),
            image_width=int(self.image_width),
            image_height=int(self.image_height),
            candidates=candidates,
            sensor_clock_id=sensor_clock,
            observation_ns=observation_ns,
            inference_precision=inference_precision,
        )


@dataclass(frozen=True)
class SAM3TrackedMask:
    """Single-frame tracked mask matching `SAM2ObservationSession`'s duck-typed `.mask` contract."""

    mask: np.ndarray  # bool (H, W)
    frame_idx: int
    latency_ms: float


def prune_sam3_tracker_session(
    session: Any,
    current_frame_idx: int,
    *,
    keep_non_cond_frames: int = 16,
) -> int:
    """Prune old cached frames & non-conditioning memory entries for strict O(1) VRAM.

    Note: callers MUST always pass an explicit monotonic ``frame_idx`` into
    ``Sam3TrackerVideoModel.forward(inference_session=session, frame_idx=idx, frame=...)``
    because pruning ``session.processed_frames`` shrinks ``len(session.processed_frames)``.
    Returns the number of pruned dictionary entries.
    """
    pruned = 0
    processed = getattr(session, "processed_frames", None)
    if isinstance(processed, dict):
        for k in list(processed.keys()):
            if int(k) < int(current_frame_idx):
                del processed[k]
                pruned += 1

    cutoff = int(current_frame_idx) - max(1, int(keep_non_cond_frames))
    output_per_obj = getattr(session, "output_dict_per_obj", None)
    if isinstance(output_per_obj, dict):
        for obj_out in output_per_obj.values():
            if not isinstance(obj_out, dict):
                continue
            non_cond = obj_out.get("non_cond_frame_outputs")
            if isinstance(non_cond, dict):
                for k in list(non_cond.keys()):
                    if int(k) < cutoff:
                        del non_cond[k]
                        pruned += 1

    tracked_per_obj = getattr(session, "frames_tracked_per_obj", None)
    if isinstance(tracked_per_obj, dict):
        for tracked in tracked_per_obj.values():
            if isinstance(tracked, dict):
                for k in list(tracked.keys()):
                    if int(k) < cutoff:
                        del tracked[k]
                        pruned += 1
    return pruned


class SAM3ConceptSegmenter:
    """Single-frame open-vocabulary Promptable Concept Segmentation backed by `facebook/sam3`."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_SAM3_REPO_ID,
        device: str = "auto",
        dtype: str = "auto",
        local_files_only: bool = False,
        _model: Any | None = None,
        _processor: Any | None = None,
    ) -> None:
        self.model_id = str(model_id)
        self.device_pref = str(device)
        self.dtype_pref = str(dtype)
        self.local_files_only = bool(local_files_only)
        self._model = _model
        self._processor = _processor
        self._device = "mock" if _model is not None else "unloaded"
        self._torch_dtype: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor
        except ImportError as exc:
            raise ImportError(
                "SAM3ConceptSegmenter requires `torch` and `transformers >= 5.0` with Sam3Model support. "
                "Install optional extra `evidencescene[sam3]`."
            ) from exc

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if self.device_pref == "auto" else self.device_pref
        if self.dtype_pref == "auto":
            dt = torch.bfloat16 if dev.startswith("cuda") else torch.float32
        else:
            dt = getattr(torch, self.dtype_pref)
        self._device = dev
        self._torch_dtype = dt
        self._model = (
            Sam3Model.from_pretrained(self.model_id, dtype=dt, local_files_only=self.local_files_only)
            .to(dev)
            .eval()
        )
        self._processor = Sam3Processor.from_pretrained(self.model_id, local_files_only=self.local_files_only)
        return self._model, self._processor

    @property
    def device(self) -> str:
        return self._device

    def segment_text(
        self,
        image_rgb: np.ndarray | Any,
        text_prompt: str,
        *,
        threshold: float = 0.35,
        mask_threshold: float = 0.5,
        input_boxes: Sequence[Sequence[float]] | None = None,
        input_boxes_labels: Sequence[int] | None = None,
    ) -> ConceptSegmentationResult:
        """Segment all instances matching `text_prompt` in one forward pass, sorted by descending score."""
        if not str(text_prompt).strip():
            raise ValueError("text_prompt must be non-empty")
        from PIL import Image

        if isinstance(image_rgb, np.ndarray):
            if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
                raise ValueError(f"Expected uint8 (H, W, 3) RGB image, got {image_rgb.shape} {image_rgb.dtype}")
            pil_img = Image.fromarray(image_rgb, mode="RGB")
        else:
            pil_img = image_rgb.convert("RGB")
        width, height = pil_img.size

        model, processor = self._ensure_loaded()
        proc_kwargs: dict[str, Any] = {"images": pil_img, "text": str(text_prompt), "return_tensors": "pt"}
        if input_boxes is not None:
            proc_kwargs["input_boxes"] = [list(map(list, input_boxes))]
            if input_boxes_labels is not None:
                proc_kwargs["input_boxes_labels"] = [list(map(int, input_boxes_labels))]

        t0 = time.perf_counter()
        if self._device == "mock":
            inputs = processor(**proc_kwargs)
            outputs = model(**inputs)
            target_sizes = inputs.get("original_sizes", [[height, width]])
            if hasattr(target_sizes, "tolist"):
                target_sizes = target_sizes.tolist()
            post = processor.post_process_instance_segmentation(
                outputs,
                threshold=float(threshold),
                mask_threshold=float(mask_threshold),
                target_sizes=target_sizes,
            )[0]
        else:
            import torch

            inputs = processor(**proc_kwargs).to(self._device)
            if self._device.startswith("cuda"):
                torch.cuda.synchronize()
            with torch.inference_mode(), torch.autocast(
                device_type="cuda" if self._device.startswith("cuda") else "cpu",
                dtype=self._torch_dtype,
                enabled=self._device.startswith("cuda") and self._torch_dtype in (torch.bfloat16, torch.float16),
            ):
                outputs = model(**inputs)
            if self._device.startswith("cuda"):
                torch.cuda.synchronize()
            target_sizes = inputs.get("original_sizes").tolist()
            post = processor.post_process_instance_segmentation(
                outputs,
                threshold=float(threshold),
                mask_threshold=float(mask_threshold),
                target_sizes=target_sizes,
            )[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_masks = post["masks"]
        raw_boxes = post["boxes"]
        raw_scores = post["scores"]
        n = len(raw_scores)
        detections: list[ConceptDetection] = []
        if n > 0:
            masks_np = raw_masks.bool().cpu().numpy() if hasattr(raw_masks, "cpu") else np.asarray(raw_masks, dtype=bool)
            boxes_np = raw_boxes.float().cpu().numpy() if hasattr(raw_boxes, "cpu") else np.asarray(raw_boxes, dtype=np.float32)
            scores_np = raw_scores.float().cpu().numpy() if hasattr(raw_scores, "cpu") else np.asarray(raw_scores, dtype=np.float32)
            order = np.argsort(scores_np)[::-1]
            for idx in order:
                b = boxes_np[int(idx)]
                m = np.ascontiguousarray(masks_np[int(idx)], dtype=np.bool_)
                if m.shape != (height, width):
                    raise ValueError(f"Post-processed SAM3 mask shape {m.shape} mismatches image {(height, width)}")
                detections.append(
                    ConceptDetection(
                        label=str(text_prompt),
                        score=float(scores_np[int(idx)]),
                        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        mask_bool_hw=m,
                    )
                )

        return ConceptSegmentationResult(
            prompt=str(text_prompt),
            image_width=int(width),
            image_height=int(height),
            detections=tuple(detections),
            latency_ms=round(latency_ms, 3),
            model_id=self.model_id,
        )


class SAM3VideoMaskTracker:
    """Online O(1)-VRAM streaming mask tracker backed by `Sam3TrackerVideoModel`.

    Implements the duck-typed tracker contract consumed by ``SAM2ObservationSession``:
      - ``bounded_forward_memory = True``
      - ``track(image=..., anchor_mask=...) -> SAM3TrackedMask | None``
      - ``discard_last_forward_frame()``
      - ``close()``
    """

    bounded_forward_memory: bool = True

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_SAM3_REPO_ID,
        device: str = "auto",
        dtype: str = "auto",
        local_files_only: bool = False,
        keep_non_cond_frames: int = 16,
        max_vision_features_cache_size: int = 2,
        obj_id: int = 1,
        _model: Any | None = None,
        _processor: Any | None = None,
    ) -> None:
        self.model_id = str(model_id)
        self.device_pref = str(device)
        self.dtype_pref = str(dtype)
        self.local_files_only = bool(local_files_only)
        self.keep_non_cond_frames = max(2, int(keep_non_cond_frames))
        self.max_vision_features_cache_size = max(1, int(max_vision_features_cache_size))
        self.obj_id = int(obj_id)
        self._model = _model
        self._processor = _processor
        self._device = "mock" if _model is not None else "unloaded"
        self._torch_dtype: Any = None
        self._session: Any = None
        self._next_frame_idx = 0
        self._last_frame_idx: int | None = None
        self._last_empty_reason: str | None = None
        self._closed = False

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        try:
            import torch
            from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
        except ImportError as exc:
            raise ImportError(
                "SAM3VideoMaskTracker requires `torch` and `transformers >= 5.0` with Sam3TrackerVideoModel. "
                "Install optional extra `evidencescene[sam3]`."
            ) from exc

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if self.device_pref == "auto" else self.device_pref
        if self.dtype_pref == "auto":
            dt = torch.bfloat16 if dev.startswith("cuda") else torch.float32
        else:
            dt = getattr(torch, self.dtype_pref)
        self._device = dev
        self._torch_dtype = dt
        self._model = (
            Sam3TrackerVideoModel.from_pretrained(self.model_id, dtype=dt, local_files_only=self.local_files_only)
            .to(dev)
            .eval()
        )
        self._processor = Sam3TrackerVideoProcessor.from_pretrained(
            self.model_id, local_files_only=self.local_files_only
        )
        return self._model, self._processor

    def reset(self) -> None:
        """Reset streaming video session state so a fresh anchor can initialize tracking."""
        self._session = None
        self._next_frame_idx = 0
        self._last_frame_idx = None
        self._last_empty_reason = None

    def close(self) -> None:
        self.reset()
        self._closed = True

    def discard_last_forward_frame(self) -> None:
        """Drop the most recent non-conditioning forward frame from temporal memory (e.g. far-depth contamination)."""
        if self._session is None or self._last_frame_idx is None or self._last_frame_idx == 0:
            return
        idx = int(self._last_frame_idx)
        for obj_out in getattr(self._session, "output_dict_per_obj", {}).values():
            if isinstance(obj_out, dict):
                nc = obj_out.get("non_cond_frame_outputs")
                if isinstance(nc, dict):
                    nc.pop(idx, None)
        for ft in getattr(self._session, "frames_tracked_per_obj", {}).values():
            if isinstance(ft, dict):
                ft.pop(idx, None)

    def track(
        self,
        *,
        image: np.ndarray,
        anchor_mask: np.ndarray | None = None,
    ) -> SAM3TrackedMask | None:
        """Advance online video tracking by one RGB frame with O(1) bounded memory."""
        if self._closed:
            raise RuntimeError("SAM3VideoMaskTracker is closed")
        img_arr = np.asarray(image)
        if img_arr.ndim != 3 or img_arr.shape[2] != 3 or img_arr.dtype != np.uint8:
            raise ValueError(f"Expected uint8 (H, W, 3) RGB frame, got {img_arr.shape} {img_arr.dtype}")
        h, w = int(img_arr.shape[0]), int(img_arr.shape[1])

        model, processor = self._ensure_loaded()
        self._last_empty_reason = None

        if anchor_mask is not None:
            m_init = np.asarray(anchor_mask, dtype=np.bool_)
            if m_init.shape != (h, w) or not np.any(m_init):
                raise ValueError("anchor_mask must be a non-empty boolean mask matching image shape")
            self.reset()
            if self._device == "mock":
                self._session = processor.init_video_session(
                    inference_device="cpu",
                    max_vision_features_cache_size=self.max_vision_features_cache_size,
                )
            else:
                self._session = processor.init_video_session(
                    inference_device=self._device,
                    dtype=self._torch_dtype,
                    max_vision_features_cache_size=self.max_vision_features_cache_size,
                )
        elif self._session is None:
            raise RuntimeError("SAM3VideoMaskTracker must be initialized with a non-empty anchor_mask first")

        frame_idx = self._next_frame_idx
        self._next_frame_idx += 1

        from PIL import Image

        pil_img = Image.fromarray(img_arr, mode="RGB")
        t0 = time.perf_counter()
        if self._device == "mock":
            inputs = processor(images=pil_img, return_tensors="pt")
            frame_t = inputs.pixel_values[0]
            if anchor_mask is not None:
                processor.add_inputs_to_inference_session(
                    inference_session=self._session,
                    frame_idx=frame_idx,
                    obj_ids=self.obj_id,
                    input_masks=np.asarray(anchor_mask, dtype=np.float32),
                    original_size=inputs.original_sizes[0],
                )
            out = model(inference_session=self._session, frame_idx=frame_idx, frame=frame_t)
            post = processor.post_process_masks([out.pred_masks], original_sizes=inputs.original_sizes, binarize=True)[0]
            pred_mask = np.ascontiguousarray(post[0, 0], dtype=np.bool_)
        else:
            import torch

            inputs = processor(images=pil_img, device=self._device, return_tensors="pt")
            frame_t = inputs.pixel_values[0]
            if anchor_mask is not None:
                processor.add_inputs_to_inference_session(
                    inference_session=self._session,
                    frame_idx=frame_idx,
                    obj_ids=self.obj_id,
                    input_masks=np.asarray(anchor_mask, dtype=np.float32),
                    original_size=inputs.original_sizes[0],
                )
            if self._device.startswith("cuda"):
                torch.cuda.synchronize()
            with torch.inference_mode(), torch.autocast(
                device_type="cuda" if self._device.startswith("cuda") else "cpu",
                dtype=self._torch_dtype,
                enabled=self._device.startswith("cuda") and self._torch_dtype in (torch.bfloat16, torch.float16),
            ):
                out = model(inference_session=self._session, frame_idx=frame_idx, frame=frame_t)
            if self._device.startswith("cuda"):
                torch.cuda.synchronize()
            post = processor.post_process_masks(
                [out.pred_masks], original_sizes=inputs.original_sizes, binarize=True
            )[0]
            pred_mask = np.ascontiguousarray(post[0, 0].bool().cpu().numpy(), dtype=np.bool_)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        prune_sam3_tracker_session(
            self._session,
            frame_idx,
            keep_non_cond_frames=self.keep_non_cond_frames,
        )
        self._last_frame_idx = frame_idx

        if not np.any(pred_mask):
            self._last_empty_reason = "sam3_mask_empty"
            return None
        return SAM3TrackedMask(mask=pred_mask, frame_idx=frame_idx, latency_ms=round(latency_ms, 3))
