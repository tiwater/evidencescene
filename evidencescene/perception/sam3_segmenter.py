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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import time
from typing import Any

import numpy as np
from scipy import ndimage

from evidencescene.perception.segmentation_cache import (
    segmentation_cache_key,
    segmentation_cache_lookup,
    segmentation_cache_store,
)
from evidencescene.spatial_state import ImageCandidate, SemanticObservation

DEFAULT_SAM3_REPO_ID = "facebook/sam3"


@dataclass(frozen=True)
class ExternalBoxProposal:
    """Optional external 2D box proposal (e.g. Grounding DINO) fused into SAM 3 concept segmentation."""

    label: str
    bbox_xyxy: tuple[float, float, float, float]
    score: float = 0.5
    source: str = "external"


@dataclass(frozen=True)
class ConceptDetection:
    """One segmented instance proposed by SAM 3 for an open-vocabulary concept prompt."""

    label: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]
    mask_bool_hw: np.ndarray
    source: str = "sam3_text"
    competing_labels: tuple[tuple[str, float], ...] = ()
    contained_labels: tuple[str, ...] = ()
    contained_in_labels: tuple[str, ...] = ()
    suppressed_part_count: int = 0


@dataclass(frozen=True)
class MultiConceptSegmentationResult:
    """Cross-concept resolved detections across multiple prompts and optional external box proposals."""

    prompts: tuple[str, ...]
    image_width: int
    image_height: int
    detections: tuple[ConceptDetection, ...]
    suppressed_detections: tuple[ConceptDetection, ...]
    latency_ms: float
    model_id: str
    subthreshold_detections: tuple[ConceptDetection, ...] = ()

    def detections_for_label(self, label: str) -> tuple[ConceptDetection, ...]:
        key = str(label).strip().casefold()
        return tuple(d for d in self.detections if d.label.strip().casefold() == key)

    def to_mask_hints(
        self,
        camera_id: str,
        *,
        source_id: str = "sam3",
        include_label_as_entity_hint: bool = True,
    ) -> list[Any]:
        """Convert resolved detections into `EntityMaskHint2D` instances ready for `ingest_frames`."""
        from evidencescene.volumetric.graph_types import EntityMaskHint2D

        label_counts: dict[str, int] = {}
        hints: list[Any] = []
        for idx, det in enumerate(self.detections):
            base_lbl = det.label.strip()
            count = label_counts.get(base_lbl, 0)
            label_counts[base_lbl] = count + 1
            eid = (f"{base_lbl}_{count}" if count > 0 else base_lbl) if include_label_as_entity_hint else None
            hints.append(
                EntityMaskHint2D(
                    camera_id=str(camera_id),
                    mask_bool_hw=np.ascontiguousarray(det.mask_bool_hw, dtype=np.bool_),
                    bbox_xyxy=det.bbox_xyxy,
                    entity_id_hint=eid,
                    concept_label=base_lbl or None,
                    observed_instance_mask=det.source == "sam3_text",
                    mask_derivation={"sam3_hybrid_promoted": "reconciled_instances", "sam3_box_prompt": "spatial_prompt"}.get(det.source),
                    hint_id=f"{det.source}:{base_lbl}:{idx}",
                    source_id=str(source_id),
                    confidence=float(det.score),
                )
            )
        return hints


def _box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx0, by0, bx1, by1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return float(inter / max(1e-9, area_a + area_b - inter))


def _coerce_external_proposals(
    proposals: Sequence[ExternalBoxProposal | Mapping[str, Any]] | None,
) -> list[ExternalBoxProposal]:
    out: list[ExternalBoxProposal] = []
    if not proposals:
        return out
    for raw in proposals:
        if isinstance(raw, ExternalBoxProposal):
            out.append(raw)
        elif isinstance(raw, Mapping):
            box = raw.get("bbox_xyxy")
            if box is None or len(box) != 4:
                continue
            out.append(
                ExternalBoxProposal(
                    label=str(raw.get("label", "")).strip(),
                    bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    score=float(raw.get("score", 0.5)),
                    source=str(raw.get("source", "external")),
                )
            )
    return out


def _annotate_geometric_overlaps(
    candidates: Sequence[ConceptDetection],
    *,
    containment_threshold: float = 0.72,
    overlap_iou_threshold: float = 0.50,
) -> tuple[ConceptDetection, ...]:
    """Attach pure 2D geometric containment & overlap metadata without dropping or promoting any mask."""
    if not candidates:
        return ()
    n = len(candidates)
    masks = [np.asarray(c.mask_bool_hw, dtype=np.bool_) for c in candidates]
    areas = [int(np.count_nonzero(m)) for m in masks]
    competing: dict[int, list[tuple[str, float]]] = {i: list(c.competing_labels) for i, c in enumerate(candidates)}
    contained: dict[int, list[str]] = {i: list(c.contained_labels) for i, c in enumerate(candidates)}
    contained_in: dict[int, list[str]] = {i: list(c.contained_in_labels) for i, c in enumerate(candidates)}

    for i in range(n):
        if areas[i] <= 0:
            continue
        mi = masks[i]
        ai = areas[i]
        for j in range(i + 1, n):
            if areas[j] <= 0:
                continue
            inter = int(np.count_nonzero(mi & masks[j]))
            if inter <= 0:
                continue
            aj = areas[j]
            iou = inter / float(max(1, ai + aj - inter))
            if aj < int(0.88 * ai) and (inter / float(aj)) >= float(containment_threshold):
                contained[i].append(candidates[j].label)
                contained_in[j].append(candidates[i].label)
            elif ai < int(0.88 * aj) and (inter / float(ai)) >= float(containment_threshold):
                contained[j].append(candidates[i].label)
                contained_in[i].append(candidates[j].label)
            elif iou >= float(overlap_iou_threshold):
                competing[i].append((candidates[j].label, float(candidates[j].score)))
                competing[j].append((candidates[i].label, float(candidates[i].score)))

    order = sorted(range(n), key=lambda k: (candidates[k].score, areas[k]), reverse=True)
    return tuple(
        replace(
            candidates[i],
            competing_labels=tuple(competing[i]),
            contained_labels=tuple(dict.fromkeys(contained[i])),
            contained_in_labels=tuple(dict.fromkeys(contained_in[i])),
        )
        for i in order
        if areas[i] > 0
    )


def suppress_cross_concept_splits(
    candidates: Sequence[ConceptDetection],
    *,
    primary_threshold: float = 0.35,
    min_whole_score: float = 0.18,
    containment_threshold: float = 0.72,
    whole_tile_coverage_min: float = 0.65,
    single_subsumption_area_ratio_min: float = 0.55,
    nms_iou_threshold: float = 0.60,
    nms_iomin_threshold: float = 0.80,
    max_seam_gap_px: int = 2,
) -> tuple[tuple[ConceptDetection, ...], tuple[ConceptDetection, ...]]:
    """Resolve cross-concept part splits and overlapping duplicates across open-vocabulary detections.

    Two task-neutral geometric rules (zero category priors):
      1. **Whole-object vs. split-parts subsumption:** If a whole-object detection ``W`` (even with
         score in ``[min_whole_score, primary_threshold)``) contains ``>= 2`` strictly smaller
         spatially contiguous part masks (connected within ``max_seam_gap_px``) whose union tiles
         ``>= whole_tile_coverage_min`` of ``W``, ``W`` is promoted and the split parts are
         suppressed. Separate disconnected objects sitting inside a larger tray/bowl are NEVER
         merged because their union has ``>= 2`` disconnected components; a single small object
         inside a larger bowl is NEVER suppressed because its area ratio is below
         ``single_subsumption_area_ratio_min``.
      2. **Cross-concept same-region NMS:** Among surviving detections ``>= primary_threshold``,
         suppress lower-scoring duplicates with ``IoU >= nms_iou_threshold`` or
         ``IoMin >= nms_iomin_threshold`` at comparable scale (area ratio ``>= 0.55``).
    """
    if not candidates:
        return (), ()

    n = len(candidates)
    masks = [np.asarray(c.mask_bool_hw, dtype=np.bool_) for c in candidates]
    areas = [int(np.count_nonzero(m)) for m in masks]

    suppressed: set[int] = set()
    promoted: set[int] = set()
    competing_map: dict[int, list[tuple[str, float]]] = {i: list(c.competing_labels) for i, c in enumerate(candidates)}
    part_count_map: dict[int, int] = {i: int(c.suppressed_part_count) for i, c in enumerate(candidates)}
    source_override: dict[int, str] = {}

    # Step 1: Evaluate whole-object candidates (prioritize high-score, then larger clean whole bodies)
    whole_order = sorted(
        range(n),
        key=lambda i: (
            1 if candidates[i].score >= primary_threshold else 0,
            1 if candidates[i].source in ("sam3_box_prompt", "external_box_fallback") else 0,
            candidates[i].score,
            areas[i],
        ),
        reverse=True,
    )
    struct_3x3 = np.ones((3, 3), dtype=np.bool_)

    for w_idx in whole_order:
        if w_idx in suppressed or areas[w_idx] < 16:
            continue
        w_cand = candidates[w_idx]
        if w_cand.score < float(min_whole_score):
            continue
        w_mask = masks[w_idx]
        w_area = areas[w_idx]

        # Find all strictly smaller masks contained inside W
        contained_parts: list[int] = []
        for p_idx in range(n):
            if p_idx == w_idx or p_idx in suppressed or areas[p_idx] == 0:
                continue
            if areas[p_idx] >= int(0.88 * w_area):
                continue
            inter = int(np.count_nonzero(masks[p_idx] & w_mask))
            if inter / float(areas[p_idx]) >= float(containment_threshold):
                contained_parts.append(p_idx)

        if len(contained_parts) >= 2:
            # Verify >=2 contained parts form ONE contiguous 2D body (<= max_seam_gap_px) that tiles W.
            # Evaluating per connected component prevents unrelated speckles from blocking promotion
            # while guaranteeing disconnected objects inside a tray/bowl NEVER trigger promotion.
            union_all = np.zeros_like(w_mask, dtype=np.bool_)
            for p_idx in contained_parts:
                union_all |= masks[p_idx]
            if int(max_seam_gap_px) > 0:
                bridged = ndimage.binary_dilation(union_all, structure=struct_3x3, iterations=int(max_seam_gap_px))
            else:
                bridged = union_all
            lbl_u, n_comp = ndimage.label(bridged, structure=struct_3x3)
            best_comp_parts: list[int] | None = None
            best_comp_cov = 0.0
            for cid in range(1, n_comp + 1):
                comp_mask = lbl_u == cid
                comp_parts = [p_idx for p_idx in contained_parts if np.any(masks[p_idx] & comp_mask)]
                if len(comp_parts) < 2:
                    continue
                comp_union = np.zeros_like(w_mask, dtype=np.bool_)
                for p_idx in comp_parts:
                    comp_union |= masks[p_idx]
                cov = int(np.count_nonzero(comp_union & w_mask)) / float(w_area)
                if cov >= float(whole_tile_coverage_min) and cov > best_comp_cov:
                    best_comp_cov = cov
                    best_comp_parts = comp_parts
            if best_comp_parts is not None:
                # Promote W and suppress its contiguous split parts
                promoted.add(w_idx)
                if w_cand.score < float(primary_threshold):
                    source_override[w_idx] = "sam3_hybrid_promoted"
                for p_idx in best_comp_parts:
                    suppressed.add(p_idx)
                    p_c = candidates[p_idx]
                    competing_map[w_idx].append((p_c.label, float(p_c.score)))
                    part_count_map[w_idx] += 1
                continue

        # Single-part subsumption ONLY when P covers a comparable fraction of W (>= 0.55) and W is competitive
        if len(contained_parts) == 1 and w_cand.score >= float(primary_threshold):
            p_idx = contained_parts[0]
            p_c = candidates[p_idx]
            inter = int(np.count_nonzero(masks[p_idx] & w_mask))
            if (inter / float(w_area)) >= float(single_subsumption_area_ratio_min) and w_cand.score >= 0.85 * p_c.score:
                suppressed.add(p_idx)
                competing_map[w_idx].append((p_c.label, float(p_c.score)))
                part_count_map[w_idx] += 1

    # Step 2: Filter surviving candidates to >= primary_threshold (unless explicitly promoted in Step 1)
    survivors_pre = [
        i
        for i in range(n)
        if i not in suppressed and areas[i] > 0 and (i in promoted or candidates[i].score >= float(primary_threshold))
    ]
    # Sort descending by (promoted_with_parts > 0, score, area)
    survivors_pre.sort(
        key=lambda i: (1 if i in promoted else 0, candidates[i].score, areas[i]),
        reverse=True,
    )

    kept_indices: list[int] = []
    for idx in survivors_pre:
        if idx in suppressed:
            continue
        m_i = masks[idx]
        a_i = areas[idx]
        is_dup = False
        for k_idx in kept_indices:
            m_k = masks[k_idx]
            a_k = areas[k_idx]
            inter = int(np.count_nonzero(m_i & m_k))
            if inter == 0:
                continue
            union = a_i + a_k - inter
            iou = inter / float(max(1, union))
            iomin = inter / float(max(1, min(a_i, a_k)))
            area_ratio = min(a_i, a_k) / float(max(1, max(a_i, a_k)))
            if iou >= float(nms_iou_threshold) or (
                iomin >= float(nms_iomin_threshold) and area_ratio >= float(single_subsumption_area_ratio_min)
            ):
                suppressed.add(idx)
                competing_map[k_idx].append((candidates[idx].label, float(candidates[idx].score)))
                is_dup = True
                break
        if not is_dup:
            kept_indices.append(idx)

    kept_dets = tuple(
        replace(
            candidates[i],
            source=source_override.get(i, candidates[i].source),
            competing_labels=tuple(competing_map[i]),
            suppressed_part_count=int(part_count_map[i]),
        )
        for i in kept_indices
    )
    suppressed_dets = tuple(candidates[i] for i in range(n) if i in suppressed)
    return kept_dets, suppressed_dets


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
        """Format as `entity_mask_by_camera` ready for `SceneClient.queries.propose_contacts`."""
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

    @classmethod
    def check_dependencies(cls) -> tuple[bool, str | None]:
        """Preflight optional runtime dependencies without loading model weights or touching network."""
        import importlib
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            return (
                False,
                "Missing required dependency `torch`. Install optional extra `evidencescene[sam3]`.",
            )
        if importlib.util.find_spec("transformers") is None:
            return (
                False,
                "Missing required dependency `transformers >= 5.0` with Sam3Model/Sam3Processor support. "
                "Install optional extra `evidencescene[sam3]`.",
            )
        try:
            tf = importlib.import_module("transformers")
            missing = [name for name in ("Sam3Model", "Sam3Processor") if not hasattr(tf, name)]
            if missing:
                tf_ver = getattr(tf, "__version__", "unknown")
                return (
                    False,
                    f"`transformers` ({tf_ver}) does not expose {', '.join(missing)}; "
                    "requires `transformers >= 5.0` (`evidencescene[sam3]`).",
                )
        except Exception as exc:
            return (
                False,
                f"Failed to import `transformers` Sam3Model/Sam3Processor: {type(exc).__name__}: {exc}",
            )
        return (True, None)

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

    def close(self) -> None:
        """Release loaded SAM 3 weights and CUDA cache deterministically."""
        was_cuda = str(self._device).startswith("cuda")
        self._model = None
        self._processor = None
        self._device = "unloaded"
        self._torch_dtype = None
        import gc
        import sys

        gc.collect()
        if was_cuda and "torch" in sys.modules:
            try:
                torch_mod = sys.modules["torch"]
                if torch_mod.cuda.is_initialized():
                    torch_mod.cuda.empty_cache()
            except Exception:
                pass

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
        """Segment all instances matching `text_prompt` in one forward pass, memoized by request content.

        See :meth:`segment_concepts` for the cache contract; the key covers the image bytes, the
        prompt, both thresholds, any box prompts and the model.
        """
        if not str(text_prompt).strip():
            raise ValueError("text_prompt must be non-empty")
        params = {
            "prompt": str(text_prompt),
            "threshold": float(threshold),
            "mask_threshold": float(mask_threshold),
            "input_boxes": None if input_boxes is None else [[float(v) for v in box] for box in input_boxes],
            "input_boxes_labels": None if input_boxes_labels is None else [int(v) for v in input_boxes_labels],
        }
        key = segmentation_cache_key("text", self, image_rgb, params)
        cached = segmentation_cache_lookup(key)
        if cached is not None:
            return cached
        result = self._segment_text_uncached(
            image_rgb, text_prompt, threshold=threshold, mask_threshold=mask_threshold,
            input_boxes=input_boxes, input_boxes_labels=input_boxes_labels,
        )
        segmentation_cache_store(key, result)
        return result

    def _segment_text_uncached(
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

    def segment_concepts(
        self,
        image_rgb: np.ndarray | Any,
        prompts: Sequence[str],
        *,
        threshold: float = 0.35,
        mask_threshold: float = 0.5,
        external_proposals: Sequence[ExternalBoxProposal | Mapping[str, Any]] = (),
        box_score_threshold: float = 0.20,
        box_fallback_iou_threshold: float = 0.30,
        allow_box_mask_fallback: bool = True,
        suppress_splits: bool = False,
        low_threshold: float | None = None,
        containment_threshold: float = 0.72,
        whole_tile_coverage_min: float = 0.65,
        nms_iou_threshold: float = 0.60,
        nms_iomin_threshold: float = 0.80,
        max_seam_gap_px: int = 2,
    ) -> MultiConceptSegmentationResult:
        """Segment multiple concepts in one shared-vision pass, memoized by request content.

        Identical requests on the same image bytes reuse the previous result instead of paying
        the inference cost again, so a reader that re-summarizes an unchanged scene revision
        does not re-run segmentation. The cache key covers the image content, every prompt, every
        threshold and the model, so any difference misses; it never changes a result. Set
        ``EVIDENCESCENE_SEGMENTATION_CACHE_ENTRIES=0`` to disable, and read
        :func:`concept_segmentation_cache_stats` for hit/miss counters.
        """
        params = {
            "prompts": [str(p) for p in prompts],
            "threshold": float(threshold),
            "mask_threshold": float(mask_threshold),
            "external_proposals": [
                (str(getattr(p, "label", None) if not isinstance(p, Mapping) else p.get("label", "")),
                 tuple(float(v) for v in (getattr(p, "bbox_xyxy", None) if not isinstance(p, Mapping)
                                          else p.get("bbox_xyxy", ())) or ()),
                 float(getattr(p, "score", None) if not isinstance(p, Mapping) else p.get("score", 0.5)),
                 str(getattr(p, "source", None) if not isinstance(p, Mapping) else p.get("source", "external")))
                for p in external_proposals
            ],
            "box_score_threshold": float(box_score_threshold),
            "box_fallback_iou_threshold": float(box_fallback_iou_threshold),
            "allow_box_mask_fallback": bool(allow_box_mask_fallback),
            "suppress_splits": bool(suppress_splits),
            "low_threshold": None if low_threshold is None else float(low_threshold),
            "containment_threshold": float(containment_threshold),
            "whole_tile_coverage_min": float(whole_tile_coverage_min),
            "nms_iou_threshold": float(nms_iou_threshold),
            "nms_iomin_threshold": float(nms_iomin_threshold),
            "max_seam_gap_px": int(max_seam_gap_px),
        }
        key = segmentation_cache_key("concepts", self, image_rgb, params)
        cached = segmentation_cache_lookup(key)
        if cached is not None:
            return cached
        result = self._segment_concepts_uncached(
            image_rgb, prompts, threshold=threshold, mask_threshold=mask_threshold,
            external_proposals=external_proposals, box_score_threshold=box_score_threshold,
            box_fallback_iou_threshold=box_fallback_iou_threshold,
            allow_box_mask_fallback=allow_box_mask_fallback, suppress_splits=suppress_splits,
            low_threshold=low_threshold, containment_threshold=containment_threshold,
            whole_tile_coverage_min=whole_tile_coverage_min, nms_iou_threshold=nms_iou_threshold,
            nms_iomin_threshold=nms_iomin_threshold, max_seam_gap_px=max_seam_gap_px,
        )
        segmentation_cache_store(key, result)
        return result

    def _segment_concepts_uncached(
        self,
        image_rgb: np.ndarray | Any,
        prompts: Sequence[str],
        *,
        threshold: float = 0.35,
        mask_threshold: float = 0.5,
        external_proposals: Sequence[ExternalBoxProposal | Mapping[str, Any]] = (),
        box_score_threshold: float = 0.20,
        box_fallback_iou_threshold: float = 0.30,
        allow_box_mask_fallback: bool = True,
        suppress_splits: bool = False,
        low_threshold: float | None = None,
        containment_threshold: float = 0.72,
        whole_tile_coverage_min: float = 0.65,
        nms_iou_threshold: float = 0.60,
        nms_iomin_threshold: float = 0.80,
        max_seam_gap_px: int = 2,
    ) -> MultiConceptSegmentationResult:
        """Segment multiple concepts in one shared-vision pass with optional external proposal-box refinement.

        Reuses ``Sam3Model.get_vision_features`` once per image across all concept prompts and
        optional ``external_proposals`` (filtering visual-exemplar outputs strictly by box IoU).
        By default (``suppress_splits=False``), returns every per-prompt detection ``>= threshold``
        honestly with pure 2D overlap/containment metadata (``competing_labels``, ``contained_labels``,
        ``contained_in_labels``) so downstream VLMs or joint classifiers resolve semantics without
        hidden heuristic drops. Set ``suppress_splits=True`` to explicitly opt in to 2D whole-vs-part
        suppression via :func:`suppress_cross_concept_splits`.
        """
        from PIL import Image

        if isinstance(image_rgb, np.ndarray):
            if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
                raise ValueError(f"Expected uint8 (H, W, 3) RGB image, got {image_rgb.shape} {image_rgb.dtype}")
            pil_img = Image.fromarray(image_rgb, mode="RGB")
        else:
            pil_img = image_rgb.convert("RGB")
        width, height = pil_img.size

        ext_list = _coerce_external_proposals(external_proposals)
        clean_prompts: list[str] = []
        seen_p: set[str] = set()
        for raw_p in prompts:
            sp = str(raw_p).strip()
            if sp and sp.casefold() not in seen_p:
                clean_prompts.append(sp)
                seen_p.add(sp.casefold())
        for ext in ext_list:
            if ext.label and ext.label.casefold() not in seen_p:
                clean_prompts.append(ext.label)
                seen_p.add(ext.label.casefold())

        if not clean_prompts and not ext_list:
            return MultiConceptSegmentationResult(
                prompts=(),
                image_width=int(width),
                image_height=int(height),
                detections=(),
                suppressed_detections=(),
                latency_ms=0.0,
                model_id=self.model_id,
            )

        model, processor = self._ensure_loaded()
        if low_threshold is not None:
            text_post_thresh = min(float(low_threshold), float(threshold))
        elif suppress_splits:
            text_post_thresh = min(0.18, float(threshold))
        else:
            text_post_thresh = float(threshold)
        box_post_thresh = min(float(box_score_threshold), text_post_thresh)
        t0 = time.perf_counter()

        # Encode vision features ONCE when running on a real Sam3Model supporting get_vision_features
        vision_embeds: Any = None
        orig_sizes: list[list[int]] = [[height, width]]
        use_shared_vis = self._device != "mock" and hasattr(model, "get_vision_features")
        if use_shared_vis:
            import torch

            inp_vis = processor(images=pil_img, return_tensors="pt").to(self._device)
            orig_sizes = inp_vis["original_sizes"].tolist()
            if self._device.startswith("cuda"):
                torch.cuda.synchronize()
            with torch.inference_mode(), torch.autocast(
                device_type="cuda" if self._device.startswith("cuda") else "cpu",
                dtype=self._torch_dtype,
                enabled=self._device.startswith("cuda") and self._torch_dtype in (torch.bfloat16, torch.float16),
            ):
                vision_embeds = model.get_vision_features(pixel_values=inp_vis["pixel_values"])

        def _extract_post(post: Mapping[str, Any], *, label: str, source: str) -> list[ConceptDetection]:
            raw_masks = post["masks"]
            raw_boxes = post["boxes"]
            raw_scores = post["scores"]
            if len(raw_scores) == 0:
                return []
            masks_np = raw_masks.bool().cpu().numpy() if hasattr(raw_masks, "cpu") else np.asarray(raw_masks, dtype=bool)
            boxes_np = raw_boxes.float().cpu().numpy() if hasattr(raw_boxes, "cpu") else np.asarray(raw_boxes, dtype=np.float32)
            scores_np = raw_scores.float().cpu().numpy() if hasattr(raw_scores, "cpu") else np.asarray(raw_scores, dtype=np.float32)
            out_dets: list[ConceptDetection] = []
            for idx in np.argsort(scores_np)[::-1]:
                m = np.ascontiguousarray(masks_np[int(idx)], dtype=np.bool_)
                if m.shape != (height, width) or not np.any(m):
                    continue
                b = boxes_np[int(idx)]
                out_dets.append(
                    ConceptDetection(
                        label=label,
                        score=float(scores_np[int(idx)]),
                        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        mask_bool_hw=m,
                        source=source,
                    )
                )
            return out_dets

        def _run_decoder(
            *,
            text: str | None = None,
            box_xyxy: tuple[float, float, float, float] | None = None,
            post_thresh: float = text_post_thresh,
        ) -> list[ConceptDetection]:
            lbl = text or ""
            src = "sam3_box_prompt" if box_xyxy is not None else "sam3_text"
            if self._device == "mock":
                pk: dict[str, Any] = {"images": pil_img, "return_tensors": "pt"}
                if text is not None:
                    pk["text"] = text
                if box_xyxy is not None:
                    pk["input_boxes"] = [[list(box_xyxy)]]
                    pk["input_boxes_labels"] = [[1]]
                inp = processor(**pk)
                out = model(**inp)
                tsizes = inp.get("original_sizes", [[height, width]])
                if hasattr(tsizes, "tolist"):
                    tsizes = tsizes.tolist()
                post = processor.post_process_instance_segmentation(
                    out, threshold=float(post_thresh), mask_threshold=float(mask_threshold), target_sizes=tsizes
                )[0]
                return _extract_post(post, label=lbl, source=src)

            import torch

            if use_shared_vis and box_xyxy is None and text is not None:
                inp_t = processor(text=text, return_tensors="pt").to(self._device)
                fwd_kwargs: dict[str, Any] = {
                    "vision_embeds": vision_embeds,
                    "input_ids": inp_t["input_ids"],
                    "attention_mask": inp_t["attention_mask"],
                }
                tsizes = orig_sizes
            else:
                pk = {"images": pil_img, "return_tensors": "pt"}
                if text is not None:
                    pk["text"] = text
                if box_xyxy is not None:
                    pk["input_boxes"] = [[list(box_xyxy)]]
                    pk["input_boxes_labels"] = [[1]]
                inp_b = processor(**pk).to(self._device)
                tsizes = inp_b["original_sizes"].tolist()
                if use_shared_vis:
                    fwd_kwargs = {
                        "vision_embeds": vision_embeds,
                        **{k: v for k, v in inp_b.items() if k not in ("pixel_values", "original_sizes")},
                    }
                else:
                    fwd_kwargs = dict(inp_b)
            with torch.inference_mode(), torch.autocast(
                device_type="cuda" if self._device.startswith("cuda") else "cpu",
                dtype=self._torch_dtype,
                enabled=self._device.startswith("cuda") and self._torch_dtype in (torch.bfloat16, torch.float16),
            ):
                out = model(**fwd_kwargs)
            post = processor.post_process_instance_segmentation(
                out, threshold=float(post_thresh), mask_threshold=float(mask_threshold), target_sizes=tsizes
            )[0]
            return _extract_post(post, label=lbl, source=src)

        raw_candidates: list[ConceptDetection] = []
        for prompt in clean_prompts:
            raw_candidates.extend(_run_decoder(text=prompt, post_thresh=text_post_thresh))

        # External proposal-box refinement (recovers low-res recall via explicit box prompt)
        for ext in ext_list:
            ext_lbl = ext.label or (clean_prompts[0] if clean_prompts else "object")
            best_same_iou = max(
                (
                    _box_iou_xyxy(d.bbox_xyxy, ext.bbox_xyxy)
                    for d in raw_candidates
                    if d.label.casefold() == ext_lbl.casefold() and d.score >= float(threshold)
                ),
                default=0.0,
            )
            if best_same_iou >= max(0.60, float(box_fallback_iou_threshold)):
                continue

            # Prompt SAM 3 with box+text (then box-only), selecting ONLY the single instance matching ext.bbox_xyxy
            # (critical because Sam3Model PCS treats input_boxes as an image-wide visual exemplar!).
            matched_box_det: ConceptDetection | None = None
            for box_text in ((ext_lbl, None) if ext_lbl else (None,)):
                cands_b = _run_decoder(text=box_text, box_xyxy=ext.bbox_xyxy, post_thresh=box_post_thresh)
                best_pair: tuple[float, ConceptDetection] | None = None
                for cb in cands_b:
                    biou = _box_iou_xyxy(cb.bbox_xyxy, ext.bbox_xyxy)
                    if biou >= float(box_fallback_iou_threshold):
                        if best_pair is None or biou > best_pair[0]:
                            best_pair = (biou, cb)
                if best_pair is not None:
                    cb = best_pair[1]
                    fused_score = min(0.99, max(float(cb.score), float(ext.score)))
                    matched_box_det = replace(cb, label=ext_lbl, score=fused_score, source="sam3_box_prompt")
                    break

            if matched_box_det is not None:
                raw_candidates.append(matched_box_det)
            elif allow_box_mask_fallback and float(ext.score) >= float(threshold):
                x0, y0, x1, y1 = ext.bbox_xyxy
                u0 = max(0, min(width, int(np.floor(x0))))
                u1 = max(u0 + 1, min(width, int(np.ceil(x1))))
                v0 = max(0, min(height, int(np.floor(y0))))
                v1 = max(v0 + 1, min(height, int(np.ceil(y1))))
                m_box = np.zeros((height, width), dtype=np.bool_)
                m_box[v0:v1, u0:u1] = True
                if np.any(m_box):
                    raw_candidates.append(
                        ConceptDetection(
                            label=ext_lbl,
                            score=float(ext.score),
                            bbox_xyxy=(float(u0), float(v0), float(u1), float(v1)),
                            mask_bool_hw=m_box,
                            source="external_box_fallback",
                        )
                    )

        if self._device != "mock" and self._device.startswith("cuda"):
            import torch

            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if suppress_splits:
            kept_dets, suppressed_dets = suppress_cross_concept_splits(
                raw_candidates,
                primary_threshold=float(threshold),
                min_whole_score=min(0.18, float(threshold)),
                containment_threshold=float(containment_threshold),
                whole_tile_coverage_min=float(whole_tile_coverage_min),
                nms_iou_threshold=float(nms_iou_threshold),
                nms_iomin_threshold=float(nms_iomin_threshold),
                max_seam_gap_px=int(max_seam_gap_px),
            )
            kept_ids = {id(d) for d in kept_dets}
            sup_keys = {(d.label, round(float(d.score), 6), d.bbox_xyxy) for d in suppressed_dets}
            kept_keys = {(d.label, round(float(d.score), 6), d.bbox_xyxy) for d in kept_dets}
            sub_dets = tuple(
                d
                for d in raw_candidates
                if float(d.score) < float(threshold)
                and float(d.score) >= float(text_post_thresh)
                and id(d) not in kept_ids
                and (d.label, round(float(d.score), 6), d.bbox_xyxy) not in kept_keys
                and (d.label, round(float(d.score), 6), d.bbox_xyxy) not in sup_keys
            )
        else:
            surviving = [d for d in raw_candidates if d.score >= float(threshold)]
            kept_dets = _annotate_geometric_overlaps(
                surviving,
                containment_threshold=float(containment_threshold),
            )
            suppressed_dets = ()
            sub_dets = tuple(
                d for d in raw_candidates if float(text_post_thresh) <= float(d.score) < float(threshold)
            )
        return MultiConceptSegmentationResult(
            prompts=tuple(clean_prompts),
            image_width=int(width),
            image_height=int(height),
            detections=kept_dets,
            suppressed_detections=suppressed_dets,
            latency_ms=round(latency_ms, 3),
            model_id=self.model_id,
            subthreshold_detections=sub_dets,
        )


def _backproject_mask_centroid_world(
    frame: Any,
    mask_bool_hw: np.ndarray,
    *,
    min_valid_pixels: int = 8,
    min_depth_m: float = 0.05,
    max_depth_m: float = 5.0,
) -> tuple[float, float, float] | None:
    """Backproject valid calibrated depth pixels inside a 2D mask into world 3D median centroid (zero fabricated depth)."""
    depth = getattr(frame, "depth_m", None)
    K = getattr(frame, "intrinsics_3x3", None)
    if K is None:
        K = getattr(frame, "intrinsics_matrix", None)
    T = getattr(frame, "world_from_camera_4x4", None)
    if T is None:
        T = getattr(frame, "T_world_cam_4x4", None)
    if T is None and getattr(frame, "camera_position_m", None) is not None and getattr(frame, "camera_quaternion_wxyz", None) is not None:
        qw, qx, qy, qz = (float(v) for v in frame.camera_quaternion_wxyz)
        n_q = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
        qw, qx, qy, qz = qw / n_q, qx / n_q, qy / n_q, qz / n_q
        R_wc = np.array([
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ], dtype=np.float64)
        if str(getattr(frame, "camera_convention", "opencv")).strip().lower() == "opengl":
            R_wc = R_wc @ np.diag([1.0, -1.0, -1.0])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_wc
        T[:3, 3] = np.asarray(frame.camera_position_m, dtype=np.float64).reshape(3)
    if depth is None or K is None or T is None:
        return None
    d_arr = np.asarray(depth, dtype=np.float64)
    m_arr = np.asarray(mask_bool_hw, dtype=np.bool_)
    if d_arr.ndim != 2 or m_arr.shape != d_arr.shape:
        return None
    valid = m_arr & np.isfinite(d_arr) & (d_arr >= float(min_depth_m)) & (d_arr <= float(max_depth_m))
    vm = getattr(frame, "valid_mask", None)
    if vm is not None and np.asarray(vm).shape == d_arr.shape:
        valid &= np.asarray(vm, dtype=np.bool_)
    em = getattr(frame, "exclude_mask", None)
    if em is not None and np.asarray(em).shape == d_arr.shape:
        valid &= ~np.asarray(em, dtype=np.bool_)
    v_idx, u_idx = np.nonzero(valid)
    if len(v_idx) < int(min_valid_pixels):
        return None
    if len(v_idx) > 1024:
        stride = max(1, len(v_idx) // 1024)
        v_idx, u_idx = v_idx[::stride], u_idx[::stride]
    z = d_arr[v_idx, u_idx]
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    T_arr = np.asarray(T, dtype=np.float64).reshape(4, 4)
    fx, fy, cx, cy = float(K_arr[0, 0]), float(K_arr[1, 1]), float(K_arr[0, 2]), float(K_arr[1, 2])
    if abs(fx) <= 1e-9 or abs(fy) <= 1e-9:
        return None
    x_c = (u_idx.astype(np.float64) - cx) * z / fx
    y_c = (v_idx.astype(np.float64) - cy) * z / fy
    pts_c = np.stack([x_c, y_c, z], axis=1)
    pts_w = pts_c @ T_arr[:3, :3].T + T_arr[:3, 3]
    med = np.median(pts_w, axis=0)
    if not np.all(np.isfinite(med)):
        return None
    return (float(med[0]), float(med[1]), float(med[2]))


def _reobserve_single_view_labels(frames, hints, segment_text, threshold, *, enclosing=None):
    """Re-segment real peer RGB in projected ROIs; the resulting identity is conditional."""
    from evidencescene.volumetric.geometry_ops import depth_consistent_mask_projection
    from evidencescene.volumetric.graph_types import CalibratedViewAdapter, EntityMaskHint2D

    labels = {}
    for hint in hints:
        if hint.concept_label:
            labels.setdefault(hint.concept_label, []).append(hint)
    recovered = []
    enclosing_confirmed = False
    peer_centers = []
    views = {}
    for label, detections in labels.items():
        if len(detections) != 1 or not detections[0].observed_instance_mask:
            continue
        anchor = detections[0]
        source = frames[anchor.camera_id]
        for cid, peer in frames.items():
            if cid == anchor.camera_id or getattr(peer, "rgb_u8", None) is None:
                continue
            if (not getattr(source, "sensor_clock_id", None) or source.sensor_clock_id != getattr(peer, "sensor_clock_id", None)
                    or source.observation_ns is None or source.observation_ns != getattr(peer, "observation_ns", None)):
                continue
            for key, frame in ((anchor.camera_id, source), (cid, peer)):
                if key not in views:
                    views[key] = CalibratedViewAdapter.from_calibrated_frame(frame)
            src, dst = views[anchor.camera_id], views[cid]
            if np.linalg.norm(src.world_from_camera_4x4[:3,3] - dst.world_from_camera_4x4[:3,3]) < .02:
                continue
            y, x, total = depth_consistent_mask_projection(src, anchor.mask_bool_hw, dst)
            if len(x) < max(24, .15*total) or len(np.unique(y*dst.depth_m.shape[1]+x)) < 16:
                continue
            h, w = dst.depth_m.shape
            extent_px = max(np.ptp(x), np.ptp(y))
            sides = [int(min(h, w, max(96, 2 * extent_px)))]
            if enclosing is None:
                sides.append(int(min(h, w, max(32, 1.5 * extent_px))))
            accepted = []
            for side in dict.fromkeys(sides):
                if side >= min(h,w) or np.ptp(x) >= side or np.ptp(y) >= side:
                    continue
                x0 = int(np.clip((x.min()+x.max()-side)//2, 0, w-side))
                y0 = int(np.clip((y.min()+y.max()-side)//2, 0, h-side))
                result = segment_text(dst.rgb_u8[y0:y0+side, x0:x0+side], label, threshold=threshold)
                if enclosing is not None and len(result.detections) > 1:
                    # Competing instances in the independent crop contradict a unique identity.
                    return []
                accepted = []
                for detection in result.detections:
                    footprint = np.asarray(detection.mask_bool_hw, dtype=bool)
                    if footprint.shape != (side, side) or detection.score < threshold:
                        continue
                    mask = np.zeros((h,w), dtype=bool)
                    mask[y0:y0+side, x0:x0+side] = footprint
                    if np.mean(mask[y,x]) < (.80 if enclosing is not None else .85):
                        continue
                    ry, rx, back_total = depth_consistent_mask_projection(dst, mask, src)
                    extent = enclosing.mask_bool_hw if enclosing is not None else anchor.mask_bool_hw
                    if len(rx) < max(24, (.10 if enclosing is not None else .15)*back_total) or np.mean(extent[ry,rx]) < .85:
                        continue
                    accepted.append(EntityMaskHint2D(
                        camera_id=cid, mask_bool_hw=mask, entity_id_hint=anchor.entity_id_hint, concept_label=label,
                        hint_id=f"projected_text_crop:{anchor.camera_id}:{cid}:{label}", source_id="cross_view_text_crop",
                        mask_derivation="projected_text_crop", confidence=float(detection.score),
                    ))
                if accepted:
                    break
            if len(accepted) == 1:
                if enclosing is not None and any(
                    np.linalg.norm(dst.world_from_camera_4x4[:3, 3] - other) < .02 for other in peer_centers
                ):
                    continue
                recovered.extend(accepted)
                peer_centers.append(dst.world_from_camera_4x4[:3, 3])
                if enclosing is not None:
                    outside_core = enclosing.mask_bool_hw & ~anchor.mask_bool_hw
                    ey, ex, _ = depth_consistent_mask_projection(src, outside_core, dst)
                    footprint = accepted[0].mask_bool_hw & dst.effective_valid_mask()
                    smooth = footprint.copy()
                    for axis in (0, 1):
                        back = np.roll(footprint, 1, axis=axis)
                        jump = (footprint & back & (np.abs(dst.depth_m - np.roll(dst.depth_m, 1, axis=axis))
                                                   > .012))
                        smooth &= ~(jump | np.roll(jump, -1, axis=axis))
                    components, _ = ndimage.label(smooth)
                    core_component = np.bincount(components[y, x])[1:]
                    if not len(core_component):
                        continue
                    component = 1 + int(np.argmax(core_component))
                    if (len(ex) >= 24 and np.mean(components[y,x] == component) >= .80
                            and np.mean(components[ey,ex] == component) >= .60):
                        enclosing_confirmed = True
    if enclosing is not None and (len(recovered) < 2 or not enclosing_confirmed):
        return []
    return recovered


def fuse_multiview_concept_mask_hints(
    frames: Sequence[Any],
    seg_results_by_camera: Mapping[str, MultiConceptSegmentationResult],
    *,
    segment_text=None,
    primary_threshold: float = 0.35,
    consensus_min_score: float = 0.14,
    min_consensus_views: int = 2,
    max_centroid_dist_m: float = 0.09,
    source_id: str = "sam3",
    include_label_as_entity_hint: bool = True,
) -> list[Any]:
    """Fuse per-camera SAM3 masks with calibrated multi-view 3D consensus promotion (`es-3ls`).

    1. Always emits every single-view detection `>= primary_threshold` unchanged.
    2. For sub-threshold detections in `[consensus_min_score, primary_threshold)` that do not duplicate an
       already-kept detection in the same camera, backprojects calibrated depth pixels into 3D world space.
    3. Promotes ONLY clusters corroborated by `>= min_consensus_views` distinct calibrated cameras whose 3D
       centroids agree within `max_centroid_dist_m` AND whose noisy-OR multi-view probability
       `1 - prod(1 - score_i) >= primary_threshold`. Single-view sub-threshold detections are NEVER promoted.
    """
    from evidencescene.volumetric.graph_types import EntityMaskHint2D

    frame_by_cam = {str(getattr(f, "camera_id", "")): f for f in frames if getattr(f, "camera_id", None)}
    hints: list[Any] = []
    kept_masks_by_cam: dict[str, list[np.ndarray]] = {}
    label_counts_by_cam: dict[str, dict[str, int]] = {}

    for cam_id, seg_res in seg_results_by_camera.items():
        cid = str(cam_id)
        cam_hints = seg_res.to_mask_hints(
            camera_id=cid,
            source_id=source_id,
            include_label_as_entity_hint=include_label_as_entity_hint,
        )
        hints.extend(cam_hints)
        kept_masks_by_cam[cid] = [np.asarray(d.mask_bool_hw, dtype=np.bool_) for d in seg_res.detections]
        counts: dict[str, int] = {}
        for d in seg_res.detections:
            bl = d.label.strip()
            counts[bl] = counts.get(bl, 0) + 1
        label_counts_by_cam[cid] = counts

    if len(seg_results_by_camera) < int(min_consensus_views):
        return hints

    # Collect calibrated 3D-grounded sub-threshold candidates grouped by normalized label
    by_label: dict[str, list[tuple[str, ConceptDetection, tuple[float, float, float]]]] = {}
    for cam_id, seg_res in seg_results_by_camera.items():
        cid = str(cam_id)
        frame = frame_by_cam.get(cid)
        if frame is None:
            continue
        sub_list = getattr(seg_res, "subthreshold_detections", ()) or ()
        kept_masks = kept_masks_by_cam.get(cid) or ()
        for det in sub_list:
            sc = float(det.score)
            if sc < float(consensus_min_score) or sc >= float(primary_threshold):
                continue
            m = np.asarray(det.mask_bool_hw, dtype=np.bool_)
            m_area = int(np.count_nonzero(m))
            if m_area <= 0:
                continue
            # Skip sub-threshold candidate if it strongly overlaps an already-kept detection in this view
            if any(
                (int(np.count_nonzero(m & km)) / float(max(1, m_area + int(np.count_nonzero(km)) - int(np.count_nonzero(m & km))))) >= 0.50
                for km in kept_masks
                if km.shape == m.shape
            ):
                continue
            c3 = _backproject_mask_centroid_world(frame, m)
            if c3 is None:
                continue
            by_label.setdefault(det.label.strip().casefold(), []).append((cid, det, c3))

    max_d = float(max_centroid_dist_m)
    req_views = max(2, int(min_consensus_views))
    for _lbl_key, entries in by_label.items():
        # Sort strongest first so deterministic 3D clusters form around the highest-scoring view
        ordered = sorted(entries, key=lambda item: float(item[1].score), reverse=True)
        used = [False] * len(ordered)
        for i, (cam_i, det_i, c_i) in enumerate(ordered):
            if used[i]:
                continue
            cluster: list[tuple[str, ConceptDetection, tuple[float, float, float]]] = [(cam_i, det_i, c_i)]
            cluster_cams = {cam_i}
            used[i] = True
            for j in range(i + 1, len(ordered)):
                if used[j]:
                    continue
                cam_j, det_j, c_j = ordered[j]
                if cam_j in cluster_cams:
                    continue
                dist = math.sqrt((c_i[0] - c_j[0]) ** 2 + (c_i[1] - c_j[1]) ** 2 + (c_i[2] - c_j[2]) ** 2)
                if dist <= max_d:
                    cluster.append((cam_j, det_j, c_j))
                    cluster_cams.add(cam_j)
                    used[j] = True
            if len(cluster) < req_views:
                continue
            # Bayesian noisy-OR probability across independent calibrated views
            p_miss = 1.0
            for _, d_c, _ in cluster:
                p_miss *= max(0.0, 1.0 - min(0.999, float(d_c.score)))
            combined_prob = 1.0 - p_miss
            if combined_prob < float(primary_threshold):
                continue
            for idx_c, (cid_c, det_c, _) in enumerate(cluster):
                base_lbl = det_c.label.strip()
                c_map = label_counts_by_cam.setdefault(cid_c, {})
                cnt = c_map.get(base_lbl, 0)
                c_map[base_lbl] = cnt + 1
                eid = (f"{base_lbl}_{cnt}" if cnt > 0 else base_lbl) if include_label_as_entity_hint else None
                hints.append(
                    EntityMaskHint2D(
                        camera_id=cid_c,
                        mask_bool_hw=np.ascontiguousarray(det_c.mask_bool_hw, dtype=np.bool_),
                        bbox_xyxy=det_c.bbox_xyxy,
                        entity_id_hint=eid,
                        concept_label=base_lbl or None,
                        observed_instance_mask=det_c.source == "sam3_text",
                        mask_derivation={"sam3_hybrid_promoted": "reconciled_instances", "sam3_box_prompt": "spatial_prompt"}.get(det_c.source),
                        hint_id=f"sam3_multiview_consensus:{base_lbl}:{idx_c}",
                        source_id=f"{source_id}_multiview_consensus",
                        confidence=round(float(combined_prob), 4),
                    )
                )
    if callable(segment_text):
        hints.extend(_reobserve_single_view_labels(frame_by_cam, hints, segment_text, primary_threshold))
        # Two nested full-view masks of the same label can be alternate segmentations.
        # Keep the measured core only when two peers re-detect it and at least one also
        # sees the same instance beyond the core. A silhouette alone cannot resolve it.
        groups = {}
        for hint in hints:
            if hint.concept_label:
                groups.setdefault(hint.concept_label, []).append(hint)
        for group in groups.values():
            if len(group) != 2 or not all(h.observed_instance_mask for h in group):
                continue
            core, outer = sorted(group, key=lambda h: np.count_nonzero(h.mask_bool_hw))
            if core.camera_id != outer.camera_id or core.mask_bool_hw.shape != outer.mask_bool_hw.shape:
                continue
            if np.any(core.mask_bool_hw & ~outer.mask_bool_hw) or not np.any(outer.mask_bool_hw & ~core.mask_bool_hw):
                continue
            # Reuse the label's stable detector ID when emitting the corroborated footprint.
            anchor = replace(core, entity_id_hint=group[0].entity_id_hint)
            peers = _reobserve_single_view_labels(frame_by_cam, [anchor], segment_text, primary_threshold, enclosing=outer)
            if peers:
                hints = [h for h in hints if h is not core and h is not outer]
                hints.extend([anchor, *peers])
    return hints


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
