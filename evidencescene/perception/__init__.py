"""Optional neural perception adapters for EvidenceScene.

All heavy ML runtimes (``onnxruntime``, ``torch``, ``transformers``, ``huggingface_hub``)
are imported lazily inside adapter classes so core ``evidencescene`` retains zero
neural-network dependencies.
"""

from __future__ import annotations

from evidencescene.perception.fast_foundation_stereo import (
    DEFAULT_STEREO_ONNX_FILENAME,
    DEFAULT_STEREO_REPO_ID,
    FastFoundationStereoEstimator,
    StereoDepthResult,
    disparity_to_depth_and_valid_mask,
    prepare_stereo_pair_imagenet,
)
from evidencescene.perception.multiview_stereo import (
    MultiViewStereoFrameResult,
    estimate_multiview_stereo_depth,
    populate_multiview_stereo_frames,
)
from evidencescene.perception.roi_analysis import (
    analyze_calibrated_roi,
    compute_reference_similarity,
    dominant_color_from_lab,
    extract_surface_keypoints,
    read_roi_symbols,
)
from evidencescene.perception.sam3_segmenter import (
    DEFAULT_SAM3_REPO_ID,
    ConceptDetection,
    ConceptSegmentationResult,
    ExternalBoxProposal,
    MultiConceptSegmentationResult,
    SAM3ConceptSegmenter,
    SAM3TrackedMask,
    SAM3VideoMaskTracker,
    fuse_multiview_concept_mask_hints,
    prune_sam3_tracker_session,
    suppress_cross_concept_splits,
)
from evidencescene.perception.segmentation_cache import (
    clear_concept_segmentation_cache,
    concept_segmentation_cache_stats,
)

__all__ = [
    "ConceptDetection",
    "ConceptSegmentationResult",
    "DEFAULT_SAM3_REPO_ID",
    "DEFAULT_STEREO_ONNX_FILENAME",
    "DEFAULT_STEREO_REPO_ID",
    "ExternalBoxProposal",
    "FastFoundationStereoEstimator",
    "MultiConceptSegmentationResult",
    "MultiViewStereoFrameResult",
    "SAM3ConceptSegmenter",
    "SAM3TrackedMask",
    "SAM3VideoMaskTracker",
    "StereoDepthResult",
    "analyze_calibrated_roi",
    "clear_concept_segmentation_cache",
    "compute_reference_similarity",
    "concept_segmentation_cache_stats",
    "disparity_to_depth_and_valid_mask",
    "dominant_color_from_lab",
    "estimate_multiview_stereo_depth",
    "extract_surface_keypoints",
    "fuse_multiview_concept_mask_hints",
    "populate_multiview_stereo_frames",
    "prepare_stereo_pair_imagenet",
    "prune_sam3_tracker_session",
    "read_roi_symbols",
    "suppress_cross_concept_splits",
]
