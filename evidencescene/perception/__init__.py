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

__all__ = [
    "ConceptDetection",
    "ConceptSegmentationResult",
    "DEFAULT_SAM3_REPO_ID",
    "DEFAULT_STEREO_ONNX_FILENAME",
    "DEFAULT_STEREO_REPO_ID",
    "ExternalBoxProposal",
    "FastFoundationStereoEstimator",
    "MultiConceptSegmentationResult",
    "SAM3ConceptSegmenter",
    "SAM3TrackedMask",
    "SAM3VideoMaskTracker",
    "StereoDepthResult",
    "disparity_to_depth_and_valid_mask",
    "fuse_multiview_concept_mask_hints",
    "prepare_stereo_pair_imagenet",
    "prune_sam3_tracker_session",
    "suppress_cross_concept_splits",
]
