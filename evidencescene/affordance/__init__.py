"""Evidence-grounded 3D structural affordances and dataset-derived object knowledge.

Layered package architecture (zero-breaking façade over ``evidencescene.affordance``):
- :mod:`evidencescene.affordance.types`: immutable datatypes, 6-DoF grasp frame helpers, rejection lattice.
- :mod:`evidencescene.affordance.specs`: versioned catalog registry & physical prior consistency verification.
- :mod:`evidencescene.affordance.parts`: class-agnostic 3D hollow-rim, handle, tapered-neck, and normal detectors.
- :mod:`evidencescene.affordance.articulation`: prismatic & revolute fixture tracking and VO epoch re-anchoring.
- :mod:`evidencescene.affordance.grasp_6dof`: 6-DoF finger-pad validation, rim-pinch & reach-aware synthesis, ClearanceField ranking, and rejection lattice.
- :mod:`evidencescene.affordance.grasp_pipeline`: entity affordance query orchestrator.
- :mod:`evidencescene.affordance.analyzer`: thin :class:`AffordanceAnalyzer` façade.
"""

from __future__ import annotations

from evidencescene.affordance.analyzer import AffordanceAnalyzer
from evidencescene.affordance.articulation import (
    _dominant_angular_cluster_median,
    _fit_revolute_panel_tangent_xy,
)
from evidencescene.affordance.grasp_6dof import (
    _enrich_and_rank_proposals,
    _evaluate_6dof_finger_pads_world,
    _resolve_empty_grasp_verdict,
    _synthesize_reach_aware_6dof_proposals,
    _synthesize_rim_pinch_proposals,
)
from evidencescene.affordance.grasp_pipeline import (
    CONTACT_MODES,
    run_entity_affordance_query,
    validate_contact_mode,
)
from evidencescene.affordance.parts import (
    detect_hollow_rim_geometry,
    detect_protruding_handle_geometry,
    detect_tapered_neck_geometry,
    estimate_local_surface_normal_3d,
    estimate_local_surface_normal_xy,
    project_2d_part_hints_to_3d,
)
from evidencescene.affordance.specs import (
    AffordanceSpec,
    ObjectAffordanceSpec,
    ObjectKnowledgeRegistry,
    check_prior_consistency,
    default_catalog_path,
)
from evidencescene.affordance.types import (
    GRASP_FRAME_CONVENTION,
    AffordanceProposal,
    AffordanceQueryVerdict,
    GraspRejectionTracker,
    HollowRimGeometry3D,
    PriorConsistencyVerdict,
    PriorConsistentCandidate3D,
    PrismaticArticulationVerdict,
    ProtrudingHandleGeometry3D,
    RevoluteArticulationVerdict,
    TaperedNeckGeometry3D,
    _build_grasp_pose_4x4,
)

__all__ = [
    "AffordanceAnalyzer",
    "AffordanceProposal",
    "AffordanceQueryVerdict",
    "AffordanceSpec",
    "CONTACT_MODES",
    "GRASP_FRAME_CONVENTION",
    "GraspRejectionTracker",
    "HollowRimGeometry3D",
    "ObjectAffordanceSpec",
    "ObjectKnowledgeRegistry",
    "PriorConsistencyVerdict",
    "PriorConsistentCandidate3D",
    "PrismaticArticulationVerdict",
    "ProtrudingHandleGeometry3D",
    "RevoluteArticulationVerdict",
    "TaperedNeckGeometry3D",
    "check_prior_consistency",
    "validate_contact_mode",
    "default_catalog_path",
    "detect_hollow_rim_geometry",
    "detect_protruding_handle_geometry",
    "detect_tapered_neck_geometry",
    "estimate_local_surface_normal_3d",
    "estimate_local_surface_normal_xy",
    "project_2d_part_hints_to_3d",
]
