"""Reference orchestrator for inspecting an entity-fixed point in the scene frame."""
from dataclasses import asdict

import numpy as np


def inspection_point_jacobian(scene_from_entity, entity_point_m):
    """Differentiate scene XYZ under a right perturbation of the inverse pose (omega, v)."""
    point = np.asarray(entity_point_m, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite XYZ inspection point in entity coordinates")
    x, y, z = scene_from_entity[:3, :3] @ point + scene_from_entity[:3, 3]
    # Inverting T exp(xi) left-multiplies the scene point by exp(-xi).
    return np.array([[0, -z, y, -1, 0, 0], [z, 0, -x, 0, -1, 0], [-y, x, 0, 0, 0, -1]])


def inspect_point(snapshot, requirements, entity_point_m, *, reference_clock_id, reference_ns):
    """Resolve a target for this snapshot only, after rechecking the plan dependencies."""
    point = np.asarray(entity_point_m, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite XYZ inspection point in entity coordinates")
    check = snapshot.revalidate_spatial_requirements(requirements, reference_clock_id=reference_clock_id,
                                                     reference_ns=reference_ns)
    evidence = requirements.evidence
    result = {"entity_id": evidence.entity_id, "entity_point_m": point.tolist(), "frame_id": snapshot.frame_id,
              "planned_cursor": asdict(evidence.cursor), "cursor": asdict(check.cursor),
              "pose_revision": evidence.pose_revision, "reason": check.reason,
              "requirement_status": check.status, "scene_point_m": None}
    if check.status == "satisfied":
        transform = snapshot.entity_poses[evidence.entity_id].scene_from_entity
        result.update(decision="target_available", scene_point_m=(transform[:3, :3] @ point + transform[:3, 3]).tolist())
    elif check.reason in ("task_requires_new_linearization", "scene_scope_changed", "entity_retired"):
        result["decision"] = "invalidate_plan"
    else:
        result["decision"] = "hold"
    result["missing_evidence"] = list(check.assessment.missing_evidence) if check.assessment else [check.reason]
    return result
