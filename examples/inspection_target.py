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


def choose_observation(requirements, forecasts, acquisition_ms):
    """Pick the least costly single observation predicted to meet the inspection contract."""
    ids = [forecast.candidate_id for forecast in forecasts]
    if len(set(ids)) != len(ids) or set(ids) != set(acquisition_ms):
        raise ValueError("Expected one acquisition time for every candidate")
    eligible = []
    candidates = []
    category = requirements.category_evidence
    category_ok = requirements.required_category is None or (
        category is not None and category.status == "consistent" and
        category.label == requirements.required_category.strip().casefold()
    )
    for forecast in forecasts:
        if forecast.current != requirements:
            raise ValueError("All forecasts must evaluate the same task and scene revision")
        cost = acquisition_ms[forecast.candidate_id]
        if type(cost) not in (int, float) or not np.isfinite(cost) or cost < 0:
            raise ValueError("Expected a finite, nonnegative acquisition time in milliseconds")
        predicted = forecast.predicted
        unsupported = []
        if predicted is not None:
            limits = requirements.maximum_model_stddev
            for i, status in enumerate(predicted.status_by_row):
                deviation = predicted.model_stddev_by_row[i]
                if status != "observable" or (limits is not None and (deviation is None or deviation > limits[i])):
                    unsupported.append(i)
        meets = predicted is not None and not unsupported and requirements.freshness.status == "fresh" and category_ok
        if meets:
            eligible.append((cost, forecast.candidate_id))
        candidates.append({"candidate_id": forecast.candidate_id, "estimated_acquisition_ms": cost,
                           "forecast_reason": forecast.reason, "unmet_task_rows": unsupported if predicted else None,
                           "predicted_to_meet_requirements": meets})
    selected = None
    if requirements.status == "satisfied":
        reason = "already_satisfied"
    elif eligible:
        _, selected = min(eligible)
        reason = "least_estimated_time_meeting_requirements"
    else:
        reason = "no_single_candidate_meets_requirements"
    return {"cursor": asdict(requirements.evidence.cursor), "selected_candidate": selected,
            "reason": reason, "candidates": candidates}
