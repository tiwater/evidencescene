"""Reference orchestrator for inspecting an entity-fixed point in the scene frame."""
from dataclasses import asdict

import numpy as np


def inspect_point(snapshot, requirements, entity_point_m, *, reference_clock_id, reference_ns):
    """Resolve a target for this snapshot only, after rechecking the plan dependencies."""
    point = np.asarray(entity_point_m, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite XYZ inspection point in entity coordinates")
    selection = requirements.surface_selection
    if selection is not None and not np.array_equal(point, selection.entity_point_m):
        raise ValueError("Inspection point differs from the assessed selection")
    check = snapshot.revalidate_spatial_requirements(requirements, reference_clock_id=reference_clock_id,
                                                     reference_ns=reference_ns)
    evidence = requirements.evidence
    result = {"entity_id": evidence.entity_id, "entity_point_m": point.tolist(), "frame_id": snapshot.frame_id,
              "planned_cursor": asdict(evidence.cursor), "cursor": asdict(check.cursor),
              "pose_revision": evidence.pose_revision, "reason": check.reason,
              "requirement_status": check.status, "scene_point_m": None}
    if selection is not None:
        result["selection_cursor"] = asdict(selection.committed_cursor)
    if check.status == "satisfied":
        transform = snapshot.entity_poses[evidence.entity_id].scene_from_entity
        result.update(decision="target_available", scene_point_m=(transform[:3, :3] @ point + transform[:3, 3]).tolist())
    elif check.reason in ("task_requires_new_linearization", "scene_scope_changed", "entity_retired", "surface_selection_changed"):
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


def inspect_measured_surface(snapshot, target, *, radius_m):
    """Execute a read-only inspection against the measured surface at the checked revision."""
    if not np.isfinite(radius_m) or radius_m < 0:
        raise ValueError("Expected a finite nonnegative inspection radius")
    result = {"cursor": asdict(snapshot.cursor), "entity_id": target["entity_id"],
              "radius_m": radius_m, "status": "unknown", "support": None}
    if target["cursor"] != result["cursor"]:
        return dict(result, reason="target_revision_changed")
    if target["decision"] != "target_available":
        return dict(result, reason=target["reason"], missing_evidence=target["missing_evidence"])
    pose = snapshot.entity_poses[target["entity_id"]]
    surface = pose.geometry
    if surface is None or not len(surface.points_m):
        return dict(result, reason="missing_measured_surface")
    # The pose is rigid, so distance in the entity frame equals scene-frame distance.
    distances = np.linalg.norm(surface.points_m - target["entity_point_m"], axis=1)
    closest = int(np.argmin(distances))
    distance = float(distances[closest])
    result.update(geometry=asdict(surface.reference), observation_ids=surface.observation_ids,
                  nearest_vertex=closest, distance_m=distance)
    if distance > radius_m:
        return dict(result, reason="no_measured_vertex_in_radius")
    return dict(result, status="measured", reason="measured_vertex_in_radius", support=int(surface.support[closest]))
