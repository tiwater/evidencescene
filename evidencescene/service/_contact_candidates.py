"""Register certified affordance candidates so a later clearance query can bind them.

Records live on the cursor-keyed aux registry of ``SceneStore``. The wire receipt
carries only ``candidate_id``; voxel keys stay in-process and are never sent by the client.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from evidencescene.affordance.types import (
    AffordanceProposal,
    AffordanceQueryVerdict,
    compute_contact_candidate_id,
)
from evidencescene.protocol.queries import SweptPathQuery
from evidencescene.spatial_relations.types import AlternativeViewpoint, ReobservationHint
from evidencescene.volumetric.clearance_primitives import _pack_voxel_keys, summarize_camera_repositioning
from evidencescene.volumetric.terminal_contact_clearance import ContactPatchMeasurement, measured_contact_patch


def register_certified_contact_candidates(
    store: Any,
    verdict: Any,
    *,
    check_terminal: Callable[[Mapping[str, Any]], Mapping[str, Any] | None],
    jaw_pad_calibration: Any,
    max_candidates: int,
    max_jaw_width_m: float | None,
    tool_capsules: tuple[Mapping[str, Any], ...],
    robot_id: str,
    effector_id: str,
    entity_id: str,
    finger_thickness_m: float,
    finger_pad_length_m: float,
    pad_width_m: float,
    open_jaw_span_m: float | None,
    support_plane_z_m: float | None,
    clearance_field: Any | None,
    clearance_field_version: int | None,
    views: Sequence[Any],
    part_surface_masks: Mapping[str, np.ndarray] | None = None,
) -> AffordanceQueryVerdict:
    """Publish the highest-ranked candidates that pass the cursor-bound terminal sweep."""
    if not isinstance(verdict, AffordanceQueryVerdict) or not verdict.proposals:
        return verdict
    # The coarse neighborhood includes empty space between the fingers. When it
    # is inconclusive, the registered tool's actual solids can still be checked.
    if verdict.decision != "ready" and not (
        verdict.reason == "neighbor_clearance_unknown_requires_reobservation" and tool_capsules
    ):
        return verdict
    voxel_keys = _owned_array(clearance_field, clearance_field_version, entity_id, points=False)
    surface_pts = _owned_array(clearance_field, clearance_field_version, entity_id, points=True)
    sup_z = support_plane_z_m if support_plane_z_m is not None else verdict.metrics.get("support_z_m")
    records: dict[str, dict[str, Any]] = {}
    foreign_keys = np.empty(0, dtype=np.int64)
    if voxel_keys is not None:
        owners = clearance_field.snapshot_entity_voxel_keys(clearance_field_version)
        foreign = [keys for owner, keys in owners.items() if owner != entity_id and len(keys)]
        non_target = clearance_field.snapshot_non_entity_voxel_xyz(entity_id, clearance_field_version)
        foreign.append(_pack_voxel_keys(np.floor(non_target / clearance_field.voxel_size_m)))
        foreign_keys = np.unique(np.concatenate(foreign))
    if part_surface_masks and surface_pts is not None and voxel_keys is not None:
        # Recover full-resolution measurements only within previously attributed
        # uncontested cells. This cannot grant ownership of a residual or a wall.
        exclusive = np.setdiff1d(voxel_keys, foreign_keys)
        clouds = [surface_pts]
        for view in views:
            mask = part_surface_masks.get(view.camera_id)
            if mask is None:
                continue
            y, x = np.nonzero(mask & view.effective_valid_mask())
            points = view.backproject_pixels(y, x)
            keys = _pack_voxel_keys(np.floor(points / clearance_field.voxel_size_m))
            clouds.append(points[np.isin(keys, exclusive)])
        surface_pts = np.concatenate(clouds)
    diagnostic_records = {}
    certified: list[AffordanceProposal] = []
    proposals = list(verdict.proposals)
    outcomes: Counter[str] = Counter()
    for i, proposal in enumerate(proposals):
        approach = proposal.approach_clearance
        if approach is None or approach.decision != "clear":
            continue
        if proposal.grasp_pose_4x4 is None or proposal.pregrasp_pose_4x4 is None:
            continue
        cid = proposal.candidate_id or compute_contact_candidate_id(verdict.scene_cursor, entity_id, proposal)
        rec: dict[str, Any] = {
            "candidate_id": cid,
            "entity_id": str(entity_id),
            "robot_id": robot_id, "effector_id": effector_id,
            "cursor": verdict.scene_cursor.to_dict(),
            "decision": "clear",
            "grasp_pose_4x4": proposal.grasp_pose_4x4,
            "pregrasp_pose_4x4": proposal.pregrasp_pose_4x4,
            "approach_axis_xyz": proposal.approach_axis_xyz,
            "jaw_axis_xyz": proposal.jaw_axis_xyz,
            "required_jaw_width_m": float(proposal.required_jaw_width_m),
            "measured_contact_span_m": proposal.measured_contact_span_m,
            "suggested_open_jaw_width_m": proposal.suggested_open_jaw_width_m,
            "preferred_open_jaw_width_m": proposal.preferred_open_jaw_width_m,
            "grasp_depth_below_top_m": proposal.grasp_depth_below_top_m,
            "finger_thickness_m": float(finger_thickness_m),
            "finger_pad_length_m": float(finger_pad_length_m),
            "pad_width_m": float(pad_width_m),
            "support_plane_z_m": sup_z,
            "affordance_type": str(proposal.affordance_type),
            "target_part": str(proposal.target_part),
            "grasp_mode": str(proposal.grasp_mode),
            "approach_mode": str(proposal.approach_mode),
            "grasp_frame_convention": str(proposal.grasp_frame_convention),
        }
        opening = open_jaw_span_m
        if opening is None and max_jaw_width_m and proposal.measured_contact_span_m and clearance_field:
            # Choose an approach aperture with room for the sweep margin and voxel uncertainty.
            clearance = SweptPathQuery.safety_margin_m + clearance_field.voxel_size_m / 2
            opening = min(max_jaw_width_m, max(proposal.suggested_open_jaw_width_m or 0.0,
                                                proposal.measured_contact_span_m + 2 * clearance))
        rec["tool_capsules_local"] = tuple(dict(c) for c in tool_capsules)
        rec["jaw_pad_calibration"] = jaw_pad_calibration.to_payload() if jaw_pad_calibration else None
        geometry = rec
        def evaluate_opening(aperture):
            record = geometry.copy()
            if aperture is not None:
                record["open_jaw_span_m"] = float(aperture)
            measurement = ContactPatchMeasurement(np.empty(0, dtype=np.int64), ("target_surface_attribution_missing",))
            if surface_pts is not None and voxel_keys is not None:
                measurement = measured_contact_patch(
                    record, surface_pts, foreign_keys, clearance_field.voxel_size_m, jaw_pad_calibration,
                )
            encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
            record["candidate_id"] = hashlib.sha256(encoded.encode() + measurement.keys.astype("<i8").tobytes()).hexdigest()
            record["contact_patch_voxel_keys"] = measurement.keys
            record["reconstructed_target_voxel_keys"] = voxel_keys
            record["reconstructed_target_surface_pts_w"] = surface_pts
            sweep = check_terminal(record) if len(measurement.keys) else None
            return record, measurement, sweep

        rec, measurement, sweep = evaluate_opening(opening)
        # Moving the fingers outward can clear their approach margin. It also
        # changes the closure sweep, so the entire candidate must be rechecked.
        aperture_limited = measurement.missing == ("jaw_opening_below_contact_span",)
        if (open_jaw_span_m is None and opening is not None and max_jaw_width_m > opening
                and (aperture_limited or (sweep and sweep["status"] != "clear"))):
            wider, wide_measurement, wide_sweep = evaluate_opening(max_jaw_width_m)
            if wide_sweep and (wide_sweep["status"] == "clear" or
                               (wide_sweep["status"] == "unknown" and (aperture_limited or sweep["status"] == "blocked"))):
                rec, measurement, sweep = wider, wide_measurement, wide_sweep
                opening = max_jaw_width_m
        patch, cid = measurement.keys, rec["candidate_id"]
        if measurement.missing == ("jaw_opening_below_contact_span",):
            outcome = "jaw_opening_below_contact_span"
        elif not len(patch):
            outcome = "contact_patch_unresolved"
        elif sweep is None:
            outcome = "tool_geometry_unavailable"
        else:
            outcome = f'terminal_sweep_{sweep["status"]}'
        outcomes[outcome] += 1
        rec["contact_certification_outcome"] = outcome
        inspection = {**approach.metrics, "contact_certification_outcome": outcome}
        if sweep:
            sweep_metrics = sweep.get("metrics") or {}
            for key in ("contact_candidate_binding_status", "excluded_contact_voxel_count", "blocking_surface", "blocking_body"):
                if key in sweep_metrics:
                    inspection[key] = sweep_metrics[key]
            inspection["attachment_dependent"] = sweep.get("attachment_dependent")
        if sweep and sweep["status"] == "clear":
            records[cid] = rec
            certified.append(replace(
                proposal, candidate_id=cid, approach_clearance=replace(approach, metrics=inspection),
                suggested_open_jaw_width_m=opening or proposal.suggested_open_jaw_width_m,
            ))
            if len(certified) >= max_candidates:
                break
            continue
        decision = sweep["status"] if sweep else "unknown"
        reason = sweep["reason"] if sweep else (
            "contact_region_unresolved" if not len(patch) else "tool_geometry_unavailable"
        )
        if outcome == "jaw_opening_below_contact_span":
            decision, reason = "blocked", outcome
        hint = None
        if reason == "contact_region_unresolved" and measurement.missing:
            hint = _contact_observation_hint(measurement, proposal, entity_id, views)
        elif decision == "unknown":
            sweep_hint = (sweep or {}).get("reobservation_hint") or {}
            hint = ReobservationHint(
                missing_evidence=tuple(sweep_hint.get("missing_evidence") or (reason,)), target_entity_id=entity_id,
                region_id=sweep_hint.get("region_id"), recommended_camera_role=sweep_hint.get("recommended_camera_role"),
                recommended_camera_id=sweep_hint.get("recommended_camera_id"),
                recommended_viewpoint_xyz_m=sweep_hint.get("recommended_viewpoint_xyz_m"),
                camera_repositioning_supported=sweep_hint.get("camera_repositioning_supported"),
                reason=sweep_hint.get("reason") or ("Supply calibrated tool geometry." if sweep is None else reason),
                unknown_cause=(sweep or {}).get("unknown_cause") or reason,
                unobserved_centroid_xyz_m=sweep_hint.get("unobserved_centroid_xyz_m") or proposal.grasp_xyz_m,
            )
        missing = hint.missing_evidence if hint else ()
        checked = replace(
            approach, decision=decision, reason=reason,
            max_safe_distance_m=float(sweep["safe_travel_distance_m"]) if sweep else 0.0,
            first_obstacle_xyz_m=sweep.get("first_blocking_xyz_m") if sweep else None,
            missing_evidence=missing, reobservation_hint=hint,
            unknown_cause=hint.unknown_cause if hint else None,
            metrics=inspection,
        )
        if reason == "contact_region_unresolved" and hint is not None and not len(patch):
            # Retain the geometry for diagnostic replay, without any permission to exclude.
            rec["decision"] = "unknown"
            rec["contact_patch_voxel_keys"] = ()
            rec["contact_patch_missing_evidence"] = missing
            rec["contact_observation_hint"] = asdict(hint)
            diagnostic_records[cid] = rec
        elif len(patch) and sweep and sweep["status"] == "blocked":
            # Preserve the measured patch and the failed certification for diagnostic replay.
            rec["decision"] = "blocked"
            diagnostic_records[cid] = rec
        proposals[i] = replace(
            proposal, candidate_id=cid, reason=reason, approach_clearance=checked,
            suggested_open_jaw_width_m=opening or proposal.suggested_open_jaw_width_m,
        )
    metrics = {**verdict.metrics, "contact_certification_outcomes": dict(outcomes)}
    if records:
        store.register_contact_candidates(verdict.scene_cursor, records)
        return replace(verdict, decision="ready", missing_evidence=(), reobservation_hint=None, metrics=metrics,
                       proposals=tuple(certified), approach_clearance=certified[0].approach_clearance,
                       reason=f"{certified[0].affordance_type}_affordance_certified")
    # A blocked candidate cannot rule out another candidate whose contact is unobserved.
    proposals.sort(key=lambda p: getattr(p.approach_clearance, "decision", None) == "blocked")
    retained = {p.candidate_id: diagnostic_records[p.candidate_id] for p in proposals[:max_candidates]
                if p.candidate_id in diagnostic_records}
    store.register_contact_candidates(verdict.scene_cursor, retained)
    best = proposals[0].approach_clearance
    decision = "blocked" if best and best.decision == "blocked" else "unknown"
    reason = best.reason if best and best.decision == decision else "contact_region_unresolved"
    return replace(verdict, decision=decision, reason=reason, metrics=metrics, proposals=tuple(proposals[:max_candidates]),
                   approach_clearance=best, missing_evidence=best.missing_evidence if best else (reason,),
                   reobservation_hint=best.reobservation_hint if best else verdict.reobservation_hint)


def _depth_eligible_reobservation_views(
    views: Sequence[Any], focus: Sequence[float], outward: Sequence[float], serves: str | None = None,
) -> list[tuple[float, str, str | None, str | None, tuple[float, float, float], str | None]]:
    """Return ``(reposition_distance_m, camera_id, role, camera_id_raw, viewpoint)`` per view that can observe ``focus``.

    A camera can only be asked to look at the contact face from a standoff inside its own
    calibrated depth range. The result depends on the SET of views, never on their order:
    an out-of-range camera cannot hide an in-range one, and reversing the input cannot
    change the candidates. An empty list means no repositionable calibrated view is
    depth-eligible; the caller must then keep the verdict unknown instead of naming a
    camera that cannot observe the face.
    """
    focus_arr = np.asarray(focus, dtype=np.float64).reshape(3)
    outward_arr = np.asarray(outward, dtype=np.float64).reshape(3)
    eligible: list[tuple[float, str, str | None, str | None, tuple[float, float, float], str | None]] = []
    for view in views:
        movable, role, camera_id = summarize_camera_repositioning((view,))
        position = getattr(view, "camera_position_m", None)
        lo, hi = getattr(view, "min_depth_m", None), getattr(view, "max_depth_m", None)
        if not movable or position is None or lo is None or hi is None:
            continue
        position_arr = np.asarray(position, dtype=np.float64).reshape(3)
        standoff = float(np.linalg.norm(position_arr - focus_arr))
        if not np.isfinite(standoff) or not (float(lo) < standoff < float(hi)):
            continue
        viewpoint = tuple(float(v) for v in (focus_arr + standoff * outward_arr))
        cost = float(np.linalg.norm(position_arr - np.asarray(viewpoint, dtype=np.float64)))
        eligible.append((cost, str(camera_id or ""), role, camera_id, viewpoint, serves))
    return eligible


def _contact_observation_hint(
    measurement: ContactPatchMeasurement, proposal: AffordanceProposal, entity_id: str, views: Sequence[Any],
) -> ReobservationHint:
    focus = measurement.focus_world or proposal.grasp_xyz_m
    movable, role, camera_id = summarize_camera_repositioning(views)
    viewpoint = None
    alternatives: tuple[AlternativeViewpoint, ...] = ()
    cause = measurement.missing[0]
    if cause == "measured_contact_span_missing":
        advice = "Observe the distance between the opposing contact faces."
    elif measurement.outward_world is None:
        advice = "Capture a calibrated view that identifies the target surface at the proposed contact."
    else:
        advice = ("Resolve the competing surface owners at the indicated contact face."
                  if cause.endswith("competing_owner") else "Observe the indicated contact face from its exposed side.")
        # Every unresolved face is a candidate observation, so a driver that cannot reach the
        # indicated one can still observe the opposing face instead.
        faces = measurement.unresolved_faces or ((cause, tuple(focus), tuple(measurement.outward_world)),)
        candidates = [
            candidate
            for face_cause, face_focus, face_outward in faces
            for candidate in _depth_eligible_reobservation_views(views, face_focus, face_outward, face_cause)
        ]
        ranked = sorted(candidates, key=lambda candidate: (candidate[0], candidate[1], candidate[5] or ""))
        if ranked:
            _, _, role, camera_id, viewpoint, served_cause = ranked[0]
            cause = served_cause or cause
            alternatives = tuple(
                AlternativeViewpoint(camera_id=c[3], camera_role=c[2], viewpoint_xyz_m=c[4], reposition_distance_m=c[0],
                                     look_at_xyz_m=tuple(float(v) for v in np.asarray(focus, dtype=np.float64).reshape(3)),
                                     frame="world", serves=c[5])
                for c in ranked[1:5]
            )
            advice += (" EvidenceScene does not certify reachability or IK; choose among the alternatives you can "
                       "reach.")
        else:
            # Naming a camera that cannot observe the face would advertise an unusable move.
            role = camera_id = None
            if movable:
                advice = (f"{advice} No repositionable calibrated camera is within depth range of the indicated "
                          "contact face.")
    return ReobservationHint(
        missing_evidence=measurement.missing, target_entity_id=entity_id, region_id=None,
        recommended_camera_role=role, recommended_camera_id=camera_id, recommended_viewpoint_xyz_m=viewpoint,
        camera_repositioning_supported=movable, reason=advice, unknown_cause=cause, unobserved_centroid_xyz_m=focus,
        alternatives=alternatives,
    )


def _owned_array(
    clearance_field: Any | None,
    field_version: int | None,
    entity_id: str,
    *,
    points: bool,
) -> np.ndarray | None:
    if clearance_field is None:
        return None
    getter = (
        clearance_field.snapshot_entity_surface_points
        if points
        else clearance_field.snapshot_entity_voxel_keys
    )
    try:
        mapping: Mapping[str, Any] = getter(field_version)
    except (KeyError, TypeError, ValueError):
        return None
    raw = mapping.get(str(entity_id)) if mapping is not None else None
    if raw is None:
        return None
    arr = np.asarray(raw)
    if arr.size == 0:
        return None
    return np.array(arr, copy=True)
