"""Register certified affordance candidates so a later clearance query can bind them.

Records live on the cursor-keyed aux registry of ``SceneStore``. The wire receipt
carries only ``candidate_id``; voxel keys stay in-process and are never sent by the client.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from typing import Any, Callable, Mapping

import numpy as np

from evidencescene.affordance.types import (
    AffordanceProposal,
    AffordanceQueryVerdict,
    compute_contact_candidate_id,
)
from evidencescene.protocol.queries import SweptPathQuery
from evidencescene.spatial_relations.types import ReobservationHint
from evidencescene.volumetric.clearance_primitives import _pack_voxel_keys
from evidencescene.volumetric.terminal_contact_clearance import measured_contact_patch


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
) -> AffordanceQueryVerdict:
    """Publish the highest-ranked candidates that pass the cursor-bound terminal sweep."""
    if not isinstance(verdict, AffordanceQueryVerdict) or not verdict.proposals or verdict.decision != "ready":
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
    unresolved_records = {}
    certified: list[AffordanceProposal] = []
    proposals = list(verdict.proposals)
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
        if opening is not None:
            rec["open_jaw_span_m"] = float(opening)
        # The same grasp pose can be certified for different jaw geometries.
        # Bind every scalar used to reconstruct the contact envelope into its id.
        patch = np.empty(0, dtype=np.int64)
        if surface_pts is not None and voxel_keys is not None:
            patch = measured_contact_patch(
                rec, surface_pts, foreign_keys, clearance_field.voxel_size_m, jaw_pad_calibration,
            )
        encoded = json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=False)
        cid = hashlib.sha256(encoded.encode() + patch.astype("<i8").tobytes()).hexdigest()
        rec["candidate_id"] = cid
        rec["contact_patch_voxel_keys"] = patch
        rec["reconstructed_target_voxel_keys"] = voxel_keys
        rec["reconstructed_target_surface_pts_w"] = surface_pts
        sweep = check_terminal(rec) if len(patch) else None
        if sweep and sweep["status"] == "clear":
            records[cid] = rec
            certified.append(replace(
                proposal, candidate_id=cid, suggested_open_jaw_width_m=opening or proposal.suggested_open_jaw_width_m,
            ))
            if len(certified) >= max_candidates:
                break
            continue
        decision = sweep["status"] if sweep else "unknown"
        reason = sweep["reason"] if sweep else (
            "contact_region_unresolved" if not len(patch) else "tool_geometry_unavailable"
        )
        sweep_hint = (sweep or {}).get("reobservation_hint") or {}
        missing = tuple(sweep_hint.get("missing_evidence") or (reason,)) if decision == "unknown" else ()
        advice = ("Supply calibrated tool geometry." if reason == "tool_geometry_unavailable" else
                  "Observe the target from a view that distinguishes each intended contact surface.")
        hint = ReobservationHint(
            missing_evidence=missing, target_entity_id=entity_id, region_id=None,
            recommended_camera_role=sweep_hint.get("recommended_camera_role"),
            recommended_camera_id=sweep_hint.get("recommended_camera_id"),
            recommended_viewpoint_xyz_m=sweep_hint.get("recommended_viewpoint_xyz_m"),
            reason=sweep_hint.get("reason") or advice,
            unknown_cause=(sweep or {}).get("unknown_cause") or reason,
            unobserved_centroid_xyz_m=sweep_hint.get("unobserved_centroid_xyz_m") or proposal.grasp_xyz_m,
        ) if missing else None
        checked = replace(
            approach, decision=decision, reason=reason,
            max_safe_distance_m=float(sweep["safe_travel_distance_m"]) if sweep else 0.0,
            first_obstacle_xyz_m=sweep.get("first_blocking_xyz_m") if sweep else None,
            missing_evidence=missing, reobservation_hint=hint,
            unknown_cause=sweep.get("unknown_cause") if sweep else reason,
        )
        if reason == "contact_region_unresolved":
            # Retain the geometry for diagnostic replay, without any permission to exclude.
            rec["decision"] = "unknown"
            rec["contact_patch_voxel_keys"] = ()
            unresolved_records[cid] = rec
        proposals[i] = replace(
            proposal, candidate_id=cid, reason=reason, approach_clearance=checked,
            suggested_open_jaw_width_m=opening or proposal.suggested_open_jaw_width_m,
        )
    if records:
        store.register_contact_candidates(verdict.scene_cursor, records)
        return replace(verdict, proposals=tuple(certified), approach_clearance=certified[0].approach_clearance,
                       reason=f"{certified[0].affordance_type}_affordance_certified")
    # A blocked candidate cannot rule out another candidate whose contact is unobserved.
    proposals.sort(key=lambda p: getattr(p.approach_clearance, "decision", None) == "blocked")
    retained = {p.candidate_id: unresolved_records[p.candidate_id] for p in proposals[:max_candidates]
                if p.candidate_id in unresolved_records}
    store.register_contact_candidates(verdict.scene_cursor, retained)
    best = proposals[0].approach_clearance
    decision = "blocked" if best and best.decision == "blocked" else "unknown"
    reason = best.reason if best and best.decision == decision else "contact_region_unresolved"
    return replace(verdict, decision=decision, reason=reason, proposals=tuple(proposals[:max_candidates]),
                   approach_clearance=best, missing_evidence=best.missing_evidence if best else (reason,),
                   reobservation_hint=best.reobservation_hint if best else verdict.reobservation_hint)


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
