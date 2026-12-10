"""Register certified affordance candidates so a later clearance query can bind them.

Records live on the cursor-keyed aux registry of ``SceneStore``. The wire receipt
carries only ``candidate_id``; voxel keys stay in-process and are never sent by the client.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from typing import Any, Mapping

import numpy as np

from evidencescene.affordance.types import (
    AffordanceProposal,
    AffordanceQueryVerdict,
    compute_contact_candidate_id,
)


def register_certified_contact_candidates(
    store: Any,
    verdict: Any,
    *,
    entity_id: str,
    finger_thickness_m: float,
    finger_pad_length_m: float,
    pad_width_m: float,
    open_jaw_span_m: float | None,
    support_plane_z_m: float | None,
    clearance_field: Any | None,
    clearance_field_version: int | None,
) -> AffordanceQueryVerdict:
    """Retain every candidate whose approach clearance is ``clear`` at ``verdict.scene_cursor``."""
    if not isinstance(verdict, AffordanceQueryVerdict) or not verdict.proposals:
        return verdict
    voxel_keys = _owned_array(clearance_field, clearance_field_version, entity_id, points=False)
    surface_pts = _owned_array(clearance_field, clearance_field_version, entity_id, points=True)
    sup_z = float(support_plane_z_m) if support_plane_z_m is not None else None
    records: dict[str, dict[str, Any]] = {}
    proposals = list(verdict.proposals)
    for i, proposal in enumerate(proposals):
        if not isinstance(proposal, AffordanceProposal):
            continue
        approach = proposal.approach_clearance
        if approach is None or str(getattr(approach, "decision", "")) != "clear":
            continue
        if proposal.grasp_pose_4x4 is None or proposal.pregrasp_pose_4x4 is None:
            continue
        cid = proposal.candidate_id or compute_contact_candidate_id(verdict.scene_cursor, entity_id, proposal)
        rec: dict[str, Any] = {
            "candidate_id": cid,
            "entity_id": str(entity_id),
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
        if open_jaw_span_m is not None:
            rec["open_jaw_span_m"] = float(open_jaw_span_m)
        # The same grasp pose can be certified for different jaw geometries.
        # Bind every scalar used to reconstruct the contact envelope into its id.
        encoded = json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=False)
        cid = hashlib.sha256(encoded.encode()).hexdigest()
        rec["candidate_id"] = cid
        proposals[i] = replace(proposal, candidate_id=cid)
        if voxel_keys is not None:
            rec["reconstructed_target_voxel_keys"] = voxel_keys
        if surface_pts is not None:
            rec["reconstructed_target_surface_pts_w"] = surface_pts
        records[cid] = rec
    if records:
        store.register_contact_candidates(verdict.scene_cursor, records)
    return replace(verdict, proposals=tuple(proposals))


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
