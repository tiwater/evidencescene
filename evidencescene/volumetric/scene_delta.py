"""Occlusion-honest pre -> post volumetric SceneStateDiff computation."""

from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.volumetric.geometry_ops import (
    _evaluate_obb_ray_visibility,
    _is_anonymous_entity_id,
)
from evidencescene.volumetric.graph_types import (
    DELTA_CLASSES,
    CalibratedViewAdapter,
    ObjectState3D,
    ObjectStateDelta,
    OrientedBox3D,
    SceneStateDiff,
    _cursor_to_dict,
    _lab_similarity,
)


def _symmetric_obb_rotation_deg(obb_a: OrientedBox3D, obb_b: OrientedBox3D) -> float:
    """Compute minimal rotation angle (deg) accounting for 180-deg and square 90-deg XY OBB symmetry."""
    Ra = obb_a.rotation_matrix()
    Rb = obb_b.rotation_matrix()
    asp_a = max(obb_a.extents_xyz_m[0], obb_a.extents_xyz_m[1]) / max(min(obb_a.extents_xyz_m[0], obb_a.extents_xyz_m[1]), 1e-6)
    asp_b = max(obb_b.extents_xyz_m[0], obb_b.extents_xyz_m[1]) / max(min(obb_b.extents_xyz_m[0], obb_b.extents_xyz_m[1]), 1e-6)
    sym_mats = [np.eye(3), np.diag([-1.0, -1.0, 1.0])]
    if asp_a <= 1.22 and asp_b <= 1.22:
        # Near-square footprint has 90-degree rotational axis ambiguity under discrete pixel sampling
        sym_mats.extend(
            [
                np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
                np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            ]
        )
    best_deg = 180.0
    for S in sym_mats:
        dR = Ra.T @ (Rb @ S)
        tr = float(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))
        ang = float(math.degrees(math.acos(tr)))
        if ang < best_deg:
            best_deg = ang
    return best_deg



def compute_scene_delta(
    before_states: Mapping[str, ObjectState3D],
    after_states: Mapping[str, ObjectState3D],
    *,
    before_cursor: Any,
    after_cursor: Any,
    before_edges: Sequence[VolumetricRelationEdge] = (),
    after_edges: Sequence[VolumetricRelationEdge] = (),
    after_views: Sequence[CalibratedViewAdapter] | None = None,
    entity_ids: Sequence[str] | None = None,
    translation_threshold_m: float = 0.012,
    rotation_threshold_deg: float = 8.0,
    lift_threshold_m: float = 0.015,
) -> SceneStateDiff:
    """Compute evidence-gated ``pre -> post`` volumetric ``SceneStateDiff``.

    Mandatory occlusion honesty: any entity occluded, masked, or out-of-FOV in ``after``
    (or lacking positive ``observed_free`` ray confirmation when absent) MUST report
    ``delta_class="occluded_unknown"`` and is NEVER misclassified as disappeared.
    """
    t0 = time.perf_counter()
    if entity_ids is not None:
        target_ids = list(dict.fromkeys(str(eid) for eid in entity_ids))
    else:
        target_ids = sorted(set(before_states.keys()) | set(after_states.keys()))

    deltas: dict[str, ObjectStateDelta] = {}
    changed_ids: list[str] = []
    unobserved_ids: list[str] = []

    for eid in target_ids:
        b = before_states.get(eid)
        a = after_states.get(eid)

        # Case 1: Appeared in `after`
        if b is None and a is not None:
            if a.visibility in ("verified", "partial"):
                deltas[eid] = ObjectStateDelta(
                    entity_id=eid,
                    before_cursor=before_cursor,
                    after_cursor=after_cursor,
                    delta_class="appeared",
                    translation_xyz_m=None,
                    translation_norm_m=None,
                    rotation_angle_deg=None,
                    tilt_change_deg=None,
                    height_p50_delta_m=None,
                    support_added=a.supported_by,
                    support_removed=(),
                    containment_added=a.contained_in,
                    containment_removed=(),
                    before_visibility="unknown",
                    after_visibility=a.visibility,
                    reason="entity_appeared_in_after_snapshot",
                )
                changed_ids.append(eid)
            else:
                deltas[eid] = ObjectStateDelta(
                    entity_id=eid,
                    before_cursor=before_cursor,
                    after_cursor=after_cursor,
                    delta_class="occluded_unknown",
                    translation_xyz_m=None,
                    translation_norm_m=None,
                    rotation_angle_deg=None,
                    tilt_change_deg=None,
                    height_p50_delta_m=None,
                    support_added=(),
                    support_removed=(),
                    containment_added=(),
                    containment_removed=(),
                    before_visibility="unknown",
                    after_visibility=a.visibility,
                    reason="entity_unobserved_in_after_snapshot",
                )
                unobserved_ids.append(eid)
            continue

        # Case 2: Present in `before`, absent from `after` -> MUST verify observed_free rays!
        if b is not None and a is None:
            if after_views is not None:
                ray_status, ray_info = _evaluate_obb_ray_visibility(b.obb, after_views)
            else:
                # Without calibrated after_views, cannot fabricate observed_free unless already absent in verified build!
                ray_status, ray_info = ("unknown", {"reason": "no_after_views_supplied"})

            if ray_status == "observed_free":
                deltas[eid] = ObjectStateDelta(
                    entity_id=eid,
                    before_cursor=before_cursor,
                    after_cursor=after_cursor,
                    delta_class="disappeared_observed_free",
                    translation_xyz_m=None,
                    translation_norm_m=None,
                    rotation_angle_deg=None,
                    tilt_change_deg=None,
                    height_p50_delta_m=None,
                    support_added=(),
                    support_removed=b.supported_by,
                    containment_added=(),
                    containment_removed=b.contained_in,
                    before_visibility=b.visibility,
                    after_visibility="unknown",
                    reason="prior_obb_positively_carved_observed_free",
                    metrics=ray_info,
                )
                changed_ids.append(eid)
            else:
                mapped_vis = "occluded" if ray_status in ("occluded", "masked") else ("out_of_fov" if ray_status == "out_of_fov" else "unknown")
                deltas[eid] = ObjectStateDelta(
                    entity_id=eid,
                    before_cursor=before_cursor,
                    after_cursor=after_cursor,
                    delta_class="occluded_unknown",
                    translation_xyz_m=None,
                    translation_norm_m=None,
                    rotation_angle_deg=None,
                    tilt_change_deg=None,
                    height_p50_delta_m=None,
                    support_added=(),
                    support_removed=(),
                    containment_added=(),
                    containment_removed=(),
                    before_visibility=b.visibility,
                    after_visibility=mapped_vis,
                    reason=f"absent_entity_not_observed_free:{ray_status}",
                    metrics=ray_info,
                )
                unobserved_ids.append(eid)
            continue

        if b is None and a is None:
            deltas[eid] = ObjectStateDelta(
                entity_id=eid,
                before_cursor=before_cursor,
                after_cursor=after_cursor,
                delta_class="unknown",
                translation_xyz_m=None,
                translation_norm_m=None,
                rotation_angle_deg=None,
                tilt_change_deg=None,
                height_p50_delta_m=None,
                support_added=(),
                support_removed=(),
                containment_added=(),
                containment_removed=(),
                before_visibility="unknown",
                after_visibility="unknown",
                reason="entity_absent_in_before_and_after",
            )
            unobserved_ids.append(eid)
            continue

        assert b is not None and a is not None

        # Case 3: Unobserved / occluded / out-of-FOV in either `before` or `after` -> MANDATORY `occluded_unknown`!
        if b.visibility not in ("verified", "partial") or a.visibility not in ("verified", "partial"):
            deltas[eid] = ObjectStateDelta(
                entity_id=eid,
                before_cursor=before_cursor,
                after_cursor=after_cursor,
                delta_class="occluded_unknown",
                translation_xyz_m=None,
                translation_norm_m=None,
                rotation_angle_deg=None,
                tilt_change_deg=None,
                height_p50_delta_m=None,
                support_added=(),
                support_removed=(),
                containment_added=(),
                containment_removed=(),
                before_visibility=b.visibility,
                after_visibility=a.visibility,
                reason=f"entity_unobserved_before_{b.visibility}_after_{a.visibility}",
                metrics=dict(a.metrics),
            )
            unobserved_ids.append(eid)
            continue

        # Case 4: Both `before` and `after` are visibly verified -> compute geometric & relational delta
        t_vec = a.obb.center_array() - b.obb.center_array()
        t_norm = float(np.linalg.norm(t_vec))
        rot_deg = _symmetric_obb_rotation_deg(b.obb, a.obb)
        tilt_a = math.degrees(math.asin(float(np.clip(a.obb.up_alignment_cos, 0.0, 1.0))))
        tilt_b = math.degrees(math.asin(float(np.clip(b.obb.up_alignment_cos, 0.0, 1.0))))
        ext_a_s = sorted(a.obb.extents_xyz_m)
        ext_b_s = sorted(b.obb.extents_xyz_m)
        well_conditioned_3d_axis = (
            (ext_a_s[2] / max(ext_a_s[1], 1e-6)) >= 1.65
            and (ext_b_s[2] / max(ext_b_s[1], 1e-6)) >= 1.65
        )
        tilt_delta = abs(tilt_a - tilt_b) if well_conditioned_3d_axis else 0.0
        h_delta = float(a.height.z_p50_m - b.height.z_p50_m)

        b_sup, a_sup = set(b.supported_by), set(a.supported_by)
        b_con, a_con = set(b.contained_in), set(a.contained_in)
        sup_added = tuple(sorted(a_sup - b_sup))
        sup_removed = tuple(sorted(b_sup - a_sup))
        con_added = tuple(sorted(a_con - b_con))
        con_removed = tuple(sorted(b_con - a_con))

        moved_t = t_norm >= float(translation_threshold_m)
        moved_r = rot_deg >= float(rotation_threshold_deg) or tilt_delta >= float(rotation_threshold_deg)

        if con_added:
            d_class = "placed_in"
            reason = f"contained_in_added:{','.join(con_added)}"
        elif con_removed:
            d_class = "removed_from"
            reason = f"contained_in_removed:{','.join(con_removed)}"
        elif h_delta >= float(lift_threshold_m) and not a.supported_by:
            d_class = "lifted"
            reason = "entity_lifted_above_support"
        elif sup_added and (sup_removed or moved_t):
            d_class = "placed_on"
            reason = f"supported_by_changed:{','.join(sup_added)}"
        elif moved_t and moved_r:
            d_class = "translated_and_rotated"
            reason = "entity_translated_and_rotated"
        elif moved_t:
            d_class = "translated"
            reason = "entity_translated"
        elif moved_r:
            d_class = "rotated"
            reason = "entity_rotated"
        else:
            d_class = "stationary"
            reason = "entity_verified_stationary"

        deltas[eid] = ObjectStateDelta(
            entity_id=eid,
            before_cursor=before_cursor,
            after_cursor=after_cursor,
            delta_class=d_class,
            translation_xyz_m=(float(t_vec[0]), float(t_vec[1]), float(t_vec[2])),
            translation_norm_m=t_norm,
            rotation_angle_deg=rot_deg,
            tilt_change_deg=tilt_delta,
            height_p50_delta_m=h_delta,
            support_added=sup_added,
            support_removed=sup_removed,
            containment_added=con_added,
            containment_removed=con_removed,
            before_visibility=b.visibility,
            after_visibility=a.visibility,
            reason=reason,
        )
        if d_class != "stationary":
            changed_ids.append(eid)

    # Edge-level diff across support & containment relations
    def _edge_key(e: VolumetricRelationEdge) -> tuple[str, str, str]:
        return (e.subject_id, e.object_id, e.relation)

    b_sup_edges = {_edge_key(e): e for e in before_edges if e.relation == "supported_by"}
    a_sup_edges = {_edge_key(e): e for e in after_edges if e.relation == "supported_by"}
    b_con_edges = {_edge_key(e): e for e in before_edges if e.relation == "contained_in"}
    a_con_edges = {_edge_key(e): e for e in after_edges if e.relation == "contained_in"}

    sup_e_added = tuple(e for k, e in a_sup_edges.items() if k not in b_sup_edges)
    sup_e_removed = tuple(e for k, e in b_sup_edges.items() if k not in a_sup_edges)
    con_e_added = tuple(e for k, e in a_con_edges.items() if k not in b_con_edges)
    con_e_removed = tuple(e for k, e in b_con_edges.items() if k not in a_con_edges)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SceneStateDiff(
        before_cursor=before_cursor,
        after_cursor=after_cursor,
        entity_deltas=deltas,
        changed_entity_ids=tuple(changed_ids),
        unobserved_entity_ids=tuple(unobserved_ids),
        support_edges_added=sup_e_added,
        support_edges_removed=sup_e_removed,
        containment_edges_added=con_e_added,
        containment_edges_removed=con_e_removed,
        latency_ms=elapsed_ms,
    )

