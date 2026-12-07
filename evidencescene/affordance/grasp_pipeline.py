"""Entity affordance query orchestrator coordinating part detectors, grasp modes, and 6-DoF pipeline."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.affordance.grasp_6dof import (
    _enrich_and_rank_proposals,
    _evaluate_6dof_finger_pads_world,
    _resolve_empty_grasp_verdict,
    _synthesize_planar_push_proposal,
    _synthesize_reach_aware_6dof_proposals,
    _synthesize_rim_pinch_proposals,
)
from evidencescene.affordance.parts import (
    detect_hollow_rim_geometry,
    detect_protruding_handle_geometry,
    detect_tapered_neck_geometry,
    estimate_local_surface_normal_3d,
)
from evidencescene.affordance.specs import ObjectAffordanceSpec, check_prior_consistency
from evidencescene.affordance.types import (
    GRASP_FRAME_CONVENTION,
    AffordanceProposal,
    AffordanceQueryVerdict,
    GraspRejectionTracker,
    HollowRimGeometry3D,
    PriorConsistencyVerdict,
    ProtrudingHandleGeometry3D,
    TaperedNeckGeometry3D,
)
from evidencescene.spatial_relations import (
    ApproachClearanceVerdict,
    EntityGeometry3D,
    MeasuredAffordanceAnchor,
    ReobservationHint,
    SupportingObservation,
    reconstruct_entity_geometry_from_rgbd,
)
from evidencescene.spatial_state import SceneCursor


_CANONICAL_INTENTS = frozenset({
    "grasp",
    "grasp_rim",
    "grasp_handle",
    "pour",
    "transport",
    "transport_liquid",
    "use",
    "rotate_control",
    "press_control",
    "planar_push",
})

_EXACT_INTENT_ALIASES: dict[str, str] = {
    "turn": "rotate_control",
    "rotate": "rotate_control",
    "twist": "rotate_control",
    "dial": "rotate_control",
    "knob": "rotate_control",
    "turn_knob": "rotate_control",
    "rotate_knob": "rotate_control",
    "rotate_dial": "rotate_control",
    "turn_dial": "rotate_control",
    "press": "press_control",
    "push": "press_control",
    "click": "press_control",
    "tap": "press_control",
    "toggle": "press_control",
    "press_button": "press_control",
    "push_button": "press_control",
    "toggle_switch": "press_control",
    "planar_push": "planar_push",
    "push_object": "planar_push",
    "slide": "planar_push",
    "nudge": "planar_push",
    "shove": "planar_push",
    "pull": "grasp_handle",
    "pull_open": "grasp_handle",
    "pull_drawer": "grasp_handle",
    "pull_door": "grasp_handle",
    "rim": "grasp_rim",
    "rim_pinch": "grasp_rim",
    "pinch_rim": "grasp_rim",
    "grab_rim": "grasp_rim",
    "hold_rim": "grasp_rim",
    "lip": "grasp_rim",
    "grasp_lip": "grasp_rim",
    "handle": "grasp_handle",
    "handle_radial": "grasp_handle",
    "handle_grasp": "grasp_handle",
    "pinch_handle": "grasp_handle",
    "grab_handle": "grasp_handle",
    "hold_handle": "grasp_handle",
    "mug_handle": "grasp_handle",
    "cup_handle": "grasp_handle",
    "pick": "grasp",
    "pick_up": "grasp",
    "pickup": "grasp",
    "pinch": "grasp",
    "grab": "grasp",
    "hold": "grasp",
    "lift": "grasp",
    "carry": "transport",
    "move": "grasp",
    "relocate": "grasp",
    "fetch": "grasp",
    "take": "grasp",
    "grip": "grasp",
    "thin_edge_pinch": "grasp",
    "edge_pinch": "grasp",
    "pinch_edge": "grasp",
    "spherical_deep_wrap": "grasp",
    "body_grasp": "grasp",
    "grasp_body": "grasp",
    "grasp_neck": "grasp",
    "neck_pinch": "grasp",
}


def canonicalize_affordance_intent(intent: str | None) -> str:
    """Deterministically canonicalize alias and natural-language affordance intents (es-e1p).

    Preserves all canonical intent tokens (``grasp``, ``grasp_rim``, ``grasp_handle``,
    ``pour``, ``transport``, ``transport_liquid``, ``use``, ``rotate_control``, ``press_control``)
    while normalizing common aliases and free-text grasp/control phrases into canonical tokens.
    """
    raw_norm = str(intent if intent is not None else "").strip().lower()
    if not raw_norm:
        return "grasp"
    if raw_norm in _CANONICAL_INTENTS:
        return raw_norm
    alias = _EXACT_INTENT_ALIASES.get(raw_norm)
    if alias is not None:
        return alias
    tokens = tuple(re.findall(r"[a-z0-9]+", raw_norm))
    if not tokens:
        return "grasp"
    tok_set = set(tokens)
    has_handle = bool(tok_set & {"handle", "handles"})
    has_rim = bool(tok_set & {"rim", "rims", "lip", "brim"})
    has_grasp_verb = bool(
        tok_set
        & {
            "grasp",
            "pick",
            "pickup",
            "pinch",
            "grab",
            "hold",
            "lift",
            "take",
            "fetch",
            "grip",
            "seize",
            "catch",
            "wrap",
            "straddle",
            "scoop",
            "retrieve",
            "relocate",
            "carry",
            "nest",
            "stack",
            "hang",
            "insert",
        }
    )
    if "liquid" in tok_set and bool(tok_set & {"transport", "carry", "move"}):
        return "transport_liquid"
    if tok_set & {"pour", "pouring"}:
        return "pour"
    if has_handle and not has_rim:
        return "grasp_handle"
    if has_rim and not has_handle:
        return "grasp_rim"
    if has_handle and has_rim:
        return "grasp"
    if (tok_set & {"knob", "dial", "knobs", "dials"}) or (
        bool(tok_set & {"turn", "rotate", "twist", "unscrew"}) and not has_grasp_verb
    ):
        return "rotate_control"
    if tok_set & {"slide", "nudge", "shove"}:
        return "planar_push"
    if tok_set & {"pull", "pulling"} and not has_rim:
        return "grasp_handle"
    if (tok_set & {"button", "switch", "buttons", "switches"}) or (
        bool(tok_set & {"press", "push", "click", "tap", "toggle"}) and not has_grasp_verb
    ):
        return "press_control"
    if tok_set & {"transport", "carry"}:
        return "transport"
    return "grasp"


def _estimate_mask_base_contact(
    views: Sequence[Any],
    entity_mask_by_camera: Mapping[str, np.ndarray] | None,
    support_z: float,
) -> list[dict[str, Any]]:
    """Project each masked camera's bottom-contact band onto the support plane for parallax cone validation (es-q56)."""
    if not entity_mask_by_camera or not views:
        return []
    views_by_id = {str(getattr(v, "camera_id", "")): v for v in views}
    estimates: list[dict[str, Any]] = []
    for cid, raw_m in entity_mask_by_camera.items():
        view = views_by_id.get(str(cid))
        if view is None or not hasattr(view, "project_pixels_to_z_plane_xy"):
            continue
        m_arr = np.asarray(raw_m, dtype=bool)
        if m_arr.shape != view.depth_m.shape:
            continue
        vs_all, us_all = np.nonzero(m_arr)
        if len(vs_all) < 12:
            continue
        v_min, v_max = int(vs_all.min()), int(vs_all.max())
        bot_band = max(2, int(round(0.10 * max(1, v_max - v_min))))
        bot_sel = vs_all >= (v_max - bot_band)
        vs_b, us_b = vs_all[bot_sel], us_all[bot_sel]
        # Respect elevated shelves/stacked objects when bottom mask pixels carry valid elevated depth
        z_contact = float(support_z)
        valid_m = view.effective_valid_mask()
        bot_valid = valid_m[vs_b, us_b]
        if int(np.count_nonzero(bot_valid)) >= 6:
            pts_bv = view.backproject_pixels(vs_b[bot_valid], us_b[bot_valid])
            if len(pts_bv) >= 6:
                z_b_med = float(np.percentile(pts_bv[:, 2], 25.0))
                if z_b_med > float(support_z) + 0.035:
                    z_contact = z_b_med
        bot_xy = view.project_pixels_to_z_plane_xy(vs_b, us_b, z_contact)
        if len(bot_xy) < 2:
            continue
        base_xy = np.median(bot_xy, axis=0)
        base_width = float(math.hypot(float(np.ptp(bot_xy[:, 0])), float(np.ptp(bot_xy[:, 1]))))
        # Estimate implied vertical height above base_xy from the top 5% silhouette pixels
        top_band = max(1, int(round(0.05 * max(1, v_max - v_min))))
        top_sel = vs_all <= (v_min + top_band)
        u_top = float(np.median(us_all[top_sel]))
        v_top = float(np.median(vs_all[top_sel]))
        o_w, d_top_arr = view.pixel_rays_world(np.array([v_top]), np.array([u_top]))
        h_implied = 0.0
        if len(d_top_arr) == 1:
            d_top = d_top_arr[0]
            h_sq = float(d_top[0] * d_top[0] + d_top[1] * d_top[1])
            if h_sq > 1e-6:
                t_h = float(((base_xy[0] - o_w[0]) * d_top[0] + (base_xy[1] - o_w[1]) * d_top[1]) / h_sq)
                if t_h > 0.04:
                    h_implied = max(0.0, float(o_w[2] + t_h * d_top[2]) - z_contact)
        cam_vec = base_xy - o_w[:2]
        cam_dist_xy = float(np.linalg.norm(cam_vec))
        view_dir_xy = (cam_vec / cam_dist_xy) if cam_dist_xy > 1e-4 else np.array([0.0, 0.0], dtype=np.float64)
        estimates.append(
            {
                "camera_id": str(cid),
                "base_xy": base_xy,
                "base_width_m": base_width,
                "z_contact_m": z_contact,
                "h_implied_m": h_implied,
                "view_dir_xy": view_dir_xy,
                "cam_dist_xy_m": cam_dist_xy,
            }
        )
    return estimates


def _validate_standing_mask_base_cone(
    estimates: Sequence[Mapping[str, Any]],
    geom: EntityGeometry3D,
) -> dict[str, Any] | None:
    """Return mismatch details if reconstructed 3D cluster sits outside the calibrated mask base-to-top cone."""
    if not estimates:
        return None
    bx0, bx1, by0, by1 = (float(v) for v in geom.bounds_xyz_m[:4])
    ctr_xy = (
        np.array([float(geom.base_contact_xy_m[0]), float(geom.base_contact_xy_m[1])], dtype=np.float64)
        if geom.base_contact_xy_m is not None
        else np.array([float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])], dtype=np.float64)
    )
    any_consistent = False
    worst_mismatch: dict[str, Any] | None = None
    for est in estimates:
        base_xy = est["base_xy"]
        base_w = float(est["base_width_m"])
        view_dir = est["view_dir_xy"]
        dx_gap = max(0.0, bx0 - float(base_xy[0]), float(base_xy[0]) - bx1)
        dy_gap = max(0.0, by0 - float(base_xy[1]), float(base_xy[1]) - by1)
        min_gap = float(math.hypot(dx_gap, dy_gap))
        delta_xy = ctr_xy - base_xy
        ctr_dist = float(np.linalg.norm(delta_xy))
        along_ray = float(np.dot(delta_xy, view_dir))
        r_base = max(0.035, 0.5 * base_w)
        behind_mismatch = (
            float(est["cam_dist_xy_m"]) >= 0.08
            and along_ray > max(0.045, r_base + 0.025)
            and min_gap > max(0.035, 0.5 * base_w + 0.015)
        )
        far_cone_mismatch = min_gap > max(0.065, r_base + 0.035) and ctr_dist > max(0.075, r_base + 0.045)
        if behind_mismatch or far_cone_mismatch:
            if worst_mismatch is None or min_gap > float(worst_mismatch["min_gap_m"]):
                worst_mismatch = {
                    "camera_id": est["camera_id"],
                    "base_xy": base_xy,
                    "z_contact_m": float(est["z_contact_m"]),
                    "h_implied_m": float(est["h_implied_m"]),
                    "min_gap_m": min_gap,
                    "ctr_dist_m": ctr_dist,
                    "along_ray_m": along_ray,
                }
        else:
            any_consistent = True
    if worst_mismatch is not None and not any_consistent:
        return worst_mismatch
    return None


def run_entity_affordance_query(
    self,
    entity_id: str,
    *,
    intent: str = "grasp",
    prior_label_or_spec_id: str | None = None,
    prior_spec: ObjectAffordanceSpec | None = None,
    enforce_prior_consistency: bool = True,
    avoid_parts: Sequence[str] = (),
    part_regions_3d: Mapping[str, np.ndarray] | None = None,
    external_part_scores: Mapping[str, float] | None = None,
    cursor: SceneCursor | None = None,
    seed_world_xyz_m: tuple[float, float, float] | None = None,
    decision_ns: int | None = None,
    decision_clock_id: str | None = None,
    maximum_age_ns: int | None = None,
    max_jaw_width_m: float | None = None,
    finger_thickness_m: float = 0.015,
    min_grasp_depth_m: float = 0.012,
    min_support_clearance_m: float = 0.018,
    approach_height_m: float = 0.085,
    check_neighbor_clearance: bool = True,
    clearance_field: Any | None = None,
    clearance_field_version: int | None = None,
    robot_link_capsules_world: Sequence[Any] | None = None,
    entity_mask_by_camera: Mapping[str, np.ndarray] | None = None,
    entity_obb: Any | None = None,
    support_plane_z_m: float | None = None,
    publish_anchors: bool = True,
    use_merged_region_memory: bool = True,
    parallax_correction: bool = True,
    base_xy_m: Sequence[float] | None = None,
    r_vertical_max_m: float | None = None,
    preferred_reach_range_m: Sequence[float] | None = None,
    max_approach_tilt_rad: float = 0.0,
    open_jaw_span_m: float | None = None,
    finger_pad_length_m: float = 0.045,
    wrist_to_tcp_m: float = 0.125,
    push_target_xy_m: Sequence[float] | None = None,
) -> AffordanceQueryVerdict:
    """Synthesize evidence-grounded 3D affordance proposals for ``entity_id``.

    Layered Route-A + Route-B-compatible contract:
    1. **Class-agnostic 3D geometry (Route A)** extracts hollow rims, protruding
       handles, tapered necks, and solid graspable bodies directly from RGB-D
       heightfields — working even for unknown/novel objects.
    2. **Dataset-derived catalog prior** validates physical dimensions (strict
       conflict gate for low-variance classes; non-blocking advisory for
       high-variance classes) and contributes default ``avoid_parts`` & intent ranking.
    3. **Route-B hooks** (``avoid_parts``, ``part_regions_3d``, ``external_part_scores``)
       let callers or future learned 3D affordance backends forbid specific parts
       (e.g., ``avoid_parts=("rim", "interior")`` on a water-filled mug to force
       ``grasp_handle``) or supply external 3D part point clouds while preserving
       identical table-clearance & approach-corridor safety guarantees.
    """
    canonical_intent = canonicalize_affordance_intent(intent)
    intent_metrics: dict[str, Any] = {
        "intent": str(intent),
        "canonical_intent": canonical_intent,
    }
    rec, ephemeral_fallback_metrics = self.evaluator._resolve_depth_aligned_record(cursor)
    empty_prior = PriorConsistencyVerdict(status="no_prior", spec_id=None, inferred_pose_state="unknown")
    if rec is None:
        cur = self.evaluator.store.snapshot().cursor
        return AffordanceQueryVerdict(
            decision="unavailable",
            entity_id=entity_id,
            intent=intent,
            entity_geometry=None,
            hollow_rim=None,
            prior_consistency=empty_prior,
            proposals=(),
            approach_clearance=None,
            scene_cursor=cur,
            supporting_observations=(),
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status="unknown",
            reason="no_published_scene_revision",
            missing_evidence=("scene_observation",),
            metrics=dict(intent_metrics),
        )

    active_cams = list(rec.views.keys())
    supporting = tuple(rec.supporting[c] for c in active_cams)
    fresh_status, fresh_missing, fresh_metrics = self.evaluator._check_freshness(
        rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
    )
    if fresh_status != "fresh":
        return AffordanceQueryVerdict(
            decision="unknown",
            entity_id=entity_id,
            intent=intent,
            entity_geometry=None,
            hollow_rim=None,
            prior_consistency=empty_prior,
            proposals=(),
            approach_clearance=None,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="observation_not_fresh_for_affordance_query",
            missing_evidence=tuple(fresh_missing),
            metrics={**fresh_metrics, **intent_metrics},
        )

    self.evaluator._verify_registered_depths(rec, active_cams)

    # Resolve 3D seed
    raw_seed = seed_world_xyz_m
    if raw_seed is None:
        if entity_id not in self.evaluator._bound_entities:
            snap_rec = self.evaluator.store.snapshot_at(rec.cursor)
            st_p1 = (
                snap_rec.entity_states_3d.get(entity_id)
                if snap_rec is not None and snap_rec.entity_states_3d
                else None
            )
            p1_vis = getattr(st_p1, "visibility", "unknown") if st_p1 is not None else "unknown"
            p1_mem_ok = (
                use_merged_region_memory
                and st_p1 is not None
                and p1_vis == "occluded"
                and hasattr(st_p1, "obb")
                and self.evaluator.find_merged_region_memory_for_point(
                    st_p1.obb.center_xyz_m,
                    target_cursor=rec.cursor,
                    live_views=rec.views,
                )
                is not None
            )
            if (
                st_p1 is not None
                and (p1_vis in ("verified", "partial") or p1_mem_ok)
                and hasattr(st_p1, "obb")
            ):
                raw_seed = tuple(float(v) for v in st_p1.obb.center_xyz_m)
            else:
                return AffordanceQueryVerdict(
                    decision="unknown",
                    entity_id=entity_id,
                    intent=intent,
                    entity_geometry=None,
                    hollow_rim=None,
                    prior_consistency=empty_prior,
                    proposals=(),
                    approach_clearance=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="entity_not_bound_and_no_seed_provided",
                    missing_evidence=(f"entity_binding:{entity_id}",),
                    metrics={**fresh_metrics, **intent_metrics},
                )
        else:
            b_status, b_reason, _, _, b_xyz, _ = self.evaluator._evaluate_bound_entity(rec, entity_id)
            if b_status != "stationary" or b_xyz is None:
                bound = self.evaluator._bound_entities[entity_id]
                if (
                    use_merged_region_memory
                    and b_status in ("occluded", "out_of_fov", "unknown")
                    and self.evaluator.find_merged_region_memory_for_point(
                        bound.world_xyz_m,
                        target_cursor=rec.cursor,
                        live_views=rec.views,
                    )
                    is not None
                ):
                    raw_seed = tuple(float(v) for v in bound.world_xyz_m)
                else:
                    return AffordanceQueryVerdict(
                        decision="unknown",
                        entity_id=entity_id,
                        intent=intent,
                        entity_geometry=None,
                        hollow_rim=None,
                        prior_consistency=empty_prior,
                        proposals=(),
                        approach_clearance=None,
                        scene_cursor=rec.cursor,
                        supporting_observations=supporting,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        freshness_status=fresh_status,
                        reason=f"bound_entity_not_stationary:{b_status}:{b_reason}",
                        missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                        reobservation_hint=ReobservationHint(
                            missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                            target_entity_id=entity_id,
                            region_id=None,
                            recommended_camera_role="mobile",
                            recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                            recommended_viewpoint_xyz_m=(bound.world_xyz_m[0], bound.world_xyz_m[1], bound.world_xyz_m[2] + 0.22),
                            reason="Re-observe target entity surface before synthesizing affordances.",
                        ),
                        metrics={**fresh_metrics, **intent_metrics},
                    )
            else:
                raw_seed = b_xyz

    primary_cam = self.evaluator._select_primary_camera(rec)
    ctx = self.evaluator._resolve_pillar1_entity_and_support(
        rec,
        entity_id,
        raw_seed,
        cursor_supplied=bool(cursor is not None or ephemeral_fallback_metrics),
        explicit_entity_obb=entity_obb,
        explicit_support_plane_z_m=support_plane_z_m,
    )
    support_z = float(ctx["support_z"])
    resolved_obb = ctx["entity_obb"]
    exclude_obbs = ctx["exclude_obbs"]
    recon_views, merged_region_id = self.evaluator.augment_views_with_region_memory(
        list(rec.views.values()),
        raw_seed,
        target_cursor=rec.cursor,
        live_views=rec.views,
        use_merged_region_memory=use_merged_region_memory,
    )
    isolation_metrics = {
        "support_z_m": round(support_z, 5),
        "support_z_source": ctx["support_z_source"],
        "pillar1_entity_id": ctx["pillar1_entity_id"],
        "obb_source": ctx["obb_source"],
        "used_entity_mask": bool(entity_mask_by_camera),
        "used_entity_obb": resolved_obb is not None,
        "used_merged_region_memory": merged_region_id is not None,
        "merged_region_id": merged_region_id,
        **ephemeral_fallback_metrics,
    }

    eff_robot_caps = self.evaluator._resolve_effective_robot_capsules(robot_link_capsules_world)
    pitch = 0.003
    eff_search_r = 0.14
    if resolved_obb is not None and hasattr(resolved_obb, "extents_xyz_m"):
        obb_xy_span = max(float(resolved_obb.extents_xyz_m[0]), float(resolved_obb.extents_xyz_m[1]))
        eff_search_r = max(0.14, min(0.32, 0.65 * obb_xy_span + 0.05))
    geom, (zmax, obs, entity_mask, gx0, gy0) = reconstruct_entity_geometry_from_rgbd(
        recon_views,
        entity_id=entity_id,
        seed_world_xyz_m=raw_seed,
        support_plane_z_m=support_z,
        search_radius_m=eff_search_r,
        pitch_m=pitch,
        entity_mask_by_camera=entity_mask_by_camera,
        entity_obb=resolved_obb,
        exclude_obbs=exclude_obbs,
        robot_link_capsules_world=eff_robot_caps or None,
    )
    # If an unboxed wide vessel (e.g. 25 cm bowl) hit the default 0.14 m crop border, widen once automatically
    if (
        geom is not None
        and eff_search_r < 0.24
        and max(float(geom.major_length_m), float(geom.minor_width_m)) >= 0.21
    ):
        w_geom, w_grid = reconstruct_entity_geometry_from_rgbd(
            recon_views,
            entity_id=entity_id,
            seed_world_xyz_m=raw_seed,
            support_plane_z_m=support_z,
            search_radius_m=0.26,
            pitch_m=pitch,
            entity_mask_by_camera=entity_mask_by_camera,
            entity_obb=resolved_obb,
            exclude_obbs=exclude_obbs,
            robot_link_capsules_world=eff_robot_caps or None,
        )
        if w_geom is not None:
            geom, (zmax, obs, entity_mask, gx0, gy0) = w_geom, w_grid
    mask_base_estimates = _estimate_mask_base_contact(recon_views, entity_mask_by_camera, support_z)
    if geom is None:
        if mask_base_estimates:
            b0 = mask_base_estimates[0]["base_xy"]
            hint_xyz = (
                float(b0[0]),
                float(b0[1]),
                float(mask_base_estimates[0]["z_contact_m"]) + max(0.28, float(mask_base_estimates[0]["h_implied_m"]) + 0.16),
            )
        else:
            hint_xyz = (float(raw_seed[0]), float(raw_seed[1]), float(raw_seed[2]) + 0.25)
        return AffordanceQueryVerdict(
            decision="unknown",
            entity_id=entity_id,
            intent=intent,
            entity_geometry=None,
            hollow_rim=None,
            prior_consistency=empty_prior,
            proposals=(),
            approach_clearance=None,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="entity_3d_geometry_not_reconstructible",
            missing_evidence=(f"entity_3d_depth:{entity_id}",),
            reobservation_hint=ReobservationHint(
                missing_evidence=(f"entity_3d_depth:{entity_id}",),
                target_entity_id=entity_id,
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=hint_xyz,
                reason="Sparse or missing 3D depth prevented entity geometry reconstruction; move a mobile/wrist camera closer to observe the target object.",
            ),
            metrics={**fresh_metrics, **isolation_metrics, **intent_metrics},
        )

    # Standing-object sparse-stereo parallax cone validation (es-q56):
    # Never certify decision="ready" in empty air outside the calibrated 2D mask base-to-top cone!
    if parallax_correction and mask_base_estimates:
        cone_mismatch = _validate_standing_mask_base_cone(mask_base_estimates, geom)
        if cone_mismatch is not None:
            b_xy = cone_mismatch["base_xy"]
            z_ct = float(cone_mismatch["z_contact_m"])
            h_imp = float(cone_mismatch["h_implied_m"])
            return AffordanceQueryVerdict(
                decision="unknown",
                entity_id=entity_id,
                intent=intent,
                entity_geometry=geom,
                hollow_rim=None,
                prior_consistency=empty_prior,
                proposals=(),
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="standing_object_parallax_mask_base_mismatch",
                missing_evidence=(f"entity_3d_base_depth:{entity_id}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"entity_3d_base_depth:{entity_id}",),
                    target_entity_id=entity_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        float(b_xy[0]),
                        float(b_xy[1]),
                        float(z_ct + max(0.28, h_imp + 0.16)),
                    ),
                    reason="Reconstructed 3D cluster is displaced outside the calibrated 2D mask base-to-top cone (sparse-stereo parallax mismatch); re-observe from a closer or more overhead viewpoint.",
                ),
                metrics={
                    **fresh_metrics,
                    **isolation_metrics,
                    **intent_metrics,
                    "parallax_mask_cone_consistent": False,
                    "mask_base_contact_xy_m": [round(float(b_xy[0]), 5), round(float(b_xy[1]), 5)],
                    "mask_base_to_cluster_gap_m": round(float(cone_mismatch["min_gap_m"]), 5),
                    "mask_base_to_centroid_dist_m": round(float(cone_mismatch["ctr_dist_m"]), 5),
                    "mask_implied_height_m": round(h_imp, 5),
                },
            )
        b0 = mask_base_estimates[0]["base_xy"]
        isolation_metrics["parallax_mask_cone_consistent"] = True
        isolation_metrics["mask_base_contact_xy_m"] = [round(float(b0[0]), 5), round(float(b0[1]), 5)]

    hollow = detect_hollow_rim_geometry(
        zmax, entity_mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=support_z
    )
    handle = detect_protruding_handle_geometry(
        zmax, entity_mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=support_z, hollow_rim=hollow
    )
    neck = detect_tapered_neck_geometry(
        zmax, entity_mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=support_z
    )
    spec = prior_spec if prior_spec is not None else self.registry.resolve(prior_label_or_spec_id or entity_id)
    prior_verdict = check_prior_consistency(geom, spec, hollow_rim=hollow)

    # Physical contradiction gate: measured 3D dimensions disagree with a strict object prior!
    if enforce_prior_consistency and prior_verdict.status == "conflict":
        return AffordanceQueryVerdict(
            decision="unknown",
            entity_id=entity_id,
            intent=intent,
            entity_geometry=geom,
            hollow_rim=hollow,
            prior_consistency=prior_verdict,
            proposals=(),
            approach_clearance=None,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=f"measured_geometry_conflicts_with_claimed_object_prior:{';'.join(prior_verdict.conflicts)}",
            missing_evidence=("closeup_identity_reverification",),
            reobservation_hint=ReobservationHint(
                missing_evidence=("closeup_identity_reverification",),
                target_entity_id=entity_id,
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=(
                    geom.top_centroid_xyz_m[0],
                    geom.top_centroid_xyz_m[1],
                    geom.top_z_m + 0.18,
                ),
                reason="Measured 3D dimensions contradict claimed object category; inspect close-up to re-verify identity before grasping.",
            ),
            metrics={**fresh_metrics, **prior_verdict.metrics, **isolation_metrics, **intent_metrics},
            protruding_handle=handle,
            tapered_neck=neck,
        )

    # Merge forbidden parts from caller (e.g. liquid-filled cup -> avoid "rim", "interior") + dataset prior (e.g. knife -> avoid "blade")
    blocked_parts = {str(p).strip().lower() for p in avoid_parts if str(p).strip()}
    if spec is not None:
        blocked_parts.update(spec.avoid_parts)
    ext_scores = {str(k).strip().lower(): float(v) for k, v in (external_part_scores or {}).items()}
    ext_regions = {str(k).strip().lower(): np.asarray(v, dtype=np.float64) for k, v in (part_regions_3d or {}).items()}

    # Collect 3D points of forbidden Route-B regions (if provided) so we reject grasps too close to dangerous parts (e.g. knife blade)
    forbidden_pts_list = [
        pts.reshape(-1, 3) for pname, pts in ext_regions.items() if pname in blocked_parts and pts.size >= 3
    ]
    forbidden_pts = np.vstack(forbidden_pts_list) if forbidden_pts_list else np.zeros((0, 3), dtype=np.float64)

    def _near_forbidden(xyz: tuple[float, float, float], min_dist_m: float = 0.025) -> bool:
        if len(forbidden_pts) == 0:
            return False
        d = float(np.min(np.linalg.norm(forbidden_pts - np.asarray(xyz, dtype=np.float64), axis=1)))
        return d < min_dist_m

    non_entity_obs = obs & (~entity_mask) & (zmax > support_z + 0.015)
    obs_ix, obs_iy = np.where(non_entity_obs)
    obs_xy = (
        np.column_stack([gx0 + (obs_ix + 0.5) * pitch, gy0 + (obs_iy + 0.5) * pitch])
        if len(obs_ix) > 0
        else np.zeros((0, 2), dtype=np.float64)
    )

    strict_jaw_gate = (max_jaw_width_m is not None) or (open_jaw_span_m is not None)
    eff_max_jaw_m = (
        float(max_jaw_width_m)
        if max_jaw_width_m is not None
        else (float(open_jaw_span_m) if open_jaw_span_m is not None else 0.085)
    )
    eff_min_depth_m = max(0.004, float(min_grasp_depth_m))
    saw_jaw_width_overflow = False

    proposals: list[AffordanceProposal] = []
    best_approach: ApproachClearanceVerdict | None = None
    intent_norm = canonical_intent

    # 0a. Pure-3D planar push back-face contact (when intent="planar_push" or push_target_xy_m supplied)
    if intent_norm == "planar_push" or (push_target_xy_m is not None and intent_norm in ("press_control", "grasp", "use")):
        push_prop, push_app = _synthesize_planar_push_proposal(
            evaluator=self.evaluator,
            rec=rec,
            geom=geom,
            entity_mask=entity_mask,
            gx0=gx0,
            gy0=gy0,
            pitch=pitch,
            support_z=support_z,
            min_support_clearance_m=min_support_clearance_m,
            approach_height_m=approach_height_m,
            push_target_xy_m=push_target_xy_m,
            near_forbidden=_near_forbidden,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            robot_link_capsules_world=eff_robot_caps,
        )
        if push_prop is not None:
            proposals.append(push_prop)
            if best_approach is None and push_app is not None:
                best_approach = push_app

    # 0. Precision functional controls from Route-B part_regions_3d (knobs/dials & buttons/switches)
    knob_key = next((k for k in ("knob", "dial") if k in ext_regions and k not in blocked_parts and ext_regions[k].size >= 3), None)
    if knob_key is not None and intent_norm in ("rotate_control", "use", "grasp"):
        k_pts = ext_regions[knob_key].reshape(-1, 3)
        kx, ky, kz = float(np.median(k_pts[:, 0])), float(np.median(k_pts[:, 1])), float(np.percentile(k_pts[:, 2], 80))
        if not _near_forbidden((kx, ky, kz)):
            span_xy = float(np.clip(np.hypot(np.ptp(k_pts[:, 0]), np.ptp(k_pts[:, 1])), 0.015, eff_max_jaw_m))
            safe_z = max(kz - 0.008, support_z + 0.008)
            pre_xyz = (kx, ky, float(kz + approach_height_m))
            app = self.evaluator.assess_approach_clearance(
                pre_xyz,
                (kx, ky, float(kz + 0.025)),
                cursor=rec.cursor,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                maximum_age_ns=maximum_age_ns,
                corridor_radius_m=0.015,
                step_m=0.020,
                safety_margin_m=0.010,
                robot_link_capsules_world=eff_robot_caps,
            )
            if app.decision == "clear":
                if best_approach is None:
                    best_approach = app
                proposals.append(
                    AffordanceProposal(
                        affordance_type="rotate_control",
                        target_part=knob_key,
                        approach_mode="top_down",
                        grasp_xyz_m=(kx, ky, safe_z),
                        safe_top_reference_xyz_m=(kx, ky, float(safe_z + 0.008)),
                        pregrasp_xyz_m=pre_xyz,
                        jaw_yaw_rad=0.0,
                        required_jaw_width_m=float(min(eff_max_jaw_m, span_xy + 0.015)),
                        clearance_m=0.05,
                        table_clearance_m=float(safe_z - support_z),
                        score=float(0.40 + ext_scores.get(knob_key, 0.0) * 0.20),
                        reason="external_part_region_rotary_knob_certified",
                        entity_center_xy_m=(kx, ky),
                        grasp_offset_from_center_xy_m=(0.0, 0.0),
                        grasp_mode="control",
                        approach_axis_xyz=(0.0, 0.0, -1.0),
                        top_surface_z_m=float(max(kz, safe_z)),
                        pinch_z_m=float(safe_z),
                        grasp_depth_below_top_m=round(max(0.0, float(max(kz, safe_z)) - float(safe_z)), 6),
                    )
                )

    btn_key = next((k for k in ("button", "switch") if k in ext_regions and k not in blocked_parts and ext_regions[k].size >= 3), None)
    if btn_key is not None and intent_norm in ("press_control", "use"):
        b_pts = ext_regions[btn_key].reshape(-1, 3)
        bx, by, bz = float(np.median(b_pts[:, 0])), float(np.median(b_pts[:, 1])), float(np.median(b_pts[:, 2]))
        if not _near_forbidden((bx, by, bz)):
            n3 = estimate_local_surface_normal_3d(
                list(rec.views.values()),
                (bx, by, bz),
                rec.views[primary_cam].camera_position_m,
                radius_m=0.045,
            ) or (0.0, 0.0, 1.0)
            pre_xyz = (float(bx + 0.07 * n3[0]), float(by + 0.07 * n3[1]), float(bz + 0.07 * n3[2]))
            app = self.evaluator.assess_approach_clearance(
                pre_xyz,
                (float(bx + 0.015 * n3[0]), float(by + 0.015 * n3[1]), float(bz + 0.015 * n3[2])),
                cursor=rec.cursor,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                maximum_age_ns=maximum_age_ns,
                corridor_radius_m=0.015,
                step_m=0.020,
                safety_margin_m=0.010,
                robot_link_capsules_world=eff_robot_caps,
            )
            if app.decision == "clear":
                if best_approach is None:
                    best_approach = app
                proposals.append(
                    AffordanceProposal(
                        affordance_type="press_control",
                        target_part=btn_key,
                        approach_mode="front_normal",
                        grasp_xyz_m=(bx, by, bz),
                        safe_top_reference_xyz_m=(bx, by, bz),
                        pregrasp_xyz_m=pre_xyz,
                        jaw_yaw_rad=float(np.arctan2(n3[1], n3[0])),
                        required_jaw_width_m=0.0,
                        clearance_m=0.05,
                        table_clearance_m=float(bz - support_z),
                        score=float(0.40 + ext_scores.get(btn_key, 0.0) * 0.20),
                        reason="external_part_region_push_button_certified",
                        entity_center_xy_m=(bx, by),
                        grasp_offset_from_center_xy_m=(0.0, 0.0),
                        grasp_mode="control",
                        approach_axis_xyz=(-float(n3[0]), -float(n3[1]), -float(n3[2])),
                        top_surface_z_m=float(bz),
                        pinch_z_m=float(bz),
                        grasp_depth_below_top_m=0.0,
                    )
                )

    # 1. Protruding handle grasp (class-agnostic 3D geometry OR Route-B "handle" region)
    if "handle" not in blocked_parts and intent_norm in ("grasp", "grasp_handle", "pour", "transport", "transport_liquid", "use"):
        h_xyz: tuple[float, float, float] | None = None
        h_dir: tuple[float, float] = (1.0, 0.0)
        h_width = 0.020
        h_center_xy = (float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1]))
        h_reason = "protruding_handle_3d_grasp_certified"

        if "handle" in ext_regions and ext_regions["handle"].size >= 3:
            h_pts = ext_regions["handle"].reshape(-1, 3)
            h_xyz = (float(np.median(h_pts[:, 0])), float(np.median(h_pts[:, 1])), float(np.percentile(h_pts[:, 2], 75)))
            dv = np.array([h_xyz[0] - h_center_xy[0], h_xyz[1] - h_center_xy[1]], dtype=np.float64)
            dn = float(np.linalg.norm(dv))
            if dn > 1e-4:
                h_dir = (float(dv[0] / dn), float(dv[1] / dn))
            h_reason = "external_part_region_handle_grasp_certified"
        elif handle is not None and handle.is_detected:
            h_xyz = handle.handle_center_xyz_m
            h_dir = handle.handle_direction_xy
            h_width = handle.handle_width_m
            h_center_xy = handle.core_center_xy_m

        if h_xyz is not None and not _near_forbidden(h_xyz):
            h_req_jaw = float(h_width + 0.012)
            if strict_jaw_gate and h_req_jaw > eff_max_jaw_m:
                saw_jaw_width_overflow = True
            else:
                safe_z = max(h_xyz[2] - max(0.012, eff_min_depth_m), support_z + min_support_clearance_m)
                t_clr = safe_z - support_z
                pre_xyz = (h_xyz[0], h_xyz[1], float(h_xyz[2] + approach_height_m))
                app = self.evaluator.assess_approach_clearance(
                    pre_xyz,
                    (h_xyz[0], h_xyz[1], float(h_xyz[2] + 0.018)),
                    cursor=rec.cursor,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    corridor_radius_m=0.018,
                    step_m=0.020,
                    safety_margin_m=0.012,
                    robot_link_capsules_world=eff_robot_caps,
                )
                if app.decision == "clear":
                    if best_approach is None:
                        best_approach = app
                    h_yaw = float(np.arctan2(h_dir[1], h_dir[0]))
                    p_xy = np.array([h_xyz[0], h_xyz[1]], dtype=np.float64)
                    out_clr = (
                        float(np.min(np.linalg.norm(obs_xy - p_xy, axis=1))) - 0.5 * finger_thickness_m
                        if len(obs_xy) > 0
                        else 0.10
                    )
                    base_score = max(0.01, float(out_clr))
                    ext_handle = "handle" in ext_regions and ext_regions["handle"].size >= 3
                    if intent_norm in ("pour", "transport_liquid", "grasp_handle", "use") or "rim" in blocked_parts or ext_handle:
                        intent_boost = 0.25
                    elif spec is not None and not spec.has_handle:
                        intent_boost = -0.05
                    else:
                        intent_boost = 0.05
                    ext_boost = ext_scores.get("handle", 0.0) * 0.20
                    proposals.append(
                        AffordanceProposal(
                            affordance_type="grasp_handle",
                            target_part="handle",
                            approach_mode="side_radial",
                            grasp_xyz_m=(float(h_xyz[0]), float(h_xyz[1]), float(safe_z)),
                            safe_top_reference_xyz_m=(float(h_xyz[0]), float(h_xyz[1]), float(safe_z + 0.012)),
                            pregrasp_xyz_m=pre_xyz,
                            jaw_yaw_rad=h_yaw,
                            required_jaw_width_m=float(min(eff_max_jaw_m, h_width + 0.022)),
                            clearance_m=float(out_clr),
                            table_clearance_m=float(t_clr),
                            score=float(base_score + intent_boost + ext_boost),
                            reason=h_reason,
                            entity_center_xy_m=h_center_xy,
                            grasp_offset_from_center_xy_m=(float(h_xyz[0] - h_center_xy[0]), float(h_xyz[1] - h_center_xy[1])),
                            grasp_mode="handle_radial",
                            approach_axis_xyz=(0.0, 0.0, -1.0),
                            top_surface_z_m=float(max(h_xyz[2], safe_z)),
                            pinch_z_m=float(safe_z),
                            grasp_depth_below_top_m=round(max(0.0, float(max(h_xyz[2], safe_z)) - float(safe_z)), 6),
                        )
                    )

    # 2. Hollow-vessel thin-wall rim-pinch 6-DoF grasps (class-agnostic 3D hollow detection, es-s9w)
    use_rim = bool((spec is not None and spec.is_hollow) or (hollow is not None and hollow.is_hollow))
    if use_rim and hollow is not None and "rim" not in blocked_parts and intent_norm in ("grasp", "grasp_rim", "transport"):
        rim_props, best_approach, rim_jaw_overflow = _synthesize_rim_pinch_proposals(
            evaluator=self.evaluator,
            rec=rec,
            hollow=hollow,
            entity_mask=entity_mask,
            zmax=zmax,
            obs=obs,
            obs_xy=obs_xy,
            gx0=gx0,
            gy0=gy0,
            pitch=pitch,
            support_z=support_z,
            eff_min_depth_m=eff_min_depth_m,
            min_support_clearance_m=min_support_clearance_m,
            eff_max_jaw_m=eff_max_jaw_m,
            strict_jaw_gate=strict_jaw_gate,
            open_jaw_span_m=open_jaw_span_m,
            finger_thickness_m=finger_thickness_m,
            finger_pad_length_m=finger_pad_length_m,
            approach_height_m=approach_height_m,
            base_xy_m=base_xy_m,
            r_vertical_max_m=r_vertical_max_m,
            preferred_reach_range_m=(
                (float(preferred_reach_range_m[0]), float(preferred_reach_range_m[1]))
                if preferred_reach_range_m is not None
                else None
            ),
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            ext_scores=ext_scores,
            near_forbidden=_near_forbidden,
            best_approach=best_approach,
            robot_link_capsules_world=eff_robot_caps,
        )
        if rim_jaw_overflow:
            saw_jaw_width_overflow = True
        else:
            proposals.extend(rim_props)

    # 3. Thin-edge pinch (forks, utensils, flat boards) & Spherical deep wrap (fruits, compact convex objects)
    is_hollow_active = bool(hollow is not None and hollow.is_hollow and "rim" not in blocked_parts)
    is_tapered = bool((neck is not None and neck.is_tapered) or (spec is not None and spec.archetype == "tapered_bottle"))
    aspect_xy = float(geom.major_length_m) / max(float(geom.minor_width_m), 1e-3)
    is_thin_or_flat = (
        not is_hollow_active
        and not is_tapered
        and (
            float(geom.height_m) <= 0.030
            or (float(geom.height_m) <= 0.038 and aspect_xy >= 2.0)
        )
    )
    # Detect domed/rounded compact fruit-like object directly from the measured 3D heightfield
    is_spherical_convex = False
    if (
        not is_hollow_active
        and not is_tapered
        and not is_thin_or_flat
        and 0.032 <= float(geom.height_m) <= 0.140
        and aspect_xy <= 1.48
    ):
        e_ix, e_iy = np.where(entity_mask)
        if len(e_ix) >= 12:
            e_xs = gx0 + (e_ix + 0.5) * pitch
            e_ys = gy0 + (e_iy + 0.5) * pitch
            e_zs = zmax[e_ix, e_iy]
            r_dist = np.hypot(e_xs - float(geom.centroid_xyz_m[0]), e_ys - float(geom.centroid_xyz_m[1]))
            r_max = max(1e-4, float(np.percentile(r_dist, 95)))
            inner_z = e_zs[r_dist <= 0.45 * r_max]
            outer_z = e_zs[r_dist >= 0.72 * r_max]
            domed = bool(
                len(inner_z) >= 3
                and len(outer_z) >= 4
                and (float(np.median(inner_z)) - float(np.median(outer_z))) >= 0.004
            )
            hw_ratio = float(geom.height_m) / max(float(geom.minor_width_m), 1e-3)
            is_spherical_convex = domed or (0.62 <= hw_ratio <= 1.38 and aspect_xy <= 1.30)

    # 3a. Thin-edge pinch synthesis (forks, knives, thin ~80 mm boards)
    if is_thin_or_flat and "body" not in blocked_parts and intent_norm in ("grasp", "transport", "use"):
        req_thin_w = float(geom.minor_width_m + 0.006)
        if strict_jaw_gate and req_thin_w > eff_max_jaw_m:
            # Check if thin board is elevated above support plane enough for a side-edge vertical straddle
            elev_clr = float(geom.base_z_m - support_z)
            if elev_clr >= (finger_thickness_m + 0.005) and (float(geom.height_m) + 0.008) <= eff_max_jaw_m:
                cx_t, cy_t = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
                minor_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
                ux, uy = math.cos(minor_yaw), math.sin(minor_yaw)
                edge_x = cx_t + 0.5 * float(geom.minor_width_m) * ux
                edge_y = cy_t + 0.5 * float(geom.minor_width_m) * uy
                edge_z = float(0.5 * (geom.base_z_m + geom.top_z_m))
                if not _near_forbidden((edge_x, edge_y, edge_z)):
                    pre_xyz = (float(edge_x + approach_height_m * ux), float(edge_y + approach_height_m * uy), edge_z)
                    proposals.append(
                        AffordanceProposal(
                            affordance_type="grasp_body",
                            target_part="body",
                            approach_mode="side_radial",
                            grasp_xyz_m=(edge_x, edge_y, edge_z),
                            safe_top_reference_xyz_m=(edge_x, edge_y, float(geom.top_z_m)),
                            pregrasp_xyz_m=pre_xyz,
                            jaw_yaw_rad=minor_yaw,
                            required_jaw_width_m=float(min(eff_max_jaw_m, geom.height_m + 0.012)),
                            clearance_m=float(elev_clr),
                            table_clearance_m=float(edge_z - support_z),
                            score=float(0.14 + ext_scores.get("body", 0.0) * 0.20),
                            reason="thin_edge_side_straddle_certified",
                            entity_center_xy_m=(cx_t, cy_t),
                            grasp_offset_from_center_xy_m=(float(edge_x - cx_t), float(edge_y - cy_t)),
                            grasp_mode="thin_edge_pinch",
                            approach_axis_xyz=(-ux, -uy, 0.0),
                            top_surface_z_m=float(max(geom.top_z_m, edge_z)),
                            pinch_z_m=float(edge_z),
                            grasp_depth_below_top_m=round(max(0.0, float(max(geom.top_z_m, edge_z)) - float(edge_z)), 6),
                        )
                    )
            else:
                saw_jaw_width_overflow = True
        else:
            cx_t, cy_t = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
            minor_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
            # For thin forks/utensils resting on a table, engage down to half-height (clamped safely above table)
            thin_table_floor = min(float(min_support_clearance_m), max(0.004, 0.35 * float(geom.height_m)))
            safe_z = max(float(geom.top_z_m) - max(eff_min_depth_m, 0.55 * float(geom.height_m)), support_z + thin_table_floor)
            safe_z = min(safe_z, float(geom.top_z_m) - 0.002) if float(geom.height_m) > 0.004 else float(geom.top_z_m)
            pre_xyz = (cx_t, cy_t, float(geom.top_z_m + approach_height_m))
            if not _near_forbidden((cx_t, cy_t, safe_z)):
                app = self.evaluator.assess_approach_clearance(
                    pre_xyz,
                    (cx_t, cy_t, float(geom.top_z_m + 0.015)),
                    cursor=rec.cursor,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    corridor_radius_m=0.018,
                    step_m=0.020,
                    safety_margin_m=0.010,
                    robot_link_capsules_world=eff_robot_caps,
                )
                if app.decision == "clear":
                    if best_approach is None:
                        best_approach = app
                    for yaw_off_deg in (0.0, 15.0, -15.0):
                        cand_yaw = float(minor_yaw + math.radians(yaw_off_deg))
                        ux, uy = math.cos(cand_yaw), math.sin(cand_yaw)
                        half_span = 0.5 * float(geom.minor_width_m) + 0.5 * finger_thickness_m + 0.004
                        p_pos = np.array([cx_t + half_span * ux, cy_t + half_span * uy], dtype=np.float64)
                        p_neg = np.array([cx_t - half_span * ux, cy_t - half_span * uy], dtype=np.float64)
                        if len(obs_xy) > 0:
                            clr_l = float(np.min(np.linalg.norm(obs_xy - p_pos, axis=1))) - 0.5 * finger_thickness_m
                            clr_r = float(np.min(np.linalg.norm(obs_xy - p_neg, axis=1))) - 0.5 * finger_thickness_m
                            jaw_clr = min(clr_l, clr_r)
                        else:
                            jaw_clr = 0.10
                        if jaw_clr < 0.003:
                            continue
                        yaw_pen = 0.0 if yaw_off_deg == 0.0 else 0.015
                        proposals.append(
                            AffordanceProposal(
                                affordance_type="grasp_body",
                                target_part="body",
                                approach_mode="top_down",
                                grasp_xyz_m=(cx_t, cy_t, float(safe_z)),
                                safe_top_reference_xyz_m=(cx_t, cy_t, float(geom.top_z_m)),
                                pregrasp_xyz_m=pre_xyz,
                                jaw_yaw_rad=cand_yaw,
                                required_jaw_width_m=float(min(eff_max_jaw_m, geom.minor_width_m + 0.012)),
                                clearance_m=float(jaw_clr),
                                table_clearance_m=float(safe_z - support_z),
                                score=float(jaw_clr + 0.12 - yaw_pen + ext_scores.get("body", 0.0) * 0.20),
                                reason="thin_edge_pinch_certified",
                                entity_center_xy_m=(cx_t, cy_t),
                                grasp_offset_from_center_xy_m=(0.0, 0.0),
                                grasp_mode="thin_edge_pinch",
                                approach_axis_xyz=(0.0, 0.0, -1.0),
                                top_surface_z_m=float(max(geom.top_z_m, safe_z)),
                                pinch_z_m=float(safe_z),
                                grasp_depth_below_top_m=round(max(0.0, float(max(geom.top_z_m, safe_z)) - float(safe_z)), 6),
                                base_contact_xy_m=geom.base_contact_xy_m,
                                standing_axis_xyz=geom.standing_axis_xyz,
                                parallax_corrected=False,
                            )
                        )

    # 3b. Spherical deep wrap synthesis (fruits, balls, compact convex objects)
    if is_spherical_convex and "body" not in blocked_parts and intent_norm in ("grasp", "transport", "use"):
        req_sph_w = float(geom.minor_width_m + 0.006)
        if strict_jaw_gate and req_sph_w > eff_max_jaw_m:
            saw_jaw_width_overflow = True
        else:
            cx_s, cy_s = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
            deep_d = max(eff_min_depth_m, 0.45 * float(geom.height_m))
            safe_z = max(float(geom.top_z_m) - deep_d, support_z + min(float(min_support_clearance_m), 0.014))
            sph_parallax = False
            if parallax_correction and geom.parallax_corrected and not (hollow is not None and hollow.is_hollow):
                from evidencescene.spatial_relations import _shaft_xy_at_z

                sh_xy = _shaft_xy_at_z(geom, safe_z)
                if sh_xy is not None:
                    cx_s, cy_s = float(sh_xy[0]), float(sh_xy[1])
                    sph_parallax = True
            pre_xyz = (cx_s, cy_s, float(geom.top_z_m + approach_height_m))
            if not _near_forbidden((cx_s, cy_s, safe_z)):
                app = self.evaluator.assess_approach_clearance(
                    pre_xyz,
                    (cx_s, cy_s, float(geom.top_z_m + 0.018)),
                    cursor=rec.cursor,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    corridor_radius_m=0.020,
                    step_m=0.020,
                    safety_margin_m=0.010,
                    robot_link_capsules_world=eff_robot_caps,
                )
                if app.decision == "clear":
                    if best_approach is None:
                        best_approach = app
                    base_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
                    for deg in (0.0, 45.0, 90.0, 135.0):
                        cand_yaw = float(base_yaw + math.radians(deg))
                        ux, uy = math.cos(cand_yaw), math.sin(cand_yaw)
                        half_span = 0.5 * float(geom.minor_width_m) + 0.5 * finger_thickness_m + 0.005
                        p_pos = np.array([cx_s + half_span * ux, cy_s + half_span * uy], dtype=np.float64)
                        p_neg = np.array([cx_s - half_span * ux, cy_s - half_span * uy], dtype=np.float64)
                        if len(obs_xy) > 0:
                            clr_l = float(np.min(np.linalg.norm(obs_xy - p_pos, axis=1))) - 0.5 * finger_thickness_m
                            clr_r = float(np.min(np.linalg.norm(obs_xy - p_neg, axis=1))) - 0.5 * finger_thickness_m
                            jaw_clr = min(clr_l, clr_r)
                        else:
                            jaw_clr = 0.10
                        if jaw_clr < 0.004:
                            continue
                        proposals.append(
                            AffordanceProposal(
                                affordance_type="grasp_body",
                                target_part="body",
                                approach_mode="top_down",
                                grasp_xyz_m=(cx_s, cy_s, float(safe_z)),
                                safe_top_reference_xyz_m=(cx_s, cy_s, float(geom.top_z_m)),
                                pregrasp_xyz_m=pre_xyz,
                                jaw_yaw_rad=cand_yaw,
                                required_jaw_width_m=float(min(eff_max_jaw_m, geom.minor_width_m + 0.015)),
                                clearance_m=float(jaw_clr),
                                table_clearance_m=float(safe_z - support_z),
                                score=float(jaw_clr + 0.08 + ext_scores.get("body", 0.0) * 0.20),
                                reason="spherical_deep_wrap_certified",
                                entity_center_xy_m=(cx_s, cy_s),
                                grasp_offset_from_center_xy_m=(0.0, 0.0),
                                grasp_mode="spherical_deep_wrap",
                                approach_axis_xyz=(0.0, 0.0, -1.0),
                                top_surface_z_m=float(max(geom.top_z_m, safe_z)),
                                pinch_z_m=float(safe_z),
                                grasp_depth_below_top_m=round(max(0.0, float(max(geom.top_z_m, safe_z)) - float(safe_z)), 6),
                                base_contact_xy_m=geom.base_contact_xy_m,
                                standing_axis_xyz=geom.standing_axis_xyz,
                                parallax_corrected=bool(sph_parallax),
                            )
                        )

    # 4. Standard solid body / tapered neck grasp via evaluator.assess_grasp_geometry
    # Skip plunging into hollow bowl centers unless rim is explicitly forbidden AND body fits inside max jaw width!
    aff_type = "grasp_neck" if is_tapered else "grasp_body"
    part_name = "neck" if is_tapered else "body"
    allow_body_candidate = (
        part_name not in blocked_parts
        and intent_norm != "planar_push"
        and not (hollow is not None and hollow.is_hollow and "rim" not in blocked_parts and proposals)
    )
    g_verdict = None
    if allow_body_candidate:
        body_span_m = float(neck.upper_width_m) if (is_tapered and neck is not None and neck.is_tapered) else float(geom.minor_width_m)
        if strict_jaw_gate and (body_span_m + 0.006) > eff_max_jaw_m:
            saw_jaw_width_overflow = True
        else:
            g_depth = max(eff_min_depth_m, 0.022 if is_tapered else 0.018)
            g_verdict = self.evaluator.assess_grasp_geometry(
                entity_id,
                cursor=rec.cursor,
                seed_world_xyz_m=raw_seed,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                maximum_age_ns=maximum_age_ns,
                max_jaw_width_m=eff_max_jaw_m,
                finger_thickness_m=finger_thickness_m,
                grasp_depth_below_top_m=g_depth,
                min_support_clearance_m=min_support_clearance_m,
                approach_height_m=approach_height_m,
                entity_mask_by_camera=entity_mask_by_camera,
                entity_obb=resolved_obb,
                support_plane_z_m=support_z,
                use_merged_region_memory=use_merged_region_memory,
                parallax_correction=parallax_correction,
                robot_link_capsules_world=eff_robot_caps,
                _precomputed_geom=(geom, (zmax, obs, entity_mask, gx0, gy0)),
            )
            if (
                g_verdict.decision == "ready"
                and g_verdict.grasp_xyz_m is not None
                and g_verdict.safe_top_reference_xyz_m is not None
                and g_verdict.pregrasp_xyz_m is not None
                and not _near_forbidden(g_verdict.grasp_xyz_m)
            ):
                if best_approach is None:
                    best_approach = g_verdict.approach_clearance
                ext_boost = ext_scores.get(part_name, 0.0) * 0.20
                g_mode = "neck_pinch" if is_tapered else "body_top_down"
                base_yaw_b = float(g_verdict.grasp_yaw_rad or 0.0)
                # Include primary jaw yaw + orthogonal yaw (if major length fits jaw) so neighbor pruning has alternates
                yaw_candidates: list[tuple[float, float]] = [(base_yaw_b, body_span_m)]
                if (not strict_jaw_gate or float(geom.major_length_m + 0.006) <= eff_max_jaw_m) and float(geom.major_length_m) <= eff_max_jaw_m:
                    yaw_candidates.append((float(base_yaw_b + 0.5 * math.pi), float(geom.major_length_m)))
                for idx_y, (cyaw, cspan) in enumerate(yaw_candidates):
                    proposals.append(
                        AffordanceProposal(
                            affordance_type=aff_type,
                            target_part=part_name,
                            approach_mode="top_down",
                            grasp_xyz_m=g_verdict.grasp_xyz_m,
                            safe_top_reference_xyz_m=g_verdict.safe_top_reference_xyz_m,
                            pregrasp_xyz_m=g_verdict.pregrasp_xyz_m,
                            jaw_yaw_rad=cyaw,
                            required_jaw_width_m=float(min(eff_max_jaw_m, cspan + 0.015)),
                            clearance_m=float(g_verdict.jaw_clearance_m or 0.0),
                            table_clearance_m=float(g_verdict.table_clearance_m or 0.0),
                            score=float((g_verdict.jaw_clearance_m or 0.0) + ext_boost - (0.01 if idx_y > 0 else 0.0)),
                            reason=g_verdict.reason,
                            entity_center_xy_m=(float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])),
                            grasp_offset_from_center_xy_m=(
                                float(g_verdict.grasp_xyz_m[0] - geom.centroid_xyz_m[0]),
                                float(g_verdict.grasp_xyz_m[1] - geom.centroid_xyz_m[1]),
                            ),
                            grasp_mode=g_mode,
                            approach_axis_xyz=(0.0, 0.0, -1.0),
                            top_surface_z_m=float(
                                max(
                                    g_verdict.entity_geometry.top_z_m
                                    if g_verdict.entity_geometry is not None
                                    else geom.top_z_m,
                                    g_verdict.grasp_xyz_m[2],
                                )
                            ),
                            pinch_z_m=float(g_verdict.grasp_xyz_m[2]),
                            grasp_depth_below_top_m=round(
                                max(
                                    0.0,
                                    float(
                                        max(
                                            g_verdict.entity_geometry.top_z_m
                                            if g_verdict.entity_geometry is not None
                                            else geom.top_z_m,
                                            g_verdict.grasp_xyz_m[2],
                                        )
                                    )
                                    - float(g_verdict.grasp_xyz_m[2]),
                                ),
                                6,
                            ),
                            base_contact_xy_m=(
                                g_verdict.base_contact_xy_m
                                if g_verdict.base_contact_xy_m is not None
                                else geom.base_contact_xy_m
                            ),
                            standing_axis_xyz=(
                                g_verdict.standing_axis_xyz
                                if g_verdict.standing_axis_xyz is not None
                                else geom.standing_axis_xyz
                            ),
                            parallax_corrected=bool(g_verdict.parallax_corrected),
                        )
                    )
            elif strict_jaw_gate and g_verdict is not None and "jaw_width" in str(g_verdict.reason).lower():
                saw_jaw_width_overflow = True

    # 4b. Reach-aware 6-DoF grasp synthesis (es-2j2)
    reach_constrained = (base_xy_m is not None) and (r_vertical_max_m is not None)
    reach_filtered_count = 0
    reach_metrics: dict[str, Any] = {"reach_constrained": bool(reach_constrained)}
    ent_r_ctr = 0.0
    r_vmax = float("inf")
    if reach_constrained:
        (
            proposals,
            best_approach,
            reach_filtered_count,
            reach_metrics,
            ent_r_ctr,
            r_vmax,
        ) = _synthesize_reach_aware_6dof_proposals(
            evaluator=self.evaluator,
            rec=rec,
            proposals=proposals,
            geom=geom,
            entity_mask=entity_mask,
            zmax=zmax,
            obs_xy=obs_xy,
            gx0=gx0,
            gy0=gy0,
            pitch=pitch,
            support_z=support_z,
            eff_min_depth_m=eff_min_depth_m,
            min_support_clearance_m=min_support_clearance_m,
            eff_max_jaw_m=eff_max_jaw_m,
            strict_jaw_gate=strict_jaw_gate,
            open_jaw_span_m=open_jaw_span_m,
            finger_thickness_m=finger_thickness_m,
            finger_pad_length_m=finger_pad_length_m,
            wrist_to_tcp_m=wrist_to_tcp_m,
            approach_height_m=approach_height_m,
            base_xy_m=base_xy_m,  # type: ignore[arg-type]
            r_vertical_max_m=r_vertical_max_m,  # type: ignore[arg-type]
            max_approach_tilt_rad=max_approach_tilt_rad,
            parallax_correction=parallax_correction,
            is_thin_or_flat=is_thin_or_flat,
            blocked_parts=blocked_parts,
            intent_norm=intent_norm,
            ext_scores=ext_scores,
            near_forbidden=_near_forbidden,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            best_approach=best_approach,
            robot_link_capsules_world=eff_robot_caps,
        )
    if preferred_reach_range_m is not None:
        reach_metrics["preferred_reach_range_m"] = [
            round(float(preferred_reach_range_m[0]), 5),
            round(float(preferred_reach_range_m[1]), 5),
        ]

    # 5. Unified 6-DoF pose enrichment, ClearanceField neighbor check, and deterministic rejection lattice
    rejections = GraspRejectionTracker()
    if saw_jaw_width_overflow:
        rejections.record("jaw_width")
    if reach_filtered_count > 0:
        rejections.record("reach_envelope", reach_filtered_count)
    proposals, clearance_checked = _enrich_and_rank_proposals(
        proposals,
        geom=geom,
        resolved_obb=resolved_obb,
        support_z=support_z,
        min_support_clearance_m=min_support_clearance_m,
        finger_thickness_m=finger_thickness_m,
        check_neighbor_clearance=check_neighbor_clearance,
        clearance_field=clearance_field,
        clearance_field_version=clearance_field_version,
        robot_link_capsules_world=eff_robot_caps or None,
        reach_constrained=reach_constrained,
        rejections=rejections,
    )
    if proposals:
        top_prop = proposals[0]
        if publish_anchors:
            self.evaluator.set_entity_affordance_anchors(
                entity_id,
                [
                    MeasuredAffordanceAnchor(
                        anchor_id=f"{entity_id}:{top_prop.affordance_type}:grasp",
                        entity_id=str(entity_id),
                        kind=str(top_prop.affordance_type),
                        world_xyz_m=top_prop.grasp_xyz_m,
                        cursor=rec.cursor,
                        metadata={"target_part": top_prop.target_part, "grasp_mode": top_prop.grasp_mode, "score": round(float(top_prop.score), 4)},
                    ),
                    MeasuredAffordanceAnchor(
                        anchor_id=f"{entity_id}:{top_prop.affordance_type}:pregrasp",
                        entity_id=str(entity_id),
                        kind=f"{top_prop.affordance_type}_approach",
                        world_xyz_m=top_prop.pregrasp_xyz_m,
                        cursor=rec.cursor,
                        metadata={"target_part": top_prop.target_part, "grasp_mode": top_prop.grasp_mode, "score": round(float(top_prop.score), 4)},
                    ),
                ],
            )
        return AffordanceQueryVerdict(
            decision="ready",
            entity_id=entity_id,
            intent=intent,
            entity_geometry=geom,
            hollow_rim=hollow,
            prior_consistency=prior_verdict,
            proposals=tuple(proposals),
            approach_clearance=best_approach,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=f"{top_prop.affordance_type}_affordance_certified",
            metrics={
                **fresh_metrics,
                **prior_verdict.metrics,
                **(g_verdict.metrics if g_verdict is not None else {}),
                **intent_metrics,
                "rim_radius_m": hollow.rim_radius_m if hollow is not None else None,
                "handle_detected": bool(handle is not None and handle.is_detected),
                "tapered_neck_detected": bool(neck is not None and neck.is_tapered),
                "avoid_parts": sorted(blocked_parts),
                "neighbor_clearance_checked": clearance_checked,
                "neighbor_blocked_count": int(rejections.neighbor_collision),
                "grasp_frame_convention": GRASP_FRAME_CONVENTION,
                "base_contact_xy_m": list(geom.base_contact_xy_m) if geom.base_contact_xy_m is not None else None,
                "standing_axis_xyz": list(geom.standing_axis_xyz) if geom.standing_axis_xyz is not None else None,
                "parallax_corrected": bool(top_prop.parallax_corrected),
                "reach_mode": top_prop.reach_mode,
                "support_clearance_m": top_prop.support_clearance_m,
                "wall_thickness_m": top_prop.wall_thickness_m,
                "rim_tangent_xyz": list(top_prop.rim_tangent_xyz) if top_prop.rim_tangent_xyz is not None else None,
                "radial_inward_normal_xyz": (
                    list(top_prop.radial_inward_normal_xyz) if top_prop.radial_inward_normal_xyz is not None else None
                ),
                "far_plane_free_space_used": bool(
                    best_approach is not None and bool(best_approach.metrics.get("far_plane_free_space_used", False))
                ),
                "fabricated_depth": False,
                **reach_metrics,
                **isolation_metrics,
                **rejections.to_metrics(),
            },
            protruding_handle=handle,
            tapered_neck=neck,
            ungraspable_exceeds_jaw_width=False,
            grasp_frame_convention=GRASP_FRAME_CONVENTION,
        )

    return _resolve_empty_grasp_verdict(
        evaluator=self.evaluator,
        rec=rec,
        entity_id=entity_id,
        intent=intent,
        geom=geom,
        hollow=hollow,
        handle=handle,
        neck=neck,
        prior_verdict=prior_verdict,
        best_approach=best_approach,
        g_verdict=g_verdict,
        supporting=supporting,
        decision_ns=decision_ns,
        decision_clock_id=decision_clock_id,
        maximum_age_ns=maximum_age_ns,
        fresh_status=fresh_status,
        fresh_metrics=fresh_metrics,
        reach_metrics=reach_metrics,
        isolation_metrics=isolation_metrics,
        blocked_parts=blocked_parts,
        strict_jaw_gate=strict_jaw_gate,
        eff_max_jaw_m=eff_max_jaw_m,
        reach_constrained=reach_constrained,
        ent_r_ctr=ent_r_ctr if reach_constrained else 0.0,
        r_vmax=r_vmax if reach_constrained else float("inf"),
        clearance_checked=clearance_checked,
        rejections=rejections,
        intent_metrics=intent_metrics,
        entity_mask=entity_mask,
        gx0=gx0,
        gy0=gy0,
        pitch=pitch,
        support_z=support_z,
        approach_height_m=approach_height_m,
        robot_link_capsules_world=eff_robot_caps,
    )
