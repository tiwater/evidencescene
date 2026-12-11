"""Entity affordance query orchestrator coordinating part detectors, grasp modes, and 6-DoF pipeline."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.affordance.grasp_6dof import (
    _enrich_and_rank_proposals,
    _resolve_empty_grasp_verdict,
    _synthesize_planar_push_proposal,
    _synthesize_reach_aware_6dof_proposals,
    _synthesize_rim_pinch_proposals,
)
from evidencescene.affordance.grasp_synthesizers import (
    _build_ready_or_unknown_grasp_verdict,
    _certify_pregrasp_tool_envelopes,
    _estimate_mask_base_contact,
    _find_fov_bounded_approach_height,
    _synthesize_control_part_proposals,
    _synthesize_thin_and_spherical_proposals,
    _validate_standing_mask_base_cone,
)
from evidencescene.affordance.parts import (
    filter_handle_contact_evidence,
    detect_hollow_rim_geometry,
    detect_protruding_handle_geometry,
    detect_tapered_neck_geometry,
)
from evidencescene.affordance.side_approach import (
    _filter_proposals_by_max_tilt,
    _synthesize_handle_proposals,
    _synthesize_horizontal_side_proposals,
)
from evidencescene.affordance.specs import ObjectAffordanceSpec, check_prior_consistency
from evidencescene.affordance.types import (
    PartContactSamples,
    GRASP_FRAME_CONVENTION,
    AffordanceProposal, jaw_aperture_fields,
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

CONTACT_MODES: frozenset[str] = frozenset({
    "auto",
    "antipodal",
    "rim_pinch",
    "handle_wrap",
    "normal_press",
    "planar_push",
})

def validate_contact_mode(contact_mode: str | None) -> str:
    """Validate a pure geometric 3D contact mode (zero task/NLP verb aliases)."""
    norm = str(contact_mode if contact_mode is not None else "auto").strip().lower()
    if not norm:
        return "auto"
    if norm not in CONTACT_MODES:
        raise ValueError(
            f"Unsupported contact_mode {contact_mode!r}; expected one of {sorted(CONTACT_MODES)}"
        )
    return norm

def run_entity_affordance_query(
    self,
    entity_id: str,
    *,
    contact_mode: str = "auto",
    max_tilt_rad: float | None = None,
    keep_upright: bool = False,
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
    tool_capsules_local: Sequence[Any] | None = None,
    part_contact_samples: PartContactSamples | None = None,
    surface_owner: tuple[str, str] | None = None,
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
    mode_norm = validate_contact_mode(contact_mode)
    if seed_world_xyz_m is not None and not np.isfinite(np.asarray(seed_world_xyz_m, dtype=np.float64).reshape(3)).all():
        raise ValueError("seed_world_xyz_m must contain 3 finite coordinates")
    if max_jaw_width_m is not None and (not math.isfinite(float(max_jaw_width_m)) or float(max_jaw_width_m) <= 0.0):
        raise ValueError("max_jaw_width_m must be a positive finite float")
    if open_jaw_span_m is not None and (not math.isfinite(float(open_jaw_span_m)) or float(open_jaw_span_m) <= 0.0):
        raise ValueError("open_jaw_span_m must be a positive finite float")
    eff_max_tilt_rad = float(max_tilt_rad) if max_tilt_rad is not None else None
    mode_metrics: dict[str, Any] = {
        "contact_mode": mode_norm,
        "keep_upright": bool(keep_upright),
        "max_tilt_rad": eff_max_tilt_rad,
    }
    rec, ephemeral_fallback_metrics = self.evaluator._resolve_depth_aligned_record(cursor)
    empty_prior = PriorConsistencyVerdict(status="no_prior", spec_id=None, inferred_pose_state="unknown")
    if rec is None:
        cur = self.evaluator.store.snapshot().cursor
        return AffordanceQueryVerdict(
            decision="unavailable",
            entity_id=entity_id,
            contact_mode=mode_norm,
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
            metrics=dict(mode_metrics),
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
            contact_mode=mode_norm,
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
            metrics={**fresh_metrics, **mode_metrics},
        )

    self.evaluator._verify_registered_depths(rec, active_cams)
    # Resolve 3D seed
    raw_seed = seed_world_xyz_m
    if raw_seed is None:
        if entity_id not in rec.snapshot.bound_entities:
            snap_rec = rec.snapshot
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
            elif st_p1 is not None and hasattr(st_p1, "obb"):
                c_occ = tuple(float(v) for v in st_p1.obb.center_xyz_m)
                hint_xyz = (c_occ[0], c_occ[1], c_occ[2] + 0.22)
                return AffordanceQueryVerdict(
                    decision="unknown",
                    entity_id=entity_id,
                    contact_mode=mode_norm,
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
                    reason=f"entity_{p1_vis}_requires_reobservation",
                    missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                    reobservation_hint=ReobservationHint(
                        missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                        target_entity_id=entity_id,
                        region_id=None,
                        recommended_camera_role="wrist",
                        recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                        recommended_viewpoint_xyz_m=hint_xyz,
                        reason=f"Entity '{entity_id}' is currently {p1_vis}; acquire an unoccluded calibrated view.",
                    ),
                    metrics={**fresh_metrics, **mode_metrics},
                )
            else:
                return AffordanceQueryVerdict(
                    decision="unknown",
                    entity_id=entity_id,
                    contact_mode=mode_norm,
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
                    metrics={**fresh_metrics, **mode_metrics},
                )
        else:
            b_status, b_reason, _, _, b_xyz, _ = self.evaluator._evaluate_bound_entity(rec, entity_id)
            if b_status != "stationary" or b_xyz is None:
                bound = rec.snapshot.bound_entities[entity_id]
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
                        contact_mode=mode_norm,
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
                        metrics={**fresh_metrics, **mode_metrics},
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
    if entity_mask_by_camera is None:
        entity_mask_by_camera = {
            view.camera_id: view.observed_entity_masks[entity_id] for view in rec.views.values()
            if view.observed_entity_masks and entity_id in view.observed_entity_masks
        } or None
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
            contact_mode=mode_norm,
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
            metrics={**fresh_metrics, **isolation_metrics, **mode_metrics},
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
                contact_mode=mode_norm,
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
                    **mode_metrics,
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
        zmax, entity_mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=support_z, obs=obs, views=recon_views
    )
    handle = detect_protruding_handle_geometry(
        zmax, entity_mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=support_z, hollow_rim=hollow
    )
    neck = detect_tapered_neck_geometry(
        zmax, entity_mask, gx0=gx0, gy0=gy0, pitch_m=pitch, support_plane_z_m=support_z
    )
    if isinstance(prior_spec, Mapping):
        spec: ObjectAffordanceSpec | None = ObjectAffordanceSpec.from_dict(prior_spec)
    elif prior_spec is not None:
        spec = prior_spec
    elif prior_label_or_spec_id is not None:
        spec = self.registry.resolve(prior_label_or_spec_id)
    else:
        spec = None
    prior_verdict = check_prior_consistency(geom, spec, hollow_rim=hollow)

    # Physical contradiction gate: measured 3D dimensions disagree with a strict object prior!
    if enforce_prior_consistency and prior_verdict.status == "conflict":
        return AffordanceQueryVerdict(
            decision="unknown",
            entity_id=entity_id,
            contact_mode=mode_norm,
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
            metrics={**fresh_metrics, **prior_verdict.metrics, **isolation_metrics, **mode_metrics},
            protruding_handle=handle,
            tapered_neck=neck,
        )

    # Merge forbidden parts from caller (e.g. liquid-filled cup -> avoid "rim", "interior") + dataset prior (e.g. knife -> avoid "blade")
    blocked_parts = {str(p).strip().lower() for p in avoid_parts if str(p).strip()}
    if spec is not None:
        blocked_parts.update(spec.avoid_parts)
    ext_scores = {str(k).strip().lower(): float(v) for k, v in (external_part_scores or {}).items()}
    ext_regions: dict[str, np.ndarray] = {}
    for k, v in (part_regions_3d or {}).items():
        arr_r = np.asarray(v, dtype=np.float64)
        if arr_r.size >= 3:
            pts_r = arr_r.reshape(-1, 3)
            pts_r = pts_r[np.all(np.isfinite(pts_r), axis=1)]
            if len(pts_r) > 0:
                ext_regions[str(k).strip().lower()] = pts_r

    # Collect 3D points of forbidden Route-B regions (if provided) so we reject grasps too close to dangerous parts (e.g. knife blade)
    forbidden_pts_list = [pts for pname, pts in ext_regions.items() if pname in blocked_parts and len(pts) > 0]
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
    approach_height_m = _find_fov_bounded_approach_height(
        clearance_field=clearance_field,
        clearance_field_version=clearance_field_version,
        tool_capsules_local=tool_capsules_local,
        geom=geom,
        resolved_obb=resolved_obb,
        support_z=support_z,
        min_support_clearance_m=min_support_clearance_m,
        approach_height_m=approach_height_m,
        robot_link_capsules_world=eff_robot_caps or None,
        surface_owner=surface_owner,
    )

    proposals: list[AffordanceProposal] = []
    best_approach: ApproachClearanceVerdict | None = None
    saw_approach_unknown = False
    saw_vertical_approach_blocked = False
    unknown_approach_verdict: ApproachClearanceVerdict | None = None

    def _note_approach(app_v: ApproachClearanceVerdict | None) -> None:
        nonlocal saw_approach_unknown, saw_vertical_approach_blocked, unknown_approach_verdict
        if app_v is None:
            return
        if app_v.decision == "unknown":
            saw_approach_unknown = True
            if unknown_approach_verdict is None:
                unknown_approach_verdict = app_v
        elif app_v.decision == "blocked":
            dz_v = abs(float(app_v.start_xyz_m[2]) - float(app_v.target_xyz_m[2]))
            dxy_v = math.hypot(float(app_v.start_xyz_m[0]) - float(app_v.target_xyz_m[0]), float(app_v.start_xyz_m[1]) - float(app_v.target_xyz_m[1]))
            if dz_v > 0.03 and dxy_v < 0.02:
                saw_vertical_approach_blocked = True

    e_ix_all, e_iy_all = np.where(entity_mask)
    ent_pts_xy = (
        np.column_stack([gx0 + (e_ix_all + 0.5) * pitch, gy0 + (e_iy_all + 0.5) * pitch])
        if len(e_ix_all) >= 4
        else np.zeros((0, 2), dtype=np.float64)
    )

    def _cross_span_along_yaw(yaw_rad: float) -> float:
        if len(ent_pts_xy) >= 4:
            proj_j = ent_pts_xy @ np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float64)
            w_m = float(np.percentile(proj_j, 96.0) - np.percentile(proj_j, 4.0)) + pitch
            return float(np.clip(w_m, float(geom.minor_width_m), max(float(geom.major_length_m), float(geom.minor_width_m))))
        psi = float(yaw_rad - float(geom.principal_axis_yaw_rad))
        return float(math.hypot(float(geom.major_length_m) * math.cos(psi), float(geom.minor_width_m) * math.sin(psi)))

    # 0a. Pure-3D planar push back-face contact (when contact_mode="planar_push" or push_target_xy_m supplied in "auto")
    if mode_norm == "planar_push" or (push_target_xy_m is not None and mode_norm == "auto"):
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
        _note_approach(push_app)
        if push_prop is not None:
            proposals.append(push_prop)
            if best_approach is None and push_app is not None:
                best_approach = push_app

    # 0. Precision functional controls from Route-B part_regions_3d (knobs/dials & buttons/switches)
    ctrl_props, best_approach, ctrl_jaw_overflow, ctrl_norm_unknown = _synthesize_control_part_proposals(
        evaluator=self.evaluator,
        rec=rec,
        primary_cam=primary_cam,
        mode_norm=mode_norm,
        ext_regions=ext_regions,
        ext_scores=ext_scores,
        blocked_parts=blocked_parts,
        support_z=support_z,
        min_support_clearance_m=min_support_clearance_m,
        approach_height_m=approach_height_m,
        strict_jaw_gate=strict_jaw_gate,
        eff_max_jaw_m=eff_max_jaw_m,
        decision_ns=decision_ns,
        decision_clock_id=decision_clock_id,
        maximum_age_ns=maximum_age_ns,
        eff_robot_caps=eff_robot_caps,
        near_forbidden=_near_forbidden,
        note_approach=_note_approach,
        best_approach=best_approach,
    )
    proposals.extend(ctrl_props)
    if ctrl_jaw_overflow:
        saw_jaw_width_overflow = True
    if ctrl_norm_unknown:
        saw_approach_unknown = True

    if "handle" not in blocked_parts and mode_norm in ("auto", "handle_wrap"):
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
            h_req_jaw = float(h_width + 0.014)
            if strict_jaw_gate and h_req_jaw > eff_max_jaw_m:
                saw_jaw_width_overflow = True
            else:
                handle_props, best_approach, handle_approaches = _synthesize_handle_proposals(
                    evaluator=self.evaluator,
                    cursor=rec.cursor,
                    entity_id=entity_id,
                    h_xyz=h_xyz,
                    h_dir=h_dir,
                    h_center_xy=h_center_xy,
                    h_req_jaw=h_req_jaw, measured_h_width=h_width,
                    h_reason=h_reason,
                    eff_max_jaw_m=eff_max_jaw_m,
                    eff_min_depth_m=eff_min_depth_m,
                    support_z=support_z,
                    min_support_clearance_m=min_support_clearance_m,
                    approach_height_m=approach_height_m,
                    finger_thickness_m=finger_thickness_m,
                    obs_xy=obs_xy,
                    mode_norm=mode_norm,
                    keep_upright=bool(keep_upright),
                    blocked_parts=blocked_parts,
                    ext_regions=ext_regions,
                    ext_scores=ext_scores,
                    spec=spec,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns,
                    eff_robot_caps=eff_robot_caps,
                    note_approach=_note_approach,
                    best_approach=best_approach,
                )
                witnessed, pad_metrics = filter_handle_contact_evidence(
                    handle_props, rec.views.values(), entity_mask_by_camera, h_dir, h_width, finger_thickness_m,
                )
                proposals.extend(witnessed)
                isolation_metrics.update(pad_metrics, handle_approach_decisions=[a.decision for a in handle_approaches], handle_approach_receipts=[a.to_dict() for a in handle_approaches])

    observe_handle = mode_norm == "handle_wrap" or (mode_norm == "auto" and handle is not None and handle.is_detected)
    # In auto the body/rim proposals must not suppress the observed-part handle proposals: a
    # certifiable handle candidate is still the answer when the others cannot be certified.
    if observe_handle and "handle" not in blocked_parts and self.part_observer and (not proposals or mode_norm == "auto"):
        from evidencescene.affordance.side_approach import observed_part_proposals
        extra = observed_part_proposals(self, rec, entity_id, geom, eff_max_jaw_m, finger_thickness_m,
                                        support_z, min_support_clearance_m, eff_robot_caps, isolation_metrics, _note_approach, part_contact_samples)
        proposals.extend(extra)

    # 2. Hollow-vessel thin-wall rim-pinch 6-DoF grasps (class-agnostic 3D hollow detection, es-s9w)
    use_rim = bool((spec is not None and spec.is_hollow) or (hollow is not None and hollow.is_hollow))
    if use_rim and hollow is not None and "rim" not in blocked_parts and mode_norm in ("auto", "rim_pinch"):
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
            on_approach_unknown=_note_approach,
        )
        if rim_jaw_overflow:
            saw_jaw_width_overflow = True
        else:
            proposals.extend(rim_props)

    # 3. Thin-edge pinch (forks, utensils, flat boards) & Spherical deep wrap (fruits, compact convex objects)
    is_hollow_active = bool(hollow is not None and hollow.is_hollow and "rim" not in blocked_parts)
    is_tapered = bool((neck is not None and neck.is_tapered) or (spec is not None and spec.archetype == "tapered_bottle"))
    thin_sph_props, best_approach, thin_sph_jaw_overflow, is_thin_or_flat = _synthesize_thin_and_spherical_proposals(
        evaluator=self.evaluator,
        rec=rec,
        geom=geom,
        hollow=hollow,
        entity_mask=entity_mask,
        zmax=zmax,
        gx0=gx0,
        gy0=gy0,
        pitch=pitch,
        obs_xy=obs_xy,
        is_hollow_active=is_hollow_active,
        is_tapered=is_tapered,
        blocked_parts=blocked_parts,
        mode_norm=mode_norm,
        strict_jaw_gate=strict_jaw_gate,
        eff_max_jaw_m=eff_max_jaw_m,
        eff_min_depth_m=eff_min_depth_m,
        finger_thickness_m=finger_thickness_m,
        support_z=support_z,
        min_support_clearance_m=min_support_clearance_m,
        approach_height_m=approach_height_m,
        parallax_correction=parallax_correction,
        ext_scores=ext_scores,
        decision_ns=decision_ns,
        decision_clock_id=decision_clock_id,
        maximum_age_ns=maximum_age_ns,
        eff_robot_caps=eff_robot_caps,
        near_forbidden=_near_forbidden,
        note_approach=_note_approach,
        cross_span_along_yaw=_cross_span_along_yaw,
        best_approach=best_approach,
    )
    proposals.extend(thin_sph_props)
    if thin_sph_jaw_overflow:
        saw_jaw_width_overflow = True

    # 4. Standard solid body / tapered neck grasp via evaluator.assess_grasp_geometry
    # Skip plunging into hollow bowl centers unless rim is explicitly forbidden AND body fits inside max jaw width!
    aff_type = "grasp_neck" if is_tapered else "grasp_body"
    part_name = "neck" if is_tapered else "body"
    allow_body_candidate = (
        part_name not in blocked_parts
        and mode_norm in ("auto", "antipodal")
        and not (hollow is not None and hollow.is_hollow and "rim" not in blocked_parts and proposals)
    )
    g_verdict = None
    if allow_body_candidate:
        body_span_m = float(neck.upper_width_m) if (is_tapered and neck is not None and neck.is_tapered) else float(geom.minor_width_m)
        if strict_jaw_gate and (body_span_m + 0.006) > eff_max_jaw_m:
            saw_jaw_width_overflow = True
        elif is_tapered and neck is not None and neck.is_tapered:
            nx_c, ny_c = float(geom.top_centroid_xyz_m[0]), float(geom.top_centroid_xyz_m[1])
            neck_z = max(float(neck.neck_z_m), support_z + float(min_support_clearance_m))
            if float(geom.top_z_m) > support_z + float(min_support_clearance_m) + 0.004:
                neck_z = min(neck_z, float(geom.top_z_m) - 0.004)
            if not _near_forbidden((nx_c, ny_c, neck_z)):
                pre_n = (nx_c, ny_c, float(geom.top_z_m + approach_height_m))
                app_n = self.evaluator.assess_approach_clearance(
                    pre_n, (nx_c, ny_c, float(geom.top_z_m + 0.018)),
                    cursor=rec.cursor, decision_ns=decision_ns, decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns, corridor_radius_m=0.018, step_m=0.020,
                    safety_margin_m=0.010, robot_link_capsules_world=eff_robot_caps,
                )
                _note_approach(app_n)
                if app_n.decision == "clear":
                    if best_approach is None:
                        best_approach = app_n
                    ext_boost = ext_scores.get("neck", 0.0) * 0.20
                    n_base_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
                    for idx_y, cyaw in enumerate((n_base_yaw, n_base_yaw + 0.5 * math.pi)):
                        ux_n, uy_n = math.cos(cyaw), math.sin(cyaw)
                        half_n = 0.5 * body_span_m + 0.5 * finger_thickness_m + 0.005
                        if len(obs_xy) > 0:
                            c_l = float(np.min(np.linalg.norm(obs_xy - np.array([nx_c + half_n * ux_n, ny_c + half_n * uy_n]), axis=1))) - 0.5 * finger_thickness_m
                            c_r = float(np.min(np.linalg.norm(obs_xy - np.array([nx_c - half_n * ux_n, ny_c - half_n * uy_n]), axis=1))) - 0.5 * finger_thickness_m
                            jaw_clr_n = min(c_l, c_r)
                        else:
                            jaw_clr_n = 0.10
                        if jaw_clr_n < 0.003:
                            continue
                        proposals.append(
                            AffordanceProposal(
                                approach_clearance=app_n, affordance_type="grasp_neck", target_part="neck", approach_mode="top_down",
                                grasp_xyz_m=(nx_c, ny_c, float(neck_z)), safe_top_reference_xyz_m=(nx_c, ny_c, float(geom.top_z_m)),
                                pregrasp_xyz_m=pre_n, jaw_yaw_rad=float(cyaw),
                                **jaw_aperture_fields(body_span_m, body_span_m + .006, body_span_m + .015, eff_max_jaw_m),
                                clearance_m=float(jaw_clr_n), table_clearance_m=float(neck_z - support_z),
                                score=float(jaw_clr_n + 0.06 + ext_boost - (0.01 if idx_y > 0 else 0.0)),
                                reason="tapered_neck_pinch_certified",
                                entity_center_xy_m=(float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])),
                                grasp_offset_from_center_xy_m=(nx_c - float(geom.centroid_xyz_m[0]), ny_c - float(geom.centroid_xyz_m[1])),
                                grasp_mode="neck_pinch", approach_axis_xyz=(0.0, 0.0, -1.0),
                                top_surface_z_m=float(max(geom.top_z_m, neck_z)), pinch_z_m=float(neck_z),
                                grasp_depth_below_top_m=round(max(0.0, float(max(geom.top_z_m, neck_z)) - float(neck_z)), 6),
                                base_contact_xy_m=geom.base_contact_xy_m, standing_axis_xyz=geom.standing_axis_xyz,
                                parallax_corrected=bool(parallax_correction and geom.parallax_corrected),
                            )
                        )
        else:
            g_depth = max(eff_min_depth_m, 0.022 if is_tapered else 0.018)
            g_verdict = self.evaluator.assess_grasp_geometry(
                entity_id, cursor=rec.cursor, seed_world_xyz_m=raw_seed, decision_ns=decision_ns,
                decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns, max_jaw_width_m=eff_max_jaw_m,
                finger_thickness_m=finger_thickness_m, grasp_depth_below_top_m=g_depth,
                min_support_clearance_m=min_support_clearance_m, approach_height_m=approach_height_m,
                entity_mask_by_camera=entity_mask_by_camera, entity_obb=resolved_obb, support_plane_z_m=support_z,
                use_merged_region_memory=use_merged_region_memory, parallax_correction=parallax_correction,
                robot_link_capsules_world=eff_robot_caps, _precomputed_geom=(geom, (zmax, obs, entity_mask, gx0, gy0)),
            )
            if g_verdict is not None:
                _note_approach(g_verdict.approach_clearance)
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
                yaw_candidates: list[tuple[float, float]] = []
                for cyaw_try in (base_yaw_b, float(base_yaw_b + 0.5 * math.pi)):
                    cspan_try = _cross_span_along_yaw(cyaw_try)
                    if strict_jaw_gate and (cspan_try + 0.006) > eff_max_jaw_m:
                        continue
                    yaw_candidates.append((cyaw_try, cspan_try))
                for idx_y, (cyaw, cspan) in enumerate(yaw_candidates):
                    proposals.append(
                        AffordanceProposal(
                            approach_clearance=g_verdict.approach_clearance, affordance_type=aff_type,
                            target_part=part_name,
                            approach_mode="top_down",
                            grasp_xyz_m=g_verdict.grasp_xyz_m,
                            safe_top_reference_xyz_m=g_verdict.safe_top_reference_xyz_m,
                            pregrasp_xyz_m=g_verdict.pregrasp_xyz_m,
                            jaw_yaw_rad=cyaw,
                            **jaw_aperture_fields(cspan, cspan + .006, cspan + .015, eff_max_jaw_m),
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

    # A viable overhead corridor does not establish measured contact at its pad faces.
    # Keep lateral candidates for a fitting body until the actual tool sweeps are checked.
    has_body_proposal = any(p.affordance_type == "grasp_body" for p in proposals)
    extra_side_alternatives = bool(proposals) and not (saw_vertical_approach_blocked and not has_body_proposal)
    if (
        mode_norm in ("auto", "antipodal")
        and "body" not in blocked_parts
        and (
            (saw_vertical_approach_blocked and not has_body_proposal)
            or (
                (not proposals or (clearance_field is not None and check_neighbor_clearance))
                and float(geom.height_m) >= 0.045
                and float(geom.minor_width_m) + 0.014 <= eff_max_jaw_m
            )
        )
    ):
        side_notes: list[ApproachClearanceVerdict] = []
        side_props, side_best_app, side_jaw_ov = _synthesize_horizontal_side_proposals(
            evaluator=self.evaluator,
            cursor=rec.cursor,
            entity_id=entity_id,
            geom=geom,
            mode_norm=mode_norm,
            support_z=support_z,
            min_support_clearance_m=min_support_clearance_m,
            approach_height_m=approach_height_m,
            eff_max_jaw_m=eff_max_jaw_m,
            open_jaw_span_m=open_jaw_span_m,
            strict_jaw_gate=strict_jaw_gate,
            finger_thickness_m=finger_thickness_m,
            finger_pad_length_m=finger_pad_length_m,
            entity_mask=entity_mask,
            zmax=zmax,
            gx0=gx0,
            gy0=gy0,
            pitch=pitch,
            obs_xy=obs_xy,
            check_neighbor_clearance=check_neighbor_clearance,
            clearance_field=clearance_field,
            parallax_correction=parallax_correction,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            eff_robot_caps=eff_robot_caps,
            near_forbidden=_near_forbidden,
            cross_span_along_yaw=_cross_span_along_yaw,
            note_approach=lambda v: side_notes.append(v) if v is not None else None,
            best_approach=best_approach,
        )
        proposals.extend(side_props)
        if side_props or saw_vertical_approach_blocked:
            best_approach = side_best_app
            for sv in side_notes:
                _note_approach(sv)
        if side_jaw_ov:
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
            max_approach_tilt_rad=(
                min(float(max_approach_tilt_rad), eff_max_tilt_rad)
                if eff_max_tilt_rad is not None
                else float(max_approach_tilt_rad)
            ),
            parallax_correction=parallax_correction,
            is_thin_or_flat=is_thin_or_flat,
            blocked_parts=blocked_parts,
            contact_mode=mode_norm,
            ext_scores=ext_scores,
            near_forbidden=_near_forbidden,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            best_approach=best_approach,
            robot_link_capsules_world=eff_robot_caps,
            on_approach_unknown=_note_approach,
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
        surface_owner=surface_owner,
        reach_constrained=reach_constrained,
        rejections=rejections,
    )
    proposals, tilt_rejected_count = _filter_proposals_by_max_tilt(
        proposals, eff_max_tilt_rad=eff_max_tilt_rad, mode_norm=mode_norm, keep_upright=bool(keep_upright),
    )
    if not proposals and tilt_rejected_count > 0:
        return AffordanceQueryVerdict(
            decision="blocked", entity_id=entity_id, contact_mode=mode_norm, entity_geometry=geom,
            hollow_rim=hollow, prior_consistency=prior_verdict, proposals=(), approach_clearance=best_approach,
            scene_cursor=rec.cursor, supporting_observations=supporting, decision_ns=decision_ns,
            decision_clock_id=decision_clock_id, freshness_status=fresh_status,
            reason="all_grasp_proposals_filtered_by_max_tilt_rad", missing_evidence=(),
            metrics={**fresh_metrics, **prior_verdict.metrics, **mode_metrics, "rejected_max_tilt_rad": int(tilt_rejected_count), **reach_metrics, **isolation_metrics, **rejections.to_metrics()},
            protruding_handle=handle, tapered_neck=neck, ungraspable_exceeds_jaw_width=False, grasp_frame_convention=GRASP_FRAME_CONVENTION,
        )
    proposals, tool_env_metrics, tool_env_unknown = _certify_pregrasp_tool_envelopes(
        proposals,
        evaluator=self.evaluator,
        rec=rec,
        geom=geom,
        resolved_obb=resolved_obb,
        support_z=support_z,
        min_support_clearance_m=min_support_clearance_m,
        clearance_field=clearance_field,
        clearance_field_version=clearance_field_version,
        tool_capsules_local=tool_capsules_local,
        robot_link_capsules_world=eff_robot_caps or None,
        surface_owner=surface_owner,
        decision_ns=decision_ns,
        decision_clock_id=decision_clock_id,
        maximum_age_ns=maximum_age_ns,
        rejections=rejections,
    )
    if tool_env_metrics:
        isolation_metrics = {**isolation_metrics, **tool_env_metrics}
    if not proposals and tool_env_unknown is not None:
        u_cause = str(tool_env_unknown.get("unknown_cause") or "out_of_camera_fov")
        can_repo = bool(tool_env_unknown.get("camera_repositioning_supported", False))
        u_ctr = tool_env_unknown.get("unobserved_centroid_xyz_m")
        u_ctr_t = (float(u_ctr[0]), float(u_ctr[1]), float(u_ctr[2])) if u_ctr is not None else None
        u_reobs = ReobservationHint(
            missing_evidence=(f"pregrasp_tool_envelope_visibility:{entity_id}",),
            target_entity_id=entity_id,
            region_id=None,
            recommended_camera_role=tool_env_unknown.get("recommended_camera_role"),
            recommended_camera_id=tool_env_unknown.get("recommended_camera_id"),
            recommended_viewpoint_xyz_m=(
                (float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1]), float(geom.top_z_m + 0.24))
                if can_repo
                else None
            ),
            reason=(
                f"Registered tool capsule at every safe pregrasp pose enters unobserved space ({u_cause}); "
                + (
                    "re-observe from an unobstructed viewpoint."
                    if can_repo
                    else "all active cameras are fixed-mount so active camera repositioning is unavailable."
                )
            ),
            unknown_cause=u_cause,
            camera_repositioning_supported=can_repo,
            unobserved_centroid_xyz_m=u_ctr_t,
        )
        u_start = (
            best_approach.start_xyz_m
            if best_approach is not None
            else (float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1]), float(geom.top_z_m + approach_height_m))
        )
        u_target = (
            best_approach.target_xyz_m
            if best_approach is not None
            else (float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1]), float(geom.top_z_m))
        )
        u_req_dist = float(math.dist(u_start, u_target))
        u_approach = ApproachClearanceVerdict(
            decision="unknown",
            start_xyz_m=u_start,
            target_xyz_m=u_target,
            requested_distance_m=u_req_dist,
            max_safe_distance_m=0.0,
            first_obstacle_xyz_m=None,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=f"pregrasp_tool_envelope_{u_cause}",
            missing_evidence=(f"pregrasp_tool_envelope_visibility:{entity_id}",),
            reobservation_hint=u_reobs,
            metrics={
                **fresh_metrics,
                **tool_env_metrics,
                "unknown_cause": u_cause,
                "unobserved_centroid_xyz_m": list(u_ctr_t) if u_ctr_t is not None else None,
                "camera_repositioning_supported": can_repo,
            },
            unknown_cause=u_cause,
            camera_repositioning_supported=can_repo,
        )
        return AffordanceQueryVerdict(
            decision="unknown",
            entity_id=entity_id,
            contact_mode=mode_norm,
            entity_geometry=geom,
            hollow_rim=hollow,
            prior_consistency=prior_verdict,
            proposals=(),
            approach_clearance=u_approach,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=f"pregrasp_tool_envelope_{u_cause}",
            missing_evidence=(f"pregrasp_tool_envelope_visibility:{entity_id}",),
            reobservation_hint=u_reobs,
            metrics={
                **fresh_metrics,
                **prior_verdict.metrics,
                **mode_metrics,
                **reach_metrics,
                **isolation_metrics,
                "unknown_cause": u_cause,
                "unobserved_centroid_xyz_m": list(u_ctr_t) if u_ctr_t is not None else None,
                "camera_repositioning_supported": can_repo,
                **rejections.to_metrics(),
            },
            protruding_handle=handle,
            tapered_neck=neck,
            ungraspable_exceeds_jaw_width=False,
            grasp_frame_convention=GRASP_FRAME_CONVENTION,
        )
    if proposals:
        if extra_side_alternatives:
            # Preserve the original rank within each family; try the new approaches
            # when a preferred candidate fails exact contact certification.
            proposals.sort(key=lambda p: p.grasp_mode == "body_side_radial")
        return _build_ready_or_unknown_grasp_verdict(
            evaluator=self.evaluator,
            rec=rec,
            entity_id=entity_id,
            mode_norm=mode_norm,
            geom=geom,
            hollow=hollow,
            handle=handle,
            neck=neck,
            prior_verdict=prior_verdict,
            proposals=proposals,
            best_approach=best_approach,
            g_verdict=g_verdict,
            supporting=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            fresh_status=fresh_status,
            fresh_metrics=fresh_metrics,
            mode_metrics=mode_metrics,
            reach_metrics=reach_metrics,
            isolation_metrics=isolation_metrics,
            blocked_parts=blocked_parts,
            clearance_checked=clearance_checked,
            rejections=rejections,
            publish_anchors=publish_anchors,
        )

    return _resolve_empty_grasp_verdict(
        evaluator=self.evaluator, rec=rec, entity_id=entity_id, contact_mode=mode_norm, geom=geom, hollow=hollow,
        handle=handle, neck=neck, prior_verdict=prior_verdict, best_approach=best_approach, g_verdict=g_verdict,
        supporting=supporting, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns,
        fresh_status=fresh_status, fresh_metrics=fresh_metrics, reach_metrics=reach_metrics, isolation_metrics=isolation_metrics,
        blocked_parts=blocked_parts, strict_jaw_gate=strict_jaw_gate, eff_max_jaw_m=eff_max_jaw_m,
        reach_constrained=reach_constrained, ent_r_ctr=ent_r_ctr if reach_constrained else 0.0,
        r_vmax=r_vmax if reach_constrained else float("inf"), clearance_checked=clearance_checked, rejections=rejections,
        mode_metrics=mode_metrics, entity_mask=entity_mask, gx0=gx0, gy0=gy0, pitch=pitch, support_z=support_z,
        approach_height_m=approach_height_m, robot_link_capsules_world=eff_robot_caps,
        saw_approach_unknown=saw_approach_unknown, unknown_approach_verdict=unknown_approach_verdict,
    )
