"""Handle top-down/side-radial and overhang horizontal side-approach 6-DoF grasp synthesis helpers.

Extracted from ``evidencescene.affordance.grasp_pipeline`` to preserve strict intra-package DAG
ordering (``grasp_pipeline -> side_approach -> grasp_6dof -> types``) and module size ceilings.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from evidencescene.affordance.grasp_6dof import _evaluate_6dof_finger_pads_world
from evidencescene.affordance.types import AffordanceProposal, jaw_aperture_fields
from evidencescene.spatial_relations import ApproachClearanceVerdict, EntityGeometry3D


def _synthesize_handle_proposals(
    *,
    evaluator: Any,
    cursor: Any,
    entity_id: str,
    h_xyz: tuple[float, float, float],
    h_dir: tuple[float, float],
    h_center_xy: tuple[float, float],
    h_req_jaw: float,
    measured_h_width: float,
    h_reason: str,
    eff_max_jaw_m: float,
    eff_min_depth_m: float,
    support_z: float,
    min_support_clearance_m: float,
    approach_height_m: float,
    finger_thickness_m: float,
    obs_xy: np.ndarray,
    mode_norm: str,
    keep_upright: bool,
    blocked_parts: set[str],
    ext_regions: Mapping[str, np.ndarray],
    ext_scores: Mapping[str, float],
    spec: Any,
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None,
    eff_robot_caps: Sequence[Any] | None,
    note_approach: Callable[[ApproachClearanceVerdict | None], None],
    best_approach: ApproachClearanceVerdict | None,
) -> tuple[list[AffordanceProposal], ApproachClearanceVerdict | None, list[ApproachClearanceVerdict]]:
    """Synthesize certified top-down and horizontal side-radial handle grasp proposals."""
    out: list[AffordanceProposal] = []
    safe_z = max(h_xyz[2] - max(0.012, eff_min_depth_m), support_z + min_support_clearance_m)
    t_clr = safe_z - support_z
    h_yaw = float(np.arctan2(h_dir[0], -h_dir[1]))
    p_xy = np.array([h_xyz[0], h_xyz[1]], dtype=np.float64)
    out_clr = (
        float(np.min(np.linalg.norm(obs_xy - p_xy, axis=1))) - 0.5 * finger_thickness_m
        if len(obs_xy) > 0
        else 0.10
    )
    base_score = max(0.01, float(out_clr))
    ext_handle = "handle" in ext_regions and ext_regions["handle"].size >= 3
    if mode_norm == "handle_wrap" or bool(keep_upright) or "rim" in blocked_parts or ext_handle:
        mode_boost = 0.25
    elif spec is not None and not spec.has_handle:
        mode_boost = -0.05
    else:
        mode_boost = 0.05
    ext_boost = ext_scores.get("handle", 0.0) * 0.20

    # 1a. Top-down vertical approach onto protruding handle (if overhead corridor is clear)
    pre_top = (h_xyz[0], h_xyz[1], float(h_xyz[2] + approach_height_m))
    app_top = evaluator.assess_approach_clearance(
        pre_top,
        (h_xyz[0], h_xyz[1], float(h_xyz[2] + 0.018)),
        cursor=cursor,
        decision_ns=decision_ns,
        decision_clock_id=decision_clock_id,
        maximum_age_ns=maximum_age_ns,
        corridor_radius_m=0.018,
        step_m=0.020,
        safety_margin_m=0.012,
        robot_link_capsules_world=eff_robot_caps,
    )
    approaches = [app_top]
    note_approach(app_top)
    if app_top.decision == "clear":
        if best_approach is None:
            best_approach = app_top
        out.append(
            AffordanceProposal(
                approach_clearance=app_top, affordance_type="grasp_handle",
                target_part="handle",
                approach_mode="top_down",
                grasp_xyz_m=(float(h_xyz[0]), float(h_xyz[1]), float(safe_z)),
                safe_top_reference_xyz_m=(float(h_xyz[0]), float(h_xyz[1]), float(safe_z + 0.012)),
                pregrasp_xyz_m=pre_top,
                jaw_yaw_rad=h_yaw,
                **jaw_aperture_fields(measured_h_width, h_req_jaw, h_req_jaw, eff_max_jaw_m),
                clearance_m=float(out_clr),
                table_clearance_m=float(t_clr),
                score=float(base_score + mode_boost + ext_boost),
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

    # 1b. True horizontal side-radial approach along -h_dir (works under overhangs such as shelves)
    h_above = float(h_xyz[2] - support_z)
    side_drop = min(0.055, 0.35 * h_above) if h_above > 0.08 else max(0.012, eff_min_depth_m)
    min_sz = float(support_z + min_support_clearance_m + 0.012)
    base_sz = max(float(h_xyz[2]) - side_drop, min_sz)
    sz_levels = [base_sz]
    if h_above > 0.11 and (base_sz - 0.024) >= min_sz:
        sz_levels.append(base_sz - 0.024)
    side_r = max(0.08, float(approach_height_m))
    for z_idx, side_safe_z in enumerate(sz_levels):
        pre_side = (float(h_xyz[0] + side_r * h_dir[0]), float(h_xyz[1] + side_r * h_dir[1]), float(side_safe_z))
        tgt_side = (float(h_xyz[0] + 0.022 * h_dir[0]), float(h_xyz[1] + 0.022 * h_dir[1]), float(side_safe_z))
        app_side = evaluator.assess_approach_clearance(
            pre_side,
            tgt_side,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            corridor_radius_m=0.018,
            step_m=0.020,
            safety_margin_m=0.012,
            exclude_entity_ids=(entity_id,),
            exclude_below_z_m=float(support_z + 0.008),
            robot_link_capsules_world=eff_robot_caps,
        )
        approaches.append(app_side)
        note_approach(app_side)
        if app_side.decision == "clear":
            if best_approach is None:
                best_approach = app_side
            out.append(
                AffordanceProposal(
                    approach_clearance=app_side, affordance_type="grasp_handle",
                    target_part="handle",
                    approach_mode="side_radial",
                    grasp_xyz_m=(float(h_xyz[0]), float(h_xyz[1]), float(side_safe_z)),
                    safe_top_reference_xyz_m=(float(h_xyz[0]), float(h_xyz[1]), float(side_safe_z + 0.012)),
                    pregrasp_xyz_m=pre_side,
                    jaw_yaw_rad=h_yaw,
                    **jaw_aperture_fields(measured_h_width, h_req_jaw, h_req_jaw, eff_max_jaw_m),
                    clearance_m=float(out_clr),
                    table_clearance_m=float(max(0.0, side_safe_z - support_z)),
                    score=float(base_score + mode_boost + ext_boost - (0.005 if app_top.decision == "clear" else 0.0) - 0.002 * z_idx),
                    reason="side_radial_handle_3d_grasp_certified",
                    entity_center_xy_m=h_center_xy,
                    grasp_offset_from_center_xy_m=(float(h_xyz[0] - h_center_xy[0]), float(h_xyz[1] - h_center_xy[1])),
                    grasp_mode="handle_radial",
                    approach_axis_xyz=(-float(h_dir[0]), -float(h_dir[1]), 0.0),
                    jaw_axis_xyz=(-float(h_dir[1]), float(h_dir[0]), 0.0),
                    top_surface_z_m=float(max(h_xyz[2], side_safe_z)),
                    pinch_z_m=float(side_safe_z),
                    grasp_depth_below_top_m=round(max(0.0, float(max(h_xyz[2], side_safe_z)) - float(side_safe_z)), 6),
                )
            )
    return out, best_approach, approaches


def _synthesize_horizontal_side_proposals(
    *,
    evaluator: Any,
    cursor: Any,
    entity_id: str,
    geom: EntityGeometry3D,
    mode_norm: str,
    support_z: float,
    min_support_clearance_m: float,
    approach_height_m: float,
    eff_max_jaw_m: float,
    open_jaw_span_m: float | None,
    strict_jaw_gate: bool,
    finger_thickness_m: float,
    finger_pad_length_m: float,
    entity_mask: np.ndarray,
    zmax: np.ndarray,
    gx0: float,
    gy0: float,
    pitch: float,
    obs_xy: np.ndarray,
    check_neighbor_clearance: bool,
    clearance_field: Any,
    parallax_correction: bool,
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None,
    eff_robot_caps: Sequence[Any] | None,
    near_forbidden: Callable[[tuple[float, float, float]], bool],
    cross_span_along_yaw: Callable[[float], float],
    note_approach: Callable[[ApproachClearanceVerdict | None], None],
    best_approach: ApproachClearanceVerdict | None,
) -> tuple[list[AffordanceProposal], ApproachClearanceVerdict | None, bool]:
    """Synthesize horizontal side-radial 6-DoF grasps when overhead approach is blocked or for standalone handles."""
    out: list[AffordanceProposal] = []
    saw_jaw_overflow = False
    cx_s, cy_s = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
    z_lo = max(float(geom.base_z_m) + 0.35 * max(0.02, float(geom.height_m)), float(support_z + min_support_clearance_m + 0.012))
    z_hi = max(float(geom.base_z_m) + 0.55 * max(0.02, float(geom.height_m)), float(support_z + min_support_clearance_m + 0.012))
    z_cands = [min(float(geom.top_z_m) - 0.010, z_v) for z_v in (z_lo, z_hi)]
    z_levels: list[float] = []
    for zv in z_cands:
        if zv >= float(support_z + min_support_clearance_m) and all(abs(zv - p) > 0.018 for p in z_levels):
            z_levels.append(zv)
    eff_open_s = float(open_jaw_span_m) if open_jaw_span_m is not None else float(eff_max_jaw_m)
    # When 3D ClearanceField is active in Step 5, do not falsely reject grasps under overhangs via 2D XY heightmap projection
    side_obs_xy = np.zeros((0, 2), dtype=np.float64) if (check_neighbor_clearance and clearance_field is not None) else obs_xy

    # Include entity's principal-axis azimuths (minimum cross-section jaw_span) alongside 8 world 45-deg azimuths
    raw_thetas = [float(geom.principal_axis_yaw_rad), float(geom.principal_axis_yaw_rad + math.pi)] + [
        k_az * (0.25 * math.pi) for k_az in range(8)
    ]
    thetas: list[float] = []
    for th in raw_thetas:
        th_n = math.atan2(math.sin(th), math.cos(th))
        if all(abs(math.atan2(math.sin(th_n - p), math.cos(th_n - p))) > 0.08 for p in thetas):
            thetas.append(th_n)

    for safe_z_s in z_levels:
        if near_forbidden((cx_s, cy_s, safe_z_s)):
            continue
        for theta in thetas:
            ux, uy = math.cos(theta), math.sin(theta)
            jaw_yaw = float(theta + 0.5 * math.pi)
            jaw_span = cross_span_along_yaw(jaw_yaw)
            if strict_jaw_gate and (jaw_span + 0.008) > eff_max_jaw_m:
                saw_jaw_overflow = True
                continue
            radial_span = cross_span_along_yaw(theta)
            pre_r = max(float(approach_height_m), 0.5 * radial_span + 0.065)
            tgt_r = 0.5 * radial_span + 0.020
            pre_s = (float(cx_s + pre_r * ux), float(cy_s + pre_r * uy), float(safe_z_s))
            tgt_s = (float(cx_s + tgt_r * ux), float(cy_s + tgt_r * uy), float(safe_z_s))
            app_s = evaluator.assess_approach_clearance(
                pre_s,
                tgt_s,
                cursor=cursor,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                maximum_age_ns=maximum_age_ns,
                corridor_radius_m=0.018,
                step_m=0.020,
                safety_margin_m=0.012,
                exclude_entity_ids=(entity_id,),
                exclude_below_z_m=float(support_z + 0.008),
                robot_link_capsules_world=eff_robot_caps,
            )
            note_approach(app_s)
            if app_s.decision != "clear":
                continue
            app_ax = (-ux, -uy, 0.0)
            jaw_ax = (-uy, ux, 0.0)
            pad_ok, sup_clr, nb_clr, x_u, z_u, _ = _evaluate_6dof_finger_pads_world(
                (cx_s, cy_s, safe_z_s),
                app_ax,
                jaw_ax,
                open_jaw_span_m=eff_open_s,
                closed_jaw_span_m=jaw_span,
                finger_thickness_m=finger_thickness_m,
                finger_pad_length_m=finger_pad_length_m,
                support_plane_z_m=support_z,
                entity_mask=entity_mask,
                zmax=zmax,
                gx0=gx0,
                gy0=gy0,
                pitch_m=pitch,
                obs_xy=side_obs_xy,
            )
            if not pad_ok:
                continue
            if best_approach is None:
                best_approach = app_s
            out.append(
                AffordanceProposal(
                    approach_clearance=app_s, affordance_type="grasp_handle" if mode_norm == "handle_wrap" else "grasp_body",
                    target_part="handle" if mode_norm == "handle_wrap" else "body",
                    approach_mode="side_radial",
                    grasp_xyz_m=(cx_s, cy_s, float(safe_z_s)),
                    safe_top_reference_xyz_m=(cx_s, cy_s, float(geom.top_z_m)),
                    pregrasp_xyz_m=pre_s,
                    jaw_yaw_rad=jaw_yaw,
                    **jaw_aperture_fields(jaw_span, jaw_span + .008, jaw_span + .014, eff_max_jaw_m),
                    clearance_m=float(nb_clr),
                    table_clearance_m=float(max(0.0, sup_clr)),
                    score=float(nb_clr + 0.05),
                    reason="horizontal_side_approach_certified",
                    entity_center_xy_m=(cx_s, cy_s),
                    grasp_offset_from_center_xy_m=(0.0, 0.0),
                    grasp_mode="handle_radial" if mode_norm == "handle_wrap" else "body_side_radial",
                    approach_axis_xyz=z_u,
                    jaw_axis_xyz=x_u,
                    top_surface_z_m=float(geom.top_z_m),
                    pinch_z_m=float(safe_z_s),
                    grasp_depth_below_top_m=round(max(0.0, float(geom.top_z_m) - float(safe_z_s)), 6),
                    base_contact_xy_m=geom.base_contact_xy_m,
                    standing_axis_xyz=geom.standing_axis_xyz,
                    parallax_corrected=bool(parallax_correction and geom.parallax_corrected),
                    support_clearance_m=round(float(sup_clr), 5),
                )
            )
    return out, best_approach, saw_jaw_overflow


def _filter_proposals_by_max_tilt(
    proposals: list[AffordanceProposal],
    *,
    eff_max_tilt_rad: float | None,
    mode_norm: str,
    keep_upright: bool,
) -> tuple[list[AffordanceProposal], int]:
    """Filter proposals by max_tilt_rad, measuring upright horizontal side grasps from the horizontal plane."""
    if eff_max_tilt_rad is None or mode_norm in ("normal_press", "planar_push") or not proposals:
        return proposals, 0
    kept: list[AffordanceProposal] = []
    for p in proposals:
        az = max(-1.0, min(1.0, float(p.approach_axis_xyz[2])))
        is_side_upright = (
            p.approach_mode in ("side_radial", "side_approach", "horizontal_side")
            and (mode_norm == "handle_wrap" or bool(keep_upright) or p.affordance_type == "grasp_handle")
        )
        tilt_rad = abs(math.asin(az)) if is_side_upright else math.acos(-az)
        if tilt_rad <= (eff_max_tilt_rad + 1e-4):
            kept.append(p)
    return kept, len(proposals) - len(kept)


def observed_part_proposals(
    analyzer,
    record,
    entity_id,
    geometry,
    max_jaw,
    thickness,
    support_z,
    min_clearance,
    robot_capsules,
    metrics,
    note_approach,
    part_contact_samples=None,
):
    from evidencescene.affordance.parts import observed_handle_pad_sides

    resolver = getattr(analyzer.part_observer, "resolve", None)
    if resolver is not None and part_contact_samples is not None:
        masks, association = resolver(record, entity_id, "handle", parent_surface_masks=part_contact_samples.parent_surface_masks)
    else:
        masks, association = analyzer.part_observer(record, entity_id, "handle")
    metrics.update(association)
    if not masks:
        return []
    clouds = []
    for cid, mask in masks.items():
        view = record.views[cid]
        y, x = np.nonzero(mask & view.effective_valid_mask())
        if len(x):
            clouds.append(view.backproject_pixels(y, x))
    if not clouds:
        return []
    points = np.concatenate(clouds)
    proposals = []
    contact_pairs = 0
    attempts = []
    for z in np.quantile(points[:, 2], [0.25, 0.5, 0.75]):
        band = points[np.abs(points[:, 2] - z) < 0.007]
        if len(band) < 24 or z - support_z < min_clearance:
            continue
        for angle in np.arange(0.0, 180.0, 15.0):
            yaw = np.deg2rad(angle)
            axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            tangent = np.array([-axis[1], axis[0], 0.0])
            low, high = np.quantile(band @ axis, [0.03, 0.97])
            width = float(high - low)
            if width < 0.003 or width + 0.014 > max_jaw:
                continue
            center = (
                0.5 * (low + high) * axis
                + np.median(band @ tangent) * tangent
                + [0.0, 0.0, z]
            )
            witnesses = observed_handle_pad_sides(
                record.views.values(), masks, center, axis, width, thickness
            )
            if len(witnesses) != 2:
                continue
            contact_pairs += 1
            placements = []
            for direction in (tangent, -tangent):
                # +Z is the approach axis, +X the closing axis. The pad center
                # can be offset from the effector pose in both remaining axes.
                offsets = [np.zeros(3)]
                if part_contact_samples is not None and part_contact_samples.parent_surface_masks:
                    cal = part_contact_samples.pad_calibration
                    pad_y = np.cross(-direction, axis)
                    midpoint = cal.y_center_local_m * pad_y - cal.z_center_local_m * direction
                    lateral = pad_y * (cal.pad_width_y_m / 4)
                    offsets = [midpoint, midpoint - lateral, midpoint + lateral]
                    if np.linalg.norm(midpoint) > 1e-6:
                        offsets.extend((np.zeros(3), -lateral, lateral))
                placements.extend((center - offset, direction) for offset in offsets)
            for tcp_center, direction in placements:
                if tcp_center[2] - support_z < min_clearance:
                    continue
                pre = tuple(tcp_center + 0.1 * direction)
                target = tuple(tcp_center + 0.022 * direction)
                app = analyzer.evaluator.assess_approach_clearance(
                    pre,
                    target,
                    cursor=record.cursor,
                    corridor_radius_m=0.018,
                    step_m=0.020,
                    safety_margin_m=0.012,
                    robot_link_capsules_world=robot_capsules,
                )
                attempts.append(
                    dict(
                        grasp_xyz_m=tuple(tcp_center),
                        jaw_axis_xyz=tuple(axis),
                        contact_patch_cameras={
                            str(side): cams for side, cams in witnesses.items()
                        },
                        approach=app.to_dict(),
                    )
                )
                note_approach(app)
                if app.decision != "clear":
                    continue
                proposals.append(
                    AffordanceProposal(
                        affordance_type="grasp_handle",
                        target_part="handle",
                        approach_mode="side_radial",
                        grasp_xyz_m=tuple(tcp_center),
                        safe_top_reference_xyz_m=tuple(tcp_center),
                        pregrasp_xyz_m=pre,
                        jaw_yaw_rad=float(yaw),
                        **jaw_aperture_fields(
                            width, width + 0.014, width + 0.014, max_jaw
                        ),
                        clearance_m=app.max_safe_distance_m,
                        table_clearance_m=float(tcp_center[2] - support_z),
                        score=0.5,
                        reason="observed_part_opposing_contact_patches",
                        entity_center_xy_m=tuple(geometry.centroid_xyz_m[:2]),
                        grasp_offset_from_center_xy_m=tuple(
                            tcp_center[:2] - geometry.centroid_xyz_m[:2]
                        ),
                        grasp_mode="handle_radial",
                        approach_axis_xyz=tuple(-direction),
                        jaw_axis_xyz=tuple(axis),
                        approach_clearance=app,
                    )
                )
    metrics["observed_part_contact_pairs"] = contact_pairs
    metrics["observed_part_approach_attempts"] = attempts
    if attempts:
        metrics.setdefault("handle_approach_decisions", []).extend(
            a["approach"]["decision"] for a in attempts
        )
    return proposals
