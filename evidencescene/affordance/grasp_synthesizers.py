"""Standalone contact-mode synthesizers, mask-base parallax helpers, and verdict builders for grasp_pipeline."""
from __future__ import annotations

from dataclasses import replace as _dc_replace
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from evidencescene.affordance.parts import estimate_local_surface_normal_3d
from evidencescene.affordance.types import (
    GRASP_FRAME_CONVENTION,
    AffordanceProposal,
    AffordanceQueryVerdict,
    GraspRejectionTracker,
    HollowRimGeometry3D,
    PriorConsistencyVerdict,
    ProtrudingHandleGeometry3D,
    TaperedNeckGeometry3D,
    jaw_aperture_fields,
)
from evidencescene.spatial_relations import (
    ApproachClearanceVerdict,
    EntityGeometry3D,
    MeasuredAffordanceAnchor,
    ReobservationHint,
    SupportingObservation,
)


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
        # Project world gravity (-Z) into image coordinates so rolled/upside-down wrist cameras stay accurate
        _, d_ref = view.pixel_rays_world(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        down_u = -(float(d_ref[2, 2]) - float(d_ref[0, 2])) if len(d_ref) == 3 else 0.0
        down_v = -(float(d_ref[1, 2]) - float(d_ref[0, 2])) if len(d_ref) == 3 else 1.0
        gn = math.hypot(down_u, down_v)
        g_proj = (us_all * (down_u / gn) + vs_all * (down_v / gn)) if gn > 1e-6 else vs_all.astype(np.float64)
        g_min, g_max = float(g_proj.min()), float(g_proj.max())
        g_span = max(1.0, g_max - g_min)
        bot_sel = g_proj >= (g_max - max(2.0, 0.10 * g_span))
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
        top_sel = g_proj <= (g_min + max(1.0, 0.05 * g_span))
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


def _synthesize_control_part_proposals(
    *,
    evaluator: Any,
    rec: Any,
    primary_cam: str,
    mode_norm: str,
    ext_regions: Mapping[str, np.ndarray],
    ext_scores: Mapping[str, float],
    blocked_parts: set[str],
    support_z: float,
    min_support_clearance_m: float,
    approach_height_m: float,
    strict_jaw_gate: bool,
    eff_max_jaw_m: float,
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None,
    eff_robot_caps: Any,
    near_forbidden: Callable[[tuple[float, float, float]], bool],
    note_approach: Callable[[ApproachClearanceVerdict | None], None],
    best_approach: ApproachClearanceVerdict | None,
) -> tuple[list[AffordanceProposal], ApproachClearanceVerdict | None, bool, bool]:
    """Synthesize rotary knob/dial and normal-press button/switch proposals from external 3D part regions."""
    out: list[AffordanceProposal] = []
    saw_jaw_overflow = False
    saw_normal_unknown = False

    knob_key = next((k for k in ("knob", "dial") if k in ext_regions and k not in blocked_parts and ext_regions[k].size >= 3), None)
    if knob_key is not None and mode_norm in ("auto", "antipodal", "handle_wrap"):
        k_pts = ext_regions[knob_key].reshape(-1, 3)
        kx, ky, kz = float(np.median(k_pts[:, 0])), float(np.median(k_pts[:, 1])), float(np.percentile(k_pts[:, 2], 80))
        safe_z = max(kz - 0.008, support_z + float(min_support_clearance_m))
        if not near_forbidden((kx, ky, kz)) and safe_z <= kz + 0.015:
            span_xy = float(np.hypot(np.ptp(k_pts[:, 0]), np.ptp(k_pts[:, 1])))
            pre_xyz = (kx, ky, float(kz + approach_height_m))
            app = evaluator.assess_approach_clearance(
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
            note_approach(app)
            if strict_jaw_gate and span_xy > eff_max_jaw_m:
                saw_jaw_overflow = True
            elif app.decision == "clear":
                if best_approach is None:
                    best_approach = app
                out.append(
                    AffordanceProposal(
                        approach_clearance=app, affordance_type="rotate_control",
                        target_part=knob_key,
                        approach_mode="top_down",
                        grasp_xyz_m=(kx, ky, safe_z),
                        safe_top_reference_xyz_m=(kx, ky, float(safe_z + 0.008)),
                        pregrasp_xyz_m=pre_xyz,
                        jaw_yaw_rad=0.0,
                        **jaw_aperture_fields(span_xy, span_xy, max(0.015, span_xy) + 0.015, eff_max_jaw_m),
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
    if btn_key is not None and mode_norm in ("normal_press", "auto"):
        b_pts = ext_regions[btn_key].reshape(-1, 3)
        bx, by, bz = float(np.median(b_pts[:, 0])), float(np.median(b_pts[:, 1])), float(np.median(b_pts[:, 2]))
        if not near_forbidden((bx, by, bz)) and (bz - support_z) >= min(float(min_support_clearance_m), 0.004):
            n3 = estimate_local_surface_normal_3d(
                list(rec.views.values()), (bx, by, bz), rec.views[primary_cam].camera_position_m, radius_m=0.045
            )
            if n3 is None:
                saw_normal_unknown = True
            else:
                pre_xyz = (float(bx + 0.07 * n3[0]), float(by + 0.07 * n3[1]), float(bz + 0.07 * n3[2]))
                app = evaluator.assess_approach_clearance(
                    pre_xyz,
                    (float(bx + 0.015 * n3[0]), float(by + 0.015 * n3[1]), float(bz + 0.015 * n3[2])),
                    cursor=rec.cursor, decision_ns=decision_ns, decision_clock_id=decision_clock_id,
                    maximum_age_ns=maximum_age_ns, corridor_radius_m=0.015, step_m=0.020,
                    safety_margin_m=0.010, robot_link_capsules_world=eff_robot_caps,
                )
                note_approach(app)
                if app.decision == "clear":
                    if best_approach is None:
                        best_approach = app
                    out.append(
                        AffordanceProposal(
                            approach_clearance=app, affordance_type="press_control", target_part=btn_key, approach_mode="front_normal",
                            grasp_xyz_m=(bx, by, bz), safe_top_reference_xyz_m=(bx, by, bz), pregrasp_xyz_m=pre_xyz,
                            jaw_yaw_rad=float(np.arctan2(n3[1], n3[0])), required_jaw_width_m=0.0, clearance_m=0.05,
                            table_clearance_m=float(bz - support_z), score=float(0.40 + ext_scores.get(btn_key, 0.0) * 0.20),
                            reason="external_part_region_normal_press_certified", entity_center_xy_m=(bx, by),
                            grasp_offset_from_center_xy_m=(0.0, 0.0), grasp_mode="control",
                            approach_axis_xyz=(-float(n3[0]), -float(n3[1]), -float(n3[2])),
                            top_surface_z_m=float(bz), pinch_z_m=float(bz), grasp_depth_below_top_m=0.0,
                        )
                    )

    return out, best_approach, saw_jaw_overflow, saw_normal_unknown


def _synthesize_thin_and_spherical_proposals(
    *,
    evaluator: Any,
    rec: Any,
    geom: EntityGeometry3D,
    hollow: HollowRimGeometry3D | None,
    entity_mask: np.ndarray,
    zmax: np.ndarray,
    gx0: float,
    gy0: float,
    pitch: float,
    obs_xy: np.ndarray,
    is_hollow_active: bool,
    is_tapered: bool,
    blocked_parts: set[str],
    mode_norm: str,
    strict_jaw_gate: bool,
    eff_max_jaw_m: float,
    eff_min_depth_m: float,
    finger_thickness_m: float,
    support_z: float,
    min_support_clearance_m: float,
    approach_height_m: float,
    parallax_correction: bool,
    ext_scores: Mapping[str, float],
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None,
    eff_robot_caps: Any,
    near_forbidden: Callable[[tuple[float, float, float]], bool],
    note_approach: Callable[[ApproachClearanceVerdict | None], None],
    cross_span_along_yaw: Callable[[float], float],
    best_approach: ApproachClearanceVerdict | None,
) -> tuple[list[AffordanceProposal], ApproachClearanceVerdict | None, bool, bool]:
    """Synthesize thin-edge pinch (utensils/flat boards) and spherical deep-wrap proposals."""
    out: list[AffordanceProposal] = []
    saw_jaw_overflow = False

    aspect_xy = float(geom.major_length_m) / max(float(geom.minor_width_m), 1e-3)
    is_thin_or_flat = (
        not is_hollow_active
        and not is_tapered
        and (
            float(geom.height_m) <= 0.030
            or (float(geom.height_m) <= 0.038 and aspect_xy >= 2.0)
        )
    )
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
    if is_thin_or_flat and "body" not in blocked_parts and mode_norm in ("auto", "antipodal"):
        req_thin_w = float(geom.minor_width_m + 0.006)
        if strict_jaw_gate and req_thin_w > eff_max_jaw_m:
            elev_clr = float(geom.base_z_m - support_z)
            if elev_clr >= (finger_thickness_m + 0.005) and (float(geom.height_m) + 0.008) <= eff_max_jaw_m:
                cx_t, cy_t = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
                minor_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
                edge_z = float(0.5 * (geom.base_z_m + geom.top_z_m))
                for side_sign in (1.0, -1.0):
                    ux = side_sign * math.cos(minor_yaw)
                    uy = side_sign * math.sin(minor_yaw)
                    edge_x = cx_t + 0.5 * float(geom.minor_width_m) * ux
                    edge_y = cy_t + 0.5 * float(geom.minor_width_m) * uy
                    if near_forbidden((edge_x, edge_y, edge_z)):
                        continue
                    if len(obs_xy) > 0:
                        probe_xy = np.array([edge_x + 0.015 * ux, edge_y + 0.015 * uy], dtype=np.float64)
                        side_clr = float(np.min(np.linalg.norm(obs_xy - probe_xy, axis=1))) - 0.5 * finger_thickness_m
                        if side_clr < 0.003:
                            continue
                    pre_xyz = (float(edge_x + approach_height_m * ux), float(edge_y + approach_height_m * uy), edge_z)
                    app_side = evaluator.assess_approach_clearance(
                        pre_xyz,
                        (float(edge_x + 0.015 * ux), float(edge_y + 0.015 * uy), edge_z),
                        cursor=rec.cursor,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        maximum_age_ns=maximum_age_ns,
                        corridor_radius_m=0.018,
                        step_m=0.020,
                        safety_margin_m=0.010,
                        robot_link_capsules_world=eff_robot_caps,
                    )
                    note_approach(app_side)
                    if app_side.decision != "clear":
                        continue
                    if best_approach is None:
                        best_approach = app_side
                    out.append(
                        AffordanceProposal(
                            approach_clearance=app_side, affordance_type="grasp_body", target_part="body", approach_mode="side_radial",
                            grasp_xyz_m=(edge_x, edge_y, edge_z), safe_top_reference_xyz_m=(edge_x, edge_y, float(geom.top_z_m)),
                            pregrasp_xyz_m=pre_xyz, jaw_yaw_rad=minor_yaw,
                            **jaw_aperture_fields(geom.height_m, geom.height_m + 0.008, geom.height_m + 0.012, eff_max_jaw_m),
                            clearance_m=float(elev_clr), table_clearance_m=float(edge_z - support_z),
                            score=float(0.14 + ext_scores.get("body", 0.0) * 0.20),
                            reason="thin_edge_side_straddle_certified", entity_center_xy_m=(cx_t, cy_t),
                            grasp_offset_from_center_xy_m=(float(edge_x - cx_t), float(edge_y - cy_t)),
                            grasp_mode="thin_edge_pinch", approach_axis_xyz=(-ux, -uy, 0.0),
                            top_surface_z_m=float(max(geom.top_z_m, edge_z)), pinch_z_m=float(edge_z),
                            grasp_depth_below_top_m=round(max(0.0, float(max(geom.top_z_m, edge_z)) - float(edge_z)), 6),
                        )
                    )
            else:
                saw_jaw_overflow = True
        else:
            cx_t, cy_t = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
            minor_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
            thin_table_floor = min(float(min_support_clearance_m), max(0.004, 0.35 * float(geom.height_m)))
            safe_z = max(float(geom.top_z_m) - max(eff_min_depth_m, 0.55 * float(geom.height_m)), support_z + thin_table_floor)
            safe_z = min(safe_z, float(geom.top_z_m) - 0.002) if float(geom.height_m) > 0.004 else float(geom.top_z_m)
            pre_xyz = (cx_t, cy_t, float(geom.top_z_m + approach_height_m))
            if not near_forbidden((cx_t, cy_t, safe_z)):
                app = evaluator.assess_approach_clearance(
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
                note_approach(app)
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
                        out.append(
                            AffordanceProposal(
                                approach_clearance=app, affordance_type="grasp_body",
                                target_part="body",
                                approach_mode="top_down",
                                grasp_xyz_m=(cx_t, cy_t, float(safe_z)),
                                safe_top_reference_xyz_m=(cx_t, cy_t, float(geom.top_z_m)),
                                pregrasp_xyz_m=pre_xyz,
                                jaw_yaw_rad=cand_yaw,
                                **jaw_aperture_fields(geom.minor_width_m, geom.minor_width_m + 0.006, geom.minor_width_m + 0.012, eff_max_jaw_m),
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
    if is_spherical_convex and "body" not in blocked_parts and mode_norm in ("auto", "antipodal"):
        req_sph_w = float(geom.minor_width_m + 0.006)
        if strict_jaw_gate and req_sph_w > eff_max_jaw_m:
            saw_jaw_overflow = True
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
            if not near_forbidden((cx_s, cy_s, safe_z)):
                app = evaluator.assess_approach_clearance(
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
                note_approach(app)
                if app.decision == "clear":
                    if best_approach is None:
                        best_approach = app
                    base_yaw = float(geom.principal_axis_yaw_rad + 0.5 * math.pi)
                    for deg in (0.0, 45.0, 90.0, 135.0):
                        cand_yaw = float(base_yaw + math.radians(deg))
                        c_span = cross_span_along_yaw(cand_yaw)
                        if strict_jaw_gate and (c_span + 0.006) > eff_max_jaw_m:
                            continue
                        ux, uy = math.cos(cand_yaw), math.sin(cand_yaw)
                        half_span = 0.5 * c_span + 0.5 * finger_thickness_m + 0.005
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
                        out.append(
                            AffordanceProposal(
                                approach_clearance=app, affordance_type="grasp_body", target_part="body", approach_mode="top_down",
                                grasp_xyz_m=(cx_s, cy_s, float(safe_z)), safe_top_reference_xyz_m=(cx_s, cy_s, float(geom.top_z_m)),
                                pregrasp_xyz_m=pre_xyz, jaw_yaw_rad=cand_yaw,
                                **jaw_aperture_fields(c_span, c_span + 0.006, c_span + 0.015, eff_max_jaw_m),
                                clearance_m=float(jaw_clr), table_clearance_m=float(safe_z - support_z),
                                score=float(jaw_clr + 0.08 + ext_scores.get("body", 0.0) * 0.20),
                                reason="spherical_deep_wrap_certified", entity_center_xy_m=(cx_s, cy_s),
                                grasp_offset_from_center_xy_m=(0.0, 0.0), grasp_mode="spherical_deep_wrap",
                                approach_axis_xyz=(0.0, 0.0, -1.0), top_surface_z_m=float(max(geom.top_z_m, safe_z)),
                                pinch_z_m=float(safe_z),
                                grasp_depth_below_top_m=round(max(0.0, float(max(geom.top_z_m, safe_z)) - float(safe_z)), 6),
                                base_contact_xy_m=geom.base_contact_xy_m, standing_axis_xyz=geom.standing_axis_xyz,
                                parallax_corrected=bool(sph_parallax),
                            )
                        )

    return out, best_approach, saw_jaw_overflow, is_thin_or_flat


def _build_ready_or_unknown_grasp_verdict(
    *,
    evaluator: Any,
    rec: Any,
    entity_id: str,
    mode_norm: str,
    geom: EntityGeometry3D,
    hollow: HollowRimGeometry3D | None,
    handle: ProtrudingHandleGeometry3D | None,
    neck: TaperedNeckGeometry3D | None,
    prior_verdict: PriorConsistencyVerdict,
    proposals: list[AffordanceProposal],
    best_approach: ApproachClearanceVerdict | None,
    g_verdict: Any,
    supporting: tuple[SupportingObservation, ...],
    decision_ns: int | None,
    decision_clock_id: str | None,
    fresh_status: str,
    fresh_metrics: Mapping[str, Any],
    mode_metrics: Mapping[str, Any],
    reach_metrics: Mapping[str, Any],
    isolation_metrics: Mapping[str, Any],
    blocked_parts: set[str],
    clearance_checked: bool,
    rejections: GraspRejectionTracker,
    publish_anchors: bool,
) -> AffordanceQueryVerdict:
    """Assemble the final ready/unknown AffordanceQueryVerdict for a non-empty ranked proposal list."""
    # Epistemic honesty: never certify "ready" when ClearanceField checked neighbors and ALL proposals are "unknown"!
    if clearance_checked and all(p.neighbor_clearance_decision == "unknown" for p in proposals):
        return AffordanceQueryVerdict(
            decision="unknown", entity_id=entity_id, contact_mode=mode_norm, entity_geometry=geom,
            hollow_rim=hollow, prior_consistency=prior_verdict, proposals=tuple(proposals),
            approach_clearance=best_approach, scene_cursor=rec.cursor, supporting_observations=supporting,
            decision_ns=decision_ns, decision_clock_id=decision_clock_id, freshness_status=fresh_status,
            reason="neighbor_clearance_unknown_requires_reobservation",
            missing_evidence=(f"unoccluded_grasp_neighborhood:{entity_id}",),
            reobservation_hint=ReobservationHint(
                missing_evidence=(f"unoccluded_grasp_neighborhood:{entity_id}",),
                target_entity_id=entity_id, region_id=None, recommended_camera_role="mobile",
                recommended_camera_id=evaluator._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=(float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1]), float(geom.top_z_m + 0.24)),
                reason="ClearanceField could not observe neighbor clearance around any candidate grasp; re-observe from an unobstructed viewpoint.",
            ),
            metrics={
                **fresh_metrics, **prior_verdict.metrics, **mode_metrics,
                "neighbor_clearance_checked": True, "neighbor_blocked_count": int(rejections.neighbor_collision),
                **reach_metrics, **isolation_metrics, **rejections.to_metrics(),
            },
            protruding_handle=handle, tapered_neck=neck, ungraspable_exceeds_jaw_width=False,
            grasp_frame_convention=GRASP_FRAME_CONVENTION,
        )
    top_prop = proposals[0]
    best_approach = top_prop.approach_clearance
    if publish_anchors:
        evaluator.set_entity_affordance_anchors(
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
        contact_mode=mode_norm,
        entity_geometry=geom,
        hollow_rim=hollow,
        prior_consistency=prior_verdict,
        proposals=tuple(proposals),
        approach_clearance=top_prop.approach_clearance,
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
            **mode_metrics,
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


def _find_fov_bounded_approach_height(
    *,
    clearance_field: Any | None,
    clearance_field_version: int | None,
    tool_capsules_local: Sequence[Any] | None,
    geom: EntityGeometry3D,
    resolved_obb: Any | None,
    support_z: float,
    min_support_clearance_m: float,
    approach_height_m: float,
    robot_link_capsules_world: Sequence[Any] | None,
    surface_owner: tuple[str, str] | None = None,
) -> float:
    """Clamp default vertical approach height when the full registered tool capsule exits camera FOV."""
    if not tool_capsules_local or clearance_field is None or not hasattr(clearance_field, "evaluate_tool_pose_clearance"):
        return float(approach_height_m)
    req_h = float(approach_height_m)
    min_h = 0.032
    if req_h <= min_h + 1e-4:
        return req_h

    cx = float(geom.centroid_xyz_m[0])
    cy = float(geom.centroid_xyz_m[1])
    top_z = float(geom.top_z_m)
    bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in geom.bounds_xyz_m)
    excl_bounds_xyz = (bx0, bx1, by0, by1, min(bz0, float(support_z)), bz1)
    sup_margin = min(0.015, max(0.006, float(min_support_clearance_m)))

    def _eval_h(h_val: float) -> dict[str, Any]:
        # Standard top-down grasp frame: +Z_tool = (0, 0, -1), +X_tool = (1, 0, 0), +Y_tool = (0, -1, 0)
        T_ref = np.array(
            [
                [1.0, 0.0, 0.0, cx],
                [0.0, -1.0, 0.0, cy],
                [0.0, 0.0, -1.0, top_z + float(h_val)],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        eval_kw: dict[str, Any] = {
            "field_version": clearance_field_version,
            "exclude_entity_obb": resolved_obb,
            "exclude_bounds_xyz": excl_bounds_xyz,
            "support_plane_z_m": support_z,
            "support_clearance_margin_m": sup_margin,
            "robot_link_capsules_world": robot_link_capsules_world,
        }
        if surface_owner is not None:
            eval_kw["surface_owner"] = surface_owner
        return clearance_field.evaluate_tool_pose_clearance(
            T_ref,
            tool_capsules_local,
            **eval_kw,
        )

    base_res = _eval_h(req_h)
    if base_res.get("decision") == "unchecked" or base_res.get("in_fov_all", True):
        return req_h

    # Search descending vertical clearance heights for the highest standoff keeping 100% of tool in FOV
    d_try = req_h - 0.010
    while d_try >= min_h - 1e-6:
        h_c = max(min_h, d_try)
        r_c = _eval_h(h_c)
        if r_c.get("in_fov_all", False) and r_c.get("decision") != "blocked":
            return round(float(h_c), 5)
        if h_c <= min_h + 1e-6:
            break
        d_try -= 0.010
    return req_h


def _certify_pregrasp_tool_envelopes(
    proposals: Sequence[AffordanceProposal],
    *,
    evaluator: Any,
    rec: Any,
    geom: EntityGeometry3D,
    resolved_obb: Any | None,
    support_z: float,
    min_support_clearance_m: float,
    clearance_field: Any | None,
    clearance_field_version: int | None,
    tool_capsules_local: Sequence[Any] | None,
    robot_link_capsules_world: Sequence[Any] | None,
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None,
    rejections: GraspRejectionTracker,
    surface_owner: tuple[str, str] | None = None,
) -> tuple[list[AffordanceProposal], dict[str, Any], dict[str, Any] | None]:
    """Verify each proposal's registered tool-capsule envelope at pregrasp_pose_4x4.

    If a candidate's pregrasp tool capsule exits the observing camera FOV or collides with an
    overhead obstacle, searches descending safe standoffs along the exact certified approach axis
    (down to >= 3.0 cm above the object top surface). Fails closed when NO safe standoff keeps
    the registered tool envelope inside observed FOV / free of external occlusion.
    """
    if (
        not proposals
        or not tool_capsules_local
        or clearance_field is None
        or not hasattr(clearance_field, "evaluate_tool_pose_clearance")
    ):
        return list(proposals), {}, None

    bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in geom.bounds_xyz_m)
    excl_bounds_xyz = (bx0, bx1, by0, by1, min(bz0, float(support_z)), bz1)
    sup_margin = min(0.015, max(0.006, float(min_support_clearance_m)))

    certified: list[AffordanceProposal] = []
    adjusted_count = 0
    fov_rejected_count = 0
    first_unknown: dict[str, Any] | None = None

    def _eval_pose(pose_4x4: np.ndarray) -> dict[str, Any]:
        eval_kw: dict[str, Any] = {
            "field_version": clearance_field_version,
            "exclude_entity_obb": resolved_obb,
            "exclude_bounds_xyz": excl_bounds_xyz,
            "support_plane_z_m": support_z,
            "support_clearance_margin_m": sup_margin,
            "robot_link_capsules_world": robot_link_capsules_world,
        }
        if surface_owner is not None:
            eval_kw["surface_owner"] = surface_owner
        return clearance_field.evaluate_tool_pose_clearance(
            pose_4x4,
            tool_capsules_local,
            **eval_kw,
        )

    for pr in proposals:
        if pr.pregrasp_pose_4x4 is None:
            certified.append(pr)
            continue
        T_pre = np.asarray(pr.pregrasp_pose_4x4, dtype=np.float64).reshape(4, 4)
        base_res = _eval_pose(T_pre)
        b_dec = str(base_res.get("decision", "unchecked"))
        if b_dec == "unchecked":
            certified.append(pr)
            continue
        if b_dec in ("clear", "self_occluded_in_fov") and bool(base_res.get("in_fov_all", False)):
            certified.append(pr)
            continue

        # Attempt descending safe standoffs along the exact certified approach axis
        g_xyz = np.asarray(pr.grasp_xyz_m, dtype=np.float64).reshape(3)
        p_xyz = np.asarray(pr.pregrasp_xyz_m, dtype=np.float64).reshape(3)
        d_vec = p_xyz - g_xyz
        cur_dist = float(np.linalg.norm(d_vec))
        if cur_dist > 1e-4:
            back_dir = d_vec / cur_dist
        else:
            app_ax = np.asarray(pr.approach_axis_xyz, dtype=np.float64).reshape(3)
            an = float(np.linalg.norm(app_ax))
            back_dir = -(app_ax / an) if an > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        top_ref_z = float(pr.top_surface_z_m) if pr.top_surface_z_m is not None else float(geom.top_z_m)
        if float(back_dir[2]) >= 0.50:
            z_floor = max(top_ref_z + 0.030, float(g_xyz[2]) + 0.035)
            min_dist = max(0.035, (z_floor - float(g_xyz[2])) / float(back_dir[2]))
        else:
            min_dist = max(0.035, 0.5 * cur_dist)

        found_pr: AffordanceProposal | None = None
        last_res = base_res
        any_unknown = b_dec == "unknown" or not bool(base_res.get("in_fov_all", True))

        if cur_dist > min_dist + 0.003:
            d_try = cur_dist - 0.010
            while d_try >= min_dist - 1e-6:
                eff_d = max(min_dist, d_try)
                cand_pre = g_xyz + eff_d * back_dir
                T_try = T_pre.copy()
                T_try[:3, 3] = cand_pre
                r_try = _eval_pose(T_try)
                last_res = r_try
                dec_try = str(r_try.get("decision", "unknown"))
                if dec_try == "unknown" or not bool(r_try.get("in_fov_all", True)):
                    any_unknown = True
                if dec_try in ("clear", "self_occluded_in_fov") and bool(r_try.get("in_fov_all", False)):
                    # Re-verify corridor clearance from the adjusted pregrasp to the approach entry point
                    orig_tgt = np.asarray(pr.approach_clearance.target_xyz_m, dtype=np.float64).reshape(3)
                    if float(np.linalg.norm(cand_pre - orig_tgt)) < 0.008:
                        entry_pt = g_xyz + max(0.012, eff_d - 0.020) * back_dir
                    else:
                        entry_pt = orig_tgt
                    app_try = evaluator.assess_approach_clearance(
                        (float(cand_pre[0]), float(cand_pre[1]), float(cand_pre[2])),
                        (float(entry_pt[0]), float(entry_pt[1]), float(entry_pt[2])),
                        cursor=rec.cursor,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        maximum_age_ns=maximum_age_ns,
                        corridor_radius_m=0.018,
                        step_m=0.020,
                        safety_margin_m=0.010,
                        robot_link_capsules_world=robot_link_capsules_world,
                    )
                    if app_try.decision == "clear":
                        new_pre_tuple = (
                            round(float(cand_pre[0]), 5),
                            round(float(cand_pre[1]), 5),
                            round(float(cand_pre[2]), 5),
                        )
                        new_pose_4x4 = tuple(
                            tuple(round(float(T_try[ri, ci]), 6) for ci in range(4))
                            for ri in range(4)
                        )
                        found_pr = _dc_replace(
                            pr,
                            pregrasp_xyz_m=new_pre_tuple,
                            pregrasp_pose_4x4=new_pose_4x4,
                            approach_clearance=app_try,
                        )
                        adjusted_count += 1
                        break
                if eff_d <= min_dist + 1e-6:
                    break
                d_try -= 0.010

        if found_pr is not None:
            certified.append(found_pr)
        else:
            if any_unknown:
                fov_rejected_count += 1
                if first_unknown is None:
                    first_unknown = base_res if (b_dec == "unknown" or not bool(base_res.get("in_fov_all", True))) else last_res
            else:
                rejections.record("approach_blocked")

    diag_metrics: dict[str, Any] = {
        "pregrasp_tool_envelope_checked": True,
        "pregrasp_adjusted_for_tool_fov_count": int(adjusted_count),
        "pregrasp_tool_envelope_unobserved_count": int(fov_rejected_count),
    }
    return certified, diag_metrics, first_unknown
