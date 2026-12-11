"""6-DoF finger-pad collision checks, rim-pinch & reach-aware grasp synthesis, ClearanceField ranking, and rejection lattice."""

from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from evidencescene.affordance.types import (
    GRASP_FRAME_CONVENTION,
    AffordanceProposal, jaw_aperture_fields,
    AffordanceQueryVerdict,
    GraspRejectionTracker,
    HollowRimGeometry3D,
    PriorConsistencyVerdict,
    ProtrudingHandleGeometry3D,
    TaperedNeckGeometry3D,
    _build_grasp_pose_4x4,
)
from evidencescene.spatial_relations import (
    AlternativeViewpoint,
    ApproachClearanceVerdict,
    EntityGeometry3D,
    ReobservationHint,
    SupportingObservation,
    _shaft_xy_at_z,
)


@dataclass(frozen=True)
class _HandleReobservation:
    """What is still needed to certify a handle wrap, without cycling one camera between faces."""

    missing_evidence: tuple[str, ...]
    region_id: str | None
    camera_role: str
    camera_id: str | None
    viewpoint: tuple[float, float, float] | None
    unobserved_centroid: tuple[float, float, float] | None
    advice: str
    repositioning_supported: bool
    occupied_missing: bool = False
    alternatives: tuple[AlternativeViewpoint, ...] = ()


def _handle_contact_reobservation(
    entity_id: str,
    handle: ProtrudingHandleGeometry3D,
    witnesses: Sequence[Mapping[str, Any]],
    views: Mapping[str, Any],
    occupied_sides: Sequence[Sequence[int]] = (),
) -> _HandleReobservation:
    """Describe the missing opposing pad faces and which camera could supply them.

    Both faces must be witnessed at the same scene cursor, so a camera that alone witnesses an
    already observed face is never recommended for a move: doing so would discard that evidence
    and make the next query ask for the face that was just seen. When every movable camera is
    such a sole witness the hint names no camera and no viewpoint and says why. A face whose
    outward pad space is already occupied by measured material cannot be witnessed at all, so no
    viewpoint is offered for it either.
    """
    center = np.asarray(handle.handle_center_xyz_m, dtype=np.float64)
    dx, dy = handle.handle_direction_xy
    axis = np.asarray([-dy, dx, 0.0], dtype=np.float64)
    candidates = list(witnesses) or [{}]
    best_index = max(range(len(candidates)), key=lambda i: len(candidates[i]))
    best = candidates[best_index]
    occupied = set(occupied_sides[best_index]) if len(occupied_sides) > best_index else set()
    missing_sides = [side for side in (-1, 1) if str(side) not in best]
    observed_sides = [side for side in (-1, 1) if side not in missing_sides]
    mobile = [v for v in views.values() if v.camera_role in ("wrist", "eye_in_hand", "mobile", "mobile_wrist")]
    sole_witnesses = {
        str(cam)
        for side in observed_sides
        for cam in (set(best.get(str(side)) or ()) if len(set(best.get(str(side)) or ())) == 1 else set())
    }
    half_width = 0.5 * float(getattr(handle, "handle_width_m", 0.0) or 0.0)
    advice = ("Both opposing pad faces and the depth in the outward finger space must be witnessed at the "
              "same scene cursor; one face alone cannot certify a handle wrap.")
    region_id = f"{entity_id}:handle_contact_side_{missing_sides[0]:+d}" if missing_sides else None
    unobserved = (tuple(float(v) for v in (center + half_width * missing_sides[0] * axis))
                  if missing_sides else None)
    open_sides = [side for side in missing_sides if side not in occupied]
    alternatives = [
        (str(v.camera_id) in sole_witnesses, float(np.linalg.norm(np.asarray(v.camera_position_m) - point)),
         str(v.camera_id), tuple(float(c) for c in point), str(v.camera_role))
        for side in open_sides
        for point in [center + .22 * side * axis + np.array([0., 0., .035])]
        for v in mobile
    ]
    preserving = [a for a in alternatives if not a[0]]
    occupied_missing = bool(missing_sides) and not open_sides
    ranked = sorted(preserving, key=lambda a: (a[1], a[2]))
    alternatives_out: tuple[AlternativeViewpoint, ...] = ()
    if ranked:
        _, _, camera_id, viewpoint, camera_role = ranked[0]
        alternatives_out = tuple(
            AlternativeViewpoint(camera_id=a[2], camera_role=a[4], viewpoint_xyz_m=a[3], reposition_distance_m=a[1])
            for a in ranked[1:5]
        )
        advice += " EvidenceScene does not certify reachability or IK; choose among the alternatives you can reach."
    elif alternatives:
        camera_id, viewpoint, camera_role = None, None, "mobile"
        advice += (" Every movable camera already witnesses the opposite face, so moving one would discard "
                   "that evidence; supply a second calibrated view of the missing side at the same exposure.")
    else:
        camera_id, viewpoint, camera_role = None, None, "mobile"
        if occupied_missing:
            advice += (" The outward pad space on the missing side is already occupied by measured material, so no "
                       "view can witness that contact face while it stays occupied; verify the hold from measured "
                       "motion instead of re-observing the grasp.")
        else:
            advice += " No movable calibrated camera is available to observe the missing side."
    return _HandleReobservation(
        missing_evidence=tuple(f"opposing_handle_contact_surface_side_{side:+d}:{entity_id}" for side in missing_sides),
        region_id=region_id, camera_role=camera_role, camera_id=camera_id, viewpoint=viewpoint,
        unobserved_centroid=unobserved, advice=advice, repositioning_supported=bool(mobile),
        occupied_missing=occupied_missing, alternatives=alternatives_out,
    )


def _evaluate_6dof_finger_pads_world(
    grasp_xyz: tuple[float, float, float],
    approach_axis_xyz: tuple[float, float, float],
    jaw_axis_xyz: tuple[float, float, float],
    *,
    open_jaw_span_m: float,
    closed_jaw_span_m: float,
    finger_thickness_m: float,
    finger_pad_length_m: float,
    support_plane_z_m: float,
    entity_mask: np.ndarray,
    zmax: np.ndarray,
    gx0: float,
    gy0: float,
    pitch_m: float,
    obs_xy: np.ndarray,
    pad_width_m: float = 0.014,
    tip_overhang_m: float = 0.002,
    min_support_pad_clearance_m: float = 0.0015,
) -> tuple[bool, float, float, tuple[float, float, float], tuple[float, float, float], str]:
    """Explicitly validate BOTH open & closed left/right 3D finger-pad boxes against table, object, and neighbors.

    Returns ``(ok, support_clearance_m, neighbor_clearance_m, x_ax_unit, z_ax_unit, reason)``.
    """
    z_vec = np.asarray(approach_axis_xyz, dtype=np.float64).reshape(3)
    zn = float(np.linalg.norm(z_vec))
    z_ax = (z_vec / zn) if zn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    x_in = np.asarray(jaw_axis_xyz, dtype=np.float64).reshape(3)
    x_proj = x_in - float(np.dot(x_in, z_ax)) * z_ax
    xn = float(np.linalg.norm(x_proj))
    if xn <= 1e-6:
        return False, -1.0, 0.0, (1.0, 0.0, 0.0), (float(z_ax[0]), float(z_ax[1]), float(z_ax[2])), "degenerate_jaw_axis"
    x_ax = x_proj / xn
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= max(1e-9, float(np.linalg.norm(y_ax)))

    g = np.asarray(grasp_xyz, dtype=np.float64).reshape(3)
    x_t = (float(x_ax[0]), float(x_ax[1]), float(x_ax[2]))
    z_t = (float(z_ax[0]), float(z_ax[1]), float(z_ax[2]))

    # 1. Check all 8 corners of BOTH open-jaw and closed-jaw left & right 3D finger-pad boxes against support plane
    eff_closed = max(0.004, float(closed_jaw_span_m))
    if float(open_jaw_span_m) < eff_closed + 0.004:
        return False, 0.0, 0.0, x_t, z_t, "object_exceeds_open_jaw_span"
    eff_open = float(open_jaw_span_m)
    f_t = max(0.004, float(finger_thickness_m))
    pad_l = max(0.015, float(finger_pad_length_m))
    half_pw = 0.5 * max(0.006, float(pad_width_m))
    tip_ov = max(0.0, float(tip_overhang_m))

    min_corner_z = float("inf")
    open_pad_probes: list[np.ndarray] = []
    for span in (eff_open, eff_closed):
        half_s = 0.5 * span
        for side in (-1.0, 1.0):
            sx_pair = (side * half_s, side * (half_s + f_t))
            for sx in sx_pair:
                for sy in (-half_pw, half_pw):
                    for sz in (-pad_l, tip_ov):
                        cz = float(g[2] + sx * x_ax[2] + sy * y_ax[2] + sz * z_ax[2])
                        if cz < min_corner_z:
                            min_corner_z = cz
            if span == eff_open:
                s_mid = side * (half_s + 0.5 * f_t)
                open_pad_probes.append(g + s_mid * x_ax)
                open_pad_probes.append(g + s_mid * x_ax - 0.45 * pad_l * z_ax)

    sup_clr = float(min_corner_z - float(support_plane_z_m))
    if sup_clr < float(min_support_pad_clearance_m):
        return False, sup_clr, 0.0, x_t, z_t, "finger_pad_collides_with_support_plane"

    # 2. Check object-volume engagement: BOTH closed fingertips must straddle observed entity height (no floating over 1cm fork!)
    # Sample at center AND both closed fingertip XY projections so hollow/side-viewed vessels aren't misread at their empty core.
    nx_g, ny_g = entity_mask.shape
    local_zs: list[float] = []
    sample_pts = (g, g + 0.5 * eff_closed * x_ax, g - 0.5 * eff_closed * x_ax)
    for sp in sample_pts:
        ix_s = int(math.floor((sp[0] - gx0) / pitch_m))
        iy_s = int(math.floor((sp[1] - gy0) / pitch_m))
        for di in range(-2, 3):
            for dj in range(-2, 3):
                ii, jj = ix_s + di, iy_s + dj
                if 0 <= ii < nx_g and 0 <= jj < ny_g and entity_mask[ii, jj]:
                    zv = float(zmax[ii, jj])
                    if math.isfinite(zv):
                        local_zs.append(zv)
    if not local_zs:
        return False, sup_clr, 0.0, x_t, z_t, "grasp_point_misses_entity_volume"
    local_top_z = float(max(local_zs))
    tip_l_z = float(g[2] + 0.5 * eff_closed * x_ax[2])
    tip_r_z = float(g[2] - 0.5 * eff_closed * x_ax[2])
    if max(tip_l_z, tip_r_z) > (local_top_z + 0.004):
        return False, sup_clr, 0.0, x_t, z_t, "tilted_finger_lifts_above_object_volume"
    if min(tip_l_z, tip_r_z) < (float(support_plane_z_m) + float(min_support_pad_clearance_m)):
        return False, sup_clr, 0.0, x_t, z_t, "closed_finger_collides_with_support_plane"

    # 3. Check open-jaw finger pads against non-entity neighbor obstacles
    if len(obs_xy) > 0:
        min_nb = float("inf")
        for pr_p in open_pad_probes:
            d_nb = float(np.min(np.linalg.norm(obs_xy - pr_p[:2], axis=1))) - 0.5 * f_t
            if d_nb < min_nb:
                min_nb = d_nb
        if min_nb < 0.003:
            return False, sup_clr, min_nb, x_t, z_t, "open_finger_pad_blocked_by_neighbor"
        nb_clr = float(min_nb)
    else:
        nb_clr = 0.10

    return True, sup_clr, nb_clr, x_t, z_t, "ok"


def _synthesize_rim_pinch_proposals(
    *,
    evaluator: Any,
    rec: Any,
    hollow: HollowRimGeometry3D,
    entity_mask: np.ndarray,
    zmax: np.ndarray,
    obs: np.ndarray,
    obs_xy: np.ndarray,
    gx0: float,
    gy0: float,
    pitch: float,
    support_z: float,
    eff_min_depth_m: float,
    min_support_clearance_m: float,
    eff_max_jaw_m: float,
    strict_jaw_gate: bool,
    open_jaw_span_m: float | None,
    finger_thickness_m: float,
    finger_pad_length_m: float,
    approach_height_m: float,
    base_xy_m: tuple[float, float] | None,
    r_vertical_max_m: float | None,
    preferred_reach_range_m: tuple[float, float] | None = None,
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None,
    ext_scores: Mapping[str, float],
    near_forbidden: Callable[[tuple[float, float, float]], bool],
    best_approach: ApproachClearanceVerdict | None,
    robot_link_capsules_world: Sequence[Any] | None = None,
    on_approach_unknown: Callable[[ApproachClearanceVerdict], None] | None = None,
) -> tuple[list[AffordanceProposal], ApproachClearanceVerdict | None, bool]:
    """Synthesize thin-wall 6-DoF ``rim_pinch`` grasps across 16 measured angular rim sectors."""
    proposals: list[AffordanceProposal] = []
    rim_jaw_cap = float(min(eff_max_jaw_m, float(open_jaw_span_m))) if open_jaw_span_m is not None else float(eff_max_jaw_m)
    if strict_jaw_gate and float(hollow.wall_thickness_m + 0.006) > rim_jaw_cap:
        return proposals, best_approach, True

    cx_r, cy_r = hollow.center_xy_m
    grasp_depth = max(0.015, eff_min_depth_m)
    ent_ix_r, ent_iy_r = np.where(entity_mask)
    ent_wx_r = gx0 + (ent_ix_r + 0.5) * pitch
    ent_wy_r = gy0 + (ent_iy_r + 0.5) * pitch
    ent_wz_r = zmax[ent_ix_r, ent_iy_r]
    rim_band_m = ent_wz_r >= (float(hollow.rim_z_m) - 0.020)
    rb_wx = ent_wx_r[rim_band_m]
    rb_wy = ent_wy_r[rim_band_m]
    rb_wz = ent_wz_r[rim_band_m]
    rb_ang = np.arctan2(rb_wy - cy_r, rb_wx - cx_r) if len(rb_wx) > 0 else np.zeros((0,), dtype=np.float64)
    rb_rad = np.hypot(rb_wx - cx_r, rb_wy - cy_r) if len(rb_wx) > 0 else np.zeros((0,), dtype=np.float64)

    rim_pad_len = max(0.015, float(finger_pad_length_m))
    rim_open_span = (
        float(open_jaw_span_m)
        if open_jaw_span_m is not None
        else float(min(eff_max_jaw_m, max(hollow.wall_thickness_m + 0.024, 0.045)))
    )
    n_rim_sec = 16
    half_sec_rad = math.pi / float(n_rim_sec)
    nx_z, ny_z = zmax.shape
    ent_r_ctr_rim = (
        math.hypot(float(cx_r) - float(base_xy_m[0]), float(cy_r) - float(base_xy_m[1]))
        if base_xy_m is not None
        else 0.0
    )

    for s_idx in range(n_rim_sec):
        theta = float(s_idx * (2.0 * math.pi / float(n_rim_sec)))
        if theta > math.pi:
            theta -= 2.0 * math.pi
        ux, uy = float(math.cos(theta)), float(math.sin(theta))
        if len(rb_wx) > 0:
            d_ang = np.abs((rb_ang - theta + math.pi) % (2.0 * math.pi) - math.pi)
            in_sec = d_ang <= (half_sec_rad * 1.15)
        else:
            in_sec = np.zeros((0,), dtype=bool)

        min_sec_pts = 2 if float(hollow.rim_radius_m) < 0.040 else 3
        if int(np.sum(in_sec)) < min_sec_pts:
            continue
        sec_r = rb_rad[in_sec]
        sec_z = rb_wz[in_sec]
        r_med = float(np.median(sec_r))
        rx = float(cx_r + r_med * ux)
        ry = float(cy_r + r_med * uy)
        loc_rim_z = float(np.percentile(sec_z, 80.0))
        loc_wall_t = float(
            np.clip(float(np.percentile(sec_r, 90.0) - np.percentile(sec_r, 10.0)) + pitch, 0.005, 0.035)
        )

        if strict_jaw_gate and (loc_wall_t + 0.006) > rim_jaw_cap:
            continue

        safe_z = max(loc_rim_z - grasp_depth, support_z + min_support_clearance_m)
        t_clr = float(safe_z - support_z)
        if t_clr < 0.002:
            continue
        if near_forbidden((rx, ry, safe_z)):
            continue

        outer_pad_offset = 0.5 * loc_wall_t + 0.5 * finger_thickness_m + 0.005
        p_out = np.array([rx + outer_pad_offset * ux, ry + outer_pad_offset * uy], dtype=np.float64)
        out_clr = (
            float(np.min(np.linalg.norm(obs_xy - p_out, axis=1))) - 0.5 * finger_thickness_m
            if len(obs_xy) > 0
            else 0.10
        )
        if out_clr < 0.005:
            continue

        # Verify inner cavity finger pad clears the interior: either heightfield shows lower interior
        # OR a calibrated view positively observes free space along the ray at rim lip height (fail closed if occluded!)
        inner_off = 0.5 * loc_wall_t + 0.5 * finger_thickness_m + 0.004
        in_x = rx - inner_off * ux
        in_y = ry - inner_off * uy
        ix_in = int(math.floor((in_x - gx0) / pitch))
        iy_in = int(math.floor((in_y - gy0) / pitch))
        if 0 <= ix_in < nx_z and 0 <= iy_in < ny_z and obs[ix_in, iy_in]:
            z_in = float(zmax[ix_in, iy_in])
            if not math.isfinite(z_in) or z_in > (loc_rim_z - 0.006):
                continue
        else:
            inner_ray_free = False
            probe_in = np.array([in_x, in_y, loc_rim_z - 0.006], dtype=np.float64)
            for vw in rec.views.values():
                proj_in = vw.project_world_to_pixel(probe_in)
                if proj_in is None:
                    continue
                uf_i, vf_i, z_exp_i = proj_in
                if not (0.0 <= uf_i < float(vw.image_width) and 0.0 <= vf_i < float(vw.image_height)):
                    continue
                ui_i = min(vw.image_width - 1, max(0, int(round(uf_i))))
                vi_i = min(vw.image_height - 1, max(0, int(round(vf_i))))
                if vw.is_pixel_valid(ui_i, vi_i) and float(vw.depth_m[vi_i, ui_i]) > z_exp_i + 0.008:
                    inner_ray_free = True
                    break
                if vw.is_far_plane_free_pixel(ui_i, vi_i):
                    inner_ray_free = True
                    break
            if not inner_ray_free:
                continue

        # Verify open/closed 3D finger-pad boxes strictly clear support plane
        pad_ok_r, pad_sup_r, _, x_r_u, z_r_u, _ = _evaluate_6dof_finger_pads_world(
            (rx, ry, float(safe_z)),
            (0.0, 0.0, -1.0),
            (ux, uy, 0.0),
            open_jaw_span_m=max(rim_open_span, loc_wall_t + 0.012),
            closed_jaw_span_m=loc_wall_t,
            finger_thickness_m=finger_thickness_m,
            finger_pad_length_m=rim_pad_len,
            support_plane_z_m=support_z,
            entity_mask=entity_mask,
            zmax=zmax,
            gx0=gx0,
            gy0=gy0,
            pitch_m=pitch,
            obs_xy=obs_xy,
        )
        if not pad_ok_r:
            continue

        pre_xyz = (float(rx), float(ry), float(loc_rim_z + approach_height_m))
        app = evaluator.assess_approach_clearance(
            pre_xyz,
            (float(rx), float(ry), float(loc_rim_z + 0.018)),
            cursor=rec.cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            corridor_radius_m=0.018,
            step_m=0.020,
            safety_margin_m=0.012,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        if app.decision != "clear":
            if app.decision == "unknown" and on_approach_unknown is not None:
                on_approach_unknown(app)
            continue
        if best_approach is None:
            best_approach = app

        rim_boost = 0.15 if hollow.is_hollow else 0.0
        ext_boost = ext_scores.get("rim", 0.0) * 0.20
        prox_bonus = 0.0
        rim_reach_mode = "vertical_center"
        if base_xy_m is not None:
            r_rim = math.hypot(rx - float(base_xy_m[0]), ry - float(base_xy_m[1]))
            if preferred_reach_range_m is not None:
                r_lo = max(0.0, float(preferred_reach_range_m[0]))
                r_hi = max(r_lo + 1e-3, float(preferred_reach_range_m[1]))
                if r_vertical_max_m is not None and float(r_vertical_max_m) > r_lo + 1e-3:
                    r_hi = min(r_hi, float(r_vertical_max_m))
                if r_rim < r_lo:
                    prox_bonus = -0.18 - min(0.25, 1.5 * (r_lo - r_rim))
                elif r_rim > r_hi:
                    prox_bonus = -0.10 - min(0.20, 1.0 * (r_rim - r_hi))
                else:
                    r_mid = 0.5 * (r_lo + r_hi)
                    half_w = max(0.5 * (r_hi - r_lo), 0.04)
                    prox_bonus = 0.06 * (1.0 - 0.85 * abs(r_rim - r_mid) / half_w)
            else:
                prox_bonus = float(np.clip(0.06 * (ent_r_ctr_rim - r_rim) / max(hollow.rim_radius_m, 0.04), -0.06, 0.06))
            if r_vertical_max_m is not None and ent_r_ctr_rim > float(r_vertical_max_m) and r_rim <= float(r_vertical_max_m) + 1e-4:
                rim_reach_mode = "vertical_proximal"

        g_pose_r = _build_grasp_pose_4x4((rx, ry, float(safe_z)), z_r_u, x_r_u)
        p_pose_r = _build_grasp_pose_4x4(pre_xyz, z_r_u, x_r_u)
        rad_in_n = (round(-ux, 6), round(-uy, 6), 0.0)
        rim_tan = (round(-uy, 6), round(ux, 6), 0.0)
        proposals.append(
            AffordanceProposal(
                approach_clearance=app, affordance_type="grasp_rim",
                target_part="rim",
                approach_mode="radial_rim",
                grasp_xyz_m=(round(float(rx), 5), round(float(ry), 5), round(float(safe_z), 5)),
                safe_top_reference_xyz_m=(round(float(rx), 5), round(float(ry), 5), round(float(loc_rim_z), 5)),
                pregrasp_xyz_m=(round(pre_xyz[0], 5), round(pre_xyz[1], 5), round(pre_xyz[2], 5)),
                jaw_yaw_rad=theta,
                **jaw_aperture_fields(loc_wall_t, loc_wall_t + .006, loc_wall_t + .020, rim_jaw_cap),
                clearance_m=float(out_clr),
                table_clearance_m=float(t_clr),
                score=float(out_clr + rim_boost + ext_boost + prox_bonus),
                reason="radial_rim_wall_grasp_certified_avoiding_hollow_center",
                entity_center_xy_m=(float(cx_r), float(cy_r)),
                grasp_offset_from_center_xy_m=(round(float(rx - cx_r), 5), round(float(ry - cy_r), 5)),
                grasp_mode="rim_pinch",
                approach_axis_xyz=(0.0, 0.0, -1.0),
                grasp_pose_4x4=g_pose_r,
                pregrasp_pose_4x4=p_pose_r,
                top_surface_z_m=float(max(loc_rim_z, safe_z)),
                pinch_z_m=round(float(safe_z), 5),
                grasp_depth_below_top_m=round(max(0.0, float(max(loc_rim_z, safe_z)) - float(safe_z)), 6),
                reach_mode=rim_reach_mode,
                support_clearance_m=round(float(pad_sup_r), 5),
                wall_thickness_m=round(float(loc_wall_t), 5),
                rim_tangent_xyz=rim_tan,
                radial_inward_normal_xyz=rad_in_n,
            )
        )
    return proposals, best_approach, False


def _synthesize_reach_aware_6dof_proposals(
    *,
    evaluator: Any,
    rec: Any,
    proposals: list[AffordanceProposal],
    geom: EntityGeometry3D,
    entity_mask: np.ndarray,
    zmax: np.ndarray,
    obs_xy: np.ndarray,
    gx0: float,
    gy0: float,
    pitch: float,
    support_z: float,
    eff_min_depth_m: float,
    min_support_clearance_m: float,
    eff_max_jaw_m: float,
    strict_jaw_gate: bool,
    open_jaw_span_m: float | None,
    finger_thickness_m: float,
    finger_pad_length_m: float,
    wrist_to_tcp_m: float,
    approach_height_m: float,
    base_xy_m: tuple[float, float],
    r_vertical_max_m: float,
    max_approach_tilt_rad: float,
    parallax_correction: bool,
    is_thin_or_flat: bool,
    blocked_parts: set[str],
    contact_mode: str,
    ext_scores: Mapping[str, float],
    near_forbidden: Callable[[tuple[float, float, float]], bool],
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None,
    best_approach: ApproachClearanceVerdict | None,
    robot_link_capsules_world: Sequence[Any] | None = None,
    on_approach_unknown: Callable[[ApproachClearanceVerdict], None] | None = None,
) -> tuple[list[AffordanceProposal], ApproachClearanceVerdict | None, int, dict[str, Any], float, float]:
    """Filter standard vertical grasps by reach radius and synthesize Stage A proximal + Stage B tilted 6-DoF grasps."""
    bx_r, by_r = float(base_xy_m[0]), float(base_xy_m[1])
    r_vmax = max(0.05, float(r_vertical_max_m))
    max_tilt = max(0.0, min(math.radians(60.0), float(max_approach_tilt_rad)))
    eff_pad_len = max(0.015, float(finger_pad_length_m))
    eff_wrist_tcp = max(eff_pad_len + 0.055, float(wrist_to_tcp_m))
    eff_open_span = (
        float(open_jaw_span_m)
        if open_jaw_span_m is not None
        else float(min(eff_max_jaw_m, max(geom.minor_width_m + 0.024, 0.045)))
    )
    ent_r_ctr = math.hypot(float(geom.centroid_xyz_m[0]) - bx_r, float(geom.centroid_xyz_m[1]) - by_r)
    top_r_ctr = math.hypot(float(geom.top_centroid_xyz_m[0]) - bx_r, float(geom.top_centroid_xyz_m[1]) - by_r)
    shaft_r_ctr = top_r_ctr
    if parallax_correction and geom.parallax_corrected:
        sh_chk = _shaft_xy_at_z(
            geom,
            max(float(geom.top_z_m) - max(eff_min_depth_m, 0.018), support_z + float(min_support_clearance_m)),
        )
        if sh_chk is not None:
            shaft_r_ctr = math.hypot(float(sh_chk[0]) - bx_r, float(sh_chk[1]) - by_r)
    reach_metrics: dict[str, Any] = {
        "reach_constrained": True,
        "base_xy_m": [round(bx_r, 5), round(by_r, 5)],
        "r_vertical_max_m": round(r_vmax, 5),
        "max_approach_tilt_rad": round(max_tilt, 5),
        "open_jaw_span_m": round(eff_open_span, 5),
        "finger_pad_length_m": round(eff_pad_len, 5),
        "wrist_to_tcp_m": round(eff_wrist_tcp, 5),
        "entity_radial_distance_m": round(ent_r_ctr, 5),
    }

    # Annotate (NEVER delete) geometrically valid vertical proposals outside the coarse reach radius so
    # downstream URDF-owning IK solvers always receive diverse Top-K pure-geometry candidates.
    outside_coarse_reach_count = 0
    annotated_std: list[AffordanceProposal] = []
    for pr in proposals:
        is_vertical = abs(float(pr.approach_axis_xyz[2])) >= 0.95
        if not is_vertical:
            annotated_std.append(pr)
            continue
        r_pr = math.hypot(float(pr.grasp_xyz_m[0]) - bx_r, float(pr.grasp_xyz_m[1]) - by_r)
        if r_pr <= r_vmax + 1e-4:
            annotated_std.append(pr)
        else:
            outside_coarse_reach_count += 1
            annotated_std.append(_dc_replace(pr, reach_mode="outside_coarse_reach"))
    proposals = annotated_std

    # Synthesize additional Stage A (vertical_proximal) + Stage B (tilted_approach) candidates when
    # the object lies near/beyond the coarse vertical reach radius so they rank ahead of
    # `outside_coarse_reach` candidates without ever censoring geometrically feasible grasps.
    is_reach_limited = bool(
        outside_coarse_reach_count > 0
        or ent_r_ctr > r_vmax - 1e-4
        or top_r_ctr > r_vmax - 1e-4
        or shaft_r_ctr > r_vmax - 1e-4
    )
    if (
        is_reach_limited
        and (outside_coarse_reach_count > 0 or not proposals or ent_r_ctr > r_vmax)
        and "body" not in blocked_parts
        and contact_mode in ("auto", "antipodal")
    ):
        e_ix, e_iy = np.where(entity_mask)
        if len(e_ix) > 0:
            ewx = gx0 + (e_ix + 0.5) * pitch
            ewy = gy0 + (e_iy + 0.5) * pitch
            ewz = zmax[e_ix, e_iy]
            er_all = np.hypot(ewx - bx_r, ewy - by_r)

            maj_yaw = float(geom.principal_axis_yaw_rad)
            maj_u = np.array([math.cos(maj_yaw), math.sin(maj_yaw)], dtype=np.float64)
            min_u = np.array([-maj_u[1], maj_u[0]], dtype=np.float64)
            min_yaw = float(maj_yaw + 0.5 * math.pi)
            pts_ent_xy = np.column_stack([ewx, ewy])

            def _local_cross_width(pt_xy: np.ndarray, jaw_dir_xy: np.ndarray) -> float:
                rel = pts_ent_xy - pt_xy[None, :]
                along_jaw = rel @ jaw_dir_xy
                perp_dir = np.array([-jaw_dir_xy[1], jaw_dir_xy[0]], dtype=np.float64)
                along_perp = rel @ perp_dir
                band = np.abs(along_perp) <= 0.015
                if int(np.sum(band)) < 3:
                    return float(geom.minor_width_m)
                vals = along_jaw[band]
                return float(max(0.008, float(np.percentile(vals, 96) - np.percentile(vals, 4)) + pitch))

            def _safe_pinch_z_for_local_top(loc_top_z: float) -> float:
                loc_h = max(0.004, loc_top_z - support_z)
                if loc_h <= 0.025:
                    t_fl = min(float(min_support_clearance_m), max(0.004, 0.35 * loc_h))
                    sz_v = max(loc_top_z - max(eff_min_depth_m, 0.55 * loc_h), support_z + t_fl)
                    return min(sz_v, loc_top_z - 0.002) if loc_h > 0.004 else loc_top_z
                return max(loc_top_z - max(eff_min_depth_m, 0.018), support_z + float(min_support_clearance_m))

            # Stage A: Proximal reachable-end zero-tilt level grasp (`vertical_proximal`)
            is_elongated_reach = bool(
                geom.major_length_m >= 0.085 and geom.major_length_m >= 1.6 * max(0.010, geom.minor_width_m)
            )
            prox_sel = er_all <= (r_vmax - 0.0015)
            if np.any(prox_sel):
                prox_idx = np.flatnonzero(prox_sel)
                order_p = prox_idx[np.argsort(er_all[prox_idx])[::-1]]
                tried_prox_xy: list[tuple[float, float]] = []
                prox_added = 0
                for idx_p in order_p:
                    if prox_added >= 2:
                        break
                    px_c, py_c = float(ewx[idx_p]), float(ewy[idx_p])
                    if any(math.hypot(px_c - tx, py_c - ty) < 0.018 for tx, ty in tried_prox_xy):
                        continue
                    d_loc = np.hypot(ewx - px_c, ewy - py_c)
                    loc_mask = d_loc <= 0.012
                    if int(np.sum(loc_mask)) < 4:
                        continue
                    loc_pts = pts_ent_xy[loc_mask]
                    px_m = float(np.mean(loc_pts[:, 0]))
                    py_m = float(np.mean(loc_pts[:, 1]))
                    if math.hypot(px_m - bx_r, py_m - by_r) > (r_vmax - 0.001):
                        in_reach_loc = loc_mask & (er_all <= (r_vmax - 0.001))
                        if int(np.sum(in_reach_loc)) < 3:
                            continue
                        loc_pts = pts_ent_xy[in_reach_loc]
                        px_m = float(np.mean(loc_pts[:, 0]))
                        py_m = float(np.mean(loc_pts[:, 1]))
                        if math.hypot(px_m - bx_r, py_m - by_r) > (r_vmax - 0.0005):
                            continue
                    off_ctr_p = math.hypot(px_m - float(geom.centroid_xyz_m[0]), py_m - float(geom.centroid_xyz_m[1]))
                    if not is_elongated_reach and off_ctr_p > 0.35 * max(0.02, float(geom.major_length_m)):
                        continue
                    tried_prox_xy.append((px_m, py_m))
                    loc_top = float(np.percentile(ewz[loc_mask], 90))
                    gz_p = _safe_pinch_z_for_local_top(loc_top)
                    loc_w = _local_cross_width(np.array([px_m, py_m], dtype=np.float64), min_u)
                    if strict_jaw_gate and (loc_w + 0.006) > eff_max_jaw_m:
                        continue
                    if near_forbidden((px_m, py_m, gz_p)):
                        continue
                    pad_ok, pad_sup_clr, pad_nb_clr, x_u, z_u, _ = _evaluate_6dof_finger_pads_world(
                        (px_m, py_m, gz_p),
                        (0.0, 0.0, -1.0),
                        (float(min_u[0]), float(min_u[1]), 0.0),
                        open_jaw_span_m=eff_open_span,
                        closed_jaw_span_m=loc_w,
                        finger_thickness_m=finger_thickness_m,
                        finger_pad_length_m=eff_pad_len,
                        support_plane_z_m=support_z,
                        entity_mask=entity_mask,
                        zmax=zmax,
                        gx0=gx0,
                        gy0=gy0,
                        pitch_m=pitch,
                        obs_xy=obs_xy,
                    )
                    if not pad_ok:
                        continue
                    pre_p = (px_m, py_m, float(loc_top + approach_height_m))
                    app_p = evaluator.assess_approach_clearance(
                        pre_p,
                        (px_m, py_m, float(loc_top + 0.018)),
                        cursor=rec.cursor,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        maximum_age_ns=maximum_age_ns,
                        corridor_radius_m=0.018,
                        step_m=0.020,
                        safety_margin_m=0.010,
                        robot_link_capsules_world=robot_link_capsules_world,
                    )
                    if app_p.decision != "clear":
                        if app_p.decision == "unknown" and on_approach_unknown is not None:
                            on_approach_unknown(app_p)
                        continue
                    if best_approach is None:
                        best_approach = app_p
                    g_pose_p = _build_grasp_pose_4x4((px_m, py_m, gz_p), z_u, x_u)
                    p_pose_p = _build_grasp_pose_4x4(pre_p, z_u, x_u)
                    proposals.append(
                        AffordanceProposal(
                            approach_clearance=app_p, affordance_type="grasp_body",
                            target_part="body",
                            approach_mode="top_down",
                            grasp_xyz_m=(round(px_m, 5), round(py_m, 5), round(gz_p, 5)),
                            safe_top_reference_xyz_m=(round(px_m, 5), round(py_m, 5), round(loc_top, 5)),
                            pregrasp_xyz_m=(round(pre_p[0], 5), round(pre_p[1], 5), round(pre_p[2], 5)),
                            jaw_yaw_rad=min_yaw,
                            **jaw_aperture_fields(loc_w, loc_w + .006, loc_w + .012, eff_max_jaw_m),
                            clearance_m=float(pad_nb_clr),
                            table_clearance_m=float(gz_p - support_z),
                            score=float(pad_nb_clr + 0.28 + ext_scores.get("body", 0.0) * 0.20),
                            reason="reach_aware_proximal_level_grasp_certified",
                            entity_center_xy_m=(float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])),
                            grasp_offset_from_center_xy_m=(
                                round(px_m - float(geom.centroid_xyz_m[0]), 5),
                                round(py_m - float(geom.centroid_xyz_m[1]), 5),
                            ),
                            grasp_mode="thin_edge_pinch" if is_thin_or_flat else "body_top_down",
                            approach_axis_xyz=(0.0, 0.0, -1.0),
                            grasp_pose_4x4=g_pose_p,
                            pregrasp_pose_4x4=p_pose_p,
                            top_surface_z_m=float(max(loc_top, gz_p)),
                            pinch_z_m=float(gz_p),
                            grasp_depth_below_top_m=round(max(0.0, float(max(loc_top, gz_p)) - float(gz_p)), 6),
                            base_contact_xy_m=geom.base_contact_xy_m,
                            standing_axis_xyz=geom.standing_axis_xyz,
                            parallax_corrected=False,
                            reach_mode="vertical_proximal",
                            support_clearance_m=round(float(pad_sup_clr), 5),
                        )
                    )
                    prox_added += 1

            # Stage B: Table-safe tilted 6-DoF approach cone (`tilted_approach`)
            if max_tilt > 0.02:
                anchors_xy: list[tuple[float, float, bool]] = []
                c_gx, c_gy = float(geom.top_centroid_xyz_m[0]), float(geom.top_centroid_xyz_m[1])
                if parallax_correction and geom.parallax_corrected:
                    sh_a = _shaft_xy_at_z(geom, _safe_pinch_z_for_local_top(float(geom.top_z_m)))
                    if sh_a is not None:
                        c_gx, c_gy = float(sh_a[0]), float(sh_a[1])
                anchors_xy.append((c_gx, c_gy, True))
                if is_elongated_reach:
                    r_min_ent = float(np.min(er_all))
                    prox_ord = np.argsort(er_all)
                    for pi in prox_ord[:40]:
                        ax_p, ay_p = float(ewx[pi]), float(ewy[pi])
                        if float(er_all[pi]) < r_min_ent + 0.012:
                            continue
                        d_lp = np.hypot(ewx - ax_p, ewy - ay_p)
                        loc_m_p = d_lp <= 0.012
                        if int(np.sum(loc_m_p)) >= 4 and math.hypot(ax_p - c_gx, ay_p - c_gy) >= 0.025:
                            ax_pm = float(np.mean(ewx[loc_m_p]))
                            ay_pm = float(np.mean(ewy[loc_m_p]))
                            anchors_xy.append((ax_pm, ay_pm, False))
                            break

                for ax_c, ay_c, is_center_anchor in anchors_xy:
                    r_a = math.hypot(ax_c - bx_r, ay_c - by_r)
                    if r_a < 1e-4:
                        continue
                    sin_req = (r_a - r_vmax) / eff_wrist_tcp
                    if sin_req > math.sin(max_tilt) + 1e-6:
                        continue
                    u_rad = np.array([(ax_c - bx_r) / r_a, (ay_c - by_r) / r_a], dtype=np.float64)
                    u_ortho = np.array([-u_rad[1], u_rad[0]], dtype=np.float64)
                    d_loc_a = np.hypot(ewx - ax_c, ewy - ay_c)
                    loc_m_a = d_loc_a <= 0.018
                    loc_top_a = float(np.percentile(ewz[loc_m_a], 90)) if np.any(loc_m_a) else float(geom.top_z_m)
                    gz_a = _safe_pinch_z_for_local_top(loc_top_a)
                    if near_forbidden((ax_c, ay_c, gz_a)):
                        continue

                    theta_lo = max(0.08, math.asin(max(0.0, min(0.999, sin_req))) + 0.03)
                    theta_lo = min(theta_lo, max_tilt)
                    theta_grid = sorted(
                        {
                            round(theta_lo, 4),
                            round(min(max_tilt, theta_lo + 0.08), 4),
                            round(max_tilt, 4),
                        }
                    )
                    jaw_cands: list[tuple[np.ndarray, bool, float]] = [
                        (u_ortho, True, 0.0),
                        (min_u, False, 0.0),
                    ]
                    is_thin_local = (loc_top_a - support_z) <= 0.035
                    if is_thin_local and abs(float(np.dot(min_u, u_rad))) > 0.65:
                        # On thin utensils whose narrow axis aligns with radial tilt, also probe oblique jaw angles
                        # (+/-20..35 deg off min_u) to reduce lower-finger Z excursion while keeping narrow grip span.
                        for deg_off in (20.0, -20.0, 30.0, -30.0, 35.0, -35.0):
                            rad_off = math.radians(deg_off)
                            c_o, s_o = math.cos(rad_off), math.sin(rad_off)
                            j_obl = np.array(
                                [
                                    c_o * float(min_u[0]) - s_o * float(min_u[1]),
                                    s_o * float(min_u[0]) + c_o * float(min_u[1]),
                                ],
                                dtype=np.float64,
                            )
                            jaw_cands.append((j_obl, False, abs(deg_off)))
                    tilts_for_anchor = 0
                    for theta in theta_grid:
                        if tilts_for_anchor >= 3:
                            break
                        st_h, ct_h = math.sin(theta), math.cos(theta)
                        z_ax_c = (float(st_h * u_rad[0]), float(st_h * u_rad[1]), float(-ct_h))
                        w_x = ax_c - eff_wrist_tcp * z_ax_c[0]
                        w_y = ay_c - eff_wrist_tcp * z_ax_c[1]
                        r_wrist = math.hypot(w_x - bx_r, w_y - by_r)
                        if r_wrist > r_vmax + 1e-4:
                            continue

                        for j_xy, is_ortho_jaw, obl_deg in jaw_cands:
                            loc_w_j = _local_cross_width(np.array([ax_c, ay_c], dtype=np.float64), j_xy)
                            if loc_w_j > eff_max_jaw_m - 0.004:
                                continue
                            gz_cands = [gz_a]
                            if is_thin_local:
                                z_pad_lift = support_z + 0.0025 + 0.007 * abs(st_h) + 0.002 * abs(ct_h)
                                gz_alt = min(loc_top_a - 0.0015, max(gz_a, z_pad_lift))
                                if gz_alt > gz_a + 0.0005 and gz_alt <= loc_top_a - 0.001:
                                    gz_cands.append(float(gz_alt))
                                gz_top = float(loc_top_a - 0.0015)
                                if gz_top > gz_cands[-1] + 0.0005 and gz_top >= support_z + 0.003:
                                    gz_cands.append(gz_top)
                            # Try full open_jaw_span_m first; on thin objects where full open span grazes the table,
                            # also try an object-fitted pre-close open jaw span (>= loc_w_j + 14 mm clearance).
                            open_span_cands = [eff_open_span]
                            if is_thin_local:
                                fitted_open = float(min(eff_open_span, max(loc_w_j + 0.014, 0.026)))
                                if fitted_open < eff_open_span - 0.004:
                                    open_span_cands.append(fitted_open)
                            pad_hit = None
                            for open_span_try in open_span_cands:
                                for gz_try in gz_cands:
                                    if near_forbidden((ax_c, ay_c, gz_try)):
                                        continue
                                    pad_ok, pad_sup_clr, pad_nb_clr, x_u, z_u, _ = _evaluate_6dof_finger_pads_world(
                                        (ax_c, ay_c, gz_try),
                                        z_ax_c,
                                        (float(j_xy[0]), float(j_xy[1]), 0.0),
                                        open_jaw_span_m=open_span_try,
                                        closed_jaw_span_m=loc_w_j,
                                        finger_thickness_m=finger_thickness_m,
                                        finger_pad_length_m=eff_pad_len,
                                        support_plane_z_m=support_z,
                                        entity_mask=entity_mask,
                                        zmax=zmax,
                                        gx0=gx0,
                                        gy0=gy0,
                                        pitch_m=pitch,
                                        obs_xy=obs_xy,
                                    )
                                    if pad_ok:
                                        pad_hit = (gz_try, pad_sup_clr, pad_nb_clr, x_u, z_u, open_span_try)
                                        break
                                if pad_hit is not None:
                                    break
                            if pad_hit is None:
                                continue
                            gz_sel, pad_sup_clr, pad_nb_clr, x_u, z_u, sel_open_span = pad_hit
                            end_dist = max(0.025, (loc_top_a + 0.022 - gz_sel) / max(0.25, -z_u[2]))
                            pre_dist = max(float(approach_height_m), end_dist + 0.045)
                            pre_t = (
                                float(ax_c - pre_dist * z_u[0]),
                                float(ay_c - pre_dist * z_u[1]),
                                float(gz_sel - pre_dist * z_u[2]),
                            )
                            end_t = (
                                float(ax_c - end_dist * z_u[0]),
                                float(ay_c - end_dist * z_u[1]),
                                float(gz_sel - end_dist * z_u[2]),
                            )
                            app_t = evaluator.assess_approach_clearance(
                                pre_t,
                                end_t,
                                cursor=rec.cursor,
                                decision_ns=decision_ns,
                                decision_clock_id=decision_clock_id,
                                maximum_age_ns=maximum_age_ns,
                                corridor_radius_m=0.018,
                                step_m=0.020,
                                safety_margin_m=0.010,
                                robot_link_capsules_world=robot_link_capsules_world,
                            )
                            if app_t.decision != "clear":
                                if app_t.decision == "unknown" and on_approach_unknown is not None:
                                    on_approach_unknown(app_t)
                                continue
                            if best_approach is None:
                                best_approach = app_t
                            g_pose_t = _build_grasp_pose_4x4((ax_c, ay_c, gz_sel), z_u, x_u)
                            p_pose_t = _build_grasp_pose_4x4(pre_t, z_u, x_u)
                            ortho_bonus = 0.06 if is_ortho_jaw else 0.0
                            center_bonus = 0.04 if is_center_anchor else 0.0
                            obl_pen = 0.0005 * float(obl_deg)
                            proposals.append(
                                AffordanceProposal(
                                    approach_clearance=app_t, affordance_type="grasp_body",
                                    target_part="body",
                                    approach_mode="tilted_6dof",
                                    grasp_xyz_m=(round(ax_c, 5), round(ay_c, 5), round(gz_sel, 5)),
                                    safe_top_reference_xyz_m=(round(ax_c, 5), round(ay_c, 5), round(loc_top_a, 5)),
                                    pregrasp_xyz_m=(round(pre_t[0], 5), round(pre_t[1], 5), round(pre_t[2], 5)),
                                    jaw_yaw_rad=float(math.atan2(x_u[1], x_u[0])),
                                    **jaw_aperture_fields(loc_w_j, loc_w_j + .004, max(loc_w_j + .012, .024), min(sel_open_span, eff_max_jaw_m)),
                                    clearance_m=float(pad_nb_clr),
                                    table_clearance_m=float(gz_sel - support_z),
                                    score=float(
                                        pad_nb_clr
                                        + ortho_bonus
                                        + center_bonus
                                        + 0.10
                                        - 0.08 * theta
                                        - obl_pen
                                        + ext_scores.get("body", 0.0) * 0.20
                                    ),
                                    reason="reach_aware_tilted_6dof_grasp_certified",
                                    entity_center_xy_m=(float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])),
                                    grasp_offset_from_center_xy_m=(
                                        round(ax_c - float(geom.centroid_xyz_m[0]), 5),
                                        round(ay_c - float(geom.centroid_xyz_m[1]), 5),
                                    ),
                                    grasp_mode="tilted_approach",
                                    approach_axis_xyz=(round(z_u[0], 6), round(z_u[1], 6), round(z_u[2], 6)),
                                    grasp_pose_4x4=g_pose_t,
                                    pregrasp_pose_4x4=p_pose_t,
                                    top_surface_z_m=float(max(loc_top_a, gz_sel)),
                                    pinch_z_m=float(gz_sel),
                                    grasp_depth_below_top_m=round(max(0.0, float(max(loc_top_a, gz_sel)) - float(gz_sel)), 6),
                                    base_contact_xy_m=geom.base_contact_xy_m,
                                    standing_axis_xyz=geom.standing_axis_xyz,
                                    parallax_corrected=bool(parallax_correction and geom.parallax_corrected),
                                    reach_mode="tilted_approach",
                                    support_clearance_m=round(float(pad_sup_clr), 5),
                                )
                            )
                            tilts_for_anchor += 1
                            if tilts_for_anchor >= 3:
                                break
    reach_metrics["outside_coarse_reach_count"] = int(outside_coarse_reach_count)
    reach_metrics["filtered_out_by_reach_count"] = 0
    return proposals, best_approach, 0, reach_metrics, ent_r_ctr, r_vmax


def _enrich_and_rank_proposals(
    proposals: list[AffordanceProposal],
    *,
    geom: EntityGeometry3D,
    resolved_obb: Any | None,
    support_z: float,
    min_support_clearance_m: float,
    finger_thickness_m: float,
    check_neighbor_clearance: bool,
    clearance_field: Any | None,
    clearance_field_version: int | None,
    robot_link_capsules_world: Sequence[Any] | None,
    reach_constrained: bool,
    rejections: GraspRejectionTracker,
    surface_owner: tuple[str, str] | None = None,
) -> tuple[list[AffordanceProposal], bool]:
    """Attach right-handed 6-DoF poses, filter neighbor collisions via ClearanceField, and sort deterministically."""
    clearance_checked = False
    if proposals:
        if check_neighbor_clearance and clearance_field is not None and hasattr(clearance_field, "evaluate_grasp_proposals_clearance"):
            cf_inputs = []
            for pr in proposals:
                if pr.grasp_pose_4x4 is not None:
                    j_ax = (
                        float(pr.grasp_pose_4x4[0][0]),
                        float(pr.grasp_pose_4x4[1][0]),
                        float(pr.grasp_pose_4x4[2][0]),
                    )
                elif pr.jaw_axis_xyz is not None:
                    j_ax = pr.jaw_axis_xyz
                elif pr.approach_mode == "side_radial" and abs(pr.approach_axis_xyz[2]) < 0.2:
                    j_ax = (0.0, 0.0, 1.0)
                else:
                    j_ax = (math.cos(pr.jaw_yaw_rad), math.sin(pr.jaw_yaw_rad), 0.0)
                cf_inputs.append(
                    {
                        "grasp_xyz_m": pr.grasp_xyz_m,
                        "pregrasp_xyz_m": pr.pregrasp_xyz_m,
                        "jaw_axis_xyz": j_ax,
                        "approach_axis_xyz": pr.approach_axis_xyz,
                        "required_jaw_width_m": pr.required_jaw_width_m,
                        "finger_thickness_m": float(finger_thickness_m),
                        "grasp_mode": pr.grasp_mode,
                    }
                )
            bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in geom.bounds_xyz_m)
            excl_bounds_xyz = (bx0, bx1, by0, by1, min(bz0, float(support_z)), bz1)
            cf_kwargs: dict[str, Any] = {
                "field_version": clearance_field_version,
                "exclude_entity_obb": resolved_obb,
                "exclude_bounds_xyz": excl_bounds_xyz,
                "support_plane_z_m": support_z,
                "support_clearance_margin_m": min(0.012, max(0.004, float(min_support_clearance_m) - 0.002)),
                "robot_link_capsules_world": robot_link_capsules_world,
            }
            if surface_owner is not None:
                cf_kwargs["surface_owner"] = surface_owner
            cf_results = clearance_field.evaluate_grasp_proposals_clearance(
                cf_inputs,
                **cf_kwargs,
            )
            clearance_checked = any(dec != "unchecked" for dec, _ in cf_results)
        else:
            cf_results = [("unchecked", None) for _ in proposals]

        enriched: list[AffordanceProposal] = []
        for pr, (nc_dec, nc_clr) in zip(proposals, cf_results):
            if nc_dec == "blocked":
                rejections.record("neighbor_collision")
                continue
            if pr.grasp_pose_4x4 is not None and pr.pregrasp_pose_4x4 is not None:
                g_pose = pr.grasp_pose_4x4
                p_pose = pr.pregrasp_pose_4x4
            else:
                if pr.jaw_axis_xyz is not None:
                    j_ax = pr.jaw_axis_xyz
                elif pr.approach_mode == "side_radial" and abs(pr.approach_axis_xyz[2]) < 0.2:
                    j_ax = (0.0, 0.0, 1.0)
                else:
                    j_ax = (math.cos(pr.jaw_yaw_rad), math.sin(pr.jaw_yaw_rad), 0.0)
                g_pose = _build_grasp_pose_4x4(pr.grasp_xyz_m, pr.approach_axis_xyz, j_ax)
                p_pose = _build_grasp_pose_4x4(pr.pregrasp_xyz_m, pr.approach_axis_xyz, j_ax)
            nc_bonus = 0.05 if nc_dec == "clear" else (-0.03 if nc_dec == "unknown" else 0.0)
            eff_clr = float(min(pr.clearance_m, nc_clr)) if nc_clr is not None else float(pr.clearance_m)
            pinch_z_val = float(pr.grasp_xyz_m[2])
            raw_top_z = (
                float(pr.top_surface_z_m)
                if pr.top_surface_z_m is not None
                else float(max(pr.safe_top_reference_xyz_m[2], pinch_z_val))
            )
            top_z_val = max(round(raw_top_z, 6), pinch_z_val)
            depth_below_val = round(max(0.0, top_z_val - pinch_z_val), 6)
            eff_sup_clr = (
                round(float(pr.support_clearance_m), 5)
                if pr.support_clearance_m is not None
                else round(max(0.0, float(pr.table_clearance_m)), 5)
            )
            jaw_ax_out = (
                round(float(g_pose[0][0]), 6),
                round(float(g_pose[1][0]), 6),
                round(float(g_pose[2][0]), 6),
            )
            enriched.append(
                AffordanceProposal(
                    approach_clearance=pr.approach_clearance, affordance_type=pr.affordance_type,
                    target_part=pr.target_part,
                    approach_mode=pr.approach_mode,
                    grasp_xyz_m=pr.grasp_xyz_m,
                    safe_top_reference_xyz_m=pr.safe_top_reference_xyz_m,
                    pregrasp_xyz_m=pr.pregrasp_xyz_m,
                    jaw_yaw_rad=pr.jaw_yaw_rad,
                    required_jaw_width_m=pr.required_jaw_width_m,
                    measured_contact_span_m=pr.measured_contact_span_m,
                    preferred_open_jaw_width_m=pr.preferred_open_jaw_width_m,
                    suggested_open_jaw_width_m=pr.suggested_open_jaw_width_m,
                    clearance_m=eff_clr,
                    table_clearance_m=pr.table_clearance_m,
                    score=float(pr.score + nc_bonus),
                    reason=pr.reason,
                    entity_center_xy_m=pr.entity_center_xy_m,
                    grasp_offset_from_center_xy_m=pr.grasp_offset_from_center_xy_m,
                    grasp_mode=pr.grasp_mode,
                    approach_axis_xyz=pr.approach_axis_xyz,
                    jaw_axis_xyz=jaw_ax_out,
                    grasp_frame_convention=GRASP_FRAME_CONVENTION,
                    grasp_pose_4x4=g_pose,
                    pregrasp_pose_4x4=p_pose,
                    neighbor_clearance_decision=nc_dec,
                    neighbor_clearance_m=round(float(nc_clr), 5) if nc_clr is not None else None,
                    top_surface_z_m=top_z_val,
                    pinch_z_m=pinch_z_val,
                    grasp_depth_below_top_m=depth_below_val,
                    base_contact_xy_m=(
                        pr.base_contact_xy_m if pr.base_contact_xy_m is not None else geom.base_contact_xy_m
                    ),
                    standing_axis_xyz=(
                        pr.standing_axis_xyz if pr.standing_axis_xyz is not None else geom.standing_axis_xyz
                    ),
                    parallax_corrected=bool(pr.parallax_corrected),
                    reach_mode=str(pr.reach_mode or "vertical_center"),
                    support_clearance_m=eff_sup_clr,
                    wall_thickness_m=pr.wall_thickness_m,
                    rim_tangent_xyz=pr.rim_tangent_xyz,
                    radial_inward_normal_xyz=pr.radial_inward_normal_xyz,
                )
            )
        proposals = enriched

    if reach_constrained:
        _reach_rank = {
            "vertical_center": 0,
            "vertical_proximal": 1,
            "tilted_approach": 2,
            "outside_coarse_reach": 3,
        }
        proposals.sort(key=lambda p: (_reach_rank.get(p.reach_mode, 4), -p.score))
    else:
        proposals.sort(key=lambda p: p.score, reverse=True)
    return proposals, clearance_checked


def _synthesize_planar_push_proposal(
    *,
    evaluator: Any,
    rec: Any,
    geom: EntityGeometry3D,
    entity_mask: np.ndarray,
    gx0: float,
    gy0: float,
    pitch: float,
    support_z: float,
    min_support_clearance_m: float,
    approach_height_m: float,
    push_target_xy_m: Sequence[float] | None,
    near_forbidden: Callable[[tuple[float, float, float]], bool],
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None,
    robot_link_capsules_world: Sequence[Any] | None = None,
) -> tuple[AffordanceProposal | None, ApproachClearanceVerdict | None]:
    """Synthesize a pure-3D planar push contact on the back face opposite ``push_target_xy_m``."""
    cx, cy = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
    if push_target_xy_m is not None and len(push_target_xy_m) >= 2:
        tx_p, ty_p = float(push_target_xy_m[0]), float(push_target_xy_m[1])
        if not (math.isfinite(tx_p) and math.isfinite(ty_p)):
            return None, None
        dx = tx_p - cx
        dy = ty_p - cy
        dn = math.hypot(dx, dy)
        if dn <= 1e-4:
            return None, None
        ux, uy = dx / dn, dy / dn
    else:
        ux = math.cos(float(geom.principal_axis_yaw_rad))
        uy = math.sin(float(geom.principal_axis_yaw_rad))

    e_ix, e_iy = np.where(entity_mask)
    if len(e_ix) < 6:
        return None, None
    e_xs = gx0 + (e_ix + 0.5) * pitch
    e_ys = gy0 + (e_iy + 0.5) * pitch
    proj = (e_xs - cx) * ux + (e_ys - cy) * uy
    lat = np.abs(-(e_xs - cx) * uy + (e_ys - cy) * ux)
    band = lat <= max(0.015, 0.35 * float(geom.minor_width_m))
    back_proj = float(np.percentile(proj[band], 8.0)) if int(np.sum(band)) >= 4 else float(np.percentile(proj, 8.0))

    contact_x = cx + back_proj * ux
    contact_y = cy + back_proj * uy
    low_z = support_z + max(0.008, min(float(min_support_clearance_m), 0.40 * max(0.010, float(geom.height_m))))
    hi_z = max(low_z, float(geom.top_z_m) - 0.004)
    z_push = float(np.clip(support_z + 0.50 * float(geom.height_m), low_z, hi_z))
    contact_xyz = (round(contact_x, 5), round(contact_y, 5), round(z_push, 5))
    if near_forbidden(contact_xyz):
        return None, None

    push_dist = max(0.055, min(0.14, float(approach_height_m)))
    pre_xyz = (
        round(contact_x - push_dist * ux, 5),
        round(contact_y - push_dist * uy, 5),
        round(z_push, 5),
    )
    z_chk = max(z_push, support_z + 0.028)
    app = evaluator.assess_approach_clearance(
        (pre_xyz[0], pre_xyz[1], round(z_chk, 5)),
        (round(contact_x - 0.020 * ux, 5), round(contact_y - 0.020 * uy, 5), round(z_chk, 5)),
        cursor=rec.cursor,
        decision_ns=decision_ns,
        decision_clock_id=decision_clock_id,
        maximum_age_ns=maximum_age_ns,
        corridor_radius_m=0.008,
        step_m=0.020,
        safety_margin_m=0.010,
        exclude_entity_ids=(geom.entity_id,),
        robot_link_capsules_world=robot_link_capsules_world,
        exclude_below_z_m=float(support_z + 0.008),
    )
    if app.decision != "clear":
        return None, app

    prop = AffordanceProposal(
        approach_clearance=app, affordance_type="planar_push",
        target_part="body",
        approach_mode="side_radial",
        grasp_xyz_m=contact_xyz,
        safe_top_reference_xyz_m=(round(contact_x, 5), round(contact_y, 5), round(float(geom.top_z_m), 5)),
        pregrasp_xyz_m=pre_xyz,
        jaw_yaw_rad=float(math.atan2(uy, ux)),
        required_jaw_width_m=0.0,
        clearance_m=0.05,
        table_clearance_m=round(max(0.0, z_push - support_z), 5),
        score=0.42,
        reason="planar_push_back_face_contact_certified",
        entity_center_xy_m=(round(cx, 5), round(cy, 5)),
        grasp_offset_from_center_xy_m=(round(contact_x - cx, 5), round(contact_y - cy, 5)),
        grasp_mode="planar_push",
        approach_axis_xyz=(round(ux, 6), round(uy, 6), 0.0),
        top_surface_z_m=round(float(max(geom.top_z_m, z_push)), 5),
        pinch_z_m=round(z_push, 5),
        grasp_depth_below_top_m=round(max(0.0, float(geom.top_z_m) - z_push), 5),
    )
    return prop, app


def _synthesize_bimanual_pair_proposals(
    *,
    evaluator: Any,
    rec: Any,
    geom: EntityGeometry3D,
    entity_mask: np.ndarray | None,
    gx0: float,
    gy0: float,
    pitch: float,
    support_z: float,
    approach_height_m: float,
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None,
    robot_link_capsules_world: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Synthesize opposing 2-arm contact pairs when an object exceeds single-gripper max jaw width."""
    cx, cy = float(geom.centroid_xyz_m[0]), float(geom.centroid_xyz_m[1])
    z_bi = float(
        np.clip(
            support_z + 0.55 * float(geom.height_m),
            support_z + 0.012,
            max(support_z + 0.012, float(geom.top_z_m) - 0.008),
        )
    )
    e_xs: np.ndarray | None = None
    e_ys: np.ndarray | None = None
    if entity_mask is not None:
        e_ix, e_iy = np.where(entity_mask)
        if len(e_ix) >= 8:
            e_xs = gx0 + (e_ix + 0.5) * pitch
            e_ys = gy0 + (e_iy + 0.5) * pitch

    pairs: list[dict[str, Any]] = []
    app_d = max(0.06, min(0.14, float(approach_height_m)))
    for axis_name, ang in (
        ("minor_axis", float(geom.principal_axis_yaw_rad) + 0.5 * math.pi),
        ("major_axis", float(geom.principal_axis_yaw_rad)),
    ):
        ux, uy = math.cos(ang), math.sin(ang)
        if e_xs is not None and e_ys is not None:
            proj = (e_xs - cx) * ux + (e_ys - cy) * uy
            p_neg = float(np.percentile(proj, 5.0))
            p_pos = float(np.percentile(proj, 95.0))
        else:
            half_s = 0.5 * (float(geom.minor_width_m) if axis_name == "minor_axis" else float(geom.major_length_m))
            p_neg, p_pos = -half_s, half_s
        sep = float(p_pos - p_neg)
        if sep < 0.04:
            continue
        lx, ly = cx + p_neg * ux, cy + p_neg * uy
        rx, ry = cx + p_pos * ux, cy + p_pos * uy
        l_pre = (lx - app_d * ux, ly - app_d * uy, z_bi)
        r_pre = (rx + app_d * ux, ry + app_d * uy, z_bi)
        z_bi_chk = max(z_bi, support_z + 0.028)
        app_l = evaluator.assess_approach_clearance(
            (l_pre[0], l_pre[1], z_bi_chk),
            (lx - 0.022 * ux, ly - 0.022 * uy, z_bi_chk),
            cursor=rec.cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            corridor_radius_m=0.010,
            step_m=0.020,
            safety_margin_m=0.010,
            exclude_entity_ids=(geom.entity_id,),
            robot_link_capsules_world=robot_link_capsules_world,
            exclude_below_z_m=float(support_z + 0.008),
        )
        app_r = evaluator.assess_approach_clearance(
            (r_pre[0], r_pre[1], z_bi_chk),
            (rx + 0.022 * ux, ry + 0.022 * uy, z_bi_chk),
            cursor=rec.cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            corridor_radius_m=0.010,
            step_m=0.020,
            safety_margin_m=0.010,
            exclude_entity_ids=(geom.entity_id,),
            robot_link_capsules_world=robot_link_capsules_world,
            exclude_below_z_m=float(support_z + 0.008),
        )
        if app_l.decision == "blocked" or app_r.decision == "blocked":
            continue
        both_clear = (app_l.decision == "clear") and (app_r.decision == "clear")
        score = (1.0 if both_clear else 0.35) + (0.15 if axis_name == "minor_axis" else 0.0) - 0.5 * sep
        pairs.append(
            {
                "axis_name": axis_name,
                "separation_m": round(sep, 5),
                "center_xyz_m": [round(cx, 5), round(cy, 5), round(z_bi, 5)],
                "left_grasp_xyz_m": [round(lx, 5), round(ly, 5), round(z_bi, 5)],
                "left_pregrasp_xyz_m": [round(l_pre[0], 5), round(l_pre[1], 5), round(l_pre[2], 5)],
                "left_approach_axis_xyz": [round(ux, 6), round(uy, 6), 0.0],
                "left_clearance_decision": app_l.decision,
                "right_grasp_xyz_m": [round(rx, 5), round(ry, 5), round(z_bi, 5)],
                "right_pregrasp_xyz_m": [round(r_pre[0], 5), round(r_pre[1], 5), round(r_pre[2], 5)],
                "right_approach_axis_xyz": [round(-ux, 6), round(-uy, 6), 0.0],
                "right_clearance_decision": app_r.decision,
                "both_clear": bool(both_clear),
                "score": round(float(score), 5),
            }
        )
    pairs.sort(key=lambda item: (-int(item["both_clear"]), -float(item["score"])))
    return pairs


def _resolve_empty_grasp_verdict(
    *,
    evaluator: Any,
    rec: Any,
    entity_id: str,
    contact_mode: str,
    geom: EntityGeometry3D,
    hollow: HollowRimGeometry3D | None,
    handle: ProtrudingHandleGeometry3D | None,
    neck: TaperedNeckGeometry3D | None,
    prior_verdict: PriorConsistencyVerdict,
    best_approach: ApproachClearanceVerdict | None,
    g_verdict: Any | None,
    supporting: tuple[SupportingObservation, ...],
    decision_ns: int | None,
    decision_clock_id: str | None,
    maximum_age_ns: int | None = None,
    fresh_status: str,
    fresh_metrics: Mapping[str, Any],
    reach_metrics: Mapping[str, Any],
    isolation_metrics: Mapping[str, Any],
    blocked_parts: set[str],
    strict_jaw_gate: bool,
    eff_max_jaw_m: float,
    reach_constrained: bool,
    ent_r_ctr: float,
    r_vmax: float,
    clearance_checked: bool,
    rejections: GraspRejectionTracker,
    mode_metrics: Mapping[str, Any] | None = None,
    entity_mask: np.ndarray | None = None,
    gx0: float = 0.0,
    gy0: float = 0.0,
    pitch: float = 0.003,
    support_z: float = 0.0,
    approach_height_m: float = 0.085,
    robot_link_capsules_world: Sequence[Any] | None = None,
    saw_approach_unknown: bool = False,
    unknown_approach_verdict: ApproachClearanceVerdict | None = None,
) -> AffordanceQueryVerdict:
    """Deterministic rejection-lattice resolver when zero grasp proposals survive all physical gates."""
    rej_m = rejections.to_metrics()
    int_m = dict(mode_metrics) if mode_metrics else {}

    handle_approaches = isolation_metrics.get("handle_approach_decisions")
    if contact_mode == "handle_wrap" and handle_approaches and all(a == "blocked" for a in handle_approaches):
        return AffordanceQueryVerdict(
            decision="blocked", reason="all_measured_handle_approaches_blocked", entity_id=entity_id,
            contact_mode=contact_mode, entity_geometry=geom, hollow_rim=hollow, prior_consistency=prior_verdict,
            proposals=(), approach_clearance=None, scene_cursor=rec.cursor, supporting_observations=supporting,
            decision_ns=decision_ns, decision_clock_id=decision_clock_id, freshness_status=fresh_status,
            metrics={**fresh_metrics, **isolation_metrics, **rej_m},
        )

    # 0. Epistemic fail-closed guard: unobserved approach corridors -> honest "unknown" (never "blocked" or false ungraspable!)
    if saw_approach_unknown and rejections.neighbor_collision == 0:
        u_hint = (
            unknown_approach_verdict.reobservation_hint
            if (unknown_approach_verdict is not None and unknown_approach_verdict.reobservation_hint is not None)
            else ReobservationHint(
                missing_evidence=(f"approach_corridor_visibility:{entity_id}",),
                target_entity_id=entity_id,
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=evaluator._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=(
                    float(geom.centroid_xyz_m[0]),
                    float(geom.centroid_xyz_m[1]),
                    float(geom.top_z_m + 0.22),
                ),
                reason="Candidate grasp approach corridor is occluded or unobserved; re-observe from a clear viewpoint.",
            )
        )
        u_metrics: dict[str, Any] = {
            **fresh_metrics,
            **prior_verdict.metrics,
            **int_m,
            **(g_verdict.metrics if g_verdict is not None else {}),
            **(unknown_approach_verdict.metrics if unknown_approach_verdict is not None else {}),
            **isolation_metrics,
            **rej_m,
        }
        for _cnt_key in ("excluded_robot_capsule_hit_count", "self_robot_occluded_sample_count"):
            _vals = [
                int(src.metrics[_cnt_key])
                for src in (g_verdict, unknown_approach_verdict, best_approach)
                if src is not None and _cnt_key in src.metrics
            ]
            if _vals:
                u_metrics[_cnt_key] = max(_vals)
        return AffordanceQueryVerdict(
            decision="unknown",
            entity_id=entity_id,
            contact_mode=contact_mode,
            entity_geometry=geom,
            hollow_rim=hollow,
            prior_consistency=prior_verdict,
            proposals=(),
            approach_clearance=unknown_approach_verdict or best_approach,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="approach_corridor_unobserved_requires_reobservation",
            missing_evidence=u_hint.missing_evidence,
            reobservation_hint=u_hint,
            metrics=u_metrics,
            protruding_handle=handle,
            tapered_neck=neck,
            ungraspable_exceeds_jaw_width=False,
            grasp_frame_convention=GRASP_FRAME_CONVENTION,
        )

    # 1. Explicit jaw-width overflow when caller supplied max_jaw_width_m / open_jaw_span_m and ZERO modes fit
    if strict_jaw_gate and rejections.jaw_width > 0 and rejections.neighbor_collision == 0 and not blocked_parts:
        bimanual_pairs = _synthesize_bimanual_pair_proposals(
            evaluator=evaluator,
            rec=rec,
            geom=geom,
            entity_mask=entity_mask,
            gx0=gx0,
            gy0=gy0,
            pitch=pitch,
            support_z=support_z,
            approach_height_m=approach_height_m,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        return AffordanceQueryVerdict(
            decision="insufficient_grasp_geometry",
            entity_id=entity_id,
            contact_mode=contact_mode,
            entity_geometry=geom,
            hollow_rim=hollow,
            prior_consistency=prior_verdict,
            proposals=(),
            approach_clearance=g_verdict.approach_clearance if g_verdict is not None else None,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="ungraspable_exceeds_jaw_width",
            missing_evidence=(),
            metrics={
                **fresh_metrics,
                **prior_verdict.metrics,
                **int_m,
                "max_jaw_width_m": float(eff_max_jaw_m),
                "measured_minor_width_m": round(float(geom.minor_width_m), 5),
                "measured_height_m": round(float(geom.height_m), 5),
                "grasp_frame_convention": GRASP_FRAME_CONVENTION,
                "bimanual_pair_proposals": bimanual_pairs,
                **isolation_metrics,
                **rej_m,
            },
            protruding_handle=handle,
            tapered_neck=neck,
            ungraspable_exceeds_jaw_width=True,
            grasp_frame_convention=GRASP_FRAME_CONVENTION,
        )

    # 3. All candidate grasps eliminated by external neighbor obstacles in ClearanceField
    if rejections.neighbor_collision > 0:
        return AffordanceQueryVerdict(
            decision="blocked",
            entity_id=entity_id,
            contact_mode=contact_mode,
            entity_geometry=geom,
            hollow_rim=hollow,
            prior_consistency=prior_verdict,
            proposals=(),
            approach_clearance=best_approach,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="all_grasp_proposals_blocked_by_neighbors",
            missing_evidence=(),
            metrics={
                **fresh_metrics,
                **prior_verdict.metrics,
                **int_m,
                "neighbor_clearance_checked": clearance_checked,
                "neighbor_blocked_count": int(rejections.neighbor_collision),
                "grasp_frame_convention": GRASP_FRAME_CONVENTION,
                "base_contact_xy_m": list(geom.base_contact_xy_m) if geom.base_contact_xy_m is not None else None,
                "standing_axis_xyz": list(geom.standing_axis_xyz) if geom.standing_axis_xyz is not None else None,
                "parallax_corrected": False,
                **isolation_metrics,
                **rej_m,
            },
            protruding_handle=handle,
            tapered_neck=neck,
            ungraspable_exceeds_jaw_width=False,
            grasp_frame_convention=GRASP_FRAME_CONVENTION,
        )

    # 3. Forbidden parts excluded all visible graspable regions -> request re-observation
    missing_handle = contact_mode == "handle_wrap" and (handle is None or not handle.is_detected or isolation_metrics.get("handle_pad_evidence_missing"))
    if blocked_parts or missing_handle:
        missing = (f"opposing_handle_contact_surfaces_and_pad_space:{entity_id}" if missing_handle else f"unoccluded_safe_part:{entity_id}")
        camera_id = evaluator._select_mobile_camera_id(rec)
        camera_role = "mobile"
        viewpoint = (geom.centroid_xyz_m[0], geom.centroid_xyz_m[1], geom.top_z_m + .22)
        region_id = None
        unobserved_centroid = None
        repositioning_supported = None
        advice = ("Observe the opposing contact faces and depth in the outward finger space from a lateral view."
                  if missing_handle else "No allowed contact part is observable from current views.")
        side_missing: tuple[str, ...] = ()
        alternatives: tuple[AlternativeViewpoint, ...] = ()
        handle_reason = "opposing_handle_contacts_require_reobservation"
        if missing_handle and handle is not None and handle.is_detected:
            plan = _handle_contact_reobservation(
                entity_id, handle, isolation_metrics.get("handle_pad_witnesses_by_candidate") or [{}], rec.views,
                isolation_metrics.get("handle_pad_occupied_sides_by_candidate") or (),
            )
            camera_id, camera_role, viewpoint = plan.camera_id, plan.camera_role, plan.viewpoint
            region_id, unobserved_centroid, advice = plan.region_id, plan.unobserved_centroid, plan.advice
            side_missing, repositioning_supported = plan.missing_evidence, plan.repositioning_supported
            alternatives = plan.alternatives
            if plan.occupied_missing:
                handle_reason = "opposing_handle_contacts_unobservable_while_pad_space_occupied"
        return AffordanceQueryVerdict(
            decision="unknown",
            entity_id=entity_id,
            contact_mode=contact_mode,
            entity_geometry=geom,
            hollow_rim=hollow,
            prior_consistency=prior_verdict,
            proposals=(),
            approach_clearance=g_verdict.approach_clearance if g_verdict is not None else None,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=(handle_reason if missing_handle else
                    f"no_allowed_graspable_part_visible_given_avoid_parts:{','.join(sorted(blocked_parts))}"),
            missing_evidence=(missing, *side_missing),
            reobservation_hint=ReobservationHint(
                missing_evidence=(missing, *side_missing),
                target_entity_id=entity_id,
                region_id=region_id,
                recommended_camera_role=camera_role,
                recommended_camera_id=camera_id,
                recommended_viewpoint_xyz_m=viewpoint,
                reason=advice,
                camera_repositioning_supported=repositioning_supported,
                unobserved_centroid_xyz_m=unobserved_centroid,
                alternatives=alternatives,
            ),
            metrics={**fresh_metrics, **prior_verdict.metrics, **int_m, **isolation_metrics, "geometric_lobe_detected": bool(handle and handle.is_detected),
                     "avoid_parts": sorted(blocked_parts), **rej_m},
            protruding_handle=None if missing_handle else handle,
            tapered_neck=neck,
        )

    # 6. Fallback to base grasp_geometry verdict or generic blocked
    return AffordanceQueryVerdict(
        decision=g_verdict.decision if g_verdict is not None else "blocked",
        entity_id=entity_id,
        contact_mode=contact_mode,
        entity_geometry=geom,
        hollow_rim=hollow,
        prior_consistency=prior_verdict,
        proposals=(),
        approach_clearance=g_verdict.approach_clearance if g_verdict is not None else None,
        scene_cursor=rec.cursor,
        supporting_observations=supporting,
        decision_ns=decision_ns,
        decision_clock_id=decision_clock_id,
        freshness_status=fresh_status,
        reason=g_verdict.reason if g_verdict is not None else "no_feasible_affordance_proposal",
        missing_evidence=g_verdict.missing_evidence if g_verdict is not None else (),
        reobservation_hint=g_verdict.reobservation_hint if g_verdict is not None else None,
        metrics={**fresh_metrics, **prior_verdict.metrics, **int_m, **(g_verdict.metrics if g_verdict is not None else {}), **rej_m},
        protruding_handle=handle,
        tapered_neck=neck,
    )
