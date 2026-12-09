"""Calibrated bilateral parallel-jaw contact and closed-loop mechanical enclosure evidence (Plane 2).

Pure 3D calibrated-geometry evidence verifiers shared by:
1. ``attachment_reconciler``: requires calibrated opposing-pad contact at both exposures (never
   scalar proximity to an OBB or uncalibrated capsules).
2. ``probe_clearance``: optional probe-specific narrowing of the stationary-target hypothesis
   ONLY when synchronized observed pose/jaw telemetry, target-attributed bilateral pad contact,
   and a verified continuous 4-sided closed loop around an observed-free inner aperture rule out
   slip/escape/pushing along the claimed probe direction.

Epistemic invariants:
- Uses TCP +X as the jaw-opening axis (matching ``EffectorState.jaw_axis_world``).
- Uncalibrated hardware (missing ``jaw_pad_calibration``), stale jaw/pose timestamps, contested
  jaw-corridor occupancy, missing/unobserved closing struts, or slippable open bars ALL fail
  closed (``ok=False`` / ``proven=False``).
- A probe-specific enclosure proof NEVER commits ``held_by_effector`` and NEVER excludes
  non-target/residual occupancy; any bounded relative-motion slack inflates carried clearance.
"""

from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from evidencescene.volumetric.clearance_primitives import (
    _capsule_sdf_points,
    _classify_probes_observed_free,
)
from evidencescene.volumetric.graph_types import CalibratedViewAdapter


def _field_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def parse_jaw_pad_calibration(eff_spec: Any) -> dict[str, float] | None:
    """Extract validated parallel-jaw pad calibration from an ``EffectorSpec`` or payload dict."""
    raw = _field_get(eff_spec, "jaw_pad_calibration")
    if raw is None:
        return None
    try:
        pw = float(_field_get(raw, "pad_width_y_m"))
        pl = float(_field_get(raw, "pad_length_z_m"))
        ft = float(_field_get(raw, "finger_thickness_m", 0.012))
        yc = float(_field_get(raw, "y_center_local_m", 0.0))
        zc = float(_field_get(raw, "z_center_local_m", 0.0))
        ascale = float(_field_get(raw, "aperture_scale", 1.0))
        aoff = float(_field_get(raw, "aperture_offset_m", 0.0))
        tol = float(_field_get(raw, "contact_tol_m", 0.006))
        min_load = float(_field_get(raw, "min_bilateral_pad_load_n", 0.5))
    except (TypeError, ValueError):
        return None
    vals = (pw, pl, ft, yc, zc, ascale, aoff, tol, min_load)
    if not all(math.isfinite(v) for v in vals):
        return None
    if pw <= 0.0 or pl <= 0.0 or ft <= 0.0 or ascale <= 0.0 or tol <= 0.0 or tol > 0.020 or min_load <= 0.0:
        return None
    return {
        "pad_width_y_m": pw,
        "pad_length_z_m": pl,
        "finger_thickness_m": ft,
        "y_center_local_m": yc,
        "z_center_local_m": zc,
        "aperture_scale": ascale,
        "aperture_offset_m": aoff,
        "contact_tol_m": tol,
        "min_bilateral_pad_load_n": min_load,
    }


def classify_pad_footprint_observability(
    *,
    T_eff: np.ndarray,
    half_gap_m: float,
    pad_cal: Mapping[str, float],
    active_views: Sequence[CalibratedViewAdapter],
    robot_link_capsules_world: Sequence[Any] = (),
) -> dict[str, Any]:
    """Classify each calibrated jaw pad strip as observed_free, self_occluded, or unoccluded.

    A pad strip is ``self_occluded`` ONLY when ZERO calibrated cameras observe empty space through
    it AND at least 5/9 inner-pad probes are blocked by robot self-masking (``exclude_mask`` or
    ``robot_surface_masks``) or foreground depth belonging to the calibrated finger solid / robot
    capsules. Missing strip points are never treated as positive contact or measured separation.
    """
    if not active_views:
        return {
            "neg_status": "unobserved",
            "pos_status": "unobserved",
            "neg_free_count": 0,
            "pos_free_count": 0,
            "neg_self_occluded_count": 0,
            "pos_self_occluded_count": 0,
            "any_observed_free": False,
        }
    R_e = np.asarray(T_eff[:3, :3], dtype=np.float64)
    p_e = np.asarray(T_eff[:3, 3], dtype=np.float64)
    hy = 0.5 * float(pad_cal["pad_width_y_m"])
    hz = 0.5 * float(pad_cal["pad_length_z_m"])
    yc = float(pad_cal["y_center_local_m"])
    zc = float(pad_cal["z_center_local_m"])
    ft = float(pad_cal["finger_thickness_m"])
    hg = float(half_gap_m)

    # Normalize optional robot capsules once for foreground finger-surface check
    caps_parsed: list[tuple[np.ndarray, np.ndarray, float]] = []
    for cap in robot_link_capsules_world or ():
        if isinstance(cap, Mapping):
            p0_c = cap.get("p0_local_m") or cap.get("p0")
            p1_c = cap.get("p1_local_m") or cap.get("p1")
            r_c = cap.get("radius_m")
        else:
            p0_c = getattr(cap, "p0_local_m", None)
            p1_c = getattr(cap, "p1_local_m", None)
            r_c = getattr(cap, "radius_m", None)
        if p0_c is not None and p1_c is not None and r_c is not None:
            caps_parsed.append(
                (np.asarray(p0_c, dtype=np.float64).reshape(3), np.asarray(p1_c, dtype=np.float64).reshape(3), float(r_c))
            )

    out: dict[str, Any] = {}
    ys_grid = (yc - 0.75 * hy, yc, yc + 0.75 * hy)
    zs_grid = (zc - 0.75 * hz, zc, zc + 0.75 * hz)
    for key_s, sign_x in (("neg", -1.0), ("pos", 1.0)):
        probes_loc = np.array(
            [[sign_x * hg, yy, zz] for yy in ys_grid for zz in zs_grid],
            dtype=np.float64,
        )
        probes_w = probes_loc @ R_e.T + p_e[None, :]
        free_cnt = 0
        self_occ_cnt = 0
        for pk in probes_w:
            seen_free = False
            seen_self_occ = False
            for vw in active_views:
                depth_arr = getattr(vw, "depth_m", None)
                if depth_arr is None:
                    continue
                h_vw, w_vw = int(depth_arr.shape[0]), int(depth_arr.shape[1])
                min_d = float(getattr(vw, "min_depth_m", 0.02))
                max_d = float(getattr(vw, "max_depth_m", 5.0))
                T_wc_raw = getattr(vw, "world_from_camera_4x4", None)
                K_raw = getattr(vw, "intrinsics_3x3", None)
                if T_wc_raw is not None and K_raw is not None:
                    T_wc = np.asarray(T_wc_raw, dtype=np.float64)
                    p_cam = T_wc[:3, :3].T @ (pk - T_wc[:3, 3])
                    z_p = float(p_cam[2])
                    if z_p <= min_d or z_p >= max_d:
                        continue
                    K = np.asarray(K_raw, dtype=np.float64)
                    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
                    u = int(round(fx * float(p_cam[0]) / z_p + cx))
                    v = int(round(fy * float(p_cam[1]) / z_p + cy))
                    use_adapter_proj = True
                elif hasattr(vw, "project_world_to_pixel") and callable(vw.project_world_to_pixel):
                    proj_p = vw.project_world_to_pixel(pk)
                    if proj_p is None:
                        continue
                    u_f, v_f, z_p = float(proj_p[0]), float(proj_p[1]), float(proj_p[2])
                    if z_p <= min_d or z_p >= max_d:
                        continue
                    u, v = int(round(u_f)), int(round(v_f))
                    use_adapter_proj = False
                else:
                    continue
                if not (0 <= v < h_vw and 0 <= u < w_vw):
                    continue
                # 1. Explicit robot self-masking (exclude_mask or robot_surface_masks)
                ex_m = getattr(vw, "exclude_mask", None)
                if ex_m is not None and bool(ex_m[v, u]):
                    seen_self_occ = True
                    continue
                rsm = getattr(vw, "robot_surface_masks", None) or {}
                if any(bool(np.asarray(m_r, dtype=bool)[v, u]) for m_r in rsm.values() if m_r is not None):
                    seen_self_occ = True
                    continue
                val_m = getattr(vw, "valid_mask", None)
                if val_m is not None and not bool(val_m[v, u]):
                    continue
                d_meas = float(depth_arr[v, u])
                if not math.isfinite(d_meas) or d_meas < min_d or d_meas > max_d:
                    continue
                if d_meas > z_p + 0.003:
                    seen_free = True
                    break
                if d_meas < z_p - 0.001:
                    # Check whether the foreground occluder at (u, v) lies on the calibrated finger solid / robot links
                    if use_adapter_proj:
                        hit_c = np.array([(u - cx) * d_meas / fx, (v - cy) * d_meas / fy, d_meas], dtype=np.float64)
                        hit_w = T_wc[:3, :3] @ hit_c + T_wc[:3, 3]
                    elif hasattr(vw, "backproject_pixels") and callable(vw.backproject_pixels):
                        hit_w = np.asarray(
                            vw.backproject_pixels(np.array([v], dtype=np.int32), np.array([u], dtype=np.int32)),
                            dtype=np.float64,
                        ).reshape(3)
                    else:
                        continue
                    hit_loc = (hit_w - p_e) @ R_e
                    in_finger_solid = (
                        (hg - 0.002 <= abs(float(hit_loc[0])) <= hg + ft + 0.005)
                        and (abs(float(hit_loc[1]) - yc) <= hy + 0.006)
                        and (abs(float(hit_loc[2]) - zc) <= hz + 0.006)
                    )
                    if in_finger_solid:
                        seen_self_occ = True
                    elif caps_parsed:
                        hit_arr = hit_w.reshape(1, 3)
                        for p0_c, p1_c, r_c in caps_parsed:
                            if float(_capsule_sdf_points(hit_arr, p0_c, p1_c, r_c)[0]) <= 0.006:
                                seen_self_occ = True
                                break
            if seen_free:
                free_cnt += 1
            elif seen_self_occ:
                self_occ_cnt += 1
        if free_cnt >= 2:
            status_s = "observed_free"
        elif free_cnt == 0 and self_occ_cnt >= 5:
            status_s = "self_occluded"
        else:
            status_s = "unoccluded"
        out[f"{key_s}_status"] = status_s
        out[f"{key_s}_free_count"] = free_cnt
        out[f"{key_s}_self_occluded_count"] = self_occ_cnt
    out["any_observed_free"] = bool(out["neg_free_count"] >= 2 or out["pos_free_count"] >= 2)
    return out


def verify_preclosure_target_attribution(
    *,
    T_ref_closed: np.ndarray,
    jaw_closed_m: float,
    pad_cal: Mapping[str, float],
    preclosure_candidates: Sequence[Mapping[str, Any]],
    current_exposed_pts_w: np.ndarray | None = None,
) -> dict[str, Any]:
    """Attribute a self-occluded closed-jaw bilateral load to a target via pre-closure measured geometry.

    Requires a cursor/clock-bound prior exposure where:
      1. The jaw was actively wider (``jaw_pre >= jaw_closed_m + 0.004`` — synchronized closure history).
      2. Directly measured pre-closure target surface points (never an OBB) occupied the calibrated
         ``(y, z)`` pad footprint at ``T_ref_closed`` with measured X span ``>= 2 * half_gap_closed - 2 mm``
         straddling both inner pad planes (rejecting air-gap / narrower objects and distant parallel blocks).
      3. Zero foreign/contested pre-closure occupancy existed inside the closing pad corridor.
      4. When ``current_exposed_pts_w`` is supplied (stationary check at closing instant), exposed
         surface points corroborate that the target remained in place from pre-closure to closure.
    """
    if not preclosure_candidates:
        return {"ok": False, "reason": "no_preclosure_history"}
    R_ref = np.asarray(T_ref_closed[:3, :3], dtype=np.float64)
    p_ref = np.asarray(T_ref_closed[:3, 3], dtype=np.float64)
    hy = 0.5 * float(pad_cal["pad_width_y_m"])
    hz = 0.5 * float(pad_cal["pad_length_z_m"])
    yc = float(pad_cal["y_center_local_m"])
    zc = float(pad_cal["z_center_local_m"])
    tol = float(pad_cal["contact_tol_m"])
    hg_closed = 0.5 * float(pad_cal["aperture_scale"]) * float(jaw_closed_m) + float(pad_cal["aperture_offset_m"])
    if hg_closed < 0.001:
        return {"ok": False, "reason": "degenerate_closed_aperture"}

    exp_arr = (
        np.asarray(current_exposed_pts_w, dtype=np.float64).reshape(-1, 3)
        if current_exposed_pts_w is not None and len(current_exposed_pts_w) >= 6
        else None
    )

    last_reason = "no_matching_preclosure_candidate"
    for cand in preclosure_candidates:
        raw_jaw_pre = cand.get("jaw_pre_m")
        if not isinstance(raw_jaw_pre, (int, float)) or isinstance(raw_jaw_pre, bool) or not math.isfinite(float(raw_jaw_pre)):
            last_reason = "missing_preclosure_jaw_width"
            continue
        jaw_pre = float(raw_jaw_pre)
        if jaw_pre < float(jaw_closed_m) + 0.004:
            last_reason = "no_synchronized_jaw_closure_history"
            continue
        hg_pre = 0.5 * float(pad_cal["aperture_scale"]) * jaw_pre + float(pad_cal["aperture_offset_m"])
        raw_pts_pre = cand.get("target_pre_pts_w")
        if raw_pts_pre is None or len(raw_pts_pre) < 6:
            last_reason = "insufficient_preclosure_target_surface"
            continue
        pts_pre = np.asarray(raw_pts_pre, dtype=np.float64).reshape(-1, 3)
        other_pre = cand.get("other_pre_pts_w")
        if other_pre is not None and len(other_pre) > 0:
            o_pre_loc = (np.asarray(other_pre, dtype=np.float64).reshape(-1, 3) - p_ref[None, :]) @ R_ref
            o_in_close = (
                (np.abs(o_pre_loc[:, 0]) <= hg_closed + tol)
                & (np.abs(o_pre_loc[:, 1] - yc) <= hy + tol)
                & (np.abs(o_pre_loc[:, 2] - zc) <= hz + tol)
            )
            if np.any(o_in_close):
                last_reason = "contested_preclosure_jaw_corridor"
                continue

        pre_loc = (pts_pre - p_ref[None, :]) @ R_ref
        pre_in_yz = (np.abs(pre_loc[:, 1] - yc) <= hy) & (np.abs(pre_loc[:, 2] - zc) <= hz)
        pre_in_open = pre_in_yz & (np.abs(pre_loc[:, 0]) <= max(hg_pre, hg_closed) + tol)
        pre_cnt = int(np.count_nonzero(pre_in_open))
        if pre_cnt < 6:
            last_reason = "target_not_in_preclosure_pad_footprint"
            continue
        x_pre = pre_loc[pre_in_open, 0]
        x_min_pre = float(np.min(x_pre))
        x_max_pre = float(np.max(x_pre))
        if (
            x_min_pre > (-hg_closed + 0.001)
            or x_max_pre < (hg_closed - 0.001)
            or (x_max_pre - x_min_pre) < (2.0 * hg_closed - 0.002)
        ):
            last_reason = "preclosure_target_narrower_than_closed_aperture"
            continue

        if exp_arr is not None:
            pre_tree = cKDTree(pts_pre, balanced_tree=False, compact_nodes=False, leafsize=24)
            d_exp, _ = pre_tree.query(exp_arr, k=1, distance_upper_bound=0.025)
            stat_frac = float(np.mean(np.isfinite(d_exp)))
            if stat_frac < 0.65:
                last_reason = "target_moved_between_preclosure_and_closure"
                continue

        return {
            "ok": True,
            "reason": "preclosure_geometry_and_closure_history_verified",
            "pre_ns": int(cand["pre_ns"]) if cand.get("pre_ns") is not None else None,
            "pre_revision": int(cand["pre_revision"]) if cand.get("pre_revision") is not None else None,
            "jaw_pre_m": round(jaw_pre, 5),
            "jaw_closure_delta_m": round(jaw_pre - float(jaw_closed_m), 5),
            "pre_corridor_points": pre_cnt,
            "pre_span_x_m": round(x_max_pre - x_min_pre, 5),
            "pre_pts_w": pts_pre,
        }
    return {"ok": False, "reason": last_reason}


def verify_bilateral_pad_contact(
    *,
    T_eff: np.ndarray,
    jaw_width_m: float,
    max_jaw_width_m: float,
    pad_cal: Mapping[str, float] | None,
    target_pts_w: np.ndarray,
    other_pts_w: np.ndarray | None = None,
    active_views: Sequence[CalibratedViewAdapter] = (),
    robot_link_capsules_world: Sequence[Any] = (),
    pad_contact_loads_n: tuple[float, float] | None = None,
    preclosure_attribution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify calibrated target-attributed contact at BOTH opposing jaw pads with zero foreign occupancy.

    Two mutually exclusive, fail-closed evidence paths:
      1. Direct geometric bilateral contact: opposing target faces observed on BOTH ``-X`` and ``+X``
         inner pad planes with zero inward air-gap separation (only 0.15 mm float32 epsilon).
      2. Self-occluded opaque-finger attribution: ONLY when missing pad strip(s) are positively
         classified as ``self_occluded`` by robot fingers / self-masking (zero observed-free pad
         probes), current-instant local geometry has zero finger-backing interpenetration and zero
         foreign corridor occupancy, calibrated bilateral per-pad loads exceed threshold, AND
         cursor/clock-bound pre-closure measured geometry + synchronized closure history attribute
         those bilateral loads to this same target.
    """
    if pad_cal is None:
        return {"ok": False, "reason": "missing_jaw_pad_calibration"}
    if not (math.isfinite(jaw_width_m) and math.isfinite(max_jaw_width_m) and max_jaw_width_m > 1e-4):
        return {"ok": False, "reason": "invalid_jaw_aperture"}
    if jaw_width_m < 0.002 or jaw_width_m > 0.88 * max_jaw_width_m:
        return {"ok": False, "reason": "jaw_aperture_not_closed_on_object"}

    half_gap = 0.5 * float(pad_cal["aperture_scale"]) * float(jaw_width_m) + float(pad_cal["aperture_offset_m"])
    if half_gap < 0.001:
        return {"ok": False, "reason": "degenerate_calibrated_pad_gap"}

    hy = 0.5 * float(pad_cal["pad_width_y_m"])
    hz = 0.5 * float(pad_cal["pad_length_z_m"])
    yc = float(pad_cal["y_center_local_m"])
    zc = float(pad_cal["z_center_local_m"])
    tol = float(pad_cal["contact_tol_m"])
    ft = float(pad_cal["finger_thickness_m"])

    pts_t = np.asarray(target_pts_w, dtype=np.float64).reshape(-1, 3)
    if len(pts_t) < 6:
        return {"ok": False, "reason": "insufficient_target_surface_points"}

    R_e = np.asarray(T_eff[:3, :3], dtype=np.float64)
    p_e = np.asarray(T_eff[:3, 3], dtype=np.float64)
    t_loc = (pts_t - p_e[None, :]) @ R_e

    # 1. Contested ownership / foreign occupancy inside jaw corridor MUST ALWAYS fail closed.
    if other_pts_w is not None and len(other_pts_w) > 0:
        o_arr = np.asarray(other_pts_w, dtype=np.float64).reshape(-1, 3)
        o_loc = (o_arr - p_e[None, :]) @ R_e
        o_in_corr = (
            (np.abs(o_loc[:, 0]) <= half_gap + tol)
            & (np.abs(o_loc[:, 1] - yc) <= hy + tol)
            & (np.abs(o_loc[:, 2] - zc) <= hz + tol)
        )
        if np.any(o_in_corr):
            return {
                "ok": False,
                "reason": "contested_jaw_corridor_foreign_occupancy",
                "foreign_corridor_points": int(np.count_nonzero(o_in_corr)),
            }

    # 2. Reject solid finger-backing interpenetration using CURRENT local observed geometry ONLY.
    hy_in = max(0.0, hy - 0.002)
    hz_in = max(0.0, hz - 0.002)
    in_yz_in = (np.abs(t_loc[:, 1] - yc) <= hy_in) & (np.abs(t_loc[:, 2] - zc) <= hz_in)
    back_neg = in_yz_in & (t_loc[:, 0] < -half_gap - tol) & (t_loc[:, 0] >= -half_gap - ft)
    back_pos = in_yz_in & (t_loc[:, 0] > half_gap + tol) & (t_loc[:, 0] <= half_gap + ft)
    if int(np.count_nonzero(back_neg)) >= 4 or int(np.count_nonzero(back_pos)) >= 4:
        return {
            "ok": False,
            "reason": "finger_backing_interpenetration",
            "back_neg_points": int(np.count_nonzero(back_neg)),
            "back_pos_points": int(np.count_nonzero(back_pos)),
        }

    # 3. Direct geometric bilateral contact check inside calibrated pad (y, z) footprint (zero inward air gap!).
    in_yz = (np.abs(t_loc[:, 1] - yc) <= hy) & (np.abs(t_loc[:, 2] - zc) <= hz)
    in_corr = in_yz & (np.abs(t_loc[:, 0]) <= half_gap + tol)
    corr_cnt = int(np.count_nonzero(in_corr))
    quant_eps = 1.5e-4
    neg_pad = in_yz & (t_loc[:, 0] >= -half_gap - tol) & (t_loc[:, 0] <= -half_gap + quant_eps)
    pos_pad = in_yz & (t_loc[:, 0] >= half_gap - quant_eps) & (t_loc[:, 0] <= half_gap + tol)
    neg_cnt = int(np.count_nonzero(neg_pad))
    pos_cnt = int(np.count_nonzero(pos_pad))

    direct_fail_reason: str | None = None
    if corr_cnt < 6:
        direct_fail_reason = "no_target_surface_in_calibrated_pad_footprint"
    elif neg_cnt < 2 or pos_cnt < 2:
        direct_fail_reason = "unilateral_or_missing_pad_contact"
    else:
        obs_span_x = float(np.max(t_loc[pos_pad, 0]) - np.min(t_loc[neg_pad, 0]))
        if obs_span_x < (2.0 * half_gap - 2.0 * quant_eps):
            direct_fail_reason = "separated_jaw_aperture_consistent_with_air_gap"
        else:
            c_neg_yz = np.median(t_loc[neg_pad, 1:3], axis=0)
            c_pos_yz = np.median(t_loc[pos_pad, 1:3], axis=0)
            if float(np.linalg.norm(c_neg_yz - c_pos_yz)) > max(hy, hz):
                direct_fail_reason = "non_opposing_pad_contact_patches"
            else:
                return {
                    "ok": True,
                    "reason": "calibrated_bilateral_pad_contact_verified",
                    "contact_source": "direct_geometric_bilateral_contact",
                    "half_gap_m": round(half_gap, 5),
                    "neg_pad_points": neg_cnt,
                    "pos_pad_points": pos_cnt,
                    "corridor_points": corr_cnt,
                    "contact_tol_m": round(tol, 5),
                }

    # 4. Self-occluded pad footprint path (opaque rendered/masked robot fingers):
    # Missing pad strip(s) are treated strictly as unobservable ONLY when actually self-occluded
    # (NEVER when observed free or unoccluded with a visible separation/gap!).
    if active_views and direct_fail_reason in (
        "no_target_surface_in_calibrated_pad_footprint",
        "unilateral_or_missing_pad_contact",
    ):
        obs_pad = classify_pad_footprint_observability(
            T_eff=T_eff,
            half_gap_m=half_gap,
            pad_cal=pad_cal,
            active_views=active_views,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        neg_missing = neg_cnt < 2
        pos_missing = pos_cnt < 2
        missing_all_self_occ = (
            not obs_pad["any_observed_free"]
            and (not neg_missing or obs_pad["neg_status"] == "self_occluded")
            and (not pos_missing or obs_pad["pos_status"] == "self_occluded")
            and (neg_missing or pos_missing)
        )
        if missing_all_self_occ:
            min_load = float(pad_cal.get("min_bilateral_pad_load_n", 0.5))
            loads_ok = (
                pad_contact_loads_n is not None
                and len(pad_contact_loads_n) == 2
                and math.isfinite(float(pad_contact_loads_n[0]))
                and math.isfinite(float(pad_contact_loads_n[1]))
                and float(pad_contact_loads_n[0]) >= min_load
                and float(pad_contact_loads_n[1]) >= min_load
            )
            if not loads_ok:
                return {
                    "ok": False,
                    "reason": "pad_footprint_self_occluded_unobservable",
                    "neg_pad_points": neg_cnt,
                    "pos_pad_points": pos_cnt,
                    "corridor_points": corr_cnt,
                    "pad_observability": obs_pad,
                }
            if not (isinstance(preclosure_attribution, Mapping) and preclosure_attribution.get("ok")):
                return {
                    "ok": False,
                    "reason": "pad_load_missing_preclosure_attribution",
                    "neg_pad_points": neg_cnt,
                    "pos_pad_points": pos_cnt,
                    "corridor_points": corr_cnt,
                    "pad_observability": obs_pad,
                    "preclosure_reason": (
                        str(preclosure_attribution.get("reason"))
                        if isinstance(preclosure_attribution, Mapping)
                        else "no_preclosure_attribution"
                    ),
                }
            return {
                "ok": True,
                "reason": "calibrated_bilateral_pad_load_attributed_under_self_occlusion",
                "contact_source": "calibrated_bilateral_load_with_preclosure_attribution",
                "half_gap_m": round(half_gap, 5),
                "neg_pad_points": neg_cnt,
                "pos_pad_points": pos_cnt,
                "corridor_points": corr_cnt,
                "contact_tol_m": round(tol, 5),
                "pad_contact_loads_n": [
                    round(float(pad_contact_loads_n[0]), 4),
                    round(float(pad_contact_loads_n[1]), 4),
                ],
                "pad_observability": obs_pad,
                "preclosure_attribution": {
                    k: v for k, v in preclosure_attribution.items() if k != "pre_pts_w"
                },
            }

    return {
        "ok": False,
        "reason": direct_fail_reason or "unilateral_or_missing_pad_contact",
        "neg_pad_points": neg_cnt,
        "pos_pad_points": pos_cnt,
        "corridor_points": corr_cnt,
    }


def _micro_dedup_3d(pts_3d: np.ndarray, cell_m: float = 0.002) -> np.ndarray:
    """Downsample 3D points to 2 mm micro-voxel centroids while preserving true 3D Euclidean geometry."""
    arr = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)
    if len(arr) <= 1:
        return arr
    inv_c = 1.0 / float(cell_m)
    ijk = np.floor(arr * inv_c).astype(np.int64)
    off = 1 << 20
    keys = ((ijk[:, 0] + off) << 42) | ((ijk[:, 1] + off) << 21) | (ijk[:, 2] + off)
    _, inv_idx, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_u = len(counts)
    out = np.zeros((n_u, 3), dtype=np.float64)
    np.add.at(out, inv_idx, arr)
    out /= counts[:, None].astype(np.float64)
    return out


def _find_continuous_3d_path(
    nodes_3d: np.ndarray,
    seed_indices: np.ndarray,
    goal_set: set[int],
    *,
    step_link_m: float,
    to_world_fn: Callable[[np.ndarray], np.ndarray],
    active_views: Sequence[CalibratedViewAdapter],
    ray_free_margin_m: float,
) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
    """Shortest surface-hugging 3D chain (``d^2``-weighted Dijkstra within ``step_link_m``) with observed-free gap veto."""
    n = len(nodes_3d)
    if n < 2 or len(seed_indices) == 0 or not goal_set:
        return False, None, None
    tree = cKDTree(nodes_3d, balanced_tree=False, compact_nodes=False, leafsize=24)
    # 1. Surface-hugging Dijkstra (minimizing sum of squared step lengths so paths stay on dense
    #    2 mm solid surface nodes around concave corners instead of taking diagonal chords across air).
    dist_cost = np.full((n,), np.inf, dtype=np.float64)
    parent = np.full((n,), -1, dtype=np.int32)
    visited = np.zeros((n,), dtype=bool)
    heap: list[tuple[float, int]] = []
    for s_i in seed_indices:
        ii = int(s_i)
        if dist_cost[ii] > 0.0:
            dist_cost[ii] = 0.0
            heapq.heappush(heap, (0.0, ii))

    goal_hit = -1
    r_f = float(step_link_m)
    while heap:
        c_cur, cur = heapq.heappop(heap)
        if visited[cur]:
            continue
        visited[cur] = True
        if goal_hit < 0 and cur in goal_set:
            goal_hit = cur
        nbrs = tree.query_ball_point(nodes_3d[cur], r=r_f)
        p_cur = nodes_3d[cur]
        for nb in nbrs:
            ni = int(nb)
            if visited[ni]:
                continue
            d = nodes_3d[ni] - p_cur
            w_edge = float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            nc = c_cur + w_edge
            if nc < dist_cost[ni]:
                dist_cost[ni] = nc
                parent[ni] = cur
                heapq.heappush(heap, (nc, ni))

    if goal_hit < 0:
        return False, None, None

    # Reconstruct surface-hugging 3D bridge path and veto any edge crossing calibrated observed-free space.
    path_idx: list[int] = []
    cur = goal_hit
    while cur >= 0:
        path_idx.append(cur)
        cur = int(parent[cur])
    path_idx.reverse()
    path_pts = nodes_3d[np.asarray(path_idx, dtype=np.int32)]

    if active_views and len(path_pts) >= 2:
        probe_chunks: list[np.ndarray] = []
        for idx_p in range(len(path_pts) - 1):
            pa = path_pts[idx_p]
            pb = path_pts[idx_p + 1]
            seg_d = float(np.linalg.norm(pb - pa))
            if seg_d > 0.0022:
                n_sub = max(1, int(math.ceil(seg_d / 0.002)) - 1)
                ts = np.linspace(0.0, 1.0, n_sub + 2, dtype=np.float64)[1:-1]
                probe_chunks.append(pa[None, :] + ts[:, None] * (pb - pa)[None, :])
        if probe_chunks:
            mids_w = to_world_fn(np.vstack(probe_chunks))
            edge_free = _classify_probes_observed_free(
                mids_w,
                active_views,
                ray_free_margin_m=min(0.004, float(ray_free_margin_m)),
            )
            if np.any(edge_free):
                return False, None, None

    return True, path_pts, visited


def _strut_bridges_bar_to_body_3d(
    pts_xbs: np.ndarray,
    *,
    bar_xbs: np.ndarray,
    body_xbs: np.ndarray,
    s_bar_hi: float,
    s_body_lo: float,
    step_link_m: float,
    to_world_fn: Callable[[np.ndarray], np.ndarray],
    active_views: Sequence[CalibratedViewAdapter],
    ray_free_margin_m: float,
) -> tuple[bool, float, np.ndarray | None, np.ndarray | None]:
    """Verify unbroken 3D material strut connecting pinched bar to opposing body across the full aperture."""
    if len(pts_xbs) < 6 or len(bar_xbs) < 2 or len(body_xbs) < 2:
        return False, float("inf"), None, None
    nodes = _micro_dedup_3d(pts_xbs, cell_m=0.002)
    if len(nodes) < 4:
        return False, float("inf"), None, None

    # True 3D attachment at BOTH bar and body junctions (rejects depth-separated or floating stubs).
    bar_nodes_u = _micro_dedup_3d(bar_xbs, cell_m=0.002)
    body_nodes_u = _micro_dedup_3d(body_xbs, cell_m=0.002)
    bar_tree = cKDTree(bar_nodes_u, balanced_tree=False, compact_nodes=False, leafsize=24)
    body_tree = cKDTree(body_nodes_u, balanced_tree=False, compact_nodes=False, leafsize=24)
    d_bar, i_bar = bar_tree.query(nodes, k=1, distance_upper_bound=float(step_link_m))
    d_body, i_body = body_tree.query(nodes, k=1, distance_upper_bound=float(step_link_m))
    raw_seeds = np.flatnonzero(np.isfinite(d_bar) & (nodes[:, 2] <= s_bar_hi + 0.004))
    raw_goals = np.flatnonzero(np.isfinite(d_body) & (nodes[:, 2] >= s_body_lo - 0.004))
    if len(raw_seeds) == 0 or len(raw_goals) == 0:
        return False, float("inf"), None, None
    # Veto junction links that jump across calibrated observed-free air gaps at the bar or body face.
    if active_views:
        rfm = min(0.004, float(ray_free_margin_m))
        keep_seeds: list[int] = []
        for si in raw_seeds:
            if float(d_bar[si]) <= 0.0015:
                keep_seeds.append(int(si))
            else:
                mid_w = to_world_fn(0.5 * (nodes[si : si + 1] + bar_nodes_u[int(i_bar[si]) : int(i_bar[si]) + 1]))
                if not bool(np.any(_classify_probes_observed_free(mid_w, active_views, ray_free_margin_m=rfm))):
                    keep_seeds.append(int(si))
        keep_goals: set[int] = set()
        for gi in raw_goals:
            if float(d_body[gi]) <= 0.0015:
                keep_goals.add(int(gi))
            else:
                mid_w = to_world_fn(0.5 * (nodes[gi : gi + 1] + body_nodes_u[int(i_body[gi]) : int(i_body[gi]) + 1]))
                if not bool(np.any(_classify_probes_observed_free(mid_w, active_views, ray_free_margin_m=rfm))):
                    keep_goals.add(int(gi))
        bar_seeds = np.asarray(keep_seeds, dtype=np.int32)
        body_goals = keep_goals
    else:
        bar_seeds = raw_seeds
        body_goals = set(int(i) for i in raw_goals)
    if len(bar_seeds) == 0 or not body_goals:
        return False, float("inf"), None, None

    ok_path, _path_pts, visited = _find_continuous_3d_path(
        nodes,
        bar_seeds,
        body_goals,
        step_link_m=step_link_m,
        to_world_fn=to_world_fn,
        active_views=active_views,
        ray_free_margin_m=ray_free_margin_m,
    )
    if not ok_path or visited is None:
        return False, float("inf"), None, None

    comp = nodes[visited]
    span_lo = s_bar_hi + 0.002
    span_hi = s_body_lo - 0.002
    in_span = comp[(comp[:, 2] >= s_bar_hi - 0.002) & (comp[:, 2] <= s_body_lo + 0.002)]
    if len(in_span) < 4:
        return False, float("inf"), None, None
    # Require 100% bin coverage across the entire open aperture interior (zero interior gaps >= 4 mm).
    if span_hi > span_lo + 0.002:
        inner_s = comp[(comp[:, 2] >= span_lo) & (comp[:, 2] <= span_hi), 2]
        n_bins = max(2, int(math.ceil((span_hi - span_lo) / 0.004)))
        if len(inner_s) < n_bins:
            return False, float("inf"), None, None
        bin_idx = np.clip(
            np.floor(((inner_s - span_lo) / max(1e-6, span_hi - span_lo)) * n_bins).astype(np.int32),
            0,
            n_bins - 1,
        )
        if len(np.unique(bin_idx)) < n_bins:
            return False, float("inf"), None, None

    b_inner = float(np.percentile(in_span[:, 1], 10))
    bar_junc = comp[comp[:, 2] <= s_bar_hi + 0.004]
    body_junc = comp[comp[:, 2] >= s_body_lo - 0.004]
    return True, b_inner, bar_junc, body_junc


def evaluate_closed_loop_enclosure(
    *,
    T0: np.ndarray,
    T1: np.ndarray,
    eff_spec: Any,
    eff_state_obs: Mapping[str, Any] | None,
    target_occ_xyz: np.ndarray,
    other_occ_xyz: np.ndarray,
    active_views: Sequence[CalibratedViewAdapter],
    voxel_size_m: float,
    max_skew_ns: int = 100_000_000,
    ray_free_margin_m: float = 0.012,
    robot_link_capsules_world: Sequence[Any] = (),
    preclosure_candidates: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Prove whether a calibrated closed-loop mechanical interlock rules out stationary-target slip along T0->T1.

    Strictly fail-closed: returns ``{"proven": False, "reason": ...}`` on missing calibration, stale jaw
    or pose telemetry, contested jaw occupancy, unobserved aperture, missing/unseen closing strut, or
    slippable/unconstrained probe directions. NEVER commits ``held_by_effector``.
    """
    pad_cal = parse_jaw_pad_calibration(eff_spec)
    if pad_cal is None:
        return {"proven": False, "reason": "missing_jaw_pad_calibration"}
    max_jaw = _field_get(eff_spec, "max_jaw_width_m")
    if not isinstance(max_jaw, (int, float)) or isinstance(max_jaw, bool) or float(max_jaw) <= 1e-4:
        return {"proven": False, "reason": "missing_max_jaw_width"}
    max_jaw_f = float(max_jaw)

    if not isinstance(eff_state_obs, Mapping):
        return {"proven": False, "reason": "missing_observed_effector_state"}
    if eff_state_obs.get("pose_observed") is False:
        return {"proven": False, "reason": "effector_pose_unobserved"}

    # 1. Require synchronized observed pose AND jaw telemetry (reject stale jaw or unsynced clocks!).
    raw_pose = eff_state_obs.get("pose_se3")
    raw_jaw = eff_state_obs.get("jaw_width_m")
    if raw_pose is None or not isinstance(raw_jaw, (int, float)) or isinstance(raw_jaw, bool) or not math.isfinite(float(raw_jaw)):
        return {"proven": False, "reason": "missing_pose_or_jaw_telemetry"}
    jaw_w = float(raw_jaw)
    p_clk = eff_state_obs.get("pose_clock_id")
    p_ns = eff_state_obs.get("pose_timestamp_ns")
    j_clk = eff_state_obs.get("jaw_clock_id")
    j_ns = eff_state_obs.get("jaw_timestamp_ns")
    if not p_clk or p_ns is None or not j_clk or j_ns is None or str(p_clk) != str(j_clk):
        return {"proven": False, "reason": "stale_or_unsynchronized_jaw_telemetry"}

    # Check synchronization against calibrated active views on the same clock.
    view_synced = False
    synced_view_ns: int | None = None
    for vw in active_views:
        v_clk = getattr(vw, "sensor_clock_id", None)
        v_ns = getattr(vw, "observation_ns", None)
        if v_clk and v_ns is not None and str(v_clk) == str(p_clk):
            if abs(int(p_ns) - int(v_ns)) <= int(max_skew_ns) and abs(int(j_ns) - int(v_ns)) <= int(max_skew_ns):
                view_synced = True
                synced_view_ns = int(v_ns)
                break
    if not view_synced:
        return {"proven": False, "reason": "stale_jaw_or_pose_camera_skew"}

    # Extract optional calibrated per-pad normal contact loads ONLY when synchronized to the same clock & instant.
    fresh_pad_loads: tuple[float, float] | None = None
    raw_loads = eff_state_obs.get("pad_contact_loads_n")
    l_clk = eff_state_obs.get("pad_load_clock_id")
    l_ns = eff_state_obs.get("pad_load_timestamp_ns")
    if (
        raw_loads is not None
        and len(raw_loads) == 2
        and l_clk
        and l_ns is not None
        and str(l_clk) == str(p_clk)
        and synced_view_ns is not None
        and abs(int(l_ns) - synced_view_ns) <= int(max_skew_ns)
    ):
        try:
            fl0, fl1 = float(raw_loads[0]), float(raw_loads[1])
            if math.isfinite(fl0) and math.isfinite(fl1) and fl0 >= 0.0 and fl1 >= 0.0:
                fresh_pad_loads = (fl0, fl1)
        except (TypeError, ValueError):
            fresh_pad_loads = None

    # Verify T0 matches observed effector pose within calibrated spatial error bound.
    try:
        T_obs = np.asarray(raw_pose, dtype=np.float64).reshape(4, 4)
    except Exception:
        return {"proven": False, "reason": "invalid_observed_pose"}
    if float(np.linalg.norm(T0[:3, 3] - T_obs[:3, 3])) > pad_cal["contact_tol_m"]:
        return {"proven": False, "reason": "probe_start_deviates_from_observed_effector_pose"}
    dR_obs = T0[:3, :3] @ T_obs[:3, :3].T
    rot_obs_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(dR_obs)) - 1.0)))))
    if rot_obs_deg > 5.0:
        return {"proven": False, "reason": "probe_start_rotation_deviates_from_observed_pose"}

    # Require near-pure translational probe along a non-zero withdrawal direction.
    delta_w = T1[:3, 3] - T0[:3, 3]
    dist_w = float(np.linalg.norm(delta_w))
    if dist_w < 0.005:
        return {"proven": False, "reason": "probe_displacement_too_small"}
    dR_seg = T1[:3, :3] @ T0[:3, :3].T
    rot_seg_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(dR_seg)) - 1.0)))))
    if rot_seg_deg > 6.0:
        return {"proven": False, "reason": "unconstrained_probe_rotation"}

    # 2. Target-attributed calibrated bilateral pad contact + zero foreign jaw-corridor occupancy.
    pre_attr: dict[str, Any] | None = None
    if preclosure_candidates:
        pre_attr = verify_preclosure_target_attribution(
            T_ref_closed=T0,
            jaw_closed_m=jaw_w,
            pad_cal=pad_cal,
            preclosure_candidates=preclosure_candidates,
            current_exposed_pts_w=target_occ_xyz,
        )
    pad_res = verify_bilateral_pad_contact(
        T_eff=T0,
        jaw_width_m=jaw_w,
        max_jaw_width_m=max_jaw_f,
        pad_cal=pad_cal,
        target_pts_w=target_occ_xyz,
        other_pts_w=other_occ_xyz,
        active_views=active_views,
        robot_link_capsules_world=robot_link_capsules_world,
        pad_contact_loads_n=fresh_pad_loads,
        preclosure_attribution=pre_attr,
    )
    if not pad_res.get("ok"):
        return {"proven": False, "reason": str(pad_res.get("reason") or "bilateral_pad_contact_failed"), "bilateral_contact": pad_res}

    R0 = T0[:3, :3]
    p0 = T0[:3, 3]
    u_loc = R0.T @ (delta_w / dist_w)
    if abs(float(u_loc[0])) > 0.25:
        return {"proven": False, "reason": "probe_escapes_along_jaw_axis", "bilateral_contact": pad_res}

    half_gap = float(pad_res["half_gap_m"])
    hy = 0.5 * pad_cal["pad_width_y_m"]
    hz = 0.5 * pad_cal["pad_length_z_m"]
    yc = pad_cal["y_center_local_m"]
    zc = pad_cal["z_center_local_m"]
    tol = pad_cal["contact_tol_m"]

    t_loc = (np.asarray(target_occ_xyz, dtype=np.float64).reshape(-1, 3) - p0[None, :]) @ R0
    o_loc = (
        (np.asarray(other_occ_xyz, dtype=np.float64).reshape(-1, 3) - p0[None, :]) @ R0
        if len(other_occ_xyz) > 0
        else np.empty((0, 3), dtype=np.float64)
    )
    slab_x = half_gap + max(2.0 * tol, float(voxel_size_m))
    slab_t = t_loc[np.abs(t_loc[:, 0]) <= slab_x]
    if len(slab_t) < 16:
        return {"proven": False, "reason": "insufficient_loop_plane_target_voxels", "bilateral_contact": pad_res}

    in_bar_yz = (np.abs(slab_t[:, 1] - yc) <= hy) & (np.abs(slab_t[:, 2] - zc) <= hz)
    bar_pts = slab_t[in_bar_yz]
    # When opaque closed fingers genuinely self-occlude the central pinched bar band (and pre-closure
    # stationary geometry + synchronized bilateral pad load verified it), recover ONLY the occluded
    # pinched bar band strictly inside the finger shadow (NEVER struts, body wall, or aperture!).
    pre_shadow_bar: np.ndarray | None = None
    if (
        pad_res.get("contact_source") == "calibrated_bilateral_load_with_preclosure_attribution"
        and pre_attr is not None
        and pre_attr.get("ok")
        and pre_attr.get("pre_pts_w") is not None
    ):
        pre_loc_loop = (np.asarray(pre_attr["pre_pts_w"], dtype=np.float64).reshape(-1, 3) - p0[None, :]) @ R0
        in_shadow = (
            (np.abs(pre_loc_loop[:, 0]) <= half_gap + tol)
            & (np.abs(pre_loc_loop[:, 1] - yc) <= hy + 0.005)
            & (np.abs(pre_loc_loop[:, 2] - zc) <= hz + 0.005)
        )
        if int(np.count_nonzero(in_shadow)) >= 4:
            pre_shadow_bar = pre_loc_loop[in_shadow]
            bar_pts = np.vstack([bar_pts, pre_shadow_bar]) if len(bar_pts) > 0 else pre_shadow_bar
    if len(bar_pts) < 4:
        return {"proven": False, "reason": "missing_pinched_bar_voxels", "bilateral_contact": pad_res}

    step_link = 0.0055
    best_fail_rank = -1
    last_failure = "no_closed_loop_aperture_verified"

    def _record_fail(rank: int, reason_str: str) -> None:
        nonlocal best_fail_rank, last_failure
        if rank > best_fail_rank:
            best_fail_rank = rank
            last_failure = reason_str

    for dir_span in (1.0, -1.0):
        s_all = dir_span * (slab_t[:, 2] - zc)
        b_all = slab_t[:, 1] - yc
        s_bar = dir_span * (bar_pts[:, 2] - zc)
        s_bar_lo = float(np.percentile(s_bar, 5))
        s_bar_hi = float(np.percentile(s_bar, 95))

        # Locate opposing body wall beyond an open aperture of >= 12 mm along dir_span.
        center_band = np.abs(b_all) <= max(0.5 * hy, 0.008)
        ahead_body = s_all[center_band & (s_all >= s_bar_hi + 0.012)]
        if len(ahead_body) < 4:
            _record_fail(1, "no_opposing_loop_wall_observed")
            continue
        s_body_lo = float(np.percentile(ahead_body, 5))
        ap_width = s_body_lo - s_bar_hi
        if ap_width < 0.012 or ap_width > 0.14:
            _record_fail(2, "invalid_loop_aperture_span")
            continue

        # Ensure aperture center is truly empty (not a solid slab) and positively observed FREE by camera rays.
        in_ap_t = center_band & (s_all > s_bar_hi + 0.004) & (s_all < s_body_lo - 0.004)
        if np.any(in_ap_t):
            _record_fail(3, "aperture_interior_not_hollow")
            continue
        if len(o_loc) > 0:
            o_s = dir_span * (o_loc[:, 2] - zc)
            o_b = o_loc[:, 1] - yc
            in_ap_o = (
                (np.abs(o_loc[:, 0]) <= half_gap + tol)
                & (np.abs(o_b) <= hy)
                & (o_s > s_bar_hi + 0.003)
                & (o_s < s_body_lo - 0.003)
            )
            if np.any(in_ap_o):
                _record_fail(4, "foreign_occupancy_inside_loop_aperture")
                continue
        s_ap_mid = 0.5 * (s_bar_hi + s_body_lo)
        ap_probe_loc = np.array([[0.0, yc, zc + dir_span * s_ap_mid]], dtype=np.float64)
        ap_probe_w = ap_probe_loc @ R0.T + p0[None, :]
        if not bool(np.all(_classify_probes_observed_free(ap_probe_w, active_views, ray_free_margin_m=ray_free_margin_m))):
            _record_fail(5, "loop_aperture_unobserved")
            continue

        # Verify BOTH closing struts (+b and -b) connect bar to opposing wall continuously in TRUE 3D
        # (rejects partial gaps, depth-separated edges, and unobserved-free cracks), plus 3D closure
        # along both the opposing body wall and the pinched bar!
        x_all = slab_t[:, 0]
        bar_xbs_base = np.column_stack([bar_pts[:, 0], bar_pts[:, 1] - yc, s_bar])
        body_mask_wall = (s_all >= s_body_lo - 0.001) & (s_all <= s_body_lo + 0.025)
        body_xbs_base = np.column_stack([x_all[body_mask_wall], b_all[body_mask_wall], s_all[body_mask_wall]])
        strut_inner: dict[int, float] = {}
        bar_juncs_3d: dict[int, np.ndarray] = {}
        body_juncs_3d: dict[int, np.ndarray] = {}
        struts_ok = True

        def _xbs_to_world(pts_xbs_in: np.ndarray, sign_b: float) -> np.ndarray:
            loc_3 = np.column_stack(
                [
                    pts_xbs_in[:, 0],
                    yc + sign_b * pts_xbs_in[:, 1],
                    zc + dir_span * pts_xbs_in[:, 2],
                ]
            )
            return loc_3 @ R0.T + p0[None, :]

        for side_b in (1, -1):
            b_signed = side_b * b_all
            sel_s = (
                (b_signed >= 0.20 * hy)
                & (b_signed <= 0.14)
                & (s_all >= s_bar_lo - 0.006)
                & (s_all <= s_body_lo + 0.006)
            )
            bar_xbs_s = np.column_stack([bar_xbs_base[:, 0], side_b * bar_xbs_base[:, 1], bar_xbs_base[:, 2]])
            body_xbs_s = np.column_stack([body_xbs_base[:, 0], side_b * body_xbs_base[:, 1], body_xbs_base[:, 2]])
            ok_s, b_in, bj_s, wj_s = _strut_bridges_bar_to_body_3d(
                np.column_stack([x_all[sel_s], b_signed[sel_s], s_all[sel_s]]),
                bar_xbs=bar_xbs_s,
                body_xbs=body_xbs_s,
                s_bar_hi=s_bar_hi,
                s_body_lo=s_body_lo,
                step_link_m=step_link,
                to_world_fn=lambda arr, _sb=float(side_b): _xbs_to_world(arr, _sb),
                active_views=active_views,
                ray_free_margin_m=ray_free_margin_m,
            )
            if not ok_s or bj_s is None or wj_s is None:
                struts_ok = False
                _record_fail(6, "missing_or_unobserved_closing_strut")
                break
            strut_inner[side_b] = b_in
            bar_juncs_3d[side_b] = np.column_stack([bj_s[:, 0], side_b * bj_s[:, 1], bj_s[:, 2]])
            body_juncs_3d[side_b] = np.column_stack([wj_s[:, 0], side_b * wj_s[:, 1], wj_s[:, 2]])
        if not struts_ok:
            continue

        # Verify 3D material closure along BOTH the opposing body wall AND the pinched bar between +b and -b junctions.
        body_wall_nodes = _micro_dedup_3d(body_xbs_base, cell_m=0.002)
        bar_span_mask = (s_all >= s_bar_lo - 0.001) & (s_all <= s_bar_hi + 0.001)
        bar_wall_pts = np.column_stack([x_all[bar_span_mask], b_all[bar_span_mask], s_all[bar_span_mask]])
        if pre_shadow_bar is not None:
            ps_s = dir_span * (pre_shadow_bar[:, 2] - zc)
            ps_ok = (ps_s >= s_bar_lo - 0.001) & (ps_s <= s_bar_hi + 0.001)
            if np.any(ps_ok):
                ps_xbs = np.column_stack([pre_shadow_bar[ps_ok, 0], pre_shadow_bar[ps_ok, 1] - yc, ps_s[ps_ok]])
                bar_wall_pts = np.vstack([bar_wall_pts, ps_xbs]) if len(bar_wall_pts) > 0 else ps_xbs
        bar_wall_nodes = _micro_dedup_3d(bar_wall_pts, cell_m=0.002)
        loop_closed_ok = True
        for seg_nodes, j_pos, j_neg in (
            (body_wall_nodes, body_juncs_3d[1], body_juncs_3d[-1]),
            (bar_wall_nodes, bar_juncs_3d[1], bar_juncs_3d[-1]),
        ):
            if len(seg_nodes) < 2 or len(j_pos) == 0 or len(j_neg) == 0:
                loop_closed_ok = False
                break
            d_jp, _ = cKDTree(j_pos, balanced_tree=False, compact_nodes=False, leafsize=24).query(
                seg_nodes, k=1, distance_upper_bound=step_link
            )
            d_jn, _ = cKDTree(j_neg, balanced_tree=False, compact_nodes=False, leafsize=24).query(
                seg_nodes, k=1, distance_upper_bound=step_link
            )
            seeds_seg = np.flatnonzero(np.isfinite(d_jp))
            goals_seg = set(int(i) for i in np.flatnonzero(np.isfinite(d_jn)))
            ok_seg, _, _ = _find_continuous_3d_path(
                seg_nodes,
                seeds_seg,
                goals_seg,
                step_link_m=step_link,
                to_world_fn=lambda arr: _xbs_to_world(arr, 1.0),
                active_views=active_views,
                ray_free_margin_m=ray_free_margin_m,
            )
            if not ok_seg:
                loop_closed_ok = False
                break
        if not loop_closed_ok:
            _record_fail(6, "missing_or_unobserved_closing_strut")
            continue

        # Step 4: Kinematic non-escape proof for the claimed probe direction u_loc.
        # Mode 1: Transverse motion strongly into a verified closing strut while tips extend into the aperture.
        u_b = float(u_loc[1])
        u_s = float(dir_span * u_loc[2])
        if abs(u_b) >= 0.70 and u_s >= -0.35 and hz >= s_bar_hi + 0.003:
            side_u = 1 if u_b > 0.0 else -1
            slack_m = max(0.0, float(strut_inner[side_u]) - hy)
            if slack_m <= 0.025:
                return {
                    "proven": True,
                    "mode": "closed_loop_strut_interlock",
                    "reason": "verified_closed_loop_strut_interlock",
                    "allowed_slack_m": round(slack_m, 5),
                    "bilateral_contact": pad_res,
                    "loop_metrics": {
                        "aperture_span_m": round(ap_width, 5),
                        "strut_pos_inner_m": round(strut_inner[1], 5),
                        "strut_neg_inner_m": round(strut_inner[-1], 5),
                        "u_local": [round(float(v), 4) for v in u_loc],
                    },
                }
            _record_fail(7, "excessive_loop_sliding_slack")
            continue

        # Mode 2: Axial pullout (-dir_span) mechanically blocked by a verified wider target stop ahead of pads.
        if u_s <= -0.70:
            s_t_full = dir_span * (t_loc[:, 2] - zc)
            b_t_full = t_loc[:, 1] - yc
            ahead_stop = (s_t_full >= s_bar_hi) & (s_t_full <= s_body_lo + 0.015) & (np.abs(b_t_full) <= hy + 0.015)
            stop_neg = ahead_stop & (t_loc[:, 0] < -half_gap - 0.004)
            stop_pos = ahead_stop & (t_loc[:, 0] > half_gap + 0.004)
            if int(np.count_nonzero(stop_neg)) >= 2 and int(np.count_nonzero(stop_pos)) >= 2:
                s_stop_lo = float(
                    min(np.percentile(s_t_full[stop_neg], 10), np.percentile(s_t_full[stop_pos], 10))
                )
                slack_m = max(0.0, s_stop_lo - s_bar_hi)
                if slack_m <= 0.020:
                    return {
                        "proven": True,
                        "mode": "closed_loop_flange_pull_interlock",
                        "reason": "verified_closed_loop_flange_pull_interlock",
                        "allowed_slack_m": round(slack_m, 5),
                        "bilateral_contact": pad_res,
                        "loop_metrics": {
                            "aperture_span_m": round(ap_width, 5),
                            "stop_neg_points": int(np.count_nonzero(stop_neg)),
                            "stop_pos_points": int(np.count_nonzero(stop_pos)),
                            "u_local": [round(float(v), 4) for v in u_loc],
                        },
                    }
            _record_fail(7, "slippable_along_probe_direction")
            continue

        _record_fail(7, "probe_direction_not_mechanically_interlocked")

    return {"proven": False, "reason": last_failure, "bilateral_contact": pad_res}
