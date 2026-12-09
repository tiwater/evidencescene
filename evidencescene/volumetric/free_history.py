"""Calibrated multi-exposure registered free-space history for robot self-occlusion.

Certifies 3D probes that are currently occluded ONLY by the robot's own calibrated
geometry (``robot_surface_masks`` or ``robot_link_capsules_world``) using verified
prior exposures from the exact same camera registration.

Strict fail-closed invariants:
  - Zero tolerance relaxation: historical rays use the caller's exact ``ray_free_margin_m``.
  - External obstacle priority: callers run collision checks against current occupied
    voxels first; history NEVER overrides a measured ``blocked`` verdict.
  - Strict invalidation: calibration drift, uncalibrated ``pose_source``, sensor clock
    changes, duplicate captures (identical ``observation_id`` or content buffer),
    non-monotonic timestamps, unmonitored continuity gaps, age expiration, explicit
    invalidation, scene resets, or ANY unexplained non-robot depth change purge history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from evidencescene.volumetric.clearance_primitives import (
    Capsule3D,
    _classify_probes_observed_free,
    _rays_intersect_world_capsules,
    _view_calibration_sig,
    mask_points_in_world_capsules,
    robot_capsule_pad_m,
)
from evidencescene.volumetric.graph_types import CalibratedViewAdapter

DEFAULT_MAX_HISTORY_AGE_NS = 3_000_000_000  # 3.0 s total retention
DEFAULT_MAX_CONTINUITY_GAP_NS = 500_000_000  # 0.5 s max unmonitored gap between exposures
DEFAULT_MAX_HISTORY_ENTRIES = 4
STATIC_DEPTH_CHANGE_TOL_M = 0.015


@dataclass(frozen=True)
class RegisteredFreeExposure:
    """Immutable verified exposure retained for calibrated self-occlusion free-space checks."""

    view: CalibratedViewAdapter
    robot_capsules: tuple[Capsule3D, ...]
    cal_sig: bytes
    content_sig: bytes


def _union_robot_surface_masks(
    view: CalibratedViewAdapter,
    *,
    dilate_px: int = 0,
) -> np.ndarray | None:
    """Return 2D boolean union of ``view.robot_surface_masks`` (optionally 8-connected dilated)."""
    masks = view.robot_surface_masks
    if not masks:
        return None
    arrs = [np.asarray(m, dtype=np.bool_) for m in masks.values()]
    if not arrs:
        return None
    union = arrs[0].copy() if len(arrs) == 1 else np.logical_or.reduce(arrs)
    if dilate_px > 0 and union.ndim == 2 and union.shape[0] > 2 and union.shape[1] > 2:
        for _ in range(int(dilate_px)):
            d = union.copy()
            d[1:, :] |= union[:-1, :]
            d[:-1, :] |= union[1:, :]
            d[:, 1:] |= union[:, :-1]
            d[:, :-1] |= union[:, 1:]
            d[1:, 1:] |= union[:-1, :-1]
            d[1:, :-1] |= union[:-1, 1:]
            d[:-1, 1:] |= union[1:, :-1]
            d[:-1, :-1] |= union[1:, 1:]
            union = d
    return union


def _effective_valid_map(view: CalibratedViewAdapter) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(valid_eff, depth_f64)`` matching ``CalibratedViewAdapter.effective_valid_at``."""
    d = np.asarray(view.depth_m, dtype=np.float64)
    val = np.isfinite(d) & (d >= float(view.min_depth_m)) & (d <= float(view.max_depth_m))
    if view.valid_mask is not None:
        val &= np.asarray(view.valid_mask, dtype=np.bool_)
    if view.exclude_mask is not None:
        val &= ~np.asarray(view.exclude_mask, dtype=np.bool_)
    return val, d


def _pixels_explained_by_robot(
    vi: np.ndarray,
    ui: np.ndarray,
    view: CalibratedViewAdapter,
    robot_capsules: Sequence[Capsule3D],
    *,
    rsm_dilated: np.ndarray | None,
    rcap_pad_m: float,
    max_view_mask_fraction: float = 0.85,
) -> np.ndarray:
    """Return boolean mask ``(M,)`` where True iff pixel change is explained by calibrated robot geometry."""
    m = len(vi)
    explained = np.zeros((m,), dtype=bool)
    if m == 0:
        return explained
    if rsm_dilated is not None:
        explained |= rsm_dilated[vi, ui]
    if not robot_capsules or bool(explained.all()):
        return explained

    K = np.asarray(view.intrinsics_3x3, dtype=np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    if abs(fx) < 1e-9 or abs(fy) < 1e-9:
        return explained
    cx, cy = float(K[0, 2]), float(K[1, 2])
    T_wc = np.asarray(view.world_from_camera_4x4, dtype=np.float64)
    R_wc = T_wc[:3, :3]
    t_wc = T_wc[:3, 3]

    rem = np.flatnonzero(~explained)
    vi_r = vi[rem]
    ui_r = ui[rem]
    z_raw = np.asarray(view.depth_m[vi_r, ui_r], dtype=np.float64)
    val_raw = np.isfinite(z_raw) & (z_raw >= float(view.min_depth_m)) & (z_raw <= float(view.max_depth_m))
    if view.valid_mask is not None:
        val_raw &= np.asarray(view.valid_mask[vi_r, ui_r], dtype=np.bool_)

    if np.any(val_raw):
        loc_v = np.flatnonzero(val_raw)
        z_v = z_raw[loc_v]
        x_c = (ui_r[loc_v].astype(np.float64) - cx) * z_v / fx
        y_c = (vi_r[loc_v].astype(np.float64) - cy) * z_v / fy
        q_w = np.column_stack([x_c, y_c, z_v]) @ R_wc.T + t_wc[None, :]
        hit_c = mask_points_in_world_capsules(q_w, robot_capsules, pad_m=float(rcap_pad_m))
        if np.any(hit_c):
            explained[rem[loc_v[hit_c]]] = True

    # Only when exclude_mask zeroed/invalidated depth inside a localized mask, check 3D ray vs robot capsules.
    em = view.exclude_mask
    if em is not None and float(np.mean(em)) < float(max_view_mask_fraction):
        em_invalid = (~val_raw) & np.asarray(em[vi_r, ui_r], dtype=np.bool_)
        if np.any(em_invalid):
            loc_e = np.flatnonzero(em_invalid)
            z_far = float(view.max_depth_m)
            x_e = (ui_r[loc_e].astype(np.float64) - cx) * z_far / fx
            y_e = (vi_r[loc_e].astype(np.float64) - cy) * z_far / fy
            ray_end_w = np.column_stack([x_e, y_e, np.full((len(loc_e),), z_far, dtype=np.float64)]) @ R_wc.T + t_wc[None, :]
            hit_ray = _rays_intersect_world_capsules(
                t_wc,
                ray_end_w,
                robot_capsules,
                pad_m=float(rcap_pad_m),
            )
            if np.any(hit_ray):
                explained[rem[loc_e[hit_ray]]] = True

    return explained


def verify_static_non_robot_scene_unchanged(
    prev_exp: RegisteredFreeExposure,
    now_view: CalibratedViewAdapter,
    now_robot_capsules: Sequence[Capsule3D],
    *,
    voxel_size_m: float,
    depth_change_tol_m: float = STATIC_DEPTH_CHANGE_TOL_M,
) -> tuple[bool, str | None]:
    """Verify that every depth/validity change between ``prev_exp`` and ``now_view`` belongs to the robot."""
    v_prev = prev_exp.view
    v_now = now_view
    if v_prev.height != v_now.height or v_prev.width != v_now.width:
        return False, "calibration_drift"

    h, w = int(v_now.height), int(v_now.width)
    val_p, d_p = _effective_valid_map(v_prev)
    val_n, d_n = _effective_valid_map(v_now)

    both_val = val_p & val_n
    diff = np.zeros((h, w), dtype=np.float64)
    if np.any(both_val):
        diff[both_val] = d_n[both_val] - d_p[both_val]

    tol = float(depth_change_tol_m)
    closer = both_val & (diff < -tol)
    farther = both_val & (diff > tol)
    appeared = val_n & (~val_p)
    disappeared = val_p & (~val_n)

    n_static_match = int(np.count_nonzero(both_val & (~closer) & (~farther)))
    if v_prev.far_plane_is_free_space and v_now.far_plane_is_free_space:
        fp_p = (~val_p) & np.isfinite(d_p) & (d_p > float(v_prev.max_depth_m))
        fp_n = (~val_n) & np.isfinite(d_n) & (d_n > float(v_now.max_depth_m))
        if v_prev.exclude_mask is not None:
            fp_p &= ~np.asarray(v_prev.exclude_mask, dtype=np.bool_)
        if v_now.exclude_mask is not None:
            fp_n &= ~np.asarray(v_now.exclude_mask, dtype=np.bool_)
        n_static_match += int(np.count_nonzero(fp_p & fp_n))

    if n_static_match < 32:
        return False, "insufficient_static_reference"

    changed_any = closer | farther | appeared | disappeared
    n_changed = int(np.count_nonzero(changed_any))
    if n_changed == 0:
        return True, None

    n_val_p = int(np.count_nonzero(val_p))
    thr_closer = max(4, min(24, int(0.0005 * max(1, n_static_match))))
    thr_both = max(8, min(48, int(0.002 * max(1, n_static_match))))
    thr_app = max(4, min(24, int(0.0005 * (h * w))))
    thr_dis = max(8, min(64, int(0.003 * max(1, n_val_p))))

    rsm_prev = _union_robot_surface_masks(v_prev, dilate_px=1)
    rsm_now = _union_robot_surface_masks(v_now, dilate_px=1)
    has_robot_geom = bool(
        rsm_prev is not None
        or rsm_now is not None
        or prev_exp.robot_capsules
        or now_robot_capsules
    )
    if not has_robot_geom:
        n_closer = int(np.count_nonzero(closer))
        n_farther = int(np.count_nonzero(farther))
        n_app = int(np.count_nonzero(appeared))
        n_dis = int(np.count_nonzero(disappeared))
        if (
            n_closer >= thr_closer
            or (n_closer + n_farther) >= thr_both
            or n_app >= thr_app
            or n_dis >= thr_dis
        ):
            return False, "scene_change_detected"
        return True, None

    vi_c, ui_c = np.nonzero(changed_any)
    rcap_pad = robot_capsule_pad_m(voxel_size_m) + 0.008

    # Fast early rejection on massive scene shifts without unprojecting >25k pixels.
    if len(vi_c) > 25_000:
        pick = np.linspace(0, len(vi_c) - 1, 4096, dtype=np.int64)
        vi_s, ui_s = vi_c[pick], ui_c[pick]
        exp_s = _pixels_explained_by_robot(
            vi_s, ui_s, v_prev, prev_exp.robot_capsules, rsm_dilated=rsm_prev, rcap_pad_m=rcap_pad
        ) | _pixels_explained_by_robot(
            vi_s, ui_s, v_now, now_robot_capsules, rsm_dilated=rsm_now, rcap_pad_m=rcap_pad
        )
        if int(np.count_nonzero(~exp_s)) >= 48:
            return False, "scene_change_detected"

    exp_prev = _pixels_explained_by_robot(
        vi_c, ui_c, v_prev, prev_exp.robot_capsules, rsm_dilated=rsm_prev, rcap_pad_m=rcap_pad
    )
    exp_now = _pixels_explained_by_robot(
        vi_c, ui_c, v_now, now_robot_capsules, rsm_dilated=rsm_now, rcap_pad_m=rcap_pad
    )
    unexp = ~(exp_prev | exp_now)
    if not np.any(unexp):
        return True, None

    n_closer = int(np.count_nonzero(unexp & closer[vi_c, ui_c]))
    n_farther = int(np.count_nonzero(unexp & farther[vi_c, ui_c]))
    n_app = int(np.count_nonzero(unexp & appeared[vi_c, ui_c]))
    n_dis = int(np.count_nonzero(unexp & disappeared[vi_c, ui_c]))
    if (
        n_closer >= thr_closer
        or (n_closer + n_farther) >= thr_both
        or n_app >= thr_app
        or n_dis >= thr_dis
    ):
        return False, "scene_change_detected"
    return True, None


def update_registered_free_history(
    prev_exp: RegisteredFreeExposure | None,
    new_view: CalibratedViewAdapter,
    new_robot_caps: tuple[Capsule3D, ...],
    new_cal_sig: bytes,
    new_content_sig: bytes,
    existing_history: Sequence[RegisteredFreeExposure],
    *,
    voxel_size_m: float,
    max_history_age_ns: int = DEFAULT_MAX_HISTORY_AGE_NS,
    max_continuity_gap_ns: int = DEFAULT_MAX_CONTINUITY_GAP_NS,
    max_entries: int = DEFAULT_MAX_HISTORY_ENTRIES,
) -> tuple[tuple[RegisteredFreeExposure, ...], str | None, bool]:
    """Validate transition ``prev_exp -> new_view`` and return ``(new_history, invalidation_reason, purge_all)``."""
    if str(new_view.pose_source) != "calibrated_known":
        return (), "uncalibrated_pose_source", False
    if not new_view.observation_id or not new_view.sensor_clock_id or new_view.observation_ns is None:
        return (), "missing_exposure_provenance", False
    if prev_exp is None:
        return (), None, False

    v_prev = prev_exp.view
    if str(v_prev.pose_source) != "calibrated_known":
        return (), "uncalibrated_pose_source", False
    if prev_exp.cal_sig != new_cal_sig:
        return (), "calibration_drift", False
    if not v_prev.observation_id or not v_prev.sensor_clock_id or v_prev.observation_ns is None:
        return (), "missing_exposure_provenance", False
    if v_prev.sensor_clock_id != new_view.sensor_clock_id:
        return (), "sensor_clock_changed", False

    now_ns = int(new_view.observation_ns)
    prev_ns = int(v_prev.observation_ns)
    dt_ns = now_ns - prev_ns
    if dt_ns <= 0:
        return (), "non_monotonic_timestamp", False
    if dt_ns > int(max_continuity_gap_ns):
        return (), "continuity_gap_exceeded", False
    if v_prev.observation_id == new_view.observation_id or prev_exp.content_sig == new_content_sig:
        return (), "duplicate_capture", False

    ok_static, static_reason = verify_static_non_robot_scene_unchanged(
        prev_exp,
        new_view,
        new_robot_caps,
        voxel_size_m=voxel_size_m,
    )
    if not ok_static:
        return (), (static_reason or "scene_change_detected"), True

    kept: list[RegisteredFreeExposure] = [prev_exp]
    seen_obs = {str(new_view.observation_id), str(v_prev.observation_id)}
    for entry in existing_history:
        hv = entry.view
        if str(hv.pose_source) != "calibrated_known":
            continue
        if entry.cal_sig != new_cal_sig:
            continue
        if hv.sensor_clock_id != new_view.sensor_clock_id:
            continue
        if not hv.observation_id or hv.observation_id in seen_obs or hv.observation_ns is None:
            continue
        age_ns = now_ns - int(hv.observation_ns)
        if age_ns <= 0 or age_ns > int(max_history_age_ns):
            continue
        seen_obs.add(str(hv.observation_id))
        kept.append(entry)
        if len(kept) >= max(1, int(max_entries)):
            break
    return tuple(kept), None, False


def classify_probes_free_from_registered_history(
    probes_w: np.ndarray,
    active_views: Sequence[CalibratedViewAdapter],
    free_history_by_cam: Mapping[str, tuple[CalibratedViewAdapter, ...]] | None,
    active_robot_caps: Sequence[Capsule3D],
    *,
    ray_free_margin_m: float,
    voxel_size_m: float,
    max_history_age_ns: int = DEFAULT_MAX_HISTORY_AGE_NS,
    max_view_mask_fraction: float = 0.85,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Certify probes currently in ``robot_self_occlusion`` using strictly verified prior exposures.

    Never relaxes ``ray_free_margin_m`` and NEVER certifies probes occluded by external
    obstacles, out-of-FOV, or suffering sensor depth dropout.
    """
    pts = np.asarray(probes_w, dtype=np.float64).reshape(-1, 3)
    n = int(len(pts))
    if n == 0 or not active_views or not free_history_by_cam:
        return np.zeros((n,), dtype=bool), ()

    norm_rcaps = tuple(active_robot_caps) if active_robot_caps else ()
    rcap_pad = robot_capsule_pad_m(voxel_size_m)
    cleared = np.zeros((n,), dtype=bool)
    used_obs_ids: set[str] = set()

    for view in active_views:
        rem_idx = np.flatnonzero(~cleared)
        if len(rem_idx) == 0:
            break
        hist_raw = free_history_by_cam.get(view.camera_id)
        if not hist_raw:
            continue
        if (
            str(view.pose_source) != "calibrated_known"
            or not view.observation_id
            or not view.sensor_clock_id
            or view.observation_ns is None
        ):
            continue

        rsm_u = _union_robot_surface_masks(view, dilate_px=0)
        if rsm_u is None and not norm_rcaps:
            continue

        now_ns = int(view.observation_ns)
        now_cal = _view_calibration_sig(view)
        valid_hist: list[CalibratedViewAdapter] = []
        for hv in hist_raw:
            if (
                str(hv.pose_source) != "calibrated_known"
                or not hv.observation_id
                or hv.observation_id == view.observation_id
                or hv.sensor_clock_id != view.sensor_clock_id
                or hv.observation_ns is None
            ):
                continue
            age_ns = now_ns - int(hv.observation_ns)
            if age_ns <= 0 or age_ns > int(max_history_age_ns):
                continue
            if _view_calibration_sig(hv) != now_cal:
                continue
            valid_hist.append(hv)
        if not valid_hist:
            continue

        pts_rem = pts[rem_idx]
        u, v, z_exp = view.project_world_points(pts_rem)
        h, w = int(view.height), int(view.width)
        in_fov = (
            (z_exp >= float(view.min_depth_m))
            & (z_exp <= float(view.max_depth_m))
            & (u >= 0.0)
            & (u < float(w))
            & (v >= 0.0)
            & (v < float(h))
        )
        if not np.any(in_fov):
            continue

        fov_idx = rem_idx[in_fov]
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        z_e = z_exp[in_fov]
        val_eff, z_sampled = view.effective_valid_at(vi, ui)
        fg_depth_occ = val_eff & (z_sampled <= (z_e + float(ray_free_margin_m)))
        em = view.exclude_mask
        if em is not None and float(np.mean(em)) < float(max_view_mask_fraction):
            excl_s = np.asarray(em[vi, ui], dtype=np.bool_)
        else:
            excl_s = np.zeros((len(ui),), dtype=bool)

        fg_any = fg_depth_occ | excl_s
        if not np.any(fg_any):
            continue

        self_occ_v = np.zeros((len(ui),), dtype=bool)
        if rsm_u is not None:
            self_occ_v |= rsm_u[vi, ui] & fg_any

        K = np.asarray(view.intrinsics_3x3, dtype=np.float64)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        if norm_rcaps and abs(fx) > 1e-9 and abs(fy) > 1e-9:
            cx, cy = float(K[0, 2]), float(K[1, 2])
            T_wc = np.asarray(view.world_from_camera_4x4, dtype=np.float64)
            R_wc = T_wc[:3, :3]
            t_wc = T_wc[:3, 3]

            unmasked_fg = fg_depth_occ & (~self_occ_v)
            if np.any(unmasked_fg):
                idx_d = np.flatnonzero(unmasked_fg)
                z_d = z_sampled[idx_d].astype(np.float64)
                x_c = (ui[idx_d].astype(np.float64) - cx) * z_d / fx
                y_c = (vi[idx_d].astype(np.float64) - cy) * z_d / fy
                q_obs = np.column_stack([x_c, y_c, z_d]) @ R_wc.T + t_wc[None, :]
                hit_r = mask_points_in_world_capsules(q_obs, norm_rcaps, pad_m=rcap_pad)
                if np.any(hit_r):
                    self_occ_v[idx_d[hit_r]] = True

            masked_fg = excl_s & (~self_occ_v)
            if np.any(masked_fg):
                idx_e = np.flatnonzero(masked_fg)
                z_raw = np.asarray(view.depth_m[vi[idx_e], ui[idx_e]], dtype=np.float64)
                val_raw = np.isfinite(z_raw) & (z_raw >= float(view.min_depth_m)) & (z_raw <= float(view.max_depth_m))
                if view.valid_mask is not None:
                    val_raw &= np.asarray(view.valid_mask[vi[idx_e], ui[idx_e]], dtype=np.bool_)
                front_raw = val_raw & (z_raw <= (z_e[idx_e] + float(ray_free_margin_m)))
                if np.any(front_raw):
                    loc_f = np.flatnonzero(front_raw)
                    idx_f = idx_e[loc_f]
                    z_f = z_raw[loc_f]
                    x_cf = (ui[idx_f].astype(np.float64) - cx) * z_f / fx
                    y_cf = (vi[idx_f].astype(np.float64) - cy) * z_f / fy
                    q_raw = np.column_stack([x_cf, y_cf, z_f]) @ R_wc.T + t_wc[None, :]
                    hit_rf = mask_points_in_world_capsules(q_raw, norm_rcaps, pad_m=rcap_pad)
                    if np.any(hit_rf):
                        self_occ_v[idx_f[hit_rf]] = True
                rem_e = ~front_raw
                if np.any(rem_e):
                    idx_rem_e = idx_e[rem_e]
                    hit_ray = _rays_intersect_world_capsules(
                        t_wc,
                        pts[fov_idx[idx_rem_e]],
                        norm_rcaps,
                        pad_m=rcap_pad,
                        ray_margin_m=float(ray_free_margin_m),
                    )
                    if np.any(hit_ray):
                        self_occ_v[idx_rem_e[hit_ray]] = True

        if not np.any(self_occ_v):
            continue

        cand_global = fov_idx[self_occ_v]
        cand_cleared = np.zeros((len(cand_global),), dtype=bool)
        for hv in valid_hist:
            sub_rem = np.flatnonzero(~cand_cleared)
            if len(sub_rem) == 0:
                break
            h_free = _classify_probes_observed_free(
                pts[cand_global[sub_rem]],
                (hv,),
                ray_free_margin_m=float(ray_free_margin_m),
            )
            if np.any(h_free):
                cand_cleared[sub_rem[h_free]] = True
                used_obs_ids.add(str(hv.observation_id))
        if np.any(cand_cleared):
            cleared[cand_global[cand_cleared]] = True

    return cleared, tuple(sorted(used_obs_ids))
