"""Standing-shaft 3D parallax correction, RGB-only tabletop projection, and cavity deduplication."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage

from evidencescene.volumetric.geometry_ops import (
    _backproject_view_points,
    _backproject_view_points_with_rc,
    _is_anonymous_entity_id,
    _xy_pca_extents,
    fit_oriented_box_3d,
)
from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    EntityMaskHint2D,
    ObjectState3D,
    OrientedBox3D,
    _fast_lab_signature,
    _fast_quantiles_1d,
    _lab_similarity,
)


def estimate_standing_shaft_3d(
    pts_w: np.ndarray,
    *,
    support_plane_z_m: float,
    camera_positions_w: Sequence[Sequence[float]] = (),
    is_concave_container: bool = False,
    obb: OrientedBox3D | None = None,
    height: HeightDistribution3D | None = None,
) -> dict[str, Any]:
    """Estimate support-plane ``base_contact_xy_m`` and 3D ``standing_axis_xyz`` for standing objects.

    Compensates single-side oblique camera front-shell parallax (using transverse shaft width clamped by
    observed top-face radial thickness so thin cartons never overshoot) and fits a multi-slice 3D shaft
    centerline so grasps evaluated at arbitrary ``pinch_z_m`` stay centered on vertical or leaning tall
    standing objects (bottles, cans, standing utensils, cylinders).
    """
    pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
    n_pts = len(pts)
    if n_pts == 0:
        return {
            "base_contact_xy_m": None,
            "standing_axis_xyz": (0.0, 0.0, 1.0),
            "parallax_corrected": False,
            "slope_xy_per_z": (0.0, 0.0),
            "is_tall_standing": False,
        }

    sup_z = float(support_plane_z_m)

    # Zero-overhead O(1) fast path using precomputed OBB/height when available
    if n_pts < 16 or is_concave_container:
        if obb is not None:
            cx0, cy0 = float(obb.center_xyz_m[0]), float(obb.center_xyz_m[1])
        else:
            cx0, cy0 = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        return {
            "base_contact_xy_m": (round(cx0, 5), round(cy0, 5)),
            "standing_axis_xyz": (0.0, 0.0, 1.0),
            "parallax_corrected": False,
            "slope_xy_per_z": (0.0, 0.0),
            "is_tall_standing": False,
        }

    if height is not None and obb is not None:
        z_p05 = float(height.z_p10_m)
        z_p95 = float(height.z_max_m)
        height_m = max(0.0, z_p95 - sup_z)
        e_min = float(min(obb.extents_xyz_m[0], obb.extents_xyz_m[1]))
        e_maj = float(max(obb.extents_xyz_m[0], obb.extents_xyz_m[1]))
        is_tall = (height_m >= 0.075) and (e_maj <= 0.28) and (height_m / max(e_min, 0.015) >= 1.15)
        if not is_tall:
            return {
                "base_contact_xy_m": (round(float(obb.center_xyz_m[0]), 5), round(float(obb.center_xyz_m[1]), 5)),
                "standing_axis_xyz": (0.0, 0.0, 1.0),
                "parallax_corrected": False,
                "slope_xy_per_z": (0.0, 0.0),
                "is_tall_standing": False,
            }
        raw_med_x = float(obb.center_xyz_m[0])
        raw_med_y = float(obb.center_xyz_m[1])
        xy = pts[:, :2]
        z = pts[:, 2]
    else:
        xy = pts[:, :2]
        z = pts[:, 2]
        z_p05, z_p95 = _fast_quantiles_1d(z, (0.05, 0.95))
        height_m = max(0.0, z_p95 - sup_z)
        e_min, e_maj = _xy_pca_extents(xy, pad_m=0.004)
        is_tall = (height_m >= 0.075) and (e_maj <= 0.28) and (height_m / max(e_min, 0.015) >= 1.15)
        if not is_tall:
            low_sel = z <= (z_p05 + max(0.020, 0.50 * max(0.0, z_p95 - z_p05)))
            if int(np.sum(low_sel)) >= 4:
                x_lo, x_hi = _fast_quantiles_1d(xy[low_sel, 0], (0.04, 0.96))
                y_lo, y_hi = _fast_quantiles_1d(xy[low_sel, 1], (0.04, 0.96))
                bx_s, by_s = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
            else:
                bx_s, by_s = float(np.mean(xy[:, 0])), float(np.mean(xy[:, 1]))
            return {
                "base_contact_xy_m": (round(bx_s, 5), round(by_s, 5)),
                "standing_axis_xyz": (0.0, 0.0, 1.0),
                "parallax_corrected": False,
                "slope_xy_per_z": (0.0, 0.0),
                "is_tall_standing": False,
            }
        raw_med_x = float(np.mean(xy[:, 0]))
        raw_med_y = float(np.mean(xy[:, 1]))

    # Determine whether observing cameras are single-side oblique vs multi-view surround
    obj_xy = np.array([raw_med_x, raw_med_y], dtype=np.float64)
    cam_dirs_xy: list[np.ndarray] = []
    cam_elev_sins: list[float] = []
    for cp in camera_positions_w or ():
        c_arr = np.asarray(cp, dtype=np.float64).reshape(-1)
        if len(c_arr) < 2 or not np.isfinite(c_arr[:2]).all():
            continue
        dv = c_arr[:2] - obj_xy
        dn = float(np.linalg.norm(dv))
        if dn >= 0.06:
            cam_dirs_xy.append(dv / dn)
        if len(c_arr) >= 3 and np.isfinite(c_arr[2]):
            dz_c = float(c_arr[2] - z_p95)
            d3 = math.hypot(dn, dz_c)
            if d3 > 1e-4:
                cam_elev_sins.append(dz_c / d3)

    max_cam_elev_sin = max(cam_elev_sins) if cam_elev_sins else 0.0
    single_side_oblique = False
    u_cam = np.array([0.0, -1.0], dtype=np.float64)
    v_perp = np.array([1.0, 0.0], dtype=np.float64)
    if cam_dirs_xy:
        u_sum = np.sum(cam_dirs_xy, axis=0)
        un = float(np.linalg.norm(u_sum))
        if un > 1e-6:
            u_mean = u_sum / un
            min_cos = min(float(np.dot(u_i, u_mean)) for u_i in cam_dirs_xy)
            if min_cos > 0.35:
                single_side_oblique = True
                u_cam = u_mean
                v_perp = np.array([-u_cam[1], u_cam[0]], dtype=np.float64)

    # Fast path for multi-view surround strictly vertical objects (no single-side bias, < 7 deg tilt)
    if not single_side_oblique and obb is not None and float(obb.up_alignment_cos) >= 0.992:
        return {
            "base_contact_xy_m": (round(raw_med_x, 5), round(raw_med_y, 5)),
            "standing_axis_xyz": (0.0, 0.0, 1.0),
            "parallax_corrected": False,
            "slope_xy_per_z": (0.0, 0.0),
            "is_tall_standing": True,
        }

    # Measure flat top-face radial thickness (prevents overshooting thin cartons when top is directly visible)
    top_flat_mask = z >= (z_p95 - 0.008)
    top_band_d = min(0.016, max(0.008, 0.16 * height_m))
    top_flat_cnt = int(np.sum(top_flat_mask))
    top_mask = top_flat_mask if top_flat_cnt >= 8 else (z >= (z_p95 - top_band_d))
    w_rad_top = 0.0
    w_perp_top = 0.0
    top_mx = raw_med_x
    top_my = raw_med_y
    top_cnt = int(np.sum(top_mask))
    if top_cnt >= 6:
        txy = xy[top_mask]
        tx_lo, tx_hi = _fast_quantiles_1d(txy[:, 0], (0.04, 0.96))
        ty_lo, ty_hi = _fast_quantiles_1d(txy[:, 1], (0.04, 0.96))
        top_mx = 0.5 * (tx_lo + tx_hi)
        top_my = 0.5 * (ty_lo + ty_hi)
        if single_side_oblique:
            st_lo, st_hi = _fast_quantiles_1d(txy @ u_cam, (0.04, 0.96))
            pt_lo, pt_hi = _fast_quantiles_1d(txy @ v_perp, (0.04, 0.96))
            w_rad_top = st_hi - st_lo
            w_perp_top = pt_hi - pt_lo

    elevated_top_visible = bool(
        single_side_oblique
        and max_cam_elev_sin >= 0.22
        and top_flat_cnt >= 8
        and w_rad_top >= 0.016
    )

    def _slice_center_xy(s_xy: np.ndarray, *, is_top_slice: bool = False) -> tuple[float, float, float]:
        """Return ``(cx, cy, radial_shift_m)`` with single-side front-shell half-thickness compensation."""
        if not single_side_oblique:
            x_lo, x_hi = _fast_quantiles_1d(s_xy[:, 0], (0.04, 0.96))
            y_lo, y_hi = _fast_quantiles_1d(s_xy[:, 1], (0.04, 0.96))
            return 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi), 0.0
        s_back, s_front = _fast_quantiles_1d(s_xy @ u_cam, (0.04, 0.96))
        p_lo, p_hi = _fast_quantiles_1d(s_xy @ v_perp, (0.04, 0.96))
        w_rad = max(0.0, s_front - s_back)
        w_perp = max(0.008, p_hi - p_lo)
        p_mid = 0.5 * (p_lo + p_hi)
        s_mid_raw = 0.5 * (s_front + s_back)

        # Estimate true front-to-back radial thickness `d_est` for this slice
        flat_top_spans_slice = bool(
            elevated_top_visible and (w_perp <= 1.25 * max(w_perp_top, 0.012))
        )
        if is_top_slice:
            if flat_top_spans_slice:
                # Directly observed flat horizontal top face (exact radial depth for cartons & cylinders)
                d_est = min(w_perp, max(w_rad_top, 0.012))
            elif w_rad < 0.55 * w_perp and w_perp <= 0.11:
                # Grazing/tilted top cap where back lip is self-occluded
                d_est = min(w_perp, 0.095)
            else:
                d_est = w_rad
        elif flat_top_spans_slice:
            # Straight carton or cylinder whose horizontal top face directly reveals true front-to-back depth
            d_est = min(w_perp, max(w_rad_top, 0.012))
        elif elevated_top_visible and w_perp > 1.25 * max(w_perp_top, 0.015):
            # Tapered bottle body wider than neck/cap -> symmetric circular cross-section
            d_est = min(w_perp, 0.11)
        else:
            d_est = min(w_perp, 0.095)

        if w_rad < 0.85 * d_est:
            s_ctr = s_front - 0.5 * d_est
            shift_m = abs(s_ctr - s_mid_raw)
        else:
            s_ctr = s_mid_raw
            shift_m = 0.0
        pt_ctr = s_ctr * u_cam + p_mid * v_perp
        return float(pt_ctr[0]), float(pt_ctr[1]), float(shift_m)

    # Partition visible shaft into horizontal Z-slices and fit 3D centerline
    z_slice_lo = max(sup_z + 0.008, z_p05)
    z_slice_hi = z_p95
    z_obs_span = max(0.0, z_slice_hi - z_slice_lo)
    slices: list[tuple[float, float, float, float]] = []  # (z_k, cx_k, cy_k, weight)
    max_radial_shift = 0.0

    if z_obs_span >= 0.030:
        n_bins = 5 if z_obs_span >= 0.090 else 3
        edges = np.linspace(z_slice_lo, z_slice_hi + 1e-6, n_bins + 1)
        for bi in range(n_bins):
            sel = (z >= edges[bi]) & (z < edges[bi + 1])
            cnt = int(np.sum(sel))
            if cnt < 6:
                continue
            is_top_bin = bi == (n_bins - 1)
            cx_k, cy_k, sh_k = _slice_center_xy(xy[sel], is_top_slice=is_top_bin)
            max_radial_shift = max(max_radial_shift, sh_k)
            z_k = float(_fast_quantiles_1d(z[sel], (0.5,))[0])
            # Slightly upweight lowest visible shaft slice (closest to true support contact) & full top disk
            w_k = float(math.sqrt(cnt)) * (1.25 if bi == 0 else (1.15 if is_top_bin else 1.0))
            slices.append((z_k, cx_k, cy_k, w_k))

    if len(slices) >= 2 and (slices[-1][0] - slices[0][0]) >= 0.028:
        zs_arr = np.array([s[0] - sup_z for s in slices], dtype=np.float64)
        xs_arr = np.array([s[1] for s in slices], dtype=np.float64)
        ys_arr = np.array([s[2] for s in slices], dtype=np.float64)
        ws_arr = np.array([s[3] for s in slices], dtype=np.float64)
        w_sum = float(np.sum(ws_arr))
        z_bar = float(np.sum(ws_arr * zs_arr) / w_sum)
        x_bar = float(np.sum(ws_arr * xs_arr) / w_sum)
        y_bar = float(np.sum(ws_arr * ys_arr) / w_sum)
        dz_c = zs_arr - z_bar
        denom = float(np.sum(ws_arr * dz_c * dz_c))
        if denom > 1e-6:
            mx = float(np.sum(ws_arr * dz_c * (xs_arr - x_bar)) / denom)
            my = float(np.sum(ws_arr * dz_c * (ys_arr - y_bar)) / denom)
        else:
            mx, my = 0.0, 0.0
        tilt_slope = math.hypot(mx, my)
        if tilt_slope < 0.08:
            # Near-vertical standing shaft (< ~4.5 deg): snap cleanly vertical to prevent extrapolation noise
            mx, my = 0.0, 0.0
            bx, by = x_bar, y_bar
        else:
            if tilt_slope > 0.75:
                scale = 0.75 / tilt_slope
                mx *= scale
                my *= scale
            bx = x_bar - mx * z_bar
            by = y_bar - my * z_bar
    else:
        cx_0, cy_0, sh_0 = _slice_center_xy(xy, is_top_slice=True)
        max_radial_shift = max(max_radial_shift, sh_0)
        bx, by = cx_0, cy_0
        mx, my = 0.0, 0.0

    ax_norm = math.sqrt(mx * mx + my * my + 1.0)
    axis_xyz = (
        round(mx / ax_norm, 6),
        round(my / ax_norm, 6),
        round(1.0 / ax_norm, 6),
    )
    base_vs_raw = math.hypot(bx - raw_med_x, by - raw_med_y)
    base_vs_top = math.hypot(bx - top_mx, by - top_my)
    parallax_corrected = bool(
        (max_radial_shift >= 0.004)
        or (base_vs_top >= 0.006)
        or (single_side_oblique and base_vs_raw >= 0.004)
    )
    return {
        "base_contact_xy_m": (round(bx, 5), round(by, 5)),
        "standing_axis_xyz": axis_xyz,
        "parallax_corrected": parallax_corrected,
        "slope_xy_per_z": (float(mx), float(my)),
        "is_tall_standing": True,
    }



def project_rgb_mask_to_plane(
    intrinsics_3x3: np.ndarray,
    world_from_camera_4x4: np.ndarray,
    plane_z_m: float,
    *,
    mask_bool_hw: np.ndarray | None = None,
    bbox_xyxy: Sequence[float] | None = None,
    pixel_uv: Sequence[float] | None = None,
    rgb_u8: np.ndarray | None = None,
    min_downward_cos: float = 0.20,
    max_range_m: float = 8.0,
) -> dict[str, Any]:
    """Intersect calibrated camera rays for a 2D mask/bbox/pixel with horizontal plane ``z = plane_z_m``.

    Strictly zero-depth-fabrication primitive for RGB-only calibrated overhead/wrist cameras:
    computes exact XY footprint and centroid on the known plane and labels provenance explicitly as
    ``depth_source="calibrated_rgb_ray_plane"`` with ``fabricated_depth=False``. Fails closed when
    rays are parallel to or pointing away from the plane.
    """
    K = np.asarray(intrinsics_3x3, dtype=np.float64).reshape(3, 3)
    T = np.asarray(world_from_camera_4x4, dtype=np.float64).reshape(4, 4)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if not (math.isfinite(fx) and math.isfinite(fy) and abs(fx) > 1e-6 and abs(fy) > 1e-6):
        return {
            "valid": False,
            "reason": "invalid_camera_intrinsics",
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
        }
    pz = float(plane_z_m)
    if not math.isfinite(pz):
        return {
            "valid": False,
            "reason": "non_finite_plane_z",
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
        }

    rgb_samples: np.ndarray | None = None
    if mask_bool_hw is not None:
        m_arr = np.asarray(mask_bool_hw, dtype=bool)
        if m_arr.ndim != 2:
            return {
                "valid": False,
                "reason": "mask_must_be_2d",
                "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False,
            }
        vs_i, us_i = np.nonzero(m_arr)
        if len(us_i) == 0:
            return {
                "valid": False,
                "reason": "empty_mask",
                "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False,
            }
        if len(us_i) > 4096:
            step = max(1, len(us_i) // 4096)
            us_i = us_i[::step]
            vs_i = vs_i[::step]
        us = us_i.astype(np.float64)
        vs = vs_i.astype(np.float64)
        if rgb_u8 is not None:
            rgb_arr = np.asarray(rgb_u8, dtype=np.uint8)
            if rgb_arr.ndim == 3 and rgb_arr.shape[:2] == m_arr.shape:
                rgb_samples = rgb_arr[vs_i, us_i]
    elif pixel_uv is not None and len(pixel_uv) >= 2:
        pu, pv = float(pixel_uv[0]), float(pixel_uv[1])
        if not (math.isfinite(pu) and math.isfinite(pv)):
            return {
                "valid": False,
                "reason": "non_finite_pixel_uv",
                "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False,
            }
        us = np.array([pu], dtype=np.float64)
        vs = np.array([pv], dtype=np.float64)
        if rgb_u8 is not None:
            rgb_arr = np.asarray(rgb_u8, dtype=np.uint8)
            if rgb_arr.ndim == 3 and rgb_arr.shape[0] > 0 and rgb_arr.shape[1] > 0:
                vi = int(np.clip(round(vs[0]), 0, rgb_arr.shape[0] - 1))
                ui = int(np.clip(round(us[0]), 0, rgb_arr.shape[1] - 1))
                rgb_samples = rgb_arr[vi : vi + 1, ui : ui + 1].reshape(-1, 3)
    elif bbox_xyxy is not None and len(bbox_xyxy) == 4:
        x0, y0, x1, y1 = (float(v) for v in bbox_xyxy)
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)) or x1 <= x0 or y1 <= y0:
            return {
                "valid": False,
                "reason": "degenerate_bbox",
                "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False,
            }
        nx_b = max(4, min(32, int(round(x1 - x0)) + 1))
        ny_b = max(4, min(32, int(round(y1 - y0)) + 1))
        ug, vg = np.meshgrid(np.linspace(x0, x1, nx_b), np.linspace(y0, y1, ny_b))
        us = ug.ravel()
        vs = vg.ravel()
        if rgb_u8 is not None:
            rgb_arr = np.asarray(rgb_u8, dtype=np.uint8)
            if rgb_arr.ndim == 3 and rgb_arr.shape[0] > 0 and rgb_arr.shape[1] > 0:
                ui_b = np.clip(np.round(us).astype(int), 0, rgb_arr.shape[1] - 1)
                vi_b = np.clip(np.round(vs).astype(int), 0, rgb_arr.shape[0] - 1)
                rgb_samples = rgb_arr[vi_b, ui_b]
    else:
        return {
            "valid": False,
            "reason": "no_mask_bbox_or_pixel_input",
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
        }

    R_wc = T[:3, :3]
    o_w = T[:3, 3]
    d_c = np.column_stack([(us - cx) / fx, (vs - cy) / fy, np.ones(len(us), dtype=np.float64)])
    d_w = d_c @ R_wc.T
    d_norm = np.linalg.norm(d_w, axis=1)
    dz = d_w[:, 2]
    delta_z = pz - float(o_w[2])
    safe_dz = np.where(np.abs(dz) > 1e-8, dz, 1.0)
    t_vals = np.where(np.abs(dz) > 1e-8, delta_z / safe_dz, -1.0)
    cos_inc = np.abs(dz) / np.maximum(d_norm, 1e-9)
    valid = (np.abs(dz) > 1e-8) & (t_vals >= 0.02) & (t_vals <= float(max_range_m)) & (cos_inc >= float(min_downward_cos))
    n_val = int(np.sum(valid))
    if n_val == 0 or (len(us) > 1 and n_val < int(math.ceil(0.5 * len(us)))):
        return {
            "valid": False,
            "reason": "ray_plane_grazing_or_behind_camera",
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
            "assumed_plane_z_m": round(pz, 5),
        }

    pts_w = o_w[None, :] + t_vals[valid, None] * d_w[valid]
    if n_val >= 12:
        qx_lo, qx_hi = _fast_quantiles_1d(pts_w[:, 0], (0.02, 0.98))
        qy_lo, qy_hi = _fast_quantiles_1d(pts_w[:, 1], (0.02, 0.98))
        cx_w = 0.5 * (qx_lo + qx_hi)
        cy_w = 0.5 * (qy_lo + qy_hi)
        dx_w = max(0.012, qx_hi - qx_lo)
        dy_w = max(0.012, qy_hi - qy_lo)
    else:
        qx_lo, qx_hi = float(pts_w[:, 0].min()), float(pts_w[:, 0].max())
        qy_lo, qy_hi = float(pts_w[:, 1].min()), float(pts_w[:, 1].max())
        cx_w = float(np.mean(pts_w[:, 0]))
        cy_w = float(np.mean(pts_w[:, 1]))
        dx_w = max(0.016, qx_hi - qx_lo)
        dy_w = max(0.016, qy_hi - qy_lo)

    yaw_rad = 0.0
    if n_val >= 4:
        centered = pts_w[:, :2] - np.array([cx_w, cy_w], dtype=np.float64)
        cov = np.cov(centered.T)
        if np.isfinite(cov).all():
            _, evecs = np.linalg.eigh(cov)
            maj = evecs[:, 1]
            yaw_rad = float(math.atan2(float(maj[1]), float(maj[0])))

    if rgb_samples is not None and len(rgb_samples) > 0:
        valid_rgb = rgb_samples[valid] if len(rgb_samples) == len(valid) else rgb_samples
        mean_lab, lab_hist = _fast_lab_signature(valid_rgb)
    else:
        mean_lab = (128.0, 128.0, 128.0)
        lab_hist = tuple(0.0 for _ in range(24))

    return {
        "valid": True,
        "center_xyz_m": (round(cx_w, 5), round(cy_w, 5), round(pz, 5)),
        "center_xy_m": (round(cx_w, 5), round(cy_w, 5)),
        "extents_xy_m": (round(dx_w, 5), round(dy_w, 5)),
        "yaw_rad": round(yaw_rad, 6),
        "bounds_xy_m": (round(qx_lo, 5), round(qx_hi, 5), round(qy_lo, 5), round(qy_hi, 5)),
        "assumed_plane_z_m": round(pz, 5),
        "pixel_count": int(n_val),
        "mean_lab": mean_lab,
        "lab_hist": lab_hist,
        "depth_source": "calibrated_rgb_ray_plane",
        "fabricated_depth": False,
        "reason": "calibrated_rgb_ray_plane_projected",
    }



def deduplicate_cavity_entities_3d(
    entities: Mapping[str, ObjectState3D],
    *,
    dedup_radius_m: float = 0.045,
    max_z_gap_m: float = 0.14,
) -> tuple[dict[str, ObjectState3D], list[dict[str, Any]]]:
    """Label-agnostic cross-camera 3D spatial deduplication inside a registered receptacle cavity.

    Merges duplicate detections/entities within ``dedup_radius_m`` (default 4.5 cm) regardless of
    label or source camera, strictly preserving full RGB-D 3D height/Z over RGB-only ray-plane
    projections (zero depth fabrication) while fusing camera provenance and refined overhead XY.
    """
    from dataclasses import replace as _dc_replace

    if len(entities) <= 1:
        return dict(entities), []

    rad = max(0.0, float(dedup_radius_m))
    z_gap = max(0.02, float(max_z_gap_m))

    def _is_rgb_plane(st: ObjectState3D) -> bool:
        return str(st.metrics.get("depth_source", "")) == "calibrated_rgb_ray_plane" or (
            "calibrated_rgb_ray_plane" in st.provenance_sources and int(st.voxel_count) == 0
        )

    def _priority(item: tuple[str, ObjectState3D]) -> tuple[int, int, int, int, str]:
        eid, st = item
        has_real_3d = 0 if not _is_rgb_plane(st) else 1
        vis_rank = 0 if st.visibility == "verified" else 1
        named_rank = 0 if not _is_anonymous_entity_id(eid) else 1
        ev_score = -(int(st.voxel_count) * 10 + int(st.metrics.get("point_count", 0)) + int(st.metrics.get("ray_plane_pixel_count", 0)))
        return (has_real_3d, vis_rank, named_rank, ev_score, str(eid))

    ordered = sorted(entities.items(), key=_priority)
    kept: list[tuple[str, ObjectState3D]] = []
    merges: list[dict[str, Any]] = []

    for eid, st in ordered:
        c_b = st.obb.center_xyz_m
        b_rgb = _is_rgb_plane(st)
        matched_idx: int | None = None
        best_d = rad + 1e-9
        for idx_k, (kid, kst) in enumerate(kept):
            c_a = kst.obb.center_xyz_m
            d_xy = math.hypot(float(c_a[0]) - float(c_b[0]), float(c_a[1]) - float(c_b[1]))
            if d_xy > rad:
                continue
            a_rgb = _is_rgb_plane(kst)
            if not (a_rgb or b_rgb):
                # Two full 3D RGB-D clusters that share an observing camera are already disjoint 3D point clouds
                # (e.g., touching 4 cm cubes unmerged by crowded-pile segmentation) — only deduplicate across
                # disjoint camera sets or when at least one detection is a calibrated RGB ray-plane projection!
                a_cams = set(kst.observing_camera_ids)
                b_cams = set(st.observing_camera_ids)
                if a_cams and b_cams and (a_cams & b_cams):
                    continue
                if abs(float(c_a[2]) - float(c_b[2])) > z_gap:
                    continue
            if d_xy < best_d:
                best_d = d_xy
                matched_idx = idx_k

        if matched_idx is None:
            kept.append((str(eid), st))
            continue

        kid, kst = kept[matched_idx]
        a_rgb = _is_rgb_plane(kst)
        merged_cams = tuple(dict.fromkeys((*kst.observing_camera_ids, *st.observing_camera_ids)))
        merged_prov = tuple(dict.fromkeys((*kst.provenance_sources, *st.provenance_sources, "cavity_deduplicated")))
        merged_cont = tuple(sorted(set((*kst.contained_in, *st.contained_in))))
        prev_dedup = list(kst.metrics.get("deduplicated_entity_ids", []))
        if str(eid) not in prev_dedup and str(eid) != str(kid):
            prev_dedup.append(str(eid))
        new_metrics = {
            **dict(kst.metrics),
            "deduplicated_entity_ids": prev_dedup,
            "deduplicated_count": len(prev_dedup),
        }
        new_obb = kst.obb
        if a_rgb and b_rgb:
            # Weighted XY average of two calibrated RGB ray-plane detections
            wa = float(max(1, int(kst.metrics.get("ray_plane_pixel_count", 1))))
            wb = float(max(1, int(st.metrics.get("ray_plane_pixel_count", 1))))
            mx = (wa * kst.obb.center_xyz_m[0] + wb * st.obb.center_xyz_m[0]) / (wa + wb)
            my = (wa * kst.obb.center_xyz_m[1] + wb * st.obb.center_xyz_m[1]) / (wa + wb)
            new_obb = OrientedBox3D(
                center_xyz_m=(round(mx, 5), round(my, 5), kst.obb.center_xyz_m[2]),
                extents_xyz_m=kst.obb.extents_xyz_m,
                rotation_3x3=kst.obb.rotation_3x3,
                principal_axis_xyz=kst.obb.principal_axis_xyz,
                up_alignment_cos=kst.obb.up_alignment_cos,
            )
            new_metrics["ray_plane_pixel_count"] = int(wa + wb)
        elif (not a_rgb) and b_rgb:
            # Full RGB-D entity keeps real 3D Z & extents; records refined overhead RGB XY
            new_metrics["overhead_rgb_refined_xy_m"] = [
                round(float(st.obb.center_xyz_m[0]), 5),
                round(float(st.obb.center_xyz_m[1]), 5),
            ]
            new_metrics["overhead_rgb_camera_ids"] = list(st.observing_camera_ids)

        kept[matched_idx] = (
            kid,
            _dc_replace(
                kst,
                obb=new_obb,
                observing_camera_ids=merged_cams,
                provenance_sources=merged_prov,
                contained_in=merged_cont,
                metrics=new_metrics,
            ),
        )
        merges.append(
            {
                "kept_entity_id": str(kid),
                "dropped_entity_id": str(eid),
                "distance_xy_m": round(float(best_d), 5),
                "kept_cameras": list(kst.observing_camera_ids),
                "dropped_cameras": list(st.observing_camera_ids),
            }
        )

    return {kid: kst for kid, kst in kept}, merges

