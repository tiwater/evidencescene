"""Calibrated RGB-D ROI / workspace cluster extraction for 4D tracking.

Extracted from ``evidencescene.volumetric.tracking_4d`` so that module stays within its
size budget and so cluster extraction is testable without a tracker.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.volumetric.clearance_primitives import mask_points_in_world_capsules
from evidencescene.volumetric.geometry_ops import _is_underside_gap_observed_free
from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    HeightDistribution3D,
    ObjectState3D,
    OrientedBox3D,
    _fast_lab_signature,
    _lab_similarity,
)
from evidencescene.volumetric.track_geometry import obb_geometry_similarity


def _ensure_cluster_lab(cand: dict[str, Any]) -> tuple[tuple[float, float, float], tuple[float, ...]]:
    """Compute and cache a workspace cluster's Lab signature lazily only when appearance matching is needed."""
    if cand["mean_lab"] is None:
        m_lab, h_lab = _fast_lab_signature(cand["_rgb"])
        cand["mean_lab"] = m_lab
        cand["lab_hist"] = h_lab
    return cand["mean_lab"], cand["lab_hist"]

def _extract_roi_cluster(
    views: Sequence[CalibratedViewAdapter],
    center_xyz: np.ndarray,
    radius_m: float,
    support_z_m: float,
    *,
    min_height_above_support_m: float = 0.010,
    occluder_margin_m: float = 0.018,
    robot_link_capsules_world: Sequence[Any] = (),
    min_stride: int = 1,
    ref_mean_lab: tuple[float, float, float] | None = None,
    ref_lab_hist: tuple[float, ...] | None = None,
    ref_extents_xyz_m: tuple[float, float, float] | None = None,
    mobile_camera_ids: frozenset[str] = frozenset(),
    border_margin_frac: float = 0.12,
) -> dict[str, Any]:
    """Fast ROI-cropped calibrated RGB-D cluster extraction + ray-occlusion & frustum-border diagnostics."""
    fixed_pts_chunks: list[np.ndarray] = []
    fixed_rgb_chunks: list[np.ndarray] = []
    mob_int_pts_chunks: list[np.ndarray] = []
    mob_int_rgb_chunks: list[np.ndarray] = []
    mob_bdr_pts_chunks: list[np.ndarray] = []
    mob_bdr_rgb_chunks: list[np.ndarray] = []
    vis_cams: list[str] = []
    fixed_vis_cams: list[str] = []
    mobile_interior_vis_cams: list[str] = []
    mobile_border_vis_cams: list[str] = []
    mobile_border_center_cams: set[str] = set()
    occ_cams: list[str] = []
    oof_cams: list[str] = []
    free_probe_hits = 0
    free_probe_total = 0

    # 7 compact core probes around center for fast ray-carved empty check
    r_p = min(0.025, 0.45 * float(radius_m))
    probes = np.array(
        [
            center_xyz,
            center_xyz + np.array([r_p, 0.0, 0.0]),
            center_xyz - np.array([r_p, 0.0, 0.0]),
            center_xyz + np.array([0.0, r_p, 0.0]),
            center_xyz - np.array([0.0, r_p, 0.0]),
            center_xyz + np.array([0.0, 0.0, r_p]),
            center_xyz - np.array([0.0, 0.0, r_p]),
        ],
        dtype=np.float64,
    )

    for view in views:
        u_c, v_c, z_c = view.project_world_points(center_xyz.reshape(1, 3))
        uf, vf, zf = float(u_c[0]), float(v_c[0]), float(z_c[0])
        h, w = view.height, view.width
        if not (view.min_depth_m <= zf <= view.max_depth_m) or not (0.0 <= uf < float(w) and 0.0 <= vf < float(h)):
            oof_cams.append(view.camera_id)
            continue

        is_mob = (view.camera_id in mobile_camera_ids) or getattr(view, "is_mobile_wrist", False)
        margin_u = max(8.0, float(border_margin_frac) * float(w))
        margin_v = max(8.0, float(border_margin_frac) * float(h))
        center_near_border = is_mob and (
            uf < margin_u or uf > (float(w) - margin_u) or vf < margin_v or vf > (float(h) - margin_v)
        )

        K = view.intrinsics_3x3
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        ru = max(4, min(w // 2, int(math.ceil(fx * radius_m / max(zf, 1e-4))) + 2))
        rv = max(4, min(h // 2, int(math.ceil(fy * radius_m / max(zf, 1e-4))) + 2))
        uc, vc = int(round(uf)), int(round(vf))
        v0, v1 = max(0, vc - rv), min(h, vc + rv + 1)
        u0, u1 = max(0, uc - ru), min(w, uc + ru + 1)

        eff_sub = view.effective_valid_submask(v0, v1, u0, u1)
        n_val = int(np.sum(eff_sub))
        d_sub = view.depth_m[v0:v1, u0:u1]
        fp_sub_cnt = 0
        if view.far_plane_is_free_space and view.has_verified_finite_foreground_depth():
            fp_sub = np.isnan(d_sub) | np.isposinf(d_sub)
            if view.valid_mask is not None:
                fp_sub &= np.asarray(view.valid_mask[v0:v1, u0:u1], dtype=np.bool_)
            if view.exclude_mask is not None:
                fp_sub &= ~np.asarray(view.exclude_mask[v0:v1, u0:u1], dtype=np.bool_)
            fp_sub_cnt = int(np.sum(fp_sub))
        n_obs = n_val + fp_sub_cnt
        if n_obs < 6:
            occ_cams.append(view.camera_id)
            continue

        front_cut = zf - float(radius_m) - float(occluder_margin_m)
        occ_frac = (float(np.sum(d_sub[eff_sub] < front_cut)) / float(n_obs)) if n_val > 0 else 0.0
        if occ_frac >= 0.40:
            occ_cams.append(view.camera_id)
            continue

        vis_cams.append(view.camera_id)
        if center_near_border:
            mobile_border_center_cams.add(view.camera_id)
        # Check free-space rays on the 7 core probes
        up, vp, zp = view.project_world_points(probes)
        in_p = (zp >= view.min_depth_m) & (zp <= view.max_depth_m) & (up >= 0.0) & (up < w) & (vp >= 0.0) & (vp < h)
        if np.any(in_p):
            ui_p = np.clip(np.rint(up[in_p]).astype(np.int32), 0, w - 1)
            vi_p = np.clip(np.rint(vp[in_p]).astype(np.int32), 0, h - 1)
            val_p, zo_p = view.effective_valid_at(vi_p, ui_p)
            if np.any(val_p):
                free_probe_total += int(np.sum(val_p))
                free_probe_hits += int(np.sum(zo_p[val_p] > (zp[in_p][val_p] + 0.015)))
            if view.far_plane_is_free_space:
                unval_p = ~val_p
                if np.any(unval_p):
                    n_fp_p = int(np.sum(view.far_plane_free_at(vi_p[unval_p], ui_p[unval_p])))
                    if n_fp_p > 0:
                        free_probe_total += n_fp_p
                        free_probe_hits += n_fp_p

        # Backproject strictly unoccluded pixels in ROI sub-window (global-parity aligned to prevent sub-pixel aliasing)
        roi_area = max(1, (v1 - v0) * (u1 - u0))
        auto_stride = max(2, int(math.ceil(math.sqrt(roi_area / 2000.0)))) if roi_area > 2500 else 1
        max_safe_stride = max(1, int(math.floor(math.sqrt(roi_area / 225.0))))
        sub_stride = max(auto_stride, min(int(min_stride), max_safe_stride))
        v_off = (-v0) % sub_stride if sub_stride > 1 else 0
        u_off = (-u0) % sub_stride if sub_stride > 1 else 0
        unocc = eff_sub[v_off::sub_stride, u_off::sub_stride] & (d_sub[v_off::sub_stride, u_off::sub_stride] >= front_cut)
        vs_l, us_l = np.nonzero(unocc)
        if len(vs_l) == 0:
            continue
        vs_rel = v_off + vs_l * sub_stride
        us_rel = u_off + us_l * sub_stride
        zs = d_sub[vs_rel, us_rel].astype(np.float64, copy=False)
        u_abs = (u0 + us_rel).astype(np.float64)
        v_abs = (v0 + vs_rel).astype(np.float64)
        xc = (u_abs - cx) * zs / fx
        yc = (v_abs - cy) * zs / fy
        R = view.world_from_camera_4x4[:3, :3]
        t = view.world_from_camera_4x4[:3, 3]
        # Gate world Z first before allocating full (N, 3) array (skips ~80% tabletop pixels!)
        zw = xc * R[2, 0] + yc * R[2, 1] + zs * R[2, 2] + t[2]
        above_sup = zw >= (float(support_z_m) + float(min_height_above_support_m))
        if not np.any(above_sup):
            continue
        xc_s = xc[above_sup]
        yc_s = yc[above_sup]
        zs_s = zs[above_sup]
        xw = xc_s * R[0, 0] + yc_s * R[0, 1] + zs_s * R[0, 2] + t[0]
        yw = xc_s * R[1, 0] + yc_s * R[1, 1] + zs_s * R[1, 2] + t[1]
        zw_s = zw[above_sup]
        d2 = (xw - center_xyz[0]) ** 2 + (yw - center_xyz[1]) ** 2 + (zw_s - center_xyz[2]) ** 2
        in_fg = d2 <= (float(radius_m) * float(radius_m))
        if np.any(in_fg):
            pts_c = np.column_stack([xw[in_fg], yw[in_fg], zw_s[in_fg]])
            sel_idx = np.flatnonzero(above_sup)[in_fg]
            rgb_c = view.rgb_u8[v0 + vs_rel[sel_idx], u0 + us_rel[sel_idx]]
            if not is_mob:
                fixed_pts_chunks.append(pts_c)
                fixed_rgb_chunks.append(rgb_c)
                fixed_vis_cams.append(view.camera_id)
            else:
                u_fg = u_abs[sel_idx]
                v_fg = v_abs[sel_idx]
                pts_touch_border = (
                    float(u_fg.min()) < margin_u
                    or float(u_fg.max()) > (float(w) - margin_u)
                    or float(v_fg.min()) < margin_v
                    or float(v_fg.max()) > (float(h) - margin_v)
                )
                if center_near_border or pts_touch_border:
                    mob_bdr_pts_chunks.append(pts_c)
                    mob_bdr_rgb_chunks.append(rgb_c)
                    mobile_border_vis_cams.append(view.camera_id)
                else:
                    mob_int_pts_chunks.append(pts_c)
                    mob_int_rgb_chunks.append(rgb_c)
                    mobile_interior_vis_cams.append(view.camera_id)

    if not vis_cams:
        return {
            "status": "occluded" if occ_cams else "out_of_fov",
            "vis_cams": (),
            "fixed_vis_cams": (),
            "mobile_interior_vis_cams": (),
            "mobile_border_vis_cams": (),
            "mobile_border_only": False,
            "occ_cams": tuple(occ_cams),
            "oof_cams": tuple(oof_cams),
            "free_ratio": 0.0,
        }

    # Prefer fixed + interior mobile points so moving-wrist frustum-clipped slivers never bias centroids!
    if fixed_pts_chunks or mob_int_pts_chunks:
        pts_chunks = [*fixed_pts_chunks, *mob_int_pts_chunks]
        rgb_chunks = [*fixed_rgb_chunks, *mob_int_rgb_chunks]
        mobile_border_only = False
    else:
        pts_chunks = mob_bdr_pts_chunks
        rgb_chunks = mob_bdr_rgb_chunks
        mobile_border_only = bool(mob_bdr_pts_chunks) or (
            bool(vis_cams) and all(cid in mobile_border_center_cams for cid in vis_cams)
        )

    free_ratio = free_probe_hits / float(max(1, free_probe_total))
    if not pts_chunks:
        return {
            "status": "empty_free" if free_ratio >= 0.55 else "empty_uncertain",
            "vis_cams": tuple(vis_cams),
            "fixed_vis_cams": tuple(cid for cid in vis_cams if cid not in mobile_camera_ids),
            "mobile_interior_vis_cams": tuple(cid for cid in vis_cams if cid in mobile_camera_ids and cid not in mobile_border_center_cams),
            "mobile_border_vis_cams": tuple(cid for cid in vis_cams if cid in mobile_border_center_cams),
            "mobile_border_only": bool(vis_cams and all(cid in mobile_border_center_cams for cid in vis_cams)),
            "occ_cams": tuple(occ_cams),
            "oof_cams": tuple(oof_cams),
            "free_ratio": free_ratio,
        }

    all_pts = np.vstack(pts_chunks)
    all_rgb = np.vstack(rgb_chunks)
    if robot_link_capsules_world and len(all_pts) > 0:
        from evidencescene.volumetric.clearance_field import mask_points_in_world_capsules

        in_rcap = mask_points_in_world_capsules(all_pts, robot_link_capsules_world, pad_m=0.012)
        if np.any(in_rcap):
            keep_nr = ~in_rcap
            all_pts = all_pts[keep_nr]
            all_rgb = all_rgb[keep_nr]
    if len(all_pts) < 6:
        return {
            "status": "empty_free" if free_ratio >= 0.55 else "empty_uncertain",
            "vis_cams": tuple(vis_cams),
            "fixed_vis_cams": tuple(fixed_vis_cams),
            "mobile_interior_vis_cams": tuple(mobile_interior_vis_cams),
            "mobile_border_vis_cams": tuple(mobile_border_vis_cams),
            "mobile_border_only": bool(mobile_border_only),
            "occ_cams": tuple(occ_cams),
            "oof_cams": tuple(oof_cams),
            "free_ratio": free_ratio,
        }

    # In cluttered workspaces, a wide tracking ROI (e.g. 18 cm) can catch a neighboring object.
    # When the raw ROI span clearly exceeds the tracked object's footprint, split into 2D grid
    # connected components (<0.1 ms) and select the component matching the tracked entity signature.
    if ref_extents_xyz_m is not None:
        raw_span_xy = max(
            float(all_pts[:, 0].max() - all_pts[:, 0].min()),
            float(all_pts[:, 1].max() - all_pts[:, 1].min()),
        )
        ref_xy = max(float(ref_extents_xyz_m[0]), float(ref_extents_xyz_m[1]))
        if raw_span_xy > (1.40 * ref_xy + 0.025):
            cell_xy = np.floor(all_pts[:, :2] / 0.015).astype(np.int64)
            cell_map: dict[tuple[int, int], list[int]] = {}
            for pt_i, (gx, gy) in enumerate(cell_xy.tolist()):
                cell_map.setdefault((gx, gy), []).append(pt_i)
            visited_cells: set[tuple[int, int]] = set()
            comps: list[list[int]] = []
            for c_key in cell_map:
                if c_key in visited_cells:
                    continue
                stack = [c_key]
                visited_cells.add(c_key)
                comp_idx: list[int] = []
                while stack:
                    cx_i, cy_i = stack.pop()
                    comp_idx.extend(cell_map[(cx_i, cy_i)])
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            if dx == 0 and dy == 0:
                                continue
                            nb = (cx_i + dx, cy_i + dy)
                            if nb in cell_map and nb not in visited_cells:
                                visited_cells.add(nb)
                                stack.append(nb)
                if len(comp_idx) >= 6:
                    comps.append(comp_idx)
            if comps:
                best_comp: list[int] | None = None
                best_score = -1e9
                for comp_idx in comps:
                    c_pts = all_pts[comp_idx]
                    c_rgb = all_rgb[comp_idx]
                    c_min = c_pts.min(axis=0)
                    c_max = c_pts.max(axis=0)
                    cz_lo = _resolve_grounded_z_lo(
                        float(c_min[2]),
                        float(c_max[2]),
                        float(support_z_m),
                        ref_extents_xyz_m=ref_extents_xyz_m,
                        views=views,
                        cx=0.5 * float(c_min[0] + c_max[0]),
                        cy=0.5 * float(c_min[1] + c_max[1]),
                    )
                    c_ext = (
                        max(0.008, float(c_max[0] - c_min[0])),
                        max(0.008, float(c_max[1] - c_min[1])),
                        max(0.008, float(c_max[2] - cz_lo)),
                    )
                    c_ctr = np.array(
                        [0.5 * (c_min[0] + c_max[0]), 0.5 * (c_min[1] + c_max[1]), 0.5 * (cz_lo + c_max[2])],
                        dtype=np.float64,
                    )
                    gs = obb_geometry_similarity(ref_extents_xyz_m, c_ext)
                    if ref_mean_lab is not None and ref_lab_hist is not None:
                        c_mlab, c_lhist = _fast_lab_signature(c_rgb)
                        ls = _lab_similarity(ref_mean_lab, ref_lab_hist, c_mlab, c_lhist)
                    else:
                        ls = 0.5
                    dist_c = float(np.linalg.norm(c_ctr - center_xyz))
                    prox = max(0.0, 1.0 - dist_c / max(float(radius_m), 0.05))
                    score = 0.45 * ls + 0.35 * gs + 0.20 * prox
                    if score > best_score:
                        best_score = score
                        best_comp = comp_idx
                if best_comp is not None:
                    all_pts = all_pts[best_comp]
                    all_rgb = all_rgb[best_comp]

    # Estimate compact 3D centroid & extents (O(N) partition quantiles, ground extension for overhead self-occluded undersides)
    n_pts = len(all_pts)
    if n_pts >= 4:
        k_lo = max(0, int(0.03 * (n_pts - 1)))
        k_hi = min(n_pts - 1, int(0.97 * (n_pts - 1)))
        part = np.partition(all_pts, (k_lo, k_hi), axis=0)
        p_min = part[k_lo]
        p_max = part[k_hi]
    else:
        p_min = all_pts.min(axis=0)
        p_max = all_pts.max(axis=0)
    # Extrude overhead self-occluded grounded objects consistently with entity_graph (`vgap <= 0.16 m`)
    z_lo = _resolve_grounded_z_lo(
        float(p_min[2]),
        float(p_max[2]),
        float(support_z_m),
        ref_extents_xyz_m=ref_extents_xyz_m,
        views=views,
        cx=0.5 * float(p_min[0] + p_max[0]),
        cy=0.5 * float(p_min[1] + p_max[1]),
    )
    ext_xyz = (
        max(0.008, float(p_max[0] - p_min[0])),
        max(0.008, float(p_max[1] - p_min[1])),
        max(0.008, float(p_max[2] - z_lo)),
    )
    centroid = (
        0.5 * float(p_min[0] + p_max[0]),
        0.5 * float(p_min[1] + p_max[1]),
        0.5 * (z_lo + float(p_max[2])),
    )
    mean_lab, lab_hist = _fast_lab_signature(all_rgb)
    return {
        "status": "cluster",
        "vis_cams": tuple(vis_cams),
        "fixed_vis_cams": tuple(fixed_vis_cams),
        "mobile_interior_vis_cams": tuple(mobile_interior_vis_cams),
        "mobile_border_vis_cams": tuple(mobile_border_vis_cams),
        "mobile_border_only": bool(mobile_border_only),
        "occ_cams": tuple(occ_cams),
        "oof_cams": tuple(oof_cams),
        "free_ratio": free_ratio,
        "centroid_xyz_m": centroid,
        "extents_xyz_m": ext_xyz,
        "z_bounds": (z_lo, float(p_max[2])),
        "mean_lab": mean_lab,
        "lab_hist": lab_hist,
        "point_count": int(len(all_pts)),
    }

def _resolve_grounded_z_lo(
    p_min_z: float,
    p_max_z: float,
    support_z_m: float,
    *,
    ref_extents_xyz_m: tuple[float, float, float] | None = None,
    views: Sequence[CalibratedViewAdapter] | None = None,
    cx: float = 0.0,
    cy: float = 0.0,
) -> float:
    """Extrude overhead self-occluded grounded objects down to ``support_z_m`` consistently with ``entity_graph``.

    Preserves airborne/lifted objects whose top rises well above ``support_z_m + ref_z`` or whose
    underside air gap is positively carved free by calibrated depth rays.
    """
    vgap = float(p_min_z) - float(support_z_m)
    if vgap <= 0.0:
        return float(p_min_z)
    if vgap <= 0.024:
        return float(support_z_m)
    if vgap <= 0.16:
        if ref_extents_xyz_m is not None:
            if (float(p_max_z) - float(support_z_m)) > (float(ref_extents_xyz_m[2]) + 0.025):
                return float(p_min_z)
        if views and _is_underside_gap_observed_free(
            cx, cy, float(support_z_m), float(p_min_z), views, min_gap_m=0.024
        ):
            return float(p_min_z)
        return float(support_z_m)
    return float(p_min_z)

def _scan_workspace_clusters(
    views: Sequence[CalibratedViewAdapter],
    support_z_m: float,
    *,
    stride: int = 4,
    min_height_m: float = 0.012,
    max_height_m: float = 0.45,
    robot_link_capsules_world: Sequence[Any] = (),
    mobile_camera_ids: frozenset[str] = frozenset(),
    border_margin_frac: float = 0.12,
) -> list[dict[str, Any]]:
    """Fast stride-4 workspace foreground cluster scan for drop re-acquisition & intruder detection."""
    pts_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    cam_idx_list: list[np.ndarray] = []
    in_int_list: list[np.ndarray] = []
    is_fixed_list: list[np.ndarray] = []
    view_cids: list[str] = [v.camera_id for v in views]

    for c_i, view in enumerate(views):
        h, w = view.height, view.width
        st = max(2, int(stride), int(math.ceil(math.sqrt((h * w) / 14000.0))))
        d_sub = view.depth_m[::st, ::st]
        mask = np.isfinite(d_sub) & (d_sub >= float(view.min_depth_m)) & (d_sub <= float(view.max_depth_m))
        if view.valid_mask is not None:
            mask &= np.asarray(view.valid_mask[::st, ::st], dtype=np.bool_)
        if view.exclude_mask is not None:
            mask &= ~np.asarray(view.exclude_mask[::st, ::st], dtype=np.bool_)
        vs, us = np.nonzero(mask)
        if len(vs) == 0:
            continue
        zs = d_sub[vs, us].astype(np.float64, copy=False)
        K = view.intrinsics_3x3
        u_px = us.astype(np.float64) * st
        v_px = vs.astype(np.float64) * st
        xc = (u_px - K[0, 2]) * zs / K[0, 0]
        yc = (v_px - K[1, 2]) * zs / K[1, 1]
        R = view.world_from_camera_4x4[:3, :3]
        t = view.world_from_camera_4x4[:3, 3]
        # Filter world Z first to skip ~90% tabletop pixels before projecting X and Y!
        zw = xc * R[2, 0] + yc * R[2, 1] + zs * R[2, 2] + t[2]
        fg = (zw >= float(support_z_m) + float(min_height_m)) & (zw <= float(support_z_m) + float(max_height_m))
        if np.any(fg):
            xc_f = xc[fg]
            yc_f = yc[fg]
            zs_f = zs[fg]
            xw = xc_f * R[0, 0] + yc_f * R[0, 1] + zs_f * R[0, 2] + t[0]
            yw = xc_f * R[1, 0] + yc_f * R[1, 1] + zs_f * R[1, 2] + t[1]
            n_f = int(len(xw))
            pts_list.append(np.column_stack([xw, yw, zw[fg]]))
            rgb_list.append(view.rgb_u8[vs[fg] * st, us[fg] * st])
            cam_idx_list.append(np.full(n_f, c_i, dtype=np.int32))
            is_mob = (view.camera_id in mobile_camera_ids) or getattr(view, "is_mobile_wrist", False)
            is_fixed_list.append(np.full(n_f, not is_mob, dtype=np.bool_))
            if is_mob:
                mu = max(8.0, float(border_margin_frac) * float(w))
                mv = max(8.0, float(border_margin_frac) * float(h))
                uf = u_px[fg]
                vf = v_px[fg]
                in_int_list.append((uf >= mu) & (uf <= (float(w) - mu)) & (vf >= mv) & (vf <= (float(h) - mv)))
            else:
                in_int_list.append(np.ones(n_f, dtype=np.bool_))

    if not pts_list:
        return []
    all_pts = np.vstack(pts_list)
    all_rgb = np.vstack(rgb_list)
    all_cidx = np.concatenate(cam_idx_list)
    all_is_fixed = np.concatenate(is_fixed_list)
    all_in_int = np.concatenate(in_int_list)
    if robot_link_capsules_world and len(all_pts) > 0:
        from evidencescene.volumetric.clearance_primitives import mask_points_in_world_capsules

        in_rcap = mask_points_in_world_capsules(all_pts, robot_link_capsules_world, pad_m=0.014)
        if np.any(in_rcap):
            keep_nr = ~in_rcap
            all_pts = all_pts[keep_nr]
            all_rgb = all_rgb[keep_nr]
            all_cidx = all_cidx[keep_nr]
            all_is_fixed = all_is_fixed[keep_nr]
            all_in_int = all_in_int[keep_nr]
    if len(all_pts) < 8:
        return []

    # Fast 2D XY grid connected components (1.5 cm cell; guard against distant room-wall outliers)
    cell = 0.015
    x0, y0 = float(all_pts[:, 0].min()) - cell, float(all_pts[:, 1].min()) - cell
    ix = np.floor((all_pts[:, 0] - x0) / cell).astype(np.int32)
    iy = np.floor((all_pts[:, 1] - y0) / cell).astype(np.int32)
    nx, ny = int(ix.max()) + 2, int(iy.max()) + 2
    if nx * ny > 120000:
        # Drop extreme XY outliers far from foreground cluster median before resizing grid
        med_xy = np.median(all_pts[:, :2], axis=0)
        in_ws = np.hypot(all_pts[:, 0] - med_xy[0], all_pts[:, 1] - med_xy[1]) <= 2.5
        if int(np.sum(in_ws)) >= 8:
            all_pts = all_pts[in_ws]
            all_rgb = all_rgb[in_ws]
            all_cidx = all_cidx[in_ws]
            all_is_fixed = all_is_fixed[in_ws]
            all_in_int = all_in_int[in_ws]
            x0, y0 = float(all_pts[:, 0].min()) - cell, float(all_pts[:, 1].min()) - cell
            ix = np.floor((all_pts[:, 0] - x0) / cell).astype(np.int32)
            iy = np.floor((all_pts[:, 1] - y0) / cell).astype(np.int32)
            nx, ny = int(ix.max()) + 2, int(iy.max()) + 2
        if nx * ny > 120000:
            span_x = max(0.1, float(all_pts[:, 0].max() - all_pts[:, 0].min()))
            span_y = max(0.1, float(all_pts[:, 1].max() - all_pts[:, 1].min()))
            cell = max(cell, math.sqrt((span_x * span_y) / 90000.0))
            x0, y0 = float(all_pts[:, 0].min()) - cell, float(all_pts[:, 1].min()) - cell
            ix = np.floor((all_pts[:, 0] - x0) / cell).astype(np.int32)
            iy = np.floor((all_pts[:, 1] - y0) / cell).astype(np.int32)
            nx, ny = int(ix.max()) + 2, int(iy.max()) + 2
            if nx * ny > 160000:
                return []
    grid = np.zeros((nx, ny), dtype=bool)
    grid[ix, iy] = True
    lbl, n_comp = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    pt_lbl = lbl[ix, iy]
    out: list[dict[str, Any]] = []
    for k in range(1, n_comp + 1):
        sel = pt_lbl == k
        cnt = int(np.sum(sel))
        if cnt < 8:
            continue
        p = all_pts[sel]
        r = all_rgb[sel]
        c_ids_k = all_cidx[sel]
        fix_k = all_is_fixed[sel]
        int_k = all_in_int[sel]

        fixed_cams_k: list[str] = []
        mob_int_cams_k: list[str] = []
        mob_bdr_cams_k: list[str] = []
        for ci_u in np.unique(c_ids_k).tolist():
            m_ci = c_ids_k == ci_u
            cid_u = view_cids[int(ci_u)]
            if bool(fix_k[m_ci][0]):
                fixed_cams_k.append(cid_u)
            else:
                if int(np.sum(m_ci)) >= 6 and float(np.mean(int_k[m_ci])) >= 0.85:
                    mob_int_cams_k.append(cid_u)
                else:
                    mob_bdr_cams_k.append(cid_u)
        primary_cam = (
            fixed_cams_k[0]
            if fixed_cams_k
            else (mob_int_cams_k[0] if mob_int_cams_k else (mob_bdr_cams_k[0] if mob_bdr_cams_k else view_cids[0]))
        )

        pmin = np.min(p, axis=0)
        pmax = np.max(p, axis=0)
        z_lo = _resolve_grounded_z_lo(
            float(pmin[2]),
            float(pmax[2]),
            float(support_z_m),
            views=views,
            cx=0.5 * float(pmin[0] + pmax[0]),
            cy=0.5 * float(pmin[1] + pmax[1]),
        )
        ext = (
            max(0.010, float(pmax[0] - pmin[0])),
            max(0.010, float(pmax[1] - pmin[1])),
            max(0.010, float(pmax[2] - z_lo)),
        )
        ctr = (0.5 * float(pmin[0] + pmax[0]), 0.5 * float(pmin[1] + pmax[1]), 0.5 * (z_lo + float(pmax[2])))
        out.append(
            {
                "centroid_xyz_m": ctr,
                "extents_xyz_m": ext,
                "z_bounds": (z_lo, float(pmax[2])),
                "mean_lab": None,
                "lab_hist": None,
                "_rgb": r,
                "point_count": cnt,
                "camera_id": primary_cam,
                "fixed_vis_cams": tuple(fixed_cams_k),
                "mobile_interior_vis_cams": tuple(mob_int_cams_k),
                "mobile_border_vis_cams": tuple(mob_bdr_cams_k),
                "mobile_border_only": (not fixed_cams_k) and (not mob_int_cams_k),
            }
        )
    return out
