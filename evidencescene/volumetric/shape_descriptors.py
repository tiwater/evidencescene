"""Pure-geometry 2D silhouette and 3D orthographic shape descriptors (fail-closed on occlusion/truncation).

Leaf helper module inside ``evidencescene.volumetric`` (imports only stdlib, NumPy, OpenCV, and
``volumetric.graph_types``). Zero neural-network dependencies and zero object-class heuristics.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from evidencescene.volumetric.graph_types import CalibratedViewAdapter, EntityMaskHint2D


def _unknown_shape_descriptor(
    reason: str,
    *,
    mask_confidence: float | None = None,
    source_camera_id: str | None = None,
    area_px: int = 0,
) -> dict[str, Any]:
    return {
        "status": "unknown",
        "reason": str(reason),
        "source_camera_id": source_camera_id,
        "area_px": int(area_px),
        "perimeter_px": None,
        "convex_hull_area_px": None,
        "convex_hull_perimeter_px": None,
        "solidity": None,
        "circularity": None,
        "compactness": None,
        "convexity": None,
        "extent": None,
        "aspect_ratio_2d": None,
        "approx_vertex_count": None,
        "convex_hull_vertex_count": None,
        "concavity_defect_count": None,
        "is_recessed_aperture": False,
        "mask_confidence": round(float(mask_confidence), 4) if mask_confidence is not None else None,
    }


def _contour_descriptors_from_binary_mask(
    mask_bool: np.ndarray,
    *,
    min_pixels: int = 16,
) -> dict[str, Any] | None:
    """Compute dimensionless 2D contour, convex-hull, and concavity descriptors on a binary mask."""
    m = np.asarray(mask_bool, dtype=np.bool_)
    if m.ndim != 2:
        return None
    pixel_area = int(np.count_nonzero(m))
    if pixel_area < int(min_pixels):
        return None
    ys, xs = np.nonzero(m)
    y0, y1 = max(0, int(ys.min()) - 2), min(m.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(m.shape[1], int(xs.max()) + 3)
    u8 = np.ascontiguousarray(m[y0:y1, x0:x1].astype(np.uint8) * 255)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < max(4.0, 0.5 * float(min_pixels)):
        area = float(pixel_area)
    perimeter = float(cv2.arcLength(cnt, True))
    if perimeter <= 1e-6 or area <= 1e-6:
        return None

    hull_pts = cv2.convexHull(cnt, returnPoints=True)
    hull_area = float(cv2.contourArea(hull_pts))
    hull_perim = float(cv2.arcLength(hull_pts, True))
    if hull_area <= 1e-6 or hull_perim <= 1e-6:
        return None

    solidity = float(np.clip(area / max(hull_area, area), 0.0, 1.0))
    circularity = float(np.clip((4.0 * math.pi * area) / (perimeter * perimeter), 0.0, 1.0))
    compactness = float(max(1.0, (perimeter * perimeter) / (4.0 * math.pi * area)))
    convexity = float(np.clip(hull_perim / max(perimeter, hull_perim), 0.0, 1.0))

    (_rcx, _rcy), (rw, rh), _ang = cv2.minAreaRect(cnt)
    rect_area = float(max(rw * rh, area, 1e-6))
    extent = float(np.clip(area / rect_area, 0.0, 1.0))
    s_min = float(min(rw, rh))
    s_max = float(max(rw, rh))
    aspect_ratio = float(s_max / max(s_min, 1e-6)) if s_min > 1e-6 else 1.0

    approx = cv2.approxPolyDP(cnt, 0.025 * perimeter, True)
    hull_approx = cv2.approxPolyDP(hull_pts, 0.025 * hull_perim, True)

    defect_count = 0
    equiv_diam = math.sqrt(4.0 * area / math.pi)
    min_defect_px = max(2.0, 0.06 * equiv_diam)
    if len(cnt) >= 4:
        try:
            hull_idx = cv2.convexHull(cnt, returnPoints=False)
            if hull_idx is not None and len(hull_idx) >= 3:
                defects = cv2.convexityDefects(cnt, hull_idx)
                if defects is not None and defects.size >= 4:
                    depths_px = np.asarray(defects, dtype=np.float64).reshape(-1, 4)[:, 3] / 256.0
                    defect_count = int(np.count_nonzero(depths_px >= min_defect_px))
        except cv2.error:
            defect_count = 0

    return {
        "area_px": pixel_area,
        "perimeter_px": round(perimeter, 3),
        "convex_hull_area_px": round(hull_area, 3),
        "convex_hull_perimeter_px": round(hull_perim, 3),
        "solidity": round(solidity, 4),
        "circularity": round(circularity, 4),
        "compactness": round(compactness, 4),
        "convexity": round(convexity, 4),
        "extent": round(extent, 4),
        "aspect_ratio_2d": round(aspect_ratio, 4),
        "approx_vertex_count": int(len(approx)),
        "convex_hull_vertex_count": int(len(hull_approx)),
        "concavity_defect_count": int(defect_count),
    }


def _check_mask_truncation_and_occlusion(
    mask_bool: np.ndarray,
    *,
    depth_m: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.00,
    border_edges_to_check: tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> tuple[bool, str, bool]:
    """Check image-border truncation, exclude-mask overlap, invalid depth, and partial foreground occlusion.

    Returns ``(is_observable, failure_reason, is_recessed_aperture)``.
    """
    m = np.asarray(mask_bool, dtype=np.bool_)
    h, w = m.shape
    area = int(np.count_nonzero(m))
    if area == 0:
        return False, "insufficient_silhouette_pixels", False

    # Crop to tight mask bounding box + 6 px pad so OpenCV morph/contour ops stay < 0.05 ms on HD frames
    ys, xs = np.nonzero(m)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    chk_l, chk_r, chk_t, chk_b = border_edges_to_check
    touch_l = int(np.count_nonzero(m[y_min : y_max + 1, 0])) if (chk_l and x_min == 0) else 0
    touch_r = int(np.count_nonzero(m[y_min : y_max + 1, w - 1])) if (chk_r and x_max == w - 1) else 0
    touch_t = int(np.count_nonzero(m[0, x_min : x_max + 1])) if (chk_t and y_min == 0) else 0
    touch_b = int(np.count_nonzero(m[h - 1, x_min : x_max + 1])) if (chk_b and y_max == h - 1) else 0
    touch_total = touch_l + touch_r + touch_t + touch_b
    edges_touched = sum(1 for c in (touch_l, touch_r, touch_t, touch_b) if c >= 2)
    equiv_perim = max(12.0, 2.0 * math.sqrt(math.pi * float(area)))
    if touch_total >= max(4, int(0.05 * equiv_perim)) or edges_touched >= 2:
        return False, "silhouette_truncated_at_image_border", False

    cy0 = max(0, y_min - 8)
    cy1 = min(h, y_max + 9)
    cx0 = max(0, x_min - 8)
    cx1 = min(w, x_max + 9)
    mc = m[cy0:cy1, cx0:cx1]

    kernel3 = np.ones((3, 3), dtype=np.uint8)
    kernel5 = np.ones((5, 5), dtype=np.uint8)
    kernel9 = np.ones((9, 9), dtype=np.uint8)
    m_u8 = mc.astype(np.uint8)
    dilated = cv2.dilate(m_u8, kernel5, iterations=1) > 0
    outer_ring = dilated & (~mc)

    # 2. Exclude-mask overlap on silhouette or its immediate outer boundary
    if exclude_mask is not None:
        em = np.asarray(exclude_mask, dtype=np.bool_)
        if em.shape == m.shape:
            emc = em[cy0:cy1, cx0:cx1]
            em_in = int(np.count_nonzero(mc & emc))
            em_ring = int(np.count_nonzero(outer_ring & emc))
            ring_total = max(1, int(np.count_nonzero(outer_ring)))
            if em_in >= max(3, int(0.05 * area)) or (em_ring / float(ring_total)) >= 0.12:
                return False, "silhouette_occluded_by_exclude_mask", False

    # 3. Depth validity and partial foreground-occluder boundary discontinuity check
    is_recessed = False
    if depth_m is not None:
        dep_full = np.asarray(depth_m, dtype=np.float64)
        if dep_full.shape == m.shape:
            dep = dep_full[cy0:cy1, cx0:cx1]
            finite_d = np.isfinite(dep) & (dep >= float(min_depth_m)) & (dep <= float(max_depth_m))
            if valid_mask is not None and np.asarray(valid_mask).shape == m.shape:
                finite_d &= np.asarray(valid_mask[cy0:cy1, cx0:cx1], dtype=np.bool_)
            if exclude_mask is not None and np.asarray(exclude_mask).shape == m.shape:
                finite_d &= ~np.asarray(exclude_mask[cy0:cy1, cx0:cx1], dtype=np.bool_)
            # Only enforce depth validity when the local crop carries finite calibrated depth
            if int(np.count_nonzero(finite_d)) >= 16:
                valid_in = finite_d & mc
                if (int(np.count_nonzero(valid_in)) / float(area)) < 0.50:
                    return False, "silhouette_depth_invalid", False

                # 3a. Planar-rim recessed aperture check (handles oblique views & 1-2 px boundary bleed
                # onto the surrounding lid rim): fit a local 2D linear depth plane z_hat(u, v) to the
                # clean outer rim band (2-4 px outside mask) and check whether the eroded interior core
                # is consistently recessed deeper behind that planar rim across all 4 quadrants.
                dil_inner_pad = cv2.dilate(m_u8, kernel3, iterations=1) > 0
                outer_band = (cv2.dilate(m_u8, kernel9, iterations=1) > 0) & (~dil_inner_pad) & finite_d
                eroded_core = (cv2.erode(m_u8, kernel5, iterations=1) > 0) & finite_d
                if int(np.count_nonzero(eroded_core)) < 12:
                    eroded_core = (cv2.erode(m_u8, kernel3, iterations=1) > 0) & finite_d
                if int(np.count_nonzero(eroded_core)) < 12:
                    eroded_core = valid_in
                n_band = int(np.count_nonzero(outer_band))
                n_core = int(np.count_nonzero(eroded_core))
                if n_band >= 20 and n_core >= 12:
                    vs_b, us_b = np.nonzero(outer_band)
                    zs_b = dep[vs_b, us_b]
                    vs_c, us_c = np.nonzero(eroded_core)
                    zs_c = dep[vs_c, us_c]
                    u_ctr = float(np.mean(us_c))
                    v_ctr = float(np.mean(vs_c))
                    du_b = us_b.astype(np.float64) - u_ctr
                    dv_b = vs_b.astype(np.float64) - v_ctr
                    A_b = np.column_stack([du_b, dv_b, np.ones_like(du_b)])
                    try:
                        coef, _, _, _ = np.linalg.lstsq(A_b, zs_b, rcond=None)
                        res_b = np.abs(zs_b - (A_b @ coef))
                        mad_b = float(np.median(res_b))
                        in_refit = res_b <= max(0.008, 2.5 * mad_b)
                        if int(np.count_nonzero(in_refit)) >= 12:
                            coef, _, _, _ = np.linalg.lstsq(A_b[in_refit], zs_b[in_refit], rcond=None)
                            res_b = np.abs(zs_b - (A_b @ coef))
                        inlier_b = res_b <= 0.015
                        inlier_frac_b = float(np.mean(inlier_b))
                        quad_ok = 0
                        for q_u in (du_b >= 0.0, du_b < 0.0):
                            for q_v in (dv_b >= 0.0, dv_b < 0.0):
                                qm = q_u & q_v
                                if int(np.count_nonzero(qm)) >= 3 and float(np.mean(inlier_b[qm])) >= 0.70:
                                    quad_ok += 1
                        if inlier_frac_b >= 0.80 and float(np.median(res_b)) <= 0.008 and quad_ok == 4:
                            du_c = us_c.astype(np.float64) - u_ctr
                            dv_c = vs_c.astype(np.float64) - v_ctr
                            z_lid_c = coef[0] * du_c + coef[1] * dv_c + coef[2]
                            drop_c = zs_c - z_lid_c
                            if (
                                float(np.median(drop_c)) >= 0.010
                                and float(np.mean(drop_c >= 0.008)) >= 0.65
                                and float(np.percentile(drop_c, 10.0)) >= -0.008
                            ):
                                is_recessed = True
                    except np.linalg.LinAlgError:
                        pass

                valid_ring = finite_d & outer_ring
                n_ring = int(np.count_nonzero(valid_ring))
                if not is_recessed and n_ring >= 12:
                    # Compare each outer-ring pixel against local nearest mask depth (5x5 min over valid mask)
                    inf_val = 1e6
                    mask_z = np.where(valid_in, dep, inf_val).astype(np.float32)
                    local_mask_min = cv2.erode(mask_z, kernel5, iterations=1).astype(np.float64)
                    still_inf = local_mask_min >= (inf_val * 0.5)
                    if np.any(still_inf & valid_ring):
                        local_mask_min2 = cv2.erode(mask_z, np.ones((7, 7), dtype=np.uint8), iterations=1).astype(np.float64)
                        local_mask_min = np.where(still_inf, local_mask_min2, local_mask_min)
                    comparable = valid_ring & (local_mask_min < (inf_val * 0.5))
                    n_comp = int(np.count_nonzero(comparable))
                    if n_comp >= 12:
                        ring_z = dep[comparable]
                        inner_z = local_mask_min[comparable]
                        closer_fg = ring_z < (inner_z - 0.020)
                        closer_fg_frac = float(np.count_nonzero(closer_fg)) / float(n_comp)
                        closer_recess = ring_z < (inner_z - 0.010)
                        closer_recess_frac = float(np.count_nonzero(closer_recess)) / float(n_comp)
                        if closer_recess_frac >= 0.85:
                            ring_rec_std = float(np.std(ring_z[closer_recess])) if np.any(closer_recess) else 0.0
                            if ring_rec_std <= 0.015:
                                is_recessed = True
                            elif closer_fg_frac >= 0.12:
                                return False, "silhouette_occluded_by_foreground", False
                        elif closer_fg_frac >= 0.12:
                            return False, "silhouette_occluded_by_foreground", False

    return True, "", is_recessed


def compute_2d_silhouette_shape_descriptors(
    mask_bool_hw: np.ndarray,
    *,
    view: CalibratedViewAdapter | Any | None = None,
    min_pixels: int = 16,
    mask_confidence: float | None = None,
    border_edges_to_check: tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> dict[str, Any]:
    """Compute fail-closed 2D silhouette shape descriptors for a binary mask on a calibrated view."""
    m = np.asarray(mask_bool_hw, dtype=np.bool_)
    cid = str(getattr(view, "camera_id", "")) or None if view is not None else None
    if m.ndim != 2:
        return _unknown_shape_descriptor("invalid_mask_shape", mask_confidence=mask_confidence, source_camera_id=cid)
    area = int(np.count_nonzero(m))
    if area < int(min_pixels):
        return _unknown_shape_descriptor(
            "insufficient_silhouette_pixels",
            mask_confidence=mask_confidence,
            source_camera_id=cid,
            area_px=area,
        )

    depth_arr = getattr(view, "depth_m", None) if view is not None else None
    valid_arr = getattr(view, "valid_mask", None) if view is not None else None
    excl_arr = getattr(view, "exclude_mask", None) if view is not None else None
    min_d = float(getattr(view, "min_depth_m", 0.03)) if view is not None else 0.03
    max_d = float(getattr(view, "max_depth_m", 4.00)) if view is not None else 4.00

    ok, fail_reason, is_recessed = _check_mask_truncation_and_occlusion(
        m,
        depth_m=depth_arr,
        valid_mask=valid_arr,
        exclude_mask=excl_arr,
        min_depth_m=min_d,
        max_depth_m=max_d,
        border_edges_to_check=border_edges_to_check,
    )
    if not ok:
        return _unknown_shape_descriptor(
            fail_reason,
            mask_confidence=mask_confidence,
            source_camera_id=cid,
            area_px=area,
        )

    desc = _contour_descriptors_from_binary_mask(m, min_pixels=min_pixels)
    if desc is None:
        return _unknown_shape_descriptor(
            "degenerate_silhouette_contour",
            mask_confidence=mask_confidence,
            source_camera_id=cid,
            area_px=area,
        )

    return {
        "status": "verified",
        "reason": "",
        "source_camera_id": cid,
        **desc,
        "is_recessed_aperture": bool(is_recessed),
        "mask_confidence": round(float(mask_confidence), 4) if mask_confidence is not None else None,
    }


def compute_3d_xy_silhouette_descriptors(
    pts_w: np.ndarray,
    *,
    grid_m: float = 0.002,
    min_cells: int = 16,
) -> dict[str, Any] | None:
    """Compute perspective-free top-view 3D XY orthographic contour descriptors on a 2 mm grid."""
    pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
    if len(pts) < int(min_cells):
        return None
    xy = pts[:, :2]
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    span = hi - lo
    if float(max(span[0], span[1])) > 1.20 or float(min(span[0], span[1])) < 0.004:
        return None
    g = max(0.001, float(grid_m))
    pad = 4
    w = int(math.ceil(float(span[0]) / g)) + 1 + 2 * pad
    h = int(math.ceil(float(span[1]) / g)) + 1 + 2 * pad
    if w > 640 or h > 640:
        return None
    ix = np.clip(np.floor((xy[:, 0] - lo[0]) / g).astype(np.int32) + pad, 0, w - 1)
    iy = np.clip(np.floor((xy[:, 1] - lo[1]) / g).astype(np.int32) + pad, 0, h - 1)
    grid = np.zeros((h, w), dtype=np.uint8)
    grid[iy, ix] = 255
    # Mild morphological closing bridges sparse 2 mm point spacing without filling true concavities
    closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8)) > 0
    desc = _contour_descriptors_from_binary_mask(closed, min_pixels=min_cells)
    if desc is None:
        return None
    return {
        "xy_solidity_3d": desc["solidity"],
        "xy_circularity_3d": desc["circularity"],
        "xy_compactness_3d": desc["compactness"],
        "xy_convexity_3d": desc["convexity"],
        "xy_convex_hull_vertex_count_3d": desc["convex_hull_vertex_count"],
        "xy_concavity_defect_count_3d": desc["concavity_defect_count"],
    }


def compute_entity_shape_descriptors(
    mask_hints: Sequence[EntityMaskHint2D],
    hint_indices: Sequence[int],
    views_by_id: Mapping[str, CalibratedViewAdapter],
    pts_w: np.ndarray,
    *,
    mask_confidence: float | None = None,
    projected_bboxes_by_cam: Mapping[str, tuple[int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """Select the highest-resolution unoccluded 2D silhouette across observing views and enrich with 3D XY descriptors."""
    best_verified: dict[str, Any] | None = None
    best_unknown: dict[str, Any] | None = None

    for idx in hint_indices:
        if idx < 0 or idx >= len(mask_hints):
            continue
        hint = mask_hints[int(idx)]
        view = views_by_id.get(hint.camera_id)
        if view is None:
            continue
        if hint.mask_bool_hw is not None:
            m = np.asarray(hint.mask_bool_hw, dtype=np.bool_)
        else:
            continue  # Box-only hints carry no true 2D silhouette boundary
        desc = compute_2d_silhouette_shape_descriptors(
            m,
            view=view,
            mask_confidence=mask_confidence if mask_confidence is not None else float(hint.confidence),
        )
        if desc["status"] == "verified":
            if best_verified is None or int(desc["area_px"]) > int(best_verified["area_px"]):
                best_verified = desc
        else:
            if best_unknown is None or int(desc["area_px"]) > int(best_unknown["area_px"]):
                best_unknown = desc

    if best_verified is not None:
        xy3 = compute_3d_xy_silhouette_descriptors(pts_w)
        if xy3 is not None:
            best_verified = {**best_verified, **xy3}
        return best_verified

    if best_unknown is not None:
        return best_unknown

    # Mask-free entity: verify at least one observing view frames the entity away from image borders
    if projected_bboxes_by_cam and views_by_id:
        any_interior = False
        for cid_b, box_b in projected_bboxes_by_cam.items():
            vw = views_by_id.get(cid_b)
            if vw is None or len(box_b) != 4:
                continue
            bx0, by0, bx1, by1 = (int(box_b[0]), int(box_b[1]), int(box_b[2]), int(box_b[3]))
            if bx0 > 0 and by0 > 0 and bx1 < vw.width - 1 and by1 < vw.height - 1:
                any_interior = True
                break
        if not any_interior:
            return _unknown_shape_descriptor("silhouette_truncated_at_image_border", mask_confidence=mask_confidence)

    # Mask-free entity: compute lightweight orthographic 3D XY silhouette (< 0.02 ms/entity)
    if len(pts_w) >= 16:
        xy3 = compute_3d_xy_silhouette_descriptors(pts_w)
        if xy3 is not None:
            return {
                "status": "verified",
                "reason": "",
                "source_camera_id": next(iter(views_by_id.keys()), None),
                "area_px": int(len(pts_w)),
                "perimeter_px": None,
                "convex_hull_area_px": None,
                "convex_hull_perimeter_px": None,
                "solidity": xy3["xy_solidity_3d"],
                "circularity": xy3["xy_circularity_3d"],
                "compactness": xy3["xy_compactness_3d"],
                "convexity": xy3["xy_convexity_3d"],
                "extent": None,
                "aspect_ratio_2d": None,
                "approx_vertex_count": None,
                "convex_hull_vertex_count": xy3["xy_convex_hull_vertex_count_3d"],
                "concavity_defect_count": xy3["xy_concavity_defect_count_3d"],
                "is_recessed_aperture": False,
                "mask_confidence": round(float(mask_confidence), 4) if mask_confidence is not None else None,
                **xy3,
            }

    return _unknown_shape_descriptor("no_calibrated_silhouette_view", mask_confidence=mask_confidence)


def compute_roi_shape_descriptors(
    view: Any,
    *,
    u0: int,
    v0: int,
    u1: int,
    v1: int,
    valid_roi: np.ndarray | None,
    observability: str,
    entities_in_roi: Sequence[Mapping[str, Any]] = (),
    entity_states_3d: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute fail-closed 2D silhouette shape descriptors for a calibrated ``observe_roi`` window.

    Uses the directly observed entity mask when a single entity dominates the ROI; otherwise
    extracts the calibrated depth/Lab foreground silhouette inside the ROI crop. Fails closed to
    ``status='unknown'`` whenever the ROI is unobservable, occluded, masked, or border-truncated.
    """
    cid = str(getattr(view, "camera_id", "")) or None
    if observability == "unknown":
        return _unknown_shape_descriptor("roi_unobservable_or_occluded", source_camera_id=cid)

    # 1. If a single entity in the ROI has a verified direct entity mask on this camera, prefer it
    observed_masks = getattr(view, "observed_entity_masks", None) or {}
    if entities_in_roi:
        top_ent = entities_in_roi[0]
        top_eid = str(top_ent.get("entity_id", ""))
        top_ov_ent = float(top_ent.get("entity_overlap_fraction", 0.0))
        top_ov_roi = float(top_ent.get("roi_overlap_fraction", 0.0))
        if top_eid in observed_masks and top_ov_ent >= 0.85 and top_ov_roi >= 0.10:
            st_e = entity_states_3d.get(top_eid) if entity_states_3d else None
            st_mc = getattr(st_e, "mask_confidence", None) if st_e is not None else None
            full_m = np.asarray(observed_masks[top_eid], dtype=np.bool_)
            # Evaluate in full-image coordinates so outer-ring occlusion & image-border truncation are exact
            return compute_2d_silhouette_shape_descriptors(
                full_m,
                view=view,
                mask_confidence=st_mc,
            )

    rgb = getattr(view, "rgb", None)
    if rgb is None:
        rgb = getattr(view, "rgb_u8", None)
    if rgb is None:
        return _unknown_shape_descriptor("no_rgb_in_roi", source_camera_id=cid)

    crop_rgb = np.asarray(rgb[v0:v1, u0:u1], dtype=np.uint8)
    if crop_rgb.ndim != 3 or crop_rgb.shape[2] < 3 or min(crop_rgb.shape[:2]) < 12:
        return _unknown_shape_descriptor("insufficient_silhouette_pixels", source_camera_id=cid)
    crop_rgb = crop_rgb[:, :, :3]
    ch, cw = crop_rgb.shape[:2]

    active_mask = np.ones((ch, cw), dtype=np.bool_) if valid_roi is None else np.asarray(valid_roi, dtype=np.bool_)
    if int(np.count_nonzero(active_mask)) < 24:
        return _unknown_shape_descriptor("insufficient_silhouette_pixels", source_camera_id=cid)

    # Check if exclude_mask heavily overlaps the ROI
    excl_full = getattr(view, "exclude_mask", None)
    excl_crop = np.asarray(excl_full[v0:v1, u0:u1], dtype=np.bool_) if excl_full is not None else None
    if excl_crop is not None and float(np.mean(excl_crop)) >= 0.15:
        return _unknown_shape_descriptor("silhouette_occluded_by_exclude_mask", source_camera_id=cid)

    # Extract foreground silhouette via Lab deviation from ROI border median (+ depth foreground)
    lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.zeros((ch, cw), dtype=np.bool_)
    bw = max(1, min(2, min(ch, cw) // 8))
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    border_active = border & active_mask
    bg_lab = (
        np.median(lab[border_active], axis=0)
        if np.count_nonzero(border_active) >= 8
        else np.median(lab[active_mask], axis=0)
    )
    lab_dist = np.linalg.norm(lab - bg_lab.reshape(1, 1, 3), axis=2)

    fg_mask = np.zeros((ch, cw), dtype=np.bool_)
    valid_dists = lab_dist[active_mask]
    if valid_dists.size > 0 and float(np.percentile(valid_dists, 95)) >= 14.0:
        d_u8 = np.clip(lab_dist * 2.0, 0.0, 255.0).astype(np.uint8)
        otsu_t, _ = cv2.threshold(d_u8[active_mask], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        eff_t = max(14.0, float(otsu_t) * 0.5)
        fg_mask = active_mask & (lab_dist >= eff_t)

    depth_full = getattr(view, "depth_m", None)
    depth_crop = np.asarray(depth_full[v0:v1, u0:u1], dtype=np.float64) if depth_full is not None else None
    if depth_crop is not None and np.count_nonzero(border_active) >= 8:
        bg_z = float(np.median(depth_crop[border_active]))
        if math.isfinite(bg_z) and bg_z > 1e-4:
            depth_fg = active_mask & np.isfinite(depth_crop) & (depth_crop > 1e-4) & ((bg_z - depth_crop) >= 0.008)
            if np.count_nonzero(depth_fg) >= 24:
                fg_mask = fg_mask | depth_fg

    if int(np.count_nonzero(fg_mask)) < 16:
        return _unknown_shape_descriptor("insufficient_silhouette_pixels", source_camera_id=cid)

    # Keep the largest connected foreground component so stray noise specks do not skew border/occlusion checks
    fg_u8 = fg_mask.astype(np.uint8)
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if n_cc <= 1:
        return _unknown_shape_descriptor("insufficient_silhouette_pixels", source_camera_id=cid)
    best_cc = 1 + int(np.argmax(cc_stats[1:, cv2.CC_STAT_AREA]))
    fg_main = cc_labels == best_cc

    # Build a full-image-size mask OR crop-level check with border edges matching actual truncation
    img_h = int(getattr(view, "image_height", getattr(view, "height", v1)))
    img_w = int(getattr(view, "image_width", getattr(view, "width", u1)))
    if depth_full is not None and np.asarray(depth_full).shape == (img_h, img_w):
        full_fg = np.zeros((img_h, img_w), dtype=np.bool_)
        full_fg[v0:v1, u0:u1] = fg_main
        # Check truncation against ROI boundaries that cut off the silhouette as well as image borders
        ok_crop, reason_crop, _ = _check_mask_truncation_and_occlusion(
            fg_main,
            depth_m=depth_crop,
            valid_mask=active_mask,
            exclude_mask=excl_crop,
            min_depth_m=float(getattr(view, "min_depth_m", 0.03)),
            max_depth_m=float(getattr(view, "max_depth_m", 4.00)),
            border_edges_to_check=(True, True, True, True),
        )
        if not ok_crop:
            return _unknown_shape_descriptor(
                reason_crop,
                source_camera_id=cid,
                area_px=int(np.count_nonzero(fg_main)),
            )
        return compute_2d_silhouette_shape_descriptors(full_fg, view=view)

    ok_c, reason_c, is_rec = _check_mask_truncation_and_occlusion(
        fg_main,
        depth_m=depth_crop,
        valid_mask=active_mask,
        exclude_mask=excl_crop,
    )
    if not ok_c:
        return _unknown_shape_descriptor(reason_c, source_camera_id=cid, area_px=int(np.count_nonzero(fg_main)))
    desc = _contour_descriptors_from_binary_mask(fg_main)
    if desc is None:
        return _unknown_shape_descriptor("degenerate_silhouette_contour", source_camera_id=cid)
    return {
        "status": "verified",
        "reason": "",
        "source_camera_id": cid,
        **desc,
        "is_recessed_aperture": bool(is_rec),
        "mask_confidence": None,
    }
