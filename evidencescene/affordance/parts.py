"""Class-agnostic 3D structural part detectors (hollow rims, handles, tapered necks, surface normals)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.affordance.types import (
    HollowRimGeometry3D,
    ProtrudingHandleGeometry3D,
    TaperedNeckGeometry3D,
)
from evidencescene.spatial_relations import CalibratedCameraObservation


def estimate_local_surface_normal_3d(
    views: Sequence[CalibratedCameraObservation],
    center_xyz_m: tuple[float, float, float],
    observer_camera_pos_m: tuple[float, float, float],
    *,
    radius_m: float = 0.045,
) -> tuple[float, float, float] | None:
    """Fit a local 3D surface normal via SVD on valid depth neighbors oriented toward observer."""
    c = np.asarray(center_xyz_m, dtype=np.float64).reshape(3)
    cam = np.asarray(observer_camera_pos_m, dtype=np.float64).reshape(3)
    r_m = float(radius_m)
    aabb = (
        float(c[0] - r_m),
        float(c[0] + r_m),
        float(c[1] - r_m),
        float(c[1] + r_m),
        float(c[2] - r_m),
        float(c[2] + r_m),
    )
    pts_list: list[np.ndarray] = []
    for view in views:
        roi = view.project_aabb_to_pixel_roi(aabb, pad_px=2)
        if roi is None:
            continue
        v0, v1, u0, u1 = roi
        pts, _, _ = view.backproject_roi(v0, v1, u0, u1)
        if len(pts) == 0:
            continue
        d = np.linalg.norm(pts - c, axis=1)
        sel = d <= r_m
        if sel.any():
            pts_list.append(pts[sel])
    if not pts_list:
        return None
    all_pts = np.vstack(pts_list)
    if len(all_pts) < 12:
        return None
    centered = all_pts - all_pts.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    if len(s) < 3 or s[1] < 1e-4:
        return None
    # Require reasonable local planarity (thickness along normal << tangent spread)
    if float(s[2] / s[1]) > 0.35:
        return None
    n3 = vt[2].astype(np.float64)
    n3_norm = float(np.linalg.norm(n3))
    if n3_norm < 1e-6:
        return None
    n3 /= n3_norm
    if float(np.dot(n3, cam - c)) < 0.0:
        n3 = -n3
    return (float(n3[0]), float(n3[1]), float(n3[2]))


def estimate_local_surface_normal_xy(
    views: Sequence[CalibratedCameraObservation],
    center_xyz_m: tuple[float, float, float],
    observer_camera_pos_m: tuple[float, float, float],
    *,
    radius_m: float = 0.050,
) -> tuple[float, float] | None:
    """Estimate the outward horizontal normal of a vertical fixture front face (drawer/door) via 3D plane SVD."""
    n3 = estimate_local_surface_normal_3d(views, center_xyz_m, observer_camera_pos_m, radius_m=radius_m)
    if n3 is None or abs(n3[2]) > 0.65:
        return None
    nxy = np.array([n3[0], n3[1]], dtype=np.float64)
    nxy_norm = float(np.linalg.norm(nxy))
    if nxy_norm < 1e-4:
        return None
    nxy /= nxy_norm
    return (float(nxy[0]), float(nxy[1]))


def project_2d_part_hints_to_3d(
    views: Mapping[str, CalibratedCameraObservation],
    part_hints_2d: Mapping[str, Any],
    *,
    default_camera_id: str | None = None,
    patch_radius_px: int = 4,
) -> dict[str, np.ndarray]:
    """De-project 2D part masks, bounding boxes, or (u,v) keypoints into denoised 3D world point clouds.

    Lightweight Route-B bridge allowing any upstream VLM or 2D part detector to ground
    fine functional parts (e.g., ``knob``, ``button``, ``handle``, ``blade``, ``liquid``)
    into EvidenceScene's 3D world frame for safety-certified affordance synthesis.

    Each entry in ``part_hints_2d`` may be:
    - a 2D boolean mask ``np.ndarray`` (uses ``default_camera_id``)
    - a ``(u, v)`` pixel tuple (extracts a ``±patch_radius_px`` window)
    - a ``(u0, v0, u1, v1)`` pixel bounding box tuple
    - a dict with optional ``"camera_id"`` plus one of ``"mask"``, ``"bbox"``,
      ``"point_uv"``, or ``"normalized_point"`` (0..1000 top-left origin).
    """
    if not views or not part_hints_2d:
        return {}
    fallback_cam = default_camera_id if (default_camera_id in views) else next(iter(views.keys()))
    pw_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _get_view_3d(cam_id: str) -> tuple[CalibratedCameraObservation, np.ndarray, np.ndarray] | None:
        if cam_id not in views:
            return None
        v = views[cam_id]
        if cam_id not in pw_cache:
            pw_cache[cam_id] = (v.depth_to_world(), v.effective_valid_mask())
        pw, val = pw_cache[cam_id]
        return v, pw, val

    out: dict[str, np.ndarray] = {}
    for part_name, hint in part_hints_2d.items():
        pname = str(part_name).strip().lower()
        if not pname or hint is None:
            continue
        cam_id = fallback_cam
        mask_2d: np.ndarray | None = None
        bbox: tuple[int, int, int, int] | None = None
        pt_uv: tuple[int, int] | None = None
        norm_pt: tuple[float, float] | None = None

        if isinstance(hint, Mapping):
            cam_id = str(hint.get("camera_id") or fallback_cam)
            if "mask" in hint and hint["mask"] is not None:
                mask_2d = np.asarray(hint["mask"], dtype=bool)
            elif "bbox" in hint and hint["bbox"] is not None:
                b = hint["bbox"]
                if len(b) != 4 or not all(math.isfinite(float(x)) for x in b):
                    continue
                bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            elif "point_uv" in hint and hint["point_uv"] is not None:
                pt = hint["point_uv"]
                if len(pt) < 2 or not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))):
                    continue
                pt_uv = (int(round(float(pt[0]))), int(round(float(pt[1]))))
            elif "normalized_point" in hint and hint["normalized_point"] is not None:
                np_pt = hint["normalized_point"]
                if len(np_pt) < 2 or not (math.isfinite(float(np_pt[0])) and math.isfinite(float(np_pt[1]))):
                    continue
                norm_pt = (float(np_pt[0]), float(np_pt[1]))
        elif isinstance(hint, np.ndarray) and hint.ndim == 2:
            mask_2d = hint.astype(bool)
        elif isinstance(hint, (tuple, list)) and len(hint) == 2:
            if not (math.isfinite(float(hint[0])) and math.isfinite(float(hint[1]))):
                continue
            pt_uv = (int(round(float(hint[0]))), int(round(float(hint[1]))))
        elif isinstance(hint, (tuple, list)) and len(hint) == 4:
            if not all(math.isfinite(float(x)) for x in hint):
                continue
            bbox = (float(hint[0]), float(hint[1]), float(hint[2]), float(hint[3]))
        else:
            continue

        resolved = _get_view_3d(cam_id)
        if resolved is None:
            continue
        view, pw, val = resolved
        h, w = view.depth_m.shape
        if norm_pt is not None:
            if not (0.0 <= norm_pt[0] <= 1000.0 and 0.0 <= norm_pt[1] <= 1000.0):
                continue
            pt_uv = (
                int(np.clip(round(norm_pt[0] * (w - 1) / 1000.0), 0, w - 1)),
                int(np.clip(round(norm_pt[1] * (h - 1) / 1000.0), 0, h - 1)),
            )

        if mask_2d is not None:
            if mask_2d.shape != (h, w):
                continue
            sel = val & mask_2d
        elif bbox is not None:
            bx0, by0, bx1, by1 = bbox
            if bx1 <= bx0 or by1 <= by0 or bx1 <= 0.0 or by1 <= 0.0 or bx0 >= float(w) or by0 >= float(h):
                continue
            u0 = max(0, int(math.floor(bx0)))
            v0 = max(0, int(math.floor(by0)))
            u1 = min(w, int(math.ceil(bx1)))
            v1 = min(h, int(math.ceil(by1)))
            if u0 >= u1 or v0 >= v1:
                continue
            sel = np.zeros((h, w), dtype=bool)
            sel[v0:v1, u0:u1] = val[v0:v1, u0:u1]
        elif pt_uv is not None:
            u, v_px = pt_uv
            if not (0 <= u < w and 0 <= v_px < h):
                continue
            u0 = max(0, u - patch_radius_px)
            u1 = min(w, u + patch_radius_px + 1)
            v0 = max(0, v_px - patch_radius_px)
            v1 = min(h, v_px + patch_radius_px + 1)
            sel = np.zeros((h, w), dtype=bool)
            sel[v0:v1, u0:u1] = val[v0:v1, u0:u1]
        else:
            continue

        if not sel.any():
            continue
        pts = pw[sel].reshape(-1, 3)
        # Spatial MAD denoising to reject background bleed-through pixels
        med = np.median(pts, axis=0)
        dists = np.linalg.norm(pts - med, axis=1)
        mad = float(np.median(dists))
        keep = dists <= max(0.030, 2.5 * mad)
        denoised = pts[keep] if keep.any() else pts
        if len(denoised) >= 1:
            out[pname] = denoised.astype(np.float64)
    return out


def _detect_directional_handle_lobe(
    wx: np.ndarray,
    wy: np.ndarray,
    zs: np.ndarray,
    cx: float,
    cy: float,
    r_core: float,
    support_plane_z_m: float,
) -> ProtrudingHandleGeometry3D | None:
    """Occlusion-robust directional scan for a thin protruding handle extending off a wider core body."""
    best_score = 0.0
    best: ProtrudingHandleGeometry3D | None = None
    for k in range(16):
        th = k * (math.pi / 8.0)
        ux, uy = math.cos(th), math.sin(th)
        tx, ty = -uy, ux
        along = wx * ux + wy * uy
        lat = wx * tx + wy * ty
        a_min, a_max = float(np.percentile(along, 0.5)), float(np.percentile(along, 99.5))
        if (a_max - a_min) < 0.075:
            continue
        tip = along >= (a_max - 0.018)
        body = (along >= (a_max - 0.095)) & (along <= (a_max - 0.035))
        if int(tip.sum()) < 14 or int(body.sum()) < 30:
            continue
        t_lo, t_hi = np.percentile(lat[tip], [5, 95])
        b_lo, b_hi = np.percentile(lat[body], [5, 95])
        tip_w = float(t_hi - t_lo)
        body_w = float(b_hi - b_lo)
        if tip_w > 0.036 or body_w < max(0.075, 2.5 * max(tip_w, 0.010)):
            continue
        # A convex corner widens steadily back from its tip. A protruding narrow
        # feature needs a measured neck behind that tip, before the wider body.
        stem = (along < a_max - 0.018) & (along >= a_max - 0.032)
        if int(stem.sum()) < 8:
            continue
        stem_lo, stem_hi = np.percentile(lat[stem], [5, 95])
        if stem_hi - stem_lo > tip_w * 1.5 + 0.003:
            continue
        opp = along <= (a_min + 0.018)
        if int(opp.sum()) >= 10:
            o_lo, o_hi = np.percentile(lat[opp], [5, 95])
            opp_w = float(o_hi - o_lo)
            if opp_w <= 0.042 and opp_w < 1.3 * max(tip_w, 0.010):
                continue
        hz = float(np.percentile(zs[tip], 80))
        if (hz - support_plane_z_m) < 0.020:
            continue
        score = (body_w / max(tip_w, 0.010)) * min(1.0, float(tip.sum()) / 24.0)
        if score > best_score:
            best_score = score
            protrusion_len = max(0.018, float(a_max - float(np.percentile(along[body], 75))))
            best = ProtrudingHandleGeometry3D(
                core_center_xy_m=(cx, cy),
                core_radius_m=r_core,
                handle_center_xyz_m=(float(np.median(wx[tip])), float(np.median(wy[tip])), hz),
                handle_direction_xy=(float(ux), float(uy)),
                protrusion_length_m=protrusion_len,
                handle_width_m=float(np.clip(tip_w, 0.008, 0.045)),
                is_detected=True,
            )
    return best


def detect_protruding_handle_geometry(
    zmax: np.ndarray,
    entity_mask: np.ndarray,
    *,
    gx0: float,
    gy0: float,
    pitch_m: float,
    support_plane_z_m: float,
    hollow_rim: HollowRimGeometry3D | None = None,
) -> ProtrudingHandleGeometry3D | None:
    """Detect a class-agnostic 3D protruding handle extending radially off an entity's core body."""
    ixs, iys = np.where(entity_mask)
    if len(ixs) < 25:
        return None
    wx = gx0 + (ixs + 0.5) * pitch_m
    wy = gy0 + (iys + 0.5) * pitch_m
    zs = zmax[ixs, iys]

    # Use median XY as robust core center (resists being pulled strongly toward a thin handle)
    cx = float(np.median(wx))
    cy = float(np.median(wy))
    if hollow_rim is not None and hollow_rim.is_hollow:
        # Refine core center using inner-75% points near the vessel core
        rs0 = np.hypot(wx - cx, wy - cy)
        core_sel = rs0 <= float(np.percentile(rs0, 75))
        if int(core_sel.sum()) >= 12:
            cx = 0.5 * (float(wx[core_sel].min()) + float(wx[core_sel].max()))
            cy = 0.5 * (float(wy[core_sel].min()) + float(wy[core_sel].max()))

    dx = wx - cx
    dy = wy - cy
    rs = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)  # [-pi, pi]

    n_bins = 24
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    bin_r95 = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        in_b = (ang >= bin_edges[b]) & (ang < bin_edges[b + 1])
        if int(in_b.sum()) >= 2:
            bin_r95[b] = float(np.percentile(rs[in_b], 95))
    valid_bins = np.isfinite(bin_r95)
    if int(valid_bins.sum()) < 8:
        return None

    r_core = float(np.median(bin_r95[valid_bins]))
    if r_core < 0.022:
        return None

    excess = np.where(valid_bins, bin_r95 - r_core, -1.0)
    peak_b = int(np.argmax(excess))
    peak_excess = float(excess[peak_b])
    min_protrusion = 0.016
    if peak_excess < min_protrusion:
        fb = _detect_directional_handle_lobe(wx, wy, zs, cx, cy, r_core, support_plane_z_m)
        if fb is not None:
            return fb
        return ProtrudingHandleGeometry3D(
            core_center_xy_m=(cx, cy),
            core_radius_m=r_core,
            handle_center_xyz_m=(cx, cy, float(np.median(zs))),
            handle_direction_xy=(1.0, 0.0),
            protrusion_length_m=max(0.0, peak_excess),
            handle_width_m=0.0,
            is_detected=False,
        )

    # Check that protrusion is localized (<= 7 angular bins ~ 105 deg, rejecting symmetric rectangular boxes)
    protruding_bins = valid_bins & ((bin_r95 - r_core) >= 0.012)
    if int(protruding_bins.sum()) > 7:
        fb = _detect_directional_handle_lobe(wx, wy, zs, cx, cy, r_core, support_plane_z_m)
        if fb is not None:
            return fb
        return ProtrudingHandleGeometry3D(
            core_center_xy_m=(cx, cy),
            core_radius_m=r_core,
            handle_center_xyz_m=(cx, cy, float(np.median(zs))),
            handle_direction_xy=(1.0, 0.0),
            protrusion_length_m=peak_excess,
            handle_width_m=0.0,
            is_detected=False,
        )

    # Reject symmetric two-sided elongation (a box has equal excess at peak_b and opposite peak_b + 12)
    opp_b = (peak_b + n_bins // 2) % n_bins
    opp_excess = float(max(excess[opp_b], excess[(opp_b - 1) % n_bins], excess[(opp_b + 1) % n_bins]))
    if opp_excess >= 0.65 * peak_excess:
        fb = _detect_directional_handle_lobe(wx, wy, zs, cx, cy, r_core, support_plane_z_m)
        if fb is not None:
            return fb
        return ProtrudingHandleGeometry3D(
            core_center_xy_m=(cx, cy),
            core_radius_m=r_core,
            handle_center_xyz_m=(cx, cy, float(np.median(zs))),
            handle_direction_xy=(1.0, 0.0),
            protrusion_length_m=peak_excess,
            handle_width_m=0.0,
            is_detected=False,
        )

    peak_theta = 0.5 * (float(bin_edges[peak_b]) + float(bin_edges[peak_b + 1]))
    ux, uy = float(np.cos(peak_theta)), float(np.sin(peak_theta))
    tx, ty = -uy, ux
    along = dx * ux + dy * uy
    lat = np.abs(dx * tx + dy * ty)
    handle_sel = (along >= r_core + 0.005) & (lat <= 0.040)
    if int(handle_sel.sum()) < 4:
        return _detect_directional_handle_lobe(wx, wy, zs, cx, cy, r_core, support_plane_z_m)

    hx = float(np.median(wx[handle_sel]))
    hy = float(np.median(wy[handle_sel]))
    hz = float(np.percentile(zs[handle_sel], 85))
    h_width = float(np.clip(2.0 * np.percentile(lat[handle_sel], 85), 0.008, 0.045))
    protrusion_len = float(np.percentile(along[handle_sel], 95) - r_core)
    is_det = protrusion_len >= min_protrusion and h_width <= 0.042 and (hz - support_plane_z_m) >= 0.020
    fb = _detect_directional_handle_lobe(wx, wy, zs, cx, cy, r_core, support_plane_z_m)
    if fb is not None and fb.is_detected:
        if not is_det:
            return fb
        # Compare protrusion aspect ratio (protrusion / width): prefer clearly stronger narrow handle over noisy base corner
        polar_ratio = protrusion_len / max(h_width, 0.010)
        dir_ratio = fb.protrusion_length_m / max(fb.handle_width_m, 0.010)
        if dir_ratio > 1.35 * polar_ratio:
            return fb
    return ProtrudingHandleGeometry3D(
        core_center_xy_m=(cx, cy),
        core_radius_m=r_core,
        handle_center_xyz_m=(hx, hy, hz),
        handle_direction_xy=(ux, uy),
        protrusion_length_m=protrusion_len,
        handle_width_m=h_width,
        is_detected=is_det,
    )


def detect_tapered_neck_geometry(
    zmax: np.ndarray,
    entity_mask: np.ndarray,
    *,
    gx0: float,
    gy0: float,
    pitch_m: float,
    support_plane_z_m: float,
) -> TaperedNeckGeometry3D | None:
    """Measure from 3D heightfield slices whether an object tapers to a narrower upper neck."""
    ixs, iys = np.where(entity_mask)
    if len(ixs) < 25:
        return None
    wx = gx0 + (ixs + 0.5) * pitch_m
    wy = gy0 + (iys + 0.5) * pitch_m
    zs = zmax[ixs, iys]
    top_z = float(np.percentile(zs, 98))
    h = top_z - support_plane_z_m
    if h < 0.095:
        return None
    upper = zs >= (support_plane_z_m + 0.72 * h)
    lower = (zs >= (support_plane_z_m + 0.20 * h)) & (zs <= (support_plane_z_m + 0.65 * h))
    if int(upper.sum()) < 6 or int(lower.sum()) < 10:
        return None

    def _span(mask: np.ndarray) -> float:
        pts = np.column_stack([wx[mask], wy[mask]])
        centered = pts - pts.mean(axis=0)
        cov = (centered.T @ centered) / max(len(pts) - 1, 1)
        _, vecs = np.linalg.eigh(cov)
        proj = centered @ vecs
        s0 = float(np.percentile(proj[:, 0], 95) - np.percentile(proj[:, 0], 5))
        s1 = float(np.percentile(proj[:, 1], 95) - np.percentile(proj[:, 1], 5))
        return 0.5 * (s0 + s1)

    u_w = _span(upper)
    l_w = _span(lower)
    if l_w < 0.025:
        return None
    ratio = float(u_w / l_w)
    return TaperedNeckGeometry3D(
        upper_width_m=u_w,
        lower_width_m=l_w,
        taper_ratio=ratio,
        neck_z_m=float(top_z - 0.14 * h),
        is_tapered=(ratio <= 0.78 and u_w <= 0.055),
    )


def detect_hollow_rim_geometry(
    zmax: np.ndarray,
    entity_mask: np.ndarray,
    *,
    gx0: float,
    gy0: float,
    pitch_m: float,
    support_plane_z_m: float,
    obs: np.ndarray | None = None,
    views: Sequence[Any] | None = None,
) -> HollowRimGeometry3D | None:
    """Detect whether a 3D foreground cluster is a hollow vessel and extract its 3D rim ring.

    Handles both circular and elliptical/wide vessels (e.g., 25 cm mixing bowls) by evaluating
    per-sector radial profiles so elliptical eccentricity never inflates wall thickness or hides
    an interior cavity depression. The interior floor is published only when it was measured;
    ``center_floor_source`` discloses whether it came from the entity interior, from observed
    core cells, from a free-space bound under the mouth, from a support-plane hypothesis or
    from nothing at all.
    """
    ixs, iys = np.where(entity_mask)
    if len(ixs) < 25:
        return None
    wx = gx0 + (ixs + 0.5) * pitch_m
    wy = gy0 + (iys + 0.5) * pitch_m
    zs = zmax[ixs, iys]
    cx = 0.5 * (float(wx.min()) + float(wx.max()))
    cy = 0.5 * (float(wy.min()) + float(wy.max()))
    dx = wx - cx
    dy = wy - cy
    rs = np.hypot(dx, dy)
    r_max = float(np.percentile(rs, 95))
    if r_max < 0.028:
        return None

    # Normalize radial coordinates per-sector so elliptical vessels (a != b) stay cleanly separated into rim vs interior
    angs = np.arctan2(dy, dx)
    n_sec = 16
    sec_ids = np.floor(((angs + math.pi) / (2.0 * math.pi)) * n_sec).astype(np.int32) % n_sec
    r_norm = np.zeros_like(rs)
    for sid in range(n_sec):
        sm = sec_ids == sid
        if int(np.sum(sm)) >= 3:
            r_sec_max = max(0.015, float(np.percentile(rs[sm], 95)))
            r_norm[sm] = rs[sm] / r_sec_max
        elif np.any(sm):
            r_norm[sm] = rs[sm] / max(r_max, 1e-4)

    perim = r_norm >= 0.60
    inner = r_norm <= 0.42
    rim_z = float(np.percentile(zs[perim], 80)) if perim.any() else float(np.percentile(zs, 85))
    center_z: float | None = None
    center_source = "unobserved"
    recess_bound_m: float | None = None
    assumed_floor_z_m: float | None = None
    inner_zs = zs[inner]
    inner_zs = inner_zs[np.isfinite(inner_zs)]
    if len(inner_zs) >= 6:
        center_z = float(np.percentile(inner_zs, 50))
        center_source = "measured_entity_interior"
    elif obs is not None:
        # Check whether the interior core is genuinely observed low (e.g. exposed support floor) vs occluded/unobserved
        nx_g, ny_g = zmax.shape
        gx_c = gx0 + (np.arange(nx_g, dtype=np.float64) + 0.5) * pitch_m
        gy_c = gy0 + (np.arange(ny_g, dtype=np.float64) + 0.5) * pitch_m
        dist_grid = np.hypot(gx_c[:, None] - cx, gy_c[None, :] - cy)
        in_obs = obs & (dist_grid <= 0.42 * r_max)
        if int(np.sum(in_obs)) >= 4:
            in_zs = zmax[in_obs]
            in_zs = in_zs[np.isfinite(in_zs)]
            if len(in_zs) >= 4:
                center_z = float(np.percentile(in_zs, 50))
                center_source = "measured_observed_core"
        # Oblique-view hollow mouth check: when the deep floor is self-shadowed by the front wall (`~obs`),
        # calibrated camera rays that pass strictly behind `(cx, cy, rim_z - 14 mm)` establish how deep the
        # free space under the mouth reaches. Free space bounds the recess; it never measures that floor.
        if center_z is None and views:
            probe_z = float(rim_z - 0.014)
            dr_p = 0.22 * r_max
            mouth_probes = (
                (cx, cy, probe_z),
                (cx + dr_p, cy, probe_z),
                (cx - dr_p, cy, probe_z),
                (cx, cy + dr_p, probe_z),
                (cx, cy - dr_p, probe_z),
            )
            free_hits = 0
            deepest_bound_m = 0.0
            for mp in mouth_probes:
                p_arr = np.array(mp, dtype=np.float64)
                for vw in views:
                    pr = vw.project_world_to_pixel(p_arr)
                    if pr is None:
                        continue
                    uf_m, vf_m, z_exp_m = pr
                    if not (0.0 <= uf_m < float(vw.image_width) and 0.0 <= vf_m < float(vw.image_height)):
                        continue
                    ui_m = min(vw.image_width - 1, max(0, int(round(uf_m))))
                    vi_m = min(vw.image_height - 1, max(0, int(round(vf_m))))
                    measured_free = (vw.is_pixel_valid(ui_m, vi_m)
                                     and float(vw.depth_m[vi_m, ui_m]) > z_exp_m + 0.010)
                    far_plane_free = vw.is_far_plane_free_pixel(ui_m, vi_m)
                    if not (measured_free or far_plane_free):
                        continue
                    free_hits += 1
                    if measured_free:
                        # The first surface along this ray lies beyond the probe, so the space
                        # between the mouth and that measured point is empty.
                        endpoint = vw.backproject_pixels(np.array([vi_m]), np.array([ui_m]))
                        endpoint_z = float(endpoint[0, 2])
                        if np.isfinite(endpoint_z):
                            deepest_bound_m = max(deepest_bound_m, float(rim_z - endpoint_z))
                    else:
                        # Open backdrop: the ray is free but has no measured end, so only the probe is quantified.
                        deepest_bound_m = max(deepest_bound_m, float(rim_z - probe_z))
                    break
            if free_hits >= 2:
                center_source = "free_space_bound"
                recess_bound_m = max(0.0, deepest_bound_m)
    else:
        # Legacy caller supplied no observation mask: the support plane is a hypothesis, never a measurement.
        center_source = "support_plane_hypothesis"
        assumed_floor_z_m = float(support_plane_z_m)
    depression = None if center_z is None else max(0.0, rim_z - center_z)
    rim_band = zs >= (rim_z - 0.018)
    rim_r = float(np.median(rs[rim_band])) if rim_band.any() else 0.85 * r_max

    # Measure true thin-wall thickness and angular coverage per sector (immune to elliptical aspect ratio!)
    sec_wall_ts: list[float] = []
    rim_sectors_covered = 0
    rim_sectors_present = 0
    for sid in range(n_sec):
        sm = rim_band & (sec_ids == sid)
        cnt_s = int(np.sum(sm))
        if cnt_s >= 1:
            rim_sectors_present += 1
        if cnt_s >= 2:
            rim_sectors_covered += 1
        if cnt_s >= 3:
            r_s = rs[sm]
            w_s = float(np.percentile(r_s, 90) - np.percentile(r_s, 10)) + float(pitch_m)
            sec_wall_ts.append(float(np.clip(w_s, 0.005, 0.040)))
    if sec_wall_ts:
        wall_t = float(np.clip(float(np.median(sec_wall_ts)), 0.005, 0.035))
    elif int(rim_band.sum()) >= 8:
        wall_t = float(np.clip(np.percentile(rs[rim_band], 90) - np.percentile(rs[rim_band], 10), 0.006, 0.030))
    else:
        wall_t = 0.012
    # Hollowness needs a recess established by measurement or by observed free space under the mouth.
    # An unobserved centre and a support-plane hypothesis establish nothing.
    recess_evidence_m = depression if depression is not None else (recess_bound_m or 0.0)
    is_hollow = bool(
        recess_evidence_m >= 0.014
        and (
            (r_max >= 0.042 and rim_sectors_covered >= 10)
            or (
                r_max >= 0.028
                and recess_evidence_m >= 0.015
                and wall_t <= 0.55 * r_max
                and rim_sectors_present >= 11
            )
        )
    )
    return HollowRimGeometry3D(
        center_xy_m=(cx, cy),
        rim_radius_m=rim_r,
        rim_z_m=rim_z,
        center_floor_z_m=center_z,
        depression_m=depression,
        wall_thickness_m=wall_t,
        is_hollow=is_hollow,
        center_floor_source=center_source,
        recess_depth_lower_bound_m=recess_bound_m,
        assumed_floor_z_m=assumed_floor_z_m,
    )



def observed_handle_pad_sides(views, masks, center, jaw_axis, width, finger_thickness, occupied_out=None):
    """Locate opposing observed surface patches with measured space outside each patch.

    ``occupied_out`` optionally receives the sides whose outward pad space is already filled by
    measured material, so a caller can tell "not seen yet" from "cannot be seen while that space
    stays occupied".
    """
    center = np.asarray(center, dtype=float)
    axis = np.asarray(jaw_axis, dtype=float)
    witnesses = {}
    occupied_sides = set()
    radius = .75 * width + finger_thickness + .012
    bounds = tuple(np.column_stack([center-radius, center+radius]).ravel())
    for view in views:
        mask = (masks or {}).get(view.camera_id)
        roi = view.project_aabb_to_pixel_roi(bounds)
        if roi is None:
            continue
        samples, rr, cc = view.backproject_roi(*roi)
        offsets = samples-center
        distances = offsets @ axis
        inside_pad = np.linalg.norm(offsets-distances[:, None]*axis, axis=1) < .009
        for side in (-1, 1):
            distance = side*distances
            space = inside_pad & (distance > .5*width+.002) & (distance < .5*width+finger_thickness)
            if space.any():
                occupied_sides.add(side)
        if mask is None:
            continue
        valid = view.effective_valid_mask()
        target = mask & valid
        ys, xs = np.nonzero(target)
        if not ys.size:
            continue
        points = view.backproject_pixels(ys, xs)
        delta = points - center
        along = delta @ axis
        lateral = delta - along[:, None] * axis
        patch = (np.linalg.norm(lateral, axis=1) <= .012) & (np.abs(along) < width * .75)
        for side in (-1, 1):
            outward = side * axis
            if np.dot(np.asarray(view.camera_position_m) - center, outward) <= 0:
                continue
            candidates = np.flatnonzero(patch & (side * along >= width * .24))
            verified = []
            for i in candidates:
                y, x = ys[i], xs[i]
                if x < 1 or x+1 >= mask.shape[1] or y < 1 or y+1 >= mask.shape[0]:
                    continue
                if not (target[y, x-1:x+2].all() and target[y-1:y+2, x].all()):
                    continue
                adjacent = view.backproject_pixels(np.array([y,y,y-1,y+1]), np.array([x-1,x+1,x,x]))
                normal = np.cross(adjacent[1]-adjacent[0], adjacent[3]-adjacent[2])
                if np.dot(normal, np.asarray(view.camera_position_m)-points[i]) < 0:
                    normal = -normal
                if not np.isfinite(normal).all() or np.dot(normal, outward) <= .7 * np.linalg.norm(normal):
                    continue
                # Positively observed space at two offsets on the pad side of the return.
                for offset in (.5*finger_thickness, finger_thickness):
                    probe = view.project_world_to_pixel(points[i] + offset*outward)
                    if probe is None:
                        break
                    u, v, z = probe
                    u, v = int(round(u)), int(round(v))
                    if not (0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and view.depth_m[v,u] > z+.001
                            and valid[v,u]):
                        break
                else:
                    verified.append(lateral[i])
            if len(verified) >= 3:
                # A single line or isolated silhouette pixels cannot establish a surface patch.
                offsets = np.asarray(verified)
                span = np.linalg.svd(offsets-offsets.mean(axis=0), compute_uv=False) / np.sqrt(len(offsets))
                if span[1] >= .001:
                    witnesses.setdefault(side, []).append(view.camera_id)
    if occupied_out is not None:
        occupied_out.update(occupied_sides)
    return {side: cameras for side, cameras in witnesses.items() if side not in occupied_sides}



def filter_handle_contact_evidence(proposals, views, masks, direction, width, finger_thickness):
    witnessed = []
    receipts = []
    occupied_receipts = []
    for proposal in proposals:
        occupied: set[int] = set()
        sides = observed_handle_pad_sides(
            views, masks, proposal.grasp_xyz_m, (-direction[1], direction[0], 0.), width, finger_thickness,
            occupied_out=occupied,
        )
        receipts.append({str(side): cameras for side, cameras in sides.items()})
        occupied_receipts.append(sorted(occupied))
        if -1 in sides and 1 in sides:
            witnessed.append(proposal)
    return witnessed, {"handle_pad_witnesses_by_candidate": receipts, "handle_pad_candidates_checked": len(proposals),
                       "handle_pad_evidence_missing": bool(proposals) and not bool(witnessed),
                       "handle_pad_occupied_sides_by_candidate": occupied_receipts}
