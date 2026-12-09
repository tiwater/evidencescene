"""3D OBB fitting, multi-plane support detection, backprojection, cavity splitting, and ray visibility."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage

_OBB_UNIT_CORNERS = np.array(
    [
        [-0.5, -0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, 0.5, 0.5],
        [0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, -0.5],
        [0.5, 0.5, 0.5],
    ],
    dtype=np.float64,
)

from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    OrientedBox3D,
    _fast_quantiles_1d,
)


def fit_oriented_box_3d(
    points_world_m: np.ndarray,
    *,
    min_extent_m: float = 0.006,
) -> OrientedBox3D:
    """Fit a right-handed 3D OBB (minimum-area XY hull + robust vertical span + 3D PCA principal axis)."""
    pts = np.asarray(points_world_m, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        raise ValueError("fit_oriented_box_3d requires at least one 3D point")

    z = pts[:, 2]
    if len(pts) >= 12:
        z_lo, z_hi = _fast_quantiles_1d(z, (0.02, 0.98))
    else:
        z_lo, z_hi = float(z.min()), float(z.max())
    dz = max(float(min_extent_m), z_hi - z_lo)
    cz = 0.5 * (z_lo + z_hi)

    # Spatially-uniform 4mm XY grid deduplication preserves thin protruding parts (handles/spouts)
    # regardless of point ordering or dense wrist-camera clustering while rejecting single-pixel
    # flyaways on dense multi-pixel clouds and keeping cv2.minAreaRect under ~0.05 ms.
    xy = pts[:, :2]
    if len(xy) > 256:
        grid_m = 0.004
        gi = np.floor(xy[:, 0] / grid_m).astype(np.int64)
        gj = np.floor(xy[:, 1] / grid_m).astype(np.int64)
        keys = (gi << 32) ^ (gj & 0xFFFFFFFF)
        uniq_keys, idx_first, counts = np.unique(keys, return_index=True, return_counts=True)
        keep_u = counts >= 2
        if (len(xy) / max(1, len(uniq_keys))) >= 3.0 and int(np.sum(keep_u)) >= 6:
            sel = idx_first[keep_u]
        else:
            sel = idx_first
        xy_sub = xy[sel]
    else:
        xy_sub = xy

    if len(xy_sub) >= 3:
        xy_mm = np.ascontiguousarray((xy_sub * 1000.0).astype(np.float32))
        (rcx_mm, rcy_mm), (rw_mm, rh_mm), angle_deg = cv2.minAreaRect(xy_mm)
        cx = float(rcx_mm) / 1000.0
        cy = float(rcy_mm) / 1000.0
        w_m = max(float(min_extent_m), float(rw_mm) / 1000.0)
        h_m = max(float(min_extent_m), float(rh_mm) / 1000.0)
        theta = math.radians(float(angle_deg))
        if w_m < h_m:
            w_m, h_m = h_m, w_m
            theta += 0.5 * math.pi
        # Canonicalize XY major axis into [-pi/2, pi/2) to prevent arbitrary 180-deg flips
        c_th = math.cos(theta)
        s_th = math.sin(theta)
        if c_th < -1e-9 or (abs(c_th) <= 1e-9 and s_th < 0.0):
            c_th, s_th = -c_th, -s_th
        e1 = np.array([c_th, s_th, 0.0], dtype=np.float64)
        e2 = np.array([-s_th, c_th, 0.0], dtype=np.float64)
        e3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dx, dy = w_m, h_m
    else:
        cx = float(0.5 * (xy[:, 0].min() + xy[:, 0].max()))
        cy = float(0.5 * (xy[:, 1].min() + xy[:, 1].max()))
        dx = max(float(min_extent_m), float(xy[:, 0].max() - xy[:, 0].min()))
        dy = max(float(min_extent_m), float(xy[:, 1].max() - xy[:, 1].min()))
        e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    R = np.column_stack([e1, e2, e3])
    if float(np.linalg.det(R)) < 0.0:
        R[:, 1] *= -1.0

    # Dominant 3D principal axis via 3D PCA (captures tilted rods / tall cylinders / elongated boxes)
    if len(pts) >= 4:
        p_sub = pts[:: max(1, len(pts) // 256)] if len(pts) > 256 else pts
        centered = p_sub - p_sub.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / float(len(centered))
        evals, evecs = np.linalg.eigh(cov)
        dom = evecs[:, 2].astype(np.float64)
        nrm = float(np.linalg.norm(dom))
        if nrm > 1e-9:
            dom /= nrm
        else:
            dom = e3.copy()
        if dom[2] < -1e-9 or (abs(dom[2]) <= 1e-9 and (dom[0] < -1e-9 or (abs(dom[0]) <= 1e-9 and dom[1] < 0.0))):
            dom = -dom
    else:
        dom = e3.copy()

    return OrientedBox3D(
        center_xyz_m=(cx, cy, cz),
        extents_xyz_m=(float(dx), float(dy), float(dz)),
        rotation_3x3=(
            (float(R[0, 0]), float(R[0, 1]), float(R[0, 2])),
            (float(R[1, 0]), float(R[1, 1]), float(R[1, 2])),
            (float(R[2, 0]), float(R[2, 1]), float(R[2, 2])),
        ),
        principal_axis_xyz=(float(dom[0]), float(dom[1]), float(dom[2])),
        up_alignment_cos=float(abs(dom[2])),
    )



def _estimate_support_plane_z(pts_w: np.ndarray) -> float:
    if len(pts_w) < 16:
        return float(np.min(pts_w[:, 2])) if len(pts_w) else 0.0
    z = pts_w[:, 2]
    z_lo = float(np.percentile(z, 1))
    z_hi = float(np.percentile(z, 95))
    if not (math.isfinite(z_lo) and math.isfinite(z_hi)) or (z_hi - z_lo) < 0.006:
        return float(np.median(z))
    bins = max(4, min(180, int(math.ceil((z_hi - z_lo) / 0.008))))
    hist, edges = np.histogram(z, bins=bins, range=(z_lo, z_hi))
    # Support plane lies in the lower 65% of the scene Z span
    max_idx = max(1, int(math.ceil(0.65 * len(hist))))
    peak = int(np.argmax(hist[:max_idx]))
    lo, hi = float(edges[peak]) - 0.008, float(edges[peak + 1]) + 0.008
    inliers = z[(z >= lo) & (z <= hi)]
    return float(np.median(inliers)) if len(inliers) >= 12 else float(np.median(z))



def _estimate_open_backdrop_support_z(pts_w: np.ndarray) -> float:
    """Estimate unrendered support-plane Z from the bottom contact envelope of foreground-only points."""
    if len(pts_w) == 0:
        return 0.0
    z = pts_w[:, 2]
    if len(z) < 16:
        return float(np.min(z))
    z_p05, z_p1, z_p2 = _fast_quantiles_1d(z, (0.005, 0.01, 0.02))
    if not (math.isfinite(z_p05) and math.isfinite(z_p1) and math.isfinite(z_p2)):
        fin = z[np.isfinite(z)]
        return float(np.min(fin)) if len(fin) else 0.0
    # Guard against sparse negative flying-pixel outliers while preserving real low flat objects.
    if (z_p2 - z_p1) > 0.040:
        return float(z_p2)
    if (z_p1 - z_p05) > 0.015:
        return float(z_p1)
    return float(z_p05)


def _plane_xy_bounds_from_points(pts_w: np.ndarray, z_m: float, tol_m: float = 0.025) -> tuple[float, float, float, float] | None:
    n = len(pts_w)
    if n < 3:
        return None
    step = 4 if n > 4096 else 1
    sub = pts_w[::step] if step > 1 else pts_w
    m = np.abs(sub[:, 2] - float(z_m)) <= float(tol_m)
    if int(np.count_nonzero(m)) < 3:
        return None
    xs = sub[:, 0][m]
    ys = sub[:, 1][m]
    return (
        round(float(xs.min()), 5),
        round(float(xs.max()), 5),
        round(float(ys.min()), 5),
        round(float(ys.max()), 5),
    )


def _eval_plane_reach_intersection(
    plane: Mapping[str, Any],
    reach_envelopes: Sequence[Mapping[str, Any]],
) -> tuple[bool, float, bool, float | None]:
    """Compute exact 2D/3D reach-envelope intersection for a detected horizontal plane.

    Returns ``(intersects_reach, reachable_area_m2, intersects_3d, min_effector_z_gap_m)``.
    """
    pz = float(plane["z_m"])
    sheet_mask = plane.get("_sheet_mask_2d")
    if sheet_mask is None:
        sheet_mask = plane.get("mask_2d")
    eff_c = float(plane.get("cell_m", 0.018))
    area_total = float(plane.get("inlier_area_m2", plane.get("area_m2", 0.0)))
    has_eff_xyz = any(env.get("effector_xyz_m") is not None for env in reach_envelopes)

    min_eff_z_gap: float | None = None
    for env in reach_envelopes:
        ez_raw = env.get("effector_xyz_m")
        if ez_raw is not None:
            gap = float(ez_raw[2]) - pz
            if min_eff_z_gap is None or abs(gap) < abs(min_eff_z_gap):
                min_eff_z_gap = gap

    if sheet_mask is not None and np.any(sheet_mask):
        ox, oy = plane["origin_xy"]
        ys, xs = np.nonzero(sheet_mask)
        cx_cells = float(ox) + (xs.astype(np.float64) + 0.5) * eff_c
        cy_cells = float(oy) + (ys.astype(np.float64) + 0.5) * eff_c
        in_xy = np.zeros(len(xs), dtype=bool)
        in_3d = np.zeros(len(xs), dtype=bool)
        for env in reach_envelopes:
            cxy = env.get("center_xy_m")
            if cxy is None:
                continue
            ecx, ecy = float(cxy[0]), float(cxy[1])
            r_min = max(0.0, float(env.get("r_min_m", 0.0)))
            r_max = max(r_min + 0.02, float(env.get("r_max_m", 0.85)))
            d_xy = np.hypot(cx_cells - ecx, cy_cells - ecy)
            env_xy = (d_xy >= max(0.0, r_min - 0.02)) & (d_xy <= (r_max + 0.02))
            in_xy |= env_xy
            eff_xyz = env.get("effector_xyz_m")
            if eff_xyz is not None:
                ex, ey, ez = float(eff_xyz[0]), float(eff_xyz[1]), float(eff_xyz[2])
                r_3d_max = max(0.75, r_max)
                d_3d = np.sqrt((cx_cells - ex) ** 2 + (cy_cells - ey) ** 2 + (pz - ez) ** 2)
                # Work surface must lie at/below effector (+12 cm tolerance) and within 3D arm envelope
                env_3d = env_xy & (pz <= ez + 0.12) & (d_3d <= r_3d_max)
                in_3d |= env_3d
            else:
                in_3d |= env_xy
        cell_area = eff_c * eff_c
        xy_area = float(np.count_nonzero(in_xy)) * cell_area
        area_3d = float(np.count_nonzero(in_3d)) * cell_area
        min_hit_area = min(0.010, max(cell_area, 0.25 * max(area_total, cell_area)))
        inter_xy = bool(xy_area >= min_hit_area and np.any(in_xy))
        inter_3d = bool(area_3d >= min_hit_area and np.any(in_3d))
        eff_area = area_3d if has_eff_xyz else xy_area
        eff_inter = inter_3d if has_eff_xyz else inter_xy
        return eff_inter, round(eff_area, 5), inter_3d, min_eff_z_gap

    # Fallback when no 2D sheet mask exists (e.g. explicit plane_hint or sparse points): check AABB-annulus overlap.
    xy_b = plane.get("xy_bounds_m")
    if xy_b is None or len(xy_b) != 4:
        return False, 0.0, False, min_eff_z_gap
    x0, x1, y0, y1 = (float(v) for v in xy_b)
    inter_xy = False
    inter_3d = False
    for env in reach_envelopes:
        cxy = env.get("center_xy_m")
        if cxy is None:
            continue
        ecx, ecy = float(cxy[0]), float(cxy[1])
        r_min = max(0.0, float(env.get("r_min_m", 0.0)))
        r_max = max(r_min + 0.02, float(env.get("r_max_m", 0.85)))
        nx = min(max(ecx, x0), x1)
        ny = min(max(ecy, y0), y1)
        d_min = math.hypot(nx - ecx, ny - ecy)
        d_max = max(
            math.hypot(px - ecx, py - ecy)
            for px in (x0, x1)
            for py in (y0, y1)
        )
        if d_min <= (r_max + 0.02) and d_max >= max(0.0, r_min - 0.02):
            inter_xy = True
            eff_xyz = env.get("effector_xyz_m")
            if eff_xyz is not None:
                ex, ey, ez = float(eff_xyz[0]), float(eff_xyz[1]), float(eff_xyz[2])
                nx_e = min(max(ex, x0), x1)
                ny_e = min(max(ey, y0), y1)
                d3_min = math.sqrt((nx_e - ex) ** 2 + (ny_e - ey) ** 2 + (pz - ez) ** 2)
                if pz <= ez + 0.12 and d3_min <= max(0.75, r_max):
                    inter_3d = True
            else:
                inter_3d = True
    eff_inter = inter_3d if has_eff_xyz else inter_xy
    return eff_inter, round(area_total if eff_inter else 0.0, 5), inter_3d, min_eff_z_gap


def serialize_support_planes(planes: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Serialize detected horizontal support planes into JSON-safe Layer-0 descriptors."""
    out: list[dict[str, Any]] = []
    for pl in planes:
        xy_b = pl.get("xy_bounds_m")
        out.append(
            {
                "plane_id": str(pl.get("plane_id", "plane:0")),
                "z_m": round(float(pl.get("z_m", 0.0)), 5),
                "xy_bounds_m": [round(float(v), 5) for v in xy_b[:4]] if xy_b is not None and len(xy_b) == 4 else None,
                "inlier_area_m2": round(float(pl.get("inlier_area_m2", pl.get("area_m2", 0.0))), 5),
                "intersects_reach_envelope": pl.get("intersects_reach_envelope"),
                "reachable_area_m2": (
                    round(float(pl["reachable_area_m2"]), 5) if pl.get("reachable_area_m2") is not None else None
                ),
            }
        )
    return tuple(out)


def _detect_support_planes(
    pts_w: np.ndarray,
    *,
    explicit_support_z_m: float | None = None,
    open_backdrop: bool = False,
    reach_envelopes: Sequence[Mapping[str, Any]] | None = None,
    min_plane_area_m2: float = 0.035,
    min_plane_major_span_m: float = 0.20,
    min_plane_minor_span_m: float = 0.12,
    min_plane_separation_m: float = 0.095,
    sheet_cell_m: float = 0.018,
) -> tuple[float, list[dict[str, Any]]]:
    """Detect one or more continuous horizontal support planes (e.g. floor, counter, upper shelf).

    Uses 4-connected planar-sheet area, span, and compactness checks so collections of small
    same-height objects (e.g. tabletop blocks) or thin vertical walls are never mistaken for a shelf.
    When ``reach_envelopes`` is supplied (derived from registered ``RobotSpec`` / ``RobotState``)
    and ``explicit_support_z_m`` is ``None``, selects the primary support plane from horizontal
    sheets intersecting the reachable workspace rather than an unreachable room floor or backdrop.
    """
    env_list = [dict(e) for e in (reach_envelopes or ()) if isinstance(e, Mapping) and e.get("center_xy_m") is not None]

    def _finalize_planes(planes_in: list[dict[str, Any]], *, explicit_primary: bool) -> tuple[float, list[dict[str, Any]]]:
        if not env_list:
            for k, pl in enumerate(planes_in):
                pl["plane_id"] = f"plane:{k}"
                pl.setdefault("inlier_area_m2", round(float(pl.get("area_m2", 0.0)), 5))
                pl.setdefault("xy_bounds_m", None)
                pl["intersects_reach_envelope"] = None
                pl["reachable_area_m2"] = None
                pl.pop("_sheet_mask_2d", None)
            return float(planes_in[0]["z_m"]), planes_in

        scored: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        has_eff = any(e.get("effector_xyz_m") is not None for e in env_list)
        for idx_p, pl in enumerate(planes_in):
            inter, r_area, inter_3d, eff_z_gap = _eval_plane_reach_intersection(pl, env_list)
            pl["intersects_reach_envelope"] = bool(inter)
            pl["reachable_area_m2"] = round(float(r_area), 5)
            pl.setdefault("inlier_area_m2", round(float(pl.get("area_m2", 0.0)), 5))
            pl.setdefault("xy_bounds_m", None)
            pl.pop("_sheet_mask_2d", None)
            if explicit_primary and idx_p == 0:
                rank_key: tuple[Any, ...] = (-1, 0, 0, 0.0, float(pl["z_m"]))
            elif inter:
                # Prefer reachable sheets; bucket reachable area in 4 cm^2*100 = 0.04 m^2 bands so a dominant
                # reachable work surface wins over a tiny floor edge, while near-equal reachable tiers break
                # ties by closeness below effector Z (when effector poses are known) or lower Z.
                area_bucket = -int(round(r_area / 0.04))
                gap_key = (
                    (0 if eff_z_gap >= -0.02 else 1, abs(eff_z_gap))
                    if (has_eff and eff_z_gap is not None)
                    else (0, float(pl["z_m"]))
                )
                rank_key = (0, 0 if inter_3d else 1, area_bucket, gap_key[0], gap_key[1], float(pl["z_m"]))
            else:
                rank_key = (1, 1, 0, 0, float(pl["z_m"]), float(pl["z_m"]))
            scored.append((rank_key, pl))

        scored.sort(key=lambda item: item[0])
        ordered = [pl for _, pl in scored]
        for k, pl in enumerate(ordered):
            pl["plane_id"] = f"plane:{k}"
        return float(ordered[0]["z_m"]), ordered

    if len(pts_w) < 16:
        z0 = float(explicit_support_z_m) if explicit_support_z_m is not None else (float(np.min(pts_w[:, 2])) if len(pts_w) else 0.0)
        return _finalize_planes(
            [
                {
                    "plane_id": "plane:0",
                    "z_m": z0,
                    "mask_2d": None,
                    "origin_xy": (0.0, 0.0),
                    "cell_m": sheet_cell_m,
                    "area_m2": 0.0,
                    "inlier_area_m2": 0.0,
                    "xy_bounds_m": _plane_xy_bounds_from_points(pts_w, z0),
                }
            ],
            explicit_primary=explicit_support_z_m is not None,
        )

    z = pts_w[:, 2]
    min_bin_pts = max(48, int(0.025 * len(pts_w)))
    if explicit_support_z_m is not None:
        exp_z = float(explicit_support_z_m)
        # Fast path: if too few points lie separated from the explicit support plane to form
        # a secondary shelf/tier, skip 2D planar-sheet labeling completely (bit-exact behavior).
        if int(np.count_nonzero(np.abs(z - exp_z) >= (min_plane_separation_m - 0.015))) < min_bin_pts:
            return _finalize_planes(
                [
                    {
                        "plane_id": "plane:0",
                        "z_m": exp_z,
                        "mask_2d": None,
                        "origin_xy": (0.0, 0.0),
                        "cell_m": sheet_cell_m,
                        "area_m2": 0.0,
                        "inlier_area_m2": 0.0,
                        "xy_bounds_m": _plane_xy_bounds_from_points(pts_w, exp_z),
                    }
                ],
                explicit_primary=True,
            )

    z_lo, z_hi = _fast_quantiles_1d(z, (0.005, 0.995))
    detected: list[dict[str, Any]] = []
    conn4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)

    if math.isfinite(z_lo) and math.isfinite(z_hi) and (z_hi - z_lo) >= 0.008:
        bins = max(4, min(240, int(math.ceil((z_hi - z_lo) / 0.008))))
        hist, edges = np.histogram(z, bins=bins, range=(z_lo, z_hi))
        bin_w = (z_hi - z_lo) / float(bins)
        suppress_bins = max(2, int(round(0.055 / max(bin_w, 1e-4))))
        order_bins = np.argsort(hist)[::-1]
        cand_centers: list[float] = []
        used_bins: list[int] = []
        for b_idx in order_bins:
            bi = int(b_idx)
            if int(hist[bi]) < min_bin_pts:
                break
            if any(abs(bi - ub) <= suppress_bins for ub in used_bins):
                continue
            used_bins.append(bi)
            cand_centers.append(0.5 * float(edges[bi] + edges[bi + 1]))
            if len(cand_centers) >= 6:
                break

        for z_cand in cand_centers:
            if any(abs(z_cand - d["z_m"]) < min_plane_separation_m for d in detected):
                continue
            sl_mask = np.abs(z - z_cand) <= 0.014
            if int(np.sum(sl_mask)) < min_bin_pts:
                continue
            sl_pts = pts_w[sl_mask]
            xy = sl_pts[:, :2]
            ox = float(xy[:, 0].min())
            oy = float(xy[:, 1].min())
            ix = np.floor((xy[:, 0] - ox) / sheet_cell_m).astype(np.int32)
            iy = np.floor((xy[:, 1] - oy) / sheet_cell_m).astype(np.int32)
            nx = int(ix.max()) + 1
            ny = int(iy.max()) + 1
            if nx > 400 or ny > 400:
                eff_c = max(sheet_cell_m, float(xy[:, 0].max() - ox) / 360.0, float(xy[:, 1].max() - oy) / 360.0)
                ix = np.floor((xy[:, 0] - ox) / eff_c).astype(np.int32)
                iy = np.floor((xy[:, 1] - oy) / eff_c).astype(np.int32)
                nx = int(ix.max()) + 1
                ny = int(iy.max()) + 1
            else:
                eff_c = sheet_cell_m
            eff_cell_area = eff_c * eff_c
            eff_min_cells = max(12, int(math.ceil(min_plane_area_m2 / eff_cell_area)))
            occ = np.zeros((ny, nx), dtype=bool)
            occ[iy, ix] = True
            lbl, n_c = ndimage.label(occ, structure=conn4)
            if n_c == 0:
                continue
            cell_counts = np.bincount(lbl.ravel())
            keep_sheet_mask = np.zeros((ny, nx), dtype=bool)
            total_sheet_area = 0.0
            for cid in range(1, len(cell_counts)):
                cnt = int(cell_counts[cid])
                if cnt < eff_min_cells:
                    continue
                comp = lbl == cid
                ys_c, xs_c = np.nonzero(comp)
                sx = (int(xs_c.max()) - int(xs_c.min()) + 1) * eff_c
                sy = (int(ys_c.max()) - int(ys_c.min()) + 1) * eff_c
                if max(sx, sy) < min_plane_major_span_m or min(sx, sy) < min_plane_minor_span_m:
                    continue
                filled_comp = ndimage.binary_fill_holes(comp)
                area_m2 = int(np.sum(filled_comp)) * eff_cell_area
                if area_m2 / max(sx * sy, 1e-6) < 0.35:
                    continue
                keep_sheet_mask |= filled_comp
                total_sheet_area += area_m2
            if not np.any(keep_sheet_mask):
                continue
            in_sheet = keep_sheet_mask[iy, ix]
            if int(np.sum(in_sheet)) < 32:
                continue
            z_sheet = sl_pts[in_sheet, 2]
            if float(np.std(z_sheet)) > 0.009:
                continue
            z_med = float(np.median(z_sheet))
            if any(abs(z_med - d["z_m"]) < min_plane_separation_m for d in detected):
                continue
            ys_s, xs_s = np.nonzero(keep_sheet_mask)
            xy_bounds = (
                round(ox + int(xs_s.min()) * eff_c, 5),
                round(ox + (int(xs_s.max()) + 1) * eff_c, 5),
                round(oy + int(ys_s.min()) * eff_c, 5),
                round(oy + (int(ys_s.max()) + 1) * eff_c, 5),
            )
            dil_mask = ndimage.binary_dilation(keep_sheet_mask, iterations=1)
            detected.append(
                {
                    "plane_id": "",
                    "z_m": z_med,
                    "mask_2d": dil_mask,
                    "_sheet_mask_2d": keep_sheet_mask,
                    "origin_xy": (ox, oy),
                    "cell_m": eff_c,
                    "area_m2": float(total_sheet_area),
                    "inlier_area_m2": round(float(total_sheet_area), 5),
                    "xy_bounds_m": xy_bounds,
                }
            )

    if explicit_support_z_m is not None:
        exp_z = float(explicit_support_z_m)
        matched_idx: int | None = None
        for idx, pl in enumerate(detected):
            if abs(pl["z_m"] - exp_z) <= 0.028:
                matched_idx = idx
                break
        if matched_idx is not None:
            base_pl = detected.pop(matched_idx)
            base_pl["z_m"] = exp_z
        else:
            base_pl = {
                "plane_id": "plane:0",
                "z_m": exp_z,
                "mask_2d": None,
                "origin_xy": (0.0, 0.0),
                "cell_m": sheet_cell_m,
                "area_m2": 0.0,
                "inlier_area_m2": 0.0,
                "xy_bounds_m": _plane_xy_bounds_from_points(pts_w, exp_z),
            }
        extras = [pl for pl in detected if abs(pl["z_m"] - exp_z) >= min_plane_separation_m]
        extras.sort(key=lambda pl: pl["z_m"])
        return _finalize_planes([base_pl, *extras], explicit_primary=True)

    if not detected:
        if open_backdrop:
            z0 = _estimate_open_backdrop_support_z(pts_w)
            return _finalize_planes(
                [
                    {
                        "plane_id": "plane:0",
                        "z_m": z0,
                        "mask_2d": None,
                        "origin_xy": (0.0, 0.0),
                        "cell_m": sheet_cell_m,
                        "area_m2": 0.0,
                        "inlier_area_m2": 0.0,
                        "xy_bounds_m": _plane_xy_bounds_from_points(pts_w, z0),
                        "unrendered_open_backdrop": True,
                    }
                ],
                explicit_primary=False,
            )
        z0 = _estimate_support_plane_z(pts_w)
        return _finalize_planes(
            [
                {
                    "plane_id": "plane:0",
                    "z_m": z0,
                    "mask_2d": None,
                    "origin_xy": (0.0, 0.0),
                    "cell_m": sheet_cell_m,
                    "area_m2": 0.0,
                    "inlier_area_m2": 0.0,
                    "xy_bounds_m": _plane_xy_bounds_from_points(pts_w, z0),
                }
            ],
            explicit_primary=False,
        )

    detected.sort(key=lambda pl: pl["z_m"])
    if open_backdrop:
        z_bot = _estimate_open_backdrop_support_z(pts_w)
        z_first = float(detected[0]["z_m"])
        below_mask = z < (z_first - 0.012)
        below_cnt = int(np.count_nonzero(below_mask))
        min_below_pts = max(32, int(0.015 * len(pts_w)))
        is_shallow_below = (z_first - z_bot) < min_plane_separation_m and below_cnt >= min_below_pts
        outside_below_cnt = (
            int(np.count_nonzero(~_point_in_plane_xy(pts_w[below_mask, :2], detected[0])))
            if (below_cnt >= min_below_pts and not is_shallow_below)
            else 0
        )
        if (z_first - z_bot) >= 0.015 and (is_shallow_below or outside_below_cnt >= min_below_pts):
            # A wide flat foreground object (e.g., cloth/box top) was detected above substantial
            # foreground points resting on an unrendered base plane: anchor plane:0 at the bottom
            # contact envelope and keep only genuinely elevated shelves.
            base_ob = {
                "plane_id": "plane:0",
                "z_m": z_bot,
                "mask_2d": None,
                "origin_xy": (0.0, 0.0),
                "cell_m": sheet_cell_m,
                "area_m2": 0.0,
                "inlier_area_m2": 0.0,
                "xy_bounds_m": _plane_xy_bounds_from_points(pts_w, z_bot),
                "unrendered_open_backdrop": True,
            }
            elevated = [pl for pl in detected if float(pl["z_m"]) >= z_bot + min_plane_separation_m]
            return _finalize_planes([base_ob, *elevated], explicit_primary=False)
    return _finalize_planes(detected, explicit_primary=False)



def _point_in_plane_xy(xy: np.ndarray, plane: Mapping[str, Any]) -> np.ndarray:
    mask_2d = plane.get("mask_2d")
    if mask_2d is None:
        return np.ones((len(xy),), dtype=bool)
    ox, oy = plane["origin_xy"]
    cell = float(plane["cell_m"])
    ny, nx = mask_2d.shape
    ix = np.floor((xy[:, 0] - ox) / cell).astype(np.int32)
    iy = np.floor((xy[:, 1] - oy) / cell).astype(np.int32)
    in_b = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    out = np.zeros((len(xy),), dtype=bool)
    if np.any(in_b):
        out[in_b] = mask_2d[iy[in_b], ix[in_b]]
    return out



def _filter_multi_plane_foreground(
    pts_w: np.ndarray,
    planes: Sequence[Mapping[str, Any]],
    primary_z: float,
) -> np.ndarray:
    if len(pts_w) == 0:
        return np.zeros((0,), dtype=bool)
    if len(planes) <= 1:
        if planes and bool(planes[0].get("unrendered_open_backdrop", False)):
            return pts_w[:, 2] >= (float(primary_z) - 0.002)
        return pts_w[:, 2] >= (float(primary_z) + 0.010)
    z = pts_w[:, 2]
    xy = pts_w[:, :2]
    min_z = min(float(pl["z_m"]) for pl in planes)
    base_unrendered = any(
        bool(pl.get("unrendered_open_backdrop", False)) and abs(float(pl["z_m"]) - min_z) < 1e-6
        for pl in planes
    )
    fg = z >= (min_z - 0.002 if base_unrendered else min_z + 0.010)
    for pl in planes:
        pz = float(pl["z_m"])
        is_base_global = pl["mask_2d"] is None and abs(pz - min_z) < 1e-6
        if is_base_global and bool(pl.get("unrendered_open_backdrop", False)):
            continue
        if is_base_global:
            in_z = z <= (pz + 0.012)
        elif pz > min_z + 0.05:
            # Elevated horizontal shelf/counter slab: strip top surface (+12 mm) and standard board thickness (-26 mm)
            in_z = (z >= (pz - 0.026)) & (z <= (pz + 0.012))
        else:
            in_z = np.abs(z - pz) <= 0.014
        if not np.any(in_z & fg):
            continue
        if pl["mask_2d"] is None:
            fg &= ~in_z
        else:
            cand_idx = np.flatnonzero(fg & in_z)
            if len(cand_idx):
                on_sheet = _point_in_plane_xy(xy[cand_idx], pl)
                if np.any(on_sheet):
                    fg[cand_idx[on_sheet]] = False
    return fg



def _resolve_local_support_plane(
    center_xy: tuple[float, float],
    z_q10: float,
    planes: Sequence[Mapping[str, Any]],
    fallback_z: float,
) -> tuple[str, float]:
    if len(planes) <= 1:
        if planes:
            return str(planes[0]["plane_id"]), float(planes[0]["z_m"])
        return "plane:0", float(fallback_z)
    pt_xy = np.array([[float(center_xy[0]), float(center_xy[1])]], dtype=np.float64)
    best: tuple[str, float] | None = None
    for pl in planes:
        pz = float(pl["z_m"])
        if pz > float(z_q10) + 0.022:
            continue
        if pl["mask_2d"] is None or bool(_point_in_plane_xy(pt_xy, pl)[0]):
            if best is None or pz > best[1]:
                best = (str(pl["plane_id"]), pz)
    if best is not None:
        return best
    # Fallback to highest detected plane below the object
    below = [pl for pl in planes if float(pl["z_m"]) <= float(z_q10) + 0.022]
    if below:
        top_below = max(below, key=lambda pl: float(pl["z_m"]))
        return str(top_below["plane_id"]), float(top_below["z_m"])
    return str(planes[0]["plane_id"]), float(planes[0]["z_m"])



def _backproject_view_points_with_rc(
    view: CalibratedViewAdapter,
    *,
    stride: int = 2,
    pixel_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Vectorized OpenCV back-projection returning (world_pts_nx3, rgb_nx3, sub_rc_nx2, (h_sub, w_sub))."""
    st = max(1, int(stride))
    if st > 1:
        z_sub = view.depth_m[::st, ::st]
        h_sub, w_sub = int(z_sub.shape[0]), int(z_sub.shape[1])
        sub_mask = np.isfinite(z_sub) & (z_sub >= float(view.min_depth_m)) & (z_sub <= float(view.max_depth_m))
        if view.valid_mask is not None:
            sub_mask &= np.asarray(view.valid_mask[::st, ::st], dtype=np.bool_)
        if view.exclude_mask is not None:
            sub_mask &= ~np.asarray(view.exclude_mask[::st, ::st], dtype=np.bool_)
        if pixel_mask is not None:
            sub_mask &= np.asarray(pixel_mask[::st, ::st], dtype=np.bool_)
        vs, us = np.nonzero(sub_mask)
        if len(vs) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0, 2), dtype=np.int32),
                (h_sub, w_sub),
            )
        zs = z_sub[vs, us].astype(np.float64)
        vs_abs = vs * st
        us_abs = us * st
        sub_rc = np.column_stack([vs.astype(np.int32), us.astype(np.int32)])
    else:
        h_sub, w_sub = int(view.depth_m.shape[0]), int(view.depth_m.shape[1])
        eff = view.effective_valid_mask()
        if pixel_mask is not None:
            eff = eff & pixel_mask
        vs_abs, us_abs = np.nonzero(eff)
        if len(vs_abs) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0, 2), dtype=np.int32),
                (h_sub, w_sub),
            )
        zs = view.depth_m[vs_abs, us_abs].astype(np.float64)
        sub_rc = np.column_stack([vs_abs.astype(np.int32), us_abs.astype(np.int32)])

    K = view.intrinsics_3x3
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    xc = (us_abs.astype(np.float64) - cx) * zs / fx
    yc = (vs_abs.astype(np.float64) - cy) * zs / fy
    pts_c = np.column_stack([xc, yc, zs])
    R = view.world_from_camera_4x4[:3, :3]
    t = view.world_from_camera_4x4[:3, 3]
    pts_w = pts_c @ R.T + t[None, :]
    rgb = view.rgb_u8[vs_abs, us_abs]
    return pts_w, rgb, sub_rc, (h_sub, w_sub)



def _backproject_view_points(
    view: CalibratedViewAdapter,
    *,
    stride: int = 2,
    pixel_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized OpenCV back-projection returning (world_pts_nx3, rgb_nx3) without full-frame mask allocation."""
    pts_w, rgb, _, _ = _backproject_view_points_with_rc(view, stride=stride, pixel_mask=pixel_mask)
    return pts_w, rgb



def _detect_cavity_and_interior_split(
    pts_w: np.ndarray,
    rgb_u8: np.ndarray,
    *,
    cell_m: float = 0.008,
    min_rim_drop_m: float = 0.014,
) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray]]]:
    """Detect whether a 3D cluster is a concave container and split any nested interior foreground objects.

    Returns ``(cavity_metrics, split_children)``. When no interior child object is found,
    ``split_children`` is empty while ``cavity_metrics["is_concave_container"]`` still flags
    empty concave vessels (bowls/boxes/trays) for downstream containment relations.
    """
    if len(pts_w) < 28:
        return {"is_concave_container": False}, []
    xy = pts_w[:, :2]
    z = pts_w[:, 2]
    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    span_x, span_y = x_max - x_min, y_max - y_min
    if min(span_x, span_y) < 0.065:
        return {"is_concave_container": False}, []

    nx = max(6, min(64, int(math.ceil(span_x / cell_m)) + 1))
    ny = max(6, min(64, int(math.ceil(span_y / cell_m)) + 1))
    ix = np.clip(((xy[:, 0] - x_min) / max(span_x, 1e-6) * (nx - 1)).astype(np.int32), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - y_min) / max(span_y, 1e-6) * (ny - 1)).astype(np.int32), 0, ny - 1)

    z_grid = np.full((ny, nx), -np.inf, dtype=np.float64)
    np.maximum.at(z_grid, (iy, ix), z)
    occ = np.isfinite(z_grid)
    if int(occ.sum()) < 16:
        return {"is_concave_container": False}, []

    filled = ndimage.binary_fill_holes(occ)
    eroded = ndimage.binary_erosion(filled, iterations=max(1, int(round(0.016 / max(cell_m, 1e-3)))))
    ring = occ & (~eroded)
    inner_occ = occ & eroded
    if int(ring.sum()) < 8 or int(inner_occ.sum()) < 4:
        return {"is_concave_container": False}, []

    rim_z = float(np.percentile(z_grid[ring], 82))
    inner_zs = z_grid[inner_occ]
    floor_z = float(np.percentile(inner_zs, 18))
    rim_drop = rim_z - floor_z
    # Require a substantial perimeter rim enclosure (at least 60% of ring cells elevated above floor)
    elevated_ring_frac = float(np.mean(z_grid[ring] >= (floor_z + 0.55 * min_rim_drop_m)))
    if rim_drop < min_rim_drop_m or elevated_ring_frac < 0.55:
        return {"is_concave_container": False}, []

    cavity_metrics = {
        "is_concave_container": True,
        "rim_z_m": round(rim_z, 5),
        "interior_floor_z_m": round(floor_z, 5),
        "rim_depth_m": round(rim_drop, 5),
    }

    # Check for interior elevated island(s) rising cleanly above the interior floor and disconnected from the rim wall!
    # A cell in `inner_occ` belongs to a nested child if it rises >= 12 mm above `floor_z`,
    # while leaving a recessed moat (< floor_z + 8 mm) or remaining strictly inside a further inset.
    deep_inner = ndimage.binary_erosion(eroded, iterations=1)
    if not np.any(deep_inner):
        return cavity_metrics, []
    child_cells = deep_inner & occ & (z_grid >= (floor_z + 0.012))
    # Require that some recessed floor moat surrounds the child (so a flat tilted ramp is not mis-split!)
    moat_cells = eroded & occ & (z_grid <= (floor_z + 0.008))
    if int(child_cells.sum()) < 3 or int(moat_cells.sum()) < 3:
        return cavity_metrics, []

    lbl_grid, n_lbl = ndimage.label(child_cells, structure=np.ones((3, 3), dtype=np.int32))
    if n_lbl == 0:
        return cavity_metrics, []

    # Verify child island does not form a continuous bridge at rim height into the outer ring
    rim_band = occ & (z_grid >= (rim_z - 0.008))
    children: list[tuple[np.ndarray, np.ndarray]] = []
    child_pt_mask = np.zeros(len(pts_w), dtype=bool)
    for lid in range(1, n_lbl + 1):
        comp = lbl_grid == lid
        if int(comp.sum()) < 3:
            continue
        # Ensure dilated component doesn't merge smoothly into the rim at the same height across >25% of its perimeter
        dil = ndimage.binary_dilation(comp) & (~comp)
        if np.any(dil & ring & rim_band):
            dil_cnt = max(1, int(np.sum(dil)))
            if (float(np.sum(dil & moat_cells)) / float(dil_cnt)) < 0.15:
                continue
        sel = comp[iy, ix] & (z >= (floor_z + 0.004))
        if int(sel.sum()) >= 8:
            children.append((pts_w[sel], rgb_u8[sel]))
            child_pt_mask |= sel

    if children:
        cavity_metrics["split_child_count"] = len(children)
        cavity_metrics["_container_keep_mask"] = ~child_pt_mask
    return cavity_metrics, children



def _is_vertical_gap_solid_bridge(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    views: Sequence[CalibratedViewAdapter] | None,
) -> bool:
    """Return True if full-resolution calibrated depth views show a solid surface bridging ``pts_a`` and ``pts_b``.

    Prevents coarse subsampling (`stride >= 2`) on steep solid box walls from falsely splitting
    a single object, while allowing genuine air gaps (observed-free rays or sharp depth steps with
    zero intermediate wall pixels) to split cleanly.
    """
    if not views or len(pts_a) == 0 or len(pts_b) == 0:
        return False
    # Identify the closest 3D pair (p_lo, p_hi) between the two sub-components (subsampled for O(1) cost)
    sub_a = pts_a[:: max(1, len(pts_a) // 48)] if len(pts_a) > 48 else pts_a
    sub_b = pts_b[:: max(1, len(pts_b) // 48)] if len(pts_b) > 48 else pts_b
    d2 = np.sum((sub_a[:, None, :] - sub_b[None, :, :]) ** 2, axis=2)
    flat_idx = int(np.argmin(d2))
    ia, ib = divmod(flat_idx, len(sub_b))
    p_a = sub_a[ia]
    p_b = sub_b[ib]
    gap_3d = float(np.linalg.norm(p_b - p_a))
    if gap_3d > 0.065:
        # Wide physical gap (> 6.5 cm) is never a single stride-2 wall pixel skip
        return False
    ts = np.linspace(0.20, 0.80, 5, dtype=np.float64)[:, None]
    probes = (1.0 - ts) * p_a[None, :] + ts * p_b[None, :]
    solid_cam_hits = 0
    free_cam_hits = 0
    for view in views:
        u, v, z_exp = view.project_world_points(probes)
        h, w = view.height, view.width
        in_fov = (
            (z_exp >= view.min_depth_m)
            & (z_exp <= view.max_depth_m)
            & (u >= 0.0)
            & (u < float(w))
            & (v >= 0.0)
            & (v < float(h))
        )
        if not np.any(in_fov):
            continue
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        val, z_obs_all = view.effective_valid_at(vi, ui)
        free_cnt = 0
        solid_cnt = 0
        if np.any(val):
            dz = z_obs_all[val] - z_exp[in_fov][val]
            free_cnt += int(np.sum(dz > 0.016))
            solid_cnt += int(np.sum(np.abs(dz) <= 0.012))
        if view.far_plane_is_free_space:
            unval = ~val
            if np.any(unval):
                free_cnt += int(np.sum(view.far_plane_free_at(vi[unval], ui[unval])))
        if free_cnt >= 2:
            free_cam_hits += 1
        if solid_cnt >= 2:
            solid_cam_hits += 1
    return solid_cam_hits >= 1 and free_cam_hits == 0



def _split_vertical_air_gap_3d(
    pts_w: np.ndarray,
    rgb_u8: np.ndarray,
    cam_indices: np.ndarray,
    *,
    xy_cell_m: float = 0.008,
    z_cell_m: float = 0.012,
    min_cluster_points: int = 16,
    views: Sequence[CalibratedViewAdapter] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Split a 2D-XY component along genuine vertical air gaps (>= ~2.5 cm) using a compact 3D voxel grid.

    Uses full-resolution depth-ray bridge verification so coarse subsampling on steep solid box
    walls never falsely splits a single object, while XY-overlapping airborne objects, overhanging
    cup-tree branches, and two-tier shelves split cleanly.
    """
    z = pts_w[:, 2]
    z_min = float(z.min())
    z_max = float(z.max())
    z_span = z_max - z_min
    if z_span < 0.045 or len(pts_w) < 2 * int(min_cluster_points):
        return [(pts_w, rgb_u8, cam_indices, False)]

    xy = pts_w[:, :2]
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span_xy = np.maximum(xy_max - xy_min, 1e-4)
    eff_xy = max(0.008, float(xy_cell_m), float(span_xy[0]) / 64.0, float(span_xy[1]) / 64.0)
    eff_z = max(float(z_cell_m), z_span / 64.0)

    ix = np.floor((xy[:, 0] - xy_min[0]) / eff_xy).astype(np.int32)
    iy = np.floor((xy[:, 1] - xy_min[1]) / eff_xy).astype(np.int32)
    iz = np.floor((z - z_min) / eff_z).astype(np.int32)
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    nz = int(iz.max()) + 1
    if nz < 3:
        return [(pts_w, rgb_u8, cam_indices, False)]

    grid_3d = np.zeros((nz, ny, nx), dtype=bool)
    grid_3d[iz, iy, ix] = True
    lbl_3d, n_3d = ndimage.label(grid_3d, structure=np.ones((3, 3, 3), dtype=np.int32))
    if n_3d <= 1:
        return [(pts_w, rgb_u8, cam_indices, False)]

    pt_lbl = lbl_3d[iz, iy, ix]
    counts = np.bincount(pt_lbl)
    valid_ids = [int(cid) for cid in range(1, len(counts)) if int(counts[cid]) >= int(min_cluster_points)]
    if len(valid_ids) <= 1:
        return [(pts_w, rgb_u8, cam_indices, False)]

    valid_ids.sort(key=lambda cid: int(counts[cid]), reverse=True)
    raw_groups: list[list[int]] = [[cid] for cid in valid_ids]
    # Re-merge any sub-components bridged by a solid continuous full-res wall surface in calibrated depth
    if views:
        pts_by_cid = {cid: pts_w[pt_lbl == cid] for cid in valid_ids}
        parent = {cid: cid for cid in valid_ids}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(len(valid_ids)):
            for j in range(i + 1, len(valid_ids)):
                ci, cj = valid_ids[i], valid_ids[j]
                ri, rj = _find(ci), _find(cj)
                if ri == rj:
                    continue
                if _is_vertical_gap_solid_bridge(pts_by_cid[ci], pts_by_cid[cj], views):
                    parent[rj] = ri

        merged_map: dict[int, list[int]] = {}
        for cid in valid_ids:
            merged_map.setdefault(_find(cid), []).append(cid)
        raw_groups = list(merged_map.values())
        if len(raw_groups) <= 1:
            return [(pts_w, rgb_u8, cam_indices, False)]

    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []
    for grp in raw_groups:
        sel = np.isin(pt_lbl, grp) if len(grp) > 1 else (pt_lbl == grp[0])
        parts.append((pts_w[sel], rgb_u8[sel], cam_indices[sel], True))
    return parts



def _normalize_unmerge_mode(value: str | bool | None) -> str:
    if isinstance(value, bool):
        return "always" if value else "off"
    if value is None:
        return "auto"
    norm = str(value).strip().lower()
    if norm in ("off", "none", "false", "0"):
        return "off"
    if norm in ("receptacles", "receptacle"):
        return "receptacles"
    if norm == "auto":
        return "auto"
    if norm in ("always", "true", "1", "on"):
        return "always"
    raise ValueError(
        f"Unsupported unmerge_crowded_clusters={value!r}; expected 'off', 'receptacles', 'auto', 'always', or bool"
    )



def _xy_pca_extents(pts_xy: np.ndarray, *, pad_m: float = 0.004) -> tuple[float, float]:
    if len(pts_xy) < 3:
        return 0.0, 0.0
    centered = pts_xy - pts_xy.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(len(pts_xy))
    _, evecs = np.linalg.eigh(cov)
    proj_min = centered @ evecs[:, 0]
    proj_maj = centered @ evecs[:, 1]
    e_min = float(np.percentile(proj_min, 97) - np.percentile(proj_min, 3)) + pad_m
    e_maj = float(np.percentile(proj_maj, 97) - np.percentile(proj_maj, 3)) + pad_m
    if e_min > e_maj:
        e_min, e_maj = e_maj, e_min
    return e_min, e_maj



def _evaluate_obb_ray_visibility(
    obb: OrientedBox3D,
    views: Sequence[CalibratedViewAdapter],
    *,
    surface_tol_m: float = 0.025,
    free_margin_m: float = 0.022,
    occlude_margin_m: float = 0.018,
) -> tuple[str, dict[str, Any]]:
    """Evaluate calibrated depth-ray visibility for an entity OBB across active cameras.

    Returns ``(status, metrics)`` where ``status`` is one of:
    - ``"observed_free"``: >=1 camera penetrates cleanly behind the OBB with ZERO occluding/present/masked conflicts
    - ``"occluded"``: foreground surface strictly in front of the OBB in >=1 camera (or conflict)
    - ``"masked"``: projected region masked out by robot/invalid depth
    - ``"out_of_fov"``: OBB outside every active camera frustum
    - ``"present"``: surface hit detected at OBB depth
    - ``"unknown"``: multi-view conflict or ambiguous depth evidence
    """
    if not views:
        return "unknown", {"reason": "no_active_views"}

    sample_pts = obb.sample_core_points_world()
    free_cams: list[str] = []
    occluded_cams: list[str] = []
    masked_cams: list[str] = []
    present_cams: list[str] = []
    any_in_fov = False

    for view in views:
        u, v, z_exp = view.project_world_points(sample_pts)
        h, w = view.height, view.width
        in_fov = (z_exp >= view.min_depth_m) & (z_exp <= view.max_depth_m) & (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
        if not np.any(in_fov):
            continue
        any_in_fov = True
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        z_e = z_exp[in_fov]
        val, z_obs_all = view.effective_valid_at(vi, ui)
        fp_free = np.zeros_like(val)
        if view.far_plane_is_free_space:
            unval = ~val
            if np.any(unval):
                fp_free[unval] = view.far_plane_free_at(vi[unval], ui[unval])
        obs_ok = val | fp_free
        if float(np.mean(obs_ok)) < 0.45:
            masked_cams.append(view.camera_id)
            continue
        n_ok = float(int(np.sum(obs_ok)))
        n_occ = 0
        n_pres = 0
        n_free = int(np.sum(fp_free))
        if np.any(val):
            dz = z_obs_all[val] - z_e[val]
            n_occ = int(np.sum(dz < -occlude_margin_m))
            n_pres = int(np.sum(np.abs(dz) <= surface_tol_m))
            n_free += int(np.sum(dz > free_margin_m))
        # Foreground occlusion (strictly closer to camera than OBB front!)
        if (n_occ / n_ok) >= 0.40:
            occluded_cams.append(view.camera_id)
            continue
        # Surface hit near expected OBB
        if (n_pres / n_ok) >= 0.40:
            present_cams.append(view.camera_id)
            continue
        # Clear ray penetrating strictly behind the OBB (observed free!) — require majority core frustum coverage
        if (
            int(np.sum(in_fov)) >= 4
            and bool(in_fov[0])
            and (n_free / n_ok) >= 0.70
            and (n_free / float(len(sample_pts))) >= 0.55
        ):
            free_cams.append(view.camera_id)
            continue
        if int(np.sum(in_fov)) < 4 or not bool(in_fov[0]):
            continue
        occluded_cams.append(view.camera_id)

    info = {
        "free_cameras": free_cams,
        "occluded_cameras": occluded_cams,
        "masked_cameras": masked_cams,
        "present_cameras": present_cams,
    }
    if not any_in_fov:
        return "out_of_fov", info
    if free_cams and (occluded_cams or present_cams or masked_cams):
        return "unknown", {**info, "multi_view_conflict": True}
    if present_cams:
        return "present", info
    if free_cams:
        return "observed_free", info
    if occluded_cams:
        return "occluded", info
    if masked_cams:
        return "masked", info
    return "unknown", info



def _xy_overlap_ratio(a_pts: np.ndarray, b_obb: OrientedBox3D) -> float:
    """Compute fraction of ``a_pts`` projected into XY that fall inside ``b_obb``."""
    if len(a_pts) == 0:
        return 0.0
    sub = a_pts[:: max(1, len(a_pts) // 64)] if len(a_pts) > 64 else a_pts
    c = b_obb.center_array()
    R = b_obb.rotation_matrix()
    rel = sub - c[None, :]
    rel[:, 2] = 0.0
    local = rel @ R
    hx = 0.5 * b_obb.extents_xyz_m[0] + 0.008
    hy = 0.5 * b_obb.extents_xyz_m[1] + 0.008
    inside = (np.abs(local[:, 0]) <= hx) & (np.abs(local[:, 1]) <= hy)
    return float(np.mean(inside))



def _is_underside_gap_observed_free(
    cx: float,
    cy: float,
    z_low: float,
    z_high: float,
    views: Sequence[CalibratedViewAdapter],
    *,
    free_margin_m: float = 0.018,
    min_gap_m: float = 0.036,
) -> bool:
    """Return True when >=1 calibrated depth ray positively penetrates the underside air gap ``[z_low, z_high]``."""
    gap = float(z_high) - float(z_low)
    if gap < float(min_gap_m) or not views:
        return False
    bot_margin = min(0.016, 0.12 * gap)
    top_margin = min(0.020, 0.22 * gap)
    zs = np.linspace(float(z_low) + bot_margin, float(z_high) - top_margin, 6)
    probe = np.column_stack([np.full(6, float(cx)), np.full(6, float(cy)), zs])
    for view in views:
        u, v, z_exp = view.project_world_points(probe)
        h, w = view.height, view.width
        in_fov = (z_exp >= view.min_depth_m) & (z_exp <= view.max_depth_m) & (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
        if not np.any(in_fov):
            continue
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        val, z_obs_all = view.effective_valid_at(vi, ui)
        carved = 0
        if np.any(val):
            z_obs = z_obs_all[val]
            z_e = z_exp[in_fov][val]
            carved += int(np.sum((z_obs - z_e) > free_margin_m))
        if view.far_plane_is_free_space:
            unval = ~val
            if np.any(unval):
                carved += int(np.sum(view.far_plane_free_at(vi[unval], ui[unval])))
        if carved >= 2 or (gap < 0.065 and carved >= 1):
            return True
    return False



def _min_surface_distance_m(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return float("inf")
    sa = pts_a[np.linspace(0, len(pts_a) - 1, 48, dtype=np.intp)] if len(pts_a) > 48 else pts_a
    sb = pts_b[np.linspace(0, len(pts_b) - 1, 48, dtype=np.intp)] if len(pts_b) > 48 else pts_b
    d = np.linalg.norm(sa[:, None, :] - sb[None, :, :], axis=-1)
    return float(d.min())



def _is_anonymous_entity_id(entity_id: str) -> bool:
    for pfx in ("obj_", "res_"):
        if entity_id.startswith(pfx) and entity_id[len(pfx):].isdigit():
            return True
    return False



def _project_obb_bboxes_by_cam(
    obb: OrientedBox3D,
    pts_w: np.ndarray | None,
    views: Sequence[CalibratedViewAdapter],
    observing_camera_ids: Sequence[str],
) -> dict[str, tuple[int, int, int, int]]:
    """Project an entity's 3D OBB into every calibrated view where it is unoccluded and in-FOV.

    Returns ``{camera_id: (x0, y0, x1, y1)}`` clamped strictly to ``[0, W-1] x [0, H-1]``.
    """
    if not views:
        return {}
    c = obb.center_array()
    ext = obb.extents_array()
    R = obb.rotation_matrix()
    corners_w = (_OBB_UNIT_CORNERS * ext[None, :]) @ R.T + c[None, :]
    core_w = obb.sample_core_points_world()
    obs_set = {str(cid) for cid in observing_camera_ids}
    occ_tol = max(0.035, 0.55 * float(np.max(ext)))
    out: dict[str, tuple[int, int, int, int]] = {}

    for view in views:
        h, w = view.height, view.width
        if h <= 1 or w <= 1:
            continue
        is_obs_cam = str(view.camera_id) in obs_set
        if not is_obs_cam:
            # Verify the entity is genuinely unoccluded in this camera before emitting a 2D crop box
            uc, vc, zc = view.project_world_points(core_w)
            in_c = (zc >= view.min_depth_m) & (zc <= view.max_depth_m) & (uc >= 0.0) & (uc < w) & (vc >= 0.0) & (vc < h)
            if int(np.sum(in_c)) < 2:
                continue
            ui = np.clip(np.rint(uc[in_c]).astype(np.int32), 0, w - 1)
            vi = np.clip(np.rint(vc[in_c]).astype(np.int32), 0, h - 1)
            val_c, z_obs = view.effective_valid_at(vi, ui)
            if int(np.sum(val_c)) < 2:
                continue
            z_e = zc[in_c][val_c]
            z_o = z_obs[val_c]
            # Exclude cameras where an occluder sits strictly in front OR rays pass strictly behind
            unoccluded = np.abs(z_o - z_e) <= occ_tol
            if int(np.sum(unoccluded)) < 1:
                continue

        u, v, z = view.project_world_points(corners_w)
        front = np.isfinite(z) & (z > 1e-3) & np.isfinite(u) & np.isfinite(v)
        if int(np.sum(front)) < 2:
            if pts_w is not None and len(pts_w) >= 2:
                sub = pts_w[np.linspace(0, len(pts_w) - 1, 32, dtype=np.intp)] if len(pts_w) > 32 else pts_w
                u, v, z = view.project_world_points(sub)
                front = np.isfinite(z) & (z > 1e-3) & np.isfinite(u) & np.isfinite(v)
            if int(np.sum(front)) < 2:
                continue

        u_f = u[front]
        v_f = v[front]
        u_min, u_max = float(np.min(u_f)), float(np.max(u_f))
        v_min, v_max = float(np.min(v_f)), float(np.max(v_f))
        if u_max < 0.0 or u_min >= float(w) or v_max < 0.0 or v_min >= float(h):
            continue
        x0 = max(0, min(w - 1, int(math.floor(u_min))))
        y0 = max(0, min(h - 1, int(math.floor(v_min))))
        x1 = max(0, min(w - 1, int(math.ceil(u_max))))
        y1 = max(0, min(h - 1, int(math.ceil(v_max))))
        if (x1 - x0) < 2 or (y1 - y0) < 2:
            continue
        out[str(view.camera_id)] = (x0, y0, x1, y1)
    return out



def _points_in_polygon_2d(pts_xy: np.ndarray, poly_xy: Sequence[tuple[float, float]]) -> np.ndarray:
    """Vectorized 2D ray-casting point-in-polygon check (pure numpy, zero external deps)."""
    n_pts = len(pts_xy)
    if n_pts == 0 or len(poly_xy) < 3:
        return np.zeros((n_pts,), dtype=bool)
    px = pts_xy[:, 0]
    py = pts_xy[:, 1]
    inside = np.zeros((n_pts,), dtype=bool)
    n_v = len(poly_xy)
    j = n_v - 1
    for i in range(n_v):
        xi, yi = float(poly_xy[i][0]), float(poly_xy[i][1])
        xj, yj = float(poly_xy[j][0]), float(poly_xy[j][1])
        cond = (yi > py) != (yj > py)
        denom = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
        x_int = (xj - xi) * (py - yi) / denom + xi
        inside ^= cond & (px < x_int)
        j = i
    return inside



def _min_dist_to_polygon_edges_2d(pts_xy: np.ndarray, poly_xy: Sequence[tuple[float, float]]) -> np.ndarray:
    """Vectorized minimum Euclidean distance from 2D points to any polygon edge."""
    n_pts = len(pts_xy)
    if n_pts == 0 or len(poly_xy) < 3:
        return np.full((n_pts,), float("inf"), dtype=np.float64)
    min_d2 = np.full((n_pts,), float("inf"), dtype=np.float64)
    n_v = len(poly_xy)
    for i in range(n_v):
        ax, ay = float(poly_xy[i][0]), float(poly_xy[i][1])
        bx, by = float(poly_xy[(i + 1) % n_v][0]), float(poly_xy[(i + 1) % n_v][1])
        ex, ey = bx - ax, by - ay
        elen2 = ex * ex + ey * ey
        dx = pts_xy[:, 0] - ax
        dy = pts_xy[:, 1] - ay
        if elen2 <= 1e-12:
            d2 = dx * dx + dy * dy
        else:
            t = np.clip((dx * ex + dy * ey) / elen2, 0.0, 1.0)
            cx = dx - t * ex
            cy = dy - t * ey
            d2 = cx * cx + cy * cy
        min_d2 = np.minimum(min_d2, d2)
    return np.sqrt(min_d2)



def _points_in_receptacle_xy(
    pts_xy: np.ndarray,
    bounds_xy: tuple[float, float, float, float],
    polygon_xy: Sequence[tuple[float, float]] | None = None,
    *,
    pad_m: float = 0.0,
) -> np.ndarray:
    """Test whether 2D world points fall inside a receptacle's AABB or exact 2D polygon (with +/- pad_m)."""
    n_pts = len(pts_xy)
    if n_pts == 0:
        return np.zeros((0,), dtype=bool)
    x0, x1, y0, y1 = (float(v) for v in bounds_xy)
    eff_x0, eff_x1 = x0 - float(pad_m), x1 + float(pad_m)
    eff_y0, eff_y1 = y0 - float(pad_m), y1 + float(pad_m)
    if eff_x1 <= eff_x0 or eff_y1 <= eff_y0:
        return np.zeros((n_pts,), dtype=bool)
    in_box = (
        (pts_xy[:, 0] >= eff_x0)
        & (pts_xy[:, 0] <= eff_x1)
        & (pts_xy[:, 1] >= eff_y0)
        & (pts_xy[:, 1] <= eff_y1)
    )
    if not polygon_xy or len(polygon_xy) < 3 or not np.any(in_box):
        return in_box
    idx = np.flatnonzero(in_box)
    sub_xy = pts_xy[idx]
    in_poly = _points_in_polygon_2d(sub_xy, polygon_xy)
    if pad_m < -1e-6:
        d_edge = _min_dist_to_polygon_edges_2d(sub_xy, polygon_xy)
        in_poly = in_poly & (d_edge >= abs(float(pad_m)))
    elif pad_m > 1e-6:
        d_edge = _min_dist_to_polygon_edges_2d(sub_xy, polygon_xy)
        in_poly = in_poly | (d_edge <= float(pad_m))
    out = np.zeros((n_pts,), dtype=bool)
    out[idx[in_poly]] = True
    return out



def _is_cluster_receptacle_body(rc: Mapping[str, Any], reg: Mapping[str, Any]) -> bool:
    """Return True if a masked cluster represents the registered receptacle body itself (plate/towel/bin)."""
    hint = rc.get("entity_id_hint")
    if hint is not None and str(hint).strip() == str(reg["receptacle_id"]):
        return True
    pts = rc.get("pts_w")
    if pts is None or len(pts) < 4:
        return False
    ox0, ox1, oy0, oy1 = reg["outer_bounds_xy_m"]
    reg_area = max(1e-6, (ox1 - ox0) * (oy1 - oy0))
    px0, px1 = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    py0, py1 = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    ix = max(0.0, min(px1, ox1) - max(px0, ox0))
    iy = max(0.0, min(py1, oy1) - max(py0, oy0))
    cov = (ix * iy) / reg_area
    if cov < 0.50:
        return False
    if str(reg.get("mode", "surface")) == "container":
        return True
    z_p90 = float(np.percentile(pts[:, 2], 90.0))
    return z_p90 <= float(reg["floor_z_m"]) + 0.012


def _resolve_swept_goal_exclusion(
    goal_wp_xyz: np.ndarray,
    *,
    exclude_goal_radius_m: float = 0.0,
    exclude_target_xyz_m: Sequence[float] | None = None,
    entity_states_3d: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, float, list[str]]:
    """Validate and resolve terminal grasp-target exclusion center, radius, and overlapping compact entity IDs (es-7x6)."""
    ex_r = float(exclude_goal_radius_m)
    if not math.isfinite(ex_r) or ex_r < 0.0:
        raise ValueError("exclude_goal_radius_m must be finite and non-negative")
    if exclude_target_xyz_m is not None:
        tgt = np.asarray(exclude_target_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(tgt).all():
            raise ValueError("exclude_target_xyz_m must contain finite 3D coordinates")
    else:
        tgt = np.asarray(goal_wp_xyz, dtype=np.float64).reshape(3).copy()
    goal_eids: list[str] = []
    if ex_r > 0.0 and entity_states_3d:
        for eid, st in entity_states_3d.items():
            if not hasattr(st, "obb") or st.obb is None:
                continue
            ext = st.obb.extents_array()
            if float(np.max(ext)) > max(0.35, 3.0 * ex_r):
                continue
            c = st.obb.center_array()
            if float(np.linalg.norm(c - tgt)) <= ex_r + 0.5 * float(np.linalg.norm(ext)):
                goal_eids.append(str(eid))
    return tgt, ex_r, goal_eids


def _classify_swept_collision_phase(
    first_collision_xyz: tuple[float, float, float] | None,
    first_collision_seg: int | None,
    first_collision_dist: float | None,
    *,
    goal_ref_xyz: np.ndarray,
    total_length_m: float,
    num_segments: int,
    exclude_goal_radius_m: float,
    max_capsule_radius_m: float,
) -> tuple[str | None, float | None]:
    """Classify a swept collision as ``'transit'`` vs ``'terminal_target'`` with exact ``distance_to_goal_m`` (es-7x6)."""
    if first_collision_seg is None or first_collision_xyz is None:
        return None, None
    c_arr = np.asarray(first_collision_xyz, dtype=np.float64).reshape(3)
    dist_goal = float(np.linalg.norm(c_arr - goal_ref_xyz))
    rem_path = max(0.0, float(total_length_m) - float(first_collision_dist or 0.0))
    term_r = max(0.065, float(exclude_goal_radius_m) + 0.025, float(max_capsule_radius_m) + 0.035)
    is_final_leg = (int(first_collision_seg) == max(0, int(num_segments) - 1)) or (rem_path <= max(0.08, term_r + 0.02))
    phase = "terminal_target" if (is_final_leg and dist_goal <= term_r) else "transit"
    return phase, dist_goal





def depth_consistent_mask_projection(source_view, source_mask, peer_view):
    """Return observed peer image indices of source surface samples visible at matching depth."""
    points, _, _, _ = _backproject_view_points_with_rc(source_view, stride=1, pixel_mask=source_mask)
    u, v, z = peer_view.project_world_points(points)
    x, y = np.rint(u).astype(int), np.rint(v).astype(int)
    h, w = peer_view.depth_m.shape
    valid = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x[valid], y[valid]
    matched = peer_view.effective_valid_mask()[y, x] & (np.abs(peer_view.depth_m[y, x]-z[valid]) <= .003)
    return y[matched], x[matched], len(points)
