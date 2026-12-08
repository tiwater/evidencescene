"""2D polygon insets, 3D capsule/ray distance, heightfield builders, and RGB-D entity/region reconstruction."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.types import (
    EntityGeometry3D,
    SurfaceCluster3D,
    WorkspaceRegion3D,
)
from evidencescene.volumetric.precision_mating import _otsu_bimodal_depth_split


def _polygon_signed_area_xy(poly: Sequence[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    return 0.5 * area2



def _normalize_polygon_xy(polygon_xy_m: Sequence[Sequence[float]]) -> tuple[tuple[float, float], ...]:
    """Validate and normalize a 2D XY polygon into CCW vertex order with >= 3 finite vertices."""
    raw: list[tuple[float, float]] = []
    for pt in polygon_xy_m:
        if len(pt) < 2:
            raise ValueError("polygon_xy_m vertices must each contain at least (x, y)")
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("polygon_xy_m must contain finite (x, y) coordinates")
        if raw and math.hypot(x - raw[-1][0], y - raw[-1][1]) <= 1e-9:
            continue
        raw.append((x, y))
    if len(raw) >= 2 and math.hypot(raw[0][0] - raw[-1][0], raw[0][1] - raw[-1][1]) <= 1e-9:
        raw.pop()
    if len(raw) < 3:
        raise ValueError("polygon_xy_m requires at least 3 distinct (x, y) vertices")
    area = _polygon_signed_area_xy(raw)
    if abs(area) < 1e-6:
        raise ValueError("polygon_xy_m has degenerate zero area")
    if area < 0.0:
        raw.reverse()
    return tuple((round(p[0], 5), round(p[1], 5)) for p in raw)



def _convex_hull_2d_ccw(pts_xy: np.ndarray) -> tuple[tuple[float, float], ...] | None:
    """Fast pure-NumPy 2D convex hull (Andrew's monotone chain) returning CCW vertices."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return None
    # Quantize to 1 mm unique grid and keep per-column min/max y (exact hull pre-reduction in < 0.5 ms)
    q = np.round(pts * 1000.0).astype(np.int64)
    q_u = np.unique(q, axis=0)
    if len(q_u) < 3:
        return None
    # Group by unique quantized x (q_u is already lexicographically sorted by (x, y)!)
    xs_q = q_u[:, 0]
    first_mask = np.empty(len(q_u), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = xs_q[1:] != xs_q[:-1]
    last_mask = np.empty(len(q_u), dtype=bool)
    last_mask[-1] = True
    last_mask[:-1] = xs_q[:-1] != xs_q[1:]
    ext_q = q_u[first_mask | last_mask]
    pts_s = [(float(p[0]) * 1e-3, float(p[1]) * 1e-3) for p in ext_q]
    if len(pts_s) < 3:
        return None

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts_s:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts_s):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3 or abs(_polygon_signed_area_xy(hull)) < 1e-5:
        return None
    return tuple((round(p[0], 5), round(p[1], 5)) for p in hull)



def _polygon_centroid_xy(poly_ccw: Sequence[tuple[float, float]]) -> tuple[float, float]:
    n = len(poly_ccw)
    if n == 0:
        return (0.0, 0.0)
    area = _polygon_signed_area_xy(poly_ccw)
    if abs(area) < 1e-9:
        return (
            float(sum(p[0] for p in poly_ccw) / n),
            float(sum(p[1] for p in poly_ccw) / n),
        )
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = poly_ccw[i]
        x1, y1 = poly_ccw[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
    inv = 1.0 / (6.0 * area)
    return (round(cx * inv, 5), round(cy * inv, 5))



def _is_convex_ccw_polygon(poly_ccw: Sequence[tuple[float, float]]) -> bool:
    n = len(poly_ccw)
    if n < 3:
        return False
    for i in range(n):
        ax, ay = poly_ccw[i]
        bx, by = poly_ccw[(i + 1) % n]
        cx, cy = poly_ccw[(i + 2) % n]
        if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) < -1e-9:
            return False
    return True



def _inward_inset_polygon_xy(
    poly_ccw: Sequence[tuple[float, float]],
    inset_m: float,
) -> tuple[tuple[float, float], ...] | None:
    """Shrink a 2D CCW polygon inward by ``inset_m`` (exact half-plane clipping for convex polygons)."""
    d = float(inset_m)
    if d <= 1e-6:
        return tuple((round(float(p[0]), 5), round(float(p[1]), 5)) for p in poly_ccw)
    n = len(poly_ccw)
    if n < 3:
        return None
    if _is_convex_ccw_polygon(poly_ccw):
        clipped: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in poly_ccw]
        for i in range(n):
            ax, ay = poly_ccw[i]
            bx, by = poly_ccw[(i + 1) % n]
            ex, ey = bx - ax, by - ay
            elen = math.hypot(ex, ey)
            if elen <= 1e-9:
                continue
            # Inward unit normal for CCW edge A -> B
            nx_e, ny_e = -ey / elen, ex / elen
            rhs = nx_e * ax + ny_e * ay + d
            if not clipped:
                return None
            out_poly: list[tuple[float, float]] = []
            m = len(clipped)
            for j in range(m):
                p0 = clipped[j]
                p1 = clipped[(j + 1) % m]
                v0 = nx_e * p0[0] + ny_e * p0[1] - rhs
                v1 = nx_e * p1[0] + ny_e * p1[1] - rhs
                in0 = v0 >= -1e-9
                in1 = v1 >= -1e-9
                if in0 and in1:
                    out_poly.append(p1)
                elif in0 and not in1:
                    denom = v0 - v1
                    if abs(denom) > 1e-12:
                        t = v0 / denom
                        out_poly.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
                elif not in0 and in1:
                    denom = v0 - v1
                    if abs(denom) > 1e-12:
                        t = v0 / denom
                        out_poly.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
                    out_poly.append(p1)
            clipped = out_poly
            if len(clipped) < 3:
                return None
        dedup: list[tuple[float, float]] = []
        for p in clipped:
            if dedup and math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) <= 1e-6:
                continue
            dedup.append(p)
        if len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) <= 1e-6:
            dedup.pop()
        if len(dedup) < 3 or _polygon_signed_area_xy(dedup) < 1e-5:
            return None
        return tuple((round(p[0], 5), round(p[1], 5)) for p in dedup)

    # Non-convex fallback: inward vertex bisector offset clamped toward centroid
    cx, cy = _polygon_centroid_xy(poly_ccw)
    out_nc: list[tuple[float, float]] = []
    for i in range(n):
        p_prev = poly_ccw[(i - 1) % n]
        p_curr = poly_ccw[i]
        p_next = poly_ccw[(i + 1) % n]
        e1x, e1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        e2x, e2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1, l2 = math.hypot(e1x, e1y), math.hypot(e2x, e2y)
        if l1 <= 1e-9 or l2 <= 1e-9:
            out_nc.append(p_curr)
            continue
        n1x, n1y = -e1y / l1, e1x / l1
        n2x, n2y = -e2y / l2, e2x / l2
        bx, by = n1x + n2x, n1y + n2y
        bn = math.hypot(bx, by)
        if bn > 1e-6:
            denom = max(0.4, 1.0 + n1x * n2x + n1y * n2y)
            # Exact inward miter offset: v = d * b / (1 + n1·n2), clamped so |v| <= 2.2 * d
            step_b = min(d / denom, (2.2 * d) / bn)
            out_nc.append((round(p_curr[0] + step_b * bx, 5), round(p_curr[1] + step_b * by, 5)))
        else:
            vx, vy = cx - p_curr[0], cy - p_curr[1]
            vn = max(1e-6, math.hypot(vx, vy))
            step = min(d, 0.45 * vn)
            out_nc.append((round(p_curr[0] + step * (vx / vn), 5), round(p_curr[1] + step * (vy / vn), 5)))
    if len(out_nc) < 3 or _polygon_signed_area_xy(out_nc) < 1e-5:
        return None
    return tuple(out_nc)



def _points_in_polygon_and_edge_dist(
    pts_xy: np.ndarray,
    poly_xy: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact point-in-polygon mask and minimum Euclidean distance to polygon edges."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    n_pts = len(pts)
    if n_pts == 0:
        return np.zeros((0,), dtype=bool), np.zeros((0,), dtype=np.float64)
    poly = np.asarray(poly_xy, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return np.zeros((n_pts,), dtype=bool), np.zeros((n_pts,), dtype=np.float64)
    a = poly
    b = np.roll(poly, -1, axis=0)
    ax = a[None, :, 0]
    ay = a[None, :, 1]
    bx = b[None, :, 0]
    by = b[None, :, 1]
    ab_x = bx - ax
    ab_y = by - ay
    ab_len2 = np.maximum(ab_x * ab_x + ab_y * ab_y, 1e-18)
    dy_e = by - ay
    safe_dy = np.where(np.abs(dy_e) > 1e-12, dy_e, 1e-12)

    inside = np.empty((n_pts,), dtype=bool)
    min_edge_dist = np.empty((n_pts,), dtype=np.float64)
    chunk_sz = 2048
    for s_i in range(0, n_pts, chunk_sz):
        e_i = min(n_pts, s_i + chunk_sz)
        px = pts[s_i:e_i, 0:1]
        py = pts[s_i:e_i, 1:2]
        t = np.clip(((px - ax) * ab_x + (py - ay) * ab_y) / ab_len2, 0.0, 1.0)
        dx = px - (ax + t * ab_x)
        dy = py - (ay + t * ab_y)
        d_min = np.sqrt(np.min(dx * dx + dy * dy, axis=1))
        cond = (ay > py) != (by > py)
        x_int = ax + (py - ay) * (bx - ax) / safe_dy
        min_edge_dist[s_i:e_i] = d_min
        inside[s_i:e_i] = ((np.sum(cond & (px < x_int), axis=1) % 2) == 1) | (d_min <= 1e-7)
    return inside, min_edge_dist



def _ray_segments_min_dist_to_capsule(
    cam_origin_w: np.ndarray,
    target_pts_w: np.ndarray,
    cap_a: np.ndarray,
    cap_b: np.ndarray,
) -> np.ndarray:
    """Vectorized exact 3D minimum distance from rays ``[cam_origin_w, target_pts_w[i]]`` to segment ``[cap_a, cap_b]``."""
    o = np.asarray(cam_origin_w, dtype=np.float64).reshape(3)
    q = np.asarray(target_pts_w, dtype=np.float64).reshape(-1, 3)
    pa = np.asarray(cap_a, dtype=np.float64).reshape(3)
    pb = np.asarray(cap_b, dtype=np.float64).reshape(3)
    n = len(q)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    u = q - o[None, :]  # (N, 3)
    v = pb - pa  # (3,)
    w = o - pa  # (3,)
    a = np.sum(u * u, axis=1)  # (N,)
    b = u @ v  # (N,)
    c = float(np.dot(v, v))
    d = u @ w  # (N,)
    e = float(np.dot(v, w))
    if c <= 1e-12:
        s = np.clip(-d / np.maximum(a, 1e-12), 0.0, 1.0)
        diff = w[None, :] + s[:, None] * u
        return np.linalg.norm(diff, axis=1)

    denom = a * c - b * b
    parallel = denom < 1e-12
    s_n = np.where(parallel, 0.0, b * e - c * d)
    s_d = np.where(parallel, 1.0, denom)
    t_n = np.where(parallel, e, a * e - b * d)
    t_d = np.where(parallel, c, denom)

    # Clamp s to [0, 1]
    s_neg = s_n < 0.0
    s_n = np.where(s_neg, 0.0, s_n)
    t_n = np.where(s_neg, e, t_n)
    t_d = np.where(s_neg, c, t_d)

    s_gt = s_n > s_d
    s_n = np.where(s_gt, s_d, s_n)
    t_n = np.where(s_gt, e + b, t_n)
    t_d = np.where(s_gt, c, t_d)

    # Clamp t to [0, 1] and recompute s on clamped edge
    t_neg = t_n < 0.0
    t_n = np.where(t_neg, 0.0, t_n)
    s_n = np.where(t_neg, np.where(-d < 0.0, 0.0, np.where(-d > a, s_d, -d)), s_n)
    s_d = np.where(t_neg, np.where((-d >= 0.0) & (-d <= a), a, s_d), s_d)

    t_gt = t_n > t_d
    t_n = np.where(t_gt, t_d, t_n)
    nd_b = -d + b
    s_n = np.where(t_gt, np.where(nd_b < 0.0, 0.0, np.where(nd_b > a, s_d, nd_b)), s_n)
    s_d = np.where(t_gt, np.where((nd_b >= 0.0) & (nd_b <= a), a, s_d), s_d)

    sc = np.where(np.abs(s_n) < 1e-12, 0.0, s_n / np.maximum(s_d, 1e-12))
    tc = np.where(np.abs(t_n) < 1e-12, 0.0, t_n / np.maximum(t_d, 1e-12))
    sc = np.clip(sc, 0.0, 1.0)
    tc = np.clip(tc, 0.0, 1.0)
    diff = w[None, :] + sc[:, None] * u - tc[:, None] * v[None, :]
    return np.linalg.norm(diff, axis=1)



def compute_lab_signature(rgb_pixels: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, ...]]:
    """Compute mean CIE-Lab color and normalized 3x8-bin histogram."""
    if len(rgb_pixels) == 0:
        return (0.0, 128.0, 128.0), tuple([0.0] * 24)
    lab = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2Lab).reshape(-1, 3).astype(np.float64)
    mean_lab = (float(lab[:, 0].mean()), float(lab[:, 1].mean()), float(lab[:, 2].mean()))
    hists: list[float] = []
    for ch in range(3):
        h, _ = np.histogram(lab[:, ch], bins=8, range=(0.0, 256.0))
        h = h.astype(np.float64)
        s = float(h.sum())
        if s > 0:
            h /= s
        hists.extend(float(v) for v in h)
    return mean_lab, tuple(hists)



def lab_appearance_similarity(
    mean_a: tuple[float, float, float],
    hist_a: tuple[float, ...],
    mean_b: tuple[float, float, float],
    hist_b: tuple[float, ...],
) -> float:
    """Bounded [0, 1] appearance similarity weighting chroma over luminance for shadow tolerance."""
    ha = np.asarray(hist_a, dtype=np.float64)
    hb = np.asarray(hist_b, dtype=np.float64)
    inter = float(np.minimum(ha, hb).sum()) / 3.0
    da = np.asarray(mean_a, dtype=np.float64)
    db = np.asarray(mean_b, dtype=np.float64)
    chroma_dist = float(np.linalg.norm(da[1:] - db[1:]))
    lum_dist = abs(float(da[0] - db[0]))
    color_score = float(np.exp(-((chroma_dist / 28.0) ** 2 + (lum_dist / 65.0) ** 2)))
    return float(np.clip(0.55 * inter + 0.45 * color_score, 0.0, 1.0))



def _relocation_appearance_similarity(
    mean_a: tuple[float, float, float],
    hist_a: tuple[float, ...],
    mean_b: tuple[float, float, float],
    hist_b: tuple[float, ...],
) -> float:
    """Shadow-tolerant CIE-Lab appearance similarity for cross-location relocation verification.

    Preserves strict rejection of foreign hues, colored-vs-gray tabletops, and extreme
    white/black luminance flips while tolerating physical shading/dark-tray attenuation
    (where RGB scales multiplicatively so Lab lightness L and chroma magnitude shrink
    together while hue angle and C/L saturation ratio stay invariant).
    """
    base_sim = lab_appearance_similarity(mean_a, hist_a, mean_b, hist_b)
    da = np.asarray(mean_a, dtype=np.float64)
    db = np.asarray(mean_b, dtype=np.float64)
    lum_dist = abs(float(da[0] - db[0]))
    if lum_dist > 115.0:
        return base_sim
    best = base_sim

    # 1. Chromatic illumination-invariant hue + saturation-ratio match (handles dark-tray shadows)
    ab_a = da[1:] - 128.0
    ab_b = db[1:] - 128.0
    c_a = float(np.linalg.norm(ab_a))
    c_b = float(np.linalg.norm(ab_b))
    if c_a >= 10.0 and c_b >= 8.0:
        cos_hue = float(np.dot(ab_a, ab_b) / (c_a * c_b))
        sat_a = c_a / max(float(da[0]), 20.0)
        sat_b = c_b / max(float(db[0]), 20.0)
        sat_ratio = min(sat_a, sat_b) / max(sat_a, sat_b, 1e-6)
        if cos_hue >= 0.92 and sat_ratio >= 0.55:
            illum_sim = float(
                np.clip(
                    0.55 * cos_hue + 0.30 * sat_ratio + 0.15 * math.exp(-((lum_dist / 130.0) ** 2)),
                    0.0,
                    1.0,
                )
            )
            best = max(best, illum_sim)

    # 2. Low-saturation / neutral object shadow tolerance (requires tight chroma & moderate L shift)
    chroma_dist = float(np.linalg.norm(da[1:] - db[1:]))
    if chroma_dist <= 18.0 and lum_dist <= 95.0:
        ha = np.asarray(hist_a, dtype=np.float64)
        hb = np.asarray(hist_b, dtype=np.float64)
        if len(ha) >= 24 and len(hb) >= 24:
            inter_ab = float(np.minimum(ha[8:24], hb[8:24]).sum()) / 2.0
        else:
            inter_ab = float(np.minimum(ha, hb).sum()) / 3.0
        if inter_ab >= 0.65:
            chroma_score = float(math.exp(-((chroma_dist / 24.0) ** 2 + (lum_dist / 135.0) ** 2)))
            shadow_sim = float(np.clip(0.50 * inter_ab + 0.50 * chroma_score, 0.0, 1.0))
            best = max(best, shadow_sim)

    return best



def estimate_support_plane_z(
    world_pts: np.ndarray,
    *,
    workspace_xy: tuple[float, float, float, float] | None = None,
    open_backdrop: bool = False,
) -> float:
    """Estimate the dominant horizontal supporting plane height in world Z."""
    pts = world_pts.reshape(-1, 3)
    m = np.isfinite(pts).all(axis=1)
    if workspace_xy is not None:
        x0, x1, y0, y1 = workspace_xy
        m &= (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    if not m.any():
        valid = np.isfinite(pts[:, 2])
        return float(np.median(pts[valid, 2])) if valid.any() else 0.0
    if open_backdrop:
        from evidencescene.volumetric.geometry_ops import _detect_support_planes

        z_ob, _ = _detect_support_planes(pts[m], open_backdrop=True)
        return float(z_ob)
    zs = pts[m, 2]
    lo, hi = float(np.percentile(zs, 2)), float(np.percentile(zs, 95))
    if hi - lo < 0.01:
        return float(np.median(zs))
    bins = max(8, int(np.ceil((hi - lo) / 0.005)))
    counts, edges = np.histogram(zs, bins=bins, range=(lo, hi))
    peak = int(np.argmax(counts))
    band = (zs >= edges[peak] - 0.008) & (zs <= edges[peak + 1] + 0.008)
    return float(np.median(zs[band])) if band.any() else float(np.median(zs))



def infer_workspace_bounds_xy(
    views: Mapping[str, CalibratedCameraObservation],
    *,
    anchor_xy: tuple[float, float] | None = None,
    half_extent_m: float = 0.50,
) -> tuple[float, float, float, float]:
    """Derive a finite XY workspace box from calibrated observations without hardcoded scene coords."""
    if anchor_xy is not None:
        return (
            float(anchor_xy[0] - half_extent_m),
            float(anchor_xy[0] + half_extent_m),
            float(anchor_xy[1] - half_extent_m),
            float(anchor_xy[1] + half_extent_m),
        )
    xs_all: list[np.ndarray] = []
    ys_all: list[np.ndarray] = []
    for v in views.values():
        pw = v.depth_to_world()
        val = v.effective_valid_mask()
        if val.any():
            pts = pw[val]
            xs_all.append(pts[:, 0])
            ys_all.append(pts[:, 1])
    if not xs_all:
        return (-half_extent_m, half_extent_m, -half_extent_m, half_extent_m)
    xs = np.concatenate(xs_all)
    ys = np.concatenate(ys_all)
    # Trim far background outliers (5th..95th percentiles)
    x0, x1 = float(np.percentile(xs, 8)), float(np.percentile(xs, 92))
    y0, y1 = float(np.percentile(ys, 8)), float(np.percentile(ys, 92))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx = min(max(0.35, 0.5 * (x1 - x0)), 0.75)
    hy = min(max(0.35, 0.5 * (y1 - y0)), 0.75)
    return (cx - hx, cx + hx, cy - hy, cy + hy)



def build_world_heightfield(
    views: Sequence[CalibratedCameraObservation],
    *,
    bounds_xy_m: tuple[float, float, float, float],
    z_min_m: float,
    z_max_m: float,
    pitch_m: float = 0.005,
    pixel_masks_by_camera: Mapping[str, np.ndarray] | None = None,
    robot_link_capsules_world: Sequence[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse multi-view calibrated RGB-D observations into a world-frame 2.5D max-Z heightfield.

    When ``pixel_masks_by_camera`` is provided, only views present in the mapping contribute
    and only pixels where the per-camera boolean mask is True are projected. When
    ``robot_link_capsules_world`` is provided, points falling inside the robot link capsules
    are stripped before heightfield aggregation.
    Returns ``(z_max_grid, observed_mask)`` of shape ``(nx, ny)``.
    """
    x0, x1, y0, y1 = bounds_xy_m
    nx = max(4, int(np.ceil((x1 - x0) / pitch_m)))
    ny = max(4, int(np.ceil((y1 - y0) / pitch_m)))
    zmax = np.full((nx, ny), -np.inf, dtype=np.float64)
    obs = np.zeros((nx, ny), dtype=bool)
    x_hi = x0 + nx * pitch_m
    y_hi = y0 + ny * pitch_m
    box_3d = (float(x0), float(x_hi), float(y0), float(y_hi), float(z_min_m), float(z_max_m))
    norm_caps = None
    if robot_link_capsules_world:
        from evidencescene.volumetric.clearance_primitives import (
            mask_points_in_world_capsules,
            normalize_world_capsules,
        )

        norm_caps = normalize_world_capsules(robot_link_capsules_world)
    for view in views:
        mask_full: np.ndarray | None = None
        if pixel_masks_by_camera is not None:
            cam_mask = pixel_masks_by_camera.get(view.camera_id)
            if cam_mask is None:
                continue
            m_bool = np.asarray(cam_mask, dtype=bool)
            if m_bool.shape != view.depth_m.shape:
                raise ValueError(
                    f"entity_mask_by_camera[{view.camera_id!r}] shape {m_bool.shape} mismatches depth shape {view.depth_m.shape}"
                )
            mask_full = m_bool
        roi = view.project_aabb_to_pixel_roi(box_3d, pad_px=3)
        if roi is None:
            continue
        v0, v1, u0, u1 = roi
        m_roi = mask_full[v0:v1, u0:u1] if mask_full is not None else None
        roi_area = (v1 - v0) * (u1 - u0)
        # Safe oversampling stride: only stride=2 when ROI is large AND pixel footprint <= 0.45*pitch_m
        # (so every heightfield cell still receives multiple physical depth samples with zero cell gaps).
        st = 1
        if roi_area > 24000 and mask_full is None:
            fx_h, fy_h, _, _ = view.intrinsics_tuple
            vc, uc = (v0 + v1) // 2, (u0 + u1) // 2
            zc_est = float(view.depth_m[vc, uc])
            if not (math.isfinite(zc_est) and view.min_depth_m <= zc_est <= view.max_depth_m):
                zc_est = float(np.linalg.norm(np.asarray(view.camera_position_m) - np.array([0.5 * (x0 + x_hi), 0.5 * (y0 + y_hi), 0.5 * (z_min_m + z_max_m)])))
            px_m = zc_est / max(min(fx_h, fy_h), 1.0)
            if px_m <= 0.45 * float(pitch_m):
                st = 2
        pts, _, _ = view.backproject_roi(v0, v1, u0, u1, mask_roi=m_roi, stride=st)
        if len(pts) == 0:
            continue
        in_box = (
            (pts[:, 0] >= x0)
            & (pts[:, 0] < x_hi)
            & (pts[:, 1] >= y0)
            & (pts[:, 1] < y_hi)
            & (pts[:, 2] >= z_min_m)
            & (pts[:, 2] <= z_max_m)
        )
        if not in_box.any():
            continue
        p = pts[in_box]
        if norm_caps:
            in_rob = mask_points_in_world_capsules(p, norm_caps, pad_m=0.008)
            if np.any(in_rob):
                p = p[~in_rob]
                if len(p) == 0:
                    continue
        ix = np.clip(((p[:, 0] - x0) / pitch_m).astype(int), 0, nx - 1)
        iy = np.clip(((p[:, 1] - y0) / pitch_m).astype(int), 0, ny - 1)
        np.maximum.at(zmax, (ix, iy), p[:, 2])
        obs[ix, iy] = True
    return zmax, obs



def reconstruct_region_from_rgbd(
    view: CalibratedCameraObservation,
    source_obs: SupportingObservation,
    *,
    region_id: str,
    mode: str = "concave_container",
    seed_world_xyz: tuple[float, float, float] | None = None,
    seed_pixel_uv: tuple[int, int] | None = None,
    workspace_bounds_xy_m: tuple[float, float, float, float] | None = None,
    wall_inset_m: float = 0.025,
) -> WorkspaceRegion3D | None:
    """Reconstruct a 3D concave container or planar support surface purely from calibrated RGB-D."""
    if mode not in ("concave_container", "support_surface"):
        raise ValueError("mode must be 'concave_container' or 'support_surface'")
    pw = view.depth_to_world()
    valid = view.effective_valid_mask()
    if not valid.any():
        return None
    ws_xy = workspace_bounds_xy_m if workspace_bounds_xy_m is not None else infer_workspace_bounds_xy({view.camera_id: view})
    support_z = estimate_support_plane_z(
        pw[valid],
        workspace_xy=ws_xy,
        open_backdrop=bool(getattr(view, "far_plane_is_free_space", False)),
    )

    seed_xy: tuple[float, float] | None = None
    seed_z: float | None = None
    if seed_world_xyz is not None:
        seed_xy = (float(seed_world_xyz[0]), float(seed_world_xyz[1]))
        seed_z = float(seed_world_xyz[2])
    elif seed_pixel_uv is not None:
        u, v = int(seed_pixel_uv[0]), int(seed_pixel_uv[1])
        h, w = pw.shape[:2]
        if 0 <= u < w and 0 <= v < h and valid[v, u]:
            seed_xy = (float(pw[v, u, 0]), float(pw[v, u, 1]))
            seed_z = float(pw[v, u, 2])

    if seed_xy is not None:
        x0, x1 = seed_xy[0] - 0.24, seed_xy[0] + 0.24
        y0, y1 = seed_xy[1] - 0.24, seed_xy[1] + 0.24
    else:
        x0, x1, y0, y1 = ws_xy

    pitch = 0.005
    min_h = 0.012 if mode == "concave_container" else 0.004
    occ_h = 0.020 if mode == "concave_container" else 0.005
    # When a 3D seed height is provided, cap z_max relative to seed_z so an adjacent
    # tall fixture (cabinet/shelf/bottle) cannot merge with or hijack a small bowl/plate!
    z_cap = support_z + 0.30
    if seed_z is not None and np.isfinite(seed_z):
        z_cap = min(z_cap, max(support_z + 0.06, seed_z + (0.14 if mode == "concave_container" else 0.06)))
    zmax, obs = build_world_heightfield(
        [view],
        bounds_xy_m=(x0, x1, y0, y1),
        z_min_m=support_z + min_h,
        z_max_m=z_cap,
        pitch_m=pitch,
    )
    occ = obs & (zmax > support_z + occ_h)
    lbl, n = ndimage.label(occ)

    best_score = -1.0
    best_region: WorkspaceRegion3D | None = None
    min_cells = 80 if mode == "concave_container" else 50
    min_span = 0.08 if mode == "concave_container" else 0.07
    for k in range(1, n + 1):
        xs, ys = np.where(lbl == k)
        if len(xs) < min_cells:
            continue
        wx = x0 + xs * pitch
        wy = y0 + ys * pitch
        bx0, bx1 = float(wx.min()), float(wx.max())
        by0, by1 = float(wy.min()), float(wy.max())
        span_x, span_y = bx1 - bx0, by1 - by0
        if span_x < min_span or span_y < min_span or span_x > 0.50 or span_y > 0.50:
            continue
        cx_b, cy_b = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        if seed_xy is not None:
            contains_seed = (bx0 - 0.015 <= seed_xy[0] <= bx1 + 0.015) and (by0 - 0.015 <= seed_xy[1] <= by1 + 0.015)
            min_pt_dist = float(np.min(np.hypot(wx - seed_xy[0], wy - seed_xy[1])))
            center_dist = float(np.hypot(cx_b - seed_xy[0], cy_b - seed_xy[1]))
            if center_dist > 0.20 and not contains_seed:
                continue
            # Strictly prioritize the component enclosing/touching seed_xy over larger nearby fixtures!
            score = (5000.0 if contains_seed else 0.0) + 1000.0 / (0.015 + min_pt_dist) + 200.0 / (0.02 + center_dist)
        else:
            score = float(len(xs))
        perim = (np.abs(wx - cx_b) > span_x * 0.34) | (np.abs(wy - cy_b) > span_y * 0.34)
        if mode == "concave_container":
            rim_z = float(np.percentile(zmax[xs[perim], ys[perim]], 80)) if perim.any() else float(np.percentile(zmax[xs, ys], 85))
            floor_z = support_z + 0.012
            inset = min(wall_inset_m, 0.25 * min(span_x, span_y))
        else:
            surface_z = float(np.median(zmax[xs, ys]))
            rim_z = surface_z
            floor_z = surface_z
            inset = min(0.015, 0.15 * min(span_x, span_y))
        in_x0, in_x1 = bx0 + inset, bx1 - inset
        in_y0, in_y1 = by0 + inset, by1 - inset
        if score > best_score:
            best_score = score
            best_region = WorkspaceRegion3D(
                region_id=region_id,
                mode=mode,
                support_plane_z_m=support_z,
                floor_z_m=floor_z,
                rim_z_m=rim_z,
                outer_bounds_xy_m=(bx0, bx1, by0, by1),
                interior_bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
                center_xy_m=(cx_b, cy_b),
                source_observation=source_obs,
            )

    # Fallback for flush flat support surfaces (e.g. a thin mat or painted burner flush with counter)
    if best_region is None and mode == "support_surface" and seed_xy is not None:
        surf_z = seed_z if seed_z is not None else support_z
        half = 0.09
        return WorkspaceRegion3D(
            region_id=region_id,
            mode="support_surface",
            support_plane_z_m=support_z,
            floor_z_m=surf_z,
            rim_z_m=surf_z,
            outer_bounds_xy_m=(seed_xy[0] - half, seed_xy[0] + half, seed_xy[1] - half, seed_xy[1] + half),
            interior_bounds_xy_m=(seed_xy[0] - half + 0.015, seed_xy[0] + half - 0.015, seed_xy[1] - half + 0.015, seed_xy[1] + half - 0.015),
            center_xy_m=seed_xy,
            source_observation=source_obs,
        )
    return best_region



def extract_surface_clusters(
    view: CalibratedCameraObservation,
    *,
    support_plane_z_m: float,
    workspace_bounds_xy_m: tuple[float, float, float, float],
    exclude_xy_bounds: tuple[float, float, float, float] | None = None,
    min_height_m: float = 0.010,
    max_height_m: float = 0.25,
    min_area_cm2: float = 1.8,
) -> list[SurfaceCluster3D]:
    """Segment distinct elevated 3D objects resting on a support plane from a calibrated view."""
    pw = view.depth_to_world()
    valid = view.effective_valid_mask()
    area_map = view.pixel_area_cm2()
    wx0, wx1, wy0, wy1 = workspace_bounds_xy_m
    fg = (
        valid
        & (pw[..., 0] >= wx0)
        & (pw[..., 0] <= wx1)
        & (pw[..., 1] >= wy0)
        & (pw[..., 1] <= wy1)
        & (pw[..., 2] > support_plane_z_m + min_height_m)
        & (pw[..., 2] < support_plane_z_m + max_height_m)
    )
    if exclude_xy_bounds is not None:
        ex0, ex1, ey0, ey1 = exclude_xy_bounds
        in_ex = (
            (pw[..., 0] >= ex0 - 0.020)
            & (pw[..., 0] <= ex1 + 0.020)
            & (pw[..., 1] >= ey0 - 0.020)
            & (pw[..., 1] <= ey1 + 0.020)
        )
        fg &= ~in_ex
    lbl, n = ndimage.label(fg)
    clusters: list[SurfaceCluster3D] = []
    for k in range(1, n + 1):
        vs, us = np.where(lbl == k)
        if len(vs) < 12:
            continue
        area_cm2 = float(area_map[vs, us].sum())
        if area_cm2 < min_area_cm2:
            continue
        pts = pw[vs, us]
        if float(np.percentile(pts[:, 2], 95)) > support_plane_z_m + max_height_m - 0.01:
            continue
        mean_lab, hist = compute_lab_signature(view.rgb[vs, us])
        clusters.append(
            SurfaceCluster3D(
                cluster_id=f"cluster_{len(clusters)}",
                world_centroid_m=(float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].mean())),
                world_bounds_m=(
                    float(pts[:, 0].min()),
                    float(pts[:, 0].max()),
                    float(pts[:, 1].min()),
                    float(pts[:, 1].max()),
                    float(pts[:, 2].min()),
                    float(pts[:, 2].max()),
                ),
                pixel_bbox=(int(us.min()), int(vs.min()), int(us.max()), int(vs.max())),
                area_cm2=area_cm2,
                point_count=int(len(vs)),
                mean_lab=mean_lab,
                lab_hist=hist,
                source_camera=view.camera_id,
                source_observation_id=view.observation_id,
            )
        )
    return clusters



def _normalize_obb_spec(
    obb_like: Any | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Normalize an ``ObjectState3D``, ``OrientedBox3D``, or mapping into ``(center_3, extents_3, R_3x3)``."""
    if obb_like is None:
        return None
    if hasattr(obb_like, "obb") and getattr(obb_like, "obb") is not None:
        obb_like = getattr(obb_like, "obb")
    if hasattr(obb_like, "center_xyz_m") and hasattr(obb_like, "extents_xyz_m"):
        center = np.asarray(obb_like.center_xyz_m, dtype=np.float64).reshape(3)
        extents = np.asarray(obb_like.extents_xyz_m, dtype=np.float64).reshape(3)
        if hasattr(obb_like, "rotation_matrix") and callable(obb_like.rotation_matrix):
            rot = np.asarray(obb_like.rotation_matrix(), dtype=np.float64).reshape(3, 3)
        elif hasattr(obb_like, "rotation_3x3"):
            rot = np.asarray(obb_like.rotation_3x3, dtype=np.float64).reshape(3, 3)
        else:
            rot = np.eye(3, dtype=np.float64)
    elif isinstance(obb_like, Mapping):
        if "obb" in obb_like and obb_like["obb"] is not None:
            return _normalize_obb_spec(obb_like["obb"])
        if "center_xyz_m" in obb_like and "extents_xyz_m" in obb_like:
            center = np.asarray(obb_like["center_xyz_m"], dtype=np.float64).reshape(3)
            extents = np.asarray(obb_like["extents_xyz_m"], dtype=np.float64).reshape(3)
            raw_r = obb_like.get("rotation_3x3")
            rot = np.asarray(raw_r, dtype=np.float64).reshape(3, 3) if raw_r is not None else np.eye(3, dtype=np.float64)
        elif "bounds_xyz_m" in obb_like:
            b = np.asarray(obb_like["bounds_xyz_m"], dtype=np.float64).reshape(6)
            center = np.array([0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])], dtype=np.float64)
            extents = np.array([max(1e-4, b[1] - b[0]), max(1e-4, b[3] - b[2]), max(1e-4, b[5] - b[4])], dtype=np.float64)
            rot = np.eye(3, dtype=np.float64)
        else:
            return None
    else:
        return None
    if not (np.isfinite(center).all() and np.isfinite(extents).all() and np.isfinite(rot).all()):
        return None
    if np.any(extents <= 0.0):
        return None
    return center, extents, rot



def _obb_xy_mask_on_grid(
    obb_spec: tuple[np.ndarray, np.ndarray, np.ndarray],
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    margin_xy_m: float = 0.0,
) -> np.ndarray:
    """Evaluate oriented 2D XY membership on a ``(nx, ny)`` world coordinate meshgrid or 1D vectors."""
    c, ext, R = obb_spec
    m = float(margin_xy_m)
    if abs(float(R[2, 2])) > 0.999:
        dx = gx - c[0]
        dy = gy - c[1]
        lx = dx * R[0, 0] + dy * R[1, 0]
        ly = dx * R[0, 1] + dy * R[1, 1]
        hx = max(1e-4, 0.5 * float(ext[0]) + m)
        hy = max(1e-4, 0.5 * float(ext[1]) + m)
        return (np.abs(lx) <= hx) & (np.abs(ly) <= hy)
    # 3D pitched/rolled OBB: exact 2D convex hull of all 8 projected corners with outward half-plane margin
    hx0, hy0, hz0 = 0.5 * float(ext[0]), 0.5 * float(ext[1]), 0.5 * float(ext[2])
    signs = np.array(
        [[sx * hx0, sy * hy0, sz * hz0] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )
    corners_xy = (signs @ R.T + c[None, :])[:, :2]
    hull = _convex_hull_2d_ccw(corners_xy)
    if hull is None:
        hx_w = max(1e-4, 0.5 * float(np.sum(np.abs(R[0, :]) * ext)) + m)
        hy_w = max(1e-4, 0.5 * float(np.sum(np.abs(R[1, :]) * ext)) + m)
        return (np.abs(gx - c[0]) <= hx_w) & (np.abs(gy - c[1]) <= hy_w)
    inside = np.ones(np.shape(gx), dtype=bool)
    n_h = len(hull)
    for i in range(n_h):
        ax, ay = hull[i]
        bx, by = hull[(i + 1) % n_h]
        ex, ey = bx - ax, by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-12:
            continue
        nx_e, ny_e = -ey / elen, ex / elen
        inside &= ((gx - ax) * nx_e + (gy - ay) * ny_e) >= (-m - 1e-9)
    return inside



def estimate_local_support_plane_z(
    views: Sequence[CalibratedCameraObservation],
    seed_world_xyz_m: tuple[float, float, float],
    *,
    obb_spec: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    obb_min_z_m: float | None = None,
    inner_exclude_radius_m: float = 0.055,
    outer_search_radius_m: float = 0.22,
    max_drop_m: float = 0.28,
) -> float | None:
    """Estimate the local supporting surface height directly beneath ``seed_world_xyz_m``.

    Prevents objects resting on elevated shelves or upper cabinet dividers from inheriting a
    lower global countertop height. When ``obb_min_z_m`` is available (e.g., from Pillar 1
    ``ObjectState3D``), snaps to a measured horizontal surface in the surrounding shelf annulus
    near ``obb_min_z_m`` and otherwise falls back cleanly to ``obb_min_z_m``.
    """
    sx, sy, sz = (float(seed_world_xyz_m[0]), float(seed_world_xyz_m[1]), float(seed_world_xyz_m[2]))
    r_out = float(outer_search_radius_m)
    z_lo_search = (
        min(sz, float(obb_min_z_m)) - float(max_drop_m) - 0.12
        if obb_min_z_m is not None and np.isfinite(float(obb_min_z_m))
        else sz - float(max_drop_m) - 0.12
    )
    z_hi_search = sz + 0.25
    search_aabb = (sx - r_out, sx + r_out, sy - r_out, sy + r_out, z_lo_search, z_hi_search)
    pts_list: list[np.ndarray] = []
    for view in views:
        roi = view.project_aabb_to_pixel_roi(search_aabb, pad_px=4)
        if roi is None:
            continue
        v0, v1, u0, u1 = roi
        st_sup = 2 if ((v1 - v0) * (u1 - u0)) > 20000 else 1
        pts, _, _ = view.backproject_roi(v0, v1, u0, u1, stride=st_sup)
        if len(pts) == 0:
            continue
        d_xy = np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)
        keep = d_xy <= r_out
        if keep.any():
            pts_list.append(pts[keep])
    pts_all = np.vstack(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float64)

    def _hist_peak_z(zs: np.ndarray, *, prefer_highest_significant: bool) -> float | None:
        if len(zs) < 16:
            return None
        lo = float(np.percentile(zs, 2))
        hi = float(np.percentile(zs, 98))
        if hi - lo < 0.01:
            return float(np.median(zs))
        bins = max(6, int(np.ceil((hi - lo) / 0.005)))
        counts, edges = np.histogram(zs, bins=bins, range=(lo, hi))
        max_c = int(np.max(counts))
        if max_c < 12:
            return None
        if prefer_highest_significant:
            sig = np.where(counts >= max(15, int(0.25 * max_c)))[0]
            peak = int(sig[-1]) if len(sig) > 0 else int(np.argmax(counts))
        else:
            peak = int(np.argmax(counts))
        band = (zs >= edges[peak] - 0.008) & (zs <= edges[peak + 1] + 0.008)
        return float(np.median(zs[band])) if int(np.sum(band)) >= 12 else float(np.median(zs))

    if len(pts_all) > 0:
        if obb_spec is not None:
            outside_obj = ~_obb_xy_mask_on_grid(obb_spec, pts_all[:, 0], pts_all[:, 1], margin_xy_m=0.012)
        else:
            outside_obj = np.hypot(pts_all[:, 0] - sx, pts_all[:, 1] - sy) >= float(inner_exclude_radius_m)
    else:
        outside_obj = np.zeros((0,), dtype=bool)

    if obb_min_z_m is not None and np.isfinite(float(obb_min_z_m)):
        ref_z = float(obb_min_z_m)
        if len(pts_all) > 0:
            near_base = outside_obj & (pts_all[:, 2] >= ref_z - 0.045) & (pts_all[:, 2] <= min(ref_z + 0.020, sz - 0.004))
            z_snap = _hist_peak_z(pts_all[near_base, 2], prefer_highest_significant=False)
            if z_snap is not None and z_snap <= ref_z + 0.015:
                return z_snap
        return ref_z

    if len(pts_all) == 0:
        return None
    below_seed = (pts_all[:, 2] >= sz - float(max_drop_m)) & (pts_all[:, 2] <= sz - 0.012)
    annulus_sel = outside_obj & below_seed
    if int(np.sum(annulus_sel)) >= 20:
        z_local = _hist_peak_z(pts_all[annulus_sel, 2], prefer_highest_significant=True)
        if z_local is not None:
            return z_local
    if int(np.sum(below_seed)) >= 20:
        return _hist_peak_z(pts_all[below_seed, 2], prefer_highest_significant=True)
    return None



def reconstruct_entity_geometry_from_rgbd(
    views: Sequence[CalibratedCameraObservation],
    *,
    entity_id: str,
    seed_world_xyz_m: tuple[float, float, float],
    support_plane_z_m: float,
    search_radius_m: float = 0.14,
    pitch_m: float = 0.003,
    entity_mask_by_camera: Mapping[str, np.ndarray] | None = None,
    entity_obb: Any | None = None,
    exclude_obbs: Sequence[Any] = (),
    obb_margin_xy_m: float = 0.018,
    obb_margin_z_m: float = 0.015,
    robot_link_capsules_world: Sequence[Any] | None = None,
) -> tuple[EntityGeometry3D | None, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
    """Fuse multi-view calibrated RGB-D into a 3D entity surface cluster centered on its true top face.

    Isolates the upper surface band to eliminate oblique-view front-wall centroid/height bias,
    returning ``(EntityGeometry3D | None, (zmax, obs, entity_cell_mask, x0, y0))``.

    When ``entity_mask_by_camera`` or ``entity_obb`` (e.g. from Pillar 1 ``ObjectState3D``) is
    supplied, foreground extraction is constrained to that entity mask / oriented bounding box
    (excluding adjacent walls and known neighboring OBBs) while preserving the full surrounding
    heightfield ``(zmax, obs)`` for obstacle clearance checks.
    """
    sx, sy, sz = (float(seed_world_xyz_m[0]), float(seed_world_xyz_m[1]), float(seed_world_xyz_m[2]))
    obb_spec = _normalize_obb_spec(entity_obb)
    eff_radius = float(search_radius_m)
    grid_cx, grid_cy = sx, sy
    if obb_spec is not None:
        c_obb, ext_obb, R_obb = obb_spec
        half_x_w = 0.5 * float(np.sum(np.abs(R_obb[0, :]) * ext_obb))
        half_y_w = 0.5 * float(np.sum(np.abs(R_obb[1, :]) * ext_obb))
        half_diag_xy = float(np.hypot(half_x_w, half_y_w))
        # Ensure genuinely oversized OBBs are never truncated by the 14 cm default window
        eff_radius = min(0.35, max(eff_radius, half_diag_xy + float(obb_margin_xy_m) + 0.04))
        if float(np.hypot(c_obb[0] - sx, c_obb[1] - sy)) <= max(0.08, half_diag_xy + 0.03):
            grid_cx, grid_cy = float(c_obb[0]), float(c_obb[1])
    x0, x1 = grid_cx - eff_radius, grid_cx + eff_radius
    y0, y1 = grid_cy - eff_radius, grid_cy + eff_radius
    # Cap z_max relative to seed/OBB height so overhanging shelves/cabinets above a low object
    # do not overwrite the object's own 2.5D heightfield (approach corridor check catches them!).
    if obb_spec is not None:
        half_z_w = 0.5 * float(np.sum(np.abs(obb_spec[2][2, :]) * obb_spec[1]))
        obb_z_min = float(obb_spec[0][2] - half_z_w)
        obb_z_max = float(obb_spec[0][2] + half_z_w)
        z_cap = min(support_plane_z_m + 0.35, max(support_plane_z_m + 0.10, obb_z_max + float(obb_margin_z_m), sz + 0.06))
    else:
        obb_z_min = None
        obb_z_max = None
        z_cap = min(support_plane_z_m + 0.28, max(support_plane_z_m + 0.10, sz + 0.09))

    # Backproject each view's ROI ONCE across the full Z envelope [z_lo_all, z_hi_all], caching
    # both unmasked world points and per-camera mask membership so main heightfield, masked/OBB
    # heightfield, tall-wall exclusion, and standing-shaft 3D points share a single backprojection!
    nx_g_all = max(4, int(np.ceil((x1 - x0) / pitch_m)))
    ny_g_all = max(4, int(np.ceil((y1 - y0) / pitch_m)))
    x_hi_all = x0 + nx_g_all * pitch_m
    y_hi_all = y0 + ny_g_all * pitch_m
    z_lo_all = float(support_plane_z_m) - 0.02
    z_hi_all = max(
        float(z_cap),
        (float(obb_z_max) + 0.14) if obb_z_max is not None else (float(z_cap) + 0.14),
    )
    roi_box_all = (float(x0), float(x_hi_all), float(y0), float(y_hi_all), z_lo_all, z_hi_all)
    norm_robot_caps = None
    robot_cap_pad_m = 0.018
    if robot_link_capsules_world:
        from evidencescene.volumetric.clearance_primitives import (
            mask_points_in_world_capsules,
            normalize_world_capsules,
            robot_capsule_pad_m as _robot_capsule_pad_m,
        )

        norm_robot_caps = normalize_world_capsules(robot_link_capsules_world)
        robot_cap_pad_m = _robot_capsule_pad_m(0.008)
    cached_roi_views: list[tuple[CalibratedCameraObservation, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]] = []
    for view in views:
        mask_full_v: np.ndarray | None = None
        if entity_mask_by_camera is not None:
            cm_v = entity_mask_by_camera.get(view.camera_id)
            if cm_v is not None:
                m_bool_v = np.asarray(cm_v, dtype=bool)
                if m_bool_v.shape != view.depth_m.shape:
                    raise ValueError(
                        f"entity_mask_by_camera[{view.camera_id!r}] shape {m_bool_v.shape} mismatches depth shape {view.depth_m.shape}"
                    )
                mask_full_v = m_bool_v
        roi_v = view.project_aabb_to_pixel_roi(roi_box_all, pad_px=3)
        if roi_v is None:
            continue
        v0_v, v1_v, u0_v, u1_v = roi_v
        pts_v, vs_v, us_v = view.backproject_roi(v0_v, v1_v, u0_v, u1_v, stride=1)
        if len(pts_v) == 0:
            continue
        in_xy_z = (
            (pts_v[:, 0] >= x0) & (pts_v[:, 0] < x_hi_all)
            & (pts_v[:, 1] >= y0) & (pts_v[:, 1] < y_hi_all)
            & (pts_v[:, 2] >= z_lo_all) & (pts_v[:, 2] <= z_hi_all)
        )
        if not np.any(in_xy_z):
            continue
        pts_f = pts_v[in_xy_z]
        in_mask_f = mask_full_v[vs_v[in_xy_z], us_v[in_xy_z]] if mask_full_v is not None else None
        if norm_robot_caps:
            rob_hit = mask_points_in_world_capsules(pts_f, norm_robot_caps, pad_m=robot_cap_pad_m)
            if np.any(rob_hit):
                keep_r = ~rob_hit
                if not np.any(keep_r):
                    continue
                pts_f = pts_f[keep_r]
                if in_mask_f is not None:
                    in_mask_f = in_mask_f[keep_r]
        ix_f = np.clip(((pts_f[:, 0] - x0) / pitch_m).astype(int), 0, nx_g_all - 1)
        iy_f = np.clip(((pts_f[:, 1] - y0) / pitch_m).astype(int), 0, ny_g_all - 1)
        cached_roi_views.append((view, pts_f, in_mask_f, ix_f, iy_f))

    def _bin_cached_hf(
        z_lo: float,
        z_hi: float,
        *,
        masked_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        zm = np.full((nx_g_all, ny_g_all), -np.inf, dtype=np.float64)
        ob = np.zeros((nx_g_all, ny_g_all), dtype=bool)
        for _, p_v, m_v, ix_v, iy_v in cached_roi_views:
            if masked_only and m_v is None:
                continue
            sel = (p_v[:, 2] >= z_lo) & (p_v[:, 2] <= z_hi)
            if masked_only:
                sel &= m_v  # type: ignore[operator]
            if not np.any(sel):
                continue
            ix_s = ix_v[sel]
            iy_s = iy_v[sel]
            np.maximum.at(zm, (ix_s, iy_s), p_v[sel, 2])
            ob[ix_s, iy_s] = True
        return zm, ob

    zmax, obs = _bin_cached_hf(z_lo_all, float(z_cap), masked_only=False)
    empty_aux = (zmax, obs, np.zeros_like(obs, dtype=bool), x0, y0)
    occ = obs & (zmax > support_plane_z_m + 0.008)

    def _pick_component(
        mask: np.ndarray,
        *,
        group_dilate: int = 1,
        anchor_xy: tuple[float, float] = (sx, sy),
        max_anchor_dist: float = 0.045,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        # Bridge sub-pixel sampling gaps on coarse/far depth sensors without inflating measured coordinates!
        grouped = ndimage.binary_dilation(mask, iterations=group_dilate) if group_dilate > 0 else mask
        lbl, n = ndimage.label(grouped)
        best_dist = float(max_anchor_dist)
        best_k = -1
        ax, ay = anchor_xy
        for k in range(1, n + 1):
            # Restrict back to true measured cells inside this connected group
            comp = (lbl == k) & mask
            ixs, iys = np.where(comp)
            if len(ixs) < 8:
                continue
            wx = x0 + (ixs + 0.5) * pitch_m
            wy = y0 + (iys + 0.5) * pitch_m
            d_min = float(np.min(np.hypot(wx - ax, wy - ay)))
            encloses_anchor = bool(
                float(np.min(wx)) <= ax <= float(np.max(wx))
                and float(np.min(wy)) <= ay <= float(np.max(wy))
                and d_min <= 0.14
            )
            eff_d = min(d_min, 0.005) if encloses_anchor else d_min
            if eff_d < best_dist:
                best_dist = eff_d
                best_k = k
        if best_k < 0:
            return None
        comp_mask = (lbl == best_k) & mask
        ixs, iys = np.where(comp_mask)
        return comp_mask, ixs, iys

    # Estimate finest ground-sample distance across views at the seed to choose grouping dilation
    min_gsd = min(
        [
            float(np.linalg.norm(np.asarray(v.camera_position_m) - np.asarray([sx, sy, sz]))) / max(1.0, v.intrinsics_tuple[0])
            for v in views
        ],
        default=pitch_m,
    )
    dilate_iters = max(1, min(3, int(np.ceil(0.65 * min_gsd / pitch_m))))

    zmax_for_entity = zmax
    comp_mask: np.ndarray | None = None
    ixs = np.zeros((0,), dtype=int)
    iys = np.zeros((0,), dtype=int)

    # Path 1: Per-camera entity pixel mask (strictest wall/background isolation; zero spillover!)
    if entity_mask_by_camera:
        zmax_ent, obs_ent = _bin_cached_hf(z_lo_all, float(z_cap), masked_only=True)
        occ_ent = obs_ent & (zmax_ent > support_plane_z_m + 0.008)
        if int(np.sum(occ_ent)) >= 8:
            picked_m = _pick_component(occ_ent, group_dilate=dilate_iters, max_anchor_dist=max(0.08, eff_radius))
            if picked_m is None:
                # All masked cells belong to the entity even if seed is slightly offset from sparse depth
                ixs_m, iys_m = np.where(occ_ent)
                picked_m = (occ_ent, ixs_m, iys_m)
            core_comp = picked_m[0]
            # Absorb directly 8-connected same-height continuation cells in a tight self-silhouette
            # collar (<= 1-2 cells / <= 6 mm around core_comp, excluding taller walls and exclude_obbs)
            # so a 1-2 px mask-vs-depth offset or unmasked multi-camera backside cells never leak the
            # object's own rim into non_entity_obs (es-niz, matching Path 2 L1131-1134).
            nx_m, ny_m = zmax.shape
            ent_top_z = float(np.percentile(zmax_ent[core_comp], 95))
            excluded_bg_m = np.zeros((nx_m, ny_m), dtype=bool)
            if exclude_obbs:
                gx_1d_m = x0 + (np.arange(nx_m, dtype=np.float64) + 0.5) * pitch_m
                gy_1d_m = y0 + (np.arange(ny_m, dtype=np.float64) + 0.5) * pitch_m
                gx_grid_m, gy_grid_m = np.meshgrid(gx_1d_m, gy_1d_m, indexing="ij")
                for ex_raw in exclude_obbs:
                    ex_spec = _normalize_obb_spec(ex_raw)
                    if ex_spec is None:
                        continue
                    ex_xy = _obb_xy_mask_on_grid(ex_spec, gx_grid_m, gy_grid_m, margin_xy_m=-0.002)
                    excluded_bg_m |= ex_xy & (~core_comp)
            wall_z_lo_m = ent_top_z + max(0.015, float(obb_margin_z_m))
            wall_z_hi_m = ent_top_z + 0.14
            if wall_z_hi_m <= z_hi_all + 1e-6:
                _, tall_wall_obs_m = _bin_cached_hf(wall_z_lo_m, wall_z_hi_m, masked_only=False)
            else:
                _, tall_wall_obs_m = build_world_heightfield(
                    views,
                    bounds_xy_m=(x0, x1, y0, y1),
                    z_min_m=wall_z_lo_m,
                    z_max_m=wall_z_hi_m,
                    pitch_m=pitch_m,
                )
            excluded_bg_m |= tall_wall_obs_m & (~core_comp)
            collar_iters = max(1, min(2, int(np.floor(0.006 / max(float(pitch_m), 1e-4) + 1e-9))))
            collar_region = ndimage.binary_dilation(
                core_comp,
                structure=np.ones((3, 3), dtype=bool),
                iterations=collar_iters,
            )
            occ_collar = core_comp | (
                occ & collar_region & (~excluded_bg_m) & (zmax <= wall_z_lo_m)
            )
            lbl_col, _ = ndimage.label(occ_collar, structure=np.ones((3, 3), dtype=int))
            touching_labels_m = set(np.unique(lbl_col[core_comp]).tolist()) - {0}
            if touching_labels_m:
                grown_m = core_comp | np.isin(lbl_col, list(touching_labels_m))
            else:
                grown_m = core_comp
            comp_mask = grown_m
            ixs, iys = np.where(comp_mask)
            zmax_for_entity = np.where(core_comp & obs_ent, zmax_ent, zmax)

    # Path 2: Pillar 1 oriented 3D bounding box constraint (with neighbor & vertical-wall exclusion)
    if comp_mask is None and obb_spec is not None and obb_z_min is not None and obb_z_max is not None:
        nx, ny = zmax.shape
        gx_1d = x0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch_m
        gy_1d = y0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch_m
        gx_grid, gy_grid = np.meshgrid(gx_1d, gy_1d, indexing="ij")

        core_obb_mask = _obb_xy_mask_on_grid(obb_spec, gx_grid, gy_grid, margin_xy_m=0.004)
        padded_obb_mask = _obb_xy_mask_on_grid(obb_spec, gx_grid, gy_grid, margin_xy_m=float(obb_margin_xy_m))

        excluded_bg = np.zeros((nx, ny), dtype=bool)
        for ex_raw in exclude_obbs:
            ex_spec = _normalize_obb_spec(ex_raw)
            if ex_spec is None:
                continue
            ex_xy = _obb_xy_mask_on_grid(ex_spec, gx_grid, gy_grid, margin_xy_m=-0.002)
            excluded_bg |= ex_xy & (~core_obb_mask)

        # Exclude adjacent vertical wall / divider columns rising continuously above the entity's OBB top
        # outside the core OBB (while ignoring overhead ceilings > 14 cm above the entity).
        wall_z_lo = obb_z_max + float(obb_margin_z_m)
        wall_z_hi = obb_z_max + 0.14
        _, tall_wall_obs = _bin_cached_hf(wall_z_lo, wall_z_hi, masked_only=False)
        excluded_bg |= tall_wall_obs & (~core_obb_mask)

        zmax_obb, obs_obb = _bin_cached_hf(
            max(z_lo_all, obb_z_min - 0.02),
            obb_z_max + float(obb_margin_z_m),
            masked_only=False,
        )
        occ_core = obs_obb & (zmax_obb > support_plane_z_m + 0.008) & core_obb_mask & (~excluded_bg)
        occ_padded = obs_obb & (zmax_obb > support_plane_z_m + 0.008) & padded_obb_mask & (~excluded_bg)

        if int(np.sum(occ_core)) >= 8:
            # Allow sparse-GSD bridging strictly inside the core OBB, then absorb ONLY directly
            # 8-connected (undilated) rim continuation cells in the outer margin ring so a 1-2 cm
            # air gap to an adjacent wall/divider is NEVER bridged!
            anchor_xy = (float(obb_spec[0][0]), float(obb_spec[0][1]))
            picked_core = _pick_component(
                occ_core,
                group_dilate=dilate_iters,
                anchor_xy=anchor_xy,
                max_anchor_dist=max(0.06, 0.5 * float(np.hypot(obb_spec[1][0], obb_spec[1][1]))),
            )
            if picked_core is not None:
                core_comp = picked_core[0]
                lbl_pad, _ = ndimage.label(occ_padded, structure=np.ones((3, 3), dtype=int))
                touching_labels = set(np.unique(lbl_pad[core_comp]).tolist()) - {0}
                if touching_labels:
                    grown = core_comp | np.isin(lbl_pad, list(touching_labels))
                else:
                    grown = core_comp
                ixs, iys = np.where(grown)
                comp_mask = grown
                zmax_for_entity = np.where(comp_mask & obs_obb, zmax_obb, zmax)

    # Path 3: Unmasked fallback (exact legacy clustering & strict conflict gating when no mask/OBB)
    if comp_mask is None:
        if not occ.any():
            return None, empty_aux
        picked = _pick_component(occ, group_dilate=dilate_iters)
        if picked is None:
            return None, empty_aux
        comp_mask, ixs, iys = picked
        wx = x0 + (ixs + 0.5) * pitch_m
        wy = y0 + (iys + 0.5) * pitch_m
        # If touching neighbors merged into an oversized component (> 18cm span), split!
        if (float(wx.max() - wx.min()) > 0.18 or float(wy.max() - wy.min()) > 0.18):
            # 1. Try 3D height-continuity split first (preserves coarse-depth Moiré bridging while
            # cleanly shearing off taller adjacent fixtures/walls > 1.5cm above the seed object),
            # EXCEPT when taller points form an enclosing hollow rim (>= 5/8 angular octants around
            # the seed, e.g. a wide 25 cm hollow bowl whose center sits over the lower cavity floor!).
            zs_all = zmax[ixs, iys]
            d_seed = np.hypot(wx - sx, wy - sy)
            local_sel = d_seed <= 0.065
            height_split_done = False
            global_top_z = float(np.percentile(zs_all, 95))
            high_ring = zs_all >= (global_top_z - 0.025)
            is_enclosing_hollow_rim = False
            if int(np.sum(high_ring)) >= 12:
                h_ang = np.arctan2(wy[high_ring] - sy, wx[high_ring] - sx)
                octs = np.floor(((h_ang + math.pi) / (2.0 * math.pi)) * 8.0).astype(np.int32) % 8
                is_enclosing_hollow_rim = len(set(octs.tolist())) >= 5
            if not is_enclosing_hollow_rim and int(local_sel.sum()) >= 8:
                local_top_z = float(np.percentile(zs_all[local_sel], 92))
                if (local_top_z - support_plane_z_m) < 0.025:
                    wider = d_seed <= 0.085
                    if int(wider.sum()) >= 12:
                        local_top_z = float(np.percentile(zs_all[wider], 85))
                if (global_top_z - local_top_z) >= 0.015:
                    occ_h = comp_mask & (zmax <= local_top_z + 0.012)
                    alt_h = _pick_component(occ_h, group_dilate=dilate_iters)
                    if alt_h is not None and len(alt_h[1]) >= 25:
                        comp_mask, ixs, iys = alt_h
                        wx = x0 + (ixs + 0.5) * pitch_m
                        wy = y0 + (iys + 0.5) * pitch_m
                        height_split_done = True
            # 2. If still oversized (e.g. same-height touching neighbors), fall back to undilated split
            # provided it does not shatter a sparse-GSD surface or an enclosing hollow vessel.
            if not is_enclosing_hollow_rim and (float(wx.max() - wx.min()) > 0.18 or float(wy.max() - wy.min()) > 0.18):
                alt = _pick_component(occ if not height_split_done else comp_mask, group_dilate=0)
                if alt is not None and len(alt[1]) >= max(25, int(0.15 * len(ixs))):
                    comp_mask, ixs, iys = alt
                    wx = x0 + (ixs + 0.5) * pitch_m
                    wy = y0 + (iys + 0.5) * pitch_m
    else:
        wx = x0 + (ixs + 0.5) * pitch_m
        wy = y0 + (iys + 0.5) * pitch_m

    zs = zmax_for_entity[ixs, iys]
    top_z = float(np.percentile(zs, 92))
    base_z = float(min(support_plane_z_m, float(np.percentile(zs, 5))))
    height_m = max(0.005, top_z - support_plane_z_m)

    # Isolate the upper surface band to throw away oblique front-wall bias!
    band_depth = min(0.018, max(0.008, 0.35 * height_m))
    top_sel = zs >= (top_z - band_depth)
    if int(top_sel.sum()) < 8:
        top_sel = zs >= float(np.percentile(zs, 65))
    twx = wx[top_sel]
    twy = wy[top_sel]
    top_cx = 0.5 * (float(twx.min()) + float(twx.max()))
    top_cy = 0.5 * (float(twy.min()) + float(twy.max()))

    # 2D PCA on upper-surface points for minor_width_m, major_length_m, and principal axis yaw
    pts_2d = np.column_stack([twx - top_cx, twy - top_cy])
    if len(pts_2d) >= 4:
        cov = np.cov(pts_2d.T)
        evals, evecs = np.linalg.eigh(cov)
        major_vec = evecs[:, 1]
        minor_vec = evecs[:, 0]
        yaw = float(np.arctan2(major_vec[1], major_vec[0]))
        proj_maj = pts_2d @ major_vec
        proj_min = pts_2d @ minor_vec
        major_len = float(np.percentile(proj_maj, 96) - np.percentile(proj_maj, 4)) + pitch_m
        minor_wid = float(np.percentile(proj_min, 96) - np.percentile(proj_min, 4)) + pitch_m
    else:
        yaw = 0.0
        major_len = float(twx.max() - twx.min()) + pitch_m
        minor_wid = float(twy.max() - twy.min()) + pitch_m
    if minor_wid > major_len:
        minor_wid, major_len = major_len, minor_wid
        yaw = float(math.atan2(math.sin(yaw + 0.5 * math.pi), math.cos(yaw + 0.5 * math.pi)))

    # Estimate support-plane base contact and 3D standing shaft axis (parallax compensation for tall standing objects).
    # For tall objects (>= 6.5 cm), gather full 3D surface points inside `comp_mask` from observing views so
    # vertical front-wall points are not collapsed by the 2.5D max-Z heightfield.
    from evidencescene.volumetric.entity_graph import estimate_standing_shaft_3d

    shaft_pts: np.ndarray
    obs_cam_positions: list[Any] = []
    if height_m >= 0.065 and comp_mask is not None:
        z_sh_lo = float(support_plane_z_m + 0.008)
        z_sh_hi = float(top_z + 0.015)
        shaft_chunks: list[np.ndarray] = []
        for view, p_v, m_v, ix_v, iy_v in cached_roi_views:
            if entity_mask_by_camera is not None and m_v is None:
                continue
            sel_s = (p_v[:, 2] >= z_sh_lo) & (p_v[:, 2] <= z_sh_hi) & comp_mask[ix_v, iy_v]
            if entity_mask_by_camera is not None:
                sel_s &= m_v  # type: ignore[operator]
            if int(np.sum(sel_s)) >= 8:
                shaft_chunks.append(p_v[sel_s])
                obs_cam_positions.append(view.camera_position_m)
        if shaft_chunks:
            shaft_pts = np.vstack(shaft_chunks)
        else:
            shaft_pts = np.column_stack([wx, wy, zs])
            obs_cam_positions = [v.camera_position_m for v in views]
    else:
        shaft_pts = np.column_stack([wx, wy, zs])
    shaft_info = estimate_standing_shaft_3d(
        shaft_pts,
        support_plane_z_m=float(support_plane_z_m),
        camera_positions_w=obs_cam_positions,
        is_concave_container=False,
    )

    cell_cm2 = (pitch_m * 100.0) ** 2
    geom = EntityGeometry3D(
        entity_id=entity_id,
        support_plane_z_m=float(support_plane_z_m),
        base_z_m=float(base_z),
        top_z_m=float(top_z),
        height_m=float(height_m),
        bounds_xyz_m=(
            float(wx.min()),
            float(wx.max()),
            float(wy.min()),
            float(wy.max()),
            float(zs.min()),
            float(top_z),
        ),
        extents_xyz_m=(
            float(wx.max() - wx.min() + pitch_m),
            float(wy.max() - wy.min() + pitch_m),
            float(height_m),
        ),
        centroid_xyz_m=(float(wx.mean()), float(wy.mean()), float(zs.mean())),
        top_centroid_xyz_m=(float(top_cx), float(top_cy), float(top_z)),
        minor_width_m=float(minor_wid),
        major_length_m=float(major_len),
        principal_axis_yaw_rad=float(yaw),
        area_cm2=float(len(ixs) * cell_cm2),
        point_count=int(len(ixs)),
        raw_seed_xyz_m=(sx, sy, sz),
        base_contact_xy_m=shaft_info["base_contact_xy_m"],
        standing_axis_xyz=shaft_info["standing_axis_xyz"],
        parallax_corrected=bool(shaft_info["parallax_corrected"]),
    )
    return geom, (zmax_for_entity, obs, comp_mask, x0, y0)



def _normalize_station_xyyaw(
    station_xyyaw: Sequence[float] | None,
) -> tuple[float, float, float] | None:
    if station_xyyaw is None:
        return None
    arr = np.asarray(station_xyyaw, dtype=np.float64).reshape(3)
    if not np.isfinite(arr).all():
        raise ValueError("station_xyyaw must contain finite (x, y, yaw) values")
    return (float(arr[0]), float(arr[1]), float(arr[2]))



def _stations_close(
    a: tuple[float, float, float] | None,
    b: tuple[float, float, float] | None,
    *,
    pos_tol_m: float = 0.025,
    yaw_tol_rad: float = 0.05,
) -> bool:
    if a is None or b is None:
        return a is b
    if float(np.hypot(a[0] - b[0], a[1] - b[1])) > pos_tol_m:
        return False
    dyaw = float(np.arctan2(np.sin(a[2] - b[2]), np.cos(a[2] - b[2])))
    return abs(dyaw) <= yaw_tol_rad


def _infer_entity_surface_z_m(st: Any, fallback_z: float) -> float:
    """Infer the top supporting surface Z of a solid entity from its measured height quantiles."""
    h = getattr(st, "height", None)
    if h is None:
        return float(fallback_z)
    z_p50 = getattr(h, "z_p50_m", None)
    z_p90 = getattr(h, "z_p90_m", None)
    if z_p50 is None or not math.isfinite(float(z_p50)):
        return float(z_p90) if (z_p90 is not None and math.isfinite(float(z_p90))) else float(fallback_z)
    z50 = float(z_p50)
    if z_p90 is None or not math.isfinite(float(z_p90)):
        return z50
    z90 = float(z_p90)
    z_p10 = getattr(h, "z_p10_m", None)
    z_max = getattr(h, "z_max_m", None)
    z10 = float(z_p10) if (z_p10 is not None and math.isfinite(float(z_p10))) else z50
    zmx = float(z_max) if (z_max is not None and math.isfinite(float(z_max))) else z90
    # Tall solid blocks/pedestals viewed obliquely have vertical side walls pulling z_p50 below
    # the flat top plateau; use z_p90 when both a tall lower wall and a flat top plateau exist.
    if (z90 - z50) > 0.012 and (z50 - z10) > 0.020 and (zmx - z90) <= 0.012:
        return z90
    return z50

