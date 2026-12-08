"""Sub-centimeter (1-15 mm) bimodal foreground separation & precision mating geometry (Pillar 3).

Implements:
- ``extract_bimodal_foreground``: full-resolution (stride=1) per-view 1D weighted Otsu
  bimodal depth separation + 3D sphere & flying-pixel gating, strictly isolating 1-15 mm
  thin features (rods, thin walls, rims, bores, slots) from shifting backgrounds.
- ``measure_precision_feature``: sub-millimeter primitive fitting (``thin_rod``, ``thin_wall``,
  ``rim_ring``, ``bore_hole``, ``slot_groove``, ``planar_ledge``) with interior cavity
  depth verification.
- ``assess_mating_alignment``: coaxiality, lateral offset, tilt, and tool/peg insertion depth
  verification with mandatory mating-seam visibility gating (occluded seam -> ``unknown``,
  never ``seated``) and optional ``contact_verification.v1`` cross-modal corroboration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    _cursor_to_dict,
)

PRECISION_FEATURE_KINDS = frozenset(
    {
        "thin_rod",
        "thin_wall",
        "rim_ring",
        "bore_hole",
        "slot_groove",
        "planar_ledge",
    }
)

MATING_DECISIONS = frozenset({"aligned", "misaligned", "seated", "blocked", "unknown"})


@dataclass(frozen=True)
class BimodalForegroundProfile:
    """Foreground/background depth separation inside a small 3D ROI sphere."""

    roi_center_xyz_m: tuple[float, float, float]
    radius_m: float
    cursor: Any
    is_bimodal: bool
    foreground_depth_range_m: tuple[float, float] | None
    background_depth_median_m: float | None
    fg_bg_separation_m: float | None
    foreground_points_xyz_m: np.ndarray  # (N, 3) float64
    foreground_normals_xyz: np.ndarray | None  # (N, 3) float64
    foreground_pixel_count: int
    observing_camera_ids: tuple[str, ...]
    observability: str  # "sufficient" | "weak_signal" | "occluded" | "unknown"
    reason: str
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        pts = self.foreground_points_xyz_m
        if len(pts) > 0:
            fg_centroid: list[float] | None = [round(float(v), 5) for v in np.mean(pts, axis=0)]
            fg_top_z: float | None = round(float(np.percentile(pts[:, 2], 95)), 5)
        else:
            fg_centroid = None
            fg_top_z = None
        return {
            "roi_center_xyz_m": [round(float(v), 5) for v in self.roi_center_xyz_m],
            "radius_m": round(float(self.radius_m), 5),
            "cursor": _cursor_to_dict(self.cursor),
            "is_bimodal": bool(self.is_bimodal),
            "foreground_depth_range_m": (
                [round(float(self.foreground_depth_range_m[0]), 5), round(float(self.foreground_depth_range_m[1]), 5)]
                if self.foreground_depth_range_m is not None
                else None
            ),
            "background_depth_median_m": (
                round(float(self.background_depth_median_m), 5) if self.background_depth_median_m is not None else None
            ),
            "fg_bg_separation_m": (
                round(float(self.fg_bg_separation_m), 5) if self.fg_bg_separation_m is not None else None
            ),
            "foreground_centroid_xyz_m": fg_centroid,
            "foreground_top_z_m": fg_top_z,
            "foreground_point_count": int(len(pts)),
            "foreground_pixel_count": int(self.foreground_pixel_count),
            "observing_camera_ids": list(self.observing_camera_ids),
            "observability": self.observability,
            "reason": self.reason,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class PrecisionFeature3D:
    """Sub-centimeter geometric primitive extracted from isolated bimodal foreground points."""

    kind: str  # "thin_rod" | "thin_wall" | "rim_ring" | "bore_hole" | "slot_groove" | "planar_ledge"
    center_xyz_m: tuple[float, float, float]
    axis_unit_xyz: tuple[float, float, float]
    secondary_axis_xyz: tuple[float, float, float] | None
    primary_size_m: float
    secondary_size_m: float | None
    fit_rmse_m: float
    inlier_count: int
    observability: str  # "verified" | "partial" | "unknown"
    cursor: Any
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.kind not in PRECISION_FEATURE_KINDS:
            raise ValueError(f"Invalid precision feature kind {self.kind!r}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "center_xyz_m": [round(float(v), 5) for v in self.center_xyz_m],
            "axis_unit_xyz": [round(float(v), 6) for v in self.axis_unit_xyz],
            "secondary_axis_xyz": (
                [round(float(v), 6) for v in self.secondary_axis_xyz] if self.secondary_axis_xyz is not None else None
            ),
            "primary_size_m": round(float(self.primary_size_m), 5),
            "secondary_size_m": round(float(self.secondary_size_m), 5) if self.secondary_size_m is not None else None,
            "fit_rmse_m": round(float(self.fit_rmse_m), 5),
            "inlier_count": int(self.inlier_count),
            "observability": self.observability,
            "cursor": _cursor_to_dict(self.cursor),
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class MatingAlignmentVerdict:
    """Coaxiality, slot alignment, and tool/peg insertion depth verification."""

    decision: str  # "aligned" | "misaligned" | "seated" | "blocked" | "unknown"
    cursor: Any
    radial_offset_m: float | None
    lateral_error_xy_m: tuple[float, float] | None
    axial_tilt_deg: float | None
    insertion_depth_m: float | None
    estimated_clearance_m: float | None
    contact_corroboration: str | None
    reobservation_hint: Any | None
    latency_ms: float
    reason: str
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.decision not in MATING_DECISIONS:
            raise ValueError(f"Invalid mating decision {self.decision!r}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        hint_d = (
            self.reobservation_hint.to_dict()
            if hasattr(self.reobservation_hint, "to_dict")
            else (dict(self.reobservation_hint) if isinstance(self.reobservation_hint, Mapping) else None)
        )
        return {
            "decision": self.decision,
            "cursor": _cursor_to_dict(self.cursor),
            "radial_offset_m": round(float(self.radial_offset_m), 5) if self.radial_offset_m is not None else None,
            "lateral_error_xy_m": (
                [round(float(self.lateral_error_xy_m[0]), 5), round(float(self.lateral_error_xy_m[1]), 5)]
                if self.lateral_error_xy_m is not None
                else None
            ),
            "axial_tilt_deg": round(float(self.axial_tilt_deg), 3) if self.axial_tilt_deg is not None else None,
            "insertion_depth_m": round(float(self.insertion_depth_m), 5) if self.insertion_depth_m is not None else None,
            "estimated_clearance_m": (
                round(float(self.estimated_clearance_m), 5) if self.estimated_clearance_m is not None else None
            ),
            "contact_corroboration": self.contact_corroboration,
            "reobservation_hint": hint_d,
            "latency_ms": round(float(self.latency_ms), 4),
            "reason": self.reason,
            "metrics": dict(self.metrics),
        }


def _otsu_bimodal_depth_split(z_vals: np.ndarray, *, min_separation_m: float = 0.004) -> tuple[bool, float, float, float]:
    """Exact 1D weighted Otsu split on metric depth samples.

    Returns ``(is_bimodal, z_threshold, fg_median, bg_median)``.
    """
    if len(z_vals) < 8:
        med = float(np.median(z_vals)) if len(z_vals) else 0.0
        return False, med, med, med
    z_min = float(z_vals.min())
    z_max = float(z_vals.max())
    if (z_max - z_min) < float(min_separation_m):
        med = float(np.median(z_vals))
        return False, med, med, med

    bins = 64
    hist, edges = np.histogram(z_vals, bins=bins, range=(z_min, z_max))
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = hist.astype(np.float64)
    total = float(w.sum())
    if total <= 0.0:
        med = float(np.median(z_vals))
        return False, med, med, med
    w0 = np.cumsum(w)[:-1]
    w1 = total - w0
    sum_total = float(np.dot(w, centers))
    sum0 = np.cumsum(w * centers)[:-1]
    valid = (w0 > 0.0) & (w1 > 0.0)
    if not np.any(valid):
        med = float(np.median(z_vals))
        return False, med, med, med
    mu0 = np.where(valid, sum0 / np.where(valid, w0, 1.0), 0.0)
    mu1 = np.where(valid, (sum_total - sum0) / np.where(valid, w1, 1.0), 0.0)
    between = np.where(valid, w0 * w1 * (mu0 - mu1) ** 2, -1.0)
    best_i = int(np.argmax(between))
    z_thr = float(edges[best_i + 1])

    fg = z_vals[z_vals <= z_thr]
    bg = z_vals[z_vals > z_thr]
    if len(fg) < 4 or len(bg) < 4:
        med = float(np.median(z_vals))
        return False, med, med, med
    fg_med = float(np.median(fg))
    bg_med = float(np.median(bg))
    sep = bg_med - fg_med
    if sep < float(min_separation_m):
        med = float(np.median(z_vals))
        return False, med, med, med
    # Reject continuous sloped ramps / single Gaussian modes that lack a true inter-mode depth valley:
    gap = float(np.percentile(bg, 15)) - float(np.percentile(fg, 85))
    if gap < max(0.38 * sep, 0.5 * float(min_separation_m)):
        med = float(np.median(z_vals))
        return False, med, med, med
    return True, z_thr, fg_med, bg_med


def _inspect_precision_roi_view(
    view: CalibratedViewAdapter,
    center_xyz: np.ndarray,
    radius_m: float,
    *,
    min_separation_m: float = 0.004,
    occluder_margin_m: float = 0.015,
) -> dict[str, Any]:
    """Full-resolution (stride=1) per-view bimodal foreground extraction inside 3D ROI sphere."""
    u_arr, v_arr, z_arr = view.project_world_points(center_xyz.reshape(1, 3))
    uf, vf, z_c = float(u_arr[0]), float(v_arr[0]), float(z_arr[0])
    h, w = view.height, view.width
    if not (view.min_depth_m <= z_c <= view.max_depth_m) or not (0.0 <= uf < float(w) and 0.0 <= vf < float(h)):
        return {"status": "out_of_fov", "reason": "roi_center_outside_frustum"}

    K = view.intrinsics_3x3
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ru = max(3, min(w // 2, int(math.ceil(fx * radius_m / max(z_c, 1e-4))) + 1))
    rv = max(3, min(h // 2, int(math.ceil(fy * radius_m / max(z_c, 1e-4))) + 1))
    uc, vc = int(round(uf)), int(round(vf))

    v0, v1 = max(0, vc - rv), min(h, vc + rv + 1)
    u0, u1 = max(0, uc - ru), min(w, uc + ru + 1)
    yy, xx = np.ogrid[v0 - vc : v1 - vc, u0 - uc : u1 - uc]
    disk = ((xx.astype(np.float64) / float(ru)) ** 2 + (yy.astype(np.float64) / float(rv)) ** 2) <= 1.0
    n_disk = int(np.sum(disk))
    if n_disk < 6:
        return {"status": "out_of_fov", "reason": "roi_disk_too_small"}

    eff_sub = view.effective_valid_submask(v0, v1, u0, u1)
    val_disk = eff_sub & disk
    n_val = int(np.sum(val_disk))
    val_frac = n_val / float(max(1, n_disk))
    if n_val < 6:
        return {"status": "masked", "reason": "roi_masked_or_invalid_depth", "valid_pixels": n_val}
    core_disk = (
        (xx.astype(np.float64) / max(1.0, 0.5 * float(ru))) ** 2
        + (yy.astype(np.float64) / max(1.0, 0.5 * float(rv))) ** 2
    ) <= 1.0
    n_core = int(np.sum(core_disk))
    if view.exclude_mask is not None and n_core > 0:
        excl_sub = np.asarray(view.exclude_mask[v0:v1, u0:u1], dtype=bool)
        if float(np.sum(excl_sub & core_disk)) / float(n_core) >= 0.85:
            return {"status": "masked", "reason": "roi_core_excluded_by_mask", "valid_pixels": n_val}
    if val_frac < 0.35:
        # Close-up wrist cameras often have gripper jaws masking outer ROI pixels while the central
        # target core (coin / slot / peg tip) remains cleanly visible; admit ONLY when the inner 50%
        # core around the ROI center is well-observed (>= 30%) and total valid pixels >= 20.
        n_core_val = int(np.sum(eff_sub & core_disk))
        core_val_frac = n_core_val / float(max(1, n_core))
        if not (n_val >= 20 and val_frac >= 0.12 and core_val_frac >= 0.30):
            return {"status": "masked", "reason": "roi_masked_or_invalid_depth", "valid_pixels": n_val}

    depth_sub = view.depth_m[v0:v1, u0:u1].astype(np.float64)
    d_val = depth_sub[val_disk]
    front_cut = z_c - float(radius_m) - float(occluder_margin_m)
    occ_frac = float(np.mean(d_val < front_cut))
    if occ_frac >= 0.35:
        return {
            "status": "occluded",
            "reason": "roi_occluded_by_foreground_surface",
            "occluded_fraction": round(occ_frac, 4),
        }

    unocc_disk = val_disk & (depth_sub >= front_cut)
    vs_loc, us_loc = np.nonzero(unocc_disk)
    if len(vs_loc) < 6:
        return {"status": "occluded", "reason": "insufficient_unoccluded_pixels"}

    zs = depth_sub[vs_loc, us_loc]
    u_abs = (u0 + us_loc).astype(np.float64)
    v_abs = (v0 + vs_loc).astype(np.float64)
    pts_c = np.column_stack([(u_abs - cx) * zs / fx, (v_abs - cy) * zs / fy, zs])
    R = view.world_from_camera_4x4[:3, :3]
    t = view.world_from_camera_4x4[:3, 3]
    pts_w = pts_c @ R.T + t[None, :]

    dists_3d = np.linalg.norm(pts_w - center_xyz[None, :], axis=1)
    sphere_mask = dists_3d <= (float(radius_m) + 0.006)

    is_bimodal, z_thr, fg_med, bg_med = _otsu_bimodal_depth_split(zs, min_separation_m=min_separation_m)
    if is_bimodal:
        sep = bg_med - fg_med
        # Reject mid-gap flying pixels while keeping crisp thin-feature foreground strictly inside 3D sphere
        fg_raw = zs[zs <= z_thr]
        bg_raw = zs[zs > z_thr]
        bg_p10 = float(np.percentile(bg_raw, 10)) if len(bg_raw) else bg_med
        fg_p96 = float(np.percentile(fg_raw, 96)) if len(fg_raw) else fg_med
        fg_upper = min(z_thr, bg_p10 - 0.003, fg_p96 + 0.004)
        fg_sel = (zs <= fg_upper) & sphere_mask
        # Fallback if thin elevated feature is slightly wider than band (e.g. oblique rim)
        if int(np.sum(fg_sel)) < 4:
            fg_sel = (zs <= z_thr) & sphere_mask
    else:
        fg_sel = sphere_mask
        sep = 0.0

    fg_pts = pts_w[fg_sel]
    fg_zs = zs[fg_sel]
    return {
        "status": "visible",
        "is_bimodal": bool(is_bimodal),
        "fg_pts": fg_pts,
        "fg_zs": fg_zs,
        "bg_med": bg_med if is_bimodal else None,
        "sep": sep if is_bimodal else None,
        "all_pts": pts_w,
        "all_zs": zs,
        "cam_origin": t,
        "valid_pixels": int(len(vs_loc)),
        "fg_pixels": int(len(fg_pts)),
        # Compact 2D ROI patch context for exact bore-lip boundary extraction
        "patch_meta": (v0, v1, u0, u1, vc - v0, uc - u0, z_c, fx, fy, cx, cy, z_thr, fg_upper if is_bimodal else z_thr),
        "unocc_disk": unocc_disk,
        "depth_sub": depth_sub,
    }


def _dedup_micro_voxels(pts_w: np.ndarray, *, pitch_m: float = 0.0015) -> np.ndarray:
    if len(pts_w) <= 1:
        return pts_w
    ijk = np.floor(pts_w / float(pitch_m)).astype(np.int64)
    off = 1 << 20
    keys = ((ijk[:, 0] + off) << 42) | ((ijk[:, 1] + off) << 21) | (ijk[:, 2] + off)
    _, inv = np.unique(keys, return_inverse=True)
    n_u = int(inv.max()) + 1
    out = np.zeros((n_u, 3), dtype=np.float64)
    cnt = np.bincount(inv, minlength=n_u).astype(np.float64)
    for d in range(3):
        out[:, d] = np.bincount(inv, weights=pts_w[:, d], minlength=n_u) / cnt
    return out


def extract_bimodal_foreground(
    views: Sequence[CalibratedViewAdapter],
    roi_center_xyz_m: Sequence[float],
    radius_m: float,
    *,
    cursor: Any | None = None,
    camera_ids: Sequence[str] | None = None,
    min_separation_m: float = 0.004,
    min_foreground_pixels: int = 12,
    occluder_margin_m: float = 0.015,
) -> BimodalForegroundProfile:
    """Isolate 1-15 mm foreground points inside a 3D ROI sphere with bimodal depth background rejection."""
    t0 = time.perf_counter()
    center = np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)
    if not np.isfinite(center).all():
        raise ValueError("roi_center_xyz_m must contain finite 3D coordinates")
    rad = float(radius_m)
    if not math.isfinite(rad) or rad <= 0.0:
        raise ValueError("radius_m must be finite and positive")
    center_t = (float(center[0]), float(center[1]), float(center[2]))

    selected = [v for v in views if camera_ids is None or v.camera_id in camera_ids]
    if not selected:
        return BimodalForegroundProfile(
            roi_center_xyz_m=center_t,
            radius_m=rad,
            cursor=cursor,
            is_bimodal=False,
            foreground_depth_range_m=None,
            background_depth_median_m=None,
            fg_bg_separation_m=None,
            foreground_points_xyz_m=np.zeros((0, 3), dtype=np.float64),
            foreground_normals_xyz=None,
            foreground_pixel_count=0,
            observing_camera_ids=(),
            observability="unknown",
            reason="no_calibrated_views_available",
        )

    vis_cams: list[str] = []
    occ_cams: list[str] = []
    masked_cams: list[str] = []
    oof_cams: list[str] = []
    fg_chunks: list[np.ndarray] = []
    fg_z_chunks: list[np.ndarray] = []
    bg_meds: list[float] = []
    seps: list[float] = []
    cam_origins: list[np.ndarray] = []
    any_bimodal = False
    total_fg_px = 0

    for view in selected:
        insp = _inspect_precision_roi_view(
            view,
            center,
            rad,
            min_separation_m=min_separation_m,
            occluder_margin_m=occluder_margin_m,
        )
        st = insp["status"]
        if st == "visible":
            vis_cams.append(view.camera_id)
            cam_origins.append(insp["cam_origin"])
            if insp["is_bimodal"]:
                any_bimodal = True
                if insp["bg_med"] is not None:
                    bg_meds.append(float(insp["bg_med"]))
                if insp["sep"] is not None:
                    seps.append(float(insp["sep"]))
            if len(insp["fg_pts"]):
                fg_chunks.append(insp["fg_pts"])
                fg_z_chunks.append(insp["fg_zs"])
                total_fg_px += int(insp["fg_pixels"])
        elif st == "occluded":
            occ_cams.append(view.camera_id)
        elif st == "masked":
            masked_cams.append(view.camera_id)
        else:
            oof_cams.append(view.camera_id)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not vis_cams:
        obs_st = "occluded" if occ_cams else "unknown"
        return BimodalForegroundProfile(
            roi_center_xyz_m=center_t,
            radius_m=rad,
            cursor=cursor,
            is_bimodal=False,
            foreground_depth_range_m=None,
            background_depth_median_m=None,
            fg_bg_separation_m=None,
            foreground_points_xyz_m=np.zeros((0, 3), dtype=np.float64),
            foreground_normals_xyz=None,
            foreground_pixel_count=0,
            observing_camera_ids=(),
            observability=obs_st,
            reason="roi_occluded_by_foreground" if occ_cams else "roi_masked_or_out_of_fov",
            metrics={
                "occluded_cameras": occ_cams,
                "masked_cameras": masked_cams,
                "out_of_fov_cameras": oof_cams,
                "latency_ms": round(elapsed_ms, 4),
            },
        )

    if not fg_chunks:
        return BimodalForegroundProfile(
            roi_center_xyz_m=center_t,
            radius_m=rad,
            cursor=cursor,
            is_bimodal=any_bimodal,
            foreground_depth_range_m=None,
            background_depth_median_m=float(np.median(bg_meds)) if bg_meds else None,
            fg_bg_separation_m=float(np.median(seps)) if seps else None,
            foreground_points_xyz_m=np.zeros((0, 3), dtype=np.float64),
            foreground_normals_xyz=None,
            foreground_pixel_count=0,
            observing_camera_ids=tuple(vis_cams),
            observability="weak_signal",
            reason="no_foreground_points_inside_roi_sphere",
            metrics={"latency_ms": round(elapsed_ms, 4)},
        )

    raw_fg = np.vstack(fg_chunks)
    raw_zs = np.concatenate(fg_z_chunks)
    fused_pts = _dedup_micro_voxels(raw_fg, pitch_m=0.0015) if len(vis_cams) >= 2 else raw_fg
    # Cross-view free-space contradiction rejection: discard floating ghost points carved strictly free
    # across a 3x3 pixel window in another visible camera (preserves crisp thin 3-4 mm silhouettes).
    if len(vis_cams) >= 2 and len(fused_pts) >= 6:
        vis_view_objs = [v for v in selected if v.camera_id in vis_cams]
        contradicted = np.zeros((len(fused_pts),), dtype=bool)
        for v_other in vis_view_objs:
            u_o, v_o, z_o = v_other.project_world_points(fused_pts)
            ho, wo = v_other.height, v_other.width
            u_center = np.rint(u_o)
            v_center = np.rint(v_o)
            in_o = (
                (z_o >= v_other.min_depth_m)
                & (z_o <= v_other.max_depth_m)
                & (u_center >= 1)
                & (u_center < wo - 1)
                & (v_center >= 1)
                & (v_center < ho - 1)
            )
            if not np.any(in_o):
                continue
            idx_o = np.flatnonzero(in_o)
            ui = u_center[idx_o].astype(np.intp)
            vi = v_center[idx_o].astype(np.intp)
            # Check 3x3 neighborhood minimum observed depth so sub-pixel thin edges are never falsely carved
            z_min_3x3 = np.full((len(idx_o),), np.inf, dtype=np.float64)
            any_val = np.zeros((len(idx_o),), dtype=bool)
            for dv in (-1, 0, 1):
                for du in (-1, 0, 1):
                    val_n, zn = v_other.effective_valid_at(vi + dv, ui + du)
                    any_val |= val_n
                    z_min_3x3 = np.where(val_n & (zn < z_min_3x3), zn, z_min_3x3)
            carved = any_val & (z_min_3x3 > (z_o[idx_o] + 0.015))
            if np.any(carved):
                contradicted[idx_o[carved]] = True
        kept = fused_pts[~contradicted]
        if len(kept) >= 4:
            fused_pts = kept

    # Estimate global local surface normal oriented toward mean observing camera
    normals: np.ndarray | None = None
    if len(fused_pts) >= 6:
        centered = fused_pts - fused_pts.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / float(len(centered))
        _, evecs = np.linalg.eigh(cov)
        n_vec = evecs[:, 0].astype(np.float64)
        nrm = float(np.linalg.norm(n_vec))
        if nrm > 1e-9:
            n_vec /= nrm
            mean_cam = np.mean(np.stack(cam_origins, axis=0), axis=0)
            if float(np.dot(n_vec, mean_cam - center)) < 0.0:
                n_vec = -n_vec
            normals = np.broadcast_to(n_vec[None, :], fused_pts.shape).copy()

    obs_status = "sufficient" if total_fg_px >= int(min_foreground_pixels) else "weak_signal"
    return BimodalForegroundProfile(
        roi_center_xyz_m=center_t,
        radius_m=rad,
        cursor=cursor,
        is_bimodal=any_bimodal,
        foreground_depth_range_m=(float(raw_zs.min()), float(raw_zs.max())),
        background_depth_median_m=float(np.median(bg_meds)) if bg_meds else None,
        fg_bg_separation_m=float(np.median(seps)) if seps else None,
        foreground_points_xyz_m=fused_pts,
        foreground_normals_xyz=normals,
        foreground_pixel_count=total_fg_px,
        observing_camera_ids=tuple(vis_cams),
        observability=obs_status,
        reason="bimodal_foreground_isolated" if any_bimodal else "unimodal_roi_surface_extracted",
        metrics={
            "occluded_cameras": occ_cams,
            "masked_cameras": masked_cams,
            "fused_point_count": int(len(fused_pts)),
            "latency_ms": round(elapsed_ms, 4),
        },
    )


def _fit_circle_2d_robust(xy: np.ndarray) -> tuple[float, float, float, float, int]:
    """Robust Kåsa algebraic circle fit with 1-pass MAD inlier trimming.

    Returns ``(cx, cy, radius, rmse, inlier_count)``.
    """
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 4:
        c = pts.mean(axis=0) if len(pts) else np.zeros(2)
        return float(c[0]), float(c[1]), 0.0, 0.0, len(pts)

    def _solve(p: np.ndarray) -> tuple[float, float, float]:
        # Solve [2x, 2y, 1] [cx, cy, c0]^T = x^2 + y^2
        A = np.column_stack([2.0 * p[:, 0], 2.0 * p[:, 1], np.ones(len(p), dtype=np.float64)])
        b = p[:, 0] ** 2 + p[:, 1] ** 2
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
        r2 = max(1e-10, float(sol[2]) + cx * cx + cy * cy)
        return cx, cy, math.sqrt(r2)

    cx, cy, r = _solve(pts)
    res = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    med_res = float(np.median(res))
    mad = float(np.median(np.abs(res - med_res)))
    inliers = res <= max(0.0025, med_res + 2.8 * max(mad, 0.0006))
    if int(np.sum(inliers)) >= 5:
        cx, cy, r = _solve(pts[inliers])
        res_in = np.abs(np.hypot(pts[inliers, 0] - cx, pts[inliers, 1] - cy) - r)
        return cx, cy, r, float(np.sqrt(np.mean(res_in ** 2))), int(np.sum(inliers))
    return cx, cy, r, float(np.sqrt(np.mean(res ** 2))), len(pts)


def _sample_cavity_depth_at_center(
    views: Sequence[CalibratedViewAdapter],
    rim_center_w: np.ndarray,
    rim_radius_m: float,
    rim_normal_w: np.ndarray,
) -> float | None:
    """Measure interior depth drop relative to rim center along ``-rim_normal_w``."""
    # Construct two tangent axes orthogonal to rim_normal_w
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(rim_normal_w[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(rim_normal_w, ref)
    t1 /= max(float(np.linalg.norm(t1)), 1e-9)
    t2 = np.cross(rim_normal_w, t1)
    r_in = 0.30 * max(0.003, float(rim_radius_m))
    probes = np.vstack(
        [
            rim_center_w,
            rim_center_w + r_in * t1,
            rim_center_w - r_in * t1,
            rim_center_w + r_in * t2,
            rim_center_w - r_in * t2,
        ]
    )
    drops: list[float] = []
    for view in views:
        u, v, z_exp = view.project_world_points(probes)
        h, w = view.height, view.width
        in_fov = (z_exp >= view.min_depth_m) & (z_exp <= view.max_depth_m) & (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
        if not np.any(in_fov):
            continue
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        val, z_sampled = view.effective_valid_at(vi, ui)
        if not np.any(val):
            continue
        z_obs = z_sampled[val]
        # Reconstruct world interior points from observed depth and project drop onto -rim_normal_w
        K = view.intrinsics_3x3
        u_v = u[in_fov][val]
        v_v = v[in_fov][val]
        pts_c = np.column_stack([(u_v - K[0, 2]) * z_obs / K[0, 0], (v_v - K[1, 2]) * z_obs / K[1, 1], z_obs])
        pts_w = pts_c @ view.world_from_camera_4x4[:3, :3].T + view.world_from_camera_4x4[:3, 3][None, :]
        signed_drop = -((pts_w - rim_center_w[None, :]) @ rim_normal_w)
        drops.extend(signed_drop.tolist())
    return float(np.median(drops)) if drops else None


def measure_precision_feature(
    views: Sequence[CalibratedViewAdapter],
    roi_center_xyz_m: Sequence[float],
    radius_m: float,
    *,
    expected_kind: str | None = None,
    cursor: Any | None = None,
    camera_ids: Sequence[str] | None = None,
    min_separation_m: float = 0.004,
) -> PrecisionFeature3D | None:
    """Measure a sub-centimeter (1-15 mm) 3D primitive from bimodal-isolated foreground points."""
    requested_expected_kind: str | None = None
    expected_kind_fallback = False
    if expected_kind is not None and expected_kind not in PRECISION_FEATURE_KINDS:
        requested_expected_kind = str(expected_kind)
        expected_kind_fallback = True
        expected_kind = None
    t0 = time.perf_counter()
    selected = [v for v in views if camera_ids is None or v.camera_id in camera_ids]
    fg = extract_bimodal_foreground(
        selected,
        roi_center_xyz_m,
        radius_m,
        cursor=cursor,
        min_separation_m=min_separation_m,
        min_foreground_pixels=8,
    )
    if fg.observability in ("occluded", "unknown") or len(fg.foreground_points_xyz_m) < 8:
        return None

    pts = fg.foreground_points_xyz_m
    mean_p = pts.mean(axis=0)
    centered = pts - mean_p[None, :]
    cov = (centered.T @ centered) / float(len(centered))
    evals, evecs = np.linalg.eigh(cov)
    # Eigenvalues ascending: evals[0] <= evals[1] <= evals[2]
    e_min = evecs[:, 0].astype(np.float64)
    e_mid = evecs[:, 1].astype(np.float64)
    e_max = evecs[:, 2].astype(np.float64)

    # Precompute planar spans & one-sidedness so flat horizontal top faces of solid blocks
    # (e.g. a 6.8 x 6.8 cm cube top) are honestly classified as `planar_ledge` rather than `thin_wall` (0.001 m).
    n_plane_u = e_min / max(float(np.linalg.norm(e_min)), 1e-9)
    proj_plane = centered @ n_plane_u
    plane_thickness_m = max(0.001, float(np.percentile(proj_plane, 96) - np.percentile(proj_plane, 4)))
    span_mid_m = float(np.percentile(centered @ e_mid, 98) - np.percentile(centered @ e_mid, 2))
    span_max_m = float(np.percentile(centered @ e_max, 98) - np.percentile(centered @ e_max, 2))
    obs_views = [v for v in selected if v.camera_id in fg.observing_camera_ids] or selected
    cam_sides = [float(np.dot(v.world_from_camera_4x4[:3, 3] - mean_p, n_plane_u)) for v in obs_views]
    two_sided_plane = any(s > 0.02 for s in cam_sides) and any(s < -0.02 for s in cam_sides)
    is_single_sided_horizontal_top = (
        abs(float(n_plane_u[2])) >= 0.85
        and span_mid_m >= 0.020
        and not two_sided_plane
        and plane_thickness_m <= 0.004
    )

    # Auto-classify if expected_kind is None
    kind = expected_kind
    if kind is None:
        if evals[2] / max(evals[1], 1e-10) >= 3.5:
            kind = "thin_rod"
        elif evals[0] / max(evals[1], 1e-10) <= 0.12:
            # Check if ring/bore cavity exists at center
            n_up = e_min if e_min[2] >= 0.0 else -e_min
            cav = _sample_cavity_depth_at_center(selected, mean_p, radius_m * 0.6, n_up)
            if cav is not None and cav >= 0.005:
                kind = "rim_ring"
            elif is_single_sided_horizontal_top:
                kind = "planar_ledge"
            else:
                kind = "thin_wall"
        else:
            kind = "planar_ledge" if is_single_sided_horizontal_top else "thin_wall"

    obs_flag = "verified" if len(fg.observing_camera_ids) >= 2 else "partial"
    extra: dict[str, Any] = {
        "is_bimodal": fg.is_bimodal,
        "fg_bg_separation_m": fg.fg_bg_separation_m,
        "observing_camera_ids": list(fg.observing_camera_ids),
    }
    if expected_kind_fallback:
        extra["requested_expected_kind"] = requested_expected_kind
        extra["expected_kind_fallback"] = True

    if kind == "thin_rod":
        axis = e_max / max(float(np.linalg.norm(e_max)), 1e-9)
        if axis[2] < -1e-9 or (abs(axis[2]) <= 1e-9 and axis[0] < 0.0):
            axis = -axis
        proj_ax = centered @ axis
        length_m = float(np.percentile(proj_ax, 98) - np.percentile(proj_ax, 2))
        perp = centered - np.outer(proj_ax, axis)
        # Measure transverse diameter along the principal cross-section axis (robust on single-side top views)
        p_mid = perp @ e_mid
        p_min = perp @ e_min
        span_mid = float(np.percentile(p_mid, 98) - np.percentile(p_mid, 2))
        span_min = float(np.percentile(p_min, 98) - np.percentile(p_min, 2))
        diam_m = max(span_mid, span_min, 0.001)
        # Re-center cleanly at the midpoint of the spine and transverse median
        mid_ax = 0.5 * (float(np.percentile(proj_ax, 98)) + float(np.percentile(proj_ax, 2)))
        mid_m = 0.5 * (float(np.percentile(p_mid, 98)) + float(np.percentile(p_mid, 2)))
        mid_n = 0.5 * (float(np.percentile(p_min, 98)) + float(np.percentile(p_min, 2)))
        center_fit = mean_p + mid_ax * axis + mid_m * e_mid + mid_n * e_min
        rad_dist = np.linalg.norm(perp, axis=1)
        rmse = float(np.sqrt(np.mean((rad_dist - 0.5 * diam_m) ** 2)))
        extra["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
        return PrecisionFeature3D(
            kind="thin_rod",
            center_xyz_m=(float(center_fit[0]), float(center_fit[1]), float(center_fit[2])),
            axis_unit_xyz=(float(axis[0]), float(axis[1]), float(axis[2])),
            secondary_axis_xyz=(float(e_mid[0]), float(e_mid[1]), float(e_mid[2])),
            primary_size_m=diam_m,
            secondary_size_m=length_m,
            fit_rmse_m=rmse,
            inlier_count=int(len(pts)),
            observability="verified" if len(pts) >= 12 else "partial",
            cursor=cursor,
            metrics=extra,
        )

    if kind in ("rim_ring", "bore_hole"):
        # Rim normal points upward (+Z hemisphere)
        n_rim = e_min / max(float(np.linalg.norm(e_min)), 1e-9)
        if abs(float(n_rim[2])) < 0.45:
            # Prefer vertical rim normal if vertical walls dominate PCA
            n_rim = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        elif n_rim[2] < 0.0:
            n_rim = -n_rim
        proj_n = (pts - mean_p[None, :]) @ n_rim
        z_hi = float(np.percentile(proj_n, 98))
        band = max(0.005, min(0.012, 0.30 * float(proj_n.max() - proj_n.min() + 1e-4)))
        rim_pts = pts[proj_n >= (z_hi - band)]
        if len(rim_pts) < 6:
            rim_pts = pts

        # Build local orthonormal basis (u_ax, v_ax, n_rim)
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(n_rim[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(n_rim, ref)
        u_ax /= max(float(np.linalg.norm(u_ax)), 1e-9)
        v_ax = np.cross(n_rim, u_ax)

        rim_rel = rim_pts - mean_p[None, :]
        xy_2d = np.column_stack([rim_rel @ u_ax, rim_rel @ v_ax])
        cx_2d, cy_2d, r_fit, rmse, n_in = _fit_circle_2d_robust(xy_2d)
        rim_plane_h = float(np.median(rim_rel @ n_rim))
        center_w = mean_p + cx_2d * u_ax + cy_2d * v_ax + rim_plane_h * n_rim

        # For bore_hole on a flat plate with circular opening, extract the EXACT 1-pixel inner bore lip
        # (foreground plate pixels 8-adjacent to the enclosed recessed cavity component) so ROI centering
        # never biases the fitted bore center or diameter!
        if kind == "bore_hole":
            lip_world_chunks: list[np.ndarray] = []
            half_px_sizes: list[float] = []
            roi_c_arr = np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)
            for view in selected:
                insp = _inspect_precision_roi_view(view, roi_c_arr, radius_m, min_separation_m=min_separation_m)
                if insp["status"] != "visible" or not insp["is_bimodal"]:
                    continue
                v0, v1, u0, u1, vc_l, uc_l, z_c_v, fx_v, fy_v, cx_v, cy_v, z_thr_v, fg_up_v = insp["patch_meta"]
                unocc = insp["unocc_disk"]
                d_sub = insp["depth_sub"]
                fg_2d = unocc & (d_sub <= fg_up_v)
                bg_2d = unocc & (d_sub > z_thr_v)
                if int(np.sum(bg_2d)) < 4 or int(np.sum(fg_2d)) < 8:
                    continue
                lbl, n_comp = ndimage.label(bg_2d)
                if n_comp <= 0:
                    continue
                # Border pixels of the ROI patch / disk perimeter
                h_s, w_s = bg_2d.shape
                border = np.zeros_like(bg_2d, dtype=bool)
                border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
                border |= ~ndimage.binary_erosion(unocc, iterations=1)
                best_k = -1
                best_score = (2, float("inf"))  # (touches_border, dist_to_roi_center)
                for k in range(1, n_comp + 1):
                    comp = lbl == k
                    if int(np.sum(comp)) < 4:
                        continue
                    touches = 1 if np.any(comp & border) else 0
                    vs_c, us_c = np.nonzero(comp)
                    dist_c = float(math.hypot(float(vs_c.mean()) - vc_l, float(us_c.mean()) - uc_l))
                    cand = (touches, dist_c)
                    if cand < best_score:
                        best_score = cand
                        best_k = k
                if best_k <= 0:
                    continue
                hole_2d = lbl == best_k
                lip_2d = fg_2d & ndimage.binary_dilation(hole_2d, structure=np.ones((3, 3), dtype=bool))
                vs_l, us_l = np.nonzero(lip_2d)
                if len(vs_l) < 6:
                    continue
                zl = d_sub[vs_l, us_l]
                u_abs = (u0 + us_l).astype(np.float64)
                v_abs = (v0 + vs_l).astype(np.float64)
                pts_c = np.column_stack([(u_abs - cx_v) * zl / fx_v, (v_abs - cy_v) * zl / fy_v, zl])
                pts_w_l = pts_c @ view.world_from_camera_4x4[:3, :3].T + view.world_from_camera_4x4[:3, 3][None, :]
                lip_world_chunks.append(pts_w_l)
                half_px_sizes.append(0.5 * float(np.median(zl)) / max(fx_v, fy_v, 1.0))

            if lip_world_chunks:
                lip_w = np.vstack(lip_world_chunks)
                lip_rel = lip_w - mean_p[None, :]
                lip_xy = np.column_stack([lip_rel @ u_ax, lip_rel @ v_ax])
                if len(lip_xy) >= 6:
                    cx_2d, cy_2d, r_lip, rmse, n_in = _fit_circle_2d_robust(lip_xy)
                    # Compensate half-pixel outer-lip discretization offset
                    r_fit = max(0.001, r_lip - float(np.median(half_px_sizes)))
                    rim_plane_h = float(np.median(lip_rel @ n_rim))
                    center_w = mean_p + cx_2d * u_ax + cy_2d * v_ax + rim_plane_h * n_rim

        cavity_depth = _sample_cavity_depth_at_center(selected, center_w, r_fit, n_rim)
        extra["cavity_verified"] = bool(cavity_depth is not None and cavity_depth >= 0.004)
        extra["cavity_depth_m"] = round(float(cavity_depth), 5) if cavity_depth is not None else None
        extra["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
        return PrecisionFeature3D(
            kind=kind,
            center_xyz_m=(float(center_w[0]), float(center_w[1]), float(center_w[2])),
            axis_unit_xyz=(float(n_rim[0]), float(n_rim[1]), float(n_rim[2])),
            secondary_axis_xyz=(float(u_ax[0]), float(u_ax[1]), float(u_ax[2])),
            primary_size_m=float(2.0 * r_fit),
            secondary_size_m=float(cavity_depth) if cavity_depth is not None and cavity_depth > 0.0 else None,
            fit_rmse_m=rmse,
            inlier_count=int(n_in),
            observability="verified" if extra["cavity_verified"] else "partial",
            cursor=cursor,
            metrics=extra,
        )

    if kind == "slot_groove":
        # Separate raised parallel rim lips from recessed groove floor using raw ROI points
        all_chunks: list[np.ndarray] = []
        for view in selected:
            insp = _inspect_precision_roi_view(view, np.asarray(roi_center_xyz_m, dtype=np.float64), radius_m, min_separation_m=min_separation_m)
            if insp["status"] == "visible" and len(insp["all_pts"]):
                d3 = np.linalg.norm(insp["all_pts"] - np.asarray(roi_center_xyz_m)[None, :], axis=1)
                all_chunks.append(insp["all_pts"][d3 <= (radius_m + 0.015)])
        slot_pts = np.vstack(all_chunks) if all_chunks else pts
        if len(slot_pts) < 10:
            return None
        z_s = slot_pts[:, 2]
        is_bi, z_split, z_lo_med, z_hi_med = _otsu_bimodal_depth_split(-z_s, min_separation_m=min_separation_m)
        # Note: negated Z means "near" = higher Z (rim), "far" = lower Z (floor)
        z_rim_cut = -z_split
        floor_pts = slot_pts[z_s < z_rim_cut]
        rim_pts = slot_pts[z_s >= z_rim_cut]
        if not is_bi or len(floor_pts) < 5 or len(rim_pts) < 6:
            return None
        groove_depth = float(np.median(rim_pts[:, 2]) - np.median(floor_pts[:, 2]))
        if groove_depth < float(min_separation_m):
            return None
        # Fit slot longitudinal direction from recessed floor XY PCA
        f_xy = floor_pts[:, :2]
        f_mean = f_xy.mean(axis=0)
        f_cent = f_xy - f_mean[None, :]
        _, f_evecs = np.linalg.eigh((f_cent.T @ f_cent) / float(len(f_cent)))
        slot_dir_2d = f_evecs[:, 1]
        slot_perp_2d = f_evecs[:, 0]
        slot_dir = np.array([float(slot_dir_2d[0]), float(slot_dir_2d[1]), 0.0], dtype=np.float64)
        slot_perp = np.array([float(slot_perp_2d[0]), float(slot_perp_2d[1]), 0.0], dtype=np.float64)
        # Measure perpendicular width of the floor channel
        perp_f = f_cent @ slot_perp_2d
        slot_width = float(np.percentile(perp_f, 96) - np.percentile(perp_f, 4))
        slot_len = float(np.percentile(f_cent @ slot_dir_2d, 96) - np.percentile(f_cent @ slot_dir_2d, 4))
        mid_perp = 0.5 * (float(np.percentile(perp_f, 96)) + float(np.percentile(perp_f, 4)))
        c_xy = f_mean + mid_perp * slot_perp_2d
        c_z = float(np.median(rim_pts[:, 2]))  # Entry plane Z at rim top
        extra["slot_length_m"] = round(slot_len, 5)
        extra["groove_floor_z_m"] = round(float(np.median(floor_pts[:, 2])), 5)
        extra["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
        return PrecisionFeature3D(
            kind="slot_groove",
            center_xyz_m=(float(c_xy[0]), float(c_xy[1]), c_z),
            axis_unit_xyz=(0.0, 0.0, 1.0),
            secondary_axis_xyz=(float(slot_dir[0]), float(slot_dir[1]), float(slot_dir[2])),
            primary_size_m=max(0.001, slot_width),
            secondary_size_m=groove_depth,
            fit_rmse_m=float(np.std(floor_pts[:, 2])),
            inlier_count=int(len(floor_pts)),
            observability="verified",
            cursor=cursor,
            metrics=extra,
        )

    # Default: `thin_wall` or `planar_ledge`
    if kind == "thin_wall" and is_single_sided_horizontal_top:
        # Honest rejection: a single-sided wide horizontal top face (e.g. solid cube top) has no
        # measured wall thickness and must never be reported as a 1 mm `thin_wall`.
        return None
    n_wall = n_plane_u
    if kind == "planar_ledge" and n_wall[2] < 0.0:
        n_wall = -n_wall
    proj_w = centered @ n_wall
    thickness_m = plane_thickness_m
    span_m = span_max_m
    rmse = float(np.sqrt(np.mean(proj_w ** 2)))
    extra["single_sided_plane"] = not two_sided_plane
    extra["plane_thickness_spread_m"] = round(thickness_m, 5)
    extra["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
    if kind == "planar_ledge":
        return PrecisionFeature3D(
            kind="planar_ledge",
            center_xyz_m=(float(mean_p[0]), float(mean_p[1]), float(mean_p[2])),
            axis_unit_xyz=(float(n_wall[0]), float(n_wall[1]), float(n_wall[2])),
            secondary_axis_xyz=(float(e_max[0]), float(e_max[1]), float(e_max[2])),
            primary_size_m=max(0.001, span_mid_m),
            secondary_size_m=max(0.001, span_m),
            fit_rmse_m=rmse,
            inlier_count=int(len(pts)),
            observability=obs_flag,
            cursor=cursor,
            metrics=extra,
        )
    return PrecisionFeature3D(
        kind=kind,
        center_xyz_m=(float(mean_p[0]), float(mean_p[1]), float(mean_p[2])),
        axis_unit_xyz=(float(n_wall[0]), float(n_wall[1]), float(n_wall[2])),
        secondary_axis_xyz=(float(e_max[0]), float(e_max[1]), float(e_max[2])),
        primary_size_m=thickness_m,
        secondary_size_m=span_m,
        fit_rmse_m=rmse,
        inlier_count=int(len(pts)),
        observability=obs_flag,
        cursor=cursor,
        metrics=extra,
    )


def _check_seam_visibility(
    views: Sequence[CalibratedViewAdapter],
    seam_center_w: np.ndarray,
    seam_radius_m: float,
    *,
    occluder_margin_m: float = 0.015,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify whether the mating entry seam is genuinely visible (unoccluded/unmasked) in >=1 view."""
    if not views:
        return False, "no_views", {}
    vis_cams: list[str] = []
    occ_cams: list[str] = []
    masked_cams: list[str] = []
    oof_cams: list[str] = []
    for view in views:
        insp = _inspect_precision_roi_view(view, seam_center_w, seam_radius_m, occluder_margin_m=occluder_margin_m)
        st = insp["status"]
        if st == "visible":
            vis_cams.append(view.camera_id)
        elif st == "occluded":
            occ_cams.append(view.camera_id)
        elif st == "masked":
            masked_cams.append(view.camera_id)
        else:
            oof_cams.append(view.camera_id)
    info = {
        "visible_cameras": vis_cams,
        "occluded_cameras": occ_cams,
        "masked_cameras": masked_cams,
        "out_of_fov_cameras": oof_cams,
    }
    if vis_cams:
        return True, "visible", info
    if occ_cams:
        return False, "occluded", info
    if masked_cams:
        return False, "masked", info
    return False, "out_of_fov", info


def _verify_preobserved_stationary_feature(
    views: Sequence[CalibratedViewAdapter],
    feature: PrecisionFeature3D,
    *,
    anchor_shift_tol_m: float = 0.008,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify that a pre-observed stationary ``PrecisionFeature3D`` from an earlier revision in the
    same epoch has neither moved nor lost its mating geometry in the current calibrated views.
    """
    f_center = np.asarray(feature.center_xyz_m, dtype=np.float64).reshape(3)
    f_axis = np.asarray(feature.axis_unit_xyz, dtype=np.float64).reshape(3)
    f_axis = f_axis / max(float(np.linalg.norm(f_axis)), 1e-9)
    d_prim = max(0.003, float(feature.primary_size_m))
    l_sec = max(0.010, float(feature.secondary_size_m or 0.04))
    r_check = max(0.032, 1.65 * d_prim, 0.65 * l_sec)

    pts_chunks: list[np.ndarray] = []
    any_free = False
    for view in views:
        u_c, v_c, z_c = view.project_world_points(f_center.reshape(1, 3))
        zc = float(z_c[0])
        if not np.isfinite(zc) or zc < view.min_depth_m or zc > view.max_depth_m:
            continue
        uc, vc = float(u_c[0]), float(v_c[0])
        fx = float(view.intrinsics_3x3[0, 0])
        fy = float(view.intrinsics_3x3[1, 1])
        ru = int(math.ceil(r_check * fx / max(zc, 0.05))) + 2
        rv = int(math.ceil(r_check * fy / max(zc, 0.05))) + 2
        u0 = max(0, int(math.floor(uc)) - ru)
        u1 = min(view.width, int(math.ceil(uc)) + ru + 1)
        v0 = max(0, int(math.floor(vc)) - rv)
        v1 = min(view.height, int(math.ceil(vc)) + rv + 1)
        if u1 <= u0 or v1 <= v0:
            continue
        # Quick center free-space check (strictly only when feature center projects inside image bounds!)
        if 0.0 <= uc < float(view.width) and 0.0 <= vc < float(view.height):
            ui_c = int(np.clip(round(uc), 0, view.width - 1))
            vi_c = int(np.clip(round(vc), 0, view.height - 1))
            val_c, z_obs_c = view.effective_valid_at(np.array([vi_c], dtype=np.int32), np.array([ui_c], dtype=np.int32))
            if bool(val_c[0]) and float(z_obs_c[0]) > zc + 0.015:
                any_free = True
            elif (
                not bool(val_c[0])
                and view.far_plane_is_free_space
                and bool(view.far_plane_free_at(np.array([vi_c], dtype=np.int32), np.array([ui_c], dtype=np.int32))[0])
            ):
                any_free = True
        vv, uu = np.mgrid[v0:v1, u0:u1]
        v_flat = vv.ravel().astype(np.int32)
        u_flat = uu.ravel().astype(np.int32)
        val, z_obs = view.effective_valid_at(v_flat, u_flat)
        if not np.any(val):
            continue
        u_v = u_flat[val].astype(np.float64)
        v_v = v_flat[val].astype(np.float64)
        z_v = z_obs[val]
        cx_i = float(view.intrinsics_3x3[0, 2])
        cy_i = float(view.intrinsics_3x3[1, 2])
        pts_cam = np.column_stack([(u_v - cx_i) * z_v / fx, (v_v - cy_i) * z_v / fy, z_v])
        pts_w = pts_cam @ view.world_from_camera_4x4[:3, :3].T + view.world_from_camera_4x4[:3, 3]
        dist2 = np.sum((pts_w - f_center[None, :]) ** 2, axis=1)
        inside = dist2 <= (r_check * r_check)
        if np.any(inside):
            pts_chunks.append(pts_w[inside])

    if not pts_chunks:
        reason = "female_stationary_anchor_absent_or_moved" if any_free else "female_stationary_anchor_unobserved"
        return False, reason, {"live_roi_points": 0, "observed_free": any_free}

    pts = np.vstack(pts_chunks)
    rel = pts - f_center[None, :]
    dz = rel @ f_axis
    perp = rel - np.outer(dz, f_axis)
    r_perp = np.linalg.norm(perp, axis=1)

    if feature.kind in ("bore_hole", "rim_ring"):
        rim_mask = (r_perp >= 0.52 * d_prim) & (r_perp <= 1.50 * d_prim) & (np.abs(dz) <= 0.030)
        if int(np.sum(rim_mask)) < 6:
            return False, "female_stationary_anchor_moved_or_absent", {"rim_points": int(np.sum(rim_mask))}
        rim_dz_med = float(np.median(dz[rim_mask]))
        if abs(rim_dz_med) > float(anchor_shift_tol_m):
            return False, "female_stationary_anchor_moved", {"rim_dz_median_m": round(rim_dz_med, 5)}
        # Ensure cavity is still open OR occupied by an approaching/inserted protruding peg (never a flat sealed plate!)
        cav = _sample_cavity_depth_at_center(views, f_center, 0.5 * d_prim, f_axis)
        if cav is not None:
            if abs(float(cav)) >= 0.004:
                return True, "preobserved_opening_stationary_verified", {
                    "rim_dz_median_m": round(rim_dz_med, 5),
                    "live_cavity_delta_m": round(float(cav), 5),
                }
            return False, "female_cavity_no_longer_verified", {
                "rim_dz_median_m": round(rim_dz_med, 5),
                "live_cavity_delta_m": round(float(cav), 5),
            }
        inner_mask = r_perp <= 0.45 * d_prim
        if int(np.sum(inner_mask)) >= 4:
            dz_in = dz[inner_mask]
            if float(np.percentile(dz_in, 10)) <= -0.004 or float(np.percentile(dz_in, 90)) >= 0.004:
                return True, "preobserved_opening_stationary_verified", {"rim_dz_median_m": round(rim_dz_med, 5)}
        return False, "female_cavity_no_longer_verified", {"rim_dz_median_m": round(rim_dz_med, 5)}

    if feature.kind == "slot_groove":
        if feature.secondary_axis_xyz is not None:
            u_f = np.asarray(feature.secondary_axis_xyz, dtype=np.float64)
            u_f = u_f - float(np.dot(u_f, f_axis)) * f_axis
            if float(np.linalg.norm(u_f)) < 1e-6:
                ref = np.array([1.0, 0.0, 0.0]) if abs(float(f_axis[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
                u_f = np.cross(f_axis, ref)
        else:
            ref = np.array([1.0, 0.0, 0.0]) if abs(float(f_axis[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
            u_f = np.cross(f_axis, ref)
        u_f /= max(float(np.linalg.norm(u_f)), 1e-9)
        v_f = np.cross(f_axis, u_f)
        v_f /= max(float(np.linalg.norm(v_f)), 1e-9)
        lat_u = rel @ u_f
        lat_v = rel @ v_f
        sh_mask = (np.abs(lat_v) >= 0.52 * d_prim) & (np.abs(lat_v) <= 2.0 * d_prim) & (np.abs(lat_u) <= 0.60 * l_sec) & (np.abs(dz) <= 0.030)
        if int(np.sum(sh_mask)) < 6:
            return False, "female_stationary_anchor_moved_or_absent", {"shoulder_points": int(np.sum(sh_mask))}
        sh_dz = float(np.median(dz[sh_mask]))
        if abs(sh_dz) > float(anchor_shift_tol_m):
            return False, "female_stationary_anchor_moved", {"shoulder_dz_median_m": round(sh_dz, 5)}
        cav = _sample_cavity_depth_at_center(views, f_center, 0.45 * d_prim, f_axis)
        if cav is not None:
            if abs(float(cav)) >= 0.0035:
                return True, "preobserved_slot_stationary_verified", {
                    "shoulder_dz_median_m": round(sh_dz, 5),
                    "live_cavity_delta_m": round(float(cav), 5),
                }
            return False, "female_cavity_no_longer_verified", {
                "shoulder_dz_median_m": round(sh_dz, 5),
                "live_cavity_delta_m": round(float(cav), 5),
            }
        inner_slot = (np.abs(lat_v) <= 0.45 * d_prim) & (np.abs(lat_u) <= 0.50 * l_sec)
        if int(np.sum(inner_slot)) >= 4:
            dz_in = dz[inner_slot]
            if float(np.percentile(dz_in, 10)) <= -0.0035 or float(np.percentile(dz_in, 90)) >= 0.0035:
                return True, "preobserved_slot_stationary_verified", {"shoulder_dz_median_m": round(sh_dz, 5)}
        return False, "female_cavity_no_longer_verified", {"shoulder_dz_median_m": round(sh_dz, 5)}

    if feature.kind == "thin_rod":
        core_r = max(0.008, 0.75 * d_prim)
        core_mask = (r_perp <= core_r) & (np.abs(dz) <= 0.55 * l_sec + 0.010)
        if int(np.sum(core_mask)) < 6:
            return False, "female_stationary_anchor_moved_or_absent", {"rod_core_points": int(np.sum(core_mask))}
        core_perp_med = np.median(perp[core_mask], axis=0)
        core_shift = float(np.linalg.norm(core_perp_med))
        if core_shift > max(float(anchor_shift_tol_m), 0.65 * d_prim):
            return False, "female_stationary_anchor_moved", {"rod_core_shift_m": round(core_shift, 5)}
        return True, "preobserved_rod_stationary_verified", {
            "rod_core_points": int(np.sum(core_mask)),
            "rod_core_shift_m": round(core_shift, 5),
        }

    return False, "female_opening_unverified", {"kind": feature.kind}


def assess_mating_alignment(
    views: Sequence[CalibratedViewAdapter],
    male_pose_or_feature: PrecisionFeature3D | Mapping[str, Any],
    female_feature_or_roi: PrecisionFeature3D | tuple[Sequence[float], float],
    *,
    cursor: Any | None = None,
    max_radial_error_m: float = 0.003,
    max_tilt_deg: float = 4.0,
    target_insertion_depth_m: float | None = None,
    depth_tolerance_m: float = 0.0025,
    contact_verdict: Mapping[str, Any] | Any | None = None,
    female_expected_kind: str = "bore_hole",
    occluder_margin_m: float = 0.015,
    stationary_anchor_shift_tol_m: float = 0.008,
) -> MatingAlignmentVerdict:
    """Assess peg-in-hole, slot, or ring-on-rod coaxiality, lateral offset, tilt, and insertion depth.

    Supports symmetric mating roles:
      - Moving peg/shaft against stationary ``bore_hole`` / ``rim_ring`` / ``slot_groove``
      - Moving ring/bore/handle against stationary ``thin_rod`` (e.g., cup handle onto cup tree)
    Supports same-epoch cross-revision reuse of pre-observed stationary ``PrecisionFeature3D``
    when the stationary anchor has not moved or lost its mating geometry in the current views.
    Hard epistemic rule: if the mating seam is occluded, masked, or out-of-FOV across all
    active calibrated views, unconditionally returns ``decision="unknown"`` (never ``seated``).
    """
    t0 = time.perf_counter()

    # 1. Resolve stationary feature (either pre-measured PrecisionFeature3D or on-the-fly ROI measurement)
    if isinstance(female_feature_or_roi, PrecisionFeature3D):
        female = female_feature_or_roi
        roi_center = female.center_xyz_m
    else:
        roi_center, roi_radius = female_feature_or_roi
        female = measure_precision_feature(views, roi_center, float(roi_radius), expected_kind=female_expected_kind, cursor=cursor)

    f_center = np.asarray(female.center_xyz_m if female is not None else roi_center, dtype=np.float64).reshape(3)
    stationary_reused = False
    stationary_check_info: dict[str, Any] = {}
    if female is None:
        missing: str | None = "female_mating_feature_unobserved"
    else:
        missing = None
        current_cursor = _cursor_to_dict(cursor)
        feat_cursor = _cursor_to_dict(female.cursor)
        if female.kind not in ("bore_hole", "rim_ring", "slot_groove", "thin_rod") or female.observability != "verified":
            missing = "female_opening_unverified"
        elif female.kind in ("bore_hole", "rim_ring") and not female.metrics.get("cavity_verified"):
            missing = "female_cavity_unverified"
        elif current_cursor is not None and (feat_cursor is None or feat_cursor != current_cursor):
            same_epoch_prior = (
                feat_cursor is None
                or (
                    feat_cursor["scene_id"] == current_cursor["scene_id"]
                    and feat_cursor["epoch"] == current_cursor["epoch"]
                    and feat_cursor["revision"] <= current_cursor["revision"]
                )
            )
            if not same_epoch_prior:
                missing = "female_mating_feature_stale"
            else:
                ok_stat, stat_reason, stat_info = _verify_preobserved_stationary_feature(
                    views,
                    female,
                    anchor_shift_tol_m=stationary_anchor_shift_tol_m,
                )
                stationary_check_info = dict(stat_info)
                if ok_stat:
                    stationary_reused = True
                else:
                    missing = stat_reason
        if missing is None and isinstance(male_pose_or_feature, PrecisionFeature3D):
            if current_cursor is not None and _cursor_to_dict(male_pose_or_feature.cursor) != current_cursor:
                missing = "male_mating_feature_stale"
            elif male_pose_or_feature.observability != "verified":
                missing = "male_mating_feature_unverified"
            elif (
                male_pose_or_feature.kind in ("bore_hole", "rim_ring")
                and not male_pose_or_feature.metrics.get("cavity_verified")
            ):
                missing = "male_opening_cavity_unverified"

    if missing:
        return MatingAlignmentVerdict(
            decision="unknown",
            cursor=cursor,
            radial_offset_m=None,
            lateral_error_xy_m=None,
            axial_tilt_deg=None,
            insertion_depth_m=None,
            estimated_clearance_m=None,
            contact_corroboration=None,
            reobservation_hint={
                "missing_evidence": [missing],
                "recommended_camera_role": "mobile",
                "recommended_viewpoint_xyz_m": [*f_center[:2].tolist(), float(f_center[2] + 0.25)],
                "reason": "Reobserve the mating features in the current scene revision.",
            },
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            reason="female_mating_feature_occluded_or_unresolved" if female is None else missing,
            metrics=stationary_check_info,
        )

    # 1b. Enforce complementary mating roles (solid-in-opening OR opening-on-solid; NEVER solid-on-solid or opening-in-opening!)
    _opening_kinds = ("bore_hole", "rim_ring", "slot_groove")
    _solid_kinds = ("thin_rod", "thin_wall", "planar_ledge")
    male_kind_str: str | None = None
    if isinstance(male_pose_or_feature, PrecisionFeature3D):
        male_kind_str = str(male_pose_or_feature.kind)
    elif isinstance(male_pose_or_feature, Mapping):
        raw_mk = male_pose_or_feature.get("kind")
        if raw_mk is not None and str(raw_mk).strip():
            male_kind_str = str(raw_mk).strip().lower()

    role_incompat_reason: str | None = None
    if female.kind == "thin_rod":
        if isinstance(male_pose_or_feature, PrecisionFeature3D):
            if male_kind_str not in _opening_kinds:
                role_incompat_reason = f"incompatible_mating_roles:solid_{male_kind_str}_on_solid_{female.kind}"
        elif isinstance(male_pose_or_feature, Mapping):
            if male_kind_str in _solid_kinds:
                role_incompat_reason = f"incompatible_mating_roles:solid_{male_kind_str}_on_solid_{female.kind}"
            elif male_kind_str not in _opening_kinds and "inner_diameter_m" not in male_pose_or_feature:
                role_incompat_reason = "incompatible_mating_roles:stationary_thin_rod_requires_opening_feature_or_inner_diameter"
    elif female.kind in _opening_kinds:
        if male_kind_str in _opening_kinds:
            role_incompat_reason = f"incompatible_mating_roles:opening_{male_kind_str}_in_opening_{female.kind}"

    if role_incompat_reason is not None:
        return MatingAlignmentVerdict(
            decision="blocked",
            cursor=cursor,
            radial_offset_m=None,
            lateral_error_xy_m=None,
            axial_tilt_deg=None,
            insertion_depth_m=None,
            estimated_clearance_m=None,
            contact_corroboration=None,
            reobservation_hint=None,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            reason=role_incompat_reason,
            metrics={
                "female_kind": female.kind,
                "male_kind": male_kind_str,
                "stationary_feature_reused_cross_revision": stationary_reused,
                **stationary_check_info,
            },
        )

    # 2. Resolve moving feature/pose & symmetric mating geometry BEFORE gating seam visibility at the actual seam!
    f_out_axis = np.asarray(female.axis_unit_xyz, dtype=np.float64)
    f_out_axis = f_out_axis / max(float(np.linalg.norm(f_out_axis)), 1e-9)
    is_ring_on_rod = female.kind == "thin_rod"
    rod_len = float(female.secondary_size_m or 0.0) if is_ring_on_rod else 0.0

    if isinstance(male_pose_or_feature, PrecisionFeature3D):
        m_axis = np.asarray(male_pose_or_feature.axis_unit_xyz, dtype=np.float64)
        m_center = np.asarray(male_pose_or_feature.center_xyz_m, dtype=np.float64)
        m_len = float(male_pose_or_feature.secondary_size_m or 0.0)
        m_size: float | None = float(male_pose_or_feature.primary_size_m)
        if is_ring_on_rod:
            # Moving ring/bore engages at its own opening center
            m_tip = m_center
        else:
            # Select leading insertion tip along `-f_out_axis` so >50% insertion never flips to the trailing end
            m_ax_n = m_axis / max(float(np.linalg.norm(m_axis)), 1e-9)
            cand_a = m_center + 0.5 * m_len * m_ax_n
            cand_b = m_center - 0.5 * m_len * m_ax_n
            proj_dot = float(np.dot(m_ax_n, f_out_axis))
            if abs(proj_dot) >= 0.05:
                m_tip = cand_a if proj_dot < 0.0 else cand_b
            else:
                m_tip = cand_a if float(np.linalg.norm(cand_a - f_center)) <= float(np.linalg.norm(cand_b - f_center)) else cand_b
    elif isinstance(male_pose_or_feature, Mapping):
        if "tip_xyz_m" in male_pose_or_feature and male_pose_or_feature["tip_xyz_m"] is not None:
            m_tip = np.asarray(male_pose_or_feature["tip_xyz_m"], dtype=np.float64).reshape(3)
        elif "center_xyz_m" in male_pose_or_feature:
            m_tip = np.asarray(male_pose_or_feature["center_xyz_m"], dtype=np.float64).reshape(3)
        else:
            raise ValueError("male_pose_or_feature mapping must include 'tip_xyz_m' or 'center_xyz_m'")
        raw_ax = male_pose_or_feature.get("axis_unit_xyz", (0.0, 0.0, -1.0))
        m_axis = np.asarray(raw_ax, dtype=np.float64).reshape(3)
        raw_sz = male_pose_or_feature.get(
            "inner_diameter_m",
            male_pose_or_feature.get("diameter_m", male_pose_or_feature.get("primary_size_m")),
        )
        m_size = float(raw_sz) if raw_sz is not None else None
    else:
        raise TypeError("male_pose_or_feature must be PrecisionFeature3D or mapping")

    m_axis = m_axis / max(float(np.linalg.norm(m_axis)), 1e-9)

    if is_ring_on_rod:
        # Stationary thin_rod (e.g. cup-tree branch / bolt): determine free entry tip & slide-in direction
        end_pos = f_center + 0.5 * rod_len * f_out_axis
        end_neg = f_center - 0.5 * rod_len * f_out_axis
        if isinstance(male_pose_or_feature, Mapping) and male_pose_or_feature.get("entry_end_xyz_m") is not None:
            explicit_end = np.asarray(male_pose_or_feature["entry_end_xyz_m"], dtype=np.float64).reshape(3)
            use_pos = float(np.linalg.norm(explicit_end - end_pos)) <= float(np.linalg.norm(explicit_end - end_neg))
        elif isinstance(male_pose_or_feature, Mapping):
            align_dot = float(np.dot(m_axis, f_out_axis))
            if align_dot < -0.1:
                use_pos = True
            elif align_dot > 0.1:
                use_pos = False
            else:
                use_pos = float(np.linalg.norm(m_tip - end_pos)) <= float(np.linalg.norm(m_tip - end_neg))
        else:
            # PrecisionFeature3D ring normals are canonicalized to +Z hemisphere; prefer free +axis end unless much closer to -axis
            d_pos = float(np.linalg.norm(m_tip - end_pos))
            d_neg = float(np.linalg.norm(m_tip - end_neg))
            use_pos = (d_pos <= d_neg + 0.005)
        anchor_origin = end_pos if use_pos else end_neg
        into_axis = -f_out_axis if use_pos else f_out_axis
    else:
        anchor_origin = f_center
        into_axis = -f_out_axis

    cos_tilt = float(np.clip(abs(float(np.dot(m_axis, into_axis))), 0.0, 1.0))
    axial_tilt_deg = float(math.degrees(math.acos(cos_tilt)))

    d_vec = m_tip - anchor_origin
    insertion_depth_m = float(np.dot(d_vec, into_axis))
    d_perp = d_vec - insertion_depth_m * into_axis

    # 3. MANDATORY MATING SEAM VISIBILITY GATE AT THE ACTUAL MATING SEAM (hard red line: occluded seam -> NEVER seated!)
    if is_ring_on_rod:
        s_seam = float(np.clip(insertion_depth_m, 0.0, max(0.0, rod_len)))
        seam_center = anchor_origin + s_seam * into_axis
        seam_rad = max(0.018, min(0.045, 0.85 * max(float(female.primary_size_m), float(m_size or 0.0))))
    else:
        seam_center = f_center
        seam_rad = max(0.018, min(0.045, 0.85 * float(female.primary_size_m)))
    seam_vis, seam_status, seam_info = _check_seam_visibility(
        views, seam_center, seam_rad, occluder_margin_m=occluder_margin_m
    )

    contact_label: str | None = None
    if contact_verdict is not None:
        if isinstance(contact_verdict, Mapping):
            contact_label = str(contact_verdict.get("verdict") or "") or None
        else:
            contact_label = str(getattr(contact_verdict, "verdict", "") or "") or None

    if not seam_vis:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return MatingAlignmentVerdict(
            decision="unknown",
            cursor=cursor,
            radial_offset_m=None,
            lateral_error_xy_m=None,
            axial_tilt_deg=None,
            insertion_depth_m=None,
            estimated_clearance_m=None,
            contact_corroboration=contact_label,
            reobservation_hint={
                "missing_evidence": [f"mating_seam_visibility:{seam_status}"],
                "recommended_camera_role": "mobile",
                "recommended_viewpoint_xyz_m": [round(float(seam_center[0]), 4), round(float(seam_center[1]), 4), round(float(seam_center[2] + 0.24), 4)],
                "reason": "Mating seam is occluded/masked/out-of-FOV; acquire clear viewpoint before certifying alignment or seating.",
            },
            latency_ms=elapsed,
            reason=f"mating_seam_occluded_or_unobserved:{seam_status}",
            metrics={"seam_visibility": seam_status, "seam_center_xyz_m": [round(float(v), 5) for v in seam_center], **seam_info},
        )

    # 4. Compute lateral error, symmetric physical clearance, and mating decision
    if female.secondary_axis_xyz is not None:
        u_f = np.asarray(female.secondary_axis_xyz, dtype=np.float64)
        u_f = u_f - float(np.dot(u_f, f_out_axis)) * f_out_axis
        if float(np.linalg.norm(u_f)) < 1e-6:
            u_f = np.cross(f_out_axis, np.array([1.0, 0.0, 0.0]) if abs(float(f_out_axis[0])) < 0.8 else np.array([0.0, 1.0, 0.0]))
    else:
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(f_out_axis[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_f = np.cross(f_out_axis, ref)
    u_f /= max(float(np.linalg.norm(u_f)), 1e-9)
    v_f = np.cross(f_out_axis, u_f)
    v_f /= max(float(np.linalg.norm(v_f)), 1e-9)

    lat_u = float(np.dot(d_perp, u_f))
    lat_v = float(np.dot(d_perp, v_f))
    # For slot_groove, primary lateral error is perpendicular to the slot direction (`v_f`)!
    radial_offset_m = abs(lat_v) if female.kind == "slot_groove" else float(np.linalg.norm(d_perp))
    if m_size is not None and (not math.isfinite(m_size) or m_size <= 0.0):
        raise ValueError("Male feature size must be finite and positive")
    if is_ring_on_rod:
        # Moving opening (ring/bore) over stationary plug (thin_rod): clearance = 0.5 * (ring_inner_diam - rod_diam)
        est_clearance = 0.5 * (m_size - float(female.primary_size_m)) if m_size is not None else None
    else:
        est_clearance = 0.5 * (float(female.primary_size_m) - m_size) if m_size is not None else None
    radial_limit = float(max_radial_error_m)
    if est_clearance is not None:
        radial_limit = min(radial_limit, est_clearance)
    coaxial_ok = radial_offset_m <= radial_limit and axial_tilt_deg <= float(max_tilt_deg)
    contact_confirmed = contact_label in ("expected_surface_contact", "confirmed_surface_contact")
    contact_hard_abort = contact_label in (
        "unexpected_free_space_obstruction",
        "direction_inconsistent_contact",
        "multi_view_ray_conflict",
        "unexpected_obstacle_contact",
        "contact_direction_mismatch",
    )

    if contact_hard_abort:
        decision = "blocked"
        reason = f"cross_modal_contact_blocked:{contact_label}"
    elif est_clearance is not None and est_clearance < 0.0:
        decision = "blocked"
        reason = "male_feature_exceeds_opening_size"
    elif target_insertion_depth_m is not None:
        depth_ok = insertion_depth_m >= (float(target_insertion_depth_m) - float(depth_tolerance_m))
        if depth_ok and coaxial_ok:
            decision = "seated"
            reason = "mating_seated_verified_with_contact" if contact_confirmed else "mating_seated_depth_and_coaxiality_verified"
        elif contact_confirmed and not depth_ok:
            decision = "blocked"
            reason = "premature_contact_before_target_insertion_depth"
        elif coaxial_ok:
            decision = "aligned"
            reason = "coaxial_aligned_awaiting_full_insertion_depth"
        else:
            decision = "misaligned"
            reason = "radial_offset_or_axial_tilt_exceeds_tolerance"
    else:
        if coaxial_ok:
            decision = "aligned"
            reason = "coaxial_and_lateral_alignment_verified"
        else:
            decision = "misaligned"
            reason = "radial_offset_or_axial_tilt_exceeds_tolerance"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return MatingAlignmentVerdict(
        decision=decision,
        cursor=cursor,
        radial_offset_m=radial_offset_m,
        lateral_error_xy_m=(lat_u, lat_v),
        axial_tilt_deg=axial_tilt_deg,
        insertion_depth_m=insertion_depth_m,
        estimated_clearance_m=est_clearance,
        contact_corroboration=contact_label,
        reobservation_hint=None,
        latency_ms=elapsed_ms,
        reason=reason,
        metrics={
            "female_kind": female.kind,
            "mating_role": "ring_on_stationary_rod" if is_ring_on_rod else "peg_in_stationary_opening",
            "female_primary_size_m": female.primary_size_m,
            "male_primary_size_m": m_size,
            "max_radial_error_m": float(max_radial_error_m),
            "max_tilt_deg": float(max_tilt_deg),
            "target_insertion_depth_m": float(target_insertion_depth_m) if target_insertion_depth_m is not None else None,
            "stationary_feature_reused_cross_revision": stationary_reused,
            "seam_center_xyz_m": [round(float(v), 5) for v in seam_center],
            "seam_visibility": seam_status,
            **stationary_check_info,
            **seam_info,
        },
    )
