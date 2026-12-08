"""True 4D cross-time entity tracking & physical event stream (EvidenceScene v4 Pillar 4).

Implements ``TrackSample4D``, ``DynamicEvent4D``, ``EntityTrack4D``, ``IntruderAlert4D``,
``TrackingStepReceipt``, and ``DynamicTracker4D`` for single-transaction integration with
``SceneStore`` Schema v2:
- Fast-path ROI-cropped calibrated RGB-D tracking (CPU p50 <= 4.0 ms) with bounded sample
  and event ring buffers.
- Post-release roll / slip detection (``post_release_motion``) and settled certification
  (``post_release_settled`` only after >= 2 consecutive low-speed observations).
- Mid-flight drop detection (``mid_flight_drop``) while ``held_by_effector`` via positive
  depth-ray free-space carving inside the effector ROI + workspace re-acquisition.
- Strict occlusion re-entry anti-aliasing (``occlusion_reentry``): requires BOTH Lab
  appearance similarity >= 0.60 AND 3D OBB geometry similarity >= 0.60 so foreign objects
  at an occluded entity's prior location can NEVER hijack its entity ID.
- Dynamic foreground intruder detection (``intruder_interference``) outside tracked entities.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.volumetric.geometry_ops import _is_underside_gap_observed_free
from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    HeightDistribution3D,
    ObjectState3D,
    OrientedBox3D,
    _cursor_to_dict,
    _fast_lab_signature,
    _lab_similarity,
)

DYNAMIC_EVENT_KINDS = frozenset(
    {
        "post_release_motion",
        "post_release_settled",
        "mid_flight_drop",
        "planar_displacement",
        "occlusion_reentry",
        "intruder_interference",
        "external_perturbation",
    }
)


@dataclass(frozen=True)
class TrackSample4D:
    """One timestamped state sample in an entity's bounded 4D trajectory."""

    revision: int
    observation_ns: int | None
    sensor_clock_id: str | None
    centroid_xyz_m: tuple[float, float, float]
    velocity_xyz_mps: tuple[float, float, float] | None
    obb_extents_xyz_m: tuple[float, float, float] | None
    lifecycle_state: str
    observing_camera_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": int(self.revision),
            "observation_ns": int(self.observation_ns) if self.observation_ns is not None else None,
            "sensor_clock_id": self.sensor_clock_id,
            "centroid_xyz_m": [round(float(v), 5) for v in self.centroid_xyz_m],
            "velocity_xyz_mps": (
                [round(float(v), 5) for v in self.velocity_xyz_mps]
                if self.velocity_xyz_mps is not None
                else None
            ),
            "obb_extents_xyz_m": (
                [round(float(v), 5) for v in self.obb_extents_xyz_m]
                if self.obb_extents_xyz_m is not None
                else None
            ),
            "lifecycle_state": str(self.lifecycle_state),
            "observing_camera_id": self.observing_camera_id,
        }


@dataclass(frozen=True)
class DynamicEvent4D:
    """Typed cross-time physical event emitted into SceneStore history."""

    event_id: str
    entity_id: str
    kind: str
    cursor: Any
    observation_ns: int | None
    displacement_m: float | None
    speed_mps: float | None
    location_xyz_m: tuple[float, float, float] | None
    reason: str
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.kind not in DYNAMIC_EVENT_KINDS:
            raise ValueError(f"Invalid DynamicEvent4D kind {self.kind!r}; expected one of {sorted(DYNAMIC_EVENT_KINDS)}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "entity_id": self.entity_id,
            "kind": self.kind,
            "cursor": _cursor_to_dict(self.cursor),
            "observation_ns": int(self.observation_ns) if self.observation_ns is not None else None,
            "displacement_m": round(float(self.displacement_m), 5) if self.displacement_m is not None else None,
            "speed_mps": round(float(self.speed_mps), 5) if self.speed_mps is not None else None,
            "location_xyz_m": [round(float(v), 5) for v in self.location_xyz_m] if self.location_xyz_m is not None else None,
            "reason": self.reason,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class EntityTrack4D:
    """Authoritative 4D entity track stored inside SpatialSnapshot."""

    entity_id: str
    samples: tuple[TrackSample4D, ...]
    current_velocity_xyz_mps: tuple[float, float, float] | None
    is_settling: bool
    recent_events: tuple[DynamicEvent4D, ...]
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "samples": [s.to_dict() for s in self.samples],
            "current_velocity_xyz_mps": (
                [round(float(v), 5) for v in self.current_velocity_xyz_mps]
                if self.current_velocity_xyz_mps is not None
                else None
            ),
            "is_settling": bool(self.is_settling),
            "recent_events": [e.to_dict() for e in self.recent_events],
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class IntruderAlert4D:
    """Structured dynamic foreground intrusion receipt for one tracking step."""

    detected: bool
    intruders: tuple[Mapping[str, Any], ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": bool(self.detected),
            "intruders": [dict(item) for item in self.intruders],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class TrackingStepReceipt:
    """Receipt returned by ``EvidenceSceneRuntime.track_step``."""

    cursor: Any
    tracks: Mapping[str, EntityTrack4D]
    events: tuple[DynamicEvent4D, ...]
    intruder_verdict: IntruderAlert4D
    latency_ms: float
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "tracks", MappingProxyType(dict(self.tracks)))
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": _cursor_to_dict(self.cursor),
            "tracks": {eid: tr.to_dict() for eid, tr in self.tracks.items()},
            "events": [e.to_dict() for e in self.events],
            "intruder_verdict": self.intruder_verdict.to_dict(),
            "latency_ms": round(float(self.latency_ms), 4),
            "metrics": dict(self.metrics),
        }


def obb_geometry_similarity(
    ref_extents_xyz_m: Sequence[float],
    cand_extents_xyz_m: Sequence[float],
) -> float:
    """Rotation-invariant 3D OBB geometry similarity in ``[0.0, 1.0]``.

    Compares sorted 3D extents and vertical height plus cubic-root volume ratio so
    foreign objects with different 3D dimensions (even of identical color!) score < 0.60.
    """
    r = np.asarray(ref_extents_xyz_m, dtype=np.float64).reshape(3)
    c = np.asarray(cand_extents_xyz_m, dtype=np.float64).reshape(3)
    if not (np.isfinite(r).all() and np.isfinite(c).all()):
        return 0.0
    r_pos = np.maximum(r, 0.004)
    c_pos = np.maximum(c, 0.004)
    # Compare sorted horizontal footprint + explicit vertical height Z
    r_xy = np.sort(r_pos[:2])
    c_xy = np.sort(c_pos[:2])
    xy_err = np.abs(c_xy - r_xy) / np.maximum(0.020, 0.45 * r_xy)
    z_err = abs(float(c_pos[2]) - float(r_pos[2])) / max(0.020, 0.45 * float(r_pos[2]))
    dim_err = 0.65 * float(np.mean(xy_err)) + 0.35 * float(z_err)
    dim_sim = float(np.clip(1.0 - 0.65 * dim_err, 0.0, 1.0))

    # Sorted 3D extent & volume consistency (catches swapped thin plates vs cubes)
    r_s = np.sort(r_pos)
    c_s = np.sort(c_pos)
    v_r = float(np.prod(r_s))
    v_c = float(np.prod(c_s))
    vol_ratio = min(v_r, v_c) / max(v_r, v_c, 1e-9)
    return float(np.clip(0.65 * dim_sim + 0.35 * math.sqrt(vol_ratio), 0.0, 1.0))


@dataclass
class _EntityTrackMemory:
    """Internal per-entity signature & settling state (kept strictly inside tracker)."""

    entity_id: str
    mean_lab: tuple[float, float, float]
    lab_hist: tuple[float, ...]
    extents_xyz_m: tuple[float, float, float]
    support_plane_z_m: float
    last_centroid_xyz_m: tuple[float, float, float]
    release_anchor_xyz_m: tuple[float, float, float] | None = None
    consecutive_still_steps: int = 0
    was_occluded_or_oof: bool = False
    observed_ticks: int = 0
    pending_mobile_centroid_xyz_m: tuple[float, float, float] | None = None
    mobile_disp_streak: int = 0
    mobile_reentry_streak: int = 0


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


def _ensure_cluster_lab(cand: dict[str, Any]) -> tuple[tuple[float, float, float], tuple[float, ...]]:
    """Compute and cache a workspace cluster's Lab signature lazily only when appearance matching is needed."""
    if cand["mean_lab"] is None:
        m_lab, h_lab = _fast_lab_signature(cand["_rgb"])
        cand["mean_lab"] = m_lab
        cand["lab_hist"] = h_lab
    return cand["mean_lab"], cand["lab_hist"]


class DynamicTracker4D:
    """Persistent cross-time 4D entity tracker wired directly into ``EvidenceSceneRuntime`` / ``SceneStore``."""

    def __init__(
        self,
        *,
        max_samples_per_track: int = 64,
        max_events_per_track: int = 16,
        min_reentry_lab_similarity: float = 0.60,
        min_reentry_geometry_similarity: float = 0.60,
        post_release_disp_threshold_m: float = 0.015,
        post_release_speed_threshold_mps: float = 0.030,
        settle_speed_threshold_mps: float = 0.008,
        settle_consecutive_frames: int = 2,
        mobile_border_margin_frac: float = 0.12,
        mobile_event_persistence_frames: int = 2,
    ) -> None:
        self.max_samples_per_track = max(4, int(max_samples_per_track))
        self.max_events_per_track = max(4, int(max_events_per_track))
        self.min_reentry_lab_similarity = float(min_reentry_lab_similarity)
        self.min_reentry_geometry_similarity = float(min_reentry_geometry_similarity)
        self.post_release_disp_threshold_m = float(post_release_disp_threshold_m)
        self.post_release_speed_threshold_mps = float(post_release_speed_threshold_mps)
        self.settle_speed_threshold_mps = float(settle_speed_threshold_mps)
        self.settle_consecutive_frames = max(2, int(settle_consecutive_frames))
        self.mobile_border_margin_frac = float(np.clip(mobile_border_margin_frac, 0.02, 0.30))
        self.mobile_event_persistence_frames = max(2, int(mobile_event_persistence_frames))
        self._memory: dict[str, _EntityTrackMemory] = {}
        self._static_bg_boxes: list[tuple[np.ndarray, np.ndarray]] = []
        self._bg_seeded: bool = False
        self._event_seq = 0
        self._prev_cam_poses: dict[str, np.ndarray] = {}
        self._pending_mobile_intruders: list[tuple[np.ndarray, int]] = []

    def reset(self) -> None:
        self._memory.clear()
        self._static_bg_boxes.clear()
        self._bg_seeded = False
        self._event_seq = 0
        self._prev_cam_poses.clear()
        self._pending_mobile_intruders.clear()

    def evict_entities(self, entity_ids: Sequence[str]) -> int:
        """Remove evicted stale auto-entity memories so tracker state stays bounded across mobile episodes."""
        removed = 0
        for eid in entity_ids:
            if self._memory.pop(str(eid), None) is not None:
                removed += 1
        return removed

    def _classify_mobile_cameras(self, views: Sequence[CalibratedViewAdapter]) -> frozenset[str]:
        """Identify wrist/eye-in-hand views and any camera whose extrinsics moved since the prior tick."""
        mobile: set[str] = set()
        for view in views:
            if getattr(view, "is_mobile_wrist", False):
                mobile.add(view.camera_id)
                continue
            prev_T = self._prev_cam_poses.get(view.camera_id)
            if prev_T is not None:
                cur_T = view.world_from_camera_4x4
                dt = float(np.linalg.norm(cur_T[:3, 3] - prev_T[:3, 3]))
                dR = float(np.linalg.norm(cur_T[:3, :3] - prev_T[:3, :3]))
                if dt > 0.005 or dR > 0.025:
                    mobile.add(view.camera_id)
        return frozenset(mobile)

    @property
    def background_seeded(self) -> bool:
        return bool(self._bg_seeded)

    def seed_static_background(
        self,
        views: Sequence[CalibratedViewAdapter],
        *,
        support_plane_z_m: float = 0.0,
        overwrite: bool = False,
        precomputed_ws_clusters: list[dict[str, Any]] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Seed static non-tracked background clusters so >max_entities/unmasked static fixtures never trigger false intruders."""
        from evidencescene.volumetric.clearance_field import normalize_world_capsules

        norm_rcaps = normalize_world_capsules(robot_link_capsules_world)
        ws_clusters = (
            list(precomputed_ws_clusters)
            if precomputed_ws_clusters is not None
            else _scan_workspace_clusters(
                views,
                support_plane_z_m,
                stride=4,
                robot_link_capsules_world=norm_rcaps,
                mobile_camera_ids=self._classify_mobile_cameras(views),
                border_margin_frac=self.mobile_border_margin_frac,
            )
        )
        if self._bg_seeded and not overwrite:
            return ws_clusters
        if overwrite:
            self._static_bg_boxes.clear()
        known_boxes = [
            (
                np.asarray(mem.last_centroid_xyz_m, dtype=np.float64),
                np.asarray(mem.extents_xyz_m, dtype=np.float64),
            )
            for mem in self._memory.values()
        ]
        for cand in ws_clusters:
            c_pos = np.asarray(cand["centroid_xyz_m"], dtype=np.float64)
            c_ext = np.asarray(cand["extents_xyz_m"], dtype=np.float64)
            if float(np.max(c_ext)) > 0.35:
                continue
            overlaps_known = False
            for kc, ke in known_boxes:
                hx = max(0.08, 0.5 * float(ke[0]) + 0.055)
                hy = max(0.08, 0.5 * float(ke[1]) + 0.055)
                if abs(float(c_pos[0] - kc[0])) <= hx and abs(float(c_pos[1] - kc[1])) <= hy:
                    overlaps_known = True
                    break
            if not overlaps_known:
                self._static_bg_boxes.append((c_pos, c_ext))
        self._bg_seeded = True
        return ws_clusters

    def _next_event_id(self, entity_id: str, kind: str) -> str:
        self._event_seq += 1
        return f"ev4d_{self._event_seq}_{entity_id}_{kind}"

    def sync_from_entity_states(
        self,
        entity_states_3d: Mapping[str, ObjectState3D],
        *,
        support_plane_z_m: float = 0.0,
    ) -> None:
        """Seed or refresh tracking signatures from committed Pillar 1 ``ObjectState3D`` entities."""
        for eid, st in entity_states_3d.items():
            if not hasattr(st, "obb") or not hasattr(st, "mean_lab"):
                continue
            mem = self._memory.get(eid)
            if st.visibility not in ("verified", "partial"):
                if mem is not None and st.visibility in ("occluded", "out_of_fov"):
                    mem.was_occluded_or_oof = True
                continue
            local_sup_z = (
                float(st.height.support_plane_z_m)
                if (hasattr(st, "height") and st.height is not None and getattr(st.height, "support_plane_z_m", None) is not None)
                else float(support_plane_z_m)
            )
            if mem is None:
                self._memory[eid] = _EntityTrackMemory(
                    entity_id=eid,
                    mean_lab=tuple(float(v) for v in st.mean_lab),
                    lab_hist=tuple(float(v) for v in st.lab_hist),
                    extents_xyz_m=tuple(float(v) for v in st.obb.extents_xyz_m),
                    support_plane_z_m=local_sup_z,
                    last_centroid_xyz_m=tuple(float(v) for v in st.obb.center_xyz_m),
                )
            else:
                if mem.release_anchor_xyz_m is None:
                    mem.last_centroid_xyz_m = tuple(float(v) for v in st.obb.center_xyz_m)
                mem.support_plane_z_m = local_sup_z

    def notify_released(
        self,
        entity_id: str,
        anchor_xyz_m: Sequence[float] | None = None,
    ) -> None:
        """Mark an entity as entering post-release settling monitoring."""
        mem = self._memory.get(str(entity_id))
        if mem is not None:
            if anchor_xyz_m is not None:
                arr = np.asarray(anchor_xyz_m, dtype=np.float64).reshape(3)
                mem.release_anchor_xyz_m = (float(arr[0]), float(arr[1]), float(arr[2]))
                mem.last_centroid_xyz_m = mem.release_anchor_xyz_m
            else:
                mem.release_anchor_xyz_m = mem.last_centroid_xyz_m
            mem.consecutive_still_steps = 0

    def step(
        self,
        views: Sequence[CalibratedViewAdapter],
        *,
        next_cursor: Any,
        observation_ns: int | None,
        sensor_clock_id: str | None,
        prev_tracks: Mapping[str, EntityTrack4D],
        prev_states_3d: Mapping[str, ObjectState3D],
        prev_lifecycles: Mapping[str, Any],
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str, np.ndarray | Sequence[float]] | None = None,
        detect_intruders: bool = True,
        support_plane_z_m: float = 0.0,
        precomputed_ws_clusters: list[dict[str, Any]] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        fast_mode: bool = False,
        roi_radius_m: float | None = None,
        stride: int = 1,
    ) -> dict[str, Any]:
        """Run one fast-path 4D tracking tick, returning atomic updates for ``SceneStore.commit_bundle``."""
        t0 = time.perf_counter()
        from evidencescene.volumetric.clearance_field import mask_points_in_world_capsules, normalize_world_capsules

        norm_rcaps = normalize_world_capsules(robot_link_capsules_world)
        self.sync_from_entity_states(prev_states_3d, support_plane_z_m=support_plane_z_m)

        # Determine target entity set
        if entity_ids is not None:
            target_eids = [str(e) for e in entity_ids]
        else:
            target_eids = list(
                dict.fromkeys(
                    [
                        *prev_states_3d.keys(),
                        *prev_tracks.keys(),
                        *prev_lifecycles.keys(),
                    ]
                )
            )

        # Parse effector 3D positions
        eff_xyz_map: dict[str, np.ndarray] = {}
        if effector_poses_world:
            for eff_id, pose in effector_poses_world.items():
                arr = np.asarray(pose, dtype=np.float64)
                if arr.shape == (4, 4):
                    eff_xyz_map[str(eff_id)] = arr[:3, 3].copy()
                elif arr.size == 3:
                    eff_xyz_map[str(eff_id)] = arr.reshape(3).copy()

        updated_tracks: dict[str, EntityTrack4D] = dict(prev_tracks)
        updated_states_3d: dict[str, ObjectState3D] = dict(prev_states_3d)
        lifecycle_updates: dict[str, dict[str, Any]] = {}
        step_events: list[DynamicEvent4D] = []
        mobile_cam_ids = self._classify_mobile_cameras(views)
        ws_clusters_cache: list[dict[str, Any]] | None = (
            list(precomputed_ws_clusters) if precomputed_ws_clusters is not None else None
        )

        def _get_ws_clusters() -> list[dict[str, Any]]:
            nonlocal ws_clusters_cache
            if ws_clusters_cache is None:
                ws_clusters_cache = _scan_workspace_clusters(
                    views,
                    support_plane_z_m,
                    stride=4,
                    robot_link_capsules_world=norm_rcaps,
                    mobile_camera_ids=mobile_cam_ids,
                    border_margin_frac=self.mobile_border_margin_frac,
                )
            return ws_clusters_cache

        for eid in target_eids:
            prev_tr = prev_tracks.get(eid)
            prev_st = prev_states_3d.get(eid)
            prev_lc = prev_lifecycles.get(eid)
            mem = self._memory.get(eid)

            # Initialize memory from ObjectState3D (e.g. newly promoted residual via bind_entity) or lifecycle
            if mem is None and prev_st is not None and hasattr(prev_st, "obb"):
                self.sync_from_entity_states({eid: prev_st}, support_plane_z_m=support_plane_z_m)
                mem = self._memory.get(eid)
            if mem is None:
                if prev_lc is not None and getattr(prev_lc, "world_xyz_m", None) is not None:
                    c0 = tuple(float(v) for v in prev_lc.world_xyz_m)
                    mem = _EntityTrackMemory(
                        entity_id=eid,
                        mean_lab=(128.0, 128.0, 128.0),
                        lab_hist=tuple(0.0 for _ in range(24)),
                        extents_xyz_m=(0.06, 0.06, 0.06),
                        support_plane_z_m=float(support_plane_z_m),
                        last_centroid_xyz_m=c0,
                    )
                    self._memory[eid] = mem
                else:
                    continue

            prev_samples = list(prev_tr.samples) if prev_tr is not None else []
            prev_events = list(prev_tr.recent_events) if prev_tr is not None else []
            prev_lc_state = str(getattr(prev_lc, "state", "in_fov_verified")) if prev_lc is not None else "in_fov_verified"
            is_settling = bool(prev_tr.is_settling) if prev_tr is not None else (prev_lc_state == "post_release_settling")
            if prev_lc_state == "post_release_settling" and not is_settling:
                is_settling = True
                if mem.release_anchor_xyz_m is None:
                    mem.release_anchor_xyz_m = mem.last_centroid_xyz_m

            prev_sample = prev_samples[-1] if prev_samples else None
            if is_settling and mem.release_anchor_xyz_m is not None and prev_sample is None:
                prev_c_arr = np.asarray(mem.release_anchor_xyz_m, dtype=np.float64)
            elif prev_sample is not None:
                prev_c_arr = np.asarray(prev_sample.centroid_xyz_m, dtype=np.float64)
            else:
                prev_c_arr = np.asarray(mem.last_centroid_xyz_m, dtype=np.float64)
            dt_s = 1.0 / 30.0
            if (
                prev_sample is not None
                and observation_ns is not None
                and prev_sample.observation_ns is not None
                and observation_ns > prev_sample.observation_ns
            ):
                dt_s = max(1e-3, float(observation_ns - prev_sample.observation_ns) * 1e-9)

            ent_events: list[DynamicEvent4D] = []

            # --- BRANCH A: Held by effector -> Mid-flight drop detection ---
            if prev_lc_state == "held_by_effector":
                eff_id = getattr(prev_lc, "effector_id", None) if prev_lc is not None else None
                eff_pos = eff_xyz_map.get(str(eff_id)) if eff_id is not None else (next(iter(eff_xyz_map.values())) if eff_xyz_map else None)
                if eff_pos is None:
                    eff_pos = prev_c_arr
                r_eff = max(0.065, 0.90 * float(np.linalg.norm(mem.extents_xyz_m[:2])))
                eff_roi = _extract_roi_cluster(
                    views,
                    eff_pos,
                    min(r_eff, float(roi_radius_m)) if roi_radius_m is not None else r_eff,
                    support_plane_z_m,
                    min_height_above_support_m=0.015,
                    robot_link_capsules_world=norm_rcaps,
                    min_stride=max(1, int(stride)) if fast_mode else 1,
                )
                in_hand_ok = False
                if eff_roi["status"] == "cluster":
                    ls = _lab_similarity(mem.mean_lab, mem.lab_hist, eff_roi["mean_lab"], eff_roi["lab_hist"])
                    if ls >= 0.45 or not any(mem.lab_hist):
                        in_hand_ok = True

                if in_hand_ok:
                    c_now = eff_roi["centroid_xyz_m"]
                    vel = tuple(float(v) for v in ((np.asarray(c_now) - prev_c_arr) / dt_s))
                    mem.last_centroid_xyz_m = c_now
                    sample = TrackSample4D(
                        revision=int(next_cursor.revision),
                        observation_ns=observation_ns,
                        sensor_clock_id=sensor_clock_id,
                        centroid_xyz_m=c_now,
                        velocity_xyz_mps=vel,
                        obb_extents_xyz_m=mem.extents_xyz_m,
                        lifecycle_state="held_by_effector",
                        observing_camera_id=eff_roi["vis_cams"][0] if eff_roi["vis_cams"] else None,
                    )
                    prev_samples.append(sample)
                    updated_tracks[eid] = EntityTrack4D(
                        entity_id=eid,
                        samples=tuple(prev_samples[-self.max_samples_per_track :]),
                        current_velocity_xyz_mps=vel,
                        is_settling=False,
                        recent_events=tuple(prev_events[-self.max_events_per_track :]),
                    )
                    continue

                if eff_roi["status"] != "empty_free":
                    # Honest: only emit mid_flight_drop when effector ROI is positively observed_free!
                    continue

                # Build other active entities' footprints so an unrelated tabletop twin is never mistaken for a dropped item
                other_active_boxes: list[tuple[np.ndarray, np.ndarray]] = []
                for o_eid, o_mem in self._memory.items():
                    if o_eid == eid:
                        continue
                    o_lc = prev_lifecycles.get(o_eid)
                    o_st_name = str(getattr(o_lc, "state", "")) if o_lc is not None else ""
                    if o_st_name in ("held_by_effector", "missing_after_revisit"):
                        continue
                    other_active_boxes.append(
                        (
                            np.asarray(o_mem.last_centroid_xyz_m, dtype=np.float64),
                            np.asarray(o_mem.extents_xyz_m, dtype=np.float64),
                        )
                    )

                def _overlaps_other_active(c_xyz: Sequence[float]) -> bool:
                    cx, cy = float(c_xyz[0]), float(c_xyz[1])
                    for oc, oe in other_active_boxes:
                        if abs(cx - float(oc[0])) <= max(0.04, 0.5 * float(oe[0]) + 0.025) and abs(cy - float(oc[1])) <= max(0.04, 0.5 * float(oe[1]) + 0.025):
                            return True
                    return False

                # Check if dropped object re-appeared on support plane below while effector ROI is observed_free!
                best_drop: dict[str, Any] | None = None
                best_drop_score = -1.0
                if fast_mode:
                    # Fast-mode <2 ms budget: probe strictly the vertical column below effector instead of full workspace scan
                    drop_probe_c = np.array(
                        [
                            float(eff_pos[0]),
                            float(eff_pos[1]),
                            float(support_plane_z_m) + 0.5 * float(mem.extents_xyz_m[2]),
                        ],
                        dtype=np.float64,
                    )
                    drop_roi = _extract_roi_cluster(
                        views,
                        drop_probe_c,
                        max(0.14, float(roi_radius_m or 0.18)),
                        support_plane_z_m,
                        robot_link_capsules_world=norm_rcaps,
                        min_stride=max(1, int(stride)),
                        ref_mean_lab=mem.mean_lab,
                        ref_lab_hist=mem.lab_hist,
                        ref_extents_xyz_m=mem.extents_xyz_m,
                    )
                    if drop_roi["status"] == "cluster" and not _overlaps_other_active(drop_roi["centroid_xyz_m"]):
                        if float(np.linalg.norm(np.asarray(drop_roi["centroid_xyz_m"]) - eff_pos)) >= 0.055:
                            ls = _lab_similarity(mem.mean_lab, mem.lab_hist, drop_roi["mean_lab"], drop_roi["lab_hist"])
                            gs = obb_geometry_similarity(mem.extents_xyz_m, drop_roi["extents_xyz_m"])
                            if ls >= self.min_reentry_lab_similarity and gs >= self.min_reentry_geometry_similarity:
                                best_drop = {
                                    **drop_roi,
                                    "camera_id": drop_roi["vis_cams"][0] if drop_roi["vis_cams"] else None,
                                    "lab_sim": ls,
                                    "geom_sim": gs,
                                }
                else:
                    for cand in _get_ws_clusters():
                        if float(np.linalg.norm(np.asarray(cand["centroid_xyz_m"]) - eff_pos)) < 0.055:
                            continue
                        if _overlaps_other_active(cand["centroid_xyz_m"]):
                            continue
                        c_mlab, c_lhist = _ensure_cluster_lab(cand)
                        ls = _lab_similarity(mem.mean_lab, mem.lab_hist, c_mlab, c_lhist)
                        gs = obb_geometry_similarity(mem.extents_xyz_m, cand["extents_xyz_m"])
                        if ls >= self.min_reentry_lab_similarity and gs >= self.min_reentry_geometry_similarity:
                            sc = 0.5 * (ls + gs)
                            if sc > best_drop_score:
                                best_drop_score = sc
                                best_drop = {**cand, "lab_sim": ls, "geom_sim": gs}

                if eff_roi["status"] == "empty_free":
                    drop_loc = best_drop["centroid_xyz_m"] if best_drop is not None else tuple(float(v) for v in eff_pos)
                    disp_drop = float(np.linalg.norm(np.asarray(drop_loc) - eff_pos)) if best_drop is not None else None
                    ev_drop = DynamicEvent4D(
                        event_id=self._next_event_id(eid, "mid_flight_drop"),
                        entity_id=eid,
                        kind="mid_flight_drop",
                        cursor=next_cursor,
                        observation_ns=observation_ns,
                        displacement_m=disp_drop,
                        speed_mps=(disp_drop / dt_s) if disp_drop is not None else None,
                        location_xyz_m=drop_loc,
                        reason="entity_dropped_from_effector_and_reacquired" if best_drop is not None else "effector_roi_observed_free_mid_flight",
                        metrics={
                            "effector_free_ratio": round(float(eff_roi["free_ratio"]), 4),
                            "reacquired_on_surface": best_drop is not None,
                            **({"lab_similarity": round(best_drop["lab_sim"], 4), "geometry_similarity": round(best_drop["geom_sim"], 4)} if best_drop else {}),
                        },
                    )
                    ent_events.append(ev_drop)
                    step_events.append(ev_drop)
                    prev_events.append(ev_drop)
                    if best_drop is not None:
                        c_drop = best_drop["centroid_xyz_m"]
                        mem.last_centroid_xyz_m = c_drop
                        mem.release_anchor_xyz_m = c_drop
                        mem.consecutive_still_steps = 0
                        lifecycle_updates[eid] = {
                            "state": "post_release_settling",
                            "world_xyz_m": c_drop,
                            "fov_status": "in_fov",
                            "observing_camera_id": best_drop["camera_id"],
                            "effector_id": None,
                            "reason": "mid_flight_drop_reacquired_on_surface",
                        }
                        if prev_st is not None:
                            updated_states_3d[eid] = self._shift_state_3d(prev_st, c_drop, best_drop["extents_xyz_m"], best_drop["z_bounds"], next_cursor)
                        prev_samples.append(
                            TrackSample4D(
                                revision=int(next_cursor.revision),
                                observation_ns=observation_ns,
                                sensor_clock_id=sensor_clock_id,
                                centroid_xyz_m=c_drop,
                                velocity_xyz_mps=None,
                                obb_extents_xyz_m=best_drop["extents_xyz_m"],
                                lifecycle_state="post_release_settling",
                                observing_camera_id=best_drop["camera_id"],
                            )
                        )
                        updated_tracks[eid] = EntityTrack4D(
                            entity_id=eid,
                            samples=tuple(prev_samples[-self.max_samples_per_track :]),
                            current_velocity_xyz_mps=None,
                            is_settling=True,
                            recent_events=tuple(prev_events[-self.max_events_per_track :]),
                        )
                    else:
                        if eid in updated_states_3d:
                            updated_states_3d[eid] = self._degrade_state_visibility(
                                updated_states_3d[eid],
                                "unknown",
                                "mid_flight_drop_location_unobserved",
                            )
                        lifecycle_updates[eid] = {
                            "state": "unknown",
                            "world_xyz_m": None,
                            "fov_status": "unknown",
                            "observing_camera_id": None,
                            "effector_id": None,
                            "reason": "mid_flight_drop_location_unobserved",
                        }
                        updated_tracks[eid] = EntityTrack4D(
                            entity_id=eid,
                            samples=tuple(prev_samples[-self.max_samples_per_track :]),
                            current_velocity_xyz_mps=None,
                            is_settling=False,
                            recent_events=tuple(prev_events[-self.max_events_per_track :]),
                        )
                continue

            # --- BRANCH B: Free / Settling / Occluded entity tracking ---
            search_r = max(0.085, 1.8 * float(max(mem.extents_xyz_m[:2])))
            if roi_radius_m is not None:
                search_r = max(0.06, float(roi_radius_m))
            eff_min_h = min(0.010, max(0.003, 0.40 * float(mem.extents_xyz_m[2])))
            roi = _extract_roi_cluster(
                views,
                prev_c_arr,
                search_r,
                mem.support_plane_z_m,
                min_height_above_support_m=eff_min_h,
                robot_link_capsules_world=norm_rcaps,
                min_stride=max(1, int(stride)) if fast_mode else 1,
                ref_mean_lab=mem.mean_lab,
                ref_lab_hist=mem.lab_hist,
                ref_extents_xyz_m=mem.extents_xyz_m,
                mobile_camera_ids=mobile_cam_ids,
                border_margin_frac=self.mobile_border_margin_frac,
            )

            # Handle occlusion or out-of-FOV honestly (preserve prior verified signature & location!)
            if roi["status"] in ("occluded", "out_of_fov"):
                mem.was_occluded_or_oof = True
                mem.mobile_disp_streak = 0
                mem.pending_mobile_centroid_xyz_m = None
                mem.mobile_reentry_streak = 0
                new_st = "remembered_out_of_fov" if roi["status"] == "out_of_fov" else "unknown"
                new_fov = "out_of_fov" if roi["status"] == "out_of_fov" else "occluded"
                if eid in updated_states_3d:
                    updated_states_3d[eid] = self._degrade_state_visibility(
                        updated_states_3d[eid],
                        "out_of_fov" if roi["status"] == "out_of_fov" else "occluded",
                        f"entity_{new_fov}_during_track_step",
                    )
                lifecycle_updates[eid] = {
                    "state": new_st,
                    "world_xyz_m": mem.last_centroid_xyz_m,
                    "fov_status": new_fov,
                    "observing_camera_id": None,
                    "effector_id": None,
                    "reason": f"entity_{new_fov}_during_track_step",
                    "newly_verified": False,
                }
                continue

            # If local ROI is empty, scan workspace in case entity rolled/slipped farther than search_r
            matched_cluster: dict[str, Any] | None = None
            lab_sim = 0.0
            geom_sim = 0.0
            rejected_foreign = False

            prev_was_occ = (
                (prev_st is not None and getattr(prev_st, "visibility", None) in ("occluded", "out_of_fov"))
                or (prev_lc is not None and getattr(prev_lc, "fov_status", None) in ("occluded", "out_of_fov"))
            )
            if prev_was_occ:
                mem.was_occluded_or_oof = True
            is_creation_frame = (
                len(prev_samples) == 0
                and mem.observed_ticks == 0
                and not mem.was_occluded_or_oof
                and not prev_was_occ
                and (prev_lc is None or prev_lc_state == "unknown")
            )
            if roi["status"] == "cluster":
                lab_sim = _lab_similarity(mem.mean_lab, mem.lab_hist, roi["mean_lab"], roi["lab_hist"])
                geom_sim = obb_geometry_similarity(mem.extents_xyz_m, roi["extents_xyz_m"])
                # Never apply occlusion-reentry foreign-object rejection to an entity on its own creation frame!
                if is_creation_frame and (lab_sim >= 0.50 or not any(mem.lab_hist)):
                    matched_cluster = {
                        **roi,
                        "camera_id": roi["vis_cams"][0] if roi["vis_cams"] else None,
                    }
                else:
                    # During occlusion re-entry (HARD RED LINE): strictly enforce BOTH Lab >= 0.60 AND OBB >= 0.60!
                    need_strict = mem.was_occluded_or_oof or prev_lc_state in ("unknown", "remembered_out_of_fov")
                    lab_thr = self.min_reentry_lab_similarity if need_strict else 0.50
                    geom_thr = self.min_reentry_geometry_similarity if need_strict else 0.50
                    if lab_sim >= lab_thr and geom_sim >= geom_thr:
                        matched_cluster = {
                            **roi,
                            "camera_id": roi["vis_cams"][0] if roi["vis_cams"] else None,
                        }
                    else:
                        rejected_foreign = True

            if matched_cluster is None and (not fast_mode) and (roi["status"] != "cluster" or not rejected_foreign):
                # Workspace fallback search (catches long post-release rolls!)
                best_sc = -1.0
                for cand in _get_ws_clusters():
                    if cand.get("mobile_border_only"):
                        continue
                    c_mlab, c_lhist = _ensure_cluster_lab(cand)
                    ls = _lab_similarity(mem.mean_lab, mem.lab_hist, c_mlab, c_lhist)
                    gs = obb_geometry_similarity(mem.extents_xyz_m, cand["extents_xyz_m"])
                    if ls >= self.min_reentry_lab_similarity and gs >= self.min_reentry_geometry_similarity:
                        dist_c = float(np.linalg.norm(np.asarray(cand["centroid_xyz_m"]) - prev_c_arr))
                        sc = 0.5 * (ls + gs) - 0.20 * dist_c
                        if sc > best_sc:
                            best_sc = sc
                            matched_cluster = cand
                            lab_sim, geom_sim = ls, gs

            if matched_cluster is None:
                # Moving-wrist frustum-border slivers must neither reject nor retire an entity on their own!
                if roi.get("mobile_border_only"):
                    mem.mobile_disp_streak = 0
                    mem.pending_mobile_centroid_xyz_m = None
                    mem.mobile_reentry_streak = 0
                    continue
                # Either foreign object rejected on re-entry OR entity missing after revisit!
                if rejected_foreign:
                    if eid in updated_states_3d:
                        updated_states_3d[eid] = self._degrade_state_visibility(
                            updated_states_3d[eid],
                            "unknown",
                            "occlusion_reentry_rejected_foreign_object",
                        )
                    lifecycle_updates[eid] = {
                        "state": "unknown",
                        "world_xyz_m": mem.last_centroid_xyz_m,
                        "fov_status": "in_fov",
                        "observing_camera_id": roi["vis_cams"][0] if roi["vis_cams"] else None,
                        "effector_id": None,
                        "reason": "occlusion_reentry_rejected_foreign_object",
                        "newly_verified": False,
                        "metrics": {
                            "lab_similarity": round(lab_sim, 4),
                            "geometry_similarity": round(geom_sim, 4),
                            "min_lab_similarity": self.min_reentry_lab_similarity,
                            "min_geometry_similarity": self.min_reentry_geometry_similarity,
                        },
                    }
                elif roi["status"] == "empty_free":
                    updated_states_3d.pop(eid, None)
                    self._memory.pop(eid, None)
                    lifecycle_updates[eid] = {
                        "state": "missing_after_revisit",
                        "world_xyz_m": mem.last_centroid_xyz_m,
                        "fov_status": "in_fov",
                        "observing_camera_id": roi["vis_cams"][0] if roi["vis_cams"] else None,
                        "effector_id": None,
                        "reason": "entity_absent_observed_free_in_track_step",
                        "newly_verified": False,
                    }
                continue

            # Moving-wrist frustum-border guard:
            # Clusters seen ONLY near a moving wrist image border are frustum-clipped and must NOT emit
            # spurious `occlusion_reentry` / `planar_displacement` / `external_perturbation` or poison centroids.
            corroborated_by_fixed = bool(matched_cluster.get("fixed_vis_cams"))
            mobile_border_only = bool(matched_cluster.get("mobile_border_only", False))
            if mobile_border_only:
                mem.mobile_disp_streak = 0
                mem.pending_mobile_centroid_xyz_m = None
                mem.mobile_reentry_streak = 0
                continue

            # Matched valid entity cluster! Compute 4D kinematics & state transitions
            c_now = matched_cluster["centroid_xyz_m"]
            c_now_arr = np.asarray(c_now, dtype=np.float64)
            disp_prev = float(np.linalg.norm(c_now_arr - prev_c_arr))
            if is_creation_frame or (prev_sample is None and not is_settling and disp_prev <= 0.010):
                vel_arr = np.zeros(3, dtype=np.float64)
            else:
                vel_arr = (c_now_arr - prev_c_arr) / dt_s
            speed_mps = float(np.linalg.norm(vel_arr))
            vel_t = (float(vel_arr[0]), float(vel_arr[1]), float(vel_arr[2]))
            cam_used = matched_cluster.get("camera_id")

            # Check occlusion re-entry event first (mobile-only interior requires >= 2 persistent ticks)
            was_occ = (not is_creation_frame) and (
                mem.was_occluded_or_oof or prev_lc_state in ("unknown", "remembered_out_of_fov")
            )
            reentry_confirmed = False
            if was_occ:
                if corroborated_by_fixed:
                    reentry_confirmed = True
                else:
                    mem.mobile_reentry_streak += 1
                    if mem.mobile_reentry_streak >= self.mobile_event_persistence_frames:
                        reentry_confirmed = True
                if reentry_confirmed:
                    mem.was_occluded_or_oof = False
                    mem.mobile_reentry_streak = 0
                    ev_re = DynamicEvent4D(
                        event_id=self._next_event_id(eid, "occlusion_reentry"),
                        entity_id=eid,
                        kind="occlusion_reentry",
                        cursor=next_cursor,
                        observation_ns=observation_ns,
                        displacement_m=disp_prev,
                        speed_mps=speed_mps,
                        location_xyz_m=c_now,
                        reason="entity_reidentified_after_occlusion_with_lab_and_obb_match",
                        metrics={
                            "lab_similarity": round(lab_sim, 4),
                            "geometry_similarity": round(geom_sim, 4),
                            "corroborated_by_fixed": corroborated_by_fixed,
                        },
                    )
                    ent_events.append(ev_re)
                    step_events.append(ev_re)
                    prev_events.append(ev_re)
                else:
                    # Wait for >= 2 persistent interior-FOV wrist ticks before emitting occlusion_reentry
                    continue
            else:
                mem.mobile_reentry_streak = 0

            # Check post-release settling vs motion
            new_lc_state = "in_fov_verified"
            new_reason = "tracked_4d_verified"
            defer_mobile_commit = False
            if is_settling:
                anchor = np.asarray(mem.release_anchor_xyz_m or mem.last_centroid_xyz_m, dtype=np.float64)
                disp_anchor = float(np.linalg.norm(c_now_arr - anchor))
                if disp_prev > self.post_release_disp_threshold_m or speed_mps > self.post_release_speed_threshold_mps:
                    mem.consecutive_still_steps = 0
                    new_lc_state = "post_release_settling"
                    new_reason = "post_release_motion_detected"
                    ev_m = DynamicEvent4D(
                        event_id=self._next_event_id(eid, "post_release_motion"),
                        entity_id=eid,
                        kind="post_release_motion",
                        cursor=next_cursor,
                        observation_ns=observation_ns,
                        displacement_m=disp_anchor,
                        speed_mps=speed_mps,
                        location_xyz_m=c_now,
                        reason="post_release_roll_or_slip_exceeded_threshold",
                        metrics={"step_displacement_m": round(disp_prev, 5), "anchor_displacement_m": round(disp_anchor, 5)},
                    )
                    ent_events.append(ev_m)
                    step_events.append(ev_m)
                    prev_events.append(ev_m)
                elif speed_mps < self.settle_speed_threshold_mps:
                    mem.consecutive_still_steps += 1
                    if mem.consecutive_still_steps >= self.settle_consecutive_frames:
                        is_settling = False
                        mem.release_anchor_xyz_m = None
                        new_lc_state = "relocated_verified"
                        new_reason = "post_release_settled_verified"
                        ev_s = DynamicEvent4D(
                            event_id=self._next_event_id(eid, "post_release_settled"),
                            entity_id=eid,
                            kind="post_release_settled",
                            cursor=next_cursor,
                            observation_ns=observation_ns,
                            displacement_m=disp_anchor,
                            speed_mps=speed_mps,
                            location_xyz_m=c_now,
                            reason="post_release_velocity_settled_for_consecutive_frames",
                            metrics={"consecutive_still_steps": mem.consecutive_still_steps},
                        )
                        ent_events.append(ev_s)
                        step_events.append(ev_s)
                        prev_events.append(ev_s)
                    else:
                        new_lc_state = "post_release_settling"
                        new_reason = "post_release_settling_awaiting_confirmation"
                else:
                    mem.consecutive_still_steps = 0
                    new_lc_state = "post_release_settling"
                    new_reason = "post_release_settling_in_progress"
            else:
                planar_disp = float(math.hypot(c_now_arr[0] - prev_c_arr[0], c_now_arr[1] - prev_c_arr[1]))
                vert_disp = float(abs(c_now_arr[2] - prev_c_arr[2]))
                wants_planar = (not was_occ) and (not is_creation_frame) and planar_disp >= 0.015 and vert_disp <= 0.025
                wants_perturb = (not was_occ) and (not is_creation_frame) and (not wants_planar) and (
                    disp_prev > 0.018 or (prev_sample is not None and disp_prev >= 0.008 and speed_mps > 0.045)
                )
                if wants_planar or wants_perturb:
                    disp_confirmed = corroborated_by_fixed
                    if not disp_confirmed:
                        if (
                            mem.pending_mobile_centroid_xyz_m is not None
                            and float(
                                np.linalg.norm(
                                    c_now_arr - np.asarray(mem.pending_mobile_centroid_xyz_m, dtype=np.float64)
                                )
                            )
                            <= 0.030
                        ):
                            mem.mobile_disp_streak += 1
                        else:
                            mem.mobile_disp_streak = 1
                        mem.pending_mobile_centroid_xyz_m = c_now
                        if mem.mobile_disp_streak >= self.mobile_event_persistence_frames:
                            disp_confirmed = True
                            mem.mobile_disp_streak = 0
                            mem.pending_mobile_centroid_xyz_m = None
                        else:
                            defer_mobile_commit = True
                    else:
                        mem.mobile_disp_streak = 0
                        mem.pending_mobile_centroid_xyz_m = None

                    if disp_confirmed and wants_planar:
                        new_lc_state = "relocated_verified"
                        new_reason = "planar_displacement_detected"
                        ev_pl = DynamicEvent4D(
                            event_id=self._next_event_id(eid, "planar_displacement"),
                            entity_id=eid,
                            kind="planar_displacement",
                            cursor=next_cursor,
                            observation_ns=observation_ns,
                            displacement_m=planar_disp,
                            speed_mps=speed_mps,
                            location_xyz_m=c_now,
                            reason="entity_displaced_laterally_on_support_plane",
                            metrics={
                                "planar_displacement_m": round(planar_disp, 5),
                                "vertical_delta_m": round(vert_disp, 5),
                                "corroborated_by_fixed": corroborated_by_fixed,
                            },
                        )
                        ent_events.append(ev_pl)
                        step_events.append(ev_pl)
                        prev_events.append(ev_pl)
                    elif disp_confirmed and wants_perturb:
                        new_lc_state = "relocated_verified"
                        new_reason = "external_perturbation_detected"
                        ev_p = DynamicEvent4D(
                            event_id=self._next_event_id(eid, "external_perturbation"),
                            entity_id=eid,
                            kind="external_perturbation",
                            cursor=next_cursor,
                            observation_ns=observation_ns,
                            displacement_m=disp_prev,
                            speed_mps=speed_mps,
                            location_xyz_m=c_now,
                            reason="unexpected_entity_displacement_detected",
                            metrics={"corroborated_by_fixed": corroborated_by_fixed},
                        )
                        ent_events.append(ev_p)
                        step_events.append(ev_p)
                        prev_events.append(ev_p)
                else:
                    mem.mobile_disp_streak = 0
                    mem.pending_mobile_centroid_xyz_m = None
                    if was_occ:
                        new_lc_state = "relocated_verified" if disp_prev > 0.025 else "in_fov_verified"
                        new_reason = "occlusion_reentry_verified"

            if defer_mobile_commit:
                # Hold off committing mobile-only unconfirmed displacement until >= 2 persistent interior ticks
                continue

            mem.last_centroid_xyz_m = c_now
            mem.observed_ticks += 1
            lifecycle_updates[eid] = {
                "state": new_lc_state,
                "world_xyz_m": c_now,
                "fov_status": "in_fov",
                "observing_camera_id": cam_used,
                "effector_id": None,
                "reason": new_reason,
                "newly_verified": True,
                "metrics": {"lab_similarity": round(lab_sim, 4), "geometry_similarity": round(geom_sim, 4)},
            }
            if prev_st is not None:
                updated_states_3d[eid] = self._shift_state_3d(
                    prev_st,
                    c_now,
                    matched_cluster["extents_xyz_m"],
                    matched_cluster["z_bounds"],
                    next_cursor,
                )

            sample = TrackSample4D(
                revision=int(next_cursor.revision),
                observation_ns=observation_ns,
                sensor_clock_id=sensor_clock_id,
                centroid_xyz_m=c_now,
                velocity_xyz_mps=vel_t,
                obb_extents_xyz_m=matched_cluster["extents_xyz_m"],
                lifecycle_state=new_lc_state,
                observing_camera_id=cam_used,
            )
            prev_samples.append(sample)
            updated_tracks[eid] = EntityTrack4D(
                entity_id=eid,
                samples=tuple(prev_samples[-self.max_samples_per_track :]),
                current_velocity_xyz_mps=vel_t,
                is_settling=is_settling,
                recent_events=tuple(prev_events[-self.max_events_per_track :]),
            )

        # --- Intruder detection (fast stride-4 foreground scan outside known entities) ---
        intruder_list: list[dict[str, Any]] = []
        next_pending_mobile_intruders: list[tuple[np.ndarray, int]] = []
        if detect_intruders:
            known_boxes = []
            for eid, m_ent in self._memory.items():
                lc_u = lifecycle_updates.get(eid)
                lc_p = prev_lifecycles.get(eid)
                eff_st = str(lc_u["state"]) if lc_u is not None else (str(getattr(lc_p, "state", "")) if lc_p is not None else "")
                if eff_st in ("missing_after_revisit", "held_by_effector"):
                    continue
                known_boxes.append(
                    (
                        eid,
                        np.asarray(m_ent.last_centroid_xyz_m, dtype=np.float64),
                        np.asarray(m_ent.extents_xyz_m, dtype=np.float64),
                    )
                )
            for cand in _get_ws_clusters():
                c_pos = np.asarray(cand["centroid_xyz_m"], dtype=np.float64)
                c_ext = cand["extents_xyz_m"]
                # Ignore room-scale static background structures (>0.35m)
                if max(c_ext) > 0.35:
                    continue
                # Moving-wrist frustum-border guard: suppress border-only wrist slivers completely,
                # and require >= 2 persistent interior-FOV ticks for wrist-only (uncorroborated) intruders.
                if cand.get("mobile_border_only"):
                    continue
                # Ignore clusters overlapping any known entity's padded XY footprint or active effector
                overlaps_known = False
                for _, kc, ke in known_boxes:
                    hx = max(0.08, 0.5 * float(ke[0]) + 0.055)
                    hy = max(0.08, 0.5 * float(ke[1]) + 0.055)
                    if abs(float(c_pos[0] - kc[0])) <= hx and abs(float(c_pos[1] - kc[1])) <= hy:
                        overlaps_known = True
                        break
                if overlaps_known:
                    continue
                overlaps_static_bg = False
                for bc, be in self._static_bg_boxes:
                    hx = max(0.06, 0.5 * float(be[0]) + 0.04)
                    hy = max(0.06, 0.5 * float(be[1]) + 0.04)
                    hz = max(0.06, 0.5 * float(be[2]) + 0.04)
                    if (
                        abs(float(c_pos[0] - bc[0])) <= hx
                        and abs(float(c_pos[1] - bc[1])) <= hy
                        and abs(float(c_pos[2] - bc[2])) <= hz
                    ):
                        overlaps_static_bg = True
                        break
                if overlaps_static_bg:
                    continue
                if any(float(np.linalg.norm(c_pos - ep)) <= 0.08 for ep in eff_xyz_map.values()):
                    continue
                if norm_rcaps and bool(mask_points_in_world_capsules(c_pos.reshape(1, 3), norm_rcaps, pad_m=0.025)[0]):
                    continue
                corrob_fixed = bool(cand.get("fixed_vis_cams"))
                if not corrob_fixed:
                    prev_streak = 0
                    for p_pos, p_st in self._pending_mobile_intruders:
                        if float(np.linalg.norm(c_pos - p_pos)) <= 0.10:
                            prev_streak = max(prev_streak, int(p_st))
                    cur_streak = prev_streak + 1
                    next_pending_mobile_intruders.append((c_pos.copy(), cur_streak))
                    if cur_streak < self.mobile_event_persistence_frames:
                        continue
                # Novel dynamic foreground object (e.g., human hand/arm entering workspace)
                approaching = [
                    eid
                    for eid, kc, ke in known_boxes
                    if max(float(ke[0]), float(ke[1]), float(ke[2])) <= 0.35
                    and float(np.linalg.norm(c_pos - kc)) <= 0.16
                ]
                intruder_list.append(
                    {
                        "centroid_xyz_m": [round(float(v), 5) for v in cand["centroid_xyz_m"]],
                        "extents_xyz_m": [round(float(v), 5) for v in cand["extents_xyz_m"]],
                        "point_count": int(cand["point_count"]),
                        "camera_id": cand["camera_id"],
                        "corroborated_by_fixed": corrob_fixed,
                        "approaching_entity_ids": approaching,
                    }
                )
                for near_eid in approaching:
                    ev_int = DynamicEvent4D(
                        event_id=self._next_event_id(near_eid, "intruder_interference"),
                        entity_id=near_eid,
                        kind="intruder_interference",
                        cursor=next_cursor,
                        observation_ns=observation_ns,
                        displacement_m=None,
                        speed_mps=None,
                        location_xyz_m=cand["centroid_xyz_m"],
                        reason="untracked_dynamic_intruder_near_entity",
                        metrics={"corroborated_by_fixed": corrob_fixed},
                    )
                    step_events.append(ev_int)
                    if near_eid in updated_tracks:
                        tr_old = updated_tracks[near_eid]
                        updated_tracks[near_eid] = EntityTrack4D(
                            entity_id=tr_old.entity_id,
                            samples=tr_old.samples,
                            current_velocity_xyz_mps=tr_old.current_velocity_xyz_mps,
                            is_settling=tr_old.is_settling,
                            recent_events=tuple((*tr_old.recent_events, ev_int)[-self.max_events_per_track :]),
                        )
        self._pending_mobile_intruders = next_pending_mobile_intruders
        for view in views:
            self._prev_cam_poses[view.camera_id] = np.asarray(view.world_from_camera_4x4, dtype=np.float64).copy()

        intruder_verdict = IntruderAlert4D(
            detected=bool(intruder_list),
            intruders=tuple(intruder_list),
            reason="dynamic_intruder_detected" if intruder_list else "no_intruder_detected",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "tracks": updated_tracks,
            "states_3d": updated_states_3d,
            "lifecycle_updates": lifecycle_updates,
            "events": tuple(step_events),
            "intruder_verdict": intruder_verdict,
            "latency_ms": elapsed_ms,
        }

    @staticmethod
    def _shift_state_3d(
        prev_st: ObjectState3D,
        new_centroid: tuple[float, float, float],
        new_extents: tuple[float, float, float],
        z_bounds: tuple[float, float],
        cursor: Any,
    ) -> ObjectState3D:
        new_obb = OrientedBox3D(
            center_xyz_m=new_centroid,
            extents_xyz_m=new_extents,
            rotation_3x3=prev_st.obb.rotation_3x3,
            principal_axis_xyz=prev_st.obb.principal_axis_xyz,
            up_alignment_cos=prev_st.obb.up_alignment_cos,
        )
        z_lo, z_hi = float(z_bounds[0]), float(z_bounds[1])
        z_mid = 0.5 * (z_lo + z_hi)
        sup_z = prev_st.height.support_plane_z_m
        new_h = HeightDistribution3D(
            z_min_m=z_lo,
            z_p10_m=z_lo + 0.1 * (z_hi - z_lo),
            z_p50_m=z_mid,
            z_p90_m=z_lo + 0.9 * (z_hi - z_lo),
            z_max_m=z_hi,
            support_plane_z_m=sup_z,
            clearance_above_support_m=(z_lo - sup_z) if sup_z is not None else None,
        )
        return replace(
            prev_st,
            obb=new_obb,
            height=new_h,
            visibility="verified",
            last_verified_cursor=cursor,
        )

    @staticmethod
    def _degrade_state_visibility(
        prev_st: ObjectState3D,
        visibility: str,
        reason: str,
    ) -> ObjectState3D:
        return replace(
            prev_st,
            visibility=visibility,
            observing_camera_ids=(),
            projected_bboxes_by_cam=MappingProxyType({}),
            metrics={**dict(prev_st.metrics), "tracker_visibility_reason": reason},
        )
