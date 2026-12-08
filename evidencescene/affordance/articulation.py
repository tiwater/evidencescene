"""Articulated prismatic and revolute fixture registration, VO epoch re-anchoring, and angle tracking."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from evidencescene.affordance.parts import estimate_local_surface_normal_xy
from evidencescene.affordance.types import (
    PrismaticArticulationVerdict,
    RevoluteArticulationVerdict,
)
from evidencescene.spatial_relations import ReobservationHint
from evidencescene.spatial_state import MeasuredAffordanceAnchor, SceneCursor


def _fit_revolute_panel_tangent_xy(
    pts_w: np.ndarray,
    hinge_xyz: Sequence[float],
    ref_angle_rad: float,
    r_lever: float,
    panel_z_m: float,
    *,
    min_points: int = 24,
) -> tuple[float, tuple[float, float], float, float] | None:
    """Fit a vertical 3D plane (SVD normal) to door-panel points near the hinge-to-panel ray.

    Because the front and back faces of a rigid door panel are parallel planes, the fitted
    horizontal tangent direction perpendicular to the panel normal is invariant to door
    thickness (±t/2) and camera viewpoint — eliminating cross-camera angular drift.

    Returns ``(tangent_angle_rad, normal_xy, span_m, plane_rmse_m)`` or ``None`` if the
    observed patch is too small, non-planar, or not a vertical door face (e.g. thin top edge).
    """
    if len(pts_w) < min_points:
        return None
    h_xy = np.asarray(hinge_xyz[:2], dtype=np.float64)
    u_arc = np.array([math.cos(ref_angle_rad), math.sin(ref_angle_rad)], dtype=np.float64)
    n_arc = np.array([-u_arc[1], u_arc[0]], dtype=np.float64)
    dxy = pts_w[:, :2] - h_xy[None, :]
    along = dxy @ u_arc
    perp = np.abs(dxy @ n_arc)
    dz = np.abs(pts_w[:, 2] - float(panel_z_m))
    r_lo = max(0.03, 0.25 * float(r_lever))
    r_hi = min(max(0.20, 1.8 * float(r_lever)), float(r_lever) + 0.12)
    sel = (dz <= 0.120) & (along >= r_lo) & (along <= r_hi) & (perp <= 0.036)
    panel = pts_w[sel]
    if len(panel) < min_points:
        return None
    mean_p = panel.mean(axis=0)
    centered = panel - mean_p[None, :]
    cov = (centered.T @ centered) / float(len(centered))
    evals, evecs = np.linalg.eigh(cov)
    if float(evals[1]) <= 1e-8 or (float(evals[0]) / max(float(evals[1]), 1e-12)) > 0.08:
        return None
    n_3d = evecs[:, 0].astype(np.float64)
    # Require a vertical door panel face (normal nearly horizontal, |n_z| <= 0.35)
    if abs(float(n_3d[2])) > 0.35:
        return None
    n_xy_norm = float(math.hypot(float(n_3d[0]), float(n_3d[1])))
    if n_xy_norm < 1e-6:
        return None
    n_xy = np.array([float(n_3d[0]) / n_xy_norm, float(n_3d[1]) / n_xy_norm], dtype=np.float64)
    t_xy = np.array([-n_xy[1], n_xy[0]], dtype=np.float64)
    if float(np.dot(t_xy, u_arc)) < 0.0:
        t_xy = -t_xy
    cos_align = float(np.clip(np.dot(t_xy, u_arc), -1.0, 1.0))
    if math.acos(cos_align) > 0.28:
        return None
    proj_t = (panel[:, :2] - mean_p[None, :2]) @ t_xy
    span_t = float(np.percentile(proj_t, 95) - np.percentile(proj_t, 5))
    if span_t < 0.050:
        return None
    proj_n = centered @ n_3d
    rmse_m = float(np.sqrt(np.mean(proj_n ** 2)))
    if rmse_m > 0.014:
        return None
    # Verify fitted panel plane passes near the hinge axis (rejects disconnected parallel walls)
    hinge_plane_dist = abs(float(np.dot(h_xy - mean_p[:2], n_xy)))
    if hinge_plane_dist > 0.055:
        return None
    return float(math.atan2(t_xy[1], t_xy[0])), (float(n_xy[0]), float(n_xy[1])), span_t, rmse_m


def _mask_points_in_capsules_local(
    pts_w: np.ndarray,
    capsules: Sequence[Any] | None,
    *,
    pad_m: float = 0.020,
) -> np.ndarray:
    """Return boolean mask of points lying inside any world-frame capsule (pure numpy, zero volumetric import)."""
    n = int(len(pts_w))
    if n == 0 or not capsules:
        return np.zeros((n,), dtype=bool)
    hit = np.zeros((n,), dtype=bool)
    pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
    pad = max(0.0, float(pad_m))
    for cap in capsules:
        if isinstance(cap, Mapping):
            p0 = np.asarray(cap.get("p0_local_m", cap.get("p0", (0.0, 0.0, 0.0))), dtype=np.float64).reshape(3)
            p1 = np.asarray(cap.get("p1_local_m", cap.get("p1", (0.0, 0.0, 0.0))), dtype=np.float64).reshape(3)
            rad = float(cap.get("radius_m", cap.get("radius", 0.0)))
        else:
            p0 = np.asarray(getattr(cap, "p0_local_m"), dtype=np.float64).reshape(3)
            p1 = np.asarray(getattr(cap, "p1_local_m"), dtype=np.float64).reshape(3)
            rad = float(getattr(cap, "radius_m"))
        ab = p1 - p0
        ab_sq = float(np.dot(ab, ab))
        ap = pts - p0[None, :]
        if ab_sq <= 1e-12:
            d_sq = np.sum(ap * ap, axis=1)
        else:
            t = np.clip((ap @ ab) / ab_sq, 0.0, 1.0)
            closest = p0[None, :] + t[:, None] * ab[None, :]
            diff = pts - closest
            d_sq = np.sum(diff * diff, axis=1)
        thr = rad + pad
        hit |= d_sq <= (thr * thr)
    return hit


def _extract_baseline_static_voxels_z(
    views: Sequence[Any],
    hinge_xyz: Sequence[float],
    panel_xyz: Sequence[float],
    *,
    r_lever: float,
    ang0: float,
    exclude_closed_half_rad: float = 0.22,
    voxel_size_m: float = 0.015,
    max_voxels: int = 1500,
) -> np.ndarray:
    """Capture compact 3D static voxels around ``hinge_xyz`` outside the closed door blade at baseline."""
    h_arr = np.asarray(hinge_xyz, dtype=np.float64)
    r_hi_band = min(max(0.20, 1.8 * r_lever), r_lever + 0.14)
    r_lo_band = max(0.03, 0.20 * r_lever)
    arc_aabb = (
        float(h_arr[0] - r_hi_band),
        float(h_arr[0] + r_hi_band),
        float(h_arr[1] - r_hi_band),
        float(h_arr[1] + r_hi_band),
        float(panel_xyz[2] - 0.130),
        float(panel_xyz[2] + 0.130),
    )
    chunks: list[np.ndarray] = []
    for vw in views:
        roi = vw.project_aabb_to_pixel_roi(arc_aabb, pad_px=4)
        if roi is None:
            continue
        v0r, v1r, u0r, u1r = roi
        pts, _, _ = vw.backproject_roi(v0r, v1r, u0r, u1r)
        if len(pts) == 0:
            continue
        dz = np.abs(pts[:, 2] - float(panel_xyz[2]))
        dxy = pts[:, :2] - h_arr[:2]
        rs = np.hypot(dxy[:, 0], dxy[:, 1])
        in_band = (dz <= 0.125) & (rs >= r_lo_band) & (rs <= r_hi_band)
        if not np.any(in_band):
            continue
        pb = pts[in_band]
        dxy_b = dxy[in_band]
        ang_b = np.arctan2(dxy_b[:, 1], dxy_b[:, 0])
        delta_b = np.arctan2(np.sin(ang_b - ang0), np.cos(ang_b - ang0))
        static_sel = np.abs(delta_b) > float(exclude_closed_half_rad)
        if np.any(static_sel):
            chunks.append(pb[static_sel])
    if not chunks:
        return np.empty((0, 3), dtype=np.float32)
    all_st = np.vstack(chunks)
    inv_v = 1.0 / max(0.005, float(voxel_size_m))
    ijk = np.floor(all_st * inv_v).astype(np.int64)
    off = 1 << 20
    keys = ((ijk[:, 0] + off) << 42) | ((ijk[:, 1] + off) << 21) | (ijk[:, 2] + off)
    _, first_idx = np.unique(keys, return_index=True)
    uniq = all_st[first_idx]
    if len(uniq) > max_voxels:
        pick = np.linspace(0, len(uniq) - 1, max_voxels, dtype=np.int64)
        uniq = uniq[pick]
    out = np.asarray(uniq, dtype=np.float32)
    out.setflags(write=False)
    return out


def _extract_angular_modes(
    angles: np.ndarray,
    *,
    half_width_rad: float = 0.15,
    min_count: int = 6,
    max_modes: int = 4,
) -> list[tuple[float, int]]:
    """Extract up to ``max_modes`` well-separated angular clusters ``(median_rad, count)``."""
    rem = np.asarray(angles, dtype=np.float64).copy()
    modes: list[tuple[float, int]] = []
    width = 2.0 * max(0.02, float(half_width_rad))
    sep = max(0.24, 1.5 * float(half_width_rad))
    for _ in range(max_modes):
        n = len(rem)
        if n < min_count:
            break
        arr = np.sort(rem)
        best_lo = 0
        best_hi = 0
        best_cnt = 0
        j = 0
        for i in range(n):
            lim = arr[i] + width
            while j < n and arr[j] <= lim:
                j += 1
            cnt = j - i
            if cnt > best_cnt:
                best_cnt = cnt
                best_lo = i
                best_hi = j
        if best_cnt < min_count:
            break
        med = float(np.median(arr[best_lo:best_hi]))
        modes.append((med, int(best_cnt)))
        diff = np.abs(np.arctan2(np.sin(rem - med), np.cos(rem - med)))
        rem = rem[diff > sep]
    return modes


def _dominant_angular_cluster_median(angles: Sequence[float], *, half_width_rad: float = 0.15) -> float:
    """Return the median of the densest angular cluster within ``±half_width_rad`` (robust to adjacent doors/walls)."""
    arr = np.sort(np.asarray(angles, dtype=np.float64))
    n = len(arr)
    if n == 0:
        raise ValueError("angles must be non-empty")
    if n <= 3:
        return float(np.median(arr))
    width = 2.0 * max(0.02, float(half_width_rad))
    best_lo = 0
    best_hi = 0
    best_count = 0
    j = 0
    for i in range(n):
        limit = arr[i] + width
        while j < n and arr[j] <= limit:
            j += 1
        cnt = j - i
        if cnt > best_count:
            best_count = cnt
            best_lo = i
            best_hi = j
    return float(np.median(arr[best_lo:best_hi]))



class ArticulationMixin:
    """Mixin providing prismatic & revolute articulation registration, re-anchoring, and assessment."""

    def register_prismatic_fixture(
        self,
        fixture_id: str,
        *,
        camera_id: str,
        front_face_pixel_uv: tuple[int, int],
        pull_normal_xy: tuple[float, float] | None = None,
        baseline_state: str = "closed",
        cursor: SceneCursor | None = None,
        expected_cursor: SceneCursor | None = None,
    ) -> bool:
        """Register a prismatic articulated fixture (e.g. drawer front face) at baseline."""
        if baseline_state not in ("closed", "open"):
            raise ValueError("baseline_state must be 'closed' or 'open'")
        rec = self.evaluator._resolve_record(cursor)
        if rec is None or camera_id not in rec.views:
            return False
        view = rec.views[camera_id]
        u, v = int(front_face_pixel_uv[0]), int(front_face_pixel_uv[1])
        h, w = view.depth_m.shape
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            return False
        pts, _, _ = view.backproject_roi(v - 2, v + 3, u - 2, u + 3)
        if len(pts) == 0:
            return False
        face_xyz = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])), float(np.median(pts[:, 2])))

        if pull_normal_xy is not None:
            n_vec = np.asarray(pull_normal_xy, dtype=np.float64).reshape(2)
            if not np.isfinite(n_vec).all():
                raise ValueError("pull_normal_xy must contain 2 finite coordinates")
        else:
            # Auto-estimate true vertical front-face outward normal via local 3D plane SVD!
            svd_n = estimate_local_surface_normal_xy(
                list(rec.views.values()),
                face_xyz,
                view.camera_position_m,
                radius_m=0.055,
            )
            if svd_n is not None:
                n_vec = np.asarray(svd_n, dtype=np.float64)
            else:
                # Fallback outward normal: horizontal vector from face toward the observing camera
                n_vec = np.asarray(view.camera_position_m[:2], dtype=np.float64) - np.asarray(face_xyz[:2], dtype=np.float64)
        norm = float(np.linalg.norm(n_vec))
        if norm < 1e-6:
            return False
        n_unit = (float(n_vec[0] / norm), float(n_vec[1] / norm))
        fid = str(fixture_id)
        pri_entry = (face_xyz, n_unit, rec.cursor.epoch, baseline_state)
        anchor = MeasuredAffordanceAnchor(
            anchor_id=f"{fid}:front_face",
            entity_id=fid,
            kind="prismatic_front_face",
            world_xyz_m=face_xyz,
            cursor=rec.cursor,
            metadata={"pull_normal_xy": list(n_unit), "baseline_state": baseline_state},
        )
        base_cur = (
            self.evaluator._coerce_cursor(expected_cursor)
            if expected_cursor is not None
            else self.evaluator.store.snapshot().cursor
        )
        self.evaluator.store.commit_bundle(
            base_cur,
            prismatic_baselines={fid: pri_entry},
            affordance_anchors={anchor.anchor_id: anchor},
            cause="observation",
        )
        return True

    def assess_prismatic_articulation(
        self,
        fixture_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        closed_threshold_m: float = 0.025,
        open_threshold_m: float = 0.080,
        max_travel_m: float = 0.45,
        camera_ids: Sequence[str] | None = None,
        publish_anchors: bool = True,
        robot_link_capsules_world: Sequence[Any] | None = None,
    ) -> PrismaticArticulationVerdict:
        """Measure signed 3D prismatic extension along a registered fixture's pull normal."""
        if not np.isfinite(max_travel_m) or float(max_travel_m) <= 0.0:
            raise ValueError("max_travel_m must be a positive finite float")
        travel = max(0.05, float(max_travel_m))
        rec = self.evaluator._resolve_record(cursor)
        pri_entry = rec.snapshot.prismatic_baselines.get(fixture_id) if rec is not None else None
        if rec is None or pri_entry is None:
            cur = rec.cursor if rec is not None else self.evaluator.store.snapshot().cursor
            return PrismaticArticulationVerdict(
                decision="unavailable",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=None,
                front_face_xyz_m=None,
                pull_approach_xyz_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="prismatic_fixture_not_registered",
                missing_evidence=(f"prismatic_baseline:{fixture_id}",),
            )

        pri_meta: dict[str, Any] = {}
        if len(pri_entry) >= 5 and isinstance(pri_entry[4], Mapping):
            base_xyz, n_unit, base_epoch, baseline_state, raw_pm = pri_entry[:5]
            pri_meta = dict(raw_pm)
        else:
            base_xyz, n_unit, base_epoch, baseline_state = pri_entry[:4]
        if pri_meta.get("status") == "epoch_reset_vo_abstained":
            return PrismaticArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=n_unit,
                front_face_xyz_m=base_xyz,
                pull_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="epoch_reset_vo_abstained",
                missing_evidence=(f"prismatic_reanchor:{fixture_id}",),
                metrics={"fixture_status": "epoch_reset_vo_abstained", "prior_epoch": int(base_epoch), "current_epoch": int(rec.cursor.epoch)},
            )
        if base_epoch != rec.cursor.epoch:
            return PrismaticArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=n_unit,
                front_face_xyz_m=None,
                pull_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="fixture_baseline_from_prior_epoch",
                missing_evidence=(f"prismatic_baseline:{fixture_id}",),
            )

        active_cams = self.evaluator._active_camera_ids_for_record(
            rec,
            camera_ids=camera_ids,
            prefer_current_station=True,
        )
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self.evaluator._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return PrismaticArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=n_unit,
                front_face_xyz_m=None,
                pull_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_articulation_query",
                missing_evidence=tuple(fresh_missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=fixture_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        float(base_xyz[0] + 0.25 * n_unit[0]),
                        float(base_xyz[1] + 0.25 * n_unit[1]),
                        float(base_xyz[2] + 0.12),
                    ),
                    reason="Acquire a fresh calibrated observation of the prismatic fixture before assessing extension.",
                ),
                metrics=fresh_metrics,
            )

        self.evaluator._verify_registered_depths(rec, active_cams)

        # Collect 3D points along the horizontal corridor centered on base_xyz along ±n_unit
        n_arr = np.asarray(n_unit, dtype=np.float64)
        t_arr = np.array([-n_arr[1], n_arr[0]], dtype=np.float64)
        base_xy = np.asarray(base_xyz[:2], dtype=np.float64)
        base_z = float(base_xyz[2])

        proj_vals: list[float] = []
        pts_hit: list[np.ndarray] = []
        for cam in active_cams:
            view = rec.views[cam]
            pw = view.depth_to_world()
            val = view.effective_valid_mask()
            if not val.any():
                continue
            pts = pw[val]
            if robot_link_capsules_world and len(pts) > 0:
                in_rob_p = _mask_points_in_capsules_local(pts, robot_link_capsules_world, pad_m=0.022)
                if np.any(in_rob_p):
                    pts = pts[~in_rob_p]
                    if len(pts) == 0:
                        continue
            dz = np.abs(pts[:, 2] - base_z)
            dxy = pts[:, :2] - base_xy
            lat = np.abs(dxy @ t_arr)
            along = dxy @ n_arr
            along_lo, along_hi = (-travel, 0.04) if baseline_state == "open" else (-0.04, travel)
            sel = (dz <= 0.030) & (lat <= 0.035) & (along >= along_lo) & (along <= along_hi)
            if sel.any():
                proj_vals.extend(along[sel].tolist())
                pts_hit.append(pts[sel])

        if len(proj_vals) < 10:
            return PrismaticArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                extension_m=None,
                pull_normal_xy=n_unit,
                front_face_xyz_m=None,
                pull_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="articulated_front_face_occluded_or_missing_depth",
                missing_evidence=(f"front_face_depth:{fixture_id}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"front_face_depth:{fixture_id}",),
                    target_entity_id=fixture_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        float(base_xyz[0] + 0.25 * n_unit[0]),
                        float(base_xyz[1] + 0.25 * n_unit[1]),
                        float(base_z + 0.12),
                    ),
                    reason="Position camera in front of fixture normal to measure prismatic displacement.",
                ),
                metrics=fresh_metrics,
            )

        # Front-most measured face along pull normal (90th percentile rejects stray outliers)
        ext_m = float(np.percentile(proj_vals, 90))
        cur_face_xyz = (
            float(base_xyz[0] + ext_m * n_unit[0]),
            float(base_xyz[1] + ext_m * n_unit[1]),
            base_z,
        )
        approach_xyz = (
            float(cur_face_xyz[0] + 0.10 * n_unit[0]),
            float(cur_face_xyz[1] + 0.10 * n_unit[1]),
            base_z,
        )
        if baseline_state == "open":
            if ext_m <= -open_threshold_m:
                state = "closed"
            elif ext_m <= -closed_threshold_m:
                state = "partially_open"
            else:
                state = "open"
        else:
            if ext_m < closed_threshold_m:
                state = "closed"
            elif ext_m < open_threshold_m:
                state = "partially_open"
            else:
                state = "open"

        if publish_anchors:
            self.evaluator.register_affordance_anchor(
                f"{fixture_id}:front_face",
                cur_face_xyz,
                entity_id=str(fixture_id),
                kind="prismatic_front_face",
                cursor=rec.cursor,
                metadata={"extension_m": round(ext_m, 5), "state": state},
            )
            self.evaluator.register_affordance_anchor(
                f"{fixture_id}:pull_approach",
                approach_xyz,
                entity_id=str(fixture_id),
                kind="prismatic_pull_approach",
                cursor=rec.cursor,
                metadata={"extension_m": round(ext_m, 5), "state": state},
            )

        return PrismaticArticulationVerdict(
            decision=state,
            fixture_id=fixture_id,
            extension_m=ext_m,
            pull_normal_xy=n_unit,
            front_face_xyz_m=cur_face_xyz,
            pull_approach_xyz_m=approach_xyz,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=f"prismatic_front_face_extension_measured_{state}",
            metrics={
                **fresh_metrics,
                "extension_m": ext_m,
                "max_travel_m": travel,
                "face_sample_count": len(proj_vals),
                "active_cameras": list(active_cams),
            },
        )

    def register_revolute_fixture(
        self,
        fixture_id: str,
        *,
        camera_id: str,
        panel_pixel_uv: tuple[int, int],
        hinge_xyz_m: tuple[float, float, float],
        hinge_axis: str = "z",
        baseline_state: str = "closed",
        cursor: SceneCursor | None = None,
        publish_anchors: bool = True,
        expected_cursor: SceneCursor | None = None,
        _extra_meta: Mapping[str, Any] | None = None,
        _closed_panel_normal_xyz: Sequence[float] | None = None,
        _cause: str = "observation",
    ) -> bool:
        """Register a revolute hinged fixture (cabinet/microwave door or lid) at baseline."""
        if hinge_axis not in ("z", "horizontal"):
            raise ValueError("hinge_axis must be 'z' or 'horizontal'")
        if baseline_state not in ("closed", "open"):
            raise ValueError("baseline_state must be 'closed' or 'open'")
        h_in = np.asarray(hinge_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(h_in).all():
            raise ValueError("hinge_xyz_m must contain 3 finite coordinates")
        rec = self.evaluator._resolve_record(cursor)
        if rec is None or camera_id not in rec.views:
            return False
        view = rec.views[camera_id]
        u, v = int(panel_pixel_uv[0]), int(panel_pixel_uv[1])
        h, w = view.depth_m.shape
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            return False
        pw = view.depth_to_world()
        val = view.effective_valid_mask()
        patch_v = val[v - 2 : v + 3, u - 2 : u + 3]
        if not patch_v.any():
            return False
        pts = pw[v - 2 : v + 3, u - 2 : u + 3][patch_v]
        panel_xyz = (float(np.median(pts[:, 0])), float(np.median(pts[:, 1])), float(np.median(pts[:, 2])))
        hinge_t = (float(hinge_xyz_m[0]), float(hinge_xyz_m[1]), float(hinge_xyz_m[2]))
        lever = float(np.linalg.norm(np.asarray(panel_xyz[:2]) - np.asarray(hinge_t[:2]))) if hinge_axis == "z" else float(np.linalg.norm(np.asarray(panel_xyz) - np.asarray(hinge_t)))
        if lever < 0.03:
            return False
        door_front_xy: tuple[float, float] | None = None
        base_plane_ang: float | None = None
        baseline_static_xyz = np.empty((0, 3), dtype=np.float32)
        if hinge_axis == "z":
            v0_xy = np.asarray(panel_xyz[:2], dtype=np.float64) - np.asarray(hinge_t[:2], dtype=np.float64)
            v0_n = float(np.linalg.norm(v0_xy))
            if v0_n > 1e-6:
                ang0_ray = float(math.atan2(v0_xy[1], v0_xy[0]))
                if baseline_state == "closed":
                    perp = np.array([-v0_xy[1] / v0_n, v0_xy[0] / v0_n], dtype=np.float64)
                    to_cam_xy = np.asarray(view.camera_position_m[:2], dtype=np.float64) - np.asarray(panel_xyz[:2], dtype=np.float64)
                    proj_front = float(np.dot(to_cam_xy, perp))
                    if abs(proj_front) >= 0.05:
                        if proj_front < 0.0:
                            perp = -perp
                        door_front_xy = (float(perp[0]), float(perp[1]))
                    baseline_static_xyz = _extract_baseline_static_voxels_z(
                        list(rec.views.values()),
                        hinge_t,
                        panel_xyz,
                        r_lever=lever,
                        ang0=ang0_ray,
                    )
                if val.any():
                    fit0 = _fit_revolute_panel_tangent_xy(pw[val], hinge_t, ang0_ray, lever, panel_xyz[2])
                    if fit0 is not None:
                        base_plane_ang = fit0[0]
        base_meta: dict[str, Any] = {
            "status": "active",
            "baseline_cursor": rec.cursor.to_dict(),
            "baseline_static_xyz": baseline_static_xyz,
            "baseline_static_voxel_count": int(len(baseline_static_xyz)),
        }
        if _extra_meta:
            base_meta.update(dict(_extra_meta))
        if _closed_panel_normal_xyz is not None:
            cn = np.asarray(_closed_panel_normal_xyz, dtype=np.float64).reshape(3)
            cn_n = float(np.linalg.norm(cn))
            if cn_n > 1e-6:
                cn = cn / cn_n
                base_meta["closed_panel_normal_xyz"] = (round(float(cn[0]), 6), round(float(cn[1]), 6), round(float(cn[2]), 6))
                n2 = float(math.hypot(float(cn[0]), float(cn[1])))
                if n2 > 1e-6:
                    door_front_xy = (float(cn[0] / n2), float(cn[1] / n2))
        fid = str(fixture_id)
        rev_entry = (
            hinge_t,
            panel_xyz,
            hinge_axis,
            rec.cursor.epoch,
            baseline_state,
            door_front_xy,
            base_plane_ang,
            base_meta,
        )
        anchors_map: dict[str, MeasuredAffordanceAnchor] | None = None
        if publish_anchors:
            anchors_map = {
                f"{fid}:hinge": MeasuredAffordanceAnchor(
                    anchor_id=f"{fid}:hinge",
                    entity_id=fid,
                    kind="revolute_hinge",
                    world_xyz_m=hinge_t,
                    cursor=rec.cursor,
                    metadata={"hinge_axis": hinge_axis, "baseline_state": baseline_state},
                ),
                f"{fid}:panel_point": MeasuredAffordanceAnchor(
                    anchor_id=f"{fid}:panel_point",
                    entity_id=fid,
                    kind="revolute_panel_point",
                    world_xyz_m=panel_xyz,
                    cursor=rec.cursor,
                    metadata={"hinge_axis": hinge_axis, "baseline_state": baseline_state},
                ),
            }
        base_cur = (
            self.evaluator._coerce_cursor(expected_cursor)
            if expected_cursor is not None
            else self.evaluator.store.snapshot().cursor
        )
        self.evaluator.store.commit_bundle(
            base_cur,
            revolute_baselines={fid: rev_entry},
            affordance_anchors=anchors_map,
            cause=_cause,
        )
        return True

    def reanchor_revolute_fixture(
        self,
        fixture_id: str,
        *,
        hinge_xyz_m: Sequence[float] | None = None,
        camera_id: str | None = None,
        panel_pixel_uv: Sequence[int] | None = None,
        panel_xyz_m: Sequence[float] | None = None,
        closed_panel_normal_xyz: Sequence[float] | None = None,
        hinge_axis: str | None = None,
        baseline_state: str | None = None,
        preserve_baseline_state: bool = True,
        cursor: SceneCursor | None = None,
        publish_anchors: bool = True,
        expected_cursor: SceneCursor | None = None,
    ) -> dict[str, Any]:
        """Fast seed/plane/pixel re-anchoring of a registered revolute fixture after an unaligned epoch reset (es-pnh)."""
        fid = str(fixture_id)
        if hinge_xyz_m is not None and not np.isfinite(np.asarray(hinge_xyz_m, dtype=np.float64).reshape(3)).all():
            raise ValueError("hinge_xyz_m must contain 3 finite coordinates")
        if panel_xyz_m is not None and not np.isfinite(np.asarray(panel_xyz_m, dtype=np.float64).reshape(3)).all():
            raise ValueError("panel_xyz_m must contain 3 finite coordinates")
        if closed_panel_normal_xyz is not None and not np.isfinite(np.asarray(closed_panel_normal_xyz, dtype=np.float64).reshape(3)).all():
            raise ValueError("closed_panel_normal_xyz must contain 3 finite coordinates")
        rec = self.evaluator._resolve_record(cursor)
        if rec is None:
            return {"reanchored": False, "fixture_id": fid, "reason": "no_published_scene_revision"}
        old_entry = rec.snapshot.revolute_baselines.get(fid)
        old_hinge: tuple[float, float, float] | None = None
        old_panel: tuple[float, float, float] | None = None
        old_axis = "z"
        old_base_state = "closed"
        old_df: tuple[float, float] | None = None
        old_meta: dict[str, Any] = {}
        same_epoch_old = False
        if old_entry is not None:
            old_axis = str(old_entry[2])
            old_base_state = str(old_entry[4])
            if len(old_entry) >= 8 and isinstance(old_entry[7], Mapping):
                old_meta = dict(old_entry[7])
            same_epoch_old = (
                int(old_entry[3]) == int(rec.cursor.epoch)
                and old_meta.get("status") != "epoch_reset_vo_abstained"
            )
            # Never inherit stale prior-epoch world coordinates across an unaligned epoch reset!
            if same_epoch_old:
                old_hinge = old_entry[0]
                old_panel = old_entry[1]
                if len(old_entry) >= 6:
                    old_df = old_entry[5]

        eff_axis = str(hinge_axis) if hinge_axis is not None else old_axis
        eff_state = (
            old_base_state
            if (preserve_baseline_state and baseline_state is None and old_entry is not None)
            else str(baseline_state or old_base_state)
        )
        eff_hinge = (
            (float(hinge_xyz_m[0]), float(hinge_xyz_m[1]), float(hinge_xyz_m[2]))
            if hinge_xyz_m is not None
            else old_hinge
        )
        if eff_hinge is None:
            return {"reanchored": False, "fixture_id": fid, "reason": "missing_hinge_xyz_m"}

        # Resolve panel 3D reference from pixel UV, explicit 3D seed, or existing same-epoch panel point
        eff_panel: tuple[float, float, float] | None = None
        base_plane_ang: float | None = None
        door_front_xy: tuple[float, float] | None = old_df
        if camera_id is not None and panel_pixel_uv is not None and str(camera_id) in rec.views:
            ok_reg = self.register_revolute_fixture(
                fid,
                camera_id=str(camera_id),
                panel_pixel_uv=(int(panel_pixel_uv[0]), int(panel_pixel_uv[1])),
                hinge_xyz_m=eff_hinge,
                hinge_axis=eff_axis,
                baseline_state=eff_state,
                cursor=rec.cursor,
                publish_anchors=publish_anchors,
                expected_cursor=expected_cursor,
                _extra_meta={"status": "active", "reanchored": True, "vo_transformed": False},
                _closed_panel_normal_xyz=closed_panel_normal_xyz,
                _cause="observation",
            )
            if ok_reg:
                head_after = self.evaluator.store.snapshot()
                reg_entry = head_after.revolute_baselines[fid]
                return {
                    "reanchored": True,
                    "fixture_id": fid,
                    "cursor": head_after.cursor.to_dict(),
                    "hinge_xyz_m": list(reg_entry[0]),
                    "panel_point_xyz_m": list(reg_entry[1]),
                    "baseline_state": eff_state,
                    "reason": "reanchored_from_pixel_and_hinge",
                }
            return {"reanchored": False, "fixture_id": fid, "reason": "reanchor_pixel_depth_invalid"}

        if panel_xyz_m is not None:
            eff_panel = (float(panel_xyz_m[0]), float(panel_xyz_m[1]), float(panel_xyz_m[2]))
        elif old_panel is not None:
            eff_panel = old_panel
        else:
            return {"reanchored": False, "fixture_id": fid, "reason": "missing_panel_reference"}

        lever = (
            float(math.hypot(eff_panel[0] - eff_hinge[0], eff_panel[1] - eff_hinge[1]))
            if eff_axis == "z"
            else float(np.linalg.norm(np.asarray(eff_panel) - np.asarray(eff_hinge)))
        )
        if lever < 0.03:
            return {"reanchored": False, "fixture_id": fid, "reason": "reanchor_lever_too_short"}

        closed_norm_3d: tuple[float, float, float] | None = None
        if closed_panel_normal_xyz is not None:
            cn = np.asarray(closed_panel_normal_xyz, dtype=np.float64).reshape(3)
            cn_n = float(np.linalg.norm(cn))
            if cn_n > 1e-6:
                cn = cn / cn_n
                closed_norm_3d = (round(float(cn[0]), 6), round(float(cn[1]), 6), round(float(cn[2]), 6))
                n2 = float(math.hypot(float(cn[0]), float(cn[1])))
                if n2 > 1e-6:
                    door_front_xy = (float(cn[0] / n2), float(cn[1] / n2))
        if eff_axis == "z":
            v0_xy = np.asarray(eff_panel[:2], dtype=np.float64) - np.asarray(eff_hinge[:2], dtype=np.float64)
            ang0_ray = float(math.atan2(v0_xy[1], v0_xy[0]))
            # Refine closed panel tangent plane directly from current epoch depth if visible
            for vw in rec.views.values():
                val = vw.effective_valid_mask()
                if val.any():
                    fit0 = _fit_revolute_panel_tangent_xy(vw.depth_to_world()[val], eff_hinge, ang0_ray, lever, eff_panel[2])
                    if fit0 is not None:
                        base_plane_ang = fit0[0]
                        break
        new_meta = {
            **old_meta,
            "status": "active",
            "reanchored": True,
            "vo_transformed": False,
            "hinge_axis_xyz": (0.0, 0.0, 1.0) if eff_axis == "z" else (1.0, 0.0, 0.0),
            "closed_panel_normal_xyz": closed_norm_3d,
            # Do not snapshot current-epoch voxels as closed baseline static background during seed re-anchoring
            # because the door may already be articulated open in the new epoch!
            "baseline_static_xyz": np.empty((0, 3), dtype=np.float32),
            "baseline_static_voxel_count": 0,
        }
        new_entry = (
            eff_hinge,
            eff_panel,
            eff_axis,
            int(rec.cursor.epoch),
            eff_state,
            door_front_xy,
            base_plane_ang,
            new_meta,
        )
        ra_anchors: dict[str, MeasuredAffordanceAnchor] | None = None
        if publish_anchors:
            ra_anchors = {
                f"{fid}:hinge": MeasuredAffordanceAnchor(
                    anchor_id=f"{fid}:hinge",
                    entity_id=fid,
                    kind="revolute_hinge",
                    world_xyz_m=eff_hinge,
                    cursor=rec.cursor,
                    metadata={"hinge_axis": eff_axis, "baseline_state": eff_state, "reanchored": True},
                )
            }
        base_cur = (
            self.evaluator._coerce_cursor(expected_cursor)
            if expected_cursor is not None
            else self.evaluator.store.snapshot().cursor
        )
        committed_snap = self.evaluator.store.commit_bundle(
            base_cur,
            revolute_baselines={fid: new_entry},
            affordance_anchors=ra_anchors,
            cause="observation",
        )
        return {
            "reanchored": True,
            "fixture_id": fid,
            "cursor": committed_snap.cursor.to_dict(),
            "hinge_xyz_m": list(eff_hinge),
            "panel_point_xyz_m": list(eff_panel),
            "baseline_state": eff_state,
            "reason": "reanchored_from_3d_seed",
        }

    def assess_revolute_articulation(
        self,
        fixture_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        closed_threshold_rad: float = 0.14,
        open_threshold_rad: float = 0.45,
        max_opening_angle_rad: float = 2.4,
        camera_ids: Sequence[str] | None = None,
        publish_anchors: bool = True,
        reanchor_hinge_xyz_m: Sequence[float] | None = None,
        reanchor_panel_xyz_m: Sequence[float] | None = None,
        reanchor_panel_pixel_uv: Sequence[int] | None = None,
        reanchor_camera_id: str | None = None,
        reanchor_closed_panel_normal_xyz: Sequence[float] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
    ) -> RevoluteArticulationVerdict:
        """Measure 3D swing angle of a registered revolute door/lid around its hinge axis."""
        rec = self.evaluator._resolve_record(cursor)
        rev_entry = rec.snapshot.revolute_baselines.get(fixture_id) if rec is not None else None
        if rec is None or rev_entry is None:
            cur = rec.cursor if rec is not None else self.evaluator.store.snapshot().cursor
            return RevoluteArticulationVerdict(
                decision="unavailable",
                fixture_id=fixture_id,
                opening_angle_rad=None,
                hinge_xyz_m=None,
                panel_point_xyz_m=None,
                swing_approach_xyz_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="revolute_fixture_not_registered",
                missing_evidence=(f"revolute_baseline:{fixture_id}",),
            )

        base_plane_ang: float | None = None
        rev_meta: dict[str, Any] = {}
        if len(rev_entry) >= 8 and isinstance(rev_entry[7], Mapping):
            hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state, door_front_xy, base_plane_ang, raw_rm = rev_entry[:8]
            rev_meta = dict(raw_rm)
        elif len(rev_entry) >= 7:
            hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state, door_front_xy, base_plane_ang = rev_entry[:7]
        elif len(rev_entry) == 6:
            hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state, door_front_xy = rev_entry
        else:
            hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state = rev_entry
            door_front_xy = None

        # Inline fast re-anchoring if caller passed seed/pixel hints after an unaligned epoch reset
        has_inline_reanchor = any(
            v is not None
            for v in (reanchor_hinge_xyz_m, reanchor_panel_xyz_m, reanchor_panel_pixel_uv, reanchor_closed_panel_normal_xyz)
        )
        if (rev_meta.get("status") == "epoch_reset_vo_abstained" or base_epoch != rec.cursor.epoch) and has_inline_reanchor:
            if publish_anchors:
                ra_res = self.reanchor_revolute_fixture(
                    fixture_id,
                    hinge_xyz_m=reanchor_hinge_xyz_m,
                    camera_id=reanchor_camera_id,
                    panel_pixel_uv=reanchor_panel_pixel_uv,
                    panel_xyz_m=reanchor_panel_xyz_m,
                    closed_panel_normal_xyz=reanchor_closed_panel_normal_xyz,
                    cursor=rec.cursor,
                    publish_anchors=True,
                )
                if ra_res.get("reanchored"):
                    rev_entry = self.evaluator.store.snapshot().revolute_baselines[fixture_id]
                    hinge_xyz, base_panel_xyz, hinge_axis, base_epoch, baseline_state, door_front_xy, base_plane_ang, raw_rm = rev_entry[:8]
                    rev_meta = dict(raw_rm)
            elif reanchor_hinge_xyz_m is not None and reanchor_panel_xyz_m is not None:
                # Read-only ephemeral inline re-anchor (zero mutation to baselines or SceneStore!)
                h_ep = np.asarray(reanchor_hinge_xyz_m, dtype=np.float64).reshape(3)
                p_ep = np.asarray(reanchor_panel_xyz_m, dtype=np.float64).reshape(3)
                if np.isfinite(h_ep).all() and np.isfinite(p_ep).all():
                    lev_ep = (
                        float(math.hypot(float(p_ep[0] - h_ep[0]), float(p_ep[1] - h_ep[1])))
                        if hinge_axis == "z"
                        else float(np.linalg.norm(p_ep - h_ep))
                    )
                    if lev_ep >= 0.03:
                        hinge_xyz = (float(h_ep[0]), float(h_ep[1]), float(h_ep[2]))
                        base_panel_xyz = (float(p_ep[0]), float(p_ep[1]), float(p_ep[2]))
                        base_epoch = int(rec.cursor.epoch)
                        door_front_xy = None
                        base_plane_ang = None
                        if reanchor_closed_panel_normal_xyz is not None:
                            cn = np.asarray(reanchor_closed_panel_normal_xyz, dtype=np.float64).reshape(3)
                            cn_n = float(np.linalg.norm(cn))
                            if np.isfinite(cn).all() and cn_n > 1e-6:
                                cn = cn / cn_n
                                n2 = float(math.hypot(float(cn[0]), float(cn[1])))
                                if n2 > 1e-6:
                                    door_front_xy = (float(cn[0] / n2), float(cn[1] / n2))
                        rev_meta = {
                            **rev_meta,
                            "status": "active",
                            "reanchored": True,
                            "vo_transformed": False,
                            "baseline_static_xyz": np.empty((0, 3), dtype=np.float32),
                            "baseline_static_voxel_count": 0,
                        }

        if rev_meta.get("status") == "epoch_reset_vo_abstained":
            return RevoluteArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                opening_angle_rad=None,
                hinge_xyz_m=hinge_xyz,
                panel_point_xyz_m=None,
                swing_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="epoch_reset_vo_abstained",
                missing_evidence=(f"revolute_reanchor:{fixture_id}",),
                metrics={
                    "fixture_status": "epoch_reset_vo_abstained",
                    "prior_epoch": int(base_epoch),
                    "current_epoch": int(rec.cursor.epoch),
                },
            )
        if base_epoch != rec.cursor.epoch:
            return RevoluteArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                opening_angle_rad=None,
                hinge_xyz_m=hinge_xyz,
                panel_point_xyz_m=None,
                swing_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="fixture_baseline_from_prior_epoch",
                missing_evidence=(f"revolute_baseline:{fixture_id}",),
            )

        active_cams = self.evaluator._active_camera_ids_for_record(
            rec,
            camera_ids=camera_ids,
            prefer_current_station=True,
        )
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self.evaluator._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return RevoluteArticulationVerdict(
                decision="unknown",
                fixture_id=fixture_id,
                opening_angle_rad=None,
                hinge_xyz_m=hinge_xyz,
                panel_point_xyz_m=None,
                swing_approach_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_revolute_query",
                missing_evidence=tuple(fresh_missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=fixture_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(base_panel_xyz[0], base_panel_xyz[1], base_panel_xyz[2] + 0.25),
                    reason="Acquire a fresh calibrated observation of the revolute fixture before measuring opening angle.",
                ),
                metrics=fresh_metrics,
            )

        self.evaluator._verify_registered_depths(rec, active_cams)

        # Sample points along the arc swept by base_panel_xyz around hinge_xyz at lever radius r_lever
        h_arr = np.asarray(hinge_xyz, dtype=np.float64)
        b_arr = np.asarray(base_panel_xyz, dtype=np.float64)
        max_ang = max(0.3, float(max_opening_angle_rad))
        angle_estimation_mode = "hinge_arc_median"
        panel_plane_metrics: dict[str, Any] = {}
        baseline_static_subtracted = 0
        robot_capsule_filtered = 0
        radial_continuity_ratio: float | None = None
        candidate_mode_count = 0
        if hinge_axis == "z":
            v0 = b_arr[:2] - h_arr[:2]
            r_lever = float(np.linalg.norm(v0))
            ang0 = float(np.arctan2(v0[1], v0[0]))
            panel_cand_chunks: list[np.ndarray] = []
            r_hi_band = min(max(0.20, 1.8 * r_lever), r_lever + 0.12)
            r_lo_band = max(0.03, 0.25 * r_lever)
            arc_aabb = (
                float(h_arr[0] - r_hi_band),
                float(h_arr[0] + r_hi_band),
                float(h_arr[1] - r_hi_band),
                float(h_arr[1] + r_hi_band),
                float(base_panel_xyz[2] - 0.130),
                float(base_panel_xyz[2] + 0.130),
            )
            f_arr = np.asarray(door_front_xy, dtype=np.float64) if door_front_xy is not None else None
            for cam in active_cams:
                view = rec.views[cam]
                roi = view.project_aabb_to_pixel_roi(arc_aabb, pad_px=4)
                if roi is None:
                    continue
                v0r, v1r, u0r, u1r = roi
                pts, _, _ = view.backproject_roi(v0r, v1r, u0r, u1r)
                if len(pts) == 0:
                    continue
                if robot_link_capsules_world:
                    in_rob = _mask_points_in_capsules_local(pts, robot_link_capsules_world, pad_m=0.022)
                    if np.any(in_rob):
                        robot_capsule_filtered += int(np.sum(in_rob))
                        pts = pts[~in_rob]
                        if len(pts) == 0:
                            continue
                dz = np.abs(pts[:, 2] - base_panel_xyz[2])
                dxy = pts[:, :2] - h_arr[:2]
                rs = np.hypot(dxy[:, 0], dxy[:, 1])
                panel_band = (dz <= 0.120) & (rs >= r_lo_band) & (rs <= r_hi_band)
                if f_arr is not None:
                    panel_band &= (dxy @ f_arr) >= -0.045
                if panel_band.any():
                    panel_cand_chunks.append(pts[panel_band])

            all_panel_cand = np.vstack(panel_cand_chunks) if panel_cand_chunks else np.empty((0, 3), dtype=np.float64)
            if len(all_panel_cand) > 0 and baseline_state == "closed":
                dxy_all = all_panel_cand[:, :2] - h_arr[:2]
                ang_all = np.arctan2(dxy_all[:, 1], dxy_all[:, 0])
                delta_all = np.arctan2(np.sin(ang_all - ang0), np.cos(ang_all - ang0))
                keep_cand = np.ones((len(all_panel_cand),), dtype=bool)
                # Outward-hemisphere guard for non-zero opening angles rejects rear cabinet side walls
                # extending behind the closed door plane even if unseen at baseline!
                if f_arr is not None:
                    behind_nonzero = (np.abs(delta_all) > 0.24) & ((dxy_all @ f_arr) < -0.022)
                    keep_cand &= ~behind_nonzero
                # Subtract static background voxels occupied at baseline outside the closed door blade
                raw_static = rev_meta.get("baseline_static_xyz")
                if raw_static is not None and len(raw_static) > 0:
                    st_arr = np.asarray(raw_static, dtype=np.float64).reshape(-1, 3)
                    nonzero_idx = np.flatnonzero(keep_cand & (np.abs(delta_all) > 0.22))
                    if len(nonzero_idx) > 0:
                        st_tree = cKDTree(st_arr, balanced_tree=False, compact_nodes=False, leafsize=24)
                        st_dists, _ = st_tree.query(all_panel_cand[nonzero_idx], k=1, distance_upper_bound=0.028)
                        hit_static = np.isfinite(st_dists)
                        if np.any(hit_static):
                            baseline_static_subtracted = int(np.sum(hit_static))
                            keep_cand[nonzero_idx[hit_static]] = False
                all_panel_cand = all_panel_cand[keep_cand]

            def _unknown_rev(reason_str: str, extra_m: Mapping[str, Any] | None = None) -> RevoluteArticulationVerdict:
                return RevoluteArticulationVerdict(
                    decision="unknown",
                    fixture_id=fixture_id,
                    opening_angle_rad=None,
                    hinge_xyz_m=hinge_xyz,
                    panel_point_xyz_m=None,
                    swing_approach_xyz_m=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=reason_str,
                    missing_evidence=(f"revolute_panel_depth:{fixture_id}",),
                    reobservation_hint=ReobservationHint(
                        missing_evidence=(f"revolute_panel_depth:{fixture_id}",),
                        target_entity_id=fixture_id,
                        region_id=None,
                        recommended_camera_role="mobile",
                        recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                        recommended_viewpoint_xyz_m=(base_panel_xyz[0], base_panel_xyz[1], base_panel_xyz[2] + 0.25),
                        reason="Re-observe hinged panel arc around hinge axis from a clear viewpoint to measure opening angle.",
                    ),
                    metrics={
                        **fresh_metrics,
                        "baseline_static_subtracted_points": int(baseline_static_subtracted),
                        "robot_capsule_filtered_points": int(robot_capsule_filtered),
                        "candidate_mode_count": int(candidate_mode_count),
                        **(dict(extra_m) if extra_m else {}),
                    },
                )

            if len(all_panel_cand) < 8:
                return _unknown_rev("revolute_panel_occluded_or_missing_depth")

            dxy_p = all_panel_cand[:, :2] - h_arr[:2]
            rs_p = np.hypot(dxy_p[:, 0], dxy_p[:, 1])
            dz_p = np.abs(all_panel_cand[:, 2] - base_panel_xyz[2])
            arc_sel = (dz_p <= 0.035) & (np.abs(rs_p - r_lever) <= 0.028)
            if f_arr is not None:
                arc_sel &= (dxy_p @ f_arr) >= -0.035
            if np.any(arc_sel):
                cur_ang_a = np.arctan2(dxy_p[arc_sel, 1], dxy_p[arc_sel, 0])
                delta_a = np.arctan2(np.sin(cur_ang_a - ang0), np.cos(cur_ang_a - ang0))
                angles_arr = delta_a[np.abs(delta_a) <= max_ang]
            else:
                angles_arr = np.empty((0,), dtype=np.float64)

            # Edge-on slab aggregation fallback (es-017): when a vertical door open at 75-100 deg is
            # viewed nearly edge-on, a thin 6 cm ribbon at r_lever can be sparse while the full
            # hinge-aligned ±12 cm Z-band slab still carries strong vertical + radial blade returns.
            used_z_slab_fallback = False
            if len(angles_arr) < 12:
                slab_sel = (
                    (dz_p <= 0.120)
                    & (rs_p >= max(0.035, 0.35 * r_lever))
                    & (rs_p <= r_lever + 0.035)
                )
                if f_arr is not None:
                    slab_sel &= (dxy_p @ f_arr) >= -0.035
                if np.any(slab_sel):
                    cur_ang_s = np.arctan2(dxy_p[slab_sel, 1], dxy_p[slab_sel, 0])
                    delta_s = np.arctan2(np.sin(cur_ang_s - ang0), np.cos(cur_ang_s - ang0))
                    slab_angles = delta_s[np.abs(delta_s) <= max_ang]
                    if len(slab_angles) > len(angles_arr):
                        angles_arr = slab_angles
                        used_z_slab_fallback = True

            if len(angles_arr) < 8:
                return _unknown_rev("revolute_panel_occluded_or_missing_depth")

            # Discover distinct angular candidate modes and validate radial + vertical slab continuity
            raw_modes = _extract_angular_modes(angles_arr, half_width_rad=0.15, min_count=6, max_modes=4)
            r_lo_chk = max(0.03, 0.25 * r_lever)
            r_hi_chk = max(r_lo_chk + 0.03, r_lever - 0.005)
            n_rad_bins = 5
            bin_edges = np.linspace(r_lo_chk, r_hi_chk, n_rad_bins + 1)

            def _validate_modes(modes_in: Sequence[tuple[float, int]]) -> list[tuple[float, float, int, float]]:
                out_m: list[tuple[float, float, int, float]] = []
                for delta_m, cnt_m in modes_in:
                    th_m = ang0 + delta_m
                    u_m = np.array([math.cos(th_m), math.sin(th_m)], dtype=np.float64)
                    n_m = np.array([-u_m[1], u_m[0]], dtype=np.float64)
                    along_m = dxy_p @ u_m
                    perp_m = np.abs(dxy_p @ n_m)
                    blade_sel = (perp_m <= 0.036) & (along_m >= max(0.025, 0.18 * r_lever)) & (along_m <= r_lever + 0.04)
                    if int(np.sum(blade_sel)) < 8:
                        continue
                    al_b = along_m[blade_sel]
                    perp_b = perp_m[blade_sel]
                    z_b = all_panel_cand[blade_sel, 2]
                    hist_b, _ = np.histogram(al_b, bins=bin_edges)
                    min_bin_pts = 2 if len(al_b) >= 25 else 1
                    bin_cov = float(np.mean(hist_b >= min_bin_pts))
                    span_b = float(np.percentile(al_b, 95) - np.percentile(al_b, 5))
                    span_ratio = span_b / max(0.03, r_hi_chk - r_lo_chk)
                    near_hinge = float(np.min(al_b)) <= max(0.055, 0.65 * r_lever)
                    standard_ok = bin_cov >= 0.60 and span_ratio >= 0.40 and near_hinge
                    # Edge-on vertical slab continuity: a thin door viewed edge-on spans Z cleanly
                    # with tight planar RMSE even when grazing-angle mid-blade bins are partially sparse.
                    z_span_b = float(np.percentile(z_b, 95) - np.percentile(z_b, 5)) if len(z_b) >= 10 else 0.0
                    perp_rmse_b = float(np.sqrt(np.mean(perp_b ** 2)))
                    edge_on_slab_ok = (
                        len(al_b) >= 12
                        and z_span_b >= 0.075
                        and perp_rmse_b <= 0.016
                        and bin_cov >= 0.40
                        and span_ratio >= 0.30
                        and float(np.min(al_b)) <= max(0.065, 0.70 * r_lever)
                    )
                    if standard_ok or edge_on_slab_ok:
                        score_m = float(cnt_m) * (0.5 + 0.5 * bin_cov)
                        out_m.append((score_m, float(delta_m), int(cnt_m), float(bin_cov)))
                return out_m

            valid_modes = _validate_modes(raw_modes)
            # If the narrow ribbon failed (e.g., grazing edge-on view saw only sparse points at r_lever)
            # and we haven't yet aggregated across the full ±12 cm Z-slab, retry mode discovery on the slab.
            if not valid_modes and not used_z_slab_fallback:
                slab_sel = (
                    (dz_p <= 0.120)
                    & (rs_p >= max(0.035, 0.35 * r_lever))
                    & (rs_p <= r_lever + 0.035)
                )
                if f_arr is not None:
                    slab_sel &= (dxy_p @ f_arr) >= -0.035
                if np.any(slab_sel):
                    cur_ang_s = np.arctan2(dxy_p[slab_sel, 1], dxy_p[slab_sel, 0])
                    delta_s = np.arctan2(np.sin(cur_ang_s - ang0), np.cos(cur_ang_s - ang0))
                    slab_angles = delta_s[np.abs(delta_s) <= max_ang]
                    if len(slab_angles) >= 8:
                        raw_modes_s = _extract_angular_modes(slab_angles, half_width_rad=0.15, min_count=6, max_modes=4)
                        valid_modes = _validate_modes(raw_modes_s)
                        if valid_modes:
                            angles_arr = slab_angles
                            raw_modes = raw_modes_s
                            used_z_slab_fallback = True
                            angle_estimation_mode = "hinge_z_slab_median"

            candidate_mode_count = len(valid_modes)
            if not valid_modes:
                return _unknown_rev(
                    "revolute_panel_sparse_or_disconnected",
                    {"raw_mode_count": len(raw_modes), "arc_sample_count": int(len(angles_arr))},
                )

            valid_modes.sort(key=lambda item: item[0], reverse=True)
            # Fail closed on genuinely ambiguous bimodal continuous panels instead of jumping angles across viewpoints
            if len(valid_modes) >= 2:
                top_sc, top_d, top_cnt, top_cov = valid_modes[0]
                sec_sc, sec_d, sec_cnt, sec_cov = valid_modes[1]
                mode_sep = abs(float(math.atan2(math.sin(top_d - sec_d), math.cos(top_d - sec_d))))
                if mode_sep >= 0.45 and sec_cnt >= 0.45 * top_cnt and sec_sc >= 0.45 * top_sc:
                    return _unknown_rev(
                        "revolute_panel_ambiguous_bimodal_clusters",
                        {
                            "candidate_modes_deg": [round(math.degrees(m[1]), 2) for m in valid_modes],
                            "candidate_mode_counts": [m[2] for m in valid_modes],
                            "candidate_mode_continuities": [round(m[3], 3) for m in valid_modes],
                        },
                    )

            delta_ang_arc = valid_modes[0][1]
            radial_continuity_ratio = valid_modes[0][3]
            cur_ang_world = ang0 + delta_ang_arc
            delta_ang = delta_ang_arc
            # Refine with viewpoint-invariant 3D plane-normal SVD fit on post-subtraction door panel points!
            if len(all_panel_cand) >= 24:
                fit_p = _fit_revolute_panel_tangent_xy(
                    all_panel_cand,
                    hinge_xyz,
                    cur_ang_world,
                    r_lever,
                    base_panel_xyz[2],
                )
                if fit_p is not None:
                    cur_ang_plane, norm_xy, span_t, rmse_p = fit_p
                    ang0_ref = base_plane_ang if base_plane_ang is not None else ang0
                    delta_plane = float(math.atan2(math.sin(cur_ang_plane - ang0_ref), math.cos(cur_ang_plane - ang0_ref)))
                    if abs(delta_plane) <= max_ang + 0.15:
                        delta_ang = delta_plane
                        cur_ang_world = cur_ang_plane
                        angle_estimation_mode = "panel_plane_normal_3d"
                        panel_plane_metrics = {
                            "arc_angle_rad": round(delta_ang_arc, 5),
                            "panel_normal_xy": [round(norm_xy[0], 5), round(norm_xy[1], 5)],
                            "panel_span_m": round(span_t, 5),
                            "panel_plane_rmse_m": round(rmse_p, 5),
                        }
            cur_pt = (
                float(hinge_xyz[0] + r_lever * np.cos(cur_ang_world)),
                float(hinge_xyz[1] + r_lever * np.sin(cur_ang_world)),
                float(base_panel_xyz[2]),
            )
            # Tangent approach point 8cm off the panel along the swing tangent (use door_front_xy when closed)
            tx0, ty0 = float(-np.sin(cur_ang_world)), float(np.cos(cur_ang_world))
            if abs(delta_ang) < float(closed_threshold_rad) and door_front_xy is not None:
                tang_sign = 1.0 if (tx0 * float(door_front_xy[0]) + ty0 * float(door_front_xy[1])) >= 0.0 else -1.0
            else:
                tang_sign = 1.0 if delta_ang >= 0.0 else -1.0
            tx, ty = tx0 * tang_sign, ty0 * tang_sign
            approach_pt = (float(cur_pt[0] + 0.08 * tx), float(cur_pt[1] + 0.08 * ty), float(cur_pt[2]))
            arc_sample_count = int(len(angles_arr))
        else:
            # Horizontal hinge (lid lifting in vertical plane containing hinge -> base_panel)
            v0_xy = b_arr[:2] - h_arr[:2]
            xy_norm = float(np.linalg.norm(v0_xy))
            if xy_norm < 1e-6:
                u_xy = np.array([1.0, 0.0], dtype=np.float64)
            else:
                u_xy = v0_xy / xy_norm
            r_lever = float(np.hypot(xy_norm, b_arr[2] - h_arr[2]))
            ang0 = float(np.arctan2(b_arr[2] - h_arr[2], xy_norm))
            t_xy = np.array([-u_xy[1], u_xy[0]], dtype=np.float64)
            angle_chunks_h: list[np.ndarray] = []
            r_box = r_lever + 0.05
            lid_aabb = (
                float(h_arr[0] - r_box),
                float(h_arr[0] + r_box),
                float(h_arr[1] - r_box),
                float(h_arr[1] + r_box),
                float(h_arr[2] - r_box),
                float(h_arr[2] + r_box),
            )
            for cam in active_cams:
                view = rec.views[cam]
                roi = view.project_aabb_to_pixel_roi(lid_aabb, pad_px=4)
                if roi is None:
                    continue
                v0r, v1r, u0r, u1r = roi
                pts, _, _ = view.backproject_roi(v0r, v1r, u0r, u1r)
                if len(pts) == 0:
                    continue
                if robot_link_capsules_world:
                    in_rob_h = _mask_points_in_capsules_local(pts, robot_link_capsules_world, pad_m=0.022)
                    if np.any(in_rob_h):
                        robot_capsule_filtered += int(np.sum(in_rob_h))
                        pts = pts[~in_rob_h]
                        if len(pts) == 0:
                            continue
                dxy = pts[:, :2] - h_arr[:2]
                lat = np.abs(dxy @ t_xy)
                rad_xy = dxy @ u_xy
                dz = pts[:, 2] - h_arr[2]
                rs = np.hypot(rad_xy, dz)
                sel = (lat <= 0.035) & (np.abs(rs - r_lever) <= 0.025)
                if sel.any():
                    cur_ang = np.arctan2(dz[sel], rad_xy[sel])
                    delta = np.arctan2(np.sin(cur_ang - ang0), np.cos(cur_ang - ang0))
                    arc_sel = np.abs(delta) <= max_ang
                    if arc_sel.any():
                        angle_chunks_h.append(delta[arc_sel])
            angles_arr_h = np.concatenate(angle_chunks_h) if angle_chunks_h else np.empty((0,), dtype=np.float64)
            if len(angles_arr_h) < 8:
                return RevoluteArticulationVerdict(
                    decision="unknown",
                    fixture_id=fixture_id,
                    opening_angle_rad=None,
                    hinge_xyz_m=hinge_xyz,
                    panel_point_xyz_m=None,
                    swing_approach_xyz_m=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="revolute_lid_occluded_or_missing_depth",
                    missing_evidence=(f"revolute_panel_depth:{fixture_id}",),
                    reobservation_hint=ReobservationHint(
                        missing_evidence=(f"revolute_panel_depth:{fixture_id}",),
                        target_entity_id=fixture_id,
                        region_id=None,
                        recommended_camera_role="mobile",
                        recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                        recommended_viewpoint_xyz_m=(base_panel_xyz[0], base_panel_xyz[1], base_panel_xyz[2] + 0.25),
                        reason="Re-observe horizontal-hinge lid arc around hinge axis from a clear viewpoint.",
                    ),
                    metrics=fresh_metrics,
                )
            delta_ang = _dominant_angular_cluster_median(angles_arr_h, half_width_rad=0.15)
            cur_ang_world = ang0 + delta_ang
            cur_pt = (
                float(hinge_xyz[0] + r_lever * np.cos(cur_ang_world) * u_xy[0]),
                float(hinge_xyz[1] + r_lever * np.cos(cur_ang_world) * u_xy[1]),
                float(hinge_xyz[2] + r_lever * np.sin(cur_ang_world)),
            )
            approach_pt = (cur_pt[0], cur_pt[1], float(cur_pt[2] + 0.08))
            arc_sample_count = int(len(angles_arr_h))

        mag = abs(delta_ang)
        if baseline_state == "open":
            if mag >= open_threshold_rad:
                state = "closed"
            elif mag >= closed_threshold_rad:
                state = "partially_open"
            else:
                state = "open"
        else:
            if mag < closed_threshold_rad:
                state = "closed"
            elif mag < open_threshold_rad:
                state = "partially_open"
            else:
                state = "open"

        if publish_anchors:
            self.evaluator.register_affordance_anchor(
                f"{fixture_id}:panel_point",
                cur_pt,
                entity_id=str(fixture_id),
                kind="revolute_panel_point",
                cursor=rec.cursor,
                metadata={"opening_angle_rad": round(delta_ang, 5), "state": state},
            )
            self.evaluator.register_affordance_anchor(
                f"{fixture_id}:swing_approach",
                approach_pt,
                entity_id=str(fixture_id),
                kind="revolute_swing_approach",
                cursor=rec.cursor,
                metadata={"opening_angle_rad": round(delta_ang, 5), "state": state},
            )

        return RevoluteArticulationVerdict(
            decision=state,
            fixture_id=fixture_id,
            opening_angle_rad=delta_ang,
            hinge_xyz_m=hinge_xyz,
            panel_point_xyz_m=cur_pt,
            swing_approach_xyz_m=approach_pt,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=f"revolute_opening_angle_measured_{state}",
            metrics={
                **fresh_metrics,
                "opening_angle_rad": delta_ang,
                "angle_estimation_mode": angle_estimation_mode,
                **panel_plane_metrics,
                "arc_sample_count": arc_sample_count,
                "baseline_static_subtracted_points": int(baseline_static_subtracted),
                "robot_capsule_filtered_points": int(robot_capsule_filtered),
                "radial_continuity_ratio": (
                    round(float(radial_continuity_ratio), 4) if radial_continuity_ratio is not None else None
                ),
                "candidate_mode_count": int(candidate_mode_count),
                "active_cameras": list(active_cams),
                "fixture_epoch": int(base_epoch),
                "vo_transformed": bool(rev_meta.get("vo_transformed", False)),
                "reanchored": bool(rev_meta.get("reanchored", False)),
                "hinge_axis_xyz": list(
                    rev_meta.get("hinge_axis_xyz") or ((0.0, 0.0, 1.0) if hinge_axis == "z" else (1.0, 0.0, 0.0))
                ),
                "closed_panel_normal_xyz": (
                    list(rev_meta["closed_panel_normal_xyz"])
                    if rev_meta.get("closed_panel_normal_xyz") is not None
                    else ([round(float(door_front_xy[0]), 6), round(float(door_front_xy[1]), 6), 0.0] if door_front_xy is not None else None)
                ),
            },
        )

