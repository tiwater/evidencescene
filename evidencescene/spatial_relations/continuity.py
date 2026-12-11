"""Entity surface continuity, physical separation, and grasp retention verification mixin."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.geometry import (
    build_world_heightfield,
    estimate_support_plane_z,
)
from evidencescene.spatial_relations.types import (
    ReobservationHint,
    SpatialRelationVerdict,
    SurfaceContinuityVerdict,
)
from evidencescene.spatial_state import SceneCursor


class ContinuityMixin:
    """Mixin for bound-entity surface continuity, separation, and grasp-retention verdicts."""

    def assess_surface_continuity(
        self,
        entity_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
    ) -> SurfaceContinuityVerdict:
        """Verify whether a bound 3D surface entity remains stationary, vacated, or occluded."""
        rec = self._resolve_record(cursor)
        if rec is None:
            cur = self.store.snapshot().cursor
            return SurfaceContinuityVerdict(
                entity_id=entity_id,
                status="unavailable",
                camera_id=None,
                pixel_uv=None,
                world_xyz_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_published_scene_revision",
                missing_evidence=("scene_observation",),
            )
        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return SurfaceContinuityVerdict(
                entity_id=entity_id,
                status="unknown",
                camera_id=None,
                pixel_uv=None,
                world_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_decision_window",
                metrics=fresh_metrics,
                missing_evidence=tuple(fresh_missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=entity_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Acquire fresh calibrated RGB-D frames in the decision clock domain.",
                ),
            )

        status, reason, cam_id, uv, xyz, ent_metrics = self._evaluate_bound_entity(rec, entity_id)
        hint = None
        missing: tuple[str, ...] = ()
        if status in ("occluded", "unknown"):
            bound = rec.snapshot.bound_entities.get(entity_id)
            hint_xyz = (bound.world_xyz_m[0], bound.world_xyz_m[1], bound.world_xyz_m[2] + 0.22) if bound else None
            missing = (f"unoccluded_entity_surface:{entity_id}",)
            hint = ReobservationHint(
                missing_evidence=missing,
                target_entity_id=entity_id,
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=self._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=hint_xyz,
                reason="Reposition camera to obtain an unobstructed view of the bound entity surface.",
            )
        return SurfaceContinuityVerdict(
            entity_id=entity_id,
            status=status,
            camera_id=cam_id,
            pixel_uv=uv,
            world_xyz_m=xyz,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=reason,
            metrics={**fresh_metrics, **ent_metrics},
            missing_evidence=missing,
            reobservation_hint=hint,
        )


    def assess_entity_separation(
        self,
        entity_id: str,
        *,
        reference_id: str,
        reference_pose_xyz_m: tuple[float, float, float] | None = None,
        region_id: str | None = None,
        cursor: SceneCursor | None = None,
        compare_against_cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        supersedes_revision: int | None = None,
    ) -> SpatialRelationVerdict:
        """Assess whether ``entity_id`` is physically separated from 3D ``reference_pose_xyz_m``.

        - ``"yes"``: measured 3D free-space clearance beneath the reference pose via
          ``SpatialSnapshot.free_space_at_points`` and no attached non-robot surface
          within/suspended beneath the reference envelope.
        - ``"no"``: positive 3D surface measured inside/suspended beneath the reference
          envelope (confirming attachment / grasp retention regardless of jaw telemetry).
        - ``"unknown"``: occluded, missing reference pose, stale, or clock-mismatched.
        """
        rec = self._resolve_record(cursor)
        if rec is None:
            cur = self.store.snapshot().cursor
            return SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="unavailable",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_published_scene_revision",
                missing_evidence=("scene_observation",),
                supersedes_revision=supersedes_revision,
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="unknown",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_decision_window",
                metrics=fresh_metrics,
                missing_evidence=tuple(fresh_missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Acquire fresh calibrated RGB-D frames in the decision clock domain.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        self._verify_registered_depths(rec, active_cams)

        ref_xyz = reference_pose_xyz_m if reference_pose_xyz_m is not None else rec.reference_poses_xyz_m.get(reference_id)
        if ref_xyz is None:
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="unknown",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="missing_reference_pose_xyz",
                metrics=fresh_metrics,
                missing_evidence=("reference_pose_xyz_m",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("reference_pose_xyz_m",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="static",
                    recommended_camera_id=self._select_primary_camera(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Supply explicit 3D reference pose (e.g. end-effector TCP) to measure separation.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        ref = np.asarray(ref_xyz, dtype=np.float64).reshape(3)
        if region_id is not None:
            region = rec.snapshot.regions.get(region_id)
        else:
            region = None
            for cand_reg in rec.snapshot.regions.values():
                bx0, bx1, by0, by1 = cand_reg.outer_bounds_xy_m
                if (float(bx0) - 0.065) <= float(ref[0]) <= (float(bx1) + 0.065) and (float(by0) - 0.065) <= float(ref[1]) <= (float(by1) + 0.065):
                    region = cand_reg
                    break
        ref_rec = self._resolve_record(compare_against_cursor) if compare_against_cursor is not None else self._baseline_record

        # 1. Probe 3D free-space clearance directly beneath the reference pose across overview cameras
        #    (falling back to wrist/all cameras if overview cameras are masked by robot exclude_mask).
        probe_world = np.asarray(
            [
                [ref[0] + dx, ref[1] + dy, ref[2] + dz]
                for dz in (-0.025, -0.050)
                for dx in (-0.015, 0.0, 0.015)
                for dy in (-0.015, 0.0, 0.015)
            ],
            dtype=np.float64,
        )
        overview_cams = [c for c, v in rec.views.items() if v.camera_role != "wrist"] or active_cams
        best_free_frac = 0.0
        best_valid_probes = 0
        probe_cams = list(overview_cams)
        for cam in active_cams:
            if cam not in probe_cams:
                probe_cams.append(cam)
        for idx_c, cam in enumerate(probe_cams):
            # Only fall back to wrist cameras for free-space probes when overview cameras lacked coverage
            if idx_c >= len(overview_cams) and best_valid_probes >= len(probe_world) // 2:
                break
            view = rec.views[cam]
            fs = rec.snapshot.free_space_at_points(
                cam,
                view.observation_id,
                view.world_to_optical(probe_world),
                rec.depth_for_query(cam),
                minimum_depth_m=max(0.05, view.min_depth_m),
                maximum_depth_m=view.max_depth_m,
                uncertainty_m=0.015,
            )
            valid_c = sum(1 for s in fs["samples"] if s["depth_margin_m"] is not None)
            free_f = float(np.mean([s["status"] == "observed_free" for s in fs["samples"]]))
            if valid_c > best_valid_probes or (valid_c == best_valid_probes and free_f > best_free_frac):
                best_valid_probes = valid_c
                best_free_frac = free_f

        # 2. Measure elevated/attached non-robot foreground around the reference envelope
        #    (supporting both top-down and side/high-shelf grasps without counting static shelves).
        near_ref_area_cm2 = 0.0
        near_ref_cluster_cm2 = 0.0
        above_rim_suspended_area_cm2 = 0.0
        close_mobile_area_cm2 = 0.0
        has_robot_exclude_mask = any(rec.views[c].exclude_mask is not None for c in overview_cams)
        use_ref_diff = ref_rec is not None and ref_rec.cursor != rec.cursor

        # Lazily build baseline world heightfield around the reference column ONLY if needed
        # (moving overview camera OR region-less wrist camera fallback — skipped on stationary rigs!).
        ref_box = (ref[0] - 0.12, ref[0] + 0.12, ref[1] - 0.12, ref[1] + 0.12)
        base_z_ref: np.ndarray | None = None
        base_obs_ref: np.ndarray | None = None
        base_hf_computed = False

        def _ensure_base_ref_hf() -> tuple[np.ndarray | None, np.ndarray | None]:
            nonlocal base_z_ref, base_obs_ref, base_hf_computed
            if not base_hf_computed:
                base_hf_computed = True
                if use_ref_diff and ref_rec is not None:
                    base_z_ref, base_obs_ref = build_world_heightfield(
                        list(ref_rec.views.values()),
                        bounds_xy_m=ref_box,
                        z_min_m=ref[2] - 0.35,
                        z_max_m=ref[2] + 0.12,
                        pitch_m=0.005,
                    )
            return base_z_ref, base_obs_ref

        for cam in overview_cams:
            view = rec.views[cam]
            # When robot `exclude_mask` is active, robot fingers/wrist are already excluded so
            # side-grasped and vertically lifted object halves above `ref[2]` are purely non-robot matter!
            if view.exclude_mask is not None:
                r_xy_max = 0.065
                z_hi = ref[2] + 0.055
            else:
                r_xy_max = 0.055
                z_hi = ref[2] - 0.010

            # Project tight 3D AABB covering ref envelope (and region column if present) into 2D ROI!
            x0_q, x1_q = float(ref[0] - r_xy_max), float(ref[0] + r_xy_max)
            y0_q, y1_q = float(ref[1] - r_xy_max), float(ref[1] + r_xy_max)
            z0_q, z1_q = float(ref[2] - 0.075), float(z_hi)
            if region is not None:
                bx0, bx1, by0, by1 = region.outer_bounds_xy_m
                x0_q, x1_q = min(x0_q, float(bx0)), max(x1_q, float(bx1))
                y0_q, y1_q = min(y0_q, float(by0)), max(y1_q, float(by1))
                z0_q = min(z0_q, float(region.rim_z_m + 0.025))
            roi_ov = view.project_aabb_to_pixel_roi((x0_q, x1_q, y0_q, y1_q, z0_q, z1_q), pad_px=4)
            if roi_ov is None:
                continue
            v0, v1, u0, u1 = roi_ov
            valid_roi = view.effective_valid_roi(v0, v1, u0, u1)
            if not valid_roi.any():
                continue

            fx_o, fy_o, _, _ = view.intrinsics_tuple
            area_scale_o = 1e4 / (fx_o * fy_o)
            is_static_diff = (
                use_ref_diff
                and ref_rec is not None
                and cam in ref_rec.views
                and ref_rec.views[cam].calibration_id == view.calibration_id
            )
            if is_static_diff and ref_rec is not None:
                ref_v = ref_rec.views[cam]
                ref_val_roi = ref_v.effective_valid_roi(v0, v1, u0, u1)
                ref_not_excl = (~ref_v.exclude_mask[v0:v1, u0:u1]) if ref_v.exclude_mask is not None else True
                ref_d_roi = ref_v.depth_m[v0:v1, u0:u1]
                cur_d_roi = view.depth_m[v0:v1, u0:u1]
                added_roi = valid_roi & (
                    ((~ref_val_roi) & ref_not_excl)
                    | (ref_val_roi & (np.where(ref_val_roi, ref_d_roi - cur_d_roi, 0.0) > 0.012))
                )
                vs_loc, us_loc = np.nonzero(added_roi)
                if len(vs_loc) == 0:
                    continue
                vs_abs, us_abs = vs_loc + v0, us_loc + u0
                pts_a = view.backproject_pixels(vs_abs, us_abs)
            else:
                pts_v, vs_abs, us_abs = view.backproject_roi(v0, v1, u0, u1)
                if len(pts_v) == 0:
                    continue
                bz_ref_g, bo_ref_g = _ensure_base_ref_hf()
                if bz_ref_g is not None and bo_ref_g is not None:
                    ix = np.floor((pts_v[:, 0] - ref_box[0]) / 0.005).astype(int)
                    iy = np.floor((pts_v[:, 1] - ref_box[2]) / 0.005).astype(int)
                    in_g = (ix >= 0) & (ix < bz_ref_g.shape[0]) & (iy >= 0) & (iy < bz_ref_g.shape[1])
                    if not in_g.any():
                        continue
                    bz = bz_ref_g[ix[in_g], iy[in_g]]
                    bo = bo_ref_g[ix[in_g], iy[in_g]]
                    is_new = (~bo) | ((pts_v[in_g, 2] - bz) > 0.015)
                    if not is_new.any():
                        continue
                    sel_idx = np.flatnonzero(in_g)[is_new]
                    pts_a = pts_v[sel_idx]
                    vs_abs = vs_abs[sel_idx]
                    us_abs = us_abs[sel_idx]
                else:
                    pts_a = pts_v

            zs_a = view.depth_m[vs_abs, us_abs].astype(np.float64)
            pa_a = (zs_a * zs_a) * area_scale_o
            in_ref_m = (
                (np.hypot(pts_a[:, 0] - ref[0], pts_a[:, 1] - ref[1]) <= r_xy_max)
                & (pts_a[:, 2] >= ref[2] - 0.075)
                & (pts_a[:, 2] <= z_hi)
            )
            if region is not None:
                in_ref_m &= pts_a[:, 2] > region.rim_z_m + 0.025
                bx0, bx1, by0, by1 = region.outer_bounds_xy_m
                in_col_m = (
                    (pts_a[:, 0] >= bx0)
                    & (pts_a[:, 0] <= bx1)
                    & (pts_a[:, 1] >= by0)
                    & (pts_a[:, 1] <= by1)
                    & (pts_a[:, 2] >= region.rim_z_m + 0.030)
                    & (pts_a[:, 2] <= ref[2] - 0.015)
                )
                if in_col_m.any():
                    above_rim_suspended_area_cm2 = max(above_rim_suspended_area_cm2, float(pa_a[in_col_m].sum()))

            if in_ref_m.any():
                zone_area = float(pa_a[in_ref_m].sum())
                near_ref_area_cm2 = max(near_ref_area_cm2, zone_area)
                if zone_area >= 3.0:
                    ys_z = vs_abs[in_ref_m]
                    xs_z = us_abs[in_ref_m]
                    y0_z, y1_z = int(ys_z.min()), int(ys_z.max()) + 1
                    x0_z, x1_z = int(xs_z.min()), int(xs_z.max()) + 1
                    mask_cc = np.zeros((y1_z - y0_z, x1_z - x0_z), dtype=bool)
                    pa_grid = np.zeros((y1_z - y0_z, x1_z - x0_z), dtype=np.float64)
                    mask_cc[ys_z - y0_z, xs_z - x0_z] = True
                    pa_grid[ys_z - y0_z, xs_z - x0_z] = pa_a[in_ref_m]
                    lbl_z, n_z = ndimage.label(mask_cc)
                    if n_z > 0:
                        best_cc = max(float(pa_grid[lbl_z == k].sum()) for k in range(1, n_z + 1))
                        near_ref_cluster_cm2 = max(near_ref_cluster_cm2, best_cc)

        # 3. Corroborate with any wrist/close-range camera looking near the reference pose!
        ref_ball_aabb = (
            float(ref[0] - 0.105),
            float(ref[0] + 0.105),
            float(ref[1] - 0.105),
            float(ref[1] + 0.105),
            float(ref[2] - 0.105),
            float(ref[2] + 0.105),
        )
        for cam, v_w in rec.views.items():
            if v_w.camera_role != "wrist":
                continue
            roi_w = v_w.project_aabb_to_pixel_roi(ref_ball_aabb, pad_px=4)
            if roi_w is None:
                continue
            v0w, v1w, u0w, u1w = roi_w
            pts_w, vs_w, us_w = v_w.backproject_roi(v0w, v1w, u0w, u1w)
            if len(pts_w) == 0:
                continue
            h_w, w_w = v_w.depth_m.shape
            if v_w.exclude_mask is not None:
                in_roi_c = (np.abs(us_w - w_w / 2.0) < w_w * 0.45) & (vs_w > h_w * 0.08)
            else:
                in_roi_c = (np.abs(us_w - w_w / 2.0) < w_w * 0.30) & (vs_w > h_w * 0.25)
            d_ref_w = np.linalg.norm(pts_w - ref[None, :], axis=1)
            keep_w = in_roi_c & (d_ref_w <= 0.095)
            if region is not None:
                keep_w &= pts_w[:, 2] > region.rim_z_m + 0.030
            elif keep_w.any():
                bz_ref_w, bo_ref_w = _ensure_base_ref_hf()
                if bz_ref_w is not None and bo_ref_w is not None:
                    idx_k = np.flatnonzero(keep_w)
                    pk = pts_w[idx_k]
                    ix_w = np.floor((pk[:, 0] - ref_box[0]) / 0.005).astype(int)
                    iy_w = np.floor((pk[:, 1] - ref_box[2]) / 0.005).astype(int)
                    in_gw = (ix_w >= 0) & (ix_w < bz_ref_w.shape[0]) & (iy_w >= 0) & (iy_w < bz_ref_w.shape[1])
                    ok_k = np.zeros((len(idx_k),), dtype=bool)
                    if np.any(in_gw):
                        bz_w = bz_ref_w[ix_w[in_gw], iy_w[in_gw]]
                        bo_w = bo_ref_w[ix_w[in_gw], iy_w[in_gw]]
                        ok_k[in_gw] = (bo_w & ((pk[in_gw, 2] - bz_w) > 0.015)) | ((~bo_w) & (d_ref_w[idx_k[in_gw]] <= 0.065))
                    keep_w[:] = False
                    if np.any(ok_k):
                        keep_w[idx_k[ok_k]] = True
            if keep_w.any():
                fx_w, fy_w, _, _ = v_w.intrinsics_tuple
                zw = v_w.depth_m[vs_w[keep_w], us_w[keep_w]].astype(np.float64)
                area_w = float(((zw * zw) * (1e4 / (fx_w * fy_w))).sum())
                close_mobile_area_cm2 = max(close_mobile_area_cm2, area_w)

        metrics = {
            **fresh_metrics,
            "reference_pose_xyz_m": tuple(float(v) for v in ref),
            "under_reference_free_fraction": best_free_frac,
            "valid_probe_count": best_valid_probes,
            "near_reference_area_cm2": near_ref_area_cm2,
            "near_reference_largest_cluster_cm2": near_ref_cluster_cm2,
            "above_rim_suspended_area_cm2": above_rim_suspended_area_cm2,
            "close_wrist_object_area_cm2": close_mobile_area_cm2,
        }

        # Positive 3D evidence of a newly-present / elevated non-robot object inside the reference
        # envelope directly confirms attachment/retention even when robot `exclude_mask` partially
        # obscures the under-TCP free-space probes (e.g. side grasps & high-shelf picks).
        near_ref_confirmed = (
            (near_ref_area_cm2 >= 12.0)
            or (has_robot_exclude_mask and near_ref_cluster_cm2 >= 3.5)
        )
        if near_ref_confirmed or close_mobile_area_cm2 >= 5.0 or above_rim_suspended_area_cm2 >= 15.0:
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="no",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="object_surface_measured_within_or_suspended_under_reference_envelope",
                metrics=metrics,
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        if best_valid_probes < len(probe_world) // 2:
            hint_xyz = (float(ref[0] + 0.06), float(ref[1] - 0.06), float(ref[2] + 0.08))
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="unknown",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="reference_clearance_zone_occluded_or_missing_depth",
                metrics=metrics,
                missing_evidence=("reference_clearance_depth",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("reference_clearance_depth",),
                    target_entity_id=entity_id,
                    region_id=region.region_id if region else region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=hint_xyz,
                    reason="Shift viewpoint slightly back/up to observe free-space clearance beneath reference pose.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        near_sep_cap = 3.0 if has_robot_exclude_mask else 9.0
        if (
            best_free_frac >= 0.40
            and near_ref_area_cm2 < near_sep_cap
            and close_mobile_area_cm2 < 3.5
            and above_rim_suspended_area_cm2 < 10.0
        ):
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="yes",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="measured_free_space_clearance_beneath_reference_confirmed",
                metrics=metrics,
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        hint_xyz = (float(ref[0]), float(ref[1]), float(ref[2] + 0.10))
        verdict = SpatialRelationVerdict(
            relation="separated_from_reference",
            decision="unknown",
            entity_id=entity_id,
            related_id=reference_id,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="insufficient_clearance_evidence_beneath_reference",
            metrics=metrics,
            missing_evidence=("unobstructed_under_reference_view",),
            reobservation_hint=ReobservationHint(
                missing_evidence=("unobstructed_under_reference_view",),
                target_entity_id=entity_id,
                region_id=region.region_id if region else region_id,
                recommended_camera_role="wrist",
                recommended_camera_id=self._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=hint_xyz,
                reason="Elevate viewpoint vertically to confirm clean physical separation.",
            ),
            supersedes_revision=supersedes_revision,
        )
        self._history_verdicts.append(verdict)
        return verdict


    def _observed_patch_comotion(self, before, after, entity_id, robot_id, effector_id):
        """Compare independently reidentified RGB-D patch points in measured effector coordinates."""
        import cv2

        if before is None or after is None or before.cursor.epoch != after.cursor.epoch or before.cursor.revision >= after.cursor.revision:
            return "unknown", "ordered_observation_pair_required", {}
        bound = before.snapshot.bound_entities.get(entity_id)
        if bound is None:
            state = before.snapshot.entity_states_3d.get(entity_id)
            seed = state.metrics.get("observed_mask_patch") if state is not None else None
            if (seed and seed["cursor"] == before.cursor.to_dict() and seed["patch_radius"] >= self.patch_radius
                    and not state.metrics.get("label_ambiguity") and state.visibility == "verified"):
                bound = self._build_bound_entity_from_views(
                    entity_id, seed["camera_id"], tuple(seed["pixel_uv"]), before.views, before.supporting,
                )
        result = ("unknown", "bound_rgbd_surface_patch_required", {})
        if bound is not None and bound.has_rgb:
            result = self._match_surface_motion(before, after, entity_id, robot_id, effector_id,
                                                bound.camera_id, np.ascontiguousarray(bound.patch_rgb),
                                                bound.patch_depth_m)
        if (entity_id in before.snapshot.bound_entities or result[0] != "unknown" or result[1] not in {
                "bound_rgbd_surface_patch_required", "surface_patch_has_insufficient_texture",
                "surface_patch_spans_depth_boundary", "surface_patch_missing_or_not_unique",
                "surface_patch_depth_unobservable", "bound_camera_observation_missing",
        }):
            return result

        # A single seed can lie on a depth edge or disappear behind a finger.
        # Recover independently identifiable patches inside an observed instance mask.
        # Use either exposure as the source, always evaluate motion in time order.
        from evidencescene.spatial_relations.patch_correspondence import measured_surface_mask, owned_surface
        evidence = {}
        for record in (before, after):
            state = record.snapshot.entity_states_3d.get(entity_id)
            surface = None
            if (self._runtime is not None and state is not None and state.visibility == "verified"
                    and not state.is_residual and not state.metrics.get("label_ambiguity")):
                surface = owned_surface(self._runtime, record, entity_id)
            for camera_id, view in record.views.items():
                mask = (view.observed_entity_masks or {}).get(entity_id)
                other = (after if record is before else before).views.get(camera_id)
                if not view.has_rgb or other is None or view.observation_id == other.observation_id:
                    continue
                radius = self.patch_radius
                if mask is None:
                    if surface is None:
                        continue
                    # Small visible pieces can outlive a full-frame instance mask.
                    mask = measured_surface_mask(view, surface, self.depth_tolerance_m)
                    radius = max(1, self.patch_radius // 2)
                side = 2 * radius + 1
                kernel = np.ones((side, side), np.uint8)
                valid = (mask & view.effective_valid_mask()).astype(np.uint8)
                interior = cv2.erode(valid, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                depth = view.depth_m
                span = cv2.dilate(depth, kernel) - cv2.erode(depth, kernel)
                interior[~(span <= self.depth_tolerance_m)] = 0
                corners = cv2.goodFeaturesToTrack(cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY),
                                                  16, 0.01, side // 2 + 2, mask=interior)
                if corners is None:
                    continue
                for u, v in np.rint(corners[:, 0]).astype(int):
                    region = np.s_[v-radius:v+radius+1, u-radius:u+radius+1]
                    candidate = self._match_surface_motion(
                        before, after, entity_id, robot_id, effector_id, camera_id,
                        np.ascontiguousarray(view.rgb[region]), depth[region], check_masks=True,
                    )
                    if candidate[0] in ("yes", "no"):
                        evidence[candidate[0]] = candidate
                    if len(evidence) == 2:
                        return "unknown", "conflicting_surface_motion", {}
        if not evidence:
            from evidencescene.spatial_relations.patch_correspondence import observed_feature_comotion
            measured = observed_feature_comotion(self._runtime, before, after, entity_id, robot_id, effector_id,
                                                self.depth_tolerance_m, self.color_tolerance)
            if measured is not None:
                return "yes", "bound_surface_comotion_observed", measured
        return evidence.get("yes", result)

    def _match_surface_motion(self, before, after, entity_id, robot_id, effector_id,
                              camera_id, template, source_depth, *, check_masks=False):
        import cv2

        if template.size == 0 or np.max(np.std(template, axis=(0, 1))) <= self.color_tolerance:
            return "unknown", "surface_patch_has_insufficient_texture", {}
        # A template spanning an object boundary could identify its background instead.
        if not np.isfinite(source_depth).all() or np.ptp(source_depth) > self.depth_tolerance_m:
            return "unknown", "surface_patch_spans_depth_boundary", {}
        points = []
        poses = []
        observations = []
        for record in (before, after):
            view = record.views.get(camera_id)
            if view is None or not view.has_rgb:
                return "unknown", "bound_camera_observation_missing", {}
            state = record.snapshot.entity_states_3d.get(entity_id)
            if state is not None and (state.visibility not in ("verified", "partial") or state.metrics.get("label_ambiguity")):
                return "unknown", "target_occluded_or_ambiguous", {}
            robot = record.snapshot.robot_states.get(robot_id) or {}
            eff = (robot.get("effectors") or {}).get(effector_id) or {}
            pose = eff.get("pose_se3")
            if (pose is None or not view.sensor_clock_id or view.observation_ns is None
                    or eff.get("pose_clock_id") != view.sensor_clock_id or eff.get("pose_timestamp_ns") != view.observation_ns):
                return "unknown", "synchronized_effector_pose_required", {}
            if view.rgb.shape[0] < template.shape[0] or view.rgb.shape[1] < template.shape[1]:
                return "unknown", "surface_patch_outside_image", {}
            scores = cv2.matchTemplate(np.ascontiguousarray(view.rgb), template, cv2.TM_SQDIFF)
            pixel_rms = np.sqrt(np.maximum(scores, 0) / template.size)
            hits = np.argwhere(pixel_rms <= self.color_tolerance)
            if len(hits) != 1:
                return "unknown", "surface_patch_missing_or_not_unique", {}
            y, x = map(int, hits[0])
            h, w = template.shape[:2]
            region = np.s_[y:y + h, x:x + w]
            target_mask = (view.observed_entity_masks or {}).get(entity_id)
            if check_masks and target_mask is not None and not target_mask[region].all():
                return "unknown", "surface_patch_outside_observed_target", {}
            depth = view.depth_m[region]
            if not view.effective_valid_mask()[region].all() or np.ptp(depth) > self.depth_tolerance_m:
                return "unknown", "surface_patch_depth_unobservable", {}
            yy, xx = np.indices((h, w))
            points.append(view.backproject_pixels(yy.ravel() + y, xx.ravel() + x))
            transform = np.asarray(pose, dtype=np.float64).reshape(4, 4)
            rotation = transform[:3, :3]
            if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
                    or not np.isclose(np.linalg.det(rotation), 1., atol=1e-3)
                    or not np.allclose(transform[3], [0., 0., 0., 1.], atol=1e-6)):
                return "unknown", "invalid_effector_transform", {}
            poses.append(transform)
            observations.append((view.sensor_clock_id, view.observation_id, view.observation_ns))
        if (observations[0][0] != observations[1][0] or observations[0][1] == observations[1][1]
                or observations[0][2] >= observations[1][2]):
            return "unknown", "independent_ordered_exposures_required", {}
        relative = (points[0] - poses[0][:3, 3]) @ poses[0][:3, :3]
        expected = relative @ poses[1][:3, :3].T + poses[1][:3, 3]
        expected_motion = float(np.median(np.linalg.norm(expected - points[0], axis=1)))
        residual = float(np.max(np.linalg.norm(expected - points[1], axis=1)))
        metrics = {"expected_surface_motion_m": expected_motion, "max_patch_motion_residual_m": residual,
                   "observation_ids": [o[1] for o in observations], "camera_id": camera_id}
        if expected_motion <= 3 * self.depth_tolerance_m:
            return "unknown", "reference_motion_below_resolution", metrics
        if residual <= self.depth_tolerance_m:
            return "yes", "bound_surface_comotion_observed", metrics
        if residual >= 3 * self.depth_tolerance_m:
            return "no", "bound_surface_diverged_from_reference", metrics
        return "unknown", "relative_surface_motion_indeterminate", metrics

    def assess_grasp_retention(
        self,
        entity_id: str,
        *,
        reference_id: str,
        require_observed_comotion: bool = False,
        robot_id: str = "default",
        effector_id: str | None = None,
        reference_pose_xyz_m: tuple[float, float, float] | None = None,
        region_id: str | None = None,
        cursor: SceneCursor | None = None,
        compare_against_cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
    ) -> SpatialRelationVerdict:
        """Assess whether ``entity_id`` is actively retained inside ``reference_id`` during motion.

        Logical inverse of :meth:`assess_entity_separation` on confirmed states
        (``separated == "no"`` -> ``retained == "yes"``, ``separated == "yes"`` -> ``retained == "no"``,
        while ``"unknown"`` and ``"unavailable"`` stay unchanged).
        """
        if require_observed_comotion:
            after = self._resolve_record(cursor)
            robot = after.snapshot.robot_states.get(robot_id, {}) if after else {}
            pose = (robot.get("effectors", {}).get(effector_id or reference_id, {}) or {}).get("pose_se3")
            reference_pose_xyz_m = tuple(np.asarray(pose)[:3, 3]) if pose is not None else None
        sep = self.assess_entity_separation(
            entity_id,
            reference_id=reference_id,
            reference_pose_xyz_m=reference_pose_xyz_m,
            region_id=region_id,
            cursor=cursor,
            compare_against_cursor=compare_against_cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
        )
        mapped = {"no": "yes", "yes": "no", "unknown": "unknown", "unavailable": "unavailable"}[sep.decision]
        reason = {
            "yes": "object_surface_retained_within_reference_envelope",
            "no": "object_not_present_in_reference_envelope_free_space_measured",
        }.get(mapped, sep.reason)
        metrics = dict(sep.metrics)
        missing = sep.missing_evidence
        hint = sep.reobservation_hint
        if require_observed_comotion:
            before = self._resolve_record(compare_against_cursor) if compare_against_cursor is not None else None
            if sep.freshness_status == "fresh":
                motion, motion_reason, measured = self._observed_patch_comotion(
                    before, after, entity_id, robot_id, effector_id or reference_id,
                )
                metrics.update(measured)
                metrics["observed_comotion"] = motion
                # Both a target-specific observation and an occupied effector envelope are required.
                if motion != "yes" or mapped == "yes":
                    mapped, reason = motion, motion_reason
                if mapped == "unknown":
                    missing = tuple(dict.fromkeys((*missing, reason)))
                    if hint is None:
                        # Prefer a camera with a contemporaneous observation of this instance.
                        eff = (robot.get("effectors") or {}).get(effector_id or reference_id, {})
                        camera = next((view for view in after.views.values()
                                       if entity_id in (view.observed_entity_masks or {})
                                       and view.observation_ns == eff.get("pose_timestamp_ns")
                                       and view.sensor_clock_id == eff.get("pose_clock_id")), None) if after else None
                        hint = ReobservationHint(
                            missing_evidence=missing, target_entity_id=entity_id, region_id=region_id,
                            recommended_camera_id=camera.camera_id if camera else None,
                            recommended_camera_role=camera.camera_role if camera else None,
                            recommended_viewpoint_xyz_m=None, unknown_cause=reason,
                            reason="Capture a textured, visible part of the target and a synchronized effector pose "
                                   "before and during motion. Compare nearby distinct exposures from the same camera.",
                        )
        return SpatialRelationVerdict(
            relation="retained_by_reference",
            decision=mapped,
            entity_id=sep.entity_id,
            related_id=sep.related_id,
            scene_cursor=sep.scene_cursor,
            supporting_observations=sep.supporting_observations,
            decision_ns=sep.decision_ns,
            decision_clock_id=sep.decision_clock_id,
            freshness_status=sep.freshness_status,
            reason=reason,
            metrics=metrics,
            missing_evidence=missing,
            reobservation_hint=hint,
        )

