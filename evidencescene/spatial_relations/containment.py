"""World-frame region change analysis, containment assessment, and free-space search mixin."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.geometry import (
    _points_in_polygon_and_edge_dist,
    build_world_heightfield,
    compute_lab_signature,
    estimate_support_plane_z,
    infer_workspace_bounds_xy,
    lab_appearance_similarity,
    reconstruct_region_from_rgbd,
)
from evidencescene.spatial_relations.types import (
    RegionClearanceVerdict,
    ReobservationHint,
    SpatialRelationVerdict,
    SurfaceCluster3D,
    WorkspaceRegion3D,
    _PublishedRevisionRecord,
)
from evidencescene.spatial_state import SceneCursor


class ContainmentMixin:
    """Mixin for 3D region containment, support-surface placement, and free-space queries."""

    def _compute_world_region_changes(
        self,
        prev_rec: _PublishedRevisionRecord,
        cur_rec: _PublishedRevisionRecord,
        region: WorkspaceRegion3D,
    ) -> tuple[float, float, list[SurfaceCluster3D], float]:
        """Compute world-frame 3D interior gain, above-rim gain, vacated clusters, and outside-new area.

        Uses exact stationary registered depth-diff when a shared static camera exists, AND
        fuses world-frame 2.5D heightfield differencing so moving cameras and wrinkled
        empty-container liners are handled accurately without false positives.
        """
        bx0, bx1, by0, by1 = region.outer_bounds_xy_m
        support_z = region.support_plane_z_m
        rim_z = region.rim_z_m
        ws_xy = self._workspace_bounds_xy_m or infer_workspace_bounds_xy(cur_rec.views)
        wx0, wx1, wy0, wy1 = ws_xy

        # Estimate upper exclusion ceiling (above robot/wrist camera if a mobile camera is overhead)
        overhead_cam_z = max(
            [v.camera_position_m[2] for v in cur_rec.views.values() if v.camera_role == "wrist"],
            default=rim_z + 0.30,
        )
        depth_h = max(0.03, rim_z - support_z)
        rim_margin = 0.015 if depth_h >= 0.10 else 0.045
        max_obj_z = (rim_z + rim_margin) if region.mode == "concave_container" else (rim_z + 0.20)
        min_obj_z = (support_z + 0.010) if region.mode == "concave_container" else (rim_z + 0.008)

        # World-frame 5mm heightfield comparison!
        # CRITICAL: Compare per-camera matched heightfields (only cameras that observed the
        # region in BOTH prev_rec and cur_rec) to avoid cross-camera parallax false positives
        # (e.g. oblique static view at r0 vs overhead wrist view at r1 over an empty cloth liner!).
        pitch = 0.005
        cell_area_cm2 = (pitch * 100.0) ** 2  # 0.25 cm^2 per cell
        inner_box = (bx0 + 0.015, bx1 - 0.015, by0 + 0.015, by1 - 0.015)
        wf_in_area_cm2 = 0.0
        wf_above_area_cm2 = 0.0

        shared_cams = [cam for cam in cur_rec.views if cam in prev_rec.views]
        matched_any = False
        for cam in shared_cams:
            pz_c, po_c = build_world_heightfield(
                [prev_rec.views[cam]],
                bounds_xy_m=inner_box,
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.16,
                pitch_m=pitch,
            )
            cz_c, co_c = build_world_heightfield(
                [cur_rec.views[cam]],
                bounds_xy_m=inner_box,
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.16,
                pitch_m=pitch,
            )
            both_c = po_c & co_c
            if int(both_c.sum()) < 40:
                continue
            matched_any = True
            dz_c = np.zeros_like(cz_c)
            dz_c[both_c] = cz_c[both_c] - pz_c[both_c]
            in_m = both_c & (dz_c > 0.014) & (cz_c > min_obj_z) & (cz_c <= max_obj_z)
            ab_m = both_c & (dz_c > 0.014) & (cz_c > max_obj_z) & (cz_c < overhead_cam_z - 0.060)
            wf_in_area_cm2 = max(wf_in_area_cm2, float(in_m.sum() * cell_area_cm2))
            wf_above_area_cm2 = max(wf_above_area_cm2, float(ab_m.sum() * cell_area_cm2))

        if not matched_any:
            prev_z, prev_obs = build_world_heightfield(
                list(prev_rec.views.values()),
                bounds_xy_m=inner_box,
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.16,
                pitch_m=pitch,
            )
            cur_z, cur_obs = build_world_heightfield(
                list(cur_rec.views.values()),
                bounds_xy_m=inner_box,
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.16,
                pitch_m=pitch,
            )
            both_obs = prev_obs & cur_obs
            delta_z = np.zeros_like(cur_z)
            delta_z[both_obs] = cur_z[both_obs] - prev_z[both_obs]
            wf_in_mask = both_obs & (delta_z > 0.014) & (cur_z > min_obj_z) & (cur_z <= max_obj_z)
            wf_above_mask = (
                both_obs
                & (delta_z > 0.014)
                & (cur_z > max_obj_z)
                & (cur_z < overhead_cam_z - 0.060)
            )
            wf_in_area_cm2 = float(wf_in_mask.sum() * cell_area_cm2)
            wf_above_area_cm2 = float(wf_above_mask.sum() * cell_area_cm2)

        # World-frame vacated and outside-new clusters (fallback when no shared stationary camera exists)
        vacated_clusters: list[SurfaceCluster3D] = []
        outside_new_area_cm2 = 0.0

        shared_static = [
            cam
            for cam in cur_rec.views
            if cam in prev_rec.views
            and cur_rec.views[cam].calibration_id == prev_rec.views[cam].calibration_id
            and cur_rec.views[cam].camera_role != "wrist"
        ]
        if shared_static:
            cam = shared_static[0]
            v_prev = prev_rec.views[cam]
            v_cur = cur_rec.views[cam]
            # Fast sparse depth-diff prefilter: backproject ONLY changed pixels instead of 2 full frames!
            ws_aabb = (float(wx0), float(wx1), float(wy0), float(wy1), float(support_z - 0.05), float(support_z + 0.30))
            roi_ws = v_cur.project_aabb_to_pixel_roi(ws_aabb, pad_px=4)
            if roi_ws is not None:
                v0s, v1s, u0s, u1s = roi_ws
                val_both_roi = v_prev.effective_valid_roi(v0s, v1s, u0s, u1s) & v_cur.effective_valid_roi(v0s, v1s, u0s, u1s)
                d_prev_roi = v_prev.depth_m[v0s:v1s, u0s:u1s]
                d_cur_roi = v_cur.depth_m[v0s:v1s, u0s:u1s]
                d_diff_roi = d_cur_roi - d_prev_roi
                fx_s, fy_s, _, _ = v_prev.intrinsics_tuple
                area_scale_s = 1e4 / (fx_s * fy_s)

                # 1) Vanished foreground clusters (depth moved farther by > 10 mm)
                cand_van_roi = val_both_roi & (d_diff_roi > 0.010)
                if cand_van_roi.any():
                    vs_v, us_v = np.nonzero(cand_van_roi)
                    vs_va, us_va = vs_v + v0s, us_v + u0s
                    p_prev_v = v_prev.backproject_pixels(vs_va, us_va)
                    p_cur_v = v_cur.backproject_pixels(vs_va, us_va)
                    out_reg_v = ~(
                        (p_prev_v[:, 0] >= bx0 - 0.025)
                        & (p_prev_v[:, 0] <= bx1 + 0.025)
                        & (p_prev_v[:, 1] >= by0 - 0.025)
                        & (p_prev_v[:, 1] <= by1 + 0.025)
                    )
                    ok_v = (
                        (p_prev_v[:, 0] >= wx0)
                        & (p_prev_v[:, 0] <= wx1)
                        & (p_prev_v[:, 1] >= wy0)
                        & (p_prev_v[:, 1] <= wy1)
                        & out_reg_v
                        & (p_prev_v[:, 2] > support_z + 0.010)
                        & (p_prev_v[:, 2] < support_z + 0.25)
                        & (p_cur_v[:, 2] < support_z + 0.010)
                    )
                    if int(np.sum(ok_v)) >= 16:
                        vs_ok = vs_v[ok_v]
                        us_ok = us_v[ok_v]
                        pts_ok = p_prev_v[ok_v]
                        vy0, vy1 = int(vs_ok.min()), int(vs_ok.max()) + 1
                        ux0, ux1 = int(us_ok.min()), int(us_ok.max()) + 1
                        van_crop = np.zeros((vy1 - vy0, ux1 - ux0), dtype=bool)
                        idx_map = np.full((vy1 - vy0, ux1 - ux0), -1, dtype=np.int32)
                        van_crop[vs_ok - vy0, us_ok - ux0] = True
                        idx_map[vs_ok - vy0, us_ok - ux0] = np.arange(len(vs_ok), dtype=np.int32)
                        lbl_v, n_v = ndimage.label(van_crop)
                        for k in range(1, n_v + 1):
                            cy_l, cx_l = np.nonzero(lbl_v == k)
                            if len(cy_l) < 16:
                                continue
                            sel_i = idx_map[cy_l, cx_l]
                            vs_k = vs_ok[sel_i] + v0s
                            us_k = us_ok[sel_i] + u0s
                            zk = v_prev.depth_m[vs_k, us_k].astype(np.float64)
                            area_c = float(((zk * zk) * area_scale_s).sum())
                            if area_c < 1.8:
                                continue
                            pts = pts_ok[sel_i]
                            mean_lab, hist = compute_lab_signature(v_prev.rgb[vs_k, us_k])
                            vacated_clusters.append(
                                SurfaceCluster3D(
                                    cluster_id=f"vacated_{len(vacated_clusters)}",
                                    world_centroid_m=(float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].mean())),
                                    world_bounds_m=(
                                        float(pts[:, 0].min()),
                                        float(pts[:, 0].max()),
                                        float(pts[:, 1].min()),
                                        float(pts[:, 1].max()),
                                        float(pts[:, 2].min()),
                                        float(pts[:, 2].max()),
                                    ),
                                    pixel_bbox=(int(us_k.min()), int(vs_k.min()), int(us_k.max()), int(vs_k.max())),
                                    area_cm2=area_c,
                                    point_count=int(len(vs_k)),
                                    mean_lab=mean_lab,
                                    lab_hist=hist,
                                    source_camera=cam,
                                    source_observation_id=v_prev.observation_id,
                                )
                            )

                # 2) Outside-new foreground clusters (depth moved closer by > 12 mm)
                cand_new_roi = val_both_roi & (d_diff_roi < -0.012)
                if cand_new_roi.any():
                    vs_n, us_n = np.nonzero(cand_new_roi)
                    vs_na, us_na = vs_n + v0s, us_n + u0s
                    p_cur_n = v_cur.backproject_pixels(vs_na, us_na)
                    out_reg_n = ~(
                        (p_cur_n[:, 0] >= bx0 - 0.025)
                        & (p_cur_n[:, 0] <= bx1 + 0.025)
                        & (p_cur_n[:, 1] >= by0 - 0.025)
                        & (p_cur_n[:, 1] <= by1 + 0.025)
                    )
                    ok_n = (
                        (p_cur_n[:, 0] >= wx0)
                        & (p_cur_n[:, 0] <= wx1)
                        & (p_cur_n[:, 1] >= wy0)
                        & (p_cur_n[:, 1] <= wy1)
                        & out_reg_n
                        & (p_cur_n[:, 2] > support_z + 0.012)
                        & (p_cur_n[:, 2] < min(support_z + 0.20, overhead_cam_z - 0.14))
                    )
                    if int(np.sum(ok_n)) >= 20:
                        vs_no = vs_n[ok_n]
                        us_no = us_n[ok_n]
                        ny0, ny1 = int(vs_no.min()), int(vs_no.max()) + 1
                        nx0, nx1 = int(us_no.min()), int(us_no.max()) + 1
                        new_crop = np.zeros((ny1 - ny0, nx1 - nx0), dtype=bool)
                        new_crop[vs_no - ny0, us_no - nx0] = True
                        lbl_o, n_o = ndimage.label(new_crop)
                        for k in range(1, n_o + 1):
                            cy_l, cx_l = np.nonzero(lbl_o == k)
                            if len(cy_l) >= 20:
                                zk = v_cur.depth_m[cy_l + ny0 + v0s, cx_l + nx0 + u0s].astype(np.float64)
                                outside_new_area_cm2 += float(((zk * zk) * area_scale_s).sum())
        else:
            # Moving-camera world-frame heightfield diff outside region!
            ws_prev_z, ws_prev_obs = build_world_heightfield(
                list(prev_rec.views.values()),
                bounds_xy_m=ws_xy,
                z_min_m=support_z - 0.04,
                z_max_m=support_z + 0.26,
                pitch_m=0.008,
            )
            ws_cur_z, ws_cur_obs = build_world_heightfield(
                list(cur_rec.views.values()),
                bounds_xy_m=ws_xy,
                z_min_m=support_z - 0.04,
                z_max_m=support_z + 0.26,
                pitch_m=0.008,
            )
            nx, ny = ws_prev_z.shape
            gx = wx0 + (np.arange(nx) + 0.5) * 0.008
            gy = wy0 + (np.arange(ny) + 0.5) * 0.008
            xx, yy = np.meshgrid(gx, gy, indexing="ij")
            out_reg = ~(
                (xx >= bx0 - 0.025)
                & (xx <= bx1 + 0.025)
                & (yy >= by0 - 0.025)
                & (yy <= by1 + 0.025)
            )
            ws_both = ws_prev_obs & ws_cur_obs & out_reg
            ws_delta = np.zeros_like(ws_cur_z)
            ws_delta[ws_both] = ws_cur_z[ws_both] - ws_prev_z[ws_both]
            vac_grid = ws_both & (ws_prev_z > support_z + 0.012) & (ws_cur_z < support_z + 0.010) & (-ws_delta > 0.012)
            lbl_v, n_v = ndimage.label(vac_grid)
            wf_cell_cm2 = (0.008 * 100.0) ** 2
            prim_prev = self._select_primary_camera(prev_rec)
            for k in range(1, n_v + 1):
                ixs, iys = np.where(lbl_v == k)
                area_c = float(len(ixs) * wf_cell_cm2)
                if area_c < 2.5:
                    continue
                xs_w = wx0 + (ixs + 0.5) * 0.008
                ys_w = wy0 + (iys + 0.5) * 0.008
                zs_w = ws_prev_z[ixs, iys]
                vacated_clusters.append(
                    SurfaceCluster3D(
                        cluster_id=f"vacated_wf_{len(vacated_clusters)}",
                        world_centroid_m=(float(xs_w.mean()), float(ys_w.mean()), float(zs_w.mean())),
                        world_bounds_m=(
                            float(xs_w.min()),
                            float(xs_w.max()),
                            float(ys_w.min()),
                            float(ys_w.max()),
                            float(zs_w.min()),
                            float(zs_w.max()),
                        ),
                        pixel_bbox=None,
                        area_cm2=area_c,
                        point_count=int(len(ixs)),
                        mean_lab=(0.0, 128.0, 128.0),
                        lab_hist=tuple([0.0] * 24),
                        source_camera=prim_prev,
                        source_observation_id=prev_rec.views[prim_prev].observation_id,
                    )
                )
            new_out_grid = ws_both & (ws_delta > 0.015) & (ws_cur_z > support_z + 0.012) & (ws_cur_z < support_z + 0.20)
            outside_new_area_cm2 = float(new_out_grid.sum() * wf_cell_cm2)

        return wf_in_area_cm2, wf_above_area_cm2, vacated_clusters, outside_new_area_cm2


    def assess_region_containment(
        self,
        entity_id: str,
        *,
        region_id: str,
        cursor: SceneCursor | None = None,
        compare_against_cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        identity_matcher: Callable[[SurfaceCluster3D, CalibratedCameraObservation, str], tuple[str, str]] | None = None,
        require_post_baseline: bool = True,
        supersedes_revision: int | None = None,
    ) -> SpatialRelationVerdict:
        """Assess whether ``entity_id`` is inside a concave container or resting on a support surface.

        Supports incremental revision comparisons via ``compare_against_cursor`` (for multi-object
        sequential placement), stationary + moving cameras via world-frame heightfield differencing,
        and fail-closed abstention with read-only ``ReobservationHint`` whenever occluded or stale.
        """
        rec = self._resolve_record(cursor)
        ref_rec = self._resolve_record(compare_against_cursor) if compare_against_cursor is not None else self._baseline_record
        region = rec.snapshot.regions.get(region_id) if rec is not None else self._regions.get(region_id)
        relation_name = (
            "on_support_surface"
            if (region is not None and region.mode == "support_surface")
            else "inside_region"
        )

        if rec is None or ref_rec is None:
            cur = self.store.snapshot().cursor
            return SpatialRelationVerdict(
                relation=relation_name,
                decision="unavailable",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="scene_not_initialized",
                missing_evidence=("baseline_scene_observation",),
                supersedes_revision=supersedes_revision,
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)

        if require_post_baseline and rec.cursor.revision <= ref_rec.cursor.revision:
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="post_baseline_observation_unavailable",
                missing_evidence=("post_baseline_rgbd",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("post_baseline_rgbd",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        (region.center_xy_m[0], region.center_xy_m[1], region.rim_z_m + 0.22) if region else None
                    ),
                    reason="Acquire post-action calibrated RGB-D before evaluating region occupancy.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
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
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Acquire fresh calibrated RGB-D observations in the decision clock domain.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        self._verify_registered_depths(rec, active_cams)

        if region is None:
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="region_geometry_not_reconstructed",
                metrics=fresh_metrics,
                missing_evidence=("region_3d_geometry",),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        bx0, bx1, by0, by1 = region.outer_bounds_xy_m
        in_x0, in_x1, in_y0, in_y1 = region.interior_bounds_xy_m
        cx_b, cy_b = region.center_xy_m
        rim_z = region.rim_z_m
        support_z = region.support_plane_z_m
        inspect_xyz = (float(cx_b), float(cy_b), float(rim_z + 0.22))

        overhead_cam_z = max(
            [v.camera_position_m[2] for v in rec.views.values() if v.camera_role == "wrist"],
            default=rim_z + 0.30,
        )
        depth_h = max(0.03, rim_z - support_z)
        rim_margin = 0.015 if depth_h >= 0.10 else 0.045
        max_obj_z = (rim_z + rim_margin) if region.mode == "concave_container" else (rim_z + 0.20)
        min_obj_z = (support_z + 0.010) if region.mode == "concave_container" else (rim_z + 0.008)

        # Compute total valid observed 3D area over the region across ALL current cameras so
        # completely occluded / zero-depth frames NEVER falsely trigger "empty interior -> no"!
        cur_region_z, cur_region_obs = build_world_heightfield(
            list(rec.views.values()),
            bounds_xy_m=region.outer_bounds_xy_m,
            z_min_m=support_z - 0.05,
            z_max_m=max_obj_z + 0.25,
            pitch_m=0.005,
        )
        region_observed_area_cm2 = float(cur_region_obs.sum() * 0.25)

        if region_observed_area_cm2 < 20.0:
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="region_depth_occluded_or_missing",
                metrics={**fresh_metrics, "region_observed_area_cm2": region_observed_area_cm2},
                missing_evidence=("region_valid_depth",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("region_valid_depth",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=inspect_xyz,
                    reason="Reposition camera to obtain valid depth over the target region.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Check perimeter rim persistence for concave containers: if the container itself was
        # bumped/displaced out of its baseline footprint, never falsely report containment!
        rim_persistence_frac: float | None = None
        if region.mode == "concave_container" and region_id in rec.snapshot.region_baseline_heightfields:
            bz_reg, bo_reg = rec.snapshot.region_baseline_heightfields[region_id]
            if bz_reg.shape == cur_region_z.shape:
                nx_r, ny_r = bz_reg.shape
                ix_g, iy_g = np.meshgrid(np.arange(nx_r), np.arange(ny_r), indexing="ij")
                wx_g = bx0 + ix_g * 0.005
                wy_g = by0 + iy_g * 0.005
                span_x = max(0.05, bx1 - bx0)
                span_y = max(0.05, by1 - by0)
                perim_band = (np.abs(wx_g - cx_b) > span_x * 0.34) | (np.abs(wy_g - cy_b) > span_y * 0.34)
                rim_thresh = support_z + 0.55 * depth_h
                base_rim = perim_band & bo_reg & (bz_reg >= rim_thresh)
                both_rim = base_rim & cur_region_obs
                if int(both_rim.sum()) >= 30:
                    still_rim = both_rim & (cur_region_z >= rim_thresh - 0.025)
                    rim_persistence_frac = float(still_rim.sum() / both_rim.sum())
                    if rim_persistence_frac < 0.55:
                        verdict = SpatialRelationVerdict(
                            relation=relation_name,
                            decision="unknown",
                            entity_id=entity_id,
                            related_id=region_id,
                            scene_cursor=rec.cursor,
                            supporting_observations=supporting,
                            decision_ns=decision_ns,
                            decision_clock_id=decision_clock_id,
                            freshness_status=fresh_status,
                            reason="region_boundary_shifted_or_displaced_since_baseline",
                            metrics={
                                **fresh_metrics,
                                "region_observed_area_cm2": region_observed_area_cm2,
                                "rim_persistence_fraction": rim_persistence_frac,
                            },
                            missing_evidence=("relocalized_region_geometry",),
                            reobservation_hint=ReobservationHint(
                                missing_evidence=("relocalized_region_geometry",),
                                target_entity_id=entity_id,
                                region_id=region_id,
                                recommended_camera_role="static",
                                recommended_camera_id=self._select_primary_camera(rec),
                                recommended_viewpoint_xyz_m=inspect_xyz,
                                reason="Container walls shifted since baseline; relocalize container before adjudicating containment.",
                            ),
                            supersedes_revision=supersedes_revision,
                        )
                        self._history_verdicts.append(verdict)
                        return verdict

        # 1. Stationary overview camera registered depth-diff (when available)
        shared_static = [
            cam
            for cam in rec.views
            if cam in ref_rec.views
            and rec.views[cam].calibration_id == ref_rec.views[cam].calibration_id
            and rec.views[cam].camera_role != "wrist"
        ]
        static_in_area_cm2 = 0.0
        static_above_area_cm2 = 0.0
        static_in_z50: float | None = None
        static_in_lab: tuple[tuple[float, float, float], tuple[float, ...]] | None = None
        static_prev_view: CalibratedCameraObservation | None = None

        if shared_static:
            cam = shared_static[0]
            v_prev = ref_rec.views[cam]
            v_cur = rec.views[cam]
            static_prev_view = v_prev
            reg_col_aabb = (
                float(bx0 + 0.015),
                float(bx1 - 0.015),
                float(by0 + 0.015),
                float(by1 - 0.015),
                float(min_obj_z - 0.04),
                float(max(max_obj_z, overhead_cam_z) + 0.05),
            )
            roi_st = v_cur.project_aabb_to_pixel_roi(reg_col_aabb, pad_px=4)
            if roi_st is not None:
                v0st, v1st, u0st, u1st = roi_st
                val_p_r = v_prev.effective_valid_roi(v0st, v1st, u0st, u1st)
                val_c_r = v_cur.effective_valid_roi(v0st, v1st, u0st, u1st)
                added_r = val_p_r & val_c_r & ((v_prev.depth_m[v0st:v1st, u0st:u1st] - v_cur.depth_m[v0st:v1st, u0st:u1st]) > 0.012)
                vs_l, us_l = np.nonzero(added_r)
                if len(vs_l) > 0:
                    vs_a, us_a = vs_l + v0st, us_l + u0st
                    pts_st = v_cur.backproject_pixels(vs_a, us_a)
                    fx_c, fy_c, _, _ = v_cur.intrinsics_tuple
                    zc_a = v_cur.depth_m[vs_a, us_a].astype(np.float64)
                    pa_st = (zc_a * zc_a) * (1e4 / (fx_c * fy_c))
                    in_col_m = (
                        (pts_st[:, 0] >= bx0 + 0.015)
                        & (pts_st[:, 0] <= bx1 - 0.015)
                        & (pts_st[:, 1] >= by0 + 0.015)
                        & (pts_st[:, 1] <= by1 - 0.015)
                    )
                    new_in_m = in_col_m & (pts_st[:, 2] > min_obj_z) & (pts_st[:, 2] < max_obj_z)
                    new_ab_m = in_col_m & (pts_st[:, 2] >= max_obj_z) & (pts_st[:, 2] < overhead_cam_z - 0.060)
                    if new_in_m.any():
                        static_in_area_cm2 = float(pa_st[new_in_m].sum())
                        static_in_z50 = float(np.median(pts_st[new_in_m, 2]))
                        if int(np.sum(new_in_m)) >= 20:
                            static_in_lab = compute_lab_signature(v_cur.rgb[vs_a[new_in_m], us_a[new_in_m]])
                    if new_ab_m.any():
                        static_above_area_cm2 = float(pa_st[new_ab_m].sum())

        # 2. World-frame heightfield diff (works for BOTH static and moving cameras!)
        wf_in_area_cm2, wf_above_area_cm2, vacated_clusters, outside_new_area_cm2 = self._compute_world_region_changes(
            ref_rec, rec, region
        )

        # Effective below-rim / on-surface interior gain: fuse stationary depth-diff with multi-view
        # world-frame heightfield delta so objects placed behind a near container wall are still verified
        # by an overhead/mobile view!
        eff_in_area_cm2 = max(static_in_area_cm2, wf_in_area_cm2)
        eff_above_area_cm2 = static_above_area_cm2 if shared_static else wf_above_area_cm2

        # 3. Corroborate with overhead / close-up wrist or mobile camera looking into the region
        overhead_sees_region = False
        w_core_area_cm2 = 0.0
        w_elev_area_cm2 = 0.0
        w_delta_area_cm2 = 0.0
        w_high_area_cm2 = 0.0
        w_obj_z_range: tuple[float, float] | None = None
        w_placed_lab: tuple[tuple[float, float, float], tuple[float, ...]] | None = None
        base_hf = rec.snapshot.region_baseline_heightfields.get(region_id)

        mobile_cams = [c for c, v in rec.views.items() if v.camera_role in ("wrist", "mobile")]
        if mobile_cams:
            v_w = rec.views[mobile_cams[0]]
            half_x = max(0.04, 0.5 * (in_x1 - in_x0))
            half_y = max(0.04, 0.5 * (in_y1 - in_y0))
            mob_aabb = (
                float(cx_b - half_x),
                float(cx_b + half_x),
                float(cy_b - half_y),
                float(cy_b + half_y),
                float(support_z - 0.05),
                float(max(max_obj_z + 0.25, overhead_cam_z)),
            )
            roi_m = v_w.project_aabb_to_pixel_roi(mob_aabb, pad_px=4)
            if roi_m is not None:
                v0m, v1m, u0m, u1m = roi_m
                pts_m, vs_m, us_m = v_w.backproject_roi(v0m, v1m, u0m, u1m)
                if len(pts_m) > 0:
                    fx_m, fy_m, _, _ = v_w.intrinsics_tuple
                    zm = v_w.depth_m[vs_m, us_m].astype(np.float64)
                    pa_m = (zm * zm) * (1e4 / (fx_m * fy_m))
                    w_core_m = (np.abs(pts_m[:, 0] - cx_b) <= half_x) & (np.abs(pts_m[:, 1] - cy_b) <= half_y)
                    if w_core_m.any():
                        w_core_area_cm2 = float(pa_m[w_core_m].sum())
                        overhead_sees_region = w_core_area_cm2 >= (40.0 if depth_h >= 0.10 else 20.0)
                    if overhead_sees_region:
                        elev_lo = (support_z + (0.030 if depth_h >= 0.10 else 0.015)) if region.mode == "concave_container" else (rim_z + 0.008)
                        elev_hi = (rim_z + (0.030 if depth_h >= 0.10 else 0.065)) if region.mode == "concave_container" else (rim_z + 0.22)
                        w_elev_m = w_core_m & (pts_m[:, 2] > elev_lo) & (pts_m[:, 2] < elev_hi)
                        w_high_m = w_core_m & (pts_m[:, 2] >= elev_hi) & (pts_m[:, 2] < overhead_cam_z - 0.050)
                        w_elev_area_cm2 = float(pa_m[w_elev_m].sum()) if w_elev_m.any() else 0.0
                        w_high_area_cm2 = float(pa_m[w_high_m].sum()) if w_high_m.any() else 0.0
                        # Also compute net height gain over the baseline region heightfield (filters out empty wrinkled liners!)
                        if base_hf is not None:
                            if w_elev_m.any():
                                bz_grid, bo_grid = base_hf
                                pe = pts_m[w_elev_m]
                                pa_e = pa_m[w_elev_m]
                                ix = np.floor((pe[:, 0] - bx0) / 0.005).astype(int)
                                iy = np.floor((pe[:, 1] - by0) / 0.005).astype(int)
                                in_g = (ix >= 0) & (ix < bz_grid.shape[0]) & (iy >= 0) & (iy < bz_grid.shape[1])
                                if in_g.any():
                                    bz = bz_grid[ix[in_g], iy[in_g]]
                                    bo = bo_grid[ix[in_g], iy[in_g]]
                                    gained = (~bo) | ((pe[in_g, 2] - bz) > 0.015)
                                    w_delta_area_cm2 = float(pa_e[in_g][gained].sum())
                        else:
                            w_delta_area_cm2 = w_elev_area_cm2
                        if w_elev_area_cm2 >= 8.0 and w_elev_m.any():
                            zs_e = pts_m[w_elev_m, 2]
                            w_obj_z_range = (float(np.percentile(zs_e, 10)), float(np.percentile(zs_e, 90)))
                            w_placed_lab = compute_lab_signature(v_w.rgb[vs_m[w_elev_m], us_m[w_elev_m]])
        else:
            # No separate mobile camera (e.g., single-camera/head-camera robot) -> rely on world-frame observation coverage
            z_cur, obs_cur = build_world_heightfield(
                list(rec.views.values()),
                bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.10,
                pitch_m=0.005,
            )
            w_core_area_cm2 = float(obs_cur.sum() * 0.25)
            overhead_sees_region = w_core_area_cm2 >= 30.0
            w_elev_area_cm2 = wf_in_area_cm2
            w_delta_area_cm2 = wf_in_area_cm2
            w_high_area_cm2 = wf_above_area_cm2
            if static_in_z50 is None and obs_cur.any():
                elev_cells = obs_cur & (z_cur > min_obj_z) & (z_cur <= max_obj_z)
                if elev_cells.any():
                    static_in_z50 = float(np.median(z_cur[elev_cells]))

        # Check bound entity continuity if registered, AND determine whether its verified
        # 3D position (including after `mark_entity_relocated(..., verify=True)` or rebinding!)
        # currently lies INSIDE or OUTSIDE `region`!
        bound_status: str | None = None
        bound_reason: str | None = None
        bound_cur_xyz: tuple[float, float, float] | None = None
        bound_metrics: dict[str, Any] = {}
        if entity_id in rec.snapshot.bound_entities:
            bound_status, bound_reason, _, _, bound_cur_xyz, bound_metrics = self._evaluate_bound_entity(rec, entity_id)

        def _point_inside_region_3d(pt_xyz: tuple[float, float, float] | None) -> bool:
            if pt_xyz is None:
                return False
            px, py, pz = float(pt_xyz[0]), float(pt_xyz[1]), float(pt_xyz[2])
            if not (np.isfinite(px) and np.isfinite(py) and np.isfinite(pz)):
                return False
            if region.mode == "concave_container":
                in_xy = (in_x0 - 0.012 <= px <= in_x1 + 0.012) and (in_y0 - 0.012 <= py <= in_y1 + 0.012)
                in_z = (support_z - 0.012 <= pz <= rim_z + rim_margin)
                return bool(in_xy and in_z)
            in_xy = (bx0 - 0.012 <= px <= bx1 + 0.012) and (by0 - 0.012 <= py <= by1 + 0.012)
            in_z = (rim_z - 0.012 <= pz <= max_obj_z)
            return bool(in_xy and in_z)

        lc_rec = rec.snapshot.entity_lifecycles.get(entity_id)
        effective_bound_xyz: tuple[float, float, float] | None = (
            bound_cur_xyz
            if bound_cur_xyz is not None
            else (rec.snapshot.bound_entities[entity_id].world_xyz_m if entity_id in rec.snapshot.bound_entities else None)
        )
        bound_inside_region = _point_inside_region_3d(effective_bound_xyz)

        appearance_sim: float | None = None
        if len(vacated_clusters) == 1:
            sims: list[float] = []
            if static_in_lab is not None:
                sims.append(lab_appearance_similarity(vacated_clusters[0].mean_lab, vacated_clusters[0].lab_hist, static_in_lab[0], static_in_lab[1]))
            if w_placed_lab is not None:
                sims.append(lab_appearance_similarity(vacated_clusters[0].mean_lab, vacated_clusters[0].lab_hist, w_placed_lab[0], w_placed_lab[1]))
            if sims:
                appearance_sim = float(max(sims))

        metrics: dict[str, Any] = {
            **fresh_metrics,
            "region_mode": region.mode,
            "support_plane_z_m": support_z,
            "rim_z_m": rim_z,
            "static_inside_area_cm2": static_in_area_cm2,
            "static_above_rim_area_cm2": static_above_area_cm2,
            "world_heightfield_inside_delta_cm2": wf_in_area_cm2,
            "world_heightfield_above_delta_cm2": wf_above_area_cm2,
            "inside_z50_m": static_in_z50,
            "overhead_sees_region": overhead_sees_region,
            "overhead_core_area_cm2": w_core_area_cm2,
            "overhead_elevated_area_cm2": w_elev_area_cm2,
            "overhead_delta_above_baseline_cm2": w_delta_area_cm2,
            "overhead_high_above_rim_area_cm2": w_high_area_cm2,
            "overhead_object_z_range_m": w_obj_z_range,
            "vacated_surface_clusters": len(vacated_clusters),
            "outside_new_area_cm2": outside_new_area_cm2,
            "bound_entity_status": bound_status,
            "bound_entity_reason": bound_reason,
            "bound_inside_region": bound_inside_region,
            "bound_world_xyz_m": [round(float(v), 5) for v in effective_bound_xyz] if effective_bound_xyz is not None else None,
            "lifecycle_state": lc_rec.state if lc_rec is not None else None,
            "appearance_similarity": appearance_sim,
            "compare_against_revision": ref_rec.cursor.revision,
        }

        # --- FAIL-CLOSED EVIDENCE-FIRST DECISION LOGIC ---

        # Case 1: Bound (or relocated-verified) entity is confirmed stationary in the CURRENT calibrated frame!
        # Distinguish whether its verified 3D coordinate lies INSIDE vs OUTSIDE `region` (prevents falsely
        # returning `no` after `mark_entity_relocated(..., verify=True)` or rebinding inside the target region!).
        if bound_status == "stationary":
            if bound_inside_region:
                reason_in = (
                    "relocated_verified_entity_confirmed_inside_region"
                    if (lc_rec is not None and lc_rec.state == "relocated_verified")
                    else "bound_entity_confirmed_stationary_inside_region"
                )
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="yes",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=reason_in,
                    metrics={**metrics, **bound_metrics},
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="no",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="requested_entity_confirmed_stationary_outside_region",
                metrics={**metrics, **bound_metrics},
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 1a: Bound/relocated entity inside `region` is currently OCCLUDED / UNOBSERVED ->
        # fail-closed `unknown` + ReobservationHint (NEVER fabricate `yes`, NEVER falsely claim empty `no`!).
        if bound_inside_region and bound_status in ("occluded", "unknown"):
            hint_xyz = (
                (effective_bound_xyz[0], effective_bound_xyz[1], max(effective_bound_xyz[2], rim_z) + 0.22)
                if effective_bound_xyz is not None
                else inspect_xyz
            )
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="bound_entity_inside_region_occluded_or_unobserved",
                metrics={**metrics, **bound_metrics},
                missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=hint_xyz,
                    reason="Bound entity inside target region is occluded; acquire unoccluded viewpoint before adjudicating containment.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 1b: Entity was freshly verified as `relocated_verified` at this exact revision (`age_revisions == 0`)
        # directly inside `region` (even if no prior pixel patch was bound); never fires for unverified/occluded states.
        if (
            entity_id not in rec.snapshot.bound_entities
            and lc_rec is not None
            and lc_rec.state == "relocated_verified"
            and lc_rec.age_revisions == 0
            and lc_rec.fov_status == "in_fov"
            and _point_inside_region_3d(lc_rec.world_xyz_m)
        ):
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="yes",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="relocated_verified_entity_confirmed_inside_region",
                metrics={**metrics, "relocated_world_xyz_m": [round(float(v), 5) for v in lc_rec.world_xyz_m]},
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 2: Region is OBSERVED and has NO new interior height gain AND no object departed support plane -> NO!
        if (
            overhead_sees_region
            and eff_in_area_cm2 < 3.0
            and wf_in_area_cm2 < 6.0
            and len(vacated_clusters) == 0
            and w_delta_area_cm2 < 10.0
        ):
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="no",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="region_interior_unchanged_and_no_surface_object_moved",
                metrics=metrics,
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 3: Suspended ABOVE rim (concave container) with empty/near-empty interior below -> NO!
        # Use exact sub-pixel static_in_area_cm2 when a stationary camera is present (avoids 5mm grid dilation).
        in_area_for_suspended = static_in_area_cm2 if shared_static else wf_in_area_cm2
        if region.mode == "concave_container" and (
            (eff_above_area_cm2 >= 30.0 and in_area_for_suspended < 8.0)
            or (w_high_area_cm2 >= 12.0 and in_area_for_suspended < 8.0)
        ):
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="no",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="object_measured_suspended_above_region_rim_with_empty_interior",
                metrics=metrics,
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 4: Object vacated initial support, region shows NO net 3D height gain above baseline
        # (even if an empty concave container has a wrinkled liner!), AND object appeared outside or interior is observed empty -> NO!
        interior_unchanged = eff_in_area_cm2 < 4.0 and wf_in_area_cm2 < 6.0
        if (len(vacated_clusters) >= 1 or bound_status == "vacated") and interior_unchanged:
            if outside_new_area_cm2 >= 6.0 or (overhead_sees_region and w_delta_area_cm2 < 10.0):
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="no",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="entity_vacated_initial_support_but_region_interior_observed_unchanged_or_dropped_outside",
                    metrics=metrics,
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict

        # Case 5: Confirm strong 3D occupancy inside container (below rim) or on support surface!
        if region.mode == "concave_container":
            z50_max = rim_z + (0.008 if depth_h >= 0.10 else 0.040)
            min_in_area = 8.0 if depth_h >= 0.10 else 6.0
            min_elev_area = 14.0 if depth_h >= 0.10 else 8.0
            interior_3d_confirmed = (
                eff_in_area_cm2 >= min_in_area
                and (static_in_z50 is None or static_in_z50 <= z50_max)
                and overhead_sees_region
                and w_elev_area_cm2 >= min_elev_area
                and w_high_area_cm2 < 10.0
            )
        else:
            # Flat support surface (plate, stove, tabletop zone): positive height gain resting on surface!
            interior_3d_confirmed = (
                max(eff_in_area_cm2, wf_in_area_cm2) >= 6.0
                and overhead_sees_region
                and w_elev_area_cm2 >= 6.0
            )

        if not interior_3d_confirmed:
            missing: list[str] = []
            if not overhead_sees_region:
                missing.append("overhead_region_interior_view")
            if eff_in_area_cm2 < 8.0:
                missing.append("below_rim_3d_surface_evidence")
            if w_high_area_cm2 >= 10.0:
                missing.append("rim_clearance_disambiguation")
            if not missing:
                missing.append("region_boundary_corroboration")
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="insufficient_3d_interior_evidence_requiring_reobservation",
                metrics=metrics,
                missing_evidence=tuple(missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(missing),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=inspect_xyz,
                    reason="Position camera directly above region center to measure 3D surface elevation relative to boundary.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # 3D region occupancy is confirmed! Now verify ENTITY IDENTITY continuity!
        if entity_id in rec.snapshot.bound_entities:
            if bound_status == "vacated":
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="yes",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="bound_entity_vacated_initial_support_and_3d_region_occupancy_confirmed",
                    metrics={**metrics, **bound_metrics},
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict
            b_xyz = rec.snapshot.bound_entities[entity_id].world_xyz_m
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="region_occupied_but_bound_entity_departure_occluded",
                metrics={**metrics, **bound_metrics},
                missing_evidence=("unoccluded_initial_entity_support_view",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("unoccluded_initial_entity_support_view",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(b_xyz[0], b_xyz[1], max(b_xyz[2], rim_z) + 0.20),
                    reason="Inspect initial entity support location to verify it vacated.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Unbound query: require exact 1-object departure + caller-supplied semantic identity matcher!
        if len(vacated_clusters) == 1 and identity_matcher is not None:
            vac = vacated_clusters[0]
            ref_view = static_prev_view if static_prev_view is not None else ref_rec.views[self._select_primary_camera(ref_rec)]
            id_dec, id_reason = identity_matcher(vac, ref_view, entity_id)
            metrics["initial_view_identity_decision"] = id_dec
            metrics["initial_view_identity_reason"] = id_reason
            if id_dec == "yes":
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="yes",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=f"3d_region_occupancy_and_initial_vacated_identity_confirmed: {id_reason}",
                    metrics=metrics,
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict
            if id_dec == "no":
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="no",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=f"wrong_entity_moved_into_region: {id_reason}",
                    metrics=metrics,
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict
            if id_dec == "unavailable":
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="unavailable",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=f"identity_matcher_unavailable: {id_reason}",
                    metrics=metrics,
                    missing_evidence=("entity_identity_verification",),
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict

        verdict = SpatialRelationVerdict(
            relation=relation_name,
            decision="unknown",
            entity_id=entity_id,
            related_id=region_id,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="region_occupied_but_entity_identity_unverified",
            metrics=metrics,
            missing_evidence=("entity_identity_binding",),
            reobservation_hint=ReobservationHint(
                missing_evidence=("entity_identity_binding",),
                target_entity_id=entity_id,
                region_id=region_id,
                recommended_camera_role="wrist",
                recommended_camera_id=self._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=(float(cx_b - 0.08), float(cy_b), float(rim_z + 0.16)),
                reason="Inspect placed entity from an angled side view or bind entity identity at baseline.",
            ),
            supersedes_revision=supersedes_revision,
        )
        self._history_verdicts.append(verdict)
        return verdict


    def find_free_space_in_region(
        self,
        region_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        min_clearance_m: float = 0.025,
        require_post_baseline: bool = True,
        packing_slots: int = 1,
        region_override: WorkspaceRegion3D | None = None,
    ) -> RegionClearanceVerdict:
        """Find a freshly certified free-space interior point inside ``region_id``.

        Purely geometric: fuses current calibrated RGB-D occupancy inside the region and
        certifies candidate points using ``SpatialSnapshot.free_space_at_points``. Never
        guesses when occluded, stale, or without a fresh post-baseline observation.
        """
        rec = self._resolve_record(cursor)
        region = region_override if region_override is not None else (rec.snapshot.regions.get(region_id) if rec is not None else None)
        if rec is None or region is None:
            cur = self.store.snapshot().cursor
            return RegionClearanceVerdict(
                ok=False,
                decision="unavailable",
                region_id=region_id,
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="scene_or_region_not_initialized",
                missing_evidence=("scene_and_region_geometry",),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return RegionClearanceVerdict(
                ok=False,
                decision="unknown",
                region_id=region_id,
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_clearance_query",
                missing_evidence=tuple(fresh_missing),
                metrics=fresh_metrics,
            )

        if require_post_baseline and self._baseline_record is not None and rec.cursor.revision <= self._baseline_record.cursor.revision:
            return RegionClearanceVerdict(
                ok=False,
                decision="unknown",
                region_id=region_id,
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="stale",
                reason="no_new_observation_since_baseline",
                missing_evidence=("fresh_calibrated_rgbd",),
                metrics=fresh_metrics,
            )

        self._verify_registered_depths(rec, active_cams)

        in_x0, in_x1, in_y0, in_y1 = region.interior_bounds_xy_m
        cx_b, cy_b = region.center_xy_m
        rim_z = region.rim_z_m
        support_z = region.support_plane_z_m

        # Order cameras: close/wrist cameras first (when looking into region), then overview cameras
        obs_cams = sorted(active_cams, key=lambda c: 0 if rec.views[c].camera_role in ("wrist", "mobile") else 1)

        step_m = 0.010
        xs_grid = np.arange(in_x0 + 0.010, in_x1 - 0.009, step_m)
        ys_grid = np.arange(in_y0 + 0.010, in_y1 - 0.009, step_m)
        if len(xs_grid) < 2 or len(ys_grid) < 2:
            xs_grid = np.array([cx_b])
            ys_grid = np.array([cy_b])
        gx, gy = np.meshgrid(xs_grid, ys_grid, indexing="ij")
        cand_xy = np.column_stack([gx.ravel(), gy.ravel()])

        overhead_cam_z = max(
            [v.camera_position_m[2] for v in rec.views.values() if v.camera_role == "wrist"],
            default=rim_z + 0.30,
        )
        occ_z_lo = (support_z + 0.032) if region.mode == "concave_container" else (rim_z + 0.012)
        occ_z_hi = min(rim_z + 0.045, overhead_cam_z - 0.08) if region.mode == "concave_container" else (rim_z + 0.18)

        occ_pts_list = []
        base_hf = rec.snapshot.region_baseline_heightfields.get(region_id)
        bx0, _, by0, _ = region.outer_bounds_xy_m
        for cam in obs_cams:
            view = rec.views[cam]
            pw = view.depth_to_world()
            val = view.effective_valid_mask()
            m = (
                val
                & (pw[..., 0] >= in_x0)
                & (pw[..., 0] <= in_x1)
                & (pw[..., 1] >= in_y0)
                & (pw[..., 1] <= in_y1)
                & (pw[..., 2] > occ_z_lo)
                & (pw[..., 2] < occ_z_hi)
            )
            if m.any():
                pts_m = pw[m]
                # Filter out static baseline interior structure (e.g. empty cloth liner folds)
                # using the baseline region heightfield when available!
                if base_hf is not None and require_post_baseline:
                    bz_grid, bo_grid = base_hf
                    ix = np.floor((pts_m[:, 0] - bx0) / 0.005).astype(int)
                    iy = np.floor((pts_m[:, 1] - by0) / 0.005).astype(int)
                    in_g = (ix >= 0) & (ix < bz_grid.shape[0]) & (iy >= 0) & (iy < bz_grid.shape[1])
                    keep = np.zeros(len(pts_m), dtype=bool)
                    if in_g.any():
                        idx_g = np.where(in_g)[0]
                        bz = bz_grid[ix[idx_g], iy[idx_g]]
                        bo = bo_grid[ix[idx_g], iy[idx_g]]
                        is_placed = (bo & ((pts_m[idx_g, 2] - bz) > 0.015)) | ((~bo) & (pts_m[idx_g, 2] > support_z + 0.050))
                        keep[idx_g[is_placed]] = True
                    pts_m = pts_m[keep]
                elif not require_post_baseline and region.mode == "concave_container":
                    # At initial baseline (empty container), ignore low floor/liner (< support_z + 0.050)
                    pts_m = pts_m[pts_m[:, 2] > support_z + 0.050]
                if len(pts_m) > 0:
                    occ_pts_list.append(pts_m)
        occ_pts = np.concatenate(occ_pts_list, axis=0) if occ_pts_list else np.zeros((0, 3), dtype=np.float64)

        z_target = (rim_z - 0.020) if region.mode == "concave_container" else (rim_z + 0.020)
        z_entry = (rim_z + 0.025) if region.mode == "concave_container" else (rim_z + 0.065)
        target_pts_world = np.column_stack([cand_xy[:, 0], cand_xy[:, 1], np.full(len(cand_xy), z_target)])
        entry_pts_world = np.column_stack([cand_xy[:, 0], cand_xy[:, 1], np.full(len(cand_xy), z_entry)])

        free_by_cam: dict[str, np.ndarray] = {}
        entry_free_by_cam: dict[str, np.ndarray] = {}
        for cam in obs_cams:
            view = rec.views[cam]
            cam_depth = rec.depth_for_query(cam)
            fs_t = rec.snapshot.free_space_at_points(
                cam,
                view.observation_id,
                view.world_to_optical(target_pts_world),
                cam_depth,
                minimum_depth_m=max(0.05, view.min_depth_m),
                maximum_depth_m=view.max_depth_m,
                uncertainty_m=0.015,
            )
            fs_e = rec.snapshot.free_space_at_points(
                cam,
                view.observation_id,
                view.world_to_optical(entry_pts_world),
                cam_depth,
                minimum_depth_m=max(0.05, view.min_depth_m),
                maximum_depth_m=view.max_depth_m,
                uncertainty_m=0.015,
            )
            free_by_cam[cam] = np.array([s["status"] == "observed_free" for s in fs_t["samples"]], dtype=bool)
            entry_free_by_cam[cam] = np.array([s["status"] == "observed_free" for s in fs_e["samples"]], dtype=bool)

        best_idx = -1
        best_score = -1e9
        best_clearance = 0.0
        best_cam: str | None = None
        # When multiple objects (packing_slots >= 2) are planned for the same region, bias
        # placement toward a safe off-center interior slot (still requiring >= 2.5cm clearance
        # from walls and existing objects) so the opposite half remains open for remaining objects!
        span_x = max(0.04, in_x1 - in_x0)
        span_y = max(0.04, in_y1 - in_y0)
        if packing_slots >= 2:
            # Bias cleanly into one safe interior half (keeping >= 2.5cm clearance from walls
            # and any existing object) so the opposite half stays wide open for subsequent objects!
            pref_x = cx_b - 0.16 * span_x
            pref_y = cy_b + 0.24 * span_y
        else:
            pref_x, pref_y = cx_b, cy_b

        for idx in range(len(cand_xy)):
            cert_cam = None
            for cam in obs_cams:
                if free_by_cam[cam][idx] and entry_free_by_cam[cam][idx]:
                    cert_cam = cam
                    break
            if cert_cam is None:
                continue
            px, py = float(cand_xy[idx, 0]), float(cand_xy[idx, 1])
            wall_margin = min(px - in_x0, in_x1 - px, py - in_y0, in_y1 - py)
            obj_dist = float(np.min(np.hypot(occ_pts[:, 0] - px, occ_pts[:, 1] - py))) if len(occ_pts) > 0 else 0.10
            clearance = min(wall_margin, obj_dist)
            if packing_slots >= 2:
                if clearance < max(min_clearance_m, 0.025):
                    continue
                pref_dist = float(np.hypot(px - pref_x, py - pref_y))
                score = -pref_dist + 0.15 * clearance
            else:
                center_dist = float(np.hypot(px - pref_x, py - pref_y))
                score = clearance - 0.15 * center_dist
            if score > best_score:
                best_score = score
                best_clearance = clearance
                best_idx = idx
                best_cam = cert_cam

        if best_idx < 0 or best_cam is None or best_clearance < min_clearance_m:
            return RegionClearanceVerdict(
                ok=False,
                decision="unknown",
                region_id=region_id,
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=float(best_clearance) if best_idx >= 0 else None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="no_verified_free_clearance_in_region",
                missing_evidence=("region_free_interior_clearance",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("region_free_interior_clearance",),
                    target_entity_id=None,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(float(cx_b), float(cy_b), float(rim_z + 0.24)),
                    reason="Position camera directly above region interior to inspect unobstructed clearance.",
                ),
                metrics={
                    **fresh_metrics,
                    "candidate_count": len(cand_xy),
                    "occupied_interior_points": len(occ_pts),
                    "best_clearance_m": float(best_clearance) if best_idx >= 0 else 0.0,
                },
            )

        dest_xyz = (float(cand_xy[best_idx, 0]), float(cand_xy[best_idx, 1]), float(z_target))
        cert_view = rec.views[best_cam]
        proj = cert_view.project_world_to_pixel(dest_xyz)
        u_d = int(np.clip(np.rint(proj[0]), 0, cert_view.image_width - 1)) if proj is not None else 0
        v_d = int(np.clip(np.rint(proj[1]), 0, cert_view.image_height - 1)) if proj is not None else 0
        return RegionClearanceVerdict(
            ok=True,
            decision="yes",
            region_id=region_id,
            point_xyz_m=dest_xyz,
            certifying_camera_id=best_cam,
            pixel_uv=(u_d, v_d),
            clearance_m=float(best_clearance),
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="verified_free_space_clearance_in_region",
            metrics={
                **fresh_metrics,
                "candidate_count": len(cand_xy),
                "occupied_interior_points": len(occ_pts),
                "certifying_camera": best_cam,
                "certified_free_candidates": int(sum(free_by_cam[best_cam] & entry_free_by_cam[best_cam])),
                "rim_z_m": rim_z,
                "target_z_m": z_target,
            },
        )

