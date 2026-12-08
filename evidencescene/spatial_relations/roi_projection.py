"""Standalone snapshot 3D->2D entity projection and multi-view local ROI change evaluation."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from evidencescene.spatial_relations.camera import (
    CalibratedCameraObservation,
    quat_wxyz_to_rotation_matrix,
)
from evidencescene.spatial_relations.geometry import (
    compute_lab_signature,
    lab_appearance_similarity,
)
from evidencescene.spatial_relations.types import (
    ActiveEntitiesProjection,
    LocalROIChangeVerdict,
    ProjectedPoint2D,
    ReobservationHint,
    SupportingObservation,
)
from evidencescene.spatial_state import (
    ENTITY_FOV_STATUSES,
    EntityLifecycleRecord,
    MeasuredAffordanceAnchor,
    SceneCursor,
    SpatialSnapshot,
)
from evidencescene.volumetric.precision_mating import _otsu_bimodal_depth_split


def project_snapshot_entities(
    snapshot: SpatialSnapshot,
    camera_obs: CalibratedCameraObservation,
    *,
    include_affordances: bool = True,
    query_points_xyz_m: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
    surface_tol_m: float = 0.025,
    free_margin_m: float = 0.025,
    occluder_margin_m: float = 0.020,
    patch_radius_px: int = 1,
) -> ActiveEntitiesProjection:
    """Stateless pure-geometry 2D projection directly against an immutable ``SpatialSnapshot``."""
    cur = snapshot.cursor
    h, w = camera_obs.image_height, camera_obs.image_width
    depth = camera_obs.depth_m
    eff_val = camera_obs.effective_valid_mask()
    r = max(0, int(patch_radius_px))

    def _project_one(
        point_id: str,
        kind: str,
        world_xyz: Sequence[float],
        *,
        entity_id: str | None = None,
        lifecycle_state: str | None = None,
        affordance_kind: str | None = None,
        age_revisions: int | None = None,
        last_verified_cursor: SceneCursor | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ProjectedPoint2D:
        arr = np.asarray(world_xyz, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite 3D world point for {point_id!r}")
        xyz_t = (float(arr[0]), float(arr[1]), float(arr[2]))
        proj = camera_obs.project_world_to_pixel(arr)
        if proj is None:
            return ProjectedPoint2D(
                point_id=point_id,
                kind=kind,
                world_xyz_m=xyz_t,
                pixel_uv=None,
                in_frustum=False,
                camera_depth_m=None,
                measured_depth_m=None,
                occlusion_status="out_of_frustum",
                entity_id=entity_id,
                lifecycle_state=lifecycle_state,
                affordance_kind=affordance_kind,
                age_revisions=age_revisions,
                last_verified_cursor=last_verified_cursor,
                metadata=dict(metadata) if metadata else {},
            )
        uf, vf, z_cam = proj
        in_frustum = bool(
            0.0 <= uf < float(w)
            and 0.0 <= vf < float(h)
            and camera_obs.min_depth_m <= z_cam <= camera_obs.max_depth_m
        )
        if not in_frustum:
            return ProjectedPoint2D(
                point_id=point_id,
                kind=kind,
                world_xyz_m=xyz_t,
                pixel_uv=(float(uf), float(vf)),
                in_frustum=False,
                camera_depth_m=float(z_cam),
                measured_depth_m=None,
                occlusion_status="out_of_frustum",
                entity_id=entity_id,
                lifecycle_state=lifecycle_state,
                affordance_kind=affordance_kind,
                age_revisions=age_revisions,
                last_verified_cursor=last_verified_cursor,
                metadata=dict(metadata) if metadata else {},
            )
        ui = int(np.clip(round(uf), 0, w - 1))
        vi = int(np.clip(round(vf), 0, h - 1))
        v0, v1 = max(0, vi - r), min(h, vi + r + 1)
        u0, u1 = max(0, ui - r), min(w, ui + r + 1)
        patch_val = eff_val[v0:v1, u0:u1]
        if not bool(eff_val[vi, ui]) or int(np.sum(patch_val)) < (patch_val.size + 1) // 2:
            return ProjectedPoint2D(
                point_id=point_id,
                kind=kind,
                world_xyz_m=xyz_t,
                pixel_uv=(float(uf), float(vf)),
                in_frustum=True,
                camera_depth_m=float(z_cam),
                measured_depth_m=None,
                occlusion_status="masked",
                entity_id=entity_id,
                lifecycle_state=lifecycle_state,
                affordance_kind=affordance_kind,
                age_revisions=age_revisions,
                last_verified_cursor=last_verified_cursor,
                metadata=dict(metadata) if metadata else {},
            )
        valid_d = depth[v0:v1, u0:u1][patch_val]
        z_med = float(np.median(valid_d))
        z_min = float(np.min(valid_d))
        z_max = float(np.max(valid_d))
        if abs(z_cam - z_med) <= float(surface_tol_m):
            occ_status = "visible_surface"
        elif z_cam <= z_min - float(free_margin_m):
            occ_status = "free_space"
        elif z_cam >= z_max + float(occluder_margin_m):
            occ_status = "occluded"
        else:
            occ_status = "unknown"
        return ProjectedPoint2D(
            point_id=point_id,
            kind=kind,
            world_xyz_m=xyz_t,
            pixel_uv=(float(uf), float(vf)),
            in_frustum=True,
            camera_depth_m=float(z_cam),
            measured_depth_m=z_med,
            occlusion_status=occ_status,
            entity_id=entity_id,
            lifecycle_state=lifecycle_state,
            affordance_kind=affordance_kind,
            age_revisions=age_revisions,
            last_verified_cursor=last_verified_cursor,
            metadata=dict(metadata) if metadata else {},
        )

    lifecycles = snapshot.entity_lifecycles
    proj_entities: list[ProjectedPoint2D] = []
    seen_eids: set[str] = set()
    for eid, lc in lifecycles.items():
        seen_eids.add(eid)
        if lc.world_xyz_m is None:
            continue
        proj_entities.append(
            _project_one(
                eid,
                "entity",
                lc.world_xyz_m,
                entity_id=eid,
                lifecycle_state=lc.state,
                age_revisions=lc.age_revisions,
                last_verified_cursor=lc.last_verified_cursor,
                metadata={
                    "fov_status": lc.fov_status,
                    "last_station_xyyaw": list(lc.last_station_xyyaw) if lc.last_station_xyyaw is not None else None,
                },
            )
        )
    for eid, pose in snapshot.entity_poses.items():
        if eid in seen_eids or eid == "fixed_tabletop":
            continue
        seen_eids.add(eid)
        t_xyz = tuple(float(v) for v in pose.scene_from_entity[:3, 3])
        proj_entities.append(
            _project_one(
                eid,
                "entity",
                t_xyz,
                entity_id=eid,
                lifecycle_state="unknown",
                age_revisions=max(0, int(cur.revision) - int(pose.revision)),
                last_verified_cursor=SceneCursor(cur.scene_id, cur.epoch, int(pose.revision)),
            )
        )
    for eid, st3d in snapshot.entity_states_3d.items():
        if eid in seen_eids or eid == "fixed_tabletop" or not hasattr(st3d, "obb"):
            continue
        seen_eids.add(eid)
        c_xyz = tuple(float(v) for v in st3d.obb.center_xyz_m)
        st_cur = getattr(st3d, "cursor", None)
        st_vis = str(getattr(st3d, "visibility", "unknown"))
        proj_entities.append(
            _project_one(
                eid,
                "entity",
                c_xyz,
                entity_id=eid,
                lifecycle_state="in_fov_verified" if st_vis == "verified" else "unknown",
                age_revisions=(
                    max(0, int(cur.revision) - int(st_cur.revision))
                    if isinstance(st_cur, SceneCursor) and st_cur.epoch == cur.epoch
                    else 0
                ),
                last_verified_cursor=st_cur if isinstance(st_cur, SceneCursor) and st_vis == "verified" else None,
            )
        )

    proj_affordances: list[ProjectedPoint2D] = []
    if include_affordances:
        for anc_id, anc in snapshot.affordance_anchors.items():
            if anc.cursor is not None and anc.cursor.epoch != cur.epoch:
                continue
            linked_lc = lifecycles.get(anc.entity_id) if anc.entity_id is not None else None
            proj_affordances.append(
                _project_one(
                    anc_id,
                    "affordance",
                    anc.world_xyz_m,
                    entity_id=anc.entity_id,
                    lifecycle_state=linked_lc.state if linked_lc is not None else None,
                    affordance_kind=anc.kind,
                    last_verified_cursor=anc.cursor,
                    metadata=anc.metadata,
                )
            )

    proj_queries: list[ProjectedPoint2D] = []
    if query_points_xyz_m is not None:
        if isinstance(query_points_xyz_m, Mapping):
            q_items = [(str(k), v) for k, v in query_points_xyz_m.items()]
        else:
            q_items = [(f"query_{idx}", pt) for idx, pt in enumerate(query_points_xyz_m)]
        for qid, qxyz in q_items:
            proj_queries.append(_project_one(qid, "query_point", qxyz))

    return ActiveEntitiesProjection(
        camera_id=camera_obs.camera_id,
        observation_id=camera_obs.observation_id,
        image_width=w,
        image_height=h,
        scene_cursor=cur,
        entities=tuple(proj_entities),
        affordances=tuple(proj_affordances),
        query_points=tuple(proj_queries),
    )



def _inspect_local_roi_view_impl(
    view: CalibratedCameraObservation,
    center_xyz: np.ndarray,
    radius_m: float,
    *,
    min_visible_pixels: int = 8,
    occluder_margin_m: float = 0.015,
) -> dict[str, Any]:
    """Project a 3D sphere ROI into ``view`` with strict FOV, valid/exclude mask, and foreground occlusion gating."""
    proj = view.project_world_to_pixel(center_xyz)
    if proj is None:
        return {"visibility": "out_of_fov", "reason": "roi_behind_camera"}
    uf, vf, z_c = proj
    h, w = view.image_height, view.image_width
    if not (view.min_depth_m <= z_c <= view.max_depth_m) or not (0.0 <= uf < float(w) and 0.0 <= vf < float(h)):
        return {"visibility": "out_of_fov", "reason": "roi_center_outside_frustum"}

    fx, fy, _, _ = view.intrinsics_tuple
    ru = max(2, min(w // 2, int(np.ceil(fx * radius_m / max(z_c, 1e-4)))))
    rv = max(2, min(h // 2, int(np.ceil(fy * radius_m / max(z_c, 1e-4)))))
    uc_i, vc_i = int(round(uf)), int(round(vf))

    yy_full, xx_full = np.ogrid[-rv : rv + 1, -ru : ru + 1]
    ideal_disk = ((xx_full.astype(np.float64) / float(ru)) ** 2 + (yy_full.astype(np.float64) / float(rv)) ** 2) <= 1.0
    n_ideal = int(np.sum(ideal_disk))

    v0, v1 = max(0, vc_i - rv), min(h, vc_i + rv + 1)
    u0, u1 = max(0, uc_i - ru), min(w, uc_i + ru + 1)
    disk_sub = ideal_disk[(v0 - (vc_i - rv)) : (v1 - (vc_i - rv)), (u0 - (uc_i - ru)) : (u1 - (uc_i - ru))]
    n_in_img = int(np.sum(disk_sub))
    if n_ideal <= 0 or (n_in_img / float(n_ideal)) < 0.50:
        return {"visibility": "out_of_fov", "reason": "roi_partially_cropped_outside_image"}

    eff_val = view.effective_valid_mask()[v0:v1, u0:u1]
    val_disk = eff_val & disk_sub
    n_val = int(np.sum(val_disk))
    if n_val < int(min_visible_pixels) or (n_val / float(max(1, n_in_img))) < 0.45:
        return {
            "visibility": "masked",
            "reason": "roi_masked_by_robot_or_invalid_depth",
            "valid_pixels": n_val,
            "disk_pixels": n_in_img,
        }

    depth_sub = view.depth_m[v0:v1, u0:u1]
    rgb_sub = view.rgb[v0:v1, u0:u1]
    d_val = depth_sub[val_disk]
    front_cut = z_c - float(radius_m) - float(occluder_margin_m)
    occluded_mask = d_val < front_cut
    occluded_frac = float(np.mean(occluded_mask))
    if occluded_frac >= 0.35:
        return {
            "visibility": "occluded",
            "reason": "roi_occluded_by_foreground_surface",
            "occluded_fraction": round(occluded_frac, 4),
            "front_cut_m": round(front_cut, 4),
            "median_depth_m": round(float(np.median(d_val)), 4),
        }

    unocc_disk = val_disk & (depth_sub >= front_cut)
    n_unocc = int(np.sum(unocc_disk))
    if n_unocc < int(min_visible_pixels):
        return {"visibility": "occluded", "reason": "insufficient_unoccluded_roi_pixels", "unoccluded_pixels": n_unocc}

    vs_loc, us_loc = np.nonzero(unocc_disk)
    zs = depth_sub[vs_loc, us_loc]
    u_abs = (u0 + us_loc).astype(np.float64)
    v_abs = (v0 + vs_loc).astype(np.float64)
    _, _, cx, cy = view.intrinsics_tuple
    if view.camera_convention == "opengl":
        pts_cam = np.column_stack([(u_abs - cx) * zs / fx, -(v_abs - cy) * zs / fy, -zs])
    else:
        pts_cam = np.column_stack([(u_abs - cx) * zs / fx, (v_abs - cy) * zs / fy, zs])
    rot = quat_wxyz_to_rotation_matrix(view.camera_quaternion_wxyz)
    trans = np.asarray(view.camera_position_m, dtype=np.float64)
    pts_w = pts_cam @ rot.T + trans
    rgb_unocc = rgb_sub[vs_loc, us_loc]

    dists_c = np.linalg.norm(pts_w - center_xyz[None, :], axis=1)
    in_sphere = dists_c <= (float(radius_m) + 0.010)
    # Pillar 3 bimodal foreground isolation (RFC §8): active for small sub-5 cm ROIs
    # so shifting/recolored backgrounds behind thin rods/rims/knobs never contaminate
    # micro-change verdicts, while larger ROIs (> 5 cm) preserve exact legacy v3.6.1 behavior.
    is_bimodal = False
    if float(radius_m) <= 0.05:
        is_bimodal, z_thr, fg_med, bg_med = _otsu_bimodal_depth_split(zs, min_separation_m=0.006)
        if is_bimodal:
            fg_raw = zs[zs <= z_thr]
            bg_raw = zs[zs > z_thr]
            bg_p10 = float(np.percentile(bg_raw, 10)) if len(bg_raw) else bg_med
            fg_p96 = float(np.percentile(fg_raw, 96)) if len(fg_raw) else fg_med
            fg_upper = min(z_thr, bg_p10 - 0.003, fg_p96 + 0.004)
            fg_sel = (zs <= fg_upper) & in_sphere
            if int(np.sum(fg_sel)) < 4:
                fg_sel = (zs <= z_thr) & in_sphere
            if int(np.sum(fg_sel)) >= 4:
                in_sphere = fg_sel
            else:
                is_bimodal = False
    sphere_pts = pts_w[in_sphere]
    core_pts = pts_w[in_sphere & (dists_c <= float(radius_m))]
    in_sphere_mask = np.zeros_like(unocc_disk, dtype=bool)
    if np.any(in_sphere):
        in_sphere_mask[vs_loc[in_sphere], us_loc[in_sphere]] = True
    rgb_fg = rgb_unocc[in_sphere] if int(np.sum(in_sphere)) >= 4 else rgb_unocc
    mean_lab, lab_hist = compute_lab_signature(rgb_fg)

    norm_pts = core_pts if len(core_pts) >= 6 else (sphere_pts if len(sphere_pts) >= 6 else np.empty((0, 3)))
    normal_3d: np.ndarray | None = None
    if len(norm_pts) >= 6:
        centered = norm_pts - np.mean(norm_pts, axis=0)
        cov = (centered.T @ centered) / float(len(centered))
        eigvals, eigvecs = np.linalg.eigh(cov)
        if float(eigvals[1]) > 1e-8 and float(eigvals[0]) / max(float(eigvals[1]), 1e-12) <= 0.40:
            n = eigvecs[:, 0].astype(np.float64)
            nn = float(np.linalg.norm(n))
            if nn > 1e-9:
                n = n / nn
                if float(np.dot(n, trans - center_xyz)) < 0.0:
                    n = -n
                normal_3d = n

    return {
        "visibility": "visible",
        "is_bimodal": bool(is_bimodal),
        "box": (v0, v1, u0, u1),
        "unocc_disk": unocc_disk,
        "in_sphere_mask": in_sphere_mask,
        "depth_sub": depth_sub,
        "rgb_sub": rgb_sub,
        "pts_w": pts_w,
        "sphere_pts": sphere_pts,
        "mean_lab": mean_lab,
        "lab_hist": lab_hist,
        "normal_3d": normal_3d,
        "valid_pixels": n_unocc,
        "sphere_pixels": int(len(sphere_pts)),
        "occluded_fraction": round(occluded_frac, 4),
        "center_depth_m": float(z_c),
    }



def evaluate_local_roi_change_views(
    before_views: Mapping[str, CalibratedCameraObservation],
    after_views: Mapping[str, CalibratedCameraObservation],
    roi_center_xyz_m: Sequence[float],
    radius_m: float,
    *,
    before_cursor: SceneCursor,
    after_cursor: SceneCursor,
    camera_ids: Sequence[str] | None = None,
    supporting_observations: tuple[SupportingObservation, ...] = (),
    recommended_mobile_camera_id: str | None = None,
    depth_change_threshold_m: float = 0.006,
    appearance_change_threshold: float = 0.14,
    normal_change_threshold_deg: float = 12.0,
    min_visible_pixels: int = 8,
    occluder_margin_m: float = 0.015,
    decision_ns: int | None = None,
    decision_clock_id: str | None = None,
    freshness_status: str = "fresh",
    fresh_metrics: Mapping[str, Any] | None = None,
) -> LocalROIChangeVerdict:
    """Stateless pure-geometry small 3D-ROI micro-change evaluation across calibrated camera views.

    Requires zero evaluator sidecar instantiation and never mutates ``SceneStore``.
    """
    center = np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)
    if not np.isfinite(center).all():
        raise ValueError("roi_center_xyz_m must contain finite 3D coordinates")
    rad = float(radius_m)
    if not np.isfinite(rad) or rad <= 0.0:
        raise ValueError("radius_m must be a positive finite float")
    center_t = (float(center[0]), float(center[1]), float(center[2]))
    f_metrics = dict(fresh_metrics) if fresh_metrics else {}

    before_cams = [c for c in camera_ids if c in before_views] if camera_ids is not None else list(before_views.keys())
    after_cams = [c for c in camera_ids if c in after_views] if camera_ids is not None else list(after_views.keys())

    if recommended_mobile_camera_id is None:
        for cid, v in after_views.items():
            if v.camera_role in ("wrist", "mobile", "head"):
                recommended_mobile_camera_id = cid
                break

    before_insp: dict[str, dict[str, Any]] = {
        cid: _inspect_local_roi_view_impl(
            before_views[cid],
            center,
            rad,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
        )
        for cid in before_cams
    }
    after_insp: dict[str, dict[str, Any]] = {
        cid: _inspect_local_roi_view_impl(
            after_views[cid],
            center,
            rad,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
        )
        for cid in after_cams
    }

    vis_priority = {"visible": 4, "occluded": 3, "masked": 2, "out_of_fov": 1, "unknown": 0}
    b_vis_cams = [cid for cid, d in before_insp.items() if d["visibility"] == "visible"]
    a_vis_cams = [cid for cid, d in after_insp.items() if d["visibility"] == "visible"]
    b_status = (
        "visible"
        if b_vis_cams
        else max((d["visibility"] for d in before_insp.values()), key=lambda s: vis_priority.get(s, 0), default="unknown")
    )
    a_status = (
        "visible"
        if a_vis_cams
        else max((d["visibility"] for d in after_insp.values()), key=lambda s: vis_priority.get(s, 0), default="unknown")
    )

    if not b_vis_cams or not a_vis_cams:
        missing_ev: list[str] = []
        if not b_vis_cams:
            missing_ev.append(f"before_roi_visibility:{b_status}")
        if not a_vis_cams:
            missing_ev.append(f"after_roi_visibility:{a_status}")
        return LocalROIChangeVerdict(
            decision="unknown",
            roi_center_xyz_m=center_t,
            radius_m=rad,
            before_cursor=before_cursor,
            after_cursor=after_cursor,
            before_visibility=b_status,
            after_visibility=a_status,
            depth_delta_m=None,
            appearance_delta=None,
            normal_delta_deg=None,
            corroborating_cameras=(),
            supporting_observations=supporting_observations,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=freshness_status,
            reason="local_roi_occluded_masked_or_out_of_fov",
            missing_evidence=tuple(missing_ev),
            reobservation_hint=ReobservationHint(
                missing_evidence=tuple(missing_ev),
                target_entity_id=None,
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=recommended_mobile_camera_id,
                recommended_viewpoint_xyz_m=(center_t[0], center_t[1], center_t[2] + max(0.20, 4.0 * rad)),
                reason="Re-observe 3D-ROI from an unoccluded viewpoint before evaluating micro-change.",
            ),
            metrics={
                **f_metrics,
                "signed_height_delta_m": None,
                "volume_change_direction": "unknown",
                "geometric_change_confirmed": False,
                "before_visibility_by_camera": {c: d["visibility"] for c, d in before_insp.items()},
                "after_visibility_by_camera": {c: d["visibility"] for c, d in after_insp.items()},
            },
        )

    shared_vis = [c for c in b_vis_cams if c in a_vis_cams]
    per_cam_results: list[dict[str, Any]] = []
    corroborating: list[str] = []
    mode_used = "world_3d"

    def _signed_world_height_delta(bi: dict[str, Any], ai: dict[str, Any]) -> float:
        sp_b, sp_a = bi["sphere_pts"], ai["sphere_pts"]
        if len(sp_b) >= 4 and len(sp_a) >= 4:
            dz_p95 = float(np.percentile(sp_a[:, 2], 95) - np.percentile(sp_b[:, 2], 95))
            dz_med = float(np.median(sp_a[:, 2]) - np.median(sp_b[:, 2]))
            return dz_p95 if abs(dz_p95) >= abs(dz_med) else dz_med
        if len(sp_a) >= 4 and len(sp_b) < 4:
            return float(rad)
        if len(sp_b) >= 4 and len(sp_a) < 4:
            return float(-rad)
        return 0.0

    def _eval_pair_3d(
        bi: dict[str, Any], ai: dict[str, Any], *, use_rgb: bool = True
    ) -> tuple[float, float, float, float, float | None]:
        sp_b, sp_a = bi["sphere_pts"], ai["sphere_pts"]
        h_val = _signed_world_height_delta(bi, ai)
        if len(sp_b) >= 4 and len(sp_a) >= 4:
            sb = sp_b[:: max(1, len(sp_b) // 256)]
            sa = sp_a[:: max(1, len(sp_a) // 256)]
            d_mat = np.linalg.norm(sb[:, None, :] - sa[None, :, :], axis=-1)
            d_b2a = float(np.percentile(d_mat.min(axis=1), 80))
            d_a2b = float(np.percentile(d_mat.min(axis=0), 80))
            z_top_shift = abs(float(np.percentile(sp_a[:, 2], 95)) - float(np.percentile(sp_b[:, 2], 95)))
            d_val = max(min(d_b2a, d_a2b), z_top_shift)
            s_val = float(np.percentile(sp_a[:, 2], 95) - float(np.percentile(sp_b[:, 2], 95)))
            a_val = float(1.0 - lab_appearance_similarity(bi["mean_lab"], bi["lab_hist"], ai["mean_lab"], ai["lab_hist"])) if use_rgb else 0.0
        elif (len(sp_b) >= 4) != (len(sp_a) >= 4):
            d_val = rad
            s_val = rad if len(sp_a) >= 4 else -rad
            a_val = float(1.0 - lab_appearance_similarity(bi["mean_lab"], bi["lab_hist"], ai["mean_lab"], ai["lab_hist"])) if use_rgb else 0.0
        else:
            d_val = 0.0
            s_val = 0.0
            a_val = 0.0
        n_val: float | None = None
        if bi["normal_3d"] is not None and ai["normal_3d"] is not None:
            cos_n = float(np.clip(np.dot(bi["normal_3d"], ai["normal_3d"]), -1.0, 1.0))
            n_val = float(np.degrees(np.arccos(cos_n)))
        return d_val, s_val, h_val, a_val, n_val

    for cid in shared_vis:
        b_view = before_views[cid]
        a_view = after_views[cid]
        bi = before_insp[cid]
        ai = after_insp[cid]
        use_rgb = bool(getattr(b_view, "has_rgb", True)) and bool(getattr(a_view, "has_rgb", True))
        cam_mode = "world_3d"
        n_cam: float | None = None
        d_p15_cam: float | None = None
        d_p85_cam: float | None = None
        if b_view.calibration_id == a_view.calibration_id and bi["box"] == ai["box"]:
            cam_mode = "stationary_pixel_aligned"
            mode_used = "stationary_pixel_aligned"
            common = bi["unocc_disk"] & ai["unocc_disk"]
            b_bi = bool(bi.get("is_bimodal", False))
            a_bi = bool(ai.get("is_bimodal", False))
            if b_bi and not a_bi:
                fg_union = common & bi["in_sphere_mask"]
            elif a_bi and not b_bi:
                fg_union = common & ai["in_sphere_mask"]
            else:
                fg_union = common & (bi["in_sphere_mask"] | ai["in_sphere_mask"])
            h_cam = _signed_world_height_delta(bi, ai)
            if int(np.sum(fg_union)) >= 4:
                d_b = bi["depth_sub"][fg_union]
                d_a = ai["depth_sub"][fg_union]
                d_diff = d_a - d_b
                d_abs = np.abs(d_diff)
                d_cam = float(np.percentile(d_abs, 85))
                s_cam = float(np.median(d_diff))
                d_p15_cam = float(np.percentile(d_diff, 15))
                d_p85_cam = float(np.percentile(d_diff, 85))
                if use_rgb:
                    rgb_b = bi["rgb_sub"][fg_union].astype(np.float64)
                    rgb_a = ai["rgb_sub"][fg_union].astype(np.float64)
                    rgb_p85 = float(np.percentile(np.max(np.abs(rgb_a - rgb_b), axis=-1), 85)) / 255.0
                    if b_bi != a_bi:
                        # Compare appearance on the exact same aligned foreground pixels when only one side is bimodal
                        b_mlab, b_lhist = compute_lab_signature(bi["rgb_sub"][fg_union])
                        a_mlab, a_lhist = compute_lab_signature(ai["rgb_sub"][fg_union])
                        lab_d = 1.0 - lab_appearance_similarity(b_mlab, b_lhist, a_mlab, a_lhist)
                    else:
                        lab_d = 1.0 - lab_appearance_similarity(bi["mean_lab"], bi["lab_hist"], ai["mean_lab"], ai["lab_hist"])
                    a_cam = max(float(lab_d), 0.75 * rgb_p85)
                else:
                    a_cam = 0.0
                if bi["normal_3d"] is not None and ai["normal_3d"] is not None:
                    cos_n = float(np.clip(np.dot(bi["normal_3d"], ai["normal_3d"]), -1.0, 1.0))
                    n_cam = float(np.degrees(np.arccos(cos_n)))
            elif (
                int(np.sum(common)) >= int(min_visible_pixels)
                and int(np.sum(bi["in_sphere_mask"])) < 4
                and int(np.sum(ai["in_sphere_mask"])) < 4
            ):
                d_cam, s_cam, a_cam, n_cam = 0.0, 0.0, 0.0, None
            else:
                continue
        else:
            d_cam, s_cam, h_cam, a_cam, n_cam = _eval_pair_3d(bi, ai, use_rgb=use_rgb)

        corroborating.append(cid)
        c_d = d_cam >= float(depth_change_threshold_m)
        c_a = bool(use_rgb and a_cam >= float(appearance_change_threshold))
        c_n = n_cam is not None and n_cam >= float(normal_change_threshold_deg)
        per_cam_results.append(
            {
                "camera_id": cid,
                "mode": cam_mode,
                "depth_delta_m": d_cam,
                "signed_depth_delta_m": s_cam,
                "signed_depth_delta_p15_m": d_p15_cam,
                "signed_depth_delta_p85_m": d_p85_cam,
                "signed_height_delta_m": h_cam,
                "appearance_delta": a_cam if use_rgb else None,
                "appearance_checked": use_rgb,
                "normal_delta_deg": n_cam,
                "changed_depth": c_d,
                "changed_appearance": c_a,
                "changed_normal": c_n,
                "changed": bool(c_d or c_a or c_n),
            }
        )

    if not shared_vis:
        mode_used = "cross_camera_world_3d"
        b_best = max(b_vis_cams, key=lambda c: before_insp[c]["valid_pixels"])
        a_best = max(a_vis_cams, key=lambda c: after_insp[c]["valid_pixels"])
        bi, ai = before_insp[b_best], after_insp[a_best]
        use_rgb_cc = bool(getattr(before_views[b_best], "has_rgb", True)) and bool(getattr(after_views[a_best], "has_rgb", True))
        corroborating = list(dict.fromkeys([b_best, a_best]))
        d_cam, s_cam, h_cam, a_cam, n_cam = _eval_pair_3d(bi, ai, use_rgb=use_rgb_cc)
        c_d = d_cam >= float(depth_change_threshold_m)
        c_a = bool(use_rgb_cc and a_cam >= float(appearance_change_threshold))
        c_n = n_cam is not None and n_cam >= float(normal_change_threshold_deg)
        per_cam_results.append(
            {
                "camera_id": f"{b_best}->{a_best}",
                "mode": mode_used,
                "depth_delta_m": d_cam,
                "signed_depth_delta_m": s_cam,
                "signed_depth_delta_p15_m": None,
                "signed_depth_delta_p85_m": None,
                "signed_height_delta_m": h_cam,
                "appearance_delta": a_cam if use_rgb_cc else None,
                "appearance_checked": use_rgb_cc,
                "normal_delta_deg": n_cam,
                "changed_depth": c_d,
                "changed_appearance": c_a,
                "changed_normal": c_n,
                "changed": bool(c_d or c_a or c_n),
            }
        )
    elif not per_cam_results:
        return LocalROIChangeVerdict(
            decision="unknown",
            roi_center_xyz_m=center_t,
            radius_m=rad,
            before_cursor=before_cursor,
            after_cursor=after_cursor,
            before_visibility="visible",
            after_visibility="visible",
            depth_delta_m=None,
            appearance_delta=None,
            normal_delta_deg=None,
            corroborating_cameras=(),
            supporting_observations=supporting_observations,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=freshness_status,
            reason="local_roi_insufficient_aligned_overlap",
            missing_evidence=("aligned_roi_foreground_overlap",),
            reobservation_hint=ReobservationHint(
                missing_evidence=("aligned_roi_foreground_overlap",),
                target_entity_id=None,
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=recommended_mobile_camera_id,
                recommended_viewpoint_xyz_m=(center_t[0], center_t[1], center_t[2] + max(0.20, 4.0 * rad)),
                reason="Before/after views lacked overlapping unoccluded foreground pixels inside the 3D-ROI sphere; re-observe from an unobstructed viewpoint.",
            ),
            metrics={
                **f_metrics,
                "comparison_mode": mode_used,
                "signed_height_delta_m": None,
                "volume_change_direction": "unknown",
                "geometric_change_confirmed": False,
            },
        )

    n_views = len(per_cam_results)
    depth_vals = [float(r["depth_delta_m"]) for r in per_cam_results]
    signed_vals = [float(r["signed_depth_delta_m"]) for r in per_cam_results]
    height_vals = [float(r["signed_height_delta_m"]) for r in per_cam_results]
    p15_vals = [float(r["signed_depth_delta_p15_m"]) for r in per_cam_results if r["signed_depth_delta_p15_m"] is not None]
    p85_vals = [float(r["signed_depth_delta_p85_m"]) for r in per_cam_results if r["signed_depth_delta_p85_m"] is not None]
    app_vals = [float(r["appearance_delta"]) for r in per_cam_results if r["appearance_delta"] is not None]
    norm_vals = [float(r["normal_delta_deg"]) for r in per_cam_results if r["normal_delta_deg"] is not None]

    depth_delta = float(np.median(depth_vals)) if depth_vals else None
    signed_delta = float(np.median(signed_vals)) if signed_vals else None
    signed_height_delta = float(np.median(height_vals)) if height_vals else None
    signed_p15 = float(np.median(p15_vals)) if p15_vals else None
    signed_p85 = float(np.median(p85_vals)) if p85_vals else None
    app_delta = float(np.median(app_vals)) if app_vals else None
    norm_delta = float(np.median(norm_vals)) if norm_vals else None

    n_changed = sum(1 for r in per_cam_results if r["changed"])
    changed_depth = depth_delta is not None and depth_delta >= float(depth_change_threshold_m)
    changed_app = app_delta is not None and app_delta >= float(appearance_change_threshold)
    changed_norm = norm_delta is not None and norm_delta >= float(normal_change_threshold_deg)

    multi_view_conflict = False
    if n_views == 1:
        is_changed = bool(per_cam_results[0]["changed"])
    elif n_views >= 2 and n_changed * 2 == n_views:
        multi_view_conflict = True
        is_changed = False
    else:
        is_changed = n_changed > (n_views / 2.0)

    conflict_missing: tuple[str, ...] = ()
    conflict_hint: ReobservationHint | None = None
    if multi_view_conflict:
        decision = "unknown"
        reason = "local_roi_multi_view_conflict"
        conflict_missing = ("multi_view_roi_consensus",)
        conflict_hint = ReobservationHint(
            missing_evidence=conflict_missing,
            target_entity_id=None,
            region_id=None,
            recommended_camera_role="mobile",
            recommended_camera_id=recommended_mobile_camera_id,
            recommended_viewpoint_xyz_m=(center_t[0], center_t[1], center_t[2] + max(0.20, 4.0 * rad)),
            reason="Cameras are evenly split on 3D-ROI micro-change; re-observe from an unobstructed viewpoint to break the tie.",
        )
    elif is_changed:
        triggers = [name for name, flag in (("depth", changed_depth), ("appearance", changed_app), ("normal", changed_norm)) if flag]
        if not triggers:
            triggers = ["consensus"]
        decision = "changed"
        reason = f"local_roi_micro_change_detected:{'+'.join(triggers)}"
    else:
        decision = "unchanged"
        reason = "local_roi_verified_unchanged"

    geom_confirmed = bool(changed_depth or changed_norm)
    thr_d = float(depth_change_threshold_m)
    if decision == "unknown":
        vol_dir = "unknown"
    elif decision == "unchanged":
        vol_dir = "unchanged"
    elif not geom_confirmed:
        vol_dir = "appearance_only_jitter"
    else:
        if signed_height_delta is not None and signed_height_delta >= 0.5 * thr_d:
            vol_dir = "added_or_raised"
        elif signed_height_delta is not None and signed_height_delta <= -0.5 * thr_d:
            vol_dir = "removed_or_lowered"
        elif signed_p15 is not None and signed_p85 is not None and abs(signed_p15) >= thr_d and abs(signed_p15) > abs(signed_p85):
            vol_dir = "added_or_raised"
        elif signed_p85 is not None and signed_p15 is not None and signed_p85 >= thr_d and abs(signed_p85) > abs(signed_p15):
            vol_dir = "removed_or_lowered"
        else:
            vol_dir = "geometric_rearranged"

    return LocalROIChangeVerdict(
        decision=decision,
        roi_center_xyz_m=center_t,
        radius_m=rad,
        before_cursor=before_cursor,
        after_cursor=after_cursor,
        before_visibility="visible",
        after_visibility="visible",
        depth_delta_m=depth_delta,
        appearance_delta=app_delta,
        normal_delta_deg=norm_delta,
        corroborating_cameras=tuple(corroborating),
        supporting_observations=supporting_observations,
        decision_ns=decision_ns,
        decision_clock_id=decision_clock_id,
        freshness_status=freshness_status,
        reason=reason,
        missing_evidence=conflict_missing,
        reobservation_hint=conflict_hint,
        metrics={
            **f_metrics,
            "comparison_mode": mode_used,
            "signed_depth_delta_m": signed_delta,
            "signed_depth_delta_p15_m": signed_p15,
            "signed_depth_delta_p85_m": signed_p85,
            "signed_height_delta_m": signed_height_delta,
            "volume_change_direction": vol_dir,
            "geometric_change_confirmed": geom_confirmed,
            "changed_depth": changed_depth,
            "changed_appearance": changed_app,
            "changed_normal": changed_norm,
            "agreeing_changed_cameras": n_changed,
            "evaluated_camera_count": n_views,
            "multi_view_conflict": multi_view_conflict,
            "per_camera": {r["camera_id"]: r for r in per_cam_results},
        },
    )

