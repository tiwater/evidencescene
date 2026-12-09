"""Stateless multi-camera surfel fusion, rig observability, planar integration, and entity-hint stages for ingest_pipeline."""

from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.observability.factor_graph_observability import (
    build_se3_landmark_jacobians,
    evaluate_schur_observability_gate,
)
from evidencescene.spatial_runtime.types import (
    EntityObservationHint,
    PlaneHint,
    _estimate_dominant_horizontal_plane_z,
    _normalize_se3,
    _voxel_colors_and_visibility,
)
from evidencescene.spatial_state import (
    GeometryRef,
    ObjectSurface,
    PoseBundleItem,
    PoseTangent,
    UnavailablePoseBundleItem,
)
from evidencescene.surface.object_surface_fusion import RevisableSurfelMap


def _fuse_multicam_surfels(
    obs_by_cam: Mapping[str, tuple[str, np.ndarray]],
    cam_world_points: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    *,
    base_voxel_size_m: float,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], int, int, float, float, int, int]:
    """Fuse multi-camera world points via wide-room adaptive RevisableSurfelMap (lock-free)."""
    t_smap0 = time.perf_counter()
    surfel_voxel_m = float(base_voxel_size_m)
    total_in_pts = sum(len(p_arr) for _, p_arr in obs_by_cam.values())
    smap_obs_by_cam: dict[str, tuple[str, np.ndarray]] = dict(obs_by_cam)
    if obs_by_cam and total_in_pts > 40_000:
        p_min = np.min([p_arr.min(axis=0) for _, p_arr in obs_by_cam.values()], axis=0)
        p_max = np.max([p_arr.max(axis=0) for _, p_arr in obs_by_cam.values()], axis=0)
        spans = np.sort(np.maximum(p_max - p_min, 0.05))
        est_area = float(spans[1] * spans[2] + 0.5 * spans[0] * (spans[1] + spans[2]))
        if (est_area / max(surfel_voxel_m * surfel_voxel_m, 1e-6)) > 48_000.0:
            surfel_voxel_m = max(surfel_voxel_m, math.sqrt(est_area / 48_000.0))
    if obs_by_cam and total_in_pts > 180_000:
        decim = max(2, int(math.ceil(float(total_in_pts) / 180_000.0)))
        smap_obs_by_cam = {
            cid: (cid, np.ascontiguousarray(p_arr[::decim], dtype=np.float64))
            for cid, (_, p_arr) in obs_by_cam.items()
            if len(p_arr) > 0
        }
    smap_in_pts = sum(len(p_arr) for _, p_arr in smap_obs_by_cam.values())
    smap_max_voxels = max(65_536, min(262_144, smap_in_pts + 8_192))
    smap_max_bytes = max(64_000_000, smap_max_voxels * 512)
    smap: RevisableSurfelMap | None = None
    for _attempt in range(5):
        cand_smap = RevisableSurfelMap(
            voxel_size_m=surfel_voxel_m,
            maximum_voxels=smap_max_voxels,
            maximum_live_bytes=smap_max_bytes,
        )
        if not smap_obs_by_cam:
            smap = cand_smap
            break
        try:
            cand_smap.update(smap_obs_by_cam)
            smap = cand_smap
            break
        except ValueError as exc:
            msg = str(exc).lower()
            if ("budget" in msg or "voxel" in msg) and _attempt < 4:
                surfel_voxel_m *= 1.6
                smap_max_voxels = min(262_144, max(smap_max_voxels, int(smap_max_voxels * 1.5)))
                smap_max_bytes = max(64_000_000, smap_max_voxels * 512)
                continue
            raise
    assert smap is not None
    pts, support, cam_counts, vkeys = smap.snapshot(
        minimum_observation_support=1,
        maximum_point_count=max_points,
        include_voxel_keys=True,
    )
    total_surfels = int(len(pts))
    corroborated_count = int(np.sum(cam_counts >= 2)) if len(cam_counts) else 0
    inv_surfel_voxel = 1.0 / surfel_voxel_m
    surfel_rgb_arr, visible_voxels = _voxel_colors_and_visibility(cam_world_points, vkeys, inv_surfel_voxel)
    surfel_ms = (time.perf_counter() - t_smap0) * 1000.0
    return (
        pts,
        support,
        cam_counts,
        vkeys,
        surfel_rgb_arr,
        visible_voxels,
        total_surfels,
        corroborated_count,
        surfel_ms,
        surfel_voxel_m,
        smap_max_voxels,
        smap_in_pts,
    )


def _evaluate_multicam_rig_observability(
    frames: Sequence[Any],
    world_from_cam_map: Mapping[int, np.ndarray],
    pts: np.ndarray,
    cam_counts: np.ndarray,
    visible_voxels: Mapping[str, np.ndarray],
    corroborated_count: int,
) -> dict[str, Any]:
    """Evaluate multi-camera rig 6-DoF Schur observability across corroborated landmarks."""
    rig_obs: dict[str, Any] = {
        "status": "not_observable",
        "rank": 0,
        "required_rank": 6,
        "min_translational_sv": None,
        "condition_number": None,
        "reason": "insufficient_landmarks_or_cameras",
        "detail": "Rig evaluation requires at least 8 voxels shared by two or more cameras.",
    }
    if corroborated_count >= 8 and len(visible_voxels) == len(frames):
        corr_mask = cam_counts >= 2
        lm_pts = pts[corr_mask]
        sel_idx = np.linspace(0, len(lm_pts) - 1, min(16, len(lm_pts)), dtype=int)
        landmarks_map = {int(i): lm_pts[j] for i, j in enumerate(sel_idx)}
        pose_lm_obs = [
            (cam_i, lm_i, 1.0)
            for cam_i, frame in enumerate(frames)
            for lm_i, seen in enumerate(visible_voxels[frame.camera_id][corr_mask][sel_idx]) if seen
        ]
        ax, ay, _, _ = build_se3_landmark_jacobians(
            world_from_camera_poses=world_from_cam_map,
            landmarks_world_m=landmarks_map,
            pose_landmark_observations=pose_lm_obs,
            prior_pose_ids=(0,),
        )
        reports = [
            evaluate_schur_observability_gate(
                pose_jacobian_ax=ax, landmark_jacobian_ay=ay,
                candidate_pose_index=i, required_pose_rank=6,
            )
            for i in range(1, len(frames))
        ]
        rep = min(reports, key=lambda report: (report.admitted, report.marginal_pose_rank))
        rig_obs = {
            "status": "observable" if rep.admitted else "not_observable",
            "rank": int(rep.marginal_pose_rank),
            "required_rank": 6,
            "min_translational_sv": round(float(rep.translational_min_singular_value), 5),
            "condition_number": round(float(rep.translational_condition_number), 2),
            "reason": str(rep.reason),
            "detail": f"Schur 6-DoF marginal rank={rep.marginal_pose_rank}/6 across {len(world_from_cam_map)} calibrated RGB-D cameras",
        }
    return rig_obs


def _integrate_support_plane_and_tabletop(
    *,
    planar: Any,
    frame_id: str,
    plane_hint: PlaneHint | None,
    fixed_plane_points: Sequence[np.ndarray],
    wrist_cam_ids: Sequence[str],
    fusion_policy: str,
    pts: np.ndarray,
    cam_counts: np.ndarray,
    cam_world_points: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    safe_obs_ns: int,
    obs_id: str,
    eff_clock_id: str,
    geom_epoch: int,
    geom_version_cursor: int,
    cached_identity_prior_gate: Any,
) -> tuple[str, np.ndarray, float, float, float | None, Any, PoseBundleItem, int, Any]:
    """Estimate/integrate persistent planar support surface and build the fixed_tabletop PoseBundleItem."""
    fixed_anchor_plane_z: float | None = None
    if plane_hint is not None:
        p_owner = plane_hint.owner_id
        p_norm = np.asarray(plane_hint.normal, dtype=np.float64)
        p_norm = p_norm / max(1e-9, float(np.linalg.norm(p_norm)))
        p_off = float(plane_hint.offset_m)
        p_rmse = float(plane_hint.rmse_m)
    else:
        p_owner = "tabletop"
        use_fixed_anchor = bool(fixed_plane_points and wrist_cam_ids and fusion_policy != "uniform")
        plane_src = np.vstack(fixed_plane_points) if use_fixed_anchor else pts
        est_z = _estimate_dominant_horizontal_plane_z(plane_src)
        if use_fixed_anchor and est_z is not None:
            fixed_anchor_plane_z = float(est_z)
        p_norm = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        p_off = -float(est_z) if est_z is not None else 0.0
        p_rmse = 0.004

    plane_z = -p_off / p_norm[2] if abs(p_norm[2]) > 0.5 else 0.0
    for cam_name, c_pts, c_rgb_u8, c_T in cam_world_points:
        dist_plane = np.abs(c_pts @ p_norm + p_off)
        p_mask = dist_plane <= 0.014
        p_count = int(np.sum(p_mask))
        if p_count >= 16:
            planar.integrate_points(
                c_pts[p_mask],
                c_rgb_u8[p_mask],
                plane_normal=p_norm,
                plane_offset_m=p_off,
                plane_support_count=p_count,
                plane_rmse_m=p_rmse,
                coordinate_frame=frame_id,
                timestamp_ns=safe_obs_ns,
                observation_id=f"{obs_id}:{cam_name}",
                camera_id=cam_name,
                frame_from_camera=c_T,
            )

    surf_snap = planar.snapshot(reference_timestamp_ns=safe_obs_ns)
    table_mask = (np.abs(pts @ p_norm + p_off) <= 0.014) if len(pts) else np.zeros((0,), dtype=bool)
    table_pts = pts[table_mask] if len(pts) else np.zeros((0, 3), dtype=np.float64)
    table_sup = np.maximum(1, cam_counts[table_mask].astype(np.int64)) if len(table_pts) else np.zeros((0,), dtype=np.int64)
    geom_version_cursor += 1
    table_surf = (
        ObjectSurface.from_points(
            "fixed_tabletop",
            GeometryRef("evidencescene-rgbd", geom_epoch, geom_version_cursor),
            (obs_id,),
            table_pts,
            table_sup,
        )
        if len(table_pts)
        else None
    )
    prior_gate = cached_identity_prior_gate
    if prior_gate is None:
        prior_gate = evaluate_schur_observability_gate(pose_jacobian_ax=np.eye(6), candidate_pose_index=0)
    table_pose_item = PoseBundleItem(
        entity_id="fixed_tabletop",
        scene_from_entity=np.eye(4, dtype=np.float64),
        frame_id=frame_id,
        gate=prior_gate,
        source_id="calibrated_scene_frame",
        observation_id=obs_id,
        sensor_clock_id=eff_clock_id,
        observation_ns=safe_obs_ns,
        geometry=table_surf,
        cause="observation",
        tangent=PoseTangent("entity_from_scene", "right"),
    )
    return (
        p_owner,
        p_norm,
        p_off,
        plane_z,
        fixed_anchor_plane_z,
        surf_snap,
        table_pose_item,
        geom_version_cursor,
        prior_gate,
    )


def _evaluate_dynamic_entity_hints(
    entity_hints: Sequence[EntityObservationHint],
    *,
    pts: np.ndarray,
    cam_counts: np.ndarray,
    surfel_rgb_arr: np.ndarray,
    plane_z: float,
    base_head: Any,
    published_xyz_snap: Mapping[str, tuple[float, float, float]],
    frame_id: str,
    obs_id: str,
    eff_clock_id: str,
    safe_obs_ns: int,
    geom_epoch: int,
    geom_version_cursor: int,
) -> tuple[list[PoseBundleItem], list[UnavailablePoseBundleItem], dict[str, tuple[float, float, float]], dict[str, dict[str, Any]], int]:
    """Evaluate point-to-plane SE(3) observability gating for explicit dynamic entity hints."""
    pose_items: list[PoseBundleItem] = []
    unavailable_items: list[UnavailablePoseBundleItem] = []
    staged_xyz: dict[str, tuple[float, float, float]] = {}
    staged_primitives: dict[str, dict[str, Any]] = {}

    for hint in entity_hints:
        eid = str(hint.entity_id)
        T_se = _normalize_se3(hint.scene_from_entity_4x4)
        pos = T_se[:3, 3]
        rot = T_se[:3, :3]
        shape = str(hint.shape_class or "box").lower()

        if len(pts):
            rel_w = pts - pos[None, :]
            r_xy = np.hypot(rel_w[:, 0], rel_w[:, 1])
            ent_mask = (
                (r_xy <= float(hint.crop_radius_xy_m))
                & (np.abs(rel_w[:, 2]) <= float(hint.crop_half_z_m))
                & (pts[:, 2] >= plane_z + 0.005)
            )
            ent_pts_w = pts[ent_mask]
            ent_sup = np.maximum(1, cam_counts[ent_mask].astype(np.int64))
            ent_rgb = surfel_rgb_arr[ent_mask] if len(surfel_rgb_arr) == len(pts) else None
        else:
            ent_pts_w = np.zeros((0, 3), dtype=np.float64)
            ent_sup = np.zeros((0,), dtype=np.int64)
            ent_rgb = None

        if len(ent_pts_w) < 4:
            if base_head.is_active(eid):
                unavailable_items.append(
                    UnavailablePoseBundleItem(
                        entity_id=eid,
                        source_id=hint.source_id,
                        observation_id=obs_id,
                        sensor_clock_id=eff_clock_id,
                        observation_ns=safe_obs_ns,
                        reason="insufficient_visible_surfels",
                    )
                )
            continue

        ent_pts_local = (ent_pts_w - pos[None, :]) @ rot
        inv_sigma = 1.0 / 0.004
        w_obs_v = np.sqrt(ent_sup.astype(np.float64)) * inv_sigma
        if shape == "cylinder":
            top_m = ent_pts_local[:, 2] >= 0.022
            nr = np.hypot(ent_pts_local[:, 0], ent_pts_local[:, 1])
            keep_j = top_m | (nr >= 1e-4)
            if int(np.sum(keep_j)) < 5:
                continue
            pl = ent_pts_local[keep_j]
            wo = w_obs_v[keep_j]
            tm = top_m[keep_j]
            nr_k = np.where(tm, 1.0, nr[keep_j])
            n_loc = np.zeros_like(pl)
            n_loc[tm, 2] = 1.0
            n_loc[~tm, 0] = pl[~tm, 0] / nr_k[~tm]
            n_loc[~tm, 1] = pl[~tm, 1] / nr_k[~tm]
        else:
            if len(ent_pts_local) < 5:
                continue
            pl = ent_pts_local
            wo = w_obs_v
            ax_idx = np.argmax(np.abs(pl), axis=1)
            n_loc = np.zeros_like(pl)
            row_arange = np.arange(len(pl))
            n_loc[row_arange, ax_idx] = np.where(pl[row_arange, ax_idx] >= 0.0, 1.0, -1.0)
        rot_rows = np.cross(pl, n_loc)
        A_ent = np.hstack([rot_rows, n_loc]) * wo[:, None]
        req_rank = 5 if shape == "cylinder" else 6
        gate = evaluate_schur_observability_gate(
            pose_jacobian_ax=A_ent,
            candidate_pose_index=0,
            required_pose_rank=req_rank,
        )
        if not gate.admitted:
            if base_head.is_active(eid):
                unavailable_items.append(
                    UnavailablePoseBundleItem(
                        entity_id=eid,
                        source_id=hint.source_id,
                        observation_id=obs_id,
                        sensor_clock_id=eff_clock_id,
                        observation_ns=safe_obs_ns,
                        reason=str(gate.reason),
                    )
                )
            continue

        prev_xyz = published_xyz_snap.get(eid)
        cur_xyz = (float(pos[0]), float(pos[1]), float(pos[2]))
        cause = "physical_motion" if (prev_xyz is not None and math.dist(prev_xyz, cur_xyz) > 0.005) else "observation"
        staged_xyz[eid] = cur_xyz

        mean_rgb = (
            [round(float(c), 3) for c in np.median(ent_rgb, axis=0).tolist()]
            if (ent_rgb is not None and len(ent_rgb))
            else [0.75, 0.78, 0.82]
        )
        if shape == "cylinder":
            r_loc = np.hypot(ent_pts_local[:, 0], ent_pts_local[:, 1])
            staged_primitives[eid] = {
                "shape": "cylinder",
                "radius_m": round(max(0.012, float(np.percentile(r_loc, 85))), 4),
                "z_min_m": round(float(np.percentile(ent_pts_local[:, 2], 5)), 4),
                "z_max_m": round(float(np.percentile(ent_pts_local[:, 2], 95)), 4),
                "mean_rgb": mean_rgb,
                "measured_points": int(len(ent_pts_local)),
            }
        else:
            p_lo = np.percentile(ent_pts_local, 5, axis=0)
            p_hi = np.percentile(ent_pts_local, 95, axis=0)
            staged_primitives[eid] = {
                "shape": "box",
                "min_m": [round(float(v), 4) for v in p_lo.tolist()],
                "max_m": [round(float(v), 4) for v in p_hi.tolist()],
                "mean_rgb": mean_rgb,
                "measured_points": int(len(ent_pts_local)),
            }

        geom_version_cursor += 1
        ent_surf = ObjectSurface.from_points(
            eid,
            GeometryRef("evidencescene-rgbd", geom_epoch, geom_version_cursor),
            (obs_id,),
            ent_pts_local,
            ent_sup,
        )
        pose_items.append(
            PoseBundleItem(
                entity_id=eid,
                scene_from_entity=T_se,
                frame_id=frame_id,
                gate=gate,
                source_id=hint.source_id,
                observation_id=obs_id,
                sensor_clock_id=eff_clock_id,
                observation_ns=safe_obs_ns,
                geometry=ent_surf,
                cause=cause,
                tangent=PoseTangent("scene_from_entity", "right"),
            )
        )

    return pose_items, unavailable_items, staged_xyz, staged_primitives, geom_version_cursor
