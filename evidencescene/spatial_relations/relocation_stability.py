"""Multi-cue relocation verification and receptacle stability certification mixin."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.geometry import (
    _points_in_polygon_and_edge_dist,
    _ray_segments_min_dist_to_capsule,
    _relocation_appearance_similarity,
    build_world_heightfield,
    compute_lab_signature,
    estimate_support_plane_z,
    lab_appearance_similarity,
)
from evidencescene.spatial_relations.types import (
    ReceptacleModel3D,
    ReceptacleStabilityVerdict,
    RelocationVerificationVerdict,
    ReobservationHint,
    WorkspaceRegion3D,
)
from evidencescene.spatial_state import RevisionConflict, SceneCursor


class RelocationStabilityMixin:
    """Mixin for pick-and-place relocation checks and settling/stability verification."""

    def _lookup_archived_region_baseline(
        self,
        region_id: str | None,
        target_cursor: SceneCursor | None,
        receptacle: ReceptacleModel3D | None,
    ) -> dict[str, Any] | None:
        """Resolve an observation-matched lightweight archived heightfield baseline for an evicted cursor (es-wk8)."""
        if region_id is None or target_cursor is None:
            return None
        rid = str(region_id)
        ep = int(target_cursor.epoch)
        rev = int(target_cursor.revision)
        archive = self._region_cursor_baselines
        exact = archive.get((rid, ep, rev))
        if exact is not None:
            return exact
        # Handle metadata-only cursors (e.g., bind_entity / register_receptacle) sharing an earlier RGB-D observation
        b_snap = self.store.snapshot_at(target_cursor)
        if b_snap is not None and b_snap.semantic_views:
            cand_keys = sorted(
                (k for k in archive.keys() if k[0] == rid and k[1] == ep and k[2] <= rev),
                key=lambda k: k[2],
                reverse=True,
            )
            for ck in cand_keys:
                entry = archive[ck]
                obs_ids = entry.get("observation_ids") or {}
                if obs_ids and all(
                    obs_ids.get(str(cid)) == str(sem.observation_id)
                    for cid, sem in b_snap.semantic_views.items()
                ):
                    return entry
        bhf_src = b_snap.region_baseline_heightfields if b_snap is not None else self._region_baseline_heightfields
        if (
            receptacle is not None
            and receptacle.baseline_cursor is not None
            and int(receptacle.baseline_cursor.epoch) == ep
            and int(receptacle.baseline_cursor.revision) == rev
            and rid in bhf_src
        ):
            bz_full, bo_full = bhf_src[rid]
            return {
                "z_m": np.asarray(bz_full, dtype=np.float32),
                "obs": np.asarray(bo_full, dtype=bool),
                "outer_bounds_xy_m": tuple(float(v) for v in receptacle.outer_bounds_xy_m),
                "pitch_m": 0.005,
                "entity_ids_in_cavity": (),
                "observation_ids": {},
                "cursor": receptacle.baseline_cursor,
            }
        return None

    @staticmethod
    def _sample_archived_heightfield(
        arch: Mapping[str, Any],
        *,
        hf_x0: float,
        hf_y0: float,
        nx: int,
        ny: int,
        pitch: float,
        floor_z: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resample a lightweight archived 5 mm baseline heightfield onto the target cavity grid."""
        before_z = np.full((nx, ny), floor_z, dtype=np.float64)
        before_obs = np.zeros((nx, ny), dtype=bool)
        bz_full = np.asarray(arch["z_m"], dtype=np.float64)
        bo_full = np.asarray(arch["obs"], dtype=bool)
        ox0_b, _, oy0_b, _ = arch["outer_bounds_xy_m"]
        p_b = float(arch.get("pitch_m", 0.005))
        if p_b <= 0.0 or bz_full.size == 0:
            return before_z, before_obs
        xs_q = hf_x0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch
        ys_q = hf_y0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch
        bi = np.floor((xs_q - float(ox0_b)) / p_b).astype(np.int64)
        bj = np.floor((ys_q - float(oy0_b)) / p_b).astype(np.int64)
        vi = (bi >= 0) & (bi < bz_full.shape[0])
        vj = (bj >= 0) & (bj < bz_full.shape[1])
        if np.any(vi) and np.any(vj):
            ii = np.flatnonzero(vi)
            jj = np.flatnonzero(vj)
            sub_z = bz_full[np.ix_(bi[ii], bj[jj])]
            sub_o = bo_full[np.ix_(bi[ii], bj[jj])]
            before_z[np.ix_(ii, jj)] = np.where(sub_o, sub_z, floor_z)
            before_obs[np.ix_(ii, jj)] = sub_o
        return before_z, before_obs

    def verify_relocation(
        self,
        entity_id: str,
        *,
        region_id: str | None = None,
        target_xyz_m: Sequence[float] | None = None,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | None = None,
        min_added_volume_cm3: float = 3.0,
        allow_cross_id_association: bool = True,
        robot_link_capsules_world: Sequence[Any] | None = None,
        use_merged_region_memory: bool = True,
    ) -> RelocationVerificationVerdict:
        """Verify entity relocation via whole-cavity 3D volumetric delta + cross-ID association.

        Supports pinned ``before_cursor`` comparison (evaluating against lightweight archived
        region baselines or failing closed with ``decision="unknown"`` if raw RGB-D was evicted),
        strips ``robot_link_capsules_world`` from before/after depth heightfields,
        and fails closed with ``decision="occluded_unknown"`` + ``reobservation_hint`` whenever
        the cavity interior is occluded without positive added volume.
        """
        after_rec = self._resolve_record(cursor)
        cur = after_rec.cursor if after_rec is not None else self.store.snapshot().cursor
        eid = str(entity_id)

        # Fail closed when passed a non-retained ephemeral substep cursor (e.g. track_step_fast(retain_frames=False))
        rt_ref = self._runtime
        b_ephem = bool(
            before_cursor is not None
            and rt_ref is not None
            and hasattr(rt_ref, "is_ephemeral_cursor")
            and rt_ref.is_ephemeral_cursor(before_cursor)
        )
        a_ephem = bool(
            rt_ref is not None
            and hasattr(rt_ref, "is_ephemeral_cursor")
            and rt_ref.is_ephemeral_cursor(cursor if cursor is not None else cur)
        )
        if b_ephem or a_ephem:
            b_cur_out = self._coerce_cursor(before_cursor) if before_cursor is not None else None
            return RelocationVerificationVerdict(
                decision="unavailable",
                entity_id=eid,
                region_id=region_id,
                added_volume_cm3=0.0,
                visible_cavity_fraction=0.0,
                matched_entity_id=None,
                matched_centroid_xyz_m=None,
                cross_id_associated=False,
                before_cursor=b_cur_out,
                scene_cursor=cur,
                supporting_observations=(),
                reason="ephemeral_substep_cursor_frames_not_retained",
                missing_evidence=("retained_rgbd_frames_for_cursor",),
                metrics={
                    "ephemeral_cursor_used": True,
                    "before_cursor_ephemeral": bool(b_ephem),
                    "after_cursor_ephemeral": bool(a_ephem),
                },
            )
        if after_rec is None or not after_rec.views:
            return RelocationVerificationVerdict(
                decision="unavailable",
                entity_id=eid,
                region_id=region_id,
                added_volume_cm3=0.0,
                visible_cavity_fraction=0.0,
                matched_entity_id=None,
                matched_centroid_xyz_m=None,
                cross_id_associated=False,
                before_cursor=None,
                scene_cursor=cur,
                supporting_observations=(),
                reason="no_calibrated_views_for_relocation_verification",
                missing_evidence=("calibrated_rgbd_views",),
            )

        active_cams = list(after_rec.views.keys())
        supporting = tuple(after_rec.supporting[c] for c in active_cams)
        self._verify_registered_depths(after_rec, active_cams)

        # Resolve receptacle / cavity bounds
        receptacle: ReceptacleModel3D | None = None
        if region_id is not None:
            receptacle = self.get_receptacle(str(region_id), snapshot=after_rec.snapshot)
            if receptacle is None:
                return RelocationVerificationVerdict(
                    decision="unavailable",
                    entity_id=eid,
                    region_id=str(region_id),
                    added_volume_cm3=0.0,
                    visible_cavity_fraction=0.0,
                    matched_entity_id=None,
                    matched_centroid_xyz_m=None,
                    cross_id_associated=False,
                    before_cursor=None,
                    scene_cursor=after_rec.cursor,
                    supporting_observations=supporting,
                    reason=f"region_or_receptacle_not_registered:{region_id}",
                    missing_evidence=(f"registered_region:{region_id}",),
                )

        if receptacle is not None:
            in_x0, in_x1, in_y0, in_y1 = receptacle.interior_bounds_xy_m
            floor_z = float(receptacle.floor_z_m)
            rim_z = float(receptacle.rim_z_m)
            cav_cx, cav_cy = receptacle.center_xy_m
        elif target_xyz_m is not None:
            tx, ty, tz = float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])
            in_x0, in_x1, in_y0, in_y1 = tx - 0.10, tx + 0.10, ty - 0.10, ty + 0.10
            floor_z = tz - 0.02
            rim_z = tz + 0.08
            cav_cx, cav_cy = tx, ty
        else:
            return RelocationVerificationVerdict(
                decision="unavailable",
                entity_id=eid,
                region_id=None,
                added_volume_cm3=0.0,
                visible_cavity_fraction=0.0,
                matched_entity_id=None,
                matched_centroid_xyz_m=None,
                cross_id_associated=False,
                before_cursor=None,
                scene_cursor=after_rec.cursor,
                supporting_observations=supporting,
                reason="verify_relocation_requires_region_id_or_target_xyz_m",
                missing_evidence=("region_id_or_target_xyz_m",),
            )

        # Resolve pinned/explicit before_cursor:
        # 1. Retained RGB-D record -> direct full-view comparison.
        # 2. Byte/count-evicted same-epoch cursor with archived lightweight baseline -> evaluate cleanly without crash.
        # 3. Byte/count-evicted same-epoch cursor with no archived baseline -> fail closed (`decision="unknown"`).
        resolved_before_cur: SceneCursor | None = None
        before_rec: _PublishedRevisionRecord | None = None
        archived_baseline: dict[str, Any] | None = None
        before_cursor_rgbd_evicted = False
        before_baseline_source = "floor_plane"
        if before_cursor is not None:
            b_cur = self._coerce_cursor(before_cursor)
            # Distinguish SceneStore snapshot eviction (RevisionConflict) from RGB-D byte eviction
            # (where the MVCC snapshot is still retained and archived baselines / fail-closed unknown apply).
            self._resolve_snapshot(b_cur)
            before_rec = self._resolve_record(b_cur)
            if before_rec is not None:
                resolved_before_cur = before_rec.cursor
                before_baseline_source = "retained_rgbd"
            else:
                before_cursor_rgbd_evicted = True
                archived_baseline = self._lookup_archived_region_baseline(region_id, b_cur, receptacle)
                if archived_baseline is not None:
                    resolved_before_cur = b_cur
                    before_baseline_source = "archived_region_heightfield"
                else:
                    return RelocationVerificationVerdict(
                        decision="unknown",
                        entity_id=eid,
                        region_id=region_id,
                        added_volume_cm3=0.0,
                        visible_cavity_fraction=0.0,
                        matched_entity_id=None,
                        matched_centroid_xyz_m=None,
                        cross_id_associated=False,
                        before_cursor=b_cur,
                        scene_cursor=after_rec.cursor,
                        supporting_observations=supporting,
                        reason="before_cursor_evicted",
                        missing_evidence=("before_cursor_rgbd",),
                        reobservation_hint=ReobservationHint(
                            missing_evidence=("before_cursor_rgbd",),
                            target_entity_id=eid,
                            region_id=region_id,
                            recommended_camera_role="mobile",
                            recommended_camera_id=self._select_mobile_camera_id(after_rec),
                            recommended_viewpoint_xyz_m=(cav_cx, cav_cy, rim_z + 0.32),
                            reason="Requested before_cursor RGB-D views were evicted from retention budget; register receptacle before action or pin milestone cursor.",
                        ),
                        metrics={
                            "before_cursor_evicted": True,
                            "before_cursor_rgbd_evicted": True,
                            "before_cursor_baseline_source": "none",
                            "before_cursor_revision": int(b_cur.revision),
                            "current_revision": int(after_rec.cursor.revision),
                        },
                    )
        elif receptacle is not None and receptacle.baseline_cursor is not None:
            try:
                before_rec = self._resolve_record(receptacle.baseline_cursor)
                if before_rec is not None:
                    resolved_before_cur = before_rec.cursor
                    before_baseline_source = "retained_rgbd"
                else:
                    before_cursor_rgbd_evicted = True
                    archived_baseline = self._lookup_archived_region_baseline(
                        region_id, receptacle.baseline_cursor, receptacle
                    )
                    if archived_baseline is not None:
                        resolved_before_cur = receptacle.baseline_cursor
                        before_baseline_source = "archived_region_heightfield"
            except RevisionConflict:
                before_rec = None

        has_interior_poly_v = bool(
            receptacle is not None
            and receptacle.interior_polygon_xy_m is not None
            and len(receptacle.interior_polygon_xy_m) >= 3
        )
        # Consistent perimeter tolerance for polygon cavities (matching AABB pad_xy & region_ops.py):
        # surface receptacles expand up to 1.2 cm around slightly inset rims; containers stay strictly inside outer walls.
        pad_vol_xy = 0.0
        if has_interior_poly_v and receptacle is not None:
            if receptacle.mode == "surface":
                pad_vol_xy = 0.012
            else:
                pad_vol_xy = min(0.010, max(0.004, 0.5 * float(receptacle.wall_thickness_m)))
        hf_x0, hf_x1, hf_y0, hf_y1 = (
            in_x0 - pad_vol_xy,
            in_x1 + pad_vol_xy,
            in_y0 - pad_vol_xy,
            in_y1 + pad_vol_xy,
        )
        if has_interior_poly_v and receptacle is not None and receptacle.mode == "container":
            ob_r = receptacle.outer_bounds_xy_m
            hf_x0 = max(hf_x0, float(ob_r[0]))
            hf_x1 = min(hf_x1, float(ob_r[1]))
            hf_y0 = max(hf_y0, float(ob_r[2]))
            hf_y1 = min(hf_y1, float(ob_r[3]))

        pitch = 0.005
        z_lo = floor_z - 0.025
        z_hi = max(rim_z + 0.14, floor_z + 0.22)
        after_z, after_obs = build_world_heightfield(
            list(after_rec.views.values()),
            bounds_xy_m=(hf_x0, hf_x1, hf_y0, hf_y1),
            z_min_m=z_lo,
            z_max_m=z_hi,
            pitch_m=pitch,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        nx, ny = after_z.shape

        if before_rec is not None and before_rec.views:
            before_z, before_obs = build_world_heightfield(
                list(before_rec.views.values()),
                bounds_xy_m=(hf_x0, hf_x1, hf_y0, hf_y1),
                z_min_m=z_lo,
                z_max_m=z_hi,
                pitch_m=pitch,
                robot_link_capsules_world=robot_link_capsules_world,
            )
        elif archived_baseline is not None:
            before_z, before_obs = self._sample_archived_heightfield(
                archived_baseline,
                hf_x0=hf_x0,
                hf_y0=hf_y0,
                nx=nx,
                ny=ny,
                pitch=pitch,
                floor_z=floor_z,
            )
        else:
            before_z = np.full((nx, ny), floor_z, dtype=np.float64)
            before_obs = np.zeros((nx, ny), dtype=bool)
            # Reuse cached baseline region heightfield when before_cursor views were evicted
            if region_id is not None and str(region_id) in after_rec.snapshot.region_baseline_heightfields and receptacle is not None:
                bz_full, bo_full = after_rec.snapshot.region_baseline_heightfields[str(region_id)]
                before_z, before_obs = self._sample_archived_heightfield(
                    {
                        "z_m": bz_full,
                        "obs": bo_full,
                        "outer_bounds_xy_m": receptacle.outer_bounds_xy_m,
                        "pitch_m": 0.005,
                    },
                    hf_x0=hf_x0,
                    hf_y0=hf_y0,
                    nx=nx,
                    ny=ny,
                    pitch=pitch,
                    floor_z=floor_z,
                )
                before_baseline_source = "cached_region_baseline_heightfield"

        gx_coords = hf_x0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch
        gy_coords = hf_y0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch
        gx, gy = np.meshgrid(gx_coords, gy_coords, indexing="ij")
        grid_xy = np.column_stack([gx.ravel(), gy.ravel()])

        vis_mask, cert_after = self._compute_cavity_visibility(
            after_rec.views,
            grid_xy,
            after_obs.ravel(),
            floor_z_m=floor_z,
        )
        used_after_mem: RegionInteriorMemory3D | None = None
        if receptacle is not None and use_merged_region_memory:
            # Never backfill pre-action (<= before_cursor) region memory into a post-action `after` cavity
            # that has lost live visibility / valid stereo depth; only newer post-before memory counts!
            allow_after_mem = True
            if resolved_before_cur is not None and after_rec.cursor.revision > resolved_before_cur.revision:
                cand_after_mem = self.get_region_interior_memory(receptacle.receptacle_id, target_cursor=after_rec.cursor)
                if cand_after_mem is not None and cand_after_mem.observation_cursor.revision <= resolved_before_cur.revision:
                    allow_after_mem = False
            if allow_after_mem:
                after_z, after_obs, vis_mask, cert_after, used_after_mem = self._merge_cavity_heightfield_with_memory(
                    receptacle.receptacle_id,
                    after_rec.cursor,
                    grid_xy,
                    after_z,
                    after_obs,
                    vis_mask,
                    cert_after,
                    use_merged_region_memory=True,
                )
            if before_rec is not None and before_rec.views:
                b_vis_mask, b_cert = self._compute_cavity_visibility(
                    before_rec.views,
                    grid_xy,
                    before_obs.ravel(),
                    floor_z_m=floor_z,
                )
                before_z, before_obs, _, _, _ = self._merge_cavity_heightfield_with_memory(
                    receptacle.receptacle_id,
                    before_rec.cursor,
                    grid_xy,
                    before_z,
                    before_obs,
                    b_vis_mask,
                    b_cert,
                    use_merged_region_memory=True,
                )
        if has_interior_poly_v and receptacle is not None:
            in_poly_flat_v, ed_poly_flat_v = _points_in_polygon_and_edge_dist(
                grid_xy,
                receptacle.interior_polygon_xy_m,  # type: ignore[arg-type]
            )
            poly_vol_flat_v = in_poly_flat_v | (ed_poly_flat_v <= pad_vol_xy)
            if (
                receptacle.mode == "container"
                and receptacle.outer_polygon_xy_m is not None
                and len(receptacle.outer_polygon_xy_m) >= 3
            ):
                in_outer_v, _ = _points_in_polygon_and_edge_dist(grid_xy, receptacle.outer_polygon_xy_m)
                poly_vol_flat_v = poly_vol_flat_v & in_outer_v
            in_poly_grid_v = poly_vol_flat_v.reshape(nx, ny)
            after_obs = after_obs & in_poly_grid_v
            before_obs = before_obs & in_poly_grid_v
            vis_frac = float(np.mean(vis_mask[in_poly_flat_v])) if np.any(in_poly_flat_v) else 0.0
            after_obs_frac = float(np.mean(after_obs[in_poly_flat_v.reshape(nx, ny)])) if np.any(in_poly_flat_v) else 0.0
        else:
            in_poly_grid_v = np.ones((nx, ny), dtype=bool)
            vis_frac = float(np.mean(vis_mask)) if len(vis_mask) > 0 else 0.0
            after_obs_frac = float(np.mean(after_obs)) if after_obs.size > 0 else 0.0

        has_before_baseline = (before_rec is not None and bool(before_rec.views)) or (archived_baseline is not None)
        if has_before_baseline:
            both_obs = after_obs & before_obs
            dz = np.maximum(0.0, np.where(both_obs, after_z, 0.0) - np.where(both_obs, before_z, 0.0))
            raw_pos = both_obs & (dz >= 0.008)
        else:
            ref_z = np.where(before_obs, before_z, floor_z)
            dz = np.maximum(0.0, np.where(after_obs, after_z, floor_z) - ref_z)
            raw_pos = after_obs & (dz >= 0.008)

        # Connected-component noise filter: keep added blobs >= 3 cells (0.75 cm^2)
        valid_delta = np.zeros_like(raw_pos)
        largest_blob_centroid: tuple[float, float, float] | None = None
        largest_blob_vol_cm3 = 0.0
        if np.any(raw_pos):
            labels, n_comp = ndimage.label(raw_pos)
            for cid_l in range(1, int(n_comp) + 1):
                comp = labels == cid_l
                cnt = int(np.sum(comp))
                if cnt < 3:
                    continue
                valid_delta |= comp
                vol_c = float(np.sum(dz[comp]) * (pitch * pitch) * 1e6)
                if vol_c > largest_blob_vol_cm3:
                    largest_blob_vol_cm3 = vol_c
                    ci, cj = np.where(comp)
                    largest_blob_centroid = (
                        round(float(np.mean(hf_x0 + (ci + 0.5) * pitch)), 5),
                        round(float(np.mean(hf_y0 + (cj + 0.5) * pitch)), 5),
                        round(float(np.mean(after_z[comp])), 5),
                    )

        added_volume_cm3 = float(np.sum(dz[valid_delta]) * (pitch * pitch) * 1e6) if np.any(valid_delta) else 0.0

        # Overhung cubby / shelf / cabinet roof peeling: if an overhead ceiling at >= rim_z - 0.025
        # dominates the top-down heightmap, also compare strictly inside [floor_z, rim_z - 0.018]
        # so near-field wrist views peering under the roof still verify interior added volume!
        if (
            added_volume_cm3 < float(min_added_volume_cm3)
            and receptacle is not None
            and receptacle.mode == "container"
            and (rim_z - floor_z) >= 0.045
            and np.any(after_obs)
            and float(np.mean(after_z[after_obs] >= (rim_z - 0.025))) >= 0.35
        ):
            z_hi_inner = rim_z - 0.018
            in_after_z, in_after_obs = build_world_heightfield(
                list(after_rec.views.values()),
                bounds_xy_m=(hf_x0, hf_x1, hf_y0, hf_y1),
                z_min_m=z_lo,
                z_max_m=z_hi_inner,
                pitch_m=pitch,
                robot_link_capsules_world=robot_link_capsules_world,
            )
            if before_rec is not None and before_rec.views:
                in_before_z, in_before_obs = build_world_heightfield(
                    list(before_rec.views.values()),
                    bounds_xy_m=(hf_x0, hf_x1, hf_y0, hf_y1),
                    z_min_m=z_lo,
                    z_max_m=z_hi_inner,
                    pitch_m=pitch,
                    robot_link_capsules_world=robot_link_capsules_world,
                )
            elif archived_baseline is not None:
                in_before_obs = before_obs & (before_z <= z_hi_inner)
                in_before_z = np.where(in_before_obs, before_z, floor_z)
            else:
                in_before_z = np.full((nx, ny), floor_z, dtype=np.float64)
                in_before_obs = np.zeros((nx, ny), dtype=bool)
            if has_interior_poly_v:
                in_after_obs = in_after_obs & in_poly_grid_v
                in_before_obs = in_before_obs & in_poly_grid_v
            if has_before_baseline:
                in_both_obs = in_after_obs & in_before_obs
                in_dz = np.maximum(0.0, np.where(in_both_obs, in_after_z, 0.0) - np.where(in_both_obs, in_before_z, 0.0))
                in_raw_pos = in_both_obs & (in_dz >= 0.008)
            else:
                in_ref_z = np.where(in_before_obs, in_before_z, floor_z)
                in_dz = np.maximum(0.0, np.where(in_after_obs, in_after_z, floor_z) - in_ref_z)
                in_raw_pos = in_after_obs & (in_dz >= 0.008)
            if np.any(in_raw_pos):
                in_valid = np.zeros_like(in_raw_pos)
                in_blob_ctr: tuple[float, float, float] | None = None
                in_blob_vol = 0.0
                in_labels, in_n = ndimage.label(in_raw_pos)
                for cid_i in range(1, int(in_n) + 1):
                    comp_i = in_labels == cid_i
                    if int(np.sum(comp_i)) < 3:
                        continue
                    in_valid |= comp_i
                    vc_i = float(np.sum(in_dz[comp_i]) * (pitch * pitch) * 1e6)
                    if vc_i > in_blob_vol:
                        in_blob_vol = vc_i
                        ci_i, cj_i = np.where(comp_i)
                        in_blob_ctr = (
                            round(float(np.mean(hf_x0 + (ci_i + 0.5) * pitch)), 5),
                            round(float(np.mean(hf_y0 + (cj_i + 0.5) * pitch)), 5),
                            round(float(np.mean(in_after_z[comp_i])), 5),
                        )
                in_vol_total = float(np.sum(in_dz[in_valid]) * (pitch * pitch) * 1e6) if np.any(in_valid) else 0.0
                if in_vol_total > added_volume_cm3:
                    added_volume_cm3 = in_vol_total
                    valid_delta = in_valid
                    largest_blob_centroid = in_blob_ctr
                    largest_blob_vol_cm3 = in_blob_vol

        # Check entity_states_3d inside cavity (exact ID first, then cross-ID association)
        pad_xy = 0.015

        def _xy_inside_cavity(px_m: float, py_m: float) -> bool:
            if has_interior_poly_v:
                in_p_c, ed_p_c = _points_in_polygon_and_edge_dist(
                    np.array([[float(px_m), float(py_m)]], dtype=np.float64),
                    receptacle.interior_polygon_xy_m,  # type: ignore[union-attr,arg-type]
                )
                return bool(in_p_c[0] or float(ed_p_c[0]) <= pad_xy)
            return (in_x0 - pad_xy) <= px_m <= (in_x1 + pad_xy) and (in_y0 - pad_xy) <= py_m <= (in_y1 + pad_xy)

        matched_eid: str | None = None
        matched_ctr: tuple[float, float, float] | None = None
        cross_id = False
        bound = after_rec.snapshot.bound_entities.get(eid)
        before_eids_in_cav: set[str] = set()
        if before_rec is not None:
            for b_eid, b_st in before_rec.snapshot.entity_states_3d.items():
                if hasattr(b_st, "obb") and b_st.obb is not None:
                    bc = b_st.obb.center_xyz_m
                    if _xy_inside_cavity(bc[0], bc[1]):
                        before_eids_in_cav.add(str(b_eid))
        elif archived_baseline is not None:
            before_eids_in_cav.update(str(e) for e in archived_baseline.get("entity_ids_in_cavity", ()))

        after_states = after_rec.snapshot.entity_states_3d
        if eid in after_states and hasattr(after_states[eid], "obb") and after_states[eid].obb is not None:
            st_e = after_states[eid]
            st_vis = str(getattr(st_e, "visibility", "visible")).lower()
            st_cur = getattr(st_e, "last_verified_cursor", None)
            fresh_at_after = (st_cur is None) or (int(getattr(st_cur, "revision", after_rec.cursor.revision)) >= int(after_rec.cursor.revision))
            ec = st_e.obb.center_xyz_m
            if (
                st_vis in ("verified", "partial", "visible")
                and fresh_at_after
                and vis_frac >= 0.35
                and _xy_inside_cavity(ec[0], ec[1])
                and ec[2] >= floor_z - 0.01
            ):
                matched_eid = eid
                matched_ctr = (round(float(ec[0]), 5), round(float(ec[1]), 5), round(float(ec[2]), 5))
                cross_id = False

        if matched_eid is None and allow_cross_id_association and (vis_frac >= 0.35 or added_volume_cm3 >= float(min_added_volume_cm3)):
            cav_dx = max(1e-3, in_x1 - in_x0)
            cav_dy = max(1e-3, in_y1 - in_y0)
            best_score = -1e9
            for cand_eid, cand_st in after_states.items():
                if str(cand_eid) == (receptacle.source_entity_id if receptacle is not None else None):
                    continue
                if not hasattr(cand_st, "obb") or cand_st.obb is None:
                    continue
                cc = cand_st.obb.center_xyz_m
                ext_c = cand_st.obb.extents_array()
                # Skip clusters spanning the container itself (e.g., unmasked bin walls)
                if max(float(ext_c[0]), float(ext_c[1])) >= 0.72 * max(cav_dx, cav_dy) and min(float(ext_c[0]), float(ext_c[1])) >= 0.72 * min(cav_dx, cav_dy):
                    continue
                if not (_xy_inside_cavity(cc[0], cc[1]) and cc[2] >= floor_z + 0.005):
                    continue
                is_new_in_cav = str(cand_eid) not in before_eids_in_cav
                if not is_new_in_cav and largest_blob_centroid is not None:
                    # Existing cluster inside cavity only matches if it sits right at the newly added delta blob
                    if float(np.hypot(cc[0] - largest_blob_centroid[0], cc[1] - largest_blob_centroid[1])) > 0.045:
                        continue
                sim = 0.5
                if bound is not None and hasattr(cand_st, "mean_lab") and hasattr(cand_st, "lab_hist"):
                    sim = _relocation_appearance_similarity(bound.mean_lab, bound.lab_hist, cand_st.mean_lab, cand_st.lab_hist)
                prox_bonus = 0.0
                if largest_blob_centroid is not None:
                    d_blob = float(np.hypot(cc[0] - largest_blob_centroid[0], cc[1] - largest_blob_centroid[1]))
                    prox_bonus = max(0.0, 0.25 - d_blob)
                sc = (1.0 if is_new_in_cav else 0.0) + sim + prox_bonus
                if sc > best_score and (is_new_in_cav or added_volume_cm3 >= float(min_added_volume_cm3)):
                    best_score = sc
                    matched_eid = str(cand_eid)
                    matched_ctr = (round(float(cc[0]), 5), round(float(cc[1]), 5), round(float(cc[2]), 5))
                    cross_id = (str(cand_eid) != eid)

            if matched_eid is None and largest_blob_centroid is not None and added_volume_cm3 >= float(min_added_volume_cm3):
                matched_ctr = largest_blob_centroid
                cross_id = True

        # Decision logic (fail-closed on occluded or depth-sparse/invalid interior without positive added volume!)
        reported_vis_frac = vis_frac
        if added_volume_cm3 >= float(min_added_volume_cm3):
            decision = "verified"
            reason = "whole_cavity_cross_id_volume_verified" if cross_id else "whole_cavity_volume_delta_verified"
            reobs = None
            missing: tuple[str, ...] = ()
        elif matched_eid == eid and matched_ctr is not None:
            decision = "verified"
            reason = "entity_id_verified_inside_cavity"
            reobs = None
            missing = ()
        elif vis_frac < 0.35 or after_obs_frac < 0.15:
            decision = "occluded_unknown"
            if after_obs_frac < 0.15:
                reported_vis_frac = min(vis_frac, after_obs_frac)
                reason = "cavity_interior_insufficient_valid_depth_evidence"
            else:
                reason = "cavity_interior_occluded_without_positive_added_volume"
            missing = (f"unoccluded_cavity_view:{region_id or eid}",)
            reobs = ReobservationHint(
                missing_evidence=missing,
                target_entity_id=eid,
                region_id=region_id,
                recommended_camera_role="mobile",
                recommended_camera_id=self._select_mobile_camera_id(after_rec),
                recommended_viewpoint_xyz_m=(cav_cx, cav_cy, rim_z + 0.32),
                reason="Cavity interior has insufficient valid depth observations or is occluded without positive volumetric evidence; re-observe from above before certifying relocation.",
            )
        else:
            decision = "not_present"
            reason = "no_positive_cavity_volume_or_entity_detected"
            reobs = None
            missing = ()

        return RelocationVerificationVerdict(
            decision=decision,
            entity_id=eid,
            region_id=region_id,
            added_volume_cm3=round(float(added_volume_cm3), 3),
            visible_cavity_fraction=round(float(reported_vis_frac), 4),
            matched_entity_id=matched_eid,
            matched_centroid_xyz_m=matched_ctr,
            cross_id_associated=bool(cross_id),
            before_cursor=resolved_before_cur,
            scene_cursor=after_rec.cursor,
            supporting_observations=supporting,
            reason=reason,
            missing_evidence=missing,
            reobservation_hint=reobs,
            metrics={
                "min_added_volume_cm3": float(min_added_volume_cm3),
                "added_cell_count": int(np.sum(valid_delta)),
                "largest_blob_volume_cm3": round(float(largest_blob_vol_cm3), 3),
                "visible_cavity_fraction": round(float(reported_vis_frac), 4),
                "observed_interior_fraction": round(float(after_obs_frac), 4),
                "robot_capsules_excluded": bool(robot_link_capsules_world),
                "has_interior_polygon": bool(has_interior_poly_v),
                "before_cursor_rgbd_evicted": bool(before_cursor_rgbd_evicted),
                "before_cursor_baseline_source": before_baseline_source,
            },
        )


    def verify_receptacle_stability(
        self,
        region_id: str | None = None,
        *,
        entity_id: str | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        mask_bool_hw: Any | None = None,
        camera_id: str | None = None,
        mask_hints: Sequence[Any] = (),
        displacement_threshold_m: float = 0.020,
        min_visible_envelope_fraction: float = 0.65,
        min_extent_consistency_ratio: float = 0.72,
        cursor: SceneCursor | None = None,
    ) -> ReceptacleStabilityVerdict:
        """Distinguish genuine rigid receptacle/entity displacement from robot-link occlusion or one-sided mask clipping.

        Combines:
        1. 3D camera-ray vs ``robot_link_capsules_world`` occlusion testing across the registered rigid 3D envelope;
        2. Foreground-depth occlusion testing against closer unmodeled occluders;
        3. Rigid-body XY extent-consistency and subset-truncation invariants (rejecting one-sided 2D mask clipping).

        Fails closed with ``decision="occluded"`` and ``displacement_xyz_m=None`` whenever robot links or one-sided
        clipping invalidate rigid-envelope displacement estimation (never emitting a spurious centroid shift).
        """
        from evidencescene.volumetric.clearance_field import (
            mask_points_in_world_capsules,
            normalize_world_capsules,
        )

        rec = self._resolve_record(cursor)
        cur = rec.cursor if rec is not None else self.store.snapshot().cursor
        rid_str = str(region_id) if region_id is not None else None
        eid_str = str(entity_id) if entity_id is not None else None

        if rec is None or not rec.views:
            return ReceptacleStabilityVerdict(
                decision="unavailable",
                region_id=rid_str,
                entity_id=eid_str,
                displacement_xyz_m=None,
                displacement_norm_m=None,
                visible_envelope_fraction=0.0,
                robot_occluded_fraction=0.0,
                extent_consistency_xy=None,
                scene_cursor=cur,
                supporting_observations=(),
                reason="no_calibrated_views_for_stability_verification",
                missing_evidence=("calibrated_rgbd_views",),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        self._verify_registered_depths(rec, active_cams)

        # 1. Resolve registered rigid reference envelope (ReceptacleModel3D or ObjectState3D/BoundEntity)
        ref_bounds: tuple[float, float, float, float] | None = None
        ref_poly: tuple[tuple[float, float], ...] | None = None
        ref_cx, ref_cy = 0.0, 0.0
        ref_z_lo, ref_z_hi = 0.0, 0.05
        ref_is_container = False

        if rid_str is not None:
            rec_model = self.get_receptacle(rid_str, snapshot=rec.snapshot)
            if rec_model is None:
                return ReceptacleStabilityVerdict(
                    decision="unavailable",
                    region_id=rid_str,
                    entity_id=eid_str,
                    displacement_xyz_m=None,
                    displacement_norm_m=None,
                    visible_envelope_fraction=0.0,
                    robot_occluded_fraction=0.0,
                    extent_consistency_xy=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    reason=f"region_or_receptacle_not_registered:{rid_str}",
                    missing_evidence=(f"registered_region:{rid_str}",),
                )
            ref_bounds = rec_model.outer_bounds_xy_m
            ref_poly = rec_model.outer_polygon_xy_m
            ref_cx, ref_cy = float(rec_model.center_xy_m[0]), float(rec_model.center_xy_m[1])
            ref_z_lo = float(rec_model.floor_z_m)
            ref_z_hi = float(rec_model.rim_z_m)
            ref_is_container = rec_model.mode == "container"
        elif eid_str is not None:
            st_e = rec.snapshot.entity_states_3d.get(eid_str)
            if st_e is not None and hasattr(st_e, "obb") and st_e.obb is not None:
                c_arr = st_e.obb.center_array()
                R_mat = st_e.obb.rotation_matrix()
                hx, hy, hz = 0.5 * st_e.obb.extents_array()
                corners = (
                    np.array(
                        [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                        dtype=np.float64,
                    )
                    @ R_mat.T
                    + c_arr[None, :]
                )
                ref_bounds = (
                    float(np.min(corners[:, 0])),
                    float(np.max(corners[:, 0])),
                    float(np.min(corners[:, 1])),
                    float(np.max(corners[:, 1])),
                )
                ref_cx, ref_cy = float(c_arr[0]), float(c_arr[1])
                ref_z_lo = float(np.min(corners[:, 2]))
                ref_z_hi = float(np.max(corners[:, 2]))
            elif eid_str in rec.snapshot.bound_entities:
                bnd = rec.snapshot.bound_entities[eid_str]
                if bnd.cluster is not None:
                    wb = bnd.cluster.world_bounds_m
                    ref_bounds = (float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]))
                    ref_cx = 0.5 * (ref_bounds[0] + ref_bounds[1])
                    ref_cy = 0.5 * (ref_bounds[2] + ref_bounds[3])
                    ref_z_lo, ref_z_hi = float(wb[4]), float(wb[5])

        if ref_bounds is None:
            return ReceptacleStabilityVerdict(
                decision="unavailable",
                region_id=rid_str,
                entity_id=eid_str,
                displacement_xyz_m=None,
                displacement_norm_m=None,
                visible_envelope_fraction=0.0,
                robot_occluded_fraction=0.0,
                extent_consistency_xy=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason="target_receptacle_or_entity_not_registered",
                missing_evidence=(f"registered_target:{rid_str or eid_str or 'none'}",),
            )

        ox0, ox1, oy0, oy1 = ref_bounds
        ref_dx = max(0.012, float(ox1 - ox0))
        ref_dy = max(0.012, float(oy1 - oy0))
        norm_caps = normalize_world_capsules(robot_link_capsules_world) if robot_link_capsules_world else ()

        # Resolve optional 2D mask inputs (and identify target mask camera(s))
        resolved_masks: list[tuple[str, np.ndarray]] = []
        if mask_bool_hw is not None:
            if camera_id is not None and str(camera_id).strip():
                cid_m = str(camera_id).strip()
            elif len(rec.views) == 1:
                cid_m = next(iter(rec.views.keys()))
            else:
                raise ValueError("camera_id is required with mask_bool_hw when multiple views exist")
            if cid_m not in rec.views:
                raise ValueError(f"Unknown camera_id {cid_m!r} for verify_receptacle_stability")
            m_arr = np.asarray(mask_bool_hw, dtype=bool)
            if m_arr.shape != rec.views[cid_m].depth_m.shape:
                raise ValueError(
                    f"mask_bool_hw shape {m_arr.shape} mismatches camera {cid_m!r} depth shape {rec.views[cid_m].depth_m.shape}"
                )
            resolved_masks.append((cid_m, m_arr))
        for mh in mask_hints or ():
            mh_cid = str(mh.get("camera_id") if isinstance(mh, Mapping) else getattr(mh, "camera_id", "")).strip()
            mh_mask = mh.get("mask_bool_hw") if isinstance(mh, Mapping) else getattr(mh, "mask_bool_hw", None)
            mh_bbox = mh.get("bbox_xyxy") if isinstance(mh, Mapping) else getattr(mh, "bbox_xyxy", None)
            if not mh_cid:
                if camera_id is not None and str(camera_id).strip():
                    mh_cid = str(camera_id).strip()
                elif len(rec.views) == 1:
                    mh_cid = next(iter(rec.views.keys()))
                else:
                    raise ValueError("mask_hints entries require camera_id when multiple views exist")
            if mh_cid not in rec.views:
                raise ValueError(f"Unknown camera_id {mh_cid!r} in verify_receptacle_stability mask_hints")
            v_h = rec.views[mh_cid]
            if mh_mask is not None:
                m_h = np.asarray(mh_mask, dtype=bool)
                if m_h.shape != v_h.depth_m.shape:
                    raise ValueError(
                        f"mask_hints mask shape {m_h.shape} mismatches camera {mh_cid!r} depth shape {v_h.depth_m.shape}"
                    )
                resolved_masks.append((mh_cid, m_h))
            elif mh_bbox is not None and len(mh_bbox) == 4:
                h_d, w_d = v_h.depth_m.shape
                x0_b = max(0, min(w_d - 1, int(round(float(mh_bbox[0])))))
                y0_b = max(0, min(h_d - 1, int(round(float(mh_bbox[1])))))
                x1_b = max(x0_b + 1, min(w_d, int(round(float(mh_bbox[2])))))
                y1_b = max(y0_b + 1, min(h_d, int(round(float(mh_bbox[3])))))
                m_b = np.zeros((h_d, w_d), dtype=bool)
                m_b[y0_b:y1_b, x0_b:x1_b] = True
                resolved_masks.append((mh_cid, m_b))

        # 2. 3D ray-vs-robot-capsule & foreground-depth occlusion audit across registered envelope
        xs_s = np.linspace(ox0 + 0.05 * ref_dx, ox1 - 0.05 * ref_dx, 11)
        ys_s = np.linspace(oy0 + 0.05 * ref_dy, oy1 - 0.05 * ref_dy, 11)
        gx_s, gy_s = np.meshgrid(xs_s, ys_s, indexing="ij")
        sample_xy = np.column_stack([gx_s.ravel(), gy_s.ravel()])
        if ref_poly is not None and len(ref_poly) >= 3:
            in_rp, _ = _points_in_polygon_and_edge_dist(sample_xy, ref_poly)
            if np.any(in_rp):
                sample_xy = sample_xy[in_rp]
        sample_pts_w = np.column_stack(
            [sample_xy[:, 0], sample_xy[:, 1], np.full(len(sample_xy), ref_z_hi, dtype=np.float64)]
        )
        n_ref = len(sample_pts_w)

        eval_cam_ids = (
            list(dict.fromkeys(cid_k for cid_k, _ in resolved_masks))
            if resolved_masks
            else ([str(camera_id)] if (camera_id is not None and str(camera_id) in rec.views) else active_cams)
        )
        any_cam_visible = np.zeros(n_ref, dtype=bool)
        all_cams_robot_blocked = np.ones(n_ref, dtype=bool)
        any_cam_robot_blocked = np.zeros(n_ref, dtype=bool)
        any_cam_in_fov = np.zeros(n_ref, dtype=bool)
        fg_blocked_all = np.ones(n_ref, dtype=bool)

        for cid_v in eval_cam_ids:
            view = rec.views[cid_v]
            opt = view.world_to_optical(sample_pts_w)
            zp = opt[:, 2]
            fx, fy, cx_k, cy_k = view.intrinsics_tuple
            in_front = np.isfinite(zp) & (zp > view.min_depth_m) & (zp < view.max_depth_m)
            u_p = np.rint(opt[:, 0] * fx / np.where(in_front, zp, 1.0) + cx_k).astype(np.intp)
            v_p = np.rint(opt[:, 1] * fy / np.where(in_front, zp, 1.0) + cy_k).astype(np.intp)
            h_i, w_i = view.depth_m.shape
            in_img = in_front & (u_p >= 0) & (u_p < w_i) & (v_p >= 0) & (v_p < h_i)
            any_cam_in_fov |= in_img

            rob_blk = np.zeros(n_ref, dtype=bool)
            if norm_caps:
                cam_o = np.asarray(view.camera_position_m, dtype=np.float64).reshape(3)
                for cap in norm_caps:
                    d_cap = _ray_segments_min_dist_to_capsule(
                        cam_o,
                        sample_pts_w,
                        np.asarray(cap.p0_local_m, dtype=np.float64),
                        np.asarray(cap.p1_local_m, dtype=np.float64),
                    )
                    rob_blk |= d_cap <= (float(cap.radius_m) + 0.012)
            any_cam_robot_blocked |= (in_img & rob_blk)
            all_cams_robot_blocked &= (~in_img) | rob_blk

            fg_blk = np.zeros(n_ref, dtype=bool)
            valid_px = np.zeros(n_ref, dtype=bool)
            if np.any(in_img):
                idx_v = np.flatnonzero(in_img)
                d_meas = view.depth_m[v_p[idx_v], u_p[idx_v]].astype(np.float64)
                eff_val = view.effective_valid_mask()[v_p[idx_v], u_p[idx_v]]
                valid_d = eff_val & np.isfinite(d_meas) & (d_meas >= view.min_depth_m) & (d_meas <= view.max_depth_m)
                closer = valid_d & (d_meas < (zp[idx_v] - 0.030))
                fg_blk[idx_v] = closer
                valid_px[idx_v] = valid_d
            fg_blocked_all &= (~in_img) | fg_blk

            vis_c = in_img & valid_px & (~rob_blk) & (~fg_blk)
            any_cam_visible |= vis_c

        robot_occ_frac = (
            float(np.mean(any_cam_robot_blocked))
            if resolved_masks
            else float(np.mean(any_cam_in_fov & all_cams_robot_blocked))
        )
        fg_occ_frac = float(np.mean(any_cam_in_fov & fg_blocked_all))
        vis_env_frac = float(np.mean(any_cam_visible))

        def _occluded_verdict(reason_str: str, ext_xy: tuple[float, float] | None, extra: dict[str, Any]) -> ReceptacleStabilityVerdict:
            return ReceptacleStabilityVerdict(
                decision="occluded",
                region_id=rid_str,
                entity_id=eid_str,
                displacement_xyz_m=None,
                displacement_norm_m=None,
                visible_envelope_fraction=round(vis_env_frac, 4),
                robot_occluded_fraction=round(robot_occ_frac, 4),
                extent_consistency_xy=ext_xy,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason=reason_str,
                missing_evidence=(f"unoccluded_target_envelope:{rid_str or eid_str}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"unoccluded_target_envelope:{rid_str or eid_str}",),
                    target_entity_id=eid_str,
                    region_id=rid_str,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(ref_cx, ref_cy, ref_z_hi + 0.35),
                    reason="Clear robot arm or re-observe unobstructed target envelope before certifying displacement.",
                ),
                metrics={
                    "robot_occluded_fraction": round(robot_occ_frac, 4),
                    "foreground_occluded_fraction": round(fg_occ_frac, 4),
                    "visible_envelope_fraction": round(vis_env_frac, 4),
                    "used_mask_observation": bool(resolved_masks),
                    **extra,
                },
            )

        # 3. Extract observed 3D envelope (mask path or pure RGB-D heightfield path, robot capsules stripped)
        obs_bounds: tuple[float, float, float, float] | None = None
        obs_z_top = ref_z_hi
        if resolved_masks:
            pts_chunks: list[np.ndarray] = []
            for cid_k, m_k in resolved_masks:
                ys_k, xs_k = np.nonzero(m_k)
                if len(ys_k) == 0:
                    continue
                v0_k, v1_k = int(ys_k.min()), int(ys_k.max()) + 1
                u0_k, u1_k = int(xs_k.min()), int(xs_k.max()) + 1
                p_k, _, _ = rec.views[cid_k].backproject_roi(
                    v0_k,
                    v1_k,
                    u0_k,
                    u1_k,
                    mask_roi=m_k[v0_k:v1_k, u0_k:u1_k],
                    stride=1,
                )
                if len(p_k) > 0:
                    pts_chunks.append(p_k)
            if not pts_chunks:
                return _occluded_verdict("target_mask_fully_occluded_or_no_valid_depth", None, {"observed_point_count": 0})
            obs_pts = np.vstack(pts_chunks)
            if norm_caps:
                in_rob = mask_points_in_world_capsules(obs_pts, norm_caps, pad_m=0.015)
                if np.any(in_rob):
                    obs_pts = obs_pts[~in_rob]
            if len(obs_pts) < 12:
                return _occluded_verdict(
                    "target_mask_fully_occluded_by_robot_links",
                    None,
                    {"observed_point_count": int(len(obs_pts))},
                )
            if ref_is_container:
                raised_m = obs_pts[:, 2] >= (ref_z_lo + 0.012)
                if int(np.sum(raised_m)) >= 12:
                    obs_pts = obs_pts[raised_m]
            obs_x0, obs_x1 = float(np.percentile(obs_pts[:, 0], 2.0)), float(np.percentile(obs_pts[:, 0], 98.0))
            obs_y0, obs_y1 = float(np.percentile(obs_pts[:, 1], 2.0)), float(np.percentile(obs_pts[:, 1], 98.0))
            obs_z_top = float(np.percentile(obs_pts[:, 2], 90.0))
            obs_bounds = (obs_x0, obs_x1, obs_y0, obs_y1)
        else:
            pad_s = 0.14
            pitch_s = 0.006
            sx0, sx1, sy0, sy1 = ox0 - pad_s, ox1 + pad_s, oy0 - pad_s, oy1 + pad_s
            zm_s, ob_s = build_world_heightfield(
                [rec.views[c] for c in eval_cam_ids],
                bounds_xy_m=(sx0, sx1, sy0, sy1),
                z_min_m=ref_z_lo - 0.03,
                z_max_m=ref_z_hi + 0.10,
                pitch_m=pitch_s,
                robot_link_capsules_world=norm_caps or None,
            )
            fg_thr = ref_z_lo + max(0.014, 0.30 * max(0.0, ref_z_hi - ref_z_lo))
            fg_m = ob_s & (zm_s >= fg_thr)
            if not np.any(fg_m):
                return _occluded_verdict("target_envelope_not_observed_in_depth", None, {"observed_cell_count": 0})
            grp_s = ndimage.binary_dilation(fg_m, iterations=1)
            lbl_s, n_s = ndimage.label(grp_s)
            best_comp_score = -1e9
            best_bounds: tuple[float, float, float, float] | None = None
            best_z_top = ref_z_hi
            for k_s in range(1, int(n_s) + 1):
                cm = (lbl_s == k_s) & fg_m
                ix_c, iy_c = np.where(cm)
                if len(ix_c) < 8:
                    continue
                wx_c = sx0 + (ix_c + 0.5) * pitch_s
                wy_c = sy0 + (iy_c + 0.5) * pitch_s
                cx0_k, cx1_k = float(wx_c.min()), float(wx_c.max())
                cy0_k, cy1_k = float(wy_c.min()), float(wy_c.max())
                # Must lie within plausible displacement neighborhood of registered target
                if cx1_k < ox0 - 0.12 or cx0_k > ox1 + 0.12 or cy1_k < oy0 - 0.12 or cy0_k > oy1 + 0.12:
                    continue
                cdx = max(pitch_s, cx1_k - cx0_k)
                cdy = max(pitch_s, cy1_k - cy0_k)
                size_sim = -abs(cdx - ref_dx) - abs(cdy - ref_dy)
                dist_c = math.hypot(0.5 * (cx0_k + cx1_k) - ref_cx, 0.5 * (cy0_k + cy1_k) - ref_cy)
                sc_k = size_sim - 0.5 * dist_c + 0.001 * min(len(ix_c), 200)
                if sc_k > best_comp_score:
                    best_comp_score = sc_k
                    best_bounds = (cx0_k, cx1_k, cy0_k, cy1_k)
                    best_z_top = float(np.percentile(zm_s[cm], 90.0))
            if best_bounds is None:
                return _occluded_verdict("target_envelope_not_observed_in_depth", None, {"observed_cell_count": 0})
            obs_bounds = best_bounds
            obs_z_top = best_z_top

        # 4. Rigid-body consistency & occlusion vs displacement verdict
        obs_x0, obs_x1, obs_y0, obs_y1 = obs_bounds
        obs_dx = max(0.004, obs_x1 - obs_x0)
        obs_dy = max(0.004, obs_y1 - obs_y0)
        obs_cx = 0.5 * (obs_x0 + obs_x1)
        obs_cy = 0.5 * (obs_y0 + obs_y1)
        x_ratio = obs_dx / ref_dx
        y_ratio = obs_dy / ref_dy
        area_ratio = (obs_dx * obs_dy) / max(ref_dx * ref_dy, 1e-6)
        ext_pair = (round(float(x_ratio), 4), round(float(y_ratio), 4))

        dx_c = obs_cx - ref_cx
        dy_c = obs_cy - ref_cy
        dz_c = obs_z_top - ref_z_hi
        disp_xy = math.hypot(dx_c, dy_c)
        disp_3d = math.sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c)

        ov_x = max(0.0, min(obs_x1, ox1) - max(obs_x0, ox0))
        ov_y = max(0.0, min(obs_y1, oy1) - max(obs_y0, oy0))
        obs_inside_ref_frac = (ov_x * ov_y) / max(obs_dx * obs_dy, 1e-6)

        min_ext_req = float(min_extent_consistency_ratio)
        span_truncated = (min(x_ratio, y_ratio) < min_ext_req) or (area_ratio < max(0.55, min_ext_req - 0.07))
        one_sided_subset_clip = span_truncated and (obs_inside_ref_frac >= 0.72)
        robot_blocking_target = (robot_occ_frac >= 0.12) or (vis_env_frac < float(min_visible_envelope_fraction))

        common_metrics = {
            "robot_occluded_fraction": round(robot_occ_frac, 4),
            "foreground_occluded_fraction": round(fg_occ_frac, 4),
            "visible_envelope_fraction": round(vis_env_frac, 4),
            "extent_consistency_xy": list(ext_pair),
            "area_consistency_ratio": round(float(area_ratio), 4),
            "obs_inside_reference_fraction": round(float(obs_inside_ref_frac), 4),
            "raw_centroid_shift_xy_m": round(float(disp_xy), 5),
            "observed_bounds_xy_m": [round(obs_x0, 5), round(obs_x1, 5), round(obs_y0, 5), round(obs_y1, 5)],
            "reference_bounds_xy_m": [round(ox0, 5), round(ox1, 5), round(oy0, 5), round(oy1, 5)],
            "used_mask_observation": bool(resolved_masks),
        }

        if robot_blocking_target and (
            span_truncated
            or disp_xy >= float(displacement_threshold_m)
            or vis_env_frac < float(min_visible_envelope_fraction)
        ):
            return _occluded_verdict(
                "robot_link_occlusion_prevents_rigid_displacement_certification",
                ext_pair,
                common_metrics,
            )

        if one_sided_subset_clip:
            return _occluded_verdict(
                "one_sided_mask_clipping_inconsistent_with_rigid_envelope",
                ext_pair,
                common_metrics,
            )

        if disp_xy >= float(displacement_threshold_m) and not span_truncated:
            if max(x_ratio, y_ratio) > 1.45:
                return _occluded_verdict(
                    "observed_envelope_merged_with_foreign_occluder",
                    ext_pair,
                    common_metrics,
                )
            return ReceptacleStabilityVerdict(
                decision="displaced",
                region_id=rid_str,
                entity_id=eid_str,
                displacement_xyz_m=(round(float(dx_c), 5), round(float(dy_c), 5), round(float(dz_c), 5)),
                displacement_norm_m=round(float(disp_3d), 5),
                visible_envelope_fraction=round(vis_env_frac, 4),
                robot_occluded_fraction=round(robot_occ_frac, 4),
                extent_consistency_xy=ext_pair,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason="rigid_envelope_displacement_verified",
                metrics=common_metrics,
            )

        if span_truncated:
            return _occluded_verdict(
                "partial_envelope_observation_below_consistency_ratio",
                ext_pair,
                common_metrics,
            )

        return ReceptacleStabilityVerdict(
            decision="stable",
            region_id=rid_str,
            entity_id=eid_str,
            displacement_xyz_m=(round(float(dx_c), 5), round(float(dy_c), 5), round(float(dz_c), 5)),
            displacement_norm_m=round(float(disp_3d), 5),
            visible_envelope_fraction=round(vis_env_frac, 4),
            robot_occluded_fraction=round(robot_occ_frac, 4),
            extent_consistency_xy=ext_pair,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            reason="registered_envelope_verified_stationary",
            metrics=common_metrics,
        )

