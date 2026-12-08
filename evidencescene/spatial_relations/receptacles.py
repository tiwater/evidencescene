"""Baseline, workspace-region, receptacle registration, and interior-memory retention mixin."""

from __future__ import annotations

from dataclasses import replace as _dc_replace
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.geometry import (
    _convex_hull_2d_ccw,
    _infer_entity_surface_z_m,
    _inward_inset_polygon_xy,
    _is_convex_ccw_polygon,
    _normalize_polygon_xy,
    _normalize_station_xyyaw,
    _points_in_polygon_and_edge_dist,
    _polygon_centroid_xy,
    _polygon_signed_area_xy,
    _stations_close,
    build_world_heightfield,
    estimate_support_plane_z,
    extract_surface_clusters,
    infer_workspace_bounds_xy,
    reconstruct_region_from_rgbd,
)
from evidencescene.spatial_relations.types import (
    BoundEntitySurface,
    ReceptacleModel3D,
    RegionInteriorMemory3D,
    SupportingObservation,
    WorkspaceRegion3D,
    _PublishedRevisionRecord,
    _is_auto_rim_mode,
    _normalize_receptacle_modes,
)
from evidencescene.spatial_state import EntityLifecycleRecord, SceneCursor


def _estimate_concentric_wall_peel_m(
    zs: np.ndarray,
    eds: np.ndarray,
    fl_z: float,
    rm_z: float,
    span_min: float,
    pitch: float,
    *,
    max_peel_cap: float,
    max_peel_frac: float,
    fallback_cap: float,
) -> float:
    w_thr = fl_z + max(0.015, 0.35 * max(0.0, rm_z - fl_z))
    max_peel = min(max_peel_cap, max_peel_frac * span_min)
    w_rings = 0
    for rk in range(max(1, int(math.floor(max_peel / pitch)))):
        r_sel = (eds >= rk * pitch) & (eds < (rk + 1) * pitch)
        if int(np.sum(r_sel)) < 3:
            continue
        if float(np.mean(zs[r_sel] >= w_thr)) >= 0.35:
            w_rings += 1
        else:
            break
    if w_rings > 0:
        return float(np.clip(w_rings * pitch + 0.004, 0.010, max_peel))
    return float(min(fallback_cap, 0.14 * span_min))


class ReceptacleRegistryMixin:
    """Mixin for baseline registration, workspace regions, receptacles, and interior memory fusion."""

    def get_region_interior_memory(
        self,
        region_id: str,
        target_cursor: SceneCursor | None = None,
        *,
        snapshot: Any | None = None,
    ) -> RegionInteriorMemory3D | None:
        """Resolve the valid ``RegionInteriorMemory3D`` for ``region_id`` at ``target_cursor``/``snapshot``."""
        rid = str(region_id)
        if snapshot is not None:
            snap = snapshot
        elif target_cursor is not None:
            snap = self.store.snapshot_at(self._coerce_cursor(target_cursor))
            if snap is None:
                return None
        else:
            snap = self.store.snapshot()
        mem = snap.region_interiors.get(rid)
        if mem is None:
            return None
        cur = target_cursor if target_cursor is not None else snap.cursor
        if mem.observation_cursor.epoch != cur.epoch or mem.observation_cursor.revision > cur.revision:
            return None
        if mem.max_age_revisions is not None and (int(cur.revision) - int(mem.observation_cursor.revision)) > int(mem.max_age_revisions):
            return None
        return mem


    def clear_region_interior_memory(
        self,
        region_id: str,
        *,
        expected_cursor: SceneCursor | None = None,
        _commit: bool = True,
    ) -> bool:
        """Clear persisted interior memory for ``region_id``. Returns True if any entry existed."""
        rid = str(region_id)
        head = self.store.snapshot()
        had = rid in head.region_interiors
        if had and _commit:
            base_cur = self._coerce_cursor(expected_cursor) if expected_cursor is not None else head.cursor
            self.store.commit_bundle(base_cur, remove_region_interior_ids=(rid,), cause="observation")
        return had


    def record_region_interior_memory(
        self,
        region_id: str,
        receptacle: ReceptacleModel3D,
        views_by_cam: Mapping[str, CalibratedCameraObservation],
        *,
        cursor: SceneCursor,
        observation_ns: int | None = None,
        replace: bool = False,
        max_age_revisions: int | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        interior_entity_ids: Sequence[str] = (),
        merged_voxel_count: int = 0,
        expected_cursor: SceneCursor | None = None,
        _commit: bool = True,
    ) -> tuple[RegionInteriorMemory3D, float, int, int]:
        """Fuse close-up calibrated views into ``RegionInteriorMemory3D`` for ``region_id``.

        Cells unobstructed in the incoming views overwrite/carve previous memory (occlusion-honest);
        cells occluded in the incoming views retain prior memory unless ``replace=True``.
        """
        rid = str(region_id)
        in_x0, in_x1, in_y0, in_y1 = receptacle.interior_bounds_xy_m
        floor_z = float(receptacle.floor_z_m)
        rim_z = float(receptacle.rim_z_m)
        pitch = 0.005
        z_lo = floor_z - 0.025
        z_hi = max(rim_z + 0.14, floor_z + 0.22)

        new_z, new_obs = build_world_heightfield(
            list(views_by_cam.values()),
            bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
            z_min_m=z_lo,
            z_max_m=z_hi,
            pitch_m=pitch,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        nx, ny = new_z.shape
        gx_coords = in_x0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch
        gy_coords = in_y0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch
        gx, gy = np.meshgrid(gx_coords, gy_coords, indexing="ij")
        grid_xy = np.column_stack([gx.ravel(), gy.ravel()])
        new_vis_flat, _ = self._compute_cavity_visibility(
            views_by_cam,
            grid_xy,
            new_obs.ravel(),
            floor_z_m=floor_z,
        )
        new_vis = new_vis_flat.reshape(nx, ny)

        head = self.store.snapshot()
        prev_snap = self.store.snapshot_at(cursor) or head
        prev_mem = None if replace else self.get_region_interior_memory(rid, target_cursor=cursor, snapshot=prev_snap)
        if (
            prev_mem is not None
            and prev_mem.zmax_grid.shape == (nx, ny)
            and tuple(prev_mem.interior_bounds_xy_m) == (in_x0, in_x1, in_y0, in_y1)
            and abs(float(prev_mem.pitch_m) - pitch) <= 1e-9
        ):
            # Live unobstructed incoming cells overwrite/carve; occluded cells preserve prior interior!
            merged_z = np.where(new_vis, new_z, prev_mem.zmax_grid)
            merged_obs = np.where(new_vis, new_obs, prev_mem.obs_mask)
            merged_views = {**prev_mem.views, **dict(views_by_cam)}
        else:
            merged_z = new_z.copy()
            merged_obs = new_obs.copy()
            merged_views = dict(views_by_cam)

        eff_cursor = (
            SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)
            if _commit
            else cursor
        )
        mem = RegionInteriorMemory3D(
            region_id=rid,
            interior_bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
            floor_z_m=floor_z,
            rim_z_m=rim_z,
            pitch_m=pitch,
            zmax_grid=merged_z,
            obs_mask=merged_obs,
            views=merged_views,
            observation_cursor=eff_cursor,
            observation_ns=observation_ns,
            max_age_revisions=int(max_age_revisions) if max_age_revisions is not None else None,
            interior_entity_ids=tuple(str(e) for e in interior_entity_ids),
            merged_voxel_count=int(merged_voxel_count),
        )
        if _commit:
            base_cur = self._coerce_cursor(expected_cursor) if expected_cursor is not None else head.cursor
            self.store.commit_bundle(base_cur, region_interiors={rid: mem}, cause="observation")

        total_cells = int(nx * ny)
        obs_cells = int(np.sum(merged_obs | new_vis))
        vis_frac = float(obs_cells) / float(max(1, total_cells))
        return mem, vis_frac, obs_cells, total_cells


    def _merge_cavity_heightfield_with_memory(
        self,
        region_id: str,
        target_cursor: SceneCursor,
        grid_xy: np.ndarray,
        live_z: np.ndarray,
        live_obs: np.ndarray,
        live_vis_flat: np.ndarray,
        live_cert: list[str | None],
        *,
        use_merged_region_memory: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str | None], RegionInteriorMemory3D | None]:
        """Occlusion-honest merge of live cavity heightfield with persistent ``RegionInteriorMemory3D``.

        Unobstructed live cells always take precedence (carving away removed objects when newly visible);
        only rim-occluded/unobserved live cells pull persisted interior memory.
        """
        if not use_merged_region_memory:
            return live_z, live_obs, live_vis_flat, live_cert, None
        mem = self.get_region_interior_memory(region_id, target_cursor=target_cursor)
        if mem is None or mem.obs_mask.size == 0:
            return live_z, live_obs, live_vis_flat, live_cert, None

        nx, ny = live_z.shape
        out_z = live_z.copy()
        out_obs = live_obs.copy()
        out_vis = live_vis_flat.copy()
        out_cert = list(live_cert)

        mx0, _, my0, _ = mem.interior_bounds_xy_m
        mp = float(mem.pitch_m)
        mnx, mny = mem.zmax_grid.shape
        occluded_idx = np.flatnonzero(~out_vis)
        if len(occluded_idx) == 0:
            return out_z, out_obs, out_vis, out_cert, mem

        pts_occ = grid_xy[occluded_idx]
        mi = np.floor((pts_occ[:, 0] - mx0) / mp).astype(int)
        mj = np.floor((pts_occ[:, 1] - my0) / mp).astype(int)
        in_m = (mi >= 0) & (mi < mnx) & (mj >= 0) & (mj < mny)
        if not np.any(in_m):
            return out_z, out_obs, out_vis, out_cert, mem

        sel_occ = occluded_idx[in_m]
        mi_s = mi[in_m]
        mj_s = mj[in_m]
        m_has = mem.obs_mask[mi_s, mj_s]
        if not np.any(m_has):
            return out_z, out_obs, out_vis, out_cert, mem

        fill_flat = sel_occ[m_has]
        fill_z = mem.zmax_grid[mi_s[m_has], mj_s[m_has]]
        out_z_flat = out_z.ravel()
        out_obs_flat = out_obs.ravel()
        out_z_flat[fill_flat] = fill_z
        out_obs_flat[fill_flat] = True
        out_vis[fill_flat] = True
        cert_tag = f"merged_region:{mem.region_id}"
        for fk in fill_flat.tolist():
            if out_cert[fk] is None:
                out_cert[fk] = cert_tag
        return out_z_flat.reshape(nx, ny), out_obs_flat.reshape(nx, ny), out_vis, out_cert, mem


    def find_merged_region_memory_for_point(
        self,
        point_xyz_m: Sequence[float],
        target_cursor: SceneCursor | None = None,
        *,
        live_views: Mapping[str, CalibratedCameraObservation] | None = None,
        snapshot: Any | None = None,
    ) -> RegionInteriorMemory3D | None:
        """Return valid ``RegionInteriorMemory3D`` enclosing ``point_xyz_m`` unless live rays observe it empty."""
        pt = np.asarray(point_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(pt).all():
            return None
        px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
        snap = snapshot if snapshot is not None else (
            self.store.snapshot_at(self._coerce_cursor(target_cursor)) if target_cursor is not None else self.store.snapshot()
        )
        if snap is None:
            return None
        cur = target_cursor if target_cursor is not None else snap.cursor
        for rid in snap.region_interiors.keys():
            mem = self.get_region_interior_memory(rid, target_cursor=cur, snapshot=snap)
            if mem is None or not mem.views:
                continue
            in_x0, in_x1, in_y0, in_y1 = mem.interior_bounds_xy_m
            pad = 0.015
            if not (
                (in_x0 - pad) <= px <= (in_x1 + pad)
                and (in_y0 - pad) <= py <= (in_y1 + pad)
                and (mem.floor_z_m - 0.02) <= pz <= (mem.rim_z_m + 0.14)
            ):
                continue
            # Epistemic honesty guard: if a live view directly observes empty air strictly behind `pt`,
            # do NOT revive stale merged interior memory!
            if live_views:
                probe = pt.reshape(1, 3)
                carved_empty = False
                for view in live_views.values():
                    opt = view.world_to_optical(probe)
                    zp = float(opt[0, 2])
                    if not (view.min_depth_m < zp < view.max_depth_m):
                        continue
                    fx, fy, cx, cy = view.intrinsics_tuple
                    u = int(round(float(opt[0, 0]) * fx / zp + cx))
                    v = int(round(float(opt[0, 1]) * fy / zp + cy))
                    h_img, w_img = view.depth_m.shape
                    if not (0 <= u < w_img and 0 <= v < h_img):
                        continue
                    if view.is_far_plane_free_pixel(u, v):
                        carved_empty = True
                        break
                    z_m = float(view.depth_m[v, u])
                    if not (np.isfinite(z_m) and view.min_depth_m <= z_m <= view.max_depth_m):
                        continue
                    if view.valid_mask is not None and not bool(view.valid_mask[v, u]):
                        continue
                    if view.exclude_mask is not None and bool(view.exclude_mask[v, u]):
                        continue
                    if z_m > zp + 0.025:
                        carved_empty = True
                        break
                if carved_empty:
                    continue
            return mem
        return None


    def augment_views_with_region_memory(
        self,
        views_list: list[CalibratedCameraObservation],
        seed_xyz_m: Sequence[float] | None,
        target_cursor: SceneCursor | None = None,
        *,
        live_views: Mapping[str, CalibratedCameraObservation] | None = None,
        use_merged_region_memory: bool = True,
    ) -> tuple[list[CalibratedCameraObservation], str | None]:
        """Append persisted close-up region views when ``seed_xyz_m`` sits inside a merged receptacle."""
        if not use_merged_region_memory or seed_xyz_m is None:
            return views_list, None
        mem = self.find_merged_region_memory_for_point(
            seed_xyz_m,
            target_cursor=target_cursor,
            live_views=live_views,
        )
        if mem is None or not mem.views:
            return views_list, None
        out = list(views_list)
        out.extend(mem.views.values())
        return out, mem.region_id


    def register_baseline(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        regions: Mapping[str, Mapping[str, Any]] | None = None,
        entity_bindings: Mapping[str, tuple[str, tuple[int, int]]] | None = None,
        reference_poses_xyz_m: Mapping[str, tuple[float, float, float]] | None = None,
        publication_ns_override: int | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
    ) -> SceneCursor:
        """Atomically publish baseline observations, regions, and bound entities in one ``revision + 1``."""
        prep = self._prepare_bundle(
            views,
            reference_poses_xyz_m=reference_poses_xyz_m,
            publication_ns_override=publication_ns_override,
            preserve_other_cameras=False,
            station_xyyaw=station_xyyaw,
        )
        head: SpatialSnapshot = prep["head"]
        next_cur: SceneCursor = prep["next_cursor"]
        prep_views: dict[str, CalibratedCameraObservation] = prep["views"]
        prep_supp: dict[str, SupportingObservation] = prep["supporting"]
        eff_station = prep["station_xyyaw"]

        staged_regions: dict[str, WorkspaceRegion3D] = {}
        staged_receptacles: dict[str, ReceptacleModel3D] = {}
        staged_bhf: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        staged_cb: dict[tuple[str, int, int], dict[str, Any]] = {}
        staged_bound: dict[str, BoundEntitySurface] = {}
        staged_ws_bounds = (
            self._explicit_workspace_bounds
            if self._explicit_workspace_bounds is not None
            else infer_workspace_bounds_xy(prep_views)
        )

        preview_rec = _PublishedRevisionRecord(
            cursor=next_cur,
            snapshot=head,
            views=prep_views,
            depth_mm=prep["depth_mm"],
            publication_ns=prep["publication_ns"],
            supporting=prep_supp,
            reference_poses_xyz_m=prep["reference_poses_xyz_m"],
            station_xyyaw=eff_station,
            updated_cameras=prep["updated_cameras"],
            camera_stations=prep["camera_stations"],
            verified_depth=prep["verified_depth"],
        )
        primary_cam = self._select_primary_camera(preview_rec)
        if regions:
            for region_id, spec in regions.items():
                if "geometry" in spec and isinstance(spec["geometry"], WorkspaceRegion3D):
                    geom = spec["geometry"]
                else:
                    cam_id = spec.get("camera_id")
                    if cam_id is None or cam_id not in prep_views:
                        cam_id = primary_cam
                    geom = reconstruct_region_from_rgbd(
                        prep_views[cam_id],
                        prep_supp[cam_id],
                        region_id=str(region_id),
                        mode=str(spec.get("mode", "concave_container")),
                        seed_world_xyz=spec.get("seed_world_xyz"),
                        seed_pixel_uv=spec.get("seed_pixel_uv"),
                        workspace_bounds_xy_m=staged_ws_bounds,
                        wall_inset_m=float(spec.get("wall_inset_m", 0.025)),
                    )
                if geom is not None:
                    rid_k = str(region_id)
                    staged_regions[rid_k] = geom
                    staged_receptacles[rid_k] = self._receptacle_from_workspace_region(geom, baseline_cursor=next_cur)
                    bz_reg, bo_reg = build_world_heightfield(
                        list(prep_views.values()),
                        bounds_xy_m=geom.outer_bounds_xy_m,
                        z_min_m=min(geom.support_plane_z_m, geom.floor_z_m) - 0.05,
                        z_max_m=max(geom.rim_z_m + 0.14, geom.floor_z_m + 0.22),
                        pitch_m=0.005,
                    )
                    staged_bhf[rid_k] = (bz_reg, bo_reg)
                    bz_f32 = np.asarray(bz_reg, dtype=np.float32)
                    bo_b = np.asarray(bo_reg, dtype=bool)
                    bz_f32.setflags(write=False)
                    bo_b.setflags(write=False)
                    staged_cb[(rid_k, int(next_cur.epoch), int(next_cur.revision))] = {
                        "z_m": bz_f32,
                        "obs": bo_b,
                        "outer_bounds_xy_m": tuple(float(v) for v in geom.outer_bounds_xy_m),
                        "pitch_m": 0.005,
                        "entity_ids_in_cavity": (),
                        "observation_ids": {str(cid): str(getattr(v, "observation_id", "")) for cid, v in prep_views.items()},
                        "cursor": next_cur,
                    }

        first_region = next(iter(staged_regions.values()), None)
        support_z = (
            first_region.support_plane_z_m
            if first_region is not None
            else estimate_support_plane_z(
                prep_views[primary_cam].depth_to_world()[prep_views[primary_cam].effective_valid_mask()],
                workspace_xy=staged_ws_bounds,
                open_backdrop=bool(getattr(prep_views[primary_cam], "far_plane_is_free_space", False)),
            )
        )
        staged_clusters = extract_surface_clusters(
            prep_views[primary_cam],
            support_plane_z_m=support_z,
            workspace_bounds_xy_m=staged_ws_bounds,
            exclude_xy_bounds=first_region.outer_bounds_xy_m if first_region is not None else None,
        )

        init_lifecycles: dict[str, EntityLifecycleRecord] = {}
        if entity_bindings:
            prev_clusters_ref = self._baseline_clusters
            self._baseline_clusters = staged_clusters
            try:
                for entity_id, (cam_id, pixel_uv) in entity_bindings.items():
                    bound = self._build_bound_entity_from_views(entity_id, cam_id, pixel_uv, prep_views, prep_supp)
                    if bound is None:
                        continue
                    staged_bound[bound.entity_id] = bound
                    init_lifecycles[bound.entity_id] = EntityLifecycleRecord(
                        entity_id=bound.entity_id,
                        state="in_fov_verified",
                        world_xyz_m=bound.world_xyz_m,
                        last_verified_cursor=next_cur,
                        last_station_xyyaw=eff_station,
                        age_revisions=0,
                        fov_status="in_fov",
                        observing_camera_id=cam_id,
                        reason="entity_bound_in_fov",
                        metrics={"pixel_uv": [bound.pixel_uv[0], bound.pixel_uv[1]], "displacement_m": 0.0},
                    )
            finally:
                self._baseline_clusters = prev_clusters_ref

        # Single atomic SceneStore commit (`revision + 1`) publishing all regions, receptacles, heightfields & bindings!
        snap = self.store.commit_bundle(
            head.cursor,
            semantic_views=prep["sem_obs_list"],
            entity_lifecycles=init_lifecycles,
            replace_entity_lifecycles=True,
            clear_affordance_anchors=True,
            station_xyyaw=eff_station,
            regions=staged_regions,
            replace_regions=True,
            receptacles=staged_receptacles,
            replace_receptacles=True,
            region_baseline_heightfields=staged_bhf,
            replace_region_baseline_heightfields=True,
            replace_region_interiors=True,
            bound_entities=staged_bound,
            replace_bound_entities=True,
            cause="observation",
        )
        self._region_cursor_baselines.clear()
        self._region_cursor_baselines.update(staged_cb)
        self._workspace_bounds_xy_m = staged_ws_bounds
        self._baseline_clusters = staged_clusters
        self._publish_retained_views(snap, prep, is_baseline=True)
        return snap.cursor


    def _receptacle_from_workspace_region(
        self,
        region: WorkspaceRegion3D,
        *,
        mode_override: str | None = None,
        wall_peel_m: float | None = None,
        baseline_cursor: SceneCursor | None = None,
        source_entity_id: str | None = None,
        views: Sequence[CalibratedCameraObservation] = (),
        preserve_floor_z: bool = False,
        preserve_rim_z: bool = False,
    ) -> ReceptacleModel3D:
        rec_mode, _ = _normalize_receptacle_modes(mode_override if mode_override is not None else region.mode)
        ox0, ox1, oy0, oy1 = (float(v) for v in region.outer_bounds_xy_m)
        ix0, ix1, iy0, iy1 = (float(v) for v in region.interior_bounds_xy_m)
        dx = max(1e-3, ox1 - ox0)
        dy = max(1e-3, oy1 - oy0)
        floor_z = float(region.floor_z_m)
        rim_z = float(region.rim_z_m)
        sup_z = float(region.support_plane_z_m)
        peel = 0.0
        auto_peeled = False

        if rec_mode == "container":
            if wall_peel_m is not None:
                peel = float(np.clip(float(wall_peel_m), 0.0, 0.35 * min(dx, dy)))
                ix0, ix1 = ox0 + peel, ox1 - peel
                iy0, iy1 = oy0 + peel, oy1 - peel
            elif abs(ix0 - ox0) < 1e-4 and abs(ix1 - ox1) < 1e-4 and abs(iy0 - oy0) < 1e-4 and abs(iy1 - oy1) < 1e-4:
                # Auto-peel outer container walls from calibrated RGB-D heightfield when caller provided outer bounds only
                if views:
                    pitch = 0.005
                    z_min_auto = min(sup_z, floor_z) - 0.05 if preserve_floor_z else min(sup_z - 0.65, floor_z - 0.05)
                    zmax, obs = build_world_heightfield(
                        views,
                        bounds_xy_m=(ox0, ox1, oy0, oy1),
                        z_min_m=z_min_auto,
                        z_max_m=max(rim_z, floor_z, sup_z) + 0.16,
                        pitch_m=pitch,
                    )
                    if obs.any():
                        nx, ny = zmax.shape
                        cx0_i, cx1_i = max(1, nx // 4), max(2, (3 * nx) // 4)
                        cy0_i, cy1_i = max(1, ny // 4), max(2, (3 * ny) // 4)
                        core_obs = obs[cx0_i:cx1_i, cy0_i:cy1_i]
                        if core_obs.any() and not preserve_floor_z:
                            floor_z = float(np.percentile(zmax[cx0_i:cx1_i, cy0_i:cy1_i][core_obs], 15))
                        perim_mask = obs.copy()
                        perim_mask[cx0_i:cx1_i, cy0_i:cy1_i] = False
                        if perim_mask.any() and not preserve_rim_z:
                            rim_est = float(np.percentile(zmax[perim_mask], 90))
                            if rim_est > floor_z + 0.012:
                                rim_z = max(rim_z, rim_est)
                        if not preserve_rim_z and floor_z < sup_z - 0.005:
                            rim_z = max(rim_z, sup_z)
                        wall_thr = floor_z + max(0.015, 0.35 * max(0.0, rim_z - floor_z))
                        wall_mask = obs & (zmax >= wall_thr)
                        insets: list[float] = []
                        max_peel = min(0.045, 0.24 * min(dx, dy))
                        max_cells = max(1, int(math.floor(max_peel / pitch)))
                        for side_slice in (
                            [wall_mask[k, :].mean() for k in range(min(max_cells, nx))],
                            [wall_mask[nx - 1 - k, :].mean() for k in range(min(max_cells, nx))],
                            [wall_mask[:, k].mean() for k in range(min(max_cells, ny))],
                            [wall_mask[:, ny - 1 - k].mean() for k in range(min(max_cells, ny))],
                        ):
                            w_cells = 0
                            for frac in side_slice:
                                if frac >= 0.30:
                                    w_cells += 1
                                else:
                                    break
                            if w_cells > 0:
                                insets.append(w_cells * pitch + 0.004)
                        peel = float(np.clip(np.median(insets) if insets else min(0.018, 0.14 * min(dx, dy)), 0.010, max_peel))
                        auto_peeled = True
                    else:
                        peel = float(min(0.018, 0.14 * min(dx, dy)))
                else:
                    peel = float(min(0.018, 0.14 * min(dx, dy)))
                ix0, ix1 = ox0 + peel, ox1 - peel
                iy0, iy1 = oy0 + peel, oy1 - peel
            else:
                peel = float(max(0.0, 0.25 * ((ix0 - ox0) + (ox1 - ix1) + (iy0 - oy0) + (oy1 - iy1))))
        else:
            if wall_peel_m is not None and float(wall_peel_m) > 0.0:
                peel = float(np.clip(float(wall_peel_m), 0.0, 0.30 * min(dx, dy)))
                ix0, ix1 = ox0 + peel, ox1 - peel
                iy0, iy1 = oy0 + peel, oy1 - peel

        if ix1 - ix0 < 0.012:
            mid_x = 0.5 * (ox0 + ox1)
            ix0, ix1 = mid_x - 0.006, mid_x + 0.006
        if iy1 - iy0 < 0.012:
            mid_y = 0.5 * (oy0 + oy1)
            iy0, iy1 = mid_y - 0.006, mid_y + 0.006

        cavity_h = max(0.0, rim_z - floor_z)
        return ReceptacleModel3D(
            receptacle_id=str(region.region_id),
            mode=rec_mode,
            outer_bounds_xy_m=(ox0, ox1, oy0, oy1),
            interior_bounds_xy_m=(float(ix0), float(ix1), float(iy0), float(iy1)),
            center_xy_m=(0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)),
            wall_thickness_m=round(float(peel), 5),
            floor_z_m=round(float(floor_z), 5),
            rim_z_m=round(float(rim_z), 5),
            support_plane_z_m=round(float(sup_z), 5),
            cavity_height_m=round(float(cavity_h), 5),
            open_top=True,
            baseline_cursor=baseline_cursor,
            source_entity_id=source_entity_id,
            metrics={"auto_peeled": auto_peeled},
        )


    def get_receptacle(
        self, receptacle_id: str, *, cursor: SceneCursor | None = None, snapshot: Any | None = None
    ) -> ReceptacleModel3D | None:
        """Return a registered ReceptacleModel3D at ``snapshot``/``cursor``, or lazily synthesize from a region."""
        rid = str(receptacle_id)
        snap = snapshot if snapshot is not None else (
            self.store.snapshot_at(self._coerce_cursor(cursor)) if cursor is not None else self.store.snapshot()
        )
        if snap is None:
            return None
        rec_model = snap.receptacles.get(rid)
        if rec_model is not None:
            return rec_model
        reg = snap.regions.get(rid)
        return self._receptacle_from_workspace_region(reg, baseline_cursor=self.store.baseline_cursor()) if reg is not None else None

    def register_region(
        self,
        region: WorkspaceRegion3D,
        *,
        mode: str | None = None,
        wall_peel_m: float | None = None,
        cursor: SceneCursor | None = None,
        preserve_floor_z: bool = False,
        preserve_rim_z: bool = False,
        expected_cursor: SceneCursor | None = None,
        _commit: bool = True,
        _return_staged: bool = False,
    ) -> Any:
        """Register or update an explicit 3D region, sync its first-class ReceptacleModel3D, and capture baseline heightfield."""
        rec = self._resolve_record(cursor)
        views_list = list(rec.views.values()) if rec is not None else []
        rec_mode, ws_mode = _normalize_receptacle_modes(mode if mode is not None else region.mode)
        head = self.store.snapshot()
        receptacle = self._receptacle_from_workspace_region(
            region, mode_override=rec_mode, wall_peel_m=wall_peel_m,
            baseline_cursor=rec.cursor if rec is not None else head.cursor,
            views=views_list, preserve_floor_z=preserve_floor_z, preserve_rim_z=preserve_rim_z,
        )
        synced_region = WorkspaceRegion3D(
            region_id=str(region.region_id), mode=ws_mode, support_plane_z_m=receptacle.support_plane_z_m,
            floor_z_m=receptacle.floor_z_m, rim_z_m=receptacle.rim_z_m,
            outer_bounds_xy_m=receptacle.outer_bounds_xy_m, interior_bounds_xy_m=receptacle.interior_bounds_xy_m,
            center_xy_m=receptacle.center_xy_m, source_observation=region.source_observation,
        )
        bhf_upd: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        if rec is not None:
            bz_reg, bo_reg = build_world_heightfield(
                views_list, bounds_xy_m=synced_region.outer_bounds_xy_m,
                z_min_m=min(synced_region.support_plane_z_m, synced_region.floor_z_m) - 0.05,
                z_max_m=max(synced_region.rim_z_m + 0.14, synced_region.floor_z_m + 0.22), pitch_m=0.005,
            )
            bhf_upd = {synced_region.region_id: (bz_reg, bo_reg)}
            in_x0, in_x1, in_y0, in_y1 = synced_region.interior_bounds_xy_m
            eids_in_cav = [
                str(b_eid) for b_eid, b_st in rec.snapshot.entity_states_3d.items()
                if hasattr(b_st, "obb") and b_st.obb is not None
                and (in_x0 - 0.015) <= float(b_st.obb.center_xyz_m[0]) <= (in_x1 + 0.015)
                and (in_y0 - 0.015) <= float(b_st.obb.center_xyz_m[1]) <= (in_y1 + 0.015)
            ]
            bz_f32, bo_b = np.asarray(bz_reg, dtype=np.float32), np.asarray(bo_reg, dtype=bool)
            bz_f32.setflags(write=False)
            bo_b.setflags(write=False)
            self._region_cursor_baselines[(synced_region.region_id, int(rec.cursor.epoch), int(rec.cursor.revision))] = {
                "z_m": bz_f32, "obs": bo_b, "outer_bounds_xy_m": tuple(float(v) for v in synced_region.outer_bounds_xy_m),
                "pitch_m": 0.005, "entity_ids_in_cavity": tuple(eids_in_cav),
                "observation_ids": {str(cid): str(getattr(v, "observation_id", "")) for cid, v in rec.views.items()},
                "cursor": rec.cursor,
            }
            if len(self._region_cursor_baselines) > 256:
                for drop_k in sorted(self._region_cursor_baselines.keys(), key=lambda k: (k[1], k[2], k[0]))[: len(self._region_cursor_baselines) - 256]:
                    self._region_cursor_baselines.pop(drop_k, None)
        if _commit:
            base_cur = self._coerce_cursor(expected_cursor) if expected_cursor is not None else head.cursor
            self.store.commit_bundle(
                base_cur, regions={synced_region.region_id: synced_region},
                receptacles={synced_region.region_id: receptacle},
                region_baseline_heightfields=bhf_upd, cause="observation",
            )
        return (receptacle, synced_region, bhf_upd) if _return_staged else receptacle


    def register_receptacle(
        self,
        receptacle_id: str,
        *,
        mode: str = "container",
        bounds_xy_m: Sequence[float] | None = None,
        center_world_xyz_m: Sequence[float] | None = None,
        half_extents_xy_m: Sequence[float] | None = None,
        floor_z_m: float | None = None,
        rim_z_m: float | None = None,
        support_plane_z_m: float | None = None,
        entity_id: str | None = None,
        seed_world_xyz_m: Sequence[float] | None = None,
        wall_peel_m: float | None = None,
        cursor: SceneCursor | None = None,
        mask_bool_hw: Any | None = None,
        camera_id: str | None = None,
        mask_hints: Sequence[Any] = (),
        polygon_xy_m: Sequence[Sequence[float]] | None = None,
        union_with_bounds: bool = False,
        expand_footprint: bool = False,
        expected_cursor: SceneCursor | None = None,
    ) -> ReceptacleModel3D:
        """Register a first-class 3D container or surface receptacle with auto wall-peeling and MVCC sync.

        Supports axis-aligned bounds/center, entity OBB, seed reconstruction, explicit 2D world polygons
        (``polygon_xy_m``), and exact 2D calibrated pixel masks (``mask_bool_hw`` + ``camera_id`` or
        ``mask_hints``) with morphological hole-closing (``binary_fill_holes``), opt-in union with
        explicit rectangular bounds (``union_with_bounds=True``; default ``False`` so circular plates/pans
        do not inflate into circumscribing squares), and monotonic footprint expansion across frames
        (``expand_footprint=True``) so frame-0 occluding objects never carve or shrink the cavity.
        """
        rec = self._resolve_record(cursor)
        head_snap = self.store.snapshot()
        snap_src = rec.snapshot if rec is not None else head_snap
        cur = rec.cursor if rec is not None else head_snap.cursor
        views_list = list(rec.views.values()) if rec is not None else []
        raw_mode_norm = str(mode or "container").strip().lower()
        auto_rim_mode = _is_auto_rim_mode(raw_mode_norm)
        rec_mode, ws_mode = _normalize_receptacle_modes(raw_mode_norm)
        prev_receptacle = snap_src.receptacles.get(str(receptacle_id))

        outer_xy: tuple[float, float, float, float] | None = None
        outer_poly_xy: tuple[tuple[float, float], ...] | None = None
        inferred_floor = floor_z_m
        inferred_rim = rim_z_m
        inferred_sup = support_plane_z_m
        poly_peel_est: float | None = None
        fit_source = "bounds"
        holes_filled_pixels = 0
        bounds_unioned = False
        footprint_expanded = False
        partial_3d_coverage = False
        mask_projection_fused = False
        mask_3d_depth_coverage: float | None = None
        mask_3d_hull_coverage: float | None = None
        mask_projection_z_m: float | None = None
        interior_depth_unobserved = False
        receptacle_reobs_hint: dict[str, Any] | None = None

        # Parse optional explicit bounds/center independently so polygon/mask inputs never silently discard them
        explicit_box_xy: tuple[float, float, float, float] | None = None
        explicit_box_source = "bounds"
        if bounds_xy_m is not None:
            b_exp = [float(v) for v in bounds_xy_m]
            if len(b_exp) != 4:
                raise ValueError("bounds_xy_m must be a 4-element (x0, x1, y0, y1) sequence")
            explicit_box_xy = (min(b_exp[0], b_exp[1]), max(b_exp[0], b_exp[1]), min(b_exp[2], b_exp[3]), max(b_exp[2], b_exp[3]))
        elif center_world_xyz_m is not None and half_extents_xy_m is not None:
            c_exp = [float(v) for v in center_world_xyz_m]
            h_exp = [abs(float(v)) for v in half_extents_xy_m]
            explicit_box_xy = (c_exp[0] - h_exp[0], c_exp[0] + h_exp[0], c_exp[1] - h_exp[1], c_exp[1] + h_exp[1])
            explicit_box_source = "center_extents"

        has_mask_inputs = (mask_bool_hw is not None) or bool(mask_hints)
        poly_from_arg: tuple[tuple[float, float], ...] | None = None
        if polygon_xy_m is not None:
            poly_from_arg = _normalize_polygon_xy(polygon_xy_m)
            outer_poly_xy = poly_from_arg
            xs_p = [p[0] for p in outer_poly_xy]
            ys_p = [p[1] for p in outer_poly_xy]
            outer_xy = (float(min(xs_p)), float(max(xs_p)), float(min(ys_p)), float(max(ys_p)))
            fit_source = "polygon"

        if has_mask_inputs:
            if rec is None or not rec.views:
                raise ValueError("register_receptacle with mask_bool_hw/mask_hints requires ingested calibrated views")
            resolved_masks: list[tuple[str, np.ndarray, bool]] = []
            if mask_bool_hw is not None:
                if camera_id is not None and str(camera_id).strip():
                    cid_m = str(camera_id).strip()
                elif len(rec.views) == 1:
                    cid_m = next(iter(rec.views.keys()))
                else:
                    raise ValueError("camera_id is required with mask_bool_hw when multiple views exist")
                if cid_m not in rec.views:
                    raise ValueError(f"Unknown camera_id {cid_m!r} for register_receptacle mask")
                m_arr = np.asarray(mask_bool_hw, dtype=bool)
                v_m = rec.views[cid_m]
                if m_arr.shape != v_m.depth_m.shape:
                    raise ValueError(
                        f"mask_bool_hw shape {m_arr.shape} mismatches camera {cid_m!r} depth shape {v_m.depth_m.shape}"
                    )
                resolved_masks.append((cid_m, m_arr, False))

            for mh in mask_hints or ():
                if isinstance(mh, Mapping):
                    mh_cid = str(mh.get("camera_id") or "").strip()
                    mh_mask = mh.get("mask_bool_hw")
                    mh_bbox = mh.get("bbox_xyxy")
                else:
                    mh_cid = str(getattr(mh, "camera_id", "") or "").strip()
                    mh_mask = getattr(mh, "mask_bool_hw", None)
                    mh_bbox = getattr(mh, "bbox_xyxy", None)
                if not mh_cid:
                    if camera_id is not None and str(camera_id).strip():
                        mh_cid = str(camera_id).strip()
                    elif len(rec.views) == 1:
                        mh_cid = next(iter(rec.views.keys()))
                    else:
                        raise ValueError("mask_hints entries require camera_id when multiple views exist")
                if mh_cid not in rec.views:
                    raise ValueError(f"Unknown camera_id {mh_cid!r} in register_receptacle mask_hints")
                v_h = rec.views[mh_cid]
                if mh_mask is not None:
                    m_h = np.asarray(mh_mask, dtype=bool)
                    if m_h.shape != v_h.depth_m.shape:
                        raise ValueError(
                            f"mask_hints mask shape {m_h.shape} mismatches camera {mh_cid!r} depth shape {v_h.depth_m.shape}"
                        )
                    resolved_masks.append((mh_cid, m_h, False))
                elif mh_bbox is not None and len(mh_bbox) == 4:
                    h_d, w_d = v_h.depth_m.shape
                    x0_b = max(0, min(w_d - 1, int(round(float(mh_bbox[0])))))
                    y0_b = max(0, min(h_d - 1, int(round(float(mh_bbox[1])))))
                    x1_b = max(x0_b + 1, min(w_d, int(round(float(mh_bbox[2])))))
                    y1_b = max(y0_b + 1, min(h_d, int(round(float(mh_bbox[3])))))
                    m_b = np.zeros((h_d, w_d), dtype=bool)
                    m_b[y0_b:y1_b, x0_b:x1_b] = True
                    resolved_masks.append((mh_cid, m_b, True))

            mask_pts_chunks: list[np.ndarray] = []
            closed_masks: list[tuple[str, np.ndarray, bool]] = []
            total_mask_px = 0
            valid_mask_depth_px = 0
            for cid_k, m_k, is_bbox_k in resolved_masks:
                if not np.any(m_k):
                    continue
                # Morphological hole-closing so foreground items sitting on a plate/towel/bin
                # never carve holes out of the frame-0 receptacle mask footprint!
                m_closed = ndimage.binary_fill_holes(m_k)
                holes_filled_pixels += int(np.count_nonzero(m_closed & (~m_k)))
                closed_masks.append((cid_k, m_closed, is_bbox_k))
                total_mask_px += int(np.count_nonzero(m_closed))
                valid_mask_depth_px += int(np.count_nonzero(m_closed & rec.views[cid_k].effective_valid_mask()))
                ys_k, xs_k = np.nonzero(m_closed)
                if len(ys_k) == 0:
                    continue
                v0_k, v1_k = int(ys_k.min()), int(ys_k.max()) + 1
                u0_k, u1_k = int(xs_k.min()), int(xs_k.max()) + 1
                pts_k, _, _ = rec.views[cid_k].backproject_roi(
                    v0_k,
                    v1_k,
                    u0_k,
                    u1_k,
                    mask_roi=m_closed[v0_k:v1_k, u0_k:u1_k],
                    stride=1,
                )
                if len(pts_k) > 0:
                    mask_pts_chunks.append(pts_k)
            mask_3d_depth_coverage = valid_mask_depth_px / float(max(1, total_mask_px))
            all_bbox_only = bool(closed_masks) and all(b for _, _, b in closed_masks)

            def _project_closed_masks_hull(z_plane_m: float) -> tuple[tuple[float, float], ...] | None:
                proj_chunks: list[np.ndarray] = []
                for cid_p, m_cl_p, _ in closed_masks:
                    er = ndimage.binary_erosion(m_cl_p)
                    bndry = m_cl_p & (~er)
                    vs_p, us_p = np.nonzero(bndry if np.any(bndry) else m_cl_p)
                    if len(vs_p) > 600:
                        step_p = max(1, len(vs_p) // 600)
                        vs_p = vs_p[::step_p]
                        us_p = us_p[::step_p]
                    xy_p = rec.views[cid_p].project_pixels_to_z_plane_xy(vs_p, us_p, float(z_plane_m))
                    if len(xy_p) >= 3:
                        proj_chunks.append(xy_p)
                if not proj_chunks:
                    return None
                all_xy_p = np.vstack(proj_chunks)
                if float(np.ptp(all_xy_p[:, 0])) > 1.25 or float(np.ptp(all_xy_p[:, 1])) > 1.25:
                    return None
                return _convex_hull_2d_ccw(all_xy_p)

            mask_pts = np.vstack(mask_pts_chunks) if mask_pts_chunks else np.empty((0, 3), dtype=np.float64)
            clean_pts = np.empty((0, 3), dtype=np.float64)
            mask_hull_xy: tuple[tuple[float, float], ...] | None = None
            if len(mask_pts) < 12:
                z_fallback = (
                    float(rim_z_m)
                    if rim_z_m is not None
                    else (
                        float(floor_z_m)
                        if floor_z_m is not None
                        else (float(support_plane_z_m) if support_plane_z_m is not None else None)
                    )
                )
                proj_fb = _project_closed_masks_hull(z_fallback) if (z_fallback is not None and not all_bbox_only) else None
                if proj_fb is None:
                    raise ValueError(
                        f"Insufficient valid calibrated 3D depth points ({len(mask_pts)}) inside receptacle mask for {receptacle_id!r}"
                    )
                mask_hull_xy = proj_fb
                partial_3d_coverage = True
                mask_projection_fused = True
                mask_3d_hull_coverage = 0.0
                mask_projection_z_m = z_fallback
                interior_depth_unobserved = rec_mode == "container"
            else:
                # Reject extreme Z spikes & detached mask-edge outlier speckles via 1 cm 2D connected component
                z_q02, z_q98 = np.percentile(mask_pts[:, 2], (2.0, 98.0))
                in_z_m = (mask_pts[:, 2] >= z_q02 - 0.15) & (mask_pts[:, 2] <= z_q98 + 0.15)
                clean_pts = mask_pts[in_z_m] if int(np.sum(in_z_m)) >= 12 else mask_pts
                cx0_m, cy0_m = float(clean_pts[:, 0].min()), float(clean_pts[:, 1].min())
                span_cc = max(float(clean_pts[:, 0].max()) - cx0_m, float(clean_pts[:, 1].max()) - cy0_m)
                cc_cell = max(0.010, span_cc / 380.0) if span_cc > 3.8 else 0.010
                cix = np.floor((clean_pts[:, 0] - cx0_m) / cc_cell).astype(int)
                ciy = np.floor((clean_pts[:, 1] - cy0_m) / cc_cell).astype(int)
                nx_m, ny_m = int(cix.max()) + 1, int(ciy.max()) + 1
                if nx_m <= 400 and ny_m <= 400:
                    occ_m = np.zeros((nx_m, ny_m), dtype=bool)
                    occ_m[cix, ciy] = True
                    grp_m = ndimage.binary_dilation(occ_m, iterations=1)
                    lbl_m, n_lbl_m = ndimage.label(grp_m)
                    if n_lbl_m >= 1:
                        pt_lbl = lbl_m[cix, ciy]
                        counts_m = np.bincount(pt_lbl)
                        counts_m[0] = 0
                        best_lbl = int(np.argmax(counts_m))
                        if counts_m[best_lbl] >= 12:
                            clean_pts = clean_pts[pt_lbl == best_lbl]
                if len(clean_pts) < 12:
                    raise ValueError(
                        f"Insufficient coherent 3D points ({len(clean_pts)}) inside receptacle mask for {receptacle_id!r}"
                    )
                full_hull_xy = _convex_hull_2d_ccw(clean_pts[:, :2])
                if full_hull_xy is None:
                    raise ValueError(f"Could not fit non-degenerate 2D hull from receptacle mask for {receptacle_id!r}")
                mask_hull_xy = full_hull_xy
                # For dense-depth containers, snap loose masks/bboxes tightly onto raised 3D rim/wall points so
                # surrounding tabletop bleed pixels are stripped automatically without collapsing sparse-stereo walls.
                if rec_mode == "container" and (mask_3d_depth_coverage >= 0.55 or all_bbox_only):
                    z_base_ref = (
                        float(support_plane_z_m)
                        if support_plane_z_m is not None
                        else float(np.percentile(clean_pts[:, 2], 10.0))
                    )
                    raised_mask = clean_pts[:, 2] >= (z_base_ref + 0.014)
                    if int(np.sum(raised_mask)) >= 12:
                        raised_hull_xy = _convex_hull_2d_ccw(clean_pts[raised_mask, :2])
                        if raised_hull_xy is not None:
                            a_full = abs(_polygon_signed_area_xy(full_hull_xy))
                            a_raised = abs(_polygon_signed_area_xy(raised_hull_xy))
                            if a_full > 1e-6 and a_raised >= 0.25 * a_full:
                                mask_hull_xy = raised_hull_xy
                                in_r_hull, _ = _points_in_polygon_and_edge_dist(clean_pts[:, :2], mask_hull_xy)
                                if int(np.sum(in_r_hull)) >= 12:
                                    clean_pts = clean_pts[in_r_hull]

                # Sparse-stereo coverage audit against calibrated 2D mask ray-plane projection (es-4b8)
                if rec_mode == "container":
                    z_proj_ref = (
                        float(rim_z_m)
                        if rim_z_m is not None
                        else float(np.percentile(clean_pts[:, 2], 88.0))
                    )
                else:
                    z_proj_ref = (
                        float(floor_z_m)
                        if floor_z_m is not None
                        else (
                            float(support_plane_z_m)
                            if support_plane_z_m is not None
                            else float(np.median(clean_pts[:, 2]))
                        )
                    )
                proj_hull_xy = _project_closed_masks_hull(z_proj_ref)
                if proj_hull_xy is not None:
                    a_3d = abs(_polygon_signed_area_xy(mask_hull_xy))
                    a_proj = abs(_polygon_signed_area_xy(proj_hull_xy))
                    mask_3d_hull_coverage = (a_3d / a_proj) if a_proj > 1e-6 else 1.0
                    used_3d_cov = len(clean_pts) / float(max(1, total_mask_px))
                    if (
                        mask_3d_hull_coverage < 0.50
                        and min(mask_3d_depth_coverage, used_3d_cov) < 0.65
                        and not all_bbox_only
                    ):
                        partial_3d_coverage = True
                        fused_hull = _convex_hull_2d_ccw(
                            np.vstack([np.asarray(mask_hull_xy, dtype=np.float64), np.asarray(proj_hull_xy, dtype=np.float64)])
                        )
                        if fused_hull is not None:
                            mask_hull_xy = fused_hull
                            mask_projection_fused = True
                            mask_projection_z_m = z_proj_ref
            assert mask_hull_xy is not None
            if poly_from_arg is not None:
                merged_pm = _convex_hull_2d_ccw(np.vstack([np.asarray(poly_from_arg, dtype=np.float64), np.asarray(mask_hull_xy, dtype=np.float64)]))
                outer_poly_xy = merged_pm if merged_pm is not None else poly_from_arg
                fit_source = "polygon+mask_rgbd"
            else:
                outer_poly_xy = mask_hull_xy
                fit_source = "mask_rgbd+calibrated_projection" if mask_projection_fused else "mask_rgbd"
            xs_p = [p[0] for p in outer_poly_xy]
            ys_p = [p[1] for p in outer_poly_xy]
            outer_xy = (float(min(xs_p)), float(max(xs_p)), float(min(ys_p)), float(max(ys_p)))

            if len(clean_pts) >= 12:
                _, pt_edge_d = _points_in_polygon_and_edge_dist(clean_pts[:, :2], outer_poly_xy)
                span_min_m = max(1e-3, min(outer_xy[1] - outer_xy[0], outer_xy[3] - outer_xy[2]))
                perim_sel = pt_edge_d <= min(0.035, 0.25 * span_min_m)
                core_sel = pt_edge_d > min(0.030, 0.20 * span_min_m)
                if inferred_sup is None:
                    inferred_sup = float(np.percentile(clean_pts[:, 2], 5.0))
                if inferred_floor is None:
                    if rec_mode == "surface" and not auto_rim_mode:
                        if int(np.sum(core_sel)) >= 8:
                            inferred_floor = float(np.percentile(clean_pts[core_sel, 2], 35.0))
                        else:
                            inferred_floor = float(np.percentile(clean_pts[:, 2], 50.0))
                    elif int(np.sum(core_sel)) >= 8:
                        inferred_floor = float(np.percentile(clean_pts[core_sel, 2], 12.0))
                    elif (rec_mode == "container" or auto_rim_mode) and support_plane_z_m is not None:
                        inferred_floor = min(float(support_plane_z_m), float(np.percentile(clean_pts[:, 2], 10.0)))
                        interior_depth_unobserved = True
                    else:
                        inferred_floor = float(np.percentile(clean_pts[:, 2], 10.0))
                        if rec_mode == "container" or auto_rim_mode:
                            interior_depth_unobserved = True
                if inferred_rim is None:
                    if rec_mode == "surface" and not auto_rim_mode:
                        inferred_rim = float(inferred_floor)
                    elif int(np.sum(perim_sel)) >= 8:
                        inferred_rim = float(np.percentile(clean_pts[perim_sel, 2], 92.0))
                    else:
                        inferred_rim = float(np.percentile(clean_pts[:, 2], 92.0))

        # Union polygon/mask footprint with explicitly declared bounds/center+half_extents when requested
        if explicit_box_xy is not None:
            if outer_poly_xy is not None and bool(union_with_bounds):
                bx0, bx1, by0, by1 = explicit_box_xy
                box_corners = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float64)
                unioned_h = _convex_hull_2d_ccw(np.vstack([np.asarray(outer_poly_xy, dtype=np.float64), box_corners]))
                if unioned_h is not None:
                    outer_poly_xy = unioned_h
                    xs_u = [p[0] for p in outer_poly_xy]
                    ys_u = [p[1] for p in outer_poly_xy]
                    outer_xy = (float(min(xs_u)), float(max(xs_u)), float(min(ys_u)), float(max(ys_u)))
                    bounds_unioned = True
            elif outer_xy is None:
                outer_xy = explicit_box_xy
                fit_source = explicit_box_source
            if center_world_xyz_m is not None and len(center_world_xyz_m) >= 3:
                if inferred_floor is None:
                    inferred_floor = float(center_world_xyz_m[2])
                if inferred_sup is None:
                    inferred_sup = float(center_world_xyz_m[2])
        elif outer_xy is None and entity_id is not None:
            fit_source = "entity_id"
            snap = rec.snapshot if rec is not None else self.store.snapshot()
            st = snap.entity_states_3d.get(str(entity_id))
            if st is not None and hasattr(st, "obb") and st.obb is not None:
                c_arr = st.obb.center_array()
                R_mat = st.obb.rotation_matrix()
                hx, hy, hz = 0.5 * st.obb.extents_array()
                corners = np.array(
                    [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                    dtype=np.float64,
                ) @ R_mat.T + c_arr[None, :]
                outer_xy = (
                    float(np.min(corners[:, 0])),
                    float(np.max(corners[:, 0])),
                    float(np.min(corners[:, 1])),
                    float(np.max(corners[:, 1])),
                )
                z_bot_ent = float(np.min(corners[:, 2]))
                z_top_ent = float(np.max(corners[:, 2]))
                st_h = getattr(st, "height", None)
                st_sup_z = (
                    float(st_h.support_plane_z_m)
                    if st_h is not None and getattr(st_h, "support_plane_z_m", None) is not None
                    else z_bot_ent
                )
                if inferred_sup is None:
                    inferred_sup = st_sup_z
                if rec_mode == "surface" and not auto_rim_mode:
                    surf_z = _infer_entity_surface_z_m(st, z_top_ent)
                    if inferred_floor is None:
                        inferred_floor = surf_z
                    if inferred_rim is None:
                        inferred_rim = float(inferred_floor)
                else:
                    if inferred_floor is None:
                        inferred_floor = z_bot_ent
                    if inferred_rim is None:
                        inferred_rim = z_top_ent
            elif str(entity_id) in snap_src.bound_entities:
                bnd = snap_src.bound_entities[str(entity_id)]
                if bnd.cluster is not None:
                    wb = bnd.cluster.world_bounds_m
                    outer_xy = (float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]))
                    if inferred_sup is None:
                        inferred_sup = float(wb[4])
                    if rec_mode == "surface" and not auto_rim_mode:
                        if inferred_floor is None:
                            inferred_floor = float(wb[5])
                        if inferred_rim is None:
                            inferred_rim = float(inferred_floor)
                    else:
                        if inferred_floor is None:
                            inferred_floor = float(wb[4])
                        if inferred_rim is None:
                            inferred_rim = float(wb[5])
                else:
                    bx, by, bz = bnd.world_xyz_m
                    outer_xy = (bx - 0.08, bx + 0.08, by - 0.08, by + 0.08)
                    if inferred_floor is None:
                        inferred_floor = bz
        if outer_xy is None and seed_world_xyz_m is not None:
            fit_source = "seed_rgbd"
            sx, sy, sz = (float(seed_world_xyz_m[0]), float(seed_world_xyz_m[1]), float(seed_world_xyz_m[2]))
            if rec is not None and rec.views:
                prim = self._select_primary_camera(rec)
                reg_rec = reconstruct_region_from_rgbd(
                    rec.views[prim],
                    rec.supporting[prim],
                    region_id=str(receptacle_id),
                    mode=ws_mode,
                    seed_world_xyz=(sx, sy, sz),
                    workspace_bounds_xy_m=self._workspace_bounds_xy_m,
                    wall_inset_m=float(wall_peel_m) if wall_peel_m is not None else 0.020,
                )
                if reg_rec is not None:
                    outer_xy = reg_rec.outer_bounds_xy_m
                    if inferred_floor is None:
                        inferred_floor = reg_rec.floor_z_m
                    if inferred_rim is None:
                        inferred_rim = reg_rec.rim_z_m
                    if inferred_sup is None:
                        inferred_sup = reg_rec.support_plane_z_m
            if outer_xy is None:
                hx = float(half_extents_xy_m[0]) if half_extents_xy_m is not None else 0.08
                hy = float(half_extents_xy_m[1]) if half_extents_xy_m is not None else 0.08
                outer_xy = (sx - hx, sx + hx, sy - hy, sy + hy)
                if inferred_floor is None:
                    inferred_floor = sz

        if outer_xy is None:
            raise ValueError(
                "register_receptacle requires one of bounds_xy_m, (center_world_xyz_m + half_extents_xy_m), "
                "entity_id, seed_world_xyz_m, polygon_xy_m, or mask_bool_hw/mask_hints"
            )

        # Monotonic footprint expansion (`expand_footprint=True`): union with previously registered footprint
        # so re-registration from a partially occluded later view NEVER shrinks an established cavity!
        if bool(expand_footprint) and prev_receptacle is not None:
            p_ob = prev_receptacle.outer_bounds_xy_m
            if outer_poly_xy is not None or prev_receptacle.outer_polygon_xy_m is not None:
                pts_cur_e = (
                    np.asarray(outer_poly_xy, dtype=np.float64)
                    if outer_poly_xy is not None
                    else np.array(
                        [[outer_xy[0], outer_xy[2]], [outer_xy[1], outer_xy[2]], [outer_xy[1], outer_xy[3]], [outer_xy[0], outer_xy[3]]],
                        dtype=np.float64,
                    )
                )
                pts_prev_e = (
                    np.asarray(prev_receptacle.outer_polygon_xy_m, dtype=np.float64)
                    if prev_receptacle.outer_polygon_xy_m is not None
                    else np.array(
                        [[p_ob[0], p_ob[2]], [p_ob[1], p_ob[2]], [p_ob[1], p_ob[3]], [p_ob[0], p_ob[3]]],
                        dtype=np.float64,
                    )
                )
                exp_hull = _convex_hull_2d_ccw(np.vstack([pts_cur_e, pts_prev_e]))
                if exp_hull is not None:
                    outer_poly_xy = exp_hull
                    xs_e = [p[0] for p in outer_poly_xy]
                    ys_e = [p[1] for p in outer_poly_xy]
                    outer_xy = (float(min(xs_e)), float(max(xs_e)), float(min(ys_e)), float(max(ys_e)))
                    footprint_expanded = True
            else:
                outer_xy = (
                    min(float(outer_xy[0]), float(p_ob[0])),
                    max(float(outer_xy[1]), float(p_ob[1])),
                    min(float(outer_xy[2]), float(p_ob[2])),
                    max(float(outer_xy[3]), float(p_ob[3])),
                )
                footprint_expanded = True

        # Refine floor/rim and concentric-ring wall peel directly from calibrated 3D depth whenever views exist.
        if views_list and (
            outer_poly_xy is not None
            or auto_rim_mode
            or inferred_floor is None
            or inferred_rim is None
            or inferred_sup is None
        ):
            span_min_p = max(1e-3, min(outer_xy[1] - outer_xy[0], outer_xy[3] - outer_xy[2]))
            known_zs = [float(z) for z in (inferred_sup, inferred_floor, inferred_rim) if z is not None]
            if known_zs:
                z_lo_p = min(known_zs) - (0.65 if ((rec_mode == "container" or auto_rim_mode) and floor_z_m is None) else 0.05)
                z_hi_p = max(known_zs) + 0.25
            else:
                z_lo_p, z_hi_p = -1.0, 3.0
            pitch_p = 0.005
            zm_p, ob_p = build_world_heightfield(
                views_list,
                bounds_xy_m=outer_xy,
                z_min_m=z_lo_p,
                z_max_m=z_hi_p,
                pitch_m=pitch_p,
            )
            if ob_p.any():
                nx_p, ny_p = zm_p.shape
                gx_p = outer_xy[0] + (np.arange(nx_p, dtype=np.float64) + 0.5) * pitch_p
                gy_p = outer_xy[2] + (np.arange(ny_p, dtype=np.float64) + 0.5) * pitch_p
                mx_p, my_p = np.meshgrid(gx_p, gy_p, indexing="ij")
                hf_xy_p = np.column_stack([mx_p.ravel(), my_p.ravel()])
                if outer_poly_xy is not None:
                    in_out_p, ed_p = _points_in_polygon_and_edge_dist(hf_xy_p, outer_poly_xy)
                else:
                    in_out_p = np.ones((len(hf_xy_p),), dtype=bool)
                    ed_p = np.minimum(
                        np.minimum(hf_xy_p[:, 0] - outer_xy[0], outer_xy[1] - hf_xy_p[:, 0]),
                        np.minimum(hf_xy_p[:, 1] - outer_xy[2], outer_xy[3] - hf_xy_p[:, 1]),
                    )
                sel_p = ob_p.ravel() & in_out_p
                if int(np.sum(sel_p)) >= 12:
                    zs_p = zm_p.ravel()[sel_p]
                    eds_p = ed_p[sel_p]
                    core_p = eds_p > min(0.030, 0.20 * span_min_p)
                    perim_p = eds_p <= min(0.035, 0.25 * span_min_p)
                    has_core_p = int(np.sum(core_p)) >= 8
                    if support_plane_z_m is None and inferred_sup is None:
                        inferred_sup = float(np.percentile(zs_p, 5.0))
                    if floor_z_m is None and has_core_p:
                        fl_pct = 35.0 if (rec_mode == "surface" and not auto_rim_mode) else 15.0
                        inferred_floor = float(np.percentile(zs_p[core_p], fl_pct))
                    elif not has_core_p and (rec_mode == "container" or auto_rim_mode):
                        interior_depth_unobserved = True
                        if floor_z_m is None and inferred_sup is not None:
                            inferred_floor = float(inferred_sup)
                        elif inferred_floor is None:
                            inferred_floor = float(np.percentile(zs_p, 12.0))
                    elif inferred_floor is None:
                        fl_pct = 50.0 if (rec_mode == "surface" and not auto_rim_mode) else 12.0
                        inferred_floor = float(np.percentile(zs_p, fl_pct))
                    if rim_z_m is None and rec_mode == "surface" and not auto_rim_mode:
                        inferred_rim = float(inferred_floor if inferred_floor is not None else 0.0)
                    elif rim_z_m is None and int(np.sum(perim_p)) >= 8:
                        rim_cand = float(np.percentile(zs_p[perim_p], 90.0))
                        if fit_source == "entity_id":
                            inferred_rim = rim_cand
                        elif inferred_rim is None or rim_cand > float(inferred_floor or 0.0) + 0.012:
                            inferred_rim = max(float(inferred_rim) if inferred_rim is not None else rim_cand, rim_cand)
                    if auto_rim_mode:
                        fl_chk = float(inferred_floor if inferred_floor is not None else 0.0)
                        rm_chk = float(inferred_rim if inferred_rim is not None else fl_chk)
                        sup_chk = float(inferred_sup) if inferred_sup is not None else fl_chk
                        if (rm_chk - fl_chk) >= 0.015 or (not has_core_p and (rm_chk - sup_chk) >= 0.015):
                            rec_mode, ws_mode = ("container", "concave_container")
                            if not has_core_p and floor_z_m is None:
                                inferred_floor = sup_chk
                        else:
                            rec_mode, ws_mode = ("surface", "support_surface")
                            if floor_z_m is None and has_core_p:
                                inferred_floor = float(np.percentile(zs_p[core_p], 35.0))
                            if rim_z_m is None:
                                inferred_rim = float(inferred_floor if inferred_floor is not None else fl_chk)
                    if rec_mode == "container" and wall_peel_m is None and outer_poly_xy is not None:
                        fl_tmp = float(inferred_floor if inferred_floor is not None else 0.0)
                        rm_tmp = float(inferred_rim if inferred_rim is not None else fl_tmp + 0.05)
                        poly_peel_est = _estimate_concentric_wall_peel_m(
                            zs_p, eds_p, fl_tmp, rm_tmp, span_min_p, pitch_p,
                            max_peel_cap=0.045, max_peel_frac=0.26, fallback_cap=0.018,
                        )

        if auto_rim_mode and inferred_floor is not None and inferred_rim is not None:
            if (float(inferred_rim) - float(inferred_floor)) >= 0.015:
                rec_mode, ws_mode = ("container", "concave_container")
            else:
                rec_mode, ws_mode = ("surface", "support_surface")

        sup_z = float(inferred_sup if inferred_sup is not None else (inferred_floor if inferred_floor is not None else 0.0))
        fl_z = float(inferred_floor if inferred_floor is not None else sup_z)
        if inferred_rim is not None:
            rm_z = float(inferred_rim)
        elif rec_mode == "container":
            rm_z = max(fl_z + 0.06, sup_z) if fl_z < sup_z - 0.005 else (fl_z + 0.06)
        else:
            rm_z = fl_z
        # Preserve non-zero cavity opening height for recessed containers (floor_z_m < support_plane_z_m)
        if rec_mode == "container" and fl_z < sup_z - 0.005 and rim_z_m is None:
            rm_z = max(rm_z, sup_z)
        if rec_mode == "container" and (rm_z - fl_z) < 0.010 and interior_depth_unobserved:
            partial_3d_coverage = True
        if partial_3d_coverage and rec is not None:
            ctr_x = 0.5 * (outer_xy[0] + outer_xy[1])
            ctr_y = 0.5 * (outer_xy[2] + outer_xy[3])
            receptacle_reobs_hint = {
                "missing_evidence": [f"receptacle_3d_depth:{receptacle_id}"],
                "target_entity_id": str(entity_id) if entity_id is not None else None,
                "region_id": str(receptacle_id),
                "recommended_camera_role": "mobile",
                "recommended_camera_id": self._select_mobile_camera_id(rec),
                "recommended_viewpoint_xyz_m": [round(ctr_x, 4), round(ctr_y, 4), round(rm_z + 0.35, 4)],
                "reason": "Sparse 3D depth covered only part of the receptacle mask; opening bounded using calibrated mask ray-plane projection (no fabricated depth). Re-observe from above for dense cavity depth.",
            }
        src_obs = (
            next(iter(rec.supporting.values()))
            if (rec is not None and rec.supporting)
            else SupportingObservation(
                camera_id="service",
                observation_id="registered_receptacle",
                sensor_clock_id="service",
                observation_ns=None,
                publication_ns=None,
                revision=cur.revision,
                epoch=cur.epoch,
            )
        )
        base_reg = WorkspaceRegion3D(
            region_id=str(receptacle_id),
            mode=ws_mode,
            support_plane_z_m=sup_z,
            floor_z_m=fl_z,
            rim_z_m=rm_z,
            outer_bounds_xy_m=outer_xy,
            interior_bounds_xy_m=outer_xy,
            center_xy_m=(0.5 * (outer_xy[0] + outer_xy[1]), 0.5 * (outer_xy[2] + outer_xy[3])),
            source_observation=src_obs,
        )
        eff_peel_arg = wall_peel_m
        if outer_poly_xy is not None and eff_peel_arg is None:
            if rec_mode == "container":
                span_min_f = max(1e-3, min(outer_xy[1] - outer_xy[0], outer_xy[3] - outer_xy[2]))
                eff_peel_arg = poly_peel_est if poly_peel_est is not None else float(min(0.018, 0.14 * span_min_f))
            else:
                eff_peel_arg = 0.0

        receptacle, synced_region, bhf_upd = self.register_region(
            base_reg,
            mode=rec_mode,
            wall_peel_m=eff_peel_arg,
            cursor=cursor,
            preserve_floor_z=(floor_z_m is not None or fl_z < sup_z - 0.005),
            preserve_rim_z=(rim_z_m is not None),
            _commit=False,
            _return_staged=True,
        )

        base_meta = {
            **dict(receptacle.metrics),
            "holes_filled_pixels": int(holes_filled_pixels),
            "bounds_unioned": bool(bounds_unioned),
            "footprint_expanded": bool(footprint_expanded),
            "partial_3d_coverage": bool(partial_3d_coverage),
            "mask_projection_fused": bool(mask_projection_fused),
            "recessed_container": bool(rec_mode == "container" and fl_z < sup_z - 0.005),
            "requested_mode": raw_mode_norm,
            "inferred_mode_from_rim_height": bool(auto_rim_mode),
            "reobservation_hint": receptacle_reobs_hint,
            "fabricated_depth": False,
        }
        src_eid = str(entity_id) if entity_id is not None else receptacle.source_entity_id
        if outer_poly_xy is not None:
            peel_use = float(receptacle.wall_thickness_m) if rec_mode == "container" else max(0.0, float(eff_peel_arg or 0.0))
            interior_poly_xy = (
                _inward_inset_polygon_xy(outer_poly_xy, peel_use)
                or (peel_use > 0.0 and _inward_inset_polygon_xy(outer_poly_xy, 0.5 * peel_use))
                or outer_poly_xy
            )
            if footprint_expanded and prev_receptacle is not None and prev_receptacle.interior_polygon_xy_m is not None:
                exp_in_h = _convex_hull_2d_ccw(
                    np.vstack([np.asarray(interior_poly_xy, dtype=np.float64), np.asarray(prev_receptacle.interior_polygon_xy_m, dtype=np.float64)])
                )
                if exp_in_h is not None:
                    interior_poly_xy = exp_in_h
            ixs_p, iys_p = [p[0] for p in interior_poly_xy], [p[1] for p in interior_poly_xy]
            in_bounds_poly = (float(min(ixs_p)), float(max(ixs_p)), float(min(iys_p)), float(max(iys_p)))
            rec_metrics = {
                **base_meta,
                "fit_source": fit_source,
                "polygon_vertex_count": len(outer_poly_xy),
                "interior_polygon_vertex_count": len(interior_poly_xy),
                "auto_peeled": bool(rec_mode == "container" and wall_peel_m is None),
                "mask_3d_depth_coverage": round(float(mask_3d_depth_coverage), 4) if mask_3d_depth_coverage is not None else None,
                "mask_3d_hull_coverage": round(float(min(1.0, mask_3d_hull_coverage)), 4) if mask_3d_hull_coverage is not None else None,
                "mask_projection_z_m": round(float(mask_projection_z_m), 5) if mask_projection_z_m is not None else None,
            }
            receptacle = _dc_replace(
                receptacle, outer_bounds_xy_m=outer_xy, interior_bounds_xy_m=in_bounds_poly,
                center_xy_m=_polygon_centroid_xy(interior_poly_xy), wall_thickness_m=round(float(peel_use), 5),
                floor_z_m=round(float(fl_z), 5), rim_z_m=round(float(rm_z), 5), support_plane_z_m=round(float(sup_z), 5),
                cavity_height_m=round(max(0.0, float(rm_z - fl_z)), 5), source_entity_id=src_eid,
                metrics=rec_metrics, outer_polygon_xy_m=outer_poly_xy, interior_polygon_xy_m=interior_poly_xy,
            )
            synced_region = WorkspaceRegion3D(
                region_id=receptacle.receptacle_id, mode=ws_mode, support_plane_z_m=receptacle.support_plane_z_m,
                floor_z_m=receptacle.floor_z_m, rim_z_m=receptacle.rim_z_m,
                outer_bounds_xy_m=receptacle.outer_bounds_xy_m, interior_bounds_xy_m=receptacle.interior_bounds_xy_m,
                center_xy_m=receptacle.center_xy_m, source_observation=src_obs,
            )
        elif (
            entity_id is not None or footprint_expanded or bounds_unioned or holes_filled_pixels > 0
            or partial_3d_coverage or auto_rim_mode or (rec_mode == "container" and fl_z < sup_z - 0.005)
        ):
            receptacle = _dc_replace(receptacle, source_entity_id=src_eid, metrics=base_meta)
        base_cur = self._coerce_cursor(expected_cursor) if expected_cursor is not None else self.store.snapshot().cursor
        self.store.commit_bundle(
            base_cur,
            regions={receptacle.receptacle_id: synced_region},
            receptacles={receptacle.receptacle_id: receptacle},
            region_baseline_heightfields=bhf_upd,
            cause="observation",
        )
        return receptacle

    def _derive_ephemeral_receptacle_from_entity(
        self,
        entity_id: str,
        rec: _PublishedRevisionRecord,
        *,
        robot_link_capsules_world: Sequence[Any] | None = None,
    ) -> ReceptacleModel3D | None:
        """Read-only derivation of an ephemeral ``ReceptacleModel3D`` from a tracked ``ObjectState3D``.

        Never mutates ``self._receptacles`` or ``self._regions``. Measures 3D perimeter rim vs.
        interior core height from calibrated RGB-D views to distinguish concave containers
        (``rim_z - floor_z >= 15 mm``) from flat plates/mats/trays (``mode="surface"``).
        """
        eid = str(entity_id)
        st = (getattr(rec.snapshot, "entity_states_3d", None) or {}).get(eid)
        if st is None or getattr(st, "obb", None) is None:
            return None
        obb = st.obb
        corners = obb.corners_3d()
        outer_poly = _convex_hull_2d_ccw(corners[:, :2])
        x0, x1 = float(np.min(corners[:, 0])), float(np.max(corners[:, 0]))
        y0, y1 = float(np.min(corners[:, 1])), float(np.max(corners[:, 1]))
        z_bot = float(np.min(corners[:, 2]))
        z_top = float(np.max(corners[:, 2]))
        span_min = min(x1 - x0, y1 - y0)
        if span_min < 0.03:
            return None
        outer_xy = (x0, x1, y0, y1)
        sup_z = (
            float(st.height.support_plane_z_m)
            if getattr(st, "height", None) is not None and getattr(st.height, "support_plane_z_m", None) is not None
            else z_bot
        )
        fl_z = _infer_entity_surface_z_m(st, z_top)
        rm_z = fl_z
        mode = "surface"
        wall_t = 0.0
        views_list = list(rec.views.values())
        if views_list:
            pitch = 0.005
            zm, ob = build_world_heightfield(
                views_list,
                bounds_xy_m=outer_xy,
                z_min_m=min(sup_z, z_bot) - 0.08,
                z_max_m=z_top + 0.08,
                pitch_m=pitch,
                robot_link_capsules_world=robot_link_capsules_world,
            )
            if ob.any():
                nx_p, ny_p = zm.shape
                gx_p = x0 + (np.arange(nx_p, dtype=np.float64) + 0.5) * pitch
                gy_p = y0 + (np.arange(ny_p, dtype=np.float64) + 0.5) * pitch
                mx_p, my_p = np.meshgrid(gx_p, gy_p, indexing="ij")
                hf_xy = np.column_stack([mx_p.ravel(), my_p.ravel()])
                if outer_poly is not None:
                    in_p, ed_p = _points_in_polygon_and_edge_dist(hf_xy, outer_poly)
                else:
                    in_p = np.ones((len(hf_xy),), dtype=bool)
                    ed_p = np.minimum(
                        np.minimum(hf_xy[:, 0] - x0, x1 - hf_xy[:, 0]),
                        np.minimum(hf_xy[:, 1] - y0, y1 - hf_xy[:, 1]),
                    )
                sel = ob.ravel() & in_p
                if int(np.sum(sel)) >= 12:
                    zs = zm.ravel()[sel]
                    eds = ed_p[sel]
                    core = eds > min(0.028, 0.20 * span_min)
                    perim = eds <= min(0.032, 0.25 * span_min)
                    has_core = int(np.sum(core)) >= 6
                    core_fl = float(np.percentile(zs[core], 15.0)) if has_core else sup_z
                    perim_rm = float(np.percentile(zs[perim], 90.0)) if int(np.sum(perim)) >= 6 else float(np.percentile(zs, 90.0))
                    if (perim_rm - core_fl) >= 0.015:
                        mode = "container"
                        fl_z = core_fl
                        rm_z = perim_rm
                        wall_t = _estimate_concentric_wall_peel_m(
                            zs, eds, fl_z, rm_z, span_min, pitch,
                            max_peel_cap=0.040, max_peel_frac=0.24, fallback_cap=0.016,
                        )
                    else:
                        mode = "surface"
                        fl_z = float(np.percentile(zs[core], 35.0)) if has_core else float(np.percentile(zs, 50.0))
                        rm_z = fl_z
                        wall_t = 0.0
        if outer_poly is not None:
            in_poly = _inward_inset_polygon_xy(outer_poly, wall_t) if wall_t > 0.0 else outer_poly
            if in_poly is None:
                in_poly = outer_poly
            ixs = [p[0] for p in in_poly]
            iys = [p[1] for p in in_poly]
            in_xy = (float(min(ixs)), float(max(ixs)), float(min(iys)), float(max(iys)))
            ctr_xy = _polygon_centroid_xy(in_poly)
        else:
            in_poly = None
            in_xy = (
                min(x0 + wall_t, 0.5 * (x0 + x1) - 0.005),
                max(x1 - wall_t, 0.5 * (x0 + x1) + 0.005),
                min(y0 + wall_t, 0.5 * (y0 + y1) - 0.005),
                max(y1 - wall_t, 0.5 * (y0 + y1) + 0.005),
            )
            ctr_xy = (0.5 * (in_xy[0] + in_xy[1]), 0.5 * (in_xy[2] + in_xy[3]))

        return ReceptacleModel3D(
            receptacle_id=eid,
            mode=mode,
            outer_bounds_xy_m=outer_xy,
            interior_bounds_xy_m=in_xy,
            center_xy_m=ctr_xy,
            wall_thickness_m=round(float(wall_t), 5),
            floor_z_m=round(float(fl_z), 5),
            rim_z_m=round(float(rm_z), 5),
            support_plane_z_m=round(float(sup_z), 5),
            cavity_height_m=round(max(0.0, float(rm_z - fl_z)), 5),
            open_top=True,
            baseline_cursor=rec.cursor,
            source_entity_id=eid,
            metrics={
                "auto_derived_from_entity": True,
                "inferred_mode_from_rim_height": True,
                "fabricated_depth": False,
            },
            outer_polygon_xy_m=outer_poly,
            interior_polygon_xy_m=in_poly,
        )

