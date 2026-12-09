"""Occlusion-honest persistent region interior memory mixin for spatial_relations."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.geometry import build_world_heightfield
from evidencescene.spatial_relations.types import ReceptacleModel3D, RegionInteriorMemory3D
from evidencescene.spatial_state import SceneCursor


class RegionInteriorMemoryMixin:
    """Mixin managing cursor-pinned close-up interior heightfield memory for receptacles."""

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
