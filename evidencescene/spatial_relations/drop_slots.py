"""Multi-slot receptacle drop-pose synthesis and cavity visibility scoring mixin."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.geometry import (
    _points_in_polygon_and_edge_dist,
    build_world_heightfield,
    estimate_support_plane_z,
)
from evidencescene.spatial_relations.types import (
    DropSlot3D,
    DropSlotProposalVerdict,
    ReceptacleModel3D,
    ReobservationHint,
    WorkspaceRegion3D,
)
from evidencescene.spatial_state import SceneCursor


def _candidate_placement_yaws(
    item_dx: float,
    item_dy: float,
    *,
    item_yaw_rad: float | None = None,
    interior_polygon_xy_m: Sequence[tuple[float, float]] | None = None,
) -> list[float]:
    """Return canonical 2D planar placement orientations to test for a rigid ``(item_dx, item_dy)`` footprint."""
    if item_yaw_rad is not None:
        val = float(item_yaw_rad)
        if not math.isfinite(val):
            raise ValueError(f"item_yaw_rad must be finite, got {item_yaw_rad!r}")
        return [val]

    poly_angle: float | None = None
    if interior_polygon_xy_m is not None and len(interior_polygon_xy_m) >= 3:
        pts = np.asarray(interior_polygon_xy_m, dtype=np.float64).reshape(-1, 2)
        edges = np.roll(pts, -1, axis=0) - pts
        lens = np.hypot(edges[:, 0], edges[:, 1])
        if len(lens) > 0 and float(np.max(lens)) > 1e-6:
            k_long = int(np.argmax(lens))
            poly_angle = float(math.atan2(edges[k_long, 1], edges[k_long, 0])) % math.pi

    if abs(float(item_dx) - float(item_dy)) <= 1e-4:
        if poly_angle is None:
            return [0.0]
        a_sq = poly_angle % (0.5 * math.pi)
        return [0.0] if (a_sq < 1e-3 or abs(a_sq - 0.5 * math.pi) < 1e-3) else [a_sq, 0.0]

    # Rectangle is pi-symmetric: test 8 canonical angles (every 22.5 deg) plus rotated polygon axes
    raw_yaws = [k * (math.pi / 8.0) for k in range(8)]
    if poly_angle is not None:
        raw_yaws.append(poly_angle)
        raw_yaws.append((poly_angle + 0.5 * math.pi) % math.pi)
    unique_yaws: list[float] = []
    for ang in raw_yaws:
        norm_a = float(ang) % math.pi
        if all(min(abs(norm_a - prev), math.pi - abs(norm_a - prev)) > 1e-3 for prev in unique_yaws):
            unique_yaws.append(norm_a)
    return unique_yaws


def _dedup_occ_xy_2d(occ_xy: np.ndarray, *, cell_m: float = 0.005) -> np.ndarray:
    """Deduplicate 2D obstacle XY points onto a 5 mm grid (collapses stacked 3D clearance voxels)."""
    if len(occ_xy) <= 64:
        return occ_xy
    inv = 1.0 / max(1e-4, float(cell_m))
    q = np.floor(occ_xy * inv).astype(np.int64)
    off = 1 << 24
    keys = ((q[:, 0] + off) << 28) | (q[:, 1] + off)
    _, first_idx = np.unique(keys, return_index=True)
    return occ_xy[first_idx]


def _oriented_box_sdf_2d(
    xy_centers: np.ndarray,
    occ_xy: np.ndarray,
    *,
    hx: float,
    hy: float,
    yaw_rad: float,
    occ_tree: cKDTree | None = None,
    c_dists_pre: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D signed distance from oriented rectangle ``[-hx, hx] x [-hy, hy]`` to obstacle points.

    Uses a KD-tree bound filter + chunked row evaluation so peak memory stays < 2 MB and
    far cells bypass redundant pairwise broadcasting without losing accuracy.
    """
    k = len(xy_centers)
    if k == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
    if len(occ_xy) == 0:
        return np.full(k, 0.25, dtype=np.float64), np.full(k, 0.25, dtype=np.float64)

    if c_dists_pre is not None:
        c_dists = c_dists_pre
    else:
        tree = occ_tree if occ_tree is not None else cKDTree(
            occ_xy, balanced_tree=False, compact_nodes=False, leafsize=24
        )
        c_dists, _ = tree.query(xy_centers, k=1)

    r_bound = math.hypot(hx, hy)
    # Cells farther than r_bound + 0.14 m from the nearest obstacle have exact SDF >= c_dists - r_bound > 0.14 m
    # (strictly above both feasibility margins and the 0.12 m ranking saturation cap).
    sdf_out = c_dists - r_bound
    near_mask = c_dists <= (r_bound + 0.14)
    if eval_mask is not None:
        near_mask &= eval_mask
    near_idx = np.flatnonzero(near_mask)
    if len(near_idx) == 0:
        return sdf_out, c_dists

    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    # Transform obstacle points & near candidate centers ONCE into box-aligned coordinates so
    # lx = ox_r - cx_r and ly = oy_r - cy_r (axis-aligned!), then sort by X and eliminate np.hypot
    # from the inner (chunk, M) kernel via exact interior/exterior split in float32!
    ox_r = (occ_xy[:, 0] * c + occ_xy[:, 1] * s).astype(np.float32)
    oy_r = (-occ_xy[:, 0] * s + occ_xy[:, 1] * c).astype(np.float32)
    o_ord = np.argsort(ox_r)
    ox_s = ox_r[o_ord]
    oy_s = oy_r[o_ord]

    near_pts = xy_centers[near_idx]
    cx_r = (near_pts[:, 0] * c + near_pts[:, 1] * s).astype(np.float32)
    cy_r = (-near_pts[:, 0] * s + near_pts[:, 1] * c).astype(np.float32)
    c_ord = np.argsort(cx_r)
    cx_s = cx_r[c_ord]
    cy_s = cy_r[c_ord]

    hx32 = np.float32(hx)
    hy32 = np.float32(hy)
    pad_x = np.float32(hx + 0.145)
    pad_y = np.float32(hy + 0.145)
    zero32 = np.float32(0.0)
    sdf_sorted = np.empty((len(near_idx),), dtype=np.float64)
    chunk_sz = 128
    for start in range(0, len(near_idx), chunk_sz):
        end = min(len(near_idx), start + chunk_sz)
        cx_c = cx_s[start:end]
        cy_c = cy_s[start:end]
        lo_i = int(np.searchsorted(ox_s, float(cx_c[0]) - float(pad_x), side="left"))
        hi_i = int(np.searchsorted(ox_s, float(cx_c[-1]) + float(pad_x), side="right"))
        if lo_i >= hi_i:
            sdf_sorted[start:end] = c_dists[near_idx[c_ord[start:end]]] - r_bound
            continue
        oy_slice = oy_s[lo_i:hi_i]
        cy_lo = float(cy_c.min()) - float(pad_y)
        cy_hi = float(cy_c.max()) + float(pad_y)
        y_ok = (oy_slice >= cy_lo) & (oy_slice <= cy_hi)
        if not np.any(y_ok):
            sdf_sorted[start:end] = c_dists[near_idx[c_ord[start:end]]] - r_bound
            continue
        ox_sub = ox_s[lo_i:hi_i][y_ok]
        oy_sub = oy_slice[y_ok]
        qx = np.abs(ox_sub[None, :] - cx_c[:, None]) - hx32
        qy = np.abs(oy_sub[None, :] - cy_c[:, None]) - hy32
        in_val = np.maximum(qx, qy).min(axis=1)
        res_c = in_val.astype(np.float64)
        ext_rows = in_val > zero32
        if np.any(ext_rows):
            qx_e = np.maximum(qx[ext_rows], zero32)
            qy_e = np.maximum(qy[ext_rows], zero32)
            ext_d2 = (qx_e * qx_e + qy_e * qy_e).min(axis=1)
            res_c[ext_rows] = np.sqrt(ext_d2).astype(np.float64)
        sdf_sorted[start:end] = res_c
    sdf_out[near_idx[c_ord]] = sdf_sorted
    return sdf_out, c_dists


def _polygon_footprint_wall_clearance(
    xy_pts: np.ndarray,
    poly: Sequence[tuple[float, float]],
    *,
    hx: float,
    hy: float,
    yaw_rad: float,
) -> np.ndarray:
    """Exact signed wall clearance of an oriented rectangle's 8 boundary points inside an arbitrary polygon."""
    k = len(xy_pts)
    if k == 0:
        return np.empty((0,), dtype=np.float64)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    # 4 corners + 4 edge midpoints in local box coordinates
    loc_offsets = np.array(
        [
            [-hx, -hy],
            [hx, -hy],
            [hx, hy],
            [-hx, hy],
            [0.0, -hy],
            [0.0, hy],
            [-hx, 0.0],
            [hx, 0.0],
        ],
        dtype=np.float64,
    )
    rot_offsets = np.column_stack(
        [
            loc_offsets[:, 0] * c - loc_offsets[:, 1] * s,
            loc_offsets[:, 0] * s + loc_offsets[:, 1] * c,
        ]
    )  # (8, 2)
    bpts = (xy_pts[:, None, :] + rot_offsets[None, :, :]).reshape(-1, 2)
    in_p, edge_d = _points_in_polygon_and_edge_dist(bpts, poly)
    signed = np.where(in_p, edge_d, -edge_d).reshape(k, 8)
    return np.min(signed, axis=1)


def _evaluate_minkowski_footprint_grid(
    grid_xy: np.ndarray,
    in_poly_mask: np.ndarray,
    *,
    in_bounds: tuple[float, float, float, float],
    interior_polygon_xy_m: Sequence[tuple[float, float]] | None,
    center_xy_m: tuple[float, float],
    pitch: float,
    hx: float,
    hy: float,
    yaws: Sequence[float],
    occ_xy: np.ndarray,
    eval_reach_fn: Any,
    reach_filter_applied: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact 2D Minkowski wall & obstacle clearance across candidate placement yaws.

    Returns per-cell arrays ``(best_xy, best_yaw, best_fp_wall, best_fp_obs, best_wall_m,
    best_center_dist, best_reach_mask)``.
    """
    n = len(grid_xy)
    in_x0, in_x1, in_y0, in_y1 = in_bounds
    has_poly = bool(interior_polygon_xy_m is not None and len(interior_polygon_xy_m) >= 3)
    cx_r, cy_r = float(center_xy_m[0]), float(center_xy_m[1])
    half_pitch = 0.5 * float(pitch)

    best_xy = grid_xy.copy()
    best_yaw = np.full(n, float(yaws[0]), dtype=np.float64)
    best_fp_wall = np.full(n, -1e6, dtype=np.float64)
    best_fp_obs = np.full(n, -1e6, dtype=np.float64)
    best_wall_m = np.full(n, -1.0, dtype=np.float64)
    best_center_dist = np.full(n, 0.25, dtype=np.float64)
    best_reach = np.asarray(eval_reach_fn(grid_xy), dtype=bool)
    best_rank = np.full(n, -1e9, dtype=np.float64)

    active_idx = np.flatnonzero(in_poly_mask)
    if len(active_idx) == 0:
        return best_xy, best_yaw, best_fp_wall, best_fp_obs, best_wall_m, best_center_dist, best_reach

    act_xy_base = grid_xy[active_idx]
    occ_xy_dedup = _dedup_occ_xy_2d(occ_xy, cell_m=max(0.005, float(pitch)))
    occ_tree = (
        cKDTree(occ_xy_dedup, balanced_tree=False, compact_nodes=False, leafsize=24)
        if len(occ_xy_dedup) > 0
        else None
    )
    c_dist_base = (
        occ_tree.query(act_xy_base, k=1)[0]
        if occ_tree is not None
        else np.full(len(active_idx), 0.25, dtype=np.float64)
    )
    for yaw in yaws:
        c, s = math.cos(yaw), math.sin(yaw)
        if not has_poly:
            half_x = hx * abs(c) + hy * abs(s)
            half_y = hx * abs(s) + hy * abs(c)
            ex0, ex1 = in_x0 + half_x, in_x1 - half_x
            ey0, ey1 = in_y0 + half_y, in_y1 - half_y

            xy_eff = act_xy_base.copy()
            # Continuous Minkowski boundary snap strictly within the cell (<= 0.5 * pitch)
            # eliminates discrete grid aliasing on tight-fit rigid objects without relaxing wall containment.
            if ex0 <= ex1:
                near_x = (xy_eff[:, 0] >= ex0 - half_pitch - 1e-9) & (xy_eff[:, 0] <= ex1 + half_pitch + 1e-9)
                xy_eff[near_x, 0] = np.clip(xy_eff[near_x, 0], ex0, ex1)
            if ey0 <= ey1:
                near_y = (xy_eff[:, 1] >= ey0 - half_pitch - 1e-9) & (xy_eff[:, 1] <= ey1 + half_pitch + 1e-9)
                xy_eff[near_y, 1] = np.clip(xy_eff[near_y, 1], ey0, ey1)

            if reach_filter_applied:
                reach_eff = np.asarray(eval_reach_fn(xy_eff), dtype=bool)
                reach_orig = best_reach[active_idx]
                # Never let a cell-internal snap step outside the caller's reach envelope
                reverted = (~reach_eff) & reach_orig
                if np.any(reverted):
                    xy_eff[reverted] = act_xy_base[reverted]
                    reach_eff[reverted] = True
            else:
                reach_eff = np.ones(len(active_idx), dtype=bool)

            wm_x = np.minimum(xy_eff[:, 0] - in_x0, in_x1 - xy_eff[:, 0])
            wm_y = np.minimum(xy_eff[:, 1] - in_y0, in_y1 - xy_eff[:, 1])
            fp_wall_y = np.minimum(wm_x - half_x, wm_y - half_y)
            wall_m_y = np.minimum(wm_x, wm_y)
        else:
            poly = interior_polygon_xy_m  # type: ignore[assignment]
            xy_eff = act_xy_base.copy()
            fp_wall_y = _polygon_footprint_wall_clearance(xy_eff, poly, hx=hx, hy=hy, yaw_rad=yaw)
            # Continuous cell-internal nudge (<= 0.5 * pitch) toward receptacle center for boundary-straddling cells
            straddle = (fp_wall_y >= -(half_pitch + 1e-6)) & (fp_wall_y < 0.0)
            if np.any(straddle):
                s_idx = np.flatnonzero(straddle)
                v_to_ctr = np.column_stack([cx_r - xy_eff[s_idx, 0], cy_r - xy_eff[s_idx, 1]])
                v_norm = np.hypot(v_to_ctr[:, 0], v_to_ctr[:, 1])
                has_dir = v_norm > 1e-6
                if np.any(has_dir):
                    si_d = s_idx[has_dir]
                    step = np.minimum(half_pitch, -fp_wall_y[si_d] + 0.0005)
                    cand_xy = xy_eff[si_d] + (v_to_ctr[has_dir] / v_norm[has_dir, None]) * step[:, None]
                    in_c, _ = _points_in_polygon_and_edge_dist(cand_xy, poly)
                    fp_cand = _polygon_footprint_wall_clearance(cand_xy, poly, hx=hx, hy=hy, yaw_rad=yaw)
                    ok_nudge = in_c & (fp_cand > fp_wall_y[si_d])
                    if reach_filter_applied and np.any(ok_nudge):
                        ok_nudge &= np.asarray(eval_reach_fn(cand_xy), dtype=bool) | (~best_reach[active_idx[si_d]])
                    if np.any(ok_nudge):
                        xy_eff[si_d[ok_nudge]] = cand_xy[ok_nudge]
                        fp_wall_y[si_d[ok_nudge]] = fp_cand[ok_nudge]
            _, wall_m_y = _points_in_polygon_and_edge_dist(xy_eff, poly)
            reach_eff = np.asarray(eval_reach_fn(xy_eff), dtype=bool) if reach_filter_applied else np.ones(len(active_idx), dtype=bool)

        if occ_tree is not None:
            moved = np.any(xy_eff != act_xy_base, axis=1)
            if np.any(moved):
                c_dist_pre = c_dist_base.copy()
                c_dist_pre[moved] = occ_tree.query(xy_eff[moved], k=1)[0]
            else:
                c_dist_pre = c_dist_base
        else:
            c_dist_pre = c_dist_base
        # Only compute exact multi-point oriented-box SDF for cells that are plausibly wall-feasible
        # (unless no cells fit this yaw's walls, in which case evaluate all cells for best-effort fallback)
        wall_eval_mask = fp_wall_y >= -0.025
        if not np.any(wall_eval_mask):
            wall_eval_mask = None
        fp_obs_y, c_dist_y = _oriented_box_sdf_2d(
            xy_eff,
            occ_xy_dedup,
            hx=hx,
            hy=hy,
            yaw_rad=yaw,
            occ_tree=occ_tree,
            c_dists_pre=c_dist_pre,
            eval_mask=wall_eval_mask,
        )

        bottleneck = np.minimum(fp_wall_y, fp_obs_y)
        rank_y = (
            np.where(fp_wall_y >= -1e-6, 10.0, 0.0)
            + np.where(fp_obs_y >= -1e-6, 5.0, 0.0)
            + bottleneck
            + 0.25 * np.minimum(fp_obs_y, 0.12)
            + 0.15 * np.minimum(fp_wall_y, 0.08)
        )
        better = rank_y > best_rank[active_idx]
        if np.any(better):
            upd = active_idx[better]
            best_rank[upd] = rank_y[better]
            best_xy[upd] = xy_eff[better]
            best_yaw[upd] = float(yaw)
            best_fp_wall[upd] = fp_wall_y[better]
            best_fp_obs[upd] = fp_obs_y[better]
            best_wall_m[upd] = wall_m_y[better]
            best_center_dist[upd] = c_dist_y[better]
            best_reach[upd] = reach_eff[better]

    return best_xy, best_yaw, best_fp_wall, best_fp_obs, best_wall_m, best_center_dist, best_reach


class DropSlotsMixin:
    """Mixin for cavity visibility evaluation and ranked 3D drop-slot synthesis."""

    def _compute_cavity_visibility(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        grid_xy: np.ndarray,
        obs_cavity_flat: np.ndarray,
        *,
        floor_z_m: float,
        occluder_margin_m: float = 0.025,
    ) -> tuple[np.ndarray, list[str | None]]:
        """Return ``(visible_mask, certifying_cam_per_point)`` over interior cavity XY points.

        A cavity cell is visible iff either a valid non-robot surface sample landed inside the
        cavity height range (``obs_cavity_flat``) OR an active camera ray reaches down to
        ``floor_z_m + 0.01`` unobstructed by any closer external occluder.
        """
        n_pts = len(grid_xy)
        visible = np.asarray(obs_cavity_flat, dtype=bool).copy()
        cert_cam: list[str | None] = [None] * n_pts
        if n_pts == 0 or not views:
            return visible, cert_cam

        probes = np.column_stack([grid_xy[:, 0], grid_xy[:, 1], np.full(n_pts, float(floor_z_m) + 0.010, dtype=np.float64)])
        ordered_cams = sorted(views.keys(), key=lambda c: 0 if views[c].camera_role in ("wrist", "mobile") else 1)
        for cid in ordered_cams:
            view = views[cid]
            opt = view.world_to_optical(probes)
            zp = opt[:, 2]
            fx, fy, cx, cy = view.intrinsics_tuple
            in_front = np.isfinite(zp) & (zp > view.min_depth_m) & (zp < view.max_depth_m)
            if not np.any(in_front):
                continue
            idx = np.flatnonzero(in_front)
            u = np.rint(opt[idx, 0] * fx / zp[idx] + cx).astype(np.intp)
            v = np.rint(opt[idx, 1] * fy / zp[idx] + cy).astype(np.intp)
            h_img, w_img = view.depth_m.shape
            in_img = (u >= 0) & (u < w_img) & (v >= 0) & (v < h_img)
            if not np.any(in_img):
                continue
            idx = idx[in_img]
            u = u[in_img]
            v = v[in_img]
            z_meas = view.depth_m[v, u].astype(np.float64)
            valid = np.isfinite(z_meas) & (z_meas >= view.min_depth_m) & (z_meas <= view.max_depth_m)
            if view.valid_mask is not None:
                valid &= view.valid_mask[v, u]
            if view.exclude_mask is not None:
                valid &= ~view.exclude_mask[v, u]
            # Ray reaches cavity floor unobstructed (not blocked by a closer external occluder)
            ray_clear = valid & (z_meas >= (zp[idx] - float(occluder_margin_m)))
            if view.far_plane_is_free_space and view.has_verified_finite_foreground_depth():
                fp_ray = np.isnan(z_meas) | np.isposinf(z_meas)
                if view.valid_mask is not None:
                    fp_ray &= view.valid_mask[v, u]
                if view.exclude_mask is not None:
                    fp_ray &= ~view.exclude_mask[v, u]
                ray_clear |= fp_ray
            # Mark certifying camera for both directly observed cavity cells and clear rays (vectorized)
            clear_idx = idx[ray_clear]
            if len(clear_idx):
                visible[clear_idx] = True
                for k_i in clear_idx:
                    if cert_cam[k_i] is None:
                        cert_cam[k_i] = cid
            val_idx = idx[valid]
            if len(val_idx):
                need_cert = val_idx[visible[val_idx]]
                for k_i in need_cert:
                    if cert_cam[k_i] is None:
                        cert_cam[k_i] = cid
        return visible, cert_cam


    def propose_drop_slots(
        self,
        region_id: str,
        *,
        item_footprint_xy_m: Sequence[float] | None = None,
        item_entity_id: str | None = None,
        item_yaw_rad: float | None = None,
        max_slots: int = 4,
        min_wall_margin_m: float = 0.015,
        min_clearance_m: float = 0.020,
        allow_stable_stacking: bool = False,
        max_stack_height_m: float | None = None,
        packing_mode: str = "balanced",
        allow_tight_fallback: bool = False,
        cursor: SceneCursor | None = None,
        clearance_field: Any | None = None,
        clearance_field_version: int | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        use_merged_region_memory: bool = True,
        reachable_xy_bounds_m: Sequence[float] | None = None,
        reachable_circles_xy_m: Sequence[Mapping[str, Any]] | None = None,
        region_override: WorkspaceRegion3D | None = None,
    ) -> DropSlotProposalVerdict:
        """Propose ranked, collision-free interior drop slots inside a registered receptacle or region.

        Supports ``packing_mode="balanced"`` (default centered safety margins), ``packing_mode="tight"``
        (dense-pile packing with anti-overhang wall safety on flat surfaces and clearance-prioritized
        scoring), and ``packing_mode="auto"`` (or ``balanced`` + ``allow_tight_fallback=True``) for
        native 3-tier progressive fallback:
          Tier 1 ``bare_surface`` (balanced) ->
          Tier 2 ``tight_bare_fallback`` (only if Tier 1 < ``max_slots``) ->
          Tier 3 ``stacked_fallback`` (only if ``allow_stable_stacking=True`` and bare < ``max_slots``).
        """
        pack_mode = str(packing_mode or "balanced").strip().lower()
        if pack_mode not in ("balanced", "tight", "auto"):
            raise ValueError(f"Unsupported packing_mode {packing_mode!r}; expected 'balanced', 'tight', or 'auto'")
        use_progressive_tight = (pack_mode == "auto") or (pack_mode == "balanced" and bool(allow_tight_fallback))
        rec = self._resolve_record(cursor)
        if rec is not None:
            cur = rec.cursor
        else:
            cur = self._coerce_cursor(cursor) if cursor is not None else self.store.snapshot().cursor
        rid = str(region_id)
        if region_override is not None:
            receptacle: ReceptacleModel3D | None = ReceptacleModel3D(
                receptacle_id=str(region_override.region_id),
                mode="container" if str(region_override.mode).lower() in ("container", "concave_container") else "surface",
                outer_bounds_xy_m=region_override.outer_bounds_xy_m,
                interior_bounds_xy_m=region_override.interior_bounds_xy_m,
                center_xy_m=region_override.center_xy_m,
                floor_z_m=float(region_override.floor_z_m),
                rim_z_m=float(region_override.rim_z_m),
                support_plane_z_m=float(region_override.support_plane_z_m),
                wall_thickness_m=max(
                    0.0,
                    0.5
                    * (
                        (region_override.outer_bounds_xy_m[1] - region_override.outer_bounds_xy_m[0])
                        - (region_override.interior_bounds_xy_m[1] - region_override.interior_bounds_xy_m[0])
                    ),
                ),
                source_observation=region_override.source_observation,
            )
            rid = str(region_override.region_id)
        else:
            receptacle = self.get_receptacle(rid, snapshot=rec.snapshot if rec is not None else None)
        auto_derived_from_entity = False
        if receptacle is None and rec is not None:
            receptacle = self._derive_ephemeral_receptacle_from_entity(
                rid,
                rec,
                robot_link_capsules_world=robot_link_capsules_world,
            )
            auto_derived_from_entity = receptacle is not None
        if receptacle is None:
            return DropSlotProposalVerdict(
                decision="unknown_region",
                region_id=rid,
                slots=(),
                visible_cavity_fraction=0.0,
                receptacle=None,
                scene_cursor=cur,
                supporting_observations=tuple(rec.supporting.values()) if rec is not None else (),
                reason=f"region_or_receptacle_not_registered:{rid}",
                missing_evidence=(f"registered_region:{rid}",),
            )
        if rec is None or not rec.views:
            return DropSlotProposalVerdict(
                decision="occluded_unknown",
                region_id=rid,
                slots=(),
                visible_cavity_fraction=0.0,
                receptacle=receptacle,
                scene_cursor=cur,
                supporting_observations=(),
                reason="no_calibrated_views_available",
                missing_evidence=("calibrated_rgbd_views",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"unoccluded_cavity_view:{rid}",),
                    target_entity_id=None,
                    region_id=rid,
                    recommended_camera_role="mobile",
                    recommended_camera_id=None,
                    recommended_viewpoint_xyz_m=(
                        receptacle.center_xy_m[0],
                        receptacle.center_xy_m[1],
                        receptacle.rim_z_m + 0.32,
                    ),
                    reason=f"Observe interior cavity of '{rid}' before proposing drop slots.",
                ),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        self._verify_registered_depths(rec, active_cams)

        in_x0, in_x1, in_y0, in_y1 = receptacle.interior_bounds_xy_m
        floor_z = float(receptacle.floor_z_m)
        rim_z = float(receptacle.rim_z_m)

        # Infer item planar footprint & radius for wall margin & inter-slot spacing
        item_dx, item_dy = 0.044, 0.044
        if item_footprint_xy_m is not None and len(item_footprint_xy_m) >= 2:
            item_dx = max(0.014, abs(float(item_footprint_xy_m[0])))
            item_dy = max(0.014, abs(float(item_footprint_xy_m[1])))
        elif item_entity_id is not None:
            st = rec.snapshot.entity_states_3d.get(str(item_entity_id))
            if st is not None and hasattr(st, "obb") and st.obb is not None:
                ext = st.obb.extents_array()
                item_dx = max(0.014, float(ext[0]))
                item_dy = max(0.014, float(ext[1]))
            else:
                lc_item = rec.snapshot.entity_lifecycles.get(str(item_entity_id))
                held_loc = (
                    (lc_item.metrics or {}).get("held_obb_tool_local")
                    if lc_item is not None and isinstance(lc_item.metrics, Mapping)
                    else None
                )
                if isinstance(held_loc, Mapping) and held_loc.get("extents_xyz_m") is not None:
                    ext_h = held_loc["extents_xyz_m"]
                    if len(ext_h) >= 2:
                        item_dx = max(0.014, abs(float(ext_h[0])))
                        item_dy = max(0.014, abs(float(ext_h[1])))
        item_r = max(0.008, 0.5 * max(item_dx, item_dy))
        item_min_half = max(0.006, 0.5 * min(item_dx, item_dy))
        item_hx = 0.5 * item_dx
        item_hy = 0.5 * item_dy
        if item_yaw_rad is not None and not math.isfinite(float(item_yaw_rad)):
            raise ValueError(f"item_yaw_rad must be finite, got {item_yaw_rad!r}")

        pitch = 0.006 if (pack_mode == "tight" or bool(allow_stable_stacking)) else 0.008
        default_stack_h = max(float(receptacle.cavity_height_m) + 0.04, 0.16) if receptacle.mode == "container" else 0.16
        eff_stack_h = max(0.0, float(max_stack_height_m)) if max_stack_height_m is not None else default_stack_h
        stack_z_cap = floor_z + eff_stack_h
        z_hi_cav = max(rim_z + 0.05, floor_z + 0.14)
        if bool(allow_stable_stacking):
            z_hi_cav = max(z_hi_cav, stack_z_cap + 0.05)

        zmax_cav, obs_cav = build_world_heightfield(
            list(rec.views.values()),
            bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
            z_min_m=floor_z - 0.03,
            z_max_m=z_hi_cav,
            pitch_m=pitch,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        nx, ny = zmax_cav.shape
        gx_coords = in_x0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch
        gy_coords = in_y0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch
        gx, gy = np.meshgrid(gx_coords, gy_coords, indexing="ij")
        grid_xy = np.column_stack([gx.ravel(), gy.ravel()])
        obs_flat = obs_cav.ravel()
        zmax_flat = zmax_cav.ravel()

        vis_mask, cert_cams = self._compute_cavity_visibility(
            rec.views,
            grid_xy,
            obs_flat,
            floor_z_m=floor_z,
        )
        zmax_cav, obs_cav, vis_mask, cert_cams, used_region_mem = self._merge_cavity_heightfield_with_memory(
            rid,
            rec.cursor,
            grid_xy,
            zmax_cav,
            obs_cav,
            vis_mask,
            cert_cams,
            use_merged_region_memory=use_merged_region_memory,
        )
        obs_flat = obs_cav.ravel()
        zmax_flat = zmax_cav.ravel()

        # Exact interior polygon mask & edge distance when registered with mask/polygon geometry
        has_interior_poly = bool(
            receptacle.interior_polygon_xy_m is not None and len(receptacle.interior_polygon_xy_m) >= 3
        )
        if has_interior_poly:
            in_poly_mask, poly_wall_margins = _points_in_polygon_and_edge_dist(
                grid_xy,
                receptacle.interior_polygon_xy_m,  # type: ignore[arg-type]
            )
            vis_frac = float(np.mean(vis_mask[in_poly_mask])) if np.any(in_poly_mask) else 0.0
        else:
            in_poly_mask = np.ones(len(grid_xy), dtype=bool)
            poly_wall_margins = None
            vis_frac = float(np.mean(vis_mask)) if len(vis_mask) > 0 else 0.0

        # Build optional workspace-reach constraint evaluator (bounds intersected with union of reach circles)
        reach_filter_applied = False
        norm_reach_bounds: tuple[float, float, float, float] | None = None
        norm_reach_circles: list[tuple[float, float, float, float]] = []
        if reachable_xy_bounds_m is not None:
            rb = [float(v) for v in reachable_xy_bounds_m]
            if len(rb) != 4 or not all(math.isfinite(v) for v in rb):
                raise ValueError("reachable_xy_bounds_m must be 4 finite floats (x_min, x_max, y_min, y_max)")
            norm_reach_bounds = (min(rb[0], rb[1]), max(rb[0], rb[1]), min(rb[2], rb[3]), max(rb[2], rb[3]))
            reach_filter_applied = True
        if reachable_circles_xy_m is not None:
            circles_list = list(reachable_circles_xy_m)
            if circles_list:
                for c_spec in circles_list:
                    if not isinstance(c_spec, Mapping) or "center_xy_m" not in c_spec or "max_radius_m" not in c_spec:
                        raise ValueError("Each reachable_circles_xy_m entry requires center_xy_m and max_radius_m")
                    c_xy = c_spec["center_xy_m"]
                    if len(c_xy) < 2:
                        raise ValueError("reachable_circles_xy_m center_xy_m requires (x, y)")
                    bx_r, by_r = float(c_xy[0]), float(c_xy[1])
                    r_max = float(c_spec["max_radius_m"])
                    r_min = float(c_spec.get("min_radius_m", 0.0) or 0.0)
                    if not (math.isfinite(bx_r) and math.isfinite(by_r) and math.isfinite(r_max) and math.isfinite(r_min)):
                        raise ValueError("reachable_circles_xy_m parameters must be finite")
                    if r_max <= 0.0 or r_min < 0.0 or r_min > r_max:
                        raise ValueError("reachable_circles_xy_m requires 0 <= min_radius_m <= max_radius_m and max_radius_m > 0")
                    norm_reach_circles.append((bx_r, by_r, r_min, r_max))
                reach_filter_applied = True

        def _eval_reach_mask(pts_xy: np.ndarray) -> np.ndarray:
            rm = np.ones(len(pts_xy), dtype=bool)
            if norm_reach_bounds is not None:
                rx0, rx1, ry0, ry1 = norm_reach_bounds
                rm &= (
                    (pts_xy[:, 0] >= rx0 - 1e-9)
                    & (pts_xy[:, 0] <= rx1 + 1e-9)
                    & (pts_xy[:, 1] >= ry0 - 1e-9)
                    & (pts_xy[:, 1] <= ry1 + 1e-9)
                )
            if norm_reach_circles:
                circ_union = np.zeros(len(pts_xy), dtype=bool)
                for bx_r, by_r, r_min, r_max in norm_reach_circles:
                    d_c = np.hypot(pts_xy[:, 0] - bx_r, pts_xy[:, 1] - by_r)
                    circ_union |= (d_c >= r_min - 1e-9) & (d_c <= r_max + 1e-9)
                rm &= circ_union
            return rm

        reach_mask = _eval_reach_mask(grid_xy)
        reachable_cell_count = int(np.sum(in_poly_mask & reach_mask))

        # Collect occupied interior obstacle XY points (above floor + 15 mm, excluding robot capsules)
        occ_z_thr = floor_z + 0.015
        occ_cell_mask = in_poly_mask & obs_flat & (zmax_flat > occ_z_thr)
        # Subtract baseline static interior heightfield if available so container bottom ribs/liners aren't obstacles
        base_hf = rec.snapshot.region_baseline_heightfields.get(rid)
        if base_hf is not None and np.any(occ_cell_mask):
            bz_g, bo_g = base_hf
            # Match the 5 mm baseline heightfield over the full 6-8 mm cell footprint (`3x3` max)
            # so sub-cell wall pixels at `in_x0`/`in_x1` do not alias into phantom interior obstacles.
            bz_cov = ndimage.maximum_filter(np.where(bo_g, bz_g, -1e9), size=3, mode="nearest")
            bo_cov = ndimage.maximum_filter(bo_g.astype(np.uint8), size=3, mode="nearest") > 0
            ox0_b, _, oy0_b, _ = receptacle.outer_bounds_xy_m
            cand_idx = np.flatnonzero(occ_cell_mask)
            bix = np.floor((grid_xy[cand_idx, 0] - ox0_b) / 0.005).astype(int)
            biy = np.floor((grid_xy[cand_idx, 1] - oy0_b) / 0.005).astype(int)
            in_b = (bix >= 0) & (bix < bz_g.shape[0]) & (biy >= 0) & (biy < bz_g.shape[1])
            still_occ = np.ones(len(cand_idx), dtype=bool)
            if np.any(in_b):
                ib_i = np.flatnonzero(in_b)
                b_obs = bo_cov[bix[ib_i], biy[ib_i]]
                b_z = bz_cov[bix[ib_i], biy[ib_i]]
                # Keep if raised >= 14mm above empty baseline OR above floor + 15mm where baseline wasn't observed
                raised = (~b_obs) | ((zmax_flat[cand_idx[ib_i]] - b_z) >= 0.014)
                still_occ[ib_i] = raised
            occ_cell_mask[cand_idx[~still_occ]] = False

        occ_xy_list: list[np.ndarray] = []
        if np.any(occ_cell_mask):
            occ_xy_list.append(grid_xy[occ_cell_mask])

        # Also incorporate MVCC VolumetricClearanceField interior obstacles when available
        if clearance_field is not None and hasattr(clearance_field, "get_occupied_points_world"):
            try:
                cf_pts = clearance_field.get_occupied_points_world(
                    field_version=clearance_field_version,
                    exclude_support_z_m=occ_z_thr,
                    robot_link_capsules_world=robot_link_capsules_world,
                )
            except KeyError:
                cf_pts = np.empty((0, 3), dtype=np.float64)
            if len(cf_pts) > 0:
                cf_vox_m = float(getattr(clearance_field, "voxel_size_m", 0.010) or 0.010)
                # Exclude the half-voxel wall layer straddling interior bounds (`> 0.5 * voxel_size_m`)
                # so the container's own walls never leak into `occ_xy` as phantom interior obstacles.
                cf_wall_pad = max(0.004, 0.65 * cf_vox_m)
                in_cav = (
                    (cf_pts[:, 0] >= in_x0 + cf_wall_pad)
                    & (cf_pts[:, 0] <= in_x1 - cf_wall_pad)
                    & (cf_pts[:, 1] >= in_y0 + cf_wall_pad)
                    & (cf_pts[:, 1] <= in_y1 - cf_wall_pad)
                    & (cf_pts[:, 2] <= z_hi_cav)
                )
                if np.any(in_cav):
                    cf_cav_xy = cf_pts[in_cav, :2]
                    if has_interior_poly:
                        cf_in_p, cf_edge_d = _points_in_polygon_and_edge_dist(
                            cf_cav_xy,
                            receptacle.interior_polygon_xy_m,  # type: ignore[arg-type]
                        )
                        cf_cav_xy = cf_cav_xy[cf_in_p & (cf_edge_d >= cf_wall_pad)]
                    if len(cf_cav_xy) > 0:
                        occ_xy_list.append(cf_cav_xy)

        occ_xy = np.vstack(occ_xy_list) if occ_xy_list else np.empty((0, 2), dtype=np.float64)

        # Evaluate exact 2D Minkowski oriented rigid-body footprint clearance across candidate yaws
        cand_yaws = _candidate_placement_yaws(
            item_dx,
            item_dy,
            item_yaw_rad=item_yaw_rad,
            interior_polygon_xy_m=receptacle.interior_polygon_xy_m if has_interior_poly else None,
        )
        (
            best_xy,
            best_yaw,
            best_fp_wall,
            best_fp_obs,
            wall_margins,
            dists,
            reach_mask,
        ) = _evaluate_minkowski_footprint_grid(
            grid_xy,
            in_poly_mask,
            in_bounds=(in_x0, in_x1, in_y0, in_y1),
            interior_polygon_xy_m=receptacle.interior_polygon_xy_m if has_interior_poly else None,
            center_xy_m=receptacle.center_xy_m,
            pitch=pitch,
            hx=item_hx,
            hy=item_hy,
            yaws=cand_yaws,
            occ_xy=occ_xy,
            eval_reach_fn=_eval_reach_mask,
            reach_filter_applied=reach_filter_applied,
        )
        reachable_cell_count = int(np.sum(in_poly_mask & reach_mask))
        max_possible_wall = float(np.max(wall_margins[in_poly_mask])) if np.any(in_poly_mask) else 0.0
        max_fp_wall = float(np.max(best_fp_wall[in_poly_mask])) if np.any(in_poly_mask) else -1.0
        footprint_exceeds_receptacle = bool(max_fp_wall < -1e-6)

        # Hard physical Minkowski wall containment:
        # - Walled containers NEVER permit rigid-body wall overhang (`best_fp_wall >= 0.0`).
        # - Flat open surfaces enforce zero overhang whenever the item fits, and fall back to
        #   maximizing centered COM support when an elongated item exceeds the open surface span.
        # - Balanced (Tier 1) enforces caller's `min_wall_margin_m` as rigid-body footprint cushion
        #   (clamped cleanly to `max_fp_wall` for tight-fit containers so a 16.2 cm item in a
        #   16.8 cm box stays feasible at center while narrow pockets naturally classify as Tier 2).
        if receptacle.mode == "container":
            wall_fp_ok = best_fp_wall >= -1e-6
        elif not footprint_exceeds_receptacle:
            wall_fp_ok = best_fp_wall >= -1e-6
        else:
            wall_fp_ok = best_fp_wall >= (max_fp_wall - 0.005)
        bal_fp_wall_req = min(float(min_wall_margin_m), max(0.0, max_fp_wall - 1e-4)) if not footprint_exceeds_receptacle else (max_fp_wall - 0.005)

        # Compute balanced and tight obstacle-clearance parameters (center margin preserved for small items)
        bal_wall_req = min(float(min_wall_margin_m), max(0.0, max_possible_wall - 1e-4))
        bal_req_clr = max(float(min_clearance_m), 0.5 * item_r)
        bal_min_sep = max(2.0 * item_r, 0.035)

        if receptacle.mode == "surface":
            safe_surface_wall = max(float(min_wall_margin_m), min(0.85 * item_min_half, 0.032))
            tight_wall_req = min(safe_surface_wall, max(0.0, max_possible_wall - 1e-4))
            tight_req_clr = max(0.012, min(float(min_clearance_m), max(0.014, 0.70 * item_min_half)))
        else:
            tight_wall_req = min(
                float(min_wall_margin_m),
                max(0.006, 0.50 * item_min_half),
                max(0.0, max_possible_wall - 1e-4),
            )
            tight_req_clr = max(0.008, min(float(min_clearance_m), max(0.008, 0.55 * item_min_half)))
        tight_min_sep = max(min(item_dx, item_dy) + 0.006, 0.022)
        tight_obs_pen_cap = min(0.010, 0.45 * item_min_half)

        # Require visibility across the item's footprint disk (not just center pixel!) so slots
        # adjacent to occluded cavity halves cannot silently overhang unobserved volume.
        fp_vis_r = max(pitch, 0.75 * item_min_half)
        fp_r_cells = max(1, int(round(fp_vis_r / pitch)))
        fdr = np.arange(-fp_r_cells, fp_r_cells + 1)
        fgx, fgy = np.meshgrid(fdr, fdr, indexing="ij")
        fp_vis_disk = ((fgx * pitch) ** 2 + (fgy * pitch) ** 2 <= (fp_vis_r * fp_vis_r + 1e-9)).astype(np.float64)
        vis_2d_f = (vis_mask & in_poly_mask).reshape(nx, ny).astype(np.float64)
        in_2d_f = in_poly_mask.reshape(nx, ny).astype(np.float64)
        fp_vis_num = ndimage.convolve(vis_2d_f, fp_vis_disk, mode="constant", cval=0.0)
        fp_vis_den = np.maximum(1.0, ndimage.convolve(in_2d_f, fp_vis_disk, mode="constant", cval=0.0))
        fp_vis_ok = vis_mask & ((fp_vis_num / fp_vis_den).ravel() >= 0.80)

        if pack_mode == "tight":
            eff_wall_req = tight_wall_req
            req_clr = tight_req_clr
            min_slot_sep = tight_min_sep
            unconstrained_floor_feasible = (
                in_poly_mask
                & fp_vis_ok
                & wall_fp_ok
                & (wall_margins >= tight_wall_req)
                & ((dists >= tight_req_clr) | (best_fp_obs >= 0.0))
                & (best_fp_obs >= -tight_obs_pen_cap)
            )
        else:
            eff_wall_req = bal_wall_req
            req_clr = bal_req_clr
            min_slot_sep = bal_min_sep
            unconstrained_floor_feasible = (
                in_poly_mask
                & fp_vis_ok
                & wall_fp_ok
                & (best_fp_wall >= bal_fp_wall_req - 1e-6)
                & (wall_margins >= bal_wall_req)
                & ((dists >= bal_req_clr) | (best_fp_obs >= float(min_clearance_m) - 1e-6))
                & (best_fp_obs >= -1e-6)
            )

        feasible = unconstrained_floor_feasible & reach_mask
        floor_filtered_by_reach = int(np.sum(unconstrained_floor_feasible & (~reach_mask)))

        tight_fb_unconstrained = (
            in_poly_mask
            & fp_vis_ok
            & wall_fp_ok
            & (wall_margins >= tight_wall_req)
            & ((dists >= tight_req_clr) | (best_fp_obs >= 0.0))
            & (best_fp_obs >= -tight_obs_pen_cap)
            if use_progressive_tight
            else np.zeros_like(feasible)
        )
        tight_fb_feasible = tight_fb_unconstrained & reach_mask
        if use_progressive_tight:
            floor_filtered_by_reach = max(
                floor_filtered_by_reach,
                int(np.sum(tight_fb_unconstrained & (~reach_mask))),
            )

        any_bare_feasible = bool(np.any(feasible) or (use_progressive_tight and np.any(tight_fb_feasible)))
        # Fail closed when cavity is occluded before proposing any floor or stacked slots
        if not any_bare_feasible and vis_frac < 0.25:
            return DropSlotProposalVerdict(
                decision="occluded_unknown",
                region_id=rid,
                slots=(),
                visible_cavity_fraction=round(vis_frac, 4),
                receptacle=receptacle,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason="receptacle_cavity_occluded_cannot_certify_drop_slots",
                missing_evidence=(f"unoccluded_cavity_view:{rid}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"unoccluded_cavity_view:{rid}",),
                    target_entity_id=None,
                    region_id=rid,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        receptacle.center_xy_m[0],
                        receptacle.center_xy_m[1],
                        rim_z + 0.32,
                    ),
                    reason=f"Inspect interior of '{rid}' from above to find collision-free drop slots.",
                ),
                metrics={
                    "occupied_interior_cells": int(len(occ_xy)),
                    "visible_cavity_fraction": round(vis_frac, 4),
                    "packing_mode": pack_mode,
                    "allow_tight_fallback": bool(use_progressive_tight),
                    "allow_stable_stacking": bool(allow_stable_stacking),
                    "reach_filter_applied": bool(reach_filter_applied),
                    "reachable_cell_count": int(reachable_cell_count),
                    "filtered_out_by_reach_count": int(floor_filtered_by_reach),
                    "has_interior_polygon": bool(has_interior_poly),
                    "item_footprint_xy_m": [round(float(item_dx), 5), round(float(item_dy), 5)],
                    "item_yaw_rad": round(float(item_yaw_rad), 5) if item_yaw_rad is not None else None,
                    "footprint_minkowski_enforced": True,
                    "footprint_exceeds_receptacle": bool(footprint_exceeds_receptacle),
                },
            )

        cx_r, cy_r = receptacle.center_xy_m
        dist_center = np.hypot(best_xy[:, 0] - cx_r, best_xy[:, 1] - cy_r)
        eff_clearance = np.minimum(best_fp_obs, best_fp_wall + 0.025)
        bal_scores = eff_clearance + 0.45 * best_fp_wall - 0.12 * dist_center
        # Prioritize exact oriented obstacle clearance + Minkowski wall clearance + gentle centering
        tight_scores = 0.55 * np.minimum(best_fp_obs, 0.12) + 0.40 * np.minimum(best_fp_wall, 0.08) - 0.08 * dist_center
        scores = tight_scores if pack_mode == "tight" else bal_scores

        max_slots_i = max(1, int(max_slots))
        release_z = (rim_z + 0.035) if receptacle.mode == "container" else (floor_z + 0.045)
        chosen: list[DropSlot3D] = []
        chosen_xy: list[np.ndarray] = []

        def _pick_floor_tier(
            cand_mask: np.ndarray,
            tier_scores: np.ndarray,
            sep_m: float,
            tier_label: str,
            score_cap: float | None = None,
        ) -> int:
            cand_idx_t = np.flatnonzero(cand_mask)
            if len(cand_idx_t) == 0:
                return 0
            order_t = cand_idx_t[np.argsort(tier_scores[cand_idx_t])[::-1]]
            added = 0
            for idx_c in order_t:
                if len(chosen) >= max_slots_i:
                    break
                xy_c = best_xy[idx_c]
                x_c, y_c = float(xy_c[0]), float(xy_c[1])
                if any(math.hypot(x_c - float(p[0]), y_c - float(p[1])) < sep_m for p in chosen_xy):
                    continue
                local_z = float(zmax_flat[idx_c]) if obs_flat[idx_c] and np.isfinite(zmax_flat[idx_c]) else floor_z
                drop_z = max(floor_z + 0.020, min(rim_z + 0.015, local_z + 0.015))
                sc_val = float(tier_scores[idx_c])
                if score_cap is not None:
                    sc_val = min(sc_val, float(score_cap))
                chosen_xy.append(xy_c)
                chosen.append(
                    DropSlot3D(
                        slot_index=len(chosen),
                        drop_xyz_m=(round(float(xy_c[0]), 5), round(float(xy_c[1]), 5), round(float(drop_z), 5)),
                        release_z_m=round(float(release_z), 5),
                        wall_margin_m=round(float(wall_margins[idx_c]), 5),
                        clearance_m=round(float(dists[idx_c]), 5),
                        visibility="visible",
                        score=round(sc_val, 5),
                        certifying_camera_id=cert_cams[idx_c],
                        is_stacked=False,
                        placement_mode="floor",
                        support_surface_z_m=round(float(local_z), 5),
                        slot_tier=tier_label,
                        recommended_yaw_rad=round(float(best_yaw[idx_c]), 5),
                        footprint_wall_clearance_m=round(float(best_fp_wall[idx_c]), 5),
                    )
                )
                added += 1
            return added

        cand_indices = np.flatnonzero(feasible)
        _pick_floor_tier(feasible, scores, min_slot_sep, "bare_surface")

        # Tier 2 progressive fallback: tight_bare_fallback only if Tier 1 balanced bare_surface < max_slots
        if use_progressive_tight and len(chosen) < max_slots_i:
            min_t1_score = min((s.score for s in chosen), default=None)
            _pick_floor_tier(
                tight_fb_feasible,
                tight_scores,
                tight_min_sep,
                "tight_bare_fallback",
                score_cap=(float(min_t1_score) - 0.02) if min_t1_score is not None else None,
            )

        # Tier 3: Optional flat-top stable second-layer stacking when bare slots are below max_slots
        stack_wall_req = tight_wall_req if (pack_mode == "tight" or use_progressive_tight) else bal_wall_req
        stack_req_clr = tight_req_clr if (pack_mode == "tight" or use_progressive_tight) else bal_req_clr
        stack_min_sep = tight_min_sep if (pack_mode == "tight" or use_progressive_tight) else bal_min_sep
        stacked_candidates_checked = 0
        stacked_filtered_by_reach = 0
        if bool(allow_stable_stacking) and len(chosen) < max_slots_i and vis_frac >= 0.25:
            vis_grid = vis_mask.reshape(nx, ny)
            stab_r = max(0.014, min(0.024, 0.50 * item_min_half))
            r_cells = max(1, int(round(stab_r / pitch)))
            dr_vals = np.arange(-r_cells, r_cells + 1)
            dgx, dgy = np.meshgrid(dr_vals, dr_vals, indexing="ij")
            disk_rel = (dgx * pitch) ** 2 + (dgy * pitch) ** 2 <= (stab_r * stab_r + 1e-9)
            disk_total = max(1, int(np.sum(disk_rel)))

            stack_cands: list[tuple[float, int, float, float]] = []  # (score, flat_idx, support_z, stack_clr)
            min_floor_score = min((s.score for s in chosen), default=None)

            # Vectorized O(nx*ny) disk flatness & drop-off filter via scipy.ndimage
            in_poly_2d = in_poly_mask.reshape(nx, ny)
            wall_fp_2d = wall_fp_ok.reshape(nx, ny)
            wall_m_2d = wall_margins.reshape(nx, ny)
            valid_z_2d = obs_cav & np.isfinite(zmax_cav)
            cand_2d = (
                valid_z_2d
                & vis_grid
                & in_poly_2d
                & wall_fp_2d
                & (wall_m_2d >= stack_wall_req)
                & (zmax_cav > occ_z_thr)
                & (zmax_cav <= stack_z_cap)
            )
            stacked_candidates_checked = int(np.sum(cand_2d))
            if stacked_candidates_checked > 0:
                fp_f64 = disk_rel.astype(np.float64)
                obs_f64 = valid_z_2d.astype(np.float64)
                z_clean = np.where(valid_z_2d, zmax_cav, 0.0)
                disk_cnt = ndimage.convolve(obs_f64, fp_f64, mode="constant", cval=0.0)
                disk_sum = ndimage.convolve(z_clean, fp_f64, mode="constant", cval=0.0)
                disk_sum2 = ndimage.convolve(z_clean * z_clean, fp_f64, mode="constant", cval=0.0)
                safe_cnt = np.maximum(disk_cnt, 1.0)
                disk_mean = disk_sum / safe_cnt
                disk_var = np.maximum(0.0, disk_sum2 / safe_cnt - disk_mean * disk_mean)
                disk_std = np.sqrt(disk_var)
                disk_max = ndimage.maximum_filter(
                    np.where(valid_z_2d, zmax_cav, -1e9), footprint=disk_rel, mode="constant", cval=-1e9
                )
                disk_min = ndimage.minimum_filter(
                    np.where(valid_z_2d, zmax_cav, 1e9), footprint=disk_rel, mode="constant", cval=1e9
                )
                flat_2d = (
                    cand_2d
                    & (disk_cnt >= max(4.0, 0.70 * float(disk_total) - 1e-9))
                    & ((disk_max - zmax_cav) <= 0.010)
                    & ((zmax_cav - disk_min) <= 0.012)
                    & ((disk_max - disk_min) <= 0.014)
                    & (disk_std <= 0.006)
                )
                flat_ix, flat_iy = np.nonzero(flat_2d)
                if len(flat_ix) > 0:
                    flat_idx = flat_ix * ny + flat_iy
                    flat_z = zmax_cav[flat_ix, flat_iy]
                    flat_std = disk_std[flat_ix, flat_iy]
                    # Pre-filter all cells taller than min(flat_z) + 0.012 ONCE (sorted by Z desc)
                    min_fz = float(np.min(flat_z))
                    tall_mask = in_poly_mask & obs_flat & (zmax_flat > (min_fz + 0.012))
                    tall_xy = grid_xy[tall_mask]
                    tall_z = zmax_flat[tall_mask]
                    # Group flat survivors by 2 mm Z bins so we build at most a few tiny 2D cKDTrees!
                    z_bins = np.round(flat_z * 500.0).astype(np.int64)
                    h_clr_arr = np.minimum(wall_margins[flat_idx] + 0.025, 0.25)
                    if len(tall_xy) > 0:
                        for zb in np.unique(z_bins):
                            sel_b = z_bins == zb
                            z_rep = float(np.min(flat_z[sel_b]))
                            higher_t = tall_z > (z_rep + 0.012)
                            if not np.any(higher_t):
                                continue
                            h_tree = cKDTree(
                                tall_xy[higher_t], balanced_tree=False, compact_nodes=False, leafsize=24
                            )
                            h_clr_arr[sel_b] = h_tree.query(grid_xy[flat_idx[sel_b]], k=1)[0]

                    for loc_k in range(len(flat_idx)):
                        h_clr = float(h_clr_arr[loc_k])
                        if h_clr < stack_req_clr:
                            continue
                        idx_f = int(flat_idx[loc_k])
                        if not reach_mask[idx_f]:
                            stacked_filtered_by_reach += 1
                            continue
                        z_c = float(flat_z[loc_k])
                        w_m = float(wall_margins[idx_f])
                        z_d_std = float(flat_std[loc_k])
                        flatness_bonus = max(0.0, 1.0 - (z_d_std / 0.006))
                        h_above_floor = max(0.0, z_c - floor_z)
                        raw_s = (
                            0.05 * flatness_bonus
                            + 0.25 * min(w_m, 0.06)
                            + 0.15 * min(h_clr, 0.06)
                            - 0.15 * h_above_floor
                            - 0.04 * float(dist_center[idx_f])
                        )
                        if min_floor_score is not None:
                            raw_s = min(raw_s, float(min_floor_score) - 0.05)
                        stack_cands.append((float(raw_s), idx_f, z_c, float(h_clr)))

            stack_cands.sort(key=lambda item: item[0], reverse=True)
            for s_score, idx_f, sup_z_c, h_clr in stack_cands:
                if len(chosen) >= max_slots_i:
                    break
                xy_c = best_xy[idx_f]
                if any(float(np.linalg.norm(xy_c - prev_xy)) < stack_min_sep for prev_xy in chosen_xy):
                    continue
                drop_z_s = sup_z_c + 0.015
                rel_z_s = max(release_z, sup_z_c + 0.045)
                chosen_xy.append(xy_c)
                chosen.append(
                    DropSlot3D(
                        slot_index=len(chosen),
                        drop_xyz_m=(round(float(xy_c[0]), 5), round(float(xy_c[1]), 5), round(float(drop_z_s), 5)),
                        release_z_m=round(float(rel_z_s), 5),
                        wall_margin_m=round(float(wall_margins[idx_f]), 5),
                        clearance_m=round(float(h_clr), 5),
                        visibility="visible",
                        score=round(float(s_score), 5),
                        certifying_camera_id=cert_cams[idx_f],
                        is_stacked=True,
                        placement_mode="stable_stack",
                        support_surface_z_m=round(float(sup_z_c), 5),
                        slot_tier="stacked_fallback",
                        recommended_yaw_rad=round(float(best_yaw[idx_f]), 5),
                        footprint_wall_clearance_m=round(float(best_fp_wall[idx_f]), 5),
                    )
                )

        # Strictly order bare_surface -> tight_bare_fallback -> stacked_fallback and re-index
        if chosen:
            _tier_ord = {"bare_surface": 0, "tight_bare_fallback": 1, "stacked_fallback": 2}
            chosen.sort(key=lambda s: (_tier_ord.get(s.slot_tier, 3), -float(s.score)))
            chosen = [
                DropSlot3D(
                    slot_index=i_s,
                    drop_xyz_m=s.drop_xyz_m,
                    release_z_m=s.release_z_m,
                    wall_margin_m=s.wall_margin_m,
                    clearance_m=s.clearance_m,
                    visibility=s.visibility,
                    score=s.score,
                    certifying_camera_id=s.certifying_camera_id,
                    is_stacked=s.is_stacked,
                    placement_mode=s.placement_mode,
                    support_surface_z_m=s.support_surface_z_m,
                    slot_tier=s.slot_tier,
                    recommended_yaw_rad=s.recommended_yaw_rad,
                    footprint_wall_clearance_m=s.footprint_wall_clearance_m,
                )
                for i_s, s in enumerate(chosen)
            ]

        filtered_out_by_reach_count = int(floor_filtered_by_reach + stacked_filtered_by_reach)
        if not chosen:
            is_unreachable = bool(
                reach_filter_applied and (filtered_out_by_reach_count > 0 or reachable_cell_count == 0)
            )
            too_big = bool(receptacle.mode == "container" and footprint_exceeds_receptacle)
            partially_occluded = bool(not too_big and not is_unreachable and vis_frac < 0.75)
            if too_big:
                fail_decision = "full"
                fail_reason = "item_footprint_exceeds_receptacle_interior"
            elif is_unreachable:
                fail_decision = "unreachable"
                fail_reason = "no_reachable_interior_drop_slot_available"
            elif partially_occluded:
                fail_decision = "occluded_unknown"
                fail_reason = "receptacle_partially_occluded_cannot_certify_full"
            else:
                fail_decision = "full"
                fail_reason = (
                    "no_collision_free_or_stable_stack_drop_slot_available"
                    if bool(allow_stable_stacking)
                    else "no_collision_free_interior_drop_slot_available"
                )
            fail_missing: tuple[str, ...] = (f"unoccluded_cavity_view:{rid}",) if partially_occluded else ()
            fail_reobs = (
                ReobservationHint(
                    missing_evidence=(f"unoccluded_cavity_view:{rid}",),
                    target_entity_id=None,
                    region_id=rid,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        receptacle.center_xy_m[0],
                        receptacle.center_xy_m[1],
                        rim_z + 0.32,
                    ),
                    reason=(
                        f"Only {vis_frac * 100.0:.0f}% of '{rid}' cavity is visible; acquire an unoccluded "
                        "view before concluding the receptacle is full."
                    ),
                )
                if partially_occluded
                else None
            )
            return DropSlotProposalVerdict(
                decision=fail_decision,
                region_id=rid,
                slots=(),
                visible_cavity_fraction=round(vis_frac, 4),
                receptacle=receptacle,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason=fail_reason,
                missing_evidence=fail_missing,
                reobservation_hint=fail_reobs,
                metrics={
                    "occupied_interior_cells": int(len(occ_xy)),
                    "visible_cavity_fraction": round(vis_frac, 4),
                    "required_clearance_m": round(req_clr, 5),
                    "required_wall_margin_m": round(eff_wall_req, 5),
                    "packing_mode": pack_mode,
                    "allow_tight_fallback": bool(use_progressive_tight),
                    "allow_stable_stacking": bool(allow_stable_stacking),
                    "max_stack_height_m": round(float(eff_stack_h), 5) if bool(allow_stable_stacking) else None,
                    "stacked_candidates_checked": int(stacked_candidates_checked),
                    "reach_filter_applied": bool(reach_filter_applied),
                    "reachable_cell_count": int(reachable_cell_count),
                    "filtered_out_by_reach_count": int(filtered_out_by_reach_count),
                    "has_interior_polygon": bool(has_interior_poly),
                    "item_footprint_xy_m": [round(float(item_dx), 5), round(float(item_dy), 5)],
                    "item_yaw_rad": round(float(item_yaw_rad), 5) if item_yaw_rad is not None else None,
                    "footprint_minkowski_enforced": True,
                    "footprint_exceeds_receptacle": bool(footprint_exceeds_receptacle),
                    "max_footprint_wall_clearance_m": round(float(max_fp_wall), 5),
                    "auto_derived_from_entity": bool(auto_derived_from_entity),
                },
            )

        bare_cnt = sum(1 for s in chosen if s.slot_tier == "bare_surface")
        tight_fb_cnt = sum(1 for s in chosen if s.slot_tier == "tight_bare_fallback")
        floor_cnt = bare_cnt + tight_fb_cnt
        stacked_cnt = sum(1 for s in chosen if s.is_stacked)
        if stacked_cnt == 0:
            ok_reason = (
                "progressive_tight_drop_slots_certified"
                if (tight_fb_cnt > 0 and bare_cnt == 0)
                else "collision_free_drop_slots_certified"
            )
        elif floor_cnt == 0:
            ok_reason = "stable_stack_drop_slots_certified"
        else:
            ok_reason = "collision_free_and_stacked_drop_slots_certified"

        return DropSlotProposalVerdict(
            decision="ok",
            region_id=rid,
            slots=tuple(chosen),
            visible_cavity_fraction=round(vis_frac, 4),
            receptacle=receptacle,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            reason=ok_reason,
            metrics={
                "occupied_interior_cells": int(len(occ_xy)),
                "feasible_cell_count": int(len(cand_indices)),
                "item_radius_m": round(float(item_r), 5),
                "visible_cavity_fraction": round(vis_frac, 4),
                "packing_mode": pack_mode,
                "allow_tight_fallback": bool(use_progressive_tight),
                "allow_stable_stacking": bool(allow_stable_stacking),
                "floor_slot_count": int(floor_cnt),
                "stacked_slot_count": int(stacked_cnt),
                "bare_surface_slot_count": int(bare_cnt),
                "tight_bare_fallback_slot_count": int(tight_fb_cnt),
                "stacked_fallback_slot_count": int(stacked_cnt),
                "required_clearance_m": round(req_clr, 5),
                "required_wall_margin_m": round(eff_wall_req, 5),
                "used_merged_region_memory": used_region_mem is not None,
                "merged_region_observation_revision": (
                    int(used_region_mem.observation_cursor.revision) if used_region_mem is not None else None
                ),
                "reach_filter_applied": bool(reach_filter_applied),
                "reachable_cell_count": int(reachable_cell_count),
                "filtered_out_by_reach_count": int(filtered_out_by_reach_count),
                "has_interior_polygon": bool(has_interior_poly),
                "item_footprint_xy_m": [round(float(item_dx), 5), round(float(item_dy), 5)],
                "item_yaw_rad": round(float(item_yaw_rad), 5) if item_yaw_rad is not None else None,
                "footprint_minkowski_enforced": True,
                "footprint_exceeds_receptacle": bool(footprint_exceeds_receptacle),
                "max_footprint_wall_clearance_m": round(float(max_fp_wall), 5),
                "auto_derived_from_entity": bool(auto_derived_from_entity),
                **(
                    {"footprint_overhang_m": round(float(-max_fp_wall), 5)}
                    if (receptacle.mode == "surface" and footprint_exceeds_receptacle)
                    else {}
                ),
            },
        )

