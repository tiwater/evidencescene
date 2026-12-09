"""Crowded-pile unmerging, mask-free 3D connected-component clustering, and mask proposal extraction."""

from __future__ import annotations

import heapq
import math
import re
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from evidencescene.volumetric.geometry_ops import (
    _backproject_view_points,
    _backproject_view_points_with_rc,
    _detect_cavity_and_interior_split,
    _is_cluster_receptacle_body,
    _is_underside_gap_observed_free,
    _is_vertical_gap_solid_bridge,
    _normalize_unmerge_mode,
    _points_in_receptacle_xy,
    _resolve_local_support_plane,
    _split_vertical_air_gap_3d,
    _xy_overlap_ratio,
    _xy_pca_extents,
    fit_oriented_box_3d,
)
from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    EntityMaskHint2D,
    OrientedBox3D,
    _fast_lab_signature,
    _fast_quantiles_1d,
    _lab_similarity,
)


def _unmerge_crowded_pile_cluster(
    pts_w: np.ndarray,
    rgb_u8: np.ndarray,
    cam_indices: np.ndarray,
    *,
    cell_m: float = 0.006,
    min_cluster_points: int = 16,
    min_span_m: float = 0.072,
    max_span_m: float | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None:
    """Split a merged crowded-pile 3D cluster into individual touching objects without over-splitting single solids.

    Combines two physical cues on a fine top-surface 2D XY height + CIE-Lab grid:
      1. Core-seeded chromatic + height-step separation (splits touching objects of distinct Lab chroma
         or distinct flat top elevations while remaining immune to side-wall shading and anti-aliased seams);
      2. Same-color height-valley / multi-dome downhill watershed (splits touching same-color rounded/domed
         objects separated by an explicit >= 8 mm vertical valley or XY pinch).

    Strict anti-over-segmentation guards reject any split that yields thin strips (< 18 mm minor extent),
    concentric caps/necks (< 22 mm XY centroid separation), or noisy low-contrast textures.
    """
    eff_min_pts = max(10, int(min_cluster_points))
    if len(pts_w) < max(24, 2 * eff_min_pts):
        return None
    xy = pts_w[:, :2]
    z = pts_w[:, 2]
    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    span_x = x_max - x_min
    span_y = y_max - y_min
    max_s = max(span_x, span_y)
    if max_s < float(min_span_m) or min(span_x, span_y) < 0.022:
        return None
    if max_span_m is not None and max_s > float(max_span_m):
        return None

    pitch = max(0.0055, min(0.006, float(cell_m)), max_s / 44.0)
    nx = max(4, min(48, int(math.floor(span_x / pitch)) + 1))
    ny = max(4, min(48, int(math.floor(span_y / pitch)) + 1))
    ix = np.clip(np.floor((xy[:, 0] - x_min) / pitch).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((xy[:, 1] - y_min) / pitch).astype(np.int32), 0, ny - 1)

    z_grid = np.full((ny, nx), -np.inf, dtype=np.float64)
    np.maximum.at(z_grid, (iy, ix), z)
    occ_raw = np.isfinite(z_grid)
    if int(occ_raw.sum()) < 10:
        return None

    # Compute top-surface CIE-Lab mean per cell (within 12 mm of local z_max to avoid dark side-wall shadows)
    pt_zmax = z_grid[iy, ix]
    top_sel = (pt_zmax - z) <= 0.012
    if not np.any(top_sel):
        top_sel = np.ones(len(pts_w), dtype=bool)
    lab_top = cv2.cvtColor(
        np.ascontiguousarray(rgb_u8[top_sel], dtype=np.uint8).reshape(1, -1, 3),
        cv2.COLOR_RGB2LAB,
    ).reshape(-1, 3).astype(np.float64)
    lab_sum = np.zeros((ny, nx, 3), dtype=np.float64)
    lab_cnt = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(lab_sum, (iy[top_sel], ix[top_sel]), lab_top)
    np.add.at(lab_cnt, (iy[top_sel], ix[top_sel]), 1)
    has_lab = lab_cnt > 0
    lab_mean = np.zeros((ny, nx, 3), dtype=np.float64)
    lab_mean[has_lab] = lab_sum[has_lab] / lab_cnt[has_lab, None]

    # Close 1-cell interior stride subsampling holes via vectorized 3x3 neighbor average (zero Python per-hole loop!)
    occ = ndimage.binary_closing(occ_raw, structure=np.ones((3, 3), dtype=bool))
    holes = occ & (~occ_raw)
    if np.any(holes):
        k3 = np.ones((3, 3), dtype=np.float64)
        occ_f = occ_raw.astype(np.float64)
        cnt_z = ndimage.convolve(occ_f, k3, mode="constant", cval=0.0)
        sum_z = ndimage.convolve(np.where(occ_raw, z_grid, 0.0), k3, mode="constant", cval=0.0)
        fill_ok = holes & (cnt_z > 0.5)
        if np.any(fill_ok):
            z_grid[fill_ok] = sum_z[fill_ok] / cnt_z[fill_ok]
            has_l_f = has_lab.astype(np.float64)
            cnt_l = ndimage.convolve(has_l_f, k3, mode="constant", cval=0.0)
            fill_l = fill_ok & (cnt_l > 0.5)
            if np.any(fill_l):
                for ch_i in range(3):
                    sum_l = ndimage.convolve(np.where(has_lab, lab_mean[:, :, ch_i], 0.0), k3, mode="constant", cval=0.0)
                    lab_mean[fill_l, ch_i] = sum_l[fill_l] / cnt_l[fill_l]
                has_lab[fill_l] = True
        bad_h = holes & (~fill_ok)
        if np.any(bad_h):
            occ[bad_h] = False

    # Reject hollow annular rings (bowls/cups/bins whose interior floor is below foreground threshold)
    filled_occ = ndimage.binary_fill_holes(occ)
    interior_void = filled_occ & (~occ)
    if int(np.sum(interior_void)) >= max(4, int(0.18 * int(np.sum(filled_occ)))):
        return None

    # Cue 1: 4-neighbor top-surface chroma-Lab & height-step boundary detection
    max_dlab = np.zeros((ny, nx), dtype=np.float64)
    max_dz = np.zeros((ny, nx), dtype=np.float64)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0_s, r1_s = max(0, -dr), ny - max(0, dr)
        c0_s, c1_s = max(0, -dc), nx - max(0, dc)
        r0_n, r1_n = max(0, dr), ny - max(0, -dr)
        c0_n, c1_n = max(0, dc), nx - max(0, -dc)
        both = occ[r0_s:r1_s, c0_s:c1_s] & occ[r0_n:r1_n, c0_n:c1_n]
        if not np.any(both):
            continue
        z_s = z_grid[r0_s:r1_s, c0_s:c1_s]
        z_n = z_grid[r0_n:r1_n, c0_n:c1_n]
        dz_b = np.abs(z_s[both] - z_n[both])
        l_s = lab_mean[r0_s:r1_s, c0_s:c1_s]
        l_n = lab_mean[r0_n:r1_n, c0_n:c1_n]
        dl_b = l_s[both] - l_n[both]
        # OpenCV Lab uint8: L_u8 = 2.55*L_cie; weight L lightly for shadow invariance
        dlab_b = np.sqrt(0.06 * (dl_b[:, 0] ** 2) + (dl_b[:, 1] ** 2) + (dl_b[:, 2] ** 2))
        cur_dz = max_dz[r0_s:r1_s, c0_s:c1_s]
        cur_dlab = max_dlab[r0_s:r1_s, c0_s:c1_s]
        cur_dz[both] = np.maximum(cur_dz[both], dz_b)
        cur_dlab[both] = np.maximum(cur_dlab[both], dlab_b)

    core = occ & (max_dlab < 18.0) & (max_dz < 0.012)
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    core_lbl, n_core = ndimage.label(core, structure=struct4)

    reg_grid = np.zeros((ny, nx), dtype=np.int32)
    valid_cores: list[int] = []
    if n_core >= 2:
        c_counts = np.bincount(core_lbl.ravel())
        valid_cores = [int(cid) for cid in range(1, len(c_counts)) if int(c_counts[cid]) >= 3]
        if len(valid_cores) > 16:
            valid_cores.sort(key=lambda cid: int(c_counts[cid]), reverse=True)
            valid_cores = valid_cores[:16]

    if len(valid_cores) >= 2:
        # Multi-source priority expansion seeded ONLY from core frontier cells adjacent to unassigned `occ` (~5x faster!)
        seed_lab: dict[int, np.ndarray] = {}
        seed_z: dict[int, float] = {}
        heap: list[tuple[float, int, int, int]] = []
        best_cost = np.full((ny, nx), np.inf, dtype=np.float64)
        non_core_occ = occ & (~core)
        has_non_core_nbr = ndimage.binary_dilation(non_core_occ, structure=np.ones((3, 3), dtype=bool))
        for new_id, old_cid in enumerate(valid_cores, start=1):
            cmask = core_lbl == old_cid
            reg_grid[cmask] = new_id
            seed_lab[new_id] = lab_mean[cmask].mean(axis=0)
            seed_z[new_id] = float(np.median(z_grid[cmask]))
            best_cost[cmask] = 0.0
            frontier = cmask & has_non_core_nbr
            rs, cs = np.nonzero(frontier)
            for r_i, c_i in zip(rs.tolist(), cs.tolist()):
                heapq.heappush(heap, (0.0, new_id, r_i, c_i))

        nbrs8 = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))
        while heap:
            cost, lid, r_i, c_i = heapq.heappop(heap)
            if cost > best_cost[r_i, c_i] + 1e-12:
                continue
            s_lab = seed_lab[lid]
            s_z = seed_z[lid]
            for dr, dc, step_w in nbrs8:
                nr, nc = r_i + dr, c_i + dc
                if not (0 <= nr < ny and 0 <= nc < nx) or not occ[nr, nc]:
                    continue
                if reg_grid[nr, nc] == lid and best_cost[nr, nc] == 0.0:
                    continue
                dl_v = lab_mean[nr, nc] - s_lab
                dlab_v = math.sqrt(0.06 * dl_v[0] * dl_v[0] + dl_v[1] * dl_v[1] + dl_v[2] * dl_v[2])
                dz_v = abs(float(z_grid[nr, nc]) - s_z)
                ncost = cost + 0.35 * step_w + (dlab_v / 14.0) + (dz_v / 0.014)
                if ncost < best_cost[nr, nc]:
                    best_cost[nr, nc] = ncost
                    reg_grid[nr, nc] = lid
                    heapq.heappush(heap, (ncost, lid, nr, nc))

        # Validate & merge adjacent Cue-1 regions that lack genuine chromatic/height separation or real 2D extent
        reg_ids = sorted(int(v) for v in np.unique(reg_grid) if int(v) > 0)
        parent: dict[int, int] = {rid: rid for rid in reg_ids}
        cluster_z_min = float(z.min())

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _reg_stats(rid_set: set[int]) -> dict[str, Any]:
            gmask = np.isin(reg_grid, list(rid_set)) if len(rid_set) > 1 else (reg_grid == next(iter(rid_set)))
            pmask = gmask[iy, ix]
            p_xy = xy[pmask]
            n_pts = int(np.sum(pmask))
            if n_pts < 3:
                return {"n_pts": n_pts, "minor": 0.0, "major": 0.0, "cx": 0.0, "cy": 0.0, "lab_mean": np.zeros(3), "lab_std": 99.0, "z_med": 0.0, "z_iqr": 99.0, "z_min": 0.0}
            e_min, e_maj = _xy_pca_extents(p_xy, pad_m=pitch)
            cx_r, cy_r = float(np.median(p_xy[:, 0])), float(np.median(p_xy[:, 1]))
            l_cells = lab_mean[gmask & has_lab]
            if len(l_cells) > 0:
                l_mu = l_cells.mean(axis=0)
                dl_c = l_cells - l_mu[None, :]
                l_std = float(np.sqrt(np.mean(0.06 * dl_c[:, 0] ** 2 + dl_c[:, 1] ** 2 + dl_c[:, 2] ** 2)))
            else:
                l_mu = np.zeros(3)
                l_std = 99.0
            z_cells = z_grid[gmask]
            q25, q50, q75 = _fast_quantiles_1d(z_cells, (0.25, 0.50, 0.75))
            return {
                "n_pts": n_pts,
                "minor": e_min,
                "major": e_maj,
                "cx": cx_r,
                "cy": cy_r,
                "lab_mean": l_mu,
                "lab_std": l_std,
                "z_med": q50,
                "z_iqr": q75 - q25,
                "z_min": float(np.min(z[pmask])),
            }

        # Iteratively merge pairs that fail contrast / minimum extent / centroid separation guards (cached per root!)
        stats_cache: dict[int, tuple[frozenset[int], dict[str, Any]]] = {}
        for _ in range(len(reg_ids)):
            groups: dict[int, set[int]] = {}
            for rid in reg_ids:
                groups.setdefault(_find(rid), set()).add(rid)
            roots = sorted(groups.keys())
            if len(roots) <= 1:
                break
            stats: dict[int, dict[str, Any]] = {}
            for rt in roots:
                key_s = frozenset(groups[rt])
                cached = stats_cache.get(rt)
                if cached is not None and cached[0] == key_s:
                    stats[rt] = cached[1]
                else:
                    st_val = _reg_stats(groups[rt])
                    stats_cache[rt] = (key_s, st_val)
                    stats[rt] = st_val
            merged_any = False
            # First merge any undersized fragment into its closest neighbor
            for rt in roots:
                st = stats[rt]
                if st["n_pts"] < eff_min_pts or st["minor"] < 0.018 or st["major"] < 0.020:
                    best_other = min(
                        (o for o in roots if o != rt),
                        key=lambda o: math.hypot(st["cx"] - stats[o]["cx"], st["cy"] - stats[o]["cy"]),
                    )
                    parent[_find(rt)] = _find(best_other)
                    merged_any = True
                    break
            if merged_any:
                continue
            # Then verify pairwise separation between every remaining pair
            for i in range(len(roots)):
                for j in range(i + 1, len(roots)):
                    ra, rb = roots[i], roots[j]
                    sa, sb = stats[ra], stats[rb]
                    cdist = math.hypot(sa["cx"] - sb["cx"], sa["cy"] - sb["cy"])
                    dl_ab = sa["lab_mean"] - sb["lab_mean"]
                    dlab_ab = math.sqrt(0.06 * dl_ab[0] ** 2 + dl_ab[1] ** 2 + dl_ab[2] ** 2)
                    color_sep = (dlab_ab >= 24.0) and (dlab_ab >= 1.5 * max(sa["lab_std"], sb["lab_std"], 5.0))
                    dz_ab = abs(sa["z_med"] - sb["z_med"])
                    tall_s, short_s = (sa, sb) if sa["z_med"] >= sb["z_med"] else (sb, sa)
                    # Reject splitting a cantilevered upper branch off a same-color tall post (`short.z_min >> tall.z_min`)
                    not_cantilever_arm = (short_s["z_min"] - tall_s["z_min"]) <= 0.035
                    rel_h = max(tall_s["z_med"] - cluster_z_min, 0.05)
                    height_sep = (
                        (dz_ab >= max(0.018, 0.18 * rel_h))
                        and not_cantilever_arm
                        and (sa["z_iqr"] <= 0.025)
                        and (sb["z_iqr"] <= 0.025)
                    )
                    if cdist < 0.022 or not (color_sep or height_sep):
                        parent[_find(rb)] = _find(ra)
                        merged_any = True
                        break
                if merged_any:
                    break
            if not merged_any:
                break

        # Compact final Cue-1 labels (recover all occupied cells if Cue 1 merged back to a single region)
        remap: dict[int, int] = {}
        new_grid = np.zeros_like(reg_grid)
        for rid in reg_ids:
            root = _find(rid)
            if root not in remap:
                remap[root] = len(remap) + 1
            new_grid[reg_grid == rid] = remap[root]
        if len(remap) <= 1:
            new_grid[occ] = 1
        else:
            unassigned = occ & (new_grid == 0)
            if np.any(unassigned) and np.any(new_grid > 0):
                _, (nr, nc) = ndimage.distance_transform_edt(new_grid == 0, return_indices=True)
                new_grid[unassigned] = new_grid[nr[unassigned], nc[unassigned]]
        reg_grid = new_grid
    else:
        reg_grid[occ] = 1

    # Cue 2: Same-color multi-dome / height-valley downhill watershed on any still-large sub-region
    final_masks: list[np.ndarray] = []
    cue1_ids = sorted(int(v) for v in np.unique(reg_grid) if int(v) > 0)
    nbrs8 = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))

    for cid in cue1_ids:
        sub_occ = reg_grid == cid
        sub_pmask = sub_occ[iy, ix]
        n_sub_pts = int(np.sum(sub_pmask))
        if n_sub_pts < max(24, 2 * eff_min_pts):
            final_masks.append(sub_occ)
            continue
        sub_xy = xy[sub_pmask]
        sub_span = max(float(sub_xy[:, 0].max() - sub_xy[:, 0].min()), float(sub_xy[:, 1].max() - sub_xy[:, 1].min()))
        if sub_span < float(min_span_m):
            final_masks.append(sub_occ)
            continue

        # Normalized Gaussian smoothing of heightfield inside `sub_occ`
        z_fill = np.where(sub_occ, z_grid, 0.0)
        w_num = ndimage.gaussian_filter(z_fill, sigma=0.75, mode="nearest")
        w_den = ndimage.gaussian_filter(sub_occ.astype(np.float64), sigma=0.75, mode="nearest")
        z_smooth = np.where(sub_occ & (w_den > 1e-6), w_num / np.maximum(w_den, 1e-6), -np.inf)

        win = max(3, int(round(0.026 / pitch)) | 1)
        z_dil = ndimage.maximum_filter(z_smooth, size=win, mode="constant", cval=-np.inf)
        is_peak = sub_occ & np.isfinite(z_smooth) & (z_smooth >= (z_dil - 1e-6))
        pk_lbl, n_pk = ndimage.label(is_peak, structure=np.ones((3, 3), dtype=np.int32))
        if n_pk < 2:
            final_masks.append(sub_occ)
            continue

        raw_peaks: list[tuple[float, int, int]] = []
        for pid in range(1, n_pk + 1):
            prs, pcs = np.nonzero(pk_lbl == pid)
            pr = int(round(float(np.mean(prs))))
            pc = int(round(float(np.mean(pcs))))
            if not sub_occ[pr, pc]:
                best_k = int(np.argmax(z_smooth[prs, pcs]))
                pr, pc = int(prs[best_k]), int(pcs[best_k])
            raw_peaks.append((float(z_smooth[pr, pc]), pr, pc))
        raw_peaks.sort(key=lambda item: item[0], reverse=True)

        kept_peaks: list[tuple[float, int, int]] = []
        for pz, pr, pc in raw_peaks:
            ok_peak = True
            for qz, qr, qc in kept_peaks:
                dist_m = math.hypot((pr - qr) * pitch, (pc - qc) * pitch)
                if dist_m < 0.026:
                    ok_peak = False
                    break
                n_samp = max(10, int(round(2.5 * math.hypot(pr - qr, pc - qc))))
                ts = np.linspace(0.0, 1.0, n_samp)
                srs = np.clip(np.rint(pr + ts * (qr - pr)).astype(np.int32), 0, ny - 1)
                scs = np.clip(np.rint(pc + ts * (qc - pc)).astype(np.int32), 0, nx - 1)
                mid_occ = sub_occ[srs[1:-1], scs[1:-1]]
                # Require a continuously observed surface bridge with a genuine >= 9 mm height valley
                # (never split flat boxes across sparse subsampling holes or hollow annular rims!)
                if float(np.mean(mid_occ)) < 0.65:
                    ok_peak = False
                    break
                mid_zs = z_smooth[srs[1:-1][mid_occ], scs[1:-1][mid_occ]]
                if len(mid_zs) < 2:
                    ok_peak = False
                    break
                z_saddle = float(np.min(mid_zs))
                valley_depth = min(pz, qz) - z_saddle
                if valley_depth < 0.009:
                    ok_peak = False
                    break
            if ok_peak:
                kept_peaks.append((pz, pr, pc))
            if len(kept_peaks) >= 12:
                break

        if len(kept_peaks) < 2:
            final_masks.append(sub_occ)
            continue

        # Downhill watershed from surviving dome peaks
        ws_lbl = np.zeros((ny, nx), dtype=np.int32)
        ws_cost = np.full((ny, nx), np.inf, dtype=np.float64)
        ws_heap: list[tuple[float, int, int, int]] = []
        for pid, (_, pr, pc) in enumerate(kept_peaks, start=1):
            ws_lbl[pr, pc] = pid
            ws_cost[pr, pc] = 0.0
            heapq.heappush(ws_heap, (0.0, pid, pr, pc))
        while ws_heap:
            cost, pid, r_i, c_i = heapq.heappop(ws_heap)
            if cost > ws_cost[r_i, c_i] + 1e-12:
                continue
            zc = float(z_smooth[r_i, c_i])
            for dr, dc, step_w in nbrs8:
                nr, nc = r_i + dr, c_i + dc
                if not (0 <= nr < ny and 0 <= nc < nx) or not sub_occ[nr, nc]:
                    continue
                zn = float(z_smooth[nr, nc])
                uphill = max(0.0, zn - zc)
                ncost = cost + 12.0 * uphill + 0.0015 * step_w
                if ncost < ws_cost[nr, nc]:
                    ws_cost[nr, nc] = ncost
                    ws_lbl[nr, nc] = pid
                    heapq.heappush(ws_heap, (ncost, pid, nr, nc))

        valid_pids: list[int] = []
        for pid in range(1, len(kept_peaks) + 1):
            bmask = ws_lbl == pid
            bpmask = bmask[iy, ix]
            if int(np.sum(bpmask)) < eff_min_pts:
                continue
            e_min, e_maj = _xy_pca_extents(xy[bpmask], pad_m=pitch)
            if e_min >= 0.018 and e_maj >= 0.020:
                valid_pids.append(pid)

        if len(valid_pids) < 2:
            final_masks.append(sub_occ)
            continue

        # Reassign any unassigned/invalid cells in `sub_occ` to nearest valid peak
        valid_set = set(valid_pids)
        orphans = sub_occ & (~np.isin(ws_lbl, valid_pids))
        if np.any(orphans):
            ors, ocs = np.nonzero(orphans)
            pk_rc = np.array([(kept_peaks[p - 1][1], kept_peaks[p - 1][2]) for p in valid_pids], dtype=np.float64)
            o_rc = np.column_stack([ors, ocs]).astype(np.float64)
            d2 = np.sum((o_rc[:, None, :] - pk_rc[None, :, :]) ** 2, axis=2)
            nearest = np.argmin(d2, axis=1)
            for k_i, (r_o, c_o) in enumerate(zip(ors.tolist(), ocs.tolist())):
                ws_lbl[r_o, c_o] = valid_pids[int(nearest[k_i])]

        for pid in valid_pids:
            final_masks.append(ws_lbl == pid)

    if len(final_masks) < 2:
        return None

    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for fmask in final_masks:
        psel = fmask[iy, ix]
        if int(np.sum(psel)) >= eff_min_pts:
            parts.append((pts_w[psel], rgb_u8[psel], cam_indices[psel]))
    if len(parts) < 2:
        return None
    return parts



def _cluster_mask_free_3d(
    pts_w: np.ndarray,
    rgb_u8: np.ndarray,
    cam_indices: np.ndarray,
    *,
    voxel_size_m: float = 0.008,
    min_cluster_points: int = 16,
    max_entities: int = 32,
    views: Sequence[CalibratedViewAdapter] | None = None,
    sub_rc: np.ndarray | None = None,
    view_sub_shapes: Sequence[tuple[int, int]] | None = None,
    unmerge_crowded_clusters: str | bool = "auto",
    receptacle_bounds_xy: Sequence[tuple[float, float, float, float]] = (),
) -> list[dict[str, Any]]:
    """Fast 2D-XY column connected-component clustering with vertical air-gap & concave-cavity splitting.

    Grouping in 2D XY avoids splitting steep vertical box walls or concave bowl rims caused by
    oblique RGB-D depth stepping, while image-space scanline bridging prevents oblique viewing
    angles from slicing a continuous flat/sloped top face into thin parallel strips without ever
    bridging across background gaps or vertical air gaps.
    """
    if len(pts_w) < min_cluster_points:
        return []
    xy = pts_w[:, :2]
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span_xy = np.maximum(xy_max - xy_min, 1e-4)
    eff_cell = max(float(voxel_size_m), float(span_xy[0]) / 160.0, float(span_xy[1]) / 160.0)

    ix = np.floor((xy[:, 0] - xy_min[0]) / eff_cell).astype(np.int32)
    iy = np.floor((xy[:, 1] - xy_min[1]) / eff_cell).astype(np.int32)
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    grid_2d = np.zeros((ny, nx), dtype=bool)
    grid_2d[iy, ix] = True

    # Image-space oblique scanline bridging: connect consecutive foreground pixels in the
    # same camera grid whose 3D horizontal step exceeds `eff_cell` (<= 30 mm) while remaining
    # vertically smooth (|dz| <= 18 mm). Never bridges across background tabletop pixels or Z air gaps.
    if sub_rc is not None and view_sub_shapes is not None and len(sub_rc) == len(pts_w):
        max_bridge_xy = min(0.032, max(0.024, eff_cell * 3.5))
        min_bridge_xy = eff_cell * 0.90
        max_bridge_dz = 0.018
        for cidx, (hs, ws) in enumerate(view_sub_shapes):
            if hs < 2 or ws < 2:
                continue
            sel = np.flatnonzero(cam_indices == cidx)
            if len(sel) < 2:
                continue
            rc_c = sub_rc[sel]
            idx_map = np.full((hs, ws), -1, dtype=np.int32)
            idx_map[rc_c[:, 0], rc_c[:, 1]] = sel
            for a_mat, b_mat in (
                (idx_map[:-1, :], idx_map[1:, :]),
                (idx_map[:, :-1], idx_map[:, 1:]),
            ):
                both = (a_mat >= 0) & (b_mat >= 0)
                if not np.any(both):
                    continue
                ia = a_mat[both]
                ib = b_mat[both]
                dp = pts_w[ib] - pts_w[ia]
                abs_dz = np.abs(dp[:, 2])
                dist_xy = np.hypot(dp[:, 0], dp[:, 1])
                ok = (dist_xy > min_bridge_xy) & (dist_xy <= max_bridge_xy) & (abs_dz <= max_bridge_dz)
                if not np.any(ok):
                    continue
                pa = xy[ia[ok]]
                pb = xy[ib[ok]]
                for alpha in (0.25, 0.50, 0.75):
                    mid = pa + alpha * (pb - pa)
                    mx = np.clip(np.floor((mid[:, 0] - xy_min[0]) / eff_cell).astype(np.int32), 0, nx - 1)
                    my = np.clip(np.floor((mid[:, 1] - xy_min[1]) / eff_cell).astype(np.int32), 0, ny - 1)
                    grid_2d[my, mx] = True

    lbl_2d, n_comp = ndimage.label(grid_2d, structure=np.ones((3, 3), dtype=np.int32))
    if n_comp == 0:
        return []

    pt_labels = lbl_2d[iy, ix]
    counts = np.bincount(pt_labels)
    valid_ids = [int(cid) for cid in range(1, len(counts)) if int(counts[cid]) >= int(min_cluster_points)]
    valid_ids.sort(key=lambda cid: int(counts[cid]), reverse=True)
    valid_ids = valid_ids[:max_entities]
    if not valid_ids:
        return []

    # Single O(N log N) sort partitions all candidate clusters without N_clusters full scans
    order = np.argsort(pt_labels, kind="mergesort")
    sorted_lbl = pt_labels[order]
    starts = np.searchsorted(sorted_lbl, valid_ids, side="left")
    ends = np.searchsorted(sorted_lbl, valid_ids, side="right")

    unmerge_mode = _normalize_unmerge_mode(unmerge_crowded_clusters)
    rec_boxes = tuple(tuple(float(v) for v in b[:4]) for b in (receptacle_bounds_xy or ()))

    def _in_any_receptacle(sub_pts: np.ndarray) -> bool:
        if not rec_boxes or len(sub_pts) == 0:
            return False
        mx = float(np.median(sub_pts[:, 0]))
        my = float(np.median(sub_pts[:, 1]))
        for rx0, rx1, ry0, ry1 in rec_boxes:
            if (rx0 - 0.005) <= mx <= (rx1 + 0.005) and (ry0 - 0.005) <= my <= (ry1 + 0.005):
                return True
        return False

    def _maybe_unmerge_span_bounds(sub_pts: np.ndarray, *, inside_cavity: bool = False) -> tuple[float, float | None] | None:
        if unmerge_mode == "off":
            return None
        in_rec = inside_cavity or _in_any_receptacle(sub_pts)
        if unmerge_mode == "receptacles":
            return (0.062, 0.85) if in_rec else None
        if unmerge_mode == "always":
            return (0.062, 0.85)
        # "auto": tight threshold inside receptacles/cavities, conservative tabletop span cap (skip giant room walls!)
        return (0.062, 0.70) if in_rec else (0.075, 0.45)

    unmerge_calls_done = 0

    def _run_unmerge_guarded(
        sub_pts: np.ndarray,
        sub_rgb: np.ndarray,
        sub_cam_idx: np.ndarray,
        *,
        min_pts: int,
        inside_cavity: bool,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None:
        nonlocal unmerge_calls_done
        bounds = _maybe_unmerge_span_bounds(sub_pts, inside_cavity=inside_cavity)
        if bounds is None:
            return None
        # Deterministic call cap (CPU-speed-independent reproducibility; replaces wall-clock cutoff)
        if unmerge_mode == "auto":
            max_auto_calls = 12 if inside_cavity else 8
            if unmerge_calls_done >= max_auto_calls:
                return None
        unmerge_calls_done += 1
        min_sp, max_sp = bounds
        return _unmerge_crowded_pile_cluster(
            sub_pts,
            sub_rgb,
            sub_cam_idx,
            cell_m=eff_cell,
            min_cluster_points=min_pts,
            min_span_m=min_sp,
            max_span_m=max_sp,
        )

    def _emit_with_cavity(
        sub_pts: np.ndarray,
        sub_rgb: np.ndarray,
        sub_cam_idx: np.ndarray,
        *,
        base_prov: tuple[str, ...],
        precomputed_cavity: tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray]]] | None = None,
    ) -> None:
        c_cams = np.unique(sub_cam_idx)
        if precomputed_cavity is not None:
            cavity, children = precomputed_cavity
        else:
            cavity, children = _detect_cavity_and_interior_split(sub_pts, sub_rgb, cell_m=max(0.008, eff_cell))
        keep_mask = cavity.pop("_container_keep_mask", None)
        if keep_mask is not None and int(np.sum(keep_mask)) >= min_cluster_points:
            clusters.append(
                {
                    "pts_w": sub_pts[keep_mask],
                    "rgb_u8": sub_rgb[keep_mask],
                    "cam_indices": c_cams,
                    "entity_id_hint": None,
                    "provenance": base_prov,
                    "cavity": cavity,
                }
            )
            for ch_pts, ch_rgb in children:
                unm_parts = _run_unmerge_guarded(
                    ch_pts,
                    ch_rgb,
                    np.zeros(len(ch_pts), dtype=np.int32),
                    min_pts=min(min_cluster_points, 12),
                    inside_cavity=True,
                )
                if unm_parts is not None:
                    for up_pts, up_rgb, _ in unm_parts:
                        clusters.append(
                            {
                                "pts_w": up_pts,
                                "rgb_u8": up_rgb,
                                "cam_indices": c_cams,
                                "entity_id_hint": None,
                                "provenance": ("rgbd_cavity_split", "rgbd_pile_unmerged"),
                                "cavity": {"is_concave_container": False, "pile_unmerged": True},
                            }
                        )
                else:
                    clusters.append(
                        {
                            "pts_w": ch_pts,
                            "rgb_u8": ch_rgb,
                            "cam_indices": c_cams,
                            "entity_id_hint": None,
                            "provenance": ("rgbd_cavity_split",),
                            "cavity": {"is_concave_container": False},
                        }
                    )
        else:
            is_cav = bool(cavity.get("is_concave_container", False))
            unm_parts = (
                None
                if is_cav
                else _run_unmerge_guarded(
                    sub_pts,
                    sub_rgb,
                    sub_cam_idx,
                    min_pts=min_cluster_points,
                    inside_cavity=False,
                )
            )
            if unm_parts is not None:
                unm_prov = tuple(dict.fromkeys((*base_prov, "rgbd_pile_unmerged")))
                for up_pts, up_rgb, up_cams in unm_parts:
                    clusters.append(
                        {
                            "pts_w": up_pts,
                            "rgb_u8": up_rgb,
                            "cam_indices": np.unique(up_cams),
                            "entity_id_hint": None,
                            "provenance": unm_prov,
                            "cavity": {"is_concave_container": False, "pile_unmerged": True},
                        }
                    )
            else:
                clusters.append(
                    {
                        "pts_w": sub_pts,
                        "rgb_u8": sub_rgb,
                        "cam_indices": c_cams,
                        "entity_id_hint": None,
                        "provenance": base_prov,
                        "cavity": cavity,
                    }
                )

    clusters: list[dict[str, Any]] = []
    for cid_idx, cid in enumerate(valid_ids):
        idx_slice = order[int(starts[cid_idx]) : int(ends[cid_idx])]
        c_pts = pts_w[idx_slice]
        c_rgb = rgb_u8[idx_slice]
        c_cam_arr = cam_indices[idx_slice]

        # Check concave container first so steep-walled bowl floors are never torn from their rims;
        # airborne layers strictly above the rim (or open-sided overhanging tiers where rays penetrate
        # the underside gap!) split cleanly in 3D!
        cavity0, children0 = _detect_cavity_and_interior_split(c_pts, c_rgb, cell_m=max(0.008, eff_cell))
        is_closed_bowl = bool(cavity0.get("is_concave_container", False))
        if is_closed_bowl and views:
            c_xy_med = np.median(c_pts[:, :2], axis=0)
            if _is_underside_gap_observed_free(
                float(c_xy_med[0]),
                float(c_xy_med[1]),
                float(cavity0["interior_floor_z_m"]),
                float(cavity0["rim_z_m"]),
                views,
            ):
                # Rays penetrate sideways underneath -> open-sided overhang/tier, NOT a closed bowl!
                is_closed_bowl = False
                cavity0 = {"is_concave_container": False}
                children0 = []
        if is_closed_bowl:
            rim_z = float(cavity0["rim_z_m"])
            above_mask = c_pts[:, 2] >= (rim_z + 0.026)
            if int(np.sum(above_mask)) >= min_cluster_points and int(np.sum(~above_mask)) >= min_cluster_points:
                below_max_z = float(c_pts[~above_mask, 2].max())
                above_min_z = float(c_pts[above_mask, 2].min())
                if (above_min_z - below_max_z) >= 0.022:
                    # Emit container below + recursively Z-split overhanging airborne layer above
                    _emit_with_cavity(c_pts[~above_mask], c_rgb[~above_mask], c_cam_arr[~above_mask], base_prov=("rgbd_cluster",))
                    for sp_pts, sp_rgb, sp_cams, _ in _split_vertical_air_gap_3d(
                        c_pts[above_mask],
                        c_rgb[above_mask],
                        c_cam_arr[above_mask],
                        xy_cell_m=eff_cell,
                        min_cluster_points=min_cluster_points,
                        views=views,
                    ):
                        _emit_with_cavity(sp_pts, sp_rgb, sp_cams, base_prov=("rgbd_z_gap_split",))
                    continue
            _emit_with_cavity(
                c_pts,
                c_rgb,
                c_cam_arr,
                base_prov=("rgbd_cluster",),
                precomputed_cavity=(cavity0, children0),
            )
            continue

        z_parts = _split_vertical_air_gap_3d(
            c_pts,
            c_rgb,
            c_cam_arr,
            xy_cell_m=eff_cell,
            min_cluster_points=min_cluster_points,
            views=views,
        )
        if len(z_parts) == 1:
            _emit_with_cavity(
                c_pts,
                c_rgb,
                c_cam_arr,
                base_prov=("rgbd_cluster",),
                precomputed_cavity=(cavity0, children0),
            )
        else:
            for sp_pts, sp_rgb, sp_cams, _ in z_parts:
                _emit_with_cavity(sp_pts, sp_rgb, sp_cams, base_prov=("rgbd_z_gap_split",))

    # Keep deterministic largest-first ordering capped at max_entities
    clusters.sort(key=lambda item: int(len(item["pts_w"])), reverse=True)
    return clusters[:max_entities]



def _estimate_monocular_2d_table_contacts(
    views_by_id: Mapping[str, CalibratedViewAdapter],
    mask_hints: Sequence[EntityMaskHint2D],
    covered_hint_indices: set[int],
    *,
    support_plane_z_m: float,
    roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Honest calibrated 2D-ray tabletop contact fallback for sparse/missing stereo depth masks.

    When stereo depth is missing or too sparse inside an external 2D mask/box cue, intersects
    the calibrated ray through the bottom edge of the 2D mask with ``z = support_plane_z_m``
    without EVER fabricating 3D object height Z or emitting a fake verified ``ObjectState3D``.
    """
    contacts: list[dict[str, Any]] = []
    for idx, hint in enumerate(mask_hints):
        if idx in covered_hint_indices:
            continue
        view = views_by_id.get(hint.camera_id)
        if view is None:
            continue
        h, w = view.height, view.width
        if hint.mask_bool_hw is not None:
            m = np.asarray(hint.mask_bool_hw, dtype=np.bool_)
            if m.shape != (h, w):
                continue
        else:
            x0, y0, x1, y1 = hint.bbox_xyxy  # type: ignore[misc]
            u0 = max(0, min(w, int(math.floor(x0))))
            u1 = max(0, min(w, int(math.ceil(x1))))
            v0 = max(0, min(h, int(math.floor(y0))))
            v1 = max(0, min(h, int(math.ceil(y1))))
            m = np.zeros((h, w), dtype=np.bool_)
            m[v0:v1, u0:u1] = True
        if view.exclude_mask is not None:
            m = m & (~np.asarray(view.exclude_mask, dtype=np.bool_))
        vs, us = np.nonzero(m)
        if len(vs) < 12:
            continue
        n_valid_depth = int(np.sum(view.effective_valid_mask() & m))
        v_cut = float(np.percentile(vs, 95))
        bot = vs >= (v_cut - 1.5)
        u_bot = float(np.median(us[bot]))
        v_bot = float(np.median(vs[bot]))
        K = view.intrinsics_3x3
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        d_cam = np.array([(u_bot - cx) / max(fx, 1e-6), (v_bot - cy) / max(fy, 1e-6), 1.0], dtype=np.float64)
        R = view.world_from_camera_4x4[:3, :3]
        o_w = view.world_from_camera_4x4[:3, 3]
        d_w = R @ d_cam
        if float(d_w[2]) >= -0.05:
            continue
        t_hit = (float(support_plane_z_m) - float(o_w[2])) / float(d_w[2])
        if not (view.min_depth_m <= t_hit <= view.max_depth_m):
            continue
        p_hit = o_w + t_hit * d_w
        if roi_bounds_m is not None:
            (rx0, rx1), (ry0, ry1), (rz0, rz1) = roi_bounds_m
            if not (float(rx0) <= p_hit[0] <= float(rx1) and float(ry0) <= p_hit[1] <= float(ry1)):
                continue
            if not (float(rz0) - 0.05 <= p_hit[2] <= float(rz1) + 0.05):
                continue
        w_px = float(np.percentile(us, 95) - np.percentile(us, 5))
        approx_w_m = max(0.005, w_px * t_hit / max(fx, 1e-6))
        contacts.append(
            {
                "entity_id_hint": hint.entity_id_hint,
                "hint_id": hint.hint_id or str(idx),
                "source_id": hint.source_id,
                "camera_id": hint.camera_id,
                "provenance": "monocular_2d_table_contact",
                "observability": "monocular_2d_table_contact",
                "contact_xyz_m": [round(float(p_hit[0]), 5), round(float(p_hit[1]), 5), round(float(p_hit[2]), 5)],
                "support_plane_z_m": round(float(support_plane_z_m), 5),
                "height_z_observed": False,
                "approx_width_m": round(approx_w_m, 5),
                "ray_depth_m": round(float(t_hit), 5),
                "mask_pixel_count": int(len(vs)),
                "valid_depth_pixel_count": n_valid_depth,
                "bottom_pixel_uv": [round(u_bot, 2), round(v_bot, 2)],
            }
        )
    return contacts



ANTI_SPLIT_3D_MODES: tuple[str, ...] = ("annotate", "merge", "off")


def _normalize_anti_split_mode(mode: str | bool | None) -> str:
    """Normalize ``anti_split_3d`` policy to one of ``annotate | merge | off``."""
    if mode is False:
        return "off"
    if mode is True or mode is None:
        return "annotate"
    norm = str(mode).strip().lower()
    if norm not in ANTI_SPLIT_3D_MODES:
        raise ValueError(f"Unsupported anti_split_3d mode {mode!r}; expected one of {ANTI_SPLIT_3D_MODES}")
    return norm


_INSTANCE_SUFFIX_RE = re.compile(r"_\d+$")
_ANON_ID_RE = re.compile(r"^(?:obj|res)_\d+$")


def _proposal_base_label(item: Mapping[str, Any]) -> str | None:
    """Normalize a proposal's semantic concept/base label (stripping numeric instance suffixes)."""
    cl = item.get("concept_label")
    if isinstance(cl, str) and cl.strip():
        return cl.strip().casefold()
    eh = item.get("entity_id_hint")
    if isinstance(eh, str) and eh.strip():
        norm = eh.strip().casefold()
        if _ANON_ID_RE.match(norm):
            return None
        stripped = _INSTANCE_SUFFIX_RE.sub("", norm).strip()
        return stripped if stripped else norm
    return None


def _proposal_vox_set(pts_w: np.ndarray, voxel_size_m: float) -> set[tuple[int, int, int]]:
    if len(pts_w) == 0:
        return set()
    vox = np.unique(np.floor(pts_w / max(float(voxel_size_m), 1e-3)).astype(np.int64), axis=0)
    return {(int(r[0]), int(r[1]), int(r[2])) for r in vox}


def detect_and_merge_3d_split_masks(
    proposals: Sequence[Mapping[str, Any]],
    *,
    anti_split_3d: str | bool = "annotate",
    support_plane_z_m: float | None = None,
    continuity_gap_m: float = 0.010,
    max_seam_dz_m: float = 0.010,
    min_seam_contact_pairs: int = 4,
    voxel_size_m: float = 0.008,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pure-3D physical-continuity check for adjacent/overlapping 2D semantic masks.

    Measures whether back-projected 3D mask point clouds share a smooth, continuous rigid
    surface (3D voxel overlap or <= ``continuity_gap_m`` seam with <= ``max_seam_dz_m``
    elevation step), excluding hollow-container enclosure and vertical stacking.

    Policies (strictly physics-honest, zero object-size heuristics):
      - ``"annotate"`` (default): never merges caller masks; surfaces honest 3D continuity
        evidence (``label_ambiguity=True``, ``physical_continuity_peers``, ``seam_gap_m``,
        ``seam_dz_m``, ``overlap_iomin``) so a downstream VLM or planner resolves identity.
      - ``"merge"``: explicit caller opt-in that merges all non-stacked, non-container-enclosing
        3D-continuous pairs into one rigid body while recording the same geometric evidence.
      - ``"off"``: no-op passthrough.
    """
    _ = support_plane_z_m  # retained in signature for backward compatibility; unused by pure-3D seam geometry
    mode = _normalize_anti_split_mode(anti_split_3d)
    items: list[dict[str, Any]] = [dict(p) for p in proposals]
    summary: dict[str, Any] = {
        "anti_split_3d": mode,
        "anti_split_merges": 0,
        "anti_split_merged_pairs": 0,
        "label_ambiguity_entities": 0,
    }
    n = len(items)
    if mode == "off" or n < 2:
        return items, summary

    gap_m = max(0.002, float(continuity_gap_m))
    dz_cap = max(0.002, float(max_seam_dz_m))
    min_pairs = max(2, int(min_seam_contact_pairs))
    eff_vox = max(0.004, float(voxel_size_m))

    # Precompute lightweight per-proposal 3D bounds & voxel sets
    meta: list[dict[str, Any]] = []
    for item in items:
        pts = np.asarray(item["pts_w"], dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            meta.append({"valid": False})
            continue
        zs = pts[:, 2]
        z_min, z_p10, z_p50, z_p90, z_max = _fast_quantiles_1d(zs, (0.0, 0.10, 0.50, 0.90, 1.0))
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        vox_set = item.get("vox_set")
        if vox_set is None:
            vox_set = _proposal_vox_set(pts, eff_vox)
        cav = item.get("cavity") or {}
        meta.append(
            {
                "valid": True,
                "pts": pts,
                "lo": lo,
                "hi": hi,
                "z_min": z_min,
                "z_p10": z_p10,
                "z_p50": z_p50,
                "z_p90": z_p90,
                "z_max": z_max,
                "vox_set": vox_set,
                "is_container": bool(cav.get("is_concave_container", False)),
                "obb": None,
            }
        )

    def _get_obb(idx: int) -> OrientedBox3D:
        m = meta[idx]
        if m["obb"] is None:
            m["obb"] = fit_oriented_box_3d(m["pts"], min_extent_m=max(0.006, eff_vox * 0.75))
        return m["obb"]

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Pre-pass: Reconcile redundant single-camera high-overlap lower-confidence same-concept
    # sub-fragments (e.g. an edge sliver sharing >= 70% of its 3D voxels with a larger, higher-
    # confidence mask of the exact same concept from the same camera exposure). Genuine side-by-side
    # touching or separated instances have low voxel overlap (<< 0.70) and stay untouched.
    suppressed_by: dict[int, tuple[int, float, float, float]] = {}
    for i in range(n):
        ma = meta[i]
        if not ma["valid"]:
            continue
        va = ma["vox_set"]
        if not va:
            continue
        base_a = _proposal_base_label(items[i])
        if base_a is None:
            continue
        cams_a = {str(c) for c in (items[i].get("camera_ids") or items[i].get("cameras") or ()) if str(c)}
        conf_a = float(items[i].get("confidence", 1.0))
        for j in range(i + 1, n):
            mb = meta[j]
            if not mb["valid"]:
                continue
            vb = mb["vox_set"]
            if not vb:
                continue
            base_b = _proposal_base_label(items[j])
            if base_b != base_a:
                continue
            if (
                ma["hi"][0] < mb["lo"][0]
                or mb["hi"][0] < ma["lo"][0]
                or ma["hi"][1] < mb["lo"][1]
                or mb["hi"][1] < ma["lo"][1]
                or ma["hi"][2] < mb["lo"][2]
                or mb["hi"][2] < ma["lo"][2]
            ):
                continue
            inter_v = len(va & vb)
            min_v = max(1, min(len(va), len(vb)))
            vox_iomin = float(inter_v) / float(min_v)
            if vox_iomin < 0.70:
                continue
            cams_b = {str(c) for c in (items[j].get("camera_ids") or items[j].get("cameras") or ()) if str(c)}
            conf_b = float(items[j].get("confidence", 1.0))
            if (len(va), conf_a) >= (len(vb), conf_b):
                l_idx, s_idx, l_m, s_m = i, j, ma, mb
                l_cams, s_cams, l_conf, s_conf = cams_a, cams_b, conf_a, conf_b
                l_vox_n, s_vox_n = len(va), len(vb)
            else:
                l_idx, s_idx, l_m, s_m = j, i, mb, ma
                l_cams, s_cams, l_conf, s_conf = cams_b, cams_a, conf_b, conf_a
                l_vox_n, s_vox_n = len(vb), len(va)
            if not (len(s_cams) == 1 and s_cams.issubset(l_cams)):
                continue
            vox_ratio = float(s_vox_n) / float(max(1, l_vox_n))
            if vox_ratio > 0.45:
                continue
            if not (s_conf <= l_conf - 0.15):
                continue
            if (
                abs(s_m["z_p50"] - l_m["z_p50"]) > 0.020
                or s_m["z_p10"] < l_m["z_min"] - 0.015
                or s_m["z_p90"] > l_m["z_max"] + 0.015
            ):
                continue
            prev_sup = suppressed_by.get(s_idx)
            if prev_sup is None or (len(meta[l_idx]["vox_set"]), l_conf) > (
                len(meta[prev_sup[0]]["vox_set"]),
                float(items[prev_sup[0]].get("confidence", 1.0)),
            ):
                suppressed_by[s_idx] = (l_idx, round(vox_iomin, 5), round(vox_ratio, 4), round(s_conf, 4))

    # Resolve transitive suppression chains cleanly to the ultimate primary proposal
    reconciled_by_primary: dict[int, list[tuple[int, float, float, float]]] = {}
    for s_idx in sorted(suppressed_by.keys()):
        target, viom, vrat, sconf = suppressed_by[s_idx]
        seen_chain = {s_idx}
        while target in suppressed_by and target not in seen_chain:
            seen_chain.add(target)
            target = suppressed_by[target][0]
        if target != s_idx and target not in suppressed_by:
            reconciled_by_primary.setdefault(target, []).append((s_idx, viom, vrat, sconf))

    # Track pair metrics for both merged/annotated continuous pairs and strict nested part-on-parent pairs
    continuous_pairs: list[tuple[int, int, float, float, float, bool]] = []
    nested_part_pairs: list[tuple[int, int, float, float, float, float]] = []
    for i in range(n):
        if i in suppressed_by:
            continue
        ma = meta[i]
        if not ma["valid"]:
            continue
        for j in range(i + 1, n):
            if j in suppressed_by:
                continue
            mb = meta[j]
            if not mb["valid"]:
                continue
            # Fast AABB pre-filter
            if (
                ma["hi"][0] + gap_m < mb["lo"][0]
                or mb["hi"][0] + gap_m < ma["lo"][0]
                or ma["hi"][1] + gap_m < mb["lo"][1]
                or mb["hi"][1] + gap_m < ma["lo"][1]
                or ma["hi"][2] + gap_m < mb["lo"][2]
                or mb["hi"][2] + gap_m < ma["lo"][2]
            ):
                continue

            # Compute 3D voxel IoMin
            va, vb = ma["vox_set"], mb["vox_set"]
            inter_v = len(va & vb)
            min_v = max(1, min(len(va), len(vb)))
            vox_iomin = float(inter_v) / float(min_v)

            obb_a = _get_obb(i)
            obb_b = _get_obb(j)
            area_a = obb_a.xy_area_m2()
            area_b = obb_b.xy_area_m2()

            # Exclusion Guard 1: Hollow-container / enclosing receptacle + interior item NEVER merges
            if area_a >= area_b:
                l_idx, s_idx, l_m, s_m, l_obb, s_obb, l_area, s_area = i, j, ma, mb, obb_a, obb_b, area_a, area_b
            else:
                l_idx, s_idx, l_m, s_m, l_obb, s_obb, l_area, s_area = j, i, mb, ma, obb_b, obb_a, area_b, area_a
            if l_area > 1.15 * max(s_area, 1e-6):
                ov_s_in_l = _xy_overlap_ratio(s_m["pts"], l_obb)
                if l_m["is_container"] and ov_s_in_l >= 0.45 and l_obb.contains_xy(s_obb.center_xyz_m[:2], margin_m=0.010) and vox_iomin < 0.45:
                    continue

            # Exclusion Guard 1b (es-3c4 / sira-wyea): Strict nested part/aperture enclosed inside a
            # much larger distinct-concept parent (e.g. recessed slot/hole/part on a parent box).
            # Prefer voxel-count ordering when one body is >=3x denser in occupied voxels so through-
            # hole depth bleed inflating a cutout's outer OBB never defeats parent/child ordering.
            # Same-base-label splits (e.g. "foo" & "foo_1") are NEVER exempted here.
            vol_a = float(np.prod(np.maximum(obb_a.extents_array(), 0.006)))
            vol_b = float(np.prod(np.maximum(obb_b.extents_array(), 0.006)))
            if max(len(va), len(vb)) >= 3 * max(1, min(len(va), len(vb))):
                if len(va) >= len(vb):
                    p_idx, c_idx, p_m, c_m, p_obb, c_obb, p_area, c_area = i, j, ma, mb, obb_a, obb_b, area_a, area_b
                else:
                    p_idx, c_idx, p_m, c_m, p_obb, c_obb, p_area, c_area = j, i, mb, ma, obb_b, obb_a, area_b, area_a
            elif max(vol_a, vol_b) >= 2.2 * max(min(vol_a, vol_b), 1e-9):
                if vol_a >= vol_b:
                    p_idx, c_idx, p_m, c_m, p_obb, c_obb, p_area, c_area = i, j, ma, mb, obb_a, obb_b, area_a, area_b
                else:
                    p_idx, c_idx, p_m, c_m, p_obb, c_obb, p_area, c_area = j, i, mb, ma, obb_b, obb_a, area_b, area_a
            else:
                p_idx, c_idx, p_m, c_m, p_obb, c_obb, p_area, c_area = l_idx, s_idx, l_m, s_m, l_obb, s_obb, l_area, s_area
            if (
                p_area > 1.15 * max(c_area, 1e-6)
                or len(p_m["vox_set"]) >= 3 * max(1, len(c_m["vox_set"]))
                or max(vol_a, vol_b) >= 2.2 * max(min(vol_a, vol_b), 1e-9)
            ):
                base_c = _proposal_base_label(items[c_idx])
                base_p = _proposal_base_label(items[p_idx])
                if base_c is not None and base_p is not None and base_c != base_p:
                    ov_c_in_p = _xy_overlap_ratio(c_m["pts"], p_obb)
                    p_ext = p_obb.extents_array()
                    c_ext = c_obb.extents_array()
                    p_vol = float(np.prod(np.maximum(p_ext, 0.006)))
                    c_vol = float(np.prod(np.maximum(c_ext, 0.006)))
                    area_ratio = c_area / max(p_area, 1e-9)
                    vol_ratio = c_vol / max(p_vol, 1e-9)
                    vox_ratio = len(c_m["vox_set"]) / float(max(1, len(p_m["vox_set"])))
                    compact_nested = (
                        area_ratio <= 0.35
                        and vox_ratio <= 0.35
                        and (vol_ratio <= 0.25 or (float(p_ext[2]) < 0.025 and area_ratio <= 0.25))
                    )
                    sparse_enclosed_part = (
                        vox_ratio <= 0.25
                        and area_ratio <= 0.75
                        and vox_iomin >= 0.40
                    )
                    p_c = p_obb.center_array()
                    p_R = p_obb.rotation_matrix()
                    p_h_pad = 0.5 * p_ext + max(0.015, 2.0 * eff_vox)
                    if (
                        (compact_nested or sparse_enclosed_part)
                        and ov_c_in_p >= 0.75
                        and p_obb.contains_xy(c_obb.center_xyz_m[:2], margin_m=0.010)
                        and c_m["z_p10"] >= p_m["z_min"] - 0.018
                        and c_m["z_p90"] <= p_m["z_max"] + 0.018
                    ):
                        local_c = (c_m["pts"] - p_c[None, :]) @ p_R
                        in_p_3d_frac = float(np.mean(np.all(np.abs(local_c) <= p_h_pad[None, :], axis=1)))
                        if in_p_3d_frac >= 0.75:
                            nested_part_pairs.append(
                                (
                                    c_idx,
                                    p_idx,
                                    round(vol_ratio, 4),
                                    round(area_ratio, 4),
                                    round(ov_c_in_p, 4),
                                    round(float(c_m["z_min"] - p_m["z_min"]), 5),
                                )
                            )
                            continue
                    # Exclusion Guard 1b-alcove: Distinct-concept movable item seated inside a much
                    # larger taller enclosing appliance alcove/bay/dispenser (open-fronted cavity
                    # where handle/front may protrude partially, and parent mask may or may not
                    # cover interior pixels). Never exempts same-base-label splits or equal-scale
                    # side-by-side touching peers.
                    if (
                        vol_ratio <= 0.38
                        and (vox_ratio <= 0.60 or (vox_ratio <= 0.75 and float(p_ext[2]) >= float(c_ext[2]) + 0.06))
                        and (area_ratio <= 0.55 or float(p_ext[2]) >= float(c_ext[2]) + 0.045)
                        and p_m["z_max"] >= c_m["z_p90"] + 0.025
                        and ov_c_in_p >= 0.45
                        and p_obb.contains_xy(c_obb.center_xyz_m[:2], margin_m=0.025)
                        and c_m["z_p10"] >= p_m["z_min"] - 0.025
                        and c_m["z_p90"] <= p_m["z_max"] + 0.018
                    ):
                        local_c = (c_m["pts"] - p_c[None, :]) @ p_R
                        if float(np.mean(np.all(np.abs(local_c) <= p_h_pad[None, :], axis=1))) >= 0.50:
                            continue

            if l_area > 1.15 * max(s_area, 1e-6):
                ov_s_in_l = _xy_overlap_ratio(s_m["pts"], l_obb)
                if (
                    l_area > 1.35 * max(s_area, 1e-6)
                    and ov_s_in_l >= 0.70
                    and l_obb.contains_xy(s_obb.center_xyz_m[:2], margin_m=-0.002)
                    and vox_iomin < 0.25
                    and (l_m["z_p90"] > s_m["z_p10"] + 0.025 or s_m["z_p90"] > l_m["z_p90"] + 0.012)
                ):
                    continue

            # Exclusion Guard 2: Vertically stacked objects (or distinct-concept items hanging
            # partly below a taller upper dispenser/sleeve) NEVER merge.
            up_m, lo_m, up_obb, lo_obb = (
                (ma, mb, obb_a, obb_b) if ma["z_p50"] >= mb["z_p50"] else (mb, ma, obb_b, obb_a)
            )
            if vox_iomin < 0.25:
                ov_vert = max(_xy_overlap_ratio(up_m["pts"], lo_obb), _xy_overlap_ratio(lo_m["pts"], up_obb))
                if (
                    up_m["z_p10"] >= lo_m["z_p90"] - 0.015
                    and up_m["z_p90"] > lo_m["z_p90"] + 0.015
                    and ov_vert >= 0.25
                ):
                    continue
                base_i_g2 = _proposal_base_label(items[i])
                base_j_g2 = _proposal_base_label(items[j])
                if (
                    base_i_g2 is not None
                    and base_j_g2 is not None
                    and base_i_g2 != base_j_g2
                    and up_m["z_p10"] >= lo_m["z_p50"] - 0.010
                    and up_m["z_p90"] > lo_m["z_p90"] + 0.045
                    and lo_m["z_p10"] < up_m["z_p10"] - 0.015
                    and _xy_overlap_ratio(lo_m["pts"], up_obb) >= 0.45
                ):
                    continue

            # Measure pure-3D continuity: voxel overlap OR smooth <= continuity_gap_m cKDTree seam
            if vox_iomin >= 0.25:
                seam_gap_m = 0.0
                seam_dz_m = 0.0
            else:
                # Clip both clouds to their expanded AABB intersection so cKDTree only touches the seam zone
                box_lo = np.maximum(ma["lo"], mb["lo"]) - gap_m
                box_hi = np.minimum(ma["hi"], mb["hi"]) + gap_m
                pa = ma["pts"]
                pb = mb["pts"]
                sa = pa[
                    (pa[:, 0] >= box_lo[0]) & (pa[:, 0] <= box_hi[0])
                    & (pa[:, 1] >= box_lo[1]) & (pa[:, 1] <= box_hi[1])
                    & (pa[:, 2] >= box_lo[2]) & (pa[:, 2] <= box_hi[2])
                ]
                sb = pb[
                    (pb[:, 0] >= box_lo[0]) & (pb[:, 0] <= box_hi[0])
                    & (pb[:, 1] >= box_lo[1]) & (pb[:, 1] <= box_hi[1])
                    & (pb[:, 2] >= box_lo[2]) & (pb[:, 2] <= box_hi[2])
                ]
                if len(sa) < min_pairs or len(sb) < min_pairs:
                    continue
                if len(sa) > len(sb):
                    q_pts, t_pts = sb, sa
                else:
                    q_pts, t_pts = sa, sb
                tree = cKDTree(t_pts, balanced_tree=False, compact_nodes=False, leafsize=24)
                dists, nn_idx = tree.query(q_pts, k=1, distance_upper_bound=gap_m)
                hits = np.isfinite(dists)
                n_hits = int(np.sum(hits))
                if n_hits < min_pairs:
                    continue
                n_uniq_t = int(len(np.unique(nn_idx[hits])))
                if n_uniq_t < max(2, min_pairs // 2):
                    continue
                seam_gap_m = float(np.median(dists[hits]))
                seam_dz_m = float(np.median(np.abs(q_pts[hits, 2] - t_pts[nn_idx[hits], 2])))
                if seam_dz_m > dz_cap:
                    continue

            should_merge = mode == "merge"
            continuous_pairs.append((i, j, seam_gap_m, seam_dz_m, vox_iomin, should_merge))
            if should_merge:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    if not continuous_pairs and not nested_part_pairs and not suppressed_by:
        return items, summary

    # Group connected components that will be merged (excluding reconciled overlap sub-fragments)
    comp_members: dict[int, list[int]] = {}
    for idx in range(n):
        if idx in suppressed_by:
            continue
        comp_members.setdefault(_find(idx), []).append(idx)

    # Collect nested parent/child maps first so disjoint sibling parts on the same parent container
    # that only graze via interior through-hole floor rays do not false-trigger peer ambiguity.
    comp_seam_stats: dict[int, list[tuple[float, float, float]]] = {}
    comp_peer_roots: dict[int, set[int]] = {}
    comp_peer_stats: dict[int, list[tuple[float, float, float]]] = {}
    comp_nested_parents: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    comp_nested_children: dict[int, set[int]] = {}
    for s_i, l_i, v_rat, a_rat, ov_xy, v_gap in nested_part_pairs:
        rs, rl = _find(s_i), _find(l_i)
        if rs != rl:
            comp_nested_parents.setdefault(rs, {})[rl] = (v_rat, a_rat, ov_xy, v_gap)
            comp_nested_children.setdefault(rl, set()).add(rs)

    merged_pair_count = 0
    for i, j, s_gap, s_dz, viom, did_merge in continuous_pairs:
        ri, rj = _find(i), _find(j)
        if ri == rj:
            comp_seam_stats.setdefault(ri, []).append((s_gap, s_dz, viom))
            if did_merge:
                merged_pair_count += 1
        else:
            par_i = comp_nested_parents.get(ri)
            par_j = comp_nested_parents.get(rj)
            if (
                par_i
                and par_j
                and (set(par_i.keys()) & set(par_j.keys()))
                and viom < 0.15
                and s_gap > 0.004
            ):
                ci_xy = _get_obb(i).center_xyz_m[:2]
                cj_xy = _get_obb(j).center_xyz_m[:2]
                if math.hypot(float(ci_xy[0]) - float(cj_xy[0]), float(ci_xy[1]) - float(cj_xy[1])) >= 0.030:
                    continue
            comp_peer_roots.setdefault(ri, set()).add(rj)
            comp_peer_roots.setdefault(rj, set()).add(ri)
            comp_peer_stats.setdefault(ri, []).append((s_gap, s_dz, viom))
            comp_peer_stats.setdefault(rj, []).append((s_gap, s_dz, viom))

    # First select deterministic primary label per component so peer names are resolved cleanly
    comp_primary_idx: dict[int, int] = {}
    comp_label_name: dict[int, str] = {}
    for root, members in comp_members.items():
        def _rank(k: int) -> tuple[int, int, float, str]:
            h_raw = items[k].get("entity_id_hint")
            h_str = str(h_raw).strip() if h_raw is not None and str(h_raw).strip() else ""
            pts_k = items[k].get("pts_w")
            n_pts = int(len(pts_k)) if pts_k is not None else 0
            conf_k = float(items[k].get("confidence", 1.0))
            return (1 if h_str else 0, n_pts, conf_k, "" if not h_str else h_str)

        best_k = max(members, key=_rank)
        comp_primary_idx[root] = best_k
        p_hint = items[best_k].get("entity_id_hint")
        comp_label_name[root] = str(p_hint).strip() if p_hint is not None and str(p_hint).strip() else f"proposal_{best_k}"

    out_items: list[dict[str, Any]] = []
    merges_done = 0
    ambiguity_count = 0
    for root in sorted(comp_members.keys()):
        members = comp_members[root]
        primary_k = comp_primary_idx[root]
        primary = items[primary_k]
        peer_roots = sorted(comp_peer_roots.get(root, ()))
        peer_labels = sorted({comp_label_name[pr] for pr in peer_roots})

        if len(members) == 1:
            single = dict(primary)
            nested_par = comp_nested_parents.get(root)
            nested_ch = comp_nested_children.get(root)
            rec_frags = reconciled_by_primary.get(primary_k)
            if peer_labels or nested_par or nested_ch or rec_frags:
                amb_meta = dict(single.get("anti_split_metrics") or {})
                if peer_labels:
                    p_stats = comp_peer_stats.get(root, [(0.0, 0.0, 0.0)])
                    amb_meta["label_ambiguity"] = True
                    amb_meta["anti_split_merged"] = False
                    amb_meta["physical_continuity_peers"] = peer_labels
                    amb_meta["seam_gap_m"] = round(float(min(s[0] for s in p_stats)), 5)
                    amb_meta["seam_dz_m"] = round(float(min(s[1] for s in p_stats)), 5)
                    amb_meta["overlap_iomin"] = round(float(max(s[2] for s in p_stats)), 5)
                    ambiguity_count += 1
                if rec_frags:
                    frag_hints = sorted(
                        {
                            str(items[fi].get("entity_id_hint")).strip()
                            if items[fi].get("entity_id_hint") is not None and str(items[fi].get("entity_id_hint")).strip()
                            else f"proposal_{fi}"
                            for fi, _, _, _ in rec_frags
                        }
                    )
                    amb_meta["reconciled_overlap_fragment_hints"] = frag_hints
                    amb_meta["reconciled_overlap_fragment_count"] = int(len(rec_frags))
                    amb_meta["reconciled_overlap_max_iomin"] = round(float(max(f[1] for f in rec_frags)), 5)
                if nested_par:
                    amb_meta["nested_part_of_labels"] = sorted({comp_label_name[pr] for pr in nested_par})
                    amb_meta["nested_part_of_details"] = {
                        comp_label_name[pr]: {
                            "volume_ratio": float(vals[0]),
                            "area_ratio": float(vals[1]),
                            "overlap_xy_ratio": float(vals[2]),
                            "vertical_gap_m": float(vals[3]),
                        }
                        for pr, vals in sorted(nested_par.items())
                    }
                if nested_ch:
                    amb_meta["nested_child_part_labels"] = sorted({comp_label_name[cr] for cr in nested_ch})
                single["anti_split_metrics"] = amb_meta
            out_items.append(single)
            continue

        merges_done += 1
        pts_u = np.vstack([np.asarray(items[k]["pts_w"], dtype=np.float64).reshape(-1, 3) for k in members])
        rgb_u = np.vstack([np.asarray(items[k]["rgb_u8"], dtype=np.uint8).reshape(-1, 3) for k in members])
        cams_u: list[str] = []
        hints_idx_u: list[int] = []
        prov_u: list[str] = []
        distinct_hints: list[str] = []
        primary_hint = primary.get("entity_id_hint")
        if primary_hint is not None and str(primary_hint).strip():
            distinct_hints.append(str(primary_hint).strip())
        other_hints: set[str] = set()
        max_conf = 0.0
        for k in members:
            it_k = items[k]
            max_conf = max(max_conf, float(it_k.get("confidence", 1.0)))
            for c_id in it_k.get("camera_ids") or it_k.get("cameras") or ():
                if c_id not in cams_u:
                    cams_u.append(str(c_id))
            for hi in it_k.get("hint_indices") or ():
                if int(hi) not in hints_idx_u:
                    hints_idx_u.append(int(hi))
            for pr in it_k.get("provenance") or ():
                if str(pr) not in prov_u:
                    prov_u.append(str(pr))
            hk = it_k.get("entity_id_hint")
            if hk is not None and str(hk).strip():
                hs = str(hk).strip()
                if hs not in distinct_hints:
                    other_hints.add(hs)
        distinct_hints.extend(sorted(other_hints))
        if "anti_split_3d_merged" not in prov_u:
            prov_u.append("anti_split_3d_merged")

        cavity_u, _ = _detect_cavity_and_interior_split(pts_u, rgb_u, cell_m=max(0.008, eff_vox))
        cavity_u.pop("_container_keep_mask", None)
        seams = comp_seam_stats.get(root, [(0.0, 0.0, 0.0)])
        min_gap = min(s[0] for s in seams)
        min_dz = min(s[1] for s in seams)
        max_iomin = max(s[2] for s in seams)
        has_label_amb = len(distinct_hints) >= 2 or bool(peer_labels)
        amb_meta = {
            "label_ambiguity": bool(has_label_amb),
            "anti_split_merged": True,
            "merged_entity_id_hints": distinct_hints,
            "merged_hint_count": int(len(members)),
            "seam_gap_m": round(float(min_gap), 5),
            "seam_dz_m": round(float(min_dz), 5),
            "overlap_iomin": round(float(max_iomin), 5),
        }
        if peer_labels:
            amb_meta["physical_continuity_peers"] = peer_labels
        if has_label_amb:
            ambiguity_count += 1

        out_items.append(
            {
                "pts_w": pts_u,
                "rgb_u8": rgb_u,
                "camera_ids": tuple(cams_u),
                "entity_id_hint": primary_hint,
                "hint_indices": tuple(hints_idx_u),
                "provenance": tuple(prov_u),
                "cavity": cavity_u,
                "confidence": max_conf,
                "anti_split_metrics": amb_meta,
            }
        )

    summary["anti_split_merges"] = int(merges_done)
    summary["anti_split_merged_pairs"] = int(merged_pair_count)
    summary["label_ambiguity_entities"] = int(ambiguity_count)
    summary["nested_part_pairs"] = int(len(nested_part_pairs))
    summary["reconciled_overlap_fragments"] = int(len(suppressed_by))
    return out_items, summary


def _extract_mask_proposals_3d(
    views_by_id: Mapping[str, CalibratedViewAdapter],
    mask_hints: Sequence[EntityMaskHint2D],
    *,
    support_plane_z_m: float,
    min_cluster_points: int = 12,
    voxel_size_m: float = 0.008,
    anti_split_3d: str | bool = "annotate",
    unrendered_open_backdrop: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Back-project external 2D masks/boxes with MAD denoising, multi-view merge, and 3D anti-split guard."""
    raw_props: list[dict[str, Any]] = []
    for idx, hint in enumerate(mask_hints):
        view = views_by_id.get(hint.camera_id)
        if view is None:
            continue
        h, w = view.height, view.width
        if hint.mask_bool_hw is not None:
            m = np.asarray(hint.mask_bool_hw, dtype=np.bool_)
            if m.shape != (h, w):
                raise ValueError(f"Mask shape {m.shape} mismatches camera {view.camera_id!r} {(h, w)}")
        else:
            x0, y0, x1, y1 = hint.bbox_xyxy  # type: ignore[misc]
            u0 = max(0, min(w, int(math.floor(x0))))
            u1 = max(0, min(w, int(math.ceil(x1))))
            v0 = max(0, min(h, int(math.floor(y0))))
            v1 = max(0, min(h, int(math.ceil(y1))))
            m = np.zeros((h, w), dtype=np.bool_)
            m[v0:v1, u0:u1] = True

        # Use stride=1 inside small masks (<= 4000 px), stride=2 for large masks to stay < 6 ms!
        m_count = int(np.sum(m))
        st = 1 if m_count <= 4000 else 2
        pts_w, rgb = _backproject_view_points(view, stride=st, pixel_mask=m)
        if len(pts_w) < min_cluster_points:
            continue

        # Remove tabletop pixels inside loose bounding boxes if a rendered support plane exists
        if not unrendered_open_backdrop:
            fg_sel = pts_w[:, 2] >= (support_plane_z_m + 0.006)
            if int(np.sum(fg_sel)) >= min_cluster_points:
                pts_w = pts_w[fg_sel]
                rgb = rgb[fg_sel]

        # 3D MAD spatial outlier rejection strips flying boundary / background pixels,
        # while retaining continuous surface corners/protrusions (including grazing-angle faces) within <= 28 mm.
        med = np.median(pts_w, axis=0)
        dists = np.linalg.norm(pts_w - med[None, :], axis=1)
        mad = float(np.median(np.abs(dists - float(np.median(dists)))))
        cutoff = max(0.06, float(np.median(dists)) + 3.5 * max(mad, 0.012))
        inliers = dists <= cutoff
        if int(np.sum(inliers)) >= min_cluster_points:
            out_idx = np.flatnonzero(~inliers)
            if 0 < len(out_idx) <= 2048:
                in_pts = pts_w[inliers]
                for _ in range(3):
                    rem_idx = np.flatnonzero(~inliers)
                    if len(rem_idx) == 0:
                        break
                    in_tree = cKDTree(in_pts, balanced_tree=False, compact_nodes=False, leafsize=24)
                    d_adj, _ = in_tree.query(pts_w[rem_idx], k=1, distance_upper_bound=0.028)
                    adj = np.isfinite(d_adj)
                    if not np.any(adj):
                        break
                    inliers[rem_idx[adj]] = True
                    in_pts = pts_w[inliers]
            pts_w = pts_w[inliers]
            rgb = rgb[inliers]

        mean_lab, lab_hist = _fast_lab_signature(rgb)
        vox_set = _proposal_vox_set(pts_w, voxel_size_m)
        raw_props.append(
            {
                "pts_w": pts_w,
                "rgb_u8": rgb,
                "cameras": [view.camera_id],
                "entity_id_hint": hint.entity_id_hint,
                "concept_label": hint.concept_label,
                "hint_indices": [idx],
                "provenance": [f"mask:{hint.source_id}:{hint.hint_id or idx}"],
                "confidence": float(hint.confidence),
                "mean_lab": mean_lab,
                "lab_hist": lab_hist,
                "centroid": pts_w.mean(axis=0),
                "radius": max(0.015, float(np.percentile(np.linalg.norm(pts_w - pts_w.mean(axis=0), axis=1), 85))),
                "vox_set": vox_set,
            }
        )

    # Multi-view merge of matching proposals from distinct cameras
    merged: list[dict[str, Any]] = []
    for prop in raw_props:
        matched_idx: int | None = None
        for midx, mitem in enumerate(merged):
            h_a, h_b = mitem["entity_id_hint"], prop["entity_id_hint"]
            if h_a is not None and h_b is not None:
                if h_a == h_b:
                    matched_idx = midx
                    break
                continue  # Never merge two explicitly distinct caller entity IDs in multi-view stage
            if prop["cameras"][0] in mitem["cameras"]:
                continue  # Two masks in the same camera stay distinct until 3D anti-split stage
            inter = len(mitem["vox_set"] & prop["vox_set"])
            union = max(1, len(mitem["vox_set"] | prop["vox_set"]))
            iou = inter / float(union)
            cdist = float(np.linalg.norm(mitem["centroid"] - prop["centroid"]))
            lsim = _lab_similarity(mitem["mean_lab"], mitem["lab_hist"], prop["mean_lab"], prop["lab_hist"])
            if iou >= 0.15 or (cdist <= 0.55 * (mitem["radius"] + prop["radius"]) and lsim >= 0.55):
                matched_idx = midx
                break
        if matched_idx is None:
            merged.append(prop)
        else:
            mitem = merged[matched_idx]
            mitem["pts_w"] = np.vstack([mitem["pts_w"], prop["pts_w"]])
            mitem["rgb_u8"] = np.vstack([mitem["rgb_u8"], prop["rgb_u8"]])
            mitem["cameras"].extend(c for c in prop["cameras"] if c not in mitem["cameras"])
            mitem["hint_indices"].extend(prop["hint_indices"])
            mitem["provenance"].extend(prop["provenance"])
            mitem["confidence"] = max(float(mitem.get("confidence", 1.0)), float(prop.get("confidence", 1.0)))
            mitem["vox_set"] |= prop["vox_set"]
            mitem["centroid"] = mitem["pts_w"].mean(axis=0)
            if mitem["entity_id_hint"] is None:
                mitem["entity_id_hint"] = prop["entity_id_hint"]
            if mitem.get("concept_label") is None:
                mitem["concept_label"] = prop.get("concept_label")

    out: list[dict[str, Any]] = []
    for mitem in merged:
        cavity, _ = _detect_cavity_and_interior_split(mitem["pts_w"], mitem["rgb_u8"], cell_m=max(0.008, voxel_size_m))
        cavity.pop("_container_keep_mask", None)
        out.append(
            {
                "pts_w": mitem["pts_w"],
                "rgb_u8": mitem["rgb_u8"],
                "camera_ids": tuple(mitem["cameras"]),
                "entity_id_hint": mitem["entity_id_hint"],
                "concept_label": mitem.get("concept_label"),
                "hint_indices": tuple(mitem["hint_indices"]),
                "provenance": tuple(mitem["provenance"]),
                "confidence": float(mitem.get("confidence", 1.0)),
                "cavity": cavity,
                "vox_set": mitem["vox_set"],
            }
        )

    out, anti_split_summary = detect_and_merge_3d_split_masks(
        out,
        anti_split_3d=anti_split_3d,
        support_plane_z_m=support_plane_z_m,
        voxel_size_m=voxel_size_m,
    )
    for item in out:
        item.pop("vox_set", None)
    return out, anti_split_summary

