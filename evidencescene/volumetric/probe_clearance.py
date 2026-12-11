"""Dual-hypothesis pre-confirmation swept-clearance probe (Plane 2 EvidenceScene).

When a caller proposes ``proposed_payload_entity_id`` BEFORE attachment is confirmed
(``held_by_effector``), EvidenceScene never authorizes global ``exclude_entity_ids`` or
bounding-box carving. Instead it evaluates BOTH physical hypotheses over the proposed
segment and reports their **common certified prefix**:

1. **Stationary-target branch**: the target does not attach and remains fixed at its
   measured surface voxels. Only previously measured, explicitly localized initial
   contact voxels may remain within ``safety_margin_m``, and ONLY with zero new
   penetration along the path; any new target contact or non-target collision blocks.
2. **Carried-target branch**: the target attaches and sweeps rigidly with the effector
   (``tool_capsule + held_obb``). Only the target's OWN exact measured surface voxel
   keys (never OBB carving) are omitted from the static obstacle set so any foreign
   obstacle even inside the target's OBB still blocks. Initial support-surface contact
   beneath the target is permitted ONLY when strictly separating (never descending or
   dragging into non-contact support).

Both branches enforce full clearance from all other objects, sibling robot links,
support, and unobserved space, and bound unconfirmed probe travel before re-observation.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from evidencescene.volumetric.clearance_primitives import (
    Capsule3D,
    SweptCollisionVerdict,
    SweptSegmentResult,
    _box_sdf_points,
    _build_clearance_reobservation_hint,
    _capsule_sdf_points,
    _classify_probes_in_localized_exclude_mask,
    _classify_probes_in_self_robot_capsules,
    _classify_probes_observed_free,
    _classify_probes_observed_free_detailed,
    _classify_unobserved_probes_cause,
    _interpolate_se3_segment,
    _obb_local_probes_from_parts,
    _pack_voxel_keys,
    robot_capsule_pad_m,
    summarize_camera_repositioning,
    summarize_swept_observability,
    swept_segment_observability_status,
)
from evidencescene.volumetric.enclosure_evidence import evaluate_closed_loop_enclosure
from evidencescene.volumetric.free_history import classify_probes_free_from_registered_history
from evidencescene.volumetric.geometry_ops import _backproject_view_points, _classify_swept_collision_phase
from evidencescene.volumetric.graph_types import CalibratedViewAdapter, ObjectState3D, _cursor_to_dict


DEFAULT_MAX_UNCONFIRMED_PROBE_M = 0.12
_PENETRATION_TOL_M = 0.0025


def _signed_box_sdf_points(
    pts_world: np.ndarray,
    obb_center_w: np.ndarray,
    obb_rot_w: np.ndarray,
    half_ext: np.ndarray,
) -> np.ndarray:
    """Exact signed distance from ``(N, 3)`` world points to a rotated 3D box (strictly negative inside)."""
    local = (pts_world - obb_center_w[None, :]) @ obb_rot_w
    q = np.abs(local) - half_ext[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return outside + inside


def collect_entity_surface_cache(
    *,
    entity_surface_points: Mapping[str, np.ndarray] | None,
    views: Sequence[CalibratedViewAdapter],
    stride: int,
    voxel_size_m: float,
    prev_keys: Mapping[str, np.ndarray],
    entity_masks_by_camera: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    nested_parents_by_child: Mapping[str, frozenset[str]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], bool]:
    """Quantize per-entity measured surface points/masks for zero-OBB-carving voxel ownership.

    When per-camera 2D entity pixel masks are available alongside ``entity_surface_points``,
    backprojects the exact masked pixels at native resolution (filtered strictly within 25 mm of
    each entity's MAD-denoised surface cloud) so any stride/grid mismatch between ``pile_clustering``
    and ``ClearanceField`` never leaves same-object pixels unowned — with zero empty-space dilation.
    """
    inv_v = 1.0 / float(voxel_size_m)
    raw_keys: dict[str, np.ndarray] = {}
    new_pts: dict[str, np.ndarray] = {}
    if entity_surface_points is not None:
        for eid_k, pts_raw in entity_surface_points.items():
            arr_p = np.ascontiguousarray(np.asarray(pts_raw, dtype=np.float64).reshape(-1, 3))
            if len(arr_p) == 0:
                continue
            ek = np.unique(_pack_voxel_keys(np.floor(arr_p * inv_v).astype(np.int32))).astype(np.int64)
            arr_p.setflags(write=False)
            raw_keys[str(eid_k)] = ek
            new_pts[str(eid_k)] = arr_p

    mask_key_chunks: dict[str, list[np.ndarray]] = {}
    mask_pts_chunks: dict[str, list[np.ndarray]] = {}
    nested_pairs_seen: set[tuple[str, str]] = set()
    surf_trees: dict[str, cKDTree] = {}

    for view in views:
        emasks = (entity_masks_by_camera or {}).get(view.camera_id) or getattr(view, "observed_entity_masks", None) or {}
        if not emasks:
            continue
        cam_masks: dict[str, np.ndarray] = {}
        cam_areas: dict[str, int] = {}
        for eid_raw, m_hw in emasks.items():
            m_arr = np.asarray(m_hw, dtype=bool)
            if m_arr.shape != (view.height, view.width):
                continue
            area_m = int(np.count_nonzero(m_arr))
            if area_m > 0:
                eid_s = str(eid_raw)
                cam_masks[eid_s] = m_arr
                cam_areas[eid_s] = area_m
        if not cam_masks:
            continue

        # Identify strictly contained child masks inside larger enclosing parent masks so an
        # over-inclusive parent 2D mask does not falsely contest its nested child's own pixels,
        # while the parent's non-child walls/surfaces still fail-closed contest boundary cells.
        subsumed_by_parent: dict[str, list[str]] = {}
        if len(cam_masks) >= 2:
            for c_eid, m_c in cam_masks.items():
                c_area = cam_areas[c_eid]
                c_pars = nested_parents_by_child.get(c_eid) if nested_parents_by_child else None
                for p_eid, m_p in cam_masks.items():
                    if p_eid == c_eid:
                        continue
                    p_area = cam_areas[p_eid]
                    explicit_nested = bool(c_pars and p_eid in c_pars)
                    if explicit_nested or (
                        c_area <= int(0.55 * p_area) and int(np.count_nonzero(m_c & m_p)) >= int(0.70 * c_area)
                    ):
                        subsumed_by_parent.setdefault(p_eid, []).append(c_eid)
                        nested_pairs_seen.add((c_eid, p_eid))

        eff_valid = view.effective_valid_mask()
        K = view.intrinsics_3x3
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        R_T = view.world_from_camera_4x4[:3, :3].T
        t_w = view.world_from_camera_4x4[:3, 3]
        for eid_s, m_arr in cam_masks.items():
            m_eff = m_arr
            if eid_s in subsumed_by_parent:
                m_eff = m_arr.copy()
                for c_eid in subsumed_by_parent[eid_s]:
                    m_eff &= ~cam_masks[c_eid]
            vs, us = np.nonzero(eff_valid & m_eff)
            if len(vs) == 0:
                continue
            zs = view.depth_m[vs, us].astype(np.float64)
            xc = (us.astype(np.float64) - cx) * zs / fx
            yc = (vs.astype(np.float64) - cy) * zs / fy
            pts_m = np.column_stack([xc, yc, zs]) @ R_T + t_w[None, :]
            if eid_s in new_pts and len(new_pts[eid_s]) >= 4:
                tree_e = surf_trees.get(eid_s)
                if tree_e is None:
                    tree_e = cKDTree(new_pts[eid_s], balanced_tree=False, compact_nodes=False, leafsize=24)
                    surf_trees[eid_s] = tree_e
                d_surf, _ = tree_e.query(pts_m, k=1, distance_upper_bound=0.025)
                ok_m = np.isfinite(d_surf)
                if not np.any(ok_m):
                    continue
                pts_m = pts_m[ok_m]
            ek_m = np.unique(_pack_voxel_keys(np.floor(pts_m * inv_v).astype(np.int32))).astype(np.int64)
            if ek_m.size:
                mask_key_chunks.setdefault(eid_s, []).append(ek_m)
                if eid_s not in new_pts:
                    mask_pts_chunks.setdefault(eid_s, []).append(pts_m)

    mask_keys: dict[str, np.ndarray] = {
        eid_s: np.unique(np.concatenate(chunks)).astype(np.int64)
        for eid_s, chunks in mask_key_chunks.items()
    }
    if not raw_keys and not mask_keys:
        return {}, {}, False

    # Drop over-segmented interior child keys from parent's raw_keys when child mask was subtracted
    # from parent mask, preserving parent's own non-child walls/plates and true boundary contestation.
    for c_eid, p_eid in nested_pairs_seen:
        c_mk = mask_keys.get(c_eid)
        if c_mk is None or c_mk.size == 0 or p_eid not in raw_keys:
            continue
        p_mk = mask_keys.get(p_eid)
        c_excl = c_mk if (p_mk is None or p_mk.size == 0) else np.setdiff1d(c_mk, p_mk, assume_unique=True)
        if c_excl.size:
            raw_keys[p_eid] = np.setdiff1d(raw_keys[p_eid], c_excl, assume_unique=True).astype(np.int64)

    new_keys: dict[str, np.ndarray] = {}
    all_eids = list(dict.fromkeys([*raw_keys.keys(), *mask_keys.keys()]))
    for eid_s in all_eids:
        rk = raw_keys.get(eid_s)
        mk = mask_keys.get(eid_s)
        if rk is not None and rk.size and mk is not None and mk.size:
            ek_u = np.union1d(rk, mk).astype(np.int64)
        elif mk is not None and mk.size:
            ek_u = mk.copy()
        elif rk is not None and rk.size:
            ek_u = rk.copy()
        else:
            continue
        ek_u.setflags(write=False)
        new_keys[eid_s] = ek_u
        if eid_s not in new_pts and eid_s in mask_pts_chunks:
            arr_m = np.ascontiguousarray(np.vstack(mask_pts_chunks[eid_s]), dtype=np.float64)
            arr_m.setflags(write=False)
            new_pts[eid_s] = arr_m

    changed = set(new_keys.keys()) != set(prev_keys.keys()) or any(
        not np.array_equal(new_keys[k], prev_keys[k]) for k in new_keys
    )
    return new_keys, new_pts, changed


def build_voronoi_entity_voxel_keys(
    merged_keys: np.ndarray,
    merged_xyz: np.ndarray,
    entity_surface_pts: Mapping[str, np.ndarray],
    entity_voxel_keys: Mapping[str, np.ndarray],
    *,
    voxel_size_m: float,
    prev_entity_voxel_keys: Mapping[str, np.ndarray] | None = None,
    prev_entity_surface_pts: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Assign occupied voxels strictly by exact quantized entity surface voxel keys (zero empty-space expansion).

    Voxels are owned ONLY when an entity's own directly measured surface points quantize to that
    exact voxel cell (with contested multi-entity cells vetoed fail-closed, never expanding across
    empty space onto close unlabeled obstacles). For stationary entities, occupied voxels retained
    across frames under robot/foreground occlusion (uncarved by live rays and unclaimed by any live
    entity) keep their exact previously measured voxel-key ownership without ever carving OBBs.
    """
    out: dict[str, np.ndarray] = {}
    if len(merged_keys) == 0:
        return out
    inv_v = 1.0 / float(voxel_size_m)
    exact_by_eid: dict[str, np.ndarray] = {}
    all_eids = list(dict.fromkeys([*entity_surface_pts.keys(), *entity_voxel_keys.keys()]))
    for eid_k in all_eids:
        ek = entity_voxel_keys.get(eid_k)
        if ek is None or len(ek) == 0:
            pts_e = entity_surface_pts.get(eid_k)
            if pts_e is None or len(pts_e) == 0:
                continue
            arr_e = np.asarray(pts_e, dtype=np.float64).reshape(-1, 3)
            ek = np.unique(_pack_voxel_keys(np.floor(arr_e * inv_v).astype(np.int32))).astype(np.int64)
        else:
            ek = np.unique(np.asarray(ek, dtype=np.int64))
        mk = np.intersect1d(merged_keys, ek).astype(np.int64)
        if mk.size:
            exact_by_eid[str(eid_k)] = mk

    claimed_mask = np.zeros((len(merged_keys),), dtype=bool)
    if exact_by_eid:
        if len(exact_by_eid) == 1:
            only_eid, only_mk = next(iter(exact_by_eid.items()))
            only_mk.setflags(write=False)
            out[only_eid] = only_mk
            claimed_mask = np.isin(merged_keys, only_mk, assume_unique=True)
        else:
            all_k = np.concatenate(list(exact_by_eid.values()))
            uniq_k, cnt_k = np.unique(all_k, return_counts=True)
            # Contested multi-entity cells veto ownership fail-closed (never hide touching foreign surfaces).
            claimed_mask = np.isin(merged_keys, uniq_k, assume_unique=True)
            uncontested = uniq_k[cnt_k == 1]
            if uncontested.size:
                for eid_k, mk in exact_by_eid.items():
                    keep_k = np.intersect1d(mk, uncontested, assume_unique=True).astype(np.int64)
                    if keep_k.size:
                        keep_k.setflags(write=False)
                        out[eid_k] = keep_k

    # Retain exact previously measured voxel keys for stationary entities on unclaimed uncarved voxels
    # (e.g., target handle voxels occluded by the approaching gripper at s1, never newly added OBB interior).
    if prev_entity_voxel_keys and np.any(~claimed_mask):
        unclaimed_keys = merged_keys[~claimed_mask]
        carry_by_eid: dict[str, np.ndarray] = {}
        for eid_k, cur_k in out.items():
            prev_k = prev_entity_voxel_keys.get(eid_k)
            if prev_k is None or len(prev_k) == 0:
                continue
            prev_u = np.unique(np.asarray(prev_k, dtype=np.int64))
            ov = int(len(np.intersect1d(cur_k, prev_u, assume_unique=True)))
            stationary = ov > 0 and (ov / float(max(1, min(len(cur_k), len(prev_u))))) >= 0.20
            if not stationary:
                continue
            carry = np.intersect1d(unclaimed_keys, prev_u)
            if carry.size:
                carry_by_eid[eid_k] = carry
        if carry_by_eid:
            if len(carry_by_eid) == 1:
                only_eid, only_carry = next(iter(carry_by_eid.items()))
                merged_e = np.union1d(out[only_eid], only_carry).astype(np.int64)
                merged_e.setflags(write=False)
                out[only_eid] = merged_e
            else:
                all_c = np.concatenate(list(carry_by_eid.values()))
                uniq_c, cnt_c = np.unique(all_c, return_counts=True)
                unique_only = uniq_c[cnt_c == 1]
                if unique_only.size:
                    for eid_k, carry in carry_by_eid.items():
                        keep_c = np.intersect1d(carry, unique_only, assume_unique=True)
                        if keep_c.size:
                            merged_e = np.union1d(out[eid_k], keep_c).astype(np.int64)
                            merged_e.setflags(write=False)
                            out[eid_k] = merged_e
    return out


def _min_tool_clearance_for_points(
    pts_w: np.ndarray,
    rot_w: np.ndarray,
    trans_w: np.ndarray,
    capsules: Sequence[Capsule3D],
    half_vox: float,
) -> np.ndarray:
    """Signed surface clearance of each point in ``pts_w`` to the tool capsules at ``(rot_w, trans_w)``."""
    out = np.full((len(pts_w),), np.inf, dtype=np.float64)
    if len(pts_w) == 0:
        return out
    for cap in capsules:
        a_w = rot_w @ np.asarray(cap.p0_local_m, dtype=np.float64) + trans_w
        b_w = rot_w @ np.asarray(cap.p1_local_m, dtype=np.float64) + trans_w
        d_c = _capsule_sdf_points(pts_w, a_w, b_w, float(cap.radius_m)) - float(half_vox)
        out = np.minimum(out, d_c)
    return out


def _eval_observability(
    probes_all: np.ndarray,
    *,
    active_views: Sequence[CalibratedViewAdapter],
    ray_free_margin_m: float,
    self_voxel_tree: cKDTree | None,
    self_obb_t0: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    voxel_size_m: float,
    start_tool_mask_fn: Callable[[np.ndarray], np.ndarray] | None,
    cap_radii: Sequence[float],
    active_robot_caps: tuple[Capsule3D, ...],
    robot_cap_pad: float,
    robot_confirmed_globally: bool,
    support_z_cutoff: float | None,
    support_plane_z_m: float | None,
    region_free_memories: Sequence[Mapping[str, Any]] | None,
    active_free_history: Mapping[str, tuple[CalibratedViewAdapter, ...]] | None,
) -> tuple[np.ndarray, int]:
    """Compute ``(free_by_pose (P, Q), far_plane_free_probes)`` with zero OBB carving."""
    p_tot, n_q = probes_all.shape[0], probes_all.shape[1]
    probes_flat = probes_all.reshape(-1, 3)
    free_flat, far_plane_free = _classify_probes_observed_free_detailed(
        probes_flat, active_views, ray_free_margin_m=ray_free_margin_m
    )
    # Carried branch self-ray exemption: clear ONLY probes directly on target's OWN measured surface
    # voxels, OR probes strictly inside target's T0 OBB whose calibrated camera ray positively hits
    # target's OWN measured front surface (never external foreground occluders or out-of-FOV space!).
    if self_voxel_tree is not None and active_views and np.any(~free_flat):
        u_idx = np.flatnonzero(~free_flat)
        dists, _ = self_voxel_tree.query(probes_flat[u_idx], k=1, distance_upper_bound=max(0.012, 1.5 * voxel_size_m))
        on_self = np.isfinite(dists)
        if np.any(on_self):
            free_flat[u_idx[on_self]] = True
    if self_obb_t0 is not None and self_voxel_tree is not None and active_views and np.any(~free_flat):
        obb_c0, obb_R0, obb_h0 = self_obb_t0
        u_idx = np.flatnonzero(~free_flat)
        in_t0 = _box_sdf_points(probes_flat[u_idx], obb_c0, obb_R0, obb_h0 + 0.5 * float(voxel_size_m)) <= 1e-6
        if np.any(in_t0):
            t0_idx = u_idx[in_t0]
            t0_pts = probes_flat[t0_idx]
            self_occ_hit = np.zeros((len(t0_idx),), dtype=bool)
            hit_tol = max(0.018, 2.25 * float(voxel_size_m))
            for view in active_views:
                rem_loc = np.flatnonzero(~self_occ_hit)
                if len(rem_loc) == 0:
                    break
                u_p, v_p, z_p = view.project_world_points(t0_pts[rem_loc])
                h_v, w_v = int(view.height), int(view.width)
                in_fov = (
                    (z_p >= float(view.min_depth_m))
                    & (z_p <= float(view.max_depth_m))
                    & (u_p >= 0.0)
                    & (u_p < float(w_v))
                    & (v_p >= 0.0)
                    & (v_p < float(h_v))
                )
                if not np.any(in_fov):
                    continue
                fov_sub = np.flatnonzero(in_fov)
                ui = np.clip(np.rint(u_p[fov_sub]).astype(np.int32), 0, w_v - 1)
                vi = np.clip(np.rint(v_p[fov_sub]).astype(np.int32), 0, h_v - 1)
                val_eff, z_meas = view.effective_valid_at(vi, ui)
                front_hit = val_eff & np.isfinite(z_meas) & (z_meas <= (z_p[fov_sub] + float(ray_free_margin_m)))
                if not np.any(front_hit):
                    continue
                fh_idx = fov_sub[front_hit]
                zb = z_meas[front_hit].astype(np.float64)
                K = view.intrinsics_3x3
                T = view.world_from_camera_4x4
                xb = (ui[front_hit].astype(np.float64) - float(K[0, 2])) * zb / float(K[0, 0])
                yb = (vi[front_hit].astype(np.float64) - float(K[1, 2])) * zb / float(K[1, 1])
                p_hit = np.column_stack([xb, yb, zb]) @ T[:3, :3].T + T[:3, 3]
                d_self, _ = self_voxel_tree.query(p_hit, k=1, distance_upper_bound=hit_tol)
                hit_is_target = np.isfinite(d_self)
                if np.any(hit_is_target):
                    self_occ_hit[rem_loc[fh_idx[hit_is_target]]] = True
            if np.any(self_occ_hit):
                free_flat[t0_idx[self_occ_hit]] = True
    if start_tool_mask_fn is not None and active_views and np.any(~free_flat):
        u_idx = np.flatnonzero(~free_flat)
        in_t0 = start_tool_mask_fn(probes_flat[u_idx])
        if np.any(in_t0):
            t0_idx = u_idx[in_t0]
            if any(v.exclude_mask is not None for v in active_views):
                t0_ok = _classify_probes_in_localized_exclude_mask(
                    probes_flat[t0_idx],
                    active_views,
                    max_depth_behind_m=max(0.05, max(cap_radii) + 0.03),
                    ray_free_margin_m=ray_free_margin_m,
                )
                if np.any(t0_ok):
                    free_flat[t0_idx[t0_ok]] = True
    if active_robot_caps and active_views and np.any(~free_flat):
        u_idx = np.flatnonzero(~free_flat)
        rc_ok = _classify_probes_in_self_robot_capsules(
            probes_flat[u_idx],
            active_views,
            active_robot_caps,
            probe_strict_pad_m=max(0.006, 0.75 * voxel_size_m),
            front_margin_pad_m=max(float(ray_free_margin_m) + 0.004, robot_cap_pad),
            ray_hit_pad_m=robot_cap_pad,
            held_hit_fn=None,
            robot_confirmed_globally=robot_confirmed_globally,
        )
        if np.any(rc_ok):
            free_flat[u_idx[rc_ok]] = True
    if support_z_cutoff is not None and active_views and np.any(~free_flat):
        u_idx = np.flatnonzero(~free_flat)
        cand_pts = probes_flat[u_idx]
        eff_sup_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
        in_band = (cand_pts[:, 2] >= eff_sup_z - 0.015) & (
            cand_pts[:, 2] <= support_z_cutoff + float(ray_free_margin_m) + 0.005
        )
        if np.any(in_band):
            bv = _classify_probes_observed_free(cand_pts[in_band], active_views, ray_free_margin_m=-0.015)
            if np.any(bv):
                free_flat[u_idx[in_band][bv]] = True
    if region_free_memories and np.any(~free_flat):
        for rmem in region_free_memories:
            rviews, rb = rmem.get("views"), rmem.get("bounds_xyz_m")
            if not rviews or rb is None or len(rb) < 6:
                continue
            rem_u = np.flatnonzero(~free_flat)
            if len(rem_u) == 0:
                break
            pts_u = probes_flat[rem_u]
            bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in rb[:6])
            in_rb = (
                (pts_u[:, 0] >= bx0) & (pts_u[:, 0] <= bx1)
                & (pts_u[:, 1] >= by0) & (pts_u[:, 1] <= by1)
                & (pts_u[:, 2] >= bz0) & (pts_u[:, 2] <= bz1)
            )
            if np.any(in_rb):
                sub_u = rem_u[in_rb]
                rf = _classify_probes_observed_free(probes_flat[sub_u], rviews, ray_free_margin_m=ray_free_margin_m)
                if np.any(rf):
                    free_flat[sub_u[rf]] = True
    if active_free_history and active_views and np.any(~free_flat):
        rem_h = np.flatnonzero(~free_flat)
        h_ok, _ = classify_probes_free_from_registered_history(
            probes_flat[rem_h],
            active_views,
            active_free_history,
            active_robot_caps,
            ray_free_margin_m=ray_free_margin_m,
            voxel_size_m=voxel_size_m,
        )
        if np.any(h_ok):
            free_flat[rem_h[h_ok]] = True
    return free_flat.reshape(p_tot, n_q), int(far_plane_free)


def _summarize_branch(
    *,
    name: str,
    pose_min_clear: np.ndarray,
    pose_occ_hits: np.ndarray,
    pose_contact_xyz: np.ndarray,
    pose_contact_valid: np.ndarray,
    pose_block_reason: Sequence[str | None],
    free_by_pose: np.ndarray,
    probes_all: np.ndarray,
    seg_meta: Sequence[tuple[int, int, int, np.ndarray, float, float]],
    total_length: float,
    unknown_policy: str,
    min_observed_free_ratio: float,
    owner_of_point: Callable[[np.ndarray], str | None],
    active_views: Sequence[CalibratedViewAdapter],
    active_robot_caps: tuple[Capsule3D, ...],
    ray_free_margin_m: float,
    voxel_size_m: float,
) -> dict[str, Any]:
    """Aggregate per-pose obstacle & observability arrays into one branch verdict summary."""
    first_coll_seg: int | None = None
    first_coll_dist: float | None = None
    first_coll_sample: float | None = None
    first_coll_xyz: tuple[float, float, float] | None = None
    first_coll_reason: str | None = None
    first_unobs_seg: int | None = None
    first_unobs_dist: float | None = None
    first_unobs_sample: float | None = None
    unobs_pts: list[np.ndarray] = []
    seg_results: list[SweptSegmentResult] = []
    total_probes = 0
    total_free = 0

    for seg_idx, s0, s1, alphas_s, seg_start_d, seg_len in seg_meta:
        n_p = max(1, s1 - s0)
        seg_clear = float(np.min(pose_min_clear[s0:s1])) if s1 > s0 else float("inf")
        seg_hits = int(np.sum(pose_occ_hits[s0:s1]))
        seg_free = free_by_pose[s0:s1]
        n_pr = int(seg_free.size)
        n_fr = int(np.count_nonzero(seg_free))
        total_probes += n_pr
        total_free += n_fr
        obs_ratio = float(n_fr) / float(max(1, n_pr))

        seg_c_xyz: tuple[float, float, float] | None = None
        for li in range(s1 - s0):
            pi = s0 + li
            if pose_occ_hits[pi] > 0:
                if first_coll_dist is None:
                    prev_a = max(0.0, float(alphas_s[li]) - (1.0 / max(1, n_p - 1)))
                    first_coll_seg = seg_idx
                    first_coll_sample = seg_start_d + float(alphas_s[li]) * seg_len
                    first_coll_dist = seg_start_d + prev_a * seg_len
                    if pose_contact_valid[pi]:
                        first_coll_xyz = tuple(float(v) for v in pose_contact_xyz[pi])
                    first_coll_reason = pose_block_reason[pi] or "swept_volume_collision_with_measured_surface"
                if seg_c_xyz is None and pose_contact_valid[pi]:
                    seg_c_xyz = tuple(float(v) for v in pose_contact_xyz[pi])
            pose_r = float(np.mean(free_by_pose[pi])) if free_by_pose.shape[1] else 1.0
            if pose_r < float(min_observed_free_ratio):
                if first_unobs_dist is None:
                    prev_a = max(0.0, float(alphas_s[li]) - (1.0 / max(1, n_p - 1)))
                    first_unobs_seg = seg_idx
                    first_unobs_sample = seg_start_d + float(alphas_s[li]) * seg_len
                    first_unobs_dist = seg_start_d + prev_a * seg_len
                bad_q = ~free_by_pose[pi]
                if np.any(bad_q):
                    unobs_pts.append(probes_all[pi, bad_q])

        seg_blk_eid = owner_of_point(np.asarray(seg_c_xyz)) if seg_c_xyz is not None else None
        s_dec = swept_segment_observability_status(
            blocked=seg_hits > 0,
            observed_free_ratio=obs_ratio,
            min_observed_free_ratio=float(min_observed_free_ratio),
        )
        seg_results.append(
            SweptSegmentResult(
                segment_index=seg_idx,
                status=s_dec,
                min_clearance_m=None if not math.isfinite(seg_clear) else round(seg_clear, 5),
                observed_free_ratio=round(obs_ratio, 4),
                occupied_voxel_count=seg_hits,
                unobserved_voxel_count=int(n_pr - n_fr),
                first_contact_xyz_m=seg_c_xyz,
                blocking_entity_id=seg_blk_eid,
            )
        )

    global_obs = float(total_free) / float(max(1, total_probes))
    decision, reason = summarize_swept_observability(
        blocked=first_coll_dist is not None,
        observed_free_ratio=global_obs,
        min_observed_free_ratio=float(min_observed_free_ratio),
        unknown_policy=unknown_policy,
        has_unobserved_pose=first_unobs_dist is not None,
    )
    if first_coll_dist is not None:
        reason = first_coll_reason or reason
        safe_dist = min(first_coll_dist, first_unobs_dist) if first_unobs_dist is not None else first_coll_dist
    elif decision == "unknown":
        safe_dist = first_unobs_dist if first_unobs_dist is not None else 0.0
    else:
        safe_dist = total_length

    blk_eid = owner_of_point(np.asarray(first_coll_xyz)) if first_coll_xyz is not None else None
    unknown_cause = None
    reobs_hint = None
    if decision == "unknown":
        u_arr = np.vstack(unobs_pts) if unobs_pts else probes_all.reshape(-1, 3)
        unknown_cause, _ = _classify_unobserved_probes_cause(
            u_arr,
            active_views,
            ray_free_margin_m=ray_free_margin_m,
            robot_capsules=active_robot_caps,
            ray_hit_pad_m=robot_capsule_pad_m(voxel_size_m),
        )
        can_re, rec_role, rec_cid = summarize_camera_repositioning(active_views)
        reobs_hint = _build_clearance_reobservation_hint(
            query_label=f"Dual-hypothesis probe ({name})",
            missing_evidence=("unobstructed_free_space_ray",),
            unknown_cause=unknown_cause,
            can_reposition=can_re,
            rec_cam_role=rec_role,
            rec_cam_id=rec_cid,
            unobserved_centroid_xyz_m=np.mean(u_arr, axis=0).tolist(),
        )
    min_cl = float(np.min(pose_min_clear)) if len(pose_min_clear) else float("inf")
    return {
        "name": name,
        "decision": decision,
        "reason": reason,
        "safe_dist": max(0.0, float(safe_dist)),
        "first_coll_seg": first_coll_seg,
        "first_coll_dist": first_coll_dist,
        "first_coll_sample": first_coll_sample,
        "first_coll_xyz": first_coll_xyz,
        "blocking_entity_id": blk_eid,
        "first_unobs_seg": first_unobs_seg,
        "first_unobs_dist": first_unobs_dist,
        "first_unobs_sample": first_unobs_sample,
        "unknown_cause": unknown_cause,
        "reobs_hint": reobs_hint,
        "observed_free_ratio": global_obs,
        "min_clearance_m": None if not math.isfinite(min_cl) else min_cl,
        "segments": tuple(seg_results),
    }


def _straight_pure_translation_endpoints(
    wps: Sequence[np.ndarray],
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Return ``(T0, T1, violated_constraint)`` for a path the enclosure proof can cover.

    The closed-loop proof reasons about one straight, constant-orientation translation from
    ``T0`` to ``T1``. Redundant samples on that same segment visit the same poses, so they
    must not change the evidence. A kink, a changed orientation, a reversal, a degenerate
    path or a single pose needs its own proof and is reported as an unsupported path rather
    than as missing effector context. A two-waypoint path is returned unchanged.
    """
    if len(wps) < 2:
        return None, None, "insufficient_waypoints"
    T0 = np.asarray(wps[0], dtype=np.float64)
    T1 = np.asarray(wps[-1], dtype=np.float64)
    if len(wps) == 2:
        return T0, T1, None
    if not all(np.allclose(np.asarray(T, dtype=np.float64)[:3, :3], T0[:3, :3], atol=1e-6, rtol=0.0) for T in wps):
        return None, None, "orientation_changed_along_path"
    span = T1[:3, 3] - T0[:3, 3]
    length = float(np.linalg.norm(span))
    if length <= 1e-9:
        return None, None, "degenerate_zero_length_path"
    direction = span / length
    tolerance = max(1e-6, 1e-6 * length)
    previous_along = 0.0
    for T in wps[1:-1]:
        offset = np.asarray(T, dtype=np.float64)[:3, 3] - T0[:3, 3]
        along = float(offset @ direction)
        lateral = float(np.linalg.norm(offset - along * direction))
        if lateral > tolerance or along < previous_along - tolerance or along > length + tolerance:
            return None, None, "waypoint_off_the_straight_segment"
        previous_along = max(previous_along, along)
    return T0, T1, None


def evaluate_dual_hypothesis_probe(
    *,
    proposed_payload_entity_id: str,
    entity_states_3d: Mapping[str, ObjectState3D] | None,
    entity_voxel_keys: Mapping[str, np.ndarray] | None,
    occ_keys: np.ndarray,
    occ_xyz: np.ndarray,
    wps: Sequence[np.ndarray],
    capsules: Sequence[Capsule3D],
    cap_spines: Sequence[np.ndarray],
    cap_radii: Sequence[float],
    cap_probes_local: np.ndarray,
    held_probes_local: np.ndarray,
    held_c_local: np.ndarray | None,
    held_R_local: np.ndarray | None,
    held_half_ext: np.ndarray | None,
    held_bound_r: float,
    rots_all: np.ndarray,
    trans_all: np.ndarray,
    seg_meta: Sequence[tuple[int, int, int, np.ndarray, float, float]],
    total_length: float,
    safety_margin_m: float,
    voxel_size_m: float,
    unknown_policy: str,
    min_observed_free_ratio: float,
    ray_free_margin_m: float,
    active_views: Sequence[CalibratedViewAdapter],
    start_tool_mask_fn: Callable[[np.ndarray], np.ndarray] | None,
    active_robot_caps: tuple[Capsule3D, ...],
    robot_cap_pad: float,
    robot_confirmed_globally: bool,
    support_z_cutoff: float | None,
    support_plane_z_m: float | None,
    region_free_memories: Sequence[Mapping[str, Any]] | None,
    active_free_history: Mapping[str, tuple[CalibratedViewAdapter, ...]] | None,
    cursor: Any,
    latency_fn: Callable[[], float],
    max_unconfirmed_probe_m: float = DEFAULT_MAX_UNCONFIRMED_PROBE_M,
    probe_effector_context: Mapping[str, Any] | None = None,
    entity_surface_pts: Mapping[str, np.ndarray] | None = None,
) -> SweptCollisionVerdict | None:
    """Evaluate stationary-target and carried-target hypotheses; return common certified prefix (fail-closed)."""
    prop_eid = str(proposed_payload_entity_id).strip()
    if not prop_eid:
        return None
    can_reposition, _, _ = summarize_camera_repositioning(active_views)
    target_st = (entity_states_3d or {}).get(prop_eid)
    target_keys = (entity_voxel_keys or {}).get(prop_eid)
    if (
        target_st is None
        or target_st.visibility not in ("verified", "partial")
        or bool((target_st.metrics or {}).get("label_ambiguity"))
        or target_keys is None
        or len(target_keys) == 0
    ):
        return SweptCollisionVerdict(
            decision="unknown",
            safe_travel_fraction=0.0,
            safe_travel_distance_m=0.0,
            total_path_length_m=round(float(total_length), 5),
            min_clearance_m=None,
            observed_free_ratio=0.0,
            first_blocking_segment=None,
            first_blocking_xyz_m=None,
            blocking_entity_id=None,
            segments=(),
            cursor=_cursor_to_dict(cursor),
            reason="proposed_payload_unverified_or_ambiguous",
            unknown_cause="no_observation",
            reobservation_hint=None,
            camera_repositioning_supported=can_reposition,
            latency_ms=round(latency_fn(), 3),
            metrics=MappingProxyType(
                {
                    "dual_hypothesis_probe": {
                        "proposed_payload_entity_id": prop_eid,
                        "active": False,
                        "target_found": target_st is not None,
                        "target_visibility": None if target_st is None else target_st.visibility,
                        "target_label_ambiguity": False if target_st is None else bool((target_st.metrics or {}).get("label_ambiguity")),
                        "target_voxel_key_count": 0 if target_keys is None else int(len(target_keys)),
                    }
                }
            ),
        )

    # Auto-derive rigid tool-local payload OBB from target_st.obb at T0 if caller omitted held_obb.
    if held_c_local is None or held_R_local is None or held_half_ext is None:
        T0_ref = wps[0]
        R0_ref = T0_ref[:3, :3]
        t0_ref = T0_ref[:3, 3]
        held_half_ext = 0.5 * target_st.obb.extents_array()
        held_bound_r = float(np.linalg.norm(held_half_ext))
        held_c_local = R0_ref.T @ (target_st.obb.center_array() - t0_ref)
        held_R_local = R0_ref.T @ target_st.obb.rotation_matrix()
        held_probes_local = _obb_local_probes_from_parts(held_c_local, held_R_local, held_half_ext)

    def _owner_of_point(pt_w: np.ndarray, *, allow_target: bool) -> str | None:
        if not entity_states_3d:
            return None
        best_eid: str | None = None
        best_d = 0.025
        for eid, st in entity_states_3d.items():
            if not allow_target and eid == prop_eid:
                continue
            d_b = float(_box_sdf_points(pt_w.reshape(1, 3), st.obb.center_array(), st.obb.rotation_matrix(), 0.5 * st.obb.extents_array())[0])
            if d_b <= best_d:
                best_d = d_b
                best_eid = eid
        return best_eid

    half_vox = 0.5 * float(voxel_size_m)
    cap_m = float(max_unconfirmed_probe_m)
    is_target = np.isin(occ_keys, target_keys, assume_unique=True) if len(occ_keys) > 0 else np.zeros((0,), dtype=bool)
    target_occ_xyz = occ_xyz[is_target] if len(occ_xyz) > 0 else np.empty((0, 3), dtype=np.float64)
    other_occ_xyz = occ_xyz[~is_target] if len(occ_xyz) > 0 else np.empty((0, 3), dtype=np.float64)

    # Gate 1: Require explicit localized initial contact between tool at T0 and target's OWN measured voxels.
    # If tool is far from proposed_payload_entity_id (or touching a wrong target), fail closed with ZERO target exemption!
    d_init_target = _min_tool_clearance_for_points(target_occ_xyz, rots_all[0], trans_all[0], capsules, half_vox)
    c0_mask = d_init_target < float(safety_margin_m)
    init_contact_tol = float(safety_margin_m) + 0.008
    if active_robot_caps:
        init_contact_tol = max(init_contact_tol, min(0.022, float(robot_cap_pad) + 0.002))
    if len(target_occ_xyz) == 0 or not np.any(d_init_target < init_contact_tol):
        check_xyz = occ_xyz
        if support_z_cutoff is not None and len(check_xyz) > 0:
            check_xyz = check_xyz[check_xyz[:, 2] > float(support_z_cutoff)]
        p_tot_nc = len(trans_all)
        nc_min_clear = np.full((p_tot_nc,), np.inf, dtype=np.float64)
        nc_hits = np.zeros((p_tot_nc,), dtype=np.int32)
        nc_c_xyz = np.zeros((p_tot_nc, 3), dtype=np.float64)
        nc_c_valid = np.zeros((p_tot_nc,), dtype=bool)
        if len(check_xyz) > 0:
            nc_tree = cKDTree(check_xyz, balanced_tree=False, compact_nodes=False, leafsize=24)
            for spine_loc, rad in zip(cap_spines, cap_radii):
                k_len = len(spine_loc)
                pts_w = np.einsum("pij,kj->pki", rots_all, spine_loc) + trans_all[:, None, :]
                dub = max(0.10, float(rad) + float(safety_margin_m) + half_vox + 0.05)
                dists, idxs = nc_tree.query(pts_w.reshape(-1, 3), k=1, distance_upper_bound=dub)
                cl = (dists - float(rad) - half_vox).reshape(p_tot_nc, k_len)
                idxs_2d = idxs.reshape(p_tot_nc, k_len)
                c_min = cl.min(axis=1)
                c_arg = cl.argmin(axis=1)
                better = c_min < nc_min_clear
                nc_min_clear = np.where(better, c_min, nc_min_clear)
                hits = cl < float(safety_margin_m)
                nc_hits += np.sum(hits, axis=1, dtype=np.int32)
                for pi in np.flatnonzero(np.any(hits, axis=1)):
                    if not nc_c_valid[pi] or better[pi]:
                        ci = int(idxs_2d[pi, int(c_arg[pi])])
                        if ci < len(check_xyz):
                            nc_c_xyz[pi] = check_xyz[ci]
                            nc_c_valid[pi] = True
        if np.any(nc_hits > 0):
            first_c_seg: int | None = None
            first_c_safe = 0.0
            first_c_samp = 0.0
            first_c_pt: tuple[float, float, float] | None = None
            for seg_idx, s0, s1, alphas_s, seg_start_d, seg_len in seg_meta:
                n_p = max(1, s1 - s0)
                for li in range(s1 - s0):
                    pi = s0 + li
                    if nc_hits[pi] > 0:
                        prev_a = max(0.0, float(alphas_s[li]) - (1.0 / max(1, n_p - 1)))
                        first_c_seg = seg_idx
                        first_c_safe = min(seg_start_d + prev_a * seg_len, cap_m)
                        first_c_samp = seg_start_d + float(alphas_s[li]) * seg_len
                        if nc_c_valid[pi]:
                            first_c_pt = tuple(float(v) for v in nc_c_xyz[pi])
                        break
                if first_c_seg is not None:
                    break
            blk_nc = _owner_of_point(np.asarray(first_c_pt), allow_target=True) if first_c_pt is not None else None
            c_phase_nc, _ = _classify_swept_collision_phase(
                first_c_pt,
                first_c_seg,
                first_c_safe,
                goal_ref_xyz=wps[-1][:3, 3],
                total_length_m=float(total_length),
                num_segments=len(seg_meta),
                exclude_goal_radius_m=0.0,
                max_capsule_radius_m=max(cap_radii),
            )
            min_cl_nc = float(np.min(nc_min_clear)) if np.isfinite(nc_min_clear).any() else None
            sf_nc = float(np.clip(first_c_safe / total_length, 0.0, 1.0)) if total_length > 1e-9 else 0.0
            return SweptCollisionVerdict(
                decision="blocked",
                first_collision_path_distance_m=round(first_c_samp, 5),
                first_unobserved_path_distance_m=None,
                safe_travel_fraction=round(sf_nc, 4),
                safe_travel_distance_m=round(first_c_safe, 5),
                total_path_length_m=round(float(total_length), 5),
                min_clearance_m=None if min_cl_nc is None else round(min_cl_nc, 5),
                observed_free_ratio=0.0,
                first_blocking_segment=first_c_seg,
                first_blocking_xyz_m=first_c_pt,
                blocking_entity_id=blk_nc,
                segments=(),
                cursor=_cursor_to_dict(cursor),
                reason="proposed_payload_not_in_initial_contact_blocked",
                collision_phase=c_phase_nc,
                unknown_cause=None,
                reobservation_hint=None,
                camera_repositioning_supported=can_reposition,
                latency_ms=round(latency_fn(), 3),
                metrics=MappingProxyType(
                    {
                        "dual_hypothesis_probe": {
                            "proposed_payload_entity_id": prop_eid,
                            "active": False,
                            "initial_contact_verified": False,
                            "target_surface_voxel_count": int(len(target_occ_xyz)),
                        }
                    }
                ),
            )
        return SweptCollisionVerdict(
            decision="unknown",
            first_collision_path_distance_m=None,
            first_unobserved_path_distance_m=0.0,
            safe_travel_fraction=0.0,
            safe_travel_distance_m=0.0,
            total_path_length_m=round(float(total_length), 5),
            min_clearance_m=None,
            observed_free_ratio=0.0,
            first_blocking_segment=None,
            first_blocking_xyz_m=None,
            blocking_entity_id=None,
            segments=(),
            cursor=_cursor_to_dict(cursor),
            reason="proposed_payload_not_in_initial_contact",
            unknown_cause="unproven_continuous_clearance",
            reobservation_hint={
                "missing_evidence": ["localized_initial_tool_target_contact"],
                "target_entity_id": prop_eid,
                "unknown_cause": "unproven_continuous_clearance",
                "reason": f"Tool at start pose is not in localized initial contact with {prop_eid!r}.",
            },
            camera_repositioning_supported=can_reposition,
            latency_ms=round(latency_fn(), 3),
            metrics=MappingProxyType(
                {
                    "dual_hypothesis_probe": {
                        "proposed_payload_entity_id": prop_eid,
                        "active": False,
                        "initial_contact_verified": False,
                        "target_surface_voxel_count": int(len(target_occ_xyz)),
                    }
                }
            ),
        )

    # Gate 2: Support-plane separation honesty (forbid descending into support).
    eff_support_cutoff = support_z_cutoff
    eff_sup_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
    corners_loc = np.array(
        [[sx * held_half_ext[0], sy * held_half_ext[1], sz * held_half_ext[2]]
         for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )
    obb_c0 = rots_all[0] @ held_c_local + trans_all[0]
    obb_R0 = rots_all[0] @ held_R_local
    held_z0_min = float(np.min((corners_loc @ obb_R0.T + obb_c0[None, :])[:, 2]))
    held_z_mins = np.array(
        [float(np.min((corners_loc @ (rots_all[pi] @ held_R_local).T + (rots_all[pi] @ held_c_local + trans_all[pi])[None, :])[:, 2]))
         for pi in range(len(trans_all))],
        dtype=np.float64,
    )
    descending_into_support = bool(np.min(held_z_mins) < held_z0_min - 0.003)
    if eff_support_cutoff is not None and held_z0_min <= eff_support_cutoff + 0.020 and descending_into_support:
        eff_support_cutoff = None

    if eff_support_cutoff is not None and len(other_occ_xyz) > 0:
        keep_non_sup = other_occ_xyz[:, 2] > eff_support_cutoff
        other_occ_xyz = other_occ_xyz[keep_non_sup]

    p_tot = len(trans_all)
    other_tree = cKDTree(other_occ_xyz, balanced_tree=False, compact_nodes=False, leafsize=24) if len(other_occ_xyz) > 0 else None
    non_c0_target = target_occ_xyz[~c0_mask]
    c0_target = target_occ_xyz[c0_mask]
    c0_d_init = d_init_target[c0_mask]

    # ---------------- Branch A: Stationary-target hypothesis ----------------
    stat_min_clear = np.full((p_tot,), np.inf, dtype=np.float64)
    stat_occ_hits = np.zeros((p_tot,), dtype=np.int32)
    stat_c_xyz = np.zeros((p_tot, 3), dtype=np.float64)
    stat_c_valid = np.zeros((p_tot,), dtype=bool)
    stat_reason: list[str | None] = [None] * p_tot

    # Stationary tool vs ALL non-target voxels + non-contact target voxels (zero relaxation!)
    stat_hard_xyz = np.vstack([other_occ_xyz, non_c0_target]) if (len(other_occ_xyz) and len(non_c0_target)) else (other_occ_xyz if len(other_occ_xyz) else non_c0_target)
    stat_hard_tree = cKDTree(stat_hard_xyz, balanced_tree=False, compact_nodes=False, leafsize=24) if len(stat_hard_xyz) > 0 else None
    if stat_hard_tree is not None:
        for spine_loc, rad in zip(cap_spines, cap_radii):
            k_len = len(spine_loc)
            pts_w = np.einsum("pij,kj->pki", rots_all, spine_loc) + trans_all[:, None, :]
            dub = max(0.10, float(rad) + float(safety_margin_m) + half_vox + 0.05)
            dists, idxs = stat_hard_tree.query(pts_w.reshape(-1, 3), k=1, distance_upper_bound=dub)
            cl = (dists - float(rad) - half_vox).reshape(p_tot, k_len)
            idxs_2d = idxs.reshape(p_tot, k_len)
            c_min = cl.min(axis=1)
            c_arg = cl.argmin(axis=1)
            better = c_min < stat_min_clear
            stat_min_clear = np.where(better, c_min, stat_min_clear)
            hits = cl < float(safety_margin_m)
            stat_occ_hits += np.sum(hits, axis=1, dtype=np.int32)
            for pi in np.flatnonzero(np.any(hits, axis=1)):
                if not stat_c_valid[pi] or better[pi]:
                    ci = int(idxs_2d[pi, int(c_arg[pi])])
                    if ci < len(stat_hard_xyz):
                        stat_c_xyz[pi] = stat_hard_xyz[ci]
                        stat_c_valid[pi] = True
                        stat_reason[pi] = "stationary_branch_obstacle_or_new_target_contact"

    # Stationary tool vs localized initial-contact target voxels C0: ZERO new penetration allowed!
    # Also guard against a cylinder capsule pushing straight through a single-view front surface
    # into the target's unobserved interior (where point-to-segment distance saturates at -radius).
    if len(c0_target) > 0:
        t_c = target_st.obb.center_array()
        t_R = target_st.obb.rotation_matrix()
        t_h = 0.5 * target_st.obb.extents_array()
        d_obb_init = min(
            float(np.min(_signed_box_sdf_points(sl @ rots_all[0].T + trans_all[0][None, :], t_c, t_R, t_h))) - float(rad)
            for sl, rad in zip(cap_spines, cap_radii)
        )
        for pi in range(1, p_tot):
            d_pi = _min_tool_clearance_for_points(c0_target, rots_all[pi], trans_all[pi], capsules, half_vox)
            deeper = (d_pi < float(safety_margin_m)) & (d_pi < (c0_d_init - _PENETRATION_TOL_M))
            if np.any(deeper):
                worst_j = int(np.argmin(d_pi - c0_d_init))
                stat_occ_hits[pi] += int(np.count_nonzero(deeper))
                stat_min_clear[pi] = min(float(stat_min_clear[pi]), float(d_pi[worst_j]))
                if not stat_c_valid[pi]:
                    stat_c_xyz[pi] = c0_target[worst_j]
                    stat_c_valid[pi] = True
                    stat_reason[pi] = "stationary_branch_increased_penetration"
            else:
                d_obb_pi = min(
                    float(np.min(_signed_box_sdf_points(sl @ rots_all[pi].T + trans_all[pi][None, :], t_c, t_R, t_h))) - float(rad)
                    for sl, rad in zip(cap_spines, cap_radii)
                )
                if d_obb_pi < float(safety_margin_m) and d_obb_pi < (d_obb_init - _PENETRATION_TOL_M):
                    worst_j = int(np.argmin(d_pi))
                    stat_occ_hits[pi] += 1
                    stat_min_clear[pi] = min(float(stat_min_clear[pi]), float(d_obb_pi))
                    if not stat_c_valid[pi]:
                        stat_c_xyz[pi] = c0_target[worst_j]
                        stat_c_valid[pi] = True
                        stat_reason[pi] = "stationary_branch_increased_penetration"

    stat_probes = np.einsum("pij,kj->pki", rots_all, cap_probes_local) + trans_all[:, None, :]
    stat_free, stat_far = _eval_observability(
        stat_probes,
        active_views=active_views,
        ray_free_margin_m=ray_free_margin_m,
        self_voxel_tree=cKDTree(c0_target) if len(c0_target) > 0 else None,
        voxel_size_m=voxel_size_m,
        start_tool_mask_fn=start_tool_mask_fn,
        cap_radii=cap_radii,
        active_robot_caps=active_robot_caps,
        robot_cap_pad=robot_cap_pad,
        robot_confirmed_globally=robot_confirmed_globally,
        support_z_cutoff=eff_support_cutoff,
        support_plane_z_m=support_plane_z_m,
        region_free_memories=region_free_memories,
        active_free_history=active_free_history,
    )
    branch_a = _summarize_branch(
        name="stationary",
        pose_min_clear=stat_min_clear,
        pose_occ_hits=stat_occ_hits,
        pose_contact_xyz=stat_c_xyz,
        pose_contact_valid=stat_c_valid,
        pose_block_reason=stat_reason,
        free_by_pose=stat_free,
        probes_all=stat_probes,
        seg_meta=seg_meta,
        total_length=total_length,
        unknown_policy=unknown_policy,
        min_observed_free_ratio=min_observed_free_ratio,
        owner_of_point=lambda p: _owner_of_point(p, allow_target=True),
        active_views=active_views,
        active_robot_caps=active_robot_caps,
        ray_free_margin_m=ray_free_margin_m,
        voxel_size_m=voxel_size_m,
    )

    # Optional calibrated closed-loop mechanical enclosure proof (probe-specific hypothesis narrowing ONLY;
    # NEVER commits held_by_effector and NEVER excludes non-target / residual occupancy!).
    enclosure_res: dict[str, Any] = {"proven": False, "reason": "no_effector_context"}
    if probe_effector_context is not None:
        enc_T0, enc_T1, violated = _straight_pure_translation_endpoints(wps)
        if violated is not None:
            # Distinguish an unsupported path from genuinely missing effector context.
            enclosure_res = {"proven": False, "reason": "enclosure_path_unsupported",
                             "violated_path_constraint": violated}
        else:
            dense_t = (entity_surface_pts or {}).get(prop_eid)
            if dense_t is not None and len(dense_t) > 0:
                arr_d = np.asarray(dense_t, dtype=np.float64).reshape(-1, 3)
                # Use STRICTLY current-tick live measured surface points restricted to uncontested
                # target-owned voxel keys (never leak stale occluded prior-frame target_occ_xyz into
                # live pad contact / loop verification!).
                inv_v_e = 1.0 / float(voxel_size_m)
                d_keys = _pack_voxel_keys(np.floor(arr_d * inv_v_e).astype(np.int32))
                encl_target_pts = arr_d[np.isin(d_keys, target_keys, assume_unique=True)]
            else:
                encl_target_pts = target_occ_xyz
            enclosure_res = evaluate_closed_loop_enclosure(
                T0=enc_T0,
                T1=enc_T1,
                eff_spec=probe_effector_context.get("effector_spec"),
                eff_state_obs=probe_effector_context.get("effector_state"),
                target_occ_xyz=encl_target_pts,
                other_occ_xyz=other_occ_xyz,
                active_views=active_views,
                voxel_size_m=voxel_size_m,
                max_skew_ns=int(probe_effector_context.get("max_skew_ns", 100_000_000)),
                ray_free_margin_m=ray_free_margin_m,
                robot_link_capsules_world=active_robot_caps,
                preclosure_candidates=probe_effector_context.get("preclosure_candidates") or (),
            )
    enclosure_narrowed = bool(
        enclosure_res.get("proven")
        and branch_a["decision"] == "blocked"
        and branch_a["blocking_entity_id"] == prop_eid
    )
    allowed_slack_m = float(enclosure_res.get("allowed_slack_m", 0.0)) if enclosure_narrowed else 0.0
    carried_safety_m = float(safety_margin_m) + allowed_slack_m

    # ---------------- Branch B: Carried-target hypothesis ----------------
    # Omit ONLY target's OWN measured surface voxels (target_occ_xyz); keep ALL other_occ_xyz
    # (including any foreign obstacle inside target's OBB!).
    # Initial support contact strictly beneath held_obb at T0 is allowed ONLY when strictly separating!
    car_min_clear = np.full((p_tot,), np.inf, dtype=np.float64)
    car_occ_hits = np.zeros((p_tot,), dtype=np.int32)
    car_c_xyz = np.zeros((p_tot, 3), dtype=np.float64)
    car_c_valid = np.zeros((p_tot,), dtype=bool)
    car_reason: list[str | None] = [None] * p_tot

    if other_tree is not None:
        # Tool capsules vs other_occ_xyz
        for spine_loc, rad in zip(cap_spines, cap_radii):
            k_len = len(spine_loc)
            pts_w = np.einsum("pij,kj->pki", rots_all, spine_loc) + trans_all[:, None, :]
            dub = max(0.10, float(rad) + carried_safety_m + half_vox + 0.05)
            dists, idxs = other_tree.query(pts_w.reshape(-1, 3), k=1, distance_upper_bound=dub)
            cl = (dists - float(rad) - half_vox).reshape(p_tot, k_len)
            idxs_2d = idxs.reshape(p_tot, k_len)
            c_min = cl.min(axis=1)
            c_arg = cl.argmin(axis=1)
            better = c_min < car_min_clear
            car_min_clear = np.where(better, c_min, car_min_clear)
            hits = cl < carried_safety_m
            car_occ_hits += np.sum(hits, axis=1, dtype=np.int32)
            for pi in np.flatnonzero(np.any(hits, axis=1)):
                if not car_c_valid[pi] or better[pi]:
                    ci = int(idxs_2d[pi, int(c_arg[pi])])
                    if ci < len(other_occ_xyz):
                        car_c_xyz[pi] = other_occ_xyz[ci]
                        car_c_valid[pi] = True
                        car_reason[pi] = "carried_branch_tool_collision"

        # Identify initial exterior grazing / resting contact voxels at T0 (e.g. hotplate support or
        # alcove wall resting against target at T0, strictly OUTSIDE target OBB interior `d0 >= -0.006m`).
        # Permit ONLY when the carried payload strictly separates from those exact voxels with ZERO new
        # penetration; any foreign obstacle INSIDE target's OBB (`d0 < -0.006m`) or pushed into ALWAYS blocks!
        resting_s0_idx: set[int] = set()
        resting_s0_d0: dict[int, float] = {}
        search_r = float(held_bound_r) + carried_safety_m + half_vox + 0.005
        init_cands = other_tree.query_ball_point(obb_c0, r=search_r)
        if init_cands:
            ic_arr = np.asarray(init_cands, dtype=np.int64)
            ic_pts = other_occ_xyz[ic_arr]
            ic_d0 = _signed_box_sdf_points(ic_pts, obb_c0, obb_R0, held_half_ext) - half_vox
            obb_c_end = rots_all[-1] @ held_c_local + trans_all[-1]
            obb_R_end = rots_all[-1] @ held_R_local
            ic_dend = _signed_box_sdf_points(ic_pts, obb_c_end, obb_R_end, held_half_ext) - half_vox
            # Exterior resting contact (not embedded inside target OBB!) that strictly separates by end of probe.
            grazing_sep = (ic_d0 >= -0.006) & (ic_d0 < float(safety_margin_m)) & (ic_dend > ic_d0 + 0.002)
            # Also allow under-object support grazing when strictly lifting upward (`not descending_into_support`).
            if not descending_into_support and float(held_z_mins[-1]) > held_z0_min + 0.004:
                grazing_sep |= (ic_d0 >= -0.012) & (ic_d0 < float(safety_margin_m)) & (ic_pts[:, 2] <= held_z0_min + 0.025) & (ic_dend > ic_d0 + 0.002)
            for idx_v, dv in zip(ic_arr[grazing_sep], ic_d0[grazing_sep]):
                resting_s0_idx.add(int(idx_v))
                resting_s0_d0[int(idx_v)] = float(dv)

        # Swept held_obb vs other_occ_xyz
        obb_centers_w = np.einsum("pij,j->pi", rots_all, held_c_local) + trans_all
        nn_dists, _ = other_tree.query(obb_centers_w, k=1, distance_upper_bound=search_r + 0.04)
        near_poses = np.flatnonzero(nn_dists <= search_r)
        far_mask = nn_dists > search_r
        if np.any(far_mask):
            car_min_clear[far_mask] = np.minimum(car_min_clear[far_mask], nn_dists[far_mask] - held_bound_r - half_vox)
        if len(near_poses) > 0:
            cand_lists = other_tree.query_ball_point(obb_centers_w[near_poses], r=search_r)
            for local_i, cand_idxs in enumerate(cand_lists):
                if not cand_idxs:
                    continue
                pi = int(near_poses[local_i])
                cand_arr = np.asarray(cand_idxs, dtype=np.int64)
                cand_pts = other_occ_xyz[cand_arr]
                obb_R_w = rots_all[pi] @ held_R_local
                d_box = _signed_box_sdf_points(cand_pts, obb_centers_w[pi], obb_R_w, held_half_ext) - half_vox
                hit_b = d_box < carried_safety_m
                if resting_s0_idx and np.any(hit_b):
                    # Permit initial exterior resting/support contact ONLY while strictly non-penetrating.
                    for loc_j in np.flatnonzero(hit_b):
                        g_idx = int(cand_arr[loc_j])
                        if g_idx in resting_s0_idx and float(d_box[loc_j]) >= resting_s0_d0[g_idx] - _PENETRATION_TOL_M:
                            hit_b[loc_j] = False
                if np.any(hit_b):
                    hit_locs = np.flatnonzero(hit_b)
                    min_loc = int(hit_locs[int(np.argmin(d_box[hit_locs]))])
                    c_min = float(d_box[min_loc])
                    prev_min_c = float(car_min_clear[pi])
                    car_min_clear[pi] = min(prev_min_c, c_min)
                    car_occ_hits[pi] += int(len(hit_locs))
                    if not car_c_valid[pi] or c_min < prev_min_c:
                        car_c_xyz[pi] = cand_pts[min_loc]
                        car_c_valid[pi] = True
                        car_reason[pi] = "carried_branch_payload_collision"
                else:
                    car_min_clear[pi] = min(float(car_min_clear[pi]), float(np.min(d_box)))

    all_car_probes = np.vstack([cap_probes_local, held_probes_local]) if len(held_probes_local) else cap_probes_local
    car_probes = np.einsum("pij,kj->pki", rots_all, all_car_probes) + trans_all[:, None, :]
    car_free, car_far = _eval_observability(
        car_probes,
        active_views=active_views,
        ray_free_margin_m=ray_free_margin_m,
        self_voxel_tree=cKDTree(target_occ_xyz),
        self_obb_t0=(obb_c0, obb_R0, held_half_ext),
        voxel_size_m=voxel_size_m,
        start_tool_mask_fn=start_tool_mask_fn,
        cap_radii=cap_radii,
        active_robot_caps=active_robot_caps,
        robot_cap_pad=robot_cap_pad,
        robot_confirmed_globally=robot_confirmed_globally,
        support_z_cutoff=eff_support_cutoff,
        support_plane_z_m=support_plane_z_m,
        region_free_memories=region_free_memories,
        active_free_history=active_free_history,
    )
    branch_b = _summarize_branch(
        name="carried",
        pose_min_clear=car_min_clear,
        pose_occ_hits=car_occ_hits,
        pose_contact_xyz=car_c_xyz,
        pose_contact_valid=car_c_valid,
        pose_block_reason=car_reason,
        free_by_pose=car_free,
        probes_all=car_probes,
        seg_meta=seg_meta,
        total_length=total_length,
        unknown_policy=unknown_policy,
        min_observed_free_ratio=min_observed_free_ratio,
        owner_of_point=lambda p: _owner_of_point(p, allow_target=False),
        active_views=active_views,
        active_robot_caps=active_robot_caps,
        ray_free_margin_m=ray_free_margin_m,
        voxel_size_m=voxel_size_m,
    )

    # ---------------- Common certified prefix (intersection of Branch A & Branch B) ----------------
    raw_common_safe = branch_b["safe_dist"] if enclosure_narrowed else min(branch_a["safe_dist"], branch_b["safe_dist"])
    common_safe = min(raw_common_safe, cap_m)
    prefix_capped = raw_common_safe > cap_m + 1e-6
    if enclosure_narrowed:
        if branch_b["decision"] == "blocked":
            win = branch_b
            decision = "blocked"
            reason = win["reason"]
            unknown_cause = None
            reobs_hint = None
        elif branch_b["decision"] == "unknown":
            win = branch_b
            decision = "unknown"
            reason = win["reason"]
            unknown_cause = win["unknown_cause"]
            reobs_hint = win["reobs_hint"]
        elif total_length > cap_m + 1e-6:
            prefix_capped = True
            common_safe = min(common_safe, cap_m)
            win = branch_b
            decision = "unknown"
            reason = "pre_confirmation_probe_requires_reobservation_after_prefix"
            unknown_cause = "unproven_continuous_clearance"
            reobs_hint = {
                "missing_evidence": ["observed_comotion_after_probe_prefix"],
                "target_entity_id": prop_eid,
                "unknown_cause": unknown_cause,
                "recovery_action": "execute_certified_prefix_and_reobserve",
                "reason": f"Execute only the certified prefix ({common_safe:.3f}m) and re-observe to confirm attachment.",
            }
        else:
            win = branch_b
            decision = "clear"
            reason = "dual_hypothesis_probe_closed_loop_enclosure_certified"
            unknown_cause = None
            reobs_hint = None
    elif branch_a["decision"] == "blocked" or branch_b["decision"] == "blocked":
        # Pick the branch with the earliest blocking distance.
        a_d = branch_a["first_coll_dist"] if branch_a["decision"] == "blocked" else float("inf")
        b_d = branch_b["first_coll_dist"] if branch_b["decision"] == "blocked" else float("inf")
        win = branch_a if a_d <= b_d else branch_b
        decision = "blocked"
        reason = win["reason"]
        unknown_cause = None
        reobs_hint = None
    elif branch_a["decision"] == "unknown" or branch_b["decision"] == "unknown":
        a_d = branch_a["first_unobs_dist"] if branch_a["decision"] == "unknown" else float("inf")
        b_d = branch_b["first_unobs_dist"] if branch_b["decision"] == "unknown" else float("inf")
        win = branch_a if a_d <= b_d else branch_b
        decision = "unknown"
        reason = win["reason"]
        unknown_cause = win["unknown_cause"]
        reobs_hint = win["reobs_hint"]
    elif total_length > cap_m + 1e-6:
        # Unconfirmed payload probe cannot certify arbitrary long carries without re-observation!
        prefix_capped = True
        common_safe = min(common_safe, cap_m)
        win = branch_b
        decision = "unknown"
        reason = "pre_confirmation_probe_requires_reobservation_after_prefix"
        unknown_cause = "unproven_continuous_clearance"
        reobs_hint = {
            "missing_evidence": ["observed_comotion_after_probe_prefix"],
            "target_entity_id": prop_eid,
            "unknown_cause": unknown_cause,
            "recovery_action": "execute_certified_prefix_and_reobserve",
            "reason": f"Execute only the common certified prefix ({common_safe:.3f}m) and re-observe to confirm attachment.",
        }
    else:
        win = branch_b
        decision = "clear"
        reason = "dual_hypothesis_probe_certified_free"
        unknown_cause = None
        reobs_hint = None

    safe_frac = (common_safe / total_length) if total_length > 1e-9 else (1.0 if decision == "clear" else 0.0)
    safe_frac = float(np.clip(safe_frac, 0.0, 1.0))
    min_obs = branch_b["observed_free_ratio"] if enclosure_narrowed else min(branch_a["observed_free_ratio"], branch_b["observed_free_ratio"])
    cl_vals = [v for v in ((branch_b["min_clearance_m"],) if enclosure_narrowed else (branch_a["min_clearance_m"], branch_b["min_clearance_m"])) if v is not None]
    min_cl = min(cl_vals) if cl_vals else None
    first_c_dist = win["first_coll_sample"] if decision == "blocked" else None
    if decision == "unknown":
        first_u_dist = common_safe if prefix_capped else win["first_unobs_sample"]
    elif win["first_unobs_sample"] is not None:
        # `clear` under `allow_unknown_with_ratio` may still retain unobserved pockets.
        # Surface where the first one begins so the caller is never blind to it.
        first_u_dist = win["first_unobs_sample"]
    else:
        first_u_dist = None
    c_phase, _ = _classify_swept_collision_phase(
        win["first_coll_xyz"] if decision == "blocked" else None,
        win["first_coll_seg"] if decision == "blocked" else None,
        win["first_coll_dist"] if decision == "blocked" else None,
        goal_ref_xyz=wps[-1][:3, 3],
        total_length_m=float(total_length),
        num_segments=len(seg_meta),
        exclude_goal_radius_m=0.0,
        max_capsule_radius_m=max(cap_radii),
    )
    return SweptCollisionVerdict(
        decision=decision,
        first_collision_path_distance_m=None if first_c_dist is None else round(float(first_c_dist), 5),
        first_unobserved_path_distance_m=None if first_u_dist is None else round(float(first_u_dist), 5),
        safe_travel_fraction=round(safe_frac, 4),
        safe_travel_distance_m=round(common_safe, 5),
        total_path_length_m=round(float(total_length), 5),
        min_clearance_m=None if min_cl is None else round(float(min_cl), 5),
        observed_free_ratio=round(float(min_obs), 4),
        first_blocking_segment=win["first_coll_seg"] if decision == "blocked" else None,
        first_blocking_xyz_m=win["first_coll_xyz"] if decision == "blocked" else None,
        blocking_entity_id=win["blocking_entity_id"] if decision == "blocked" else None,
        segments=win["segments"],
        cursor=_cursor_to_dict(cursor),
        reason=reason,
        collision_phase=c_phase,
        unknown_cause=unknown_cause,
        reobservation_hint=reobs_hint,
        camera_repositioning_supported=can_reposition,
        latency_ms=round(latency_fn(), 3),
        metrics=MappingProxyType(
            {
                "first_collision_path_distance_m": None if first_c_dist is None else round(float(first_c_dist), 5),
                "first_unobserved_path_distance_m": None if first_u_dist is None else round(float(first_u_dist), 5),
                "collision_phase": c_phase,
                "excluded_held_voxel_count": 0,
                "confirmed_held_entity_ids": [],
                "caller_excluded_entity_ids": [],
                "spatial_excluded_held_entity_ids": [],
                "far_plane_free_probes": int(stat_far + car_far),
                "dual_hypothesis_probe": {
                    "proposed_payload_entity_id": prop_eid,
                    "active": True,
                    "initial_contact_voxel_count": int(np.count_nonzero(c0_mask)),
                    "target_surface_voxel_count": int(len(target_occ_xyz)),
                    "common_certified_prefix_m": round(common_safe, 5),
                    "prefix_capped_for_reobservation": prefix_capped,
                    "stationary_branch_narrowed_by_enclosure": enclosure_narrowed,
                    "carried_envelope_slack_m": round(allowed_slack_m, 5),
                    "closed_loop_enclosure": enclosure_res,
                    "stationary_branch": {
                        "decision": branch_a["decision"],
                        "reason": branch_a["reason"],
                        "safe_travel_distance_m": round(branch_a["safe_dist"], 5),
                        "blocking_entity_id": branch_a["blocking_entity_id"],
                    },
                    "carried_branch": {
                        "decision": branch_b["decision"],
                        "reason": branch_b["reason"],
                        "safe_travel_distance_m": round(branch_b["safe_dist"], 5),
                        "blocking_entity_id": branch_b["blocking_entity_id"],
                    },
                },
            }
        ),
    )


def dispatch_dual_hypothesis_probe(
    *,
    proposed_payload_entity_id: str,
    wps: Sequence[np.ndarray],
    step_m: float,
    capsules: Sequence[Capsule3D],
    cap_radii: Sequence[float],
    held_c_local: np.ndarray | None,
    held_bound_r: float,
    occ_keys_raw: np.ndarray,
    occ_xyz: np.ndarray,
    in_ex_pre_sup: np.ndarray,
    **kwargs: Any,
) -> SweptCollisionVerdict | None:
    """Pre-interpolate SE(3) segments and dispatch ``evaluate_dual_hypothesis_probe``."""
    seg_pairs = [(wps[i], wps[i + 1]) for i in range(len(wps) - 1)] if len(wps) > 1 else [(wps[0], wps[0])]
    if held_c_local is not None:
        held_rot_r = float(np.linalg.norm(held_c_local)) + held_bound_r
    else:
        ent_states = kwargs.get("entity_states_3d") or {}
        tst = ent_states.get(str(proposed_payload_entity_id).strip())
        if tst is not None:
            t_ext_r = 0.5 * float(np.linalg.norm(tst.obb.extents_array()))
            held_rot_r = float(np.linalg.norm(tst.obb.center_array() - wps[0][:3, 3])) + t_ext_r
        else:
            held_rot_r = held_bound_r
    cap_max_r = max(
        (
            max(
                float(np.linalg.norm(np.asarray(c.p0_local_m, dtype=np.float64))),
                float(np.linalg.norm(np.asarray(c.p1_local_m, dtype=np.float64))),
            )
            + float(c.radius_m)
            for c in capsules
        ),
        default=0.0,
    )
    eff_r = max(held_rot_r, cap_max_r, max(cap_radii))
    seg_meta: list[tuple[int, int, int, np.ndarray, float, float]] = []
    rots_l: list[np.ndarray] = []
    trans_l: list[np.ndarray] = []
    cur_p, tot_len = 0, 0.0
    for s_idx, (T0_s, T1_s) in enumerate(seg_pairs):
        rs, ts, als, slen = _interpolate_se3_segment(T0_s, T1_s, step_m=step_m, held_radius_m=eff_r)
        seg_meta.append((s_idx, cur_p, cur_p + len(als), als, tot_len, slen))
        rots_l.append(rs)
        trans_l.append(ts)
        cur_p += len(als)
        tot_len += slen
    return evaluate_dual_hypothesis_probe(
        proposed_payload_entity_id=proposed_payload_entity_id,
        occ_keys=occ_keys_raw[~in_ex_pre_sup],
        occ_xyz=occ_xyz[~in_ex_pre_sup],
        wps=wps,
        capsules=capsules,
        cap_radii=cap_radii,
        held_c_local=held_c_local,
        held_bound_r=held_bound_r,
        rots_all=np.concatenate(rots_l, axis=0),
        trans_all=np.concatenate(trans_l, axis=0),
        seg_meta=seg_meta,
        total_length=tot_len,
        **kwargs,
    )
