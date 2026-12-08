"""Unified 3D Volumetric Entity Graph orchestrator & backward-compatible façade.

Layered submodules inside ``evidencescene.volumetric`` (strictly pure leaf ``volumetric -> ['primitives']``):
- :mod:`evidencescene.volumetric.graph_types`: immutable 3D state/diff datatypes and view adapter.
- :mod:`evidencescene.volumetric.geometry_ops`: OBB fitting, multi-plane support, backprojection, ray visibility.
- :mod:`evidencescene.volumetric.standing_and_rgb`: standing-shaft parallax correction, RGB plane projection, cavity dedup.
- :mod:`evidencescene.volumetric.pile_clustering`: crowded-pile unmerging, mask-free 3D clustering, mask proposals.
- :mod:`evidencescene.volumetric.scene_delta`: occlusion-honest ``compute_scene_delta``.
"""

from __future__ import annotations

from dataclasses import replace
import math
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from evidencescene.volumetric.clearance_primitives import (
    _box_sdf_points,
    mask_points_in_world_capsules,
    normalize_world_capsules,
    robot_capsule_pad_m,
)

from evidencescene.volumetric.geometry_ops import (
    _backproject_view_points,
    _backproject_view_points_with_rc,
    _detect_cavity_and_interior_split,
    _detect_support_planes,
    _estimate_support_plane_z,
    _evaluate_obb_ray_visibility,
    _filter_multi_plane_foreground,
    _is_anonymous_entity_id,
    _is_cluster_receptacle_body,
    _is_underside_gap_observed_free,
    _is_vertical_gap_solid_bridge,
    _min_dist_to_polygon_edges_2d,
    _min_surface_distance_m,
    _normalize_unmerge_mode,
    _point_in_plane_xy,
    _points_in_polygon_2d,
    _points_in_receptacle_xy,
    _project_obb_bboxes_by_cam,
    _resolve_local_support_plane,
    _split_vertical_air_gap_3d,
    _xy_overlap_ratio,
    _xy_pca_extents,
    fit_oriented_box_3d,
    serialize_support_planes,
)
from evidencescene.volumetric.graph_types import (
    DELTA_CLASSES,
    ENTITY_VISIBILITY_STATES,
    VOLUMETRIC_RELATIONS,
    CalibratedViewAdapter,
    EntityMaskHint2D,
    HeightDistribution3D,
    ObjectState3D,
    ObjectStateDelta,
    OrientedBox3D,
    SceneStateDiff,
    VolumetricEntityGraphResult,
    VolumetricRelationEdge,
    _cursor_to_dict,
    _fast_lab_signature,
    _fast_quantiles_1d,
    _lab_similarity,
)
from evidencescene.volumetric.pile_clustering import (
    ANTI_SPLIT_3D_MODES,
    _cluster_mask_free_3d,
    _estimate_monocular_2d_table_contacts,
    _extract_mask_proposals_3d,
    _normalize_anti_split_mode,
    _unmerge_crowded_pile_cluster,
    detect_and_merge_3d_split_masks,
)
from evidencescene.volumetric.scene_delta import (
    _symmetric_obb_rotation_deg,
    compute_scene_delta,
)
from evidencescene.volumetric.standing_and_rgb import (
    deduplicate_cavity_entities_3d,
    estimate_standing_shaft_3d,
    project_rgb_mask_to_plane,
)


def build_volumetric_entity_graph(
    views: Sequence[CalibratedViewAdapter],
    *,
    mask_hints: Sequence[EntityMaskHint2D] = (),
    support_plane_z_m: float | None = None,
    prev_states: Mapping[str, ObjectState3D] | None = None,
    verified_entity_anchors: Mapping[str, Sequence[float]] | None = None,
    cursor: Any | None = None,
    voxel_size_m: float = 0.008,
    stride: int = 2,
    min_cluster_points: int = 16,
    max_entities: int = 32,
    adjacent_contact_tol_m: float = 0.022,
    support_gap_tol_m: float = 0.022,
    min_next_entity_seq: int = 0,
    roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    clustering_mode: str = "auto",
    robot_link_capsules_world: Sequence[Any] | None = None,
    unmerge_crowded_clusters: str | bool = "auto",
    receptacle_bounds_xy: Sequence[tuple[float, float, float, float]] = (),
    registered_receptacles: Sequence[Mapping[str, Any]] = (),
    receptacle_residual_min_height_m: float | None = None,
    anti_split_3d: str | bool = "annotate",
    reach_envelopes: Sequence[Mapping[str, Any]] | None = None,
) -> VolumetricEntityGraphResult:
    """Build persistent multi-view ``ObjectState3D`` map + physical ``VolumetricRelationEdge`` graph.

    Supports ``mask_free``, ``mask_assisted``, and ``hybrid`` (mask-assisted proposals PLUS
    residual unmasked 3D foreground clustering so external 2D detector misses still surface
    as tracked residual entities). Honors optional ``roi_bounds_m`` workspace clipping so far
    background walls never pollute the entity graph.
    """
    t0 = time.perf_counter()
    req_mode = str(clustering_mode or "auto").strip().lower()
    if req_mode not in ("auto", "mask_free", "mask_assisted", "hybrid"):
        raise ValueError(f"Unsupported clustering_mode {clustering_mode!r}")
    unmerge_mode_norm = _normalize_unmerge_mode(unmerge_crowded_clusters)
    anti_split_mode_norm = _normalize_anti_split_mode(anti_split_3d)
    if not views:
        return VolumetricEntityGraphResult(
            entity_states_3d=MappingProxyType({}),
            relation_edges=(),
            support_plane_z_m=0.0 if support_plane_z_m is None else float(support_plane_z_m),
            mode=(req_mode if req_mode != "auto" else ("hybrid" if mask_hints else "mask_free")),
            latency_ms=0.0,
            metrics={"camera_count": 0},
        )

    views_by_id = {v.camera_id: v for v in views}
    cam_id_list = [v.camera_id for v in views]

    # Step 1: Back-project calibrated views (auto-stride so large frames stay within <= 6 ms budget)
    all_pts_list: list[np.ndarray] = []
    all_rgb_list: list[np.ndarray] = []
    all_cam_idx_list: list[np.ndarray] = []
    all_rc_list: list[np.ndarray] = []
    view_sub_shapes: list[tuple[int, int]] = []
    resolutions: dict[str, list[int]] = {}
    effective_strides: dict[str, int] = {}
    per_view_pt_budget = 28000.0 if len(views) <= 2 else max(14000.0, min(28000.0, 60000.0 / float(len(views))))
    for cidx, view in enumerate(views):
        eff_st = max(int(stride), int(math.ceil(math.sqrt((view.height * view.width) / per_view_pt_budget))))
        resolutions[view.camera_id] = [int(view.height), int(view.width)]
        effective_strides[view.camera_id] = int(eff_st)
        pw, rgb, sub_rc, sub_shape = _backproject_view_points_with_rc(view, stride=eff_st)
        view_sub_shapes.append(sub_shape)
        if len(pw):
            all_pts_list.append(pw)
            all_rgb_list.append(rgb)
            all_cam_idx_list.append(np.full(len(pw), cidx, dtype=np.int32))
            all_rc_list.append(sub_rc)

    if all_pts_list:
        all_pts = np.vstack(all_pts_list)
        all_rgb = np.vstack(all_rgb_list)
        all_cam_idx = np.concatenate(all_cam_idx_list)
        all_rc = np.vstack(all_rc_list)
    else:
        all_pts = np.zeros((0, 3), dtype=np.float64)
        all_rgb = np.zeros((0, 3), dtype=np.uint8)
        all_cam_idx = np.zeros((0,), dtype=np.int32)
        all_rc = np.zeros((0, 2), dtype=np.int32)

    if roi_bounds_m is not None and len(all_pts) > 0:
        (x0, x1), (y0, y1), (z0, z1) = roi_bounds_m
        in_roi = (
            (all_pts[:, 0] >= float(x0)) & (all_pts[:, 0] <= float(x1))
            & (all_pts[:, 1] >= float(y0)) & (all_pts[:, 1] <= float(y1))
            & (all_pts[:, 2] >= float(z0)) & (all_pts[:, 2] <= float(z1))
        )
        all_pts = all_pts[in_roi]
        all_rgb = all_rgb[in_roi]
        all_cam_idx = all_cam_idx[in_roi]
        all_rc = all_rc[in_roi]

    if robot_link_capsules_world and len(all_pts) > 0:
        norm_rcaps = normalize_world_capsules(robot_link_capsules_world)
        if norm_rcaps:
            rcap_pad_eg = robot_capsule_pad_m(voxel_size_m)
            in_rcap = mask_points_in_world_capsules(all_pts, norm_rcaps, pad_m=rcap_pad_eg)
            if np.any(in_rcap):
                keep_nr = ~in_rcap
                all_pts = all_pts[keep_nr]
                all_rgb = all_rgb[keep_nr]
                all_cam_idx = all_cam_idx[keep_nr]
                all_rc = all_rc[keep_nr]

    input_point_count = int(len(all_pts))
    has_open_backdrop = any(bool(getattr(v, "far_plane_is_free_space", False)) for v in views)
    z_plane, support_planes = _detect_support_planes(
        all_pts,
        explicit_support_z_m=support_plane_z_m,
        open_backdrop=has_open_backdrop,
        reach_envelopes=reach_envelopes,
    )
    unrendered_open_backdrop = bool(support_planes and support_planes[0].get("unrendered_open_backdrop", False))

    # Normalize optional registered receptacles for zone-tagged residual surfacing (es-2zy)
    norm_recs: list[dict[str, Any]] = []
    for raw_r in registered_receptacles or ():
        if not isinstance(raw_r, Mapping):
            continue
        rid = str(raw_r.get("receptacle_id") or "").strip()
        ib = raw_r.get("interior_bounds_xy_m")
        ob = raw_r.get("outer_bounds_xy_m") or ib
        if not rid or ib is None or len(ib) != 4 or ob is None or len(ob) != 4:
            continue
        rmode_raw = str(raw_r.get("mode") or "surface").strip().lower()
        rmode = "container" if rmode_raw in ("container", "concave_container") else "surface"
        fl_z = float(raw_r.get("floor_z_m", raw_r.get("support_plane_z_m", z_plane)))
        norm_recs.append(
            {
                "receptacle_id": rid,
                "mode": rmode,
                "outer_bounds_xy_m": tuple(float(v) for v in ob[:4]),
                "interior_bounds_xy_m": tuple(float(v) for v in ib[:4]),
                "outer_polygon_xy_m": raw_r.get("outer_polygon_xy_m"),
                "interior_polygon_xy_m": raw_r.get("interior_polygon_xy_m"),
                "floor_z_m": fl_z,
                "rim_z_m": float(raw_r.get("rim_z_m", fl_z)),
                "support_plane_z_m": float(raw_r.get("support_plane_z_m", z_plane)),
                "wall_thickness_m": float(raw_r.get("wall_thickness_m", 0.0)),
            }
        )

    # Step 2: Cluster extraction (`mask_free`, `mask_assisted`, or `hybrid` with zone-tagged unmasked residual recovery)
    foreground_point_count = 0
    residual_entity_count = 0
    residual_table_count = 0
    residual_receptacle_count = 0
    dedup_residual_suppressed = 0
    monocular_contacts: list[dict[str, Any]] = []

    def _masked_refs_for_dedup(exclude_reg: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        for mc in raw_clusters:
            prov_mc = mc.get("provenance", ())
            if not (
                bool(mc.get("hint_indices"))
                or any(str(pr).startswith("mask:") or str(pr) == "external_mask_2d" for pr in prov_mc)
            ):
                continue
            if exclude_reg is not None and _is_cluster_receptacle_body(mc, exclude_reg):
                continue
            pm = mc["pts_w"]
            if len(pm) < 4:
                continue
            lo = pm.min(axis=0)
            hi = pm.max(axis=0)
            span = np.maximum(hi - lo, 0.004)
            refs.append(
                {
                    "pts_w": pm,
                    "lo": lo,
                    "hi": hi,
                    "vol": float(span[0] * span[1] * span[2]),
                    "xy_area": float(span[0] * span[1]),
                    "z_p90": float(np.percentile(pm[:, 2], 90.0)),
                    "is_concave": bool(mc.get("cavity", {}).get("is_concave_container", False)),
                    "tree": None,
                }
            )
        return refs

    def _is_residual_duplicate_of_masked(
        rc_pts: np.ndarray,
        masked_refs: list[dict[str, Any]],
    ) -> bool:
        if len(rc_pts) < 4 or not masked_refs:
            return False
        r_lo = rc_pts.min(axis=0)
        r_hi = rc_pts.max(axis=0)
        r_span = np.maximum(r_hi - r_lo, 0.004)
        r_vol = float(r_span[0] * r_span[1] * r_span[2])
        r_xy = float(r_span[0] * r_span[1])
        r_ctr = np.mean(rc_pts, axis=0)
        r_z_p10 = float(np.percentile(rc_pts[:, 2], 10.0))
        r_dup = max(0.014, 1.8 * float(voxel_size_m))
        for mref in masked_refs:
            m_lo = mref["lo"]
            m_hi = mref["hi"]
            if (
                r_hi[0] + r_dup < m_lo[0] or r_lo[0] - r_dup > m_hi[0]
                or r_hi[1] + r_dup < m_lo[1] or r_lo[1] - r_dup > m_hi[1]
                or r_hi[2] + r_dup < m_lo[2] or r_lo[2] - r_dup > m_hi[2]
            ):
                continue
            # Never suppress an object stacked strictly on top of a masked surface/box
            if r_z_p10 >= mref["z_p90"] - 0.006:
                continue
            # Never suppress a genuinely smaller interior object inside a concave container
            if mref["is_concave"] and mref["xy_area"] > 1.6 * r_xy:
                continue
            inter = np.maximum(0.0, np.minimum(r_hi, m_hi) - np.maximum(r_lo, m_lo))
            inter_vol = float(inter[0] * inter[1] * inter[2])
            vol_iomin = inter_vol / max(min(r_vol, mref["vol"]), 1e-9)
            ctr_in_m = bool(
                np.all(r_ctr >= (m_lo - r_dup)) and np.all(r_ctr <= (m_hi + r_dup))
            )
            if mref["tree"] is None:
                mref["tree"] = cKDTree(
                    mref["pts_w"], balanced_tree=False, compact_nodes=False, leafsize=24
                )
            d_m, _ = mref["tree"].query(rc_pts, k=1, distance_upper_bound=r_dup)
            near_frac = float(np.mean(np.isfinite(d_m)))
            if near_frac >= 0.45 or (near_frac >= 0.25 and vol_iomin >= 0.40 and ctr_in_m):
                return True
            # Multi-view opposite-face dedup: when camera A masked a solid non-concave object and
            # camera B saw its opposite back/side face unmasked, that residual is a thin vertical
            # surface slab sitting on/inside the masked entity's padded 3D AABB (even when unpadded
            # intersection volume is ~0 on the boundary plane).
            if not mref["is_concave"] and ctr_in_m:
                in_m_box = np.all(
                    (rc_pts >= (m_lo[None, :] - 0.008)) & (rc_pts <= (m_hi[None, :] + 0.008)),
                    axis=1,
                )
                in_m_frac = float(np.mean(in_m_box))
                is_thin_wall = float(min(r_span[0], r_span[1])) <= 0.014
                if (in_m_frac >= 0.85 and is_thin_wall) or (in_m_frac >= 0.75 and vol_iomin >= 0.55):
                    return True
        return False
    anti_split_summary: dict[str, Any] = {
        "anti_split_3d": anti_split_mode_norm,
        "anti_split_merges": 0,
        "anti_split_merged_pairs": 0,
        "label_ambiguity_entities": 0,
    }
    use_masks = bool(mask_hints) and req_mode != "mask_free"
    use_hybrid = (
        (req_mode == "hybrid" and (bool(mask_hints) or bool(norm_recs)))
        or (req_mode == "auto" and bool(mask_hints))
    )
    if use_masks or use_hybrid:
        mode = "hybrid" if use_hybrid else "mask_assisted"
        if use_masks:
            raw_clusters, anti_split_summary = _extract_mask_proposals_3d(
                views_by_id,
                mask_hints,
                support_plane_z_m=z_plane,
                min_cluster_points=min(min_cluster_points, 10),
                voxel_size_m=voxel_size_m,
                anti_split_3d=anti_split_mode_norm,
                unrendered_open_backdrop=unrendered_open_backdrop,
            )
            if roi_bounds_m is not None and raw_clusters:
                (x0, x1), (y0, y1), (z0, z1) = roi_bounds_m
                filtered_mc: list[dict[str, Any]] = []
                for rc in raw_clusters:
                    p_m = rc["pts_w"]
                    ok_m = (
                        (p_m[:, 0] >= float(x0)) & (p_m[:, 0] <= float(x1))
                        & (p_m[:, 1] >= float(y0)) & (p_m[:, 1] <= float(y1))
                        & (p_m[:, 2] >= float(z0)) & (p_m[:, 2] <= float(z1))
                    )
                    if int(np.sum(ok_m)) >= min(min_cluster_points, 10):
                        rc_copy = dict(rc)
                        rc_copy["pts_w"] = p_m[ok_m]
                        rc_copy["rgb_u8"] = rc["rgb_u8"][ok_m]
                        filtered_mc.append(rc_copy)
                raw_clusters = filtered_mc
            covered_hints: set[int] = set()
            for rc in raw_clusters:
                for hi in rc.get("hint_indices", ()):
                    covered_hints.add(int(hi))
            monocular_contacts = _estimate_monocular_2d_table_contacts(
                views_by_id,
                mask_hints,
                covered_hints,
                support_plane_z_m=z_plane,
                roi_bounds_m=roi_bounds_m,
            )
            foreground_point_count = sum(int(len(rc["pts_w"])) for rc in raw_clusters)
        else:
            raw_clusters = []

        if use_hybrid and len(all_pts) >= min(min_cluster_points, 10):
            fg_mask = _filter_multi_plane_foreground(all_pts, support_planes, z_plane)
            in_any_rec_outer = np.zeros((len(all_pts),), dtype=bool)
            if norm_recs:
                pts_xy_all = all_pts[:, :2]
                for reg in norm_recs:
                    o_pad = 0.005 if reg["mode"] == "container" else 0.002
                    in_any_rec_outer |= _points_in_receptacle_xy(
                        pts_xy_all,
                        reg["outer_bounds_xy_m"],
                        reg["outer_polygon_xy_m"],
                        pad_m=o_pad,
                    )

            def _zone_b_min_elev(reg_item: Mapping[str, Any]) -> float:
                if receptacle_residual_min_height_m is not None:
                    return max(0.002, float(receptacle_residual_min_height_m))
                # Flat surface receptacles (plates/towels/pans) surface thin 4-7 mm utensils cleanly;
                # walled containers retain 8 mm floor noise immunity.
                return 0.0045 if reg_item["mode"] == "surface" else 0.008

            # Zone A: Bare tabletop foreground (`support_zone="table"`), strictly excluding registered receptacle footprints
            table_fg_mask = fg_mask & (~in_any_rec_outer)
            fg_pts = all_pts[table_fg_mask]
            fg_rgb = all_rgb[table_fg_mask]
            fg_cam = all_cam_idx[table_fg_mask]
            fg_rc = all_rc[table_fg_mask]
            if len(fg_pts) >= min_cluster_points:
                sub_rad_a = max(0.010, min(0.014, float(voxel_size_m) + 0.004))
                known_a_chunks: list[np.ndarray] = []
                fg_lo = fg_pts.min(axis=0) - sub_rad_a
                fg_hi = fg_pts.max(axis=0) + sub_rad_a
                for rc in raw_clusters:
                    p_m = rc["pts_w"]
                    if len(p_m) < 4:
                        continue
                    p_lo = p_m.min(axis=0)
                    p_hi = p_m.max(axis=0)
                    if (
                        p_hi[0] < fg_lo[0] or p_lo[0] > fg_hi[0]
                        or p_hi[1] < fg_lo[1] or p_lo[1] > fg_hi[1]
                        or p_hi[2] < fg_lo[2] or p_lo[2] > fg_hi[2]
                    ):
                        continue
                    known_a_chunks.append(p_m)
                if known_a_chunks:
                    tree_a = cKDTree(np.vstack(known_a_chunks), balanced_tree=False, compact_nodes=False, leafsize=24)
                    d_a, _ = tree_a.query(fg_pts, k=1, distance_upper_bound=sub_rad_a)
                    uncovered = ~np.isfinite(d_a)
                else:
                    uncovered = np.ones((len(fg_pts),), dtype=bool)
                if int(np.sum(uncovered)) >= min_cluster_points:
                    rem_cap = max(0, int(max_entities) - len(raw_clusters))
                    if rem_cap > 0:
                        res_c = _cluster_mask_free_3d(
                            fg_pts[uncovered],
                            fg_rgb[uncovered],
                            fg_cam[uncovered],
                            voxel_size_m=voxel_size_m,
                            min_cluster_points=min_cluster_points,
                            max_entities=rem_cap,
                            views=views,
                            sub_rc=fg_rc[uncovered],
                            view_sub_shapes=view_sub_shapes,
                            unmerge_crowded_clusters=unmerge_mode_norm,
                            receptacle_bounds_xy=receptacle_bounds_xy,
                        )
                        masked_refs_a = _masked_refs_for_dedup(exclude_reg=None)
                        for rc in res_c:
                            if _is_residual_duplicate_of_masked(rc["pts_w"], masked_refs_a):
                                dedup_residual_suppressed += 1
                                continue
                            residual_table_count += 1
                            residual_entity_count += 1
                            raw_clusters.append(
                                {
                                    "pts_w": rc["pts_w"],
                                    "rgb_u8": rc["rgb_u8"],
                                    "camera_ids": tuple(cam_id_list[int(i)] for i in rc["cam_indices"]),
                                    "entity_id_hint": None,
                                    "provenance": (
                                        tuple(f"rgbd:{cam_id_list[int(i)]}" for i in rc["cam_indices"])
                                        + tuple(rc["provenance"])
                                        + ("rgbd_residual_unmasked", "support_zone:table")
                                    ),
                                    "cavity": rc["cavity"],
                                    "support_zone": "table",
                                }
                            )
                        foreground_point_count = max(foreground_point_count, int(np.sum(table_fg_mask)))

            # Zone B: Elevated unmasked foreground resting INSIDE registered receptacles (`support_zone=region_id`),
            # peeled inward from container walls so walls are NEVER emitted while missed items on plates/towels/bins surface!
            if norm_recs:
                pts_xy_all = all_pts[:, :2]
                pts_z_all = all_pts[:, 2]
                for reg in norm_recs:
                    rem_cap = max(0, int(max_entities) - len(raw_clusters))
                    if rem_cap <= 0:
                        break
                    rid = reg["receptacle_id"]
                    ib = reg["interior_bounds_xy_m"]
                    min_int_span = min(ib[1] - ib[0], ib[3] - ib[2])
                    wall_guard = 0.004 if (reg["mode"] == "container" and min_int_span >= 0.045) else 0.0
                    in_int_xy = _points_in_receptacle_xy(
                        pts_xy_all,
                        ib,
                        reg["interior_polygon_xy_m"],
                        pad_m=-wall_guard,
                    )
                    min_int_pts = min(int(min_cluster_points), 8) if reg["mode"] == "surface" else min(int(min_cluster_points), 10)
                    elev_z_thr = float(reg["floor_z_m"]) + _zone_b_min_elev(reg)
                    int_fg_mask = in_int_xy & (pts_z_all >= elev_z_thr)
                    if int(np.sum(int_fg_mask)) < min_int_pts:
                        continue
                    r_pts = all_pts[int_fg_mask]
                    r_rgb = all_rgb[int_fg_mask]
                    r_cam = all_cam_idx[int_fg_mask]
                    r_rc = all_rc[int_fg_mask]
                    # Fine 3D KD-tree point-neighborhood subtraction against known cluster points `rc["pts_w"]`
                    # so elongated diagonal or curved known items NEVER erase adjacent items via coarse AABB bloat!
                    r_sub_rad = max(0.008, min(0.011, float(voxel_size_m) + 0.002))
                    r_lo_reg = r_pts.min(axis=0) - r_sub_rad
                    r_hi_reg = r_pts.max(axis=0) + r_sub_rad
                    known_b_chunks: list[np.ndarray] = []
                    for rc in raw_clusters:
                        # Never let the receptacle's own mask erase elevated objects sitting inside it!
                        if _is_cluster_receptacle_body(rc, reg):
                            continue
                        p_m = rc["pts_w"]
                        if len(p_m) < 4:
                            continue
                        p_lo = p_m.min(axis=0)
                        p_hi = p_m.max(axis=0)
                        if (
                            p_hi[0] < r_lo_reg[0] or p_lo[0] > r_hi_reg[0]
                            or p_hi[1] < r_lo_reg[1] or p_lo[1] > r_hi_reg[1]
                            or p_hi[2] < r_lo_reg[2] or p_lo[2] > r_hi_reg[2]
                        ):
                            continue
                        in_loc = (
                            (p_m[:, 0] >= r_lo_reg[0]) & (p_m[:, 0] <= r_hi_reg[0])
                            & (p_m[:, 1] >= r_lo_reg[1]) & (p_m[:, 1] <= r_hi_reg[1])
                            & (p_m[:, 2] >= r_lo_reg[2]) & (p_m[:, 2] <= r_hi_reg[2])
                        )
                        if np.any(in_loc):
                            known_b_chunks.append(p_m[in_loc])
                    if known_b_chunks:
                        tree_b = cKDTree(np.vstack(known_b_chunks), balanced_tree=False, compact_nodes=False, leafsize=24)
                        d_b, _ = tree_b.query(r_pts, k=1, distance_upper_bound=r_sub_rad)
                        r_uncov = ~np.isfinite(d_b)
                    else:
                        r_uncov = np.ones((len(r_pts),), dtype=bool)
                    if int(np.sum(r_uncov)) < min_int_pts:
                        continue
                    res_int = _cluster_mask_free_3d(
                        r_pts[r_uncov],
                        r_rgb[r_uncov],
                        r_cam[r_uncov],
                        voxel_size_m=voxel_size_m,
                        min_cluster_points=min_int_pts,
                        max_entities=rem_cap,
                        views=views,
                        sub_rc=r_rc[r_uncov],
                        view_sub_shapes=view_sub_shapes,
                        unmerge_crowded_clusters=unmerge_mode_norm,
                        receptacle_bounds_xy=(ib,),
                    )
                    masked_refs_b = _masked_refs_for_dedup(exclude_reg=reg)
                    for rc in res_int:
                        if float(np.percentile(rc["pts_w"][:, 2], 85.0)) < elev_z_thr:
                            continue
                        if _is_residual_duplicate_of_masked(rc["pts_w"], masked_refs_b):
                            dedup_residual_suppressed += 1
                            continue
                        residual_receptacle_count += 1
                        residual_entity_count += 1
                        raw_clusters.append(
                            {
                                "pts_w": rc["pts_w"],
                                "rgb_u8": rc["rgb_u8"],
                                "camera_ids": tuple(cam_id_list[int(i)] for i in rc["cam_indices"]),
                                "entity_id_hint": None,
                                "provenance": (
                                    tuple(f"rgbd:{cam_id_list[int(i)]}" for i in rc["cam_indices"])
                                    + tuple(rc["provenance"])
                                    + ("rgbd_residual_unmasked", f"support_zone:{rid}")
                                ),
                                "cavity": rc["cavity"],
                                "support_zone": rid,
                                "support_zone_floor_z_m": float(reg["floor_z_m"]),
                            }
                        )
                    foreground_point_count = max(foreground_point_count, int(np.sum(int_fg_mask)))
    else:
        mode = "mask_free"
        fg_mask = _filter_multi_plane_foreground(all_pts, support_planes, z_plane)
        foreground_point_count = int(np.sum(fg_mask))
        raw_c = _cluster_mask_free_3d(
            all_pts[fg_mask],
            all_rgb[fg_mask],
            all_cam_idx[fg_mask],
            voxel_size_m=voxel_size_m,
            min_cluster_points=min_cluster_points,
            max_entities=max_entities,
            views=views,
            sub_rc=all_rc[fg_mask],
            view_sub_shapes=view_sub_shapes,
            unmerge_crowded_clusters=unmerge_mode_norm,
            receptacle_bounds_xy=receptacle_bounds_xy,
        )
        raw_clusters = [
            {
                "pts_w": rc["pts_w"],
                "rgb_u8": rc["rgb_u8"],
                "camera_ids": tuple(cam_id_list[int(i)] for i in rc["cam_indices"]),
                "entity_id_hint": rc["entity_id_hint"],
                "provenance": tuple(f"rgbd:{cam_id_list[int(i)]}" for i in rc["cam_indices"]) + tuple(rc["provenance"]),
                "cavity": rc["cavity"],
            }
            for rc in raw_c
        ]

    # Step 3: Fit OrientedBox3D, HeightDistribution3D, Lab signature per candidate
    inv_v_cnt = 1.0 / max(float(voxel_size_m), 1e-3)
    vox_off = 1 << 20
    candidates: list[dict[str, Any]] = []
    for rc in raw_clusters:
        pts_w = rc["pts_w"]
        rgb_u8 = rc["rgb_u8"]
        if len(pts_w) < 6:
            continue
        obb = fit_oriented_box_3d(pts_w, min_extent_m=max(0.006, voxel_size_m * 0.75))
        zs = pts_w[:, 2]
        q0, q10, q50, q90, q100 = _fast_quantiles_1d(zs, (0.0, 0.10, 0.50, 0.90, 1.0))
        local_plane_id, local_plane_z = _resolve_local_support_plane(
            (obb.center_xyz_m[0], obb.center_xyz_m[1]),
            q10,
            support_planes,
            z_plane,
        )
        if rc.get("support_zone_floor_z_m") is not None:
            local_plane_z = float(rc["support_zone_floor_z_m"])
        eff_support_zone = str(rc.get("support_zone") or "").strip()
        if not eff_support_zone:
            eff_support_zone = "table"
            if norm_recs:
                c_xy_arr = np.array([[float(obb.center_xyz_m[0]), float(obb.center_xyz_m[1])]], dtype=np.float64)
                for reg in norm_recs:
                    if _is_cluster_receptacle_body(rc, reg):
                        continue
                    if (
                        bool(_points_in_receptacle_xy(c_xy_arr, reg["interior_bounds_xy_m"], reg["interior_polygon_xy_m"])[0])
                        and q90 >= float(reg["floor_z_m"]) + (
                            max(0.002, float(receptacle_residual_min_height_m))
                            if receptacle_residual_min_height_m is not None
                            else (0.0045 if reg["mode"] == "surface" else 0.008)
                        )
                    ):
                        eff_support_zone = reg["receptacle_id"]
                        break
        height = HeightDistribution3D(
            z_min_m=q0,
            z_p10_m=q10,
            z_p50_m=q50,
            z_p90_m=q90,
            z_max_m=q100,
            support_plane_z_m=local_plane_z,
            clearance_above_support_m=q10 - local_plane_z,
        )
        mean_lab, lab_hist = _fast_lab_signature(rgb_u8)
        ijk = np.floor(pts_w * inv_v_cnt).astype(np.int64)
        packed = ((ijk[:, 0] + vox_off) << 42) | ((ijk[:, 1] + vox_off) << 21) | (ijk[:, 2] + vox_off)
        vox_cnt = int(len(np.unique(packed)))
        candidates.append(
            {
                "pts_w": pts_w,
                "obb": obb,
                "height": height,
                "local_plane_id": local_plane_id,
                "local_plane_z_m": local_plane_z,
                "mean_lab": mean_lab,
                "lab_hist": lab_hist,
                "voxel_count": vox_cnt,
                "camera_ids": rc["camera_ids"],
                "entity_id_hint": rc["entity_id_hint"],
                "provenance": rc["provenance"],
                "cavity": rc["cavity"],
                "support_zone": eff_support_zone,
                "anti_split_metrics": rc.get("anti_split_metrics"),
            }
        )

    # Step 4: Associate candidates to previous ObjectState3D identities for stable cross-frame IDs
    assigned_eids: list[str | None] = [None] * len(candidates)
    used_prev_ids: set[str] = set()
    used_all_ids: set[str] = set()

    # 4a. Honor explicit entity_id_hint first
    for idx, cand in enumerate(candidates):
        hint_eid = cand["entity_id_hint"]
        if hint_eid is not None and str(hint_eid).strip():
            base_eid = str(hint_eid).strip()
            eid = base_eid
            if eid in used_all_ids:
                suffix = idx
                while f"{base_eid}_{suffix}" in used_all_ids:
                    suffix += 1
                eid = f"{base_eid}_{suffix}"
            assigned_eids[idx] = eid
            used_all_ids.add(eid)
            if prev_states and eid in prev_states:
                used_prev_ids.add(eid)

    # 4a.5. Honor verified relocated/in-FOV lifecycle anchors (`relocated_verified` / `in_fov_verified`)
    # ONLY when an actual measured 3D point of a visible candidate cluster lies within 3.5 cm of the
    # verified anchor (never fabricates occluded/absent entities, and lets relocated entities jump >30 cm
    # while immediately participating in `contained_in` / `supported_by` edges!).
    if verified_entity_anchors:
        anchor_pairs: list[tuple[float, int, str]] = []
        for raw_eid, raw_xyz in verified_entity_anchors.items():
            eid = str(raw_eid).strip()
            if not eid or eid in used_all_ids:
                continue
            a_xyz = np.asarray(raw_xyz, dtype=np.float64).reshape(3)
            if not np.isfinite(a_xyz).all():
                continue
            for idx, cand in enumerate(candidates):
                if assigned_eids[idx] is not None:
                    continue
                pts_c = cand["pts_w"]
                if len(pts_c) == 0:
                    continue
                d_min_pt = float(np.min(np.linalg.norm(pts_c - a_xyz[None, :], axis=1)))
                if d_min_pt > 0.035:
                    continue
                obb_c = cand["obb"]
                d_ctr = float(np.linalg.norm(obb_c.center_array() - a_xyz))
                # Favor compact candidate tightly centered on the anchor over any larger enclosing container
                score = d_min_pt + 0.65 * d_ctr + 0.08 * math.sqrt(obb_c.xy_area_m2())
                anchor_pairs.append((score, idx, eid))
        anchor_pairs.sort(key=lambda item: item[0])
        for _score, idx, eid in anchor_pairs:
            if assigned_eids[idx] is not None or eid in used_all_ids:
                continue
            assigned_eids[idx] = eid
            used_all_ids.add(eid)
            if prev_states and eid in prev_states:
                used_prev_ids.add(eid)

    # 4b. Vectorized greedy cost matching for remaining candidates against unmatched previous states
    if prev_states:
        unmatched_c_idx = [idx for idx in range(len(candidates)) if assigned_eids[idx] is None]
        unmatched_p_items = [
            (peid, pstate)
            for peid, pstate in prev_states.items()
            if peid not in used_prev_ids and peid not in used_all_ids
        ]
        if unmatched_c_idx and unmatched_p_items:
            c_pos_mat = np.array([candidates[i]["obb"].center_xyz_m for i in unmatched_c_idx], dtype=np.float64)
            p_pos_mat = np.array([ps.obb.center_xyz_m for _, ps in unmatched_p_items], dtype=np.float64)
            dist_mat = np.linalg.norm(c_pos_mat[:, None, :] - p_pos_mat[None, :, :], axis=2)
            near_c, near_p = np.nonzero(dist_mat <= 0.30)
            if len(near_c):
                c_ext_s = np.sort(np.array([candidates[i]["obb"].extents_xyz_m for i in unmatched_c_idx], dtype=np.float64), axis=1)
                p_ext_s = np.sort(np.array([ps.obb.extents_xyz_m for _, ps in unmatched_p_items], dtype=np.float64), axis=1)
                p_ext_norm = np.maximum(0.04, np.linalg.norm(p_ext_s, axis=1))
                c_lab = np.array([candidates[i]["mean_lab"] for i in unmatched_c_idx], dtype=np.float64)
                p_lab = np.array([ps.mean_lab for _, ps in unmatched_p_items], dtype=np.float64)
                c_hist = np.array([candidates[i]["lab_hist"] for i in unmatched_c_idx], dtype=np.float64)
                p_hist = np.array([ps.lab_hist for _, ps in unmatched_p_items], dtype=np.float64)

                dists_v = dist_mat[near_c, near_p]
                ext_err_v = np.linalg.norm(c_ext_s[near_c] - p_ext_s[near_p], axis=1) / p_ext_norm[near_p]
                cos_v = np.clip(np.sum(c_hist[near_c] * p_hist[near_p], axis=1), 0.0, 1.0)
                dl = c_lab[near_c] - p_lab[near_p]
                d_lab = np.sqrt(0.35 * dl[:, 0] ** 2 + dl[:, 1] ** 2 + dl[:, 2] ** 2)
                mean_sim_v = np.clip(1.0 - d_lab / 72.0, 0.0, 1.0)
                lsim_v = 0.55 * cos_v + 0.45 * mean_sim_v

                valid_pair = ~(
                    ((dists_v > 0.05) & ((lsim_v < 0.50) | (ext_err_v > 0.75)))
                    | ((lsim_v < 0.35) & (ext_err_v > 0.60))
                )
                if np.any(valid_pair):
                    costs_v = dists_v[valid_pair] + 0.12 * ext_err_v[valid_pair] + 0.10 * (1.0 - lsim_v[valid_pair])
                    vc = near_c[valid_pair]
                    vp = near_p[valid_pair]
                    order_p = np.argsort(costs_v)
                    for k in order_p:
                        idx = unmatched_c_idx[int(vc[k])]
                        peid = unmatched_p_items[int(vp[k])][0]
                        if assigned_eids[idx] is not None or peid in used_prev_ids:
                            continue
                        assigned_eids[idx] = peid
                        used_prev_ids.add(peid)
                        used_all_ids.add(peid)

    # 4c. Deterministic monotonic ID allocation for newly appeared entities
    # Hybrid unmasked residual clusters receive stable `res_XXXX` IDs (for zero-miss discovery);
    # pure mask-free clusters retain `obj_N` IDs for full v4.0 compatibility.
    next_seq = max(0, int(min_next_entity_seq))
    if prev_states:
        for peid in prev_states.keys():
            for pfx in ("obj_", "res_"):
                if peid.startswith(pfx):
                    tail = peid[len(pfx):]
                    if tail.isdigit():
                        next_seq = max(next_seq, int(tail) + 1)
    for eid in used_all_ids:
        for pfx in ("obj_", "res_"):
            if eid.startswith(pfx):
                tail = eid[len(pfx):]
                if tail.isdigit():
                    next_seq = max(next_seq, int(tail) + 1)
    for idx in range(len(candidates)):
        if assigned_eids[idx] is None:
            is_hybrid_res = "rgbd_residual_unmasked" in candidates[idx]["provenance"]
            while f"obj_{next_seq}" in used_all_ids or f"res_{next_seq:04d}" in used_all_ids:
                next_seq += 1
            eid = f"res_{next_seq:04d}" if is_hybrid_res else f"obj_{next_seq}"
            next_seq += 1
            assigned_eids[idx] = eid
            used_all_ids.add(eid)

    # Step 5: Build visible entity states + volumetric relation graph (support, containment, adjacent_contact)
    visible_pts_by_id: dict[str, np.ndarray] = {}
    visible_meta_by_id: dict[str, dict[str, Any]] = {}
    for idx, cand in enumerate(candidates):
        eid = assigned_eids[idx]
        assert eid is not None
        visible_pts_by_id[eid] = cand["pts_w"]
        visible_meta_by_id[eid] = cand

    supported_by_map: dict[str, list[str]] = {eid: [] for eid in visible_meta_by_id}
    contained_in_map: dict[str, list[str]] = {eid: [] for eid in visible_meta_by_id}
    relation_edges: list[VolumetricRelationEdge] = []

    eids_list = list(visible_meta_by_id.keys())
    # Precompute compact XY bounding circles to prune >90% of O(N^2) pair checks in dense clutter
    xy_bounds: dict[str, tuple[float, float, float]] = {}
    for eid in eids_list:
        obb_e: OrientedBox3D = visible_meta_by_id[eid]["obb"]
        r_xy = 0.5 * math.hypot(obb_e.extents_xyz_m[0], obb_e.extents_xyz_m[1])
        xy_bounds[eid] = (obb_e.center_xyz_m[0], obb_e.center_xyz_m[1], r_xy)

    # 5a. Containment (`contained_in`) & Object-on-Object Support (`supported_by`)
    seated_obb_overrides: dict[str, OrientedBox3D] = {}
    for i, a_id in enumerate(eids_list):
        a_cand = visible_meta_by_id[a_id]
        a_obb: OrientedBox3D = a_cand["obb"]
        a_h: HeightDistribution3D = a_cand["height"]
        a_pts = visible_pts_by_id[a_id]
        ax, ay, ar_xy = xy_bounds[a_id]
        for j, b_id in enumerate(eids_list):
            if i == j:
                continue
            bx, by, br_xy = xy_bounds[b_id]
            if math.hypot(ax - bx, ay - by) > (ar_xy + br_xy + 0.015):
                continue
            b_cand = visible_meta_by_id[b_id]
            b_obb: OrientedBox3D = b_cand["obb"]
            b_h: HeightDistribution3D = b_cand["height"]
            b_cav = b_cand["cavity"]

            ov = _xy_overlap_ratio(a_pts, b_obb)
            if ov < 0.25:
                continue

            # Check concave / enclosing container relation: A contained inside larger B
            b_is_larger_xy = b_obb.xy_area_m2() > 1.15 * a_obb.xy_area_m2()
            a_center_in_b = b_obb.contains_xy(a_obb.center_xyz_m[:2], margin_m=0.008)
            b_rim_z = float(b_cav.get("rim_z_m", b_h.z_max_m))
            b_floor_z = float(b_cav.get("interior_floor_z_m", b_h.z_min_m))
            if (
                b_is_larger_xy
                and a_center_in_b
                and ov >= 0.50
                and (b_cav.get("is_concave_container", False) or a_h.z_p10_m <= b_h.z_max_m - 0.012)
                and a_h.z_p10_m >= b_floor_z - 0.022
                and a_h.z_p50_m <= b_rim_z + 0.030
            ):
                contained_in_map[a_id].append(b_id)
                vgap_c = float(a_h.z_min_m - b_floor_z)
                relation_edges.append(
                    VolumetricRelationEdge(
                        subject_id=a_id,
                        object_id=b_id,
                        relation="contained_in",
                        confidence=min(1.0, 0.5 + 0.5 * ov),
                        overlap_xy_ratio=ov,
                        vertical_gap_m=vgap_c,
                        observability="verified",
                    )
                )
                directly_seated = abs(vgap_c) <= support_gap_tol_m + 0.012
                gap_carved = (
                    not directly_seated
                    and vgap_c > 0.0
                    and _is_underside_gap_observed_free(
                        a_obb.center_xyz_m[0], a_obb.center_xyz_m[1], b_floor_z, a_h.z_min_m, views
                    )
                )
                if directly_seated or (vgap_c >= -0.020 and not gap_carved):
                    supported_by_map[a_id].append(b_id)
                    if not directly_seated and a_h.z_min_m > b_floor_z:
                        full_dz = max(a_obb.extents_xyz_m[2], a_h.z_max_m - b_floor_z)
                        full_cz = b_floor_z + 0.5 * full_dz
                        seated_obb_overrides[a_id] = OrientedBox3D(
                            center_xyz_m=(a_obb.center_xyz_m[0], a_obb.center_xyz_m[1], full_cz),
                            extents_xyz_m=(a_obb.extents_xyz_m[0], a_obb.extents_xyz_m[1], full_dz),
                            rotation_3x3=a_obb.rotation_3x3,
                            principal_axis_xyz=a_obb.principal_axis_xyz,
                            up_alignment_cos=a_obb.up_alignment_cos,
                        )
                    relation_edges.append(
                        VolumetricRelationEdge(
                            subject_id=a_id,
                            object_id=b_id,
                            relation="supported_by",
                            confidence=min(1.0, 0.5 + 0.5 * ov),
                            overlap_xy_ratio=ov,
                            vertical_gap_m=vgap_c,
                            observability="verified" if directly_seated else "partial",
                        )
                    )
                continue

            # Check stacked support: A resting on top of B (allow self-occluded bottom under overhead views
            # as long as no calibrated camera ray carves an observed-free air gap between B's top and A's bottom!)
            vgap_top = float(a_h.z_min_m - b_h.z_max_m)
            if (
                a_h.z_max_m > b_h.z_max_m + 0.012
                and vgap_top >= -0.022
                and (
                    vgap_top <= support_gap_tol_m
                    or (
                        vgap_top <= 0.12
                        and not _is_underside_gap_observed_free(
                            a_obb.center_xyz_m[0], a_obb.center_xyz_m[1], b_h.z_max_m, a_h.z_min_m, views
                        )
                    )
                )
            ):
                supported_by_map[a_id].append(b_id)
                obs_flag = "verified" if vgap_top <= support_gap_tol_m else "partial"
                relation_edges.append(
                    VolumetricRelationEdge(
                        subject_id=a_id,
                        object_id=b_id,
                        relation="supported_by",
                        confidence=min(1.0, 0.45 + 0.55 * ov),
                        overlap_xy_ratio=ov,
                        vertical_gap_m=vgap_top,
                        observability=obs_flag,
                    )
                )

    for ov_eid, ov_obb in seated_obb_overrides.items():
        visible_meta_by_id[ov_eid]["obb"] = ov_obb

    # 5b. Grounded static-plane support (`plane:0`, `plane:1`, ...):
    # Under steep/overhead views, a solid grounded object self-occludes its own base at its local support plane;
    # classify as grounded on its local plane unless a calibrated ray positively carves an air gap underneath!
    for a_id in eids_list:
        if supported_by_map[a_id]:
            continue
        a_meta = visible_meta_by_id[a_id]
        a_h = a_meta["height"]
        a_obb = a_meta["obb"]
        local_z = float(a_meta.get("local_plane_z_m", z_plane))
        local_pid = str(a_meta.get("local_plane_id", "plane:0"))
        vgap_plane = float(a_h.z_min_m - local_z)
        if vgap_plane < -0.015:
            continue
        airborne_carved = (
            vgap_plane >= 0.024
            and _is_underside_gap_observed_free(
                a_obb.center_xyz_m[0],
                a_obb.center_xyz_m[1],
                local_z,
                a_h.z_min_m,
                views,
                min_gap_m=0.024,
            )
        )
        directly_grounded = (vgap_plane <= (support_gap_tol_m + 0.008)) and (not airborne_carved)
        if directly_grounded or (not airborne_carved and vgap_plane <= 0.16):
            supported_by_map[a_id].append(local_pid)
            # Extend self-occluded grounded OBB down to its supporting plane so center/extents reflect the solid body
            if not directly_grounded:
                z_top = a_h.z_max_m
                full_dz = max(a_obb.extents_xyz_m[2], z_top - local_z)
                full_cz = local_z + 0.5 * full_dz
                visible_meta_by_id[a_id]["obb"] = OrientedBox3D(
                    center_xyz_m=(a_obb.center_xyz_m[0], a_obb.center_xyz_m[1], full_cz),
                    extents_xyz_m=(a_obb.extents_xyz_m[0], a_obb.extents_xyz_m[1], full_dz),
                    rotation_3x3=a_obb.rotation_3x3,
                    principal_axis_xyz=a_obb.principal_axis_xyz,
                    up_alignment_cos=a_obb.up_alignment_cos,
                )
            relation_edges.append(
                VolumetricRelationEdge(
                    subject_id=a_id,
                    object_id=local_pid,
                    relation="supported_by",
                    confidence=0.95 if directly_grounded else 0.80,
                    overlap_xy_ratio=1.0,
                    vertical_gap_m=vgap_plane,
                    observability="verified" if directly_grounded else "partial",
                )
            )

    # 5c. Adjacent / touching contact edges (`adjacent_contact`)
    for i in range(len(eids_list)):
        a_id = eids_list[i]
        a_h = visible_meta_by_id[a_id]["height"]
        a_obb = visible_meta_by_id[a_id]["obb"]
        for j in range(i + 1, len(eids_list)):
            b_id = eids_list[j]
            if (
                b_id in supported_by_map[a_id]
                or a_id in supported_by_map[b_id]
                or b_id in contained_in_map[a_id]
                or a_id in contained_in_map[b_id]
            ):
                continue
            b_h = visible_meta_by_id[b_id]["height"]
            b_obb = visible_meta_by_id[b_id]["obb"]
            # Fast bounding-sphere pre-filter
            r_sum = 0.5 * (
                float(np.linalg.norm(a_obb.extents_array())) + float(np.linalg.norm(b_obb.extents_array()))
            ) + adjacent_contact_tol_m
            if float(np.linalg.norm(a_obb.center_array() - b_obb.center_array())) > r_sum:
                continue
            z_overlap = min(a_h.z_max_m, b_h.z_max_m) - max(a_h.z_min_m, b_h.z_min_m)
            if z_overlap < -adjacent_contact_tol_m:
                continue
            d_surf = _min_surface_distance_m(visible_pts_by_id[a_id], visible_pts_by_id[b_id])
            if d_surf <= adjacent_contact_tol_m:
                conf = float(np.clip(1.0 - d_surf / max(adjacent_contact_tol_m * 1.5, 1e-4), 0.35, 1.0))
                relation_edges.append(
                    VolumetricRelationEdge(
                        subject_id=a_id,
                        object_id=b_id,
                        relation="adjacent_contact",
                        confidence=conf,
                        overlap_xy_ratio=0.0,
                        vertical_gap_m=d_surf,
                        observability="verified",
                    )
                )

    states_3d: dict[str, ObjectState3D] = {}
    for eid in eids_list:
        cand = visible_meta_by_id[eid]
        n_cams = len(cand["camera_ids"])
        vis_state = "verified" if n_cams >= 1 else "partial"
        meta = dict(cand["cavity"])
        meta["point_count"] = int(len(cand["pts_w"]))
        meta["backface_observed"] = bool(n_cams >= 2)
        prev_st = prev_states.get(eid) if prev_states else None
        is_anon_eid = _is_anonymous_entity_id(eid)
        is_res = bool(
            is_anon_eid
            and (
                "rgbd_residual_unmasked" in cand["provenance"]
                or cand["entity_id_hint"] is None
            )
        )
        promoted_from = prev_st.promoted_from_residual_id if prev_st is not None else None
        proj_boxes = _project_obb_bboxes_by_cam(
            cand["obb"],
            cand["pts_w"],
            views,
            cand["camera_ids"],
        )
        obs_cam_pos = [
            views_by_id[cid].world_from_camera_4x4[:3, 3]
            for cid in cand["camera_ids"]
            if cid in views_by_id
        ]
        shaft_info = estimate_standing_shaft_3d(
            cand["pts_w"],
            support_plane_z_m=float(cand.get("local_plane_z_m", z_plane)),
            camera_positions_w=obs_cam_pos,
            is_concave_container=bool(cand["cavity"].get("is_concave_container", False)),
            obb=cand["obb"],
            height=cand["height"],
        )
        meta["is_tall_standing"] = bool(shaft_info["is_tall_standing"])
        cand_zone = str(cand.get("support_zone") or "table")
        meta["support_zone"] = cand_zone
        if cand.get("anti_split_metrics"):
            meta.update(cand["anti_split_metrics"])
        states_3d[eid] = ObjectState3D(
            entity_id=eid,
            obb=cand["obb"],
            height=cand["height"],
            surface_ref=None,
            voxel_count=int(cand["voxel_count"]),
            mean_lab=cand["mean_lab"],
            lab_hist=cand["lab_hist"],
            supported_by=tuple(sorted(set(supported_by_map[eid]))),
            contained_in=tuple(sorted(set(contained_in_map[eid]))),
            visibility=vis_state,
            observing_camera_ids=cand["camera_ids"],
            last_verified_cursor=cursor,
            provenance_sources=cand["provenance"],
            metrics=meta,
            projected_bboxes_by_cam=proj_boxes,
            is_residual=is_res,
            promoted_from_residual_id=promoted_from,
            base_contact_xy_m=shaft_info["base_contact_xy_m"],
            standing_axis_xyz=shaft_info["standing_axis_xyz"],
            parallax_corrected=bool(shaft_info["parallax_corrected"]),
            support_zone=cand_zone,
        )

    # Step 6: Mandatory ray-visibility & occlusion honesty for unmatched prior entities!
    # An entity absent from current clustering is preserved as `occluded` / `out_of_fov` / `unknown`
    # whenever depth rays are blocked/masked/out-of-FOV; ONLY positively observed-free rays retire it —
    # EXCEPT when an unmatched anonymous prior cluster (`obj_N` / `res_XXXX`) shares the same physical
    # 3D volume as a currently visible explicit-mask / named entity (pure-physics 3D deduplication,
    # retiring the shadow duplicate and recording `promoted_from_residual_id`).
    dedup_retired_ids: list[str] = []
    if prev_states:
        def _obb_world_aabb(obb_obj: OrientedBox3D) -> tuple[np.ndarray, np.ndarray, float, float]:
            c = obb_obj.center_array()
            h_loc = 0.5 * obb_obj.extents_array()
            h_w = np.abs(obb_obj.rotation_matrix()) @ h_loc
            h_w = np.maximum(h_w, 0.002)
            lo = c - h_w
            hi = c + h_w
            span = hi - lo
            return lo, hi, float(span[0] * span[1] * span[2]), float(span[0] * span[1])

        explicit_visible_cache: list[tuple[str, ObjectState3D, np.ndarray, np.ndarray, float, float, bool]] = []
        for veid, vst in states_3d.items():
            if vst.visibility not in ("verified", "partial"):
                continue
            has_mask_prov = any(
                str(pr).startswith("mask:") or str(pr) == "external_mask_2d"
                for pr in vst.provenance_sources
            )
            if _is_anonymous_entity_id(veid) and not has_mask_prov:
                continue
            v_lo, v_hi, v_vol, v_xy = _obb_world_aabb(vst.obb)
            v_is_cav = bool(visible_meta_by_id.get(veid, {}).get("cavity", {}).get("is_concave_container", False))
            explicit_visible_cache.append((veid, vst, v_lo, v_hi, v_vol, v_xy, v_is_cav))

        for peid, pstate in prev_states.items():
            if peid in states_3d:
                continue
            if pstate.visibility == "held":
                states_3d[peid] = pstate
                continue
            # Pure-physics 3D deduplication: retire anonymous prior cluster shadowed by an explicit masked entity
            if _is_anonymous_entity_id(peid) and explicit_visible_cache:
                p_lo, p_hi, p_vol, p_xy = _obb_world_aabb(pstate.obb)
                p_c = pstate.obb.center_array()
                p_ext = pstate.obb.extents_array()
                p_R = pstate.obb.rotation_matrix()
                p_half_pad = 0.5 * p_ext + max(0.012, 1.5 * float(voxel_size_m))
                best_shadow_eid: str | None = None
                best_shadow_score = 0.0
                for veid, vst, v_lo, v_hi, v_vol, v_xy, v_is_cav in explicit_visible_cache:
                    # Never suppress a smaller item genuinely inside a concave container
                    if v_is_cav and v_xy > 1.8 * p_xy:
                        continue
                    inter = np.maximum(0.0, np.minimum(p_hi, v_hi) - np.maximum(p_lo, v_lo))
                    inter_xy = float(inter[0] * inter[1])
                    inter_z = float(inter[2])
                    inter_vol = inter_xy * inter_z
                    if inter_vol <= 0.0:
                        continue
                    vol_iomin = inter_vol / max(min(p_vol, v_vol), 1e-9)
                    vol_iou = inter_vol / max(p_vol + v_vol - inter_vol, 1e-9)
                    xy_iomin = inter_xy / max(min(p_xy, v_xy), 1e-9)
                    z_iomin = inter_z / max(min(float(p_hi[2] - p_lo[2]), float(v_hi[2] - v_lo[2])), 1e-6)
                    area_ratio = p_xy / max(v_xy, 1e-9)
                    c_dist = float(np.linalg.norm(p_c - vst.obb.center_array()))
                    min_max_ext = min(float(np.max(p_ext)), float(np.max(vst.obb.extents_array())))
                    pts_in_frac = 0.0
                    v_pts = visible_pts_by_id.get(veid)
                    if v_pts is not None and len(v_pts) > 0 and (0.15 <= area_ratio <= 6.5):
                        sdfs_p = _box_sdf_points(v_pts, p_c, p_R, p_half_pad)
                        pts_in_frac = float(np.mean(sdfs_p <= 1e-6))
                    is_shadow = (
                        vol_iou >= 0.22
                        or (vol_iomin >= 0.45 and (0.15 <= area_ratio <= 6.5))
                        or (xy_iomin >= 0.50 and z_iomin >= 0.45 and c_dist <= max(0.025, 0.55 * min_max_ext))
                        or (pts_in_frac >= 0.40 and (0.15 <= area_ratio <= 6.5))
                    )
                    if is_shadow:
                        sc = max(vol_iou, vol_iomin, pts_in_frac)
                        if sc > best_shadow_score:
                            best_shadow_score = sc
                            best_shadow_eid = veid
                if best_shadow_eid is not None:
                    dedup_retired_ids.append(peid)
                    cur_v = states_3d[best_shadow_eid]
                    if cur_v.promoted_from_residual_id is None:
                        states_3d[best_shadow_eid] = replace(cur_v, promoted_from_residual_id=peid)
                    continue
            ray_status, ray_info = _evaluate_obb_ray_visibility(pstate.obb, views)
            if ray_status == "observed_free":
                # Positively verified gone -> omit from active entity_states_3d so SceneStateDiff emits `disappeared_observed_free`
                continue
            vis_mapped = (
                "occluded"
                if ray_status in ("occluded", "masked")
                else ("out_of_fov" if ray_status == "out_of_fov" else "unknown")
            )
            states_3d[peid] = ObjectState3D(
                entity_id=pstate.entity_id,
                obb=pstate.obb,
                height=pstate.height,
                surface_ref=pstate.surface_ref,
                voxel_count=pstate.voxel_count,
                mean_lab=pstate.mean_lab,
                lab_hist=pstate.lab_hist,
                supported_by=pstate.supported_by,
                contained_in=pstate.contained_in,
                visibility=vis_mapped,
                observing_camera_ids=(),
                last_verified_cursor=pstate.last_verified_cursor,
                provenance_sources=pstate.provenance_sources,
                metrics={**dict(pstate.metrics), "ray_visibility_status": ray_status, **ray_info},
                projected_bboxes_by_cam=MappingProxyType({}),
                is_residual=pstate.is_residual,
                promoted_from_residual_id=pstate.promoted_from_residual_id,
                base_contact_xy_m=pstate.base_contact_xy_m,
                standing_axis_xyz=pstate.standing_axis_xyz,
                parallax_corrected=pstate.parallax_corrected,
                support_zone=pstate.support_zone,
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pile_unmerged_count = sum(1 for st in states_3d.values() if "rgbd_pile_unmerged" in st.provenance_sources)
    serialized_planes = serialize_support_planes(support_planes)
    return VolumetricEntityGraphResult(
        entity_states_3d=MappingProxyType(states_3d),
        relation_edges=tuple(relation_edges),
        support_plane_z_m=z_plane,
        mode=mode,
        latency_ms=elapsed_ms,
        support_planes=serialized_planes,
        metrics={
            "camera_count": len(views),
            "resolutions": resolutions,
            "effective_strides": effective_strides,
            "input_point_count": input_point_count,
            "foreground_point_count": foreground_point_count,
            "candidate_cluster_count": len(candidates),
            "entity_count": len(states_3d),
            "edge_count": len(relation_edges),
            "mask_hint_count": len(mask_hints),
            "residual_unmasked_entity_count": int(residual_entity_count),
            "residual_table_entity_count": int(residual_table_count),
            "residual_receptacle_entity_count": int(residual_receptacle_count),
            "dedup_residual_suppressed_count": int(dedup_residual_suppressed),
            "dedup_retired_ids": tuple(dedup_retired_ids),
            "pile_unmerged_entity_count": int(pile_unmerged_count),
            "unmerge_crowded_clusters": unmerge_mode_norm,
            "anti_split_3d": anti_split_mode_norm,
            "anti_split_merges": int(anti_split_summary.get("anti_split_merges", 0)),
            "anti_split_merged_pairs": int(anti_split_summary.get("anti_split_merged_pairs", 0)),
            "label_ambiguity_entities": int(anti_split_summary.get("label_ambiguity_entities", 0)),
            "monocular_2d_table_contact_count": len(monocular_contacts),
            "monocular_2d_table_contacts": monocular_contacts,
            "roi_clipped": roi_bounds_m is not None,
            "support_planes_z_m": [round(float(pl["z_m"]), 5) for pl in support_planes],
            "support_planes": list(serialized_planes),
            "open_backdrop_support_fallback": bool(unrendered_open_backdrop),
            "next_entity_seq": int(next_seq),
        },
    )

