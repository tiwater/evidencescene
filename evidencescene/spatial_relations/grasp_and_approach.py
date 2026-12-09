"""Approach corridor clearance and top-down grasp geometry verification mixin."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.geometry import (
    _normalize_obb_spec,
    estimate_local_support_plane_z,
    estimate_support_plane_z,
    reconstruct_entity_geometry_from_rgbd,
)
from evidencescene.spatial_relations.types import (
    ApproachClearanceVerdict,
    EntityGeometry3D,
    GraspGeometryVerdict,
    ReobservationHint,
    _PublishedRevisionRecord,
    _shaft_xy_at_z,
)
from evidencescene.spatial_state import SceneCursor
from evidencescene.volumetric.clearance_primitives import (
    _classify_unobserved_probes_cause,
    mask_points_in_world_capsules,
    normalize_world_capsules,
    robot_capsule_pad_m,
    summarize_camera_repositioning,
)


class GraspApproachMixin:
    """Mixin for cylindrical approach-corridor clearance and single-entity grasp geometry checks."""

    def _resolve_effective_robot_capsules(
        self,
        robot_link_capsules_world: Sequence[Any] | None,
    ) -> tuple[Any, ...]:
        """Resolve explicit query robot link capsules or fall back to runtime's last ingested capsules."""
        if robot_link_capsules_world is not None:
            return normalize_world_capsules(robot_link_capsules_world)
        rt = getattr(self, "_runtime", None)
        stored = getattr(rt, "_last_robot_link_capsules_world", None) if rt is not None else None
        return normalize_world_capsules(stored) if stored else ()

    def assess_approach_clearance(
        self,
        start_xyz_m: tuple[float, float, float],
        target_xyz_m: tuple[float, float, float],
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        corridor_radius_m: float = 0.025,
        step_m: float = 0.020,
        safety_margin_m: float = 0.030,
        held_entity_ids: Sequence[str] = (),
        exclude_entity_ids: Sequence[str] = (),
        held_obb: Any | None = None,
        held_exclusion_radius_m: float | None = None,
        auto_exclude_held_lifecycle: bool = True,
        use_merged_region_memory: bool = True,
        robot_link_capsules_world: Sequence[Any] | None = None,
        exclude_below_z_m: float | None = None,
        unsynced_robots: Sequence[str] = (),
        robot_sync_status: Mapping[str, Any] | None = None,
        robot_id: str | None = None,
        effector_id: str | None = None,
    ) -> ApproachClearanceVerdict:
        """Check 3D free-space clearance along a straight approach corridor via ``SpatialSnapshot``.

        Excludes depth points belonging to held/carried objects (from ``held_entity_ids``,
        ``exclude_entity_ids``, active ``held_by_effector`` lifecycles, ``held_obb`` at ``start_xyz_m``,
        or ``held_exclusion_radius_m``) from being misclassified as external stationary obstacles,
        while still sweeping the effective corridor/held volume against all external scene obstacles
        and preserving fail-closed ``"unknown"`` on unobserved space outside the initial held volume.

        Returns:
        - ``"clear"`` if every cross-section up to ``target_xyz_m - safety_margin_m`` is certified
          ``observed_free`` by at least one calibrated camera.
        - ``"blocked"`` if an external measured surface obstructs the corridor, reporting ``max_safe_distance_m``
          and ``first_obstacle_xyz_m`` (supporting bounded approach moves).
        - ``"unknown"`` if the corridor is unobserved, occluded, or stale.
        """
        start = np.asarray(start_xyz_m, dtype=np.float64).reshape(3)
        target = np.asarray(target_xyz_m, dtype=np.float64).reshape(3)
        delta = target - start
        total_dist = float(np.linalg.norm(delta))

        rec = self._resolve_record(cursor)
        if rec is None:
            cur = self.store.snapshot().cursor
            return ApproachClearanceVerdict(
                decision="unavailable",
                start_xyz_m=tuple(float(v) for v in start),
                target_xyz_m=tuple(float(v) for v in target),
                requested_distance_m=total_dist,
                max_safe_distance_m=0.0,
                first_obstacle_xyz_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_published_scene_revision",
                missing_evidence=("scene_observation",),
                unknown_cause="no_observation",
                camera_repositioning_supported=False,
            )

        active_cams = list(rec.views.keys())
        active_views_list = [rec.views[c] for c in active_cams]
        can_reposition, rec_cam_role, rec_cam_id = summarize_camera_repositioning(active_views_list)
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return ApproachClearanceVerdict(
                decision="unknown",
                start_xyz_m=tuple(float(v) for v in start),
                target_xyz_m=tuple(float(v) for v in target),
                requested_distance_m=total_dist,
                max_safe_distance_m=0.0,
                first_obstacle_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_approach_clearance",
                missing_evidence=tuple(fresh_missing),
                metrics={**fresh_metrics, "unknown_cause": "no_observation", "camera_repositioning_supported": can_reposition},
                unknown_cause="no_observation",
                camera_repositioning_supported=can_reposition,
            )

        self._verify_registered_depths(rec, active_cams)

        zero_length = total_dist <= 1e-4
        axis = np.array([0.0, 0.0, -1.0], dtype=np.float64) if zero_length else (delta / total_dist)
        # Build two orthonormal vectors perpendicular to corridor axis
        ref_vec = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u_vec = np.cross(axis, ref_vec)
        u_vec /= np.linalg.norm(u_vec)
        v_vec = np.cross(axis, u_vec)

        # Build held-object self-exclusion volumes (at `start_xyz_m` and for named held/excluded entities).
        # Derive confirmed held identity EXCLUSIVELY from owner state at the queried cursor & effector;
        # caller-supplied held_entity_ids / exclude_entity_ids are hypothetical caller exclusions.
        held_lifecycle_ids: set[str] = set()
        if auto_exclude_held_lifecycle:
            if robot_id is not None:
                rid_s = str(robot_id or "default")
                eid_s = str(effector_id or "default")
                r_st = rec.snapshot.robot_states.get(rid_s)
                if not isinstance(r_st, Mapping) and rid_s == "default" and len(rec.snapshot.robot_states) == 1:
                    r_st = next(iter(rec.snapshot.robot_states.values()))
                if isinstance(r_st, Mapping) and isinstance(r_st.get("effectors"), Mapping):
                    effs = r_st["effectors"]
                    e_st = effs.get(eid_s)
                    if not isinstance(e_st, Mapping) and eid_s == "default" and len(effs) == 1:
                        e_st = next(iter(effs.values()))
                    if isinstance(e_st, Mapping) and e_st.get("held_entity_id"):
                        held_lifecycle_ids.add(str(e_st["held_entity_id"]))
                else:
                    for eid_lc, lc_item in rec.snapshot.entity_lifecycles.items():
                        if lc_item.state != "held_by_effector":
                            continue
                        lc_rid = str((lc_item.metrics or {}).get("robot_id") or "default")
                        if lc_rid == rid_s and (lc_item.effector_id in (None, eid_s)):
                            held_lifecycle_ids.add(str(eid_lc))
            else:
                for eid_lc, lc_item in rec.snapshot.entity_lifecycles.items():
                    if lc_item.state == "held_by_effector":
                        held_lifecycle_ids.add(str(eid_lc))
        caller_excl_ids: set[str] = (
            {str(e) for e in held_entity_ids} | {str(e) for e in exclude_entity_ids}
        ) - held_lifecycle_ids
        effective_held_ids: set[str] = held_lifecycle_ids | caller_excl_ids

        excl_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (center_w, rot_w, half_ext_pad)
        excl_spheres: list[tuple[np.ndarray, float]] = []  # (center_w, radius_m)
        ru_corridor = float(corridor_radius_m)
        rv_corridor = float(corridor_radius_m)

        if held_obb is not None:
            if hasattr(held_obb, "center_array") and hasattr(held_obb, "extents_array"):
                c_loc = np.asarray(held_obb.center_array(), dtype=np.float64).reshape(3)
                ext_h = np.asarray(held_obb.extents_array(), dtype=np.float64).reshape(3)
                rot_h = np.asarray(held_obb.rotation_matrix(), dtype=np.float64).reshape(3, 3)
            elif isinstance(held_obb, Mapping):
                c_loc = np.asarray(held_obb.get("center_xyz_m", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
                ext_h = np.asarray(held_obb["extents_xyz_m"], dtype=np.float64).reshape(3)
                raw_r = held_obb.get("rotation_3x3")
                rot_h = np.asarray(raw_r, dtype=np.float64).reshape(3, 3) if raw_r is not None else np.eye(3, dtype=np.float64)
            else:
                raise TypeError("held_obb must be an OrientedBox3D or mapping with 'extents_xyz_m'")
            excl_boxes.append((start + c_loc, rot_h, 0.5 * ext_h + 0.012))
            # Project held_obb half-extents anisotropically onto (u_vec, v_vec) so tall thin bottles
            # do not bloat horizontal shelf clearance while still checking vertical + lateral fit!
            ru_corridor = max(ru_corridor, 0.5 * float(np.sum(np.abs((rot_h.T @ u_vec) * ext_h))))
            rv_corridor = max(rv_corridor, 0.5 * float(np.sum(np.abs((rot_h.T @ v_vec) * ext_h))))

        eff_corridor_radius = max(ru_corridor, rv_corridor)
        if held_exclusion_radius_m is not None and float(held_exclusion_radius_m) > 0.0:
            excl_spheres.append((start.copy(), float(held_exclusion_radius_m)))

        matched_explicit_held_geom = held_obb is not None or (held_exclusion_radius_m is not None and float(held_exclusion_radius_m) > 0.0)
        for eid_ex in sorted(effective_held_ids):
            st3d = rec.snapshot.entity_states_3d.get(eid_ex)
            if st3d is not None and hasattr(st3d, "obb"):
                excl_boxes.append(
                    (
                        np.asarray(st3d.obb.center_array(), dtype=np.float64).reshape(3),
                        np.asarray(st3d.obb.rotation_matrix(), dtype=np.float64).reshape(3, 3),
                        0.5 * np.asarray(st3d.obb.extents_array(), dtype=np.float64).reshape(3) + 0.012,
                    )
                )
                matched_explicit_held_geom = True
            if eid_ex in rec.snapshot.bound_entities:
                b_xyz_ex = np.asarray(rec.snapshot.bound_entities[eid_ex].world_xyz_m, dtype=np.float64).reshape(3)
                excl_spheres.append((b_xyz_ex, max(0.060, float(corridor_radius_m) + 0.030)))
            if eid_ex in held_lifecycle_ids or eid_ex in held_entity_ids:
                # Carried entity moves with the gripper TCP at `start_xyz_m`
                if not matched_explicit_held_geom:
                    excl_spheres.append((start.copy(), max(0.070, float(corridor_radius_m) + 0.040)))

        def _point_in_held_volume(pt_w: np.ndarray) -> bool:
            for c_b, R_b, h_b in excl_boxes:
                loc = R_b.T @ (pt_w - c_b)
                if np.all(np.abs(loc) <= h_b):
                    return True
            for c_s, r_s in excl_spheres:
                if float(np.sum((pt_w - c_s) ** 2)) <= (r_s * r_s):
                    return True
            return False

        check_dist = max(0.0, total_dist - safety_margin_m)
        dists = np.arange(min(step_m, check_dist), check_dist + 1e-6, step_m) if check_dist > 0 else np.array([0.0])
        offsets = [np.zeros(3)]
        if ru_corridor > 0 or rv_corridor > 0:
            offsets.extend([ru_corridor * u_vec, -ru_corridor * u_vec, rv_corridor * v_vec, -rv_corridor * v_vec])

        all_pts = np.asarray([start + d * axis + off for d in dists for off in offsets], dtype=np.float64)
        n_off = len(offsets)

        norm_robot_caps = self._resolve_effective_robot_capsules(robot_link_capsules_world)
        robot_cap_pad = robot_capsule_pad_m(0.008)

        def _point_in_robot_capsules(pt_w: np.ndarray) -> bool:
            if not norm_robot_caps:
                return False
            return bool(mask_points_in_world_capsules(pt_w.reshape(1, 3), norm_robot_caps, pad_m=robot_cap_pad)[0])

        # Samples strictly inside the initial held volume at `start` (or physically inside the
        # robot's own current unpadded link volume) are occupied only by the carried object or
        # the robot itself; samples outside still strictly require positive ray carving!
        self_held_sample = (
            np.asarray([_point_in_held_volume(p) for p in all_pts], dtype=bool)
            if (excl_boxes or excl_spheres)
            else np.zeros(len(all_pts), dtype=bool)
        )
        self_robot_sample = (
            mask_points_in_world_capsules(all_pts, norm_robot_caps, pad_m=0.0)
            if norm_robot_caps
            else np.zeros(len(all_pts), dtype=bool)
        )

        # Evaluate across all active cameras: distinguish TRUE external 3D obstacles inside the corridor
        # from held-object/self-robot points and distant foreground occluders along oblique rays.
        # Samples inside held/robot volumes require calibrated ray confirmation (never fabricated clear!).
        free_any = np.zeros(len(all_pts), dtype=bool)
        blocked_any = np.zeros(len(all_pts), dtype=bool)
        robot_occluded_any = np.zeros(len(all_pts), dtype=bool)
        held_hits_ignored = 0
        robot_hits_ignored = 0
        far_plane_free_samples = 0
        is_vertical_corridor = abs(float(axis[2])) > 0.70
        if is_vertical_corridor:
            u_hit_tol = max(0.085, ru_corridor + 0.065)
            v_hit_tol = max(0.085, rv_corridor + 0.065)
            pillar_xy_tol = max(0.085, eff_corridor_radius + 0.065)
        else:
            u_hit_tol = ru_corridor + 0.020
            v_hit_tol = rv_corridor + 0.020
            pillar_xy_tol = ru_corridor + 0.020
        # Resolve optional persistent merged region memory when approaching inside a deep receptacle
        region_mem: RegionInteriorMemory3D | None = None
        if use_merged_region_memory:
            region_mem = self.find_merged_region_memory_for_point(
                target,
                target_cursor=rec.cursor,
                live_views=rec.views,
            )

        blocking_witnesses = {}
        for cam in active_cams:
            view = rec.views[cam]
            opt_pts = view.world_to_optical(all_pts)
            fs = rec.snapshot.free_space_at_points(
                cam,
                view.observation_id,
                opt_pts,
                rec.depth_for_query(cam),
                minimum_depth_m=max(0.05, view.min_depth_m),
                maximum_depth_m=view.max_depth_m,
                uncertainty_m=0.015,
            )
            fx, fy, cx_k, cy_k = view.intrinsics_tuple
            h_c, w_c = view.image_height, view.image_width
            cam_min_d = max(0.05, view.min_depth_m)
            cam_fp_ok = view.has_verified_finite_foreground_depth()

            def _surface_pixel_blocks(u_px: int, v_px: int, sample_idx: int) -> bool:
                nonlocal held_hits_ignored, robot_hits_ignored
                surf_xyz = view.backproject_pixel(u_px, v_px)
                if exclude_below_z_m is not None and float(surf_xyz[2]) <= float(exclude_below_z_m):
                    return False
                if (excl_boxes or excl_spheres) and _point_in_held_volume(surf_xyz):
                    held_hits_ignored += 1
                    if self_held_sample[sample_idx]:
                        free_any[sample_idx] = True
                    return False
                if norm_robot_caps and _point_in_robot_capsules(surf_xyz):
                    robot_hits_ignored += 1
                    if self_robot_sample[sample_idx]:
                        free_any[sample_idx] = True
                    else:
                        robot_occluded_any[sample_idx] = True
                    return False
                p_cur = all_pts[sample_idx]
                xy_dist = float(np.hypot(surf_xyz[0] - p_cur[0], surf_xyz[1] - p_cur[1]))
                # When entering a registered receptacle with merged interior memory, an oblique
                # ray grazing the container's outer rim/wall outside the interior cavity must not
                # false-block a corridor that clears the wall by >= corridor_radius + 12 mm!
                if region_mem is not None:
                    rx0, rx1, ry0, ry1 = region_mem.interior_bounds_xy_m
                    p_in_cav = (rx0 <= float(p_cur[0]) <= rx1) and (ry0 <= float(p_cur[1]) <= ry1)
                    s_outside_cav = not ((rx0 <= float(surf_xyz[0]) <= rx1) and (ry0 <= float(surf_xyz[1]) <= ry1))
                    if p_in_cav and s_outside_cav and xy_dist >= (eff_corridor_radius + 0.012):
                        return False
                # 1) Anisotropic 3D distance to swept corridor cross-section (catches overhanging shelves
                #    and narrow side walls without false-blocking on wide adjacent shelf walls!)
                rel_s = surf_xyz - start
                along = float(np.dot(rel_s, axis))
                perp_s = rel_s - np.clip(along, 0.0, total_dist) * axis
                near_3d = (
                    -0.04 <= along <= total_dist + 0.02
                    and abs(float(np.dot(perp_s, u_vec))) <= u_hit_tol
                    and abs(float(np.dot(perp_s, v_vec))) <= v_hit_tol
                )
                # 2) Directly above corridor footprint (catches solid pillars seen from overhead
                #    while rejecting distant foreground occluders like a robot arm along an oblique ray!)
                above_pillar = xy_dist <= pillar_xy_tol and float(surf_xyz[2]) >= float(p_cur[2]) - 0.015
                if near_3d or above_pillar:
                    blocking_witnesses.setdefault(sample_idx, (view, u_px, v_px, surf_xyz, "current_depth",
                                                            "corridor" if near_3d else "above_footprint"))
                    return True
                return False

            for idx, sample in enumerate(fs["samples"]):
                if sample["status"] == "observed_free":
                    free_any[idx] = True
                elif sample["depth_margin_m"] is not None and sample["depth_margin_m"] <= 0.015:
                    oz = float(opt_pts[idx, 2])
                    if oz > 1e-4:
                        u_i = int(round(float(opt_pts[idx, 0]) * fx / oz + cx_k))
                        v_i = int(round(float(opt_pts[idx, 1]) * fy / oz + cy_k))
                        if 0 <= u_i < w_c and 0 <= v_i < h_c:
                            if view.is_pixel_valid(u_i, v_i):
                                if _surface_pixel_blocks(u_i, v_i, idx):
                                    blocked_any[idx] = True
                            elif (
                                (self_held_sample[idx] or self_robot_sample[idx])
                                and view.exclude_mask is not None
                                and bool(view.exclude_mask[v_i, u_i])
                            ):
                                z_raw = float(view.depth_m[v_i, u_i])
                                vm_ok = view.valid_mask is None or bool(view.valid_mask[v_i, u_i])
                                if (
                                    vm_ok
                                    and math.isfinite(z_raw)
                                    and cam_min_d <= z_raw <= view.max_depth_m
                                    and (oz - 0.06) <= z_raw <= (oz + 0.08)
                                ):
                                    free_any[idx] = True
                elif cam_fp_ok and sample["depth_margin_m"] is None:
                    # Open-backdrop far-plane free space (explicitly opted-in & verified finite foreground present):
                    # inspect all 4 surrounding bilinear pixels matching `measured_free_space_margin` so any
                    # real finite foreground obstacle pixel along a silhouette edge still strictly blocks,
                    # while raw NaN/+inf backdrop pixels (distinct from 0.0 dropout & exclude_mask) certify
                    # `observed_free_far_plane` with zero fabricated depth.
                    oz = float(opt_pts[idx, 2])
                    if cam_min_d <= oz <= view.max_depth_m:
                        u_f = float(opt_pts[idx, 0]) * fx / oz + cx_k
                        v_f = float(opt_pts[idx, 1]) * fy / oz + cy_k
                        if 0.0 <= u_f < float(w_c - 1) and 0.0 <= v_f < float(h_c - 1):
                            x0 = int(np.floor(u_f))
                            y0 = int(np.floor(v_f))
                            all_four_free = True
                            any_fp_pixel = False
                            for py, px in ((y0, x0), (y0, x0 + 1), (y0 + 1, x0), (y0 + 1, x0 + 1)):
                                if view.is_pixel_valid(px, py):
                                    z_p = float(view.depth_m[py, px])
                                    if z_p <= oz + 0.015:
                                        all_four_free = False
                                        if _surface_pixel_blocks(px, py, idx):
                                            blocked_any[idx] = True
                                elif view.is_far_plane_free_pixel(px, py):
                                    any_fp_pixel = True
                                else:
                                    all_four_free = False
                            if all_four_free and any_fp_pixel:
                                if not free_any[idx]:
                                    far_plane_free_samples += 1
                                free_any[idx] = True

        # Certify interior cavity corridor points via persisted close-up region views when available
        if region_mem is not None and region_mem.views:
            for mem_view in region_mem.views.values():
                opt_m = mem_view.world_to_optical(all_pts)
                fx_m, fy_m, cx_m, cy_m = mem_view.intrinsics_tuple
                hm, wm = mem_view.image_height, mem_view.image_width
                mem_fp_ok = mem_view.has_verified_finite_foreground_depth()
                for idx in range(len(all_pts)):
                    oz = float(opt_m[idx, 2])
                    if not (max(0.03, mem_view.min_depth_m) <= oz <= mem_view.max_depth_m):
                        continue
                    u_i = int(round(float(opt_m[idx, 0]) * fx_m / oz + cx_m))
                    v_i = int(round(float(opt_m[idx, 1]) * fy_m / oz + cy_m))
                    if not (0 <= u_i < wm and 0 <= v_i < hm):
                        continue
                    if not mem_view.is_pixel_valid(u_i, v_i):
                        if mem_fp_ok and mem_view.is_far_plane_free_pixel(u_i, v_i):
                            if not free_any[idx]:
                                far_plane_free_samples += 1
                            free_any[idx] = True
                        continue
                    z_obs = float(mem_view.depth_m[v_i, u_i])
                    if z_obs > (oz + 0.015):
                        free_any[idx] = True
                    elif z_obs <= (oz + 0.015):
                        surf_m = mem_view.backproject_pixel(u_i, v_i)
                        if exclude_below_z_m is not None and float(surf_m[2]) <= float(exclude_below_z_m):
                            continue
                        if (excl_boxes or excl_spheres) and _point_in_held_volume(surf_m):
                            continue
                        if norm_robot_caps and _point_in_robot_capsules(surf_m):
                            robot_hits_ignored += 1
                            robot_occluded_any[idx] = True
                            continue
                        p_cur = all_pts[idx]
                        xy_d = float(np.hypot(surf_m[0] - p_cur[0], surf_m[1] - p_cur[1]))
                        if xy_d <= (eff_corridor_radius + 0.012) and float(surf_m[2]) >= float(p_cur[2]) - 0.015:
                            blocked_any[idx] = True
                            blocking_witnesses.setdefault(idx,(mem_view,u_i,v_i,surf_m,"retained_depth","above_footprint"))

        held_meta = {
            "excluded_held_entity_ids": sorted(effective_held_ids),
            "confirmed_held_entity_ids": sorted(held_lifecycle_ids),
            "caller_excluded_entity_ids": sorted(caller_excl_ids),
            "excluded_held_hit_count": int(held_hits_ignored),
            "excluded_robot_capsule_hit_count": int(robot_hits_ignored),
            "self_robot_occluded_sample_count": int(np.count_nonzero(robot_occluded_any & (~free_any))),
            "sampled_start_distance_m":float(dists[0]),
            "sampled_end_distance_m":float(dists[-1]),
            "unsampled_terminal_distance_m":max(0.,total_dist-float(dists[-1])),
            "effective_corridor_radius_m": round(eff_corridor_radius, 5),
            "observed_free_far_plane_samples": int(far_plane_free_samples),
            "far_plane_free_space_used": bool(far_plane_free_samples > 0),
            "camera_repositioning_supported": can_reposition,
            "fabricated_depth": False,
        }
        if robot_sync_status is not None:
            held_meta["robot_sync_status"] = {str(k): dict(v) for k, v in robot_sync_status.items()}
        if unsynced_robots:
            held_meta["unsynced_robots"] = [str(r) for r in unsynced_robots]
        max_safe = 0.0
        for step_i, d in enumerate(dists):
            sl = slice(step_i * n_off, (step_i + 1) * n_off)
            if blocked_any[sl].any():
                b_local = int(np.argmax(blocked_any[sl]))
                idx = step_i*n_off+b_local
                hit_view, u_px, v_px, surface, source, predicate = blocking_witnesses[idx]
                obs_xyz = tuple(float(v) for v in surface)
                held_meta["first_blocking_sample"] = dict(xyz_m=all_pts[idx].tolist(),path_distance_m=float(d))
                along = float(np.dot(surface - start, axis))
                radial = np.asarray(surface) - start - np.clip(along,0.,total_dist)*axis
                held_meta["first_blocking_surface"] = dict(camera_id=hit_view.camera_id,observation_id=hit_view.observation_id,
                    pixel_xy=[u_px,v_px],depth_m=float(hit_view.depth_m[v_px,u_px]),world_xyz_m=obs_xyz,
                    source=source,predicate=predicate,distance_to_requested_segment_m=float(np.linalg.norm(radial)),
                    within_requested_circular_corridor=bool(0 <= along <= total_dist and np.linalg.norm(radial) <= float(corridor_radius_m)))
                safe_d = min(max_safe,max(0.0, float(d) - safety_margin_m))
                return ApproachClearanceVerdict(
                    decision="blocked",
                    start_xyz_m=tuple(float(v) for v in start),
                    target_xyz_m=tuple(float(v) for v in target),
                    requested_distance_m=total_dist,
                    max_safe_distance_m=safe_d,
                    first_obstacle_xyz_m=obs_xyz,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="obstacle_surface_measured_in_approach_corridor",
                    metrics={**fresh_metrics, **held_meta, "corridor_steps": len(dists), "blocked_step_index": step_i},
                    unknown_cause=None,
                    camera_repositioning_supported=can_reposition,
                )
            if not free_any[sl].all():
                unobs_pts = all_pts[~free_any]
                if len(unobs_pts) == 0:
                    unobs_pts = all_pts[sl]
                u_ctr = tuple(round(float(v), 5) for v in np.median(unobs_pts, axis=0))
                u_cause, u_counts = _classify_unobserved_probes_cause(
                    unobs_pts,
                    active_views_list,
                    ray_free_margin_m=0.015,
                    robot_capsules=norm_robot_caps,
                    ray_hit_pad_m=robot_cap_pad,
                )
                n_all_corr = max(1, int(len(all_pts)))
                self_occ_r = round(float(u_counts.get("robot_self_occlusion", 0)) / float(n_all_corr), 5)
                ext_occ_r = round(float(u_counts.get("foreground_occlusion", 0)) / float(n_all_corr), 5)
                if u_cause == "robot_self_occlusion" and not can_reposition:
                    hint_reason = (
                        "Approach corridor enters space occluded by the robot's own registered links (robot_self_occlusion); "
                        "all active cameras are fixed-mount, so move the occluding manipulator links to an unoccluding "
                        "posture and re-ingest a fresh SceneCursor to certify the static workspace volume before transit."
                    )
                elif u_cause == "robot_self_occlusion" and can_reposition:
                    hint_reason = (
                        "Approach corridor enters space occluded by the robot's own registered links (robot_self_occlusion); "
                        "reposition the movable camera or move the occluding manipulator links and re-ingest a fresh SceneCursor."
                    )
                elif can_reposition:
                    hint_reason = "Observe unobserved segment of approach corridor before dispatching motion."
                else:
                    hint_reason = (
                        f"Approach corridor enters unobserved space ({u_cause}); "
                        "all active cameras are fixed-mount so active camera repositioning is unavailable."
                    )
                return ApproachClearanceVerdict(
                    decision="unknown",
                    start_xyz_m=tuple(float(v) for v in start),
                    target_xyz_m=tuple(float(v) for v in target),
                    requested_distance_m=total_dist,
                    max_safe_distance_m=max_safe,
                    first_obstacle_xyz_m=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="approach_corridor_unobserved_or_occluded",
                    missing_evidence=("corridor_depth_coverage",),
                    reobservation_hint=ReobservationHint(
                        missing_evidence=("corridor_depth_coverage",),
                        target_entity_id=None,
                        region_id=None,
                        recommended_camera_role=rec_cam_role if can_reposition else None,
                        recommended_camera_id=rec_cam_id if can_reposition else None,
                        recommended_viewpoint_xyz_m=(
                            tuple(float(v) for v in (start + 0.5 * delta + np.array([0.0, 0.0, 0.15])))
                            if can_reposition
                            else None
                        ),
                        reason=hint_reason,
                        unknown_cause=u_cause,
                        camera_repositioning_supported=can_reposition,
                        unobserved_centroid_xyz_m=u_ctr,
                    ),
                    metrics={
                        **fresh_metrics,
                        **held_meta,
                        "corridor_steps": len(dists),
                        "unobserved_step_index": step_i,
                        "unknown_cause": u_cause,
                        "unknown_cause_counts": u_counts,
                        "self_occluded_ratio": self_occ_r,
                        "external_foreground_occluded_ratio": ext_occ_r,
                    },
                    unknown_cause=u_cause,
                    camera_repositioning_supported=can_reposition,
                )
            max_safe = float(d)

        if unsynced_robots:
            miss_sync = tuple(f"synchronized_robot_state:{r}" for r in unsynced_robots)
            return ApproachClearanceVerdict(
                decision="unknown",
                start_xyz_m=tuple(float(v) for v in start),
                target_xyz_m=tuple(float(v) for v in target),
                requested_distance_m=total_dist,
                max_safe_distance_m=0.0,
                first_obstacle_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="robot_state_unsynchronized_with_rgbd",
                missing_evidence=miss_sync,
                reobservation_hint=ReobservationHint(
                    missing_evidence=miss_sync,
                    target_entity_id=None,
                    region_id=None,
                    recommended_camera_role=rec_cam_role if can_reposition else None,
                    recommended_camera_id=rec_cam_id if can_reposition else None,
                    recommended_viewpoint_xyz_m=None,
                    reason=(
                        "Robot FK link capsules are not synchronized with the pinned RGB-D observation. "
                        "Publish RobotState with matching clock_id and timestamp_ns within max_robot_camera_skew_ns."
                    ),
                    unknown_cause="robot_state_unsynchronized",
                    camera_repositioning_supported=can_reposition,
                ),
                metrics={**fresh_metrics, **held_meta, "corridor_steps": len(dists), "unknown_cause": "robot_state_unsynchronized"},
                unknown_cause="robot_state_unsynchronized",
                camera_repositioning_supported=can_reposition,
            )

        return ApproachClearanceVerdict(
            decision="clear",
            start_xyz_m=tuple(float(v) for v in start),
            target_xyz_m=tuple(float(v) for v in target),
            requested_distance_m=total_dist,
            max_safe_distance_m=max_safe,
            first_obstacle_xyz_m=None,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="approach_corridor_certified_free",
            metrics={**fresh_metrics, **held_meta, "corridor_steps": len(dists)},
            unknown_cause=None,
            camera_repositioning_supported=can_reposition,
        )


    def _resolve_pillar1_entity_and_support(
        self,
        rec: _PublishedRevisionRecord,
        entity_id: str,
        raw_seed: tuple[float, float, float],
        *,
        cursor_supplied: bool = False,
        explicit_entity_obb: Any | None = None,
        explicit_support_plane_z_m: float | None = None,
    ) -> dict[str, Any]:
        """Resolve matching Pillar 1 ``ObjectState3D`` OBB, neighbor exclusions, and local ``support_z``.

        Strictly honors the queried revision ``rec.cursor`` (only consulting current store head on
        same epoch when ``cursor_supplied=False`` and ``rec.cursor`` carries no ``entity_states_3d``).
        """
        sx, sy, sz = (float(raw_seed[0]), float(raw_seed[1]), float(raw_seed[2]))
        views_list = list(rec.views.values())
        snap = self.store.snapshot_at(rec.cursor)
        if snap is None:
            snap = rec.snapshot
        states_3d: Mapping[str, Any] = getattr(snap, "entity_states_3d", None) or {}
        if not states_3d and not cursor_supplied:
            head_snap = self.store.snapshot()
            if head_snap.cursor.epoch == rec.cursor.epoch:
                states_3d = getattr(head_snap, "entity_states_3d", None) or {}

        matched_state: Any | None = None
        matched_eid: str | None = None
        resolved_obb: Any | None = explicit_entity_obb
        obb_source = "explicit_obb" if explicit_entity_obb is not None else "none"

        if resolved_obb is None and states_3d:
            # 1. Exact entity_id match in Pillar 1 EntityGraph
            cand_exact = states_3d.get(str(entity_id))
            if cand_exact is not None and getattr(cand_exact, "visibility", "unknown") in ("verified", "partial"):
                spec_e = _normalize_obb_spec(cand_exact)
                if spec_e is not None:
                    c_e, ext_e, R_e = spec_e
                    rel = np.array([sx - c_e[0], sy - c_e[1], sz - c_e[2]], dtype=np.float64)
                    loc = R_e.T @ rel
                    gap = np.maximum(0.0, np.abs(loc) - 0.5 * ext_e)
                    if float(np.linalg.norm(gap)) <= 0.12:
                        matched_state = cand_exact
                        matched_eid = str(entity_id)
                        resolved_obb = cand_exact.obb
                        obb_source = "pillar1_entity_id"

            # 2. Nearest mask-backed (or bound) Pillar 1 entity enclosing/abutting raw_seed
            if matched_state is None:
                best_key: tuple[int, float, float] | None = None
                for eid_k, st_k in states_3d.items():
                    if getattr(st_k, "visibility", "unknown") not in ("verified", "partial"):
                        continue
                    prov = getattr(st_k, "provenance_sources", ()) or ()
                    is_mask_backed = any(str(p).startswith("mask:") for p in prov)
                    if not is_mask_backed and str(eid_k) not in snap.bound_entities:
                        continue
                    spec_k = _normalize_obb_spec(st_k)
                    if spec_k is None:
                        continue
                    c_k, ext_k, R_k = spec_k
                    if max(float(ext_k[0]), float(ext_k[1])) > 0.45:
                        continue
                    rel_xy = np.array([sx - c_k[0], sy - c_k[1]], dtype=np.float64)
                    lx = float(rel_xy[0] * R_k[0, 0] + rel_xy[1] * R_k[1, 0])
                    ly = float(rel_xy[0] * R_k[0, 1] + rel_xy[1] * R_k[1, 1])
                    z_lo = float(c_k[2] - 0.5 * ext_k[2])
                    z_hi = float(c_k[2] + 0.5 * ext_k[2])
                    if (
                        abs(lx) <= 0.5 * float(ext_k[0]) + 0.025
                        and abs(ly) <= 0.5 * float(ext_k[1]) + 0.025
                        and (z_lo - 0.03) <= sz <= (z_hi + 0.04)
                    ):
                        cdist = float(np.hypot(sx - c_k[0], sy - c_k[1]))
                        area = float(ext_k[0] * ext_k[1])
                        rank_key = (0 if is_mask_backed else 1, cdist, area)
                        if best_key is None or rank_key < best_key:
                            best_key = rank_key
                            matched_state = st_k
                            matched_eid = str(eid_k)
                            resolved_obb = st_k.obb
                            obb_source = "pillar1_seed_mask_match"

        # Collect disjoint neighboring Pillar 1 entities so nearby walls/neighbors are excluded
        exclude_obbs: list[Any] = []
        if states_3d:
            sup_ids = set(getattr(matched_state, "supported_by", ()) or ()) if matched_state is not None else set()
            con_ids = set(getattr(matched_state, "contained_in", ()) or ()) if matched_state is not None else set()
            for eid_o, st_o in states_3d.items():
                if matched_eid is not None and str(eid_o) == matched_eid:
                    continue
                if str(eid_o) in sup_ids or str(eid_o) in con_ids:
                    continue
                if getattr(st_o, "visibility", "unknown") not in ("verified", "partial"):
                    continue
                spec_o = _normalize_obb_spec(st_o)
                if spec_o is None:
                    continue
                c_o, ext_o, R_o = spec_o
                if float(np.hypot(sx - c_o[0], sy - c_o[1])) > 0.45:
                    continue
                # Never exclude an enclosing container that covers the seed itself
                rel_xy = np.array([sx - c_o[0], sy - c_o[1]], dtype=np.float64)
                lx = float(rel_xy[0] * R_o[0, 0] + rel_xy[1] * R_o[1, 0])
                ly = float(rel_xy[0] * R_o[0, 1] + rel_xy[1] * R_o[1, 1])
                z_lo_o = float(c_o[2] - 0.5 * ext_o[2])
                z_hi_o = float(c_o[2] + 0.5 * ext_o[2])
                if abs(lx) <= 0.5 * float(ext_o[0]) and abs(ly) <= 0.5 * float(ext_o[1]) and z_lo_o <= sz <= z_hi_o:
                    continue
                exclude_obbs.append(st_o.obb)

        # Resolve local support_z cleanly without inheriting a lower global countertop for elevated shelves
        support_z: float | None = None
        support_z_source = "global_plane"
        obb_spec = _normalize_obb_spec(resolved_obb)

        if explicit_support_plane_z_m is not None and np.isfinite(float(explicit_support_plane_z_m)):
            support_z = float(explicit_support_plane_z_m)
            support_z_source = "explicit"
        elif obb_spec is not None:
            obb_min_z = float(obb_spec[0][2] - 0.5 * obb_spec[1][2])
            height_obj = getattr(matched_state, "height", None) if matched_state is not None else None
            # If Pillar 1 extended an OBB down to a lower plane, check if a local shelf sits right at height.z_min_m
            cand_min_z = obb_min_z
            if height_obj is not None and hasattr(height_obj, "z_min_m"):
                hz_min = float(height_obj.z_min_m)
                hz_max = float(getattr(height_obj, "z_max_m", hz_min))
                # Only probe for an elevated shelf at z_min_m when the cluster actually has
                # measured vertical thickness (not a single-depth top-down flat top face).
                if np.isfinite(hz_min) and (hz_max - hz_min) >= 0.012 and (hz_min - obb_min_z) > 0.04:
                    z_shelf_probe = estimate_local_support_plane_z(
                        views_list,
                        raw_seed,
                        obb_spec=obb_spec,
                        obb_min_z_m=hz_min,
                    )
                    if z_shelf_probe is not None and abs(z_shelf_probe - hz_min) <= 0.03:
                        cand_min_z = hz_min
            z_from_obb = estimate_local_support_plane_z(
                views_list,
                raw_seed,
                obb_spec=obb_spec,
                obb_min_z_m=cand_min_z,
            )
            support_z = float(z_from_obb) if z_from_obb is not None else cand_min_z
            support_z_source = "pillar1_obb_local_support"

        if support_z is None:
            # Only reuse a registered region's support plane when the seed actually lies inside/above that region
            best_reg: WorkspaceRegion3D | None = None
            for reg in snap.regions.values():
                rx0, rx1, ry0, ry1 = reg.outer_bounds_xy_m
                if (rx0 - 0.04) <= sx <= (rx1 + 0.04) and (ry0 - 0.04) <= sy <= (ry1 + 0.04):
                    dz = sz - float(reg.support_plane_z_m)
                    if 0.005 <= dz <= 0.28:
                        if best_reg is None or float(reg.support_plane_z_m) > float(best_reg.support_plane_z_m):
                            best_reg = reg
            if best_reg is not None:
                support_z = float(best_reg.support_plane_z_m)
                support_z_source = f"region:{best_reg.region_id}"

        if support_z is None:
            z_local = estimate_local_support_plane_z(views_list, raw_seed)
            if z_local is not None:
                support_z = float(z_local)
                support_z_source = "local_rgbd_support"

        if support_z is None:
            first_region = next(iter(snap.regions.values()), None)
            if first_region is not None and 0.005 <= (sz - float(first_region.support_plane_z_m)) <= 0.30:
                support_z = float(first_region.support_plane_z_m)
                support_z_source = f"fallback_region:{first_region.region_id}"
            else:
                primary_cam = self._select_primary_camera(rec)
                v_p = rec.views[primary_cam]
                support_z = estimate_support_plane_z(
                    v_p.depth_to_world()[v_p.effective_valid_mask()],
                    workspace_xy=self._workspace_bounds_xy_m,
                    open_backdrop=bool(getattr(v_p, "far_plane_is_free_space", False)),
                )
                support_z_source = "global_plane"

        return {
            "support_z": float(support_z),
            "support_z_source": support_z_source,
            "entity_obb": resolved_obb,
            "obb_source": obb_source,
            "pillar1_entity_id": matched_eid,
            "exclude_obbs": tuple(exclude_obbs),
        }


    def assess_grasp_geometry(
        self,
        entity_id: str,
        *,
        cursor: SceneCursor | None = None,
        seed_world_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        max_jaw_width_m: float = 0.080,
        jaw_margin_m: float = 0.005,
        finger_thickness_m: float = 0.015,
        grasp_depth_below_top_m: float = 0.018,
        min_support_clearance_m: float = 0.018,
        approach_height_m: float = 0.085,
        corridor_radius_m: float = 0.020,
        entity_mask_by_camera: Mapping[str, np.ndarray] | None = None,
        entity_obb: Any | None = None,
        support_plane_z_m: float | None = None,
        use_merged_region_memory: bool = True,
        parallax_correction: bool = True,
        base_xy_m: Sequence[float] | None = None,
        r_vertical_max_m: float | None = None,
        preferred_reach_range_m: Sequence[float] | None = None,
        max_approach_tilt_rad: float = 0.0,
        open_jaw_span_m: float | None = None,
        finger_pad_length_m: float = 0.045,
        wrist_to_tcp_m: float = 0.125,
        robot_link_capsules_world: Sequence[Any] | None = None,
        _precomputed_geom: tuple[Any, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] | None = None,
    ) -> GraspGeometryVerdict:
        """Synthesize and certify a collision-free, table-cleared 3D grasp geometry for ``entity_id``.

        Reconstructs the multi-view 3D surface geometry around the bound entity (or explicit
        ``seed_world_xyz_m``), eliminates oblique single-pixel edge/wall bias, guarantees
        ``grasp_z >= support_plane_z + min_support_clearance_m``, checks gripper jaw-width
        feasibility and lateral finger clearance against nearby obstacles, and certifies the
        vertical approach corridor via ``SpatialSnapshot.free_space_at_points``.
        """
        rec, ephemeral_fallback_metrics = self._resolve_depth_aligned_record(cursor)
        if rec is None:
            cur = self.store.snapshot().cursor
            return GraspGeometryVerdict(
                decision="unavailable",
                entity_id=entity_id,
                entity_geometry=None,
                grasp_xyz_m=None,
                safe_top_reference_xyz_m=None,
                pregrasp_xyz_m=None,
                grasp_yaw_rad=None,
                table_clearance_m=None,
                jaw_clearance_m=None,
                refinement_shift_m=None,
                approach_clearance=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_published_scene_revision",
                missing_evidence=("scene_observation",),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return GraspGeometryVerdict(
                decision="unknown",
                entity_id=entity_id,
                entity_geometry=None,
                grasp_xyz_m=None,
                safe_top_reference_xyz_m=None,
                pregrasp_xyz_m=None,
                grasp_yaw_rad=None,
                table_clearance_m=None,
                jaw_clearance_m=None,
                refinement_shift_m=None,
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_grasp_geometry",
                missing_evidence=tuple(fresh_missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=entity_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Acquire fresh calibrated RGB-D observations in the decision clock domain.",
                ),
                metrics=fresh_metrics,
            )

        self._verify_registered_depths(rec, active_cams)

        # Resolve 3D seed: explicit, bound entity, or verified/region-backed Pillar 1 ObjectState3D at rec.cursor!
        raw_seed: tuple[float, float, float] | None = seed_world_xyz_m
        if raw_seed is None:
            if entity_id not in rec.snapshot.bound_entities:
                snap_rec = self.store.snapshot_at(rec.cursor)
                st_p1 = (
                    snap_rec.entity_states_3d.get(entity_id)
                    if snap_rec is not None and snap_rec.entity_states_3d
                    else None
                )
                p1_vis = getattr(st_p1, "visibility", "unknown") if st_p1 is not None else "unknown"
                p1_mem_ok = (
                    use_merged_region_memory
                    and st_p1 is not None
                    and p1_vis == "occluded"
                    and hasattr(st_p1, "obb")
                    and self.find_merged_region_memory_for_point(
                        st_p1.obb.center_xyz_m,
                        target_cursor=rec.cursor,
                        live_views=rec.views,
                    )
                    is not None
                )
                if (
                    st_p1 is not None
                    and (p1_vis in ("verified", "partial") or p1_mem_ok)
                    and hasattr(st_p1, "obb")
                ):
                    raw_seed = tuple(float(v) for v in st_p1.obb.center_xyz_m)
                elif st_p1 is not None and hasattr(st_p1, "obb"):
                    c_occ = tuple(float(v) for v in st_p1.obb.center_xyz_m)
                    hint_xyz = (c_occ[0], c_occ[1], c_occ[2] + 0.22)
                    return GraspGeometryVerdict(
                        decision="unknown",
                        entity_id=entity_id,
                        entity_geometry=None,
                        grasp_xyz_m=None,
                        safe_top_reference_xyz_m=None,
                        pregrasp_xyz_m=None,
                        grasp_yaw_rad=None,
                        table_clearance_m=None,
                        jaw_clearance_m=None,
                        refinement_shift_m=None,
                        approach_clearance=None,
                        scene_cursor=rec.cursor,
                        supporting_observations=supporting,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        freshness_status=fresh_status,
                        reason=f"entity_{p1_vis}_requires_reobservation",
                        missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                        reobservation_hint=ReobservationHint(
                            missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                            target_entity_id=entity_id,
                            region_id=None,
                            recommended_camera_role="wrist",
                            recommended_camera_id=self._select_mobile_camera_id(rec),
                            recommended_viewpoint_xyz_m=hint_xyz,
                            reason=f"Entity '{entity_id}' is currently {p1_vis}; acquire an unoccluded calibrated view.",
                        ),
                        metrics=fresh_metrics,
                    )
                else:
                    return GraspGeometryVerdict(
                        decision="unknown",
                        entity_id=entity_id,
                        entity_geometry=None,
                        grasp_xyz_m=None,
                        safe_top_reference_xyz_m=None,
                        pregrasp_xyz_m=None,
                        grasp_yaw_rad=None,
                        table_clearance_m=None,
                        jaw_clearance_m=None,
                        refinement_shift_m=None,
                        approach_clearance=None,
                        scene_cursor=rec.cursor,
                        supporting_observations=supporting,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        freshness_status=fresh_status,
                        reason="entity_not_bound_and_no_seed_provided",
                        missing_evidence=(f"entity_binding:{entity_id}",),
                        metrics=fresh_metrics,
                    )
            else:
                b_status, b_reason, _, _, b_xyz, b_metrics = self._evaluate_bound_entity(rec, entity_id)
                if b_status != "stationary" or b_xyz is None:
                    bound = rec.snapshot.bound_entities[entity_id]
                    if (
                        use_merged_region_memory
                        and b_status in ("occluded", "out_of_fov", "unknown")
                        and self.find_merged_region_memory_for_point(
                            bound.world_xyz_m,
                            target_cursor=rec.cursor,
                            live_views=rec.views,
                        )
                        is not None
                    ):
                        raw_seed = tuple(float(v) for v in bound.world_xyz_m)
                    else:
                        hint_xyz = (bound.world_xyz_m[0], bound.world_xyz_m[1], bound.world_xyz_m[2] + 0.22)
                        return GraspGeometryVerdict(
                            decision="unknown",
                            entity_id=entity_id,
                            entity_geometry=None,
                            grasp_xyz_m=None,
                            safe_top_reference_xyz_m=None,
                            pregrasp_xyz_m=None,
                            grasp_yaw_rad=None,
                            table_clearance_m=None,
                            jaw_clearance_m=None,
                            refinement_shift_m=None,
                            approach_clearance=None,
                            scene_cursor=rec.cursor,
                            supporting_observations=supporting,
                            decision_ns=decision_ns,
                            decision_clock_id=decision_clock_id,
                            freshness_status=fresh_status,
                            reason=f"bound_entity_not_confirmed_stationary:{b_status}:{b_reason}",
                            missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                            reobservation_hint=ReobservationHint(
                                missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                                target_entity_id=entity_id,
                                region_id=None,
                                recommended_camera_role="mobile",
                                recommended_camera_id=self._select_mobile_camera_id(rec),
                                recommended_viewpoint_xyz_m=hint_xyz,
                                reason="Re-observe target entity surface before synthesizing grasp geometry.",
                            ),
                            metrics={**fresh_metrics, **b_metrics},
                        )
                else:
                    raw_seed = b_xyz

        # Resolve Pillar 1 entity OBB / local support plane Z without inheriting a lower global countertop
        ctx = self._resolve_pillar1_entity_and_support(
            rec,
            entity_id,
            raw_seed,
            cursor_supplied=bool(cursor is not None or ephemeral_fallback_metrics),
            explicit_entity_obb=entity_obb,
            explicit_support_plane_z_m=support_plane_z_m,
        )
        support_z = float(ctx["support_z"])

        recon_views, merged_reg_id = self.augment_views_with_region_memory(
            list(rec.views.values()),
            raw_seed,
            target_cursor=rec.cursor,
            live_views=rec.views,
            use_merged_region_memory=use_merged_region_memory,
        )
        eff_robot_caps = self._resolve_effective_robot_capsules(robot_link_capsules_world)
        pitch = 0.003
        if _precomputed_geom is not None:
            geom, (zmax, obs, entity_mask, gx0, gy0) = _precomputed_geom
        else:
            geom, (zmax, obs, entity_mask, gx0, gy0) = reconstruct_entity_geometry_from_rgbd(
                recon_views,
                entity_id=entity_id,
                seed_world_xyz_m=raw_seed,
                support_plane_z_m=support_z,
                search_radius_m=0.14,
                pitch_m=pitch,
                entity_mask_by_camera=entity_mask_by_camera,
                entity_obb=ctx["entity_obb"],
                exclude_obbs=ctx["exclude_obbs"],
                robot_link_capsules_world=eff_robot_caps or None,
            )
        if geom is None:
            return GraspGeometryVerdict(
                decision="unknown",
                entity_id=entity_id,
                entity_geometry=None,
                grasp_xyz_m=None,
                safe_top_reference_xyz_m=None,
                pregrasp_xyz_m=None,
                grasp_yaw_rad=None,
                table_clearance_m=None,
                jaw_clearance_m=None,
                refinement_shift_m=None,
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="entity_3d_geometry_not_reconstructible",
                missing_evidence=(f"entity_3d_depth:{entity_id}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"entity_3d_depth:{entity_id}",),
                    target_entity_id=entity_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(raw_seed[0], raw_seed[1], raw_seed[2] + 0.22),
                    reason="Inspect target entity overhead to reconstruct its 3D grasp surface.",
                ),
                metrics=fresh_metrics,
            )

        top_cx, top_cy, top_z = geom.top_centroid_xyz_m
        # Guarantee safe Z strictly above support plane to prevent tabletop collisions!
        safe_grasp_z = max(top_z - grasp_depth_below_top_m, support_z + min_support_clearance_m)
        table_clearance_m = safe_grasp_z - support_z
        parallax_applied = False
        grasp_cx, grasp_cy = float(top_cx), float(top_cy)
        if parallax_correction and geom.parallax_corrected:
            shaft_xy = _shaft_xy_at_z(geom, safe_grasp_z)
            if shaft_xy is not None:
                grasp_cx, grasp_cy = float(shaft_xy[0]), float(shaft_xy[1])
                parallax_applied = True
        grasp_xyz = (grasp_cx, grasp_cy, float(safe_grasp_z))
        safe_top_ref_xyz = (grasp_cx, grasp_cy, float(safe_grasp_z + grasp_depth_below_top_m))
        pregrasp_xyz = (grasp_cx, grasp_cy, float(top_z + approach_height_m))
        refinement_shift_m = float(np.linalg.norm(np.asarray(grasp_xyz) - np.asarray(raw_seed)))
        shaft_metrics = {
            "parallax_corrected": bool(parallax_applied),
            "base_contact_xy_m": list(geom.base_contact_xy_m) if geom.base_contact_xy_m is not None else None,
            "standing_axis_xyz": list(geom.standing_axis_xyz) if geom.standing_axis_xyz is not None else None,
            **ephemeral_fallback_metrics,
        }

        # Optional advisory coarse reach annotation (NEVER censors pure-geometry grasp candidates;
        # downstream URDF-owning IK solvers perform exact reachability filtering).
        reach_mode_val = "vertical_center"
        reach_info_metrics: dict[str, Any] = {}
        if base_xy_m is not None and r_vertical_max_m is not None:
            bx_g, by_g = float(base_xy_m[0]), float(base_xy_m[1])
            r_vmax_g = max(0.05, float(r_vertical_max_m))
            max_tilt_g = max(0.0, min(math.radians(60.0), float(max_approach_tilt_rad)))
            eff_wrist_g = max(float(finger_pad_length_m) + 0.055, float(wrist_to_tcp_m))
            r_target_g = float(math.hypot(grasp_cx - bx_g, grasp_cy - by_g))
            within_coarse = r_target_g <= r_vmax_g + 1e-4
            reach_info_metrics = {
                "base_xy_m": [round(bx_g, 5), round(by_g, 5)],
                "r_vertical_max_m": round(r_vmax_g, 5),
                "max_approach_tilt_rad": round(max_tilt_g, 5),
                "entity_radial_distance_m": round(r_target_g, 5),
                "within_coarse_reach_envelope": bool(within_coarse),
            }
            if not within_coarse:
                extra_reach_g = eff_wrist_g * math.sin(max_tilt_g)
                if max_tilt_g > 0.01 and (r_target_g - r_vmax_g) <= extra_reach_g + 1e-4:
                    reach_mode_val = "tilted_approach"
                else:
                    reach_mode_val = "outside_coarse_reach"

        # Check physical jaw-width feasibility
        if geom.minor_width_m > max_jaw_width_m - jaw_margin_m:
            return GraspGeometryVerdict(
                decision="blocked",
                entity_id=entity_id,
                entity_geometry=geom,
                grasp_xyz_m=grasp_xyz,
                safe_top_reference_xyz_m=safe_top_ref_xyz,
                pregrasp_xyz_m=pregrasp_xyz,
                grasp_yaw_rad=None,
                table_clearance_m=float(table_clearance_m),
                jaw_clearance_m=0.0,
                refinement_shift_m=refinement_shift_m,
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="object_minor_width_exceeds_max_jaw_width",
                metrics={
                    **fresh_metrics,
                    **shaft_metrics,
                    "minor_width_m": geom.minor_width_m,
                    "max_jaw_width_m": max_jaw_width_m,
                },
                base_contact_xy_m=geom.base_contact_xy_m,
                standing_axis_xyz=geom.standing_axis_xyz,
                parallax_corrected=bool(parallax_applied),
            )

        # Evaluate lateral jaw-finger clearance against surrounding non-entity obstacles.
        # Floor at `support_z + 0.008` to match `reconstruct_entity_geometry_from_rgbd`'s
        # `entity_mask` threshold (`support_plane_z_m + 0.008`) so a flat object's own lower
        # bevel/skirt (<= 8 mm) or tabletop depth ripple never self-blocks lateral jaw clearance.
        non_entity_obs = obs & (~entity_mask) & (zmax > max(safe_grasp_z - 0.010, support_z + 0.008))
        obs_ix, obs_iy = np.where(non_entity_obs)
        obs_xy = (
            np.column_stack([gx0 + (obs_ix + 0.5) * pitch, gy0 + (obs_iy + 0.5) * pitch])
            if len(obs_ix) > 0
            else np.zeros((0, 2), dtype=np.float64)
        )
        candidate_yaws = [
            float(geom.principal_axis_yaw_rad + 0.5 * np.pi),
            0.0,
            float(0.25 * np.pi),
            float(0.5 * np.pi),
            float(0.75 * np.pi),
        ]
        pad_offset = 0.5 * geom.minor_width_m + 0.5 * finger_thickness_m + 0.004
        best_yaw = candidate_yaws[0]
        best_jaw_clr = -1.0
        for yaw in candidate_yaws:
            dx = pad_offset * float(np.cos(yaw))
            dy = pad_offset * float(np.sin(yaw))
            p_pos = np.array([grasp_cx + dx, grasp_cy + dy], dtype=np.float64)
            p_neg = np.array([grasp_cx - dx, grasp_cy - dy], dtype=np.float64)
            if len(obs_xy) > 0:
                d_pos = float(np.min(np.linalg.norm(obs_xy - p_pos, axis=1))) - 0.5 * finger_thickness_m
                d_neg = float(np.min(np.linalg.norm(obs_xy - p_neg, axis=1))) - 0.5 * finger_thickness_m
                clr = min(d_pos, d_neg)
            else:
                clr = 0.10
            if clr > best_jaw_clr:
                best_jaw_clr = clr
                best_yaw = yaw

        if best_jaw_clr < 0.004:
            return GraspGeometryVerdict(
                decision="blocked",
                entity_id=entity_id,
                entity_geometry=geom,
                grasp_xyz_m=grasp_xyz,
                safe_top_reference_xyz_m=safe_top_ref_xyz,
                pregrasp_xyz_m=pregrasp_xyz,
                grasp_yaw_rad=best_yaw,
                table_clearance_m=float(table_clearance_m),
                jaw_clearance_m=float(best_jaw_clr),
                refinement_shift_m=refinement_shift_m,
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="lateral_jaw_clearance_blocked_by_neighboring_obstacle",
                metrics={**fresh_metrics, **shaft_metrics, "best_jaw_clearance_m": float(best_jaw_clr)},
                base_contact_xy_m=geom.base_contact_xy_m,
                standing_axis_xyz=geom.standing_axis_xyz,
                parallax_corrected=bool(parallax_applied),
            )

        # Certify vertical approach corridor from pregrasp down to above object top surface
        approach_end = (grasp_cx, grasp_cy, float(top_z + 0.020))
        approach = self.assess_approach_clearance(
            pregrasp_xyz,
            approach_end,
            cursor=rec.cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            corridor_radius_m=corridor_radius_m,
            step_m=0.020,
            safety_margin_m=0.015,
            robot_link_capsules_world=eff_robot_caps,
        )
        if approach.decision == "blocked":
            return GraspGeometryVerdict(
                decision="blocked",
                entity_id=entity_id,
                entity_geometry=geom,
                grasp_xyz_m=grasp_xyz,
                safe_top_reference_xyz_m=safe_top_ref_xyz,
                pregrasp_xyz_m=pregrasp_xyz,
                grasp_yaw_rad=best_yaw,
                table_clearance_m=float(table_clearance_m),
                jaw_clearance_m=float(best_jaw_clr),
                refinement_shift_m=refinement_shift_m,
                approach_clearance=approach,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="vertical_approach_corridor_blocked",
                metrics={**fresh_metrics, **shaft_metrics, "approach_max_safe_m": approach.max_safe_distance_m},
                base_contact_xy_m=geom.base_contact_xy_m,
                standing_axis_xyz=geom.standing_axis_xyz,
                parallax_corrected=bool(parallax_applied),
            )
        if approach.decision != "clear":
            return GraspGeometryVerdict(
                decision="unknown",
                entity_id=entity_id,
                entity_geometry=geom,
                grasp_xyz_m=grasp_xyz,
                safe_top_reference_xyz_m=safe_top_ref_xyz,
                pregrasp_xyz_m=pregrasp_xyz,
                grasp_yaw_rad=best_yaw,
                table_clearance_m=float(table_clearance_m),
                jaw_clearance_m=float(best_jaw_clr),
                refinement_shift_m=refinement_shift_m,
                approach_clearance=approach,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="vertical_approach_corridor_unobserved",
                missing_evidence=("approach_corridor_depth",),
                reobservation_hint=approach.reobservation_hint,
                metrics={
                    **fresh_metrics,
                    **shaft_metrics,
                    "excluded_robot_capsule_hit_count": int(approach.metrics.get("excluded_robot_capsule_hit_count", 0)),
                    "self_robot_occluded_sample_count": int(approach.metrics.get("self_robot_occluded_sample_count", 0)),
                },
                base_contact_xy_m=geom.base_contact_xy_m,
                standing_axis_xyz=geom.standing_axis_xyz,
                parallax_corrected=bool(parallax_applied),
            )

        return GraspGeometryVerdict(
            decision="ready",
            entity_id=entity_id,
            entity_geometry=geom,
            grasp_xyz_m=grasp_xyz,
            safe_top_reference_xyz_m=safe_top_ref_xyz,
            pregrasp_xyz_m=pregrasp_xyz,
            grasp_yaw_rad=best_yaw,
            table_clearance_m=float(table_clearance_m),
            jaw_clearance_m=float(best_jaw_clr),
            refinement_shift_m=refinement_shift_m,
            approach_clearance=approach,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="3d_grasp_geometry_and_approach_corridor_certified",
            metrics={
                **fresh_metrics,
                **shaft_metrics,
                **reach_info_metrics,
                "height_m": geom.height_m,
                "minor_width_m": geom.minor_width_m,
                "major_length_m": geom.major_length_m,
                "table_clearance_m": float(table_clearance_m),
                "jaw_clearance_m": float(best_jaw_clr),
                "refinement_shift_m": refinement_shift_m,
                "reach_mode": reach_mode_val,
                "support_clearance_m": round(float(table_clearance_m), 5),
            },
            top_surface_z_m=max(round(float(top_z), 6), float(safe_grasp_z)),
            pinch_z_m=float(safe_grasp_z),
            grasp_depth_below_top_m=round(
                max(0.0, max(round(float(top_z), 6), float(safe_grasp_z)) - float(safe_grasp_z)),
                6,
            ),
            base_contact_xy_m=geom.base_contact_xy_m,
            standing_axis_xyz=geom.standing_axis_xyz,
            parallax_corrected=bool(parallax_applied),
            reach_mode=reach_mode_val,
            support_clearance_m=round(float(table_clearance_m), 5),
        )

