"""Multi-station regional observation merging and overhead RGB-to-tabletop XY refinement."""

from __future__ import annotations

from dataclasses import asdict, replace as _dc_replace
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as _ScipyRotation

from evidencescene.spatial_runtime.types import (
    RGBDFrameInput,
    _coerce_rectified_frame,
    _normalize_se3,
)
from evidencescene.spatial_state import (
    GeometryRef,
    PoseBundleItem,
    RevisionConflict,
    SceneCursor,
    _UNSET,
)
from evidencescene.volumetric import (
    CalibratedViewAdapter,
    EntityMaskHint2D,
    OrientedBox3D,
    build_volumetric_entity_graph,
    normalize_world_capsules,
)


class RegionOpsMixin:
    """Mixin for close-up region observation merging and overhead RGB entity refinement."""

    def merge_region_observation(
        self,
        region_id: str,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        evaluator: Any | None = None,
        robot_state: Any | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        replace: bool = False,
        max_age_revisions: int | None = None,
        mask_hints: Sequence[EntityMaskHint2D] = (),
        update_entity_graph: bool = True,
        update_clearance_field: bool = True,
        unmerge_crowded_clusters: bool = True,
        plane_z_m: float | None = None,
        dedup_radius_m: float = 0.045,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fuse close-up/wrist calibrated RGB-D or RGB-only frames into persistent interior memory for ``region_id``.

        - For calibrated RGB-D frames: fuses interior heightfields, views, 3D entities, and non-robot
          clearance voxels into ``RegionInteriorMemory3D`` & ``VolumetricClearanceField``.
        - For calibrated RGB-only frames (all-zero/missing ``depth_m`` + ``mask_hints``): projects 2D
          masks onto ``plane_z_m`` (defaulting to receptacle ``floor_z_m``) via calibrated ray-plane
          intersection with explicit provenance ``depth_source="calibrated_rgb_ray_plane"`` and
          ``fabricated_depth=False`` (NEVER injecting synthetic depth into voxels or heightfields!).
        - Applies label-agnostic cross-camera 3D cavity deduplication (``<= dedup_radius_m``, default 4.5 cm).
        """
        from dataclasses import replace as _dc_replace
        from evidencescene.spatial_relations import CalibratedCameraObservation, _points_in_polygon_and_edge_dist
        from evidencescene.volumetric.entity_graph import (
            HeightDistribution3D,
            ObjectState3D,
            OrientedBox3D,
            deduplicate_cavity_entities_3d,
            project_rgb_mask_to_plane,
        )

        if not frames:
            raise ValueError("merge_region_observation requires at least one calibrated frame")
        rid = str(region_id)
        coerced_frames = [_coerce_rectified_frame(fr) for fr in frames]
        ev = evaluator if evaluator is not None else self.create_relation_evaluator()

        with self._lock:
            base_head = self._store.snapshot()
            if expected_cursor is not None:
                self._require_cursor(base_head, expected_cursor)
            receptacle = ev.get_receptacle(rid, snapshot=base_head)
            if receptacle is None:
                return {
                    "ok": False,
                    "status": "unknown_region",
                    "cursor": self._cursor_dict(base_head.cursor),
                    "region_id": rid,
                    "visible_cavity_fraction": 0.0,
                    "observed_cells": 0,
                    "total_cells": 0,
                    "merged_voxel_count": 0,
                    "interior_entity_ids": [],
                    "observation_revision": None,
                    "replaced": bool(replace),
                    "depth_source": "none",
                    "fabricated_depth": False,
                    "rgb_only_frame_count": 0,
                    "rgb_ray_plane_entity_ids": [],
                    "deduplicated_count": 0,
                    "reason": f"region_or_receptacle_not_registered:{rid}",
                }
            eff_clock = str(clock_id or self._last_clock_id)
            eff_ns = int(observation_ns) if observation_ns is not None else self._last_obs_ns
            geom_epoch = self._geom_epoch
            min_next_entity_seq = int(self._next_entity_seq)

        norm_robot_capsules, _, _ = self._resolve_ingest_robot_inputs(
            robot_state,
            robot_link_capsules_world,
            None,
            None,
            bundle_clock_id=eff_clock,
            bundle_observation_ns=eff_ns,
        )

        in_x0, in_x1, in_y0, in_y1 = receptacle.interior_bounds_xy_m
        floor_z = float(receptacle.floor_z_m)
        rim_z = float(receptacle.rim_z_m)
        z_lo = floor_z - 0.025
        z_hi = max(rim_z + 0.14, floor_z + 0.22)
        eff_plane_z = float(plane_z_m) if plane_z_m is not None else floor_z

        views_by_cam: dict[str, CalibratedCameraObservation] = {}
        vol_views: list[CalibratedViewAdapter] = []
        rgb_only_frames_by_cam: dict[str, tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = {}
        interior_pts_chunks: list[np.ndarray] = []

        for fr in coerced_frames:
            rgb_u8 = np.asarray(fr.rgb_u8, dtype=np.uint8)
            depth_f32 = np.asarray(fr.depth_m, dtype=np.float32)
            K = np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
            T = _normalize_se3(fr.world_from_camera_4x4)
            mount_norm = str(fr.mount).strip().lower()
            is_wrist = mount_norm in ("wrist", "eye_in_hand", "hand", "mobile_wrist", "tool_facing")
            raw_min_d = float(getattr(fr, "min_depth_m", 0.03))
            raw_max_d = float(getattr(fr, "max_depth_m", 4.00))
            cam_min_d = max(0.025, min(raw_min_d, 0.05)) if is_wrist else max(0.03, raw_min_d)
            cam_max_d = min(raw_max_d, 1.20) if is_wrist else raw_max_d
            vm_b = np.asarray(fr.valid_mask, dtype=np.bool_) if fr.valid_mask is not None else None
            em_b = np.asarray(fr.exclude_mask, dtype=np.bool_) if fr.exclude_mask is not None else None

            # Check whether frame carries valid metric depth or is RGB-only (all-zero/invalid depth_m)
            st = 1 if max(depth_f32.shape[:2]) <= 240 else 2
            d_sub = depth_f32[::st, ::st].astype(np.float64, copy=False)
            val = np.isfinite(d_sub) & (d_sub >= cam_min_d) & (d_sub <= cam_max_d)
            if vm_b is not None:
                val &= vm_b[::st, ::st]
            if em_b is not None:
                val &= ~em_b[::st, ::st]
            vs, us = np.nonzero(val)
            if len(vs) == 0:
                rgb_only_frames_by_cam[str(fr.camera_id)] = (fr, K, T, rgb_u8)
                continue

            qx, qy, qz, qw = _ScipyRotation.from_matrix(T[:3, :3]).as_quat()
            views_by_cam[str(fr.camera_id)] = CalibratedCameraObservation(
                camera_id=str(fr.camera_id),
                observation_id=f"region_merge_{rid}_{eff_ns}_{fr.camera_id}",
                rgb=rgb_u8,
                depth_m=depth_f32,
                intrinsics_matrix=K,
                camera_position_m=(float(T[0, 3]), float(T[1, 3]), float(T[2, 3])),
                camera_quaternion_wxyz=(float(qw), float(qx), float(qy), float(qz)),
                sensor_clock_id=eff_clock,
                observation_ns=eff_ns,
                camera_convention="opencv",
                min_depth_m=cam_min_d,
                max_depth_m=cam_max_d,
                valid_mask=vm_b,
                exclude_mask=em_b,
                camera_role=str(fr.mount),
                far_plane_is_free_space=bool(getattr(fr, "far_plane_is_free_space", False)),
            )
            vol_views.append(
                CalibratedViewAdapter(
                    camera_id=str(fr.camera_id),
                    rgb_u8=rgb_u8,
                    depth_m=depth_f32,
                    intrinsics_3x3=K,
                    world_from_camera_4x4=T,
                    min_depth_m=cam_min_d,
                    max_depth_m=cam_max_d,
                    valid_mask=vm_b,
                    exclude_mask=em_b,
                    camera_role=str(fr.mount),
                    far_plane_is_free_space=bool(getattr(fr, "far_plane_is_free_space", False)),
                )
            )
            zs = d_sub[vs, us]
            xc = (us.astype(np.float64) * st - K[0, 2]) * zs / K[0, 0]
            yc = (vs.astype(np.float64) * st - K[1, 2]) * zs / K[1, 1]
            pts_w = np.column_stack((xc, yc, zs)) @ T[:3, :3].T + T[:3, 3]
            in_cav = (
                (pts_w[:, 0] >= in_x0)
                & (pts_w[:, 0] <= in_x1)
                & (pts_w[:, 1] >= in_y0)
                & (pts_w[:, 1] <= in_y1)
                & (pts_w[:, 2] >= z_lo)
                & (pts_w[:, 2] <= z_hi)
            )
            if np.any(in_cav):
                interior_pts_chunks.append(pts_w[in_cav])

        interior_pts = (
            np.vstack(interior_pts_chunks)
            if interior_pts_chunks
            else np.empty((0, 3), dtype=np.float64)
        )

        # Calibrated RGB-only ray-plane projection (zero fabricated depth!)
        rgb_plane_states: dict[str, ObjectState3D] = {}
        rgb_seq_offset = 0
        if rgb_only_frames_by_cam and mask_hints:
            next_cur_rgb = SceneCursor(
                base_head.cursor.scene_id,
                base_head.cursor.epoch,
                base_head.cursor.revision + 1,
            )
            for mh in mask_hints:
                mh_cid = str(mh.get("camera_id") if isinstance(mh, Mapping) else getattr(mh, "camera_id", ""))
                if not mh_cid and len(rgb_only_frames_by_cam) == 1:
                    mh_cid = next(iter(rgb_only_frames_by_cam.keys()))
                if mh_cid not in rgb_only_frames_by_cam:
                    continue
                _, K_r, T_r, rgb_r = rgb_only_frames_by_cam[mh_cid]
                m_mask = mh.get("mask_bool_hw") if isinstance(mh, Mapping) else getattr(mh, "mask_bool_hw", None)
                m_bbox = mh.get("bbox_xyxy") if isinstance(mh, Mapping) else getattr(mh, "bbox_xyxy", None)
                m_eid_hint = mh.get("entity_id_hint") if isinstance(mh, Mapping) else getattr(mh, "entity_id_hint", None)
                proj = project_rgb_mask_to_plane(
                    K_r,
                    T_r,
                    eff_plane_z,
                    mask_bool_hw=m_mask,
                    bbox_xyxy=m_bbox,
                    rgb_u8=rgb_r,
                )
                if not proj.get("valid", False):
                    continue
                px_w, py_w = proj["center_xy_m"]
                if receptacle.interior_polygon_xy_m is not None and len(receptacle.interior_polygon_xy_m) >= 3:
                    in_p, ed_p = _points_in_polygon_and_edge_dist(
                        np.array([[px_w, py_w]], dtype=np.float64),
                        receptacle.interior_polygon_xy_m,
                    )
                    if not (bool(in_p[0]) or float(ed_p[0]) <= 0.012):
                        continue
                else:
                    if not ((in_x0 - 0.010) <= px_w <= (in_x1 + 0.010) and (in_y0 - 0.010) <= py_w <= (in_y1 + 0.010)):
                        continue
                cand_eid = str(m_eid_hint).strip() if m_eid_hint is not None and str(m_eid_hint).strip() else ""
                if not cand_eid or cand_eid in rgb_plane_states:
                    cand_eid = f"ent_{min_next_entity_seq + rgb_seq_offset:04d}"
                    while cand_eid in rgb_plane_states:
                        rgb_seq_offset += 1
                        cand_eid = f"ent_{min_next_entity_seq + rgb_seq_offset:04d}"
                    rgb_seq_offset += 1
                dx_p, dy_p = proj["extents_xy_m"]
                yaw_p = float(proj["yaw_rad"])
                cy_r, sy_r = math.cos(yaw_p), math.sin(yaw_p)
                rot_3x3 = (
                    (cy_r, -sy_r, 0.0),
                    (sy_r, cy_r, 0.0),
                    (0.0, 0.0, 1.0),
                )
                rgb_obb = OrientedBox3D(
                    center_xyz_m=(px_w, py_w, eff_plane_z),
                    extents_xyz_m=(dx_p, dy_p, 0.0),
                    rotation_3x3=rot_3x3,
                    principal_axis_xyz=(cy_r, sy_r, 0.0),
                    up_alignment_cos=1.0,
                )
                rgb_h = HeightDistribution3D(
                    z_min_m=eff_plane_z,
                    z_p10_m=eff_plane_z,
                    z_p50_m=eff_plane_z,
                    z_p90_m=eff_plane_z,
                    z_max_m=eff_plane_z,
                    support_plane_z_m=floor_z,
                    clearance_above_support_m=round(max(0.0, eff_plane_z - floor_z), 5),
                )
                rgb_plane_states[cand_eid] = ObjectState3D(
                    entity_id=cand_eid,
                    concept_label=mh.get("concept_label") if isinstance(mh, Mapping) else mh.concept_label,
                    obb=rgb_obb,
                    height=rgb_h,
                    surface_ref=None,
                    voxel_count=0,
                    mean_lab=proj["mean_lab"],
                    lab_hist=proj["lab_hist"],
                    supported_by=(rid,),
                    contained_in=(rid,),
                    visibility="partial",
                    observing_camera_ids=(mh_cid,),
                    last_verified_cursor=next_cur_rgb,
                    provenance_sources=("calibrated_rgb_ray_plane", "merged_region_observation", f"region:{rid}"),
                    obb_extent_provenance="conservative_inferred_space",
                    obb_extent_underdetermined="assumed_plane",
                    metrics={
                        "depth_source": "calibrated_rgb_ray_plane",
                        "fabricated_depth": False,
                        "assumed_plane_z_m": round(eff_plane_z, 5),
                        "ray_plane_pixel_count": int(proj["pixel_count"]),
                        "merged_region_id": rid,
                        "entity_id_hint": str(m_eid_hint) if m_eid_hint is not None else None,
                        "support_zone": str(rid),
                    },
                    base_contact_xy_m=(px_w, py_w),
                    standing_axis_xyz=(0.0, 0.0, 1.0),
                    parallax_corrected=False,
                    support_zone=str(rid),
                )

        # Fail closed cleanly when ONLY RGB-only frames were passed with no valid mask projection (zero depth fabrication!)
        if not views_by_cam and not rgb_plane_states:
            return {
                "ok": False,
                "status": "no_valid_observation",
                "cursor": self._cursor_dict(base_head.cursor),
                "region_id": rid,
                "visible_cavity_fraction": 0.0,
                "observed_cells": 0,
                "total_cells": 0,
                "merged_voxel_count": 0,
                "interior_entity_ids": [],
                "observation_revision": None,
                "replaced": bool(replace),
                "depth_source": "calibrated_rgb_ray_plane" if rgb_only_frames_by_cam else "none",
                "fabricated_depth": False,
                "rgb_only_frame_count": len(rgb_only_frames_by_cam),
                "rgb_ray_plane_entity_ids": [],
                "deduplicated_count": 0,
                "reason": "rgb_only_frame_missing_valid_mask_or_plane_projection",
            }

        with self._mapping_lock:
            merged_vox_cnt = 0
            clearance_ref: GeometryRef | object = _UNSET
            if update_clearance_field and vol_views:
                cf_ver, merged_vox_cnt = self._clearance_field.integrate_region_points(
                    rid,
                    interior_pts,
                    views=vol_views,
                    carve_region=True,
                    replace=bool(replace),
                    robot_link_capsules_world=norm_robot_capsules or None,
                )
                clearance_ref = GeometryRef("clearance-field", geom_epoch, cf_ver)

            interior_states_tagged: dict[str, Any] = {}
            existing_interior_ids: set[str] = set()
            dedup_merges: list[dict[str, Any]] = []
            if update_entity_graph:
                cav_dx = max(1e-3, in_x1 - in_x0)
                cav_dy = max(1e-3, in_y1 - in_y0)
                existing_interior: dict[str, Any] = {}
                for peid, pst in base_head.entity_states_3d.items():
                    if not hasattr(pst, "obb") or pst.obb is None:
                        continue
                    if str(peid) == (receptacle.source_entity_id or ""):
                        continue
                    pc = pst.obb.center_xyz_m
                    ext_p = pst.obb.extents_array()
                    # Exclude container walls / shell clusters spanning the bin exterior
                    if max(float(ext_p[0]), float(ext_p[1])) >= 0.72 * max(cav_dx, cav_dy):
                        continue
                    if (
                        (in_x0 + 0.002) <= pc[0] <= (in_x1 - 0.002)
                        and (in_y0 + 0.002) <= pc[1] <= (in_y1 - 0.002)
                        and (floor_z - 0.01) <= pc[2] <= (rim_z + 0.12)
                    ):
                        existing_interior[str(peid)] = pst
                        existing_interior_ids.add(str(peid))

                if vol_views:
                    depth_cam_set = {v.camera_id for v in vol_views}
                    depth_masks = [
                        m
                        for m in (mask_hints or ())
                        if str(m.get("camera_id") if isinstance(m, Mapping) else getattr(m, "camera_id", "")) in depth_cam_set
                    ]
                    next_cur = SceneCursor(
                        base_head.cursor.scene_id,
                        base_head.cursor.epoch,
                        base_head.cursor.revision + 1,
                    )
                    roi_cav = ((in_x0, in_x1), (in_y0, in_y1), (z_lo, z_hi))
                    vol_res = build_volumetric_entity_graph(
                        vol_views,
                        mask_hints=depth_masks,
                        support_plane_z_m=floor_z,
                        prev_states=None if replace else (existing_interior or None),
                        cursor=next_cur,
                        voxel_size_m=0.006,
                        stride=1,
                        min_cluster_points=10,
                        max_entities=16,
                        min_next_entity_seq=min_next_entity_seq,
                        roi_bounds_m=roi_cav,
                        clustering_mode="hybrid" if depth_masks else "mask_free",
                        robot_link_capsules_world=norm_robot_capsules or None,
                        unmerge_crowded_clusters="always" if bool(unmerge_crowded_clusters) else "off",
                        receptacle_bounds_xy=(receptacle.interior_bounds_xy_m,),
                    )
                    for ieid, ist in vol_res.entity_states_3d.items():
                        if getattr(ist, "visibility", "unknown") not in ("verified", "partial"):
                            continue
                        new_contained = tuple(sorted(set((*ist.contained_in, rid))))
                        new_prov = tuple(dict.fromkeys((*ist.provenance_sources, "merged_region_observation", f"region:{rid}")))
                        new_metrics = {**dict(ist.metrics), "merged_region_id": rid, "support_zone": str(rid)}
                        interior_states_tagged[str(ieid)] = _dc_replace(
                            ist,
                            contained_in=new_contained,
                            provenance_sources=new_prov,
                            metrics=new_metrics,
                            support_zone=str(rid),
                        )
                elif not replace:
                    # RGB-only merge preserves existing verified interior entities and deduplicates against them!
                    interior_states_tagged.update(existing_interior)

                # Merge RGB-only ray-plane detections & run label-agnostic cross-camera 3D cavity deduplication
                for reid, rst in rgb_plane_states.items():
                    if reid not in interior_states_tagged:
                        interior_states_tagged[reid] = rst
                    else:
                        alt_id = f"{reid}_rgb"
                        interior_states_tagged[alt_id] = _dc_replace(rst, entity_id=alt_id)

                if len(interior_states_tagged) > 1 and float(dedup_radius_m) > 0.0:
                    interior_states_tagged, dedup_merges = deduplicate_cavity_entities_3d(
                        interior_states_tagged,
                        dedup_radius_m=float(dedup_radius_m),
                    )

            pending_robot_releases: list[tuple[str, tuple[float, float, float] | None]] = []
            with self._lock:
                cur_head = self._store.snapshot()
                if cur_head.cursor.epoch != base_head.cursor.epoch:
                    self._concurrency_counters["revision_conflicts"] += 1
                    raise RevisionConflict("Scene reset during merge_region_observation", cursor=cur_head.cursor)
                if expected_cursor is not None:
                    self._require_cursor(cur_head, expected_cursor)

                states_commit: dict[str, Any] | None = None
                if update_entity_graph:
                    merged_states = dict(cur_head.entity_states_3d)
                    for old_ieid in existing_interior_ids:
                        if old_ieid not in interior_states_tagged:
                            merged_states.pop(old_ieid, None)
                    merged_states.update(interior_states_tagged)
                    states_commit = merged_states
                    self._advance_entity_seq_locked(interior_states_tagged.keys())

                rs_delta: dict[str, Any] | None = None
                rs_lc: dict[str, Any] | None = None
                rs_tr: dict[str, Any] | None = None
                rs_station: tuple[float, float, float] | object = _UNSET
                if robot_state is not None:
                    (
                        rs_delta,
                        rs_lc_in,
                        rs_tr,
                        rs_station,
                        merged_caps,
                        _,
                        pending_robot_releases,
                    ) = self._prepare_robot_state_commit_locked(
                        cur_head,
                        robot_state,
                        bundle_clock_id=eff_clock,
                        bundle_observation_ns=eff_ns,
                    )
                    rs_lc = rs_lc_in or None
                    self._last_robot_link_capsules_world = merged_caps

                next_cur = SceneCursor(cur_head.cursor.scene_id, cur_head.cursor.epoch, cur_head.cursor.revision + 1)
                staged_mem = None
                if views_by_cam:
                    staged_mem, vis_frac, obs_cells, total_cells = ev.record_region_interior_memory(
                        rid,
                        receptacle,
                        views_by_cam,
                        cursor=next_cur,
                        observation_ns=eff_ns,
                        replace=bool(replace),
                        max_age_revisions=max_age_revisions,
                        robot_link_capsules_world=norm_robot_capsules or None,
                        interior_entity_ids=sorted(interior_states_tagged.keys()),
                        merged_voxel_count=merged_vox_cnt,
                        _commit=False,
                    )
                else:
                    vis_frac, obs_cells, total_cells = 0.0, 0, 0

                has_mutation = (
                    (states_commit is not None)
                    or (clearance_ref is not _UNSET)
                    or (rs_delta is not None)
                    or (staged_mem is not None)
                )
                if has_mutation:
                    snap = self._store.commit_bundle(
                        cur_head.cursor,
                        entity_states_3d=states_commit,
                        replace_entity_states_3d=bool(states_commit is not None),
                        entity_lifecycles=rs_lc,
                        entity_tracks_4d=rs_tr,
                        robot_states=rs_delta,
                        station_xyyaw=rs_station,
                        clearance_field_ref=clearance_ref,
                        region_interiors=({rid: staged_mem} if staged_mem is not None else None),
                        cause="observation",
                    )
                else:
                    snap = cur_head
                obs_rev: int | None = int(staged_mem.observation_cursor.revision) if staged_mem is not None else int(snap.cursor.revision)

            # Sync 4D tracker OUTSIDE `self._lock` to preserve lock order `_mapping_lock -> _tracking_lock -> _lock`.
            if pending_robot_releases:
                with self._tracking_lock:
                    for rel_eid, rel_xyz in pending_robot_releases:
                        self._tracker_4d.notify_released(rel_eid, anchor_xyz_m=rel_xyz)
            if interior_states_tagged:
                depth_backed_for_tracker = {
                    k: v
                    for k, v in interior_states_tagged.items()
                    if str(v.metrics.get("depth_source", "")) != "calibrated_rgb_ray_plane"
                }
                if depth_backed_for_tracker:
                    with self._tracking_lock:
                        self._tracker_4d.sync_from_entity_states(
                            depth_backed_for_tracker,
                            support_plane_z_m=floor_z,
                        )

        if views_by_cam and rgb_plane_states:
            d_source = "hybrid_rgbd_and_rgb_ray_plane"
        elif rgb_plane_states:
            d_source = "calibrated_rgb_ray_plane"
        else:
            d_source = "rgbd"

        cavity_detections = [
            {
                "entity_id": str(eid_c),
                "center_xyz_m": [round(float(v), 5) for v in st_c.obb.center_xyz_m],
                "center_xy_m": [round(float(st_c.obb.center_xyz_m[0]), 5), round(float(st_c.obb.center_xyz_m[1]), 5)],
                "observing_camera_ids": list(st_c.observing_camera_ids),
                "depth_source": str(st_c.metrics.get("depth_source", "rgbd")),
                "fabricated_depth": False,
                "deduplicated_entity_ids": list(st_c.metrics.get("deduplicated_entity_ids", [])),
            }
            for eid_c, st_c in sorted(interior_states_tagged.items())
        ]
        rgb_surviving_ids = sorted(
            eid_c
            for eid_c, st_c in interior_states_tagged.items()
            if str(st_c.metrics.get("depth_source", "")) == "calibrated_rgb_ray_plane"
        )
        return {
            "ok": True,
            "status": "merged",
            "cursor": self._cursor_dict(snap.cursor),
            "region_id": rid,
            "visible_cavity_fraction": round(float(vis_frac), 4),
            "observed_cells": int(obs_cells),
            "total_cells": int(total_cells),
            "merged_voxel_count": int(merged_vox_cnt),
            "interior_entity_ids": sorted(interior_states_tagged.keys()),
            "observation_revision": obs_rev,
            "replaced": bool(replace),
            "depth_source": d_source,
            "fabricated_depth": False,
            "assumed_plane_z_m": round(eff_plane_z, 5) if rgb_plane_states else None,
            "rgb_only_frame_count": len(rgb_only_frames_by_cam),
            "rgb_ray_plane_entity_ids": rgb_surviving_ids,
            "deduplicated_count": len(dedup_merges),
            "deduplicated_merges": dedup_merges,
            "cavity_detections": cavity_detections,
            "reason": "region_interior_merged_rgb_ray_plane" if d_source == "calibrated_rgb_ray_plane" else "region_interior_merged",
        }


    def refine_entity_xy_from_overhead_rgb(
        self,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        mask_hints: Sequence[Any] = (),
        plane_z_m: float | None = None,
        region_id: str | None = None,
        entity_id: str | None = None,
        dedup_radius_m: float = 0.045,
        evaluator: Any | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read-only calibrated RGB-only overhead ray-plane XY refinement with label-agnostic 3D cavity deduplication.

        Accepts calibrated RGB frames (including all-zero/missing ``depth_m``) and 2D ``mask_hints``,
        intersects rays with ``z = plane_z_m`` (explicit or inferred from ``entity_id`` / ``region_id`` /
        support plane), deduplicates cross-camera detections within ``dedup_radius_m`` (default 4.5 cm)
        regardless of label, and NEVER fabricates depth or mutates ``SceneStore`` / ``ClearanceField``.
        """
        ev = evaluator if evaluator is not None else self.create_relation_evaluator()

        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Queried cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            else:
                snap = head
            if snap.cursor == head.cursor:
                fallback_plane_z = self._last_support_plane_z_m
            else:
                same_epoch = [(rev, plane[0]) for (ep, rev), plane in self._support_planes_by_cursor.items()
                              if ep == snap.cursor.epoch and rev <= snap.cursor.revision]
                fallback_plane_z = max(same_epoch)[1] if same_epoch else None

        receptacle = ev.get_receptacle(str(region_id), snapshot=snap) if region_id is not None else None
        return project_rgb_instance_masks(
            frames, mask_hints=mask_hints, cursor=snap.cursor.to_dict(), region_id=region_id, entity_id=entity_id,
            states={key: st.to_dict() for key, st in snap.entity_states_3d.items()},
            receptacle=receptacle.to_dict() if receptacle else None, plane_z_m=plane_z_m,
            fallback_plane_z=fallback_plane_z, dedup_radius_m=dedup_radius_m,
        )


    def clear_region_observation(
        self,
        region_id: str,
        *,
        evaluator: Any | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Explicitly clear persisted interior memory and region clearance voxels for ``region_id``."""
        rid = str(region_id)
        ev = evaluator if evaluator is not None else self.create_relation_evaluator()
        with self._mapping_lock, self._lock:
            cur_head = self._store.snapshot()
            if expected_cursor is not None:
                self._require_cursor(cur_head, expected_cursor)
            prev_ver = self._clearance_field.version
            new_ver = self._clearance_field.clear_region_voxels(rid)
            cleared_mem = rid in cur_head.region_interiors
            if new_ver != prev_ver or cleared_mem:
                snap = self._store.commit_bundle(
                    cur_head.cursor,
                    clearance_field_ref=(
                        GeometryRef("clearance-field", self._geom_epoch, new_ver)
                        if new_ver != prev_ver
                        else _UNSET
                    ),
                    remove_region_interior_ids=(rid,) if cleared_mem else (),
                    cause="observation",
                )
            else:
                snap = cur_head
        return {
            "ok": True,
            "cursor": self._cursor_dict(snap.cursor),
            "region_id": rid,
            "cleared": bool(cleared_mem or new_ver != prev_ver),
            "reason": "region_interior_cleared" if (cleared_mem or new_ver != prev_ver) else "region_interior_already_empty",
        }



def project_rgb_instance_masks(frames, *, mask_hints, cursor, states, receptacle, plane_z_m,
                               fallback_plane_z, region_id, entity_id, dedup_radius_m):
    """Project supplied observations using one immutable, serialized scene context."""
    from evidencescene.spatial_relations import _points_in_polygon_and_edge_dist
    from evidencescene.volumetric.entity_graph import project_rgb_mask_to_plane

    if not frames:
        raise ValueError("RGB ray-plane projection requires a calibrated RGB frame")
    import cv2
    from evidencescene.primitives.calibrated_frame import _get_or_build_undistort_maps, _quat_wxyz_to_rot, normalize_distortion_coeffs
    if region_id is not None and receptacle is None:
        return {
            "decision": "unknown_region",
            "cursor": cursor,
            "entity_id": entity_id,
            "region_id": str(region_id),
            "assumed_plane_z_m": None,
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
            "refined_xy_m": None,
            "refined_xyz_m": None,
            "detections": [],
            "deduplicated_count": 0,
            "rejected_count": 0,
            "reason": f"region_or_receptacle_not_registered:{region_id}",
        }

    target_st = states.get(str(entity_id)) if entity_id is not None else None
    if plane_z_m is not None:
        eff_plane_z = float(plane_z_m)
    elif target_st is not None and (target_st.get("height") or {}).get("z_max_m") is not None:
        eff_plane_z = float(target_st["height"]["z_max_m"])
    elif receptacle is not None:
        eff_plane_z = float(receptacle.get("floor_z_m"))
    elif fallback_plane_z is None:
        return {"decision": "unknown", "cursor": cursor, "entity_id": entity_id,
                "region_id": region_id, "assumed_plane_z_m": None, "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False, "refined_xy_m": None, "refined_xyz_m": None, "detections": [],
                "deduplicated_count": 0, "rejected_count": 0, "reason": "historical_projection_plane_unavailable"}
    else:
        eff_plane_z = fallback_plane_z

    frames_by_cam = {}
    for frame in frames:
        get = frame.get if isinstance(frame, Mapping) else lambda key, default=None: getattr(frame, key, default)
        rgb = np.asarray(get("rgb_u8", get("rgb")))
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB projection requires a calibrated HxWx3 color observation")
        K = np.asarray(get("intrinsics_3x3", get("intrinsics_matrix")), dtype=float).reshape(3, 3)
        if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError("Invalid focal length or camera intrinsics")
        T = get("world_from_camera_4x4")
        if T is None:
            T = np.eye(4)
            T[:3, :3] = _quat_wxyz_to_rot(get("camera_quaternion_wxyz"))
            T[:3, 3] = get("camera_position_m")
        T = _normalize_se3(T)
        convention = get("camera_convention", "opencv")
        if convention == "opengl":
            T = T @ np.diag([1., -1., -1., 1.])
        elif convention != "opencv":
            raise ValueError("Unsupported optical frame convention")
        cid = str(get("camera_id"))
        if cid in frames_by_cam:
            raise ValueError("RGB projection requires one exposure per camera")
        maps = None
        distortion = normalize_distortion_coeffs(get("distortion_coeffs"))
        if not get("already_rectified", False) and any(distortion):
            maps = _get_or_build_undistort_maps(rgb.shape[1], rgb.shape[0], K, distortion)
            rgb = cv2.remap(rgb, maps[0], maps[1], cv2.INTER_LINEAR)
        frames_by_cam[cid] = (K, T, rgb, maps)

    raw_dets: list[dict[str, Any]] = []
    rejected_count = 0
    for idx_h, mh in enumerate(mask_hints or ()):
        mh_cid = str(mh.get("camera_id") if isinstance(mh, Mapping) else getattr(mh, "camera_id", ""))
        if not mh_cid and len(frames_by_cam) == 1:
            mh_cid = next(iter(frames_by_cam.keys()))
        if mh_cid not in frames_by_cam:
            rejected_count += 1
            continue
        K_c, T_c, rgb_c, maps = frames_by_cam[mh_cid]
        m_mask = mh.get("mask_bool_hw") if isinstance(mh, Mapping) else getattr(mh, "mask_bool_hw", None)
        m_bbox = mh.get("bbox_xyxy") if isinstance(mh, Mapping) else getattr(mh, "bbox_xyxy", None)
        m_label = mh.get("entity_id_hint") if isinstance(mh, Mapping) else getattr(mh, "entity_id_hint", None)
        m_conf = float(mh.get("confidence", 1.0) if isinstance(mh, Mapping) else getattr(mh, "confidence", 1.0))
        if m_mask is not None and np.shape(m_mask) != rgb_c.shape[:2]:
            raise ValueError("RGB mask does not match its calibrated exposure")
        if maps is not None:
            if m_mask is None and m_bbox is not None:
                x0, y0, x1, y1 = (int(round(v)) for v in m_bbox)
                m_mask = np.zeros(rgb_c.shape[:2], dtype=bool)
                m_mask[max(0,y0):max(0,y1), max(0,x0):max(0,x1)] = True
            if m_mask is not None:
                m_mask = cv2.remap(np.asarray(m_mask, np.uint8), maps[0], maps[1], cv2.INTER_NEAREST).astype(bool)
                m_bbox = None
        proj = project_rgb_mask_to_plane(
            K_c,
            T_c,
            eff_plane_z,
            mask_bool_hw=m_mask,
            bbox_xyxy=m_bbox,
            rgb_u8=rgb_c,
        )
        if not proj.get("valid", False):
            rejected_count += 1
            continue
        px, py = proj["center_xy_m"]
        if receptacle is not None:
            in_x0, in_x1, in_y0, in_y1 = receptacle.get("interior_bounds_xy_m")
            if receptacle.get("interior_polygon_xy_m") is not None and len(receptacle.get("interior_polygon_xy_m")) >= 3:
                in_p, ed_p = _points_in_polygon_and_edge_dist(
                    np.array([[px, py]], dtype=np.float64),
                    receptacle.get("interior_polygon_xy_m"),
                )
                if not (bool(in_p[0]) or float(ed_p[0]) <= 0.012):
                    rejected_count += 1
                    continue
            elif not ((in_x0 - 0.010) <= px <= (in_x1 + 0.010) and (in_y0 - 0.010) <= py <= (in_y1 + 0.010)):
                rejected_count += 1
                continue
        raw_dets.append(
            {
                "det_index": idx_h,
                "camera_id": mh_cid,
                "label": str(m_label) if m_label is not None and str(m_label).strip() else None,
                "confidence": m_conf,
                "center_xy_m": [px, py],
                "center_xyz_m": [px, py, round(eff_plane_z, 5)],
                "extents_xy_m": list(proj["extents_xy_m"]),
                "yaw_rad": proj["yaw_rad"],
                "pixel_count": int(proj["pixel_count"]),
            }
        )

    # Label-agnostic spatial deduplication across all cameras/detections (<= dedup_radius_m)
    rad = max(0.0, float(dedup_radius_m))
    raw_dets.sort(key=lambda d: (-int(d["pixel_count"]), -float(d["confidence"]), int(d["det_index"])))
    clusters: list[dict[str, Any]] = []
    dedup_count = 0
    for det in raw_dets:
        dx_d, dy_d = float(det["center_xy_m"][0]), float(det["center_xy_m"][1])
        hit_idx: int | None = None
        best_d = rad + 1e-9
        for ci, cl in enumerate(clusters):
            dist_c = math.hypot(dx_d - float(cl["center_xy_m"][0]), dy_d - float(cl["center_xy_m"][1]))
            if dist_c <= rad and dist_c < best_d:
                best_d = dist_c
                hit_idx = ci
        if hit_idx is None:
            clusters.append(
                {
                    "center_xy_m": [dx_d, dy_d],
                    "center_xyz_m": [dx_d, dy_d, round(eff_plane_z, 5)],
                    "extents_xy_m": list(det["extents_xy_m"]),
                    "yaw_rad": float(det["yaw_rad"]),
                    "pixel_count": int(det["pixel_count"]),
                    "observing_camera_ids": [det["camera_id"]],
                    "source_labels": [det["label"]] if det["label"] is not None else [],
                    "entity_id_hint": det["label"],
                    "depth_source": "calibrated_rgb_ray_plane",
                    "fabricated_depth": False,
                }
            )
        else:
            dedup_count += 1
            cl = clusters[hit_idx]
            w0 = float(max(1, int(cl["pixel_count"])))
            w1 = float(max(1, int(det["pixel_count"])))
            mx = (w0 * cl["center_xy_m"][0] + w1 * dx_d) / (w0 + w1)
            my = (w0 * cl["center_xy_m"][1] + w1 * dy_d) / (w0 + w1)
            cl["center_xy_m"] = [round(mx, 5), round(my, 5)]
            cl["center_xyz_m"] = [round(mx, 5), round(my, 5), round(eff_plane_z, 5)]
            cl["pixel_count"] = int(w0 + w1)
            if det["camera_id"] not in cl["observing_camera_ids"]:
                cl["observing_camera_ids"].append(det["camera_id"])
            if det["label"] is not None and det["label"] not in cl["source_labels"]:
                cl["source_labels"].append(det["label"])

    # Cross-link surviving detections against existing scene entities in cavity (label-agnostic <= dedup_radius_m)
    if states:
        for cl in clusters:
            cx_c, cy_c = cl["center_xy_m"]
            best_eid: str | None = None
            best_ed = rad + 1e-9
            for se_id, se_st in states.items():
                if receptacle is not None and str(se_id) == (receptacle.get("source_entity_id") or ""):
                    continue
                if not (se_st.get("obb") or {}).get("center_xyz_m"):
                    continue
                sc = se_st["obb"]["center_xyz_m"]
                ed = math.hypot(cx_c - float(sc[0]), cy_c - float(sc[1]))
                if ed <= rad and ed < best_ed:
                    best_ed = ed
                    best_eid = str(se_id)
            cl["matched_entity_id"] = best_eid

    if not clusters:
        return {
            "decision": "no_valid_projection",
            "cursor": cursor,
            "entity_id": entity_id,
            "region_id": region_id,
            "assumed_plane_z_m": round(eff_plane_z, 5),
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
            "refined_xy_m": None,
            "refined_xyz_m": None,
            "detections": [],
            "deduplicated_count": 0,
            "rejected_count": int(rejected_count),
            "reason": "no_valid_calibrated_rgb_ray_plane_projection",
        }

    # Pick best detection for requested entity_id (if supplied), else highest-evidence cluster
    chosen_det = clusters[0]
    if entity_id is not None:
        eid_s = str(entity_id)
        by_label = [c for c in clusters if eid_s in c.get("source_labels", []) or c.get("matched_entity_id") == eid_s]
        if by_label:
            chosen_det = by_label[0]
        elif target_st is not None and (target_st.get("obb") or {}).get("center_xyz_m") is not None:
            tc = target_st["obb"]["center_xyz_m"]
            chosen_det = min(
                clusters,
                key=lambda c: math.hypot(c["center_xy_m"][0] - float(tc[0]), c["center_xy_m"][1] - float(tc[1])),
            )

    return {
        "decision": "refined",
        "cursor": cursor,
        "entity_id": entity_id,
        "region_id": region_id,
        "assumed_plane_z_m": round(eff_plane_z, 5),
        "depth_source": "calibrated_rgb_ray_plane",
        "fabricated_depth": False,
        "refined_xy_m": list(chosen_det["center_xy_m"]),
        "refined_xyz_m": list(chosen_det["center_xyz_m"]),
        "detections": clusters,
        "deduplicated_count": int(dedup_count),
        "rejected_count": int(rejected_count),
        "reason": "calibrated_rgb_ray_plane_xy_refined",
    }


