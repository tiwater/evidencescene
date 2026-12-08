"""Entity lifecycle state machine, affordance anchors, projection, and local ROI change mixin."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.spatial_relations.camera import CalibratedCameraObservation
from evidencescene.spatial_relations.geometry import (
    _normalize_obb_spec,
    _normalize_station_xyyaw,
    _points_in_polygon_and_edge_dist,
    _relocation_appearance_similarity,
    _stations_close,
    build_world_heightfield,
    compute_lab_signature,
    estimate_support_plane_z,
    lab_appearance_similarity,
    reconstruct_entity_geometry_from_rgbd,
)
from evidencescene.spatial_relations.roi_projection import (
    _inspect_local_roi_view_impl,
    evaluate_local_roi_change_views,
    project_snapshot_entities,
)
from evidencescene.spatial_relations.types import (
    ActiveEntitiesProjection,
    BoundEntitySurface,
    LocalROIChangeVerdict,
    ReobservationHint,
    _PublishedRevisionRecord,
)
from evidencescene.spatial_state import (
    ENTITY_LIFECYCLE_STATES,
    EntityLifecycleRecord,
    MeasuredAffordanceAnchor,
    RevisionConflict,
    SceneCursor,
    SpatialSnapshot,
)


class LifecycleRoiMixin:
    """Mixin for versioned entity lifecycles, measured affordance anchors, and ROI projection queries."""

    def _active_camera_ids_for_record(
        self,
        rec: _PublishedRevisionRecord,
        *,
        camera_ids: Sequence[str] | None = None,
        prefer_current_station: bool = True,
    ) -> list[str]:
        """Select non-stale cameras for ``rec`` (respecting mobile-base station shifts)."""
        if camera_ids is not None:
            return [str(cid) for cid in camera_ids if str(cid) in rec.views]
        if prefer_current_station and rec.station_xyyaw is not None:
            same_station = [
                cid
                for cid in rec.views.keys()
                if cid in rec.updated_cameras
                or _stations_close(rec.camera_stations.get(cid), rec.station_xyyaw)
            ]
            if same_station:
                return same_station
        if prefer_current_station and rec.updated_cameras:
            return [cid for cid in rec.updated_cameras if cid in rec.views]
        return list(rec.views.keys())


    def register_affordance_anchor(
        self,
        anchor_id: str,
        world_xyz_m: Sequence[float],
        *,
        entity_id: str | None = None,
        kind: str = "affordance",
        cursor: SceneCursor | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MeasuredAffordanceAnchor:
        """Atomically register or update a measured 3D affordance anchor inside ``SceneStore``."""
        arr = np.asarray(world_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError("world_xyz_m must contain finite 3D coordinates")
        head = self.store.snapshot()
        cur = self._coerce_cursor(cursor) if cursor is not None else head.cursor
        anchor = MeasuredAffordanceAnchor(
            anchor_id=str(anchor_id),
            entity_id=str(entity_id) if entity_id is not None else None,
            kind=str(kind),
            world_xyz_m=(float(arr[0]), float(arr[1]), float(arr[2])),
            cursor=cur,
            metadata=dict(metadata) if metadata else {},
        )
        if head.affordance_anchors.get(anchor.anchor_id) == anchor:
            return anchor
        self.store.publish_affordance_anchors(head.cursor, {anchor.anchor_id: anchor})
        return anchor


    def set_entity_affordance_anchors(
        self,
        entity_id: str,
        anchors: Sequence[MeasuredAffordanceAnchor],
    ) -> None:
        """Atomically replace all ``SceneStore`` affordance anchors belonging to ``entity_id``."""
        head = self.store.snapshot()
        eid = str(entity_id)
        existing_for_eid = {k: v for k, v in head.affordance_anchors.items() if v.entity_id == eid}
        incoming = {anc.anchor_id: anc for anc in anchors}
        if existing_for_eid == incoming:
            return
        remove_ids = [k for k in existing_for_eid.keys() if k not in incoming]
        self.store.publish_affordance_anchors(head.cursor, incoming or None, remove_ids=remove_ids)


    def clear_affordance_anchors(self, entity_id: str | None = None) -> None:
        """Atomically clear ``SceneStore`` affordance anchors globally or for one ``entity_id``."""
        head = self.store.snapshot()
        if not head.affordance_anchors:
            return
        if entity_id is None:
            self.store.publish_affordance_anchors(head.cursor, clear=True)
            return
        eid = str(entity_id)
        remove_ids = [k for k, v in head.affordance_anchors.items() if v.entity_id == eid]
        if not remove_ids:
            return
        self.store.publish_affordance_anchors(head.cursor, remove_ids=remove_ids)


    def _commit_entity_lifecycle(
        self,
        rec: _PublishedRevisionRecord | None,
        entry: EntityLifecycleRecord,
        *,
        newly_verified: bool = False,
        cause: str = "observation",
        bound_entities: Mapping[str, BoundEntitySurface] | None = None,
        expected_cursor: SceneCursor | None = None,
    ) -> tuple[EntityLifecycleRecord, _PublishedRevisionRecord | None]:
        """Atomically publish an entity lifecycle update into `SceneStore` (single source of truth)."""
        head = self.store.snapshot()
        base_cur = self._coerce_cursor(expected_cursor) if expected_cursor is not None else head.cursor
        next_cur = SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)
        if newly_verified:
            last_cur: SceneCursor | None = next_cur
            age_rev = 0
        else:
            last_cur = entry.last_verified_cursor
            if last_cur is not None and (last_cur.scene_id != next_cur.scene_id or last_cur.epoch != next_cur.epoch):
                last_cur = None
            age_rev = max(0, int(next_cur.revision) - int(last_cur.revision)) if last_cur is not None else 0
        committed = EntityLifecycleRecord(
            entity_id=entry.entity_id,
            state=entry.state,
            world_xyz_m=entry.world_xyz_m,
            last_verified_cursor=last_cur,
            last_station_xyyaw=entry.last_station_xyyaw,
            age_revisions=age_rev,
            fov_status=entry.fov_status,
            observing_camera_id=entry.observing_camera_id,
            effector_id=entry.effector_id,
            reason=entry.reason,
            metrics=dict(entry.metrics),
        )
        # Unify semantic bind_entity IDs with anonymous Pillar 1 `obj_*` / hybrid residual `res_*` clusters
        # atomically so downstream swept_clearance / mark_entity_held / scene_delta share ONE entity ID.
        promoted_states: dict[str, Any] | None = None
        promoted_edges: tuple[Any, ...] | None = None
        eid_str = str(entry.entity_id)

        def _is_anon_cluster_id(raw_id: str) -> bool:
            for pfx in ("obj_", "res_"):
                if raw_id.startswith(pfx) and raw_id[len(pfx):].isdigit():
                    return True
            return False

        if (
            newly_verified
            and entry.world_xyz_m is not None
            and head.entity_states_3d
            and eid_str not in head.entity_states_3d
            and not _is_anon_cluster_id(eid_str)
        ):
            pt_b = np.asarray(entry.world_xyz_m, dtype=np.float64).reshape(3)
            best_anon: str | None = None
            best_gap = 0.045
            for cand_id, cand_st in head.entity_states_3d.items():
                cid_s = str(cand_id)
                if not _is_anon_cluster_id(cid_s):
                    continue
                if cid_s in head.bound_entities:
                    continue
                if getattr(cand_st, "visibility", "unknown") not in ("verified", "partial"):
                    continue
                spec = _normalize_obb_spec(cand_st)
                if spec is None:
                    continue
                c_w, ext_w, R_w = spec
                loc = R_w.T @ (pt_b - c_w)
                gap = float(np.linalg.norm(np.maximum(0.0, np.abs(loc) - 0.5 * ext_w)))
                if gap <= best_gap:
                    best_gap = gap
                    best_anon = cid_s
            if best_anon is not None:
                from dataclasses import replace as _dc_replace

                new_states: dict[str, Any] = {}
                for k_id, st_val in head.entity_states_3d.items():
                    if k_id == best_anon:
                        prov = tuple(dict.fromkeys((*st_val.provenance_sources, f"bind:{eid_str}", f"alias_from:{best_anon}")))
                        replace_kwargs: dict[str, Any] = {
                            "entity_id": eid_str,
                            "provenance_sources": prov,
                        }
                        if hasattr(st_val, "is_residual"):
                            replace_kwargs["is_residual"] = False
                        if hasattr(st_val, "promoted_from_residual_id"):
                            replace_kwargs["promoted_from_residual_id"] = best_anon
                        new_states[eid_str] = _dc_replace(st_val, **replace_kwargs)
                    else:
                        sup_b = tuple(eid_str if s == best_anon else s for s in st_val.supported_by)
                        con_b = tuple(eid_str if c == best_anon else c for c in st_val.contained_in)
                        if sup_b != st_val.supported_by or con_b != st_val.contained_in:
                            new_states[k_id] = _dc_replace(st_val, supported_by=sup_b, contained_in=con_b)
                        else:
                            new_states[k_id] = st_val
                promoted_states = new_states
                if head.relation_edges:
                    new_edges = []
                    for edge in head.relation_edges:
                        subj = eid_str if edge.subject_id == best_anon else edge.subject_id
                        obj = eid_str if edge.object_id == best_anon else edge.object_id
                        if subj != edge.subject_id or obj != edge.object_id:
                            new_edges.append(_dc_replace(edge, subject_id=subj, object_id=obj))
                        else:
                            new_edges.append(edge)
                    promoted_edges = tuple(new_edges)

        # Keep MVCC robot_states held_entity_id strictly synchronized in BOTH directions.
        robot_states_upd: dict[str, Any] | None = None
        if committed.state == "held_by_effector":
            eff_id = str(committed.effector_id or "default")
            rid_t = str((committed.metrics or {}).get("robot_id") or "default")
            updates_rs: dict[str, Any] = {}
            for other_rid, rstate_r in head.robot_states.items():
                if not isinstance(rstate_r, Mapping):
                    continue
                effs_r = rstate_r.get("effectors")
                if not isinstance(effs_r, Mapping):
                    continue
                changed_other = False
                new_effs_o: dict[str, Any] = {}
                for oeid, oest in effs_r.items():
                    if (
                        isinstance(oest, Mapping)
                        and oest.get("held_entity_id") == eid_str
                        and (str(other_rid) != rid_t or str(oeid) != eff_id)
                    ):
                        new_effs_o[str(oeid)] = {**dict(oest), "held_entity_id": None}
                        changed_other = True
                    else:
                        new_effs_o[str(oeid)] = dict(oest) if isinstance(oest, Mapping) else oest
                if changed_other:
                    updates_rs[str(other_rid)] = {**dict(rstate_r), "effectors": new_effs_o}
            base_raw = updates_rs.get(rid_t) or head.robot_states.get(rid_t)
            if isinstance(base_raw, Mapping):
                st_dict = dict(base_raw)
                effs_m = {str(k): dict(v) if isinstance(v, Mapping) else v for k, v in (st_dict.get("effectors") or {}).items()}
            else:
                st_dict = {
                    "robot_id": rid_t,
                    "base_pose_xyyaw": None,
                    "link_capsules_world": [],
                    "effectors": {},
                    "timestamp_ns": None,
                    "clock_id": None,
                }
                effs_m = {}
            prev_e = dict(effs_m.get(eff_id) or {"pose_se3": None, "jaw_width_m": None, "held_entity_id": None})
            prev_e["held_entity_id"] = eid_str
            effs_m[eff_id] = prev_e
            st_dict["effectors"] = effs_m
            updates_rs[rid_t] = st_dict
            robot_states_upd = updates_rs
        elif head.robot_states:
            for rid_r, rstate_r in head.robot_states.items():
                if not isinstance(rstate_r, Mapping):
                    continue
                effs_r = rstate_r.get("effectors")
                if not isinstance(effs_r, Mapping):
                    continue
                changed_effs = False
                new_effs_r: dict[str, Any] = {}
                for eid_r, est_r in effs_r.items():
                    if isinstance(est_r, Mapping) and est_r.get("held_entity_id") == eid_str:
                        new_effs_r[str(eid_r)] = {**dict(est_r), "held_entity_id": None}
                        changed_effs = True
                    else:
                        new_effs_r[str(eid_r)] = dict(est_r) if isinstance(est_r, Mapping) else est_r
                if changed_effs:
                    if robot_states_upd is None:
                        robot_states_upd = {}
                    robot_states_upd[str(rid_r)] = {**dict(rstate_r), "effectors": new_effs_r}

        if promoted_states is not None or robot_states_upd is not None or bound_entities is not None:
            snap = self.store.commit_bundle(
                base_cur,
                entity_lifecycles={eid_str: committed},
                entity_states_3d=promoted_states,
                replace_entity_states_3d=promoted_states is not None,
                relation_edges=promoted_edges,
                robot_states=robot_states_upd,
                bound_entities=bound_entities,
                cause=cause,
            )
        else:
            snap = self.store.publish_entity_lifecycle(base_cur, committed, cause=cause)
        new_rec = self._resolve_record(snap.cursor)
        return committed, new_rec


    def register_entity_lifecycle(
        self,
        entity_id: str,
        world_xyz_m: Sequence[float],
        *,
        state: str = "in_fov_verified",
        station_xyyaw: Sequence[float] | None = None,
        cursor: SceneCursor | None = None,
        fov_status: str = "in_fov",
        observing_camera_id: str | None = None,
        effector_id: str | None = None,
        reason: str = "explicit_registration",
        metrics: Mapping[str, Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Explicitly register or seed a tracked entity's multi-station lifecycle state into `SceneStore`."""
        rec = self._resolve_record(cursor)
        head = self.store.snapshot()
        cur = rec.cursor if rec is not None else head.cursor
        eff_station = (
            _normalize_station_xyyaw(station_xyyaw)
            if station_xyyaw is not None
            else (rec.station_xyyaw if rec is not None else head.station_xyyaw)
        )
        arr = np.asarray(world_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError("world_xyz_m must contain finite 3D coordinates")
        eid = str(entity_id)
        newly_verified = str(state) in ("in_fov_verified", "relocated_verified")
        draft = EntityLifecycleRecord(
            entity_id=eid,
            state=str(state),
            world_xyz_m=(float(arr[0]), float(arr[1]), float(arr[2])),
            last_verified_cursor=cur,
            last_station_xyyaw=eff_station,
            age_revisions=0,
            fov_status=str(fov_status),
            observing_camera_id=observing_camera_id,
            effector_id=effector_id,
            reason=str(reason),
            metrics=dict(metrics) if metrics else {},
        )
        committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=newly_verified)
        return committed


    def _evaluate_single_entity_lifecycle(
        self,
        rec: _PublishedRevisionRecord,
        prev: EntityLifecycleRecord,
        *,
        active_cam_ids: Sequence[str],
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.015,
        occlude_margin_m: float = 0.020,
        bound_override: BoundEntitySurface | None = None,
    ) -> EntityLifecycleRecord:
        """Update one entity's epistemic lifecycle record against ``rec`` without fabricating unobserved state."""
        cur_rev = int(rec.cursor.revision)
        last_cur = prev.last_verified_cursor
        age_rev = max(0, cur_rev - int(last_cur.revision)) if (last_cur is not None and last_cur.epoch == rec.cursor.epoch) else 0

        # Held entities travel with the robot across stations until explicitly released/relocated.
        if prev.state == "held_by_effector":
            eff_xyz = prev.world_xyz_m
            if prev.effector_id and prev.effector_id in rec.reference_poses_xyz_m:
                eff_xyz = rec.reference_poses_xyz_m[prev.effector_id]
            elif "effector" in rec.reference_poses_xyz_m:
                eff_xyz = rec.reference_poses_xyz_m["effector"]
            fov_st = "unknown"
            obs_cam: str | None = None
            if eff_xyz is not None and active_cam_ids:
                any_in = False
                for cid in active_cam_ids:
                    view = rec.views[cid]
                    proj = view.project_world_to_pixel(eff_xyz)
                    if proj is not None:
                        uf, vf, zc = proj
                        if 0.0 <= uf < view.image_width and 0.0 <= vf < view.image_height and view.min_depth_m <= zc <= view.max_depth_m:
                            any_in = True
                            obs_cam = cid
                            break
                fov_st = "in_fov" if any_in else "out_of_fov"
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="held_by_effector",
                world_xyz_m=eff_xyz,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status=fov_st,
                observing_camera_id=obs_cam,
                effector_id=prev.effector_id,
                reason="entity_held_by_effector",
                metrics={"station_xyyaw": list(rec.station_xyyaw) if rec.station_xyyaw is not None else None},
            )

        if prev.world_xyz_m is None or not active_cam_ids:
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="unknown" if prev.world_xyz_m is None else prev.state,
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="unknown",
                observing_camera_id=None,
                reason="no_active_views_for_lifecycle_evaluation",
            )

        target_xyz = np.asarray(prev.world_xyz_m, dtype=np.float64)
        bound = bound_override if bound_override is not None else rec.snapshot.bound_entities.get(prev.entity_id)

        best_verified: tuple[float, str, tuple[float, float, float], dict[str, Any]] | None = None
        verified_cams: list[str] = []
        clear_missing: tuple[str, dict[str, Any]] | None = None
        clear_missing_cams: list[str] = []
        saw_occluded: tuple[str, dict[str, Any]] | None = None
        occluded_cams: list[str] = []
        saw_masked: tuple[str, dict[str, Any]] | None = None
        masked_cams: list[str] = []
        saw_ambiguous: tuple[str, dict[str, Any]] | None = None
        ambiguous_cams: list[str] = []
        any_in_frustum = False

        for cid in active_cam_ids:
            view = rec.views[cid]
            proj = view.project_world_to_pixel(target_xyz)
            if proj is None:
                continue
            uf, vf, z_exp = proj
            if not (view.min_depth_m <= z_exp <= view.max_depth_m):
                continue
            ui, vi = int(round(uf)), int(round(vf))
            h, w = view.image_height, view.image_width
            if not (0 <= ui < w and 0 <= vi < h):
                continue
            any_in_frustum = True
            self._verify_registered_depths(rec, [cid])

            r = max(1, min(self.patch_radius, 2))
            v0, v1 = max(0, vi - r), min(h, vi + r + 1)
            u0, u1 = max(0, ui - r), min(w, ui + r + 1)
            patch_d = view.depth_m[v0:v1, u0:u1]
            patch_val = view.effective_valid_mask()[v0:v1, u0:u1]
            valid_frac = float(np.mean(patch_val)) if patch_val.size else 0.0
            if valid_frac < 0.50:
                masked_cams.append(cid)
                saw_masked = (
                    cid,
                    {"camera_id": cid, "valid_fraction": round(valid_frac, 4), "pixel_uv": [ui, vi]},
                )
                continue

            valid_d = patch_d[patch_val]
            z_med = float(np.median(valid_d))
            z_min = float(np.min(valid_d))
            dz_med = z_med - z_exp
            dz_min = z_min - z_exp

            # 1. Foreground occlusion (arm/door/obstacle strictly in front of entity) -> MUST abstain as unknown!
            if dz_med < -occlude_margin_m:
                occluded_cams.append(cid)
                saw_occluded = (
                    cid,
                    {
                        "camera_id": cid,
                        "expected_depth_m": round(z_exp, 4),
                        "observed_depth_m": round(z_med, 4),
                        "depth_delta_m": round(dz_med, 4),
                        "pixel_uv": [ui, vi],
                    },
                )
                continue

            # 2. Surface hit at expected 3D position -> verify appearance if bound
            if abs(dz_med) <= surface_tol_m:
                sim = 1.0
                if bound is not None:
                    patch_rgb = view.rgb[v0:v1, u0:u1]
                    if view.calibration_id == bound.calibration_id and cid == bound.camera_id and patch_rgb.shape == bound.patch_rgb.shape:
                        c_err = np.max(np.abs(patch_rgb.astype(np.float64) - bound.patch_rgb.astype(np.float64)), axis=-1)
                        d_err = np.abs(patch_d - bound.patch_depth_m)
                        agree = float(np.mean((c_err <= self.color_tolerance) & (d_err <= max(self.depth_tolerance_m, 0.010))))
                        m_lab, h_lab = compute_lab_signature(patch_rgb[patch_val])
                        lab_sim = lab_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                        sim = max(agree, lab_sim)
                    else:
                        m_lab, h_lab = compute_lab_signature(patch_rgb[patch_val])
                        sim = lab_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                if sim >= 0.55:
                    verified_cams.append(cid)
                    pw = view.depth_to_world()
                    cur_xyz = tuple(float(c) for c in pw[vi, ui]) if patch_val[vi - v0, ui - u0] else prev.world_xyz_m
                    if best_verified is None or sim > best_verified[0]:
                        best_verified = (
                            sim,
                            cid,
                            cur_xyz,
                            {
                                "camera_id": cid,
                                "appearance_similarity": round(sim, 4),
                                "depth_delta_m": round(dz_med, 4),
                                "pixel_uv": [ui, vi],
                            },
                        )
                else:
                    ambiguous_cams.append(cid)
                    saw_ambiguous = (
                        cid,
                        {
                            "camera_id": cid,
                            "appearance_similarity": round(sim, 4),
                            "depth_delta_m": round(dz_med, 4),
                            "pixel_uv": [ui, vi],
                        },
                    )
                continue

            # 3. Clear depth ray penetrating prior 3D position to background/support plane behind it!
            if dz_min > free_margin_m:
                fs = rec.snapshot.free_space_at_points(
                    cid,
                    view.observation_id,
                    view.world_to_optical(target_xyz.reshape(1, 3)),
                    rec.depth_for_query(cid),
                    minimum_depth_m=view.min_depth_m,
                    maximum_depth_m=view.max_depth_m,
                    uncertainty_m=max(0.012, free_margin_m * 0.9),
                )
                fs_status = fs["samples"][0]["status"]
                if fs_status == "observed_free":
                    clear_missing_cams.append(cid)
                    clear_missing = (
                        cid,
                        {
                            "camera_id": cid,
                            "expected_depth_m": round(z_exp, 4),
                            "observed_min_depth_m": round(z_min, 4),
                            "observed_median_depth_m": round(z_med, 4),
                            "depth_delta_m": round(dz_med, 4),
                            "free_space_status": fs_status,
                            "pixel_uv": [ui, vi],
                        },
                    )
                    continue

            ambiguous_cams.append(cid)
            saw_ambiguous = (
                cid,
                {
                    "camera_id": cid,
                    "expected_depth_m": round(z_exp, 4),
                    "observed_depth_m": round(z_med, 4),
                    "depth_delta_m": round(dz_med, 4),
                    "pixel_uv": [ui, vi],
                },
            )

        # Multi-view conflict arbitration: never silently let `clear_missing` override `verified`,
        # `occluded`, or `ambiguous` from another active camera — downgrade conservatively to `unknown`!
        if verified_cams and clear_missing_cams:
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="unknown",
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="in_fov",
                observing_camera_id=verified_cams[0],
                reason="multi_view_presence_vs_free_conflict",
                metrics={
                    "multi_view_conflict": True,
                    "verified_cameras": list(verified_cams),
                    "clear_missing_cameras": list(clear_missing_cams),
                },
            )

        if best_verified is not None:
            _, cid, cur_xyz, m = best_verified
            verified_state = "relocated_verified" if prev.state == "relocated_verified" else "in_fov_verified"
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state=verified_state,
                world_xyz_m=cur_xyz,
                last_verified_cursor=rec.cursor,
                last_station_xyyaw=rec.station_xyyaw if rec.station_xyyaw is not None else prev.last_station_xyyaw,
                age_revisions=0,
                fov_status="in_fov",
                observing_camera_id=cid,
                reason="entity_surface_verified_in_fov",
                metrics={**m, "verified_cameras": list(verified_cams)},
            )

        if clear_missing is not None:
            if occluded_cams or ambiguous_cams:
                return EntityLifecycleRecord(
                    entity_id=prev.entity_id,
                    state="unknown",
                    world_xyz_m=prev.world_xyz_m,
                    last_verified_cursor=last_cur,
                    last_station_xyyaw=prev.last_station_xyyaw,
                    age_revisions=age_rev,
                    fov_status="occluded" if occluded_cams else "in_fov",
                    observing_camera_id=clear_missing_cams[0],
                    reason="multi_view_missing_vs_occluded_or_ambiguous_conflict",
                    metrics={
                        "multi_view_conflict": True,
                        "clear_missing_cameras": list(clear_missing_cams),
                        "occluded_cameras": list(occluded_cams),
                        "ambiguous_cameras": list(ambiguous_cams),
                    },
                )
            cid, m = clear_missing
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="missing_after_revisit",
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="in_fov",
                observing_camera_id=cid,
                reason="clear_depth_ray_penetrated_prior_position_to_background",
                metrics={**m, "clear_missing_cameras": list(clear_missing_cams)},
            )

        if not any_in_frustum:
            out_state = "missing_after_revisit" if prev.state == "missing_after_revisit" else "remembered_out_of_fov"
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state=out_state,
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="out_of_fov",
                observing_camera_id=None,
                reason="entity_outside_active_camera_frustums",
                metrics={"active_cameras": list(active_cam_ids)},
            )

        if saw_occluded is not None:
            cid, m = saw_occluded
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="unknown",
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="occluded",
                observing_camera_id=cid,
                reason="revisit_ray_occluded_by_foreground_surface",
                metrics={**m, "occluded_cameras": list(occluded_cams)},
            )

        if saw_masked is not None:
            cid, m = saw_masked
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="unknown",
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="masked",
                observing_camera_id=cid,
                reason="revisit_region_masked_by_robot_or_invalid_depth",
                metrics={**m, "masked_cameras": list(masked_cams)},
            )

        cid_amb, m_amb = saw_ambiguous if saw_ambiguous is not None else (None, {})
        return EntityLifecycleRecord(
            entity_id=prev.entity_id,
            state="unknown",
            world_xyz_m=prev.world_xyz_m,
            last_verified_cursor=last_cur,
            last_station_xyyaw=prev.last_station_xyyaw,
            age_revisions=age_rev,
            fov_status="in_fov",
            observing_camera_id=cid_amb,
            reason="revisit_observation_ambiguous_or_appearance_changed",
            metrics={**m_amb, "ambiguous_cameras": list(ambiguous_cams)},
        )


    def mark_entity_held(
        self,
        entity_id: str,
        *,
        effector_id: str = "default",
        cursor: SceneCursor | None = None,
        station_xyyaw: Sequence[float] | None = None,
    ) -> EntityLifecycleRecord:
        """Mark a tracked entity as held by an effector (atomically published into `SceneStore`)."""
        rec = self._resolve_record(cursor)
        snap = self.store.snapshot()
        cur = rec.cursor if rec is not None else snap.cursor
        eid = str(entity_id)
        prev = snap.entity_lifecycles.get(eid)
        world_xyz = prev.world_xyz_m if prev is not None else (snap.bound_entities[eid].world_xyz_m if eid in snap.bound_entities else None)
        last_cur = prev.last_verified_cursor if prev is not None else (cur if world_xyz is not None else None)
        eff_station = (
            _normalize_station_xyyaw(station_xyyaw)
            if station_xyyaw is not None
            else (rec.station_xyyaw if rec is not None else (prev.last_station_xyyaw if prev is not None else snap.station_xyyaw))
        )
        draft = EntityLifecycleRecord(
            entity_id=eid,
            state="held_by_effector",
            world_xyz_m=world_xyz,
            last_verified_cursor=last_cur,
            last_station_xyyaw=eff_station,
            age_revisions=0,
            fov_status="unknown",
            observing_camera_id=None,
            effector_id=str(effector_id),
            reason="entity_marked_held_by_effector",
        )
        committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=False, cause="physical_motion")
        return committed


    def mark_entity_relocated(
        self,
        entity_id: str,
        world_xyz_m: Sequence[float] | None,
        *,
        camera_id: str | None = None,
        pixel_uv: tuple[int, int] | None = None,
        cursor: SceneCursor | None = None,
        station_xyyaw: Sequence[float] | None = None,
        verify: bool = True,
        surface_tol_m: float = 0.025,
        occlude_margin_m: float = 0.020,
        min_appearance_similarity: float = 0.60,
        region_id: str | None = None,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        whole_cavity_verify: bool = False,
        min_added_volume_cm3: float = 3.0,
        robot_link_capsules_world: Sequence[Any] | None = None,
        expected_cursor: SceneCursor | None = None,
    ) -> EntityLifecycleRecord:
        """Record an entity relocated to ``world_xyz_m`` (or inside ``region_id``); strictly verifies depth + appearance when ``verify=True``.

        Honesty invariants:
        - ``verify=False`` NEVER labels ``relocated_verified`` (returns ``unknown``).
        - When ``whole_cavity_verify=True`` and ``region_id`` is provided, delegates physical verification
          to :meth:`verify_relocation` (whole-cavity volumetric delta + cross-ID association, fail-closed on occlusion).
        - When ``BoundEntitySurface`` exists, ``verify=True`` requires Lab appearance similarity
          ``>= min_appearance_similarity`` so empty tabletops or foreign objects are rejected
          without overwriting the bound entity signature.
        - On unverified/occluded/out-of-FOV relocation, preserves prior verified ``world_xyz_m`` and
          ``last_verified_cursor`` strictly in sync (proposed coordinates stored under
          ``metrics["proposed_world_xyz_m"]``).
        """
        rec = self._resolve_record(cursor)
        snap = self.store.snapshot()
        ref_snap = rec.snapshot if rec is not None else snap
        eid = str(entity_id)
        if world_xyz_m is None and region_id is not None:
            rmod = self.get_receptacle(str(region_id), snapshot=ref_snap)
            if rmod is not None:
                world_xyz_m = (rmod.center_xy_m[0], rmod.center_xy_m[1], rmod.floor_z_m + 0.02)
        if world_xyz_m is None:
            raise ValueError("world_xyz_m is required unless a registered region_id is supplied")
        arr = np.asarray(world_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError("world_xyz_m must contain finite 3D coordinates")
        xyz = (float(arr[0]), float(arr[1]), float(arr[2]))
        eff_station = (
            _normalize_station_xyyaw(station_xyyaw)
            if station_xyyaw is not None
            else (rec.station_xyyaw if rec is not None else snap.station_xyyaw)
        )
        prev = snap.entity_lifecycles.get(eid)
        prev_xyz = prev.world_xyz_m if prev is not None else None
        prev_cur = prev.last_verified_cursor if prev is not None else None
        prev_station = prev.last_station_xyyaw if prev is not None else None
        bound = ref_snap.bound_entities.get(eid)

        if verify and whole_cavity_verify and region_id is not None and rec is not None:
            v_rel = self.verify_relocation(
                eid,
                region_id=str(region_id),
                target_xyz_m=xyz,
                before_cursor=before_cursor,
                cursor=rec.cursor,
                min_added_volume_cm3=float(min_added_volume_cm3),
                allow_cross_id_association=True,
                robot_link_capsules_world=robot_link_capsules_world,
            )
            if v_rel.decision == "verified":
                ver_xyz = v_rel.matched_centroid_xyz_m or xyz
                draft = EntityLifecycleRecord(
                    entity_id=eid,
                    state="relocated_verified",
                    world_xyz_m=ver_xyz,
                    last_verified_cursor=rec.cursor,
                    last_station_xyyaw=eff_station,
                    age_revisions=0,
                    fov_status="in_fov",
                    observing_camera_id=next(iter(rec.views.keys()), None),
                    reason=v_rel.reason,
                    metrics={
                        "region_id": str(region_id),
                        "added_volume_cm3": v_rel.added_volume_cm3,
                        "visible_cavity_fraction": v_rel.visible_cavity_fraction,
                        "matched_entity_id": v_rel.matched_entity_id,
                        "cross_id_associated": v_rel.cross_id_associated,
                    },
                )
                committed, _ = self._commit_entity_lifecycle(
                    rec,
                    draft,
                    newly_verified=True,
                    cause="physical_motion",
                    expected_cursor=expected_cursor,
                )
                return committed
            draft = EntityLifecycleRecord(
                entity_id=eid,
                state="unknown",
                world_xyz_m=prev_xyz,
                last_verified_cursor=prev_cur,
                last_station_xyyaw=prev_station,
                age_revisions=0,
                fov_status="occluded" if v_rel.decision == "occluded_unknown" else "in_fov",
                reason=v_rel.reason,
                metrics={
                    "region_id": str(region_id),
                    "added_volume_cm3": v_rel.added_volume_cm3,
                    "visible_cavity_fraction": v_rel.visible_cavity_fraction,
                    "proposed_world_xyz_m": list(xyz),
                },
            )
            committed, _ = self._commit_entity_lifecycle(
                rec,
                draft,
                newly_verified=False,
                cause="physical_motion",
                expected_cursor=expected_cursor,
            )
            return committed

        if not verify or rec is None:
            draft = EntityLifecycleRecord(
                entity_id=eid,
                state="unknown",
                world_xyz_m=prev_xyz,
                last_verified_cursor=prev_cur,
                last_station_xyyaw=prev_station,
                age_revisions=0,
                fov_status="unknown",
                reason="relocated_unverified_pending_observation" if not verify else "no_observation_record_for_verification",
                metrics={"proposed_world_xyz_m": list(xyz), "verify_requested": bool(verify)},
            )
            committed, _ = self._commit_entity_lifecycle(
                rec,
                draft,
                newly_verified=False,
                cause="physical_motion",
                expected_cursor=expected_cursor,
            )
            return committed

        # Explicit pixel rebind path: still enforce appearance consistency against existing BoundEntitySurface!
        if camera_id is not None and pixel_uv is not None and camera_id in rec.views:
            view = rec.views[camera_id]
            u, v = int(pixel_uv[0]), int(pixel_uv[1])
            h, w = view.depth_m.shape
            r = self.patch_radius
            if r <= u < w - r and r <= v < h - r:
                patch_val = view.effective_valid_mask()[v - r : v + r + 1, u - r : u + r + 1]
                if patch_val.all():
                    sim = 1.0
                    if bound is not None:
                        patch_rgb = view.rgb[v - r : v + r + 1, u - r : u + r + 1]
                        m_lab, h_lab = compute_lab_signature(patch_rgb.reshape(-1, 3))
                        sim = _relocation_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                    if sim >= float(min_appearance_similarity):
                        new_bound = self.bind_entity(
                            eid,
                            camera_id,
                            (u, v),
                            cursor=rec.cursor,
                            station_xyyaw=eff_station,
                            _commit_lifecycle=False,
                        )
                        if new_bound is not None:
                            draft = EntityLifecycleRecord(
                                entity_id=eid,
                                state="relocated_verified",
                                world_xyz_m=new_bound.world_xyz_m,
                                last_verified_cursor=rec.cursor,
                                last_station_xyyaw=eff_station,
                                age_revisions=0,
                                fov_status="in_fov",
                                observing_camera_id=camera_id,
                                reason="entity_relocated_and_bound_verified",
                                metrics={"pixel_uv": list(new_bound.pixel_uv), "appearance_similarity": round(sim, 4)},
                            )
                            committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=True, cause="physical_motion")
                            return committed
                    else:
                        draft = EntityLifecycleRecord(
                            entity_id=eid,
                            state="unknown",
                            world_xyz_m=prev_xyz,
                            last_verified_cursor=prev_cur,
                            last_station_xyyaw=prev_station,
                            age_revisions=0,
                            fov_status="in_fov",
                            observing_camera_id=camera_id,
                            reason="relocated_surface_appearance_mismatch",
                            metrics={
                                "appearance_similarity": round(sim, 4),
                                "min_appearance_similarity": float(min_appearance_similarity),
                                "proposed_world_xyz_m": list(xyz),
                                "pixel_uv": [u, v],
                            },
                        )
                        committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=False, cause="physical_motion")
                        return committed

        # Verify against active calibrated camera views (depth + appearance consistency!) without fabricating state.
        active_cams = self._active_camera_ids_for_record(
            rec,
            camera_ids=[camera_id] if camera_id is not None else None,
            prefer_current_station=True,
        )
        verified_cam: str | None = None
        verified_uv: tuple[int, int] | None = None
        verified_sim: float = 1.0
        verified_mode: str = "center_patch"
        saw_occluded = False
        saw_masked = False
        saw_free = False
        saw_appearance_mismatch = False
        best_mismatch_sim: float | None = None
        any_in_fov = False
        for cid in active_cams:
            view = rec.views[cid]
            proj = view.project_world_to_pixel(arr)
            if proj is None:
                continue
            uf, vf, z_exp = proj
            if not (view.min_depth_m <= z_exp <= view.max_depth_m):
                continue
            ui, vi = int(round(uf)), int(round(vf))
            if not (0 <= ui < view.image_width and 0 <= vi < view.image_height):
                continue
            any_in_fov = True
            r = max(1, min(self.patch_radius, 2))
            v0, v1 = max(0, vi - r), min(view.image_height, vi + r + 1)
            u0, u1 = max(0, ui - r), min(view.image_width, ui + r + 1)
            eff_val_full = view.effective_valid_mask()
            patch_val = eff_val_full[v0:v1, u0:u1]
            if float(np.mean(patch_val)) < 0.50:
                saw_masked = True
                continue
            valid_d = view.depth_m[v0:v1, u0:u1][patch_val]
            z_med = float(np.median(valid_d))
            if abs(z_med - z_exp) <= surface_tol_m:
                sim = 1.0
                if bound is not None:
                    patch_rgb = view.rgb[v0:v1, u0:u1]
                    m_lab, h_lab = compute_lab_signature(patch_rgb[patch_val])
                    sim = _relocation_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                if sim >= float(min_appearance_similarity):
                    verified_cam = cid
                    verified_uv = (ui, vi)
                    verified_sim = sim
                    verified_mode = "center_patch"
                    break
                saw_appearance_mismatch = True
                best_mismatch_sim = sim if best_mismatch_sim is None else max(best_mismatch_sim, sim)
                continue
            if z_med < z_exp - occlude_margin_m:
                saw_occluded = True
                continue
            # Center pixel sees deeper surface (possible hollow bowl/mug/ring cavity):
            # probe an 8-point rim annulus around `arr` across radii 2.2-7.4 cm before declaring free space!
            rim_verified = False
            rim_mismatch = False
            for r_ring in (0.022, 0.030, 0.038, 0.048, 0.060, 0.074):
                rim_rgb_chunks: list[np.ndarray] = []
                rim_hit_uvs: list[tuple[int, int]] = []
                for k_ang in range(8):
                    ang_r = k_ang * (0.25 * math.pi)
                    p_rim = np.array(
                        [arr[0] + r_ring * math.cos(ang_r), arr[1] + r_ring * math.sin(ang_r), arr[2]],
                        dtype=np.float64,
                    )
                    pr_rim = view.project_world_to_pixel(p_rim)
                    if pr_rim is None:
                        continue
                    ur, vr, zr_exp = pr_rim
                    if not (view.min_depth_m <= zr_exp <= view.max_depth_m):
                        continue
                    uri, vri = int(round(ur)), int(round(vr))
                    if not (1 <= uri < view.image_width - 1 and 1 <= vri < view.image_height - 1):
                        continue
                    rv_mask = eff_val_full[vri - 1 : vri + 2, uri - 1 : uri + 2]
                    if not rv_mask.any():
                        continue
                    z_patch = view.depth_m[vri - 1 : vri + 2, uri - 1 : uri + 2]
                    hit_px = rv_mask & (np.abs(z_patch - zr_exp) <= surface_tol_m)
                    if int(np.sum(hit_px)) >= 2:
                        rim_hit_uvs.append((uri, vri))
                        rim_rgb_chunks.append(view.rgb[vri - 1 : vri + 2, uri - 1 : uri + 2][hit_px])
                if len(rim_hit_uvs) >= 3:
                    sim_r = 1.0
                    if bound is not None and rim_rgb_chunks:
                        rim_rgb = np.vstack(rim_rgb_chunks)
                        m_lab_r, h_lab_r = compute_lab_signature(rim_rgb)
                        sim_r = _relocation_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab_r, h_lab_r)
                    if sim_r >= float(min_appearance_similarity):
                        verified_cam = cid
                        verified_uv = rim_hit_uvs[0]
                        verified_sim = sim_r
                        verified_mode = "hollow_rim_annulus"
                        rim_verified = True
                        break
                    rim_mismatch = True
                    best_mismatch_sim = sim_r if best_mismatch_sim is None else max(best_mismatch_sim, sim_r)
            if rim_verified:
                break
            if rim_mismatch:
                saw_appearance_mismatch = True
            else:
                saw_free = True

        if verified_cam is not None and verified_uv is not None:
            # Cross-ID check: identify any Pillar 1 volumetric entity overlapping the verified destination
            matched_entity_id: str | None = None
            best_match_d = 0.055
            for cand_eid, st3d in snap.entity_states_3d.items():
                if not hasattr(st3d, "obb"):
                    continue
                c_arr = np.asarray(st3d.obb.center_xyz_m, dtype=np.float64)
                half_e = 0.5 * np.asarray(st3d.obb.extents_xyz_m, dtype=np.float64)
                rot_e = np.asarray(st3d.obb.rotation_3x3, dtype=np.float64)
                local_d = np.abs((arr - c_arr) @ rot_e)
                excess = np.maximum(local_d - half_e, 0.0)
                d_obb = float(np.linalg.norm(excess))
                if d_obb <= best_match_d:
                    best_match_d = d_obb
                    matched_entity_id = str(cand_eid)

            # Refresh BoundEntitySurface at the verified relocated pixel in the SAME atomic commit!
            rebound = self._build_bound_entity_from_views(eid, verified_cam, verified_uv, rec.views, rec.supporting)
            if rebound is None:
                v_ver = rec.views[verified_cam]
                ui, vi = verified_uv
                r_fb = max(1, min(self.patch_radius, 2))
                v0_f, v1_f = max(0, vi - r_fb), min(v_ver.image_height, vi + r_fb + 1)
                u0_f, u1_f = max(0, ui - r_fb), min(v_ver.image_width, ui + r_fb + 1)
                p_rgb = v_ver.rgb[v0_f:v1_f, u0_f:u1_f].copy()
                p_dep = v_ver.depth_m[v0_f:v1_f, u0_f:u1_f].copy()
                p_val = v_ver.effective_valid_mask()[v0_f:v1_f, u0_f:u1_f]
                m_lab_f, h_lab_f = compute_lab_signature(p_rgb[p_val] if p_val.any() else p_rgb.reshape(-1, 3))
                rebound = BoundEntitySurface(
                    entity_id=eid,
                    camera_id=verified_cam,
                    calibration_id=v_ver.calibration_id,
                    pixel_uv=verified_uv,
                    world_xyz_m=xyz,
                    patch_rgb=p_rgb,
                    patch_depth_m=p_dep,
                    patch_radius=r_fb,
                    mean_lab=m_lab_f,
                    lab_hist=h_lab_f,
                    cluster=None,
                    source_observation=rec.supporting[verified_cam],
                )
            reloc_metrics: dict[str, Any] = {
                "pixel_uv": list(verified_uv),
                "appearance_similarity": round(verified_sim, 4),
                "verification_mode": verified_mode,
            }
            if matched_entity_id is not None:
                reloc_metrics["matched_entity_id"] = matched_entity_id
                reloc_metrics["cross_id_matched"] = matched_entity_id != eid
            draft = EntityLifecycleRecord(
                entity_id=eid,
                state="relocated_verified",
                world_xyz_m=xyz,
                last_verified_cursor=rec.cursor,
                last_station_xyyaw=eff_station,
                age_revisions=0,
                fov_status="in_fov",
                observing_camera_id=verified_cam,
                reason="relocated_surface_verified_in_fov",
                metrics=reloc_metrics,
            )
            committed, _ = self._commit_entity_lifecycle(
                rec,
                draft,
                newly_verified=True,
                cause="physical_motion",
                bound_entities={eid: rebound},
                expected_cursor=expected_cursor,
            )
            return committed

        # Unverified relocation: preserve prior verified `world_xyz_m` and `last_verified_cursor` strictly in sync!
        if not any_in_fov:
            st, fov, rsn = "remembered_out_of_fov" if prev_xyz is not None else "unknown", "out_of_fov", "relocated_point_out_of_fov"
        elif saw_appearance_mismatch:
            st, fov, rsn = "unknown", "in_fov", "relocated_surface_appearance_mismatch"
        elif saw_occluded:
            st, fov, rsn = "unknown", "occluded", "relocated_point_occluded"
        elif saw_masked:
            st, fov, rsn = "unknown", "masked", "relocated_point_masked"
        elif saw_free:
            st, fov, rsn = "unknown", "in_fov", "relocated_point_observed_free"
        else:
            st, fov, rsn = "unknown", "unknown", "relocated_point_unverified"
        extra_metrics: dict[str, Any] = {"proposed_world_xyz_m": list(xyz)}
        if best_mismatch_sim is not None:
            extra_metrics["appearance_similarity"] = round(best_mismatch_sim, 4)
        draft = EntityLifecycleRecord(
            entity_id=eid,
            state=st,
            world_xyz_m=prev_xyz,
            last_verified_cursor=prev_cur,
            last_station_xyyaw=prev_station,
            age_revisions=0,
            fov_status=fov,
            observing_camera_id=None,
            reason=rsn,
            metrics=extra_metrics,
        )
        committed, _ = self._commit_entity_lifecycle(
            rec,
            draft,
            newly_verified=False,
            cause="physical_motion",
            expected_cursor=expected_cursor,
        )
        return committed


    def mark_entity_released(
        self,
        entity_id: str,
        *,
        world_xyz_m: Sequence[float] | None = None,
        camera_id: str | None = None,
        pixel_uv: tuple[int, int] | None = None,
        cursor: SceneCursor | None = None,
        station_xyyaw: Sequence[float] | None = None,
    ) -> EntityLifecycleRecord:
        """Release a held entity and immediately verify & publish its state into `SceneStore`."""
        if world_xyz_m is not None:
            return self.mark_entity_relocated(
                entity_id,
                world_xyz_m,
                camera_id=camera_id,
                pixel_uv=pixel_uv,
                cursor=cursor,
                station_xyyaw=station_xyyaw,
                verify=True,
            )
        rec = self._resolve_record(cursor)
        eid = str(entity_id)
        prev = self.store.snapshot().entity_lifecycles.get(eid)
        if prev is None:
            return self.get_entity_lifecycle(eid, cursor=cursor)
        released_prev = EntityLifecycleRecord(
            entity_id=eid,
            state="unknown",
            world_xyz_m=prev.world_xyz_m,
            last_verified_cursor=prev.last_verified_cursor,
            last_station_xyyaw=prev.last_station_xyyaw,
            age_revisions=prev.age_revisions,
            fov_status="unknown",
            reason="entity_released_rechecking",
        )
        if rec is None:
            committed, _ = self._commit_entity_lifecycle(None, released_prev, newly_verified=False, cause="physical_motion")
            return committed
        active_cams = self._active_camera_ids_for_record(rec, prefer_current_station=True)
        draft = self._evaluate_single_entity_lifecycle(rec, released_prev, active_cam_ids=active_cams)
        newly_verified = draft.state in ("in_fov_verified", "relocated_verified") and draft.age_revisions == 0
        committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=newly_verified, cause="physical_motion")
        return committed


    def _resolve_snapshot(self, cursor: SceneCursor | Mapping[str, Any] | None) -> SpatialSnapshot:
        head = self.store.snapshot()
        if cursor is None:
            return head
        q_cur = self._coerce_cursor(cursor)
        if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
            raise RevisionConflict(
                "Queried cursor belongs to a different or reset scene epoch",
                cursor=head.cursor,
            )
        pinned = self.store.snapshot_at(q_cur)
        if pinned is not None:
            return pinned
        raise RevisionConflict(
            f"Requested snapshot revision {q_cur.revision} has been evicted from SceneStore",
            cursor=head.cursor,
        )


    def get_entity_lifecycle(
        self,
        entity_id: str,
        *,
        cursor: SceneCursor | None = None,
    ) -> EntityLifecycleRecord:
        """Return the multi-station epistemic lifecycle record for ``entity_id`` from ``SceneStore``."""
        snap = self._resolve_snapshot(cursor)
        eid = str(entity_id)
        if eid in snap.entity_lifecycles:
            return snap.entity_lifecycles[eid]
        return EntityLifecycleRecord(
            entity_id=eid,
            state="unknown",
            world_xyz_m=None,
            last_verified_cursor=None,
            last_station_xyyaw=None,
            age_revisions=0,
            fov_status="unknown",
            reason="entity_not_tracked",
        )


    def list_entity_lifecycles(
        self,
        *,
        cursor: SceneCursor | None = None,
        states: Sequence[str] | None = None,
    ) -> dict[str, EntityLifecycleRecord]:
        """Return all tracked entity lifecycle records at ``cursor`` from ``SceneStore``."""
        snap = self._resolve_snapshot(cursor)
        merged = dict(snap.entity_lifecycles)
        if states is not None:
            allowed = set(states)
            return {k: v for k, v in merged.items() if v.state in allowed}
        return merged


    def project_active_entities(
        self,
        camera_obs: CalibratedCameraObservation | str,
        *,
        include_affordances: bool = True,
        query_points_xyz_m: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.025,
        occluder_margin_m: float = 0.020,
        patch_radius_px: int = 1,
    ) -> ActiveEntitiesProjection:
        """Pure geometric 2D projection of tracked entities, measured affordance anchors, and query points.

        Reads directly from the authoritative ``SceneStore`` snapshot (zero rendering, zero shadow state).
        """
        snap = self._resolve_snapshot(cursor)
        if isinstance(camera_obs, str):
            rec = self._resolve_record(cursor)
            if rec is None:
                if snap.semantic_views:
                    raise RevisionConflict(
                        f"Retained RGB-D views for cursor revision {snap.cursor.revision} have been evicted",
                        cursor=self.store.snapshot().cursor,
                    )
                raise KeyError(f"Unknown calibrated camera_id {camera_obs!r} for snapshot {snap.cursor}")
            if camera_obs not in rec.views:
                raise KeyError(f"Unknown calibrated camera_id {camera_obs!r} for snapshot {snap.cursor}")
            cam_view = rec.views[camera_obs]
        else:
            cam_view = camera_obs
        return project_snapshot_entities(
            snap,
            cam_view,
            include_affordances=include_affordances,
            query_points_xyz_m=query_points_xyz_m,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            occluder_margin_m=occluder_margin_m,
            patch_radius_px=patch_radius_px,
        )


    @staticmethod
    def _inspect_local_roi_view(
        view: CalibratedCameraObservation,
        center_xyz: np.ndarray,
        radius_m: float,
        *,
        min_visible_pixels: int = 8,
        occluder_margin_m: float = 0.015,
    ) -> dict[str, Any]:
        """Project a 3D sphere ROI into ``view`` with strict FOV, valid/exclude mask, and foreground occlusion gating."""
        return _inspect_local_roi_view_impl(
            view,
            center_xyz,
            radius_m,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
        )


    def assess_local_roi_change(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        before_cursor: SceneCursor,
        after_cursor: SceneCursor | None = None,
        camera_ids: Sequence[str] | None = None,
        depth_change_threshold_m: float = 0.006,
        appearance_change_threshold: float = 0.14,
        normal_change_threshold_deg: float = 12.0,
        min_visible_pixels: int = 8,
        occluder_margin_m: float = 0.015,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
    ) -> LocalROIChangeVerdict:
        """Evidence-gated micro-change verification for a small (3-8 cm) 3D-ROI across two revisions.

        Mandatory ray-visibility gate: if the ROI is occluded by a foreground surface, masked out by
        ``valid_mask``/``exclude_mask``, or out-of-FOV in EITHER ``before_cursor`` OR ``after_cursor``,
        unconditionally returns ``decision="unknown"`` with a read-only ``ReobservationHint``.
        """
        center = np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(center).all():
            raise ValueError("roi_center_xyz_m must contain finite 3D coordinates")
        rad = float(radius_m)
        if not np.isfinite(rad) or rad <= 0.0:
            raise ValueError("radius_m must be a positive finite float")
        center_t = (float(center[0]), float(center[1]), float(center[2]))

        self._resolve_snapshot(before_cursor)
        if after_cursor is not None:
            self._resolve_snapshot(after_cursor)
        before_rec = self._resolve_record(before_cursor)
        after_rec = self._resolve_record(after_cursor)
        rt_ref_roi = self._runtime
        b_roi_ephem = bool(
            rt_ref_roi is not None
            and hasattr(rt_ref_roi, "is_ephemeral_cursor")
            and rt_ref_roi.is_ephemeral_cursor(before_cursor)
        )
        a_roi_ephem = bool(
            rt_ref_roi is not None
            and hasattr(rt_ref_roi, "is_ephemeral_cursor")
            and rt_ref_roi.is_ephemeral_cursor(after_cursor if after_cursor is not None else (after_rec.cursor if after_rec is not None else self.store.snapshot().cursor))
        )
        if b_roi_ephem or a_roi_ephem:
            cur_now = after_rec.cursor if after_rec is not None else self.store.snapshot().cursor
            return LocalROIChangeVerdict(
                decision="unknown",
                roi_center_xyz_m=center_t,
                radius_m=rad,
                before_cursor=before_cursor,
                after_cursor=after_cursor if after_cursor is not None else cur_now,
                before_visibility="unknown",
                after_visibility="unknown",
                depth_delta_m=None,
                appearance_delta=None,
                normal_delta_deg=None,
                corroborating_cameras=(),
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="ephemeral_substep_cursor_frames_not_retained",
                missing_evidence=("retained_rgbd_frames_for_cursor",),
                metrics={
                    "ephemeral_cursor_used": True,
                    "before_cursor_ephemeral": bool(b_roi_ephem),
                    "after_cursor_ephemeral": bool(a_roi_ephem),
                },
            )
        if before_rec is None or after_rec is None:
            cur = self.store.snapshot().cursor
            b_evicted = bool(before_rec is None and after_rec is not None and int(before_cursor.revision) <= int(cur.revision))
            return LocalROIChangeVerdict(
                decision="unknown" if b_evicted else "unavailable",
                roi_center_xyz_m=center_t,
                radius_m=rad,
                before_cursor=before_cursor,
                after_cursor=after_cursor if after_cursor is not None else cur,
                before_visibility="unknown",
                after_visibility="unknown",
                depth_delta_m=None,
                appearance_delta=None,
                normal_delta_deg=None,
                corroborating_cameras=(),
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="before_cursor_evicted" if b_evicted else "missing_before_or_after_revision_record",
                missing_evidence=("before_cursor_rgbd",) if b_evicted else ("before_or_after_cursor_record",),
                metrics={
                    "before_cursor_evicted": b_evicted,
                    "after_cursor_evicted": bool(after_rec is None),
                    "before_cursor_revision": int(before_cursor.revision),
                },
            )

        before_cams = self._active_camera_ids_for_record(before_rec, camera_ids=camera_ids, prefer_current_station=True)
        after_cams = self._active_camera_ids_for_record(after_rec, camera_ids=camera_ids, prefer_current_station=True)
        supporting = tuple(
            dict.fromkeys(
                [before_rec.supporting[c] for c in before_cams if c in before_rec.supporting]
                + [after_rec.supporting[c] for c in after_cams if c in after_rec.supporting]
            )
        )

        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            after_rec,
            after_cams,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
        )
        if fresh_status != "fresh":
            return LocalROIChangeVerdict(
                decision="unknown",
                roi_center_xyz_m=center_t,
                radius_m=rad,
                before_cursor=before_rec.cursor,
                after_cursor=after_rec.cursor,
                before_visibility="unknown",
                after_visibility="unknown",
                depth_delta_m=None,
                appearance_delta=None,
                normal_delta_deg=None,
                corroborating_cameras=(),
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="after_observation_not_fresh_for_local_roi_query",
                missing_evidence=tuple(fresh_missing),
                metrics=fresh_metrics,
            )

        self._verify_registered_depths(before_rec, before_cams)
        self._verify_registered_depths(after_rec, after_cams)

        return evaluate_local_roi_change_views(
            {cid: before_rec.views[cid] for cid in before_cams},
            {cid: after_rec.views[cid] for cid in after_cams},
            center_t,
            rad,
            before_cursor=before_rec.cursor,
            after_cursor=after_rec.cursor,
            camera_ids=None,
            supporting_observations=supporting,
            recommended_mobile_camera_id=self._select_mobile_camera_id(after_rec),
            depth_change_threshold_m=depth_change_threshold_m,
            appearance_change_threshold=appearance_change_threshold,
            normal_change_threshold_deg=normal_change_threshold_deg,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            fresh_metrics=fresh_metrics,
        )

