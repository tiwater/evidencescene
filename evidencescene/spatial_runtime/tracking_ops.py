"""4D entity tracking, VO alignment, ephemeral track steps, and VO-epoch fixture SE(3) re-anchoring."""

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
    EntityLifecycleRecord,
    PoseBundleItem,
    RevisionConflict,
    SceneCursor,
    _UNSET,
)
from evidencescene.volumetric import (
    CalibratedViewAdapter,
    DynamicEvent4D,
    EntityMaskHint2D,
    EntityTrack4D,
    OrientedBox3D,
    TrackingStepReceipt,
    VOFrameAlignment,
    build_volumetric_entity_graph,
    normalize_world_capsules,
)


class TrackingVoMixin:
    """Mixin for 4D cross-time tracking, Schur-gated VO alignment, and articulated fixture re-anchoring."""

    @staticmethod
    def _transform_fixture_baselines_se3(
        rev_map: Mapping[str, Any],
        pri_map: Mapping[str, Any],
        T_new_from_old: np.ndarray,
        new_epoch: int,
        *,
        vo_aligned: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Rigidly transform registered revolute & prismatic fixture baselines into ``new_epoch`` via SE(3)."""
        T = np.asarray(T_new_from_old, dtype=np.float64).reshape(4, 4)
        R = T[:3, :3]
        t = T[:3, 3]
        new_rev: dict[str, Any] = {}
        for fid, entry in rev_map.items():
            if len(entry) >= 8 and isinstance(entry[7], Mapping):
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy, base_plane_ang, old_meta = entry[:8]
                meta = dict(old_meta)
            elif len(entry) >= 7:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy, base_plane_ang = entry[:7]
                meta = {}
            elif len(entry) == 6:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy = entry
                base_plane_ang = None
                meta = {}
            else:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state = entry[:5]
                door_front_xy = None
                base_plane_ang = None
                meta = {}

            h_new = R @ np.asarray(hinge_xyz, dtype=np.float64).reshape(3) + t
            p_new = R @ np.asarray(base_panel_xyz, dtype=np.float64).reshape(3) + t
            df_new: tuple[float, float] | None = None
            closed_norm_3d: tuple[float, float, float] | None = None
            if door_front_xy is not None:
                v_df = R @ np.array([float(door_front_xy[0]), float(door_front_xy[1]), 0.0], dtype=np.float64)
                n3 = float(np.linalg.norm(v_df))
                if n3 > 1e-6:
                    v_df_u = v_df / n3
                    closed_norm_3d = (round(float(v_df_u[0]), 6), round(float(v_df_u[1]), 6), round(float(v_df_u[2]), 6))
                n2 = float(math.hypot(float(v_df[0]), float(v_df[1])))
                if n2 > 1e-6:
                    df_new = (float(v_df[0] / n2), float(v_df[1] / n2))
            ang_new: float | None = None
            if base_plane_ang is not None:
                v_tan = R @ np.array([math.cos(float(base_plane_ang)), math.sin(float(base_plane_ang)), 0.0], dtype=np.float64)
                if math.hypot(float(v_tan[0]), float(v_tan[1])) > 1e-6:
                    ang_new = float(math.atan2(float(v_tan[1]), float(v_tan[0])))
            old_axis_3d = meta.get("hinge_axis_xyz")
            if old_axis_3d is None:
                old_axis_3d = (0.0, 0.0, 1.0) if hinge_axis == "z" else (1.0, 0.0, 0.0)
            ax_new = R @ np.asarray(old_axis_3d, dtype=np.float64).reshape(3)
            ax_n = float(np.linalg.norm(ax_new))
            if ax_n > 1e-6:
                ax_new = ax_new / ax_n
            raw_bstatic = meta.get("baseline_static_xyz")
            if raw_bstatic is not None and len(raw_bstatic) > 0:
                bs_arr = np.asarray(raw_bstatic, dtype=np.float64).reshape(-1, 3)
                bs_tr = (bs_arr @ R.T + t[None, :]).astype(np.float32)
                bs_tr.setflags(write=False)
                meta["baseline_static_xyz"] = bs_tr
            meta.update(
                {
                    "status": "active",
                    "vo_transformed": bool(vo_aligned),
                    "transformed_from_epoch": int(old_ep),
                    "hinge_axis_xyz": (round(float(ax_new[0]), 6), round(float(ax_new[1]), 6), round(float(ax_new[2]), 6)),
                    "closed_panel_normal_xyz": closed_norm_3d,
                }
            )
            new_rev[str(fid)] = (
                (float(h_new[0]), float(h_new[1]), float(h_new[2])),
                (float(p_new[0]), float(p_new[1]), float(p_new[2])),
                str(hinge_axis),
                int(new_epoch),
                str(baseline_state),
                df_new,
                ang_new,
                meta,
            )

        new_pri: dict[str, Any] = {}
        for fid, entry in pri_map.items():
            if len(entry) >= 5 and isinstance(entry[4], Mapping):
                face_xyz, n_unit, old_ep, baseline_state, old_meta = entry[:5]
                pmeta = dict(old_meta)
            else:
                face_xyz, n_unit, old_ep, baseline_state = entry[:4]
                pmeta = {}
            f_new = R @ np.asarray(face_xyz, dtype=np.float64).reshape(3) + t
            n_rot = R @ np.array([float(n_unit[0]), float(n_unit[1]), 0.0], dtype=np.float64)
            n_len = float(math.hypot(float(n_rot[0]), float(n_rot[1])))
            n_new = (float(n_rot[0] / n_len), float(n_rot[1] / n_len)) if n_len > 1e-6 else (float(n_unit[0]), float(n_unit[1]))
            pmeta.update({"status": "active", "vo_transformed": bool(vo_aligned), "transformed_from_epoch": int(old_ep)})
            new_pri[str(fid)] = (
                (float(f_new[0]), float(f_new[1]), float(f_new[2])),
                n_new,
                int(new_epoch),
                str(baseline_state),
                pmeta,
            )
        return new_rev, new_pri


    @staticmethod
    def _mark_fixture_baselines_vo_abstained(
        rev_map: Mapping[str, Any],
        pri_map: Mapping[str, Any],
        new_epoch: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Preserve registered fixtures across an unaligned epoch reset with explicit ``epoch_reset_vo_abstained`` status."""
        new_rev: dict[str, Any] = {}
        for fid, entry in rev_map.items():
            if len(entry) >= 8 and isinstance(entry[7], Mapping):
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy, base_plane_ang, old_meta = entry[:8]
                meta = dict(old_meta)
            elif len(entry) >= 7:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy, base_plane_ang = entry[:7]
                meta = {}
            elif len(entry) == 6:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state, door_front_xy = entry
                base_plane_ang = None
                meta = {}
            else:
                hinge_xyz, base_panel_xyz, hinge_axis, old_ep, baseline_state = entry[:5]
                door_front_xy = None
                base_plane_ang = None
                meta = {}
            meta.update(
                {
                    "status": "epoch_reset_vo_abstained",
                    "vo_transformed": False,
                    "prior_epoch": int(old_ep),
                    "pending_epoch": int(new_epoch),
                }
            )
            new_rev[str(fid)] = (
                hinge_xyz,
                base_panel_xyz,
                str(hinge_axis),
                int(old_ep),
                str(baseline_state),
                door_front_xy,
                base_plane_ang,
                meta,
            )

        new_pri: dict[str, Any] = {}
        for fid, entry in pri_map.items():
            if len(entry) >= 5 and isinstance(entry[4], Mapping):
                face_xyz, n_unit, old_ep, baseline_state, old_meta = entry[:5]
                pmeta = dict(old_meta)
            else:
                face_xyz, n_unit, old_ep, baseline_state = entry[:4]
                pmeta = {}
            pmeta.update(
                {
                    "status": "epoch_reset_vo_abstained",
                    "vo_transformed": False,
                    "prior_epoch": int(old_ep),
                    "pending_epoch": int(new_epoch),
                }
            )
            new_pri[str(fid)] = (face_xyz, n_unit, int(old_ep), str(baseline_state), pmeta)
        return new_rev, new_pri


    def mark_entity_held(
        self,
        entity_id: str,
        *,
        effector_id: str = "default_effector",
        effector_pose_se3: np.ndarray | Sequence[Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Atomically record ``entity_id`` as ``held_by_effector`` in ``SceneStore``.

        When ``effector_pose_se3`` (4x4 world-from-effector SE(3)) is provided and the
        entity has a known 3D OBB in ``SceneStore``, computes and persists the rigid
        tool-local ``held_obb_tool_local`` so subsequent ``check_swept_clearance(..., held_obb="auto")``
        calls protect the carried object's full lever arm automatically.
        """
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eid = str(entity_id)
        with self._tracking_lock, self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, req_cursor)
            prev = head.entity_lifecycles.get(eid)
            prev_st = head.entity_states_3d.get(eid)
            prev_xyz = (
                prev.world_xyz_m
                if prev is not None and prev.world_xyz_m is not None
                else (tuple(float(v) for v in prev_st.obb.center_xyz_m) if prev_st is not None and hasattr(prev_st, "obb") else None)
            )
            if prev_st is None and prev_xyz is not None and head.entity_states_3d:
                # Fallback: match nearest Pillar 1 verified entity OBB enclosing prev_xyz within 6 cm
                p_arr = np.asarray(prev_xyz, dtype=np.float64)
                best_d = 0.06
                for cand_st in head.entity_states_3d.values():
                    if getattr(cand_st, "visibility", "unknown") not in ("verified", "partial"):
                        continue
                    c_w = np.asarray(cand_st.obb.center_xyz_m, dtype=np.float64)
                    d_c = float(np.linalg.norm(p_arr - c_w))
                    if d_c <= best_d:
                        best_d = d_c
                        prev_st = cand_st

            rec_metrics: dict[str, Any] = {}
            eff_world_xyz = prev_xyz
            if effector_pose_se3 is not None:
                T_eff = _normalize_se3(effector_pose_se3)
                rec_metrics["effector_pose_se3"] = T_eff.tolist()
                R_eff = T_eff[:3, :3]
                t_eff = T_eff[:3, 3]
                # Fallback: if prev_st is missing, try nearest compact verified entity within 9 cm of TCP
                if prev_st is None and head.entity_states_3d:
                    best_d_tcp = 0.09
                    for cand_eid, cand_st in head.entity_states_3d.items():
                        if getattr(cand_st, "visibility", "unknown") not in ("verified", "partial"):
                            continue
                        if not hasattr(cand_st, "obb") or float(np.max(cand_st.obb.extents_xyz_m)) > 0.35:
                            continue
                        c_w = np.asarray(cand_st.obb.center_xyz_m, dtype=np.float64)
                        d_c = float(np.linalg.norm(t_eff - c_w))
                        if d_c <= best_d_tcp:
                            best_d_tcp = d_c
                            prev_st = cand_st
                            rec_metrics["held_obb_rematched_entity_id"] = str(cand_eid)

                if prev_st is not None and hasattr(prev_st, "obb"):
                    obb_w = prev_st.obb
                    raw_offset = float(np.linalg.norm(np.asarray(obb_w.center_xyz_m, dtype=np.float64) - t_eff))
                    max_reasonable_offset = max(0.14, 0.75 * max(float(e) for e in obb_w.extents_xyz_m))
                    offset_clamped = False
                    if raw_offset > max_reasonable_offset:
                        # Stale/drifted entity OBB far from gripper TCP: first try rematching a compact verified
                        # entity right at t_eff; otherwise zero c_local so no phantom lever arm is persisted (es-2r7).
                        rematched = None
                        rematched_eid: str | None = None
                        best_d_rematch = 0.09
                        for cand_eid, cand_st in head.entity_states_3d.items():
                            if getattr(cand_st, "visibility", "unknown") not in ("verified", "partial"):
                                continue
                            if not hasattr(cand_st, "obb") or float(np.max(cand_st.obb.extents_xyz_m)) > 0.35:
                                continue
                            c_w = np.asarray(cand_st.obb.center_xyz_m, dtype=np.float64)
                            d_c = float(np.linalg.norm(t_eff - c_w))
                            if d_c <= best_d_rematch:
                                best_d_rematch = d_c
                                rematched = cand_st.obb
                                rematched_eid = str(cand_eid)
                        if rematched is not None:
                            obb_w = rematched
                            rec_metrics["held_obb_rematched_entity_id"] = rematched_eid
                            rec_metrics["held_obb_stale_offset_m"] = round(raw_offset, 5)
                            eff_world_xyz = tuple(float(v) for v in obb_w.center_xyz_m)
                        else:
                            offset_clamped = True
                            rec_metrics["held_obb_offset_clamped"] = True
                            rec_metrics["held_obb_raw_offset_m"] = round(raw_offset, 5)
                            eff_world_xyz = (float(t_eff[0]), float(t_eff[1]), float(t_eff[2]))
                    c_local = (
                        np.zeros((3,), dtype=np.float64)
                        if offset_clamped
                        else (R_eff.T @ (np.asarray(obb_w.center_xyz_m, dtype=np.float64) - t_eff))
                    )
                    ext_eff = (
                        tuple(min(0.30, float(v)) for v in obb_w.extents_xyz_m)
                        if offset_clamped
                        else tuple(float(v) for v in obb_w.extents_xyz_m)
                    )
                    R_local = R_eff.T @ np.asarray(obb_w.rotation_3x3, dtype=np.float64).reshape(3, 3)
                    pa_local = R_eff.T @ np.asarray(obb_w.principal_axis_xyz, dtype=np.float64).reshape(3)
                    pa_norm = float(np.linalg.norm(pa_local))
                    if pa_norm > 1e-9:
                        pa_local = pa_local / pa_norm
                    rec_metrics["held_obb_tool_local"] = {
                        "center_xyz_m": [float(v) for v in c_local],
                        "extents_xyz_m": [float(v) for v in ext_eff],
                        "rotation_3x3": [[float(v) for v in row] for row in R_local],
                        "principal_axis_xyz": [float(v) for v in pa_local],
                        "up_alignment_cos": float(abs(pa_local[2])),
                    }

            rec = EntityLifecycleRecord(
                entity_id=eid,
                state="held_by_effector",
                world_xyz_m=eff_world_xyz,
                last_verified_cursor=prev.last_verified_cursor if prev is not None else head.cursor,
                last_station_xyyaw=head.station_xyyaw,
                age_revisions=0,
                fov_status="in_fov",
                observing_camera_id=None,
                effector_id=str(effector_id),
                reason="entity_marked_held_by_effector",
                metrics=rec_metrics,
            )
            self._store.commit_bundle(head.cursor, entity_lifecycles={eid: rec}, cause="physical_motion")
            return rec


    def mark_entity_released(
        self,
        entity_id: str,
        *,
        release_xyz_m: Sequence[float] | None = None,
        settling: bool = True,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Atomically transition ``entity_id`` out of ``held_by_effector`` into ``post_release_settling`` (or ``unknown``)."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eid = str(entity_id)
        with self._tracking_lock, self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, req_cursor)
            prev = head.entity_lifecycles.get(eid)
            prev_st = head.entity_states_3d.get(eid)
            if release_xyz_m is not None:
                arr = np.asarray(release_xyz_m, dtype=np.float64).reshape(3)
                rel_xyz: tuple[float, float, float] | None = (float(arr[0]), float(arr[1]), float(arr[2]))
            elif prev is not None and prev.world_xyz_m is not None:
                rel_xyz = prev.world_xyz_m
            elif prev_st is not None and hasattr(prev_st, "obb"):
                rel_xyz = tuple(float(v) for v in prev_st.obb.center_xyz_m)
            else:
                rel_xyz = None
            new_state = "post_release_settling" if settling else "unknown"
            rec = EntityLifecycleRecord(
                entity_id=eid,
                state=new_state,
                world_xyz_m=rel_xyz,
                last_verified_cursor=prev.last_verified_cursor if prev is not None else head.cursor,
                last_station_xyyaw=head.station_xyyaw,
                age_revisions=0,
                fov_status="in_fov" if rel_xyz is not None else "unknown",
                observing_camera_id=None,
                effector_id=None,
                reason="entity_released_entering_post_release_settling" if settling else "entity_released_pending_observation",
            )
            if settling:
                self._tracker_4d.notify_released(eid, anchor_xyz_m=rel_xyz)
            prev_tr = head.entity_tracks_4d.get(eid)
            tracks_upd = None
            if prev_tr is not None and isinstance(prev_tr, EntityTrack4D):
                tracks_upd = {
                    eid: EntityTrack4D(
                        entity_id=eid,
                        samples=prev_tr.samples,
                        current_velocity_xyz_mps=prev_tr.current_velocity_xyz_mps,
                        is_settling=bool(settling),
                        recent_events=prev_tr.recent_events,
                        metrics=prev_tr.metrics,
                    )
                }
            self._store.commit_bundle(
                head.cursor,
                entity_lifecycles={eid: rec},
                entity_tracks_4d=tracks_upd,
                cause="physical_motion",
            )
            return rec


    def align_vo_frame(
        self,
        frame: RGBDFrameInput | CalibratedRGBDFrame,
        *,
        dynamic_entities: Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> VOFrameAlignment:
        """Run read-only Schur-gated RGB-D visual odometry alignment for a single frame (lock-free w.r.t. `_lock`)."""
        frame = _coerce_rectified_frame(frame)
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            vo_ref_views = list(self._last_volumetric_views)
            vo_cam_views_fallback = None if vo_ref_views else dict(self._last_camera_views)
            dyn = dynamic_entities if dynamic_entities is not None else snap.entity_states_3d
            prev_ep_vo_views = list(self._prev_epoch_vo_ref_views) if not vo_ref_views and not vo_cam_views_fallback else []
            prev_ep_vo_dyn = dict(self._prev_epoch_vo_dyn) if prev_ep_vo_views else {}
        if not vo_ref_views and vo_cam_views_fallback:
            vo_ref_views = self._to_volumetric_views(vo_cam_views_fallback) or []
        used_prev_epoch_vo_ref = False
        if not vo_ref_views and prev_ep_vo_views:
            vo_ref_views = prev_ep_vo_views
            if dynamic_entities is None:
                dyn = prev_ep_vo_dyn
            used_prev_epoch_vo_ref = True
        T_in = _normalize_se3(frame.world_from_camera_4x4)
        v_ad = CalibratedViewAdapter(
            camera_id=frame.camera_id,
            rgb_u8=np.asarray(frame.rgb_u8, dtype=np.uint8),
            depth_m=np.asarray(frame.depth_m, dtype=np.float32),
            intrinsics_3x3=np.asarray(frame.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
            world_from_camera_4x4=T_in,
            min_depth_m=float(getattr(frame, "min_depth_m", 0.03)),
            max_depth_m=float(getattr(frame, "max_depth_m", 4.00)),
            valid_mask=frame.valid_mask,
            exclude_mask=frame.exclude_mask,
            camera_role=str(getattr(frame, "mount", "fixed_world")),
            far_plane_is_free_space=bool(getattr(frame, "far_plane_is_free_space", False)),
        )
        with self._vo_lock:
            if (self._vo_adapter.static_map_size == 0 or self._vo_last_ref_cursor != snap.cursor) and vo_ref_views:
                if used_prev_epoch_vo_ref:
                    self._vo_adapter.reset()
                for ref_v in vo_ref_views:
                    self._vo_adapter.register_static_reference(
                        ref_v,
                        ref_v.world_from_camera_4x4,
                        dynamic_entities=dyn,
                    )
                self._vo_last_ref_cursor = snap.cursor
            al = self._vo_adapter.align_frame(
                v_ad,
                pose_source=str(getattr(frame, "pose_source", "calibrated_known")),
                dynamic_entities=dyn,
                update_reference_on_success=False,
            )
        with self._lock:
            self._concurrency_counters["vo_alignments"] += 1
            if al.method == "abstained":
                self._concurrency_counters["vo_abstained_drops"] += 1
                self._last_vo_epoch_bridge = {
                    "epoch": int(snap.cursor.epoch),
                    "admitted": False,
                    "camera_id": str(frame.camera_id),
                    "T_old_from_cam": None,
                    "T_in": T_in,
                    "T_new_from_old": None,
                }
            else:
                T_aligned = al.pose_matrix()
                if T_aligned is not None:
                    T_new_from_old = T_in @ np.linalg.inv(T_aligned)
                    self._last_vo_epoch_bridge = {
                        "epoch": int(snap.cursor.epoch),
                        "admitted": True,
                        "camera_id": str(frame.camera_id),
                        "T_old_from_cam": T_aligned,
                        "T_in": T_in,
                        "T_new_from_old": T_new_from_old,
                    }
                    # Ordering B (`reset_scene` -> `align_vo_frame` -> `ingest_frames`): promote pending fixtures now!
                    ep_info = self._epoch_fixture_snapshots.get(int(snap.cursor.epoch))
                    if ep_info is not None and ep_info.get("vo_abstained"):
                        t_rev_b, t_pri_b = self._transform_fixture_baselines_se3(
                            ep_info["old_rev"],
                            ep_info["old_pri"],
                            T_new_from_old,
                            int(snap.cursor.epoch),
                            vo_aligned=True,
                        )
                        self._store._aux_revolute_baselines.update(t_rev_b)
                        self._store._aux_prismatic_baselines.update(t_pri_b)
                        ep_info.update(
                            {
                                "vo_abstained": False,
                                "vo_camera_id": str(frame.camera_id),
                                "T_old_from_cam": T_aligned,
                                "T_in_vo": T_in,
                                "refined": False,
                            }
                        )
        return al


    def track_step(
        self,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str, np.ndarray | Sequence[float]] | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        detect_intruders: bool = True,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> TrackingStepReceipt:
        """Fast-path 4D cross-time tracking tick committed atomically in one ``SceneStore`` revision (`revision + 1`).

        Decoupled from slow mapping & VO locks: snapshots head state briefly under ``_lock``,
        runs fast ROI tracking & intruder detection under ``_tracking_lock`` WITHOUT holding
        ``_lock``, and rebases cleanly if background mapping advanced head revision while tracking ran.
        """
        t_wall0 = time.perf_counter()
        if not frames:
            raise ValueError("track_step requires at least one RGBDFrameInput")
        frames = [_coerce_rectified_frame(fr) for fr in frames]
        norm_robot_capsules = normalize_world_capsules(robot_link_capsules_world)
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eff_ns = int(observation_ns) if observation_ns is not None else None

        # Step 1: Optional VO alignment under `_vo_lock` (never blocking `_lock` or `_mapping_lock`)
        has_vo = any(getattr(fr, "pose_source", "calibrated_known") != "calibrated_known" for fr in frames)
        vo_commit: dict[str, VOFrameAlignment] | None = None
        vol_views: list[CalibratedViewAdapter] = []

        if has_vo:
            with self._lock:
                vo_snap = self._store.snapshot()
                self._require_cursor(vo_snap, req_cursor)
                vo_ref_views = list(self._last_volumetric_views)
                vo_cam_views_fallback = None if vo_ref_views else dict(self._last_camera_views)
            if not vo_ref_views and vo_cam_views_fallback:
                vo_ref_views = self._to_volumetric_views(vo_cam_views_fallback) or []
            abstained_cnt = 0
            with self._vo_lock:
                if (self._vo_adapter.static_map_size == 0 or self._vo_last_ref_cursor != vo_snap.cursor) and vo_ref_views:
                    for ref_v in vo_ref_views:
                        self._vo_adapter.register_static_reference(
                            ref_v,
                            ref_v.world_from_camera_4x4,
                            dynamic_entities=vo_snap.entity_states_3d,
                        )
                    self._vo_last_ref_cursor = vo_snap.cursor
                for fr in frames:
                    T_in = _normalize_se3(fr.world_from_camera_4x4)
                    psrc = str(getattr(fr, "pose_source", "calibrated_known"))
                    v_ad = CalibratedViewAdapter(
                        camera_id=fr.camera_id,
                        rgb_u8=np.asarray(fr.rgb_u8, dtype=np.uint8),
                        depth_m=np.asarray(fr.depth_m, dtype=np.float32),
                        intrinsics_3x3=np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
                        world_from_camera_4x4=T_in,
                        min_depth_m=float(getattr(fr, "min_depth_m", 0.03)),
                        max_depth_m=float(getattr(fr, "max_depth_m", 4.00)),
                        valid_mask=fr.valid_mask,
                        exclude_mask=fr.exclude_mask,
                        camera_role=str(getattr(fr, "mount", "fixed_world")),
                        far_plane_is_free_space=bool(getattr(fr, "far_plane_is_free_space", False)),
                    )
                    if psrc != "calibrated_known":
                        al = self._vo_adapter.align_frame(
                            v_ad,
                            pose_source=psrc,
                            dynamic_entities=vo_snap.entity_states_3d,
                            update_reference_on_success=False,
                        )
                        if vo_commit is None:
                            vo_commit = {}
                        vo_commit[fr.camera_id] = al
                        if al.method == "abstained":
                            abstained_cnt += 1
                            continue
                        T_eff = al.pose_matrix()
                        if T_eff is not None:
                            v_ad = CalibratedViewAdapter(
                                camera_id=fr.camera_id,
                                rgb_u8=v_ad.rgb_u8,
                                depth_m=v_ad.depth_m,
                                intrinsics_3x3=v_ad.intrinsics_3x3,
                                world_from_camera_4x4=T_eff,
                                min_depth_m=v_ad.min_depth_m,
                                max_depth_m=v_ad.max_depth_m,
                                valid_mask=fr.valid_mask,
                                exclude_mask=fr.exclude_mask,
                                camera_role=v_ad.camera_role,
                                far_plane_is_free_space=bool(v_ad.far_plane_is_free_space),
                            )
                    vol_views.append(v_ad)
            with self._lock:
                if vo_commit:
                    self._concurrency_counters["vo_alignments"] += len(vo_commit)
                self._concurrency_counters["vo_abstained_drops"] += abstained_cnt
        else:
            for fr in frames:
                T_in = _normalize_se3(fr.world_from_camera_4x4)
                vol_views.append(
                    CalibratedViewAdapter(
                        camera_id=fr.camera_id,
                        rgb_u8=np.asarray(fr.rgb_u8, dtype=np.uint8),
                        depth_m=np.asarray(fr.depth_m, dtype=np.float32),
                        intrinsics_3x3=np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
                        world_from_camera_4x4=T_in,
                        min_depth_m=float(getattr(fr, "min_depth_m", 0.03)),
                        max_depth_m=float(getattr(fr, "max_depth_m", 4.00)),
                        valid_mask=fr.valid_mask,
                        exclude_mask=fr.exclude_mask,
                        camera_role=str(getattr(fr, "mount", "fixed_world")),
                        far_plane_is_free_space=bool(getattr(fr, "far_plane_is_free_space", False)),
                    )
                )

        # Step 2: Fast-path tracking compute under `_tracking_lock` WITHOUT holding `_lock`!
        with self._tracking_lock:
            with self._lock:
                base_head = self._store.snapshot()
                if req_cursor is not None:
                    try:
                        self._require_cursor(base_head, req_cursor)
                    except RevisionConflict:
                        self._concurrency_counters["revision_conflicts"] += 1
                        raise
                eff_clock = str(clock_id or self._last_clock_id)
                support_z_snap = float(self._last_support_plane_z_m)
                prev_tr_ns = self._last_track_obs_ns_by_clock.get(eff_clock)
                if eff_ns is not None and prev_tr_ns is not None and eff_ns < prev_tr_ns and req_cursor is None:
                    self._concurrency_counters["stale_tracking_dropped"] += 1
                    stale_iv = self._tracker_4d.step(
                        [],
                        next_cursor=base_head.cursor,
                        observation_ns=eff_ns,
                        sensor_clock_id=eff_clock,
                        prev_tracks=base_head.entity_tracks_4d,
                        prev_states_3d=base_head.entity_states_3d,
                        prev_lifecycles=base_head.entity_lifecycles,
                        entity_ids=(),
                        detect_intruders=False,
                    )["intruder_verdict"]
                    return TrackingStepReceipt(
                        cursor=base_head.cursor,
                        tracks=base_head.entity_tracks_4d,
                        events=(),
                        intruder_verdict=stale_iv,
                        latency_ms=(time.perf_counter() - t_wall0) * 1000.0,
                        metrics={"stale_dropped": True, "tracked_entity_count": len(base_head.entity_tracks_4d)},
                    )

            if not vol_views:
                # Every frame abstained by Schur VO -> record VO receipts only without mutating tracks/states!
                with self._lock:
                    cur_ab = self._store.snapshot()
                    if req_cursor is not None:
                        self._require_cursor(cur_ab, req_cursor)
                    elif cur_ab.cursor.epoch != base_head.cursor.epoch:
                        raise RevisionConflict("Scene reset during tracking step", cursor=cur_ab.cursor)
                    snap_ab = self._store.commit_bundle(cur_ab.cursor, vo_alignments=vo_commit, cause="observation")
                iv_ab = self._tracker_4d.step(
                    [],
                    next_cursor=snap_ab.cursor,
                    observation_ns=eff_ns,
                    sensor_clock_id=eff_clock,
                    prev_tracks=snap_ab.entity_tracks_4d,
                    prev_states_3d=snap_ab.entity_states_3d,
                    prev_lifecycles=snap_ab.entity_lifecycles,
                    entity_ids=(),
                    detect_intruders=False,
                )["intruder_verdict"]
                return TrackingStepReceipt(
                    cursor=snap_ab.cursor,
                    tracks=snap_ab.entity_tracks_4d,
                    events=(),
                    intruder_verdict=iv_ab,
                    latency_ms=(time.perf_counter() - t_wall0) * 1000.0,
                    metrics={"vo_all_abstained": True},
                )

            prov_next_cur = SceneCursor(base_head.cursor.scene_id, base_head.cursor.epoch, base_head.cursor.revision + 1)
            step_res = self._tracker_4d.step(
                vol_views,
                next_cursor=prov_next_cur,
                observation_ns=eff_ns,
                sensor_clock_id=eff_clock,
                prev_tracks=base_head.entity_tracks_4d,
                prev_states_3d=base_head.entity_states_3d,
                prev_lifecycles=base_head.entity_lifecycles,
                entity_ids=entity_ids,
                effector_poses_world=effector_poses_world,
                detect_intruders=detect_intruders,
                support_plane_z_m=support_z_snap,
                robot_link_capsules_world=norm_robot_capsules or None,
            )

            # Step 3: Sub-millisecond atomic commit under `_lock` (clean non-blocking rebase if mapping advanced head!)
            cause = "physical_motion" if step_res["events"] else "observation"
            rebased = False
            with self._lock:
                cur_head = self._store.snapshot()
                if cur_head.cursor.epoch != base_head.cursor.epoch:
                    self._concurrency_counters["revision_conflicts"] += 1
                    raise RevisionConflict("Scene reset during tracking step", cursor=cur_head.cursor)
                if req_cursor is not None:
                    try:
                        self._require_cursor(cur_head, req_cursor)
                    except RevisionConflict:
                        self._concurrency_counters["revision_conflicts"] += 1
                        raise
                final_next_cur = SceneCursor(cur_head.cursor.scene_id, cur_head.cursor.epoch, cur_head.cursor.revision + 1)
                tracks_commit = dict(step_res["tracks"]) if step_res["tracks"] else None
                if cur_head.cursor != base_head.cursor:
                    rebased = True
                    self._concurrency_counters["track_rebased_commits"] += 1
                    # Keep latest TrackSample4D cursor aligned with exact committed revision
                    if tracks_commit:
                        from dataclasses import replace as _dc_replace

                        for eid, tr in list(tracks_commit.items()):
                            if isinstance(tr, EntityTrack4D) and tr.samples and int(tr.samples[-1].revision) == int(prov_next_cur.revision):
                                new_samples = (*tr.samples[:-1], _dc_replace(tr.samples[-1], revision=int(final_next_cur.revision)))
                                tracks_commit[eid] = _dc_replace(tr, samples=new_samples)

                lc_commit: dict[str, EntityLifecycleRecord] = {}
                for eid, upd in step_res["lifecycle_updates"].items():
                    prev_lc = cur_head.entity_lifecycles.get(eid)
                    newly_ver = bool(upd.get("newly_verified", upd["state"] in ("in_fov_verified", "relocated_verified", "post_release_settling")))
                    last_cur = final_next_cur if newly_ver else (prev_lc.last_verified_cursor if prev_lc is not None else None)
                    age_rev = 0 if newly_ver else (max(0, final_next_cur.revision - last_cur.revision) if last_cur is not None else 0)
                    lc_commit[eid] = EntityLifecycleRecord(
                        entity_id=eid,
                        state=str(upd["state"]),
                        world_xyz_m=upd.get("world_xyz_m"),
                        last_verified_cursor=last_cur,
                        last_station_xyyaw=cur_head.station_xyyaw,
                        age_revisions=age_rev,
                        fov_status=str(upd.get("fov_status", "unknown")),
                        observing_camera_id=upd.get("observing_camera_id"),
                        effector_id=upd.get("effector_id"),
                        reason=str(upd.get("reason", "")),
                        metrics=dict(upd.get("metrics", {})),
                    )

                states_commit: dict[str, Any] | None = None
                if step_res["states_3d"] or base_head.entity_states_3d:
                    states_commit = dict(step_res["states_3d"])
                    if rebased and cur_head.entity_states_3d:
                        for ceid, cst in cur_head.entity_states_3d.items():
                            if ceid not in base_head.entity_states_3d and ceid not in states_commit and ceid not in lc_commit:
                                states_commit[ceid] = cst

                (
                    states_for_commit,
                    replace_states_for_commit,
                    lc_for_commit,
                    replace_lc_for_commit,
                    tracks_for_commit,
                    replace_tracks_for_commit,
                    _,
                    evicted_auto_ids,
                ) = self._compact_auto_entities_locked(
                    cur_head,
                    entity_states_3d=states_commit,
                    replace_entity_states_3d=False,
                    entity_lifecycles=lc_commit or None,
                    entity_tracks_4d=tracks_commit,
                )
                snap = self._store.commit_bundle(
                    cur_head.cursor,
                    entity_lifecycles=lc_for_commit,
                    replace_entity_lifecycles=replace_lc_for_commit,
                    entity_states_3d=states_for_commit,
                    replace_entity_states_3d=replace_states_for_commit,
                    entity_tracks_4d=tracks_for_commit,
                    replace_entity_tracks_4d=replace_tracks_for_commit,
                    vo_alignments=vo_commit,
                    cause=cause,
                )
                self._last_volumetric_views = list(vol_views)
                if eff_ns is not None:
                    self._last_track_obs_ns_by_clock[eff_clock] = eff_ns
                    self._last_obs_ns = max(self._last_obs_ns, eff_ns) if eff_clock == self._last_clock_id else eff_ns
                self._last_clock_id = eff_clock
                self._concurrency_counters["track_commits"] += 1

            total_ms = (time.perf_counter() - t_wall0) * 1000.0
            return TrackingStepReceipt(
                cursor=snap.cursor,
                tracks=tracks_commit or {},
                events=step_res["events"],
                intruder_verdict=step_res["intruder_verdict"],
                latency_ms=total_ms,
                metrics={
                    "cause": cause,
                    "tracked_entity_count": len(tracks_commit or {}),
                    "compute_ms": round(float(step_res["latency_ms"]), 4),
                    "rebased": rebased,
                    "evicted_auto_entity_count": int(len(evicted_auto_ids)),
                },
            )


    def track_step_fast(
        self,
        frames: Sequence[RGBDFrameInput | CalibratedRGBDFrame],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str, np.ndarray | Sequence[float]] | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        roi_radius_m: float = 0.18,
        stride: int = 4,
        retain_frames: bool = False,
        detect_intruders: bool = False,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ultra-low-latency (<2 ms p95) mid-primitive sub-step tracking tick.

        Skips surfel, planar, clearance-field rebuild, and RGB-D buffer copying (when
        ``retain_frames=False``) while strictly preserving the latest committed surfels,
        ``VolumetricClearanceField``, ``ReceptacleModel3D`` registry, and full entity graph so
        subsequent ``swept_clearance`` / ``entity_affordances`` / ``propose_drop_slots`` queries
        remain fully backed. Emits ``mid_flight_drop``, ``post_release_settled``, and
        ``planar_displacement`` physical events into ``SceneStore`` and ``scene.watcher``.
        """
        t_wall0 = time.perf_counter()
        if not frames:
            raise ValueError("track_step_fast requires at least one calibrated RGB-D frame")
        frames = [_coerce_rectified_frame(fr) for fr in frames]
        norm_robot_capsules = normalize_world_capsules(robot_link_capsules_world)
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eff_ns = int(observation_ns) if observation_ns is not None else None

        vol_views: list[CalibratedViewAdapter] = []
        for fr in frames:
            T_in = _normalize_se3(fr.world_from_camera_4x4)
            vol_views.append(
                CalibratedViewAdapter(
                    camera_id=fr.camera_id,
                    rgb_u8=np.asarray(fr.rgb_u8, dtype=np.uint8),
                    depth_m=np.asarray(fr.depth_m, dtype=np.float32),
                    intrinsics_3x3=np.asarray(fr.intrinsics_3x3, dtype=np.float64).reshape(3, 3),
                    world_from_camera_4x4=T_in,
                    min_depth_m=float(getattr(fr, "min_depth_m", 0.03)),
                    max_depth_m=float(getattr(fr, "max_depth_m", 4.00)),
                    valid_mask=fr.valid_mask,
                    exclude_mask=fr.exclude_mask,
                    camera_role=str(getattr(fr, "mount", "fixed_world")),
                    far_plane_is_free_space=bool(getattr(fr, "far_plane_is_free_space", False)),
                )
            )

        with self._tracking_lock:
            with self._lock:
                base_head = self._store.snapshot()
                if req_cursor is not None:
                    self._require_cursor(base_head, req_cursor)
                eff_clock = str(clock_id or self._last_clock_id)
                support_z_snap = float(self._last_support_plane_z_m)

            prov_next_cur = SceneCursor(base_head.cursor.scene_id, base_head.cursor.epoch, base_head.cursor.revision + 1)
            step_res = self._tracker_4d.step(
                vol_views,
                next_cursor=prov_next_cur,
                observation_ns=eff_ns,
                sensor_clock_id=eff_clock,
                prev_tracks=base_head.entity_tracks_4d,
                prev_states_3d=base_head.entity_states_3d,
                prev_lifecycles=base_head.entity_lifecycles,
                entity_ids=entity_ids,
                effector_poses_world=effector_poses_world,
                detect_intruders=bool(detect_intruders),
                support_plane_z_m=support_z_snap,
                robot_link_capsules_world=norm_robot_capsules or None,
                fast_mode=True,
                roi_radius_m=float(roi_radius_m),
                stride=max(1, int(stride)),
            )

            cause = "physical_motion" if step_res["events"] else "observation"
            with self._lock:
                cur_head = self._store.snapshot()
                if cur_head.cursor.epoch != base_head.cursor.epoch:
                    self._concurrency_counters["revision_conflicts"] += 1
                    raise RevisionConflict("Scene reset during fast tracking step", cursor=cur_head.cursor)
                if req_cursor is not None:
                    self._require_cursor(cur_head, req_cursor)
                final_next_cur = SceneCursor(cur_head.cursor.scene_id, cur_head.cursor.epoch, cur_head.cursor.revision + 1)
                tracks_commit = dict(step_res["tracks"]) if step_res["tracks"] else None
                lc_commit: dict[str, EntityLifecycleRecord] = {}
                for eid, upd in step_res["lifecycle_updates"].items():
                    prev_lc = cur_head.entity_lifecycles.get(eid)
                    newly_ver = bool(upd.get("newly_verified", upd["state"] in ("in_fov_verified", "relocated_verified", "post_release_settling")))
                    last_cur = final_next_cur if newly_ver else (prev_lc.last_verified_cursor if prev_lc is not None else None)
                    age_rev = 0 if newly_ver else (max(0, final_next_cur.revision - last_cur.revision) if last_cur is not None else 0)
                    lc_commit[eid] = EntityLifecycleRecord(
                        entity_id=eid,
                        state=str(upd["state"]),
                        world_xyz_m=upd.get("world_xyz_m"),
                        last_verified_cursor=last_cur,
                        last_station_xyyaw=cur_head.station_xyyaw,
                        age_revisions=age_rev,
                        fov_status=str(upd.get("fov_status", "unknown")),
                        observing_camera_id=upd.get("observing_camera_id"),
                        effector_id=upd.get("effector_id"),
                        reason=str(upd.get("reason", "")),
                        metrics=dict(upd.get("metrics", {})),
                    )
                # Strictly preserve all existing entity states while merging tracked updates
                states_commit: dict[str, Any] | None = None
                if step_res["states_3d"]:
                    states_commit = dict(cur_head.entity_states_3d)
                    states_commit.update(step_res["states_3d"])
                has_mutation = bool(lc_commit) or (states_commit is not None) or (tracks_commit is not None)
                evicted_fast_ids: tuple[str, ...] = ()
                if has_mutation:
                    (
                        states_for_commit_f,
                        replace_states_f,
                        lc_for_commit_f,
                        replace_lc_f,
                        tracks_for_commit_f,
                        replace_tracks_f,
                        _,
                        evicted_fast_ids,
                    ) = self._compact_auto_entities_locked(
                        cur_head,
                        entity_states_3d=states_commit,
                        replace_entity_states_3d=False,
                        entity_lifecycles=lc_commit or None,
                        entity_tracks_4d=tracks_commit,
                    )
                    snap = self._store.commit_bundle(
                        cur_head.cursor,
                        entity_lifecycles=lc_for_commit_f,
                        replace_entity_lifecycles=replace_lc_f,
                        entity_states_3d=states_for_commit_f,
                        replace_entity_states_3d=replace_states_f,
                        entity_tracks_4d=tracks_for_commit_f,
                        replace_entity_tracks_4d=replace_tracks_f,
                        cursor_kind="full_observation" if bool(retain_frames) else "ephemeral_substep",
                        cause=cause,
                    )
                    self._concurrency_counters["track_commits"] += 1
                    if not retain_frames:
                        self._ephemeral_cursor_keys.add((int(snap.cursor.epoch), int(snap.cursor.revision)))
                else:
                    snap = cur_head
                if retain_frames:
                    self._last_volumetric_views = list(vol_views)
                cursor_kind = "full_observation" if bool(retain_frames) else "ephemeral_substep"
                is_pinnable = bool(retain_frames)
                if eff_ns is not None:
                    self._last_track_obs_ns_by_clock[eff_clock] = eff_ns
                    self._last_obs_ns = max(self._last_obs_ns, eff_ns) if eff_clock == self._last_clock_id else eff_ns
                self._last_clock_id = eff_clock

        total_ms = (time.perf_counter() - t_wall0) * 1000.0
        tracked_summary: dict[str, dict[str, Any]] = {}
        for eid, tr in (tracks_commit or {}).items():
            last_s = tr.samples[-1] if tr.samples else None
            prev_s = tr.samples[-2] if len(tr.samples) >= 2 else None
            disp_m = (
                float(np.linalg.norm(np.asarray(last_s.centroid_xyz_m) - np.asarray(prev_s.centroid_xyz_m)))
                if (last_s is not None and prev_s is not None)
                else 0.0
            )
            tracked_summary[eid] = {
                "center_xyz_m": [round(float(v), 5) for v in last_s.centroid_xyz_m] if last_s is not None else None,
                "velocity_xyz_mps": (
                    [round(float(v), 5) for v in tr.current_velocity_xyz_mps]
                    if tr.current_velocity_xyz_mps is not None
                    else None
                ),
                "displacement_m": round(disp_m, 5),
                "state": last_s.lifecycle_state if last_s is not None else "unknown",
                "is_settling": bool(tr.is_settling),
            }
        return {
            "cursor": self._cursor_dict(snap.cursor),
            "cursor_kind": cursor_kind,
            "pinnable": is_pinnable,
            "events": [e.to_dict() for e in step_res["events"]],
            "tracked_entities": tracked_summary,
            "tracks": {eid: tr.to_dict() for eid, tr in (tracks_commit or {}).items()},
            "intruder_verdict": step_res["intruder_verdict"].to_dict(),
            "latency_ms": round(float(total_ms), 4),
            "metrics": {
                "fast_path": True,
                "cursor_kind": cursor_kind,
                "pinnable": is_pinnable,
                "empty_scene_noop": not has_mutation,
                "cause": cause,
                "tracked_entity_count": len(tracked_summary),
                "compute_ms": round(float(step_res["latency_ms"]), 4),
                "retained_frames": bool(retain_frames),
                "preserved_clearance_field": snap.clearance_field_ref is not None,
                "preserved_surface_count": len(snap.surfaces),
                "stride": max(1, int(stride)),
                "evicted_auto_entity_count": int(len(evicted_fast_ids)),
                "roi_radius_m": float(roi_radius_m),
            },
        }


    def get_entity_track(
        self,
        entity_id: str,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntityTrack4D | None:
        """Read the authoritative 4D trajectory track for ``entity_id`` from ``SceneStore``."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            tr = snap.entity_tracks_4d.get(str(entity_id))
            return tr if isinstance(tr, EntityTrack4D) else None

