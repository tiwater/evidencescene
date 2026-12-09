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


    def _commit_entity_held_with_cursor(
        self,
        entity_id: str,
        *,
        effector_id: str = "default",
        robot_id: str = "default",
        effector_pose_se3: np.ndarray | Sequence[Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> tuple[EntityLifecycleRecord, SceneCursor]:
        """Atomically record ``entity_id`` as ``held_by_effector`` and return ``(record, committed_cursor)``."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eid = str(entity_id)
        rid = str(robot_id or "default")
        eff_id = str(effector_id or "default")
        pending_rel: list[tuple[str, tuple[float, float, float] | None]] = []
        with self._tracking_lock:
            with self._lock:
                head = self._store.snapshot()
                self._require_cursor(head, req_cursor)
                eff_pose = effector_pose_se3
                if eff_pose is None:
                    eff_pose = self._snapshot_effector_pose_locked(head, robot_id=rid, effector_id=eff_id)
                rec = self._build_held_lifecycle_locked(
                    head,
                    eid,
                    effector_id=eff_id,
                    robot_id=rid,
                    effector_pose_se3=eff_pose,
                )
                lc_updates: dict[str, EntityLifecycleRecord] = {eid: rec}
                # Release any OTHER entity previously held on the exact same (robot_id, effector_id)
                prev_r_st = head.robot_states.get(rid)
                if isinstance(prev_r_st, Mapping) and isinstance(prev_r_st.get("effectors"), Mapping):
                    prev_e_st = prev_r_st["effectors"].get(eff_id)
                    prev_held = prev_e_st.get("held_entity_id") if isinstance(prev_e_st, Mapping) else None
                    if prev_held and str(prev_held) != eid:
                        prev_lc = head.entity_lifecycles.get(str(prev_held))
                        rel_xyz = prev_lc.world_xyz_m if prev_lc is not None else None
                        lc_updates[str(prev_held)] = EntityLifecycleRecord(
                            entity_id=str(prev_held),
                            state="post_release_settling",
                            world_xyz_m=rel_xyz,
                            last_verified_cursor=prev_lc.last_verified_cursor if prev_lc is not None else head.cursor,
                            last_station_xyyaw=head.station_xyyaw,
                            age_revisions=0,
                            fov_status="in_fov" if rel_xyz is not None else "unknown",
                            observing_camera_id=None,
                            effector_id=None,
                            reason="effector_replaced_held_entity",
                        )
                        pending_rel.append((str(prev_held), rel_xyz))
                robot_states_upd = self._sync_held_into_robot_states_locked(
                    head,
                    eid,
                    held=True,
                    effector_id=eff_id,
                    robot_id=rid,
                    effector_pose_se3=eff_pose,
                )
                snap = self._store.commit_bundle(
                    head.cursor,
                    entity_lifecycles=lc_updates,
                    robot_states=robot_states_upd,
                    cause="physical_motion",
                )
            for rel_eid, rel_xyz in pending_rel:
                self._tracker_4d.notify_released(rel_eid, anchor_xyz_m=rel_xyz)
            return rec, snap.cursor

    def mark_entity_held(
        self,
        entity_id: str,
        *,
        effector_id: str = "default",
        robot_id: str = "default",
        effector_pose_se3: np.ndarray | Sequence[Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Atomically record ``entity_id`` as ``held_by_effector`` and sync MVCC ``robot_states``."""
        rec, _ = self._commit_entity_held_with_cursor(
            entity_id,
            effector_id=effector_id,
            robot_id=robot_id,
            effector_pose_se3=effector_pose_se3,
            expected_cursor=expected_cursor,
            cursor=cursor,
        )
        return rec

    def _commit_entity_released_with_cursor(
        self,
        entity_id: str,
        *,
        release_xyz_m: Sequence[float] | None = None,
        settling: bool = True,
        robot_id: str | None = None,
        effector_id: str | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> tuple[EntityLifecycleRecord, SceneCursor]:
        """Atomically transition ``entity_id`` out of ``held_by_effector`` and return ``(record, committed_cursor)``."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eid = str(entity_id)
        with self._tracking_lock:
            with self._lock:
                head = self._store.snapshot()
                self._require_cursor(head, req_cursor)
                prev = head.entity_lifecycles.get(eid)
                prev_st = head.entity_states_3d.get(eid)
                holders: set[tuple[str, str]] = set()
                for cur_rid, raw_st in (head.robot_states or {}).items():
                    if not isinstance(raw_st, Mapping):
                        continue
                    cur_effs = raw_st.get("effectors")
                    if not isinstance(cur_effs, Mapping):
                        continue
                    for ceid, cest in cur_effs.items():
                        if isinstance(cest, Mapping) and cest.get("held_entity_id") == eid:
                            holders.add((str(cur_rid), str(ceid)))
                if not holders and prev is not None and prev.state == "held_by_effector":
                    prev_rid = str((prev.metrics or {}).get("robot_id") or "default")
                    prev_eid = str(prev.effector_id) if prev.effector_id is not None else "default"
                    holders.add((prev_rid, prev_eid))
                req_rid = str(robot_id) if robot_id is not None else None
                req_eid = str(effector_id) if effector_id is not None else None
                if holders and (req_rid is not None or req_eid is not None):
                    owner_match = any(
                        (req_rid is None or h_rid == req_rid) and (req_eid is None or h_eid == req_eid)
                        for h_rid, h_eid in holders
                    )
                    if not owner_match:
                        h_list = sorted(holders)
                        raise RevisionConflict(
                            f"Cannot release entity {eid!r} from ({req_rid or '*'}, {req_eid or '*'}): "
                            f"currently held by ({h_list[0][0]!r}, {h_list[0][1]!r})",
                            cursor=head.cursor,
                            details={
                                "reason": "release_owner_mismatch",
                                "entity_id": eid,
                                "requested_robot_id": req_rid,
                                "requested_effector_id": req_eid,
                                "holder_robot_id": h_list[0][0],
                                "holder_effector_id": h_list[0][1],
                                "holders": [[r, e] for r, e in h_list],
                            },
                        )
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
                robot_states_upd = self._sync_held_into_robot_states_locked(
                    head,
                    eid,
                    held=False,
                    scope_robot_id=robot_id,
                    scope_effector_id=effector_id,
                )
                snap = self._store.commit_bundle(
                    head.cursor,
                    entity_lifecycles={eid: rec},
                    entity_tracks_4d=tracks_upd,
                    robot_states=robot_states_upd,
                    cause="physical_motion",
                )
            if settling:
                self._tracker_4d.notify_released(eid, anchor_xyz_m=rel_xyz)
            return rec, snap.cursor

    def mark_entity_released(
        self,
        entity_id: str,
        *,
        release_xyz_m: Sequence[float] | None = None,
        settling: bool = True,
        robot_id: str | None = None,
        effector_id: str | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Atomically transition ``entity_id`` out of ``held_by_effector`` into ``post_release_settling`` (or ``unknown``)."""
        rec, _ = self._commit_entity_released_with_cursor(
            entity_id,
            release_xyz_m=release_xyz_m,
            settling=settling,
            robot_id=robot_id,
            effector_id=effector_id,
            expected_cursor=expected_cursor,
            cursor=cursor,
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
        with self._lock:
            snap, vo_ref_views, vo_cam_views_fallback = self._resolve_volumetric_views_for_query_locked(
                expected_cursor=expected_cursor,
                cursor=cursor,
            )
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
                    # Ordering B (`reset_scene` -> `align_vo_frame` -> `ingest_frames`): stage transformed fixtures
                    # in `ep_info` without mutating SceneStore during read-only `align_vo_frame`!
                    ep_info = self._epoch_fixture_snapshots.get(int(snap.cursor.epoch))
                    if ep_info is not None and ep_info.get("vo_abstained"):
                        t_rev_b, t_pri_b = self._transform_fixture_baselines_se3(
                            ep_info["old_rev"],
                            ep_info["old_pri"],
                            T_new_from_old,
                            int(snap.cursor.epoch),
                            vo_aligned=True,
                        )
                        ep_info.update(
                            {
                                "vo_abstained": False,
                                "vo_camera_id": str(frame.camera_id),
                                "T_old_from_cam": T_aligned,
                                "T_in_vo": T_in,
                                "pending_rev": t_rev_b,
                                "pending_pri": t_pri_b,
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
        effector_poses_world: Mapping[str | tuple[str, str], np.ndarray | Sequence[float]] | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        robot_state: Any | None = None,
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
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eff_ns = int(observation_ns) if observation_ns is not None else None
        norm_robot_capsules, effector_poses_world, _ = self._resolve_ingest_robot_inputs(
            robot_state,
            robot_link_capsules_world,
            effector_poses_world,
            None,
            bundle_clock_id=str(clock_id or self._last_clock_id),
            bundle_observation_ns=eff_ns if eff_ns is not None else self._last_obs_ns,
        )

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

                rs_delta_t, rs_lc_t, rs_tr_t, rs_station_t, pending_rel_t = (
                    self._reconcile_tracker_drops_and_robot_state_locked(
                        cur_head,
                        lc_commit,
                        robot_state,
                        bundle_clock_id=eff_clock,
                        bundle_observation_ns=eff_ns if eff_ns is not None else self._last_obs_ns,
                    )
                )
                if rs_lc_t:
                    lc_commit.update(rs_lc_t)
                if rs_tr_t:
                    tracks_commit = {**(tracks_commit or {}), **rs_tr_t}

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
                    station_xyyaw=rs_station_t,
                    robot_states=rs_delta_t,
                    cause=cause,
                )
                self._apply_evicted_auto_entities_locked(evicted_auto_ids)
                if snap.robot_states:
                    self._last_robot_link_capsules_world = self._snapshot_robot_capsules_locked(snap)
                elif norm_robot_capsules:
                    self._last_robot_link_capsules_world = norm_robot_capsules
                self._last_volumetric_views = list(vol_views)
                if eff_ns is not None:
                    self._last_track_obs_ns_by_clock[eff_clock] = eff_ns
                    self._last_obs_ns = max(self._last_obs_ns, eff_ns) if eff_clock == self._last_clock_id else eff_ns
                self._last_clock_id = eff_clock
                self._concurrency_counters["track_commits"] += 1

            for rel_eid, rel_xyz in pending_rel_t:
                self._tracker_4d.notify_released(rel_eid, anchor_xyz_m=rel_xyz)
            if evicted_auto_ids:
                self._tracker_4d.evict_entities(evicted_auto_ids)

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
        effector_poses_world: Mapping[str | tuple[str, str], np.ndarray | Sequence[float]] | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        robot_state: Any | None = None,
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
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        eff_ns = int(observation_ns) if observation_ns is not None else None
        norm_robot_capsules, effector_poses_world, _ = self._resolve_ingest_robot_inputs(
            robot_state,
            robot_link_capsules_world,
            effector_poses_world,
            None,
            bundle_clock_id=str(clock_id or self._last_clock_id),
            bundle_observation_ns=eff_ns if eff_ns is not None else self._last_obs_ns,
        )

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
                if cur_head.cursor != base_head.cursor and tracks_commit:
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
                # Strictly preserve all existing entity states while merging tracked updates
                states_commit: dict[str, Any] | None = None
                if step_res["states_3d"]:
                    states_commit = dict(cur_head.entity_states_3d)
                    states_commit.update(step_res["states_3d"])
                rs_delta_f, rs_lc_f, rs_tr_f, rs_station_f, pending_rel_f = (
                    self._reconcile_tracker_drops_and_robot_state_locked(
                        cur_head,
                        lc_commit,
                        robot_state,
                        bundle_clock_id=eff_clock,
                        bundle_observation_ns=eff_ns if eff_ns is not None else self._last_obs_ns,
                    )
                )
                if rs_lc_f:
                    lc_commit.update(rs_lc_f)
                if rs_tr_f:
                    tracks_commit = {**(tracks_commit or {}), **rs_tr_f}
                has_mutation = bool(lc_commit) or (states_commit is not None) or (tracks_commit is not None) or (rs_delta_f is not None)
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
                        station_xyyaw=rs_station_f,
                        robot_states=rs_delta_f,
                        cursor_kind="full_observation" if bool(retain_frames) else "ephemeral_substep",
                        cause=cause,
                    )
                    self._apply_evicted_auto_entities_locked(evicted_fast_ids)
                    if snap.robot_states:
                        self._last_robot_link_capsules_world = self._snapshot_robot_capsules_locked(snap)
                    elif norm_robot_capsules:
                        self._last_robot_link_capsules_world = norm_robot_capsules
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

            for rel_eid, rel_xyz in pending_rel_f:
                self._tracker_4d.notify_released(rel_eid, anchor_xyz_m=rel_xyz)
            if evicted_fast_ids:
                self._tracker_4d.evict_entities(evicted_fast_ids)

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
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = SceneCursor.from_any(cursor, default_scene_id=head.cursor.scene_id)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Requested cursor belongs to a different or reset epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict(
                        f"Requested historical cursor revision {q_cur.revision} has been evicted",
                        cursor=head.cursor,
                    )
            else:
                snap = head
            tr = snap.entity_tracks_4d.get(str(entity_id))
            return tr if isinstance(tr, EntityTrack4D) else None

