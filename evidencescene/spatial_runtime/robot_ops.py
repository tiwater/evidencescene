"""First-class MVCC geometric robot morphology, dynamic kinematics, held-entity sync, and whole-arm clearance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np

from evidencescene.protocol.robot import UNSET, EffectorState, RobotSpec, RobotState
from evidencescene.spatial_runtime.types import _normalize_se3
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    RevisionConflict,
    SceneCursor,
    SpatialSnapshot,
    _UNSET,
)
from evidencescene.volumetric import (
    Capsule3D,
    EntityTrack4D,
    OrientedBox3D,
    SweptCollisionVerdict,
    VolumetricClearanceField,
    normalize_world_capsules,
)


class RobotOpsMixin:
    """Mixin adding first-class MVCC ``RobotSpec``/``RobotState`` and whole-arm swept clearance."""

    def _build_held_lifecycle_locked(
        self,
        head: SpatialSnapshot,
        entity_id: str,
        *,
        effector_id: str = "default",
        effector_pose_se3: Any = None,
    ) -> EntityLifecycleRecord:
        """Build a ``held_by_effector`` lifecycle record with rigid tool-local OBB (caller holds ``_lock``)."""
        eid = str(entity_id)
        prev = head.entity_lifecycles.get(eid)
        prev_st = head.entity_states_3d.get(eid)
        prev_xyz = (
            prev.world_xyz_m
            if prev is not None and prev.world_xyz_m is not None
            else (
                tuple(float(v) for v in prev_st.obb.center_xyz_m)
                if prev_st is not None and hasattr(prev_st, "obb")
                else None
            )
        )
        if prev_st is None and prev_xyz is not None and head.entity_states_3d:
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

        return EntityLifecycleRecord(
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

    def _sync_held_into_robot_states_locked(
        self,
        head: SpatialSnapshot,
        entity_id: str,
        *,
        held: bool,
        effector_id: str = "default",
        robot_id: str = "default",
        effector_pose_se3: Any = None,
    ) -> dict[str, Any] | None:
        """Synchronize ``entity_lifecycles`` held transitions into ``SpatialSnapshot.robot_states``."""
        eid = str(entity_id)
        eff_id = str(effector_id or "default")
        rid = str(robot_id or "default")
        updates: dict[str, Any] = {}

        if held:
            # First clear entity_id from any OTHER robot/effector that previously held it
            for other_rid, raw_st in head.robot_states.items():
                if not isinstance(raw_st, Mapping):
                    continue
                other_effs = raw_st.get("effectors")
                if not isinstance(other_effs, Mapping):
                    continue
                changed_other = False
                new_other_effs: dict[str, Any] = {}
                for oeid, oest in other_effs.items():
                    if (
                        isinstance(oest, Mapping)
                        and oest.get("held_entity_id") == eid
                        and (str(other_rid) != rid or str(oeid) != eff_id)
                    ):
                        new_other_effs[str(oeid)] = {**dict(oest), "held_entity_id": None}
                        changed_other = True
                    else:
                        new_other_effs[str(oeid)] = dict(oest) if isinstance(oest, Mapping) else oest
                if changed_other:
                    updates[str(other_rid)] = {**dict(raw_st), "effectors": new_other_effs}

            base_raw = updates.get(rid) or head.robot_states.get(rid)
            if isinstance(base_raw, Mapping):
                st_dict = dict(base_raw)
                effs = {str(k): dict(v) if isinstance(v, Mapping) else v for k, v in (st_dict.get("effectors") or {}).items()}
            else:
                st_dict = {
                    "robot_id": rid,
                    "base_pose_xyyaw": None,
                    "link_capsules_world": [],
                    "effectors": {},
                    "timestamp_ns": None,
                    "clock_id": None,
                }
                effs = {}

            prev_eff = dict(
                effs.get(eff_id)
                or {
                    "pose_se3": None,
                    "jaw_width_m": None,
                    "held_entity_id": None,
                }
            )
            prev_eff["held_entity_id"] = eid
            if effector_pose_se3 is not None:
                prev_eff["pose_se3"] = _normalize_se3(effector_pose_se3).tolist()
            effs[eff_id] = prev_eff
            st_dict["effectors"] = effs
            updates[rid] = st_dict
            return updates

        # Release: clear held_entity_id on whichever robot/effector currently holds eid
        for cur_rid, raw_st in head.robot_states.items():
            if not isinstance(raw_st, Mapping):
                continue
            cur_effs = raw_st.get("effectors")
            if not isinstance(cur_effs, Mapping):
                continue
            changed = False
            new_effs: dict[str, Any] = {}
            for ceid, cest in cur_effs.items():
                if isinstance(cest, Mapping) and cest.get("held_entity_id") == eid:
                    new_effs[str(ceid)] = {**dict(cest), "held_entity_id": None}
                    changed = True
                else:
                    new_effs[str(ceid)] = dict(cest) if isinstance(cest, Mapping) else cest
            if changed:
                updates[str(cur_rid)] = {**dict(raw_st), "effectors": new_effs}
        return updates or None

    def _prepare_robot_state_commit_locked(
        self,
        head: SpatialSnapshot,
        robot_state: RobotState | Mapping[str, Any],
    ) -> tuple[
        dict[str, Any],
        dict[str, EntityLifecycleRecord],
        dict[str, Any] | None,
        tuple[float, float, float] | object,
        tuple[Capsule3D, ...],
        dict[str, np.ndarray],
    ]:
        """Normalize/merge incoming ``RobotState`` and compute atomic held-entity lifecycle sync deltas."""
        incoming = robot_state if isinstance(robot_state, RobotState) else RobotState.from_payload(robot_state)
        rid = incoming.robot_id
        prev_raw = head.robot_states.get(rid)
        prev_dict = dict(prev_raw) if isinstance(prev_raw, Mapping) else None

        if incoming.base_pose_xyyaw is not None:
            merged_base = list(incoming.base_pose_xyyaw)
            station_upd: tuple[float, float, float] | object = incoming.base_pose_xyyaw
        elif prev_dict is not None and prev_dict.get("base_pose_xyyaw") is not None:
            merged_base = list(prev_dict["base_pose_xyyaw"])
            station_upd = _UNSET
        else:
            merged_base = None
            station_upd = _UNSET

        if incoming.link_capsules_world is not None:
            merged_caps = [dict(c) for c in incoming.link_capsules_world]
        elif prev_dict is not None and prev_dict.get("link_capsules_world") is not None:
            merged_caps = [dict(c) for c in prev_dict["link_capsules_world"]]
        else:
            merged_caps = []

        prev_effs: dict[str, dict[str, Any]] = {}
        if prev_dict is not None and isinstance(prev_dict.get("effectors"), Mapping):
            for k, v in prev_dict["effectors"].items():
                if isinstance(v, Mapping):
                    prev_effs[str(k)] = dict(v)

        merged_effs: dict[str, dict[str, Any]] = {k: dict(v) for k, v in prev_effs.items()}
        lc_updates: dict[str, EntityLifecycleRecord] = {}
        tracks_updates: dict[str, Any] = {}

        for eid, eff_st in incoming.effectors.items():
            prev_e = prev_effs.get(eid)
            prev_held = prev_e.get("held_entity_id") if prev_e is not None else None
            pose_payload = (
                [list(r) for r in eff_st.pose_se3]
                if eff_st.pose_se3 is not None
                else (prev_e.get("pose_se3") if prev_e is not None else None)
            )
            jaw_val = (
                float(eff_st.jaw_width_m)
                if eff_st.jaw_width_m is not None
                else (prev_e.get("jaw_width_m") if prev_e is not None else None)
            )
            if eff_st.held_entity_id is UNSET:
                new_held = prev_held
            else:
                new_held = eff_st.held_entity_id
            merged_effs[eid] = {
                "pose_se3": pose_payload,
                "jaw_width_m": jaw_val,
                "held_entity_id": new_held,
            }

            if prev_held and prev_held != new_held:
                prev_lc = head.entity_lifecycles.get(str(prev_held))
                prev_st = head.entity_states_3d.get(str(prev_held))
                rel_xyz: tuple[float, float, float] | None = None
                if pose_payload is not None:
                    rel_xyz = (float(pose_payload[0][3]), float(pose_payload[1][3]), float(pose_payload[2][3]))
                elif prev_lc is not None and prev_lc.world_xyz_m is not None:
                    rel_xyz = prev_lc.world_xyz_m
                elif prev_st is not None and hasattr(prev_st, "obb"):
                    rel_xyz = tuple(float(v) for v in prev_st.obb.center_xyz_m)
                lc_updates[str(prev_held)] = EntityLifecycleRecord(
                    entity_id=str(prev_held),
                    state="post_release_settling",
                    world_xyz_m=rel_xyz,
                    last_verified_cursor=prev_lc.last_verified_cursor if prev_lc is not None else head.cursor,
                    last_station_xyyaw=incoming.base_pose_xyyaw or head.station_xyyaw,
                    age_revisions=0,
                    fov_status="in_fov" if rel_xyz is not None else "unknown",
                    observing_camera_id=None,
                    effector_id=None,
                    reason="robot_state_effector_released_entity",
                )
                self._tracker_4d.notify_released(str(prev_held), anchor_xyz_m=rel_xyz)
                prev_tr = head.entity_tracks_4d.get(str(prev_held))
                if prev_tr is not None and isinstance(prev_tr, EntityTrack4D):
                    tracks_updates[str(prev_held)] = EntityTrack4D(
                        entity_id=str(prev_held),
                        samples=prev_tr.samples,
                        current_velocity_xyz_mps=prev_tr.current_velocity_xyz_mps,
                        is_settling=True,
                        recent_events=prev_tr.recent_events,
                        metrics=prev_tr.metrics,
                    )

            if new_held:
                cur_lc = head.entity_lifecycles.get(str(new_held))
                if new_held != prev_held or cur_lc is None or cur_lc.state != "held_by_effector":
                    lc_updates[str(new_held)] = self._build_held_lifecycle_locked(
                        head,
                        str(new_held),
                        effector_id=eid,
                        effector_pose_se3=pose_payload,
                    )
                elif pose_payload is not None:
                    T_eff = _normalize_se3(pose_payload)
                    new_m = dict(cur_lc.metrics)
                    new_m["effector_pose_se3"] = T_eff.tolist()
                    lc_updates[str(new_held)] = EntityLifecycleRecord(
                        entity_id=cur_lc.entity_id,
                        state="held_by_effector",
                        world_xyz_m=(float(T_eff[0, 3]), float(T_eff[1, 3]), float(T_eff[2, 3])),
                        last_verified_cursor=cur_lc.last_verified_cursor,
                        last_station_xyyaw=incoming.base_pose_xyyaw or cur_lc.last_station_xyyaw,
                        age_revisions=0,
                        fov_status="in_fov",
                        observing_camera_id=None,
                        effector_id=eid,
                        reason=cur_lc.reason,
                        metrics=new_m,
                    )

        merged_payload: dict[str, Any] = {
            "robot_id": rid,
            "base_pose_xyyaw": merged_base,
            "link_capsules_world": merged_caps,
            "effectors": merged_effs,
            "timestamp_ns": (
                int(incoming.timestamp_ns)
                if incoming.timestamp_ns is not None
                else (prev_dict.get("timestamp_ns") if prev_dict is not None else None)
            ),
            "clock_id": (
                str(incoming.clock_id)
                if incoming.clock_id is not None
                else (prev_dict.get("clock_id") if prev_dict is not None else None)
            ),
        }

        norm_caps = normalize_world_capsules(merged_caps)
        eff_poses_world: dict[str, np.ndarray] = {}
        for eid, est in merged_effs.items():
            raw_p = est.get("pose_se3")
            if raw_p is not None:
                eff_poses_world[eid] = _normalize_se3(raw_p)

        return (
            {rid: merged_payload},
            lc_updates,
            tracks_updates or None,
            station_upd,
            norm_caps,
            eff_poses_world,
        )

    def _resolve_ingest_robot_inputs(
        self,
        robot_state: RobotState | Mapping[str, Any] | None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None,
        effector_poses_world: Mapping[str, np.ndarray | Sequence[float]] | None,
        station_xyyaw: tuple[float, float, float] | None,
    ) -> tuple[
        tuple[Capsule3D, ...],
        Mapping[str, np.ndarray | Sequence[float]] | None,
        tuple[float, float, float] | None,
    ]:
        """Derive link capsules, effector poses, and base pose from ``robot_state`` (or carried-forward MVCC head)."""
        caps = normalize_world_capsules(robot_link_capsules_world)
        effs = dict(effector_poses_world) if effector_poses_world is not None else None
        st = station_xyyaw
        explicit_caps = robot_link_capsules_world is not None
        if robot_state is not None:
            rs = robot_state if isinstance(robot_state, RobotState) else RobotState.from_payload(robot_state)
            if not explicit_caps and rs.link_capsules_world is not None:
                caps = normalize_world_capsules(rs.link_capsules_world)
                explicit_caps = True
            if st is None and rs.base_pose_xyyaw is not None:
                st = rs.base_pose_xyyaw
            if rs.effectors:
                eff_map: dict[str, Any] = dict(effs) if effs is not None else {}
                for eid, est in rs.effectors.items():
                    if est.pose_se3 is not None and eid not in eff_map:
                        eff_map[eid] = np.asarray(est.pose_se3, dtype=np.float64)
                effs = eff_map or effs
        if not explicit_caps:
            with self._lock:
                head = self._store.snapshot()
                caps = self._snapshot_robot_capsules_locked(head)
        return caps, effs, st

    def _snapshot_robot_capsules_locked(
        self,
        snap: SpatialSnapshot,
        *,
        robot_id: str | None = None,
    ) -> tuple[Capsule3D, ...]:
        """Collect cursor-pinned world link capsules from ``snap.robot_states`` (MVCC time-travel accurate)."""
        raw_caps: list[Any] = []
        if snap.robot_states:
            if robot_id is not None:
                st = snap.robot_states.get(str(robot_id))
                if isinstance(st, Mapping) and st.get("link_capsules_world"):
                    raw_caps.extend(st["link_capsules_world"])
            else:
                for st in snap.robot_states.values():
                    if isinstance(st, Mapping) and st.get("link_capsules_world"):
                        raw_caps.extend(st["link_capsules_world"])
            return normalize_world_capsules(raw_caps)
        head = self._store.snapshot()
        if snap.cursor == head.cursor:
            return self._last_robot_link_capsules_world
        return ()

    def _snapshot_effector_pose_locked(
        self,
        snap: SpatialSnapshot,
        *,
        robot_id: str = "default",
        effector_id: str = "default",
    ) -> np.ndarray | None:
        raw_st = snap.robot_states.get(str(robot_id))
        if not isinstance(raw_st, Mapping) and len(snap.robot_states) == 1:
            raw_st = next(iter(snap.robot_states.values()))
        if not isinstance(raw_st, Mapping):
            return None
        effs = raw_st.get("effectors")
        if not isinstance(effs, Mapping):
            return None
        est = effs.get(str(effector_id))
        if not isinstance(est, Mapping) and len(effs) == 1:
            est = next(iter(effs.values()))
        if not isinstance(est, Mapping) or est.get("pose_se3") is None:
            return None
        return _normalize_se3(est["pose_se3"])

    def upsert_robot(
        self,
        spec: RobotSpec | Mapping[str, Any],
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register or update static geometric robot morphology in ``SceneStore``."""
        spec_obj = spec if isinstance(spec, RobotSpec) else RobotSpec.from_payload(spec)
        payload = spec_obj.to_payload()
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            snap = self._store.commit_bundle(
                head.cursor,
                robot_specs={spec_obj.robot_id: payload},
                cause="observation",
            )
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "status": "ok",
                "robot_id": spec_obj.robot_id,
                "robot_spec": payload,
            }

    def update_robot(
        self,
        state: RobotState | Mapping[str, Any],
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically commit dynamic robot Cartesian kinematics & sync held-entity lifecycles."""
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._tracking_lock, self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, req_cursor)
            rs_delta, lc_upd, tr_upd, st_upd, norm_caps, _ = self._prepare_robot_state_commit_locked(head, state)
            rid = next(iter(rs_delta.keys()))
            snap = self._store.commit_bundle(
                head.cursor,
                robot_states=rs_delta,
                entity_lifecycles=lc_upd or None,
                entity_tracks_4d=tr_upd,
                station_xyyaw=st_upd,
                cause="physical_motion",
            )
            self._last_robot_link_capsules_world = norm_caps
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "status": "ok",
                "robot_id": rid,
                "robot_state": rs_delta[rid],
                "synced_entity_lifecycles": {k: v.to_dict() for k, v in lc_upd.items()},
            }

    def check_whole_arm_clearance(
        self,
        link_capsule_frames: Sequence[Sequence[Capsule3D | Mapping[str, Any]]],
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        held_obb: OrientedBox3D | str | None = None,
        effector_poses_world: Sequence[np.ndarray | Sequence[Any]] | None = None,
        held_entity_ids: Sequence[str] = (),
        held_exclusion_radius_m: float = 0.0,
        exclude_initial_held_volume: bool = True,
        held_obb_frame: str = "world",
        auto_exclude_held_lifecycle: bool = True,
        max_link_rotation_rad: float = 0.65,
        step_m: float = 0.025,
        safety_margin_m: float = 0.008,
        exclude_entity_ids: Sequence[str] = (),
        unknown_policy: str = "conservative",
        min_observed_free_ratio: float = 0.85,
        ray_free_margin_m: float = 0.012,
        exclude_support_plane_m: float | None = None,
        support_plane_z_m: float | None = None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        use_merged_region_memory: bool = True,
        exclude_goal_radius_m: float = 0.0,
        exclude_target_xyz_m: Sequence[float] | None = None,
    ) -> SweptCollisionVerdict:
        """Read-only tri-state 3D whole-arm swept clearance over a sequence of FK world link-capsule frames."""
        target_field_version: int | None = None
        lazy_views = None
        ephemeral_views = None
        cf_voxel_size_m = float(self._clearance_field.voxel_size_m)
        with self._lock:
            head = self._store.snapshot()
            if expected_cursor is not None:
                self._require_cursor(head, expected_cursor)
                snap = head
            elif cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Queried cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                hist_snap = self._store.snapshot_at(q_cur)
                if hist_snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
                snap = hist_snap
            else:
                snap = head

            if snap.clearance_field_ref is not None:
                target_field_version = int(snap.clearance_field_ref.owner_version)
                if not self._clearance_field.has_version(target_field_version):
                    raise RevisionConflict(
                        f"Clearance field version {target_field_version} for cursor revision {snap.cursor.revision} has been evicted",
                        cursor=head.cursor,
                    )
            elif snap.cursor == head.cursor and self._clearance_field.occupied_voxel_count == 0:
                if self._last_volumetric_views or self._last_camera_views:
                    lazy_views = list(self._last_volumetric_views) or self._to_volumetric_views(self._last_camera_views)
            else:
                hist_views = self._lookup_rgbd_views_locked(snap.cursor)
                if not hist_views:
                    raise RevisionConflict(
                        "Requested historical cursor has no retained clearance field or RGB-D views",
                        cursor=head.cursor,
                    )
                ephemeral_views = self._to_volumetric_views(hist_views)
                if not ephemeral_views:
                    raise RevisionConflict(
                        "Requested historical cursor has no usable RGB-D depth views for whole-arm clearance",
                        cursor=head.cursor,
                    )
            entity_states = snap.entity_states_3d
            eff_support_z = float(support_plane_z_m) if support_plane_z_m is not None else float(self._last_support_plane_z_m)
            stored_robot_capsules = self._snapshot_robot_capsules_locked(snap)
            cur = snap.cursor
            auto_held_ids: list[str] = []
            if bool(auto_exclude_held_lifecycle):
                for lc_eid, lc_rec in snap.entity_lifecycles.items():
                    if lc_rec.state == "held_by_effector":
                        auto_held_ids.append(str(lc_eid))
                for r_st in snap.robot_states.values():
                    if isinstance(r_st, Mapping) and isinstance(r_st.get("effectors"), Mapping):
                        for e_st in r_st["effectors"].values():
                            if isinstance(e_st, Mapping) and e_st.get("held_entity_id"):
                                auto_held_ids.append(str(e_st["held_entity_id"]))
            resolved_held_obb: OrientedBox3D | None = None
            resolved_held_frame = str(held_obb_frame)
            if isinstance(held_obb, str):
                h_eid = str(held_obb).strip()
                if h_eid:
                    auto_held_ids.append(h_eid)
                    st_h = snap.entity_states_3d.get(h_eid)
                    if st_h is not None:
                        resolved_held_obb = st_h.obb
                        resolved_held_frame = "world"
                    else:
                        lc_h = snap.entity_lifecycles.get(h_eid)
                        if lc_h is not None and isinstance(lc_h.metrics, Mapping) and lc_h.metrics.get("held_obb_local"):
                            raw_ho = lc_h.metrics["held_obb_local"]
                            resolved_held_obb = OrientedBox3D(
                                center_xyz_m=tuple(float(v) for v in raw_ho["center_xyz_m"]),
                                extents_xyz_m=tuple(float(v) for v in raw_ho["extents_xyz_m"]),
                                rotation_3x3=tuple(tuple(float(x) for x in r) for r in raw_ho["rotation_3x3"]),
                            )
                            resolved_held_frame = "tool"
            elif isinstance(held_obb, OrientedBox3D):
                resolved_held_obb = held_obb
            eff_held_ids = tuple(dict.fromkeys([*(str(e) for e in held_entity_ids), *auto_held_ids]))
            raw_region_mems: list[tuple[str, tuple[float, float, float, float, float, float], Mapping[str, Any]]] = []
            if bool(use_merged_region_memory) and self._store._aux_region_interiors:
                for rid_m, hist_m in self._store._aux_region_interiors.items():
                    best_m = None
                    for cand_m in hist_m:
                        obs_c = getattr(cand_m, "observation_cursor", None)
                        if obs_c is None or obs_c.epoch != cur.epoch or obs_c.revision > cur.revision:
                            continue
                        max_age_m = getattr(cand_m, "max_age_revisions", None)
                        if max_age_m is not None and (cur.revision - obs_c.revision) > int(max_age_m):
                            continue
                        if best_m is None or obs_c.revision >= best_m.observation_cursor.revision:
                            best_m = cand_m
                    if best_m is not None and best_m.views:
                        ib_m = best_m.interior_bounds_xy_m
                        fl_m = float(best_m.floor_z_m)
                        rm_m = float(best_m.rim_z_m)
                        b6 = (
                            float(ib_m[0]) - 0.015,
                            float(ib_m[1]) + 0.015,
                            float(ib_m[2]) - 0.015,
                            float(ib_m[3]) + 0.015,
                            fl_m - 0.015,
                            max(rm_m + 0.08, fl_m + 0.28),
                        )
                        raw_region_mems.append((str(rid_m), b6, dict(best_m.views)))

        region_free_memories: list[dict[str, Any]] = []
        for rid_m, b6_m, views_m in raw_region_mems:
            v_ad_m = self._to_volumetric_views(views_m)
            if v_ad_m:
                region_free_memories.append({"region_id": rid_m, "bounds_xyz_m": b6_m, "views": tuple(v_ad_m)})

        query_robot_capsules = normalize_world_capsules(robot_link_capsules_world)
        eff_robot_capsules = query_robot_capsules if robot_link_capsules_world is not None else stored_robot_capsules

        if ephemeral_views is not None:
            ephemeral_cf = VolumetricClearanceField(voxel_size_m=cf_voxel_size_m)
            ep_stride = 1 if max((max(v.depth_m.shape[:2]) for v in ephemeral_views), default=0) <= 160 else 2
            ep_ver = ephemeral_cf.integrate_views(
                ephemeral_views,
                stride=ep_stride,
                carve_free_space=True,
                replace_views=True,
                robot_link_capsules_world=eff_robot_capsules or None,
            )
            return ephemeral_cf.check_whole_arm_clearance(
                link_capsule_frames,
                cursor=cur,
                field_version=ep_ver,
                held_obb=resolved_held_obb,
                effector_poses_world=effector_poses_world,
                held_entity_ids=eff_held_ids,
                held_exclusion_radius_m=held_exclusion_radius_m,
                exclude_initial_held_volume=exclude_initial_held_volume,
                held_obb_frame=resolved_held_frame,
                max_link_rotation_rad=max_link_rotation_rad,
                step_m=step_m,
                safety_margin_m=safety_margin_m,
                exclude_entity_ids=exclude_entity_ids,
                entity_states_3d=entity_states,
                unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio,
                ray_free_margin_m=ray_free_margin_m,
                exclude_support_plane_m=exclude_support_plane_m,
                support_plane_z_m=eff_support_z if exclude_support_plane_m is not None else None,
                robot_link_capsules_world=eff_robot_capsules or None,
                region_free_memories=region_free_memories or None,
                exclude_goal_radius_m=exclude_goal_radius_m,
                exclude_target_xyz_m=exclude_target_xyz_m,
            )

        if lazy_views:
            with self._mapping_lock:
                if self._clearance_field.occupied_voxel_count == 0:
                    target_field_version = self._clearance_field.integrate_views(
                        lazy_views,
                        stride=2,
                        carve_free_space=False,
                        robot_link_capsules_world=eff_robot_capsules or None,
                    )

        return self._clearance_field.check_whole_arm_clearance(
            link_capsule_frames,
            cursor=cur,
            field_version=target_field_version,
            held_obb=resolved_held_obb,
            effector_poses_world=effector_poses_world,
            held_entity_ids=eff_held_ids,
            held_exclusion_radius_m=held_exclusion_radius_m,
            exclude_initial_held_volume=exclude_initial_held_volume,
            held_obb_frame=resolved_held_frame,
            max_link_rotation_rad=max_link_rotation_rad,
            step_m=step_m,
            safety_margin_m=safety_margin_m,
            exclude_entity_ids=exclude_entity_ids,
            entity_states_3d=entity_states,
            unknown_policy=unknown_policy,
            min_observed_free_ratio=min_observed_free_ratio,
            ray_free_margin_m=ray_free_margin_m,
            exclude_support_plane_m=exclude_support_plane_m,
            support_plane_z_m=eff_support_z if exclude_support_plane_m is not None else None,
            robot_link_capsules_world=eff_robot_capsules or None,
            region_free_memories=region_free_memories or None,
            exclude_goal_radius_m=exclude_goal_radius_m,
            exclude_target_xyz_m=exclude_target_xyz_m,
        )
