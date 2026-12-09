"""First-class MVCC geometric robot morphology, dynamic kinematics, held-entity sync, and whole-arm clearance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
import copy
from types import MappingProxyType
from typing import Any

import numpy as np

from evidencescene.protocol.robot import UNSET, EffectorState, RobotSpec, RobotState
from evidencescene.spatial_runtime.robot_ownership import (
    apply_ownership_fail_closed,
    collect_robot_capsules_from_state,
    collect_synchronized_robot_capsules,
    evaluate_robot_sync_against_views,
    resolve_clearance_ownership,
)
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
        robot_id: str = "default",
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

        rec_metrics: dict[str, Any] = {"robot_id": str(robot_id or "default")}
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
        scope_robot_id: str | None = None,
        scope_effector_id: str | None = None,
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
                        new_other_effs[str(oeid)] = copy.deepcopy(dict(oest)) if isinstance(oest, Mapping) else oest
                if changed_other:
                    updates[str(other_rid)] = {**copy.deepcopy(dict(raw_st)), "effectors": new_other_effs}

            base_raw = updates.get(rid) or head.robot_states.get(rid)
            if isinstance(base_raw, Mapping):
                st_dict = copy.deepcopy(dict(base_raw))
                effs = {str(k): copy.deepcopy(dict(v)) if isinstance(v, Mapping) else v for k, v in (st_dict.get("effectors") or {}).items()}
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

        # Release: clear held_entity_id on matching robot/effector(s)
        for cur_rid, raw_st in head.robot_states.items():
            if scope_robot_id is not None and str(cur_rid) != str(scope_robot_id):
                continue
            if not isinstance(raw_st, Mapping):
                continue
            cur_effs = raw_st.get("effectors")
            if not isinstance(cur_effs, Mapping):
                continue
            changed = False
            new_effs: dict[str, Any] = {}
            for ceid, cest in cur_effs.items():
                eff_match = scope_effector_id is None or str(ceid) == str(scope_effector_id)
                if eff_match and isinstance(cest, Mapping) and cest.get("held_entity_id") == eid:
                    new_effs[str(ceid)] = {**copy.deepcopy(dict(cest)), "held_entity_id": None}
                    changed = True
                else:
                    new_effs[str(ceid)] = copy.deepcopy(dict(cest)) if isinstance(cest, Mapping) else cest
            if changed:
                updates[str(cur_rid)] = {**copy.deepcopy(dict(raw_st)), "effectors": new_effs}
        return updates or None

    def _prepare_robot_state_commit_locked(
        self,
        head: SpatialSnapshot,
        robot_state: RobotState | Mapping[str, Any],
        *,
        same_tick_dropped_ids: AbstractSet[str] = frozenset(),
        bundle_clock_id: str | None = None,
        bundle_observation_ns: int | None = None,
    ) -> tuple[
        dict[str, Any],
        dict[str, EntityLifecycleRecord],
        dict[str, Any] | None,
        tuple[float, float, float] | object,
        tuple[Capsule3D, ...],
        dict[str, np.ndarray],
        list[tuple[str, tuple[float, float, float] | None]],
    ]:
        """Normalize/merge incoming ``RobotState`` and compute atomic multi-robot held-entity sync deltas.

        Returns ``(robot_states_delta, lifecycle_updates, track_updates, station_upd, all_robot_capsules,
        effector_poses_world, pending_tracker_releases)`` — callers MUST execute ``pending_tracker_releases``
        under ``self._tracking_lock`` OUTSIDE ``self._lock`` to preserve lock ordering.
        """
        incoming = robot_state if isinstance(robot_state, RobotState) else RobotState.from_payload(robot_state)
        rid = incoming.robot_id
        prev_raw = head.robot_states.get(rid)
        prev_dict = copy.deepcopy(dict(prev_raw)) if isinstance(prev_raw, Mapping) else None

        if incoming.base_pose_xyyaw is not None:
            merged_base = list(incoming.base_pose_xyyaw)
            station_upd: tuple[float, float, float] | object = incoming.base_pose_xyyaw
        elif prev_dict is not None and prev_dict.get("base_pose_xyyaw") is not None:
            merged_base = list(prev_dict["base_pose_xyyaw"])
            station_upd = _UNSET
        else:
            merged_base = None
            station_upd = _UNSET

        if incoming.timestamp_ns is not None or incoming.clock_id is not None:
            upd_ts: int | None = int(incoming.timestamp_ns) if incoming.timestamp_ns is not None else None
            upd_clk: str | None = str(incoming.clock_id) if incoming.clock_id is not None else None
        elif bundle_clock_id is not None and bundle_observation_ns is not None:
            # Atomic frame-synced ingest/track/region bundle without explicit overrides -> stamp frame provenance
            upd_ts = int(bundle_observation_ns)
            upd_clk = str(bundle_clock_id)
        else:
            upd_ts = None
            upd_clk = None

        if prev_dict is not None:
            prev_top_ts = (
                prev_dict["top_level_capsules_timestamp_ns"]
                if "top_level_capsules_timestamp_ns" in prev_dict
                else prev_dict.get("timestamp_ns")
            )
            prev_top_clk = (
                prev_dict["top_level_capsules_clock_id"]
                if "top_level_capsules_clock_id" in prev_dict
                else prev_dict.get("clock_id")
            )
        else:
            prev_top_ts = None
            prev_top_clk = None

        if incoming.link_capsules_world is not None:
            merged_caps = [dict(c) for c in incoming.link_capsules_world]
            top_ts_out = upd_ts
            top_clk_out = upd_clk
        elif prev_dict is not None and prev_dict.get("link_capsules_world") is not None:
            merged_caps = [dict(c) for c in prev_dict["link_capsules_world"]]
            top_ts_out = prev_top_ts
            top_clk_out = prev_top_clk
        else:
            merged_caps = []
            top_ts_out = None
            top_clk_out = None

        prev_effs: dict[str, dict[str, Any]] = {}
        if prev_dict is not None and isinstance(prev_dict.get("effectors"), Mapping):
            for k, v in prev_dict["effectors"].items():
                if isinstance(v, Mapping):
                    pe_copy = copy.deepcopy(dict(v))
                    # Preserve historical capsule sampling provenance on untouched effectors
                    if pe_copy.get("link_capsules_world") and "link_capsules_timestamp_ns" not in pe_copy:
                        pe_copy["link_capsules_timestamp_ns"] = prev_dict.get("timestamp_ns")
                        pe_copy["link_capsules_clock_id"] = prev_dict.get("clock_id")
                    prev_effs[str(k)] = pe_copy

        merged_effs: dict[str, dict[str, Any]] = {}
        for k, v in prev_effs.items():
            ecopy = copy.deepcopy(dict(v))
            if same_tick_dropped_ids and ecopy.get("held_entity_id") in same_tick_dropped_ids:
                ecopy["held_entity_id"] = None
            merged_effs[k] = ecopy

        # Phase 1: Merge effectors on this robot (respecting UNSET vs same-tick tracker mid_flight_drop)
        newly_claimed_by_eff: dict[str, str] = {}
        prev_held_entries: list[tuple[str, str, Any]] = []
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
                new_held = None if (prev_held and str(prev_held) in same_tick_dropped_ids) else prev_held
            else:
                new_held = eff_st.held_entity_id
            eff_caps = (
                [dict(c) for c in eff_st.link_capsules_world]
                if eff_st.link_capsules_world is not None
                else (
                    copy.deepcopy(prev_e["link_capsules_world"])
                    if (prev_e is not None and "link_capsules_world" in prev_e)
                    else None
                )
            )
            eff_entry: dict[str, Any] = {
                "pose_se3": pose_payload,
                "jaw_width_m": jaw_val,
                "held_entity_id": new_held,
            }
            # Partial jaw/capsule writes must not advance a pose's observation time,
            # and partial pose/capsule writes must not advance a jaw aperture's observation time.
            if eff_st.pose_se3 is None:
                for key in ("pose_timestamp_ns", "pose_clock_id", "pose_observed"):
                    if prev_e and key in prev_e:
                        eff_entry[key] = prev_e[key]
            elif eff_st.pose_observed:
                eff_entry["pose_timestamp_ns"] = incoming.timestamp_ns
                eff_entry["pose_clock_id"] = incoming.clock_id
            else:
                eff_entry["pose_observed"] = False
            if eff_st.jaw_width_m is not None:
                eff_entry["jaw_timestamp_ns"] = incoming.timestamp_ns
                eff_entry["jaw_clock_id"] = incoming.clock_id
            else:
                for key in ("jaw_timestamp_ns", "jaw_clock_id"):
                    if prev_e and key in prev_e:
                        eff_entry[key] = prev_e[key]
            if eff_st.pad_contact_loads_n is not None:
                eff_entry["pad_contact_loads_n"] = [
                    float(eff_st.pad_contact_loads_n[0]),
                    float(eff_st.pad_contact_loads_n[1]),
                ]
                eff_entry["pad_load_timestamp_ns"] = incoming.timestamp_ns
                eff_entry["pad_load_clock_id"] = incoming.clock_id
            else:
                for key in ("pad_contact_loads_n", "pad_load_timestamp_ns", "pad_load_clock_id"):
                    if prev_e and key in prev_e:
                        eff_entry[key] = copy.deepcopy(prev_e[key]) if isinstance(prev_e[key], list) else prev_e[key]
            if eff_caps is not None:
                eff_entry["link_capsules_world"] = eff_caps
                if eff_st.link_capsules_world is not None:
                    eff_entry["link_capsules_timestamp_ns"] = upd_ts
                    eff_entry["link_capsules_clock_id"] = upd_clk
                elif prev_e is not None and "link_capsules_timestamp_ns" in prev_e:
                    eff_entry["link_capsules_timestamp_ns"] = prev_e.get("link_capsules_timestamp_ns")
                    eff_entry["link_capsules_clock_id"] = prev_e.get("link_capsules_clock_id")
                else:
                    eff_entry["link_capsules_timestamp_ns"] = (
                        prev_dict.get("timestamp_ns") if prev_dict is not None else None
                    )
                    eff_entry["link_capsules_clock_id"] = (
                        prev_dict.get("clock_id") if prev_dict is not None else None
                    )
            merged_effs[eid] = eff_entry
            if prev_held and prev_held != new_held:
                prev_held_entries.append((str(prev_held), eid, pose_payload))
            if new_held:
                newly_claimed_by_eff[str(new_held)] = eid

        # Phase 2: Enforce global single-holder invariant across ALL effectors on this robot & OTHER robots
        rs_delta: dict[str, Any] = {}
        for claimed_eid, winner_eff in newly_claimed_by_eff.items():
            for oeid, oest in merged_effs.items():
                if oeid != winner_eff and oest.get("held_entity_id") == claimed_eid:
                    oest["held_entity_id"] = None
            for other_rid, other_raw in head.robot_states.items():
                if str(other_rid) == rid or not isinstance(other_raw, Mapping):
                    continue
                other_effs = other_raw.get("effectors")
                if not isinstance(other_effs, Mapping):
                    continue
                base_other = rs_delta.get(str(other_rid)) or copy.deepcopy(dict(other_raw))
                oe_map = {str(k): copy.deepcopy(dict(v)) if isinstance(v, Mapping) else v for k, v in (base_other.get("effectors") or {}).items()}
                changed_o = False
                for oeid, oest in oe_map.items():
                    if isinstance(oest, Mapping) and oest.get("held_entity_id") == claimed_eid:
                        oe_map[oeid] = {**dict(oest), "held_entity_id": None}
                        changed_o = True
                if changed_o:
                    base_other["effectors"] = oe_map
                    rs_delta[str(other_rid)] = base_other

        supplied_nonempty_caps = bool(incoming.link_capsules_world) or any(
            bool(es.link_capsules_world) for es in incoming.effectors.values()
        )
        if incoming.timestamp_ns is not None or incoming.clock_id is not None:
            eff_ts_out = int(incoming.timestamp_ns) if incoming.timestamp_ns is not None else None
            eff_clk_out = str(incoming.clock_id) if incoming.clock_id is not None else None
        elif bundle_clock_id is not None and bundle_observation_ns is not None:
            # Atomic frame-synced ingest/track/region bundle without explicit overrides -> stamp frame provenance
            eff_ts_out = int(bundle_observation_ns)
            eff_clk_out = str(bundle_clock_id)
        elif supplied_nonempty_caps:
            # Async update_robot supplying new link capsules without timestamp/clock MUST NOT forge freshness!
            eff_ts_out = None
            eff_clk_out = None
        else:
            eff_ts_out = prev_dict.get("timestamp_ns") if prev_dict is not None else None
            eff_clk_out = prev_dict.get("clock_id") if prev_dict is not None else None

        merged_payload: dict[str, Any] = {
            "robot_id": rid,
            "base_pose_xyyaw": merged_base,
            "link_capsules_world": merged_caps,
            "top_level_capsules_timestamp_ns": top_ts_out,
            "top_level_capsules_clock_id": top_clk_out,
            "effectors": merged_effs,
            "timestamp_ns": eff_ts_out,
            "clock_id": eff_clk_out,
        }
        rs_delta[rid] = merged_payload

        # Phase 3: Compute COMPLETE post-commit held set across ALL robots so bimanual / multi-robot
        # handoffs NEVER emit spurious releases regardless of dict key order!
        all_held_after: set[str] = set()
        for r_k, r_v in head.robot_states.items():
            eff_src = rs_delta.get(str(r_k), r_v)
            if isinstance(eff_src, Mapping) and isinstance(eff_src.get("effectors"), Mapping):
                for e_v in eff_src["effectors"].values():
                    if isinstance(e_v, Mapping) and e_v.get("held_entity_id"):
                        all_held_after.add(str(e_v["held_entity_id"]))
        for e_v in merged_effs.values():
            if isinstance(e_v, Mapping) and e_v.get("held_entity_id"):
                all_held_after.add(str(e_v["held_entity_id"]))

        lc_updates: dict[str, EntityLifecycleRecord] = {}
        tracks_updates: dict[str, Any] = {}
        pending_releases: list[tuple[str, tuple[float, float, float] | None]] = []

        # Emit releases FIRST, and ONLY for entities no longer held by ANY robot/effector
        for prev_held, _eid, pose_payload in prev_held_entries:
            if prev_held in all_held_after or prev_held in same_tick_dropped_ids:
                continue
            prev_lc = head.entity_lifecycles.get(prev_held)
            prev_st = head.entity_states_3d.get(prev_held)
            rel_xyz: tuple[float, float, float] | None = None
            if pose_payload is not None:
                rel_xyz = (float(pose_payload[0][3]), float(pose_payload[1][3]), float(pose_payload[2][3]))
            elif prev_lc is not None and prev_lc.world_xyz_m is not None:
                rel_xyz = prev_lc.world_xyz_m
            elif prev_st is not None and hasattr(prev_st, "obb"):
                rel_xyz = tuple(float(v) for v in prev_st.obb.center_xyz_m)
            lc_updates[prev_held] = EntityLifecycleRecord(
                entity_id=prev_held,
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
            pending_releases.append((prev_held, rel_xyz))
            prev_tr = head.entity_tracks_4d.get(prev_held)
            if prev_tr is not None and isinstance(prev_tr, EntityTrack4D):
                tracks_updates[prev_held] = EntityTrack4D(
                    entity_id=prev_held,
                    samples=prev_tr.samples,
                    current_velocity_xyz_mps=prev_tr.current_velocity_xyz_mps,
                    is_settling=True,
                    recent_events=prev_tr.recent_events,
                    metrics=prev_tr.metrics,
                )

        # Emit holds SECOND (guarantees atomic handoff ends in held_by_effector!)
        for eid, eff_st in incoming.effectors.items():
            eff_post = merged_effs.get(eid) or {}
            new_held = eff_post.get("held_entity_id")
            if not new_held:
                continue
            prev_e = prev_effs.get(eid)
            prev_held = prev_e.get("held_entity_id") if prev_e is not None else None
            pose_payload = eff_post.get("pose_se3")
            cur_lc = head.entity_lifecycles.get(str(new_held))
            if (
                new_held != prev_held
                or cur_lc is None
                or cur_lc.state != "held_by_effector"
                or cur_lc.effector_id != eid
                or str((cur_lc.metrics or {}).get("robot_id") or "default") != rid
            ):
                lc_updates[str(new_held)] = self._build_held_lifecycle_locked(
                    head,
                    str(new_held),
                    effector_id=eid,
                    robot_id=rid,
                    effector_pose_se3=pose_payload,
                )
            elif pose_payload is not None:
                T_eff = _normalize_se3(pose_payload)
                new_m = dict(cur_lc.metrics)
                new_m["effector_pose_se3"] = T_eff.tolist()
                new_m["robot_id"] = rid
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

        # Collect merged capsules across ALL robots (including per-effector capsules)
        all_caps_raw: list[Any] = collect_robot_capsules_from_state(merged_payload)
        for other_rid, other_raw in head.robot_states.items():
            if str(other_rid) == rid:
                continue
            src_o = rs_delta.get(str(other_rid), other_raw)
            if isinstance(src_o, Mapping):
                all_caps_raw.extend(collect_robot_capsules_from_state(src_o))
        norm_caps = normalize_world_capsules(all_caps_raw)

        eff_poses_world: dict[str, np.ndarray] = {}
        for eid, est in merged_effs.items():
            raw_p = est.get("pose_se3")
            if raw_p is not None:
                eff_poses_world[eid] = _normalize_se3(raw_p)

        return (
            rs_delta,
            lc_updates,
            tracks_updates or None,
            station_upd,
            norm_caps,
            eff_poses_world,
            pending_releases,
        )

    def _reconcile_tracker_drops_and_robot_state_locked(
        self,
        cur_head: SpatialSnapshot,
        lc_commit: dict[str, EntityLifecycleRecord] | None,
        robot_state: RobotState | Mapping[str, Any] | None,
        *,
        bundle_clock_id: str | None = None,
        bundle_observation_ns: int | None = None,
    ) -> tuple[
        dict[str, Any] | None,
        dict[str, EntityLifecycleRecord] | None,
        dict[str, Any] | None,
        tuple[float, float, float] | object,
        list[tuple[str, tuple[float, float, float] | None]],
    ]:
        """Atomically reconcile same-tick ``tracker_4d`` ``mid_flight_drop`` transitions with ``robot_states``."""
        dropped_ids: set[str] = set()
        if lc_commit:
            for d_eid, d_rec in lc_commit.items():
                prev_lc = cur_head.entity_lifecycles.get(str(d_eid))
                if prev_lc is not None and prev_lc.state == "held_by_effector" and d_rec.state != "held_by_effector":
                    dropped_ids.add(str(d_eid))

        rs_delta: dict[str, Any] | None = None
        if dropped_ids and cur_head.robot_states:
            rs_work: dict[str, Any] = {}
            for cur_rid, raw_st in cur_head.robot_states.items():
                if not isinstance(raw_st, Mapping) or not isinstance(raw_st.get("effectors"), Mapping):
                    continue
                changed = False
                new_effs: dict[str, Any] = {}
                for ceid, cest in raw_st["effectors"].items():
                    if isinstance(cest, Mapping) and cest.get("held_entity_id") in dropped_ids:
                        new_effs[str(ceid)] = {**copy.deepcopy(dict(cest)), "held_entity_id": None}
                        changed = True
                    else:
                        new_effs[str(ceid)] = copy.deepcopy(dict(cest)) if isinstance(cest, Mapping) else cest
                if changed:
                    rs_work[str(cur_rid)] = {**copy.deepcopy(dict(raw_st)), "effectors": new_effs}
            if rs_work:
                rs_delta = rs_work

        rs_lc: dict[str, EntityLifecycleRecord] | None = None
        rs_tr: dict[str, Any] | None = None
        rs_station: tuple[float, float, float] | object = _UNSET
        pending_releases: list[tuple[str, tuple[float, float, float] | None]] = []

        if robot_state is not None:
            r_delta_in, rs_lc_in, rs_tr_in, rs_station, _, _, pending_releases = self._prepare_robot_state_commit_locked(
                cur_head,
                robot_state,
                same_tick_dropped_ids=dropped_ids,
                bundle_clock_id=bundle_clock_id,
                bundle_observation_ns=bundle_observation_ns,
            )
            if rs_delta is not None:
                merged_rs = dict(rs_delta)
                merged_rs.update(r_delta_in)
                rs_delta = merged_rs
            else:
                rs_delta = r_delta_in
            rs_lc = rs_lc_in or None
            rs_tr = rs_tr_in

        return rs_delta, rs_lc, rs_tr, rs_station, pending_releases

    def _resolve_ingest_robot_inputs(
        self,
        robot_state: RobotState | Mapping[str, Any] | None,
        robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None,
        effector_poses_world: Mapping[str | tuple[str, str], np.ndarray | Sequence[float]] | None,
        station_xyyaw: tuple[float, float, float] | None,
        *,
        bundle_clock_id: str | None = None,
        bundle_observation_ns: int | None = None,
        max_skew_ns: int = 100_000_000,
    ) -> tuple[
        tuple[Capsule3D, ...],
        Mapping[str | tuple[str, str], np.ndarray | Sequence[float]] | None,
        tuple[float, float, float] | None,
    ]:
        """Derive synchronized multi-robot link capsules, owner-qualified effector poses, and base pose."""
        effs: dict[str | tuple[str, str], Any] | None = (
            dict(effector_poses_world) if effector_poses_world is not None else None
        )
        st = station_xyyaw
        rs_obj: RobotState | None = None
        if robot_state is not None:
            rs_obj = robot_state if isinstance(robot_state, RobotState) else RobotState.from_payload(robot_state)
            if st is None and rs_obj.base_pose_xyyaw is not None:
                st = rs_obj.base_pose_xyyaw
            if rs_obj.effectors:
                eff_map: dict[str | tuple[str, str], Any] = dict(effs) if effs is not None else {}
                for eid, est in rs_obj.effectors.items():
                    owner_key = (str(rs_obj.robot_id), str(eid))
                    if est.pose_se3 is not None and est.pose_observed and owner_key not in eff_map:
                        eff_map[owner_key] = np.asarray(est.pose_se3, dtype=np.float64)
                effs = eff_map or effs
        if robot_link_capsules_world is not None:
            return normalize_world_capsules(robot_link_capsules_world), effs, st

        with self._lock:
            head = self._store.snapshot()
            preview_states: dict[str, dict[str, Any]] = {
                str(k): copy.deepcopy(dict(v)) for k, v in (head.robot_states or {}).items() if isinstance(v, Mapping)
            }
            if rs_obj is not None:
                prev_r = preview_states.get(rs_obj.robot_id)
                if rs_obj.timestamp_ns is not None or rs_obj.clock_id is not None:
                    r_ts = int(rs_obj.timestamp_ns) if rs_obj.timestamp_ns is not None else None
                    r_clk = str(rs_obj.clock_id) if rs_obj.clock_id is not None else None
                elif bundle_clock_id is not None and bundle_observation_ns is not None:
                    r_ts = int(bundle_observation_ns)
                    r_clk = str(bundle_clock_id)
                else:
                    r_ts = None
                    r_clk = None

                if prev_r is not None:
                    p_top_ts = (
                        prev_r["top_level_capsules_timestamp_ns"]
                        if "top_level_capsules_timestamp_ns" in prev_r
                        else prev_r.get("timestamp_ns")
                    )
                    p_top_clk = (
                        prev_r["top_level_capsules_clock_id"]
                        if "top_level_capsules_clock_id" in prev_r
                        else prev_r.get("clock_id")
                    )
                else:
                    p_top_ts = None
                    p_top_clk = None

                if rs_obj.link_capsules_world is not None:
                    merged_r_caps = [dict(c) for c in rs_obj.link_capsules_world]
                    pv_top_ts, pv_top_clk = r_ts, r_clk
                elif prev_r is not None:
                    merged_r_caps = [dict(c) for c in prev_r.get("link_capsules_world", ())]
                    pv_top_ts, pv_top_clk = p_top_ts, p_top_clk
                else:
                    merged_r_caps = []
                    pv_top_ts, pv_top_clk = None, None

                merged_e_map: dict[str, dict[str, Any]] = {}
                if prev_r is not None:
                    for k, v in (prev_r.get("effectors") or {}).items():
                        if isinstance(v, Mapping):
                            ecopy = copy.deepcopy(dict(v))
                            if ecopy.get("link_capsules_world") and "link_capsules_timestamp_ns" not in ecopy:
                                ecopy["link_capsules_timestamp_ns"] = prev_r.get("timestamp_ns")
                                ecopy["link_capsules_clock_id"] = prev_r.get("clock_id")
                            merged_e_map[str(k)] = ecopy
                for eid, est in rs_obj.effectors.items():
                    pe = merged_e_map.get(eid) or {}
                    ec = (
                        [dict(c) for c in est.link_capsules_world]
                        if est.link_capsules_world is not None
                        else pe.get("link_capsules_world")
                    )
                    ent_e = dict(pe)
                    if ec is not None:
                        ent_e["link_capsules_world"] = ec
                        if est.link_capsules_world is not None:
                            ent_e["link_capsules_timestamp_ns"] = r_ts
                            ent_e["link_capsules_clock_id"] = r_clk
                        elif "link_capsules_timestamp_ns" not in ent_e:
                            ent_e["link_capsules_timestamp_ns"] = prev_r.get("timestamp_ns") if prev_r is not None else None
                            ent_e["link_capsules_clock_id"] = prev_r.get("clock_id") if prev_r is not None else None
                    merged_e_map[eid] = ent_e
                preview_states[rs_obj.robot_id] = {
                    "robot_id": rs_obj.robot_id,
                    "link_capsules_world": merged_r_caps,
                    "top_level_capsules_timestamp_ns": pv_top_ts,
                    "top_level_capsules_clock_id": pv_top_clk,
                    "effectors": merged_e_map,
                    "timestamp_ns": r_ts if (r_ts is not None or r_clk is not None) else (prev_r.get("timestamp_ns") if prev_r is not None else None),
                    "clock_id": r_clk if (r_ts is not None or r_clk is not None) else (prev_r.get("clock_id") if prev_r is not None else None),
                }
            if not preview_states:
                return (), effs, st
            if bundle_clock_id is not None and bundle_observation_ns is not None:
                sync_info = evaluate_robot_sync_against_views(
                    head,
                    clock_id=bundle_clock_id,
                    observation_ns=bundle_observation_ns,
                    max_skew_ns=max_skew_ns,
                    robot_states_override=preview_states,
                )
            else:
                sync_info = evaluate_robot_sync_against_views(
                    head,
                    max_skew_ns=max_skew_ns,
                    robot_states_override=preview_states,
                )
            synced_raw: list[Any] = []
            for r_id, r_st in preview_states.items():
                synced_raw.extend(collect_synchronized_robot_capsules(r_st, sync_info.get(r_id)))
            caps = normalize_world_capsules(synced_raw)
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
                if isinstance(st, Mapping):
                    raw_caps.extend(collect_robot_capsules_from_state(st))
            else:
                for st in snap.robot_states.values():
                    if isinstance(st, Mapping):
                        raw_caps.extend(collect_robot_capsules_from_state(st))
            return normalize_world_capsules(raw_caps)
        head = self._store.snapshot()
        if snap.cursor == head.cursor:
            return self._last_robot_link_capsules_world
        return ()

    def _extract_reach_envelopes_locked(
        self,
        snap: SpatialSnapshot,
        *,
        incoming_robot_state: RobotState | Mapping[str, Any] | None = None,
        effector_poses_world: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Extract pure geometric XY/3D reach envelopes from registered ``RobotSpec`` + ``RobotState``."""
        inc_rs: RobotState | None = None
        if incoming_robot_state is not None:
            inc_rs = (
                incoming_robot_state
                if isinstance(incoming_robot_state, RobotState)
                else RobotState.from_payload(incoming_robot_state)
            )
        robot_ids = sorted(
            set(str(k) for k in (snap.robot_specs or {}).keys())
            | set(str(k) for k in (snap.robot_states or {}).keys())
            | ({inc_rs.robot_id} if inc_rs is not None else set())
        )
        envelopes: list[dict[str, Any]] = []
        used_eff_xyzs: set[tuple[float, float, float]] = set()

        def _pose_to_xyz(raw_pose: Any) -> tuple[float, float, float] | None:
            if raw_pose is None:
                return None
            arr = np.asarray(raw_pose, dtype=np.float64)
            if arr.shape == (4, 4) and np.isfinite(arr[:3, 3]).all():
                return (float(arr[0, 3]), float(arr[1, 3]), float(arr[2, 3]))
            if arr.size >= 3:
                flat = arr.reshape(-1)[:3]
                if np.isfinite(flat).all():
                    return (float(flat[0]), float(flat[1]), float(flat[2]))
            return None

        for rid in robot_ids:
            spec_raw = (snap.robot_specs or {}).get(rid)
            st_raw = (snap.robot_states or {}).get(rid)
            base_xy: tuple[float, float] | None = None
            if inc_rs is not None and inc_rs.robot_id == rid and inc_rs.base_pose_xyyaw is not None:
                base_xy = (float(inc_rs.base_pose_xyyaw[0]), float(inc_rs.base_pose_xyyaw[1]))
            elif isinstance(st_raw, Mapping) and st_raw.get("base_pose_xyyaw") is not None:
                b_raw = st_raw["base_pose_xyyaw"]
                base_xy = (float(b_raw[0]), float(b_raw[1]))
            elif snap.station_xyyaw is not None:
                base_xy = (float(snap.station_xyyaw[0]), float(snap.station_xyyaw[1]))

            eff_xyz_by_id: dict[str, tuple[float, float, float]] = {}
            if isinstance(st_raw, Mapping) and isinstance(st_raw.get("effectors"), Mapping):
                for eid, est in st_raw["effectors"].items():
                    if isinstance(est, Mapping):
                        xyz = _pose_to_xyz(est.get("pose_se3"))
                        if xyz is not None:
                            eff_xyz_by_id[str(eid)] = xyz
            if inc_rs is not None and inc_rs.robot_id == rid and inc_rs.effectors:
                for eid, est in inc_rs.effectors.items():
                    xyz = _pose_to_xyz(est.pose_se3)
                    if xyz is not None:
                        eff_xyz_by_id[str(eid)] = xyz
            if effector_poses_world:
                for ek, raw_p in effector_poses_world.items():
                    if isinstance(ek, tuple) and len(ek) == 2:
                        if str(ek[0]) != rid:
                            continue
                        eid_s = str(ek[1])
                    elif rid == "default" or len(robot_ids) == 1:
                        eid_s = str(ek)
                    else:
                        continue
                    xyz = _pose_to_xyz(raw_p)
                    if xyz is not None and eid_s not in eff_xyz_by_id:
                        eff_xyz_by_id[eid_s] = xyz

            spec_effs = spec_raw.get("effectors") if isinstance(spec_raw, Mapping) else None
            matched_eids: set[str] = set()
            if isinstance(spec_effs, Mapping):
                for eid, es in spec_effs.items():
                    if not isinstance(es, Mapping):
                        continue
                    pref = es.get("preferred_reach_range_m")
                    r_rad = es.get("reachable_radius_m")
                    r_vert = es.get("r_vertical_max_m")
                    r_min_spec = es.get("min_reach_radius_m")
                    r_min: float | None = None
                    r_max: float | None = None
                    if isinstance(pref, (list, tuple)) and len(pref) == 2:
                        r_min = max(0.0, float(pref[0]))
                        r_max = max(r_min + 0.02, float(pref[1]))
                    elif r_rad is not None:
                        r_min = max(0.0, float(r_min_spec or 0.0))
                        r_max = max(r_min + 0.02, float(r_rad))
                    elif r_vert is not None:
                        r_min = max(0.0, float(r_min_spec or 0.0))
                        r_max = max(r_min + 0.02, float(r_vert))
                    eff_xyz = eff_xyz_by_id.get(str(eid))
                    if r_max is not None:
                        cxy = base_xy if base_xy is not None else (0.0, 0.0)
                        envelopes.append(
                            {
                                "center_xy_m": cxy,
                                "r_min_m": float(r_min or 0.0),
                                "r_max_m": float(r_max),
                                "effector_xyz_m": eff_xyz,
                            }
                        )
                        matched_eids.add(str(eid))
                        if eff_xyz is not None:
                            used_eff_xyzs.add(eff_xyz)

            for eid, eff_xyz in eff_xyz_by_id.items():
                if eid in matched_eids or eff_xyz in used_eff_xyzs:
                    continue
                envelopes.append(
                    {
                        "center_xy_m": (eff_xyz[0], eff_xyz[1]),
                        "r_min_m": 0.0,
                        "r_max_m": 0.45,
                        "effector_xyz_m": eff_xyz,
                    }
                )
                used_eff_xyzs.add(eff_xyz)

        if not robot_ids and effector_poses_world:
            for raw_p in effector_poses_world.values():
                xyz = _pose_to_xyz(raw_p)
                if xyz is not None and xyz not in used_eff_xyzs:
                    envelopes.append(
                        {
                            "center_xy_m": (xyz[0], xyz[1]),
                            "r_min_m": 0.0,
                            "r_max_m": 0.45,
                            "effector_xyz_m": xyz,
                        }
                    )
                    used_eff_xyzs.add(xyz)
        return envelopes

    def _snapshot_effector_pose_locked(
        self,
        snap: SpatialSnapshot,
        *,
        robot_id: str = "default",
        effector_id: str = "default",
    ) -> np.ndarray | None:
        rid_s = str(robot_id or "default")
        eid_s = str(effector_id or "default")
        raw_st = snap.robot_states.get(rid_s)
        if not isinstance(raw_st, Mapping) and rid_s == "default" and len(snap.robot_states) == 1:
            raw_st = next(iter(snap.robot_states.values()))
        if not isinstance(raw_st, Mapping):
            return None
        effs = raw_st.get("effectors")
        if not isinstance(effs, Mapping):
            return None
        est = effs.get(eid_s)
        if not isinstance(est, Mapping) and eid_s == "default" and len(effs) == 1:
            est = next(iter(effs.values()))
        if not isinstance(est, Mapping) or est.get("pose_se3") is None:
            return None
        return _normalize_se3(est["pose_se3"])

    def _resolve_held_obb_locked(
        self,
        snap: SpatialSnapshot,
        held_obb: OrientedBox3D | str | None,
        *,
        eff_held_ids: Sequence[str],
        held_obb_frame: str = "world",
        waypoints_pos_only: bool = False,
        allow_entity_id_string: bool = False,
        first_effector_pose_se3: Any = None,
    ) -> tuple[OrientedBox3D | None, str, str | None, list[str], dict[str, Any]]:
        """Shared canonical carried-OBB resolver for both swept-tool and whole-arm clearance queries."""
        extra_ids: list[str] = []
        resolve_meta: dict[str, Any] = {}
        if not isinstance(held_obb, str):
            return held_obb, str(held_obb_frame), None, extra_ids, resolve_meta

        raw_key = held_obb.strip()
        if raw_key.lower() == "auto":
            cand_ids = list(eff_held_ids)
        elif allow_entity_id_string and raw_key:
            extra_ids.append(raw_key)
            cand_ids = [raw_key]
        else:
            raise ValueError(f"Unsupported held_obb string mode {held_obb!r}; expected 'auto', OrientedBox3D, or None")

        for cand_eid in cand_ids:
            lc = snap.entity_lifecycles.get(cand_eid)
            if lc is not None:
                raw_local = (lc.metrics or {}).get("held_obb_tool_local")
                if isinstance(raw_local, Mapping):
                    c_vec = np.asarray(raw_local["center_xyz_m"], dtype=np.float64).reshape(3)
                    e_l = raw_local["extents_xyz_m"]
                    rot_mat = np.asarray(
                        raw_local.get("rotation_3x3", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
                        dtype=np.float64,
                    ).reshape(3, 3)
                    pa_vec = np.asarray(raw_local.get("principal_axis_xyz", (0.0, 0.0, 1.0)), dtype=np.float64).reshape(3)
                    if waypoints_pos_only:
                        raw_eff_se3 = (lc.metrics or {}).get("effector_pose_se3")
                        if raw_eff_se3 is not None:
                            eff_arr = np.asarray(raw_eff_se3, dtype=np.float64)
                            if eff_arr.shape == (4, 4) and np.isfinite(eff_arr).all():
                                R_eff = eff_arr[:3, :3]
                                c_vec = R_eff @ c_vec
                                rot_mat = R_eff @ rot_mat
                                pa_vec = R_eff @ pa_vec
                                pa_n = float(np.linalg.norm(pa_vec))
                                if pa_n > 1e-9:
                                    pa_vec = pa_vec / pa_n
                    if (lc.metrics or {}).get("held_obb_offset_clamped"):
                        resolve_meta["held_obb_offset_clamped"] = True
                    return (
                        OrientedBox3D(
                            center_xyz_m=(float(c_vec[0]), float(c_vec[1]), float(c_vec[2])),
                            extents_xyz_m=(float(e_l[0]), float(e_l[1]), float(e_l[2])),
                            rotation_3x3=tuple(tuple(float(v) for v in row) for row in rot_mat),
                            principal_axis_xyz=(float(pa_vec[0]), float(pa_vec[1]), float(pa_vec[2])),
                            up_alignment_cos=float(abs(pa_vec[2])),
                        ),
                        "tool",
                        cand_eid,
                        extra_ids,
                        resolve_meta,
                    )
            st_h = snap.entity_states_3d.get(cand_eid)
            if st_h is not None and hasattr(st_h, "obb"):
                obb_w = st_h.obb
                if first_effector_pose_se3 is not None:
                    wp_arr = np.asarray(first_effector_pose_se3, dtype=np.float64)
                    if wp_arr.shape == (3,) and np.isfinite(wp_arr).all():
                        R_eff = np.eye(3, dtype=np.float64)
                        t_eff = wp_arr.reshape(3)
                    elif wp_arr.shape == (4, 4) and np.isfinite(wp_arr).all():
                        T_eff = _normalize_se3(wp_arr)
                        R_eff = T_eff[:3, :3]
                        t_eff = T_eff[:3, 3]
                    else:
                        R_eff = None
                        t_eff = None
                    if R_eff is not None and t_eff is not None:
                        raw_offset = float(np.linalg.norm(np.asarray(obb_w.center_xyz_m, dtype=np.float64) - t_eff))
                        max_reasonable_offset = max(0.14, 0.75 * max(float(e) for e in obb_w.extents_xyz_m))
                        offset_clamped = False
                        if raw_offset > max_reasonable_offset:
                            rematched = None
                            rematched_eid: str | None = None
                            best_d_rematch = 0.09
                            for r_eid, r_st in snap.entity_states_3d.items():
                                if getattr(r_st, "visibility", "unknown") not in ("verified", "partial"):
                                    continue
                                if not hasattr(r_st, "obb") or float(np.max(r_st.obb.extents_xyz_m)) > 0.35:
                                    continue
                                d_c = float(np.linalg.norm(t_eff - np.asarray(r_st.obb.center_xyz_m, dtype=np.float64)))
                                if d_c <= best_d_rematch:
                                    best_d_rematch = d_c
                                    rematched = r_st.obb
                                    rematched_eid = str(r_eid)
                            if rematched is not None:
                                obb_w = rematched
                                resolve_meta["held_obb_rematched_entity_id"] = rematched_eid
                                resolve_meta["held_obb_stale_offset_m"] = round(raw_offset, 5)
                            else:
                                offset_clamped = True
                                resolve_meta["held_obb_offset_clamped"] = True
                                resolve_meta["held_obb_raw_offset_m"] = round(raw_offset, 5)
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
                        resolve_meta["held_obb_transformed_to_waypoint0"] = True
                        return (
                            OrientedBox3D(
                                center_xyz_m=(float(c_local[0]), float(c_local[1]), float(c_local[2])),
                                extents_xyz_m=ext_eff,
                                rotation_3x3=tuple(tuple(float(v) for v in row) for row in R_local),
                                principal_axis_xyz=(float(pa_local[0]), float(pa_local[1]), float(pa_local[2])),
                                up_alignment_cos=float(abs(pa_local[2])),
                            ),
                            "tool",
                            cand_eid,
                            extra_ids,
                            resolve_meta,
                        )
                return obb_w, "world", cand_eid, extra_ids, resolve_meta
        if raw_key.lower() != "auto":
            raise ValueError(f"Unknown or unmeasured held_obb entity_id: {raw_key!r}")
        return None, str(held_obb_frame), None, extra_ids, resolve_meta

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
                robot_specs={spec_obj.robot_id: copy.deepcopy(payload)},
                cause="observation",
            )
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "status": "ok",
                "robot_id": spec_obj.robot_id,
                "robot_spec": copy.deepcopy(payload),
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
        incoming = state if isinstance(state, RobotState) else RobotState.from_payload(state)
        rid = incoming.robot_id
        with self._tracking_lock:
            with self._lock:
                head = self._store.snapshot()
                self._require_cursor(head, req_cursor)
                rs_delta, lc_upd, tr_upd, st_upd, norm_caps, _, pending_releases = self._prepare_robot_state_commit_locked(
                    head,
                    incoming,
                )
                snap = self._store.commit_bundle(
                    head.cursor,
                    robot_states=copy.deepcopy(rs_delta),
                    entity_lifecycles=lc_upd or None,
                    entity_tracks_4d=tr_upd,
                    station_xyyaw=st_upd,
                    cause="physical_motion",
                )
                self._last_robot_link_capsules_world = norm_caps
                out_state = copy.deepcopy(rs_delta[rid])
            for rel_eid, rel_xyz in pending_releases:
                self._tracker_4d.notify_released(rel_eid, anchor_xyz_m=rel_xyz)
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "status": "ok",
                "robot_id": rid,
                "robot_state": out_state,
                "synced_entity_lifecycles": {k: v.to_dict() for k, v in lc_upd.items()},
            }

    @staticmethod
    def _collect_auto_held_ids_locked(
        snap: SpatialSnapshot,
        *,
        robot_id: str | None = None,
        effector_id: str | None = None,
    ) -> list[str]:
        """Collect auto-excluded held entity IDs, scoped to ``(robot_id, effector_id)`` when provided."""
        out: list[str] = []
        if robot_id is not None:
            rid_s = str(robot_id or "default")
            eid_s = str(effector_id or "default")
            r_st = snap.robot_states.get(rid_s)
            if not isinstance(r_st, Mapping) and rid_s == "default" and len(snap.robot_states) == 1:
                r_st = next(iter(snap.robot_states.values()))
            if isinstance(r_st, Mapping) and isinstance(r_st.get("effectors"), Mapping):
                effs = r_st["effectors"]
                e_st = effs.get(eid_s)
                if not isinstance(e_st, Mapping) and eid_s == "default" and len(effs) == 1:
                    e_st = next(iter(effs.values()))
                if isinstance(e_st, Mapping):
                    hid = e_st.get("held_entity_id")
                    if hid:
                        out.append(str(hid))
                    return out
            for lc_eid, lc_rec in snap.entity_lifecycles.items():
                if lc_rec.state != "held_by_effector":
                    continue
                lc_rid = str((lc_rec.metrics or {}).get("robot_id") or "default")
                if lc_rid == rid_s and (lc_rec.effector_id in (None, eid_s)):
                    out.append(str(lc_eid))
            return out

        for lc_eid, lc_rec in snap.entity_lifecycles.items():
            if lc_rec.state == "held_by_effector":
                out.append(str(lc_eid))
        for r_st in snap.robot_states.values():
            if isinstance(r_st, Mapping) and isinstance(r_st.get("effectors"), Mapping):
                for e_st in r_st["effectors"].values():
                    if isinstance(e_st, Mapping) and e_st.get("held_entity_id"):
                        hid = str(e_st["held_entity_id"])
                        if hid not in out:
                            out.append(hid)
        return out

    def check_whole_arm_clearance(
        self,
        link_capsule_frames: Sequence[Sequence[Capsule3D | Mapping[str, Any]]],
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        robot_id: str | None = None,
        effector_id: str | None = None,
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
        max_robot_camera_skew_ns: int = 100_000_000,
        depth_self_mask_capsules: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
        obstacle_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] = (),
        check_sibling_arms: bool = True,
    ) -> SweptCollisionVerdict:
        """Read-only tri-state 3D whole-arm swept clearance over a sequence of FK world link-capsule frames."""
        target_field_version: int | None = None
        lazy_views = None
        ephemeral_views = None
        ephemeral_free_history: Mapping[str, tuple[CalibratedViewAdapter, ...]] | None = None
        ephemeral_hist_inv: Mapping[str, str] | None = None
        ephemeral_entity_keys: Mapping[str, np.ndarray] | None = None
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
            explicit_mask_in = depth_self_mask_capsules if depth_self_mask_capsules is not None else robot_link_capsules_world
            ownership_plan = resolve_clearance_ownership(
                snap,
                queried_robot_id=robot_id,
                queried_effector_id=effector_id,
                max_skew_ns=int(max_robot_camera_skew_ns),
                check_sibling_arms=bool(check_sibling_arms),
                explicit_depth_mask_capsules=explicit_mask_in,
                explicit_obstacle_capsules=obstacle_capsules_world,
                query_mode="whole_arm",
            )
            eff_robot_capsules = ownership_plan.depth_self_mask_capsules
            # If the cached ClearanceField was integrated with capsules outside this query's verified
            # depth_self_mask_capsules (e.g., an unsynced robot or a sibling arm), rebuild an ephemeral
            # field from retained RGB-D views so stale/sibling capsules NEVER hide real obstacles!
            if target_field_version is not None and ephemeral_views is None:
                snap_cf_caps = self._clearance_field.snapshot_robot_capsules(target_field_version)
                if set(snap_cf_caps) != set(eff_robot_capsules):
                    rec_ret = self._get_retained_record_for_snapshot_locked(snap)
                    ret_views = rec_ret.get("views") if rec_ret else None
                    if not ret_views:
                        ret_views = self._lookup_rgbd_views_locked(snap.cursor)
                    if ret_views:
                        ep_v = self._to_volumetric_views(ret_views)
                        if ep_v:
                            ephemeral_views = ep_v
                            ephemeral_free_history, ephemeral_hist_inv = self._clearance_field.snapshot_free_history(
                                target_field_version
                            )
                            ephemeral_entity_keys = self._clearance_field.snapshot_entity_voxel_keys(
                                target_field_version
                            )
            cur = snap.cursor
            auto_held_ids = (
                self._collect_auto_held_ids_locked(
                    snap,
                    robot_id=ownership_plan.queried_robot_id if (robot_id is not None or snap.robot_states) else None,
                    effector_id=ownership_plan.queried_effector_id if (effector_id is not None or snap.robot_states) else None,
                )
                if bool(auto_exclude_held_lifecycle)
                else []
            )
            # Operational confirmation derives EXCLUSIVELY from owner state at queried cursor & effector.
            owner_held_ids = list(dict.fromkeys(auto_held_ids))
            caller_hypo_held = tuple(str(e) for e in held_entity_ids if str(e) not in owner_held_ids)
            eff_exclude_ids = tuple(dict.fromkeys([*(str(e) for e in exclude_entity_ids), *caller_hypo_held]))
            eff_poses_pos_only = bool(effector_poses_world) and all(
                np.asarray(wp).shape == (3,) for wp in effector_poses_world
            )
            resolved_held_obb, resolved_held_frame, auto_held_obb_entity, extra_obb_ids, held_resolve_meta = self._resolve_held_obb_locked(
                snap,
                held_obb,
                eff_held_ids=owner_held_ids,
                held_obb_frame=held_obb_frame,
                waypoints_pos_only=eff_poses_pos_only,
                allow_entity_id_string=True,
                first_effector_pose_se3=(effector_poses_world[0] if effector_poses_world else None),
            )
            eff_held_ids = tuple(dict.fromkeys(owner_held_ids))
            if extra_obb_ids:
                eff_exclude_ids = tuple(dict.fromkeys([*eff_exclude_ids, *(str(e) for e in extra_obb_ids if str(e) not in eff_held_ids)]))
            raw_region_mems: list[tuple[str, tuple[float, float, float, float, float, float], Mapping[str, Any]]] = []
            if bool(use_merged_region_memory) and snap.region_interiors:
                for rid_m, cand_m in snap.region_interiors.items():
                    obs_c = getattr(cand_m, "observation_cursor", None)
                    if obs_c is None or obs_c.epoch != cur.epoch or obs_c.revision > cur.revision:
                        continue
                    max_age_m = getattr(cand_m, "max_age_revisions", None)
                    if max_age_m is not None and (cur.revision - obs_c.revision) > int(max_age_m):
                        continue
                    if cand_m.views:
                        ib_m = cand_m.interior_bounds_xy_m
                        fl_m = float(cand_m.floor_z_m)
                        rm_m = float(cand_m.rim_z_m)
                        b6 = (
                            float(ib_m[0]) - 0.015,
                            float(ib_m[1]) + 0.015,
                            float(ib_m[2]) - 0.015,
                            float(ib_m[3]) + 0.015,
                            fl_m - 0.015,
                            max(rm_m + 0.08, fl_m + 0.28),
                        )
                        raw_region_mems.append((str(rid_m), b6, dict(cand_m.views)))

        region_free_memories: list[dict[str, Any]] = []
        for rid_m, b6_m, views_m in raw_region_mems:
            v_ad_m = self._to_volumetric_views(views_m)
            if v_ad_m:
                region_free_memories.append({"region_id": rid_m, "bounds_xyz_m": b6_m, "views": tuple(v_ad_m)})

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
            verdict = ephemeral_cf.check_whole_arm_clearance(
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
                exclude_entity_ids=eff_exclude_ids,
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
                collision_obstacle_capsules=ownership_plan.collision_obstacle_capsules,
                collision_obstacle_obbs=ownership_plan.collision_obstacle_obbs,
                free_history_override=ephemeral_free_history,
                history_invalidations_override=ephemeral_hist_inv,
                entity_voxel_keys_override=ephemeral_entity_keys,
            )
            if isinstance(held_obb, str):
                from dataclasses import replace as _dc_replace

                verdict = _dc_replace(
                    verdict,
                    metrics=MappingProxyType(
                        {**dict(verdict.metrics), "auto_held_obb_entity_id": auto_held_obb_entity, **held_resolve_meta}
                    ),
                )
            return apply_ownership_fail_closed(verdict, ownership_plan, active_views=ephemeral_views)

        if lazy_views:
            with self._mapping_lock:
                if self._clearance_field.occupied_voxel_count == 0:
                    target_field_version = self._clearance_field.integrate_views(
                        lazy_views,
                        stride=2,
                        carve_free_space=False,
                        robot_link_capsules_world=eff_robot_capsules or None,
                    )

        try:
            verdict = self._clearance_field.check_whole_arm_clearance(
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
                exclude_entity_ids=eff_exclude_ids,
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
                collision_obstacle_capsules=ownership_plan.collision_obstacle_capsules,
                collision_obstacle_obbs=ownership_plan.collision_obstacle_obbs,
            )
            if isinstance(held_obb, str):
                from dataclasses import replace as _dc_replace

                verdict = _dc_replace(
                    verdict,
                    metrics=MappingProxyType(
                        {**dict(verdict.metrics), "auto_held_obb_entity_id": auto_held_obb_entity, **held_resolve_meta}
                    ),
                )
            return apply_ownership_fail_closed(verdict, ownership_plan, active_views=lazy_views or ())
        except KeyError as exc:
            raise RevisionConflict(
                f"Clearance field version {target_field_version} was evicted concurrently during whole-arm clearance query",
                cursor=self._store.snapshot().cursor,
            ) from exc
