"""FK-vs-RGB-D synchronization verification and multi-arm / multi-robot capsule ownership attribution.

Strictly separates two distinct geometric roles:
  1. ``depth_self_mask_capsules``: world-frame capsules verified synchronized with the pinned RGB-D
     observation (matching ``clock_id`` and ``|timestamp_ns - observation_ns| <= max_skew_ns``)
     belonging to the queried arm — permitted to self-mask RGB-D depth. Stale, mismatched-clock,
     or unsynchronized FK NEVER masks real obstacles.
  2. ``collision_obstacle_capsules`` & ``collision_obstacle_obbs``: sibling arms, companion robots,
     base/torso obstacle links, explicit obstacle capsules, and sibling-held payloads — checked
     analytically as hard collision obstacles (never mixed into the queried arm's depth self-mask).
"""

from __future__ import annotations

from evidencescene.spatial_state.attachments import pending_payload

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace as _dc_replace
from types import MappingProxyType
from typing import Any

import numpy as np

from evidencescene.spatial_state import SpatialSnapshot
from evidencescene.volumetric import (
    Capsule3D,
    OrientedBox3D,
    SweptCollisionVerdict,
    normalize_world_capsules,
)
from evidencescene.volumetric.clearance_primitives import summarize_camera_repositioning

_BASE_ROLE_TAGS = frozenset({"base", "torso", "chassis", "body"})
_UNSYNCED_STATES = frozenset(
    {"missing_sync_metadata", "clock_mismatch", "stale", "missing_camera_sync_metadata"}
)


def _capsule_to_dict(cap: Any) -> dict[str, Any]:
    if isinstance(cap, Mapping):
        return dict(cap)
    if hasattr(cap, "to_dict") and callable(cap.to_dict):
        return dict(cap.to_dict())
    raise TypeError(f"Unsupported capsule entry: {type(cap).__name__}")


def collect_robot_capsules_from_state(raw_state: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Collect robot-level and per-effector world link capsules from a serialized ``RobotState``."""
    if not isinstance(raw_state, Mapping):
        return []
    out: list[dict[str, Any]] = []
    for raw_c in raw_state.get("link_capsules_world") or ():
        out.append(_capsule_to_dict(raw_c))
    effs = raw_state.get("effectors")
    if isinstance(effs, Mapping):
        for eid, est in effs.items():
            if not isinstance(est, Mapping):
                continue
            for raw_c in est.get("link_capsules_world") or ():
                cd = _capsule_to_dict(raw_c)
                if "effector_id" not in cd and "arm_id" not in cd:
                    cd["effector_id"] = str(eid)
                out.append(cd)
    return out


def _collect_camera_clock_times(
    snap: SpatialSnapshot,
    *,
    clock_id: str | None = None,
    observation_ns: int | None = None,
) -> dict[str, list[int]]:
    obs_by_clock: dict[str, list[int]] = {}
    if clock_id is not None and observation_ns is not None:
        obs_by_clock[str(clock_id)] = [int(observation_ns)]
        return obs_by_clock
    for sv in (snap.semantic_views or {}).values():
        s_clk = getattr(sv, "sensor_clock_id", None)
        s_ns = getattr(sv, "observation_ns", None)
        if s_clk is not None and str(s_clk).strip() and s_ns is not None:
            obs_by_clock.setdefault(str(s_clk), []).append(int(s_ns))
    return obs_by_clock


_STATUS_SEVERITY: dict[str, int] = {
    "no_capsules": 0,
    "synchronized": 1,
    "stale": 2,
    "clock_mismatch": 3,
    "missing_camera_sync_metadata": 4,
    "missing_sync_metadata": 5,
}


def _eval_component_sync(
    r_ts: Any,
    r_clk: Any,
    cap_count: int,
    obs_by_clock: Mapping[str, list[int]],
    max_skew: int,
) -> dict[str, Any]:
    r_clk_s = str(r_clk).strip() if r_clk is not None else ""
    ts_int = int(r_ts) if r_ts is not None else None
    if cap_count <= 0:
        return {
            "status": "no_capsules",
            "robot_clock_id": r_clk_s or None,
            "robot_timestamp_ns": ts_int,
            "skew_ns": None,
            "max_skew_ns": max_skew,
            "capsule_count": 0,
        }
    if ts_int is None or not r_clk_s:
        status = "missing_sync_metadata"
        skew_val: int | None = None
    elif not obs_by_clock:
        status = "missing_camera_sync_metadata"
        skew_val = None
    elif r_clk_s not in obs_by_clock:
        status = "clock_mismatch"
        skew_val = None
    else:
        skew_val = max(abs(ts_int - o_ns) for o_ns in obs_by_clock[r_clk_s])
        status = "stale" if skew_val > max_skew else "synchronized"
    return {
        "status": status,
        "robot_clock_id": r_clk_s or None,
        "robot_timestamp_ns": ts_int,
        "skew_ns": skew_val,
        "max_skew_ns": max_skew,
        "capsule_count": int(cap_count),
        "camera_clock_ids": sorted(obs_by_clock.keys()),
    }


def collect_synchronized_robot_capsules(
    raw_state: Mapping[str, Any] | None,
    sync_entry: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Collect ONLY capsule components verified ``synchronized`` in ``sync_entry``."""
    if not isinstance(raw_state, Mapping) or not isinstance(sync_entry, Mapping):
        return []
    out: list[dict[str, Any]] = []
    top_sync = sync_entry.get("top_level")
    if isinstance(top_sync, Mapping):
        if top_sync.get("status") == "synchronized":
            for raw_c in raw_state.get("link_capsules_world") or ():
                out.append(_capsule_to_dict(raw_c))
    elif sync_entry.get("status") == "synchronized":
        for raw_c in raw_state.get("link_capsules_world") or ():
            out.append(_capsule_to_dict(raw_c))

    effs = raw_state.get("effectors")
    eff_sync_map = sync_entry.get("effectors") if isinstance(sync_entry.get("effectors"), Mapping) else {}
    if isinstance(effs, Mapping):
        for eid, est in effs.items():
            if not isinstance(est, Mapping):
                continue
            eid_s = str(eid)
            e_sync = eff_sync_map.get(eid_s)
            is_ok = (
                (e_sync.get("status") == "synchronized")
                if isinstance(e_sync, Mapping)
                else (sync_entry.get("status") == "synchronized")
            )
            if not is_ok:
                continue
            for raw_c in est.get("link_capsules_world") or ():
                cd = _capsule_to_dict(raw_c)
                if "effector_id" not in cd and "arm_id" not in cd:
                    cd["effector_id"] = eid_s
                out.append(cd)
    return out


def evaluate_robot_sync_against_views(
    snap: SpatialSnapshot,
    *,
    clock_id: str | None = None,
    observation_ns: int | None = None,
    max_skew_ns: int = 100_000_000,
    robot_states_override: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Verify each robot and per-effector/top-level capsule group's ``(timestamp_ns, clock_id)`` against RGB-D."""
    obs_by_clock = _collect_camera_clock_times(snap, clock_id=clock_id, observation_ns=observation_ns)
    states_map = robot_states_override if robot_states_override is not None else (snap.robot_states or {})
    max_skew = max(0, int(max_skew_ns))
    out: dict[str, dict[str, Any]] = {}
    for rid, raw_st in states_map.items():
        rid_s = str(rid)
        if not isinstance(raw_st, Mapping):
            continue
        top_caps = list(raw_st.get("link_capsules_world") or ())
        eff_sync: dict[str, dict[str, Any]] = {}
        active_comps: list[tuple[str, dict[str, Any]]] = []

        top_sync: dict[str, Any] | None = None
        if top_caps:
            t_ts = (
                raw_st["top_level_capsules_timestamp_ns"]
                if "top_level_capsules_timestamp_ns" in raw_st
                else raw_st.get("timestamp_ns")
            )
            t_clk = (
                raw_st["top_level_capsules_clock_id"]
                if "top_level_capsules_clock_id" in raw_st
                else raw_st.get("clock_id")
            )
            top_sync = _eval_component_sync(t_ts, t_clk, len(top_caps), obs_by_clock, max_skew)
            active_comps.append(("top_level", top_sync))

        effs = raw_st.get("effectors")
        if isinstance(effs, Mapping):
            for eid, est in effs.items():
                if not isinstance(est, Mapping):
                    continue
                e_caps = list(est.get("link_capsules_world") or ())
                if not e_caps:
                    continue
                e_ts = (
                    est["link_capsules_timestamp_ns"]
                    if "link_capsules_timestamp_ns" in est
                    else raw_st.get("timestamp_ns")
                )
                e_clk = (
                    est["link_capsules_clock_id"]
                    if "link_capsules_clock_id" in est
                    else raw_st.get("clock_id")
                )
                es_info = _eval_component_sync(e_ts, e_clk, len(e_caps), obs_by_clock, max_skew)
                eff_sync[str(eid)] = es_info
                active_comps.append((str(eid), es_info))

        total_caps = sum(int(ci["capsule_count"]) for _, ci in active_comps)
        if not active_comps or total_caps <= 0:
            r_ts = raw_st.get("timestamp_ns")
            r_clk = raw_st.get("clock_id")
            r_clk_s = str(r_clk).strip() if r_clk is not None else ""
            out[rid_s] = {
                "status": "no_capsules",
                "robot_clock_id": r_clk_s or None,
                "robot_timestamp_ns": int(r_ts) if r_ts is not None else None,
                "skew_ns": None,
                "max_skew_ns": max_skew,
                "capsule_count": 0,
            }
            continue

        worst_status = max(
            (str(ci["status"]) for _, ci in active_comps),
            key=lambda st_k: _STATUS_SEVERITY.get(st_k, 0),
        )
        stale_comps = [cname for cname, ci in active_comps if ci["status"] in _UNSYNCED_STATES]
        all_have_skew = all(ci.get("skew_ns") is not None for _, ci in active_comps)
        agg_skew = max(int(ci["skew_ns"]) for _, ci in active_comps) if all_have_skew else None
        ts_vals = [int(ci["robot_timestamp_ns"]) for _, ci in active_comps if ci.get("robot_timestamp_ns") is not None]
        agg_ts = min(ts_vals) if ts_vals else None
        clks = sorted({str(ci["robot_clock_id"]) for _, ci in active_comps if ci.get("robot_clock_id")})
        agg_clk = clks[0] if len(clks) == 1 else (",".join(clks) if clks else None)
        entry: dict[str, Any] = {
            "status": worst_status,
            "robot_clock_id": agg_clk,
            "robot_timestamp_ns": agg_ts,
            "skew_ns": agg_skew,
            "max_skew_ns": max_skew,
            "capsule_count": total_caps,
            "camera_clock_ids": sorted(obs_by_clock.keys()),
        }
        if stale_comps:
            entry["stale_components"] = stale_comps
        if eff_sync:
            entry["effectors"] = eff_sync
        if top_sync is not None:
            entry["top_level"] = top_sync
        out[rid_s] = entry
    return out


def _resolve_sibling_held_obb(
    snap: SpatialSnapshot,
    held_eid: str,
    eff_state: Mapping[str, Any] | None,
) -> OrientedBox3D | None:
    """Resolve current world-frame ``OrientedBox3D`` of a sibling arm's held payload without fabricating geometry."""
    lc = (snap.entity_lifecycles or {}).get(held_eid)
    pose_raw = eff_state.get("pose_se3") if isinstance(eff_state, Mapping) else None
    T_eff: np.ndarray | None = None
    if pose_raw is not None:
        arr = np.asarray(pose_raw, dtype=np.float64)
        if arr.shape == (4, 4) and np.isfinite(arr).all():
            T_eff = arr

    # 1. Rigidly transform saved tool-local OBB by the sibling effector's current world pose
    if lc is not None and T_eff is not None:
        raw_loc = (lc.metrics or {}).get("held_obb_tool_local")
        if isinstance(raw_loc, Mapping):
            c_loc = np.asarray(raw_loc["center_xyz_m"], dtype=np.float64).reshape(3)
            ext_loc = np.asarray(raw_loc["extents_xyz_m"], dtype=np.float64).reshape(3)
            R_loc = np.asarray(raw_loc["rotation_3x3"], dtype=np.float64).reshape(3, 3)
            R_w = T_eff[:3, :3] @ R_loc
            c_w = T_eff[:3, :3] @ c_loc + T_eff[:3, 3]
            pa_w = R_w[:, 0]
            pa_n = float(np.linalg.norm(pa_w))
            if pa_n > 1e-9:
                pa_w = pa_w / pa_n
            return OrientedBox3D(
                center_xyz_m=(float(c_w[0]), float(c_w[1]), float(c_w[2])),
                extents_xyz_m=(float(ext_loc[0]), float(ext_loc[1]), float(ext_loc[2])),
                rotation_3x3=tuple(tuple(float(v) for v in row) for row in R_w),
                principal_axis_xyz=(float(pa_w[0]), float(pa_w[1]), float(pa_w[2])),
                up_alignment_cos=float(abs(pa_w[2])),
            )

    # 2. Fall back to currently observed world OBB in EntityGraph when consistent with effector pose
    st = (snap.entity_states_3d or {}).get(held_eid)
    if st is not None and getattr(st, "obb", None) is not None:
        obb = st.obb
        if T_eff is None:
            return obb
        dist_tcp = float(np.linalg.norm(obb.center_array() - T_eff[:3, 3]))
        max_allow = max(0.18, 0.85 * float(np.max(obb.extents_array())))
        if dist_tcp <= max_allow:
            return obb
        # If effector pose moved far away from old entity_states_3d without tool-local grasp OBB,
        # check whether we have the original grasp effector_pose_se3 in lifecycle metrics to transport rigidly.
        if lc is not None and isinstance((lc.metrics or {}).get("effector_pose_se3"), Sequence):
            T0 = np.asarray(lc.metrics["effector_pose_se3"], dtype=np.float64)
            if T0.shape == (4, 4) and np.isfinite(T0).all():
                dR = T_eff[:3, :3] @ T0[:3, :3].T
                c_w = dR @ (obb.center_array() - T0[:3, 3]) + T_eff[:3, 3]
                R_w = dR @ obb.rotation_matrix()
                pa_w = dR @ np.asarray(obb.principal_axis_xyz, dtype=np.float64).reshape(3)
                pa_n = float(np.linalg.norm(pa_w))
                if pa_n > 1e-9:
                    pa_w = pa_w / pa_n
                return OrientedBox3D(
                    center_xyz_m=(float(c_w[0]), float(c_w[1]), float(c_w[2])),
                    extents_xyz_m=tuple(float(v) for v in obb.extents_xyz_m),
                    rotation_3x3=tuple(tuple(float(v) for v in row) for row in R_w),
                    principal_axis_xyz=(float(pa_w[0]), float(pa_w[1]), float(pa_w[2])),
                    up_alignment_cos=float(abs(pa_w[2])),
                )
    return None


@dataclass(frozen=True)
class ClearanceOwnershipPlan:
    """Explicit separation of depth self-mask ownership, collision obstacle ownership, and FK sync."""

    queried_robot_id: str
    queried_effector_id: str
    query_mode: str
    robot_sync_status: Mapping[str, Mapping[str, Any]]
    unsynced_robots: tuple[str, ...]
    depth_self_mask_capsules: tuple[Capsule3D, ...]
    depth_self_mask_source: str
    collision_obstacle_capsules: tuple[tuple[str, Capsule3D], ...]
    collision_obstacle_obbs: tuple[tuple[str, OrientedBox3D], ...]
    sibling_arms: tuple[str, ...]
    missing_sibling_arms: tuple[str, ...]
    missing_sibling_payloads: tuple[str, ...]
    payload_pending: bool = False
    missing_payload_geometry: bool = False
    ambiguous_queried_effector: bool = False
    ambiguous_queried_robot: bool = False
    untagged_multi_arm_capsules: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    unsynced_components: tuple[str, ...] = ()

    def to_metrics(self) -> dict[str, Any]:
        obs_by_owner: dict[str, int] = {}
        for oid, _ in self.collision_obstacle_capsules:
            obs_by_owner[oid] = obs_by_owner.get(oid, 0) + 1
        return {
            "queried_robot_id": self.queried_robot_id,
            "queried_effector_id": self.queried_effector_id,
            "query_mode": self.query_mode,
            "depth_self_mask_source": self.depth_self_mask_source,
            "depth_self_mask_capsule_count": len(self.depth_self_mask_capsules),
            "collision_obstacle_capsule_count": len(self.collision_obstacle_capsules),
            "collision_obstacle_owners": obs_by_owner,
            "collision_obstacle_payload_entity_ids": [oid for oid, _ in self.collision_obstacle_obbs],
            "sibling_arms": list(self.sibling_arms),
            "missing_sibling_arms": list(self.missing_sibling_arms),
            "missing_sibling_payloads": list(self.missing_sibling_payloads),
            "unsynced_robots": list(self.unsynced_robots),
            "unsynced_components": list(self.unsynced_components),
            "untagged_multi_arm_robots": sorted(self.untagged_multi_arm_capsules.keys()),
            "untagged_capsule_counts": dict(self.untagged_multi_arm_capsules),
            "ambiguous_queried_effector": bool(self.ambiguous_queried_effector),
            "ambiguous_queried_robot": bool(self.ambiguous_queried_robot),
        }


def resolve_clearance_ownership(
    snap: SpatialSnapshot,
    *,
    queried_robot_id: str | None = None,
    queried_effector_id: str | None = None,
    max_skew_ns: int = 100_000_000,
    check_sibling_arms: bool = True,
    explicit_depth_mask_capsules: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
    explicit_obstacle_capsules: Sequence[Capsule3D | Mapping[str, Any]] = (),
    query_mode: str = "whole_arm",
) -> ClearanceOwnershipPlan:
    """Resolve synchronized depth self-mask vs analytic collision obstacle ownership at ``snap``."""
    sync_map = evaluate_robot_sync_against_views(snap, max_skew_ns=max_skew_ns)

    # Enumerate all known robots and effectors across RobotSpec + RobotState
    known_robots = sorted(set((snap.robot_specs or {}).keys()) | set((snap.robot_states or {}).keys()))
    effectors_by_robot: dict[str, list[str]] = {}
    for rid in known_robots:
        eff_set: list[str] = []
        raw_spec = (snap.robot_specs or {}).get(rid)
        if raw_spec is not None:
            spec_effs = raw_spec.effectors if hasattr(raw_spec, "effectors") else (raw_spec.get("effectors") if isinstance(raw_spec, Mapping) else {})
            for eid in (spec_effs or {}).keys():
                if str(eid) not in eff_set:
                    eff_set.append(str(eid))
        raw_st = (snap.robot_states or {}).get(rid)
        if isinstance(raw_st, Mapping):
            st_effs = raw_st.get("effectors")
            if isinstance(st_effs, Mapping):
                for eid in st_effs.keys():
                    if str(eid) not in eff_set:
                        eff_set.append(str(eid))
            for cd in raw_st.get("link_capsules_world") or ():
                if isinstance(cd, Mapping):
                    ce = cd.get("effector_id") or cd.get("arm_id")
                    if ce is not None and str(ce).strip() and str(ce).strip().lower() not in _BASE_ROLE_TAGS:
                        if str(ce).strip() not in eff_set:
                            eff_set.append(str(ce).strip())
        if not eff_set:
            eff_set.append("default")
        effectors_by_robot[rid] = eff_set

    # Resolve effective queried (robot_id, effector_id)
    req_rid = str(queried_robot_id or "default")
    req_eid = str(queried_effector_id or "default")
    ambig_robot = False
    ambig_eff = False
    if req_rid in known_robots:
        q_rid = req_rid
    elif req_rid == "default" and len(known_robots) == 1:
        q_rid = known_robots[0]
    elif req_rid == "default" and len(known_robots) > 1:
        q_rid = req_rid
        ambig_robot = bool(query_mode == "whole_arm" and check_sibling_arms)
    else:
        q_rid = req_rid

    q_effs = effectors_by_robot.get(q_rid, ["default"])
    if req_eid in q_effs:
        q_eid = req_eid
    elif req_eid == "default" and len(q_effs) == 1:
        q_eid = q_effs[0]
    elif req_eid == "default" and len(q_effs) > 1:
        q_eid = req_eid
        ambig_eff = bool(query_mode == "whole_arm" and check_sibling_arms)
    else:
        q_eid = req_eid

    # Partition every robot's capsules by explicit owner `(rid, eid)` vs `base` vs untagged multi-arm,
    # retaining exact per-source synchronization status so partial updates NEVER mask stale arms.
    arm_caps: dict[tuple[str, str], list[Capsule3D]] = {}
    arm_caps_synced: dict[tuple[str, str], list[Capsule3D]] = {}
    base_caps: dict[str, list[Capsule3D]] = {}
    untagged_multi_arm_counts: dict[str, int] = {}
    arm_sync_sources: dict[tuple[str, str], set[str]] = {}

    for rid, raw_st in (snap.robot_states or {}).items():
        rid_s = str(rid)
        if not isinstance(raw_st, Mapping):
            continue
        r_effs = effectors_by_robot.get(rid_s, ["default"])
        r_sync = sync_map.get(rid_s, {})
        top_sync_info = r_sync.get("top_level") if isinstance(r_sync.get("top_level"), Mapping) else r_sync
        top_is_synced = top_sync_info.get("status") == "synchronized"
        eff_sync_map = r_sync.get("effectors") if isinstance(r_sync.get("effectors"), Mapping) else {}

        # (a) Top-level RobotState.link_capsules_world
        for raw_c in raw_st.get("link_capsules_world") or ():
            cd = _capsule_to_dict(raw_c)
            norm_list = normalize_world_capsules([cd])
            if not norm_list:
                continue
            cap_obj = norm_list[0]
            c_role = str(cd.get("owner_role") or "").strip().lower()
            raw_ce = cd.get("effector_id") or cd.get("arm_id")
            c_eff = str(raw_ce).strip() if raw_ce is not None else ""
            if c_role in _BASE_ROLE_TAGS or c_eff.lower() in _BASE_ROLE_TAGS:
                base_caps.setdefault(rid_s, []).append(cap_obj)
            elif c_eff:
                arm_caps.setdefault((rid_s, c_eff), []).append(cap_obj)
                arm_sync_sources.setdefault((rid_s, c_eff), set()).add("top_level")
                if top_is_synced:
                    arm_caps_synced.setdefault((rid_s, c_eff), []).append(cap_obj)
            elif len(r_effs) <= 1:
                arm_caps.setdefault((rid_s, r_effs[0]), []).append(cap_obj)
                arm_sync_sources.setdefault((rid_s, r_effs[0]), set()).add("top_level")
                if top_is_synced:
                    arm_caps_synced.setdefault((rid_s, r_effs[0]), []).append(cap_obj)
            else:
                untagged_multi_arm_counts[rid_s] = untagged_multi_arm_counts.get(rid_s, 0) + 1

        # (b) Per-effector EffectorState.link_capsules_world
        st_effs = raw_st.get("effectors")
        if isinstance(st_effs, Mapping):
            for eid_k, est_v in st_effs.items():
                if not isinstance(est_v, Mapping):
                    continue
                eid_s = str(eid_k)
                e_sync_info = eff_sync_map.get(eid_s) if isinstance(eff_sync_map.get(eid_s), Mapping) else r_sync
                e_is_synced = e_sync_info.get("status") == "synchronized"
                for raw_c in est_v.get("link_capsules_world") or ():
                    cd = _capsule_to_dict(raw_c)
                    norm_list = normalize_world_capsules([cd])
                    if not norm_list:
                        continue
                    cap_obj = norm_list[0]
                    c_role = str(cd.get("owner_role") or "").strip().lower()
                    raw_ce = cd.get("effector_id") or cd.get("arm_id")
                    c_eff = str(raw_ce).strip() if (raw_ce is not None and str(raw_ce).strip()) else eid_s
                    if c_role in _BASE_ROLE_TAGS or c_eff.lower() in _BASE_ROLE_TAGS:
                        base_caps.setdefault(rid_s, []).append(cap_obj)
                    else:
                        arm_caps.setdefault((rid_s, c_eff), []).append(cap_obj)
                        arm_sync_sources.setdefault((rid_s, c_eff), set()).add(eid_s)
                        if e_is_synced:
                            arm_caps_synced.setdefault((rid_s, c_eff), []).append(cap_obj)

    # 1. Depth self-mask capsules (STRICTLY synchronized queried arm — NEVER unsynced, NEVER sibling arms)
    if explicit_depth_mask_capsules is not None:
        depth_mask = normalize_world_capsules(explicit_depth_mask_capsules)
        mask_source = "explicit_query"
    else:
        q_sync_info = sync_map.get(q_rid, {})
        q_sync_st = q_sync_info.get("status", "no_capsules")
        if query_mode == "whole_arm" or not ambig_eff:
            q_list_synced = list(arm_caps_synced.get((q_rid, q_eid), ()))
            q_list_all = list(arm_caps.get((q_rid, q_eid), ()))
            if q_list_synced and len(q_list_synced) == len(q_list_all):
                depth_mask = tuple(dict.fromkeys(q_list_synced))
                mask_source = "synced_queried_arm"
            elif q_list_all or q_sync_st in _UNSYNCED_STATES:
                # If ANY queried-arm capsule source is unsynchronized, do NOT self-mask with unsynced geometry
                depth_mask = tuple(dict.fromkeys(q_list_synced))
                mask_source = "synced_queried_arm_partial" if depth_mask else "none_unsynchronized"
            else:
                depth_mask = ()
                mask_source = "empty"
        else:
            if q_sync_st == "synchronized":
                all_q = [c for (r_k, _), cl in arm_caps_synced.items() if r_k == q_rid for c in cl]
                depth_mask = tuple(dict.fromkeys(all_q))
                mask_source = "synced_robot_state" if depth_mask else "empty"
            elif q_sync_st in _UNSYNCED_STATES:
                depth_mask = ()
                mask_source = "none_unsynchronized"
            else:
                depth_mask = ()
                mask_source = "empty"

    # 2. Analytic collision obstacles: sibling arms + base/torso + sibling held payloads + explicit obstacles
    obs_capsules: list[tuple[str, Capsule3D]] = []
    obs_obbs: list[tuple[str, OrientedBox3D]] = []
    sibling_arms: list[str] = []
    missing_sibling_arms: list[str] = []
    missing_sibling_payloads: list[str] = []

    if query_mode == "whole_arm" and check_sibling_arms:
        for rid in known_robots:
            for cap_b in base_caps.get(rid, ()):
                obs_capsules.append((f"robot:{rid}:base", cap_b))
            for eid in effectors_by_robot.get(rid, ("default",)):
                if (rid, eid) == (q_rid, q_eid):
                    continue
                arm_label = f"{rid}:{eid}"
                sibling_arms.append(arm_label)
                sib_c_list = arm_caps.get((rid, eid), [])
                if sib_c_list:
                    owner_tag = f"robot:{rid}:{eid}"
                    for sc in sib_c_list:
                        obs_capsules.append((owner_tag, sc))
                else:
                    missing_sibling_arms.append(arm_label)

                # Resolve sibling arm's held payload(s)
                sib_st = (snap.robot_states or {}).get(rid)
                sib_eff_st = (
                    (sib_st.get("effectors") or {}).get(eid)
                    if isinstance(sib_st, Mapping) and isinstance(sib_st.get("effectors"), Mapping)
                    else None
                )
                held_ids: list[str] = []
                if isinstance(sib_eff_st, Mapping) and sib_eff_st.get("held_entity_id"):
                    held_ids.append(str(sib_eff_st["held_entity_id"]))
                for lc_eid, lc_rec in (snap.entity_lifecycles or {}).items():
                    if lc_rec.state != "held_by_effector":
                        continue
                    lc_rid = str((lc_rec.metrics or {}).get("robot_id") or "default")
                    lc_eff = str(lc_rec.effector_id or "default")
                    if lc_rid == rid and lc_eff == eid and str(lc_eid) not in held_ids:
                        held_ids.append(str(lc_eid))
                for hid in held_ids:
                    obb_h = _resolve_sibling_held_obb(snap, hid, sib_eff_st)
                    if obb_h is not None:
                        obs_obbs.append((hid, obb_h))
                    else:
                        missing_sibling_payloads.append(f"{arm_label}:held:{hid}")

    # Explicit obstacle capsules from query
    for idx, raw_obs_c in enumerate(explicit_obstacle_capsules or ()):
        cd = _capsule_to_dict(raw_obs_c)
        norm_c = normalize_world_capsules([cd])
        if not norm_c:
            continue
        owner_id = str(
            cd.get("owner_id")
            or cd.get("robot_id")
            or cd.get("effector_id")
            or cd.get("arm_id")
            or f"obstacle_capsule:{idx}"
        )
        obs_capsules.append((owner_id, norm_c[0]))

    # 3. Collect unsynchronized robots/components and untagged multi-arm capsules that affect safety of this query
    unsynced: list[str] = []
    unsynced_comps: list[str] = []
    relevant_untagged: dict[str, int] = {}
    for rid, cnt in sorted(untagged_multi_arm_counts.items()):
        if rid == q_rid or (query_mode == "whole_arm" and check_sibling_arms):
            relevant_untagged[rid] = int(cnt)

    for rid, info in sorted(sync_map.items()):
        if not (rid == q_rid or check_sibling_arms or query_mode != "whole_arm"):
            continue
        # Inspect per-component sync so partial updates NEVER clear stale sibling/top-level geometry!
        comp_map: dict[str, Mapping[str, Any]] = {}
        if isinstance(info.get("top_level"), Mapping):
            comp_map["top_level"] = info["top_level"]
        if isinstance(info.get("effectors"), Mapping):
            for ek, ev in info["effectors"].items():
                if isinstance(ev, Mapping):
                    comp_map[str(ek)] = ev

        if not comp_map:
            if info.get("status") in _UNSYNCED_STATES:
                if not (mask_source == "explicit_query" and rid == q_rid and not check_sibling_arms):
                    unsynced.append(rid)
                    unsynced_comps.append(f"{rid}={info['status']}")
            continue

        # Determine which components on `rid` are used by this query
        if query_mode == "whole_arm" and not check_sibling_arms:
            if rid != q_rid or mask_source == "explicit_query":
                continue
            q_sources = arm_sync_sources.get((q_rid, q_eid), set())
            checked_keys = sorted(k for k in comp_map if (k in q_sources or k == q_eid))
        else:
            checked_keys = sorted(comp_map.keys())
            if mask_source == "explicit_query" and rid == q_rid:
                # Explicit depth self-mask overrides ONLY queried arm's own effector capsules, NEVER sibling arms!
                checked_keys = [k for k in checked_keys if k != q_eid]

        rid_has_unsynced = False
        for ck in checked_keys:
            cst = comp_map[ck].get("status")
            if cst in _UNSYNCED_STATES:
                rid_has_unsynced = True
                unsynced_comps.append(f"{rid}:{ck}={cst}")
        if rid_has_unsynced:
            unsynced.append(rid)

    return ClearanceOwnershipPlan(
        queried_robot_id=q_rid,
        queried_effector_id=q_eid,
        query_mode=query_mode,
        robot_sync_status=MappingProxyType({k: MappingProxyType(dict(v)) for k, v in sync_map.items()}),
        unsynced_robots=tuple(unsynced),
        unsynced_components=tuple(unsynced_comps),
        depth_self_mask_capsules=depth_mask,
        depth_self_mask_source=mask_source,
        collision_obstacle_capsules=tuple(obs_capsules),
        collision_obstacle_obbs=tuple(obs_obbs),
        sibling_arms=tuple(sibling_arms),
        missing_sibling_arms=tuple(missing_sibling_arms),
        missing_sibling_payloads=tuple(missing_sibling_payloads),
        payload_pending=pending_payload(snap, q_rid, q_eid),
        ambiguous_queried_effector=ambig_eff,
        ambiguous_queried_robot=ambig_robot,
        untagged_multi_arm_capsules=MappingProxyType(relevant_untagged),
    )


def apply_ownership_fail_closed(
    verdict: SweptCollisionVerdict,
    plan: ClearanceOwnershipPlan,
    *,
    active_views: Sequence[Any] = (),
) -> SweptCollisionVerdict:
    """Attach ownership/sync receipts and fail closed to ``unknown`` when sync or sibling geometry is missing.

    Invariant: measured or analytic ``blocked`` STRICTLY dominates ``unknown`` and is never downgraded.
    """
    extra_metrics = {
        **dict(verdict.metrics),
        "capsule_ownership": plan.to_metrics(),
        "robot_sync_status": {k: dict(v) for k, v in plan.robot_sync_status.items()},
    }
    if verdict.decision == "blocked":
        return _dc_replace(verdict, metrics=MappingProxyType(extra_metrics))

    can_reposition, rec_role, rec_cam = summarize_camera_repositioning(active_views)

    if verdict.decision == "clear":
        if plan.unsynced_robots or plan.unsynced_components:
            miss_ev = (
                [f"synchronized_robot_state:{comp.split('=', 1)[0]}" for comp in plan.unsynced_components]
                if plan.unsynced_components
                else [f"synchronized_robot_state:{rid}" for rid in plan.unsynced_robots]
            )
            reasons_detail = (
                ", ".join(plan.unsynced_components)
                if plan.unsynced_components
                else ", ".join(f"{rid}={plan.robot_sync_status[rid]['status']}" for rid in plan.unsynced_robots)
            )
            hint = {
                "missing_evidence": miss_ev,
                "target_entity_id": None,
                "region_id": None,
                "recommended_camera_role": rec_role if can_reposition else None,
                "recommended_camera_id": rec_cam if can_reposition else None,
                "recommended_viewpoint_xyz_m": None,
                "reason": (
                    f"Robot FK capsules are not synchronized with the pinned RGB-D observation ({reasons_detail}). "
                    "Refresh all active arms' RobotState link_capsules_world with matching clock_id and timestamp_ns "
                    "within max_robot_camera_skew_ns (or pass robot_state atomically in ingest_frames) before certifying clear."
                ),
                "unknown_cause": "robot_state_unsynchronized",
                "camera_repositioning_supported": can_reposition,
            }
            extra_metrics["unknown_cause"] = "robot_state_unsynchronized"
            return _dc_replace(
                verdict,
                decision="unknown",
                safe_travel_fraction=0.0,
                safe_travel_distance_m=0.0,
                unknown_cause="robot_state_unsynchronized",
                reason="robot_state_unsynchronized_with_rgbd",
                reobservation_hint=hint,
                metrics=MappingProxyType(extra_metrics),
            )

        if (
            plan.ambiguous_queried_robot
            or plan.ambiguous_queried_effector
            or plan.missing_sibling_arms
            or plan.missing_sibling_payloads
            or plan.untagged_multi_arm_capsules
        ):
            miss_ev: list[str] = []
            if plan.ambiguous_queried_robot:
                miss_ev.append("explicit_queried_robot_id")
            if plan.ambiguous_queried_effector:
                miss_ev.append(f"explicit_queried_effector_id:{plan.queried_robot_id}")
            for arm_id in plan.missing_sibling_arms:
                miss_ev.append(f"sibling_arm_link_capsules:{arm_id}")
            for pay_id in plan.missing_sibling_payloads:
                miss_ev.append(f"sibling_held_payload_obb:{pay_id}")
            for u_rid, u_cnt in sorted(plan.untagged_multi_arm_capsules.items()):
                miss_ev.append(f"unattributed_robot_link_capsules:{u_rid}:{u_cnt}")
            only_untagged = bool(
                plan.untagged_multi_arm_capsules
                and not (
                    plan.ambiguous_queried_robot
                    or plan.ambiguous_queried_effector
                    or plan.missing_sibling_arms
                    or plan.missing_sibling_payloads
                )
            )
            hint = {
                "missing_evidence": miss_ev,
                "target_entity_id": None,
                "region_id": None,
                "recommended_camera_role": rec_role if can_reposition else None,
                "recommended_camera_id": rec_cam if can_reposition else None,
                "recommended_viewpoint_xyz_m": None,
                "reason": (
                    "Multi-arm RobotState contains unattributed top-level link_capsules_world without effector_id "
                    f"or owner_role='base' ({', '.join(miss_ev)}). Tag every capsule with effector_id / owner_role='base' "
                    "or publish per-effector EffectorState(link_capsules_world=...) before certifying clear."
                    if only_untagged
                    else "Cannot certify collision-free multi-arm whole-arm clearance without complete attributed sibling arm "
                    f"and held-payload geometry ({', '.join(miss_ev)}). Provide per-effector "
                    "EffectorState(link_capsules_world=...) or effector-tagged capsules and held payload OBBs."
                ),
                "unknown_cause": "missing_sibling_robot_geometry",
                "camera_repositioning_supported": can_reposition,
            }
            extra_metrics["unknown_cause"] = "missing_sibling_robot_geometry"
            return _dc_replace(
                verdict,
                decision="unknown",
                safe_travel_fraction=0.0,
                safe_travel_distance_m=0.0,
                unknown_cause="missing_sibling_robot_geometry",
                reason=(
                    "unattributed_multi_arm_robot_capsules"
                    if only_untagged
                    else "missing_sibling_robot_or_payload_geometry"
                ),
                reobservation_hint=hint,
                metrics=MappingProxyType(extra_metrics),
            )

        if plan.payload_pending or plan.missing_payload_geometry:
            missing = "payload_geometry" if plan.missing_payload_geometry else "verified_payload_attachment"
            extra_metrics["unknown_cause"] = "unverified_payload"
            return _dc_replace(
                verdict, decision="unknown", reason="payload_geometry_missing" if plan.missing_payload_geometry else "payload_attachment_unverified",
                safe_travel_fraction=0.0, safe_travel_distance_m=0.0,
                unknown_cause="unverified_payload",
                reobservation_hint={
                    "missing_evidence": [missing],
                    "reason": "Observe the payload geometry and its motion relative to the effector.",
                    "unknown_cause": "unverified_payload",
                },
                metrics=MappingProxyType(extra_metrics),
            )

    return _dc_replace(verdict, metrics=MappingProxyType(extra_metrics))


__all__ = [
    "ClearanceOwnershipPlan",
    "apply_ownership_fail_closed",
    "collect_robot_capsules_from_state",
    "collect_synchronized_robot_capsules",
    "evaluate_robot_sync_against_views",
    "resolve_clearance_ownership",
]
