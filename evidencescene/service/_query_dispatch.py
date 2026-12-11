"""Plane-2 Read-Only, Cursor-Pinned Query dispatch handlers for SceneService."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from evidencescene.protocol.errors import InvalidRequestError, RevisionConflict
from evidencescene.protocol.queries import (
    CONTACT_CERTIFICATION_VERSION,
    ContactCheck,
    ContainmentCheck,
    CorridorQuery,
    ForegroundQuery,
    GraspRetentionCheck,
    LiftEvacuationCheck,
    MatingAlignmentQuery,
    PrecisionFeatureQuery,
    RelocationCheck,
    SeparationCheck,
    StabilityCheck,
    SurfaceContinuityCheck,
    SweptPathQuery,
    ToolTipQuery,
    WholeArmTrajectoryQuery,
    parse_clearance_query,
    parse_precision_query,
    parse_verification_check,
)
from evidencescene.protocol.requests import CONTACT_MODES, DropSlotQueryParams, RoiChangeQuery
from evidencescene.protocol.robot import GripperSpec, ReachCapabilitySpec
from evidencescene.protocol.types import SceneCursor, json_sanitize
from evidencescene.service._coercion import (
    coerce_capsule,
    coerce_contact,
    coerce_frame,
    coerce_mask_hint,
    coerce_obb,
    coerce_precision_feature,
    normalize_envelope,
    parse_optional_cursor,
    pin_read_snapshot,
    resolve_read_cursors,
    resolve_robot_context,
)
from evidencescene.service._claims import evaluate_claim, find_matches
from evidencescene.service._attachment_evidence import suppress_reobservation_when_attachment_verified
from evidencescene.service._contact_candidates import register_certified_contact_candidates
from evidencescene.spatial_runtime.robot_ownership import resolve_clearance_ownership
from evidencescene.volumetric import Capsule3D


def _handle_claim_query(scene: Any, query_name: str, p: Mapping[str, Any], default_cur: SceneCursor) -> Any:
    """Produce a claim or match receipt from cursor-pinned evidence.

    The claim/pattern arrives on the wire as a tagged mapping and is rebuilt by
    ``decode_wire`` before evaluation, so a caller that only ever sees JSON exercises the
    same path as one holding the typed objects.
    """
    from evidencescene.protocol.claims import decode_wire, encode_wire

    at_cur, _exp_cur = resolve_read_cursors(scene, p)
    cursor = at_cur or default_cur

    raw = p.get("claim") if query_name == "evaluate" else p.get("pattern")
    if raw is None:
        raise InvalidRequestError(f"{query_name} requires a {'claim' if query_name == 'evaluate' else 'pattern'}")
    value = decode_wire(raw)

    if query_name == "evaluate":
        receipt = evaluate_claim(scene.runtime, value, cursor)
    else:
        receipt = find_matches(scene.runtime, value, cursor)
    return normalize_envelope(encode_wire(receipt.to_dict()), cursor)


def _handle_entities(scene: Any, p: Mapping[str, Any], default_cur: SceneCursor) -> Any:
    """Atomic single-snapshot MVCC readout of entity states, lifecycles, and 4D tracks."""
    rt = scene.runtime
    eid = p.get("entity_id")
    states_filter = p.get("states")
    include_lc = bool(p.get("include_lifecycles", True))
    include_tr = bool(p.get("include_tracks", True))

    # Pin ONE MVCC snapshot so states, lifecycles, and 4D tracks never tear across revisions
    snap, pinned_cur, _ = pin_read_snapshot(scene, p)

    st_raw = rt.get_entity_states(
        entity_id=eid,
        cursor=pinned_cur,
        expected_cursor=None,
        include_projected_bboxes=bool(p.get("include_projected_bboxes", True)),
    )
    if eid is not None:
        st_val = st_raw.get("entity_state")
        states_map = {str(eid): st_val} if st_val is not None else {}
    else:
        states_map = dict(st_raw.get("entity_states_3d") or {})

    matched_lc_map: dict[str, Any] = {}
    if include_lc or states_filter is not None:
        lc_raw = rt.get_entity_lifecycles(
            entity_id=eid,
            states=states_filter,
            cursor=pinned_cur,
            expected_cursor=None,
        )
        if eid is not None:
            lc_val = lc_raw.get("lifecycle")
            if lc_val is not None and (states_filter is None or lc_val.get("state") in set(states_filter)):
                matched_lc_map = {str(eid): lc_val}
        else:
            matched_lc_map = dict(lc_raw.get("lifecycles") or {})

    tracks_map: dict[str, Any] = {}
    if include_tr:
        if eid is not None:
            tr_obj = snap.entity_tracks_4d.get(str(eid))
            if tr_obj is not None:
                tracks_map[str(eid)] = json_sanitize(tr_obj)
        else:
            for k_tr, tr_obj in snap.entity_tracks_4d.items():
                tracks_map[str(k_tr)] = json_sanitize(tr_obj)

    if states_filter is not None:
        allowed_ids = set(matched_lc_map.keys())
        states_map = {k: v for k, v in states_map.items() if k in allowed_ids}
        tracks_map = {k: v for k, v in tracks_map.items() if k in allowed_ids}
        lifecycles_map = matched_lc_map if include_lc else {}
        all_ids = sorted(allowed_ids)
    else:
        lifecycles_map = matched_lc_map if include_lc else {}
        all_ids = sorted(set(states_map.keys()) | set(lifecycles_map.keys()) | set(tracks_map.keys()))

    merged = {
        k: {
            "state": states_map.get(k),
            "lifecycle": lifecycles_map.get(k),
            "track": tracks_map.get(k),
        }
        for k in all_ids
    }
    return normalize_envelope(
        {
            "cursor": pinned_cur.to_dict(),
            "status": "ok",
            "entities": merged,
            "entity_states_3d": states_map,
            "entity_lifecycles": lifecycles_map,
            "entity_tracks": tracks_map,
            "support_plane_z_m": st_raw.get("support_plane_z_m"),
            "support_planes": list(st_raw.get("support_planes") or ()),
            "camera_ids": list(st_raw.get("camera_ids") or ()),
            "ambiguous_entity_ids": list(st_raw.get("ambiguous_entity_ids") or ()),
            "relation_edges": list(st_raw.get("relation_edges") or ()),
        },
        pinned_cur or default_cur,
    )


def _handle_changes(scene: Any, p: Mapping[str, Any], default_cur: SceneCursor) -> Any:
    rt = scene.runtime
    bef = parse_optional_cursor(p.get("before_cursor"), default_scene_id=scene.scene_id)
    aft_in = parse_optional_cursor(p.get("after_cursor"), default_scene_id=scene.scene_id)
    exp_cur = parse_optional_cursor(p.get("expected_cursor"), default_scene_id=scene.scene_id)
    roi_raw = p.get("roi")
    roi_spec = RoiChangeQuery.from_payload(roi_raw) if isinstance(roi_raw, Mapping) else None
    if bef is None:
        raise InvalidRequestError("changes requires a non-None before_cursor")

    head_snap = rt.snapshot()
    if exp_cur is not None and exp_cur != head_snap.cursor:
        raise RevisionConflict(
            f"Expected cursor {exp_cur.to_dict()} does not match head {head_snap.cursor.to_dict()}",
            cursor=head_snap.cursor,
        )
    if aft_in is not None and exp_cur is not None and aft_in != exp_cur:
        raise InvalidRequestError(
            "after_cursor and expected_cursor cannot refer to different revisions",
            cursor=head_snap.cursor,
        )
    # Pin ONE after_cursor so entity delta and local ROI change always compare the exact same revision pair
    aft = aft_in if aft_in is not None else head_snap.cursor

    out: dict[str, Any] = {
        "status": "ok",
        "before_cursor": bef.to_dict(),
        "after_cursor": aft.to_dict(),
        "entity_deltas": {},
        "changed_entity_ids": [],
        "unobserved_entity_ids": [],
        "moved_entity_ids": [],
        "appeared_entity_ids": [],
        "disappeared_entity_ids": [],
        "relation_edges_added": [],
        "relation_edges_removed": [],
        "warnings": [],
        "ephemeral_cursor_used": False,
        "reason": "ok",
        "roi_change": None,
        "metrics": {},
    }
    cur_hint: SceneCursor = aft

    diff = json_sanitize(
        rt.compute_scene_delta(
            bef,
            aft,
            entity_ids=p.get("entity_ids"),
            translation_threshold_m=float(p.get("translation_threshold_m", 0.012)),
            rotation_threshold_deg=float(p.get("rotation_threshold_deg", 8.0)),
            lift_threshold_m=float(p.get("lift_threshold_m", 0.015)),
        )
    )
    deltas = dict(diff.get("entity_deltas") or {})
    moved: list[str] = []
    appeared: list[str] = []
    disappeared: list[str] = []
    for d_eid, d_val in deltas.items():
        dc = str((d_val or {}).get("delta_class", ""))
        if dc in (
            "translated",
            "rotated",
            "translated_and_rotated",
            "lifted",
            "placed_in",
            "placed_on",
            "removed_from",
            "moved",
            "shifted",
        ):
            moved.append(str(d_eid))
        elif dc == "appeared":
            appeared.append(str(d_eid))
        elif dc in ("disappeared", "disappeared_observed_free"):
            disappeared.append(str(d_eid))
    out.update(
        {
            "cursor": diff.get("after_cursor") or aft.to_dict(),
            "before_cursor": diff.get("before_cursor") or bef.to_dict(),
            "after_cursor": diff.get("after_cursor") or aft.to_dict(),
            "entity_deltas": deltas,
            "changed_entity_ids": list(diff.get("changed_entity_ids") or ()),
            "unobserved_entity_ids": list(diff.get("unobserved_entity_ids") or ()),
            "moved_entity_ids": sorted(moved),
            "appeared_entity_ids": sorted(appeared),
            "disappeared_entity_ids": sorted(disappeared),
            "relation_edges_added": list(diff.get("support_edges_added") or ())
            + list(diff.get("containment_edges_added") or ()),
            "relation_edges_removed": list(diff.get("support_edges_removed") or ())
            + list(diff.get("containment_edges_removed") or ()),
            "warnings": list(diff.get("warnings") or ()),
            "ephemeral_cursor_used": bool(diff.get("ephemeral_cursor_used", False)),
            "reason": str(diff.get("reason", "ok")),
            "metrics": {"latency_ms": diff.get("latency_ms", 0.0)},
        }
    )
    if isinstance(diff.get("after_cursor"), Mapping):
        cur_hint = SceneCursor.from_any(diff["after_cursor"], default_scene_id=scene.scene_id)

    if roi_spec is not None:
        roi_res = normalize_envelope(
            rt.assess_local_roi_change(
                roi_spec.center_xyz_m,
                roi_spec.radius_m,
                before_cursor=bef,
                after_cursor=aft,
                camera_ids=roi_spec.camera_ids,
                depth_change_threshold_m=roi_spec.depth_change_threshold_m,
                appearance_change_threshold=roi_spec.appearance_change_threshold,
                normal_change_threshold_deg=roi_spec.normal_change_threshold_deg,
                min_visible_pixels=roi_spec.min_visible_pixels,
                occluder_margin_m=roi_spec.occluder_margin_m,
            ),
            cur_hint or default_cur,
        )
        out["roi_change"] = roi_res
        if not out["entity_deltas"] and roi_res.get("status") in ("changed", "unchanged", "unknown", "unavailable"):
            out["status"] = roi_res["status"]

    return normalize_envelope(out, cur_hint or default_cur)


def _profile_tool_capsule(gripper: Any) -> Capsule3D:
    span = gripper.open_jaw_span_m or gripper.max_jaw_width_m or 0.06
    return Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, -gripper.wrist_to_tcp_m), max(0.020, 0.5 * span))


def _handle_check_clearance(
    scene: Any, p: Mapping[str, Any], default_cur: SceneCursor, *, proposal_record: Mapping[str, Any] | None = None,
) -> Any:
    rt = scene.runtime
    ev = scene.evaluator
    pinned_snap, pinned_cur, exp_cur = pin_read_snapshot(scene, p)
    rid = str(p.get("robot_id", "default"))
    eid = str(p.get("effector_id", "default"))
    rctx = resolve_robot_context(
        scene,
        pinned_cur,
        robot_id=rid,
        effector_id=eid,
        snap=pinned_snap,
    )
    q_obj = parse_clearance_query(p) if "query_kind" in p else SweptPathQuery.from_payload(p)

    if isinstance(q_obj, SweptPathQuery):
        raw_cap = q_obj.tool_capsule
        if raw_cap is None and q_obj.contact_candidate is not None:
            record = proposal_record or rt.store.lookup_contact_candidate(pinned_cur, q_obj.contact_candidate.candidate_id)
            if (record and q_obj.contact_candidate.cursor == pinned_cur
                    and record.get("robot_id") == rid and record.get("effector_id") == eid
                    and record.get("tool_capsules_local")):
                raw_cap = record["tool_capsules_local"]
        if raw_cap is not None:
            if isinstance(raw_cap, (list, tuple)) and raw_cap and isinstance(raw_cap[0], (Mapping, Capsule3D)):
                cap: Any = [coerce_capsule(c) for c in raw_cap]
            else:
                cap = coerce_capsule(raw_cap)
        elif rctx.effector_spec is not None:
            if rctx.effector_spec.tool_capsules_local:
                cap = [coerce_capsule(c) for c in rctx.effector_spec.tool_capsules_local]
            else:
                cap = _profile_tool_capsule(rctx.effector_spec)
        else:
            raise InvalidRequestError(
                "SweptPathQuery requires tool_capsule or a registered RobotSpec "
                "(via open_scene(robot=...) or writer.upsert_robot(...))"
            )
        coerced_held: Any = q_obj.held_obb if isinstance(q_obj.held_obb, str) else coerce_obb(q_obj.held_obb)
        # Derive operational confirmation EXCLUSIVELY from owner state at the queried cursor & effector;
        # caller-supplied held_entity_ids are unconfirmed hypothetical exclusions, never confirmed holds.
        owner_held_ids = (rctx.held_entity_id,) if rctx.held_entity_id else ()
        caller_hypo_held = tuple(e for e in q_obj.held_entity_ids if e not in owner_held_ids)
        merged_caller_excl = tuple(dict.fromkeys([*q_obj.exclude_entity_ids, *caller_hypo_held]))
        res = rt.check_swept_clearance(
            q_obj.waypoints,
            cap,
            held_obb=coerced_held,
            expected_cursor=exp_cur,
            cursor=pinned_cur,
            step_m=q_obj.step_m,
            safety_margin_m=q_obj.safety_margin_m,
            exclude_entity_ids=merged_caller_excl,
            held_entity_ids=owner_held_ids,
            held_exclusion_radius_m=q_obj.held_exclusion_radius_m,
            exclude_initial_held_volume=q_obj.exclude_initial_held_volume,
            exclude_initial_tool_volume=q_obj.exclude_initial_tool_volume,
            held_obb_frame=q_obj.held_obb_frame,
            auto_exclude_held_lifecycle=True,
            unknown_policy=q_obj.unknown_policy,
            min_observed_free_ratio=q_obj.min_observed_free_ratio,
            ray_free_margin_m=q_obj.ray_free_margin_m,
            exclude_support_plane_m=q_obj.exclude_support_plane_m,
            support_plane_z_m=q_obj.support_plane_z_m,
            robot_link_capsules_world=None,
            robot_id=rid,
            effector_id=eid,
            exclude_goal_radius_m=q_obj.exclude_goal_radius_m,
            exclude_target_xyz_m=q_obj.exclude_target_xyz_m,
            max_robot_camera_skew_ns=q_obj.max_robot_camera_skew_ns,
            proposed_payload_entity_id=q_obj.proposed_payload_entity_id,
            contact_candidate=q_obj.contact_candidate,
            _proposal_record=proposal_record,
        )
        envelope = normalize_envelope(res, pinned_cur or default_cur)
        if q_obj.contact_candidate is not None:
            envelope["contact_certification"] = CONTACT_CERTIFICATION_VERSION
        return envelope

    if isinstance(q_obj, CorridorQuery):
        owner_held_ids = (rctx.held_entity_id,) if rctx.held_entity_id else ()
        caller_hypo_held = tuple(e for e in q_obj.held_entity_ids if e not in owner_held_ids)
        merged_caller_excl = tuple(dict.fromkeys([*q_obj.exclude_entity_ids, *caller_hypo_held]))
        c_plan = resolve_clearance_ownership(
            pinned_snap,
            queried_robot_id=rid,
            queried_effector_id=eid,
            max_skew_ns=q_obj.max_robot_camera_skew_ns,
            check_sibling_arms=False,
            query_mode="corridor",
        )
        res = ev.assess_approach_clearance(
            q_obj.start_xyz_m,
            q_obj.target_xyz_m,
            cursor=pinned_cur,
            decision_ns=q_obj.decision_ns,
            decision_clock_id=q_obj.decision_clock_id,
            maximum_age_ns=q_obj.maximum_age_ns,
            corridor_radius_m=q_obj.corridor_radius_m,
            step_m=q_obj.step_m,
            safety_margin_m=q_obj.safety_margin_m,
            held_entity_ids=owner_held_ids,
            exclude_entity_ids=merged_caller_excl,
            held_obb=coerce_obb(q_obj.held_obb),
            held_exclusion_radius_m=q_obj.held_exclusion_radius_m,
            auto_exclude_held_lifecycle=q_obj.auto_exclude_held_lifecycle,
            robot_link_capsules_world=c_plan.depth_self_mask_capsules,
            unsynced_robots=c_plan.unsynced_robots,
            robot_sync_status=c_plan.robot_sync_status,
            robot_id=rid,
            effector_id=eid,
        )
        return normalize_envelope(res, pinned_cur or default_cur)

    if isinstance(q_obj, ToolTipQuery):
        tool_ctr = q_obj.tool_center_xyz_m
        if tool_ctr is None and rctx.effector_state is not None:
            tool_ctr = rctx.effector_state.position_xyz_m
        if tool_ctr is None:
            raise InvalidRequestError(
                "ToolTipQuery requires tool_center_xyz_m or a registered RobotState effector pose"
            )
        jaw_span = q_obj.jaw_span_m
        if jaw_span is None and rctx.effector_state is not None and rctx.effector_state.jaw_width_m is not None:
            jaw_span = rctx.effector_state.jaw_width_m
        if jaw_span is None and rctx.effector_spec is not None:
            jaw_span = rctx.effector_spec.open_jaw_span_m or rctx.effector_spec.max_jaw_width_m
        jaw_axis = q_obj.jaw_axis_world
        if jaw_axis is None and rctx.effector_state is not None:
            jaw_axis = rctx.effector_state.jaw_axis_world
        res = rt.verify_tool_tip_clearance(
            tool_ctr,
            cursor=pinned_cur,
            expected_cursor=exp_cur,
            camera_ids=q_obj.camera_ids,
            patch_radius_px=q_obj.patch_radius_px,
            surface_tol_m=q_obj.surface_tol_m,
            free_gap_threshold_m=q_obj.free_gap_threshold_m,
            occluder_tol_m=q_obj.occluder_tol_m,
            min_valid_fraction=q_obj.min_valid_fraction,
            prefer_camera_roles=q_obj.prefer_camera_roles,
            foreground_occupancy_mode=q_obj.foreground_occupancy_mode,
            jaw_span_m=jaw_span,
            jaw_axis_world=jaw_axis,
            min_foreground_pixels=q_obj.min_foreground_pixels,
        )
        return normalize_envelope(res, pinned_cur or default_cur)

    assert isinstance(q_obj, WholeArmTrajectoryQuery)
    if q_obj.contact_candidate is not None:
        # Whole-arm candidate binding is not certified. Refuse rather than drop the
        # binding and answer with the conservative link-capsule sweep.
        cur_out = pinned_cur or default_cur
        return {
            "cursor": cur_out.to_dict(),
            "status": "unknown",
            "reason": "contact_candidate_requires_swept_path",
            "unknown_cause": "invalid_contact_candidate_binding",
            "candidate_id": q_obj.contact_candidate.candidate_id,
            "excluded_contact_region": None,
        }
    coerced_held = q_obj.held_obb if isinstance(q_obj.held_obb, str) else coerce_obb(q_obj.held_obb)
    owner_held_ids = (rctx.held_entity_id,) if rctx.held_entity_id else ()
    caller_hypo_held = tuple(e for e in q_obj.held_entity_ids if e not in owner_held_ids)
    merged_caller_excl = tuple(dict.fromkeys([*q_obj.exclude_entity_ids, *caller_hypo_held]))
    res = rt.check_whole_arm_clearance(
        q_obj.link_capsule_frames,
        expected_cursor=exp_cur,
        cursor=pinned_cur,
        held_obb=coerced_held,
        effector_poses_world=q_obj.effector_poses_world,
        held_entity_ids=owner_held_ids,
        held_exclusion_radius_m=q_obj.held_exclusion_radius_m,
        exclude_initial_held_volume=q_obj.exclude_initial_held_volume,
        held_obb_frame=q_obj.held_obb_frame,
        auto_exclude_held_lifecycle=q_obj.auto_exclude_held_lifecycle,
        max_link_rotation_rad=q_obj.max_link_rotation_rad,
        step_m=q_obj.step_m,
        safety_margin_m=q_obj.safety_margin_m,
        exclude_entity_ids=merged_caller_excl,
        unknown_policy=q_obj.unknown_policy,
        min_observed_free_ratio=q_obj.min_observed_free_ratio,
        ray_free_margin_m=q_obj.ray_free_margin_m,
        exclude_support_plane_m=q_obj.exclude_support_plane_m,
        support_plane_z_m=q_obj.support_plane_z_m,
        robot_link_capsules_world=None,
        robot_id=rid,
        effector_id=eid,
        exclude_goal_radius_m=q_obj.exclude_goal_radius_m,
        exclude_target_xyz_m=q_obj.exclude_target_xyz_m,
        max_robot_camera_skew_ns=q_obj.max_robot_camera_skew_ns,
        depth_self_mask_capsules=q_obj.depth_self_mask_capsules,
        obstacle_capsules_world=q_obj.obstacle_capsules_world,
        check_sibling_arms=q_obj.check_sibling_arms,
    )
    return normalize_envelope(res, pinned_cur or default_cur)


def _require_retained_rgbd_if_at_cursor(scene: Any, p: Mapping[str, Any], pinned_snap: Any) -> None:
    """Fail closed with RevisionConflict when an explicit historical ``at_cursor`` had RGB-D views that were evicted."""
    if p.get("at_cursor", p.get("cursor")) is None:
        return
    rt = scene.runtime
    target_snap = pinned_snap
    if getattr(pinned_snap, "cursor_kind", "full_observation") == "ephemeral_substep":
        full_cur = getattr(pinned_snap, "last_full_observation_cursor", None)
        if full_cur is not None and full_cur != pinned_snap.cursor:
            target_snap = rt.snapshot_at(full_cur)
    if not getattr(target_snap, "semantic_views", None):
        return
    rec = rt.get_retained_record_for_snapshot(target_snap)
    if rec is None or not rec.get("views"):
        raise RevisionConflict(
            f"Retained RGB-D views for historical cursor {pinned_snap.cursor.to_dict()} have been evicted",
            cursor=rt.snapshot().cursor,
        )


def _handle_propose_contacts(
    scene: Any,
    p: Mapping[str, Any],
    default_cur: SceneCursor,
    *,
    mask_hints: Sequence[Any] = (),
) -> Any:
    rt = scene.runtime
    ev = scene.evaluator
    aff = scene.affordance
    pinned_snap, pinned_cur, _ = pin_read_snapshot(scene, p)
    _require_retained_rgbd_if_at_cursor(scene, p, pinned_snap)
    cmode = str(p.get("contact_mode", "auto") or "auto").strip().lower()
    if cmode not in CONTACT_MODES:
        raise InvalidRequestError(f"Unsupported contact_mode {cmode!r}; expected one of {sorted(CONTACT_MODES)}")
    rctx = resolve_robot_context(
        scene,
        pinned_cur,
        robot_id=str(p.get("robot_id", "default")),
        effector_id=str(p.get("effector_id", "default")),
        snap=pinned_snap,
    )
    base_g = rctx.effector_spec.to_gripper_spec() if rctx.effector_spec is not None else GripperSpec()
    def_g = GripperSpec()
    raw_go = p.get("gripper_override")
    go_set_pad = False
    go_set_wrist = False
    if isinstance(raw_go, Mapping):
        go_obj = GripperSpec.from_payload(raw_go)
        go_set_pad = ("finger_pad_length_m" in raw_go and go_obj.finger_pad_length_m != def_g.finger_pad_length_m)
        go_set_wrist = ("wrist_to_tcp_m" in raw_go and go_obj.wrist_to_tcp_m != def_g.wrist_to_tcp_m)
        gripper = GripperSpec(
            max_jaw_width_m=go_obj.max_jaw_width_m if go_obj.max_jaw_width_m is not None else base_g.max_jaw_width_m,
            open_jaw_span_m=go_obj.open_jaw_span_m if go_obj.open_jaw_span_m is not None else base_g.open_jaw_span_m,
            finger_thickness_m=(
                go_obj.finger_thickness_m
                if ("finger_thickness_m" in raw_go and go_obj.finger_thickness_m != def_g.finger_thickness_m)
                else base_g.finger_thickness_m
            ),
            finger_pad_length_m=go_obj.finger_pad_length_m if go_set_pad else base_g.finger_pad_length_m,
            min_grasp_depth_m=(
                go_obj.min_grasp_depth_m
                if ("min_grasp_depth_m" in raw_go and go_obj.min_grasp_depth_m != def_g.min_grasp_depth_m)
                else base_g.min_grasp_depth_m
            ),
            wrist_to_tcp_m=go_obj.wrist_to_tcp_m if go_set_wrist else base_g.wrist_to_tcp_m,
            tool_capsules_local=go_obj.tool_capsules_local or base_g.tool_capsules_local,
        )
    else:
        gripper = base_g

    base_r = (
        rctx.effector_spec.to_reach_spec(base_xy_m=rctx.base_xy_m)
        if rctx.effector_spec is not None
        else ReachCapabilitySpec(base_xy_m=rctx.base_xy_m)
    )
    def_r = ReachCapabilitySpec()
    raw_ro = p.get("reach_override")
    ro_set_pad = False
    ro_set_wrist = False
    if isinstance(raw_ro, Mapping):
        ro_obj = ReachCapabilitySpec.from_payload(raw_ro)
        ro_set_pad = ("finger_pad_length_m" in raw_ro and ro_obj.finger_pad_length_m != def_r.finger_pad_length_m)
        ro_set_wrist = ("wrist_to_tcp_m" in raw_ro and ro_obj.wrist_to_tcp_m != def_r.wrist_to_tcp_m)
        reach = ReachCapabilitySpec(
            base_xy_m=ro_obj.base_xy_m if ro_obj.base_xy_m is not None else base_r.base_xy_m,
            r_vertical_max_m=ro_obj.r_vertical_max_m if ro_obj.r_vertical_max_m is not None else base_r.r_vertical_max_m,
            preferred_reach_range_m=(
                ro_obj.preferred_reach_range_m if ro_obj.preferred_reach_range_m is not None else base_r.preferred_reach_range_m
            ),
            max_approach_tilt_rad=(
                ro_obj.max_approach_tilt_rad
                if ("max_approach_tilt_rad" in raw_ro and ro_obj.max_approach_tilt_rad != def_r.max_approach_tilt_rad)
                else base_r.max_approach_tilt_rad
            ),
            open_jaw_span_m=ro_obj.open_jaw_span_m if ro_obj.open_jaw_span_m is not None else base_r.open_jaw_span_m,
            finger_pad_length_m=ro_obj.finger_pad_length_m if ro_set_pad else base_r.finger_pad_length_m,
            wrist_to_tcp_m=ro_obj.wrist_to_tcp_m if ro_set_wrist else base_r.wrist_to_tcp_m,
        )
    else:
        reach = base_r

    open_jaw_span = gripper.open_jaw_span_m if gripper.open_jaw_span_m is not None else reach.open_jaw_span_m
    finger_pad_len = gripper.finger_pad_length_m if (go_set_pad or not ro_set_pad) else reach.finger_pad_length_m
    wrist_to_tcp = gripper.wrist_to_tcp_m if (go_set_wrist or not ro_set_wrist) else reach.wrist_to_tcp_m

    keep_upright = bool(p.get("keep_upright", False))
    max_tilt_rad = float(p["max_tilt_rad"]) if p.get("max_tilt_rad") is not None else None
    max_candidates = max(1, int(p.get("max_candidates", 8)))

    cf_cur = rt.resolve_full_observation_cursor(pinned_cur) if rt.is_ephemeral_cursor(pinned_cur) else pinned_cur
    cf, cf_ver = rt.resolve_clearance_field_for_cursor(cf_cur)

    eff_entity_masks: dict[str, np.ndarray] = {}
    raw_emb = p.get("entity_mask_by_camera")
    if isinstance(raw_emb, Mapping):
        for cid_e, m_e in raw_emb.items():
            if m_e is not None:
                eff_entity_masks[str(cid_e)] = np.asarray(m_e, dtype=bool)
    raw_mhints = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
    rec_m = ev._resolve_record(pinned_cur)
    views_m = rec_m.views if rec_m is not None else {}
    if raw_mhints:
        for mh in raw_mhints:
            mh_cid = str(mh.get("camera_id") if isinstance(mh, Mapping) else getattr(mh, "camera_id", "")).strip()
            mh_mask = mh.get("mask_bool_hw") if isinstance(mh, Mapping) else getattr(mh, "mask_bool_hw", None)
            mh_bbox = mh.get("bbox_xyxy") if isinstance(mh, Mapping) else getattr(mh, "bbox_xyxy", None)
            if not mh_cid and len(views_m) == 1:
                mh_cid = next(iter(views_m.keys()))
            if mh_cid and mh_mask is not None:
                eff_entity_masks[mh_cid] = np.asarray(mh_mask, dtype=bool)
            elif mh_cid and mh_bbox is not None and len(mh_bbox) == 4 and mh_cid in views_m:
                h_d, w_d = views_m[mh_cid].depth_m.shape
                x0_b = max(0, min(w_d - 1, int(round(float(mh_bbox[0])))))
                y0_b = max(0, min(h_d - 1, int(round(float(mh_bbox[1])))))
                x1_b = max(x0_b + 1, min(w_d, int(round(float(mh_bbox[2])))))
                y1_b = max(y0_b + 1, min(h_d, int(round(float(mh_bbox[3])))))
                m_b = np.zeros((h_d, w_d), dtype=bool)
                m_b[y0_b:y1_b, x0_b:x1_b] = True
                eff_entity_masks[mh_cid] = m_b

    entity_id = str(p["entity_id"])
    entity_obb = coerce_obb(p.get("entity_obb"))
    raw_prior_label = p.get("prior_label_or_spec_id")
    raw_prior_spec = p.get("prior_spec")
    eff_tool_capsules = tuple(coerce_capsule(c) for c in (gripper.tool_capsules_local or ()))
    req_rid_c = str(p.get("robot_id") or "default").strip() or "default"
    req_eid_c = str(p.get("effector_id") or "default").strip()
    eff_surface_owner = (req_rid_c, req_eid_c) if req_eid_c else None
    from evidencescene.affordance.types import PartContactSamples
    pad_cal = rctx.effector_spec.jaw_pad_calibration if rctx.effector_spec else None
    part_samples = PartContactSamples(pad_cal) if pad_cal is not None else None
    res = aff.query_entity_affordances(
        entity_id,
        contact_mode=cmode,
        max_tilt_rad=max_tilt_rad,
        keep_upright=keep_upright,
        prior_label_or_spec_id=str(raw_prior_label) if raw_prior_label is not None else None,
        prior_spec=dict(raw_prior_spec) if isinstance(raw_prior_spec, Mapping) else None,
        avoid_parts=tuple(p.get("avoid_parts", ())),
        part_regions_3d=p.get("part_regions_3d"),
        external_part_scores=p.get("external_part_scores"),
        cursor=pinned_cur,
        seed_world_xyz_m=p.get("seed_world_xyz_m"),
        max_jaw_width_m=gripper.max_jaw_width_m,
        finger_thickness_m=gripper.finger_thickness_m,
        min_grasp_depth_m=gripper.min_grasp_depth_m,
        min_support_clearance_m=0.008,
        approach_height_m=0.10,
        check_neighbor_clearance=True,
        clearance_field=cf,
        clearance_field_version=cf_ver,
        robot_link_capsules_world=rctx.link_capsules_world,
        entity_mask_by_camera=eff_entity_masks or None,
        entity_obb=entity_obb,
        support_plane_z_m=p.get("support_plane_z_m"),
        publish_anchors=False,
        base_xy_m=reach.base_xy_m,
        r_vertical_max_m=reach.r_vertical_max_m,
        preferred_reach_range_m=reach.preferred_reach_range_m,
        max_approach_tilt_rad=reach.max_approach_tilt_rad,
        open_jaw_span_m=open_jaw_span,
        finger_pad_length_m=finger_pad_len,
        wrist_to_tcp_m=wrist_to_tcp,
        push_target_xy_m=p.get("push_target_xy_m"),
        tool_capsules_local=eff_tool_capsules or None,
        surface_owner=eff_surface_owner,
        part_contact_samples=part_samples,
    )
    certificate_tool = gripper.tool_capsules_local
    if not certificate_tool and (rctx.effector_spec is not None or isinstance(raw_go, Mapping)):
        certificate_tool = (_profile_tool_capsule(gripper).to_dict(),)

    def check_terminal(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
        if not certificate_tool:
            return None
        payload = {
            "waypoints": [record["pregrasp_pose_4x4"], record["grasp_pose_4x4"]],
            "contact_candidate": {key: record[key] for key in ("candidate_id", "entity_id", "cursor")},
            "held_obb": None, "at_cursor": record["cursor"],
            "robot_id": req_rid_c, "effector_id": req_eid_c,
        }
        payload["tool_capsule"] = certificate_tool
        return _handle_check_clearance(scene, payload, pinned_cur, proposal_record=record)

    res = register_certified_contact_candidates(
        rt.store,
        res,
        check_terminal=check_terminal,
        views=tuple(views_m.values()),
        max_jaw_width_m=gripper.max_jaw_width_m,
        tool_capsules=certificate_tool,
        robot_id=req_rid_c, effector_id=req_eid_c,
        max_candidates=max_candidates,
        jaw_pad_calibration=pad_cal,
        part_surface_masks=part_samples.parent_surface_masks if part_samples else {},
        entity_id=entity_id,
        finger_thickness_m=float(gripper.finger_thickness_m),
        finger_pad_length_m=float(finger_pad_len),
        pad_width_m=0.014,
        open_jaw_span_m=float(open_jaw_span) if open_jaw_span is not None else None,
        support_plane_z_m=p.get("support_plane_z_m"),
        clearance_field=cf,
        clearance_field_version=cf_ver,
    )
    res = suppress_reobservation_when_attachment_verified(res, pinned_snap, entity_id, req_rid_c, req_eid_c)
    env = normalize_envelope(res, pinned_cur or default_cur)
    if isinstance(env, dict):
        env["contact_certification"] = CONTACT_CERTIFICATION_VERSION
        # Disclose assumed geometry. With no registered effector and no override, both the
        # gripper and the reach envelope fall back to invented defaults, yet the verdict
        # still reads `ready` with a "certified" reason. A positive claim from geometry the
        # engine never measured is the same fail-open family as the swept-clearance and
        # confidence defects: the caller must be able to see the assumption.
        assumed: dict[str, Any] = {}
        if rctx.effector_spec is None and not isinstance(raw_go, Mapping):
            assumed["gripper_geometry"] = "assumed_default_no_registered_effector"
        if rctx.effector_spec is None and not isinstance(raw_ro, Mapping):
            assumed["reach_geometry"] = "assumed_default_no_registered_effector"
        if assumed:
            metrics = env.get("metrics")
            metrics = dict(metrics) if isinstance(metrics, Mapping) else {}
            metrics["assumed_geometry"] = assumed
            env["metrics"] = metrics
            env["missing_evidence"] = list(env.get("missing_evidence") or ()) + [
                "registered_effector_spec_for_measured_gripper_and_reach_geometry"
            ]
        if "proposals" in env:
            env["candidates"] = list(env.pop("proposals"))[:max_candidates]
        elif isinstance(env.get("candidates"), list):
            env["candidates"] = env["candidates"][:max_candidates]
        if "bimanual_proposals" in env:
            env["bimanual_candidates"] = list(env.pop("bimanual_proposals"))[:max_candidates]
        elif isinstance(env.get("bimanual_candidates"), list):
            env["bimanual_candidates"] = env["bimanual_candidates"][:max_candidates]
        if "best_proposal" in env:
            env["best_candidate"] = env.pop("best_proposal")
        if env.get("best_candidate") is None and env.get("candidates"):
            env["best_candidate"] = env["candidates"][0]
        if bool(p.get("include_grasp_geometry", False)):
            gg_raw = ev.assess_grasp_geometry(
                entity_id,
                cursor=pinned_cur,
                seed_world_xyz_m=p.get("seed_world_xyz_m"),
                max_jaw_width_m=float(gripper.max_jaw_width_m if gripper.max_jaw_width_m is not None else 0.085),
                finger_thickness_m=float(gripper.finger_thickness_m),
                min_support_clearance_m=0.008,
                approach_height_m=0.10,
                entity_mask_by_camera=eff_entity_masks or None,
                entity_obb=entity_obb,
                support_plane_z_m=p.get("support_plane_z_m"),
                base_xy_m=reach.base_xy_m,
                r_vertical_max_m=reach.r_vertical_max_m,
                preferred_reach_range_m=reach.preferred_reach_range_m,
                max_approach_tilt_rad=reach.max_approach_tilt_rad,
                open_jaw_span_m=open_jaw_span,
                finger_pad_length_m=finger_pad_len,
                wrist_to_tcp_m=wrist_to_tcp,
                robot_link_capsules_world=rctx.link_capsules_world,
            )
            env["grasp_geometry"] = normalize_envelope(gg_raw, pinned_cur or default_cur)
    return env


def _handle_propose_drop_slots(scene: Any, p: Mapping[str, Any], default_cur: SceneCursor) -> Any:
    rt = scene.runtime
    ev = scene.evaluator
    aff = scene.affordance
    pinned_snap, pinned_cur, _ = pin_read_snapshot(scene, p)
    _require_retained_rgbd_if_at_cursor(scene, p, pinned_snap)
    rctx = resolve_robot_context(
        scene,
        pinned_cur,
        robot_id=str(p.get("robot_id", "default")),
        effector_id=str(p.get("effector_id", "default")),
        snap=pinned_snap,
    )
    cf, cf_ver = rt.resolve_clearance_field_for_cursor(pinned_cur)
    raw_spec = dict(p.get("spec") or {}) if isinstance(p.get("spec"), Mapping) else dict(p)
    region_id = str(p.get("region_id") or raw_spec.get("region_id") or "").strip()
    if not region_id:
        raise InvalidRequestError("propose_drop_slots requires a non-empty region_id")
    raw_spec["region_id"] = region_id
    spec = DropSlotQueryParams.from_payload(raw_spec)

    eff_item_eid = spec.item_entity_id
    eff_item_fp = spec.item_footprint_xy_m
    raw_item = p.get("item")
    if isinstance(raw_item, str) and raw_item.strip():
        eff_item_eid = raw_item.strip()
        eff_item_fp = None
    elif isinstance(raw_item, (list, tuple)) and len(raw_item) == 2:
        eff_item_fp = (float(raw_item[0]), float(raw_item[1]))
        eff_item_eid = None
    if eff_item_eid is None and eff_item_fp is None and rctx.held_entity_id is not None:
        eff_item_eid = rctx.held_entity_id

    eff_reach_bounds = (
        spec.reachable_xy_bounds_m if spec.reachable_xy_bounds_m is not None else rctx.reachable_xy_bounds_m
    )
    eff_reach_circles = (
        list(spec.reachable_circles_xy_m) if spec.reachable_circles_xy_m is not None else rctx.reachable_circles_xy_m
    )

    target_region_id = region_id
    sub_region_override: Any = None
    free_space_payload: dict[str, Any] | None = None
    if spec.direction is not None:
        sub_region_override = aff.resolve_directional_subregion(
            region_id,
            spec.direction,
            observer_camera_id=spec.observer_camera_id,
            cursor=pinned_cur,
            register=False,
        )
        if sub_region_override is not None:
            target_region_id = sub_region_override.region_id
            fs_sub = ev.find_free_space_in_region(
                sub_region_override.region_id,
                cursor=pinned_cur,
                min_clearance_m=spec.min_clearance_m,
                require_post_baseline=spec.require_post_baseline,
                packing_slots=spec.max_slots,
                region_override=sub_region_override,
            )
        else:
            fs_sub = aff.find_free_space_in_subregion(
                region_id,
                spec.direction,
                observer_camera_id=spec.observer_camera_id,
                cursor=pinned_cur,
                min_clearance_m=spec.min_clearance_m,
                require_post_baseline=spec.require_post_baseline,
                register=False,
            )
        free_space_payload = normalize_envelope(fs_sub, pinned_cur or default_cur)
    elif spec.include_free_space:
        fs_reg = ev.find_free_space_in_region(
            region_id,
            cursor=pinned_cur,
            min_clearance_m=spec.min_clearance_m,
            require_post_baseline=spec.require_post_baseline,
            packing_slots=spec.max_slots,
        )
        free_space_payload = normalize_envelope(fs_reg, pinned_cur or default_cur)

    res = ev.propose_drop_slots(
        target_region_id,
        item_footprint_xy_m=eff_item_fp,
        item_entity_id=eff_item_eid,
        item_yaw_rad=spec.item_yaw_rad,
        max_slots=spec.max_slots,
        min_wall_margin_m=spec.min_wall_margin_m,
        min_clearance_m=spec.min_clearance_m,
        allow_stable_stacking=spec.allow_stable_stacking,
        max_stack_height_m=spec.max_stack_height_m,
        packing_mode=spec.packing_mode,
        allow_tight_fallback=spec.allow_tight_fallback,
        cursor=pinned_cur,
        clearance_field=cf,
        clearance_field_version=cf_ver,
        robot_link_capsules_world=rctx.link_capsules_world,
        reachable_xy_bounds_m=eff_reach_bounds,
        reachable_circles_xy_m=eff_reach_circles,
        region_override=sub_region_override,
    )
    env = normalize_envelope(res, pinned_cur or default_cur)
    if isinstance(env, dict) and free_space_payload is not None:
        env["free_space"] = free_space_payload
    return env


def _handle_verify(
    scene: Any,
    p: Mapping[str, Any],
    default_cur: SceneCursor,
    *,
    mask_hints: Sequence[Any] = (),
) -> Any:
    rt = scene.runtime
    ev = scene.evaluator
    chk = parse_verification_check(p)
    kind = str(p.get("kind", "")).strip().lower()
    pinned_snap, pinned_cur, exp_cur = pin_read_snapshot(scene, p)
    _require_retained_rgbd_if_at_cursor(scene, p, pinned_snap)
    raw_res: Any = None
    robot_id = str(p.get("robot_id", "default"))
    effector_id = str(p.get("effector_id", "default"))

    if isinstance(chk, ContactCheck):
        raw_res = rt.verify_contact(
            coerce_contact(chk.contact),
            surface_tol_m=chk.surface_tol_m,
            free_margin_m=chk.free_margin_m,
            expected_cursor=exp_cur,
            cursor=pinned_cur,
        )
    elif isinstance(chk, RelocationCheck):
        rctx = resolve_robot_context(scene, pinned_cur, robot_id=robot_id, effector_id=effector_id, snap=pinned_snap)
        raw_res = ev.verify_relocation(
            chk.entity_id,
            region_id=chk.region_id,
            target_xyz_m=chk.target_xyz_m,
            before_cursor=parse_optional_cursor(chk.before_cursor, default_scene_id=scene.scene_id),
            cursor=pinned_cur,
            min_added_volume_cm3=chk.min_added_volume_cm3,
            allow_cross_id_association=chk.allow_cross_id_association,
            robot_link_capsules_world=rctx.link_capsules_world,
        )
    elif isinstance(chk, StabilityCheck):
        rctx = resolve_robot_context(scene, pinned_cur, robot_id=robot_id, effector_id=effector_id, snap=pinned_snap)
        raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
        raw_res = ev.verify_receptacle_stability(
            region_id=chk.region_id,
            entity_id=chk.entity_id,
            robot_link_capsules_world=rctx.link_capsules_world,
            mask_bool_hw=p.get("mask_bool_hw"),
            camera_id=chk.camera_id,
            mask_hints=raw_masks,
            displacement_threshold_m=chk.displacement_threshold_m,
            min_visible_envelope_fraction=chk.min_visible_envelope_fraction,
            min_extent_consistency_ratio=chk.min_extent_consistency_ratio,
            cursor=pinned_cur,
        )
    elif isinstance(chk, ContainmentCheck):
        raw_res = ev.assess_region_containment(
            chk.entity_id,
            region_id=chk.region_id,
            cursor=pinned_cur,
            compare_against_cursor=parse_optional_cursor(chk.compare_against_cursor, default_scene_id=scene.scene_id),
            decision_ns=chk.decision_ns,
            decision_clock_id=chk.decision_clock_id,
            maximum_age_ns=chk.maximum_age_ns,
            require_post_baseline=chk.require_post_baseline,
            supersedes_revision=chk.supersedes_revision,
        )
    elif isinstance(chk, GraspRetentionCheck):
        rctx = resolve_robot_context(scene, pinned_cur, robot_id=robot_id, effector_id=effector_id, snap=pinned_snap)
        ref_pose = chk.reference_pose_xyz_m
        if ref_pose is None and rctx.effector_state is not None:
            ref_pose = rctx.effector_state.position_xyz_m
        raw_res = ev.assess_grasp_retention(
            chk.entity_id,
            require_observed_comotion=chk.require_observed_comotion,
            robot_id=robot_id,
            effector_id=effector_id,
            reference_id=str(chk.reference_id or effector_id),
            reference_pose_xyz_m=ref_pose,
            region_id=chk.region_id,
            cursor=pinned_cur,
            compare_against_cursor=parse_optional_cursor(chk.compare_against_cursor, default_scene_id=scene.scene_id),
            decision_ns=chk.decision_ns,
            decision_clock_id=chk.decision_clock_id,
            maximum_age_ns=chk.maximum_age_ns,
        )
    elif isinstance(chk, SeparationCheck):
        rctx = resolve_robot_context(scene, pinned_cur, robot_id=robot_id, effector_id=effector_id, snap=pinned_snap)
        ref_pose = chk.reference_pose_xyz_m
        if ref_pose is None and rctx.effector_state is not None:
            ref_pose = rctx.effector_state.position_xyz_m
        raw_res = ev.assess_entity_separation(
            chk.entity_id,
            reference_id=str(chk.reference_id or effector_id),
            reference_pose_xyz_m=ref_pose,
            region_id=chk.region_id,
            cursor=pinned_cur,
            compare_against_cursor=parse_optional_cursor(chk.compare_against_cursor, default_scene_id=scene.scene_id),
            decision_ns=chk.decision_ns,
            decision_clock_id=chk.decision_clock_id,
            maximum_age_ns=chk.maximum_age_ns,
            supersedes_revision=chk.supersedes_revision,
        )
    elif isinstance(chk, LiftEvacuationCheck):
        bef_cur = parse_optional_cursor(chk.before_cursor, default_scene_id=scene.scene_id)
        if bef_cur is None:
            raise InvalidRequestError("LiftEvacuationCheck requires a non-None before_cursor")
        aft_cur = parse_optional_cursor(chk.after_cursor, default_scene_id=scene.scene_id) or pinned_cur
        tool_after = chk.tool_center_after_xyz_m
        if tool_after is None and chk.wrist_camera_id is not None:
            rctx = resolve_robot_context(
                scene,
                aft_cur,
                robot_id=robot_id,
                effector_id=effector_id,
                snap=pinned_snap if aft_cur == pinned_cur else None,
            )
            if rctx.effector_state is not None:
                tool_after = rctx.effector_state.position_xyz_m
        raw_res = rt.verify_lift_evacuation(
            chk.reference_point_xyz_m,
            before_cursor=bef_cur,
            after_cursor=aft_cur,
            camera_ids=chk.camera_ids,
            fixed_camera_roles=chk.fixed_camera_roles,
            wrist_camera_id=chk.wrist_camera_id,
            tool_center_after_xyz_m=tool_after,
            patch_radius_px=chk.patch_radius_px,
            evacuation_threshold_m=chk.evacuation_threshold_m,
            stay_tolerance_m=chk.stay_tolerance_m,
            occlusion_threshold_m=chk.occlusion_threshold_m,
            min_valid_fraction=chk.min_valid_fraction,
        )
    elif isinstance(chk, SurfaceContinuityCheck):
        raw_res = ev.assess_surface_continuity(
            chk.entity_id,
            cursor=pinned_cur,
            decision_ns=chk.decision_ns,
            decision_clock_id=chk.decision_clock_id,
            maximum_age_ns=chk.maximum_age_ns,
        )

    norm = normalize_envelope(raw_res, pinned_cur or default_cur, default_status="unknown")
    st = str(norm.get("status", "unknown")) if isinstance(norm, Mapping) else "unknown"
    passed_map = {
        "relocation": st in ("verified", "yes"),
        "receptacle_stability": st == "stable",
        "containment": st == "yes",
        "grasp_retention": st == "yes",
        "separation": st == "yes",
        "lift_evacuation": st == "observed_free",
        "surface_continuity": st == "stationary",
    }
    if kind == "contact":
        # Contact is verified against the caller's stated expectation: corroborated
        # contact and corroborated free motion are opposite physical outcomes. Every
        # `unobserved_*` verdict fails closed under either expectation.
        expect_contact = bool(getattr(chk, "expect_contact", True))
        confirmed = "expected_surface_contact" if expect_contact else "consistent_free_motion"
        passed = st == confirmed
    else:
        passed = bool(passed_map.get(kind, False))
    # Only a genuinely calibrated confidence emitted by an evaluator may populate
    # `confidence`. `passed` is a boolean outcome and carries no evidential magnitude,
    # so deriving 1.0/0.0 from it would fabricate a maximum-confidence claim.
    raw_conf = norm.get("confidence") if isinstance(norm, Mapping) else None
    if raw_conf is None and isinstance(norm, Mapping):
        raw_conf = (norm.get("metrics") or {}).get("confidence")
    conf = float(raw_conf) if raw_conf is not None else None
    details = (
        {
            k: v
            for k, v in norm.items()
            if k not in ("cursor", "status", "reason", "reobservation_hint", "metrics", "protocol_version")
        }
        if isinstance(norm, Mapping)
        else {}
    )
    if kind == "contact":
        details["expect_contact"] = expect_contact
    return normalize_envelope(
        {
            "cursor": norm.get("cursor") if isinstance(norm, Mapping) else (pinned_cur or default_cur).to_dict(),
            "status": st,
            "kind": kind,
            "passed": passed,
            "confidence": conf,
            "reason": str(norm.get("reason", "")) if isinstance(norm, Mapping) else "",
            "details": details,
            "reobservation_hint": norm.get("reobservation_hint") if isinstance(norm, Mapping) else None,
            "metrics": dict(norm.get("metrics") or {}) if isinstance(norm, Mapping) else {},
        },
        pinned_cur or default_cur,
    )


def _handle_measure_precision(scene: Any, p: Mapping[str, Any], default_cur: SceneCursor) -> Any:
    rt = scene.runtime
    _, pinned_cur, exp_cur = pin_read_snapshot(scene, p)
    pq = parse_precision_query(p)

    if isinstance(pq, ForegroundQuery):
        res = rt.extract_bimodal_foreground(
            pq.roi_center_xyz_m,
            pq.radius_m,
            expected_cursor=exp_cur,
            cursor=pinned_cur,
            camera_ids=pq.camera_ids,
            min_separation_m=pq.min_separation_m,
            min_foreground_pixels=pq.min_foreground_pixels,
            occluder_margin_m=pq.occluder_margin_m,
        )
        norm = normalize_envelope(res, pinned_cur or default_cur)
        return normalize_envelope(
            {
                "cursor": norm.get("cursor"),
                "status": norm.get("status", "ok"),
                "kind": "foreground",
                "foreground": norm,
                "feature": None,
                "alignment": None,
                "reason": norm.get("reason", "ok"),
                "metrics": dict(norm.get("metrics") or {}),
            },
            pinned_cur or default_cur,
        )

    if isinstance(pq, PrecisionFeatureQuery):
        res = rt.measure_precision_feature(
            pq.roi_center_xyz_m,
            pq.radius_m,
            expected_kind=pq.expected_kind,
            expected_cursor=exp_cur,
            cursor=pinned_cur,
            camera_ids=pq.camera_ids,
            min_separation_m=pq.min_separation_m,
        )
        if res is None:
            return normalize_envelope(
                {
                    "cursor": (pinned_cur or default_cur).to_dict(),
                    "status": "unavailable",
                    "kind": "feature",
                    "foreground": None,
                    "feature": None,
                    "alignment": None,
                    "reason": "no_precision_feature_detected",
                    "metrics": {},
                },
                pinned_cur or default_cur,
            )
        norm = normalize_envelope(res, pinned_cur or default_cur)
        return normalize_envelope(
            {
                "cursor": norm.get("cursor"),
                "status": norm.get("status", "ok"),
                "kind": "feature",
                "foreground": None,
                "feature": norm,
                "alignment": None,
                "reason": norm.get("reason", "ok"),
                "metrics": dict(norm.get("metrics") or {}),
            },
            pinned_cur or default_cur,
        )

    assert isinstance(pq, MatingAlignmentQuery)
    male = coerce_precision_feature(pq.male_pose_or_feature)
    female_raw = pq.female_feature_or_roi
    if isinstance(female_raw, (list, tuple)) and len(female_raw) == 2:
        female: Any = (female_raw[0], float(female_raw[1]))
    elif (
        isinstance(female_raw, Mapping)
        and "kind" not in female_raw
        and "radius_m" in female_raw
        and ("roi_center_xyz_m" in female_raw or "center_xyz_m" in female_raw)
    ):
        ctr_raw = female_raw.get("roi_center_xyz_m", female_raw.get("center_xyz_m"))
        female = (ctr_raw, float(female_raw["radius_m"]))
    else:
        female = coerce_precision_feature(female_raw)
    contact = coerce_contact(pq.contact_receipt) if pq.contact_receipt is not None else None
    res = rt.assess_mating_alignment(
        male,
        female,
        expected_cursor=exp_cur,
        cursor=pinned_cur,
        max_radial_error_m=pq.max_radial_error_m,
        max_tilt_deg=pq.max_tilt_deg,
        target_insertion_depth_m=pq.target_insertion_depth_m,
        depth_tolerance_m=pq.depth_tolerance_m,
        contact_receipt=contact,
        female_expected_kind=pq.female_expected_kind,
        occluder_margin_m=pq.occluder_margin_m,
        stationary_anchor_shift_tol_m=pq.stationary_anchor_shift_tol_m,
    )
    norm = normalize_envelope(res, pinned_cur or default_cur)
    return normalize_envelope(
        {
            "cursor": norm.get("cursor"),
            "status": norm.get("status", "unknown"),
            "kind": "alignment",
            "foreground": None,
            "feature": None,
            "alignment": norm,
            "reason": norm.get("reason", "ok"),
            "metrics": dict(norm.get("metrics") or {}),
        },
        pinned_cur or default_cur,
    )


def execute_query_action(
    scene: Any,
    query_name: str,
    p: Mapping[str, Any],
    *,
    frames: Sequence[Any] | None = None,
    mask_hints: Sequence[Any] = (),
) -> Any:
    """Execute one closed Plane-2 read-only query against ``scene`` and return a normalized envelope."""
    rt = scene.runtime
    aff = scene.affordance
    default_cur = rt.snapshot().cursor

    if query_name == "pinned_cursors":
        return normalize_envelope({"pinned_cursors": rt.pinned_cursors()}, default_cur)

    if query_name == "snapshot":
        at_cur, exp_cur = resolve_read_cursors(scene, p)
        return normalize_envelope(rt.snapshot_dict(cursor=at_cur, expected_cursor=exp_cur), at_cur or default_cur)

    if query_name == "entities":
        return _handle_entities(scene, p, default_cur)

    if query_name == "query_pixels":
        at_cur, exp_cur = resolve_read_cursors(scene, p)
        if p.get("mode") == "rgb_ray_plane":
            if p.get("queries"):
                raise InvalidRequestError("RGB ray-plane mode accepts mask hints instead of pixel items")
            projection = rt.refine_entity_xy_from_overhead_rgb(
                frames or (), mask_hints=[coerce_mask_hint(h) for h in mask_hints],
                plane_z_m=p.get("plane_z_m"), entity_id=p.get("entity_id"), region_id=p.get("region_id"),
                dedup_radius_m=float(p.get("dedup_radius_m", .045)), evaluator=scene.evaluator,
                cursor=at_cur, expected_cursor=exp_cur,
            )
            return normalize_envelope({"cursor": projection["cursor"], "status": projection["decision"],
                                       "reason": projection["reason"], "ray_plane": projection}, default_cur)
        if p.get("mode", "depth") != "depth" or frames or mask_hints:
            raise InvalidRequestError("Unsupported query_pixels mode or frame bundle")
        res = rt.query_pixels(p.get("queries") or (), at_cursor=at_cur, expected_cursor=exp_cur)
        return normalize_envelope(res, at_cur or default_cur)

    if query_name == "observe_roi":
        at_cur, exp_cur = resolve_read_cursors(scene, p)
        res = rt.observe_roi(
            str(p["camera_id"]),
            bbox_px=p.get("bbox_px"),
            zoom=float(p.get("zoom", 1.0)),
            include_rgb_crop=bool(p.get("include_rgb_crop", False)),
            reference_rgb_patch=p.get("reference_rgb_patch"),
            reference_lab=p.get("reference_lab"),
            read_symbols=bool(p.get("read_symbols", False)),
            max_keypoints=int(p.get("max_keypoints", 12)),
            at_cursor=at_cur,
            expected_cursor=exp_cur,
        )
        return normalize_envelope(res, at_cur or default_cur)

    if query_name == "align_vo_frame":
        at_cur, exp_cur = resolve_read_cursors(scene, p)
        raw_frames = frames if frames is not None else p.get("frames")
        if raw_frames:
            fr = coerce_frame(raw_frames[0])
        elif p.get("frame") is not None:
            fr = coerce_frame(p["frame"])
        else:
            raise InvalidRequestError("align_vo_frame requires a calibrated RGB-D frame")
        res = rt.align_vo_frame(
            fr,
            dynamic_entities=p.get("dynamic_entities"),
            expected_cursor=exp_cur,
            cursor=at_cur,
        )
        return normalize_envelope(res, at_cur or rt.snapshot().cursor)

    if query_name == "changes":
        return _handle_changes(scene, p, default_cur)

    if query_name == "check_clearance":
        return _handle_check_clearance(scene, p, default_cur)

    if query_name == "propose_contacts":
        return _handle_propose_contacts(scene, p, default_cur, mask_hints=mask_hints)

    if query_name == "propose_drop_slots":
        return _handle_propose_drop_slots(scene, p, default_cur)

    if query_name == "query_articulation":
        pinned_snap, pinned_cur, _ = pin_read_snapshot(scene, p)
        _require_retained_rgbd_if_at_cursor(scene, p, pinned_snap)
        rctx = resolve_robot_context(
            scene,
            pinned_cur,
            robot_id=str(p.get("robot_id", "default")),
            snap=pinned_snap,
        )
        bef_cur = parse_optional_cursor(p.get("before_cursor"), default_scene_id=scene.scene_id)
        res = aff.query_articulation(
            str(p["fixture_id"]),
            kind=str(p.get("kind", "auto")),
            hinge_xyz_m=p.get("hinge_xyz_m"),
            axis_xyz=p.get("axis_xyz"),
            before_cursor=bef_cur,
            cursor=pinned_cur,
            closed_threshold_rad=float(p.get("closed_threshold_rad", 0.14)),
            open_threshold_rad=float(p.get("open_threshold_rad", 0.45)),
            max_opening_angle_rad=float(p.get("max_opening_angle_rad", 2.4)),
            closed_threshold_m=float(p.get("closed_threshold_m", 0.025)),
            open_threshold_m=float(p.get("open_threshold_m", 0.080)),
            max_travel_m=float(p.get("max_travel_m", 0.45)),
            camera_ids=p.get("camera_ids"),
            publish_anchors=False,
            robot_link_capsules_world=rctx.link_capsules_world,
        )
        return normalize_envelope(res, pinned_cur or default_cur)

    if query_name == "verify":
        return _handle_verify(scene, p, default_cur, mask_hints=mask_hints)

    if query_name == "measure_precision":
        return _handle_measure_precision(scene, p, default_cur)

    if query_name in ("evaluate", "find"):
        return _handle_claim_query(scene, query_name, p, default_cur)

    raise InvalidRequestError(f"Unknown query: {query_name!r}")
