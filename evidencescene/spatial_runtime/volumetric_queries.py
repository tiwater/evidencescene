"""Volumetric entity states, pre/post scene deltas, swept clearance, and precision mating queries."""

from __future__ import annotations

from dataclasses import asdict, replace as _dc_replace
import math
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.spatial_runtime.robot_ownership import (
    apply_ownership_fail_closed,
    resolve_clearance_ownership,
)
from evidencescene.spatial_state import RevisionConflict, SceneCursor
from evidencescene.volumetric import (
    BimodalForegroundProfile,
    CalibratedViewAdapter,
    Capsule3D,
    MatingAlignmentVerdict,
    OrientedBox3D,
    PrecisionFeature3D,
    SceneStateDiff,
    SweptCollisionVerdict,
    VolumetricClearanceField,
    assess_mating_alignment as _assess_mating_alignment_impl,
    compute_scene_delta as _compute_scene_delta_impl,
    extract_bimodal_foreground as _extract_bimodal_foreground_impl,
    mask_points_in_world_capsules,
    measure_precision_feature as _measure_precision_feature_impl,
    normalize_world_capsules,
)


def _effector_jaw_pad(snap: Any, robot_id: str | None, effector_id: str | None) -> Any | None:
    """Return the queried effector's jaw-pad calibration, when the robot spec carries one."""
    specs = getattr(snap, "robot_specs", None) or {}
    spec = specs.get(str(robot_id or "default")) if isinstance(specs, Mapping) else None
    if spec is None:
        return None
    effectors = spec.get("effectors") if isinstance(spec, Mapping) else getattr(spec, "effectors", None)
    if not isinstance(effectors, Mapping) or not effectors:
        return None
    eid = str(effector_id) if effector_id else None
    if eid is None and len(effectors) == 1:
        eid = next(iter(effectors))
    effector = effectors.get(eid) if eid is not None else None
    if effector is None:
        return None
    if isinstance(effector, Mapping):
        return effector.get("jaw_pad_calibration")
    return getattr(effector, "jaw_pad_calibration", None)


class VolumetricQueriesMixin:
    """Mixin for volumetric Pillar 1/2/3 queries over retained multi-view observations."""

    @staticmethod
    def _to_volumetric_views(views_map: Mapping[str, Any] | None) -> list[CalibratedViewAdapter] | None:
        if not views_map:
            return None
        from evidencescene.spatial_relations import quat_wxyz_to_rotation_matrix

        out: list[CalibratedViewAdapter] = []
        for cid, v in views_map.items():
            T_wc = np.eye(4, dtype=np.float64)
            rot = quat_wxyz_to_rotation_matrix(v.camera_quaternion_wxyz)
            if str(getattr(v, "camera_convention", "opencv")).lower() == "opengl":
                rot = rot @ np.diag([1.0, -1.0, -1.0])
            T_wc[:3, :3] = rot
            T_wc[:3, 3] = np.asarray(v.camera_position_m, dtype=np.float64).reshape(3)
            out.append(
                CalibratedViewAdapter(
                    camera_id=str(cid),
                    rgb_u8=np.asarray(v.rgb, dtype=np.uint8),
                    depth_m=np.asarray(v.depth_m),
                    intrinsics_3x3=np.asarray(v.intrinsics_matrix, dtype=np.float64).reshape(3, 3),
                    world_from_camera_4x4=T_wc,
                    min_depth_m=float(v.min_depth_m),
                    max_depth_m=float(v.max_depth_m),
                    valid_mask=v.valid_mask,
                    exclude_mask=v.exclude_mask,
                    robot_surface_masks=v.robot_surface_masks,
                    camera_role=str(getattr(v, "camera_role", "fixed_world")),
                    far_plane_is_free_space=bool(getattr(v, "far_plane_is_free_space", False)),
                    observation_id=str(getattr(v, "observation_id", "") or ""),
                    sensor_clock_id=str(getattr(v, "sensor_clock_id", "") or ""),
                    observation_ns=getattr(v, "observation_ns", None),
                    pose_source=str(getattr(v, "pose_source", "calibrated_known") or "calibrated_known"),
                )
            )
        return out


    def get_entity_states(
        self,
        *,
        entity_id: str | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        include_projected_bboxes: bool = True,
    ) -> dict[str, Any]:
        """Read committed 3D volumetric entity states and relation edges from ``SceneStore``."""
        def _ser_state(st_obj: Any) -> Any:
            d = st_obj.to_dict() if hasattr(st_obj, "to_dict") else (dict(st_obj) if isinstance(st_obj, Mapping) else st_obj)
            if isinstance(d, dict) and not include_projected_bboxes:
                d = {k: v for k, v in d.items() if k != "projected_bboxes_by_cam"}
            return d

        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Requested cursor belongs to a different or reset epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            else:
                snap = head
            sup_z_raw = getattr(snap, "support_plane_z_m", None)
            sup_planes_out: tuple[dict[str, Any], ...] = ()
            sp_map = getattr(self, "_support_planes_by_cursor", None)
            if sp_map:
                ep_s = int(snap.cursor.epoch)
                rev_s = int(snap.cursor.revision)
                direct_sp = sp_map.get((ep_s, rev_s))
                if direct_sp is None:
                    prior_revs = [r for (e, r) in sp_map.keys() if e == ep_s and r <= rev_s]
                    if prior_revs:
                        direct_sp = sp_map.get((ep_s, max(prior_revs)))
                if direct_sp is not None:
                    if sup_z_raw is None:
                        sup_z_raw = direct_sp[0]
                    sup_planes_out = tuple(dict(pl) for pl in direct_sp[1])
            if sup_z_raw is None:
                sup_z_raw = self._last_support_plane_z_m
            if not sup_planes_out and snap.cursor == head.cursor:
                sup_planes_out = tuple(dict(pl) for pl in getattr(self, "_last_support_planes", ()))
            sup_z_out = round(float(sup_z_raw), 6) if sup_z_raw is not None else None
            if snap.cursor == head.cursor and self._last_camera_views:
                cam_ids = sorted(str(c) for c in self._last_camera_views.keys())
            else:
                hist_v = self._lookup_rgbd_views_locked(snap.cursor)
                if hist_v:
                    cam_ids = sorted(str(c) for c in hist_v.keys())
                else:
                    cam_ids = sorted(
                        {
                            str(cid)
                            for st_c in snap.entity_states_3d.values()
                            for cid in (getattr(st_c, "observing_camera_ids", None) or ())
                        }
                    )
            if entity_id is not None:
                st = snap.entity_states_3d.get(str(entity_id))
                return {
                    "cursor": self._cursor_dict(snap.cursor),
                    "support_plane_z_m": sup_z_out,
                    "support_planes": [dict(pl) for pl in sup_planes_out],
                    "camera_ids": cam_ids,
                    "entity_state": _ser_state(st),
                }
            ser_entities = {
                eid: _ser_state(st)
                for eid, st in snap.entity_states_3d.items()
            }
            ambiguous_ids = sorted(
                eid
                for eid, d_st in ser_entities.items()
                if isinstance(d_st, Mapping)
                and (
                    bool(d_st.get("label_ambiguity", False))
                    or bool((d_st.get("metrics") or {}).get("label_ambiguity", False))
                )
            )
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "support_plane_z_m": sup_z_out,
                "support_planes": [dict(pl) for pl in sup_planes_out],
                "camera_ids": cam_ids,
                "ambiguous_entity_ids": ambiguous_ids,
                "entity_states_3d": ser_entities,
                "relation_edges": [
                    e.to_dict() if hasattr(e, "to_dict") else e
                    for e in snap.relation_edges
                ],
            }


    def compute_scene_delta(
        self,
        before_cursor: SceneCursor | Mapping[str, Any],
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        entity_ids: Sequence[str] | None = None,
        translation_threshold_m: float = 0.012,
        rotation_threshold_deg: float = 8.0,
        lift_threshold_m: float = 0.015,
    ) -> SceneStateDiff:
        """Compare two ingest results or scene cursors and return their volumetric changes.

        Enforces calibrated depth-ray occlusion honesty: entities occluded, masked, or
        out-of-FOV at ``after_cursor`` report ``delta_class="occluded_unknown"`` and are
        never misclassified as disappeared.
        """
        b_ephem_hint = isinstance(before_cursor, Mapping) and (
            str(before_cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
            or before_cursor.get("pinnable") is False
        )
        a_ephem_hint = isinstance(after_cursor, Mapping) and (
            str(after_cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
            or after_cursor.get("pinnable") is False
        )
        if isinstance(before_cursor, Mapping):
            before_cursor = before_cursor.get("cursor", before_cursor)
        if isinstance(after_cursor, Mapping):
            after_cursor = after_cursor.get("cursor", after_cursor)
        with self._lock:
            head = self._store.snapshot()
            b_cur = self._parse_cursor(before_cursor)
            a_cur = self._parse_cursor(after_cursor) if after_cursor is not None else head.cursor
            if b_cur.scene_id != head.cursor.scene_id or b_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("before_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            if a_cur.scene_id != head.cursor.scene_id or a_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("after_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            b_ephem = b_ephem_hint or ((int(b_cur.epoch), int(b_cur.revision)) in self._ephemeral_cursor_keys)
            a_ephem = a_ephem_hint or ((int(a_cur.epoch), int(a_cur.revision)) in self._ephemeral_cursor_keys)
            b_snap = self._store.snapshot_at(b_cur)
            a_snap = self._store.snapshot_at(a_cur)
            if b_snap is None or a_snap is None:
                raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            needs_ray_check = any(eid not in a_snap.entity_states_3d for eid in b_snap.entity_states_3d.keys())
            after_views_copy = None
            if needs_ray_check:
                after_views_raw = self._lookup_rgbd_views_locked(a_cur)
                after_views_copy = dict(after_views_raw) if after_views_raw else None

        vol_after_views = self._to_volumetric_views(after_views_copy) if after_views_copy else None
        diff = _compute_scene_delta_impl(
            b_snap.entity_states_3d,
            a_snap.entity_states_3d,
            before_cursor=b_cur,
            after_cursor=a_cur,
            before_edges=b_snap.relation_edges,
            after_edges=a_snap.relation_edges,
            after_views=vol_after_views,
            entity_ids=entity_ids,
            translation_threshold_m=translation_threshold_m,
            rotation_threshold_deg=rotation_threshold_deg,
            lift_threshold_m=lift_threshold_m,
        )
        if b_ephem or a_ephem:
            from dataclasses import replace as _dc_replace

            ephem_warns: list[str] = []
            if b_ephem:
                ephem_warns.append("before_cursor_is_ephemeral_substep")
            if a_ephem:
                ephem_warns.append("after_cursor_is_ephemeral_substep")
            diff = _dc_replace(
                diff,
                warnings=tuple(ephem_warns),
                ephemeral_cursor_used=True,
                reason="ephemeral_substep_cursor_warning",
            )
        return diff


    def get_views_metadata(
        self,
        *,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Public read-only view/supporting-observation metadata for ``cursor`` (eliminates private record lookups)."""
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Requested cursor belongs to a different or reset epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            else:
                snap = head
            rec = self._get_retained_record_for_snapshot_locked(snap)
            if snap.semantic_views and rec is None:
                raise RevisionConflict("Retained RGB-D views for requested cursor have been evicted", cursor=head.cursor)
            views = rec.get("views", {}) if rec is not None else {}
            supporting = rec.get("supporting", {}) if rec is not None else {}
            ref_poses = rec.get("reference_poses_xyz_m", {}) if rec is not None else {}
            cam_info = {}
            for cid, v in views.items():
                cam_info[str(cid)] = {
                    "camera_id": str(cid),
                    "observation_id": str(getattr(v, "observation_id", "")),
                    "calibration_id": str(getattr(v, "calibration_id", "")),
                    "camera_convention": str(getattr(v, "camera_convention", "opencv")),
                    "image_height": int(getattr(v, "image_height", 0)),
                    "image_width": int(getattr(v, "image_width", 0)),
                    "sensor_clock_id": str(getattr(v, "sensor_clock_id", "")),
                    "observation_ns": getattr(v, "observation_ns", None),
                }
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "camera_ids": sorted(cam_info.keys()),
                "cameras": cam_info,
                "supporting": {
                    str(cid): (asdict(sup) if hasattr(sup, "__dataclass_fields__") else sup)
                    for cid, sup in supporting.items()
                },
                "reference_poses_xyz_m": {str(k): [float(x) for x in v] for k, v in ref_poses.items()},
                "station_xyyaw": list(snap.station_xyyaw) if snap.station_xyyaw is not None else None,
                "support_plane_z_m": float(self._last_support_plane_z_m),
            }


    def _contact_candidate_context(
        self,
        binding: Any | None,
        *,
        query_cursor: SceneCursor,
        snap: Any,
        robot_id: str | None,
        effector_id: str | None,
        proposal_record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Resolve a certified candidate record, or a fail-closed binding error, at ``query_cursor``."""
        if binding is None:
            return None
        if isinstance(binding, Mapping):
            cid = str(binding.get("candidate_id") or "").strip()
            raw_cur = binding.get("cursor")
            bind_eid = binding.get("entity_id")
        else:
            cid = str(getattr(binding, "candidate_id", "") or "").strip()
            raw_cur = getattr(binding, "cursor", None)
            bind_eid = getattr(binding, "entity_id", None)
        bind_eid_s = str(bind_eid).strip() if bind_eid else ""
        ctx: dict[str, Any] = {
            "requested_candidate_id": cid,
            "binding_error": None,
            "binding_unknown_cause": None,
            "candidate_record": None,
            "jaw_pad_calibration": _effector_jaw_pad(snap, robot_id, effector_id),
            "target_entity_id": bind_eid_s,
        }
        if not cid or raw_cur is None:
            ctx["binding_error"] = "contact_candidate_binding_incomplete"
            ctx["binding_unknown_cause"] = "invalid_contact_candidate_binding"
            return ctx
        try:
            bcur = (
                raw_cur
                if isinstance(raw_cur, SceneCursor)
                else SceneCursor.from_any(raw_cur, default_scene_id=query_cursor.scene_id)
            )
        except (TypeError, ValueError, KeyError):
            ctx["binding_error"] = "contact_candidate_cursor_invalid"
            ctx["binding_unknown_cause"] = "invalid_contact_candidate_binding"
            return ctx
        if (
            bcur.scene_id != query_cursor.scene_id
            or int(bcur.epoch) != int(query_cursor.epoch)
            or int(bcur.revision) != int(query_cursor.revision)
        ):
            ctx["binding_error"] = "contact_candidate_cursor_mismatch"
            ctx["binding_unknown_cause"] = "stale_contact_candidate_cursor"
            return ctx
        rec = proposal_record if proposal_record is not None else self._store.lookup_contact_candidate(query_cursor, cid)
        if rec is None:
            ctx["binding_error"] = "contact_candidate_not_found_at_cursor"
            ctx["binding_unknown_cause"] = "invalid_contact_candidate_binding"
            return ctx
        if any(rec.get(key, value) != value for key, value in (
            ("robot_id", robot_id or "default"), ("effector_id", effector_id or "default"),
        )):
            ctx["binding_error"] = "contact_candidate_effector_mismatch"
            ctx["binding_unknown_cause"] = "invalid_contact_candidate_binding"
            return ctx
        rec_eid = str(rec.get("entity_id") or "")
        ctx["target_entity_id"] = rec_eid
        if bind_eid_s and bind_eid_s != rec_eid:
            from evidencescene.volumetric.terminal_contact_clearance import entities_explicitly_linked

            if not entities_explicitly_linked(bind_eid_s, rec_eid, getattr(snap, "entity_states_3d", None)):
                ctx["binding_error"] = "contact_candidate_entity_id_mismatch"
                ctx["binding_unknown_cause"] = "invalid_contact_candidate_binding"
                return ctx
        ctx["jaw_pad_calibration"] = rec.get("jaw_pad_calibration", ctx["jaw_pad_calibration"])
        ctx["candidate_record"] = rec
        return ctx


    def check_swept_clearance(
        self,
        waypoints: Sequence[np.ndarray | Sequence[float]],
        tool_capsule: Capsule3D | Sequence[Capsule3D],
        held_obb: OrientedBox3D | str | None = None,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        robot_id: str | None = None,
        effector_id: str | None = None,
        step_m: float = 0.010,
        safety_margin_m: float = 0.008,
        exclude_entity_ids: Sequence[str] = (),
        held_entity_ids: Sequence[str] = (),
        held_exclusion_radius_m: float | None = None,
        exclude_initial_held_volume: bool = True,
        exclude_initial_tool_volume: bool = False,
        held_obb_frame: str = "tool",
        auto_exclude_held_lifecycle: bool = True,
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
        proposed_payload_entity_id: str | None = None,
        contact_candidate: Any | None = None,
        _proposal_record: Mapping[str, Any] | None = None,
    ) -> SweptCollisionVerdict:
        """Read-only tri-state 3D swept collision & clearance check over fused multi-frame geometry.

        Frame contract:
        - ``tool_capsule`` is always in the **tool-local frame**.
        - ``held_obb`` is interpreted in the **tool-local frame** by default
          (``held_obb_frame="tool"``). Pass ``held_obb_frame="world"`` when supplying a
          world-frame ``ObjectState3D.obb`` so it is rigidly converted to tool-local coordinates
          relative to ``waypoints[0]``.

        Excludes self-voxels belonging to ``held_entity_ids`` (and any entity currently in
        ``state=="held_by_effector"`` when ``auto_exclude_held_lifecycle=True``) plus the
        initial-pose ``held_obb`` at ``waypoints[0]`` so carried objects never self-block at step 0,
        while strictly sweeping ``held_obb`` against ALL external scene obstacles. Setting
        ``exclude_initial_tool_volume=True`` (opt-in, default ``False``) additionally excludes
        static voxels strictly inside ``tool_capsule`` at ``waypoints[0]`` (e.g. unmasked wrist
        camera views of the gripper) without hiding downstream obstacles or unobserved blind pockets.

        Under ``unknown_policy="conservative"`` (default), any unobserved/occluded blind pocket
        along the swept trajectory caps ``safe_travel_distance_m`` and returns ``decision="unknown"``
        with a read-only ``reobservation_hint`` — never silently reporting ``"clear"``.
        """
        def _parse_cur(raw: SceneCursor | Mapping[str, Any]) -> SceneCursor:
            return raw if isinstance(raw, SceneCursor) else SceneCursor(str(raw["scene_id"]), int(raw["epoch"]), int(raw["revision"]))

        target_field_version: int | None = None
        lazy_views: list[CalibratedViewAdapter] | None = None
        ephemeral_views: list[CalibratedViewAdapter] | None = None
        ephemeral_free_history: Mapping[str, tuple[CalibratedViewAdapter, ...]] | None = None
        ephemeral_hist_inv: Mapping[str, str] | None = None
        ephemeral_entity_keys: Mapping[str, np.ndarray] | None = None
        cf_voxel_size_m = float(self._clearance_field.voxel_size_m)
        contact_ctx: dict[str, Any] | None = None
        with self._lock:
            head = self._store.snapshot()
            if expected_cursor is not None:
                self._require_cursor(head, expected_cursor)
                snap = head
            elif cursor is not None:
                q_cur = _parse_cur(cursor)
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
                # Snapshot committed without a clearance field (historical or head after clearance_field=False):
                # NEVER silently fall back to a newer/different revision's clearance field!
                hist_views = self._lookup_rgbd_views_locked(snap.cursor)
                if not hist_views:
                    raise RevisionConflict(
                        "Requested historical cursor has no retained clearance field or RGB-D views",
                        cursor=head.cursor,
                    )
                ephemeral_views = self._to_volumetric_views(hist_views)
                if not ephemeral_views:
                    raise RevisionConflict(
                        "Requested historical cursor has no usable RGB-D depth views for swept clearance",
                        cursor=head.cursor,
                    )
            entity_states = snap.entity_states_3d
            ownership_plan = resolve_clearance_ownership(
                snap,
                queried_robot_id=robot_id,
                queried_effector_id=effector_id,
                max_skew_ns=int(max_robot_camera_skew_ns),
                check_sibling_arms=False,
                explicit_depth_mask_capsules=robot_link_capsules_world,
                query_mode="swept_path",
            )
            auto_held_ids = (
                self._collect_auto_held_ids_locked(
                    snap, robot_id=ownership_plan.queried_robot_id, effector_id=ownership_plan.queried_effector_id,
                )
                if auto_exclude_held_lifecycle
                else []
            )
            # Operational confirmation derives EXCLUSIVELY from owner state at the queried cursor & effector;
            # caller-supplied held_entity_ids not held by this effector are hypothetical caller exclusions.
            eff_held_ids: list[str] = list(dict.fromkeys(auto_held_ids))
            caller_hypo_held = tuple(str(e) for e in held_entity_ids if str(e) not in eff_held_ids)
            eff_exclude_ids = tuple(dict.fromkeys([*(str(e) for e in exclude_entity_ids), *caller_hypo_held]))
            waypoints_pos_only = bool(waypoints) and all(np.asarray(wp).shape == (3,) for wp in waypoints)
            resolved_held_obb, resolved_held_obb_frame, auto_held_obb_entity, _, held_resolve_meta = self._resolve_held_obb_locked(
                snap,
                held_obb,
                eff_held_ids=eff_held_ids,
                held_obb_frame=held_obb_frame,
                waypoints_pos_only=waypoints_pos_only,
                allow_entity_id_string=False,
                first_effector_pose_se3=(waypoints[0] if waypoints else None),
            )
            eff_support_z = (
                float(support_plane_z_m)
                if support_plane_z_m is not None
                else float(self._last_support_plane_z_m)
            )
            if eff_held_ids and isinstance(held_obb, str) and resolved_held_obb is None:
                ownership_plan = _dc_replace(ownership_plan, missing_payload_geometry=True)
            eff_robot_capsules = ownership_plan.depth_self_mask_capsules
            if (
                not eff_robot_capsules
                and not snap.robot_states
                and robot_link_capsules_world is None
                and snap.cursor == head.cursor
                and self._last_robot_link_capsules_world
            ):
                eff_robot_capsules = self._last_robot_link_capsules_world
            if target_field_version is not None and ephemeral_views is None:
                snap_cf_caps = self._clearance_field.snapshot_robot_capsules(target_field_version)
                if snap_cf_caps and not set(snap_cf_caps).issubset(set(eff_robot_capsules)):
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
            probe_eff_ctx: dict[str, Any] | None = None
            if proposed_payload_entity_id:
                rid_p = str(robot_id or "default")
                rspecs = getattr(snap, "robot_specs", None) or {}
                rstates = getattr(snap, "robot_states", None) or {}
                rspec_p = rspecs.get(rid_p)
                rstate_p = rstates.get(rid_p)
                reffs_p = (
                    rspec_p.get("effectors")
                    if isinstance(rspec_p, Mapping)
                    else getattr(rspec_p, "effectors", None)
                ) if rspec_p is not None else None
                seffs_p = rstate_p.get("effectors") if isinstance(rstate_p, Mapping) else None
                eid_p = str(effector_id) if effector_id else None
                if eid_p is None and isinstance(seffs_p, Mapping) and len(seffs_p) == 1:
                    eid_p = next(iter(seffs_p.keys()))
                elif eid_p is None and isinstance(reffs_p, Mapping) and len(reffs_p) == 1:
                    eid_p = next(iter(reffs_p.keys()))
                if eid_p is not None:
                    espec_p = reffs_p.get(eid_p) if isinstance(reffs_p, Mapping) else None
                    estate_p = seffs_p.get(eid_p) if isinstance(seffs_p, Mapping) else None
                    if espec_p is not None or estate_p is not None:
                        pre_cands_p: list[dict[str, Any]] = []
                        if (
                            proposed_payload_entity_id is not None
                            and isinstance(estate_p, Mapping)
                            and estate_p.get("jaw_width_m") is not None
                            and estate_p.get("pose_clock_id")
                            and estate_p.get("pose_timestamp_ns") is not None
                        ):
                            cur_jaw_p = float(estate_p["jaw_width_m"])
                            cur_clk_p = str(estate_p["pose_clock_id"])
                            cur_ns_p = int(estate_p["pose_timestamp_ns"])
                            prop_id_s = str(proposed_payload_entity_id)
                            for p_rev in range(int(cur.revision) - 1, max(-1, int(cur.revision) - 13), -1):
                                p_snap = self._store.snapshot_at(SceneCursor(cur.scene_id, cur.epoch, p_rev))
                                if p_snap is None or getattr(p_snap, "cursor_kind", "full_observation") != "full_observation":
                                    continue
                                p_st_e = p_snap.entity_states_3d.get(prop_id_s)
                                if (
                                    p_st_e is None
                                    or p_st_e.visibility not in ("verified", "partial")
                                    or bool((p_st_e.metrics or {}).get("label_ambiguity"))
                                    or bool(getattr(p_st_e, "is_residual", False))
                                ):
                                    continue
                                p_rs = p_snap.robot_states.get(rid_p)
                                p_eff = (p_rs.get("effectors") or {}).get(eid_p) if isinstance(p_rs, Mapping) else None
                                if not isinstance(p_eff, Mapping):
                                    continue
                                if (
                                    p_eff.get("jaw_clock_id") != cur_clk_p
                                    or p_eff.get("jaw_timestamp_ns") is None
                                    or int(p_eff["jaw_timestamp_ns"]) >= cur_ns_p
                                    or p_eff.get("jaw_width_m") is None
                                ):
                                    continue
                                jaw_pre_val = float(p_eff["jaw_width_m"])
                                if jaw_pre_val < cur_jaw_p + 0.004:
                                    continue
                                p_cf_ref = getattr(p_snap, "clearance_field_ref", None)
                                p_cf_ver = getattr(p_cf_ref, "owner_version", None)
                                if p_cf_ver is None:
                                    continue
                                p_pts_map = self._clearance_field.snapshot_entity_surface_points(int(p_cf_ver))
                                p_pts_e = p_pts_map.get(prop_id_s)
                                if p_pts_e is None or len(p_pts_e) < 6:
                                    continue
                                p_other_xyz = self._clearance_field.snapshot_non_entity_voxel_xyz(
                                    prop_id_s, field_version=int(p_cf_ver)
                                )
                                pre_cands_p.append(
                                    {
                                        "pre_ns": int(p_eff["jaw_timestamp_ns"]),
                                        "pre_revision": p_rev,
                                        "jaw_pre_m": jaw_pre_val,
                                        "target_pre_pts_w": p_pts_e,
                                        "other_pre_pts_w": p_other_xyz,
                                    }
                                )
                        probe_eff_ctx = {
                            "effector_spec": espec_p,
                            "effector_state": estate_p,
                            "max_skew_ns": int(max_robot_camera_skew_ns),
                            "preclosure_candidates": tuple(pre_cands_p),
                        }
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
            contact_ctx = self._contact_candidate_context(
                contact_candidate,
                proposal_record=_proposal_record,
                query_cursor=cur,
                snap=snap,
                robot_id=robot_id,
                effector_id=effector_id,
            )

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
            verdict = ephemeral_cf.check_swept_clearance(
                waypoints,
                tool_capsule,
                resolved_held_obb,
                cursor=cur,
                field_version=ep_ver,
                surface_owner=(robot_id or "default", effector_id) if effector_id else None,
                step_m=step_m,
                safety_margin_m=safety_margin_m,
                exclude_entity_ids=eff_exclude_ids,
                held_entity_ids=eff_held_ids,
                held_exclusion_radius_m=held_exclusion_radius_m,
                exclude_initial_held_volume=exclude_initial_held_volume,
                exclude_initial_tool_volume=exclude_initial_tool_volume,
                held_obb_frame=resolved_held_obb_frame,
                entity_states_3d=entity_states,
                relation_edges=getattr(snap, "relation_edges", None),
                unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio,
                ray_free_margin_m=ray_free_margin_m,
                exclude_support_plane_m=exclude_support_plane_m,
                support_plane_z_m=eff_support_z if exclude_support_plane_m is not None else support_plane_z_m,
                robot_link_capsules_world=eff_robot_capsules or None,
                region_free_memories=region_free_memories or None,
                exclude_goal_radius_m=exclude_goal_radius_m,
                exclude_target_xyz_m=exclude_target_xyz_m,
                free_history_override=ephemeral_free_history,
                history_invalidations_override=ephemeral_hist_inv,
                proposed_payload_entity_id=proposed_payload_entity_id,
                entity_voxel_keys_override=ephemeral_entity_keys,
                probe_effector_context=probe_eff_ctx,
                contact_candidate_context=contact_ctx,
            )
            if isinstance(held_obb, str):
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
            verdict = self._clearance_field.check_swept_clearance(
                waypoints,
                tool_capsule,
                resolved_held_obb,
                cursor=cur,
                field_version=target_field_version,
                surface_owner=(robot_id or "default", effector_id) if effector_id else None,
                step_m=step_m,
                safety_margin_m=safety_margin_m,
                exclude_entity_ids=eff_exclude_ids,
                held_entity_ids=eff_held_ids,
                held_exclusion_radius_m=held_exclusion_radius_m,
                exclude_initial_held_volume=exclude_initial_held_volume,
                exclude_initial_tool_volume=exclude_initial_tool_volume,
                held_obb_frame=resolved_held_obb_frame,
                entity_states_3d=entity_states,
                relation_edges=snap.relation_edges,
                unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio,
                ray_free_margin_m=ray_free_margin_m,
                exclude_support_plane_m=exclude_support_plane_m,
                support_plane_z_m=eff_support_z if exclude_support_plane_m is not None else support_plane_z_m,
                robot_link_capsules_world=eff_robot_capsules or None,
                region_free_memories=region_free_memories or None,
                exclude_goal_radius_m=exclude_goal_radius_m,
                exclude_target_xyz_m=exclude_target_xyz_m,
                proposed_payload_entity_id=proposed_payload_entity_id,
                probe_effector_context=probe_eff_ctx,
                contact_candidate_context=contact_ctx,
            )
            if isinstance(held_obb, str):
                verdict = _dc_replace(
                    verdict,
                    metrics=MappingProxyType(
                        {**dict(verdict.metrics), "auto_held_obb_entity_id": auto_held_obb_entity, **held_resolve_meta}
                    ),
                )
            return apply_ownership_fail_closed(verdict, ownership_plan, active_views=lazy_views or ())
        except KeyError as exc:
            raise RevisionConflict(str(exc), cursor=self._store.snapshot().cursor) from exc


    def _resolve_volumetric_views_for_query_locked(
        self,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> tuple[SpatialSnapshot, list[CalibratedViewAdapter], dict[str, Any] | None]:
        """Resolve cursor-pinned snapshot & volumetric views (enforcing ``expected_cursor == head`` and supporting historical ``cursor``)."""
        head = self._store.snapshot()
        self._require_cursor(head, expected_cursor)
        if cursor is not None:
            q_cur = SceneCursor.from_any(cursor, default_scene_id=head.cursor.scene_id)
            if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("Queried cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            snap = head if q_cur == head.cursor else self._store.snapshot_at(q_cur)
            if snap is None:
                raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
        else:
            snap = head
        if snap.cursor == head.cursor:
            vol_views = list(self._last_volumetric_views)
            views_copy = None if vol_views else dict(self._last_camera_views)
            return snap, vol_views, views_copy
        hist_views = self._lookup_rgbd_views_locked(snap.cursor)
        if not hist_views:
            raise RevisionConflict(
                f"Requested historical cursor revision {snap.cursor.revision} has no retained RGB-D views",
                cursor=head.cursor,
            )
        return snap, [], dict(hist_views)

    def extract_bimodal_foreground(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        min_separation_m: float = 0.004,
        min_foreground_pixels: int = 12,
        occluder_margin_m: float = 0.015,
    ) -> BimodalForegroundProfile:
        """Full-resolution (stride=1) 1-15 mm bimodal foreground isolation inside a 3D ROI sphere."""
        with self._lock:
            snap, vol_views, views_copy = self._resolve_volumetric_views_for_query_locked(
                expected_cursor=expected_cursor,
                cursor=cursor,
            )
        if not vol_views and views_copy:
            vol_views = self._to_volumetric_views(views_copy) or []
        return _extract_bimodal_foreground_impl(
            vol_views,
            roi_center_xyz_m,
            radius_m,
            cursor=snap.cursor,
            camera_ids=camera_ids,
            min_separation_m=min_separation_m,
            min_foreground_pixels=min_foreground_pixels,
            occluder_margin_m=occluder_margin_m,
        )


    def measure_precision_feature(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        expected_kind: str | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        min_separation_m: float = 0.004,
    ) -> PrecisionFeature3D | None:
        """Measure a sub-centimeter (1-15 mm) thin rod, wall, rim, bore hole, or slot groove."""
        with self._lock:
            snap, vol_views, views_copy = self._resolve_volumetric_views_for_query_locked(
                expected_cursor=expected_cursor,
                cursor=cursor,
            )
        if not vol_views and views_copy:
            vol_views = self._to_volumetric_views(views_copy) or []
        return _measure_precision_feature_impl(
            vol_views,
            roi_center_xyz_m,
            radius_m,
            expected_kind=expected_kind,
            cursor=snap.cursor,
            camera_ids=camera_ids,
            min_separation_m=min_separation_m,
        )


    def assess_mating_alignment(
        self,
        male_pose_or_feature: PrecisionFeature3D | Mapping[str, Any],
        female_feature_or_roi: PrecisionFeature3D | tuple[Sequence[float], float],
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        max_radial_error_m: float = 0.003,
        max_tilt_deg: float = 4.0,
        target_insertion_depth_m: float | None = None,
        depth_tolerance_m: float = 0.0025,
        contact_receipt: Any | None = None,
        female_expected_kind: str = "bore_hole",
        occluder_margin_m: float = 0.015,
        stationary_anchor_shift_tol_m: float = 0.008,
    ) -> MatingAlignmentVerdict:
        """Assess peg-in-hole / slot / ring-on-rod coaxiality & depth with optional ``contact_verification.v1`` cross-check.

        Hard epistemic rule: occluded mating seams unconditionally return ``decision="unknown"``.
        """
        with self._lock:
            snap, vol_views, views_copy = self._resolve_volumetric_views_for_query_locked(
                expected_cursor=expected_cursor,
                cursor=cursor,
            )
        if not vol_views and views_copy:
            vol_views = self._to_volumetric_views(views_copy) or []
        contact_verdict = None
        if contact_receipt is not None:
            contact_verdict = self.verify_contact_event(contact_receipt, cursor=snap.cursor)
        return _assess_mating_alignment_impl(
            vol_views,
            male_pose_or_feature,
            female_feature_or_roi,
            cursor=snap.cursor,
            max_radial_error_m=max_radial_error_m,
            max_tilt_deg=max_tilt_deg,
            target_insertion_depth_m=target_insertion_depth_m,
            depth_tolerance_m=depth_tolerance_m,
            contact_verdict=contact_verdict,
            female_expected_kind=female_expected_kind,
            occluder_margin_m=occluder_margin_m,
            stationary_anchor_shift_tol_m=stationary_anchor_shift_tol_m,
        )

    def query_pixels(
        self,
        queries: Sequence[Mapping[str, Any]],
        *,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Backproject calibrated 2D pixels ``(camera_id, u, v, patch_radius_px)`` into 3D world coordinates & PCA normals.

        Zero fabrication: pixels that are out of bounds, inside ``exclude_mask``, or have invalid/missing
        depth return ``world_xyz_m=None``, ``normal_xyz=None``, ``depth_m=None`` with an explicit honest
        ``validity`` tag (``"valid" | "invalid_depth" | "out_of_bounds" | "excluded_mask" | "camera_not_found"``).
        """
        t0 = time.perf_counter()
        target_cur = at_cursor if at_cursor is not None else cursor
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if target_cur is not None:
                q_cur = SceneCursor.from_any(target_cur, default_scene_id=head.cursor.scene_id)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Queried cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                hist_snap = self._store.snapshot_at(q_cur)
                if hist_snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
                snap = hist_snap
            else:
                snap = head
            if snap.cursor == head.cursor:
                views_map = dict(self._last_camera_views)
            else:
                hist_views = self._lookup_rgbd_views_locked(snap.cursor)
                if not hist_views:
                    raise RevisionConflict(
                        "Requested historical cursor has no retained calibrated RGB-D views for query_pixels",
                        cursor=head.cursor,
                    )
                views_map = dict(hist_views)
            support_z_ref: float | None = (
                float(snap.support_plane_z_m)
                if getattr(snap, "support_plane_z_m", None) is not None
                else (float(self._last_support_plane_z_m) if self._last_support_plane_z_m is not None else None)
            )
            ent_obbs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]] = []
            for eid_s, st_s in (getattr(snap, "entity_states_3d", None) or {}).items():
                obb_s = getattr(st_s, "obb", None)
                if obb_s is None:
                    continue
                c_s = np.asarray(obb_s.center_array(), dtype=np.float64).reshape(3)
                ext_s = np.asarray(obb_s.extents_array(), dtype=np.float64).reshape(3)
                rot_s = np.asarray(obb_s.rotation_matrix(), dtype=np.float64).reshape(3, 3)
                vol_s = float(max(1e-9, ext_s[0] * ext_s[1] * ext_s[2]))
                ent_obbs.append((str(eid_s), c_s, rot_s, 0.5 * ext_s + 0.012, vol_s))

        def _match_entity_id(pt_w: np.ndarray) -> str | None:
            best_eid: str | None = None
            best_key: tuple[float, float] | None = None
            for eid_s, c_s, rot_s, half_pad, vol_s in ent_obbs:
                loc = rot_s.T @ (pt_w - c_s)
                if np.all(np.abs(loc) <= half_pad):
                    key = (vol_s, float(np.linalg.norm(pt_w - c_s)))
                    if best_key is None or key < best_key:
                        best_key = key
                        best_eid = eid_s
            return best_eid

        results: list[dict[str, Any]] = []
        valid_count = 0
        for raw_q in queries:
            if hasattr(raw_q, "to_payload"):
                q = raw_q.to_payload()
            else:
                q = raw_q
            cid = str(q["camera_id"])
            u_f = float(q["u"])
            v_f = float(q["v"])
            patch_r = max(0, min(16, int(q.get("patch_radius_px", 2))))
            view = views_map.get(cid)
            if view is None:
                results.append(
                    {
                        "camera_id": cid,
                        "u": u_f,
                        "v": v_f,
                        "patch_radius_px": patch_r,
                        "validity": "camera_not_found",
                        "world_xyz_m": None,
                        "normal_xyz": None,
                        "depth_m": None,
                        "valid_patch_points": 0,
                        "entity_id": None,
                        "height_above_support_m": None,
                    }
                )
                continue

            h = int(view.image_height)
            w = int(view.image_width)
            ui = int(round(u_f))
            vi = int(round(v_f))
            if not (math.isfinite(u_f) and math.isfinite(v_f)) or ui < 0 or ui >= w or vi < 0 or vi >= h:
                results.append(
                    {
                        "camera_id": cid,
                        "u": u_f,
                        "v": v_f,
                        "patch_radius_px": patch_r,
                        "validity": "out_of_bounds",
                        "world_xyz_m": None,
                        "normal_xyz": None,
                        "depth_m": None,
                        "valid_patch_points": 0,
                        "entity_id": None,
                        "height_above_support_m": None,
                    }
                )
                continue

            if view.exclude_mask is not None and bool(view.exclude_mask[vi, ui]):
                results.append(
                    {
                        "camera_id": cid,
                        "u": u_f,
                        "v": v_f,
                        "patch_radius_px": patch_r,
                        "validity": "excluded_mask",
                        "world_xyz_m": None,
                        "normal_xyz": None,
                        "depth_m": None,
                        "valid_patch_points": 0,
                        "entity_id": None,
                        "height_above_support_m": None,
                    }
                )
                continue

            z_center = float(view.depth_m[vi, ui])
            center_valid = (
                math.isfinite(z_center)
                and z_center >= float(view.min_depth_m)
                and z_center <= float(view.max_depth_m)
                and (view.valid_mask is None or bool(view.valid_mask[vi, ui]))
            )
            if not center_valid:
                results.append(
                    {
                        "camera_id": cid,
                        "u": u_f,
                        "v": v_f,
                        "patch_radius_px": patch_r,
                        "validity": "invalid_depth",
                        "world_xyz_m": None,
                        "normal_xyz": None,
                        "depth_m": None,
                        "valid_patch_points": 0,
                        "entity_id": None,
                        "height_above_support_m": None,
                    }
                )
                continue

            v0 = max(0, vi - patch_r)
            v1 = min(h, vi + patch_r + 1)
            u0 = max(0, ui - patch_r)
            u1 = min(w, ui + patch_r + 1)
            pts_patch, _, _ = view.backproject_roi(v0, v1, u0, u1)
            from evidencescene.spatial_relations import quat_wxyz_to_rotation_matrix

            cam_pos = np.asarray(view.camera_position_m, dtype=np.float64)
            rot_wc = quat_wxyz_to_rotation_matrix(view.camera_quaternion_wxyz)

            # Compute optical-frame Z of patch points to reject across-edge background discontinuities
            if len(pts_patch) > 0:
                opt_patch = view.world_to_optical(pts_patch)
                cam_z_patch = opt_patch[:, 2]
                z_band = max(0.025, 0.04 * z_center)
                inlier_mask = np.abs(cam_z_patch - z_center) <= z_band
                pts_in = pts_patch[inlier_mask]
                z_in = cam_z_patch[inlier_mask]
            else:
                pts_in = np.empty((0, 3), dtype=np.float64)
                z_in = np.empty((0,), dtype=np.float64)

            z_est = float(np.median(z_in)) if len(z_in) > 0 else z_center
            # Exact calibrated pinhole ray through (u_f, v_f) at depth z_est (supports opencv & opengl)
            fx, fy, cx, cy = view.intrinsics_tuple
            xc = (u_f - cx) * z_est / fx
            yc = (v_f - cy) * z_est / fy
            if str(getattr(view, "camera_convention", "opencv")).lower() == "opengl":
                p_cam = np.array([xc, -yc, -z_est], dtype=np.float64)
            else:
                p_cam = np.array([xc, yc, z_est], dtype=np.float64)
            p_world = rot_wc @ p_cam + cam_pos

            normal_out: list[float] | None = None
            if len(pts_in) >= 3 and patch_r >= 1:
                c_pts = pts_in - pts_in.mean(axis=0, keepdims=True)
                cov = (c_pts.T @ c_pts) / float(len(c_pts))
                evals, evecs = np.linalg.eigh(cov)
                if float(evals[1]) > 1e-10:
                    n_vec = evecs[:, 0].astype(np.float64)
                    if float(np.dot(n_vec, cam_pos - p_world)) < 0.0:
                        n_vec = -n_vec
                    n_norm = float(np.linalg.norm(n_vec))
                    if n_norm > 1e-9:
                        n_vec = n_vec / n_norm
                        normal_out = [round(float(n_vec[0]), 6), round(float(n_vec[1]), 6), round(float(n_vec[2]), 6)]

            valid_count += 1
            matched_eid = _match_entity_id(p_world)
            height_above_sup = (
                round(float(p_world[2] - support_z_ref), 6) if support_z_ref is not None else None
            )
            results.append(
                {
                    "camera_id": cid,
                    "u": u_f,
                    "v": v_f,
                    "patch_radius_px": patch_r,
                    "validity": "valid",
                    "world_xyz_m": [round(float(p_world[0]), 6), round(float(p_world[1]), 6), round(float(p_world[2]), 6)],
                    "normal_xyz": normal_out,
                    "depth_m": round(float(z_est), 6),
                    "valid_patch_points": int(len(pts_in)),
                    "entity_id": matched_eid,
                    "height_above_support_m": height_above_sup,
                }
            )

        return {
            "status": "ok",
            "cursor": snap.cursor.to_dict(),
            "support_plane_z_m": round(float(support_z_ref), 6) if support_z_ref is not None else None,
            "results": results,
            "valid_count": int(valid_count),
            "query_count": int(len(results)),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def observe_roi(
        self,
        camera_id: str,
        *,
        bbox_px: Sequence[float] | None = None,
        zoom: float = 1.0,
        include_rgb_crop: bool = False,
        reference_rgb_patch: Any | None = None,
        reference_lab: Sequence[float] | None = None,
        read_symbols: bool = False,
        max_keypoints: int = 12,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Cursor-pinned read-only calibrated ROI inspection over retained RGB-D views.

        Returns clamped pixel bounds, exact crop-adjusted pinhole intrinsics ``crop_intrinsics_3x3``,
        ``valid_depth_fraction``, ``depth_quantiles_m``, intersecting ``entities_in_roi``, and an
        optional PNG-encoded zoomed RGB crop when ``include_rgb_crop=True``.
        """
        t0 = time.perf_counter()
        target_cur = at_cursor if at_cursor is not None else cursor
        cid = str(camera_id)
        eff_zoom = float(zoom)
        if not math.isfinite(eff_zoom) or eff_zoom <= 0.0:
            raise ValueError(f"zoom must be finite and positive, got {zoom!r}")
        eff_zoom = float(np.clip(eff_zoom, 0.25, 4.0))

        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if target_cur is not None:
                q_cur = SceneCursor.from_any(target_cur, default_scene_id=head.cursor.scene_id)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Queried cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                hist_snap = self._store.snapshot_at(q_cur)
                if hist_snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
                snap = hist_snap
            else:
                snap = head
            if snap.cursor == head.cursor:
                views_map = dict(self._last_camera_views)
            else:
                hist_views = self._lookup_rgbd_views_locked(snap.cursor)
                if not hist_views:
                    raise RevisionConflict(
                        "Requested historical cursor has no retained calibrated RGB-D views for observe_roi",
                        cursor=head.cursor,
                    )
                views_map = dict(hist_views)

        view = views_map.get(cid)
        if view is None:
            return {
                "status": "camera_not_found",
                "cursor": snap.cursor.to_dict(),
                "camera_id": cid,
                "available_camera_ids": sorted(views_map.keys()),
                "image_size_hw": None,
                "bbox_px": None,
                "zoom": eff_zoom,
                "crop_size_hw": None,
                "crop_intrinsics_3x3": None,
                "valid_depth_fraction": 0.0,
                "depth_quantiles_m": None,
                "entities_in_roi": [],
                "observability": "unknown",
                "mean_lab": None,
                "dominant_color": "unknown",
                "reference_similarity": None,
                "surface_keypoints_2d": [],
                "surface_keypoints_3d_m": [],
                "keypoints_status": "unknown",
                "symbol_readout": None,
                "shape_descriptors": {
                    "status": "unknown",
                    "reason": "camera_not_available",
                    "source_camera_id": cid,
                    "area_px": 0,
                    "perimeter_px": None,
                    "convex_hull_area_px": None,
                    "convex_hull_perimeter_px": None,
                    "solidity": None,
                    "circularity": None,
                    "compactness": None,
                    "convexity": None,
                    "extent": None,
                    "aspect_ratio_2d": None,
                    "approx_vertex_count": None,
                    "convex_hull_vertex_count": None,
                    "concavity_defect_count": None,
                    "is_recessed_aperture": False,
                    "mask_confidence": None,
                },
                "rgb_png_b64": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        h = int(view.image_height)
        w = int(view.image_width)
        if bbox_px is not None:
            if len(bbox_px) != 4:
                raise ValueError("bbox_px must be a 4-element [u0, v0, u1, v1] sequence")
            ru0, rv0, ru1, rv1 = (float(bbox_px[0]), float(bbox_px[1]), float(bbox_px[2]), float(bbox_px[3]))
            u0 = max(0, min(w - 1, int(math.floor(min(ru0, ru1)))))
            v0 = max(0, min(h - 1, int(math.floor(min(rv0, rv1)))))
            u1 = max(u0 + 1, min(w, int(math.ceil(max(ru0, ru1)))))
            v1 = max(v0 + 1, min(h, int(math.ceil(max(rv0, rv1)))))
        elif eff_zoom > 1.0:
            crop_w = max(2, int(round(w / eff_zoom)))
            crop_h = max(2, int(round(h / eff_zoom)))
            u0 = max(0, (w - crop_w) // 2)
            v0 = max(0, (h - crop_h) // 2)
            u1 = min(w, u0 + crop_w)
            v1 = min(h, v0 + crop_h)
        else:
            u0, v0, u1, v1 = 0, 0, w, h

        crop_w = int(u1 - u0)
        crop_h = int(v1 - v0)
        scale = eff_zoom if bbox_px is not None else (eff_zoom if eff_zoom > 1.0 else 1.0)
        out_w = max(1, int(round(crop_w * scale)))
        out_h = max(1, int(round(crop_h * scale)))
        sx = float(out_w) / float(max(1, crop_w))
        sy = float(out_h) / float(max(1, crop_h))

        fx, fy, cx, cy = view.intrinsics_tuple
        crop_k = [
            [round(float(fx * sx), 6), 0.0, round(float((cx - float(u0)) * sx), 6)],
            [0.0, round(float(fy * sy), 6), round(float((cy - float(v0)) * sy), 6)],
            [0.0, 0.0, 1.0],
        ]

        valid_roi = view.effective_valid_mask()[v0:v1, u0:u1]
        total_px = int(crop_w * crop_h)
        valid_px = int(np.count_nonzero(valid_roi))
        valid_frac = float(valid_px) / float(max(1, total_px))
        quantiles: dict[str, float] | None = None
        if valid_px > 0:
            z_vals = np.asarray(view.depth_m[v0:v1, u0:u1], dtype=np.float64)[valid_roi]
            q10, q25, q50, q75, q90 = np.percentile(z_vals, [10.0, 25.0, 50.0, 75.0, 90.0])
            quantiles = {
                "p10": round(float(q10), 6),
                "p25": round(float(q25), 6),
                "p50": round(float(q50), 6),
                "p75": round(float(q75), 6),
                "p90": round(float(q90), 6),
            }

        entities_in_roi: list[dict[str, Any]] = []
        roi_area = float(max(1, crop_w * crop_h))
        for eid_s, st_s in (getattr(snap, "entity_states_3d", None) or {}).items():
            eb = (getattr(st_s, "projected_bboxes_by_cam", None) or {}).get(cid)
            if eb is None and getattr(st_s, "obb", None) is not None:
                corners = st_s.obb.corners_3d()
                opt_c = view.world_to_optical(corners)
                pos_c = opt_c[:, 2] > 1e-4
                if np.any(pos_c):
                    us_c = opt_c[pos_c, 0] * fx / opt_c[pos_c, 2] + cx
                    vs_c = opt_c[pos_c, 1] * fy / opt_c[pos_c, 2] + cy
                    eu0 = int(math.floor(float(np.min(us_c))))
                    ev0 = int(math.floor(float(np.min(vs_c))))
                    eu1 = int(math.ceil(float(np.max(us_c))))
                    ev1 = int(math.ceil(float(np.max(vs_c))))
                    if eu1 > 0 and ev1 > 0 and eu0 < w and ev0 < h:
                        eb = (max(0, eu0), max(0, ev0), min(w, eu1), min(h, ev1))
            if eb is None or len(eb) != 4:
                continue
            eu0, ev0, eu1, ev1 = (int(eb[0]), int(eb[1]), int(eb[2]), int(eb[3]))
            ix0 = max(u0, eu0)
            iy0 = max(v0, ev0)
            ix1 = min(u1, eu1)
            iy1 = min(v1, ev1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter_area = float((ix1 - ix0) * (iy1 - iy0))
            ent_area = float(max(1, (eu1 - eu0) * (ev1 - ev0)))
            obb_s = getattr(st_s, "obb", None)
            metrics_s = getattr(st_s, "metrics", None) or {}
            mean_lab_s = getattr(st_s, "mean_lab", None)
            from evidencescene.volumetric.graph_types import dominant_color_from_lab
            entities_in_roi.append(
                {
                    "entity_id": str(eid_s),
                    "concept_label": st_s.concept_label,
                    "bbox_px": [eu0, ev0, eu1, ev1],
                    "roi_overlap_fraction": round(inter_area / roi_area, 4),
                    "entity_overlap_fraction": round(inter_area / ent_area, 4),
                    "center_xyz_m": [round(float(v), 5) for v in obb_s.center_xyz_m] if obb_s is not None else None,
                    "extents_xyz_m": [round(float(v), 5) for v in obb_s.extents_xyz_m] if obb_s is not None else None,
                    "mean_lab": [round(float(v), 3) for v in mean_lab_s] if mean_lab_s is not None else None,
                    "dominant_color": dominant_color_from_lab(mean_lab_s),
                    "part_of": list(getattr(st_s, "part_of", ()) or ()),
                    "mask_confidence": getattr(st_s, "mask_confidence", None),
                    "shape_descriptors": (
                        dict(st_s.shape_descriptors)
                        if getattr(st_s, "shape_descriptors", None) is not None
                        else None
                    ),
                    "visibility": str(getattr(st_s, "visibility", "unknown")),
                    "label_ambiguity": bool(metrics_s.get("label_ambiguity", False)),
                }
            )
        entities_in_roi.sort(key=lambda item: (-float(item["roi_overlap_fraction"]), item["entity_id"]))

        from evidencescene.perception.roi_analysis import analyze_calibrated_roi
        from evidencescene.volumetric.shape_descriptors import compute_roi_shape_descriptors

        roi_analysis = analyze_calibrated_roi(
            view,
            u0=u0,
            v0=v0,
            u1=u1,
            v1=v1,
            valid_roi=valid_roi,
            valid_depth_fraction=valid_frac,
            reference_rgb_patch=reference_rgb_patch,
            reference_lab=reference_lab,
            read_symbols=bool(read_symbols),
            max_keypoints=int(max_keypoints),
        )
        roi_shape_descriptors = compute_roi_shape_descriptors(
            view,
            u0=u0,
            v0=v0,
            u1=u1,
            v1=v1,
            valid_roi=valid_roi,
            observability=roi_analysis["observability"],
            entities_in_roi=entities_in_roi,
            entity_states_3d=getattr(snap, "entity_states_3d", None),
        )

        rgb_png_b64: str | None = None
        if include_rgb_crop and getattr(view, "rgb", None) is not None:
            import base64
            import cv2

            crop_rgb = np.asarray(view.rgb[v0:v1, u0:u1], dtype=np.uint8)
            if crop_rgb.ndim == 3 and crop_rgb.shape[2] >= 3:
                crop_rgb = crop_rgb[:, :, :3]
                if out_w != crop_w or out_h != crop_h:
                    interp = cv2.INTER_LINEAR if (out_w >= crop_w) else cv2.INTER_AREA
                    crop_rgb = cv2.resize(crop_rgb, (out_w, out_h), interpolation=interp)
                ok_enc, buf_png = cv2.imencode(".png", cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))
                if ok_enc:
                    rgb_png_b64 = base64.b64encode(buf_png.tobytes()).decode("ascii")

        return {
            "status": "ok",
            "cursor": snap.cursor.to_dict(),
            "camera_id": cid,
            "image_size_hw": [h, w],
            "bbox_px": [u0, v0, u1, v1],
            "zoom": round(eff_zoom, 4),
            "crop_size_hw": [out_h, out_w],
            "crop_intrinsics_3x3": crop_k,
            "valid_depth_fraction": round(valid_frac, 4),
            "depth_quantiles_m": quantiles,
            "entities_in_roi": entities_in_roi,
            "observability": roi_analysis["observability"],
            "mean_lab": roi_analysis["mean_lab"],
            "dominant_color": roi_analysis["dominant_color"],
            "reference_similarity": roi_analysis["reference_similarity"],
            "surface_keypoints_2d": roi_analysis["surface_keypoints_2d"],
            "surface_keypoints_3d_m": roi_analysis["surface_keypoints_3d_m"],
            "keypoints_status": roi_analysis["keypoints_status"],
            "symbol_readout": roi_analysis["symbol_readout"],
            "shape_descriptors": roi_shape_descriptors,
            "rgb_png_b64": rgb_png_b64,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


