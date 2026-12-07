"""Volumetric entity states, pre/post scene deltas, swept clearance, and precision mating queries."""

from __future__ import annotations

from dataclasses import asdict, replace as _dc_replace
import math
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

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
                    camera_role=str(getattr(v, "camera_role", "fixed_world")),
                    far_plane_is_free_space=bool(getattr(v, "far_plane_is_free_space", False)),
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
            if entity_id is not None:
                st = snap.entity_states_3d.get(str(entity_id))
                return {
                    "cursor": self._cursor_dict(snap.cursor),
                    "entity_state": _ser_state(st),
                }
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "entity_states_3d": {
                    eid: _ser_state(st)
                    for eid, st in snap.entity_states_3d.items()
                },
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


    def check_swept_clearance(
        self,
        waypoints: Sequence[np.ndarray | Sequence[float]],
        tool_capsule: Capsule3D | Sequence[Capsule3D],
        held_obb: OrientedBox3D | str | None = None,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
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
        cf_voxel_size_m = float(self._clearance_field.voxel_size_m)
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
            eff_held_ids: list[str] = [str(e) for e in held_entity_ids]
            if auto_exclude_held_lifecycle:
                for eid, lc in snap.entity_lifecycles.items():
                    if lc.state == "held_by_effector" and eid not in eff_held_ids:
                        eff_held_ids.append(eid)
            resolved_held_obb: OrientedBox3D | None = None if isinstance(held_obb, str) else held_obb
            resolved_held_obb_frame = str(held_obb_frame)
            auto_held_obb_entity: str | None = None
            waypoints_pos_only = bool(waypoints) and all(np.asarray(wp).shape == (3,) for wp in waypoints)
            if isinstance(held_obb, str):
                if held_obb.strip().lower() != "auto":
                    raise ValueError(f"Unsupported held_obb string mode {held_obb!r}; expected 'auto', OrientedBox3D, or None")
                for cand_eid in eff_held_ids:
                    lc = snap.entity_lifecycles.get(cand_eid)
                    if lc is None:
                        continue
                    raw_local = (lc.metrics or {}).get("held_obb_tool_local")
                    if isinstance(raw_local, Mapping):
                        c_vec = np.asarray(raw_local["center_xyz_m"], dtype=np.float64).reshape(3)
                        e_l = raw_local["extents_xyz_m"]
                        rot_mat = np.asarray(
                            raw_local.get("rotation_3x3", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
                            dtype=np.float64,
                        ).reshape(3, 3)
                        pa_vec = np.asarray(raw_local.get("principal_axis_xyz", (0.0, 0.0, 1.0)), dtype=np.float64).reshape(3)
                        # Preserve the held effector world orientation R_eff when caller supplies 3D
                        # position-only waypoints (which default to identity rotation R_wp = I) (es-2r7).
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
                        resolved_held_obb = OrientedBox3D(
                            center_xyz_m=(float(c_vec[0]), float(c_vec[1]), float(c_vec[2])),
                            extents_xyz_m=(float(e_l[0]), float(e_l[1]), float(e_l[2])),
                            rotation_3x3=tuple(tuple(float(v) for v in row) for row in rot_mat),
                            principal_axis_xyz=(float(pa_vec[0]), float(pa_vec[1]), float(pa_vec[2])),
                            up_alignment_cos=float(abs(pa_vec[2])),
                        )
                        resolved_held_obb_frame = "tool"
                        auto_held_obb_entity = cand_eid
                        break
                    st_h = entity_states.get(cand_eid)
                    if st_h is not None and hasattr(st_h, "obb"):
                        resolved_held_obb = st_h.obb
                        resolved_held_obb_frame = "world"
                        auto_held_obb_entity = cand_eid
                        break
            eff_support_z = (
                float(support_plane_z_m)
                if support_plane_z_m is not None
                else float(self._last_support_plane_z_m)
            )
            stored_robot_capsules = self._last_robot_link_capsules_world
            cur = snap.cursor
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
            verdict = ephemeral_cf.check_swept_clearance(
                waypoints,
                tool_capsule,
                resolved_held_obb,
                cursor=cur,
                field_version=ep_ver,
                step_m=step_m,
                safety_margin_m=safety_margin_m,
                exclude_entity_ids=exclude_entity_ids,
                held_entity_ids=eff_held_ids,
                held_exclusion_radius_m=held_exclusion_radius_m,
                exclude_initial_held_volume=exclude_initial_held_volume,
                exclude_initial_tool_volume=exclude_initial_tool_volume,
                held_obb_frame=resolved_held_obb_frame,
                entity_states_3d=entity_states,
                unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio,
                ray_free_margin_m=ray_free_margin_m,
                exclude_support_plane_m=exclude_support_plane_m,
                support_plane_z_m=eff_support_z if exclude_support_plane_m is not None else None,
                robot_link_capsules_world=query_robot_capsules or None,
                region_free_memories=region_free_memories or None,
                exclude_goal_radius_m=exclude_goal_radius_m,
                exclude_target_xyz_m=exclude_target_xyz_m,
            )
            if isinstance(held_obb, str):
                verdict = _dc_replace(
                    verdict,
                    metrics=MappingProxyType({**dict(verdict.metrics), "auto_held_obb_entity_id": auto_held_obb_entity}),
                )
            return verdict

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
                step_m=step_m,
                safety_margin_m=safety_margin_m,
                exclude_entity_ids=exclude_entity_ids,
                held_entity_ids=eff_held_ids,
                held_exclusion_radius_m=held_exclusion_radius_m,
                exclude_initial_held_volume=exclude_initial_held_volume,
                exclude_initial_tool_volume=exclude_initial_tool_volume,
                held_obb_frame=resolved_held_obb_frame,
                entity_states_3d=entity_states,
                unknown_policy=unknown_policy,
                min_observed_free_ratio=min_observed_free_ratio,
                ray_free_margin_m=ray_free_margin_m,
                exclude_support_plane_m=exclude_support_plane_m,
                support_plane_z_m=eff_support_z if exclude_support_plane_m is not None else None,
                robot_link_capsules_world=query_robot_capsules or None,
                region_free_memories=region_free_memories or None,
                exclude_goal_radius_m=exclude_goal_radius_m,
                exclude_target_xyz_m=exclude_target_xyz_m,
            )
            if isinstance(held_obb, str):
                verdict = _dc_replace(
                    verdict,
                    metrics=MappingProxyType({**dict(verdict.metrics), "auto_held_obb_entity_id": auto_held_obb_entity}),
                )
            return verdict
        except KeyError as exc:
            raise RevisionConflict(str(exc), cursor=self._store.snapshot().cursor) from exc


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
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            vol_views = list(self._last_volumetric_views)
            views_copy = None if vol_views else dict(self._last_camera_views)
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
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            vol_views = list(self._last_volumetric_views)
            views_copy = None if vol_views else dict(self._last_camera_views)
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
        req_cursor = expected_cursor if expected_cursor is not None else cursor
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, req_cursor)
            vol_views = list(self._last_volumetric_views)
            views_copy = None if vol_views else dict(self._last_camera_views)
        if not vol_views and views_copy:
            vol_views = self._to_volumetric_views(views_copy) or []
        contact_verdict = None
        if contact_receipt is not None:
            contact_verdict = self.verify_contact_event(contact_receipt, expected_cursor=snap.cursor)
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
                q_cur = (
                    target_cur
                    if isinstance(target_cur, SceneCursor)
                    else SceneCursor(str(target_cur["scene_id"]), int(target_cur["epoch"]), int(target_cur["revision"]))
                )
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
                }
            )

        return {
            "cursor": snap.cursor.to_dict(),
            "results": results,
            "valid_count": int(valid_count),
            "query_count": int(len(results)),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


