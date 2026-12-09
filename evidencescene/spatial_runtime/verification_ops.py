"""Contact/tool-tip/lift verification, entity lifecycle publishing, affordance anchors, and ROI projection."""

from __future__ import annotations

from dataclasses import asdict
import time
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.primitives.calibrated_frame import (
    LIFT_EVACUATION_CONTRACT_VERSION,
    TOOL_TIP_CLEARANCE_CONTRACT_VERSION,
    CalibratedRGBDFrame,
    assess_lift_site_evacuation as _assess_lift_site_evacuation_impl,
    assess_tool_tip_depth_clearance as _assess_tool_tip_depth_clearance_impl,
)
from evidencescene.spatial_state import (
    EntityLifecycleRecord,
    MeasuredAffordanceAnchor,
    RevisionConflict,
    SceneCursor,
)


class VerificationLifecycleMixin:
    """Mixin for physical contact/clearance verification and lifecycle/ROI projection endpoints."""

    def verify_contact_event(
        self,
        contact: Any,
        *,
        surface_tol_m: float = 0.022,
        free_margin_m: float = 0.028,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read-only cross-modal check of a host contact receipt against current or retained historical 3D evidence."""
        from evidencescene.contact_verification import verify_contact_against_snapshot

        q_cur: SceneCursor | None = None
        if cursor is not None and expected_cursor is not None:
            c1 = self._parse_cursor(cursor)
            c2 = self._parse_cursor(expected_cursor)
            if c1 != c2:
                raise RevisionConflict("Conflicting cursor and expected_cursor supplied", cursor=self._store.snapshot().cursor)
            q_cur = c1
        elif cursor is not None:
            q_cur = self._parse_cursor(cursor)
        elif expected_cursor is not None:
            q_cur = self._parse_cursor(expected_cursor)

        with self._lock:
            head = self._store.snapshot()
            if cursor is not None and expected_cursor is not None:
                self._require_cursor(head, expected_cursor)
            if q_cur is None:
                snap = head
                rec = self._get_retained_record_for_snapshot_locked(head)
                ray_views = self._ray_views_for_snapshot_locked(head)
                if ray_views is None:
                    ray_views = list(self._last_ray_views)
                verify_expected: SceneCursor | None = None
            else:
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict(
                        "Expected cursor belongs to a different or reset scene epoch",
                        cursor=head.cursor,
                    )
                snap = head if q_cur == head.cursor else self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict(
                        f"Requested cursor revision {q_cur.revision} is unavailable or evicted from SceneStore",
                        cursor=head.cursor,
                    )
                rec = self._get_retained_record_for_snapshot_locked(snap)
                ray_views = self._ray_views_for_snapshot_locked(snap)
                if ray_views is None:
                    raise RevisionConflict(
                        f"Retained RGB-D ray views for revision {q_cur.revision} have been evicted",
                        cursor=head.cursor,
                    )
                verify_expected = q_cur
            rec_ev_src = rec.get("evidence_source") if rec is not None else None
            if rec_ev_src is not None:
                ev_src = str(rec_ev_src) if str(rec_ev_src) != "unknown" else None
            elif snap.cursor == head.cursor:
                ev_src = self._evidence_source if self._evidence_source != "unknown" else None
            else:
                ev_src = None
        result = verify_contact_against_snapshot(
            snap,
            contact,
            ray_views=ray_views,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            expected_cursor=verify_expected,
            evidence_source_override=ev_src,
        )
        return result.to_dict()


    def verify_contact(
        self,
        contact: Any,
        *,
        surface_tol_m: float = 0.022,
        free_margin_m: float = 0.028,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Canonical v4 alias for :meth:`verify_contact_event` (`contact_verification.v1`)."""
        return self.verify_contact_event(
            contact,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            expected_cursor=expected_cursor,
            cursor=cursor,
        )


    def verify_tool_tip_clearance(
        self,
        tool_center_xyz_m: Sequence[float],
        *,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        patch_radius_px: int = 2,
        surface_tol_m: float = 0.030,
        free_gap_threshold_m: float = 0.035,
        occluder_tol_m: float = 0.025,
        min_valid_fraction: float = 0.5,
        prefer_camera_roles: Sequence[str] = ("tool_facing", "wrist"),
        foreground_occupancy_mode: str = "center_median",
        jaw_span_m: float | None = None,
        jaw_axis_world: Sequence[float] | None = None,
        min_foreground_pixels: int = 3,
    ) -> dict[str, Any]:
        """Task-neutral read-only tool-tip local depth-patch clearance check over retained calibrated views.

        Strictly distinguishes ``observed_free``, ``occupied``, ``occluded_unknown``,
        ``marginal_free``, and ``multi_view_conflict``. Supports retained historical cursors.
        """
        q_cur: SceneCursor | None = None
        if cursor is not None and expected_cursor is not None:
            c1 = self._parse_cursor(cursor)
            c2 = self._parse_cursor(expected_cursor)
            if c1 != c2:
                raise RevisionConflict("Conflicting cursor and expected_cursor supplied", cursor=self._store.snapshot().cursor)
            q_cur = c1
        elif cursor is not None:
            q_cur = self._parse_cursor(cursor)
        elif expected_cursor is not None:
            q_cur = self._parse_cursor(expected_cursor)

        with self._lock:
            head = self._store.snapshot()
            if expected_cursor is not None:
                self._require_cursor(head, expected_cursor)
            ev_src = self._evidence_source
            if q_cur is None:
                snap = head
            else:
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                snap = head if q_cur == head.cursor else self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict(
                        f"Requested cursor revision {q_cur.revision} is unavailable or evicted from SceneStore",
                        cursor=head.cursor,
                    )
            rec = self._get_retained_record_for_snapshot_locked(snap)
            if rec is None or not rec.get("views"):
                if q_cur is not None and snap.semantic_views:
                    raise RevisionConflict(
                        f"Retained RGB-D views for revision {q_cur.revision} have been evicted",
                        cursor=head.cursor,
                    )
                views_map: dict[str, Any] = dict(self._last_camera_views) if snap.cursor == head.cursor else {}
            else:
                views_map = dict(rec["views"])
            snap_cur_dict = self._cursor_dict(snap.cursor)

        allowed = set(camera_ids) if camera_ids is not None else None
        cal_frames = [
            CalibratedRGBDFrame.from_any(v)
            for cid, v in views_map.items()
            if allowed is None or cid in allowed
        ]
        return _assess_tool_tip_depth_clearance_impl(
            tool_center_xyz_m,
            cal_frames,
            cursor=snap_cur_dict,
            patch_radius_px=patch_radius_px,
            surface_tol_m=surface_tol_m,
            free_gap_threshold_m=free_gap_threshold_m,
            occluder_tol_m=occluder_tol_m,
            min_valid_fraction=min_valid_fraction,
            prefer_camera_roles=prefer_camera_roles,
            foreground_occupancy_mode=foreground_occupancy_mode,
            jaw_span_m=jaw_span_m,
            jaw_axis_world=jaw_axis_world,
            min_foreground_pixels=min_foreground_pixels,
            evidence_source=ev_src,
        )


    def verify_lift_evacuation(
        self,
        reference_point_xyz_m: Sequence[float],
        *,
        before_cursor: SceneCursor | Mapping[str, Any],
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        fixed_camera_roles: Sequence[str] = ("fixed", "fixed_world", "head", "overhead", "static", "overview"),
        wrist_camera_id: str | None = None,
        tool_center_after_xyz_m: Sequence[float] | None = None,
        patch_radius_px: int = 2,
        evacuation_threshold_m: float = 0.025,
        stay_tolerance_m: float = 0.018,
        occlusion_threshold_m: float = 0.025,
        min_valid_fraction: float = 0.5,
    ) -> dict[str, Any]:
        """Task-neutral post-lift in-place evacuation check comparing retained ``before_cursor`` vs ``after_cursor``.

        Strictly distinguishes ``observed_free`` (site positively vacated), ``occupied`` (object
        remained in place), ``occluded_unknown`` (arm/gripper occluded site or missing depth), and
        ``multi_view_conflict``. Optional ``wrist_camera_id`` reports near-field wrist occupancy.
        """
        with self._lock:
            head = self._store.snapshot()
            ev_src = self._evidence_source
            b_cur = self._parse_cursor(before_cursor)
            a_cur = self._parse_cursor(after_cursor) if after_cursor is not None else head.cursor
            if b_cur.scene_id != head.cursor.scene_id or b_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("before_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            if a_cur.scene_id != head.cursor.scene_id or a_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("after_cursor belongs to a different or reset scene epoch", cursor=head.cursor)
            b_snap = head if b_cur == head.cursor else self._store.snapshot_at(b_cur)
            a_snap = head if a_cur == head.cursor else self._store.snapshot_at(a_cur)
            if b_snap is None or a_snap is None:
                raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            b_rec = self._get_retained_record_for_snapshot_locked(b_snap)
            a_rec = self._get_retained_record_for_snapshot_locked(a_snap)
            b_views = dict(b_rec["views"]) if (b_rec is not None and b_rec.get("views")) else {}
            a_views = dict(a_rec["views"]) if (a_rec is not None and a_rec.get("views")) else {}
            evicted_hint = bool(self._rgbd_evicted_any and (not b_views or not a_views))
            b_cur_dict = self._cursor_dict(b_cur)
            a_cur_dict = self._cursor_dict(a_cur)

        if not b_views or not a_views:
            ref_arr = np.asarray(reference_point_xyz_m, dtype=np.float64).reshape(3)
            return {
                "contract_version": LIFT_EVACUATION_CONTRACT_VERSION,
                "state": "occluded_unknown",
                "before_cursor": b_cur_dict,
                "after_cursor": a_cur_dict,
                "reference_point_xyz_m": [round(float(v), 6) for v in ref_arr.tolist()],
                "evacuated_cameras": [],
                "remained_cameras": [],
                "occluded_cameras": [],
                "cameras": {},
                "wrist_occupancy": None,
                "reason": "evicted_rgbd_views_for_cursor" if evicted_hint else "missing_ingested_rgbd_views_for_cursor",
                "evidence_source": ev_src,
                "hardware_approval": False,
            }

        allowed = set(camera_ids) if camera_ids is not None else None
        b_frames = {
            cid: CalibratedRGBDFrame.from_any(v)
            for cid, v in b_views.items()
            if allowed is None or cid in allowed
        }
        a_frames = {
            cid: CalibratedRGBDFrame.from_any(v)
            for cid, v in a_views.items()
            if allowed is None or cid in allowed or cid == wrist_camera_id
        }
        return _assess_lift_site_evacuation_impl(
            reference_point_xyz_m,
            b_frames,
            a_frames,
            before_cursor=b_cur_dict,
            after_cursor=a_cur_dict,
            fixed_camera_roles=fixed_camera_roles,
            wrist_camera_id=wrist_camera_id,
            tool_center_after_xyz_m=tool_center_after_xyz_m,
            patch_radius_px=patch_radius_px,
            evacuation_threshold_m=evacuation_threshold_m,
            stay_tolerance_m=stay_tolerance_m,
            occlusion_threshold_m=occlusion_threshold_m,
            min_valid_fraction=min_valid_fraction,
            evidence_source=ev_src,
        )


    def create_relation_evaluator(self, **kwargs: Any) -> Any:
        """Create a :class:`SpatialRelationEvaluator` backed by this runtime's authoritative ``SceneStore``."""
        from evidencescene.spatial_relations import SpatialRelationEvaluator

        return SpatialRelationEvaluator(self.scene_id, runtime=self, **kwargs)


    def publish_entity_lifecycle(
        self,
        entity_id: str,
        world_xyz_m: Sequence[float] | None,
        *,
        state: str = "unknown",
        station_xyyaw: Sequence[float] | None = None,
        fov_status: str = "unknown",
        observing_camera_id: str | None = None,
        effector_id: str | None = None,
        reason: str = "runtime_lifecycle_update",
        metrics: Mapping[str, Any] | None = None,
        cause: str = "observation",
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically publish an entity lifecycle record into the authoritative `SceneStore`.

        ``in_fov_verified`` and ``relocated_verified`` are engine-derived conclusions, not
        caller assertions: they are accepted only when the retained calibrated views at
        this revision actually measure ``world_xyz_m`` as an observed surface. A caller
        that cannot supply such evidence must publish a non-verified state instead --
        otherwise downstream consumers (e.g. region containment) would treat an
        uncorroborated assertion as observational evidence.
        """
        from evidencescene.contact_verification import evaluate_point_ray_observability
        from evidencescene.protocol.errors import InvalidRequestError
        from evidencescene.spatial_state import EntityLifecycleRecord

        newly_verified = str(state) in ("in_fov_verified", "relocated_verified")

        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            if newly_verified:
                if world_xyz_m is None:
                    raise InvalidRequestError(
                        f"lifecycle state {state!r} asserts a verified entity position but no "
                        "world_xyz_m was supplied; publish a non-verified state instead"
                    )
                if str(fov_status) != "in_fov":
                    raise InvalidRequestError(
                        f"lifecycle state {state!r} is inconsistent with fov_status {fov_status!r}; "
                        "a verified state requires fov_status='in_fov'"
                    )
                ray_views = self._ray_views_for_snapshot_locked(snap)
                if ray_views is None:
                    ray_views = list(self._last_ray_views)
                if observing_camera_id is not None:
                    ray_views = [v for v in ray_views if str(v.camera_id) == str(observing_camera_id)]
                if not ray_views:
                    raise InvalidRequestError(
                        f"lifecycle state {state!r} cannot be corroborated: no retained calibrated "
                        f"views for revision {snap.cursor.revision}"
                        + (f" from camera {observing_camera_id!r}" if observing_camera_id else "")
                    )
                ray_info = evaluate_point_ray_observability(world_xyz_m, ray_views)
                ray_status = str(ray_info.get("status", "unknown"))
                if ray_status != "observed_surface":
                    raise InvalidRequestError(
                        f"lifecycle state {state!r} cannot be corroborated: world_xyz_m is "
                        f"{ray_status!r} in the retained views, not 'observed_surface'. "
                        "Publish a non-verified state (e.g. 'unknown') or re-observe first."
                    )
            next_cur = SceneCursor(snap.cursor.scene_id, snap.cursor.epoch, snap.cursor.revision + 1)
            prev = snap.entity_lifecycles.get(str(entity_id))
            xyz_t = (
                tuple(float(v) for v in np.asarray(world_xyz_m, dtype=np.float64).reshape(3))
                if world_xyz_m is not None
                else (prev.world_xyz_m if prev is not None else None)
            )
            if newly_verified:
                last_cur: SceneCursor | None = next_cur
                age_rev = 0
            elif prev is not None and (world_xyz_m is None or xyz_t == prev.world_xyz_m):
                last_cur = prev.last_verified_cursor
                age_rev = (
                    max(0, int(next_cur.revision) - int(last_cur.revision))
                    if (last_cur is not None and last_cur.epoch == next_cur.epoch)
                    else 0
                )
            else:
                # Never pair an unverified new coordinate with an older verified cursor.
                last_cur = None
                age_rev = 0
            eff_station = (
                tuple(float(v) for v in np.asarray(station_xyyaw, dtype=np.float64).reshape(3))
                if station_xyyaw is not None
                else (snap.station_xyyaw if newly_verified else (prev.last_station_xyyaw if prev is not None else snap.station_xyyaw))
            )
            record = EntityLifecycleRecord(
                entity_id=str(entity_id),
                state=str(state),
                world_xyz_m=xyz_t,
                last_verified_cursor=last_cur,
                last_station_xyyaw=eff_station,
                age_revisions=age_rev,
                fov_status=str(fov_status),
                observing_camera_id=observing_camera_id,
                effector_id=effector_id,
                reason=str(reason),
                metrics=dict(metrics) if metrics else {},
            )
            robot_states_upd = self._sync_held_into_robot_states_locked(
                snap,
                str(entity_id),
                held=(str(state) == "held_by_effector"),
                effector_id=str(effector_id or "default"),
            )
            if robot_states_upd is not None:
                new_snap = self._store.commit_bundle(
                    snap.cursor,
                    entity_lifecycles={str(entity_id): record},
                    robot_states=robot_states_upd,
                    cause=cause,
                )
            else:
                new_snap = self._store.publish_entity_lifecycle(snap.cursor, record, cause=cause)
            self._advance_entity_seq_locked((str(entity_id),))
            return {
                "cursor": self._cursor_dict(new_snap.cursor),
                "lifecycle": record.to_dict(),
            }


    def get_entity_lifecycles(
        self,
        *,
        entity_id: str | None = None,
        states: Sequence[str] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read committed entity lifecycle records directly from the authoritative `SceneStore`."""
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
            allowed = set(states) if states is not None else None
            if entity_id is not None:
                rec = snap.entity_lifecycles.get(str(entity_id))
                return {
                    "cursor": self._cursor_dict(snap.cursor),
                    "lifecycle": rec.to_dict() if rec is not None else None,
                }
            items = {
                eid: rec.to_dict()
                for eid, rec in snap.entity_lifecycles.items()
                if allowed is None or rec.state in allowed
            }
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "lifecycles": items,
            }


    def register_affordance_anchor(
        self,
        anchor_id: str,
        world_xyz_m: Sequence[float],
        *,
        entity_id: str | None = None,
        kind: str = "affordance",
        metadata: Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically publish a measured 3D affordance anchor into the authoritative `SceneStore`."""
        arr = np.asarray(world_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError("world_xyz_m must contain finite 3D coordinates")
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            anchor = MeasuredAffordanceAnchor(
                anchor_id=str(anchor_id),
                entity_id=str(entity_id) if entity_id is not None else None,
                kind=str(kind),
                world_xyz_m=(float(arr[0]), float(arr[1]), float(arr[2])),
                cursor=snap.cursor,
                metadata=dict(metadata) if metadata else {},
            )
            if snap.affordance_anchors.get(anchor.anchor_id) != anchor:
                self._store.publish_affordance_anchors(snap.cursor, {anchor.anchor_id: anchor})
            return anchor.to_dict()


    def clear_affordance_anchors(
        self,
        entity_id: str | None = None,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically clear measured 3D affordance anchors from the authoritative `SceneStore`."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            if not snap.affordance_anchors:
                return {"cursor": self._cursor_dict(snap.cursor), "cleared": 0}
            if entity_id is None:
                cleared = len(snap.affordance_anchors)
                new_snap = self._store.publish_affordance_anchors(snap.cursor, clear=True)
            else:
                eid = str(entity_id)
                remove_ids = [k for k, v in snap.affordance_anchors.items() if v.entity_id == eid]
                if not remove_ids:
                    return {"cursor": self._cursor_dict(snap.cursor), "cleared": 0}
                cleared = len(remove_ids)
                new_snap = self._store.publish_affordance_anchors(snap.cursor, remove_ids=remove_ids)
            return {"cursor": self._cursor_dict(new_snap.cursor), "cleared": cleared}


    def project_active_entities(
        self,
        camera_obs_or_id: Any,
        *,
        include_affordances: bool = True,
        query_points_xyz_m: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.025,
        occluder_margin_m: float = 0.020,
        patch_radius_px: int = 1,
    ) -> dict[str, Any]:
        """Pure-geometry 2D projection directly over `SceneStore` snapshot (zero rendering, zero sidecar)."""
        from evidencescene.spatial_relations import CalibratedCameraObservation, project_snapshot_entities

        req_cursor = cursor if cursor is not None else expected_cursor
        with self._lock:
            head = self._store.snapshot()
            if expected_cursor is not None:
                self._require_cursor(head, expected_cursor)
            if req_cursor is None:
                snap = head
            else:
                q_cur = self._parse_cursor(req_cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Cursor belongs to a different or reset scene epoch", cursor=head.cursor)
                snap = head if q_cur == head.cursor else self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            if isinstance(camera_obs_or_id, str):
                rec = self._get_retained_record_for_snapshot_locked(snap)
                if rec is None:
                    if snap.cursor == head.cursor and not snap.semantic_views:
                        views_map = self._last_camera_views
                    else:
                        raise RevisionConflict(
                            f"Retained RGB-D views for cursor revision {snap.cursor.revision} have been evicted",
                            cursor=head.cursor,
                        )
                else:
                    views_map = rec["views"]
                if camera_obs_or_id not in views_map:
                    raise KeyError(f"Unknown calibrated camera_id {camera_obs_or_id!r} in runtime")
                cam_obs = views_map[camera_obs_or_id]
            elif isinstance(camera_obs_or_id, CalibratedCameraObservation):
                cam_obs = camera_obs_or_id
            else:
                raise TypeError("camera_obs_or_id must be a camera_id string or CalibratedCameraObservation")
        proj = project_snapshot_entities(
            snap,
            cam_obs,
            include_affordances=include_affordances,
            query_points_xyz_m=query_points_xyz_m,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            occluder_margin_m=occluder_margin_m,
            patch_radius_px=patch_radius_px,
        )
        return proj.to_dict()


    def assess_local_roi_change(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        before_cursor: SceneCursor | Mapping[str, Any],
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        depth_change_threshold_m: float = 0.006,
        appearance_change_threshold: float = 0.14,
        normal_change_threshold_deg: float = 12.0,
        min_visible_pixels: int = 8,
        occluder_margin_m: float = 0.015,
    ) -> dict[str, Any]:
        """Read-only small 3D-ROI micro-change evaluation directly over retained RGB-D views (zero sidecar)."""
        from evidencescene.spatial_relations import evaluate_local_roi_change_views

        def _parse_cur(raw: SceneCursor | Mapping[str, Any]) -> SceneCursor:
            return raw if isinstance(raw, SceneCursor) else SceneCursor(str(raw["scene_id"]), int(raw["epoch"]), int(raw["revision"]))

        with self._lock:
            snap = self._store.snapshot()
            b_cur = _parse_cur(before_cursor)
            a_cur = _parse_cur(after_cursor) if after_cursor is not None else snap.cursor
            if b_cur.scene_id != snap.cursor.scene_id or b_cur.epoch != snap.cursor.epoch:
                raise RevisionConflict("before_cursor belongs to a different or reset scene epoch", cursor=snap.cursor)
            if a_cur.scene_id != snap.cursor.scene_id or a_cur.epoch != snap.cursor.epoch:
                raise RevisionConflict("after_cursor belongs to a different or reset scene epoch", cursor=snap.cursor)
            b_snap = snap if b_cur == snap.cursor else self._store.snapshot_at(b_cur)
            a_snap = snap if a_cur == snap.cursor else self._store.snapshot_at(a_cur)
            if b_snap is None or a_snap is None:
                raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=snap.cursor)
            b_ephem = (int(b_cur.epoch), int(b_cur.revision)) in self._ephemeral_cursor_keys or (
                isinstance(before_cursor, Mapping)
                and (
                    str(before_cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
                    or before_cursor.get("pinnable") is False
                )
            )
            a_ephem = (int(a_cur.epoch), int(a_cur.revision)) in self._ephemeral_cursor_keys or (
                isinstance(after_cursor, Mapping)
                and (
                    str(after_cursor.get("cursor_kind", "")).strip().lower() == "ephemeral_substep"
                    or after_cursor.get("pinnable") is False
                )
            )
            if b_ephem or a_ephem:
                return {
                    "decision": "unknown",
                    "roi_center_xyz_m": [float(v) for v in np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)],
                    "radius_m": float(radius_m),
                    "before_cursor": self._cursor_dict(b_cur),
                    "after_cursor": self._cursor_dict(a_cur),
                    "before_visibility": "unknown",
                    "after_visibility": "unknown",
                    "reason": "ephemeral_substep_cursor_frames_not_retained",
                    "missing_evidence": ["retained_rgbd_frames_for_cursor"],
                    "metrics": {
                        "ephemeral_cursor_used": True,
                        "before_cursor_ephemeral": bool(b_ephem),
                        "after_cursor_ephemeral": bool(a_ephem),
                    },
                }
            b_views = self._lookup_rgbd_views_locked(b_cur)
            a_views = self._lookup_rgbd_views_locked(a_cur)
            if not b_views or not a_views:
                evicted_hint = bool(self._rgbd_evicted_any and (not b_views or not a_views))
                b_evicted = bool(evicted_hint and not b_views)
                a_evicted = bool(evicted_hint and not a_views)
                return {
                    "decision": "unavailable",
                    "roi_center_xyz_m": [float(v) for v in np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)],
                    "radius_m": float(radius_m),
                    "before_cursor": self._cursor_dict(b_cur),
                    "after_cursor": self._cursor_dict(a_cur),
                    "before_visibility": "unknown",
                    "after_visibility": "unknown",
                    "reason": "evicted_rgbd_views_for_cursor" if evicted_hint else "missing_ingested_rgbd_views_for_cursor",
                    "missing_evidence": ["before_cursor_rgbd"] if b_evicted else ["retained_rgbd_frames_for_cursor"],
                    "metrics": {
                        "evicted": evicted_hint,
                        "before_cursor_evicted": b_evicted,
                        "after_cursor_evicted": a_evicted,
                    },
                }
            b_views_copy = dict(b_views)
            a_views_copy = dict(a_views)
        ver = evaluate_local_roi_change_views(
            b_views_copy,
            a_views_copy,
            roi_center_xyz_m,
            radius_m,
            before_cursor=b_cur,
            after_cursor=a_cur,
            camera_ids=camera_ids,
            depth_change_threshold_m=depth_change_threshold_m,
            appearance_change_threshold=appearance_change_threshold,
            normal_change_threshold_deg=normal_change_threshold_deg,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
        )
        return ver.to_dict()

