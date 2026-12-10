"""Snapshot/change serialization, task-conditioned observability assessment, and operator target selection."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.spatial_state import (
    PoseTangent,
    RevisionConflict,
    SceneCursor,
    SpatialSnapshot,
)


class SerializationObservabilityMixin:
    """Mixin for snapshot serialization, change streams, spatial-requirement gates, and viewpoint ranking."""

    @staticmethod
    def _cursor_dict(cursor: SceneCursor) -> dict[str, Any]:
        return {
            "scene_id": str(cursor.scene_id),
            "epoch": int(cursor.epoch),
            "revision": int(cursor.revision),
        }


    def _serialize_selected_target(self, snap: SpatialSnapshot) -> dict[str, Any] | None:
        sel = snap.selected_surface_target()
        if sel is None:
            return None
        return {
            "entity_id": sel.selection.entity_id,
            "point_index": int(sel.selection.point_index),
            "entity_point_m": [round(float(v), 5) for v in sel.selection.entity_point_m],
            "scene_point_m": [round(float(v), 5) for v in sel.scene_point_m] if sel.scene_point_m else None,
            "support": int(sel.selection.support),
            "reviewer_id": sel.selection.reviewer_id,
            "reason": sel.selection.reason,
            "source_cursor": self._cursor_dict(sel.selection.source_cursor),
            "committed_cursor": self._cursor_dict(sel.selection.committed_cursor),
            "geometry_ref": asdict(sel.selection.geometry),
            "observation_ids": list(sel.selection.observation_ids),
        }


    @staticmethod
    def _require_cursor(snap: SpatialSnapshot, expected: SceneCursor | Mapping[str, Any] | None) -> None:
        if expected is None:
            return
        if isinstance(expected, Mapping):
            try:
                expected = SceneCursor.from_any(expected, default_scene_id=snap.cursor.scene_id)
            except (TypeError, ValueError, KeyError) as exc:
                raise RevisionConflict("Refresh the scene before using this revision", cursor=snap.cursor) from exc
        if (not isinstance(expected, SceneCursor) or type(expected.epoch) is not int
                or type(expected.revision) is not int or expected != snap.cursor):
            raise RevisionConflict("Refresh the scene before using this revision", cursor=snap.cursor)


    def surface_target_view(
        self, entity_id: str, *, cursor: SceneCursor | None = None, include_voxel_components: bool = False,
    ) -> dict[str, Any]:
        """Return indexed scene-frame vertices for picking from a single committed revision."""
        with self._lock:
            snap = self.snapshot_at(cursor) if cursor is not None else self._store.snapshot()
            pose = snap.entity_poses.get(entity_id)
            geometry = pose.geometry if pose is not None else None
            result = {
                "cursor": self._cursor_dict(snap.cursor),
                "frame_id": snap.frame_id,
                "entity_id": entity_id,
                "geometry_ref": asdict(geometry.reference) if geometry is not None else None,
                "observation_ids": list(geometry.observation_ids) if geometry is not None else [],
                "points_m": pose.surface_points_in_scene().tolist() if geometry is not None else [],
                "selected_surface_target": self._serialize_selected_target(snap),
            }
            if not include_voxel_components:
                return result
            field, version = self.resolve_clearance_field_for_cursor(snap.cursor)
        if field is None or version is None:
            if snap.clearance_field_ref is not None:
                raise RevisionConflict("Surface voxel field has been evicted", cursor=snap.cursor)
            result["voxel_components"] = {"status": "unknown", "reason": "no_retained_clearance_field"}
        else:
            try:
                result["voxel_components"] = field.snapshot_voxel_components(entity_id, snap.cursor, version)
            except KeyError as exc:
                raise RevisionConflict("Surface voxel field has been evicted", cursor=snap.cursor) from exc
        return result


    def _serialize_snapshot_locked(self, snap: SpatialSnapshot) -> dict[str, Any]:
        return self._serialize_snapshot_with_meta(
            snap,
            (
                dict(self._entity_measured_primitives),
                self._evidence_source,
                self._last_clock_id,
                self._last_obs_ns,
                list(self._last_cameras_used),
                list(self._last_cameras),
                dict(self._last_rig_observability),
                self._last_total_surfels,
                self._last_corroborated,
                self._last_wall_ms,
            ),
        )


    def _serialize_snapshot_with_meta(
        self,
        snap: SpatialSnapshot,
        meta: tuple[Any, ...],
    ) -> dict[str, Any]:
        (
            primitives_map,
            ev_source,
            clock_id_val,
            last_obs_ns_val,
            cams_used,
            cams_meta,
            rig_obs,
            tot_surf,
            corr_surf,
            wall_ms_val,
        ) = meta
        surfaces: dict[str, dict[str, Any]] = {}
        for oid, surf in snap.surfaces.items():
            surfaces[oid] = {
                "owner_id": oid,
                "ready": bool(surf.ready),
                "reason": str(surf.reason),
                "frame_id": str(surf.frame_id),
                "vertex_count": int(len(surf.vertices_m)),
                "triangle_count": int(len(surf.triangles)),
                "sensor_clock_id": str(surf.sensor_clock_id),
                "oldest_contributing_ns": surf.oldest_contributing_ns,
                "newest_contributing_ns": surf.newest_contributing_ns,
                "geometry_ref": {
                    "owner_id": surf.reference.owner_id,
                    "owner_epoch": int(surf.reference.owner_epoch),
                    "owner_version": int(surf.reference.owner_version),
                },
            }

        entities: dict[str, dict[str, Any]] = {}
        for eid, pose in snap.entity_poses.items():
            mat = pose.scene_from_entity
            criteria = pose.admission.criteria if pose.admission is not None else None
            required_rank = criteria.required_pose_rank if criteria is not None else None
            rank_status = "unknown"
            if required_rank is not None:
                rank_status = "sufficient" if pose.marginal_pose_rank >= required_rank else "insufficient"
            entities[eid] = {
                "entity_id": eid,
                "entity_revision": int(pose.revision),
                "lifecycle": "active",
                "source_id": pose.source_id,
                "observation_id": pose.observation_id,
                "sensor_clock_id": pose.sensor_clock_id,
                "observation_ns": int(pose.observation_ns),
                "world_m": [round(float(v), 5) for v in mat[:3, 3].tolist()],
                "scene_from_entity": [[round(float(x), 5) for x in row] for row in mat.tolist()],
                "surface_points_count": int(len(pose.geometry.points_m)) if pose.geometry is not None else 0,
                "measured_primitive": deepcopy(primitives_map.get(eid)),
                "geometry_ref": {
                    "owner_id": pose.geometry.reference.owner_id,
                    "owner_epoch": int(pose.geometry.reference.owner_epoch),
                    "owner_version": int(pose.geometry.reference.owner_version),
                }
                if pose.geometry is not None
                else None,
                "observability": {
                    "status": rank_status,
                    "rank": int(pose.marginal_pose_rank),
                    "required_rank": required_rank,
                    "reason": pose.admission_reason,
                    "tangent": {
                        "transform": pose.admission.tangent.transform,
                        "perturbation_side": pose.admission.tangent.perturbation_side,
                        "order": pose.admission.tangent.order,
                    }
                    if pose.admission and pose.admission.tangent
                    else None,
                },
            }

        unavailable = {
            eid: {
                "entity_id": eid,
                "revision": int(u.revision),
                "source_id": u.source_id,
                "observation_id": u.observation_id,
                "sensor_clock_id": u.sensor_clock_id,
                "observation_ns": int(u.observation_ns),
                "reason": u.reason,
            }
            for eid, u in snap.unavailable_poses.items()
        }
        obs_ns = max((int(p.observation_ns) for p in snap.entity_poses.values()), default=last_obs_ns_val)
        return {
            "schema_version": int(snap.schema_version),
            "perception_owner": "evidencescene",
            "engine": "evidencescene.v4.SpatialStateRuntime",
            "evidence_source": ev_source,
            "cursor": self._cursor_dict(snap.cursor),
            "frame_id": str(snap.frame_id),
            "clock_id": clock_id_val,
            "observation_ns": int(obs_ns),
            "published_monotonic_ns": int(snap.published_monotonic_ns),
            "publication_clock_id": str(snap.publication_clock_id),
            "surfaces": surfaces,
            "entities": entities,
            "unavailable_poses": unavailable,
            "retired_entities": {k: int(v) for k, v in snap.retired_entities.items()},
            "selected_surface_target": self._serialize_selected_target(snap),
            "entity_lifecycles": {eid: rec.to_dict() for eid, rec in snap.entity_lifecycles.items()},
            "affordance_anchors": {aid: anc.to_dict() for aid, anc in snap.affordance_anchors.items()},
            "station_xyyaw": list(snap.station_xyyaw) if snap.station_xyyaw is not None else None,
            "robot_specs": deepcopy(dict(snap.robot_specs)),
            "robot_states": deepcopy(dict(snap.robot_states)),
            "entity_states_3d": {
                eid: (val.to_dict() if hasattr(val, "to_dict") else val)
                for eid, val in snap.entity_states_3d.items()
            },
            "relation_edges": [
                edge.to_dict() if hasattr(edge, "to_dict") else edge
                for edge in snap.relation_edges
            ],
            "entity_tracks_4d": {
                eid: (val.to_dict() if hasattr(val, "to_dict") else val)
                for eid, val in snap.entity_tracks_4d.items()
            },
            "clearance_field_ref": asdict(snap.clearance_field_ref) if snap.clearance_field_ref is not None else None,
            "vo_alignments": {
                cid: (val.to_dict() if hasattr(val, "to_dict") else val)
                for cid, val in snap.vo_alignments.items()
            },
            "cameras_used": list(cams_used),
            "cameras": deepcopy(cams_meta),
            "observability": deepcopy(rig_obs),
            "total_surfels": int(tot_surf),
            "corroborated_surfels": int(corr_surf),
            "corroborated_ratio": round(corr_surf / max(1, tot_surf), 3),
            "wall_ms": float(wall_ms_val),
        }


    def snapshot_dict(
        self,
        *,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return canonical Schema v2 SpatialSnapshot JSON (strictly additive superset of v1)."""
        with self._lock:
            head = self._store.snapshot()
            self._require_cursor(head, expected_cursor)
            if cursor is not None:
                q_cur = self._parse_cursor(cursor)
                if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                    raise RevisionConflict("Requested snapshot cursor belongs to a different or reset epoch", cursor=head.cursor)
                snap = self._store.snapshot_at(q_cur)
                if snap is None:
                    raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            else:
                snap = head
            meta = (
                dict(self._entity_measured_primitives),
                self._evidence_source,
                self._last_clock_id,
                self._last_obs_ns,
                list(self._last_cameras_used),
                list(self._last_cameras),
                dict(self._last_rig_observability),
                self._last_total_surfels,
                self._last_corroborated,
                self._last_wall_ms,
            )
        return self._serialize_snapshot_with_meta(snap, meta)


    def snapshot(self) -> SpatialSnapshot:
        """Read a committed snapshot, including its geometry, directly in process."""
        with self._lock:
            return self._store.snapshot()


    def snapshot_at(self, cursor: SceneCursor | Mapping[str, Any]) -> SpatialSnapshot:
        """Read a retained historical snapshot pinned to ``cursor``, failing closed if evicted."""
        with self._lock:
            head = self._store.snapshot()
            q_cur = self._parse_cursor(cursor)
            if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                raise RevisionConflict("Requested snapshot cursor belongs to a different or reset epoch", cursor=head.cursor)
            snap = self._store.snapshot_at(q_cur)
            if snap is None:
                raise RevisionConflict("Requested snapshot cursor has been evicted from SceneStore", cursor=head.cursor)
            return snap


    def surfels_payload(
        self,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return optional raw corroborated RGB-D surfels pinned to current cursor."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            if self._last_surfels is None:
                raw = getattr(self, "_last_surfels_raw", None)
                if raw is not None:
                    pts_s, rgb_s, cnt_s = raw
                    pts_r = np.round(pts_s, 4)
                    rgb_r = np.round(rgb_s, 3)
                    self._last_surfels = [
                        [x, y, z, r, g, b, count]
                        for (x, y, z), (r, g, b), count in zip(pts_r.tolist(), rgb_r.tolist(), cnt_s.tolist())
                    ]
                else:
                    self._last_surfels = []
            return {
                "cursor": self._cursor_dict(snap.cursor),
                "voxel_size_m": self._voxel_size_m,
                "total_surfels": int(self._last_total_surfels),
                "corroborated_surfels": int(self._last_corroborated),
                "surfels": [row.copy() for row in self._last_surfels],
            }


    def _serialize_change_batch(self, batch: Any, since_cursor: SceneCursor) -> dict[str, Any]:
        snap = batch.snapshot
        dynamic_events: list[dict[str, Any]] = []
        if not batch.resnapshot_required and snap.entity_tracks_4d:
            seen_ids: set[str] = set()
            for track in snap.entity_tracks_4d.values():
                for ev in getattr(track, "recent_events", ()):
                    ev_cur = getattr(ev, "cursor", None)
                    if (
                        ev_cur is not None
                        and ev_cur.scene_id == since_cursor.scene_id
                        and ev_cur.epoch == since_cursor.epoch
                        and ev_cur.revision > since_cursor.revision
                    ):
                        ev_id = str(getattr(ev, "event_id", ""))
                        if ev_id not in seen_ids:
                            seen_ids.add(ev_id)
                            dynamic_events.append(ev.to_dict() if hasattr(ev, "to_dict") else dict(ev))
        return {
            "cursor": self._cursor_dict(snap.cursor),
            "resnapshot_required": bool(batch.resnapshot_required),
            "changes": [
                {
                    "cursor": self._cursor_dict(c.cursor),
                    "kind": str(c.kind),
                    "subject_id": str(c.subject_id),
                    "cause": str(c.cause),
                }
                for c in batch.changes
            ],
            "dynamic_events": dynamic_events,
        }


    def changes_since(
        self,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        scene_id: str | None = None,
        epoch: int | None = None,
        revision: int | None = None,
    ) -> dict[str, Any]:
        """Query contiguous revision changes or signal `resnapshot_required`."""
        if cursor is not None:
            parsed = self._parse_cursor(cursor)
        elif scene_id is not None and epoch is not None and revision is not None:
            parsed = SceneCursor(str(scene_id), int(epoch), int(revision))
        else:
            raise ValueError("Provide cursor or (scene_id, epoch, revision)")
        batch = self._store.changes_since(parsed)
        return self._serialize_change_batch(batch, parsed)


    def wait_for_changes(
        self,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        scene_id: str | None = None,
        epoch: int | None = None,
        revision: int | None = None,
        timeout: float | None = 5.0,
        stop_event: Any = None,
    ) -> dict[str, Any]:
        """Block up to ``timeout`` seconds for the next committed revision or reset."""
        if cursor is not None:
            parsed = self._parse_cursor(cursor)
        elif scene_id is not None and epoch is not None and revision is not None:
            parsed = SceneCursor(str(scene_id), int(epoch), int(revision))
        else:
            raise ValueError("Provide cursor or (scene_id, epoch, revision)")
        batch = self._store.wait_for_changes(parsed, timeout=timeout, stop_event=stop_event)
        return self._serialize_change_batch(batch, parsed)


    @staticmethod
    def _point_jacobian_for_tangent(transform: np.ndarray, pt_local: np.ndarray, tangent: PoseTangent | None) -> np.ndarray:
        return (tangent or PoseTangent("entity_from_scene", "right")).point_jacobian(transform, pt_local)


    @classmethod
    def _build_task_jacobian(
        cls,
        transform: np.ndarray,
        task_mode: str,
        entity_point_m: Sequence[float] | None = None,
        tangent: PoseTangent | None = None,
    ) -> tuple[np.ndarray, list[float]]:
        mode = str(task_mode or "body_grasp").strip().lower()
        if mode == "handle_grasp":
            pt = np.array(entity_point_m if entity_point_m is not None else [0.028, 0.0, 0.0], dtype=float)
        else:
            pt = np.array(entity_point_m if entity_point_m is not None else [0.0, 0.0, 0.0], dtype=float)

        pt_jac = cls._point_jacobian_for_tangent(transform, pt, tangent)
        if mode in ("body_grasp", "handle_grasp"):
            if tangent is not None and tangent.transform == "scene_from_entity" and tangent.perturbation_side == "right":
                angular_rows = np.array(
                    [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                    dtype=float,
                )
            else:
                direction = transform[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=float)
                x, y, z = direction
                axis_rows = np.array([[0.0, -z, y, 0.0, 0.0, 0.0], [z, 0.0, -x, 0.0, 0.0, 0.0], [-y, x, 0.0, 0.0, 0.0, 0.0]])
                basis = np.eye(3)[int(np.argmin(np.abs(direction)))]
                first = np.cross(direction, basis)
                first /= np.linalg.norm(first)
                angular_rows = np.stack((first, np.cross(direction, first))) @ axis_rows
            rows = np.vstack([pt_jac, angular_rows])
        else:
            rows = pt_jac
        scene_pt = (transform[:3, :3] @ pt + transform[:3, 3]).tolist()
        return rows, [round(float(v), 5) for v in scene_pt]


    def assess_spatial_requirements(
        self,
        *,
        entity_id: str = "red_cylinder",
        task_mode: str = "body_grasp",
        reference_clock_id: str | None = None,
        reference_ns: int | None = None,
        max_age_ms: float = 2000.0,
        max_stddev_m: float | None = None,
        entity_point_m: Sequence[float] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate task-conditioned observability (ker(H) <= ker(J_task)) & freshness."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            clock_id = str(reference_clock_id or self._last_clock_id)
            ref_ns = int(self._last_obs_ns if reference_ns is None else reference_ns)
            max_age_ns = max(0, round(float(max_age_ms) * 1e6))
            mode = str(task_mode).strip().lower()
            if mode not in ("body_grasp", "handle_grasp", "inspect_point", "selected_point"):
                raise ValueError(f"Unsupported spatial task mode: {task_mode!r}")

            if mode == "selected_point":
                if snap.selected_point is None:
                    return {
                        "status": "unknown",
                        "detail": "No operator surface target selected yet; call select_surface_target first.",
                        "cursor": self._cursor_dict(snap.cursor),
                    }
                limits = [float(max_stddev_m)] * 3 if max_stddev_m is not None else None
                assessment = snap.assess_selected_point(
                    reference_ns=ref_ns,
                    reference_clock_id=clock_id,
                    maximum_age_ns=max_age_ns,
                    maximum_model_stddev=limits,
                )
                if assessment is None:
                    eid = snap.selected_point.entity_id
                    unavailable = snap.unavailable_poses.get(eid)
                    return {
                        "status": "unavailable_evidence", "entity_id": eid,
                        "cursor": self._cursor_dict(snap.cursor), "scene_point_m": None,
                        "detail": unavailable.reason if unavailable is not None else "entity_absent",
                    }
                sel_tgt = snap.selected_surface_target()
                scene_pt = [round(float(v), 5) for v in sel_tgt.scene_point_m] if sel_tgt and sel_tgt.scene_point_m else None
                resolved_entity = snap.selected_point.entity_id
                resolved_pt = list(snap.selected_point.entity_point_m)
            else:
                if entity_id not in snap.entity_poses:
                    unavail = snap.unavailable_poses.get(entity_id)
                    return {
                        "status": "unknown" if unavail is None else "unavailable_evidence",
                        "entity_id": entity_id,
                        "detail": unavail.reason if unavail is not None else f"Entity {entity_id!r} not in committed snapshot",
                        "cursor": self._cursor_dict(snap.cursor),
                    }
                pose = snap.entity_poses[entity_id]
                pose_tangent = (
                    pose.admission.tangent
                    if pose.admission and pose.admission.tangent
                    else PoseTangent("entity_from_scene", "right")
                )
                rows, scene_pt = self._build_task_jacobian(pose.scene_from_entity, mode, entity_point_m, tangent=pose_tangent)
                limits = [float(max_stddev_m)] * len(rows) if max_stddev_m is not None else None
                assessment = snap.assess_spatial_requirements(
                    entity_id,
                    rows,
                    reference_ns=ref_ns,
                    reference_clock_id=clock_id,
                    maximum_age_ns=max_age_ns,
                    maximum_model_stddev=limits,
                    required_tangent=pose_tangent,
                )
                resolved_entity = entity_id
                resolved_pt = (
                    list(entity_point_m)
                    if entity_point_m is not None
                    else ([0.028, 0.0, 0.0] if mode == "handle_grasp" else [0.0, 0.0, 0.0])
                )

            self._assessment_sequence += 1
            aid = f"assess-{snap.cursor.scene_id}-{snap.cursor.epoch}-{snap.cursor.revision}-{self._assessment_sequence}"
            self._pinned_assessments[aid] = {
                "assessment": assessment,
                "snapshot": snap,
                "entity_id": resolved_entity,
                "task_mode": mode,
                "entity_point_m": resolved_pt,
            }
            obs_eval = assessment.evidence.assessment
            return {
                "assessment_id": aid,
                "entity_id": resolved_entity,
                "task_mode": mode,
                "status": str(assessment.status),
                "cursor": self._cursor_dict(snap.cursor),
                "pose_revision": int(assessment.evidence.pose_revision),
                "freshness": {
                    "status": assessment.freshness.status,
                    "reason": assessment.freshness.reason,
                    "age_ms": round(assessment.freshness.age_ns / 1e6, 2) if assessment.freshness.age_ns is not None else None,
                },
                "observability": {
                    "status": "sufficient" if assessment.status == "satisfied" else ("insufficient" if assessment.status == "unsatisfied" else "unknown"),
                    "rank": int(obs_eval.pose_rank) if obs_eval is not None else None,
                    "status_by_row": list(obs_eval.status_by_row) if obs_eval is not None else [],
                    "model_stddev_by_row": [
                        round(float(v), 6) if v is not None else None
                        for v in (obs_eval.model_stddev_by_row if obs_eval is not None else ())
                    ],
                },
                "missing_evidence": list(assessment.missing_evidence),
                "scene_point_m": scene_pt if assessment.status == "satisfied" else None,
                "detail": f"task_mode={mode}, status={assessment.status}, missing={list(assessment.missing_evidence)}",
            }


    def release_assessment(self, assessment_id: str) -> bool:
        """Release a completed or superseded plan's pinned snapshot."""
        with self._lock:
            return self._pinned_assessments.pop(assessment_id, None) is not None


    def revalidate_spatial_requirements(
        self,
        assessment_id: str,
        *,
        reference_clock_id: str | None = None,
        reference_ns: int | None = None,
    ) -> dict[str, Any]:
        """Revalidate a pinned assessment against the current committed SceneStore snapshot."""
        with self._lock:
            rec = self._pinned_assessments.get(str(assessment_id or ""))
            if rec is None:
                return {
                    "decision": "invalidate_plan",
                    "status": "unknown",
                    "reason": "unknown_assessment_id",
                    "resnapshot_required": True,
                    "detail": f"Assessment {assessment_id!r} was cleared (e.g. after epoch reset) or does not exist.",
                }
            prev = rec["assessment"]
            snap = self._store.snapshot()
            clock_id = str(reference_clock_id or self._last_clock_id)
            ref_ns = int(self._last_obs_ns if reference_ns is None else reference_ns)
            check = snap.revalidate_spatial_requirements(prev, reference_clock_id=clock_id, reference_ns=ref_ns)
            scene_pt = None
            if check.status == "satisfied":
                decision = "target_available"
                pose = snap.entity_poses[prev.evidence.entity_id]
                pt = np.asarray(rec["entity_point_m"], dtype=float)
                scene_pt = [round(float(v), 5) for v in (pose.scene_from_entity[:3, :3] @ pt + pose.scene_from_entity[:3, 3]).tolist()]
            elif check.reason in ("task_requires_new_linearization", "scene_scope_changed", "entity_retired", "surface_selection_changed"):
                decision = "invalidate_plan"
            else:
                decision = "hold"
            resnap = check.reason in ("scene_scope_changed",)
            return {
                "assessment_id": assessment_id,
                "decision": decision,
                "status": str(check.status),
                "reason": str(check.reason),
                "resnapshot_required": resnap,
                "planned_cursor": self._cursor_dict(prev.evidence.cursor),
                "cursor": self._cursor_dict(check.cursor),
                "scene_point_m": scene_pt,
                "missing_evidence": list(check.assessment.missing_evidence) if check.assessment is not None else [check.reason],
                "detail": f"decision={decision}, reason={check.reason}, status={check.status}",
            }


    def evaluate_viewpoints(
        self,
        assessment_id: str,
        *,
        candidates_xyz_m: Sequence[Sequence[float]] | None = None,
        reference_xyz_m: Sequence[float] | None = None,
        clamp_fn: Callable[[float, float, float], tuple[float, float, float]] | None = None,
    ) -> dict[str, Any]:
        """Active perception forecast via EvidenceScene v3 `evaluate_observation` (H + B^T B)."""
        with self._lock:
            rec = self._pinned_assessments.get(str(assessment_id or ""))
            if rec is None:
                return {"status": "unknown", "reason": "unknown_assessment_id", "selected_candidate": None}
            req = rec["assessment"]
            snap = rec["snapshot"]
            eid = rec["entity_id"]
            if eid not in snap.entity_poses:
                return {"status": "unknown", "reason": "entity_absent", "selected_candidate": None}
            pose = snap.entity_poses[eid]
            ent_xyz = pose.scene_from_entity[:3, 3]
            ref_xyz = np.asarray(reference_xyz_m, dtype=float) if reference_xyz_m is not None else ent_xyz + np.array([-0.08, 0.0, 0.18])

            if candidates_xyz_m:
                raw_cands = [(f"view_cand_{i}", tuple(float(v) for v in xyz[:3])) for i, xyz in enumerate(candidates_xyz_m)]
            else:
                raw_cands = [
                    ("view_left_closeup", (float(ent_xyz[0] - 0.04), float(ent_xyz[1] + 0.09), float(ent_xyz[2] + 0.12))),
                    ("view_right_closeup", (float(ent_xyz[0] - 0.04), float(ent_xyz[1] - 0.09), float(ent_xyz[2] + 0.12))),
                    ("view_top_closeup", (float(ent_xyz[0] - 0.02), float(ent_xyz[1]), float(ent_xyz[2] + 0.16))),
                ]

            tangent = (
                pose.admission.tangent
                if pose.admission and pose.admission.tangent
                else PoseTangent("entity_from_scene", "right")
            )
            target_local = np.asarray(rec["entity_point_m"], dtype=float)
            J_feat = self._point_jacobian_for_tangent(pose.scene_from_entity, target_local, tangent)
            evaluated: list[dict[str, Any]] = []
            eligible: list[tuple[float, str, list[float]]] = []

            for cid, raw_xyz in raw_cands:
                cx, cy, cz = clamp_fn(*raw_xyz) if clamp_fn is not None else raw_xyz
                cand_xyz = np.array([cx, cy, cz], dtype=float)
                dist_to_obj = max(0.08, float(np.linalg.norm(cand_xyz - ent_xyz)))
                motion_m = float(np.linalg.norm(cand_xyz - ref_xyz))
                sigma_m = 0.003 * (dist_to_obj / 0.15)
                horiz_offset = float(np.hypot(cand_xyz[0] - ent_xyz[0], cand_xyz[1] - ent_xyz[1]))
                if horiz_offset < 0.045:
                    B = np.vstack([J_feat[2:3] / sigma_m, J_feat[0:2] / (sigma_m * 1.6)])
                else:
                    B = J_feat / sigma_m

                fc = snap.evaluate_observation(req, candidate_id=cid, tangent=tangent, whitened_pose_jacobian=B)
                pred = fc.predicted
                unmet: list[int] = []
                if pred is not None:
                    limits = req.maximum_model_stddev
                    for i, st in enumerate(pred.status_by_row):
                        dev = pred.model_stddev_by_row[i]
                        if st != "observable" or (limits is not None and (dev is None or dev > limits[i])):
                            unmet.append(i)
                meets = pred is not None and not unmet and req.freshness.status == "fresh"
                if meets:
                    eligible.append((motion_m, cid, [round(cx, 4), round(cy, 4), round(cz, 4)]))
                evaluated.append(
                    {
                        "candidate_id": cid,
                        "ee_xyz_m": [round(cx, 4), round(cy, 4), round(cz, 4)],
                        "estimated_motion_m": round(motion_m, 4),
                        "standoff_m": round(dist_to_obj, 4),
                        "forecast_reason": fc.reason,
                        "predicted_rank": int(pred.pose_rank) if pred is not None else None,
                        "predicted_status_by_row": list(pred.status_by_row) if pred is not None else [],
                        "unmet_task_rows": unmet if pred is not None else None,
                        "predicted_to_meet_requirements": meets,
                    }
                )

            selected_id = None
            selected_xyz = None
            if req.status == "satisfied":
                reason = "already_satisfied"
            elif eligible:
                _, selected_id, selected_xyz = min(eligible, key=lambda x: x[0])
                reason = "least_motion_wrist_viewpoint_meeting_requirements"
            else:
                reason = "no_single_candidate_meets_requirements"

            return {
                "assessment_id": assessment_id,
                "cursor": self._cursor_dict(snap.cursor),
                "current_status": str(req.status),
                "selected_candidate": selected_id,
                "recommended_ee_xyz_m": selected_xyz,
                "reason": reason,
                "candidates": evaluated,
            }


    def select_surface_target(
        self,
        *,
        entity_id: str = "auto",
        point_index: int | None = None,
        target_xyz_m: Sequence[float] | None = None,
        reviewer_id: str = "operator",
        reason: str = "human_surface_selection",
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Commit a measured vertex. Coordinate picks must fall within 28 mm of a sample."""
        with self._lock:
            snap = self._store.snapshot()
            self._require_cursor(snap, expected_cursor)
            if target_xyz_m is not None:
                xyz = np.asarray(target_xyz_m, dtype=float)
                if xyz.shape != (3,) or not np.isfinite(xyz).all():
                    raise ValueError("A scene target must have three finite coordinates")
            eid = str(entity_id or "fixed_tabletop")
            if eid == "auto" and target_xyz_m is not None and len(target_xyz_m) >= 3:
                tgt = np.asarray([float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])], dtype=float)
                best_eid, best_dist = "fixed_tabletop", 1e9
                dynamic_ids = [k for k in snap.entity_poses.keys() if k != "fixed_tabletop"]
                for cand_eid in [*dynamic_ids, "fixed_tabletop"]:
                    cand_pose = snap.entity_poses.get(cand_eid)
                    if cand_pose is None or cand_pose.geometry is None or not len(cand_pose.geometry.points_m):
                        continue
                    pts_sc = cand_pose.surface_points_in_scene()
                    if pts_sc is None or not len(pts_sc):
                        continue
                    dmin = float(np.linalg.norm(pts_sc - tgt[None, :], axis=1).min())
                    if cand_eid != "fixed_tabletop" and dmin <= 0.028:
                        best_eid, best_dist = cand_eid, dmin
                        break
                    if dmin < best_dist:
                        best_eid, best_dist = cand_eid, dmin
                eid = best_eid

            pose = snap.entity_poses.get(eid)
            if pose is None or pose.geometry is None or not len(pose.geometry.points_m):
                return {"ok": False, "status": "missing_object", "detail": f"Entity {eid!r} has no measured surface points"}

            point_count = len(pose.geometry.points_m)
            if point_index is not None:
                if expected_cursor is not None and (type(point_index) is not int or not 0 <= point_index < point_count):
                    raise ValueError("Point index must identify a vertex in the viewed geometry")
                idx = max(0, min(point_count - 1, int(point_index)))
            elif target_xyz_m is not None and len(target_xyz_m) >= 3:
                tgt = np.asarray([float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])], dtype=float)
                distances = np.linalg.norm(pose.surface_points_in_scene() - tgt, axis=1)
                idx = int(distances.argmin())
                if distances[idx] > 0.028:
                    return {"ok": False, "status": "no_measured_hit", "cursor": self._cursor_dict(snap.cursor),
                            "distance_m": float(distances[idx]), "max_distance_m": 0.028}
            else:
                idx = point_count // 2

            new_snap = self._store.select_surface_point(
                snap.cursor,
                eid,
                idx,
                reviewer_id=str(reviewer_id or "operator"),
                reason=str(reason or "human_surface_selection"),
            )
            return {
                "ok": True,
                "status": "selected",
                "cursor": self._cursor_dict(new_snap.cursor),
                "selected_surface_target": self._serialize_selected_target(new_snap),
            }


    def _parse_cursor(self, raw: SceneCursor | Mapping[str, Any]) -> SceneCursor:
        return SceneCursor.from_any(raw, default_scene_id=getattr(self, "scene_id", None))

