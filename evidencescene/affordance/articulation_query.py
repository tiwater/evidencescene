"""Read-only unified articulation query supporting both registered fixtures and stateless 3D measurement."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.affordance.articulation import (
    _extract_angular_modes,
    _fit_revolute_panel_tangent_xy,
    _mask_points_in_capsules_local,
)
from evidencescene.spatial_relations import ReobservationHint
from evidencescene.spatial_state import SceneCursor


def _unit_vec3(raw: Sequence[float] | np.ndarray | None, default: tuple[float, float, float]) -> np.ndarray:
    if raw is None:
        v = np.asarray(default, dtype=np.float64).reshape(3)
    else:
        v = np.asarray(raw, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n <= 1e-6:
        v = np.asarray(default, dtype=np.float64).reshape(3)
        n = max(1e-9, float(np.linalg.norm(v)))
    return v / n


def _round_vec3(v: Sequence[float] | np.ndarray | None, digits: int = 6) -> list[float] | None:
    if v is None:
        return None
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(arr)):
        return None
    return [round(float(arr[0]), digits), round(float(arr[1]), digits), round(float(arr[2]), digits)]


def _obb_camera_facing_face_and_normal(
    obb: Any,
    cam_pos: np.ndarray | None,
    *,
    axis_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(contact_xyz, outward_pull_dir)`` for a rigid 3D OBB."""
    c = np.asarray(obb.center_array(), dtype=np.float64).reshape(3)
    ext = np.asarray(obb.extents_array(), dtype=np.float64).reshape(3)
    rot = np.asarray(obb.rotation_matrix(), dtype=np.float64).reshape(3, 3)

    if axis_hint is not None:
        # Preserve caller's explicit signed axis direction (never flip caller's signed pull axis!)
        pull = _unit_vec3(axis_hint, (1.0, 0.0, 0.0))
    else:
        # Choose horizontal face normal aligned with the camera (preferring thinner horizontal face = door/drawer front)
        cand_axes: list[tuple[float, np.ndarray]] = []
        for j in range(3):
            col = rot[:, j].astype(np.float64)
            col_h = np.array([col[0], col[1], 0.0], dtype=np.float64)
            nh = float(np.linalg.norm(col_h))
            if nh < 0.35:
                continue
            u_h = col_h / nh
            if cam_pos is not None and float(np.dot(u_h, cam_pos - c)) < 0.0:
                u_h = -u_h
            align = float(np.dot(u_h, _unit_vec3(cam_pos - c, (1.0, 0.0, 0.0)))) if cam_pos is not None else 0.5
            # Prefer camera-facing thin face (high alignment, small extent along pull normal)
            score = align - 0.8 * float(ext[j])
            cand_axes.append((score, u_h))
        if cand_axes:
            cand_axes.sort(key=lambda item: item[0], reverse=True)
            pull = cand_axes[0][1]
        elif cam_pos is not None:
            to_cam = np.array([cam_pos[0] - c[0], cam_pos[1] - c[1], 0.0], dtype=np.float64)
            pull = _unit_vec3(to_cam, (1.0, 0.0, 0.0))
        else:
            pull = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    half_proj = float(np.sum(np.abs((rot.T @ pull) * (0.5 * ext))))
    contact = c + half_proj * pull
    return contact, pull


def run_unified_articulation_query(
    self: Any,
    fixture_id: str,
    *,
    kind: str = "auto",
    hinge_xyz_m: Sequence[float] | None = None,
    axis_xyz: Sequence[float] | None = None,
    before_cursor: SceneCursor | None = None,
    cursor: SceneCursor | None = None,
    decision_ns: int | None = None,
    decision_clock_id: str | None = None,
    maximum_age_ns: int | None = None,
    closed_threshold_rad: float = 0.14,
    open_threshold_rad: float = 0.45,
    max_opening_angle_rad: float = 2.4,
    closed_threshold_m: float = 0.025,
    open_threshold_m: float = 0.080,
    max_travel_m: float = 0.45,
    camera_ids: Sequence[str] | None = None,
    publish_anchors: bool = False,
    reanchor_hinge_xyz_m: Sequence[float] | None = None,
    reanchor_panel_xyz_m: Sequence[float] | None = None,
    reanchor_panel_pixel_uv: tuple[int, int] | None = None,
    reanchor_camera_id: str | None = None,
    reanchor_closed_panel_normal_xyz: Sequence[float] | None = None,
    robot_link_capsules_world: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Read-only unified articulation query for revolute doors/lids and prismatic drawers/sliders.

    1. If ``fixture_id`` was previously registered as a revolute or prismatic fixture, delegates
       to ``assess_revolute_articulation`` / ``assess_prismatic_articulation`` and wraps into the
       unified schema with 3D ``contact_xyz_m`` and ``pull_direction_xyz``.
    2. Otherwise runs completely read-only (zero write-plane calls) from ``entity_states_3d``
       (plus optional ``before_cursor``, ``hinge_xyz_m``, and ``axis_xyz`` hints), returning
       calibrated 3D ``contact_xyz_m``, ``pull_direction_xyz``, ``approach_xyz_m``, and measured
       ``opening_angle_rad`` / ``extension_m`` whenever a reference baseline (``before_cursor``)
       is supplied (failing closed with ``decision="unknown"`` when no baseline exists).
    """
    fid = str(fixture_id)
    req_kind = str(kind or "auto").strip().lower()
    if req_kind not in ("auto", "revolute", "prismatic"):
        raise ValueError(f"Unsupported articulation kind {kind!r}; expected 'auto', 'revolute', or 'prismatic'")

    # Resolve pinned observation snapshot FIRST so fixture lookup is strictly revision-isolated!
    rec = self.evaluator._resolve_record(cursor)
    snap_q = rec.snapshot if rec is not None else (
        self.evaluator.store.snapshot_at(self.evaluator._coerce_cursor(cursor))
        if cursor is not None
        else self.evaluator.store.snapshot()
    )
    rev_baselines = snap_q.revolute_baselines if snap_q is not None else {}
    pri_baselines = snap_q.prismatic_baselines if snap_q is not None else {}

    # 1. Fast path: delegate to registered revolute/prismatic fixture baselines present at this snapshot
    if req_kind in ("auto", "revolute") and fid in rev_baselines:
        rv = self.assess_revolute_articulation(
            fid,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            closed_threshold_rad=closed_threshold_rad,
            open_threshold_rad=open_threshold_rad,
            max_opening_angle_rad=max_opening_angle_rad,
            camera_ids=camera_ids,
            publish_anchors=publish_anchors,
            reanchor_hinge_xyz_m=reanchor_hinge_xyz_m,
            reanchor_panel_xyz_m=reanchor_panel_xyz_m,
            reanchor_panel_pixel_uv=reanchor_panel_pixel_uv,
            reanchor_camera_id=reanchor_camera_id,
            reanchor_closed_panel_normal_xyz=reanchor_closed_panel_normal_xyz,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        raw_axis = (0.0, 0.0, 1.0)
        if axis_xyz is not None:
            raw_axis = tuple(float(v) for v in _unit_vec3(axis_xyz, (0.0, 0.0, 1.0)))
        else:
            base_rec = rev_baselines.get(fid)
            if base_rec is not None and str(base_rec[2]).lower() != "z":
                raw_axis = (1.0, 0.0, 0.0)
        pull_dir: list[float] | None = None
        if rv.swing_approach_xyz_m is not None and rv.panel_point_xyz_m is not None:
            d = np.asarray(rv.swing_approach_xyz_m, dtype=np.float64) - np.asarray(rv.panel_point_xyz_m, dtype=np.float64)
            if float(np.linalg.norm(d)) > 1e-6:
                pull_dir = _round_vec3(d / float(np.linalg.norm(d)))
        elif rv.hinge_xyz_m is not None and rv.panel_point_xyz_m is not None:
            ax_u = _unit_vec3(raw_axis, (0.0, 0.0, 1.0))
            r_vec = np.asarray(rv.panel_point_xyz_m, dtype=np.float64) - np.asarray(rv.hinge_xyz_m, dtype=np.float64)
            t_vec = np.cross(ax_u, r_vec)
            if float(np.linalg.norm(t_vec)) > 1e-6:
                pull_dir = _round_vec3(t_vec / float(np.linalg.norm(t_vec)))
        return {
            "status": rv.decision,
            "fixture_id": fid,
            "kind": "revolute",
            "state": rv.decision,
            "opening_angle_rad": round(float(rv.opening_angle_rad), 6) if rv.opening_angle_rad is not None else None,
            "extension_m": None,
            "hinge_xyz_m": _round_vec3(rv.hinge_xyz_m),
            "axis_xyz": _round_vec3(raw_axis),
            "contact_xyz_m": _round_vec3(rv.panel_point_xyz_m),
            "pull_direction_xyz": pull_dir,
            "approach_xyz_m": _round_vec3(rv.swing_approach_xyz_m),
            "registered": True,
            "cursor": rv.scene_cursor.to_dict(),
            "freshness_status": rv.freshness_status,
            "reason": rv.reason,
            "missing_evidence": list(rv.missing_evidence),
            "reobservation_hint": (
                rv.reobservation_hint.to_dict()
                if rv.reobservation_hint is not None and hasattr(rv.reobservation_hint, "to_dict")
                else (asdict(rv.reobservation_hint) if is_dataclass(rv.reobservation_hint) else rv.reobservation_hint)
            ),
            "metrics": dict(rv.metrics),
        }

    if req_kind in ("auto", "prismatic") and fid in pri_baselines:
        pv = self.assess_prismatic_articulation(
            fid,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            closed_threshold_m=closed_threshold_m,
            open_threshold_m=open_threshold_m,
            max_travel_m=max_travel_m,
            camera_ids=camera_ids,
            publish_anchors=publish_anchors,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        p_dir = [round(float(pv.pull_normal_xy[0]), 6), round(float(pv.pull_normal_xy[1]), 6), 0.0] if pv.pull_normal_xy is not None else None
        return {
            "status": pv.decision,
            "fixture_id": fid,
            "kind": "prismatic",
            "state": pv.decision,
            "opening_angle_rad": None,
            "extension_m": round(float(pv.extension_m), 6) if pv.extension_m is not None else None,
            "hinge_xyz_m": None,
            "axis_xyz": p_dir,
            "contact_xyz_m": _round_vec3(pv.front_face_xyz_m),
            "pull_direction_xyz": p_dir,
            "approach_xyz_m": _round_vec3(pv.pull_approach_xyz_m),
            "registered": True,
            "cursor": pv.scene_cursor.to_dict(),
            "freshness_status": pv.freshness_status,
            "reason": pv.reason,
            "missing_evidence": list(pv.missing_evidence),
            "reobservation_hint": (
                pv.reobservation_hint.to_dict()
                if pv.reobservation_hint is not None and hasattr(pv.reobservation_hint, "to_dict")
                else (asdict(pv.reobservation_hint) if is_dataclass(pv.reobservation_hint) else pv.reobservation_hint)
            ),
            "metrics": dict(pv.metrics),
        }

    # 2. Stateless read-only measurement from entity_states_3d (+ optional before_cursor / hinge_xyz_m / axis_xyz)
    if rec is None:
        cur = self.evaluator.store.snapshot().cursor
        return {
            "status": "unavailable",
            "fixture_id": fid,
            "kind": req_kind if req_kind != "auto" else "unknown",
            "state": "unavailable",
            "opening_angle_rad": None,
            "extension_m": None,
            "hinge_xyz_m": _round_vec3(hinge_xyz_m),
            "axis_xyz": _round_vec3(_unit_vec3(axis_xyz, (0.0, 0.0, 1.0))) if axis_xyz is not None else None,
            "contact_xyz_m": None,
            "pull_direction_xyz": None,
            "approach_xyz_m": None,
            "registered": False,
            "cursor": cur.to_dict(),
            "freshness_status": "unknown",
            "reason": "no_published_scene_revision",
            "missing_evidence": ["scene_observation"],
            "reobservation_hint": None,
            "metrics": {},
        }

    active_cams = self.evaluator._active_camera_ids_for_record(
        rec,
        camera_ids=camera_ids,
        prefer_current_station=True,
    )
    fresh_status, fresh_missing, fresh_metrics = self.evaluator._check_freshness(
        rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
    )
    if fresh_status != "fresh":
        return {
            "status": "unknown",
            "fixture_id": fid,
            "kind": req_kind if req_kind != "auto" else "unknown",
            "state": "unknown",
            "opening_angle_rad": None,
            "extension_m": None,
            "hinge_xyz_m": _round_vec3(hinge_xyz_m),
            "axis_xyz": _round_vec3(_unit_vec3(axis_xyz, (0.0, 0.0, 1.0))) if axis_xyz is not None else None,
            "contact_xyz_m": None,
            "pull_direction_xyz": None,
            "approach_xyz_m": None,
            "registered": False,
            "cursor": rec.cursor.to_dict(),
            "freshness_status": fresh_status,
            "reason": "observation_not_fresh_for_articulation_query",
            "missing_evidence": list(fresh_missing),
            "reobservation_hint": asdict(
                ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=fid,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Acquire a fresh calibrated observation before querying articulation state.",
                )
            ),
            "metrics": dict(fresh_metrics),
        }

    self.evaluator._verify_registered_depths(rec, active_cams)
    snap_cur = rec.snapshot
    st_cur = (getattr(snap_cur, "entity_states_3d", None) or {}).get(fid)
    bound_ent = snap_cur.bound_entities.get(fid)

    rec_bef = self.evaluator._resolve_record(before_cursor) if before_cursor is not None else None
    snap_bef = rec_bef.snapshot if rec_bef is not None else (
        self.evaluator.store.snapshot_at(before_cursor) if before_cursor is not None else None
    )
    st_bef = (getattr(snap_bef, "entity_states_3d", None) or {}).get(fid) if snap_bef is not None else None

    if st_cur is None and bound_ent is None and hinge_xyz_m is None:
        return {
            "status": "unavailable",
            "fixture_id": fid,
            "kind": req_kind if req_kind != "auto" else "unknown",
            "state": "unavailable",
            "opening_angle_rad": None,
            "extension_m": None,
            "hinge_xyz_m": None,
            "axis_xyz": _round_vec3(_unit_vec3(axis_xyz, (0.0, 0.0, 1.0))) if axis_xyz is not None else None,
            "contact_xyz_m": None,
            "pull_direction_xyz": None,
            "approach_xyz_m": None,
            "registered": False,
            "cursor": rec.cursor.to_dict(),
            "freshness_status": fresh_status,
            "reason": f"articulated_entity_or_fixture_not_found:{fid}",
            "missing_evidence": [f"entity_state_or_fixture:{fid}"],
            "reobservation_hint": None,
            "metrics": dict(fresh_metrics),
        }

    # Fail closed if the target entity is currently occluded / out_of_fov / unknown in the snapshot!
    st_cur_vis = getattr(st_cur, "visibility", "verified") if st_cur is not None else None
    if st_cur is not None and st_cur_vis not in ("verified", "partial"):
        c_hint = (
            tuple(float(v) for v in st_cur.obb.center_xyz_m)
            if getattr(st_cur, "obb", None) is not None
            else None
        )
        return {
            "status": "unknown",
            "fixture_id": fid,
            "kind": req_kind if req_kind != "auto" else "unknown",
            "state": "unknown",
            "opening_angle_rad": None,
            "extension_m": None,
            "hinge_xyz_m": _round_vec3(hinge_xyz_m),
            "axis_xyz": _round_vec3(_unit_vec3(axis_xyz, (0.0, 0.0, 1.0))) if axis_xyz is not None else None,
            "contact_xyz_m": None,
            "pull_direction_xyz": None,
            "approach_xyz_m": None,
            "registered": False,
            "cursor": rec.cursor.to_dict(),
            "freshness_status": fresh_status,
            "reason": f"articulated_entity_{st_cur_vis}_requires_reobservation",
            "missing_evidence": [f"unoccluded_entity_surface:{fid}"],
            "reobservation_hint": asdict(
                ReobservationHint(
                    missing_evidence=(f"unoccluded_entity_surface:{fid}",),
                    target_entity_id=fid,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(c_hint[0], c_hint[1], c_hint[2] + 0.25) if c_hint is not None else None,
                    reason=f"Target articulated entity '{fid}' is currently {st_cur_vis}; acquire an unoccluded view.",
                )
            ),
            "metrics": {**fresh_metrics, "entity_visibility": st_cur_vis},
        }

    prim_cam = active_cams[0] if active_cams else None
    cam_pos = np.asarray(rec.views[prim_cam].camera_position_m, dtype=np.float64).reshape(3) if prim_cam is not None else None

    c_cur: np.ndarray | None = None
    rot_cur: np.ndarray | None = None
    ext_cur: np.ndarray | None = None
    if st_cur is not None and getattr(st_cur, "obb", None) is not None:
        c_cur = np.asarray(st_cur.obb.center_array(), dtype=np.float64).reshape(3)
        rot_cur = np.asarray(st_cur.obb.rotation_matrix(), dtype=np.float64).reshape(3, 3)
        ext_cur = np.asarray(st_cur.obb.extents_array(), dtype=np.float64).reshape(3)
    elif bound_ent is not None:
        c_cur = np.asarray(bound_ent.world_xyz_m, dtype=np.float64).reshape(3)

    c_bef: np.ndarray | None = None
    rot_bef: np.ndarray | None = None
    ext_bef: np.ndarray | None = None
    st_bef_vis = getattr(st_bef, "visibility", "verified") if st_bef is not None else None
    if st_bef is not None and st_bef_vis in ("verified", "partial") and getattr(st_bef, "obb", None) is not None:
        c_bef = np.asarray(st_bef.obb.center_array(), dtype=np.float64).reshape(3)
        rot_bef = np.asarray(st_bef.obb.rotation_matrix(), dtype=np.float64).reshape(3, 3)
        ext_bef = np.asarray(st_bef.obb.extents_array(), dtype=np.float64).reshape(3)

    # Resolve articulation kind ("revolute" vs "prismatic") from hints & observed rigid motion
    d_rot_rad: float | None = None
    if rot_cur is not None and rot_bef is not None:
        r_rel = rot_cur @ rot_bef.T
        tr_val = float(np.clip(0.5 * (float(np.trace(r_rel)) - 1.0), -1.0, 1.0))
        d_rot_rad = float(math.acos(tr_val))

    if req_kind != "auto":
        resolved_kind = req_kind
    elif hinge_xyz_m is not None:
        resolved_kind = "revolute"
    elif d_rot_rad is not None and d_rot_rad >= 0.12:
        resolved_kind = "revolute"
    elif axis_xyz is not None and abs(float(_unit_vec3(axis_xyz, (0.0, 0.0, 1.0))[2])) >= 0.70:
        resolved_kind = "revolute"
    else:
        resolved_kind = "prismatic"

    if resolved_kind == "revolute":
        ax = _unit_vec3(axis_xyz, (0.0, 0.0, 1.0))
        h_pt: np.ndarray | None = np.asarray(hinge_xyz_m, dtype=np.float64).reshape(3) if hinge_xyz_m is not None else None
        contact_pt: np.ndarray | None = c_cur.copy() if c_cur is not None else None
        if st_cur is not None and getattr(st_cur, "obb", None) is not None:
            contact_pt, _ = _obb_camera_facing_face_and_normal(st_cur.obb, cam_pos)

        # Infer hinge edge from OBB if caller omitted hinge_xyz_m (prefer stationary endpoint across before -> cur!)
        if h_pt is None and c_cur is not None and rot_cur is not None and ext_cur is not None:
            # Pick longest OBB axis orthogonal to rotation axis `ax`
            best_j = 0
            best_span = -1.0
            for j in range(3):
                col = rot_cur[:, j]
                orth = float(np.linalg.norm(col - float(np.dot(col, ax)) * ax))
                span_j = orth * float(ext_cur[j])
                if span_j > best_span:
                    best_span = span_j
                    best_j = j
            end_neg = c_cur - 0.5 * float(ext_cur[best_j]) * rot_cur[:, best_j]
            end_pos = c_cur + 0.5 * float(ext_cur[best_j]) * rot_cur[:, best_j]
            if c_bef is not None and rot_bef is not None and ext_bef is not None:
                best_jb = max(
                    range(3),
                    key=lambda j: float(np.linalg.norm(rot_bef[:, j] - float(np.dot(rot_bef[:, j], ax)) * ax)) * float(ext_bef[j]),
                )
                b_neg = c_bef - 0.5 * float(ext_bef[best_jb]) * rot_bef[:, best_jb]
                b_pos = c_bef + 0.5 * float(ext_bef[best_jb]) * rot_bef[:, best_jb]
                d_neg = min(float(np.linalg.norm(end_neg - b_neg)), float(np.linalg.norm(end_neg - b_pos)))
                d_pos = min(float(np.linalg.norm(end_pos - b_neg)), float(np.linalg.norm(end_pos - b_pos)))
                h_pt = end_neg if d_neg <= d_pos else end_pos
            else:
                h_pt = end_neg

        pull_vec: np.ndarray | None = None
        if h_pt is not None and c_cur is not None:
            r_cur = c_cur - h_pt
            r_cur_p = r_cur - float(np.dot(r_cur, ax)) * ax
            if float(np.linalg.norm(r_cur_p)) > 1e-4:
                t_vec = np.cross(ax, r_cur_p)
                tn = float(np.linalg.norm(t_vec))
                if tn > 1e-6:
                    pull_vec = t_vec / tn
                    if cam_pos is not None and float(np.dot(pull_vec, cam_pos - c_cur)) < 0.0:
                        pull_vec = -pull_vec
        if pull_vec is None and st_cur is not None and getattr(st_cur, "obb", None) is not None:
            _, pull_vec = _obb_camera_facing_face_and_normal(st_cur.obb, cam_pos)

        opening_angle: float | None = None
        method = "stateless_single_frame"
        if h_pt is not None and c_cur is not None and c_bef is not None:
            r_b = c_bef - h_pt
            r_b_p = r_b - float(np.dot(r_b, ax)) * ax
            r_c = c_cur - h_pt
            r_c_p = r_c - float(np.dot(r_c, ax)) * ax
            nb, nc = float(np.linalg.norm(r_b_p)), float(np.linalg.norm(r_c_p))
            if nb > 0.015 and nc > 0.015:
                u_b = r_b_p / nb
                u_c = r_c_p / nc
                sin_a = float(np.linalg.norm(np.cross(u_b, u_c)))
                cos_a = float(np.clip(np.dot(u_b, u_c), -1.0, 1.0))
                opening_angle = float(math.atan2(sin_a, cos_a))
                method = "stateless_entity_obb_hinge_arc"
            elif d_rot_rad is not None:
                opening_angle = float(d_rot_rad)
                method = "stateless_entity_obb_rotation"
        elif h_pt is not None and rec_bef is not None and abs(float(ax[2])) >= 0.70 and rec.views and rec_bef.views:
            # Fallback: pure RGB-D vertical door-panel tangent fitting between before_cursor and at_cursor
            ref_p = c_cur if c_cur is not None else (h_pt + np.array([0.15, 0.0, 0.0]))
            r_lev = max(0.08, float(np.hypot(ref_p[0] - h_pt[0], ref_p[1] - h_pt[1])))
            ref_ang = float(math.atan2(ref_p[1] - h_pt[1], ref_p[0] - h_pt[0]))
            r_box = max(0.25, r_lev + 0.14)
            arc_aabb = (
                float(h_pt[0] - r_box),
                float(h_pt[0] + r_box),
                float(h_pt[1] - r_box),
                float(h_pt[1] + r_box),
                float(ref_p[2] - 0.14),
                float(ref_p[2] + 0.14),
            )

            def _fit_views_ang(vws: Sequence[Any], *, apply_robot_caps: bool) -> float | None:
                chunks: list[np.ndarray] = []
                for vw in vws:
                    roi = vw.project_aabb_to_pixel_roi(arc_aabb, pad_px=4)
                    if roi is None:
                        continue
                    pts, _, _ = vw.backproject_roi(*roi)
                    if len(pts) > 0:
                        chunks.append(pts)
                if not chunks:
                    return None
                all_p = np.vstack(chunks)
                if apply_robot_caps and robot_link_capsules_world:
                    rob_m = _mask_points_in_capsules_local(all_p, robot_link_capsules_world, pad_m=0.020)
                    all_p = all_p[~rob_m]
                if len(all_p) < 24:
                    return None
                # Discover dominant panel angle around `h_pt` independently per frame so large swings (>16 deg) resolve cleanly!
                dxy_v = all_p[:, :2] - h_pt[:2]
                rs_v = np.hypot(dxy_v[:, 0], dxy_v[:, 1])
                dz_v = np.abs(all_p[:, 2] - float(ref_p[2]))
                band_v = (dz_v <= 0.12) & (rs_v >= max(0.03, 0.25 * r_lev)) & (rs_v <= r_box)
                cand_angs: list[float] = []
                if int(np.sum(band_v)) >= 12:
                    ang_v = np.arctan2(dxy_v[band_v, 1], dxy_v[band_v, 0])
                    cand_angs.extend(m[0] for m in _extract_angular_modes(ang_v, half_width_rad=0.15, min_count=6, max_modes=3))
                cand_angs.append(ref_ang)
                for a_try in cand_angs:
                    fit = _fit_revolute_panel_tangent_xy(all_p, h_pt, a_try, r_lev, float(ref_p[2]))
                    if fit is not None:
                        return fit[0]
                return None

            cur_views_sel = [rec.views[c] for c in active_cams if c in rec.views]
            bef_cams_sel = self.evaluator._active_camera_ids_for_record(rec_bef, camera_ids=camera_ids, prefer_current_station=True)
            bef_views_sel = [rec_bef.views[c] for c in bef_cams_sel if c in rec_bef.views]
            ang_b = _fit_views_ang(bef_views_sel, apply_robot_caps=False)
            ang_c = _fit_views_ang(cur_views_sel, apply_robot_caps=True)
            if ang_b is not None and ang_c is not None:
                diff = abs(ang_c - ang_b)
                if diff > math.pi:
                    diff = 2.0 * math.pi - diff
                opening_angle = float(diff)
                method = "stateless_rgbd_panel_plane_diff"

        if opening_angle is not None:
            if opening_angle <= float(closed_threshold_rad):
                decision = "closed"
                reason = "stateless_revolute_closed"
            elif opening_angle >= float(open_threshold_rad):
                decision = "open"
                reason = "stateless_revolute_open"
            else:
                decision = "partially_open"
                reason = "stateless_revolute_partially_open"
            missing_ev: list[str] = []
        else:
            decision = "unknown"
            reason = "stateless_single_frame_no_baseline"
            missing_ev = ["before_cursor_or_registered_baseline"]

        approach_pt = (contact_pt + 0.08 * pull_vec) if (contact_pt is not None and pull_vec is not None) else None
        reobs_rev = (
            asdict(
                ReobservationHint(
                    missing_evidence=tuple(missing_ev),
                    target_entity_id=fid,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        (float(contact_pt[0]), float(contact_pt[1]), float(contact_pt[2] + 0.25))
                        if contact_pt is not None
                        else None
                    ),
                    reason="Supply a baseline cursor or register the revolute fixture to measure opening angle.",
                )
            )
            if decision == "unknown"
            else None
        )
        return {
            "status": decision,
            "fixture_id": fid,
            "kind": "revolute",
            "state": decision,
            "opening_angle_rad": round(float(opening_angle), 6) if opening_angle is not None else None,
            "extension_m": None,
            "hinge_xyz_m": _round_vec3(h_pt),
            "axis_xyz": _round_vec3(ax),
            "contact_xyz_m": _round_vec3(contact_pt),
            "pull_direction_xyz": _round_vec3(pull_vec),
            "approach_xyz_m": _round_vec3(approach_pt),
            "registered": False,
            "cursor": rec.cursor.to_dict(),
            "freshness_status": fresh_status,
            "reason": reason,
            "missing_evidence": missing_ev,
            "reobservation_hint": reobs_rev,
            "metrics": {
                **fresh_metrics,
                "measurement_method": method,
                "before_cursor": before_cursor.to_dict() if before_cursor is not None else None,
            },
        }

    # Prismatic stateless measurement
    axis_hint_vec = _unit_vec3(axis_xyz, (1.0, 0.0, 0.0)) if axis_xyz is not None else None
    if axis_hint_vec is None and c_cur is not None and c_bef is not None:
        disp = c_cur - c_bef
        if float(np.linalg.norm(disp)) >= 0.010:
            axis_hint_vec = disp / float(np.linalg.norm(disp))
    if st_cur is not None and getattr(st_cur, "obb", None) is not None:
        contact_pt, pull_vec = _obb_camera_facing_face_and_normal(st_cur.obb, cam_pos, axis_hint=axis_hint_vec)
    else:
        contact_pt = c_cur.copy() if c_cur is not None else None
        pull_vec = axis_hint_vec if axis_hint_vec is not None else (
            _unit_vec3(cam_pos - c_cur, (1.0, 0.0, 0.0)) if (cam_pos is not None and c_cur is not None) else np.array([1.0, 0.0, 0.0])
        )

    extension_m: float | None = None
    method = "stateless_single_frame"
    if c_cur is not None and c_bef is not None and pull_vec is not None:
        raw_ext = float(np.dot(c_cur - c_bef, pull_vec))
        extension_m = 0.0 if -0.010 <= raw_ext < 0.0 else raw_ext
        method = "stateless_entity_obb_translation"

    if extension_m is not None:
        if extension_m <= float(closed_threshold_m):
            decision = "closed"
            reason = "stateless_prismatic_closed"
        elif extension_m >= float(open_threshold_m):
            decision = "open"
            reason = "stateless_prismatic_open"
        else:
            decision = "partially_open"
            reason = "stateless_prismatic_partially_open"
        missing_ev = []
    else:
        decision = "unknown"
        reason = "stateless_single_frame_no_baseline"
        missing_ev = ["before_cursor_or_registered_baseline"]

    approach_pt = (contact_pt + 0.07 * pull_vec) if (contact_pt is not None and pull_vec is not None) else None
    reobs_pri = (
        asdict(
            ReobservationHint(
                missing_evidence=tuple(missing_ev),
                target_entity_id=fid,
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=self.evaluator._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=(
                    (float(contact_pt[0]), float(contact_pt[1]), float(contact_pt[2] + 0.25))
                    if contact_pt is not None
                    else None
                ),
                reason="Supply a baseline cursor or register the prismatic fixture to measure extension.",
            )
        )
        if decision == "unknown"
        else None
    )
    return {
        "status": decision,
        "fixture_id": fid,
        "kind": "prismatic",
        "state": decision,
        "opening_angle_rad": None,
        "extension_m": round(float(extension_m), 6) if extension_m is not None else None,
        "hinge_xyz_m": None,
        "axis_xyz": _round_vec3(pull_vec),
        "contact_xyz_m": _round_vec3(contact_pt),
        "pull_direction_xyz": _round_vec3(pull_vec),
        "approach_xyz_m": _round_vec3(approach_pt),
        "registered": False,
        "cursor": rec.cursor.to_dict(),
        "freshness_status": fresh_status,
        "reason": reason,
        "missing_evidence": missing_ev,
        "reobservation_hint": reobs_pri,
        "metrics": {
            **fresh_metrics,
            "measurement_method": method,
            "before_cursor": before_cursor.to_dict() if before_cursor is not None else None,
        },
    }
