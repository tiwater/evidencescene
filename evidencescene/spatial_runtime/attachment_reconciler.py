"""Evidence-gated ingest lifecycle reconciliation for effector-entity attachment (Plane 2).

EvidenceScene owns the transition into and out of ``held_by_effector`` during ``ingest_rgbd``
using independently measured synchronized exposures:
- Requires ordered independent exposures on the same ``sensor_clock_id`` with synchronized
  rigid SE(3) effector poses (never aperture alone, never nearest-entity fallback, never
  stale/replayed timestamps).
- Requires BOTH independently measured rigid relative co-motion AND effector-envelope
  contact/retention evidence sufficient to distinguish attachment from pushing or common motion.
- Rejects ambiguous multi-candidate matches (must be strictly unique per effector).
- Invalidates existing ``held_by_effector`` bindings immediately upon release, open-jaw
  separation, or observed slip/divergence (and scene ``reset()`` clears epoch state).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.spatial_runtime.types import _normalize_se3
from evidencescene.spatial_state import EntityLifecycleRecord, SceneCursor, SpatialSnapshot
from evidencescene.volumetric.clearance_primitives import (
    _box_sdf_points,
)
from evidencescene.volumetric.enclosure_evidence import (
    parse_jaw_pad_calibration,
    verify_bilateral_pad_contact,
    verify_preclosure_target_attribution,
)
from evidencescene.volumetric.graph_types import CalibratedViewAdapter, ObjectState3D


_DEPTH_TOL_M = 0.015
_COLOR_TOL = 12.0


def _valid_rigid_se3(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    try:
        mat = np.asarray(raw, dtype=np.float64).reshape(4, 4)
    except Exception:
        return None
    if not np.isfinite(mat).all():
        return None
    rot = mat[:3, :3]
    if (
        not np.allclose(rot.T @ rot, np.eye(3), atol=1e-2)
        or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-2)
        or not np.allclose(mat[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
    ):
        return None
    return mat


def _synchronized_effector_pose(
    robot_states: Mapping[str, Any],
    robot_id: str,
    effector_id: str,
    clock_id: str,
    obs_ns: int,
) -> tuple[np.ndarray | None, float | None, str | None]:
    """Return ``(pose_se3, fresh_jaw_width_m, held_entity_id)`` ONLY when pose is synchronized to ``(clock_id, obs_ns)``.

    ``fresh_jaw_width_m`` is returned ONLY when ``jaw_width_m`` was ALSO observed synchronously at
    ``(clock_id, obs_ns)`` (stale jaw values carried forward across partial writes return ``None``).
    """
    rst = robot_states.get(robot_id)
    if not isinstance(rst, Mapping):
        return None, None, None
    eff = (rst.get("effectors") or {}).get(effector_id)
    if not isinstance(eff, Mapping):
        return None, None, None
    if eff.get("pose_observed") is False:
        return None, None, eff.get("held_entity_id")
    if eff.get("pose_clock_id") != clock_id or eff.get("pose_timestamp_ns") != obs_ns:
        return None, None, eff.get("held_entity_id")
    pose = _valid_rigid_se3(eff.get("pose_se3"))
    jaw = eff.get("jaw_width_m")
    jaw_valid = isinstance(jaw, (int, float)) and not isinstance(jaw, bool) and math.isfinite(float(jaw))
    jaw_fresh = (
        jaw_valid
        and eff.get("jaw_clock_id") == clock_id
        and eff.get("jaw_timestamp_ns") == obs_ns
    )
    jaw_f = float(jaw) if jaw_fresh else None
    held = eff.get("held_entity_id")
    return pose, jaw_f, (str(held) if held else None)


def _synchronized_pad_loads(
    robot_states: Mapping[str, Any],
    robot_id: str,
    effector_id: str,
    clock_id: str,
    obs_ns: int,
) -> tuple[float, float] | None:
    """Return ``(neg_x_n, pos_x_n)`` ONLY when pad loads were observed synchronously at ``(clock_id, obs_ns)``."""
    rst = robot_states.get(robot_id)
    if not isinstance(rst, Mapping):
        return None
    eff = (rst.get("effectors") or {}).get(effector_id)
    if not isinstance(eff, Mapping):
        return None
    if eff.get("pad_load_clock_id") != clock_id or eff.get("pad_load_timestamp_ns") != obs_ns:
        return None
    raw = eff.get("pad_contact_loads_n")
    if raw is None or len(raw) != 2:
        return None
    try:
        f0, f1 = float(raw[0]), float(raw[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(f0) and math.isfinite(f1) and f0 >= 0.0 and f1 >= 0.0):
        return None
    return (f0, f1)


def _robot_capsules_for_snapshot(robot_states: Mapping[str, Any], robot_id: str, effector_id: str) -> list[Any]:
    out: list[Any] = []
    rst = robot_states.get(robot_id)
    if not isinstance(rst, Mapping):
        return out
    for cap in rst.get("link_capsules_world") or ():
        out.append(cap)
    eff = (rst.get("effectors") or {}).get(effector_id)
    if isinstance(eff, Mapping):
        for cap in eff.get("link_capsules_world") or ():
            out.append(cap)
    return out


def _view_rgb_depth(view: Any) -> tuple[np.ndarray | None, np.ndarray | None, str, str, int | None]:
    rgb = getattr(view, "rgb_u8", None)
    if rgb is None:
        rgb = getattr(view, "rgb", None)
    depth = getattr(view, "depth_m", None)
    obs_id = str(getattr(view, "observation_id", "") or "")
    clk = str(getattr(view, "sensor_clock_id", "") or "")
    ons = getattr(view, "observation_ns", None)
    return (
        None if rgb is None else np.asarray(rgb, dtype=np.uint8),
        None if depth is None else np.asarray(depth, dtype=np.float32),
        obs_id,
        clk,
        None if ons is None else int(ons),
    )


def _backproject_grid(view: Any, ys: np.ndarray, xs: np.ndarray, depth_patch: np.ndarray) -> np.ndarray:
    if hasattr(view, "backproject_pixels"):
        return np.asarray(view.backproject_pixels(ys, xs), dtype=np.float64)
    K = np.asarray(view.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
    T = _normalize_se3(view.world_from_camera_4x4)
    z = np.asarray(depth_patch, dtype=np.float64).ravel()
    x = (xs.astype(np.float64) - K[0, 2]) * z / K[0, 0]
    y = (ys.astype(np.float64) - K[1, 2]) * z / K[1, 1]
    pts_c = np.column_stack([x, y, z])
    return pts_c @ T[:3, :3].T + T[:3, 3]


def _effective_valid_mask(view: Any, depth: np.ndarray) -> np.ndarray:
    if hasattr(view, "effective_valid_mask"):
        return np.asarray(view.effective_valid_mask(), dtype=bool)
    min_d = float(getattr(view, "min_depth_m", 0.03))
    max_d = float(getattr(view, "max_depth_m", 4.0))
    m = np.isfinite(depth) & (depth >= min_d) & (depth <= max_d)
    vm = getattr(view, "valid_mask", None)
    if vm is not None:
        m &= np.asarray(vm, dtype=bool)
    em = getattr(view, "exclude_mask", None)
    if em is not None:
        m &= ~np.asarray(em, dtype=bool)
    return m


def _measure_patch_comotion(
    before_snap: SpatialSnapshot,
    before_views: Mapping[str, Any],
    after_views: Mapping[str, Any],
    entity_id: str,
    T_before: np.ndarray,
    T_after: np.ndarray,
    clock_id: str,
    before_ns: int,
    after_ns: int,
    seen_observation_ids: set[str] | frozenset[str] = frozenset(),
    *, tracking_contact: bool = False,
) -> tuple[str, str, dict[str, Any]]:
    """Measure rigid RGB-D surface patch co-motion across two synchronized ordered exposures."""
    import cv2

    before_st = before_snap.entity_states_3d.get(entity_id)
    bound = before_snap.bound_entities.get(entity_id)
    cam_id: str | None = None
    template: np.ndarray | None = None
    patch_depth: np.ndarray | None = None
    pts0: np.ndarray | None = None

    if bound is not None and getattr(bound, "has_rgb", False):
        cam_id = str(bound.camera_id)
        template = np.ascontiguousarray(bound.patch_rgb)
        patch_depth = np.asarray(bound.patch_depth_m, dtype=np.float32)
    elif before_st is not None:
        seed = (before_st.metrics or {}).get("observed_mask_patch")
        if (
            isinstance(seed, Mapping)
            and seed.get("cursor") == before_snap.cursor.to_dict()
            and not (before_st.metrics or {}).get("label_ambiguity")
            and before_st.visibility in ("verified", "partial")
        ):
            cam_id = str(seed.get("camera_id") or "")
            uv = seed.get("pixel_uv")
            rad = int(seed.get("patch_radius") or 4)
            bv = before_views.get(cam_id)
            if bv is not None and isinstance(uv, Sequence) and len(uv) == 2:
                rgb_b, dep_b, _, _, _ = _view_rgb_depth(bv)
                if rgb_b is not None and dep_b is not None:
                    u0, v0 = int(uv[0]), int(uv[1])
                    h_b, w_b = dep_b.shape[:2]
                    if v0 - rad >= 0 and v0 + rad + 1 <= h_b and u0 - rad >= 0 and u0 + rad + 1 <= w_b:
                        reg = np.s_[v0 - rad : v0 + rad + 1, u0 - rad : u0 + rad + 1]
                        vm_b = _effective_valid_mask(bv, dep_b)
                        if vm_b[reg].all():
                            template = np.ascontiguousarray(rgb_b[reg])
                            patch_depth = np.asarray(dep_b[reg], dtype=np.float32)
                            yy, xx = np.indices(patch_depth.shape)
                            pts0 = _backproject_grid(bv, yy.ravel() + (v0 - rad), xx.ravel() + (u0 - rad), patch_depth)

    if cam_id is None or template is None or patch_depth is None:
        return "unknown", "bound_rgbd_surface_patch_required", {}
    if template.size == 0 or float(np.max(np.std(template, axis=(0, 1)))) <= _COLOR_TOL:
        return "unknown", "surface_patch_has_insufficient_texture", {}
    if not np.isfinite(patch_depth).all() or float(np.ptp(patch_depth)) > _DEPTH_TOL_M:
        return "unknown", "surface_patch_spans_depth_boundary", {}

    bv = before_views.get(cam_id)
    av = after_views.get(cam_id)
    if bv is None or av is None:
        return "unknown", "bound_camera_observation_missing", {}
    rgb_b, dep_b, oid_b, clk_b, ns_b = _view_rgb_depth(bv)
    rgb_a, dep_a, oid_a, clk_a, ns_a = _view_rgb_depth(av)
    if rgb_b is None or dep_b is None or rgb_a is None or dep_a is None:
        return "unknown", "bound_camera_observation_missing", {}
    if (
        clk_b != clock_id
        or clk_a != clock_id
        or ns_b != before_ns
        or ns_a != after_ns
        or not oid_b
        or not oid_a
        or oid_b == oid_a
        or oid_a in seen_observation_ids
        or before_ns >= after_ns
    ):
        return "unknown", "independent_ordered_exposures_required", {}

    points: list[np.ndarray] = []
    for idx_v, (vw, rgb_v, dep_v) in enumerate(((bv, rgb_b, dep_b), (av, rgb_a, dep_a))):
        if idx_v == 0 and pts0 is not None:
            points.append(pts0)
            continue
        if rgb_v.shape[0] < template.shape[0] or rgb_v.shape[1] < template.shape[1]:
            return "unknown", "surface_patch_outside_image", {}
        scores = cv2.matchTemplate(np.ascontiguousarray(rgb_v), template, cv2.TM_SQDIFF)
        rms = np.sqrt(np.maximum(scores, 0.0) / float(template.size))
        hits = np.argwhere(rms <= _COLOR_TOL)
        if len(hits) != 1:
            return "unknown", "surface_patch_missing_or_not_unique", {}
        y, x = int(hits[0][0]), int(hits[0][1])
        h_t, w_t = template.shape[:2]
        reg = np.s_[y : y + h_t, x : x + w_t]
        d_sub = dep_v[reg]
        if not _effective_valid_mask(vw, dep_v)[reg].all() or float(np.ptp(d_sub)) > _DEPTH_TOL_M:
            return "unknown", "surface_patch_depth_unobservable", {}
        yy, xx = np.indices((h_t, w_t))
        points.append(_backproject_grid(vw, yy.ravel() + y, xx.ravel() + x, d_sub))

    rel = (points[0] - T_before[:3, 3]) @ T_before[:3, :3]
    expected = rel @ T_after[:3, :3].T + T_after[:3, 3]
    exp_m = float(np.median(np.linalg.norm(expected - points[0], axis=1)))
    res_m = float(np.max(np.linalg.norm(expected - points[1], axis=1)))
    meta = {
        "comotion_mode": "rgbd_patch",
        "camera_id": cam_id,
        "observation_ids": [oid_b, oid_a],
        "expected_motion_m": round(exp_m, 5),
        "comotion_residual_m": round(res_m, 5),
    }
    if exp_m <= 3.0 * _DEPTH_TOL_M:
        if tracking_contact and res_m <= _DEPTH_TOL_M:
            return "yes", "bound_surface_stable_relative_to_pads", meta
        return "unknown", "reference_motion_below_resolution", meta
    if res_m <= _DEPTH_TOL_M:
        return "yes", "bound_surface_comotion_observed", meta
    if res_m >= 3.0 * _DEPTH_TOL_M:
        return "no", "bound_surface_diverged_from_reference", meta
    return "unknown", "relative_surface_motion_indeterminate", meta


def _measure_volumetric_comotion(
    before_st: ObjectState3D | None,
    after_st: ObjectState3D | None,
    before_views: Mapping[str, Any],
    after_views: Mapping[str, Any],
    T_before: np.ndarray,
    T_after: np.ndarray,
    clock_id: str,
    before_ns: int,
    after_ns: int,
    seen_observation_ids: set[str] | frozenset[str] = frozenset(),
    *, tracking_contact: bool = False,
) -> tuple[str, str, dict[str, Any]]:
    """Verify rigid 3D multi-view entity co-motion for smooth/low-texture verified entities."""
    if (
        before_st is None
        or after_st is None
        or before_st.visibility != "verified"
        or after_st.visibility != "verified"
        or bool((before_st.metrics or {}).get("label_ambiguity"))
        or bool((after_st.metrics or {}).get("label_ambiguity"))
        or bool(getattr(before_st, "is_residual", False))
        or bool(getattr(after_st, "is_residual", False))
        or int(before_st.voxel_count) < 30
        or int(after_st.voxel_count) < 30
    ):
        return "unknown", "verified_3d_entity_pair_required", {}

    # Require at least one synchronized shared camera with distinct ordered exposures.
    obs_pair: tuple[str, str, str] | None = None
    shared_cams = sorted(set(before_st.observing_camera_ids) & set(after_st.observing_camera_ids))
    for cid in shared_cams:
        bv, av = before_views.get(cid), after_views.get(cid)
        if bv is None or av is None:
            continue
        _, _, oid_b, clk_b, ns_b = _view_rgb_depth(bv)
        _, _, oid_a, clk_a, ns_a = _view_rgb_depth(av)
        if (
            clk_b == clock_id
            and clk_a == clock_id
            and ns_b == before_ns
            and ns_a == after_ns
            and oid_b
            and oid_a
            and oid_b != oid_a
            and oid_a not in seen_observation_ids
            and before_ns < after_ns
        ):
            obs_pair = (cid, oid_b, oid_a)
            break
    if obs_pair is None:
        return "unknown", "independent_ordered_exposures_required", {}

    ext0 = np.asarray(before_st.obb.extents_xyz_m, dtype=np.float64)
    ext1 = np.asarray(after_st.obb.extents_xyz_m, dtype=np.float64)
    ratio = float(np.max(ext1)) / max(float(np.max(ext0)), 1e-4)
    if ratio < 0.65 or ratio > 1.55:
        return "unknown", "entity_extent_unstable", {}

    c0 = np.asarray(before_st.obb.center_xyz_m, dtype=np.float64)
    c1 = np.asarray(after_st.obb.center_xyz_m, dtype=np.float64)
    T_delta = T_after @ np.linalg.inv(T_before)
    c_exp = T_delta[:3, :3] @ c0 + T_delta[:3, 3]
    exp_vec = c_exp - c0
    act_vec = c1 - c0
    exp_m = float(np.linalg.norm(exp_vec))
    act_m = float(np.linalg.norm(act_vec))
    res_m = float(np.linalg.norm(c1 - c_exp))
    cos_dir = float(np.dot(act_vec, exp_vec) / max(act_m * exp_m, 1e-9)) if (act_m > 1e-5 and exp_m > 1e-5) else 0.0
    meta = {
        "comotion_mode": "volumetric_3d",
        "camera_id": obs_pair[0],
        "observation_ids": [obs_pair[1], obs_pair[2]],
        "expected_motion_m": round(exp_m, 5),
        "actual_motion_m": round(act_m, 5),
        "comotion_residual_m": round(res_m, 5),
        "direction_cos": round(cos_dir, 4),
    }
    if exp_m < 0.024:
        if tracking_contact and res_m <= _DEPTH_TOL_M:
            return "yes", "observed_entity_stable_relative_to_pads", meta
        return "unknown", "reference_motion_below_resolution", meta
    if act_m < 0.012 or res_m >= max(0.032, 0.55 * exp_m) or cos_dir < 0.50:
        return "no", "volumetric_surface_diverged_from_effector", meta
    if act_m >= 0.020 and res_m <= max(0.024, 0.35 * exp_m) and cos_dir >= 0.85:
        return "yes", "volumetric_rigid_comotion_observed", meta
    return "unknown", "relative_surface_motion_indeterminate", meta


def _collect_other_pts_for_entity(
    cand_eid: str,
    entity_pts: Mapping[str, np.ndarray],
    extra_other_fn: Any = None,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    if callable(extra_other_fn):
        ex = extra_other_fn(cand_eid)
        if ex is not None and len(ex) > 0:
            chunks.append(np.asarray(ex, dtype=np.float64).reshape(-1, 3))
    for k, pts in entity_pts.items():
        if str(k) != str(cand_eid) and pts is not None and len(pts) > 0:
            chunks.append(np.asarray(pts, dtype=np.float64).reshape(-1, 3))
    if not chunks:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(chunks) if len(chunks) > 1 else chunks[0]


def _build_tool_local_obb(st: ObjectState3D, T_eff: np.ndarray) -> dict[str, Any]:
    R_eff = T_eff[:3, :3]
    t_eff = T_eff[:3, 3]
    obb = st.obb
    c_loc = R_eff.T @ (np.asarray(obb.center_xyz_m, dtype=np.float64) - t_eff)
    R_loc = R_eff.T @ np.asarray(obb.rotation_3x3, dtype=np.float64).reshape(3, 3)
    pa_loc = R_eff.T @ np.asarray(obb.principal_axis_xyz, dtype=np.float64).reshape(3)
    pa_n = float(np.linalg.norm(pa_loc))
    if pa_n > 1e-9:
        pa_loc = pa_loc / pa_n
    return {
        "center_xyz_m": [float(v) for v in c_loc],
        "extents_xyz_m": [float(v) for v in obb.extents_xyz_m],
        "rotation_3x3": [[float(v) for v in row] for row in R_loc],
        "principal_axis_xyz": [float(v) for v in pa_loc],
        "up_alignment_cos": float(abs(pa_loc[2])),
    }


def reconcile_observed_attachments(
    *,
    cur_head: SpatialSnapshot,
    next_cursor: SceneCursor,
    prior_records: Sequence[tuple[SpatialSnapshot, Mapping[str, Any], int]],
    after_views: Mapping[str, CalibratedViewAdapter],
    after_states: Mapping[str, ObjectState3D],
    after_entity_pts: Mapping[str, np.ndarray],
    after_lifecycles: Mapping[str, EntityLifecycleRecord],
    after_robot_states: Mapping[str, Any],
    robot_specs: Mapping[str, Any],
    clock_id: str,
    obs_ns: int,
    seen_observation_ids: set[str] | frozenset[str] = frozenset(),
    prior_entity_pts_by_rev: Mapping[int, Mapping[str, np.ndarray]] | None = None,
    after_other_pts_fn: Any = None,
    prior_other_pts_fn_by_rev: Mapping[int, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, EntityLifecycleRecord]]:
    """Compute atomic ``(robot_state_updates, lifecycle_updates)`` from synchronized co-motion + retention."""
    rs_updates: dict[str, Any] = {}
    lc_updates: dict[str, EntityLifecycleRecord] = {}
    if not after_robot_states or not prior_records or not after_views:
        return rs_updates, lc_updates

    # Build map of entities already held by each (robot_id, effector_id)
    held_by_pair: dict[tuple[str, str], str] = {}
    held_entities_set: set[str] = set()
    for eid, lc in after_lifecycles.items():
        if lc.state == "held_by_effector" and lc.effector_id:
            rid_lc = str((lc.metrics or {}).get("robot_id") or "default")
            held_by_pair[(rid_lc, str(lc.effector_id))] = str(eid)
            held_entities_set.add(str(eid))

    for rid, raw_rs in after_robot_states.items():
        if not isinstance(raw_rs, Mapping):
            continue
        effs = raw_rs.get("effectors")
        if not isinstance(effs, Mapping):
            continue
        rspec = robot_specs.get(rid)
        rspec_effs = (
            rspec.get("effectors")
            if isinstance(rspec, Mapping)
            else getattr(rspec, "effectors", {})
        ) if rspec is not None else {}

        for eff_id in sorted(effs.keys()):
            T_after, jaw_after, rs_held = _synchronized_effector_pose(after_robot_states, rid, eff_id, clock_id, obs_ns)
            if T_after is None:
                continue
            eff_spec = rspec_effs.get(eff_id) if isinstance(rspec_effs, Mapping) else None
            max_jaw = (
                eff_spec.get("max_jaw_width_m")
                if isinstance(eff_spec, Mapping)
                else getattr(eff_spec, "max_jaw_width_m", None)
            ) if eff_spec is not None else None
            max_jaw_f = float(max_jaw) if isinstance(max_jaw, (int, float)) and not isinstance(max_jaw, bool) and float(max_jaw) > 1e-4 else None
            cur_held = held_by_pair.get((rid, eff_id)) or rs_held
            prior = cur_head.entity_lifecycles.get(cur_held) if cur_held is not None else None
            measured_binding = (prior is not None and prior.attachment_verified
                                and prior.effector_id == eff_id and prior.metrics.get("robot_id") == rid)

            # Find most recent synchronized prior record in same epoch where effector moved meaningfully.
            chosen_before: tuple[SpatialSnapshot, Mapping[str, Any], int, np.ndarray, float | None] | None = None
            for b_snap, b_views, b_ns in prior_records:
                if b_snap.cursor.epoch != next_cursor.epoch or b_ns >= obs_ns:
                    continue
                T_b, jaw_b, _ = _synchronized_effector_pose(b_snap.robot_states, rid, eff_id, clock_id, b_ns)
                if T_b is None:
                    continue
                disp = float(np.linalg.norm(T_after[:3, 3] - T_b[:3, 3]))
                dR = T_after[:3, :3] @ T_b[:3, :3].T
                rot_ang = float(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(dR)) - 1.0)))))
                if disp >= 0.018 or rot_ang >= math.radians(10.0):
                    chosen_before = (b_snap, b_views, b_ns, T_b, jaw_b)
                    break

            # --- Case 1: Already held -> check release / open-jaw / slip invalidation ---
            if cur_held is not None:
                st_a = after_states.get(cur_held)
                separated = False
                diverged = False
                invalidate = False
                inv_reason = ""
                prev_head_eff = ((cur_head.robot_states.get(rid) or {}).get("effectors") or {}).get(eff_id)
                prev_jaw_raw = prev_head_eff.get("jaw_width_m") if isinstance(prev_head_eff, Mapping) else None
                prev_jaw = (
                    float(prev_jaw_raw)
                    if isinstance(prev_jaw_raw, (int, float))
                    and not isinstance(prev_jaw_raw, bool)
                    and math.isfinite(float(prev_jaw_raw))
                    else None
                )
                ref_jaw_b = chosen_before[4] if chosen_before is not None else None
                if max_jaw_f is not None and jaw_after is not None and jaw_after >= 0.90 * max_jaw_f:
                    jaw_opened = bool(
                        (prev_jaw is not None and jaw_after >= prev_jaw + 0.012)
                        or (ref_jaw_b is not None and jaw_after >= ref_jaw_b + 0.012)
                    )
                    sdf_a = (
                        float(
                            _box_sdf_points(
                                T_after[:3, 3].reshape(1, 3),
                                st_a.obb.center_array(),
                                st_a.obb.rotation_matrix(),
                                0.5 * st_a.obb.extents_array(),
                            )[0]
                        )
                        if st_a is not None
                        else float("inf")
                    )
                    separated = st_a is not None and st_a.visibility == "verified" and sdf_a > 0.030
                    if st_a is None or jaw_opened or sdf_a > 0.030:
                        invalidate = True
                        inv_reason = (
                            "attachment_invalidated_open_jaw_release"
                            if jaw_opened
                            else "attachment_invalidated_open_jaw_separation"
                        )
                if chosen_before is not None:
                    b_snap, b_views, b_ns, T_b, _ = chosen_before
                    p_dec, p_rsn, _ = _measure_patch_comotion(
                        b_snap, b_views, after_views, cur_held, T_b, T_after, clock_id, b_ns, obs_ns, seen_observation_ids
                    )
                    if p_dec == "no":
                        invalidate = True
                        diverged = True
                        inv_reason = inv_reason or f"attachment_invalidated_slip:{p_rsn}"
                    elif p_dec != "yes":
                        v_dec, v_rsn, _ = _measure_volumetric_comotion(
                            b_snap.entity_states_3d.get(cur_held),
                            st_a,
                            b_views,
                            after_views,
                            T_b,
                            T_after,
                            clock_id,
                            b_ns,
                            obs_ns,
                            seen_observation_ids,
                        )
                        if v_dec == "no":
                            invalidate = True
                            diverged = True
                            inv_reason = inv_reason or f"attachment_invalidated_slip:{v_rsn}"
                if invalidate:
                    base_rs = rs_updates.get(rid) or copy.deepcopy(dict(raw_rs))
                    eff_m = copy.deepcopy(dict(base_rs.get("effectors") or {}))
                    if eff_id in eff_m and isinstance(eff_m[eff_id], Mapping):
                        eff_m[eff_id] = {**dict(eff_m[eff_id]), "held_entity_id": None}
                    base_rs["effectors"] = eff_m
                    rs_updates[rid] = base_rs
                    lc_updates[cur_held] = EntityLifecycleRecord(
                        entity_id=cur_held,
                        state="in_fov_verified" if (st_a is not None and st_a.visibility == "verified") else "unknown",
                        world_xyz_m=tuple(float(v) for v in st_a.obb.center_xyz_m) if st_a is not None else None,
                        last_verified_cursor=next_cursor if (st_a is not None and st_a.visibility == "verified") else None,
                        last_station_xyyaw=cur_head.station_xyyaw,
                        age_revisions=0,
                        fov_status="in_fov" if st_a is not None else "unknown",
                        observing_camera_id=(st_a.observing_camera_ids[0] if (st_a is not None and st_a.observing_camera_ids) else None),
                        effector_id=None,
                        reason=inv_reason,
                        separation_verified=measured_binding and separated and diverged,
                        metrics={"invalidated_effector_id": eff_id, "invalidated_robot_id": rid},
                    )
                    held_entities_set.discard(cur_held)
                    continue
                # Renew a measured attachment through the same bilateral contact and
                # co-motion checks as acquisition. A carried binding alone proves no interval.
                if measured_binding:
                    latest, views, ns = prior_records[0]
                    if latest.cursor == cur_head.cursor:
                        T_last, jaw_last, _ = _synchronized_effector_pose(latest.robot_states, rid, eff_id, clock_id, ns)
                        if T_last is not None:
                            chosen_before = (latest, views, ns, T_last, jaw_last)

            # Establish or renew calibrated attachment evidence.
            if chosen_before is None:
                continue
            # Require registered EffectorSpec WITH calibrated opposing jaw-pad geometry AND synchronized
            # fresh closed-jaw telemetry at BOTH before and after (never infer contact from OBB proximity,
            # uncalibrated capsules, missing jaw telemetry, or stale carried-forward jaw values!).
            pad_cal = parse_jaw_pad_calibration(eff_spec)
            if (
                eff_spec is None
                or pad_cal is None
                or max_jaw_f is None
                or jaw_after is None
                or jaw_after < 0.002
                or jaw_after > 0.88 * max_jaw_f
            ):
                continue
            b_snap, b_views, b_ns, T_b, jaw_b = chosen_before
            if jaw_b is None or jaw_b < 0.002 or jaw_b > 0.88 * max_jaw_f or (jaw_after - jaw_b) > 0.012:
                continue
            before_entity_pts = (prior_entity_pts_by_rev or {}).get(int(b_snap.cursor.revision), {})
            before_other_fn = (prior_other_pts_fn_by_rev or {}).get(int(b_snap.cursor.revision))
            loads_b = _synchronized_pad_loads(b_snap.robot_states, rid, eff_id, clock_id, b_ns)
            loads_a = _synchronized_pad_loads(after_robot_states, rid, eff_id, clock_id, obs_ns)
            rcaps_b = _robot_capsules_for_snapshot(b_snap.robot_states, rid, eff_id)
            rcaps_a = _robot_capsules_for_snapshot(after_robot_states, rid, eff_id)
            b_view_list = list(b_views.values())
            a_view_list = list(after_views.values())
            p_b = T_b[:3, 3]
            p_a = T_after[:3, 3]
            delta_eff = p_a - p_b
            delta_norm = float(np.linalg.norm(delta_eff))
            dR = T_after[:3, :3] @ T_b[:3, :3].T
            rot_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(dR)) - 1.0)))))

            # Pre-extract synchronized prior snapshots strictly older than `b_ns` for optional
            # opaque-finger pre-closure attribution (same clock & epoch, fresh wider jaw).
            preclosure_snaps: list[tuple[SpatialSnapshot, int, float]] = []
            for p_snap_c, _p_views_c, p_ns_c in prior_records:
                if p_snap_c.cursor.epoch != next_cursor.epoch or p_ns_c >= b_ns:
                    continue
                _T_p, jaw_p, _ = _synchronized_effector_pose(p_snap_c.robot_states, rid, eff_id, clock_id, p_ns_c)
                if jaw_p is not None and jaw_p >= float(jaw_b) + 0.004:
                    preclosure_snaps.append((p_snap_c, int(p_ns_c), float(jaw_p)))

            passing: list[tuple[str, ObjectState3D, dict[str, Any]]] = []
            for cand_eid in sorted(after_states.keys()):
                if cand_eid in held_entities_set and cand_eid != cur_held:
                    continue
                lc_a = after_lifecycles.get(cand_eid)
                if (
                    lc_a is not None
                    and lc_a.state == "post_release_settling"
                    and lc_a.reason == "robot_state_effector_released_entity"
                ):
                    continue
                st_a = after_states.get(cand_eid)
                st_b = b_snap.entity_states_3d.get(cand_eid)
                if (
                    st_a is None
                    or st_b is None
                    or st_a.visibility not in ("verified", "partial")
                    or st_b.visibility not in ("verified", "partial")
                    or bool((st_a.metrics or {}).get("label_ambiguity"))
                    or bool((st_b.metrics or {}).get("label_ambiguity"))
                    or bool(getattr(st_a, "is_residual", False))
                    or bool(getattr(st_b, "is_residual", False))
                ):
                    continue
                # Calibrated bilateral target-attributed pad contact at BOTH before and after
                # (zero inward air-gap padding, zero foreign occupancy in jaw corridor, no OBB proximity proxy!).
                pts_b = before_entity_pts.get(cand_eid)
                pts_a = after_entity_pts.get(cand_eid)
                if pts_b is None or len(pts_b) == 0 or pts_a is None or len(pts_a) == 0:
                    continue
                other_b = _collect_other_pts_for_entity(cand_eid, before_entity_pts, before_other_fn)
                other_a = _collect_other_pts_for_entity(cand_eid, after_entity_pts, after_other_pts_fn)
                pre_attr_b: dict[str, Any] | None = None
                if preclosure_snaps and loads_b is not None and loads_a is not None:
                    pre_cands_eid: list[dict[str, Any]] = []
                    for p_snap_c, p_ns_c, jaw_p in preclosure_snaps:
                        st_p = p_snap_c.entity_states_3d.get(cand_eid)
                        if (
                            st_p is None
                            or st_p.visibility not in ("verified", "partial")
                            or bool((st_p.metrics or {}).get("label_ambiguity"))
                            or bool(getattr(st_p, "is_residual", False))
                        ):
                            continue
                        p_rev_c = int(p_snap_c.cursor.revision)
                        p_pts_map = (prior_entity_pts_by_rev or {}).get(p_rev_c, {})
                        p_pts_e = p_pts_map.get(cand_eid)
                        if p_pts_e is None or len(p_pts_e) < 6:
                            continue
                        p_other_fn = (prior_other_pts_fn_by_rev or {}).get(p_rev_c)
                        pre_cands_eid.append(
                            {
                                "pre_ns": p_ns_c,
                                "pre_revision": p_rev_c,
                                "jaw_pre_m": jaw_p,
                                "target_pre_pts_w": p_pts_e,
                                "other_pre_pts_w": _collect_other_pts_for_entity(cand_eid, p_pts_map, p_other_fn),
                            }
                        )
                    if pre_cands_eid:
                        pre_attr_b = verify_preclosure_target_attribution(
                            T_ref_closed=T_b,
                            jaw_closed_m=float(jaw_b),
                            pad_cal=pad_cal,
                            preclosure_candidates=pre_cands_eid,
                            current_exposed_pts_w=pts_b,
                        )
                tracking_contact = False
                if measured_binding and cur_held == cand_eid and b_snap.cursor == cur_head.cursor:
                    # Reuse the established identity at the adjoining exposure.
                    # Both loads, both pad corridors and co-motion are remeasured below.
                    prior_evidence = prior.metrics.get("attachment_evidence", {})
                    prior_pad = prior_evidence.get("bilateral_pad_contact_after", {})
                    if (prior_evidence.get("after_cursor") == b_snap.cursor.to_dict()
                            and prior_evidence.get("clock_id") == clock_id
                            and prior_evidence.get("exposure_interval_ns", ())[-1:] == (b_ns,)
                            and abs(jaw_after - jaw_b) <= 0.002
                            and prior_pad.get("ok")):
                        tracking_contact = True
                        if prior_pad.get("preclosure_attribution", {}).get("ok"):
                            pre_attr_b = dict(prior_pad["preclosure_attribution"])
                pad_b = verify_bilateral_pad_contact(
                    T_eff=T_b,
                    jaw_width_m=float(jaw_b),
                    max_jaw_width_m=max_jaw_f,
                    pad_cal=pad_cal,
                    target_pts_w=pts_b,
                    other_pts_w=other_b,
                    active_views=b_view_list,
                    robot_link_capsules_world=rcaps_b,
                    pad_contact_loads_n=loads_b,
                    preclosure_attribution=pre_attr_b,
                )
                if not pad_b.get("ok"):
                    continue
                pad_a = verify_bilateral_pad_contact(
                    T_eff=T_after,
                    jaw_width_m=float(jaw_after),
                    max_jaw_width_m=max_jaw_f,
                    pad_cal=pad_cal,
                    target_pts_w=pts_a,
                    other_pts_w=other_a,
                    active_views=a_view_list,
                    robot_link_capsules_world=rcaps_a,
                    pad_contact_loads_n=loads_a,
                    preclosure_attribution=pre_attr_b,
                )
                if not pad_a.get("ok"):
                    continue

                # Independent rigid co-motion check (RGB-D patch first; smooth-surface verified 3D only on texture-unknown).
                com_dec, com_rsn, com_meta = _measure_patch_comotion(
                    b_snap, b_views, after_views, cand_eid, T_b, T_after, clock_id, b_ns, obs_ns, seen_observation_ids,
                    tracking_contact=tracking_contact,
                )
                if com_dec == "no":
                    continue
                if com_dec != "yes":
                    if com_rsn in (
                        "bound_rgbd_surface_patch_required",
                        "surface_patch_has_insufficient_texture",
                        "surface_patch_spans_depth_boundary",
                        "surface_patch_missing_or_not_unique",
                    ):
                        com_dec, com_rsn, com_meta = _measure_volumetric_comotion(
                            st_b, st_a, b_views, after_views, T_b, T_after, clock_id, b_ns, obs_ns, seen_observation_ids,
                            tracking_contact=tracking_contact,
                        )
                    if com_dec != "yes":
                        continue

                # Distinguish grasp attachment from unilateral pushing AND perpendicular/parallel common motion.
                c_b = np.asarray(st_b.obb.center_xyz_m, dtype=np.float64)
                c_a = np.asarray(st_a.obb.center_xyz_m, dtype=np.float64)
                v_to_obj = c_b - p_b
                v_norm = float(np.linalg.norm(v_to_obj))
                push_cos = float(np.dot(v_to_obj, delta_eff) / max(v_norm * delta_norm, 1e-9)) if (v_norm > 1e-4 and delta_norm > 1e-4) else 0.0
                distinguished_by: str | None = None
                if tracking_contact:
                    distinguished_by = "remeasured_contact_and_relative_pose"
                elif float(delta_eff[2]) >= 0.012 and float(c_a[2] - c_b[2]) >= 0.010:
                    distinguished_by = "gravity_opposing_lift_comotion"
                elif delta_norm > 1e-4 and v_norm > 1e-4 and push_cos <= -0.25:
                    distinguished_by = "pulling_or_retracting_comotion"
                elif rot_deg >= 15.0:
                    distinguished_by = "enclosed_jaw_rotational_comotion"
                if distinguished_by is None:
                    continue

                passing.append(
                    (
                        cand_eid,
                        st_a,
                        {
                            "entity_id": cand_eid,
                            "effector_id": eff_id,
                            "robot_id": rid,
                            "exposure_interval_ns": [int(b_ns), int(obs_ns)],
                            "clock_id": clock_id,
                            "before_cursor": b_snap.cursor.to_dict(),
                            "after_cursor": next_cursor.to_dict(),
                            "distinguished_from_pushing_by": distinguished_by,
                            "bilateral_pad_contact_before": pad_b,
                            "bilateral_pad_contact_after": pad_a,
                            **com_meta,
                        },
                    )
                )

            # Strictly unique match required; multi-candidate ambiguity fails closed.
            if len(passing) != 1:
                continue
            win_eid, win_st, att_ev = passing[0]
            if cur_held is not None and win_eid != cur_held:
                continue
            base_rs = rs_updates.get(rid) or copy.deepcopy(dict(raw_rs))
            eff_m = copy.deepcopy(dict(base_rs.get("effectors") or {}))
            if eff_id in eff_m and isinstance(eff_m[eff_id], Mapping):
                eff_m[eff_id] = {**dict(eff_m[eff_id]), "held_entity_id": win_eid}
            base_rs["effectors"] = eff_m
            rs_updates[rid] = base_rs
            lc_updates[win_eid] = EntityLifecycleRecord(
                entity_id=win_eid,
                state="held_by_effector",
                world_xyz_m=tuple(float(v) for v in win_st.obb.center_xyz_m),
                last_verified_cursor=next_cursor,
                last_station_xyyaw=cur_head.station_xyyaw,
                age_revisions=0,
                fov_status="in_fov",
                observing_camera_id=(win_st.observing_camera_ids[0] if win_st.observing_camera_ids else None),
                effector_id=eff_id,
                reason="reconciled_observed_comotion_and_retention",
                attachment_verified=True,
                metrics={
                    "robot_id": rid,
                    "effector_pose_se3": T_after.tolist(),
                    "held_obb_tool_local": _build_tool_local_obb(win_st, T_after),
                    "attachment_evidence": att_ev,
                },
            )
            held_by_pair[(rid, eff_id)] = win_eid
            held_entities_set.add(win_eid)

    return rs_updates, lc_updates
