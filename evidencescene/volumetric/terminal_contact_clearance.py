"""Candidate-bound contact-intended terminal grasp clearance (Plane 2 EvidenceScene).

Certifies the final ``pregrasp -> grasp`` approach segment of a previously certified
affordance candidate on the **exact same MVCC ``SceneCursor``** using one unified 3D
physical contact model shared by ``propose_contacts`` and ``check_clearance``:

1. **Strict Candidate & Cursor Binding**:
   - Intended contact is evaluated ONLY when bound to one certified affordance candidate
     record and its exact ``SceneCursor``. Stale cursors, unknown/uncertified candidate IDs,
     mismatched target entity IDs, bare 3D XYZ waypoints lacking SE(3) orientation, or
     terminal segments that deviate from the candidate's certified ``pregrasp -> grasp``
     corridor refuse exclusion fail-closed (returning ``blocked`` on measured collision,
     otherwise ``unknown`` — never ``clear``).
2. **Transit vs Terminal Geometry**:
   - All earlier transit segments use the unmodified conservative ``tool_capsule`` against
     ALL occupied voxels (including the target entity).
   - Along the bound terminal ``pregrasp -> grasp`` corridor, only the target entity's own
     uncontested measured surface voxels strictly inside the candidate's 3D jaw/contact
     envelope ``E_cand`` (anchored in world frame at ``cand.grasp_pose_4x4``) may enter the
     open jaw cavity.
   - Occupied space outside the measured contact patch is checked against the swept
     finger, palm and wrist solids. Empty space between the fingers is not a tool solid.
   - Unknown (occlusion / out-of-FOV / depth-dropout) semantics and thresholds
     (``safety_margin_m``, ``ray_free_margin_m``, ``min_observed_free_ratio``) are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from evidencescene.volumetric.clearance_primitives import (
    Capsule3D,
    SweptCollisionVerdict,
    SweptSegmentResult,
    _box_sdf_points,
    _build_clearance_reobservation_hint,
    _capsule_sdf_points,
    _classify_probes_in_localized_exclude_mask,
    _classify_probes_in_self_robot_capsules,
    _classify_probes_observed_free,
    _classify_probes_observed_free_detailed,
    _classify_unobserved_probes_cause,
    _interpolate_se3_segment,
    _pack_voxel_keys,
    _so3_relative_angle_and_axis,
    robot_capsule_pad_m,
    summarize_camera_repositioning,
)
from evidencescene.volumetric.free_history import classify_probes_free_from_registered_history
from evidencescene.volumetric.geometry_ops import _classify_swept_collision_phase
from evidencescene.protocol.types import GRASP_FRAME_CONVENTION
from evidencescene.volumetric.graph_types import CalibratedViewAdapter, ObjectState3D

# Calibrated terminal SE(3) corridor alignment bounds (matches IK convergence envelope: 15 mm / ~11.5 deg)
MAX_TERMINAL_GOAL_POS_ERROR_M = 0.015
MAX_TERMINAL_GOAL_ROT_ERROR_RAD = 0.20
MAX_TERMINAL_CORRIDOR_LATERAL_M = 0.018
MAX_TERMINAL_CORRIDOR_ROT_ERROR_RAD = 0.25
MIN_SUPPORT_CORNER_CLEARANCE_M = 0.0015
TARGET_SURFACE_FINGER_TOL_M = 0.0010


def _signed_local_aabb_sdf(pts_local: np.ndarray, center_loc: np.ndarray, half_ext: np.ndarray) -> np.ndarray:
    """Exact signed distance from ``(N, 3)`` tool-local points to an axis-aligned local 3D box."""
    q = np.abs(pts_local - center_loc[None, :]) - half_ext[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return outside + inside


def _local_box_corners(center_loc: np.ndarray, half_ext: np.ndarray) -> np.ndarray:
    """Return ``(8, 3)`` corners of a local axis-aligned box."""
    cx, cy, cz = float(center_loc[0]), float(center_loc[1]), float(center_loc[2])
    hx, hy, hz = float(half_ext[0]), float(half_ext[1]), float(half_ext[2])
    return np.array(
        [
            [cx + sx * hx, cy + sy * hy, cz + sz * hz]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )


def _local_box_probes(center_loc: np.ndarray, half_ext: np.ndarray) -> np.ndarray:
    """Return compact local probes (center + 6 face centers) for ray-free observability checks."""
    cx, cy, cz = float(center_loc[0]), float(center_loc[1]), float(center_loc[2])
    hx, hy, hz = 0.80 * float(half_ext[0]), 0.80 * float(half_ext[1]), 0.80 * float(half_ext[2])
    return np.array(
        [
            [cx, cy, cz],
            [cx + hx, cy, cz],
            [cx - hx, cy, cz],
            [cx, cy + hy, cz],
            [cx, cy - hy, cz],
            [cx, cy, cz + hz],
            [cx, cy, cz - hz],
        ],
        dtype=np.float64,
    )


def _clip_capsules_behind_palm(capsules: Sequence[Capsule3D], palm_z_local: float) -> tuple[Capsule3D, ...]:
    """Clip tool-local capsules to the wrist/palm half-space ``z_local <= palm_z_local - radius``."""
    out: list[Capsule3D] = []
    for cap in capsules:
        r = float(cap.radius_m)
        z_lim = float(palm_z_local) - r
        p0 = np.asarray(cap.p0_local_m, dtype=np.float64).reshape(3)
        p1 = np.asarray(cap.p1_local_m, dtype=np.float64).reshape(3)
        z0, z1 = float(p0[2]), float(p1[2])
        if z0 <= z_lim and z1 <= z_lim:
            out.append(cap)
        elif z0 > z_lim and z1 > z_lim:
            continue
        else:
            dz = z1 - z0
            if abs(dz) <= 1e-9:
                continue
            u = float(np.clip((z_lim - z0) / dz, 0.0, 1.0))
            p_cut = p0 + u * (p1 - p0)
            p_keep = p0 if z0 <= z_lim else p1
            out.append(
                Capsule3D(
                    p0_local_m=(float(p_keep[0]), float(p_keep[1]), float(p_keep[2])),
                    p1_local_m=(float(p_cut[0]), float(p_cut[1]), float(p_cut[2])),
                    radius_m=r,
                )
            )
    return tuple(out)


@dataclass(frozen=True)
class ContactEnvelope3D:
    """Candidate-bound 3D jaw cavity & open-gripper collision geometry in ``plus_z_approach_plus_x_jaw``."""

    candidate_id: str
    entity_id: str
    target_part: str
    affordance_type: str
    grasp_mode: str
    approach_mode: str
    is_tip_contact: bool
    grasp_pose_4x4: np.ndarray
    pregrasp_pose_4x4: np.ndarray
    open_jaw_span_m: float
    inner_jaw_half_x_m: float
    finger_thickness_m: float
    finger_pad_length_m: float
    pad_width_y_m: float
    y_center_local_m: float
    pad_back_z_m: float
    tip_overhang_z_m: float
    cavity_center_local_xyz_m: tuple[float, float, float]
    cavity_half_extents_xyz_m: tuple[float, float, float]
    support_plane_z_m: float | None
    frame_convention: str = GRASP_FRAME_CONVENTION

    def contains_points_world(self, pts_w: np.ndarray) -> np.ndarray:
        """Return boolean mask of ``(N, 3)`` world points strictly inside this candidate's contact envelope."""
        if len(pts_w) == 0:
            return np.zeros((0,), dtype=bool)
        R_g = self.grasp_pose_4x4[:3, :3]
        p_g = self.grasp_pose_4x4[:3, 3]
        loc = (pts_w - p_g[None, :]) @ R_g
        ctr = np.asarray(self.cavity_center_local_xyz_m, dtype=np.float64)
        hext = np.asarray(self.cavity_half_extents_xyz_m, dtype=np.float64)
        return np.all(np.abs(loc - ctr[None, :]) <= (hext[None, :] + 1e-6), axis=1)

    def to_excluded_region_dict(self, excluded_voxel_count: int) -> dict[str, Any]:
        """Structured Layer-0 receipt payload naming the excluded target contact region."""
        return {
            "entity_id": str(self.entity_id),
            "target_part": str(self.target_part),
            "affordance_type": str(self.affordance_type),
            "grasp_mode": str(self.grasp_mode),
            "approach_mode": str(self.approach_mode),
            "frame_convention": str(self.frame_convention),
            "grasp_pose_4x4": [[round(float(v), 6) for v in row] for row in self.grasp_pose_4x4],
            "jaw_cavity_center_local_xyz_m": [round(float(v), 6) for v in self.cavity_center_local_xyz_m],
            "jaw_cavity_half_extents_xyz_m": [round(float(v), 6) for v in self.cavity_half_extents_xyz_m],
            "open_jaw_span_m": round(float(self.open_jaw_span_m), 6),
            "finger_thickness_m": round(float(self.finger_thickness_m), 6),
            "finger_pad_length_m": round(float(self.finger_pad_length_m), 6),
            "pad_width_y_m": round(float(self.pad_width_y_m), 6),
            "excluded_voxel_count": int(excluded_voxel_count),
        }


def build_contact_envelope_3d(
    cand: Mapping[str, Any],
    *,
    voxel_size_m: float,
    safety_margin_m: float,
    jaw_pad_calibration: Any | None = None,
) -> ContactEnvelope3D:
    """Construct the exact 3D candidate contact envelope from a certified affordance candidate record."""
    T_g = np.asarray(cand["grasp_pose_4x4"], dtype=np.float64).reshape(4, 4)
    T_pre = np.asarray(cand["pregrasp_pose_4x4"], dtype=np.float64).reshape(4, 4)
    aff_type = str(cand.get("affordance_type") or "grasp_body")
    target_part = str(cand.get("target_part") or "body")
    grasp_mode = str(cand.get("grasp_mode") or "body_top_down")
    approach_mode = str(cand.get("approach_mode") or "top_down")
    req_jaw = float(cand.get("required_jaw_width_m") or 0.0)
    meas_span_raw = cand.get("measured_contact_span_m")
    meas_span = float(meas_span_raw) if meas_span_raw is not None else max(0.0, req_jaw - 0.006)
    is_tip = aff_type in ("planar_push", "press_control") or (req_jaw <= 1e-4 and meas_span <= 1e-4)

    f_thick = max(0.004, float(cand.get("finger_thickness_m") or 0.015))
    pad_len = max(0.018, float(cand.get("finger_pad_length_m") or 0.045))
    pad_w_y = max(0.008, float(cand.get("pad_width_m") or 0.020))
    y_ctr = 0.0
    tip_ov_z = 0.002
    half_vox = 0.5 * float(voxel_size_m)
    s_margin = float(safety_margin_m)
    sup_z = float(cand["support_plane_z_m"]) if cand.get("support_plane_z_m") is not None else None

    if is_tip:
        hx = max(0.014, f_thick + s_margin + half_vox)
        hy = max(0.014, 0.5 * pad_w_y + s_margin + half_vox)
        z_lo = -0.006
        z_hi = 0.014 + s_margin + half_vox
        return ContactEnvelope3D(
            candidate_id=str(cand["candidate_id"]),
            entity_id=str(cand["entity_id"]),
            target_part=target_part,
            affordance_type=aff_type,
            grasp_mode=grasp_mode,
            approach_mode=approach_mode,
            is_tip_contact=True,
            grasp_pose_4x4=T_g,
            pregrasp_pose_4x4=T_pre,
            open_jaw_span_m=0.0,
            inner_jaw_half_x_m=0.0,
            finger_thickness_m=f_thick,
            finger_pad_length_m=pad_len,
            pad_width_y_m=pad_w_y,
            y_center_local_m=y_ctr,
            pad_back_z_m=-pad_len,
            tip_overhang_z_m=tip_ov_z,
            cavity_center_local_xyz_m=(0.0, y_ctr, 0.5 * (z_lo + z_hi)),
            cavity_half_extents_xyz_m=(hx, hy, 0.5 * (z_hi - z_lo)),
            support_plane_z_m=sup_z,
            frame_convention=str(cand.get("grasp_frame_convention") or GRASP_FRAME_CONVENTION),
        )

    w_span = max(0.004, meas_span)
    w_req = max(w_span, req_jaw)
    raw_open = (
        cand.get("open_jaw_span_m")
        or cand.get("suggested_open_jaw_width_m")
        or cand.get("preferred_open_jaw_width_m")
        or (w_req + 0.012)
    )
    w_open = float(raw_open)
    pad_back_z = -pad_len
    if jaw_pad_calibration is not None:
        def _jget(k: str, default: float) -> float:
            if isinstance(jaw_pad_calibration, Mapping):
                v = jaw_pad_calibration.get(k, default)
            else:
                v = getattr(jaw_pad_calibration, k, default)
            return float(default if v is None else v)

        ap_scale = _jget("aperture_scale", 1.0)
        ap_off = _jget("aperture_offset_m", 0.0)
        inner_half_x = 0.5 * ap_scale * w_open + ap_off
        f_thick = max(0.004, _jget("finger_thickness_m", f_thick))
        pad_w_y = max(0.008, _jget("pad_width_y_m", pad_w_y))
        pad_len = _jget("pad_length_z_m", pad_len)
        z_center = _jget("z_center_local_m", 0.0)
        pad_back_z = z_center - pad_len / 2
        tip_ov_z = z_center + pad_len / 2
        y_ctr = _jget("y_center_local_m", 0.0)
    else:
        inner_half_x = 0.5 * w_open

    depth_below = float(cand.get("grasp_depth_below_top_m") or 0.0)
    if depth_below > 0.0 and jaw_pad_calibration is None:
        pad_len = max(pad_len, depth_below + 0.006)
        pad_back_z = -pad_len

    hx = float(inner_half_x)
    hy = 0.5 * pad_w_y + s_margin + half_vox + 0.004
    z_lo = pad_back_z
    z_hi = float(tip_ov_z) + s_margin + half_vox + 0.004
    return ContactEnvelope3D(
        candidate_id=str(cand["candidate_id"]),
        entity_id=str(cand["entity_id"]),
        target_part=target_part,
        affordance_type=aff_type,
        grasp_mode=grasp_mode,
        approach_mode=approach_mode,
        is_tip_contact=False,
        grasp_pose_4x4=T_g,
        pregrasp_pose_4x4=T_pre,
        open_jaw_span_m=w_open,
        inner_jaw_half_x_m=inner_half_x,
        finger_thickness_m=f_thick,
        finger_pad_length_m=pad_len,
        pad_back_z_m=pad_back_z,
        pad_width_y_m=pad_w_y,
        y_center_local_m=y_ctr,
        tip_overhang_z_m=tip_ov_z,
        cavity_center_local_xyz_m=(0.0, y_ctr, 0.5 * (z_lo + z_hi)),
        cavity_half_extents_xyz_m=(hx, hy, 0.5 * (z_hi - z_lo)),
        support_plane_z_m=sup_z,
        frame_convention=str(cand.get("grasp_frame_convention") or GRASP_FRAME_CONVENTION),
    )


@dataclass(frozen=True)
class ContactPatchMeasurement:
    keys: np.ndarray
    missing: tuple[str, ...] = ()
    focus_world: tuple[float, ...] | None = None
    outward_world: tuple[float, ...] | None = None
    unresolved_faces: tuple[tuple[str, tuple[float, ...], tuple[float, ...]], ...] = ()


def measured_contact_patch(
    record: Mapping[str, Any], points: np.ndarray, foreign_keys: np.ndarray,
    voxel_size_m: float, jaw_pad_calibration: Any,
) -> ContactPatchMeasurement:
    """Measure each required face separately and locate the first unresolved face in world coordinates."""
    envelope = build_contact_envelope_3d(
        record, voxel_size_m=voxel_size_m, safety_margin_m=0.0, jaw_pad_calibration=jaw_pad_calibration,
    )
    pose = envelope.grasp_pose_4x4
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    keys = _pack_voxel_keys(np.floor(points / voxel_size_m).astype(np.int64))
    exclusive = ~np.isin(keys, foreign_keys)
    footprint = envelope.contains_points_world(points)
    footprint &= np.abs(local[:, 1] - envelope.y_center_local_m) <= envelope.pad_width_y_m / 2
    tolerance = voxel_size_m / 2
    empty = np.empty(0, dtype=np.int64)
    if envelope.is_tip_contact:
        footprint &= np.abs(local[:, 0]) <= max(0.006, envelope.finger_thickness_m / 2)
        footprint &= np.abs(local[:, 2] - envelope.tip_overhang_z_m) <= tolerance
        faces = [("tip", footprint, 0.0, envelope.tip_overhang_z_m, -pose[:3, 2])]
    else:
        half_span = float(record.get("measured_contact_span_m") or 0) / 2
        if half_span <= 0:
            return ContactPatchMeasurement(empty, ("measured_contact_span_missing",))
        if envelope.inner_jaw_half_x_m < half_span:
            return ContactPatchMeasurement(empty, ("jaw_opening_below_contact_span",))
        footprint &= (local[:, 2] >= envelope.pad_back_z_m) & (local[:, 2] <= envelope.tip_overhang_z_m)
        footprint &= np.abs(np.abs(local[:, 0]) - half_span) <= tolerance
        z = (envelope.pad_back_z_m + envelope.tip_overhang_z_m) / 2
        faces = [(name, footprint & (sign * local[:, 0] > 0), sign * half_span, z, sign * pose[:3, 0])
                 for sign, name in ((-1, "negative_jaw"), (1, "positive_jaw"))]

    missing = []
    focus = outward = None
    unresolved: list[tuple[str, tuple[float, ...], tuple[float, ...]]] = []
    for name, mask, x, z, normal in faces:
        if np.any(mask & exclusive):
            continue
        cause = "competing_owner" if np.any(mask) else "target_surface_unobserved"
        missing.append(f"{name}_{cause}")
        face_focus = tuple(float(v) for v in (pose[:3, 3] + pose[:3, :3] @ [x, envelope.y_center_local_m, z]))
        face_outward = tuple(float(v) for v in normal)
        unresolved.append((f"{name}_{cause}", face_focus, face_outward))
        if focus is None:
            focus, outward = face_focus, face_outward
    if missing:
        return ContactPatchMeasurement(empty, tuple(missing), focus, outward, tuple(unresolved))
    return ContactPatchMeasurement(np.unique(keys[footprint & exclusive]))


def resolve_terminal_corridor_pose_slice(
    rots_all: np.ndarray,
    trans_all: np.ndarray,
    seg_meta: Sequence[tuple[Any, ...]],
    envelope: ContactEnvelope3D,
    *,
    waypoints_pos_only: bool = False,
) -> tuple[int | None, int | None, str | None]:
    """Verify terminal trajectory alignment with ``envelope`` and return ``(first_term_seg, p_term_start, err_reason)``."""
    if waypoints_pos_only:
        return None, None, "contact_candidate_requires_se3_waypoints"
    p_tot = len(trans_all)
    if p_tot < 2 or not seg_meta:
        return None, None, "contact_candidate_requires_approach_segment"

    R_g = envelope.grasp_pose_4x4[:3, :3]
    p_g = envelope.grasp_pose_4x4[:3, 3]
    p_pre = envelope.pregrasp_pose_4x4[:3, 3]
    app_vec = p_g - p_pre
    app_len = float(np.linalg.norm(app_vec))
    z_g = R_g[:, 2]
    z_norm = float(np.linalg.norm(z_g))
    app_unit = (app_vec / app_len) if app_len > 1e-4 else ((z_g / z_norm) if z_norm > 1e-6 else np.array([0.0, 0.0, -1.0]))

    end_pos_err = float(np.linalg.norm(trans_all[-1] - p_g))
    if end_pos_err > MAX_TERMINAL_GOAL_POS_ERROR_M:
        return None, None, f"terminal_waypoint_position_mismatch:{end_pos_err:.4f}m"
    end_rot_err, _ = _so3_relative_angle_and_axis(rots_all[-1], R_g)
    if end_rot_err > MAX_TERMINAL_GOAL_ROT_ERROR_RAD:
        return None, None, f"terminal_waypoint_orientation_mismatch:{end_rot_err:.4f}rad"

    # Walk backwards segment-by-segment from the final segment while strictly inside the candidate's approach corridor
    max_axial = max(0.04, app_len + 0.035)
    first_term_seg: int | None = None
    p_term_start: int | None = None
    prev_u = float(-(trans_all[-1] - p_g) @ app_unit)

    for seg_entry in reversed(seg_meta):
        seg_idx = int(seg_entry[0])
        p0_i = int(seg_entry[1])
        p1_i = int(seg_entry[2])
        seg_ok = True
        cur_u = prev_u
        for pi in range(p1_i - 1, p0_i - 1, -1):
            rel = trans_all[pi] - p_g
            u_val = float(-np.dot(rel, app_unit))
            if u_val < -0.015 or u_val > max_axial:
                seg_ok = False
                break
            if u_val + 0.005 < cur_u:
                # Trajectory reversed direction inside terminal approach
                seg_ok = False
                break
            lat_vec = rel + u_val * app_unit
            if float(np.linalg.norm(lat_vec)) > MAX_TERMINAL_CORRIDOR_LATERAL_M:
                seg_ok = False
                break
            rot_err, _ = _so3_relative_angle_and_axis(rots_all[pi], R_g)
            if rot_err > MAX_TERMINAL_CORRIDOR_ROT_ERROR_RAD:
                seg_ok = False
                break
            cur_u = max(cur_u, u_val)
        if not seg_ok:
            break
        first_term_seg = seg_idx
        p_term_start = p0_i
        prev_u = cur_u

    if first_term_seg is None or p_term_start is None:
        return None, None, "terminal_segment_outside_candidate_approach_corridor"

    min_standoff = min(0.024, 0.60 * app_len) if app_len > 1e-4 else 0.015
    u_start = float(-(trans_all[p_term_start] - p_g) @ app_unit)
    if u_start < min_standoff:
        return None, None, f"terminal_segment_insufficient_approach_standoff:{u_start:.4f}m"

    return first_term_seg, p_term_start, None


def _classify_probes_on_target_contact_surface(
    probes_w: np.ndarray,
    active_views: Sequence[CalibratedViewAdapter],
    envelope: ContactEnvelope3D,
    target_contact_pts_w: np.ndarray,
    *,
    voxel_size_m: float,
) -> np.ndarray:
    """Accept an observed surface return only in the same certified cell as the probe."""
    out = np.zeros(len(probes_w), dtype=bool)
    if not len(target_contact_pts_w) or not active_views:
        return out
    patch_keys = _pack_voxel_keys(np.floor(target_contact_pts_w / voxel_size_m))
    probe_keys = _pack_voxel_keys(np.floor(probes_w / voxel_size_m))
    sub_idx = np.flatnonzero(envelope.contains_points_world(probes_w) & np.isin(probe_keys, patch_keys))
    cand_pts = probes_w[sub_idx]
    cleared_sub = np.zeros(len(sub_idx), dtype=bool)
    for view in active_views:
        rem = np.flatnonzero(~cleared_sub)
        if len(rem) == 0:
            break
        pts_r = cand_pts[rem]
        u_p, v_p, z_p = view.project_world_points(pts_r)
        h_v, w_v = int(view.height), int(view.width)
        in_fov = (
            (z_p >= float(view.min_depth_m))
            & (z_p <= float(view.max_depth_m))
            & (u_p >= 0.0)
            & (u_p < float(w_v))
            & (v_p >= 0.0)
            & (v_p < float(h_v))
        )
        if not np.any(in_fov):
            continue
        f_sub = np.flatnonzero(in_fov)
        ui = np.clip(np.rint(u_p[f_sub]).astype(np.int32), 0, w_v - 1)
        vi = np.clip(np.rint(v_p[f_sub]).astype(np.int32), 0, h_v - 1)
        val_eff, z_meas = view.effective_valid_at(vi, ui)
        good = val_eff & np.isfinite(z_meas) & (z_meas > 0.0)
        if not np.any(good):
            continue
        g_sub = f_sub[good]
        zm = z_meas[good].astype(np.float64)
        zp = z_p[g_sub].astype(np.float64)
        near = np.flatnonzero(np.abs(zp - zm) <= voxel_size_m / 2)
        if not len(near):
            continue
        ns_idx = g_sub[near]
        zm_ns = zm[near]
        ui_ns = ui[good][near].astype(np.float64)
        vi_ns = vi[good][near].astype(np.float64)
        K = view.intrinsics_3x3
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        xc = (ui_ns - cx) * zm_ns / fx
        yc = (vi_ns - cy) * zm_ns / fy
        hit_pts_w = np.column_stack([xc, yc, zm_ns]) @ view.world_from_camera_4x4[:3, :3].T + view.world_from_camera_4x4[:3, 3][None, :]
        hit_keys = _pack_voxel_keys(np.floor(hit_pts_w / voxel_size_m))
        on_target = hit_keys == probe_keys[sub_idx[rem[ns_idx]]]
        if np.any(on_target):
            cleared_sub[rem[ns_idx[on_target]]] = True

    out[sub_idx[cleared_sub]] = True
    return out


def _metric_links(state: Any) -> set[str]:
    metrics = getattr(state, "metrics", None)
    if not isinstance(metrics, Mapping) and isinstance(state, Mapping):
        metrics = state.get("metrics")
    if not isinstance(metrics, Mapping):
        return set()
    linked = {str(x) for x in (metrics.get("co_located_entity_ids") or ()) if str(x)}
    linked.update(str(x) for x in (metrics.get("physical_continuity_peers") or ()) if str(x))
    superseded = metrics.get("superseded_by_entity_id")
    if superseded:
        linked.add(str(superseded))
    return linked


def entities_explicitly_linked(
    entity_a: str,
    entity_b: str,
    entity_states_3d: Mapping[str, Any] | None,
) -> bool:
    """True when the snapshot already records an explicit identity link between the two ids."""
    if not entity_a or not entity_b:
        return False
    if entity_a == entity_b:
        return True
    if not entity_states_3d:
        return False
    state_a = entity_states_3d.get(entity_a)
    state_b = entity_states_3d.get(entity_b)
    return (state_a is not None and entity_b in _metric_links(state_a)) or (
        state_b is not None and entity_a in _metric_links(state_b)
    )



# ----------------------------------------------------------------------------------
# Rigidly-attached residual widening
# ----------------------------------------------------------------------------------
# A candidate certified for entity X excludes only X's own measured surface voxels. When
# perception fragments an object so that an UNLABELLED RESIDUAL holds most of the surface
# (e.g. a carafe whose handle is an anonymous residual), no grasp can ever be certified:
# the residual is not addressable by a policy (entity ids are scene-local sequence
# numbers) and the envelope refuses to cover it.
#
# Widening is deliberately narrow. It requires ALL of:
#   1. the child is an unlabelled residual (is_residual, no concept_label)
#   2. it has EXACTLY ONE labelled parent via contained_in -- multi-parent is ambiguous
#      and fails closed
#   3. overlap_xy_ratio >= MIN_ATTACHED_OVERLAP_XY
#   4. vertically co-extensive: z-ranges overlap by >= MIN_ATTACHED_Z_OVERLAP_FRAC of the
#      child's height, OR the recorded gap is flush/interpenetrating (<= MAX_ATTACHED_GAP_M,
#      which includes NEGATIVE gaps -- interpenetration is strong attachment evidence)
#   5. the edge is observability == "verified"
#
# A separately LABELLED entity inside a container is never widened: it is a different
# object and must stay an obstacle.
#
# Every decision, accepted or rejected, is disclosed in `excluded_contact_region`.

MIN_ATTACHED_OVERLAP_XY = 0.90
MAX_ATTACHED_GAP_M = 0.02
MIN_ATTACHED_Z_OVERLAP_FRAC = 0.50



def _edge_field(edge: Any, name: str, default: Any = None) -> Any:
    """Read a relation-edge field from either a mapping or an object.

    A snapshot stores relation edges as mappings, while an in-process caller may pass
    VolumetricRelationEdge objects. Attribute access alone silently returns the default for
    every mapping edge, which made the attachment resolver a no-op in production.
    """
    if isinstance(edge, Mapping):
        return edge.get(name, default)
    return getattr(edge, name, default)


def resolve_attached_residual_ids(
    entity_id: str,
    relation_edges: Sequence[Any] | None,
    entity_states_3d: Mapping[str, Any] | None,
) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
    """Return ``(attached_ids, rejected)`` for unlabelled residuals rigidly attached to ``entity_id``."""
    if not relation_edges or not entity_states_3d:
        return (), ()

    def _state(eid: str) -> Any:
        return entity_states_3d.get(eid)

    def _is_unlabelled_residual(st: Any) -> bool:
        if st is None:
            return False
        if not bool(getattr(st, "is_residual", False)):
            return False
        return not str(getattr(st, "concept_label", "") or "").strip()

    def _is_labelled(st: Any) -> bool:
        return st is not None and bool(str(getattr(st, "concept_label", "") or "").strip())

    # children of `entity_id` via contained_in, plus every parent each child has
    parents_by_child: dict[str, list[str]] = {}
    for edge in relation_edges:
        rel = str(_edge_field(edge, "relation", ""))
        if rel != "contained_in":
            continue
        subj = str(_edge_field(edge, "subject_id", ""))
        obj = str(_edge_field(edge, "object_id", ""))
        if not subj or not obj:
            continue
        parents_by_child.setdefault(subj, []).append(obj)

    attached: list[str] = []
    rejected: list[dict[str, Any]] = []
    for child, parents in sorted(parents_by_child.items()):
        if entity_id not in parents:
            continue
        cst = _state(child)
        if not _is_unlabelled_residual(cst):
            continue
        labelled_parents = [pp for pp in parents if _is_labelled(_state(pp))]
        if len(labelled_parents) != 1:
            rejected.append(
                {
                    "entity_id": child,
                    "reason": "ambiguous_parent",
                    "candidate_parents": sorted(labelled_parents),
                }
            )
            continue
        parent = labelled_parents[0]
        if parent != entity_id:
            rejected.append({"entity_id": child, "reason": "labelled_parent_is_not_bound_entity", "parent": parent})
            continue

        edge = next(
            (
                e
                for e in relation_edges
                if str(_edge_field(e, "relation", "")) == "contained_in"
                and str(_edge_field(e, "subject_id", "")) == child
                and str(_edge_field(e, "object_id", "")) == parent
            ),
            None,
        )
        if edge is None:
            rejected.append({"entity_id": child, "reason": "edge_not_found"})
            continue
        if str(_edge_field(edge, "observability", "")) != "verified":
            rejected.append({"entity_id": child, "reason": "edge_not_verified"})
            continue

        ov = float(_edge_field(edge, "overlap_xy_ratio", 0.0) or 0.0)
        gap = float(_edge_field(edge, "vertical_gap_m", 0.0) or 0.0)
        if ov < MIN_ATTACHED_OVERLAP_XY:
            rejected.append({"entity_id": child, "reason": "insufficient_xy_overlap", "overlap_xy_ratio": ov})
            continue

        pst = _state(parent)
        z_ok = gap <= MAX_ATTACHED_GAP_M  # includes negative gap == interpenetration
        if not z_ok:
            ch = getattr(cst, "height", None)
            ph = getattr(pst, "height", None)
            if ch is not None and ph is not None:
                c_lo, c_hi = float(ch.z_min_m), float(ch.z_max_m)
                p_lo, p_hi = float(ph.z_min_m), float(ph.z_max_m)
                c_h = max(1e-9, c_hi - c_lo)
                inter = max(0.0, min(c_hi, p_hi) - max(c_lo, p_lo))
                z_ok = (inter / c_h) >= MIN_ATTACHED_Z_OVERLAP_FRAC
        if not z_ok:
            rejected.append({"entity_id": child, "reason": "not_vertically_co_extensive", "vertical_gap_m": gap})
            continue

        attached.append(child)

    return tuple(sorted(attached)), tuple(rejected)


def resolve_linked_voxel_owner(
    entity_id: str,
    entity_voxel_keys: Mapping[str, np.ndarray] | None,
    entity_states_3d: Mapping[str, Any] | None,
) -> str:
    """Return the voxel-key owner for ``entity_id``, following one explicit alias when needed."""
    keys = entity_voxel_keys or {}
    owned = keys.get(entity_id)
    if owned is not None and len(owned) > 0:
        return entity_id
    if not entity_states_3d:
        return entity_id
    peers: list[str] = []
    state = entity_states_3d.get(entity_id)
    if state is not None:
        for peer in _metric_links(state):
            peer_keys = keys.get(peer)
            if peer_keys is not None and len(peer_keys) > 0:
                peers.append(peer)
    for eid, other in entity_states_3d.items():
        if str(eid) == entity_id:
            continue
        if entity_id in _metric_links(other):
            peer_keys = keys.get(str(eid))
            if peer_keys is not None and len(peer_keys) > 0:
                peers.append(str(eid))
    unique = list(dict.fromkeys(peers))
    if len(unique) == 1:
        return unique[0]
    return entity_id


def resolve_target_owned_voxels_and_points(
    *,
    entity_id: str,
    occ_keys_raw: np.ndarray,
    occ_xyz: np.ndarray,
    in_ex_base: np.ndarray,
    entity_voxel_keys: Mapping[str, np.ndarray] | None,
    entity_surface_pts: Mapping[str, np.ndarray] | None,
    cand_record: Mapping[str, Any],
    voxel_size_m: float,
    attached_entity_ids: Sequence[str] = (),
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(in_target_owned_mask, target_surface_pts_w, pts_are_unquantized)`` with zero OBB carving."""
    n_occ = len(occ_xyz)
    in_target_owned = np.zeros((n_occ,), dtype=bool)
    ek_field = entity_voxel_keys.get(entity_id) if entity_voxel_keys is not None else None
    # ONLY the explicitly attached ids may widen ownership. Inferring "every non-target key
    # is attached" marks every other entity in the scene as target-owned, which excludes
    # them from collision checking entirely.
    attached_set = {str(a) for a in attached_entity_ids} - {str(entity_id)}
    attached_key_chunks = [
        np.asarray(entity_voxel_keys[a], dtype=np.int64)
        for a in sorted(attached_set)
        if entity_voxel_keys is not None
        and entity_voxel_keys.get(a) is not None
        and len(entity_voxel_keys[a]) > 0
    ]
    ek_cand = cand_record.get("reconstructed_target_voxel_keys")
    if n_occ and len(occ_keys_raw) == n_occ:
        target_keys = ek_field if ek_field is not None and len(ek_field) else ek_cand
        permitted = list(attached_key_chunks)
        if target_keys is not None and len(target_keys):
            permitted.append(np.asarray(target_keys, dtype=np.int64))
        if permitted:
            owned = np.concatenate(permitted)
            # A voxel also attributed to an independent object is still an obstacle.
            foreign = [keys for owner, keys in (entity_voxel_keys or {}).items()
                       if owner != entity_id and owner not in attached_set and keys is not None and len(keys)]
            if foreign:
                owned = np.setdiff1d(owned, np.concatenate(foreign))
            in_target_owned = np.isin(occ_keys_raw, owned) & ~in_ex_base

    pts_chunks: list[np.ndarray] = []
    if entity_surface_pts is not None and entity_id in entity_surface_pts:
        arr_sp = np.asarray(entity_surface_pts[entity_id], dtype=np.float64).reshape(-1, 3)
        if len(arr_sp) > 0:
            pts_chunks.append(arr_sp)
    rec_sp = cand_record.get("reconstructed_target_surface_pts_w")
    if rec_sp is not None:
        arr_rp = np.asarray(rec_sp, dtype=np.float64).reshape(-1, 3)
        if len(arr_rp) > 0:
            pts_chunks.append(arr_rp)
    if pts_chunks:
        return in_target_owned, np.vstack(pts_chunks), True
    if np.any(in_target_owned):
        return in_target_owned, occ_xyz[in_target_owned], False
    return in_target_owned, np.empty((0, 3), dtype=np.float64), False


def evaluate_terminal_open_gripper_poses(
    *,
    rots_term: np.ndarray,
    trans_term: np.ndarray,
    capsules: Sequence[Capsule3D],
    envelope: ContactEnvelope3D,
    occ_xyz_non_envelope: np.ndarray,
    unresolved_keys: np.ndarray,
    target_surface_pts_w: np.ndarray,
    pts_are_unquantized: bool,
    target_contact_pts_w: np.ndarray,
    voxel_size_m: float,
    safety_margin_m: float,
    ray_free_margin_m: float,
    support_plane_z_m: float | None,
    support_z_cutoff: float | None,
    active_views: Sequence[CalibratedViewAdapter],
    active_robot_caps: Sequence[Capsule3D],
    robot_confirmed_globally: bool,
    region_free_memories: Sequence[Mapping[str, Any]] | None,
    active_free_history: Mapping[str, tuple[CalibratedViewAdapter, ...]] | None,
    owner_of_point_fn: Callable[[np.ndarray], str | None],
) -> dict[str, Any]:
    """Evaluate open-gripper collision + ray-free observability over terminal poses ``(P_term, ...)``."""
    p_term = len(trans_term)
    half_vox = 0.5 * float(voxel_size_m)
    s_margin = float(safety_margin_m)
    pad_l = float(envelope.finger_pad_length_m)
    f_t = float(envelope.finger_thickness_m)
    half_pw = 0.5 * float(envelope.pad_width_y_m)
    y0 = float(envelope.y_center_local_m)
    tip_ov = float(envelope.tip_overhang_z_m)
    palm_t = 0.018

    wrist_caps = _clip_capsules_behind_palm(capsules, envelope.pad_back_z_m)
    wrist_spines = [c.spine_samples_local(step_m=0.012) for c in wrist_caps]
    wrist_rads = [float(c.radius_m) for c in wrist_caps]

    if envelope.is_tip_contact:
        tip_c = np.array([0.0, y0, -0.5 * pad_l], dtype=np.float64)
        tip_h = np.array([max(0.006, 0.5 * f_t), half_pw, 0.5 * pad_l], dtype=np.float64)
        slab_c = np.array([0.0, y0, 0.5 * (tip_ov - pad_l)], dtype=np.float64)
        slab_h = np.array([max(0.008, 0.5 * f_t), half_pw, 0.5 * (pad_l + tip_ov)], dtype=np.float64)
        finger_boxes_target: list[tuple[np.ndarray, np.ndarray]] = [
            (np.array([0.0, y0, -0.5 * pad_l - 0.006], dtype=np.float64), np.array([max(0.006, 0.5 * f_t), half_pw, 0.5 * pad_l], dtype=np.float64))
        ]
        non_env_boxes: list[tuple[np.ndarray, np.ndarray]] = [(slab_c, slab_h)]
        corner_boxes: list[tuple[np.ndarray, np.ndarray]] = [(tip_c, tip_h)]
        probe_boxes: list[tuple[np.ndarray, np.ndarray]] = [(slab_c, slab_h)]
    else:
        x_in = float(envelope.inner_jaw_half_x_m)
        z_mid = 0.5 * (tip_ov + envelope.pad_back_z_m)
        z_half = 0.5 * (tip_ov - envelope.pad_back_z_m)
        f_pos_c = np.array([x_in + 0.5 * f_t, y0, z_mid], dtype=np.float64)
        f_neg_c = np.array([-(x_in + 0.5 * f_t), y0, z_mid], dtype=np.float64)
        f_half = np.array([0.5 * f_t, half_pw, z_half], dtype=np.float64)
        palm_c = np.array([0.0, y0, envelope.pad_back_z_m - 0.5 * palm_t], dtype=np.float64)
        palm_h = np.array([x_in + f_t, max(half_pw, 0.016), 0.5 * palm_t], dtype=np.float64)
        finger_boxes_target = [(f_pos_c, f_half), (f_neg_c, f_half), (palm_c, palm_h)]
        non_env_boxes = finger_boxes_target
        corner_boxes = [(f_pos_c, f_half), (f_neg_c, f_half), (palm_c, palm_h)]
        probe_boxes = [(f_pos_c, f_half), (f_neg_c, f_half), (palm_c, palm_h)]

    all_corners_loc = np.vstack([_local_box_corners(bc, bh) for bc, bh in corner_boxes])
    probe_list = [_local_box_probes(bc, bh) for bc, bh in probe_boxes]
    for wc in wrist_caps:
        probe_list.append(wc.shell_probes_local(step_m=0.025))
    term_probes_loc = np.vstack(probe_list)

    # Filter tabletop band from `occ_xyz_non_envelope` ONLY when checking elevated jaw boxes (support corner Z checked analytically below)
    if support_plane_z_m is not None and support_z_cutoff is None and len(occ_xyz_non_envelope) > 0:
        sup_band = occ_xyz_non_envelope[:, 2] <= (float(support_plane_z_m) + float(voxel_size_m))
        occ_non_env_eff = occ_xyz_non_envelope[~sup_band] if np.any(sup_band) else occ_xyz_non_envelope
    else:
        occ_non_env_eff = occ_xyz_non_envelope

    # Diagnostics only. All occupied cells remain in the operational sweep.
    unresolved = (np.isin(_pack_voxel_keys(np.floor(occ_non_env_eff / voxel_size_m)), unresolved_keys)
                  if len(unresolved_keys) else np.zeros(len(occ_non_env_eff), dtype=bool))
    independent_hit = False
    non_env_tree = (
        cKDTree(occ_non_env_eff, balanced_tree=False, compact_nodes=False, leafsize=24)
        if len(occ_non_env_eff) > 0
        else None
    )
    pose_min_clear = np.full((p_term,), np.inf, dtype=np.float64)
    pose_occ_hits = np.zeros((p_term,), dtype=np.int32)
    pose_contact_xyz: list[tuple[float, float, float] | None] = [None] * p_term
    pose_contact_eid: list[str | None] = [None] * p_term

    support_hits = np.zeros(p_term, dtype=bool)

    # 1a. Non-envelope obstacles (other entities, unowned obstacles, target outside E_cand) with FULL safety_margin_m
    if non_env_tree is not None:
        for spine_loc, rad in zip(wrist_spines, wrist_rads):
            k_len = len(spine_loc)
            pts_w = np.einsum("pij,kj->pki", rots_term, spine_loc) + trans_term[:, None, :]
            dub = max(0.10, rad + s_margin + half_vox + 0.05)
            dists, idxs = non_env_tree.query(pts_w.reshape(-1, 3), k=1, distance_upper_bound=dub)
            clrs = (dists - rad - half_vox).reshape(p_term, k_len)
            idxs_2d = idxs.reshape(p_term, k_len)
            for pi in range(p_term):
                arg_m = int(np.argmin(clrs[pi]))
                c_min = float(clrs[pi, arg_m])
                prev_c = float(pose_min_clear[pi])
                if c_min < prev_c:
                    pose_min_clear[pi] = c_min
                hits = clrs[pi] < s_margin
                if np.any(hits):
                    independent_hit = True  # wrist
                    pose_occ_hits[pi] += int(np.sum(hits))
                    c_i = int(idxs_2d[pi, arg_m])
                    if c_i < len(occ_non_env_eff) and (pose_contact_xyz[pi] is None or c_min < prev_c):
                        pt_c = occ_non_env_eff[c_i]
                        pose_contact_xyz[pi] = (float(pt_c[0]), float(pt_c[1]), float(pt_c[2]))
                        pose_contact_eid[pi] = owner_of_point_fn(pt_c)

        for box_index, (box_c_loc, box_h_loc) in enumerate(non_env_boxes):
            bound_r = float(np.linalg.norm(box_h_loc))
            search_r = bound_r + s_margin + half_vox + 0.010
            box_ctrs_w = np.einsum("pij,j->pi", rots_term, box_c_loc) + trans_term
            nn_dists, _ = non_env_tree.query(box_ctrs_w, k=1, distance_upper_bound=search_r + 0.05)
            far_mask = nn_dists > search_r
            if np.any(far_mask):
                pose_min_clear[far_mask] = np.minimum(pose_min_clear[far_mask], nn_dists[far_mask] - bound_r - half_vox)
            near_poses = np.flatnonzero(nn_dists <= search_r)
            if len(near_poses) > 0:
                cand_lists = non_env_tree.query_ball_point(box_ctrs_w[near_poses], r=search_r)
                for loc_i, c_idxs in enumerate(cand_lists):
                    if not c_idxs:
                        continue
                    pi = int(near_poses[loc_i])
                    c_pts = occ_non_env_eff[c_idxs]
                    d_box = _box_sdf_points(c_pts, box_ctrs_w[pi], rots_term[pi], box_h_loc) - half_vox
                    min_j = int(np.argmin(d_box))
                    c_min = float(d_box[min_j])
                    prev_c = float(pose_min_clear[pi])
                    if c_min < prev_c:
                        pose_min_clear[pi] = c_min
                    hits_b = d_box < s_margin
                    if np.any(hits_b):
                        # A pad margin can encounter a surface of unresolved attribution.
                        # A palm hit, an identified independent surface or a measured
                        # return inside a solid is conclusive regardless of attribution.
                        if not independent_hit:
                            on_pad = envelope.is_tip_contact or box_index < 2
                            independent_hit = (not on_pad or not np.all(unresolved[np.asarray(c_idxs)[hits_b]])
                                               or np.any(d_box[hits_b] <= -half_vox))
                        pose_occ_hits[pi] += int(np.sum(hits_b))
                        if pose_contact_xyz[pi] is None or c_min < prev_c:
                            pt_c = c_pts[min_j]
                            pose_contact_xyz[pi] = (float(pt_c[0]), float(pt_c[1]), float(pt_c[2]))
                            pose_contact_eid[pi] = owner_of_point_fn(pt_c)

    # 1b. Exact finger & palm non-penetration check against ALL target surface points (zero target exclusion!)
    target_tol = TARGET_SURFACE_FINGER_TOL_M if pts_are_unquantized else 0.0
    if len(target_surface_pts_w) > 0:
        for pi in range(p_term):
            R_p = rots_term[pi]
            t_p = trans_term[pi]
            pts_loc = (target_surface_pts_w - t_p[None, :]) @ R_p
            for f_c_loc, f_h_loc in finger_boxes_target:
                sdf_f = _signed_local_aabb_sdf(pts_loc, f_c_loc, f_h_loc)
                min_j = int(np.argmin(sdf_f))
                d_min = float(sdf_f[min_j])
                if d_min < float(pose_min_clear[pi]):
                    pose_min_clear[pi] = d_min
                hits_f = sdf_f < target_tol
                if np.any(hits_f):
                    independent_hit = True
                    pose_occ_hits[pi] += int(np.sum(hits_f))
                    if pose_contact_xyz[pi] is None or d_min <= 0.0:
                        pt_t = target_surface_pts_w[min_j]
                        pose_contact_xyz[pi] = (float(pt_t[0]), float(pt_t[1]), float(pt_t[2]))
                        pose_contact_eid[pi] = envelope.entity_id
            for wc in wrist_caps:
                sdf_w = _capsule_sdf_points(
                    pts_loc,
                    np.asarray(wc.p0_local_m, dtype=np.float64),
                    np.asarray(wc.p1_local_m, dtype=np.float64),
                    float(wc.radius_m),
                )
                min_j = int(np.argmin(sdf_w))
                d_min = float(sdf_w[min_j])
                if d_min < float(pose_min_clear[pi]):
                    pose_min_clear[pi] = d_min
                hits_w = sdf_w < target_tol
                if np.any(hits_w):
                    independent_hit = True
                    pose_occ_hits[pi] += int(np.sum(hits_w))
                    if pose_contact_xyz[pi] is None or d_min <= 0.0:
                        pt_t = target_surface_pts_w[min_j]
                        pose_contact_xyz[pi] = (float(pt_t[0]), float(pt_t[1]), float(pt_t[2]))
                        pose_contact_eid[pi] = envelope.entity_id

    # 1c. Exact finger & palm 8-corner support plane clearance check (matches _evaluate_6dof_finger_pads_world)
    if support_plane_z_m is not None and support_z_cutoff is None:
        sup_z_f = float(support_plane_z_m)
        corners_w = np.einsum("pij,kj->pki", rots_term, all_corners_loc) + trans_term[:, None, :]
        for pi in range(p_term):
            z_vals = corners_w[pi, :, 2]
            min_ci = int(np.argmin(z_vals))
            sup_clr = float(z_vals[min_ci] - sup_z_f)
            if sup_clr < float(pose_min_clear[pi]):
                pose_min_clear[pi] = sup_clr
            if sup_clr < MIN_SUPPORT_CORNER_CLEARANCE_M:
                independent_hit = True
                pose_occ_hits[pi] += 1
                if pose_contact_xyz[pi] is None:
                    c_pt = corners_w[pi, min_ci]
                    support_hits[pi] = True
                    pose_contact_xyz[pi] = (float(c_pt[0]), float(c_pt[1]), float(sup_z_f))
                    pose_contact_eid[pi] = None

    # 2. Calibrated ray-free observability + target-surface contact ray verification
    probes_all_t = np.einsum("pij,kj->pki", rots_term, term_probes_loc) + trans_term[:, None, :]
    n_qt = probes_all_t.shape[1]
    probes_flat_t = probes_all_t.reshape(-1, 3)
    free_flat_t, far_plane_t = _classify_probes_observed_free_detailed(
        probes_flat_t,
        active_views,
        ray_free_margin_m=ray_free_margin_m,
    )
    if active_robot_caps and active_views and np.any(~free_flat_t):
        unfree_idx = np.flatnonzero(~free_flat_t)
        rcap_pad = robot_capsule_pad_m(voxel_size_m)
        rcap_ok = _classify_probes_in_self_robot_capsules(
            probes_flat_t[unfree_idx],
            active_views,
            active_robot_caps,
            probe_strict_pad_m=max(0.006, 0.75 * float(voxel_size_m)),
            front_margin_pad_m=max(float(ray_free_margin_m) + 0.004, rcap_pad),
            ray_hit_pad_m=rcap_pad,
            robot_confirmed_globally=robot_confirmed_globally,
        )
        if np.any(rcap_ok):
            free_flat_t[unfree_idx[rcap_ok]] = True
    if support_z_cutoff is not None and active_views and np.any(~free_flat_t):
        unfree_idx = np.flatnonzero(~free_flat_t)
        cand_pts = probes_flat_t[unfree_idx]
        eff_sup_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
        in_band = (cand_pts[:, 2] >= eff_sup_z - 0.015) & (cand_pts[:, 2] <= float(support_z_cutoff) + float(ray_free_margin_m) + 0.005)
        if np.any(in_band):
            band_vis = _classify_probes_observed_free(cand_pts[in_band], active_views, ray_free_margin_m=-0.015)
            if np.any(band_vis):
                free_flat_t[unfree_idx[in_band][band_vis]] = True
    if region_free_memories and np.any(~free_flat_t):
        for rmem in region_free_memories:
            rviews = rmem.get("views")
            rb = rmem.get("bounds_xyz_m")
            if not rviews or rb is None or len(rb) < 6:
                continue
            rem_u = np.flatnonzero(~free_flat_t)
            if len(rem_u) == 0:
                break
            pts_u = probes_flat_t[rem_u]
            bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in rb[:6])
            in_rb = (
                (pts_u[:, 0] >= bx0) & (pts_u[:, 0] <= bx1)
                & (pts_u[:, 1] >= by0) & (pts_u[:, 1] <= by1)
                & (pts_u[:, 2] >= bz0) & (pts_u[:, 2] <= bz1)
            )
            if np.any(in_rb):
                sub_u = rem_u[in_rb]
                reg_free = _classify_probes_observed_free(probes_flat_t[sub_u], rviews, ray_free_margin_m=ray_free_margin_m)
                if np.any(reg_free):
                    free_flat_t[sub_u[reg_free]] = True
    if active_free_history and active_views and np.any(~free_flat_t):
        rem_h = np.flatnonzero(~free_flat_t)
        h_cleared, _ = classify_probes_free_from_registered_history(
            probes_flat_t[rem_h],
            active_views,
            active_free_history,
            active_robot_caps,
            ray_free_margin_m=ray_free_margin_m,
            voxel_size_m=voxel_size_m,
        )
        if np.any(h_cleared):
            free_flat_t[rem_h[h_cleared]] = True

    contact_cleared_probes = 0
    if len(target_contact_pts_w) > 0 and active_views and np.any(~free_flat_t):
        rem_c = np.flatnonzero(~free_flat_t)
        c_ok = _classify_probes_on_target_contact_surface(
            probes_flat_t[rem_c],
            active_views,
            envelope,
            target_contact_pts_w,
            voxel_size_m=voxel_size_m,
        )
        if np.any(c_ok):
            free_flat_t[rem_c[c_ok]] = True
            contact_cleared_probes = int(np.sum(c_ok))

    return {
        "independent_hit": independent_hit,
        "pose_min_clear": pose_min_clear,
        "pose_occ_hits": pose_occ_hits,
        "support_hits": support_hits,
        "pose_contact_xyz": pose_contact_xyz,
        "pose_contact_eid": pose_contact_eid,
        "free_by_pose": free_flat_t.reshape(p_term, n_qt),
        "probes_by_pose": probes_all_t,
        "far_plane_free_probes": int(far_plane_t),
        "contact_surface_cleared_probes": contact_cleared_probes,
    }


def identify_distal_gripper_link_indices(
    terminal_link_capsules_world: Sequence[Capsule3D],
    terminal_effector_pose_4x4: np.ndarray,
    envelope: ContactEnvelope3D,
) -> frozenset[int]:
    """Identify which world link capsules at the terminal frame belong to the distal gripper jaws/palm."""
    R_e = terminal_effector_pose_4x4[:3, :3]
    t_e = terminal_effector_pose_4x4[:3, 3]
    pad_l = float(envelope.finger_pad_length_m)
    max_r_xy = float(envelope.inner_jaw_half_x_m + envelope.finger_thickness_m + 0.038)
    distal: set[int] = set()
    for li, cap in enumerate(terminal_link_capsules_world):
        r = float(cap.radius_m)
        p0_loc = R_e.T @ (np.asarray(cap.p0_local_m, dtype=np.float64) - t_e)
        p1_loc = R_e.T @ (np.asarray(cap.p1_local_m, dtype=np.float64) - t_e)
        enters_jaw = max(float(p0_loc[2]), float(p1_loc[2])) > -(pad_l + r + 0.015)
        within_xy = max(float(np.hypot(p0_loc[0], p0_loc[1])), float(np.hypot(p1_loc[0], p1_loc[1]))) <= (max_r_xy + r)
        within_z = min(float(p0_loc[2]), float(p1_loc[2])) >= -0.24
        if enters_jaw and within_xy and within_z:
            distal.add(int(li))
    return frozenset(distal)


def dispatch_candidate_bound_terminal_clearance(
    *,
    contact_candidate_context: Mapping[str, Any],
    wps: Sequence[np.ndarray],
    waypoints_pos_only: bool,
    step_m: float,
    capsules: Sequence[Capsule3D],
    cap_radii: Sequence[float],
    cap_spines: Sequence[np.ndarray],
    cap_probes_local: np.ndarray,
    occ_keys_raw: np.ndarray,
    occ_xyz_raw: np.ndarray,
    in_ex_non_target: np.ndarray,
    payload_local: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    entity_states_3d: Mapping[str, ObjectState3D] | None,
    relation_edges: Sequence[Any] | None = None,
    entity_voxel_keys: Mapping[str, np.ndarray] | None,
    entity_surface_pts: Mapping[str, np.ndarray] | None,
    safety_margin_m: float,
    voxel_size_m: float,
    unknown_policy: str,
    min_observed_free_ratio: float,
    ray_free_margin_m: float,
    active_views: Sequence[CalibratedViewAdapter],
    start_tool_mask_fn: Callable[[np.ndarray], np.ndarray] | None,
    active_robot_caps: Sequence[Capsule3D],
    robot_confirmed_globally: bool,
    support_z_cutoff: float | None,
    support_plane_z_m: float | None,
    region_free_memories: Sequence[Mapping[str, Any]] | None,
    active_free_history: Mapping[str, tuple[CalibratedViewAdapter, ...]] | None,
    active_hist_inv: Mapping[str, str] | None,
    cursor: Any,
    resolved_version: int,
    t0: float,
) -> SweptCollisionVerdict:
    """Evaluate a candidate-bound ``SweptPathQuery`` (transit + contact-intended terminal segment)."""
    req_cand_id = str(contact_candidate_context.get("requested_candidate_id") or "")
    binding_error = contact_candidate_context.get("binding_error")
    binding_unknown_cause = str(
        contact_candidate_context.get("binding_unknown_cause") or "invalid_contact_candidate_binding"
    )
    cand_record = contact_candidate_context.get("candidate_record")
    jaw_pad_cal = contact_candidate_context.get("jaw_pad_calibration")

    half_vox = 0.5 * float(voxel_size_m)
    occ_xyz_base = occ_xyz_raw[~in_ex_non_target] if (len(occ_xyz_raw) > 0 and np.any(in_ex_non_target)) else occ_xyz_raw
    base_tree = (
        cKDTree(occ_xyz_base, balanced_tree=False, compact_nodes=False, leafsize=24)
        if len(occ_xyz_base) > 0
        else None
    )

    def _owner_of_point(pt_w: np.ndarray) -> str | None:
        key = _pack_voxel_keys(np.floor(pt_w.reshape(1, 3) / voxel_size_m))[0]
        owners = [eid for eid, keys in (entity_voxel_keys or {}).items() if key in keys]
        return str(owners[0]) if len(owners) == 1 else None

    # Handle 0-waypoint call when binding already failed (stale cursor or unknown candidate)
    if len(wps) == 0:
        can_repo, rec_role, rec_cid = summarize_camera_repositioning(active_views)
        err_r = str(binding_error or "contact_candidate_not_found_at_cursor")
        reobs = _build_clearance_reobservation_hint(
            query_label="Candidate-bound terminal trajectory",
            missing_evidence=(err_r,),
            unknown_cause=binding_unknown_cause,
            can_reposition=can_repo,
            rec_cam_role=rec_role,
            rec_cam_id=rec_cid,
            unobserved_centroid_xyz_m=(0.0, 0.0, 0.0),
        )
        return SweptCollisionVerdict(
            decision="unknown",
            cursor=cursor,
            safe_travel_fraction=0.0,
            safe_travel_distance_m=0.0,
            total_path_length_m=0.0,
            min_clearance_m=None,
            observed_free_ratio=0.0,
            first_blocking_segment=0,
            first_blocking_xyz_m=None,
            blocking_entity_id=None,
            segments=(),
            reobservation_hint=reobs,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            reason=err_r,
            metrics={
                "clearance_field_version": resolved_version,
                "contact_candidate_id": req_cand_id,
                "contact_candidate_binding_status": err_r,
                "unknown_cause": binding_unknown_cause,
            },
            unknown_cause=binding_unknown_cause,
            camera_repositioning_supported=can_repo,
            candidate_id=req_cand_id or None,
            excluded_contact_region=None,
        )

    seg_pairs = [(wps[i], wps[i + 1]) for i in range(len(wps) - 1)] if len(wps) > 1 else [(wps[0], wps[0])]
    cap_max_reach = max(
        (
            max(
                float(np.linalg.norm(np.asarray(c.p0_local_m, dtype=np.float64))),
                float(np.linalg.norm(np.asarray(c.p1_local_m, dtype=np.float64))),
            )
            + float(c.radius_m)
            for c in capsules
        ),
        default=0.025,
    )
    eff_r_rot = max(cap_max_reach, max(cap_radii))
    if payload_local is not None:
        center, _, half_extents, _ = payload_local
        eff_r_rot = max(eff_r_rot, float(np.linalg.norm(center) + np.linalg.norm(half_extents)))
    seg_meta: list[tuple[int, int, int, np.ndarray, float, float]] = []
    rot_chunks: list[np.ndarray] = []
    trans_chunks: list[np.ndarray] = []
    cursor_p = 0
    total_length = 0.0
    for seg_idx, (T0_s, T1_s) in enumerate(seg_pairs):
        rots_s, trans_s, alphas_s, seg_len = _interpolate_se3_segment(
            T0_s,
            T1_s,
            step_m=step_m,
            held_radius_m=eff_r_rot,
        )
        n_p = len(alphas_s)
        seg_meta.append((seg_idx, cursor_p, cursor_p + n_p, alphas_s, total_length, seg_len))
        rot_chunks.append(rots_s)
        trans_chunks.append(trans_s)
        cursor_p += n_p
        total_length += seg_len

    rots_all = np.concatenate(rot_chunks, axis=0)
    trans_all = np.concatenate(trans_chunks, axis=0)
    p_tot = len(trans_all)

    envelope: ContactEnvelope3D | None = None
    first_term_seg: int | None = None
    p_term_start: int | None = None
    goal_pos_err: float | None = None
    goal_rot_err: float | None = None
    if binding_error is None and isinstance(cand_record, Mapping):
        recorded_convention = str(cand_record.get("grasp_frame_convention") or GRASP_FRAME_CONVENTION)
        if recorded_convention != GRASP_FRAME_CONVENTION:
            binding_error = "grasp_frame_convention_mismatch"
            binding_unknown_cause = "invalid_contact_candidate_binding"
        else:
            envelope = build_contact_envelope_3d(
                cand_record,
                voxel_size_m=voxel_size_m,
                safety_margin_m=safety_margin_m,
                jaw_pad_calibration=jaw_pad_cal,
            )
            first_term_seg, p_term_start, wp_err = resolve_terminal_corridor_pose_slice(
                rots_all,
                trans_all,
                seg_meta,
                envelope,
                waypoints_pos_only=waypoints_pos_only,
            )
            if wp_err is not None:
                binding_error = wp_err
                binding_unknown_cause = "invalid_contact_candidate_binding"
    if envelope is not None and len(trans_all) > 0:
        goal_pos_err = float(np.linalg.norm(trans_all[-1] - envelope.grasp_pose_4x4[:3, 3]))
        goal_rot_err, _ = _so3_relative_angle_and_axis(rots_all[-1], envelope.grasp_pose_4x4[:3, :3])

    p_transit_end = p_term_start if (binding_error is None and p_term_start is not None) else p_tot

    pose_min_clear = np.full((p_tot,), np.inf, dtype=np.float64)
    pose_occ_hits = np.zeros((p_tot,), dtype=np.int32)
    pose_contact_xyz: list[tuple[float, float, float] | None] = [None] * p_tot
    pose_contact_eid: list[str | None] = [None] * p_tot
    support_hits = np.zeros(p_tot, dtype=bool)
    payload_hits = np.zeros(p_tot, dtype=bool)
    pose_free_list: list[np.ndarray] = [np.zeros((1,), dtype=bool)] * p_tot
    pose_probes_list: list[np.ndarray] = [np.zeros((0, 3), dtype=np.float64)] * p_tot
    far_plane_total = 0

    # 1. Conservative tool_capsule evaluation on ALL transit poses [0, p_transit_end)
    if p_transit_end > 0:
        rots_tr = rots_all[:p_transit_end]
        trans_tr = trans_all[:p_transit_end]
        if base_tree is not None:
            for spine_loc, rad in zip(cap_spines, cap_radii):
                k_len = len(spine_loc)
                pts_w = np.einsum("pij,kj->pki", rots_tr, spine_loc) + trans_tr[:, None, :]
                dub = max(0.10, float(rad) + float(safety_margin_m) + half_vox + 0.05)
                dists, idxs = base_tree.query(pts_w.reshape(-1, 3), k=1, distance_upper_bound=dub)
                clrs = (dists - float(rad) - half_vox).reshape(p_transit_end, k_len)
                idxs_2d = idxs.reshape(p_transit_end, k_len)
                for pi in range(p_transit_end):
                    arg_m = int(np.argmin(clrs[pi]))
                    c_min = float(clrs[pi, arg_m])
                    prev_c = float(pose_min_clear[pi])
                    if c_min < prev_c:
                        pose_min_clear[pi] = c_min
                    hits = clrs[pi] < float(safety_margin_m)
                    if np.any(hits):
                        pose_occ_hits[pi] += int(np.sum(hits))
                        c_i = int(idxs_2d[pi, arg_m])
                        if c_i < len(occ_xyz_base) and (pose_contact_xyz[pi] is None or c_min < prev_c):
                            pt_c = occ_xyz_base[c_i]
                            pose_contact_xyz[pi] = (float(pt_c[0]), float(pt_c[1]), float(pt_c[2]))
                            pose_contact_eid[pi] = _owner_of_point(pt_c)

        probes_tr = np.einsum("pij,kj->pki", rots_tr, cap_probes_local) + trans_tr[:, None, :]
        n_q_tr = probes_tr.shape[1]
        probes_tr_flat = probes_tr.reshape(-1, 3)
        free_tr_flat, fp_tr = _classify_probes_observed_free_detailed(
            probes_tr_flat,
            active_views,
            ray_free_margin_m=ray_free_margin_m,
        )
        far_plane_total += int(fp_tr)
        if start_tool_mask_fn is not None and active_views and np.any(~free_tr_flat):
            unfree_idx = np.flatnonzero(~free_tr_flat)
            in_t0 = start_tool_mask_fn(probes_tr_flat[unfree_idx])
            if np.any(in_t0) and any(v.exclude_mask is not None for v in active_views):
                t0_idx = unfree_idx[in_t0]
                t0_ok = _classify_probes_in_localized_exclude_mask(
                    probes_tr_flat[t0_idx],
                    active_views,
                    max_depth_behind_m=max(0.05, max(cap_radii) + 0.03),
                    ray_free_margin_m=ray_free_margin_m,
                )
                if np.any(t0_ok):
                    free_tr_flat[t0_idx[t0_ok]] = True
        if active_robot_caps and active_views and np.any(~free_tr_flat):
            unfree_idx = np.flatnonzero(~free_tr_flat)
            rcap_pad = robot_capsule_pad_m(voxel_size_m)
            rcap_ok = _classify_probes_in_self_robot_capsules(
                probes_tr_flat[unfree_idx],
                active_views,
                active_robot_caps,
                probe_strict_pad_m=max(0.006, 0.75 * float(voxel_size_m)),
                front_margin_pad_m=max(float(ray_free_margin_m) + 0.004, rcap_pad),
                ray_hit_pad_m=rcap_pad,
                robot_confirmed_globally=robot_confirmed_globally,
            )
            if np.any(rcap_ok):
                free_tr_flat[unfree_idx[rcap_ok]] = True
        if support_z_cutoff is not None and active_views and np.any(~free_tr_flat):
            unfree_idx = np.flatnonzero(~free_tr_flat)
            cand_pts = probes_tr_flat[unfree_idx]
            eff_sup_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
            in_band = (cand_pts[:, 2] >= eff_sup_z - 0.015) & (cand_pts[:, 2] <= float(support_z_cutoff) + float(ray_free_margin_m) + 0.005)
            if np.any(in_band):
                band_vis = _classify_probes_observed_free(cand_pts[in_band], active_views, ray_free_margin_m=-0.015)
                if np.any(band_vis):
                    free_tr_flat[unfree_idx[in_band][band_vis]] = True
        if region_free_memories and np.any(~free_tr_flat):
            for rmem in region_free_memories:
                rviews = rmem.get("views")
                rb = rmem.get("bounds_xyz_m")
                if not rviews or rb is None or len(rb) < 6:
                    continue
                rem_u = np.flatnonzero(~free_tr_flat)
                if len(rem_u) == 0:
                    break
                pts_u = probes_tr_flat[rem_u]
                bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in rb[:6])
                in_rb = (
                    (pts_u[:, 0] >= bx0) & (pts_u[:, 0] <= bx1)
                    & (pts_u[:, 1] >= by0) & (pts_u[:, 1] <= by1)
                    & (pts_u[:, 2] >= bz0) & (pts_u[:, 2] <= bz1)
                )
                if np.any(in_rb):
                    sub_u = rem_u[in_rb]
                    reg_free = _classify_probes_observed_free(probes_tr_flat[sub_u], rviews, ray_free_margin_m=ray_free_margin_m)
                    if np.any(reg_free):
                        free_tr_flat[sub_u[reg_free]] = True
        if active_free_history and active_views and np.any(~free_tr_flat):
            rem_h = np.flatnonzero(~free_tr_flat)
            h_ok, _ = classify_probes_free_from_registered_history(
                probes_tr_flat[rem_h],
                active_views,
                active_free_history,
                active_robot_caps,
                ray_free_margin_m=ray_free_margin_m,
                voxel_size_m=voxel_size_m,
            )
            if np.any(h_ok):
                free_tr_flat[rem_h[h_ok]] = True

        free_tr_2d = free_tr_flat.reshape(p_transit_end, n_q_tr)
        for pi in range(p_transit_end):
            pose_free_list[pi] = free_tr_2d[pi]
            pose_probes_list[pi] = probes_tr[pi]

    # 2. Candidate-bound open-gripper evaluation on terminal poses [p_term_start, p_tot)
    excl_region_dict: dict[str, Any] | None = None
    excluded_contact_voxels = 0
    attached_ids: tuple[str, ...] = ()
    attached_rejected: tuple[dict[str, Any], ...] = ()
    contact_surface_cleared_probes = 0
    voxel_owner = ""
    independent_hit = bool(np.any(pose_occ_hits))  # Transit never has contact permission.

    if binding_error is None and envelope is not None and p_term_start is not None and isinstance(cand_record, Mapping):
        voxel_owner = resolve_linked_voxel_owner(envelope.entity_id, entity_voxel_keys, entity_states_3d)
        attached_ids, attached_rejected = resolve_attached_residual_ids(
            envelope.entity_id, relation_edges, entity_states_3d
        )
        in_target_owned, target_surface_pts_w, pts_unquantized = resolve_target_owned_voxels_and_points(
            entity_id=voxel_owner,
            occ_keys_raw=occ_keys_raw,
            occ_xyz=occ_xyz_raw,
            in_ex_base=in_ex_non_target,
            entity_voxel_keys=entity_voxel_keys,
            entity_surface_pts=entity_surface_pts,
            cand_record=cand_record,
            voxel_size_m=voxel_size_m,
        )
        in_env_occ = envelope.contains_points_world(occ_xyz_raw) if len(occ_xyz_raw) > 0 else np.zeros((0,), dtype=bool)
        patch_keys = cand_record.get("contact_patch_voxel_keys", ()) if cand_record.get("decision") in ("clear", "blocked") else ()
        in_contact_excl = in_target_owned & in_env_occ & np.isin(occ_keys_raw, patch_keys)
        excluded_contact_voxels = int(np.sum(in_contact_excl))
        target_contact_pts_w = occ_xyz_raw[in_contact_excl]
        occ_non_env = (
            occ_xyz_raw[~(in_ex_non_target | in_contact_excl)]
            if len(occ_xyz_raw) > 0
            else occ_xyz_raw
        )
        eff_sup_z = (
            float(support_plane_z_m)
            if support_plane_z_m is not None
            else envelope.support_plane_z_m
        )
        unresolved_keys = np.empty(0, dtype=np.int64)
        unresolved_sources = []
        if cand_record.get("decision") == "unknown":
            unresolved_keys = occ_keys_raw[in_env_occ & ~in_ex_non_target]
            # Co-membership with an identified foreign object supplies an independent
            # witness even if the same cell also belongs to the target or a residual.
            for owner, keys in (entity_voxel_keys or {}).items():
                if owner != voxel_owner and not getattr((entity_states_3d or {}).get(owner), "is_residual", False):
                    unresolved_keys = np.setdiff1d(unresolved_keys, keys)
            unresolved_sources = sorted(owner for owner, keys in (entity_voxel_keys or {}).items()
                                        if len(np.intersect1d(unresolved_keys, keys)))
        term_eval = evaluate_terminal_open_gripper_poses(
            rots_term=rots_all[p_term_start:],
            trans_term=trans_all[p_term_start:],
            capsules=capsules,
            envelope=envelope,
            occ_xyz_non_envelope=occ_non_env,
            unresolved_keys=unresolved_keys,
            target_surface_pts_w=target_surface_pts_w,
            pts_are_unquantized=pts_unquantized,
            target_contact_pts_w=target_contact_pts_w,
            voxel_size_m=voxel_size_m,
            safety_margin_m=safety_margin_m,
            ray_free_margin_m=ray_free_margin_m,
            support_plane_z_m=eff_sup_z,
            support_z_cutoff=support_z_cutoff,
            active_views=active_views,
            active_robot_caps=active_robot_caps,
            robot_confirmed_globally=robot_confirmed_globally,
            region_free_memories=region_free_memories,
            active_free_history=active_free_history,
            owner_of_point_fn=_owner_of_point,
        )
        independent_hit |= bool(term_eval["independent_hit"])
        # At closure the inner pad faces travel from the open aperture to the measured
        # contact span. An earlier return in that strip cannot be the intended contact.
        if not envelope.is_tip_contact and len(occ_non_env):
            local = (occ_non_env - trans_all[-1]) @ rots_all[-1]
            half_span = float(cand_record.get("measured_contact_span_m") or 0.0) / 2
            strikes = (np.abs(local[:, 0]) >= half_span) & (np.abs(local[:, 0]) <= envelope.inner_jaw_half_x_m)
            strikes &= np.abs(local[:, 1] - envelope.y_center_local_m) <= envelope.pad_width_y_m / 2
            strikes &= (local[:, 2] >= envelope.pad_back_z_m) & (local[:, 2] <= envelope.tip_overhang_z_m)
            for idx in np.flatnonzero(strikes):
                hit = occ_non_env[idx]
                owner = _owner_of_point(hit)
                key = _pack_voxel_keys(np.floor(hit.reshape(1, 3) / voxel_size_m))[0]
                # Shared cells keep a collision witness without inventing a unique owner.
                has_foreign_owner = any(
                    eid != voxel_owner and key in keys
                    and not getattr((entity_states_3d or {}).get(eid), "is_residual", False)
                    for eid, keys in (entity_voxel_keys or {}).items()
                ) if owner is None else False
                state = (entity_states_3d or {}).get(owner)
                if ((owner is None and not has_foreign_owner)
                        or (owner != voxel_owner and getattr(state, "is_residual", False))):
                    binding_error = "contact_region_unresolved"
                    binding_unknown_cause = "unproven_continuous_clearance"
                    continue
                if (key not in unresolved_keys or owner != voxel_owner
                        or abs(local[idx, 0]) > half_span + half_vox):
                    independent_hit = True
                term_eval["pose_occ_hits"][-1] += 1
                term_eval["pose_min_clear"][-1] = min(0.0, term_eval["pose_min_clear"][-1])
                term_eval["support_hits"][-1] = False
                term_eval["pose_contact_xyz"][-1] = tuple(float(v) for v in hit)
                term_eval["pose_contact_eid"][-1] = owner
                break
        support_hits[p_term_start:] = term_eval["support_hits"]
        pose_min_clear[p_term_start:] = term_eval["pose_min_clear"]
        pose_occ_hits[p_term_start:] = term_eval["pose_occ_hits"]
        for loc_i in range(p_tot - p_term_start):
            gi = p_term_start + loc_i
            pose_contact_xyz[gi] = term_eval["pose_contact_xyz"][loc_i]
            hit_eid = term_eval["pose_contact_eid"][loc_i]
            if (
                hit_eid is not None
                and voxel_owner
                and voxel_owner != envelope.entity_id
                and str(hit_eid) == voxel_owner
            ):
                hit_eid = envelope.entity_id
            pose_contact_eid[gi] = hit_eid
            pose_free_list[gi] = term_eval["free_by_pose"][loc_i]
            pose_probes_list[gi] = term_eval["probes_by_pose"][loc_i]
        far_plane_total += int(term_eval["far_plane_free_probes"])
        contact_surface_cleared_probes = int(term_eval["contact_surface_cleared_probes"])
        if not excluded_contact_voxels:
            binding_error = "contact_region_unresolved"
            binding_unknown_cause = "unproven_continuous_clearance"
        excl_region_dict = envelope.to_excluded_region_dict(excluded_contact_voxels)
        if cand_record.get("contact_patch_missing_evidence"):
            excl_region_dict["missing_evidence"] = list(cand_record["contact_patch_missing_evidence"])
        if unresolved_sources:
            excl_region_dict["unresolved_surface_entity_ids"] = unresolved_sources
        excl_region_dict["exclusion_resolved"] = binding_error is None
        excl_region_dict["attribution_status"] = "unresolved" if binding_error == "contact_region_unresolved" else "attributed"
        if binding_error:
            excl_region_dict["binding_error"] = binding_error
        excl_region_dict["attached_entity_ids"] = list(attached_ids)
        excl_region_dict["attached_excluded_voxels"] = 0
        if attached_rejected:
            excl_region_dict["rejected_attachment_candidates"] = [dict(r) for r in attached_rejected]
        if voxel_owner and voxel_owner != envelope.entity_id:
            excl_region_dict["voxel_owner_entity_id"] = voxel_owner
            excl_region_dict["alias_entity_ids"] = [voxel_owner]

        if binding_error is None and cand_record.get("decision") == "blocked":
            # Replay the witnessed collision with its real patch. A diagnostic
            # candidate cannot become an executable certificate on another path.
            binding_error = "contact_candidate_terminal_sweep_blocked"
            binding_unknown_cause = "invalid_contact_candidate_binding"

    if payload_local is not None:
        # Contact permission applies to the bound tool, never to a carried object.
        center, orientation, half_extents, probes_local = payload_local
        probes = np.einsum("pij,kj->pki", rots_all, probes_local) + trans_all[:, None, :]
        free, far_count = _classify_probes_observed_free_detailed(
            probes.reshape(-1, 3), active_views, ray_free_margin_m=ray_free_margin_m
        )
        far_plane_total += int(far_count)
        free = free.reshape(probes.shape[:2])
        radius = float(np.linalg.norm(half_extents)) + safety_margin_m + half_vox
        centers = rots_all @ center + trans_all
        payload_support_z = support_plane_z_m
        if payload_support_z is None and envelope is not None:
            payload_support_z = envelope.support_plane_z_m
        for i, ctr in enumerate(centers):
            pose_probes_list[i] = np.vstack((pose_probes_list[i], probes[i]))
            pose_free_list[i] = np.concatenate((pose_free_list[i], free[i]))
            rotation = rots_all[i] @ orientation
            if payload_support_z is not None:
                bottom = ctr[2] - np.abs(rotation[2]) @ half_extents
                gap = bottom - payload_support_z
                pose_min_clear[i] = min(pose_min_clear[i], gap)
                if gap < safety_margin_m:
                    independent_hit = True
                    pose_occ_hits[i] += 1
                    payload_hits[i] = support_hits[i] = True
                    pose_contact_xyz[i] = (float(ctr[0]), float(ctr[1]), float(bottom))
                    pose_contact_eid[i] = None
            if base_tree is None:
                continue
            nearby = base_tree.query_ball_point(ctr, radius)
            if nearby:
                points = occ_xyz_base[nearby]
                gaps = _box_sdf_points(points, ctr, rotation, half_extents) - half_vox
                nearest = int(np.argmin(gaps))
                pose_min_clear[i] = min(pose_min_clear[i], gaps[nearest])
                if gaps[nearest] < safety_margin_m:
                    independent_hit = True
                    pose_occ_hits[i] += int(np.sum(gaps < safety_margin_m))
                    payload_hits[i] = True
                    support_hits[i] = False
                    pose_contact_xyz[i] = tuple(points[nearest])
                    pose_contact_eid[i] = _owner_of_point(points[nearest])

    # 3. Aggregate per-segment verdicts with strict tri-state priority: blocked > unknown > clear
    first_collision_seg: int | None = None
    first_collision_sample: float | None = None
    first_unobserved_sample: float | None = None
    first_collision_dist: float | None = None
    first_collision_xyz: tuple[float, float, float] | None = None
    first_collision_eid: str | None = None
    first_hit_pose: int | None = None
    first_unknown_seg: int | None = None
    first_unknown_dist: float | None = None
    global_min_clear: float | None = float(pose_min_clear.min()) if np.isfinite(pose_min_clear).any() else None

    total_probes_all = 0
    free_probes_all = 0
    unobserved_pocket_pts: list[np.ndarray] = []
    all_unobs_chunks: list[np.ndarray] = []
    seg_results: list[SweptSegmentResult] = []

    for seg_idx, p0_i, p1_i, alphas, seg_start_dist, seg_len in seg_meta:
        n_poses = p1_i - p0_i
        seg_c_arr = pose_min_clear[p0_i:p1_i]
        seg_min_clear: float | None = float(seg_c_arr.min()) if np.isfinite(seg_c_arr).any() else None
        seg_hits_arr = pose_occ_hits[p0_i:p1_i]
        seg_occ_hits = int(np.sum(seg_hits_arr))
        seg_first_contact: tuple[float, float, float] | None = None
        seg_block_eid: str | None = None
        seg_blocked_alpha: float | None = None

        hit_local = np.flatnonzero(seg_hits_arr > 0)
        if len(hit_local) > 0:
            first_p_loc = int(hit_local[0])
            seg_blocked_alpha = float(alphas[first_p_loc])
            seg_first_contact = pose_contact_xyz[p0_i + first_p_loc]
            seg_block_eid = pose_contact_eid[p0_i + first_p_loc]

        seg_free_cnt = 0
        seg_tot_cnt = 0
        seg_pose_ratios = np.ones((n_poses,), dtype=np.float64)
        for loc_p in range(n_poses):
            pf = pose_free_list[p0_i + loc_p]
            pp = pose_probes_list[p0_i + loc_p]
            fc = int(np.sum(pf))
            tc = int(pf.size)
            seg_free_cnt += fc
            seg_tot_cnt += tc
            seg_pose_ratios[loc_p] = fc / float(max(1, tc))
            if fc < tc and len(pp) == tc:
                all_unobs_chunks.append(pp[~pf])

        total_probes_all += seg_tot_cnt
        free_probes_all += seg_free_cnt
        seg_unobs_cnt = seg_tot_cnt - seg_free_cnt
        seg_free_ratio = seg_free_cnt / float(max(1, seg_tot_cnt))

        unobs_poses = np.flatnonzero(seg_pose_ratios < float(min_observed_free_ratio))
        seg_unobs_alpha = float(alphas[int(unobs_poses[0])]) if len(unobs_poses) else None
        if first_unobserved_sample is None and seg_unobs_alpha is not None:
            first_unobserved_sample = seg_start_dist + seg_unobs_alpha * seg_len
        for up_i in unobs_poses:
            pf_u = pose_free_list[p0_i + int(up_i)]
            pp_u = pose_probes_list[p0_i + int(up_i)]
            if len(pp_u) == len(pf_u) and np.any(~pf_u):
                unobserved_pocket_pts.append(pp_u[~pf_u])

        if seg_blocked_alpha is not None:
            seg_status = "blocked"
        elif binding_error is not None and seg_idx == len(seg_meta) - 1:
            seg_status = "unknown"
        elif seg_free_ratio < float(min_observed_free_ratio) or seg_unobs_alpha is not None:
            seg_status = "unknown"
        else:
            seg_status = "clear"

        seg_results.append(
            SweptSegmentResult(
                segment_index=seg_idx,
                status=seg_status,
                min_clearance_m=seg_min_clear,
                observed_free_ratio=seg_free_ratio,
                occupied_voxel_count=seg_occ_hits,
                unobserved_voxel_count=seg_unobs_cnt,
                first_contact_xyz_m=seg_first_contact,
                blocking_entity_id=seg_block_eid,
            )
        )

        if seg_blocked_alpha is not None and first_collision_seg is None:
            prev_alpha = max(0.0, seg_blocked_alpha - (1.0 / max(1, n_poses - 1)))
            first_collision_seg = seg_idx
            first_collision_sample = seg_start_dist + seg_blocked_alpha * seg_len
            first_collision_dist = seg_start_dist + prev_alpha * seg_len
            first_collision_xyz = seg_first_contact
            first_collision_eid = seg_block_eid
            first_hit_pose = p0_i + first_p_loc

        if (
            unknown_policy == "conservative"
            and first_unknown_seg is None
            and (
                seg_free_ratio < float(min_observed_free_ratio)
                or seg_unobs_alpha is not None
                or (binding_error is not None and seg_idx == len(seg_meta) - 1)
            )
        ):
            stop_alpha = seg_unobs_alpha if seg_unobs_alpha is not None else 0.0
            prev_alpha = max(0.0, stop_alpha - (1.0 / max(1, n_poses - 1)))
            first_unknown_seg = seg_idx
            first_unknown_dist = seg_start_dist + prev_alpha * seg_len

    overall_free_ratio = free_probes_all / float(max(1, total_probes_all))
    can_reposition, rec_cam_role, rec_cam_id = summarize_camera_repositioning(active_views)
    rcap_occ_pad = robot_capsule_pad_m(voxel_size_m)
    all_unobs_pts = np.vstack(all_unobs_chunks) if all_unobs_chunks else np.zeros((0, 3), dtype=np.float64)

    if len(all_unobs_pts) > 0 and active_views:
        _, all_unobs_counts = _classify_unobserved_probes_cause(
            all_unobs_pts,
            active_views,
            ray_free_margin_m=ray_free_margin_m,
            robot_capsules=active_robot_caps,
            ray_hit_pad_m=rcap_occ_pad,
        )
        self_occluded_ratio = all_unobs_counts["robot_self_occlusion"] / float(max(1, total_probes_all))
        ext_occ_ratio = all_unobs_counts["foreground_occlusion"] / float(max(1, total_probes_all))
    else:
        self_occluded_ratio = 0.0
        ext_occ_ratio = 0.0

    unknown_cause: str | None = None
    unknown_cause_counts: dict[str, int] | None = None
    reobs_hint: dict[str, Any] | None = None

    if first_collision_seg is not None:
        overall_decision = "blocked"
        overall_reason = "swept_volume_collision_with_measured_surface"
        first_block_seg: int | None = first_collision_seg
        first_block_xyz: tuple[float, float, float] | None = first_collision_xyz
        blocking_eid: str | None = first_collision_eid
        assert first_collision_dist is not None
        safe_dist = min(first_collision_dist, first_unknown_dist) if (unknown_policy == "conservative" and first_unknown_dist is not None) else first_collision_dist
    elif binding_error is not None:
        # Fail closed: stale cursor, missing/uncertified candidate, or unbound waypoints NEVER certify clear!
        overall_decision = "unknown"
        overall_reason = str(binding_error)
        unknown_cause = binding_unknown_cause
        first_block_seg = len(seg_meta) - 1
        first_block_xyz = None
        blocking_eid = None
        safe_dist = first_unknown_dist if first_unknown_dist is not None else 0.0
        u_ctr = tuple(float(v) for v in wps[-1][:3, 3])
        reobs_hint = _build_clearance_reobservation_hint(
            query_label="Candidate-bound terminal trajectory",
            missing_evidence=(str(binding_error),),
            unknown_cause=binding_unknown_cause,
            can_reposition=can_reposition,
            rec_cam_role=rec_cam_role,
            rec_cam_id=rec_cam_id,
            unobserved_centroid_xyz_m=u_ctr,
        )
    elif (
        (unknown_policy == "conservative" and (first_unknown_seg is not None or overall_free_ratio < float(min_observed_free_ratio)))
        or (unknown_policy == "allow_unknown_with_ratio" and overall_free_ratio < float(min_observed_free_ratio))
    ):
        overall_decision = "unknown"
        overall_reason = (
            "swept_corridor_enters_unobserved_or_occluded_space"
            if (unknown_policy == "conservative" and first_unknown_seg is not None)
            else "insufficient_observed_free_coverage"
        )
        first_block_seg = first_unknown_seg if unknown_policy == "conservative" else None
        first_block_xyz = None
        blocking_eid = None
        safe_dist = first_unknown_dist if (unknown_policy == "conservative" and first_unknown_dist is not None) else 0.0
        if unobserved_pocket_pts:
            all_u = np.vstack(unobserved_pocket_pts)
            u_ctr = tuple(float(v) for v in np.median(all_u, axis=0))
        else:
            u_ctr = tuple(float(v) for v in wps[-1][:3, 3])
            all_u = np.asarray([u_ctr], dtype=np.float64)
        unknown_cause, unknown_cause_counts = _classify_unobserved_probes_cause(
            all_u,
            active_views,
            ray_free_margin_m=ray_free_margin_m,
            robot_capsules=active_robot_caps,
            ray_hit_pad_m=rcap_occ_pad,
        )
        reobs_hint = _build_clearance_reobservation_hint(
            query_label="Candidate-bound terminal trajectory",
            missing_evidence=("unobserved_swept_corridor_volume",),
            unknown_cause=unknown_cause,
            can_reposition=can_reposition,
            rec_cam_role=rec_cam_role,
            rec_cam_id=rec_cam_id,
            unobserved_centroid_xyz_m=u_ctr,
        )
    else:
        overall_decision = "clear"
        overall_reason = "candidate_bound_terminal_contact_certified_clear"
        first_block_seg = None
        first_block_xyz = None
        blocking_eid = None
        safe_dist = total_length

    if overall_decision == "unknown" and binding_error == "contact_region_unresolved" and cand_record:
        if cand_record.get("contact_observation_hint"):
            reobs_hint = dict(cand_record["contact_observation_hint"])

    # A pose that misses the certified grasp must not be reported as a collision with
    # that same target. The solid tool capsule overlaps the target whenever the waypoint
    # is near it, so without this gate an IK drift is indistinguishable from contact.
    _pose_gate = (
        "grasp_frame_convention_mismatch",
        "terminal_waypoint_position_mismatch",
        "terminal_waypoint_orientation_mismatch",
    )
    bound_target = str(cand_record.get("entity_id") or "") if isinstance(cand_record, Mapping) else ""
    if (
        overall_decision == "blocked"
        and binding_error
        and any(str(binding_error).startswith(prefix) for prefix in _pose_gate)
        and (blocking_eid is None or not bound_target or blocking_eid == bound_target)
    ):
        overall_decision = "unknown"
        overall_reason = str(binding_error)
        unknown_cause = binding_unknown_cause or "invalid_contact_candidate_binding"
        blocking_eid = None
        first_block_xyz = None

    safe_frac = float(np.clip((safe_dist / total_length) if total_length > 1e-9 else (1.0 if overall_decision == "clear" else 0.0), 0.0, 1.0))
    goal_ref_xyz = wps[-1][:3, 3]
    collision_phase, dist_to_goal_m = _classify_swept_collision_phase(
        first_block_xyz if overall_decision == "blocked" else None,
        first_block_seg if overall_decision == "blocked" else None,
        first_collision_dist if overall_decision == "blocked" else None,
        goal_ref_xyz=goal_ref_xyz,
        total_length_m=total_length,
        num_segments=len(seg_pairs),
        exclude_goal_radius_m=0.0,
        max_capsule_radius_m=max(cap_radii),
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    verdict_metrics: dict[str, Any] = {
        "clearance_field_version": resolved_version,
        "occupied_voxel_count": int(len(occ_xyz_base)),
        "contact_candidate_id": req_cand_id,
        "contact_candidate_binding_status": "certified_bound" if binding_error is None else str(binding_error),
        "grasp_frame_convention": (
            envelope.frame_convention
            if envelope is not None
            else (str(cand_record.get("grasp_frame_convention")) if isinstance(cand_record, Mapping) and cand_record.get("grasp_frame_convention") else None)
        ),
        "terminal_goal_position_error_m": None if goal_pos_err is None else round(float(goal_pos_err), 5),
        "terminal_goal_rotation_error_rad": None if goal_rot_err is None else round(float(goal_rot_err), 5),
        "excluded_contact_voxel_count": int(excluded_contact_voxels),
        "contact_surface_cleared_probe_count": int(contact_surface_cleared_probes),
        "first_terminal_segment_index": first_term_seg,
        "collision_phase": collision_phase,
        "distance_to_goal_m": round(float(dist_to_goal_m), 5) if dist_to_goal_m is not None else None,
        "unknown_cause": unknown_cause,
        "self_occluded_ratio": round(float(self_occluded_ratio), 5),
        "external_foreground_occluded_ratio": round(float(ext_occ_ratio), 5),
        "camera_repositioning_supported": can_reposition,
        "observed_free_far_plane_probes": int(far_plane_total),
        "far_plane_free_space_used": bool(far_plane_total > 0),
        "history_invalidations": dict(active_hist_inv or {}),
        "fabricated_depth": False,
        "active_camera_count": len(active_views),
        "unknown_policy": unknown_policy,
        "min_observed_free_ratio": float(min_observed_free_ratio),
        "safety_margin_m": float(safety_margin_m),
    }
    if unknown_cause_counts is not None:
        verdict_metrics["unknown_cause_counts"] = unknown_cause_counts

    if cand_record and cand_record.get("contact_certification_outcome"):
        verdict_metrics["contact_certification_outcome"] = cand_record["contact_certification_outcome"]
    if overall_decision == "blocked" and first_hit_pose is not None:
        if support_hits[first_hit_pose]:
            surface = "support_plane"
        elif first_collision_eid is not None:
            surface = "attributed_measured_surface"
        else:
            key = _pack_voxel_keys(np.floor(np.asarray(first_collision_xyz).reshape(1, 3) / voxel_size_m))[0]
            owners = [owner for owner, keys in (entity_voxel_keys or {}).items() if key in keys]
            surface = "contested_measured_surface" if len(owners) > 1 else "unattributed_measured_surface"
        verdict_metrics["blocking_surface"] = surface
        verdict_metrics["blocking_body"] = "payload" if payload_hits[first_hit_pose] else "tool"

    return SweptCollisionVerdict(
        decision=overall_decision,
        attachment_dependent=binding_error == "contact_region_unresolved" and not independent_hit,
        first_collision_path_distance_m=first_collision_sample,
        first_unobserved_path_distance_m=first_unobserved_sample,
        cursor=cursor,
        safe_travel_fraction=safe_frac,
        safe_travel_distance_m=float(safe_dist),
        total_path_length_m=float(total_length),
        min_clearance_m=global_min_clear,
        observed_free_ratio=overall_free_ratio,
        first_blocking_segment=first_block_seg,
        first_blocking_xyz_m=first_block_xyz,
        blocking_entity_id=blocking_eid,
        segments=tuple(seg_results),
        reobservation_hint=reobs_hint,
        latency_ms=elapsed_ms,
        reason=overall_reason,
        metrics=verdict_metrics,
        collision_phase=collision_phase,
        distance_to_goal_m=dist_to_goal_m,
        unknown_cause=unknown_cause,
        camera_repositioning_supported=can_reposition,
        candidate_id=envelope.candidate_id if (binding_error is None and envelope is not None) else (req_cand_id or None),
        excluded_contact_region=excl_region_dict,
    )
