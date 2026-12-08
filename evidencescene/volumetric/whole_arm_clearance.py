"""Whole-arm swept collision & tri-state epistemic clearance evaluation.

Evaluates a sequence of FK world-frame link-capsule keyframes (plus an optional rigidly
carried ``held_obb`` moved by per-frame ``effector_poses_world``) against a cursor-pinned
``VolumetricClearanceField`` snapshot.

Key invariants:
  - All keyframes MUST contain the exact same non-zero capsule count (fail-fast ``ValueError``).
  - Measured collision (arm link OR carried ``held_obb``) strictly dominates ``unknown``.
  - Linear endpoint interpolation between keyframes is guarded by ``max_link_rotation_rad``;
    under conservative policy, exceeding the chord-cutting bound fails closed to ``unknown``
    rather than fabricating ``clear``.
"""

from __future__ import annotations

import math
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from evidencescene.volumetric.clearance_primitives import (
    HELD_OBB_FRAMES,
    UNKNOWN_POLICIES,
    Capsule3D,
    SweptCollisionVerdict,
    SweptSegmentResult,
    _box_sdf_points,
    _capsule_capsule_clearance_3d,
    _capsule_obb_clearance_3d,
    _classify_probes_in_self_robot_capsules,
    _classify_probes_observed_free,
    _classify_probes_observed_free_detailed,
    _classify_unobserved_probes_cause,
    _normalize_waypoint_se3,
    _obb_local_probes_from_parts,
    _obb_obb_clearance_3d,
    mask_points_in_world_capsules,
    normalize_world_capsules,
    robot_capsule_pad_m,
    summarize_camera_repositioning,
)
from evidencescene.volumetric.geometry_ops import (
    _classify_swept_collision_phase,
    _resolve_swept_goal_exclusion,
)
from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    OrientedBox3D,
)


def _interpolate_se3_at_alphas(
    T0: np.ndarray,
    T1: np.ndarray,
    alphas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Interpolate SE(3) poses at exact ``alphas in [0, 1]`` via linear translation + SO(3) geodesic."""
    p0 = T0[:3, 3]
    p1 = T1[:3, 3]
    seg_len = float(np.linalg.norm(p1 - p0))
    R0 = T0[:3, :3]
    R1 = T1[:3, :3]
    dR = R0.T @ R1
    tr = float(np.clip(0.5 * (dR[0, 0] + dR[1, 1] + dR[2, 2] - 1.0), -1.0, 1.0))
    ang = float(math.acos(tr))

    if ang <= 1e-5:
        rots = np.repeat(R0[None, :, :], len(alphas), axis=0)
    elif ang < (math.pi - 1e-3):
        s_ang = math.sin(ang)
        ax = np.array(
            [dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]],
            dtype=np.float64,
        ) / (2.0 * s_ang)
        K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
        K2 = K @ K
        thetas = alphas * ang
        sin_t = np.sin(thetas)[:, None, None]
        one_minus_cos = (1.0 - np.cos(thetas))[:, None, None]
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]
        d_rots = eye3 + sin_t * K[None, :, :] + one_minus_cos * K2[None, :, :]
        rots = R0[None, :, :] @ d_rots
    else:
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1], axis=0)))
        rots = np.asarray(slerp(alphas).as_matrix(), dtype=np.float64)

    trans = (1.0 - alphas[:, None]) * p0[None, :] + alphas[:, None] * p1[None, :]
    return rots, trans, seg_len, ang


def evaluate_whole_arm_clearance(
    *,
    voxel_size_m: float,
    resolved_version: int,
    occ_xyz: np.ndarray,
    tree: cKDTree | None,
    active_views: Sequence[CalibratedViewAdapter],
    snap_robot_caps: tuple[Capsule3D, ...],
    snap_robot_filtered_points: int,
    link_capsule_frames: Sequence[Sequence[Capsule3D | Mapping[str, Any]]],
    cursor: Any = None,
    held_obb: OrientedBox3D | None = None,
    effector_poses_world: Sequence[np.ndarray | Sequence[Any]] | None = None,
    held_entity_ids: Sequence[str] = (),
    held_exclusion_radius_m: float = 0.0,
    exclude_initial_held_volume: bool = True,
    held_obb_frame: str = "world",
    max_link_rotation_rad: float = 0.65,
    step_m: float = 0.025,
    safety_margin_m: float = 0.008,
    exclude_entity_ids: Sequence[str] = (),
    entity_states_3d: Mapping[str, Any] | None = None,
    unknown_policy: str = "conservative",
    min_observed_free_ratio: float = 0.85,
    ray_free_margin_m: float = 0.012,
    exclude_support_plane_m: float | None = None,
    support_plane_z_m: float | None = None,
    robot_link_capsules_world: Sequence[Capsule3D | Mapping[str, Any]] | None = None,
    region_free_memories: Sequence[Mapping[str, Any]] | None = None,
    exclude_goal_radius_m: float = 0.0,
    exclude_target_xyz_m: Sequence[float] | None = None,
    collision_obstacle_capsules: Sequence[tuple[str, Capsule3D]] = (),
    collision_obstacle_obbs: Sequence[tuple[str, OrientedBox3D]] = (),
) -> SweptCollisionVerdict:
    """Evaluate tri-state 3D whole-arm swept clearance against a snapshot's occupied field & views."""
    t0 = time.perf_counter()
    if unknown_policy not in UNKNOWN_POLICIES:
        raise ValueError(
            f"Unsupported unknown_policy {unknown_policy!r}; expected one of {sorted(UNKNOWN_POLICIES)}"
        )
    if held_obb_frame not in HELD_OBB_FRAMES:
        raise ValueError(f"Unsupported held_obb_frame {held_obb_frame!r}; expected 'world' or 'tool'")
    max_rot_limit = float(max_link_rotation_rad)
    if not math.isfinite(max_rot_limit) or max_rot_limit <= 0.0:
        raise ValueError("max_link_rotation_rad must be finite and positive")

    raw_frames = list(link_capsule_frames)
    if not raw_frames:
        raise ValueError("WholeArmTrajectoryQuery requires at least one frame with non-empty world link capsules")
    norm_frames = [normalize_world_capsules(fr) for fr in raw_frames]
    n_links = len(norm_frames[0])
    if n_links <= 0:
        raise ValueError("WholeArmTrajectoryQuery requires every frame to contain at least one world link capsule")
    for idx, fr in enumerate(norm_frames):
        if len(fr) != n_links:
            raise ValueError(
                f"WholeArmTrajectoryQuery frame {idx} has {len(fr)} capsules, expected {n_links} "
                "(all keyframes must share an identical kinematic link-capsule count)"
            )

    eff_wps: list[np.ndarray] | None = None
    if effector_poses_world is not None:
        eff_wps = [_normalize_waypoint_se3(w) for w in effector_poses_world]
        if len(eff_wps) != len(norm_frames):
            raise ValueError(
                f"effector_poses_world length ({len(eff_wps)}) must equal link_capsule_frames length ({len(norm_frames)})"
            )
    if held_obb is not None and eff_wps is None:
        raise ValueError(
            "WholeArmTrajectoryQuery requires effector_poses_world (matching link_capsule_frames) "
            "when sweeping a carried held_obb"
        )

    # Resolve held_obb into effector-local frame for rigid sweeping along effector_poses_world
    held_half_ext: np.ndarray | None = None
    held_bound_r = 0.0
    held_c_local: np.ndarray | None = None
    held_R_local: np.ndarray | None = None
    held_probes_local = np.zeros((0, 3), dtype=np.float64)
    if held_obb is not None:
        assert eff_wps is not None
        held_half_ext = 0.5 * held_obb.extents_array()
        held_bound_r = float(np.linalg.norm(held_half_ext))
        if held_obb_frame == "world":
            T0 = eff_wps[0]
            R0_t = T0[:3, :3].T
            held_c_local = R0_t @ (held_obb.center_array() - T0[:3, 3])
            held_R_local = R0_t @ held_obb.rotation_matrix()
        else:
            held_c_local = held_obb.center_array()
            held_R_local = held_obb.rotation_matrix()
        held_probes_local = _obb_local_probes_from_parts(held_c_local, held_R_local, held_half_ext)

    # Build held-object, named-entity, live self-robot capsule, support plane, and goal exclusions
    all_exclude_ids = tuple(dict.fromkeys([*(str(e) for e in exclude_entity_ids), *(str(e) for e in held_entity_ids)]))
    excl_obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    excl_spheres: list[tuple[np.ndarray, float]] = []
    matched_held_state = False

    if all_exclude_ids and entity_states_3d:
        for eid in all_exclude_ids:
            st = entity_states_3d.get(eid)
            if st is None:
                continue
            if eid in held_entity_ids:
                matched_held_state = True
            half_pad = 0.5 * st.obb.extents_array() + voxel_size_m + 0.006
            excl_obbs.append((st.obb.center_array(), st.obb.rotation_matrix(), half_pad))

    spatial_excl_ids: list[str] = []
    if (
        held_obb is not None
        and exclude_initial_held_volume
        and eff_wps is not None
        and held_half_ext is not None
        and held_c_local is not None
        and held_R_local is not None
    ):
        T0_init = eff_wps[0]
        c0_w = T0_init[:3, :3] @ held_c_local + T0_init[:3, 3]
        R0_w = T0_init[:3, :3] @ held_R_local
        excl_obbs.append((c0_w, R0_w, held_half_ext + voxel_size_m + 0.012))
        if entity_states_3d:
            held_ext_full = 2.0 * held_half_ext
            held_max_ext = float(np.max(held_ext_full))
            held_vol = float(np.prod(np.maximum(held_ext_full, 0.01)))
            h0_ov = held_half_ext + max(0.018, voxel_size_m + 0.012)
            for eid_s, st_s in entity_states_3d.items():
                if eid_s in all_exclude_ids:
                    continue
                st_ext = st_s.obb.extents_array()
                if float(np.max(st_ext)) > max(0.35, 1.8 * held_max_ext):
                    continue
                if float(np.prod(np.maximum(st_ext, 0.01))) > max(0.030, 4.5 * held_vol):
                    continue
                sc = st_s.obb.center_array()
                sR = st_s.obb.rotation_matrix()
                sh = 0.5 * st_ext
                if float(_box_sdf_points(sc.reshape(1, 3), c0_w, R0_w, h0_ov)[0]) <= 0.015:
                    spatial_excl_ids.append(str(eid_s))
                    excl_obbs.append((sc, sR, sh + voxel_size_m + 0.008))

    ref_t0_xyz = eff_wps[0][:3, 3].copy() if eff_wps is not None else np.asarray(norm_frames[0][-1].p1_local_m, dtype=np.float64)
    if held_exclusion_radius_m is not None and float(held_exclusion_radius_m) > 0.0:
        excl_spheres.append((ref_t0_xyz, float(held_exclusion_radius_m)))
    elif held_entity_ids and held_obb is None and not matched_held_state:
        max_tip_r = max((float(c.radius_m) for c in norm_frames[0]), default=0.025)
        excl_spheres.append((ref_t0_xyz, max(0.065, max_tip_r + 0.040)))

    effective_exclude_ids = tuple(dict.fromkeys([*all_exclude_ids, *spatial_excl_ids]))

    def _mask_in_held_excluded_volumes(pts_w: np.ndarray) -> np.ndarray:
        if len(pts_w) == 0 or (not excl_obbs and not excl_spheres):
            return np.zeros((len(pts_w),), dtype=bool)
        hit = np.zeros((len(pts_w),), dtype=bool)
        for c_e, R_e, h_e in excl_obbs:
            hit |= _box_sdf_points(pts_w, c_e, R_e, h_e) <= 1e-6
        for c_s, r_s in excl_spheres:
            hit |= np.sum((pts_w - c_s[None, :]) ** 2, axis=1) <= (r_s * r_s)
        return hit

    active_robot_caps = normalize_world_capsules(robot_link_capsules_world)
    if snap_robot_caps:
        active_robot_caps = tuple(dict.fromkeys([*active_robot_caps, *snap_robot_caps]))
    snap_caps_set = set(snap_robot_caps)
    extra_robot_caps = tuple(c for c in active_robot_caps if c not in snap_caps_set)

    support_z_cutoff: float | None = None
    if exclude_support_plane_m is not None:
        ex_sup_m = float(exclude_support_plane_m)
        if not math.isfinite(ex_sup_m) or ex_sup_m < 0.0:
            raise ValueError("exclude_support_plane_m must be finite and non-negative")
        eff_sup_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
        support_z_cutoff = eff_sup_z + ex_sup_m

    last_tip = eff_wps[-1][:3, 3] if eff_wps is not None else np.asarray(norm_frames[-1][-1].p1_local_m, dtype=np.float64)
    goal_ref_xyz, goal_excl_r, goal_excl_ids = _resolve_swept_goal_exclusion(
        last_tip,
        exclude_goal_radius_m=exclude_goal_radius_m,
        exclude_target_xyz_m=exclude_target_xyz_m,
        entity_states_3d=entity_states_3d,
    )

    excluded_held_voxels = 0
    excluded_robot_capsule_voxels = 0
    excluded_support_voxels = 0
    excluded_goal_voxels = 0
    if (excl_obbs or excl_spheres or extra_robot_caps or support_z_cutoff is not None or goal_excl_r > 0.0) and len(occ_xyz) > 0:
        in_ent = _mask_in_held_excluded_volumes(occ_xyz)
        in_rcap = (
            mask_points_in_world_capsules(occ_xyz, extra_robot_caps, pad_m=robot_capsule_pad_m(voxel_size_m))
            if extra_robot_caps
            else np.zeros((len(occ_xyz),), dtype=bool)
        )
        in_sup = (occ_xyz[:, 2] <= support_z_cutoff) if support_z_cutoff is not None else np.zeros((len(occ_xyz),), dtype=bool)
        in_goal = (
            (np.sum((occ_xyz - goal_ref_xyz[None, :]) ** 2, axis=1) <= (goal_excl_r * goal_excl_r))
            if goal_excl_r > 0.0
            else np.zeros((len(occ_xyz),), dtype=bool)
        )
        in_ex = in_ent | in_rcap | in_sup | in_goal
        if np.any(in_ex):
            excluded_held_voxels = int(np.sum(in_ent))
            excluded_robot_capsule_voxels = int(np.sum(in_rcap & (~in_ent)))
            excluded_support_voxels = int(np.sum(in_sup & (~in_ent) & (~in_rcap)))
            excluded_goal_voxels = int(np.sum(in_goal & (~in_ent) & (~in_rcap) & (~in_sup)))
            occ_xyz = occ_xyz[~in_ex]
            tree = cKDTree(occ_xyz, balanced_tree=False, compact_nodes=False, leafsize=24) if len(occ_xyz) > 0 else None

    def _owner_of_point(pt_w: np.ndarray) -> str | None:
        if not entity_states_3d:
            return None
        best_eid: str | None = None
        best_d = 0.025
        for eid, st in entity_states_3d.items():
            if eid in effective_exclude_ids:
                continue
            d_b = float(_box_sdf_points(pt_w.reshape(1, 3), st.obb.center_array(), st.obb.rotation_matrix(), 0.5 * st.obb.extents_array())[0])
            if d_b <= best_d:
                best_d = d_b
                best_eid = eid
        return best_eid

    half_vox = 0.5 * voxel_size_m
    seg_indices = list(range(len(norm_frames) - 1)) if len(norm_frames) > 1 else [0]
    eff_step = max(float(step_m), 0.008)
    spine_step = max(eff_step, 0.015)
    probe_step = max(eff_step * 2.0, 0.030)

    # Interpolate world-capsule pose slices & measure per-link rotation chord-cutting error
    pose_slices: list[tuple[Capsule3D, ...]] = []
    eff_rots_chunks: list[np.ndarray] = []
    eff_trans_chunks: list[np.ndarray] = []
    seg_meta: list[tuple[int, int, int, np.ndarray, float, float, bool]] = []
    total_length = 0.0
    max_link_rot_obs = 0.0
    max_chord_err_obs = 0.0

    for seg_idx in seg_indices:
        f0 = norm_frames[seg_idx]
        f1 = norm_frames[seg_idx + 1] if len(norm_frames) > 1 else norm_frames[0]
        p_start = len(pose_slices)

        max_disp = 0.0
        seg_chord_exceeded = False
        for c0, c1 in zip(f0, f1):
            p0_0 = np.asarray(c0.p0_local_m, dtype=np.float64)
            p1_0 = np.asarray(c0.p1_local_m, dtype=np.float64)
            p0_1 = np.asarray(c1.p0_local_m, dtype=np.float64)
            p1_1 = np.asarray(c1.p1_local_m, dtype=np.float64)
            d0 = float(np.linalg.norm(p0_1 - p0_0))
            d1 = float(np.linalg.norm(p1_1 - p1_0))
            max_disp = max(max_disp, d0, d1)
            v0 = p1_0 - p0_0
            v1 = p1_1 - p0_1
            l0 = float(np.linalg.norm(v0))
            l1 = float(np.linalg.norm(v1))
            if l0 > 1e-2 and l1 > 1e-2:
                cos_t = float(np.clip(np.dot(v0, v1) / (l0 * l1), -1.0, 1.0))
                theta = float(math.acos(cos_t))
                chord_err = 0.5 * max(l0, l1) * (1.0 - math.cos(0.5 * theta))
                if theta > max_link_rot_obs:
                    max_link_rot_obs = theta
                if chord_err > max_chord_err_obs:
                    max_chord_err_obs = chord_err
                if theta > max_rot_limit:
                    seg_chord_exceeded = True

        eff_disp = max_disp
        n_rot_min = 1
        if eff_wps is not None:
            T0_s = eff_wps[seg_idx]
            T1_s = eff_wps[seg_idx + 1] if len(eff_wps) > 1 else eff_wps[0]
            t_len = float(np.linalg.norm(T1_s[:3, 3] - T0_s[:3, 3]))
            dR_s = T0_s[:3, :3].T @ T1_s[:3, :3]
            ang_s = float(math.acos(float(np.clip(0.5 * (dR_s[0, 0] + dR_s[1, 1] + dR_s[2, 2] - 1.0), -1.0, 1.0))))
            held_rot_r = (
                (float(np.linalg.norm(held_c_local)) + held_bound_r)
                if held_c_local is not None
                else held_bound_r
            )
            eff_disp = max(eff_disp, t_len, ang_s * held_rot_r)
            if held_obb is not None and ang_s > 1e-6:
                n_rot_min = max(2, int(math.ceil(ang_s / 0.12)) + 1)

        n_sub = 1 if (eff_disp <= 1e-9 and n_rot_min <= 1) else max(2, n_rot_min, int(math.ceil(eff_disp / eff_step)) + 1)
        alphas = np.linspace(0.0, 1.0, n_sub, dtype=np.float64)
        for a in alphas:
            a_f = float(a)
            frame_caps = tuple(
                Capsule3D(
                    p0_local_m=(
                        float(c0.p0_local_m[0] + a_f * (c1.p0_local_m[0] - c0.p0_local_m[0])),
                        float(c0.p0_local_m[1] + a_f * (c1.p0_local_m[1] - c0.p0_local_m[1])),
                        float(c0.p0_local_m[2] + a_f * (c1.p0_local_m[2] - c0.p0_local_m[2])),
                    ),
                    p1_local_m=(
                        float(c0.p1_local_m[0] + a_f * (c1.p1_local_m[0] - c0.p1_local_m[0])),
                        float(c0.p1_local_m[1] + a_f * (c1.p1_local_m[1] - c0.p1_local_m[1])),
                        float(c0.p1_local_m[2] + a_f * (c1.p1_local_m[2] - c0.p1_local_m[2])),
                    ),
                    radius_m=float(c0.radius_m + a_f * (c1.radius_m - c0.radius_m)),
                )
                for c0, c1 in zip(f0, f1)
            )
            pose_slices.append(frame_caps)

        if eff_wps is not None:
            T0_s = eff_wps[seg_idx]
            T1_s = eff_wps[seg_idx + 1] if len(eff_wps) > 1 else eff_wps[0]
            rots_s, trans_s, _, _ = _interpolate_se3_at_alphas(T0_s, T1_s, alphas)
            eff_rots_chunks.append(rots_s)
            eff_trans_chunks.append(trans_s)

        seg_meta.append((seg_idx, p_start, len(pose_slices), alphas, total_length, eff_disp, seg_chord_exceeded))
        total_length += eff_disp

    p_tot = len(pose_slices)
    pose_min_clear = np.full((p_tot,), np.inf, dtype=np.float64)
    pose_occ_hits = np.zeros((p_tot,), dtype=np.int32)
    pose_contact_idx = np.full((p_tot,), -1, dtype=np.int64)
    pose_analytic_contact: list[tuple[float, tuple[float, float, float], str, str] | None] = [None] * p_tot

    rots_all = np.concatenate(eff_rots_chunks, axis=0) if eff_rots_chunks else None
    trans_all = np.concatenate(eff_trans_chunks, axis=0) if eff_trans_chunks else None

    spine_chunks: list[np.ndarray] = []
    spine_rads: list[np.ndarray] = []
    spine_ranges: list[tuple[int, int]] = []
    spine_cursor = 0
    probe_chunks: list[np.ndarray] = []
    probe_ranges: list[tuple[int, int]] = []
    probe_cursor = 0
    max_rad = max(0.02, held_bound_r)

    for pi, caps in enumerate(pose_slices):
        p_probes: list[np.ndarray] = []
        sp_start = spine_cursor
        for c in caps:
            max_rad = max(max_rad, float(c.radius_m))
            sp = c.spine_samples_local(step_m=spine_step)
            spine_chunks.append(sp)
            spine_rads.append(np.full((len(sp),), float(c.radius_m), dtype=np.float64))
            spine_cursor += len(sp)
            p_probes.append(c.shell_probes_local(step_m=probe_step))
        spine_ranges.append((sp_start, spine_cursor))
        if len(held_probes_local) and rots_all is not None and trans_all is not None:
            p_probes.append((rots_all[pi] @ held_probes_local.T).T + trans_all[pi][None, :])
        pr_cat = np.vstack(p_probes)
        probe_chunks.append(pr_cat)
        probe_ranges.append((probe_cursor, probe_cursor + len(pr_cat)))
        probe_cursor += len(pr_cat)

    if tree is not None and spine_chunks:
        all_spine = np.vstack(spine_chunks)
        all_rads = np.concatenate(spine_rads)
        dub = max(0.12, max_rad + float(safety_margin_m) + half_vox + 0.05)
        dists, idxs = tree.query(all_spine, k=1, distance_upper_bound=dub)
        clrs = dists - all_rads - half_vox
        for pi in range(p_tot):
            sp0, sp1 = spine_ranges[pi]
            if sp1 <= sp0:
                continue
            c_p = clrs[sp0:sp1]
            i_p = idxs[sp0:sp1]
            arg_m = int(np.argmin(c_p))
            c_min = float(c_p[arg_m])
            pose_min_clear[pi] = c_min
            hits = c_p < float(safety_margin_m)
            if np.any(hits):
                pose_occ_hits[pi] = int(np.sum(hits))
                c_i = int(i_p[arg_m])
                if c_i < len(occ_xyz):
                    pose_contact_idx[pi] = c_i

        # Exact rotated held-OBB collision check across every trajectory slice
        if (
            held_obb is not None
            and held_half_ext is not None
            and held_c_local is not None
            and held_R_local is not None
            and rots_all is not None
            and trans_all is not None
        ):
            search_r = held_bound_r + float(safety_margin_m) + half_vox + 0.005
            obb_centers_w = np.einsum("pij,j->pi", rots_all, held_c_local) + trans_all
            nn_dists, _ = tree.query(obb_centers_w, k=1, distance_upper_bound=search_r + 0.04)
            near_poses = np.flatnonzero(nn_dists <= search_r)
            far_mask = nn_dists > search_r
            if np.any(far_mask):
                far_bound = nn_dists[far_mask] - held_bound_r - half_vox
                pose_min_clear[far_mask] = np.minimum(pose_min_clear[far_mask], far_bound)
            if len(near_poses) > 0:
                cand_lists = tree.query_ball_point(obb_centers_w[near_poses], r=search_r)
                for local_i, cand_idxs in enumerate(cand_lists):
                    if not cand_idxs:
                        continue
                    pi = int(near_poses[local_i])
                    cand_pts = occ_xyz[cand_idxs]
                    obb_R_w = rots_all[pi] @ held_R_local
                    d_box = _box_sdf_points(cand_pts, obb_centers_w[pi], obb_R_w, held_half_ext) - half_vox
                    min_j = int(np.argmin(d_box))
                    c_min = float(d_box[min_j])
                    prev_min_c = float(pose_min_clear[pi])
                    if c_min < prev_min_c:
                        pose_min_clear[pi] = c_min
                    hit_b = d_box < float(safety_margin_m)
                    if np.any(hit_b):
                        pose_occ_hits[pi] += int(np.sum(hit_b))
                        if pose_contact_idx[pi] < 0 or c_min < prev_min_c:
                            pose_contact_idx[pi] = int(cand_idxs[min_j])

    # Exact analytic collision checks against sibling arms, explicit obstacle capsules, and sibling held payloads
    obs_cap_list = [(str(oid), cap) for oid, cap in (collision_obstacle_capsules or ())]
    obs_obb_parts = [
        (str(oid), obb.center_array(), obb.rotation_matrix(), 0.5 * obb.extents_array())
        for oid, obb in (collision_obstacle_obbs or ())
    ]
    if obs_cap_list or obs_obb_parts:
        s_margin = float(safety_margin_m)
        for pi, caps in enumerate(pose_slices):
            for c_arm in caps:
                for oid, obs_cap in obs_cap_list:
                    clr_cc, w_pt = _capsule_capsule_clearance_3d(c_arm, obs_cap)
                    if clr_cc < float(pose_min_clear[pi]):
                        pose_min_clear[pi] = clr_cc
                    if clr_cc < s_margin:
                        pose_occ_hits[pi] += 1
                        cur_a = pose_analytic_contact[pi]
                        if cur_a is None or clr_cc < cur_a[0]:
                            pose_analytic_contact[pi] = (
                                clr_cc,
                                (float(w_pt[0]), float(w_pt[1]), float(w_pt[2])),
                                oid,
                                "sibling_robot",
                            )
                for oid, oc, oR, oh in obs_obb_parts:
                    clr_co, w_pt = _capsule_obb_clearance_3d(c_arm, oc, oR, oh)
                    if clr_co < float(pose_min_clear[pi]):
                        pose_min_clear[pi] = clr_co
                    if clr_co < s_margin:
                        pose_occ_hits[pi] += 1
                        cur_a = pose_analytic_contact[pi]
                        if cur_a is None or clr_co < cur_a[0]:
                            pose_analytic_contact[pi] = (
                                clr_co,
                                (float(w_pt[0]), float(w_pt[1]), float(w_pt[2])),
                                oid,
                                "sibling_payload",
                            )
            if (
                held_obb is not None
                and held_half_ext is not None
                and held_c_local is not None
                and held_R_local is not None
                and rots_all is not None
                and trans_all is not None
            ):
                obb_c_w = rots_all[pi] @ held_c_local + trans_all[pi]
                obb_R_w = rots_all[pi] @ held_R_local
                for oid, obs_cap in obs_cap_list:
                    clr_hc, w_pt = _capsule_obb_clearance_3d(obs_cap, obb_c_w, obb_R_w, held_half_ext)
                    if clr_hc < float(pose_min_clear[pi]):
                        pose_min_clear[pi] = clr_hc
                    if clr_hc < s_margin:
                        pose_occ_hits[pi] += 1
                        cur_a = pose_analytic_contact[pi]
                        if cur_a is None or clr_hc < cur_a[0]:
                            pose_analytic_contact[pi] = (
                                clr_hc,
                                (float(w_pt[0]), float(w_pt[1]), float(w_pt[2])),
                                oid,
                                "sibling_robot",
                            )
                for oid, oc, oR, oh in obs_obb_parts:
                    clr_hh, w_pt = _obb_obb_clearance_3d(obb_c_w, obb_R_w, held_half_ext, oc, oR, oh)
                    if clr_hh < float(pose_min_clear[pi]):
                        pose_min_clear[pi] = clr_hh
                    if clr_hh < s_margin:
                        pose_occ_hits[pi] += 1
                        cur_a = pose_analytic_contact[pi]
                        if cur_a is None or clr_hh < cur_a[0]:
                            pose_analytic_contact[pi] = (
                                clr_hh,
                                (float(w_pt[0]), float(w_pt[1]), float(w_pt[2])),
                                oid,
                                "sibling_payload",
                            )

    probes_flat = np.vstack(probe_chunks) if probe_chunks else np.zeros((0, 3), dtype=np.float64)
    free_flat_all, far_plane_free_probes = _classify_probes_observed_free_detailed(
        probes_flat,
        active_views,
        ray_free_margin_m=ray_free_margin_m,
    )
    if (
        active_views
        and (((excl_obbs or excl_spheres) and excluded_held_voxels > 0) or (goal_excl_r > 0.0 and excluded_goal_voxels > 0))
        and np.any(~free_flat_all)
    ):
        unfree_idx = np.flatnonzero(~free_flat_all)
        self_occ = (
            _mask_in_held_excluded_volumes(probes_flat[unfree_idx])
            if ((excl_obbs or excl_spheres) and excluded_held_voxels > 0)
            else np.zeros((len(unfree_idx),), dtype=bool)
        )
        if goal_excl_r > 0.0 and excluded_goal_voxels > 0:
            self_occ |= np.sum((probes_flat[unfree_idx] - goal_ref_xyz[None, :]) ** 2, axis=1) <= ((goal_excl_r + 0.010) ** 2)
        if np.any(self_occ):
            free_flat_all[unfree_idx[self_occ]] = True
    if active_robot_caps and active_views and np.any(~free_flat_all):
        unfree_idx = np.flatnonzero(~free_flat_all)
        rcap_ray_pad = robot_capsule_pad_m(voxel_size_m)
        rcap_cleared = _classify_probes_in_self_robot_capsules(
            probes_flat[unfree_idx],
            active_views,
            active_robot_caps,
            probe_strict_pad_m=max(0.006, 0.75 * voxel_size_m),
            front_margin_pad_m=max(float(ray_free_margin_m) + 0.004, rcap_ray_pad),
            ray_hit_pad_m=rcap_ray_pad,
            robot_confirmed_globally=bool(excluded_robot_capsule_voxels > 0 or snap_robot_filtered_points > 0),
        )
        if np.any(rcap_cleared):
            free_flat_all[unfree_idx[rcap_cleared]] = True
    if support_z_cutoff is not None and active_views and np.any(~free_flat_all):
        unfree_idx = np.flatnonzero(~free_flat_all)
        cand_pts = probes_flat[unfree_idx]
        eff_sup_z = float(support_plane_z_m) if support_plane_z_m is not None else 0.0
        in_band = (cand_pts[:, 2] >= eff_sup_z - 0.015) & (cand_pts[:, 2] <= support_z_cutoff + float(ray_free_margin_m) + 0.005)
        if np.any(in_band):
            band_vis = _classify_probes_observed_free(cand_pts[in_band], active_views, ray_free_margin_m=-0.015)
            if np.any(band_vis):
                free_flat_all[unfree_idx[in_band][band_vis]] = True
    if region_free_memories and np.any(~free_flat_all):
        for rmem in region_free_memories:
            rviews = rmem.get("views")
            rb = rmem.get("bounds_xyz_m")
            if not rviews or rb is None or len(rb) < 6:
                continue
            rem_u = np.flatnonzero(~free_flat_all)
            if len(rem_u) == 0:
                break
            pts_u = probes_flat[rem_u]
            bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in rb[:6])
            in_rb = (
                (pts_u[:, 0] >= bx0) & (pts_u[:, 0] <= bx1)
                & (pts_u[:, 1] >= by0) & (pts_u[:, 1] <= by1)
                & (pts_u[:, 2] >= bz0) & (pts_u[:, 2] <= bz1)
            )
            if np.any(in_rb):
                sub_u = rem_u[in_rb]
                reg_free = _classify_probes_observed_free(probes_flat[sub_u], rviews, ray_free_margin_m=ray_free_margin_m)
                if np.any(reg_free):
                    free_flat_all[sub_u[reg_free]] = True

    first_collision_seg: int | None = None
    first_collision_dist: float | None = None
    first_collision_xyz: tuple[float, float, float] | None = None
    first_collision_eid: str | None = None
    first_collision_source: str = "measured_surface"
    first_unknown_seg: int | None = None
    first_unknown_dist: float | None = None
    first_chord_seg: int | None = None
    first_chord_dist: float | None = None
    global_min_clear: float | None = float(pose_min_clear.min()) if np.isfinite(pose_min_clear).any() else None
    total_probes_all = int(free_flat_all.size)
    free_probes_all = int(np.sum(free_flat_all))
    unobserved_pocket_pts: list[np.ndarray] = []
    seg_results: list[SweptSegmentResult] = []

    for seg_idx, p0_i, p1_i, alphas, seg_start_dist, seg_len, seg_chord_exceeded in seg_meta:
        n_poses = p1_i - p0_i
        seg_c_arr = pose_min_clear[p0_i:p1_i]
        seg_min_clear: float | None = float(seg_c_arr.min()) if np.isfinite(seg_c_arr).any() else None
        seg_hits_arr = pose_occ_hits[p0_i:p1_i]
        seg_occ_hits = int(np.sum(seg_hits_arr))
        seg_first_contact: tuple[float, float, float] | None = None
        seg_block_eid: str | None = None
        seg_blocked_alpha: float | None = None
        seg_collision_source = "measured_surface"

        hit_local = np.flatnonzero(seg_hits_arr > 0)
        if len(hit_local) > 0:
            first_p_loc = int(hit_local[0])
            pi_hit = p0_i + first_p_loc
            seg_blocked_alpha = float(alphas[first_p_loc])
            a_hit = pose_analytic_contact[pi_hit]
            c_idx = int(pose_contact_idx[pi_hit])
            if a_hit is not None and (c_idx < 0 or a_hit[0] <= float(pose_min_clear[pi_hit]) + 1e-6):
                seg_first_contact = a_hit[1]
                seg_block_eid = a_hit[2]
                seg_collision_source = a_hit[3]
            elif c_idx >= 0:
                contact_pt = occ_xyz[c_idx]
                seg_first_contact = (float(contact_pt[0]), float(contact_pt[1]), float(contact_pt[2]))
                seg_block_eid = _owner_of_point(contact_pt)
            elif a_hit is not None:
                seg_first_contact = a_hit[1]
                seg_block_eid = a_hit[2]
                seg_collision_source = a_hit[3]

        seg_free_count = 0
        seg_total_probes = 0
        seg_unobs_alpha: float | None = None
        for loc_i, pi in enumerate(range(p0_i, p1_i)):
            pr0, pr1 = probe_ranges[pi]
            f_slice = free_flat_all[pr0:pr1]
            seg_free_count += int(np.sum(f_slice))
            seg_total_probes += int(f_slice.size)
            if f_slice.size > 0 and float(np.mean(f_slice)) < float(min_observed_free_ratio):
                if seg_unobs_alpha is None:
                    seg_unobs_alpha = float(alphas[loc_i])
                u_pts = probes_flat[pr0:pr1][~f_slice]
                if len(u_pts):
                    unobserved_pocket_pts.append(u_pts)

        seg_unobs_count = seg_total_probes - seg_free_count
        seg_free_ratio = seg_free_count / float(max(1, seg_total_probes))
        if seg_blocked_alpha is not None:
            seg_status = "blocked"
        elif seg_free_ratio < float(min_observed_free_ratio) or seg_unobs_alpha is not None or seg_chord_exceeded:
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
                unobserved_voxel_count=seg_unobs_count,
                first_contact_xyz_m=seg_first_contact,
                blocking_entity_id=seg_block_eid,
            )
        )
        if seg_blocked_alpha is not None and first_collision_seg is None:
            prev_alpha = max(0.0, seg_blocked_alpha - (1.0 / max(1, n_poses - 1)))
            first_collision_seg = seg_idx
            first_collision_dist = seg_start_dist + prev_alpha * seg_len
            first_collision_xyz = seg_first_contact
            first_collision_eid = seg_block_eid
            first_collision_source = seg_collision_source
        if (
            unknown_policy == "conservative"
            and first_unknown_seg is None
            and (seg_free_ratio < float(min_observed_free_ratio) or seg_unobs_alpha is not None)
        ):
            stop_alpha = seg_unobs_alpha if seg_unobs_alpha is not None else 0.0
            prev_alpha = max(0.0, stop_alpha - (1.0 / max(1, n_poses - 1)))
            first_unknown_seg = seg_idx
            first_unknown_dist = seg_start_dist + prev_alpha * seg_len
        if seg_chord_exceeded and first_chord_seg is None:
            first_chord_seg = seg_idx
            first_chord_dist = seg_start_dist

    overall_free_ratio = free_probes_all / float(max(1, total_probes_all))
    unk_candidates: list[float] = []
    if unknown_policy == "conservative" and first_unknown_dist is not None:
        unk_candidates.append(first_unknown_dist)
    if first_chord_dist is not None:
        unk_candidates.append(first_chord_dist)
    earliest_unk_dist: float | None = min(unk_candidates) if unk_candidates else None

    if first_collision_seg is not None:
        overall_decision = "blocked"
        if first_collision_source == "sibling_robot":
            overall_reason = "whole_arm_collision_with_sibling_robot"
        elif first_collision_source == "sibling_payload":
            overall_reason = "whole_arm_collision_with_sibling_payload"
        else:
            overall_reason = "whole_arm_collision_with_measured_surface"
        first_block_seg: int | None = first_collision_seg
        first_block_xyz: tuple[float, float, float] | None = first_collision_xyz
        blocking_eid: str | None = first_collision_eid
        assert first_collision_dist is not None
        safe_dist = min(first_collision_dist, earliest_unk_dist) if earliest_unk_dist is not None else first_collision_dist
    elif (
        (unknown_policy == "conservative" and (first_unknown_seg is not None or overall_free_ratio < float(min_observed_free_ratio)))
        or (unknown_policy == "allow_unknown_with_ratio" and overall_free_ratio < float(min_observed_free_ratio))
        or first_chord_seg is not None
    ):
        overall_decision = "unknown"
        has_obs_unk = (
            (unknown_policy == "conservative" and (first_unknown_seg is not None or overall_free_ratio < float(min_observed_free_ratio)))
            or (unknown_policy == "allow_unknown_with_ratio" and overall_free_ratio < float(min_observed_free_ratio))
        )
        obs_unk_d = first_unknown_dist if (unknown_policy == "conservative" and first_unknown_dist is not None) else 0.0
        chord_earlier = first_chord_seg is not None and (
            not has_obs_unk or (first_chord_dist is not None and first_chord_dist <= obs_unk_d)
        )
        if chord_earlier:
            overall_reason = "whole_arm_keyframe_rotation_exceeds_chord_bound"
            first_block_seg = first_chord_seg
            safe_dist = first_chord_dist if first_chord_dist is not None else 0.0
        else:
            overall_reason = (
                "whole_arm_trajectory_enters_unobserved_space"
                if (unknown_policy == "conservative" and first_unknown_seg is not None)
                else "insufficient_observed_free_coverage"
            )
            first_block_seg = first_unknown_seg if unknown_policy == "conservative" else None
            safe_dist = first_unknown_dist if (unknown_policy == "conservative" and first_unknown_dist is not None) else 0.0
        first_block_xyz = None
        blocking_eid = None
    else:
        overall_decision = "clear"
        overall_reason = "whole_arm_trajectory_verified_observed_free"
        first_block_seg = None
        first_block_xyz = None
        blocking_eid = None
        safe_dist = total_length

    safe_frac = (safe_dist / total_length) if total_length > 1e-9 else (1.0 if overall_decision == "clear" else 0.0)
    safe_frac = float(np.clip(safe_frac, 0.0, 1.0))

    can_reposition, rec_cam_role, rec_cam_id = summarize_camera_repositioning(active_views)
    unknown_cause: str | None = None
    unknown_cause_counts: dict[str, int] | None = None
    reobs_hint: dict[str, Any] | None = None
    if overall_decision == "unknown":
        if overall_reason == "whole_arm_keyframe_rotation_exceeds_chord_bound":
            unknown_cause = "no_observation"
            reobs_hint = {
                "missing_evidence": ["dense_whole_arm_fk_keyframes"],
                "target_entity_id": None,
                "region_id": None,
                "recommended_camera_role": None,
                "recommended_camera_id": None,
                "recommended_viewpoint_xyz_m": None,
                "reason": (
                    f"Consecutive FK keyframes rotated a link by {math.degrees(max_link_rot_obs):.1f} deg "
                    f"(limit {math.degrees(max_rot_limit):.1f} deg, est. chord error {max_chord_err_obs * 1000.0:.1f} mm). "
                    "Densify FK keyframes along rotational arcs before certifying clearance."
                ),
                "unknown_cause": unknown_cause,
                "camera_repositioning_supported": can_reposition,
            }
        else:
            if unobserved_pocket_pts:
                all_u = np.vstack(unobserved_pocket_pts)
                u_ctr = tuple(float(v) for v in np.median(all_u, axis=0))
            else:
                u_ctr = tuple(float(v) for v in last_tip)
                all_u = np.asarray([u_ctr], dtype=np.float64)
            unknown_cause, unknown_cause_counts = _classify_unobserved_probes_cause(
                all_u,
                active_views,
                ray_free_margin_m=ray_free_margin_m,
            )
            hint_reason = (
                "Inspect occluded/unobserved volume along whole-arm trajectory before execution."
                if can_reposition
                else f"Whole-arm trajectory enters unobserved space ({unknown_cause}); all active cameras are fixed-mount so active camera repositioning is unavailable."
            )
            reobs_hint = {
                "missing_evidence": ["unobserved_whole_arm_corridor_volume"],
                "target_entity_id": None,
                "region_id": None,
                "recommended_camera_role": rec_cam_role if can_reposition else None,
                "recommended_camera_id": rec_cam_id if can_reposition else None,
                "recommended_viewpoint_xyz_m": (
                    [round(u_ctr[0], 4), round(u_ctr[1], 4), round(u_ctr[2] + 0.30, 4)]
                    if can_reposition
                    else None
                ),
                "reason": hint_reason,
                "unobserved_centroid_xyz_m": [round(v, 5) for v in u_ctr],
                "unknown_cause": unknown_cause,
                "camera_repositioning_supported": can_reposition,
            }

    collision_phase, dist_to_goal_m = _classify_swept_collision_phase(
        first_block_xyz if overall_decision == "blocked" else None,
        first_block_seg if overall_decision == "blocked" else None,
        first_collision_dist if overall_decision == "blocked" else None,
        goal_ref_xyz=goal_ref_xyz,
        total_length_m=total_length,
        num_segments=len(seg_indices),
        exclude_goal_radius_m=goal_excl_r,
        max_capsule_radius_m=max_rad,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    wa_metrics: dict[str, Any] = {
        "query_kind": "whole_arm",
        "frame_count": len(norm_frames),
        "pose_slice_count": p_tot,
        "clearance_field_version": resolved_version,
        "occupied_voxel_count": int(len(occ_xyz)),
        "excluded_held_voxel_count": int(excluded_held_voxels),
        "excluded_held_entity_ids": list(effective_exclude_ids),
        "swept_held_obb": held_obb is not None,
        "max_link_rotation_rad": round(float(max_link_rot_obs), 5),
        "max_link_rotation_limit_rad": round(float(max_rot_limit), 5),
        "max_chord_error_m": round(float(max_chord_err_obs), 5),
        "excluded_robot_capsule_voxel_count": int(
            excluded_robot_capsule_voxels + snap_robot_filtered_points
        ),
        "depth_self_mask_capsule_count": len(active_robot_caps),
        "analytic_obstacle_capsule_count": len(obs_cap_list),
        "analytic_obstacle_obb_count": len(obs_obb_parts),
        "collision_source": first_collision_source if overall_decision == "blocked" else None,
        "excluded_support_voxel_count": int(excluded_support_voxels),
        "excluded_goal_voxel_count": int(excluded_goal_voxels),
        "excluded_goal_entity_ids": sorted(goal_excl_ids),
        "far_plane_free_probe_count": int(far_plane_free_probes),
        "collision_phase": collision_phase,
        "distance_to_goal_m": round(float(dist_to_goal_m), 5) if dist_to_goal_m is not None else None,
        "unknown_cause": unknown_cause,
        "camera_repositioning_supported": can_reposition,
        "elapsed_ms": round(float(elapsed_ms), 3),
    }
    if unknown_cause_counts is not None:
        wa_metrics["unknown_cause_counts"] = unknown_cause_counts
    return SweptCollisionVerdict(
        cursor=cursor,
        decision=overall_decision,
        min_clearance_m=global_min_clear,
        safe_travel_fraction=safe_frac,
        safe_travel_distance_m=safe_dist,
        total_path_length_m=total_length,
        observed_free_ratio=overall_free_ratio,
        first_blocking_segment=first_block_seg,
        first_blocking_xyz_m=first_block_xyz,
        blocking_entity_id=blocking_eid,
        segments=tuple(seg_results),
        reobservation_hint=reobs_hint,
        latency_ms=float(elapsed_ms),
        reason=overall_reason,
        collision_phase=collision_phase,
        distance_to_goal_m=round(float(dist_to_goal_m), 5) if dist_to_goal_m is not None else None,
        unknown_cause=unknown_cause,
        camera_repositioning_supported=can_reposition,
        metrics=MappingProxyType(wa_metrics),
    )
