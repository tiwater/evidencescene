"""Whole-arm swept-clearance entry point for :class:`VolumetricClearanceField`.

Extracted from ``evidencescene.volumetric.clearance_field`` to keep that module within
its size budget and to pair the whole-arm *orchestration* with the whole-arm
*evaluator* already living in ``whole_arm_clearance``. This module only resolves the
pinned snapshot / live-field inputs and marshals them into
:func:`evaluate_whole_arm_clearance`; it contains no clearance mathematics.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.volumetric.clearance_primitives import (
    Capsule3D,
    SweptCollisionVerdict,
)
from evidencescene.volumetric.graph_types import CalibratedViewAdapter, OrientedBox3D
from evidencescene.volumetric.whole_arm_clearance import evaluate_whole_arm_clearance


def check_whole_arm_clearance(
    field: Any,
    link_capsule_frames: Sequence[Sequence[Capsule3D | Mapping[str, Any]]],
    *,
    cursor: Any = None,
    field_version: int | None = None,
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
    views_override: Sequence[CalibratedViewAdapter] | None = None,
    collision_obstacle_capsules: Sequence[tuple[str, Capsule3D]] = (),
    collision_obstacle_obbs: Sequence[tuple[str, OrientedBox3D]] = (),
    free_history_override: Mapping[str, tuple[CalibratedViewAdapter, ...]] | None = None,
    history_invalidations_override: Mapping[str, str] | None = None,
    proposed_payload_entity_id: str | None = None,
    entity_voxel_keys_override: Mapping[str, np.ndarray] | None = None,
    probe_effector_context: Mapping[str, Any] | None = None,
    contact_candidate_context: Mapping[str, Any] | None = None,
) -> SweptCollisionVerdict:
    """Read-only tri-state 3D clearance over a sequence of FK whole-arm world-frame link capsules."""
    if contact_candidate_context is not None:
        # Candidate-bound terminal clearance is implemented for the single-capsule
        # swept evaluator only. Reject rather than silently dropping the binding,
        # which would certify a corridor against the wrong obstacle set.
        raise ValueError(
            "contact_candidate_context is not supported for whole-arm trajectories; "
            "candidate-bound terminal clearance requires the single-capsule swept evaluator"
        )
    with field._snap_lock:
        if field_version is not None:
            snap = field._snapshots.get(int(field_version))
            if snap is None:
                raise KeyError(f"Clearance field version {field_version!r} is not retained")
        else:
            snap = field._snapshots.get(field._version)

    if snap is not None:
        resolved_version = int(snap.version)
        occ_xyz = snap.voxel_xyz
        occ_keys_w = snap.voxel_keys
        evk_w = entity_voxel_keys_override if entity_voxel_keys_override is not None else snap.entity_voxel_keys
        tree = field._get_tree_for_snapshot(snap)
        active_views = list(views_override) if views_override is not None else list(snap.views_by_cam.values())
        snap_robot_caps = snap.robot_link_capsules_world
        snap_robot_filtered_points = int(snap.robot_capsule_filtered_points)
        active_free_history = (
            free_history_override if free_history_override is not None else snap.free_history_by_cam
        )
        active_hist_inv = (
            history_invalidations_override
            if history_invalidations_override is not None
            else snap.history_invalidations
        )
    else:
        resolved_version = int(field._version)
        occ_xyz = field._voxel_xyz
        occ_keys_w = np.empty((0,), dtype=np.int64)
        evk_w = entity_voxel_keys_override
        tree = field._get_tree()
        active_views = list(views_override) if views_override is not None else list(field._views_by_cam.values())
        snap_robot_caps = ()
        snap_robot_filtered_points = 0
        active_free_history = free_history_override if free_history_override is not None else MappingProxyType({})
        active_hist_inv = (
            history_invalidations_override if history_invalidations_override is not None else MappingProxyType({})
        )

    return evaluate_whole_arm_clearance(
        voxel_size_m=float(field.voxel_size_m),
        resolved_version=resolved_version,
        occ_xyz=occ_xyz,
        tree=tree,
        active_views=active_views,
        snap_robot_caps=snap_robot_caps,
        snap_robot_filtered_points=snap_robot_filtered_points,
        link_capsule_frames=link_capsule_frames,
        cursor=cursor,
        held_obb=held_obb,
        effector_poses_world=effector_poses_world,
        held_entity_ids=held_entity_ids,
        held_exclusion_radius_m=held_exclusion_radius_m,
        exclude_initial_held_volume=exclude_initial_held_volume,
        held_obb_frame=held_obb_frame,
        max_link_rotation_rad=max_link_rotation_rad,
        step_m=step_m,
        safety_margin_m=safety_margin_m,
        exclude_entity_ids=exclude_entity_ids,
        entity_states_3d=entity_states_3d,
        unknown_policy=unknown_policy,
        min_observed_free_ratio=min_observed_free_ratio,
        ray_free_margin_m=ray_free_margin_m,
        exclude_support_plane_m=exclude_support_plane_m,
        support_plane_z_m=support_plane_z_m,
        robot_link_capsules_world=robot_link_capsules_world,
        region_free_memories=region_free_memories,
        exclude_goal_radius_m=exclude_goal_radius_m,
        exclude_target_xyz_m=exclude_target_xyz_m,
        collision_obstacle_capsules=collision_obstacle_capsules,
        collision_obstacle_obbs=collision_obstacle_obbs,
        free_history_by_cam=active_free_history,
        history_invalidations=active_hist_inv,
        occ_keys=occ_keys_w,
        entity_voxel_keys=evk_w,
    )
