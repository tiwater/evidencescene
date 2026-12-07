"""Thin, role-separated client SDK for EvidenceScene Stateful Spatial State Service.

Depends ONLY on ``evidencescene.protocol`` and the Python standard library (zero server,
OpenCV, SciPy, or CUDA imports). Connects transparently to either:
  - an in-process ``SceneService`` via ``SceneClient.in_process(service)`` (zero-copy), or
  - a running daemon (`evidencescene serve`) via ``SceneClient.connect("http://..." | "unix://...")``.

Every live scene exposes four orthogonal planes:
  - ``scene.writer``   (Write / Ingest / Operator / Lifecycle mutations)
  - ``scene.queries``  (Read-Only, Cursor-Pinned spatial queries)
  - ``scene.viewer``   (Human visualization & 2D projection data)
  - ``scene.watcher``  (Reactive change & 4D dynamic-event subscriptions)
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from evidencescene.client.transports import HttpTransport, LocalTransport
from evidencescene.protocol.requests import (
    DropSlotQueryParams,
    ReachCapabilitySpec,
    ReanchorRevoluteParams,
    ReceptacleStabilityParams,
    RegionMergeParams,
)
from evidencescene.protocol.transport import LocalServiceDispatch, ServiceTransport
from evidencescene.protocol.types import ChangeEventBatch, SceneCursor, SceneInfo


def _cursor_opt(
    value: SceneCursor | Mapping[str, Any] | None,
    *,
    default_scene_id: str | None = None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        raw = value.get("cursor", value) if "cursor" in value and isinstance(value.get("cursor"), Mapping) else value
        if "epoch" in raw and "revision" in raw and not raw.get("scene_id"):
            if default_scene_id:
                return SceneCursor(str(default_scene_id), int(raw["epoch"]), int(raw["revision"])).to_dict()
            return {"epoch": int(raw["epoch"]), "revision": int(raw["revision"])}
    return SceneCursor.from_any(value, default_scene_id=default_scene_id).to_dict()


def _capsules_opt(value: Sequence[Any] | None) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    out: list[dict[str, Any]] = []
    for item in value:
        if hasattr(item, "to_dict") and callable(item.to_dict):
            out.append(dict(item.to_dict()))
        elif isinstance(item, Mapping):
            out.append(dict(item))
        else:
            raise TypeError(f"Unsupported capsule entry type: {type(item).__name__}")
    return out


class SceneWriter:
    """Plane 1 (Write / Command): sensor ingestion, 4D tracking, operator edits, and lifecycle writes."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = str(scene_id)

    def ingest_frames(
        self,
        frames: Sequence[Any],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        evidence_source: str = "sensor",
        stride: int = 3,
        roi_bounds_m: Any = None,
        plane_hint: Any = None,
        entity_hints: Sequence[Any] = (),
        mask_hints: Sequence[Any] = (),
        enable_entity_graph: bool = True,
        enable_clearance_field: bool = True,
        enable_tracking: bool = False,
        effector_poses_world: Mapping[str, Any] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        detect_intruders: bool = True,
        tracking_entity_ids: Sequence[str] | None = None,
        entity_graph_voxel_size_m: float = 0.008,
        entity_graph_min_points: int = 16,
        entity_graph_max_entities: int = 32,
        entity_graph_mode: str = "auto",
        observation_tag: str | None = None,
        station_xyyaw: Sequence[float] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        drop_stale_observation: bool = False,
        camera_fusion_policy: str = "auto",
        unmerge_crowded_clusters: str | bool = "auto",
        far_plane_is_free_space: bool | None = None,
        receptacle_residual_min_height_m: float | None = None,
        anti_split_3d: str | bool = "annotate",
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "clock_id": clock_id,
            "observation_ns": observation_ns,
            "evidence_source": evidence_source,
            "stride": stride,
            "roi_bounds_m": roi_bounds_m,
            "plane_hint": plane_hint,
            "entity_hints": list(entity_hints),
            "enable_entity_graph": enable_entity_graph,
            "enable_clearance_field": enable_clearance_field,
            "enable_tracking": enable_tracking,
            "effector_poses_world": effector_poses_world,
            "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
            "detect_intruders": detect_intruders,
            "tracking_entity_ids": list(tracking_entity_ids) if tracking_entity_ids is not None else None,
            "entity_graph_voxel_size_m": entity_graph_voxel_size_m,
            "entity_graph_min_points": entity_graph_min_points,
            "entity_graph_max_entities": entity_graph_max_entities,
            "entity_graph_mode": entity_graph_mode,
            "observation_tag": observation_tag,
            "station_xyyaw": list(station_xyyaw) if station_xyyaw is not None else None,
            "expected_cursor": _cursor_opt(expected_cursor),
            "drop_stale_observation": drop_stale_observation,
            "camera_fusion_policy": str(camera_fusion_policy),
            "unmerge_crowded_clusters": unmerge_crowded_clusters,
            "far_plane_is_free_space": bool(far_plane_is_free_space) if far_plane_is_free_space is not None else None,
            "receptacle_residual_min_height_m": (
                float(receptacle_residual_min_height_m) if receptacle_residual_min_height_m is not None else None
            ),
            "anti_split_3d": anti_split_3d,
            "transaction_id": transaction_id,
        }
        return self._transport.write(
            self._scene_id,
            "ingest_frames",
            payload,
            frames=frames,
            mask_hints=mask_hints,
        )

    def track_step(
        self,
        frames: Sequence[Any],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str, Any] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        detect_intruders: bool = True,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "clock_id": clock_id,
            "observation_ns": observation_ns,
            "entity_ids": list(entity_ids) if entity_ids is not None else None,
            "effector_poses_world": effector_poses_world,
            "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
            "detect_intruders": detect_intruders,
            "expected_cursor": _cursor_opt(expected_cursor),
            "cursor": _cursor_opt(cursor),
            "transaction_id": transaction_id,
        }
        return self._transport.write(self._scene_id, "track_step", payload, frames=frames)

    def track_step_fast(
        self,
        frames: Sequence[Any],
        *,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        entity_ids: Sequence[str] | None = None,
        effector_poses_world: Mapping[str, Any] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        roi_radius_m: float = 0.18,
        stride: int = 4,
        retain_frames: bool = False,
        detect_intruders: bool = False,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Ultra-low-latency (<2 ms p95) sub-step tracking tick preserving surfels, clearance, and receptacles."""
        payload: dict[str, Any] = {
            "clock_id": clock_id,
            "observation_ns": observation_ns,
            "entity_ids": list(entity_ids) if entity_ids is not None else None,
            "effector_poses_world": effector_poses_world,
            "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
            "roi_radius_m": float(roi_radius_m),
            "stride": int(stride),
            "retain_frames": bool(retain_frames),
            "detect_intruders": bool(detect_intruders),
            "expected_cursor": _cursor_opt(expected_cursor),
            "cursor": _cursor_opt(cursor),
            "transaction_id": transaction_id,
        }
        return self._transport.write(self._scene_id, "track_step_fast", payload, frames=frames)

    def select_surface_target(
        self,
        *,
        entity_id: str,
        point_index: int | None = None,
        target_xyz_m: Sequence[float] | None = None,
        reviewer_id: str = "operator",
        reason: str = "operator_selection",
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "select_surface_target",
            {
                "entity_id": entity_id,
                "point_index": point_index,
                "target_xyz_m": list(target_xyz_m) if target_xyz_m is not None else None,
                "reviewer_id": reviewer_id,
                "reason": reason,
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
        )

    def bind_entity(
        self,
        entity_id: str,
        camera_id: str,
        pixel_uv: Sequence[int],
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        station_xyyaw: Sequence[float] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "bind_entity",
            {
                "entity_id": entity_id,
                "camera_id": camera_id,
                "pixel_uv": [int(pixel_uv[0]), int(pixel_uv[1])],
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "station_xyyaw": list(station_xyyaw) if station_xyyaw is not None else None,
                "transaction_id": transaction_id,
            },
        )

    def register_region(
        self,
        region: Any,
        *,
        mode: str | None = None,
        wall_peel_m: float | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "register_region",
            {
                "region": region,
                "mode": mode,
                "wall_peel_m": wall_peel_m,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
        )

    def register_receptacle(
        self,
        receptacle_id: str,
        *,
        mode: str = "container",
        bounds_xy_m: Sequence[float] | None = None,
        center_world_xyz_m: Sequence[float] | None = None,
        half_extents_xy_m: Sequence[float] | None = None,
        floor_z_m: float | None = None,
        rim_z_m: float | None = None,
        support_plane_z_m: float | None = None,
        entity_id: str | None = None,
        seed_world_xyz_m: Sequence[float] | None = None,
        wall_peel_m: float | None = None,
        mask_bool_hw: Any | None = None,
        camera_id: str | None = None,
        mask_hints: Sequence[Any] = (),
        polygon_xy_m: Sequence[Sequence[float]] | None = None,
        union_with_bounds: bool = False,
        expand_footprint: bool = False,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Register a persistent 3D container or surface ReceptacleModel3D (synced with region queries)."""
        eff_masks: list[Any] = list(mask_hints or ())
        if mask_bool_hw is not None:
            eff_masks.insert(
                0,
                {
                    "camera_id": str(camera_id or ""),
                    "mask_bool_hw": mask_bool_hw,
                    "hint_id": f"receptacle:{receptacle_id}",
                    "source_id": "register_receptacle",
                },
            )
        norm_poly = (
            [[float(pt[0]), float(pt[1])] for pt in polygon_xy_m] if polygon_xy_m is not None else None
        )
        return self._transport.write(
            self._scene_id,
            "register_receptacle",
            {
                "receptacle_id": str(receptacle_id),
                "mode": mode,
                "bounds_xy_m": list(bounds_xy_m) if bounds_xy_m is not None else None,
                "center_world_xyz_m": list(center_world_xyz_m) if center_world_xyz_m is not None else None,
                "half_extents_xy_m": list(half_extents_xy_m) if half_extents_xy_m is not None else None,
                "floor_z_m": float(floor_z_m) if floor_z_m is not None else None,
                "rim_z_m": float(rim_z_m) if rim_z_m is not None else None,
                "support_plane_z_m": float(support_plane_z_m) if support_plane_z_m is not None else None,
                "entity_id": entity_id,
                "seed_world_xyz_m": list(seed_world_xyz_m) if seed_world_xyz_m is not None else None,
                "wall_peel_m": float(wall_peel_m) if wall_peel_m is not None else None,
                "camera_id": str(camera_id) if camera_id is not None else None,
                "polygon_xy_m": norm_poly,
                "union_with_bounds": bool(union_with_bounds),
                "expand_footprint": bool(expand_footprint),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
            mask_hints=eff_masks,
        )

    def merge_region_observation(
        self,
        region_id: str,
        frames: Sequence[Any],
        *,
        robot_link_capsules_world: Sequence[Any] | None = None,
        replace: bool = False,
        max_age_revisions: int | None = None,
        mask_hints: Sequence[Any] = (),
        update_entity_graph: bool = True,
        update_clearance_field: bool = True,
        unmerge_crowded_clusters: bool = True,
        plane_z_m: float | None = None,
        dedup_radius_m: float = 0.045,
        clock_id: str | None = None,
        observation_ns: int | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Fuse close-up/wrist calibrated RGB-D or RGB-only frames into persistent interior memory for a registered receptacle."""
        spec = RegionMergeParams(
            region_id=str(region_id),
            replace=bool(replace),
            max_age_revisions=int(max_age_revisions) if max_age_revisions is not None else None,
            update_entity_graph=bool(update_entity_graph),
            update_clearance_field=bool(update_clearance_field),
            unmerge_crowded_clusters=bool(unmerge_crowded_clusters),
            plane_z_m=float(plane_z_m) if plane_z_m is not None else None,
            dedup_radius_m=float(dedup_radius_m),
            clock_id=clock_id,
            observation_ns=int(observation_ns) if observation_ns is not None else None,
        )
        payload: dict[str, Any] = {
            **spec.to_payload(),
            "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
            "expected_cursor": _cursor_opt(expected_cursor),
            "transaction_id": transaction_id,
        }
        return self._transport.write(
            self._scene_id,
            "merge_region_observation",
            payload,
            frames=frames,
            mask_hints=mask_hints,
        )

    def clear_region_observation(
        self,
        region_id: str,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly clear persisted interior memory and region clearance voxels for ``region_id``."""
        return self._transport.write(
            self._scene_id,
            "clear_region_observation",
            {
                "region_id": str(region_id),
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
        )

    def publish_entity_lifecycle(
        self,
        entity_id: str,
        world_xyz_m: Sequence[float] | None,
        *,
        state: str = "in_fov_verified",
        station_xyyaw: Sequence[float] | None = None,
        fov_status: str = "in_fov",
        observing_camera_id: str | None = None,
        effector_id: str | None = None,
        reason: str = "runtime_lifecycle_update",
        metrics: Mapping[str, Any] | None = None,
        cause: str = "observation",
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "publish_entity_lifecycle",
            {
                "entity_id": entity_id,
                "world_xyz_m": list(world_xyz_m) if world_xyz_m is not None else None,
                "state": state,
                "station_xyyaw": list(station_xyyaw) if station_xyyaw is not None else None,
                "fov_status": fov_status,
                "observing_camera_id": observing_camera_id,
                "effector_id": effector_id,
                "reason": reason,
                "metrics": dict(metrics) if metrics else None,
                "cause": cause,
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
        )

    def mark_entity_held(
        self,
        entity_id: str,
        *,
        effector_id: str = "default_effector",
        effector_pose_se3: Any = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "mark_entity_held",
            {
                "entity_id": entity_id,
                "effector_id": effector_id,
                "effector_pose_se3": effector_pose_se3,
                "expected_cursor": _cursor_opt(expected_cursor),
                "cursor": _cursor_opt(cursor),
                "transaction_id": transaction_id,
            },
        )

    def pin_cursor(
        self,
        cursor: SceneCursor | Mapping[str, Any],
        *,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Pin a retained milestone cursor against snapshot, RGB-D, and clearance-field eviction."""
        return self._transport.write(
            self._scene_id,
            "pin_cursor",
            {"cursor": _cursor_opt(cursor), "label": label},
        )

    def unpin_cursor(self, cursor: SceneCursor | Mapping[str, Any]) -> dict[str, Any]:
        """Release a previously pinned milestone cursor."""
        return self._transport.write(
            self._scene_id,
            "unpin_cursor",
            {"cursor": _cursor_opt(cursor)},
        )

    def mark_entity_released(
        self,
        entity_id: str,
        *,
        release_xyz_m: Sequence[float] | None = None,
        settling: bool = True,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "mark_entity_released",
            {
                "entity_id": entity_id,
                "release_xyz_m": list(release_xyz_m) if release_xyz_m is not None else None,
                "settling": settling,
                "expected_cursor": _cursor_opt(expected_cursor),
                "cursor": _cursor_opt(cursor),
                "transaction_id": transaction_id,
            },
        )

    def mark_entity_relocated(
        self,
        entity_id: str,
        world_xyz_m: Sequence[float] | None = None,
        *,
        camera_id: str | None = None,
        pixel_uv: Sequence[int] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        station_xyyaw: Sequence[float] | None = None,
        verify: bool = True,
        surface_tol_m: float = 0.025,
        occlude_margin_m: float = 0.015,
        min_appearance_similarity: float = 0.35,
        region_id: str | None = None,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        whole_cavity_verify: bool = False,
        min_added_volume_cm3: float = 3.0,
        robot_link_capsules_world: Sequence[Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "mark_entity_relocated",
            {
                "entity_id": entity_id,
                "world_xyz_m": list(world_xyz_m) if world_xyz_m is not None else None,
                "camera_id": camera_id,
                "pixel_uv": [int(pixel_uv[0]), int(pixel_uv[1])] if pixel_uv is not None else None,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "station_xyyaw": list(station_xyyaw) if station_xyyaw is not None else None,
                "verify": verify,
                "surface_tol_m": surface_tol_m,
                "occlude_margin_m": occlude_margin_m,
                "min_appearance_similarity": min_appearance_similarity,
                "region_id": region_id,
                "before_cursor": _cursor_opt(before_cursor),
                "whole_cavity_verify": bool(whole_cavity_verify),
                "min_added_volume_cm3": float(min_added_volume_cm3),
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                "transaction_id": transaction_id,
            },
        )

    def register_affordance_anchor(
        self,
        anchor_id: str,
        world_xyz_m: Sequence[float],
        *,
        entity_id: str | None = None,
        kind: str = "affordance",
        metadata: Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "register_affordance_anchor",
            {
                "anchor_id": anchor_id,
                "world_xyz_m": list(world_xyz_m),
                "entity_id": entity_id,
                "kind": kind,
                "metadata": dict(metadata) if metadata else None,
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
        )

    def clear_affordance_anchors(
        self,
        entity_id: str | None = None,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "clear_affordance_anchors",
            {
                "entity_id": entity_id,
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
        )

    def register_affordance_prior(self, spec: Any, *, transaction_id: str | None = None) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "register_affordance_prior",
            {"spec": spec, "transaction_id": transaction_id},
        )

    def register_prismatic_fixture(
        self,
        fixture_id: str,
        *,
        camera_id: str,
        front_face_pixel_uv: Sequence[int],
        pull_normal_xy: Sequence[float],
        baseline_state: str = "closed",
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "register_prismatic_fixture",
            {
                "fixture_id": fixture_id,
                "camera_id": camera_id,
                "front_face_pixel_uv": [int(front_face_pixel_uv[0]), int(front_face_pixel_uv[1])],
                "pull_normal_xy": [float(pull_normal_xy[0]), float(pull_normal_xy[1])],
                "baseline_state": baseline_state,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
        )

    def register_revolute_fixture(
        self,
        fixture_id: str,
        *,
        camera_id: str,
        panel_pixel_uv: Sequence[int],
        hinge_xyz_m: Sequence[float],
        hinge_axis: str = "z",
        baseline_state: str = "closed",
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        return self._transport.write(
            self._scene_id,
            "register_revolute_fixture",
            {
                "fixture_id": fixture_id,
                "camera_id": camera_id,
                "panel_pixel_uv": [int(panel_pixel_uv[0]), int(panel_pixel_uv[1])],
                "hinge_xyz_m": [float(hinge_xyz_m[0]), float(hinge_xyz_m[1]), float(hinge_xyz_m[2])],
                "hinge_axis": hinge_axis,
                "baseline_state": baseline_state,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
        )

    def reanchor_revolute_fixture(
        self,
        fixture_id: str,
        *,
        hinge_xyz_m: Sequence[float] | None = None,
        camera_id: str | None = None,
        panel_pixel_uv: Sequence[int] | None = None,
        panel_xyz_m: Sequence[float] | None = None,
        closed_panel_normal_xyz: Sequence[float] | None = None,
        hinge_axis: str | None = None,
        baseline_state: str | None = None,
        preserve_baseline_state: bool = True,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> dict[str, Any]:
        spec = ReanchorRevoluteParams(
            fixture_id=str(fixture_id),
            hinge_xyz_m=(float(hinge_xyz_m[0]), float(hinge_xyz_m[1]), float(hinge_xyz_m[2])) if hinge_xyz_m is not None else None,
            camera_id=camera_id,
            panel_pixel_uv=(int(panel_pixel_uv[0]), int(panel_pixel_uv[1])) if panel_pixel_uv is not None else None,
            panel_xyz_m=(float(panel_xyz_m[0]), float(panel_xyz_m[1]), float(panel_xyz_m[2])) if panel_xyz_m is not None else None,
            closed_panel_normal_xyz=(
                (float(closed_panel_normal_xyz[0]), float(closed_panel_normal_xyz[1]), float(closed_panel_normal_xyz[2]))
                if closed_panel_normal_xyz is not None
                else None
            ),
            hinge_axis=hinge_axis,
            baseline_state=baseline_state,
            preserve_baseline_state=bool(preserve_baseline_state),
        )
        return self._transport.write(
            self._scene_id,
            "reanchor_revolute_fixture",
            {
                **spec.to_payload(),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "transaction_id": transaction_id,
            },
        )


class SceneQueries:
    """Plane 2 (Query): read-only, lock-free, cursor-pinned spatial queries for agents and planners."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = str(scene_id)

    def _call(
        self,
        query_name: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any:
        return self._transport.query(
            self._scene_id,
            query_name,
            payload,
            frames=frames,
            mask_hints=mask_hints,
        )

    def align_vo_frame(
        self,
        frame: Any,
        *,
        dynamic_entities: Mapping[str, Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run read-only Schur-gated RGB-D visual odometry alignment for a single calibrated frame."""
        return self._call(
            "align_vo_frame",
            {
                "dynamic_entities": dynamic_entities,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
            },
            frames=[frame],
        )

    def snapshot(
        self,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            "snapshot",
            {"at_cursor": _cursor_opt(at_cursor), "expected_cursor": _cursor_opt(expected_cursor)},
        )

    def entity_states(
        self,
        *,
        entity_id: str | None = None,
        include_projected_bboxes: bool = True,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            "entity_states",
            {
                "entity_id": entity_id,
                "include_projected_bboxes": bool(include_projected_bboxes),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
            },
        )

    def entity_lifecycles(
        self,
        *,
        entity_id: str | None = None,
        states: Sequence[str] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            "entity_lifecycles",
            {
                "entity_id": entity_id,
                "states": list(states) if states is not None else None,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
            },
        )

    def entity_track(
        self,
        entity_id: str,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            "entity_track",
            {
                "entity_id": entity_id,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
            },
        )

    def scene_delta(
        self,
        before_cursor: SceneCursor | Mapping[str, Any],
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        entity_ids: Sequence[str] | None = None,
        translation_threshold_m: float = 0.012,
        rotation_threshold_deg: float = 8.0,
        lift_threshold_m: float = 0.015,
    ) -> dict[str, Any]:
        return self._call(
            "scene_delta",
            {
                "before_cursor": _cursor_opt(before_cursor),
                "after_cursor": _cursor_opt(after_cursor),
                "entity_ids": list(entity_ids) if entity_ids is not None else None,
                "translation_threshold_m": translation_threshold_m,
                "rotation_threshold_deg": rotation_threshold_deg,
                "lift_threshold_m": lift_threshold_m,
            },
        )

    def local_roi_change(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        camera_ids: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "local_roi_change",
            {
                "roi_center_xyz_m": list(roi_center_xyz_m),
                "radius_m": float(radius_m),
                "before_cursor": _cursor_opt(before_cursor),
                "after_cursor": _cursor_opt(after_cursor),
                "camera_ids": list(camera_ids) if camera_ids is not None else None,
                **kwargs,
            },
        )

    def query_pixels(
        self,
        queries: Sequence[Mapping[str, Any]],
        *,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Backproject calibrated 2D pixels ``(camera_id, u, v, patch_radius_px)`` to 3D world coords & surface normals."""
        eff_at = at_cursor if at_cursor is not None else cursor
        norm_q = [
            item.to_payload() if hasattr(item, "to_payload") else dict(item)
            for item in queries
        ]
        return self._call(
            "query_pixels",
            {
                "queries": norm_q,
                "at_cursor": _cursor_opt(eff_at, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )

    def observe_roi(
        self,
        camera_id: str,
        *,
        bbox_px: Sequence[float] | None = None,
        zoom: float = 1.0,
        include_rgb_crop: bool = False,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Cursor-pinned read-only calibrated ROI inspection returning crop intrinsics, depth quantiles, and entities."""
        eff_at = at_cursor if at_cursor is not None else cursor
        return self._call(
            "observe_roi",
            {
                "camera_id": str(camera_id),
                "bbox_px": [float(v) for v in bbox_px] if bbox_px is not None else None,
                "zoom": float(zoom),
                "include_rgb_crop": bool(include_rgb_crop),
                "at_cursor": _cursor_opt(eff_at, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )

    def query_articulation(
        self,
        fixture_id: str,
        *,
        kind: str = "auto",
        hinge_xyz_m: Sequence[float] | None = None,
        axis_xyz: Sequence[float] | None = None,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Unified read-only articulation query (revolute or prismatic) from registered baselines or stateless 3D state."""
        return self._call(
            "query_articulation",
            {
                "fixture_id": str(fixture_id),
                "kind": str(kind),
                "hinge_xyz_m": [float(v) for v in hinge_xyz_m] if hinge_xyz_m is not None else None,
                "axis_xyz": [float(v) for v in axis_xyz] if axis_xyz is not None else None,
                "before_cursor": _cursor_opt(before_cursor, default_scene_id=self._scene_id),
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
                **kwargs,
            },
        )

    def swept_clearance(
        self,
        waypoints: Sequence[Any],
        tool_capsule: Any,
        held_obb: Any = None,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        exclude_support_plane_m: float | None = None,
        support_plane_z_m: float | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        use_merged_region_memory: bool = True,
        exclude_goal_radius_m: float = 0.0,
        exclude_target_xyz_m: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "swept_clearance",
            {
                "waypoints": waypoints,
                "tool_capsule": tool_capsule,
                "held_obb": held_obb,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "exclude_support_plane_m": exclude_support_plane_m,
                "support_plane_z_m": support_plane_z_m,
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                "use_merged_region_memory": bool(use_merged_region_memory),
                "exclude_goal_radius_m": float(exclude_goal_radius_m),
                "exclude_target_xyz_m": [float(v) for v in exclude_target_xyz_m] if exclude_target_xyz_m is not None else None,
                **kwargs,
            },
        )

    def tool_tip_clearance(
        self,
        tool_center_xyz_m: Sequence[float],
        *,
        foreground_occupancy_mode: str = "center_median",
        jaw_span_m: float | None = None,
        jaw_axis_world: Sequence[float] | None = None,
        min_foreground_pixels: int = 3,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tool_center_xyz_m": list(tool_center_xyz_m),
            "foreground_occupancy_mode": str(foreground_occupancy_mode),
            "jaw_span_m": float(jaw_span_m) if jaw_span_m is not None else None,
            "jaw_axis_world": [float(v) for v in jaw_axis_world] if jaw_axis_world is not None else None,
            "min_foreground_pixels": int(min_foreground_pixels),
            "at_cursor": _cursor_opt(at_cursor),
            "expected_cursor": _cursor_opt(expected_cursor),
            **kwargs,
        }
        return self._call("tool_tip_clearance", payload)

    def lift_evacuation(
        self,
        reference_point_xyz_m: Sequence[float],
        *,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "lift_evacuation",
            {
                "reference_point_xyz_m": list(reference_point_xyz_m),
                "before_cursor": _cursor_opt(before_cursor),
                "after_cursor": _cursor_opt(after_cursor),
                **kwargs,
            },
        )

    def bimodal_foreground(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "bimodal_foreground",
            {
                "roi_center_xyz_m": list(roi_center_xyz_m),
                "radius_m": float(radius_m),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def precision_feature(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        expected_kind: str | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        return self._call(
            "precision_feature",
            {
                "roi_center_xyz_m": list(roi_center_xyz_m),
                "radius_m": float(radius_m),
                "expected_kind": expected_kind,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def mating_alignment(
        self,
        male_pose_or_feature: Any,
        female_feature_or_roi: Any,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "mating_alignment",
            {
                "male_pose_or_feature": male_pose_or_feature,
                "female_feature_or_roi": female_feature_or_roi,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def verify_contact(
        self,
        contact: Any,
        *,
        surface_tol_m: float = 0.022,
        free_margin_m: float = 0.028,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            "verify_contact",
            {
                "contact": contact,
                "surface_tol_m": surface_tol_m,
                "free_margin_m": free_margin_m,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
            },
        )

    def surface_continuity(
        self,
        entity_id: str,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "surface_continuity",
            {
                "entity_id": entity_id,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def entity_separation(
        self,
        entity_id: str,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        compare_against_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "entity_separation",
            {
                "entity_id": entity_id,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "compare_against_cursor": _cursor_opt(compare_against_cursor),
                **kwargs,
            },
        )

    def grasp_retention(
        self,
        entity_id: str,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        compare_against_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "grasp_retention",
            {
                "entity_id": entity_id,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "compare_against_cursor": _cursor_opt(compare_against_cursor),
                **kwargs,
            },
        )

    def region_containment(
        self,
        entity_id: str,
        *,
        region_id: str,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        compare_against_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "region_containment",
            {
                "entity_id": entity_id,
                "region_id": region_id,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                "compare_against_cursor": _cursor_opt(compare_against_cursor),
                **kwargs,
            },
        )

    def propose_drop_slots(
        self,
        region_id: str,
        *,
        item_footprint_xy_m: Sequence[float] | None = None,
        item_entity_id: str | None = None,
        item_yaw_rad: float | None = None,
        max_slots: int = 4,
        min_wall_margin_m: float = 0.015,
        min_clearance_m: float = 0.020,
        allow_stable_stacking: bool = False,
        max_stack_height_m: float | None = None,
        packing_mode: str = "balanced",
        allow_tight_fallback: bool = False,
        use_merged_region_memory: bool = True,
        robot_link_capsules_world: Sequence[Any] | None = None,
        reachable_xy_bounds_m: Sequence[float] | None = None,
        reachable_circles_xy_m: Sequence[Mapping[str, Any]] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Query ranked collision-free interior drop slots inside a registered receptacle or region."""
        spec = DropSlotQueryParams.from_payload(
            {
                "region_id": str(region_id),
                "item_footprint_xy_m": item_footprint_xy_m,
                "item_entity_id": item_entity_id,
                "item_yaw_rad": item_yaw_rad,
                "max_slots": max_slots,
                "min_wall_margin_m": min_wall_margin_m,
                "min_clearance_m": min_clearance_m,
                "allow_stable_stacking": allow_stable_stacking,
                "max_stack_height_m": max_stack_height_m,
                "packing_mode": packing_mode,
                "allow_tight_fallback": allow_tight_fallback,
                "use_merged_region_memory": use_merged_region_memory,
                "reachable_xy_bounds_m": reachable_xy_bounds_m,
                "reachable_circles_xy_m": reachable_circles_xy_m,
            }
        )
        return self._call(
            "propose_drop_slots",
            {
                **spec.to_payload(),
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
            },
        )

    def verify_relocation(
        self,
        entity_id: str,
        *,
        region_id: str | None = None,
        target_xyz_m: Sequence[float] | None = None,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        min_added_volume_cm3: float = 3.0,
        allow_cross_id_association: bool = True,
        use_merged_region_memory: bool = True,
        robot_link_capsules_world: Sequence[Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read-only whole-cavity volumetric relocation verification with cross-ID association."""
        return self._call(
            "verify_relocation",
            {
                "entity_id": str(entity_id),
                "region_id": region_id,
                "target_xyz_m": list(target_xyz_m) if target_xyz_m is not None else None,
                "before_cursor": _cursor_opt(before_cursor),
                "min_added_volume_cm3": float(min_added_volume_cm3),
                "allow_cross_id_association": bool(allow_cross_id_association),
                "use_merged_region_memory": bool(use_merged_region_memory),
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
            },
        )

    def refine_entity_xy_from_overhead_rgb(
        self,
        frames: Sequence[Any],
        *,
        mask_hints: Sequence[Any] = (),
        plane_z_m: float | None = None,
        region_id: str | None = None,
        entity_id: str | None = None,
        dedup_radius_m: float = 0.045,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Read-only calibrated RGB-only overhead ray-plane XY refinement with label-agnostic 3D cavity deduplication."""
        return self._call(
            "refine_entity_xy_from_overhead_rgb",
            {
                "plane_z_m": float(plane_z_m) if plane_z_m is not None else None,
                "region_id": str(region_id) if region_id is not None else None,
                "entity_id": str(entity_id) if entity_id is not None else None,
                "dedup_radius_m": float(dedup_radius_m),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
            },
            frames=frames,
            mask_hints=mask_hints,
        )

    def verify_receptacle_stability(
        self,
        region_id: str | None = None,
        *,
        entity_id: str | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        mask_bool_hw: Any | None = None,
        camera_id: str | None = None,
        mask_hints: Sequence[Any] = (),
        displacement_threshold_m: float = 0.020,
        min_visible_envelope_fraction: float = 0.65,
        min_extent_consistency_ratio: float = 0.72,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Pre-release verification distinguishing genuine rigid displacement from robot occlusion / one-sided mask clipping."""
        eff_masks: list[Any] = list(mask_hints or ())
        if mask_bool_hw is not None:
            eff_masks.insert(
                0,
                {
                    "camera_id": str(camera_id or ""),
                    "mask_bool_hw": mask_bool_hw,
                    "hint_id": f"stability:{region_id or entity_id or 'target'}",
                    "source_id": "verify_receptacle_stability",
                },
            )
        spec = ReceptacleStabilityParams(
            region_id=str(region_id) if region_id is not None else None,
            entity_id=str(entity_id) if entity_id is not None else None,
            camera_id=str(camera_id) if camera_id is not None else None,
            displacement_threshold_m=float(displacement_threshold_m),
            min_visible_envelope_fraction=float(min_visible_envelope_fraction),
            min_extent_consistency_ratio=float(min_extent_consistency_ratio),
        )
        return self._call(
            "verify_receptacle_stability",
            {
                **spec.to_payload(),
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
            },
            mask_hints=eff_masks,
        )

    def free_space_in_region(
        self,
        region_id: str,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "free_space_in_region",
            {
                "region_id": region_id,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def free_space_in_subregion(
        self,
        region_id: str,
        direction: str,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "free_space_in_subregion",
            {
                "region_id": region_id,
                "direction": direction,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def approach_clearance(
        self,
        start_xyz_m: Sequence[float],
        target_xyz_m: Sequence[float],
        *,
        robot_link_capsules_world: Sequence[Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "approach_clearance",
            {
                "start_xyz_m": list(start_xyz_m),
                "target_xyz_m": list(target_xyz_m),
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def grasp_geometry(
        self,
        entity_id: str,
        *,
        parallax_correction: bool = True,
        robot_link_capsules_world: Sequence[Any] | None = None,
        base_xy_m: Sequence[float] | None = None,
        r_vertical_max_m: float | None = None,
        preferred_reach_range_m: Sequence[float] | None = None,
        max_approach_tilt_rad: float = 0.0,
        open_jaw_span_m: float | None = None,
        finger_pad_length_m: float = 0.045,
        wrist_to_tcp_m: float = 0.125,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        reach = ReachCapabilitySpec(
            base_xy_m=(float(base_xy_m[0]), float(base_xy_m[1])) if base_xy_m is not None else None,
            r_vertical_max_m=float(r_vertical_max_m) if r_vertical_max_m is not None else None,
            preferred_reach_range_m=(
                (float(preferred_reach_range_m[0]), float(preferred_reach_range_m[1]))
                if preferred_reach_range_m is not None
                else None
            ),
            max_approach_tilt_rad=float(max_approach_tilt_rad),
            open_jaw_span_m=float(open_jaw_span_m) if open_jaw_span_m is not None else None,
            finger_pad_length_m=float(finger_pad_length_m),
            wrist_to_tcp_m=float(wrist_to_tcp_m),
        )
        return self._call(
            "grasp_geometry",
            {
                "entity_id": entity_id,
                "parallax_correction": bool(parallax_correction),
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                **reach.to_payload(),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def entity_affordances(
        self,
        entity_id: str,
        *,
        intent: str = "grasp",
        max_jaw_width_m: float | None = None,
        finger_thickness_m: float = 0.015,
        min_grasp_depth_m: float = 0.012,
        check_neighbor_clearance: bool = True,
        use_merged_region_memory: bool = True,
        parallax_correction: bool = True,
        robot_link_capsules_world: Sequence[Any] | None = None,
        base_xy_m: Sequence[float] | None = None,
        r_vertical_max_m: float | None = None,
        preferred_reach_range_m: Sequence[float] | None = None,
        max_approach_tilt_rad: float = 0.0,
        open_jaw_span_m: float | None = None,
        finger_pad_length_m: float = 0.045,
        wrist_to_tcp_m: float = 0.125,
        push_target_xy_m: Sequence[float] | None = None,
        entity_mask_by_camera: Mapping[str, Any] | None = None,
        mask_hints: Sequence[Any] = (),
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        reach = ReachCapabilitySpec(
            base_xy_m=(float(base_xy_m[0]), float(base_xy_m[1])) if base_xy_m is not None else None,
            r_vertical_max_m=float(r_vertical_max_m) if r_vertical_max_m is not None else None,
            preferred_reach_range_m=(
                (float(preferred_reach_range_m[0]), float(preferred_reach_range_m[1]))
                if preferred_reach_range_m is not None
                else None
            ),
            max_approach_tilt_rad=float(max_approach_tilt_rad),
            open_jaw_span_m=float(open_jaw_span_m) if open_jaw_span_m is not None else None,
            finger_pad_length_m=float(finger_pad_length_m),
            wrist_to_tcp_m=float(wrist_to_tcp_m),
        )
        eff_masks: list[Any] = list(mask_hints or ())
        if entity_mask_by_camera:
            for cid_e, m_e in entity_mask_by_camera.items():
                if m_e is not None:
                    eff_masks.append(
                        {
                            "camera_id": str(cid_e),
                            "mask_bool_hw": m_e,
                            "hint_id": f"aff:{entity_id}:{cid_e}",
                            "source_id": "entity_affordances",
                        }
                    )
        return self._call(
            "entity_affordances",
            {
                "entity_id": entity_id,
                "intent": intent,
                "max_jaw_width_m": float(max_jaw_width_m) if max_jaw_width_m is not None else None,
                "finger_thickness_m": float(finger_thickness_m),
                "min_grasp_depth_m": float(min_grasp_depth_m),
                "check_neighbor_clearance": bool(check_neighbor_clearance),
                "use_merged_region_memory": bool(use_merged_region_memory),
                "parallax_correction": bool(parallax_correction),
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                "push_target_xy_m": [float(push_target_xy_m[0]), float(push_target_xy_m[1])] if push_target_xy_m is not None else None,
                **reach.to_payload(),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
            mask_hints=eff_masks,
        )

    def discover_prior_candidates(
        self,
        prior_label_or_spec_id: str | None = None,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "discover_prior_candidates",
            {
                "prior_label_or_spec_id": prior_label_or_spec_id,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def prismatic_articulation(
        self,
        fixture_id: str,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "prismatic_articulation",
            {
                "fixture_id": fixture_id,
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def revolute_articulation(
        self,
        fixture_id: str,
        *,
        robot_link_capsules_world: Sequence[Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "revolute_articulation",
            {
                "fixture_id": fixture_id,
                "robot_link_capsules_world": _capsules_opt(robot_link_capsules_world),
                "at_cursor": _cursor_opt(at_cursor),
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def assess_spatial_requirements(
        self,
        *,
        entity_id: str = "red_cylinder",
        task_mode: str = "body_grasp",
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._call(
            "assess_spatial_requirements",
            {
                "entity_id": entity_id,
                "task_mode": task_mode,
                "expected_cursor": _cursor_opt(expected_cursor),
                **kwargs,
            },
        )

    def revalidate_spatial_requirements(
        self,
        assessment_id: str,
        *,
        reference_clock_id: str | None = None,
        reference_ns: int | None = None,
    ) -> dict[str, Any]:
        return self._call(
            "revalidate_spatial_requirements",
            {
                "assessment_id": assessment_id,
                "reference_clock_id": reference_clock_id,
                "reference_ns": reference_ns,
            },
        )

    def evaluate_viewpoints(
        self,
        assessment_id: str,
        *,
        candidates_xyz_m: Sequence[Sequence[float]],
        reference_xyz_m: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            "evaluate_viewpoints",
            {
                "assessment_id": assessment_id,
                "candidates_xyz_m": [list(p) for p in candidates_xyz_m],
                "reference_xyz_m": list(reference_xyz_m) if reference_xyz_m is not None else None,
            },
        )

    def release_assessment(self, assessment_id: str) -> dict[str, Any]:
        return self._call("release_assessment", {"assessment_id": assessment_id})


class SceneViewer:
    """Plane 3 (View): decoupled cursor-pinned geometry & projection endpoints for human UIs."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = str(scene_id)

    def snapshot(
        self,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._transport.view(
            self._scene_id,
            "snapshot",
            {"at_cursor": _cursor_opt(at_cursor), "expected_cursor": _cursor_opt(expected_cursor)},
        )

    def surfels(
        self,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._transport.view(
            self._scene_id,
            "surfels",
            {"expected_cursor": _cursor_opt(expected_cursor)},
        )

    def surface_target_view(
        self,
        entity_id: str,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._transport.view(
            self._scene_id,
            "surface_target_view",
            {"entity_id": entity_id, "expected_cursor": _cursor_opt(expected_cursor)},
        )

    def views_metadata(
        self,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Public read-only camera/supporting-observation/reference-pose metadata for ``at_cursor``."""
        return self._transport.view(
            self._scene_id,
            "views_metadata",
            {"at_cursor": _cursor_opt(at_cursor), "expected_cursor": _cursor_opt(expected_cursor)},
        )

    def project_active_entities(
        self,
        camera_obs_or_id: Any,
        *,
        include_affordances: bool = True,
        query_points_xyz_m: Mapping[str, Sequence[float]] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self._transport.view(
            self._scene_id,
            "project_active_entities",
            {
                "camera_obs_or_id": camera_obs_or_id,
                "include_affordances": include_affordances,
                "query_points_xyz_m": query_points_xyz_m,
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
                **kwargs,
            },
        )

    def observe_roi(
        self,
        camera_id: str,
        *,
        bbox_px: Sequence[float] | None = None,
        zoom: float = 1.0,
        include_rgb_crop: bool = True,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Plane-3 viewer ROI crop returning zoomed PNG RGB crop, crop intrinsics, depth stats, and entities."""
        return self._transport.view(
            self._scene_id,
            "observe_roi",
            {
                "camera_id": str(camera_id),
                "bbox_px": [float(v) for v in bbox_px] if bbox_px is not None else None,
                "zoom": float(zoom),
                "include_rgb_crop": bool(include_rgb_crop),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )


class SceneWatcher:
    """Plane 4 (Watch): reactive change and 4D dynamic-event subscriptions."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = str(scene_id)

    def changes_since(self, cursor: SceneCursor | Mapping[str, Any]) -> ChangeEventBatch:
        return self._transport.changes_since(self._scene_id, SceneCursor.from_any(cursor))

    def wait_for_changes(
        self,
        cursor: SceneCursor | Mapping[str, Any],
        *,
        timeout_s: float | None = 5.0,
    ) -> ChangeEventBatch:
        return self._transport.wait_for_changes(
            self._scene_id,
            SceneCursor.from_any(cursor),
            timeout_s=timeout_s,
        )

    def watch(
        self,
        from_cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float = 0.5,
        stop_event: Any = None,
    ) -> Iterator[ChangeEventBatch]:
        cur = SceneCursor.from_any(from_cursor) if from_cursor is not None else None
        return self._transport.watch(
            self._scene_id,
            from_cursor=cur,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            stop_event=stop_event,
        )


class SceneHandle:
    """Client handle to one live stateful scene, exposing Write, Query, View, and Watch planes."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = str(scene_id)
        self.writer = SceneWriter(transport, self._scene_id)
        self.queries = SceneQueries(transport, self._scene_id)
        self.viewer = SceneViewer(transport, self._scene_id)
        self.watcher = SceneWatcher(transport, self._scene_id)

    @property
    def scene_id(self) -> str:
        return self._scene_id

    def info(self) -> SceneInfo:
        return SceneInfo.from_dict(self._transport.get_scene_info(self._scene_id))

    @property
    def cursor(self) -> SceneCursor:
        return self.info().cursor

    def pin_cursor(
        self,
        cursor: SceneCursor | Mapping[str, Any],
        *,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Pin a retained milestone cursor against snapshot, RGB-D, and clearance-field eviction."""
        return self.writer.pin_cursor(cursor, label=label)

    def unpin_cursor(self, cursor: SceneCursor | Mapping[str, Any]) -> dict[str, Any]:
        """Release a previously pinned milestone cursor."""
        return self.writer.unpin_cursor(cursor)

    def pinned_cursors(self) -> list[dict[str, Any]]:
        """List currently pinned milestone cursors for this scene."""
        res = self._transport.query(self._scene_id, "pinned_cursors", {})
        return list(res.get("pinned_cursors", []))

    def reset(
        self,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        reason: str = "explicit_reset",
        epoch_transform_4x4: Sequence[Sequence[float]] | None = None,
        preserve_fixtures: bool | None = None,
    ) -> dict[str, Any]:
        return self._transport.reset_scene(
            self._scene_id,
            {
                "expected_cursor": _cursor_opt(expected_cursor),
                "reason": reason,
                "epoch_transform_4x4": (
                    [[float(v) for v in row] for row in epoch_transform_4x4]
                    if epoch_transform_4x4 is not None
                    else None
                ),
                "preserve_fixtures": bool(preserve_fixtures) if preserve_fixtures is not None else None,
            },
        )

    def close(self) -> dict[str, Any]:
        return self._transport.close_scene(self._scene_id)


class SceneClient:
    """Thin client for an EvidenceScene Stateful Spatial State Service."""

    def __init__(self, transport: ServiceTransport) -> None:
        self._transport = transport

    @classmethod
    def in_process(cls, service: LocalServiceDispatch) -> SceneClient:
        """Attach directly to an in-process ``SceneService`` with zero-copy RGB-D ingestion."""
        return cls(LocalTransport(service))

    @classmethod
    def connect(
        cls,
        url: str,
        *,
        timeout_s: float = 30.0,
        use_shm: bool | None = None,
    ) -> SceneClient:
        """Connect to a running EvidenceScene daemon via ``http://host:port`` or ``unix:///path.sock``."""
        return cls(HttpTransport(url, timeout_s=timeout_s, use_shm=use_shm))

    @property
    def is_local(self) -> bool:
        return self._transport.is_local

    def health(self) -> dict[str, Any]:
        return self._transport.health()

    def list_scenes(self) -> list[SceneInfo]:
        return [SceneInfo.from_dict(item) for item in self._transport.list_scenes()]

    def open_scene(
        self,
        scene_id: str | None = None,
        *,
        frame_id: str = "world",
        if_exists: str = "attach",
        voxel_size_m: float | None = None,
        max_points: int | None = None,
        planar_cell_size_m: float | None = None,
        max_retained_rgbd_revisions: int | None = None,
        max_retained_rgbd_bytes: int | None = None,
        max_retained_rgbd_window_ns: int | None = None,
        max_pinned_cursors: int | None = None,
    ) -> SceneHandle:
        payload: dict[str, Any] = {
            "scene_id": scene_id,
            "frame_id": frame_id,
            "if_exists": if_exists,
            "voxel_size_m": voxel_size_m,
            "max_points": max_points,
            "planar_cell_size_m": planar_cell_size_m,
            "max_retained_rgbd_revisions": max_retained_rgbd_revisions,
            "max_retained_rgbd_bytes": max_retained_rgbd_bytes,
            "max_retained_rgbd_window_ns": max_retained_rgbd_window_ns,
            "max_pinned_cursors": max_pinned_cursors,
        }
        info = SceneInfo.from_dict(self._transport.open_scene(payload))
        return SceneHandle(self._transport, info.scene_id)

    def get_scene(self, scene_id: str) -> SceneHandle:
        info = SceneInfo.from_dict(self._transport.get_scene_info(scene_id))
        return SceneHandle(self._transport, info.scene_id)

    def scene(self, scene_id: str) -> SceneHandle:
        """Return a lazy handle bound to ``scene_id`` without a round-trip."""
        return SceneHandle(self._transport, scene_id)

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> SceneClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
