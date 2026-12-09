"""Plane-1 Write / Command dispatch handlers for SceneService."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from evidencescene.protocol.errors import InvalidRequestError
from evidencescene.protocol.requests import (
    HoldEntity,
    IngestConfig,
    LifecycleUpdate,
    PrismaticFixtureSpec,
    ReanchorFixtureSpec,
    ReceptacleSpec,
    RegionClearParams,
    RegionMergeParams,
    ReleaseEntity,
    RelocateEntity,
    RevoluteFixtureSpec,
    TrackConfig,
    parse_entity_update,
    parse_fixture_spec,
    parse_region_memory,
)
from evidencescene.protocol.types import SceneCursor, json_sanitize
from evidencescene.service._coercion import (
    coerce_entity_hint,
    coerce_frame,
    coerce_mask_hint,
    coerce_plane_hint,
    coerce_roi_bounds,
    normalize_envelope,
    parse_optional_cursor,
    pin_read_snapshot,
    resolve_read_cursors,
    resolve_robot_context,
    serialize_bound_entity,
)


def _parse_write_cursors(scene: Any, p: Mapping[str, Any]) -> tuple[SceneCursor | None, SceneCursor | None]:
    at_cur = parse_optional_cursor(p.get("at_cursor", p.get("cursor")), default_scene_id=scene.scene_id)
    exp_cur = parse_optional_cursor(p.get("expected_cursor"), default_scene_id=scene.scene_id)
    if at_cur is not None and exp_cur is not None and at_cur != exp_cur:
        raise InvalidRequestError(
            "at_cursor and expected_cursor cannot refer to different revisions",
            cursor=scene.runtime.snapshot().cursor,
        )
    return at_cur, exp_cur


def execute_write_action(
    scene: Any,
    action: str,
    p: Mapping[str, Any],
    *,
    frames: Sequence[Any] | None = None,
    mask_hints: Sequence[Any] = (),
) -> Any:
    """Execute one closed Plane-1 write mutation against ``scene`` and return a normalized envelope."""
    rt = scene.runtime
    ev = scene.evaluator
    aff = scene.affordance

    def _wrap_write(res: Any) -> Any:
        return normalize_envelope(res, rt.snapshot().cursor)

    if action == "upsert_robot":
        raw_spec = p.get("robot_spec", p)
        _, exp_cur = _parse_write_cursors(scene, p)
        res = rt.upsert_robot(
            raw_spec,
            expected_cursor=exp_cur,
        )
        return _wrap_write(res)

    if action == "update_robot":
        raw_state = p.get("robot_state", p)
        at_cur, exp_cur = _parse_write_cursors(scene, p)
        res = rt.update_robot(
            raw_state,
            expected_cursor=exp_cur,
            cursor=at_cur,
        )
        return _wrap_write(res)

    if action == "ingest_frames":
        cfg = IngestConfig.from_payload(p)
        raw_frames = frames if frames is not None else p.get("frames", ())
        coerced_frames = [coerce_frame(f) for f in raw_frames]
        raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
        coerced_masks = [coerce_mask_hint(m) for m in raw_masks]
        coerced_entity_hints = [coerce_entity_hint(h) for h in p.get("entity_hints", ())]
        res = rt.ingest_frames(
            coerced_frames,
            clock_id=cfg.clock_id,
            observation_ns=cfg.observation_ns,
            evidence_source=cfg.evidence_source,
            stride=cfg.stride,
            roi_bounds_m=coerce_roi_bounds(p.get("roi_bounds_m")),
            plane_hint=coerce_plane_hint(p.get("plane_hint")),
            entity_hints=coerced_entity_hints,
            mask_hints=coerced_masks,
            enable_entity_graph=cfg.enable_entity_graph,
            enable_clearance_field=cfg.enable_clearance_field,
            enable_tracking=cfg.enable_tracking,
            robot_state=p.get("robot_state"),
            detect_intruders=cfg.detect_intruders,
            tracking_entity_ids=cfg.tracking_entity_ids,
            entity_graph_mode=cfg.entity_graph_mode,
            observation_tag=cfg.observation_tag,
            expected_cursor=parse_optional_cursor(p.get("expected_cursor"), default_scene_id=scene.scene_id),
            drop_stale_observation=cfg.drop_stale_observation,
            far_plane_is_free_space=cfg.far_plane_is_free_space,
            invalidate_free_history=cfg.invalidate_free_history,
        )
        return _wrap_write(res)

    if action == "track_step":
        cfg = TrackConfig.from_payload(p)
        raw_frames = frames if frames is not None else p.get("frames", ())
        coerced_frames = [coerce_frame(f) for f in raw_frames]
        at_cur, exp_cur = _parse_write_cursors(scene, p)
        if cfg.fast:
            res = rt.track_step_fast(
                coerced_frames,
                clock_id=cfg.clock_id,
                observation_ns=cfg.observation_ns,
                entity_ids=cfg.entity_ids,
                robot_state=p.get("robot_state"),
                roi_radius_m=cfg.roi_radius_m,
                stride=cfg.stride,
                retain_frames=cfg.retain_frames,
                detect_intruders=cfg.effective_detect_intruders,
                expected_cursor=exp_cur,
                cursor=at_cur,
            )
        else:
            res = rt.track_step(
                coerced_frames,
                clock_id=cfg.clock_id,
                observation_ns=cfg.observation_ns,
                entity_ids=cfg.entity_ids,
                robot_state=p.get("robot_state"),
                detect_intruders=cfg.effective_detect_intruders,
                expected_cursor=exp_cur,
                cursor=at_cur,
            )
        return _wrap_write(res)

    if action == "update_region_memory":
        spec = parse_region_memory(p)
        exp_cur = parse_optional_cursor(p.get("expected_cursor"), default_scene_id=scene.scene_id)
        if isinstance(spec, RegionClearParams):
            res = rt.clear_region_observation(
                spec.region_id,
                evaluator=ev,
                expected_cursor=exp_cur,
            )
            return _wrap_write(res)
        assert isinstance(spec, RegionMergeParams)
        raw_frames = frames if frames is not None else p.get("frames", ())
        coerced_frames = [coerce_frame(f) for f in raw_frames]
        raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
        coerced_masks = [coerce_mask_hint(m) for m in raw_masks]
        res = rt.merge_region_observation(
            spec.region_id,
            coerced_frames,
            evaluator=ev,
            robot_state=p.get("robot_state"),
            replace=spec.replace,
            max_age_revisions=spec.max_age_revisions,
            mask_hints=coerced_masks,
            update_entity_graph=spec.update_entity_graph,
            update_clearance_field=spec.update_clearance_field,
            plane_z_m=spec.plane_z_m,
            dedup_radius_m=spec.dedup_radius_m,
            clock_id=spec.clock_id,
            observation_ns=spec.observation_ns,
            expected_cursor=exp_cur,
        )
        return _wrap_write(res)

    if action == "bind_entity":
        at_cur, exp_cur = resolve_read_cursors(scene, p)
        uv = p["pixel_uv"]
        st_xyyaw = p.get("station_xyyaw")
        bound = ev.bind_entity(
            str(p["entity_id"]),
            str(p["camera_id"]),
            (int(uv[0]), int(uv[1])),
            cursor=at_cur,
            station_xyyaw=tuple(float(v) for v in st_xyyaw) if st_xyyaw is not None else None,
            expected_cursor=exp_cur,
        )
        return _wrap_write(serialize_bound_entity(bound, rt.snapshot().cursor))

    if action == "update_entity":
        eid = str(p["entity_id"])
        upd = parse_entity_update(p)
        at_cur, exp_cur = _parse_write_cursors(scene, p)

        if isinstance(upd, HoldEntity):
            eff_pose = np.asarray(upd.effector_pose_se3, dtype=np.float64) if upd.effector_pose_se3 is not None else None
            rec, commit_cur = rt._commit_entity_held_with_cursor(
                eid,
                effector_id=upd.effector_id,
                robot_id=upd.robot_id,
                effector_pose_se3=eff_pose,
                expected_cursor=exp_cur,
                cursor=at_cur,
            )
            return normalize_envelope(
                {"cursor": commit_cur.to_dict(), "entity_id": eid, "lifecycle": json_sanitize(rec)},
                commit_cur,
            )

        if isinstance(upd, ReleaseEntity):
            rec, commit_cur = rt._commit_entity_released_with_cursor(
                eid,
                release_xyz_m=upd.release_xyz_m,
                settling=upd.settling,
                robot_id=upd.robot_id,
                effector_id=upd.effector_id,
                expected_cursor=exp_cur,
                cursor=at_cur,
            )
            return normalize_envelope(
                {"cursor": commit_cur.to_dict(), "entity_id": eid, "lifecycle": json_sanitize(rec)},
                commit_cur,
            )

        if isinstance(upd, RelocateEntity):
            pinned_snap, r_at_cur, r_exp_cur = pin_read_snapshot(scene, p)
            rctx = resolve_robot_context(
                scene,
                r_at_cur,
                robot_id=upd.robot_id,
                effector_id=upd.effector_id,
                snap=pinned_snap,
            )
            rec = ev.mark_entity_relocated(
                eid,
                upd.world_xyz_m,
                camera_id=upd.camera_id,
                pixel_uv=upd.pixel_uv,
                cursor=r_at_cur,
                station_xyyaw=upd.station_xyyaw if upd.station_xyyaw is not None else rctx.base_pose_xyyaw,
                verify=upd.verify,
                surface_tol_m=upd.surface_tol_m,
                occlude_margin_m=upd.occlude_margin_m,
                min_appearance_similarity=upd.min_appearance_similarity,
                region_id=upd.region_id,
                before_cursor=parse_optional_cursor(p.get("before_cursor"), default_scene_id=scene.scene_id),
                whole_cavity_verify=upd.whole_cavity_verify,
                min_added_volume_cm3=upd.min_added_volume_cm3,
                robot_link_capsules_world=rctx.link_capsules_world,
                expected_cursor=r_exp_cur,
            )
            return _wrap_write({"cursor": rt.snapshot().cursor.to_dict(), "entity_id": eid, "lifecycle": json_sanitize(rec)})

        assert isinstance(upd, LifecycleUpdate)
        res = rt.publish_entity_lifecycle(
            eid,
            upd.world_xyz_m,
            state=upd.state,
            station_xyyaw=upd.station_xyyaw,
            fov_status=upd.fov_status,
            observing_camera_id=upd.observing_camera_id,
            effector_id=upd.effector_id,
            reason=upd.reason,
            metrics=upd.metrics,
            cause=upd.cause,
            expected_cursor=exp_cur if exp_cur is not None else at_cur,
        )
        return _wrap_write(res)

    if action == "upsert_receptacle":
        at_cur, exp_cur = resolve_read_cursors(scene, p)
        spec = ReceptacleSpec.from_payload(p)
        raw_masks = list(mask_hints) if mask_hints else list(p.get("mask_hints", ()))
        receptacle = ev.register_receptacle(
            spec.receptacle_id,
            mode=spec.mode,
            bounds_xy_m=spec.bounds_xy_m,
            center_world_xyz_m=spec.center_world_xyz_m,
            half_extents_xy_m=spec.half_extents_xy_m,
            floor_z_m=spec.floor_z_m,
            rim_z_m=spec.rim_z_m,
            support_plane_z_m=spec.support_plane_z_m,
            entity_id=spec.entity_id,
            seed_world_xyz_m=spec.seed_world_xyz_m,
            wall_peel_m=spec.wall_peel_m,
            cursor=at_cur,
            mask_bool_hw=p.get("mask_bool_hw"),
            camera_id=spec.camera_id,
            mask_hints=raw_masks,
            polygon_xy_m=spec.polygon_xy_m,
            union_with_bounds=spec.union_with_bounds,
            expand_footprint=spec.expand_footprint,
            expected_cursor=exp_cur,
        )
        return _wrap_write(
            {
                "cursor": rt.snapshot().cursor.to_dict(),
                "receptacle_id": receptacle.receptacle_id,
                "receptacle": json_sanitize(receptacle),
            }
        )

    if action == "upsert_fixture":
        at_cur, exp_cur = resolve_read_cursors(scene, p)
        fspec = parse_fixture_spec(p)
        if isinstance(fspec, PrismaticFixtureSpec):
            ok = aff.register_prismatic_fixture(
                fspec.fixture_id,
                camera_id=fspec.camera_id,
                front_face_pixel_uv=fspec.pixel_uv,
                pull_normal_xy=fspec.pull_normal_xy,
                baseline_state=fspec.baseline_state,
                cursor=at_cur,
                expected_cursor=exp_cur,
            )
            return _wrap_write(
                {
                    "cursor": rt.snapshot().cursor.to_dict(),
                    "status": "registered" if ok else "failed",
                    "fixture_id": fspec.fixture_id,
                    "kind": "prismatic",
                    "registered": bool(ok),
                }
            )
        if isinstance(fspec, RevoluteFixtureSpec):
            ok = aff.register_revolute_fixture(
                fspec.fixture_id,
                camera_id=fspec.camera_id,
                panel_pixel_uv=fspec.pixel_uv,
                hinge_xyz_m=fspec.hinge_xyz_m,
                hinge_axis=fspec.hinge_axis,
                baseline_state=fspec.baseline_state,
                cursor=at_cur,
                expected_cursor=exp_cur,
            )
            return _wrap_write(
                {
                    "cursor": rt.snapshot().cursor.to_dict(),
                    "status": "registered" if ok else "failed",
                    "fixture_id": fspec.fixture_id,
                    "kind": "revolute",
                    "registered": bool(ok),
                }
            )
        assert isinstance(fspec, ReanchorFixtureSpec)
        res = aff.reanchor_revolute_fixture(
            fspec.fixture_id,
            hinge_xyz_m=fspec.hinge_xyz_m,
            camera_id=fspec.camera_id,
            panel_pixel_uv=fspec.panel_pixel_uv,
            panel_xyz_m=fspec.panel_xyz_m,
            closed_panel_normal_xyz=fspec.closed_panel_normal_xyz,
            hinge_axis=fspec.hinge_axis,
            baseline_state=fspec.baseline_state,
            preserve_baseline_state=fspec.preserve_baseline_state,
            cursor=at_cur,
            expected_cursor=exp_cur,
        )
        return _wrap_write(res)

    if action == "select_surface_target":
        res = rt.select_surface_target(
            entity_id=str(p["entity_id"]),
            point_index=int(p["point_index"]) if p.get("point_index") is not None else None,
            target_xyz_m=p.get("target_xyz_m"),
            reviewer_id=str(p.get("reviewer_id", "operator")),
            reason=str(p.get("reason", "operator_selection")),
            expected_cursor=parse_optional_cursor(p.get("expected_cursor"), default_scene_id=scene.scene_id),
        )
        return _wrap_write(res)

    if action == "pin_cursor":
        return _wrap_write(rt.pin_cursor(p["cursor"], label=p.get("label")))

    if action == "unpin_cursor":
        return _wrap_write(rt.unpin_cursor(p["cursor"]))

    raise InvalidRequestError(f"Unknown write action: {action!r}")
