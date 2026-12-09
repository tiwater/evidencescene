"""Wire-to-geometry coercion, envelope normalization, and MVCC robot context helpers for SceneService."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from evidencescene.contact_verification import ContactObservationInput
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.protocol.errors import InvalidRequestError, RevisionConflict
from evidencescene.protocol.frame_wire import WireFrame, WireMaskHint
from evidencescene.protocol.robot import (
    EffectorSpec,
    EffectorState,
    RobotSpec,
    RobotState,
)
from evidencescene.protocol.types import (
    PROTOCOL_VERSION,
    SceneCursor,
    json_sanitize,
)
from evidencescene.spatial_runtime import EntityObservationHint, PlaneHint
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D, OrientedBox3D, PrecisionFeature3D


@dataclass(frozen=True)
class ResolvedRobotContext:
    """Cursor-pinned MVCC robot morphology + kinematics resolved at a specific snapshot."""

    robot_id: str
    effector_id: str
    robot_spec: RobotSpec | None
    robot_state: RobotState | None
    effector_spec: EffectorSpec | None
    effector_state: EffectorState | None
    link_capsules_world: tuple[Capsule3D, ...] | None
    base_pose_xyyaw: tuple[float, float, float] | None
    base_xy_m: tuple[float, float] | None
    held_entity_id: str | None
    reachable_circles_xy_m: list[dict[str, Any]] | None
    reachable_xy_bounds_m: tuple[float, float, float, float] | None


def coerce_frame(raw: Any) -> CalibratedRGBDFrame:
    if isinstance(raw, CalibratedRGBDFrame):
        return raw
    if isinstance(raw, WireFrame):
        depth = raw.depth_m if raw.depth_m is not None else np.full(raw.rgb_u8.shape[:2], np.nan, dtype=np.float32)
        if raw.world_from_camera_4x4 is not None:
            return CalibratedRGBDFrame(
                camera_id=raw.camera_id,
                rgb_u8=raw.rgb_u8,
                depth_m=depth,
                intrinsics_3x3=raw.intrinsics_3x3,
                world_from_camera_4x4=raw.world_from_camera_4x4,
                distortion_coeffs=raw.distortion_coeffs,
                already_rectified=raw.already_rectified,
                camera_convention=raw.camera_convention,
                mount=raw.mount,
                valid_mask=raw.valid_mask,
                exclude_mask=raw.exclude_mask,
                robot_surface_masks=raw.robot_surface_masks,
                fovy_deg=raw.fovy_deg,
                aspect=raw.aspect,
                pose_source=raw.pose_source,
                observation_id=raw.observation_id,
                sensor_clock_id=raw.sensor_clock_id,
                observation_ns=raw.observation_ns,
                min_depth_m=raw.min_depth_m,
                max_depth_m=raw.max_depth_m,
                far_plane_is_free_space=raw.far_plane_is_free_space,
            )
        return CalibratedRGBDFrame.from_pose_quat(
            camera_id=raw.camera_id,
            rgb_u8=raw.rgb_u8,
            depth_m=depth,
            intrinsics_3x3=raw.intrinsics_3x3,
            camera_position_m=raw.camera_position_m,
            camera_quaternion_wxyz=raw.camera_quaternion_wxyz,
            distortion_coeffs=raw.distortion_coeffs,
            already_rectified=raw.already_rectified,
            camera_convention=raw.camera_convention,
            mount=raw.mount,
            valid_mask=raw.valid_mask,
            exclude_mask=raw.exclude_mask,
            robot_surface_masks=raw.robot_surface_masks,
            pose_source=raw.pose_source,
            observation_id=raw.observation_id or "",
            sensor_clock_id=raw.sensor_clock_id or "evidencescene-clock",
            observation_ns=raw.observation_ns,
            min_depth_m=raw.min_depth_m,
            max_depth_m=raw.max_depth_m,
            far_plane_is_free_space=raw.far_plane_is_free_space,
        )
    if isinstance(raw, Mapping):
        rgb_arr = np.asarray(raw["rgb_u8"], dtype=np.uint8) if raw.get("rgb_u8") is not None else None
        if raw.get("depth_m") is not None:
            depth_arr = np.asarray(raw["depth_m"], dtype=np.float32)
        elif rgb_arr is not None:
            depth_arr = np.zeros(rgb_arr.shape[:2], dtype=np.float32)
        else:
            raise ValueError(f"Frame {raw.get('camera_id')!r} requires depth_m or rgb_u8")
        if raw.get("world_from_camera_4x4") is not None:
            return CalibratedRGBDFrame(
                camera_id=str(raw["camera_id"]),
                rgb_u8=rgb_arr,
                depth_m=depth_arr,
                intrinsics_3x3=np.asarray(raw["intrinsics_3x3"], dtype=np.float64).reshape(3, 3),
                world_from_camera_4x4=np.asarray(raw["world_from_camera_4x4"], dtype=np.float64).reshape(4, 4),
                distortion_coeffs=tuple(float(v) for v in raw.get("distortion_coeffs", ())),
                already_rectified=bool(raw.get("already_rectified", False)),
                camera_convention=str(raw.get("camera_convention", "opencv")),
                mount=str(raw.get("mount", "fixed_world")),
                valid_mask=np.asarray(raw["valid_mask"], dtype=np.bool_) if raw.get("valid_mask") is not None else None,
                exclude_mask=np.asarray(raw["exclude_mask"], dtype=np.bool_) if raw.get("exclude_mask") is not None else None,
                fovy_deg=float(raw.get("fovy_deg", 60.0)),
                aspect=float(raw.get("aspect", 1.7778)),
                pose_source=str(raw.get("pose_source", "calibrated_known")),
                observation_id=raw.get("observation_id"),
                sensor_clock_id=raw.get("sensor_clock_id"),
                observation_ns=int(raw["observation_ns"]) if raw.get("observation_ns") is not None else None,
                min_depth_m=float(raw.get("min_depth_m", 0.05)),
                max_depth_m=float(raw.get("max_depth_m", 5.0)),
                far_plane_is_free_space=bool(raw.get("far_plane_is_free_space", False)),
            )
    return CalibratedRGBDFrame.from_any(raw)


def coerce_mask_hint(raw: Any) -> EntityMaskHint2D:
    if isinstance(raw, EntityMaskHint2D):
        return raw
    if isinstance(raw, WireMaskHint):
        return EntityMaskHint2D(
            camera_id=raw.camera_id,
            mask_bool_hw=raw.mask_bool_hw,
            bbox_xyxy=raw.bbox_xyxy,
            hint_id=raw.hint_id,
            source_id=raw.source_id,
            entity_id_hint=raw.entity_id_hint,
            concept_label=raw.concept_label,
            observed_instance_mask=raw.observed_instance_mask,
            mask_derivation=raw.mask_derivation,
            confidence=raw.confidence,
        )
    if isinstance(raw, Mapping):
        bbox = raw.get("bbox_xyxy")
        mask = raw.get("mask_bool_hw")
        return EntityMaskHint2D(
            camera_id=str(raw["camera_id"]),
            mask_bool_hw=np.asarray(mask, dtype=np.bool_) if mask is not None else None,
            bbox_xyxy=tuple(float(v) for v in bbox) if bbox is not None else None,
            hint_id=str(raw.get("hint_id", "")),
            source_id=str(raw.get("source_id", "external_2d_detector")),
            entity_id_hint=raw.get("entity_id_hint"),
            concept_label=raw.get("concept_label"),
            observed_instance_mask=raw.get("observed_instance_mask", False),
            mask_derivation=raw.get("mask_derivation"),
            confidence=float(raw.get("confidence", 1.0)),
        )
    raise InvalidRequestError(f"Unsupported mask_hint type: {type(raw).__name__}")


def coerce_plane_hint(raw: Any) -> PlaneHint | None:
    if raw is None or isinstance(raw, PlaneHint):
        return raw
    if isinstance(raw, Mapping):
        normal = raw.get("normal", (0.0, 0.0, 1.0))
        height_z = raw.get("height_z_m")
        if height_z is not None:
            return PlaneHint(
                owner_id=str(raw.get("owner_id", "tabletop")),
                normal=(float(normal[0]), float(normal[1]), float(normal[2])),
                height_z_m=float(height_z),
                rmse_m=float(raw.get("rmse_m", 0.002)),
            )
        return PlaneHint(
            owner_id=str(raw.get("owner_id", "tabletop")),
            normal=(float(normal[0]), float(normal[1]), float(normal[2])),
            offset_m=float(raw.get("offset_m", 0.0)),
            rmse_m=float(raw.get("rmse_m", 0.002)),
        )
    raise InvalidRequestError(f"Unsupported plane_hint type: {type(raw).__name__}")


def coerce_roi_bounds(raw: Any) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    if raw is None:
        return None
    return (
        (float(raw[0][0]), float(raw[0][1])),
        (float(raw[1][0]), float(raw[1][1])),
        (float(raw[2][0]), float(raw[2][1])),
    )


def coerce_entity_hint(raw: Any) -> EntityObservationHint:
    if isinstance(raw, EntityObservationHint):
        return raw
    if isinstance(raw, Mapping):
        return EntityObservationHint(
            entity_id=str(raw["entity_id"]),
            scene_from_entity_4x4=np.asarray(raw["scene_from_entity_4x4"], dtype=np.float64).reshape(4, 4),
            shape_class=str(raw.get("shape_class", "box")),
            crop_radius_xy_m=float(raw.get("crop_radius_xy_m", 0.055)),
            crop_half_z_m=float(raw.get("crop_half_z_m", 0.065)),
            source_id=str(raw.get("source_id", "rgbd-multi-camera")),
        )
    raise InvalidRequestError(f"Unsupported entity_hint type: {type(raw).__name__}")


def coerce_capsule(raw: Any) -> Capsule3D:
    if isinstance(raw, Capsule3D):
        return raw
    if isinstance(raw, Mapping):
        p0 = raw["p0_xyz_m"] if "p0_xyz_m" in raw else raw["p0_local_m"]
        p1 = raw["p1_xyz_m"] if "p1_xyz_m" in raw else raw["p1_local_m"]
        return Capsule3D(
            p0_local_m=(float(p0[0]), float(p0[1]), float(p0[2])),
            p1_local_m=(float(p1[0]), float(p1[1]), float(p1[2])),
            radius_m=float(raw["radius_m"]),
        )
    raise InvalidRequestError(f"Unsupported capsule type: {type(raw).__name__}")


def coerce_world_capsules(raw: Any) -> tuple[Capsule3D, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, (Capsule3D, Mapping)):
        return (coerce_capsule(raw),)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(coerce_capsule(item) for item in raw)
    raise InvalidRequestError(f"Unsupported world capsules type: {type(raw).__name__}")


def coerce_obb(raw: Any) -> OrientedBox3D | None:
    if raw is None or isinstance(raw, OrientedBox3D):
        return raw
    if isinstance(raw, Mapping):
        c = raw["center_xyz_m"]
        e = raw["extents_xyz_m"]
        rot = raw.get("rotation_3x3", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        pa = raw.get("principal_axis_xyz", (0.0, 0.0, 1.0))
        return OrientedBox3D(
            center_xyz_m=(float(c[0]), float(c[1]), float(c[2])),
            extents_xyz_m=(float(e[0]), float(e[1]), float(e[2])),
            rotation_3x3=tuple(tuple(float(v) for v in row) for row in rot),
            principal_axis_xyz=(float(pa[0]), float(pa[1]), float(pa[2])),
            up_alignment_cos=float(raw.get("up_alignment_cos", 1.0)),
        )
    raise InvalidRequestError(f"Unsupported oriented_box type: {type(raw).__name__}")


def coerce_precision_feature(raw: Any) -> PrecisionFeature3D | Mapping[str, Any]:
    if isinstance(raw, PrecisionFeature3D):
        return raw
    if isinstance(raw, Mapping) and all(
        k in raw for k in ("kind", "center_xyz_m", "axis_unit_xyz", "primary_size_m", "observability")
    ):
        c = raw["center_xyz_m"]
        ax = raw["axis_unit_xyz"]
        sec = raw.get("secondary_axis_xyz")
        cur_raw = raw.get("cursor")
        return PrecisionFeature3D(
            kind=str(raw["kind"]),
            center_xyz_m=(float(c[0]), float(c[1]), float(c[2])),
            axis_unit_xyz=(float(ax[0]), float(ax[1]), float(ax[2])),
            secondary_axis_xyz=(float(sec[0]), float(sec[1]), float(sec[2])) if sec is not None else None,
            primary_size_m=float(raw["primary_size_m"]),
            secondary_size_m=float(raw["secondary_size_m"]) if raw.get("secondary_size_m") is not None else None,
            fit_rmse_m=float(raw.get("fit_rmse_m", 0.0)),
            inlier_count=int(raw.get("inlier_count", 0)),
            observability=str(raw["observability"]),
            cursor=SceneCursor.from_any(cur_raw) if cur_raw is not None else None,
            metrics=dict(raw.get("metrics", {})),
        )
    if isinstance(raw, Mapping):
        return raw
    raise InvalidRequestError(f"Unsupported precision feature payload: {type(raw).__name__}")


def coerce_contact(raw: Any) -> ContactObservationInput | Mapping[str, Any]:
    if isinstance(raw, (ContactObservationInput, Mapping)):
        return raw
    raise InvalidRequestError(f"Unsupported contact payload: {type(raw).__name__}")


def serialize_bound_entity(bound: Any, cursor: SceneCursor) -> dict[str, Any]:
    if bound is None:
        return {"cursor": cursor.to_dict(), "status": "not_bound", "bound": None}
    return {
        "cursor": cursor.to_dict(),
        "status": "ok",
        "entity_id": str(bound.entity_id),
        "bound": {
            "entity_id": str(bound.entity_id),
            "camera_id": str(bound.camera_id),
            "calibration_id": str(bound.calibration_id),
            "pixel_uv": [int(bound.pixel_uv[0]), int(bound.pixel_uv[1])],
            "world_xyz_m": [float(v) for v in bound.world_xyz_m],
            "patch_radius": int(bound.patch_radius),
            "mean_lab": [float(v) for v in bound.mean_lab],
            "source_observation": json_sanitize(bound.source_observation),
        },
    }


def transform_local_xy_bounds(
    bounds_local: tuple[float, float, float, float],
    base_xyyaw: tuple[float, float, float] | None,
) -> tuple[float, float, float, float]:
    lx0, lx1, ly0, ly1 = (float(v) for v in bounds_local)
    if base_xyyaw is None:
        return (lx0, lx1, ly0, ly1)
    bx, by, yaw = (float(v) for v in base_xyyaw)
    c, s = math.cos(yaw), math.sin(yaw)
    xs: list[float] = []
    ys: list[float] = []
    for x_l in (lx0, lx1):
        for y_l in (ly0, ly1):
            xs.append(bx + c * x_l - s * y_l)
            ys.append(by + s * x_l + c * y_l)
    return (min(xs), max(xs), min(ys), max(ys))


def parse_optional_cursor(raw: Any, *, default_scene_id: str | None = None) -> SceneCursor | None:
    if raw is None:
        return None
    return SceneCursor.from_any(raw, default_scene_id=default_scene_id)


def resolve_read_cursors(scene: Any, payload: Mapping[str, Any]) -> tuple[SceneCursor | None, SceneCursor | None]:
    at_cur = parse_optional_cursor(
        payload.get("at_cursor", payload.get("cursor")),
        default_scene_id=scene.scene_id,
    )
    exp_cur = parse_optional_cursor(
        payload.get("expected_cursor"),
        default_scene_id=scene.scene_id,
    )
    if at_cur is not None and exp_cur is not None and at_cur != exp_cur:
        raise InvalidRequestError(
            "at_cursor and expected_cursor cannot refer to different revisions",
            cursor=scene.runtime.snapshot().cursor,
        )
    head = scene.runtime.snapshot().cursor
    if exp_cur is not None and exp_cur != head:
        raise RevisionConflict(
            f"Expected cursor {exp_cur.to_dict()} does not match head {head.to_dict()}",
            cursor=head,
        )
    if at_cur is not None:
        scene.runtime.snapshot_at(at_cur)
    return at_cur, exp_cur


def pin_read_snapshot(scene: Any, payload: Mapping[str, Any]) -> tuple[Any, SceneCursor, SceneCursor | None]:
    """Atomically pin ONE ``SpatialSnapshot`` for a multi-step read query (zero MVCC read tearing)."""
    rt = scene.runtime
    at_cur = parse_optional_cursor(
        payload.get("at_cursor", payload.get("cursor")),
        default_scene_id=scene.scene_id,
    )
    exp_cur = parse_optional_cursor(
        payload.get("expected_cursor"),
        default_scene_id=scene.scene_id,
    )
    head_snap = rt.snapshot()
    if at_cur is not None and exp_cur is not None and at_cur != exp_cur:
        raise InvalidRequestError(
            "at_cursor and expected_cursor cannot refer to different revisions",
            cursor=head_snap.cursor,
        )
    if exp_cur is not None and exp_cur != head_snap.cursor:
        raise RevisionConflict(
            f"Expected cursor {exp_cur.to_dict()} does not match head {head_snap.cursor.to_dict()}",
            cursor=head_snap.cursor,
        )
    if at_cur is not None and at_cur != head_snap.cursor:
        pinned_snap = rt.snapshot_at(at_cur)
        return pinned_snap, pinned_snap.cursor, exp_cur
    return head_snap, head_snap.cursor, exp_cur


def resolve_robot_context(
    scene: Any,
    at_cur: SceneCursor | None,
    *,
    robot_id: str = "default",
    effector_id: str = "default",
    snap: Any | None = None,
) -> ResolvedRobotContext:
    """Resolve cursor-pinned MVCC ``RobotSpec`` & ``RobotState`` at ``snap``/``at_cur`` (zero mutable shadow state)."""
    rt = scene.runtime
    if snap is None:
        snap = rt.snapshot_at(at_cur) if at_cur is not None else rt.snapshot()
    rid = str(robot_id or "default")
    eid = str(effector_id or "default")

    raw_spec = snap.robot_specs.get(rid)
    if raw_spec is None and rid == "default" and len(snap.robot_specs) == 1:
        raw_spec = next(iter(snap.robot_specs.values()))
    rspec = (
        raw_spec
        if isinstance(raw_spec, RobotSpec)
        else (RobotSpec.from_payload(raw_spec) if isinstance(raw_spec, Mapping) else None)
    )

    raw_state = snap.robot_states.get(rid)
    if raw_state is None and rid == "default" and len(snap.robot_states) == 1:
        raw_state = next(iter(snap.robot_states.values()))
    rstate = (
        raw_state
        if isinstance(raw_state, RobotState)
        else (RobotState.from_payload(raw_state) if isinstance(raw_state, Mapping) else None)
    )

    eff_spec = rspec.effector(eid) if rspec is not None else None
    eff_state = rstate.effector(eid) if rstate is not None else None

    # Merge link capsules across ALL robots (both top-level and per-effector)
    caps: tuple[Capsule3D, ...] | None = None
    if snap.robot_states:
        all_caps: list[Capsule3D] = []
        for st_v in snap.robot_states.values():
            if not isinstance(st_v, Mapping):
                continue
            if st_v.get("link_capsules_world"):
                coerced = coerce_world_capsules(st_v["link_capsules_world"])
                if coerced:
                    all_caps.extend(coerced)
            effs_m = st_v.get("effectors")
            if isinstance(effs_m, Mapping):
                for est_v in effs_m.values():
                    if isinstance(est_v, Mapping) and est_v.get("link_capsules_world"):
                        coerced_e = coerce_world_capsules(est_v["link_capsules_world"])
                        if coerced_e:
                            all_caps.extend(coerced_e)
        caps = tuple(dict.fromkeys(all_caps))
    elif snap.cursor == rt.snapshot().cursor and rt._last_robot_link_capsules_world:
        caps = tuple(rt._last_robot_link_capsules_world)

    base_xyyaw = (
        rstate.base_pose_xyyaw
        if (rstate is not None and rstate.base_pose_xyyaw is not None)
        else snap.station_xyyaw
    )
    base_xy = (float(base_xyyaw[0]), float(base_xyyaw[1])) if base_xyyaw is not None else None

    # Never steal another arm/robot's held entity when this effector explicitly has `held_entity_id=None`!
    held_id: str | None = None
    if eff_state is not None:
        raw_held = eff_state.held_entity_id
        held_id = raw_held if isinstance(raw_held, str) and raw_held else None
    else:
        for lc_eid, lc in snap.entity_lifecycles.items():
            if lc.state != "held_by_effector":
                continue
            lc_rid = str((lc.metrics or {}).get("robot_id") or "default")
            rid_ok = (lc_rid == rid) or (rid == "default" and not snap.robot_states)
            eff_ok = lc.effector_id in (None, eid) or (eid == "default" and not snap.robot_states)
            if rid_ok and eff_ok:
                held_id = str(lc_eid)
                break

    reach_circles: list[dict[str, Any]] | None = None
    reach_bounds: tuple[float, float, float, float] | None = None
    if eff_spec is not None:
        if eff_spec.reachable_radius_m is not None and base_xy is not None:
            c_dict: dict[str, Any] = {
                "center_xy_m": [base_xy[0], base_xy[1]],
                "max_radius_m": float(eff_spec.reachable_radius_m),
            }
            if eff_spec.min_reach_radius_m is not None:
                c_dict["min_radius_m"] = float(eff_spec.min_reach_radius_m)
            reach_circles = [c_dict]
        if eff_spec.reachable_xy_bounds_local_m is not None:
            reach_bounds = transform_local_xy_bounds(eff_spec.reachable_xy_bounds_local_m, base_xyyaw)

    return ResolvedRobotContext(
        robot_id=rid,
        effector_id=eid,
        robot_spec=rspec,
        robot_state=rstate,
        effector_spec=eff_spec,
        effector_state=eff_state,
        link_capsules_world=caps,
        base_pose_xyyaw=base_xyyaw,
        base_xy_m=base_xy,
        held_entity_id=held_id,
        reachable_circles_xy_m=reach_circles,
        reachable_xy_bounds_m=reach_bounds,
    )


def normalize_envelope(
    result: Any,
    fallback_cursor: SceneCursor,
    *,
    default_status: str = "ok",
) -> Any:
    """Emit ONE canonical ``cursor`` (no ``scene_cursor``) and ONE canonical ``status`` (no ``decision``)."""
    clean = json_sanitize(result)
    if not isinstance(clean, dict):
        return clean
    out = dict(clean)
    if out.get("cursor") is None:
        for alt_key in ("scene_cursor", "after_cursor"):
            cand = out.get(alt_key)
            if isinstance(cand, Mapping) and all(k in cand for k in ("scene_id", "epoch", "revision")):
                out["cursor"] = dict(cand)
                break
        else:
            out["cursor"] = fallback_cursor.to_dict()
    out.pop("scene_cursor", None)

    raw_dec = out.pop("decision", None)
    cur_st = out.get("status")
    if raw_dec is not None and (cur_st is None or (str(cur_st) == "ok" and str(raw_dec) != "ok")):
        out["status"] = raw_dec
    elif cur_st is None:
        if isinstance(out.get("verdict"), str):
            out["status"] = out["verdict"]
        elif isinstance(out.get("state"), str):
            out["status"] = out["state"]
        elif "observability_status" in out and "method" in out:
            out["status"] = "abstained" if out["method"] == "abstained" else "aligned"
        elif isinstance(out.get("observability"), str):
            out["status"] = out["observability"]
        elif bool(out.get("stale_dropped", False)):
            out["status"] = "stale_dropped"
        else:
            out["status"] = default_status

    if "reason" not in out:
        out["reason"] = str(out.get("detail") or "ok")
    out["protocol_version"] = PROTOCOL_VERSION
    return out
