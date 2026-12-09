"""Receptacle modeling, 2D Minkowski drop-slot synthesis, region memory fusion, relocation, and stability verification."""

from __future__ import annotations

import math
import threading
import numpy as np
from evidencescene.affordance import GRASP_FRAME_CONVENTION
from evidencescene.client import SceneClient
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric import Capsule3D
from typing import Any
import pytest
from evidencescene.volumetric.clearance_field import Capsule3D
from evidencescene.volumetric.entity_graph import EntityMaskHint2D
from typing import Sequence
from evidencescene.primitives import CalibratedRGBDFrame
from evidencescene.spatial_relations.geometry import _points_in_polygon_and_edge_dist
from evidencescene.spatial_runtime import Capsule3D, PlaneHint
from evidencescene import (
    PlaneHint,
    SceneClient,
)
from evidencescene.protocol import (
    DropSlotQueryParams,
    GripperSpec,
    IngestConfig,
    ReceptacleSpec,
    RegionClearParams,
    RegionMergeParams,
    RelocateEntity,
    RelocationCheck,
    RobotState,
    StabilityCheck,
    SweptPathQuery,
)
import os
import time
from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.service import SceneService
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    SupportingObservation,
    quat_wxyz_to_rotation_matrix,
    reconstruct_region_from_rgbd,
)
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D


# --- Consolidated from test_v41_part_a_grasp_and_receptacles.py ---
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.server import SceneHTTPServer, SceneService

from evidencescene.protocol.requests import ContactProposalParams

def _look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _render_frame(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    spheres: list[tuple[tuple[float, float, float], float, tuple[int, int, int]]] = (),
    hollow_cyls: list[tuple[tuple[float, float, float], float, float, float, tuple[int, int, int]]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 220.0,
    fy: float = 220.0,
    plane_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    # Floor plane z = plane_z
    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)

    # Axis-aligned boxes
    for (x0, x1, y0, y1, z0, z1), col in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col

    # Spheres (center, radius, color)
    for sc, rad, col in spheres:
        oc = ori - np.asarray(sc, dtype=np.float64)
        a = np.sum(dirs_w * dirs_w, axis=1)
        b = 2.0 * (dirs_w @ oc)
        c_v = float(np.dot(oc, oc) - rad * rad)
        disc = b * b - 4.0 * a * c_v
        ok = disc >= 0.0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        t_hit = np.where(ok, (-b - sq) / (2.0 * a), np.inf)
        hit = ok & (t_hit > 0.05) & (t_hit < t_best)
        t_best = np.where(hit, t_hit, t_best)
        rgb[hit] = col

    # Hollow upright open-top cylinders: (center_xy_base_z, outer_r, inner_r, height, color)
    for (hc_x, hc_y, hc_z0), r_out, r_in, h_cyl, col in hollow_cyls:
        z_top = hc_z0 + h_cyl
        # Top annular rim at z = z_top
        t_rim = np.where(dz < -1e-5, (z_top - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
        p_rim = ori[None, :] + dirs_w * np.where(np.isfinite(t_rim), t_rim, 0.0)[:, None]
        rr = np.hypot(p_rim[:, 0] - hc_x, p_rim[:, 1] - hc_y)
        hit_rim = np.isfinite(t_rim) & (t_rim > 0.05) & (t_rim < t_best) & (rr >= r_in) & (rr <= r_out)
        t_best = np.where(hit_rim, t_rim, t_best)
        rgb[hit_rim] = col
        # Outer cylindrical wall
        dx_d, dy_d = dirs_w[:, 0], dirs_w[:, 1]
        ox_c, oy_c = ori[0] - hc_x, ori[1] - hc_y
        aa = dx_d * dx_d + dy_d * dy_d
        bb = 2.0 * (dx_d * ox_c + dy_d * oy_c)
        cc = ox_c * ox_c + oy_c * oy_c - r_out * r_out
        disc = bb * bb - 4.0 * aa * cc
        ok_w = (aa > 1e-10) & (disc >= 0.0)
        sq_w = np.sqrt(np.where(ok_w, disc, 0.0))
        t_w = np.where(ok_w, (-bb - sq_w) / np.where(ok_w, 2.0 * aa, 1.0), np.inf)
        zw = ori[2] + t_w * dz
        hit_w = ok_w & (t_w > 0.05) & (t_w < t_best) & (zw >= hc_z0) & (zw <= z_top)
        t_best = np.where(hit_w, t_w, t_best)
        rgb[hit_w] = col

    depth = np.where(np.isfinite(t_best) & (t_best > 0.05) & (t_best < 4.0), t_best, np.nan).reshape(height, width).astype(np.float32)
    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        camera_convention="opencv",
        observation_ns=observation_ns,
        sensor_clock_id="sim",
    )


def _bin_wall_boxes(
    x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.016, rim_z: float = 0.085, color=(90, 120, 165)
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    return [
        ((x0, x0 + wall_t, y0, y1, 0.0, rim_z), color),
        ((x1 - wall_t, x1, y0, y1, 0.0, rim_z), color),
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), color),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), color),
    ]


def test_p0_2_receptacle_wall_peel_drop_slots_occlusion_and_reset() -> None:
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("receptacle_slots")

    bin_walls = _bin_wall_boxes(-0.14, 0.14, -0.11, 0.11, wall_t=0.016, rim_z=0.085)
    existing_item = ((-0.105, -0.025, -0.045, 0.045, 0.0, 0.055), (210, 80, 60))

    f0 = _render_frame("top", cam_pos=(0.0, -0.03, 0.68), target=(0.0, 0.0, 0.03), boxes=bin_walls)
    scene.writer.ingest_frames(
        [f0],
        config=IngestConfig(stride=1, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )

    # Tweak #2: upsert_receptacle using center_world_xyz_m + half_extents_xy_m aliases
    reg_res = scene.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="bin_a",
            mode="container",
            center_world_xyz_m=(0.0, 0.0, 0.0),
            half_extents_xy_m=(0.14, 0.11),
            floor_z_m=0.0,
            rim_z_m=0.085,
        )
    )
    rec_model = reg_res.receptacle
    assert rec_model["mode"] == "container"
    assert rec_model["wall_thickness_m"] >= 0.010
    assert rec_model["interior_bounds_xy_m"][0] > rec_model["outer_bounds_xy_m"][0]
    assert rec_model["interior_bounds_xy_m"][1] < rec_model["outer_bounds_xy_m"][1]

    # Also verify declarative payload round-trip via ReceptacleSpec.from_payload syncs identically
    reg2 = scene.writer.upsert_receptacle(
        ReceptacleSpec.from_payload(
            {
                "receptacle_id": "bin_alias",
                "mode": "container",
                "center_world_xyz_m": (0.0, 0.0, 0.0),
                "half_extents_xy_m": (0.14, 0.11),
                "floor_z_m": 0.0,
                "rim_z_m": 0.085,
            }
        )
    )
    assert reg2.receptacle["mode"] == "container"
    assert reg2.receptacle["wall_thickness_m"] >= 0.010

    # Place an existing obstacle in the -X half of the bin -> drop slots must steer into +X clear half!
    f1 = _render_frame("top", cam_pos=(0.0, -0.03, 0.68), target=(0.0, 0.0, 0.03), boxes=bin_walls + [existing_item], observation_ns=2_000_000)
    scene.writer.ingest_frames(
        [f1],
        config=IngestConfig(stride=1, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )

    slots_res = scene.queries.propose_drop_slots(
        "bin_a", item=(0.04, 0.04), spec=DropSlotQueryParams(max_slots=3)
    )
    assert slots_res.status == "ok"
    assert slots_res.best_slot is not None
    assert slots_res.best_slot == slots_res.slots[0]
    assert slots_res.best_slot["drop_xyz_m"][0] > 0.015  # strictly avoids -X obstacle!
    assert slots_res.best_slot["release_z_m"] > 0.095  # clears 85 mm bin rim!

    # Occlude the bin completely with an overhead blocker -> fail closed with occluded_unknown + hint
    occluder = ((-0.22, 0.22, -0.18, 0.18, 0.24, 0.27), (60, 60, 65))
    f_occ = _render_frame("top", cam_pos=(0.0, -0.03, 0.68), target=(0.0, 0.0, 0.03), boxes=bin_walls + [occluder], observation_ns=3_000_000)
    scene.writer.ingest_frames(
        [f_occ],
        config=IngestConfig(stride=1, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    occ_slots = scene.queries.propose_drop_slots("bin_a")
    assert occ_slots.status == "occluded_unknown"
    assert occ_slots.best_slot is None
    assert occ_slots.reobservation_hint is not None

    # Unknown region returns unknown_region
    unk_slots = scene.queries.propose_drop_slots("nonexistent_bin")
    assert unk_slots.status == "unknown_region"
    assert unk_slots.best_slot is None

    # Reset atomically clears ReceptacleModel3D
    scene.reset()
    post_reset = scene.queries.propose_drop_slots("bin_a")
    assert post_reset.status == "unknown_region"


def test_p0_2_whole_cavity_verify_relocation_corner_roll_pinned_cursor_and_occlusion() -> None:
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("reloc_cavity")

    bin_walls = _bin_wall_boxes(-0.14, 0.14, -0.11, 0.11, wall_t=0.016, rim_z=0.085)
    f_empty = _render_frame("top", cam_pos=(0.0, -0.02, 0.66), target=(0.0, 0.0, 0.03), boxes=bin_walls, observation_ns=1_000_000)
    r0 = scene.writer.ingest_frames(
        [f_empty],
        config=IngestConfig(stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    before_cur = r0.cursor
    scene.pin_cursor(before_cur, label="pre_drop")
    scene.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="bin_a",
            mode="container",
            bounds_xy_m=(-0.14, 0.14, -0.11, 0.11),
            floor_z_m=0.0,
            rim_z_m=0.085,
        )
    )

    # Case 1: Empty bin with ONLY a hovering robot arm inside capsule -> must NOT false-positive!
    robot_arm_box = ((-0.03, 0.03, -0.03, 0.03, 0.06, 0.14), (80, 90, 100))
    robot_caps = [Capsule3D((0.0, 0.0, 0.05), (0.0, 0.0, 0.15), 0.055)]
    retracted_caps = [Capsule3D((1.5, 1.5, 0.5), (1.5, 1.5, 0.8), 0.04)]
    f_rob_only = _render_frame(
        "top", cam_pos=(0.0, -0.02, 0.66), target=(0.0, 0.0, 0.03), boxes=bin_walls + [robot_arm_box], observation_ns=2_000_000
    )
    scene.writer.ingest_frames(
        [f_rob_only],
        config=IngestConfig(stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
        robot_state=RobotState(link_capsules_world=tuple(robot_caps)),
    )
    v_rob = scene.queries.verify(
        RelocationCheck(entity_id="red_cube", region_id="bin_a", before_cursor=before_cur)
    )
    assert v_rob.status == "not_present"
    assert v_rob.passed is False
    assert v_rob.details["added_volume_cm3"] < 3.0

    # Case 2: Small 4 cm cube rolls all the way into far +X/+Y corner (>10 cm from bin center!)
    corner_cube = ((0.075, 0.115, 0.045, 0.085, 0.0, 0.042), (220, 40, 40))
    f_rolled = _render_frame(
        "top", cam_pos=(0.0, -0.02, 0.66), target=(0.0, 0.0, 0.03), boxes=bin_walls + [corner_cube], observation_ns=3_000_000
    )
    scene.writer.ingest_frames(
        [f_rolled],
        config=IngestConfig(stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
        robot_state=RobotState(link_capsules_world=tuple(retracted_caps)),
    )
    v_ok = scene.queries.verify(
        RelocationCheck(
            entity_id="red_cube",
            region_id="bin_a",
            before_cursor=before_cur,
            min_added_volume_cm3=3.0,
            allow_cross_id_association=True,
        )
    )
    assert v_ok.status == "verified"
    assert v_ok.passed is True
    assert v_ok.details["added_volume_cm3"] >= 20.0
    assert v_ok.details["visible_cavity_fraction"] > 0.6
    assert v_ok.details["cross_id_associated"] is True
    assert v_ok.details["matched_centroid_xyz_m"] is not None
    assert v_ok.details["matched_centroid_xyz_m"][0] > 0.065
    assert v_ok.details["matched_centroid_xyz_m"][1] > 0.035

    # update_entity(RelocateEntity(whole_cavity_verify=True)) commits relocated_verified
    lc_res = scene.writer.update_entity(
        "red_cube",
        RelocateEntity(region_id="bin_a", whole_cavity_verify=True),
        before_cursor=before_cur,
    )
    assert lc_res.data["lifecycle"]["state"] == "relocated_verified"

    # Case 3: External occluder covers empty bin without positive volume -> fail-closed occluded_unknown + hint
    occluder = ((-0.22, 0.22, -0.18, 0.18, 0.25, 0.28), (50, 50, 55))
    f_occ = _render_frame(
        "top", cam_pos=(0.0, -0.02, 0.66), target=(0.0, 0.0, 0.03), boxes=bin_walls + [occluder], observation_ns=4_000_000
    )
    scene.writer.ingest_frames(
        [f_occ],
        config=IngestConfig(stride=1),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    v_occ = scene.queries.verify(
        RelocationCheck(entity_id="red_cube", region_id="bin_a", before_cursor=before_cur)
    )
    assert v_occ.status == "occluded_unknown"
    assert v_occ.passed is False
    assert v_occ.details["visible_cavity_fraction"] < 0.35
    assert v_occ.reobservation_hint is not None



# --- Consolidated from test_v42_part_a_region_fusion_and_fast_track.py ---

def _v42_part_a_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _v42_part_a_render_frame(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 220.0,
    fy: float = 220.0,
    plane_z: float = 0.0,
    mount: str = "head",
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v42_part_a_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)

    for (x0, x1, y0, y1, z0, z1), col in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col

    depth = np.where(
        np.isfinite(t_best) & (t_best >= min_depth_m) & (t_best <= max_depth_m),
        t_best,
        np.nan,
    ).reshape(height, width).astype(np.float32)

    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        camera_convention="opencv",
        mount=mount,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        observation_ns=observation_ns,
        sensor_clock_id="sim",
    )


def _v42_part_a_bin_wall_boxes(
    x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.016, rim_z: float = 0.145, color=(85, 115, 165)
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    return [
        ((x0, x0 + wall_t, y0, y1, 0.0, rim_z), color),
        ((x1 - wall_t, x1, y0, y1, 0.0, rim_z), color),
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), color),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), color),
    ]


def test_v42_p0_1_deep_bin_wrist_merge_persists_after_retract_and_carves_when_observed_empty() -> None:
    """P0-1: Wrist merge_region_observation persists past retracted fixed views, feeds all 3 queries, and carves when observed empty."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("deep_bin_fusion")

    # Tall-walled deep bin: low oblique fixed camera CANNOT see past the 14.5 cm front wall!
    bx0, bx1, by0, by1 = 0.08, 0.28, -0.10, 0.10
    bin_walls = _v42_part_a_bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.016, rim_z=0.145)
    # Green cube resting deep on the bin floor (x=0.12..0.175, y=-0.025..0.03, z=0..0.05)
    green_cube = ((0.12, 0.175, -0.025, 0.030, 0.0, 0.050), (40, 215, 65))
    # Robot gripper hovering inside wrist FOV near (0.23, 0.05, 0.13) -> stripped by robot_link_capsules_world!
    gripper_box = ((0.215, 0.245, 0.035, 0.065, 0.115, 0.145), (70, 72, 78))
    robot_caps = [Capsule3D((0.23, 0.05, 0.115), (0.23, 0.05, 0.145), radius_m=0.028)]

    fixed_cam_pos = (0.18, -0.64, 0.24)
    fixed_cam_tgt = (0.18, 0.0, 0.06)
    wrist_peek_pos = (0.18, -0.02, 0.42)
    wrist_peek_tgt = (0.18, 0.0, 0.02)

    # 1. Initial fixed oblique observation (cavity completely occluded by tall front wall!)
    f_fix_0 = _v42_part_a_render_frame(
        "fixed_oblique",
        cam_pos=fixed_cam_pos,
        target=fixed_cam_tgt,
        boxes=bin_walls,
        mount="head",
        observation_ns=10_000_000,
    )
    scene.writer.ingest_frames(
        [f_fix_0],
        config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    scene.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="deep_bin",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.145,
            wall_peel_m=0.020,
        )
    )

    # Before any wrist peek: fixed oblique camera is occluded -> MUST fail closed!
    slots_pre = scene.queries.propose_drop_slots("deep_bin", item=(0.04, 0.04))
    assert slots_pre.status == "occluded_unknown", slots_pre

    # 2. Wrist camera peeks empty deep_bin -> update_region_memory captures baseline interior!
    f_wr_empty = _v42_part_a_render_frame(
        "wrist",
        cam_pos=wrist_peek_pos,
        target=wrist_peek_tgt,
        boxes=bin_walls,
        mount="wrist",
        observation_ns=30_000_000,
    )
    m_before = scene.writer.update_region_memory(
        RegionMergeParams(region_id="deep_bin", observation_ns=30_000_000),
        [f_wr_empty],
    )
    assert m_before.data["ok"] is True
    assert m_before.data["visible_cavity_fraction"] >= 0.80, m_before
    c_before = m_before.cursor

    # 3. Cube dropped inside deep_bin + wrist peeks (with robot gripper box stripped by capsules!)
    f_wr_cube = _v42_part_a_render_frame(
        "wrist",
        cam_pos=wrist_peek_pos,
        target=wrist_peek_tgt,
        boxes=[*bin_walls, green_cube, gripper_box],
        mount="wrist",
        observation_ns=60_000_000,
    )
    m_cube = scene.writer.update_region_memory(
        RegionMergeParams(region_id="deep_bin", observation_ns=60_000_000),
        [f_wr_cube],
        robot_state=RobotState(link_capsules_world=tuple(robot_caps)),
    )
    assert m_cube.data["ok"] is True
    assert m_cube.data["merged_voxel_count"] >= 20, m_cube
    assert len(m_cube.data["interior_entity_ids"]) == 1, f"Expected 1 interior cube (gripper stripped), got {m_cube}"
    interior_eid = m_cube.data["interior_entity_ids"][0]

    # 4. Wrist RETRACTS! Fixed oblique camera runs 2 new ingest_frames ticks (CANNOT see inside tall rim!)
    f_fix_retract = _v42_part_a_render_frame(
        "fixed_oblique",
        cam_pos=fixed_cam_pos,
        target=fixed_cam_tgt,
        boxes=[*bin_walls, green_cube],
        mount="head",
        observation_ns=90_000_000,
    )
    # Sanity check: retracted fixed oblique camera truly sees 0 green cube pixels!
    green_px_fix = int(np.sum((f_fix_retract.rgb_u8[:, :, 1] > 180) & (f_fix_retract.rgb_u8[:, :, 0] < 90)))
    assert green_px_fix == 0, f"Expected fixed oblique camera to be blocked by tall bin rim, saw {green_px_fix} px"

    r_retract = scene.writer.ingest_frames(
        [f_fix_retract],
        config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )

    # 4a. `propose_drop_slots` STILL succeeds using persisted region memory and avoids the green cube!
    slots_post = scene.queries.propose_drop_slots("deep_bin", item=(0.04, 0.04))
    assert slots_post.status == "ok" and len(slots_post.slots) >= 1, slots_post
    assert slots_post.metrics["used_merged_region_memory"] is True
    assert slots_post.best_slot is not None
    best_xy = slots_post.best_slot["drop_xyz_m"][:2]
    assert np.hypot(best_xy[0] - 0.1475, best_xy[1] - 0.0025) >= 0.030, slots_post.best_slot

    # Internal-knob ablation (`use_merged_region_memory=False`) cleanly reverts to strict live-only `occluded_unknown`
    slots_live_only = svc._scenes[scene.scene_id].evaluator.propose_drop_slots(
        "deep_bin", item_footprint_xy_m=(0.04, 0.04), use_merged_region_memory=False
    )
    assert slots_live_only.decision == "occluded_unknown", slots_live_only

    # 4b. `verify(RelocationCheck(...))` STILL verifies the dropped cube inside deep_bin after wrist retracted!
    reloc = scene.queries.verify(
        RelocationCheck(entity_id="green_cube", region_id="deep_bin", before_cursor=c_before),
        at_cursor=r_retract.cursor,
    )
    assert reloc.status == "verified" and reloc.passed is True, reloc
    assert float(reloc.details["added_volume_cm3"]) >= 25.0, reloc

    # 4c. `propose_contacts` STILL synthesizes valid 6-DoF grasp on the rim-occluded interior cube!
    aff = scene.queries.propose_contacts(interior_eid, ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.085)))
    assert aff.best_candidate is not None, aff
    assert aff.metrics["used_merged_region_memory"] is True
    assert aff.metrics["merged_region_id"] == "deep_bin"
    assert aff.best_candidate["grasp_pose_4x4"] is not None

    # 4d. `check_clearance` STILL blocks a trajectory intersecting the persisted interior cube!
    clr_blocked = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=((0.148, -0.04, 0.03), (0.148, 0.04, 0.03)),
            tool_capsule=Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), 0.015),
        )
    )
    assert clr_blocked.status == "blocked", clr_blocked

    # 5. Epistemic honesty: a NEW unobstructed overhead view sees deep_bin EMPTY -> carves stale memory!
    f_overhead_empty = _v42_part_a_render_frame(
        "fixed_overhead",
        cam_pos=(0.18, 0.0, 0.50),
        target=(0.18, 0.0, 0.0),
        boxes=bin_walls,
        mount="head",
        observation_ns=130_000_000,
    )
    r_empty = scene.writer.ingest_frames(
        [f_overhead_empty],
        config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    reloc_empty = scene.queries.verify(
        RelocationCheck(entity_id="green_cube", region_id="deep_bin", before_cursor=c_before),
        at_cursor=r_empty.cursor,
    )
    assert reloc_empty.status == "not_present" and reloc_empty.passed is False, reloc_empty
    assert float(reloc_empty.details["added_volume_cm3"]) < 3.0, reloc_empty

    # Stale ClearanceField interior cube voxels were positively carved free!
    clr_carved = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=((0.148, -0.02, 0.035), (0.148, 0.02, 0.035)),
            tool_capsule=Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.015), 0.012),
            exclude_support_plane_m=0.015,
        )
    )
    assert clr_carved.status == "clear", clr_carved

    # 6. Explicit `RegionClearParams` and `reset()` cleanup!
    clr_reg = scene.writer.update_region_memory(RegionClearParams(region_id="deep_bin"))
    assert clr_reg.data["ok"] is True and clr_reg.data["cleared"] is True
    clr_reg_again = scene.writer.update_region_memory(RegionClearParams(region_id="deep_bin"))
    assert clr_reg_again.data["cleared"] is False

    # Re-merge then reset -> region memory must be cleared cleanly across epochs
    scene.writer.update_region_memory(
        RegionMergeParams(region_id="deep_bin"),
        [f_wr_cube],
        robot_state=RobotState(link_capsules_world=tuple(robot_caps)),
    )
    scene.reset(reason="epoch_clear_check")
    m_unknown = scene.writer.update_region_memory(RegionMergeParams(region_id="deep_bin"), [f_wr_empty])
    assert m_unknown.data["ok"] is False and m_unknown.status == "unknown_region"



# --- Consolidated from test_v42_part_b_unmerge_grasp_z_and_stacking.py ---

def _v42_part_b_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _render_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    spheres: list[tuple[tuple[float, float, float], float, tuple[int, int, int]]] = (),
    rings: list[tuple[tuple[float, float], float, float, float, float, tuple[int, int, int]]] = (),
    wedges: list[tuple[tuple[float, float, float, float], float, float, tuple[int, int, int]]] = (),
    width: int = 220,
    height: int = 180,
    fx: float = 260.0,
    fy: float = 260.0,
    plane_z: float = 0.0,
    mount: str = "head",
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    """Analytical calibrated raytracer supporting boxes, spheres, hollow rings, and steep triangular wedges."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v42_part_b_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)

    # Axis-aligned boxes
    for (x0, x1, y0, y1, z0, z1), col in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col

    # Solid spheres: ((cx, cy, cz), radius, rgb)
    for center, radius, col in spheres:
        oc = ori[None, :] - np.asarray(center, dtype=np.float64)[None, :]
        a = np.sum(dirs_w * dirs_w, axis=1)
        b = 2.0 * np.sum(oc * dirs_w, axis=1)
        c_val = np.sum(oc * oc, axis=1) - float(radius) ** 2
        disc = b * b - 4.0 * a * c_val
        valid_s = disc >= 0.0
        sqrt_d = np.sqrt(np.maximum(disc, 0.0))
        t_hit = (-b - sqrt_d) / (2.0 * a)
        hit = valid_s & (t_hit >= min_depth_m) & (t_hit < t_best)
        t_best = np.where(hit, t_hit, t_best)
        rgb[hit] = col

    # Hollow cylindrical bowls/cups: ((cx, cy), r_in, r_out, z_floor, z_rim, rgb)
    for (rcx, rcy), r_in, r_out, z_fl, z_rm, col in rings:
        # Approximate hollow bowl with top ring + outer/inner cylindrical walls + inner floor disk
        for z_top, r0, r1 in ((z_rm, r_in, r_out), (z_fl + 0.008, 0.0, r_out)):
            t_pl = np.where(dz < -1e-5, (z_top - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
            p_pl = ori[None, :] + t_pl[:, None] * dirs_w
            rr = np.hypot(p_pl[:, 0] - rcx, p_pl[:, 1] - rcy)
            hit = (t_pl >= min_depth_m) & (t_pl < t_best) & (rr >= r0) & (rr <= r1)
            t_best = np.where(hit, t_pl, t_best)
            rgb[hit] = col
        # Vertical cylinder shells (outer and inner wall)
        ox, oy = ori[0] - rcx, ori[1] - rcy
        a_xy = dirs_w[:, 0] ** 2 + dirs_w[:, 1] ** 2
        b_xy = 2.0 * (ox * dirs_w[:, 0] + oy * dirs_w[:, 1])
        for rad in (r_out, r_in):
            c_xy = ox * ox + oy * oy - rad * rad
            disc = b_xy * b_xy - 4.0 * a_xy * c_xy
            ok_c = (a_xy > 1e-9) & (disc >= 0.0)
            sq = np.sqrt(np.maximum(disc, 0.0))
            for sgn in (-1.0, 1.0):
                t_c = (-b_xy + sgn * sq) / np.where(a_xy > 1e-9, 2.0 * a_xy, 1.0)
                z_c = ori[2] + t_c * dirs_w[:, 2]
                hit = ok_c & (t_c >= min_depth_m) & (t_c < t_best) & (z_c >= z_fl) & (z_c <= z_rm)
                t_best = np.where(hit, t_c, t_best)
                rgb[hit] = col

    # Steep triangular-ridge wedges (for unstable slope testing): ((x0, x1, y0, y1), z_base, z_peak, rgb)
    for (wx0, wx1, wy0, wy1), z_base, z_peak, col in wedges:
        # Two sloped roof planes meeting at a razor-sharp central X ridge x_mid = 0.5*(wx0+wx1)
        x_mid = 0.5 * (wx0 + wx1)
        half_w = max(1e-4, 0.5 * (wx1 - wx0))
        slope = (z_peak - z_base) / half_w
        # Left slope: z = z_base + slope * (x - wx0) -> dz_ray*t - slope*dx_ray*t = z_base - ori_z + slope*(ori_x - wx0)
        denom_l = dirs_w[:, 2] - slope * dirs_w[:, 0]
        t_l = np.where(np.abs(denom_l) > 1e-6, (z_base - ori[2] + slope * (ori[0] - wx0)) / np.where(np.abs(denom_l) > 1e-6, denom_l, 1.0), np.inf)
        p_l = ori[None, :] + t_l[:, None] * dirs_w
        hit_l = (t_l >= min_depth_m) & (t_l < t_best) & (p_l[:, 0] >= wx0) & (p_l[:, 0] <= x_mid) & (p_l[:, 1] >= wy0) & (p_l[:, 1] <= wy1)
        t_best = np.where(hit_l, t_l, t_best)
        rgb[hit_l] = col
        # Right slope: z = z_peak - slope * (x - x_mid) -> dz_ray*t + slope*dx_ray*t = z_peak - ori_z - slope*(ori_x - x_mid)
        denom_r = dirs_w[:, 2] + slope * dirs_w[:, 0]
        t_r = np.where(np.abs(denom_r) > 1e-6, (z_peak - ori[2] - slope * (ori[0] - x_mid)) / np.where(np.abs(denom_r) > 1e-6, denom_r, 1.0), np.inf)
        p_r = ori[None, :] + t_r[:, None] * dirs_w
        hit_r = (t_r >= min_depth_m) & (t_r < t_best) & (p_r[:, 0] >= x_mid) & (p_r[:, 0] <= wx1) & (p_r[:, 1] >= wy0) & (p_r[:, 1] <= wy1)
        t_best = np.where(hit_r, t_r, t_best)
        rgb[hit_r] = col

    depth = np.where(
        np.isfinite(t_best) & (t_best >= min_depth_m) & (t_best <= max_depth_m),
        t_best,
        np.nan,
    ).reshape(height, width).astype(np.float32)

    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        camera_convention="opencv",
        mount=mount,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        observation_ns=observation_ns,
        sensor_clock_id="sim",
    )


def _v42_part_b_bin_wall_boxes(
    x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.016, rim_z: float = 0.140, color=(85, 115, 165)
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    return [
        ((x0, x0 + wall_t, y0, y1, 0.0, rim_z), color),
        ((x1 - wall_t, x1, y0, y1, 0.0, rim_z), color),
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), color),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), color),
    ]


def test_v42_p1_3_dense_pile_tight_packing_and_stable_stacking() -> None:
    """P1-3: Dense-pile propose_drop_slots tight packing, flat-top stable stacking, height cap, slope rejection, and occlusion honesty."""
    svc = SceneService()
    client = SceneClient.in_process(svc)

    bx0, bx1, by0, by1 = 0.00, 0.22, -0.11, 0.11
    bin_walls = _v42_part_b_bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.016, rim_z=0.135)
    # Interior bounds after wall_peel_m=0.020: x in [0.02, 0.20], y in [-0.09, 0.09] (18 x 18 cm)

    # --- (a) Tight floor packing finds a narrow 3.4 cm corner gap where balanced mode returns "full" ---
    scene_tight = client.open_scene("drop_tight")
    # Fill bin interior except a ~3.4 cm x 4.0 cm open corner at x in [0.165, 0.200], y in [0.048, 0.090]
    occ_blocks = [
        ((0.020, 0.165, -0.090, 0.090, 0.0, 0.055), (120, 175, 95)),
        ((0.165, 0.200, -0.090, 0.048, 0.0, 0.055), (175, 115, 95)),
    ]
    f_tight = _render_scene(
        "overhead",
        cam_pos=(0.11, 0.0, 0.50),
        target=(0.11, 0.0, 0.02),
        boxes=[*bin_walls, *occ_blocks],
        width=240,
        height=200,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_tight.writer.ingest_frames(
        [f_tight],
        config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    scene_tight.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="tight_bin",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.135,
            wall_peel_m=0.020,
        )
    )

    bal = scene_tight.queries.propose_drop_slots(
        "tight_bin",
        item=(0.042, 0.042),
        spec=DropSlotQueryParams(packing_mode="balanced"),
    )
    assert bal.status == "full", bal

    tight = scene_tight.queries.propose_drop_slots(
        "tight_bin",
        item=(0.042, 0.042),
        spec=DropSlotQueryParams(packing_mode="tight"),
    )
    assert tight.status == "ok" and tight.best_slot is not None, tight
    bs_t = tight.best_slot
    assert bs_t["is_stacked"] is False
    assert bs_t["placement_mode"] == "floor"
    assert bs_t["support_surface_z_m"] is not None and bs_t["support_surface_z_m"] <= 0.015
    assert bs_t["drop_xyz_m"][0] >= 0.165 and bs_t["drop_xyz_m"][1] >= 0.048, bs_t

    # --- (b) & (c) 100% floor-covered flat-top bin -> stable stacking works & respects max_stack_height_m ---
    scene_stack = client.open_scene("drop_stack")
    full_floor_flat = ((0.018, 0.202, -0.092, 0.092, 0.0, 0.055), (110, 150, 200))
    f_stack = _render_scene(
        "overhead",
        cam_pos=(0.11, 0.0, 0.50),
        target=(0.11, 0.0, 0.02),
        boxes=[*bin_walls, full_floor_flat],
        width=240,
        height=200,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_stack.writer.ingest_frames(
        [f_stack],
        config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    scene_stack.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="stack_bin",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.135,
            wall_peel_m=0.020,
        )
    )

    no_stack = scene_stack.queries.propose_drop_slots(
        "stack_bin",
        item=(0.044, 0.044),
        spec=DropSlotQueryParams(packing_mode="tight", allow_stable_stacking=False),
    )
    assert no_stack.status == "full", no_stack

    stacked = scene_stack.queries.propose_drop_slots(
        "stack_bin",
        item=(0.044, 0.044),
        spec=DropSlotQueryParams(
            packing_mode="tight",
            allow_stable_stacking=True,
            max_slots=4,
        ),
    )
    assert stacked.status == "ok" and len(stacked.slots) >= 2, stacked
    assert stacked.best_slot is not None
    bs_s = stacked.best_slot
    assert bs_s["is_stacked"] is True
    assert bs_s["placement_mode"] == "stable_stack"
    assert abs(float(bs_s["support_surface_z_m"]) - 0.055) <= 0.008, bs_s
    assert abs(float(bs_s["drop_xyz_m"][2]) - (float(bs_s["support_surface_z_m"]) + 0.015)) <= 0.002, bs_s
    assert float(bs_s["release_z_m"]) >= float(bs_s["support_surface_z_m"]) + 0.045, bs_s
    assert stacked.metrics["stacked_slot_count"] == len(stacked.slots)

    # Height cap enforcement: max_stack_height_m=0.045 rejects 0.055 m surface -> "full"
    capped = scene_stack.queries.propose_drop_slots(
        "stack_bin",
        item=(0.044, 0.044),
        spec=DropSlotQueryParams(
            packing_mode="tight",
            allow_stable_stacking=True,
            max_stack_height_m=0.045,
        ),
    )
    assert capped.status == "full", capped

    # --- (d) Steep unstable slopes (45+ deg ridged wedges) MUST be rejected even with allow_stable_stacking=True ---
    scene_slope = client.open_scene("drop_slope_reject")
    # Three steep sawtooth ridges spanning the entire bin interior (rise 4.5 cm over 3 cm half-width -> 56 deg!)
    steep_wedges = [
        ((0.018, 0.080, -0.092, 0.092), 0.030, 0.080, (190, 90, 90)),
        ((0.080, 0.140, -0.092, 0.092), 0.030, 0.080, (190, 90, 90)),
        ((0.140, 0.202, -0.092, 0.092), 0.030, 0.080, (190, 90, 90)),
    ]
    f_slope = _render_scene(
        "overhead",
        cam_pos=(0.11, 0.0, 0.50),
        target=(0.11, 0.0, 0.02),
        boxes=bin_walls,
        wedges=steep_wedges,
        width=240,
        height=200,
        fx=300.0,
        fy=300.0,
        observation_ns=10_000_000,
    )
    scene_slope.writer.ingest_frames(
        [f_slope],
        config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    scene_slope.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="slope_bin",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.135,
            wall_peel_m=0.020,
        )
    )
    slope_res = scene_slope.queries.propose_drop_slots(
        "slope_bin",
        item=(0.044, 0.044),
        spec=DropSlotQueryParams(packing_mode="tight", allow_stable_stacking=True),
    )
    assert slope_res.status == "full", f"Steep unstable slopes must be rejected, got {slope_res}"

    # --- (e) Occluded tall bin MUST still fail closed with occluded_unknown even with stacking+tight ---
    scene_occ = client.open_scene("drop_occluded")
    f_occ = _render_scene(
        "fixed_low",
        cam_pos=(0.11, -0.68, 0.22),
        target=(0.11, 0.0, 0.06),
        boxes=[*bin_walls, full_floor_flat],
        width=220,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=10_000_000,
    )
    scene_occ.writer.ingest_frames(
        [f_occ],
        config=IngestConfig(enable_entity_graph=True),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    scene_occ.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="occ_bin",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.135,
            wall_peel_m=0.020,
        )
    )
    occ_res = scene_occ.queries.propose_drop_slots(
        "occ_bin",
        item=(0.044, 0.044),
        spec=DropSlotQueryParams(packing_mode="tight", allow_stable_stacking=True),
    )
    assert occ_res.status == "occluded_unknown", occ_res


def test_v421_verify_relocation_sparse_stereo_zero_valid_depth_fails_closed() -> None:
    """v4.2.1 polish (wt_s6zdpely80hz): verify_relocation must fail closed to occluded_unknown + reobservation_hint
    when a far-edge cavity has 0 valid stereo depth points (valid_mask=False or far-background dropout), even if
    pre-drop baseline region memory existed."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("sparse_stereo_dustbin")

    # Far-edge dustbin at x in [-0.63, -0.47], y in [-0.08, 0.08]
    bx0, bx1, by0, by1 = -0.63, -0.47, -0.08, 0.08
    bin_walls = _v42_part_b_bin_wall_boxes(bx0, bx1, by0, by1, wall_t=0.014, rim_z=0.140)
    bottle_in = ((-0.57, -0.53, -0.02, 0.02, 0.0, 0.11), (40, 180, 220))

    # 1. Baseline observation + pre-drop wrist peek merged into region memory
    f_before = _render_scene(
        "head",
        cam_pos=(-0.55, -0.02, 0.56),
        target=(-0.55, 0.0, 0.02),
        boxes=bin_walls,
        observation_ns=10_000_000,
    )
    scene.writer.ingest_frames([f_before], plane_hint=PlaneHint.horizontal(0.0))
    scene.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="dustbin",
            mode="container",
            bounds_xy_m=(bx0, bx1, by0, by1),
            floor_z_m=0.0,
            rim_z_m=0.140,
            wall_peel_m=0.016,
        )
    )
    m_pre = scene.writer.update_region_memory(RegionMergeParams(region_id="dustbin", observation_ns=15_000_000), [f_before])
    c_before = m_pre.cursor

    # 2. Case A: Post-drop sparse-stereo frame where valid_mask=False across the ENTIRE cavity interior!
    f_after_raw = _render_scene(
        "head",
        cam_pos=(-0.55, -0.02, 0.56),
        target=(-0.55, 0.0, 0.02),
        boxes=[*bin_walls, bottle_in],
        observation_ns=30_000_000,
    )
    invalid_mask = np.zeros(f_after_raw.depth_m.shape, dtype=np.bool_)
    f_after_invalid = CalibratedRGBDFrame(
        camera_id=f_after_raw.camera_id,
        rgb_u8=f_after_raw.rgb_u8,
        depth_m=f_after_raw.depth_m,
        intrinsics_3x3=f_after_raw.intrinsics_3x3,
        world_from_camera_4x4=f_after_raw.world_from_camera_4x4,
        camera_convention="opencv",
        mount="head",
        valid_mask=invalid_mask,
        observation_ns=30_000_000,
        sensor_clock_id="sim",
    )
    scene.writer.ingest_frames([f_after_invalid], plane_hint=PlaneHint.horizontal(0.0))
    v_invalid = scene.queries.verify(RelocationCheck(entity_id="bottle", region_id="dustbin", before_cursor=c_before))
    assert v_invalid.status == "occluded_unknown", v_invalid
    assert v_invalid.details["visible_cavity_fraction"] < 0.15, v_invalid
    assert v_invalid.metrics["observed_interior_fraction"] == 0.0, v_invalid
    assert v_invalid.reobservation_hint is not None, v_invalid

    # 3. Case B: Far-background stereo depth bleed behind cavity (valid_mask=True, but depth=1.8m >> floor_z, 0 interior hits!)
    f_bg_bleed = CalibratedRGBDFrame(
        camera_id=f_after_raw.camera_id,
        rgb_u8=f_after_raw.rgb_u8,
        depth_m=np.full_like(f_after_raw.depth_m, 1.80, dtype=np.float32),
        intrinsics_3x3=f_after_raw.intrinsics_3x3,
        world_from_camera_4x4=f_after_raw.world_from_camera_4x4,
        camera_convention="opencv",
        mount="head",
        observation_ns=50_000_000,
        sensor_clock_id="sim",
    )
    scene.writer.ingest_frames([f_bg_bleed], plane_hint=PlaneHint.horizontal(0.0))
    v_bleed = scene.queries.verify(RelocationCheck(entity_id="bottle", region_id="dustbin", before_cursor=c_before))
    assert v_bleed.status == "occluded_unknown", v_bleed
    assert v_bleed.metrics["observed_interior_fraction"] == 0.0, v_bleed
    assert v_bleed.reobservation_hint is not None, v_bleed

    # 4. Control: Clean unobstructed empty view DOES observe cavity floor -> accurately returns "not_present"!
    f_clean_empty = _render_scene(
        "head",
        cam_pos=(-0.55, -0.02, 0.56),
        target=(-0.55, 0.0, 0.02),
        boxes=bin_walls,
        observation_ns=70_000_000,
    )
    scene.writer.ingest_frames([f_clean_empty], plane_hint=PlaneHint.horizontal(0.0))
    v_empty = scene.queries.verify(RelocationCheck(entity_id="bottle", region_id="dustbin", before_cursor=c_before))
    assert v_empty.status == "not_present", v_empty
    assert v_empty.metrics["observed_interior_fraction"] >= 0.70, v_empty



# --- Consolidated from test_v43_parallax_reach_and_mask_receptacle.py ---

def _v43_parallax_reach_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _render_v43_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    rot_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], float, tuple[int, int, int], str]] = (),
    cylinders: list[
        tuple[tuple[float, float, float], tuple[float, float, float], float, float, tuple[int, int, int], str]
    ] = (),
    width: int = 240,
    height: int = 190,
    fx: float = 280.0,
    fy: float = 280.0,
    plane_z: float = 0.0,
    mount: str = "head",
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated raytracer supporting AABBs, yaw-rotated boxes, and tilted cylinders with per-tag masks.

    - ``boxes``: ``((x0, x1, y0, y1, z0, z1), rgb, tag)``
    - ``rot_boxes``: ``((cx, cy, z0), (lx, ly, lz), yaw_rad, rgb, tag)``
    - ``cylinders``: ``(base_xyz, axis_xyz_unit, radius_m, length_m, rgb, tag)``
    """
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v43_parallax_reach_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (178, 180, 184), dtype=np.uint8)
    tag_ids = np.full(len(dirs_w), -1, dtype=np.int32)
    tag_names: list[str] = []
    tag_to_id: dict[str, int] = {}

    def _tid(tag: str) -> int:
        if tag not in tag_to_id:
            tag_to_id[tag] = len(tag_names)
            tag_names.append(tag)
        return tag_to_id[tag]

    # Axis-aligned boxes
    for (x0, x1, y0, y1, z0, z1), col, tag in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    # Yaw-rotated solid boxes
    for (bx, by, bz0), (lx, ly, lz), yaw, col, tag in rot_boxes:
        ca, sa = math.cos(-yaw), math.sin(-yaw)
        R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        o_loc = R @ (ori - np.array([bx, by, bz0], dtype=np.float64))
        d_loc = dirs_w @ R.T
        inv_d = np.where(np.abs(d_loc) > 1e-9, 1.0 / np.where(np.abs(d_loc) > 1e-9, d_loc, 1.0), np.inf)
        bmin = np.array([-0.5 * lx, -0.5 * ly, 0.0], dtype=np.float64)
        bmax = np.array([0.5 * lx, 0.5 * ly, lz], dtype=np.float64)
        t1 = (bmin - o_loc) * inv_d
        t2 = (bmax - o_loc) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    # Arbitrary-axis finite cylinders (base_xyz, unit axis, radius, length)
    for base_xyz, axis_xyz, rad, length, col, tag in cylinders:
        u = np.asarray(axis_xyz, dtype=np.float64)
        u /= max(1e-9, float(np.linalg.norm(u)))
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(u[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e1 = np.cross(ref, u)
        e1 /= max(1e-9, float(np.linalg.norm(e1)))
        e2 = np.cross(u, e1)
        R_c = np.vstack([e1, e2, u])  # world -> cyl local (z along axis, 0..length)
        o_l = R_c @ (ori - np.asarray(base_xyz, dtype=np.float64))
        d_l = dirs_w @ R_c.T

        # Side wall: (ox + t dx)^2 + (oy + t dy)^2 = rad^2, 0 <= oz + t dz <= length
        a = d_l[:, 0] ** 2 + d_l[:, 1] ** 2
        b = 2.0 * (o_l[0] * d_l[:, 0] + o_l[1] * d_l[:, 1])
        c = o_l[0] ** 2 + o_l[1] ** 2 - rad * rad
        disc = b * b - 4.0 * a * c
        valid = (a > 1e-10) & (disc >= 0.0)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_side = np.full(len(dirs_w), np.inf, dtype=np.float64)
        for sign in (-1.0, 1.0):
            tc = np.where(valid, (-b + sign * sq) / np.where(valid, 2.0 * a, 1.0), np.inf)
            zc = o_l[2] + tc * d_l[:, 2]
            ok = valid & (tc >= min_depth_m) & (zc >= 0.0) & (zc <= length)
            t_side = np.where(ok & (tc < t_side), tc, t_side)

        # Top & bottom end caps
        t_cap = np.full(len(dirs_w), np.inf, dtype=np.float64)
        for z_end in (length, 0.0):
            ok_z = np.abs(d_l[:, 2]) > 1e-8
            tc = np.where(ok_z, (z_end - o_l[2]) / np.where(ok_z, d_l[:, 2], 1.0), np.inf)
            px = o_l[0] + tc * d_l[:, 0]
            py = o_l[1] + tc * d_l[:, 1]
            ok = ok_z & (tc >= min_depth_m) & ((px * px + py * py) <= rad * rad + 1e-9)
            t_cap = np.where(ok & (tc < t_cap), tc, t_cap)

        t_cyl = np.minimum(t_side, t_cap)
        hit = (t_cyl >= min_depth_m) & (t_cyl < t_best)
        t_best = np.where(hit, t_cyl, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    depth_m = np.where(np.isfinite(t_best) & (t_best <= max_depth_m), t_best, 0.0).reshape(height, width).astype(np.float32)
    rgb_img = rgb.reshape(height, width, 3)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb_img,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        mount=mount,
        observation_ns=observation_ns,
    )
    return frame, masks


def _rotated_bin_boxes(
    *,
    center_xy: tuple[float, float],
    outer_side_m: float,
    wall_t_m: float,
    wall_h_m: float,
    yaw_rad: float,
    floor_z_m: float = 0.0,
    col: tuple[int, int, int] = (75, 115, 175),
    tag: str = "bin",
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float, tuple[int, int, int], str]]:
    """Build 4 rotated walls + thin bottom liner for a hollow rotated square/diamond container."""
    cx, cy = center_xy
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
    half_off = 0.5 * (outer_side_m - wall_t_m)
    inner_len = outer_side_m - 2.0 * wall_t_m

    def _to_world(lx: float, ly: float) -> tuple[float, float]:
        return (cx + ca * lx - sa * ly, cy + sa * lx + ca * ly)

    out = []
    # Two full-length walls along local X (at y = +/- half_off)
    for sy in (-half_off, half_off):
        wx, wy = _to_world(0.0, sy)
        out.append(((wx, wy, floor_z_m), (outer_side_m, wall_t_m, wall_h_m), yaw_rad, col, tag))
    # Two inner-span walls along local Y (at x = +/- half_off)
    for sx in (-half_off, half_off):
        wx, wy = _to_world(sx, 0.0)
        out.append(((wx, wy, floor_z_m), (wall_t_m, inner_len, wall_h_m), yaw_rad, col, tag))
    # Thin bottom floor sheet (3 mm) so bin mask covers the whole container silhouette cleanly
    out.append(((cx, cy, floor_z_m), (inner_len, inner_len, 0.003), yaw_rad, (95, 130, 185), tag))
    return out


def test_v43_p0_2_workspace_reach_constrained_drop_slots() -> None:
    """Reachable XY bounds & dual-arm reach circles constrain floor & stacked drop slots and fail closed as unreachable."""
    # Wide open tray/bin spanning x in [0.10, 0.42], y in [-0.14, 0.14], with obstacle on left side x in [0.14, 0.20]
    bin_walls = [
        ((0.10, 0.42, -0.14, -0.125, 0.0, 0.07), (90, 95, 110), "bin"),
        ((0.10, 0.42, 0.125, 0.14, 0.0, 0.07), (90, 95, 110), "bin"),
        ((0.10, 0.115, -0.125, 0.125, 0.0, 0.07), (90, 95, 110), "bin"),
        ((0.405, 0.42, -0.125, 0.125, 0.0, 0.07), (90, 95, 110), "bin"),
    ]
    obs_left = [((0.13, 0.21, -0.05, 0.05, 0.0, 0.055), (200, 75, 65), "left_block")]

    f_ov, _ = _render_v43_scene(
        "overhead",
        cam_pos=(0.26, 0.00, 0.85),
        target=(0.26, 0.00, 0.02),
        boxes=bin_walls + obs_left,
    )
    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v43_p02_reach")
    try:
        scene.writer.ingest_frames(
            [f_ov],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        scene.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="wide_bin",
                mode="container",
                bounds_xy_m=(0.10, 0.42, -0.14, 0.14),
                floor_z_m=0.0,
                rim_z_m=0.07,
                wall_peel_m=0.018,
            )
        )

        # Unconstrained best slot naturally prefers the wide open far-right half (x > 0.26)
        unconstrained = scene.queries.propose_drop_slots(
            "wide_bin",
            item=(0.04, 0.04),
            spec=DropSlotQueryParams(max_slots=4),
        )
        assert unconstrained.status == "ok"
        assert unconstrained.best_slot is not None
        assert unconstrained.best_slot["drop_xyz_m"][0] > 0.26
        assert unconstrained.metrics["reach_filter_applied"] is False

        # 1. Rectangular reachable_xy_bounds_m forces all slots strictly into x <= 0.25
        bounded = scene.queries.propose_drop_slots(
            "wide_bin",
            item=(0.04, 0.04),
            spec=DropSlotQueryParams(
                max_slots=4,
                reachable_xy_bounds_m=(0.0, 0.25, -0.20, 0.20),
            ),
        )
        assert bounded.status == "ok"
        assert len(bounded.slots) >= 1
        assert all(s["drop_xyz_m"][0] <= 0.25 + 1e-5 for s in bounded.slots)
        assert bounded.metrics["reach_filter_applied"] is True
        assert bounded.metrics["reachable_cell_count"] > 0
        assert bounded.metrics["filtered_out_by_reach_count"] > 0

        # 2. Dual-arm union reachable_circles_xy_m (with min_radius_m + max_radius_m)
        circles = (
            {"center_xy_m": [0.0, -0.22], "max_radius_m": 0.34, "min_radius_m": 0.18},
            {"center_xy_m": [0.0, 0.22], "max_radius_m": 0.34, "min_radius_m": 0.18},
        )
        dual_arm = scene.queries.propose_drop_slots(
            "wide_bin",
            item=(0.04, 0.04),
            spec=DropSlotQueryParams(
                max_slots=4,
                reachable_circles_xy_m=circles,
            ),
        )
        assert dual_arm.status == "ok"
        for s in dual_arm.slots:
            sx, sy = s["drop_xyz_m"][0], s["drop_xyz_m"][1]
            in_left = 0.18 - 1e-4 <= math.hypot(sx - 0.0, sy - (-0.22)) <= 0.34 + 1e-4
            in_right = 0.18 - 1e-4 <= math.hypot(sx - 0.0, sy - 0.22) <= 0.34 + 1e-4
            assert in_left or in_right, f"Slot {(sx, sy)} escaped dual-arm reach union"

        # 3. Completely unreachable cavity -> fail closed with status="unreachable"
        unreach_far = scene.queries.propose_drop_slots(
            "wide_bin",
            item=(0.04, 0.04),
            spec=DropSlotQueryParams(
                reachable_circles_xy_m=({"center_xy_m": [-0.50, 0.0], "max_radius_m": 0.10},),
            ),
        )
        assert unreach_far.status == "unreachable"
        assert unreach_far.slots == ()
        assert unreach_far.metrics["reach_filter_applied"] is True
        assert unreach_far.metrics["reachable_cell_count"] == 0
        assert unreach_far.metrics["filtered_out_by_reach_count"] > 0

        # 4. Partially reachable bin where reachable slice is completely occupied by a flat-top block:
        #    (a) floor-only fails closed as "unreachable" (open floor exists only outside reach)
        #    (b) allow_stable_stacking=True yields a stacked slot strictly INSIDE reach!
        full_left = [((0.118, 0.25, -0.122, 0.122, 0.0, 0.045), (190, 120, 60), "flat_slab")]
        f_slab, _ = _render_v43_scene(
            "overhead",
            cam_pos=(0.26, 0.00, 0.85),
            target=(0.26, 0.00, 0.02),
            boxes=bin_walls + full_left,
            observation_ns=2_000_000,
        )
        scene.writer.ingest_frames(
            [f_slab],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        floor_unreach = scene.queries.propose_drop_slots(
            "wide_bin",
            item=(0.04, 0.04),
            spec=DropSlotQueryParams(
                reachable_xy_bounds_m=(0.0, 0.24, -0.20, 0.20),
                allow_stable_stacking=False,
            ),
        )
        assert floor_unreach.status == "unreachable"
        assert floor_unreach.metrics["reachable_cell_count"] > 0
        assert floor_unreach.metrics["filtered_out_by_reach_count"] > 0

        stacked_reach = scene.queries.propose_drop_slots(
            "wide_bin",
            item=(0.04, 0.04),
            spec=DropSlotQueryParams(
                reachable_xy_bounds_m=(0.0, 0.24, -0.20, 0.20),
                allow_stable_stacking=True,
                max_stack_height_m=0.14,
            ),
        )
        assert stacked_reach.status == "ok"
        assert all(s["is_stacked"] is True for s in stacked_reach.slots)
        assert all(s["drop_xyz_m"][0] <= 0.24 + 1e-5 for s in stacked_reach.slots)
    finally:
        client.close()


def test_v43_p1_3_mask_and_polygon_exact_3d_register_receptacle() -> None:
    """45-deg rotated diamond bin registered via mask or polygon enforces exact polygon drop slots & relocation."""
    bin_ctr = (0.30, 0.00)
    outer_side = 0.24
    wall_t = 0.020
    wall_h = 0.075
    yaw = math.radians(45.0)
    bin_rot = _rotated_bin_boxes(
        center_xy=bin_ctr,
        outer_side_m=outer_side,
        wall_t_m=wall_t,
        wall_h_m=wall_h,
        yaw_rad=yaw,
    )

    f_before, masks_before = _render_v43_scene(
        "overhead",
        cam_pos=(0.30, 0.00, 0.85),
        target=(0.30, 0.00, 0.02),
        rot_boxes=bin_rot,
        observation_ns=1_000_000,
    )
    bin_mask = masks_before["bin"]
    assert int(bin_mask.sum()) > 200

    # Compute exact diamond outer vertices for polygon_xy_m parity test
    half_s = 0.5 * outer_side
    ca, sa = math.cos(yaw), math.sin(yaw)
    diamond_poly = [
        (bin_ctr[0] + ca * lx - sa * ly, bin_ctr[1] + sa * lx + ca * ly)
        for lx, ly in ((-half_s, -half_s), (half_s, -half_s), (half_s, half_s), (-half_s, half_s))
    ]

    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v43_p13_rot_bin")
    try:
        r0 = scene.writer.ingest_frames(
            [f_before],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        before_cur = r0.cursor

        # 1. Register via calibrated 2D pixel mask (auto wall-peeling along rotated polygon edges!)
        reg_mask = scene.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="rot_bin_mask", mode="container", camera_id="overhead"),
            mask_bool_hw=bin_mask,
        )
        rec_m = reg_mask.receptacle
        assert rec_m["outer_polygon_xy_m"] is not None and len(rec_m["outer_polygon_xy_m"]) >= 4
        assert rec_m["interior_polygon_xy_m"] is not None and len(rec_m["interior_polygon_xy_m"]) >= 4
        assert rec_m["rim_z_m"] >= 0.060
        assert rec_m["wall_thickness_m"] >= 0.015

        # 1b. Loose/dilated mask bleeding ~3 cm onto surrounding tabletop snaps onto true raised 3D rim walls!
        from scipy import ndimage as _ndimage

        loose_mask = _ndimage.binary_dilation(bin_mask, iterations=9)
        reg_loose = scene.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="rot_bin_loose_mask", mode="container", camera_id="overhead"),
            mask_bool_hw=loose_mask,
        )
        rec_l = reg_loose.receptacle
        assert rec_l["outer_polygon_xy_m"] is not None
        assert rec_l["interior_polygon_xy_m"] is not None
        # Outer bounds stay snapped to true bin (~0.34 m diagonal span), NOT bloated by the 9-px tabletop halo
        ob_l = rec_l["outer_bounds_xy_m"]
        assert (ob_l[1] - ob_l[0]) <= 0.365 and (ob_l[3] - ob_l[2]) <= 0.365

        # 2. Register via explicit polygon_xy_m
        reg_poly = scene.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="rot_bin_poly", mode="container", polygon_xy_m=tuple(diamond_poly)),
        )
        rec_p = reg_poly.receptacle
        assert rec_p["outer_polygon_xy_m"] is not None and len(rec_p["outer_polygon_xy_m"]) == 4
        assert rec_p["interior_polygon_xy_m"] is not None and len(rec_p["interior_polygon_xy_m"]) == 4

        # 3. Empty/invalid mask fails closed with ValueError
        with pytest.raises(ValueError):
            scene.writer.upsert_receptacle(
                ReceptacleSpec(receptacle_id="bad_bin", mode="container", camera_id="overhead"),
                mask_bool_hw=np.zeros_like(bin_mask, dtype=bool),
            )

        # 4. Drop slots strictly obey the 45°-rotated inner diamond (never spill into AABB corners!)
        for rid in ("rot_bin_mask", "rot_bin_loose_mask", "rot_bin_poly"):
            slots_v = scene.queries.propose_drop_slots(
                rid,
                item=(0.036, 0.036),
                spec=DropSlotQueryParams(
                    max_slots=6,
                    packing_mode="tight",
                ),
            )
            assert slots_v.status == "ok"
            assert slots_v.metrics["has_interior_polygon"] is True
            assert len(slots_v.slots) >= 4
            for s in slots_v.slots:
                dx = s["drop_xyz_m"][0] - bin_ctr[0]
                dy = s["drop_xyz_m"][1] - bin_ctr[1]
                # Rotate back into diamond local frame
                lx = ca * dx + sa * dy
                ly = -sa * dx + ca * dy
                assert abs(lx) <= (half_s - wall_t) + 0.005, f"Slot {s['drop_xyz_m']} violated rotated X wall (lx={lx:.4f})"
                assert abs(ly) <= (half_s - wall_t) + 0.005, f"Slot {s['drop_xyz_m']} violated rotated Y wall (ly={ly:.4f})"

        # 5. Place an object in the coarse AABB corner OUTSIDE the rotated diamond wall:
        #    AABB spans x in [0.13, 0.47], y in [-0.17, 0.17]; point (0.415, 0.115) is INSIDE the AABB
        #    and even inside the coarse interior AABB corner, but strictly OUTSIDE the rotated wall (lx=0.163 > 0.12)!
        outside_box = [((0.395, 0.435, 0.095, 0.135, 0.0, 0.055), (220, 60, 60), "corner_decoy")]
        f_outside, _ = _render_v43_scene(
            "overhead",
            cam_pos=(0.30, 0.00, 0.85),
            target=(0.30, 0.00, 0.02),
            boxes=outside_box,
            rot_boxes=bin_rot,
            observation_ns=2_000_000,
        )
        scene.writer.ingest_frames(
            [f_outside],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        for rid in ("rot_bin_mask", "rot_bin_poly"):
            ver_out = scene.queries.verify(RelocationCheck(entity_id="decoy_cube", region_id=rid, before_cursor=before_cur))
            assert ver_out.status == "not_present", (
                f"Object in AABB corner outside rotated {rid} must NOT verify: {ver_out}"
            )
            assert ver_out.metrics["has_interior_polygon"] is True

        # 6. Place an object strictly INSIDE the rotated diamond cavity -> MUST verify!
        inside_box = [((0.275, 0.325, -0.025, 0.025, 0.003, 0.058), (60, 210, 80), "target_cube")]
        f_inside, _ = _render_v43_scene(
            "overhead",
            cam_pos=(0.30, 0.00, 0.85),
            target=(0.30, 0.00, 0.02),
            boxes=inside_box,
            rot_boxes=bin_rot,
            observation_ns=3_000_000,
        )
        scene.writer.ingest_frames(
            [f_inside],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        for rid in ("rot_bin_mask", "rot_bin_poly"):
            ver_in = scene.queries.verify(RelocationCheck(entity_id="target_cube", region_id=rid, before_cursor=before_cur))
            assert ver_in.status == "verified" and ver_in.passed is True, f"Object inside rotated {rid} should verify: {ver_in}"
            assert ver_in.details["added_volume_cm3"] >= 10.0
    finally:
        client.close()



# --- Consolidated from test_v44_slot_tier_rgb_ray_plane_and_stability.py ---

def _v44_slot_tier_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _v44_slot_tier_render_scene(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    width: int = 240,
    height: int = 190,
    fx: float = 280.0,
    fy: float = 280.0,
    plane_z: float = 0.0,
    mount: str = "head",
    zero_depth: bool = False,
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated pinhole raytracer returning (CalibratedRGBDFrame, {tag: bool_mask_hw})."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v44_slot_tier_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (178, 180, 184), dtype=np.uint8)
    tag_ids = np.full(len(dirs_w), -1, dtype=np.int32)
    tag_names: list[str] = []
    tag_to_id: dict[str, int] = {}

    def _tid(tag: str) -> int:
        if tag not in tag_to_id:
            tag_to_id[tag] = len(tag_names)
            tag_names.append(tag)
        return tag_to_id[tag]

    for (x0, x1, y0, y1, z0, z1), col, tag in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, min_depth_m)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    if zero_depth:
        depth_m = np.zeros((height, width), dtype=np.float32)
    else:
        depth_m = np.where(np.isfinite(t_best) & (t_best <= max_depth_m), t_best, 0.0).reshape(height, width).astype(np.float32)
    rgb_img = rgb.reshape(height, width, 3)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb_img,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        mount=mount,
        observation_ns=observation_ns,
    )
    return frame, masks


def _bin_boxes(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    *,
    wall_t: float = 0.016,
    rim_z: float = 0.080,
    floor_z: float = 0.0,
    tag: str = "bin",
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]]:
    col = (78, 115, 175)
    return [
        ((x0, x1, y0, y0 + wall_t, floor_z, rim_z), col, tag),
        ((x0, x1, y1 - wall_t, y1, floor_z, rim_z), col, tag),
        ((x0, x0 + wall_t, y0 + wall_t, y1 - wall_t, floor_z, rim_z), col, tag),
        ((x1 - wall_t, x1, y0 + wall_t, y1 - wall_t, floor_z, rim_z), col, tag),
    ]


def test_v44_es_dqy_drop_slots_slot_tier_strict_ordering() -> None:
    """es-dqy: propose_drop_slots tags slot_tier and strictly ranks every bare_surface slot ahead of stacked_fallback."""
    walls = _bin_boxes(0.08, 0.36, -0.12, 0.12, rim_z=0.080)
    # Large flat-top slab fills left ~80% while leaving room for 2 bare open floor slots on right strip
    flat_slab = ((0.10, 0.295, -0.10, 0.10, 0.0, 0.042), (185, 130, 65), "slab")
    f_mixed, _ = _v44_slot_tier_render_scene("overhead", cam_pos=(0.22, 0.0, 0.80), target=(0.22, 0.0, 0.02), boxes=[*walls, flat_slab])

    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v44_dqy_slot_tier")
    try:
        scene.writer.ingest_frames(
            [f_mixed],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        scene.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="tier_bin",
                mode="container",
                bounds_xy_m=(0.08, 0.36, -0.12, 0.12),
                floor_z_m=0.0,
                rim_z_m=0.080,
                wall_peel_m=0.018,
            )
        )

        res = scene.queries.propose_drop_slots(
            "tier_bin",
            item=(0.040, 0.040),
            spec=DropSlotQueryParams(
                max_slots=6,
                packing_mode="tight",
                allow_stable_stacking=True,
                max_stack_height_m=0.14,
            ),
        )
        assert res.status == "ok"
        slots = res.slots
        tiers = [s["slot_tier"] for s in slots]
        assert "bare_surface" in tiers, f"Expected bare_surface slots, got {tiers}"
        assert "stacked_fallback" in tiers, f"Expected stacked_fallback slots, got {tiers}"
        first_stack = tiers.index("stacked_fallback")
        assert all(t == "bare_surface" for t in tiers[:first_stack]), f"bare_surface must strictly precede stacked_fallback: {tiers}"
        assert all(t == "stacked_fallback" for t in tiers[first_stack:]), f"stacked_fallback must follow bare_surface: {tiers}"
        assert [s["slot_index"] for s in slots] == list(range(len(slots)))
        for s in slots:
            assert (s["slot_tier"] == "stacked_fallback") == bool(s["is_stacked"])
        assert res.metrics["bare_surface_slot_count"] == first_stack
        assert res.metrics["stacked_fallback_slot_count"] == len(slots) - first_stack
    finally:
        client.close()


def test_v44_es_y0l_receptacle_robot_occlusion_vs_rigid_displacement() -> None:
    """es-y0l: Distinguish robot-link occlusion / one-sided mask clipping from genuine rigid displacement."""
    b_x0, b_x1, b_y0, b_y1 = 0.18, 0.42, -0.12, 0.12
    walls_orig = _bin_boxes(b_x0, b_x1, b_y0, b_y1, rim_z=0.080, tag="dustbin")
    floor_orig = [((b_x0 + 0.016, b_x1 - 0.016, b_y0 + 0.016, b_y1 - 0.016, 0.0, 0.004), (95, 130, 185), "dustbin")]

    cam_pos = (0.30, -0.25, 0.72)
    cam_tgt = (0.30, 0.00, 0.03)

    f_base, m_base = _v44_slot_tier_render_scene("overhead", cam_pos=cam_pos, target=cam_tgt, boxes=walls_orig + floor_orig, observation_ns=1_000_000)

    # Case 2: Robot arm hovers over left side of bin (x in [0.15, 0.28], z in [0.14, 0.21]), clipping left 45% of bin mask!
    arm_box = ((0.15, 0.28, -0.14, 0.14, 0.14, 0.21), (140, 140, 145), "robot_arm")
    arm_caps = [
        Capsule3D((0.215, -0.13, 0.175), (0.215, 0.13, 0.175), 0.055),
    ]
    f_occ, m_occ = _v44_slot_tier_render_scene(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=walls_orig + floor_orig + [arm_box],
        observation_ns=2_000_000,
    )

    # Case 4: Bin genuinely translated rigidly by (+0.065, +0.025, 0.0) while arm is parked harmlessly far away!
    dx_true, dy_true = 0.065, 0.025
    walls_moved = _bin_boxes(b_x0 + dx_true, b_x1 + dx_true, b_y0 + dy_true, b_y1 + dy_true, rim_z=0.080, tag="dustbin")
    floor_moved = [((b_x0 + dx_true + 0.016, b_x1 + dx_true - 0.016, b_y0 + dy_true + 0.016, b_y1 + dy_true - 0.016, 0.0, 0.004), (95, 130, 185), "dustbin")]
    parked_caps = [Capsule3D((-0.20, -0.20, 0.25), (-0.10, -0.20, 0.25), 0.04)]
    f_moved, m_moved = _v44_slot_tier_render_scene(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=walls_moved + floor_moved,
        observation_ns=3_000_000,
    )

    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v44_y0l_stability")
    try:
        scene.writer.ingest_frames(
            [f_base],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        scene.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="dustbin",
                mode="container",
                bounds_xy_m=(b_x0, b_x1, b_y0, b_y1),
                floor_z_m=0.0,
                rim_z_m=0.080,
                wall_peel_m=0.018,
            )
        )

        # (a) Unoccluded stationary -> stable
        st_ok = scene.queries.verify(
            StabilityCheck(region_id="dustbin", camera_id="overhead"),
            mask_bool_hw=m_base["dustbin"],
        )
        assert st_ok.status == "stable" and st_ok.passed is True, st_ok
        assert st_ok.details["displacement_norm_m"] <= 0.012
        assert st_ok.details["robot_occluded_fraction"] == 0.0

        # (b) Robot arm occluding left half + clipped 2D bin mask -> MUST return occluded with displacement_xyz_m=None!
        c_occ_no_caps = scene.writer.ingest_frames(
            [f_occ],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        ).cursor
        scene.writer.update_robot(RobotState(link_capsules_world=tuple(arm_caps)))
        st_rob = scene.queries.verify(
            StabilityCheck(region_id="dustbin", camera_id="overhead"),
            mask_bool_hw=m_occ["dustbin"],
        )
        assert st_rob.status == "occluded" and st_rob.passed is False, st_rob
        assert st_rob.details["displacement_xyz_m"] is None
        assert st_rob.details["displacement_norm_m"] is None
        assert st_rob.details["robot_occluded_fraction"] >= 0.15
        assert st_rob.reobservation_hint is not None

        # (c) Clipped one-sided 2D mask EVEN WITHOUT robot capsules passed -> still fails closed as occluded!
        st_clip = scene.queries.verify(
            StabilityCheck(region_id="dustbin", camera_id="overhead"),
            mask_bool_hw=m_occ["dustbin"],
            at_cursor=c_occ_no_caps,
        )
        assert st_clip.status == "occluded" and st_clip.passed is False, st_clip
        assert st_clip.details["displacement_xyz_m"] is None

        # (d) Genuine rigid displacement (+6.5 cm X, +2.5 cm Y) -> accurately returns displaced + true vector (mask & pure RGB-D!)
        scene.writer.ingest_frames(
            [f_moved],
            config=IngestConfig(enable_entity_graph=True),
            robot_state=RobotState(link_capsules_world=tuple(parked_caps)),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        st_disp_mask = scene.queries.verify(
            StabilityCheck(region_id="dustbin", camera_id="overhead"),
            mask_bool_hw=m_moved["dustbin"],
        )
        assert st_disp_mask.status == "displaced" and st_disp_mask.passed is False, st_disp_mask
        assert st_disp_mask.details["displacement_xyz_m"] is not None
        assert abs(st_disp_mask.details["displacement_xyz_m"][0] - dx_true) <= 0.012
        assert abs(st_disp_mask.details["displacement_xyz_m"][1] - dy_true) <= 0.012

        st_disp_rgbd = scene.queries.verify(StabilityCheck(region_id="dustbin"))
        assert st_disp_rgbd.status == "displaced" and st_disp_rgbd.passed is False, st_disp_rgbd
        assert abs(st_disp_rgbd.details["displacement_xyz_m"][0] - dx_true) <= 0.014
        assert abs(st_disp_rgbd.details["displacement_xyz_m"][1] - dy_true) <= 0.014
    finally:
        client.close()



# --- Consolidated from test_v46_drop_slots_receptacle_footprint_and_thin_residuals.py ---

def _v46_drop_slots_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _render_scene_boxes_and_obbs(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    rot_boxes: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, tuple[int, int, int], str]] = (),
    width: int = 260,
    height: int = 210,
    fx: float = 310.0,
    fy: float = 310.0,
    plane_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Analytical calibrated pinhole raytracer supporting axis-aligned boxes and yaw-rotated OBBs.

    Each entry in ``rot_boxes`` is ``((cx, cy), (hx, hy), (z0, z1), yaw_rad, rgb, tag)``.
    """
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v46_drop_slots_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (178, 180, 184), dtype=np.uint8)
    tag_ids = np.full(len(dirs_w), -1, dtype=np.int32)
    tag_names: list[str] = []
    tag_to_id: dict[str, int] = {}

    def _tid(tag: str) -> int:
        if tag not in tag_to_id:
            tag_to_id[tag] = len(tag_names)
            tag_names.append(tag)
        return tag_to_id[tag]

    for (x0, x1, y0, y1, z0, z1), col, tag in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    for (bcx, bcy), (hx, hy), (z0, z1), yaw_rad, col, tag in rot_boxes:
        ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
        # Transform ray origin and direction into box local frame
        rel_o = ori - np.array([bcx, bcy, 0.0], dtype=np.float64)
        ori_l = np.array([ca * rel_o[0] + sa * rel_o[1], -sa * rel_o[0] + ca * rel_o[1], rel_o[2]], dtype=np.float64)
        dirs_l = np.column_stack(
            [
                ca * dirs_w[:, 0] + sa * dirs_w[:, 1],
                -sa * dirs_w[:, 0] + ca * dirs_w[:, 1],
                dirs_w[:, 2],
            ]
        )
        inv_dl = np.where(np.abs(dirs_l) > 1e-9, 1.0 / np.where(np.abs(dirs_l) > 1e-9, dirs_l, 1.0), np.inf)
        bmin_l = np.array([-hx, -hy, z0], dtype=np.float64)
        bmax_l = np.array([hx, hy, z1], dtype=np.float64)
        t1 = (bmin_l - ori_l) * inv_dl
        t2 = (bmax_l - ori_l) * inv_dl
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col
        tag_ids[hit] = _tid(tag)

    depth_m = np.where(np.isfinite(t_best) & (t_best <= 4.0), t_best, 0.0).reshape(height, width).astype(np.float32)
    masks = {name: (tag_ids == idx).reshape(height, width) for name, idx in tag_to_id.items()}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        min_depth_m=0.03,
        max_depth_m=4.0,
        mount="head",
        observation_ns=observation_ns,
    )
    return frame, masks


def _v46_drop_slots_bin_boxes(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    *,
    wall_t: float = 0.016,
    rim_z: float = 0.080,
    floor_z: float = 0.0,
    tag: str = "bin",
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]]:
    col = (78, 115, 175)
    return [
        ((x0, x1, y0, y0 + wall_t, floor_z, rim_z), col, tag),
        ((x0, x1, y1 - wall_t, y1, floor_z, rim_z), col, tag),
        ((x0, x0 + wall_t, y0 + wall_t, y1 - wall_t, floor_z, rim_z), col, tag),
        ((x1 - wall_t, x1, y0 + wall_t, y1 - wall_t, floor_z, rim_z), col, tag),
    ]


def test_v46_es_wd0_tight_anti_overhang_no_edge_shoving_and_3tier_fallback() -> None:
    """es-wd0: anti-overhang surface tight mode, no rim-shoving, and native 3-tier progressive fallback."""
    # (a) Open flat plate (`mode="surface"`) — tight mode MUST stay centered and enforce anti-overhang wall margin!
    plate = ((0.10, 0.34, -0.10, 0.10, 0.0, 0.006), (230, 232, 236), "plate")
    f_plate, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.22, 0.0, 0.72),
        target=(0.22, 0.0, 0.006),
        boxes=[plate],
        observation_ns=1_000_000,
    )

    # (b) Crowded walled bin with:
    #   - Left flat-top slab (z=0.042) -> Tier 3 `stacked_fallback`
    #   - Top-right wide open floor pocket (8.5 x 8.5 cm) -> Tier 1 balanced `bare_surface`
    #   - Bottom-right narrow open floor pocket (4.8 x 4.6 cm) -> Tier 2 `tight_bare_fallback`
    bx0, bx1, by0, by1 = 0.08, 0.36, -0.12, 0.12
    walls = _v46_drop_slots_bin_boxes(bx0, bx1, by0, by1, wall_t=0.016, rim_z=0.080)
    flat_slab = ((0.100, 0.250, -0.100, 0.100, 0.0, 0.042), (185, 130, 65), "slab")
    mid_blocker = ((0.250, 0.340, -0.052, 0.015, 0.0, 0.048), (60, 155, 120), "blk1")
    low_blocker = ((0.250, 0.292, -0.100, -0.052, 0.0, 0.048), (155, 80, 120), "blk2")
    f_3tier, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.22, 0.0, 0.78),
        target=(0.22, 0.0, 0.02),
        boxes=[*walls, flat_slab, mid_blocker, low_blocker],
        observation_ns=2_000_000,
    )

    # (c) Tight-only container (zero balanced slots, 1 tight 3.8 x 4.2 cm pocket with zero wall overhang)
    # -> balanced="full", auto="ok" (tight_bare_fallback)
    occ_tight_only = [
        ((0.100, 0.304, -0.100, 0.100, 0.0, 0.050), (120, 175, 95), "o1"),
        ((0.304, 0.342, -0.100, 0.060, 0.0, 0.050), (175, 115, 95), "o2"),
    ]
    f_tight_only, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.22, 0.0, 0.78),
        target=(0.22, 0.0, 0.02),
        boxes=[*walls, *occ_tight_only],
        observation_ns=3_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Flat surface tight mode: safe interior center + anti-overhang wall margin
        sc_p = client.open_scene("v46_wd0_surface_tight")
        sc_p.writer.ingest_frames(
            [f_plate],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc_p.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="flat_plate",
                mode="surface",
                bounds_xy_m=(0.10, 0.34, -0.10, 0.10),
                floor_z_m=0.006,
                rim_z_m=0.006,
                support_plane_z_m=0.0,
                wall_peel_m=0.0,
            )
        )
        res_p = sc_p.queries.propose_drop_slots(
            "flat_plate",
            item=(0.055, 0.055),
            spec=DropSlotQueryParams(
                max_slots=4,
                min_wall_margin_m=0.015,
                packing_mode="tight",
            ),
        )
        assert res_p.status == "ok" and len(res_p.slots) >= 1, res_p
        assert res_p.best_slot is not None
        best_p = res_p.best_slot
        # Best slot must be near the open interior center (0.22, 0.0), NEVER shoved to outer rim!
        d_ctr_p = math.hypot(best_p["drop_xyz_m"][0] - 0.22, best_p["drop_xyz_m"][1] - 0.0)
        assert d_ctr_p <= 0.030, f"Tight mode shoved best slot onto outer rim (dist={d_ctr_p:.4f}m): {best_p}"
        # Every slot on mode='surface' must enforce safe anti-overhang margin (>= 0.85 * 0.0275 = 2.3375 cm)
        for s in res_p.slots:
            assert float(s["wall_margin_m"]) >= 0.0225, f"Overhang risk on surface slot: {s}"

        # (b) Native 3-tier progressive fallback: bare_surface -> tight_bare_fallback -> stacked_fallback
        sc_3 = client.open_scene("v46_wd0_3tier")
        sc_3.writer.ingest_frames(
            [f_3tier],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc_3.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="auto_bin",
                mode="container",
                bounds_xy_m=(bx0, bx1, by0, by1),
                floor_z_m=0.0,
                rim_z_m=0.080,
                wall_peel_m=0.018,
            )
        )
        for q_kwargs in (
            dict(packing_mode="auto", allow_stable_stacking=True),
            dict(packing_mode="balanced", allow_tight_fallback=True, allow_stable_stacking=True),
        ):
            res_3 = sc_3.queries.propose_drop_slots(
                "auto_bin",
                item=(0.044, 0.044),
                spec=DropSlotQueryParams(
                    max_slots=6,
                    max_stack_height_m=0.14,
                    **q_kwargs,
                ),
            )
            assert res_3.status == "ok", res_3
            tiers = [s["slot_tier"] for s in res_3.slots]
            assert "bare_surface" in tiers, f"Missing Tier 1 bare_surface in {tiers}"
            assert "tight_bare_fallback" in tiers, f"Missing Tier 2 tight_bare_fallback in {tiers}"
            assert "stacked_fallback" in tiers, f"Missing Tier 3 stacked_fallback in {tiers}"
            rank_map = {"bare_surface": 0, "tight_bare_fallback": 1, "stacked_fallback": 2}
            tier_ranks = [rank_map[t] for t in tiers]
            assert tier_ranks == sorted(tier_ranks), f"Non-monotonic tier ordering: {tiers}"
            for s in res_3.slots:
                assert bool(s["is_stacked"]) == (s["slot_tier"] == "stacked_fallback")
            assert res_3.metrics["allow_tight_fallback"] is True
            assert res_3.metrics["bare_surface_slot_count"] >= 1
            assert res_3.metrics["tight_bare_fallback_slot_count"] >= 1
            assert res_3.metrics["stacked_fallback_slot_count"] >= 1

        # (c) Tight-only container: register on empty bin, then fill leaving 3.8 x 4.2 cm pocket -> balanced='full', auto='ok' (tight_bare_fallback)
        f_empty_bin, _ = _render_scene_boxes_and_obbs(
            "overhead",
            cam_pos=(0.22, 0.0, 0.78),
            target=(0.22, 0.0, 0.02),
            boxes=[*walls],
            observation_ns=2_500_000,
        )
        sc_t = client.open_scene("v46_wd0_tight_only")
        sc_t.writer.ingest_frames(
            [f_empty_bin],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc_t.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="tight_only_bin",
                mode="container",
                bounds_xy_m=(bx0, bx1, by0, by1),
                floor_z_m=0.0,
                rim_z_m=0.080,
                wall_peel_m=0.018,
            )
        )
        sc_t.writer.ingest_frames(
            [f_tight_only],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        res_bal = sc_t.queries.propose_drop_slots(
            "tight_only_bin",
            item=(0.044, 0.044),
            spec=DropSlotQueryParams(packing_mode="balanced"),
        )
        assert res_bal.status == "full", res_bal
        res_auto = sc_t.queries.propose_drop_slots(
            "tight_only_bin",
            item=(0.044, 0.044),
            spec=DropSlotQueryParams(packing_mode="auto"),
        )
        assert res_auto.status == "ok", res_auto
        assert res_auto.best_slot is not None
        assert res_auto.best_slot["slot_tier"] == "tight_bare_fallback"
        assert res_auto.best_slot["is_stacked"] is False
    finally:
        client.close()


def test_v46_es_ag4_receptacle_hole_closing_bounds_union_expand_and_polygon_pad_xy() -> None:
    """es-ag4: binary_fill_holes, bounds union, monotonic expand_footprint, and verify_relocation polygon pad_xy."""
    plate = ((0.14, 0.34, -0.10, 0.10, 0.0, 0.008), (225, 228, 232), "plate")
    center_cup = ((0.21, 0.27, -0.03, 0.03, 0.008, 0.068), (210, 65, 55), "cup")
    f_occ, m_occ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.04, 0.72),
        target=(0.24, 0.0, 0.01),
        boxes=[plate, center_cup],
        observation_ns=1_000_000,
    )
    # Empty plate before placement, then item placed 8 mm outside a slightly-inset plate polygon edge, then far decoy
    f_empty, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.04, 0.72),
        target=(0.24, 0.0, 0.01),
        boxes=[plate],
        observation_ns=2_000_000,
    )
    edge_item = ((0.308, 0.344, -0.020, 0.020, 0.008, 0.052), (55, 195, 80), "edge_item")
    f_edge_placed, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.04, 0.72),
        target=(0.24, 0.0, 0.01),
        boxes=[plate, edge_item],
        observation_ns=3_000_000,
    )
    far_decoy = ((0.360, 0.400, -0.020, 0.020, 0.0, 0.048), (220, 140, 45), "far_decoy")
    f_far_decoy, _ = _render_scene_boxes_and_obbs(
        "overhead",
        cam_pos=(0.24, -0.04, 0.72),
        target=(0.24, 0.0, 0.01),
        boxes=[plate, far_decoy],
        observation_ns=4_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        # (a) Hole-closing on frame-0 object-occluded plate mask
        sc_h = client.open_scene("v46_ag4_holes")
        sc_h.writer.ingest_frames(
            [f_occ],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        # m_occ["plate"] has a central hole carved out by `cup`!
        reg_h = sc_h.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="occluded_plate", mode="surface", camera_id="overhead"),
            mask_bool_hw=m_occ["plate"],
        )
        rec_h = reg_h.receptacle
        assert rec_h["metrics"]["holes_filled_pixels"] > 0, rec_h["metrics"]
        ob_h = rec_h["outer_bounds_xy_m"]
        assert ob_h[0] <= 0.155 and ob_h[1] >= 0.325, ob_h
        assert abs(float(rec_h["floor_z_m"]) - 0.008) <= 0.006, rec_h

        # (b) Occluded half-polygon + explicit center_world_xyz_m & half_extents_xy_m -> bounds unioned!
        clipped_left_poly = ((0.14, -0.10), (0.24, -0.10), (0.24, 0.10), (0.14, 0.10))
        reg_u = sc_h.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="unioned_plate",
                mode="surface",
                polygon_xy_m=clipped_left_poly,
                center_world_xyz_m=(0.24, 0.0, 0.008),
                half_extents_xy_m=(0.10, 0.10),
                union_with_bounds=True,
            )
        )
        rec_u = reg_u.receptacle
        assert rec_u["metrics"]["bounds_unioned"] is True, rec_u["metrics"]
        ob_u = rec_u["outer_bounds_xy_m"]
        assert ob_u[0] <= 0.141 and ob_u[1] >= 0.339, ob_u
        assert ob_u[2] <= -0.099 and ob_u[3] >= 0.099, ob_u

        # (c) Monotonic re-registration (`expand_footprint=True`) unions left & right observations without shrinking
        right_half_poly = ((0.22, -0.10), (0.34, -0.10), (0.34, 0.10), (0.22, 0.10))
        sc_h.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="mono_plate", mode="surface", polygon_xy_m=right_half_poly, floor_z_m=0.008)
        )
        reg_exp = sc_h.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="mono_plate",
                mode="surface",
                polygon_xy_m=clipped_left_poly,
                floor_z_m=0.008,
                expand_footprint=True,
            )
        )
        rec_e = reg_exp.receptacle
        assert rec_e["metrics"]["footprint_expanded"] is True, rec_e["metrics"]
        ob_e = rec_e["outer_bounds_xy_m"]
        assert ob_e[0] <= 0.141 and ob_e[1] >= 0.339, ob_e

        # (d) verify_relocation consistent `pad_xy` on interior_polygon_xy_m vs rejecting far decoy
        sc_v = client.open_scene("v46_ag4_verify_pad")
        r_b = sc_v.writer.ingest_frames(
            [f_empty],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        c_before = r_b.cursor
        # Slightly-inset polygon ending at x=0.318 (item center at x=0.326 is 8 mm past edge, within pad_xy=15 mm!)
        inset_plate_poly = ((0.16, -0.08), (0.318, -0.08), (0.318, 0.08), (0.16, 0.08))
        sc_v.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="inset_plate",
                mode="surface",
                polygon_xy_m=inset_plate_poly,
                floor_z_m=0.008,
                rim_z_m=0.008,
                support_plane_z_m=0.0,
            )
        )
        r_edge = sc_v.writer.ingest_frames(
            [f_edge_placed],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ver_edge = sc_v.queries.verify(
            RelocationCheck(entity_id="edge_item", region_id="inset_plate", before_cursor=c_before),
            at_cursor=r_edge.cursor,
        )
        assert ver_edge.status == "verified" and ver_edge.passed is True, f"Item within 8 mm of inset polygon must verify: {ver_edge}"
        assert ver_edge.metrics["has_interior_polygon"] is True

        # Decoy placed 6 cm outside polygon (x=0.38) MUST still fail (`not_present`)!
        r_far = sc_v.writer.ingest_frames(
            [f_far_decoy],
            config=IngestConfig(enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ver_far = sc_v.queries.verify(
            RelocationCheck(entity_id="far_decoy", region_id="inset_plate", before_cursor=c_before),
            at_cursor=r_far.cursor,
        )
        assert ver_far.status == "not_present" and ver_far.passed is False, f"Far outside decoy must NOT verify: {ver_far}"
    finally:
        client.close()



# --- Consolidated from test_v49_circular_receptacle_union_default.py ---

def _look_at_world_from_camera(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= max(1e-9, float(np.linalg.norm(z_axis)))
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis /= max(1e-9, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(z_axis, x_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = pos
    return T


def _polygon_area_xy(poly: Sequence[Sequence[float]]) -> float:
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _render_plate_scene(
    camera_id: str,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    plate_center: tuple[float, float],
    plate_radius: float,
    plate_z: float = 0.008,
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 260.0,
    fy: float = 260.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    T_wc = _look_at_world_from_camera(cam_pos, target)
    cx_p, cy_p = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx_p], [0.0, fy, cy_p], [0.0, 0.0, 1.0]], dtype=np.float64)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    d_cam = np.stack([(us - cx_p) / fx, (vs - cy_p) / fy, np.ones_like(us)], axis=-1)
    d_w = d_cam @ T_wc[:3, :3].T
    o_w = T_wc[:3, 3]

    t_best = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    hit_id = np.full((height, width), -1, dtype=np.int32)
    labels: list[str] = ["plate"]

    dz = d_w[..., 2]
    down = dz < -1e-6
    t_fl = np.where(down, (0.0 - o_w[2]) / np.where(down, dz, -1.0), np.inf)
    fl_hit = down & (t_fl > 0.04) & (t_fl < t_best)
    t_best = np.where(fl_hit, t_fl, t_best)
    rgb[fl_hit] = (176, 172, 166)

    # Circular flat plate disk at z = plate_z
    t_pl = np.where(down, (float(plate_z) - o_w[2]) / np.where(down, dz, -1.0), np.inf)
    px = o_w[0] + t_pl * d_w[..., 0] - float(plate_center[0])
    py = o_w[1] + t_pl * d_w[..., 1] - float(plate_center[1])
    pl_hit = down & (t_pl > 0.04) & (t_pl < t_best) & ((px * px + py * py) <= float(plate_radius) ** 2)
    t_best = np.where(pl_hit, t_pl, t_best)
    rgb[pl_hit] = (238, 240, 244)
    hit_id[pl_hit] = 0

    for (x0, x1, y0, y1, z0, z1), color, lbl in boxes:
        lid = len(labels)
        labels.append(lbl)
        tmin = np.full((height, width), -np.inf, dtype=np.float64)
        tmax = np.full((height, width), np.inf, dtype=np.float64)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = d_w[..., ax]
            safe_d = np.where(np.abs(d_ax) > 1e-12, d_ax, 1e-12)
            t0 = (b0 - o_w[ax]) / safe_d
            t1 = (b1 - o_w[ax]) / safe_d
            tmin = np.maximum(tmin, np.minimum(t0, t1))
            tmax = np.minimum(tmax, np.maximum(t0, t1))
        ok = (tmax >= np.maximum(tmin, 0.04)) & (tmin < t_best)
        t_best = np.where(ok, np.maximum(tmin, 0.04), t_best)
        rgb[ok] = color
        hit_id[ok] = lid

    depth_m = np.where(np.isfinite(t_best), t_best, 0.0).astype(np.float32)
    masks = {lbl: (hit_id == idx) for idx, lbl in enumerate(labels)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        min_depth_m=0.03,
        max_depth_m=2.5,
        mount="head",
        observation_ns=int(observation_ns),
    )
    return frame, masks


def test_v49_es_1wp_circular_mask_and_polygon_default_no_square_inflation() -> None:
    """es-1wp (P1): default union_with_bounds=False preserves circular hull & rejects corner SFC; opt-in True unions."""
    cx, cy, r = 0.24, 0.0, 0.12
    circle_area = math.pi * r * r
    corner_pt = (cx + 0.88 * r, cy + 0.88 * r)  # radial distance = 1.244*r -> strictly outside circle, inside AABB!
    inside_pt = (cx + 0.40 * r, cy - 0.10 * r)

    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        sc = client.open_scene("v49_1wp_circle")
        f_empty, m_empty = _render_plate_scene(
            "overhead",
            cam_pos=(cx, cy - 0.02, 0.62),
            target=(cx, cy, 0.008),
            plate_center=(cx, cy),
            plate_radius=r,
            observation_ns=1_000_000,
        )
        r0 = sc.writer.ingest_frames(
            [f_empty],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        before_cur = r0.cursor

        # 1. Circular mask + circumscribing AABB bounds using DEFAULT union_with_bounds=False
        reg_def = sc.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="circular_plate",
                mode="surface",
                camera_id="overhead",
                center_world_xyz_m=(cx, cy, 0.008),
                half_extents_xy_m=(r, r),
            ),
            mask_bool_hw=m_empty["plate"],
        )
        rec_def = reg_def.receptacle
        assert rec_def["metrics"]["bounds_unioned"] is False, rec_def["metrics"]
        poly_def = rec_def["outer_polygon_xy_m"]
        assert poly_def is not None and len(poly_def) >= 8, poly_def
        ratio_def = _polygon_area_xy(poly_def) / circle_area
        assert 0.85 <= ratio_def <= 1.08, f"Expected circular hull ratio <=1.08, got {ratio_def:.4f}"

        # Circumscribing corner point (cx + 0.88*r, cy + 0.88*r) MUST be strictly outside circular hull!
        in_corner, dist_corner = _points_in_polygon_and_edge_dist(
            np.array([[corner_pt[0], corner_pt[1]], [inside_pt[0], inside_pt[1]]], dtype=np.float64),
            poly_def,
        )
        assert bool(in_corner[0]) is False and float(dist_corner[0]) >= 0.020, (in_corner, dist_corner)
        assert bool(in_corner[1]) is True, (in_corner, dist_corner)

        # 2. Item sitting on the tabletop at the circumscribing corner MUST NOT verify (zero SFC!)
        corner_item = (
            (corner_pt[0] - 0.014, corner_pt[0] + 0.014, corner_pt[1] - 0.014, corner_pt[1] + 0.014, 0.0, 0.036),
            (225, 85, 55),
            "corner_item",
        )
        f_corner, _ = _render_plate_scene(
            "overhead",
            cam_pos=(cx, cy - 0.02, 0.62),
            target=(cx, cy, 0.008),
            plate_center=(cx, cy),
            plate_radius=r,
            boxes=[corner_item],
            observation_ns=2_000_000,
        )
        r_corner = sc.writer.ingest_frames(
            [f_corner],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        v_corner = sc.queries.verify(
            RelocationCheck(entity_id="tomato", region_id="circular_plate", before_cursor=before_cur),
            at_cursor=r_corner.cursor,
        )
        assert v_corner.status == "not_present" and v_corner.passed is False, f"Phantom square-corner SFC triggered: {v_corner}"

        # 3. Item resting inside the circular plate DOES verify cleanly
        inside_item = (
            (inside_pt[0] - 0.016, inside_pt[0] + 0.016, inside_pt[1] - 0.016, inside_pt[1] + 0.016, 0.008, 0.044),
            (225, 85, 55),
            "inside_item",
        )
        f_inside, _ = _render_plate_scene(
            "overhead",
            cam_pos=(cx, cy - 0.02, 0.62),
            target=(cx, cy, 0.008),
            plate_center=(cx, cy),
            plate_radius=r,
            boxes=[inside_item],
            observation_ns=3_000_000,
        )
        r_inside = sc.writer.ingest_frames(
            [f_inside],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        v_inside = sc.queries.verify(
            RelocationCheck(entity_id="tomato", region_id="circular_plate", before_cursor=before_cur),
            at_cursor=r_inside.cursor,
        )
        assert v_inside.status == "verified" and v_inside.passed is True, v_inside

        # 4. Circular explicit `polygon_xy_m` + circumscribing `bounds_xy_m` with default union_with_bounds=False
        circ_poly = tuple(
            (cx + r * math.cos(2.0 * math.pi * k / 24.0), cy + r * math.sin(2.0 * math.pi * k / 24.0))
            for k in range(24)
        )
        reg_poly = sc.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="circular_poly_plate",
                mode="surface",
                polygon_xy_m=circ_poly,
                bounds_xy_m=(cx - r, cx + r, cy - r, cy + r),
                floor_z_m=0.008,
            )
        ).receptacle
        assert reg_poly["metrics"]["bounds_unioned"] is False
        assert _polygon_area_xy(reg_poly["outer_polygon_xy_m"]) / circle_area <= 1.02
        in_c2, _ = _points_in_polygon_and_edge_dist(
            np.array([[corner_pt[0], corner_pt[1]]], dtype=np.float64),
            reg_poly["outer_polygon_xy_m"],
        )
        assert bool(in_c2[0]) is False

        # 5. Explicit opt-in `union_with_bounds=True` still preserves rectangular union behavior!
        reg_opt = sc.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="rect_opt_in_tray",
                mode="surface",
                polygon_xy_m=circ_poly,
                bounds_xy_m=(cx - r, cx + r, cy - r, cy + r),
                floor_z_m=0.008,
                union_with_bounds=True,
            )
        ).receptacle
        assert reg_opt["metrics"]["bounds_unioned"] is True
        ratio_opt = _polygon_area_xy(reg_opt["outer_polygon_xy_m"]) / circle_area
        assert ratio_opt >= 1.24, f"Expected rectangular union ratio ~1.273, got {ratio_opt:.4f}"
        in_c3, _ = _points_in_polygon_and_edge_dist(
            np.array([[corner_pt[0], corner_pt[1]]], dtype=np.float64),
            reg_opt["outer_polygon_xy_m"],
        )
        assert bool(in_c3[0]) is True
    finally:
        client.close()



# --- Consolidated from test_v410_sparse_stereo_receptacle_parallax_and_swept_goal.py ---

def _v410_sparse_stereo_look_at_world_from_camera(
    cam_pos: Sequence[float],
    target: Sequence[float],
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= max(1e-9, float(np.linalg.norm(z_axis)))
    up = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis /= max(1e-9, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(z_axis, x_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = pos
    return T


def _v410_sparse_stereo_polygon_area_xy(poly: Sequence[Sequence[float]]) -> float:
    pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _v410_sparse_stereo_render_scene(
    camera_id: str,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    floor_z: float = 0.0,
    floor_bounds_xy: tuple[float, float, float, float] | None = None,
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int], str]] = (),
    disks: Sequence[tuple[tuple[float, float], float, float, tuple[int, int, int], str]] = (),
    width: int = 200,
    height: int = 160,
    fx: float = 250.0,
    fy: float = 250.0,
    mount: str = "head",
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray], np.ndarray]:
    """Ray-cast tabletop, AABBs, and horizontal circular disks; return `(frame, masks, world_pts_hw3)`."""
    T_wc = _v410_sparse_stereo_look_at_world_from_camera(cam_pos, target)
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    d_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
    d_w = d_cam @ T_wc[:3, :3].T
    o_w = T_wc[:3, 3]

    t_best = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    hit_id = np.full((height, width), -1, dtype=np.int32)
    labels: list[str] = []

    dz = d_w[..., 2]
    down = dz < -1e-6
    t_fl = np.where(down, (float(floor_z) - o_w[2]) / np.where(down, dz, -1.0), np.inf)
    fl_hit = down & (t_fl > 0.04) & (t_fl < t_best)
    if floor_bounds_xy is not None:
        fx0, fx1, fy0, fy1 = floor_bounds_xy
        px_f = o_w[0] + t_fl * d_w[..., 0]
        py_f = o_w[1] + t_fl * d_w[..., 1]
        fl_hit &= (px_f >= fx0) & (px_f <= fx1) & (py_f >= fy0) & (py_f <= fy1)
    t_best = np.where(fl_hit, t_fl, t_best)
    rgb[fl_hit] = (178, 174, 168)

    for (dcx, dcy), dr, dz_m, color, lbl in disks:
        lid = len(labels)
        labels.append(lbl)
        t_d = np.where(down, (float(dz_m) - o_w[2]) / np.where(down, dz, -1.0), np.inf)
        px = o_w[0] + t_d * d_w[..., 0] - float(dcx)
        py = o_w[1] + t_d * d_w[..., 1] - float(dcy)
        ok_d = down & (t_d > 0.04) & (t_d < t_best) & ((px * px + py * py) <= float(dr) ** 2)
        t_best = np.where(ok_d, t_d, t_best)
        rgb[ok_d] = color
        hit_id[ok_d] = lid

    for (x0, x1, y0, y1, z0, z1), color, lbl in boxes:
        lid = len(labels)
        labels.append(lbl)
        tmin = np.full((height, width), -np.inf, dtype=np.float64)
        tmax = np.full((height, width), np.inf, dtype=np.float64)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = d_w[..., ax]
            safe_d = np.where(np.abs(d_ax) > 1e-12, d_ax, 1e-12)
            t0 = (b0 - o_w[ax]) / safe_d
            t1 = (b1 - o_w[ax]) / safe_d
            tmin = np.maximum(tmin, np.minimum(t0, t1))
            tmax = np.minimum(tmax, np.maximum(t0, t1))
        ok = (tmax >= np.maximum(tmin, 0.04)) & (tmin < t_best)
        t_best = np.where(ok, np.maximum(tmin, 0.04), t_best)
        rgb[ok] = color
        hit_id[ok] = lid

    depth_m = np.where(np.isfinite(t_best), t_best, 0.0).astype(np.float32)
    world_pts = o_w[None, None, :] + np.where(np.isfinite(t_best), t_best, 0.0)[..., None] * d_w
    masks = {lbl: (hit_id == idx) for idx, lbl in enumerate(labels)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        min_depth_m=0.03,
        max_depth_m=3.0,
        mount=mount,
        observation_ns=int(observation_ns),
    )
    return frame, masks, world_pts


def test_v410_es_4b8_sparse_stereo_partial_hull_fusion_circular_and_recessed_cavity() -> None:
    """es-4b8 (P1): sparse-stereo partial-wall depth preserves box/plate opening & recessed containers keep cavity height."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    try:
        # (a) 20 x 14 cm open box on z=0.765 tabletop with rim z=0.845; sparse stereo has depth ONLY on left 4.5 cm wall!
        bx0, bx1, by0, by1 = -0.26, -0.06, -0.07, 0.07
        z_sup, z_rim = 0.765, 0.845
        wt = 0.014
        box_walls = [
            ((bx0, bx0 + wt, by0, by1, z_sup, z_rim), (165, 130, 90), "w_left"),
            ((bx1 - wt, bx1, by0, by1, z_sup, z_rim), (165, 130, 90), "w_right"),
            ((bx0 + wt, bx1 - wt, by0, by0 + wt, z_sup, z_rim), (165, 130, 90), "w_front"),
            ((bx0 + wt, bx1 - wt, by1 - wt, by1, z_sup, z_rim), (165, 130, 90), "w_back"),
        ]
        f_full, m_full, wpts = _v410_sparse_stereo_render_scene(
            "head",
            cam_pos=(-0.16, -0.28, 1.38),
            target=(-0.16, 0.0, 0.80),
            floor_z=z_sup,
            boxes=box_walls,
            observation_ns=1_000_000,
        )
        # Full 2D segmentation mask of the box (including dark interior via hole closing)
        m_box = m_full["w_left"] | m_full["w_right"] | m_full["w_front"] | m_full["w_back"]
        from scipy import ndimage

        m_box = ndimage.binary_fill_holes(m_box)
        # Simulate sparse-stereo dropout: ONLY left 4.5 cm sliver (`x <= bx0 + 0.045`) has triangulated depth!
        sparse_depth = f_full.depth_m.copy()
        drop_mask = m_box & (wpts[..., 0] > (bx0 + 0.045))
        sparse_depth[drop_mask] = 0.0
        f_sparse = CalibratedRGBDFrame(
            camera_id=f_full.camera_id,
            rgb_u8=f_full.rgb_u8,
            depth_m=sparse_depth,
            intrinsics_3x3=f_full.intrinsics_3x3,
            world_from_camera_4x4=f_full.world_from_camera_4x4,
            min_depth_m=0.03,
            max_depth_m=3.0,
            mount="head",
            observation_ns=1_000_000,
        )
        sc = client.open_scene("v410_4b8_sparse_box")
        sc.writer.ingest_frames(
            [f_sparse],
            config=IngestConfig(stride=1, enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(z_sup),
        )
        reg = sc.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="dest_box",
                mode="container",
                camera_id="head",
                rim_z_m=z_rim,
                support_plane_z_m=z_sup,
            ),
            mask_bool_hw=m_box,
        )
        rec = reg.receptacle
        ob = rec["outer_bounds_xy_m"]
        assert (ob[1] - ob[0]) >= 0.16, f"Box collapsed in X to {ob[1] - ob[0]:.3f} m: {rec}"
        assert (ob[3] - ob[2]) >= 0.11, f"Box collapsed in Y to {ob[3] - ob[2]:.3f} m: {rec}"
        assert rec["metrics"]["partial_3d_coverage"] is True, rec["metrics"]
        assert rec["metrics"]["mask_projection_fused"] is True, rec["metrics"]
        assert rec["metrics"]["fabricated_depth"] is False, rec["metrics"]
        assert rec["metrics"]["reobservation_hint"] is not None, rec["metrics"]
        assert rec["cavity_height_m"] >= 0.06, rec

        # Empty sparse-stereo box must NOT falsely report `full` in propose_drop_slots!
        slots_sparse = sc.queries.propose_drop_slots("dest_box", item=(0.05, 0.05))
        assert slots_sparse.status != "full", f"Empty 20x14cm box falsely reported full: {slots_sparse}"

        # (b) Sparse-stereo circular plate with 75% depth dropout preserves circularity (NO square inflation!)
        cx_p, cy_p, rad_p = 0.22, 0.0, 0.12
        f_pl, m_pl, wp_pl = _v410_sparse_stereo_render_scene(
            "head",
            cam_pos=(cx_p, cy_p - 0.02, 0.62),
            target=(cx_p, cy_p, 0.008),
            floor_z=0.0,
            disks=[((cx_p, cy_p), rad_p, 0.008, (238, 240, 244), "plate")],
            observation_ns=2_000_000,
        )
        sp_pl_depth = f_pl.depth_m.copy()
        sp_pl_depth[m_pl["plate"] & (wp_pl[..., 0] > cx_p - 0.04)] = 0.0
        f_pl_sp = CalibratedRGBDFrame(
            camera_id="head",
            rgb_u8=f_pl.rgb_u8,
            depth_m=sp_pl_depth,
            intrinsics_3x3=f_pl.intrinsics_3x3,
            world_from_camera_4x4=f_pl.world_from_camera_4x4,
            min_depth_m=0.03,
            max_depth_m=3.0,
            mount="head",
            observation_ns=2_000_000,
        )
        sc_pl = client.open_scene("v410_4b8_sparse_circle")
        sc_pl.writer.ingest_frames(
            [f_pl_sp],
            config=IngestConfig(stride=1, enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        rec_pl = sc_pl.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="sparse_plate",
                mode="surface",
                camera_id="head",
                center_world_xyz_m=(cx_p, cy_p, 0.008),
                half_extents_xy_m=(rad_p, rad_p),
                floor_z_m=0.008,
            ),
            mask_bool_hw=m_pl["plate"],
        ).receptacle
        assert rec_pl["metrics"]["partial_3d_coverage"] is True
        assert rec_pl["metrics"]["mask_projection_fused"] is True
        assert rec_pl["metrics"]["bounds_unioned"] is False
        area_ratio = _v410_sparse_stereo_polygon_area_xy(rec_pl["outer_polygon_xy_m"]) / (math.pi * rad_p * rad_p)
        assert 0.88 <= area_ratio <= 1.08, f"Sparse circular plate lost circularity: ratio={area_ratio:.4f}"

        # (c) Floor-recessed container (`floor_z_m < support_plane_z_m`) preserves non-zero cavity height!
        # Dustbin beside tabletop (tabletop z=0.765 for x<0.05; dustbin interior recessed down to z=0.48!)
        dx0, dx1, dy0, dy1 = 0.12, 0.34, -0.11, 0.11
        z_tab, z_bin_fl = 0.765, 0.48
        bin_boxes = [
            ((dx0, dx1, dy0, dy1, z_bin_fl - 0.02, z_bin_fl), (45, 45, 50), "bin_floor"),
            ((dx0, dx0 + 0.016, dy0, dy1, z_bin_fl, z_tab), (50, 50, 55), "bw0"),
            ((dx1 - 0.016, dx1, dy0, dy1, z_bin_fl, z_tab), (50, 50, 55), "bw1"),
            ((dx0 + 0.016, dx1 - 0.016, dy0, dy0 + 0.016, z_bin_fl, z_tab), (50, 50, 55), "bw2"),
            ((dx0 + 0.016, dx1 - 0.016, dy1 - 0.016, dy1, z_bin_fl, z_tab), (50, 50, 55), "bw3"),
        ]
        f_bin, m_bin, _ = _v410_sparse_stereo_render_scene(
            "head",
            cam_pos=(0.23, -0.10, 1.38),
            target=(0.23, 0.0, 0.65),
            floor_z=z_tab,
            floor_bounds_xy=(-0.60, 0.08, -0.50, 0.50),
            boxes=bin_boxes,
            observation_ns=3_000_000,
        )
        m_dustbin = m_bin["bin_floor"] | m_bin["bw0"] | m_bin["bw1"] | m_bin["bw2"] | m_bin["bw3"]
        sc_bin = client.open_scene("v410_4b8_recessed_dustbin")
        sc_bin.writer.ingest_frames(
            [f_bin],
            config=IngestConfig(stride=1, enable_entity_graph=False),
            plane_hint=PlaneHint.horizontal(z_tab),
        )

        # (c1) Mask-inferred recessed dustbin (no explicit floor_z_m!)
        rec_bin_m = sc_bin.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="dustbin_mask",
                mode="container",
                camera_id="head",
                support_plane_z_m=z_tab,
            ),
            mask_bool_hw=m_dustbin,
        ).receptacle
        assert rec_bin_m["floor_z_m"] < z_tab - 0.15, rec_bin_m
        assert rec_bin_m["rim_z_m"] >= z_tab - 0.02, rec_bin_m
        assert rec_bin_m["cavity_height_m"] >= 0.22, rec_bin_m
        assert rec_bin_m["metrics"]["recessed_container"] is True

        # (c2) Explicit bounds + recessed floor_z_m < support_plane_z_m (without rim_z_m)
        rec_bin_b = sc_bin.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="dustbin_bounds",
                mode="container",
                bounds_xy_m=(dx0, dx1, dy0, dy1),
                floor_z_m=z_bin_fl,
                support_plane_z_m=z_tab,
            )
        ).receptacle
        assert abs(rec_bin_b["floor_z_m"] - z_bin_fl) <= 0.01, rec_bin_b
        assert rec_bin_b["rim_z_m"] >= z_tab - 0.01, rec_bin_b
        assert rec_bin_b["cavity_height_m"] >= 0.25, rec_bin_b
    finally:
        client.close()



# --- Consolidated from test_v4112_minkowski_drop_slot_footprint.py ---

def _v4112_minkowski_drop_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, c
    return T


def _render_boxes(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    width: int = 240,
    height: int = 200,
    fx: float = 300.0,
    fy: float = 300.0,
    observation_ns: int = 1_000_000,
) -> CalibratedRGBDFrame:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v4112_minkowski_drop_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (0.0 - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (185, 185, 188), dtype=np.uint8)
    for (x0, x1, y0, y1, z0, z1), col in boxes:
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        t1 = (bmin - ori) * inv_d
        t2 = (bmax - ori) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        hit = (tmax >= np.maximum(tmin, 0.03)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = col

    depth_m = np.where(np.isfinite(t_best) & (t_best <= 4.0), t_best, 0.0).reshape(height, width).astype(np.float32)
    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb.reshape(height, width, 3),
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        sensor_clock_id="sim",
        observation_ns=observation_ns,
    )


def _walled_box(x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.014, rim_z: float = 0.09) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    col = (145, 110, 75)
    return [
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), col),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), col),
        ((x0, x0 + wall_t, y0 + wall_t, y1 - wall_t, 0.0, rim_z), col),
        ((x1 - wall_t, x1, y0 + wall_t, y1 - wall_t, 0.0, rim_z), col),
    ]


def _verify_all_corners_inside_box(
    drop_xy: tuple[float, float],
    dx: float,
    dy: float,
    yaw: float,
    bounds: tuple[float, float, float, float],
    *,
    tol: float = 1e-4,
) -> None:
    x0, x1, y0, y1 = bounds
    hx, hy = 0.5 * dx, 0.5 * dy
    c, s = math.cos(yaw), math.sin(yaw)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            px = drop_xy[0] + sx * hx * c - sy * hy * s
            py = drop_xy[1] + sx * hx * s + sy * hy * c
            assert x0 - tol <= px <= x1 + tol, f"X overhang: corner {px:.5f} outside [{x0:.5f}, {x1:.5f}]"
            assert y0 - tol <= py <= y1 + tol, f"Y overhang: corner {py:.5f} outside [{y0:.5f}, {y1:.5f}]"


def test_v4112_es_y92_elongated_item_minkowski_wall_clearance_and_optimal_yaw() -> None:
    """Reproduces RoboDojo 16.2x5.6 cm item in 16.8x16.8 cm container: zero wall overhang across balanced/tight/auto + optimal yaw."""
    # Exact 16.8 x 16.8 cm interior cavity: in_x in [0.000, 0.168], in_y in [0.000, 0.168]
    wall_t = 0.016
    bx0, bx1, by0, by1 = -wall_t, 0.168 + wall_t, -wall_t, 0.168 + wall_t
    walls = _walled_box(bx0, bx1, by0, by1, wall_t=wall_t, rim_z=0.09)
    in_bounds = (0.0, 0.168, 0.0, 0.168)

    f_empty = _render_boxes("overhead", cam_pos=(0.084, 0.084, 0.65), target=(0.084, 0.084, 0.02), boxes=walls, observation_ns=1_000_000)
    # Obstacle occupying left strip x in [0.002, 0.056] -> only yaw=pi/2 (long axis along Y) fits on right!
    obs_left = ((0.002, 0.056, 0.004, 0.164, 0.0, 0.055), (60, 150, 190))
    f_left_occ = _render_boxes("overhead", cam_pos=(0.084, 0.084, 0.65), target=(0.084, 0.084, 0.02), boxes=[*walls, obs_left], observation_ns=2_000_000)
    # Obstacle occupying bottom strip y in [0.002, 0.056] -> only yaw=0 (long axis along X) fits on top!
    obs_bot = ((0.004, 0.164, 0.002, 0.056, 0.0, 0.055), (190, 80, 60))
    f_bot_occ = _render_boxes("overhead", cam_pos=(0.084, 0.084, 0.65), target=(0.084, 0.084, 0.02), boxes=[*walls, obs_bot], observation_ns=3_000_000)

    # DropSlotQueryParams round-trip for item_yaw_rad
    qp = DropSlotQueryParams(region_id="box", item_footprint_xy_m=(0.162, 0.056), item_yaw_rad=0.5)
    assert DropSlotQueryParams.from_payload(qp.to_payload()) == qp

    client = SceneClient.in_process(SceneService())
    try:
        sc = client.open_scene("es_y92_robodojo_box")
        sc.writer.ingest_frames(
            [f_empty],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        sc.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="box168",
                mode="container",
                bounds_xy_m=(bx0, bx1, by0, by1),
                floor_z_m=0.0,
                rim_z_m=0.09,
                wall_peel_m=wall_t,
            )
        )

        # 1. Fixed item_yaw_rad=0.0 (16.2 cm along X): EVERY slot in balanced, tight, and auto MUST center X in [0.081, 0.087]!
        for mode in ("balanced", "tight", "auto"):
            res = sc.queries.propose_drop_slots(
                "box168",
                item=(0.162, 0.056),
                spec=DropSlotQueryParams(
                    item_yaw_rad=0.0,
                    packing_mode=mode,
                    max_slots=4,
                ),
            )
            assert res.status == "ok" and len(res.slots) >= 1, (mode, res)
            assert res.metrics["footprint_minkowski_enforced"] is True
            assert res.metrics["footprint_exceeds_receptacle"] is False
            for s in res.slots:
                assert s["footprint_wall_clearance_m"] >= -1e-5, (mode, s)
                assert abs(s["recommended_yaw_rad"] - 0.0) <= 1e-4
                _verify_all_corners_inside_box((s["drop_xyz_m"][0], s["drop_xyz_m"][1]), 0.162, 0.056, 0.0, in_bounds)

        # 2. Fixed item_yaw_rad=pi/2 (16.2 cm along Y): EVERY slot MUST center Y in [0.081, 0.087]!
        res_90 = sc.queries.propose_drop_slots(
            "box168",
            item=(0.162, 0.056),
            spec=DropSlotQueryParams(
                item_yaw_rad=0.5 * math.pi,
                packing_mode="tight",
                max_slots=4,
            ),
        )
        assert res_90.status == "ok"
        for s in res_90.slots:
            assert s["footprint_wall_clearance_m"] >= -1e-5
            _verify_all_corners_inside_box((s["drop_xyz_m"][0], s["drop_xyz_m"][1]), 0.162, 0.056, 0.5 * math.pi, in_bounds)

        # 3. Left obstacle blocks x in [0.002, 0.056]: free yaw MUST pick yaw ≈ pi/2 on the open right strip!
        sc.writer.ingest_frames(
            [f_left_occ],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        res_left = sc.queries.propose_drop_slots(
            "box168",
            item=(0.162, 0.056),
            spec=DropSlotQueryParams(
                packing_mode="auto",
                max_slots=2,
            ),
        )
        assert res_left.status == "ok" and res_left.best_slot is not None, res_left
        bs_l = res_left.best_slot
        assert abs(math.sin(bs_l["recommended_yaw_rad"])) >= 0.99, bs_l
        assert bs_l["footprint_wall_clearance_m"] >= -1e-5, bs_l
        assert bs_l["drop_xyz_m"][0] >= 0.056 + 0.025, bs_l
        _verify_all_corners_inside_box(
            (bs_l["drop_xyz_m"][0], bs_l["drop_xyz_m"][1]), 0.162, 0.056, bs_l["recommended_yaw_rad"], in_bounds
        )
        # Fixed yaw=0.0 on the SAME left-blocked box MUST fail closed in balanced (collides with left obstacle!)
        res_left_0 = sc.queries.propose_drop_slots(
            "box168",
            item=(0.162, 0.056),
            spec=DropSlotQueryParams(
                item_yaw_rad=0.0,
                packing_mode="balanced",
            ),
        )
        assert res_left_0.status == "full", res_left_0

        # 4. Bottom obstacle blocks y in [0.002, 0.056]: free yaw MUST pick yaw ≈ 0.0 on the open top strip!
        sc.writer.ingest_frames(
            [f_bot_occ],
            config=IngestConfig(stride=1, enable_entity_graph=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        res_bot = sc.queries.propose_drop_slots(
            "box168",
            item=(0.162, 0.056),
            spec=DropSlotQueryParams(
                packing_mode="auto",
                max_slots=2,
            ),
        )
        assert res_bot.status == "ok" and res_bot.best_slot is not None, res_bot
        bs_b = res_bot.best_slot
        assert abs(math.cos(bs_b["recommended_yaw_rad"])) >= 0.99, bs_b
        assert bs_b["footprint_wall_clearance_m"] >= -1e-5, bs_b
        assert bs_b["drop_xyz_m"][1] >= 0.056 + 0.025, bs_b
        _verify_all_corners_inside_box(
            (bs_b["drop_xyz_m"][0], bs_b["drop_xyz_m"][1]), 0.162, 0.056, bs_b["recommended_yaw_rad"], in_bounds
        )
    finally:
        client.close()


def test_v4112_es_y92_tight_fit_grid_snap_diagonal_only_oversized_and_rotated_polygon() -> None:
    """Verifies grid-quantization-free tight fit, diagonal-only fit, oversized fail-closed, and 30-deg rotated polygon alignment."""
    # 1. Tight 16.4 x 16.4 cm interior box (only +1 mm per side for 16.2 cm object; 8 mm grid pitch!)
    wall_t = 0.016
    bx0, bx1, by0, by1 = -wall_t, 0.164 + wall_t, -wall_t, 0.164 + wall_t
    walls = _walled_box(bx0, bx1, by0, by1, wall_t=wall_t, rim_z=0.09)
    f_box = _render_boxes("overhead", cam_pos=(0.082, 0.082, 0.65), target=(0.082, 0.082, 0.02), boxes=walls, observation_ns=1_000_000)

    # 2. 18 x 8 cm rectangular interior polygon rotated +30 deg in world XY
    rot_ang = math.radians(30.0)
    ca, sa = math.cos(rot_ang), math.sin(rot_ang)
    pcx, pcy = 0.08, 0.08
    local_corners = [(-0.09, -0.04), (0.09, -0.04), (0.09, 0.04), (-0.09, 0.04)]
    rot_poly = tuple((pcx + lx * ca - ly * sa, pcy + lx * sa + ly * ca) for lx, ly in local_corners)
    f_open = _render_boxes("overhead", cam_pos=(0.08, 0.08, 0.65), target=(0.08, 0.08, 0.0), boxes=[], observation_ns=2_000_000)

    svc = SceneService()
    with SceneHTTPServer(svc, host="127.0.0.1", port=0) as srv:
        client = SceneClient.connect(srv.url)
        try:
            # --- Box 16.4 x 16.4 cm tests over live HTTP ---
            sc = client.open_scene("es_y92_tight_and_diag")
            sc.writer.ingest_frames(
                [f_box],
                config=IngestConfig(stride=1, enable_entity_graph=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            sc.writer.upsert_receptacle(
                ReceptacleSpec(
                    receptacle_id="box164",
                    mode="container",
                    bounds_xy_m=(bx0, bx1, by0, by1),
                    floor_z_m=0.0,
                    rim_z_m=0.09,
                    wall_peel_m=wall_t,
                )
            )

            # (a) 16.2 x 5.6 cm fits with +1 mm clearance despite 8 mm grid pitch (no quantization rejection!)
            res_tight = sc.queries.propose_drop_slots(
                "box164",
                item=(0.162, 0.056),
                spec=DropSlotQueryParams(item_yaw_rad=0.0, packing_mode="balanced"),
            )
            assert res_tight.status == "ok", res_tight
            assert res_tight.best_slot is not None
            bs = res_tight.best_slot
            assert bs["footprint_wall_clearance_m"] >= -1e-5
            _verify_all_corners_inside_box((bs["drop_xyz_m"][0], bs["drop_xyz_m"][1]), 0.162, 0.056, 0.0, (0.0, 0.164, 0.0, 0.164))

            # (b) 17.6 x 5.2 cm does NOT fit at yaw=0.0 (17.6 > 16.4), but DOES fit diagonally at 45 deg!
            #     (0.5*(17.6+5.2)*0.7071 = 8.06 cm < 8.20 cm!)
            res_axis_fail = sc.queries.propose_drop_slots(
                "box164",
                item=(0.176, 0.052),
                spec=DropSlotQueryParams(item_yaw_rad=0.0, packing_mode="auto"),
            )
            assert res_axis_fail.status == "full"
            assert res_axis_fail.reason == "item_footprint_exceeds_receptacle_interior"
            assert res_axis_fail.metrics["footprint_exceeds_receptacle"] is True

            res_diag = sc.queries.propose_drop_slots(
                "box164",
                item=(0.176, 0.052),
                spec=DropSlotQueryParams(packing_mode="auto"),
            )
            assert res_diag.status == "ok", res_diag
            assert res_diag.best_slot is not None
            bs_d = res_diag.best_slot
            assert abs(math.sin(2.0 * bs_d["recommended_yaw_rad"])) >= 0.99, bs_d  # ±45 deg!
            assert bs_d["footprint_wall_clearance_m"] >= -1e-5
            _verify_all_corners_inside_box(
                (bs_d["drop_xyz_m"][0], bs_d["drop_xyz_m"][1]), 0.176, 0.052, bs_d["recommended_yaw_rad"], (0.0, 0.164, 0.0, 0.164)
            )

            # (c) 22.0 x 8.0 cm exceeds 16.4 x 16.4 cm at EVERY orientation -> fail closed even in auto + stacking!
            res_over = sc.queries.propose_drop_slots(
                "box164",
                item=(0.220, 0.080),
                spec=DropSlotQueryParams(
                    packing_mode="auto",
                    allow_stable_stacking=True,
                ),
            )
            assert res_over.status == "full"
            assert res_over.reason == "item_footprint_exceeds_receptacle_interior"
            assert res_over.metrics["footprint_exceeds_receptacle"] is True

            # --- 30-deg rotated 18 x 8 cm interior polygon ---
            sc_p = client.open_scene("es_y92_rot_poly")
            sc_p.writer.ingest_frames(
                [f_open],
                config=IngestConfig(stride=1, enable_entity_graph=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            sc_p.writer.upsert_receptacle(
                ReceptacleSpec(
                    receptacle_id="tray30",
                    mode="container",
                    polygon_xy_m=rot_poly,
                    floor_z_m=0.0,
                    rim_z_m=0.06,
                    wall_peel_m=0.0,
                )
            )
            # Fixed yaw=0.0 does NOT fit a 16x5 cm item inside a 30-deg rotated 18x8 cm tray!
            res_p0 = sc_p.queries.propose_drop_slots(
                "tray30",
                item=(0.160, 0.050),
                spec=DropSlotQueryParams(item_yaw_rad=0.0, packing_mode="auto"),
            )
            assert res_p0.status == "full" and res_p0.reason == "item_footprint_exceeds_receptacle_interior"

            # Free yaw discovers the 30-deg polygon principal edge angle!
            res_pfree = sc_p.queries.propose_drop_slots(
                "tray30",
                item=(0.160, 0.050),
                spec=DropSlotQueryParams(packing_mode="auto"),
            )
            assert res_pfree.status == "ok", res_pfree
            assert res_pfree.best_slot is not None
            bs_p = res_pfree.best_slot
            ang_diff = min(abs(bs_p["recommended_yaw_rad"] - rot_ang), math.pi - abs(bs_p["recommended_yaw_rad"] - rot_ang))
            assert ang_diff <= math.radians(2.0), f"Expected ~30 deg yaw, got {math.degrees(bs_p['recommended_yaw_rad']):.2f} deg"
            assert bs_p["footprint_wall_clearance_m"] >= -1e-5
            # Verify all 4 rotated corners lie strictly inside rot_poly
            hx, hy = 0.080, 0.025
            cy_p, sy_p = math.cos(bs_p["recommended_yaw_rad"]), math.sin(bs_p["recommended_yaw_rad"])
            corners = np.array(
                [
                    [bs_p["drop_xyz_m"][0] + sx * hx * cy_p - sy * hy * sy_p, bs_p["drop_xyz_m"][1] + sx * hx * sy_p + sy * hy * cy_p]
                    for sx in (-1.0, 1.0)
                    for sy in (-1.0, 1.0)
                ],
                dtype=np.float64,
            )
            in_p, _ = _points_in_polygon_and_edge_dist(corners, rot_poly)
            assert bool(np.all(in_p)), f"Corners escaped rotated polygon: {corners}"
        finally:
            client.close()



# --- Consolidated from test_v4_phase2_quality.py ---

def _look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    z = t - c
    z /= max(1e-9, float(np.linalg.norm(z)))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(z, up)
    x /= max(1e-9, float(np.linalg.norm(x)))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x
    T[:3, 1] = y
    T[:3, 2] = z
    T[:3, 3] = c
    return T


def _render_opencv(
    camera_id: str,
    *,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    obbs: list[tuple[tuple[float, float, float], tuple[float, float, float], np.ndarray, tuple[int, int, int]]] = (),
    hollow_rims: list[tuple[tuple[float, float, float], float, float, float, tuple[int, int, int]]] = (),
    width: int = 240,
    height: int = 180,
    fx: float = 210.0,
    fy: float = 210.0,
    plane_z: float | None = 0.0,
    plane_rgb: tuple[int, int, int] = (160, 160, 165),
    exclude_mask: np.ndarray | None = None,
) -> tuple[RGBDFrameInput, list[np.ndarray]]:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at_opencv(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    o_w = T[:3, 3]
    n_rays = len(dirs_w)

    best_t = np.full((n_rays,), np.inf, dtype=np.float64)
    best_rgb = np.full((n_rays, 3), plane_rgb, dtype=np.uint8)
    best_owner = np.full((n_rays,), -1, dtype=np.int32)

    def _update(t_hit: np.ndarray, valid: np.ndarray, col: tuple[int, int, int], owner: int) -> None:
        better = valid & (t_hit > 0.03) & (t_hit < best_t) & (t_hit < 5.0)
        if np.any(better):
            best_t[better] = t_hit[better]
            best_rgb[better] = np.asarray(col, dtype=np.uint8)
            best_owner[better] = owner

    if plane_z is not None:
        dz = dirs_w[:, 2]
        ok = np.abs(dz) > 1e-8
        t_p = np.where(ok, (float(plane_z) - o_w[2]) / np.where(ok, dz, 1.0), np.inf)
        _update(t_p, ok & (t_p > 0.03), plane_rgb, -1)

    def _box_hits(o_l: np.ndarray, d_l: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inv_d = np.where(np.abs(d_l) > 1e-12, 1.0 / np.where(np.abs(d_l) > 1e-12, d_l, 1.0), np.inf)
        t0 = (bmin[None, :] - o_l[None, :]) * inv_d
        t1 = (bmax[None, :] - o_l[None, :]) * inv_d
        tmin = np.minimum(t0, t1)
        tmax = np.maximum(t0, t1)
        par = np.abs(d_l) <= 1e-12
        out_p = par & ((o_l[None, :] < bmin[None, :]) | (o_l[None, :] > bmax[None, :]))
        tmin = np.where(par, -np.inf, tmin)
        tmax = np.where(par, np.inf, tmax)
        t_enter = np.max(tmin, axis=1)
        t_exit = np.min(tmax, axis=1)
        hit = (~np.any(out_p, axis=1)) & (t_exit >= np.maximum(t_enter, 0.03))
        t_hit = np.where(t_enter > 0.03, t_enter, t_exit)
        return t_hit, hit

    for idx, ((x0, x1, y0, y1, z0, z1), col) in enumerate(boxes):
        th, h = _box_hits(o_w, dirs_w, np.array([x0, y0, z0], dtype=np.float64), np.array([x1, y1, z1], dtype=np.float64))
        _update(th, h, col, idx)

    for idx, (c_xyz, h_xyz, R_o, col) in enumerate(obbs):
        c = np.asarray(c_xyz, dtype=np.float64)
        hh = np.asarray(h_xyz, dtype=np.float64)
        R = np.asarray(R_o, dtype=np.float64)
        th, h = _box_hits(R.T @ (o_w - c), dirs_w @ R, -hh, hh)
        _update(th, h, col, len(boxes) + idx)

    for idx, (bc_t, r_out, r_in, h_m, col) in enumerate(hollow_rims):
        bc = np.asarray(bc_t, dtype=np.float64)
        z_top = bc[2] + float(h_m)
        z_bot = bc[2]
        oid = len(boxes) + len(obbs) + idx
        dz = dirs_w[:, 2]
        ok_top = np.abs(dz) > 1e-9
        t_top = np.where(ok_top, (z_top - o_w[2]) / np.where(ok_top, dz, 1.0), np.inf)
        pt_top = o_w[None, :] + t_top[:, None] * dirs_w
        r_top = np.hypot(pt_top[:, 0] - bc[0], pt_top[:, 1] - bc[1])
        _update(t_top, ok_top & (t_top > 0.03) & (r_top >= r_in) & (r_top <= r_out), col, oid)
        oc_xy = o_w[:2] - bc[:2]
        d_xy = dirs_w[:, :2]
        A = d_xy[:, 0] ** 2 + d_xy[:, 1] ** 2
        B = 2.0 * (d_xy[:, 0] * oc_xy[0] + d_xy[:, 1] * oc_xy[1])
        for rr in (r_out, r_in):
            C = float(oc_xy[0] ** 2 + oc_xy[1] ** 2) - float(rr) ** 2
            disc = B * B - 4.0 * A * C
            ok = (disc >= 0.0) & (A > 1e-12)
            sq = np.sqrt(np.maximum(disc, 0.0))
            for sgn in (-1.0, 1.0):
                tc = np.where(ok, (-B + sgn * sq) / np.where(ok, 2.0 * A, 1.0), np.inf)
                zh = o_w[2] + tc * dirs_w[:, 2]
                _update(tc, ok & (tc > 0.03) & (zh >= z_bot) & (zh <= z_top), col, oid)

    depth_hw = np.where(np.isfinite(best_t), best_t, 0.0).reshape(height, width).astype(np.float32)
    rgb_hw = best_rgb.reshape(height, width, 3)
    owner_hw = best_owner.reshape(height, width)
    n_objs = len(boxes) + len(obbs) + len(hollow_rims)
    masks = [(owner_hw == i) for i in range(n_objs)]
    frame = RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=rgb_hw,
        depth_m=depth_hw,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        exclude_mask=exclude_mask,
    )
    return frame, masks


def test_wave2_relocation_dark_tray_hollow_rim_and_cross_id() -> None:
    """Wave 2-3: relocation verifies under dark-tray shadow & hollow rim, rejects empty/foreign, reports cross-ID."""
    # 1. Bright orange block moved onto dark shadowed tray (large Lab L drop, consistent chroma)
    blk_bright = ((-0.14, -0.08, -0.03, 0.03, 0.0, 0.06), (225, 130, 45))
    blk_shadow = ((0.09, 0.15, -0.03, 0.03, 0.0, 0.06), (120, 68, 22))
    # Hollow blue rim moved to (0.0, 0.14, 0.05) — center pixel sees empty tabletop at z=0!
    rim_init = ((0.0, -0.14, 0.0), 0.042, 0.032, 0.055, (45, 105, 210))
    rim_moved = ((0.0, 0.14, 0.0), 0.042, 0.032, 0.055, (45, 105, 210))
    rim_foreign = ((0.14, 0.14, 0.0), 0.042, 0.032, 0.055, (50, 200, 60))

    f0, m0 = _render_opencv(
        "head",
        cam_pos=(0.0, -0.45, 0.68),
        target=(0.0, 0.0, 0.04),
        boxes=[blk_bright],
        hollow_rims=[rim_init],
        width=240,
        height=200,
        fx=240.0,
        fy=240.0,
    )
    vs_b, us_b = np.nonzero(m0[0])
    vs_r, us_r = np.nonzero(m0[1])
    # Pick a solid pixel on the rim ring itself for initial binding
    uv_b = (int(np.median(us_b)), int(np.median(vs_b)))
    uv_r = (int(us_r[0]), int(vs_r[0]))

    f1, _ = _render_opencv(
        "head",
        cam_pos=(0.0, -0.45, 0.68),
        target=(0.0, 0.0, 0.04),
        boxes=[blk_shadow],
        hollow_rims=[rim_moved, rim_foreign],
        width=240,
        height=200,
        fx=240.0,
        fy=240.0,
    )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("reloc_w2")
    sc.writer.ingest_frames(
        [f0],
        config=IngestConfig(
            clock_id="clk",
            observation_ns=10_000_000,
            enable_entity_graph=True,
            enable_clearance_field=False,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    sc.writer.bind_entity("orange_blk", "head", uv_b)
    sc.writer.bind_entity("blue_bowl", "head", uv_r)

    sc.writer.ingest_frames(
        [f1],
        config=IngestConfig(
            clock_id="clk",
            observation_ns=20_000_000,
            enable_entity_graph=True,
            enable_clearance_field=False,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    # 1a. Dark-tray shadowed orange block -> relocated_verified + cross-ID Pillar 1 match (even at strict 0.60)!
    lc_blk = sc.writer.update_entity(
        "orange_blk",
        RelocateEntity(world_xyz_m=(0.12, 0.0, 0.06), verify=True, min_appearance_similarity=0.60),
    ).data["lifecycle"]
    assert lc_blk["state"] == "relocated_verified", lc_blk
    assert lc_blk["metrics"].get("matched_entity_id") is not None

    # 1b. Hollow blue rim (center (0.0, 0.14, 0.055) is empty air!) -> verified via hollow_rim_annulus!
    lc_rim = sc.writer.update_entity(
        "blue_bowl",
        RelocateEntity(world_xyz_m=(0.0, 0.14, 0.055), verify=True, min_appearance_similarity=0.60),
    ).data["lifecycle"]
    assert lc_rim["state"] == "relocated_verified", lc_rim
    assert lc_rim["metrics"]["verification_mode"] == "hollow_rim_annulus"

    # 1c. Anti-spoof: empty air above tabletop MUST still reject as observed_free!
    lc_air = sc.writer.update_entity(
        "blue_bowl",
        RelocateEntity(world_xyz_m=(-0.12, 0.14, 0.055), verify=True, min_appearance_similarity=0.60),
    ).data["lifecycle"]
    assert lc_air["state"] == "unknown" and lc_air["reason"] == "relocated_point_observed_free", lc_air

    # 1d. Anti-spoof: foreign green hollow rim MUST still reject as appearance mismatch!
    lc_for = sc.writer.update_entity(
        "blue_bowl",
        RelocateEntity(world_xyz_m=(0.14, 0.14, 0.055), verify=True, min_appearance_similarity=0.60),
    ).data["lifecycle"]
    assert lc_for["state"] == "unknown" and lc_for["reason"] == "relocated_surface_appearance_mismatch", lc_for


def test_stateless_propose_drop_slots_tray_rim_inference_auto_packing_and_non_null_support_z() -> None:
    """(1) Stateless propose_drop_slots auto-derives container/surface from entity_states_3d; (2) mode='tray' infers rim physics; (3) packing_mode='auto' & float support_surface_z_m."""
    from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd

    svc, _, scene = open_in_process_scene("stateless_drop_tray")
    try:
        # Left: rimmed concave tray (4 cm walls around recessed floor at z=0.005);
        # Right: flat rimless plate/tray (1 cm thick solid slab at z=0.0..0.012).
        boxes = [
            {"id": "rimmed_tray_w1", "bounds": (-0.28, -0.26, -0.10, 0.10, 0.0, 0.045), "rgb": (175, 115, 70)},
            {"id": "rimmed_tray_w2", "bounds": (-0.08, -0.06, -0.10, 0.10, 0.0, 0.045), "rgb": (175, 115, 70)},
            {"id": "rimmed_tray_w3", "bounds": (-0.28, -0.06, -0.10, -0.08, 0.0, 0.045), "rgb": (175, 115, 70)},
            {"id": "rimmed_tray_w4", "bounds": (-0.28, -0.06, 0.08, 0.10, 0.0, 0.045), "rgb": (175, 115, 70)},
            {"id": "rimmed_tray_fl", "bounds": (-0.26, -0.08, -0.08, 0.08, 0.0, 0.006), "rgb": (165, 105, 65)},
            {"id": "flat_plate", "bounds": (0.06, 0.24, -0.09, 0.09, 0.0, 0.012), "rgb": (210, 210, 215)},
        ]
        f0, m0 = render_box_scene_rgbd(
            camera_id="cam_top",
            cam_pos=(0.0, -0.18, 0.72),
            target=(0.0, 0.0, 0.02),
            boxes=boxes,
            width=220,
            height=180,
            fx=250.0,
            fy=250.0,
            observation_ns=1_000_000_000,
        )
        m_rimmed = m0["rimmed_tray_w1"] | m0["rimmed_tray_w2"] | m0["rimmed_tray_w3"] | m0["rimmed_tray_w4"] | m0["rimmed_tray_fl"]
        m_flat = m0["flat_plate"]
        scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=m_rimmed, entity_id_hint="rimmed_tray"),
                EntityMaskHint2D(camera_id="cam_top", mask_bool_hw=m_flat, entity_id_hint="flat_plate"),
            ],
        )

        # 1. Stateless propose_drop_slots WITHOUT upsert_receptacle + packing_mode="auto"
        ds_rim = scene.queries.propose_drop_slots(
            "rimmed_tray",
            item=(0.05, 0.05),
            spec=DropSlotQueryParams(packing_mode="auto"),
        )
        assert ds_rim.status == "ok" and len(ds_rim.slots) >= 1, ds_rim
        assert ds_rim.metrics["auto_derived_from_entity"] is True
        assert ds_rim.receptacle is not None and ds_rim.receptacle["mode"] == "container"
        for sl in ds_rim.slots:
            assert isinstance(sl["support_surface_z_m"], float), sl

        ds_flat = scene.queries.propose_drop_slots(
            "flat_plate",
            item=(0.05, 0.05),
            spec=DropSlotQueryParams(packing_mode="auto"),
        )
        assert ds_flat.status == "ok" and len(ds_flat.slots) >= 1, ds_flat
        assert ds_flat.metrics["auto_derived_from_entity"] is True
        assert ds_flat.receptacle is not None and ds_flat.receptacle["mode"] == "surface"
        for sl in ds_flat.slots:
            assert isinstance(sl["support_surface_z_m"], float), sl

        # 2. mode="tray" in upsert_receptacle infers "container" on rimmed tray & "surface" on flat tray!
        reg_rim = scene.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="reg_rimmed", camera_id="cam_top", mode="tray"),
            mask_bool_hw=m_rimmed,
        )
        assert reg_rim.receptacle["mode"] == "container", reg_rim
        assert reg_rim.receptacle["metrics"]["inferred_mode_from_rim_height"] is True

        reg_flat = scene.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="reg_flat", camera_id="cam_top", mode="tray"),
            mask_bool_hw=m_flat,
        )
        assert reg_flat.receptacle["mode"] == "surface", reg_flat
        assert reg_flat.receptacle["metrics"]["inferred_mode_from_rim_height"] is True
    finally:
        svc.shutdown()


def test_thick_surface_receptacle_uses_top_surface_floor_z_not_obb_bottom() -> None:
    """mode='surface' (and non-concave mode='auto') registered by entity_id anchors floor_z_m to top surface, not OBB bottom."""
    from dataclasses import replace as _dc_replace
    from tests._scene_helpers import open_in_process_scene, render_box_scene_rgbd

    # Case 1 & 2 & 3: Solid 3 cm thick folded cloth (open-backdrop NaN table!) + blue bowl beside it.
    # Registering by entity_id with mode="surface" or mode="auto" must anchor floor_z_m to ~0.030 m
    # so propose_drop_slots sees an empty surface (NOT decision="full" from the cloth's own top!).
    cloth_boxes = [
        {"id": "purple_cloth", "bounds": (-0.22, -0.02, -0.09, 0.09, 0.002, 0.032), "rgb": (135, 85, 170)},
        {"id": "blue_bowl", "bounds": (0.06, 0.14, -0.04, 0.04, 0.002, 0.034), "rgb": (55, 115, 210)},
    ]
    f0_full, m0 = render_box_scene_rgbd(
        camera_id="cam_open",
        cam_pos=(0.0, -0.45, 0.56),
        target=(0.0, 0.0, 0.03),
        boxes=cloth_boxes,
        width=220,
        height=180,
        fx=250.0,
        fy=250.0,
        observation_ns=1_000_000_000,
    )
    fg0 = m0["purple_cloth"] | m0["blue_bowl"]
    f0 = _dc_replace(f0_full, depth_m=np.where(fg0, f0_full.depth_m, np.nan).astype(np.float32), far_plane_is_free_space=True)

    svc, _, sc = open_in_process_scene("thick_surface_cloth")
    try:
        sc.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m0["purple_cloth"], entity_id_hint="purple_cloth"),
                EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m0["blue_bowl"], entity_id_hint="blue_bowl"),
            ],
        )
        reg_surf = sc.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="cloth_surface", entity_id="purple_cloth", mode="surface")
        ).receptacle
        assert reg_surf["mode"] == "surface"
        assert 0.024 <= float(reg_surf["floor_z_m"]) <= 0.036, reg_surf
        assert abs(float(reg_surf["rim_z_m"]) - float(reg_surf["floor_z_m"])) <= 1e-4, reg_surf
        assert float(reg_surf["support_plane_z_m"]) <= 0.010, reg_surf

        ds0 = sc.queries.propose_drop_slots("cloth_surface", item="blue_bowl")
        assert ds0.status == "ok" and len(ds0.slots) >= 1, ds0
        assert all(float(sl["support_surface_z_m"]) >= 0.024 for sl in ds0.slots), ds0.slots

        # mode="auto" on thick solid cloth also infers mode="surface" with top floor_z_m (NOT container!)
        reg_auto = sc.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="cloth_auto", entity_id="purple_cloth", mode="auto")
        ).receptacle
        assert reg_auto["mode"] == "surface", reg_auto
        assert 0.024 <= float(reg_auto["floor_z_m"]) <= 0.036, reg_auto
        ds_auto = sc.queries.propose_drop_slots("cloth_auto", item="blue_bowl")
        assert ds_auto.status == "ok" and len(ds_auto.slots) >= 1, ds_auto

        # Case 2: Place a tall mug ON TOP of the right half of the cloth -> obstacle is detected and slot shifts left!
        cloth_occ_boxes = cloth_boxes + [
            {"id": "mug", "bounds": (-0.11, -0.03, -0.04, 0.04, 0.032, 0.110), "rgb": (205, 75, 55)},
        ]
        f1_full, m1 = render_box_scene_rgbd(
            camera_id="cam_open",
            cam_pos=(0.0, -0.45, 0.56),
            target=(0.0, 0.0, 0.03),
            boxes=cloth_occ_boxes,
            width=220,
            height=180,
            fx=250.0,
            fy=250.0,
            observation_ns=2_000_000_000,
        )
        fg1 = m1["purple_cloth"] | m1["blue_bowl"] | m1["mug"]
        f1 = _dc_replace(f1_full, depth_m=np.where(fg1, f1_full.depth_m, np.nan).astype(np.float32), far_plane_is_free_space=True)
        sc.writer.ingest_frames(
            [f1],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m1["purple_cloth"], entity_id_hint="purple_cloth"),
                EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m1["blue_bowl"], entity_id_hint="blue_bowl"),
                EntityMaskHint2D(camera_id="cam_open", mask_bool_hw=m1["mug"], entity_id_hint="mug"),
            ],
        )
        ds1 = sc.queries.propose_drop_slots("cloth_surface", item=(0.05, 0.05))
        assert ds1.status == "ok" and len(ds1.slots) >= 1, ds1
        # Top slot must stay clear of the mug at x in [-0.11, -0.03] (shifts onto open left half x < -0.11)
        assert float(ds1.slots[0]["drop_xyz_m"][0]) <= -0.11, ds1.slots[0]
    finally:
        svc.shutdown()

    # Case 4 & 5: Oblique 10 cm tall solid pedestal (surface -> floor_z ~0.10 m) AND hollow 7.5 cm bin (container -> floor_z ~0.005 m)
    ped_bin_boxes = [
        {"id": "pedestal", "bounds": (-0.24, -0.08, -0.08, 0.08, 0.000, 0.100), "rgb": (175, 145, 100)},
        {"id": "bin_w1", "bounds": (0.06, 0.08, -0.09, 0.09, 0.000, 0.075), "rgb": (80, 125, 185)},
        {"id": "bin_w2", "bounds": (0.22, 0.24, -0.09, 0.09, 0.000, 0.075), "rgb": (80, 125, 185)},
        {"id": "bin_w3", "bounds": (0.06, 0.24, -0.09, -0.07, 0.000, 0.075), "rgb": (80, 125, 185)},
        {"id": "bin_w4", "bounds": (0.06, 0.24, 0.07, 0.09, 0.000, 0.075), "rgb": (80, 125, 185)},
        {"id": "bin_fl", "bounds": (0.08, 0.22, -0.07, 0.07, 0.000, 0.006), "rgb": (70, 115, 175)},
    ]
    f_pb, m_pb = render_box_scene_rgbd(
        camera_id="cam_obl",
        cam_pos=(0.0, -0.45, 0.50),
        target=(0.0, 0.0, 0.05),
        boxes=ped_bin_boxes,
        width=220,
        height=180,
        fx=250.0,
        fy=250.0,
        observation_ns=3_000_000_000,
    )
    m_bin = m_pb["bin_w1"] | m_pb["bin_w2"] | m_pb["bin_w3"] | m_pb["bin_w4"] | m_pb["bin_fl"]
    svc2, _, sc2 = open_in_process_scene("pedestal_and_bin_entity_receptacles")
    try:
        sc2.writer.ingest_frames(
            [f_pb],
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
            mask_hints=[
                EntityMaskHint2D(camera_id="cam_obl", mask_bool_hw=m_pb["pedestal"], entity_id_hint="pedestal"),
                EntityMaskHint2D(camera_id="cam_obl", mask_bool_hw=m_bin, entity_id_hint="bin"),
            ],
        )
        reg_ped = sc2.writer.upsert_receptacle(
            ReceptacleSpec(receptacle_id="ped_surf", entity_id="pedestal", mode="surface")
        ).receptacle
        assert reg_ped["mode"] == "surface"
        assert 0.090 <= float(reg_ped["floor_z_m"]) <= 0.106, reg_ped
        ds_ped = sc2.queries.propose_drop_slots("ped_surf", item=(0.05, 0.05))
        assert ds_ped.status == "ok" and len(ds_ped.slots) >= 1, ds_ped
        assert float(ds_ped.slots[0]["support_surface_z_m"]) >= 0.090, ds_ped.slots[0]

        # Hollow container keeps interior bottom floor_z_m (~0.006 m) under both mode="container" and mode="auto"!
        for m_req in ("container", "auto"):
            reg_bin = sc2.writer.upsert_receptacle(
                ReceptacleSpec(receptacle_id=f"bin_{m_req}", entity_id="bin", mode=m_req)
            ).receptacle
            assert reg_bin["mode"] == "container", reg_bin
            assert float(reg_bin["floor_z_m"]) <= 0.020, reg_bin
            assert float(reg_bin["rim_z_m"]) >= 0.060, reg_bin
            ds_bin = sc2.queries.propose_drop_slots(f"bin_{m_req}", item=(0.05, 0.05))
            assert ds_bin.status == "ok" and len(ds_bin.slots) >= 1, ds_bin
    finally:
        svc2.shutdown()



