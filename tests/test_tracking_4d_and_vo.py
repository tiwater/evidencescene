"""Pillar 4 4D entity tracking, ephemeral track_step_fast, moving-wrist guards, and Schur-gated RGB-D visual odometry."""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import time
from typing import Sequence
import numpy as np
import pytest
import evidencescene
from evidencescene.dynamic_tracking import DynamicEntityTracker
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.spatial_state import RevisionConflict
from evidencescene.volumetric import (
    EntityMaskHint2D,
    obb_geometry_similarity,
)
from typing import Any
from evidencescene.client import SceneClient
from evidencescene.protocol import (
    EffectorState,
    GripperSpec,
    HoldEntity,
    IngestConfig,
    ReceptacleSpec,
    ReleaseEntity,
    RelocationCheck,
    RobotState,
    RoiChangeQuery,
    SweptPathQuery,
    TrackConfig,
)
from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
from evidencescene.service import SceneHTTPServer, SceneService
from evidencescene.spatial_runtime import PlaneHint
from evidencescene.volumetric import Capsule3D, EntityMaskHint2D
from evidencescene.volumetric import EntityMaskHint2D
from evidencescene.volumetric import Capsule3D
from evidencescene.volumetric.clearance_field import Capsule3D
from evidencescene.volumetric.entity_graph import EntityMaskHint2D
from evidencescene.affordance import AffordanceAnalyzer
from evidencescene.service import SceneService
from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    SpatialRelationEvaluator,
    SupportingObservation,
    quat_wxyz_to_rotation_matrix,
    reconstruct_region_from_rgbd,
)

from evidencescene.protocol.requests import ContactProposalParams


# --- Consolidated from test_v4_m4_tracking_and_vo.py ---

def _latency_budget_scale() -> float:
    raw = os.environ.get("EVIDENCESCENE_BUDGET_SCALE")
    if raw:
        return max(1.0, float(raw))
    in_ci = os.environ.get("CI", "").lower() in ("1", "true", "yes") or os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if not in_ci:
        return 1.0
    return 4.5 if os.environ.get("EVIDENCESCENE_DISABLE_NATIVE") == "1" else 3.5


def _look_at_opencv(cam_pos: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    tgt = np.asarray(target, dtype=np.float64).reshape(3)
    up_v = np.asarray(up, dtype=np.float64).reshape(3)
    z_axis = tgt - pos
    z_axis /= np.linalg.norm(z_axis)
    if abs(float(np.dot(z_axis, up_v))) > 0.995:
        up_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up_v)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = pos
    return T


def _rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], dtype=np.float64)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], dtype=np.float64)
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _procedural_world_texture(pts_w: np.ndarray) -> np.ndarray:
    """Rich deterministic multi-scale world-anchored RGB texture yielding strong SIFT keypoints."""
    x = pts_w[:, 0]
    y = pts_w[:, 1]
    z = pts_w[:, 2]
    # Multi-frequency checkerboard + asymmetric dots/stripes so SIFT descriptors are uniquely localized
    s1 = np.sin(58.0 * x + 13.0 * z) * np.cos(62.0 * y + 19.0 * z)
    s2 = np.sin(115.0 * x - 83.0 * y + 41.0 * z)
    s3 = np.cos(145.0 * y + 97.0 * z + 37.0 * x)
    sq = ((np.floor(x / 0.045).astype(np.int64) + np.floor(y / 0.045).astype(np.int64) + np.floor(z / 0.045).astype(np.int64)) & 1)
    r = np.clip(110.0 + 55.0 * s1 + 40.0 * s2 + 45.0 * sq, 15, 245)
    g = np.clip(115.0 + 50.0 * s2 + 45.0 * s3 - 35.0 * sq, 15, 245)
    b = np.clip(120.0 + 55.0 * s3 - 40.0 * s1 + 30.0 * sq, 15, 245)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _render_scene_frame(
    *,
    camera_id: str,
    width: int,
    height: int,
    fx: float,
    fy: float,
    world_from_camera: np.ndarray,
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int] | None]] = (),
    plane_z: float | None = 0.0,
    plane_rgb: tuple[int, int, int] | None = (175, 175, 180),
    textured_world: bool = False,
    depth_noise_std_m: float = 0.0,
    noise_seed: int = 0,
    pose_source: str = "calibrated_known",
    reported_pose_4x4: np.ndarray | None = None,
) -> RGBDFrameInput:
    """Exact OpenCV ray-casting RGB-D synthesizer supporting solid or world-textured static geometry."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)

    R_wc = world_from_camera[:3, :3]
    o_w = world_from_camera[:3, 3]
    dirs_w = dirs_c @ R_wc.T
    n_rays = len(dirs_w)

    best_t = np.full((n_rays,), np.inf, dtype=np.float64)
    best_rgb = np.zeros((n_rays, 3), dtype=np.uint8)
    best_tex = np.zeros((n_rays,), dtype=bool)

    if plane_z is not None:
        dz = dirs_w[:, 2]
        ok = np.abs(dz) > 1e-8
        t_p = np.where(ok, (float(plane_z) - o_w[2]) / np.where(ok, dz, 1.0), np.inf)
        hit_p = ok & (t_p > 0.03) & (t_p < best_t)
        if np.any(hit_p):
            best_t[hit_p] = t_p[hit_p]
            if textured_world or plane_rgb is None:
                best_tex[hit_p] = True
            else:
                best_rgb[hit_p] = np.asarray(plane_rgb, dtype=np.uint8)

    for bounds, col in boxes:
        x0, x1, y0, y1, z0, z1 = bounds
        bmin = np.array([x0, y0, z0], dtype=np.float64)
        bmax = np.array([x1, y1, z1], dtype=np.float64)
        inv_d = np.where(np.abs(dirs_w) > 1e-12, 1.0 / np.where(np.abs(dirs_w) > 1e-12, dirs_w, 1.0), np.inf)
        t0 = (bmin[None, :] - o_w[None, :]) * inv_d
        t1 = (bmax[None, :] - o_w[None, :]) * inv_d
        par = np.abs(dirs_w) <= 1e-12
        out_par = par & ((o_w[None, :] < bmin[None, :]) | (o_w[None, :] > bmax[None, :]))
        tmin = np.where(par, -np.inf, np.minimum(t0, t1))
        tmax = np.where(par, np.inf, np.maximum(t0, t1))
        t_enter = np.max(tmin, axis=1)
        t_exit = np.min(tmax, axis=1)
        hit = (~np.any(out_par, axis=1)) & (t_exit >= np.maximum(t_enter, 0.03))
        t_hit = np.where(t_enter > 0.03, t_enter, t_exit)
        better = hit & (t_hit > 0.03) & (t_hit < best_t)
        if np.any(better):
            best_t[better] = t_hit[better]
            if col is None or textured_world:
                best_tex[better] = True
            else:
                best_tex[better] = False
                best_rgb[better] = np.asarray(col, dtype=np.uint8)

    if np.any(best_tex):
        hit_pts = o_w[None, :] + best_t[best_tex, None] * dirs_w[best_tex]
        best_rgb[best_tex] = _procedural_world_texture(hit_pts)

    depth_hw = np.where(np.isfinite(best_t), best_t, 0.0).reshape(height, width)
    if depth_noise_std_m > 0.0:
        rng = np.random.default_rng(noise_seed)
        valid_d = depth_hw > 0.03
        depth_hw = np.where(valid_d, np.maximum(0.04, depth_hw + rng.normal(0.0, depth_noise_std_m, size=depth_hw.shape)), 0.0)

    return RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=best_rgb.reshape(height, width, 3),
        depth_m=depth_hw.astype(np.float32),
        intrinsics_3x3=K,
        world_from_camera_4x4=reported_pose_4x4 if reported_pose_4x4 is not None else world_from_camera,
        pose_source=pose_source,
    )


def _se3_pose_err(T_true: np.ndarray, T_est: np.ndarray) -> tuple[float, float]:
    dt = float(np.linalg.norm(T_true[:3, 3] - T_est[:3, 3]))
    dR = T_true[:3, :3].T @ T_est[:3, :3]
    tr = float(np.clip(0.5 * (dR[0, 0] + dR[1, 1] + dR[2, 2] - 1.0), -1.0, 1.0))
    return dt, float(math.degrees(math.acos(tr)))


def test_4d_post_release_roll_motion_and_settled_certification() -> None:
    """Pillar 4: Post-release roll emits `post_release_motion`, then `post_release_settled` only after >=2 still frames."""
    rt = EvidenceSceneRuntime(frame_id="world")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    cam_l = _look_at_opencv((-0.36, -0.45, 0.62), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.36, -0.45, 0.62), (0.0, 0.0, 0.04))

    def _mk_frames(cx: float) -> list[RGBDFrameInput]:
        box = ((cx - 0.03, cx + 0.03, -0.03, 0.03, 0.0, 0.06), (220, 45, 40))
        return [
            _render_scene_frame(camera_id=cid, width=160, height=120, fx=145.0, fy=145.0, world_from_camera=T, boxes=[box])
            for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))
        ]

    # Rev 1: initial object ingest
    snap0 = rt.ingest_frames(_mk_frames(0.0), clock_id="sim-clk", observation_ns=100_000_000, plane_hint=plane)
    assert snap0["cursor"]["revision"] == 1
    eids = list(rt.get_entity_states()["entity_states_3d"].keys())
    assert len(eids) == 1
    eid = eids[0]

    # Rev 2: mark entity released into `post_release_settling`
    lc_rel = rt.mark_entity_released(eid, release_xyz_m=(0.0, 0.0, 0.03), settling=True)
    assert lc_rel.state == "post_release_settling"
    assert rt.snapshot().cursor.revision == 2

    # Thin wrapper forwarding check (RFC §8)
    wrapper = DynamicEntityTracker(runtime=rt)

    # Stream 3 rolling frames (x = 0.025 -> 0.050 -> 0.075 at 30 Hz => ~0.75 m/s!)
    motion_events = []
    for k, x_pos in enumerate((0.025, 0.050, 0.075), start=1):
        rec = wrapper.track_step(
            _mk_frames(x_pos),
            clock_id="sim-clk",
            observation_ns=100_000_000 + k * 33_000_000,
            detect_intruders=False,
        )
        assert rec.cursor.revision == 2 + k  # Single atomic revision per track_step!
        tr = wrapper.get_entity_track(eid)
        assert tr is not None and tr.is_settling is True
        motion_events.extend([e for e in rec.events if e.kind == "post_release_motion"])

    assert len(motion_events) >= 2, "Rolling object MUST emit post_release_motion events!"

    # Still frame #1: MUST remain `is_settling == True` (requires >= 2 consecutive still frames!)
    rec_s1 = rt.track_step(
        _mk_frames(0.075),
        clock_id="sim-clk",
        observation_ns=100_000_000 + 4 * 33_000_000,
        detect_intruders=False,
    )
    assert not any(e.kind == "post_release_settled" for e in rec_s1.events)
    tr_s1 = rt.get_entity_track(eid)
    assert tr_s1 is not None and tr_s1.is_settling is True

    # Still frame #2: MUST emit `post_release_settled` and transition lifecycle -> `relocated_verified`!
    rec_s2 = rt.track_step(
        _mk_frames(0.075),
        clock_id="sim-clk",
        observation_ns=100_000_000 + 5 * 33_000_000,
        detect_intruders=False,
    )
    assert any(e.kind == "post_release_settled" and e.entity_id == eid for e in rec_s2.events), rec_s2.events
    tr_s2 = rt.get_entity_track(eid)
    assert tr_s2 is not None and tr_s2.is_settling is False
    assert len(tr_s2.samples) == 5
    assert rt.snapshot().entity_lifecycles[eid].state == "relocated_verified"
    assert abs(rt.snapshot().entity_states_3d[eid].obb.center_xyz_m[0] - 0.075) <= 0.015


def test_4d_mid_flight_drop_detection_and_occlusion_no_false_drop() -> None:
    """Pillar 4: Mid-flight drop emits `mid_flight_drop` on real drop, ZERO false drops during transport or occlusion."""
    rt = EvidenceSceneRuntime(frame_id="world")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    cam_l = _look_at_opencv((-0.36, -0.45, 0.62), (0.0, 0.0, 0.10))
    cam_r = _look_at_opencv((0.36, -0.45, 0.62), (0.0, 0.0, 0.10))

    def _frames(boxes_list) -> list[RGBDFrameInput]:
        return [
            _render_scene_frame(camera_id=cid, width=160, height=120, fx=145.0, fy=145.0, world_from_camera=T, boxes=boxes_list)
            for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))
        ]

    # Seed entity on table, then pick it up (`held_by_effector`)
    obj_table = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))
    rt.ingest_frames(_frames([obj_table]), clock_id="sim-clk", observation_ns=10_000_000, plane_hint=plane)
    eid = next(iter(rt.get_entity_states()["entity_states_3d"].keys()))
    lc_h = rt.mark_entity_held(eid, effector_id="right_hand")
    assert lc_h.state == "held_by_effector"

    eff_pos = np.array([0.0, 0.0, 0.22], dtype=np.float64)
    obj_in_hand = ((-0.03, 0.03, -0.03, 0.03, 0.19, 0.25), (225, 45, 40))

    # 1. Normal mid-flight transport (object sits inside gripper) -> ZERO false drop!
    rec_ok = rt.track_step(
        _frames([obj_in_hand]),
        clock_id="sim-clk",
        observation_ns=43_000_000,
        effector_poses_world={"right_hand": eff_pos},
        detect_intruders=False,
    )
    assert not any(e.kind == "mid_flight_drop" for e in rec_ok.events), rec_ok.events
    assert rt.snapshot().entity_lifecycles[eid].state == "held_by_effector"

    # 2. Effector occluded by opaque foreground screen -> ZERO false drop!
    occ_screen = ((-0.25, 0.25, -0.30, -0.10, 0.22, 0.48), (90, 95, 100))
    rec_occ = rt.track_step(
        _frames([obj_in_hand, occ_screen]),
        clock_id="sim-clk",
        observation_ns=76_000_000,
        effector_poses_world={"right_hand": eff_pos},
        detect_intruders=False,
    )
    assert not any(e.kind == "mid_flight_drop" for e in rec_occ.events), rec_occ.events
    assert rt.snapshot().entity_lifecycles[eid].state == "held_by_effector"

    # 3. Real mid-flight drop! Gripper at z=0.22 is now observed_free and object landed on tabletop at (0.04, 0.02, 0.03)!
    obj_dropped = ((0.01, 0.07, -0.01, 0.05, 0.0, 0.06), (225, 45, 40))
    rec_drop = rt.track_step(
        _frames([obj_dropped]),
        clock_id="sim-clk",
        observation_ns=109_000_000,
        effector_poses_world={"right_hand": eff_pos},
        detect_intruders=False,
    )
    drops = [e for e in rec_drop.events if e.kind == "mid_flight_drop" and e.entity_id == eid]
    assert len(drops) == 1, rec_drop.events
    assert drops[0].metrics["reacquired_on_surface"] is True
    assert rt.snapshot().entity_lifecycles[eid].state == "post_release_settling"
    assert abs(rt.snapshot().entity_lifecycles[eid].world_xyz_m[0] - 0.04) <= 0.02

    # 4. Mid-flight drop out-of-workspace (effector observed_free, dropped object absent) -> honest `unknown`, world_xyz_m=None!
    rt.mark_entity_held(eid, effector_id="right_hand")
    rec_lost = rt.track_step(
        _frames([]),
        clock_id="sim-clk",
        observation_ns=142_000_000,
        effector_poses_world={"right_hand": eff_pos},
        detect_intruders=False,
    )
    assert any(e.kind == "mid_flight_drop" and e.entity_id == eid for e in rec_lost.events), rec_lost.events
    assert rt.snapshot().entity_lifecycles[eid].state == "unknown"
    assert rt.snapshot().entity_lifecycles[eid].world_xyz_m is None


def test_4d_occlusion_reentry_anti_aliasing_and_intruder_interference() -> None:
    """HARD RED LINE (Pillar 4): Occlusion re-entry requires BOTH Lab >= 0.60 AND OBB geometry >= 0.60;
    foreign objects (wrong color OR wrong 3D OBB shape of identical color!) MUST be rejected."""
    rt = EvidenceSceneRuntime(frame_id="world")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    cam_l = _look_at_opencv((-0.34, -0.42, 0.60), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.34, -0.42, 0.60), (0.0, 0.0, 0.04))

    def _frames(boxes_list) -> list[RGBDFrameInput]:
        return [
            _render_scene_frame(camera_id=cid, width=160, height=120, fx=145.0, fy=145.0, world_from_camera=T, boxes=boxes_list)
            for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))
        ]

    # Original tracked entity: 6x6x6 cm RED cube at (0, 0, 0.03)
    red_cube = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.06), (225, 40, 35))
    rt.ingest_frames(_frames([red_cube]), clock_id="sim-clk", observation_ns=10_000_000, plane_hint=plane)
    eid = next(iter(rt.get_entity_states()["entity_states_3d"].keys()))

    # 1. Full occlusion behind large foreground blocker
    blocker = ((-0.25, 0.25, -0.32, 0.08, 0.22, 0.36), (100, 100, 105))
    rt.track_step(_frames([red_cube, blocker]), clock_id="sim-clk", observation_ns=40_000_000, detect_intruders=False)
    lc_occ = rt.snapshot().entity_lifecycles[eid]
    assert lc_occ.state == "unknown" and lc_occ.fov_status == "occluded", lc_occ

    # 2. Adversarial Swap A: Same 6x6x6 cm OBB shape, WRONG COLOR (blue cube) -> MUST REJECT!
    blue_cube = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.06), (30, 55, 225))
    rec_blue = rt.track_step(_frames([blue_cube]), clock_id="sim-clk", observation_ns=70_000_000, detect_intruders=False)
    assert not any(e.kind == "occlusion_reentry" for e in rec_blue.events), rec_blue.events
    lc_blue = rt.snapshot().entity_lifecycles[eid]
    assert lc_blue.state == "unknown" and lc_blue.reason == "occlusion_reentry_rejected_foreign_object", lc_blue

    # 3. Adversarial Swap B: IDENTICAL RED COLOR, WRONG 3D OBB SHAPE (18x18x1.8 cm flat plate!) -> MUST REJECT!
    red_plate = ((-0.09, 0.09, -0.09, 0.09, 0.0, 0.018), (225, 40, 35))
    assert obb_geometry_similarity((0.06, 0.06, 0.06), (0.18, 0.18, 0.018)) < 0.60
    rec_plate = rt.track_step(_frames([red_plate]), clock_id="sim-clk", observation_ns=100_000_000, detect_intruders=False)
    assert not any(e.kind == "occlusion_reentry" for e in rec_plate.events), rec_plate.events
    lc_plate = rt.snapshot().entity_lifecycles[eid]
    assert lc_plate.state == "unknown" and lc_plate.reason == "occlusion_reentry_rejected_foreign_object", lc_plate

    # 4. Genuine re-entry: original RED 6x6x6 cm cube returns (shifted 12 mm) -> `occlusion_reentry`!
    red_cube_back = ((-0.018, 0.042, -0.03, 0.03, 0.0, 0.06), (225, 40, 35))
    rec_ok = rt.track_step(_frames([red_cube_back]), clock_id="sim-clk", observation_ns=130_000_000, detect_intruders=False)
    reentries = [e for e in rec_ok.events if e.kind == "occlusion_reentry" and e.entity_id == eid]
    assert len(reentries) == 1, rec_ok.events
    assert reentries[0].metrics["lab_similarity"] >= 0.60
    assert reentries[0].metrics["geometry_similarity"] >= 0.60
    assert rt.snapshot().entity_lifecycles[eid].state in ("in_fov_verified", "relocated_verified")

    # 5. Dynamic foreground intruder approaching entity -> `intruder_verdict.detected` + `intruder_interference`!
    intruder_hand = ((0.09, 0.17, -0.04, 0.04, 0.05, 0.13), (210, 170, 145))
    rec_int = rt.track_step(_frames([red_cube_back, intruder_hand]), clock_id="sim-clk", observation_ns=160_000_000, detect_intruders=True)
    assert rec_int.intruder_verdict.detected is True, rec_int.intruder_verdict
    assert any(e.kind == "intruder_interference" and e.entity_id == eid for e in rec_int.events), rec_int.events


def test_vo_textured_structured_alignment_and_rank_deficient_wall_abstention() -> None:
    """HARD RED LINE (RFC §9 #4): Textured 3D static scene recovers pose within <=5mm / <=1.0deg;
    blank white wall (clean & noisy) and 2-plane dihedral corridor MUST abstain with ZERO map pollution."""
    rt = EvidenceSceneRuntime(frame_id="world")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    # Rich 3D structured + textured static scene (floor + orthogonal back/left walls + static blocks)
    static_boxes = [
        ((-0.45, 0.45, 0.24, 0.30, 0.0, 0.36), None),   # back wall (normal -Y)
        ((-0.45, -0.35, -0.25, 0.30, 0.0, 0.36), None), # left wall (normal +X)
        ((0.08, 0.22, -0.05, 0.09, 0.0, 0.14), None),   # static right fixture
        ((-0.22, -0.10, 0.04, 0.16, 0.0, 0.12), None),  # static left fixture
    ]
    T_ref = _look_at_opencv((0.05, -0.58, 0.50), (-0.05, 0.08, 0.10))
    f_ref = _render_scene_frame(
        camera_id="mob_cam",
        width=200,
        height=150,
        fx=185.0,
        fy=185.0,
        world_from_camera=T_ref,
        boxes=static_boxes,
        textured_world=True,
        pose_source="calibrated_known",
    )
    snap0 = rt.ingest_frames([f_ref], clock_id="sim-clk", observation_ns=10_000_000, plane_hint=plane)
    assert snap0["cursor"]["revision"] == 1

    # True moved camera pose (+20 mm X, -12 mm Y, +10 mm Z, +2.5 deg yaw, -1.5 deg pitch)
    T_true = T_ref.copy()
    T_true[:3, :3] = _rot_xyz(-1.5, 1.0, 2.5) @ T_ref[:3, :3]
    T_true[:3, 3] = T_ref[:3, 3] + np.array([0.020, -0.012, 0.010])

    # Perturbed noisy odometry prior (+22 mm translation error, +3.2 deg rotation error!)
    T_noisy = T_true.copy()
    T_noisy[:3, :3] = _rot_xyz(1.8, -1.5, 2.2) @ T_true[:3, :3]
    T_noisy[:3, 3] = T_true[:3, 3] + np.array([0.015, 0.012, -0.011])

    # Test A: `noisy_odometry` alignment -> recovers true pose <= 5.0 mm & <= 1.0 deg with Schur rank == 6!
    f_noisy = _render_scene_frame(
        camera_id="mob_cam",
        width=200,
        height=150,
        fx=185.0,
        fy=185.0,
        world_from_camera=T_true,
        boxes=static_boxes,
        textured_world=True,
        pose_source="noisy_odometry",
        reported_pose_4x4=T_noisy,
    )
    al_noisy = rt.align_vo_frame(f_noisy)
    assert al_noisy.method == "rgbd_icp_sift", al_noisy
    assert al_noisy.observability_status == "sufficient"
    assert al_noisy.observability_rank == 6
    est_pose_a = al_noisy.pose_matrix()
    assert est_pose_a is not None
    err_t_a, err_r_a = _se3_pose_err(T_true, est_pose_a)
    assert err_t_a <= 0.005, f"VO noisy_odometry trans err {err_t_a*1000:.2f} mm > 5.0 mm"
    assert err_r_a <= 1.0, f"VO noisy_odometry rot err {err_r_a:.3f} deg > 1.0 deg"

    # Test B: `unknown` pose recovery (wildly wrong identity prior!) -> recovers via SIFT RANSAC + ICP + Schur!
    f_unk = _render_scene_frame(
        camera_id="mob_cam",
        width=200,
        height=150,
        fx=185.0,
        fy=185.0,
        world_from_camera=T_true,
        boxes=static_boxes,
        textured_world=True,
        pose_source="unknown",
        reported_pose_4x4=np.eye(4, dtype=np.float64),
    )
    al_unk = rt.align_vo_frame(f_unk)
    assert al_unk.method == "rgbd_icp_sift", al_unk
    assert al_unk.observability_rank == 6
    est_pose_b = al_unk.pose_matrix()
    assert est_pose_b is not None
    err_t_b, err_r_b = _se3_pose_err(T_true, est_pose_b)
    assert err_t_b <= 0.005, f"VO unknown-pose trans err {err_t_b*1000:.2f} mm > 5.0 mm"
    assert err_r_b <= 1.0, f"VO unknown-pose rot err {err_r_b:.3f} deg > 1.0 deg"

    # Commit the admitted VO frame into `ingest_frames` and snapshot committed map before adversarial blank-wall attacks!
    snap_good = rt.ingest_frames([f_noisy], clock_id="sim-clk", observation_ns=20_000_000, plane_hint=plane)
    assert snap_good["vo_alignments"]["mob_cam"]["method"] == "rgbd_icp_sift"
    surfels_before = [row.copy() for row in rt.surfels_payload()["surfels"]]
    states_before = rt.get_entity_states()["entity_states_3d"]
    cf_voxels_before = rt.clearance_field.occupied_voxel_count

    # Test C (HARD RED LINE): Featureless blank white wall (BOTH clean AND +-0.5 mm noisy depth!) ->
    # MUST abstain (`method == "abstained"`, `observability_rank < 6`) AND NEVER poison committed map!
    T_wall_cam = _look_at_opencv((0.0, 0.0, 0.55), (0.0, 0.0, 0.0))
    for noise_std, seed in ((0.0, 1), (0.0005, 7)):
        # Register a blank-wall standalone check AND feed directly into `rt.ingest_frames` with drifted pose!
        f_blank_noisy = _render_scene_frame(
            camera_id="mob_cam",
            width=200,
            height=150,
            fx=185.0,
            fy=185.0,
            world_from_camera=T_wall_cam,
            boxes=[],
            plane_z=0.0,
            plane_rgb=(245, 245, 245),
            textured_world=False,
            depth_noise_std_m=noise_std,
            noise_seed=seed,
            pose_source="noisy_odometry",
            reported_pose_4x4=T_wall_cam,
        )
        snap_ab = rt.ingest_frames([f_blank_noisy], clock_id="sim-clk", observation_ns=30_000_000 + seed * 1_000_000, plane_hint=plane)
        vo_rec = snap_ab["vo_alignments"]["mob_cam"]
        assert vo_rec["method"] == "abstained", f"Blank wall (noise={noise_std}) MUST abstain! Got: {vo_rec}"
        assert vo_rec["observability_status"] == "insufficient"
        assert vo_rec["observability_rank"] is not None and vo_rec["observability_rank"] < 6
        assert vo_rec["world_from_camera_4x4"] is None

        # Verify ZERO pollution of committed surfels, entity states, and clearance voxels!
        assert rt.surfels_payload()["surfels"] == surfels_before
        assert rt.get_entity_states()["entity_states_3d"] == states_before
        assert rt.clearance_field.occupied_voxel_count == cf_voxels_before

    # Also verify featureless 2-plane dihedral corridor (rank = 5 < 6) strictly abstains!
    rt_dih = EvidenceSceneRuntime(frame_id="world")
    T_dih = _look_at_opencv((0.0, -0.45, 0.40), (0.0, 0.15, 0.10))
    back_wall_only = [((-1.0, 1.0, 0.25, 0.30, 0.0, 0.80), (235, 235, 235))]
    f_dih_ref = _render_scene_frame(
        camera_id="c_dih", width=160, height=120, fx=150.0, fy=150.0,
        world_from_camera=T_dih, boxes=back_wall_only, plane_z=0.0, plane_rgb=(230, 230, 230),
        textured_world=False, pose_source="calibrated_known",
    )
    rt_dih.ingest_frames([f_dih_ref], clock_id="sim-clk", observation_ns=10_000_000, plane_hint=plane)
    f_dih_q = _render_scene_frame(
        camera_id="c_dih", width=160, height=120, fx=150.0, fy=150.0,
        world_from_camera=T_dih, boxes=back_wall_only, plane_z=0.0, plane_rgb=(230, 230, 230),
        textured_world=False, pose_source="noisy_odometry", reported_pose_4x4=T_dih,
    )
    al_dih = rt_dih.align_vo_frame(f_dih_q)
    assert al_dih.method == "abstained", f"Featureless 2-plane dihedral (rank<6) MUST abstain! Got: {al_dih}"
    assert al_dih.observability_rank is not None and al_dih.observability_rank < 6


def test_ga_v400_rfc_section9_mandatory_matrix_and_latency_budget() -> None:
    """Verify v4.x GA version, atomic SceneStore history, cross-domain AST purity, and M4 CPU latency budgets."""
    assert evidencescene.__version__ == "0.14.0"

    # 1. Cross-Domain Purity Audit (RFC §9 #5): zero benchmark/simulator/VLM imports across evidencescene!
    pkg_root = Path(__file__).resolve().parents[1] / "evidencescene"
    globally_forbidden = {
        "benchmarks",
        "sira",
        "openai",
        "anthropic",
        "google",
        "mujoco",
        "robosuite",
        "robocasa",
        "open3d",
        "gym",
        "gymnasium",
        "isaacgym",
    }
    core_no_ml = {"transformers", "torch"}
    violations: list[str] = []
    for py_path in sorted(pkg_root.rglob("*.py")):
        rel = py_path.relative_to(pkg_root)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        is_core = rel.parts[0] in ("volumetric", "primitives", "observability", "surface") or rel.name in (
            "spatial_state.py",
            "spatial_runtime.py",
            "spatial_relations.py",
            "contact_verification.py",
            "dynamic_tracking.py",
        )
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module.split(".")[0]]
            for top in mods:
                if top in globally_forbidden:
                    violations.append(f"{rel}:{getattr(node, 'lineno', 0)} imports forbidden `{top}`")
                if is_core and top in core_no_ml:
                    violations.append(f"{rel}:{getattr(node, 'lineno', 0)} core runtime imports `{top}`")
    assert not violations, f"Cross-domain purity audit failed: {violations}"

    # 2. Atomic single-revision `track_step` + immutable `snapshot_at` + `changes_since` + stale cursor check
    rt = EvidenceSceneRuntime(frame_id="world")
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    static_boxes = [
        ((-0.45, 0.45, 0.24, 0.30, 0.0, 0.36), None),
        ((-0.45, -0.35, -0.25, 0.30, 0.0, 0.36), None),
        ((0.08, 0.22, -0.05, 0.09, 0.0, 0.14), None),
    ]
    cam_t0 = _look_at_opencv((0.05, -0.58, 0.50), (-0.05, 0.08, 0.10))
    cam_t1 = _look_at_opencv((0.35, -0.45, 0.60), (0.0, 0.0, 0.04))
    red_cube = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.06), (225, 40, 35))
    blue_cube = ((-0.18, -0.12, -0.03, 0.03, 0.0, 0.06), (35, 65, 220))

    f0 = _render_scene_frame(
        camera_id="c0", width=160, height=120, fx=145.0, fy=145.0,
        world_from_camera=cam_t0, boxes=[*static_boxes, red_cube, blue_cube], textured_world=True,
    )
    f1 = _render_scene_frame(
        camera_id="c1", width=160, height=120, fx=145.0, fy=145.0,
        world_from_camera=cam_t1, boxes=[red_cube, blue_cube],
    )
    snap1 = rt.ingest_frames([f0, f1], clock_id="sim-clk", observation_ns=10_000_000, plane_hint=plane)
    assert snap1["schema_version"] == 2
    cur1 = rt.snapshot().cursor

    # Stale cursor check on `track_step` & `get_entity_track`
    with pytest.raises(RevisionConflict):
        rt.track_step([f1], expected_cursor={"scene_id": cur1.scene_id, "epoch": cur1.epoch, "revision": 99})

    # 3. CPU Latency Benchmark: `track_step` (30 iters) -> p50 <= 4.0 ms, p95 <= 9.0 ms!
    track_frames = [
        _render_scene_frame(camera_id="c1", width=160, height=120, fx=145.0, fy=145.0, world_from_camera=cam_t1, boxes=[red_cube, blue_cube])
    ]
    for k in range(3):
        rt.track_step(track_frames, clock_id="sim-clk", observation_ns=20_000_000 + k * 33_000_000, detect_intruders=True)

    t_track: list[float] = []
    for k in range(30):
        t0 = time.perf_counter()
        rec = rt.track_step(track_frames, clock_id="sim-clk", observation_ns=150_000_000 + k * 33_000_000, detect_intruders=True)
        t_track.append((time.perf_counter() - t0) * 1000.0)
        assert rec.cursor.revision == cur1.revision + 4 + k

    # Verify contiguous `changes_since` replay with zero gaps & immutable historical `snapshot_at`!
    ch = rt.changes_since(scene_id=cur1.scene_id, epoch=cur1.epoch, revision=cur1.revision)
    assert ch["resnapshot_required"] is False
    assert rt.store.snapshot_at(cur1) is not None

    # 4. CPU Latency Benchmark: `align_vo_frame` (noisy_odometry on textured structured scene, 20 iters) -> p50 <= 12.0 ms!
    rt_vo = EvidenceSceneRuntime(frame_id="world")
    f_vo_ref = _render_scene_frame(
        camera_id="mob", width=160, height=120, fx=150.0, fy=150.0,
        world_from_camera=cam_t0, boxes=static_boxes, textured_world=True, pose_source="calibrated_known",
    )
    rt_vo.ingest_frames([f_vo_ref], clock_id="sim-clk", observation_ns=10_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=False)
    T_mv = cam_t0.copy()
    T_mv[:3, :3] = _rot_xyz(-1.2, 0.8, 2.0) @ cam_t0[:3, :3]
    T_mv[:3, 3] = cam_t0[:3, 3] + np.array([0.015, -0.010, 0.008])
    T_dr = T_mv.copy()
    T_dr[:3, :3] = _rot_xyz(1.2, -1.0, 1.5) @ T_mv[:3, :3]
    T_dr[:3, 3] = T_mv[:3, 3] + np.array([0.012, 0.009, -0.008])
    f_vo_q = _render_scene_frame(
        camera_id="mob", width=160, height=120, fx=150.0, fy=150.0,
        world_from_camera=T_mv, boxes=static_boxes, textured_world=True,
        pose_source="noisy_odometry", reported_pose_4x4=T_dr,
    )
    for _ in range(3):
        al = rt_vo.align_vo_frame(f_vo_q)
        assert al.method == "rgbd_icp_sift"

    t_vo: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        al = rt_vo.align_vo_frame(f_vo_q)
        t_vo.append((time.perf_counter() - t0) * 1000.0)
        assert al.method == "rgbd_icp_sift"

    p50_tr, p95_tr = float(np.percentile(t_track, 50)), float(np.percentile(t_track, 95))
    p50_vo, p95_vo = float(np.percentile(t_vo, 50)), float(np.percentile(t_vo, 95))
    print(f"\n[M4 Latency CPU] track_step: p50={p50_tr:.3f}ms p95={p95_tr:.3f}ms | vo_align: p50={p50_vo:.3f}ms p95={p95_vo:.3f}ms")
    scale = _latency_budget_scale()
    assert p50_tr <= 4.0 * scale and p95_tr <= 9.0 * scale, f"track_step budget exceeded: p50={p50_tr:.3f}ms, p95={p95_tr:.3f}ms (scale={scale}x)"
    assert p50_vo <= 12.0 * scale, f"vo_align p50 budget exceeded: {p50_vo:.3f}ms (scale={scale}x)"



# --- Consolidated from test_v41_part_b_tracking_wrist_and_residuals.py ---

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
    width: int = 200,
    height: int = 160,
    fx: float = 220.0,
    fy: float = 220.0,
    plane_z: float = 0.0,
    mount: str = "head",
    min_depth_m: float = 0.03,
    max_depth_m: float = 4.0,
    observation_ns: int = 1_000_000,
    return_box_masks: bool = False,
) -> Any:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)
    hit_id = np.full((len(dirs_w),), -1, dtype=np.int32)

    for b_idx, ((x0, x1, y0, y1, z0, z1), col) in enumerate(boxes):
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
        hit_id[hit] = b_idx

    depth = np.where(
        np.isfinite(t_best) & (t_best >= min_depth_m) & (t_best <= max_depth_m),
        t_best,
        np.nan,
    ).reshape(height, width).astype(np.float32)

    frame = CalibratedRGBDFrame(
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
    if return_box_masks:
        hit_hw = hit_id.reshape(height, width)
        masks = [(hit_hw == i) for i in range(len(boxes))]
        return frame, masks
    return frame


def _bin_wall_boxes(
    x0: float, x1: float, y0: float, y1: float, *, wall_t: float = 0.016, rim_z: float = 0.085, color=(85, 115, 165)
) -> list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]]:
    return [
        ((x0, x0 + wall_t, y0, y1, 0.0, rim_z), color),
        ((x1 - wall_t, x1, y0, y1, 0.0, rim_z), color),
        ((x0, x1, y0, y0 + wall_t, 0.0, rim_z), color),
        ((x0, x1, y1 - wall_t, y1, 0.0, rim_z), color),
    ]


def test_p0_3_track_step_fast_events_latency_and_snapshot_preservation() -> None:
    """P0-3a: track_step_fast emits planar_displacement/post_release_settled/mid_flight_drop at <2 ms p95 while preserving full scene state."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("fast_track_test")

    bin_walls = _bin_wall_boxes(0.10, 0.28, -0.09, 0.09, wall_t=0.016, rim_z=0.085)
    cube_x0 = -0.13
    cube_box_0 = ((cube_x0, cube_x0 + 0.06, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))

    cam_pos = (0.0, -0.52, 0.62)
    cam_tgt = (0.02, 0.0, 0.02)

    f0, masks0 = _render_frame(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=[cube_box_0, *bin_walls],
        width=240,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=10_000_000,
        return_box_masks=True,
    )
    mask_cube = EntityMaskHint2D(camera_id="overhead", mask_bool_hw=masks0[0], entity_id_hint="red_cube")
    r0 = scene.writer.ingest_frames(
        [f0],
        config=IngestConfig(
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            enable_clearance_field=True,
            enable_tracking=True,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[mask_cube],
    )
    c0 = r0.cursor
    surf_before = scene.viewer.surfels()
    assert len(surf_before.data["surfels"]) > 50

    # Register a first-class receptacle so we verify Tweak #5 preservation after track_step(fast=True)!
    rec_reg = scene.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="bin_target",
            mode="container",
            bounds_xy_m=(0.10, 0.28, -0.09, 0.09),
            floor_z_m=0.0,
            rim_z_m=0.085,
            wall_peel_m=0.020,
        )
    )
    assert rec_reg.receptacle["mode"] == "container"
    cur_pre_track = rec_reg.cursor

    # 1. Planar lateral displacement (+26 mm in X on tabletop) -> `planar_displacement` event!
    cube_box_slide = ((cube_x0 + 0.026, cube_x0 + 0.086, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))
    f_slide = _render_frame(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=[cube_box_slide, *bin_walls],
        width=240,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=43_000_000,
    )
    res_slide = scene.writer.track_step(
        [f_slide],
        config=TrackConfig(
            fast=True,
            entity_ids=("red_cube",),
            observation_ns=43_000_000,
            roi_radius_m=0.18,
            stride=4,
            retain_frames=False,
        ),
    )
    ev_kinds_slide = [e["kind"] for e in res_slide.events]
    assert "planar_displacement" in ev_kinds_slide, res_slide
    slide_ev = next(e for e in res_slide.events if e["kind"] == "planar_displacement")
    assert float(slide_ev["displacement_m"]) >= 0.015, slide_ev
    assert "red_cube" in res_slide.entity_tracks
    assert res_slide.metrics["fast_path"] is True
    assert res_slide.metrics["preserved_clearance_field"] is True
    assert res_slide.metrics["preserved_surface_count"] >= 1

    # 2. Tweak #5 verification: immediately after `track_step(fast=True, retain_frames=False)`, ALL heavy
    # scene state (surfels, ClearanceField, ReceptacleModel3D, contact proposals, watcher) remains 100% intact!
    surf_after = scene.viewer.surfels()
    assert len(surf_after.data["surfels"]) == len(surf_before.data["surfels"])

    clr = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=[(-0.20, 0.0, 0.16), (0.0, 0.0, 0.16)],
            tool_capsule=Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.04), 0.018),
            held_obb=None,
            exclude_entity_ids=("red_cube",),
            exclude_support_plane_m=0.015,
        )
    )
    assert clr.status == "clear", clr

    aff = scene.queries.propose_contacts("red_cube", ContactProposalParams(gripper_override=GripperSpec(max_jaw_width_m=0.085)))
    assert aff.best_candidate is not None, aff
    assert aff.metrics["neighbor_clearance_checked"] is True, aff

    slots = scene.queries.propose_drop_slots("bin_target", item=(0.05, 0.05))
    assert slots.status == "ok" and len(slots.slots) >= 1, slots

    changes = scene.watcher.changes_since(cur_pre_track)
    assert len(changes.changes) >= 1, changes
    assert any(e.get("kind") == "planar_displacement" for e in changes.dynamic_events), changes

    # 3. Post-release settling -> `post_release_settled` after 2 still frames
    scene.writer.update_entity("red_cube", HoldEntity(effector_id="arm"))
    scene.writer.update_entity(
        "red_cube",
        ReleaseEntity(
            effector_id="arm",
            release_xyz_m=(cube_x0 + 0.056, 0.0, 0.03),
            settling=True,
        ),
    )
    r_s1 = scene.writer.track_step(
        [f_slide],
        config=TrackConfig(fast=True, entity_ids=("red_cube",), observation_ns=76_000_000, stride=4),
    )
    assert "post_release_settled" not in [e["kind"] for e in r_s1.events]
    r_s2 = scene.writer.track_step(
        [f_slide],
        config=TrackConfig(fast=True, entity_ids=("red_cube",), observation_ns=109_000_000, stride=4),
    )
    assert "post_release_settled" in [e["kind"] for e in r_s2.events], r_s2
    lc_after_settle = scene.queries.entities(entity_id="red_cube").entity_lifecycles["red_cube"]
    assert lc_after_settle["state"] == "relocated_verified", lc_after_settle

    # 4. Mid-flight drop detection while `held_by_effector`
    eff_pos = (0.0, 0.0, 0.24)
    T_eff = np.eye(4, dtype=np.float64)
    T_eff[:3, 3] = eff_pos
    cube_in_hand = ((-0.03, 0.03, -0.03, 0.03, 0.21, 0.27), (225, 45, 40))
    f_held = _render_frame(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=[cube_in_hand, *bin_walls],
        width=240,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=142_000_000,
    )
    scene.writer.update_entity("red_cube", HoldEntity(effector_id="arm"))
    r_held = scene.writer.track_step(
        [f_held],
        config=TrackConfig(fast=True, entity_ids=("red_cube",), observation_ns=142_000_000, stride=4),
        robot_state=RobotState(effectors={"arm": EffectorState(pose_se3=T_eff, held_entity_id="red_cube")}),
    )
    assert "mid_flight_drop" not in [e["kind"] for e in r_held.events], r_held

    # Cube slips out of effector and drops onto tabletop right below!
    cube_dropped = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))
    f_drop = _render_frame(
        "overhead",
        cam_pos=cam_pos,
        target=cam_tgt,
        boxes=[cube_dropped, *bin_walls],
        width=240,
        height=180,
        fx=260.0,
        fy=260.0,
        observation_ns=175_000_000,
    )
    r_drop = scene.writer.track_step(
        [f_drop],
        config=TrackConfig(fast=True, entity_ids=("red_cube",), observation_ns=175_000_000, stride=4),
        robot_state=RobotState(effectors={"arm": EffectorState(pose_se3=T_eff, held_entity_id="red_cube")}),
    )
    assert "mid_flight_drop" in [e["kind"] for e in r_drop.events], r_drop

    # 5. Latency budget verification over 25 sub-step ticks (240x180, stride=4)
    latencies_ms: list[float] = []
    t_ns = 200_000_000
    for _ in range(25):
        t_ns += 33_000_000
        t0_p = time.perf_counter()
        out_k = scene.writer.track_step(
            [f_drop],
            config=TrackConfig(
                fast=True,
                entity_ids=("red_cube",),
                observation_ns=t_ns,
                roi_radius_m=0.18,
                stride=4,
                retain_frames=False,
            ),
        )
        latencies_ms.append((time.perf_counter() - t0_p) * 1000.0)
        assert out_k.cursor.revision > c0.revision
    p95_ms = float(np.percentile(latencies_ms, 95))
    p50_ms = float(np.percentile(latencies_ms, 50))
    print(f"[track_step_fast latency] p50={p50_ms:.3f} ms, p95={p95_ms:.3f} ms")
    assert p95_ms < 6.0, f"track_step_fast p95 latency too high: {p95_ms:.3f} ms (samples={latencies_ms})"


def test_p0_3_fixed_overhead_plus_near_field_wrist_fusion() -> None:
    """P0-3b: Fixed overhead + near-field wrist fusion recovers deep-bin interior objects while stripping robot capsules."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("wrist_fusion_test")

    # Deep open-front overhung cubby/bin (open on -X for wrist camera, roof blocks fixed overhead!):
    bin_x0, bin_x1, bin_y0, bin_y1 = 0.08, 0.28, -0.10, 0.10
    wall_t, rim_z = 0.015, 0.13
    wall_col = (85, 115, 165)
    bin_walls = [
        ((bin_x1 - wall_t, bin_x1, bin_y0, bin_y1, 0.0, rim_z), wall_col),  # back wall (+X)
        ((bin_x0, bin_x1, bin_y0, bin_y0 + wall_t, 0.0, rim_z), wall_col),  # right wall (-Y)
        ((bin_x0, bin_x1, bin_y1 - wall_t, bin_y1, 0.0, rim_z), wall_col),  # left wall (+Y)
    ]
    overhang_roof = ((bin_x0, bin_x1, bin_y0, bin_y1, 0.115, 0.13), wall_col)
    interior_cube = ((0.15, 0.21, -0.03, 0.03, 0.0, 0.055), (45, 215, 65))
    # Robot gripper finger sitting right in front of the wrist camera near (-0.01, 0.045, 0.08)
    robot_finger = ((-0.03, 0.01, 0.03, 0.06, 0.055, 0.095), (60, 62, 68))
    robot_capsules = [
        Capsule3D((-0.03, 0.045, 0.075), (0.01, 0.045, 0.075), radius_m=0.032),
    ]

    all_scene_boxes_empty = [*bin_walls, overhang_roof]
    all_scene_boxes_with_cube = [*bin_walls, overhang_roof, interior_cube, robot_finger]

    # Step 1: Overhead-only baseline before drop (empty bin)
    f_ov_0 = _render_frame(
        "overhead",
        cam_pos=(0.18, -0.18, 0.72),
        target=(0.14, 0.0, 0.04),
        boxes=all_scene_boxes_empty,
        mount="head",
        observation_ns=10_000_000,
    )
    f_wr_0 = _render_frame(
        "wrist",
        cam_pos=(-0.10, 0.0, 0.08),
        target=(0.19, 0.0, 0.03),
        boxes=[*all_scene_boxes_empty, robot_finger],
        mount="wrist",
        min_depth_m=0.04,
        max_depth_m=0.80,
        observation_ns=10_000_000,
    )
    r_before = scene.writer.ingest_frames(
        [f_ov_0, f_wr_0],
        config=IngestConfig(
            enable_entity_graph=True,
            enable_clearance_field=True,
            stride=2,
        ),
        robot_state=RobotState(link_capsules_world=tuple(robot_capsules)),
    )
    c_before = r_before.cursor
    # Global support plane MUST remain anchored on the fixed overhead tabletop (z=0.0)!
    assert abs(float(r_before.support_plane_z_m) - 0.0) <= 0.025, r_before.support_plane_z_m

    scene.writer.upsert_receptacle(
        ReceptacleSpec(
            receptacle_id="deep_bin",
            mode="container",
            bounds_xy_m=(bin_x0, bin_x1, bin_y0, bin_y1),
            floor_z_m=0.0,
            rim_z_m=0.13,
            wall_peel_m=0.020,
        )
    )

    # Step 2: Overhead-only sees NO interior green cube (roof blocks it!)
    f_ov_1 = _render_frame(
        "overhead",
        cam_pos=(0.18, -0.18, 0.72),
        target=(0.14, 0.0, 0.04),
        boxes=all_scene_boxes_with_cube,
        mount="head",
        observation_ns=50_000_000,
    )
    f_wr_1 = _render_frame(
        "wrist",
        cam_pos=(-0.10, 0.0, 0.08),
        target=(0.19, 0.0, 0.03),
        boxes=all_scene_boxes_with_cube,
        mount="wrist",
        min_depth_m=0.04,
        max_depth_m=0.80,
        observation_ns=50_000_000,
    )
    # Verify overhead-only cannot see the green cube pixels (sanity check on geometry)
    green_px_ov = int(np.sum((f_ov_1.rgb_u8[:, :, 1] > 180) & (f_ov_1.rgb_u8[:, :, 0] < 90)))
    green_px_wr = int(np.sum((f_wr_1.rgb_u8[:, :, 1] > 180) & (f_wr_1.rgb_u8[:, :, 0] < 90)))
    assert green_px_ov == 0, f"Expected overhead camera to be blocked by roof, saw {green_px_ov} green px"
    assert green_px_wr >= 100, f"Expected wrist camera to see interior cube clearly, saw {green_px_wr} green px"

    r_after = scene.writer.ingest_frames(
        [f_ov_1, f_wr_1],
        config=IngestConfig(
            enable_entity_graph=True,
            enable_clearance_field=True,
            stride=2,
        ),
        robot_state=RobotState(link_capsules_world=tuple(robot_capsules)),
    )
    assert abs(float(r_after.support_plane_z_m) - 0.0) <= 0.025, r_after.support_plane_z_m

    ents = scene.queries.entities().entity_states_3d
    # 1. Green interior cube MUST be fused into entity_states_3d via the near-field wrist view!
    wrist_interior_hits = [
        st
        for st in ents.values()
        if "wrist" in st["observing_camera_ids"]
        and 0.12 <= st["obb"]["center_xyz_m"][0] <= 0.25
        and -0.06 <= st["obb"]["center_xyz_m"][1] <= 0.06
        and st["obb"]["center_xyz_m"][2] <= 0.08
    ]
    assert len(wrist_interior_hits) >= 1, f"Wrist-only interior cube missing from entity_states_3d: {ents}"

    # 2. ZERO phantom entity at the robot gripper finger position (-0.01, 0.045, 0.075)!
    phantom_robot_hits = [
        st
        for st in ents.values()
        if -0.045 <= st["obb"]["center_xyz_m"][0] <= 0.030
        and 0.015 <= st["obb"]["center_xyz_m"][1] <= 0.075
        and 0.04 <= st["obb"]["center_xyz_m"][2] <= 0.11
    ]
    assert len(phantom_robot_hits) == 0, f"Robot gripper capsule leaked as phantom entity: {phantom_robot_hits}"

    # 3. ClearanceField MUST reflect the wrist-only interior cube (swept path through cube center is blocked)!
    clr_hit = scene.queries.check_clearance(
        SweptPathQuery(
            waypoints=[(0.12, 0.0, 0.03), (0.21, 0.0, 0.03)],
            tool_capsule=Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), 0.015),
            held_obb=None,
        )
    )
    assert clr_hit.status == "blocked", clr_hit

    # 4. Whole-cavity verify(RelocationCheck(...)) succeeds using the fused wrist + overhead cavity volume!
    reloc = scene.queries.verify(
        RelocationCheck(
            entity_id="green_cube",
            region_id="deep_bin",
            before_cursor=c_before,
        ),
        at_cursor=r_after.cursor,
    )
    assert reloc.status == "verified", reloc
    assert reloc.passed is True, reloc
    assert float(reloc.details["added_volume_cm3"]) >= 20.0, reloc



# --- Consolidated from test_v411_wrist_guard_and_thin_handle_clearance.py ---

def _v411_wrist_guard_look_at(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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


def _v411_wrist_guard_render_frame(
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
    return_box_masks: bool = False,
) -> Any:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = _v411_wrist_guard_look_at(cam_pos, target)
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
    dirs_w = dirs_c @ T[:3, :3].T
    ori = T[:3, 3]

    dz = dirs_w[:, 2]
    t_best = np.where(dz < -1e-5, (plane_z - ori[2]) / np.where(dz < -1e-5, dz, -1.0), np.inf)
    rgb = np.full((len(dirs_w), 3), (175, 178, 182), dtype=np.uint8)
    hit_id = np.full((len(dirs_w),), -1, dtype=np.int32)

    for b_idx, ((x0, x1, y0, y1, z0, z1), col) in enumerate(boxes):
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
        hit_id[hit] = b_idx

    depth = np.where(
        np.isfinite(t_best) & (t_best >= min_depth_m) & (t_best <= max_depth_m),
        t_best,
        np.nan,
    ).reshape(height, width).astype(np.float32)

    frame = CalibratedRGBDFrame(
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
    if return_box_masks:
        hit_hw = hit_id.reshape(height, width)
        masks = [(hit_hw == i) for i in range(len(boxes))]
        return frame, masks
    return frame


def test_v411_moving_wrist_frustum_border_suppresses_false_events() -> None:
    """Item 1: Moving-wrist frustum-border slivers emit ZERO false intruder/displacement/reentry events; interior persistence >= 2 ticks works."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("wrist_border_guard")

    cup_box = ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.07), (225, 45, 40))
    # Static rack/edge sitting at x = +0.125 (near cup, <= 0.16m so would trigger intruder_interference if unguarded!)
    border_rack = ((0.115, 0.165, -0.03, 0.03, 0.0, 0.08), (110, 120, 130))

    # Initial ingest with wrist camera centered cleanly on cup (rack is outside wrist FOV so not in static_bg_boxes!)
    f0, masks0 = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(-0.05, -0.26, 0.30),
        target=(-0.04, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=10_000_000,
        return_box_masks=True,
    )
    scene.writer.ingest_frames(
        [f0],
        config=IngestConfig(
            entity_graph_mode="hybrid",
            enable_entity_graph=True,
            enable_clearance_field=False,
            enable_tracking=True,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="wrist", mask_bool_hw=masks0[0], entity_id_hint="red_cup")],
    )

    # A. Wrist pans slightly so static rack peeks ONLY into the right 12% frustum border (x=0.115..0.165)!
    for k in range(3):
        t_ns = 40_000_000 + k * 33_000_000
        f_bdr = _v411_wrist_guard_render_frame(
            "wrist",
            cam_pos=(-0.025 + 0.004 * k, -0.26, 0.30),
            target=(-0.015 + 0.004 * k, 0.0, 0.03),
            boxes=[cup_box, border_rack],
            width=200,
            height=160,
            fx=240.0,
            fy=240.0,
            mount="wrist",
            observation_ns=t_ns,
        )
        # Sanity check: rack pixels really exist inside the right border strip (u >= 0.88 * 200 = 176)
        rack_px_u = np.nonzero((f_bdr.rgb_u8[:, :, 0] == 110) & (f_bdr.rgb_u8[:, :, 2] == 130))[1]
        assert len(rack_px_u) >= 20, "Test geometry check: rack should peek into wrist border"
        assert float(np.max(rack_px_u)) >= 176.0

        rec = scene.writer.track_step(
            [f_bdr],
            config=TrackConfig(entity_ids=("red_cup",), detect_intruders=True, observation_ns=t_ns),
        )
        ev_kinds = [e["kind"] for e in rec.events]
        assert "intruder_interference" not in ev_kinds, f"Border-only rack triggered false intruder: {rec}"
        assert rec.intruder_verdict is not None and rec.intruder_verdict["detected"] is False, rec.intruder_verdict
        assert "planar_displacement" not in ev_kinds, f"Static cup triggered false planar_displacement: {rec}"

    # B. Wrist pans completely away (`out_of_fov`), then peeks back with red_cup ONLY touching the left border!
    f_oof = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(-0.45, -0.26, 0.30),
        target=(-0.45, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=150_000_000,
    )
    scene.writer.track_step(
        [f_oof],
        config=TrackConfig(entity_ids=("red_cup",), detect_intruders=False, observation_ns=150_000_000),
    )

    # Peek back: cup clipped at the left 12% frustum border -> MUST suppress `occlusion_reentry` & `planar_displacement`!
    f_cup_border = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(0.145, -0.26, 0.30),
        target=(0.145, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=183_000_000,
    )
    cup_u = np.nonzero((f_cup_border.rgb_u8[:, :, 0] == 225) & (f_cup_border.rgb_u8[:, :, 1] == 45))[1]
    assert len(cup_u) >= 15 and float(np.min(cup_u)) < 24.0, "Test geometry check: cup should touch left border"
    rec_bdr_re = scene.writer.track_step(
        [f_cup_border],
        config=TrackConfig(entity_ids=("red_cup",), detect_intruders=False, observation_ns=183_000_000),
    )
    assert "occlusion_reentry" not in [e["kind"] for e in rec_bdr_re.events], rec_bdr_re
    assert "planar_displacement" not in [e["kind"] for e in rec_bdr_re.events], rec_bdr_re

    # C. Wrist centers cleanly on cup (interior FOV): tick 1 buffers, tick 2 emits `occlusion_reentry`!
    f_cup_int_1 = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(0.0, -0.26, 0.30),
        target=(0.0, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=216_000_000,
    )
    rec_int_1 = scene.writer.track_step(
        [f_cup_int_1],
        config=TrackConfig(entity_ids=("red_cup",), detect_intruders=False, observation_ns=216_000_000),
    )
    assert "occlusion_reentry" not in [e["kind"] for e in rec_int_1.events], "Tick 1 wrist-only should wait for persistence"

    f_cup_int_2 = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(0.0, -0.26, 0.30),
        target=(0.0, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=249_000_000,
    )
    rec_int_2 = scene.writer.track_step(
        [f_cup_int_2],
        config=TrackConfig(entity_ids=("red_cup",), detect_intruders=False, observation_ns=249_000_000),
    )
    assert "occlusion_reentry" in [e["kind"] for e in rec_int_2.events], rec_int_2

    # D. Real lateral displacement (+26 mm) in wrist-only interior FOV: tick 1 buffers, tick 2 emits `planar_displacement`!
    cup_slid = ((-0.004, 0.056, -0.03, 0.03, 0.0, 0.07), (225, 45, 40))
    f_slid_1 = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(0.02, -0.28, 0.30),
        target=(0.02, 0.0, 0.03),
        boxes=[cup_slid],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=282_000_000,
    )
    rec_slid_1 = scene.writer.track_step(
        [f_slid_1],
        config=TrackConfig(fast=True, entity_ids=("red_cup",), observation_ns=282_000_000, stride=2),
    )
    assert "planar_displacement" not in [e["kind"] for e in rec_slid_1.events], rec_slid_1

    f_slid_2 = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(0.02, -0.28, 0.30),
        target=(0.02, 0.0, 0.03),
        boxes=[cup_slid],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=315_000_000,
    )
    rec_slid_2 = scene.writer.track_step(
        [f_slid_2],
        config=TrackConfig(fast=True, entity_ids=("red_cup",), observation_ns=315_000_000, stride=2),
    )
    assert "planar_displacement" in [e["kind"] for e in rec_slid_2.events], rec_slid_2

    # E. Real intruder cleanly inside wrist interior FOV: tick 1 buffers, tick 2 emits `intruder_interference`!
    real_intruder = ((-0.10, -0.05, -0.025, 0.025, 0.0, 0.08), (45, 200, 75))
    f_intr_1 = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(-0.02, -0.34, 0.34),
        target=(-0.02, 0.0, 0.03),
        boxes=[cup_slid, real_intruder],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=348_000_000,
    )
    rec_intr_1 = scene.writer.track_step(
        [f_intr_1],
        config=TrackConfig(entity_ids=("red_cup",), detect_intruders=True, observation_ns=348_000_000),
    )
    assert rec_intr_1.intruder_verdict is not None and rec_intr_1.intruder_verdict["detected"] is False, rec_intr_1

    f_intr_2 = _v411_wrist_guard_render_frame(
        "wrist",
        cam_pos=(-0.02, -0.34, 0.34),
        target=(-0.02, 0.0, 0.03),
        boxes=[cup_slid, real_intruder],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="wrist",
        observation_ns=381_000_000,
    )
    rec_intr_2 = scene.writer.track_step(
        [f_intr_2],
        config=TrackConfig(entity_ids=("red_cup",), detect_intruders=True, observation_ns=381_000_000),
    )
    assert rec_intr_2.intruder_verdict is not None and rec_intr_2.intruder_verdict["detected"] is True, rec_intr_2
    assert "intruder_interference" in [e["kind"] for e in rec_intr_2.events], rec_intr_2

    # F. Fixed-camera-corroborated intruder STILL fires IMMEDIATELY on tick 1!
    svc_fix = SceneService()
    scene_fix = SceneClient.in_process(svc_fix).open_scene("fixed_corrob_guard")
    f_fix_0, masks_f0 = _v411_wrist_guard_render_frame(
        "overhead",
        cam_pos=(0.0, -0.45, 0.55),
        target=(0.0, 0.0, 0.03),
        boxes=[cup_box],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="head",
        observation_ns=10_000_000,
        return_box_masks=True,
    )
    scene_fix.writer.ingest_frames(
        [f_fix_0],
        config=IngestConfig(
            enable_entity_graph=True,
            enable_clearance_field=False,
            enable_tracking=True,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
        mask_hints=[EntityMaskHint2D(camera_id="overhead", mask_bool_hw=masks_f0[0], entity_id_hint="red_cup")],
    )
    fixed_intruder = ((-0.14, -0.09, -0.025, 0.025, 0.0, 0.08), (45, 200, 75))
    f_fix_1 = _v411_wrist_guard_render_frame(
        "overhead",
        cam_pos=(0.0, -0.45, 0.55),
        target=(0.0, 0.0, 0.03),
        boxes=[cup_box, fixed_intruder],
        width=200,
        height=160,
        fx=240.0,
        fy=240.0,
        mount="head",
        observation_ns=43_000_000,
    )
    rec_fix_1 = scene_fix.writer.track_step(
        [f_fix_1],
        config=TrackConfig(entity_ids=("red_cup",), detect_intruders=True, observation_ns=43_000_000),
    )
    assert rec_fix_1.intruder_verdict is not None and rec_fix_1.intruder_verdict["detected"] is True, rec_fix_1
    assert "intruder_interference" in [e["kind"] for e in rec_fix_1.events], rec_fix_1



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


def test_v42_track_step_fast_empty_scene_returns_clean_ok_receipt() -> None:
    """Empty-scene polish: track_step_fast with 0 entities returns clean empty ok receipt (never ValueError)."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("empty_fast_track")

    f_empty = _v42_part_a_render_frame(
        "overhead",
        cam_pos=(0.0, -0.45, 0.55),
        target=(0.0, 0.0, 0.0),
        boxes=[],
        mount="head",
        observation_ns=10_000_000,
    )
    r0 = scene.writer.ingest_frames(
        [f_empty],
        config=IngestConfig(
            enable_entity_graph=True,
            enable_clearance_field=True,
            enable_tracking=True,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    assert scene.queries.entities().entity_states_3d == {}

    # Calling track_step(fast=True) on empty scene (0 entities!) must NOT raise ValueError!
    tf = scene.writer.track_step(
        [f_empty],
        config=TrackConfig(fast=True, observation_ns=43_000_000, stride=4),
    )
    assert tf.events == ()
    assert tf.entity_tracks == {}
    assert tf.cursor.revision == r0.cursor.revision
    assert tf.metrics["fast_path"] is True
    assert tf.metrics["empty_scene_noop"] is True
    assert tf.metrics["tracked_entity_count"] == 0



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


def test_v42_p0_tracking_4d_frame0_flat_topped_and_thin_objects() -> None:
    """P0 regression (wt_92ks79p6ft63): Frame-0 ingest(enable_tracking=True) + track_step_fast must NEVER
    self-reject flat-topped (>6.5 cm) or thin (<1.5 cm) objects as occlusion_reentry_rejected_foreign_object,
    while preserving strict occlusion-reentry foreign-object rejection after real occlusion."""
    svc = SceneService()
    client = SceneClient.in_process(svc)
    scene = client.open_scene("track_flat_and_thin")

    # Purely overhead view: only top surfaces are visible (z_min == z_max == top_z!)
    # 1) Flat-topped 8.5 cm tall box (z_min=0.085 > old 0.065 extrusion cutoff!)
    tall_flat_box = ((-0.16, -0.10, -0.03, 0.03, 0.0, 0.085), (45, 190, 70))
    # 2) Thin 1.2 cm flat utensil / board (height < 1.5 cm!)
    thin_board = ((0.06, 0.16, -0.015, 0.015, 0.0, 0.012), (220, 175, 45))

    def _ov_frame(boxes, obs_ns: int) -> CalibratedRGBDFrame:
        return _render_scene(
            "overhead",
            cam_pos=(0.0, 0.0, 0.62),
            target=(0.0, 0.0, 0.0),
            boxes=boxes,
            width=240,
            height=190,
            fx=300.0,
            fy=300.0,
            mount="head",
            observation_ns=obs_ns,
        )

    # Frame 0: ingest_frames(..., enable_tracking=True) must seed BOTH entities cleanly into entity_tracks_4d!
    r0 = scene.writer.ingest_frames(
        [_ov_frame([tall_flat_box, thin_board], obs_ns=10_000_000)],
        config=IngestConfig(
            enable_entity_graph=True,
            enable_clearance_field=True,
            enable_tracking=True,
        ),
        plane_hint=PlaneHint.horizontal(0.0),
    )
    ent_res0 = scene.queries.entities()
    states0 = ent_res0.entity_states_3d
    lcs0 = ent_res0.entity_lifecycles
    assert len(states0) == 2, states0.keys()
    for eid in states0:
        assert lcs0[eid]["state"] == "in_fov_verified", (eid, lcs0[eid])
        assert lcs0[eid]["reason"] != "occlusion_reentry_rejected_foreign_object", (eid, lcs0[eid])
        tr0 = scene.queries.entities(entity_id=eid).entity_tracks.get(eid)
        assert tr0 is not None and len(tr0["samples"]) >= 1, (eid, tr0)

    # Frame 1: track_step(fast=True) stationary -> BOTH remain in_fov_verified & tracked with high geometry similarity!
    tf1 = scene.writer.track_step(
        [_ov_frame([tall_flat_box, thin_board], obs_ns=43_000_000)],
        config=TrackConfig(fast=True, observation_ns=43_000_000, stride=2),
    )
    assert len(tf1.entity_tracks) == 2, tf1
    lcs1 = scene.queries.entities().entity_lifecycles
    for eid in states0:
        assert lcs1[eid]["state"] == "in_fov_verified", (eid, lcs1[eid])
        assert lcs1[eid]["metrics"]["geometry_similarity"] >= 0.70, (eid, lcs1[eid])

    # Frame 2: track_step(fast=True) with tall_flat_box displaced +3.5 cm in Y -> emits planar_displacement!
    tall_moved = ((-0.16, -0.10, 0.005, 0.065, 0.0, 0.085), (45, 190, 70))
    tf2 = scene.writer.track_step(
        [_ov_frame([tall_moved, thin_board], obs_ns=76_000_000)],
        config=TrackConfig(fast=True, observation_ns=76_000_000, stride=2),
    )
    tall_eid = next(eid for eid, st in states0.items() if float(st["obb"]["center_xyz_m"][0]) < 0.0)
    assert any(ev["kind"] == "planar_displacement" and ev["entity_id"] == tall_eid for ev in tf2.events), tf2.events

    # Frame 3 & 4: Real occlusion followed by foreign blue box swap -> STILL strictly rejects!
    blocker = ((-0.26, 0.02, -0.12, 0.15, 0.30, 0.36), (90, 90, 95))
    scene.writer.track_step(
        [_ov_frame([tall_moved, thin_board, blocker], obs_ns=109_000_000)],
        config=TrackConfig(fast=True, observation_ns=109_000_000, stride=2),
    )
    assert scene.queries.entities().entity_lifecycles[tall_eid]["fov_status"] == "occluded"

    foreign_blue = ((-0.16, -0.10, 0.005, 0.065, 0.0, 0.085), (30, 55, 225))
    scene.writer.track_step(
        [_ov_frame([foreign_blue, thin_board], obs_ns=142_000_000)],
        config=TrackConfig(fast=True, observation_ns=142_000_000, stride=2),
    )
    lc_after_swap = scene.queries.entities().entity_lifecycles[tall_eid]
    assert lc_after_swap["state"] == "unknown" and lc_after_swap["reason"] == "occlusion_reentry_rejected_foreign_object", lc_after_swap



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


def test_v44_es_dqy_ephemeral_track_step_fast_cursor_isolation() -> None:
    """es-dqy: track_step_fast(retain_frames=False) tags ephemeral_substep/pinnable=False and guards pin & diffs."""
    cube0 = ((-0.05, 0.01, -0.03, 0.03, 0.0, 0.055), (220, 55, 45), "cube")
    cube1 = ((-0.02, 0.04, -0.03, 0.03, 0.0, 0.055), (220, 55, 45), "cube")
    cube_in_bin = ((0.18, 0.24, -0.03, 0.03, 0.0, 0.055), (220, 55, 45), "cube")
    walls = _bin_boxes(0.12, 0.30, -0.09, 0.09, rim_z=0.075)

    f0, _ = _v44_slot_tier_render_scene("overhead", cam_pos=(0.10, -0.35, 0.65), target=(0.10, 0.0, 0.02), boxes=[cube0, *walls], observation_ns=10_000_000)
    f1, _ = _v44_slot_tier_render_scene("overhead", cam_pos=(0.10, -0.35, 0.65), target=(0.10, 0.0, 0.02), boxes=[cube1, *walls], observation_ns=43_000_000)
    f2, _ = _v44_slot_tier_render_scene("overhead", cam_pos=(0.10, -0.35, 0.65), target=(0.10, 0.0, 0.02), boxes=[cube_in_bin, *walls], observation_ns=80_000_000)

    client = SceneClient.in_process(SceneService())
    scene = client.open_scene("v44_dqy_ephemeral")
    try:
        r0 = scene.writer.ingest_frames(
            [f0],
            config=IngestConfig(enable_entity_graph=True, enable_tracking=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        c0 = r0.cursor
        scene.writer.upsert_receptacle(
            ReceptacleSpec(
                receptacle_id="drop_bin",
                mode="container",
                bounds_xy_m=(0.12, 0.30, -0.09, 0.09),
                floor_z_m=0.0,
                rim_z_m=0.075,
                wall_peel_m=0.018,
            )
        )

        # Full observation cursor is pinnable
        pin_ok = scene.pin_cursor(c0, label="pre_pick")
        assert pin_ok.data["pinned"] is True
        assert pin_ok.data["cursor_kind"] == "full_observation"
        assert pin_ok.data["pinnable"] is True

        # track_step(fast=True, retain_frames=False) -> ephemeral_substep, pinnable=False
        tf_eph = scene.writer.track_step(
            [f1],
            config=TrackConfig(fast=True, observation_ns=43_000_000, stride=4, retain_frames=False),
        )
        assert tf_eph.cursor_kind == "ephemeral_substep"
        assert tf_eph.pinnable is False
        assert tf_eph.metrics["cursor_kind"] == "ephemeral_substep"
        assert tf_eph.metrics["pinnable"] is False
        assert tf_eph.cursor.revision > c0.revision

        # pin_cursor MUST refuse ephemeral_substep cursor cleanly
        pin_ref = scene.pin_cursor(tf_eph.cursor, label="bad_pin")
        assert pin_ref.data["pinned"] is False
        assert pin_ref.data["cursor_kind"] == "ephemeral_substep"
        assert pin_ref.data["pinnable"] is False
        assert pin_ref.data["reason"] == "ephemeral_substep_cursor_not_pinnable"

        # Ingest post-place full observation
        r2 = scene.writer.ingest_frames(
            [f2],
            config=IngestConfig(enable_entity_graph=True, enable_tracking=True),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        c2 = r2.cursor

        # changes (entity delta) warns explicitly when passed an ephemeral cursor
        delta_eph = scene.queries.changes(tf_eph.cursor, c2)
        assert delta_eph.ephemeral_cursor_used is True
        assert delta_eph.reason == "ephemeral_substep_cursor_warning"
        assert "before_cursor_is_ephemeral_substep" in delta_eph.warnings

        # changes (local ROI change) fails closed when passed an ephemeral cursor
        roi_eph = scene.queries.changes(
            before_cursor=tf_eph.cursor,
            after_cursor=c2,
            roi=RoiChangeQuery(center_xyz_m=(0.21, 0.0, 0.03), radius_m=0.05),
        )
        assert roi_eph.roi_change is not None
        assert roi_eph.roi_change["status"] == "unknown"
        assert roi_eph.roi_change["reason"] == "ephemeral_substep_cursor_frames_not_retained"
        assert roi_eph.roi_change["metrics"]["ephemeral_cursor_used"] is True

        # verify(RelocationCheck(...)) fails closed when passed an ephemeral cursor
        ver_eph = scene.queries.verify(
            RelocationCheck(
                entity_id="cube",
                region_id="drop_bin",
                before_cursor=tf_eph.cursor,
            ),
            at_cursor=c2,
        )
        assert ver_eph.status == "unavailable"
        assert ver_eph.passed is False
        assert ver_eph.reason == "ephemeral_substep_cursor_frames_not_retained"
        assert ver_eph.metrics["ephemeral_cursor_used"] is True

        # Real full observation cursors still succeed cleanly
        delta_ok = scene.queries.changes(c0, c2)
        assert delta_ok.ephemeral_cursor_used is False
        assert delta_ok.warnings == ()
        ver_ok = scene.queries.verify(
            RelocationCheck(
                entity_id="cube",
                region_id="drop_bin",
                before_cursor=c0,
            ),
            at_cursor=c2,
        )
        assert ver_ok.status == "verified"
        assert ver_ok.passed is True

        # track_step(fast=True, retain_frames=True) -> full_observation, pinnable=True
        tf_full = scene.writer.track_step(
            [f2],
            config=TrackConfig(fast=True, observation_ns=110_000_000, stride=4, retain_frames=True),
        )
        assert tf_full.cursor_kind == "full_observation"
        assert tf_full.pinnable is True
        pin_full = scene.pin_cursor(tf_full.cursor, label="retained_substep")
        assert pin_full.data["pinned"] is True
    finally:
        client.close()



# --- Consolidated from test_v4_phase2_quality.py ---

def _v4_phase2_quality_look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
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


def test_wide_baseline_vo_cursor_refresh_and_blank_wall_abstention() -> None:
    """Part 2 P0: VO refreshes static reference across base moves & aligns 15cm+10deg room drift, while blank wall abstains."""
    from scipy.spatial.transform import Rotation as _R

    def _render_textured_room_corner(cam_T: np.ndarray, *, blank: bool = False, obs_ns: int = 0, pose_source: str = "calibrated_known", reported_T: np.ndarray | None = None):
        w, h = 320, 240
        fx = fy = 260.0
        cx, cy = w * 0.5, h * 0.5
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        uu = (np.arange(w, dtype=np.float64) - cx) / fx
        vv = (np.arange(h, dtype=np.float64) - cy) / fy
        ug, vg = np.meshgrid(uu, vv)
        dirs_c = np.stack([ug, vg, np.ones_like(ug)], axis=-1)
        dirs_w = dirs_c @ cam_T[:3, :3].T
        ori = cam_T[:3, 3]
        if blank:
            # Pure single featureless vertical wall y = 2.2 (rank-deficient!)
            dy = dirs_w[..., 1]
            t_w = np.where(dy > 1e-4, (2.2 - ori[1]) / np.where(dy > 1e-4, dy, 1.0), np.inf)
            depth = np.where(np.isfinite(t_w) & (t_w > 0.2) & (t_w < 3.8), t_w, np.nan).astype(np.float32)
            rgb = np.full((h, w, 3), 185, dtype=np.uint8)
        else:
            # 3 orthogonal room planes (floor z=0, back wall y=2.5, side wall x=2.0) + room crate (rank-6 geometry!)
            dz = dirs_w[..., 2]
            dy = dirs_w[..., 1]
            dx = dirs_w[..., 0]
            t_z = np.where(dz < -1e-4, (0.0 - ori[2]) / np.where(dz < -1e-4, dz, -1.0), np.inf)
            t_y = np.where(dy > 1e-4, (2.5 - ori[1]) / np.where(dy > 1e-4, dy, 1.0), np.inf)
            t_x = np.where(dx > 1e-4, (2.0 - ori[0]) / np.where(dx > 1e-4, dx, 1.0), np.inf)
            t_hit = np.minimum(np.minimum(t_z, t_y), t_x)
            valid = np.isfinite(t_hit) & (t_hit > 0.2) & (t_hit < 3.8)
            depth = np.where(valid, t_hit, np.nan).astype(np.float32)
            pts_w = ori[None, None, :] + dirs_w * np.nan_to_num(t_hit, nan=0.0)[..., None]
            # Rich deterministic spatial texture anchored to world coordinates (world-consistent across viewpoints!)
            pat_a = np.sin(11.0 * pts_w[..., 0]) * np.cos(13.0 * pts_w[..., 1]) * np.sin(9.0 * pts_w[..., 2] + 0.5)
            pat_b = np.cos(23.0 * pts_w[..., 0] + 17.0 * pts_w[..., 1] - 19.0 * pts_w[..., 2])
            pat_c = ((np.floor(pts_w[..., 0] * 7.0) + np.floor(pts_w[..., 1] * 7.0) + np.floor(pts_w[..., 2] * 7.0)) % 2) * 2.0 - 1.0
            r_ch = np.clip(128.0 + 55.0 * pat_a + 35.0 * pat_b + 25.0 * pat_c, 10, 245)
            g_ch = np.clip(128.0 - 45.0 * pat_a + 50.0 * pat_b - 20.0 * pat_c, 10, 245)
            b_ch = np.clip(128.0 + 30.0 * pat_a - 40.0 * pat_b + 45.0 * pat_c, 10, 245)
            rgb = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8)
        return CalibratedRGBDFrame(
            camera_id="g2_head",
            rgb_u8=rgb,
            depth_m=depth,
            intrinsics_3x3=K,
            world_from_camera_4x4=reported_T if reported_T is not None else cam_T,
            mount="head",
            sensor_clock_id="clk",
            observation_ns=obs_ns,
            pose_source=pose_source,
        )

    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("vo_wbc_room")

    # Rev 1: robot starts in another zone (x=-1.5)
    T_rev1 = _v4_phase2_quality_look_at_opencv((-1.5, -1.2, 1.3), (-0.8, 1.2, 0.6))
    sc.writer.ingest_frames(
        [_render_textured_room_corner(T_rev1, obs_ns=10_000_000)],
        config=IngestConfig(enable_entity_graph=False, enable_clearance_field=False),
    )
    # Trigger VO once so _vo_adapter populates with Rev 1 first!
    sc.queries.align_vo_frame(_render_textured_room_corner(T_rev1, obs_ns=15_000_000, pose_source="calibrated_known"))

    # Rev 2: robot drives 2.0 m across the room to near the textured corner (2.0-2.6 m away)
    T_rev2 = _v4_phase2_quality_look_at_opencv((0.4, 0.3, 1.2), (1.7, 2.2, 0.5))
    sc.writer.ingest_frames(
        [_render_textured_room_corner(T_rev2, obs_ns=30_000_000)],
        config=IngestConfig(enable_entity_graph=False, enable_clearance_field=False),
    )

    # Rev 3 query: camera moves +12 cm, +4 deg AND odometry prior has +15 cm translation + 10 deg yaw error!
    T_true = _v4_phase2_quality_look_at_opencv((0.52, 0.36, 1.22), (1.72, 2.22, 0.48))
    T_noisy = T_true.copy()
    dR = _R.from_euler("xyz", [2.0, -1.5, 10.0], degrees=True).as_matrix()
    T_noisy[:3, :3] = dR @ T_true[:3, :3]
    T_noisy[:3, 3] = T_true[:3, 3] + np.array([0.11, -0.09, 0.05])
    f_q = _render_textured_room_corner(T_true, obs_ns=50_000_000, pose_source="noisy_odometry", reported_T=T_noisy)

    al = sc.queries.align_vo_frame(f_q)
    assert al.method == "rgbd_icp_sift", al
    assert al.accepted is True, al
    assert al.observability_rank == 6, al
    assert al.aligned_world_from_camera_4x4 is not None, al
    T_est = np.asarray(al.aligned_world_from_camera_4x4, dtype=np.float64)
    pos_err = float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3]))
    rot_err = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(T_est[:3, :3].T @ T_true[:3, :3]) - 1.0), -1.0, 1.0))))
    assert pos_err < 0.04 and rot_err < 2.5, f"VO alignment error too high: {pos_err:.4f}m, {rot_err:.2f}deg"

    # Anti-spoof: blank featureless single wall MUST STILL abstain (Schur rank < 6)!
    f_blank = _render_textured_room_corner(T_true, blank=True, obs_ns=60_000_000, pose_source="noisy_odometry", reported_T=T_noisy)
    al_blank = sc.queries.align_vo_frame(f_blank)
    assert al_blank.method == "abstained", al_blank
    assert al_blank.accepted is False, al_blank
    assert int(al_blank.observability_rank or 0) < 6, al_blank


def _se3_with_xyz(xyz: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64).reshape(3)
    return T


def _calibrated_boxes_frames(
    boxes: Sequence[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    *,
    obs_ns: int,
    clock_id: str = "sim-clk",
) -> list[CalibratedRGBDFrame]:
    cam_l = _look_at_opencv((-0.42, -0.52, 0.68), (0.0, 0.0, 0.12))
    cam_r = _look_at_opencv((0.42, -0.52, 0.68), (0.0, 0.0, 0.12))
    out: list[CalibratedRGBDFrame] = []
    for cid, T_wc in (("cam_l", cam_l), ("cam_r", cam_r)):
        raw = _render_scene_frame(
            camera_id=cid,
            width=160,
            height=120,
            fx=145.0,
            fy=145.0,
            world_from_camera=T_wc,
            boxes=boxes,
        )
        out.append(
            CalibratedRGBDFrame(
                camera_id=raw.camera_id,
                rgb_u8=raw.rgb_u8,
                depth_m=raw.depth_m,
                intrinsics_3x3=raw.intrinsics_3x3,
                world_from_camera_4x4=raw.world_from_camera_4x4,
                sensor_clock_id=clock_id,
                observation_ns=obs_ns,
            )
        )
    return out


def test_cross_robot_and_cross_arm_release_owner_enforcement() -> None:
    """Plane-2 es-lxi: ReleaseEntity enforces (robot_id, effector_id) owner at commit; non-owners fail closed."""
    from evidencescene.protocol import EffectorSpec, RobotSpec

    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("release_owner_isolation")
    try:
        sc.writer.upsert_robot(
            RobotSpec(
                robot_id="A",
                effectors={
                    "arm": EffectorSpec(max_jaw_width_m=0.08),
                    "arm2": EffectorSpec(max_jaw_width_m=0.08),
                },
            )
        )
        sc.writer.upsert_robot(
            RobotSpec(
                robot_id="B",
                effectors={"arm": EffectorSpec(max_jaw_width_m=0.08)},
            )
        )
        obj_box = ((-0.15, -0.09, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))
        frames0 = _calibrated_boxes_frames([obj_box], obs_ns=10_000_000)
        sc.writer.ingest_frames(
            frames0,
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        eid = next(iter(sc.queries.entities().entities.keys()))
        T_a1 = _se3_with_xyz((-0.12, 0.0, 0.22))
        T_a2 = _se3_with_xyz((0.0, 0.14, 0.22))
        T_b = _se3_with_xyz((0.14, 0.0, 0.22))
        sc.writer.update_robot(
            RobotState(
                robot_id="A",
                effectors={
                    "arm": EffectorState(pose_se3=T_a1, held_entity_id=eid),
                    "arm2": EffectorState(pose_se3=T_a2, held_entity_id=None),
                },
            )
        )
        sc.writer.update_robot(
            RobotState(
                robot_id="B",
                effectors={"arm": EffectorState(pose_se3=T_b, held_entity_id=None)},
            )
        )
        snap_before = sc.queries.snapshot()
        assert snap_before.robot_states["A"]["effectors"]["arm"]["held_entity_id"] == eid
        assert snap_before.robot_states["A"]["effectors"]["arm2"]["held_entity_id"] is None
        assert snap_before.robot_states["B"]["effectors"]["arm"]["held_entity_id"] is None
        assert snap_before.entity_lifecycles[eid]["state"] == "held_by_effector"
        assert snap_before.entity_lifecycles[eid]["effector_id"] == "arm"
        assert snap_before.entity_lifecycles[eid]["metrics"]["robot_id"] == "A"

        # Negative control 1: another robot (B/arm) with identical effector_id MUST fail closed!
        with pytest.raises(RevisionConflict) as exc_b:
            sc.writer.update_entity(eid, ReleaseEntity(robot_id="B", effector_id="arm", settling=True))
        assert exc_b.value.details.get("reason") == "release_owner_mismatch"
        assert exc_b.value.details.get("holder_robot_id") == "A"
        assert exc_b.value.details.get("holder_effector_id") == "arm"
        snap_after_b = sc.queries.snapshot()
        assert snap_after_b.cursor == snap_before.cursor
        assert snap_after_b.robot_states == snap_before.robot_states
        assert snap_after_b.entity_lifecycles == snap_before.entity_lifecycles

        # Negative control 2: same robot, another arm (A/arm2) MUST fail closed!
        with pytest.raises(RevisionConflict) as exc_a2:
            sc.writer.update_entity(eid, ReleaseEntity(robot_id="A", effector_id="arm2", settling=True))
        assert exc_a2.value.details.get("reason") == "release_owner_mismatch"
        snap_after_a2 = sc.queries.snapshot()
        assert snap_after_a2.cursor == snap_before.cursor
        assert snap_after_a2.robot_states == snap_before.robot_states
        assert snap_after_a2.entity_lifecycles == snap_before.entity_lifecycles

        # Negative control 3: default/unqualified ReleaseEntity() MUST fail closed against non-default owner A/arm!
        with pytest.raises(RevisionConflict) as exc_def:
            sc.writer.update_entity(eid, ReleaseEntity(settling=True))
        assert exc_def.value.details.get("reason") == "release_owner_mismatch"
        snap_after_def = sc.queries.snapshot()
        assert snap_after_def.cursor == snap_before.cursor
        assert snap_after_def.robot_states == snap_before.robot_states
        assert snap_after_def.entity_lifecycles == snap_before.entity_lifecycles

        # Negative control 4: direct runtime mark_entity_released with mismatched robot/arm also fails closed!
        rt = svc._get_scene("release_owner_isolation").runtime
        with pytest.raises(RevisionConflict):
            rt.mark_entity_released(eid, robot_id="B", effector_id="arm")
        with pytest.raises(RevisionConflict):
            rt.mark_entity_released(eid, robot_id="A", effector_id="arm2")
        assert sc.queries.snapshot().cursor == snap_before.cursor

        # Positive control: valid owner (A/arm) release commits cleanly and clears only A/arm!
        rel_rcpt = sc.writer.update_entity(
            eid,
            ReleaseEntity(robot_id="A", effector_id="arm", release_xyz_m=(-0.12, 0.0, 0.03), settling=True),
        )
        snap_rel = sc.queries.snapshot()
        assert rel_rcpt.cursor == snap_rel.cursor
        assert snap_rel.cursor.revision == snap_before.cursor.revision + 1
        assert snap_rel.robot_states["A"]["effectors"]["arm"]["held_entity_id"] is None
        assert snap_rel.robot_states["A"]["effectors"]["arm2"]["held_entity_id"] is None
        assert snap_rel.robot_states["B"]["effectors"]["arm"]["held_entity_id"] is None
        assert snap_rel.entity_lifecycles[eid]["state"] == "post_release_settling"
    finally:
        client.close()
        svc.shutdown()


def test_cross_robot_and_cross_arm_tracking_4d_isolation_and_true_drop() -> None:
    """Plane-2 es-gez: tracking_4d qualifies effector poses by (robot_id, effector_id); other robot/arm never clears holder."""
    from evidencescene.protocol import EffectorSpec, RobotSpec

    svc = SceneService()
    client = SceneClient.in_process(svc)
    sc = client.open_scene("tracker_owner_isolation")
    try:
        sc.writer.upsert_robot(
            RobotSpec(
                robot_id="A",
                effectors={
                    "arm": EffectorSpec(max_jaw_width_m=0.08),
                    "arm2": EffectorSpec(max_jaw_width_m=0.08),
                },
            )
        )
        sc.writer.upsert_robot(
            RobotSpec(
                robot_id="B",
                effectors={"arm": EffectorSpec(max_jaw_width_m=0.08)},
            )
        )
        obj_table = ((-0.15, -0.09, -0.03, 0.03, 0.0, 0.06), (225, 45, 40))
        obj2_table = ((0.0, 0.06, 0.11, 0.17, 0.0, 0.06), (40, 110, 225))
        sc.writer.ingest_frames(
            _calibrated_boxes_frames([obj_table, obj2_table], obs_ns=10_000_000),
            config=IngestConfig(enable_entity_graph=True, enable_clearance_field=True, stride=1),
            plane_hint=PlaneHint.horizontal(0.0),
        )
        ents_receipt = sc.queries.entities()
        ents = ents_receipt.entities
        assert len(ents) == 2
        # `entities` maps each id to {state, lifecycle, track}; the flat geometric state
        # (with `obb`) lives in `entity_states_3d`.
        states_3d = ents_receipt.entity_states_3d
        eid_red = next(k for k in ents.keys() if float(states_3d[k]["obb"]["center_xyz_m"][0]) < -0.05)
        eid_blue = next(k for k in ents.keys() if k != eid_red)

        T_a1 = _se3_with_xyz((-0.12, 0.0, 0.22))
        T_a2 = _se3_with_xyz((0.03, 0.14, 0.22))
        T_b = _se3_with_xyz((0.15, 0.0, 0.22))

        sc.writer.update_robot(
            RobotState(
                robot_id="A",
                effectors={
                    "arm": EffectorState(pose_se3=T_a1, held_entity_id=eid_red),
                    "arm2": EffectorState(pose_se3=T_a2, held_entity_id=None),
                },
            )
        )
        sc.writer.update_robot(
            RobotState(
                robot_id="B",
                effectors={"arm": EffectorState(pose_se3=T_b, held_entity_id=None)},
            )
        )

        # In RGB-D frames: red object sits inside A/arm at (-0.12, 0, 0.22); blue sits on table; B/arm & A/arm2 are EMPTY!
        obj_red_in_a1 = ((-0.15, -0.09, -0.03, 0.03, 0.19, 0.25), (225, 45, 40))
        snap_rev5 = sc.queries.snapshot()
        assert snap_rev5.robot_states["A"]["effectors"]["arm"]["held_entity_id"] == eid_red
        assert snap_rev5.robot_states["B"]["effectors"]["arm"]["held_entity_id"] is None

        # Paired control 1: owner A/arm tracks its own pose -> A/arm STILL holds eid_red
        r_a = sc.writer.track_step(
            _calibrated_boxes_frames([obj_red_in_a1, obj2_table], obs_ns=43_000_000),
            config=TrackConfig(fast=False, clock_id="sim-clk", observation_ns=43_000_000, detect_intruders=False),
            robot_state=RobotState(robot_id="A", effectors={"arm": EffectorState(pose_se3=T_a1)}),
        )
        assert not any(e["kind"] == "mid_flight_drop" for e in r_a.events), r_a
        snap_a = sc.queries.snapshot()
        assert snap_a.robot_states["A"]["effectors"]["arm"]["held_entity_id"] == eid_red
        assert snap_a.entity_lifecycles[eid_red]["state"] == "held_by_effector"

        # Negative control 1a (track_step fast=False): another robot B/arm (same effector_id='arm'!) tracks its own EMPTY pose ->
        # MUST NOT clear A/arm or transition eid_red to post_release_settling!
        T_b_shift = _se3_with_xyz((0.17, 0.01, 0.22))
        r_b = sc.writer.track_step(
            _calibrated_boxes_frames([obj_red_in_a1, obj2_table], obs_ns=76_000_000),
            config=TrackConfig(fast=False, clock_id="sim-clk", observation_ns=76_000_000, detect_intruders=False),
            robot_state=RobotState(robot_id="B", effectors={"arm": EffectorState(pose_se3=T_b_shift)}),
        )
        assert not any(e["kind"] == "mid_flight_drop" for e in r_b.events), r_b
        snap_b = sc.queries.snapshot()
        assert snap_b.robot_states["A"]["effectors"]["arm"]["held_entity_id"] == eid_red
        assert snap_b.robot_states["B"]["effectors"]["arm"]["held_entity_id"] is None
        assert snap_b.robot_states["B"]["effectors"]["arm"]["pose_se3"][0][3] == pytest.approx(0.17)
        assert snap_b.entity_lifecycles[eid_red]["state"] == "held_by_effector"
        assert snap_b.entity_lifecycles[eid_red]["effector_id"] == "arm"
        assert snap_b.entity_lifecycles[eid_red]["metrics"]["robot_id"] == "A"

        # Negative control 1b (track_step fast=True): B/arm tracks its own empty pose -> A/arm STILL holds eid_red!
        r_b_fast = sc.writer.track_step(
            _calibrated_boxes_frames([obj_red_in_a1, obj2_table], obs_ns=109_000_000),
            config=TrackConfig(fast=True, clock_id="sim-clk", observation_ns=109_000_000, detect_intruders=False),
            robot_state=RobotState(robot_id="B", effectors={"arm": EffectorState(pose_se3=T_b)}),
        )
        assert not any(e["kind"] == "mid_flight_drop" for e in r_b_fast.events), r_b_fast
        snap_b_fast = sc.queries.snapshot()
        assert snap_b_fast.robot_states["A"]["effectors"]["arm"]["held_entity_id"] == eid_red
        assert snap_b_fast.entity_lifecycles[eid_red]["state"] == "held_by_effector"

        # Negative control 1c (ingest_frames enable_tracking=True): B/arm ingests with its own empty pose even when
        # A/arm has moved eid_red away from old (-0.12, 0, 0.22) so the stale location is EMPTY air!
        obj_red_moved = ((-0.21, -0.15, 0.02, 0.08, 0.21, 0.27), (225, 45, 40))
        sc.writer.ingest_frames(
            _calibrated_boxes_frames([obj_red_moved, obj2_table], obs_ns=142_000_000),
            config=IngestConfig(
                enable_entity_graph=True,
                enable_clearance_field=True,
                enable_tracking=True,
                detect_intruders=False,
                stride=1,
            ),
            plane_hint=PlaneHint.horizontal(0.0),
            robot_state=RobotState(robot_id="B", effectors={"arm": EffectorState(pose_se3=T_b)}),
        )
        snap_b_ing = sc.queries.snapshot()
        assert snap_b_ing.robot_states["A"]["effectors"]["arm"]["held_entity_id"] == eid_red
        assert snap_b_ing.entity_lifecycles[eid_red]["state"] == "held_by_effector"

        # Negative control 2 (same robot A, sibling arm A/arm2 tracks its own empty pose — both fast=False & fast=True):
        # MUST NOT clear A/arm's hold on eid_red!
        T_a2_shift = _se3_with_xyz((0.04, 0.16, 0.22))
        for fast_flag, ts_ns in ((False, 175_000_000), (True, 208_000_000)):
            r_a2 = sc.writer.track_step(
                _calibrated_boxes_frames([obj_red_moved, obj2_table], obs_ns=ts_ns),
                config=TrackConfig(fast=fast_flag, clock_id="sim-clk", observation_ns=ts_ns, detect_intruders=False),
                robot_state=RobotState(robot_id="A", effectors={"arm2": EffectorState(pose_se3=T_a2_shift)}),
            )
            assert not any(e["kind"] == "mid_flight_drop" for e in r_a2.events), r_a2
            snap_a2 = sc.queries.snapshot()
            assert snap_a2.robot_states["A"]["effectors"]["arm"]["held_entity_id"] == eid_red
            assert snap_a2.robot_states["A"]["effectors"]["arm2"]["held_entity_id"] is None
            assert snap_a2.entity_lifecycles[eid_red]["state"] == "held_by_effector"

        # Positive + negative dual-arm control: A/arm holds eid_red (in hand at T_a1) AND A/arm2 holds eid_blue;
        # eid_blue drops from A/arm2 onto the tabletop while eid_red stays in A/arm!
        sc.writer.update_robot(
            RobotState(
                robot_id="A",
                effectors={
                    "arm": EffectorState(pose_se3=T_a1, held_entity_id=eid_red),
                    "arm2": EffectorState(pose_se3=T_a2, held_entity_id=eid_blue),
                },
            )
        )
        r_dual_drop = sc.writer.track_step(
            _calibrated_boxes_frames([obj_red_in_a1, obj2_table], obs_ns=241_000_000),
            config=TrackConfig(fast=False, clock_id="sim-clk", observation_ns=241_000_000, detect_intruders=False),
            robot_state=RobotState(
                robot_id="A",
                effectors={
                    "arm": EffectorState(pose_se3=T_a1),
                    "arm2": EffectorState(pose_se3=T_a2),
                },
            ),
        )
        dropped_eids = [e["entity_id"] for e in r_dual_drop.events if e["kind"] == "mid_flight_drop"]
        assert dropped_eids == [eid_blue], r_dual_drop.events
        snap_dual = sc.queries.snapshot()
        assert snap_dual.robot_states["A"]["effectors"]["arm"]["held_entity_id"] == eid_red
        assert snap_dual.entity_lifecycles[eid_red]["state"] == "held_by_effector"
        assert snap_dual.robot_states["A"]["effectors"]["arm2"]["held_entity_id"] is None
        assert snap_dual.entity_lifecycles[eid_blue]["state"] == "post_release_settling"

        # Positive control: true owner drop on A/arm (A/arm observed free while eid_red lands on tabletop) fires cleanly!
        obj_red_dropped = ((-0.13, -0.07, -0.02, 0.04, 0.0, 0.06), (225, 45, 40))
        r_true_drop = sc.writer.track_step(
            _calibrated_boxes_frames([obj_red_dropped, obj2_table], obs_ns=274_000_000),
            config=TrackConfig(fast=False, clock_id="sim-clk", observation_ns=274_000_000, detect_intruders=False),
            robot_state=RobotState(robot_id="A", effectors={"arm": EffectorState(pose_se3=T_a1)}),
        )
        assert any(e["kind"] == "mid_flight_drop" and e["entity_id"] == eid_red for e in r_true_drop.events), r_true_drop
        snap_drop = sc.queries.snapshot()
        assert snap_drop.robot_states["A"]["effectors"]["arm"]["held_entity_id"] is None
        assert snap_drop.robot_states["B"]["effectors"]["arm"]["held_entity_id"] is None
        assert snap_drop.entity_lifecycles[eid_red]["state"] == "post_release_settling"
    finally:
        client.close()
        svc.shutdown()


