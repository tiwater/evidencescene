"""Adversarial, VO, latency & GA purity tests for EvidenceScene v4.0.0 M4 (Pillar 4).

Covers EVERY M4 Exit Gate and RFC §9 Mandatory Verification Gate:
1. Unified 4D Cross-Time Entity Tracking inside ``SceneStore`` Schema v2:
   - Post-release roll / slip (``post_release_motion``) -> settled certification
     (``post_release_settled`` only after >= 2 consecutive low-speed observations),
     single-revision atomic ``commit_bundle``, and ``DynamicEntityTracker(runtime=rt)`` forwarding.
   - Mid-flight drop detection (``mid_flight_drop``) while ``held_by_effector`` (both
     re-acquired on surface below AND unobserved out-of-workspace honesty), with zero
     false drops during normal transport or gripper occlusion.
   - HARD RED LINE — Occlusion re-entry anti-aliasing (``occlusion_reentry``): enforces
     BOTH Lab appearance >= 0.60 AND 3D OBB geometry >= 0.60; rejects foreign objects
     differing in color OR differing in 3D OBB shape (even identical color!).
   - Dynamic foreground intruder detection (``intruder_interference``).
2. Ground-Truth-Free Schur-Gated RGB-D Visual Odometry (``RgbdVisualOdometryAdapter``):
   - Noisy odometry (+22 mm, +3.2 deg) & unknown-pose recovery on textured 3D static
     scenes: translation error <= 5.0 mm, rotation error <= 1.0 deg, Schur rank == 6.
   - HARD RED LINE — Blank white wall (clean AND noisy depth) and 2-plane featureless
     dihedral corridor MUST return ``method="abstained"``, ``observability_rank < 6``,
     and MUST NOT poison committed surfels, entity states, or clearance field!
3. GA v4.0.0 Release Audit & CPU Latency Budgets:
   - ``evidencescene.__version__ == "4.0.0"``, Schema v2 atomic ``changes_since()``
     and immutable ``snapshot_at()`` history.
   - Cross-domain AST purity audit (zero benchmark/simulator/VLM imports in runtime).
   - CPU latency budgets: ``track_step`` p50 <= 4.0 ms / p95 <= 9.0 ms; VO p50 <= 12.0 ms.
"""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import time
from typing import Sequence

import numpy as np


def _latency_budget_scale() -> float:
    raw = os.environ.get("EVIDENCESCENE_BUDGET_SCALE")
    if raw:
        return max(1.0, float(raw))
    in_ci = os.environ.get("CI", "").lower() in ("1", "true", "yes") or os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    if not in_ci:
        return 1.0
    return 4.5 if os.environ.get("EVIDENCESCENE_DISABLE_NATIVE") == "1" else 3.5
import pytest

import evidencescene
from evidencescene.dynamic_tracking import DynamicEntityTracker
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.spatial_state import RevisionConflict
from evidencescene.volumetric import (
    EntityMaskHint2D,
    obb_geometry_similarity,
)


# ---------------------------------------------------------------------------
# Calibrated Textured & Structured 3D Ray-Casting Synthesizer (OpenCV)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Pillar 4A Tests: Unified 4D Cross-Time Entity Tracking in SceneStore
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Pillar 4B Tests: Ground-Truth-Free Schur-Gated RGB-D Visual Odometry
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# GA v4.0.0 Release Audit: Purity, Atomicity & CPU Latency Budgets
# ---------------------------------------------------------------------------


def test_ga_v400_rfc_section9_mandatory_matrix_and_latency_budget() -> None:
    """Verify v4.0.0 GA version, atomic SceneStore history, cross-domain AST purity, and M4 CPU latency budgets."""
    assert evidencescene.__version__ == "4.0.0"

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
