"""Comprehensive tests for EvidenceScene v4 performance budgets & concurrency invariants.

Covers all 6 `v4-performance` Beads issues:
  - es-7xd: M1 RGB-D byte budget, deduplicated buffer sharing, time-window eviction & slow-reader consistency
  - es-ba2: M2 16-object volumetric entity graph & SceneStateDiff tail latency budgets
  - es-6kc: M3 Selective clearance-field cache invalidation, calibration invalidation & historical version reads
  - es-bmu: M3 Immutable VerifiedDepthBuffer per-observation reuse, tamper/conflict preservation & 20-wp swept budgets
  - es-do2: M4 Concurrent mapping + VO + fast track_step (with intruder detection, rebase, stale drop & tail latency)
  - es-jfd: M3/v3.6.1 bimodal <= 5 cm vs > 5 cm ROI boundary parity & asymmetric foreground appearance isolation
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from typing import Any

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

from evidencescene.spatial_relations import CalibratedCameraObservation, SpatialRelationEvaluator
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
from evidencescene.spatial_state import (
    RegisteredDepth,
    RevisionConflict,
    SceneStore,
    SemanticObservation,
    VerifiedDepthBuffer,
    get_depth_verification_count,
    reset_depth_verification_count,
)
from evidencescene.volumetric import CalibratedViewAdapter, Capsule3D, VolumetricClearanceField


def _look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - pos
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_w))) > 0.99:
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(1e-9, float(np.linalg.norm(right)))
    down = np.cross(fwd, right)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = pos
    return T


def _render_box_scene(
    *,
    width: int,
    height: int,
    fx: float,
    fy: float,
    world_from_camera: np.ndarray,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    table_z: float = 0.0,
    table_rgb: tuple[int, int, int] = (185, 178, 168),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cam = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    R = world_from_camera[:3, :3]
    o = world_from_camera[:3, 3]
    dirs_w = dirs_cam @ R.T

    depth = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :] = np.array([40, 45, 52], dtype=np.uint8)

    dz_w = dirs_w[:, :, 2]
    hit_plane = np.abs(dz_w) > 1e-7
    t_plane = np.where(hit_plane, (table_z - o[2]) / np.where(hit_plane, dz_w, 1.0), np.inf)
    px_w = o[0] + np.where(hit_plane, t_plane, 0.0) * dirs_w[:, :, 0]
    py_w = o[1] + np.where(hit_plane, t_plane, 0.0) * dirs_w[:, :, 1]
    valid_p = hit_plane & (t_plane > 0.05) & (t_plane < 2.2) & (np.abs(px_w) <= 0.60) & (np.abs(py_w) <= 0.50)
    depth = np.where(valid_p, t_plane, depth)
    tex = ((np.sin(px_w * 28.0) * np.cos(py_w * 28.0)) * 18.0).astype(np.int16)
    for ch in range(3):
        rgb[:, :, ch] = np.where(valid_p, np.clip(int(table_rgb[ch]) + tex, 0, 255).astype(np.uint8), rgb[:, :, ch])

    for (x0, x1, y0, y1, z0, z1), color in boxes:
        tmin = np.full((height, width), 0.05, dtype=np.float64)
        tmax = np.full((height, width), 3.5, dtype=np.float64)
        for ax, (b0, b1) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            d_ax = dirs_w[:, :, ax]
            o_ax = float(o[ax])
            safe = np.abs(d_ax) > 1e-9
            inv_d = np.where(safe, 1.0 / np.where(safe, d_ax, 1.0), 0.0)
            t1 = np.where(safe, (b0 - o_ax) * inv_d, np.where((o_ax >= b0) & (o_ax <= b1), -np.inf, np.inf))
            t2 = np.where(safe, (b1 - o_ax) * inv_d, np.where((o_ax >= b0) & (o_ax <= b1), np.inf, -np.inf))
            tmin = np.maximum(tmin, np.minimum(t1, t2))
            tmax = np.minimum(tmax, np.maximum(t1, t2))
        hit = (tmax >= tmin) & (tmin < depth)
        if np.any(hit):
            depth = np.where(hit, tmin, depth)
            rgb[hit] = np.array(color, dtype=np.uint8)

    return rgb, np.where(np.isfinite(depth), depth, np.nan).astype(np.float32), K


def test_es_7xd_rgbd_byte_budget_dedup_window_and_slow_reader() -> None:
    """es-7xd: RGB-D history enforces byte budget, time window, deduplicated sharing, and slow-reader consistency."""
    cam_l = _look_at_opencv((-0.40, -0.45, 0.65), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.40, -0.45, 0.65), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    b0 = [((-0.06, 0.06, -0.04, 0.04, 0.0, 0.08), (210, 50, 45))]
    f_dup = [
        RGBDFrameInput(cid, *_render_box_scene(width=320, height=240, fx=260.0, fy=260.0, world_from_camera=T, boxes=b0), T)
        for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))
    ]
    # Single dual-cam 320x240 compact float32+uint8 bundle is ~1.03 MiB; cap at 3.5 MiB (~3 unique bundles)
    byte_cap = int(3.5 * 1024 * 1024)
    window_cap_ns = 1_000_000_000  # 1.0 s
    rt = EvidenceSceneRuntime(
        frame_id="world",
        max_retained_rgbd_revisions=32,
        max_retained_rgbd_bytes=byte_cap,
        max_retained_rgbd_window_ns=window_cap_ns,
    )

    s1 = rt.ingest_rgbd_bundle(f_dup, clock_id="clk", observation_ns=1_000_000_000, plane_hint=plane)
    slow_snap = rt.snapshot()
    assert slow_snap.cursor.revision == 1

    # 12 identical repeated frames within window -> zero extra RAM charged, 100% dedup hit rate!
    for i in range(1, 13):
        rt.ingest_rgbd_bundle(f_dup, clock_id="clk", observation_ns=1_000_000_000 + i * 33_000_000, plane_hint=plane)
    st_dedup = rt.rgbd_retention_stats()
    assert st_dedup["unique_buffers"] == 2
    assert st_dedup["shared_observation_hits"] == 24
    assert st_dedup["retained_bytes"] <= byte_cap
    assert st_dedup["evicted_revisions"] == 0

    # Time-window eviction test: jump forward by 1.5 s (> 1.0 s window)
    rt.ingest_rgbd_bundle(f_dup, clock_id="clk", observation_ns=3_000_000_000, plane_hint=plane)
    st_win = rt.rgbd_retention_stats()
    assert st_win["evicted_for_window"] >= 1
    assert st_win["retained_window_ns"] <= window_cap_ns

    # Byte-budget eviction test: stream 12 truly distinct observations within 0.4 s
    ts = 3_000_000_000
    for i in range(12):
        ts += 33_000_000
        novel = []
        for fr in f_dup:
            rgb_n = fr.rgb_u8.copy()
            rgb_n[0, 0, 0] = (i * 19 + 3) % 251
            novel.append(RGBDFrameInput(fr.camera_id, rgb_n, fr.depth_m, fr.intrinsics_3x3, fr.world_from_camera_4x4))
        rt.ingest_rgbd_bundle(novel, clock_id="clk", observation_ns=ts, plane_hint=plane)
    st_bytes = rt.rgbd_retention_stats()
    assert st_bytes["retained_bytes"] <= byte_cap
    assert st_bytes["evicted_for_bytes"] >= 1
    assert st_bytes["retained_window_ns"] <= window_cap_ns

    # Slow reader snapshot remains intact and immutable; evicted cursor ROI fails closed (`unavailable`), recent cursor works
    assert slow_snap.cursor.revision == 1
    assert "fixed_tabletop" in slow_snap.entity_poses
    evicted_roi = rt.assess_local_roi_change((0.0, 0.0, 0.04), 0.04, before_cursor=s1["cursor"])
    assert evicted_roi["decision"] == "unavailable"
    assert evicted_roi["reason"] == "evicted_rgbd_views_for_cursor"
    head_cur = rt.snapshot().cursor
    prev_cur = {"scene_id": head_cur.scene_id, "epoch": head_cur.epoch, "revision": head_cur.revision - 1}
    retained_roi = rt.assess_local_roi_change((0.0, 0.0, 0.04), 0.04, before_cursor=prev_cur, after_cursor=head_cur)
    assert retained_roi["decision"] in ("unchanged", "changed")


def test_es_bmu_verified_depth_reuse_tamper_and_20wp_swept_budget() -> None:
    """es-bmu: Immutable VerifiedDepthBuffer makes SHA-256 count O(1) per observation and swept 20-wp meets <=2/5 ms."""
    pixels = np.full((480, 640), 1000, dtype=np.uint16)
    digest = hashlib.sha256(pixels.tobytes()).hexdigest()
    binding = RegisteredDepth("cam0_optical", "cal0", digest, (520.0, 520.0, 320.0, 240.0))
    store = SceneStore("world")
    view = SemanticObservation("cam0", "obs_1", "rgbd", "1.0", 640, 480, (), "clk", 100, binding)
    snap = store.publish_semantics(store.snapshot().cursor, view)

    pts = [[0.0, 0.0, 0.45], [0.02, 0.0, 0.50]]
    reset_depth_verification_count()
    vbuf = snap.pin_verified_depth("cam0", "obs_1", pixels)
    assert isinstance(vbuf, VerifiedDepthBuffer)
    assert not vbuf.pixels.flags.writeable
    with pytest.raises(ValueError):
        vbuf.pixels[0, 0] = 999  # Strictly immutable!

    for _ in range(60):
        res = snap.free_space_at_points("cam0", "obs_1", pts, vbuf, minimum_depth_m=0.1, maximum_depth_m=3.0, uncertainty_m=0.02)
        assert res["samples"][0]["status"] == "observed_free"
    assert get_depth_verification_count() == 1  # Strictly independent of query count!

    # Batch API verifies raw ndarray once across multiple per-camera point sets
    reset_depth_verification_count()
    batch_res = snap.free_space_batch(
        [("cam0", "obs_1", pts, pixels) for _ in range(10)],
        minimum_depth_m=0.1,
        maximum_depth_m=3.0,
        uncertainty_m=0.02,
    )
    assert len(batch_res) == 10
    assert get_depth_verification_count() == 1

    # Tamper & observation-mismatch conflict checks remain strictly enforced
    tampered = pixels.copy()
    tampered[5, 5] = 1500
    with pytest.raises(RevisionConflict):
        snap.free_space_at_points("cam0", "obs_1", pts, tampered, minimum_depth_m=0.1, maximum_depth_m=3.0, uncertainty_m=0.02)

    pixels2 = np.full((480, 640), 1200, dtype=np.uint16)
    binding2 = RegisteredDepth("cam0_optical", "cal0", hashlib.sha256(pixels2.tobytes()).hexdigest(), (520.0, 520.0, 320.0, 240.0))
    snap2 = store.publish_semantics(snap.cursor, SemanticObservation("cam0", "obs_2", "rgbd", "1.0", 640, 480, (), "clk", 200, binding2))
    with pytest.raises(RevisionConflict):
        snap2.free_space_at_points("cam0", "obs_2", pts, vbuf, minimum_depth_m=0.1, maximum_depth_m=3.0, uncertainty_m=0.02)

    # SpatialRelationEvaluator reuses pinned VerifiedDepthBuffer across repeated queries (0 extra SHA-256!)
    cam_t = _look_at_opencv((0.0, -0.45, 0.65), (0.0, 0.0, 0.04))
    rgb_s, dep_s, K_s = _render_box_scene(width=160, height=120, fx=140.0, fy=140.0, world_from_camera=cam_t, boxes=[])
    from scipy.spatial.transform import Rotation as _Rot
    qx, qy, qz, qw = _Rot.from_matrix(cam_t[:3, :3]).as_quat()
    obs = CalibratedCameraObservation(
        camera_id="top",
        observation_id="ev_obs_1",
        rgb=rgb_s,
        depth_m=dep_s,
        intrinsics_matrix=K_s,
        camera_position_m=tuple(float(v) for v in cam_t[:3, 3]),
        camera_quaternion_wxyz=(float(qw), float(qx), float(qy), float(qz)),
        sensor_clock_id="clk",
        observation_ns=100,
        camera_convention="opencv",
    )
    ev = SpatialRelationEvaluator("world")
    ev.register_baseline({"top": obs})
    reset_depth_verification_count()
    for _ in range(10):
        cor = ev.assess_approach_clearance((-0.10, 0.0, 0.14), (0.10, 0.0, 0.14), corridor_radius_m=0.025)
        assert cor.decision == "clear"
    assert get_depth_verification_count() == 0

    # 20-waypoint, 0.6 m, 10 mm step swept clearance (clear + occluded): p50 <= 2 ms, p95 <= 5 ms, 0 query SHA-256
    cam_l = _look_at_opencv((-0.45, -0.55, 0.68), (0.0, 0.0, 0.08))
    cam_r = _look_at_opencv((0.45, -0.55, 0.68), (0.0, 0.0, 0.08))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    rt_clear = EvidenceSceneRuntime(frame_id="world")
    rt_clear.ingest_frames(
        [RGBDFrameInput(cid, *_render_box_scene(width=640, height=480, fx=520.0, fy=520.0, world_from_camera=T, boxes=[]), T) for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))],
        clock_id="clk",
        observation_ns=100_000_000,
        plane_hint=plane,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    screen = [((-0.24, 0.24, -0.08, -0.04, 0.0, 0.26), (110, 115, 120))]
    rt_occ = EvidenceSceneRuntime(frame_id="world")
    rt_occ.ingest_frames(
        [RGBDFrameInput(cid, *_render_box_scene(width=640, height=480, fx=520.0, fy=520.0, world_from_camera=T, boxes=screen), T) for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))],
        clock_id="clk",
        observation_ns=100_000_000,
        plane_hint=plane,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )
    xs = np.linspace(-0.30, 0.30, 20)
    wps_clear = [(float(x), -0.14, 0.14) for x in xs]
    wps_occ = [(float(x), 0.12, 0.10) for x in xs]
    cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.06), radius_m=0.018)
    # Warmup
    assert rt_clear.check_swept_clearance(wps_clear, cap, step_m=0.010).decision == "clear"
    assert rt_occ.check_swept_clearance(wps_occ, cap, step_m=0.010).decision == "unknown"

    reset_depth_verification_count()
    c_times, o_times = [], []
    for _ in range(25):
        t0 = time.perf_counter()
        assert rt_clear.check_swept_clearance(wps_clear, cap, step_m=0.010).decision == "clear"
        c_times.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        assert rt_occ.check_swept_clearance(wps_occ, cap, step_m=0.010).decision == "unknown"
        o_times.append((time.perf_counter() - t0) * 1000.0)
    assert get_depth_verification_count() == 0
    scale = _latency_budget_scale()
    assert float(np.percentile(c_times, 50)) <= 2.0 * scale and float(np.percentile(c_times, 95)) <= 5.0 * scale
    assert float(np.percentile(o_times, 50)) <= 2.0 * scale and float(np.percentile(o_times, 95)) <= 5.0 * scale


def test_es_6kc_selective_clearance_invalidation_and_historical_versions() -> None:
    """es-6kc: Static metadata/RGB-D reuse exact version; dynamic removal/entry/recal refresh rays; old cursors read old version."""
    cam_l = _look_at_opencv((-0.40, -0.45, 0.62), (0.0, 0.0, 0.06))
    cam_r = _look_at_opencv((0.40, -0.45, 0.62), (0.0, 0.0, 0.06))
    cam_r_recal = _look_at_opencv((0.46, -0.38, 0.66), (0.0, 0.0, 0.06))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    box = [((-0.04, 0.04, -0.04, 0.04, 0.0, 0.14), (210, 55, 50))]

    def _mk(bxs: list[Any], tr: np.ndarray = cam_r) -> list[RGBDFrameInput]:
        return [
            RGBDFrameInput("cam_l", *_render_box_scene(width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_l, boxes=bxs), cam_l),
            RGBDFrameInput("cam_r", *_render_box_scene(width=320, height=240, fx=260.0, fy=260.0, world_from_camera=tr, boxes=bxs), tr),
        ]

    rt = EvidenceSceneRuntime(frame_id="world")
    f_blk = _mk(box)
    f_clr = _mk([])
    f_recal = _mk([], tr=cam_r_recal)

    s_blk = rt.ingest_frames(f_blk, clock_id="clk", observation_ns=100_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    st0 = rt.clearance_field_cache_stats()
    assert st0["version"] == 1 and st0["rebuild_count"] == 1

    # 8 consecutive pure metadata commits -> 0 clearance rebuilds, identical version
    for i in range(8):
        rt.publish_entity_lifecycle("obj_0", (0.0, 0.0, 0.07), state="in_fov_verified", reason=f"meta_{i}")
    st_meta = rt.clearance_field_cache_stats()
    assert st_meta["rebuild_count"] == 1 and st_meta["version"] == 1
    assert rt.snapshot().clearance_field_ref.owner_version == 1

    # 4 identical static RGB-D frames -> 0 rebuilds, 4 cache hits
    for i in range(4):
        rt.ingest_frames(f_blk, clock_id="clk", observation_ns=200_000_000 + i * 33_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    st_static = rt.clearance_field_cache_stats()
    assert st_static["rebuild_count"] == 1 and st_static["version"] == 1 and st_static["cache_reuse_count"] == 4

    cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.04), radius_m=0.015)
    path = [(-0.16, 0.0, 0.08), (0.16, 0.0, 0.08)]

    # Object removed -> current CLEAR, historical s_blk cursor STILL reads version 1 BLOCKED!
    s_clr = rt.ingest_frames(f_clr, clock_id="clk", observation_ns=500_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    v_now = rt.check_swept_clearance(path, cap)
    v_old = rt.check_swept_clearance(path, cap, cursor=s_blk["cursor"])
    assert v_now.decision == "clear"
    assert v_old.decision == "blocked"
    assert v_old.metrics["clearance_field_version"] == 1
    assert v_now.metrics["clearance_field_version"] == 2

    # Object enters again -> current BLOCKED, historical s_clr cursor STILL reads version 2 CLEAR!
    rt.ingest_frames(f_blk, clock_id="clk", observation_ns=600_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    assert rt.check_swept_clearance(path, cap).decision == "blocked"
    v_mid = rt.check_swept_clearance(path, cap, cursor=s_clr["cursor"])
    assert v_mid.decision == "clear" and v_mid.metrics["clearance_field_version"] == 2

    # Camera calibration change invalidates stale camera voxels and refreshes field
    rt.ingest_frames(f_recal, clock_id="clk", observation_ns=700_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    assert rt.check_swept_clearance(path, cap).decision == "clear"
    assert rt.clearance_field_cache_stats()["calibration_invalidations"] >= 1

    # Incremental RGB-D update budget p50 <= 3.0 ms
    cf = VolumetricClearanceField(voxel_size_m=0.008)
    times = []
    for k in range(20):
        x = -0.10 + 0.01 * k
        rgb, dep, K = _render_box_scene(width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_l, boxes=[((x - 0.03, x + 0.03, -0.03, 0.03, 0.0, 0.10), (200, 70, 50))])
        va = [CalibratedViewAdapter("cam_l", rgb, dep, K, cam_l)]
        t0 = time.perf_counter()
        cf.integrate_views(va, stride=2, carve_free_space=True)
        times.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.percentile(times, 50)) <= 3.0 * _latency_budget_scale()


def test_es_ba2_16_object_entity_graph_and_diff_tail_latency() -> None:
    """es-ba2: 16 active objects across first-build, steady-state & post-occlusion rebuild meet <=6/15 ms and diff <=0.8/2 ms."""
    cam_l = _look_at_opencv((-0.45, -0.58, 0.72), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.45, -0.58, 0.72), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    boxes_16 = []
    for idx in range(16):
        gx, gy = idx % 4, idx // 4
        cx, cy = -0.15 + gx * 0.10, -0.15 + gy * 0.10
        boxes_16.append(((cx - 0.021, cx + 0.021, cy - 0.021, cy + 0.021, 0.0, 0.05), (50 + (idx * 13) % 200, 60 + (idx * 29) % 180, 70 + (idx * 41) % 170)))
    boxes_occ = boxes_16 + [((-0.26, 0.26, -0.27, -0.23, 0.0, 0.24), (110, 110, 115))]

    f_base = [RGBDFrameInput(cid, *_render_box_scene(width=320, height=240, fx=260.0, fy=260.0, world_from_camera=T, boxes=boxes_16), T) for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))]
    f_occ = [RGBDFrameInput(cid, *_render_box_scene(width=320, height=240, fx=260.0, fy=260.0, world_from_camera=T, boxes=boxes_occ), T) for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))]

    rt = EvidenceSceneRuntime(frame_id="world")
    s0 = rt.ingest_frames(f_base, clock_id="clk", observation_ns=100_000_000, stride=2, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=False)
    vg0 = s0["volumetric_graph"]
    assert vg0["entity_count"] == 16
    assert vg0["input_point_count"] > 0 and vg0["candidate_cluster_count"] == 16

    graph_ms = [float(vg0["latency_ms"])]
    diff_ms = []
    ts = 200_000_000
    for i in range(15):
        ts += 33_000_000
        prev_cur = rt.snapshot().cursor
        out = rt.ingest_frames(f_base, clock_id="clk", observation_ns=ts, stride=2, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=False)
        graph_ms.append(float(out["volumetric_graph"]["latency_ms"]))
        td0 = time.perf_counter()
        rt.compute_scene_delta(prev_cur, out["cursor"])
        diff_ms.append((time.perf_counter() - td0) * 1000.0)

    # Post-occlusion rebuild cycles
    for i in range(6):
        ts += 33_000_000
        rt.ingest_frames(f_occ, clock_id="clk", observation_ns=ts, stride=2, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=False)
        ts += 33_000_000
        out_r = rt.ingest_frames(f_base, clock_id="clk", observation_ns=ts, stride=2, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=False)
        graph_ms.append(float(out_r["volumetric_graph"]["latency_ms"]))

    scale = _latency_budget_scale()
    assert float(np.percentile(graph_ms, 50)) <= 6.0 * scale and float(np.percentile(graph_ms, 95)) <= 15.0 * scale
    assert float(np.percentile(diff_ms, 50)) <= 0.8 * scale and float(np.percentile(diff_ms, 95)) <= 2.0 * scale


def test_es_do2_concurrent_mapping_vo_and_track_step_tail_latency() -> None:
    """es-do2: Multi-camera, multi-object concurrent mapping + VO + track_step meets <=4/9 ms with 0 conflicts."""
    cam_l = _look_at_opencv((-0.42, -0.48, 0.64), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.42, -0.48, 0.64), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    static_walls = [
        ((-0.28, 0.42, 0.32, 0.38, 0.0, 0.40), (135, 140, 150)),
        ((-0.44, -0.38, -0.28, 0.24, 0.0, 0.40), (145, 138, 130)),
    ]

    def _mk_boxes(step_i: int, intruder: bool = False) -> list[Any]:
        dx = 0.012 * math.sin(step_i * 0.3)
        bxs = list(static_walls) + [
            ((-0.16 + dx, -0.10 + dx, -0.03, 0.03, 0.0, 0.07), (215, 50, 45)),
            ((0.10, 0.16, -0.03, 0.03, 0.0, 0.07), (45, 175, 85)),
            ((-0.03, 0.03, 0.10, 0.16, 0.0, 0.065), (55, 110, 220)),
            ((-0.03, 0.03, -0.16, -0.10, 0.0, 0.06), (220, 170, 45)),
        ]
        if intruder:
            bxs.append(((0.115, 0.165, 0.115, 0.165, 0.0, 0.09), (210, 40, 200)))
        return bxs

    pool = [
        [RGBDFrameInput(cid, *_render_box_scene(width=320, height=240, fx=260.0, fy=260.0, world_from_camera=T, boxes=_mk_boxes(k, intruder=(k == 6))), T) for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))]
        for k in range(8)
    ]
    T_noisy = cam_l.copy()
    T_noisy[:3, 3] = cam_l[:3, 3] + np.array([0.012, -0.010, 0.006])
    vo_fr = RGBDFrameInput("cam_l", *_render_box_scene(width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_l, boxes=_mk_boxes(0)), T_noisy, pose_source="noisy_odometry")

    rt = EvidenceSceneRuntime(frame_id="world")
    s0 = rt.ingest_frames(pool[0], clock_id="init-clk", observation_ns=100_000_000, stride=2, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=True)
    tracked_eids = [eid for eid, st in s0["entity_states_3d"].items() if max(st["obb"]["extents_xyz_m"]) < 0.25]
    assert len(tracked_eids) == 4
    rt.align_vo_frame(vo_fr)

    stop_ev = threading.Event()
    bg_errors: list[str] = []
    map_ticks = [0]
    vo_ticks = [0]

    def _map_bg() -> None:
        idx = 0
        while not stop_ev.is_set():
            idx += 1
            try:
                rt.ingest_frames(pool[idx % 6], clock_id="map-clk", observation_ns=1_000_000_000 + idx * 120_000_000, stride=2, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=True, drop_stale_observation=True)
                map_ticks[0] += 1
            except Exception as exc:
                bg_errors.append(f"map: {exc!r}")
                break
            stop_ev.wait(0.06)

    def _vo_bg() -> None:
        while not stop_ev.is_set():
            try:
                rt.align_vo_frame(vo_fr)
                vo_ticks[0] += 1
            except Exception as exc:
                bg_errors.append(f"vo: {exc!r}")
                break
            stop_ev.wait(0.05)

    t_m = threading.Thread(target=_map_bg, daemon=True)
    t_v = threading.Thread(target=_vo_bg, daemon=True)
    t_m.start()
    t_v.start()
    time.sleep(0.04)

    lat_ms: list[float] = []
    saw_intruder = False
    for i in range(40):
        t0 = time.perf_counter()
        rec = rt.track_step(pool[i % len(pool)], clock_id="track-clk", observation_ns=2_000_000_000 + (i + 1) * 33_000_000, entity_ids=tracked_eids, detect_intruders=True)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if rec.intruder_verdict.detected:
            saw_intruder = True
        time.sleep(0.010)

    stop_ev.set()
    t_m.join(timeout=2.0)
    t_v.join(timeout=2.0)

    # Verify stale out-of-order tracking & mapping observations are cleanly dropped without throwing
    stale_tr = rt.track_step(pool[0], clock_id="track-clk", observation_ns=1_500_000_000, entity_ids=tracked_eids)
    assert stale_tr.metrics.get("stale_dropped") is True
    stale_map = rt.ingest_frames(pool[0], clock_id="map-clk", observation_ns=500_000_000, plane_hint=plane, drop_stale_observation=True)
    assert stale_map.get("stale_dropped") is True

    cs = rt.concurrency_stats()
    assert not bg_errors, bg_errors
    assert map_ticks[0] >= 2 and vo_ticks[0] >= 2
    assert saw_intruder
    assert cs["revision_conflicts"] == 0
    assert cs["stale_tracking_dropped"] >= 1 and cs["stale_mapping_dropped"] >= 1
    scale = _latency_budget_scale()
    assert float(np.percentile(lat_ms, 50)) <= 4.0 * scale and float(np.percentile(lat_ms, 95)) <= 9.0 * scale


def test_es_jfd_roi_5cm_bimodal_boundary_and_asymmetric_appearance_parity() -> None:
    """es-jfd: <= 5 cm ROI activates bimodal foreground isolation without false change; > 5 cm ROI keeps legacy behavior."""
    cam_top = _look_at_opencv((0.0, -0.35, 0.55), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    rod_and_block = [
        ((-0.002, 0.002, -0.024, 0.024, 0.020, 0.036), (220, 60, 40)),
        ((0.10, 0.18, -0.04, 0.04, 0.0, 0.07), (50, 150, 210)),
    ]
    rgb_b, dep_b, K = _render_box_scene(width=320, height=240, fx=280.0, fy=280.0, world_from_camera=cam_top, boxes=rod_and_block, table_z=0.0, table_rgb=(185, 178, 168))
    rgb_bg, dep_bg, _ = _render_box_scene(width=320, height=240, fx=280.0, fy=280.0, world_from_camera=cam_top, boxes=rod_and_block, table_z=-0.020, table_rgb=(60, 130, 200))

    rt = EvidenceSceneRuntime(frame_id="world")
    sb = rt.ingest_rgbd_bundle([RGBDFrameInput("top", rgb_b, dep_b, K, cam_top)], clock_id="clk", observation_ns=100, plane_hint=plane)
    sbg = rt.ingest_rgbd_bundle([RGBDFrameInput("top", rgb_bg, dep_bg, K, cam_top)], clock_id="clk", observation_ns=200, plane_hint=plane)

    # Inside <= 5 cm boundary (r=0.035): thin rod unchanged despite 2 cm background shift + color flip!
    ver_small = rt.assess_local_roi_change((0.0, 0.0, 0.028), 0.035, before_cursor=sb["cursor"], after_cursor=sbg["cursor"])
    assert ver_small["decision"] == "unchanged", ver_small

    # Outside > 5 cm boundary (r=0.080): legacy non-bimodal full-sphere comparison detects tabletop change!
    ver_large = rt.assess_local_roi_change((0.14, 0.0, 0.05), 0.080, before_cursor=sb["cursor"], after_cursor=sbg["cursor"])
    assert ver_large["decision"] == "changed", ver_large
