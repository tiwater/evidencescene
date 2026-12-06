"""EvidenceScene v4.0.0 Endurance, Concurrency, Field-Bug Matrix, and Real-Hardware RGB-D Replay Suite.

Designed for clean-room execution on Colab GPU/CPU or local workstations without simulator dependencies.
Verifies:
  A. 1,000-frame RGB-D retention & monotonic per-epoch entity ID soak (es-7xd + es-dgd).
  B. 8-second 3-producer + live-query concurrency soak (es-do2 + es-6kc + es-bmu).
  C. Swept clearance `blocked > unknown > clear` priority matrix across `exclude_mask` prefixes (1e2a34ff).
  D. Precision mating 6-case positive/negative control matrix (es-a49 query-level controls).
  E. Real hardware RealSense 848x480 RGB-D replay (teleop_20260526_122438_0.mcap, zero fabrication).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import evidencescene  # noqa: E402
from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput  # noqa: E402
from evidencescene.volumetric.clearance_field import Capsule3D, VolumetricClearanceField  # noqa: E402
from evidencescene.volumetric.entity_graph import CalibratedViewAdapter  # noqa: E402


def _rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _current_rss_mib() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                return float(int(ln.split()[1])) / 1024.0
    except Exception:
        pass
    return _rss_mib()


def _pct(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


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


def _raycast_frame(
    camera_id: str,
    *,
    width: int,
    height: int,
    fx: float,
    fy: float,
    world_from_camera: np.ndarray,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]] = (),
    bore_plates: list[Any] = (),
    plane_z: float = 0.0,
    exclude_mask: np.ndarray | None = None,
) -> RGBDFrameInput:
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dx = (u - cx) / fx
    dy = (v - cy) / fy
    dz = np.ones_like(dx)
    dirs_c = np.stack([dx, dy, dz], axis=-1)
    R = world_from_camera[:3, :3]
    origin = world_from_camera[:3, 3]
    dirs_w = dirs_c @ R.T

    depth = np.full((height, width), np.nan, dtype=np.float32)
    rgb = np.full((height, width, 3), 135, dtype=np.uint8)
    best_t = np.full((height, width), np.inf, dtype=np.float64)

    # Tabletop plane
    nz = dirs_w[..., 2]
    hit_p = nz < -1e-6
    t_p = np.where(hit_p, (plane_z - origin[2]) / np.where(hit_p, nz, -1.0), np.inf)
    valid_p = hit_p & (t_p > 0.05) & (t_p < 4.0)
    best_t = np.where(valid_p, t_p, best_t)
    depth = np.where(valid_p, t_p.astype(np.float32), depth)
    # Subtle deterministic texture on table
    checker = ((np.floor((origin[0] + best_t * dirs_w[..., 0]) * 25.0).astype(np.int32)
                + np.floor((origin[1] + best_t * dirs_w[..., 1]) * 25.0).astype(np.int32)) & 1) == 0
    rgb[valid_p & checker] = (145, 145, 140)
    rgb[valid_p & (~checker)] = (128, 128, 125)

    def _hit_box(bmin: np.ndarray, bmax: np.ndarray, col: tuple[int, int, int], bore: Any = None) -> None:
        nonlocal best_t, depth, rgb
        inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), 1e12)
        t0 = (bmin[None, None, :] - origin[None, None, :]) * inv_d
        t1 = (bmax[None, None, :] - origin[None, None, :]) * inv_d
        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < best_t) & (tmin < 4.0)
        if bore is not None:
            (bx, by), brad, bdepth, bcol = bore
            hp = origin[None, None, :] + tmin[..., None] * dirs_w
            in_cyl_xy = ((hp[..., 0] - bx) ** 2 + (hp[..., 1] - by) ** 2) <= (brad ** 2)
            top_face = np.abs(hp[..., 2] - bmax[2]) <= 0.0025
            carve = hit & in_cyl_xy & top_face
            if np.any(carve):
                z_floor = bmax[2] - bdepth
                t_fl = (z_floor - origin[2]) / np.where(np.abs(dirs_w[..., 2]) > 1e-6, dirs_w[..., 2], -1.0)
                hp_fl = origin[None, None, :] + t_fl[..., None] * dirs_w
                fl_in = carve & (t_fl > tmin) & (((hp_fl[..., 0] - bx) ** 2 + (hp_fl[..., 1] - by) ** 2) <= (brad ** 2))
                solid_hit = hit & (~carve)
                best_t = np.where(solid_hit, tmin, best_t)
                depth = np.where(solid_hit, tmin.astype(np.float32), depth)
                rgb[solid_hit] = col
                best_t = np.where(fl_in, t_fl, best_t)
                depth = np.where(fl_in, t_fl.astype(np.float32), depth)
                rgb[fl_in] = bcol
                return
        best_t = np.where(hit, tmin, best_t)
        depth = np.where(hit, tmin.astype(np.float32), depth)
        rgb[hit] = col

    for (x0, x1, y0, y1, z0, z1), col in boxes:
        _hit_box(np.array([x0, y0, z0]), np.array([x1, y1, z1]), col)
    for (x0, x1, y0, y1, z0, z1), bxy, brad, bdepth, pcol, bcol in bore_plates:
        _hit_box(np.array([x0, y0, z0]), np.array([x1, y1, z1]), pcol, bore=(bxy, brad, bdepth, bcol))

    return RGBDFrameInput(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth,
        intrinsics_3x3=K,
        world_from_camera_4x4=world_from_camera,
        exclude_mask=exclude_mask,
    )


def suite_a_endurance_retention_and_ids(n_frames: int = 1000) -> dict[str, Any]:
    """1,000-frame RGB-D retention + monotonic entity ID soak (es-7xd + es-dgd)."""
    cam_l = _look_at_opencv((-0.26, -0.34, 0.56), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.26, 0.34, 0.56), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.001)

    # Pre-render 5 compact 320x240 scene templates so the 1,000-frame loop measures runtime, not raycasting
    f_red_a = [
        _raycast_frame("cam_l", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_l,
                       boxes=[((-0.14, -0.06, -0.04, 0.04, 0.0, 0.08), (215, 55, 35))]),
        _raycast_frame("cam_r", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_r,
                       boxes=[((-0.14, -0.06, -0.04, 0.04, 0.0, 0.08), (215, 55, 35))]),
    ]
    f_red_shift = [
        _raycast_frame("cam_l", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_l,
                       boxes=[((-0.10, -0.02, -0.04, 0.04, 0.0, 0.08), (215, 55, 35))]),
        _raycast_frame("cam_r", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_r,
                       boxes=[((-0.10, -0.02, -0.04, 0.04, 0.0, 0.08), (215, 55, 35))]),
    ]
    occ_mask = np.ones((240, 320), dtype=np.bool_)
    f_occ = [
        RGBDFrameInput("cam_l", f_red_shift[0].rgb_u8, f_red_shift[0].depth_m, f_red_shift[0].intrinsics_3x3, cam_l, exclude_mask=occ_mask),
        RGBDFrameInput("cam_r", f_red_shift[1].rgb_u8, f_red_shift[1].depth_m, f_red_shift[1].intrinsics_3x3, cam_r, exclude_mask=occ_mask),
    ]
    f_empty = [
        _raycast_frame("cam_l", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_l, boxes=[]),
        _raycast_frame("cam_r", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_r, boxes=[]),
    ]
    f_blue_b = [
        _raycast_frame("cam_l", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_l,
                       boxes=[((0.08, 0.16, -0.04, 0.04, 0.0, 0.08), (30, 75, 225))]),
        _raycast_frame("cam_r", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_r,
                       boxes=[((0.08, 0.16, -0.04, 0.04, 0.0, 0.08), (30, 75, 225))]),
    ]

    budget_bytes = 24 * 1024 * 1024
    rt = EvidenceSceneRuntime(
        frame_id="world",
        max_retained_rgbd_revisions=16,
        max_retained_rgbd_bytes=budget_bytes,
    )

    gc.collect()
    seen_new_ids: set[str] = set()
    id_reuse_violations = 0
    false_translated_violations = 0
    missed_translated_violations = 0
    occlusion_violations = 0
    budget_violations = 0
    max_retained_bytes_observed = 0
    ingest_ms: list[float] = []
    rss_checkpoints: dict[str, float] = {}

    # 5-step cycle repeated n_frames // 5 times (200 full clear/reappear cycles for 1000 frames)
    n_cycles = max(1, n_frames // 5)
    ts = 10_000_000
    step_idx = 0
    for cyc in range(n_cycles):
        # Slightly perturb pixel [0,0] on novel cycles so dedup doesn't mask real byte-eviction pressure
        def _stamp(pair: list[RGBDFrameInput], tag: int) -> list[RGBDFrameInput]:
            out = []
            for f in pair:
                rgb = f.rgb_u8.copy()
                rgb[0, 0, 0] = (tag * 37) % 251
                rgb[0, 0, 1] = (tag * 73) % 251
                out.append(RGBDFrameInput(f.camera_id, rgb, f.depth_m, f.intrinsics_3x3, f.world_from_camera_4x4, exclude_mask=f.exclude_mask))
            return out

        # Step 0: Red object appears
        ts += 33_000_000
        t0 = time.perf_counter()
        r0 = rt.ingest_frames(_stamp(f_red_a, step_idx), clock_id="soak", observation_ns=ts, stride=2, plane_hint=plane, enable_clearance_field=(cyc % 10 == 0))
        ingest_ms.append((time.perf_counter() - t0) * 1000.0)
        step_idx += 1
        ids0 = list(r0["entity_states_3d"].keys())
        if len(ids0) == 1:
            if ids0[0] in seen_new_ids:
                id_reuse_violations += 1
            seen_new_ids.add(ids0[0])

        # Step 1: Same red object shifts 4 cm -> MUST keep ID and report translated
        ts += 33_000_000
        t0 = time.perf_counter()
        r1 = rt.ingest_frames(_stamp(f_red_shift, step_idx), clock_id="soak", observation_ns=ts, stride=2, plane_hint=plane, enable_clearance_field=False)
        ingest_ms.append((time.perf_counter() - t0) * 1000.0)
        step_idx += 1
        d01 = rt.compute_scene_delta(r0["cursor"], r1["cursor"])
        if len(ids0) == 1:
            ed = d01.entity_deltas.get(ids0[0])
            if ed is None or ed.delta_class != "translated":
                missed_translated_violations += 1

        # Step 2: Fully masked/occluded -> MUST keep occluded_unknown
        ts += 33_000_000
        t0 = time.perf_counter()
        r2 = rt.ingest_frames(_stamp(f_occ, step_idx), clock_id="soak", observation_ns=ts, stride=2, plane_hint=plane, enable_clearance_field=False)
        ingest_ms.append((time.perf_counter() - t0) * 1000.0)
        step_idx += 1
        d12 = rt.compute_scene_delta(r1["cursor"], r2["cursor"])
        if len(ids0) == 1:
            ed_occ = d12.entity_deltas.get(ids0[0])
            if ed_occ is None or ed_occ.delta_class != "occluded_unknown":
                occlusion_violations += 1

        # Step 3: Table cleared empty -> observed_free
        ts += 33_000_000
        t0 = time.perf_counter()
        r3 = rt.ingest_frames(_stamp(f_empty, step_idx), clock_id="soak", observation_ns=ts, stride=2, plane_hint=plane, enable_clearance_field=False)
        ingest_ms.append((time.perf_counter() - t0) * 1000.0)
        step_idx += 1

        # Step 4: New blue object enters on opposite side -> MUST get fresh ID and delta(r0->r4) MUST NOT be translated
        ts += 33_000_000
        t0 = time.perf_counter()
        r4 = rt.ingest_frames(_stamp(f_blue_b, step_idx), clock_id="soak", observation_ns=ts, stride=2, plane_hint=plane, enable_clearance_field=False)
        ingest_ms.append((time.perf_counter() - t0) * 1000.0)
        step_idx += 1
        ids4 = list(r4["entity_states_3d"].keys())
        if len(ids4) == 1:
            if ids4[0] in seen_new_ids:
                id_reuse_violations += 1
            seen_new_ids.add(ids4[0])
        d04 = rt.compute_scene_delta(r0["cursor"], r4["cursor"])
        for ed in d04.entity_deltas.values():
            if ed.delta_class in ("translated", "translated_and_rotated"):
                false_translated_violations += 1

        # Clear empty again before next cycle's red object appears
        stats = rt.rgbd_retention_stats()
        max_retained_bytes_observed = max(max_retained_bytes_observed, int(stats["retained_bytes"]))
        if int(stats["retained_bytes"]) > budget_bytes:
            budget_violations += 1
        if step_idx in (100, 250, 500, 750, n_cycles * 5):
            rss_checkpoints[f"frame_{step_idx}"] = round(_current_rss_mib(), 2)

        ts += 33_000_000
        rt.ingest_frames(_stamp(f_empty, step_idx + 10000), clock_id="soak", observation_ns=ts, stride=2, plane_hint=plane, enable_clearance_field=False)

    final_stats = rt.rgbd_retention_stats()
    rss_vals = list(rss_checkpoints.values())
    rss_drift_mib = round(rss_vals[-1] - rss_vals[1], 2) if len(rss_vals) >= 2 else 0.0
    passed = (
        id_reuse_violations == 0
        and false_translated_violations == 0
        and missed_translated_violations == 0
        and occlusion_violations == 0
        and budget_violations == 0
        and len(seen_new_ids) == 2 * n_cycles
        and rss_drift_mib <= 40.0
    )
    return {
        "passed": passed,
        "frames_measured": len(ingest_ms),
        "total_commits": int(rt.snapshot().cursor.revision),
        "unique_entity_ids_issued": len(seen_new_ids),
        "id_reuse_violations": id_reuse_violations,
        "false_translated_violations": false_translated_violations,
        "missed_translated_violations": missed_translated_violations,
        "occlusion_violations": occlusion_violations,
        "budget_violations": budget_violations,
        "max_retained_bytes_mib": round(max_retained_bytes_observed / (1024 * 1024), 3),
        "budget_mib": round(budget_bytes / (1024 * 1024), 2),
        "final_retention_stats": final_stats,
        "ingest_latency": _pct(ingest_ms),
        "rss_checkpoints_mib": rss_checkpoints,
        "rss_drift_after_warmup_mib": rss_drift_mib,
    }


def suite_b_concurrency_soak(duration_s: float = 6.0) -> dict[str, Any]:
    """3-producer (mapping 6Hz + VO 10Hz + 4D track 30Hz) + live read-only clearance/delta/mating soak."""
    cam_l = _look_at_opencv((-0.26, -0.34, 0.56), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.26, 0.34, 0.56), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.001)
    objs = [
        ((-0.14, -0.08, -0.03, 0.03, 0.0, 0.07), (210, 50, 40)),
        ((-0.03, 0.03, -0.03, 0.03, 0.0, 0.07), (40, 180, 70)),
        ((0.08, 0.14, -0.03, 0.03, 0.0, 0.07), (40, 90, 220)),
        ((0.00, 0.06, 0.08, 0.14, 0.0, 0.06), (220, 180, 40)),
    ]
    frames = [
        _raycast_frame("cam_l", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_l, boxes=objs),
        _raycast_frame("cam_r", width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_r, boxes=objs),
    ]
    rt = EvidenceSceneRuntime(frame_id="world")
    r0 = rt.ingest_frames(frames, clock_id="soak-map", observation_ns=10_000_000, stride=2, plane_hint=plane)
    first_cursor = r0["cursor"]
    vo_frame = RGBDFrameInput(
        camera_id=frames[0].camera_id,
        rgb_u8=frames[0].rgb_u8,
        depth_m=frames[0].depth_m,
        intrinsics_3x3=frames[0].intrinsics_3x3,
        world_from_camera_4x4=frames[0].world_from_camera_4x4,
        pose_source="noisy_odometry",
    )

    stop = threading.Event()
    errors: list[str] = []
    track_ms: list[float] = []
    map_ms: list[float] = []
    vo_ms: list[float] = []
    query_ms: list[float] = []

    def _w_map() -> None:
        i = 0
        while not stop.is_set():
            i += 1
            t0 = time.perf_counter()
            try:
                rt.ingest_frames(frames, clock_id="soak-map", observation_ns=10_000_000 + i * 166_000_000, stride=2, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=True)
                map_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"map:{type(exc).__name__}:{exc}")
            time.sleep(max(0.0, 0.166 - (time.perf_counter() - t0)))

    def _w_vo() -> None:
        while not stop.is_set():
            t0 = time.perf_counter()
            try:
                rt.align_vo_frame(vo_frame)
                vo_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"vo:{type(exc).__name__}:{exc}")
            time.sleep(max(0.0, 0.100 - (time.perf_counter() - t0)))

    def _w_track() -> None:
        i = 0
        while not stop.is_set():
            i += 1
            t0 = time.perf_counter()
            try:
                rt.track_step(frames, clock_id="soak-trk", observation_ns=10_000_000 + i * 33_000_000, detect_intruders=True)
                track_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"track:{type(exc).__name__}:{exc}")
            time.sleep(max(0.0, 0.033 - (time.perf_counter() - t0)))

    def _w_reader() -> None:
        wps = [(-0.20, -0.15, 0.25), (0.0, -0.10, 0.25), (0.20, -0.15, 0.25)]
        cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), 0.025)
        while not stop.is_set():
            t0 = time.perf_counter()
            try:
                cur = rt.snapshot().cursor
                rt.check_swept_clearance(wps, cap, step_m=0.02)
                rt.compute_scene_delta(first_cursor, cur)
                query_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"reader:{type(exc).__name__}:{exc}")
            time.sleep(0.02)

    threads = [threading.Thread(target=fn, daemon=True) for fn in (_w_map, _w_vo, _w_track, _w_reader)]
    for th in threads:
        th.start()
    time.sleep(duration_s)
    stop.set()
    for th in threads:
        th.join(timeout=5.0)

    counters = dict(rt._concurrency_counters)
    alive_stuck = sum(1 for th in threads if th.is_alive())
    trk_stats = _pct(track_ms)
    passed = (
        len(errors) == 0
        and alive_stuck == 0
        and counters.get("revision_conflicts", 0) == 0
        and trk_stats["count"] >= 50
        and len(map_ms) >= 10
        and len(query_ms) >= 50
    )
    return {
        "passed": passed,
        "duration_s": duration_s,
        "errors": errors[:10],
        "stuck_threads": alive_stuck,
        "track_step": trk_stats,
        "mapping": _pct(map_ms),
        "vo": _pct(vo_ms),
        "live_queries": _pct(query_ms),
        "concurrency_counters": counters,
    }


def suite_c_swept_clearance_priority() -> dict[str, Any]:
    """Verify strict blocked > unknown > clear across exclude_mask prefixes (1e2a34ff)."""
    cam = _look_at_opencv((0.0, -0.55, 0.55), (0.0, 0.0, 0.10))
    obstacle = ((0.06, 0.14, -0.05, 0.05, 0.0, 0.22), (200, 70, 50))
    f_base = _raycast_frame("cam", width=200, height=160, fx=220.0, fy=220.0, world_from_camera=cam, boxes=[obstacle])

    # Mask left half of image so waypoints[0] at x=-0.12 sits inside an unobserved masked zone
    excl = np.zeros((160, 200), dtype=np.bool_)
    excl[:, :95] = True
    f_masked = RGBDFrameInput("cam", f_base.rgb_u8, f_base.depth_m, f_base.intrinsics_3x3, cam, exclude_mask=excl)

    rt = EvidenceSceneRuntime(frame_id="world")
    rt.ingest_frames([f_masked], clock_id="c", observation_ns=10_000_000, stride=1, enable_entity_graph=False, enable_clearance_field=True)

    cap25 = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.01), 0.025)
    cap20 = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.01), 0.020)
    # Case 1: seg0 unknown -> seg1 hits obstacle -> MUST be blocked, hint=None, safe_travel <= unknown boundary
    v1 = rt.check_swept_clearance([(-0.14, 0.0, 0.12), (-0.02, 0.0, 0.12), (0.12, 0.0, 0.12)], cap25, step_m=0.01)
    # Case 2: single segment passing through unknown prefix directly into obstacle -> MUST be blocked
    v2 = rt.check_swept_clearance([(-0.14, 0.0, 0.12), (0.12, 0.0, 0.12)], cap25, step_m=0.01)
    # Case 3: path strictly in unknown masked region with NO obstacle -> MUST be unknown with reobservation_hint
    v3 = rt.check_swept_clearance([(-0.16, 0.0, 0.12), (-0.08, 0.0, 0.12)], cap25, step_m=0.01)
    # Case 4: clear elevated path above obstacle -> MUST be clear
    v4 = rt.check_swept_clearance([(0.02, 0.0, 0.34), (0.12, 0.0, 0.34)], cap20, step_m=0.01)

    checks = {
        "seg0_unknown_seg1_blocked": {
            "decision": v1.decision,
            "reobservation_hint_none": v1.reobservation_hint is None,
            "safe_travel_m": round(float(v1.safe_travel_distance_m), 4),
            "passed": v1.decision == "blocked" and v1.reobservation_hint is None,
        },
        "single_seg_unknown_then_blocked": {
            "decision": v2.decision,
            "reobservation_hint_none": v2.reobservation_hint is None,
            "safe_travel_m": round(float(v2.safe_travel_distance_m), 4),
            "passed": v2.decision == "blocked" and v2.reobservation_hint is None,
        },
        "pure_unknown_with_hint": {
            "decision": v3.decision,
            "has_hint": v3.reobservation_hint is not None,
            "passed": v3.decision == "unknown" and v3.reobservation_hint is not None,
        },
        "clear_above_obstacle": {
            "decision": v4.decision,
            "passed": v4.decision == "clear",
        },
    }
    return {"passed": all(c["passed"] for c in checks.values()), "cases": checks}


def suite_d_precision_mating_controls() -> dict[str, Any]:
    """Run all 6 precision mating positive/negative controls (es-a49 query-level checks)."""
    rt = EvidenceSceneRuntime(frame_id="world")
    plate = (-0.05, 0.05, -0.05, 0.05, 0.05, 0.10)
    plate_rgb = (190, 190, 195)
    bore = (plate, (0.0, 0.0), 0.010, 0.025, plate_rgb, (50, 50, 55))
    roi = ((0.0, 0.0, 0.10), 0.028)
    aligned_peg = {"tip_xyz_m": (0.0, 0.0, 0.080), "axis_unit_xyz": (0.0, 0.0, -1.0), "diameter_m": 0.016}

    def _ingest(ts_ns: int, *, boxes=(), bore_plates=(), occ: bool = False) -> None:
        frames = []
        for cid, pos in (("left", (0.0, -0.04, 0.48)), ("right", (0.05, 0.03, 0.48))):
            bxs = list(boxes)
            if occ:
                bxs.append(((-0.04, 0.04, -0.04, 0.04, 0.22, 0.25), (120, 120, 120)))
            frames.append(
                _raycast_frame(
                    cid, width=240, height=240, fx=380.0, fy=380.0,
                    world_from_camera=_look_at_opencv(pos, roi[0]),
                    boxes=bxs, bore_plates=list(bore_plates), plane_z=0.0,
                )
            )
        rt.ingest_frames(frames, clock_id="fixture", observation_ns=ts_ns, enable_entity_graph=False, enable_clearance_field=False)

    _ingest(10_000_000, bore_plates=[bore])
    opening = rt.measure_precision_feature(*roi, expected_kind="bore_hole")
    v_normal = rt.assess_mating_alignment(aligned_peg, opening, target_insertion_depth_m=0.020)
    v_oversized = rt.assess_mating_alignment({**aligned_peg, "diameter_m": 0.030}, opening, target_insertion_depth_m=0.020)
    v_radial = rt.assess_mating_alignment({**aligned_peg, "tip_xyz_m": (0.0028, 0.0, 0.080)}, opening, target_insertion_depth_m=0.020)

    # Stale feature check after revision advances
    rod = replace(opening, kind="thin_rod", primary_size_m=0.016, secondary_size_m=0.040)
    _ingest(15_000_000, bore_plates=[bore])
    v_stale_male = rt.assess_mating_alignment(rod, roi, target_insertion_depth_m=0.020)

    # Solid plate (no bore cavity!) check
    _ingest(20_000_000, boxes=[(plate, plate_rgb)])
    v_solid_plate = rt.assess_mating_alignment(aligned_peg, roi, target_insertion_depth_m=0.020)

    # Occluded seam check
    _ingest(25_000_000, bore_plates=[bore], occ=True)
    v_occluded = rt.assess_mating_alignment(aligned_peg, roi, target_insertion_depth_m=0.020)

    cases = {
        "normal_pin": {"decision": v_normal.decision, "expected": "seated", "passed": v_normal.decision == "seated", "latency_ms": round(v_normal.latency_ms, 3)},
        "oversized_pin": {"decision": v_oversized.decision, "expected": "blocked", "passed": v_oversized.decision == "blocked", "clearance_m": v_oversized.estimated_clearance_m},
        "radial_offset_gt_clearance": {"decision": v_radial.decision, "expected": "misaligned", "passed": v_radial.decision == "misaligned", "radial_offset_m": v_radial.radial_offset_m, "clearance_m": v_radial.estimated_clearance_m},
        "stale_male_cursor": {"decision": v_stale_male.decision, "reason": v_stale_male.reason, "expected": "unknown", "passed": v_stale_male.decision == "unknown"},
        "solid_plate_no_bore": {"decision": v_solid_plate.decision, "reason": v_solid_plate.reason, "expected": "unknown", "passed": v_solid_plate.decision == "unknown"},
        "occluded_seam": {"decision": v_occluded.decision, "reason": v_occluded.reason, "expected": "unknown", "passed": v_occluded.decision == "unknown"},
    }
    return {"passed": all(c["passed"] for c in cases.values()), "cases": cases}


def _fit_dominant_plane_ransac(pts: np.ndarray, *, seed: int = 0) -> tuple[np.ndarray, float]:
    """Fit dominant plane (normal, offset) on real RealSense point cloud to define camera-local upright frame."""
    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    if n_pts < 50:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64), 0.0
    sub = pts[rng.choice(n_pts, size=min(n_pts, 4000), replace=False)]
    best_inliers = -1
    best_n = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    best_d = 0.0
    for _ in range(180):
        idx = rng.choice(len(sub), size=3, replace=False)
        p0, p1, p2 = sub[idx[0]], sub[idx[1]], sub[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        nrm = float(np.linalg.norm(n))
        if nrm < 1e-6:
            continue
        n /= nrm
        # Orient normal toward camera origin (camera at 0 looking along +Z, so dot(n, -p0) > 0)
        if float(np.dot(n, -p0)) < 0.0:
            n = -n
        d = -float(np.dot(n, p0))
        inl = int(np.sum(np.abs(sub @ n + d) <= 0.015))
        if inl > best_inliers:
            best_inliers = inl
            best_n, best_d = n, d
    # Refine with SVD on inliers
    mask = np.abs(sub @ best_n + best_d) <= 0.015
    if int(np.sum(mask)) >= 20:
        inl_pts = sub[mask]
        ctr = inl_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(inl_pts - ctr, full_matrices=False)
        n = vt[-1]
        if float(np.dot(n, -ctr)) < 0.0:
            n = -n
        d = -float(np.dot(n, ctr))
        return n, d
    return best_n, best_d


def suite_e_real_realsense_replay(npz_path: Path) -> dict[str, Any]:
    """Replay real 848x480 hardware RealSense RGB-D frames through EvidenceScene v4.0.0."""
    data = np.load(npz_path, allow_pickle=False)
    timestamps = data["timestamps_ns"]
    reg_cfg = json.loads(str(data["calibration_json"]))
    source_file = str(data["source_file"])
    n_frames = len(timestamps)

    def _cam_K(cam_key: str) -> np.ndarray:
        ci = reg_cfg["cameras"][cam_key]["depth_camera_info"]
        return np.array(
            [[float(ci["fx"]), 0.0, float(ci["cx"])], [0.0, float(ci["fy"]), float(ci["cy"])], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    K_chest = _cam_K("chest")
    K_head = _cam_K("head")

    def _decode_frame(idx: int, cam_key: str) -> tuple[np.ndarray, np.ndarray]:
        jpg_arr = data[f"f{idx:02d}_{cam_key}_rgb_jpg"]
        png_arr = data[f"f{idx:02d}_{cam_key}_depth_png"]
        bgr = cv2.imdecode(jpg_arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        d_mm = cv2.imdecode(png_arr, cv2.IMREAD_UNCHANGED)
        depth_m = np.where((d_mm > 150) & (d_mm < 2500), d_mm.astype(np.float32) * 0.001, np.nan).astype(np.float32)
        return rgb, depth_m

    # Establish upright camera-local world frame from real frame-0 chest tabletop plane via RANSAC
    rgb0, d0 = _decode_frame(0, "chest")
    H, W = d0.shape
    u_g, v_g = np.meshgrid(np.arange(0, W, 4, dtype=np.float64), np.arange(0, H, 4, dtype=np.float64))
    z_sub = d0[::4, ::4].astype(np.float64)
    val0 = np.isfinite(z_sub) & (z_sub > 0.25) & (z_sub < 1.8)
    pts0 = np.column_stack([
        (u_g[val0] - K_chest[0, 2]) * z_sub[val0] / K_chest[0, 0],
        (v_g[val0] - K_chest[1, 2]) * z_sub[val0] / K_chest[1, 1],
        z_sub[val0],
    ])
    n_cam, d_cam = _fit_dominant_plane_ransac(pts0)
    # Build orthonormal world_from_camera where plane normal maps to +Z_world and plane lies at z_world = 0
    z_axis_cam = n_cam / max(1e-9, float(np.linalg.norm(n_cam)))
    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref_x, z_axis_cam))) > 0.9:
        ref_x = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis_cam = ref_x - float(np.dot(ref_x, z_axis_cam)) * z_axis_cam
    x_axis_cam /= max(1e-9, float(np.linalg.norm(x_axis_cam)))
    y_axis_cam = np.cross(z_axis_cam, x_axis_cam)
    R_wc = np.vstack([x_axis_cam, y_axis_cam, z_axis_cam])  # rows map cam -> world
    if float(np.linalg.det(R_wc)) < 0.0:
        R_wc[1] *= -1.0
    # Point on plane p_p = -d_cam * n_cam -> world z = 0 => t_wc[2] = d_cam
    t_wc = np.array([0.0, 0.0, float(d_cam)], dtype=np.float64)
    T_wc_chest = np.eye(4, dtype=np.float64)
    T_wc_chest[:3, :3] = R_wc
    T_wc_chest[:3, 3] = t_wc

    # 1. Run full v4 EvidenceSceneRuntime replay on all 32 real 848x480 chest frames
    rt = EvidenceSceneRuntime(
        frame_id="chest_tabletop_local",
        max_retained_rgbd_revisions=16,
        max_retained_rgbd_bytes=48 * 1024 * 1024,
    )
    plane_hint = PlaneHint(owner_id="measured_tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.008)

    ingest_ms: list[float] = []
    graph_ms: list[float] = []
    delta_ms: list[float] = []
    clearance_ms: list[float] = []
    track_ms: list[float] = []
    roi_ms: list[float] = []
    entity_counts: list[int] = []
    delta_class_hist: dict[str, int] = {}
    clearance_hist: dict[str, int] = {}
    roi_hist: dict[str, int] = {}
    valid_depth_fracs: list[float] = []
    cursors: list[dict[str, Any]] = []

    for i in range(n_frames):
        rgb, depth_m = _decode_frame(i, "chest")
        valid_depth_fracs.append(float(np.mean(np.isfinite(depth_m))))
        frame = RGBDFrameInput(
            camera_id="chest_depth_cam",
            rgb_u8=rgb,
            depth_m=depth_m,
            intrinsics_3x3=K_chest,
            world_from_camera_4x4=T_wc_chest,
        )
        t0 = time.perf_counter()
        out = rt.ingest_frames(
            [frame],
            clock_id="realsense_chest",
            observation_ns=int(timestamps[i]),
            evidence_source="sensor",
            stride=3,
            plane_hint=plane_hint,
            enable_entity_graph=True,
            enable_clearance_field=True,
        )
        ingest_ms.append((time.perf_counter() - t0) * 1000.0)
        vg = out.get("volumetric_graph") or {}
        if "latency_ms" in vg:
            graph_ms.append(float(vg["latency_ms"]))
        entity_counts.append(len(out["entity_states_3d"]))
        cursors.append(out["cursor"])

        # Track step on real frame
        tt0 = time.perf_counter()
        rt.track_step([frame], clock_id="realsense_chest_trk", observation_ns=int(timestamps[i]) + 1_000_000, detect_intruders=True)
        track_ms.append((time.perf_counter() - tt0) * 1000.0)

        # Swept clearance query across workspace corridor 0.15 m above measured plane
        tc0 = time.perf_counter()
        cap_ws = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), 0.03)
        cv = rt.check_swept_clearance([(-0.20, 0.25, 0.15), (0.0, 0.25, 0.15), (0.20, 0.25, 0.15)], cap_ws, step_m=0.015)
        clearance_ms.append((time.perf_counter() - tc0) * 1000.0)
        clearance_hist[cv.decision] = clearance_hist.get(cv.decision, 0) + 1

        if i > 0:
            td0 = time.perf_counter()
            d = rt.compute_scene_delta(cursors[i - 1], cursors[i])
            delta_ms.append((time.perf_counter() - td0) * 1000.0)
            for ed in d.entity_deltas.values():
                delta_class_hist[ed.delta_class] = delta_class_hist.get(ed.delta_class, 0) + 1

            tr0 = time.perf_counter()
            rv = rt.assess_local_roi_change(
                roi_center_xyz_m=(0.0, 0.25, 0.06),
                radius_m=0.08,
                before_cursor=cursors[i - 1],
                after_cursor=cursors[i],
            )
            roi_ms.append((time.perf_counter() - tr0) * 1000.0)
            roi_hist[rv["decision"]] = roi_hist.get(rv["decision"], 0) + 1

    # 2. Run Schur-gated RGB-D VO across all 32 real 848x480 head_depth_cam frames
    rt_vo = EvidenceSceneRuntime(frame_id="head_local", max_retained_rgbd_revisions=8, max_retained_rgbd_bytes=32 * 1024 * 1024)
    T_id = np.eye(4, dtype=np.float64)
    vo_ms: list[float] = []
    vo_method_hist: dict[str, int] = {}
    vo_obs_hist: dict[str, int] = {}
    vo_inliers: list[int] = []
    for i in range(n_frames):
        rgb_h, depth_h = _decode_frame(i, "head")
        fh = RGBDFrameInput("head_depth_cam", rgb_h, depth_h, K_head, T_id, pose_source="calibrated_known" if i == 0 else "noisy_odometry")
        if i == 0:
            rt_vo.ingest_frames([fh], clock_id="realsense_head", observation_ns=int(timestamps[0]), evidence_source="sensor", stride=4, enable_entity_graph=False, enable_clearance_field=False)
        else:
            tv0 = time.perf_counter()
            al = rt_vo.align_vo_frame(fh)
            vo_ms.append((time.perf_counter() - tv0) * 1000.0)
            vo_method_hist[al.method] = vo_method_hist.get(al.method, 0) + 1
            vo_obs_hist[al.observability_status] = vo_obs_hist.get(al.observability_status, 0) + 1
            vo_inliers.append(int(al.inlier_count))

    ret_stats = rt.rgbd_retention_stats()
    passed = (
        len(ingest_ms) == n_frames
        and int(ret_stats["retained_bytes"]) <= 48 * 1024 * 1024
        and len(vo_ms) == n_frames - 1
    )
    return {
        "passed": passed,
        "evidence_source": "real_hardware_sensor_recording",
        "source_mcap": source_file,
        "resolution": [int(H), int(W)],
        "frames_replayed": n_frames,
        "mean_valid_depth_fraction": round(float(np.mean(valid_depth_fracs)), 4),
        "ingest_848x480": _pct(ingest_ms),
        "entity_graph_848x480": _pct(graph_ms),
        "scene_delta": _pct(delta_ms),
        "swept_clearance": _pct(clearance_ms),
        "track_step_848x480": _pct(track_ms),
        "local_roi_change": _pct(roi_ms),
        "vo_head_848x480": _pct(vo_ms),
        "entity_count_min_median_max": [int(min(entity_counts)), float(np.median(entity_counts)), int(max(entity_counts))],
        "delta_class_counts": delta_class_hist,
        "clearance_decision_counts": clearance_hist,
        "roi_decision_counts": roi_hist,
        "vo_method_counts": vo_method_hist,
        "vo_observability_counts": vo_obs_hist,
        "vo_median_inliers": float(np.median(vo_inliers)) if vo_inliers else 0.0,
        "retention_stats": ret_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EvidenceScene v4 endurance, field-bug & real RealSense replay suite")
    parser.add_argument("--endurance-frames", type=int, default=1000)
    parser.add_argument("--soak-seconds", type=float, default=6.0)
    parser.add_argument("--real-npz", type=str, default="")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    report: dict[str, Any] = {
        "version": evidencescene.__version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "suite_a_endurance_1000f": suite_a_endurance_retention_and_ids(n_frames=args.endurance_frames),
        "suite_b_concurrency_soak": suite_b_concurrency_soak(duration_s=args.soak_seconds),
        "suite_c_swept_clearance_priority": suite_c_swept_clearance_priority(),
        "suite_d_precision_mating_controls": suite_d_precision_mating_controls(),
    }
    if args.real_npz and Path(args.real_npz).exists():
        report["suite_e_real_realsense_replay"] = suite_e_real_realsense_replay(Path(args.real_npz))

    report["peak_rss_mib"] = round(_rss_mib(), 2)
    suite_keys = [k for k in report.keys() if k.startswith("suite_")]
    report["all_suites_passed"] = all(bool(report[k]["passed"]) for k in suite_keys)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: (v["passed"] if isinstance(v, dict) and "passed" in v else v) for k, v in report.items()}, indent=2))
    return 0 if report["all_suites_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
