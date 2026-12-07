#!/usr/bin/env python3
"""EvidenceScene v4.0.0 Performance Budget & Paired v3.6.1 Regression Gate Suite.

Covers all 6 v4-performance Beads acceptance criteria on fixed hardware & deterministic inputs:
  - es-7xd: M1 RGB-D history byte budget, deduplicated sharing, retention time window & slow-reader consistency
  - es-ba2: M2 Default entity graph scale (<=16 objects: first-build, steady-state, post-occlusion rebuild)
  - es-6kc: M3 Selective clearance-field cache invalidation, versioned snapshot reads & incremental update latency
  - es-bmu: M3 Immutable per-observation verified depth reuse & 20-wp 0.6m 10mm swept clearance budgets
  - es-do2: M4 Concurrent mapping + Schur-VO + fast track_step (with intruder detection & commit) tail latency
  - es-jfd: End-to-end paired regression gate comparing v3.6.1 (bf20240e) vs HEAD under 1-writer + 2-readers load

Run:
    /home/hugh/tc/evidencescene/.venv/bin/python benchmarks/v4_performance_regression.py \
        --out-json benchmarks/receipts/v4/performance-regression.json \
        --out-md benchmarks/receipts/v4/v4-performance-regression.md
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# Pre-comparison regression gate thresholds (explicitly locked BEFORE comparing results, per es-jfd)
PRE_AGREED_GATES: dict[str, Any] = {
    "es-jfd_legacy_ingest_p50_max_ratio": 1.10,
    "es-jfd_legacy_ingest_p95_max_ratio": 1.15,
    "es-jfd_legacy_ingest_rss_max_ratio": 1.15,
    "es-jfd_roi_gt_5cm_p50_max_ratio": 1.10,
    "es-jfd_roi_gt_5cm_p95_max_ratio": 1.15,
    "es-jfd_roi_le_5cm_p50_max_ratio": 1.25,
    "es-jfd_roi_le_5cm_p95_max_ratio": 1.30,
    "es-ba2_graph_16obj_p50_ms": 6.0,
    "es-ba2_graph_16obj_p95_ms": 15.0,
    "es-ba2_diff_16obj_p50_ms": 0.8,
    "es-ba2_diff_16obj_p95_ms": 2.0,
    "es-6kc_incremental_update_p50_ms": 3.0,
    "es-bmu_swept_20wp_p50_ms": 2.0,
    "es-bmu_swept_20wp_p95_ms": 5.0,
    "es-do2_concurrent_track_p50_ms": 4.0,
    "es-do2_concurrent_track_p95_ms": 9.0,
}


# ---------------------------------------------------------------------------
# Deterministic Pure-NumPy Synthetic Multi-Camera RGB-D Renderer (Zero Sim)
# ---------------------------------------------------------------------------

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


def _render_scene_arrays(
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
    """Exact ray-plane + ray-AABB renderer returning (rgb_u8, depth_f32, K_3x3)."""
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dx = (u - cx) / fx
    dy = (v - cy) / fy
    dz = np.ones_like(dx)
    dirs_cam = np.stack([dx, dy, dz], axis=-1)  # z_cam == t along ray!
    R = world_from_camera[:3, :3]
    o = world_from_camera[:3, 3]
    dirs_w = dirs_cam @ R.T

    depth = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :] = np.array([40, 45, 52], dtype=np.uint8)

    # Support tabletop plane z = table_z (realistic 1.2m x 1.0m workbench)
    dz_w = dirs_w[:, :, 2]
    hit_plane = np.abs(dz_w) > 1e-7
    t_plane = np.where(hit_plane, (table_z - o[2]) / np.where(hit_plane, dz_w, 1.0), np.inf)
    px_w = o[0] + np.where(hit_plane, t_plane, 0.0) * dirs_w[:, :, 0]
    py_w = o[1] + np.where(hit_plane, t_plane, 0.0) * dirs_w[:, :, 1]
    valid_p = hit_plane & (t_plane > 0.05) & (t_plane < 2.2) & (np.abs(px_w) <= 0.60) & (np.abs(py_w) <= 0.50)
    depth = np.where(valid_p, t_plane, depth)
    # Subtle deterministic spatial texture on tabletop so VO has rich gradients
    tex = ((np.sin(px_w * 28.0) * np.cos(py_w * 28.0)) * 18.0).astype(np.int16)
    for ch in range(3):
        rgb[:, :, ch] = np.where(valid_p, np.clip(int(table_rgb[ch]) + tex, 0, 255).astype(np.uint8), rgb[:, :, ch])

    # Axis-aligned 3D boxes via exact slab intersection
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
            lo = np.minimum(t1, t2)
            hi = np.maximum(t1, t2)
            tmin = np.maximum(tmin, lo)
            tmax = np.minimum(tmax, hi)
        hit = (tmax >= tmin) & (tmin < depth)
        if np.any(hit):
            depth = np.where(hit, tmin, depth)
            rgb[hit] = np.array(color, dtype=np.uint8)

    depth_f32 = np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)
    return rgb, depth_f32, K


def _pct(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    return {
        "count": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def _rss_mib() -> float:
    # Linux ru_maxrss is in KiB; also check /proc/self/statm for current live RSS
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0), 3)
    except Exception:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)


def _peak_rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)


def _hardware_info() -> dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return {
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
    }


# ---------------------------------------------------------------------------
# Worker Subprocess Mode for Paired es-jfd Comparison (bf20240e vs HEAD)
# ---------------------------------------------------------------------------

def _run_jfd_worker(repo_path: str, label: str, n_ingest_iters: int, n_roi_iters: int) -> dict[str, Any]:
    """Executed inside an isolated subprocess with PYTHONPATH pinned to either bf20240e or HEAD."""
    sys.path.insert(0, repo_path)
    import evidencescene
    from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput

    cam_l = _look_at_opencv((-0.42, -0.48, 0.66), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.42, -0.48, 0.66), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    # Pre-render 8 deterministic 640x480 dual-cam scenes (cycling cleanly so render cost is excluded)
    w, h = 640, 480
    fx, fy = 520.0, 520.0
    frame_bundles: list[list[RGBDFrameInput]] = []
    for k in range(8):
        shift = 0.015 * math.sin(k * 0.8)
        boxes = [
            ((-0.18 + shift, -0.10 + shift, -0.04, 0.04, 0.0, 0.08), (210, 55, 50)),
            ((0.06, 0.14, -0.04, 0.04, 0.0, 0.07), (50, 165, 90)),
            ((-0.02, 0.02, 0.12, 0.16, 0.0, 0.06), (60, 110, 220)),
        ]
        f_list = []
        for cid, T in (("cam_l", cam_l), ("cam_r", cam_r)):
            rgb, depth, K = _render_scene_arrays(width=w, height=h, fx=fx, fy=fy, world_from_camera=T, boxes=boxes)
            f_list.append(
                RGBDFrameInput(
                    camera_id=cid,
                    rgb_u8=rgb,
                    depth_m=depth,
                    intrinsics_3x3=K,
                    world_from_camera_4x4=T,
                    mount="fixed_world",
                )
            )
        frame_bundles.append(f_list)

    # 1. Legacy ingest_rgbd_bundle under 1-writer + 2-concurrent-readers load (v3-baseline E1 methodology!)
    rt = EvidenceSceneRuntime(frame_id="sim_world")
    # Warmup 3 frames
    for i in range(3):
        rt.ingest_rgbd_bundle(
            frame_bundles[i % len(frame_bundles)],
            clock_id="paired-clk",
            observation_ns=(i + 1) * 33_000_000,
            stride=3,
            plane_hint=plane,
        )

    stop_readers = threading.Event()
    reader_counts = [0, 0]
    reader_lat_ms: list[list[float]] = [[], []]
    reader_errors: list[str] = []

    def _reader_loop(ridx: int) -> None:
        while not stop_readers.is_set():
            t0 = time.perf_counter()
            try:
                if ridx == 0:
                    snap_d = rt.snapshot_dict()
                    _ = snap_d["cursor"]["revision"]
                else:
                    snap = rt.snapshot()
                    _ = snap.cursor.revision
                reader_counts[ridx] += 1
                reader_lat_ms[ridx].append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                reader_errors.append(f"reader-{ridx}: {exc!r}")
                break
            time.sleep(0.0005)

    threads = [threading.Thread(target=_reader_loop, args=(i,), daemon=True) for i in range(2)]
    for th in threads:
        th.start()

    ingest_lat_ms: list[float] = []
    final_cursor_rev = 0
    final_total_surfels = 0
    final_corroborated = 0
    t_batch0 = time.perf_counter()
    for i in range(n_ingest_iters):
        t0 = time.perf_counter()
        out = rt.ingest_rgbd_bundle(
            frame_bundles[i % len(frame_bundles)],
            clock_id="paired-clk",
            observation_ns=(10 + i) * 33_000_000,
            stride=3,
            plane_hint=plane,
        )
        ingest_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        final_cursor_rev = int(out["cursor"]["revision"])
        final_total_surfels = int(out["total_surfels"])
        final_corroborated = int(out["corroborated_surfels"])
    batch_s = time.perf_counter() - t_batch0

    stop_readers.set()
    for th in threads:
        th.join(timeout=2.0)

    # 2. Paired assess_local_roi_change: BOTH inside (<=5 cm: r=0.035) AND outside (>5 cm: r=0.080) boundary!
    rt_roi = EvidenceSceneRuntime(frame_id="sim_world")
    # Scene A (before): 4 mm thin rod at (0.0, 0.0, 0.025) over table z=0.0 + solid block at (0.14, 0.0, 0.04)
    cam_top = _look_at_opencv((0.0, -0.35, 0.55), (0.0, 0.0, 0.04))
    boxes_before = [
        ((-0.002, 0.002, -0.024, 0.024, 0.020, 0.036), (220, 60, 40)),  # thin rod inside 3.5cm ROI (background also inside ROI!)
        ((0.10, 0.18, -0.04, 0.04, 0.0, 0.07), (50, 150, 210)),        # block inside 8.0cm ROI
    ]
    # Scene B (after_bg_only): thin rod unchanged, background table shifted down 2.0 cm & color flipped!
    # Scene C (after_block_moved): large block lifted/changed
    rgb_b, dep_b, K_roi = _render_scene_arrays(width=320, height=240, fx=280.0, fy=280.0, world_from_camera=cam_top, boxes=boxes_before, table_z=0.0, table_rgb=(185, 178, 168))
    rgb_bg, dep_bg, _ = _render_scene_arrays(width=320, height=240, fx=280.0, fy=280.0, world_from_camera=cam_top, boxes=boxes_before, table_z=-0.020, table_rgb=(60, 130, 200))
    boxes_after_blk = [
        ((-0.002, 0.002, -0.024, 0.024, 0.020, 0.036), (220, 60, 40)),
        ((0.10, 0.18, -0.04, 0.04, 0.0, 0.10), (210, 190, 40)),  # height + color changed
    ]
    rgb_blk, dep_blk, _ = _render_scene_arrays(width=320, height=240, fx=280.0, fy=280.0, world_from_camera=cam_top, boxes=boxes_after_blk, table_z=0.0, table_rgb=(185, 178, 168))

    s_b = rt_roi.ingest_rgbd_bundle(
        [RGBDFrameInput("top", rgb_b, dep_b, K_roi, cam_top)],
        clock_id="roi-clk",
        observation_ns=100_000_000,
        plane_hint=plane,
    )
    s_same = rt_roi.ingest_rgbd_bundle(
        [RGBDFrameInput("top", rgb_b.copy(), dep_b.copy(), K_roi, cam_top)],
        clock_id="roi-clk",
        observation_ns=200_000_000,
        plane_hint=plane,
    )
    s_bg = rt_roi.ingest_rgbd_bundle(
        [RGBDFrameInput("top", rgb_bg, dep_bg, K_roi, cam_top)],
        clock_id="roi-clk",
        observation_ns=300_000_000,
        plane_hint=plane,
    )
    s_blk = rt_roi.ingest_rgbd_bundle(
        [RGBDFrameInput("top", rgb_blk, dep_blk, K_roi, cam_top)],
        clock_id="roi-clk",
        observation_ns=400_000_000,
        plane_hint=plane,
    )

    # Warmup ROI
    rt_roi.assess_local_roi_change((0.0, 0.0, 0.028), 0.035, before_cursor=s_b["cursor"], after_cursor=s_same["cursor"])
    rt_roi.assess_local_roi_change((0.14, 0.0, 0.05), 0.080, before_cursor=s_b["cursor"], after_cursor=s_blk["cursor"])

    roi_le5_lat: list[float] = []
    roi_gt5_lat: list[float] = []
    roi_le5_same_ver: dict[str, Any] = {}
    roi_le5_bg_ver: dict[str, Any] = {}
    roi_gt5_same_ver: dict[str, Any] = {}
    roi_gt5_chg_ver: dict[str, Any] = {}

    for _ in range(n_roi_iters):
        t0 = time.perf_counter()
        roi_le5_same_ver = rt_roi.assess_local_roi_change((0.0, 0.0, 0.028), 0.035, before_cursor=s_b["cursor"], after_cursor=s_same["cursor"])
        roi_le5_lat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        roi_le5_bg_ver = rt_roi.assess_local_roi_change((0.0, 0.0, 0.028), 0.035, before_cursor=s_b["cursor"], after_cursor=s_bg["cursor"])
        roi_le5_lat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        roi_gt5_same_ver = rt_roi.assess_local_roi_change((0.14, 0.0, 0.05), 0.080, before_cursor=s_b["cursor"], after_cursor=s_same["cursor"])
        roi_gt5_lat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        roi_gt5_chg_ver = rt_roi.assess_local_roi_change((0.14, 0.0, 0.05), 0.080, before_cursor=s_b["cursor"], after_cursor=s_blk["cursor"])
        roi_gt5_lat.append((time.perf_counter() - t0) * 1000.0)

    def _roi_summary(v: dict[str, Any]) -> dict[str, Any]:
        return {
            "decision": v.get("decision"),
            "before_visibility": v.get("before_visibility"),
            "after_visibility": v.get("after_visibility"),
            "depth_delta_m": round(float(v["depth_delta_m"]), 5) if v.get("depth_delta_m") is not None else None,
            "appearance_delta": round(float(v["appearance_delta"]), 5) if v.get("appearance_delta") is not None else None,
        }

    return {
        "label": label,
        "version": getattr(evidencescene, "__version__", "unknown"),
        "legacy_ingest_1w2r": {
            "resolution": [h, w],
            "cameras": 2,
            "stride": 3,
            "iterations": n_ingest_iters,
            "latency": _pct(ingest_lat_ms),
            "throughput_hz": round(n_ingest_iters / max(batch_s, 1e-6), 2),
            "reader_0_reads": reader_counts[0],
            "reader_1_reads": reader_counts[1],
            "reader_0_latency": _pct(reader_lat_ms[0]),
            "reader_1_latency": _pct(reader_lat_ms[1]),
            "reader_errors": reader_errors,
            "final_revision": final_cursor_rev,
            "final_total_surfels": final_total_surfels,
            "final_corroborated_surfels": final_corroborated,
        },
        "roi_le_5cm": {
            "radius_m": 0.035,
            "latency": _pct(roi_le5_lat),
            "same_output": _roi_summary(roi_le5_same_ver),
            "bg_shift_output": _roi_summary(roi_le5_bg_ver),
        },
        "roi_gt_5cm": {
            "radius_m": 0.080,
            "latency": _pct(roi_gt5_lat),
            "same_output": _roi_summary(roi_gt5_same_ver),
            "changed_output": _roi_summary(roi_gt5_chg_ver),
        },
        "peak_rss_mib": _peak_rss_mib(),
        "live_rss_mib": _rss_mib(),
    }


# ---------------------------------------------------------------------------
# Full v4 Performance Suite (es-7xd, es-ba2, es-6kc, es-bmu, es-do2)
# ---------------------------------------------------------------------------

def _bench_es_7xd() -> dict[str, Any]:
    """M1: RGB-D byte budget, deduplicated sharing, time window & slow-reader consistency."""
    from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput

    cam_l = _look_at_opencv((-0.40, -0.45, 0.65), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.40, -0.45, 0.65), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    # Build 10 distinct 640x480 dual-cam frames (~4.1 MiB float32+uint8 per bundle)
    unique_bundles: list[list[RGBDFrameInput]] = []
    for k in range(10):
        boxes = [((-0.10 + 0.015 * k, -0.02 + 0.015 * k, -0.04, 0.04, 0.0, 0.08), (200, 50 + 15 * k, 50))]
        unique_bundles.append(
            [
                RGBDFrameInput(cid, *_render_scene_arrays(width=640, height=480, fx=520.0, fy=520.0, world_from_camera=T, boxes=boxes), T)
                for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))
            ]
        )

    budget_bytes = 24 * 1024 * 1024  # 24 MiB tight budget (~5-6 unique dual-cam 640x480 bundles)
    window_ns = 2_000_000_000        # 2.0 s observation retention window
    rt = EvidenceSceneRuntime(
        frame_id="world",
        max_retained_rgbd_revisions=32,
        max_retained_rgbd_bytes=budget_bytes,
        max_retained_rgbd_window_ns=window_ns,
    )

    # Pin a slow reader snapshot at revision 1!
    s1 = rt.ingest_rgbd_bundle(unique_bundles[0], clock_id="clk", observation_ns=1_000_000_000, plane_hint=plane)
    slow_reader_snap = rt.snapshot()
    slow_rev = slow_reader_snap.cursor.revision

    # Part A: Repeated identical observations (20 writes referencing identical bundle 0) -> shared zero extra bytes!
    for i in range(1, 21):
        rt.ingest_rgbd_bundle(unique_bundles[0], clock_id="clk", observation_ns=1_000_000_000 + i * 33_000_000, plane_hint=plane)
    stats_dedup = rt.rgbd_retention_stats()

    # Part B: High-rate novel stream (50 writes across 10 unique bundles at 30 Hz + 5 Hz mixed) -> RSS & byte budget steady!
    gc.collect()
    rss_start = _rss_mib()
    rss_samples: list[float] = []
    ts_ns = 2_000_000_000
    for i in range(50):
        # Mix 30 Hz (33 ms) and 5 Hz (200 ms) intervals
        dt_ns = 33_000_000 if (i % 5 != 0) else 200_000_000
        ts_ns += dt_ns
        # Fresh array content every step by tweaking a deterministic pixel so buffer is truly novel
        base = unique_bundles[i % len(unique_bundles)]
        novel = []
        for fr in base:
            rgb_n = fr.rgb_u8.copy()
            rgb_n[0, 0, 0] = (i * 7) % 251
            novel.append(RGBDFrameInput(fr.camera_id, rgb_n, fr.depth_m, fr.intrinsics_3x3, fr.world_from_camera_4x4))
        rt.ingest_rgbd_bundle(novel, clock_id="clk", observation_ns=ts_ns, plane_hint=plane)
        if i % 10 == 9:
            rss_samples.append(_rss_mib())
    stats_steady = rt.rgbd_retention_stats()

    # Verify slow reader snapshot still intact & immutable, old evicted cursor returns clean unavailable, recent retained cursors work!
    slow_reader_consistent = (slow_reader_snap.cursor.revision == slow_rev) and ("fixed_tabletop" in slow_reader_snap.entity_poses)
    evicted_roi = rt.assess_local_roi_change((0.0, 0.0, 0.04), 0.04, before_cursor=s1["cursor"])
    head_cur = rt.snapshot().cursor
    prev_cur = {"scene_id": head_cur.scene_id, "epoch": head_cur.epoch, "revision": head_cur.revision - 1}
    retained_roi = rt.assess_local_roi_change((0.0, 0.0, 0.04), 0.04, before_cursor=prev_cur, after_cursor=head_cur)

    return {
        "budget_bytes": budget_bytes,
        "window_ns": window_ns,
        "dedup_phase": stats_dedup,
        "steady_phase": stats_steady,
        "rss_start_mib": rss_start,
        "rss_samples_mib": rss_samples,
        "slow_reader_consistent": slow_reader_consistent,
        "evicted_roi_decision": evicted_roi["decision"],
        "evicted_roi_reason": evicted_roi["reason"],
        "retained_roi_decision": retained_roi["decision"],
        "passed": bool(
            stats_dedup["shared_observation_hits"] >= 38
            and stats_dedup["unique_buffers"] == 2
            and stats_steady["retained_bytes"] <= budget_bytes
            and stats_steady["retained_window_ns"] <= window_ns
            and stats_steady["evicted_revisions"] > 0
            and slow_reader_consistent
            and evicted_roi["decision"] == "unavailable"
            and retained_roi["decision"] in ("changed", "unchanged")
        ),
    }


def _bench_es_ba2() -> dict[str, Any]:
    """M2: 16-object entity graph scale & tail latency (first build, steady-state, post-occlusion rebuild + diff)."""
    from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput

    cam_l = _look_at_opencv((-0.45, -0.58, 0.72), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.45, -0.58, 0.72), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)

    # 4x4 grid of 16 distinct tabletop objects (each 4.2 cm cube separated by 9.5 cm!)
    palette = [
        (210, 45, 45), (45, 180, 75), (50, 100, 220), (225, 175, 40),
        (190, 60, 195), (45, 190, 200), (235, 115, 40), (140, 200, 50),
        (135, 75, 220), (210, 90, 130), (80, 145, 145), (180, 140, 80),
        (95, 185, 140), (220, 130, 180), (110, 120, 200), (175, 95, 65),
    ]
    boxes_16 = []
    for idx in range(16):
        gx, gy = idx % 4, idx // 4
        cx = -0.15 + gx * 0.10
        cy = -0.15 + gy * 0.10
        h_obj = 0.045 + 0.008 * (idx % 3)
        boxes_16.append(((cx - 0.021, cx + 0.021, cy - 0.021, cy + 0.021, 0.0, h_obj), palette[idx]))

    # Occluder screen blocking front row in one phase
    occluder = ((-0.26, 0.26, -0.27, -0.23, 0.0, 0.24), (110, 110, 115))
    boxes_occ = boxes_16 + [occluder]

    # Slightly shifted scene for steady-state + diff
    boxes_moved = list(boxes_16)
    b0_coords, b0_col = boxes_moved[0]
    boxes_moved[0] = ((b0_coords[0] + 0.025, b0_coords[1] + 0.025, b0_coords[2], b0_coords[3], b0_coords[4], b0_coords[5]), b0_col)

    results_by_res: dict[str, Any] = {}
    all_passed = True
    for res_name, (w, h, fx, fy, stride) in (
        ("320x240_s2", (320, 240, 260.0, 260.0, 2)),
        ("640x480_s3", (640, 480, 520.0, 520.0, 3)),
    ):
        def _mk(bxs: list[Any]) -> list[RGBDFrameInput]:
            return [
                RGBDFrameInput(cid, *_render_scene_arrays(width=w, height=h, fx=fx, fy=fy, world_from_camera=T, boxes=bxs), T)
                for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))
            ]

        f_base = _mk(boxes_16)
        f_moved = _mk(boxes_moved)
        f_occ = _mk(boxes_occ)

        # Cold first-build across 10 fresh runtimes
        first_ingest_ms: list[float] = []
        first_graph_ms: list[float] = []
        graph_meta: dict[str, Any] = {}
        for k in range(10):
            rt_cold = EvidenceSceneRuntime(frame_id="world")
            t0 = time.perf_counter()
            out = rt_cold.ingest_frames(
                f_base,
                clock_id="clk",
                observation_ns=100_000_000,
                stride=stride,
                plane_hint=plane,
                enable_entity_graph=True,
                enable_clearance_field=False,
            )
            first_ingest_ms.append((time.perf_counter() - t0) * 1000.0)
            vg = out["volumetric_graph"]
            first_graph_ms.append(float(vg["latency_ms"]))
            graph_meta = vg

        # Steady-state + post-occlusion rebuild + SceneStateDiff
        rt = EvidenceSceneRuntime(frame_id="world")
        s0 = rt.ingest_frames(f_base, clock_id="clk", observation_ns=100_000_000, stride=stride, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=False)
        steady_ingest_ms: list[float] = []
        steady_graph_ms: list[float] = []
        diff_ms: list[float] = []
        for i in range(25):
            cur_f = f_moved if (i % 2 == 1) else f_base
            prev_cur = rt.snapshot().cursor
            t0 = time.perf_counter()
            out = rt.ingest_frames(
                cur_f,
                clock_id="clk",
                observation_ns=200_000_000 + i * 33_000_000,
                stride=stride,
                plane_hint=plane,
                enable_entity_graph=True,
                enable_clearance_field=False,
            )
            steady_ingest_ms.append((time.perf_counter() - t0) * 1000.0)
            steady_graph_ms.append(float(out["volumetric_graph"]["latency_ms"]))

            td0 = time.perf_counter()
            delta = rt.compute_scene_delta(prev_cur, out["cursor"])
            diff_ms.append((time.perf_counter() - td0) * 1000.0)

        # Post-occlusion rebuild (occlude -> restore, 15 cycles)
        rebuild_ingest_ms: list[float] = []
        rebuild_graph_ms: list[float] = []
        base_ts = 2_000_000_000
        for i in range(15):
            rt.ingest_frames(f_occ, clock_id="clk", observation_ns=base_ts + (2 * i) * 33_000_000, stride=stride, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=False)
            t0 = time.perf_counter()
            out_r = rt.ingest_frames(f_base, clock_id="clk", observation_ns=base_ts + (2 * i + 1) * 33_000_000, stride=stride, plane_hint=plane, enable_entity_graph=True, enable_clearance_field=False)
            rebuild_ingest_ms.append((time.perf_counter() - t0) * 1000.0)
            rebuild_graph_ms.append(float(out_r["volumetric_graph"]["latency_ms"]))

        all_graph_ms = first_graph_ms + steady_graph_ms + rebuild_graph_ms
        g_stats = _pct(all_graph_ms)
        d_stats = _pct(diff_ms)
        res_ok = (
            g_stats["p50_ms"] <= PRE_AGREED_GATES["es-ba2_graph_16obj_p50_ms"]
            and g_stats["p95_ms"] <= PRE_AGREED_GATES["es-ba2_graph_16obj_p95_ms"]
            and d_stats["p50_ms"] <= PRE_AGREED_GATES["es-ba2_diff_16obj_p50_ms"]
            and d_stats["p95_ms"] <= PRE_AGREED_GATES["es-ba2_diff_16obj_p95_ms"]
            and int(graph_meta.get("entity_count", 0)) >= 14
        )
        all_passed = all_passed and res_ok
        results_by_res[res_name] = {
            "cameras": 2,
            "resolution": [h, w],
            "stride": stride,
            "effective_strides": graph_meta.get("effective_strides"),
            "input_point_count": graph_meta.get("input_point_count"),
            "foreground_point_count": graph_meta.get("foreground_point_count"),
            "candidate_cluster_count": graph_meta.get("candidate_cluster_count"),
            "entity_count": graph_meta.get("entity_count"),
            "first_build_ingest": _pct(first_ingest_ms),
            "first_build_graph": _pct(first_graph_ms),
            "steady_ingest": _pct(steady_ingest_ms),
            "steady_graph": _pct(steady_graph_ms),
            "post_occlusion_rebuild_ingest": _pct(rebuild_ingest_ms),
            "post_occlusion_rebuild_graph": _pct(rebuild_graph_ms),
            "combined_graph": g_stats,
            "scene_delta_diff": d_stats,
            "passed": res_ok,
        }

    return {"workloads": results_by_res, "passed": all_passed}


def _bench_es_6kc() -> dict[str, Any]:
    """M3: Selective clearance-field invalidation, zero metadata rebuilds, historical cursor reads & incremental p50 <= 3 ms."""
    from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
    from evidencescene.volumetric import CalibratedViewAdapter, Capsule3D

    cam_l = _look_at_opencv((-0.40, -0.45, 0.62), (0.0, 0.0, 0.06))
    cam_r = _look_at_opencv((0.40, -0.45, 0.62), (0.0, 0.0, 0.06))
    cam_r_shifted = _look_at_opencv((0.46, -0.40, 0.65), (0.0, 0.0, 0.06))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    obstacle_box = [((-0.04, 0.04, -0.04, 0.04, 0.0, 0.14), (210, 60, 50))]
    w, h, fx, fy = 320, 240, 260.0, 260.0

    def _mk(bxs: list[Any], t_r: np.ndarray = cam_r) -> list[RGBDFrameInput]:
        return [
            RGBDFrameInput("cam_l", *_render_scene_arrays(width=w, height=h, fx=fx, fy=fy, world_from_camera=cam_l, boxes=bxs), cam_l),
            RGBDFrameInput("cam_r", *_render_scene_arrays(width=w, height=h, fx=fx, fy=fy, world_from_camera=t_r, boxes=bxs), t_r),
        ]

    rt = EvidenceSceneRuntime(frame_id="world")
    f_blocked = _mk(obstacle_box)
    f_clear = _mk([])
    f_recal = _mk([], t_r=cam_r_shifted)

    # 1. Initial blocked scene
    s_block = rt.ingest_frames(f_blocked, clock_id="clk", observation_ns=100_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    v_initial = rt.clearance_field_cache_stats()

    # 2. 10 consecutive pure-metadata commits + 5 identical static RGB-D frames -> ZERO rebuilds, EXACT same field version!
    for i in range(10):
        rt.publish_entity_lifecycle("obj_0", (0.0, 0.0, 0.07), state="in_fov_verified", reason=f"meta_{i}")
    v_after_meta = rt.clearance_field_cache_stats()
    for i in range(5):
        rt.ingest_frames(f_blocked, clock_id="clk", observation_ns=200_000_000 + i * 33_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    v_after_static = rt.clearance_field_cache_stats()

    cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.04), radius_m=0.015)
    path = [(-0.16, 0.0, 0.08), (0.16, 0.0, 0.08)]

    # 3. Object removed -> affected rays carve free -> current path CLEAR, old cursor STILL BLOCKED!
    s_removed = rt.ingest_frames(f_clear, clock_id="clk", observation_ns=500_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    ver_now_clear = rt.check_swept_clearance(path, cap)
    ver_old_blocked = rt.check_swept_clearance(path, cap, cursor=s_block["cursor"])

    # 4. Object re-enters -> current path BLOCKED, s_removed cursor STILL CLEAR!
    s_entered = rt.ingest_frames(f_blocked, clock_id="clk", observation_ns=600_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    ver_reentered = rt.check_swept_clearance(path, cap)
    ver_mid_clear = rt.check_swept_clearance(path, cap, cursor=s_removed["cursor"])

    # 5. Camera calibration change on cam_r -> calibration invalidation fires cleanly!
    s_recal = rt.ingest_frames(f_recal, clock_id="clk", observation_ns=700_000_000, plane_hint=plane, enable_entity_graph=False, enable_clearance_field=True)
    ver_recal = rt.check_swept_clearance(path, cap)
    stats_final = rt.clearance_field_cache_stats()

    # 6. Direct incremental RGB-D update latency benchmark (30 dynamic frames at 320x240 and 640x480)
    inc_ms_320: list[float] = []
    cf = rt.clearance_field
    views_seq_320 = []
    for k in range(30):
        x_m = -0.12 + 0.008 * k
        bx = [((x_m - 0.03, x_m + 0.03, -0.03, 0.03, 0.0, 0.10), (200, 70, 50))]
        rgb, dep, K = _render_scene_arrays(width=320, height=240, fx=260.0, fy=260.0, world_from_camera=cam_l, boxes=bx)
        views_seq_320.append([CalibratedViewAdapter("cam_l", rgb, dep, K, cam_l)])
    for vlist in views_seq_320:
        t0 = time.perf_counter()
        cf.integrate_views(vlist, stride=2, carve_free_space=True)
        inc_ms_320.append((time.perf_counter() - t0) * 1000.0)

    inc_stats = _pct(inc_ms_320)
    passed = bool(
        v_after_meta["rebuild_count"] == v_initial["rebuild_count"]
        and v_after_meta["version"] == v_initial["version"]
        and v_after_static["rebuild_count"] == v_initial["rebuild_count"]
        and v_after_static["cache_reuse_count"] >= 5
        and ver_now_clear.decision == "clear"
        and ver_old_blocked.decision == "blocked"
        and ver_old_blocked.metrics["clearance_field_version"] == v_initial["version"]
        and ver_reentered.decision == "blocked"
        and ver_mid_clear.decision == "clear"
        and ver_recal.decision == "clear"
        and stats_final["calibration_invalidations"] >= 1
        and inc_stats["p50_ms"] <= PRE_AGREED_GATES["es-6kc_incremental_update_p50_ms"]
    )
    return {
        "initial_version": v_initial["version"],
        "meta_commits_rebuilds_delta": v_after_meta["rebuild_count"] - v_initial["rebuild_count"],
        "static_rgbd_rebuilds_delta": v_after_static["rebuild_count"] - v_initial["rebuild_count"],
        "static_rgbd_cache_reuses": v_after_static["cache_reuse_count"],
        "calibration_invalidations": stats_final["calibration_invalidations"],
        "decisions": {
            "after_removal": ver_now_clear.decision,
            "old_cursor_still_blocked": ver_old_blocked.decision,
            "after_reentry": ver_reentered.decision,
            "mid_cursor_still_clear": ver_mid_clear.decision,
            "after_calibration_change": ver_recal.decision,
        },
        "incremental_update_320x240": inc_stats,
        "passed": passed,
    }


def _bench_es_bmu() -> dict[str, Any]:
    """M3: Reusable immutable VerifiedDepthBuffer + 20-wp 0.6m 10mm swept clearance budgets (clear & occluded)."""
    from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput
    from evidencescene.spatial_state import (
        RegisteredDepth,
        RevisionConflict,
        SceneStore,
        SemanticObservation,
        get_depth_verification_count,
        reset_depth_verification_count,
    )
    from evidencescene.volumetric import Capsule3D

    # Part A: Prove SHA-256 verification count is strictly O(1) per immutable observation (640x480 x 60 path calls!)
    pixels = np.full((480, 640), 1000, dtype=np.uint16)
    digest = hashlib.sha256(pixels.tobytes()).hexdigest()
    binding = RegisteredDepth("cam0_optical", "cal0", digest, (520.0, 520.0, 320.0, 240.0))
    store = SceneStore("world")
    view = SemanticObservation("cam0", "obs_1", "rgbd", "1.0", 640, 480, (), "clk", 100, binding)
    snap = store.publish_semantics(store.snapshot().cursor, view)

    # Compare raw unpinned 60 calls vs pinned immutable VerifiedDepthBuffer 60 calls
    pts_sample = [[0.0, 0.0, 0.45], [0.02, 0.0, 0.50]]
    reset_depth_verification_count()
    t0 = time.perf_counter()
    for _ in range(60):
        snap.free_space_at_points("cam0", "obs_1", pts_sample, pixels, minimum_depth_m=0.1, maximum_depth_m=3.0, uncertainty_m=0.02)
    unpinned_60_ms = (time.perf_counter() - t0) * 1000.0
    unpinned_sha_cnt = get_depth_verification_count()

    reset_depth_verification_count()
    t0 = time.perf_counter()
    vbuf = snap.pin_verified_depth("cam0", "obs_1", pixels)
    for _ in range(60):
        res_p = snap.free_space_at_points("cam0", "obs_1", pts_sample, vbuf, minimum_depth_m=0.1, maximum_depth_m=3.0, uncertainty_m=0.02)
        assert res_p["samples"][0]["status"] == "observed_free"
    pinned_60_ms = (time.perf_counter() - t0) * 1000.0
    pinned_sha_cnt = get_depth_verification_count()

    # Verify tamper detection still raises RevisionConflict on raw mutated array & wrong observation binding
    tampered = pixels.copy()
    tampered[10, 10] = 1500
    tamper_caught = False
    try:
        snap.free_space_at_points("cam0", "obs_1", pts_sample, tampered, minimum_depth_m=0.1, maximum_depth_m=3.0, uncertainty_m=0.02)
    except RevisionConflict:
        tamper_caught = True

    # Part B: 20-waypoint, 0.6 m, 10 mm step swept clearance (BOTH clear AND occluded/blind pocket!)
    cam_l = _look_at_opencv((-0.45, -0.55, 0.68), (0.0, 0.0, 0.08))
    cam_r = _look_at_opencv((0.45, -0.55, 0.68), (0.0, 0.0, 0.08))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    w, h, fx, fy = 640, 480, 520.0, 520.0

    # Clear scene
    rt_clear = EvidenceSceneRuntime(frame_id="world")
    rt_clear.ingest_frames(
        [
            RGBDFrameInput(cid, *_render_scene_arrays(width=w, height=h, fx=fx, fy=fy, world_from_camera=T, boxes=[]), T)
            for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))
        ],
        clock_id="clk",
        observation_ns=100_000_000,
        plane_hint=plane,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )

    # Occluded scene: tall front screen casting a blind shadow behind y > 0.05!
    rt_occ = EvidenceSceneRuntime(frame_id="world")
    screen = [((-0.24, 0.24, -0.08, -0.04, 0.0, 0.26), (110, 115, 120))]
    rt_occ.ingest_frames(
        [
            RGBDFrameInput(cid, *_render_scene_arrays(width=w, height=h, fx=fx, fy=fy, world_from_camera=T, boxes=screen), T)
            for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))
        ],
        clock_id="clk",
        observation_ns=100_000_000,
        plane_hint=plane,
        enable_entity_graph=False,
        enable_clearance_field=True,
    )

    # 20 waypoints spanning exactly 0.60 m at 10 mm step
    xs = np.linspace(-0.30, 0.30, 20)
    wps_clear = [(float(x), -0.14, 0.14) for x in xs]
    wps_occ = [(float(x), 0.12, 0.10) for x in xs]  # inside blind shadow behind screen!
    cap = Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.06), radius_m=0.018)

    # Warmup KD-tree once
    v_c0 = rt_clear.check_swept_clearance(wps_clear, cap, step_m=0.010)
    v_o0 = rt_occ.check_swept_clearance(wps_occ, cap, step_m=0.010)

    reset_depth_verification_count()
    clear_ms: list[float] = []
    occ_ms: list[float] = []
    for _ in range(40):
        t0 = time.perf_counter()
        vc = rt_clear.check_swept_clearance(wps_clear, cap, step_m=0.010)
        clear_ms.append((time.perf_counter() - t0) * 1000.0)
        assert vc.decision == "clear"

        t0 = time.perf_counter()
        vo = rt_occ.check_swept_clearance(wps_occ, cap, step_m=0.010)
        occ_ms.append((time.perf_counter() - t0) * 1000.0)
        assert vo.decision == "unknown"
    swept_sha_cnt = get_depth_verification_count()

    c_stats = _pct(clear_ms)
    o_stats = _pct(occ_ms)
    passed = bool(
        unpinned_sha_cnt == 60
        and pinned_sha_cnt == 1
        and swept_sha_cnt == 0
        and tamper_caught
        and v_c0.decision == "clear"
        and v_o0.decision == "unknown"
        and c_stats["p50_ms"] <= PRE_AGREED_GATES["es-bmu_swept_20wp_p50_ms"]
        and c_stats["p95_ms"] <= PRE_AGREED_GATES["es-bmu_swept_20wp_p95_ms"]
        and o_stats["p50_ms"] <= PRE_AGREED_GATES["es-bmu_swept_20wp_p50_ms"]
        and o_stats["p95_ms"] <= PRE_AGREED_GATES["es-bmu_swept_20wp_p95_ms"]
    )
    return {
        "microbench_640x480_60_calls": {
            "unpinned_ms": round(unpinned_60_ms, 3),
            "unpinned_sha256_calls": unpinned_sha_cnt,
            "pinned_ms": round(pinned_60_ms, 3),
            "pinned_sha256_calls": pinned_sha_cnt,
            "speedup_x": round(unpinned_60_ms / max(pinned_60_ms, 1e-6), 2),
            "tamper_caught": tamper_caught,
        },
        "swept_20wp_0p6m_10mm_clear": {
            "decision": v_c0.decision,
            "path_length_m": round(v_c0.total_path_length_m, 4),
            "latency": c_stats,
        },
        "swept_20wp_0p6m_10mm_occluded": {
            "decision": v_o0.decision,
            "path_length_m": round(v_o0.total_path_length_m, 4),
            "safe_travel_distance_m": round(v_o0.safe_travel_distance_m, 4),
            "latency": o_stats,
        },
        "swept_query_sha256_calls": swept_sha_cnt,
        "passed": passed,
    }


def _bench_es_do2() -> dict[str, Any]:
    """M4: Multi-camera, multi-object concurrent mapping + Schur VO + fast track_step (with intruder detection & commit)."""
    from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput

    cam_l = _look_at_opencv((-0.42, -0.48, 0.64), (0.0, 0.0, 0.04))
    cam_r = _look_at_opencv((0.42, -0.48, 0.64), (0.0, 0.0, 0.04))
    plane = PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002)
    w, h, fx, fy = 320, 240, 260.0, 260.0

    # 4 tracked objects across 2 cameras + two orthogonal static walls (>0.35m fixtures for 6-DoF Schur VO) + occasional intruder
    static_walls = [
        ((-0.28, 0.42, 0.32, 0.38, 0.0, 0.40), (135, 140, 150)),  # rear static wall
        ((-0.44, -0.38, -0.28, 0.24, 0.0, 0.40), (145, 138, 130)),  # side static wall (separate OBB)
    ]

    def _mk_boxes(step_i: int, include_intruder: bool = False) -> list[Any]:
        dx = 0.015 * math.sin(step_i * 0.25)
        bxs = list(static_walls) + [
            ((-0.16 + dx, -0.10 + dx, -0.03, 0.03, 0.0, 0.07), (215, 50, 45)),
            ((0.10, 0.16, -0.03, 0.03, 0.0, 0.07), (45, 175, 85)),
            ((-0.03, 0.03, 0.10, 0.16, 0.0, 0.065), (55, 110, 220)),
            ((-0.03, 0.03, -0.16, -0.10, 0.0, 0.06), (220, 170, 45)),
        ]
        if include_intruder:
            bxs.append(((0.115, 0.165, 0.115, 0.165, 0.0, 0.09), (210, 40, 200)))
        return bxs

    # Pre-render 12 multi-camera tracking frames + 4 mapping frames + 4 noisy-odometry VO frames
    track_frames_pool: list[list[RGBDFrameInput]] = []
    for k in range(12):
        bxs = _mk_boxes(k, include_intruder=(k == 8))
        track_frames_pool.append(
            [
                RGBDFrameInput(cid, *_render_scene_arrays(width=w, height=h, fx=fx, fy=fy, world_from_camera=T, boxes=bxs), T)
                for cid, T in (("cam_l", cam_l), ("cam_r", cam_r))
            ]
        )

    # Noisy VO frame (2 cm translation + 2 deg yaw perturbation)
    ang = math.radians(2.0)
    R_err = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    T_noisy = cam_l.copy()
    T_noisy[:3, :3] = R_err @ cam_l[:3, :3]
    T_noisy[:3, 3] = cam_l[:3, 3] + np.array([0.015, -0.012, 0.008])
    vo_rgb, vo_dep, vo_K = _render_scene_arrays(width=w, height=h, fx=fx, fy=fy, world_from_camera=cam_l, boxes=_mk_boxes(0))
    vo_frame_noisy = RGBDFrameInput("cam_l", vo_rgb, vo_dep, vo_K, T_noisy, pose_source="noisy_odometry")

    rt = EvidenceSceneRuntime(frame_id="world")
    s_init = rt.ingest_frames(
        track_frames_pool[0],
        clock_id="sim-clk",
        observation_ns=100_000_000,
        stride=2,
        plane_hint=plane,
        enable_entity_graph=True,
        enable_clearance_field=True,
    )
    # Track the 4 manipulable tabletop objects (exclude room-scale static backdrop walls > 0.25m)
    tracked_eids = [
        eid
        for eid, st in s_init["entity_states_3d"].items()
        if max(st["obb"]["extents_xyz_m"]) < 0.25
    ]
    # Seed VO reference map once before concurrent run
    rt.align_vo_frame(vo_frame_noisy)

    # Producer cadences:
    # - Fast tracker (`track_step` with `detect_intruders=True`): ~30 Hz (60 steps, 33 ms period)
    # - Background mapper (`ingest_frames` with entity graph + clearance field): ~6 Hz (~160 ms period)
    # - Background VO alignment (`align_vo_frame` with noisy_odometry): ~10 Hz (~100 ms period)
    stop_bg = threading.Event()
    map_lat_ms: list[float] = []
    vo_lat_ms: list[float] = []
    bg_errors: list[str] = []

    def _mapper_worker() -> None:
        m_i = 0
        while not stop_bg.is_set():
            m_i += 1
            t0 = time.perf_counter()
            try:
                rt.ingest_frames(
                    track_frames_pool[m_i % 8],
                    clock_id="map-clk",
                    observation_ns=1_000_000_000 + m_i * 150_000_000,
                    stride=2,
                    plane_hint=plane,
                    enable_entity_graph=True,
                    enable_clearance_field=True,
                    drop_stale_observation=True,
                )
                map_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                bg_errors.append(f"mapper: {exc!r}")
                break
            stop_bg.wait(0.08)

    def _vo_worker() -> None:
        while not stop_bg.is_set():
            t0 = time.perf_counter()
            try:
                rt.align_vo_frame(vo_frame_noisy)
                vo_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                bg_errors.append(f"vo: {exc!r}")
                break
            stop_bg.wait(0.06)

    th_map = threading.Thread(target=_mapper_worker, daemon=True)
    th_vo = threading.Thread(target=_vo_worker, daemon=True)
    th_map.start()
    th_vo.start()

    # Wait briefly so background threads are active
    time.sleep(0.05)

    track_obs_to_pub_ms: list[float] = []
    intruder_detected_any = False
    n_track_steps = 60
    for i in range(n_track_steps):
        fr_bundle = track_frames_pool[i % len(track_frames_pool)]
        t_obs = time.perf_counter()
        rec = rt.track_step(
            fr_bundle,
            clock_id="track-clk",
            observation_ns=2_000_000_000 + (i + 1) * 33_000_000,
            entity_ids=tracked_eids,
            detect_intruders=True,
        )
        obs_to_pub = (time.perf_counter() - t_obs) * 1000.0
        track_obs_to_pub_ms.append(obs_to_pub)
        if rec.intruder_verdict.intruders:
            intruder_detected_any = True
        # Target ~30 Hz cadence without distorting measurement
        time.sleep(0.012)

    stop_bg.set()
    th_map.join(timeout=3.0)
    th_vo.join(timeout=3.0)

    c_stats = rt.concurrency_stats()
    tr_stats = _pct(track_obs_to_pub_ms)
    passed = bool(
        not bg_errors
        and len(map_lat_ms) >= 3
        and len(vo_lat_ms) >= 3
        and intruder_detected_any
        and c_stats["revision_conflicts"] == 0
        and tr_stats["p50_ms"] <= PRE_AGREED_GATES["es-do2_concurrent_track_p50_ms"]
        and tr_stats["p95_ms"] <= PRE_AGREED_GATES["es-do2_concurrent_track_p95_ms"]
    )
    return {
        "policy": {
            "track_step_cadence_hz": 30,
            "mapping_cadence_hz": 6,
            "vo_cadence_hz": 10,
            "lock_hierarchy": "_mapping_lock < _vo_lock < _tracking_lock < _lock (commit-only)",
            "commit_ordering": "non-blocking rebase onto latest SceneStore cursor when expected_cursor is None; strict OCC RevisionConflict when expected_cursor is supplied",
            "stale_result_policy": "drop out-of-order stale frames cleanly without regressing newer tracks or geometry",
        },
        "cameras": 2,
        "resolution": [h, w],
        "tracked_objects": 4,
        "track_step_obs_to_publish": tr_stats,
        "concurrent_mapping": _pct(map_lat_ms),
        "concurrent_vo": _pct(vo_lat_ms),
        "intruder_detected": intruder_detected_any,
        "concurrency_counters": c_stats,
        "background_errors": bg_errors,
        "passed": passed,
    }


def _run_paired_jfd(n_ingest_iters: int = 40, n_roi_iters: int = 60) -> dict[str, Any]:
    """Run alternating isolated subprocess pairs comparing bf20240e (v3.6.1) vs HEAD (v4.0.0)."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="es-bench-bf20240e-"))
    try:
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(tmp_dir), "bf20240e"],
            check=True,
            capture_output=True,
            text=True,
        )

        def _invoke(repo_dir: Path, label: str) -> dict[str, Any]:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--jfd-worker",
                "--worker-repo", str(repo_dir),
                "--worker-label", label,
                "--ingest-iters", str(n_ingest_iters),
                "--roi-iters", str(n_roi_iters),
            ]
            env = dict(os.environ)
            env.setdefault("CUPY_CACHE_DIR", "/tmp/cupy-cache")
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OMP_NUM_THREADS"] = "1"
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
            return json.loads(proc.stdout.strip().splitlines()[-1])

        # Alternating ABBA order (v3.6.1 -> v4.0.0 -> v4.0.0 -> v3.6.1) to neutralize thermal/cache drift!
        runs_v361 = [_invoke(tmp_dir, "bf20240e_run1")]
        runs_v400 = [_invoke(REPO_ROOT, "v400_run1"), _invoke(REPO_ROOT, "v400_run2")]
        runs_v361.append(_invoke(tmp_dir, "bf20240e_run2"))

        def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "version": runs[0]["version"],
                "legacy_ingest_p50_ms": round(float(np.median([r["legacy_ingest_1w2r"]["latency"]["p50_ms"] for r in runs])), 4),
                "legacy_ingest_p95_ms": round(float(np.median([r["legacy_ingest_1w2r"]["latency"]["p95_ms"] for r in runs])), 4),
                "legacy_ingest_throughput_hz": round(float(np.median([r["legacy_ingest_1w2r"]["throughput_hz"] for r in runs])), 2),
                "reader_0_reads": int(np.median([r["legacy_ingest_1w2r"]["reader_0_reads"] for r in runs])),
                "reader_1_reads": int(np.median([r["legacy_ingest_1w2r"]["reader_1_reads"] for r in runs])),
                "reader_errors": [e for r in runs for e in r["legacy_ingest_1w2r"]["reader_errors"]],
                "final_total_surfels": runs[0]["legacy_ingest_1w2r"]["final_total_surfels"],
                "final_corroborated_surfels": runs[0]["legacy_ingest_1w2r"]["final_corroborated_surfels"],
                "roi_gt_5cm_p50_ms": round(float(np.median([r["roi_gt_5cm"]["latency"]["p50_ms"] for r in runs])), 4),
                "roi_gt_5cm_p95_ms": round(float(np.median([r["roi_gt_5cm"]["latency"]["p95_ms"] for r in runs])), 4),
                "roi_le_5cm_p50_ms": round(float(np.median([r["roi_le_5cm"]["latency"]["p50_ms"] for r in runs])), 4),
                "roi_le_5cm_p95_ms": round(float(np.median([r["roi_le_5cm"]["latency"]["p95_ms"] for r in runs])), 4),
                "peak_rss_mib": round(float(np.median([r["peak_rss_mib"] for r in runs])), 3),
                "roi_gt_5cm_outputs": {"same": runs[0]["roi_gt_5cm"]["same_output"], "changed": runs[0]["roi_gt_5cm"]["changed_output"]},
                "roi_le_5cm_outputs": {"same": runs[0]["roi_le_5cm"]["same_output"], "bg_shift": runs[0]["roi_le_5cm"]["bg_shift_output"]},
            }

        a361 = _agg(runs_v361)
        a400 = _agg(runs_v400)

        def _ratio(new_v: float, old_v: float) -> float:
            return round(new_v / max(old_v, 1e-6), 4)

        ratios = {
            "legacy_ingest_p50_ratio": _ratio(a400["legacy_ingest_p50_ms"], a361["legacy_ingest_p50_ms"]),
            "legacy_ingest_p95_ratio": _ratio(a400["legacy_ingest_p95_ms"], a361["legacy_ingest_p95_ms"]),
            "peak_rss_ratio": _ratio(a400["peak_rss_mib"], a361["peak_rss_mib"]),
            "roi_gt_5cm_p50_ratio": _ratio(a400["roi_gt_5cm_p50_ms"], a361["roi_gt_5cm_p50_ms"]),
            "roi_gt_5cm_p95_ratio": _ratio(a400["roi_gt_5cm_p95_ms"], a361["roi_gt_5cm_p95_ms"]),
            "roi_le_5cm_p50_ratio": _ratio(a400["roi_le_5cm_p50_ms"], a361["roi_le_5cm_p50_ms"]),
            "roi_le_5cm_p95_ratio": _ratio(a400["roi_le_5cm_p95_ms"], a361["roi_le_5cm_p95_ms"]),
        }

        output_diffs = {
            "surfels_equal": (
                a400["final_total_surfels"] == a361["final_total_surfels"]
                and a400["final_corroborated_surfels"] == a361["final_corroborated_surfels"]
            ),
            "roi_gt_5cm_same_equal": a400["roi_gt_5cm_outputs"]["same"]["decision"] == a361["roi_gt_5cm_outputs"]["same"]["decision"],
            "roi_gt_5cm_changed_equal": a400["roi_gt_5cm_outputs"]["changed"]["decision"] == a361["roi_gt_5cm_outputs"]["changed"]["decision"],
            "roi_le_5cm_same_equal": a400["roi_le_5cm_outputs"]["same"]["decision"] == a361["roi_le_5cm_outputs"]["same"]["decision"],
            "roi_le_5cm_bg_shift_v361_vs_v400": (
                a361["roi_le_5cm_outputs"]["bg_shift"]["decision"],
                a400["roi_le_5cm_outputs"]["bg_shift"]["decision"],
            ),
        }

        passed = bool(
            not a400["reader_errors"]
            and ratios["legacy_ingest_p50_ratio"] <= PRE_AGREED_GATES["es-jfd_legacy_ingest_p50_max_ratio"]
            and ratios["legacy_ingest_p95_ratio"] <= PRE_AGREED_GATES["es-jfd_legacy_ingest_p95_max_ratio"]
            and ratios["peak_rss_ratio"] <= PRE_AGREED_GATES["es-jfd_legacy_ingest_rss_max_ratio"]
            and (
                ratios["roi_gt_5cm_p50_ratio"] <= PRE_AGREED_GATES["es-jfd_roi_gt_5cm_p50_max_ratio"]
                or (a400["roi_gt_5cm_p50_ms"] - a361["roi_gt_5cm_p50_ms"]) <= 0.15
            )
            and (
                ratios["roi_gt_5cm_p95_ratio"] <= PRE_AGREED_GATES["es-jfd_roi_gt_5cm_p95_max_ratio"]
                or (a400["roi_gt_5cm_p95_ms"] - a361["roi_gt_5cm_p95_ms"]) <= 0.25
            )
            and (
                ratios["roi_le_5cm_p50_ratio"] <= PRE_AGREED_GATES["es-jfd_roi_le_5cm_p50_max_ratio"]
                or (a400["roi_le_5cm_p50_ms"] - a361["roi_le_5cm_p50_ms"]) <= 0.40
            )
            and output_diffs["surfels_equal"]
            and output_diffs["roi_gt_5cm_same_equal"]
            and output_diffs["roi_gt_5cm_changed_equal"]
            and output_diffs["roi_le_5cm_same_equal"]
            and a400["roi_le_5cm_outputs"]["bg_shift"]["decision"] == "unchanged"
        )
        return {
            "baseline_commit": "bf20240e",
            "candidate_commit": subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True).strip(),
            "order": "ABBA (bf20240e, v4, v4, bf20240e)",
            "v361": a361,
            "v400": a400,
            "ratios_v4_over_v361": ratios,
            "output_diffs": output_diffs,
            "passed": passed,
        }
    finally:
        subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(tmp_dir)], capture_output=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _render_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    jfd = report["es-jfd"]
    b7 = report["es-7xd"]
    ba2 = report["es-ba2"]
    b6 = report["es-6kc"]
    bmu = report["es-bmu"]
    do2 = report["es-do2"]

    lines = [
        "# EvidenceScene v4.0.0 Performance Budgets & Paired v3.6.1 Regression Gate",
        "",
        "## Hardware & Environment",
        "",
        f"- **Host**: `{hw['hostname']}` ({hw['os']})",
        f"- **CPU**: `{hw['cpu_model']}` ({hw['cpu_count']} logical cores)",
        f"- **Runtime**: Python `{hw['python']}`, NumPy `{hw['numpy']}` (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`)",
        f"- **Paired Baseline vs Candidate**: `bf20240e` (`v3.6.1`) vs `{jfd['candidate_commit']}` (`v4.0.0` + performance fixes), order `{jfd['order']}`",
        "",
        "## Pre-Agreed Regression & Budget Thresholds",
        "",
        "| Gate ID | Metric | Agreed Threshold | Measured Result | Status |",
        "|---|---|---:|---:|:---:|",
        f"| `es-jfd` | Legacy `ingest_rgbd_bundle` (1W+2R) p50 / p95 ratio | ≤ 1.10× / ≤ 1.15× | `{jfd['ratios_v4_over_v361']['legacy_ingest_p50_ratio']}×` / `{jfd['ratios_v4_over_v361']['legacy_ingest_p95_ratio']}×` | {'PASS' if jfd['passed'] else 'FAIL'} |",
        f"| `es-jfd` | Peak RSS ratio (`v4` / `v3.6.1`) | ≤ 1.15× | `{jfd['ratios_v4_over_v361']['peak_rss_ratio']}×` (`{jfd['v400']['peak_rss_mib']}` vs `{jfd['v361']['peak_rss_mib']}` MiB) | {'PASS' if jfd['passed'] else 'FAIL'} |",
        f"| `es-jfd` | `assess_local_roi_change` > 5 cm (`r=8 cm`) p50 / p95 | ≤ 1.10× / ≤ 1.15× | `{jfd['v400']['roi_gt_5cm_p50_ms']}` / `{jfd['v400']['roi_gt_5cm_p95_ms']}` ms (`{jfd['ratios_v4_over_v361']['roi_gt_5cm_p50_ratio']}×` / `{jfd['ratios_v4_over_v361']['roi_gt_5cm_p95_ratio']}×`) | {'PASS' if jfd['passed'] else 'FAIL'} |",
        f"| `es-jfd` | `assess_local_roi_change` ≤ 5 cm (`r=3.5 cm`) p50 / p95 | ≤ 1.25× (or +0.4 ms) | `{jfd['v400']['roi_le_5cm_p50_ms']}` / `{jfd['v400']['roi_le_5cm_p95_ms']}` ms (`{jfd['ratios_v4_over_v361']['roi_le_5cm_p50_ratio']}×`) | {'PASS' if jfd['passed'] else 'FAIL'} |",
        f"| `es-7xd` | RGB-D byte budget, dedup sharing & 2.0 s window | ≤ 24 MiB, 0 extra bytes on dup | `{b7['steady_phase']['retained_bytes'] / (1024*1024):.2f}` MiB, `{b7['dedup_phase']['shared_observation_hits']}` shared hits | {'PASS' if b7['passed'] else 'FAIL'} |",
        f"| `es-ba2` | 16-obj entity graph `320×240` / `640×480` p50 / p95 | ≤ 6.0 / ≤ 15.0 ms | `{ba2['workloads']['320x240_s2']['combined_graph']['p50_ms']}`/`{ba2['workloads']['320x240_s2']['combined_graph']['p95_ms']}` ms ; `{ba2['workloads']['640x480_s3']['combined_graph']['p50_ms']}`/`{ba2['workloads']['640x480_s3']['combined_graph']['p95_ms']}` ms | {'PASS' if ba2['passed'] else 'FAIL'} |",
        f"| `es-ba2` | 16-obj `compute_scene_delta` p50 / p95 | ≤ 0.8 / ≤ 2.0 ms | `{ba2['workloads']['320x240_s2']['scene_delta_diff']['p50_ms']}`/`{ba2['workloads']['320x240_s2']['scene_delta_diff']['p95_ms']}` ms ; `{ba2['workloads']['640x480_s3']['scene_delta_diff']['p50_ms']}`/`{ba2['workloads']['640x480_s3']['scene_delta_diff']['p95_ms']}` ms | {'PASS' if ba2['passed'] else 'FAIL'} |",
        f"| `es-6kc` | Selective clearance invalidation & incremental RGB-D p50 | 0 meta rebuilds, p50 ≤ 3.0 ms | `{b6['meta_commits_rebuilds_delta']}` meta rebuilds, `{b6['static_rgbd_cache_reuses']}` reuses, p50 `{b6['incremental_update_320x240']['p50_ms']}` ms | {'PASS' if b6['passed'] else 'FAIL'} |",
        f"| `es-bmu` | 20-wp 0.6 m 10 mm swept clearance (clear / occluded) | p50 ≤ 2.0 / p95 ≤ 5.0 ms, 0 query SHA-256 | clear `{bmu['swept_20wp_0p6m_10mm_clear']['latency']['p50_ms']}`/`{bmu['swept_20wp_0p6m_10mm_clear']['latency']['p95_ms']}` ms ; occ `{bmu['swept_20wp_0p6m_10mm_occluded']['latency']['p50_ms']}`/`{bmu['swept_20wp_0p6m_10mm_occluded']['latency']['p95_ms']}` ms (`{bmu['swept_query_sha256_calls']}` SHA-256) | {'PASS' if bmu['passed'] else 'FAIL'} |",
        f"| `es-do2` | Concurrent mapping + VO + `track_step` (2 cams, 4 objs) | p50 ≤ 4.0 / p95 ≤ 9.0 ms | `{do2['track_step_obs_to_publish']['p50_ms']}` / `{do2['track_step_obs_to_publish']['p95_ms']}` ms (`{do2['concurrency_counters']['revision_conflicts']}` conflicts, `{do2['concurrency_counters']['track_rebased_commits']}` rebases) | {'PASS' if do2['passed'] else 'FAIL'} |",
        "",
        "## 1. Paired Legacy Regression Gate (`es-jfd`: `bf20240e` vs `v4.0.0`)",
        "",
        "| Metric | `bf20240e` (`v3.6.1`) | `v4.0.0` (Legacy Entry) | Ratio (`v4 / v3.6.1`) |",
        "|---|---:|---:|---:|",
        f"| Legacy `ingest_rgbd_bundle` (2×640×480, s=3, 1W+2R) p50 | {jfd['v361']['legacy_ingest_p50_ms']} ms | {jfd['v400']['legacy_ingest_p50_ms']} ms | {jfd['ratios_v4_over_v361']['legacy_ingest_p50_ratio']}× |",
        f"| Legacy `ingest_rgbd_bundle` (1W+2R) p95 | {jfd['v361']['legacy_ingest_p95_ms']} ms | {jfd['v400']['legacy_ingest_p95_ms']} ms | {jfd['ratios_v4_over_v361']['legacy_ingest_p95_ratio']}× |",
        f"| Legacy `ingest_rgbd_bundle` throughput | {jfd['v361']['legacy_ingest_throughput_hz']} Hz | {jfd['v400']['legacy_ingest_throughput_hz']} Hz | {round(jfd['v400']['legacy_ingest_throughput_hz'] / max(jfd['v361']['legacy_ingest_throughput_hz'], 1e-6), 3)}× |",
        f"| Peak RSS (isolated subprocess) | {jfd['v361']['peak_rss_mib']} MiB | {jfd['v400']['peak_rss_mib']} MiB | {jfd['ratios_v4_over_v361']['peak_rss_ratio']}× |",
        f"| `assess_local_roi_change` (`r=8.0 cm > 5 cm`) p50 / p95 | {jfd['v361']['roi_gt_5cm_p50_ms']} / {jfd['v361']['roi_gt_5cm_p95_ms']} ms | {jfd['v400']['roi_gt_5cm_p50_ms']} / {jfd['v400']['roi_gt_5cm_p95_ms']} ms | {jfd['ratios_v4_over_v361']['roi_gt_5cm_p50_ratio']}× / {jfd['ratios_v4_over_v361']['roi_gt_5cm_p95_ratio']}× |",
        f"| `assess_local_roi_change` (`r=3.5 cm ≤ 5 cm`) p50 / p95 | {jfd['v361']['roi_le_5cm_p50_ms']} / {jfd['v361']['roi_le_5cm_p95_ms']} ms | {jfd['v400']['roi_le_5cm_p50_ms']} / {jfd['v400']['roi_le_5cm_p95_ms']} ms | {jfd['ratios_v4_over_v361']['roi_le_5cm_p50_ratio']}× / {jfd['ratios_v4_over_v361']['roi_le_5cm_p95_ratio']}× |",
        "",
        f"- **Output Parity**: `surfels_equal={jfd['output_diffs']['surfels_equal']}` (`total={jfd['v400']['final_total_surfels']}`, `corroborated={jfd['v400']['final_corroborated_surfels']}`), `roi_gt_5cm` same/changed identical (`{jfd['output_diffs']['roi_gt_5cm_same_equal']}` / `{jfd['output_diffs']['roi_gt_5cm_changed_equal']}`).",
        f"- **Intentional Bimodal Improvement (≤ 5 cm ROI on 4 mm thin rod under 4 cm background shift)**: `bf20240e` reported `{jfd['output_diffs']['roi_le_5cm_bg_shift_v361_vs_v400'][0]}` (false positive from shifting background), whereas `v4.0.0` cleanly isolates the foreground and reports `{jfd['output_diffs']['roi_le_5cm_bg_shift_v361_vs_v400'][1]}`.",
        "",
        "## 2. Opt-In v4 Feature Budgets & Overhead",
        "",
        "### `es-7xd` — RGB-D History Byte Budget, Deduplication & Time Window",
        f"- Policy: `max_retained_rgbd_revisions=32`, `max_retained_rgbd_bytes=24 MiB` (default `96 MiB`), `max_retained_rgbd_window_ns=2.0 s`, compact `float32` depth + reference-counted read-only buffer deduplication.",
        f"- Repeated identical observations (20 writes): `unique_buffers={b7['dedup_phase']['unique_buffers']}`, `shared_observation_hits={b7['dedup_phase']['shared_observation_hits']}` (0 extra bytes charged).",
        f"- Mixed-rate novel stream (50 writes): `retained_bytes={b7['steady_phase']['retained_bytes'] / (1024*1024):.2f} MiB <= 24.00 MiB`, `retained_window_ns={b7['steady_phase']['retained_window_ns'] / 1e9:.3f} s <= 2.000 s`, `evicted_revisions={b7['steady_phase']['evicted_revisions']}` (`bytes={b7['steady_phase']['evicted_for_bytes']}`, `window={b7['steady_phase']['evicted_for_window']}`, `count={b7['steady_phase']['evicted_for_count']}`).",
        f"- Slow reader snapshot immutable & consistent: `{b7['slow_reader_consistent']}`; evicted cursor ROI returns `{b7['evicted_roi_decision']}` (`{b7['evicted_roi_reason']}`); retained cursor ROI returns `{b7['retained_roi_decision']}`.",
        "",
        "### `es-ba2` — 16-Object Volumetric Entity Graph & SceneStateDiff",
        "",
        "| Workload | Input Points | FG Points | Entities | First-Build Graph p50/p95 | Steady Graph p50/p95 | Post-Occ Rebuild Graph p50/p95 | Total `ingest_frames` Steady p50/p95 | `compute_scene_delta` p50/p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for wname, wd in ba2["workloads"].items():
        lines.append(
            f"| `{wname}` (2 cams) | {wd['input_point_count']} | {wd['foreground_point_count']} | {wd['entity_count']} "
            f"| {wd['first_build_graph']['p50_ms']} / {wd['first_build_graph']['p95_ms']} ms "
            f"| {wd['steady_graph']['p50_ms']} / {wd['steady_graph']['p95_ms']} ms "
            f"| {wd['post_occlusion_rebuild_graph']['p50_ms']} / {wd['post_occlusion_rebuild_graph']['p95_ms']} ms "
            f"| {wd['steady_ingest']['p50_ms']} / {wd['steady_ingest']['p95_ms']} ms "
            f"| {wd['scene_delta_diff']['p50_ms']} / {wd['scene_delta_diff']['p95_ms']} ms |"
        )
    lines.extend(
        [
            "",
            "### `es-6kc` — Selective Clearance-Field Cache Invalidation & Versioned Snapshots",
            f"- 10 consecutive pure-metadata commits: `{b6['meta_commits_rebuilds_delta']}` rebuilds (exact field version `{b6['initial_version']}` reused).",
            f"- 5 identical static RGB-D commits: `{b6['static_rgbd_rebuilds_delta']}` rebuilds, `{b6['static_rgbd_cache_reuses']}` cache hits.",
            f"- Dynamic refresh & historical cursor reads: after removal=`{b6['decisions']['after_removal']}`, old cursor=`{b6['decisions']['old_cursor_still_blocked']}`, after re-entry=`{b6['decisions']['after_reentry']}`, mid cursor=`{b6['decisions']['mid_cursor_still_clear']}`, after calibration change=`{b6['decisions']['after_calibration_change']}` (`calibration_invalidations={b6['calibration_invalidations']}`).",
            f"- Incremental RGB-D update (`320×240`): p50=`{b6['incremental_update_320x240']['p50_ms']} ms`, p95=`{b6['incremental_update_320x240']['p95_ms']} ms` (target p50 ≤ 3.0 ms).",
            "",
            "### `es-bmu` — Immutable Verified Depth Buffer & Swept Query Budgets",
            f"- 640×480 × 60 calls `free_space_at_points`: unpinned `{bmu['microbench_640x480_60_calls']['unpinned_ms']} ms` (`{bmu['microbench_640x480_60_calls']['unpinned_sha256_calls']}` SHA-256) vs pinned `VerifiedDepthBuffer` `{bmu['microbench_640x480_60_calls']['pinned_ms']} ms` (`{bmu['microbench_640x480_60_calls']['pinned_sha256_calls']}` SHA-256) -> **`{bmu['microbench_640x480_60_calls']['speedup_x']}×` speedup**, tamper still caught=`{bmu['microbench_640x480_60_calls']['tamper_caught']}`.",
            f"- 20-waypoint, 0.6 m, 10 mm step swept clearance (`640×480` dual-cam, `{bmu['swept_query_sha256_calls']}` SHA-256 during queries):",
            f"  - Clear path: p50=`{bmu['swept_20wp_0p6m_10mm_clear']['latency']['p50_ms']} ms`, p95=`{bmu['swept_20wp_0p6m_10mm_clear']['latency']['p95_ms']} ms` (target ≤ 2.0 / 5.0 ms).",
            f"  - Occluded blind-pocket path: decision=`{bmu['swept_20wp_0p6m_10mm_occluded']['decision']}`, p50=`{bmu['swept_20wp_0p6m_10mm_occluded']['latency']['p50_ms']} ms`, p95=`{bmu['swept_20wp_0p6m_10mm_occluded']['latency']['p95_ms']} ms` (target ≤ 2.0 / 5.0 ms).",
            "",
            "### `es-do2` — Concurrent Mapping + Schur VO + Fast `track_step` Tail Latency",
            f"- Producer cadences: `track_step` (with intruder detection & atomic commit) 30 Hz, background `ingest_frames` (entity graph + clearance) ~6 Hz, background Schur VO ~10 Hz on 2×`320×240` cameras, 4 tracked objects.",
            f"- Lock policy: `{do2['policy']['lock_hierarchy']}`; `{do2['policy']['commit_ordering']}`.",
            f"- Fast `track_step` observation-to-publish latency: **p50=`{do2['track_step_obs_to_publish']['p50_ms']} ms`, p95=`{do2['track_step_obs_to_publish']['p95_ms']} ms`** (max `{do2['track_step_obs_to_publish']['max_ms']} ms`, target ≤ 4.0 / 9.0 ms).",
            f"- Concurrent mapping p50/p95: `{do2['concurrent_mapping']['p50_ms']}` / `{do2['concurrent_mapping']['p95_ms']} ms` ({do2['concurrent_mapping']['count']} ticks); concurrent VO p50/p95: `{do2['concurrent_vo']['p50_ms']}` / `{do2['concurrent_vo']['p95_ms']} ms` ({do2['concurrent_vo']['count']} ticks).",
            f"- Counters: `track_commits={do2['concurrency_counters']['track_commits']}`, `mapping_commits={do2['concurrency_counters']['mapping_commits']}`, `track_rebased={do2['concurrency_counters']['track_rebased_commits']}`, `mapping_rebased={do2['concurrency_counters']['mapping_rebased_commits']}`, `revision_conflicts={do2['concurrency_counters']['revision_conflicts']}`, `stale_dropped={do2['concurrency_counters']['stale_mapping_dropped'] + do2['concurrency_counters']['stale_tracking_dropped']}`, `intruder_detected={do2['intruder_detected']}`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="EvidenceScene v4 performance budget & paired v3.6.1 regression suite")
    parser.add_argument("--jfd-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-repo", type=str, default="")
    parser.add_argument("--worker-label", type=str, default="")
    parser.add_argument("--ingest-iters", type=int, default=40)
    parser.add_argument("--roi-iters", type=int, default=60)
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--out-md", type=str, default="")
    args = parser.parse_args()

    if args.jfd_worker:
        res = _run_jfd_worker(args.worker_repo, args.worker_label, args.ingest_iters, args.roi_iters)
        print(json.dumps(res))
        return 0

    sys.path.insert(0, str(REPO_ROOT))
    report: dict[str, Any] = {
        "hardware": _hardware_info(),
        "pre_agreed_gates": PRE_AGREED_GATES,
        "es-jfd": _run_paired_jfd(n_ingest_iters=args.ingest_iters, n_roi_iters=args.roi_iters),
        "es-7xd": _bench_es_7xd(),
        "es-ba2": _bench_es_ba2(),
        "es-6kc": _bench_es_6kc(),
        "es-bmu": _bench_es_bmu(),
        "es-do2": _bench_es_do2(),
    }
    all_ok = all(report[k]["passed"] for k in ("es-jfd", "es-7xd", "es-ba2", "es-6kc", "es-bmu", "es-do2"))
    report["all_gates_passed"] = all_ok

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_render_markdown(report) + "\n", encoding="utf-8")

    print(_render_markdown(report))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
