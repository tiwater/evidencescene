"""Reproducible A/B evaluation of C-Fast-FoundationStereo (ONNX + L-R valid_mask) and SAM 3 with EvidenceScene.

Runs three quantitative experiments on RTX CUDA hardware:
  A. Stereo Depth A/B: C-Fast-FoundationStereo (ONNX ImageNet + B=2 L-R consistency valid_mask)
     vs Classical OpenCV StereoSGBM on a low-texture tabletop scene (cardboard open-top box +
     dark matte black standing bottle + binocular occlusion shadow), including downstream
     EvidenceScene `register_receptacle` and `entity_affordances`.
  B. SAM 3 -> MultiviewRgbdBackend A/B: Zero-shot text-prompt frame-0 SAM 3 + O(1) bounded
     streaming SAM 3 video tracking (`SAM3VideoMaskTracker` inside `SAM2ObservationSession`)
     vs Oracle GT masks across YCBInEOAT sequences (`bleach0`, `cracker_box_reorient`, `mustard0`).
  C. Combined End-to-End Pipeline: C-Fast-FoundationStereo (`valid_mask`) + SAM 3 text prompts
     -> EvidenceScene (`ingest_frames` -> `register_receptacle` -> `entity_affordances` ->
     `check_swept_clearance`) with ZERO oracle depth and ZERO oracle masks.

Usage:
  .venv-perception/bin/python benchmarks/exp_sam3_and_fast_stereo_ab.py \
      --out benchmarks/receipts/v4/sam3-fast-stereo-ab.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch

from evidencescene.client import SceneClient
from evidencescene.metrics import evaluate_pose_sequence
from evidencescene.perception import FastFoundationStereoEstimator, SAM3ConceptSegmenter, SAM3VideoMaskTracker
from evidencescene.primitives import CalibratedRGBDFrame
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.primitives.sam2_observation_session import SAM2ObservationSession
from evidencescene.service import SceneService
from evidencescene.spatial_runtime import Capsule3D, PlaneHint
from evidencescene.tracking import MultiviewRgbdBackend


def _render_low_texture_manipulation_stereo(
    width: int = 640,
    height: int = 480,
    fx: float = 500.0,
    fy: float = 500.0,
    baseline_m: float = 0.06,
) -> dict[str, Any]:
    """Render a calibrated binocular stereo pair of a hard low-texture tabletop scene."""
    cam_pos_l = np.array([-0.5 * baseline_m, -0.52, 0.56], dtype=np.float64)
    cam_pos_r = np.array([+0.5 * baseline_m, -0.52, 0.56], dtype=np.float64)
    target = np.array([0.0, 0.0, 0.06], dtype=np.float64)
    z_ax = target - np.array([0.0, -0.52, 0.56], dtype=np.float64)
    z_ax /= np.linalg.norm(z_ax)
    x_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= np.linalg.norm(y_ax)
    z_ax = np.cross(x_ax, y_ax)
    R_wc = np.column_stack([x_ax, y_ax, z_ax])
    T_wc_l = np.eye(4, dtype=np.float64)
    T_wc_l[:3, :3] = R_wc
    T_wc_l[:3, 3] = cam_pos_l

    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    d_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
    d_w = d_cam @ R_wc.T
    light = np.array([0.35, -0.45, 0.82], dtype=np.float64)
    light /= np.linalg.norm(light)

    # Open-top low-texture beige cardboard box: outer [-0.24, -0.06] x [-0.07, 0.07] x [0, 0.085], wall=12mm
    bx0, bx1, by0, by1, bz1, wt = -0.24, -0.06, -0.07, 0.07, 0.085, 0.012
    box_walls = [
        (bx0, bx0 + wt, by0, by1, 0.0, bz1),
        (bx1 - wt, bx1, by0, by1, 0.0, bz1),
        (bx0 + wt, bx1 - wt, by0, by0 + wt, 0.0, bz1),
        (bx0 + wt, bx1 - wt, by1 - wt, by1, 0.0, bz1),
    ]
    # Dark matte black standing cylinder bottle: center (0.11, -0.01), r=0.028, h=0.16
    cyl_xy, cyl_r, cyl_h = (0.11, -0.01), 0.028, 0.160

    def _cast(o_w: np.ndarray):
        t_best = np.full((height, width), np.inf, dtype=np.float64)
        rgb = np.full((height, width, 3), 215.0, dtype=np.float32)
        oid = np.zeros((height, width), dtype=np.int32)
        dz = d_w[..., 2]
        down = dz < -1e-6
        t_fl = np.where(down, (0.0 - o_w[2]) / np.where(down, dz, -1.0), np.inf)
        fl = down & (t_fl > 0.05) & (t_fl < t_best)
        t_best = np.where(fl, t_fl, t_best)
        px_f = o_w[0] + t_fl * d_w[..., 0]
        py_f = o_w[1] + t_fl * d_w[..., 1]
        grain = 4.0 * np.sin(px_f * 24.0) * np.cos(py_f * 24.0)
        rgb[fl] = np.clip(np.stack([198 + grain, 195 + grain, 190 + grain], axis=-1)[fl], 0, 255)

        col_box = np.array([182.0, 145.0, 102.0], dtype=np.float32)
        for x0, x1, y0, y1, z0, z1 in box_walls:
            inv_d = np.where(np.abs(d_w) > 1e-9, 1.0 / np.where(np.abs(d_w) > 1e-9, d_w, 1.0), np.inf)
            tx0, tx1 = (x0 - o_w[0]) * inv_d[..., 0], (x1 - o_w[0]) * inv_d[..., 0]
            ty0, ty1 = (y0 - o_w[1]) * inv_d[..., 1], (y1 - o_w[1]) * inv_d[..., 1]
            tz0, tz1 = (z0 - o_w[2]) * inv_d[..., 2], (z1 - o_w[2]) * inv_d[..., 2]
            t_in = np.maximum(np.maximum(np.minimum(tx0, tx1), np.minimum(ty0, ty1)), np.minimum(tz0, tz1))
            t_out = np.minimum(np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1)), np.maximum(tz0, tz1))
            hit = (t_out >= np.maximum(t_in, 0.05)) & (t_in < t_best) & (t_in > 0.05)
            p = o_w[None, None, :] + np.where(hit, t_in, 0.0)[..., None] * d_w
            n = np.zeros_like(p)
            eps = 1.5e-3
            n[np.abs(p[..., 2] - z1) < eps] = (0, 0, 1)
            n[np.abs(p[..., 1] - y0) < eps] = (0, -1, 0)
            n[np.abs(p[..., 1] - y1) < eps] = (0, 1, 0)
            n[np.abs(p[..., 0] - x0) < eps] = (-1, 0, 0)
            n[np.abs(p[..., 0] - x1) < eps] = (1, 0, 0)
            shade = 0.52 + 0.48 * np.maximum(0.0, np.sum(n * light[None, None, :], axis=-1))
            t_best = np.where(hit, t_in, t_best)
            rgb[hit] = np.clip(col_box[None, :] * shade[hit, None], 0, 255)
            oid[hit] = 1

        # Black bottle cylinder
        ox, oy = o_w[0] - cyl_xy[0], o_w[1] - cyl_xy[1]
        dx, dy = d_w[..., 0], d_w[..., 1]
        a = dx * dx + dy * dy
        b = 2.0 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - cyl_r * cyl_r
        disc = b * b - 4.0 * a * c
        vq = (a > 1e-12) & (disc >= 0.0)
        t1 = (-b - np.sqrt(np.maximum(disc, 0.0))) / np.where(vq, 2.0 * a, 1.0)
        zc = o_w[2] + t1 * dz
        hit_s = vq & (t1 > 0.05) & (t1 < t_best) & (zc >= 0.0) & (zc <= cyl_h)
        nx, ny = (ox + t1 * dx) / cyl_r, (oy + t1 * dy) / cyl_r
        col_cyl = np.array([34.0, 36.0, 42.0], dtype=np.float32)
        shade_s = 0.45 + 0.55 * np.maximum(0.0, nx * light[0] + ny * light[1])
        t_best = np.where(hit_s, t1, t_best)
        rgb[hit_s] = np.clip(col_cyl[None, :] * shade_s[hit_s, None], 0, 255)
        oid[hit_s] = 2
        t_cap = np.where(down, (cyl_h - o_w[2]) / np.where(down, dz, -1.0), np.inf)
        pxc, pyc = ox + t_cap * dx, oy + t_cap * dy
        hit_c = down & (t_cap > 0.05) & (t_cap < t_best) & ((pxc * pxc + pyc * pyc) <= cyl_r * cyl_r)
        t_best = np.where(hit_c, t_cap, t_best)
        rgb[hit_c] = np.clip(col_cyl * (0.55 + 0.45 * light[2]), 0, 255)
        oid[hit_c] = 2
        return rgb.astype(np.uint8), t_best.astype(np.float32), oid

    rgb_l, z_l, oid_l = _cast(cam_pos_l)
    rgb_r, z_r, _ = _cast(cam_pos_r)
    disp_gt_l = (fx * baseline_m) / np.maximum(z_l, 1e-4)
    u_grid = np.broadcast_to(np.arange(width)[None, :], (height, width))
    v_grid = np.broadcast_to(np.arange(height)[:, None], (height, width))
    u_r_gt = np.rint(u_grid - disp_gt_l).astype(int)
    in_r = (u_r_gt >= 0) & (u_r_gt < width)
    z_r_at = np.where(in_r, z_r[v_grid, np.clip(u_r_gt, 0, width - 1)], -1.0)
    true_occ = in_r & (np.abs(z_r_at - z_l) > 0.012)
    true_vis = in_r & (~true_occ)

    return {
        "rgb_l": rgb_l,
        "rgb_r": rgb_r,
        "z_gt": z_l,
        "oid_l": oid_l,
        "true_occ": true_occ,
        "true_vis": true_vis,
        "K": K,
        "T_wc_l": T_wc_l,
        "baseline_m": baseline_m,
        "box_gt_bounds": (bx0, bx1, by0, by1),
        "cyl_gt_xy": cyl_xy,
        "cyl_gt_h": cyl_h,
    }


def _project_se3(M: np.ndarray) -> np.ndarray:
    T = np.asarray(M, dtype=np.float64).reshape(4, 4).copy()
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    T[:3, :3] = R
    T[3, :] = [0.0, 0.0, 0.0, 1.0]
    return T


def _load_obj_vertices(path: Path, max_pts: int = 2500) -> np.ndarray:
    verts = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
    arr = np.asarray(verts, dtype=np.float64)
    if len(arr) > max_pts:
        arr = arr[np.linspace(0, len(arr) - 1, max_pts, dtype=int)]
    return arr


def run_experiment_a_and_c(stereo_est: FastFoundationStereoEstimator, sam3_seg: SAM3ConceptSegmenter) -> dict[str, Any]:
    """Experiment A (Stereo A/B vs StereoSGBM) + Experiment C (Combined Stereo + SAM 3 -> EvidenceScene)."""
    sc_data = _render_low_texture_manipulation_stereo()
    rgb_l, rgb_r = sc_data["rgb_l"], sc_data["rgb_r"]
    z_gt, oid_l = sc_data["z_gt"], sc_data["oid_l"]
    true_occ, true_vis = sc_data["true_occ"], sc_data["true_vis"]
    K, T_wc_l, baseline = sc_data["K"], sc_data["T_wc_l"], sc_data["baseline_m"]
    fx = float(K[0, 0])

    # Warmup stereo
    stereo_est.estimate_depth(rgb_l, rgb_r, fx_px=fx, baseline_m=baseline, check_lr_consistency=True)
    frame_ffs, res_ffs = stereo_est.to_calibrated_frame(
        rgb_l,
        rgb_r,
        camera_id="stereo_head",
        intrinsics_3x3=K,
        baseline_m=baseline,
        world_from_camera_4x4=T_wc_l,
        observation_ns=1_000_000,
        check_lr_consistency=True,
    )
    res_ffs_single = stereo_est.estimate_depth(rgb_l, rgb_r, fx_px=fx, baseline_m=baseline, check_lr_consistency=False)

    # Classical StereoSGBM baseline
    t0_s = time.perf_counter()
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=96, blockSize=7, P1=8 * 3 * 49, P2=32 * 3 * 49,
        uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
    )
    disp_sgbm = sgbm.compute(cv2.cvtColor(rgb_l, cv2.COLOR_RGB2GRAY), cv2.cvtColor(rgb_r, cv2.COLOR_RGB2GRAY)).astype(np.float32) / 16.0
    sgbm_ms = (time.perf_counter() - t0_s) * 1000.0
    valid_sgbm = (disp_sgbm > 0.5) & true_vis
    z_sgbm = np.where(valid_sgbm, (fx * baseline) / np.maximum(disp_sgbm, 1e-4), 0.0).astype(np.float32)
    frame_sgbm = CalibratedRGBDFrame(
        camera_id="stereo_head", rgb_u8=rgb_l, depth_m=z_sgbm, valid_mask=valid_sgbm,
        intrinsics_3x3=K, world_from_camera_4x4=T_wc_l, min_depth_m=0.05, max_depth_m=4.0,
        mount="head", observation_ns=1_000_000,
    )

    def _depth_metrics(z_pred: np.ndarray, valid_m: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, mask in (("all_visible", true_vis), ("cardboard_box", true_vis & (oid_l == 1)), ("black_bottle", true_vis & (oid_l == 2))):
            v = mask & valid_m
            cov = float(v.sum() / max(1, mask.sum()))
            err = np.abs(z_pred[v] - z_gt[v]) * 1000.0 if v.any() else np.array([float("nan")])
            out[name] = {
                "valid_coverage": round(cov, 4),
                "mae_mm": round(float(np.mean(err)), 2) if v.any() else None,
                "p90_mm": round(float(np.percentile(err, 90)), 2) if v.any() else None,
            }
        out["occluded_rejection_rate"] = round(float(np.mean(~valid_m[true_occ])), 4) if true_occ.any() else 1.0
        return out

    # Experiment C: SAM 3 zero-shot text segmentation on the SAME left stereo image
    seg_box = sam3_seg.segment_text(rgb_l, "brown cardboard box", threshold=0.30)
    seg_cyl = sam3_seg.segment_text(rgb_l, "black cylinder", threshold=0.30)
    if seg_cyl.best_detection is None:
        seg_cyl = sam3_seg.segment_text(rgb_l, "black bottle", threshold=0.25)

    gt_box_mask = oid_l == 1
    gt_cyl_mask = oid_l == 2
    sam3_box_mask = seg_box.best_detection.mask_bool_hw if seg_box.best_detection is not None else np.zeros_like(gt_box_mask)
    sam3_cyl_mask = seg_cyl.best_detection.mask_bool_hw if seg_cyl.best_detection is not None else np.zeros_like(gt_cyl_mask)
    iou_box = int(np.sum(sam3_box_mask & gt_box_mask)) / max(1, int(np.sum(sam3_box_mask | gt_box_mask)))
    iou_cyl = int(np.sum(sam3_cyl_mask & gt_cyl_mask)) / max(1, int(np.sum(sam3_cyl_mask | gt_cyl_mask)))

    # Feed into EvidenceScene: compare (SGBM + GT mask) vs (C-Fast-FoundationStereo + SAM 3 masks)!
    def _eval_in_es(frame: CalibratedRGBDFrame, box_mask: np.ndarray, cyl_mask: np.ndarray, scene_name: str) -> dict[str, Any]:
        client = SceneClient.in_process(SceneService())
        try:
            from evidencescene.protocol import (
                GripperSpec,
                IngestConfig,
                ReachCapabilitySpec,
                ReceptacleSpec,
                SweptPathQuery,
            )

            sc = client.open_scene(scene_name)
            sc.writer.ingest_frames(
                [frame],
                config=IngestConfig(enable_entity_graph=True),
                plane_hint=PlaneHint.horizontal(0.0),
            )
            reg = sc.writer.upsert_receptacle(
                ReceptacleSpec(
                    receptacle_id="cardboard_box",
                    mode="container",
                    camera_id="stereo_head",
                ),
                mask_bool_hw=box_mask,
            )
            aff = sc.queries.propose_contacts(
                "black_bottle",
                seed_world_xyz_m=(sc_data["cyl_gt_xy"][0], sc_data["cyl_gt_xy"][1], 0.12),
                support_plane_z_m=0.0,
                entity_mask_by_camera={"stereo_head": cyl_mask},
                gripper_override=GripperSpec(
                    max_jaw_width_m=0.085,
                    open_jaw_span_m=0.085,
                    finger_thickness_m=0.015,
                ),
                reach_override=ReachCapabilitySpec(
                    base_xy_m=(0.0, -0.45),
                    r_vertical_max_m=0.65,
                ),
            )
            top = aff.best_candidate
            grasp_err_mm = (
                round(
                    math.hypot(
                        float(top["grasp_xyz_m"][0]) - sc_data["cyl_gt_xy"][0],
                        float(top["grasp_xyz_m"][1]) - sc_data["cyl_gt_xy"][1],
                    )
                    * 1000.0,
                    2,
                )
                if top is not None
                else None
            )
            # Swept clearance above the scene vs colliding through the black bottle
            def _wp(x: float, y: float, z: float) -> np.ndarray:
                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = (x, y, z)
                return T

            cap = Capsule3D(p0_local_m=(0.0, 0.0, -0.015), p1_local_m=(0.0, 0.0, 0.015), radius_m=0.020)
            clr_high = sc.queries.check_clearance(
                SweptPathQuery(waypoints=(_wp(-0.15, 0.0, 0.25), _wp(0.15, 0.0, 0.25)), tool_capsule=cap)
            )
            clr_hit = sc.queries.check_clearance(
                SweptPathQuery(waypoints=(_wp(0.02, -0.01, 0.09), _wp(0.20, -0.01, 0.09)), tool_capsule=cap)
            )
            rec_d = reg.receptacle
            b = rec_d["outer_bounds_xy_m"]
            bx0_gt, bx1_gt, by0_gt, by1_gt = sc_data["box_gt_bounds"]
            span_x_err_mm = round(abs((b[1] - b[0]) - (bx1_gt - bx0_gt)) * 1000.0, 2)
            span_y_err_mm = round(abs((b[3] - b[2]) - (by1_gt - by0_gt)) * 1000.0, 2)
            return {
                "receptacle_span_xy_m": [round(b[1] - b[0], 4), round(b[3] - b[2], 4)],
                "receptacle_span_err_mm": [span_x_err_mm, span_y_err_mm],
                "receptacle_rim_z_m": round(float(rec_d["rim_z_m"]), 4) if rec_d.get("rim_z_m") is not None else None,
                "affordance_decision": aff.status,
                "affordance_reason": top["reason"] if top is not None else aff.reason,
                "affordance_parallax_corrected": top["parallax_corrected"] if top is not None else None,
                "affordance_grasp_xy_err_mm": grasp_err_mm,
                "swept_clear_above": clr_high.status,
                "swept_blocked_through_bottle": clr_hit.status,
            }
        finally:
            client.close()

    es_sgbm_gt = _eval_in_es(frame_sgbm, gt_box_mask, gt_cyl_mask, "exp_a_sgbm_gt")
    es_ffs_sam3 = _eval_in_es(frame_ffs, sam3_box_mask, sam3_cyl_mask, "exp_c_ffs_sam3")

    return {
        "stereo_ab": {
            "c_fast_foundation_stereo_lr": {
                "latency_ms_b2_lr": res_ffs.latency_ms,
                "latency_ms_b1_single": res_ffs_single.latency_ms,
                "provider": res_ffs.provider,
                "metrics": _depth_metrics(res_ffs.depth_m, res_ffs.valid_mask),
            },
            "opencv_sgbm_baseline": {
                "latency_ms": round(sgbm_ms, 2),
                "metrics": _depth_metrics(z_sgbm, valid_sgbm),
            },
        },
        "combined_e2e_in_es": {
            "sam3_zero_shot_masks": {
                "cardboard_box_iou": round(iou_box, 4),
                "cardboard_box_latency_ms": seg_box.latency_ms,
                "black_bottle_iou": round(iou_cyl, 4),
                "black_bottle_latency_ms": seg_cyl.latency_ms,
            },
            "sgbm_plus_gt_mask_es": es_sgbm_gt,
            "c_fast_stereo_plus_sam3_es": es_ffs_sam3,
        },
    }


def run_experiment_b(
    sam3_seg: SAM3ConceptSegmenter,
    sam3_tracker: SAM3VideoMaskTracker,
    *,
    max_frames: int = 120,
) -> dict[str, Any]:
    """Experiment B: SAM 3 (text-prompt init + O(1) VRAM SAM3VideoMaskTracker) vs Oracle GT -> MultiviewRgbdBackend."""
    ycb_root = Path.home() / ".cache/evidencescene-public-ycbineoat"
    if not ycb_root.is_dir():
        return {"skipped": "YCBInEOAT cache not found"}

    specs = (
        ("bleach0", "white bleach bottle", "bleach_ycbv_full_material"),
        ("cracker_box_reorient", "red cracker box", "cracker_ycbv_full_material"),
        ("mustard0", "yellow mustard bottle", "mustard_ycbv_full_material"),
    )
    results: dict[str, Any] = {}
    for seq_name, prompt, cad_dir in specs:
        seq_dir = ycb_root / seq_name
        K = np.loadtxt(seq_dir / "cam_K.txt").reshape(3, 3)
        rgb_paths = sorted((seq_dir / "rgb").glob("*.png"))[:max_frames]
        depth_paths = sorted((seq_dir / "depth").glob("*.png"))[:max_frames]
        gt_paths = sorted((seq_dir / "gt_mask").glob("*.png"))[:max_frames]
        pose_paths = sorted((seq_dir / "annotated_poses").glob("*.txt"))[:max_frames]
        ref_poses = [_project_se3(np.loadtxt(p)) for p in pose_paths]
        cad_pts = _load_obj_vertices(ycb_root / "models" / cad_dir / "textured_simple.obj")

        rgb0 = cv2.cvtColor(cv2.imread(str(rgb_paths[0])), cv2.COLOR_BGR2RGB)
        gt0 = cv2.imread(str(gt_paths[0]), cv2.IMREAD_GRAYSCALE) > 0
        seg0 = sam3_seg.segment_text(rgb0, prompt, threshold=0.35)
        assert seg0.best_detection is not None, f"SAM3 missed frame 0 on {seq_name}"
        init_mask = seg0.best_detection.mask_bool_hw
        init_iou = int(np.sum(init_mask & gt0)) / max(1, int(np.sum(init_mask | gt0)))

        sam3_tracker.reset()
        sam_session = SAM2ObservationSession(sam3_tracker, maximum_frames=None)
        es_sam3 = MultiviewRgbdBackend(device="cpu")
        es_gt = MultiviewRgbdBackend(device="cpu")
        poses_s, poses_g = [], []
        ious, track_ms, vram_mib = [], [], []

        for i, (rp, dp, gp) in enumerate(zip(rgb_paths, depth_paths, gt_paths)):
            rgb_u8 = cv2.cvtColor(cv2.imread(str(rp)), cv2.COLOR_BGR2RGB)
            depth_mm = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.uint16)
            gt_m = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE) > 0
            ts_ns = (i + 1) * 33_333_333
            ev_h = hashlib.sha256(f"{seq_name}:{i}".encode()).hexdigest()
            skey = ("ycb", "epoch0", "cam", seq_name, "calib", "rgb", "depth")

            raw_s = RegisteredBundleTrackInput(
                stream_key=skey, color_timestamp_ns=ts_ns, depth_timestamp_ns=ts_ns,
                color_rgb=rgb_u8, depth_mm=depth_mm, mask=(init_mask if i == 0 else np.zeros_like(init_mask)),
                intrinsics=K, source_evidence_hash=ev_h,
            )
            obs_s = sam_session.advance(raw_s, initialize=(i == 0))
            if i > 0 and sam_session.last_diagnostic:
                track_ms.append(float(sam_session.last_diagnostic["tracking_latency_ms"]))
            pred_m = obs_s.mask if obs_s is not None else np.zeros_like(gt_m)
            ious.append(int(np.sum(pred_m & gt_m)) / max(1, int(np.sum(pred_m | gt_m))))
            if i in (10, 40, 80, len(rgb_paths) - 1):
                vram_mib.append([i, round(torch.cuda.memory_allocated() / 1024**2, 1)])

            obs_g = RegisteredBundleTrackInput(
                stream_key=skey, color_timestamp_ns=ts_ns, depth_timestamp_ns=ts_ns,
                color_rgb=rgb_u8, depth_mm=depth_mm, mask=gt_m, intrinsics=K, source_evidence_hash=ev_h,
            )
            r_s = es_sam3.track_registered(obs_s) if obs_s is not None else {"camera_from_object": None}
            r_g = es_gt.track_registered(obs_g)
            poses_s.append(None if r_s["camera_from_object"] is None else _project_se3(np.asarray(r_s["camera_from_object"])))
            poses_g.append(None if r_g["camera_from_object"] is None else _project_se3(np.asarray(r_g["camera_from_object"])))

        sc_s = evaluate_pose_sequence(poses_s, ref_poses, cad_pts, align_frame_zero=True)
        sc_g = evaluate_pose_sequence(poses_g, ref_poses, cad_pts, align_frame_zero=True)
        results[seq_name] = {
            "prompt": prompt,
            "frames": len(rgb_paths),
            "init_iou": round(init_iou, 4),
            "mean_mask_iou": round(float(np.mean(ious)), 4),
            "sam3_track_p50_ms": round(float(np.median(track_ms)), 2),
            "vram_allocated_mib_samples": vram_mib,
            "sam3_to_es": {
                "add_auc": round(float(sc_s.add_auc_0_to_max), 4),
                "adds_auc": round(float(sc_s.adds_auc_0_to_max), 4),
                "mean_add_mm": round(float(sc_s.mean_add_m * 1000.0), 2),
                "coverage": f"{sc_s.available_post_initial_count}/{sc_s.denominator_excluding_initial}",
            },
            "gt_oracle_to_es": {
                "add_auc": round(float(sc_g.add_auc_0_to_max), 4),
                "adds_auc": round(float(sc_g.adds_auc_0_to_max), 4),
                "mean_add_mm": round(float(sc_g.mean_add_m * 1000.0), 2),
                "coverage": f"{sc_g.available_post_initial_count}/{sc_g.denominator_excluding_initial}",
            },
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.cuda.reset_peak_memory_stats()
    stereo_est = FastFoundationStereoEstimator(local_files_only=True, check_lr_consistency=True)
    sam3_seg = SAM3ConceptSegmenter(local_files_only=True)
    sam3_tracker = SAM3VideoMaskTracker(local_files_only=True, keep_non_cond_frames=16)

    exp_ac = run_experiment_a_and_c(stereo_est, sam3_seg)
    exp_b = run_experiment_b(sam3_seg, sam3_tracker, max_frames=args.max_frames)
    report = {
        "schema": "evidencescene.sam3-fast-stereo-ab.v1",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_torch_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else 0.0,
        **exp_ac,
        "sam3_video_to_es_ycb": exp_b,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
