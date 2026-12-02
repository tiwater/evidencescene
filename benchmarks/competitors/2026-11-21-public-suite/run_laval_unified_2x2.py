#!/usr/bin/env python3
"""Run Real-Video Unified-Branch 2x2 Factorial (Gate G+R x RevisableSurfelMap S) and 71-update C11 Schur bench on Laval."""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
import gc
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from tempfile import TemporaryDirectory, mkdtemp
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evidencescene.observability.factor_graph_observability as fgo_mod  # noqa: E402
from evidencescene.metrics import (  # noqa: E402
    compute_moving_block_bootstrap_ci,
    evaluate_pose_sequence,
    evaluate_surface_reconstruction,
    per_frame_auc_contributions,
)
from evidencescene.observability import evaluate_schur_observability_gate  # noqa: E402
from evidencescene.primitives import backproject_masked_depth_points  # noqa: E402
from evidencescene.surface import (  # noqa: E402
    RevisableSurfelMap,
    select_existing_points_shadow,
)
from suite_common import (  # noqa: E402
    LAVAL_ACTION_IDS,
    default_paths,
    erode_mask_3x3,
    open_laval_frames_and_gt,
    polar_so3,
    sample_mesh_surface_points,
    write_json,
)

EXPECTED_P2P_COMMIT = "51856226610df75e5c06e8de545bd27f7c4ba99c"


def _save_frame_pose(directory: Path, index: int, pose):
    path = directory / f"{index:06d}.json"
    temporary = path.with_suffix(".tmp")
    write_json(temporary, {"frame": index, "pose": None if pose is None else pose.tolist()})
    temporary.replace(path)


def _read_frame_poses(directory: Path, count: int):
    committed = []
    retained = []
    last = None
    for index in range(count):
        record = json.loads((directory / f"{index:06d}.json").read_text())
        if record["frame"] != index:
            raise ValueError(f"Unexpected frame {record['frame']} in pose file for {index}")
        pose = record["pose"]
        if pose is not None:
            pose = last = np.asarray(pose, dtype=np.float64)
        committed.append(pose)
        retained.append(last)
    return committed, retained


class CapturedJacobians:
    """Replay gate-off inputs in order while keeping only the current pair in RAM."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.count = 0

    def append(self, ax: np.ndarray, ay: np.ndarray, candidate_slot: int):
        path = self.directory / f"{self.count}.npz"
        np.savez_compressed(path, ax=ax, ay=ay, cand_slot=candidate_slot)
        self.count += 1

    def __len__(self):
        return self.count

    def __iter__(self):
        for index in range(self.count):
            with np.load(self.directory / f"{index}.npz", allow_pickle=False) as data:
                yield {"ax": data["ax"], "ay": data["ay"], "cand_slot": int(data["cand_slot"].item())}


def _predict_tapir_chunks(estimate, video_size, *, query_features, causal_context, query_chunk_size, **options):
    """Consume the runner's private CPU context in disjoint query slices."""
    import torch

    count = query_features.lowres[0].shape[1]
    tensors = [tensor for layer in causal_context or () for tensor in layer.values()]
    # The initial context can share storage between refinement iterations.
    # Such inputs must be passed intact to TAPIR's default allocator.
    reusable = (tensors and all(t.is_contiguous() and t.device.type == "cpu" for t in tensors)
                and len({t.untyped_storage().data_ptr() for t in tensors}) == len(tensors))
    if (not reusable or count <= query_chunk_size or not options.get("get_causal_context")
            or options.get("is_training") or options.get("query_points_in_video") is not None):
        return estimate(video_size, query_features=query_features, causal_context=causal_context,
                        query_chunk_size=query_chunk_size, **options)

    predictions = {}
    for start in range(0, count, query_chunk_size):
        span = slice(start, min(count, start + query_chunk_size))
        features = query_features._replace(lowres=[level[:, span] for level in query_features.lowres],
                                           hires=[level[:, span] for level in query_features.hires])
        context = [{key: tensor[:, span] for key, tensor in layer.items()} for layer in causal_context]
        chunk = estimate(video_size, query_features=features, causal_context=context,
                         query_chunk_size=query_chunk_size, **options)
        # The original method has finished reading this span. Later chunks
        # access different queries and see their original temporal history.
        for source, target in zip(chunk.pop("causal_context"), context, strict=True):
            for key, tensor in source.items():
                target[key].copy_(tensor)
        for name, levels in chunk.items():
            if name not in predictions:
                predictions[name] = [[] for _ in levels]
            for parts, level in zip(predictions[name], levels, strict=True):
                parts.append(level)
    output = {name: [torch.cat(parts, dim=1) for parts in levels] for name, levels in predictions.items()}
    output["causal_context"] = causal_context
    return output


def _malloc_trim():
    """Return the platform's optional allocator hook for releasing idle heap pages."""
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
    return trim


def _cpu_memory_sample(tracker):
    """Count distinct live TAPIR causal-context storages without copying tensors."""
    storages = {}
    for layer in tracker._causal_state or ():
        for tensor in layer.values():
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    sample = {"tracks": len(tracker.query_points) if tracker.query_points is not None else 0,
              "causal_storage_bytes": sum(storages.values())}
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            field, _, value = line.partition(":")
            if field in ("VmRSS", "VmHWM"):
                sample[field + "_KiB"] = int(value.split()[0])
    return sample


def _invert_se3(pose: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    r_t = pose[:3, :3].T
    inv[:3, :3] = r_t
    inv[:3, 3] = -r_t @ pose[:3, 3]
    return inv


def _extract_gtsam_observability(
    graph: Any,
    values: Any,
    candidate_frame_id: int,
) -> dict[str, Any]:
    """Extract C0 prior-connected component and unreduced whitened (Ax, Ay) Jacobians."""
    import gtsam

    adjacency: dict[int, set[int]] = defaultdict(set)
    roots: list[int] = []
    factors = [graph.at(i) for i in range(graph.size())]
    for factor in factors:
        keys = [int(k) for k in factor.keys()]
        if type(factor).__name__ == "PriorFactorPose3":
            roots.extend(keys)
        for k in keys:
            adjacency[k].update(keys)

    if len(roots) != 1:
        return {
            "connected": False,
            "is_root": False,
            "anchored_landmarks": 0,
            "ax": None,
            "ay": None,
            "cand_slot": -1,
            "component_pose_count": 0,
        }

    root = roots[0]
    cand_key = int(gtsam.symbol("x", int(candidate_frame_id)))
    if cand_key == root:
        return {
            "connected": True,
            "is_root": True,
            "anchored_landmarks": 0,
            "ax": None,
            "ay": None,
            "cand_slot": -1,
            "component_pose_count": 1,
        }

    comp = {root}
    queue = [root]
    while queue:
        cur = queue.pop()
        for nxt in adjacency[cur] - comp:
            comp.add(nxt)
            queue.append(nxt)

    if cand_key not in comp:
        return {
            "connected": False,
            "is_root": False,
            "anchored_landmarks": 0,
            "ax": None,
            "ay": None,
            "cand_slot": -1,
            "component_pose_count": sum(1 for k in comp if chr(k >> 56) == "x"),
        }

    pose_keys = sorted(k for k in comp if chr(k >> 56) == "x" and k != root)
    lm_keys = sorted(k for k in comp if chr(k >> 56) == "l")
    pose_offsets = {k: 6 * i for i, k in enumerate(pose_keys)}
    lm_offsets = {k: 3 * i for i, k in enumerate(lm_keys)}
    cand_slot = pose_keys.index(cand_key)

    anchored_lms: set[int] = set()
    linearized: list[tuple[list[int], np.ndarray]] = []
    row_count = 0

    for factor in factors:
        fkeys = [int(k) for k in factor.keys()]
        if not set(fkeys).issubset(comp):
            continue
        if type(factor).__name__ == "PriorFactorPose3":
            continue
        if cand_key in fkeys:
            for fk in fkeys:
                if chr(fk >> 56) == "l":
                    anchored_lms.add(fk)
        linear = factor.linearize(values)
        lkeys = [int(k) for k in linear.keys()]
        container = gtsam.GaussianFactorGraph()
        container.push_back(linear)
        a_f, _ = container.jacobian(gtsam.Ordering(lkeys))
        linearized.append((lkeys, a_f))
        row_count += a_f.shape[0]

    ax = np.zeros((row_count, 6 * len(pose_keys)), dtype=np.float64)
    ay = np.zeros((row_count, 3 * len(lm_keys)), dtype=np.float64)
    row_start = 0
    for lkeys, a_f in linearized:
        rows = slice(row_start, row_start + a_f.shape[0])
        row_start += a_f.shape[0]
        off = 0
        for k in lkeys:
            w = 6 if chr(k >> 56) == "x" else 3
            blk = a_f[:, off : off + w]
            off += w
            if k == root:
                continue
            if k in pose_offsets:
                c0 = pose_offsets[k]
                ax[rows, c0 : c0 + 6] = blk
            elif k in lm_offsets:
                c0 = lm_offsets[k]
                ay[rows, c0 : c0 + 3] = blk
    return {
        "connected": True,
        "is_root": False,
        "anchored_landmarks": len(anchored_lms),
        "ax": ax,
        "ay": ay,
        "cand_slot": cand_slot,
        "component_pose_count": len(pose_keys) + 1,
    }


def _snapshot_surface_metrics(
    surfel_map: RevisableSurfelMap,
    model_points_m: np.ndarray,
    *,
    budget: int = 1500,
) -> dict[str, Any]:
    full_xyz, full_sup, full_cams, full_keys = surfel_map.snapshot(
        minimum_observation_support=2,
        maximum_point_count=surfel_map.maximum_voxels,
        include_voxel_keys=True,
    )
    if len(full_xyz) == 0:
        return {
            "P10_pct": 0.0,
            "C10_pct": 0.0,
            "F1_10_pct": 0.0,
            "F95_mm": float("inf"),
            "R95_mm": float("inf"),
            "full_P10_pct": 0.0,
            "full_C10_pct": 0.0,
            "supported_surfels": 0,
            "selected_points": 0,
        }
    sel = select_existing_points_shadow(full_xyz, full_sup, full_cams, full_keys, budget=budget)
    pts_budget = full_xyz[sel["indices"]]
    sc_budget = evaluate_surface_reconstruction(
        pts_budget, model_points_m, threshold_m=0.010, grid_voxel_size_m=0.004
    )
    sc_full = evaluate_surface_reconstruction(
        full_xyz, model_points_m, threshold_m=0.010, grid_voxel_size_m=0.004
    )
    return {
        "P10_pct": round(sc_budget.precision_pct, 2),
        "C10_pct": round(sc_budget.coverage_pct, 2),
        "F1_10_pct": round(sc_budget.f1_pct, 2),
        "F95_mm": round(sc_budget.forward_p95_mm, 2),
        "R95_mm": round(sc_budget.reverse_p95_mm, 2),
        "full_P10_pct": round(sc_full.precision_pct, 2),
        "full_C10_pct": round(sc_full.coverage_pct, 2),
        "full_F95_mm": round(sc_full.forward_p95_mm, 2),
        "supported_surfels": int(len(full_xyz)),
        "selected_points": int(len(pts_budget)),
    }


def _run_action_with_gate(
    *,
    action: str,
    enable_gate: bool,
    device: str,
    paths: dict[str, Path],
    captured_jacobians: CapturedJacobians,
    keyframe_directory: Path,
    pose_directory: Path,
    defer_scoring: bool = False,
    flush_batch=None,
) -> dict[str, Any]:
    """Run real Point2Pose (F1+F2) with Gate OFF or ON and parallel S OFF / S ON RevisableSurfelMap."""
    p2p_root = paths["point2pose_root"]
    if str(p2p_root) not in sys.path:
        sys.path.insert(0, str(p2p_root))
    import torch
    from omegaconf import OmegaConf
    from point2pose.data_types.frame import Frame
    from point2pose.pipeline.modular_pipeline import ModularPipeline

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)

    dbg_dir = paths["run_cache"] / "laval-2x2-debug" / f"{action}-gate-{int(enable_gate)}"
    dbg_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(p2p_root / "configs/ycbinisaac/eccv_final.yaml")
    cfg.pipeline.params.max_num_obj = 1
    cfg.pipeline.params.use_segmenter = False
    cfg.pipeline.params.debug_dir = str(dbg_dir)
    cfg.pipeline.params.pose_save_path = str(dbg_dir / "poses")
    cfg.pipeline.params.meta_data_save_path = str(dbg_dir / "meta")
    cfg.pipeline.params.save_pose = False
    cfg.pipeline.params.save_meta_data = False
    cfg.pipeline.params.save_key_points = False
    cfg.pipeline.params.save_cropped_pcd = False
    cfg.pipeline.params.sdf_mesh_save_every = 0
    cfg.reconstructor.params.sdf_use_gpu = False
    cfg.reconstructor.params.sdf_fuse_color = False
    cfg.tracker.params.checkpoint_path = str(paths["bootstapir_checkpoint"])
    cfg.tracker.params.device = device
    cfg.pipeline.params.device = device
    cfg.sampler.params.device = device
    if hasattr(cfg, "visualization") and hasattr(cfg.visualization, "params"):
        cfg.visualization.params.save_images = False
        cfg.visualization.params.visualize_points = False
        cfg.visualization.params.output_image_dir = str(dbg_dir / "vis")

    frames, intrinsics, gt_poses, model_path = open_laval_frames_and_gt(paths["laval_root"] / action)
    model_samples = sample_mesh_surface_points(model_path, num_samples=100_000, seed=17)
    # Reference mesh in Frame-0 camera coordinates (matching Frame-0 Vicon pose)
    gt0 = gt_poses[0]
    model_pts_frame0 = model_samples @ gt0[:3, :3].T + gt0[:3, 3]

    pipe = ModularPipeline(cfg)
    if device == "cpu":
        model = pipe.frontend.tracker._model
        model.estimate_trajectories = partial(_predict_tapir_chunks, model.estimate_trajectories)

    # F2 repair: make SVDClusterRANSACRegister return refined_T when applied and not reverted
    orig_register = pipe.frontend.register.register

    def fixed_register(*args, **kwargs):
        t_ret, stats = orig_register(*args, **kwargs)
        sdf_info = stats.get("sdf_refine") or {}
        gate_info = stats.get("final_inlier_gate") or {}
        if sdf_info.get("applied") and not gate_info.get("applied"):
            best_idx = int(stats["best_cluster_idx"])
            t_ret = np.asarray(stats["clusters"][best_idx]["T"], dtype=np.float64).copy()
        return t_ret, stats

    pipe.frontend.register.register = fixed_register

    # Dual RevisableSurfelMap instances isolating S OFF vs S ON on identical gate stream
    map_s_off = RevisableSurfelMap(
        voxel_size_m=0.004, maximum_voxels=250_000, maximum_live_bytes=128 * 1024 * 1024
    )
    map_s_on = RevisableSurfelMap(
        voxel_size_m=0.004, maximum_voxels=250_000, maximum_live_bytes=128 * 1024 * 1024
    )

    state: dict[str, Any] = {
        "frame_id": -1,
        "eroded_mask": None,
        "depth_m": None,
        "pre_obj_pose": None,
        "rejected_current_kf": False,
        "last_integrated_poses": {},  # kf_idx -> 4x4 camera_from_object
        "delta_revision_times_ms": [],
        "gate_stats": {"updates": 0, "admitted": 0, "rejected_disconnected": 0, "rejected_rank_or_schur": 0},
        "mid_snapshot": {"s_off": None, "s_on": None},
    }

    orig_update = pipe.kf_graph.update
    orig_integrate = pipe.sdf_builder.integrate_keyframe

    def hooked_update(keyframes):
        import gtsam

        if not keyframes:
            return orig_update(keyframes)
        obj = pipe.objects[0]
        state["pre_obj_pose"] = obj.pose.copy()
        state["rejected_current_kf"] = False
        if enable_gate:
            opt = pipe.kf_graph._get_optimizer(obj.id)
            snap_graph = gtsam.NonlinearFactorGraph(opt._graph)
            snap_values = gtsam.Values(opt._values)
            snap_ins_poses = set(opt._inserted_poses)
            snap_ins_lms = set(opt._inserted_landmarks)
            snap_ins_lm_ids = list(opt.inserted_landmark_ids)
            snap_init = bool(opt._initialized)
            snap_prev_pose_inv = opt._prev_pose_inv.copy()
            snap_prev_fid = int(opt._prev_frame_id)
            snap_xo = opt.Xo
            snap_last_kf_pose = {k: v.copy() for k, v in pipe.kf_graph._last_kf_pose.items()}
            snap_last_kf_idx = dict(pipe.kf_graph._last_kf_idx)
            snap_kfs_by_frame = {oid: dict(fmap) for oid, fmap in pipe.kf_graph._keyframes_by_obj_frame.items()}
            # Snapshot existing keyframe poses before optimization
            pre_kf_poses = {
                int(k): np.asarray(kf_obj.pose, dtype=np.float64).copy()
                for k, kf_obj in pipe.kf_graph._keyframes_by_obj_frame.get(obj.id, {}).items()
            }
            pre_new_kf_poses = {id(k): np.asarray(k.pose, dtype=np.float64).copy() for k in keyframes}
        updated_poses, updated_landmarks = orig_update(keyframes)
        state["gate_stats"]["updates"] += len(keyframes)

        for kf in keyframes:
            opt = pipe.kf_graph._get_optimizer(kf.obj_id)
            obs = _extract_gtsam_observability(opt._graph, opt._values, int(kf.frame_id))
            if obs["is_root"]:
                admitted = True
                reason = "root_prior"
            elif not obs["connected"]:
                admitted = False
                reason = "disconnected_from_prior"
            else:
                gate_rep = evaluate_schur_observability_gate(
                    pose_jacobian_ax=obs["ax"],
                    landmark_jacobian_ay=obs["ay"],
                    candidate_pose_index=obs["cand_slot"],
                    required_pose_rank=6,
                    tolerance_scales=(0.1, 1.0, 10.0),
                    minimum_translational_singular_value=1e-4,
                    maximum_translational_condition_number=1e6,
                )
                admitted = bool(gate_rep.admitted) and (obs["anchored_landmarks"] >= 3)
                reason = (
                    gate_rep.reason
                    if gate_rep.admitted and obs["anchored_landmarks"] >= 3
                    else ("insufficient_anchored_landmarks" if obs["anchored_landmarks"] < 3 else gate_rep.reason)
                )
                if not enable_gate:
                    captured_jacobians.append(obs["ax"], obs["ay"], int(obs["cand_slot"]))

            if admitted:
                state["gate_stats"]["admitted"] += 1
            elif reason == "disconnected_from_prior":
                state["gate_stats"]["rejected_disconnected"] += 1
            else:
                state["gate_stats"]["rejected_rank_or_schur"] += 1

            if enable_gate and not admitted:
                state["rejected_current_kf"] = True
                opt._graph = snap_graph
                opt._values = snap_values
                opt._inserted_poses = snap_ins_poses
                opt._inserted_landmarks = snap_ins_lms
                opt.inserted_landmark_ids = snap_ins_lm_ids
                opt._initialized = snap_init
                opt._prev_pose_inv = snap_prev_pose_inv
                opt._prev_frame_id = snap_prev_fid
                opt.Xo = snap_xo
                pipe.kf_graph._last_kf_pose = snap_last_kf_pose
                pipe.kf_graph._last_kf_idx = snap_last_kf_idx
                pipe.kf_graph._keyframes_by_obj_frame = snap_kfs_by_frame
                for fid_prev, kf_ref in pipe.kf_graph._keyframes_by_obj_frame.get(obj.id, {}).items():
                    if fid_prev in pre_kf_poses:
                        kf_ref.pose = pre_kf_poses[fid_prev].copy()
                        kf_ref.update_kps()
                for k_new in keyframes:
                    if id(k_new) in pre_new_kf_poses:
                        k_new.pose = pre_new_kf_poses[id(k_new)].copy()
                        k_new.update_kps()
                return {}, {}

        # If S ON is running in parallel, apply any revised historical keyframe poses now
        revision_batch: dict[str, tuple[str, np.ndarray]] = {}
        if not (enable_gate and state["rejected_current_kf"]):
            cur_new_kfs = {int(k.kf_idx) for k in keyframes}
            for _fid, kf_ref in pipe.kf_graph._keyframes_by_obj_frame.get(obj.id, {}).items():
                kidx = int(kf_ref.kf_idx)
                if kidx in cur_new_kfs or kidx not in state["last_integrated_poses"]:
                    continue
                new_p = np.asarray(kf_ref.pose, dtype=np.float64)
                old_p = state["last_integrated_poses"].get(kidx)
                if old_p is not None and not np.allclose(old_p, new_p, rtol=0.0, atol=1e-12):
                    pts_cam = np.load(keyframe_directory / f"{kidx}.npy", mmap_mode="r", allow_pickle=False)
                    t_oc = _invert_se3(new_p)
                    pts_obj = pts_cam @ t_oc[:3, :3].T + t_oc[:3, 3]
                    revision_batch[f"kf_{kidx:04d}"] = ("chest", pts_obj)
                    state["last_integrated_poses"][kidx] = new_p.copy()
            if revision_batch:
                t_rev0 = time.perf_counter()
                map_s_on.update(revision_batch)
                state["delta_revision_times_ms"].append((time.perf_counter() - t_rev0) * 1000.0)

        return updated_poses, updated_landmarks

    def hooked_integrate(obj, keyframe):
        # F1 repair: preserve obj.pose when promoted keyframe is from an earlier frame
        if int(keyframe.frame_id) != int(state["frame_id"]) and state["pre_obj_pose"] is not None:
            obj.pose = state["pre_obj_pose"].copy()

        if enable_gate and state["rejected_current_kf"]:
            return False

        sdf_ok = orig_integrate(obj=obj, keyframe=keyframe)

        # Integrate into RevisableSurfelMap unified surface branch using promoted keyframe's own RGB-D frame
        kidx = int(keyframe.kf_idx)
        if kidx in state["last_integrated_poses"]:
            return sdf_ok
        kf_f = frames[int(keyframe.frame_id)]
        if kf_f["status"] == "available" and kf_f["mask"].any():
            kf_eroded = erode_mask_3x3(kf_f["mask"])
            if kf_eroded.any():
                pts_cam = backproject_masked_depth_points(
                    kf_f["depth_m"],
                    kf_eroded,
                    intrinsics,
                    minimum_depth_m=0.1,
                    maximum_depth_m=2.0,
                    pixel_stride=1,
                )
                if len(pts_cam) > 0:
                    pose_kf = np.asarray(keyframe.pose, dtype=np.float64).copy()
                    t_oc = _invert_se3(pose_kf)
                    pts_obj = pts_cam @ t_oc[:3, :3].T + t_oc[:3, 3]
                    kf_name = f"kf_{kidx:04d}"
                    np.save(keyframe_directory / f"{kidx}.npy", pts_cam, allow_pickle=False)
                    state["last_integrated_poses"][kidx] = pose_kf
                    map_s_off.update({kf_name: ("chest", pts_obj)})
                    map_s_on.update({kf_name: ("chest", pts_obj)})
        return sdf_ok

    pipe.kf_graph.update = hooked_update
    pipe.sdf_builder.integrate_keyframe = hooked_integrate

    # CPU query features survive keyframe insertion; retaining the backward graphs
    # for those features exhausts host memory on the longer recorded trajectories.
    step = torch.no_grad()(pipe.step) if device == "cpu" else pipe.step
    trim = _malloc_trim() if device == "cpu" else None
    for f in frames:
        idx = int(f["index"])
        state["frame_id"] = idx
        state["rejected_current_kf"] = False
        committed_pose = None
        if f["status"] != "available" or not f["mask"].any():
            state["eroded_mask"] = None
            state["depth_m"] = None
        else:
            eroded = erode_mask_3x3(f["mask"])
            if not eroded.any():
                state["eroded_mask"] = None
                state["depth_m"] = None
            else:
                state["eroded_mask"] = eroded
                state["depth_m"] = f["depth_m"]
                frame = Frame(
                    id=idx,
                    rgb=f["rgb"],
                    depth=f["depth_m"],
                    mask=torch.from_numpy(eroded.astype(np.uint8))[None, None].to(device),
                    intrinsics=intrinsics,
                    depth_factor=1.0,
                    timestamp=(idx + 1) / 1e9,
                )
                pose = step(frame)
                lost = bool(pipe.objects[0].lost)
                pose_mat = polar_so3(np.asarray(pose[0], dtype=np.float64)) if (pose is not None and not lost) else None
                if not (enable_gate and state["rejected_current_kf"]):
                    committed_pose = pose_mat

        _save_frame_pose(pose_directory, idx, committed_pose)
        if flush_batch is not None and ((idx + 1) % 8 == 0 or idx + 1 == len(frames)):
            flush_batch(pose_directory, idx + 1)
        if trim is not None:
            trim(0)
        if device == "cpu" and (idx % 10 == 0 or idx == len(frames) - 1):
            sample = _cpu_memory_sample(pipe.frontend.tracker)
            print(f"[Laval-2x2] memory {json.dumps(dict(frame=idx, gate_on=enable_gate, **sample))}", flush=True)

        if action == "cookiejar" and idx == 150:
            state["mid_snapshot"]["s_off"] = _snapshot_surface_metrics(map_s_off, model_pts_frame0)
            state["mid_snapshot"]["s_on"] = _snapshot_surface_metrics(map_s_on, model_pts_frame0)

    surf_term_off = _snapshot_surface_metrics(map_s_off, model_pts_frame0)
    surf_term_on = _snapshot_surface_metrics(map_s_on, model_pts_frame0)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    tracking = {
        "action": action,
        "enable_gate": enable_gate,
        "gate_stats": state["gate_stats"],
        "s_off_terminal_surface": surf_term_off,
        "s_on_terminal_surface": surf_term_on,
        "cookiejar_f150_surface": state["mid_snapshot"] if action == "cookiejar" else None,
        "delta_revision_count": len(state["delta_revision_times_ms"]),
        "delta_revision_median_ms": round(float(np.median(state["delta_revision_times_ms"])), 3)
        if state["delta_revision_times_ms"]
        else 0.0,
    }
    if defer_scoring:
        return tracking
    return {**tracking, **score_frame_directory(pose_directory, gt_poses, model_samples)}


def score_frame_directory(pose_directory, gt_poses, model_samples):
    """Compute the frozen Vicon and bootstrap metrics from independently saved poses."""
    committed_poses, retained_poses = _read_frame_poses(pose_directory, len(gt_poses))
    comm_sc_10 = evaluate_pose_sequence(committed_poses, gt_poses, model_samples, threshold_m=0.010)
    comm_sc_20 = evaluate_pose_sequence(committed_poses, gt_poses, model_samples, threshold_m=0.020)
    ret_sc_10 = evaluate_pose_sequence(retained_poses, gt_poses, model_samples, threshold_m=0.010)

    c_add, c_adds = per_frame_auc_contributions(committed_poses, gt_poses, model_samples)
    r_add, r_adds = per_frame_auc_contributions(retained_poses, gt_poses, model_samples)
    ci_comm_add = compute_moving_block_bootstrap_ci(c_add, block_length=20, num_resamples=2000, seed=20261121)
    ci_ret_add = compute_moving_block_bootstrap_ci(r_add, block_length=20, num_resamples=2000, seed=20261121)

    pose_summary = {
        "denominator": comm_sc_10.denominator_excluding_initial,
        "committed_avail": comm_sc_10.available_post_initial_count,
        "retained_avail": ret_sc_10.available_post_initial_count,
        "adds_le_10mm": comm_sc_10.adds_le_threshold_count,
        "add_le_10mm": comm_sc_10.add_le_threshold_count,
        "add_le_20mm": comm_sc_20.add_le_threshold_count,
        "strict_10mm_10deg": comm_sc_10.strict_threshold_count,
        "committed_add_auc": round(comm_sc_10.add_auc_0_to_max, 4),
        "committed_add_auc_ci95": [round(ci_comm_add.ci_low, 4), round(ci_comm_add.ci_high, 4)],
        "retained_add_auc": round(ret_sc_10.add_auc_0_to_max, 4),
        "retained_add_auc_ci95": [round(ci_ret_add.ci_low, 4), round(ci_ret_add.ci_high, 4)],
        "committed_adds_auc": round(comm_sc_10.adds_auc_0_to_max, 4),
        "mean_add_mm": round((comm_sc_10.mean_add_m or 0.0) * 1000.0, 2),
    }

    return {"pose": pose_summary, "committed_poses": committed_poses}


def _benchmark_captured_schur_updates(captured: CapturedJacobians) -> dict[str, Any]:
    """Compare C11 native vs pure-NumPy evaluate_schur_observability_gate across real Laval updates."""
    if not captured:
        return {"count": 0}
    orig_native = fgo_mod.NATIVE
    try:
        # Verify 100% parity
        mismatches = 0
        fast_count = 0
        for item in captured:
            fgo_mod.NATIVE = orig_native
            rep_nat = evaluate_schur_observability_gate(
                pose_jacobian_ax=item["ax"],
                landmark_jacobian_ay=item["ay"],
                candidate_pose_index=item["cand_slot"],
            )
            if orig_native is not None and item["ax"].shape[1] <= 192 and item["ax"].shape[0] >= item["ax"].shape[1]:
                fast_count += 1
            fgo_mod.NATIVE = None
            rep_py = evaluate_schur_observability_gate(
                pose_jacobian_ax=item["ax"],
                landmark_jacobian_ay=item["ay"],
                candidate_pose_index=item["cand_slot"],
            )
            if rep_nat.admitted != rep_py.admitted or rep_nat.marginal_pose_rank != rep_py.marginal_pose_rank:
                mismatches += 1

        # Benchmark C11 native path
        fgo_mod.NATIVE = orig_native
        nat_times_us: list[float] = []
        for _ in range(5):
            for item in captured:
                evaluate_schur_observability_gate(
                    pose_jacobian_ax=item["ax"],
                    landmark_jacobian_ay=item["ay"],
                    candidate_pose_index=item["cand_slot"],
                )
        for _ in range(25):
            for item in captured:
                t0 = time.perf_counter()
                evaluate_schur_observability_gate(
                    pose_jacobian_ax=item["ax"],
                    landmark_jacobian_ay=item["ay"],
                    candidate_pose_index=item["cand_slot"],
                )
                nat_times_us.append((time.perf_counter() - t0) * 1e6)

        # Benchmark Python/NumPy fallback
        fgo_mod.NATIVE = None
        py_times_us: list[float] = []
        for _ in range(10):
            for item in captured:
                t0 = time.perf_counter()
                evaluate_schur_observability_gate(
                    pose_jacobian_ax=item["ax"],
                    landmark_jacobian_ay=item["ay"],
                    candidate_pose_index=item["cand_slot"],
                )
                py_times_us.append((time.perf_counter() - t0) * 1e6)
    finally:
        fgo_mod.NATIVE = orig_native

    nat_med_us = float(np.median(nat_times_us))
    nat_mean_us = float(np.mean(nat_times_us))
    py_med_us = float(np.median(py_times_us))
    return {
        "connected_noninitial_updates": len(captured),
        "c11_fast_path_eligible_count": fast_count,
        "parity_mismatches": mismatches,
        "c11_median_us": round(nat_med_us, 2),
        "c11_mean_us": round(nat_mean_us, 2),
        "numpy_median_us": round(py_med_us, 2),
        "speedup_vs_numpy_x": round(py_med_us / max(nat_med_us, 1e-6), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", nargs="+", default=list(LAVAL_ACTION_IDS))
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda",
        help="Compute device for the pipeline, SuperPoint and TAPIR. CPU replay uses a "
             "CPU-mapped TAPIR checkpoint and the upstream CUDA-enabled environment.",
    )
    args = parser.parse_args()

    paths = default_paths()
    p2p_root = paths["point2pose_root"]
    head = subprocess.check_output(["git", "-C", str(p2p_root), "rev-parse", "HEAD"], text=True).strip()
    if head != EXPECTED_P2P_COMMIT:
        raise RuntimeError(f"Unexpected Point2Pose commit {head} != {EXPECTED_P2P_COMMIT}")

    paths["run_cache"].mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="schur-inputs-", dir=paths["run_cache"]) as directory:
        return _run_suite(args, paths, CapturedJacobians(Path(directory)))


def _run_suite(args, paths, captured_jacobians):
    raw_results: dict[str, dict[str, Any]] = {}

    receipt_dir = Path(mkdtemp(prefix="laval-gate-results-", dir=paths["run_cache"]))
    print(f"[Laval-2x2] Completed gate receipts: {receipt_dir}", flush=True)
    for action in args.actions:
        metrics = {}
        trajectories = {}
        for gate, enabled in (("gate_off", False), ("gate_on", True)):
            print(f"[Laval-2x2] Running {action} ({gate})...", flush=True)
            with TemporaryDirectory(prefix="laval-keyframes-", dir=paths["run_cache"]) as directory:
                result = _run_action_with_gate(action=action, device=args.device, enable_gate=enabled,
                                               paths=paths, captured_jacobians=captured_jacobians,
                                               keyframe_directory=Path(directory),
                                               pose_directory=receipt_dir / action / f"{gate}-frames")
            trajectory = [p.tolist() if p is not None else None for p in result["committed_poses"]]
            trajectories[gate] = trajectory
            gate_metrics = {}
            for surface in ("s_off", "s_on"):
                arm = {
                    "pose": result["pose"],
                    "terminal_surface": result[f"{surface}_terminal_surface"],
                    "cookiejar_f150_surface": result["cookiejar_f150_surface"][surface]
                    if result["cookiejar_f150_surface"] else None,
                    "gate_stats": result["gate_stats"],
                }
                if surface == "s_on":
                    arm["delta_revision_count"] = result["delta_revision_count"]
                    arm["delta_revision_median_ms"] = result["delta_revision_median_ms"]
                gate_metrics[f"{gate}_{surface}"] = arm
            metrics.update(gate_metrics)
            receipt = receipt_dir / action / f"{gate}.json"
            temporary = receipt.with_suffix(".tmp")
            write_json(temporary, {"action": action, "gate": gate, "tracker_device": args.device,
                                   "point2pose_commit": EXPECTED_P2P_COMMIT,
                                   "poses": trajectory, "metrics": gate_metrics})
            temporary.replace(receipt)

        raw_results[action] = metrics
        pose_cache = paths["run_cache"] / "laval-2x2-poses" / action
        write_json(pose_cache / "metrics.json", metrics)
        write_json(pose_cache / "poses.json", trajectories)

    schur_bench = _benchmark_captured_schur_updates(captured_jacobians)
    aggregates: dict[str, Any] = {}
    for arm in ("gate_off_s_off", "gate_off_s_on", "gate_on_s_off", "gate_on_s_on"):
        arms_list = [raw_results[a][arm] for a in args.actions]
        aggregates[arm] = {
            "total_post_init_frames": sum(x["pose"]["denominator"] for x in arms_list),
            "committed_avail": sum(x["pose"]["committed_avail"] for x in arms_list),
            "retained_avail": sum(x["pose"]["retained_avail"] for x in arms_list),
            "mean_committed_add_auc": round(float(np.mean([x["pose"]["committed_add_auc"] for x in arms_list])), 4),
            "mean_retained_add_auc": round(float(np.mean([x["pose"]["retained_add_auc"] for x in arms_list])), 4),
            "mean_P10_pct": round(float(np.mean([x["terminal_surface"]["P10_pct"] for x in arms_list])), 2),
            "mean_C10_pct": round(float(np.mean([x["terminal_surface"]["C10_pct"] for x in arms_list])), 2),
            "mean_F1_10_pct": round(float(np.mean([x["terminal_surface"]["F1_10_pct"] for x in arms_list])), 2),
            "mean_F95_mm": round(float(np.mean([x["terminal_surface"]["F95_mm"] for x in arms_list])), 2),
            "mean_R95_mm": round(float(np.mean([x["terminal_surface"]["R95_mm"] for x in arms_list])), 2),
        }

    payload = {
        "schema": "evidencescene.laval-real-unified-2x2.v1",
        "actions": list(args.actions),
        "tracker_device": args.device,
        "frozen_config": {
            "voxel_size_m": 0.004,
            "required_pose_rank": 6,
            "minimum_anchored_landmarks": 3,
            "tolerance_scales": [0.1, 1.0, 10.0],
            "minimum_translational_singular_value": 1e-4,
            "maximum_translational_condition_number": 1e6,
            "minimum_observation_support": 2,
            "selector_budget": 1500,
            "evaluates_measured_surfels_only_is_prior_false": True,
        },
        "schur_gate_benchmark": schur_bench,
        "arm_aggregates": aggregates,
        "per_action": raw_results,
    }
    write_json(paths["run_cache"] / "laval_unified_2x2_raw.json", payload)
    print(json.dumps({"aggregates": aggregates, "schur_bench": schur_bench}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
