"""Fuse retained sparse poses and a matched Vicon control on the same visible RGB-D samples."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from run_laval_unified_2x2 import _invert_se3, _snapshot_surface_metrics
from evidencescene.metrics import evaluate_surface_reconstruction
from evidencescene.primitives import backproject_masked_depth_points
from evidencescene.surface import RevisableSurfelMap, select_existing_points_shadow
from suite_common import erode_mask_3x3, open_laval_frames_and_gt, sample_mesh_surface_points, write_json


def run(action, trajectory, mode, output):
    frames, intrinsics, truth, mesh = open_laval_frames_and_gt(action)
    model = sample_mesh_surface_points(mesh, num_samples=100_000, seed=17)
    model = model @ truth[0][:3, :3].T + truth[0][:3, 3]
    owner = RevisableSurfelMap(voxel_size_m=.004, maximum_voxels=250_000, maximum_live_bytes=128 << 20)
    observations = []
    depth_points = 0
    started = perf_counter()
    with trajectory.open() as stream:
        for frame, line in zip(frames, stream, strict=True):
            i = frame["index"]
            row = json.loads(line)
            if row["frame"] != i:
                raise ValueError("Frame association mismatch")
            if row["current_from_initial"] is None:
                continue
            # Both arms see the identical set of measured pixels and available-pose frames.
            pose = (np.asarray(row["current_from_initial"]) if mode == "sparse"
                    else truth[i] @ _invert_se3(truth[0]))
            points = backproject_masked_depth_points(frame["depth_m"], erode_mask_3x3(frame["mask"]), intrinsics,
                                                     minimum_depth_m=.1, maximum_depth_m=2., pixel_stride=1)
            if not len(points):
                continue
            inverse = _invert_se3(pose)
            initial = points @ inverse[:3, :3].T + inverse[:3, 3]
            key = f"frame-{i}"
            owner.update({key: ("laval", initial)}, retire=(key,))
            observations.append(i)
            depth_points += len(points)
    elapsed = perf_counter()-started
    metrics = _snapshot_surface_metrics(owner, model)
    xyz, support, cameras, keys = owner.snapshot(minimum_observation_support=2,
                                                maximum_point_count=owner.maximum_voxels, include_voxel_keys=True)
    selection = select_existing_points_shadow(xyz, support, cameras, keys, budget=1500)["indices"]
    output.mkdir(parents=True, exist_ok=False)
    cloud = output / "selected.npz"
    np.savez_compressed(cloud, initial_camera_xyz_m=xyz[selection], observation_support=support[selection])
    report = dict(action=action.name, mode=mode, available_input_frames=len(frames),
                  integrated_frames=observations, input_depth_samples=depth_points, metrics=metrics,
                  decode_and_fuse_seconds=elapsed, process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (trajectory, cloud, mesh, action/"sample/poses.npy", action/"sam-owner/results.json")})
    write_json(output/"summary.json", report)


def verify_selected(action, trajectory, mode, output):
    report = json.loads((output / "summary.json").read_bytes())
    cloud = output / "selected.npz"
    frames, _, truth, mesh = open_laval_frames_and_gt(action)
    if (action.name, mode, len(frames)) != (report["action"], report["mode"], report["available_input_frames"]):
        raise ValueError("Action, policy or frame-count mismatch")
    for path in (trajectory, cloud, mesh, action/"sample/poses.npy", action/"sam-owner/results.json"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["hashes"][path.name]:
            raise ValueError(f"Artifact hash mismatch: {path.name}")
    with np.load(cloud) as data:
        xyz = data["initial_camera_xyz_m"]
        if len(xyz) != report["metrics"]["selected_points"] or not np.all(data["observation_support"] >= 2):
            raise ValueError("Invalid selected geometry or support")
    model = sample_mesh_surface_points(mesh, num_samples=100_000, seed=17)
    model = model @ truth[0][:3, :3].T + truth[0][:3, 3]
    score = evaluate_surface_reconstruction(xyz, model, threshold_m=.010, grid_voxel_size_m=.004)
    for key, value in (("P10_pct", score.precision_pct), ("C10_pct", score.coverage_pct),
                       ("F1_10_pct", score.f1_pct), ("F95_mm", score.forward_p95_mm),
                       ("R95_mm", score.reverse_p95_mm)):
        if round(value, 2) != report["metrics"][key]:
            raise ValueError(f"Selected-cloud metric mismatch for {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", type=Path)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("mode", choices=("sparse", "vicon"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-selected", action="store_true", help="Rescore a saved point cloud and check hashes")
    args = parser.parse_args()
    operation = verify_selected if args.verify_selected else run
    operation(args.action, args.trajectory, args.mode, args.output)
