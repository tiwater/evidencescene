"""Compare published Laval task uncertainties to Vicon in the optimizer tangent frame."""
import argparse
import hashlib
import json
from pathlib import Path

import gtsam
import numpy as np

from suite_common import laval_vicon_to_opencv, polar_so3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="JSONL from replay_graph_updates.py with task requirements")
    parser.add_argument("capture", type=Path, help="Original action-specific graph-feedback.json")
    parser.add_argument("action_dir", type=Path, help="Laval action directory containing sample/poses.npy")
    args = parser.parse_args()
    capture = json.loads(args.capture.read_bytes())
    action = args.action_dir.name
    if capture["sequence"] != action or not capture["completed"]:
        raise ValueError("Expected a completed optimizer capture of the requested action")
    updates = capture["optimizations"]
    root = updates[0]
    if root["pose_frame_ids"] != [0] or not np.array_equal(root["poses"][0], np.eye(4)):
        raise ValueError("Expected identity tracker root at frame zero")
    reference_path = args.action_dir / "sample/poses.npy"
    raw = np.load(reference_path, allow_pickle=False).reshape(-1, 4, 4)
    gt0 = gtsam.Pose3(laval_vicon_to_opencv(raw[0]))
    samples = []
    lines = args.replay.read_text().splitlines()
    for line, update in zip(lines, updates, strict=True):
        row = json.loads(line)
        frame = row["source_frame"]
        if (frame, row["current_frame"]) != (update["source_frame"], update["current_frame"]):
            raise ValueError("Replay and optimizer capture frame indices differ")
        if not row["published"]:
            continue
        if not 0 < frame < len(raw):
            raise ValueError("Published source frame outside the Vicon trajectory")
        evidence = row["requirements"]["evidence"]
        expected_basis = dict(transform="entity_from_scene", perturbation_side="right", order="rx_ry_rz_tx_ty_tz")
        if evidence.get("tangent") != expected_basis:
            raise ValueError("Laval Vicon comparison requires the right tangent of entity_from_scene")
        pose = np.array(update["poses"][update["pose_frame_ids"].index(frame)])
        if (evidence["observation_id"] != update["input_artifact"]["sha256"]
                or evidence["cursor"] != row["cursor"] or evidence["observation_ns"] != frame
                or evidence["sensor_clock_id"] != f"{action}/logical_frame_index"
                or not np.array_equal(pose, row["scene_from_entity"])):
            raise ValueError("Published task evidence differs from its source keyframe")
        gt = gtsam.Pose3(laval_vicon_to_opencv(raw[frame]))
        # X is optimizer object_from_camera; the public tracker pose is its inverse.
        # The frame-zero gauge gives X_gt = GT_0 * inv(GT_i).
        estimate = gtsam.Pose3(polar_so3(pose))
        x_est = estimate.inverse()
        x_gt = gt0.compose(gt.inverse())
        delta = gtsam.Pose3.Logmap(x_est.between(x_gt))
        gradients = np.asarray(row["requirements"]["task_jacobian"])
        predicted = evidence["assessment"]["model_stddev_by_row"]
        error = gradients @ delta
        aligned = estimate.compose(gt0)
        samples.append(dict(source_frame=frame, matrix_sha256=row["matrix_sha256"],
                            translation_error_m=float(np.linalg.norm(aligned.translation() - gt.translation())),
                            rotation_error_rad=float(np.linalg.norm(delta[:3])), task_jacobian=gradients.tolist(),
                            local_task_error=error.tolist(), model_stddev=predicted,
                            within_one_model_stddev=[None if s is None else abs(e) <= s
                                                     for e, s in zip(error.tolist(), predicted, strict=True)]))
    inputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.replay, args.capture, reference_path)}
    print(json.dumps(dict(action=action, optimizer_updates=len(lines), published_samples=samples,
                          input_sha256=inputs), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
