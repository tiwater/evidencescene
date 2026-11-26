"""Replay captured Laval optimizer updates and their reduced Jacobians into a scene."""
import argparse
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from evidencescene.observability import evaluate_schur_observability_gate
from evidencescene.spatial_state import GeometryRef, ObjectSurface, SceneStore
from shared_surface import export_entity


def verified_bytes(path, expected):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Capture digest mismatch: {path}")
    return content


def measured_geometry(directory, row, update, camera_from_entity):
    artifact = update["input_artifact"]
    digest = artifact["sha256"]
    if digest != row["captured_input_sha256"]:
        raise ValueError("Pose and geometry originate from different optimizer inputs")
    with np.load(BytesIO(verified_bytes(directory / artifact["path"], digest)), allow_pickle=False) as data:
        camera_points = data["camera_points"]
        inliers = data["inliers"]
        if (camera_points.ndim != 2 or camera_points.shape[1] != 3
                or inliers.dtype != np.bool_ or inliers.shape != (len(camera_points),)):
            raise ValueError("Expected an inlier flag for each camera-space measurement")
        points = camera_points[inliers & np.isfinite(camera_points).all(axis=1) & (camera_points[:, 2] > 0)]
    if not len(points):
        return None
    # Invert the stored rotation numerically to preserve measurements even when
    # the archived matrix is only orthonormal within the admission tolerance.
    local = np.linalg.solve(camera_from_entity[:3, :3], (points - camera_from_entity[:3, 3]).T).T
    ref = GeometryRef("optimizer-input-inliers", 0, row["sequence_index"])
    return ObjectSurface.from_points(str(update["object"]), ref, (digest,), local, np.ones(len(local), dtype=int))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observability", type=Path, help="Directory containing observability.json and reduced matrices")
    parser.add_argument("capture", type=Path, help="Action-specific graph-feedback.json")
    parser.add_argument("--geometry-dir", type=Path, help="Publish and export each admitted update's measured inliers")
    args = parser.parse_args()
    if args.geometry_dir:
        args.geometry_dir.mkdir(parents=True, exist_ok=True)
    action = args.capture.parent.name
    report = json.loads((args.observability / "observability.json").read_bytes())["actions"][action]
    capture = json.loads(verified_bytes(args.capture, report["capture_sha256"]))
    if capture["sequence"] != action or not capture["completed"]:
        raise ValueError("Expected a completed capture of the same action")
    store = SceneStore(f"{action}/tracker_camera")
    for row, update in zip(report["rows"], capture["optimizations"], strict=True):
        if any(row[k] != update[k] for k in ("sequence_index", "current_frame", "source_frame")):
            raise ValueError("Reduced matrix and optimizer update identify different frames")
        if not row["native_reproduction_exact"] or not update["success"]:
            raise ValueError("Unverified optimizer update")
        snapshot = store.snapshot()
        output = {"source_frame": row["source_frame"], "current_frame": row["current_frame"],
                  "graph_status": row["status"], "published": False}
        if row["status"] == "connected_to_prior":
            artifact = row["matrix_artifact"]
            matrix = args.observability / action / Path(artifact["path"]).name
            with np.load(BytesIO(verified_bytes(matrix, artifact["sha256"])), allow_pickle=False) as data:
                slot = data["pose_frames"].tolist().index(row["source_frame"])
                gate = evaluate_schur_observability_gate(pose_jacobian_ax=data["a"], candidate_pose_index=slot)
            output["gate_reason"] = gate.reason
            if gate.admitted:
                entity = str(update["object"])
                pose_slot = update["pose_frame_ids"].index(row["source_frame"])
                transform = np.asarray(update["poses"][pose_slot])
                geometry = measured_geometry(args.capture.parent, row, update, transform) if args.geometry_dir else None
                snapshot = store.publish_pose(
                    snapshot.cursor, entity, transform, frame_id=snapshot.frame_id, gate=gate, geometry=geometry,
                    source_id="archived_point2pose_graph", observation_id=row["captured_input_sha256"],
                    sensor_clock_id=f"{action}/logical_frame_index", observation_ns=row["source_frame"],
                )
                if geometry is not None:
                    path = args.geometry_dir / f"{action}-update-{row['sequence_index']:04d}.ply"
                    output["surface_query"] = export_entity(snapshot, entity, path)
                    output["ply"] = str(path)
                pose = snapshot.entity_poses[entity]
                output.update(published=True, entity_id=entity, admission=asdict(pose.admission),
                              scene_from_entity=pose.scene_from_entity.tolist(), matrix_sha256=artifact["sha256"],
                              observation_id=pose.observation_id)
        output["cursor"] = asdict(snapshot.cursor)
        print(json.dumps(output))


if __name__ == "__main__":
    main()
