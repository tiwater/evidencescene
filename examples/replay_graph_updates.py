"""Replay captured Laval optimizer updates and their reduced Jacobians into a scene."""
import argparse
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from evidencescene.observability import evaluate_schur_observability_gate
from evidencescene.spatial_state import SceneStore


def verified_bytes(path, expected):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Capture digest mismatch: {path}")
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observability", type=Path, help="Directory containing observability.json and reduced matrices")
    parser.add_argument("capture", type=Path, help="Action-specific graph-feedback.json")
    args = parser.parse_args()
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
                snapshot = store.publish_pose(
                    snapshot.cursor, entity, update["poses"][pose_slot], frame_id=snapshot.frame_id, gate=gate,
                    source_id="archived_point2pose_graph", observation_id=row["captured_input_sha256"],
                    sensor_clock_id=f"{action}/logical_frame_index", observation_ns=row["source_frame"],
                )
                pose = snapshot.entity_poses[entity]
                output.update(published=True, entity_id=entity, admission=asdict(pose.admission),
                              scene_from_entity=pose.scene_from_entity.tolist(), matrix_sha256=artifact["sha256"],
                              observation_id=pose.observation_id)
        output["cursor"] = asdict(snapshot.cursor)
        print(json.dumps(output))


if __name__ == "__main__":
    main()
