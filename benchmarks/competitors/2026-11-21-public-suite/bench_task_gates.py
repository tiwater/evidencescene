"""Compare task-axis and full-pose gates against Vicon at captured optimizer updates."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evidencescene.observability import evaluate_schur_observability_gate
from evidencescene.observability.task_observability import evaluate_task_observability, inspection_point_jacobian
from suite_common import LAVAL_ACTION_IDS, laval_vicon_to_opencv, write_json


def evaluate(action, root, captures, laval, reference):
    record = reference["actions"][action]
    raw = (captures / action / "graph-feedback.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["capture_sha256"]:
        raise ValueError("Capture digest mismatch")
    capture = json.loads(raw)
    if not capture["completed"] or capture["sequence"] != action:
        raise ValueError("Expected a complete capture for this action")
    vicon = (laval / action / "sample/poses.npy").read_bytes()
    truth = [laval_vicon_to_opencv(x) for x in np.load(io.BytesIO(vicon)).reshape(-1, 4, 4)]
    origin = truth[0][:3, 3]
    updates = capture["optimizations"]
    if updates[0]["pose_frame_ids"] != [0] or not np.array_equal(updates[0]["poses"][0], np.eye(4)):
        raise ValueError("Unexpected initialization gauge")
    rows = []
    totals = {}
    for ref, update in zip(record["rows"], updates, strict=True):
        frame = ref["source_frame"]
        if any(ref[k] != update[k] for k in ("sequence_index", "current_frame", "source_frame")):
            raise ValueError("Capture/update association mismatch")
        if not update["success"] or not ref["native_reproduction_exact"]:
            raise ValueError("Unverified optimizer output")
        if ref["status"] == "fixed_by_existing_prior":
            continue
        pose = np.array(update["poses"][update["pose_frame_ids"].index(frame)])
        estimated = pose[:3, :3] @ origin + pose[:3, 3]
        gradient = inspection_point_jacobian(pose, origin)
        gate = None
        digest = None
        if ref["status"] == "connected_to_prior":
            artifact = ref["matrix_artifact"]
            matrix = (root / action / Path(artifact["path"]).name).read_bytes()
            digest = hashlib.sha256(matrix).hexdigest()
            if digest != artifact["sha256"]:
                raise ValueError("Reduced-matrix digest mismatch")
            with np.load(io.BytesIO(matrix)) as data:
                slot = data["pose_frames"].tolist().index(frame)
                gate = evaluate_schur_observability_gate(pose_jacobian_ax=data["a"], candidate_pose_index=slot)
        assessment = evaluate_task_observability(gate, gradient) if gate is not None else None
        row = {"source_frame": frame, "current_frame": ref["current_frame"], "graph_status": ref["status"],
               "pose_rank": gate.marginal_pose_rank if gate else None, "matrix_sha256": digest,
               "error_xyz_m": (estimated - truth[frame][:3, 3]).tolist(), "tasks": {}}
        for task, indices in (("depth", [2]), ("position", [0, 1, 2])):
            accurate = np.linalg.norm(np.array(row["error_xyz_m"])[indices]) <= .01
            decisions = {"unconditional": True, "full_pose": bool(gate and gate.admitted),
                         "task_rows": bool(assessment and all(assessment.status_by_row[j] == "observable"
                                                             for j in indices))}
            row["tasks"][task] = {"within_10mm": bool(accurate), "accepted": decisions}
            for name, accepted in decisions.items():
                counts = totals.setdefault(task, {}).setdefault(name, Counter())
                counts[("true_" if accepted == accurate else "false_") +
                       ("accept" if accepted else "reject")] += 1
        rows.append(row)
    return {"capture_sha256": record["capture_sha256"], "vicon_sha256": hashlib.sha256(vicon).hexdigest(),
            "updates_excluding_fixed_priors": len(rows), "tasks": totals, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observability", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("laval", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ref = json.loads((args.observability / "observability.json").read_bytes())
    write_json(args.output, {a: evaluate(a, args.observability, args.captures, args.laval, ref)
                             for a in LAVAL_ACTION_IDS})
