"""Replay the same reduced Laval graphs against a checkout's full-pose admission gate."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def verified(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Source digest mismatch at {path}")
    return content


def run(checkout, observability, captures):
    sys.path.insert(0, str(checkout.resolve()))
    import evidencescene
    from evidencescene.observability import evaluate_schur_observability_gate
    if Path(evidencescene.__file__).resolve().parents[1] != checkout.resolve():
        raise ValueError("Imported a different package than the checkout under test")
    summary = json.loads((observability/"observability.json").read_bytes())
    actions = {}
    for action, ref in sorted(summary["actions"].items()):
        capture = json.loads(verified(captures/action/"graph-feedback.json", ref["capture_sha256"]))
        rows = []
        for row, update in zip(ref["rows"], capture["optimizations"], strict=True):
            if not row["native_reproduction_exact"] or not update["success"] or any(
                row[k] != update[k] for k in ("sequence_index", "source_frame", "current_frame")
            ):
                raise ValueError("Unverified graph update")
            out = {"source_frame": row["source_frame"], "current_frame": row["current_frame"],
                   "graph_status": row["status"], "published": False}
            if row["status"] == "connected_to_prior":
                artifact = row["matrix_artifact"]
                with np.load(io.BytesIO(verified(observability/action/Path(artifact["path"]).name,
                                                 artifact["sha256"]))) as data:
                    slot = data["pose_frames"].tolist().index(row["source_frame"])
                    gate = evaluate_schur_observability_gate(pose_jacobian_ax=data["a"], candidate_pose_index=slot)
                out.update(matrix_sha256=artifact["sha256"], published=gate.admitted, reason=gate.reason,
                           pose_rank=gate.marginal_pose_rank, information_sha256=hashlib.sha256(
                               np.asarray(gate.pose_marginal_information_6x6, dtype="<f8").tobytes()).hexdigest())
                if gate.admitted:
                    out["scene_from_entity"] = update["poses"][update["pose_frame_ids"].index(row["source_frame"])]
            rows.append(out)
        actions[action] = {"capture_sha256": ref["capture_sha256"], "rows": rows}
    revision = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    return {"revision": revision, "numpy": np.__version__, "actions": actions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "observability", "captures", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = run(args.checkout, args.observability, args.captures)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
