"""Cross-check exported human geometry, machine state and captured optimizer measurements."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def verify(action, export, capture_dir):
    capture_path = capture_dir / action / "graph-feedback.json"
    capture = json.loads(capture_path.read_bytes())
    if not capture["completed"] or capture["sequence"] != action:
        raise ValueError("Incomplete capture or wrong action")
    records = (export / action / "machine.jsonl").read_text().splitlines()
    checks = []
    previous = None
    lagged_mismatches = 0
    for line, update in zip(records, capture["optimizations"], strict=True):
        row = json.loads(line)
        if any(row[k] != update[k] for k in ("source_frame", "current_frame")):
            raise ValueError("Update does not match capture")
        if not row["published"]:
            continue
        query = row["surface_query"]
        ply = export / action / Path(row["ply"]).name
        header, body = ply.read_bytes().split(b"end_header\n", 1)
        comment, = [line[8:] for line in header.splitlines() if line.startswith(b"comment ")]
        human = json.loads(comment)
        points = np.loadtxt(io.BytesIO(body), ndmin=2)
        source = update["input_artifact"]
        raw = (capture_path.parent / source["path"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != source["sha256"]:
            raise ValueError("Source point digest mismatch")
        with np.load(io.BytesIO(raw)) as data:
            camera = data["camera_points"]
            expected = camera[data["inliers"] & np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)]
        transform = update["poses"][update["pose_frame_ids"].index(update["source_frame"])]
        if (human != query or human["cursor"] != row["cursor"] or human["entity_id"] != str(update["object"])
                or human["frame_id"] != f"{action}/tracker_camera" or human["pose_observation"] != digest
                or human["surface_observations"] != [digest] or human["observation_ns"] != row["source_frame"]
                or human["geometry_ref"]["owner_version"] != update["sequence_index"]
                or human["vertex_count"] != len(expected) or human["scene_from_entity"] != transform
                or row["scene_from_entity"] != transform):
            raise ValueError(f"Inconsistent pose, revision or provenance at {action} frame {row['source_frame']}")
        np.testing.assert_allclose(points, expected, rtol=0, atol=1e-10)
        if previous is not None:
            lagged_mismatches += previous["cursor"] != query["cursor"]
        previous = human
        checks.append({"source_frame": row["source_frame"], "revision": query["cursor"]["revision"],
                       "ply_sha256": hashlib.sha256(ply.read_bytes()).hexdigest(),
                       "input_sha256": digest, "vertices": len(points),
                       "max_abs_coordinate_error_m": float(np.abs(points - expected).max())})
    return {"capture_sha256": hashlib.sha256(capture_path.read_bytes()).hexdigest(),
            "optimizer_updates": len(records), "checked_publications": checks,
            "one_publication_lag_comparisons": max(len(checks)-1, 0),
            "one_publication_lag_cursor_mismatches": lagged_mismatches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = {a: verify(a, args.exports, args.captures) for a in ("clock-hard", "clock-full", "cookiejar")}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
