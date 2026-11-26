"""Replay a single additional camera observation for tabletop inspection targets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from evidencescene.primitives.geometry import _backproject_masked_depth


def targets_from_reference(points, count):
    # Spread inspection targets across the reference footprint without using any policy result.
    distance = np.linalg.norm(points - points.mean(axis=0), axis=1)
    index = int(distance.argmin())
    minimum = np.full(len(points), np.inf)
    chosen = []
    for _ in range(count):
        chosen.append(index)
        minimum = np.minimum(minimum, np.linalg.norm(points - points[index], axis=1))
        index = int(minimum.argmax())
        if minimum[index] == 0:
            break
    return points[chosen]


def measure(directory):
    receipt = json.loads(Path(__file__).with_name("recorded-persistent-planar-v3-phase0.json").read_bytes())
    reference = directory / "reference_table_points.npz"
    sha = hashlib.sha256(reference.read_bytes()).hexdigest()
    if sha != receipt["geometric_error"]["reference_cloud_sha256"]:
        raise ValueError("Unexpected reference cloud")
    with np.load(reference, allow_pickle=False) as z:
        targets = targets_from_reference(z["points_m"], 25)
    views = []
    for row in sorted(receipt["rows"], key=lambda r: int(r["timestamp_ns"])):
        path = directory / row["sample"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["input_sha256"]:
            raise ValueError(f"Unexpected input: {path}")
        with np.load(path, allow_pickle=False) as z:
            if str(z["coordinate_frame"]) != "table" or int(z["timestamp_ns"]) != int(row["timestamp_ns"]):
                raise ValueError("Expected timestamped table-frame data")
            depth = z["depth_m"]
            eligible = ~z["exclude_mask"].astype(bool) if "exclude_mask" in z else np.ones(depth.shape, bool)
            points = _backproject_masked_depth(depth, eligible, z["K"], pixel_stride=2)
            transform = z["frame_from_camera"]
            points = points @ transform[:3, :3].T + transform[:3, 3]
            distances = cKDTree(points).query(targets)[0] if len(points) else np.full(len(targets), np.inf)
            views.append(dict(sample=path.name, sha256=row["input_sha256"], camera=str(z["camera_id"]),
                              timestamp_ns=int(z["timestamp_ns"]),
                              distances_m=[float(d) if np.isfinite(d) else None for d in distances]))

    radius = .01
    horizon_ns = 2_000_000_000
    totals = {mode: dict(tasks=0, successes=0, requests=0, acquired=0, wait_ns=0)
              for mode in ("current_only", "always_request", "request_if_missing")}
    for i, view in enumerate(views):
        start = view["timestamp_ns"]
        deadline = min(start + horizon_ns, views[-1]["timestamp_ns"])
        other = next((v for v in views[i+1:] if v["camera"] != view["camera"] and start < v["timestamp_ns"] <= deadline), None)
        view["next_camera_sample"] = other["sample"] if other else None
        wait = (other["timestamp_ns"] if other else deadline) - start
        for j, current in enumerate(view["distances_m"]):
            supported = current is not None and current <= radius
            for mode, summary in totals.items():
                request = mode == "always_request" or (mode == "request_if_missing" and not supported)
                acquired = request and other is not None
                extra = other["distances_m"][j] if acquired else None
                summary["tasks"] += 1
                summary["requests"] += int(request)
                summary["acquired"] += int(acquired)
                summary["wait_ns"] += wait if request else 0
                summary["successes"] += int(supported or (extra is not None and extra <= radius))
    return dict(reference_sha256=sha, targets_m=targets.tolist(), pixel_stride=2, radius_m=radius,
                horizon_ns=horizon_ns, views=views, policies=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.samples), indent=2, allow_nan=False) + "\n")
