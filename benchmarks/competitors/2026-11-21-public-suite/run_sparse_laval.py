"""Estimate one Laval trajectory from RGB-D and owner masks in a single CPU process."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evidencescene.tracking.sparse_rgbd import SparseRgbdTracker
from suite_common import LavalFrames, erode_mask_3x3, write_json


def run(action, output, maximum_points, reference_interval=1):
    camera_data = (action / "sample/camera.json").read_bytes()
    records_data = (action / "sam-owner/results.json").read_bytes()
    camera = json.loads(camera_data)
    records = json.loads(records_data)["records"]
    if not records:
        raise ValueError("Empty frame manifest")
    frames = LavalFrames(action, records)
    tracker = SparseRgbdTracker([[camera["focalX"], 0, camera["centerX"]],
                                 [0, camera["focalY"], camera["centerY"]], [0, 0, 1]],
                                maximum_points=maximum_points, reference_interval=reference_interval)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(7)
    output.mkdir(parents=True, exist_ok=False)
    available = 0
    started = perf_counter()
    with (output / "frames.jsonl").open("x", buffering=1) as stream:
        for frame in frames:
            i = frame["index"]
            start = perf_counter()
            estimate = tracker.step(i, frame["rgb"], frame["depth_m"], erode_mask_3x3(frame["mask"]))
            row = asdict(estimate)
            pose = row["current_from_initial"]
            row.update(frame=i, current_from_initial=None if pose is None else pose.tolist(),
                       tracking_ms=1000 * (perf_counter() - start))
            print(json.dumps(row, allow_nan=False), file=stream)
            if i == 0 and pose is None:
                raise ValueError("Frame zero has no usable reference for a frame-zero-relative trajectory")
            available += int(i > 0 and pose is not None)
    write_json(output / "summary.json", dict(action=action.name, frames=len(frames), valid_post_init=available,
               maximum_points=maximum_points, reference_interval=reference_interval, seconds=perf_counter()-started,
               peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, opencv=cv2.__version__,
               numpy=np.__version__, camera_sha256=hashlib.sha256(camera_data).hexdigest(),
               owner_manifest_sha256=hashlib.sha256(records_data).hexdigest()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", type=Path)
    parser.add_argument("output", type=Path, help="New directory for frame receipts and final summary")
    parser.add_argument("--maximum-points", type=int, default=128)
    parser.add_argument("--reference-interval", type=int, default=1, help="Retain a reference for this many frames, with latest-frame fallback")
    args = parser.parse_args()
    run(args.action, args.output, args.maximum_points, args.reference_interval)
