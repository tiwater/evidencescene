"""Measure selective camera queries on an opened Laval stream in a fresh pinned CUDA process."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
from threading import Event
from time import perf_counter

import cv2
import numpy as np

REPO = Path.cwd()
BENCH = REPO / "benchmarks/replacements/dense-rgbd-odometry"
sys.path.insert(0, str(BENCH))
from qualify import default_paths
from replay_dex_observations import implementation, sample_worker_gpu
from suite_common import open_laval_observations
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend


def replay(scene, revision):
    resolved = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if resolved != revision:
        raise ValueError("checkout mismatch")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "evidencescene", "benchmarks"], check=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    rows = []
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        monitor = executor.submit(sample_worker_gpu, stop)
        try:
            start = perf_counter()
            frames, k = open_laval_observations(default_paths()["laval_root"] / scene)
            digest = hashlib.sha256(k.tobytes())
            backend = MultiviewRgbdBackend(edge_refinement=True, device="cuda")
            try:
                for i in range(len(frames)):
                    obs = frames[i]
                    for part in (obs["rgb"], obs["depth_mm"], obs["mask"]):
                        digest.update(part)
                    timestamp = (i + 1) * 33_333_333
                    frame = RegisteredBundleTrackInput(
                        ("laval", scene, "cam", "obj0", "v1", "rgbd", "object0"),
                        timestamp, timestamp, obs["rgb"], obs["depth_mm"], obs["mask"], k,
                        f"laval:{scene}:{i}", _take_ownership=True)
                    begin = perf_counter()
                    out = backend.track_registered(frame)
                    end = perf_counter()
                    rows.append(dict(pose=out["camera_from_object"], update_ms=1000*(end-begin),
                                     issued_s=end-start, check=(out.get("camera_motion_evidence") or {}).get("ordinary_pose_surface_check")))
                elapsed = end - start
                identity = implementation("sdk-cuda", backend)
            finally:
                backend.close()
        finally:
            stop.set()
        gpu, measured = monitor.result()
    first = next((r["issued_s"] for r in rows if r["pose"] is not None), None)
    return dict(scene=scene, revision=revision, implementation=identity, gpu=gpu, gpu_usage=measured,
                boot_sha256=hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
                decoded_inputs_sha256=digest.hexdigest(), stream_elapsed_s=elapsed, first_output_s=first,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("cookiejar", "clock-hard", "clock-full"))
    p.add_argument("revision")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = replay(args.scene, args.revision)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.out.with_suffix(".pending")
    tmp.write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    tmp.replace(args.out)
