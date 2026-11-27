"""Collect process-isolated SDK timing and RSS on one private GPU host, YCB reference masks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
SUITE = ROOT / "benchmarks/competitors/2026-11-21-public-suite"
sys.path[:0] = [str(ROOT), str(SUITE)]


def run(arm, sequence, dest):
    import cv2
    import numpy as np
    from suite_common import default_paths, load_ycb_sequence_stems
    from evidencescene.primitives.bundletrack_live_input import (
        RegisteredBundleTrackInput,
    )

    paths = default_paths()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    if arm == "bundletrack":
        from run_bundletrack_suite import _run_worker

        result = (
            paths["run_cache"]
            / "composed-native/ycb-reference"
            / sequence
            / "results.json"
        )
        if result.exists():
            raise FileExistsError("use an empty run cache to collect native timings")
        _run_worker("ycb", sequence, "reference")
        rows = json.loads(result.read_text())
    else:
        from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend

        backend = MultiviewRgbdBackend(edge_refinement=arm == "edge")
        folder = paths["ycb_root"] / sequence
        k = np.loadtxt(folder / "cam_K.txt")
        rows = []
        for i, stem in enumerate(load_ycb_sequence_stems(folder)):
            rgb = cv2.cvtColor(
                cv2.imread(str(folder / "rgb" / f"{stem}.png")), cv2.COLOR_BGR2RGB
            )
            depth = cv2.imread(str(folder / "depth" / f"{stem}.png"), -1)
            mask = cv2.imread(str(folder / "gt_mask" / f"{stem}.png"), -1) > 0
            if mask.ndim == 3:
                mask = mask.any(axis=2)
            frame = RegisteredBundleTrackInput(
                ("ycb", sequence, "cam", "obj0", "v1", "rgbd", "object0"),
                int(stem),
                int(stem),
                rgb,
                depth,
                mask,
                k,
                f"ycb:{sequence}:reference:{i}",
                _take_ownership=True,
            )
            started = time.perf_counter()
            out = backend.track_registered(frame)
            elapsed = 1000 * (time.perf_counter() - started)
            rows.append(
                dict(
                    index=i,
                    timestamp_ns=int(stem),
                    status=out["status"],
                    pose=out["camera_from_object"],
                    latency_ms=elapsed,
                )
            )
        backend.close()
    (dest / f"{arm}-poses.json").write_text(json.dumps(rows, allow_nan=False))
    return dict(
        frames=len(rows),
        update_p50_ms=float(np.median([r["latency_ms"] for r in rows[1:]])),
        update_p95_ms=float(np.percentile([r["latency_ms"] for r in rows[1:]], 95)),
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("candidate", "edge", "bundletrack"))
    parser.add_argument("sequence")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    path = args.dest / f"{args.arm}-resource.json"
    if args.worker:
        path.write_text(json.dumps(run(args.arm, args.sequence, args.dest), indent=2))
        return
    if path.exists():
        raise FileExistsError(path)
    # Per-PID GPU allocation, with a synchronized process high-water mark from Linux.
    child = subprocess.Popen(
        [sys.executable, __file__, args.arm, args.sequence, str(args.dest), "--worker"]
    )
    peak, samples = 0, 0
    while child.poll() is None:
        report = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        for line in report.splitlines():
            pid, memory = line.split(",")
            if int(pid) == child.pid:
                peak = max(peak, int(memory.strip()))
        samples += 1
        time.sleep(0.25)
    if child.returncode:
        raise SystemExit(child.returncode)
    out = json.loads(path.read_text())
    out.update(
        sampled_gpu_peak_mib=peak,
        gpu_samples=samples,
        gpu=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        input_sequence=args.sequence,
        host_cpu=next(
            (
                l.split(":", 1)[-1].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")
            ),
            None,
        ),
    )
    out["poses_sha256"] = hashlib.sha256(
        (args.dest / f"{args.arm}-poses.json").read_bytes()
    ).hexdigest()
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
