"""Collect process-isolated SDK timing and RSS on one private GPU host with shared observation masks."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
SUITE = ROOT / "benchmarks/competitors/2026-11-21-public-suite"
sys.path[:0] = [str(ROOT), str(SUITE)]


def observation_stream(paths, sequence, mode, digest):
    import cv2
    import numpy as np
    from suite_common import (
        load_ycb_sequence_stems,
        hash_ycb_observation,
        ycb_mask_folder,
        read_ycb_mask,
        open_laval_observations,
    )

    if mode == "sam2":
        frames, k = open_laval_observations(paths["laval_root"] / sequence)
        digest.update(k.tobytes())
        for i, frame in enumerate(frames):
            rgb, depth, mask = (frame[key] for key in ("rgb", "depth_mm", "mask"))
            for part in (rgb, depth, mask):
                digest.update(part)
            yield (i + 1) * 33_333_333, k, rgb, depth, mask
    else:
        folder = paths["ycb_root"] / sequence
        masks = ycb_mask_folder(paths, sequence, mode)
        k = np.loadtxt(folder / "cam_K.txt")
        digest.update(k.tobytes())
        for i, stem in enumerate(load_ycb_sequence_stems(folder)):
            rgb = cv2.cvtColor(
                cv2.imread(str(folder / "rgb" / f"{stem}.png")), cv2.COLOR_BGR2RGB
            )
            depth = cv2.imread(str(folder / "depth" / f"{stem}.png"), -1)
            mask = read_ycb_mask(masks, mode, i, stem, depth.shape)
            hash_ycb_observation(digest, stem, rgb, depth, mask)
            yield int(stem), k, rgb, depth, mask


def run(arm, sequence, dest, mask_mode, oriented_texture=False):
    import cv2
    import numpy as np
    from suite_common import default_paths
    from evidencescene.primitives.bundletrack_live_input import (
        RegisteredBundleTrackInput,
    )

    paths = default_paths()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    dataset = "laval" if mask_mode == "sam2" else "ycb"
    kernel_counts = {}
    digest = hashlib.sha256()
    if arm == "bundletrack":
        from run_bundletrack_suite import _run_worker

        result = (
            paths["run_cache"]
            / f"composed-native/{dataset}-{mask_mode}"
            / sequence
            / "results.json"
        )
        if result.exists():
            raise FileExistsError("use an empty run cache to collect native timings")
        _run_worker(dataset, sequence, mask_mode, input_digest=digest)
        rows = json.loads(result.read_text())
    else:
        from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend

        backend = MultiviewRgbdBackend(
            edge_refinement="oriented_texture" if oriented_texture else arm in ("edge", "edge-cuda"),
            volumetric_anchor=not oriented_texture,
            device="cuda" if arm == "edge-cuda" else "cpu",
        )
        rows = []
        observations = observation_stream(paths, sequence, mask_mode, digest)
        for i, (timestamp, k, rgb, depth, mask) in enumerate(observations):
            frame = RegisteredBundleTrackInput(
                (dataset, sequence, "cam", "obj0", "v1", "rgbd", "object0"),
                timestamp,
                timestamp,
                rgb,
                depth,
                mask,
                k,
                f"{dataset}:{sequence}:{mask_mode}:{i}",
                _take_ownership=True,
            )
            started = time.perf_counter()
            out = backend.track_registered(frame)
            elapsed = 1000 * (time.perf_counter() - started)
            rows.append(
                dict(
                    index=i,
                    timestamp_ns=timestamp,
                    status=out["status"],
                    pose=out["camera_from_object"],
                    latency_ms=elapsed,
                )
            )
        kernel_counts = backend.cuda_kernel_counts
        if arm == "edge-cuda" and not all(
            kernel_counts.get(k, 0)
            for k in (
                "depth_conditioning",
                "descriptor_pairs",
                "photometric",
                "edge_alignment",
            )
        ):
            raise RuntimeError("incomplete CUDA kernel coverage")
        backend.close()
    (dest / f"{arm}-poses.json").write_text(json.dumps(rows, allow_nan=False))
    return dict(
        decoded_inputs_sha256=digest.hexdigest(),
        host_boot_sha256=hashlib.sha256(
            Path("/proc/sys/kernel/random/boot_id").read_bytes()
        ).hexdigest(),
        arm=arm,
        mask_mode=mask_mode,
        cuda_kernel_counts=kernel_counts,
        frames=len(rows),
        update_p50_ms=float(np.median([r["latency_ms"] for r in rows[1:]])),
        update_p95_ms=float(np.percentile([r["latency_ms"] for r in rows[1:]], 95)),
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def device_used_mib():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(output.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm", choices=("candidate", "edge", "edge-cuda", "bundletrack")
    )
    parser.add_argument("sequence")
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--masks",
        choices=("reference", "generated", "sam2"),
        default="reference",
        help="reference/generated select YCB masks; sam2 selects the Laval observation stream",
    )
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--oriented-texture", action="store_true",
                        help="use the rc3 SDK oriented texture configuration on CUDA")
    args = parser.parse_args()
    if args.oriented_texture and args.arm != "edge-cuda":
        parser.error("--oriented-texture requires the edge-cuda arm")
    args.dest.mkdir(exist_ok=True, parents=True)
    path = args.dest / f"{args.arm}-resource.json"
    partial = path.with_suffix(".partial")
    if args.worker:
        receipt = run(args.arm, args.sequence, args.dest, args.masks, args.oriented_texture)
        if args.arm == "edge-cuda":
            receipt["edge_refinement"] = "oriented_texture" if args.oriented_texture else "mixed"
            receipt["volumetric_anchor"] = not args.oriented_texture
        partial.write_text(json.dumps(receipt, indent=2))
        return
    if path.exists():
        raise FileExistsError(path)
    # Per-PID GPU allocation, with a synchronized process high-water mark from Linux.
    initial_device = device_used_mib()
    device_peak = initial_device
    child = subprocess.Popen(
        [
            sys.executable,
            __file__,
            args.arm,
            args.sequence,
            str(args.dest),
            "--masks",
            args.masks,
            "--worker",
            *(["--oriented-texture"] if args.oriented_texture else []),
        ]
    )
    peak, samples = 0, 0
    while child.poll() is None:
        device_peak = max(device_peak, device_used_mib())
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
            if pid.strip() == str(child.pid) and memory.strip().isdigit():
                peak = max(peak, int(memory.strip()))
        samples += 1
        time.sleep(0.25)
    if child.returncode:
        raise SystemExit(child.returncode)
    out = json.loads(partial.read_text())
    out.update(
        sampled_gpu_peak_mib=peak,
        gpu_samples=samples,
        device_before_mib=initial_device,
        sampled_device_peak_mib=device_peak,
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
    partial.write_text(json.dumps(out, indent=2) + "\n")
    partial.replace(path)
    print(out, flush=True)


if __name__ == "__main__":
    main()
