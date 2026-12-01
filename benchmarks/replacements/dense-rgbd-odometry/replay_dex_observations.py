"""Replay one DexYCB object from frame zero in a fresh process with no scoring data."""

import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
import os
import subprocess
import resource
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from cache_dex_s0 import digest
from registered_replay_backend import open_tracker


def decode(zipfile, name, flags):
    data = np.frombuffer(zipfile.read(name), np.uint8)
    image = cv2.imdecode(data, flags)
    if image is None:
        raise ValueError(f"could not decode {name}")
    return image


def implementation(backend, tracker):
    # Hash the shipped tracking modules even when a particular recording does
    # not call every solver. Identical archives keep the same identity per arm.
    import evidencescene.tracking
    import evidencescene.primitives.bundletrack_live_input as registered
    import registered_replay_backend

    folder = Path(evidencescene.tracking.__file__).parent
    files = {p.name: digest(p) for p in sorted(folder.glob("*.py"))}
    files["bundletrack_live_input.py"] = digest(Path(registered.__file__))
    files["registered_replay_backend.py"] = digest(
        Path(registered_replay_backend.__file__)
    )
    files["replay_dex_observations.py"] = digest(Path(__file__))
    identity = dict(backend=backend, python_sources=files)
    if backend == "sdk-cuda" and (weights := os.environ.get("EVIDENCESCENE_GAP_FLOW_WEIGHTS")):
        identity["gap_flow_weights_sha256"] = digest(Path(weights))
    if backend in ("bundletrack", "bundletrack-online"):
        identity["native"] = {
            k: tracker.evidence[k]
            for k in (
                "source_revision",
                "source_diff_sha256",
                "checkpoint_sha256",
                "dependency_manifest_sha256",
                "build_binaries",
            )
        }
        # debug_dir is a unique temporary path for each isolated worker.
        identity["native"]["tracking_config"] = {
            k: v for k, v in tracker.tracking.items() if k != "debug_dir"
        }
    import scipy

    identity["libraries"] = dict(
        opencv=cv2.__version__, numpy=np.__version__, scipy=scipy.__version__
    )
    if backend == "sdk-cuda":
        import cupy

        identity["libraries"].update(
            cupy=cupy.__version__, cuda_runtime=cupy.cuda.runtime.runtimeGetVersion()
        )
        if model_dir := os.environ.get("EVIDENCESCENE_BOOTSTRAP_MODEL"):
            folder = Path(model_dir)
            identity["metric_depth_prior"] = {
                filename: digest(folder / filename)
                for filename in ("model.safetensors", "config.json", "preprocessor_config.json")
            }
            identity["libraries"].update(torch=version("torch"), transformers=version("transformers"))
        if getattr(tracker, "_motion_hypotheses", None) is not None:
            weight = Path(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
            identity["flow_weights_sha256"] = digest(weight)
            identity["libraries"]["torchvision"] = version("torchvision")
        grasp = getattr(tracker, "_grasp_support", None)
        if grasp is not None:
            import mediapipe

            identity["hand_landmarker_weights_sha256"] = digest(Path(grasp.model))
            identity["libraries"]["mediapipe"] = mediapipe.__version__
    elif backend in ("bundletrack", "bundletrack-online"):
        import torch

        identity["libraries"].update(
            torch=str(torch.__version__), cuda_runtime=torch.version.cuda
        )
    return identity


def sample_worker_gpu(stop):
    """Sample only this worker, including one snapshot after its final update."""
    peak = None
    samples = 0
    uuid = None
    while True:
        final = stop.is_set()
        apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=20,
        )
        for line in apps.splitlines():
            pid, device, memory = (part.strip() for part in line.split(","))
            if pid != str(os.getpid()):
                continue
            if uuid is not None and device != uuid:
                raise ValueError("tracking worker allocated more than one GPU")
            uuid = device
            peak = max(peak or 0, int(memory))
            samples += 1
        if final:
            break
        stop.wait(0.25)
    if not samples:
        raise ValueError("no per-process GPU allocation observed for tracking worker")
    devices = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for row in devices.splitlines():
        device_uuid, name, driver = [part.strip() for part in row.split(",")]
        if device_uuid == uuid:
            return dict(uuid=uuid, name=name, driver=driver), dict(
                sampled_gpu_peak_mib=peak, gpu_samples=samples
            )
    raise ValueError("could not identify one GPU allocated to the tracking worker")


def run(path, backend, target, output):
    archive_digest = digest(path)
    if not path.stem.endswith("-" + archive_digest):
        raise ValueError("observation archive checksum mismatch")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    poses, times = [], []
    pose_checks, stationary_frames = [], []
    with ZipFile(path) as inputs, ExitStack() as stack:
        info = json.loads(inputs.read("camera.json"))
        if target not in info["object_ids"]:
            raise ValueError("object absent from recording metadata")
        k = np.asarray(info["intrinsics"], dtype=np.float64)
        sequence = hashlib.sha256(k.tobytes())
        gpu = gpu_usage = None
        if backend != "sdk-cpu":
            stop = Event()
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            monitor = pool.submit(sample_worker_gpu, stop)
            stack.callback(stop.set)
        stream_start = perf_counter()
        tracker = open_tracker(stack, backend)
        for i in range(info["frames"]):
            stem = f"{i:06d}"
            rgb = cv2.cvtColor(
                decode(inputs, f"rgb/{stem}.jpg", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
            )
            depth = decode(inputs, f"depth/{stem}.png", cv2.IMREAD_UNCHANGED)
            seg = decode(inputs, f"seg/{stem}.png", cv2.IMREAD_UNCHANGED)
            if (
                rgb.shape != (480, 640, 3)
                or depth.shape != rgb.shape[:2]
                or seg.shape != depth.shape
                or depth.dtype != np.uint16
                or seg.dtype != np.uint8
            ):
                raise ValueError(f"invalid registered grids at {stem}")
            mask = seg == target
            frame_hash = hashlib.sha256(stem.encode())
            for a in (rgb, depth, mask):
                frame_hash.update(a)
            sequence.update(frame_hash.digest())
            ts = 1_000_000_000 + i * 33_333_333
            frame = RegisteredBundleTrackInput(
                ("dexycb", archive_digest, "cam", "epoch", "color", "rgbd", target),
                ts,
                ts,
                rgb,
                depth,
                mask,
                k,
                frame_hash.hexdigest(),
            )
            start = perf_counter()
            row = tracker.track_registered(frame)
            times.append((perf_counter() - start) * 1000)
            if gap := row.get("gap_bearing_evidence"):
                snapshot = row["retained_pose_snapshot"]["observations"]
                at_source = [r for r in snapshot if int(r["backend_frame_id"]) == gap["source_frame"]]
                if (len(at_source) != 1 or at_source[0]["input_evidence_hash"] != gap["source_hash"]
                        or gap["target_hash"] != frame.evidence_hash or snapshot[-1]["camera_from_object"] != row["camera_from_object"]):
                    raise ValueError("inconsistent gap pose provenance")
                pose_checks.append(dict(frame=i, gap=gap))
            temporal = row.get("temporal_motion_evidence")
            metric_link = row.get("metric_link_evidence")
            if temporal or (metric_link and metric_link.get("target_hash") == frame.evidence_hash):
                pose_checks.append(dict(frame=i, temporal=temporal, metric_link=metric_link))
            if row.get("stationary_evidence"):
                stationary_frames.append(i)
            poses.append(row["camera_from_object"])
            if i == 0:
                first_output = perf_counter()
        stream_end = perf_counter()
        if backend != "sdk-cpu":
            stop.set()
            gpu, gpu_usage = monitor.result()
        boot = Path("/proc/sys/kernel/random/boot_id")
        result = dict(
            backend=backend,
            target=target,
            implementation=implementation(backend, tracker),
            gpu=gpu,
            gpu_usage=gpu_usage,
            archive_sha256=archive_digest,
            decoded_inputs_sha256=sequence.hexdigest(),
            host_boot_sha256=digest(boot) if boot.exists() else None,
            frames=len(poses),
            poses=poses,
            **({"pose_checks": pose_checks} if pose_checks else {}),
            **({"verified_stationary_frames": stationary_frames} if stationary_frames else {}),
            update_ms=times,
            stream_elapsed_s=stream_end - stream_start,
            cold_start_to_first_output_s=first_output - stream_start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        receipt = Path(tmp) / "trajectory.json.gz"
        receipt.write_bytes(
            gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
        )
        receipt.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("backend", choices=("sdk-cpu", "sdk-cuda", "bundletrack", "bundletrack-online"))
    parser.add_argument("target", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archive, args.backend, args.target, args.output)
