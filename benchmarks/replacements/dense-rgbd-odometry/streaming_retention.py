"""Measure retained state through repeated forward and reverse sweeps of one recording."""

import argparse
import gzip
import hashlib
import json
import os
import resource
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from qualify import default_paths, load_ycb_sequence_stems
from suite_common import hash_ycb_observation, read_ycb_mask, ycb_mask_folder
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from registered_replay_backend import open_tracker


def resident_kib():
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") // 1024


def process_gpu_mib():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=20,
    )
    values = [
        int(mem)
        for pid, mem in (r.split(",") for r in rows.splitlines())
        if int(pid) == os.getpid()
    ]
    if len(values) != 1:
        raise ValueError("could not identify a single GPU allocation for this worker")
    return values[0]


def soak(output, cycles, backend):
    scene = "cracker_box_reorient"
    paths = default_paths()
    folder = paths["ycb_root"] / scene
    masks = ycb_mask_folder(paths, scene, "reference")
    stems = load_ycb_sequence_stems(folder)
    k = np.loadtxt(folder / "cam_K.txt")
    reference = (
        Path(__file__).parent
        / "receipts/sdk-cuda-edges/reference"
        / scene
        / "score.json"
    )
    expected = json.loads(reference.read_bytes())["decoded_inputs_sha256"]
    # Turn around at each endpoint without repeating its observation.
    sweep = list(range(len(stems))) + list(range(len(stems) - 2, 0, -1))
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    with ExitStack() as stack, (output / "cycles.jsonl").open("x") as report:
        tracker = open_tracker(stack, backend)
        for cycle in range(cycles):
            digest = hashlib.sha256(k.tobytes())
            published = 0
            max_retained = 0
            times = []
            with tempfile.TemporaryDirectory(dir=output) as temp:
                trace = Path(temp) / f"cycle-{cycle + 1:02d}.jsonl.gz"
                with gzip.open(trace, "wt") as raw:
                    for j, idx in enumerate(sweep):
                        stem = stems[idx]
                        rgb = cv2.cvtColor(
                            cv2.imread(str(folder / "rgb" / (stem + ".png"))),
                            cv2.COLOR_BGR2RGB,
                        )
                        mm = cv2.imread(
                            str(folder / "depth" / (stem + ".png")),
                            cv2.IMREAD_UNCHANGED,
                        )
                        mask = read_ycb_mask(masks, "reference", idx, stem, mm.shape)
                        if j < len(stems):
                            hash_ycb_observation(digest, stem, rgb, mm, mask)
                        index = cycle * len(sweep) + j
                        ts = (index + 1) * 33_333_333
                        frame = RegisteredBundleTrackInput(
                            (
                                "retention",
                                scene,
                                "cam",
                                "epoch",
                                "color",
                                "rgbd",
                                "object",
                            ),
                            ts,
                            ts,
                            rgb,
                            mm,
                            mask,
                            k,
                            f"{scene}:{stem}:{index}",
                            _take_ownership=True,
                        )
                        start = perf_counter()
                        result = tracker.track_registered(frame)
                        times.append(1000 * (perf_counter() - start))
                        pose = result["camera_from_object"]
                        published += int(pose is not None)
                        retained = len(result["retained_pose_snapshot"]["observations"])
                        max_retained = max(max_retained, retained)
                        raw.write(
                            json.dumps([index, idx, pose, retained], allow_nan=False)
                            + "\n"
                        )
                if digest.hexdigest() != expected:
                    raise ValueError("sweep differed from the registered measurements")
                trace.replace(output / trace.name)
            row = dict(
                cycle=cycle + 1,
                frames_seen=(cycle + 1) * len(sweep),
                published=published,
                updates=len(times),
                max_retained_pose_rows=max_retained,
                rss_kib=resident_kib(),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                gpu_mib_at_boundary=process_gpu_mib() if backend != "sdk-cpu" else None,
                update_p50_ms=float(np.median(times)),
                update_p95_ms=float(np.percentile(times, 95)),
                decoded_forward_sha256=digest.hexdigest(),
            )
            report.write(json.dumps(row, allow_nan=False) + "\n")
            report.flush()
            print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cycles", type=int, default=12)
    parser.add_argument(
        "--backend", choices=("sdk-cpu", "sdk-cuda", "bundletrack"), default="sdk-cuda"
    )
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("cycles must be positive")
    soak(args.output, args.cycles, args.backend)
