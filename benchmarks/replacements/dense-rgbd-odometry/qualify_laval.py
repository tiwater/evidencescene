"""Stream Laval measurements through the candidate and score against held-out Vicon poses."""

import argparse
import gzip
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from qualify import score, LandmarkViews, default_paths
from suite_common import load_laval_reference, open_laval_observations, polar_so3, sample_mesh_surface_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("clock-hard", "clock-full", "cookiejar"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--sdk", action="store_true")
    parser.add_argument("--patches", action="store_true")
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not args.sdk:
        parser.error("--device cuda requires --sdk")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    paths = default_paths()
    action_dir = paths["laval_root"] / args.scene
    frames, k = open_laval_observations(action_dir)
    tracker = LandmarkViews(refine=True, recover=True, conditioned=True)
    if args.patches:
        from evidencescene.tracking._multiview_registration import PatchKeyframes

        tracker = PatchKeyframes()
    if args.edges:
        from evidencescene.tracking._multiview_edges import EdgeKeyframes

        tracker = EdgeKeyframes()
    if args.sdk:
        from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend
        from evidencescene.primitives.bundletrack_live_input import (
            RegisteredBundleTrackInput,
        )

        backend = MultiviewRgbdBackend(edge_refinement=args.edges, device=args.device)
    poses, times = [], []
    digest = hashlib.sha256(k.tobytes())
    for i in range(len(frames)):
        f = frames[i]
        for part in (f["rgb"], f["depth_mm"], f["mask"]):
            digest.update(part)
        frame = SimpleNamespace(
            color_rgb=f["rgb"], depth_mm=f["depth_mm"], mask=f["mask"], intrinsics=k
        )
        if args.sdk:
            tstamp = (i + 1) * 33_333_333
            frame = RegisteredBundleTrackInput(
                ("laval", args.scene, "cam", "obj0", "v1", "rgbd", "object0"),
                tstamp,
                tstamp,
                f["rgb"],
                f["depth_mm"],
                f["mask"],
                k,
                f"laval:{args.scene}:{i}",
                _take_ownership=True,
            )
        t = perf_counter()
        if args.sdk:
            pose = backend.track_registered(frame)["camera_from_object"]
            poses.append(np.asarray(pose) if pose is not None else None)
        else:
            poses.append(tracker.update(frame))
        times.append(1000 * (perf_counter() - t))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    args.out.mkdir(exist_ok=True, parents=True)
    with gzip.open(args.out / "poses.json.gz", "wt") as dest:
        json.dump([None if p is None else p.tolist() for p in poses], dest)
    if args.sdk:
        backend.close()
    truth, model = load_laval_reference(action_dir, len(frames))
    vertices = sample_mesh_surface_points(model, num_samples=100_000, seed=17)
    reference = (
        paths["run_cache"]
        / "composed-native"
        / "laval-sam2"
        / args.scene
        / "results.json"
    )
    rows = json.loads(reference.read_text())
    assert [r["index"] for r in rows] == list(range(len(frames)))
    bt = [
        polar_so3(r["pose"])
        if r.get("pose") is not None and r["status"] == "candidate"
        else None
        for r in rows
    ]
    cand, baseline = score(poses, truth, vertices), score(bt, truth, vertices)
    for rec, lat in ((cand, times), (baseline, [r["latency_ms"] for r in rows])):
        rec["update_p50_ms"], rec["update_p95_ms"] = np.percentile(
            lat[1:], [50, 95]
        ).tolist()
    result = dict(
        scene=args.scene,
        candidate=cand,
        bundletrack=baseline,
        update_process_peak_rss_kib=peak,
        baseline_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        decoded_inputs_sha256=digest.hexdigest(),
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
    )
    (args.out / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print(args.scene, cand, baseline, flush=True)


if __name__ == "__main__":
    main()
