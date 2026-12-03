"""Evaluate the release-candidate MultiviewRgbdBackend on Laval Vicon sequences."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks/competitors/2026-11-21-public-suite"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend
from qualify import score
from suite_common import (
    default_paths,
    load_laval_reference,
    open_laval_observations,
    sample_mesh_surface_points,
)

SCENES = ("clock-hard", "clock-full", "cookiejar")

# Archived BundleTrack reference baselines recorded in composed-laval/README.md.
BUNDLETRACK_BASELINES = {
    "clock-hard": {"fresh_online_auc": 0.88002, "archived_t4_auc": 0.89356},
    "clock-full": {"fresh_online_auc": None, "archived_t4_auc": 0.91314},
    "cookiejar": {"fresh_online_auc": None, "archived_t4_auc": 0.81113},
}


def run_scene(
    scene: str,
    laval_root: Path,
    *,
    device: str,
    volumetric_anchor: bool,
    out_dir: Path | None,
    volume_gate: str = "off",
) -> dict:
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    action = laval_root / scene
    t0 = perf_counter()
    frames, k = open_laval_observations(action)
    digest = hashlib.sha256(k.tobytes())
    backend = MultiviewRgbdBackend(
        edge_refinement=True,
        volumetric_anchor=volumetric_anchor,
        volume_gate=volume_gate,
        device=device,
    )
    poses = []
    update_ms = []
    try:
        for i, data in enumerate(frames):
            rgb, depth, mask = data["rgb"], data["depth_mm"], data["mask"]
            for arr in (rgb, depth, mask):
                digest.update(arr)
            ts = (i + 1) * 33_333_333
            obs = RegisteredBundleTrackInput(
                ("laval", scene, "cam", "obj0", "v1", "rgbd", "object0"),
                ts,
                ts,
                rgb,
                depth,
                mask,
                k,
                f"laval:{scene}:sam2:{i}",
                _take_ownership=True,
            )
            start = perf_counter()
            row = backend.track_registered(obs)
            update_ms.append(1000.0 * (perf_counter() - start))
            pose = row["camera_from_object"]
            poses.append(None if pose is None else np.asarray(pose, dtype=np.float64))
        elapsed_s = perf_counter() - t0
    finally:
        backend.close()

    truth, model = load_laval_reference(action, len(frames))
    vertices = sample_mesh_surface_points(model, num_samples=100_000, seed=17)
    metrics = score(poses, truth, vertices)
    baseline = BUNDLETRACK_BASELINES[scene]
    post_ms = update_ms[1:] if len(update_ms) > 1 else update_ms
    result = {
        "scene": scene,
        "device": device,
        "volumetric_anchor": volumetric_anchor,
        "volume_gate": volume_gate,
        "decoded_inputs_sha256": digest.hexdigest(),
        "frames": len(frames),
        "metrics": metrics,
        "bundletrack_baseline": baseline,
        "gain_vs_archived_t4_auc": metrics["auc"] - baseline["archived_t4_auc"],
        "gain_vs_fresh_online_auc": (
            None
            if baseline["fresh_online_auc"] is None
            else metrics["auc"] - baseline["fresh_online_auc"]
        ),
        "supersedes_archived_t4": metrics["auc"] > baseline["archived_t4_auc"],
        "supersedes_fresh_online": (
            None
            if baseline["fresh_online_auc"] is None
            else metrics["auc"] > baseline["fresh_online_auc"]
        ),
        "decoded_fps": len(frames) / max(elapsed_s, 1e-9),
        "update_p50_ms": float(np.percentile(post_ms, 50)),
        "update_p95_ms": float(np.percentile(post_ms, 95)),
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    if out_dir is not None:
        scene_dir = out_dir / scene
        scene_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(scene_dir / "poses.json.gz", "wt") as stream:
            json.dump([None if p is None else p.tolist() for p in poses], stream)
        (scene_dir / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--laval-root",
        type=Path,
        default=None,
        help="Directory containing clock-hard/, clock-full/, cookiejar/",
    )
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--no-volume", action="store_true")
    parser.add_argument("--volume-gate", choices=("off", "overlap", "correspondences"), default="off")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.no_volume and args.volume_gate != "off":
        parser.error("--volume-gate requires volume enabled")

    laval_root = (
        args.laval_root if args.laval_root is not None else default_paths()["laval_root"]
    )
    volumetric_anchor = not args.no_volume
    results = []
    for scene in args.scenes:
        res = run_scene(
            scene,
            laval_root,
            device=args.device,
            volumetric_anchor=volumetric_anchor,
            out_dir=args.out,
            volume_gate=args.volume_gate,
        )
        results.append(res)
        m = res["metrics"]
        print(
            f"{scene:11s} | AUC={m['auc']:.5f} (vs T4 BT {res['gain_vs_archived_t4_auc']:+.5f}) "
            f"| poses={m['published']}/{m['denominator']} | >90deg={m['over90']} "
            f"| FPS={res['decoded_fps']:.2f} | p50={res['update_p50_ms']:.2f}ms"
        )
    summary = {
        "device": args.device,
        "volumetric_anchor": volumetric_anchor,
        "volume_gate": args.volume_gate,
        "mean_auc": float(np.mean([r["metrics"]["auc"] for r in results])),
        "all_supersede_archived_t4": all(r["supersedes_archived_t4"] for r in results),
        "results": results,
    }
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Mean3 AUC={summary['mean_auc']:.5f} | "
        f"All supersede archived T4 BT: {summary['all_supersede_archived_t4']}"
    )


if __name__ == "__main__":
    main()
