"""Run a frozen tracker on one public-suite sequence and rescore both arms."""

import argparse
import gzip
import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experimental_views import LandmarkViews

sys.path.insert(0, str(ROOT / "benchmarks/competitors/2026-11-21-public-suite"))
from suite_common import (
    YCB_SPEC_BY_ID,
    default_paths,
    load_obj_vertices,
    load_ycb_gt_poses,
    load_ycb_sequence_stems,
    polar_so3,
    ycb_mask_folder,
    read_ycb_mask,
)


def score(poses, truth, vertices):
    gauge = np.linalg.inv(poses[0]) @ truth[0] if poses[0] is not None else None
    contributions, angles = [], []
    for estimate, reference in zip(poses[1:], truth[1:], strict=True):
        if estimate is None or gauge is None:
            contributions.append(0.0)
            continue
        rel = estimate @ gauge - reference
        error = np.linalg.norm(vertices @ rel[:3, :3].T + rel[:3, 3], axis=1).mean()
        contributions.append(float(max(0, 1 - error / 0.1)))
        delta = (estimate @ gauge)[:3, :3].T @ reference[:3, :3]
        angles.append(np.rad2deg(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))))
    return dict(
        auc=float(np.mean(contributions)),
        published=len(angles),
        denominator=len(contributions),
        over90=int(np.sum(np.array(angles) > 90)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", choices=YCB_SPEC_BY_ID)
    parser.add_argument("masks", choices=["reference", "generated"])
    parser.add_argument("out", type=Path)
    implementations = parser.add_mutually_exclusive_group()
    implementations.add_argument("--sdk", action="store_true")
    implementations.add_argument("--open3d", action="store_true", help="masked multi-scale hybrid RGB-D odometry")
    parser.add_argument("--relocalize", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--conditioned", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--photometric", action="store_true")
    parser.add_argument("--local-window", action="store_true")
    parser.add_argument("--xfeat", type=Path)
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--long-tracks", action="store_true")
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--loftr", type=Path)
    parser.add_argument("--patches", action="store_true")
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--oriented-texture", action="store_true",
                        help="SDK four-view signed texture edges (anchor disabled by default)")
    parser.add_argument("--volumetric-anchor", action=argparse.BooleanOptionalAction,
                        help="override the SDK mode's anchor setting for controlled comparisons")
    parser.add_argument("--volume-gate", choices=("off", "overlap", "correspondences"), default="off")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.oriented_texture and (not args.sdk or args.volume_gate != "off"):
        parser.error("--oriented-texture requires --sdk and --volume-gate off")
    if args.volumetric_anchor is not None and not args.sdk:
        parser.error("--[no-]volumetric-anchor requires --sdk")
    anchor = not args.oriented_texture if args.volumetric_anchor is None else args.volumetric_anchor
    if not anchor and args.volume_gate != "off":
        parser.error("volume gating requires a volumetric anchor")
    if args.volume_gate != "off" and not (args.sdk and args.edges):
        parser.error("--volume-gate requires --sdk and --edges")
    if args.device == "cuda" and not (args.sdk or args.open3d):
        parser.error("--device cuda requires --sdk or --open3d")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    spec = YCB_SPEC_BY_ID[args.sequence]
    paths = default_paths()
    seq = paths["ycb_root"] / spec.seq_id
    stems = load_ycb_sequence_stems(seq)
    mask_dir = ycb_mask_folder(paths, spec.seq_id, args.masks)
    k = np.loadtxt(seq / "cam_K.txt")
    digest = hashlib.sha256(k.tobytes())
    tracker = LandmarkViews(
        refine=True,
        recover=True,
        relocalize=args.relocalize,
        adaptive=args.adaptive,
        conditioned=args.conditioned,
        temporal=args.temporal,
        photometric=args.photometric,
        local_window=args.local_window,
        foreground=args.foreground,
        crop=args.crop,
    )
    if args.long_tracks:
        from long_tracks import LongTracks

        tracker = LongTracks()
    if args.patches:
        from evidencescene.tracking._multiview_registration import PatchKeyframes

        tracker = PatchKeyframes()
    if args.loftr:
        from dense_matcher import MatchedKeyframes

        tracker = MatchedKeyframes(args.loftr)
    if args.xfeat:
        from descriptor_tracker import DescriptorTracker

        tracker = DescriptorTracker(args.xfeat)
    if args.edges:
        from evidencescene.tracking._multiview_edges import EdgeKeyframes

        tracker = EdgeKeyframes()
    if args.sdk:
        from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend
        from evidencescene.primitives.bundletrack_live_input import (
            RegisteredBundleTrackInput,
        )

        backend = MultiviewRgbdBackend(
            edge_refinement="oriented_texture" if args.oriented_texture else args.edges,
            volumetric_anchor=anchor,
            volume_gate=args.volume_gate,
            device=args.device,
        )
    if args.open3d:
        from open3d_odometry import Open3DObjectOdometry
        tracker = Open3DObjectOdometry(args.device)
    poses, latencies = [], []
    for i, stem in enumerate(stems):
        rgb = cv2.cvtColor(
            cv2.imread(str(seq / "rgb" / f"{stem}.png")), cv2.COLOR_BGR2RGB
        )
        depth = cv2.imread(str(seq / "depth" / f"{stem}.png"), -1)
        mask = read_ycb_mask(mask_dir, args.masks, i, stem, depth.shape)
        for part in (stem.encode(), rgb, depth, mask):
            digest.update(part)
        frame = SimpleNamespace(color_rgb=rgb, depth_mm=depth, mask=mask, intrinsics=k)
        if args.sdk:
            frame = RegisteredBundleTrackInput(
                ("ycb", spec.seq_id, "cam", "obj0", "v1", "rgbd", "object0"),
                int(stem),
                int(stem),
                rgb,
                depth,
                mask,
                k,
                f"ycb:{spec.seq_id}:{args.masks}:{i}",
                _take_ownership=True,
            )
        started = perf_counter()
        if args.sdk:
            pose = backend.track_registered(frame)["camera_from_object"]
            poses.append(np.asarray(pose) if pose is not None else None)
        else:
            poses.append(tracker.update(frame))
        latencies.append((perf_counter() - started) * 1000)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out / "poses.json.gz", "wt") as dest:
        json.dump([None if p is None else p.tolist() for p in poses], dest)
    gt = load_ycb_gt_poses(seq, stems)
    mesh = paths["ycb_root"] / "models" / spec.mesh_relpath
    vertices = load_obj_vertices(mesh)
    bt_path = (
        paths["run_cache"]
        / "composed-native"
        / f"ycb-{args.masks}"
        / spec.seq_id
        / "results.json"
    )
    rows = json.loads(bt_path.read_text())
    assert [row["timestamp_ns"] for row in rows] == list(map(int, stems))
    baseline = [
        polar_so3(np.asarray(row["pose"]))
        if row.get("pose") and row["status"] == "candidate"
        else None
        for row in rows
    ]
    candidate = score(poses, gt, vertices)
    reference = score(baseline, gt, vertices)
    for record, values in (
        (candidate, latencies),
        (reference, [r["latency_ms"] for r in rows]),
    ):
        record["update_p50_ms"], record["update_p95_ms"] = np.percentile(
            values[1:], [50, 95]
        ).tolist()
    out = dict(
        sequence=spec.seq_id,
        masks=args.masks,
        volume_gate=args.volume_gate,
        candidate=candidate,
        bundletrack=reference,
        update_process_peak_rss_kib=peak,
        decoded_inputs_sha256=digest.hexdigest(),
        baseline_sha256=hashlib.sha256(bt_path.read_bytes()).hexdigest(),
        mesh_sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(),
    )
    if args.sdk:
        out.update(device=args.device, volumetric_anchor=anchor)
    if args.oriented_texture:
        out["implementation"] = "SDK oriented texture edges"
    if args.open3d:
        import open3d
        out.update(implementation="Open3D masked hybrid RGB-D odometry", device=args.device,
                   open3d_version=open3d.__version__)
    (args.out / "score.json").write_text(json.dumps(out, indent=2) + "\n")
    print(args.sequence, args.masks, candidate, reference, flush=True)


if __name__ == "__main__":
    main()
