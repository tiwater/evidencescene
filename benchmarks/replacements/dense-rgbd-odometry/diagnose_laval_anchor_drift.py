"""Development-only oracle ablations of the registered tracker on inspected Laval data."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from qualify import default_paths, score
from suite_common import (
    load_laval_reference,
    open_laval_observations,
    sample_mesh_surface_points,
)
from evidencescene.tracking._multiview_registration import transform
from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend


def rebase_dense(dense, correction):
    points, colors = dense
    points = transform(points, correction)
    points.setflags(write=False)
    return points, colors


def rebase_observation(tracker, previous_view, reference, index, families):
    """Preserve measured camera-space geometry while replacing its storage pose."""
    target_inverse = np.linalg.inv(reference)
    view = tracker.last
    if "local" in families and view is not None and view is not previous_view:
        correction = target_inverse @ view.pose
        view.landmarks = transform(view.landmarks, correction)
        view.dense = rebase_dense(view.dense, correction)
        view.pose = reference
    anchor = tracker.recent_match
    if "descriptor" in families and anchor is not None and anchor[-1] == index + 1:
        dense = rebase_dense(anchor[5], target_inverse @ anchor[4])
        tracker.recent_match = (*anchor[:4], reference, dense, anchor[-1])
        if tracker.bank and tracker.bank[-1] is anchor:
            tracker.bank[-1] = tracker.recent_match
    if "edge" in families and tracker.edges and tracker.edges[-1][-1] == index:
        pose, points, kinds, _ = tracker.edges[-1]
        points, kinds = rebase_dense((points, kinds), target_inverse @ pose)
        tracker.edges[-1] = reference, points, kinds, index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("clock-hard", "clock-full", "cookiejar"))
    parser.add_argument(
        "intervention",
        choices=("control", "seed", "anchors", "both", "local", "descriptor", "edge"),
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    action = default_paths()["laval_root"] / args.scene
    frames, k = open_laval_observations(action)
    truth, model = load_laval_reference(action, len(frames))
    initial_inverse = np.linalg.inv(truth[0])
    backend = MultiviewRgbdBackend(device=args.device)
    tracker = backend._tracker
    digest = hashlib.sha256(k.tobytes())
    families = (
        {"local", "descriptor", "edge"}
        if args.intervention in ("anchors", "both")
        else {args.intervention}
    )
    poses = []
    for i in range(len(frames)):
        f = frames[i]
        for name in ("rgb", "depth_mm", "mask"):
            digest.update(f[name])
        reference = truth[i] @ initial_inverse
        if i and args.intervention in ("both", "seed"):
            tracker.velocity = reference @ np.linalg.inv(tracker.pose)
        previous = tracker.last
        estimate = tracker.update_rgbd(f["rgb"], f["depth_mm"], f["mask"], k)
        poses.append(None if estimate is None else estimate.copy())
        if families.intersection({"local", "descriptor", "edge"}):
            rebase_observation(tracker, previous, reference, i, families)
    vertices = sample_mesh_surface_points(model, num_samples=100_000, seed=17)
    metrics = score(poses, truth, vertices)
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output / "poses.json.gz", "wt") as stream:
        json.dump([None if p is None else p.tolist() for p in poses], stream)
    result = dict(
        scene=args.scene,
        intervention=args.intervention,
        device=args.device,
        development_diagnostic_only=True,
        decoded_inputs_sha256=digest.hexdigest(),
        metrics=metrics,
    )
    (args.output / "diagnostic.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
