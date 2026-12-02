"""Trace successive proposals from the unchanged default CUDA tracker and score them offline."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from qualify import default_paths
from suite_common import (
    open_laval_observations,
    load_laval_reference,
    sample_mesh_surface_points,
)
from evidencescene.metrics import compute_geodesic_rotation_error_deg
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend


def matrix(p):
    return None if p is None else np.array(p).tolist()


def trace(scene, dest):
    path = default_paths()["laval_root"] / scene
    frames, k = open_laval_observations(path)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    backend = MultiviewRgbdBackend(device="cuda")
    tracker = backend._tracker
    local, direct, edges = tracker.track_local, tracker.refine, tracker.refine_edges
    rows = []
    state = {}
    inside_local = False

    def observe_local(*args):
        nonlocal inside_local
        inside_local = True
        try:
            p = local(*args)
            state["local"] = matrix(p)
            return p
        finally:
            inside_local = False

    def observe_direct(seed, *args):
        if inside_local:
            state["local_seed"] = matrix(seed)
        return direct(seed, *args)

    def observe_edges(seed, *args):
        state["descriptor"] = matrix(seed)
        return edges(seed, *args)

    tracker.track_local = observe_local
    tracker.refine = observe_direct
    tracker.refine_edges = observe_edges
    observed = hashlib.sha256(k.tobytes())
    try:
        for i, frame in enumerate(frames):
            state = {}
            for key in ("rgb", "depth_mm", "mask"):
                observed.update(frame[key])
            t = (i + 1) * 33_333_333
            f = RegisteredBundleTrackInput(
                ("laval", scene, "cam", "obj0", "v1", "rgbd", "object0"),
                t,
                t,
                frame["rgb"],
                frame["depth_mm"],
                frame["mask"],
                k,
                f"laval:{scene}:{i}",
                _take_ownership=True,
            )
            state["published"] = backend.track_registered(f)["camera_from_object"]
            state.setdefault("descriptor", state["published"])
            state.setdefault("local_seed", state["local"])
            rows.append(state)
    finally:
        backend.close()
    frozen = Path(__file__).parent / "receipts/sdk-cuda-edges/laval" / scene
    old = json.loads(gzip.decompress((frozen / "poses.json.gz").read_bytes()))
    if [r["published"] for r in rows] != old or observed.hexdigest() != json.loads(
        (frozen / "score.json").read_bytes()
    )["decoded_inputs_sha256"]:
        raise ValueError("trace differs from frozen input or published trajectory")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "stages.json.gz").write_bytes(
        gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0)
    )


def score_trace(scene, dest):
    rows = json.loads(gzip.decompress((dest / "stages.json.gz").read_bytes()))
    truth, mesh = load_laval_reference(default_paths()["laval_root"] / scene, len(rows))
    points = sample_mesh_surface_points(mesh, num_samples=100_000, seed=17)
    gauge = np.linalg.solve(rows[0]["published"], truth[0])
    stats = {}
    for before, after in (
        ("local_seed", "local"),
        ("local", "descriptor"),
        ("descriptor", "published"),
    ):
        changes = []
        for i in range(1, len(rows)):
            a, b = rows[i][before], rows[i][after]
            if a is None or b is None or a == b:
                continue
            errors = []
            for p in (a, b):
                aligned = np.asarray(p) @ gauge
                d = aligned - truth[i]
                add_mm = float(
                    1000
                    * np.linalg.norm(points @ d[:3, :3].T + d[:3, 3], axis=1).mean()
                )
                rot = compute_geodesic_rotation_error_deg(aligned, truth[i])
                prev = rows[i - 1]["published"]
                relative = (
                    None
                    if prev is None
                    else compute_geodesic_rotation_error_deg(
                        np.asarray(p) @ np.linalg.inv(prev),
                        truth[i] @ np.linalg.inv(truth[i - 1]),
                    )
                )
                errors.append((add_mm, rot, relative))
            delta = [None if x is None or y is None else y - x for x, y in zip(*errors)]
            changes.append(
                dict(
                    frame=i,
                    add_change_mm=delta[0],
                    rotation_change_deg=delta[1],
                    relative_rotation_change_deg=delta[2],
                )
            )

        def avg(key):
            vals = [r[key] for r in changes if r[key] is not None]
            return float(np.mean(vals)) if vals else None

        stats[before + "_to_" + after] = dict(
            changed=len(changes),
            newly_available=sum(
                r[before] is None and r[after] is not None for r in rows[1:]
            ),
            lost=sum(r[before] is not None and r[after] is None for r in rows[1:]),
            decreased_add=sum(r["add_change_mm"] < 0 for r in changes),
            mean_add_change_mm=avg("add_change_mm"),
            mean_rotation_change_deg=avg("rotation_change_deg"),
            mean_relative_rotation_change_deg=avg("relative_rotation_change_deg"),
            changes=changes,
        )
    (dest / "score.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("clock-hard", "clock-full", "cookiejar"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    trace(args.scene, args.out)
    score_trace(args.scene, args.out)
