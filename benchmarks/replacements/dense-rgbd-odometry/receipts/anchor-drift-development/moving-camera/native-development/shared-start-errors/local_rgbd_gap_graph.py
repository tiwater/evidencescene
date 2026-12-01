"""Test a bounded pose graph with RGB-D edges validated in metric and both image planes."""

from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from kornia.feature import LoFTR
from two_ended_range_pose import rigid, lengths_and_altitudes
import evaluate_descriptor_gaps as ev
from first_view_descriptors import apply, agreement, rotation_distance
from shared_material_reach import consistent
from wide_baseline_gaps import match, view

ROOT = ev.PC / "local-rgbd-gap-graph"
ARMS = ("direct", "graph")


def project(cloud, k):
    px = cloud @ k.T
    return px[..., :2] / np.maximum(px[..., 2:], 1.0e-8)


def support(rot, trans, a, b, p, q, k):
    forward = a @ rot.swapaxes(-1, -2) + trans[..., None, :]
    reverse = (b - trans[..., None, :]) @ rot
    return (
        (np.linalg.norm(forward - b, axis=-1) <= 0.010)
        & (np.linalg.norm(project(forward, k) - q, axis=-1) <= 3)
        & (np.linalg.norm(project(reverse, k) - p, axis=-1) <= 3)
    )


def train(a, b, p, q, k):
    rng = np.random.default_rng(3101)
    sample = rng.integers(len(a), size=(256, 3))
    la, ha = lengths_and_altitudes(a[sample])
    lb, hb = lengths_and_altitudes(b[sample])
    sample = sample[
        (ha >= 0.003) & (hb >= 0.003) & (np.max(abs(la - lb), axis=1) <= 0.012)
    ]
    if not len(sample):
        return None
    rot, t = rigid(a[sample], b[sample])
    hits = support(rot, t, a, b, p, q, k)
    best = hits[hits.sum(axis=1).argmax()]
    if best.sum() < 4:
        return None
    rot, t = rigid(a[best], b[best])
    pose = np.eye(4)
    pose[:3, :3] = rot
    pose[:3, 3] = t
    return pose


def edge(model, base, cur, k):
    p, q = match(model, base, cur)
    sd = consistent(base.depth, base.mask, p)
    td = consistent(cur.depth, cur.mask, q)
    use = (sd > 0) & (td > 0)
    p, q, sd, td = p[use], q[use], sd[use], td[use]
    row = dict(measured=len(p))
    if len(p) < 12:
        return None, row
    ki = np.linalg.inv(k)
    a = (np.column_stack((p, np.ones(len(p)))) @ ki.T) * sd[:, None]
    b = (np.column_stack((q, np.ones(len(q)))) @ ki.T) * td[:, None]
    fold = np.floor(p / 6).astype(int).sum(axis=1) % 2
    fits = []
    scores = []
    for n in (0, 1):
        use = fold == n
        if min(use.sum(), (~use).sum()) < 6:
            return None, dict(row, rejection="fold_size")
        pose = train(a[use], b[use], p[use], q[use], k)
        if pose is None:
            return None, dict(row, rejection="fit")
        good = support(pose[:3, :3], pose[:3, 3], a[~use], b[~use], p[~use], q[~use], k)
        if good.sum() < 4 or good.mean() < 0.35:
            return None, dict(row, rejection="holdout")
        fits.append(pose)
        scores.append(float(good.mean()))
    center = np.median(a, axis=0)
    if not agreement(*fits, center):
        return None, dict(row, rejection="disagreement")
    return (fits[np.argmax(scores)], center, min(scores)), dict(row, support=scores)


@dataclass
class Node:
    pose: np.ndarray
    root: int
    hops: int
    quality: float
    parent: int
    center: np.ndarray


def trace(packet, target, poses, model):
    k = np.array(json.loads(packet.read("camera.json"))["intrinsics"], float)

    @lru_cache(maxsize=8)
    def frame(i):
        return view(packet, i, target)

    nodes = {}
    latest = None
    origin = None
    events = {a: [] for a in ARMS}
    for i, p in enumerate(poses):
        if p is not None:
            latest = i
            if origin is None:
                origin = i
            nodes[i] = [Node(np.array(p), i, 0, 1.0, i, np.zeros(3))]
        else:
            opts = []
            edges = []
            ordinary = []
            if latest is not None and (cur := frame(i)) is not None:
                for j in dict.fromkeys(
                    [i - lag for lag in (1, 2, 4, 8)] + [latest, origin]
                ):
                    if not nodes.get(j) or (a := frame(j)) is None:
                        continue
                    sol, rec = edge(model, a, cur, k)
                    edges.append(dict(source=j, **rec))
                    if sol is None:
                        continue
                    rel, point, quality = sol
                    for n in nodes[j]:
                        if n.hops >= 12:
                            continue
                        step = Node(
                            rel @ n.pose,
                            n.root,
                            n.hops + 1,
                            min(n.quality, quality),
                            j,
                            apply(np.linalg.inv(n.pose), point),
                        )
                        opts.append(step)
                        if n.hops == 0:
                            ordinary.append(step)
            opts.sort(key=lambda n: (n.hops, -n.quality, -n.root))
            pick = None
            supporting = []
            for ia, a in enumerate(opts):
                for b in opts[ia + 1 :]:
                    if a.parent == b.parent or abs(a.root - b.root) < 3:
                        continue
                    c = 0.5 * (a.center + b.center)
                    if (
                        rotation_distance(a.pose, b.pose) <= 5
                        and np.linalg.norm(apply(a.pose, c) - apply(b.pose, c)) <= 0.010
                    ):
                        pick = a
                        supporting = [a.root, b.root]
                        break
                if pick is not None:
                    break
            retained = {}
            for n in opts:
                if n.root not in retained and len(retained) < 4:
                    retained[n.root] = n
            nodes[i] = list(retained.values())
            for arm, res in zip(
                ARMS,
                (
                    min(ordinary, key=lambda n: (-n.quality, -n.root))
                    if ordinary
                    else None,
                    pick,
                ),
                strict=True,
            ):
                row = dict(frame=i, result="abstain", edges=edges)
                if res is not None:
                    row.update(
                        result="supplement",
                        pose=res.pose.tolist(),
                        parent=res.parent,
                        root=res.root,
                        hops=res.hops,
                        support_roots=supporting if arm == "graph" else [res.root],
                    )
                events[arm].append(row)
        nodes = {j: v for j, v in nodes.items() if j >= i - 7 or j in (latest, origin)}
    return events


def run(cache, weights):
    lock = json.loads((ev.PC / "transfer-three-trackers/scores.json").read_bytes())[
        "native_identity"
    ]["checkpoint_sha256"]
    if ev.digest(weights) != lock:
        raise ValueError("wrong matcher weights")
    model = LoFTR(pretrained=None)
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    )
    model = model.eval().cuda()
    cv2.setNumThreads(1)
    for group in ("transfer", "grasped", "remaining"):
        records = {a: [] for a in ARMS}
        with ExitStack() as stack:
            for name, folder, filename, d, _, _, sha in ev.enrollment(
                cache, group, stack
            ):
                path = cache / folder / "inputs" / filename
                if ev.digest(path) != d["archive_sha256"]:
                    raise ValueError("changed input")
                with ZipFile(path) as z:
                    events = (
                        trace(
                            z, int(name.split("/")[-1].split(".")[0]), d["poses"], model
                        )
                        if None in d["poses"]
                        else {a: [] for a in ARMS}
                    )
                for a in ARMS:
                    records[a].append(
                        dict(
                            stream=name,
                            baseline=sha,
                            archive_sha256=d["archive_sha256"],
                            events=events[a],
                        )
                    )
        for a in ARMS:
            dest = ROOT / a
            dest.mkdir(parents=True, exist_ok=True)
            (dest / f"{group}-decisions.json.gz").write_bytes(
                gzip.compress(
                    json.dumps(
                        dict(
                            checkpoint=lock,
                            source_sha256=ev.digest(Path(__file__)),
                            tracks=records[a],
                        ),
                        allow_nan=False,
                    ).encode(),
                    mtime=0,
                )
            )
        print(group, len(records[ARMS[0]]), flush=True)


if __name__ == "__main__":
    cache = Path(sys.argv[2])
    if sys.argv[1] == "collect":
        run(cache, Path(sys.argv[3]))
    elif sys.argv[1] == "score":
        for a in ARMS:
            ev.OUT = ROOT / a
            for g in ("transfer", "grasped", "remaining"):
                ev.score(cache, g)
    else:
        raise ValueError("unknown stage")
