"""Fit measured foreground surfaces from multiple articulated-hand rotation proposals on CUDA."""

from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import cupy as cp
import numpy as np
from evidencescene.tracking._grasp_support import (
    measured_hand,
    target_points,
    MODEL_SHA256,
)
from evidencescene.tracking._multiview_registration import rigid
from first_view_descriptors import apply, rotation_distance
import evaluate_descriptor_gaps as ev

ROOT = ev.PC / "contact-seeded-registration"
ARMS = ("surface", "two-anchors")
LINKS = (
    (0, 5, 9, 13, 17),
    (4, 8, 12, 16, 20),
    (3, 4, 7, 8, 11, 12),
    (5, 6, 9, 10, 13, 14, 17, 18),
    tuple(range(21)),
)


@dataclass
class Surface:
    train: np.ndarray
    texture: np.ndarray
    held: np.ndarray
    held_texture: np.ndarray
    hand: np.ndarray
    side: str


def observe(z, i, target, k, obs):
    if obs is None:
        return None
    f = SimpleNamespace(
        mask=ev.decode(z, f"seg/{i:06d}.png", -1) == target,
        depth_mm=ev.decode(z, f"depth/{i:06d}.png", -1),
        intrinsics=k,
    )
    if not f.mask.any():
        return None
    pts = target_points(f)
    if pts is None or len(pts) < 32:
        return None
    hand = measured_hand(
        f, np.array(obs["pixels"]), np.array(obs["world"]), use_surface_consensus=True
    )
    if hand is None:
        return None
    proj = pts @ k.T
    xy = np.rint(proj[:, :2] / proj[:, 2:]).astype(int)
    rgb = ev.decode(z, f"rgb/{i:06d}.jpg", 1)[xy[:, 1], xy[:, 0]].astype(float)
    fold = (xy[:, 0] // 7 + xy[:, 1] // 7) % 2 == 0
    if min(fold.sum(), (~fold).sum()) < 12:
        return None
    return Surface(pts[fold], rgb[fold], pts[~fold], rgb[~fold], hand, obs["side"])


def matches(p, src, col, dst, texture):
    xyz = src @ p[:, :3, :3].transpose(0, 2, 1) + p[:, None, :3, 3]
    d = cp.sum((xyz[:, :, None, :] - dst[None, None, :, :]) ** 2, axis=3)
    color = cp.mean((col[:, None, :] - texture[None, :, :]) ** 2, axis=2)
    cost = d / 0.015**2 + color[None, :, :] / 35**2
    f = cost.argmin(axis=2)
    b = cost.argmin(axis=1)
    idx = cp.arange(len(p))[:, None]
    forward = (d[idx, cp.arange(len(src)), f], color[cp.arange(len(src)), f])
    reverse = (d[idx, b, cp.arange(len(dst))], color[b, cp.arange(len(dst))])
    return f, b, forward, reverse


def optimize(init, a, b):
    p = cp.asarray(init)
    x, c, y, d = (
        cp.asarray(v, dtype=cp.float64)
        for v in (a.train, a.texture, b.train, b.texture)
    )
    for _ in range(5):
        f, rev, fw, bw = matches(p, x, c, y, d)

        def weights(dist, col):
            return (
                cp.exp(-dist / (2 * 0.018**2) - col / (2 * 40**2))
                * (dist < 0.045**2)
                * (col < 70**2)
            )

        w = cp.concatenate([weights(*fw), weights(*bw)], axis=1)
        src = cp.concatenate((cp.broadcast_to(x, (len(p), *x.shape)), x[rev]), axis=1)
        dst = cp.concatenate((y[f], cp.broadcast_to(y, (len(p), *y.shape))), axis=1)
        total = w.sum(axis=1)
        w = w / cp.maximum(total[:, None], 1e-12)
        cx = cp.sum(w[:, :, None] * src, axis=1)
        cy = cp.sum(w[:, :, None] * dst, axis=1)
        cov = (src - cx[:, None, :]).transpose(0, 2, 1) @ (
            w[:, :, None] * (dst - cy[:, None, :])
        )
        u, sv, vt = cp.linalg.svd(cov)
        v = vt.transpose(0, 2, 1).copy()
        sign = cp.linalg.det(v @ u.transpose(0, 2, 1))
        v[:, :, 2] *= cp.where(sign < 0, -1, 1)[:, None]
        rot = v @ u.transpose(0, 2, 1)
        use = (total >= 9) & (sv[:, 1] > 0.003**2)
        p[use, :3, :3] = rot[use]
        p[use, :3, 3] = (cy - (rot @ cx[:, :, None])[:, :, 0])[use]
    # Both source and destination support are independent of the fitted range samples.
    xx, cc, yy, dd = (
        cp.asarray(v) for v in (a.held, a.held_texture, b.held, b.held_texture)
    )
    _, _, fw, bw = matches(p, xx, cc, yy, dd)
    support = cp.stack(
        [((dist < 0.012**2) & (col < 45**2)).mean(axis=1) for dist, col in (fw, bw)],
        axis=1,
    )
    return cp.asnumpy(p), cp.asnumpy(support)


def edge(a, b):
    if a.side != b.side:
        return None, dict(reason="hand_side")
    ca, cb = np.median(a.train, axis=0), np.median(b.train, axis=0)
    starts = []
    for ids in LINKS:
        ids = list(ids)
        seed = rigid(a.hand[ids], b.hand[ids])
        starts.append(seed)
        centered = seed.copy()
        centered[:3, 3] = cb - seed[:3, :3] @ ca
        starts.append(centered)
    static = np.eye(4)
    static[:3, 3] = cb - ca
    starts.append(static)
    poses, support = optimize(np.array(starts), a, b)
    scores = support.min(axis=1)
    idx = int(np.argmax(scores))
    best = poses[idx]
    rec = dict(support=support[idx].tolist(), seed=idx)
    if scores[idx] < 0.60:
        return None, dict(rec, reason="unused_surface")
    rival = max(
        (
            scores[j]
            for j, m in enumerate(poses)
            if rotation_distance(m, best) > 12
            or np.linalg.norm(apply(m, ca) - apply(best, ca)) > 0.012
        ),
        default=0.0,
    )
    if scores[idx] - rival < 0.12:
        return None, dict(rec, reason="competing_fit", rival=float(rival))
    return best, dict(rec, reason="supported", rival=float(rival))


def trace(z, target, poses, hands, prior):
    k = np.asarray(json.loads(z.read("camera.json"))["intrinsics"], float)

    @lru_cache(maxsize=8)
    def view(i):
        return observe(z, i, target, k, hands[i])

    events = {a: [] for a in ARMS}
    roots = []
    for i, pose in enumerate(poses):
        if pose is not None:
            roots.append(i)
            continue
        opts = []
        attempts = []
        if prior[i]["result"] != "supplement" and (b := view(i)) is not None:
            best = roots[-1] if roots else -1
            # Fixed source ages with a bounded search for measured contact.
            for age in (0, 4, 12, 24):
                j = next(
                    (
                        t
                        for t in reversed(roots)
                        if best - age - 6 <= t <= best - age and view(t) is not None
                    ),
                    None,
                )
                if j is None or any(r["source"] == j for r in attempts):
                    continue
                a = view(j)
                p, report = edge(a, b)
                attempts.append(dict(source=j, **report))
                if p is not None:
                    opts.append((j, p @ poses[j], min(report["support"])))
        for arm in ARMS:
            row = dict(frame=i, result="abstain", attempts=attempts)
            if prior[i]["result"] == "supplement":
                row.update(result="supplement", pose=prior[i]["pose"], prior_flow=True)
            elif opts:
                j, p, _ = max(opts, key=lambda o: o[2])
                corroborators = []
                for t, v, _ in opts:
                    if abs(t - j) < 3 or rotation_distance(v, p) > 8:
                        continue
                    center = apply(np.linalg.inv(p), np.mean(b.held, axis=0))
                    if np.linalg.norm(apply(p, center) - apply(v, center)) <= 0.010:
                        corroborators.append(t)
                if arm == "surface" or corroborators:
                    row.update(
                        result="supplement",
                        source=j,
                        corroborators=corroborators,
                        pose=p.tolist(),
                    )
            events[arm].append(row)
    return events


def smoke():
    rng = np.random.default_rng(3101)
    x = rng.uniform(-0.045, 0.045, (80, 3))
    x[:, 2] += 0.62
    c = rng.uniform(0, 255, (80, 3))
    ang = 0.26
    rot = np.array(
        [[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1.0]]
    )
    pose = np.eye(4)
    pose[:3, :3] = rot
    pose[:3, 3] = [0.04, 0.02, -0.01]
    hand = rng.uniform(-0.04, 0.04, (21, 3)) + [0, 0, 0.6]
    a = Surface(x[::2], c[::2], x[1::2], c[1::2], hand, "test")
    y = apply(pose, x)
    b = Surface(y[::2], c[::2], y[1::2], c[1::2], apply(pose, hand), "test")
    found, diagnostic = edge(a, b)
    if found is None or not np.allclose(found, pose, atol=1e-5):
        raise ValueError(("failed metric rotation and translation", diagnostic))
    b.held_texture = np.full_like(b.held_texture, 1000)
    if edge(a, b)[0] is not None:
        raise ValueError("withheld appearance contradiction passed")


def collect(cache):
    smoke()
    old = ev.PC / "flow-gap-depth/measured/transfer-decisions.json.gz"
    prev = {
        r["stream"]: r for r in json.loads(gzip.decompress(old.read_bytes()))["tracks"]
    }
    frozen = json.loads(
        gzip.decompress(
            (
                ev.PC
                / "contact-motion-observability/contact-only/transfer-decisions.json.gz"
            ).read_bytes()
        )
    )["hand_observations"]
    results = {a: [] for a in ARMS}
    with ExitStack() as stack:
        for n, folder, file, d, _, _, sha in ev.enrollment(cache, "transfer", stack):
            packet = cache / folder / "inputs" / file
            path = cache / "plane-hand-development" / (packet.stem + ".json.gz")
            h = json.loads(gzip.decompress(path.read_bytes()))
            assert (
                ev.digest(path) == frozen[packet.stem]
                and ev.digest(packet) == h["source_sha256"] == d["archive_sha256"]
                and h["model_sha256"] == MODEL_SHA256
                and prev[n]["baseline"] == sha
            )
            with ZipFile(packet) as z:
                rows = (
                    trace(
                        z,
                        int(n.split("/")[-1].split(".")[0]),
                        d["poses"],
                        h["hands"],
                        {e["frame"]: e for e in prev[n]["events"]},
                    )
                    if None in d["poses"]
                    else {a: [] for a in ARMS}
                )
            for a in ARMS:
                results[a].append(
                    dict(
                        stream=n,
                        baseline=sha,
                        archive_sha256=d["archive_sha256"],
                        events=rows[a],
                    )
                )
    for a in ARMS:
        f = ROOT / a
        f.mkdir(exist_ok=True, parents=True)
        d = dict(
            tracks=results[a],
            source_sha256=ev.digest(Path(__file__)),
            hand_observations=frozen,
            prior_sha256=ev.digest(old),
            cupy=cp.__version__,
        )
        (f / "transfer-decisions.json.gz").write_bytes(
            gzip.compress(json.dumps(d, allow_nan=False).encode(), mtime=0)
        )


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(Path(sys.argv[2]))
    elif sys.argv[1] == "score":
        for a in ARMS:
            ev.OUT = ROOT / a
            ev.score(Path(sys.argv[2]), "transfer")
    else:
        raise ValueError("unknown stage")
