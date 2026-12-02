"""Measure bidirectional direct RGB-D odometry on missing registered foreground poses."""

from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import open3d as o3d
from first_view_descriptors import apply, rotation_distance
from shared_material_reach import consistent
import evaluate_descriptor_gaps as ev

ROOT = ev.PC / "hybrid-gap-odometry"
ARMS = ("supported", "challenged")


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    mask: np.ndarray
    held: np.ndarray
    median: np.ndarray


def prepare(rgb, depth, mask, k):
    mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    y, x = np.nonzero(mask)
    uv = np.column_stack((x, y))
    mm = consistent(depth, mask, uv)
    valid = mm > 0
    x, y, z = x[valid], y[valid], mm[valid]
    if len(x) < 64:
        return None
    depth = np.zeros_like(depth)
    depth[y, x] = np.rint(z * 1000).astype(depth.dtype)
    xyz = (np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T) * z[:, None]
    held = np.zeros_like(mask)
    held[y, x] = (x // 12 + 2 * (y // 12)) % 4 == 0
    return Frame(rgb, depth, mask, held, np.median(xyz, axis=0))


def optim(a, b, k, device):
    roi = a.mask | b.mask
    x, y, w, h = cv2.boundingRect(roi.astype(np.uint8))
    x = max(0, x - 8)
    y = max(0, y - 8)
    h = min(a.mask.shape[0] - y, h + 16) // 8 * 8
    w = min(a.mask.shape[1] - x, w + 16) // 8 * 8
    if min(h, w) < 24:
        return None
    area = np.s_[y : y + h, x : x + w]
    kk = k.copy()
    kk[0, 2] -= x
    kk[1, 2] -= y

    def im(v, train):
        depth = v.depth[area].copy()
        if train:
            depth[v.held[area]] = 0

        def tensor(arr):
            return o3d.t.geometry.Image(
                o3d.core.Tensor(np.ascontiguousarray(arr), device=device)
            )

        return o3d.t.geometry.RGBDImage(tensor(v.rgb[area]), tensor(depth))

    od = o3d.t.pipelines.odometry
    guess = np.eye(4)
    guess[:3, 3] = b.median - a.median
    try:
        result = od.rgbd_odometry_multi_scale(
            im(a, True),
            im(b, False),
            o3d.core.Tensor(kk),
            o3d.core.Tensor(guess),
            1000.0,
            4.5,
            [od.OdometryConvergenceCriteria(n) for n in (10, 6, 4)],
            od.Method.Hybrid,
            od.OdometryLossParams(0.07, 0.025, 0.10),
        )
    except RuntimeError as e:
        if "singular" in str(e).lower():
            return None
        raise
    p = result.transformation.cpu().numpy()
    if not np.isfinite(p).all() or abs(np.linalg.det(p[:3, :3]) - 1) > 0.001:
        return None
    return p


def hold(v, k):
    y, x = np.nonzero(v.held)
    if len(x) > 1000:
        idx = np.linspace(0, len(x) - 1, 1000, dtype=int)
        x, y = x[idx], y[idx]
    xyz = (
        (np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T)
        * v.depth[y, x, None]
        * 0.001
    )
    return xyz, v.rgb[y, x], (x // 12) + (y // 12) * ((v.mask.shape[1] + 11) // 12)


def evidence(p, points, v, k):
    xyz, colors, cells = points
    pred = apply(p, xyz)
    img = pred @ k.T
    x, y = np.rint(img[:, :2] / np.maximum(img[:, 2:], 1.0e-8)).astype(int).T
    h, w = v.mask.shape
    valid = (pred[:, 2] > 0.08) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    good = (
        valid
        & v.mask[y, x]
        & (abs(v.depth[y, x].astype(float) * 0.001 - pred[:, 2]) <= 0.012)
        & (np.abs(colors.astype(int) - v.rgb[y, x]).max(axis=1) <= 45)
    )
    return (
        float(good.mean()) if len(good) else 0.0,
        int(good.sum()),
        len(np.unique(cells[good])),
    )


def edge(a, b, k, device):
    left, right = hold(a, k), hold(b, k)
    if min(len(left[0]), len(right[0])) < 24:
        return None, dict(reason="held_ranges")
    p = optim(a, b, k, device)
    rev = optim(b, a, k, device)
    if p is None or rev is None:
        return None, dict(reason="no_fit")
    q = np.linalg.inv(rev)
    deg = rotation_distance(p, q)
    mm = float(1000 * np.linalg.norm(apply(p, a.median) - apply(q, a.median)))
    rec = dict(deg=deg, mm=mm)
    if deg > 5 or mm > 8:
        return None, dict(rec, reason="nonreciprocal")

    def support(m):
        return [evidence(m, left, b, k), evidence(np.linalg.inv(m), right, a, k)]

    sr = support(p)
    rec["support"] = sr
    if any(share < 0.60 or count < 24 or cells < 4 for share, count, cells in sr):
        return None, dict(rec, reason="physical_holdout")
    quality = float(np.mean([s[0] for s in sr]))
    rivals = []
    for axis in np.eye(3):
        for sign in (1, -1):
            rot = cv2.Rodrigues(axis * sign * math.radians(10))[0]
            local = np.eye(4)
            local[:3, :3] = rot
            local[:3, 3] = a.median - rot @ a.median
            rivals.append(float(np.mean([x[0] for x in support(p @ local)])))
    margin = quality - max(rivals)
    rec.update(margin=margin, reason="supported")
    return (p, margin >= 0.025), rec


def trace(z, target, poses, prior, device):
    k = np.array(json.loads(z.read("camera.json"))["intrinsics"], float)

    @lru_cache(maxsize=6)
    def get(i):
        return prepare(
            cv2.cvtColor(ev.decode(z, f"rgb/{i:06d}.jpg", 1), cv2.COLOR_BGR2RGB),
            ev.decode(z, f"depth/{i:06d}.png", -1),
            ev.decode(z, f"seg/{i:06d}.png", -1) == target,
            k,
        )

    events = {a: [] for a in ARMS}
    saved = {a: None for a in ARMS}
    latest = first = None
    public = {e["frame"]: e for e in prior}
    for i, pose in enumerate(poses):
        if pose is not None:
            latest = (i, np.array(pose), 0)
            if first is None:
                first = latest
            continue
        old = public[i]
        edges = {}
        for a in ARMS:
            row = dict(frame=i, result="abstain", attempts=[])
            if old["result"] == "supplement":
                row.update(result="supplement", pose=old["pose"], prior_flow=True)
                saved[a] = (i, np.array(old["pose"]), 0)
            elif latest is not None and get(i) is not None:
                seen = set()
                for node in sorted(
                    [n for n in (saved[a], latest, first) if n is not None],
                    key=lambda n: -n[0],
                ):
                    j, p, hops = node
                    if j in seen or hops >= 6 or get(j) is None:
                        continue
                    seen.add(j)
                    if j not in edges:
                        edges[j] = edge(get(j), get(i), k, device)
                    sol, rec = edges[j]
                    row["attempts"].append(dict(source=j, **rec))
                    if sol is not None and (a == "supported" or sol[1]):
                        out = sol[0] @ p
                        saved[a] = (i, out, hops + 1)
                        row.update(
                            result="supplement",
                            source=j,
                            hops=hops + 1,
                            pose=out.tolist(),
                        )
                        break
            events[a].append(row)
    return events


def smoke(device):
    rng = np.random.default_rng(51)
    rgb = rng.integers(0, 255, (104, 120, 3), dtype=np.uint8)
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0)
    depth = np.full(rgb.shape[:2], 600, np.uint16)
    mask = np.zeros_like(depth, bool)
    mask[12:-12, 16:-16] = True
    k = np.array([[160.0, 0, 59.5], [0, 160.0, 51.5], [0, 0, 1.0]])
    dx = 3
    shift = lambda arr: np.roll(arr, dx, axis=1)
    a = prepare(rgb, depth, mask, k)
    b = prepare(shift(rgb), shift(depth), shift(mask), k)
    pose = optim(a, b, k, device)
    found, rec = edge(a, b, k, device)
    if (
        pose is None
        or found is None
        or not np.allclose(pose[:3, 3], [dx * 0.6 / 160, 0, 0], atol=0.006)
    ):
        raise ValueError(f"invalid calibration or transformation {pose} {rec}")
    print(str(device), "synthetic translation (m)", pose[:3, 3].tolist(), flush=True)
    # A featureless circular plane supplies no measurable rotation about its normal.
    yy, xx = np.indices(mask.shape)
    disc = (xx - 59.5) ** 2 + (yy - 51.5) ** 2 < 30**2
    blank = np.full_like(rgb, 120)
    symmetric = prepare(blank, depth, disc, k)
    uniform, reason = edge(symmetric, symmetric, k, device)
    if uniform is not None and uniform[1]:
        raise ValueError(
            f"unobservable axial rotation passed the rotation challenge: {reason}"
        )
    print(
        str(device),
        "uniform-disc challenge",
        reason.get("reason"),
        reason.get("margin"),
        flush=True,
    )


def run(cache):
    device = o3d.core.Device("CUDA:0")
    smoke(device)
    cv2.setNumThreads(1)
    for g in ("transfer", "grasped", "remaining"):
        path = ev.PC / "flow-gap-depth/measured" / f"{g}-decisions.json.gz"
        prev = {
            r["stream"]: r
            for r in json.loads(gzip.decompress(path.read_bytes()))["tracks"]
        }
        records = {a: [] for a in ARMS}
        with ExitStack() as stack:
            for n, f, file, d, _, _, sha in ev.enrollment(cache, g, stack):
                packet = cache / f / "inputs" / file
                if (
                    ev.digest(packet) != d["archive_sha256"]
                    or prev[n]["baseline"] != sha
                ):
                    raise ValueError("different input")
                with ZipFile(packet) as z:
                    events = (
                        trace(
                            z,
                            int(n.split("/")[-1].split(".")[0]),
                            d["poses"],
                            prev[n]["events"],
                            device,
                        )
                        if None in d["poses"]
                        else {a: [] for a in ARMS}
                    )
                for a in ARMS:
                    records[a].append(
                        dict(
                            stream=n,
                            baseline=sha,
                            archive_sha256=d["archive_sha256"],
                            events=events[a],
                        )
                    )
        for a in ARMS:
            dest = ROOT / a
            dest.mkdir(parents=True, exist_ok=True)
            (dest / f"{g}-decisions.json.gz").write_bytes(
                gzip.compress(
                    json.dumps(
                        dict(
                            source_sha256=ev.digest(Path(__file__)),
                            prior_sha256=ev.digest(path),
                            open3d=o3d.__version__,
                            device=str(device),
                            tracks=records[a],
                        ),
                        allow_nan=False,
                    ).encode(),
                    mtime=0,
                )
            )
        print(g, len(records[ARMS[0]]), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke(o3d.core.Device(sys.argv[2]))
    elif sys.argv[1] == "collect":
        run(Path(sys.argv[2]))
    elif sys.argv[1] == "score":
        for a in ARMS:
            ev.OUT = ROOT / a
            for g in ("transfer", "grasped", "remaining"):
                ev.score(Path(sys.argv[2]), g)
    else:
        raise ValueError("unknown stage")
