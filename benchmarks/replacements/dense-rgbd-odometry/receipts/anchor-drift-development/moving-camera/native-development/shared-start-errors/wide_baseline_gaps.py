"""Recover gaps using wide-baseline foreground matches and independently measured views."""

from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import gzip
import inspect
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import kornia
from kornia.feature import LoFTR
import numpy as np
import torch
import evaluate_descriptor_gaps as ev
from first_view_descriptors import apply, estimate, agreement, rotation_distance
from shared_material_reach import consistent

ROOT = ev.PC / "wide-baseline-gaps"
ARMS = ("two-ended", "two-sources")


@dataclass
class View:
    image: torch.Tensor
    origin: np.ndarray
    scale: float
    mask: np.ndarray
    depth: np.ndarray


def view(packet, i, target):
    seg = ev.decode(packet, f"seg/{i:06d}.png", -1) == target
    x, y, w, h = cv2.boundingRect(seg.astype(np.uint8))
    if min(w, h) < 4:
        return None
    gray = ev.decode(packet, f"rgb/{i:06d}.jpg", cv2.IMREAD_GRAYSCALE)
    depth = ev.decode(packet, f"depth/{i:06d}.png", -1)
    scale = 320 / (max(w, h) * 1.35)
    origin = 159.5 - np.array([x + (w - 1) * 0.5, y + (h - 1) * 0.5]) * scale
    crop = cv2.warpAffine(
        gray, np.column_stack((np.eye(2) * scale, origin)), (320, 320)
    )
    return View(
        torch.from_numpy(crop).cuda().float()[None, None] / 255,
        origin,
        scale,
        cv2.erode(seg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool),
        depth,
    )


def inside(v, points):
    h, w = v.mask.shape
    x, y = np.rint(points).astype(int).T
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return ok & v.mask[y.clip(0, h - 1), x.clip(0, w - 1)]


def match(model, a, b):
    with torch.inference_mode():
        out = model(dict(image0=a.image, image1=b.image))
    p = (out["keypoints0"].cpu().numpy() - a.origin) / a.scale
    q = (out["keypoints1"].cpu().numpy() - b.origin) / b.scale
    keep = inside(a, p) & inside(b, q)
    return p[keep], q[keep]


def proposals(model, a, b, k, source_pose):
    p, q = match(model, a, b)
    row = dict(matches=len(p))
    if len(p) < 16:
        return row, None, None
    sd, td = consistent(a.depth, a.mask, p), consistent(b.depth, b.mask, q)
    cv2.setRNGSeed(0)
    f, fw = estimate(p, q, sd, p, k, np.eye(4))
    r, rv = estimate(q, p, td, p, k, np.eye(4))
    row.update(forward=f, reverse=r)
    if rv:
        rv["center"] = apply(rv["pose"], rv["center"])
        rv["pose"] = np.linalg.inv(rv["pose"])
    if (
        fw
        and rv
        and not all(agreement(fw["pose"], rv["pose"], a["center"]) for a in (fw, rv))
    ):
        row["conflict"] = True
        return row, None, None
    fits = [v for v in (fw, rv) if v is not None]
    if not fits:
        return row, None, None
    best = min(fits, key=lambda v: v["quality"])
    item = (
        best["pose"] @ source_pose,
        apply(np.linalg.inv(source_pose), best["center"]),
        best["quality"],
    )
    return row, item if len(fits) == 2 else None, item


def trace(packet, target, poses, model):
    k = np.array(json.loads(packet.read("camera.json"))["intrinsics"], float)

    @lru_cache(maxsize=6)
    def frame(i):
        return view(packet, i, target)

    last = []
    events = {a: [] for a in ARMS}
    for i, pose in enumerate(poses):
        if pose is not None:
            last.append(i)
            continue
        current = frame(i)
        opts = []
        edges = []
        direct = None
        joined = None
        if last and current is not None:
            j = last[-1]
            ids = [
                j,
                *[
                    next((t for t in reversed(last) if t <= j - lag), None)
                    for lag in (4, 16)
                ],
                last[0],
            ]
            for n in dict.fromkeys(ids):
                if n is None or (a := frame(n)) is None:
                    continue
                row, dual, one = proposals(model, a, current, k, np.asarray(poses[n]))
                edges.append(dict(source=n, **row))
                if dual is not None and direct is None:
                    direct = (dual[0], [n])
                if one is not None:
                    for earlier, prior in opts:
                        if abs(n - earlier) < 4:
                            continue
                        middle = (prior[1] + one[1]) * 0.5
                        if (
                            rotation_distance(prior[0], one[0]) <= 5
                            and np.linalg.norm(
                                apply(prior[0], middle) - apply(one[0], middle)
                            )
                            <= 0.01
                        ):
                            joined = (
                                min([prior, one], key=lambda t: t[2])[0],
                                [earlier, n],
                            )
                            break
                    opts.append((n, one))
                if direct is not None and joined is not None:
                    break
        for arm, v in zip(ARMS, (direct, joined), strict=True):
            row = dict(frame=i, result="abstain", edges=edges)
            if v is not None:
                row.update(result="supplement", pose=v[0].tolist(), sources=v[1])
            events[arm].append(row)
    return events


def collect(cache, weights):
    lock = json.loads((ev.PC / "transfer-three-trackers/scores.json").read_bytes())[
        "native_identity"
    ]["checkpoint_sha256"]
    if ev.digest(weights) != lock:
        raise ValueError("different LoFTR checkpoint")
    model = LoFTR(pretrained=None)
    model.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)["state_dict"],
        strict=True,
    )
    model = model.eval().cuda()
    cv2.setNumThreads(1)
    for group in ("transfer", "grasped", "remaining"):
        results = {k: [] for k in ARMS}
        with ExitStack() as stack:
            for name, folder, filename, d, _, _, sha in ev.enrollment(
                cache, group, stack
            ):
                packet = cache / folder / "inputs" / filename
                if ev.digest(packet) != d["archive_sha256"]:
                    raise ValueError("wrong input")
                with ZipFile(packet) as z:
                    rows = (
                        trace(
                            z, int(name.split("/")[-1].split(".")[0]), d["poses"], model
                        )
                        if None in d["poses"]
                        else {k: [] for k in ARMS}
                    )
                for k in ARMS:
                    results[k].append(
                        dict(
                            stream=name,
                            baseline=sha,
                            archive_sha256=d["archive_sha256"],
                            events=rows[k],
                        )
                    )
        for k in ARMS:
            folder = ROOT / k
            folder.mkdir(parents=True, exist_ok=True)
            sources = {
                p.name: ev.digest(p)
                for p in [
                    Path(__file__),
                    *(Path(inspect.getfile(f)) for f in (estimate, consistent, LoFTR)),
                ]
            }
            doc = dict(
                arm=k,
                checkpoint_sha256=lock,
                kornia=kornia.__version__,
                sources=sources,
                tracks=results[k],
            )
            (folder / f"{group}-decisions.json.gz").write_bytes(
                gzip.compress(json.dumps(doc, allow_nan=False).encode(), mtime=0)
            )
        print(group, len(results[ARMS[0]]), flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    cache = Path(sys.argv[2])
    if stage == "collect":
        collect(cache, Path(sys.argv[3]))
    elif stage == "score":
        for arm in ARMS:
            ev.OUT = ROOT / arm
            for group in ("transfer", "grasped", "remaining"):
                ev.score(cache, group)
    else:
        raise ValueError("unknown stage")
