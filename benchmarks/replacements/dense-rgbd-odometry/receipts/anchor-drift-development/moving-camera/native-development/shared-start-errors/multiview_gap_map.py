"""Reconstruct current foreground keypoints in the published gauge using earlier issued views."""

from collections import defaultdict
from contextlib import ExitStack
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
from first_view_descriptors import agreement, apply, errors, fit
from shared_material_reach import consistent
from wide_baseline_gaps import match, view
import evaluate_descriptor_gaps as ev

ROOT = ev.PC / "multiview-gap-map"
ARMS = ("measured", "triangulated", "pooled")


def landmarks(obs, k):
    centers = np.array([v[2] for v in obs])
    rays = np.array([v[3] for v in obs])
    poses = np.array([v[4] for v in obs])
    pixels = np.array([v[1] for v in obs])
    indices = np.array([v[0] for v in obs])
    distances = np.array([v[5] for v in obs])
    # Each ray has unit norm and points from its source camera into the scene.
    depths = distances * np.linalg.norm(
        np.column_stack((pixels, np.ones(len(obs)))) @ np.linalg.inv(k).T, axis=1
    )
    wide = np.abs(indices[:, None] - indices) >= 3

    def support(points):
        xyz = np.einsum("sij,pj->psi", poses[:, :3, :3], points) + poses[None, :, :3, 3]
        img = xyz @ k.T
        return (
            (xyz[:, :, 2] > 0.08)
            & (xyz[:, :, 2] < 4.5)
            & (
                np.linalg.norm(
                    img[:, :, :2] / np.maximum(img[:, :, 2:], 1.0e-8) - pixels[None],
                    axis=2,
                )
                <= 1.5
            )
        )

    cos = np.clip(rays @ rays.T, -1, 1)
    parallax = cos <= np.cos(np.radians(2.0))
    valid = np.flatnonzero(depths > 0)
    measured = triangulated = None
    if len(valid):
        pts = centers[valid] + rays[valid] * depths[valid, None]
        ok = support(pts) & wide[valid]
        metric = np.linalg.norm(
            pts[:, None] - (centers + rays * depths[:, None])[None], axis=2
        )
        ok &= parallax[valid] | ((depths > 0) & (metric <= 0.010))
        votes = ok.sum(axis=1)
        if votes.max() > 0:
            measured = pts[votes.argmax()]
    if len(obs) >= 3:
        i, j = np.where(np.triu(wide & parallax, 1))
        if len(i):
            delta = centers[j] - centers[i]
            dot = cos[i, j]
            denom = np.maximum(1 - dot**2, 1.0e-10)
            u = np.sum(rays[i] * delta, axis=1)
            v = np.sum(rays[j] * delta, axis=1)
            a = (u - dot * v) / denom
            b = (dot * u - v) / denom
            pts = 0.5 * (
                centers[i] + rays[i] * a[:, None] + centers[j] + rays[j] * b[:, None]
            )
            ok = support(pts)
            index = np.arange(len(pts))
            votes = ok.sum(axis=1)
            valid = (a > 0) & (b > 0) & ok[index, i] & ok[index, j] & (votes >= 3)
            if valid.any():
                order = np.lexsort((dot, -votes))
                triangulated = pts[next(n for n in order if valid[n])]
    return measured, triangulated


def validate(xyz, uv, z, k):
    stats = dict(landmarks=len(xyz))
    if len(xyz) < 16:
        return None, stats
    xyz, uv = np.array(xyz), np.array(uv)
    cells = np.floor(uv / 6).astype(int)
    fold = cells.sum(axis=1) % 2
    fits = []
    med = []
    for n in (0, 1):
        ids = fold == n
        if (
            ids.sum() < 8
            or len(np.unique(cells[ids], axis=0)) < 4
            or np.linalg.eigvalsh(np.cov(uv[ids].T))[0] < 9
        ):
            return None, dict(stats, rejection="spread")
        cv2.setRNGSeed(0)
        pose = fit(xyz[ids], uv[ids], k)
        if pose is None:
            return None, dict(stats, rejection="fit")
        e = errors(pose, xyz[~ids], uv[~ids], k)
        m = float(np.median(e))
        if m > 1.5 or np.mean(e <= 2) < 0.75:
            return None, dict(stats, rejection="held_image")
        fits.append(pose)
        med.append(m)
    if not agreement(*fits, xyz.mean(axis=0)):
        return None, dict(stats, rejection="fold_disagreement")
    pose = fits[np.argmin(med)]
    z = np.array(z)
    ids = z > 0
    if (
        ids.sum() >= 8
        and np.mean(abs(apply(pose, xyz[ids])[:, 2] - z[ids]) <= 0.020) < 0.6
    ):
        return None, dict(stats, rejection="current_range")
    return pose, dict(stats, held_median_px=med, current_ranges=int(ids.sum()))


def trace(packet, target, poses, model):
    k = np.array(json.loads(packet.read("camera.json"))["intrinsics"], float)
    ki = np.linalg.inv(k)

    @lru_cache(maxsize=10)
    def frame(i):
        return view(packet, i, target)

    issued = []
    events = {a: [] for a in ARMS}
    for i, p in enumerate(poses):
        if p is not None:
            issued.append(i)
            continue
        sources = []
        links = defaultdict(list)
        current = frame(i)
        size = 0
        if issued and current is not None:
            ids = [
                next((n for n in reversed(issued) if n <= issued[-1] - lag), None)
                for lag in (0, 1, 2, 4, 8, 16, 32)
            ]
            for n in dict.fromkeys(ids + [issued[0]]):
                if n is None or (source := frame(n)) is None:
                    continue
                u, s = match(model, current, source)
                z = consistent(source.depth, source.mask, s)
                pose = np.array(poses[n])
                center = -pose[:3, :3].T @ pose[:3, 3]
                rays = (np.column_stack((s, np.ones(len(s)))) @ ki.T) @ pose[:3, :3]
                rays /= np.linalg.norm(rays, axis=1, keepdims=True)
                seen = set()
                sources.append(n)
                for xy, uv, ray, depth in zip(u, s, rays, z, strict=True):
                    key = tuple(xy)
                    if key not in seen:
                        links[key].append((n, uv, center, ray, pose, depth))
                        seen.add(key)
                size += len(u)
        data = {a: [] for a in ARMS}
        for xy, obs in links.items():
            if len(obs) < 2:
                continue
            m, t = landmarks(obs, k)
            for arm, world in zip(ARMS, (m, t, m if m is not None else t), strict=True):
                if world is not None:
                    data[arm].append((xy, world))
        for arm in ARMS:
            coords = [v[0] for v in data[arm]]
            xyz = [v[1] for v in data[arm]]
            z = (
                consistent(current.depth, current.mask, np.array(coords))
                if coords
                else []
            )
            found, stats = validate(xyz, coords, z, k)
            row = dict(
                frame=i,
                result="abstain",
                sources=sources,
                matches=size,
                multiview_keys=sum(len(v) > 1 for v in links.values()),
                **stats,
            )
            if found is not None:
                row.update(result="supplement", pose=found.tolist())
            events[arm].append(row)
    return events


def collect(cache, weights):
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
                packet = cache / folder / "inputs" / filename
                if ev.digest(packet) != d["archive_sha256"]:
                    raise ValueError("different registered image archive")
                with ZipFile(packet) as z:
                    events = (
                        trace(
                            z, int(name.split("/")[-1].split(".")[0]), d["poses"], model
                        )
                        if None in d["poses"]
                        else {a: [] for a in ARMS}
                    )
                for arm in ARMS:
                    records[arm].append(
                        dict(
                            stream=name,
                            baseline=sha,
                            archive_sha256=d["archive_sha256"],
                            events=events[arm],
                        )
                    )
        for arm in ARMS:
            dest = ROOT / arm
            dest.mkdir(parents=True, exist_ok=True)
            (dest / f"{group}-decisions.json.gz").write_bytes(
                gzip.compress(
                    json.dumps(
                        dict(
                            checkpoint=lock,
                            source_sha256=ev.digest(Path(__file__)),
                            tracks=records[arm],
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
        collect(cache, Path(sys.argv[3]))
    elif sys.argv[1] == "score":
        for a in ARMS:
            ev.OUT = ROOT / a
            for g in ("transfer", "grasped", "remaining"):
                ev.score(cache, g)
    else:
        raise ValueError("unknown stage")
