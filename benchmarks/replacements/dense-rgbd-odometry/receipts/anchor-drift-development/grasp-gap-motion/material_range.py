"""Estimate current foreground ranges from earlier RGB-D views without SDK pose history."""

import argparse
import gzip
import json
from collections import deque
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from replay_bearings import COHORTS, HERE
from temporal_landmarks import indexed, pose_fit, project


def forecast(old, current, k):
    oldkeys, oldvalues = old
    keys, values = current
    common, a, b = np.intersect1d(
        oldkeys, keys, return_indices=True, assume_unique=True
    )
    usable = oldvalues[a, 2] > 0
    common, a, b = common[usable], a[usable], b[usable]
    if len(a) < 16:
        return None
    uv = values[b, :2]
    cells = np.floor(uv / 5).astype(int)
    _, chosen = np.unique(cells, axis=0, return_index=True)
    common, cells, uv = common[chosen], cells[chosen], uv[chosen]
    src = oldvalues[a[chosen]]
    rays = np.column_stack(
        ((src[:, :2] - k[:2, 2]) / k.diagonal()[:2], np.ones(len(src)))
    )
    xyz = rays * 0.001 * src[:, 2:]
    split = cells.sum(axis=1) % 2 == 0
    if min(split.sum(), (~split).sum()) < 6:
        return None
    predictions = []
    for use in (split, ~split):
        pose = pose_fit(xyz[use], uv[use], k)
        if pose is None:
            return None
        pixels, depth = project(xyz, pose, k)
        support = (
            (depth > 0.1) & (depth < 4.0) & (np.linalg.norm(pixels - uv, axis=1) <= 2.5)
        )
        if support[~use].mean() < 0.8:
            return None
        predictions.append((depth, support))
    (z0, ok0), (z1, ok1) = predictions
    ok = ok0 & ok1 & (abs(z0 - z1) < 0.02)
    if ok.sum() < 8 or ok.mean() < 0.7:
        return None
    return common[ok], uv[ok], 0.5 * (z0[ok] + z1[ok])


def consensus(history, current, k):
    estimates = []
    for lag in (1, 4, 8, 16, 32, 48, 64):
        if lag <= len(history):
            pred = forecast(history[-lag], current, k)
            if pred is not None:
                estimates.append((lag, pred))
    best = None
    for i, (lag1, (k1, uv, z1)) in enumerate(estimates):
        for lag2, (k2, _, z2) in estimates[i + 1 :]:
            if lag2 - lag1 < 4:
                continue
            _, a, b = np.intersect1d(k1, k2, return_indices=True, assume_unique=True)
            if len(a) < 8:
                continue
            good = abs(z1[a] - z2[b]) < 0.020
            if good.sum() < 8 or good.mean() < 0.8:
                continue
            rank = (good.sum(), lag2 - lag1)
            if best is None or rank > best[0]:
                j, t = a[good], b[good]
                best = (
                    rank,
                    (lag1, lag2),
                    np.column_stack((uv[j], 0.5 * (z1[j] + z2[t]))),
                )
    return (
        None
        if best is None
        else {"lags": best[1], "xyz_pixels_m": best[2].round(6).tolist()}
    )


def infer(cache, only=None):
    cv2.setNumThreads(1)
    output = []
    for cohort, folder in COHORTS.items():
        receipt = HERE.parent / "dex-development" / ("local-dex-pairs-e88bf9c" + cohort)
        cases = {
            (r["session"], r["camera"]): r["target"]
            for r in json.loads((receipt / "summary.json").read_bytes())["rows"]
            if r["grasped"]
        }
        for p in json.loads((cache / folder / "plan.json").read_bytes()):
            rec, cam, sub = p["session"], p["camera"], p["subject"]
            if sub not in ("20200709-subject-01", "20200813-subject-02"):
                raise ValueError("development input required")
            if only and only != f"{rec}/{cam}":
                continue
            obj = cases[rec, cam]
            packet = cache / folder / "inputs" / p["filename"]
            from hashlib import file_digest

            with packet.open("rb") as stream:
                sha = file_digest(stream, "sha256").hexdigest()
            with ZipFile(packet) as z:
                info = json.loads(z.read("camera.json"))
                k = np.array(info["intrinsics"])
            source = (
                cache
                / "consensus-bearing-dev/observations"
                / (packet.stem + ".json.gz")
            )
            obs = json.loads(gzip.decompress(source.read_bytes()))
            if obs["source_sha256"] != sha:
                raise ValueError("mismatched observation packet")
            measured = dict(obs["tracks"][str(obj)])
            cv2.setRNGSeed(0)
            history = deque(maxlen=64)
            frames = []
            for i in range(info["frames"]):
                current = indexed(measured.get(i, []))
                frames.append(consensus(history, current, k))
                history.append(current)
            output.append(
                dict(
                    subject=sub,
                    recording=rec,
                    camera=cam,
                    target=obj,
                    source_sha256=sha,
                    frames=frames,
                )
            )
    if len(output) != (1 if only else 48):
        raise ValueError("unexpected development roster")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--only", help="single opened recording/camera for diagnosis")
    print(
        json.dumps(
            infer(**vars(p.parse_args())), allow_nan=False, separators=(",", ":")
        )
    )
