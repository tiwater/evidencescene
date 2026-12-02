"""Trace current rays through adjacent images to independently supported earlier depths."""

from contextlib import ExitStack
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from evidencescene.tracking._context_rgbd_flow import crop, load_model, WEIGHTS_SHA256
from evidencescene.tracking._exterior_range_flow import _dense_pair, _sample
from evidencescene.tracking._reciprocal_foreground_pose import ForegroundCrop
import evaluate_descriptor_gaps as ev
from first_view_descriptors import apply
from multiview_gap_map import validate
from shared_material_reach import consistent

ROOT = ev.PC / "temporal-gap-landmarks"
ARMS = ("foreground", "contact")


def trace(packet, target, poses, model):
    k = np.array(json.loads(packet.read("camera.json"))["intrinsics"], float)
    ki = np.linalg.inv(k)

    @lru_cache(maxsize=26)
    def frame(i):
        rgb = cv2.cvtColor(ev.decode(packet, f"rgb/{i:06d}.jpg", 1), cv2.COLOR_BGR2RGB)
        depth = ev.decode(packet, f"depth/{i:06d}.png", -1)
        mask = ev.decode(packet, f"seg/{i:06d}.png", -1) == target
        inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        outer = (
            cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) <= 12
        ) & ~mask
        v = SimpleNamespace(
            color_rgb=rgb, depth_mm=depth, mask=mask, inner=inner, outer=outer
        )
        region = crop(v)
        v.crop = ForegroundCrop(*region) if region is not None else None
        return v

    @lru_cache(maxsize=24)
    def flow(i):
        left, right = frame(i).crop, frame(i - 1).crop
        return _dense_pair(left, right, model)

    outputs = {arm: [] for arm in ARMS}
    for i, p in enumerate(poses):
        if p is not None:
            continue
        cur = frame(i)
        records = {
            a: dict(frame=i, result="abstain", foreground=0, exterior=0) for a in ARMS
        }
        start = max(0, i - 24)
        if cur.crop is None or sum(p is not None for p in poses[start:i]) < 3:
            for arm in ARMS:
                outputs[arm].append(records[arm])
            continue
        h, w = cur.mask.shape
        y, x = np.nonzero((cur.inner | cur.outer)[::4, ::4])
        x = x * 4
        y = y * 4
        query = np.column_stack((x, y)).astype(np.float32)
        fg = cur.inner[y, x]
        size = len(x)
        uv = query.copy()
        alive = np.ones(size, bool)
        first_world = np.zeros((size, 3))
        first_camera = np.zeros((size, 3))
        sums = np.zeros((size, 3))
        counts = np.zeros(size, int)
        first_at = np.full(size, -1)
        last_at = np.full(size, -1)
        moving = np.zeros(size, bool)
        for j in range(i - 1, start - 1, -1):
            if not alive.any():
                break
            left, right = frame(j + 1), frame(j)
            if left.crop is None or right.crop is None:
                break
            f, b = flow(j + 1)
            pix = uv * left.crop.scale + left.crop.origin
            dest = pix + _sample(f, pix)
            prev = (dest - right.crop.origin) / right.crop.scale
            back = (dest + _sample(b, dest) - left.crop.origin) / left.crop.scale
            px, py = np.rint(prev).astype(int).T
            cx, cy = np.rint(uv).astype(int).T
            alive &= (
                ((pix >= 0) & (pix < 223) & (dest >= 0) & (dest < 223)).all(axis=1)
                & (px >= 0)
                & (px < w)
                & (py >= 0)
                & (py < h)
                & (np.linalg.norm(back - uv, axis=1) < 1.2)
            )
            px = px.clip(0, w - 1)
            py = py.clip(0, h - 1)
            cx = cx.clip(0, w - 1)
            cy = cy.clip(0, h - 1)
            alive &= np.where(fg, right.inner[py, px], right.outer[py, px])
            alive &= (
                np.max(
                    np.abs(
                        left.color_rgb[cy, cx].astype(int) - right.color_rgb[py, px]
                    ),
                    axis=1,
                )
                < 45
            )
            uv = prev
            if poses[j] is None or not alive.any():
                continue
            ids = np.flatnonzero(alive)
            z = np.where(
                fg[ids],
                consistent(right.depth_mm, right.mask, prev[ids]),
                consistent(right.depth_mm, ~right.mask, prev[ids]),
            )
            ids = ids[z > 0]
            z = z[z > 0]
            if not len(ids):
                continue
            obj = np.array(poses[j])
            cam = (np.column_stack((prev[ids], np.ones(len(ids)))) @ ki.T) * z[:, None]
            world = apply(np.linalg.inv(obj), cam)
            new = counts[ids] == 0
            first_world[ids[new]] = world[new]
            first_camera[ids[new]] = cam[new]
            first_at[ids[new]] = j
            projected = apply(obj, first_world[ids]) @ k.T
            valid = (
                (np.linalg.norm(first_world[ids] - world, axis=1) <= 0.008)
                & (projected[:, 2] > 0.08)
                & (
                    np.linalg.norm(
                        projected[:, :2] / np.maximum(projected[:, 2:], 1e-8)
                        - prev[ids],
                        axis=1,
                    )
                    <= 2
                )
            )
            ids = ids[valid]
            cam = cam[valid]
            world = world[valid]
            moving[ids] |= np.linalg.norm(cam - first_camera[ids], axis=1) >= 0.008
            sums[ids] += world
            counts[ids] += 1
            last_at[ids] = j
        reliable = (counts >= 3) & (first_at - last_at >= 3)
        interior = reliable & fg
        exterior = reliable & ~fg & moving
        for arm in ARMS:
            use = interior | (
                exterior if arm == "contact" and interior.sum() >= 8 else False
            )
            ids = np.flatnonzero(use)
            z = (
                np.where(
                    fg[ids],
                    consistent(cur.depth_mm, cur.mask, query[ids]),
                    consistent(cur.depth_mm, ~cur.mask, query[ids]),
                )
                if len(ids)
                else []
            )
            result, stats = validate(sums[ids] / counts[ids, None], query[ids], z, k)
            row = records[arm]
            row.update(
                foreground=int(interior.sum()), exterior=int(exterior.sum()), **stats
            )
            if result is not None:
                row.update(
                    result="supplement",
                    pose=result.tolist(),
                    oldest_support=int(last_at[ids].min()),
                    latest_support=int(first_at[ids].max()),
                )
            outputs[arm].append(row)
    return outputs


def run(cache, weights):
    if ev.digest(weights) != WEIGHTS_SHA256:
        raise ValueError("changed pretrained flow model")
    model = load_model(weights)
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
                            checkpoint=WEIGHTS_SHA256,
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
