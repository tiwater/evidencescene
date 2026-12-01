"""Follow visible foreground pixels in normalized RGB crops and retain their sensor ranges."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def crop(gray, mask):
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 3:
        return None
    factor = 144 / max(w, h)
    origin = np.array([95.5, 95.5]) - factor * np.array(
        [x + (w - 1) / 2, y + (h - 1) / 2]
    )
    affine = np.column_stack((np.eye(2) * factor, origin))
    tile = cv2.warpAffine(gray, affine, (192, 192))
    support = cv2.warpAffine(mask, affine, (192, 192), flags=cv2.INTER_NEAREST)
    return tile, support, origin, factor


def seed(tile, mask):
    valid = cv2.erode(mask, np.ones((3, 3), np.uint8))
    corners = cv2.goodFeaturesToTrack(tile, 140, 0.002, 3, mask=valid, blockSize=5)
    return np.empty((0, 2), np.float32) if corners is None else corners[:, 0]


def link(previous, current, p):
    if not len(p):
        return np.zeros(0, bool), p
    opts = dict(
        winSize=(15, 15),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
    )
    q, ok, _ = cv2.calcOpticalFlowPyrLK(previous[0], current[0], p, None, **opts)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(current[0], previous[0], q, None, **opts)
    keep = ok.ravel().astype(bool) & rev.ravel().astype(bool)
    keep &= np.linalg.norm(back - p, axis=1) < 1.25
    ix, iy = np.rint(q).astype(int).T
    keep &= (ix >= 0) & (iy >= 0) & (ix < 192) & (iy < 192)
    keep &= current[1][iy.clip(0, 191), ix.clip(0, 191)] != 0
    return keep, q


def collect(source, targets):
    trace = {target: [] for target in targets}
    states = {}
    previous = {}
    with ZipFile(source) as z:
        camera = json.loads(z.read("camera.json"))
        for i in range(camera["frames"]):

            def decode(name, ext):
                return cv2.imdecode(
                    np.frombuffer(z.read(f"{name}/{i:06d}.{ext}"), np.uint8), -1
                )

            gray = cv2.cvtColor(decode("rgb", "jpg"), cv2.COLOR_BGR2GRAY)
            seg = decode("seg", "png")
            depth = decode("depth", "png")
            for target in targets:
                view = crop(gray, np.uint8(seg == target))
                if view is None:
                    states.pop(target, None)
                    previous.pop(target, None)
                    continue
                old = states.get(target, [])
                result = []
                if old:
                    xy = np.asarray([v[2] for v in old], dtype=np.float32)
                    keep, new = link(previous[target], view, xy)
                    result = [
                        (anchor, idx, new[n])
                        for n, (anchor, idx, _) in enumerate(old)
                        if keep[n] and i - anchor <= 64
                    ]
                if i % 8 == 0:
                    result.extend(
                        (i, j, point) for j, point in enumerate(seed(*view[:2]))
                    )
                states[target] = result
                previous[target] = view
                items = []
                for start, idx, point in result:
                    uv = (point - view[2]) / view[3]
                    x, y = np.rint(uv).astype(int)
                    if 0 <= y < depth.shape[0] and 0 <= x < depth.shape[1]:
                        items.append(
                            [
                                start,
                                idx,
                                round(float(uv[0]), 3),
                                round(float(uv[1]), 3),
                                int(depth[y, x]),
                            ]
                        )
                trace[target].append([i, items])
    return trace


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    args.out.mkdir(exist_ok=True, parents=True)
    for clip in json.loads((args.data / "plan.json").read_bytes()):
        source = args.data / "inputs" / clip["filename"]
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        if not source.stem.endswith(sha):
            raise ValueError(source)
        result = collect(source, clip["objects"])
        output = args.out / (source.stem + ".json.gz")
        output.write_bytes(
            gzip.compress(
                json.dumps(
                    dict(source_sha256=sha, tracks=result), separators=(",", ":")
                ).encode(),
                compresslevel=2,
                mtime=0,
            )
        )
        print(clip["session"], clip["camera"], flush=True)
