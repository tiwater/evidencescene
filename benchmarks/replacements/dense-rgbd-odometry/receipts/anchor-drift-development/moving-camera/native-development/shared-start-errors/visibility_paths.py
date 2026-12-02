"""Measure possible intermediate material links using only an opened recording's annotated mesh."""
import argparse
from collections import deque
import hashlib
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from changed_dex_errors import DEV
from prepare import render, triangles
from replay_dex_observations import decode
from suite_common import sample_mesh_surface_points


def material_view(vertices, faces, samples, rgb, depth, mask, k, pose):
    h, w = depth.shape
    to_camera = lambda p: p @ pose[:, :3].T + pose[:, 3]
    rendered = render(to_camera(vertices), faces, k, h, w)
    points = to_camera(samples)
    uvw = points @ k.T
    x, y = np.rint(uvw[:, :2] / uvw[:, 2:]).astype(int).T
    inside = (points[:, 2] > .01) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    visible = inside & mask[y, x] & (np.abs(rendered[y, x] - points[:, 2]) <= .002)
    native = visible & (depth[y, x] > 0) & (np.abs(.001*depth[y, x] - points[:, 2]) < .012)
    return dict(image=visible, range=native, rgb=rgb[y, x].astype(np.int16),
                cells=y//3*((w+2)//3) + x//3, held=(x//7 + 2*(y//7))%4 == 0)


def counts(view, common):
    return [len(np.unique(view["cells"][common & mask])) for mask in (~view["held"], view["held"])]


def run(cache, work):
    lock = json.loads((work / "plan.json").read_bytes())
    data = cache / lock["folder"]
    packet = data / "inputs" / lock["original_packet"]
    tar = data / "data" / lock["subject"] / (lock["session"] + ".tar")
    mesh = work.parent / "models" / lock["mesh"] / "textured_simple.obj"
    for p, key in ((packet, "original_sha256"), (tar, "source_sha256"), (mesh, "mesh_sha256")):
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != lock[key]:
                raise ValueError("different diagnostic input")
    vertices, faces = triangles(mesh)
    samples = sample_mesh_surface_points(mesh, num_samples=50_000, seed=17)
    recent = deque(maxlen=16)
    reachable = {key: {0: [0]} for key in ("image", "range")}
    edges, views = [], []
    with ZipFile(packet) as inputs, tarfile.open(tar) as refs:
        info = json.loads(inputs.read("camera.json"))
        k = np.asarray(info["intrinsics"])
        slot = yaml.safe_load(refs.extractfile("meta.yml"))["ycb_ids"].index(lock["target"])
        for i in range(info["frames"]):
            stem = f"{i:06d}"
            rgb = cv2.cvtColor(decode(inputs, f"rgb/{stem}.jpg", 1), cv2.COLOR_BGR2RGB)
            depth = decode(inputs, f"depth/{stem}.png", -1)
            mask = decode(inputs, f"seg/{stem}.png", -1) == lock["target"]
            with np.load(io.BytesIO(refs.extractfile(f"{lock['camera']}/labels_{stem}.npz").read())) as labels:
                pose = labels["pose_y"][slot]
            current = material_view(vertices, faces, samples, rgb, depth, mask, k, pose)
            views.append(dict(frame=i, **{name:int(current[name].sum()) for name in reachable}))
            for j, old in recent:
                if i - j not in (1, 2, 4, 8, 16):
                    continue
                same = np.max(abs(current["rgb"] - old["rgb"]), axis=1) < 45
                result = dict(source=j, target=i)
                for name, paths in reachable.items():
                    common = current[name] & old[name] & same
                    cells = counts(old, common) + counts(current, common)
                    result[name] = dict(matched_samples=int(common.sum()), cells=cells)
                    if min(cells) >= 12 and j in paths:
                        path = paths[j] + [i]
                        if i not in paths or len(path) < len(paths[i]):
                            paths[i] = path
                edges.append(result)
            recent.append((i, current))
    return dict(mesh_sha256=lock["mesh_sha256"], archive_sha256=lock["original_sha256"],
                annotation_sha256=lock["source_sha256"], views=views, edges=edges, paths=reachable)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "work"):
        p.add_argument(arg, type=Path)
    print(json.dumps(run(**vars(p.parse_args())), allow_nan=False))
