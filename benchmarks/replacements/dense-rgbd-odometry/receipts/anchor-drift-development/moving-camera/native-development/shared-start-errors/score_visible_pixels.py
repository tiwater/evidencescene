"""Score already archived public pixel matches against rendered depth and projective motion."""
import argparse
from collections import defaultdict, deque
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np
import yaml

from visibility_paths import render, triangles
from replay_dex_observations import decode


def support(pixels, width):
    x, y = np.rint(pixels).astype(int).T
    held = (x//7 + 2*(y//7))%4 == 0
    cells = (y//3)*((width+2)//3) + x//3
    return [len(np.unique(cells[s])) for s in (~held, held)]


def measure(pairs, first, last, k):
    pose, depth, mask, model = first
    dest, z, current_mask, current_model = last
    data = np.asarray(pairs).reshape(-1, 4)
    src, match = data[:, :2], data[:, 2:]
    x, y = src.astype(int).T
    ref = model[y, x]
    valid = np.isfinite(ref)
    points = np.column_stack((src, np.ones(len(src)))) @ np.linalg.inv(k).T
    points *= np.where(valid, ref, 0)[:, None]
    motion = dest @ np.linalg.inv(pose)
    points = points @ motion[:3, :3].T + motion[:3, 3]
    image = points @ k.T
    uv = image[:, :2] / np.maximum(.001, image[:, 2:])
    u, v = np.rint(uv).astype(int).T
    h, w = z.shape
    valid &= (points[:, 2] > 0) & (u>=0) & (v>=0) & (u<w) & (v<h)
    u, v = u.clip(0,w-1), v.clip(0,h-1)
    visible = valid & current_mask[v,u] & (np.abs(points[:,2] - current_model[v,u]) <= .002)
    error = np.linalg.norm(uv-match, axis=1)
    good = visible & (error < 2)
    a = (depth[y,x] > 0) & (abs(.001*depth[y,x] - ref) < .012)
    # Test the depth the online matcher would actually read at its selected pixel.
    mx, my = np.rint(match).astype(int).T
    b = (z[my,mx] > 0) & (abs(.001*z[my,mx] - points[:,2]) < .012)
    result = {}
    for name, keep in (("public", np.ones(len(x), bool)), ("correct", good), ("source_depth", good & a),
                       ("target_depth", good & b), ("both_depth", good & a & b)):
        result[name] = dict(n=int(keep.sum()), cells=support(src[keep],w)+support(match[keep],w))
    result["truly_visible"] = int(visible.sum())
    return result


def score(cache, work, matches):
    lock = json.loads((work/"plan.json").read_bytes())
    data = cache/lock["folder"]
    packet = data/"inputs"/lock["original_packet"]
    tar = data/"data"/lock["subject"]/(lock["session"]+".tar")
    mesh = work.parent/"models"/lock["mesh"]/"textured_simple.obj"
    for p, key in ((packet,"original_sha256"),(tar,"source_sha256"),(mesh,"mesh_sha256")):
        with p.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != lock[key]:
                raise ValueError("unexpected inputs for scoring")
    raw = json.loads(gzip.decompress(matches.read_bytes()))
    if (raw["archive_sha256"],raw["target"]) != (lock["original_sha256"],lock["target"]):
        raise ValueError("different observation stream")
    incoming = defaultdict(dict)
    for edge in raw["edges"]:
        group = incoming[edge["target"]]
        if edge["source"] in group:
            raise ValueError("duplicate match packet")
        group[edge["source"]] = edge["pixels"]
    vertices, faces = triangles(mesh)
    recent, edges = deque(maxlen=16), []
    paths = {name:{0:[0]} for name in ("public","correct","source_depth","target_depth","both_depth")}
    with ZipFile(packet) as z, tarfile.open(tar) as labels:
        info = json.loads(z.read("camera.json"))
        k = np.asarray(info["intrinsics"])
        slot = yaml.safe_load(labels.extractfile("meta.yml"))["ycb_ids"].index(lock["target"])
        for i in range(info["frames"]):
            with np.load(io.BytesIO(labels.extractfile(f"{lock['camera']}/labels_{i:06d}.npz").read())) as lab:
                p = lab["pose_y"][slot]
            depth = decode(z,f"depth/{i:06d}.png",-1)
            mask = decode(z,f"seg/{i:06d}.png",-1) == lock["target"]
            model = render(vertices@p[:,:3].T + p[:,3], faces, k, *depth.shape)
            current = np.vstack((p,[0,0,0,1])), depth, mask, model
            if set(incoming[i]) != {j for j,_ in recent if i-j in (1,2,4,8,16)}:
                raise ValueError("missing or unexpected directional edges")
            for j, old in recent:
                if j not in incoming[i]:
                    continue
                scores = measure(incoming[i][j], old, current, k)
                for key, reachable in paths.items():
                    if min(scores[key]["cells"]) >= 12 and j in reachable:
                        path = reachable[j] + [i]
                        if i not in reachable or len(path) < len(reachable[i]):
                            reachable[i] = path
                edges.append(dict(source=j,target=i,**scores))
            recent.append((i,current))
    return dict(matches_sha256=hashlib.sha256(matches.read_bytes()).hexdigest(), edges=edges, paths=paths)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("cache","work","matches"):
        p.add_argument(a, type=Path)
    print(json.dumps(score(**vars(p.parse_args())),allow_nan=False))
