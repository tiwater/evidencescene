"""Collect causal foreground image correspondences from a public RGB and segmentation archive."""
import argparse
from collections import deque
from functools import cached_property
import gzip
import hashlib
import json
import os
from types import SimpleNamespace
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from replay_dex_observations import decode


class Image:
    def __init__(self, rgb, mask):
        self.rgb, self.mask = rgb, mask
        self.gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        quality = cv2.cornerMinEigenVal(self.gray, 5)
        y, x = np.nonzero(mask & (quality > 1e-5))
        cells = (y//3)*((mask.shape[1]+2)//3) + x//3
        order = np.lexsort((-quality[y, x], cells))
        _, first = np.unique(cells[order], return_index=True)
        ix = order[first]
        self.pixels = np.column_stack((x[ix], y[ix])).astype(np.float32)


    @cached_property
    def crop(self):
        from evidencescene.tracking._context_rgbd_flow import crop
        cropped = crop(SimpleNamespace(color_rgb=self.rgb, mask=self.mask))
        if cropped is None:
            return None
        image, scale, origin = cropped
        return SimpleNamespace(image=image, scale=scale, origin=origin)


def flow_correspondences(source, dest, p, model):
    from evidencescene.tracking._exterior_range_flow import _dense_pair
    a, b = source.crop, dest.crop
    if a is None or b is None:
        return p, p, np.zeros(len(p), bool)
    flow = _dense_pair(a, b, model)
    def interpolate(f, xy):
        return cv2.remap(f, xy[:, :1].astype(np.float32), xy[:, 1:].astype(np.float32), cv2.INTER_LINEAR)[:, 0]
    u = p*a.scale + a.origin
    v = u + interpolate(flow[0], u)
    q = (v-b.origin)/b.scale
    back = (v + interpolate(flow[1], v) - a.origin)/a.scale
    valid = np.all((v >= 0) & (v < 223), axis=1)
    return q, back, valid


def match(source, dest, model, dense=False):
    if dense:
        y, x = np.nonzero(source.mask)
        p = np.column_stack((x, y)).astype(np.float32)
    else:
        p = source.pixels
    if not len(p):
        return []
    if model is None:
        params = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS, 30, .01))
        q, ok, _ = cv2.calcOpticalFlowPyrLK(source.gray, dest.gray, p, None, **params)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(dest.gray, source.gray, q, None, **params)
        q, back = q.reshape(-1, 2), back.reshape(-1, 2)
        tracking_valid = ok.ravel().astype(bool) & reverse.ravel().astype(bool)
    else:
        q, back, tracking_valid = flow_correspondences(source, dest, p, model)
    x, y = np.rint(q).astype(int).T
    h, w = dest.gray.shape
    valid = (x >= 0) & (y >= 0) & (x < w) & (y < h) & tracking_valid
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    px, py = p.astype(int).T
    closure = np.linalg.norm(back-p, axis=1)
    color = np.max(abs(source.rgb[py, px].astype(float) - dest.rgb[y, x]), axis=1)
    valid &= dest.mask[y, x] & (closure < 1.2) & (color < 45)
    selected = np.flatnonzero(valid)
    if dense:
        cells = (py//3)*((w+2)//3) + px//3
        order = selected[np.lexsort((color[selected], closure[selected], cells[selected]))]
        selected = order[np.unique(cells[order], return_index=True)[1]]
    return np.column_stack((p[selected], q[selected])).tolist()


def run(packet, target, gpu_flow=False, dense=False):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    digest = hashlib.sha256(packet.read_bytes()).hexdigest()
    if not packet.stem.endswith(digest):
        raise ValueError("input checksum mismatch")
    if dense and not gpu_flow:
        raise ValueError("dense sampling requires a dense flow field")
    model = None
    identity = dict(method="pyramidal_lucas_kanade")
    if gpu_flow:
        from evidencescene.tracking._context_rgbd_flow import load_model, WEIGHTS_SHA256
        model = load_model(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
        identity = dict(method="cuda_raft_small_target_crop", weights_sha256=WEIGHTS_SHA256, sampling="all_mask_pixels" if dense else "corners")
    recent, edges = deque(maxlen=16), []
    with ZipFile(packet) as inputs:
        info = json.loads(inputs.read("camera.json"))
        if target not in info["object_ids"]:
            raise ValueError("target absent")
        for i in range(info["frames"]):
            rgb = cv2.cvtColor(decode(inputs, f"rgb/{i:06d}.jpg", 1), cv2.COLOR_BGR2RGB)
            mask = decode(inputs, f"seg/{i:06d}.png", -1) == target
            current = Image(rgb, mask)
            for j, old in recent:
                if i-j in (1, 2, 4, 8, 16):
                    edges.append(dict(source=j, target=i, pixels=match(old, current, model, dense)))
            recent.append((i, current))
    return dict(matcher=identity, archive_sha256=digest, target=target, frames=info["frames"], edges=edges)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("target", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--gpu-flow", action="store_true")
    p.add_argument("--dense", action="store_true")
    args = p.parse_args()
    args.output.write_bytes(gzip.compress(json.dumps(run(args.packet, args.target, args.gpu_flow, args.dense)).encode(), mtime=0))
