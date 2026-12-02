"""Extract reciprocal dense RGB correspondences between a missing frame and earlier SDK views."""
import argparse
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from romatch import tiny_roma_v1_outdoor

SIDE = 192


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"unexpected weights: {path}")
    return torch.load(path, weights_only=True, map_location="cpu")


def load_model(cache):
    package = cache / "verlab_accelerated_features_main"
    import sys
    sys.path.insert(0, str(package))
    from modules.xfeat import XFeat
    xfeat = checked(cache / "checkpoints/xfeat.pt", "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b")
    tiny = checked(cache / "checkpoints/tiny_roma_v1_outdoor.pth", "3e2ac3481f754243eb3f5c8ea0358667561f1ce139c3edd03d7d21927ffba30c")
    return tiny_roma_v1_outdoor("cuda", weights=tiny, xfeat=XFeat(xfeat).net).eval()


def crop(packet, index, target):
    def read(name, ext):
        return cv2.imdecode(np.frombuffer(packet.read(f"{name}/{index:06d}.{ext}"), np.uint8), -1)
    mask = np.uint8(read("seg", "png") == target)
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 3 or mask.sum() < 16:
        return None
    depth = read("depth", "png")
    gray = cv2.cvtColor(read("rgb", "jpg"), cv2.COLOR_BGR2RGB)
    scale = SIDE / max(40., max(w, h) * 1.5)
    offset = (SIDE - 1) / 2 - scale * np.array([x + (w - 1) / 2, y + (h - 1) / 2])
    affine = np.c_[np.eye(2) * scale, offset]
    # Preserve target texture while removing unrelated background correspondences.
    # Encode observed distance to the silhouette and surface relief. Unknown depth
    # contributes neutral relief. Only actual sensor ranges are used for pose fitting.
    inside = mask > 0
    valid = inside & (depth > 0)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    extent = max(2., .15 * min(w, h))
    relief = np.zeros_like(distance)
    if valid.any():
        relief[valid] = np.clip((depth[valid].astype(float) - np.median(depth[valid])) / 35., -1., 1.)
    luminance = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    band = np.minimum(1., distance / extent)
    feature = np.where(inside, 64. + .45*luminance + 40.*band + 30.*relief, 16.)
    gray = cv2.cvtColor(np.uint8(feature.clip(0,255)), cv2.COLOR_GRAY2RGB)
    tile = cv2.warpAffine(gray, affine, (SIDE, SIDE))
    rgb = torch.from_numpy(tile).to("cuda").permute(2, 0, 1).float().div_(255.)
    yy, xx = np.nonzero(cv2.erode(mask, np.ones((3, 3), np.uint8)))
    if len(xx) < 12:
        return None
    pts = np.column_stack((xx, yy))
    return rgb, offset, scale, pts, mask, depth


def links(model, a, b):
    if a is None or b is None:
        return []
    # Evaluate forward and reverse on separate images in one inference batch.
    flows, cert = model.match(torch.stack([a[0], b[0]]), torch.stack([b[0], a[0]]))
    mapped = ((flows[..., 2:] + 1) * (SIDE / 2.) - 0.5).cpu().numpy()
    certainty = cert.cpu().numpy()
    uv = a[3]
    px = np.rint(uv * a[2] + a[1]).astype(int).clip(0, SIDE-1)
    dest = mapped[0, px[:,1], px[:,0]]
    q = np.rint(dest).astype(int).clip(0, SIDE-1)
    xy = (dest - b[1]) / b[2]
    h, w = b[4].shape
    x, y = np.rint(xy).astype(int).T
    keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0,w-1), y.clip(0,h-1)
    inside = cv2.erode(b[4], np.ones((3,3),np.uint8))
    keep &= inside[y, x] != 0
    cycle = np.linalg.norm(mapped[1, q[:, 1], q[:, 0]]-px, axis=1) / a[2]
    quality = np.minimum(certainty[0, px[:,1], px[:,0]], certainty[1, q[:,1], q[:,0]])
    valid = np.flatnonzero(keep & (cycle < 1.5) & (quality > .4))
    if not len(valid):
        return []
    valid = valid[np.argsort(-quality[valid], kind="stable")]
    _, idx = np.unique(uv[valid] // 3, axis=0, return_index=True)
    idx = valid[idx]
    return np.round(np.column_stack((uv[idx], a[5][uv[idx,1],uv[idx,0]], xy[idx],
                                     b[5][y[idx],x[idx]], quality[idx], cycle[idx])), 4).tolist()


def collect(data, sdk, output, hub):
    model = load_model(hub)
    cv2.setNumThreads(1)
    rows = json.loads((sdk/"summary.json").read_bytes())["rows"]
    indexed = {(r["subject"],r["session"],r["camera"],r["target"]):r for r in rows}
    with tarfile.open(sdk/"candidate-tracks.tar.gz") as raw:
        for clip in json.loads((data/"plan.json").read_bytes()):
            key = tuple(clip[k] for k in ("subject","session","camera"))
            source = data/"inputs"/clip["filename"]
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if not source.stem.endswith("-"+digest):
                raise ValueError(source)
            with ZipFile(source) as packet:
                for target in clip["objects"]:
                    row = indexed.pop((*key,target))
                    path = output/key[0]/key[1]/key[2]/f"{target}.json.gz"
                    packed = raw.extractfile("/".join(key)+f"/{target}.json.gz").read()
                    sha = hashlib.sha256(packed).hexdigest()
                    if sha != row["candidate"]["trajectory_sha256"]:
                        raise ValueError("trajectory checksum mismatch")
                    poses = json.loads(gzip.decompress(packed))["poses"]
                    if path.exists():
                        previous = json.loads(gzip.decompress(path.read_bytes()))
                        if previous["raw_sha256"] != sha or previous["packet_sha256"] != digest:
                            raise ValueError("stale dense links")
                        continue
                    view = lru_cache(maxsize=8)(lambda i: crop(packet, i, target))
                    result = []
                    published = []
                    for i, pose in enumerate(poses):
                        if pose is not None:
                            published.append(i)
                        elif published and published[0] == 0:
                            anchor = [published[-1], 0]
                            for delta in (4, 12):
                                candidates = [j for j in published if j <= published[-1]-delta]
                                if candidates:
                                    anchor.append(candidates[-1])
                            current = view(i)
                            result.append(dict(frame=i, views={j:links(model,view(j),current) for j in dict.fromkeys(anchor)}))
                    view.cache_clear()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".partial")
                    tmp.write_bytes(gzip.compress(json.dumps(dict(raw_sha256=sha,packet_sha256=digest,gaps=result),
                                                             separators=(",",":")).encode(),compresslevel=2,mtime=0))
                    tmp.replace(path)
            print(*key, flush=True)
    if indexed:
        raise ValueError("incomplete SDK roster")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data","sdk","output","hub"):
        parser.add_argument(field, type=Path)
    args=parser.parse_args()
    collect(args.data,args.sdk,args.output,args.hub)
