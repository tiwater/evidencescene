"""Attempt one measured pose on gaps using learned foreground assignments to issued views."""
import argparse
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
from lightglue import ALIKED, LightGlue
from lightglue.utils import numpy_image_to_torch
from two_ended_range_pose import fit
from shared_material_reach import consistent, fit_motion
from first_view_descriptors import agreement
import evaluate_descriptor_gaps as evaluation

OUT = evaluation.PC / "learned-gap-matching"
WEIGHTS = {
    "aliked-n16.pth": "5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2",
    "aliked_lightglue_v0-1_arxiv.pth": "d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503",
}


def extract(packet, i, target, extractor):
    mask = evaluation.decode(packet, f"seg/{i:06d}.png", -1) == target
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if min(w, h) < 4:
        return None
    depth = evaluation.decode(packet, f"depth/{i:06d}.png", -1)
    rgb = cv2.cvtColor(evaluation.decode(packet, f"rgb/{i:06d}.jpg", 1), cv2.COLOR_BGR2RGB)
    scale = 256 / (max(w, h) + 20)
    offset = 127.5 - scale * np.array([x + (w-1)/2, y + (h-1)/2])
    crop = cv2.warpAffine(rgb, np.column_stack((np.eye(2)*scale, offset)), (256, 256))
    data = extractor.extract(numpy_image_to_torch(crop).cuda(), resize=None)
    pixels = (data["keypoints"][0].cpu().numpy() - offset) / scale
    xx, yy = np.rint(pixels).astype(int).T
    inside = (xx >= 0) & (xx < mask.shape[1]) & (yy >= 0) & (yy < mask.shape[0])
    valid = np.flatnonzero(inside)
    valid = valid[mask[yy[valid], xx[valid]]]
    if len(valid) < 12:
        return None
    keep = torch.from_numpy(valid).to(data["keypoints"].device)
    features = {k: data[k].index_select(1, keep) for k in ("keypoints", "descriptors")}
    features["image_size"] = data["image_size"]
    px = pixels[valid]
    return features, px, consistent(depth, mask, px)


def proposal(source, current, matcher, k):
    ids = matcher({"image0": source[0], "image1": current[0]})["matches"][0].cpu().numpy()
    a, b = ids.T
    p, q = source[1][a], current[1][b]
    sd, td = source[2][a], current[2][b]
    cv2.setRNGSeed(0)
    rigid, detail = fit(np.column_stack((p, q, sd*1000, td*1000)), k)
    evidence = dict(matches=len(ids), rigid=detail)
    if rigid is None:
        return None, evidence
    pose, center = rigid
    cv2.setRNGSeed(0)
    bearings, reasons = fit_motion(p, q, sd, td, k)
    evidence["bearings"] = reasons
    if bearings is None or not agreement(pose, bearings, center):
        return None, evidence
    return (pose, min(v["fraction"] for v in detail["validations"])), evidence


def trace(packet, target, poses, extractor, matcher):
    info = json.loads(packet.read("camera.json"))
    if target not in info["object_ids"] or info["frames"] != len(poses):
        raise ValueError("public enrollment differs")
    k = np.array(info["intrinsics"], float)

    @lru_cache(maxsize=4)
    def view(i):
        return extract(packet, i, target, extractor)

    events = []
    last = None
    for i, primary in enumerate(poses):
        if primary is not None:
            last = i
            continue
        entry = dict(frame=i, result="no_supported_view", attempts=[])
        events.append(entry)
        if last is None:
            continue
        current = view(i)
        if current is None:
            continue
        options = []
        for j in sorted({0, last}):
            if poses[j] is None:
                continue
            source = view(j)
            if source is None:
                continue
            candidate, evidence = proposal(source, current, matcher, k)
            entry["attempts"].append(dict(source=j, **evidence))
            if candidate is not None:
                pose, support = candidate
                options.append((support, j, pose @ poses[j]))
        if options:
            _, source, pose = max(options, key=lambda v: (v[0], v[1]))
            entry.update(result="supplement", source=source, pose=pose.tolist())
    return events


@torch.inference_mode()
def collect(cache):
    import inspect
    weights = Path(torch.hub.get_dir()) / "checkpoints"
    for name, sha in WEIGHTS.items():
        if evaluation.digest(weights / name) != sha:
            raise ValueError(f"changed checkpoint {name}")
    extractor = ALIKED(max_num_keypoints=1024).eval().cuda()
    matcher = LightGlue(features="aliked").eval().cuda()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    library = Path(inspect.getfile(LightGlue)).parent
    sources = {f.name: evaluation.digest(f) for f in [*library.glob("*.py"), Path(__file__),
               *(Path(inspect.getfile(obj)) for obj in (fit, fit_motion, agreement, evaluation.enrollment))]}
    for group in ("grasped", "remaining", "transfer"):
        records = []
        with ExitStack() as stack:
            for name, folder, filename, original, _, _, sha in evaluation.enrollment(cache, group, stack):
                packet = cache / folder / "inputs" / filename
                if evaluation.digest(packet) != original["archive_sha256"]:
                    raise ValueError("changed packet")
                with ZipFile(packet) as z:
                    events = trace(z, int(name.split("/")[-1].split(".")[0]), original["poses"], extractor, matcher)
                records.append(dict(stream=name, baseline=sha, archive_sha256=original["archive_sha256"], events=events))
        path = OUT / f"{group}-decisions.json.gz"
        path.write_bytes(gzip.compress(json.dumps(dict(weights=WEIGHTS, sources=sources, tracks=records),
                                                  allow_nan=False).encode(), mtime=0))
        print(group, len(records), "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.cache)
    else:
        evaluation.OUT = OUT
        for group in ("grasped", "remaining", "transfer"):
            evaluation.score(args.cache, group)
