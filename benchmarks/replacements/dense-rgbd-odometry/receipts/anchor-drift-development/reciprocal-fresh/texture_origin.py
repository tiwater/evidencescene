"""Evaluate a directly observed stationary origin using two distinct textured foreground views."""

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from stationary_challenge import HERE, jobs
from evidencescene.tracking._reciprocal_foreground_pose import disagreement, metric_motion
from evidencescene.tracking._visible_surface import stable_background_regions
from cache_dex_s0 import digest
from changed_dex_errors import scoring_data, dex_frames, polar_so3
from replay_dex_observations import decode
from score_transfer import full_score


@dataclass
class View:
    index: int
    mask: np.ndarray
    depth_mm: np.ndarray
    color_rgb: np.ndarray
    gray: np.ndarray
    interior: np.ndarray

    @classmethod
    def read(cls, packet, index, target, decoded):
        stamp = f"{index:06d}"
        rgb = cv2.cvtColor(decode(packet, f"rgb/{stamp}.jpg", 1), cv2.COLOR_BGR2RGB)
        depth = decode(packet, f"depth/{stamp}.png", -1)
        mask = decode(packet, f"seg/{stamp}.png", -1) == target
        identity = hashlib.sha256(stamp.encode())
        for array in (rgb, depth, mask):
            identity.update(array)
        decoded.update(identity.digest())
        interior = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return cls(index, mask, depth, rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), interior)


def check(anchor, current, k):
    record = dict(source=anchor.index, target=current.index)
    corners = cv2.goodFeaturesToTrack(anchor.gray, maxCorners=256, qualityLevel=.01, minDistance=3, mask=anchor.interior)
    if corners is None or len(corners) < 12:
        return False, dict(record, stage="source_corners", corners=0 if corners is None else len(corners))
    opts = dict(winSize=(11, 11), maxLevel=0)
    destinations, status, _ = cv2.calcOpticalFlowPyrLK(anchor.gray, current.gray, corners, None, **opts)
    backward, reverse, _ = cv2.calcOpticalFlowPyrLK(current.gray, anchor.gray, destinations, None, **opts)
    p, q = corners[:, 0], destinations[:, 0]
    xy = np.rint(q).astype(int)
    height, width = anchor.mask.shape
    valid = status.ravel().astype(bool) & reverse.ravel().astype(bool) & (np.linalg.norm(backward[:, 0] - p, axis=1) < 1.2)
    valid &= (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    x, y = xy[:, 0].clip(0, width - 1), xy[:, 1].clip(0, height - 1)
    px, py = p.astype(int).T
    color_difference = np.abs(anchor.color_rgb[py, px].astype(int) - current.color_rgb[y, x]).max(axis=1)
    valid &= current.interior[y, x].astype(bool) & (color_difference < 45)
    source_depth = anchor.depth_mm[py[valid], px[valid]]
    current_depth = current.depth_mm[y[valid], x[valid]]
    record.update(corners=len(p), matched=int(valid.sum()), measured=[int(np.count_nonzero(d)) for d in (source_depth, current_depth)])
    if min(record["measured"]) < 12:
        return False, dict(record, stage="measured_corners")
    fit = metric_motion(k, p[valid], q[valid], source_depth, current_depth)
    if fit is None:
        return False, dict(record, stage="metric_folds")
    motion, center, support = fit
    angle, distance = disagreement(np.eye(4), motion, center)
    record.update(angle_deg=angle, distance_m=distance, support=support)
    if angle > 5 or distance > .010:
        return False, dict(record, stage="moving")
    stable = stable_background_regions(anchor, current, anchor.mask, current.mask)
    return stable >= 8, dict(record, stable_tiles=stable, stage="accepted" if stable >= 8 else "camera_motion")


def observe(packet, raw):
    poses = raw["poses"]
    checks, added = [], []
    if not poses or poses[0] is None or all(p is not None for p in poses):
        return dict(checks=checks, added=added, skipped="origin unavailable or no omissions")
    if digest(packet) != raw["archive_sha256"]:
        raise ValueError("packet changed")
    with ZipFile(packet) as archive:
        k = np.asarray(json.loads(archive.read("camera.json"))["intrinsics"], dtype=float)
        decoded = hashlib.sha256(k.tobytes())
        initial, second = None, None
        for i, ordinary in enumerate(poses):
            current = View.read(archive, i, raw["target"], decoded)
            if i == 0:
                initial = current
            if i < 4 or (second is not None and ordinary is not None):
                continue
            ok, proof = check(initial, current, k)
            checks.append(proof)
            if not ok:
                continue
            if second is None:
                second = current
                continue
            ok, other = check(second, current, k)
            checks.append(other)
            if ok:
                added.append(dict(frame=i, sources=[0, second.index]))
        if decoded.hexdigest() != raw["decoded_inputs_sha256"]:
            raise ValueError("decoded grids changed")
    return dict(checks=checks, added=added)


def run(cache, work, action):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    base = HERE / "reachable-sdk"
    index = {(r["group"], r["stream"]): r for r in json.loads((base / "verified.json").read_bytes())["rows"]}
    rows = []
    meshes = {}
    with tarfile.open(base / "trajectories.tar.gz") as archive:
        for group, name, spec, folder, _, _, _, packet, _ in jobs(cache):
            source = archive.extractfile(str(Path("trial") / group / name)).read()
            prior = index[group, str(name)]
            sha = hashlib.sha256(source).hexdigest()
            if sha != prior["sha256"]:
                raise ValueError("different SDK evidence")
            raw = json.loads(gzip.decompress(source))
            path = work / group / name
            if action == "observe":
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    decision = observe(packet, raw)
                    temp = path.with_suffix(".pending")
                    temp.write_bytes(gzip.compress(json.dumps(dict(sha256=sha, **decision), allow_nan=False).encode(), mtime=0))
                    temp.replace(path)
                continue
            decision = json.loads(gzip.decompress(path.read_bytes()))
            if decision["sha256"] != sha:
                raise ValueError("decisions refer to different poses")
            subject, session, camera, file = name.parts
            truth, mesh = scoring_data(cache, folder, subject, session, camera, int(file.split(".")[0]), raw["frames"], spec, meshes)
            poses = list(raw["poses"])
            if full_score(poses, truth, mesh) != prior["trial"]:
                raise ValueError("parent score changed")
            for witness in decision["added"]:
                i = witness["frame"]
                if poses[i] is not None or witness["sources"][1] >= i:
                    raise ValueError("unexpected edit or noncausal reference")
                poses[i] = poses[0]
            scores = full_score(poses, truth, mesh)
            errors = dex_frames([polar_so3(p) for p in poses], truth, mesh, scores) if decision["added"] else {}
            rows.append(dict(group=group, stream=str(name), stages=Counter(r["stage"] for r in decision["checks"]),
                             sha256=digest(path), parent=prior["trial"], trial=scores,
                             added=[dict(**p, error=errors.get(p["frame"])) for p in decision["added"]]))
    if action == "score":
        if len(rows) != 78:
            raise ValueError("incomplete panel")
        out = HERE / "texture-origin"
        out.mkdir(exist_ok=True)
        with tarfile.open(out / "decisions.tar.gz", "w:gz") as archive:
            for r in rows:
                name = Path(r["group"]) / r["stream"]
                archive.add(work / name, arcname=str(name))
        (out / "scores.json").write_text(json.dumps(dict(rows=rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("action", choices=["observe", "score"])
    run(**vars(parser.parse_args()))
