"""Evaluate full rigid corrections using separate spatial folds and earlier camera observations."""

import argparse
from collections import deque
import gzip
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from measure import (TargetView, WEIGHTS_SHA256, default_paths, lift, load_model, measured_anchor,
                     open_laval_observations, tracked_points, transform)
from evidencescene.tracking._multiview_registration import rigid


def fit(source, target):
    keep = np.ones(len(source), bool)
    for limit in (.025, .012, .007, None):
        if keep.sum() < max(6, .4 * len(source)):
            return None
        centered = source[keep] - source[keep].mean(axis=0)
        if np.linalg.matrix_rank(centered) < 2:
            return None
        estimate = rigid(source[keep], target[keep])
        if limit is not None:
            keep = np.linalg.norm(transform(source, estimate) - target, axis=1) < limit
    return estimate, keep


def errors(source, observed, uv, pose, k):
    xyz = transform(source, pose)
    delta = np.full(len(xyz), np.inf)
    valid = xyz[:, 2] > 0
    pixels = xyz[valid] @ k.T
    delta[valid] = np.linalg.norm(pixels[:, :2] / pixels[:, 2:] - uv[valid], axis=1)
    return (float(np.median(delta)), float(np.mean(delta <= 4)),
            float(np.median(np.linalg.norm(xyz-observed, axis=1))))


def agree(a, b, source):
    angle = np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3])-1)/2, -1., 1.))
    shift = np.median(np.linalg.norm(transform(source, a)-transform(source, b), axis=1))
    return bool(angle < np.deg2rad(5) and shift < .015)


def estimate(anchor, view, frame, parent, model):
    earlier, seeds, original, source_pose = anchor
    info = dict(source=earlier.index)
    if len(seeds) < 12:
        return None, info
    end, valid = tracked_points(earlier, view, seeds, model)
    dst = view.sample(end[valid])
    x, y = np.rint(dst[:, :2]).astype(int).T
    h, w = frame.mask.shape
    measured = (dst[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    measured &= frame.mask[y.clip(0, h-1), x.clip(0, w-1)] > 0
    dst, source, crop = dst[measured], original[valid][measured], seeds[valid][measured]
    target = lift(dst[:, :2], dst[:, 2]*.001, frame.intrinsics)
    fold = (np.floor_divide(crop, 16).astype(int).sum(axis=1) % 2).astype(bool)
    info["counts"] = [int(fold.sum()), int((~fold).sum())]
    if min(info["counts"]) < 6:
        return None, info
    maps = []
    inliers = np.zeros(len(source), bool)
    prior = parent @ np.linalg.inv(source_pose)
    info["validation"] = []
    for train in (fold, ~fold):
        result = fit(source[train], target[train])
        if result is None:
            return None, info
        pose, keep = result
        test = ~train
        before, _, _ = errors(source[test], target[test], dst[test, :2], prior, frame.intrinsics)
        after, fraction, spatial = errors(source[test], target[test], dst[test, :2], pose, frame.intrinsics)
        if not np.isfinite(before+after+spatial):
            return None, info
        info["validation"].append(dict(parent_px=before, trial_px=after, within_four=fraction, metric_m=spatial))
        if after >= before or after > 2 or fraction < .8 or spatial > .015:
            return None, info
        inliers[train] = keep
        maps.append(pose)
    if not agree(*maps, source):
        return None, info
    result = rigid(source[inliers], target[inliers])
    # Verify that pooling the inliers preserves both successful checks.
    for group, checks in zip((~fold, fold), info["validation"]):
        after, fraction, spatial = errors(source[group], target[group], dst[group, :2], result, frame.intrinsics)
        if after >= checks["parent_px"] or after > 2 or fraction < .8 or spatial > .015:
            return None, info
    info["proposal"] = (result @ source_pose).tolist()
    return np.asarray(info["proposal"]), info


def run(scene, sdk, model):
    frames, k = open_laval_observations(default_paths()["laval_root"] / scene)
    path = sdk / scene / "poses.json.gz"
    parent = json.loads(gzip.decompress(path.read_bytes()))
    if len(parent) != len(frames) or parent[0] is None:
        raise ValueError("invalid parent trajectory")
    recent, poses, logs = deque(maxlen=8), [], []
    digest = hashlib.sha256(k.tobytes())
    for i in range(len(frames)):
        raw = frames[i]
        for key in ("rgb", "depth_mm", "mask"):
            digest.update(raw[key])
        frame = SimpleNamespace(color_rgb=raw["rgb"], depth_mm=raw["depth_mm"], mask=raw["mask"],
                                intrinsics=k, evidence_hash=hashlib.sha256(raw["rgb"]).hexdigest())
        pose = None if parent[i] is None else np.asarray(parent[i])
        view = TargetView.read(frame, i, None)
        info = dict(frame=i, sources=[], accepted=[])
        if i == 0:
            first = measured_anchor(view, frame, pose)
        elif pose is not None and view is not None:
            direct, record = estimate(first, view, frame, pose, model)
            info["sources"].append(record)
            if direct is not None:
                pose = direct
                info["accepted"].append(0)
            else:
                candidates = []
                ranked = sorted(recent, key=lambda a: -np.trace(a[3][:3, :3].T @ pose[:3, :3]))
                for anchor in ranked[:3]:
                    proposal, record = estimate(anchor, view, frame, pose, model)
                    info["sources"].append(record)
                    if proposal is not None:
                        candidates.append((proposal, record))
                yy, xx = np.nonzero((frame.mask > 0) & (frame.depth_mm > 0))
                if len(candidates) >= 2 and len(xx):
                    step = max(1, len(xx)//1024)
                    xyz = lift(np.column_stack((xx[::step], yy[::step])), frame.depth_mm[yy[::step], xx[::step]]*.001, k)
                    for a, b in combinations(candidates, 2):
                        if agree(np.linalg.inv(a[0]), np.linalg.inv(b[0]), xyz):
                            # Both poses have external support. Keep the one with lower worst-fold error.
                            pose = min((a, b), key=lambda v: max(c["trial_px"] for c in v[1]["validation"]))[0]
                            info["accepted"] = [a[1]["source"], b[1]["source"]]
                            break
            if i % 16 == 0:
                recent.append(measured_anchor(view, frame, pose))
        logs.append(info)
        poses.append(None if pose is None else pose.tolist())
    expected = json.loads((sdk/scene/"score.json").read_bytes())["decoded_inputs_sha256"]
    if digest.hexdigest() != expected:
        raise ValueError("different registered observations")
    return dict(scene=scene, poses=poses, observations=logs, flow_weights_sha256=WEIGHTS_SHA256,
                decoded_inputs_sha256=expected, parent_pose_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sdk", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    model = load_model(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
    for scene in ("clock-hard", "clock-full", "cookiejar"):
        data = run(scene, a.sdk, model)
        (a.output/(scene+".json.gz")).write_bytes(gzip.compress(json.dumps(data, allow_nan=False).encode(),mtime=0))
