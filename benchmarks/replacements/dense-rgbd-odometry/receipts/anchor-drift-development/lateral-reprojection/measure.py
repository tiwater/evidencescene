"""Estimate lateral motion from public first-view ranges and bidirectional image matches."""

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from evidencescene.tracking._context_rgbd_flow import WEIGHTS_SHA256, load_model
from evidencescene.tracking._foreground_flow_gauge import measured_seeds
from evidencescene.tracking._multiview_registration import lift, transform
from evidencescene.tracking._temporal_bearing_recovery import TargetView, tracked_points

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[5] / "benchmarks/competitors/2026-11-21-public-suite"))
from suite_common import default_paths, open_laval_observations


def adjustment(xyz, uv, crop, k):
    # With depth and rotation fixed, every correspondence gives a linear observation of tx and ty.
    focal = k.diagonal()[:2]
    expected = xyz[:, :2] / xyz[:, 2:] * focal + k[:2, 2]
    shifts = (uv - expected) * xyz[:, 2:] / focal
    fold = (np.floor_divide(crop, 16).astype(int).sum(axis=1) % 2).astype(bool)
    if min(fold.sum(), (~fold).sum()) < 6:
        return None
    checks = []
    for fit in (fold, ~fold):
        delta = np.median(shifts[fit], axis=0)
        original = expected[~fit] - uv[~fit]
        after = np.linalg.norm(original + delta * focal / xyz[~fit, 2:], axis=1)
        before = np.linalg.norm(original, axis=1)
        checks.append(dict(n=len(after), before=float(np.median(before)), after=float(np.median(after)),
                           within_four=float(np.mean(after <= 4))))
    if any(x["after"] >= x["before"] or x["after"] > 2 or x["within_four"] < .8 for x in checks):
        return None
    return np.median(shifts, axis=0), checks


def run(scene, sdk, model):
    frames, k = open_laval_observations(default_paths()["laval_root"] / scene)
    path = sdk / scene / "poses.json.gz"
    parent = json.loads(gzip.decompress(path.read_bytes()))
    if len(parent) != len(frames) or parent[0] is None:
        raise ValueError("missing parent poses")
    gauge_inverse = np.linalg.inv(parent[0])
    digest = hashlib.sha256(k.tobytes())
    rows, output = [], []
    for i in range(len(frames)):
        raw = frames[i]
        for name in ("rgb", "depth_mm", "mask"):
            digest.update(raw[name])
        frame = SimpleNamespace(color_rgb=raw["rgb"], depth_mm=raw["depth_mm"], mask=raw["mask"],
                                intrinsics=k, evidence_hash=hashlib.sha256(raw["rgb"]).hexdigest())
        view = TargetView.read(frame, i, None)
        pose = None if parent[i] is None else np.array(parent[i])
        row = dict(frame=i, verified_flow=0, depth_consistent=0)
        if i == 0:
            anchor = view
            seeds, measured = measured_seeds(anchor, frame)
            points = lift(measured[:, :2], measured[:, 2] * .001, k)
        elif pose is not None and view is not None and len(seeds):
            tracked, valid = tracked_points(anchor, view, seeds, model)
            row["verified_flow"] = int(valid.sum())
            dst = view.sample(tracked[valid])
            predicted = transform(points[valid], pose @ gauge_inverse)
            valid_depth = (dst[:, 2] > 0) & (predicted[:, 2] > 0) & (abs(predicted[:, 2] - dst[:, 2] * .001) <= .015)
            x, y = np.rint(dst[:, :2]).astype(int).T
            h, w = frame.mask.shape
            valid_depth &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
            valid_depth &= frame.mask[y.clip(0, h-1), x.clip(0, w-1)] > 0
            row["depth_consistent"] = int(valid_depth.sum())
            result = adjustment(predicted[valid_depth], dst[valid_depth, :2], seeds[valid][valid_depth], k)
            if result is not None:
                delta, checks = result
                pose[:2, 3] += delta
                row.update(shift_m=delta.tolist(), held_out_regions=checks)
        output.append(None if pose is None else pose.tolist())
        rows.append(row)
    meta = json.loads((sdk / scene / "score.json").read_bytes())
    if meta["decoded_inputs_sha256"] != digest.hexdigest():
        raise ValueError("different input frames")
    return dict(scene=scene, decoded_inputs_sha256=digest.hexdigest(), flow_weights_sha256=WEIGHTS_SHA256,
                parent_pose_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seed_count=len(seeds),
                poses=output, observations=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sdk_receipt", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    model = load_model(os.environ["EVIDENCESCENE_OCCLUSION_FLOW_WEIGHTS"])
    for scene in ("clock-hard", "clock-full", "cookiejar"):
        result = run(scene, args.sdk_receipt, model)
        (args.output / (scene + ".json.gz")).write_bytes(
            gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
