"""Check first-view registration against forward/backward foreground flow and live metric range."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from check_alignment import observation_source
from measure_links import load_frame, reference, movement_error
from evidencescene.tracking._context_rgbd_flow import load_model
from evidencescene.tracking._temporal_bearing_recovery import TargetView, tracked_points


def project(pose, points, k):
    xyz = points @ pose[:3, :3].T + pose[:3, 3]
    pixel = xyz @ k.T
    valid = xyz[:, 2] > 0
    uv = np.full((len(points), 2), np.inf)
    uv[valid] = pixel[valid, :2] / pixel[valid, 2:]
    return uv


def supported(pose, xyz, uv, k):
    error = np.linalg.norm(project(pose, xyz, k) - uv, axis=1)
    return np.median(error) <= 2 and np.mean(error <= 4) >= 0.8


def pnp(xyz, uv, k):
    cv2.setRNGSeed(0)
    ok, r, t, inliers = cv2.solvePnPRansac(
        xyz, uv, k, None, iterationsCount=200, reprojectionError=3,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or len(inliers) < 6:
        return None
    idx = inliers.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[idx], uv[idx], k, None, r, t)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    return pose


def estimate(first, current, motion, model, k, range_frame=None):
    if first is None or current is None:
        return dict(stage="invisible")
    if range_frame is None:
        seeds = current.seed(np.empty((0, 2)))
        measured = current.sample(seeds)
    else:
        from evidencescene.tracking._foreground_flow_gauge import measured_seeds
        seeds, measured = measured_seeds(current, range_frame)
    keep = measured[:, 2] > 0
    seeds, measured = seeds[keep], measured[keep]
    if len(seeds) < 12:
        return dict(stage="few_ranges")
    matched, keep = tracked_points(current, first, seeds, model)
    seeds, measured = seeds[keep], measured[keep]
    pixels = (matched[keep] - first.origin) / first.scale
    xyz = np.column_stack((measured[:, :2], np.ones(len(seeds)))) @ np.linalg.inv(k).T
    xyz *= measured[:, 2:3] / 1000
    fold = ((seeds // 16).astype(int).sum(axis=1) % 2).astype(bool)
    result = dict(stage="matched", cells=len(seeds))
    if min(np.count_nonzero(fold), np.count_nonzero(~fold)) < 6:
        return result
    def passes(pose):
        return all(supported(pose, xyz[g], pixels[g], k) for g in (fold, ~fold))
    if motion is not None:
        inv = np.linalg.inv(motion)
        result["background_verified"] = bool(passes(inv))
        # Apply an actual foreground displacement in the first image at evaluation.
        displaced = pixels + [12, 0]
        result["shifted_background_verified"] = all(
            bool(supported(inv, xyz[g], displaced[g], k)) for g in (fold, ~fold)
        )
    fits = [pnp(xyz[g], pixels[g], k) for g in (fold, ~fold)]
    if any(p is None for p in fits) or not all(passes(p) for p in fits):
        return result
    a, b = fits
    angle = Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()
    center = xyz.mean(axis=0)
    d = np.linalg.norm((a[:3, :3] - b[:3, :3]) @ center + a[:3, 3] - b[:3, 3])
    if angle < np.deg2rad(5) and d < 0.015:
        fit = pnp(xyz, pixels, k)
        if fit is not None and passes(fit):
            result["pose"] = np.linalg.inv(fit).tolist()
    return result


def run(cache, links, weights, measured_sampling=False):
    cv2.setNumThreads(1)
    model = load_model(weights)
    rows = json.loads(links.read_bytes())
    output = []
    for row in rows:
        scene, name, first_id = (row[x] for x in ("scene", "target", "first"))
        root, folder, k, target = observation_source(cache, scene, name)
        f = load_frame(folder, first_id, target, k)
        if f.evidence_hash != row["initial_sha256"]:
            raise ValueError("first observation differs")
        first = TargetView.read(f, first_id, None)
        result = []
        for interval in row["frames"]:
            i = interval["frame"]
            current = load_frame(folder, i, target, k)
            if current.evidence_hash != interval["observed_sha256"]:
                raise ValueError("current observation differs")
            fit = estimate(first, TargetView.read(current, i, None),
                           interval["background_pose"], model, k, current if measured_sampling else None)
            if "pose" in fit:
                origin = reference(root / "truth" / scene, first_id, name)
                ref = reference(root / "truth" / scene, i, name)
                if origin is not None and ref is not None:
                    fit["error"] = movement_error(np.array(fit["pose"]), origin, ref)
            result.append(dict(frame=i, **fit))
        output.append(dict(scene=scene, target=name, frames=result))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "links", "weights"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--measured-sampling", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, separators=(",", ":")))
