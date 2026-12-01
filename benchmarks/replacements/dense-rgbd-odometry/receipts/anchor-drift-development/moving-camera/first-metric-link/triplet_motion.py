"""Verify camera motion on target material using earlier parallax and a later held-out image."""

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from check_alignment import observation_source
from measure_links import load_frame
from evidencescene.tracking._context_rgbd_flow import load_model
from evidencescene.tracking._temporal_bearing_recovery import TargetView, tracked_points


def rays(uv, k):
    return np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T


def project(xyz, k):
    image = xyz @ k.T
    return image[:, :2] / np.maximum(image[:, 2:], 1e-6)


def triangulate(source_rays, motion, pixels, k, good):
    direction = source_rays @ motion[:3, :3].T
    q = rays(pixels, k)[:, :2]
    a = direction[:, :2] - q * direction[:, 2:]
    b = q * motion[2, 3] - motion[:2, 3]
    depth = (a * b).sum(axis=1) / np.maximum(np.sum(a * a, axis=1), 1e-12)
    point = direction * depth[:, None] + motion[:3, 3]
    parallax = np.linalg.norm(project(direction, k) - pixels, axis=1)
    residual = np.linalg.norm(project(point, k) - pixels, axis=1)
    valid = (
        good
        & (depth > 0.08)
        & (depth < 8)
        & (point[:, 2] > 0.08)
        & (parallax > 1.5)
        & (residual < 1.25)
    )
    return np.where(valid, depth, np.nan)


def verify(previous, seeds, source_rays, motion, pixels, good, measured, k):
    if not previous:
        return dict(stage="no_previous_camera")
    depths = np.asarray(previous)
    usable = good & np.isfinite(depths).any(axis=0)
    if usable.sum() < 12:
        return dict(stage="few_triangulated", available=int(usable.sum()))
    depths = depths[:, usable]
    with np.errstate(invalid="ignore"):
        z = np.nanmedian(depths, axis=0)
        spread = np.nanmax(depths, axis=0) - np.nanmin(depths, axis=0)
    independent = np.isfinite(depths).sum(axis=0)
    known = measured[usable] > 0
    current = (source_rays[usable] * z[:, None]) @ motion[:3, :3].T + motion[:3, 3]
    metric = abs(current[:, 2] - measured[usable] * 0.001)
    supported = (independent >= 2) | known
    use = (current[:, 2] > 0.08) & supported & (spread < np.maximum(0.025, 0.05 * z))
    if np.count_nonzero(known & use) >= 6 and np.median(metric[known & use]) > 0.02:
        return dict(stage="range_contradiction")
    fold = (np.floor_divide(seeds[usable], 16).astype(int).sum(axis=1) % 2).astype(bool)
    if min((use & fold).sum(), (use & ~fold).sum()) < 6:
        return dict(stage="few_checked_cells", available=int(use.sum()))
    error = np.linalg.norm(project(current, k) - pixels[usable], axis=1)
    groups = [use & fold, use & ~fold]
    medians = [float(np.median(error[g])) for g in groups]
    p90 = [float(np.quantile(error[g], 0.9)) for g in groups]
    accepted = max(medians) < 1.5 and max(p90) < 3
    return dict(
        stage="accepted" if accepted else "image_contradiction",
        checked=int(use.sum()),
        depth_backed=int((use & known).sum()),
        median_px=medians,
        p90_px=p90,
    )


def run(cache, weights):
    rows = json.loads(
        gzip.decompress((Path(__file__).parent / "links.json.gz").read_bytes())
    )
    cv2.setNumThreads(1)
    model = load_model(weights)
    result = []
    for row in rows:
        scene, name, idx = (row[k] for k in ("scene", "target", "first"))
        _, folder, k, target = observation_source(cache, scene, name)
        f = load_frame(folder, idx, target, k)
        if f.evidence_hash != row["initial_sha256"]:
            raise ValueError("different source")
        first = TargetView.read(f, idx, None)
        seeds = first.seed(np.empty((0, 2))) if first is not None else np.empty((0, 2))
        r = rays((seeds - first.origin) / first.scale, k) if len(seeds) else None
        previous = []
        intervals = []
        for entry in row["frames"]:
            i = entry["frame"]
            f = load_frame(folder, i, target, k)
            if f.evidence_hash != entry["observed_sha256"]:
                raise ValueError("different destination")
            current = TargetView.read(f, i, None)
            if len(seeds) < 12 or current is None or entry["background_pose"] is None:
                intervals.append(dict(frame=i, stage="no_observation"))
                continue
            pts, good = tracked_points(first, current, seeds, model)
            measured = current.sample(pts)
            m = np.array(entry["background_pose"])
            fit = verify(
                previous, seeds, r, m, measured[:, :2], good, measured[:, 2], k
            )
            negative = verify(
                previous,
                seeds,
                r,
                m,
                measured[:, :2] + [12, 0],
                good,
                measured[:, 2],
                k,
            )
            prior = triangulate(r, m, measured[:, :2], k, good)
            previous.append(prior)
            intervals.append(
                dict(
                    frame=i,
                    **fit,
                    shift_accepted=negative["stage"] == "accepted",
                    triangulated=int(np.isfinite(prior).sum()),
                )
            )
        result.append(dict(scene=scene, target=name, frames=intervals))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("weights", type=Path)
    print(
        json.dumps(run(**vars(p.parse_args())), allow_nan=False, separators=(",", ":"))
    )
