"""Use measured current 3D points and earlier object bearings to recover a missing pose."""

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay_bearings import infer
from temporal_landmarks import indexed, pose_fit, project


def propose(history, keys, observed, k):
    valid = observed[:, 2] > 80
    keys, observed = keys[valid], observed[valid]
    if len(history) < 3 or len(keys) < 12:
        return dict(stage="few_current_ranges")
    # Distinct physical sensor cells cast independent votes in the image fit.
    cells = np.floor_divide(observed[:, :2], 4).astype(int)
    _, use = np.unique(cells, axis=0, return_index=True)
    keys, observed, cells = keys[use], observed[use], cells[use]
    fold = (cells.sum(axis=1) % 2).astype(bool)
    xyz = (
        np.column_stack((observed[:, :2], np.ones(len(keys)))) @ np.linalg.inv(k).T
    ) * (observed[:, 2:3] * 0.001)
    views = []
    for i, ids, previous, camera_from_object in history:
        _, curr, old = np.intersect1d(
            keys, ids, return_indices=True, assume_unique=True
        )
        if min(fold[curr].sum(), (~fold[curr]).sum()) >= 6:
            views.append((i, curr, previous[old], camera_from_object))
    if len(views) < 3:
        return dict(stage="few_shared_views")
    estimates = []
    for view, selected in ((views[0], fold), (views[-1], ~fold)):
        _, idx, previous, pose = view
        mask = selected[idx]
        candidate = pose_fit(xyz[idx[mask]], previous[mask, :2], k)
        if candidate is None:
            return dict(stage="fit_failed")
        estimates.append(np.linalg.solve(candidate, pose))
    old_from_new = [np.linalg.inv(v) for v in estimates]
    angle = Rotation.from_matrix(
        old_from_new[0][:3, :3].T @ old_from_new[1][:3, :3]
    ).magnitude()
    centers = [p[:3, :3] @ xyz.mean(axis=0) + p[:3, 3] for p in old_from_new]
    if angle >= np.deg2rad(5) or np.linalg.norm(centers[0] - centers[1]) >= 0.015:
        return dict(stage="inconsistent_fits")
    for _, idx, prev, pose in (views[0], views[len(views) // 2], views[-1]):
        for inverse in old_from_new:
            uv, z = project(xyz[idx], pose @ inverse, k)
            error = np.linalg.norm(uv - prev[:, :2], axis=1)
            for region in (fold[idx], ~fold[idx]):
                if (
                    np.any(z[region] <= 0)
                    or np.median(error[region]) > 2
                    or (error[region] <= 4).mean() < 0.8
                ):
                    return dict(stage="unverified_image")
            measured = prev[:, 2] > 80
            if (
                measured.sum() >= 6
                and np.median(abs(prev[measured, 2] * 0.001 - z[measured])) > 0.015
            ):
                return dict(stage="unverified_range")
    return dict(
        stage="accepted",
        pose=estimates[-1].tolist(),
        anchor_frames=[v[0] for v in views],
        current_cells=len(keys),
        fit_disagreement_deg=float(np.rad2deg(angle)),
    )


def replay(observations, poses, k, *, triangulate=False, published=False):
    frames = dict(observations)
    history = deque(maxlen=12)
    result = {}
    for i, pose in enumerate(poses):
        keys, values = indexed(frames.get(i, []))
        while history and i - history[0][0] > 64:
            history.popleft()
        if (pose is not None) == published:
            result[i] = propose(history, keys, values, k)
        if pose is not None:
            history.append((i, keys, values, np.asarray(pose)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            infer(args.cache, args.work, recover_stream=replay),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
