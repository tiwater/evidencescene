"""Recover an abstention from filtered current ranges and two earlier measured views."""

from collections import deque

import cv2
import numpy as np

from ._temporal_bearing_recovery import TargetView, tracked_points
from ._verified_object_range import VerifiedObjectRange


def fit_to_anchor(anchor, current, seeds, xyz, k, model):
    source, keep = tracked_points(current, anchor, seeds, model)
    xy = (source[keep] - anchor.origin) / anchor.scale
    points = xyz[keep]
    cells = (seeds[keep] // 16).astype(int)
    held = cells.sum(axis=1) % 2 == 0
    if min(held.sum(), (~held).sum()) < 6:
        return None
    ok, r, t, ids = cv2.solvePnPRansac(
        points[~held], xy[~held], k, None, iterationsCount=160,
        reprojectionError=2.5, flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or ids is None or len(ids) < 6:
        return None
    ix = np.flatnonzero(~held)[ids.ravel()]
    r, t = cv2.solvePnPRefineLM(points[ix], xy[ix], k, None, r, t)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    src = points[held] @ pose[:3, :3].T + pose[:3, 3]
    if np.any(src[:, 2] <= 0):
        return None
    image = src @ k.T
    err = np.linalg.norm(image[:, :2] / image[:, 2:] - xy[held], axis=1)
    if np.median(err) > 2 or np.mean(err <= 4) < .8:
        return None
    real = anchor.sample(source[keep][held])[:, 2] * .001
    known = real > 0
    if known.sum() < 6 or np.median(abs(real[known] - src[known, 2])) > .015:
        return None
    return np.linalg.solve(pose, anchor.pose), dict(
        source_hash=anchor.digest, source_frame_index=anchor.index,
        held_points=int(held.sum()), held_with_source_range=int(known.sum()),
        median_reprojection_px=float(np.median(err)),
    )


def agree(first, second, center):
    diff = np.linalg.inv(first) @ second
    angle = np.arccos(np.clip((np.trace(diff[:3, :3]) - 1) / 2, -1, 1))
    a = np.linalg.solve(first, center)[:3]
    b = np.linalg.solve(second, center)[:3]
    return angle <= np.deg2rad(8) and np.linalg.norm(a - b) <= .015


class RangeSupportedRecovery:
    def __init__(self):
        self.filter = VerifiedObjectRange()
        self.anchors = deque(maxlen=8)

    def update(self, frame, index, pose, get_model):
        grid, evidence = self.filter.exclude(frame, index)
        if pose is None and (len(self.anchors) < 2 or index - self.anchors[-1][0].index > 32):
            return None
        if pose is None and evidence is None and not any(e for _, e in self.anchors):
            return None
        view = TargetView.read(frame, index, pose)
        if view is None:
            return None
        if evidence is not None:
            x, y = view.sensor_offset
            height, width = view.depth.shape
            view.depth = grid[y:y+height, x:x+width].copy()
        if pose is not None:
            self.anchors.append((view, evidence))
            return None
        seeds = view.seed(np.empty((0, 2)))
        measured = view.sample(seeds)
        keep = measured[:, 2] > 0
        seeds, measured = seeds[keep], measured[keep]
        if len(seeds) < 12:
            return None
        k = frame.intrinsics
        rays = np.column_stack((measured[:, :2], np.ones(len(seeds)))) @ np.linalg.inv(k).T
        points = rays * (measured[:, 2:3] * .001)
        center = np.r_[np.median(points, axis=0), 1]
        accepted = []
        for anchor, source_evidence in reversed(self.anchors):
            if index - anchor.index > 32 or (evidence is None and source_evidence is None):
                continue
            proposal = fit_to_anchor(anchor, view, seeds, points, k, get_model())
            if proposal is None:
                continue
            candidate, check = proposal
            check["range_evidence"] = source_evidence
            for recent, earlier_check in accepted:
                if earlier_check["source_frame_index"] - anchor.index < 2:
                    continue
                if agree(recent, candidate, center):
                    return recent, dict(
                        method="range_supported_foreground_recovery",
                        target_hash=frame.evidence_hash, range_evidence=evidence,
                        anchors=[earlier_check, check],
                    )
            accepted.append(proposal)
        return None
