"""Corroborate a missing absolute pose through separate observed RGB-D frames."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ._multiview_registration import lift


@dataclass
class MotionPath:
    cost: float
    pose: np.ndarray
    # Every raw measurement through the source frame, excluding the common target.
    frames: tuple[str, ...]


def corroborate(paths, center):
    best = None
    for i, first in enumerate(paths):
        for second in paths[i + 1:]:
            cost = first.cost + second.cost
            if best is not None and cost >= best[0]:
                continue
            if not set(first.frames).isdisjoint(second.frames):
                continue
            separation = np.linalg.norm((first.pose[:3] - second.pose[:3]) @ center)
            rot = Rotation.from_matrix(first.pose[:3, :3] @ second.pose[:3, :3].T)
            if separation <= .015 and rot.magnitude() <= np.deg2rad(15.):
                best = cost, first, second
    return None if best is None else best[1:]


class IndependentMotionPaths:
    def __init__(self):
        self.anchors = []
        self.recent = {}
        self.center = None

    def update(self, frame, index, primary, published, flow):
        self.recent = {j: value for j, value in self.recent.items() if index - j <= 8}
        if primary is not None:
            paths = [MotionPath(0., primary.copy(), ())]
            record = (index, frame, paths)
            self.recent[index] = record
            if not self.anchors or index - self.anchors[-1][0] >= 4:
                self.anchors = self.anchors[:1] + self.anchors[1:][-3:] + [record]
            if self.center is None:
                y, x = np.nonzero((frame.mask > 0) & (frame.depth_mm > 0))
                if len(x):
                    xyz = lift(np.column_stack((x, y)), frame.depth_mm[y, x] * .001, frame.intrinsics)
                    self.center = np.linalg.solve(primary, np.r_[np.median(xyz, axis=0), 1.])
            return None
        if self.center is None or published is not None or not np.any((frame.mask > 0) & (frame.depth_mm > 0)):
            return None
        from ._contact_motion_link import estimate
        from ._context_rgbd_flow import WEIGHTS_SHA256, load_model

        if flow.flow_model is None:
            flow.flow_model = load_model(flow.weights)
        sources = {idx: (idx, raw, paths) for idx, raw, paths in self.anchors}
        for offset in (1, 2, 4, 8):
            j = index - offset
            if j in self.recent:
                sources[j] = self.recent[j]
        candidates = []
        for source_index in sorted(sources):
            _, old, paths = sources[source_index]
            result = estimate(old, frame, flow.flow_model)
            if result is None:
                continue
            motion, quality = result
            cost = max(.05, quality["median"]) + .5 * (1 - quality["fraction"])
            for path in paths:
                if len(path.frames) < 32:
                    candidates.append(MotionPath(cost + path.cost, motion @ path.pose,
                                                 (*path.frames, old.evidence_hash)))
        if not candidates:
            return None
        candidates.sort(key=lambda path: path.cost)
        self.recent[index] = index, frame, candidates[:12]
        pair = corroborate(candidates, self.center)
        if pair is None:
            return None
        first, second = pair
        return first.pose, dict(method="disjoint_observed_rgbd_motion_paths",
                                target_hash=frame.evidence_hash, source_paths=[first.frames,second.frames],
                                optical_flow_weights_sha256=WEIGHTS_SHA256)
