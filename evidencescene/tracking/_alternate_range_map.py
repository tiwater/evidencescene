"""Check an alternate metric map on demand when sensor ranges split into distinct layers."""

from collections import deque

import numpy as np

from ._target_range_reprojection import verify_motion
from ._temporal_bearing_recovery import TargetView, tracked_points
from ._verified_object_range import VerifiedObjectRange


def new_map():
    from ._multiview_cuda import CudaRegistration
    from ._multiview_edges import EdgeKeyframes
    from ._volumetric_anchor import VolumetricAnchor

    cuda = CudaRegistration()
    tracker = EdgeKeyframes()
    tracker.store_descriptors = cuda.store_descriptors
    tracker.match_descriptors = cuda.match_descriptors
    tracker.prepare_depth = cuda.prepare_depth
    tracker.refine = cuda.direct
    tracker.refine_edges = cuda.edges
    tracker.volume = VolumetricAnchor()
    return tracker


def register(tracker, frame, grid, index):
    tracker.frame_index = index
    return tracker.update_rgbd(frame.color_rgb, grid, frame.mask, frame.intrinsics,
                               sensor_depth_mm=grid)


def witnesses(anchors, current, proposed, k, get_model):
    seeds = current.seed(np.empty((0, 2)))
    measured = current.sample(seeds)
    keep = measured[:, 2] > 0
    seeds, measured = seeds[keep], measured[keep]
    if len(seeds) < 12:
        return []
    inverse = np.linalg.inv(proposed)
    checks = []
    for frame, pose, index in reversed(anchors):
        if current.index - index > 32:
            continue
        first = TargetView.read(frame, index, pose)
        if first is None:
            continue
        matched, valid = tracked_points(current, first, seeds, get_model())
        source_pixels = (matched[valid] - first.origin) / first.scale
        evidence = verify_motion(measured[valid], seeds[valid], source_pixels, k, pose @ inverse)
        if evidence is not None:
            checks.append(dict(source_hash=first.digest, source_index=index, **evidence))
            if len(checks) == 2:
                return checks
    return checks


class AlternateRangeMap:
    def __init__(self):
        self.range = VerifiedObjectRange()
        self.anchors = deque(maxlen=4)
        self.tracker = None
        self.started = None
        self.last_split = None
        self.split_hash = None

    def start(self, index):
        recent = [a for a in self.anchors if index - a[2] <= 16]
        if len(recent) < 2:
            return
        self.tracker = new_map()
        for frame, pose, i in recent:
            if self.tracker.last is None:
                self.tracker.pose = pose.copy()
            register(self.tracker, frame, frame.depth_mm, i)
        self.started = index
        if self.tracker.last is None:
            self.tracker = None

    def update(self, frame, index, primary, get_model):
        grid, split = self.range.exclude(frame, index)
        if self.tracker is not None and (index - self.last_split > 24 or index - self.started >= 64):
            self.tracker = None
        if split is not None:
            self.last_split, self.split_hash = index, frame.evidence_hash
            if self.tracker is None and len(self.anchors) >= 2 and index - self.anchors[-1][2] <= 8:
                self.start(index)
        alternate = None
        if self.tracker is not None:
            alternate = register(self.tracker, frame, grid, index)
        if primary is not None:
            # Store only primary poses supported without removing a target range layer.
            if split is None and (not self.anchors or index - self.anchors[-1][2] >= 2):
                self.anchors.append((frame, primary.copy(), index))
            return None
        if alternate is None or self.tracker is None:
            return None
        current = TargetView.read(frame, index, None)
        if current is None:
            return None
        x, y = current.sensor_offset
        h, w = current.depth.shape
        current.depth = grid[y:y+h, x:x+w]
        checked = witnesses(self.anchors, current, alternate, frame.intrinsics, get_model)
        if len(checked) < 2:
            return None
        from ._context_rgbd_flow import WEIGHTS_SHA256

        return alternate, dict(method="alternate_range_map_checked_on_foreground",
                               source_hashes=[v["source_hash"] for v in checked],
                               target_hash=frame.evidence_hash, checks=checked,
                               last_split_hash=self.split_hash, map_start_index=self.started,
                               flow_weights_sha256=WEIGHTS_SHA256, range_evidence=split)
