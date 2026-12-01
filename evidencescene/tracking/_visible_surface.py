"""Test camera-stationary surface contact against RGB, measured range, free space and alternate motions."""
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation
from ._observed_surface_comparison import Surface, direction


def stable_background_regions(anchor, current, target_a, target_b):
    sample = np.s_[::8, ::8]
    background = ~(target_a[sample] | target_b[sample])
    depth = anchor.depth_mm[sample].astype(float)
    new_depth = current.depth_mm[sample].astype(float)
    rgb = anchor.color_rgb[sample].astype(float)
    color_delta = np.max(np.abs(rgb - current.color_rgb[sample]), axis=2)
    agreeing = background & (depth > 0) & (new_depth > 0)
    agreeing &= (np.abs(depth - new_depth) < 8) & (color_delta < 16)
    rows, columns = agreeing.shape
    if rows < 3 or columns < 4:
        return 0
    regions = 0
    for yy in np.array_split(np.arange(rows), 3):
        for xx in np.array_split(np.arange(columns), 4):
            tile = np.ix_(yy, xx)
            good = agreeing[tile]
            if good.mean() <= .4 or good.sum() < 6:
                continue
            shades = rgb[tile][good].mean(axis=1)
            ranges = depth[tile][good]
            if np.ptp(np.percentile(shades, [10, 90])) > 15 or np.ptp(np.percentile(ranges, [10, 90])) > 25:
                regions += 1
    return regions


def observations(anchor, current):
    a, b = anchor.mask > 0, current.mask > 0
    ad, bd = anchor.depth_mm, current.depth_mm
    y, x = np.nonzero(a & b & (ad > 0) & (bd > 0))
    if len(x) < 24:
        return None
    color = np.max(np.abs(anchor.color_rgb[y, x].astype(float) - current.color_rgb[y, x]), axis=1)
    z = np.abs(ad[y, x].astype(float) - bd[y, x].astype(float))
    good = (color < 26) & (z < 8)
    cells = np.column_stack((y[good] // 5, x[good] // 5))
    supported = len(np.unique(cells, axis=0))
    if good.mean() < .72 or supported < 5:
        return None

    # A vanished target may have a closer occluder. A farther measured return
    # exposes free space where a stationary object would still have been visible.
    area = min(a.sum(), b.sum())
    for vanished, old, new in ((a & ~b, ad, bd), (b & ~a, bd, ad)):
        reliable = vanished & (old > 0) & (new > 0)
        if np.count_nonzero(new[reliable].astype(float) > old[reliable].astype(float) + 12) > .10 * area:
            return None
    stable = stable_background_regions(anchor, current, a, b)
    if stable < 8:
        return None
    return dict(stable_background_regions=stable, matched_cells=supported, jointly_visible=len(y),
                median_depth_delta_mm=float(np.median(z)), agreement=float(good.mean()))


def verify(anchor, current):
    evidence = observations(anchor, current)
    if evidence is None:
        return None
    first, now = Surface(anchor), Surface(current)
    if not (first.ready and now.ready):
        return None
    checked = compare_surface_motion(first, now, np.eye(4), surface_rivals(first))
    if checked is None:
        return None
    return dict(evidence, **checked)


def surface_rivals(first):
    points = first.samples[0][:, :3].get()
    center = np.median(points, axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    hypotheses = [np.eye(4)]
    for axis in axes:
        for degrees in (-90, -30, 30, 90, 180):
            rotation = Rotation.from_rotvec(axis * np.deg2rad(degrees)).as_matrix()
            motion = np.eye(4)
            motion[:3, :3] = rotation
            motion[:3, 3] = center - rotation @ center
            hypotheses.append(motion)
        for shift in (-.015, .015):
            motion = np.eye(4)
            motion[:3, 3] = axis * shift
            hypotheses.append(motion)
    return np.asarray(hypotheses)


def compare_surface_motion(first, now, motion, rivals):
    motions = motion @ rivals
    evidence = {}
    inverse = np.linalg.inv(motions)
    for sample_name, held in (("fit", False), ("validation", True)):
        forward = direction(first, now, motions, held)
        backward = direction(now, first, inverse, held)
        _, conflict, support, color = (forward + backward).T
        scores = .3 * support + .7 * color - .4 * conflict
        margin = float(scores[0] - scores[1:].max())
        if scores[0] <= .5 or margin <= .06:
            return None
        evidence[sample_name] = dict(score=float(scores[0]), rival_margin=margin)
    return evidence


class VisibleSurfaceRecovery:
    """Recover from an externally published observation without feeding a recovery back into the map."""

    def __init__(self):
        self.initial = None
        self.recent = deque(maxlen=5)

    def update(self, frame, index, pose, metric_link_pending):
        if pose is not None:
            reference = (index, frame, pose.copy())
            if index == 0:
                self.initial = reference
            if not metric_link_pending:
                self.recent.append(reference)
            return None
        if self.initial is None or metric_link_pending:
            return None
        references = [self.initial]
        if self.recent:
            last = self.recent[-1]
            previous = next((r for r in reversed(self.recent) if r[0] <= last[0] - 4), None)
            if previous is not None and previous[0] > 0:
                references.append(previous)
            if last[0] > 0:
                references.append(last)
        for j, anchor, previous_pose in references:
            result = verify(anchor, frame)
            if result is not None:
                return previous_pose.copy(), dict(
                    method="stationary_motion_checked_against_measured_surface",
                    source_hash=anchor.evidence_hash,
                    target_hash=frame.evidence_hash,
                    source_index=j,
                    **result,
                )
        return None


class StationaryOrigin:
    """Retain the initial raw view and a second measured view in the same camera gauge."""

    def __init__(self):
        self.initial = None
        self.secondary = None
        self.pose = None
        self.center = None
        self.link = None

    def update(self, frame, index, ordinary):
        if index == 0:
            y, x = np.nonzero((frame.mask > 0) & (frame.depth_mm > 0))
            if ordinary is not None and len(x):
                rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(frame.intrinsics).T
                self.center = np.median(rays * (.001 * frame.depth_mm[y, x])[:, None], axis=0)
                self.pose = ordinary.copy()
                self.initial = frame
            return None
        if self.initial is None or index < 4:
            return None
        if self.secondary is None:
            link = verify(self.initial, frame)
            if link is not None:
                self.secondary = frame
                self.link = link
            return None
        if ordinary is not None:
            motion = ordinary @ np.linalg.inv(self.pose)
            angle = np.degrees(np.arccos(np.clip((np.trace(motion[:3, :3])-1)/2, -1, 1)))
            displacement = (motion[:3, :3]-np.eye(3)) @ self.center + motion[:3, 3]
            if angle < 5 and np.linalg.norm(displacement) < .012:
                return None
        first = verify(self.initial, frame)
        if first is None:
            return None
        second = verify(self.secondary, frame)
        if second is None:
            return None
        return self.pose.copy(), dict(
            method="stationary_pose_verified_against_initial_and_later_surface",
            initial_hash=self.initial.evidence_hash,
            secondary_hash=self.secondary.evidence_hash,
            target_hash=frame.evidence_hash,
            secondary_timestamp_ns=str(self.secondary.color_timestamp_ns),
            secondary_link=self.link,
            initial_check=first,
            secondary_check=second,
        )
