"""Bound a separated depth layer using earlier compact target observations."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class _RangePatch:
    x: int
    y: int
    depth: np.ndarray
    index: int

    @classmethod
    def observe(cls, x, y, measured, depth, index):
        left, top = int(x.min()), int(y.min())
        region = np.s_[top : y.max() + 1, left : x.max() + 1]
        return cls(left, top, np.where(measured[region], depth[region], 0), index)

    def supports(self, x, y, proposed):
        ix, iy = x - self.x, y - self.y
        inside = (
            (ix >= 0)
            & (iy >= 0)
            & (ix < self.depth.shape[1])
            & (iy < self.depth.shape[0])
        )
        previous = self.depth[iy[inside], ix[inside]].astype(float)
        agree = (previous > 0) & (abs(previous - proposed[inside]) <= 15)
        return agree.sum() >= max(6, 0.20 * len(proposed))


class VerifiedObjectRange:
    def __init__(self):
        self.initial = deque(maxlen=3)
        self.centers = deque(maxlen=3)
        self.extent = None
        self.anchor = None
        self.latest = None

    def exclude(self, frame, index):
        depth = frame.depth_mm
        measured = (frame.mask > 0) & (depth > 0)
        ys, xs = np.nonzero(measured)
        if len(xs) < 40:
            return depth, None
        cells = (ys // 4) * ((depth.shape[1] + 3) // 4) + xs // 4
        _, sample = np.unique(cells, return_index=True)
        if len(sample) < 16:
            return depth, None
        x, y = xs[sample], ys[sample]
        z = depth[y, x].astype(float)
        center = float(np.median(z))
        if self.extent is None:
            uv = np.column_stack((x, y))
            k = frame.intrinsics
            xyz = np.column_stack(((uv - k[:2, 2]) * z[:, None] / k.diagonal()[:2], z))
            span = np.linalg.norm(
                np.ptp(np.percentile(xyz, [2.5, 97.5], axis=0), axis=0)
            )
            self.initial.append((index, span, center))
            if len(self.initial) == 3:
                _, widths, ranges = np.asarray(self.initial).T
                size = np.median(widths)
                if (
                    size >= 25
                    and np.ptp(widths) < 0.25 * size
                    and np.ptp(ranges) < 0.25 * size
                ):
                    self.extent = 1.5 * size
                    self.centers.extend((i, z0) for i, _, z0 in self.initial)
                    self.anchor = self.latest = _RangePatch.observe(
                        xs, ys, measured, depth, index
                    )
            return depth, None
        low, high = np.percentile(z, [10, 90])
        if high - low <= self.extent:
            self.centers.append((index, center))
            self.latest = _RangePatch.observe(xs, ys, measured, depth, index)
            return depth, None
        cut = low + self.extent
        near, far = z <= low + 0.5 * self.extent, z > cut
        even = (x // 4 + y // 4) % 2 == 0
        if any(
            (near & fold).sum() < 6 or (far & fold).sum() < 6 for fold in (even, ~even)
        ):
            return depth, None
        prior = np.median([value for _, value in self.centers])
        near_center = float(np.median(z[near]))
        error = abs(near_center - prior)
        if error > self.extent or error + 0.25 * self.extent >= abs(
            np.median(z[far]) - prior
        ):
            return depth, None
        # A nearer occluder can enter the mask of a stationary object. Previously
        # measured target material at the distant range vetoes the removal.
        if any(
            patch.supports(x[far], y[far], z[far])
            for patch in (self.anchor, self.latest)
        ):
            return depth, None
        rejected = measured & (depth > cut)
        filtered = depth.copy()
        filtered[rejected] = 0
        return filtered, dict(
            method="verified_object_range_extent",
            initial_frame_indices=[i for i, _, _ in self.initial],
            compact_frame_indices=[i for i, _ in self.centers],
            protected_range_frame_indices=[self.anchor.index, self.latest.index],
            maximum_measured_span_mm=float(self.extent),
            near_center_mm=near_center,
            cutoff_mm=float(cut),
            excluded_readings=int(rejected.sum()),
        )
