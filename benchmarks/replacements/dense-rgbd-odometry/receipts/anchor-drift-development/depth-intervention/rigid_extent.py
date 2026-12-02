"""Test whether one visible depth layer exceeds an object's early measured 3-D extent."""

from collections import deque

import numpy as np


class RigidExtent:
    def __init__(self, verify_layer=False):
        self.verify_layer = verify_layer
        self.anchor = None
        self.latest = None
        self.initial = deque(maxlen=3)
        self.extent = None
        self.centers = deque(maxlen=3)

    def apply(self, depth_mm, mask, k):
        keep = np.asarray(mask, bool) & (depth_mm > 0)
        y, x = np.nonzero(keep)
        if len(x) < 40:
            return depth_mm, None
        cells = (y // 4) * ((depth_mm.shape[1] + 3) // 4) + x // 4
        _, sel = np.unique(cells, return_index=True)
        if len(sel) < 16:
            return depth_mm, None
        x, y = x[sel], y[sel]
        z = depth_mm[y, x].astype(float)
        center = float(np.median(z))
        if self.extent is None:
            uv = np.column_stack((x, y))
            xyz = np.column_stack(((uv - k[:2, 2]) * z[:, None] / k.diagonal()[:2], z))
            width = np.linalg.norm(
                np.ptp(np.percentile(xyz, [2.5, 97.5], axis=0), axis=0)
            )
            self.initial.append((width, center))
            if len(self.initial) == 3:
                widths, centers = np.asarray(self.initial).T
                size = np.median(widths)
                if (
                    size >= 25
                    and np.ptp(widths) < 0.25 * size
                    and np.ptp(centers) < 0.25 * size
                ):
                    self.extent = 1.5 * size
                    self.centers.extend(centers)
                    if self.verify_layer:
                        self.anchor = np.where(keep, depth_mm, 0)
                        self.latest = self.anchor
            return depth_mm, None
        low, high = np.percentile(z, [10, 90])
        if high - low <= self.extent:
            self.centers.append(center)
            if self.verify_layer:
                self.latest = np.where(keep, depth_mm, 0)
            return depth_mm, None
        # A separated range layer must be supported on both checkerboard folds,
        # while the near layer remains consistent with the last compact surface.
        cut = low + self.extent
        near = z <= low + 0.5 * self.extent
        far = z > cut
        folds = (x // 4 + y // 4) % 2 == 0
        if any((near & s).sum() < 6 or (far & s).sum() < 6 for s in (folds, ~folds)):
            return depth_mm, None
        near_center = float(np.median(z[near]))
        if abs(near_center - np.median(self.centers)) > self.extent:
            return depth_mm, None
        if self.verify_layer:
            # Partial foreground occlusion can produce a nearer layer over a
            # stationary target. Preserve the farther layer if prior target
            # measurements directly corroborate it at several distinct cells.
            prior = np.median(self.centers)
            if abs(near_center - prior) + 0.25 * self.extent >= abs(
                np.median(z[far]) - prior
            ):
                return depth_mm, None
            for reference in (self.anchor, self.latest):
                old = reference[y[far], x[far]].astype(float)
                support = (old > 0) & (abs(old - z[far]) <= 15)
                if support.sum() >= max(6, 0.20 * far.sum()):
                    return depth_mm, None
        removed = keep & (depth_mm > cut)
        result = depth_mm.copy()
        result[removed] = 0
        if not self.verify_layer:
            self.centers.append(near_center)
        return result, {
            "max_span_mm": float(self.extent),
            "cut_mm": float(cut),
            "near_center_mm": near_center,
            "removed": int(removed.sum()),
        }
