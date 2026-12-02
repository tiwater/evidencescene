"""Experimental sensor-only detection of masked rays whose ranges stay on a previously visible background."""

from types import SimpleNamespace

import numpy as np


class BackgroundReturns:
    def __init__(self):
        self.previous = None
        self.background_rgb = None
        self.background_z = None

    def observe(self, rgb, depth, mask):
        from evidencescene.tracking._visible_surface import stable_background_regions

        now = SimpleNamespace(color_rgb=rgb, depth_mm=depth, mask=mask)
        last, self.previous = self.previous, now
        reject = np.zeros(mask.shape, bool)
        if last is None or stable_background_regions(last, now, last.mask, mask) < 8:
            self.background_rgb = rgb.copy()
            self.background_z = np.zeros_like(depth)
            return reject
        z = depth.astype(np.int32)
        old = last.depth_mm.astype(np.int32)
        noise = 3 + 0.003 * z
        prior = self.background_z.astype(np.int32)
        changed = (
            np.max(np.abs(rgb.astype(np.int16) - self.background_rgb), axis=2) > 24
        )
        background = mask & (prior > 0) & (z > 0) & (np.abs(prior - z) < noise)
        foreground = mask & (prior > 0) & (z > 0) & (z < prior - 3 * noise)
        y, x = np.nonzero(background & changed)
        if len(x):
            # Require several independent foreground ranges near this ray, with
            # appearance similar to the target now obscuring the background.
            votes = np.zeros(len(x), np.int32)
            height, width = mask.shape
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    yy = np.clip(y + dy, 0, height - 1)
                    xx = np.clip(x + dx, 0, width - 1)
                    inside = (y + dy == yy) & (x + dx == xx)
                    similar = (
                        np.max(np.abs(rgb[yy, xx].astype(np.int16) - rgb[y, x]), axis=1)
                        < 32
                    )
                    votes += (
                        inside
                        & foreground[yy, xx]
                        & (z[yy, xx] < z[y, x] - 3 * noise[y, x])
                        & similar
                    )
            reject[y[votes >= 3], x[votes >= 3]] = True
        stable = ~(last.mask | mask) & (old > 0) & (z > 0) & (np.abs(z - old) < noise)
        stable &= np.max(np.abs(rgb.astype(np.int16) - last.color_rgb), axis=2) < 16
        # Discard stale background readings whenever the exposed ray changes.
        self.background_z[~mask] = 0
        self.background_z[stable] = depth[stable]
        self.background_rgb[stable] = rgb[stable]
        return reject
