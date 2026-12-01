"""Check whether an earlier exterior surface is bleeding through the observed target."""
import hashlib

import cv2
import numpy as np


class _Reference:
    def __init__(self, frame):
        self.depth = frame.depth_mm
        self.exterior = cv2.dilate(np.asarray(frame.mask, np.uint8), np.ones((7, 7), np.uint8)) == 0
        self.gray = cv2.pyrDown(cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)).astype(np.float32)
        self.stamp = frame.color_timestamp_ns


def _stationary_quadrants(left, right):
    h, w = right.gray.shape
    agree = 0
    for y0, y1 in ((0, h//2), (h//2, h)):
        for x0, x1 in ((0, w//2), (w//2, w)):
            if min(y1-y0, x1-x0) < 16:
                continue
            crop = np.s_[y0:y1, x0:x1]
            outside = left.exterior[::2, ::2][crop] & right.exterior[::2, ::2][crop]
            if outside.mean() < .5:
                continue
            a, b = left.gray[crop], right.gray[crop]
            a = np.where(outside, a-a[outside].mean(), 0)
            b = np.where(outside, b-b[outside].mean(), 0)
            shift, response = cv2.phaseCorrelate(a, b)
            if response >= .3 and np.hypot(*shift) <= .5:
                agree += 1
    return agree


def _median_shifts(depth, kept, fold):
    shifts = []
    for side in (fold, ~fold):
        retained = kept & side
        if retained.sum() < 12:
            return None
        shifts.append(float(np.median(depth[side]) - np.median(depth[retained])))
    return shifts if min(shifts) >= 24 else None


class StationaryExteriorRanges:
    def __init__(self):
        self.first = self.previous = None

    def observe(self, frame, registration_depth):
        current = _Reference(frame)
        prior = [v for v in (self.first, self.previous) if v is not None]
        if self.first is self.previous and prior:
            prior.pop()
        if self.first is None:
            self.first = current
        self.previous = current
        y, x = np.nonzero((frame.mask > 0) & (registration_depth > 0))
        if not prior or len(x) < 24:
            return registration_depth, None
        z = registration_depth[y, x].astype(np.int32)
        fold = (x//7 + 2*(y//7)) % 4 == 0
        candidates = []
        for ref in prior:
            grid = np.s_[::8, ::8]
            a, b = ref.depth[grid], current.depth[grid]
            valid = ref.exterior[grid] & current.exterior[grid] & (a > 0) & (b > 0)
            if valid.sum() < 100 or (abs(a[valid].astype(np.int32)-b[valid]) <= 12).mean() < .8:
                continue
            outside = ref.depth[y, x]
            match = ref.exterior[y, x] & (outside > 0) & (abs(outside-z) <= 12)
            if match.any():
                candidates.append((ref, match))
        if not candidates:
            return registration_depth, None
        possible = np.logical_or.reduce([m for _, m in candidates])
        if (all(_median_shifts(z, ~m, fold) is None for _, m in candidates)
                and _median_shifts(z, ~possible, fold) is None):
            return registration_depth, None
        excluded = np.zeros(len(z), bool)
        sources = []
        for ref, match in candidates:
            quadrants = _stationary_quadrants(ref, current)
            if quadrants >= 3:
                excluded |= match
                sources.append(dict(color_timestamp_ns=str(ref.stamp), stationary_quadrants=quadrants))
        shifts = _median_shifts(z, ~excluded, fold)
        if shifts is None:
            return registration_depth, None
        selected = registration_depth.copy()
        selected[y[excluded], x[excluded]] = 0
        digest = hashlib.sha256(np.array([y[excluded], x[excluded]], dtype="<i4").tobytes())
        return selected, dict(method="stationary_exterior_depth_coincidences", sources=sources,
                              median_shifts_mm=shifts, excluded_pixels=int(excluded.sum()),
                              excluded_yx_sha256=digest.hexdigest())
