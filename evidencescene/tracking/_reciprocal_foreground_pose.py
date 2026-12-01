"""Recover a missing pose from reciprocal metric fits to two earlier observed targets."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from ._context_rgbd_flow import crop
from ._exterior_range_flow import _dense_pair, _sample
from ._temporal_bearing_pose import pose_fit, project


@dataclass
class ForegroundCrop:
    image: np.ndarray
    scale: float
    origin: np.ndarray


@dataclass
class ForegroundSource:
    index: int
    digest: str
    pose: np.ndarray
    crop: ForegroundCrop
    pixels: np.ndarray
    colors: np.ndarray
    depths: np.ndarray

    @classmethod
    def observe(cls, frame, index, pose):
        region = crop(frame)
        if region is None:
            return None
        y, x = np.nonzero(frame.mask)
        if len(y) > 16_384:
            keep = np.linspace(0, len(y) - 1, 16_384, dtype=int)
            x, y = x[keep], y[keep]
        return cls(index, frame.evidence_hash, pose.copy(), ForegroundCrop(*region),
                   np.column_stack((x, y)).astype(np.float32),
                   frame.color_rgb[y, x], frame.depth_mm[y, x])


def matched_points(source, current, frame, model):
    return _points_from_flow(source, current, frame, *_dense_pair(source.crop, current, model))


def _points_from_flow(source, current, frame, forward, reverse):
    p = source.pixels
    start = p * source.crop.scale + source.crop.origin
    end = start + _sample(forward, start)
    destination = (end - current.origin) / current.scale
    back = (end + _sample(reverse, end) - source.crop.origin) / source.crop.scale
    closure = np.linalg.norm(back - p, axis=1)
    x, y = np.rint(destination).astype(int).T
    height, width = frame.mask.shape
    inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
    x, y = x.clip(0, width - 1), y.clip(0, height - 1)
    photo = np.max(np.abs(source.colors.astype(int) - frame.color_rgb[y, x]), axis=1)
    valid = inside & (frame.mask[y, x] > 0) & (closure < 1.2) & (photo < 45)
    valid &= np.all((end >= 0) & (end < current.image.shape[0] - 1), axis=1)
    selected = np.flatnonzero(valid)
    px, py = p.astype(int).T
    cells = (py // 3) * ((width + 2) // 3) + px // 3
    order = selected[np.lexsort((photo[selected], closure[selected], cells[selected]))]
    keep = order[np.unique(cells[order], return_index=True)[1]]
    return p[keep], destination[keep], source.depths[keep], frame.depth_mm[y[keep], x[keep]]


def _screen_group(sources, current, frame, model):
    """Check up to four candidate views together before serial metric confirmation."""
    images = np.stack([image for source in sources for image in (source.crop.image, current.image)])
    rgb = torch.from_numpy(images).to("cuda").permute(0, 3, 1, 2).contiguous().float() / 127.5 - 1
    reverse = rgb.reshape(len(sources), 2, *rgb.shape[1:]).flip(1).reshape_as(rgb)
    with torch.inference_mode():
        flow = model(rgb, reverse, num_flow_updates=12)[-1].permute(0, 2, 3, 1).cpu().numpy()
    paired = flow.reshape(len(sources), 2, *flow.shape[1:])
    admitted = []
    for source, directions in zip(sources, paired, strict=True):
        matches = _points_from_flow(source, current, frame, *directions)
        if metric_motion(frame.intrinsics, *matches) is not None:
            admitted.append(source)
    return admitted


def _screen_sources(sources, current, frame, model):
    ordered = list(sources)
    for start in range(0, len(ordered), 4):
        group = ordered[start:start + 4]
        if len(group) > 1:
            try:
                group = _screen_group(group, current, frame, model)
            except torch.cuda.OutOfMemoryError:
                # A device that can track one pair may lack room for four.
                pass
        yield from group


def fit_partition(points, depths, pixels, k, fold):
    measured = depths > 0
    train, test = measured & fold, measured & ~fold
    if min(train.sum(), test.sum()) < 6:
        return None
    pose = pose_fit(points[train], pixels[train], k)
    if pose is None:
        return None
    predicted, z = project(points[test], pose, k)
    support = float(np.mean((np.linalg.norm(predicted - pixels[test], axis=1) < 2.5) & (z > 0)))
    if support < .8:
        return None
    return pose, support


def disagreement(a, b, center):
    cosine = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return angle, float(np.linalg.norm(((a - b) @ np.r_[center, 1.0])[:3]))


def metric_motion(k, p, q, source_depth, target_depth):
    if min(np.count_nonzero(source_depth), np.count_nonzero(target_depth)) < 12:
        return None
    inv = np.linalg.inv(k)
    def lift(pixels, depth):
        rays = np.column_stack((pixels, np.ones(len(depth)))) @ inv.T
        return rays * (depth.astype(float) * .001)[:, None]
    a, b = lift(p, source_depth), lift(q, target_depth)
    x, y = np.rint(p).astype(int).T
    held = (x // 7 + 2 * (y // 7)) % 4 == 0
    transforms, fractions = [], []
    for fold in (held, ~held):
        forward = fit_partition(a, source_depth, q, k, fold)
        backward = fit_partition(b, target_depth, p, k, ~fold)
        if forward is None or backward is None:
            return None
        transforms.extend((forward[0], np.linalg.inv(backward[0])))
        fractions.extend((forward[1], backward[1]))
    center = np.median(a[source_depth > 0], axis=0)
    for i, first in enumerate(transforms):
        for second in transforms[:i]:
            angle, distance = disagreement(first, second, center)
            if angle > 5 or distance > .010:
                return None
    return transforms[0], center, fractions


class ReciprocalForegroundRecovery:
    def __init__(self):
        self.sources = deque(maxlen=16)

    def update(self, frame, index, pose, get_model, metric_pending=False):
        while self.sources and index - self.sources[0].index > 16:
            self.sources.popleft()
        if pose is not None:
            source = ForegroundSource.observe(frame, index, pose)
            if source is not None:
                self.sources.append(source)
            return None
        if metric_pending or len(self.sources) < 2 or self.sources[-1].index - self.sources[0].index < 4:
            return None
        cropped = crop(frame)
        if cropped is None:
            return None
        current = ForegroundCrop(*cropped)
        model = get_model()
        preferred = []
        remaining = []
        for source in self.sources:
            group = preferred if index - source.index in (1, 2, 4, 8, 16) else remaining
            group.append(source)
        proposals = []
        if len(preferred) >= 2 and preferred[-1].index - preferred[0].index >= 4:
            proposals = self._proposals(preferred, current, frame, model)
            result = self._corroborate(proposals, frame.evidence_hash)
            if result is not None or not remaining:
                return result
        else:
            remaining = self.sources
        survivors = _screen_sources(remaining, current, frame, model)
        proposals.extend(self._proposals(survivors, current, frame, model))
        return self._corroborate(proposals, frame.evidence_hash)

    @staticmethod
    def _proposals(sources, current, frame, model):
        proposals = []
        for source in sources:
            matches = matched_points(source, current, frame, model)
            fit = metric_motion(frame.intrinsics, *matches)
            if fit is None:
                continue
            motion, center, fractions = fit
            object_center = np.linalg.solve(source.pose, np.r_[center, 1.0])[:3]
            witness = dict(source_frame=source.index, source_hash=source.digest,
                           source_pose=source.pose.tolist(), current_from_source=motion.tolist(),
                           held_inlier_fractions=fractions, matched_pixels=len(matches[0]))
            proposals.append((min(fractions), source.index, motion @ source.pose, object_center, witness))
        return proposals

    @staticmethod
    def _corroborate(proposals, target_hash):
        proposals.sort(key=lambda item: (-item[0], -item[1]))
        for j, (_, idx, candidate, center, witness) in enumerate(proposals):
            for _, other_idx, alternate, other_center, other_witness in proposals[j + 1:]:
                if abs(idx - other_idx) < 4:
                    continue
                angle, distance = disagreement(candidate, alternate, (center + other_center) / 2)
                if angle <= 5 and distance <= .010:
                    return candidate, dict(method="reciprocal_foreground_depth_pose",
                                           target_hash=target_hash, witnesses=[witness, other_witness],
                                           center_distance_m=distance, angle_deg=angle)
        return None
