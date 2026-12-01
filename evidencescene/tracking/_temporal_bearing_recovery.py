"""Bounded foreground point history for recovery after an independently published pose."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from ._temporal_bearing_pose import propose


@dataclass
class TargetView:
    index: int
    digest: str
    image: np.ndarray
    mask: np.ndarray
    origin: np.ndarray
    scale: float
    depth: np.ndarray
    sensor_offset: np.ndarray
    pose: np.ndarray | None

    @classmethod
    def read(cls, frame, index, pose):
        mask = np.asarray(frame.mask, np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        if min(w, h) < 3:
            return None
        scale = 144.0 / max(w, h)
        center = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
        origin = 95.5 - scale * center
        affine = np.column_stack((np.eye(2) * scale, origin))
        image = cv2.warpAffine(frame.color_rgb, affine, (192, 192))
        cropped = cv2.warpAffine(mask, affine, (192, 192), flags=cv2.INTER_NEAREST)
        left, top = max(0, x - 2), max(0, y - 2)
        depth = frame.depth_mm[top : y + h + 2, left : x + w + 2].copy()
        return cls(
            index,
            frame.evidence_hash,
            image,
            cropped,
            origin,
            scale,
            depth,
            np.array([left, top]),
            None if pose is None else pose.copy(),
        )

    def seed(self, used):
        interior = cv2.erode(self.mask, np.ones((3, 3), np.uint8)) > 0
        y, x = np.nonzero(interior)
        if not len(x):
            return np.empty((0, 2), np.float32)
        cells = (y // 8) * 24 + x // 8
        strength = cv2.cornerMinEigenVal(
            cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY), 5
        )[y, x]
        order = np.lexsort((-strength, cells))
        first = order[np.unique(cells[order], return_index=True)[1]]
        if used.size:
            px, py = np.clip(used.astype(int), 0, 191).T
            first = first[~np.isin(cells[first], (py // 8) * 24 + px // 8)]
        return np.column_stack((x[first], y[first])).astype(np.float32)

    def sample(self, points):
        uv = (points - self.origin) / self.scale
        x, y = (np.rint(uv).astype(int) - self.sensor_offset).T
        valid = (
            (x >= 0) & (y >= 0) & (x < self.depth.shape[1]) & (y < self.depth.shape[0])
        )
        z = np.zeros(len(points), np.uint16)
        z[valid] = self.depth[y[valid], x[valid]]
        return np.column_stack((uv, z))


def tracked_points(previous, view, points, model):
    import torch

    images = (
        torch.from_numpy(np.stack((previous.image, view.image)))
        .cuda()
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 127.5
        - 1
    )
    with torch.inference_mode():
        flows = (
            model(images, images.flip(0), num_flow_updates=12)[-1]
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )

    def sample(flow, pixels):
        return cv2.remap(flow, pixels[:, 0:1], pixels[:, 1:2], cv2.INTER_LINEAR)[:, 0]

    new = points + sample(flows[0], points)
    x, y = np.rint(new).astype(int).T
    inside = (x >= 0) & (y >= 0) & (x < 192) & (y < 192)
    reverse = new + sample(flows[1], new)
    valid = (
        inside
        & (view.mask[y.clip(0, 191), x.clip(0, 191)] > 0)
        & (np.linalg.norm(reverse - points, axis=1) < 1.25)
    )
    return new, valid


class PointHistory:
    def __init__(self):
        self.previous = None
        self.keys = np.empty(0, int)
        self.points = np.empty((0, 2), np.float32)
        self.measured = deque(maxlen=12)
        self.latest_pose_index = None

    def observe(self, view, get_model):
        points, keys = self.points, self.keys
        if self.previous is not None and len(points):
            new, keep = tracked_points(self.previous, view, points, get_model())
            keep &= view.index - (keys // 1024) <= 64
            keys, points = keys[keep], new[keep]
        if not view.index % 3 or len(points) < 12:
            seed = view.seed(points)
            keys = np.r_[keys, view.index * 1024 + np.arange(len(seed))]
            points = np.vstack((points, seed))
        values = view.sample(points)
        if view.pose is not None:
            self.latest_pose_index = view.index
            self.measured.append((keys, values, view.pose, view.digest))
        self.keys, self.points, self.previous = keys, points, view
        return keys, values


class TemporalBearingRecovery:
    def __init__(self):
        self.recent = deque(maxlen=12)
        self.active = None

    def update(self, frame, index, pose, get_model):
        if self.recent and self.recent[-1].index + 1 != index:
            self.recent.clear()
            self.active = None
        if pose is None and self.active is None and not self.recent:
            return None
        view = TargetView.read(frame, index, pose)
        if view is None:
            self.recent.clear()
            self.active = None
            return None
        if pose is not None:
            self.recent.append(view)
            self.active = None
            return None
        if self.active is None:
            if sum(v.pose is not None for v in self.recent) < 3:
                self.recent.append(view)
                return None
            self.active = PointHistory()
            for old in self.recent:
                self.active.observe(old, get_model)
        if index - self.active.latest_pose_index > 64:
            self.active = None
            self.recent.clear()
            return None
        self.recent.append(view)
        keys, values = self.active.observe(view, get_model)
        measured = [(k, v, m) for k, v, m, _ in self.active.measured]
        estimate = propose(measured, keys, values, frame.intrinsics)
        if estimate is None:
            return None
        result, checks = estimate
        return result, dict(
            method="temporal_foreground_bearings",
            source_hashes=[h for _, _, _, h in self.active.measured],
            target_hash=view.digest,
            **checks,
        )
