"""Register multiple raw RGB-D views to canonical landmarks using sparse optical flow."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class View:
    image: np.ndarray
    pixels: np.ndarray
    landmarks: np.ndarray
    pose: np.ndarray
    raw: tuple | None = None
    dense: tuple | None = None


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def lift(uv, depth, k):
    return np.column_stack(((uv - k[:2, 2]) / k.diagonal()[:2], np.ones(len(uv)))) * depth[:, None]


def rigid(src, dst):
    a, b = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - a).T @ (dst - b))
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = r, b - r @ a
    return pose


def distance(a, b):
    return np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1))


class LandmarkViews:
    def __init__(self, refine=False, recover=False):
        self.recover = recover
        self.refine = refine
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.views = []
        self.last = None
        self.pose = np.eye(4)
        self.velocity = np.eye(4)

    def make_view(self, image, mask, depth, k, pose):
        corners = cv2.goodFeaturesToTrack(image, 200, 0.004, 4, mask=mask)
        if corners is None:
            return None
        uv = corners[:, 0]
        x, y = np.rint(uv).astype(int).T
        z = depth[y, x]
        keep = (z > 0) & np.isfinite(z)
        if keep.sum() < 6:
            return None
        xyz = lift(uv[keep], z[keep], k)
        view = View(image, uv[keep], transform(xyz, np.linalg.inv(pose)), pose)
        if self.refine:
            from direct_alignment import samples
            view.dense = samples(image, mask, depth, k, pose)
            view.raw = (image, mask, depth)
        return view

    def matches(self, view, prediction, image, mask, depth, k):
        src = view.pixels
        xyz = transform(view.landmarks, prediction)
        guess = (xyz[:, :2] / np.maximum(0.01, xyz[:, 2:]) * k.diagonal()[:2] + k[:2, 2]).astype(np.float32)
        opts = dict(winSize=(17, 17), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        dst, forward, _ = cv2.calcOpticalFlowPyrLK(view.image, image, src, guess, **opts)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(image, view.image, dst, src.copy(), **opts)
        x, y = np.rint(dst).astype(int).T
        valid = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
        x, y = x.clip(0, image.shape[1]-1), y.clip(0, image.shape[0]-1)
        valid &= (forward.ravel() > 0) & (reverse.ravel() > 0) & (np.linalg.norm(back-src, axis=1) < 1.2)
        valid &= (mask[y,x] > 0) & (depth[y,x] > 0)
        return view.landmarks[valid], dst[valid], depth[y[valid], x[valid]]

    def update(self, frame):
        image = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        depth = frame.depth_mm * 0.001
        mask = cv2.erode((frame.mask > 0).astype(np.uint8), np.ones((5,5), np.uint8))
        k = frame.intrinsics
        if self.last is None:
            self.last = self.make_view(image, mask, depth, k, self.pose)
            if self.last is None:
                return None
            self.views.append(self.last)
            return self.pose
        prediction = self.velocity @ self.pose
        ranked = sorted(self.views, key=lambda v: distance(v.pose, prediction))
        selected = [self.last] + [v for v in ranked[:3] if v is not self.last and distance(v.pose, prediction) < 0.85]
        matches = [self.matches(v, prediction, image, mask, depth, k) for v in selected]
        src, uv, z = (np.concatenate(a) for a in zip(*matches))
        pose = self._fit(src, uv, z, k)
        if self.refine and pose is None:
            from replay import register
            delta = register(self.last.raw, (image, mask, depth), k, self.flow)
            if delta is not None:
                pose = delta @ self.last.pose
        if self.recover and pose is None:
            from direct_alignment import recover_pose
            pose = recover_pose(self.last, self.velocity, image, mask, depth, k)
        if pose is None:
            self.velocity = np.eye(4)
            return None
        if self.refine:
            from direct_alignment import direct
            pose = direct(pose, [v.dense for v in selected], image, mask, depth, k)
        self.velocity = pose @ np.linalg.inv(self.pose)
        self.pose = pose
        view = self.make_view(image, mask, depth, k, pose)
        if view is not None:
            self.last = view
            if min(distance(v.pose, pose) for v in self.views) > .18 and len(self.views) < 48:
                self.views.append(view)
        return pose

    def _fit(self, src, uv, z, k):
        if len(src) < 8:
            return None
        ok, r, t, inliers = cv2.solvePnPRansac(src, uv, k, None, iterationsCount=120, reprojectionError=2.5, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < 8:
            return None
        dst = lift(uv, z, k)
        keep = inliers.ravel()
        # Depth rejects features that crossed an occluding boundary. Estimate the
        # translation and rotation together using only locally supported pairs.
        residual = np.linalg.norm(src[keep] @ cv2.Rodrigues(r)[0].T + t.ravel() - dst[keep], axis=1)
        keep = keep[residual <= max(.009, np.median(residual) + .004)]
        if len(keep) < 8:
            return None
        pose = rigid(src[keep], dst[keep])
        for cutoff in (.012, .007):
            err = np.linalg.norm(transform(src, pose) - dst, axis=1)
            keep = np.flatnonzero(err < cutoff)
            if len(keep) < 8:
                return None
            pose = rigid(src[keep], dst[keep])
        return pose
