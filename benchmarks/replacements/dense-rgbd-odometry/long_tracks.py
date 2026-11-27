"""Track persistent metric landmarks across consecutive images and raw-view revisits."""

import cv2
import numpy as np

from experimental_views import (
    LandmarkViews,
    lift,
    supported_depth,
    transform,
    distance,
    direct,
)


class LongTracks(LandmarkViews):
    def __init__(self):
        super().__init__(refine=True, recover=True, conditioned=True)
        self.uv = np.empty((0, 2), np.float32)
        self.xyz = np.empty((0, 3))
        self.age = np.empty(0, int)
        self.image = None
        self.focus = None

    def follow(self, image, mask, depth, k, prediction):
        xyz = transform(self.xyz, prediction)
        guess = (
            xyz[:, :2] / np.maximum(0.01, xyz[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
        ).astype("float32")
        opts = dict(winSize=(11, 11), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        dst, ok, _ = cv2.calcOpticalFlowPyrLK(self.image, image, self.uv, guess, **opts)
        back, rv, _ = cv2.calcOpticalFlowPyrLK(
            image, self.image, dst, self.uv.copy(), **opts
        )
        u, v = np.rint(dst).astype(int).T
        good = (u >= 0) & (v >= 0) & (u < image.shape[1]) & (v < image.shape[0])
        u, v = u.clip(0, image.shape[1] - 1), v.clip(0, image.shape[0] - 1)
        good &= (
            (ok.ravel() > 0)
            & (rv.ravel() > 0)
            & (np.linalg.norm(back - self.uv, axis=1) < 0.8)
        )
        good &= (mask[v, u] > 0) & (depth[v, u] > 0)
        return dst[good], self.xyz[good], self.age[good] + 1, depth[v[good], u[good]]

    def seed(self, image, mask, depth, k, pose):
        free = mask.copy()
        for u, v in np.rint(self.uv).astype(int):
            cv2.circle(free, (u, v), 3, 0, -1)
        corners = cv2.goodFeaturesToTrack(
            image,
            maxCorners=250,
            qualityLevel=0.001,
            minDistance=3,
            mask=free,
            blockSize=3,
        )
        if corners is None:
            return
        uv = corners[:, 0]
        u, v = np.rint(uv).astype(int).T
        valid = depth[v, u] > 0
        xyz = lift(uv[valid], depth[v[valid], u[valid]], k)
        self.xyz = np.vstack((self.xyz, transform(xyz, np.linalg.inv(pose))))
        self.uv = np.vstack((self.uv, uv[valid]))
        self.age = np.r_[self.age, np.zeros(len(xyz), int)]

    def update(self, frame):
        last = self.pose.copy()
        motion = self.velocity.copy()
        pose = super().update(frame)
        image = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
        mask, depth = supported_depth(frame.mask, frame.depth_mm * 0.001)
        k = frame.intrinsics
        if len(self.uv):
            uv, obj, age, z = self.follow(
                image, mask, depth, k, motion @ last if pose is None else pose
            )
            independent = self._fit(obj, uv, z, k)
            if independent is not None:
                err = np.linalg.norm(
                    transform(obj, independent) - lift(uv, z, k), axis=1
                )
                stable = (err < 0.007) & (age >= 3)
                if stable.sum() >= 8:
                    precise = self._fit(obj[stable], uv[stable], z[stable], k)
                    if precise is not None:
                        independent = precise
                if pose is None or distance(independent, pose) < 0.5:
                    old = pose
                    pose = independent
                    if (
                        self.focus is not None
                        and distance(self.focus.pose, pose) < 0.35
                    ):
                        pose = direct(pose, [self.focus.dense], image, mask, depth, k)
                    if old is not None and self.last.pose is old:
                        correct = np.linalg.inv(pose) @ old
                        self.last.landmarks = transform(self.last.landmarks, correct)
                        points, colors = self.last.dense
                        self.last.dense = transform(points, correct), colors
                        self.last.pose = pose
                    self.pose, self.velocity = pose, pose @ np.linalg.inv(last)
            if pose is not None:
                residual = np.linalg.norm(transform(obj, pose) - lift(uv, z, k), axis=1)
                ok = residual < 0.009
                self.uv, self.xyz, self.age = uv[ok], obj[ok], age[ok]
        if pose is not None:
            self.seed(image, mask, depth, k, pose)
            self.image = image
            if self.frame_index % 12 == 1:
                self.focus = self.last
        return pose
