"""Verify camera motion across a registration gap using independently tracked object ranges."""

from collections import deque

import cv2
import numpy as np

from ._foreground_flow_gauge import verify_motion
from ._multiview_registration import lift, transform
from ._scene_motion_link import SceneMotionLink
from ._temporal_bearing_recovery import TargetView, tracked_points


def corroborate(ranges, seeds, pixels, k, camera_motion, current_ranges):
    """Check exterior-camera PnP against a separate foreground-only calibrated pose."""
    cells = np.floor_divide(seeds, 16).astype(int)
    train = cells.sum(axis=1) % 2 == 0
    if train.sum() < 12 or (~train).sum() < 6:
        return None
    confirmed = verify_motion(ranges, seeds, pixels, k, camera_motion)
    if confirmed is None:
        return None
    xyz = lift(ranges[:, :2], ranges[:, 2] * .001, k)
    ok, r, t, keep = cv2.solvePnPRansac(xyz[train], pixels[train], k, None,
                                        iterationsCount=160, reprojectionError=2.,
                                        flags=cv2.SOLVEPNP_EPNP)
    if not ok or keep is None or len(keep) < 10:
        return None
    ids = np.flatnonzero(train)[keep.ravel()]
    r, t = cv2.solvePnPRefineLM(xyz[ids], pixels[ids], k, None, r, t)
    target_motion = np.eye(4)
    target_motion[:3, :3], target_motion[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    projected = transform(xyz[~train], target_motion)
    if np.any(projected[:, 2] <= 0):
        return None
    homogeneous = projected @ k.T
    error = np.linalg.norm(homogeneous[:, :2] / homogeneous[:, 2:] - pixels[~train], axis=1)
    if np.median(error) > 2 or np.mean(error <= 4) < .8:
        return None
    independent = transform(xyz, target_motion)
    predicted = transform(xyz, camera_motion)
    disagreement = float(np.median(np.linalg.norm(independent-predicted, axis=1)))
    angle = np.rad2deg(np.arccos(np.clip((np.trace(target_motion[:3,:3].T @ camera_motion[:3,:3])-1)/2, -1, 1)))
    observed = current_ranges > 0
    if disagreement >= .015 or angle >= 5:
        return None
    if observed.sum() >= 6 and np.median(abs(predicted[observed, 2] - current_ranges[observed]*.001)) > .015:
        return None
    return dict(**confirmed, object_fit_inliers=len(keep), held_out_object_median_px=float(np.median(error)),
                measured_current_checks=int(observed.sum()), rotation_disagreement_deg=float(angle),
                target_disagreement_m=disagreement)


class MeasuredCameraView:
    def __init__(self, frame, pose, index, quality):
        self.frame, self.pose, self.index = frame, pose.copy(), index
        self.quality = quality
        self.background = None
        self.target = None
        self.seeds = None
        self.ranges = None

    def propose(self, frame, view, get_model):
        if self.seeds is None:
            self.target = TargetView.read(self.frame, self.index, None)
            self.seeds = np.empty((0, 2), np.float32)
            if self.target is not None:
                seeds = self.target.seed(self.seeds)
                ranges = self.target.sample(seeds)
                x, y = np.rint(ranges[:, :2]).astype(int).T
                h, w = self.frame.mask.shape
                good = (ranges[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
                good &= self.frame.mask[y.clip(0, h-1), x.clip(0, w-1)] > 0
                self.seeds, self.ranges = seeds[good], ranges[good]
        if len(self.seeds) < 18:
            return None
        if self.background is None:
            self.background = SceneMotionLink(self.frame, cuda=True)
        fit = self.background.estimate_background(frame)
        if fit is None:
            return None
        relative = np.linalg.inv(fit[0])
        dst, good = tracked_points(self.target, view, self.seeds, get_model())
        current = view.sample(dst[good])
        x, y = np.rint(current[:, :2]).astype(int).T
        h, w = frame.mask.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        inside &= frame.mask[y.clip(0, h-1), x.clip(0, w-1)] > 0
        support = corroborate(self.ranges[good][inside], self.seeds[good][inside], current[inside,:2],
                              frame.intrinsics, relative, current[inside,2])
        if support is None:
            return None
        from ._context_rgbd_flow import WEIGHTS_SHA256

        return relative @ self.pose, dict(method="scene_motion_corroborated_by_object_pose",
            source_hash=self.frame.evidence_hash, target_hash=frame.evidence_hash,
            source_frame_index=self.index, flow_weights_sha256=WEIGHTS_SHA256, **fit[3], **support)


class SceneSupportedReentry:
    """Keep only the last measured camera and best measured view of two time windows."""
    def __init__(self):
        self.windows = deque(maxlen=2)
        self.latest = None

    def observe(self, frame, pose, index):
        quality = int(np.count_nonzero((frame.mask > 0) & (frame.depth_mm > 0)))
        if quality < 18:
            return
        self.latest = MeasuredCameraView(frame, pose, index, quality)
        if not self.windows or self.windows[-1].index // 16 != index // 16:
            self.windows.append(self.latest)
        elif quality > self.windows[-1].quality:
            self.windows[-1] = self.latest

    def recover(self, frame, index, get_model):
        if self.latest is None or self.latest.index >= index:
            return None
        current = TargetView.read(frame, index, None)
        if current is None:
            return None
        visited = set()
        for anchor in (self.latest, *reversed(self.windows)):
            if anchor.index in visited:
                continue
            visited.add(anchor.index)
            result = anchor.propose(frame, current, get_model)
            if result is not None:
                return result
        return None
