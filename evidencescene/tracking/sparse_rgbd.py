"""Object-mask RGB-D odometry with bounded reference storage."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SparsePoseEstimate:
    reference_frame: int | None
    current_from_initial: np.ndarray | None
    correspondences: int
    inliers: int
    reason: str


class SparseRgbdTracker:
    """Track one masked rigid object relative to the first successful reference."""

    def __init__(self, intrinsics, *, maximum_points=128, reference_interval=1):
        k = np.array(intrinsics, dtype=float, copy=True)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or not np.array_equal(k[2], [0, 0, 1]) or k[1, 0] != 0 or k[0, 1] != 0):
            raise ValueError("Expected rectified pinhole intrinsics")
        if type(maximum_points) is not int or maximum_points < 6:
            raise ValueError("Expected a feature budget of at least six")
        if type(reference_interval) is not int or reference_interval < 1:
            raise ValueError("Expected a positive reference interval")
        self._reference_interval = reference_interval
        self._anchor = None
        self._k = k
        self._maximum_points = maximum_points
        self._reference = None
        self._last_frame = None

    def step(self, frame_id, rgb, depth_m, mask):
        import cv2

        rgb, depth, mask = np.asarray(rgb), np.asarray(depth_m), np.asarray(mask)
        if type(frame_id) is not int or frame_id < 0 or (self._last_frame is not None and frame_id <= self._last_frame):
            raise ValueError("Expected increasing nonnegative frame indices")
        if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) == 0
                or depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.floating)
                or mask.shape != depth.shape or mask.dtype != bool):
            raise ValueError("Expected uint8 RGB, registered floating-point depth in metres, and a boolean mask")
        if self._reference is not None and self._reference[1].shape != depth.shape:
            raise ValueError("Image dimensions changed relative to the tracking reference")

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        support = mask & np.isfinite(depth) & (depth > 0)
        self._last_frame = frame_id
        reference = self._anchor or self._reference
        estimate = SparsePoseEstimate(None, np.eye(4), 0, 0, "initialized")
        if reference is not None:
            estimate = self._estimate(reference, gray, support)
            if estimate.current_from_initial is None and reference is not self._reference:
                estimate = self._estimate(self._reference, gray, support)
            if estimate.current_from_initial is None:
                return estimate

        pixels = cv2.goodFeaturesToTrack(gray, self._maximum_points, .01, 4, mask=support.astype(np.uint8))
        if pixels is not None and len(pixels) >= 6:
            xy = np.rint(pixels[:, 0]).astype(int)
            z = depth[xy[:, 1], xy[:, 0]]
            rays = np.column_stack((pixels[:, 0], np.ones(len(pixels)))) @ np.linalg.inv(self._k).T
            self._reference = frame_id, gray, pixels, rays * z[:, None], estimate.current_from_initial.copy()
            if self._reference_interval > 1 and (
                self._anchor is None or frame_id - self._anchor[0] >= self._reference_interval
                or estimate.reference_frame != self._anchor[0]
            ):
                self._anchor = self._reference
        elif reference is None:
            return SparsePoseEstimate(None, None, 0, 0, "insufficient_initial_features")
        return estimate

    def _estimate(self, reference, gray, support):
        import cv2

        reference_frame, old_gray, old_pixels, old_points, old_pose = reference
        uv, status, _ = cv2.calcOpticalFlowPyrLK(old_gray, gray, old_pixels, None)
        valid = status.ravel().astype(bool) & np.isfinite(uv[:, 0]).all(axis=1)
        ids = np.flatnonzero(valid)
        xy = np.rint(uv[ids, 0])
        inside = (xy >= 0).all(axis=1) & (xy < gray.shape[::-1]).all(axis=1)
        ids, xy = ids[inside], xy[inside].astype(int)
        ids = ids[support[xy[:, 1], xy[:, 0]]]
        count = len(ids)
        if count < 6:
            return SparsePoseEstimate(reference_frame, None, count, 0, "insufficient_correspondences")
        ok, rot, offset, accepted = cv2.solvePnPRansac(old_points[ids], uv[ids], self._k, None,
                                                       reprojectionError=2., flags=cv2.SOLVEPNP_EPNP)
        inliers = 0 if accepted is None else len(accepted)
        if not ok or inliers < 6 or not np.isfinite(rot).all() or not np.isfinite(offset).all():
            return SparsePoseEstimate(reference_frame, None, count, inliers, "unresolved_pose")
        delta = np.eye(4)
        delta[:3, :3], delta[:3, 3] = cv2.Rodrigues(rot)[0], offset[:, 0]
        pose = delta @ old_pose
        return SparsePoseEstimate(reference_frame, pose, count, inliers, "estimated")
