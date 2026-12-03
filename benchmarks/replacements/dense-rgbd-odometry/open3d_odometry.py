"""Foreground RGB-D odometry comparator using Open3D's default hybrid pyramid."""

import numpy as np
import open3d as o3d


class Open3DObjectOdometry:
    def __init__(self, device):
        self.device = o3d.core.Device("CUDA:0" if device == "cuda" else "CPU:0")
        self.previous = None
        self.pose = np.eye(4)
        self.intrinsics = None

    def update(self, frame):
        depth = np.where(frame.mask, frame.depth_mm, 0).astype(np.uint16)
        if not np.any(depth):
            return None
        image = o3d.t.geometry.Image
        tensor = o3d.core.Tensor.from_numpy
        target = o3d.t.geometry.RGBDImage(
            image(tensor(frame.color_rgb).to(self.device)), image(tensor(depth).to(self.device)))
        if self.previous is None:
            self.intrinsics = tensor(np.ascontiguousarray(frame.intrinsics, dtype=np.float64))
        else:
            try:
                result = o3d.t.pipelines.odometry.rgbd_odometry_multi_scale(
                    self.previous, target, self.intrinsics, depth_scale=1000.)
            except RuntimeError as exc:
                if "Singular 6x6 linear system" in str(exc):
                    return None
                raise
            relative = result.transformation.cpu().numpy()
            if not (result.fitness > 0 and np.all(np.isfinite(relative))):
                return None
            # The object mask converts source-to-target odometry into the
            # object's relative displacement in the camera coordinate system.
            self.pose = relative @ self.pose
        self.previous = target
        return self.pose.copy()
