"""Register an observable, texture-poor surface to its immutable first depth view."""

import cv2
import numpy as np
from scipy.spatial import cKDTree


def sample_surface(depth_mm, mask, k):
    y, x = np.nonzero(mask)
    if len(x) < 80:
        return None
    support = cv2.erode(
        mask.astype(np.uint8),
        np.ones((7, 7), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    y, x = np.nonzero(support)
    if not len(x):
        return None
    idx = np.linspace(0, len(x) - 1, min(6000, len(x)), dtype=int)
    y, x = y[idx], x[idx]

    def points(dx, dy):
        z = depth_mm[y + dy, x + dx].astype(float) * 0.001
        return np.column_stack(
            ((x + dx - k[0, 2]) * z / k[0, 0], (y + dy - k[1, 2]) * z / k[1, 1], z)
        )

    center = points(0, 0)
    valid = center[:, 2] > 0
    normal_scales = []
    for radius in (1, 3):

        def derivative(horizontal):
            total = np.zeros_like(center)
            count = np.zeros(len(center), dtype=int)
            for offset in (-1, 0, 1):
                if horizontal:
                    left, right = points(-radius, offset), points(radius, offset)
                else:
                    left, right = points(offset, -radius), points(offset, radius)
                usable = (left[:, 2] > 0) & (right[:, 2] > 0)
                usable &= (
                    np.maximum(
                        np.abs(left[:, 2] - center[:, 2]),
                        np.abs(right[:, 2] - center[:, 2]),
                    )
                    < 0.012
                )
                total[usable] += right[usable] - left[usable]
                count += usable
            return total, count

        dx, cx = derivative(True)
        dy, cy = derivative(False)
        normal = np.cross(dx, dy)
        norm = np.linalg.norm(normal, axis=1)
        valid &= (cx >= 2) & (cy >= 2) & (norm > 1e-10)
        normal_scales.append(normal / np.maximum(norm[:, None], 1e-10))
    normals = normal_scales[-1]
    # A quantized smooth surface can look fully constrained when normals are
    # estimated at only one pixel scale. Bound the perturbation of the Jacobian.
    if valid.sum() >= 60:
        xyz = center[valid]
        relative = xyz - xyz.mean(axis=0)
        relative /= max(1e-6, np.sqrt(np.mean((relative**2).sum(axis=1))))
        matrices = [
            np.column_stack((np.cross(relative, n[valid]), n[valid]))
            for n in normal_scales
        ]
        uncertainty = np.linalg.norm(matrices[0] - matrices[1], ord=2)
        if np.linalg.svd(matrices[1], compute_uv=False)[-1] <= uncertainty:
            return None
    if valid.sum() < 60:
        return None
    return center[valid], normals[valid]


def system(points, normals):
    center = points.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum((points - center) ** 2, axis=1)))
    if scale < 1e-4:
        return None
    jac = np.column_stack((np.cross((points - center) / scale, normals), normals))
    if np.linalg.svd(jac, compute_uv=False)[-1] < 0.035 * np.sqrt(len(points)):
        return None
    return jac, center, scale


class DepthCapture:
    def __init__(self):
        self.reference = None
        self.pose = np.eye(4)

    def update(self, depth, mask, k):
        measured = sample_surface(depth, mask, k)
        if measured is None:
            return None
        points, normals = measured
        if self.reference is None:
            if system(points, normals) is None:
                return None
            self.reference = (points, normals, cKDTree(points))
            return self.pose.copy()
        ref, directions, tree = self.reference
        pose = self.pose.copy()
        # Register current samples to the original observed surface.
        for radius in (0.025, 0.016, 0.010, 0.007, 0.005, 0.005):
            p = (points - pose[:3, 3]) @ pose[:3, :3]
            d, idx = tree.query(p)
            ok = (d < radius) & (
                ((normals @ pose[:3, :3]) * directions[idx]).sum(axis=1) > 0.7
            )
            if ok.sum() < max(60, 0.35 * len(points)):
                return None
            pos = p[ok]
            normal = directions[idx[ok]]
            geometry = system(pos, normal)
            if geometry is None:
                return None
            jac, center, scale = geometry
            residual = ((pos - ref[idx[ok]]) * normal).sum(axis=1)
            weight = (1 + (residual / 0.003) ** 2) ** -0.5
            step = np.linalg.lstsq(
                jac * weight[:, None], -residual * weight, rcond=None
            )[0]
            if (
                np.linalg.norm(step[:3]) / scale > 0.18
                or np.linalg.norm(step[3:]) > 0.018
            ):
                return None
            rot = cv2.Rodrigues(step[:3] / scale)[0]
            delta = np.eye(4)
            delta[:3, :3] = rot
            delta[:3, 3] = center + step[3:] - rot @ center
            pose = pose @ np.linalg.inv(delta)
        p = (points - pose[:3, 3]) @ pose[:3, :3]
        d, idx = tree.query(p)
        if (
            np.mean(
                (d < 0.004)
                & (((normals @ pose[:3, :3]) * directions[idx]).sum(axis=1) > 0.8)
            )
            < 0.55
        ):
            return None
        self.pose = pose
        return pose.copy()
