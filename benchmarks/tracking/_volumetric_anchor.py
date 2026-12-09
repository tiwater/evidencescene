"""Bounded projective TSDF with Lab luminance/chrominance fields for object-frame pose anchoring."""

from __future__ import annotations

import cv2
import numpy as np

from ._multiview_registration import distance, lift, sparse_normal_terms, transform


class VolumetricAnchor:
    """Fixed-size 72^3 object-frame TSDF + Lab appearance field with CPU/CUDA parity.

    Each distinct viewpoint (`distance > 0.13 rad`, capped at 64 views) receives one equal
    vote in the shared volume so long stationary segments cannot drown out early views.
    During refinement, surface color gradients are projected tangentially to the TSDF normal,
    weighted by across-view variance, and per-frame illumination bias is Schur-complemented.
    """

    side = 72
    max_views = 64
    min_view_separation_rad = 0.13
    max_iterations = 3

    def __init__(self, *, accelerator=None, volume_gate="off"):
        self.volume_gate = volume_gate
        self._accelerator = accelerator
        self._cp = None
        if accelerator is not None:
            import cupy as cp

            self._cp = cp
        self._xp = self._cp if self._cp is not None else np
        self.views: list[np.ndarray] = []
        self.pitch: float = 0.0
        self.origin = None
        self.weight = None
        self.field = None
        self.color = None
        self.square = None
        self.positions = None
        self._bits = None
        self._signs = None
        self._init_static_tables()

    def _enter_cuda(self):
        if self._accelerator is None:
            return None
        return self._accelerator.device, self._cp.cuda.using_allocator(
            self._accelerator.pool.malloc
        )

    def _init_static_tables(self):
        xp = self._xp
        if self._accelerator is not None:
            dev, alloc = self._enter_cuda()
            with dev, alloc:
                self._bits = xp.indices((2, 2, 2), dtype=xp.int32).reshape(3, -1).T
                self._signs = (self._bits * 2 - 1).astype(xp.float32)
        else:
            self._bits = np.indices((2, 2, 2), dtype=np.int32).reshape(3, -1).T
            self._signs = (self._bits * 2 - 1).astype(np.float32)

    def reset(self):
        self.views.clear()
        self.pitch = 0.0
        self.origin = None
        self.weight = None
        self.field = None
        self.color = None
        self.square = None
        self.positions = None

    def close(self):
        self.reset()
        self._bits = None
        self._signs = None
        self._accelerator = None
        self._cp = None
        self._xp = np

    def initialize(self, points: np.ndarray) -> bool:
        if len(points) < 40:
            return False
        lo, hi = np.percentile(points, [2, 98], axis=0)
        span = float(np.max(hi - lo))
        if not np.isfinite(span) or span < 1e-4:
            return False
        self.pitch = max(0.0015, 2.0 * span / self.side)
        origin_np = ((hi + lo) * 0.5 - self.pitch * (self.side - 1) * 0.5).astype(
            np.float32
        )
        shape = (self.side,) * 3
        xp = self._xp
        if self._accelerator is not None:
            dev, alloc = self._enter_cuda()
            with dev, alloc:
                if self._bits is None:
                    self._bits = xp.indices((2, 2, 2), dtype=xp.int32).reshape(3, -1).T
                    self._signs = (self._bits * 2 - 1).astype(xp.float32)
                self.origin = xp.asarray(origin_np, dtype=xp.float32)
                self.weight = xp.zeros(shape, dtype=xp.float32)
                self.field = xp.zeros_like(self.weight)
                self.color = xp.zeros((*shape, 3), dtype=xp.float32)
                self.square = xp.zeros_like(self.color)
                indices = xp.indices(shape, dtype=xp.float32).reshape(3, -1).T
                self.positions = self.origin + indices * np.float32(self.pitch)
        else:
            if self._bits is None:
                self._bits = np.indices((2, 2, 2), dtype=np.int32).reshape(3, -1).T
                self._signs = (self._bits * 2 - 1).astype(np.float32)
            self.origin = origin_np
            self.weight = np.zeros(shape, dtype=np.float32)
            self.field = np.zeros_like(self.weight)
            self.color = np.zeros((*shape, 3), dtype=np.float32)
            self.square = np.zeros_like(self.color)
            indices = np.indices(shape, dtype=np.float32).reshape(3, -1).T
            self.positions = self.origin + indices * np.float32(self.pitch)
        return True

    def _integrate_impl(self, pose, image, mask, depth, k):
        xp = self._xp
        measured = xp.asarray(np.where(mask, depth, 0.0), dtype=xp.float32)
        rot = np.asarray(pose[:3, :3], dtype=np.float32)
        trans = np.asarray(pose[:3, 3], dtype=np.float32)
        px = self.positions[:, 0]
        py = self.positions[:, 1]
        pz = self.positions[:, 2]
        cx = px * rot[0, 0] + py * rot[0, 1] + pz * rot[0, 2] + trans[0]
        cy = px * rot[1, 0] + py * rot[1, 1] + pz * rot[1, 2] + trans[1]
        z = px * rot[2, 0] + py * rot[2, 1] + pz * rot[2, 2] + trans[2]
        inv_z = np.float32(1.0) / xp.maximum(z, np.float32(0.001))
        x = xp.rint(cx * inv_z * np.float32(k[0, 0]) + np.float32(k[0, 2])).astype(
            xp.int32
        )
        y = xp.rint(cy * inv_z * np.float32(k[1, 1]) + np.float32(k[1, 2])).astype(
            xp.int32
        )
        h, w = measured.shape
        yc = xp.clip(y, 0, h - 1)
        xc = xp.clip(x, 0, w - 1)
        observed = measured[yc, xc]
        residual = observed - z
        valid = (
            (x >= 0)
            & (x < w)
            & (y >= 0)
            & (y < h)
            & (z > 0.0)
            & (observed > 0.0)
            & (xp.abs(residual) < np.float32(4.0 * self.pitch))
        )
        weight = self.weight.ravel()
        field = self.field.ravel()
        inv_next = np.float32(1.0) / (weight + np.float32(1.0))
        field += xp.where(valid, (residual - field) * inv_next, np.float32(0.0))
        observed_color = xp.asarray(image, dtype=xp.float32)[yc, xc]
        valid_col = valid[:, None]
        inv_next_col = inv_next[:, None]
        for values, measurement in (
            (self.color, observed_color),
            (self.square, observed_color * observed_color),
        ):
            flat = values.reshape(-1, 3)
            flat += xp.where(
                valid_col, (measurement - flat) * inv_next_col, np.float32(0.0)
            )
        weight += valid.astype(xp.float32)

    def integrate(self, pose, image, mask, depth, k):
        if self._accelerator is not None:
            dev, alloc = self._enter_cuda()
            with dev, alloc:
                self._integrate_impl(pose, image, mask, depth, k)
        else:
            self._integrate_impl(pose, image, mask, depth, k)

    def _linearize_impl(self, points_np, pivot_np, observed_color_np):
        xp = self._xp
        points = xp.asarray(points_np, dtype=xp.float32)
        pivot = xp.asarray(pivot_np, dtype=xp.float32)
        observed_color = xp.asarray(observed_color_np, dtype=xp.float32)
        pitch = np.float32(self.pitch)
        grid = (points - self.origin) / pitch
        lower = xp.floor(grid).astype(xp.int32)
        frac = grid - lower
        indices = xp.clip(lower[:, None, :] + self._bits[None, :, :], 0, self.side - 1)
        coords = (indices[:, :, 0], indices[:, :, 1], indices[:, :, 2])
        values = self.field[coords]
        factors = xp.where(
            self._bits[None, :, :] > 0, frac[:, None, :], np.float32(1.0) - frac[:, None, :]
        )
        blend = factors[:, :, 0] * factors[:, :, 1] * factors[:, :, 2]
        residual = (values * blend).sum(1)
        grad = xp.stack(
            [
                (
                    values
                    * self._signs[None, :, i]
                    * factors[:, :, (i + 1) % 3]
                    * factors[:, :, (i + 2) % 3]
                ).sum(1)
                / pitch
                for i in range(3)
            ],
            axis=1,
        )
        valid = ((lower >= 0) & (lower < self.side - 1)).all(1)
        valid &= (self.weight[coords] > 0).all(1) & (
            xp.abs(residual) < np.float32(2.0 * self.pitch)
        )
        norm = xp.linalg.norm(grad, axis=1)
        valid &= (norm > np.float32(0.3)) & (norm < np.float32(5.0))
        valid_f = valid.astype(xp.float32)
        radius = float(self.pitch * self.side / 4.0)
        inv_radius = np.float32(1.0 / radius)
        centered = points - pivot
        jac = xp.column_stack((xp.cross(centered, grad) * inv_radius, grad))
        weight = valid_f / (np.float32(1.0) + (residual / pitch) ** 2)
        packed = xp.column_stack((jac, residual))
        normal = ((packed * weight[:, None])[:, :, None] * packed[:, None, :]).sum(0)
        moments = self.square[coords]
        channels = self.color[coords]
        norm2 = xp.maximum(norm * norm, np.float32(0.01))
        ids = xp.asarray([0, 1, 2, 3, 4, 5, 7], dtype=xp.int32)
        for idx, noise in enumerate((12.0, 6.0, 6.0)):
            color = channels[:, :, idx]
            predicted = (color * blend).sum(1)
            variance = xp.maximum(
                np.float32(0.0), (moments[:, :, idx] * blend).sum(1) - predicted * predicted
            )
            sigma = xp.sqrt(np.float32(noise * noise) + variance)
            gradient = xp.stack(
                [
                    (
                        color
                        * self._signs[None, :, i]
                        * factors[:, :, (i + 1) % 3]
                        * factors[:, :, (i + 2) % 3]
                    ).sum(1)
                    / pitch
                    for i in range(3)
                ],
                axis=1,
            )
            gradient -= grad * ((gradient * grad).sum(1) / norm2)[:, None]
            gain = pitch / sigma
            gradient *= gain[:, None]
            difference = predicted - observed_color[:, idx]
            w_photo = valid_f / (np.float32(1.0) + (difference / sigma) ** 2)
            jac_p = xp.column_stack(
                (
                    xp.cross(centered, gradient) * inv_radius,
                    gradient,
                    gain,
                    difference * gain,
                )
            )
            photo = ((jac_p * w_photo[:, None])[:, :, None] * jac_p[:, None, :]).sum(0)
            schur = photo[xp.ix_(ids, ids)] - (
                photo[ids, 6][:, None] * photo[6, ids][None, :]
            ) / xp.maximum(photo[6, 6], np.float32(1e-12))
            normal += schur * np.float32(1.0 / 3.0)
        if self._cp is not None:
            return normal.get().astype(np.float64), int(valid.sum().get()), radius
        return normal.astype(np.float64), int(valid.sum()), radius

    def linearize(self, points_np, pivot_np, observed_color_np):
        if self._accelerator is not None:
            dev, alloc = self._enter_cuda()
            with dev, alloc:
                return self._linearize_impl(points_np, pivot_np, observed_color_np)
        return self._linearize_impl(points_np, pivot_np, observed_color_np)

    def refine(self, pose, rgb, mask, depth, k, *, sparse=None):
        mask_u8 = np.ascontiguousarray(mask > 0, dtype=np.uint8)
        interior = cv2.erode(mask_u8, np.ones((3, 3), np.uint8))
        y, x = np.nonzero((interior[::2, ::2] > 0) & (depth[::2, ::2] > 0))
        if len(x) < 40:
            return pose
        x, y = 2 * x, 2 * y
        image = cv2.GaussianBlur(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab).astype(np.float32), (3, 3), 0.8
        )
        observed_color = np.ascontiguousarray(image[y, x], dtype=np.float32)
        camera = lift(np.column_stack((x, y)), depth[y, x], k)
        inverse = np.linalg.inv(pose)
        if not self.views:
            if not self.initialize(transform(camera, inverse)):
                return pose
        else:
            for _ in range(self.max_iterations):
                points = transform(camera, inverse)
                center = points.mean(0)
                normal, count, radius = self.linearize(points, center, observed_color)
                if count < max(40, 0.20 * len(points)):
                    break
                step = np.linalg.lstsq(normal[:6, :6], -normal[:6, 6], rcond=0.025)[0]
                angle = step[:3] / radius
                shift = step[3:]
                angle_norm = float(np.linalg.norm(angle))
                shift_norm = float(np.linalg.norm(shift))
                if not np.isfinite(angle_norm) or not np.isfinite(shift_norm):
                    break
                scale = min(
                    0.65,
                    0.03 / max(angle_norm, 1e-12),
                    0.003 / max(shift_norm, 1e-12),
                )
                rot = cv2.Rodrigues((angle * scale).astype(np.float64))[0]
                delta = np.eye(4)
                delta[:3, :3] = rot
                delta[:3, 3] = center + shift * scale - rot @ center
                inverse = delta @ inverse
                if angle_norm * scale < 5e-4 and shift_norm * scale < 1e-4:
                    break
            candidate = np.linalg.inv(inverse)
            if self.volume_gate == "correspondences" and sparse is not None and len(sparse[0]):
                # Evaluate both poses on the same feature tracks before mutating the map.
                # The sparse residuals use the tracker’s existing pixel and range scales.
                _, old_residual = sparse_normal_terms(sparse, pose, pose[:3, 3])
                _, new_residual = sparse_normal_terms(sparse, candidate, candidate[:3, 3])
                if not (new_residual @ new_residual <= old_residual @ old_residual):
                    return pose
            pose = candidate
        if len(self.views) < self.max_views and all(
            distance(v, pose) > self.min_view_separation_rad for v in self.views
        ):
            if self.views and self.volume_gate != "off":
                # Check the actual insertion pose, including the final GN step.
                points = transform(camera, inverse)
                _, count, _ = self.linearize(points, points.mean(0), observed_color)
                if count < max(40, 0.20 * len(points)):
                    return pose
            self.integrate(pose, image, interior, depth, k)
            self.views.append(pose.copy())
        return pose
