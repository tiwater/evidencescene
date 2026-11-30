"""Pose refinement by corresponding visible depth-backed edges in nearby raw views."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ._multiview_registration import (
    PatchKeyframes,
    _cross3,
    lift,
    transform,
    distance,
    calibrated_crop,
)


def edge_samples(img, mask, depth, k):
    # Separate intensity edges inside the object from the segmentation silhouette.
    interior = cv2.Canny(img, 27, 70) > 0
    smoothed = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0.75)
    gy, gx = np.gradient(smoothed)
    contour = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    inside = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    outline = cv2.GaussianBlur(mask.astype(np.float32), (7, 7), 1.4)
    oy, ox = np.gradient(outline)
    edges = (inside & interior) | (contour > 0)
    y, x = np.nonzero(edges & (depth > 0))
    uv = np.column_stack((x, y))
    normals = np.column_stack(
        (
            np.where(inside[y, x], gx[y, x], ox[y, x]),
            np.where(inside[y, x], gy[y, x], oy[y, x]),
        )
    )
    normals /= np.maximum(1e-6, np.linalg.norm(normals, axis=1, keepdims=True))
    points = lift(uv, depth[y, x], k)
    return uv, normals, points, inside[y, x]


def refine_edge_pose(pose, sources, measurement, k):
    uv, norm, points, inside = measurement
    if len(uv) < 24 or not sources:
        return pose
    src, kind = map(np.concatenate, zip(*sources))
    if len(src) < 24:
        return pose
    trees = {}
    for interior in (True, False):
        idx = np.flatnonzero(inside == interior)
        if len(idx) > 3:
            trees[interior] = cKDTree(uv[idx]), idx
    for _ in range(4):
        p = transform(src, pose)
        pixel = p[:, :2] / np.maximum(0.01, p[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
        matches = []
        ids = []
        for interior, (tree, index) in trees.items():
            original = np.flatnonzero(kind == interior)
            if not len(original):
                continue
            dist, nearest = tree.query(pixel[original], k=1)
            j = index[nearest]
            ok = (dist < 5) & (np.abs(points[j, 2] - p[original, 2]) < 0.015)
            matches.extend(j[ok])
            ids.extend(original[ok])
        if len(ids) < 40:
            break
        ids = np.asarray(ids)
        matches = np.asarray(matches)
        q = p[ids]
        n = norm[matches]
        d = (n * (pixel[ids] - uv[matches])).sum(1)
        jxy = n * k.diagonal()[:2] / q[:, 2:]
        grad = np.column_stack((jxy, -(jxy * q[:, :2]).sum(1) / q[:, 2]))
        center = q.mean(0)
        q_centered = q - center
        jac = np.column_stack((_cross3(q_centered, grad), grad))
        weight = 1 / np.sqrt(1 + (d / 1.5) ** 2)
        # Anchor out-of-plane motion with the independent local depth estimate.
        dz = (q[:, 2] - points[matches, 2]) / 0.004
        gz = np.zeros_like(q)
        gz[:, 2] = 1 / 0.004
        jz = np.column_stack((_cross3(q_centered, gz), gz))
        w = 1 / np.sqrt(1 + dz**2)
        matrix = np.vstack((jac * weight[:, None], jz * w[:, None]))
        step = np.linalg.lstsq(matrix, -np.r_[d * weight, dz * w], rcond=1e-6)[0]
        if np.linalg.norm(step[:3]) > 0.07 or np.linalg.norm(step[3:]) > 0.005:
            break
        rot = cv2.Rodrigues(step[:3])[0]
        delta = np.eye(4)
        delta[:3, :3] = rot
        delta[:3, 3] = center + step[3:] - rot @ center
        pose = delta @ pose
    return pose


class EdgeKeyframes(PatchKeyframes):
    def __init__(self):
        super().__init__()
        self.edges = []
        self.refine_edges = refine_edge_pose

    def matches(self, view, prediction, image, mask, depth, k, mask_bounds=None):
        result = super().matches(view, prediction, image, mask, depth, k, mask_bounds)
        if view is self.last:
            self._flow_landmarks = result
        return result

    def update_rgbd(self, rgb, depth_mm, mask, intrinsics):
        self._flow_landmarks = None
        previous = self.last
        pose = super().update_rgbd(rgb, depth_mm, mask, intrinsics)
        observation = self._flow_landmarks
        self._flow_landmarks = None
        if pose is None or observation is None or self.last is previous:
            return pose
        points, pixels, depths = observation
        if not len(points):
            return pose
        camera = transform(points, pose)
        good = (camera[:, 2] > 0) & (np.abs(camera[:, 2] - depths) < 0.007)
        projection = camera[:, :2] / np.maximum(camera[:, 2:], 0.01)
        projection = projection * intrinsics.diagonal()[:2] + intrinsics[:2, 2]
        good &= np.linalg.norm(projection - pixels, axis=1) < 2.5
        if not good.any():
            return pose
        points, pixels = points[good], pixels[good]
        # Keep the original 3-D landmark for corners that survived forward/backward
        # flow and still agree with the final pose and the measured foreground depth.
        distances, indices = cKDTree(self.last.pixels).query(pixels)
        order = np.argsort(distances, kind="stable")
        used = set()
        for source in order:
            if distances[source] > 1.2:
                break
            target = indices[source]
            if target not in used:
                self.last.pixels[target] = pixels[source]
                self.last.landmarks[target] = points[source]
                used.add(target)
        return pose

    def track_observation(self, gray, mask, depth, intrinsics):
        previous = self.pose.copy()
        pose = super().track_observation(gray, mask, depth, intrinsics)
        if pose is None:
            return None
        if mask.sum() < 20:
            return pose
        if self._last_crop is not None and self._last_crop[0] == self.frame_index:
            gray, mask, depth, k = self._last_crop[1]
        else:
            gray, mask, depth, k = calibrated_crop(gray, mask, depth, intrinsics)
        obs = edge_samples(gray, mask, depth, k)
        views = sorted(self.edges, key=lambda v: distance(v[0], pose))
        selected = [
            (src, kind) for rot, src, kind, _ in views[:2] if distance(rot, pose) < 0.20
        ]
        new = self.refine_edges(pose, selected, obs, k)
        correction = np.linalg.inv(new) @ pose
        if self.last.pose is pose:
            self.last.landmarks = transform(self.last.landmarks, correction)
            pts, colors = self.last.dense
            updated = transform(pts, correction)
            updated.setflags(write=False)
            self.last.dense = updated, colors
            self.last.pose = new
        if self.recent_match is not None and self.recent_match[4] is pose:
            old = self.recent_match
            pts, colors = old[5]
            updated = transform(pts, correction)
            updated.setflags(write=False)
            self.recent_match = (
                *old[:4],
                new,
                (updated, colors),
                old[6],
            )
            if self.bank and self.bank[-1] is old:
                self.bank[-1] = self.recent_match
        if (
            len(obs[0]) >= 24
            and len(self.edges) < 64
            and (not views or distance(views[0][0], new) > 0.12)
        ):
            edge_pts = transform(obs[2], np.linalg.inv(new))
            edge_kind = np.ascontiguousarray(obs[3], dtype=np.uint8)
            edge_pts.setflags(write=False)
            edge_kind.setflags(write=False)
            self.edges.append(
                (
                    new,
                    edge_pts,
                    edge_kind,
                    self.frame_index - 1,
                )
            )
        self.pose, self.velocity = new, new @ np.linalg.inv(previous)
        return new

    def retained_anchor_indices(self):
        yield from super().retained_anchor_indices()
        for anchor in self.edges:
            yield anchor[-1]
