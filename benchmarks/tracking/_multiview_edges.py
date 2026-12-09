"""Pose refinement by corresponding visible depth-backed edges in nearby raw views."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ._multiview_registration import (
    SPARSE_EDGE_WEIGHT,
    PatchKeyframes,
    _cross3,
    lift,
    rebase_dense,
    sparse_normal_terms,
    transform,
    distance,
    calibrated_crop,
)


def edge_samples(img, mask, depth, k):
    # Separate intensity edges inside the object from the segmentation silhouette.
    interior = cv2.Canny(img, 27, 70) > 0
    smoothed = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0.75)
    gy, gx = np.gradient(smoothed)
    contour = (mask - cv2.erode(mask, np.ones((3, 3), np.uint8))) > 0
    inside = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    outline = cv2.GaussianBlur(mask.astype(np.float32), (7, 7), 1.4)
    oy, ox = np.gradient(outline)
    if np.any(contour):
        cy, cx = np.nonzero(contour & (depth > 0))
        if len(cx):
            nx, ny = -ox[cy, cx], -oy[cy, cx]
            inv_len = 1.0 / np.maximum(1e-6, np.hypot(nx, ny))
            nx, ny = nx * inv_len, ny * inv_len
            zin = depth[cy, cx]
            h, w = depth.shape
            px1 = np.rint(cx + nx * 4.0).astype(int).clip(0, w - 1)
            py1 = np.rint(cy + ny * 4.0).astype(int).clip(0, h - 1)
            px2 = np.rint(cx + nx * 7.0).astype(int).clip(0, w - 1)
            py2 = np.rint(cy + ny * 7.0).astype(int).clip(0, h - 1)
            z1, z2 = depth[py1, px1], depth[py2, px2]
            occluded = (
                (mask[py1, px1] == 0)
                & (mask[py2, px2] == 0)
                & (z1 > 0)
                & (z2 > 0)
                & (z1 < zin - 0.016)
                & (z2 < zin - 0.016)
                & (np.abs(z2 - z1) < 0.008)
            )
            contour[cy[occluded], cx[occluded]] = False
    edges = (inside & interior) | contour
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


def _edge_reference(measurement, k, pose, oriented):
    _, normal, camera, interior = measurement
    points = transform(camera, np.linalg.inv(pose))
    if oriented:
        # An image tangent perpendicular to the signed intensity gradient.
        # Lift its direction on a constant-depth plane, then store it in the gauge.
        tangent = np.column_stack((
            -normal[:, 1] / k[0, 0], normal[:, 0] / k[1, 1], np.zeros(len(points)),
        ))
        points = np.column_stack((points, tangent @ pose[:3, :3]))
    kinds = np.ascontiguousarray(interior, dtype=np.uint8)
    points.setflags(write=False)
    kinds.setflags(write=False)
    return points, kinds


def _oriented_neighbors(tree, index, projected, physical, tangent, normals, k):
    # At most 81 integer pixels can lie strictly within a five-pixel radius.
    count = min(81, len(index))
    distance_px, neighbors = tree.query(projected, k=count, distance_upper_bound=5)
    nearest = index[np.minimum(neighbors, len(index) - 1)]
    tangent_xy = (tangent[:, :2] - physical[:, :2] * (tangent[:, 2:] / np.maximum(0.01, physical[:, 2:])))
    tangent_xy *= k.diagonal()[:2]
    normal = np.column_stack((tangent_xy[:, 1], -tangent_xy[:, 0]))
    normal /= np.sqrt(np.sum(normal * normal, axis=1, keepdims=True) + 1e-18)
    alignment = np.einsum("ijk,ik->ij", normals[nearest], normal)
    distance_px = np.where(alignment >= 0.7071, distance_px, np.inf)
    best = distance_px.min(axis=1)
    # Raster order breaks equidistant ties, as in the CUDA window search.
    chosen = np.where(distance_px == best[:, None], nearest, len(normals)).min(axis=1)
    return best, chosen


def refine_edge_pose(pose, sources, measurement, k, sparse=None):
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
        p = transform(src[:, :3], pose)
        pixel = p[:, :2] / np.maximum(0.01, p[:, 2:]) * k.diagonal()[:2] + k[:2, 2]
        matches = []
        ids = []
        for interior, (tree, index) in trees.items():
            original = np.flatnonzero(kind == interior)
            if not len(original):
                continue
            if src.shape[1] == 6:
                tangent = src[original, 3:] @ pose[:3, :3].T
                dist, j = _oriented_neighbors(
                    tree, index, pixel[original], p[original], tangent, norm, k
                )
            else:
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
        rows = [jac * weight[:, None], jz * w[:, None]]
        rhs = [d * weight, dz * w]
        sparse_terms = sparse_normal_terms(sparse, pose, center, SPARSE_EDGE_WEIGHT)
        if sparse_terms is not None:
            rows.append(sparse_terms[0])
            rhs.append(sparse_terms[1])
        matrix = np.vstack(rows)
        step = np.linalg.lstsq(matrix, -np.concatenate(rhs), rcond=1e-6)[0]
        if np.linalg.norm(step[:3]) > 0.07 or np.linalg.norm(step[3:]) > 0.005:
            break
        rot = cv2.Rodrigues(step[:3])[0]
        delta = np.eye(4)
        delta[:3, :3] = rot
        delta[:3, 3] = center + step[3:] - rot @ center
        pose = delta @ pose
    return pose


class EdgeKeyframes(PatchKeyframes):
    def __init__(self, *, oriented_texture=False):
        super().__init__()
        self.oriented_texture = oriented_texture
        self.edges = []
        self.volume = None
        self.refine_edges = refine_edge_pose

    def _color_crop(self, k, intrinsics, shape):
        if self._raw_color is None:
            return None
        transform_2x3 = (k @ np.linalg.inv(intrinsics))[:2]
        return cv2.warpAffine(
            self._raw_color,
            transform_2x3,
            (shape[1], shape[0]),
            flags=cv2.INTER_CUBIC,
        )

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
        if self.oriented_texture:
            interior = obs[3]
            obs = tuple(values[interior] for values in obs)
        if self._bridged_this_frame:
            if len(obs[0]) >= 24:
                edge_pts, edge_kind = _edge_reference(obs, k, pose, self.oriented_texture)
                self.edges = [(pose, edge_pts, edge_kind, self.frame_index - 1)]
            else:
                self.edges = []
            if self.volume is not None:
                self.volume.reset()
                crop = self._color_crop(k, intrinsics, gray.shape)
                if crop is not None:
                    self.volume.refine(pose, crop, mask, depth, k)
            self.pose, self.velocity = pose, pose @ np.linalg.inv(previous)
            return pose
        views = sorted(self.edges, key=lambda v: distance(v[0], pose))
        limit, angle = (4, 0.45) if self.oriented_texture else (2, 0.20)
        selected = [
            (src, kind) for rot, src, kind, _ in views[:limit] if distance(rot, pose) < angle
        ]
        new = (
            self.refine_edges(
                pose, selected, obs, k, sparse=self._frame_sparse_inliers
            )
            if self._frame_sparse_inliers is not None
            else self.refine_edges(pose, selected, obs, k)
        )
        if self.volume is not None and not self._sparse_init_forced:
            crop = self._color_crop(k, intrinsics, gray.shape)
            if crop is not None:
                new = self.volume.refine(
                    new, crop, mask, depth, k, sparse=self._frame_sparse_inliers
                )
        correction = np.linalg.inv(new) @ pose
        if self.last.pose is pose:
            self.last.landmarks = transform(self.last.landmarks, correction)
            self.last.dense = rebase_dense(self.last.dense, correction)
            self.last.pose = new
        if self.recent_match is not None and self.recent_match[4] is pose:
            old = self.recent_match
            self.recent_match = (
                *old[:4],
                new,
                rebase_dense(old[5], correction),
                old[6],
            )
            if self.bank and self.bank[-1] is old:
                self.bank[-1] = self.recent_match
        if (
            len(obs[0]) >= 24
            and len(self.edges) < 64
            and (not views or distance(views[0][0], new) > 0.12)
        ):
            edge_pts, edge_kind = _edge_reference(obs, k, new, self.oriented_texture)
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
