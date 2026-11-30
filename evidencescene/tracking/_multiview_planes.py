"""Constrain pose by observed planar facets retained in the initial camera gauge."""

import cv2
import numpy as np


def observed_planes(mask, depth, intrinsics, seed):
    """Fit a bounded number of planes from the current registered foreground."""
    y, x = np.nonzero((mask > 0) & (depth > 0))
    if len(x) < 100:
        return []
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(x), min(len(x), 1600), replace=False)
    pixels = np.column_stack((x[indices], y[indices]))
    xy = (pixels - intrinsics[:2, 2]) / intrinsics.diagonal()[:2]
    points = (
        np.column_stack((xy, np.ones(len(xy)))) * depth[y[indices], x[indices], None]
    )
    minimum = max(80, len(points) * 0.075)
    planes = []
    for _ in range(4):
        if len(points) < minimum:
            break
        a, b, c = points[rng.integers(0, len(points), (3, 80))]
        normals = np.cross(b - a, c - a)
        sizes = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(sizes[:, None], 1e-10)
        inliers = np.abs(points @ normals.T - (normals * a).sum(1)) < 0.003
        votes = inliers.sum(0)
        votes[sizes < 1e-5] = 0
        best = np.argmax(votes)
        if votes[best] < minimum:
            break
        support = points[inliers[:, best]]
        center = support.mean(0)
        _, singular, axes = np.linalg.svd(support - center, full_matrices=False)
        if (
            singular[1] / np.sqrt(len(support)) > 0.009
            and singular[2] / singular[1] < 0.16
        ):
            normal = axes[-1]
            planes.append((-normal if normal @ center > 0 else normal, center))
        points = points[~inliers[:, best]]
    return planes


class PlaneConstraints:
    def __init__(self):
        self.facets = []

    def refine(self, pose, mask, depth, k, frame_index, local_matches):
        measured = observed_planes(mask, depth, k, frame_index)
        if not measured:
            return pose
        rotation, translation = pose[:3, :3], pose[:3, 3]
        predicted = [(rotation @ n, rotation @ c + translation) for n, c in self.facets]
        matched, novel = [], []
        for normal, point in measured:
            best = None
            for n, c in predicted:
                angle = np.arccos(np.clip(n @ normal, -1, 1))
                if (
                    angle < 0.23
                    and abs((point - c) @ normal) < 0.012
                    and (best is None or angle < best[0])
                ):
                    best = angle, n, c
            if best is not None:
                matched.append((best[1], normal, best[2], point))
            elif all(
                abs(normal @ n) < 0.94 or abs((point - c) @ normal) > 0.025
                for n, c in predicted
            ):
                novel.append((normal, point))
        weight = 1.0
        if local_matches is not None and matched:
            xyz, uv, z = local_matches
            predicted_xyz = xyz @ rotation.T + translation
            pixel = (
                predicted_xyz[:, :2]
                / np.maximum(0.01, predicted_xyz[:, 2:])
                * k.diagonal()[:2]
                + k[:2, 2]
            )
            valid = (np.linalg.norm(pixel - uv, axis=1) < 1.5) & (
                np.abs(predicted_xyz[:, 2] - z) < 0.006
            )
            cells = np.unique(np.floor(uv[valid] / 6), axis=0)
            weight = max(0.0, 1 - len(cells) / 64)
        if matched and weight > 0:
            jac = np.vstack([np.eye(3) - np.outer(n, n) for n, _, _, _ in matched])
            rhs = np.concatenate([np.cross(n, m) for n, m, _, _ in matched])
            step = np.linalg.lstsq(jac, rhs, rcond=0.1)[0]
            delta = cv2.Rodrigues(
                step * weight * min(0.55, 0.04 / max(np.linalg.norm(step), 1e-10))
            )[0]
            pivot = np.mean([point for _, point in measured], axis=0)
            pose = pose.copy()
            pose[:3, :3] = delta @ rotation
            pose[:3, 3] = pivot + delta @ (translation - pivot)
            rotation, translation = pose[:3, :3], pose[:3, 3]
        for n, c in novel[: 16 - len(self.facets)]:
            self.facets.append((rotation.T @ n, rotation.T @ (c - translation)))
        return pose
