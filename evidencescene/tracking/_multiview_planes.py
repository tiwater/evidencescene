"""Constrain pose by observed planar facets retained in the initial camera gauge."""

import cv2
import numpy as np


def observed_planes(mask, depth, intrinsics, seed):
    """Measure independent local normals and retain connected, flat surface patches."""
    left, top, width, height = cv2.boundingRect(mask)
    if min(width, height) < 12:
        return []
    stride = max(5, int(np.ceil(max(width, height) / 18)))
    u, v = np.meshgrid(np.arange(left, left + width, stride),
                       np.arange(top, top + height, stride))
    # A thin slab on a cylinder can pass a point-distance threshold. Measure
    # independent local normal directions before admitting the surface as flat.
    radius = max(2, stride // 2)
    off = np.unique(np.rint(np.linspace(-radius, radius, 7)).astype(int))
    ox, oy = np.meshgrid(off, off)
    x = (u.ravel()[:, None] + ox.ravel()).clip(0, depth.shape[1] - 1)
    y = (v.ravel()[:, None] + oy.ravel()).clip(0, depth.shape[0] - 1)
    z = depth[y, x]
    good = (z > 0) & (mask[y, x] > 0)
    valid = good.mean(1) > .9
    if valid.sum() < 6:
        return []
    xyz = np.stack(((x - intrinsics[0, 2]) / intrinsics[0, 0] * z,
                    (y - intrinsics[1, 2]) / intrinsics[1, 1] * z, z), axis=-1)
    centers = np.sum(xyz * good[..., None], axis=1) / np.maximum(good.sum(1), 1)[:, None]
    centered = (xyz - centers[:, None]) * good[..., None]
    values, basis = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    normals = basis[:, :, 0].copy()
    normals[np.sum(normals * centers, axis=1) > 0] *= -1
    valid &= values[:, 0] < .10 * values[:, 1]
    result = []
    while valid.sum() >= 6 and len(result) < 4:
        ids = np.flatnonzero(valid)
        n, c = normals[ids], centers[ids]
        offsets = c @ n.T - np.sum(c * n, axis=1)
        agree = (n @ n.T > np.cos(.20)) & (np.abs(offsets) < .003)
        best = np.argmax(agree.sum(0))
        if agree[:, best].sum() < 6:
            break
        support = np.zeros(len(valid), dtype=np.uint8)
        support[ids[agree[:, best]]] = 1
        _, labels = cv2.connectedComponents(support.reshape(u.shape), connectivity=8)
        cluster = np.flatnonzero(labels.ravel() == labels.ravel()[ids[best]])
        valid[cluster] = False
        if len(cluster) < 6:
            continue
        loc = centers[cluster]
        center = loc.mean(0)
        _, spread, axes = np.linalg.svd(loc - center, full_matrices=False)
        if spread[1] / np.sqrt(len(loc)) < .012:
            continue
        normal = axes[-1]
        tangent = (loc - center) @ axes[:2].T
        # Angular change across two standard deviations of measured support.
        gradient = np.linalg.lstsq(tangent, normals[cluster] - normals[cluster].mean(0),
                                   rcond=None)[0]
        if np.linalg.norm(2 * tangent.std(0)[:, None] * gradient, ord=2) > .10:
            continue
        result.append((-normal if normal @ center > 0 else normal, center))
    return result


class PlaneConstraints:
    def __init__(self):
        self.facets = []

    def refine(self, pose, mask, depth, k, frame_index):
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
        if matched:
            jac = np.vstack([np.eye(3) - np.outer(n, n) for n, _, _, _ in matched])
            rhs = np.concatenate([np.cross(n, m) for n, m, _, _ in matched])
            step = np.linalg.lstsq(jac, rhs, rcond=0.1)[0]
            delta = cv2.Rodrigues(
                step * min(0.55, 0.04 / max(np.linalg.norm(step), 1e-10))
            )[0]
            pivot = np.mean([point for _, point in measured], axis=0)
            pose = pose.copy()
            pose[:3, :3] = delta @ rotation
            pose[:3, 3] = pivot + delta @ (translation - pivot)
            normals = np.stack([n for _, n, _, _ in matched])
            distances = np.array(
                [n @ (p - pivot - delta @ (c - pivot)) for _, n, c, p in matched]
            )
            step = np.linalg.lstsq(normals, distances, rcond=0.25)[0]
            pose[:3, 3] += step * min(0.5, 0.003 / max(np.linalg.norm(step), 1e-10))
            rotation, translation = pose[:3, :3], pose[:3, 3]
        for n, c in novel[: 16 - len(self.facets)]:
            self.facets.append((rotation.T @ n, rotation.T @ (c - translation)))
        return pose
