"""Relax the bounded graph of relative depth-backed crop registrations."""

import cv2
import numpy as np


def residual(reference, candidate, center):
    rotation = candidate[:3, :3] @ reference[:3, :3].T
    translation = (candidate[:3, :3] - reference[:3, :3]) @ center
    translation += candidate[:3, 3] - reference[:3, 3]
    return np.r_[cv2.Rodrigues(rotation)[0].ravel(), translation]


def compose(pose, step, center):
    updated = pose.copy()
    updated[:3, :3] = cv2.Rodrigues(step[:3])[0] @ pose[:3, :3]
    updated[:3, 3] += step[3:] + (pose[:3, :3] - updated[:3, :3]) @ center
    return updated


class AnchorGraph:
    def __init__(self):
        self.edges = {}
        self.poses = {}
        self.last_update = None

    def register(self, bank, view, target_index, pose, cells):
        if not bank or cells < 12:
            return pose
        nodes = {anchor[-1]: anchor[4] for anchor in bank}
        source = view[-1]
        self.edges = {
            (a, b): measurement
            for (a, b), measurement in self.edges.items()
            if a in nodes and (b in nodes or b == target_index)
        }
        if source not in nodes or not len(view[5][0]):
            return pose
        relative = pose @ np.linalg.inv(view[4])
        self.edges[source, target_index] = relative, cells
        for index, observed in nodes.items():
            self.poses.setdefault(index, observed)
        if self.last_update != target_index:
            self.last_update = target_index
            self.relax(nodes, bank[0][-1], np.median(view[5][0], axis=0))
        return relative @ self.poses[source]

    def relax(self, nodes, root, center):
        neighbors = {index: [] for index in nodes}
        for (a, b), (delta, cells) in self.edges.items():
            if b in nodes:
                neighbors[b].append((a, delta, cells))
                neighbors[a].append((b, np.linalg.inv(delta), cells))
        for _ in range(3):
            for index, links in neighbors.items():
                if index == root or not links:
                    continue
                current = self.poses[index]
                # Weak prior preserves the local gauge in disconnected components.
                step = 12 * residual(current, nodes[index], center)
                total = 12
                for neighbor, delta, cells in links:
                    error = residual(current, delta @ self.poses[neighbor], center)
                    weight = cells / max(1, np.linalg.norm(error[:3]) / .07 + np.linalg.norm(error[3:]) / .004)
                    step += weight * error
                    total += weight
                self.poses[index] = compose(current, step / total, center)
