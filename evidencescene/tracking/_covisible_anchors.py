"""Align retained raw views using feature identities confirmed by later observations."""
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ._multiview_registration import rigid, transform


def camera_points(view):
    return transform(view.landmarks, view.pose)


class AnchorAdjustment:
    def __init__(self):
        self.votes = {}
        self.links = {}

    def observe_pair(self, a, b):
        ia, va, indexes_a, pixels_a = a
        ib, vb, indexes_b, pixels_b = b
        if min(len(pixels_a), len(pixels_b)) < 8:
            return
        dist, nearest = cKDTree(pixels_b).query(pixels_a)
        reverse = cKDTree(pixels_a).query(pixels_b)[1]
        keep = (dist < 1.5) & (reverse[nearest] == np.arange(len(dist)))
        votes = self.votes.setdefault((ia, ib), {})
        for left, right in zip(indexes_a[keep], indexes_b[nearest[keep]]):
            key = int(left), int(right)
            votes[key] = min(8, votes.get(key, 0) + 1)
        if len(votes) < 8:
            return
        # Retain one reciprocal feature identity per raw corner. Later sightings
        # can resolve transient ambiguity without duplicating a camera measurement.
        pairs = sorted(votes, key=lambda pair: (-votes[pair], pair))
        used_a, used_b, correspondences = set(), set(), []
        for left, right in pairs:
            if left not in used_a and right not in used_b:
                used_a.add(left)
                used_b.add(right)
                correspondences.append((left, right))
        if len(correspondences) < 8:
            return
        left, right = np.asarray(correspondences).T
        src = camera_points(va)[left]
        dst = camera_points(vb)[right]
        initial = vb.pose @ np.linalg.inv(va.pose)
        valid = np.linalg.norm(transform(src, initial) - dst, axis=1) < .015
        for cutoff in (.008, .005):
            if valid.sum() < 8:
                return
            estimate = rigid(src[valid], dst[valid])
            valid = np.linalg.norm(transform(src, estimate) - dst, axis=1) < cutoff
        if valid.sum() < 8 or valid.mean() < .55:
            return
        support = src[valid] - src[valid].mean(0)
        spread = np.linalg.svd(support, compute_uv=False) / np.sqrt(len(support))
        if spread[1] < .006:
            return
        self.links[ia, ib] = rigid(src[valid], dst[valid]), min(valid.sum(), 64)

    def update(self, views, seen):
        if len(views) < 2 or len(seen) < 2:
            return
        indices = {id(v): i for i, v in enumerate(views)}
        observations = sorted((indices[id(v)], v, ids, uv) for v, ids, uv in seen
                              if id(v) in indices)
        for a, b in combinations(observations, 2):
            if a[0] != b[0]:
                self.observe_pair(a, b)
        if not self.links:
            return
        # Each link is measured in the original camera frames and remains valid
        # after a canonical pose changes. The initial camera fixes the gauge.
        pivot = np.median(views[0].landmarks, axis=0)
        neighbors = [[] for _ in views]
        for (a, b), (delta, weight) in self.links.items():
            neighbors[b].append((delta @ views[a].pose, weight))
            neighbors[a].append((np.linalg.inv(delta) @ views[b].pose, weight))
        for view, proposals in zip(views[1:], neighbors[1:]):
            if not proposals:
                continue
            pose = view.pose
            center = pose[:3,:3] @ pivot + pose[:3,3]
            total, step = 8., np.zeros(6)
            for proposal, weight in proposals:
                angular = cv2.Rodrigues(proposal[:3,:3] @ pose[:3,:3].T)[0].ravel()
                linear = proposal[:3,:3] @ pivot + proposal[:3,3] - center
                weight /= max(1., np.linalg.norm(angular)/.08, np.linalg.norm(linear)/.006)
                step += weight * np.r_[angular, linear]
                total += weight
            step *= .5 / total
            new = pose.copy()
            new[:3,:3] = cv2.Rodrigues(step[:3])[0] @ pose[:3,:3]
            new[:3,3] = center + step[3:] - new[:3,:3] @ pivot
            correction = np.linalg.inv(new) @ pose
            view.landmarks = transform(view.landmarks, correction)
            points, colors = view.dense
            points = transform(points, correction)
            points.setflags(write=False)
            view.pose, view.dense = new, (points, colors)
