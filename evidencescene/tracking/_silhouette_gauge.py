"""Verify the initial coordinate frame with depth-constrained foreground silhouettes."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ._multiview_registration import lift
from ._scene_motion_link import SceneMotionLink


class SilhouetteGauge:
    def __init__(self, origin):
        import cupy as cp

        self.samples = None
        self.witnesses = []
        self.recent = None
        self.cuda = getattr(origin, "cuda", False)
        self.intrinsics = origin.intrinsics
        self.source_hash = origin.evidence
        y, x = np.nonzero(origin.first_mask)
        known = origin.first_depth[y, x]
        known = known[known > 0] * .001
        if len(known) < 12 or len(x) < 48:
            return
        low, high = np.percentile(known, [5, 95])
        extent = np.median(known) * max(np.ptp(x) / self.intrinsics[0, 0], np.ptp(y) / self.intrinsics[1, 1])
        pad = max(.025, .7 * extent)
        if high - low > max(.15, 2 * extent):
            return
        # The first-view rays limit image resolution and range samples independently.
        chosen = np.linspace(0, len(x) - 1, min(2048, len(x)), dtype=int)
        pixels = np.column_stack((x[chosen], y[chosen]))
        ranges = np.linspace(max(.08, low - pad), high + pad, min(80, max(15, int((high - low + 2 * pad) / .004))))
        self.samples = cp.asarray(lift(np.repeat(pixels, len(ranges), axis=0),
                                       np.tile(ranges, len(pixels)), self.intrinsics), dtype=cp.float32)
        self.hits = cp.zeros(len(self.samples), cp.uint8)
        self.conflicts = cp.zeros_like(self.hits)

    def _project(self, cloud, pose, depth, mask, distance):
        import cupy as cp

        rotation = cp.asarray(pose[:3, :3], dtype=cp.float32)
        offset = cp.asarray(pose[:3, 3], dtype=cp.float32)
        xyz = cloud @ rotation.T + offset
        z = xyz[:, 2]
        pixel = xyz[:, :2] / cp.maximum(.01, z[:, None])
        u = cp.rint(pixel[:, 0] * self.intrinsics[0, 0] + self.intrinsics[0, 2]).astype(cp.int32)
        v = cp.rint(pixel[:, 1] * self.intrinsics[1, 1] + self.intrinsics[1, 2]).astype(cp.int32)
        height, width = depth.shape
        inside = (u >= 0) & (v >= 0) & (u < width) & (v < height) & (z > 0)
        u, v = u.clip(0, width - 1), v.clip(0, height - 1)
        observed = depth[v, u]
        near = distance[v, u] <= 3
        occluded = (observed > 0) & (z > observed + .022)
        free = (observed > 0) & (z < observed - .028)
        hit = inside & near & ~free
        wrong = inside & ~occluded & (~near | free)
        visible = inside & ~occluded
        projection = cp.zeros(depth.shape, dtype=cp.uint8)
        projection[v[visible], u[visible]] = 1
        rendered_distance = cv2.distanceTransform(1 - cp.asnumpy(projection), cv2.DIST_L2, 3)
        overlap = float(hit.sum()) / max(1, float(hit.sum() + wrong.sum()))
        covered = float(np.mean(rendered_distance[mask] < 3))
        measured = hit & (distance[v, u] == 0) & (observed > 0) & (abs(observed - z) < .018)
        cells = cp.unique((v[measured] // 4) * ((width + 3) // 4) + u[measured] // 4).size
        return hit, wrong, overlap, covered, cells

    def check(self, frame, background):
        import cupy as cp

        if self.samples is None or not np.any(frame.mask):
            return None
        pose = np.linalg.inv(background[0])
        mask = np.asarray(frame.mask > 0)
        distance = cp.asarray(cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 3))
        depth = cp.asarray(frame.depth_mm, dtype=cp.float32) * .001
        # Learn the bounded first-view volume with two distinct measured camera views.
        if len(self.witnesses) < 2:
            if self.recent is not None and np.linalg.norm((pose @ np.linalg.inv(self.recent[1]))[:3, 3]) < .018:
                return None
            hit, wrong, overlap, covered, cells = self._project(self.samples, pose, depth, mask, distance)
            if overlap >= .4 and covered >= .65 and cells >= 6:
                self.hits += hit
                self.conflicts += wrong
                self.witnesses.append(frame.evidence_hash)
                self.recent = SceneMotionLink(frame, cuda=self.cuda), pose
            return None
        other = self.recent[0].estimate_background(frame)
        if other is None:
            return None
        difference = np.linalg.inv(other[0]) @ self.recent[1] @ np.linalg.inv(pose)
        if (Rotation.from_matrix(difference[:3, :3]).magnitude() > np.deg2rad(4)
                or np.linalg.norm(difference[:3, 3]) > .05):
            return None
        cloud = self.samples[(self.hits >= 2) & (self.conflicts <= 1)]
        if len(cloud) < 35:
            return None
        _, _, overlap, covered, cells = self._project(cloud, pose, depth, mask, distance)
        if overlap < .70 or covered < .72 or cells < 6:
            return None
        centered = cloud - cloud.mean(axis=0)
        bases = cp.asnumpy(cp.linalg.eigh(centered.T @ centered)[1].T)
        mean = cloud.mean(axis=0)
        score = min(overlap, covered)
        rival = 0.
        for axis in bases:
            for angle in (np.pi / 2, np.pi, -np.pi / 2):
                rot = cp.asarray(Rotation.from_rotvec(axis * angle).as_matrix(), dtype=cp.float32)
                _, _, a, b, _ = self._project(centered @ rot.T + mean, pose, depth, mask, distance)
                rival = max(rival, min(a, b))
                if rival + .06 >= score:
                    return None
        return pose, dict(method="depth_constrained_multiview_silhouette",
                          source_hash=self.source_hash, target_hash=frame.evidence_hash,
                          silhouette_witness_hashes=list(self.witnesses), silhouette_overlap=overlap,
                          observed_mask_coverage=covered, measured_target_cells=int(cells),
                          rival_rotation_score=rival, retained_range_samples=len(cloud))
