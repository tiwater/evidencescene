"""Use measured planar rectangles as initialization hypotheses for rigid registration."""

import cv2
import cupy as cp
import numpy as np

from ._multiview_registration import lift


def measured_points(frame):
    mask = cv2.erode(np.uint8(frame.mask), np.ones((3, 3), np.uint8))
    depth = frame.depth_mm
    y, x = np.nonzero((mask > 0) & (depth > 0))
    if len(y) < 80:
        return None
    z = depth[y, x] * 0.001
    center = np.median(z)
    use = np.abs(z - center) < max(0.07, 5 * np.median(np.abs(z - center)))
    y, x, z = y[use], x[use], z[use]
    if len(x) < 80:
        return None
    stride = max(1, len(x) // 2500)
    x, y, z = x[::stride], y[::stride], z[::stride]
    cells = np.column_stack((x // 5, y // 5))
    held = (cells[:, 0] + 2 * cells[:, 1]) % 3 == 0
    return lift(np.column_stack((x, y)), z, frame.intrinsics), cells, held


def planes(points):
    result = []
    remaining = points
    rng = np.random.default_rng(0)
    for _ in range(3):
        if len(remaining) < 36:
            break
        ids = rng.integers(len(remaining), size=(128, 3))
        a, b, c = remaining[ids].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normal, axis=1)
        use = lengths > 0.00005
        if not use.any():
            break
        normal = normal[use] / lengths[use, None]
        offset = np.sum(normal * a[use], axis=1)
        device = cp.asarray(remaining, dtype=cp.float32)
        gaps = cp.abs(
            device @ cp.asarray(normal.T, dtype=cp.float32)
            - cp.asarray(offset, dtype=cp.float32)
        )
        best = int(cp.argmax((gaps < 0.0025).sum(0)))
        supported = gaps[:, best].get() < 0.0025
        if supported.sum() < max(32, 0.09 * len(points)):
            break
        surface = remaining[supported]
        center = np.median(surface, axis=0)
        _, singular, axes = np.linalg.svd(surface - center, full_matrices=False)
        if singular[1] / np.sqrt(len(surface)) < 0.005:
            break
        n = axes[-1] if axes[-1] @ center < 0 else -axes[-1]
        result.append((n, center, surface))
        remaining = remaining[abs((remaining - center) @ n) > 0.004]
    return result


def rectangles(frame):
    observed = measured_points(frame)
    if observed is None:
        return []
    points, cells, held = observed
    facets = []
    for n, center, patch in planes(points[~held]):
        # Recover actual boundary directions in the plane, with a separate
        # validation of the plane equation on untouched depth measurements.
        _, _, axes = np.linalg.svd(patch - center, full_matrices=False)
        uv = np.float32((patch - center) @ axes[:2].T)
        # Ignore isolated points belonging to other coplanar background surfaces.
        lo, hi = np.percentile(uv, [1, 99], axis=0)
        trim = np.all((uv >= lo) & (uv <= hi), axis=1)
        hull = cv2.convexHull(uv[trim])
        rec = cv2.minAreaRect(hull)
        w, h = rec[1]
        if min(w, h) < 0.010 or cv2.contourArea(hull) < 0.70 * w * h:
            continue
        corners = cv2.boxPoints(rec)
        v = (corners[1] - corners[0]) @ axes[:2]
        v /= np.linalg.norm(v)
        basis = np.column_stack((v, np.cross(n, v), n))
        center = center + np.asarray(rec[0]) @ axes[:2]
        local = (patch - center) @ basis
        dim = np.percentile(local[:, :2], 98, axis=0) - np.percentile(
            local[:, :2], 2, axis=0
        )
        test = (points[held] - center) @ basis
        good = (abs(test[:, 2]) < 0.004) & np.all(abs(test[:, :2]) < dim * 0.55, axis=1)
        if good.sum() < 12 or len(np.unique(cells[held][good], axis=0)) < 4:
            continue
        corner_radius = np.max(
            [np.linalg.norm(uv[trim] - corner, axis=1).min() for corner in corners]
        )
        filled = cv2.contourArea(hull) / (w * h)
        certified = (
            filled > 0.87
            and corner_radius < 0.085 * np.hypot(w, h)
            and len(patch) > 0.45 * (~held).sum()
        )
        facets.append((center, basis, dim, len(patch), bool(certified)))
    return facets


def _proper_axis_permutations():
    from itertools import permutations, product

    rotations = []
    for perm in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            basis = np.eye(3)[:, list(perm)] * signs
            if np.linalg.det(basis) > 0:
                rotations.append(basis)
    return np.array(rotations)


class ObjectAxes:
    """Maintain the signed directions of measured perpendicular faces across viewpoints."""

    def __init__(self):
        self.permutations = _proper_axis_permutations()
        self.basis = None
        self.previous = None
        self.rotation = None
        self.source = None
        self.confirmations = 0
        self.index = 0
        self.last_verified = 0

    def update(self, frame, pose):
        self.index += 1
        if pose is None:
            return pose, None
        # A failed initial shape test is retried on a later raw observation.
        if self.basis is None and self.index > 3 and self.index % 8:
            return pose, None
        facets = rectangles(frame)
        if not facets:
            return pose, None
        if self.basis is None:
            chosen = next((f for f in facets if f[4]), None)
            if chosen is None:
                return pose, None
            point, axes, size, _, _ = chosen
            center = point - axes[:, 2] * 0.5 * min(size)
            self.pivot = pose[:3, :3].T @ (center - pose[:3, 3])
            self.basis = pose[:3, :3].T @ axes
            self.previous = pose.copy()
            self.rotation = pose[:3, :3].copy()
            self.source = frame.evidence_hash
            return pose, None
        expected = pose[:3, :3] @ self.previous[:3, :3].T @ self.rotation
        candidates = []

        def add(axes, weight):
            alternatives = (axes @ self.permutations) @ self.basis.T
            error = 3 - np.einsum("ij,nij->n", expected, alternatives)
            order = np.argsort(error)
            candidates.append(
                (
                    error[order[0]] * weight,
                    alternatives[order[0]],
                    error[order[1]] - error[order[0]],
                )
            )

        for _, axes, _, _, _ in facets:
            add(axes, 1.0)
        for i, first in enumerate(facets[:-1]):
            n = first[1][:, 2]
            for second in facets[i + 1 :]:
                other = second[1][:, 2]
                if abs(n @ other) > 0.20:
                    continue
                tangent = other - n * (n @ other)
                tangent /= np.linalg.norm(tangent)
                add(np.column_stack((n, tangent, np.cross(n, tangent))), 0.6)
        mismatch, rotation, margin = min(candidates, key=lambda item: item[0])
        if self.confirmations < 2:
            if not any(f[4] for f in facets) or mismatch > 0.03:
                self.basis = None
                self.confirmations = 0
                return pose, None
            self.confirmations += 1
        self.previous = pose.copy()
        if mismatch > 0.22 or margin < 0.25:
            if self.index - self.last_verified > 4:
                self.rotation = expected
                disagreement = np.trace(pose[:3, :3].T @ expected)
                if self.confirmations >= 2 and disagreement < 1 + 2 * np.cos(
                    np.deg2rad(8.0)
                ):
                    return None, dict(
                        method="unresolved_rectilinear_orientation",
                        source_hash=self.source,
                        target_hash=frame.evidence_hash,
                        frames_since_verified_axes=self.index - self.last_verified,
                    )
                return pose, None
            # Maintain the last verified object basis through a brief discrete
            # axis ambiguity using the primary relative rotation between frames.
            rotation = expected
            source_kind = "transported_measured_axes"
        else:
            self.last_verified = self.index
            source_kind = "current_measured_axes"
        self.rotation = rotation
        difference = np.arccos(
            np.clip((np.trace(rotation.T @ pose[:3, :3]) - 1) * 0.5, -1, 1)
        )
        if difference < np.deg2rad(8.0):
            return pose, None
        result = pose.copy()
        result[:3, :3] = rotation
        result[:3, 3] += (pose[:3, :3] - rotation) @ self.pivot
        return result, dict(
            method="observed_rectilinear_surface_axes",
            source_hash=self.source,
            target_hash=frame.evidence_hash,
            orientation_support=source_kind,
            measured_faces=len(facets),
            angle_from_primary_deg=float(np.rad2deg(difference)),
            axis_assignment_margin=float(margin),
        )
