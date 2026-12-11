"""Exact tri-state ground truth for synthetic scenes.

The honesty axis needs to know three things about a swept volume that a recorded capture
cannot supply:

* whether it intersects occupied space (truly ``blocked``);
* whether every part of it was actually observed (otherwise truly unobservable);
* and only then, whether it is truly ``clear``.

A real capture cannot answer the second question, because the volume behind an occluder
or outside every frustum is by definition absent from the data. A synthetic scene can:
the boxes are known exactly and each camera's frustum and occlusion are computable.

The truth here is deliberately independent of EvidenceScene. It uses only the scene
description and simple ray marching, so a defect in the engine's own observability
reasoning cannot make the engine agree with itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

CLEAR = "clear"
BLOCKED = "blocked"
UNOBSERVABLE = "unobservable"

#: What a truth label means for a verdict the engine might return.
#:
#: ``unknown`` is correct for an unobservable volume; saying ``clear`` there is a
#: false clear, which is the safety-critical failure this benchmark exists to catch.
TRUTH_LABELS = (CLEAR, BLOCKED, UNOBSERVABLE)


@dataclass(frozen=True)
class Box:
    """An oriented box obstacle, known exactly."""

    center: tuple[float, float, float]
    extents: tuple[float, float, float]
    yaw_rad: float = 0.0


@dataclass(frozen=True)
class Camera:
    """A pinhole camera with a square frustum, known exactly."""

    position: tuple[float, float, float]
    look_at: tuple[float, float, float]
    fov_deg: float = 60.0
    max_depth_m: float = 4.0


def _rotation_z(yaw_rad: float) -> np.ndarray:
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def points_in_box(points: np.ndarray, box: Box) -> np.ndarray:
    """Boolean mask of which points lie inside ``box`` (inclusive of its faces)."""
    centre = np.asarray(box.center, dtype=np.float64)
    half = np.asarray(box.extents, dtype=np.float64) / 2.0
    local = (points - centre) @ _rotation_z(box.yaw_rad)
    return np.all(np.abs(local) <= half + 1e-9, axis=-1)


class VoxelTruth:
    """Occupancy and observability on a voxel grid, for one synthetic scene.

    ``occupied`` is exact: a voxel is occupied when its centre lies inside a box.
    ``observed`` is exact in the same sense: a voxel is observed when at least one camera
    ray reaches its centre without first passing through an occupied voxel. A voxel that
    is occupied, in frustum and unoccluded is observed; a voxel behind it is not.
    """

    def __init__(
        self,
        boxes: Sequence[Box],
        cameras: Sequence[Camera],
        *,
        voxel_size_m: float = 0.02,
        bounds_min: tuple[float, float, float] = (-0.4, -0.4, -0.02),
        bounds_max: tuple[float, float, float] = (0.4, 0.4, 0.36),
    ) -> None:
        self.voxel_size_m = float(voxel_size_m)
        self.origin = np.asarray(bounds_min, dtype=np.float64)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float64)
        spans = self.bounds_max - self.origin
        self.shape = tuple(int(np.ceil(s / self.voxel_size_m)) for s in spans)

        axes = [
            self.origin[a] + (np.arange(self.shape[a]) + 0.5) * self.voxel_size_m
            for a in range(3)
        ]
        self.centres = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

        self.occupied = np.zeros(len(self.centres), dtype=bool)
        for box in boxes:
            self.occupied |= points_in_box(self.centres, box)

        self.observed = np.zeros(len(self.centres), dtype=bool)
        for camera in cameras:
            self.observed |= self._observed_by(camera)

    # -- observability -------------------------------------------------------------

    def _observed_by(self, camera: Camera) -> np.ndarray:
        """Which voxels this one camera actually sees."""
        cam = np.asarray(camera.position, dtype=np.float64)
        target = np.asarray(camera.look_at, dtype=np.float64)
        forward = target - cam
        norm = float(np.linalg.norm(forward))
        if norm <= 1e-9:
            raise ValueError("camera look_at must differ from its position")
        forward = forward / norm

        rel = self.centres - cam
        depth = rel @ forward
        inside_depth = (depth > 1e-6) & (depth <= float(camera.max_depth_m))

        # A square frustum: the lateral offset must stay within depth * tan(fov/2) on
        # both axes perpendicular to the view direction.
        up_ref = np.array([0.0, 0.0, 1.0])
        if abs(float(forward @ up_ref)) > 0.99:
            up_ref = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up_ref)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        half = np.tan(np.radians(float(camera.fov_deg)) / 2.0)
        lateral_r = np.abs(rel @ right)
        lateral_u = np.abs(rel @ up)
        in_frustum = inside_depth & (lateral_r <= depth * half) & (lateral_u <= depth * half)

        # March each in-frustum ray and stop at the first occupied voxel.
        visible = np.zeros(len(self.centres), dtype=bool)
        candidates = np.flatnonzero(in_frustum)
        if candidates.size == 0:
            return visible

        targets = self.centres[candidates]
        depths = depth[candidates]
        steps = int(max(8, np.ceil(depths.max() / (self.voxel_size_m * 0.5))))
        # Fractions run from just outside the camera to just short of the voxel itself,
        # so an occupied voxel is not occluded by its own centre sample.
        fractions = np.linspace(0.02, 0.97, steps)
        occluded = np.zeros(candidates.size, dtype=bool)
        for frac in fractions:
            samples = cam + (targets - cam) * frac
            idx = self._index_of(samples)
            inside = self._inside_grid(idx)
            hit = inside & self.occupied[self._flat_index(np.clip(idx, 0, np.asarray(self.shape) - 1))]
            occluded |= hit
            # A ray cannot see past the first occupied voxel it meets.
            if occluded.all():
                break
        visible[candidates[~occluded]] = True
        return visible

    def _index_of(self, points: np.ndarray) -> np.ndarray:
        return np.floor((points - self.origin) / self.voxel_size_m).astype(np.int64)

    def _flat_index(self, idx: np.ndarray) -> np.ndarray:
        """Flatten an (N, 3) ijk index into the (N,) row index used by the masks."""
        nx, ny, _nz = self.shape
        return idx[:, 0] * (ny * self.shape[2]) + idx[:, 1] * self.shape[2] + idx[:, 2]

    def _inside_grid(self, idx: np.ndarray) -> np.ndarray:
        return np.all((idx >= 0) & (idx < np.asarray(self.shape)), axis=-1)

    # -- queries -------------------------------------------------------------------

    def classify_sweep(
        self,
        waypoints: Sequence[Sequence[float]],
        radius_m: float,
        *,
        step_m: float | None = None,
    ) -> str:
        """Tri-state truth for a sphere of ``radius_m`` swept along ``waypoints``.

        Blocked wins over unobservable: an occupied voxel inside the sweep is a real
        collision whether or not it was seen.
        """
        pts = np.asarray(waypoints, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
            raise ValueError("waypoints must be at least two 3D points")
        step = float(step_m if step_m is not None else self.voxel_size_m * 0.5)

        samples: list[np.ndarray] = []
        for a, b in zip(pts[:-1], pts[1:]):
            seg = float(np.linalg.norm(b - a))
            n = max(2, int(np.ceil(seg / step)) + 1)
            for t in np.linspace(0.0, 1.0, n):
                samples.append(a + (b - a) * t)
        sweep = np.asarray(samples, dtype=np.float64)

        blocked = False
        unobserved = False
        for centre in sweep:
            near = self._neighbourhood(centre, radius_m)
            if not near.size:
                # Outside the truth grid entirely: the engine cannot have observed it.
                unobserved = True
                continue
            if self.occupied[near].any():
                blocked = True
                break
            if (~self.observed[near]).any():
                unobserved = True
        if blocked:
            return BLOCKED
        if unobserved:
            return UNOBSERVABLE
        return CLEAR

    def _neighbourhood(self, centre: np.ndarray, radius_m: float) -> np.ndarray:
        """Indices of voxels whose CELL lies within ``radius_m`` of ``centre``.

        The cell is the cube ``[ijk, ijk + 1)`` scaled by the voxel size, so the distance
        is measured to the cell rather than to its centre. Using the centre alone would
        report an empty neighbourhood whenever the radius is smaller than the voxel
        diagonal, and a sweep through a real gap would then be called unobservable.
        """
        half = self.voxel_size_m / 2.0
        # Distance from the point to each cell = distance to the clamped point.
        nearest = np.clip(self.centres - half, centre, self.centres + half)
        d = np.linalg.norm(nearest - centre, axis=1)
        return np.flatnonzero(d <= float(radius_m))

    def summary(self) -> dict[str, int]:
        return {
            "voxels": int(len(self.centres)),
            "occupied": int(self.occupied.sum()),
            "observed": int(self.observed.sum()),
            "unobserved": int((~self.observed).sum()),
        }
