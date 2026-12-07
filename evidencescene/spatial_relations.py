"""Generic revisioned 3D spatial-relation, continuity, and clearance queries.

Implements EvidenceScene's task-agnostic Machine Spatial API layer on top of
:class:`evidencescene.spatial_state.SceneStore` and
:class:`evidencescene.spatial_state.SpatialSnapshot`:

- **Entity surface continuity** (``assess_surface_continuity``): verifies
  whether a bound 3D surface entity remains stationary, has vacated its initial
  support, or is currently occluded — across both stationary cameras (registered
  RGB-D patch check) and moving/alternate calibrated cameras (3D reprojection +
  line-of-sight free-space verification).
- **Physical separation & retention** (``assess_entity_separation``): measures
  3D free-space clearance and foreground occupancy around an explicit 3D
  reference pose (such as an end-effector TCP) via
  ``SpatialSnapshot.free_space_at_points`` and world-frame depth differencing.
  Never trusts telemetry flags (such as jaw width or simulator terminal bits) as
  proof of physical separation.
- **Region containment / surface support** (``assess_region_containment``):
  evaluates calibrated 3D interior containment (``mode="concave_container"``) or
  planar support (``mode="support_surface"``) using world-frame heightfield
  differencing, multi-view rim/floor geometry, optional incremental revision
  comparison (``compare_against_cursor``), and entity continuity.
- **Region free-space clearance** (``find_free_space_in_region``): locates a
  freshly certified collision-free interior placement point using
  ``SpatialSnapshot.free_space_at_points`` across calibrated views.
- **Approach corridor clearance** (``assess_approach_clearance``): evaluates a
  3D cylindrical corridor between two world points for unobstructed free space
  or reports the exact bounded safe distance before the first measured surface.

Every verdict is pinned to a :class:`SceneCursor`, carries supporting camera
observations with acquisition/publication/decision timestamps and clock domains,
enforces ``observation_freshness`` and ``RegisteredDepth`` verification, and
emits read-only :class:`ReobservationHint` suggestions when evidence is missing
or occluded. This module has zero dependency on any orchestrator, VLM, robot
kinematics, or benchmark runner.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import hashlib
import math
from time import monotonic_ns
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage

from evidencescene.volumetric.precision_mating import _otsu_bimodal_depth_split
from evidencescene.spatial_state import (
    ENTITY_FOV_STATUSES,
    ENTITY_LIFECYCLE_STATES,
    EntityLifecycleRecord,
    MeasuredAffordanceAnchor,
    ObservationFreshness,
    RegisteredDepth,
    RevisionConflict,
    SceneCursor,
    SceneStore,
    SemanticObservation,
    SpatialSnapshot,
    VerifiedDepthBuffer,
    observation_freshness,
)


def quat_wxyz_to_rotation_matrix(quat_wxyz: tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    """Convert a unit quaternion ``(w, x, y, z)`` into a 3x3 right-handed rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid camera quaternion")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def depth_m_to_uint16_mm(depth_m: np.ndarray) -> np.ndarray:
    """Quantize metric depth image (meters) to uint16 millimeters, zeroing invalid depths."""
    d = np.asarray(depth_m, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError("Expected 2D metric depth array")
    valid = np.isfinite(d) & (d > 0.0) & (d <= 65.535)
    mm = np.zeros(d.shape, dtype=np.uint16)
    mm[valid] = np.rint(1000.0 * d[valid]).astype(np.uint16)
    return mm


@dataclass(frozen=True)
class CalibratedCameraObservation:
    """Single calibrated RGB-D observation with optional host-supplied valid/self-occlusion mask."""

    camera_id: str
    observation_id: str
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics_matrix: np.ndarray
    camera_position_m: tuple[float, float, float]
    camera_quaternion_wxyz: tuple[float, float, float, float]
    sensor_clock_id: str
    observation_ns: int | None
    camera_convention: str = "opengl"
    min_depth_m: float = 0.02
    max_depth_m: float = 5.0
    valid_mask: np.ndarray | None = None
    camera_role: str = "general"  # e.g. "static", "mobile", "wrist", "head", "general"
    exclude_mask: np.ndarray | None = None  # True = excluded pixel (e.g., robot arm/gripper mask)
    distortion_coeffs: tuple[float, ...] | Sequence[float] | None = None
    already_rectified: bool = False

    def __post_init__(self) -> None:
        rgb = np.asarray(self.rgb, dtype=np.uint8)
        raw_depth = np.asarray(self.depth_m)
        depth_dtype = np.float32 if raw_depth.dtype == np.float32 else np.float64
        depth = np.asarray(raw_depth, dtype=depth_dtype)
        k = np.asarray(self.intrinsics_matrix, dtype=np.float64)
        pos = tuple(float(v) for v in self.camera_position_m)
        quat = tuple(float(v) for v in self.camera_quaternion_wxyz)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected HxWx3 uint8 RGB image")
        if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
            raise ValueError("RGB and depth shapes must match")
        if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("Invalid 3x3 camera intrinsics matrix")
        if len(pos) != 3 or not np.isfinite(pos).all():
            raise ValueError("Invalid 3D camera position")
        if len(quat) != 4 or not np.isfinite(quat).all():
            raise ValueError("Invalid camera quaternion")
        if self.camera_convention not in ("opengl", "opencv"):
            raise ValueError("camera_convention must be 'opengl' or 'opencv'")
        if not (np.isfinite(self.min_depth_m) and np.isfinite(self.max_depth_m) and 0.0 < self.min_depth_m < self.max_depth_m):
            raise ValueError("Invalid depth range bounds")
        vm_in: np.ndarray | None = None
        if self.valid_mask is not None:
            vm = np.asarray(self.valid_mask, dtype=bool)
            if vm.shape != depth.shape:
                raise ValueError("valid_mask shape must match depth_m shape")
            vm_in = vm
        em_in: np.ndarray | None = None
        if self.exclude_mask is not None:
            em = np.asarray(self.exclude_mask, dtype=bool)
            if em.shape != depth.shape:
                raise ValueError("exclude_mask shape must match depth_m shape")
            em_in = em
        dist_out: tuple[float, ...] = ()
        rect_flag = bool(self.already_rectified)
        if self.distortion_coeffs is not None and not rect_flag:
            from evidencescene.primitives.calibrated_frame import (
                has_nonzero_distortion,
                normalize_distortion_coeffs,
                undistort_rgbd_frame,
            )

            coeffs = normalize_distortion_coeffs(self.distortion_coeffs)
            if has_nonzero_distortion(coeffs):
                rgb_r, dep_r, vm_r, em_r, k_r, did_rect = undistort_rgbd_frame(
                    rgb,
                    depth,
                    k,
                    coeffs,
                    valid_mask=vm_in,
                    exclude_mask=em_in,
                )
                if did_rect and rgb_r is not None:
                    rgb = rgb_r
                    depth = dep_r
                    vm_in = vm_r
                    em_in = em_r
                    k = k_r
                    rect_flag = True
        mask_copy: np.ndarray | None = None
        if vm_in is not None:
            mask_copy = vm_in.copy()
            mask_copy.setflags(write=False)
        excl_copy: np.ndarray | None = None
        if em_in is not None:
            excl_copy = em_in.copy()
            excl_copy.setflags(write=False)
        rgb_copy = rgb.copy()
        rgb_copy.setflags(write=False)
        depth_copy = depth.copy()
        depth_copy.setflags(write=False)
        k_copy = k.copy()
        k_copy.setflags(write=False)
        object.__setattr__(self, "rgb", rgb_copy)
        object.__setattr__(self, "depth_m", depth_copy)
        object.__setattr__(self, "intrinsics_matrix", k_copy)
        object.__setattr__(self, "camera_position_m", pos)
        object.__setattr__(self, "camera_quaternion_wxyz", quat)
        object.__setattr__(self, "valid_mask", mask_copy)
        object.__setattr__(self, "exclude_mask", excl_copy)
        object.__setattr__(self, "distortion_coeffs", dist_out)
        object.__setattr__(self, "already_rectified", rect_flag)

    def to_calibrated_frame(self) -> Any:
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

        return CalibratedRGBDFrame.from_pose_quat(
            camera_id=self.camera_id,
            rgb_u8=self.rgb,
            depth_m=self.depth_m,
            intrinsics_3x3=self.intrinsics_matrix,
            camera_position_m=self.camera_position_m,
            camera_quaternion_wxyz=self.camera_quaternion_wxyz,
            distortion_coeffs=self.distortion_coeffs,
            already_rectified=self.already_rectified,
            camera_convention=self.camera_convention,
            mount=self.camera_role,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
            valid_mask=self.valid_mask,
            exclude_mask=self.exclude_mask,
            observation_id=self.observation_id,
            sensor_clock_id=self.sensor_clock_id,
            observation_ns=self.observation_ns,
        )

    @classmethod
    def from_calibrated_frame(cls, frame: Any) -> CalibratedCameraObservation:
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

        cf = CalibratedRGBDFrame.from_any(frame).rectified()
        rgb = cf.rgb_u8 if cf.rgb_u8 is not None else np.zeros((cf.height, cf.width, 3), dtype=np.uint8)
        return cls(
            camera_id=cf.camera_id,
            observation_id=cf.observation_id or f"{cf.camera_id}_{cf.observation_ns or 0}",
            rgb=rgb,
            depth_m=cf.depth_m,
            intrinsics_matrix=cf.intrinsics_3x3,
            camera_position_m=cf.camera_position_m,
            camera_quaternion_wxyz=cf.camera_quaternion_wxyz,
            sensor_clock_id=cf.sensor_clock_id,
            observation_ns=cf.observation_ns,
            camera_convention="opencv",
            min_depth_m=cf.min_depth_m,
            max_depth_m=cf.max_depth_m,
            valid_mask=cf.valid_mask,
            camera_role=cf.camera_role,
            exclude_mask=cf.exclude_mask,
            distortion_coeffs=(),
            already_rectified=True,
        )

    @classmethod
    def from_shared_buffers(
        cls,
        *,
        camera_id: str,
        observation_id: str,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics_matrix: np.ndarray,
        camera_position_m: tuple[float, float, float],
        camera_quaternion_wxyz: tuple[float, float, float, float],
        sensor_clock_id: str,
        observation_ns: int | None,
        camera_convention: str = "opengl",
        min_depth_m: float = 0.02,
        max_depth_m: float = 5.0,
        valid_mask: np.ndarray | None = None,
        camera_role: str = "general",
        exclude_mask: np.ndarray | None = None,
    ) -> CalibratedCameraObservation:
        """Construct an immutable observation reusing already-pinned read-only image buffers without copying."""
        if rgb.flags.writeable or depth_m.flags.writeable or intrinsics_matrix.flags.writeable:
            return cls(
                camera_id=camera_id,
                observation_id=observation_id,
                rgb=rgb,
                depth_m=depth_m,
                intrinsics_matrix=intrinsics_matrix,
                camera_position_m=camera_position_m,
                camera_quaternion_wxyz=camera_quaternion_wxyz,
                sensor_clock_id=sensor_clock_id,
                observation_ns=observation_ns,
                camera_convention=camera_convention,
                min_depth_m=min_depth_m,
                max_depth_m=max_depth_m,
                valid_mask=valid_mask,
                camera_role=camera_role,
                exclude_mask=exclude_mask,
            )
        if valid_mask is not None and valid_mask.flags.writeable:
            valid_mask = valid_mask.copy()
            valid_mask.setflags(write=False)
        if exclude_mask is not None and exclude_mask.flags.writeable:
            exclude_mask = exclude_mask.copy()
            exclude_mask.setflags(write=False)
        obj = object.__new__(cls)
        object.__setattr__(obj, "camera_id", str(camera_id))
        object.__setattr__(obj, "observation_id", str(observation_id))
        object.__setattr__(obj, "rgb", rgb)
        object.__setattr__(obj, "depth_m", depth_m)
        object.__setattr__(obj, "intrinsics_matrix", intrinsics_matrix)
        object.__setattr__(obj, "camera_position_m", tuple(float(v) for v in camera_position_m))
        object.__setattr__(obj, "camera_quaternion_wxyz", tuple(float(v) for v in camera_quaternion_wxyz))
        object.__setattr__(obj, "sensor_clock_id", str(sensor_clock_id))
        object.__setattr__(obj, "observation_ns", int(observation_ns) if observation_ns is not None else None)
        object.__setattr__(obj, "camera_convention", str(camera_convention))
        object.__setattr__(obj, "min_depth_m", float(min_depth_m))
        object.__setattr__(obj, "max_depth_m", float(max_depth_m))
        object.__setattr__(obj, "valid_mask", valid_mask)
        object.__setattr__(obj, "camera_role", str(camera_role))
        object.__setattr__(obj, "exclude_mask", exclude_mask)
        object.__setattr__(obj, "distortion_coeffs", ())
        object.__setattr__(obj, "already_rectified", True)
        return obj

    @property
    def payload_bytes(self) -> int:
        total = int(self.rgb.nbytes) + int(self.depth_m.nbytes)
        if self.valid_mask is not None:
            total += int(self.valid_mask.nbytes)
        if self.exclude_mask is not None:
            total += int(self.exclude_mask.nbytes)
        return total

    @property
    def image_height(self) -> int:
        return int(self.depth_m.shape[0])

    @property
    def image_width(self) -> int:
        return int(self.depth_m.shape[1])

    @property
    def depth_mm(self) -> np.ndarray:
        return depth_m_to_uint16_mm(self.depth_m)

    @property
    def calibration_id(self) -> str:
        payload = np.concatenate(
            [
                self.intrinsics_matrix.ravel(),
                np.asarray(self.camera_position_m, dtype=np.float64),
                np.asarray(self.camera_quaternion_wxyz, dtype=np.float64),
            ]
        )
        return hashlib.sha256(payload.tobytes()).hexdigest()

    @property
    def intrinsics_tuple(self) -> tuple[float, float, float, float]:
        k = self.intrinsics_matrix
        return (float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))

    def to_semantic_observation_verified(
        self,
        *,
        scene_caption: str | None = None,
    ) -> tuple[SemanticObservation, VerifiedDepthBuffer]:
        mm = self.depth_mm
        h, w = mm.shape
        data = mm.tobytes()
        digest = hashlib.sha256(data).hexdigest()
        cal_id = self.calibration_id
        binding = RegisteredDepth(
            camera_frame=self.camera_id,
            calibration_id=cal_id,
            depth_mm_sha256=digest,
            intrinsics=self.intrinsics_tuple,
        )
        obs = SemanticObservation(
            source_id=self.camera_id,
            observation_id=self.observation_id,
            model_id="evidencescene-spatial-relations",
            model_revision="3.2",
            image_width=w,
            image_height=h,
            candidates=(),
            sensor_clock_id=self.sensor_clock_id,
            observation_ns=self.observation_ns,
            registered_depth=binding,
            scene_caption=scene_caption,
        )
        vbuf = VerifiedDepthBuffer(
            camera_frame=self.camera_id,
            calibration_id=cal_id,
            depth_mm_sha256=digest,
            image_shape=(h, w),
            _data=data,
            observation_id=self.observation_id,
        )
        return obs, vbuf

    def to_semantic_observation(self, *, scene_caption: str | None = None) -> tuple[SemanticObservation, np.ndarray]:
        obs, vbuf = self.to_semantic_observation_verified(scene_caption=scene_caption)
        return obs, vbuf.pixels

    def depth_to_world(self) -> np.ndarray:
        """Backproject every pixel to world coordinates ``(H, W, 3)`` in meters."""
        fx, fy, cx, cy = self.intrinsics_tuple
        h, w = self.depth_m.shape
        z = np.asarray(self.depth_m, dtype=np.float64)
        ux = (np.arange(w, dtype=np.float64) - cx) / fx
        vy = (np.arange(h, dtype=np.float64) - cy) / fy
        xc = z * ux[None, :]
        yc = z * vy[:, None]
        if self.camera_convention == "opengl":
            yc = -yc
            zc = -z
        else:
            zc = z
        rot = quat_wxyz_to_rotation_matrix(self.camera_quaternion_wxyz)
        trans = np.asarray(self.camera_position_m, dtype=np.float64)
        out = np.empty((h, w, 3), dtype=np.float64)
        out[..., 0] = xc * rot[0, 0] + yc * rot[0, 1] + zc * rot[0, 2] + trans[0]
        out[..., 1] = xc * rot[1, 0] + yc * rot[1, 1] + zc * rot[1, 2] + trans[1]
        out[..., 2] = xc * rot[2, 0] + yc * rot[2, 1] + zc * rot[2, 2] + trans[2]
        return out

    def backproject_pixel(self, u: int, v: int) -> np.ndarray:
        """Backproject a single pixel ``(u, v)`` to world XYZ ``(3,)`` in meters."""
        fx, fy, cx, cy = self.intrinsics_tuple
        z = float(self.depth_m[v, u])
        xc = (float(u) - cx) * z / fx
        yc = (float(v) - cy) * z / fy
        if self.camera_convention == "opengl":
            p_cam = np.array([xc, -yc, -z], dtype=np.float64)
        else:
            p_cam = np.array([xc, yc, z], dtype=np.float64)
        rot = quat_wxyz_to_rotation_matrix(self.camera_quaternion_wxyz)
        trans = np.asarray(self.camera_position_m, dtype=np.float64)
        return rot @ p_cam + trans

    def backproject_pixels(self, vs: np.ndarray, us: np.ndarray) -> np.ndarray:
        """Vectorized backprojection of sparse ``(vs, us)`` pixel indices to world XYZ ``(N, 3)``."""
        if len(vs) == 0:
            return np.empty((0, 3), dtype=np.float64)
        fx, fy, cx, cy = self.intrinsics_tuple
        zs = self.depth_m[vs, us].astype(np.float64)
        xc = (us.astype(np.float64) - cx) * (zs / fx)
        yc = (vs.astype(np.float64) - cy) * (zs / fy)
        if self.camera_convention == "opengl":
            yc = -yc
            zc = -zs
        else:
            zc = zs
        rot = quat_wxyz_to_rotation_matrix(self.camera_quaternion_wxyz)
        trans = np.asarray(self.camera_position_m, dtype=np.float64)
        out = np.empty((len(vs), 3), dtype=np.float64)
        out[:, 0] = xc * rot[0, 0] + yc * rot[0, 1] + zc * rot[0, 2] + trans[0]
        out[:, 1] = xc * rot[1, 0] + yc * rot[1, 1] + zc * rot[1, 2] + trans[1]
        out[:, 2] = xc * rot[2, 0] + yc * rot[2, 1] + zc * rot[2, 2] + trans[2]
        return out

    def project_aabb_to_pixel_roi(
        self,
        bounds_3d: tuple[float, float, float, float, float, float],
        *,
        pad_px: int = 3,
    ) -> tuple[int, int, int, int] | None:
        """Project a 3D world AABB ``(x0, x1, y0, y1, z0, z1)`` to a tight 2D pixel ROI ``(v0, v1, u0, u1)``.

        Returns ``None`` if the entire AABB lies strictly outside the image frustum, or falls back
        to the full image ``(0, H, 0, W)`` whenever any corner lies behind/near the camera plane.
        """
        x0, x1, y0, y1, z0, z1 = bounds_3d
        h, w = self.depth_m.shape
        corners = np.array(
            [
                [x0, y0, z0],
                [x0, y0, z1],
                [x0, y1, z0],
                [x0, y1, z1],
                [x1, y0, z0],
                [x1, y0, z1],
                [x1, y1, z0],
                [x1, y1, z1],
            ],
            dtype=np.float64,
        )
        opt = self.world_to_optical(corners)
        zs = opt[:, 2]
        if not np.all(np.isfinite(zs)) or np.any(zs <= 0.05):
            if np.all(zs <= 0.0):
                return None
            return (0, h, 0, w)
        fx, fy, cx, cy = self.intrinsics_tuple
        us = opt[:, 0] * (fx / zs) + cx
        vs = opt[:, 1] * (fy / zs) + cy
        u0 = max(0, int(math.floor(float(us.min()))) - pad_px)
        u1 = min(w, int(math.ceil(float(us.max()))) + pad_px + 1)
        v0 = max(0, int(math.floor(float(vs.min()))) - pad_px)
        v1 = min(h, int(math.ceil(float(vs.max()))) + pad_px + 1)
        if u0 >= u1 or v0 >= v1:
            return None
        return (v0, v1, u0, u1)

    def effective_valid_roi(self, v0: int, v1: int, u0: int, u1: int) -> np.ndarray:
        """Boolean validity mask restricted to pixel slice ``[v0:v1, u0:u1]``."""
        d = self.depth_m[v0:v1, u0:u1]
        valid = np.isfinite(d) & (d >= self.min_depth_m) & (d <= self.max_depth_m)
        if self.valid_mask is not None:
            valid &= self.valid_mask[v0:v1, u0:u1]
        if self.exclude_mask is not None:
            valid &= ~self.exclude_mask[v0:v1, u0:u1]
        return valid

    def backproject_roi(
        self,
        v0: int,
        v1: int,
        u0: int,
        u1: int,
        *,
        mask_roi: np.ndarray | None = None,
        stride: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Backproject ONLY valid pixels inside ``[v0:v1, u0:u1]``, returning ``(pts_w_nx3, vs_abs, us_abs)``."""
        st = max(1, int(stride))
        if st > 1:
            d = self.depth_m[v0:v1:st, u0:u1:st]
            val = np.isfinite(d) & (d >= self.min_depth_m) & (d <= self.max_depth_m)
            if self.valid_mask is not None:
                val &= self.valid_mask[v0:v1:st, u0:u1:st]
            if self.exclude_mask is not None:
                val &= ~self.exclude_mask[v0:v1:st, u0:u1:st]
            if mask_roi is not None:
                val &= mask_roi[::st, ::st]
            vs_loc, us_loc = np.nonzero(val)
            if len(vs_loc) == 0:
                empty_i = np.empty((0,), dtype=np.intp)
                return np.empty((0, 3), dtype=np.float64), empty_i, empty_i
            vs_abs = v0 + vs_loc * st
            us_abs = u0 + us_loc * st
            return self.backproject_pixels(vs_abs, us_abs), vs_abs, us_abs
        val = self.effective_valid_roi(v0, v1, u0, u1)
        if mask_roi is not None:
            val &= mask_roi
        vs_loc, us_loc = np.nonzero(val)
        if len(vs_loc) == 0:
            empty_i = np.empty((0,), dtype=np.intp)
            return np.empty((0, 3), dtype=np.float64), empty_i, empty_i
        vs_abs = vs_loc + v0
        us_abs = us_loc + u0
        return self.backproject_pixels(vs_abs, us_abs), vs_abs, us_abs

    def is_pixel_valid(self, u: int, v: int) -> bool:
        """Fast single-pixel validity check without allocating a full-frame mask."""
        z = float(self.depth_m[v, u])
        if not (math.isfinite(z) and self.min_depth_m <= z <= self.max_depth_m):
            return False
        if self.valid_mask is not None and not bool(self.valid_mask[v, u]):
            return False
        if self.exclude_mask is not None and bool(self.exclude_mask[v, u]):
            return False
        return True

    def world_to_optical(self, world_points_m: np.ndarray) -> np.ndarray:
        """Transform Nx3 world points into OpenCV optical frame ``(+X right, +Y down, +Z forward)``."""
        pts = np.asarray(world_points_m, dtype=np.float64).reshape(-1, 3)
        rot = quat_wxyz_to_rotation_matrix(self.camera_quaternion_wxyz)
        trans = np.asarray(self.camera_position_m, dtype=np.float64)
        pts_cam = (pts - trans) @ rot
        if self.camera_convention == "opengl":
            return np.column_stack([pts_cam[:, 0], -pts_cam[:, 1], -pts_cam[:, 2]])
        return pts_cam

    def project_world_to_pixel(self, world_point_m: tuple[float, float, float] | np.ndarray) -> tuple[float, float, float] | None:
        """Project a single 3D world point to ``(u, v, optical_z_m)`` if in front of the camera."""
        opt = self.world_to_optical(np.asarray(world_point_m, dtype=np.float64).reshape(1, 3))[0]
        z = float(opt[2])
        if not np.isfinite(z) or z <= 1e-4:
            return None
        fx, fy, cx, cy = self.intrinsics_tuple
        u = float(opt[0] * fx / z + cx)
        v = float(opt[1] * fy / z + cy)
        return (u, v, z)

    def effective_valid_mask(self) -> np.ndarray:
        """Boolean mask of valid depth pixels respecting sensor range, valid_mask, and robot/exclude mask."""
        d = self.depth_m
        valid = np.isfinite(d) & (d >= self.min_depth_m) & (d <= self.max_depth_m)
        if self.valid_mask is not None:
            valid &= self.valid_mask
        if self.exclude_mask is not None:
            valid &= ~self.exclude_mask
        return valid

    def pixel_area_cm2(self) -> np.ndarray:
        """Per-pixel physical surface area estimate ``z^2 / (fx * fy)`` in cm^2."""
        fx, fy, _, _ = self.intrinsics_tuple
        return (self.depth_m * self.depth_m) / (fx * fy) * 1e4


@dataclass(frozen=True)
class SupportingObservation:
    camera_id: str
    observation_id: str
    sensor_clock_id: str
    observation_ns: int | None
    publication_ns: int | None
    revision: int
    epoch: int


@dataclass(frozen=True)
class ReobservationHint:
    """Read-only observation suggestion; never triggers robot actuation."""

    missing_evidence: tuple[str, ...]
    target_entity_id: str | None
    region_id: str | None
    recommended_camera_role: str
    recommended_camera_id: str | None
    recommended_viewpoint_xyz_m: tuple[float, float, float] | None
    reason: str


@dataclass(frozen=True)
class SpatialRelationVerdict:
    relation: str
    decision: str  # "yes" | "no" | "unknown" | "unavailable"
    entity_id: str
    related_id: str
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    supersedes_revision: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SurfaceContinuityVerdict:
    entity_id: str
    status: str  # "stationary" | "vacated" | "occluded" | "changed" | "unknown" | "unavailable"
    camera_id: str | None
    pixel_uv: tuple[int, int] | None
    world_xyz_m: tuple[float, float, float] | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegionClearanceVerdict:
    ok: bool
    decision: str  # "yes" | "unknown" | "unavailable"
    region_id: str
    point_xyz_m: tuple[float, float, float] | None
    certifying_camera_id: str | None
    pixel_uv: tuple[int, int] | None
    clearance_m: float | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ApproachClearanceVerdict:
    decision: str  # "clear" | "blocked" | "unknown" | "unavailable"
    start_xyz_m: tuple[float, float, float]
    target_xyz_m: tuple[float, float, float]
    requested_distance_m: float
    max_safe_distance_m: float
    first_obstacle_xyz_m: tuple[float, float, float] | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EntityGeometry3D:
    """Multi-view fused 3D surface geometry of a single tabletop/workspace entity."""

    entity_id: str
    support_plane_z_m: float
    base_z_m: float
    top_z_m: float
    height_m: float
    bounds_xyz_m: tuple[float, float, float, float, float, float]  # x0, x1, y0, y1, z0, z1
    extents_xyz_m: tuple[float, float, float]  # dx, dy, dz
    centroid_xyz_m: tuple[float, float, float]
    top_centroid_xyz_m: tuple[float, float, float]
    minor_width_m: float
    major_length_m: float
    principal_axis_yaw_rad: float
    area_cm2: float
    point_count: int
    raw_seed_xyz_m: tuple[float, float, float]
    base_contact_xy_m: tuple[float, float] | None = None
    standing_axis_xyz: tuple[float, float, float] | None = None
    parallax_corrected: bool = False


def _shaft_xy_at_z(geom: EntityGeometry3D, z_m: float) -> tuple[float, float] | None:
    """Evaluate the fitted 3D standing-shaft centerline XY at height ``z_m``."""
    if geom.base_contact_xy_m is None or geom.standing_axis_xyz is None:
        return None
    ax, ay, az = geom.standing_axis_xyz
    if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)) or abs(az) < 0.25:
        return None
    dz = max(0.0, float(z_m) - float(geom.support_plane_z_m))
    return (
        float(geom.base_contact_xy_m[0] + dz * (ax / az)),
        float(geom.base_contact_xy_m[1] + dz * (ay / az)),
    )


@dataclass(frozen=True)
class GraspGeometryVerdict:
    """Revisioned, collision- and clearance-checked 3D grasp geometry verdict."""

    decision: str  # "ready" | "blocked" | "unknown" | "unavailable" | "unreachable"
    entity_id: str
    entity_geometry: EntityGeometry3D | None
    grasp_xyz_m: tuple[float, float, float] | None
    safe_top_reference_xyz_m: tuple[float, float, float] | None
    pregrasp_xyz_m: tuple[float, float, float] | None
    grasp_yaw_rad: float | None
    table_clearance_m: float | None
    jaw_clearance_m: float | None
    refinement_shift_m: float | None
    approach_clearance: ApproachClearanceVerdict | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False
    top_surface_z_m: float | None = None
    pinch_z_m: float | None = None
    grasp_depth_below_top_m: float | None = None
    base_contact_xy_m: tuple[float, float] | None = None
    standing_axis_xyz: tuple[float, float, float] | None = None
    parallax_corrected: bool = False
    reach_mode: str = "vertical_center"
    support_clearance_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkspaceRegion3D:
    """Reconstructed or declared 3D spatial region (concave container or flat support surface)."""

    region_id: str
    mode: str  # "concave_container" | "support_surface"
    support_plane_z_m: float
    floor_z_m: float
    rim_z_m: float
    outer_bounds_xy_m: tuple[float, float, float, float]  # x0, x1, y0, y1
    interior_bounds_xy_m: tuple[float, float, float, float]  # x0, x1, y0, y1
    center_xy_m: tuple[float, float]
    source_observation: SupportingObservation


def _normalize_receptacle_modes(raw_mode: str | None) -> tuple[str, str]:
    """Normalize receptacle/region mode aliases into ``(receptacle_mode, workspace_region_mode)``."""
    m = str(raw_mode or "surface").strip().lower()
    if m in ("container", "concave_container", "bin", "box", "basket", "drawer", "sink", "bowl", "tray_concave"):
        return ("container", "concave_container")
    return ("surface", "support_surface")


@dataclass(frozen=True)
class ReceptacleModel3D:
    """First-class persistent 3D container or surface receptacle model stored in MVCC SceneStore."""

    receptacle_id: str
    mode: str  # "container" | "surface"
    outer_bounds_xy_m: tuple[float, float, float, float]
    interior_bounds_xy_m: tuple[float, float, float, float]
    center_xy_m: tuple[float, float]
    wall_thickness_m: float
    floor_z_m: float
    rim_z_m: float
    support_plane_z_m: float
    cavity_height_m: float
    open_top: bool = True
    baseline_cursor: SceneCursor | None = None
    source_entity_id: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    outer_polygon_xy_m: tuple[tuple[float, float], ...] | None = None
    interior_polygon_xy_m: tuple[tuple[float, float], ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _polygon_signed_area_xy(poly: Sequence[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    return 0.5 * area2


def _normalize_polygon_xy(polygon_xy_m: Sequence[Sequence[float]]) -> tuple[tuple[float, float], ...]:
    """Validate and normalize a 2D XY polygon into CCW vertex order with >= 3 finite vertices."""
    raw: list[tuple[float, float]] = []
    for pt in polygon_xy_m:
        if len(pt) < 2:
            raise ValueError("polygon_xy_m vertices must each contain at least (x, y)")
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("polygon_xy_m must contain finite (x, y) coordinates")
        if raw and math.hypot(x - raw[-1][0], y - raw[-1][1]) <= 1e-9:
            continue
        raw.append((x, y))
    if len(raw) >= 2 and math.hypot(raw[0][0] - raw[-1][0], raw[0][1] - raw[-1][1]) <= 1e-9:
        raw.pop()
    if len(raw) < 3:
        raise ValueError("polygon_xy_m requires at least 3 distinct (x, y) vertices")
    area = _polygon_signed_area_xy(raw)
    if abs(area) < 1e-6:
        raise ValueError("polygon_xy_m has degenerate zero area")
    if area < 0.0:
        raw.reverse()
    return tuple((round(p[0], 5), round(p[1], 5)) for p in raw)


def _convex_hull_2d_ccw(pts_xy: np.ndarray) -> tuple[tuple[float, float], ...] | None:
    """Fast pure-NumPy 2D convex hull (Andrew's monotone chain) returning CCW vertices."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return None
    # Quantize to 1 mm unique grid and keep per-column min/max y (exact hull pre-reduction in < 0.5 ms)
    q = np.round(pts * 1000.0).astype(np.int64)
    q_u = np.unique(q, axis=0)
    if len(q_u) < 3:
        return None
    # Group by unique quantized x (q_u is already lexicographically sorted by (x, y)!)
    xs_q = q_u[:, 0]
    first_mask = np.empty(len(q_u), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = xs_q[1:] != xs_q[:-1]
    last_mask = np.empty(len(q_u), dtype=bool)
    last_mask[-1] = True
    last_mask[:-1] = xs_q[:-1] != xs_q[1:]
    ext_q = q_u[first_mask | last_mask]
    pts_s = [(float(p[0]) * 1e-3, float(p[1]) * 1e-3) for p in ext_q]
    if len(pts_s) < 3:
        return None

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts_s:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts_s):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3 or abs(_polygon_signed_area_xy(hull)) < 1e-5:
        return None
    return tuple((round(p[0], 5), round(p[1], 5)) for p in hull)


def _polygon_centroid_xy(poly_ccw: Sequence[tuple[float, float]]) -> tuple[float, float]:
    n = len(poly_ccw)
    if n == 0:
        return (0.0, 0.0)
    area = _polygon_signed_area_xy(poly_ccw)
    if abs(area) < 1e-9:
        return (
            float(sum(p[0] for p in poly_ccw) / n),
            float(sum(p[1] for p in poly_ccw) / n),
        )
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = poly_ccw[i]
        x1, y1 = poly_ccw[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
    inv = 1.0 / (6.0 * area)
    return (round(cx * inv, 5), round(cy * inv, 5))


def _is_convex_ccw_polygon(poly_ccw: Sequence[tuple[float, float]]) -> bool:
    n = len(poly_ccw)
    if n < 3:
        return False
    for i in range(n):
        ax, ay = poly_ccw[i]
        bx, by = poly_ccw[(i + 1) % n]
        cx, cy = poly_ccw[(i + 2) % n]
        if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) < -1e-9:
            return False
    return True


def _inward_inset_polygon_xy(
    poly_ccw: Sequence[tuple[float, float]],
    inset_m: float,
) -> tuple[tuple[float, float], ...] | None:
    """Shrink a 2D CCW polygon inward by ``inset_m`` (exact half-plane clipping for convex polygons)."""
    d = float(inset_m)
    if d <= 1e-6:
        return tuple((round(float(p[0]), 5), round(float(p[1]), 5)) for p in poly_ccw)
    n = len(poly_ccw)
    if n < 3:
        return None
    if _is_convex_ccw_polygon(poly_ccw):
        clipped: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in poly_ccw]
        for i in range(n):
            ax, ay = poly_ccw[i]
            bx, by = poly_ccw[(i + 1) % n]
            ex, ey = bx - ax, by - ay
            elen = math.hypot(ex, ey)
            if elen <= 1e-9:
                continue
            # Inward unit normal for CCW edge A -> B
            nx_e, ny_e = -ey / elen, ex / elen
            rhs = nx_e * ax + ny_e * ay + d
            if not clipped:
                return None
            out_poly: list[tuple[float, float]] = []
            m = len(clipped)
            for j in range(m):
                p0 = clipped[j]
                p1 = clipped[(j + 1) % m]
                v0 = nx_e * p0[0] + ny_e * p0[1] - rhs
                v1 = nx_e * p1[0] + ny_e * p1[1] - rhs
                in0 = v0 >= -1e-9
                in1 = v1 >= -1e-9
                if in0 and in1:
                    out_poly.append(p1)
                elif in0 and not in1:
                    denom = v0 - v1
                    if abs(denom) > 1e-12:
                        t = v0 / denom
                        out_poly.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
                elif not in0 and in1:
                    denom = v0 - v1
                    if abs(denom) > 1e-12:
                        t = v0 / denom
                        out_poly.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
                    out_poly.append(p1)
            clipped = out_poly
            if len(clipped) < 3:
                return None
        dedup: list[tuple[float, float]] = []
        for p in clipped:
            if dedup and math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) <= 1e-6:
                continue
            dedup.append(p)
        if len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) <= 1e-6:
            dedup.pop()
        if len(dedup) < 3 or _polygon_signed_area_xy(dedup) < 1e-5:
            return None
        return tuple((round(p[0], 5), round(p[1], 5)) for p in dedup)

    # Non-convex fallback: inward vertex bisector offset clamped toward centroid
    cx, cy = _polygon_centroid_xy(poly_ccw)
    out_nc: list[tuple[float, float]] = []
    for i in range(n):
        p_prev = poly_ccw[(i - 1) % n]
        p_curr = poly_ccw[i]
        p_next = poly_ccw[(i + 1) % n]
        e1x, e1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        e2x, e2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1, l2 = math.hypot(e1x, e1y), math.hypot(e2x, e2y)
        if l1 <= 1e-9 or l2 <= 1e-9:
            out_nc.append(p_curr)
            continue
        n1x, n1y = -e1y / l1, e1x / l1
        n2x, n2y = -e2y / l2, e2x / l2
        bx, by = n1x + n2x, n1y + n2y
        bn = math.hypot(bx, by)
        if bn > 1e-6:
            denom = max(0.4, 1.0 + n1x * n2x + n1y * n2y)
            scale = min(2.2, 1.0 / denom)
            out_nc.append((round(p_curr[0] + d * scale * (bx / bn), 5), round(p_curr[1] + d * scale * (by / bn), 5)))
        else:
            vx, vy = cx - p_curr[0], cy - p_curr[1]
            vn = max(1e-6, math.hypot(vx, vy))
            step = min(d, 0.45 * vn)
            out_nc.append((round(p_curr[0] + step * (vx / vn), 5), round(p_curr[1] + step * (vy / vn), 5)))
    if len(out_nc) < 3 or _polygon_signed_area_xy(out_nc) < 1e-5:
        return None
    return tuple(out_nc)


def _points_in_polygon_and_edge_dist(
    pts_xy: np.ndarray,
    poly_xy: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact point-in-polygon mask and minimum Euclidean distance to polygon edges."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    n_pts = len(pts)
    if n_pts == 0:
        return np.zeros((0,), dtype=bool), np.zeros((0,), dtype=np.float64)
    poly = np.asarray(poly_xy, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return np.zeros((n_pts,), dtype=bool), np.zeros((n_pts,), dtype=np.float64)
    a = poly
    b = np.roll(poly, -1, axis=0)
    px = pts[:, 0:1]
    py = pts[:, 1:2]
    ax = a[None, :, 0]
    ay = a[None, :, 1]
    bx = b[None, :, 0]
    by = b[None, :, 1]

    # Exact point-to-segment distance across all edges
    ab_x = bx - ax
    ab_y = by - ay
    ab_len2 = np.maximum(ab_x * ab_x + ab_y * ab_y, 1e-18)
    t = np.clip(((px - ax) * ab_x + (py - ay) * ab_y) / ab_len2, 0.0, 1.0)
    dx = px - (ax + t * ab_x)
    dy = py - (ay + t * ab_y)
    min_edge_dist = np.sqrt(np.min(dx * dx + dy * dy, axis=1))

    # Vectorized ray-casting (even-odd) + boundary inclusion
    cond = (ay > py) != (by > py)
    dy_e = by - ay
    safe_dy = np.where(np.abs(dy_e) > 1e-12, dy_e, 1e-12)
    x_int = ax + (py - ay) * (bx - ax) / safe_dy
    inside = ((np.sum(cond & (px < x_int), axis=1) % 2) == 1) | (min_edge_dist <= 1e-7)
    return inside, min_edge_dist


@dataclass
class RegionInteriorMemory3D:
    """MVCC-scoped persistent multi-view interior cavity memory for a registered ReceptacleModel3D."""

    region_id: str
    interior_bounds_xy_m: tuple[float, float, float, float]
    floor_z_m: float
    rim_z_m: float
    pitch_m: float
    zmax_grid: np.ndarray
    obs_mask: np.ndarray
    views: dict[str, CalibratedCameraObservation]
    observation_cursor: SceneCursor
    observation_ns: int | None = None
    max_age_revisions: int | None = None
    interior_entity_ids: tuple[str, ...] = ()
    merged_voxel_count: int = 0


@dataclass(frozen=True)
class DropSlot3D:
    """Collision-free, wall-cleared interior placement slot inside a ReceptacleModel3D."""

    slot_index: int
    drop_xyz_m: tuple[float, float, float]
    release_z_m: float
    wall_margin_m: float
    clearance_m: float
    visibility: str  # "visible" | "unknown"
    score: float
    certifying_camera_id: str | None = None
    is_stacked: bool = False
    placement_mode: str = "floor"  # "floor" | "stable_stack"
    support_surface_z_m: float | None = None
    slot_tier: str = "bare_surface"  # "bare_surface" | "stacked_fallback"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DropSlotProposalVerdict:
    """Ranked interior placement slots verdict for a registered receptacle or region."""

    decision: str  # "ok" | "full" | "unreachable" | "occluded_unknown" | "unknown_region"
    region_id: str
    slots: tuple[DropSlot3D, ...]
    visible_cavity_fraction: float
    receptacle: ReceptacleModel3D | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    @property
    def best_slot(self) -> DropSlot3D | None:
        return self.slots[0] if self.slots else None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["best_slot"] = asdict(self.slots[0]) if self.slots else None
        return out


@dataclass(frozen=True)
class RelocationVerificationVerdict:
    """Whole-cavity volumetric relocation verification verdict with fail-closed occlusion handling."""

    decision: str  # "verified" | "not_present" | "occluded_unknown" | "unavailable"
    entity_id: str
    region_id: str | None
    added_volume_cm3: float
    visible_cavity_fraction: float
    matched_entity_id: str | None
    matched_centroid_xyz_m: tuple[float, float, float] | None
    cross_id_associated: bool
    before_cursor: SceneCursor | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReceptacleStabilityVerdict:
    """Pre-release receptacle/entity occlusion vs genuine rigid-displacement verification verdict."""

    decision: str  # "stable" | "displaced" | "occluded" | "unavailable"
    region_id: str | None
    entity_id: str | None
    displacement_xyz_m: tuple[float, float, float] | None
    displacement_norm_m: float | None
    visible_envelope_fraction: float
    robot_occluded_fraction: float
    extent_consistency_xy: tuple[float, float] | None
    scene_cursor: SceneCursor
    supporting_observations: tuple[SupportingObservation, ...]
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ray_segments_min_dist_to_capsule(
    cam_origin_w: np.ndarray,
    target_pts_w: np.ndarray,
    cap_a: np.ndarray,
    cap_b: np.ndarray,
) -> np.ndarray:
    """Vectorized exact 3D minimum distance from rays ``[cam_origin_w, target_pts_w[i]]`` to segment ``[cap_a, cap_b]``."""
    o = np.asarray(cam_origin_w, dtype=np.float64).reshape(3)
    q = np.asarray(target_pts_w, dtype=np.float64).reshape(-1, 3)
    pa = np.asarray(cap_a, dtype=np.float64).reshape(3)
    pb = np.asarray(cap_b, dtype=np.float64).reshape(3)
    n = len(q)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    u = q - o[None, :]  # (N, 3)
    v = pb - pa  # (3,)
    w = o - pa  # (3,)
    a = np.sum(u * u, axis=1)  # (N,)
    b = u @ v  # (N,)
    c = float(np.dot(v, v))
    d = u @ w  # (N,)
    e = float(np.dot(v, w))
    if c <= 1e-12:
        s = np.clip(-d / np.maximum(a, 1e-12), 0.0, 1.0)
        diff = w[None, :] + s[:, None] * u
        return np.linalg.norm(diff, axis=1)

    denom = a * c - b * b
    parallel = denom < 1e-12
    s_n = np.where(parallel, 0.0, b * e - c * d)
    s_d = np.where(parallel, 1.0, denom)
    t_n = np.where(parallel, e, a * e - b * d)
    t_d = np.where(parallel, c, denom)

    # Clamp s to [0, 1]
    s_neg = s_n < 0.0
    s_n = np.where(s_neg, 0.0, s_n)
    t_n = np.where(s_neg, e, t_n)
    t_d = np.where(s_neg, c, t_d)

    s_gt = s_n > s_d
    s_n = np.where(s_gt, s_d, s_n)
    t_n = np.where(s_gt, e + b, t_n)
    t_d = np.where(s_gt, c, t_d)

    # Clamp t to [0, 1] and recompute s on clamped edge
    t_neg = t_n < 0.0
    t_n = np.where(t_neg, 0.0, t_n)
    s_n = np.where(t_neg, np.where(-d < 0.0, 0.0, np.where(-d > a, s_d, -d)), s_n)
    s_d = np.where(t_neg, np.where((-d >= 0.0) & (-d <= a), a, s_d), s_d)

    t_gt = t_n > t_d
    t_n = np.where(t_gt, t_d, t_n)
    nd_b = -d + b
    s_n = np.where(t_gt, np.where(nd_b < 0.0, 0.0, np.where(nd_b > a, s_d, nd_b)), s_n)
    s_d = np.where(t_gt, np.where((nd_b >= 0.0) & (nd_b <= a), a, s_d), s_d)

    sc = np.where(np.abs(s_n) < 1e-12, 0.0, s_n / np.maximum(s_d, 1e-12))
    tc = np.where(np.abs(t_n) < 1e-12, 0.0, t_n / np.maximum(t_d, 1e-12))
    sc = np.clip(sc, 0.0, 1.0)
    tc = np.clip(tc, 0.0, 1.0)
    diff = w[None, :] + sc[:, None] * u - tc[:, None] * v[None, :]
    return np.linalg.norm(diff, axis=1)


@dataclass(frozen=True)
class SurfaceCluster3D:
    cluster_id: str
    world_centroid_m: tuple[float, float, float]
    world_bounds_m: tuple[float, float, float, float, float, float]  # x0, x1, y0, y1, z0, z1
    pixel_bbox: tuple[int, int, int, int] | None  # x0, y0, x1, y1 when from a single image
    area_cm2: float
    point_count: int
    mean_lab: tuple[float, float, float]
    lab_hist: tuple[float, ...]
    source_camera: str
    source_observation_id: str


@dataclass(frozen=True)
class BoundEntitySurface:
    entity_id: str
    camera_id: str
    calibration_id: str
    pixel_uv: tuple[int, int]
    world_xyz_m: tuple[float, float, float]
    patch_rgb: np.ndarray
    patch_depth_m: np.ndarray
    patch_radius: int
    mean_lab: tuple[float, float, float]
    lab_hist: tuple[float, ...]
    cluster: SurfaceCluster3D | None
    source_observation: SupportingObservation


@dataclass(frozen=True)
class ProjectedPoint2D:
    """Pure geometric 2D projection of a 3D entity, affordance anchor, or external query point."""

    point_id: str
    kind: str  # "entity" | "affordance" | "query_point"
    world_xyz_m: tuple[float, float, float]
    pixel_uv: tuple[float, float] | None
    in_frustum: bool
    camera_depth_m: float | None
    measured_depth_m: float | None
    occlusion_status: str  # "visible_surface" | "free_space" | "occluded" | "masked" | "out_of_frustum" | "unknown"
    entity_id: str | None = None
    lifecycle_state: str | None = None
    affordance_kind: str | None = None
    age_revisions: int | None = None
    last_verified_cursor: SceneCursor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": self.point_id,
            "kind": self.kind,
            "world_xyz_m": list(self.world_xyz_m),
            "pixel_uv": list(self.pixel_uv) if self.pixel_uv is not None else None,
            "in_frustum": bool(self.in_frustum),
            "camera_depth_m": float(self.camera_depth_m) if self.camera_depth_m is not None else None,
            "measured_depth_m": float(self.measured_depth_m) if self.measured_depth_m is not None else None,
            "occlusion_status": self.occlusion_status,
            "entity_id": self.entity_id,
            "lifecycle_state": self.lifecycle_state,
            "affordance_kind": self.affordance_kind,
            "age_revisions": self.age_revisions,
            "last_verified_cursor": asdict(self.last_verified_cursor) if self.last_verified_cursor is not None else None,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ActiveEntitiesProjection:
    """Structured pure-geometry 2D projection bundle for a calibrated camera (zero rendering)."""

    camera_id: str
    observation_id: str
    image_width: int
    image_height: int
    scene_cursor: SceneCursor
    entities: tuple[ProjectedPoint2D, ...]
    affordances: tuple[ProjectedPoint2D, ...]
    query_points: tuple[ProjectedPoint2D, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "observation_id": self.observation_id,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "scene_cursor": asdict(self.scene_cursor),
            "entities": [item.to_dict() for item in self.entities],
            "affordances": [item.to_dict() for item in self.affordances],
            "query_points": [item.to_dict() for item in self.query_points],
        }


@dataclass(frozen=True)
class LocalROIChangeVerdict:
    """Evidence-gated micro-change verdict for a small 3D-ROI sphere across two revisions."""

    decision: str  # "changed" | "unchanged" | "unknown" | "unavailable"
    roi_center_xyz_m: tuple[float, float, float]
    radius_m: float
    before_cursor: SceneCursor
    after_cursor: SceneCursor
    before_visibility: str  # "visible" | "occluded" | "out_of_fov" | "masked" | "unknown"
    after_visibility: str  # "visible" | "occluded" | "out_of_fov" | "masked" | "unknown"
    depth_delta_m: float | None
    appearance_delta: float | None
    normal_delta_deg: float | None
    corroborating_cameras: tuple[str, ...]
    supporting_observations: tuple[SupportingObservation, ...]
    decision_ns: int | None
    decision_clock_id: str | None
    freshness_status: str
    reason: str
    missing_evidence: tuple[str, ...] = ()
    reobservation_hint: ReobservationHint | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    hardware_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FreshnessAudit:
    total_checks: int = 0
    fresh_checks: int = 0
    stale_checks: int = 0
    uncomparable_clock_checks: int = 0
    invalid_time_checks: int = 0

    def record(self, result: ObservationFreshness) -> None:
        self.total_checks += 1
        if result.status == "fresh":
            self.fresh_checks += 1
        elif result.status == "stale":
            self.stale_checks += 1
        elif result.reason == "different_clock_domains":
            self.uncomparable_clock_checks += 1
        else:
            self.invalid_time_checks += 1

    @property
    def out_of_window_count(self) -> int:
        return self.stale_checks + self.uncomparable_clock_checks + self.invalid_time_checks

    def to_dict(self) -> dict[str, int]:
        return {
            "total_checks": self.total_checks,
            "fresh_checks": self.fresh_checks,
            "stale_checks": self.stale_checks,
            "uncomparable_clock_checks": self.uncomparable_clock_checks,
            "invalid_time_checks": self.invalid_time_checks,
            "out_of_window_count": self.out_of_window_count,
        }


def compute_lab_signature(rgb_pixels: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, ...]]:
    """Compute mean CIE-Lab color and normalized 3x8-bin histogram."""
    if len(rgb_pixels) == 0:
        return (0.0, 128.0, 128.0), tuple([0.0] * 24)
    lab = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2Lab).reshape(-1, 3).astype(np.float64)
    mean_lab = (float(lab[:, 0].mean()), float(lab[:, 1].mean()), float(lab[:, 2].mean()))
    hists: list[float] = []
    for ch in range(3):
        h, _ = np.histogram(lab[:, ch], bins=8, range=(0.0, 256.0))
        h = h.astype(np.float64)
        s = float(h.sum())
        if s > 0:
            h /= s
        hists.extend(float(v) for v in h)
    return mean_lab, tuple(hists)


def lab_appearance_similarity(
    mean_a: tuple[float, float, float],
    hist_a: tuple[float, ...],
    mean_b: tuple[float, float, float],
    hist_b: tuple[float, ...],
) -> float:
    """Bounded [0, 1] appearance similarity weighting chroma over luminance for shadow tolerance."""
    ha = np.asarray(hist_a, dtype=np.float64)
    hb = np.asarray(hist_b, dtype=np.float64)
    inter = float(np.minimum(ha, hb).sum()) / 3.0
    da = np.asarray(mean_a, dtype=np.float64)
    db = np.asarray(mean_b, dtype=np.float64)
    chroma_dist = float(np.linalg.norm(da[1:] - db[1:]))
    lum_dist = abs(float(da[0] - db[0]))
    color_score = float(np.exp(-((chroma_dist / 28.0) ** 2 + (lum_dist / 65.0) ** 2)))
    return float(np.clip(0.55 * inter + 0.45 * color_score, 0.0, 1.0))


def _relocation_appearance_similarity(
    mean_a: tuple[float, float, float],
    hist_a: tuple[float, ...],
    mean_b: tuple[float, float, float],
    hist_b: tuple[float, ...],
) -> float:
    """Shadow-tolerant CIE-Lab appearance similarity for cross-location relocation verification.

    Preserves strict rejection of foreign hues, colored-vs-gray tabletops, and extreme
    white/black luminance flips while tolerating physical shading/dark-tray attenuation
    (where RGB scales multiplicatively so Lab lightness L and chroma magnitude shrink
    together while hue angle and C/L saturation ratio stay invariant).
    """
    base_sim = lab_appearance_similarity(mean_a, hist_a, mean_b, hist_b)
    da = np.asarray(mean_a, dtype=np.float64)
    db = np.asarray(mean_b, dtype=np.float64)
    lum_dist = abs(float(da[0] - db[0]))
    if lum_dist > 115.0:
        return base_sim
    best = base_sim

    # 1. Chromatic illumination-invariant hue + saturation-ratio match (handles dark-tray shadows)
    ab_a = da[1:] - 128.0
    ab_b = db[1:] - 128.0
    c_a = float(np.linalg.norm(ab_a))
    c_b = float(np.linalg.norm(ab_b))
    if c_a >= 10.0 and c_b >= 8.0:
        cos_hue = float(np.dot(ab_a, ab_b) / (c_a * c_b))
        sat_a = c_a / max(float(da[0]), 20.0)
        sat_b = c_b / max(float(db[0]), 20.0)
        sat_ratio = min(sat_a, sat_b) / max(sat_a, sat_b, 1e-6)
        if cos_hue >= 0.92 and sat_ratio >= 0.55:
            illum_sim = float(
                np.clip(
                    0.55 * cos_hue + 0.30 * sat_ratio + 0.15 * math.exp(-((lum_dist / 130.0) ** 2)),
                    0.0,
                    1.0,
                )
            )
            best = max(best, illum_sim)

    # 2. Low-saturation / neutral object shadow tolerance (requires tight chroma & moderate L shift)
    chroma_dist = float(np.linalg.norm(da[1:] - db[1:]))
    if chroma_dist <= 18.0 and lum_dist <= 95.0:
        ha = np.asarray(hist_a, dtype=np.float64)
        hb = np.asarray(hist_b, dtype=np.float64)
        if len(ha) >= 24 and len(hb) >= 24:
            inter_ab = float(np.minimum(ha[8:24], hb[8:24]).sum()) / 2.0
        else:
            inter_ab = float(np.minimum(ha, hb).sum()) / 3.0
        if inter_ab >= 0.65:
            chroma_score = float(math.exp(-((chroma_dist / 24.0) ** 2 + (lum_dist / 135.0) ** 2)))
            shadow_sim = float(np.clip(0.50 * inter_ab + 0.50 * chroma_score, 0.0, 1.0))
            best = max(best, shadow_sim)

    return best


def estimate_support_plane_z(
    world_pts: np.ndarray,
    *,
    workspace_xy: tuple[float, float, float, float] | None = None,
) -> float:
    """Estimate the dominant horizontal supporting plane height in world Z."""
    pts = world_pts.reshape(-1, 3)
    m = np.isfinite(pts).all(axis=1)
    if workspace_xy is not None:
        x0, x1, y0, y1 = workspace_xy
        m &= (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    if not m.any():
        valid = np.isfinite(pts[:, 2])
        return float(np.median(pts[valid, 2])) if valid.any() else 0.0
    zs = pts[m, 2]
    lo, hi = float(np.percentile(zs, 2)), float(np.percentile(zs, 95))
    if hi - lo < 0.01:
        return float(np.median(zs))
    bins = max(8, int(np.ceil((hi - lo) / 0.005)))
    counts, edges = np.histogram(zs, bins=bins, range=(lo, hi))
    peak = int(np.argmax(counts))
    band = (zs >= edges[peak] - 0.008) & (zs <= edges[peak + 1] + 0.008)
    return float(np.median(zs[band])) if band.any() else float(np.median(zs))


def infer_workspace_bounds_xy(
    views: Mapping[str, CalibratedCameraObservation],
    *,
    anchor_xy: tuple[float, float] | None = None,
    half_extent_m: float = 0.50,
) -> tuple[float, float, float, float]:
    """Derive a finite XY workspace box from calibrated observations without hardcoded scene coords."""
    if anchor_xy is not None:
        return (
            float(anchor_xy[0] - half_extent_m),
            float(anchor_xy[0] + half_extent_m),
            float(anchor_xy[1] - half_extent_m),
            float(anchor_xy[1] + half_extent_m),
        )
    xs_all: list[np.ndarray] = []
    ys_all: list[np.ndarray] = []
    for v in views.values():
        pw = v.depth_to_world()
        val = v.effective_valid_mask()
        if val.any():
            pts = pw[val]
            xs_all.append(pts[:, 0])
            ys_all.append(pts[:, 1])
    if not xs_all:
        return (-half_extent_m, half_extent_m, -half_extent_m, half_extent_m)
    xs = np.concatenate(xs_all)
    ys = np.concatenate(ys_all)
    # Trim far background outliers (5th..95th percentiles)
    x0, x1 = float(np.percentile(xs, 8)), float(np.percentile(xs, 92))
    y0, y1 = float(np.percentile(ys, 8)), float(np.percentile(ys, 92))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx = min(max(0.35, 0.5 * (x1 - x0)), 0.75)
    hy = min(max(0.35, 0.5 * (y1 - y0)), 0.75)
    return (cx - hx, cx + hx, cy - hy, cy + hy)


def build_world_heightfield(
    views: Sequence[CalibratedCameraObservation],
    *,
    bounds_xy_m: tuple[float, float, float, float],
    z_min_m: float,
    z_max_m: float,
    pitch_m: float = 0.005,
    pixel_masks_by_camera: Mapping[str, np.ndarray] | None = None,
    robot_link_capsules_world: Sequence[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse multi-view calibrated RGB-D observations into a world-frame 2.5D max-Z heightfield.

    When ``pixel_masks_by_camera`` is provided, only views present in the mapping contribute
    and only pixels where the per-camera boolean mask is True are projected. When
    ``robot_link_capsules_world`` is provided, points falling inside the robot link capsules
    are stripped before heightfield aggregation.
    Returns ``(z_max_grid, observed_mask)`` of shape ``(nx, ny)``.
    """
    x0, x1, y0, y1 = bounds_xy_m
    nx = max(4, int(np.ceil((x1 - x0) / pitch_m)))
    ny = max(4, int(np.ceil((y1 - y0) / pitch_m)))
    zmax = np.full((nx, ny), -np.inf, dtype=np.float64)
    obs = np.zeros((nx, ny), dtype=bool)
    x_hi = x0 + nx * pitch_m
    y_hi = y0 + ny * pitch_m
    box_3d = (float(x0), float(x_hi), float(y0), float(y_hi), float(z_min_m), float(z_max_m))
    norm_caps = None
    if robot_link_capsules_world:
        from evidencescene.volumetric.clearance_field import (
            mask_points_in_world_capsules,
            normalize_world_capsules,
        )

        norm_caps = normalize_world_capsules(robot_link_capsules_world)
    for view in views:
        mask_full: np.ndarray | None = None
        if pixel_masks_by_camera is not None:
            cam_mask = pixel_masks_by_camera.get(view.camera_id)
            if cam_mask is None:
                continue
            m_bool = np.asarray(cam_mask, dtype=bool)
            if m_bool.shape != view.depth_m.shape:
                raise ValueError(
                    f"entity_mask_by_camera[{view.camera_id!r}] shape {m_bool.shape} mismatches depth shape {view.depth_m.shape}"
                )
            mask_full = m_bool
        roi = view.project_aabb_to_pixel_roi(box_3d, pad_px=3)
        if roi is None:
            continue
        v0, v1, u0, u1 = roi
        m_roi = mask_full[v0:v1, u0:u1] if mask_full is not None else None
        roi_area = (v1 - v0) * (u1 - u0)
        # Safe oversampling stride: only stride=2 when ROI is large AND pixel footprint <= 0.45*pitch_m
        # (so every heightfield cell still receives multiple physical depth samples with zero cell gaps).
        st = 1
        if roi_area > 24000 and mask_full is None:
            fx_h, fy_h, _, _ = view.intrinsics_tuple
            vc, uc = (v0 + v1) // 2, (u0 + u1) // 2
            zc_est = float(view.depth_m[vc, uc])
            if not (math.isfinite(zc_est) and view.min_depth_m <= zc_est <= view.max_depth_m):
                zc_est = float(np.linalg.norm(np.asarray(view.camera_position_m) - np.array([0.5 * (x0 + x_hi), 0.5 * (y0 + y_hi), 0.5 * (z_min_m + z_max_m)])))
            px_m = zc_est / max(min(fx_h, fy_h), 1.0)
            if px_m <= 0.45 * float(pitch_m):
                st = 2
        pts, _, _ = view.backproject_roi(v0, v1, u0, u1, mask_roi=m_roi, stride=st)
        if len(pts) == 0:
            continue
        in_box = (
            (pts[:, 0] >= x0)
            & (pts[:, 0] < x_hi)
            & (pts[:, 1] >= y0)
            & (pts[:, 1] < y_hi)
            & (pts[:, 2] >= z_min_m)
            & (pts[:, 2] <= z_max_m)
        )
        if not in_box.any():
            continue
        p = pts[in_box]
        if norm_caps:
            in_rob = mask_points_in_world_capsules(p, norm_caps, pad_m=0.008)
            if np.any(in_rob):
                p = p[~in_rob]
                if len(p) == 0:
                    continue
        ix = np.clip(((p[:, 0] - x0) / pitch_m).astype(int), 0, nx - 1)
        iy = np.clip(((p[:, 1] - y0) / pitch_m).astype(int), 0, ny - 1)
        np.maximum.at(zmax, (ix, iy), p[:, 2])
        obs[ix, iy] = True
    return zmax, obs


def reconstruct_region_from_rgbd(
    view: CalibratedCameraObservation,
    source_obs: SupportingObservation,
    *,
    region_id: str,
    mode: str = "concave_container",
    seed_world_xyz: tuple[float, float, float] | None = None,
    seed_pixel_uv: tuple[int, int] | None = None,
    workspace_bounds_xy_m: tuple[float, float, float, float] | None = None,
    wall_inset_m: float = 0.025,
) -> WorkspaceRegion3D | None:
    """Reconstruct a 3D concave container or planar support surface purely from calibrated RGB-D."""
    if mode not in ("concave_container", "support_surface"):
        raise ValueError("mode must be 'concave_container' or 'support_surface'")
    pw = view.depth_to_world()
    valid = view.effective_valid_mask()
    if not valid.any():
        return None
    ws_xy = workspace_bounds_xy_m if workspace_bounds_xy_m is not None else infer_workspace_bounds_xy({view.camera_id: view})
    support_z = estimate_support_plane_z(pw[valid], workspace_xy=ws_xy)

    seed_xy: tuple[float, float] | None = None
    seed_z: float | None = None
    if seed_world_xyz is not None:
        seed_xy = (float(seed_world_xyz[0]), float(seed_world_xyz[1]))
        seed_z = float(seed_world_xyz[2])
    elif seed_pixel_uv is not None:
        u, v = int(seed_pixel_uv[0]), int(seed_pixel_uv[1])
        h, w = pw.shape[:2]
        if 0 <= u < w and 0 <= v < h and valid[v, u]:
            seed_xy = (float(pw[v, u, 0]), float(pw[v, u, 1]))
            seed_z = float(pw[v, u, 2])

    if seed_xy is not None:
        x0, x1 = seed_xy[0] - 0.24, seed_xy[0] + 0.24
        y0, y1 = seed_xy[1] - 0.24, seed_xy[1] + 0.24
    else:
        x0, x1, y0, y1 = ws_xy

    pitch = 0.005
    min_h = 0.012 if mode == "concave_container" else 0.004
    occ_h = 0.020 if mode == "concave_container" else 0.005
    # When a 3D seed height is provided, cap z_max relative to seed_z so an adjacent
    # tall fixture (cabinet/shelf/bottle) cannot merge with or hijack a small bowl/plate!
    z_cap = support_z + 0.30
    if seed_z is not None and np.isfinite(seed_z):
        z_cap = min(z_cap, max(support_z + 0.06, seed_z + (0.14 if mode == "concave_container" else 0.06)))
    zmax, obs = build_world_heightfield(
        [view],
        bounds_xy_m=(x0, x1, y0, y1),
        z_min_m=support_z + min_h,
        z_max_m=z_cap,
        pitch_m=pitch,
    )
    occ = obs & (zmax > support_z + occ_h)
    lbl, n = ndimage.label(occ)

    best_score = -1.0
    best_region: WorkspaceRegion3D | None = None
    min_cells = 80 if mode == "concave_container" else 50
    min_span = 0.08 if mode == "concave_container" else 0.07
    for k in range(1, n + 1):
        xs, ys = np.where(lbl == k)
        if len(xs) < min_cells:
            continue
        wx = x0 + xs * pitch
        wy = y0 + ys * pitch
        bx0, bx1 = float(wx.min()), float(wx.max())
        by0, by1 = float(wy.min()), float(wy.max())
        span_x, span_y = bx1 - bx0, by1 - by0
        if span_x < min_span or span_y < min_span or span_x > 0.50 or span_y > 0.50:
            continue
        cx_b, cy_b = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        if seed_xy is not None:
            contains_seed = (bx0 - 0.015 <= seed_xy[0] <= bx1 + 0.015) and (by0 - 0.015 <= seed_xy[1] <= by1 + 0.015)
            min_pt_dist = float(np.min(np.hypot(wx - seed_xy[0], wy - seed_xy[1])))
            center_dist = float(np.hypot(cx_b - seed_xy[0], cy_b - seed_xy[1]))
            if center_dist > 0.20 and not contains_seed:
                continue
            # Strictly prioritize the component enclosing/touching seed_xy over larger nearby fixtures!
            score = (5000.0 if contains_seed else 0.0) + 1000.0 / (0.015 + min_pt_dist) + 200.0 / (0.02 + center_dist)
        else:
            score = float(len(xs))
        perim = (np.abs(wx - cx_b) > span_x * 0.34) | (np.abs(wy - cy_b) > span_y * 0.34)
        if mode == "concave_container":
            rim_z = float(np.percentile(zmax[xs[perim], ys[perim]], 80)) if perim.any() else float(np.percentile(zmax[xs, ys], 85))
            floor_z = support_z + 0.012
            inset = min(wall_inset_m, 0.25 * min(span_x, span_y))
        else:
            surface_z = float(np.median(zmax[xs, ys]))
            rim_z = surface_z
            floor_z = surface_z
            inset = min(0.015, 0.15 * min(span_x, span_y))
        in_x0, in_x1 = bx0 + inset, bx1 - inset
        in_y0, in_y1 = by0 + inset, by1 - inset
        if score > best_score:
            best_score = score
            best_region = WorkspaceRegion3D(
                region_id=region_id,
                mode=mode,
                support_plane_z_m=support_z,
                floor_z_m=floor_z,
                rim_z_m=rim_z,
                outer_bounds_xy_m=(bx0, bx1, by0, by1),
                interior_bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
                center_xy_m=(cx_b, cy_b),
                source_observation=source_obs,
            )

    # Fallback for flush flat support surfaces (e.g. a thin mat or painted burner flush with counter)
    if best_region is None and mode == "support_surface" and seed_xy is not None:
        surf_z = seed_z if seed_z is not None else support_z
        half = 0.09
        return WorkspaceRegion3D(
            region_id=region_id,
            mode="support_surface",
            support_plane_z_m=support_z,
            floor_z_m=surf_z,
            rim_z_m=surf_z,
            outer_bounds_xy_m=(seed_xy[0] - half, seed_xy[0] + half, seed_xy[1] - half, seed_xy[1] + half),
            interior_bounds_xy_m=(seed_xy[0] - half + 0.015, seed_xy[0] + half - 0.015, seed_xy[1] - half + 0.015, seed_xy[1] + half - 0.015),
            center_xy_m=seed_xy,
            source_observation=source_obs,
        )
    return best_region


def extract_surface_clusters(
    view: CalibratedCameraObservation,
    *,
    support_plane_z_m: float,
    workspace_bounds_xy_m: tuple[float, float, float, float],
    exclude_xy_bounds: tuple[float, float, float, float] | None = None,
    min_height_m: float = 0.010,
    max_height_m: float = 0.25,
    min_area_cm2: float = 1.8,
) -> list[SurfaceCluster3D]:
    """Segment distinct elevated 3D objects resting on a support plane from a calibrated view."""
    pw = view.depth_to_world()
    valid = view.effective_valid_mask()
    area_map = view.pixel_area_cm2()
    wx0, wx1, wy0, wy1 = workspace_bounds_xy_m
    fg = (
        valid
        & (pw[..., 0] >= wx0)
        & (pw[..., 0] <= wx1)
        & (pw[..., 1] >= wy0)
        & (pw[..., 1] <= wy1)
        & (pw[..., 2] > support_plane_z_m + min_height_m)
        & (pw[..., 2] < support_plane_z_m + max_height_m)
    )
    if exclude_xy_bounds is not None:
        ex0, ex1, ey0, ey1 = exclude_xy_bounds
        in_ex = (
            (pw[..., 0] >= ex0 - 0.020)
            & (pw[..., 0] <= ex1 + 0.020)
            & (pw[..., 1] >= ey0 - 0.020)
            & (pw[..., 1] <= ey1 + 0.020)
        )
        fg &= ~in_ex
    lbl, n = ndimage.label(fg)
    clusters: list[SurfaceCluster3D] = []
    for k in range(1, n + 1):
        vs, us = np.where(lbl == k)
        if len(vs) < 12:
            continue
        area_cm2 = float(area_map[vs, us].sum())
        if area_cm2 < min_area_cm2:
            continue
        pts = pw[vs, us]
        if float(np.percentile(pts[:, 2], 95)) > support_plane_z_m + max_height_m - 0.01:
            continue
        mean_lab, hist = compute_lab_signature(view.rgb[vs, us])
        clusters.append(
            SurfaceCluster3D(
                cluster_id=f"cluster_{len(clusters)}",
                world_centroid_m=(float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].mean())),
                world_bounds_m=(
                    float(pts[:, 0].min()),
                    float(pts[:, 0].max()),
                    float(pts[:, 1].min()),
                    float(pts[:, 1].max()),
                    float(pts[:, 2].min()),
                    float(pts[:, 2].max()),
                ),
                pixel_bbox=(int(us.min()), int(vs.min()), int(us.max()), int(vs.max())),
                area_cm2=area_cm2,
                point_count=int(len(vs)),
                mean_lab=mean_lab,
                lab_hist=hist,
                source_camera=view.camera_id,
                source_observation_id=view.observation_id,
            )
        )
    return clusters


def _normalize_obb_spec(
    obb_like: Any | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Normalize an ``ObjectState3D``, ``OrientedBox3D``, or mapping into ``(center_3, extents_3, R_3x3)``."""
    if obb_like is None:
        return None
    if hasattr(obb_like, "obb") and getattr(obb_like, "obb") is not None:
        obb_like = getattr(obb_like, "obb")
    if hasattr(obb_like, "center_xyz_m") and hasattr(obb_like, "extents_xyz_m"):
        center = np.asarray(obb_like.center_xyz_m, dtype=np.float64).reshape(3)
        extents = np.asarray(obb_like.extents_xyz_m, dtype=np.float64).reshape(3)
        if hasattr(obb_like, "rotation_matrix") and callable(obb_like.rotation_matrix):
            rot = np.asarray(obb_like.rotation_matrix(), dtype=np.float64).reshape(3, 3)
        elif hasattr(obb_like, "rotation_3x3"):
            rot = np.asarray(obb_like.rotation_3x3, dtype=np.float64).reshape(3, 3)
        else:
            rot = np.eye(3, dtype=np.float64)
    elif isinstance(obb_like, Mapping):
        if "obb" in obb_like and obb_like["obb"] is not None:
            return _normalize_obb_spec(obb_like["obb"])
        if "center_xyz_m" in obb_like and "extents_xyz_m" in obb_like:
            center = np.asarray(obb_like["center_xyz_m"], dtype=np.float64).reshape(3)
            extents = np.asarray(obb_like["extents_xyz_m"], dtype=np.float64).reshape(3)
            raw_r = obb_like.get("rotation_3x3")
            rot = np.asarray(raw_r, dtype=np.float64).reshape(3, 3) if raw_r is not None else np.eye(3, dtype=np.float64)
        elif "bounds_xyz_m" in obb_like:
            b = np.asarray(obb_like["bounds_xyz_m"], dtype=np.float64).reshape(6)
            center = np.array([0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])], dtype=np.float64)
            extents = np.array([max(1e-4, b[1] - b[0]), max(1e-4, b[3] - b[2]), max(1e-4, b[5] - b[4])], dtype=np.float64)
            rot = np.eye(3, dtype=np.float64)
        else:
            return None
    else:
        return None
    if not (np.isfinite(center).all() and np.isfinite(extents).all() and np.isfinite(rot).all()):
        return None
    if np.any(extents <= 0.0):
        return None
    return center, extents, rot


def _obb_xy_mask_on_grid(
    obb_spec: tuple[np.ndarray, np.ndarray, np.ndarray],
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    margin_xy_m: float = 0.0,
) -> np.ndarray:
    """Evaluate oriented 2D XY membership on a ``(nx, ny)`` world coordinate meshgrid."""
    c, ext, R = obb_spec
    dx = gx - c[0]
    dy = gy - c[1]
    # Project horizontal displacement onto OBB local X/Y axes (columns 0 and 1 of R)
    lx = dx * R[0, 0] + dy * R[1, 0]
    ly = dx * R[0, 1] + dy * R[1, 1]
    hx = max(1e-4, 0.5 * float(ext[0]) + float(margin_xy_m))
    hy = max(1e-4, 0.5 * float(ext[1]) + float(margin_xy_m))
    return (np.abs(lx) <= hx) & (np.abs(ly) <= hy)


def estimate_local_support_plane_z(
    views: Sequence[CalibratedCameraObservation],
    seed_world_xyz_m: tuple[float, float, float],
    *,
    obb_spec: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    obb_min_z_m: float | None = None,
    inner_exclude_radius_m: float = 0.055,
    outer_search_radius_m: float = 0.22,
    max_drop_m: float = 0.28,
) -> float | None:
    """Estimate the local supporting surface height directly beneath ``seed_world_xyz_m``.

    Prevents objects resting on elevated shelves or upper cabinet dividers from inheriting a
    lower global countertop height. When ``obb_min_z_m`` is available (e.g., from Pillar 1
    ``ObjectState3D``), snaps to a measured horizontal surface in the surrounding shelf annulus
    near ``obb_min_z_m`` and otherwise falls back cleanly to ``obb_min_z_m``.
    """
    sx, sy, sz = (float(seed_world_xyz_m[0]), float(seed_world_xyz_m[1]), float(seed_world_xyz_m[2]))
    r_out = float(outer_search_radius_m)
    z_lo_search = (
        min(sz, float(obb_min_z_m)) - float(max_drop_m) - 0.12
        if obb_min_z_m is not None and np.isfinite(float(obb_min_z_m))
        else sz - float(max_drop_m) - 0.12
    )
    z_hi_search = sz + 0.25
    search_aabb = (sx - r_out, sx + r_out, sy - r_out, sy + r_out, z_lo_search, z_hi_search)
    pts_list: list[np.ndarray] = []
    for view in views:
        roi = view.project_aabb_to_pixel_roi(search_aabb, pad_px=4)
        if roi is None:
            continue
        v0, v1, u0, u1 = roi
        st_sup = 2 if ((v1 - v0) * (u1 - u0)) > 20000 else 1
        pts, _, _ = view.backproject_roi(v0, v1, u0, u1, stride=st_sup)
        if len(pts) == 0:
            continue
        d_xy = np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)
        keep = d_xy <= r_out
        if keep.any():
            pts_list.append(pts[keep])
    pts_all = np.vstack(pts_list) if pts_list else np.zeros((0, 3), dtype=np.float64)

    def _hist_peak_z(zs: np.ndarray, *, prefer_highest_significant: bool) -> float | None:
        if len(zs) < 16:
            return None
        lo = float(np.percentile(zs, 2))
        hi = float(np.percentile(zs, 98))
        if hi - lo < 0.01:
            return float(np.median(zs))
        bins = max(6, int(np.ceil((hi - lo) / 0.005)))
        counts, edges = np.histogram(zs, bins=bins, range=(lo, hi))
        max_c = int(np.max(counts))
        if max_c < 12:
            return None
        if prefer_highest_significant:
            sig = np.where(counts >= max(15, int(0.25 * max_c)))[0]
            peak = int(sig[-1]) if len(sig) > 0 else int(np.argmax(counts))
        else:
            peak = int(np.argmax(counts))
        band = (zs >= edges[peak] - 0.008) & (zs <= edges[peak + 1] + 0.008)
        return float(np.median(zs[band])) if int(np.sum(band)) >= 12 else float(np.median(zs))

    if len(pts_all) > 0:
        if obb_spec is not None:
            c, ext, R = obb_spec
            rel_xy = pts_all[:, :2] - c[:2]
            lx = rel_xy[:, 0] * R[0, 0] + rel_xy[:, 1] * R[1, 0]
            ly = rel_xy[:, 0] * R[0, 1] + rel_xy[:, 1] * R[1, 1]
            outside_obj = (np.abs(lx) > 0.5 * float(ext[0]) + 0.012) | (np.abs(ly) > 0.5 * float(ext[1]) + 0.012)
        else:
            outside_obj = np.hypot(pts_all[:, 0] - sx, pts_all[:, 1] - sy) >= float(inner_exclude_radius_m)
    else:
        outside_obj = np.zeros((0,), dtype=bool)

    if obb_min_z_m is not None and np.isfinite(float(obb_min_z_m)):
        ref_z = float(obb_min_z_m)
        if len(pts_all) > 0:
            near_base = outside_obj & (pts_all[:, 2] >= ref_z - 0.045) & (pts_all[:, 2] <= min(ref_z + 0.020, sz - 0.004))
            z_snap = _hist_peak_z(pts_all[near_base, 2], prefer_highest_significant=False)
            if z_snap is not None and z_snap <= ref_z + 0.015:
                return z_snap
        return ref_z

    if len(pts_all) == 0:
        return None
    below_seed = (pts_all[:, 2] >= sz - float(max_drop_m)) & (pts_all[:, 2] <= sz - 0.012)
    annulus_sel = outside_obj & below_seed
    if int(np.sum(annulus_sel)) >= 20:
        z_local = _hist_peak_z(pts_all[annulus_sel, 2], prefer_highest_significant=True)
        if z_local is not None:
            return z_local
    if int(np.sum(below_seed)) >= 20:
        return _hist_peak_z(pts_all[below_seed, 2], prefer_highest_significant=True)
    return None


def reconstruct_entity_geometry_from_rgbd(
    views: Sequence[CalibratedCameraObservation],
    *,
    entity_id: str,
    seed_world_xyz_m: tuple[float, float, float],
    support_plane_z_m: float,
    search_radius_m: float = 0.14,
    pitch_m: float = 0.003,
    entity_mask_by_camera: Mapping[str, np.ndarray] | None = None,
    entity_obb: Any | None = None,
    exclude_obbs: Sequence[Any] = (),
    obb_margin_xy_m: float = 0.018,
    obb_margin_z_m: float = 0.015,
) -> tuple[EntityGeometry3D | None, tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
    """Fuse multi-view calibrated RGB-D into a 3D entity surface cluster centered on its true top face.

    Isolates the upper surface band to eliminate oblique-view front-wall centroid/height bias,
    returning ``(EntityGeometry3D | None, (zmax, obs, entity_cell_mask, x0, y0))``.

    When ``entity_mask_by_camera`` or ``entity_obb`` (e.g. from Pillar 1 ``ObjectState3D``) is
    supplied, foreground extraction is constrained to that entity mask / oriented bounding box
    (excluding adjacent walls and known neighboring OBBs) while preserving the full surrounding
    heightfield ``(zmax, obs)`` for obstacle clearance checks.
    """
    sx, sy, sz = (float(seed_world_xyz_m[0]), float(seed_world_xyz_m[1]), float(seed_world_xyz_m[2]))
    obb_spec = _normalize_obb_spec(entity_obb)
    eff_radius = float(search_radius_m)
    grid_cx, grid_cy = sx, sy
    if obb_spec is not None:
        c_obb, ext_obb, _ = obb_spec
        half_diag_xy = 0.5 * float(np.hypot(ext_obb[0], ext_obb[1]))
        # Ensure genuinely oversized OBBs are never truncated by the 14 cm default window
        eff_radius = min(0.35, max(eff_radius, half_diag_xy + float(obb_margin_xy_m) + 0.04))
        if float(np.hypot(c_obb[0] - sx, c_obb[1] - sy)) <= max(0.08, half_diag_xy + 0.03):
            grid_cx, grid_cy = float(c_obb[0]), float(c_obb[1])
    x0, x1 = grid_cx - eff_radius, grid_cx + eff_radius
    y0, y1 = grid_cy - eff_radius, grid_cy + eff_radius
    # Cap z_max relative to seed/OBB height so overhanging shelves/cabinets above a low object
    # do not overwrite the object's own 2.5D heightfield (approach corridor check catches them!).
    if obb_spec is not None:
        obb_z_min = float(obb_spec[0][2] - 0.5 * obb_spec[1][2])
        obb_z_max = float(obb_spec[0][2] + 0.5 * obb_spec[1][2])
        z_cap = min(support_plane_z_m + 0.35, max(support_plane_z_m + 0.10, obb_z_max + float(obb_margin_z_m), sz + 0.06))
    else:
        obb_z_min = None
        obb_z_max = None
        z_cap = min(support_plane_z_m + 0.28, max(support_plane_z_m + 0.10, sz + 0.09))

    zmax, obs = build_world_heightfield(
        views,
        bounds_xy_m=(x0, x1, y0, y1),
        z_min_m=support_plane_z_m - 0.02,
        z_max_m=z_cap,
        pitch_m=pitch_m,
    )
    empty_aux = (zmax, obs, np.zeros_like(obs, dtype=bool), x0, y0)
    occ = obs & (zmax > support_plane_z_m + 0.008)

    def _pick_component(
        mask: np.ndarray,
        *,
        group_dilate: int = 1,
        anchor_xy: tuple[float, float] = (sx, sy),
        max_anchor_dist: float = 0.045,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        # Bridge sub-pixel sampling gaps on coarse/far depth sensors without inflating measured coordinates!
        grouped = ndimage.binary_dilation(mask, iterations=group_dilate) if group_dilate > 0 else mask
        lbl, n = ndimage.label(grouped)
        best_dist = float(max_anchor_dist)
        best_k = -1
        ax, ay = anchor_xy
        for k in range(1, n + 1):
            # Restrict back to true measured cells inside this connected group
            comp = (lbl == k) & mask
            ixs, iys = np.where(comp)
            if len(ixs) < 8:
                continue
            wx = x0 + (ixs + 0.5) * pitch_m
            wy = y0 + (iys + 0.5) * pitch_m
            d_min = float(np.min(np.hypot(wx - ax, wy - ay)))
            encloses_anchor = bool(
                float(np.min(wx)) <= ax <= float(np.max(wx))
                and float(np.min(wy)) <= ay <= float(np.max(wy))
                and d_min <= 0.14
            )
            eff_d = min(d_min, 0.005) if encloses_anchor else d_min
            if eff_d < best_dist:
                best_dist = eff_d
                best_k = k
        if best_k < 0:
            return None
        comp_mask = (lbl == best_k) & mask
        ixs, iys = np.where(comp_mask)
        return comp_mask, ixs, iys

    # Estimate finest ground-sample distance across views at the seed to choose grouping dilation
    min_gsd = min(
        [
            float(np.linalg.norm(np.asarray(v.camera_position_m) - np.asarray([sx, sy, sz]))) / max(1.0, v.intrinsics_tuple[0])
            for v in views
        ],
        default=pitch_m,
    )
    dilate_iters = max(1, min(3, int(np.ceil(0.65 * min_gsd / pitch_m))))

    zmax_for_entity = zmax
    comp_mask: np.ndarray | None = None
    ixs = np.zeros((0,), dtype=int)
    iys = np.zeros((0,), dtype=int)

    # Path 1: Per-camera entity pixel mask (strictest wall/background isolation; zero spillover!)
    if entity_mask_by_camera:
        zmax_ent, obs_ent = build_world_heightfield(
            views,
            bounds_xy_m=(x0, x1, y0, y1),
            z_min_m=support_plane_z_m - 0.02,
            z_max_m=z_cap,
            pitch_m=pitch_m,
            pixel_masks_by_camera=entity_mask_by_camera,
        )
        occ_ent = obs_ent & (zmax_ent > support_plane_z_m + 0.008)
        if int(np.sum(occ_ent)) >= 8:
            picked_m = _pick_component(occ_ent, group_dilate=dilate_iters, max_anchor_dist=max(0.08, eff_radius))
            if picked_m is None:
                # All masked cells belong to the entity even if seed is slightly offset from sparse depth
                ixs_m, iys_m = np.where(occ_ent)
                picked_m = (occ_ent, ixs_m, iys_m)
            comp_mask, ixs, iys = picked_m
            zmax_for_entity = np.where(comp_mask & obs_ent, zmax_ent, zmax)

    # Path 2: Pillar 1 oriented 3D bounding box constraint (with neighbor & vertical-wall exclusion)
    if comp_mask is None and obb_spec is not None and obb_z_min is not None and obb_z_max is not None:
        nx, ny = zmax.shape
        gx_1d = x0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch_m
        gy_1d = y0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch_m
        gx_grid, gy_grid = np.meshgrid(gx_1d, gy_1d, indexing="ij")

        core_obb_mask = _obb_xy_mask_on_grid(obb_spec, gx_grid, gy_grid, margin_xy_m=0.004)
        padded_obb_mask = _obb_xy_mask_on_grid(obb_spec, gx_grid, gy_grid, margin_xy_m=float(obb_margin_xy_m))

        excluded_bg = np.zeros((nx, ny), dtype=bool)
        for ex_raw in exclude_obbs:
            ex_spec = _normalize_obb_spec(ex_raw)
            if ex_spec is None:
                continue
            ex_xy = _obb_xy_mask_on_grid(ex_spec, gx_grid, gy_grid, margin_xy_m=-0.002)
            excluded_bg |= ex_xy & (~core_obb_mask)

        # Exclude adjacent vertical wall / divider columns rising continuously above the entity's OBB top
        # outside the core OBB (while ignoring overhead ceilings > 14 cm above the entity).
        wall_z_lo = obb_z_max + float(obb_margin_z_m)
        wall_z_hi = obb_z_max + 0.14
        _, tall_wall_obs = build_world_heightfield(
            views,
            bounds_xy_m=(x0, x1, y0, y1),
            z_min_m=wall_z_lo,
            z_max_m=wall_z_hi,
            pitch_m=pitch_m,
        )
        excluded_bg |= tall_wall_obs & (~core_obb_mask)

        zmax_obb, obs_obb = build_world_heightfield(
            views,
            bounds_xy_m=(x0, x1, y0, y1),
            z_min_m=max(support_plane_z_m - 0.02, obb_z_min - 0.02),
            z_max_m=obb_z_max + float(obb_margin_z_m),
            pitch_m=pitch_m,
        )
        occ_core = obs_obb & (zmax_obb > support_plane_z_m + 0.008) & core_obb_mask & (~excluded_bg)
        occ_padded = obs_obb & (zmax_obb > support_plane_z_m + 0.008) & padded_obb_mask & (~excluded_bg)

        if int(np.sum(occ_core)) >= 8:
            # Allow sparse-GSD bridging strictly inside the core OBB, then absorb ONLY directly
            # 8-connected (undilated) rim continuation cells in the outer margin ring so a 1-2 cm
            # air gap to an adjacent wall/divider is NEVER bridged!
            anchor_xy = (float(obb_spec[0][0]), float(obb_spec[0][1]))
            picked_core = _pick_component(
                occ_core,
                group_dilate=dilate_iters,
                anchor_xy=anchor_xy,
                max_anchor_dist=max(0.06, 0.5 * float(np.hypot(obb_spec[1][0], obb_spec[1][1]))),
            )
            if picked_core is not None:
                core_comp = picked_core[0]
                lbl_pad, _ = ndimage.label(occ_padded, structure=np.ones((3, 3), dtype=int))
                touching_labels = set(np.unique(lbl_pad[core_comp]).tolist()) - {0}
                if touching_labels:
                    grown = core_comp | np.isin(lbl_pad, list(touching_labels))
                else:
                    grown = core_comp
                ixs, iys = np.where(grown)
                comp_mask = grown
                zmax_for_entity = np.where(comp_mask & obs_obb, zmax_obb, zmax)

    # Path 3: Unmasked fallback (exact legacy clustering & strict conflict gating when no mask/OBB)
    if comp_mask is None:
        if not occ.any():
            return None, empty_aux
        picked = _pick_component(occ, group_dilate=dilate_iters)
        if picked is None:
            return None, empty_aux
        comp_mask, ixs, iys = picked
        wx = x0 + (ixs + 0.5) * pitch_m
        wy = y0 + (iys + 0.5) * pitch_m
        # If touching neighbors merged into an oversized component (> 18cm span), split!
        if (float(wx.max() - wx.min()) > 0.18 or float(wy.max() - wy.min()) > 0.18):
            # 1. Try 3D height-continuity split first (preserves coarse-depth Moiré bridging while
            # cleanly shearing off taller adjacent fixtures/walls > 1.5cm above the seed object),
            # EXCEPT when taller points form an enclosing hollow rim (>= 5/8 angular octants around
            # the seed, e.g. a wide 25 cm hollow bowl whose center sits over the lower cavity floor!).
            zs_all = zmax[ixs, iys]
            d_seed = np.hypot(wx - sx, wy - sy)
            local_sel = d_seed <= 0.065
            height_split_done = False
            global_top_z = float(np.percentile(zs_all, 95))
            high_ring = zs_all >= (global_top_z - 0.025)
            is_enclosing_hollow_rim = False
            if int(np.sum(high_ring)) >= 12:
                h_ang = np.arctan2(wy[high_ring] - sy, wx[high_ring] - sx)
                octs = np.floor(((h_ang + math.pi) / (2.0 * math.pi)) * 8.0).astype(np.int32) % 8
                is_enclosing_hollow_rim = len(set(octs.tolist())) >= 5
            if not is_enclosing_hollow_rim and int(local_sel.sum()) >= 8:
                local_top_z = float(np.percentile(zs_all[local_sel], 92))
                if (local_top_z - support_plane_z_m) < 0.025:
                    wider = d_seed <= 0.085
                    if int(wider.sum()) >= 12:
                        local_top_z = float(np.percentile(zs_all[wider], 85))
                if (global_top_z - local_top_z) >= 0.015:
                    occ_h = comp_mask & (zmax <= local_top_z + 0.012)
                    alt_h = _pick_component(occ_h, group_dilate=dilate_iters)
                    if alt_h is not None and len(alt_h[1]) >= 25:
                        comp_mask, ixs, iys = alt_h
                        wx = x0 + (ixs + 0.5) * pitch_m
                        wy = y0 + (iys + 0.5) * pitch_m
                        height_split_done = True
            # 2. If still oversized (e.g. same-height touching neighbors), fall back to undilated split
            # provided it does not shatter a sparse-GSD surface or an enclosing hollow vessel.
            if not is_enclosing_hollow_rim and (float(wx.max() - wx.min()) > 0.18 or float(wy.max() - wy.min()) > 0.18):
                alt = _pick_component(occ if not height_split_done else comp_mask, group_dilate=0)
                if alt is not None and len(alt[1]) >= max(25, int(0.15 * len(ixs))):
                    comp_mask, ixs, iys = alt
                    wx = x0 + (ixs + 0.5) * pitch_m
                    wy = y0 + (iys + 0.5) * pitch_m
    else:
        wx = x0 + (ixs + 0.5) * pitch_m
        wy = y0 + (iys + 0.5) * pitch_m

    zs = zmax_for_entity[ixs, iys]
    top_z = float(np.percentile(zs, 92))
    base_z = float(min(support_plane_z_m, float(np.percentile(zs, 5))))
    height_m = max(0.005, top_z - support_plane_z_m)

    # Isolate the upper surface band to throw away oblique front-wall bias!
    band_depth = min(0.018, max(0.008, 0.35 * height_m))
    top_sel = zs >= (top_z - band_depth)
    if int(top_sel.sum()) < 8:
        top_sel = zs >= float(np.percentile(zs, 65))
    twx = wx[top_sel]
    twy = wy[top_sel]
    top_cx = 0.5 * (float(twx.min()) + float(twx.max()))
    top_cy = 0.5 * (float(twy.min()) + float(twy.max()))

    # 2D PCA on upper-surface points for minor_width_m, major_length_m, and principal axis yaw
    pts_2d = np.column_stack([twx - top_cx, twy - top_cy])
    if len(pts_2d) >= 4:
        cov = np.cov(pts_2d.T)
        evals, evecs = np.linalg.eigh(cov)
        major_vec = evecs[:, 1]
        minor_vec = evecs[:, 0]
        yaw = float(np.arctan2(major_vec[1], major_vec[0]))
        proj_maj = pts_2d @ major_vec
        proj_min = pts_2d @ minor_vec
        major_len = float(np.percentile(proj_maj, 96) - np.percentile(proj_maj, 4)) + pitch_m
        minor_wid = float(np.percentile(proj_min, 96) - np.percentile(proj_min, 4)) + pitch_m
    else:
        yaw = 0.0
        major_len = float(twx.max() - twx.min()) + pitch_m
        minor_wid = float(twy.max() - twy.min()) + pitch_m
    if minor_wid > major_len:
        minor_wid, major_len = major_len, minor_wid

    # Estimate support-plane base contact and 3D standing shaft axis (parallax compensation for tall standing objects).
    # For tall objects (>= 6.5 cm), gather full 3D surface points inside `comp_mask` from observing views so
    # vertical front-wall points are not collapsed by the 2.5D max-Z heightfield.
    from evidencescene.volumetric.entity_graph import estimate_standing_shaft_3d

    shaft_pts: np.ndarray
    obs_cam_positions: list[Any] = []
    if height_m >= 0.065 and comp_mask is not None:
        nx_g, ny_g = comp_mask.shape
        ent_box_3d = (
            float(wx.min() - pitch_m),
            float(wx.max() + pitch_m),
            float(wy.min() - pitch_m),
            float(wy.max() + pitch_m),
            float(support_plane_z_m + 0.008),
            float(top_z + 0.015),
        )
        shaft_chunks: list[np.ndarray] = []
        for view in views:
            m_full = None
            if entity_mask_by_camera is not None:
                cm = entity_mask_by_camera.get(view.camera_id)
                if cm is None:
                    continue
                m_full = np.asarray(cm, dtype=bool)
            roi = view.project_aabb_to_pixel_roi(ent_box_3d, pad_px=2)
            if roi is None:
                continue
            v0, v1, u0, u1 = roi
            m_roi = m_full[v0:v1, u0:u1] if m_full is not None else None
            pts_v, _, _ = view.backproject_roi(v0, v1, u0, u1, mask_roi=m_roi, stride=1)
            if len(pts_v) == 0:
                continue
            in_z = (pts_v[:, 2] >= ent_box_3d[4]) & (pts_v[:, 2] <= ent_box_3d[5])
            if not in_z.any():
                continue
            pv = pts_v[in_z]
            ix_v = np.floor((pv[:, 0] - x0) / pitch_m).astype(int)
            iy_v = np.floor((pv[:, 1] - y0) / pitch_m).astype(int)
            in_g = (ix_v >= 0) & (ix_v < nx_g) & (iy_v >= 0) & (iy_v < ny_g)
            if not in_g.any():
                continue
            pv = pv[in_g]
            ix_v = ix_v[in_g]
            iy_v = iy_v[in_g]
            on_ent = comp_mask[ix_v, iy_v]
            if int(on_ent.sum()) >= 8:
                shaft_chunks.append(pv[on_ent])
                obs_cam_positions.append(view.camera_position_m)
        if shaft_chunks:
            shaft_pts = np.vstack(shaft_chunks)
        else:
            shaft_pts = np.column_stack([wx, wy, zs])
            obs_cam_positions = [v.camera_position_m for v in views]
    else:
        shaft_pts = np.column_stack([wx, wy, zs])
    shaft_info = estimate_standing_shaft_3d(
        shaft_pts,
        support_plane_z_m=float(support_plane_z_m),
        camera_positions_w=obs_cam_positions,
        is_concave_container=False,
    )

    cell_cm2 = (pitch_m * 100.0) ** 2
    geom = EntityGeometry3D(
        entity_id=entity_id,
        support_plane_z_m=float(support_plane_z_m),
        base_z_m=float(base_z),
        top_z_m=float(top_z),
        height_m=float(height_m),
        bounds_xyz_m=(
            float(wx.min()),
            float(wx.max()),
            float(wy.min()),
            float(wy.max()),
            float(zs.min()),
            float(top_z),
        ),
        extents_xyz_m=(
            float(wx.max() - wx.min() + pitch_m),
            float(wy.max() - wy.min() + pitch_m),
            float(height_m),
        ),
        centroid_xyz_m=(float(wx.mean()), float(wy.mean()), float(zs.mean())),
        top_centroid_xyz_m=(float(top_cx), float(top_cy), float(top_z)),
        minor_width_m=float(minor_wid),
        major_length_m=float(major_len),
        principal_axis_yaw_rad=float(yaw),
        area_cm2=float(len(ixs) * cell_cm2),
        point_count=int(len(ixs)),
        raw_seed_xyz_m=(sx, sy, sz),
        base_contact_xy_m=shaft_info["base_contact_xy_m"],
        standing_axis_xyz=shaft_info["standing_axis_xyz"],
        parallax_corrected=bool(shaft_info["parallax_corrected"]),
    )
    return geom, (zmax_for_entity, obs, comp_mask, x0, y0)


def _normalize_station_xyyaw(
    station_xyyaw: Sequence[float] | None,
) -> tuple[float, float, float] | None:
    if station_xyyaw is None:
        return None
    arr = np.asarray(station_xyyaw, dtype=np.float64).reshape(3)
    if not np.isfinite(arr).all():
        raise ValueError("station_xyyaw must contain finite (x, y, yaw) values")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _stations_close(
    a: tuple[float, float, float] | None,
    b: tuple[float, float, float] | None,
    *,
    pos_tol_m: float = 0.025,
    yaw_tol_rad: float = 0.05,
) -> bool:
    if a is None or b is None:
        return a is b
    if float(np.hypot(a[0] - b[0], a[1] - b[1])) > pos_tol_m:
        return False
    dyaw = float(np.arctan2(np.sin(a[2] - b[2]), np.cos(a[2] - b[2])))
    return abs(dyaw) <= yaw_tol_rad


@dataclass(frozen=True)
class _PublishedRevisionRecord:
    cursor: SceneCursor
    snapshot: SpatialSnapshot
    views: dict[str, CalibratedCameraObservation]
    depth_mm: dict[str, np.ndarray]
    publication_ns: dict[str, int]
    supporting: dict[str, SupportingObservation]
    reference_poses_xyz_m: dict[str, tuple[float, float, float]]
    station_xyyaw: tuple[float, float, float] | None = None
    updated_cameras: tuple[str, ...] = ()
    camera_stations: dict[str, tuple[float, float, float] | None] = field(default_factory=dict)
    verified_depth: dict[str, VerifiedDepthBuffer] = field(default_factory=dict)

    def depth_for_query(self, cam_id: str) -> VerifiedDepthBuffer | np.ndarray:
        vbuf = self.verified_depth.get(cam_id)
        raw = self.depth_mm[cam_id]
        if vbuf is not None and raw is vbuf.pixels:
            return vbuf
        return raw


class SpatialRelationEvaluator:
    """Task-agnostic, SceneStore-backed 3D spatial-relation & clearance evaluator.

    In EvidenceScene v4.0.0a1 (Pillar 5), ``SceneStore`` is the single authoritative
    source of truth for entity lifecycles, affordance anchors, station poses, and
    revision snapshots; this class retains zero shadow copies of committed scene state.
    """

    def __init__(
        self,
        scene_id: str | None = None,
        *,
        store: SceneStore | None = None,
        runtime: Any | None = None,
        workspace_bounds_xy_m: tuple[float, float, float, float] | None = None,
        patch_radius: int = 4,
        color_tolerance: float = 4.0,
        depth_tolerance_m: float = 0.005,
        max_retained_revisions: int = 64,
    ) -> None:
        if store is not None:
            self.store = store
        elif runtime is not None and hasattr(runtime, "store"):
            self.store = runtime.store
        else:
            self.store = SceneStore(str(scene_id) if scene_id is not None else "world")
        self.scene_id = str(scene_id) if scene_id is not None else self.store.scene_id
        self._runtime = runtime
        self._explicit_workspace_bounds = workspace_bounds_xy_m
        self.patch_radius = int(patch_radius)
        self.color_tolerance = float(color_tolerance)
        self.depth_tolerance_m = float(depth_tolerance_m)
        self.freshness_audit = FreshnessAudit()
        self._max_retained_revisions = max(1, int(max_retained_revisions))
        self._history_verdicts: list[SpatialRelationVerdict] = []

    @staticmethod
    def _coerce_cursor(cursor: SceneCursor | Mapping[str, Any]) -> SceneCursor:
        if isinstance(cursor, SceneCursor):
            return cursor
        return SceneCursor(str(cursor["scene_id"]), int(cursor["epoch"]), int(cursor["revision"]))

    @property
    def _regions(self) -> dict[str, WorkspaceRegion3D]:
        return self.store._aux_regions

    @property
    def _receptacles(self) -> dict[str, ReceptacleModel3D]:
        return self.store._aux_receptacles

    @property
    def _region_baseline_heightfields(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return self.store._aux_region_baseline_heightfields

    @property
    def _region_interiors(self) -> dict[str, list[RegionInteriorMemory3D]]:
        return self.store._aux_region_interiors

    def get_region_interior_memory(
        self,
        region_id: str,
        target_cursor: SceneCursor | None = None,
    ) -> RegionInteriorMemory3D | None:
        """Resolve the latest valid ``RegionInteriorMemory3D`` for ``region_id`` at ``target_cursor``."""
        rid = str(region_id)
        hist = self._region_interiors.get(rid)
        if not hist:
            return None
        cur = target_cursor if target_cursor is not None else self.store.snapshot().cursor
        best: RegionInteriorMemory3D | None = None
        for mem in hist:
            if mem.observation_cursor.epoch != cur.epoch:
                continue
            if mem.observation_cursor.revision > cur.revision:
                continue
            if best is None or mem.observation_cursor.revision >= best.observation_cursor.revision:
                best = mem
        if best is None:
            return None
        if best.max_age_revisions is not None:
            age = int(cur.revision) - int(best.observation_cursor.revision)
            if age > int(best.max_age_revisions):
                return None
        return best

    def clear_region_interior_memory(self, region_id: str) -> bool:
        """Clear persisted interior memory for ``region_id``. Returns True if any entry existed."""
        return self._region_interiors.pop(str(region_id), None) is not None

    def record_region_interior_memory(
        self,
        region_id: str,
        receptacle: ReceptacleModel3D,
        views_by_cam: Mapping[str, CalibratedCameraObservation],
        *,
        cursor: SceneCursor,
        observation_ns: int | None = None,
        replace: bool = False,
        max_age_revisions: int | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        interior_entity_ids: Sequence[str] = (),
        merged_voxel_count: int = 0,
    ) -> tuple[RegionInteriorMemory3D, float, int, int]:
        """Fuse close-up calibrated views into ``RegionInteriorMemory3D`` for ``region_id``.

        Cells unobstructed in the incoming views overwrite/carve previous memory (occlusion-honest);
        cells occluded in the incoming views retain prior memory unless ``replace=True``.
        """
        rid = str(region_id)
        in_x0, in_x1, in_y0, in_y1 = receptacle.interior_bounds_xy_m
        floor_z = float(receptacle.floor_z_m)
        rim_z = float(receptacle.rim_z_m)
        pitch = 0.005
        z_lo = floor_z - 0.025
        z_hi = max(rim_z + 0.14, floor_z + 0.22)

        new_z, new_obs = build_world_heightfield(
            list(views_by_cam.values()),
            bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
            z_min_m=z_lo,
            z_max_m=z_hi,
            pitch_m=pitch,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        nx, ny = new_z.shape
        gx_coords = in_x0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch
        gy_coords = in_y0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch
        gx, gy = np.meshgrid(gx_coords, gy_coords, indexing="ij")
        grid_xy = np.column_stack([gx.ravel(), gy.ravel()])
        new_vis_flat, _ = self._compute_cavity_visibility(
            views_by_cam,
            grid_xy,
            new_obs.ravel(),
            floor_z_m=floor_z,
        )
        new_vis = new_vis_flat.reshape(nx, ny)

        prev_mem = None if replace else self.get_region_interior_memory(rid, target_cursor=cursor)
        if prev_mem is not None and prev_mem.zmax_grid.shape == (nx, ny):
            # Live unobstructed incoming cells overwrite/carve; occluded cells preserve prior interior!
            merged_z = np.where(new_vis, new_z, prev_mem.zmax_grid)
            merged_obs = np.where(new_vis, new_obs, prev_mem.obs_mask)
            merged_views = {**prev_mem.views, **dict(views_by_cam)}
        else:
            merged_z = new_z.copy()
            merged_obs = new_obs.copy()
            merged_views = dict(views_by_cam)

        mem = RegionInteriorMemory3D(
            region_id=rid,
            interior_bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
            floor_z_m=floor_z,
            rim_z_m=rim_z,
            pitch_m=pitch,
            zmax_grid=merged_z,
            obs_mask=merged_obs,
            views=merged_views,
            observation_cursor=cursor,
            observation_ns=observation_ns,
            max_age_revisions=int(max_age_revisions) if max_age_revisions is not None else None,
            interior_entity_ids=tuple(str(e) for e in interior_entity_ids),
            merged_voxel_count=int(merged_voxel_count),
        )
        hist = self._region_interiors.setdefault(rid, [])
        if replace:
            hist.clear()
        hist.append(mem)
        if len(hist) > 8:
            del hist[:-8]

        total_cells = int(nx * ny)
        obs_cells = int(np.sum(merged_obs | new_vis))
        vis_frac = float(obs_cells) / float(max(1, total_cells))
        return mem, vis_frac, obs_cells, total_cells

    def _merge_cavity_heightfield_with_memory(
        self,
        region_id: str,
        target_cursor: SceneCursor,
        grid_xy: np.ndarray,
        live_z: np.ndarray,
        live_obs: np.ndarray,
        live_vis_flat: np.ndarray,
        live_cert: list[str | None],
        *,
        use_merged_region_memory: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str | None], RegionInteriorMemory3D | None]:
        """Occlusion-honest merge of live cavity heightfield with persistent ``RegionInteriorMemory3D``.

        Unobstructed live cells always take precedence (carving away removed objects when newly visible);
        only rim-occluded/unobserved live cells pull persisted interior memory.
        """
        if not use_merged_region_memory:
            return live_z, live_obs, live_vis_flat, live_cert, None
        mem = self.get_region_interior_memory(region_id, target_cursor=target_cursor)
        if mem is None or mem.obs_mask.size == 0:
            return live_z, live_obs, live_vis_flat, live_cert, None

        nx, ny = live_z.shape
        out_z = live_z.copy()
        out_obs = live_obs.copy()
        out_vis = live_vis_flat.copy()
        out_cert = list(live_cert)

        mx0, _, my0, _ = mem.interior_bounds_xy_m
        mp = float(mem.pitch_m)
        mnx, mny = mem.zmax_grid.shape
        occluded_idx = np.flatnonzero(~out_vis)
        if len(occluded_idx) == 0:
            return out_z, out_obs, out_vis, out_cert, mem

        pts_occ = grid_xy[occluded_idx]
        mi = np.floor((pts_occ[:, 0] - mx0) / mp).astype(int)
        mj = np.floor((pts_occ[:, 1] - my0) / mp).astype(int)
        in_m = (mi >= 0) & (mi < mnx) & (mj >= 0) & (mj < mny)
        if not np.any(in_m):
            return out_z, out_obs, out_vis, out_cert, mem

        sel_occ = occluded_idx[in_m]
        mi_s = mi[in_m]
        mj_s = mj[in_m]
        m_has = mem.obs_mask[mi_s, mj_s]
        if not np.any(m_has):
            return out_z, out_obs, out_vis, out_cert, mem

        fill_flat = sel_occ[m_has]
        fill_z = mem.zmax_grid[mi_s[m_has], mj_s[m_has]]
        out_z_flat = out_z.ravel()
        out_obs_flat = out_obs.ravel()
        out_z_flat[fill_flat] = fill_z
        out_obs_flat[fill_flat] = True
        out_vis[fill_flat] = True
        cert_tag = f"merged_region:{mem.region_id}"
        for fk in fill_flat.tolist():
            if out_cert[fk] is None:
                out_cert[fk] = cert_tag
        return out_z_flat.reshape(nx, ny), out_obs_flat.reshape(nx, ny), out_vis, out_cert, mem

    def find_merged_region_memory_for_point(
        self,
        point_xyz_m: Sequence[float],
        target_cursor: SceneCursor | None = None,
        *,
        live_views: Mapping[str, CalibratedCameraObservation] | None = None,
    ) -> RegionInteriorMemory3D | None:
        """Return valid ``RegionInteriorMemory3D`` enclosing ``point_xyz_m`` unless live rays observe it empty."""
        pt = np.asarray(point_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(pt).all():
            return None
        px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
        cur = target_cursor if target_cursor is not None else self.store.snapshot().cursor
        for rid in list(self._region_interiors.keys()):
            mem = self.get_region_interior_memory(rid, target_cursor=cur)
            if mem is None or not mem.views:
                continue
            in_x0, in_x1, in_y0, in_y1 = mem.interior_bounds_xy_m
            pad = 0.015
            if not (
                (in_x0 - pad) <= px <= (in_x1 + pad)
                and (in_y0 - pad) <= py <= (in_y1 + pad)
                and (mem.floor_z_m - 0.02) <= pz <= (mem.rim_z_m + 0.14)
            ):
                continue
            # Epistemic honesty guard: if a live view directly observes empty air strictly behind `pt`,
            # do NOT revive stale merged interior memory!
            if live_views:
                probe = pt.reshape(1, 3)
                carved_empty = False
                for view in live_views.values():
                    opt = view.world_to_optical(probe)
                    zp = float(opt[0, 2])
                    if not (view.min_depth_m < zp < view.max_depth_m):
                        continue
                    fx, fy, cx, cy = view.intrinsics_tuple
                    u = int(round(float(opt[0, 0]) * fx / zp + cx))
                    v = int(round(float(opt[0, 1]) * fy / zp + cy))
                    h_img, w_img = view.depth_m.shape
                    if not (0 <= u < w_img and 0 <= v < h_img):
                        continue
                    z_m = float(view.depth_m[v, u])
                    if not (np.isfinite(z_m) and view.min_depth_m <= z_m <= view.max_depth_m):
                        continue
                    if view.valid_mask is not None and not bool(view.valid_mask[v, u]):
                        continue
                    if view.exclude_mask is not None and bool(view.exclude_mask[v, u]):
                        continue
                    if z_m > zp + 0.025:
                        carved_empty = True
                        break
                if carved_empty:
                    continue
            return mem
        return None

    def augment_views_with_region_memory(
        self,
        views_list: list[CalibratedCameraObservation],
        seed_xyz_m: Sequence[float] | None,
        target_cursor: SceneCursor | None = None,
        *,
        live_views: Mapping[str, CalibratedCameraObservation] | None = None,
        use_merged_region_memory: bool = True,
    ) -> tuple[list[CalibratedCameraObservation], str | None]:
        """Append persisted close-up region views when ``seed_xyz_m`` sits inside a merged receptacle."""
        if not use_merged_region_memory or seed_xyz_m is None:
            return views_list, None
        mem = self.find_merged_region_memory_for_point(
            seed_xyz_m,
            target_cursor=target_cursor,
            live_views=live_views,
        )
        if mem is None or not mem.views:
            return views_list, None
        out = list(views_list)
        out.extend(mem.views.values())
        return out, mem.region_id

    @property
    def _bound_entities(self) -> dict[str, BoundEntitySurface]:
        return self.store._aux_bound_entities

    @property
    def _baseline_clusters(self) -> list[SurfaceCluster3D]:
        return self.store._aux_baseline_clusters

    @_baseline_clusters.setter
    def _baseline_clusters(self, value: Sequence[SurfaceCluster3D]) -> None:
        self.store._aux_baseline_clusters[:] = list(value)

    @property
    def _workspace_bounds_xy_m(self) -> tuple[float, float, float, float] | None:
        if self._explicit_workspace_bounds is not None:
            return self._explicit_workspace_bounds
        bounds = self.store._aux_workspace_bounds_xy_m
        if bounds is not None:
            return bounds
        rec = self._resolve_record(None)
        if rec is not None and rec.views:
            inferred = infer_workspace_bounds_xy(rec.views)
            self.store._aux_workspace_bounds_xy_m = inferred
            return inferred
        return None

    @_workspace_bounds_xy_m.setter
    def _workspace_bounds_xy_m(self, value: tuple[float, float, float, float] | None) -> None:
        self.store._aux_workspace_bounds_xy_m = value

    @property
    def _latest_record(self) -> _PublishedRevisionRecord | None:
        return self._resolve_record(None)

    @property
    def _baseline_record(self) -> _PublishedRevisionRecord | None:
        base_cur = self.store.baseline_cursor()
        if base_cur is None:
            return None
        return self._resolve_record(base_cur)

    def _publish_retained_views(
        self,
        snap: SpatialSnapshot,
        prep: Mapping[str, Any],
        *,
        is_baseline: bool = False,
    ) -> None:
        """Retain calibrated views & VerifiedDepthBuffers in the single authoritative pool (zero private shadow copy)."""
        views: dict[str, CalibratedCameraObservation] = prep["views"]
        obs_ns_vals = [int(v.observation_ns) for v in views.values() if v.observation_ns is not None]
        max_obs_ns = max(obs_ns_vals) if obs_ns_vals else None
        if self._runtime is not None and hasattr(self._runtime, "register_external_rgbd_views"):
            self._runtime.register_external_rgbd_views(
                snap.cursor,
                views,
                verified_depth=prep["verified_depth"],
                publication_ns=prep["publication_ns"],
                supporting=prep["supporting"],
                reference_poses_xyz_m=prep["reference_poses_xyz_m"],
                updated_cameras=prep["updated_cameras"],
                camera_stations=prep["camera_stations"],
                observation_ns=max_obs_ns,
            )
            if is_baseline or self.store.baseline_cursor() is None:
                self.store.set_baseline_cursor(snap.cursor)
        else:
            self.store.store_view_record(
                snap.cursor,
                {
                    "views": dict(views),
                    "depth_mm": dict(prep["depth_mm"]),
                    "verified_depth": dict(prep["verified_depth"]),
                    "publication_ns": dict(prep["publication_ns"]),
                    "supporting": dict(prep["supporting"]),
                    "reference_poses_xyz_m": dict(prep["reference_poses_xyz_m"]),
                    "updated_cameras": tuple(prep["updated_cameras"]),
                    "camera_stations": dict(prep["camera_stations"]),
                },
                max_retained=self._max_retained_revisions,
                is_baseline=is_baseline,
            )

    @property
    def regions(self) -> dict[str, WorkspaceRegion3D]:
        return dict(self._regions)

    def region(self, region_id: str) -> WorkspaceRegion3D | None:
        return self._regions.get(region_id)

    @property
    def bound_entities(self) -> dict[str, BoundEntitySurface]:
        return dict(self._bound_entities)

    @property
    def entity_lifecycles(self) -> dict[str, EntityLifecycleRecord]:
        return self.list_entity_lifecycles()

    @property
    def affordance_anchors(self) -> dict[str, MeasuredAffordanceAnchor]:
        return dict(self.store.snapshot().affordance_anchors)

    @property
    def station_xyyaw(self) -> tuple[float, float, float] | None:
        return self.store.snapshot().station_xyyaw

    @property
    def baseline_clusters(self) -> tuple[SurfaceCluster3D, ...]:
        return tuple(self._baseline_clusters)

    @property
    def verdict_history(self) -> tuple[SpatialRelationVerdict, ...]:
        return tuple(self._history_verdicts)

    def _prepare_bundle(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        reference_poses_xyz_m: Mapping[str, tuple[float, float, float]] | None = None,
        publication_ns_override: int | None = None,
        preserve_other_cameras: bool = True,
        station_xyyaw: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        if not views:
            raise ValueError("At least one CalibratedCameraObservation is required")
        head = self.store.snapshot()
        next_cursor = SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)
        norm_station = _normalize_station_xyyaw(station_xyyaw)
        depth_mm_map: dict[str, np.ndarray] = {}
        verified_depth_map: dict[str, VerifiedDepthBuffer] = {}
        pub_ns_map: dict[str, int] = {}
        supp_map: dict[str, SupportingObservation] = {}
        stored_views: dict[str, CalibratedCameraObservation] = {}
        stored_refs: dict[str, tuple[float, float, float]] = {}
        cam_stations: dict[str, tuple[float, float, float] | None] = {}
        effective_station = norm_station
        latest_rec = self._resolve_record(None) if preserve_other_cameras else None
        if preserve_other_cameras and latest_rec is not None and latest_rec.cursor.epoch == head.cursor.epoch:
            stored_views.update(latest_rec.views)
            depth_mm_map.update(latest_rec.depth_mm)
            verified_depth_map.update(latest_rec.verified_depth)
            pub_ns_map.update(latest_rec.publication_ns)
            supp_map.update(latest_rec.supporting)
            stored_refs.update(latest_rec.reference_poses_xyz_m)
            cam_stations.update(latest_rec.camera_stations)
            if effective_station is None:
                effective_station = head.station_xyyaw if head.station_xyyaw is not None else latest_rec.station_xyyaw

        if reference_poses_xyz_m:
            for ref_id, xyz in reference_poses_xyz_m.items():
                arr = np.asarray(xyz, dtype=np.float64).reshape(3)
                if not np.isfinite(arr).all():
                    raise ValueError(f"Invalid 3D reference pose for {ref_id!r}")
                stored_refs[str(ref_id)] = (float(arr[0]), float(arr[1]), float(arr[2]))

        sem_obs_list: list[SemanticObservation] = []
        updated_cam_ids: list[str] = []
        for cam_id, view in views.items():
            if cam_id != view.camera_id:
                raise ValueError(f"Camera key {cam_id!r} mismatches view.camera_id {view.camera_id!r}")
            sem_obs, vbuf = view.to_semantic_observation_verified()
            sem_obs_list.append(sem_obs)
            pub_ns = int(publication_ns_override) if publication_ns_override is not None else monotonic_ns()
            stored_views[cam_id] = view
            depth_mm_map[cam_id] = vbuf.pixels
            verified_depth_map[cam_id] = vbuf
            pub_ns_map[cam_id] = pub_ns
            cam_stations[cam_id] = effective_station
            updated_cam_ids.append(str(cam_id))
            supp_map[cam_id] = SupportingObservation(
                camera_id=cam_id,
                observation_id=view.observation_id,
                sensor_clock_id=view.sensor_clock_id,
                observation_ns=view.observation_ns,
                publication_ns=pub_ns,
                revision=next_cursor.revision,
                epoch=next_cursor.epoch,
            )

        return {
            "head": head,
            "next_cursor": next_cursor,
            "sem_obs_list": sem_obs_list,
            "views": stored_views,
            "depth_mm": depth_mm_map,
            "verified_depth": verified_depth_map,
            "publication_ns": pub_ns_map,
            "supporting": supp_map,
            "reference_poses_xyz_m": stored_refs,
            "station_xyyaw": effective_station,
            "updated_cameras": tuple(updated_cam_ids),
            "camera_stations": cam_stations,
        }

    def _build_bound_entity_from_views(
        self,
        entity_id: str,
        camera_id: str,
        pixel_uv: tuple[int, int],
        views: Mapping[str, CalibratedCameraObservation],
        supporting: Mapping[str, SupportingObservation],
    ) -> BoundEntitySurface | None:
        if camera_id not in views:
            return None
        view = views[camera_id]
        u, v = int(pixel_uv[0]), int(pixel_uv[1])
        h, w = view.depth_m.shape
        r = self.patch_radius
        if not (r <= u < w - r and r <= v < h - r):
            return None
        patch_d = view.depth_m[v - r : v + r + 1, u - r : u + r + 1]
        valid_p = view.effective_valid_mask()[v - r : v + r + 1, u - r : u + r + 1]
        if not valid_p.all():
            return None
        pw = view.depth_to_world()
        xyz = tuple(float(c) for c in pw[v, u])
        patch_rgb = view.rgb[v - r : v + r + 1, u - r : u + r + 1].copy()
        z_center = float(patch_d[r, r])
        same_surf = np.abs(patch_d - z_center) <= 0.025
        fg_rgb = patch_rgb[same_surf] if int(np.sum(same_surf)) >= 3 else patch_rgb.reshape(-1, 3)
        mean_lab, lab_hist = compute_lab_signature(fg_rgb)
        matched_cluster = None
        best_d = 0.08
        for cl in self._baseline_clusters:
            d_xy = float(np.hypot(cl.world_centroid_m[0] - xyz[0], cl.world_centroid_m[1] - xyz[1]))
            if d_xy < best_d:
                best_d = d_xy
                matched_cluster = cl
        return BoundEntitySurface(
            entity_id=str(entity_id),
            camera_id=camera_id,
            calibration_id=view.calibration_id,
            pixel_uv=(u, v),
            world_xyz_m=xyz,
            patch_rgb=patch_rgb,
            patch_depth_m=patch_d.copy(),
            patch_radius=r,
            mean_lab=mean_lab,
            lab_hist=lab_hist,
            cluster=matched_cluster,
            source_observation=supporting[camera_id],
        )

    def register_baseline(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        regions: Mapping[str, Mapping[str, Any]] | None = None,
        entity_bindings: Mapping[str, tuple[str, tuple[int, int]]] | None = None,
        reference_poses_xyz_m: Mapping[str, tuple[float, float, float]] | None = None,
        publication_ns_override: int | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
    ) -> SceneCursor:
        """Atomically publish baseline observations, regions, and bound entities in one ``revision + 1``."""
        prep = self._prepare_bundle(
            views,
            reference_poses_xyz_m=reference_poses_xyz_m,
            publication_ns_override=publication_ns_override,
            preserve_other_cameras=False,
            station_xyyaw=station_xyyaw,
        )
        head: SpatialSnapshot = prep["head"]
        next_cur: SceneCursor = prep["next_cursor"]
        prep_views: dict[str, CalibratedCameraObservation] = prep["views"]
        prep_supp: dict[str, SupportingObservation] = prep["supporting"]
        eff_station = prep["station_xyyaw"]

        self._regions.clear()
        self._receptacles.clear()
        self._region_baseline_heightfields.clear()
        self._bound_entities.clear()

        if self._explicit_workspace_bounds is not None:
            self._workspace_bounds_xy_m = self._explicit_workspace_bounds
        else:
            self._workspace_bounds_xy_m = infer_workspace_bounds_xy(prep_views)

        preview_rec = _PublishedRevisionRecord(
            cursor=next_cur,
            snapshot=head,
            views=prep_views,
            depth_mm=prep["depth_mm"],
            publication_ns=prep["publication_ns"],
            supporting=prep_supp,
            reference_poses_xyz_m=prep["reference_poses_xyz_m"],
            station_xyyaw=eff_station,
            updated_cameras=prep["updated_cameras"],
            camera_stations=prep["camera_stations"],
            verified_depth=prep["verified_depth"],
        )
        primary_cam = self._select_primary_camera(preview_rec)
        if regions:
            for region_id, spec in regions.items():
                if "geometry" in spec and isinstance(spec["geometry"], WorkspaceRegion3D):
                    geom = spec["geometry"]
                else:
                    cam_id = spec.get("camera_id")
                    if cam_id is None or cam_id not in prep_views:
                        cam_id = primary_cam
                    geom = reconstruct_region_from_rgbd(
                        prep_views[cam_id],
                        prep_supp[cam_id],
                        region_id=str(region_id),
                        mode=str(spec.get("mode", "concave_container")),
                        seed_world_xyz=spec.get("seed_world_xyz"),
                        seed_pixel_uv=spec.get("seed_pixel_uv"),
                        workspace_bounds_xy_m=self._workspace_bounds_xy_m,
                        wall_inset_m=float(spec.get("wall_inset_m", 0.025)),
                    )
                if geom is not None:
                    self._regions[str(region_id)] = geom
                    self._receptacles[str(region_id)] = self._receptacle_from_workspace_region(
                        geom,
                        baseline_cursor=next_cur,
                    )
                    self._region_baseline_heightfields[str(region_id)] = build_world_heightfield(
                        list(prep_views.values()),
                        bounds_xy_m=geom.outer_bounds_xy_m,
                        z_min_m=geom.support_plane_z_m - 0.05,
                        z_max_m=geom.rim_z_m + 0.06,
                        pitch_m=0.005,
                    )

        first_region = next(iter(self._regions.values()), None)
        support_z = (
            first_region.support_plane_z_m
            if first_region is not None
            else estimate_support_plane_z(
                prep_views[primary_cam].depth_to_world()[prep_views[primary_cam].effective_valid_mask()],
                workspace_xy=self._workspace_bounds_xy_m,
            )
        )
        self._baseline_clusters = extract_surface_clusters(
            prep_views[primary_cam],
            support_plane_z_m=support_z,
            workspace_bounds_xy_m=self._workspace_bounds_xy_m,
            exclude_xy_bounds=first_region.outer_bounds_xy_m if first_region is not None else None,
        )

        init_lifecycles: dict[str, EntityLifecycleRecord] = {}
        if entity_bindings:
            for entity_id, (cam_id, pixel_uv) in entity_bindings.items():
                bound = self._build_bound_entity_from_views(entity_id, cam_id, pixel_uv, prep_views, prep_supp)
                if bound is None:
                    continue
                self._bound_entities[bound.entity_id] = bound
                init_lifecycles[bound.entity_id] = EntityLifecycleRecord(
                    entity_id=bound.entity_id,
                    state="in_fov_verified",
                    world_xyz_m=bound.world_xyz_m,
                    last_verified_cursor=next_cur,
                    last_station_xyyaw=eff_station,
                    age_revisions=0,
                    fov_status="in_fov",
                    observing_camera_id=cam_id,
                    reason="entity_bound_in_fov",
                    metrics={"pixel_uv": [bound.pixel_uv[0], bound.pixel_uv[1]], "displacement_m": 0.0},
                )

        # Single atomic SceneStore commit (`revision + 1`) for all cameras + lifecycles + station!
        snap = self.store.commit_bundle(
            head.cursor,
            semantic_views=prep["sem_obs_list"],
            entity_lifecycles=init_lifecycles,
            replace_entity_lifecycles=True,
            clear_affordance_anchors=True,
            station_xyyaw=eff_station,
            cause="observation",
        )
        self._publish_retained_views(snap, prep, is_baseline=True)
        return snap.cursor

    def _receptacle_from_workspace_region(
        self,
        region: WorkspaceRegion3D,
        *,
        mode_override: str | None = None,
        wall_peel_m: float | None = None,
        baseline_cursor: SceneCursor | None = None,
        source_entity_id: str | None = None,
        views: Sequence[CalibratedCameraObservation] = (),
    ) -> ReceptacleModel3D:
        rec_mode, _ = _normalize_receptacle_modes(mode_override if mode_override is not None else region.mode)
        ox0, ox1, oy0, oy1 = (float(v) for v in region.outer_bounds_xy_m)
        ix0, ix1, iy0, iy1 = (float(v) for v in region.interior_bounds_xy_m)
        dx = max(1e-3, ox1 - ox0)
        dy = max(1e-3, oy1 - oy0)
        floor_z = float(region.floor_z_m)
        rim_z = float(region.rim_z_m)
        sup_z = float(region.support_plane_z_m)
        peel = 0.0
        auto_peeled = False

        if rec_mode == "container":
            if wall_peel_m is not None:
                peel = float(np.clip(float(wall_peel_m), 0.0, 0.35 * min(dx, dy)))
                ix0, ix1 = ox0 + peel, ox1 - peel
                iy0, iy1 = oy0 + peel, oy1 - peel
            elif abs(ix0 - ox0) < 1e-4 and abs(ix1 - ox1) < 1e-4 and abs(iy0 - oy0) < 1e-4 and abs(iy1 - oy1) < 1e-4:
                # Auto-peel outer container walls from calibrated RGB-D heightfield when caller provided outer bounds only
                if views:
                    pitch = 0.005
                    zmax, obs = build_world_heightfield(
                        views,
                        bounds_xy_m=(ox0, ox1, oy0, oy1),
                        z_min_m=min(sup_z, floor_z) - 0.05,
                        z_max_m=max(rim_z, floor_z) + 0.16,
                        pitch_m=pitch,
                    )
                    if obs.any():
                        nx, ny = zmax.shape
                        cx0_i, cx1_i = max(1, nx // 4), max(2, (3 * nx) // 4)
                        cy0_i, cy1_i = max(1, ny // 4), max(2, (3 * ny) // 4)
                        core_obs = obs[cx0_i:cx1_i, cy0_i:cy1_i]
                        if core_obs.any():
                            floor_z = float(np.percentile(zmax[cx0_i:cx1_i, cy0_i:cy1_i][core_obs], 15))
                        perim_mask = obs.copy()
                        perim_mask[cx0_i:cx1_i, cy0_i:cy1_i] = False
                        if perim_mask.any():
                            rim_est = float(np.percentile(zmax[perim_mask], 90))
                            if rim_est > floor_z + 0.012:
                                rim_z = max(rim_z, rim_est)
                        wall_thr = floor_z + max(0.015, 0.35 * max(0.0, rim_z - floor_z))
                        wall_mask = obs & (zmax >= wall_thr)
                        insets: list[float] = []
                        max_peel = min(0.045, 0.24 * min(dx, dy))
                        max_cells = max(1, int(math.floor(max_peel / pitch)))
                        for side_slice in (
                            [wall_mask[k, :].mean() for k in range(min(max_cells, nx))],
                            [wall_mask[nx - 1 - k, :].mean() for k in range(min(max_cells, nx))],
                            [wall_mask[:, k].mean() for k in range(min(max_cells, ny))],
                            [wall_mask[:, ny - 1 - k].mean() for k in range(min(max_cells, ny))],
                        ):
                            w_cells = 0
                            for frac in side_slice:
                                if frac >= 0.30:
                                    w_cells += 1
                                else:
                                    break
                            if w_cells > 0:
                                insets.append(w_cells * pitch + 0.004)
                        peel = float(np.clip(np.median(insets) if insets else min(0.018, 0.14 * min(dx, dy)), 0.010, max_peel))
                        auto_peeled = True
                else:
                    peel = float(min(0.018, 0.14 * min(dx, dy)))
                ix0, ix1 = ox0 + peel, ox1 - peel
                iy0, iy1 = oy0 + peel, oy1 - peel
            else:
                peel = float(max(0.0, 0.25 * ((ix0 - ox0) + (ox1 - ix1) + (iy0 - oy0) + (oy1 - iy1))))
        else:
            if wall_peel_m is not None and float(wall_peel_m) > 0.0:
                peel = float(np.clip(float(wall_peel_m), 0.0, 0.30 * min(dx, dy)))
                ix0, ix1 = ox0 + peel, ox1 - peel
                iy0, iy1 = oy0 + peel, oy1 - peel

        if ix1 - ix0 < 0.012:
            mid_x = 0.5 * (ox0 + ox1)
            ix0, ix1 = mid_x - 0.006, mid_x + 0.006
        if iy1 - iy0 < 0.012:
            mid_y = 0.5 * (oy0 + oy1)
            iy0, iy1 = mid_y - 0.006, mid_y + 0.006

        cavity_h = max(0.0, rim_z - floor_z)
        return ReceptacleModel3D(
            receptacle_id=str(region.region_id),
            mode=rec_mode,
            outer_bounds_xy_m=(ox0, ox1, oy0, oy1),
            interior_bounds_xy_m=(float(ix0), float(ix1), float(iy0), float(iy1)),
            center_xy_m=(0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)),
            wall_thickness_m=round(float(peel), 5),
            floor_z_m=round(float(floor_z), 5),
            rim_z_m=round(float(rim_z), 5),
            support_plane_z_m=round(float(sup_z), 5),
            cavity_height_m=round(float(cavity_h), 5),
            open_top=True,
            baseline_cursor=baseline_cursor,
            source_entity_id=source_entity_id,
            metrics={"auto_peeled": auto_peeled},
        )

    def get_receptacle(self, receptacle_id: str) -> ReceptacleModel3D | None:
        """Return a registered ReceptacleModel3D, or lazily synthesize one from a registered WorkspaceRegion3D."""
        rid = str(receptacle_id)
        rec_model = self._receptacles.get(rid)
        if rec_model is not None:
            return rec_model
        reg = self._regions.get(rid)
        if reg is not None:
            rec_model = self._receptacle_from_workspace_region(reg, baseline_cursor=self.store.baseline_cursor())
            self._receptacles[rid] = rec_model
            return rec_model
        return None

    def register_region(
        self,
        region: WorkspaceRegion3D,
        *,
        mode: str | None = None,
        wall_peel_m: float | None = None,
        cursor: SceneCursor | None = None,
    ) -> ReceptacleModel3D:
        """Register or update an explicit 3D region, sync its first-class ReceptacleModel3D, and capture baseline heightfield."""
        rec = self._resolve_record(cursor)
        views_list = list(rec.views.values()) if rec is not None else []
        rec_mode, ws_mode = _normalize_receptacle_modes(mode if mode is not None else region.mode)
        receptacle = self._receptacle_from_workspace_region(
            region,
            mode_override=rec_mode,
            wall_peel_m=wall_peel_m,
            baseline_cursor=rec.cursor if rec is not None else self.store.snapshot().cursor,
            views=views_list,
        )
        synced_region = WorkspaceRegion3D(
            region_id=str(region.region_id),
            mode=ws_mode,
            support_plane_z_m=receptacle.support_plane_z_m,
            floor_z_m=receptacle.floor_z_m,
            rim_z_m=receptacle.rim_z_m,
            outer_bounds_xy_m=receptacle.outer_bounds_xy_m,
            interior_bounds_xy_m=receptacle.interior_bounds_xy_m,
            center_xy_m=receptacle.center_xy_m,
            source_observation=region.source_observation,
        )
        self._regions[synced_region.region_id] = synced_region
        self._receptacles[synced_region.region_id] = receptacle
        if rec is not None:
            self._region_baseline_heightfields[synced_region.region_id] = build_world_heightfield(
                views_list,
                bounds_xy_m=synced_region.outer_bounds_xy_m,
                z_min_m=synced_region.support_plane_z_m - 0.05,
                z_max_m=synced_region.rim_z_m + 0.06,
                pitch_m=0.005,
            )
        return receptacle

    def register_receptacle(
        self,
        receptacle_id: str,
        *,
        mode: str = "container",
        bounds_xy_m: Sequence[float] | None = None,
        center_world_xyz_m: Sequence[float] | None = None,
        half_extents_xy_m: Sequence[float] | None = None,
        floor_z_m: float | None = None,
        rim_z_m: float | None = None,
        support_plane_z_m: float | None = None,
        entity_id: str | None = None,
        seed_world_xyz_m: Sequence[float] | None = None,
        wall_peel_m: float | None = None,
        cursor: SceneCursor | None = None,
        mask_bool_hw: Any | None = None,
        camera_id: str | None = None,
        mask_hints: Sequence[Any] = (),
        polygon_xy_m: Sequence[Sequence[float]] | None = None,
    ) -> ReceptacleModel3D:
        """Register a first-class 3D container or surface receptacle with auto wall-peeling and MVCC sync.

        Supports axis-aligned bounds/center, entity OBB, seed reconstruction, explicit 2D world polygons
        (``polygon_xy_m``), and exact 2D calibrated pixel masks (``mask_bool_hw`` + ``camera_id`` or
        ``mask_hints``) producing tight rotated ``outer_polygon_xy_m`` and inward-peeled
        ``interior_polygon_xy_m`` footprints.
        """
        rec = self._resolve_record(cursor)
        cur = rec.cursor if rec is not None else self.store.snapshot().cursor
        views_list = list(rec.views.values()) if rec is not None else []
        rec_mode, ws_mode = _normalize_receptacle_modes(mode)

        outer_xy: tuple[float, float, float, float] | None = None
        outer_poly_xy: tuple[tuple[float, float], ...] | None = None
        inferred_floor = floor_z_m
        inferred_rim = rim_z_m
        inferred_sup = support_plane_z_m
        poly_peel_est: float | None = None
        fit_source = "bounds"

        has_mask_inputs = (mask_bool_hw is not None) or bool(mask_hints)
        if polygon_xy_m is not None:
            outer_poly_xy = _normalize_polygon_xy(polygon_xy_m)
            xs_p = [p[0] for p in outer_poly_xy]
            ys_p = [p[1] for p in outer_poly_xy]
            outer_xy = (float(min(xs_p)), float(max(xs_p)), float(min(ys_p)), float(max(ys_p)))
            fit_source = "polygon"
        elif has_mask_inputs:
            if rec is None or not rec.views:
                raise ValueError("register_receptacle with mask_bool_hw/mask_hints requires ingested calibrated views")
            resolved_masks: list[tuple[str, np.ndarray]] = []
            if mask_bool_hw is not None:
                if camera_id is not None and str(camera_id).strip():
                    cid_m = str(camera_id).strip()
                elif len(rec.views) == 1:
                    cid_m = next(iter(rec.views.keys()))
                else:
                    raise ValueError("camera_id is required with mask_bool_hw when multiple views exist")
                if cid_m not in rec.views:
                    raise ValueError(f"Unknown camera_id {cid_m!r} for register_receptacle mask")
                m_arr = np.asarray(mask_bool_hw, dtype=bool)
                v_m = rec.views[cid_m]
                if m_arr.shape != v_m.depth_m.shape:
                    raise ValueError(
                        f"mask_bool_hw shape {m_arr.shape} mismatches camera {cid_m!r} depth shape {v_m.depth_m.shape}"
                    )
                resolved_masks.append((cid_m, m_arr))

            for mh in mask_hints or ():
                if isinstance(mh, Mapping):
                    mh_cid = str(mh.get("camera_id") or "").strip()
                    mh_mask = mh.get("mask_bool_hw")
                    mh_bbox = mh.get("bbox_xyxy")
                else:
                    mh_cid = str(getattr(mh, "camera_id", "") or "").strip()
                    mh_mask = getattr(mh, "mask_bool_hw", None)
                    mh_bbox = getattr(mh, "bbox_xyxy", None)
                if not mh_cid:
                    if camera_id is not None and str(camera_id).strip():
                        mh_cid = str(camera_id).strip()
                    elif len(rec.views) == 1:
                        mh_cid = next(iter(rec.views.keys()))
                    else:
                        raise ValueError("mask_hints entries require camera_id when multiple views exist")
                if mh_cid not in rec.views:
                    raise ValueError(f"Unknown camera_id {mh_cid!r} in register_receptacle mask_hints")
                v_h = rec.views[mh_cid]
                if mh_mask is not None:
                    m_h = np.asarray(mh_mask, dtype=bool)
                    if m_h.shape != v_h.depth_m.shape:
                        raise ValueError(
                            f"mask_hints mask shape {m_h.shape} mismatches camera {mh_cid!r} depth shape {v_h.depth_m.shape}"
                        )
                    resolved_masks.append((mh_cid, m_h))
                elif mh_bbox is not None and len(mh_bbox) == 4:
                    h_d, w_d = v_h.depth_m.shape
                    x0_b = max(0, min(w_d - 1, int(round(float(mh_bbox[0])))))
                    y0_b = max(0, min(h_d - 1, int(round(float(mh_bbox[1])))))
                    x1_b = max(x0_b + 1, min(w_d, int(round(float(mh_bbox[2])))))
                    y1_b = max(y0_b + 1, min(h_d, int(round(float(mh_bbox[3])))))
                    m_b = np.zeros((h_d, w_d), dtype=bool)
                    m_b[y0_b:y1_b, x0_b:x1_b] = True
                    resolved_masks.append((mh_cid, m_b))

            mask_pts_chunks: list[np.ndarray] = []
            for cid_k, m_k in resolved_masks:
                ys_k, xs_k = np.nonzero(m_k)
                if len(ys_k) == 0:
                    continue
                v0_k, v1_k = int(ys_k.min()), int(ys_k.max()) + 1
                u0_k, u1_k = int(xs_k.min()), int(xs_k.max()) + 1
                pts_k, _, _ = rec.views[cid_k].backproject_roi(
                    v0_k,
                    v1_k,
                    u0_k,
                    u1_k,
                    mask_roi=m_k[v0_k:v1_k, u0_k:u1_k],
                    stride=1,
                )
                if len(pts_k) > 0:
                    mask_pts_chunks.append(pts_k)
            if not mask_pts_chunks:
                raise ValueError(
                    f"Insufficient valid calibrated 3D depth points (0) inside receptacle mask for {receptacle_id!r}"
                )
            mask_pts = np.vstack(mask_pts_chunks)
            if len(mask_pts) < 12:
                raise ValueError(
                    f"Insufficient valid calibrated 3D depth points ({len(mask_pts)}) inside receptacle mask for {receptacle_id!r}"
                )
            # Reject extreme Z spikes & detached mask-edge outlier speckles via 1 cm 2D connected component
            z_q02, z_q98 = np.percentile(mask_pts[:, 2], (2.0, 98.0))
            in_z_m = (mask_pts[:, 2] >= z_q02 - 0.15) & (mask_pts[:, 2] <= z_q98 + 0.15)
            clean_pts = mask_pts[in_z_m] if int(np.sum(in_z_m)) >= 12 else mask_pts
            cc_cell = 0.010
            cx0_m = float(clean_pts[:, 0].min())
            cy0_m = float(clean_pts[:, 1].min())
            cix = np.floor((clean_pts[:, 0] - cx0_m) / cc_cell).astype(int)
            ciy = np.floor((clean_pts[:, 1] - cy0_m) / cc_cell).astype(int)
            nx_m = int(cix.max()) + 1
            ny_m = int(ciy.max()) + 1
            if nx_m <= 400 and ny_m <= 400:
                occ_m = np.zeros((nx_m, ny_m), dtype=bool)
                occ_m[cix, ciy] = True
                grp_m = ndimage.binary_dilation(occ_m, iterations=1)
                lbl_m, n_lbl_m = ndimage.label(grp_m)
                if n_lbl_m >= 1:
                    pt_lbl = lbl_m[cix, ciy]
                    counts_m = np.bincount(pt_lbl)
                    counts_m[0] = 0
                    best_lbl = int(np.argmax(counts_m))
                    if counts_m[best_lbl] >= 12:
                        clean_pts = clean_pts[pt_lbl == best_lbl]
            if len(clean_pts) < 12:
                raise ValueError(
                    f"Insufficient coherent 3D points ({len(clean_pts)}) inside receptacle mask for {receptacle_id!r}"
                )
            full_hull_xy = _convex_hull_2d_ccw(clean_pts[:, :2])
            if full_hull_xy is None:
                raise ValueError(f"Could not fit non-degenerate 2D hull from receptacle mask for {receptacle_id!r}")
            outer_poly_xy = full_hull_xy
            # For containers, snap loose masks/bboxes tightly onto the raised 3D rim/wall points so
            # surrounding tabletop bleed pixels are stripped automatically without hurting tight masks.
            if rec_mode == "container":
                z_base_ref = (
                    float(support_plane_z_m)
                    if support_plane_z_m is not None
                    else float(np.percentile(clean_pts[:, 2], 10.0))
                )
                raised_mask = clean_pts[:, 2] >= (z_base_ref + 0.014)
                if int(np.sum(raised_mask)) >= 12:
                    raised_hull_xy = _convex_hull_2d_ccw(clean_pts[raised_mask, :2])
                    if raised_hull_xy is not None:
                        a_full = abs(_polygon_signed_area_xy(full_hull_xy))
                        a_raised = abs(_polygon_signed_area_xy(raised_hull_xy))
                        if a_full > 1e-6 and a_raised >= 0.25 * a_full:
                            outer_poly_xy = raised_hull_xy
                            in_r_hull, _ = _points_in_polygon_and_edge_dist(clean_pts[:, :2], outer_poly_xy)
                            if int(np.sum(in_r_hull)) >= 12:
                                clean_pts = clean_pts[in_r_hull]
            xs_p = [p[0] for p in outer_poly_xy]
            ys_p = [p[1] for p in outer_poly_xy]
            outer_xy = (float(min(xs_p)), float(max(xs_p)), float(min(ys_p)), float(max(ys_p)))
            fit_source = "mask_rgbd"

            # Infer support, floor, and rim elevations from the masked 3D points
            _, pt_edge_d = _points_in_polygon_and_edge_dist(clean_pts[:, :2], outer_poly_xy)
            span_min_m = max(1e-3, min(outer_xy[1] - outer_xy[0], outer_xy[3] - outer_xy[2]))
            perim_sel = pt_edge_d <= min(0.035, 0.25 * span_min_m)
            core_sel = pt_edge_d > min(0.030, 0.20 * span_min_m)
            if inferred_sup is None:
                inferred_sup = float(np.percentile(clean_pts[:, 2], 5.0))
            if inferred_floor is None:
                if int(np.sum(core_sel)) >= 8:
                    inferred_floor = float(np.percentile(clean_pts[core_sel, 2], 12.0))
                else:
                    inferred_floor = float(np.percentile(clean_pts[:, 2], 10.0))
            if inferred_rim is None:
                if int(np.sum(perim_sel)) >= 8:
                    inferred_rim = float(np.percentile(clean_pts[perim_sel, 2], 92.0))
                else:
                    inferred_rim = float(np.percentile(clean_pts[:, 2], 92.0))
        elif bounds_xy_m is not None:
            b = [float(v) for v in bounds_xy_m]
            if len(b) != 4:
                raise ValueError("bounds_xy_m must be a 4-element (x0, x1, y0, y1) sequence")
            outer_xy = (min(b[0], b[1]), max(b[0], b[1]), min(b[2], b[3]), max(b[2], b[3]))
        elif center_world_xyz_m is not None and half_extents_xy_m is not None:
            c = [float(v) for v in center_world_xyz_m]
            h = [abs(float(v)) for v in half_extents_xy_m]
            outer_xy = (c[0] - h[0], c[0] + h[0], c[1] - h[1], c[1] + h[1])
            if inferred_floor is None:
                inferred_floor = c[2]
            if inferred_sup is None:
                inferred_sup = c[2]
            fit_source = "center_extents"
        elif entity_id is not None:
            fit_source = "entity_id"
            snap = rec.snapshot if rec is not None else self.store.snapshot()
            st = snap.entity_states_3d.get(str(entity_id))
            if st is not None and hasattr(st, "obb") and st.obb is not None:
                c_arr = st.obb.center_array()
                R_mat = st.obb.rotation_matrix()
                hx, hy, hz = 0.5 * st.obb.extents_array()
                corners = np.array(
                    [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                    dtype=np.float64,
                ) @ R_mat.T + c_arr[None, :]
                outer_xy = (
                    float(np.min(corners[:, 0])),
                    float(np.max(corners[:, 0])),
                    float(np.min(corners[:, 1])),
                    float(np.max(corners[:, 1])),
                )
                if inferred_floor is None:
                    inferred_floor = float(np.min(corners[:, 2]))
                if inferred_rim is None:
                    inferred_rim = float(np.max(corners[:, 2]))
                if inferred_sup is None:
                    inferred_sup = float(np.min(corners[:, 2]))
            elif str(entity_id) in self._bound_entities:
                bnd = self._bound_entities[str(entity_id)]
                if bnd.cluster is not None:
                    wb = bnd.cluster.world_bounds_m
                    outer_xy = (float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]))
                    if inferred_floor is None:
                        inferred_floor = float(wb[4])
                    if inferred_rim is None:
                        inferred_rim = float(wb[5])
                else:
                    bx, by, bz = bnd.world_xyz_m
                    outer_xy = (bx - 0.08, bx + 0.08, by - 0.08, by + 0.08)
                    if inferred_floor is None:
                        inferred_floor = bz
        if outer_xy is None and seed_world_xyz_m is not None:
            fit_source = "seed_rgbd"
            sx, sy, sz = (float(seed_world_xyz_m[0]), float(seed_world_xyz_m[1]), float(seed_world_xyz_m[2]))
            if rec is not None and rec.views:
                prim = self._select_primary_camera(rec)
                reg_rec = reconstruct_region_from_rgbd(
                    rec.views[prim],
                    rec.supporting[prim],
                    region_id=str(receptacle_id),
                    mode=ws_mode,
                    seed_world_xyz=(sx, sy, sz),
                    workspace_bounds_xy_m=self._workspace_bounds_xy_m,
                    wall_inset_m=float(wall_peel_m) if wall_peel_m is not None else 0.020,
                )
                if reg_rec is not None:
                    outer_xy = reg_rec.outer_bounds_xy_m
                    if inferred_floor is None:
                        inferred_floor = reg_rec.floor_z_m
                    if inferred_rim is None:
                        inferred_rim = reg_rec.rim_z_m
                    if inferred_sup is None:
                        inferred_sup = reg_rec.support_plane_z_m
            if outer_xy is None:
                hx = float(half_extents_xy_m[0]) if half_extents_xy_m is not None else 0.08
                hy = float(half_extents_xy_m[1]) if half_extents_xy_m is not None else 0.08
                outer_xy = (sx - hx, sx + hx, sy - hy, sy + hy)
                if inferred_floor is None:
                    inferred_floor = sz

        if outer_xy is None:
            raise ValueError(
                "register_receptacle requires one of bounds_xy_m, (center_world_xyz_m + half_extents_xy_m), "
                "entity_id, seed_world_xyz_m, polygon_xy_m, or mask_bool_hw/mask_hints"
            )

        # For polygon / mask receptacles, refine floor/rim and concentric-ring wall peel directly inside `outer_poly_xy`
        # so rotated containers are never corrupted by empty outside-polygon AABB corners!
        if outer_poly_xy is not None and views_list:
            span_min_p = max(1e-3, min(outer_xy[1] - outer_xy[0], outer_xy[3] - outer_xy[2]))
            z_lo_p = min(
                float(inferred_sup) if inferred_sup is not None else -0.5,
                float(inferred_floor) if inferred_floor is not None else -0.5,
            ) - 0.05
            z_hi_p = max(
                float(inferred_rim) if inferred_rim is not None else 0.6,
                float(inferred_floor) if inferred_floor is not None else 0.6,
            ) + 0.16
            if inferred_sup is None and inferred_floor is None and inferred_rim is None:
                z_lo_p, z_hi_p = -0.5, 1.5
            pitch_p = 0.005
            zm_p, ob_p = build_world_heightfield(
                views_list,
                bounds_xy_m=outer_xy,
                z_min_m=z_lo_p,
                z_max_m=z_hi_p,
                pitch_m=pitch_p,
            )
            if ob_p.any():
                nx_p, ny_p = zm_p.shape
                gx_p = outer_xy[0] + (np.arange(nx_p, dtype=np.float64) + 0.5) * pitch_p
                gy_p = outer_xy[2] + (np.arange(ny_p, dtype=np.float64) + 0.5) * pitch_p
                mx_p, my_p = np.meshgrid(gx_p, gy_p, indexing="ij")
                hf_xy_p = np.column_stack([mx_p.ravel(), my_p.ravel()])
                in_out_p, ed_p = _points_in_polygon_and_edge_dist(hf_xy_p, outer_poly_xy)
                sel_p = ob_p.ravel() & in_out_p
                if int(np.sum(sel_p)) >= 12:
                    zs_p = zm_p.ravel()[sel_p]
                    eds_p = ed_p[sel_p]
                    core_p = eds_p > min(0.030, 0.20 * span_min_p)
                    perim_p = eds_p <= min(0.035, 0.25 * span_min_p)
                    if floor_z_m is None and int(np.sum(core_p)) >= 8:
                        inferred_floor = float(np.percentile(zs_p[core_p], 15.0))
                    elif inferred_floor is None:
                        inferred_floor = float(np.percentile(zs_p, 12.0))
                    if support_plane_z_m is None and inferred_sup is None:
                        inferred_sup = float(np.percentile(zs_p, 5.0))
                    if rim_z_m is None and int(np.sum(perim_p)) >= 8:
                        rim_cand = float(np.percentile(zs_p[perim_p], 90.0))
                        if inferred_rim is None or rim_cand > float(inferred_floor or 0.0) + 0.012:
                            inferred_rim = max(float(inferred_rim) if inferred_rim is not None else rim_cand, rim_cand)
                    if rec_mode == "container" and wall_peel_m is None:
                        fl_tmp = float(inferred_floor if inferred_floor is not None else 0.0)
                        rm_tmp = float(inferred_rim if inferred_rim is not None else fl_tmp + 0.05)
                        w_thr_p = fl_tmp + max(0.015, 0.35 * max(0.0, rm_tmp - fl_tmp))
                        max_peel_p = min(0.045, 0.26 * span_min_p)
                        n_rings = max(1, int(math.floor(max_peel_p / pitch_p)))
                        w_rings = 0
                        for rk in range(n_rings):
                            r_sel = (eds_p >= rk * pitch_p) & (eds_p < (rk + 1) * pitch_p)
                            if int(np.sum(r_sel)) < 3:
                                continue
                            if float(np.mean(zs_p[r_sel] >= w_thr_p)) >= 0.35:
                                w_rings += 1
                            else:
                                break
                        if w_rings > 0:
                            poly_peel_est = float(np.clip(w_rings * pitch_p + 0.004, 0.010, max_peel_p))
                        else:
                            poly_peel_est = float(min(0.018, 0.14 * span_min_p))

        sup_z = float(inferred_sup if inferred_sup is not None else (inferred_floor if inferred_floor is not None else 0.0))
        fl_z = float(inferred_floor if inferred_floor is not None else sup_z)
        rm_z = float(inferred_rim if inferred_rim is not None else (fl_z + 0.06 if rec_mode == "container" else fl_z))
        src_obs = (
            next(iter(rec.supporting.values()))
            if (rec is not None and rec.supporting)
            else SupportingObservation(
                camera_id="service",
                observation_id="registered_receptacle",
                sensor_clock_id="service",
                observation_ns=None,
                publication_ns=None,
                revision=cur.revision,
                epoch=cur.epoch,
            )
        )
        base_reg = WorkspaceRegion3D(
            region_id=str(receptacle_id),
            mode=ws_mode,
            support_plane_z_m=sup_z,
            floor_z_m=fl_z,
            rim_z_m=rm_z,
            outer_bounds_xy_m=outer_xy,
            interior_bounds_xy_m=outer_xy,
            center_xy_m=(0.5 * (outer_xy[0] + outer_xy[1]), 0.5 * (outer_xy[2] + outer_xy[3])),
            source_observation=src_obs,
        )
        eff_peel_arg = wall_peel_m
        if outer_poly_xy is not None and eff_peel_arg is None:
            if rec_mode == "container":
                span_min_f = max(1e-3, min(outer_xy[1] - outer_xy[0], outer_xy[3] - outer_xy[2]))
                eff_peel_arg = poly_peel_est if poly_peel_est is not None else float(min(0.018, 0.14 * span_min_f))
            else:
                eff_peel_arg = 0.0

        receptacle = self.register_region(
            base_reg,
            mode=rec_mode,
            wall_peel_m=eff_peel_arg,
            cursor=cursor,
        )

        interior_poly_xy: tuple[tuple[float, float], ...] | None = None
        if outer_poly_xy is not None:
            peel_use = float(receptacle.wall_thickness_m) if rec_mode == "container" else max(0.0, float(eff_peel_arg or 0.0))
            interior_poly_xy = _inward_inset_polygon_xy(outer_poly_xy, peel_use)
            if interior_poly_xy is None and peel_use > 0.0:
                interior_poly_xy = _inward_inset_polygon_xy(outer_poly_xy, 0.5 * peel_use)
            if interior_poly_xy is None:
                interior_poly_xy = outer_poly_xy
            ixs_p = [p[0] for p in interior_poly_xy]
            iys_p = [p[1] for p in interior_poly_xy]
            in_bounds_poly = (float(min(ixs_p)), float(max(ixs_p)), float(min(iys_p)), float(max(iys_p)))
            poly_ctr = _polygon_centroid_xy(interior_poly_xy)
            rec_metrics = {
                **dict(receptacle.metrics),
                "fit_source": fit_source,
                "polygon_vertex_count": len(outer_poly_xy),
                "interior_polygon_vertex_count": len(interior_poly_xy),
                "auto_peeled": bool(rec_mode == "container" and wall_peel_m is None),
            }
            receptacle = ReceptacleModel3D(
                receptacle_id=receptacle.receptacle_id,
                mode=receptacle.mode,
                outer_bounds_xy_m=outer_xy,
                interior_bounds_xy_m=in_bounds_poly,
                center_xy_m=poly_ctr,
                wall_thickness_m=round(float(peel_use), 5),
                floor_z_m=round(float(fl_z), 5),
                rim_z_m=round(float(rm_z), 5),
                support_plane_z_m=round(float(sup_z), 5),
                cavity_height_m=round(max(0.0, float(rm_z - fl_z)), 5),
                open_top=receptacle.open_top,
                baseline_cursor=receptacle.baseline_cursor,
                source_entity_id=str(entity_id) if entity_id is not None else receptacle.source_entity_id,
                metrics=rec_metrics,
                outer_polygon_xy_m=outer_poly_xy,
                interior_polygon_xy_m=interior_poly_xy,
            )
            self._receptacles[receptacle.receptacle_id] = receptacle
            self._regions[receptacle.receptacle_id] = WorkspaceRegion3D(
                region_id=receptacle.receptacle_id,
                mode=ws_mode,
                support_plane_z_m=receptacle.support_plane_z_m,
                floor_z_m=receptacle.floor_z_m,
                rim_z_m=receptacle.rim_z_m,
                outer_bounds_xy_m=receptacle.outer_bounds_xy_m,
                interior_bounds_xy_m=receptacle.interior_bounds_xy_m,
                center_xy_m=receptacle.center_xy_m,
                source_observation=src_obs,
            )
        elif entity_id is not None:
            receptacle = ReceptacleModel3D(
                receptacle_id=receptacle.receptacle_id,
                mode=receptacle.mode,
                outer_bounds_xy_m=receptacle.outer_bounds_xy_m,
                interior_bounds_xy_m=receptacle.interior_bounds_xy_m,
                center_xy_m=receptacle.center_xy_m,
                wall_thickness_m=receptacle.wall_thickness_m,
                floor_z_m=receptacle.floor_z_m,
                rim_z_m=receptacle.rim_z_m,
                support_plane_z_m=receptacle.support_plane_z_m,
                cavity_height_m=receptacle.cavity_height_m,
                open_top=receptacle.open_top,
                baseline_cursor=receptacle.baseline_cursor,
                source_entity_id=str(entity_id),
                metrics=dict(receptacle.metrics),
                outer_polygon_xy_m=receptacle.outer_polygon_xy_m,
                interior_polygon_xy_m=receptacle.interior_polygon_xy_m,
            )
            self._receptacles[receptacle.receptacle_id] = receptacle
        return receptacle

    def bind_entity(
        self,
        entity_id: str,
        camera_id: str,
        pixel_uv: tuple[int, int],
        *,
        cursor: SceneCursor | None = None,
        station_xyyaw: tuple[float, float, float] | None = None,
        _commit_lifecycle: bool = True,
    ) -> BoundEntitySurface | None:
        """Bind an entity identity to a calibrated 3D surface patch at the specified revision."""
        rec = self._resolve_record(cursor)
        if rec is None or camera_id not in rec.views:
            return None
        eid = str(entity_id)
        head = self.store.snapshot()
        prev_lc = head.entity_lifecycles.get(eid)
        bound = self._build_bound_entity_from_views(eid, camera_id, pixel_uv, rec.views, rec.supporting)
        if bound is None:
            return None
        self._bound_entities[eid] = bound
        if _commit_lifecycle:
            eff_station = _normalize_station_xyyaw(station_xyyaw) if station_xyyaw is not None else rec.station_xyyaw
            moved_dist = (
                float(np.linalg.norm(np.asarray(bound.world_xyz_m, dtype=np.float64) - np.asarray(prev_lc.world_xyz_m, dtype=np.float64)))
                if prev_lc is not None and prev_lc.world_xyz_m is not None
                else 0.0
            )
            head_rec = self._resolve_record(head.cursor) if rec.cursor != head.cursor else rec
            same_obs_as_head = rec.cursor == head.cursor or (
                head_rec is not None
                and len(head_rec.views) == len(rec.views)
                and all(
                    cid in head_rec.views
                    and getattr(head_rec.views[cid], "observation_id", None) == getattr(rec.views[cid], "observation_id", None)
                    for cid in rec.views
                )
            )
            if same_obs_as_head:
                lc_state = "relocated_verified" if (prev_lc is not None and (prev_lc.state == "held_by_effector" or moved_dist >= 0.04)) else "in_fov_verified"
                draft = EntityLifecycleRecord(
                    entity_id=eid,
                    state=lc_state,
                    world_xyz_m=bound.world_xyz_m,
                    last_verified_cursor=rec.cursor,
                    last_station_xyyaw=eff_station,
                    age_revisions=0,
                    fov_status="in_fov",
                    observing_camera_id=camera_id,
                    reason="entity_bound_relocated" if lc_state == "relocated_verified" else "entity_bound_in_fov",
                    metrics={"pixel_uv": [bound.pixel_uv[0], bound.pixel_uv[1]], "displacement_m": round(moved_dist, 5)},
                )
                self._commit_entity_lifecycle(rec, draft, newly_verified=True)
            else:
                # Historical observation binding: preserve the true source cursor `rec.cursor` and
                # verify against CURRENT head evidence BEFORE ever marking `in_fov_verified`!
                bound_from_meta = {
                    "bound_from_cursor": {
                        "scene_id": rec.cursor.scene_id,
                        "epoch": int(rec.cursor.epoch),
                        "revision": int(rec.cursor.revision),
                    },
                    "bound_observation_id": str(rec.views[camera_id].observation_id),
                    "bound_camera_id": str(camera_id),
                    "bound_pixel_uv": [bound.pixel_uv[0], bound.pixel_uv[1]],
                }
                hist_seed = EntityLifecycleRecord(
                    entity_id=eid,
                    state="in_fov_verified",
                    world_xyz_m=bound.world_xyz_m,
                    last_verified_cursor=rec.cursor,
                    last_station_xyyaw=eff_station,
                    age_revisions=max(0, int(head.cursor.revision) - int(rec.cursor.revision)),
                    fov_status="in_fov",
                    observing_camera_id=camera_id,
                    reason="entity_bound_from_historical_observation",
                    metrics={**bound_from_meta, "displacement_m": round(moved_dist, 5)},
                )
                if head_rec is not None:
                    active_cams = self._active_camera_ids_for_record(head_rec, prefer_current_station=True)
                    evaluated = self._evaluate_single_entity_lifecycle(head_rec, hist_seed, active_cam_ids=active_cams)
                    cur_supported = evaluated.state in ("in_fov_verified", "relocated_verified") and evaluated.age_revisions == 0
                    draft = EntityLifecycleRecord(
                        entity_id=evaluated.entity_id,
                        state=evaluated.state,
                        world_xyz_m=evaluated.world_xyz_m,
                        last_verified_cursor=evaluated.last_verified_cursor if cur_supported else rec.cursor,
                        last_station_xyyaw=evaluated.last_station_xyyaw,
                        age_revisions=0 if cur_supported else max(0, int(head.cursor.revision) - int(rec.cursor.revision)),
                        fov_status=evaluated.fov_status,
                        observing_camera_id=evaluated.observing_camera_id,
                        effector_id=evaluated.effector_id,
                        reason=evaluated.reason,
                        metrics={**dict(evaluated.metrics), **bound_from_meta},
                    )
                    self._commit_entity_lifecycle(head_rec, draft, newly_verified=cur_supported)
                else:
                    draft = EntityLifecycleRecord(
                        entity_id=eid,
                        state="unknown",
                        world_xyz_m=bound.world_xyz_m,
                        last_verified_cursor=rec.cursor,
                        last_station_xyyaw=eff_station,
                        age_revisions=max(0, int(head.cursor.revision) - int(rec.cursor.revision)),
                        fov_status="unknown",
                        observing_camera_id=None,
                        reason="historical_bind_without_current_views",
                        metrics=dict(hist_seed.metrics),
                    )
                    self._commit_entity_lifecycle(None, draft, newly_verified=False)
        return bound

    def ingest_observations(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        *,
        reference_poses_xyz_m: Mapping[str, tuple[float, float, float]] | None = None,
        publication_ns_override: int | None = None,
        preserve_other_cameras: bool = True,
        station_xyyaw: tuple[float, float, float] | None = None,
    ) -> SceneCursor:
        """Atomically publish a multi-camera RGB-D bundle and refresh all lifecycles in one ``revision + 1``."""
        prep = self._prepare_bundle(
            views,
            reference_poses_xyz_m=reference_poses_xyz_m,
            publication_ns_override=publication_ns_override,
            preserve_other_cameras=preserve_other_cameras,
            station_xyyaw=station_xyyaw,
        )
        head: SpatialSnapshot = prep["head"]
        next_cur: SceneCursor = prep["next_cursor"]
        prep_views: dict[str, CalibratedCameraObservation] = prep["views"]

        if self._workspace_bounds_xy_m is None:
            self._workspace_bounds_xy_m = (
                self._explicit_workspace_bounds
                if self._explicit_workspace_bounds is not None
                else infer_workspace_bounds_xy(prep_views)
            )

        # Evaluate all tracked entity lifecycles against an uncommitted preview snapshot so the
        # entire multi-camera + multi-entity tick commits atomically in a single `revision + 1`!
        refreshed_lifecycles: dict[str, EntityLifecycleRecord] | None = None
        if head.entity_lifecycles:
            preview_snap = self.store.preview_semantic_snapshot(head.cursor, prep["sem_obs_list"])
            preview_rec = _PublishedRevisionRecord(
                cursor=next_cur,
                snapshot=preview_snap,
                views=prep_views,
                depth_mm=prep["depth_mm"],
                publication_ns=prep["publication_ns"],
                supporting=prep["supporting"],
                reference_poses_xyz_m=prep["reference_poses_xyz_m"],
                station_xyyaw=prep["station_xyyaw"],
                updated_cameras=prep["updated_cameras"],
                camera_stations=prep["camera_stations"],
                verified_depth=prep["verified_depth"],
            )
            active_cams = self._active_camera_ids_for_record(preview_rec, prefer_current_station=True)
            refreshed_lifecycles = {}
            for eid, prev in head.entity_lifecycles.items():
                draft = self._evaluate_single_entity_lifecycle(preview_rec, prev, active_cam_ids=active_cams)
                newly_verified = draft.state in ("in_fov_verified", "relocated_verified") and draft.age_revisions == 0
                if newly_verified:
                    last_cur: SceneCursor | None = next_cur
                    age_rev = 0
                else:
                    last_cur = draft.last_verified_cursor
                    if last_cur is not None and (last_cur.scene_id != next_cur.scene_id or last_cur.epoch != next_cur.epoch):
                        last_cur = None
                    age_rev = max(0, int(next_cur.revision) - int(last_cur.revision)) if last_cur is not None else 0
                refreshed_lifecycles[eid] = EntityLifecycleRecord(
                    entity_id=draft.entity_id,
                    state=draft.state,
                    world_xyz_m=draft.world_xyz_m,
                    last_verified_cursor=last_cur,
                    last_station_xyyaw=draft.last_station_xyyaw,
                    age_revisions=age_rev,
                    fov_status=draft.fov_status,
                    observing_camera_id=draft.observing_camera_id,
                    effector_id=draft.effector_id,
                    reason=draft.reason,
                    metrics=dict(draft.metrics),
                )

        snap = self.store.commit_bundle(
            head.cursor,
            semantic_views=prep["sem_obs_list"],
            entity_lifecycles=refreshed_lifecycles,
            station_xyyaw=prep["station_xyyaw"],
            cause="observation",
        )
        self._publish_retained_views(snap, prep, is_baseline=False)
        return snap.cursor

    def reset(self) -> SceneCursor:
        """Reset the underlying SceneStore epoch (and attached runtime if any), invalidating prior queries."""
        if self._runtime is not None and hasattr(self._runtime, "reset"):
            self._runtime.reset(reason="evaluator_reset")
            return self.store.snapshot().cursor
        snap = self.store.reset(self.store.snapshot().cursor)
        return snap.cursor

    def _select_primary_camera(self, rec: _PublishedRevisionRecord) -> str:
        """Pick a static/overview camera if present, else the first published camera."""
        for cam_id, v in rec.views.items():
            if v.camera_role in ("static", "overview", "head"):
                return cam_id
        for cam_id, v in rec.views.items():
            if v.camera_role != "wrist":
                return cam_id
        return next(iter(rec.views))

    def _select_mobile_camera_id(self, rec: _PublishedRevisionRecord) -> str | None:
        for cam_id, v in rec.views.items():
            if v.camera_role in ("wrist", "mobile", "head"):
                return cam_id
        return None

    def _resolve_record(self, cursor: SceneCursor | Mapping[str, Any] | None) -> _PublishedRevisionRecord | None:
        head = self.store.snapshot()
        if cursor is None:
            snap = head
        else:
            q_cur = self._coerce_cursor(cursor)
            if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
                raise RevisionConflict(
                    "Queried cursor belongs to a different or reset scene epoch",
                    cursor=head.cursor,
                )
            snap = head if q_cur == head.cursor else self.store.snapshot_at(q_cur)
            if snap is None:
                return None
        if not snap.semantic_views:
            return None
        bundle = (
            self._runtime.get_retained_record_for_snapshot(snap)
            if self._runtime is not None and hasattr(self._runtime, "get_retained_record_for_snapshot")
            else self.store.lookup_view_record_for_snapshot(snap)
        )
        if bundle is None or not bundle.get("views"):
            return None
        return _PublishedRevisionRecord(
            cursor=snap.cursor,
            snapshot=snap,
            views=bundle["views"],
            depth_mm=bundle["depth_mm"],
            publication_ns=bundle["publication_ns"],
            supporting=bundle["supporting"],
            reference_poses_xyz_m=bundle.get("reference_poses_xyz_m", {}),
            station_xyyaw=snap.station_xyyaw,
            updated_cameras=tuple(bundle.get("updated_cameras", tuple(bundle["views"].keys()))),
            camera_stations=bundle.get("camera_stations", {}),
            verified_depth=bundle.get("verified_depth", {}),
        )

    def _resolve_depth_aligned_record(
        self,
        cursor: SceneCursor | Mapping[str, Any] | None,
    ) -> tuple[_PublishedRevisionRecord | None, dict[str, Any]]:
        """Resolve a depth-aligned full-observation record, stepping back cleanly past ephemeral substeps."""
        rec = self._resolve_record(cursor)
        if rec is None:
            return None, {}
        snap_is_ephem = getattr(rec.snapshot, "cursor_kind", "full_observation") == "ephemeral_substep"
        rt_is_ephem = (
            self._runtime is not None
            and hasattr(self._runtime, "is_ephemeral_cursor")
            and self._runtime.is_ephemeral_cursor(rec.cursor)
        )
        if not (snap_is_ephem or rt_is_ephem):
            return rec, {}
        orig_ephem_cur = rec.cursor
        full_cur = getattr(rec.snapshot, "last_full_observation_cursor", None)
        if full_cur is None and self._runtime is not None and hasattr(self._runtime, "resolve_full_observation_cursor"):
            full_cur = self._runtime.resolve_full_observation_cursor(orig_ephem_cur)
        if full_cur is not None and full_cur != orig_ephem_cur:
            full_rec = self._resolve_record(full_cur)
            if full_rec is not None:
                return full_rec, {
                    "resolved_from_ephemeral_cursor": True,
                    "requested_ephemeral_cursor": orig_ephem_cur.to_dict(),
                    "resolved_full_observation_cursor": full_rec.cursor.to_dict(),
                }
        return rec, {}

    def _verify_registered_depths(self, rec: _PublishedRevisionRecord, camera_ids: Sequence[str]) -> None:
        for cam in camera_ids:
            sem = rec.snapshot.semantic_views.get(cam)
            if sem is None or sem.registered_depth is None:
                raise ValueError(f"Missing registered depth for camera {cam!r}")
            sem.registered_depth.verified_pixels(
                rec.depth_for_query(cam),
                (rec.views[cam].image_height, rec.views[cam].image_width),
                cursor=rec.cursor,
            )

    def _check_freshness(
        self,
        rec: _PublishedRevisionRecord,
        camera_ids: Sequence[str],
        *,
        decision_ns: int | None,
        decision_clock_id: str | None,
        maximum_age_ns: int | None,
    ) -> tuple[str, list[str], dict[str, Any]]:
        if decision_ns is None or decision_clock_id is None or maximum_age_ns is None:
            return "fresh", [], {"freshness_enforced": False}
        worst = "fresh"
        missing: list[str] = []
        ages: dict[str, int | None] = {}
        reasons: dict[str, str] = {}
        for cam in camera_ids:
            sem = rec.snapshot.semantic_views.get(cam)
            if sem is None:
                worst = "unknown"
                missing.append(f"missing_camera_view:{cam}")
                continue
            fr = observation_freshness(
                sem,
                reference_ns=decision_ns,
                reference_clock_id=decision_clock_id,
                maximum_age_ns=maximum_age_ns,
            )
            self.freshness_audit.record(fr)
            ages[cam] = fr.age_ns
            reasons[cam] = fr.reason
            if fr.status != "fresh":
                if fr.status == "stale" and worst != "unknown":
                    worst = "stale"
                else:
                    worst = "unknown"
                missing.append(f"{cam}:{fr.reason}")
        return worst, missing, {"freshness_enforced": True, "ages_ns": ages, "freshness_reasons": reasons}

    def _evaluate_bound_entity(
        self,
        rec: _PublishedRevisionRecord,
        entity_id: str,
    ) -> tuple[str, str, str | None, tuple[int, int] | None, tuple[float, float, float] | None, dict[str, Any]]:
        """Evaluate bound entity continuity across stationary OR moving/alternate calibrated cameras.

        Returns ``(status, reason, camera_id, pixel_uv, world_xyz_m, metrics)`` where status is
        ``"stationary" | "vacated" | "occluded" | "changed" | "unknown"``.
        """
        bound = self._bound_entities.get(entity_id)
        if bound is None:
            return "unknown", "entity_not_bound", None, None, None, {}

        # Path A: Fast, sub-millimeter stationary registered RGB-D patch check when calibration matches!
        view = rec.views.get(bound.camera_id)
        if view is not None and view.calibration_id == bound.calibration_id:
            self._verify_registered_depths(rec, [bound.camera_id])
            u, v = bound.pixel_uv
            r = bound.patch_radius
            h, w = view.depth_m.shape
            if r <= u < w - r and r <= v < h - r:
                cur_rgb = view.rgb[v - r : v + r + 1, u - r : u + r + 1]
                cur_d = view.depth_m[v - r : v + r + 1, u - r : u + r + 1]
                cur_val = view.effective_valid_mask()[v - r : v + r + 1, u - r : u + r + 1]
                if not cur_val.all():
                    return "occluded", "invalid_or_masked_current_depth", bound.camera_id, None, None, {}
                color_err = np.max(np.abs(cur_rgb.astype(np.float64) - bound.patch_rgb.astype(np.float64)), axis=-1)
                depth_err = np.abs(cur_d - bound.patch_depth_m)
                agrees = (color_err <= self.color_tolerance) & (depth_err <= self.depth_tolerance_m)
                agree_frac = float(np.mean(agrees))
                center_ok = bool(agrees[r, r])
                receded_frac = float(np.mean((cur_d - bound.patch_depth_m) > 0.012))
                occluded_frac = float(np.mean((bound.patch_depth_m - cur_d) > 0.015))
                metrics = {
                    "continuity_mode": "stationary_registered_patch",
                    "agree_fraction": agree_frac,
                    "center_ok": center_ok,
                    "receded_fraction": receded_frac,
                    "occluded_fraction": occluded_frac,
                }
                if center_ok and agree_frac >= 0.85:
                    pw = view.depth_to_world()
                    return (
                        "stationary",
                        "stationary_surface_confirmed",
                        bound.camera_id,
                        (u, v),
                        tuple(float(c) for c in pw[v, u]),
                        metrics,
                    )
                if receded_frac >= 0.60:
                    return "vacated", "source_surface_vacated", bound.camera_id, (u, v), None, metrics
                if occluded_frac >= 0.50:
                    return "occluded", "source_surface_occluded", bound.camera_id, (u, v), None, metrics
                return "changed", "target_appearance_or_depth_changed", bound.camera_id, (u, v), None, metrics

        # Path B: Camera moved or alternate calibrated view — reproject bound world_xyz_m into all active views!
        target_xyz = np.asarray(bound.world_xyz_m, dtype=np.float64)
        best_stationary: tuple[float, str, tuple[int, int], tuple[float, float, float], dict[str, Any]] | None = None
        saw_vacated: tuple[str, dict[str, Any]] | None = None
        saw_occluded: tuple[str, dict[str, Any]] | None = None
        for cam_id, cam_view in rec.views.items():
            proj = cam_view.project_world_to_pixel(target_xyz)
            if proj is None:
                continue
            uf, vf, z_exp = proj
            u_i, v_i = int(round(uf)), int(round(vf))
            r = self.patch_radius
            if not (r <= u_i < cam_view.image_width - r and r <= v_i < cam_view.image_height - r):
                continue
            self._verify_registered_depths(rec, [cam_id])
            patch_val = cam_view.effective_valid_mask()[v_i - r : v_i + r + 1, u_i - r : u_i + r + 1]
            if not patch_val.all():
                continue
            obs_d = cam_view.depth_m[v_i - r : v_i + r + 1, u_i - r : u_i + r + 1]
            z_med = float(np.median(obs_d))
            dz = z_med - z_exp
            # Query SpatialSnapshot.free_space_at_points directly at the bound 3D point!
            fs = rec.snapshot.free_space_at_points(
                cam_id,
                cam_view.observation_id,
                cam_view.world_to_optical(target_xyz.reshape(1, 3)),
                rec.depth_for_query(cam_id),
                minimum_depth_m=cam_view.min_depth_m,
                maximum_depth_m=cam_view.max_depth_m,
                uncertainty_m=0.015,
            )
            fs_status = fs["samples"][0]["status"]
            if fs_status == "observed_free" and dz > 0.015:
                saw_vacated = (
                    cam_id,
                    {"continuity_mode": "world_reprojection", "camera_id": cam_id, "depth_delta_m": dz, "free_space_status": fs_status},
                )
                continue
            if dz < -0.020:
                saw_occluded = (
                    cam_id,
                    {"continuity_mode": "world_reprojection", "camera_id": cam_id, "depth_delta_m": dz},
                )
                continue
            if abs(dz) <= 0.015:
                patch_rgb = cam_view.rgb[v_i - r : v_i + r + 1, u_i - r : u_i + r + 1]
                m_lab, h_lab = compute_lab_signature(patch_rgb.reshape(-1, 3))
                sim = lab_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                if sim >= 0.65:
                    pw = cam_view.depth_to_world()
                    cur_xyz = tuple(float(c) for c in pw[v_i, u_i])
                    if best_stationary is None or sim > best_stationary[0]:
                        best_stationary = (
                            sim,
                            cam_id,
                            (u_i, v_i),
                            cur_xyz,
                            {
                                "continuity_mode": "world_reprojection",
                                "camera_id": cam_id,
                                "depth_delta_m": dz,
                                "appearance_similarity": sim,
                            },
                        )

        if best_stationary is not None:
            _, cam_id, uv, xyz, m = best_stationary
            return "stationary", "world_reprojection_surface_confirmed", cam_id, uv, xyz, m
        if saw_vacated is not None:
            return "vacated", "world_reprojection_surface_vacated", saw_vacated[0], None, None, saw_vacated[1]
        if saw_occluded is not None:
            return "occluded", "world_reprojection_surface_occluded", saw_occluded[0], None, None, saw_occluded[1]
        return "unknown", "bound_entity_out_of_view_or_changed", None, None, None, {"continuity_mode": "world_reprojection"}

    def assess_surface_continuity(
        self,
        entity_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
    ) -> SurfaceContinuityVerdict:
        """Verify whether a bound 3D surface entity remains stationary, vacated, or occluded."""
        rec = self._resolve_record(cursor)
        if rec is None:
            cur = self.store.snapshot().cursor
            return SurfaceContinuityVerdict(
                entity_id=entity_id,
                status="unavailable",
                camera_id=None,
                pixel_uv=None,
                world_xyz_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_published_scene_revision",
                missing_evidence=("scene_observation",),
            )
        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return SurfaceContinuityVerdict(
                entity_id=entity_id,
                status="unknown",
                camera_id=None,
                pixel_uv=None,
                world_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_decision_window",
                metrics=fresh_metrics,
                missing_evidence=tuple(fresh_missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=entity_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Acquire fresh calibrated RGB-D frames in the decision clock domain.",
                ),
            )

        status, reason, cam_id, uv, xyz, ent_metrics = self._evaluate_bound_entity(rec, entity_id)
        hint = None
        missing: tuple[str, ...] = ()
        if status in ("occluded", "unknown"):
            bound = self._bound_entities.get(entity_id)
            hint_xyz = (bound.world_xyz_m[0], bound.world_xyz_m[1], bound.world_xyz_m[2] + 0.22) if bound else None
            missing = (f"unoccluded_entity_surface:{entity_id}",)
            hint = ReobservationHint(
                missing_evidence=missing,
                target_entity_id=entity_id,
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=self._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=hint_xyz,
                reason="Reposition camera to obtain an unobstructed view of the bound entity surface.",
            )
        return SurfaceContinuityVerdict(
            entity_id=entity_id,
            status=status,
            camera_id=cam_id,
            pixel_uv=uv,
            world_xyz_m=xyz,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason=reason,
            metrics={**fresh_metrics, **ent_metrics},
            missing_evidence=missing,
            reobservation_hint=hint,
        )

    def assess_entity_separation(
        self,
        entity_id: str,
        *,
        reference_id: str,
        reference_pose_xyz_m: tuple[float, float, float] | None = None,
        region_id: str | None = None,
        cursor: SceneCursor | None = None,
        compare_against_cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        supersedes_revision: int | None = None,
    ) -> SpatialRelationVerdict:
        """Assess whether ``entity_id`` is physically separated from 3D ``reference_pose_xyz_m``.

        - ``"yes"``: measured 3D free-space clearance beneath the reference pose via
          ``SpatialSnapshot.free_space_at_points`` and no attached non-robot surface
          within/suspended beneath the reference envelope.
        - ``"no"``: positive 3D surface measured inside/suspended beneath the reference
          envelope (confirming attachment / grasp retention regardless of jaw telemetry).
        - ``"unknown"``: occluded, missing reference pose, stale, or clock-mismatched.
        """
        rec = self._resolve_record(cursor)
        if rec is None:
            cur = self.store.snapshot().cursor
            return SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="unavailable",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_published_scene_revision",
                missing_evidence=("scene_observation",),
                supersedes_revision=supersedes_revision,
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="unknown",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_decision_window",
                metrics=fresh_metrics,
                missing_evidence=tuple(fresh_missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Acquire fresh calibrated RGB-D frames in the decision clock domain.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        self._verify_registered_depths(rec, active_cams)

        ref_xyz = reference_pose_xyz_m if reference_pose_xyz_m is not None else rec.reference_poses_xyz_m.get(reference_id)
        if ref_xyz is None:
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="unknown",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="missing_reference_pose_xyz",
                metrics=fresh_metrics,
                missing_evidence=("reference_pose_xyz_m",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("reference_pose_xyz_m",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="static",
                    recommended_camera_id=self._select_primary_camera(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Supply explicit 3D reference pose (e.g. end-effector TCP) to measure separation.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        ref = np.asarray(ref_xyz, dtype=np.float64).reshape(3)
        region = self._regions.get(region_id) if region_id is not None else next(iter(self._regions.values()), None)
        ref_rec = self._resolve_record(compare_against_cursor) if compare_against_cursor is not None else self._baseline_record

        # 1. Probe 3D free-space clearance directly beneath the reference pose across overview cameras
        #    (falling back to wrist/all cameras if overview cameras are masked by robot exclude_mask).
        probe_world = np.asarray(
            [
                [ref[0] + dx, ref[1] + dy, ref[2] + dz]
                for dz in (-0.025, -0.050)
                for dx in (-0.015, 0.0, 0.015)
                for dy in (-0.015, 0.0, 0.015)
            ],
            dtype=np.float64,
        )
        overview_cams = [c for c, v in rec.views.items() if v.camera_role != "wrist"] or active_cams
        best_free_frac = 0.0
        best_valid_probes = 0
        probe_cams = list(overview_cams)
        for cam in active_cams:
            if cam not in probe_cams:
                probe_cams.append(cam)
        for idx_c, cam in enumerate(probe_cams):
            # Only fall back to wrist cameras for free-space probes when overview cameras lacked coverage
            if idx_c >= len(overview_cams) and best_valid_probes >= len(probe_world) // 2:
                break
            view = rec.views[cam]
            fs = rec.snapshot.free_space_at_points(
                cam,
                view.observation_id,
                view.world_to_optical(probe_world),
                rec.depth_for_query(cam),
                minimum_depth_m=max(0.05, view.min_depth_m),
                maximum_depth_m=view.max_depth_m,
                uncertainty_m=0.015,
            )
            valid_c = sum(1 for s in fs["samples"] if s["depth_margin_m"] is not None)
            free_f = float(np.mean([s["status"] == "observed_free" for s in fs["samples"]]))
            if valid_c > best_valid_probes or (valid_c == best_valid_probes and free_f > best_free_frac):
                best_valid_probes = valid_c
                best_free_frac = free_f

        # 2. Measure elevated/attached non-robot foreground around the reference envelope
        #    (supporting both top-down and side/high-shelf grasps without counting static shelves).
        near_ref_area_cm2 = 0.0
        near_ref_cluster_cm2 = 0.0
        above_rim_suspended_area_cm2 = 0.0
        close_mobile_area_cm2 = 0.0
        has_robot_exclude_mask = any(rec.views[c].exclude_mask is not None for c in overview_cams)
        use_ref_diff = ref_rec is not None and ref_rec.cursor != rec.cursor

        # Lazily build baseline world heightfield around the reference column ONLY if needed
        # (moving overview camera OR region-less wrist camera fallback — skipped on stationary rigs!).
        ref_box = (ref[0] - 0.12, ref[0] + 0.12, ref[1] - 0.12, ref[1] + 0.12)
        base_z_ref: np.ndarray | None = None
        base_obs_ref: np.ndarray | None = None
        base_hf_computed = False

        def _ensure_base_ref_hf() -> tuple[np.ndarray | None, np.ndarray | None]:
            nonlocal base_z_ref, base_obs_ref, base_hf_computed
            if not base_hf_computed:
                base_hf_computed = True
                if use_ref_diff and ref_rec is not None:
                    base_z_ref, base_obs_ref = build_world_heightfield(
                        list(ref_rec.views.values()),
                        bounds_xy_m=ref_box,
                        z_min_m=ref[2] - 0.35,
                        z_max_m=ref[2] + 0.12,
                        pitch_m=0.005,
                    )
            return base_z_ref, base_obs_ref

        for cam in overview_cams:
            view = rec.views[cam]
            # When robot `exclude_mask` is active, robot fingers/wrist are already excluded so
            # side-grasped and vertically lifted object halves above `ref[2]` are purely non-robot matter!
            if view.exclude_mask is not None:
                r_xy_max = 0.065
                z_hi = ref[2] + 0.055
            else:
                r_xy_max = 0.055
                z_hi = ref[2] - 0.010

            # Project tight 3D AABB covering ref envelope (and region column if present) into 2D ROI!
            x0_q, x1_q = float(ref[0] - r_xy_max), float(ref[0] + r_xy_max)
            y0_q, y1_q = float(ref[1] - r_xy_max), float(ref[1] + r_xy_max)
            z0_q, z1_q = float(ref[2] - 0.075), float(z_hi)
            if region is not None:
                bx0, bx1, by0, by1 = region.outer_bounds_xy_m
                x0_q, x1_q = min(x0_q, float(bx0)), max(x1_q, float(bx1))
                y0_q, y1_q = min(y0_q, float(by0)), max(y1_q, float(by1))
                z0_q = min(z0_q, float(region.rim_z_m + 0.025))
            roi_ov = view.project_aabb_to_pixel_roi((x0_q, x1_q, y0_q, y1_q, z0_q, z1_q), pad_px=4)
            if roi_ov is None:
                continue
            v0, v1, u0, u1 = roi_ov
            valid_roi = view.effective_valid_roi(v0, v1, u0, u1)
            if not valid_roi.any():
                continue

            fx_o, fy_o, _, _ = view.intrinsics_tuple
            area_scale_o = 1e4 / (fx_o * fy_o)
            is_static_diff = (
                use_ref_diff
                and ref_rec is not None
                and cam in ref_rec.views
                and ref_rec.views[cam].calibration_id == view.calibration_id
            )
            if is_static_diff and ref_rec is not None:
                added_roi = valid_roi & ((ref_rec.views[cam].depth_m[v0:v1, u0:u1] - view.depth_m[v0:v1, u0:u1]) > 0.012)
                vs_loc, us_loc = np.nonzero(added_roi)
                if len(vs_loc) == 0:
                    continue
                vs_abs, us_abs = vs_loc + v0, us_loc + u0
                pts_a = view.backproject_pixels(vs_abs, us_abs)
            else:
                pts_v, vs_abs, us_abs = view.backproject_roi(v0, v1, u0, u1)
                if len(pts_v) == 0:
                    continue
                bz_ref_g, bo_ref_g = _ensure_base_ref_hf()
                if bz_ref_g is not None and bo_ref_g is not None:
                    ix = np.floor((pts_v[:, 0] - ref_box[0]) / 0.005).astype(int)
                    iy = np.floor((pts_v[:, 1] - ref_box[2]) / 0.005).astype(int)
                    in_g = (ix >= 0) & (ix < bz_ref_g.shape[0]) & (iy >= 0) & (iy < bz_ref_g.shape[1])
                    if not in_g.any():
                        continue
                    bz = bz_ref_g[ix[in_g], iy[in_g]]
                    bo = bo_ref_g[ix[in_g], iy[in_g]]
                    is_new = (~bo) | ((pts_v[in_g, 2] - bz) > 0.015)
                    if not is_new.any():
                        continue
                    sel_idx = np.flatnonzero(in_g)[is_new]
                    pts_a = pts_v[sel_idx]
                    vs_abs = vs_abs[sel_idx]
                    us_abs = us_abs[sel_idx]
                else:
                    pts_a = pts_v

            zs_a = view.depth_m[vs_abs, us_abs].astype(np.float64)
            pa_a = (zs_a * zs_a) * area_scale_o
            in_ref_m = (
                (np.hypot(pts_a[:, 0] - ref[0], pts_a[:, 1] - ref[1]) <= r_xy_max)
                & (pts_a[:, 2] >= ref[2] - 0.075)
                & (pts_a[:, 2] <= z_hi)
            )
            if region is not None:
                in_ref_m &= pts_a[:, 2] > region.rim_z_m + 0.025
                bx0, bx1, by0, by1 = region.outer_bounds_xy_m
                in_col_m = (
                    (pts_a[:, 0] >= bx0)
                    & (pts_a[:, 0] <= bx1)
                    & (pts_a[:, 1] >= by0)
                    & (pts_a[:, 1] <= by1)
                    & (pts_a[:, 2] >= region.rim_z_m + 0.030)
                    & (pts_a[:, 2] <= ref[2] - 0.015)
                )
                if in_col_m.any():
                    above_rim_suspended_area_cm2 = max(above_rim_suspended_area_cm2, float(pa_a[in_col_m].sum()))

            if in_ref_m.any():
                zone_area = float(pa_a[in_ref_m].sum())
                near_ref_area_cm2 = max(near_ref_area_cm2, zone_area)
                if zone_area >= 3.0:
                    ys_z = vs_abs[in_ref_m]
                    xs_z = us_abs[in_ref_m]
                    y0_z, y1_z = int(ys_z.min()), int(ys_z.max()) + 1
                    x0_z, x1_z = int(xs_z.min()), int(xs_z.max()) + 1
                    mask_cc = np.zeros((y1_z - y0_z, x1_z - x0_z), dtype=bool)
                    pa_grid = np.zeros((y1_z - y0_z, x1_z - x0_z), dtype=np.float64)
                    mask_cc[ys_z - y0_z, xs_z - x0_z] = True
                    pa_grid[ys_z - y0_z, xs_z - x0_z] = pa_a[in_ref_m]
                    lbl_z, n_z = ndimage.label(mask_cc)
                    if n_z > 0:
                        best_cc = max(float(pa_grid[lbl_z == k].sum()) for k in range(1, n_z + 1))
                        near_ref_cluster_cm2 = max(near_ref_cluster_cm2, best_cc)

        # 3. Corroborate with any wrist/close-range camera looking near the reference pose!
        ref_ball_aabb = (
            float(ref[0] - 0.105),
            float(ref[0] + 0.105),
            float(ref[1] - 0.105),
            float(ref[1] + 0.105),
            float(ref[2] - 0.105),
            float(ref[2] + 0.105),
        )
        for cam, v_w in rec.views.items():
            if v_w.camera_role != "wrist":
                continue
            roi_w = v_w.project_aabb_to_pixel_roi(ref_ball_aabb, pad_px=4)
            if roi_w is None:
                continue
            v0w, v1w, u0w, u1w = roi_w
            pts_w, vs_w, us_w = v_w.backproject_roi(v0w, v1w, u0w, u1w)
            if len(pts_w) == 0:
                continue
            h_w, w_w = v_w.depth_m.shape
            if v_w.exclude_mask is not None:
                in_roi_c = (np.abs(us_w - w_w / 2.0) < w_w * 0.45) & (vs_w > h_w * 0.08)
            else:
                in_roi_c = (np.abs(us_w - w_w / 2.0) < w_w * 0.30) & (vs_w > h_w * 0.25)
            d_ref_w = np.linalg.norm(pts_w - ref[None, :], axis=1)
            keep_w = in_roi_c & (d_ref_w <= 0.095)
            if region is not None:
                keep_w &= pts_w[:, 2] > region.rim_z_m + 0.030
            elif keep_w.any():
                bz_ref_w, bo_ref_w = _ensure_base_ref_hf()
                if bz_ref_w is not None and bo_ref_w is not None:
                    idx_k = np.flatnonzero(keep_w)
                    pk = pts_w[idx_k]
                    ix_w = np.floor((pk[:, 0] - ref_box[0]) / 0.005).astype(int)
                    iy_w = np.floor((pk[:, 1] - ref_box[2]) / 0.005).astype(int)
                    in_gw = (ix_w >= 0) & (ix_w < bz_ref_w.shape[0]) & (iy_w >= 0) & (iy_w < bz_ref_w.shape[1])
                    ok_k = np.zeros((len(idx_k),), dtype=bool)
                    if np.any(in_gw):
                        bz_w = bz_ref_w[ix_w[in_gw], iy_w[in_gw]]
                        bo_w = bo_ref_w[ix_w[in_gw], iy_w[in_gw]]
                        ok_k[in_gw] = (bo_w & ((pk[in_gw, 2] - bz_w) > 0.015)) | ((~bo_w) & (d_ref_w[idx_k[in_gw]] <= 0.065))
                    keep_w[:] = False
                    if np.any(ok_k):
                        keep_w[idx_k[ok_k]] = True
            if keep_w.any():
                fx_w, fy_w, _, _ = v_w.intrinsics_tuple
                zw = v_w.depth_m[vs_w[keep_w], us_w[keep_w]].astype(np.float64)
                area_w = float(((zw * zw) * (1e4 / (fx_w * fy_w))).sum())
                close_mobile_area_cm2 = max(close_mobile_area_cm2, area_w)

        metrics = {
            **fresh_metrics,
            "reference_pose_xyz_m": tuple(float(v) for v in ref),
            "under_reference_free_fraction": best_free_frac,
            "valid_probe_count": best_valid_probes,
            "near_reference_area_cm2": near_ref_area_cm2,
            "near_reference_largest_cluster_cm2": near_ref_cluster_cm2,
            "above_rim_suspended_area_cm2": above_rim_suspended_area_cm2,
            "close_wrist_object_area_cm2": close_mobile_area_cm2,
        }

        # Positive 3D evidence of a newly-present / elevated non-robot object inside the reference
        # envelope directly confirms attachment/retention even when robot `exclude_mask` partially
        # obscures the under-TCP free-space probes (e.g. side grasps & high-shelf picks).
        near_ref_confirmed = (
            (near_ref_area_cm2 >= 12.0)
            or (has_robot_exclude_mask and near_ref_cluster_cm2 >= 3.5)
        )
        if near_ref_confirmed or close_mobile_area_cm2 >= 5.0 or above_rim_suspended_area_cm2 >= 15.0:
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="no",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="object_surface_measured_within_or_suspended_under_reference_envelope",
                metrics=metrics,
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        if best_valid_probes < len(probe_world) // 2:
            hint_xyz = (float(ref[0] + 0.06), float(ref[1] - 0.06), float(ref[2] + 0.08))
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="unknown",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="reference_clearance_zone_occluded_or_missing_depth",
                metrics=metrics,
                missing_evidence=("reference_clearance_depth",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("reference_clearance_depth",),
                    target_entity_id=entity_id,
                    region_id=region.region_id if region else region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=hint_xyz,
                    reason="Shift viewpoint slightly back/up to observe free-space clearance beneath reference pose.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        near_sep_cap = 3.0 if has_robot_exclude_mask else 9.0
        if (
            best_free_frac >= 0.40
            and near_ref_area_cm2 < near_sep_cap
            and close_mobile_area_cm2 < 3.5
            and above_rim_suspended_area_cm2 < 10.0
        ):
            verdict = SpatialRelationVerdict(
                relation="separated_from_reference",
                decision="yes",
                entity_id=entity_id,
                related_id=reference_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="measured_free_space_clearance_beneath_reference_confirmed",
                metrics=metrics,
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        hint_xyz = (float(ref[0]), float(ref[1]), float(ref[2] + 0.10))
        verdict = SpatialRelationVerdict(
            relation="separated_from_reference",
            decision="unknown",
            entity_id=entity_id,
            related_id=reference_id,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="insufficient_clearance_evidence_beneath_reference",
            metrics=metrics,
            missing_evidence=("unobstructed_under_reference_view",),
            reobservation_hint=ReobservationHint(
                missing_evidence=("unobstructed_under_reference_view",),
                target_entity_id=entity_id,
                region_id=region.region_id if region else region_id,
                recommended_camera_role="wrist",
                recommended_camera_id=self._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=hint_xyz,
                reason="Elevate viewpoint vertically to confirm clean physical separation.",
            ),
            supersedes_revision=supersedes_revision,
        )
        self._history_verdicts.append(verdict)
        return verdict

    def assess_grasp_retention(
        self,
        entity_id: str,
        *,
        reference_id: str,
        reference_pose_xyz_m: tuple[float, float, float] | None = None,
        region_id: str | None = None,
        cursor: SceneCursor | None = None,
        compare_against_cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
    ) -> SpatialRelationVerdict:
        """Assess whether ``entity_id`` is actively retained inside ``reference_id`` during motion.

        Logical inverse of :meth:`assess_entity_separation` on confirmed states
        (``separated == "no"`` -> ``retained == "yes"``, ``separated == "yes"`` -> ``retained == "no"``,
        while ``"unknown"`` and ``"unavailable"`` stay unchanged).
        """
        sep = self.assess_entity_separation(
            entity_id,
            reference_id=reference_id,
            reference_pose_xyz_m=reference_pose_xyz_m,
            region_id=region_id,
            cursor=cursor,
            compare_against_cursor=compare_against_cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
        )
        mapped = {"no": "yes", "yes": "no", "unknown": "unknown", "unavailable": "unavailable"}[sep.decision]
        reason = {
            "yes": "object_surface_retained_within_reference_envelope",
            "no": "object_not_present_in_reference_envelope_free_space_measured",
        }.get(mapped, sep.reason)
        return SpatialRelationVerdict(
            relation="retained_by_reference",
            decision=mapped,
            entity_id=sep.entity_id,
            related_id=sep.related_id,
            scene_cursor=sep.scene_cursor,
            supporting_observations=sep.supporting_observations,
            decision_ns=sep.decision_ns,
            decision_clock_id=sep.decision_clock_id,
            freshness_status=sep.freshness_status,
            reason=reason,
            metrics=sep.metrics,
            missing_evidence=sep.missing_evidence,
            reobservation_hint=sep.reobservation_hint,
        )

    def _compute_world_region_changes(
        self,
        prev_rec: _PublishedRevisionRecord,
        cur_rec: _PublishedRevisionRecord,
        region: WorkspaceRegion3D,
    ) -> tuple[float, float, list[SurfaceCluster3D], float]:
        """Compute world-frame 3D interior gain, above-rim gain, vacated clusters, and outside-new area.

        Uses exact stationary registered depth-diff when a shared static camera exists, AND
        fuses world-frame 2.5D heightfield differencing so moving cameras and wrinkled
        empty-container liners are handled accurately without false positives.
        """
        bx0, bx1, by0, by1 = region.outer_bounds_xy_m
        support_z = region.support_plane_z_m
        rim_z = region.rim_z_m
        ws_xy = self._workspace_bounds_xy_m or infer_workspace_bounds_xy(cur_rec.views)
        wx0, wx1, wy0, wy1 = ws_xy

        # Estimate upper exclusion ceiling (above robot/wrist camera if a mobile camera is overhead)
        overhead_cam_z = max(
            [v.camera_position_m[2] for v in cur_rec.views.values() if v.camera_role == "wrist"],
            default=rim_z + 0.30,
        )
        depth_h = max(0.03, rim_z - support_z)
        rim_margin = 0.015 if depth_h >= 0.10 else 0.045
        max_obj_z = (rim_z + rim_margin) if region.mode == "concave_container" else (rim_z + 0.20)
        min_obj_z = (support_z + 0.010) if region.mode == "concave_container" else (rim_z + 0.008)

        # World-frame 5mm heightfield comparison!
        # CRITICAL: Compare per-camera matched heightfields (only cameras that observed the
        # region in BOTH prev_rec and cur_rec) to avoid cross-camera parallax false positives
        # (e.g. oblique static view at r0 vs overhead wrist view at r1 over an empty cloth liner!).
        pitch = 0.005
        cell_area_cm2 = (pitch * 100.0) ** 2  # 0.25 cm^2 per cell
        inner_box = (bx0 + 0.015, bx1 - 0.015, by0 + 0.015, by1 - 0.015)
        wf_in_area_cm2 = 0.0
        wf_above_area_cm2 = 0.0

        shared_cams = [cam for cam in cur_rec.views if cam in prev_rec.views]
        matched_any = False
        for cam in shared_cams:
            pz_c, po_c = build_world_heightfield(
                [prev_rec.views[cam]],
                bounds_xy_m=inner_box,
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.16,
                pitch_m=pitch,
            )
            cz_c, co_c = build_world_heightfield(
                [cur_rec.views[cam]],
                bounds_xy_m=inner_box,
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.16,
                pitch_m=pitch,
            )
            both_c = po_c & co_c
            if int(both_c.sum()) < 40:
                continue
            matched_any = True
            dz_c = np.zeros_like(cz_c)
            dz_c[both_c] = cz_c[both_c] - pz_c[both_c]
            in_m = both_c & (dz_c > 0.014) & (cz_c > min_obj_z) & (cz_c <= max_obj_z)
            ab_m = both_c & (dz_c > 0.014) & (cz_c > max_obj_z) & (cz_c < overhead_cam_z - 0.060)
            wf_in_area_cm2 = max(wf_in_area_cm2, float(in_m.sum() * cell_area_cm2))
            wf_above_area_cm2 = max(wf_above_area_cm2, float(ab_m.sum() * cell_area_cm2))

        if not matched_any:
            prev_z, prev_obs = build_world_heightfield(
                list(prev_rec.views.values()),
                bounds_xy_m=inner_box,
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.16,
                pitch_m=pitch,
            )
            cur_z, cur_obs = build_world_heightfield(
                list(cur_rec.views.values()),
                bounds_xy_m=inner_box,
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.16,
                pitch_m=pitch,
            )
            both_obs = prev_obs & cur_obs
            delta_z = np.zeros_like(cur_z)
            delta_z[both_obs] = cur_z[both_obs] - prev_z[both_obs]
            wf_in_mask = both_obs & (delta_z > 0.014) & (cur_z > min_obj_z) & (cur_z <= max_obj_z)
            wf_above_mask = (
                both_obs
                & (delta_z > 0.014)
                & (cur_z > max_obj_z)
                & (cur_z < overhead_cam_z - 0.060)
            )
            wf_in_area_cm2 = float(wf_in_mask.sum() * cell_area_cm2)
            wf_above_area_cm2 = float(wf_above_mask.sum() * cell_area_cm2)

        # World-frame vacated and outside-new clusters (fallback when no shared stationary camera exists)
        vacated_clusters: list[SurfaceCluster3D] = []
        outside_new_area_cm2 = 0.0

        shared_static = [
            cam
            for cam in cur_rec.views
            if cam in prev_rec.views
            and cur_rec.views[cam].calibration_id == prev_rec.views[cam].calibration_id
            and cur_rec.views[cam].camera_role != "wrist"
        ]
        if shared_static:
            cam = shared_static[0]
            v_prev = prev_rec.views[cam]
            v_cur = cur_rec.views[cam]
            # Fast sparse depth-diff prefilter: backproject ONLY changed pixels instead of 2 full frames!
            ws_aabb = (float(wx0), float(wx1), float(wy0), float(wy1), float(support_z - 0.05), float(support_z + 0.30))
            roi_ws = v_cur.project_aabb_to_pixel_roi(ws_aabb, pad_px=4)
            if roi_ws is not None:
                v0s, v1s, u0s, u1s = roi_ws
                val_both_roi = v_prev.effective_valid_roi(v0s, v1s, u0s, u1s) & v_cur.effective_valid_roi(v0s, v1s, u0s, u1s)
                d_prev_roi = v_prev.depth_m[v0s:v1s, u0s:u1s]
                d_cur_roi = v_cur.depth_m[v0s:v1s, u0s:u1s]
                d_diff_roi = d_cur_roi - d_prev_roi
                fx_s, fy_s, _, _ = v_prev.intrinsics_tuple
                area_scale_s = 1e4 / (fx_s * fy_s)

                # 1) Vanished foreground clusters (depth moved farther by > 10 mm)
                cand_van_roi = val_both_roi & (d_diff_roi > 0.010)
                if cand_van_roi.any():
                    vs_v, us_v = np.nonzero(cand_van_roi)
                    vs_va, us_va = vs_v + v0s, us_v + u0s
                    p_prev_v = v_prev.backproject_pixels(vs_va, us_va)
                    p_cur_v = v_cur.backproject_pixels(vs_va, us_va)
                    out_reg_v = ~(
                        (p_prev_v[:, 0] >= bx0 - 0.025)
                        & (p_prev_v[:, 0] <= bx1 + 0.025)
                        & (p_prev_v[:, 1] >= by0 - 0.025)
                        & (p_prev_v[:, 1] <= by1 + 0.025)
                    )
                    ok_v = (
                        (p_prev_v[:, 0] >= wx0)
                        & (p_prev_v[:, 0] <= wx1)
                        & (p_prev_v[:, 1] >= wy0)
                        & (p_prev_v[:, 1] <= wy1)
                        & out_reg_v
                        & (p_prev_v[:, 2] > support_z + 0.010)
                        & (p_prev_v[:, 2] < support_z + 0.25)
                        & (p_cur_v[:, 2] < support_z + 0.010)
                    )
                    if int(np.sum(ok_v)) >= 16:
                        vs_ok = vs_v[ok_v]
                        us_ok = us_v[ok_v]
                        pts_ok = p_prev_v[ok_v]
                        vy0, vy1 = int(vs_ok.min()), int(vs_ok.max()) + 1
                        ux0, ux1 = int(us_ok.min()), int(us_ok.max()) + 1
                        van_crop = np.zeros((vy1 - vy0, ux1 - ux0), dtype=bool)
                        idx_map = np.full((vy1 - vy0, ux1 - ux0), -1, dtype=np.int32)
                        van_crop[vs_ok - vy0, us_ok - ux0] = True
                        idx_map[vs_ok - vy0, us_ok - ux0] = np.arange(len(vs_ok), dtype=np.int32)
                        lbl_v, n_v = ndimage.label(van_crop)
                        for k in range(1, n_v + 1):
                            cy_l, cx_l = np.nonzero(lbl_v == k)
                            if len(cy_l) < 16:
                                continue
                            sel_i = idx_map[cy_l, cx_l]
                            vs_k = vs_ok[sel_i] + v0s
                            us_k = us_ok[sel_i] + u0s
                            zk = v_prev.depth_m[vs_k, us_k].astype(np.float64)
                            area_c = float(((zk * zk) * area_scale_s).sum())
                            if area_c < 1.8:
                                continue
                            pts = pts_ok[sel_i]
                            mean_lab, hist = compute_lab_signature(v_prev.rgb[vs_k, us_k])
                            vacated_clusters.append(
                                SurfaceCluster3D(
                                    cluster_id=f"vacated_{len(vacated_clusters)}",
                                    world_centroid_m=(float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].mean())),
                                    world_bounds_m=(
                                        float(pts[:, 0].min()),
                                        float(pts[:, 0].max()),
                                        float(pts[:, 1].min()),
                                        float(pts[:, 1].max()),
                                        float(pts[:, 2].min()),
                                        float(pts[:, 2].max()),
                                    ),
                                    pixel_bbox=(int(us_k.min()), int(vs_k.min()), int(us_k.max()), int(vs_k.max())),
                                    area_cm2=area_c,
                                    point_count=int(len(vs_k)),
                                    mean_lab=mean_lab,
                                    lab_hist=hist,
                                    source_camera=cam,
                                    source_observation_id=v_prev.observation_id,
                                )
                            )

                # 2) Outside-new foreground clusters (depth moved closer by > 12 mm)
                cand_new_roi = val_both_roi & (d_diff_roi < -0.012)
                if cand_new_roi.any():
                    vs_n, us_n = np.nonzero(cand_new_roi)
                    vs_na, us_na = vs_n + v0s, us_n + u0s
                    p_cur_n = v_cur.backproject_pixels(vs_na, us_na)
                    out_reg_n = ~(
                        (p_cur_n[:, 0] >= bx0 - 0.025)
                        & (p_cur_n[:, 0] <= bx1 + 0.025)
                        & (p_cur_n[:, 1] >= by0 - 0.025)
                        & (p_cur_n[:, 1] <= by1 + 0.025)
                    )
                    ok_n = (
                        (p_cur_n[:, 0] >= wx0)
                        & (p_cur_n[:, 0] <= wx1)
                        & (p_cur_n[:, 1] >= wy0)
                        & (p_cur_n[:, 1] <= wy1)
                        & out_reg_n
                        & (p_cur_n[:, 2] > support_z + 0.012)
                        & (p_cur_n[:, 2] < min(support_z + 0.20, overhead_cam_z - 0.14))
                    )
                    if int(np.sum(ok_n)) >= 20:
                        vs_no = vs_n[ok_n]
                        us_no = us_n[ok_n]
                        ny0, ny1 = int(vs_no.min()), int(vs_no.max()) + 1
                        nx0, nx1 = int(us_no.min()), int(us_no.max()) + 1
                        new_crop = np.zeros((ny1 - ny0, nx1 - nx0), dtype=bool)
                        new_crop[vs_no - ny0, us_no - nx0] = True
                        lbl_o, n_o = ndimage.label(new_crop)
                        for k in range(1, n_o + 1):
                            cy_l, cx_l = np.nonzero(lbl_o == k)
                            if len(cy_l) >= 20:
                                zk = v_cur.depth_m[cy_l + ny0 + v0s, cx_l + nx0 + u0s].astype(np.float64)
                                outside_new_area_cm2 += float(((zk * zk) * area_scale_s).sum())
        else:
            # Moving-camera world-frame heightfield diff outside region!
            ws_prev_z, ws_prev_obs = build_world_heightfield(
                list(prev_rec.views.values()),
                bounds_xy_m=ws_xy,
                z_min_m=support_z - 0.04,
                z_max_m=support_z + 0.26,
                pitch_m=0.008,
            )
            ws_cur_z, ws_cur_obs = build_world_heightfield(
                list(cur_rec.views.values()),
                bounds_xy_m=ws_xy,
                z_min_m=support_z - 0.04,
                z_max_m=support_z + 0.26,
                pitch_m=0.008,
            )
            nx, ny = ws_prev_z.shape
            gx = wx0 + (np.arange(nx) + 0.5) * 0.008
            gy = wy0 + (np.arange(ny) + 0.5) * 0.008
            xx, yy = np.meshgrid(gx, gy, indexing="ij")
            out_reg = ~(
                (xx >= bx0 - 0.025)
                & (xx <= bx1 + 0.025)
                & (yy >= by0 - 0.025)
                & (yy <= by1 + 0.025)
            )
            ws_both = ws_prev_obs & ws_cur_obs & out_reg
            ws_delta = np.zeros_like(ws_cur_z)
            ws_delta[ws_both] = ws_cur_z[ws_both] - ws_prev_z[ws_both]
            vac_grid = ws_both & (ws_prev_z > support_z + 0.012) & (ws_cur_z < support_z + 0.010) & (-ws_delta > 0.012)
            lbl_v, n_v = ndimage.label(vac_grid)
            wf_cell_cm2 = (0.008 * 100.0) ** 2
            prim_prev = self._select_primary_camera(prev_rec)
            for k in range(1, n_v + 1):
                ixs, iys = np.where(lbl_v == k)
                area_c = float(len(ixs) * wf_cell_cm2)
                if area_c < 2.5:
                    continue
                xs_w = wx0 + (ixs + 0.5) * 0.008
                ys_w = wy0 + (iys + 0.5) * 0.008
                zs_w = ws_prev_z[ixs, iys]
                vacated_clusters.append(
                    SurfaceCluster3D(
                        cluster_id=f"vacated_wf_{len(vacated_clusters)}",
                        world_centroid_m=(float(xs_w.mean()), float(ys_w.mean()), float(zs_w.mean())),
                        world_bounds_m=(
                            float(xs_w.min()),
                            float(xs_w.max()),
                            float(ys_w.min()),
                            float(ys_w.max()),
                            float(zs_w.min()),
                            float(zs_w.max()),
                        ),
                        pixel_bbox=None,
                        area_cm2=area_c,
                        point_count=int(len(ixs)),
                        mean_lab=(0.0, 128.0, 128.0),
                        lab_hist=tuple([0.0] * 24),
                        source_camera=prim_prev,
                        source_observation_id=prev_rec.views[prim_prev].observation_id,
                    )
                )
            new_out_grid = ws_both & (ws_delta > 0.015) & (ws_cur_z > support_z + 0.012) & (ws_cur_z < support_z + 0.20)
            outside_new_area_cm2 = float(new_out_grid.sum() * wf_cell_cm2)

        return wf_in_area_cm2, wf_above_area_cm2, vacated_clusters, outside_new_area_cm2

    def assess_region_containment(
        self,
        entity_id: str,
        *,
        region_id: str,
        cursor: SceneCursor | None = None,
        compare_against_cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        identity_matcher: Callable[[SurfaceCluster3D, CalibratedCameraObservation, str], tuple[str, str]] | None = None,
        require_post_baseline: bool = True,
        supersedes_revision: int | None = None,
    ) -> SpatialRelationVerdict:
        """Assess whether ``entity_id`` is inside a concave container or resting on a support surface.

        Supports incremental revision comparisons via ``compare_against_cursor`` (for multi-object
        sequential placement), stationary + moving cameras via world-frame heightfield differencing,
        and fail-closed abstention with read-only ``ReobservationHint`` whenever occluded or stale.
        """
        region = self._regions.get(region_id)
        relation_name = (
            "on_support_surface"
            if (region is not None and region.mode == "support_surface")
            else "inside_region"
        )
        rec = self._resolve_record(cursor)
        ref_rec = self._resolve_record(compare_against_cursor) if compare_against_cursor is not None else self._baseline_record

        if rec is None or ref_rec is None:
            cur = self.store.snapshot().cursor
            return SpatialRelationVerdict(
                relation=relation_name,
                decision="unavailable",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="scene_not_initialized",
                missing_evidence=("baseline_scene_observation",),
                supersedes_revision=supersedes_revision,
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)

        if require_post_baseline and rec.cursor.revision <= ref_rec.cursor.revision:
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="post_baseline_observation_unavailable",
                missing_evidence=("post_baseline_rgbd",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("post_baseline_rgbd",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        (region.center_xy_m[0], region.center_xy_m[1], region.rim_z_m + 0.22) if region else None
                    ),
                    reason="Acquire post-action calibrated RGB-D before evaluating region occupancy.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_decision_window",
                metrics=fresh_metrics,
                missing_evidence=tuple(fresh_missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Acquire fresh calibrated RGB-D observations in the decision clock domain.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        self._verify_registered_depths(rec, active_cams)

        if region is None:
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="region_geometry_not_reconstructed",
                metrics=fresh_metrics,
                missing_evidence=("region_3d_geometry",),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        bx0, bx1, by0, by1 = region.outer_bounds_xy_m
        in_x0, in_x1, in_y0, in_y1 = region.interior_bounds_xy_m
        cx_b, cy_b = region.center_xy_m
        rim_z = region.rim_z_m
        support_z = region.support_plane_z_m
        inspect_xyz = (float(cx_b), float(cy_b), float(rim_z + 0.22))

        overhead_cam_z = max(
            [v.camera_position_m[2] for v in rec.views.values() if v.camera_role == "wrist"],
            default=rim_z + 0.30,
        )
        depth_h = max(0.03, rim_z - support_z)
        rim_margin = 0.015 if depth_h >= 0.10 else 0.045
        max_obj_z = (rim_z + rim_margin) if region.mode == "concave_container" else (rim_z + 0.20)
        min_obj_z = (support_z + 0.010) if region.mode == "concave_container" else (rim_z + 0.008)

        # Compute total valid observed 3D area over the region across ALL current cameras so
        # completely occluded / zero-depth frames NEVER falsely trigger "empty interior -> no"!
        cur_region_z, cur_region_obs = build_world_heightfield(
            list(rec.views.values()),
            bounds_xy_m=region.outer_bounds_xy_m,
            z_min_m=support_z - 0.05,
            z_max_m=max_obj_z + 0.25,
            pitch_m=0.005,
        )
        region_observed_area_cm2 = float(cur_region_obs.sum() * 0.25)

        if region_observed_area_cm2 < 20.0:
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="region_depth_occluded_or_missing",
                metrics={**fresh_metrics, "region_observed_area_cm2": region_observed_area_cm2},
                missing_evidence=("region_valid_depth",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("region_valid_depth",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=inspect_xyz,
                    reason="Reposition camera to obtain valid depth over the target region.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Check perimeter rim persistence for concave containers: if the container itself was
        # bumped/displaced out of its baseline footprint, never falsely report containment!
        rim_persistence_frac: float | None = None
        if region.mode == "concave_container" and region_id in self._region_baseline_heightfields:
            bz_reg, bo_reg = self._region_baseline_heightfields[region_id]
            if bz_reg.shape == cur_region_z.shape:
                nx_r, ny_r = bz_reg.shape
                ix_g, iy_g = np.meshgrid(np.arange(nx_r), np.arange(ny_r), indexing="ij")
                wx_g = bx0 + ix_g * 0.005
                wy_g = by0 + iy_g * 0.005
                span_x = max(0.05, bx1 - bx0)
                span_y = max(0.05, by1 - by0)
                perim_band = (np.abs(wx_g - cx_b) > span_x * 0.34) | (np.abs(wy_g - cy_b) > span_y * 0.34)
                rim_thresh = support_z + 0.55 * depth_h
                base_rim = perim_band & bo_reg & (bz_reg >= rim_thresh)
                both_rim = base_rim & cur_region_obs
                if int(both_rim.sum()) >= 30:
                    still_rim = both_rim & (cur_region_z >= rim_thresh - 0.025)
                    rim_persistence_frac = float(still_rim.sum() / both_rim.sum())
                    if rim_persistence_frac < 0.55:
                        verdict = SpatialRelationVerdict(
                            relation=relation_name,
                            decision="unknown",
                            entity_id=entity_id,
                            related_id=region_id,
                            scene_cursor=rec.cursor,
                            supporting_observations=supporting,
                            decision_ns=decision_ns,
                            decision_clock_id=decision_clock_id,
                            freshness_status=fresh_status,
                            reason="region_boundary_shifted_or_displaced_since_baseline",
                            metrics={
                                **fresh_metrics,
                                "region_observed_area_cm2": region_observed_area_cm2,
                                "rim_persistence_fraction": rim_persistence_frac,
                            },
                            missing_evidence=("relocalized_region_geometry",),
                            reobservation_hint=ReobservationHint(
                                missing_evidence=("relocalized_region_geometry",),
                                target_entity_id=entity_id,
                                region_id=region_id,
                                recommended_camera_role="static",
                                recommended_camera_id=self._select_primary_camera(rec),
                                recommended_viewpoint_xyz_m=inspect_xyz,
                                reason="Container walls shifted since baseline; relocalize container before adjudicating containment.",
                            ),
                            supersedes_revision=supersedes_revision,
                        )
                        self._history_verdicts.append(verdict)
                        return verdict

        # 1. Stationary overview camera registered depth-diff (when available)
        shared_static = [
            cam
            for cam in rec.views
            if cam in ref_rec.views
            and rec.views[cam].calibration_id == ref_rec.views[cam].calibration_id
            and rec.views[cam].camera_role != "wrist"
        ]
        static_in_area_cm2 = 0.0
        static_above_area_cm2 = 0.0
        static_in_z50: float | None = None
        static_in_lab: tuple[tuple[float, float, float], tuple[float, ...]] | None = None
        static_prev_view: CalibratedCameraObservation | None = None

        if shared_static:
            cam = shared_static[0]
            v_prev = ref_rec.views[cam]
            v_cur = rec.views[cam]
            static_prev_view = v_prev
            reg_col_aabb = (
                float(bx0 + 0.015),
                float(bx1 - 0.015),
                float(by0 + 0.015),
                float(by1 - 0.015),
                float(min_obj_z - 0.04),
                float(max(max_obj_z, overhead_cam_z) + 0.05),
            )
            roi_st = v_cur.project_aabb_to_pixel_roi(reg_col_aabb, pad_px=4)
            if roi_st is not None:
                v0st, v1st, u0st, u1st = roi_st
                val_p_r = v_prev.effective_valid_roi(v0st, v1st, u0st, u1st)
                val_c_r = v_cur.effective_valid_roi(v0st, v1st, u0st, u1st)
                added_r = val_p_r & val_c_r & ((v_prev.depth_m[v0st:v1st, u0st:u1st] - v_cur.depth_m[v0st:v1st, u0st:u1st]) > 0.012)
                vs_l, us_l = np.nonzero(added_r)
                if len(vs_l) > 0:
                    vs_a, us_a = vs_l + v0st, us_l + u0st
                    pts_st = v_cur.backproject_pixels(vs_a, us_a)
                    fx_c, fy_c, _, _ = v_cur.intrinsics_tuple
                    zc_a = v_cur.depth_m[vs_a, us_a].astype(np.float64)
                    pa_st = (zc_a * zc_a) * (1e4 / (fx_c * fy_c))
                    in_col_m = (
                        (pts_st[:, 0] >= bx0 + 0.015)
                        & (pts_st[:, 0] <= bx1 - 0.015)
                        & (pts_st[:, 1] >= by0 + 0.015)
                        & (pts_st[:, 1] <= by1 - 0.015)
                    )
                    new_in_m = in_col_m & (pts_st[:, 2] > min_obj_z) & (pts_st[:, 2] < max_obj_z)
                    new_ab_m = in_col_m & (pts_st[:, 2] >= max_obj_z) & (pts_st[:, 2] < overhead_cam_z - 0.060)
                    if new_in_m.any():
                        static_in_area_cm2 = float(pa_st[new_in_m].sum())
                        static_in_z50 = float(np.median(pts_st[new_in_m, 2]))
                        if int(np.sum(new_in_m)) >= 20:
                            static_in_lab = compute_lab_signature(v_cur.rgb[vs_a[new_in_m], us_a[new_in_m]])
                    if new_ab_m.any():
                        static_above_area_cm2 = float(pa_st[new_ab_m].sum())

        # 2. World-frame heightfield diff (works for BOTH static and moving cameras!)
        wf_in_area_cm2, wf_above_area_cm2, vacated_clusters, outside_new_area_cm2 = self._compute_world_region_changes(
            ref_rec, rec, region
        )

        # Effective below-rim / on-surface interior gain: fuse stationary depth-diff with multi-view
        # world-frame heightfield delta so objects placed behind a near container wall are still verified
        # by an overhead/mobile view!
        eff_in_area_cm2 = max(static_in_area_cm2, wf_in_area_cm2)
        eff_above_area_cm2 = static_above_area_cm2 if shared_static else wf_above_area_cm2

        # 3. Corroborate with overhead / close-up wrist or mobile camera looking into the region
        overhead_sees_region = False
        w_core_area_cm2 = 0.0
        w_elev_area_cm2 = 0.0
        w_delta_area_cm2 = 0.0
        w_high_area_cm2 = 0.0
        w_obj_z_range: tuple[float, float] | None = None
        w_placed_lab: tuple[tuple[float, float, float], tuple[float, ...]] | None = None
        base_hf = self._region_baseline_heightfields.get(region_id)

        mobile_cams = [c for c, v in rec.views.items() if v.camera_role in ("wrist", "mobile")]
        if mobile_cams:
            v_w = rec.views[mobile_cams[0]]
            half_x = max(0.04, 0.5 * (in_x1 - in_x0))
            half_y = max(0.04, 0.5 * (in_y1 - in_y0))
            mob_aabb = (
                float(cx_b - half_x),
                float(cx_b + half_x),
                float(cy_b - half_y),
                float(cy_b + half_y),
                float(support_z - 0.05),
                float(max(max_obj_z + 0.25, overhead_cam_z)),
            )
            roi_m = v_w.project_aabb_to_pixel_roi(mob_aabb, pad_px=4)
            if roi_m is not None:
                v0m, v1m, u0m, u1m = roi_m
                pts_m, vs_m, us_m = v_w.backproject_roi(v0m, v1m, u0m, u1m)
                if len(pts_m) > 0:
                    fx_m, fy_m, _, _ = v_w.intrinsics_tuple
                    zm = v_w.depth_m[vs_m, us_m].astype(np.float64)
                    pa_m = (zm * zm) * (1e4 / (fx_m * fy_m))
                    w_core_m = (np.abs(pts_m[:, 0] - cx_b) <= half_x) & (np.abs(pts_m[:, 1] - cy_b) <= half_y)
                    if w_core_m.any():
                        w_core_area_cm2 = float(pa_m[w_core_m].sum())
                        overhead_sees_region = w_core_area_cm2 >= (40.0 if depth_h >= 0.10 else 20.0)
                    if overhead_sees_region:
                        elev_lo = (support_z + (0.030 if depth_h >= 0.10 else 0.015)) if region.mode == "concave_container" else (rim_z + 0.008)
                        elev_hi = (rim_z + (0.030 if depth_h >= 0.10 else 0.065)) if region.mode == "concave_container" else (rim_z + 0.22)
                        w_elev_m = w_core_m & (pts_m[:, 2] > elev_lo) & (pts_m[:, 2] < elev_hi)
                        w_high_m = w_core_m & (pts_m[:, 2] >= elev_hi) & (pts_m[:, 2] < overhead_cam_z - 0.050)
                        w_elev_area_cm2 = float(pa_m[w_elev_m].sum()) if w_elev_m.any() else 0.0
                        w_high_area_cm2 = float(pa_m[w_high_m].sum()) if w_high_m.any() else 0.0
                        # Also compute net height gain over the baseline region heightfield (filters out empty wrinkled liners!)
                        if base_hf is not None:
                            if w_elev_m.any():
                                bz_grid, bo_grid = base_hf
                                pe = pts_m[w_elev_m]
                                pa_e = pa_m[w_elev_m]
                                ix = np.floor((pe[:, 0] - bx0) / 0.005).astype(int)
                                iy = np.floor((pe[:, 1] - by0) / 0.005).astype(int)
                                in_g = (ix >= 0) & (ix < bz_grid.shape[0]) & (iy >= 0) & (iy < bz_grid.shape[1])
                                if in_g.any():
                                    bz = bz_grid[ix[in_g], iy[in_g]]
                                    bo = bo_grid[ix[in_g], iy[in_g]]
                                    gained = (~bo) | ((pe[in_g, 2] - bz) > 0.015)
                                    w_delta_area_cm2 = float(pa_e[in_g][gained].sum())
                        else:
                            w_delta_area_cm2 = w_elev_area_cm2
                        if w_elev_area_cm2 >= 8.0 and w_elev_m.any():
                            zs_e = pts_m[w_elev_m, 2]
                            w_obj_z_range = (float(np.percentile(zs_e, 10)), float(np.percentile(zs_e, 90)))
                            w_placed_lab = compute_lab_signature(v_w.rgb[vs_m[w_elev_m], us_m[w_elev_m]])
        else:
            # No separate mobile camera (e.g., single-camera/head-camera robot) -> rely on world-frame observation coverage
            z_cur, obs_cur = build_world_heightfield(
                list(rec.views.values()),
                bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
                z_min_m=support_z - 0.04,
                z_max_m=max_obj_z + 0.10,
                pitch_m=0.005,
            )
            w_core_area_cm2 = float(obs_cur.sum() * 0.25)
            overhead_sees_region = w_core_area_cm2 >= 30.0
            w_elev_area_cm2 = wf_in_area_cm2
            w_delta_area_cm2 = wf_in_area_cm2
            w_high_area_cm2 = wf_above_area_cm2
            if static_in_z50 is None and obs_cur.any():
                elev_cells = obs_cur & (z_cur > min_obj_z) & (z_cur <= max_obj_z)
                if elev_cells.any():
                    static_in_z50 = float(np.median(z_cur[elev_cells]))

        # Check bound entity continuity if registered, AND determine whether its verified
        # 3D position (including after `mark_entity_relocated(..., verify=True)` or rebinding!)
        # currently lies INSIDE or OUTSIDE `region`!
        bound_status: str | None = None
        bound_reason: str | None = None
        bound_cur_xyz: tuple[float, float, float] | None = None
        bound_metrics: dict[str, Any] = {}
        if entity_id in self._bound_entities:
            bound_status, bound_reason, _, _, bound_cur_xyz, bound_metrics = self._evaluate_bound_entity(rec, entity_id)

        def _point_inside_region_3d(pt_xyz: tuple[float, float, float] | None) -> bool:
            if pt_xyz is None:
                return False
            px, py, pz = float(pt_xyz[0]), float(pt_xyz[1]), float(pt_xyz[2])
            if not (np.isfinite(px) and np.isfinite(py) and np.isfinite(pz)):
                return False
            if region.mode == "concave_container":
                in_xy = (in_x0 - 0.012 <= px <= in_x1 + 0.012) and (in_y0 - 0.012 <= py <= in_y1 + 0.012)
                in_z = (support_z - 0.012 <= pz <= rim_z + rim_margin)
                return bool(in_xy and in_z)
            in_xy = (bx0 - 0.012 <= px <= bx1 + 0.012) and (by0 - 0.012 <= py <= by1 + 0.012)
            in_z = (rim_z - 0.012 <= pz <= max_obj_z)
            return bool(in_xy and in_z)

        lc_rec = rec.snapshot.entity_lifecycles.get(entity_id)
        effective_bound_xyz: tuple[float, float, float] | None = (
            bound_cur_xyz
            if bound_cur_xyz is not None
            else (self._bound_entities[entity_id].world_xyz_m if entity_id in self._bound_entities else None)
        )
        bound_inside_region = _point_inside_region_3d(effective_bound_xyz)

        appearance_sim: float | None = None
        if len(vacated_clusters) == 1:
            sims: list[float] = []
            if static_in_lab is not None:
                sims.append(lab_appearance_similarity(vacated_clusters[0].mean_lab, vacated_clusters[0].lab_hist, static_in_lab[0], static_in_lab[1]))
            if w_placed_lab is not None:
                sims.append(lab_appearance_similarity(vacated_clusters[0].mean_lab, vacated_clusters[0].lab_hist, w_placed_lab[0], w_placed_lab[1]))
            if sims:
                appearance_sim = float(max(sims))

        metrics: dict[str, Any] = {
            **fresh_metrics,
            "region_mode": region.mode,
            "support_plane_z_m": support_z,
            "rim_z_m": rim_z,
            "static_inside_area_cm2": static_in_area_cm2,
            "static_above_rim_area_cm2": static_above_area_cm2,
            "world_heightfield_inside_delta_cm2": wf_in_area_cm2,
            "world_heightfield_above_delta_cm2": wf_above_area_cm2,
            "inside_z50_m": static_in_z50,
            "overhead_sees_region": overhead_sees_region,
            "overhead_core_area_cm2": w_core_area_cm2,
            "overhead_elevated_area_cm2": w_elev_area_cm2,
            "overhead_delta_above_baseline_cm2": w_delta_area_cm2,
            "overhead_high_above_rim_area_cm2": w_high_area_cm2,
            "overhead_object_z_range_m": w_obj_z_range,
            "vacated_surface_clusters": len(vacated_clusters),
            "outside_new_area_cm2": outside_new_area_cm2,
            "bound_entity_status": bound_status,
            "bound_entity_reason": bound_reason,
            "bound_inside_region": bound_inside_region,
            "bound_world_xyz_m": [round(float(v), 5) for v in effective_bound_xyz] if effective_bound_xyz is not None else None,
            "lifecycle_state": lc_rec.state if lc_rec is not None else None,
            "appearance_similarity": appearance_sim,
            "compare_against_revision": ref_rec.cursor.revision,
        }

        # --- FAIL-CLOSED EVIDENCE-FIRST DECISION LOGIC ---

        # Case 1: Bound (or relocated-verified) entity is confirmed stationary in the CURRENT calibrated frame!
        # Distinguish whether its verified 3D coordinate lies INSIDE vs OUTSIDE `region` (prevents falsely
        # returning `no` after `mark_entity_relocated(..., verify=True)` or rebinding inside the target region!).
        if bound_status == "stationary":
            if bound_inside_region:
                reason_in = (
                    "relocated_verified_entity_confirmed_inside_region"
                    if (lc_rec is not None and lc_rec.state == "relocated_verified")
                    else "bound_entity_confirmed_stationary_inside_region"
                )
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="yes",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=reason_in,
                    metrics={**metrics, **bound_metrics},
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="no",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="requested_entity_confirmed_stationary_outside_region",
                metrics={**metrics, **bound_metrics},
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 1a: Bound/relocated entity inside `region` is currently OCCLUDED / UNOBSERVED ->
        # fail-closed `unknown` + ReobservationHint (NEVER fabricate `yes`, NEVER falsely claim empty `no`!).
        if bound_inside_region and bound_status in ("occluded", "unknown"):
            hint_xyz = (
                (effective_bound_xyz[0], effective_bound_xyz[1], max(effective_bound_xyz[2], rim_z) + 0.22)
                if effective_bound_xyz is not None
                else inspect_xyz
            )
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="bound_entity_inside_region_occluded_or_unobserved",
                metrics={**metrics, **bound_metrics},
                missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=hint_xyz,
                    reason="Bound entity inside target region is occluded; acquire unoccluded viewpoint before adjudicating containment.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 1b: Entity was freshly verified as `relocated_verified` at this exact revision (`age_revisions == 0`)
        # directly inside `region` (even if no prior pixel patch was bound); never fires for unverified/occluded states.
        if (
            entity_id not in self._bound_entities
            and lc_rec is not None
            and lc_rec.state == "relocated_verified"
            and lc_rec.age_revisions == 0
            and lc_rec.fov_status == "in_fov"
            and _point_inside_region_3d(lc_rec.world_xyz_m)
        ):
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="yes",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="relocated_verified_entity_confirmed_inside_region",
                metrics={**metrics, "relocated_world_xyz_m": [round(float(v), 5) for v in lc_rec.world_xyz_m]},
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 2: Region has NO new interior height gain AND no object departed support plane -> NO!
        if eff_in_area_cm2 < 3.0 and wf_in_area_cm2 < 6.0 and len(vacated_clusters) == 0 and (
            not overhead_sees_region or w_delta_area_cm2 < 10.0
        ):
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="no",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="region_interior_unchanged_and_no_surface_object_moved",
                metrics=metrics,
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 3: Suspended ABOVE rim (concave container) with empty/near-empty interior below -> NO!
        # Use exact sub-pixel static_in_area_cm2 when a stationary camera is present (avoids 5mm grid dilation).
        in_area_for_suspended = static_in_area_cm2 if shared_static else wf_in_area_cm2
        if region.mode == "concave_container" and (
            (eff_above_area_cm2 >= 30.0 and in_area_for_suspended < 8.0)
            or (w_high_area_cm2 >= 12.0 and in_area_for_suspended < 8.0)
        ):
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="no",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="object_measured_suspended_above_region_rim_with_empty_interior",
                metrics=metrics,
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Case 4: Object vacated initial support, region shows NO net 3D height gain above baseline
        # (even if an empty concave container has a wrinkled liner!), AND object appeared outside or interior is observed empty -> NO!
        interior_unchanged = eff_in_area_cm2 < 4.0 and wf_in_area_cm2 < 6.0
        if (len(vacated_clusters) >= 1 or bound_status == "vacated") and interior_unchanged:
            if outside_new_area_cm2 >= 6.0 or (overhead_sees_region and w_delta_area_cm2 < 10.0):
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="no",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="entity_vacated_initial_support_but_region_interior_observed_unchanged_or_dropped_outside",
                    metrics=metrics,
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict

        # Case 5: Confirm strong 3D occupancy inside container (below rim) or on support surface!
        if region.mode == "concave_container":
            z50_max = rim_z + (0.008 if depth_h >= 0.10 else 0.040)
            min_in_area = 8.0 if depth_h >= 0.10 else 6.0
            min_elev_area = 14.0 if depth_h >= 0.10 else 8.0
            interior_3d_confirmed = (
                eff_in_area_cm2 >= min_in_area
                and (static_in_z50 is None or static_in_z50 <= z50_max)
                and overhead_sees_region
                and w_elev_area_cm2 >= min_elev_area
                and w_high_area_cm2 < 10.0
            )
        else:
            # Flat support surface (plate, stove, tabletop zone): positive height gain resting on surface!
            interior_3d_confirmed = (
                max(eff_in_area_cm2, wf_in_area_cm2) >= 6.0
                and overhead_sees_region
                and w_elev_area_cm2 >= 6.0
            )

        if not interior_3d_confirmed:
            missing: list[str] = []
            if not overhead_sees_region:
                missing.append("overhead_region_interior_view")
            if eff_in_area_cm2 < 8.0:
                missing.append("below_rim_3d_surface_evidence")
            if w_high_area_cm2 >= 10.0:
                missing.append("rim_clearance_disambiguation")
            if not missing:
                missing.append("region_boundary_corroboration")
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="insufficient_3d_interior_evidence_requiring_reobservation",
                metrics=metrics,
                missing_evidence=tuple(missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(missing),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=inspect_xyz,
                    reason="Position camera directly above region center to measure 3D surface elevation relative to boundary.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # 3D region occupancy is confirmed! Now verify ENTITY IDENTITY continuity!
        if entity_id in self._bound_entities:
            if bound_status == "vacated":
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="yes",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="bound_entity_vacated_initial_support_and_3d_region_occupancy_confirmed",
                    metrics={**metrics, **bound_metrics},
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict
            b_xyz = self._bound_entities[entity_id].world_xyz_m
            verdict = SpatialRelationVerdict(
                relation=relation_name,
                decision="unknown",
                entity_id=entity_id,
                related_id=region_id,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="region_occupied_but_bound_entity_departure_occluded",
                metrics={**metrics, **bound_metrics},
                missing_evidence=("unoccluded_initial_entity_support_view",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("unoccluded_initial_entity_support_view",),
                    target_entity_id=entity_id,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(b_xyz[0], b_xyz[1], max(b_xyz[2], rim_z) + 0.20),
                    reason="Inspect initial entity support location to verify it vacated.",
                ),
                supersedes_revision=supersedes_revision,
            )
            self._history_verdicts.append(verdict)
            return verdict

        # Unbound query: require exact 1-object departure + caller-supplied semantic identity matcher!
        if len(vacated_clusters) == 1 and identity_matcher is not None:
            vac = vacated_clusters[0]
            ref_view = static_prev_view if static_prev_view is not None else ref_rec.views[self._select_primary_camera(ref_rec)]
            id_dec, id_reason = identity_matcher(vac, ref_view, entity_id)
            metrics["initial_view_identity_decision"] = id_dec
            metrics["initial_view_identity_reason"] = id_reason
            if id_dec == "yes":
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="yes",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=f"3d_region_occupancy_and_initial_vacated_identity_confirmed: {id_reason}",
                    metrics=metrics,
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict
            if id_dec == "no":
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="no",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=f"wrong_entity_moved_into_region: {id_reason}",
                    metrics=metrics,
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict
            if id_dec == "unavailable":
                verdict = SpatialRelationVerdict(
                    relation=relation_name,
                    decision="unavailable",
                    entity_id=entity_id,
                    related_id=region_id,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason=f"identity_matcher_unavailable: {id_reason}",
                    metrics=metrics,
                    missing_evidence=("entity_identity_verification",),
                    supersedes_revision=supersedes_revision,
                )
                self._history_verdicts.append(verdict)
                return verdict

        verdict = SpatialRelationVerdict(
            relation=relation_name,
            decision="unknown",
            entity_id=entity_id,
            related_id=region_id,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="region_occupied_but_entity_identity_unverified",
            metrics=metrics,
            missing_evidence=("entity_identity_binding",),
            reobservation_hint=ReobservationHint(
                missing_evidence=("entity_identity_binding",),
                target_entity_id=entity_id,
                region_id=region_id,
                recommended_camera_role="wrist",
                recommended_camera_id=self._select_mobile_camera_id(rec),
                recommended_viewpoint_xyz_m=(float(cx_b - 0.08), float(cy_b), float(rim_z + 0.16)),
                reason="Inspect placed entity from an angled side view or bind entity identity at baseline.",
            ),
            supersedes_revision=supersedes_revision,
        )
        self._history_verdicts.append(verdict)
        return verdict

    def find_free_space_in_region(
        self,
        region_id: str,
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        min_clearance_m: float = 0.025,
        require_post_baseline: bool = True,
        packing_slots: int = 1,
    ) -> RegionClearanceVerdict:
        """Find a freshly certified free-space interior point inside ``region_id``.

        Purely geometric: fuses current calibrated RGB-D occupancy inside the region and
        certifies candidate points using ``SpatialSnapshot.free_space_at_points``. Never
        guesses when occluded, stale, or without a fresh post-baseline observation.
        """
        rec = self._resolve_record(cursor)
        region = self._regions.get(region_id)
        if rec is None or region is None:
            cur = self.store.snapshot().cursor
            return RegionClearanceVerdict(
                ok=False,
                decision="unavailable",
                region_id=region_id,
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="scene_or_region_not_initialized",
                missing_evidence=("scene_and_region_geometry",),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return RegionClearanceVerdict(
                ok=False,
                decision="unknown",
                region_id=region_id,
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_clearance_query",
                missing_evidence=tuple(fresh_missing),
                metrics=fresh_metrics,
            )

        if require_post_baseline and self._baseline_record is not None and rec.cursor.revision <= self._baseline_record.cursor.revision:
            return RegionClearanceVerdict(
                ok=False,
                decision="unknown",
                region_id=region_id,
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="stale",
                reason="no_new_observation_since_baseline",
                missing_evidence=("fresh_calibrated_rgbd",),
                metrics=fresh_metrics,
            )

        self._verify_registered_depths(rec, active_cams)

        in_x0, in_x1, in_y0, in_y1 = region.interior_bounds_xy_m
        cx_b, cy_b = region.center_xy_m
        rim_z = region.rim_z_m
        support_z = region.support_plane_z_m

        # Order cameras: close/wrist cameras first (when looking into region), then overview cameras
        obs_cams = sorted(active_cams, key=lambda c: 0 if rec.views[c].camera_role in ("wrist", "mobile") else 1)

        step_m = 0.010
        xs_grid = np.arange(in_x0 + 0.010, in_x1 - 0.009, step_m)
        ys_grid = np.arange(in_y0 + 0.010, in_y1 - 0.009, step_m)
        if len(xs_grid) < 2 or len(ys_grid) < 2:
            xs_grid = np.array([cx_b])
            ys_grid = np.array([cy_b])
        gx, gy = np.meshgrid(xs_grid, ys_grid, indexing="ij")
        cand_xy = np.column_stack([gx.ravel(), gy.ravel()])

        overhead_cam_z = max(
            [v.camera_position_m[2] for v in rec.views.values() if v.camera_role == "wrist"],
            default=rim_z + 0.30,
        )
        occ_z_lo = (support_z + 0.032) if region.mode == "concave_container" else (rim_z + 0.012)
        occ_z_hi = min(rim_z + 0.045, overhead_cam_z - 0.08) if region.mode == "concave_container" else (rim_z + 0.18)

        occ_pts_list = []
        base_hf = self._region_baseline_heightfields.get(region_id)
        bx0, _, by0, _ = region.outer_bounds_xy_m
        for cam in obs_cams:
            view = rec.views[cam]
            pw = view.depth_to_world()
            val = view.effective_valid_mask()
            m = (
                val
                & (pw[..., 0] >= in_x0)
                & (pw[..., 0] <= in_x1)
                & (pw[..., 1] >= in_y0)
                & (pw[..., 1] <= in_y1)
                & (pw[..., 2] > occ_z_lo)
                & (pw[..., 2] < occ_z_hi)
            )
            if m.any():
                pts_m = pw[m]
                # Filter out static baseline interior structure (e.g. empty cloth liner folds)
                # using the baseline region heightfield when available!
                if base_hf is not None and require_post_baseline:
                    bz_grid, bo_grid = base_hf
                    ix = np.floor((pts_m[:, 0] - bx0) / 0.005).astype(int)
                    iy = np.floor((pts_m[:, 1] - by0) / 0.005).astype(int)
                    in_g = (ix >= 0) & (ix < bz_grid.shape[0]) & (iy >= 0) & (iy < bz_grid.shape[1])
                    keep = np.zeros(len(pts_m), dtype=bool)
                    if in_g.any():
                        idx_g = np.where(in_g)[0]
                        bz = bz_grid[ix[idx_g], iy[idx_g]]
                        bo = bo_grid[ix[idx_g], iy[idx_g]]
                        is_placed = (bo & ((pts_m[idx_g, 2] - bz) > 0.015)) | ((~bo) & (pts_m[idx_g, 2] > support_z + 0.050))
                        keep[idx_g[is_placed]] = True
                    pts_m = pts_m[keep]
                elif not require_post_baseline and region.mode == "concave_container":
                    # At initial baseline (empty container), ignore low floor/liner (< support_z + 0.050)
                    pts_m = pts_m[pts_m[:, 2] > support_z + 0.050]
                if len(pts_m) > 0:
                    occ_pts_list.append(pts_m)
        occ_pts = np.concatenate(occ_pts_list, axis=0) if occ_pts_list else np.zeros((0, 3), dtype=np.float64)

        z_target = (rim_z - 0.020) if region.mode == "concave_container" else (rim_z + 0.020)
        z_entry = (rim_z + 0.025) if region.mode == "concave_container" else (rim_z + 0.065)
        target_pts_world = np.column_stack([cand_xy[:, 0], cand_xy[:, 1], np.full(len(cand_xy), z_target)])
        entry_pts_world = np.column_stack([cand_xy[:, 0], cand_xy[:, 1], np.full(len(cand_xy), z_entry)])

        free_by_cam: dict[str, np.ndarray] = {}
        entry_free_by_cam: dict[str, np.ndarray] = {}
        for cam in obs_cams:
            view = rec.views[cam]
            cam_depth = rec.depth_for_query(cam)
            fs_t = rec.snapshot.free_space_at_points(
                cam,
                view.observation_id,
                view.world_to_optical(target_pts_world),
                cam_depth,
                minimum_depth_m=max(0.05, view.min_depth_m),
                maximum_depth_m=view.max_depth_m,
                uncertainty_m=0.015,
            )
            fs_e = rec.snapshot.free_space_at_points(
                cam,
                view.observation_id,
                view.world_to_optical(entry_pts_world),
                cam_depth,
                minimum_depth_m=max(0.05, view.min_depth_m),
                maximum_depth_m=view.max_depth_m,
                uncertainty_m=0.015,
            )
            free_by_cam[cam] = np.array([s["status"] == "observed_free" for s in fs_t["samples"]], dtype=bool)
            entry_free_by_cam[cam] = np.array([s["status"] == "observed_free" for s in fs_e["samples"]], dtype=bool)

        best_idx = -1
        best_score = -1e9
        best_clearance = 0.0
        best_cam: str | None = None
        # When multiple objects (packing_slots >= 2) are planned for the same region, bias
        # placement toward a safe off-center interior slot (still requiring >= 2.5cm clearance
        # from walls and existing objects) so the opposite half remains open for remaining objects!
        span_x = max(0.04, in_x1 - in_x0)
        span_y = max(0.04, in_y1 - in_y0)
        if packing_slots >= 2:
            # Bias cleanly into one safe interior half (keeping >= 2.5cm clearance from walls
            # and any existing object) so the opposite half stays wide open for subsequent objects!
            pref_x = cx_b - 0.16 * span_x
            pref_y = cy_b + 0.24 * span_y
        else:
            pref_x, pref_y = cx_b, cy_b

        for idx in range(len(cand_xy)):
            cert_cam = None
            for cam in obs_cams:
                if free_by_cam[cam][idx] and entry_free_by_cam[cam][idx]:
                    cert_cam = cam
                    break
            if cert_cam is None:
                continue
            px, py = float(cand_xy[idx, 0]), float(cand_xy[idx, 1])
            wall_margin = min(px - in_x0, in_x1 - px, py - in_y0, in_y1 - py)
            obj_dist = float(np.min(np.hypot(occ_pts[:, 0] - px, occ_pts[:, 1] - py))) if len(occ_pts) > 0 else 0.10
            clearance = min(wall_margin, obj_dist)
            if packing_slots >= 2:
                if clearance < max(min_clearance_m, 0.025):
                    continue
                pref_dist = float(np.hypot(px - pref_x, py - pref_y))
                score = -pref_dist + 0.15 * clearance
            else:
                center_dist = float(np.hypot(px - pref_x, py - pref_y))
                score = clearance - 0.15 * center_dist
            if score > best_score:
                best_score = score
                best_clearance = clearance
                best_idx = idx
                best_cam = cert_cam

        if best_idx < 0 or best_cam is None or best_clearance < min_clearance_m:
            return RegionClearanceVerdict(
                ok=False,
                decision="unknown",
                region_id=region_id,
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=float(best_clearance) if best_idx >= 0 else None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="no_verified_free_clearance_in_region",
                missing_evidence=("region_free_interior_clearance",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=("region_free_interior_clearance",),
                    target_entity_id=None,
                    region_id=region_id,
                    recommended_camera_role="wrist",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(float(cx_b), float(cy_b), float(rim_z + 0.24)),
                    reason="Position camera directly above region interior to inspect unobstructed clearance.",
                ),
                metrics={
                    **fresh_metrics,
                    "candidate_count": len(cand_xy),
                    "occupied_interior_points": len(occ_pts),
                    "best_clearance_m": float(best_clearance) if best_idx >= 0 else 0.0,
                },
            )

        dest_xyz = (float(cand_xy[best_idx, 0]), float(cand_xy[best_idx, 1]), float(z_target))
        cert_view = rec.views[best_cam]
        proj = cert_view.project_world_to_pixel(dest_xyz)
        u_d = int(np.clip(np.rint(proj[0]), 0, cert_view.image_width - 1)) if proj is not None else 0
        v_d = int(np.clip(np.rint(proj[1]), 0, cert_view.image_height - 1)) if proj is not None else 0
        return RegionClearanceVerdict(
            ok=True,
            decision="yes",
            region_id=region_id,
            point_xyz_m=dest_xyz,
            certifying_camera_id=best_cam,
            pixel_uv=(u_d, v_d),
            clearance_m=float(best_clearance),
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="verified_free_space_clearance_in_region",
            metrics={
                **fresh_metrics,
                "candidate_count": len(cand_xy),
                "occupied_interior_points": len(occ_pts),
                "certifying_camera": best_cam,
                "certified_free_candidates": int(sum(free_by_cam[best_cam] & entry_free_by_cam[best_cam])),
                "rim_z_m": rim_z,
                "target_z_m": z_target,
            },
        )

    def _compute_cavity_visibility(
        self,
        views: Mapping[str, CalibratedCameraObservation],
        grid_xy: np.ndarray,
        obs_cavity_flat: np.ndarray,
        *,
        floor_z_m: float,
        occluder_margin_m: float = 0.025,
    ) -> tuple[np.ndarray, list[str | None]]:
        """Return ``(visible_mask, certifying_cam_per_point)`` over interior cavity XY points.

        A cavity cell is visible iff either a valid non-robot surface sample landed inside the
        cavity height range (``obs_cavity_flat``) OR an active camera ray reaches down to
        ``floor_z_m + 0.01`` unobstructed by any closer external occluder.
        """
        n_pts = len(grid_xy)
        visible = np.asarray(obs_cavity_flat, dtype=bool).copy()
        cert_cam: list[str | None] = [None] * n_pts
        if n_pts == 0 or not views:
            return visible, cert_cam

        probes = np.column_stack([grid_xy[:, 0], grid_xy[:, 1], np.full(n_pts, float(floor_z_m) + 0.010, dtype=np.float64)])
        ordered_cams = sorted(views.keys(), key=lambda c: 0 if views[c].camera_role in ("wrist", "mobile") else 1)
        for cid in ordered_cams:
            view = views[cid]
            opt = view.world_to_optical(probes)
            zp = opt[:, 2]
            fx, fy, cx, cy = view.intrinsics_tuple
            in_front = np.isfinite(zp) & (zp > view.min_depth_m) & (zp < view.max_depth_m)
            if not np.any(in_front):
                continue
            idx = np.flatnonzero(in_front)
            u = np.rint(opt[idx, 0] * fx / zp[idx] + cx).astype(np.intp)
            v = np.rint(opt[idx, 1] * fy / zp[idx] + cy).astype(np.intp)
            h_img, w_img = view.depth_m.shape
            in_img = (u >= 0) & (u < w_img) & (v >= 0) & (v < h_img)
            if not np.any(in_img):
                continue
            idx = idx[in_img]
            u = u[in_img]
            v = v[in_img]
            z_meas = view.depth_m[v, u].astype(np.float64)
            valid = np.isfinite(z_meas) & (z_meas >= view.min_depth_m) & (z_meas <= view.max_depth_m)
            if view.valid_mask is not None:
                valid &= view.valid_mask[v, u]
            if view.exclude_mask is not None:
                valid &= ~view.exclude_mask[v, u]
            # Ray reaches cavity floor unobstructed (not blocked by a closer external occluder)
            ray_clear = valid & (z_meas >= (zp[idx] - float(occluder_margin_m)))
            # Mark certifying camera for both directly observed cavity cells and clear rays
            for k_i in idx[ray_clear]:
                visible[k_i] = True
                if cert_cam[k_i] is None:
                    cert_cam[k_i] = cid
            for k_i in idx[valid]:
                if visible[k_i] and cert_cam[k_i] is None:
                    cert_cam[k_i] = cid
        return visible, cert_cam

    def propose_drop_slots(
        self,
        region_id: str,
        *,
        item_footprint_xy_m: Sequence[float] | None = None,
        item_entity_id: str | None = None,
        max_slots: int = 4,
        min_wall_margin_m: float = 0.015,
        min_clearance_m: float = 0.020,
        allow_stable_stacking: bool = False,
        max_stack_height_m: float | None = None,
        packing_mode: str = "balanced",
        cursor: SceneCursor | None = None,
        clearance_field: Any | None = None,
        clearance_field_version: int | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        use_merged_region_memory: bool = True,
        reachable_xy_bounds_m: Sequence[float] | None = None,
        reachable_circles_xy_m: Sequence[Mapping[str, Any]] | None = None,
    ) -> DropSlotProposalVerdict:
        """Propose ranked, collision-free interior drop slots inside a registered receptacle or region.

        Supports ``packing_mode="balanced"`` (default v4.1 centered safety margins) and
        ``packing_mode="tight"`` (dense-pile corner/perimeter packing with tighter safe clearances),
        plus optional ``allow_stable_stacking=True`` flat-top second-layer placement capped at
        ``max_stack_height_m`` above the receptacle floor.
        """
        pack_mode = str(packing_mode or "balanced").strip().lower()
        if pack_mode not in ("balanced", "tight"):
            raise ValueError(f"Unsupported packing_mode {packing_mode!r}; expected 'balanced' or 'tight'")
        rec = self._resolve_record(cursor)
        cur = rec.cursor if rec is not None else self.store.snapshot().cursor
        rid = str(region_id)
        receptacle = self.get_receptacle(rid)
        if receptacle is None:
            return DropSlotProposalVerdict(
                decision="unknown_region",
                region_id=rid,
                slots=(),
                visible_cavity_fraction=0.0,
                receptacle=None,
                scene_cursor=cur,
                supporting_observations=tuple(rec.supporting.values()) if rec is not None else (),
                reason=f"region_or_receptacle_not_registered:{rid}",
                missing_evidence=(f"registered_region:{rid}",),
            )
        if rec is None or not rec.views:
            return DropSlotProposalVerdict(
                decision="occluded_unknown",
                region_id=rid,
                slots=(),
                visible_cavity_fraction=0.0,
                receptacle=receptacle,
                scene_cursor=cur,
                supporting_observations=(),
                reason="no_calibrated_views_available",
                missing_evidence=("calibrated_rgbd_views",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"unoccluded_cavity_view:{rid}",),
                    target_entity_id=None,
                    region_id=rid,
                    recommended_camera_role="mobile",
                    recommended_camera_id=None,
                    recommended_viewpoint_xyz_m=(
                        receptacle.center_xy_m[0],
                        receptacle.center_xy_m[1],
                        receptacle.rim_z_m + 0.32,
                    ),
                    reason=f"Observe interior cavity of '{rid}' before proposing drop slots.",
                ),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        self._verify_registered_depths(rec, active_cams)

        in_x0, in_x1, in_y0, in_y1 = receptacle.interior_bounds_xy_m
        floor_z = float(receptacle.floor_z_m)
        rim_z = float(receptacle.rim_z_m)

        # Infer item planar footprint & radius for wall margin & inter-slot spacing
        item_dx, item_dy = 0.044, 0.044
        if item_footprint_xy_m is not None and len(item_footprint_xy_m) >= 2:
            item_dx = max(0.014, abs(float(item_footprint_xy_m[0])))
            item_dy = max(0.014, abs(float(item_footprint_xy_m[1])))
        elif item_entity_id is not None:
            st = rec.snapshot.entity_states_3d.get(str(item_entity_id))
            if st is not None and hasattr(st, "obb") and st.obb is not None:
                ext = st.obb.extents_array()
                item_dx = max(0.014, float(ext[0]))
                item_dy = max(0.014, float(ext[1]))
        item_r = max(0.008, 0.5 * max(item_dx, item_dy))
        item_min_half = max(0.006, 0.5 * min(item_dx, item_dy))

        pitch = 0.006 if (pack_mode == "tight" or bool(allow_stable_stacking)) else 0.008
        default_stack_h = max(float(receptacle.cavity_height_m) + 0.04, 0.16) if receptacle.mode == "container" else 0.16
        eff_stack_h = max(0.0, float(max_stack_height_m)) if max_stack_height_m is not None else default_stack_h
        stack_z_cap = floor_z + eff_stack_h
        z_hi_cav = max(rim_z + 0.05, floor_z + 0.14)
        if bool(allow_stable_stacking):
            z_hi_cav = max(z_hi_cav, stack_z_cap + 0.05)

        zmax_cav, obs_cav = build_world_heightfield(
            list(rec.views.values()),
            bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
            z_min_m=floor_z - 0.03,
            z_max_m=z_hi_cav,
            pitch_m=pitch,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        nx, ny = zmax_cav.shape
        gx_coords = in_x0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch
        gy_coords = in_y0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch
        gx, gy = np.meshgrid(gx_coords, gy_coords, indexing="ij")
        grid_xy = np.column_stack([gx.ravel(), gy.ravel()])
        obs_flat = obs_cav.ravel()
        zmax_flat = zmax_cav.ravel()

        vis_mask, cert_cams = self._compute_cavity_visibility(
            rec.views,
            grid_xy,
            obs_flat,
            floor_z_m=floor_z,
        )
        zmax_cav, obs_cav, vis_mask, cert_cams, used_region_mem = self._merge_cavity_heightfield_with_memory(
            rid,
            rec.cursor,
            grid_xy,
            zmax_cav,
            obs_cav,
            vis_mask,
            cert_cams,
            use_merged_region_memory=use_merged_region_memory,
        )
        obs_flat = obs_cav.ravel()
        zmax_flat = zmax_cav.ravel()

        # Exact interior polygon mask & edge distance when registered with mask/polygon geometry
        has_interior_poly = bool(
            receptacle.interior_polygon_xy_m is not None and len(receptacle.interior_polygon_xy_m) >= 3
        )
        if has_interior_poly:
            in_poly_mask, poly_wall_margins = _points_in_polygon_and_edge_dist(
                grid_xy,
                receptacle.interior_polygon_xy_m,  # type: ignore[arg-type]
            )
            vis_frac = float(np.mean(vis_mask[in_poly_mask])) if np.any(in_poly_mask) else 0.0
        else:
            in_poly_mask = np.ones(len(grid_xy), dtype=bool)
            poly_wall_margins = None
            vis_frac = float(np.mean(vis_mask)) if len(vis_mask) > 0 else 0.0

        # Build optional workspace-reach constraint mask (bounds intersected with union of reach circles)
        reach_mask = np.ones(len(grid_xy), dtype=bool)
        reach_filter_applied = False
        if reachable_xy_bounds_m is not None:
            rb = [float(v) for v in reachable_xy_bounds_m]
            if len(rb) != 4 or not all(math.isfinite(v) for v in rb):
                raise ValueError("reachable_xy_bounds_m must be 4 finite floats (x_min, x_max, y_min, y_max)")
            rx0, rx1 = min(rb[0], rb[1]), max(rb[0], rb[1])
            ry0, ry1 = min(rb[2], rb[3]), max(rb[2], rb[3])
            reach_mask &= (
                (grid_xy[:, 0] >= rx0 - 1e-9)
                & (grid_xy[:, 0] <= rx1 + 1e-9)
                & (grid_xy[:, 1] >= ry0 - 1e-9)
                & (grid_xy[:, 1] <= ry1 + 1e-9)
            )
            reach_filter_applied = True
        if reachable_circles_xy_m is not None:
            circles_list = list(reachable_circles_xy_m)
            if circles_list:
                circ_union = np.zeros(len(grid_xy), dtype=bool)
                for c_spec in circles_list:
                    if not isinstance(c_spec, Mapping) or "center_xy_m" not in c_spec or "max_radius_m" not in c_spec:
                        raise ValueError("Each reachable_circles_xy_m entry requires center_xy_m and max_radius_m")
                    c_xy = c_spec["center_xy_m"]
                    if len(c_xy) < 2:
                        raise ValueError("reachable_circles_xy_m center_xy_m requires (x, y)")
                    bx_r, by_r = float(c_xy[0]), float(c_xy[1])
                    r_max = float(c_spec["max_radius_m"])
                    r_min = float(c_spec.get("min_radius_m", 0.0) or 0.0)
                    if not (math.isfinite(bx_r) and math.isfinite(by_r) and math.isfinite(r_max) and math.isfinite(r_min)):
                        raise ValueError("reachable_circles_xy_m parameters must be finite")
                    if r_max <= 0.0 or r_min < 0.0 or r_min > r_max:
                        raise ValueError("reachable_circles_xy_m requires 0 <= min_radius_m <= max_radius_m and max_radius_m > 0")
                    d_c = np.hypot(grid_xy[:, 0] - bx_r, grid_xy[:, 1] - by_r)
                    circ_union |= (d_c >= r_min - 1e-9) & (d_c <= r_max + 1e-9)
                reach_mask &= circ_union
                reach_filter_applied = True
        reachable_cell_count = int(np.sum(in_poly_mask & reach_mask))

        # Collect occupied interior obstacle XY points (above floor + 15 mm, excluding robot capsules)
        occ_z_thr = floor_z + 0.015
        occ_cell_mask = in_poly_mask & obs_flat & (zmax_flat > occ_z_thr)
        # Subtract baseline static interior heightfield if available so container bottom ribs/liners aren't obstacles
        base_hf = self._region_baseline_heightfields.get(rid)
        if base_hf is not None and np.any(occ_cell_mask):
            bz_g, bo_g = base_hf
            ox0_b, _, oy0_b, _ = receptacle.outer_bounds_xy_m
            cand_idx = np.flatnonzero(occ_cell_mask)
            bix = np.floor((grid_xy[cand_idx, 0] - ox0_b) / 0.005).astype(int)
            biy = np.floor((grid_xy[cand_idx, 1] - oy0_b) / 0.005).astype(int)
            in_b = (bix >= 0) & (bix < bz_g.shape[0]) & (biy >= 0) & (biy < bz_g.shape[1])
            still_occ = np.ones(len(cand_idx), dtype=bool)
            if np.any(in_b):
                ib_i = np.flatnonzero(in_b)
                b_obs = bo_g[bix[ib_i], biy[ib_i]]
                b_z = bz_g[bix[ib_i], biy[ib_i]]
                # Keep if raised >= 14mm above empty baseline OR above floor + 15mm where baseline wasn't observed
                raised = (~b_obs) | ((zmax_flat[cand_idx[ib_i]] - b_z) >= 0.014)
                still_occ[ib_i] = raised
            occ_cell_mask[cand_idx[~still_occ]] = False

        occ_xy_list: list[np.ndarray] = []
        if np.any(occ_cell_mask):
            occ_xy_list.append(grid_xy[occ_cell_mask])

        # Also incorporate MVCC VolumetricClearanceField interior obstacles when available
        if clearance_field is not None and hasattr(clearance_field, "get_occupied_points_world"):
            try:
                cf_pts = clearance_field.get_occupied_points_world(
                    field_version=clearance_field_version,
                    exclude_support_z_m=occ_z_thr,
                    robot_link_capsules_world=robot_link_capsules_world,
                )
            except KeyError:
                cf_pts = np.empty((0, 3), dtype=np.float64)
            if len(cf_pts) > 0:
                in_cav = (
                    (cf_pts[:, 0] >= in_x0 + 0.004)
                    & (cf_pts[:, 0] <= in_x1 - 0.004)
                    & (cf_pts[:, 1] >= in_y0 + 0.004)
                    & (cf_pts[:, 1] <= in_y1 - 0.004)
                    & (cf_pts[:, 2] <= z_hi_cav)
                )
                if np.any(in_cav):
                    cf_cav_xy = cf_pts[in_cav, :2]
                    if has_interior_poly:
                        cf_in_p, _ = _points_in_polygon_and_edge_dist(
                            cf_cav_xy,
                            receptacle.interior_polygon_xy_m,  # type: ignore[arg-type]
                        )
                        cf_cav_xy = cf_cav_xy[cf_in_p]
                    if len(cf_cav_xy) > 0:
                        occ_xy_list.append(cf_cav_xy)

        occ_xy = np.vstack(occ_xy_list) if occ_xy_list else np.empty((0, 2), dtype=np.float64)

        # Evaluate every interior candidate cell
        if has_interior_poly and poly_wall_margins is not None:
            wall_margins = np.where(in_poly_mask, poly_wall_margins, -1.0)
        else:
            wall_margins = np.minimum(
                np.minimum(grid_xy[:, 0] - in_x0, in_x1 - grid_xy[:, 0]),
                np.minimum(grid_xy[:, 1] - in_y0, in_y1 - grid_xy[:, 1]),
            )
        max_possible_wall = float(np.max(wall_margins[in_poly_mask])) if np.any(in_poly_mask) else 0.0
        if pack_mode == "tight":
            eff_wall_req = min(
                float(min_wall_margin_m),
                max(0.005, 0.45 * item_min_half),
                max(0.0, max_possible_wall - 1e-4),
            )
            req_clr = max(0.008, min(float(min_clearance_m), max(0.008, 0.55 * item_min_half)))
            min_slot_sep = max(min(item_dx, item_dy) + 0.006, 0.022)
        else:
            req_wall_m = float(min_wall_margin_m)
            # If receptacle is narrower than 2 * min_wall_margin_m, relax to half-width so center remains feasible
            eff_wall_req = min(req_wall_m, max(0.0, max_possible_wall - 1e-4))
            req_clr = max(float(min_clearance_m), 0.5 * item_r)
            min_slot_sep = max(2.0 * item_r, 0.035)

        if len(occ_xy) > 0:
            diff = grid_xy[:, None, :] - occ_xy[None, :, :]
            dists = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
        else:
            dists = np.full(len(grid_xy), 0.25, dtype=np.float64)

        eff_clearance = np.minimum(dists, wall_margins + 0.025)
        unconstrained_floor_feasible = in_poly_mask & vis_mask & (wall_margins >= eff_wall_req) & (dists >= req_clr)
        feasible = unconstrained_floor_feasible & reach_mask
        floor_filtered_by_reach = int(np.sum(unconstrained_floor_feasible & (~reach_mask)))

        # Fail closed when cavity is occluded before proposing any floor or stacked slots
        if not np.any(feasible) and vis_frac < 0.25:
            return DropSlotProposalVerdict(
                decision="occluded_unknown",
                region_id=rid,
                slots=(),
                visible_cavity_fraction=round(vis_frac, 4),
                receptacle=receptacle,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason="receptacle_cavity_occluded_cannot_certify_drop_slots",
                missing_evidence=(f"unoccluded_cavity_view:{rid}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"unoccluded_cavity_view:{rid}",),
                    target_entity_id=None,
                    region_id=rid,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(
                        receptacle.center_xy_m[0],
                        receptacle.center_xy_m[1],
                        rim_z + 0.32,
                    ),
                    reason=f"Inspect interior of '{rid}' from above to find collision-free drop slots.",
                ),
                metrics={
                    "occupied_interior_cells": int(len(occ_xy)),
                    "visible_cavity_fraction": round(vis_frac, 4),
                    "packing_mode": pack_mode,
                    "allow_stable_stacking": bool(allow_stable_stacking),
                    "reach_filter_applied": bool(reach_filter_applied),
                    "reachable_cell_count": int(reachable_cell_count),
                    "filtered_out_by_reach_count": int(floor_filtered_by_reach),
                    "has_interior_polygon": bool(has_interior_poly),
                },
            )

        cx_r, cy_r = receptacle.center_xy_m
        dist_center = np.hypot(grid_xy[:, 0] - cx_r, grid_xy[:, 1] - cy_r)
        if pack_mode == "tight":
            scores = 0.30 * np.minimum(dists, 0.06) + 0.25 * dist_center + 0.15 * np.minimum(wall_margins, 0.04)
        else:
            scores = eff_clearance + 0.45 * wall_margins - 0.12 * dist_center

        max_slots_i = max(1, int(max_slots))
        release_z = (rim_z + 0.035) if receptacle.mode == "container" else (floor_z + 0.045)
        chosen: list[DropSlot3D] = []
        chosen_xy: list[np.ndarray] = []
        cand_indices = np.flatnonzero(feasible)
        if len(cand_indices) > 0:
            order = cand_indices[np.argsort(scores[cand_indices])[::-1]]
            for idx_c in order:
                if len(chosen) >= max_slots_i:
                    break
                xy_c = grid_xy[idx_c]
                if any(float(np.linalg.norm(xy_c - prev_xy)) < min_slot_sep for prev_xy in chosen_xy):
                    continue
                local_z = float(zmax_flat[idx_c]) if obs_flat[idx_c] and np.isfinite(zmax_flat[idx_c]) else floor_z
                drop_z = max(floor_z + 0.020, min(rim_z + 0.015, local_z + 0.015))
                chosen_xy.append(xy_c)
                chosen.append(
                    DropSlot3D(
                        slot_index=len(chosen),
                        drop_xyz_m=(round(float(xy_c[0]), 5), round(float(xy_c[1]), 5), round(float(drop_z), 5)),
                        release_z_m=round(float(release_z), 5),
                        wall_margin_m=round(float(wall_margins[idx_c]), 5),
                        clearance_m=round(float(dists[idx_c]), 5),
                        visibility="visible",
                        score=round(float(scores[idx_c]), 5),
                        certifying_camera_id=cert_cams[idx_c],
                        is_stacked=False,
                        placement_mode="floor",
                        support_surface_z_m=round(float(local_z), 5),
                        slot_tier="bare_surface",
                    )
                )

        # Optional flat-top stable second-layer stacking when floor slots are exhausted or below max_slots
        stacked_candidates_checked = 0
        stacked_filtered_by_reach = 0
        if bool(allow_stable_stacking) and len(chosen) < max_slots_i and vis_frac >= 0.25:
            vis_grid = vis_mask.reshape(nx, ny)
            stab_r = max(0.014, min(0.024, 0.50 * item_min_half))
            r_cells = max(1, int(round(stab_r / pitch)))
            dr_vals = np.arange(-r_cells, r_cells + 1)
            dgx, dgy = np.meshgrid(dr_vals, dr_vals, indexing="ij")
            disk_rel = (dgx * pitch) ** 2 + (dgy * pitch) ** 2 <= (stab_r * stab_r + 1e-9)
            disk_dx = dgx[disk_rel]
            disk_dy = dgy[disk_rel]
            disk_total = max(1, int(len(disk_dx)))

            stack_cands: list[tuple[float, int, float, float]] = []  # (score, flat_idx, support_z, stack_clr)
            min_floor_score = min((s.score for s in chosen), default=None)

            for ix_c in range(nx):
                for iy_c in range(ny):
                    if not (obs_cav[ix_c, iy_c] and vis_grid[ix_c, iy_c]):
                        continue
                    idx_f = ix_c * ny + iy_c
                    if not in_poly_mask[idx_f]:
                        continue
                    z_c = float(zmax_cav[ix_c, iy_c])
                    if not np.isfinite(z_c) or z_c <= occ_z_thr or z_c > stack_z_cap:
                        continue
                    w_m = float(wall_margins[idx_f])
                    if w_m < eff_wall_req:
                        continue
                    stacked_candidates_checked += 1

                    # Inspect local support disk for flatness and absence of edge drop-offs / taller spikes
                    px_i = ix_c + disk_dx
                    py_i = iy_c + disk_dy
                    in_g = (px_i >= 0) & (px_i < nx) & (py_i >= 0) & (py_i < ny)
                    if not np.any(in_g):
                        continue
                    px_v = px_i[in_g]
                    py_v = py_i[in_g]
                    obs_d = obs_cav[px_v, py_v]
                    obs_cnt = int(np.sum(obs_d))
                    if (float(obs_cnt) / float(disk_total)) < 0.70 or obs_cnt < 4:
                        continue
                    zs_d = zmax_cav[px_v[obs_d], py_v[obs_d]]
                    z_d_max = float(np.max(zs_d))
                    z_d_min = float(np.min(zs_d))
                    z_d_std = float(np.std(zs_d))
                    if (z_d_max - z_c) > 0.010 or (z_c - z_d_min) > 0.012:
                        continue
                    if (z_d_max - z_d_min) > 0.014 or z_d_std > 0.006:
                        continue

                    # Check horizontal clearance against even-taller neighboring obstacles above this support surface
                    higher_mask = in_poly_mask & obs_flat & (zmax_flat > (z_c + 0.012))
                    if np.any(higher_mask):
                        h_xy = grid_xy[higher_mask]
                        h_clr = float(np.min(np.hypot(h_xy[:, 0] - grid_xy[idx_f, 0], h_xy[:, 1] - grid_xy[idx_f, 1])))
                        if h_clr < req_clr:
                            continue
                    else:
                        h_clr = min(w_m + 0.025, 0.25)

                    if not reach_mask[idx_f]:
                        stacked_filtered_by_reach += 1
                        continue

                    # Rank flatter, lower, wall-cleared support surfaces higher (strictly below floor slots)
                    flatness_bonus = max(0.0, 1.0 - (z_d_std / 0.006))
                    h_above_floor = max(0.0, z_c - floor_z)
                    raw_s = 0.05 * flatness_bonus + 0.25 * min(w_m, 0.06) + 0.15 * min(h_clr, 0.06) - 0.15 * h_above_floor - 0.04 * float(dist_center[idx_f])
                    if min_floor_score is not None:
                        raw_s = min(raw_s, float(min_floor_score) - 0.05)
                    stack_cands.append((float(raw_s), idx_f, z_c, float(h_clr)))

            stack_cands.sort(key=lambda item: item[0], reverse=True)
            for s_score, idx_f, sup_z_c, h_clr in stack_cands:
                if len(chosen) >= max_slots_i:
                    break
                xy_c = grid_xy[idx_f]
                if any(float(np.linalg.norm(xy_c - prev_xy)) < min_slot_sep for prev_xy in chosen_xy):
                    continue
                drop_z_s = sup_z_c + 0.015
                rel_z_s = max(release_z, sup_z_c + 0.045)
                chosen_xy.append(xy_c)
                chosen.append(
                    DropSlot3D(
                        slot_index=len(chosen),
                        drop_xyz_m=(round(float(xy_c[0]), 5), round(float(xy_c[1]), 5), round(float(drop_z_s), 5)),
                        release_z_m=round(float(rel_z_s), 5),
                        wall_margin_m=round(float(wall_margins[idx_f]), 5),
                        clearance_m=round(float(h_clr), 5),
                        visibility="visible",
                        score=round(float(s_score), 5),
                        certifying_camera_id=cert_cams[idx_f],
                        is_stacked=True,
                        placement_mode="stable_stack",
                        support_surface_z_m=round(float(sup_z_c), 5),
                        slot_tier="stacked_fallback",
                    )
                )

        # Strictly order all bare_surface slots ahead of any stacked_fallback slots and re-index
        if chosen:
            chosen.sort(key=lambda s: (0 if s.slot_tier == "bare_surface" else 1, -float(s.score)))
            chosen = [
                DropSlot3D(
                    slot_index=i_s,
                    drop_xyz_m=s.drop_xyz_m,
                    release_z_m=s.release_z_m,
                    wall_margin_m=s.wall_margin_m,
                    clearance_m=s.clearance_m,
                    visibility=s.visibility,
                    score=s.score,
                    certifying_camera_id=s.certifying_camera_id,
                    is_stacked=s.is_stacked,
                    placement_mode=s.placement_mode,
                    support_surface_z_m=s.support_surface_z_m,
                    slot_tier=s.slot_tier,
                )
                for i_s, s in enumerate(chosen)
            ]

        filtered_out_by_reach_count = int(floor_filtered_by_reach + stacked_filtered_by_reach)
        if not chosen:
            is_unreachable = bool(
                reach_filter_applied and (filtered_out_by_reach_count > 0 or reachable_cell_count == 0)
            )
            return DropSlotProposalVerdict(
                decision="unreachable" if is_unreachable else "full",
                region_id=rid,
                slots=(),
                visible_cavity_fraction=round(vis_frac, 4),
                receptacle=receptacle,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason=(
                    "no_reachable_interior_drop_slot_available"
                    if is_unreachable
                    else (
                        "no_collision_free_or_stable_stack_drop_slot_available"
                        if bool(allow_stable_stacking)
                        else "no_collision_free_interior_drop_slot_available"
                    )
                ),
                metrics={
                    "occupied_interior_cells": int(len(occ_xy)),
                    "visible_cavity_fraction": round(vis_frac, 4),
                    "required_clearance_m": round(req_clr, 5),
                    "required_wall_margin_m": round(eff_wall_req, 5),
                    "packing_mode": pack_mode,
                    "allow_stable_stacking": bool(allow_stable_stacking),
                    "max_stack_height_m": round(float(eff_stack_h), 5) if bool(allow_stable_stacking) else None,
                    "stacked_candidates_checked": int(stacked_candidates_checked),
                    "reach_filter_applied": bool(reach_filter_applied),
                    "reachable_cell_count": int(reachable_cell_count),
                    "filtered_out_by_reach_count": int(filtered_out_by_reach_count),
                    "has_interior_polygon": bool(has_interior_poly),
                },
            )

        floor_cnt = sum(1 for s in chosen if not s.is_stacked)
        stacked_cnt = sum(1 for s in chosen if s.is_stacked)
        if stacked_cnt == 0:
            ok_reason = "collision_free_drop_slots_certified"
        elif floor_cnt == 0:
            ok_reason = "stable_stack_drop_slots_certified"
        else:
            ok_reason = "collision_free_and_stacked_drop_slots_certified"

        return DropSlotProposalVerdict(
            decision="ok",
            region_id=rid,
            slots=tuple(chosen),
            visible_cavity_fraction=round(vis_frac, 4),
            receptacle=receptacle,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            reason=ok_reason,
            metrics={
                "occupied_interior_cells": int(len(occ_xy)),
                "feasible_cell_count": int(len(cand_indices)),
                "item_radius_m": round(float(item_r), 5),
                "visible_cavity_fraction": round(vis_frac, 4),
                "packing_mode": pack_mode,
                "allow_stable_stacking": bool(allow_stable_stacking),
                "floor_slot_count": int(floor_cnt),
                "stacked_slot_count": int(stacked_cnt),
                "bare_surface_slot_count": int(floor_cnt),
                "stacked_fallback_slot_count": int(stacked_cnt),
                "required_clearance_m": round(req_clr, 5),
                "required_wall_margin_m": round(eff_wall_req, 5),
                "used_merged_region_memory": used_region_mem is not None,
                "merged_region_observation_revision": (
                    int(used_region_mem.observation_cursor.revision) if used_region_mem is not None else None
                ),
                "reach_filter_applied": bool(reach_filter_applied),
                "reachable_cell_count": int(reachable_cell_count),
                "filtered_out_by_reach_count": int(filtered_out_by_reach_count),
                "has_interior_polygon": bool(has_interior_poly),
            },
        )

    def verify_relocation(
        self,
        entity_id: str,
        *,
        region_id: str | None = None,
        target_xyz_m: Sequence[float] | None = None,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        cursor: SceneCursor | None = None,
        min_added_volume_cm3: float = 3.0,
        allow_cross_id_association: bool = True,
        robot_link_capsules_world: Sequence[Any] | None = None,
        use_merged_region_memory: bool = True,
    ) -> RelocationVerificationVerdict:
        """Verify entity relocation via whole-cavity 3D volumetric delta + cross-ID association.

        Supports pinned ``before_cursor`` comparison (failing closed with ``RevisionConflict``
        if evicted), strips ``robot_link_capsules_world`` from before/after depth heightfields,
        and fails closed with ``decision="occluded_unknown"`` + ``reobservation_hint`` whenever
        the cavity interior is occluded without positive added volume.
        """
        after_rec = self._resolve_record(cursor)
        cur = after_rec.cursor if after_rec is not None else self.store.snapshot().cursor
        eid = str(entity_id)

        # Fail closed when passed a non-retained ephemeral substep cursor (e.g. track_step_fast(retain_frames=False))
        rt_ref = self._runtime
        b_ephem = bool(
            before_cursor is not None
            and rt_ref is not None
            and hasattr(rt_ref, "is_ephemeral_cursor")
            and rt_ref.is_ephemeral_cursor(before_cursor)
        )
        a_ephem = bool(
            rt_ref is not None
            and hasattr(rt_ref, "is_ephemeral_cursor")
            and rt_ref.is_ephemeral_cursor(cursor if cursor is not None else cur)
        )
        if b_ephem or a_ephem:
            b_cur_out = self._coerce_cursor(before_cursor) if before_cursor is not None else None
            return RelocationVerificationVerdict(
                decision="unavailable",
                entity_id=eid,
                region_id=region_id,
                added_volume_cm3=0.0,
                visible_cavity_fraction=0.0,
                matched_entity_id=None,
                matched_centroid_xyz_m=None,
                cross_id_associated=False,
                before_cursor=b_cur_out,
                scene_cursor=cur,
                supporting_observations=(),
                reason="ephemeral_substep_cursor_frames_not_retained",
                missing_evidence=("retained_rgbd_frames_for_cursor",),
                metrics={
                    "ephemeral_cursor_used": True,
                    "before_cursor_ephemeral": bool(b_ephem),
                    "after_cursor_ephemeral": bool(a_ephem),
                },
            )
        if after_rec is None or not after_rec.views:
            return RelocationVerificationVerdict(
                decision="unavailable",
                entity_id=eid,
                region_id=region_id,
                added_volume_cm3=0.0,
                visible_cavity_fraction=0.0,
                matched_entity_id=None,
                matched_centroid_xyz_m=None,
                cross_id_associated=False,
                before_cursor=None,
                scene_cursor=cur,
                supporting_observations=(),
                reason="no_calibrated_views_for_relocation_verification",
                missing_evidence=("calibrated_rgbd_views",),
            )

        active_cams = list(after_rec.views.keys())
        supporting = tuple(after_rec.supporting[c] for c in active_cams)
        self._verify_registered_depths(after_rec, active_cams)

        # Resolve receptacle / cavity bounds
        receptacle: ReceptacleModel3D | None = None
        if region_id is not None:
            receptacle = self.get_receptacle(str(region_id))
            if receptacle is None:
                return RelocationVerificationVerdict(
                    decision="unavailable",
                    entity_id=eid,
                    region_id=str(region_id),
                    added_volume_cm3=0.0,
                    visible_cavity_fraction=0.0,
                    matched_entity_id=None,
                    matched_centroid_xyz_m=None,
                    cross_id_associated=False,
                    before_cursor=None,
                    scene_cursor=after_rec.cursor,
                    supporting_observations=supporting,
                    reason=f"region_or_receptacle_not_registered:{region_id}",
                    missing_evidence=(f"registered_region:{region_id}",),
                )

        if receptacle is not None:
            in_x0, in_x1, in_y0, in_y1 = receptacle.interior_bounds_xy_m
            floor_z = float(receptacle.floor_z_m)
            rim_z = float(receptacle.rim_z_m)
            cav_cx, cav_cy = receptacle.center_xy_m
        elif target_xyz_m is not None:
            tx, ty, tz = float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])
            in_x0, in_x1, in_y0, in_y1 = tx - 0.10, tx + 0.10, ty - 0.10, ty + 0.10
            floor_z = tz - 0.02
            rim_z = tz + 0.08
            cav_cx, cav_cy = tx, ty
        else:
            return RelocationVerificationVerdict(
                decision="unavailable",
                entity_id=eid,
                region_id=None,
                added_volume_cm3=0.0,
                visible_cavity_fraction=0.0,
                matched_entity_id=None,
                matched_centroid_xyz_m=None,
                cross_id_associated=False,
                before_cursor=None,
                scene_cursor=after_rec.cursor,
                supporting_observations=supporting,
                reason="verify_relocation_requires_region_id_or_target_xyz_m",
                missing_evidence=("region_id_or_target_xyz_m",),
            )

        # Resolve pinned/explicit before_cursor (fails closed with RevisionConflict if evicted!)
        resolved_before_cur: SceneCursor | None = None
        before_rec: _PublishedRevisionRecord | None = None
        if before_cursor is not None:
            b_cur = self._coerce_cursor(before_cursor)
            before_rec = self._resolve_record(b_cur)
            if before_rec is None:
                raise RevisionConflict(
                    f"Requested before_cursor revision {b_cur.revision} is unavailable or evicted",
                    cursor=self.store.snapshot().cursor,
                )
            resolved_before_cur = before_rec.cursor
        elif receptacle is not None and receptacle.baseline_cursor is not None:
            try:
                before_rec = self._resolve_record(receptacle.baseline_cursor)
                if before_rec is not None:
                    resolved_before_cur = before_rec.cursor
            except RevisionConflict:
                before_rec = None

        pitch = 0.005
        z_lo = floor_z - 0.025
        z_hi = max(rim_z + 0.14, floor_z + 0.22)
        after_z, after_obs = build_world_heightfield(
            list(after_rec.views.values()),
            bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
            z_min_m=z_lo,
            z_max_m=z_hi,
            pitch_m=pitch,
            robot_link_capsules_world=robot_link_capsules_world,
        )
        nx, ny = after_z.shape

        if before_rec is not None and before_rec.views:
            before_z, before_obs = build_world_heightfield(
                list(before_rec.views.values()),
                bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
                z_min_m=z_lo,
                z_max_m=z_hi,
                pitch_m=pitch,
                robot_link_capsules_world=robot_link_capsules_world,
            )
        else:
            before_z = np.full((nx, ny), floor_z, dtype=np.float64)
            before_obs = np.zeros((nx, ny), dtype=bool)
            # Reuse cached baseline region heightfield when before_cursor views were evicted
            if region_id is not None and str(region_id) in self._region_baseline_heightfields and receptacle is not None:
                bz_full, bo_full = self._region_baseline_heightfields[str(region_id)]
                ox0_b, _, oy0_b, _ = receptacle.outer_bounds_xy_m
                ix_off = int(round((in_x0 - ox0_b) / 0.005))
                iy_off = int(round((in_y0 - oy0_b) / 0.005))
                for i_c in range(nx):
                    bi = ix_off + i_c
                    if 0 <= bi < bz_full.shape[0]:
                        for j_c in range(ny):
                            bj = iy_off + j_c
                            if 0 <= bj < bz_full.shape[1] and bo_full[bi, bj]:
                                before_z[i_c, j_c] = float(bz_full[bi, bj])
                                before_obs[i_c, j_c] = True

        gx_coords = in_x0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch
        gy_coords = in_y0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch
        gx, gy = np.meshgrid(gx_coords, gy_coords, indexing="ij")
        grid_xy = np.column_stack([gx.ravel(), gy.ravel()])

        vis_mask, cert_after = self._compute_cavity_visibility(
            after_rec.views,
            grid_xy,
            after_obs.ravel(),
            floor_z_m=floor_z,
        )
        used_after_mem: RegionInteriorMemory3D | None = None
        if receptacle is not None and use_merged_region_memory:
            # Never backfill pre-action (<= before_cursor) region memory into a post-action `after` cavity
            # that has lost live visibility / valid stereo depth; only newer post-before memory counts!
            allow_after_mem = True
            if before_rec is not None and after_rec.cursor.revision > before_rec.cursor.revision:
                cand_after_mem = self.get_region_interior_memory(receptacle.receptacle_id, target_cursor=after_rec.cursor)
                if cand_after_mem is not None and cand_after_mem.observation_cursor.revision <= before_rec.cursor.revision:
                    allow_after_mem = False
            if allow_after_mem:
                after_z, after_obs, vis_mask, cert_after, used_after_mem = self._merge_cavity_heightfield_with_memory(
                    receptacle.receptacle_id,
                    after_rec.cursor,
                    grid_xy,
                    after_z,
                    after_obs,
                    vis_mask,
                    cert_after,
                    use_merged_region_memory=True,
                )
            if before_rec is not None and before_rec.views:
                b_vis_mask, b_cert = self._compute_cavity_visibility(
                    before_rec.views,
                    grid_xy,
                    before_obs.ravel(),
                    floor_z_m=floor_z,
                )
                before_z, before_obs, _, _, _ = self._merge_cavity_heightfield_with_memory(
                    receptacle.receptacle_id,
                    before_rec.cursor,
                    grid_xy,
                    before_z,
                    before_obs,
                    b_vis_mask,
                    b_cert,
                    use_merged_region_memory=True,
                )
        has_interior_poly_v = bool(
            receptacle is not None
            and receptacle.interior_polygon_xy_m is not None
            and len(receptacle.interior_polygon_xy_m) >= 3
        )
        if has_interior_poly_v:
            in_poly_flat_v, _ = _points_in_polygon_and_edge_dist(
                grid_xy,
                receptacle.interior_polygon_xy_m,  # type: ignore[union-attr,arg-type]
            )
            in_poly_grid_v = in_poly_flat_v.reshape(nx, ny)
            after_obs = after_obs & in_poly_grid_v
            before_obs = before_obs & in_poly_grid_v
            vis_frac = float(np.mean(vis_mask[in_poly_flat_v])) if np.any(in_poly_flat_v) else 0.0
            after_obs_frac = float(np.mean(after_obs[in_poly_grid_v])) if np.any(in_poly_grid_v) else 0.0
        else:
            in_poly_grid_v = np.ones((nx, ny), dtype=bool)
            vis_frac = float(np.mean(vis_mask)) if len(vis_mask) > 0 else 0.0
            after_obs_frac = float(np.mean(after_obs)) if after_obs.size > 0 else 0.0

        ref_z = np.where(before_obs, before_z, floor_z)
        dz = np.where(after_obs, np.maximum(0.0, after_z - ref_z), 0.0)
        raw_pos = after_obs & (dz >= 0.008)

        # Connected-component noise filter: keep added blobs >= 3 cells (0.75 cm^2)
        valid_delta = np.zeros_like(raw_pos)
        largest_blob_centroid: tuple[float, float, float] | None = None
        largest_blob_vol_cm3 = 0.0
        if np.any(raw_pos):
            labels, n_comp = ndimage.label(raw_pos)
            for cid_l in range(1, int(n_comp) + 1):
                comp = labels == cid_l
                cnt = int(np.sum(comp))
                if cnt < 3:
                    continue
                valid_delta |= comp
                vol_c = float(np.sum(dz[comp]) * (pitch * pitch) * 1e6)
                if vol_c > largest_blob_vol_cm3:
                    largest_blob_vol_cm3 = vol_c
                    ci, cj = np.where(comp)
                    largest_blob_centroid = (
                        round(float(np.mean(in_x0 + (ci + 0.5) * pitch)), 5),
                        round(float(np.mean(in_y0 + (cj + 0.5) * pitch)), 5),
                        round(float(np.mean(after_z[comp])), 5),
                    )

        added_volume_cm3 = float(np.sum(dz[valid_delta]) * (pitch * pitch) * 1e6) if np.any(valid_delta) else 0.0

        # Overhung cubby / shelf / cabinet roof peeling: if an overhead ceiling at >= rim_z - 0.025
        # dominates the top-down heightmap, also compare strictly inside [floor_z, rim_z - 0.018]
        # so near-field wrist views peering under the roof still verify interior added volume!
        if (
            added_volume_cm3 < float(min_added_volume_cm3)
            and receptacle is not None
            and receptacle.mode == "container"
            and (rim_z - floor_z) >= 0.045
            and np.any(after_obs)
            and float(np.mean(after_z[after_obs] >= (rim_z - 0.025))) >= 0.35
        ):
            z_hi_inner = rim_z - 0.018
            in_after_z, in_after_obs = build_world_heightfield(
                list(after_rec.views.values()),
                bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
                z_min_m=z_lo,
                z_max_m=z_hi_inner,
                pitch_m=pitch,
                robot_link_capsules_world=robot_link_capsules_world,
            )
            if before_rec is not None and before_rec.views:
                in_before_z, in_before_obs = build_world_heightfield(
                    list(before_rec.views.values()),
                    bounds_xy_m=(in_x0, in_x1, in_y0, in_y1),
                    z_min_m=z_lo,
                    z_max_m=z_hi_inner,
                    pitch_m=pitch,
                    robot_link_capsules_world=robot_link_capsules_world,
                )
            else:
                in_before_z = np.full((nx, ny), floor_z, dtype=np.float64)
                in_before_obs = np.zeros((nx, ny), dtype=bool)
            if has_interior_poly_v:
                in_after_obs = in_after_obs & in_poly_grid_v
                in_before_obs = in_before_obs & in_poly_grid_v
            in_ref_z = np.where(in_before_obs, in_before_z, floor_z)
            in_dz = np.where(in_after_obs, np.maximum(0.0, in_after_z - in_ref_z), 0.0)
            in_raw_pos = in_after_obs & (in_dz >= 0.008)
            if np.any(in_raw_pos):
                in_valid = np.zeros_like(in_raw_pos)
                in_blob_ctr: tuple[float, float, float] | None = None
                in_blob_vol = 0.0
                in_labels, in_n = ndimage.label(in_raw_pos)
                for cid_i in range(1, int(in_n) + 1):
                    comp_i = in_labels == cid_i
                    if int(np.sum(comp_i)) < 3:
                        continue
                    in_valid |= comp_i
                    vc_i = float(np.sum(in_dz[comp_i]) * (pitch * pitch) * 1e6)
                    if vc_i > in_blob_vol:
                        in_blob_vol = vc_i
                        ci_i, cj_i = np.where(comp_i)
                        in_blob_ctr = (
                            round(float(np.mean(in_x0 + (ci_i + 0.5) * pitch)), 5),
                            round(float(np.mean(in_y0 + (cj_i + 0.5) * pitch)), 5),
                            round(float(np.mean(in_after_z[comp_i])), 5),
                        )
                in_vol_total = float(np.sum(in_dz[in_valid]) * (pitch * pitch) * 1e6) if np.any(in_valid) else 0.0
                if in_vol_total > added_volume_cm3:
                    added_volume_cm3 = in_vol_total
                    valid_delta = in_valid
                    largest_blob_centroid = in_blob_ctr
                    largest_blob_vol_cm3 = in_blob_vol

        # Check entity_states_3d inside cavity (exact ID first, then cross-ID association)
        pad_xy = 0.015

        def _xy_inside_cavity(px_m: float, py_m: float) -> bool:
            if has_interior_poly_v:
                in_p_c, _ = _points_in_polygon_and_edge_dist(
                    np.array([[float(px_m), float(py_m)]], dtype=np.float64),
                    receptacle.interior_polygon_xy_m,  # type: ignore[union-attr,arg-type]
                )
                return bool(in_p_c[0])
            return (in_x0 - pad_xy) <= px_m <= (in_x1 + pad_xy) and (in_y0 - pad_xy) <= py_m <= (in_y1 + pad_xy)

        matched_eid: str | None = None
        matched_ctr: tuple[float, float, float] | None = None
        cross_id = False
        bound = self._bound_entities.get(eid)
        before_eids_in_cav: set[str] = set()
        if before_rec is not None:
            for b_eid, b_st in before_rec.snapshot.entity_states_3d.items():
                if hasattr(b_st, "obb") and b_st.obb is not None:
                    bc = b_st.obb.center_xyz_m
                    if _xy_inside_cavity(bc[0], bc[1]):
                        before_eids_in_cav.add(str(b_eid))

        after_states = after_rec.snapshot.entity_states_3d
        if eid in after_states and hasattr(after_states[eid], "obb") and after_states[eid].obb is not None:
            st_e = after_states[eid]
            st_vis = str(getattr(st_e, "visibility", "visible")).lower()
            st_cur = getattr(st_e, "last_verified_cursor", None)
            fresh_at_after = (st_cur is None) or (int(getattr(st_cur, "revision", after_rec.cursor.revision)) >= int(after_rec.cursor.revision))
            ec = st_e.obb.center_xyz_m
            if (
                st_vis == "visible"
                and fresh_at_after
                and vis_frac >= 0.35
                and _xy_inside_cavity(ec[0], ec[1])
                and ec[2] >= floor_z - 0.01
            ):
                matched_eid = eid
                matched_ctr = (round(float(ec[0]), 5), round(float(ec[1]), 5), round(float(ec[2]), 5))
                cross_id = False

        if matched_eid is None and allow_cross_id_association and (vis_frac >= 0.35 or added_volume_cm3 >= float(min_added_volume_cm3)):
            cav_dx = max(1e-3, in_x1 - in_x0)
            cav_dy = max(1e-3, in_y1 - in_y0)
            best_score = -1e9
            for cand_eid, cand_st in after_states.items():
                if str(cand_eid) == (receptacle.source_entity_id if receptacle is not None else None):
                    continue
                if not hasattr(cand_st, "obb") or cand_st.obb is None:
                    continue
                cc = cand_st.obb.center_xyz_m
                ext_c = cand_st.obb.extents_array()
                # Skip clusters spanning the container itself (e.g., unmasked bin walls)
                if max(float(ext_c[0]), float(ext_c[1])) >= 0.72 * max(cav_dx, cav_dy) and min(float(ext_c[0]), float(ext_c[1])) >= 0.72 * min(cav_dx, cav_dy):
                    continue
                if not (_xy_inside_cavity(cc[0], cc[1]) and cc[2] >= floor_z + 0.005):
                    continue
                is_new_in_cav = str(cand_eid) not in before_eids_in_cav
                if not is_new_in_cav and largest_blob_centroid is not None:
                    # Existing cluster inside cavity only matches if it sits right at the newly added delta blob
                    if float(np.hypot(cc[0] - largest_blob_centroid[0], cc[1] - largest_blob_centroid[1])) > 0.045:
                        continue
                sim = 0.5
                if bound is not None and hasattr(cand_st, "mean_lab") and hasattr(cand_st, "lab_hist"):
                    sim = _relocation_appearance_similarity(bound.mean_lab, bound.lab_hist, cand_st.mean_lab, cand_st.lab_hist)
                prox_bonus = 0.0
                if largest_blob_centroid is not None:
                    d_blob = float(np.hypot(cc[0] - largest_blob_centroid[0], cc[1] - largest_blob_centroid[1]))
                    prox_bonus = max(0.0, 0.25 - d_blob)
                sc = (1.0 if is_new_in_cav else 0.0) + sim + prox_bonus
                if sc > best_score and (is_new_in_cav or added_volume_cm3 >= float(min_added_volume_cm3)):
                    best_score = sc
                    matched_eid = str(cand_eid)
                    matched_ctr = (round(float(cc[0]), 5), round(float(cc[1]), 5), round(float(cc[2]), 5))
                    cross_id = (str(cand_eid) != eid)

            if matched_eid is None and largest_blob_centroid is not None and added_volume_cm3 >= float(min_added_volume_cm3):
                matched_ctr = largest_blob_centroid
                cross_id = True

        # Decision logic (fail-closed on occluded or depth-sparse/invalid interior without positive added volume!)
        reported_vis_frac = vis_frac
        if added_volume_cm3 >= float(min_added_volume_cm3):
            decision = "verified"
            reason = "whole_cavity_cross_id_volume_verified" if cross_id else "whole_cavity_volume_delta_verified"
            reobs = None
            missing: tuple[str, ...] = ()
        elif matched_eid == eid and matched_ctr is not None:
            decision = "verified"
            reason = "entity_id_verified_inside_cavity"
            reobs = None
            missing = ()
        elif vis_frac < 0.35 or after_obs_frac < 0.15:
            decision = "occluded_unknown"
            if after_obs_frac < 0.15:
                reported_vis_frac = min(vis_frac, after_obs_frac)
                reason = "cavity_interior_insufficient_valid_depth_evidence"
            else:
                reason = "cavity_interior_occluded_without_positive_added_volume"
            missing = (f"unoccluded_cavity_view:{region_id or eid}",)
            reobs = ReobservationHint(
                missing_evidence=missing,
                target_entity_id=eid,
                region_id=region_id,
                recommended_camera_role="mobile",
                recommended_camera_id=self._select_mobile_camera_id(after_rec),
                recommended_viewpoint_xyz_m=(cav_cx, cav_cy, rim_z + 0.32),
                reason="Cavity interior has insufficient valid depth observations or is occluded without positive volumetric evidence; re-observe from above before certifying relocation.",
            )
        else:
            decision = "not_present"
            reason = "no_positive_cavity_volume_or_entity_detected"
            reobs = None
            missing = ()

        return RelocationVerificationVerdict(
            decision=decision,
            entity_id=eid,
            region_id=region_id,
            added_volume_cm3=round(float(added_volume_cm3), 3),
            visible_cavity_fraction=round(float(reported_vis_frac), 4),
            matched_entity_id=matched_eid,
            matched_centroid_xyz_m=matched_ctr,
            cross_id_associated=bool(cross_id),
            before_cursor=resolved_before_cur,
            scene_cursor=after_rec.cursor,
            supporting_observations=supporting,
            reason=reason,
            missing_evidence=missing,
            reobservation_hint=reobs,
            metrics={
                "min_added_volume_cm3": float(min_added_volume_cm3),
                "added_cell_count": int(np.sum(valid_delta)),
                "largest_blob_volume_cm3": round(float(largest_blob_vol_cm3), 3),
                "visible_cavity_fraction": round(float(reported_vis_frac), 4),
                "observed_interior_fraction": round(float(after_obs_frac), 4),
                "robot_capsules_excluded": bool(robot_link_capsules_world),
                "has_interior_polygon": bool(has_interior_poly_v),
            },
        )

    def verify_receptacle_stability(
        self,
        region_id: str | None = None,
        *,
        entity_id: str | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        mask_bool_hw: Any | None = None,
        camera_id: str | None = None,
        mask_hints: Sequence[Any] = (),
        displacement_threshold_m: float = 0.020,
        min_visible_envelope_fraction: float = 0.65,
        min_extent_consistency_ratio: float = 0.72,
        cursor: SceneCursor | None = None,
    ) -> ReceptacleStabilityVerdict:
        """Distinguish genuine rigid receptacle/entity displacement from robot-link occlusion or one-sided mask clipping.

        Combines:
        1. 3D camera-ray vs ``robot_link_capsules_world`` occlusion testing across the registered rigid 3D envelope;
        2. Foreground-depth occlusion testing against closer unmodeled occluders;
        3. Rigid-body XY extent-consistency and subset-truncation invariants (rejecting one-sided 2D mask clipping).

        Fails closed with ``decision="occluded"`` and ``displacement_xyz_m=None`` whenever robot links or one-sided
        clipping invalidate rigid-envelope displacement estimation (never emitting a spurious centroid shift).
        """
        from evidencescene.volumetric.clearance_field import (
            mask_points_in_world_capsules,
            normalize_world_capsules,
        )

        rec = self._resolve_record(cursor)
        cur = rec.cursor if rec is not None else self.store.snapshot().cursor
        rid_str = str(region_id) if region_id is not None else None
        eid_str = str(entity_id) if entity_id is not None else None

        if rec is None or not rec.views:
            return ReceptacleStabilityVerdict(
                decision="unavailable",
                region_id=rid_str,
                entity_id=eid_str,
                displacement_xyz_m=None,
                displacement_norm_m=None,
                visible_envelope_fraction=0.0,
                robot_occluded_fraction=0.0,
                extent_consistency_xy=None,
                scene_cursor=cur,
                supporting_observations=(),
                reason="no_calibrated_views_for_stability_verification",
                missing_evidence=("calibrated_rgbd_views",),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        self._verify_registered_depths(rec, active_cams)

        # 1. Resolve registered rigid reference envelope (ReceptacleModel3D or ObjectState3D/BoundEntity)
        ref_bounds: tuple[float, float, float, float] | None = None
        ref_poly: tuple[tuple[float, float], ...] | None = None
        ref_cx, ref_cy = 0.0, 0.0
        ref_z_lo, ref_z_hi = 0.0, 0.05
        ref_is_container = False

        if rid_str is not None:
            rec_model = self.get_receptacle(rid_str)
            if rec_model is None:
                return ReceptacleStabilityVerdict(
                    decision="unavailable",
                    region_id=rid_str,
                    entity_id=eid_str,
                    displacement_xyz_m=None,
                    displacement_norm_m=None,
                    visible_envelope_fraction=0.0,
                    robot_occluded_fraction=0.0,
                    extent_consistency_xy=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    reason=f"region_or_receptacle_not_registered:{rid_str}",
                    missing_evidence=(f"registered_region:{rid_str}",),
                )
            ref_bounds = rec_model.outer_bounds_xy_m
            ref_poly = rec_model.outer_polygon_xy_m
            ref_cx, ref_cy = float(rec_model.center_xy_m[0]), float(rec_model.center_xy_m[1])
            ref_z_lo = float(rec_model.floor_z_m)
            ref_z_hi = float(rec_model.rim_z_m)
            ref_is_container = rec_model.mode == "container"
        elif eid_str is not None:
            st_e = rec.snapshot.entity_states_3d.get(eid_str)
            if st_e is not None and hasattr(st_e, "obb") and st_e.obb is not None:
                c_arr = st_e.obb.center_array()
                R_mat = st_e.obb.rotation_matrix()
                hx, hy, hz = 0.5 * st_e.obb.extents_array()
                corners = (
                    np.array(
                        [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                        dtype=np.float64,
                    )
                    @ R_mat.T
                    + c_arr[None, :]
                )
                ref_bounds = (
                    float(np.min(corners[:, 0])),
                    float(np.max(corners[:, 0])),
                    float(np.min(corners[:, 1])),
                    float(np.max(corners[:, 1])),
                )
                ref_cx, ref_cy = float(c_arr[0]), float(c_arr[1])
                ref_z_lo = float(np.min(corners[:, 2]))
                ref_z_hi = float(np.max(corners[:, 2]))
            elif eid_str in self._bound_entities:
                bnd = self._bound_entities[eid_str]
                if bnd.cluster is not None:
                    wb = bnd.cluster.world_bounds_m
                    ref_bounds = (float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]))
                    ref_cx = 0.5 * (ref_bounds[0] + ref_bounds[1])
                    ref_cy = 0.5 * (ref_bounds[2] + ref_bounds[3])
                    ref_z_lo, ref_z_hi = float(wb[4]), float(wb[5])

        if ref_bounds is None:
            return ReceptacleStabilityVerdict(
                decision="unavailable",
                region_id=rid_str,
                entity_id=eid_str,
                displacement_xyz_m=None,
                displacement_norm_m=None,
                visible_envelope_fraction=0.0,
                robot_occluded_fraction=0.0,
                extent_consistency_xy=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason="target_receptacle_or_entity_not_registered",
                missing_evidence=(f"registered_target:{rid_str or eid_str or 'none'}",),
            )

        ox0, ox1, oy0, oy1 = ref_bounds
        ref_dx = max(0.012, float(ox1 - ox0))
        ref_dy = max(0.012, float(oy1 - oy0))
        norm_caps = normalize_world_capsules(robot_link_capsules_world) if robot_link_capsules_world else ()

        # Resolve optional 2D mask inputs (and identify target mask camera(s))
        resolved_masks: list[tuple[str, np.ndarray]] = []
        if mask_bool_hw is not None:
            if camera_id is not None and str(camera_id).strip():
                cid_m = str(camera_id).strip()
            elif len(rec.views) == 1:
                cid_m = next(iter(rec.views.keys()))
            else:
                raise ValueError("camera_id is required with mask_bool_hw when multiple views exist")
            if cid_m not in rec.views:
                raise ValueError(f"Unknown camera_id {cid_m!r} for verify_receptacle_stability")
            m_arr = np.asarray(mask_bool_hw, dtype=bool)
            if m_arr.shape != rec.views[cid_m].depth_m.shape:
                raise ValueError(
                    f"mask_bool_hw shape {m_arr.shape} mismatches camera {cid_m!r} depth shape {rec.views[cid_m].depth_m.shape}"
                )
            resolved_masks.append((cid_m, m_arr))
        for mh in mask_hints or ():
            mh_cid = str(mh.get("camera_id") if isinstance(mh, Mapping) else getattr(mh, "camera_id", "")).strip()
            mh_mask = mh.get("mask_bool_hw") if isinstance(mh, Mapping) else getattr(mh, "mask_bool_hw", None)
            mh_bbox = mh.get("bbox_xyxy") if isinstance(mh, Mapping) else getattr(mh, "bbox_xyxy", None)
            if not mh_cid:
                if camera_id is not None and str(camera_id).strip():
                    mh_cid = str(camera_id).strip()
                elif len(rec.views) == 1:
                    mh_cid = next(iter(rec.views.keys()))
                else:
                    raise ValueError("mask_hints entries require camera_id when multiple views exist")
            if mh_cid not in rec.views:
                raise ValueError(f"Unknown camera_id {mh_cid!r} in verify_receptacle_stability mask_hints")
            v_h = rec.views[mh_cid]
            if mh_mask is not None:
                m_h = np.asarray(mh_mask, dtype=bool)
                if m_h.shape != v_h.depth_m.shape:
                    raise ValueError(
                        f"mask_hints mask shape {m_h.shape} mismatches camera {mh_cid!r} depth shape {v_h.depth_m.shape}"
                    )
                resolved_masks.append((mh_cid, m_h))
            elif mh_bbox is not None and len(mh_bbox) == 4:
                h_d, w_d = v_h.depth_m.shape
                x0_b = max(0, min(w_d - 1, int(round(float(mh_bbox[0])))))
                y0_b = max(0, min(h_d - 1, int(round(float(mh_bbox[1])))))
                x1_b = max(x0_b + 1, min(w_d, int(round(float(mh_bbox[2])))))
                y1_b = max(y0_b + 1, min(h_d, int(round(float(mh_bbox[3])))))
                m_b = np.zeros((h_d, w_d), dtype=bool)
                m_b[y0_b:y1_b, x0_b:x1_b] = True
                resolved_masks.append((mh_cid, m_b))

        # 2. 3D ray-vs-robot-capsule & foreground-depth occlusion audit across registered envelope
        xs_s = np.linspace(ox0 + 0.05 * ref_dx, ox1 - 0.05 * ref_dx, 11)
        ys_s = np.linspace(oy0 + 0.05 * ref_dy, oy1 - 0.05 * ref_dy, 11)
        gx_s, gy_s = np.meshgrid(xs_s, ys_s, indexing="ij")
        sample_xy = np.column_stack([gx_s.ravel(), gy_s.ravel()])
        if ref_poly is not None and len(ref_poly) >= 3:
            in_rp, _ = _points_in_polygon_and_edge_dist(sample_xy, ref_poly)
            if np.any(in_rp):
                sample_xy = sample_xy[in_rp]
        sample_pts_w = np.column_stack(
            [sample_xy[:, 0], sample_xy[:, 1], np.full(len(sample_xy), ref_z_hi, dtype=np.float64)]
        )
        n_ref = len(sample_pts_w)

        eval_cam_ids = (
            list(dict.fromkeys(cid_k for cid_k, _ in resolved_masks))
            if resolved_masks
            else ([str(camera_id)] if (camera_id is not None and str(camera_id) in rec.views) else active_cams)
        )
        any_cam_visible = np.zeros(n_ref, dtype=bool)
        all_cams_robot_blocked = np.ones(n_ref, dtype=bool)
        any_cam_robot_blocked = np.zeros(n_ref, dtype=bool)
        any_cam_in_fov = np.zeros(n_ref, dtype=bool)
        fg_blocked_all = np.ones(n_ref, dtype=bool)

        for cid_v in eval_cam_ids:
            view = rec.views[cid_v]
            opt = view.world_to_optical(sample_pts_w)
            zp = opt[:, 2]
            fx, fy, cx_k, cy_k = view.intrinsics_tuple
            in_front = np.isfinite(zp) & (zp > view.min_depth_m) & (zp < view.max_depth_m)
            u_p = np.rint(opt[:, 0] * fx / np.where(in_front, zp, 1.0) + cx_k).astype(np.intp)
            v_p = np.rint(opt[:, 1] * fy / np.where(in_front, zp, 1.0) + cy_k).astype(np.intp)
            h_i, w_i = view.depth_m.shape
            in_img = in_front & (u_p >= 0) & (u_p < w_i) & (v_p >= 0) & (v_p < h_i)
            any_cam_in_fov |= in_img

            rob_blk = np.zeros(n_ref, dtype=bool)
            if norm_caps:
                cam_o = np.asarray(view.camera_position_m, dtype=np.float64).reshape(3)
                for cap in norm_caps:
                    d_cap = _ray_segments_min_dist_to_capsule(
                        cam_o,
                        sample_pts_w,
                        np.asarray(cap.p0_local_m, dtype=np.float64),
                        np.asarray(cap.p1_local_m, dtype=np.float64),
                    )
                    rob_blk |= d_cap <= (float(cap.radius_m) + 0.012)
            any_cam_robot_blocked |= (in_img & rob_blk)
            all_cams_robot_blocked &= (~in_img) | rob_blk

            fg_blk = np.zeros(n_ref, dtype=bool)
            if np.any(in_img):
                idx_v = np.flatnonzero(in_img)
                d_meas = view.depth_m[v_p[idx_v], u_p[idx_v]].astype(np.float64)
                valid_d = np.isfinite(d_meas) & (d_meas >= view.min_depth_m) & (d_meas <= view.max_depth_m)
                closer = valid_d & (d_meas < (zp[idx_v] - 0.030))
                fg_blk[idx_v] = closer
            fg_blocked_all &= (~in_img) | fg_blk

            vis_c = in_img & (~rob_blk) & (~fg_blk)
            any_cam_visible |= vis_c

        robot_occ_frac = (
            float(np.mean(any_cam_robot_blocked))
            if resolved_masks
            else float(np.mean(any_cam_in_fov & all_cams_robot_blocked))
        )
        fg_occ_frac = float(np.mean(any_cam_in_fov & fg_blocked_all))
        vis_env_frac = float(np.mean(any_cam_visible))

        def _occluded_verdict(reason_str: str, ext_xy: tuple[float, float] | None, extra: dict[str, Any]) -> ReceptacleStabilityVerdict:
            return ReceptacleStabilityVerdict(
                decision="occluded",
                region_id=rid_str,
                entity_id=eid_str,
                displacement_xyz_m=None,
                displacement_norm_m=None,
                visible_envelope_fraction=round(vis_env_frac, 4),
                robot_occluded_fraction=round(robot_occ_frac, 4),
                extent_consistency_xy=ext_xy,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason=reason_str,
                missing_evidence=(f"unoccluded_target_envelope:{rid_str or eid_str}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"unoccluded_target_envelope:{rid_str or eid_str}",),
                    target_entity_id=eid_str,
                    region_id=rid_str,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(ref_cx, ref_cy, ref_z_hi + 0.35),
                    reason="Clear robot arm or re-observe unobstructed target envelope before certifying displacement.",
                ),
                metrics={
                    "robot_occluded_fraction": round(robot_occ_frac, 4),
                    "foreground_occluded_fraction": round(fg_occ_frac, 4),
                    "visible_envelope_fraction": round(vis_env_frac, 4),
                    "used_mask_observation": bool(resolved_masks),
                    **extra,
                },
            )

        # 3. Extract observed 3D envelope (mask path or pure RGB-D heightfield path, robot capsules stripped)
        obs_bounds: tuple[float, float, float, float] | None = None
        obs_z_top = ref_z_hi
        if resolved_masks:
            pts_chunks: list[np.ndarray] = []
            for cid_k, m_k in resolved_masks:
                ys_k, xs_k = np.nonzero(m_k)
                if len(ys_k) == 0:
                    continue
                v0_k, v1_k = int(ys_k.min()), int(ys_k.max()) + 1
                u0_k, u1_k = int(xs_k.min()), int(xs_k.max()) + 1
                p_k, _, _ = rec.views[cid_k].backproject_roi(
                    v0_k,
                    v1_k,
                    u0_k,
                    u1_k,
                    mask_roi=m_k[v0_k:v1_k, u0_k:u1_k],
                    stride=1,
                )
                if len(p_k) > 0:
                    pts_chunks.append(p_k)
            if not pts_chunks:
                return _occluded_verdict("target_mask_fully_occluded_or_no_valid_depth", None, {"observed_point_count": 0})
            obs_pts = np.vstack(pts_chunks)
            if norm_caps:
                in_rob = mask_points_in_world_capsules(obs_pts, norm_caps, pad_m=0.015)
                if np.any(in_rob):
                    obs_pts = obs_pts[~in_rob]
            if len(obs_pts) < 12:
                return _occluded_verdict(
                    "target_mask_fully_occluded_by_robot_links",
                    None,
                    {"observed_point_count": int(len(obs_pts))},
                )
            if ref_is_container:
                raised_m = obs_pts[:, 2] >= (ref_z_lo + 0.012)
                if int(np.sum(raised_m)) >= 12:
                    obs_pts = obs_pts[raised_m]
            obs_x0, obs_x1 = float(np.percentile(obs_pts[:, 0], 2.0)), float(np.percentile(obs_pts[:, 0], 98.0))
            obs_y0, obs_y1 = float(np.percentile(obs_pts[:, 1], 2.0)), float(np.percentile(obs_pts[:, 1], 98.0))
            obs_z_top = float(np.percentile(obs_pts[:, 2], 90.0))
            obs_bounds = (obs_x0, obs_x1, obs_y0, obs_y1)
        else:
            pad_s = 0.14
            pitch_s = 0.006
            sx0, sx1, sy0, sy1 = ox0 - pad_s, ox1 + pad_s, oy0 - pad_s, oy1 + pad_s
            zm_s, ob_s = build_world_heightfield(
                [rec.views[c] for c in eval_cam_ids],
                bounds_xy_m=(sx0, sx1, sy0, sy1),
                z_min_m=ref_z_lo - 0.03,
                z_max_m=ref_z_hi + 0.10,
                pitch_m=pitch_s,
                robot_link_capsules_world=norm_caps or None,
            )
            fg_thr = ref_z_lo + max(0.014, 0.30 * max(0.0, ref_z_hi - ref_z_lo))
            fg_m = ob_s & (zm_s >= fg_thr)
            if not np.any(fg_m):
                return _occluded_verdict("target_envelope_not_observed_in_depth", None, {"observed_cell_count": 0})
            grp_s = ndimage.binary_dilation(fg_m, iterations=1)
            lbl_s, n_s = ndimage.label(grp_s)
            best_comp_score = -1e9
            best_bounds: tuple[float, float, float, float] | None = None
            best_z_top = ref_z_hi
            for k_s in range(1, int(n_s) + 1):
                cm = (lbl_s == k_s) & fg_m
                ix_c, iy_c = np.where(cm)
                if len(ix_c) < 8:
                    continue
                wx_c = sx0 + (ix_c + 0.5) * pitch_s
                wy_c = sy0 + (iy_c + 0.5) * pitch_s
                cx0_k, cx1_k = float(wx_c.min()), float(wx_c.max())
                cy0_k, cy1_k = float(wy_c.min()), float(wy_c.max())
                # Must lie within plausible displacement neighborhood of registered target
                if cx1_k < ox0 - 0.12 or cx0_k > ox1 + 0.12 or cy1_k < oy0 - 0.12 or cy0_k > oy1 + 0.12:
                    continue
                cdx = max(pitch_s, cx1_k - cx0_k)
                cdy = max(pitch_s, cy1_k - cy0_k)
                size_sim = -abs(cdx - ref_dx) - abs(cdy - ref_dy)
                dist_c = math.hypot(0.5 * (cx0_k + cx1_k) - ref_cx, 0.5 * (cy0_k + cy1_k) - ref_cy)
                sc_k = size_sim - 0.5 * dist_c + 0.001 * min(len(ix_c), 200)
                if sc_k > best_comp_score:
                    best_comp_score = sc_k
                    best_bounds = (cx0_k, cx1_k, cy0_k, cy1_k)
                    best_z_top = float(np.percentile(zm_s[cm], 90.0))
            if best_bounds is None:
                return _occluded_verdict("target_envelope_not_observed_in_depth", None, {"observed_cell_count": 0})
            obs_bounds = best_bounds
            obs_z_top = best_z_top

        # 4. Rigid-body consistency & occlusion vs displacement verdict
        obs_x0, obs_x1, obs_y0, obs_y1 = obs_bounds
        obs_dx = max(0.004, obs_x1 - obs_x0)
        obs_dy = max(0.004, obs_y1 - obs_y0)
        obs_cx = 0.5 * (obs_x0 + obs_x1)
        obs_cy = 0.5 * (obs_y0 + obs_y1)
        x_ratio = obs_dx / ref_dx
        y_ratio = obs_dy / ref_dy
        area_ratio = (obs_dx * obs_dy) / max(ref_dx * ref_dy, 1e-6)
        ext_pair = (round(float(x_ratio), 4), round(float(y_ratio), 4))

        dx_c = obs_cx - ref_cx
        dy_c = obs_cy - ref_cy
        dz_c = obs_z_top - ref_z_hi
        disp_xy = math.hypot(dx_c, dy_c)
        disp_3d = math.sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c)

        ov_x = max(0.0, min(obs_x1, ox1) - max(obs_x0, ox0))
        ov_y = max(0.0, min(obs_y1, oy1) - max(obs_y0, oy0))
        obs_inside_ref_frac = (ov_x * ov_y) / max(obs_dx * obs_dy, 1e-6)

        min_ext_req = float(min_extent_consistency_ratio)
        span_truncated = (min(x_ratio, y_ratio) < min_ext_req) or (area_ratio < max(0.55, min_ext_req - 0.07))
        one_sided_subset_clip = span_truncated and (obs_inside_ref_frac >= 0.72)
        robot_blocking_target = (robot_occ_frac >= 0.12) or (vis_env_frac < float(min_visible_envelope_fraction))

        common_metrics = {
            "robot_occluded_fraction": round(robot_occ_frac, 4),
            "foreground_occluded_fraction": round(fg_occ_frac, 4),
            "visible_envelope_fraction": round(vis_env_frac, 4),
            "extent_consistency_xy": list(ext_pair),
            "area_consistency_ratio": round(float(area_ratio), 4),
            "obs_inside_reference_fraction": round(float(obs_inside_ref_frac), 4),
            "raw_centroid_shift_xy_m": round(float(disp_xy), 5),
            "observed_bounds_xy_m": [round(obs_x0, 5), round(obs_x1, 5), round(obs_y0, 5), round(obs_y1, 5)],
            "reference_bounds_xy_m": [round(ox0, 5), round(ox1, 5), round(oy0, 5), round(oy1, 5)],
            "used_mask_observation": bool(resolved_masks),
        }

        if robot_blocking_target and (
            span_truncated
            or disp_xy >= float(displacement_threshold_m)
            or vis_env_frac < float(min_visible_envelope_fraction)
        ):
            return _occluded_verdict(
                "robot_link_occlusion_prevents_rigid_displacement_certification",
                ext_pair,
                common_metrics,
            )

        if one_sided_subset_clip:
            return _occluded_verdict(
                "one_sided_mask_clipping_inconsistent_with_rigid_envelope",
                ext_pair,
                common_metrics,
            )

        if disp_xy >= float(displacement_threshold_m) and not span_truncated:
            if max(x_ratio, y_ratio) > 1.45:
                return _occluded_verdict(
                    "observed_envelope_merged_with_foreign_occluder",
                    ext_pair,
                    common_metrics,
                )
            return ReceptacleStabilityVerdict(
                decision="displaced",
                region_id=rid_str,
                entity_id=eid_str,
                displacement_xyz_m=(round(float(dx_c), 5), round(float(dy_c), 5), round(float(dz_c), 5)),
                displacement_norm_m=round(float(disp_3d), 5),
                visible_envelope_fraction=round(vis_env_frac, 4),
                robot_occluded_fraction=round(robot_occ_frac, 4),
                extent_consistency_xy=ext_pair,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                reason="rigid_envelope_displacement_verified",
                metrics=common_metrics,
            )

        if span_truncated:
            return _occluded_verdict(
                "partial_envelope_observation_below_consistency_ratio",
                ext_pair,
                common_metrics,
            )

        return ReceptacleStabilityVerdict(
            decision="stable",
            region_id=rid_str,
            entity_id=eid_str,
            displacement_xyz_m=(round(float(dx_c), 5), round(float(dy_c), 5), round(float(dz_c), 5)),
            displacement_norm_m=round(float(disp_3d), 5),
            visible_envelope_fraction=round(vis_env_frac, 4),
            robot_occluded_fraction=round(robot_occ_frac, 4),
            extent_consistency_xy=ext_pair,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            reason="registered_envelope_verified_stationary",
            metrics=common_metrics,
        )

    def assess_approach_clearance(
        self,
        start_xyz_m: tuple[float, float, float],
        target_xyz_m: tuple[float, float, float],
        *,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        corridor_radius_m: float = 0.025,
        step_m: float = 0.020,
        safety_margin_m: float = 0.030,
        held_entity_ids: Sequence[str] = (),
        exclude_entity_ids: Sequence[str] = (),
        held_obb: Any | None = None,
        held_exclusion_radius_m: float | None = None,
        auto_exclude_held_lifecycle: bool = True,
        use_merged_region_memory: bool = True,
    ) -> ApproachClearanceVerdict:
        """Check 3D free-space clearance along a straight approach corridor via ``SpatialSnapshot``.

        Excludes depth points belonging to held/carried objects (from ``held_entity_ids``,
        ``exclude_entity_ids``, active ``held_by_effector`` lifecycles, ``held_obb`` at ``start_xyz_m``,
        or ``held_exclusion_radius_m``) from being misclassified as external stationary obstacles,
        while still sweeping the effective corridor/held volume against all external scene obstacles
        and preserving fail-closed ``"unknown"`` on unobserved space outside the initial held volume.

        Returns:
        - ``"clear"`` if every cross-section up to ``target_xyz_m - safety_margin_m`` is certified
          ``observed_free`` by at least one calibrated camera.
        - ``"blocked"`` if an external measured surface obstructs the corridor, reporting ``max_safe_distance_m``
          and ``first_obstacle_xyz_m`` (supporting bounded approach moves).
        - ``"unknown"`` if the corridor is unobserved, occluded, or stale.
        """
        start = np.asarray(start_xyz_m, dtype=np.float64).reshape(3)
        target = np.asarray(target_xyz_m, dtype=np.float64).reshape(3)
        delta = target - start
        total_dist = float(np.linalg.norm(delta))

        rec = self._resolve_record(cursor)
        if rec is None:
            cur = self.store.snapshot().cursor
            return ApproachClearanceVerdict(
                decision="unavailable",
                start_xyz_m=tuple(float(v) for v in start),
                target_xyz_m=tuple(float(v) for v in target),
                requested_distance_m=total_dist,
                max_safe_distance_m=0.0,
                first_obstacle_xyz_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_published_scene_revision",
                missing_evidence=("scene_observation",),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return ApproachClearanceVerdict(
                decision="unknown",
                start_xyz_m=tuple(float(v) for v in start),
                target_xyz_m=tuple(float(v) for v in target),
                requested_distance_m=total_dist,
                max_safe_distance_m=0.0,
                first_obstacle_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_approach_clearance",
                missing_evidence=tuple(fresh_missing),
                metrics=fresh_metrics,
            )

        self._verify_registered_depths(rec, active_cams)

        if total_dist <= 1e-4:
            return ApproachClearanceVerdict(
                decision="clear",
                start_xyz_m=tuple(float(v) for v in start),
                target_xyz_m=tuple(float(v) for v in target),
                requested_distance_m=0.0,
                max_safe_distance_m=0.0,
                first_obstacle_xyz_m=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="zero_length_approach_corridor",
                metrics=fresh_metrics,
            )

        axis = delta / total_dist
        # Build two orthonormal vectors perpendicular to corridor axis
        ref_vec = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u_vec = np.cross(axis, ref_vec)
        u_vec /= np.linalg.norm(u_vec)
        v_vec = np.cross(axis, u_vec)

        # Build held-object self-exclusion volumes (at `start_xyz_m` and for named held/excluded entities)
        # so depth points of a bottle/cup carried in the gripper NEVER cause 0-step false blocks!
        effective_held_ids: set[str] = {str(e) for e in held_entity_ids} | {str(e) for e in exclude_entity_ids}
        held_lifecycle_ids: set[str] = set()
        if auto_exclude_held_lifecycle:
            for eid_lc, lc_item in rec.snapshot.entity_lifecycles.items():
                if lc_item.state == "held_by_effector":
                    effective_held_ids.add(eid_lc)
                    held_lifecycle_ids.add(eid_lc)

        excl_boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (center_w, rot_w, half_ext_pad)
        excl_spheres: list[tuple[np.ndarray, float]] = []  # (center_w, radius_m)
        ru_corridor = float(corridor_radius_m)
        rv_corridor = float(corridor_radius_m)

        if held_obb is not None:
            if hasattr(held_obb, "center_array") and hasattr(held_obb, "extents_array"):
                c_loc = np.asarray(held_obb.center_array(), dtype=np.float64).reshape(3)
                ext_h = np.asarray(held_obb.extents_array(), dtype=np.float64).reshape(3)
                rot_h = np.asarray(held_obb.rotation_matrix(), dtype=np.float64).reshape(3, 3)
            elif isinstance(held_obb, Mapping):
                c_loc = np.asarray(held_obb.get("center_xyz_m", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
                ext_h = np.asarray(held_obb["extents_xyz_m"], dtype=np.float64).reshape(3)
                raw_r = held_obb.get("rotation_3x3")
                rot_h = np.asarray(raw_r, dtype=np.float64).reshape(3, 3) if raw_r is not None else np.eye(3, dtype=np.float64)
            else:
                raise TypeError("held_obb must be an OrientedBox3D or mapping with 'extents_xyz_m'")
            excl_boxes.append((start + c_loc, rot_h, 0.5 * ext_h + 0.012))
            # Project held_obb half-extents anisotropically onto (u_vec, v_vec) so tall thin bottles
            # do not bloat horizontal shelf clearance while still checking vertical + lateral fit!
            ru_corridor = max(ru_corridor, 0.5 * float(np.sum(np.abs((rot_h.T @ u_vec) * ext_h))))
            rv_corridor = max(rv_corridor, 0.5 * float(np.sum(np.abs((rot_h.T @ v_vec) * ext_h))))

        eff_corridor_radius = max(ru_corridor, rv_corridor)
        if held_exclusion_radius_m is not None and float(held_exclusion_radius_m) > 0.0:
            excl_spheres.append((start.copy(), float(held_exclusion_radius_m)))

        matched_explicit_held_geom = held_obb is not None or (held_exclusion_radius_m is not None and float(held_exclusion_radius_m) > 0.0)
        for eid_ex in sorted(effective_held_ids):
            st3d = rec.snapshot.entity_states_3d.get(eid_ex)
            if st3d is not None and hasattr(st3d, "obb"):
                excl_boxes.append(
                    (
                        np.asarray(st3d.obb.center_array(), dtype=np.float64).reshape(3),
                        np.asarray(st3d.obb.rotation_matrix(), dtype=np.float64).reshape(3, 3),
                        0.5 * np.asarray(st3d.obb.extents_array(), dtype=np.float64).reshape(3) + 0.012,
                    )
                )
                matched_explicit_held_geom = True
            if eid_ex in self._bound_entities:
                b_xyz_ex = np.asarray(self._bound_entities[eid_ex].world_xyz_m, dtype=np.float64).reshape(3)
                excl_spheres.append((b_xyz_ex, max(0.060, float(corridor_radius_m) + 0.030)))
            if eid_ex in held_lifecycle_ids or eid_ex in held_entity_ids:
                # Carried entity moves with the gripper TCP at `start_xyz_m`
                if not matched_explicit_held_geom:
                    excl_spheres.append((start.copy(), max(0.070, float(corridor_radius_m) + 0.040)))

        def _point_in_held_volume(pt_w: np.ndarray) -> bool:
            for c_b, R_b, h_b in excl_boxes:
                loc = R_b.T @ (pt_w - c_b)
                if np.all(np.abs(loc) <= h_b):
                    return True
            for c_s, r_s in excl_spheres:
                if float(np.sum((pt_w - c_s) ** 2)) <= (r_s * r_s):
                    return True
            return False

        check_dist = max(0.0, total_dist - safety_margin_m)
        dists = np.arange(min(step_m, check_dist), check_dist + 1e-6, step_m) if check_dist > 0 else np.array([0.0])
        offsets = [np.zeros(3)]
        if ru_corridor > 0 or rv_corridor > 0:
            offsets.extend([ru_corridor * u_vec, -ru_corridor * u_vec, rv_corridor * v_vec, -rv_corridor * v_vec])

        all_pts = np.asarray([start + d * axis + off for d in dists for off in offsets], dtype=np.float64)
        n_off = len(offsets)

        # Samples strictly inside the initial held volume at `start` are occupied only by the carried
        # object itself (self-cleared); samples outside still strictly require positive ray carving!
        self_held_sample = (
            np.asarray([_point_in_held_volume(p) for p in all_pts], dtype=bool)
            if (excl_boxes or excl_spheres)
            else np.zeros(len(all_pts), dtype=bool)
        )

        # Evaluate across all active cameras: distinguish TRUE external 3D obstacles inside the corridor
        # from held-object self-points and distant foreground occluders along oblique rays!
        free_any = self_held_sample.copy()
        blocked_any = np.zeros(len(all_pts), dtype=bool)
        held_hits_ignored = 0
        is_vertical_corridor = abs(float(axis[2])) > 0.70
        if is_vertical_corridor:
            u_hit_tol = max(0.085, ru_corridor + 0.065)
            v_hit_tol = max(0.085, rv_corridor + 0.065)
            pillar_xy_tol = max(0.085, eff_corridor_radius + 0.065)
        else:
            u_hit_tol = ru_corridor + 0.020
            v_hit_tol = rv_corridor + 0.020
            pillar_xy_tol = ru_corridor + 0.020
        # Resolve optional persistent merged region memory when approaching inside a deep receptacle
        region_mem: RegionInteriorMemory3D | None = None
        if use_merged_region_memory:
            region_mem = self.find_merged_region_memory_for_point(
                target,
                target_cursor=rec.cursor,
                live_views=rec.views,
            )

        for cam in active_cams:
            view = rec.views[cam]
            opt_pts = view.world_to_optical(all_pts)
            fs = rec.snapshot.free_space_at_points(
                cam,
                view.observation_id,
                opt_pts,
                rec.depth_for_query(cam),
                minimum_depth_m=max(0.05, view.min_depth_m),
                maximum_depth_m=view.max_depth_m,
                uncertainty_m=0.015,
            )
            fx, fy, cx_k, cy_k = view.intrinsics_tuple
            h_c, w_c = view.image_height, view.image_width
            for idx, sample in enumerate(fs["samples"]):
                if sample["status"] == "observed_free":
                    free_any[idx] = True
                elif sample["depth_margin_m"] is not None and sample["depth_margin_m"] <= 0.015:
                    oz = float(opt_pts[idx, 2])
                    if oz > 1e-4:
                        u_i = int(round(float(opt_pts[idx, 0]) * fx / oz + cx_k))
                        v_i = int(round(float(opt_pts[idx, 1]) * fy / oz + cy_k))
                        if 0 <= u_i < w_c and 0 <= v_i < h_c and view.is_pixel_valid(u_i, v_i):
                            surf_xyz = view.backproject_pixel(u_i, v_i)
                            if (excl_boxes or excl_spheres) and _point_in_held_volume(surf_xyz):
                                held_hits_ignored += 1
                                continue
                            p_cur = all_pts[idx]
                            xy_dist = float(np.hypot(surf_xyz[0] - p_cur[0], surf_xyz[1] - p_cur[1]))
                            # When entering a registered receptacle with merged interior memory, an oblique
                            # ray grazing the container's outer rim/wall outside the interior cavity must not
                            # false-block a corridor that clears the wall by >= corridor_radius + 12 mm!
                            if region_mem is not None:
                                rx0, rx1, ry0, ry1 = region_mem.interior_bounds_xy_m
                                p_in_cav = (rx0 <= float(p_cur[0]) <= rx1) and (ry0 <= float(p_cur[1]) <= ry1)
                                s_outside_cav = not ((rx0 <= float(surf_xyz[0]) <= rx1) and (ry0 <= float(surf_xyz[1]) <= ry1))
                                if p_in_cav and s_outside_cav and xy_dist >= (eff_corridor_radius + 0.012):
                                    continue
                            # 1) Anisotropic 3D distance to swept corridor cross-section (catches overhanging shelves
                            #    and narrow side walls without false-blocking on wide adjacent shelf walls!)
                            rel_s = surf_xyz - start
                            along = float(np.dot(rel_s, axis))
                            perp_s = rel_s - np.clip(along, 0.0, total_dist) * axis
                            near_3d = (
                                -0.04 <= along <= total_dist + 0.02
                                and abs(float(np.dot(perp_s, u_vec))) <= u_hit_tol
                                and abs(float(np.dot(perp_s, v_vec))) <= v_hit_tol
                            )
                            # 2) Directly above corridor footprint (catches solid pillars seen from overhead
                            #    while rejecting distant foreground occluders like a robot arm along an oblique ray!)
                            above_pillar = xy_dist <= pillar_xy_tol and float(surf_xyz[2]) >= float(p_cur[2]) - 0.015
                            if near_3d or above_pillar:
                                blocked_any[idx] = True

        # Certify interior cavity corridor points via persisted close-up region views when available
        if region_mem is not None and region_mem.views:
            for mem_view in region_mem.views.values():
                opt_m = mem_view.world_to_optical(all_pts)
                fx_m, fy_m, cx_m, cy_m = mem_view.intrinsics_tuple
                hm, wm = mem_view.image_height, mem_view.image_width
                for idx in range(len(all_pts)):
                    oz = float(opt_m[idx, 2])
                    if not (max(0.03, mem_view.min_depth_m) <= oz <= mem_view.max_depth_m):
                        continue
                    u_i = int(round(float(opt_m[idx, 0]) * fx_m / oz + cx_m))
                    v_i = int(round(float(opt_m[idx, 1]) * fy_m / oz + cy_m))
                    if not (0 <= u_i < wm and 0 <= v_i < hm and mem_view.is_pixel_valid(u_i, v_i)):
                        continue
                    z_obs = float(mem_view.depth_m[v_i, u_i])
                    if z_obs > (oz + 0.015):
                        free_any[idx] = True
                    elif z_obs <= (oz + 0.015):
                        surf_m = mem_view.backproject_pixel(u_i, v_i)
                        if (excl_boxes or excl_spheres) and _point_in_held_volume(surf_m):
                            continue
                        p_cur = all_pts[idx]
                        xy_d = float(np.hypot(surf_m[0] - p_cur[0], surf_m[1] - p_cur[1]))
                        if xy_d <= (eff_corridor_radius + 0.012) and float(surf_m[2]) >= float(p_cur[2]) - 0.015:
                            blocked_any[idx] = True

        held_meta = {
            "excluded_held_entity_ids": sorted(effective_held_ids),
            "excluded_held_hit_count": int(held_hits_ignored),
            "effective_corridor_radius_m": round(eff_corridor_radius, 5),
        }
        max_safe = 0.0
        for step_i, d in enumerate(dists):
            sl = slice(step_i * n_off, (step_i + 1) * n_off)
            if blocked_any[sl].any():
                b_local = int(np.argmax(blocked_any[sl]))
                obs_xyz = tuple(float(v) for v in all_pts[step_i * n_off + b_local])
                safe_d = max(0.0, float(d) - safety_margin_m)
                return ApproachClearanceVerdict(
                    decision="blocked",
                    start_xyz_m=tuple(float(v) for v in start),
                    target_xyz_m=tuple(float(v) for v in target),
                    requested_distance_m=total_dist,
                    max_safe_distance_m=safe_d,
                    first_obstacle_xyz_m=obs_xyz,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="obstacle_surface_measured_in_approach_corridor",
                    metrics={**fresh_metrics, **held_meta, "corridor_steps": len(dists), "blocked_step_index": step_i},
                )
            if not free_any[sl].all():
                return ApproachClearanceVerdict(
                    decision="unknown",
                    start_xyz_m=tuple(float(v) for v in start),
                    target_xyz_m=tuple(float(v) for v in target),
                    requested_distance_m=total_dist,
                    max_safe_distance_m=max_safe,
                    first_obstacle_xyz_m=None,
                    scene_cursor=rec.cursor,
                    supporting_observations=supporting,
                    decision_ns=decision_ns,
                    decision_clock_id=decision_clock_id,
                    freshness_status=fresh_status,
                    reason="approach_corridor_unobserved_or_occluded",
                    missing_evidence=("corridor_depth_coverage",),
                    reobservation_hint=ReobservationHint(
                        missing_evidence=("corridor_depth_coverage",),
                        target_entity_id=None,
                        region_id=None,
                        recommended_camera_role="mobile",
                        recommended_camera_id=self._select_mobile_camera_id(rec),
                        recommended_viewpoint_xyz_m=tuple(float(v) for v in (start + 0.5 * delta + np.array([0.0, 0.0, 0.15]))),
                        reason="Observe unobserved segment of approach corridor before dispatching motion.",
                    ),
                    metrics={**fresh_metrics, **held_meta, "corridor_steps": len(dists), "unobserved_step_index": step_i},
                )
            max_safe = float(d)

        return ApproachClearanceVerdict(
            decision="clear",
            start_xyz_m=tuple(float(v) for v in start),
            target_xyz_m=tuple(float(v) for v in target),
            requested_distance_m=total_dist,
            max_safe_distance_m=total_dist,
            first_obstacle_xyz_m=None,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="approach_corridor_certified_free",
            metrics={**fresh_metrics, **held_meta, "corridor_steps": len(dists)},
        )

    def _resolve_pillar1_entity_and_support(
        self,
        rec: _PublishedRevisionRecord,
        entity_id: str,
        raw_seed: tuple[float, float, float],
        *,
        cursor_supplied: bool = False,
        explicit_entity_obb: Any | None = None,
        explicit_support_plane_z_m: float | None = None,
    ) -> dict[str, Any]:
        """Resolve matching Pillar 1 ``ObjectState3D`` OBB, neighbor exclusions, and local ``support_z``.

        Strictly honors the queried revision ``rec.cursor`` (only consulting current store head on
        same epoch when ``cursor_supplied=False`` and ``rec.cursor`` carries no ``entity_states_3d``).
        """
        sx, sy, sz = (float(raw_seed[0]), float(raw_seed[1]), float(raw_seed[2]))
        views_list = list(rec.views.values())
        snap = self.store.snapshot_at(rec.cursor)
        if snap is None:
            snap = rec.snapshot
        states_3d: Mapping[str, Any] = getattr(snap, "entity_states_3d", None) or {}
        if not states_3d and not cursor_supplied:
            head_snap = self.store.snapshot()
            if head_snap.cursor.epoch == rec.cursor.epoch:
                states_3d = getattr(head_snap, "entity_states_3d", None) or {}

        matched_state: Any | None = None
        matched_eid: str | None = None
        resolved_obb: Any | None = explicit_entity_obb
        obb_source = "explicit_obb" if explicit_entity_obb is not None else "none"

        if resolved_obb is None and states_3d:
            # 1. Exact entity_id match in Pillar 1 EntityGraph
            cand_exact = states_3d.get(str(entity_id))
            if cand_exact is not None and getattr(cand_exact, "visibility", "unknown") in ("verified", "partial"):
                spec_e = _normalize_obb_spec(cand_exact)
                if spec_e is not None:
                    c_e, ext_e, R_e = spec_e
                    rel = np.array([sx - c_e[0], sy - c_e[1], sz - c_e[2]], dtype=np.float64)
                    loc = R_e.T @ rel
                    gap = np.maximum(0.0, np.abs(loc) - 0.5 * ext_e)
                    if float(np.linalg.norm(gap)) <= 0.12:
                        matched_state = cand_exact
                        matched_eid = str(entity_id)
                        resolved_obb = cand_exact.obb
                        obb_source = "pillar1_entity_id"

            # 2. Nearest mask-backed (or bound) Pillar 1 entity enclosing/abutting raw_seed
            if matched_state is None:
                best_key: tuple[int, float, float] | None = None
                for eid_k, st_k in states_3d.items():
                    if getattr(st_k, "visibility", "unknown") not in ("verified", "partial"):
                        continue
                    prov = getattr(st_k, "provenance_sources", ()) or ()
                    is_mask_backed = any(str(p).startswith("mask:") for p in prov)
                    if not is_mask_backed and str(eid_k) not in self._bound_entities:
                        continue
                    spec_k = _normalize_obb_spec(st_k)
                    if spec_k is None:
                        continue
                    c_k, ext_k, R_k = spec_k
                    if max(float(ext_k[0]), float(ext_k[1])) > 0.45:
                        continue
                    rel_xy = np.array([sx - c_k[0], sy - c_k[1]], dtype=np.float64)
                    lx = float(rel_xy[0] * R_k[0, 0] + rel_xy[1] * R_k[1, 0])
                    ly = float(rel_xy[0] * R_k[0, 1] + rel_xy[1] * R_k[1, 1])
                    z_lo = float(c_k[2] - 0.5 * ext_k[2])
                    z_hi = float(c_k[2] + 0.5 * ext_k[2])
                    if (
                        abs(lx) <= 0.5 * float(ext_k[0]) + 0.025
                        and abs(ly) <= 0.5 * float(ext_k[1]) + 0.025
                        and (z_lo - 0.03) <= sz <= (z_hi + 0.04)
                    ):
                        cdist = float(np.hypot(sx - c_k[0], sy - c_k[1]))
                        area = float(ext_k[0] * ext_k[1])
                        rank_key = (0 if is_mask_backed else 1, cdist, area)
                        if best_key is None or rank_key < best_key:
                            best_key = rank_key
                            matched_state = st_k
                            matched_eid = str(eid_k)
                            resolved_obb = st_k.obb
                            obb_source = "pillar1_seed_mask_match"

        # Collect disjoint neighboring Pillar 1 entities so nearby walls/neighbors are excluded
        exclude_obbs: list[Any] = []
        if states_3d:
            sup_ids = set(getattr(matched_state, "supported_by", ()) or ()) if matched_state is not None else set()
            con_ids = set(getattr(matched_state, "contained_in", ()) or ()) if matched_state is not None else set()
            for eid_o, st_o in states_3d.items():
                if matched_eid is not None and str(eid_o) == matched_eid:
                    continue
                if str(eid_o) in sup_ids or str(eid_o) in con_ids:
                    continue
                if getattr(st_o, "visibility", "unknown") not in ("verified", "partial"):
                    continue
                spec_o = _normalize_obb_spec(st_o)
                if spec_o is None:
                    continue
                c_o, ext_o, R_o = spec_o
                if float(np.hypot(sx - c_o[0], sy - c_o[1])) > 0.45:
                    continue
                # Never exclude an enclosing container that covers the seed itself
                rel_xy = np.array([sx - c_o[0], sy - c_o[1]], dtype=np.float64)
                lx = float(rel_xy[0] * R_o[0, 0] + rel_xy[1] * R_o[1, 0])
                ly = float(rel_xy[0] * R_o[0, 1] + rel_xy[1] * R_o[1, 1])
                z_lo_o = float(c_o[2] - 0.5 * ext_o[2])
                z_hi_o = float(c_o[2] + 0.5 * ext_o[2])
                if abs(lx) <= 0.5 * float(ext_o[0]) and abs(ly) <= 0.5 * float(ext_o[1]) and z_lo_o <= sz <= z_hi_o:
                    continue
                exclude_obbs.append(st_o.obb)

        # Resolve local support_z cleanly without inheriting a lower global countertop for elevated shelves
        support_z: float | None = None
        support_z_source = "global_plane"
        obb_spec = _normalize_obb_spec(resolved_obb)

        if explicit_support_plane_z_m is not None and np.isfinite(float(explicit_support_plane_z_m)):
            support_z = float(explicit_support_plane_z_m)
            support_z_source = "explicit"
        elif obb_spec is not None:
            obb_min_z = float(obb_spec[0][2] - 0.5 * obb_spec[1][2])
            height_obj = getattr(matched_state, "height", None) if matched_state is not None else None
            # If Pillar 1 extended an OBB down to a lower plane, check if a local shelf sits right at height.z_min_m
            cand_min_z = obb_min_z
            if height_obj is not None and hasattr(height_obj, "z_min_m"):
                hz_min = float(height_obj.z_min_m)
                hz_max = float(getattr(height_obj, "z_max_m", hz_min))
                # Only probe for an elevated shelf at z_min_m when the cluster actually has
                # measured vertical thickness (not a single-depth top-down flat top face).
                if np.isfinite(hz_min) and (hz_max - hz_min) >= 0.012 and (hz_min - obb_min_z) > 0.04:
                    z_shelf_probe = estimate_local_support_plane_z(
                        views_list,
                        raw_seed,
                        obb_spec=obb_spec,
                        obb_min_z_m=hz_min,
                    )
                    if z_shelf_probe is not None and abs(z_shelf_probe - hz_min) <= 0.03:
                        cand_min_z = hz_min
            z_from_obb = estimate_local_support_plane_z(
                views_list,
                raw_seed,
                obb_spec=obb_spec,
                obb_min_z_m=cand_min_z,
            )
            support_z = float(z_from_obb) if z_from_obb is not None else cand_min_z
            support_z_source = "pillar1_obb_local_support"

        if support_z is None:
            # Only reuse a registered region's support plane when the seed actually lies inside/above that region
            best_reg: WorkspaceRegion3D | None = None
            for reg in self._regions.values():
                rx0, rx1, ry0, ry1 = reg.outer_bounds_xy_m
                if (rx0 - 0.04) <= sx <= (rx1 + 0.04) and (ry0 - 0.04) <= sy <= (ry1 + 0.04):
                    dz = sz - float(reg.support_plane_z_m)
                    if 0.005 <= dz <= 0.28:
                        if best_reg is None or float(reg.support_plane_z_m) > float(best_reg.support_plane_z_m):
                            best_reg = reg
            if best_reg is not None:
                support_z = float(best_reg.support_plane_z_m)
                support_z_source = f"region:{best_reg.region_id}"

        if support_z is None:
            z_local = estimate_local_support_plane_z(views_list, raw_seed)
            if z_local is not None:
                support_z = float(z_local)
                support_z_source = "local_rgbd_support"

        if support_z is None:
            first_region = next(iter(self._regions.values()), None)
            if first_region is not None and 0.005 <= (sz - float(first_region.support_plane_z_m)) <= 0.30:
                support_z = float(first_region.support_plane_z_m)
                support_z_source = f"fallback_region:{first_region.region_id}"
            else:
                primary_cam = self._select_primary_camera(rec)
                v_p = rec.views[primary_cam]
                support_z = estimate_support_plane_z(
                    v_p.depth_to_world()[v_p.effective_valid_mask()],
                    workspace_xy=self._workspace_bounds_xy_m,
                )
                support_z_source = "global_plane"

        return {
            "support_z": float(support_z),
            "support_z_source": support_z_source,
            "entity_obb": resolved_obb,
            "obb_source": obb_source,
            "pillar1_entity_id": matched_eid,
            "exclude_obbs": tuple(exclude_obbs),
        }

    def assess_grasp_geometry(
        self,
        entity_id: str,
        *,
        cursor: SceneCursor | None = None,
        seed_world_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        max_jaw_width_m: float = 0.080,
        jaw_margin_m: float = 0.005,
        finger_thickness_m: float = 0.015,
        grasp_depth_below_top_m: float = 0.018,
        min_support_clearance_m: float = 0.018,
        approach_height_m: float = 0.085,
        corridor_radius_m: float = 0.020,
        entity_mask_by_camera: Mapping[str, np.ndarray] | None = None,
        entity_obb: Any | None = None,
        support_plane_z_m: float | None = None,
        use_merged_region_memory: bool = True,
        parallax_correction: bool = True,
        base_xy_m: Sequence[float] | None = None,
        r_vertical_max_m: float | None = None,
        max_approach_tilt_rad: float = 0.0,
        open_jaw_span_m: float | None = None,
        finger_pad_length_m: float = 0.045,
        wrist_to_tcp_m: float = 0.125,
    ) -> GraspGeometryVerdict:
        """Synthesize and certify a collision-free, table-cleared 3D grasp geometry for ``entity_id``.

        Reconstructs the multi-view 3D surface geometry around the bound entity (or explicit
        ``seed_world_xyz_m``), eliminates oblique single-pixel edge/wall bias, guarantees
        ``grasp_z >= support_plane_z + min_support_clearance_m``, checks gripper jaw-width
        feasibility and lateral finger clearance against nearby obstacles, and certifies the
        vertical approach corridor via ``SpatialSnapshot.free_space_at_points``.
        """
        rec, ephemeral_fallback_metrics = self._resolve_depth_aligned_record(cursor)
        if rec is None:
            cur = self.store.snapshot().cursor
            return GraspGeometryVerdict(
                decision="unavailable",
                entity_id=entity_id,
                entity_geometry=None,
                grasp_xyz_m=None,
                safe_top_reference_xyz_m=None,
                pregrasp_xyz_m=None,
                grasp_yaw_rad=None,
                table_clearance_m=None,
                jaw_clearance_m=None,
                refinement_shift_m=None,
                approach_clearance=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="no_published_scene_revision",
                missing_evidence=("scene_observation",),
            )

        active_cams = list(rec.views.keys())
        supporting = tuple(rec.supporting[c] for c in active_cams)
        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            rec, active_cams, decision_ns=decision_ns, decision_clock_id=decision_clock_id, maximum_age_ns=maximum_age_ns
        )
        if fresh_status != "fresh":
            return GraspGeometryVerdict(
                decision="unknown",
                entity_id=entity_id,
                entity_geometry=None,
                grasp_xyz_m=None,
                safe_top_reference_xyz_m=None,
                pregrasp_xyz_m=None,
                grasp_yaw_rad=None,
                table_clearance_m=None,
                jaw_clearance_m=None,
                refinement_shift_m=None,
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="observation_not_fresh_for_grasp_geometry",
                missing_evidence=tuple(fresh_missing),
                reobservation_hint=ReobservationHint(
                    missing_evidence=tuple(fresh_missing),
                    target_entity_id=entity_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=None,
                    reason="Acquire fresh calibrated RGB-D observations in the decision clock domain.",
                ),
                metrics=fresh_metrics,
            )

        self._verify_registered_depths(rec, active_cams)

        # Resolve 3D seed: explicit, bound entity, or verified/region-backed Pillar 1 ObjectState3D at rec.cursor!
        raw_seed: tuple[float, float, float] | None = seed_world_xyz_m
        if raw_seed is None:
            if entity_id not in self._bound_entities:
                snap_rec = self.store.snapshot_at(rec.cursor)
                st_p1 = (
                    snap_rec.entity_states_3d.get(entity_id)
                    if snap_rec is not None and snap_rec.entity_states_3d
                    else None
                )
                p1_vis = getattr(st_p1, "visibility", "unknown") if st_p1 is not None else "unknown"
                p1_mem_ok = (
                    use_merged_region_memory
                    and st_p1 is not None
                    and p1_vis == "occluded"
                    and hasattr(st_p1, "obb")
                    and self.find_merged_region_memory_for_point(
                        st_p1.obb.center_xyz_m,
                        target_cursor=rec.cursor,
                        live_views=rec.views,
                    )
                    is not None
                )
                if (
                    st_p1 is not None
                    and (p1_vis in ("verified", "partial") or p1_mem_ok)
                    and hasattr(st_p1, "obb")
                ):
                    raw_seed = tuple(float(v) for v in st_p1.obb.center_xyz_m)
                else:
                    return GraspGeometryVerdict(
                        decision="unknown",
                        entity_id=entity_id,
                        entity_geometry=None,
                        grasp_xyz_m=None,
                        safe_top_reference_xyz_m=None,
                        pregrasp_xyz_m=None,
                        grasp_yaw_rad=None,
                        table_clearance_m=None,
                        jaw_clearance_m=None,
                        refinement_shift_m=None,
                        approach_clearance=None,
                        scene_cursor=rec.cursor,
                        supporting_observations=supporting,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        freshness_status=fresh_status,
                        reason="entity_not_bound_and_no_seed_provided",
                        missing_evidence=(f"entity_binding:{entity_id}",),
                        metrics=fresh_metrics,
                    )
            else:
                b_status, b_reason, _, _, b_xyz, b_metrics = self._evaluate_bound_entity(rec, entity_id)
                if b_status != "stationary" or b_xyz is None:
                    bound = self._bound_entities[entity_id]
                    if (
                        use_merged_region_memory
                        and b_status in ("occluded", "out_of_fov", "unknown")
                        and self.find_merged_region_memory_for_point(
                            bound.world_xyz_m,
                            target_cursor=rec.cursor,
                            live_views=rec.views,
                        )
                        is not None
                    ):
                        raw_seed = tuple(float(v) for v in bound.world_xyz_m)
                    else:
                        hint_xyz = (bound.world_xyz_m[0], bound.world_xyz_m[1], bound.world_xyz_m[2] + 0.22)
                        return GraspGeometryVerdict(
                            decision="unknown",
                            entity_id=entity_id,
                            entity_geometry=None,
                            grasp_xyz_m=None,
                            safe_top_reference_xyz_m=None,
                            pregrasp_xyz_m=None,
                            grasp_yaw_rad=None,
                            table_clearance_m=None,
                            jaw_clearance_m=None,
                            refinement_shift_m=None,
                            approach_clearance=None,
                            scene_cursor=rec.cursor,
                            supporting_observations=supporting,
                            decision_ns=decision_ns,
                            decision_clock_id=decision_clock_id,
                            freshness_status=fresh_status,
                            reason=f"bound_entity_not_confirmed_stationary:{b_status}:{b_reason}",
                            missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                            reobservation_hint=ReobservationHint(
                                missing_evidence=(f"unoccluded_entity_surface:{entity_id}",),
                                target_entity_id=entity_id,
                                region_id=None,
                                recommended_camera_role="mobile",
                                recommended_camera_id=self._select_mobile_camera_id(rec),
                                recommended_viewpoint_xyz_m=hint_xyz,
                                reason="Re-observe target entity surface before synthesizing grasp geometry.",
                            ),
                            metrics={**fresh_metrics, **b_metrics},
                        )
                else:
                    raw_seed = b_xyz

        # Resolve Pillar 1 entity OBB / local support plane Z without inheriting a lower global countertop
        ctx = self._resolve_pillar1_entity_and_support(
            rec,
            entity_id,
            raw_seed,
            cursor_supplied=bool(cursor is not None or ephemeral_fallback_metrics),
            explicit_entity_obb=entity_obb,
            explicit_support_plane_z_m=support_plane_z_m,
        )
        support_z = float(ctx["support_z"])

        recon_views, merged_reg_id = self.augment_views_with_region_memory(
            list(rec.views.values()),
            raw_seed,
            target_cursor=rec.cursor,
            live_views=rec.views,
            use_merged_region_memory=use_merged_region_memory,
        )
        pitch = 0.003
        geom, (zmax, obs, entity_mask, gx0, gy0) = reconstruct_entity_geometry_from_rgbd(
            recon_views,
            entity_id=entity_id,
            seed_world_xyz_m=raw_seed,
            support_plane_z_m=support_z,
            search_radius_m=0.14,
            pitch_m=pitch,
            entity_mask_by_camera=entity_mask_by_camera,
            entity_obb=ctx["entity_obb"],
            exclude_obbs=ctx["exclude_obbs"],
        )
        if geom is None:
            return GraspGeometryVerdict(
                decision="unknown",
                entity_id=entity_id,
                entity_geometry=None,
                grasp_xyz_m=None,
                safe_top_reference_xyz_m=None,
                pregrasp_xyz_m=None,
                grasp_yaw_rad=None,
                table_clearance_m=None,
                jaw_clearance_m=None,
                refinement_shift_m=None,
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="entity_3d_geometry_not_reconstructible",
                missing_evidence=(f"entity_3d_depth:{entity_id}",),
                reobservation_hint=ReobservationHint(
                    missing_evidence=(f"entity_3d_depth:{entity_id}",),
                    target_entity_id=entity_id,
                    region_id=None,
                    recommended_camera_role="mobile",
                    recommended_camera_id=self._select_mobile_camera_id(rec),
                    recommended_viewpoint_xyz_m=(raw_seed[0], raw_seed[1], raw_seed[2] + 0.22),
                    reason="Inspect target entity overhead to reconstruct its 3D grasp surface.",
                ),
                metrics=fresh_metrics,
            )

        top_cx, top_cy, top_z = geom.top_centroid_xyz_m
        # Guarantee safe Z strictly above support plane to prevent tabletop collisions!
        safe_grasp_z = max(top_z - grasp_depth_below_top_m, support_z + min_support_clearance_m)
        table_clearance_m = safe_grasp_z - support_z
        parallax_applied = False
        grasp_cx, grasp_cy = float(top_cx), float(top_cy)
        if parallax_correction and geom.parallax_corrected:
            shaft_xy = _shaft_xy_at_z(geom, safe_grasp_z)
            if shaft_xy is not None:
                grasp_cx, grasp_cy = float(shaft_xy[0]), float(shaft_xy[1])
                parallax_applied = True
        grasp_xyz = (grasp_cx, grasp_cy, float(safe_grasp_z))
        safe_top_ref_xyz = (grasp_cx, grasp_cy, float(safe_grasp_z + grasp_depth_below_top_m))
        pregrasp_xyz = (grasp_cx, grasp_cy, float(top_z + approach_height_m))
        refinement_shift_m = float(np.linalg.norm(np.asarray(grasp_xyz) - np.asarray(raw_seed)))
        shaft_metrics = {
            "parallax_corrected": bool(parallax_applied),
            "base_contact_xy_m": list(geom.base_contact_xy_m) if geom.base_contact_xy_m is not None else None,
            "standing_axis_xyz": list(geom.standing_axis_xyz) if geom.standing_axis_xyz is not None else None,
            **ephemeral_fallback_metrics,
        }

        # Optional reach-capability envelope check (es-2j2)
        reach_mode_val = "vertical_center"
        reach_info_metrics: dict[str, Any] = {}
        if base_xy_m is not None and r_vertical_max_m is not None:
            bx_g, by_g = float(base_xy_m[0]), float(base_xy_m[1])
            r_vmax_g = max(0.05, float(r_vertical_max_m))
            max_tilt_g = max(0.0, min(math.radians(60.0), float(max_approach_tilt_rad)))
            eff_wrist_g = max(float(finger_pad_length_m) + 0.055, float(wrist_to_tcp_m))
            r_target_g = float(math.hypot(grasp_cx - bx_g, grasp_cy - by_g))
            reach_info_metrics = {
                "base_xy_m": [round(bx_g, 5), round(by_g, 5)],
                "r_vertical_max_m": round(r_vmax_g, 5),
                "max_approach_tilt_rad": round(max_tilt_g, 5),
                "entity_radial_distance_m": round(r_target_g, 5),
            }
            if r_target_g > r_vmax_g + 1e-4:
                extra_reach_g = eff_wrist_g * math.sin(max_tilt_g)
                if max_tilt_g <= 0.01 or (r_target_g - r_vmax_g) > extra_reach_g + 1e-4:
                    return GraspGeometryVerdict(
                        decision="unreachable",
                        entity_id=entity_id,
                        entity_geometry=geom,
                        grasp_xyz_m=grasp_xyz,
                        safe_top_reference_xyz_m=safe_top_ref_xyz,
                        pregrasp_xyz_m=pregrasp_xyz,
                        grasp_yaw_rad=None,
                        table_clearance_m=float(table_clearance_m),
                        jaw_clearance_m=None,
                        refinement_shift_m=refinement_shift_m,
                        approach_clearance=None,
                        scene_cursor=rec.cursor,
                        supporting_observations=supporting,
                        decision_ns=decision_ns,
                        decision_clock_id=decision_clock_id,
                        freshness_status=fresh_status,
                        reason="grasp_target_exceeds_workspace_reach",
                        metrics={**fresh_metrics, **shaft_metrics, **reach_info_metrics},
                        base_contact_xy_m=geom.base_contact_xy_m,
                        standing_axis_xyz=geom.standing_axis_xyz,
                        parallax_corrected=bool(parallax_applied),
                        reach_mode="unreachable",
                        support_clearance_m=round(float(table_clearance_m), 5),
                    )
                reach_mode_val = "tilted_approach"

        # Check physical jaw-width feasibility
        if geom.minor_width_m > max_jaw_width_m - jaw_margin_m:
            return GraspGeometryVerdict(
                decision="blocked",
                entity_id=entity_id,
                entity_geometry=geom,
                grasp_xyz_m=grasp_xyz,
                safe_top_reference_xyz_m=safe_top_ref_xyz,
                pregrasp_xyz_m=pregrasp_xyz,
                grasp_yaw_rad=None,
                table_clearance_m=float(table_clearance_m),
                jaw_clearance_m=0.0,
                refinement_shift_m=refinement_shift_m,
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="object_minor_width_exceeds_max_jaw_width",
                metrics={
                    **fresh_metrics,
                    **shaft_metrics,
                    "minor_width_m": geom.minor_width_m,
                    "max_jaw_width_m": max_jaw_width_m,
                },
                base_contact_xy_m=geom.base_contact_xy_m,
                standing_axis_xyz=geom.standing_axis_xyz,
                parallax_corrected=bool(parallax_applied),
            )

        # Evaluate lateral jaw-finger clearance against surrounding non-entity obstacles
        non_entity_obs = obs & (~entity_mask) & (zmax > safe_grasp_z - 0.010)
        obs_ix, obs_iy = np.where(non_entity_obs)
        obs_xy = (
            np.column_stack([gx0 + (obs_ix + 0.5) * pitch, gy0 + (obs_iy + 0.5) * pitch])
            if len(obs_ix) > 0
            else np.zeros((0, 2), dtype=np.float64)
        )
        candidate_yaws = [
            float(geom.principal_axis_yaw_rad + 0.5 * np.pi),
            0.0,
            float(0.25 * np.pi),
            float(0.5 * np.pi),
            float(0.75 * np.pi),
        ]
        pad_offset = 0.5 * geom.minor_width_m + 0.5 * finger_thickness_m + 0.004
        best_yaw = candidate_yaws[0]
        best_jaw_clr = -1.0
        for yaw in candidate_yaws:
            dx = pad_offset * float(np.cos(yaw))
            dy = pad_offset * float(np.sin(yaw))
            p_pos = np.array([grasp_cx + dx, grasp_cy + dy], dtype=np.float64)
            p_neg = np.array([grasp_cx - dx, grasp_cy - dy], dtype=np.float64)
            if len(obs_xy) > 0:
                d_pos = float(np.min(np.linalg.norm(obs_xy - p_pos, axis=1))) - 0.5 * finger_thickness_m
                d_neg = float(np.min(np.linalg.norm(obs_xy - p_neg, axis=1))) - 0.5 * finger_thickness_m
                clr = min(d_pos, d_neg)
            else:
                clr = 0.10
            if clr > best_jaw_clr:
                best_jaw_clr = clr
                best_yaw = yaw

        if best_jaw_clr < 0.004:
            return GraspGeometryVerdict(
                decision="blocked",
                entity_id=entity_id,
                entity_geometry=geom,
                grasp_xyz_m=grasp_xyz,
                safe_top_reference_xyz_m=safe_top_ref_xyz,
                pregrasp_xyz_m=pregrasp_xyz,
                grasp_yaw_rad=best_yaw,
                table_clearance_m=float(table_clearance_m),
                jaw_clearance_m=float(best_jaw_clr),
                refinement_shift_m=refinement_shift_m,
                approach_clearance=None,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="lateral_jaw_clearance_blocked_by_neighboring_obstacle",
                metrics={**fresh_metrics, **shaft_metrics, "best_jaw_clearance_m": float(best_jaw_clr)},
                base_contact_xy_m=geom.base_contact_xy_m,
                standing_axis_xyz=geom.standing_axis_xyz,
                parallax_corrected=bool(parallax_applied),
            )

        # Certify vertical approach corridor from pregrasp down to above object top surface
        approach_end = (grasp_cx, grasp_cy, float(top_z + 0.020))
        approach = self.assess_approach_clearance(
            pregrasp_xyz,
            approach_end,
            cursor=rec.cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            corridor_radius_m=corridor_radius_m,
            step_m=0.020,
            safety_margin_m=0.015,
        )
        if approach.decision == "blocked":
            return GraspGeometryVerdict(
                decision="blocked",
                entity_id=entity_id,
                entity_geometry=geom,
                grasp_xyz_m=grasp_xyz,
                safe_top_reference_xyz_m=safe_top_ref_xyz,
                pregrasp_xyz_m=pregrasp_xyz,
                grasp_yaw_rad=best_yaw,
                table_clearance_m=float(table_clearance_m),
                jaw_clearance_m=float(best_jaw_clr),
                refinement_shift_m=refinement_shift_m,
                approach_clearance=approach,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="vertical_approach_corridor_blocked",
                metrics={**fresh_metrics, **shaft_metrics, "approach_max_safe_m": approach.max_safe_distance_m},
                base_contact_xy_m=geom.base_contact_xy_m,
                standing_axis_xyz=geom.standing_axis_xyz,
                parallax_corrected=bool(parallax_applied),
            )
        if approach.decision != "clear":
            return GraspGeometryVerdict(
                decision="unknown",
                entity_id=entity_id,
                entity_geometry=geom,
                grasp_xyz_m=grasp_xyz,
                safe_top_reference_xyz_m=safe_top_ref_xyz,
                pregrasp_xyz_m=pregrasp_xyz,
                grasp_yaw_rad=best_yaw,
                table_clearance_m=float(table_clearance_m),
                jaw_clearance_m=float(best_jaw_clr),
                refinement_shift_m=refinement_shift_m,
                approach_clearance=approach,
                scene_cursor=rec.cursor,
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="vertical_approach_corridor_unobserved",
                missing_evidence=("approach_corridor_depth",),
                reobservation_hint=approach.reobservation_hint,
                metrics={**fresh_metrics, **shaft_metrics},
                base_contact_xy_m=geom.base_contact_xy_m,
                standing_axis_xyz=geom.standing_axis_xyz,
                parallax_corrected=bool(parallax_applied),
            )

        return GraspGeometryVerdict(
            decision="ready",
            entity_id=entity_id,
            entity_geometry=geom,
            grasp_xyz_m=grasp_xyz,
            safe_top_reference_xyz_m=safe_top_ref_xyz,
            pregrasp_xyz_m=pregrasp_xyz,
            grasp_yaw_rad=best_yaw,
            table_clearance_m=float(table_clearance_m),
            jaw_clearance_m=float(best_jaw_clr),
            refinement_shift_m=refinement_shift_m,
            approach_clearance=approach,
            scene_cursor=rec.cursor,
            supporting_observations=supporting,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            reason="3d_grasp_geometry_and_approach_corridor_certified",
            metrics={
                **fresh_metrics,
                **shaft_metrics,
                **reach_info_metrics,
                "height_m": geom.height_m,
                "minor_width_m": geom.minor_width_m,
                "major_length_m": geom.major_length_m,
                "table_clearance_m": float(table_clearance_m),
                "jaw_clearance_m": float(best_jaw_clr),
                "refinement_shift_m": refinement_shift_m,
                "reach_mode": reach_mode_val,
                "support_clearance_m": round(float(table_clearance_m), 5),
            },
            top_surface_z_m=max(round(float(top_z), 6), float(safe_grasp_z)),
            pinch_z_m=float(safe_grasp_z),
            grasp_depth_below_top_m=round(
                max(0.0, max(round(float(top_z), 6), float(safe_grasp_z)) - float(safe_grasp_z)),
                6,
            ),
            base_contact_xy_m=geom.base_contact_xy_m,
            standing_axis_xyz=geom.standing_axis_xyz,
            parallax_corrected=bool(parallax_applied),
            reach_mode=reach_mode_val,
            support_clearance_m=round(float(table_clearance_m), 5),
        )

    # ------------------------------------------------------------------
    # EvidenceScene v3.6.0: Multi-station entity lifecycle, pure-geometry
    # 2D projection, and small 3D-ROI micro-change verification
    # ------------------------------------------------------------------

    def _active_camera_ids_for_record(
        self,
        rec: _PublishedRevisionRecord,
        *,
        camera_ids: Sequence[str] | None = None,
        prefer_current_station: bool = True,
    ) -> list[str]:
        """Select non-stale cameras for ``rec`` (respecting mobile-base station shifts)."""
        if camera_ids is not None:
            return [str(cid) for cid in camera_ids if str(cid) in rec.views]
        if prefer_current_station and rec.station_xyyaw is not None:
            same_station = [
                cid
                for cid in rec.views.keys()
                if cid in rec.updated_cameras
                or _stations_close(rec.camera_stations.get(cid), rec.station_xyyaw)
            ]
            if same_station:
                return same_station
        if prefer_current_station and rec.updated_cameras:
            return [cid for cid in rec.updated_cameras if cid in rec.views]
        return list(rec.views.keys())

    def register_affordance_anchor(
        self,
        anchor_id: str,
        world_xyz_m: Sequence[float],
        *,
        entity_id: str | None = None,
        kind: str = "affordance",
        cursor: SceneCursor | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MeasuredAffordanceAnchor:
        """Atomically register or update a measured 3D affordance anchor inside ``SceneStore``."""
        arr = np.asarray(world_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError("world_xyz_m must contain finite 3D coordinates")
        head = self.store.snapshot()
        cur = self._coerce_cursor(cursor) if cursor is not None else head.cursor
        anchor = MeasuredAffordanceAnchor(
            anchor_id=str(anchor_id),
            entity_id=str(entity_id) if entity_id is not None else None,
            kind=str(kind),
            world_xyz_m=(float(arr[0]), float(arr[1]), float(arr[2])),
            cursor=cur,
            metadata=dict(metadata) if metadata else {},
        )
        if head.affordance_anchors.get(anchor.anchor_id) == anchor:
            return anchor
        self.store.publish_affordance_anchors(head.cursor, {anchor.anchor_id: anchor})
        return anchor

    def set_entity_affordance_anchors(
        self,
        entity_id: str,
        anchors: Sequence[MeasuredAffordanceAnchor],
    ) -> None:
        """Atomically replace all ``SceneStore`` affordance anchors belonging to ``entity_id``."""
        head = self.store.snapshot()
        eid = str(entity_id)
        existing_for_eid = {k: v for k, v in head.affordance_anchors.items() if v.entity_id == eid}
        incoming = {anc.anchor_id: anc for anc in anchors}
        if existing_for_eid == incoming:
            return
        remove_ids = [k for k in existing_for_eid.keys() if k not in incoming]
        self.store.publish_affordance_anchors(head.cursor, incoming or None, remove_ids=remove_ids)

    def clear_affordance_anchors(self, entity_id: str | None = None) -> None:
        """Atomically clear ``SceneStore`` affordance anchors globally or for one ``entity_id``."""
        head = self.store.snapshot()
        if not head.affordance_anchors:
            return
        if entity_id is None:
            self.store.publish_affordance_anchors(head.cursor, clear=True)
            return
        eid = str(entity_id)
        remove_ids = [k for k, v in head.affordance_anchors.items() if v.entity_id == eid]
        if not remove_ids:
            return
        self.store.publish_affordance_anchors(head.cursor, remove_ids=remove_ids)

    def _commit_entity_lifecycle(
        self,
        rec: _PublishedRevisionRecord | None,
        entry: EntityLifecycleRecord,
        *,
        newly_verified: bool = False,
        cause: str = "observation",
    ) -> tuple[EntityLifecycleRecord, _PublishedRevisionRecord | None]:
        """Atomically publish an entity lifecycle update into `SceneStore` (single source of truth)."""
        head = self.store.snapshot()
        next_cur = SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)
        if newly_verified:
            last_cur: SceneCursor | None = next_cur
            age_rev = 0
        else:
            last_cur = entry.last_verified_cursor
            if last_cur is not None and (last_cur.scene_id != next_cur.scene_id or last_cur.epoch != next_cur.epoch):
                last_cur = None
            age_rev = max(0, int(next_cur.revision) - int(last_cur.revision)) if last_cur is not None else 0
        committed = EntityLifecycleRecord(
            entity_id=entry.entity_id,
            state=entry.state,
            world_xyz_m=entry.world_xyz_m,
            last_verified_cursor=last_cur,
            last_station_xyyaw=entry.last_station_xyyaw,
            age_revisions=age_rev,
            fov_status=entry.fov_status,
            observing_camera_id=entry.observing_camera_id,
            effector_id=entry.effector_id,
            reason=entry.reason,
            metrics=dict(entry.metrics),
        )
        # Unify semantic bind_entity IDs with anonymous Pillar 1 `obj_*` / hybrid residual `res_*` clusters
        # atomically so downstream swept_clearance / mark_entity_held / scene_delta share ONE entity ID.
        promoted_states: dict[str, Any] | None = None
        promoted_edges: tuple[Any, ...] | None = None
        eid_str = str(entry.entity_id)

        def _is_anon_cluster_id(raw_id: str) -> bool:
            for pfx in ("obj_", "res_"):
                if raw_id.startswith(pfx) and raw_id[len(pfx):].isdigit():
                    return True
            return False

        if (
            newly_verified
            and entry.world_xyz_m is not None
            and head.entity_states_3d
            and eid_str not in head.entity_states_3d
            and not _is_anon_cluster_id(eid_str)
        ):
            pt_b = np.asarray(entry.world_xyz_m, dtype=np.float64).reshape(3)
            best_anon: str | None = None
            best_gap = 0.045
            for cand_id, cand_st in head.entity_states_3d.items():
                cid_s = str(cand_id)
                if not _is_anon_cluster_id(cid_s):
                    continue
                if cid_s in self._bound_entities:
                    continue
                if getattr(cand_st, "visibility", "unknown") not in ("verified", "partial"):
                    continue
                spec = _normalize_obb_spec(cand_st)
                if spec is None:
                    continue
                c_w, ext_w, R_w = spec
                loc = R_w.T @ (pt_b - c_w)
                gap = float(np.linalg.norm(np.maximum(0.0, np.abs(loc) - 0.5 * ext_w)))
                if gap <= best_gap:
                    best_gap = gap
                    best_anon = cid_s
            if best_anon is not None:
                from dataclasses import replace as _dc_replace

                new_states: dict[str, Any] = {}
                for k_id, st_val in head.entity_states_3d.items():
                    if k_id == best_anon:
                        prov = tuple(dict.fromkeys((*st_val.provenance_sources, f"bind:{eid_str}", f"alias_from:{best_anon}")))
                        replace_kwargs: dict[str, Any] = {
                            "entity_id": eid_str,
                            "provenance_sources": prov,
                        }
                        if hasattr(st_val, "is_residual"):
                            replace_kwargs["is_residual"] = False
                        if hasattr(st_val, "promoted_from_residual_id"):
                            replace_kwargs["promoted_from_residual_id"] = best_anon
                        new_states[eid_str] = _dc_replace(st_val, **replace_kwargs)
                    else:
                        sup_b = tuple(eid_str if s == best_anon else s for s in st_val.supported_by)
                        con_b = tuple(eid_str if c == best_anon else c for c in st_val.contained_in)
                        if sup_b != st_val.supported_by or con_b != st_val.contained_in:
                            new_states[k_id] = _dc_replace(st_val, supported_by=sup_b, contained_in=con_b)
                        else:
                            new_states[k_id] = st_val
                promoted_states = new_states
                if head.relation_edges:
                    new_edges = []
                    for edge in head.relation_edges:
                        subj = eid_str if edge.subject_id == best_anon else edge.subject_id
                        obj = eid_str if edge.object_id == best_anon else edge.object_id
                        if subj != edge.subject_id or obj != edge.object_id:
                            new_edges.append(_dc_replace(edge, subject_id=subj, object_id=obj))
                        else:
                            new_edges.append(edge)
                    promoted_edges = tuple(new_edges)

        if promoted_states is not None:
            snap = self.store.commit_bundle(
                head.cursor,
                entity_lifecycles={eid_str: committed},
                entity_states_3d=promoted_states,
                replace_entity_states_3d=True,
                relation_edges=promoted_edges,
                cause=cause,
            )
        else:
            snap = self.store.publish_entity_lifecycle(head.cursor, committed, cause=cause)
        new_rec = self._resolve_record(snap.cursor)
        return committed, new_rec

    def register_entity_lifecycle(
        self,
        entity_id: str,
        world_xyz_m: Sequence[float],
        *,
        state: str = "in_fov_verified",
        station_xyyaw: Sequence[float] | None = None,
        cursor: SceneCursor | None = None,
        fov_status: str = "in_fov",
        observing_camera_id: str | None = None,
        effector_id: str | None = None,
        reason: str = "explicit_registration",
        metrics: Mapping[str, Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Explicitly register or seed a tracked entity's multi-station lifecycle state into `SceneStore`."""
        rec = self._resolve_record(cursor)
        head = self.store.snapshot()
        cur = rec.cursor if rec is not None else head.cursor
        eff_station = (
            _normalize_station_xyyaw(station_xyyaw)
            if station_xyyaw is not None
            else (rec.station_xyyaw if rec is not None else head.station_xyyaw)
        )
        arr = np.asarray(world_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError("world_xyz_m must contain finite 3D coordinates")
        eid = str(entity_id)
        newly_verified = str(state) in ("in_fov_verified", "relocated_verified")
        draft = EntityLifecycleRecord(
            entity_id=eid,
            state=str(state),
            world_xyz_m=(float(arr[0]), float(arr[1]), float(arr[2])),
            last_verified_cursor=cur,
            last_station_xyyaw=eff_station,
            age_revisions=0,
            fov_status=str(fov_status),
            observing_camera_id=observing_camera_id,
            effector_id=effector_id,
            reason=str(reason),
            metrics=dict(metrics) if metrics else {},
        )
        committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=newly_verified)
        return committed

    def _evaluate_single_entity_lifecycle(
        self,
        rec: _PublishedRevisionRecord,
        prev: EntityLifecycleRecord,
        *,
        active_cam_ids: Sequence[str],
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.015,
        occlude_margin_m: float = 0.020,
    ) -> EntityLifecycleRecord:
        """Update one entity's epistemic lifecycle record against ``rec`` without fabricating unobserved state."""
        cur_rev = int(rec.cursor.revision)
        last_cur = prev.last_verified_cursor
        age_rev = max(0, cur_rev - int(last_cur.revision)) if (last_cur is not None and last_cur.epoch == rec.cursor.epoch) else 0

        # Held entities travel with the robot across stations until explicitly released/relocated.
        if prev.state == "held_by_effector":
            eff_xyz = prev.world_xyz_m
            if prev.effector_id and prev.effector_id in rec.reference_poses_xyz_m:
                eff_xyz = rec.reference_poses_xyz_m[prev.effector_id]
            elif "effector" in rec.reference_poses_xyz_m:
                eff_xyz = rec.reference_poses_xyz_m["effector"]
            fov_st = "unknown"
            obs_cam: str | None = None
            if eff_xyz is not None and active_cam_ids:
                any_in = False
                for cid in active_cam_ids:
                    view = rec.views[cid]
                    proj = view.project_world_to_pixel(eff_xyz)
                    if proj is not None:
                        uf, vf, zc = proj
                        if 0.0 <= uf < view.image_width and 0.0 <= vf < view.image_height and view.min_depth_m <= zc <= view.max_depth_m:
                            any_in = True
                            obs_cam = cid
                            break
                fov_st = "in_fov" if any_in else "out_of_fov"
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="held_by_effector",
                world_xyz_m=eff_xyz,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status=fov_st,
                observing_camera_id=obs_cam,
                effector_id=prev.effector_id,
                reason="entity_held_by_effector",
                metrics={"station_xyyaw": list(rec.station_xyyaw) if rec.station_xyyaw is not None else None},
            )

        if prev.world_xyz_m is None or not active_cam_ids:
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="unknown" if prev.world_xyz_m is None else prev.state,
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="unknown",
                observing_camera_id=None,
                reason="no_active_views_for_lifecycle_evaluation",
            )

        target_xyz = np.asarray(prev.world_xyz_m, dtype=np.float64)
        bound = self._bound_entities.get(prev.entity_id)

        best_verified: tuple[float, str, tuple[float, float, float], dict[str, Any]] | None = None
        verified_cams: list[str] = []
        clear_missing: tuple[str, dict[str, Any]] | None = None
        clear_missing_cams: list[str] = []
        saw_occluded: tuple[str, dict[str, Any]] | None = None
        occluded_cams: list[str] = []
        saw_masked: tuple[str, dict[str, Any]] | None = None
        masked_cams: list[str] = []
        saw_ambiguous: tuple[str, dict[str, Any]] | None = None
        ambiguous_cams: list[str] = []
        any_in_frustum = False

        for cid in active_cam_ids:
            view = rec.views[cid]
            proj = view.project_world_to_pixel(target_xyz)
            if proj is None:
                continue
            uf, vf, z_exp = proj
            if not (view.min_depth_m <= z_exp <= view.max_depth_m):
                continue
            ui, vi = int(round(uf)), int(round(vf))
            h, w = view.image_height, view.image_width
            if not (0 <= ui < w and 0 <= vi < h):
                continue
            any_in_frustum = True
            self._verify_registered_depths(rec, [cid])

            r = max(1, min(self.patch_radius, 2))
            v0, v1 = max(0, vi - r), min(h, vi + r + 1)
            u0, u1 = max(0, ui - r), min(w, ui + r + 1)
            patch_d = view.depth_m[v0:v1, u0:u1]
            patch_val = view.effective_valid_mask()[v0:v1, u0:u1]
            valid_frac = float(np.mean(patch_val)) if patch_val.size else 0.0
            if valid_frac < 0.50:
                masked_cams.append(cid)
                saw_masked = (
                    cid,
                    {"camera_id": cid, "valid_fraction": round(valid_frac, 4), "pixel_uv": [ui, vi]},
                )
                continue

            valid_d = patch_d[patch_val]
            z_med = float(np.median(valid_d))
            z_min = float(np.min(valid_d))
            dz_med = z_med - z_exp
            dz_min = z_min - z_exp

            # 1. Foreground occlusion (arm/door/obstacle strictly in front of entity) -> MUST abstain as unknown!
            if dz_med < -occlude_margin_m:
                occluded_cams.append(cid)
                saw_occluded = (
                    cid,
                    {
                        "camera_id": cid,
                        "expected_depth_m": round(z_exp, 4),
                        "observed_depth_m": round(z_med, 4),
                        "depth_delta_m": round(dz_med, 4),
                        "pixel_uv": [ui, vi],
                    },
                )
                continue

            # 2. Surface hit at expected 3D position -> verify appearance if bound
            if abs(dz_med) <= surface_tol_m:
                sim = 1.0
                if bound is not None:
                    patch_rgb = view.rgb[v0:v1, u0:u1]
                    if view.calibration_id == bound.calibration_id and cid == bound.camera_id and patch_rgb.shape == bound.patch_rgb.shape:
                        c_err = np.max(np.abs(patch_rgb.astype(np.float64) - bound.patch_rgb.astype(np.float64)), axis=-1)
                        d_err = np.abs(patch_d - bound.patch_depth_m)
                        agree = float(np.mean((c_err <= self.color_tolerance) & (d_err <= max(self.depth_tolerance_m, 0.010))))
                        m_lab, h_lab = compute_lab_signature(patch_rgb[patch_val])
                        lab_sim = lab_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                        sim = max(agree, lab_sim)
                    else:
                        m_lab, h_lab = compute_lab_signature(patch_rgb[patch_val])
                        sim = lab_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                if sim >= 0.55:
                    verified_cams.append(cid)
                    pw = view.depth_to_world()
                    cur_xyz = tuple(float(c) for c in pw[vi, ui]) if patch_val[vi - v0, ui - u0] else prev.world_xyz_m
                    if best_verified is None or sim > best_verified[0]:
                        best_verified = (
                            sim,
                            cid,
                            cur_xyz,
                            {
                                "camera_id": cid,
                                "appearance_similarity": round(sim, 4),
                                "depth_delta_m": round(dz_med, 4),
                                "pixel_uv": [ui, vi],
                            },
                        )
                else:
                    ambiguous_cams.append(cid)
                    saw_ambiguous = (
                        cid,
                        {
                            "camera_id": cid,
                            "appearance_similarity": round(sim, 4),
                            "depth_delta_m": round(dz_med, 4),
                            "pixel_uv": [ui, vi],
                        },
                    )
                continue

            # 3. Clear depth ray penetrating prior 3D position to background/support plane behind it!
            if dz_min > free_margin_m:
                fs = rec.snapshot.free_space_at_points(
                    cid,
                    view.observation_id,
                    view.world_to_optical(target_xyz.reshape(1, 3)),
                    rec.depth_for_query(cid),
                    minimum_depth_m=view.min_depth_m,
                    maximum_depth_m=view.max_depth_m,
                    uncertainty_m=max(0.012, free_margin_m * 0.9),
                )
                fs_status = fs["samples"][0]["status"]
                if fs_status == "observed_free":
                    clear_missing_cams.append(cid)
                    clear_missing = (
                        cid,
                        {
                            "camera_id": cid,
                            "expected_depth_m": round(z_exp, 4),
                            "observed_min_depth_m": round(z_min, 4),
                            "observed_median_depth_m": round(z_med, 4),
                            "depth_delta_m": round(dz_med, 4),
                            "free_space_status": fs_status,
                            "pixel_uv": [ui, vi],
                        },
                    )
                    continue

            ambiguous_cams.append(cid)
            saw_ambiguous = (
                cid,
                {
                    "camera_id": cid,
                    "expected_depth_m": round(z_exp, 4),
                    "observed_depth_m": round(z_med, 4),
                    "depth_delta_m": round(dz_med, 4),
                    "pixel_uv": [ui, vi],
                },
            )

        # Multi-view conflict arbitration: never silently let `clear_missing` override `verified`,
        # `occluded`, or `ambiguous` from another active camera — downgrade conservatively to `unknown`!
        if verified_cams and clear_missing_cams:
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="unknown",
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="in_fov",
                observing_camera_id=verified_cams[0],
                reason="multi_view_presence_vs_free_conflict",
                metrics={
                    "multi_view_conflict": True,
                    "verified_cameras": list(verified_cams),
                    "clear_missing_cameras": list(clear_missing_cams),
                },
            )

        if best_verified is not None:
            _, cid, cur_xyz, m = best_verified
            verified_state = "relocated_verified" if prev.state == "relocated_verified" else "in_fov_verified"
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state=verified_state,
                world_xyz_m=cur_xyz,
                last_verified_cursor=rec.cursor,
                last_station_xyyaw=rec.station_xyyaw if rec.station_xyyaw is not None else prev.last_station_xyyaw,
                age_revisions=0,
                fov_status="in_fov",
                observing_camera_id=cid,
                reason="entity_surface_verified_in_fov",
                metrics={**m, "verified_cameras": list(verified_cams)},
            )

        if clear_missing is not None:
            if occluded_cams or ambiguous_cams:
                return EntityLifecycleRecord(
                    entity_id=prev.entity_id,
                    state="unknown",
                    world_xyz_m=prev.world_xyz_m,
                    last_verified_cursor=last_cur,
                    last_station_xyyaw=prev.last_station_xyyaw,
                    age_revisions=age_rev,
                    fov_status="occluded" if occluded_cams else "in_fov",
                    observing_camera_id=clear_missing_cams[0],
                    reason="multi_view_missing_vs_occluded_or_ambiguous_conflict",
                    metrics={
                        "multi_view_conflict": True,
                        "clear_missing_cameras": list(clear_missing_cams),
                        "occluded_cameras": list(occluded_cams),
                        "ambiguous_cameras": list(ambiguous_cams),
                    },
                )
            cid, m = clear_missing
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="missing_after_revisit",
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="in_fov",
                observing_camera_id=cid,
                reason="clear_depth_ray_penetrated_prior_position_to_background",
                metrics={**m, "clear_missing_cameras": list(clear_missing_cams)},
            )

        if not any_in_frustum:
            out_state = "missing_after_revisit" if prev.state == "missing_after_revisit" else "remembered_out_of_fov"
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state=out_state,
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="out_of_fov",
                observing_camera_id=None,
                reason="entity_outside_active_camera_frustums",
                metrics={"active_cameras": list(active_cam_ids)},
            )

        if saw_occluded is not None:
            cid, m = saw_occluded
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="unknown",
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="occluded",
                observing_camera_id=cid,
                reason="revisit_ray_occluded_by_foreground_surface",
                metrics={**m, "occluded_cameras": list(occluded_cams)},
            )

        if saw_masked is not None:
            cid, m = saw_masked
            return EntityLifecycleRecord(
                entity_id=prev.entity_id,
                state="unknown",
                world_xyz_m=prev.world_xyz_m,
                last_verified_cursor=last_cur,
                last_station_xyyaw=prev.last_station_xyyaw,
                age_revisions=age_rev,
                fov_status="masked",
                observing_camera_id=cid,
                reason="revisit_region_masked_by_robot_or_invalid_depth",
                metrics={**m, "masked_cameras": list(masked_cams)},
            )

        cid_amb, m_amb = saw_ambiguous if saw_ambiguous is not None else (None, {})
        return EntityLifecycleRecord(
            entity_id=prev.entity_id,
            state="unknown",
            world_xyz_m=prev.world_xyz_m,
            last_verified_cursor=last_cur,
            last_station_xyyaw=prev.last_station_xyyaw,
            age_revisions=age_rev,
            fov_status="in_fov",
            observing_camera_id=cid_amb,
            reason="revisit_observation_ambiguous_or_appearance_changed",
            metrics={**m_amb, "ambiguous_cameras": list(ambiguous_cams)},
        )

    def mark_entity_held(
        self,
        entity_id: str,
        *,
        effector_id: str = "default",
        cursor: SceneCursor | None = None,
        station_xyyaw: Sequence[float] | None = None,
    ) -> EntityLifecycleRecord:
        """Mark a tracked entity as held by an effector (atomically published into `SceneStore`)."""
        rec = self._resolve_record(cursor)
        snap = self.store.snapshot()
        cur = rec.cursor if rec is not None else snap.cursor
        eid = str(entity_id)
        prev = snap.entity_lifecycles.get(eid)
        world_xyz = prev.world_xyz_m if prev is not None else (self._bound_entities[eid].world_xyz_m if eid in self._bound_entities else None)
        last_cur = prev.last_verified_cursor if prev is not None else (cur if world_xyz is not None else None)
        eff_station = (
            _normalize_station_xyyaw(station_xyyaw)
            if station_xyyaw is not None
            else (rec.station_xyyaw if rec is not None else (prev.last_station_xyyaw if prev is not None else snap.station_xyyaw))
        )
        draft = EntityLifecycleRecord(
            entity_id=eid,
            state="held_by_effector",
            world_xyz_m=world_xyz,
            last_verified_cursor=last_cur,
            last_station_xyyaw=eff_station,
            age_revisions=0,
            fov_status="unknown",
            observing_camera_id=None,
            effector_id=str(effector_id),
            reason="entity_marked_held_by_effector",
        )
        committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=False, cause="physical_motion")
        return committed

    def mark_entity_relocated(
        self,
        entity_id: str,
        world_xyz_m: Sequence[float] | None,
        *,
        camera_id: str | None = None,
        pixel_uv: tuple[int, int] | None = None,
        cursor: SceneCursor | None = None,
        station_xyyaw: Sequence[float] | None = None,
        verify: bool = True,
        surface_tol_m: float = 0.025,
        occlude_margin_m: float = 0.020,
        min_appearance_similarity: float = 0.60,
        region_id: str | None = None,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        whole_cavity_verify: bool = False,
        min_added_volume_cm3: float = 3.0,
        robot_link_capsules_world: Sequence[Any] | None = None,
    ) -> EntityLifecycleRecord:
        """Record an entity relocated to ``world_xyz_m`` (or inside ``region_id``); strictly verifies depth + appearance when ``verify=True``.

        Honesty invariants:
        - ``verify=False`` NEVER labels ``relocated_verified`` (returns ``unknown``).
        - When ``whole_cavity_verify=True`` and ``region_id`` is provided, delegates physical verification
          to :meth:`verify_relocation` (whole-cavity volumetric delta + cross-ID association, fail-closed on occlusion).
        - When ``BoundEntitySurface`` exists, ``verify=True`` requires Lab appearance similarity
          ``>= min_appearance_similarity`` so empty tabletops or foreign objects are rejected
          without overwriting the bound entity signature.
        - On unverified/occluded/out-of-FOV relocation, preserves prior verified ``world_xyz_m`` and
          ``last_verified_cursor`` strictly in sync (proposed coordinates stored under
          ``metrics["proposed_world_xyz_m"]``).
        """
        rec = self._resolve_record(cursor)
        snap = self.store.snapshot()
        eid = str(entity_id)
        if world_xyz_m is None and region_id is not None:
            rmod = self.get_receptacle(str(region_id))
            if rmod is not None:
                world_xyz_m = (rmod.center_xy_m[0], rmod.center_xy_m[1], rmod.floor_z_m + 0.02)
        if world_xyz_m is None:
            raise ValueError("world_xyz_m is required unless a registered region_id is supplied")
        arr = np.asarray(world_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError("world_xyz_m must contain finite 3D coordinates")
        xyz = (float(arr[0]), float(arr[1]), float(arr[2]))
        eff_station = (
            _normalize_station_xyyaw(station_xyyaw)
            if station_xyyaw is not None
            else (rec.station_xyyaw if rec is not None else snap.station_xyyaw)
        )
        prev = snap.entity_lifecycles.get(eid)
        prev_xyz = prev.world_xyz_m if prev is not None else None
        prev_cur = prev.last_verified_cursor if prev is not None else None
        prev_station = prev.last_station_xyyaw if prev is not None else None
        bound = self._bound_entities.get(eid)

        if verify and whole_cavity_verify and region_id is not None and rec is not None:
            v_rel = self.verify_relocation(
                eid,
                region_id=str(region_id),
                target_xyz_m=xyz,
                before_cursor=before_cursor,
                cursor=rec.cursor,
                min_added_volume_cm3=float(min_added_volume_cm3),
                allow_cross_id_association=True,
                robot_link_capsules_world=robot_link_capsules_world,
            )
            if v_rel.decision == "verified":
                ver_xyz = v_rel.matched_centroid_xyz_m or xyz
                draft = EntityLifecycleRecord(
                    entity_id=eid,
                    state="relocated_verified",
                    world_xyz_m=ver_xyz,
                    last_verified_cursor=rec.cursor,
                    last_station_xyyaw=eff_station,
                    age_revisions=0,
                    fov_status="in_fov",
                    observing_camera_id=next(iter(rec.views.keys()), None),
                    reason=v_rel.reason,
                    metrics={
                        "region_id": str(region_id),
                        "added_volume_cm3": v_rel.added_volume_cm3,
                        "visible_cavity_fraction": v_rel.visible_cavity_fraction,
                        "matched_entity_id": v_rel.matched_entity_id,
                        "cross_id_associated": v_rel.cross_id_associated,
                    },
                )
                committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=True, cause="physical_motion")
                return committed
            draft = EntityLifecycleRecord(
                entity_id=eid,
                state="occluded" if v_rel.decision == "occluded_unknown" else "unknown",
                world_xyz_m=prev_xyz,
                last_verified_cursor=prev_cur,
                last_station_xyyaw=prev_station,
                age_revisions=0,
                fov_status="occluded" if v_rel.decision == "occluded_unknown" else "in_fov",
                reason=v_rel.reason,
                metrics={
                    "region_id": str(region_id),
                    "added_volume_cm3": v_rel.added_volume_cm3,
                    "visible_cavity_fraction": v_rel.visible_cavity_fraction,
                    "proposed_world_xyz_m": list(xyz),
                },
            )
            committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=False, cause="physical_motion")
            return committed

        if not verify or rec is None:
            draft = EntityLifecycleRecord(
                entity_id=eid,
                state="unknown",
                world_xyz_m=prev_xyz,
                last_verified_cursor=prev_cur,
                last_station_xyyaw=prev_station,
                age_revisions=0,
                fov_status="unknown",
                reason="relocated_unverified_pending_observation" if not verify else "no_observation_record_for_verification",
                metrics={"proposed_world_xyz_m": list(xyz), "verify_requested": bool(verify)},
            )
            committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=False, cause="physical_motion")
            return committed

        # Explicit pixel rebind path: still enforce appearance consistency against existing BoundEntitySurface!
        if camera_id is not None and pixel_uv is not None and camera_id in rec.views:
            view = rec.views[camera_id]
            u, v = int(pixel_uv[0]), int(pixel_uv[1])
            h, w = view.depth_m.shape
            r = self.patch_radius
            if r <= u < w - r and r <= v < h - r:
                patch_val = view.effective_valid_mask()[v - r : v + r + 1, u - r : u + r + 1]
                if patch_val.all():
                    sim = 1.0
                    if bound is not None:
                        patch_rgb = view.rgb[v - r : v + r + 1, u - r : u + r + 1]
                        m_lab, h_lab = compute_lab_signature(patch_rgb.reshape(-1, 3))
                        sim = _relocation_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                    if sim >= float(min_appearance_similarity):
                        new_bound = self.bind_entity(
                            eid,
                            camera_id,
                            (u, v),
                            cursor=rec.cursor,
                            station_xyyaw=eff_station,
                            _commit_lifecycle=False,
                        )
                        if new_bound is not None:
                            draft = EntityLifecycleRecord(
                                entity_id=eid,
                                state="relocated_verified",
                                world_xyz_m=new_bound.world_xyz_m,
                                last_verified_cursor=rec.cursor,
                                last_station_xyyaw=eff_station,
                                age_revisions=0,
                                fov_status="in_fov",
                                observing_camera_id=camera_id,
                                reason="entity_relocated_and_bound_verified",
                                metrics={"pixel_uv": list(new_bound.pixel_uv), "appearance_similarity": round(sim, 4)},
                            )
                            committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=True, cause="physical_motion")
                            return committed
                    else:
                        draft = EntityLifecycleRecord(
                            entity_id=eid,
                            state="unknown",
                            world_xyz_m=prev_xyz,
                            last_verified_cursor=prev_cur,
                            last_station_xyyaw=prev_station,
                            age_revisions=0,
                            fov_status="in_fov",
                            observing_camera_id=camera_id,
                            reason="relocated_surface_appearance_mismatch",
                            metrics={
                                "appearance_similarity": round(sim, 4),
                                "min_appearance_similarity": float(min_appearance_similarity),
                                "proposed_world_xyz_m": list(xyz),
                                "pixel_uv": [u, v],
                            },
                        )
                        committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=False, cause="physical_motion")
                        return committed

        # Verify against active calibrated camera views (depth + appearance consistency!) without fabricating state.
        active_cams = self._active_camera_ids_for_record(
            rec,
            camera_ids=[camera_id] if camera_id is not None else None,
            prefer_current_station=True,
        )
        verified_cam: str | None = None
        verified_uv: tuple[int, int] | None = None
        verified_sim: float = 1.0
        verified_mode: str = "center_patch"
        saw_occluded = False
        saw_masked = False
        saw_free = False
        saw_appearance_mismatch = False
        best_mismatch_sim: float | None = None
        any_in_fov = False
        for cid in active_cams:
            view = rec.views[cid]
            proj = view.project_world_to_pixel(arr)
            if proj is None:
                continue
            uf, vf, z_exp = proj
            if not (view.min_depth_m <= z_exp <= view.max_depth_m):
                continue
            ui, vi = int(round(uf)), int(round(vf))
            if not (0 <= ui < view.image_width and 0 <= vi < view.image_height):
                continue
            any_in_fov = True
            r = max(1, min(self.patch_radius, 2))
            v0, v1 = max(0, vi - r), min(view.image_height, vi + r + 1)
            u0, u1 = max(0, ui - r), min(view.image_width, ui + r + 1)
            eff_val_full = view.effective_valid_mask()
            patch_val = eff_val_full[v0:v1, u0:u1]
            if float(np.mean(patch_val)) < 0.50:
                saw_masked = True
                continue
            valid_d = view.depth_m[v0:v1, u0:u1][patch_val]
            z_med = float(np.median(valid_d))
            if abs(z_med - z_exp) <= surface_tol_m:
                sim = 1.0
                if bound is not None:
                    patch_rgb = view.rgb[v0:v1, u0:u1]
                    m_lab, h_lab = compute_lab_signature(patch_rgb[patch_val])
                    sim = _relocation_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab, h_lab)
                if sim >= float(min_appearance_similarity):
                    verified_cam = cid
                    verified_uv = (ui, vi)
                    verified_sim = sim
                    verified_mode = "center_patch"
                    break
                saw_appearance_mismatch = True
                best_mismatch_sim = sim if best_mismatch_sim is None else max(best_mismatch_sim, sim)
                continue
            if z_med < z_exp - occlude_margin_m:
                saw_occluded = True
                continue
            # Center pixel sees deeper surface (possible hollow bowl/mug/ring cavity):
            # probe an 8-point rim annulus around `arr` across radii 2.2-7.4 cm before declaring free space!
            rim_verified = False
            rim_mismatch = False
            for r_ring in (0.022, 0.030, 0.038, 0.048, 0.060, 0.074):
                rim_rgb_chunks: list[np.ndarray] = []
                rim_hit_uvs: list[tuple[int, int]] = []
                for k_ang in range(8):
                    ang_r = k_ang * (0.25 * math.pi)
                    p_rim = np.array(
                        [arr[0] + r_ring * math.cos(ang_r), arr[1] + r_ring * math.sin(ang_r), arr[2]],
                        dtype=np.float64,
                    )
                    pr_rim = view.project_world_to_pixel(p_rim)
                    if pr_rim is None:
                        continue
                    ur, vr, zr_exp = pr_rim
                    if not (view.min_depth_m <= zr_exp <= view.max_depth_m):
                        continue
                    uri, vri = int(round(ur)), int(round(vr))
                    if not (1 <= uri < view.image_width - 1 and 1 <= vri < view.image_height - 1):
                        continue
                    rv_mask = eff_val_full[vri - 1 : vri + 2, uri - 1 : uri + 2]
                    if not rv_mask.any():
                        continue
                    z_patch = view.depth_m[vri - 1 : vri + 2, uri - 1 : uri + 2]
                    hit_px = rv_mask & (np.abs(z_patch - zr_exp) <= surface_tol_m)
                    if int(np.sum(hit_px)) >= 2:
                        rim_hit_uvs.append((uri, vri))
                        rim_rgb_chunks.append(view.rgb[vri - 1 : vri + 2, uri - 1 : uri + 2][hit_px])
                if len(rim_hit_uvs) >= 3:
                    sim_r = 1.0
                    if bound is not None and rim_rgb_chunks:
                        rim_rgb = np.vstack(rim_rgb_chunks)
                        m_lab_r, h_lab_r = compute_lab_signature(rim_rgb)
                        sim_r = _relocation_appearance_similarity(bound.mean_lab, bound.lab_hist, m_lab_r, h_lab_r)
                    if sim_r >= float(min_appearance_similarity):
                        verified_cam = cid
                        verified_uv = rim_hit_uvs[0]
                        verified_sim = sim_r
                        verified_mode = "hollow_rim_annulus"
                        rim_verified = True
                        break
                    rim_mismatch = True
                    best_mismatch_sim = sim_r if best_mismatch_sim is None else max(best_mismatch_sim, sim_r)
            if rim_verified:
                break
            if rim_mismatch:
                saw_appearance_mismatch = True
            else:
                saw_free = True

        if verified_cam is not None and verified_uv is not None:
            # Cross-ID check: identify any Pillar 1 volumetric entity overlapping the verified destination
            matched_entity_id: str | None = None
            best_match_d = 0.055
            for cand_eid, st3d in snap.entity_states_3d.items():
                if not hasattr(st3d, "obb"):
                    continue
                c_arr = np.asarray(st3d.obb.center_xyz_m, dtype=np.float64)
                half_e = 0.5 * np.asarray(st3d.obb.extents_xyz_m, dtype=np.float64)
                rot_e = np.asarray(st3d.obb.rotation_3x3, dtype=np.float64)
                local_d = np.abs((arr - c_arr) @ rot_e)
                excess = np.maximum(local_d - half_e, 0.0)
                d_obb = float(np.linalg.norm(excess))
                if d_obb <= best_match_d:
                    best_match_d = d_obb
                    matched_entity_id = str(cand_eid)

            # Refresh BoundEntitySurface at the verified relocated pixel (without double-committing lifecycle).
            # If the full patch_radius border check fails on a narrow/edge patch even though the inner 5x5 patch
            # verified depth+appearance, construct the compact BoundEntitySurface directly so `_bound_entities`
            # NEVER stays stale at the old pre-relocation location!
            rebound = self.bind_entity(
                eid,
                verified_cam,
                verified_uv,
                cursor=rec.cursor,
                station_xyyaw=eff_station,
                _commit_lifecycle=False,
            )
            if rebound is None:
                v_ver = rec.views[verified_cam]
                ui, vi = verified_uv
                r_fb = max(1, min(self.patch_radius, 2))
                v0_f, v1_f = max(0, vi - r_fb), min(v_ver.image_height, vi + r_fb + 1)
                u0_f, u1_f = max(0, ui - r_fb), min(v_ver.image_width, ui + r_fb + 1)
                p_rgb = v_ver.rgb[v0_f:v1_f, u0_f:u1_f].copy()
                p_dep = v_ver.depth_m[v0_f:v1_f, u0_f:u1_f].copy()
                p_val = v_ver.effective_valid_mask()[v0_f:v1_f, u0_f:u1_f]
                m_lab_f, h_lab_f = compute_lab_signature(p_rgb[p_val] if p_val.any() else p_rgb.reshape(-1, 3))
                self._bound_entities[eid] = BoundEntitySurface(
                    entity_id=eid,
                    camera_id=verified_cam,
                    calibration_id=v_ver.calibration_id,
                    pixel_uv=verified_uv,
                    world_xyz_m=xyz,
                    patch_rgb=p_rgb,
                    patch_depth_m=p_dep,
                    patch_radius=r_fb,
                    mean_lab=m_lab_f,
                    lab_hist=h_lab_f,
                    cluster=None,
                    source_observation=rec.supporting[verified_cam],
                )
            reloc_metrics: dict[str, Any] = {
                "pixel_uv": list(verified_uv),
                "appearance_similarity": round(verified_sim, 4),
                "verification_mode": verified_mode,
            }
            if matched_entity_id is not None:
                reloc_metrics["matched_entity_id"] = matched_entity_id
                reloc_metrics["cross_id_matched"] = matched_entity_id != eid
            draft = EntityLifecycleRecord(
                entity_id=eid,
                state="relocated_verified",
                world_xyz_m=xyz,
                last_verified_cursor=rec.cursor,
                last_station_xyyaw=eff_station,
                age_revisions=0,
                fov_status="in_fov",
                observing_camera_id=verified_cam,
                reason="relocated_surface_verified_in_fov",
                metrics=reloc_metrics,
            )
            committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=True, cause="physical_motion")
            return committed

        # Unverified relocation: preserve prior verified `world_xyz_m` and `last_verified_cursor` strictly in sync!
        if not any_in_fov:
            st, fov, rsn = "remembered_out_of_fov" if prev_xyz is not None else "unknown", "out_of_fov", "relocated_point_out_of_fov"
        elif saw_appearance_mismatch:
            st, fov, rsn = "unknown", "in_fov", "relocated_surface_appearance_mismatch"
        elif saw_occluded:
            st, fov, rsn = "unknown", "occluded", "relocated_point_occluded"
        elif saw_masked:
            st, fov, rsn = "unknown", "masked", "relocated_point_masked"
        elif saw_free:
            st, fov, rsn = "unknown", "in_fov", "relocated_point_observed_free"
        else:
            st, fov, rsn = "unknown", "unknown", "relocated_point_unverified"
        extra_metrics: dict[str, Any] = {"proposed_world_xyz_m": list(xyz)}
        if best_mismatch_sim is not None:
            extra_metrics["appearance_similarity"] = round(best_mismatch_sim, 4)
        draft = EntityLifecycleRecord(
            entity_id=eid,
            state=st,
            world_xyz_m=prev_xyz,
            last_verified_cursor=prev_cur,
            last_station_xyyaw=prev_station,
            age_revisions=0,
            fov_status=fov,
            observing_camera_id=None,
            reason=rsn,
            metrics=extra_metrics,
        )
        committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=False, cause="physical_motion")
        return committed

    def mark_entity_released(
        self,
        entity_id: str,
        *,
        world_xyz_m: Sequence[float] | None = None,
        camera_id: str | None = None,
        pixel_uv: tuple[int, int] | None = None,
        cursor: SceneCursor | None = None,
        station_xyyaw: Sequence[float] | None = None,
    ) -> EntityLifecycleRecord:
        """Release a held entity and immediately verify & publish its state into `SceneStore`."""
        if world_xyz_m is not None:
            return self.mark_entity_relocated(
                entity_id,
                world_xyz_m,
                camera_id=camera_id,
                pixel_uv=pixel_uv,
                cursor=cursor,
                station_xyyaw=station_xyyaw,
                verify=True,
            )
        rec = self._resolve_record(cursor)
        eid = str(entity_id)
        prev = self.store.snapshot().entity_lifecycles.get(eid)
        if prev is None:
            return self.get_entity_lifecycle(eid, cursor=cursor)
        released_prev = EntityLifecycleRecord(
            entity_id=eid,
            state="unknown",
            world_xyz_m=prev.world_xyz_m,
            last_verified_cursor=prev.last_verified_cursor,
            last_station_xyyaw=prev.last_station_xyyaw,
            age_revisions=prev.age_revisions,
            fov_status="unknown",
            reason="entity_released_rechecking",
        )
        if rec is None:
            committed, _ = self._commit_entity_lifecycle(None, released_prev, newly_verified=False, cause="physical_motion")
            return committed
        active_cams = self._active_camera_ids_for_record(rec, prefer_current_station=True)
        draft = self._evaluate_single_entity_lifecycle(rec, released_prev, active_cam_ids=active_cams)
        newly_verified = draft.state in ("in_fov_verified", "relocated_verified") and draft.age_revisions == 0
        committed, _ = self._commit_entity_lifecycle(rec, draft, newly_verified=newly_verified, cause="physical_motion")
        return committed

    def _resolve_snapshot(self, cursor: SceneCursor | Mapping[str, Any] | None) -> SpatialSnapshot:
        head = self.store.snapshot()
        if cursor is None:
            return head
        q_cur = self._coerce_cursor(cursor)
        if q_cur.scene_id != head.cursor.scene_id or q_cur.epoch != head.cursor.epoch:
            raise RevisionConflict(
                "Queried cursor belongs to a different or reset scene epoch",
                cursor=head.cursor,
            )
        pinned = self.store.snapshot_at(q_cur)
        if pinned is not None:
            return pinned
        return head

    def get_entity_lifecycle(
        self,
        entity_id: str,
        *,
        cursor: SceneCursor | None = None,
    ) -> EntityLifecycleRecord:
        """Return the multi-station epistemic lifecycle record for ``entity_id`` from ``SceneStore``."""
        snap = self._resolve_snapshot(cursor)
        eid = str(entity_id)
        if eid in snap.entity_lifecycles:
            return snap.entity_lifecycles[eid]
        return EntityLifecycleRecord(
            entity_id=eid,
            state="unknown",
            world_xyz_m=None,
            last_verified_cursor=None,
            last_station_xyyaw=None,
            age_revisions=0,
            fov_status="unknown",
            reason="entity_not_tracked",
        )

    def list_entity_lifecycles(
        self,
        *,
        cursor: SceneCursor | None = None,
        states: Sequence[str] | None = None,
    ) -> dict[str, EntityLifecycleRecord]:
        """Return all tracked entity lifecycle records at ``cursor`` from ``SceneStore``."""
        snap = self._resolve_snapshot(cursor)
        merged = dict(snap.entity_lifecycles)
        if states is not None:
            allowed = set(states)
            return {k: v for k, v in merged.items() if v.state in allowed}
        return merged

    def project_active_entities(
        self,
        camera_obs: CalibratedCameraObservation | str,
        *,
        include_affordances: bool = True,
        query_points_xyz_m: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
        cursor: SceneCursor | Mapping[str, Any] | None = None,
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.025,
        occluder_margin_m: float = 0.020,
        patch_radius_px: int = 1,
    ) -> ActiveEntitiesProjection:
        """Pure geometric 2D projection of tracked entities, measured affordance anchors, and query points.

        Reads directly from the authoritative ``SceneStore`` snapshot (zero rendering, zero shadow state).
        """
        snap = self._resolve_snapshot(cursor)
        if isinstance(camera_obs, str):
            rec = self._resolve_record(cursor)
            if rec is None:
                if snap.semantic_views:
                    raise RevisionConflict(
                        f"Retained RGB-D views for cursor revision {snap.cursor.revision} have been evicted",
                        cursor=self.store.snapshot().cursor,
                    )
                raise KeyError(f"Unknown calibrated camera_id {camera_obs!r} for snapshot {snap.cursor}")
            if camera_obs not in rec.views:
                raise KeyError(f"Unknown calibrated camera_id {camera_obs!r} for snapshot {snap.cursor}")
            cam_view = rec.views[camera_obs]
        else:
            cam_view = camera_obs
        return project_snapshot_entities(
            snap,
            cam_view,
            include_affordances=include_affordances,
            query_points_xyz_m=query_points_xyz_m,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            occluder_margin_m=occluder_margin_m,
            patch_radius_px=patch_radius_px,
        )

    @staticmethod
    def _inspect_local_roi_view(
        view: CalibratedCameraObservation,
        center_xyz: np.ndarray,
        radius_m: float,
        *,
        min_visible_pixels: int = 8,
        occluder_margin_m: float = 0.015,
    ) -> dict[str, Any]:
        """Project a 3D sphere ROI into ``view`` with strict FOV, valid/exclude mask, and foreground occlusion gating."""
        return _inspect_local_roi_view_impl(
            view,
            center_xyz,
            radius_m,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
        )

    def assess_local_roi_change(
        self,
        roi_center_xyz_m: Sequence[float],
        radius_m: float,
        *,
        before_cursor: SceneCursor,
        after_cursor: SceneCursor | None = None,
        camera_ids: Sequence[str] | None = None,
        depth_change_threshold_m: float = 0.006,
        appearance_change_threshold: float = 0.14,
        normal_change_threshold_deg: float = 12.0,
        min_visible_pixels: int = 8,
        occluder_margin_m: float = 0.015,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
    ) -> LocalROIChangeVerdict:
        """Evidence-gated micro-change verification for a small (3-8 cm) 3D-ROI across two revisions.

        Mandatory ray-visibility gate: if the ROI is occluded by a foreground surface, masked out by
        ``valid_mask``/``exclude_mask``, or out-of-FOV in EITHER ``before_cursor`` OR ``after_cursor``,
        unconditionally returns ``decision="unknown"`` with a read-only ``ReobservationHint``.
        """
        center = np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(center).all():
            raise ValueError("roi_center_xyz_m must contain finite 3D coordinates")
        rad = float(radius_m)
        if not np.isfinite(rad) or rad <= 0.0:
            raise ValueError("radius_m must be a positive finite float")
        center_t = (float(center[0]), float(center[1]), float(center[2]))

        before_rec = self._resolve_record(before_cursor)
        after_rec = self._resolve_record(after_cursor)
        rt_ref_roi = self._runtime
        b_roi_ephem = bool(
            rt_ref_roi is not None
            and hasattr(rt_ref_roi, "is_ephemeral_cursor")
            and rt_ref_roi.is_ephemeral_cursor(before_cursor)
        )
        a_roi_ephem = bool(
            rt_ref_roi is not None
            and hasattr(rt_ref_roi, "is_ephemeral_cursor")
            and rt_ref_roi.is_ephemeral_cursor(after_cursor if after_cursor is not None else (after_rec.cursor if after_rec is not None else self.store.snapshot().cursor))
        )
        if b_roi_ephem or a_roi_ephem:
            cur_now = after_rec.cursor if after_rec is not None else self.store.snapshot().cursor
            return LocalROIChangeVerdict(
                decision="unknown",
                roi_center_xyz_m=center_t,
                radius_m=rad,
                before_cursor=before_cursor,
                after_cursor=after_cursor if after_cursor is not None else cur_now,
                before_visibility="unknown",
                after_visibility="unknown",
                depth_delta_m=None,
                appearance_delta=None,
                normal_delta_deg=None,
                corroborating_cameras=(),
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="ephemeral_substep_cursor_frames_not_retained",
                missing_evidence=("retained_rgbd_frames_for_cursor",),
                metrics={
                    "ephemeral_cursor_used": True,
                    "before_cursor_ephemeral": bool(b_roi_ephem),
                    "after_cursor_ephemeral": bool(a_roi_ephem),
                },
            )
        if before_rec is None or after_rec is None:
            cur = self.store.snapshot().cursor
            return LocalROIChangeVerdict(
                decision="unavailable",
                roi_center_xyz_m=center_t,
                radius_m=rad,
                before_cursor=before_cursor,
                after_cursor=after_cursor if after_cursor is not None else cur,
                before_visibility="unknown",
                after_visibility="unknown",
                depth_delta_m=None,
                appearance_delta=None,
                normal_delta_deg=None,
                corroborating_cameras=(),
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="missing_before_or_after_revision_record",
                missing_evidence=("before_or_after_cursor_record",),
            )

        before_cams = self._active_camera_ids_for_record(before_rec, camera_ids=camera_ids, prefer_current_station=True)
        after_cams = self._active_camera_ids_for_record(after_rec, camera_ids=camera_ids, prefer_current_station=True)
        supporting = tuple(
            dict.fromkeys(
                [before_rec.supporting[c] for c in before_cams if c in before_rec.supporting]
                + [after_rec.supporting[c] for c in after_cams if c in after_rec.supporting]
            )
        )

        fresh_status, fresh_missing, fresh_metrics = self._check_freshness(
            after_rec,
            after_cams,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
        )
        if fresh_status != "fresh":
            return LocalROIChangeVerdict(
                decision="unknown",
                roi_center_xyz_m=center_t,
                radius_m=rad,
                before_cursor=before_rec.cursor,
                after_cursor=after_rec.cursor,
                before_visibility="unknown",
                after_visibility="unknown",
                depth_delta_m=None,
                appearance_delta=None,
                normal_delta_deg=None,
                corroborating_cameras=(),
                supporting_observations=supporting,
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status=fresh_status,
                reason="after_observation_not_fresh_for_local_roi_query",
                missing_evidence=tuple(fresh_missing),
                metrics=fresh_metrics,
            )

        self._verify_registered_depths(before_rec, before_cams)
        self._verify_registered_depths(after_rec, after_cams)

        return evaluate_local_roi_change_views(
            {cid: before_rec.views[cid] for cid in before_cams},
            {cid: after_rec.views[cid] for cid in after_cams},
            center_t,
            rad,
            before_cursor=before_rec.cursor,
            after_cursor=after_rec.cursor,
            camera_ids=None,
            supporting_observations=supporting,
            recommended_mobile_camera_id=self._select_mobile_camera_id(after_rec),
            depth_change_threshold_m=depth_change_threshold_m,
            appearance_change_threshold=appearance_change_threshold,
            normal_change_threshold_deg=normal_change_threshold_deg,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=fresh_status,
            fresh_metrics=fresh_metrics,
        )


def project_snapshot_entities(
    snapshot: SpatialSnapshot,
    camera_obs: CalibratedCameraObservation,
    *,
    include_affordances: bool = True,
    query_points_xyz_m: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
    surface_tol_m: float = 0.025,
    free_margin_m: float = 0.025,
    occluder_margin_m: float = 0.020,
    patch_radius_px: int = 1,
) -> ActiveEntitiesProjection:
    """Stateless pure-geometry 2D projection directly against an immutable ``SpatialSnapshot``."""
    cur = snapshot.cursor
    h, w = camera_obs.image_height, camera_obs.image_width
    depth = camera_obs.depth_m
    eff_val = camera_obs.effective_valid_mask()
    r = max(0, int(patch_radius_px))

    def _project_one(
        point_id: str,
        kind: str,
        world_xyz: Sequence[float],
        *,
        entity_id: str | None = None,
        lifecycle_state: str | None = None,
        affordance_kind: str | None = None,
        age_revisions: int | None = None,
        last_verified_cursor: SceneCursor | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ProjectedPoint2D:
        arr = np.asarray(world_xyz, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite 3D world point for {point_id!r}")
        xyz_t = (float(arr[0]), float(arr[1]), float(arr[2]))
        proj = camera_obs.project_world_to_pixel(arr)
        if proj is None:
            return ProjectedPoint2D(
                point_id=point_id,
                kind=kind,
                world_xyz_m=xyz_t,
                pixel_uv=None,
                in_frustum=False,
                camera_depth_m=None,
                measured_depth_m=None,
                occlusion_status="out_of_frustum",
                entity_id=entity_id,
                lifecycle_state=lifecycle_state,
                affordance_kind=affordance_kind,
                age_revisions=age_revisions,
                last_verified_cursor=last_verified_cursor,
                metadata=dict(metadata) if metadata else {},
            )
        uf, vf, z_cam = proj
        in_frustum = bool(
            0.0 <= uf < float(w)
            and 0.0 <= vf < float(h)
            and camera_obs.min_depth_m <= z_cam <= camera_obs.max_depth_m
        )
        if not in_frustum:
            return ProjectedPoint2D(
                point_id=point_id,
                kind=kind,
                world_xyz_m=xyz_t,
                pixel_uv=(float(uf), float(vf)),
                in_frustum=False,
                camera_depth_m=float(z_cam),
                measured_depth_m=None,
                occlusion_status="out_of_frustum",
                entity_id=entity_id,
                lifecycle_state=lifecycle_state,
                affordance_kind=affordance_kind,
                age_revisions=age_revisions,
                last_verified_cursor=last_verified_cursor,
                metadata=dict(metadata) if metadata else {},
            )
        ui = int(np.clip(round(uf), 0, w - 1))
        vi = int(np.clip(round(vf), 0, h - 1))
        v0, v1 = max(0, vi - r), min(h, vi + r + 1)
        u0, u1 = max(0, ui - r), min(w, ui + r + 1)
        patch_val = eff_val[v0:v1, u0:u1]
        if not patch_val.any():
            return ProjectedPoint2D(
                point_id=point_id,
                kind=kind,
                world_xyz_m=xyz_t,
                pixel_uv=(float(uf), float(vf)),
                in_frustum=True,
                camera_depth_m=float(z_cam),
                measured_depth_m=None,
                occlusion_status="masked",
                entity_id=entity_id,
                lifecycle_state=lifecycle_state,
                affordance_kind=affordance_kind,
                age_revisions=age_revisions,
                last_verified_cursor=last_verified_cursor,
                metadata=dict(metadata) if metadata else {},
            )
        valid_d = depth[v0:v1, u0:u1][patch_val]
        z_med = float(np.median(valid_d))
        z_min = float(np.min(valid_d))
        z_max = float(np.max(valid_d))
        if abs(z_cam - z_med) <= float(surface_tol_m):
            occ_status = "visible_surface"
        elif z_cam <= z_min - float(free_margin_m):
            occ_status = "free_space"
        elif z_cam >= z_max + float(occluder_margin_m):
            occ_status = "occluded"
        else:
            occ_status = "unknown"
        return ProjectedPoint2D(
            point_id=point_id,
            kind=kind,
            world_xyz_m=xyz_t,
            pixel_uv=(float(uf), float(vf)),
            in_frustum=True,
            camera_depth_m=float(z_cam),
            measured_depth_m=z_med,
            occlusion_status=occ_status,
            entity_id=entity_id,
            lifecycle_state=lifecycle_state,
            affordance_kind=affordance_kind,
            age_revisions=age_revisions,
            last_verified_cursor=last_verified_cursor,
            metadata=dict(metadata) if metadata else {},
        )

    lifecycles = snapshot.entity_lifecycles
    proj_entities: list[ProjectedPoint2D] = []
    seen_eids: set[str] = set()
    for eid, lc in lifecycles.items():
        seen_eids.add(eid)
        if lc.world_xyz_m is None:
            continue
        proj_entities.append(
            _project_one(
                eid,
                "entity",
                lc.world_xyz_m,
                entity_id=eid,
                lifecycle_state=lc.state,
                age_revisions=lc.age_revisions,
                last_verified_cursor=lc.last_verified_cursor,
                metadata={
                    "fov_status": lc.fov_status,
                    "last_station_xyyaw": list(lc.last_station_xyyaw) if lc.last_station_xyyaw is not None else None,
                },
            )
        )
    for eid, pose in snapshot.entity_poses.items():
        if eid in seen_eids or eid == "fixed_tabletop":
            continue
        seen_eids.add(eid)
        t_xyz = tuple(float(v) for v in pose.scene_from_entity[:3, 3])
        proj_entities.append(
            _project_one(
                eid,
                "entity",
                t_xyz,
                entity_id=eid,
                lifecycle_state="unknown",
                age_revisions=max(0, int(cur.revision) - int(pose.revision)),
                last_verified_cursor=SceneCursor(cur.scene_id, cur.epoch, int(pose.revision)),
            )
        )
    for eid, st3d in snapshot.entity_states_3d.items():
        if eid in seen_eids or eid == "fixed_tabletop" or not hasattr(st3d, "obb"):
            continue
        seen_eids.add(eid)
        c_xyz = tuple(float(v) for v in st3d.obb.center_xyz_m)
        st_cur = getattr(st3d, "cursor", None)
        st_vis = str(getattr(st3d, "visibility", "unknown"))
        proj_entities.append(
            _project_one(
                eid,
                "entity",
                c_xyz,
                entity_id=eid,
                lifecycle_state="in_fov_verified" if st_vis == "verified" else "unknown",
                age_revisions=(
                    max(0, int(cur.revision) - int(st_cur.revision))
                    if isinstance(st_cur, SceneCursor) and st_cur.epoch == cur.epoch
                    else 0
                ),
                last_verified_cursor=st_cur if isinstance(st_cur, SceneCursor) and st_vis == "verified" else None,
            )
        )

    proj_affordances: list[ProjectedPoint2D] = []
    if include_affordances:
        for anc_id, anc in snapshot.affordance_anchors.items():
            if anc.cursor is not None and anc.cursor.epoch != cur.epoch:
                continue
            linked_lc = lifecycles.get(anc.entity_id) if anc.entity_id is not None else None
            proj_affordances.append(
                _project_one(
                    anc_id,
                    "affordance",
                    anc.world_xyz_m,
                    entity_id=anc.entity_id,
                    lifecycle_state=linked_lc.state if linked_lc is not None else None,
                    affordance_kind=anc.kind,
                    last_verified_cursor=anc.cursor,
                    metadata=anc.metadata,
                )
            )

    proj_queries: list[ProjectedPoint2D] = []
    if query_points_xyz_m is not None:
        if isinstance(query_points_xyz_m, Mapping):
            q_items = [(str(k), v) for k, v in query_points_xyz_m.items()]
        else:
            q_items = [(f"query_{idx}", pt) for idx, pt in enumerate(query_points_xyz_m)]
        for qid, qxyz in q_items:
            proj_queries.append(_project_one(qid, "query_point", qxyz))

    return ActiveEntitiesProjection(
        camera_id=camera_obs.camera_id,
        observation_id=camera_obs.observation_id,
        image_width=w,
        image_height=h,
        scene_cursor=cur,
        entities=tuple(proj_entities),
        affordances=tuple(proj_affordances),
        query_points=tuple(proj_queries),
    )


def _inspect_local_roi_view_impl(
    view: CalibratedCameraObservation,
    center_xyz: np.ndarray,
    radius_m: float,
    *,
    min_visible_pixels: int = 8,
    occluder_margin_m: float = 0.015,
) -> dict[str, Any]:
    """Project a 3D sphere ROI into ``view`` with strict FOV, valid/exclude mask, and foreground occlusion gating."""
    proj = view.project_world_to_pixel(center_xyz)
    if proj is None:
        return {"visibility": "out_of_fov", "reason": "roi_behind_camera"}
    uf, vf, z_c = proj
    h, w = view.image_height, view.image_width
    if not (view.min_depth_m <= z_c <= view.max_depth_m) or not (0.0 <= uf < float(w) and 0.0 <= vf < float(h)):
        return {"visibility": "out_of_fov", "reason": "roi_center_outside_frustum"}

    fx, fy, _, _ = view.intrinsics_tuple
    ru = max(2, min(w // 2, int(np.ceil(fx * radius_m / max(z_c, 1e-4)))))
    rv = max(2, min(h // 2, int(np.ceil(fy * radius_m / max(z_c, 1e-4)))))
    uc_i, vc_i = int(round(uf)), int(round(vf))

    yy_full, xx_full = np.ogrid[-rv : rv + 1, -ru : ru + 1]
    ideal_disk = ((xx_full.astype(np.float64) / float(ru)) ** 2 + (yy_full.astype(np.float64) / float(rv)) ** 2) <= 1.0
    n_ideal = int(np.sum(ideal_disk))

    v0, v1 = max(0, vc_i - rv), min(h, vc_i + rv + 1)
    u0, u1 = max(0, uc_i - ru), min(w, uc_i + ru + 1)
    disk_sub = ideal_disk[(v0 - (vc_i - rv)) : (v1 - (vc_i - rv)), (u0 - (uc_i - ru)) : (u1 - (uc_i - ru))]
    n_in_img = int(np.sum(disk_sub))
    if n_ideal <= 0 or (n_in_img / float(n_ideal)) < 0.50:
        return {"visibility": "out_of_fov", "reason": "roi_partially_cropped_outside_image"}

    eff_val = view.effective_valid_mask()[v0:v1, u0:u1]
    val_disk = eff_val & disk_sub
    n_val = int(np.sum(val_disk))
    if n_val < int(min_visible_pixels) or (n_val / float(max(1, n_in_img))) < 0.45:
        return {
            "visibility": "masked",
            "reason": "roi_masked_by_robot_or_invalid_depth",
            "valid_pixels": n_val,
            "disk_pixels": n_in_img,
        }

    depth_sub = view.depth_m[v0:v1, u0:u1]
    rgb_sub = view.rgb[v0:v1, u0:u1]
    d_val = depth_sub[val_disk]
    front_cut = z_c - float(radius_m) - float(occluder_margin_m)
    occluded_mask = d_val < front_cut
    occluded_frac = float(np.mean(occluded_mask))
    if occluded_frac >= 0.35:
        return {
            "visibility": "occluded",
            "reason": "roi_occluded_by_foreground_surface",
            "occluded_fraction": round(occluded_frac, 4),
            "front_cut_m": round(front_cut, 4),
            "median_depth_m": round(float(np.median(d_val)), 4),
        }

    unocc_disk = val_disk & (depth_sub >= front_cut)
    n_unocc = int(np.sum(unocc_disk))
    if n_unocc < int(min_visible_pixels):
        return {"visibility": "occluded", "reason": "insufficient_unoccluded_roi_pixels", "unoccluded_pixels": n_unocc}

    vs_loc, us_loc = np.nonzero(unocc_disk)
    zs = depth_sub[vs_loc, us_loc]
    u_abs = (u0 + us_loc).astype(np.float64)
    v_abs = (v0 + vs_loc).astype(np.float64)
    _, _, cx, cy = view.intrinsics_tuple
    if view.camera_convention == "opengl":
        pts_cam = np.column_stack([(u_abs - cx) * zs / fx, -(v_abs - cy) * zs / fy, -zs])
    else:
        pts_cam = np.column_stack([(u_abs - cx) * zs / fx, (v_abs - cy) * zs / fy, zs])
    rot = quat_wxyz_to_rotation_matrix(view.camera_quaternion_wxyz)
    trans = np.asarray(view.camera_position_m, dtype=np.float64)
    pts_w = pts_cam @ rot.T + trans
    rgb_unocc = rgb_sub[vs_loc, us_loc]

    dists_c = np.linalg.norm(pts_w - center_xyz[None, :], axis=1)
    in_sphere = dists_c <= (float(radius_m) + 0.010)
    # Pillar 3 bimodal foreground isolation (RFC §8): active for small sub-5 cm ROIs
    # so shifting/recolored backgrounds behind thin rods/rims/knobs never contaminate
    # micro-change verdicts, while larger ROIs (> 5 cm) preserve exact legacy v3.6.1 behavior.
    is_bimodal = False
    if float(radius_m) <= 0.05:
        is_bimodal, z_thr, fg_med, bg_med = _otsu_bimodal_depth_split(zs, min_separation_m=0.006)
        if is_bimodal:
            fg_raw = zs[zs <= z_thr]
            bg_raw = zs[zs > z_thr]
            bg_p10 = float(np.percentile(bg_raw, 10)) if len(bg_raw) else bg_med
            fg_p96 = float(np.percentile(fg_raw, 96)) if len(fg_raw) else fg_med
            fg_upper = min(z_thr, bg_p10 - 0.003, fg_p96 + 0.004)
            fg_sel = (zs <= fg_upper) & in_sphere
            if int(np.sum(fg_sel)) < 4:
                fg_sel = (zs <= z_thr) & in_sphere
            if int(np.sum(fg_sel)) >= 4:
                in_sphere = fg_sel
            else:
                is_bimodal = False
    sphere_pts = pts_w[in_sphere]
    core_pts = pts_w[in_sphere & (dists_c <= float(radius_m))]
    in_sphere_mask = np.zeros_like(unocc_disk, dtype=bool)
    if np.any(in_sphere):
        in_sphere_mask[vs_loc[in_sphere], us_loc[in_sphere]] = True
    rgb_fg = rgb_unocc[in_sphere] if int(np.sum(in_sphere)) >= 4 else rgb_unocc
    mean_lab, lab_hist = compute_lab_signature(rgb_fg)

    norm_pts = core_pts if len(core_pts) >= 6 else (sphere_pts if len(sphere_pts) >= 6 else np.empty((0, 3)))
    normal_3d: np.ndarray | None = None
    if len(norm_pts) >= 6:
        centered = norm_pts - np.mean(norm_pts, axis=0)
        cov = (centered.T @ centered) / float(len(centered))
        eigvals, eigvecs = np.linalg.eigh(cov)
        if float(eigvals[1]) > 1e-8 and float(eigvals[0]) / max(float(eigvals[1]), 1e-12) <= 0.40:
            n = eigvecs[:, 0].astype(np.float64)
            nn = float(np.linalg.norm(n))
            if nn > 1e-9:
                n = n / nn
                if float(np.dot(n, trans - center_xyz)) < 0.0:
                    n = -n
                normal_3d = n

    return {
        "visibility": "visible",
        "is_bimodal": bool(is_bimodal),
        "box": (v0, v1, u0, u1),
        "unocc_disk": unocc_disk,
        "in_sphere_mask": in_sphere_mask,
        "depth_sub": depth_sub,
        "rgb_sub": rgb_sub,
        "pts_w": pts_w,
        "sphere_pts": sphere_pts,
        "mean_lab": mean_lab,
        "lab_hist": lab_hist,
        "normal_3d": normal_3d,
        "valid_pixels": n_unocc,
        "sphere_pixels": int(len(sphere_pts)),
        "occluded_fraction": round(occluded_frac, 4),
        "center_depth_m": float(z_c),
    }


def evaluate_local_roi_change_views(
    before_views: Mapping[str, CalibratedCameraObservation],
    after_views: Mapping[str, CalibratedCameraObservation],
    roi_center_xyz_m: Sequence[float],
    radius_m: float,
    *,
    before_cursor: SceneCursor,
    after_cursor: SceneCursor,
    camera_ids: Sequence[str] | None = None,
    supporting_observations: tuple[SupportingObservation, ...] = (),
    recommended_mobile_camera_id: str | None = None,
    depth_change_threshold_m: float = 0.006,
    appearance_change_threshold: float = 0.14,
    normal_change_threshold_deg: float = 12.0,
    min_visible_pixels: int = 8,
    occluder_margin_m: float = 0.015,
    decision_ns: int | None = None,
    decision_clock_id: str | None = None,
    freshness_status: str = "fresh",
    fresh_metrics: Mapping[str, Any] | None = None,
) -> LocalROIChangeVerdict:
    """Stateless pure-geometry small 3D-ROI micro-change evaluation across calibrated camera views.

    Requires zero evaluator sidecar instantiation and never mutates ``SceneStore``.
    """
    center = np.asarray(roi_center_xyz_m, dtype=np.float64).reshape(3)
    if not np.isfinite(center).all():
        raise ValueError("roi_center_xyz_m must contain finite 3D coordinates")
    rad = float(radius_m)
    if not np.isfinite(rad) or rad <= 0.0:
        raise ValueError("radius_m must be a positive finite float")
    center_t = (float(center[0]), float(center[1]), float(center[2]))
    f_metrics = dict(fresh_metrics) if fresh_metrics else {}

    before_cams = [c for c in camera_ids if c in before_views] if camera_ids is not None else list(before_views.keys())
    after_cams = [c for c in camera_ids if c in after_views] if camera_ids is not None else list(after_views.keys())

    if recommended_mobile_camera_id is None:
        for cid, v in after_views.items():
            if v.camera_role in ("wrist", "mobile", "head"):
                recommended_mobile_camera_id = cid
                break

    before_insp: dict[str, dict[str, Any]] = {
        cid: _inspect_local_roi_view_impl(
            before_views[cid],
            center,
            rad,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
        )
        for cid in before_cams
    }
    after_insp: dict[str, dict[str, Any]] = {
        cid: _inspect_local_roi_view_impl(
            after_views[cid],
            center,
            rad,
            min_visible_pixels=min_visible_pixels,
            occluder_margin_m=occluder_margin_m,
        )
        for cid in after_cams
    }

    vis_priority = {"visible": 4, "occluded": 3, "masked": 2, "out_of_fov": 1, "unknown": 0}
    b_vis_cams = [cid for cid, d in before_insp.items() if d["visibility"] == "visible"]
    a_vis_cams = [cid for cid, d in after_insp.items() if d["visibility"] == "visible"]
    b_status = (
        "visible"
        if b_vis_cams
        else max((d["visibility"] for d in before_insp.values()), key=lambda s: vis_priority.get(s, 0), default="unknown")
    )
    a_status = (
        "visible"
        if a_vis_cams
        else max((d["visibility"] for d in after_insp.values()), key=lambda s: vis_priority.get(s, 0), default="unknown")
    )

    if not b_vis_cams or not a_vis_cams:
        missing_ev: list[str] = []
        if not b_vis_cams:
            missing_ev.append(f"before_roi_visibility:{b_status}")
        if not a_vis_cams:
            missing_ev.append(f"after_roi_visibility:{a_status}")
        return LocalROIChangeVerdict(
            decision="unknown",
            roi_center_xyz_m=center_t,
            radius_m=rad,
            before_cursor=before_cursor,
            after_cursor=after_cursor,
            before_visibility=b_status,
            after_visibility=a_status,
            depth_delta_m=None,
            appearance_delta=None,
            normal_delta_deg=None,
            corroborating_cameras=(),
            supporting_observations=supporting_observations,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            freshness_status=freshness_status,
            reason="local_roi_occluded_masked_or_out_of_fov",
            missing_evidence=tuple(missing_ev),
            reobservation_hint=ReobservationHint(
                missing_evidence=tuple(missing_ev),
                target_entity_id=None,
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=recommended_mobile_camera_id,
                recommended_viewpoint_xyz_m=(center_t[0], center_t[1], center_t[2] + max(0.20, 4.0 * rad)),
                reason="Re-observe 3D-ROI from an unoccluded viewpoint before evaluating micro-change.",
            ),
            metrics={
                **f_metrics,
                "signed_height_delta_m": None,
                "volume_change_direction": "unknown",
                "geometric_change_confirmed": False,
                "before_visibility_by_camera": {c: d["visibility"] for c, d in before_insp.items()},
                "after_visibility_by_camera": {c: d["visibility"] for c, d in after_insp.items()},
            },
        )

    shared_vis = [c for c in b_vis_cams if c in a_vis_cams]
    per_cam_results: list[dict[str, Any]] = []
    corroborating: list[str] = []
    mode_used = "world_3d"

    def _signed_world_height_delta(bi: dict[str, Any], ai: dict[str, Any]) -> float:
        sp_b, sp_a = bi["sphere_pts"], ai["sphere_pts"]
        if len(sp_b) >= 4 and len(sp_a) >= 4:
            dz_p95 = float(np.percentile(sp_a[:, 2], 95) - np.percentile(sp_b[:, 2], 95))
            dz_med = float(np.median(sp_a[:, 2]) - np.median(sp_b[:, 2]))
            return dz_p95 if abs(dz_p95) >= abs(dz_med) else dz_med
        if len(sp_a) >= 4 and len(sp_b) < 4:
            return float(rad)
        if len(sp_b) >= 4 and len(sp_a) < 4:
            return float(-rad)
        return 0.0

    def _eval_pair_3d(bi: dict[str, Any], ai: dict[str, Any]) -> tuple[float, float, float, float, float | None]:
        sp_b, sp_a = bi["sphere_pts"], ai["sphere_pts"]
        h_val = _signed_world_height_delta(bi, ai)
        if len(sp_b) >= 4 and len(sp_a) >= 4:
            sb = sp_b[:: max(1, len(sp_b) // 256)]
            sa = sp_a[:: max(1, len(sp_a) // 256)]
            d_mat = np.linalg.norm(sb[:, None, :] - sa[None, :, :], axis=-1)
            d_b2a = float(np.percentile(d_mat.min(axis=1), 80))
            d_a2b = float(np.percentile(d_mat.min(axis=0), 80))
            z_top_shift = abs(float(np.percentile(sp_a[:, 2], 95)) - float(np.percentile(sp_b[:, 2], 95)))
            d_val = max(min(d_b2a, d_a2b), z_top_shift)
            s_val = float(np.percentile(sp_a[:, 2], 95) - np.percentile(sp_b[:, 2], 95))
            a_val = float(1.0 - lab_appearance_similarity(bi["mean_lab"], bi["lab_hist"], ai["mean_lab"], ai["lab_hist"]))
        elif (len(sp_b) >= 4) != (len(sp_a) >= 4):
            d_val = rad
            s_val = rad if len(sp_a) >= 4 else -rad
            a_val = float(1.0 - lab_appearance_similarity(bi["mean_lab"], bi["lab_hist"], ai["mean_lab"], ai["lab_hist"]))
        else:
            d_val = 0.0
            s_val = 0.0
            a_val = 0.0
        n_val: float | None = None
        if bi["normal_3d"] is not None and ai["normal_3d"] is not None:
            cos_n = float(np.clip(np.dot(bi["normal_3d"], ai["normal_3d"]), -1.0, 1.0))
            n_val = float(np.degrees(np.arccos(cos_n)))
        return d_val, s_val, h_val, a_val, n_val

    for cid in shared_vis:
        b_view = before_views[cid]
        a_view = after_views[cid]
        bi = before_insp[cid]
        ai = after_insp[cid]
        corroborating.append(cid)
        cam_mode = "world_3d"
        n_cam: float | None = None
        d_p15_cam: float | None = None
        d_p85_cam: float | None = None
        if b_view.calibration_id == a_view.calibration_id and bi["box"] == ai["box"]:
            cam_mode = "stationary_pixel_aligned"
            mode_used = "stationary_pixel_aligned"
            common = bi["unocc_disk"] & ai["unocc_disk"]
            b_bi = bool(bi.get("is_bimodal", False))
            a_bi = bool(ai.get("is_bimodal", False))
            if b_bi and not a_bi:
                fg_union = common & bi["in_sphere_mask"]
            elif a_bi and not b_bi:
                fg_union = common & ai["in_sphere_mask"]
            else:
                fg_union = common & (bi["in_sphere_mask"] | ai["in_sphere_mask"])
            h_cam = _signed_world_height_delta(bi, ai)
            if int(np.sum(fg_union)) >= 4:
                d_b = bi["depth_sub"][fg_union]
                d_a = ai["depth_sub"][fg_union]
                d_diff = d_a - d_b
                d_abs = np.abs(d_diff)
                d_cam = float(np.percentile(d_abs, 85))
                s_cam = float(np.median(d_diff))
                d_p15_cam = float(np.percentile(d_diff, 15))
                d_p85_cam = float(np.percentile(d_diff, 85))
                rgb_b = bi["rgb_sub"][fg_union].astype(np.float64)
                rgb_a = ai["rgb_sub"][fg_union].astype(np.float64)
                rgb_p85 = float(np.percentile(np.max(np.abs(rgb_a - rgb_b), axis=-1), 85)) / 255.0
                if b_bi != a_bi:
                    # Compare appearance on the exact same aligned foreground pixels when only one side is bimodal
                    b_mlab, b_lhist = compute_lab_signature(bi["rgb_sub"][fg_union])
                    a_mlab, a_lhist = compute_lab_signature(ai["rgb_sub"][fg_union])
                    lab_d = 1.0 - lab_appearance_similarity(b_mlab, b_lhist, a_mlab, a_lhist)
                else:
                    lab_d = 1.0 - lab_appearance_similarity(bi["mean_lab"], bi["lab_hist"], ai["mean_lab"], ai["lab_hist"])
                a_cam = max(float(lab_d), 0.75 * rgb_p85)
                if bi["normal_3d"] is not None and ai["normal_3d"] is not None:
                    cos_n = float(np.clip(np.dot(bi["normal_3d"], ai["normal_3d"]), -1.0, 1.0))
                    n_cam = float(np.degrees(np.arccos(cos_n)))
            else:
                d_cam, s_cam, a_cam, n_cam = 0.0, 0.0, 0.0, None
        else:
            d_cam, s_cam, h_cam, a_cam, n_cam = _eval_pair_3d(bi, ai)

        c_d = d_cam >= float(depth_change_threshold_m)
        c_a = a_cam >= float(appearance_change_threshold)
        c_n = n_cam is not None and n_cam >= float(normal_change_threshold_deg)
        per_cam_results.append(
            {
                "camera_id": cid,
                "mode": cam_mode,
                "depth_delta_m": d_cam,
                "signed_depth_delta_m": s_cam,
                "signed_depth_delta_p15_m": d_p15_cam,
                "signed_depth_delta_p85_m": d_p85_cam,
                "signed_height_delta_m": h_cam,
                "appearance_delta": a_cam,
                "normal_delta_deg": n_cam,
                "changed_depth": c_d,
                "changed_appearance": c_a,
                "changed_normal": c_n,
                "changed": bool(c_d or c_a or c_n),
            }
        )

    if not corroborating:
        mode_used = "cross_camera_world_3d"
        b_best = max(b_vis_cams, key=lambda c: before_insp[c]["valid_pixels"])
        a_best = max(a_vis_cams, key=lambda c: after_insp[c]["valid_pixels"])
        bi, ai = before_insp[b_best], after_insp[a_best]
        corroborating = list(dict.fromkeys([b_best, a_best]))
        d_cam, s_cam, h_cam, a_cam, n_cam = _eval_pair_3d(bi, ai)
        c_d = d_cam >= float(depth_change_threshold_m)
        c_a = a_cam >= float(appearance_change_threshold)
        c_n = n_cam is not None and n_cam >= float(normal_change_threshold_deg)
        per_cam_results.append(
            {
                "camera_id": f"{b_best}->{a_best}",
                "mode": mode_used,
                "depth_delta_m": d_cam,
                "signed_depth_delta_m": s_cam,
                "signed_depth_delta_p15_m": None,
                "signed_depth_delta_p85_m": None,
                "signed_height_delta_m": h_cam,
                "appearance_delta": a_cam,
                "normal_delta_deg": n_cam,
                "changed_depth": c_d,
                "changed_appearance": c_a,
                "changed_normal": c_n,
                "changed": bool(c_d or c_a or c_n),
            }
        )

    n_views = len(per_cam_results)
    depth_vals = [float(r["depth_delta_m"]) for r in per_cam_results]
    signed_vals = [float(r["signed_depth_delta_m"]) for r in per_cam_results]
    height_vals = [float(r["signed_height_delta_m"]) for r in per_cam_results]
    p15_vals = [float(r["signed_depth_delta_p15_m"]) for r in per_cam_results if r["signed_depth_delta_p15_m"] is not None]
    p85_vals = [float(r["signed_depth_delta_p85_m"]) for r in per_cam_results if r["signed_depth_delta_p85_m"] is not None]
    app_vals = [float(r["appearance_delta"]) for r in per_cam_results]
    norm_vals = [float(r["normal_delta_deg"]) for r in per_cam_results if r["normal_delta_deg"] is not None]

    depth_delta = float(np.median(depth_vals)) if depth_vals else None
    signed_delta = float(np.median(signed_vals)) if signed_vals else None
    signed_height_delta = float(np.median(height_vals)) if height_vals else None
    signed_p15 = float(np.median(p15_vals)) if p15_vals else None
    signed_p85 = float(np.median(p85_vals)) if p85_vals else None
    app_delta = float(np.median(app_vals)) if app_vals else None
    norm_delta = float(np.median(norm_vals)) if norm_vals else None

    n_changed = sum(1 for r in per_cam_results if r["changed"])
    changed_depth = depth_delta is not None and depth_delta >= float(depth_change_threshold_m)
    changed_app = app_delta is not None and app_delta >= float(appearance_change_threshold)
    changed_norm = norm_delta is not None and norm_delta >= float(normal_change_threshold_deg)

    multi_view_conflict = False
    if n_views == 1:
        is_changed = bool(per_cam_results[0]["changed"])
    elif n_views == 2:
        if n_changed == 1:
            multi_view_conflict = True
            is_changed = False
        else:
            is_changed = n_changed == 2
    else:
        is_changed = n_changed > (n_views / 2.0)

    if multi_view_conflict:
        decision = "unknown"
        reason = "local_roi_multi_view_conflict"
    elif is_changed:
        triggers = [name for name, flag in (("depth", changed_depth), ("appearance", changed_app), ("normal", changed_norm)) if flag]
        if not triggers:
            triggers = ["consensus"]
        decision = "changed"
        reason = f"local_roi_micro_change_detected:{'+'.join(triggers)}"
    else:
        decision = "unchanged"
        reason = "local_roi_verified_unchanged"

    geom_confirmed = bool(changed_depth or changed_norm)
    thr_d = float(depth_change_threshold_m)
    if decision == "unknown":
        vol_dir = "unknown"
    elif decision == "unchanged":
        vol_dir = "unchanged"
    elif not geom_confirmed:
        vol_dir = "appearance_only_jitter"
    else:
        if signed_height_delta is not None and signed_height_delta >= 0.5 * thr_d:
            vol_dir = "added_or_raised"
        elif signed_height_delta is not None and signed_height_delta <= -0.5 * thr_d:
            vol_dir = "removed_or_lowered"
        elif signed_p15 is not None and signed_p85 is not None and abs(signed_p15) >= thr_d and abs(signed_p15) > abs(signed_p85):
            vol_dir = "added_or_raised"
        elif signed_p85 is not None and signed_p15 is not None and signed_p85 >= thr_d and abs(signed_p85) > abs(signed_p15):
            vol_dir = "removed_or_lowered"
        else:
            vol_dir = "geometric_rearranged"

    return LocalROIChangeVerdict(
        decision=decision,
        roi_center_xyz_m=center_t,
        radius_m=rad,
        before_cursor=before_cursor,
        after_cursor=after_cursor,
        before_visibility="visible",
        after_visibility="visible",
        depth_delta_m=depth_delta,
        appearance_delta=app_delta,
        normal_delta_deg=norm_delta,
        corroborating_cameras=tuple(corroborating),
        supporting_observations=supporting_observations,
        decision_ns=decision_ns,
        decision_clock_id=decision_clock_id,
        freshness_status=freshness_status,
        reason=reason,
        metrics={
            **f_metrics,
            "comparison_mode": mode_used,
            "signed_depth_delta_m": signed_delta,
            "signed_depth_delta_p15_m": signed_p15,
            "signed_depth_delta_p85_m": signed_p85,
            "signed_height_delta_m": signed_height_delta,
            "volume_change_direction": vol_dir,
            "geometric_change_confirmed": geom_confirmed,
            "changed_depth": changed_depth,
            "changed_appearance": changed_app,
            "changed_normal": changed_norm,
            "agreeing_changed_cameras": n_changed,
            "evaluated_camera_count": n_views,
            "multi_view_conflict": multi_view_conflict,
            "per_camera": {r["camera_id"]: r for r in per_cam_results},
        },
    )


__all__ = [
    "ActiveEntitiesProjection",
    "ApproachClearanceVerdict",
    "BoundEntitySurface",
    "CalibratedCameraObservation",
    "ENTITY_FOV_STATUSES",
    "ENTITY_LIFECYCLE_STATES",
    "EntityGeometry3D",
    "EntityLifecycleRecord",
    "FreshnessAudit",
    "GraspGeometryVerdict",
    "LocalROIChangeVerdict",
    "MeasuredAffordanceAnchor",
    "ProjectedPoint2D",
    "RegionClearanceVerdict",
    "ReobservationHint",
    "SpatialRelationEvaluator",
    "SpatialRelationVerdict",
    "SupportingObservation",
    "SurfaceCluster3D",
    "SurfaceContinuityVerdict",
    "WorkspaceRegion3D",
    "build_world_heightfield",
    "compute_lab_signature",
    "depth_m_to_uint16_mm",
    "estimate_support_plane_z",
    "evaluate_local_roi_change_views",
    "extract_surface_clusters",
    "infer_workspace_bounds_xy",
    "lab_appearance_similarity",
    "project_snapshot_entities",
    "quat_wxyz_to_rotation_matrix",
    "reconstruct_entity_geometry_from_rgbd",
    "reconstruct_region_from_rgbd",
]
