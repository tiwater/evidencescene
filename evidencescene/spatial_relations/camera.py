"""Calibrated RGB-D camera observation container, projection math, and verified depth buffer helpers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import threading
import weakref
from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Mapping

import numpy as np

from evidencescene.spatial_state import RegisteredDepth, SemanticObservation, VerifiedDepthBuffer


# Frozen observations own their calibration and depth. Cache by object identity,
# never by camera label or timestamp, which can repeat across scenes and resets.
_WORLD_CACHE_LIMIT = 32 << 20
_world_cache: OrderedDict[int, tuple[weakref.ReferenceType, np.ndarray]] = OrderedDict()
_world_lock = threading.Lock()


def _forget_projection(ref: weakref.ReferenceType) -> None:
    with _world_lock:
        for key, (owner, _) in _world_cache.items():
            if owner is ref:
                del _world_cache[key]
                break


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
    d = np.asarray(depth_m)
    if d.ndim != 2:
        raise ValueError("Expected 2D metric depth array")
    if d.dtype not in (np.float32, np.float64):
        d = d.astype(np.float32)
    valid = np.isfinite(d) & (d > 0.0) & (d <= 65.535)
    mm = np.zeros(d.shape, dtype=np.uint16)
    mm[valid] = np.rint(1000.0 * d[valid]).astype(np.uint16)
    return mm


def masked_depth_m_to_uint16_mm(
    depth_m: np.ndarray,
    *,
    min_depth_m: float = 0.02,
    max_depth_m: float = 5.0,
    valid_mask: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Quantize metric depth to uint16 millimeters while zeroing masked, excluded, or out-of-range pixels."""
    d = np.asarray(depth_m)
    mm = depth_m_to_uint16_mm(d)
    mask = np.isfinite(d) & (d >= float(min_depth_m)) & (d <= float(max_depth_m))
    if valid_mask is not None:
        mask &= np.asarray(valid_mask, dtype=bool)
    if exclude_mask is not None:
        mask &= ~np.asarray(exclude_mask, dtype=bool)
    return np.where(mask, mm, np.uint16(0))


def compute_camera_calibration_id(
    intrinsics_matrix: np.ndarray,
    camera_position_m: Sequence[float],
    camera_quaternion_wxyz: Sequence[float],
    *,
    image_height: int,
    image_width: int,
    camera_convention: str = "opencv",
) -> str:
    """Compute a collision-resistant SHA-256 calibration fingerprint including resolution and axis convention."""
    payload = np.concatenate(
        [
            np.asarray(intrinsics_matrix, dtype=np.float64).reshape(9),
            np.asarray(camera_position_m, dtype=np.float64).reshape(3),
            np.asarray(camera_quaternion_wxyz, dtype=np.float64).reshape(4),
            np.asarray([float(image_height), float(image_width)], dtype=np.float64),
        ]
    )
    conv_b = str(camera_convention).strip().lower().encode("ascii", errors="replace")
    return hashlib.sha256(payload.tobytes() + b"|" + conv_b).hexdigest()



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
    far_plane_is_free_space: bool = False
    has_rgb: bool = True
    observed_entity_masks: Mapping[str, np.ndarray] | None = None
    robot_surface_masks: Mapping[tuple[str, str], np.ndarray] | None = None
    _finite_fg_count_cache: int | None = field(default=None, init=False, repr=False, compare=False)
    _rot_wc_cache: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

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
        object.__setattr__(self, "far_plane_is_free_space", bool(self.far_plane_is_free_space))
        object.__setattr__(self, "has_rgb", bool(self.has_rgb))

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
            far_plane_is_free_space=bool(self.far_plane_is_free_space),
        )

    @classmethod
    def from_calibrated_frame(cls, frame: Any) -> CalibratedCameraObservation:
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

        cf = CalibratedRGBDFrame.from_any(frame).rectified()
        has_rgb = cf.rgb_u8 is not None
        rgb = cf.rgb_u8 if has_rgb else np.zeros((cf.height, cf.width, 3), dtype=np.uint8)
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
            far_plane_is_free_space=bool(cf.far_plane_is_free_space),
            has_rgb=has_rgb,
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
        far_plane_is_free_space: bool = False,
        has_rgb: bool = True,
    ) -> CalibratedCameraObservation:
        """Construct an immutable observation reusing already-pinned read-only image buffers without copying."""
        pos = tuple(float(v) for v in camera_position_m)
        quat = tuple(float(v) for v in camera_quaternion_wxyz)
        if len(pos) != 3 or not np.isfinite(pos).all():
            raise ValueError("Invalid 3D camera position")
        if len(quat) != 4 or not np.isfinite(quat).all() or float(np.linalg.norm(quat)) <= 1e-12:
            raise ValueError("Invalid camera quaternion")
        if (
            intrinsics_matrix.shape != (3, 3)
            or not np.isfinite(intrinsics_matrix).all()
            or intrinsics_matrix[0, 0] <= 0
            or intrinsics_matrix[1, 1] <= 0
        ):
            raise ValueError("Invalid 3x3 camera intrinsics matrix")
        if camera_convention not in ("opengl", "opencv"):
            raise ValueError("camera_convention must be 'opengl' or 'opencv'")
        if not (np.isfinite(min_depth_m) and np.isfinite(max_depth_m) and 0.0 < float(min_depth_m) < float(max_depth_m)):
            raise ValueError("Invalid depth range bounds")
        if rgb.flags.writeable or depth_m.flags.writeable or intrinsics_matrix.flags.writeable:
            return cls(
                camera_id=camera_id,
                observation_id=observation_id,
                rgb=rgb,
                depth_m=depth_m,
                intrinsics_matrix=intrinsics_matrix,
                camera_position_m=pos,
                camera_quaternion_wxyz=quat,
                sensor_clock_id=sensor_clock_id,
                observation_ns=observation_ns,
                camera_convention=camera_convention,
                min_depth_m=min_depth_m,
                max_depth_m=max_depth_m,
                valid_mask=valid_mask,
                camera_role=camera_role,
                exclude_mask=exclude_mask,
                far_plane_is_free_space=bool(far_plane_is_free_space),
                has_rgb=bool(has_rgb),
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
        object.__setattr__(obj, "camera_position_m", pos)
        object.__setattr__(obj, "camera_quaternion_wxyz", quat)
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
        object.__setattr__(obj, "far_plane_is_free_space", bool(far_plane_is_free_space))
        object.__setattr__(obj, "has_rgb", bool(has_rgb))
        object.__setattr__(obj, "_finite_fg_count_cache", None)
        object.__setattr__(obj, "_rot_wc_cache", None)
        return obj

    def _rot_wc(self) -> np.ndarray:
        rot = self._rot_wc_cache
        if rot is None:
            rot = quat_wxyz_to_rotation_matrix(self.camera_quaternion_wxyz)
            rot.setflags(write=False)
            object.__setattr__(self, "_rot_wc_cache", rot)
        return rot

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
        mm = depth_m_to_uint16_mm(self.depth_m)
        return np.where(self.effective_valid_mask(), mm, np.uint16(0))

    @property
    def calibration_id(self) -> str:
        return compute_camera_calibration_id(
            self.intrinsics_matrix,
            self.camera_position_m,
            self.camera_quaternion_wxyz,
            image_height=self.image_height,
            image_width=self.image_width,
            camera_convention=self.camera_convention,
        )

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
        """Backproject every pixel, returning an independent writable array."""
        if self.depth_m.size * 24 > _WORLD_CACHE_LIMIT or self.depth_m.flags.writeable:
            return self._backproject_depth()
        key = id(self)
        with _world_lock:
            entry = _world_cache.get(key)
            if entry is not None and entry[0]() is self:
                _world_cache.move_to_end(key)
        if entry is not None and entry[0]() is self:
            return entry[1].copy()

        points = self._backproject_depth()
        points.setflags(write=False)
        with _world_lock:
            _world_cache[key] = (weakref.ref(self, _forget_projection), points)
            total = sum(data.nbytes for _, data in _world_cache.values())
            while total > _WORLD_CACHE_LIMIT or len(_world_cache) > 32:
                _, (_, evicted) = _world_cache.popitem(last=False)
                total -= evicted.nbytes
        return points.copy()

    def _backproject_depth(self) -> np.ndarray:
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
        rot = self._rot_wc()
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
        rot = self._rot_wc()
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
        rot = self._rot_wc()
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

    def has_verified_finite_foreground_depth(self, min_finite_pixels: int = 16) -> bool:
        """Return True iff this view declares open-backdrop far-plane free space AND has non-dropout finite depth."""
        if not self.far_plane_is_free_space:
            return False
        cnt = self._finite_fg_count_cache
        if cnt is None:
            cnt = int(np.count_nonzero(self.effective_valid_mask()))
            object.__setattr__(self, "_finite_fg_count_cache", cnt)
        return cnt >= int(min_finite_pixels)

    def is_far_plane_free_pixel(self, u: int, v: int) -> bool:
        """Return True iff pixel ``(u, v)`` is verified open-backdrop far-plane air (raw NaN/+inf, zero fabricated depth)."""
        if not self.has_verified_finite_foreground_depth():
            return False
        z_raw = float(self.depth_m[v, u])
        if not (math.isnan(z_raw) or (math.isinf(z_raw) and z_raw > 0.0)):
            return False
        if self.valid_mask is not None and not bool(self.valid_mask[v, u]):
            return False
        if self.exclude_mask is not None and bool(self.exclude_mask[v, u]):
            return False
        return True

    def world_to_optical(self, world_points_m: np.ndarray) -> np.ndarray:
        """Transform Nx3 world points into OpenCV optical frame ``(+X right, +Y down, +Z forward)``."""
        pts = np.asarray(world_points_m, dtype=np.float64).reshape(-1, 3)
        rot = self._rot_wc()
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

    def pixel_rays_world(
        self,
        vs: np.ndarray,
        us: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(origin_w (3,), unit_dirs_w (N, 3))`` for calibrated pixel coordinates ``(vs, us)``."""
        origin_w = np.asarray(self.camera_position_m, dtype=np.float64)
        vs_arr = np.asarray(vs, dtype=np.float64).ravel()
        us_arr = np.asarray(us, dtype=np.float64).ravel()
        if len(vs_arr) == 0:
            return origin_w, np.empty((0, 3), dtype=np.float64)
        fx, fy, cx, cy = self.intrinsics_tuple
        xc = (us_arr - cx) / fx
        yc = (vs_arr - cy) / fy
        if self.camera_convention == "opengl":
            dirs_c = np.column_stack([xc, -yc, -np.ones_like(xc)])
        else:
            dirs_c = np.column_stack([xc, yc, np.ones_like(xc)])
        dirs_c /= np.maximum(np.linalg.norm(dirs_c, axis=1, keepdims=True), 1e-12)
        rot = self._rot_wc()
        dirs_w = dirs_c @ rot.T
        return origin_w, dirs_w

    def project_pixels_to_z_plane_xy(
        self,
        vs: np.ndarray,
        us: np.ndarray,
        z_plane_m: float,
        *,
        min_abs_dz: float = 0.14,
        max_range_m: float = 3.5,
    ) -> np.ndarray:
        """Intersect calibrated camera rays for pixels ``(vs, us)`` with horizontal plane ``z = z_plane_m``."""
        origin_w, dirs_w = self.pixel_rays_world(vs, us)
        if len(dirs_w) == 0:
            return np.empty((0, 2), dtype=np.float64)
        dz = dirs_w[:, 2]
        delta_z = float(z_plane_m) - float(origin_w[2])
        ok = (dz * delta_z > 0.0) & (np.abs(dz) >= float(min_abs_dz))
        if not np.any(ok):
            return np.empty((0, 2), dtype=np.float64)
        t = delta_z / dz[ok]
        in_rng = (t >= 0.04) & (t <= float(max_range_m))
        if not np.any(in_rng):
            return np.empty((0, 2), dtype=np.float64)
        return origin_w[:2][None, :] + t[in_rng, None] * dirs_w[ok][in_rng, :2]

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

