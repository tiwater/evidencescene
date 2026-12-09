"""Canonical calibrated RGB-D camera frame contract, cached Brown-Conrady undistortion,
and task-neutral tool-tip local depth clearance & post-lift evacuation operators.

Pure lower-layer primitives (zero imports from higher EvidenceScene layers, SIRA, or benchmarks).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import KW_ONLY, dataclass, replace
import hashlib
import math
import threading
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as _ScipyRotation


TOOL_TIP_CLEARANCE_CONTRACT_VERSION = "tool_tip_clearance.v1"
LIFT_EVACUATION_CONTRACT_VERSION = "lift_evacuation.v1"

_REMAP_CACHE_LOCK = threading.RLock()
_REMAP_CACHE_MAX_ENTRIES = 128
_REMAP_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_REMAP_CACHE_HITS = 0
_REMAP_CACHE_MISSES = 0


def normalize_distortion_coeffs(raw: Sequence[float] | np.ndarray | None) -> tuple[float, ...]:
    """Validate optional OpenCV Brown-Conrady distortion coefficients (up to 8 finite values).

    Non-empty sequences are zero-padded to OpenCV-accepted lengths (4, 5, or 8) so
    short tuples like ``(k1, k2)`` never crash ``cv2.initUndistortRectifyMap``.
    """
    if raw is None:
        return ()
    arr = np.asarray(raw, dtype=np.float64).ravel()
    if arr.size == 0:
        return ()
    if arr.size > 8:
        raise ValueError(f"distortion_coeffs must have at most 8 values (got {arr.size})")
    if not np.isfinite(arr).all():
        raise ValueError("distortion_coeffs must contain only finite numbers")
    vals = [float(v) for v in arr.tolist()]
    if len(vals) < 4:
        vals.extend([0.0] * (4 - len(vals)))
    elif 5 < len(vals) < 8:
        vals.extend([0.0] * (8 - len(vals)))
    return tuple(vals)


def has_nonzero_distortion(coeffs: Sequence[float] | np.ndarray | None) -> bool:
    """Return True iff ``coeffs`` contains any non-negligible OpenCV distortion term."""
    if coeffs is None:
        return False
    for v in coeffs:
        if abs(float(v)) > 1e-12:
            return True
    return False


def clear_undistort_remap_cache() -> None:
    """Clear the process-wide calibration-signature undistortion remap cache and reset stats."""
    global _REMAP_CACHE_HITS, _REMAP_CACHE_MISSES
    with _REMAP_CACHE_LOCK:
        _REMAP_CACHE.clear()
        _REMAP_CACHE_HITS = 0
        _REMAP_CACHE_MISSES = 0


def get_undistort_remap_cache_stats() -> dict[str, int]:
    """Return hit/miss/size metrics for the calibration-signature undistortion remap cache."""
    with _REMAP_CACHE_LOCK:
        return {
            "entries": len(_REMAP_CACHE),
            "max_entries": int(_REMAP_CACHE_MAX_ENTRIES),
            "hits": int(_REMAP_CACHE_HITS),
            "misses": int(_REMAP_CACHE_MISSES),
        }


def _get_or_build_undistort_maps(
    width: int,
    height: int,
    K: np.ndarray,
    coeffs: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retrieve or compute cached ``cv2.initUndistortRectifyMap`` tables keyed by calibration signature."""
    global _REMAP_CACHE_HITS, _REMAP_CACHE_MISSES
    sig = (
        int(width),
        int(height),
        round(float(K[0, 0]), 9),
        round(float(K[1, 1]), 9),
        round(float(K[0, 2]), 9),
        round(float(K[1, 2]), 9),
        round(float(K[0, 1]), 9),
        tuple(round(float(c), 12) for c in coeffs),
    )
    with _REMAP_CACHE_LOCK:
        cached = _REMAP_CACHE.get(sig)
        if cached is not None:
            _REMAP_CACHE.move_to_end(sig)
            _REMAP_CACHE_HITS += 1
            return cached

    dist_arr = np.asarray(coeffs, dtype=np.float64)
    map1, map2 = cv2.initUndistortRectifyMap(
        np.asarray(K, dtype=np.float64).reshape(3, 3),
        dist_arr,
        np.eye(3, dtype=np.float64),
        np.asarray(K, dtype=np.float64).reshape(3, 3),
        (int(width), int(height)),
        cv2.CV_32FC1,
    )
    in_bounds = (
        np.isfinite(map1)
        & np.isfinite(map2)
        & (map1 >= 0.0)
        & (map1 <= float(width - 1))
        & (map2 >= 0.0)
        & (map2 <= float(height - 1))
    )
    map1.setflags(write=False)
    map2.setflags(write=False)
    in_bounds.setflags(write=False)

    with _REMAP_CACHE_LOCK:
        # Check again in case another thread built the same signature concurrently
        existing = _REMAP_CACHE.get(sig)
        if existing is not None:
            _REMAP_CACHE.move_to_end(sig)
            _REMAP_CACHE_HITS += 1
            return existing
        _REMAP_CACHE_MISSES += 1
        _REMAP_CACHE[sig] = (map1, map2, in_bounds)
        while len(_REMAP_CACHE) > _REMAP_CACHE_MAX_ENTRIES:
            _REMAP_CACHE.popitem(last=False)
        return (map1, map2, in_bounds)


def undistort_rgbd_frame(
    rgb_u8: np.ndarray | None,
    depth_m: np.ndarray,
    intrinsics_3x3: np.ndarray,
    distortion_coeffs: Sequence[float] | np.ndarray | None,
    *,
    valid_mask: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray, bool]:
    """Rectify an RGB-D frame once using a calibration-signature-cached OpenCV remap table.

    Uses ``INTER_LINEAR`` for RGB and strictly ``INTER_NEAREST`` for metric depth and boolean
    masks (never interpolating across depth discontinuities). Out-of-bounds warped borders are
    explicitly invalidated (`NaN` depth and `valid_mask=False`). Returns immediately with zero
    copies when ``distortion_coeffs`` is empty or all-zero.
    """
    K = np.asarray(intrinsics_3x3, dtype=np.float64).reshape(3, 3)
    coeffs = normalize_distortion_coeffs(distortion_coeffs)
    if not has_nonzero_distortion(coeffs):
        return rgb_u8, depth_m, valid_mask, exclude_mask, K, False

    h, w = int(depth_m.shape[0]), int(depth_m.shape[1])
    map1, map2, in_bounds = _get_or_build_undistort_maps(w, h, K, coeffs)

    rgb_rect: np.ndarray | None = None
    if rgb_u8 is not None:
        rgb_in = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        rgb_rect = cv2.remap(
            rgb_in,
            map1,
            map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    dep_dtype = depth_m.dtype if depth_m.dtype in (np.float32, np.float64) else np.float32
    dep_in = np.ascontiguousarray(depth_m, dtype=dep_dtype)
    dep_rect = cv2.remap(
        dep_in,
        map1,
        map2,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan"),
    )
    if not bool(in_bounds.all()):
        dep_rect = np.where(in_bounds, dep_rect, np.nan).astype(dep_dtype, copy=False)

    vm_rect: np.ndarray | None = None
    if valid_mask is not None:
        vm_u8 = np.ascontiguousarray(np.asarray(valid_mask, dtype=np.uint8))
        vm_w = cv2.remap(
            vm_u8,
            map1,
            map2,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        vm_rect = (vm_w > 0) & in_bounds
    elif not bool(in_bounds.all()):
        vm_rect = in_bounds.copy()

    em_rect: np.ndarray | None = None
    if exclude_mask is not None:
        em_u8 = np.ascontiguousarray(np.asarray(exclude_mask, dtype=np.uint8))
        em_w = cv2.remap(
            em_u8,
            map1,
            map2,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        em_rect = em_w > 0

    return rgb_rect, dep_rect, vm_rect, em_rect, K, True


def _normalize_se3_4x4(mat: Any) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    if not np.isfinite(arr).all():
        raise ValueError("world_from_camera_4x4 must contain finite values")
    out = np.eye(4, dtype=np.float64)
    r_in = arr[:3, :3]
    if float(np.max(np.abs(r_in.T @ r_in - np.eye(3)))) < 1e-5 and float(np.linalg.det(r_in)) > 0.0:
        rot = r_in
    else:
        u, _, vt = np.linalg.svd(r_in)
        rot = u @ vt
        if float(np.linalg.det(rot)) < 0.0:
            u[:, -1] *= -1.0
            rot = u @ vt
    out[:3, :3] = rot
    out[:3, 3] = arr[:3, 3]
    return out


def _quat_wxyz_to_rot(quat_wxyz: Sequence[float]) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not np.isfinite(q).all() or n <= 1e-12:
        raise ValueError("camera_quaternion_wxyz must be a non-zero finite quaternion")
    q = q / n
    return _ScipyRotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


@dataclass(frozen=True)
class CalibratedRGBDFrame:
    """Single canonical calibrated RGB-D camera frame contract across EvidenceScene v4.

    Unifies ``RGBDFrameInput``, ``CalibratedCameraObservation``, ``CalibratedViewAdapter``,
    and ``CalibratedDepthRayView`` into one canonical OpenCV optical SE(3) representation
    with native optional OpenCV Brown-Conrady ``distortion_coeffs`` and cached undistortion.
    """

    camera_id: str
    _: KW_ONLY
    depth_m: np.ndarray
    intrinsics_3x3: np.ndarray
    world_from_camera_4x4: np.ndarray
    rgb_u8: np.ndarray | None = None
    distortion_coeffs: tuple[float, ...] = ()
    already_rectified: bool = False
    camera_convention: str = "opencv"
    mount: str = "fixed_world"
    min_depth_m: float = 0.04
    max_depth_m: float = 5.0
    valid_mask: np.ndarray | None = None
    exclude_mask: np.ndarray | None = None
    observation_id: str = ""
    sensor_clock_id: str = "evidencescene-clock"
    observation_ns: int | None = None
    fovy_deg: float = 60.0
    aspect: float = 1.7778
    pose_source: str = "calibrated_known"
    far_plane_is_free_space: bool = False
    robot_surface_masks: Mapping[tuple[str, str], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")
        dep = np.asarray(self.depth_m)
        if dep.ndim != 2:
            raise ValueError(f"depth_m must have shape (H, W), got {dep.shape}")
        h, w = int(dep.shape[0]), int(dep.shape[1])
        if self.rgb_u8 is not None:
            rgb = np.asarray(self.rgb_u8, dtype=np.uint8)
            if rgb.ndim != 3 or rgb.shape[:2] != (h, w) or rgb.shape[2] != 3:
                raise ValueError(f"rgb_u8 must have shape {(h, w, 3)}, got {rgb.shape}")
            object.__setattr__(self, "rgb_u8", rgb)
        K = np.asarray(self.intrinsics_3x3, dtype=np.float64).reshape(3, 3)
        if not np.isfinite(K).all() or K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
            raise ValueError("intrinsics_3x3 must be finite with positive fx and fy")
        T = _normalize_se3_4x4(self.world_from_camera_4x4)
        conv = str(self.camera_convention).strip().lower()
        if conv not in ("opencv", "opengl"):
            raise ValueError(f"Unsupported camera_convention {self.camera_convention!r}")
        if conv == "opengl":
            # Canonicalize OpenGL camera axes (+X right, +Y up, -Z forward) into OpenCV optical (+X, +Y down, +Z forward)
            T = T.copy()
            T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
            conv = "opencv"
        coeffs = normalize_distortion_coeffs(self.distortion_coeffs)
        vm = np.asarray(self.valid_mask, dtype=np.bool_) if self.valid_mask is not None else None
        if vm is not None and vm.shape != (h, w):
            raise ValueError(f"valid_mask shape {vm.shape} mismatches depth shape {(h, w)}")
        em = np.asarray(self.exclude_mask, dtype=np.bool_) if self.exclude_mask is not None else None
        if em is not None and em.shape != (h, w):
            raise ValueError(f"exclude_mask shape {em.shape} mismatches depth shape {(h, w)}")

        if self.robot_surface_masks:
            from types import MappingProxyType
            masks = {}
            for owner, raw in self.robot_surface_masks.items():
                if not isinstance(owner, tuple) or len(owner) != 2 or not all(isinstance(s, str) and s.strip() for s in owner):
                    raise ValueError("invalid robot surface owner")
                mask = np.array(raw, dtype=bool, copy=True)
                if mask.shape != dep.shape:
                    raise ValueError("robot surface mask must match the camera depth")
                mask.setflags(write=False)
                masks[owner] = mask
            object.__setattr__(self, "robot_surface_masks", MappingProxyType(masks))
        object.__setattr__(self, "camera_id", self.camera_id.strip())
        object.__setattr__(self, "depth_m", dep)
        object.__setattr__(self, "intrinsics_3x3", K)
        object.__setattr__(self, "world_from_camera_4x4", T)
        object.__setattr__(self, "distortion_coeffs", coeffs)
        object.__setattr__(self, "already_rectified", bool(self.already_rectified))
        object.__setattr__(self, "camera_convention", conv)
        object.__setattr__(self, "mount", str(self.mount))
        object.__setattr__(self, "min_depth_m", float(self.min_depth_m))
        object.__setattr__(self, "max_depth_m", float(self.max_depth_m))
        object.__setattr__(self, "valid_mask", vm)
        object.__setattr__(self, "exclude_mask", em)
        object.__setattr__(self, "far_plane_is_free_space", bool(self.far_plane_is_free_space))

    @classmethod
    def from_pose_quat(
        cls,
        *,
        camera_id: str,
        depth_m: np.ndarray,
        intrinsics_3x3: np.ndarray,
        camera_position_m: Sequence[float],
        camera_quaternion_wxyz: Sequence[float],
        rgb_u8: np.ndarray | None = None,
        distortion_coeffs: Sequence[float] | None = None,
        already_rectified: bool = False,
        camera_convention: str = "opencv",
        mount: str = "fixed_world",
        min_depth_m: float = 0.04,
        max_depth_m: float = 5.0,
        valid_mask: np.ndarray | None = None,
        exclude_mask: np.ndarray | None = None,
        robot_surface_masks: Mapping[tuple[str, str], np.ndarray] | None = None,
        observation_id: str = "",
        sensor_clock_id: str = "evidencescene-clock",
        observation_ns: int | None = None,
        pose_source: str = "calibrated_known",
        far_plane_is_free_space: bool = False,
    ) -> CalibratedRGBDFrame:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _quat_wxyz_to_rot(camera_quaternion_wxyz)
        T[:3, 3] = np.asarray(camera_position_m, dtype=np.float64).reshape(3)
        return cls(
            camera_id=camera_id,
            rgb_u8=rgb_u8,
            depth_m=depth_m,
            intrinsics_3x3=intrinsics_3x3,
            world_from_camera_4x4=T,
            distortion_coeffs=normalize_distortion_coeffs(distortion_coeffs),
            already_rectified=already_rectified,
            camera_convention=camera_convention,
            mount=mount,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            valid_mask=valid_mask,
            exclude_mask=exclude_mask,
            robot_surface_masks=robot_surface_masks,
            observation_id=observation_id,
            sensor_clock_id=sensor_clock_id,
            observation_ns=observation_ns,
            pose_source=pose_source,
            far_plane_is_free_space=bool(far_plane_is_free_space),
        )

    @classmethod
    def from_any(cls, frame: Any) -> CalibratedRGBDFrame:
        """Convert any EvidenceScene camera frame object into the canonical ``CalibratedRGBDFrame``."""
        if isinstance(frame, cls):
            return frame
        if hasattr(frame, "to_calibrated_frame"):
            return frame.to_calibrated_frame()
        # Structural duck-type fallback for RGBDFrameInput / CalibratedViewAdapter / CalibratedDepthRayView / CalibratedCameraObservation
        cam_id = str(getattr(frame, "camera_id"))
        depth_m = getattr(frame, "depth_m")
        rgb_u8 = getattr(frame, "rgb_u8", getattr(frame, "rgb", None))
        K = getattr(frame, "intrinsics_3x3", getattr(frame, "intrinsics_matrix", None))
        dist = normalize_distortion_coeffs(getattr(frame, "distortion_coeffs", None))
        already_rect = bool(getattr(frame, "already_rectified", False))
        mount = str(getattr(frame, "mount", getattr(frame, "camera_role", "fixed_world")))
        min_d = float(getattr(frame, "min_depth_m", 0.04))
        max_d = float(getattr(frame, "max_depth_m", 5.0))
        vm = getattr(frame, "valid_mask", None)
        em = getattr(frame, "exclude_mask", None)
        obs_id = str(getattr(frame, "observation_id", ""))
        clk_id = str(getattr(frame, "sensor_clock_id", "evidencescene-clock"))
        obs_ns = getattr(frame, "observation_ns", None)
        pose_src = str(getattr(frame, "pose_source", "calibrated_known"))
        fovy = float(getattr(frame, "fovy_deg", 60.0))
        aspect = float(getattr(frame, "aspect", 1.7778))
        fp_free = bool(getattr(frame, "far_plane_is_free_space", False))

        if hasattr(frame, "world_from_camera_4x4"):
            return cls(
                camera_id=cam_id,
                rgb_u8=rgb_u8,
                depth_m=depth_m,
                intrinsics_3x3=K,
                world_from_camera_4x4=getattr(frame, "world_from_camera_4x4"),
                distortion_coeffs=dist,
                already_rectified=already_rect,
                camera_convention=str(getattr(frame, "camera_convention", "opencv")),
                mount=mount,
                min_depth_m=min_d,
                max_depth_m=max_d,
                valid_mask=vm,
                exclude_mask=em,
                robot_surface_masks=getattr(frame, "robot_surface_masks", None),
                observation_id=obs_id,
                sensor_clock_id=clk_id,
                observation_ns=obs_ns,
                fovy_deg=fovy,
                aspect=aspect,
                pose_source=pose_src,
                far_plane_is_free_space=fp_free,
            )
        if hasattr(frame, "camera_position_m") and hasattr(frame, "camera_quaternion_wxyz"):
            return cls.from_pose_quat(
                camera_id=cam_id,
                rgb_u8=rgb_u8,
                depth_m=depth_m,
                intrinsics_3x3=K,
                camera_position_m=getattr(frame, "camera_position_m"),
                camera_quaternion_wxyz=getattr(frame, "camera_quaternion_wxyz"),
                distortion_coeffs=dist,
                already_rectified=already_rect,
                camera_convention=str(getattr(frame, "camera_convention", "opencv")),
                mount=mount,
                min_depth_m=min_d,
                max_depth_m=max_d,
                valid_mask=vm,
                exclude_mask=em,
                robot_surface_masks=getattr(frame, "robot_surface_masks", None),
                observation_id=obs_id,
                sensor_clock_id=clk_id,
                observation_ns=obs_ns,
                pose_source=pose_src,
                far_plane_is_free_space=fp_free,
            )
        raise TypeError(f"Cannot convert {type(frame).__name__} to CalibratedRGBDFrame")

    def with_robot_depth_reference(self, reference: CalibratedRGBDFrame, *, robot_id: str, effector_id: str) -> CalibratedRGBDFrame:
        """Exclude same-ray returns matching the robot's calibrated mesh projection.

        The reference must represent the same exposure; use NaN outside visible
        robot surfaces. Mismatched calibration or time preserves the measured frame.
        Excluded returns carry no free-space evidence behind the robot.
        """
        if not robot_id.strip() or not effector_id.strip():
            raise ValueError("robot and effector identifiers must be nonempty")
        if (not self.observation_id or not self.sensor_clock_id or self.observation_ns is None
                or self.camera_id != reference.camera_id or self.observation_id != reference.observation_id
                or self.observation_ns != reference.observation_ns or self.sensor_clock_id != reference.sensor_clock_id
                or self.pose_source != "calibrated_known" or reference.pose_source != "calibrated_known"
                or self.depth_m.shape != reference.depth_m.shape or self.already_rectified != reference.already_rectified
                or self.distortion_coeffs != reference.distortion_coeffs
                or not np.array_equal(self.intrinsics_3x3, reference.intrinsics_3x3)
                or not np.array_equal(self.world_from_camera_4x4, reference.world_from_camera_4x4)):
            return self
        # Attribution only within floating-point depth quantization. A foreground
        # return in front of the CAD stays occupied even when both project to one pixel.
        measured = self.depth_m.astype(np.float64, copy=False)
        expected = reference.depth_m.astype(np.float64, copy=False)
        valid = self.effective_valid_mask() & reference.effective_valid_mask()
        agreement = np.zeros(valid.shape, dtype=bool)
        tolerance = 4 * np.finfo(np.float32).eps * np.maximum(np.abs(expected[valid]), np.abs(measured[valid]))
        agreement[valid] = np.abs(measured[valid] - expected[valid]) <= tolerance
        if not np.any(agreement):
            return self
        masks = dict(self.robot_surface_masks or {})
        masks[(robot_id, effector_id)] = agreement
        return replace(self, robot_surface_masks=masks)

    def rectified(self) -> CalibratedRGBDFrame:
        """Return a pinhole-rectified frame using the calibration-signature-cached remap table (no-op if undistorted)."""
        if self.already_rectified or not has_nonzero_distortion(self.distortion_coeffs):
            return self
        rgb_r, dep_r, vm_r, em_r, K_r, did_rect = undistort_rgbd_frame(
            self.rgb_u8,
            self.depth_m,
            self.intrinsics_3x3,
            self.distortion_coeffs,
            valid_mask=self.valid_mask,
            exclude_mask=self.exclude_mask,
        )
        if not did_rect:
            return self
        return CalibratedRGBDFrame(
            camera_id=self.camera_id,
            rgb_u8=rgb_r,
            depth_m=dep_r,
            intrinsics_3x3=K_r,
            world_from_camera_4x4=self.world_from_camera_4x4,
            distortion_coeffs=(),
            already_rectified=True,
            camera_convention="opencv",
            mount=self.mount,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
            valid_mask=vm_r,
            exclude_mask=em_r,
            observation_id=self.observation_id,
            sensor_clock_id=self.sensor_clock_id,
            observation_ns=self.observation_ns,
            fovy_deg=self.fovy_deg,
            aspect=self.aspect,
            pose_source=self.pose_source,
            far_plane_is_free_space=self.far_plane_is_free_space,
        )

    @property
    def height(self) -> int:
        return int(self.depth_m.shape[0])

    @property
    def width(self) -> int:
        return int(self.depth_m.shape[1])

    @property
    def camera_role(self) -> str:
        return self.mount

    @property
    def world_from_optical_4x4(self) -> np.ndarray:
        return self.world_from_camera_4x4

    @property
    def camera_position_m(self) -> tuple[float, float, float]:
        t = self.world_from_camera_4x4[:3, 3]
        return (float(t[0]), float(t[1]), float(t[2]))

    @property
    def camera_quaternion_wxyz(self) -> tuple[float, float, float, float]:
        qx, qy, qz, qw = _ScipyRotation.from_matrix(self.world_from_camera_4x4[:3, :3]).as_quat()
        return (float(qw), float(qx), float(qy), float(qz))

    @property
    def calibration_signature(self) -> str:
        payload = np.concatenate(
            [
                np.asarray([self.width, self.height], dtype=np.float64),
                self.intrinsics_3x3.ravel(),
                self.world_from_camera_4x4[:3, :].ravel(),
                np.asarray(self.distortion_coeffs, dtype=np.float64),
            ]
        )
        return hashlib.sha256(payload.tobytes()).hexdigest()

    def effective_valid_mask(self) -> np.ndarray:
        d = self.depth_m
        valid = np.isfinite(d) & (d >= self.min_depth_m) & (d <= self.max_depth_m)
        if self.valid_mask is not None:
            valid &= self.valid_mask
        if self.exclude_mask is not None:
            valid &= ~self.exclude_mask
        return valid

    def project_world_points(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        R = self.world_from_camera_4x4[:3, :3]
        t = self.world_from_camera_4x4[:3, 3]
        pts_c = (pts - t[None, :]) @ R
        z = pts_c[:, 2]
        safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
        fx, fy = float(self.intrinsics_3x3[0, 0]), float(self.intrinsics_3x3[1, 1])
        cx, cy = float(self.intrinsics_3x3[0, 2]), float(self.intrinsics_3x3[1, 2])
        u = pts_c[:, 0] * fx / safe_z + cx
        v = pts_c[:, 1] * fy / safe_z + cy
        return u, v, z

    def project_world_to_pixel(self, world_xyz: Sequence[float]) -> tuple[float, float, float] | None:
        u, v, z = self.project_world_points(np.asarray(world_xyz, dtype=np.float64).reshape(1, 3))
        zf = float(z[0])
        if not math.isfinite(zf) or zf <= 1e-6:
            return None
        return (float(u[0]), float(v[0]), zf)

    def sample_depth_patch(
        self,
        u: float,
        v: float,
        *,
        patch_radius_px: int = 2,
        min_valid_fraction: float = 0.5,
    ) -> dict[str, Any]:
        """Sample a rectified ``(2r+1)x(2r+1)`` calibrated depth patch and backproject its median surface."""
        if not (math.isfinite(float(u)) and math.isfinite(float(v))):
            return {"valid": False, "reason": "non_finite_pixel"}
        r = max(0, int(patch_radius_px))
        h, w = self.height, self.width
        uf, vf = float(u), float(v)
        if not (0.0 <= uf < float(w) and 0.0 <= vf < float(h)):
            return {"valid": False, "reason": "pixel_out_of_bounds", "rectified_uv": [round(uf, 3), round(vf, 3)]}
        u0 = min(w - 1, max(0, int(math.floor(uf + 0.5))))
        v0 = min(h - 1, max(0, int(math.floor(vf + 0.5))))

        v_lo, v_hi = max(0, v0 - r), min(h, v0 + r + 1)
        u_lo, u_hi = max(0, u0 - r), min(w, u0 + r + 1)
        patch_d = np.asarray(self.depth_m[v_lo:v_hi, u_lo:u_hi], dtype=np.float64)
        valid = np.isfinite(patch_d) & (patch_d >= self.min_depth_m) & (patch_d <= self.max_depth_m)
        if self.valid_mask is not None:
            valid &= self.valid_mask[v_lo:v_hi, u_lo:u_hi]
        if self.exclude_mask is not None:
            valid &= ~self.exclude_mask[v_lo:v_hi, u_lo:u_hi]

        total = int(patch_d.size)
        n_val = int(np.sum(valid))
        frac = (float(n_val) / float(total)) if total > 0 else 0.0
        if n_val == 0 or frac < float(min_valid_fraction):
            return {
                "valid": False,
                "reason": "insufficient_valid_depth_samples",
                "rectified_uv": [round(float(u), 3), round(float(v), 3)],
                "patch_center_uv": [u0, v0],
                "patch_hw": [2 * r + 1, 2 * r + 1],
                "valid_samples": n_val,
                "total_samples": total,
                "valid_fraction": round(frac, 4),
            }

        vv, uu = np.nonzero(valid)
        zs = patch_d[vv, uu]
        us_abs = (uu + u_lo).astype(np.float64)
        vs_abs = (vv + v_lo).astype(np.float64)
        fx, fy = float(self.intrinsics_3x3[0, 0]), float(self.intrinsics_3x3[1, 1])
        cx, cy = float(self.intrinsics_3x3[0, 2]), float(self.intrinsics_3x3[1, 2])
        pts_c = np.column_stack([(us_abs - cx) * zs / fx, (vs_abs - cy) * zs / fy, zs])
        R = self.world_from_camera_4x4[:3, :3]
        t = self.world_from_camera_4x4[:3, 3]
        pts_w = pts_c @ R.T + t[None, :]

        q25, med_d, q75 = (float(x) for x in np.percentile(zs, [25, 50, 75]))
        surf_med = np.median(pts_w, axis=0)
        return {
            "valid": True,
            "camera_id": self.camera_id,
            "rectified_uv": [round(float(u), 3), round(float(v), 3)],
            "patch_center_uv": [u0, v0],
            "patch_hw": [2 * r + 1, 2 * r + 1],
            "valid_samples": n_val,
            "total_samples": total,
            "valid_fraction": round(frac, 4),
            "measured_depth_m": round(med_d, 6),
            "depth_iqr_m": round(q75 - q25, 6),
            "surface_xyz_m": [round(float(c), 6) for c in surf_med.tolist()],
        }


def _sample_jaw_span_foreground(
    frame: CalibratedRGBDFrame,
    tc_arr: np.ndarray,
    u_r: float,
    v_r: float,
    exp_d: float,
    *,
    patch_radius_px: int,
    surface_tol_m: float,
    jaw_span_m: float,
    jaw_axis_u: np.ndarray | None,
    min_foreground_pixels: int,
) -> dict[str, Any]:
    """Scan the 3D metric jaw aperture around ``tc_arr`` for thin handles or hollow rims."""
    half_span = max(0.004, 0.5 * float(jaw_span_m))
    fx = float(frame.intrinsics_3x3[0, 0])
    fy = float(frame.intrinsics_3x3[1, 1])
    cx = float(frame.intrinsics_3x3[0, 2])
    cy = float(frame.intrinsics_3x3[1, 2])
    r_u = max(int(patch_radius_px), min(48, int(math.ceil(fx * half_span / max(exp_d, 1e-3))) + 2))
    r_v = max(int(patch_radius_px), min(48, int(math.ceil(fy * half_span / max(exp_d, 1e-3))) + 2))
    h, w = frame.height, frame.width
    u0 = min(w - 1, max(0, int(math.floor(float(u_r) + 0.5))))
    v0 = min(h - 1, max(0, int(math.floor(float(v_r) + 0.5))))
    v_lo, v_hi = max(0, v0 - r_v), min(h, v0 + r_v + 1)
    u_lo, u_hi = max(0, u0 - r_u), min(w, u0 + r_u + 1)
    if v_hi <= v_lo or u_hi <= u_lo:
        return {"occupied": False, "hit_pixels": 0}

    patch_d = np.asarray(frame.depth_m[v_lo:v_hi, u_lo:u_hi], dtype=np.float64)
    valid = np.isfinite(patch_d) & (patch_d >= frame.min_depth_m) & (patch_d <= frame.max_depth_m)
    if frame.valid_mask is not None:
        valid &= frame.valid_mask[v_lo:v_hi, u_lo:u_hi]
    if frame.exclude_mask is not None:
        valid &= ~frame.exclude_mask[v_lo:v_hi, u_lo:u_hi]
    if not np.any(valid):
        return {"occupied": False, "hit_pixels": 0}

    # Pre-filter depth band around expected depth before 3D backprojection
    d_band = max(float(surface_tol_m), half_span + 0.008)
    band = valid & (patch_d >= max(frame.min_depth_m, exp_d - d_band)) & (patch_d <= min(frame.max_depth_m, exp_d + d_band))
    vv, uu = np.nonzero(band)
    if len(vv) < int(min_foreground_pixels):
        return {"occupied": False, "hit_pixels": int(len(vv))}

    zs = patch_d[vv, uu]
    us_abs = (uu + u_lo).astype(np.float64)
    vs_abs = (vv + v_lo).astype(np.float64)
    pts_c = np.column_stack([(us_abs - cx) * zs / fx, (vs_abs - cy) * zs / fy, zs])
    R = frame.world_from_camera_4x4[:3, :3]
    t = frame.world_from_camera_4x4[:3, 3]
    pts_w = pts_c @ R.T + t[None, :]

    rel = pts_w - tc_arr[None, :]
    if jaw_axis_u is not None:
        along = rel @ jaw_axis_u
        perp_d = np.linalg.norm(rel - along[:, None] * jaw_axis_u[None, :], axis=1)
        transverse_tol = max(0.004, float(surface_tol_m))
        in_ap = (np.abs(along) <= half_span) & (perp_d <= transverse_tol)
    else:
        in_ap = np.linalg.norm(rel, axis=1) <= max(half_span, float(surface_tol_m))

    n_hits = int(np.sum(in_ap))
    if n_hits < int(min_foreground_pixels):
        return {"occupied": False, "hit_pixels": n_hits}

    hit_zs = zs[in_ap]
    hit_pts = pts_w[in_ap]
    q25, med_d, q75 = (float(x) for x in np.percentile(hit_zs, [25, 50, 75]))
    surf_med = np.median(hit_pts, axis=0)
    total = int(patch_d.size)
    val_frac = float(np.sum(valid)) / float(max(1, total))
    return {
        "occupied": True,
        "hit_pixels": n_hits,
        "measured_depth_m": round(med_d, 6),
        "depth_iqr_m": round(q75 - q25, 6),
        "surface_xyz_m": [round(float(c), 6) for c in surf_med.tolist()],
        "patch_center_uv": [u0, v0],
        "patch_hw": [int(v_hi - v_lo), int(u_hi - u_lo)],
        "valid_fraction": round(val_frac, 4),
    }


def assess_tool_tip_depth_clearance(
    tool_center_xyz_m: Sequence[float],
    frames: Sequence[CalibratedRGBDFrame],
    *,
    cursor: Mapping[str, Any] | None = None,
    patch_radius_px: int = 2,
    surface_tol_m: float = 0.030,
    free_gap_threshold_m: float = 0.035,
    occluder_tol_m: float = 0.025,
    min_valid_fraction: float = 0.5,
    prefer_camera_roles: Sequence[str] = ("tool_facing", "wrist"),
    foreground_occupancy_mode: str = "center_median",
    jaw_span_m: float | None = None,
    jaw_axis_world: Sequence[float] | None = None,
    min_foreground_pixels: int = 3,
    evidence_source: str = "sensor",
) -> dict[str, Any]:
    """Task-neutral calibrated local depth-patch clearance check at a 3D tool-tip point.

    Strictly distinguishes ``observed_free`` (measured depth strictly behind tool tip),
    ``occupied`` (measured surface within ``surface_tol_m`` of tool tip), ``occluded_unknown``
    (foreground occluder strictly in front of tool tip or unobserved/masked), ``marginal_free``,
    and ``multi_view_conflict``. Never fabricates unobserved free space or surface occupancy.

    When ``foreground_occupancy_mode="any_span"`` (or ``jaw_span_m`` is supplied), scans the
    3D metric jaw aperture around ``tool_center_xyz_m`` so thin handles and hollow rims whose
    center ray passes through an open loop still report ``occupied`` honestly while real
    empty-air misses still report ``observed_free``.
    """
    tc_arr = np.asarray(tool_center_xyz_m, dtype=np.float64).reshape(3)
    if not np.isfinite(tc_arr).all():
        raise ValueError("tool_center_xyz_m must contain 3 finite coordinates")
    tc = (float(tc_arr[0]), float(tc_arr[1]), float(tc_arr[2]))
    preferred = tuple(str(r) for r in prefer_camera_roles)
    occ_mode = str(foreground_occupancy_mode or "center_median").strip().lower()
    if occ_mode not in ("center_median", "any_span"):
        raise ValueError(
            f"foreground_occupancy_mode must be 'center_median' or 'any_span', got {foreground_occupancy_mode!r}"
        )
    has_explicit_span = jaw_span_m is not None and float(jaw_span_m) > 0.0
    use_any_span = (occ_mode == "any_span") or has_explicit_span
    eff_mode = "any_span" if use_any_span else "center_median"
    eff_jaw_span_m = float(jaw_span_m) if has_explicit_span else (0.030 if use_any_span else None)
    min_fg_px = max(1, int(min_foreground_pixels))
    jaw_axis_u: np.ndarray | None = None
    if jaw_axis_world is not None:
        ja = np.asarray(jaw_axis_world, dtype=np.float64).reshape(3)
        ja_n = float(np.linalg.norm(ja))
        if not np.isfinite(ja).all() or ja_n <= 1e-6:
            raise ValueError("jaw_axis_world must be a finite non-zero 3D vector")
        jaw_axis_u = ja / ja_n

    per_view: dict[str, dict[str, Any]] = {}
    unobstructed: list[tuple[int, str, dict[str, Any]]] = []
    occluded_cams: list[str] = []
    out_of_view_cams: list[str] = []

    for raw_frame in frames:
        frame = CalibratedRGBDFrame.from_any(raw_frame).rectified()
        proj = frame.project_world_to_pixel(tc)
        if proj is None or not (0.0 <= proj[0] < float(frame.width) and 0.0 <= proj[1] < float(frame.height)):
            out_of_view_cams.append(frame.camera_id)
            per_view[frame.camera_id] = {
                "camera_id": frame.camera_id,
                "camera_role": frame.camera_role,
                "state": "out_of_view",
                "in_front": proj is not None,
                "in_bounds": False,
                "expected_depth_m": round(proj[2], 6) if proj is not None else None,
                "rectified_uv": [round(proj[0], 3), round(proj[1], 3)] if proj is not None else None,
            }
            continue

        u_r, v_r, exp_d = proj
        sample = frame.sample_depth_patch(u_r, v_r, patch_radius_px=patch_radius_px, min_valid_fraction=min_valid_fraction)
        span_hit: dict[str, Any] | None = None
        if use_any_span and eff_jaw_span_m is not None:
            span_hit = _sample_jaw_span_foreground(
                frame,
                tc_arr,
                u_r,
                v_r,
                exp_d,
                patch_radius_px=patch_radius_px,
                surface_tol_m=surface_tol_m,
                jaw_span_m=eff_jaw_span_m,
                jaw_axis_u=jaw_axis_u,
                min_foreground_pixels=min_fg_px,
            )

        if span_hit is not None and span_hit["occupied"]:
            meas_d = float(span_hit["measured_depth_m"])
            ray_gap = meas_d - exp_d
            surf = span_hit["surface_xyz_m"]
            c_minus_s = (tc[0] - float(surf[0]), tc[1] - float(surf[1]), tc[2] - float(surf[2]))
            euclid = math.sqrt(c_minus_s[0] ** 2 + c_minus_s[1] ** 2 + c_minus_s[2] ** 2)
            entry = {
                "camera_id": frame.camera_id,
                "camera_role": frame.camera_role,
                "state": "occupied",
                "rectified_uv": [round(float(u_r), 3), round(float(v_r), 3)],
                "patch_center_uv": span_hit["patch_center_uv"],
                "patch_hw": span_hit["patch_hw"],
                "valid_fraction": span_hit["valid_fraction"],
                "expected_depth_m": round(exp_d, 6),
                "measured_depth_m": round(meas_d, 6),
                "ray_gap_m": round(ray_gap, 6),
                "depth_iqr_m": span_hit["depth_iqr_m"],
                "surface_xyz_m": surf,
                "center_minus_surface_m": [round(v, 6) for v in c_minus_s],
                "delta_to_surface_m": [round(-v, 6) for v in c_minus_s],
                "euclidean_gap_m": round(euclid, 6),
                "foreground_occupancy_mode": eff_mode,
                "aperture_hit_pixels": int(span_hit["hit_pixels"]),
                "jaw_span_m": round(float(eff_jaw_span_m), 5) if eff_jaw_span_m is not None else None,
            }
            per_view[frame.camera_id] = entry
            role_prio = 0 if frame.camera_role in preferred else 1
            unobstructed.append((role_prio, frame.camera_id, entry))
            continue

        if not sample["valid"]:
            per_view[frame.camera_id] = {
                "camera_id": frame.camera_id,
                "camera_role": frame.camera_role,
                "state": "occluded_unknown",
                "reason": sample["reason"],
                "expected_depth_m": round(exp_d, 6),
                "rectified_uv": sample.get("rectified_uv"),
                "valid_samples": sample.get("valid_samples", 0),
                "total_samples": sample.get("total_samples", 0),
                **({"foreground_occupancy_mode": eff_mode, "aperture_hit_pixels": int(span_hit["hit_pixels"])} if span_hit is not None else {}),
            }
            continue

        meas_d = float(sample["measured_depth_m"])
        ray_gap = meas_d - exp_d
        surf = sample["surface_xyz_m"]
        c_minus_s = (tc[0] - float(surf[0]), tc[1] - float(surf[1]), tc[2] - float(surf[2]))
        euclid = math.sqrt(c_minus_s[0] ** 2 + c_minus_s[1] ** 2 + c_minus_s[2] ** 2)

        if ray_gap > float(free_gap_threshold_m):
            v_state = "observed_free"
        elif ray_gap < -float(occluder_tol_m):
            v_state = "occluded_unknown"
        elif ray_gap <= float(surface_tol_m):
            v_state = "occupied"
        else:
            v_state = "marginal_free"

        entry = {
            "camera_id": frame.camera_id,
            "camera_role": frame.camera_role,
            "state": v_state,
            "rectified_uv": sample["rectified_uv"],
            "patch_center_uv": sample["patch_center_uv"],
            "patch_hw": sample["patch_hw"],
            "valid_fraction": sample["valid_fraction"],
            "expected_depth_m": round(exp_d, 6),
            "measured_depth_m": round(meas_d, 6),
            "ray_gap_m": round(ray_gap, 6),
            "depth_iqr_m": sample["depth_iqr_m"],
            "surface_xyz_m": surf,
            "center_minus_surface_m": [round(v, 6) for v in c_minus_s],
            "delta_to_surface_m": [round(-v, 6) for v in c_minus_s],
            "euclidean_gap_m": round(euclid, 6),
            "foreground_occupancy_mode": eff_mode,
            **({"aperture_hit_pixels": int(span_hit["hit_pixels"]), "jaw_span_m": round(float(eff_jaw_span_m), 5)} if span_hit is not None and eff_jaw_span_m is not None else {}),
        }
        per_view[frame.camera_id] = entry

        if v_state == "occluded_unknown":
            occluded_cams.append(frame.camera_id)
        else:
            role_prio = 0 if frame.camera_role in preferred else 1
            unobstructed.append((role_prio, frame.camera_id, entry))

    reposition_roles = ("wrist", "mobile", "hand", "eye_in_hand", "mobile_wrist", "tool_facing", "pan_tilt", "arm")
    can_reposition = any(
        str(getattr(f, "camera_role", None) or getattr(f, "mount", None) or "").strip().lower() in reposition_roles
        for f in frames
    )
    if unobstructed:
        unobstructed.sort(key=lambda item: (item[0], item[2]["expected_depth_m"], item[1]))
        _, primary_cam, primary = unobstructed[0]
        primary_state = str(primary["state"])
        states_seen = {str(ent["state"]) for _, _, ent in unobstructed}
        has_hard_conflict = ("observed_free" in states_seen and "occupied" in states_seen)
        overall_state = "multi_view_conflict" if has_hard_conflict else primary_state
        corroborating = [cid for _, cid, ent in unobstructed if ent["state"] == primary_state]
        conflicting = [cid for _, cid, ent in unobstructed if ent["state"] != primary_state]
        reason = (
            "conflicting_free_and_occupied_cameras"
            if has_hard_conflict
            else f"tool_tip_{overall_state}"
        )
        return {
            "contract_version": TOOL_TIP_CLEARANCE_CONTRACT_VERSION,
            "state": overall_state,
            "cursor": dict(cursor) if cursor is not None else None,
            "primary_camera": primary_cam,
            "primary_camera_role": primary["camera_role"],
            "tool_center_xyz_m": [round(v, 6) for v in tc],
            "ray_gap_m": primary["ray_gap_m"],
            "euclidean_gap_m": primary["euclidean_gap_m"],
            "surface_xyz_m": primary["surface_xyz_m"],
            "center_minus_surface_m": primary["center_minus_surface_m"],
            "delta_to_surface_m": primary["delta_to_surface_m"],
            "corroborating_cameras": corroborating,
            "conflicting_cameras": conflicting,
            "occluded_cameras": occluded_cams,
            "out_of_view_cameras": out_of_view_cams,
            "views": per_view,
            "foreground_occupancy_mode": eff_mode,
            "jaw_span_m": round(float(eff_jaw_span_m), 5) if eff_jaw_span_m is not None else None,
            "unknown_cause": None,
            "camera_repositioning_supported": can_reposition,
            "reason": reason,
            "evidence_source": str(evidence_source),
            "hardware_approval": False,
        }

    if not frames:
        unknown_cause = "no_observation"
    elif occluded_cams:
        unknown_cause = "foreground_occlusion"
    elif len(out_of_view_cams) >= len(frames):
        unknown_cause = "out_of_camera_fov"
    else:
        unknown_cause = "depth_dropout"
    reason = "foreground_occluded_in_all_views" if occluded_cams else "tool_tip_out_of_view_or_invalid_depth"
    return {
        "contract_version": TOOL_TIP_CLEARANCE_CONTRACT_VERSION,
        "state": "occluded_unknown",
        "cursor": dict(cursor) if cursor is not None else None,
        "primary_camera": None,
        "primary_camera_role": None,
        "tool_center_xyz_m": [round(v, 6) for v in tc],
        "ray_gap_m": None,
        "euclidean_gap_m": None,
        "surface_xyz_m": None,
        "center_minus_surface_m": None,
        "delta_to_surface_m": None,
        "corroborating_cameras": [],
        "conflicting_cameras": [],
        "occluded_cameras": occluded_cams,
        "out_of_view_cameras": out_of_view_cams,
        "views": per_view,
        "foreground_occupancy_mode": eff_mode,
        "jaw_span_m": round(float(eff_jaw_span_m), 5) if eff_jaw_span_m is not None else None,
        "unknown_cause": unknown_cause,
        "camera_repositioning_supported": can_reposition,
        "reason": reason,
        "evidence_source": str(evidence_source),
        "hardware_approval": False,
    }


def _assess_wrist_near_field_occupancy(
    frame: CalibratedRGBDFrame,
    tool_center_xyz_m: Sequence[float] | None = None,
    *,
    near_front_margin_m: float = 0.020,
    near_back_margin_m: float = 0.140,
    min_present_fraction: float = 0.18,
    max_empty_fraction: float = 0.10,
    empty_p10_margin_m: float = 0.120,
    sample_stride: int = 4,
) -> dict[str, Any]:
    """Task-neutral wrist-camera central-ROI near-field depth occupancy summary."""
    rect = frame.rectified()
    exp_d = 0.105
    if tool_center_xyz_m is not None:
        proj = rect.project_world_to_pixel(tool_center_xyz_m)
        if proj is not None and proj[2] > 0.02:
            exp_d = float(proj[2])
    lo_d = max(rect.min_depth_m, exp_d - float(near_front_margin_m))
    hi_d = exp_d + float(near_back_margin_m)
    st = max(1, int(sample_stride))
    v0, v1 = int(0.16 * rect.height), int(0.62 * rect.height)
    u0, u1 = int(0.18 * rect.width), int(0.82 * rect.width)
    roi_d = np.asarray(rect.depth_m[v0:v1:st, u0:u1:st], dtype=np.float64)
    val = np.isfinite(roi_d) & (roi_d >= rect.min_depth_m) & (roi_d <= rect.max_depth_m)
    if rect.valid_mask is not None:
        val &= rect.valid_mask[v0:v1:st, u0:u1:st]
    if rect.exclude_mask is not None:
        val &= ~rect.exclude_mask[v0:v1:st, u0:u1:st]
    depths = roi_d[val]
    valid_frac = float(len(depths)) / float(max(1, int(roi_d.size)))
    if len(depths) < 20 or valid_frac < 0.35:
        return {
            "valid": False,
            "state": "occluded_unknown",
            "reason": "insufficient_wrist_roi_depth",
            "samples": int(len(depths)),
            "valid_fraction": round(valid_frac, 4),
        }
    p10, p25, p50 = (float(x) for x in np.percentile(depths, [10, 25, 50]))
    near_frac = float(np.mean((depths >= lo_d) & (depths <= hi_d)))
    if near_frac >= float(min_present_fraction) and p10 <= exp_d + 0.080:
        w_state = "occupied"
    elif near_frac <= float(max_empty_fraction) and p10 >= exp_d + float(empty_p10_margin_m):
        w_state = "observed_free"
    else:
        w_state = "occluded_unknown"
    return {
        "valid": True,
        "camera_id": rect.camera_id,
        "state": w_state,
        "expected_tool_depth_m": round(exp_d, 5),
        "near_band_m": [round(lo_d, 4), round(hi_d, 4)],
        "near_fraction": round(near_frac, 4),
        "p10_m": round(p10, 4),
        "p25_m": round(p25, 4),
        "p50_m": round(p50, 4),
        "samples": int(len(depths)),
    }


def assess_lift_site_evacuation(
    reference_point_xyz_m: Sequence[float],
    before_frames: Mapping[str, CalibratedRGBDFrame],
    after_frames: Mapping[str, CalibratedRGBDFrame],
    *,
    before_cursor: Mapping[str, Any] | None = None,
    after_cursor: Mapping[str, Any] | None = None,
    fixed_camera_roles: Sequence[str] = ("fixed", "fixed_world", "head", "overhead", "static", "overview"),
    wrist_camera_id: str | None = None,
    tool_center_after_xyz_m: Sequence[float] | None = None,
    patch_radius_px: int = 2,
    evacuation_threshold_m: float = 0.025,
    stay_tolerance_m: float = 0.018,
    occlusion_threshold_m: float = 0.025,
    min_valid_fraction: float = 0.5,
    evidence_source: str = "sensor",
) -> dict[str, Any]:
    """Task-neutral post-lift in-place evacuation check comparing ``before`` vs ``after`` depth at a 3D site.

    Strictly distinguishes:
      - ``observed_free``: depth positively receded past the prior object locus (site vacated)
      - ``occupied``: measured surface remained in place within ``stay_tolerance_m``
      - ``occluded_unknown``: foreground arm/gripper/occluder moved in front of the site or depth invalid
      - ``multi_view_conflict``: one camera observes evacuation while another observes remaining surface
    """
    ref_arr = np.asarray(reference_point_xyz_m, dtype=np.float64).reshape(3)
    if not np.isfinite(ref_arr).all():
        raise ValueError("reference_point_xyz_m must contain 3 finite coordinates")
    ref_pt = (float(ref_arr[0]), float(ref_arr[1]), float(ref_arr[2]))

    allowed_roles = {str(r) for r in fixed_camera_roles} if fixed_camera_roles else None
    pre_fixed = {
        cid: CalibratedRGBDFrame.from_any(fr).rectified()
        for cid, fr in before_frames.items()
        if allowed_roles is None or str(getattr(fr, "camera_role", getattr(fr, "mount", "fixed_world"))) in allowed_roles
    }
    post_fixed = {
        cid: CalibratedRGBDFrame.from_any(fr).rectified()
        for cid, fr in after_frames.items()
        if allowed_roles is None or str(getattr(fr, "camera_role", getattr(fr, "mount", "fixed_world"))) in allowed_roles
    }
    shared_cams = sorted(set(pre_fixed) & set(post_fixed))

    per_cam: dict[str, dict[str, Any]] = {}
    evacuated_cams: list[str] = []
    remained_cams: list[str] = []
    occluded_cams: list[str] = []

    for cid in shared_cams:
        f_pre = pre_fixed[cid]
        f_post = post_fixed[cid]
        p_pre = f_pre.project_world_to_pixel(ref_pt)
        p_post = f_post.project_world_to_pixel(ref_pt)
        if (
            p_pre is None
            or p_post is None
            or not (0.0 <= p_pre[0] < float(f_pre.width) and 0.0 <= p_pre[1] < float(f_pre.height))
            or not (0.0 <= p_post[0] < float(f_post.width) and 0.0 <= p_post[1] < float(f_post.height))
        ):
            per_cam[cid] = {"state": "out_of_view"}
            continue
        s_pre = f_pre.sample_depth_patch(p_pre[0], p_pre[1], patch_radius_px=patch_radius_px, min_valid_fraction=min_valid_fraction)
        s_post = f_post.sample_depth_patch(p_post[0], p_post[1], patch_radius_px=patch_radius_px, min_valid_fraction=min_valid_fraction)
        if not (s_pre["valid"] and s_post["valid"]):
            per_cam[cid] = {
                "state": "occluded_unknown",
                "reason": "invalid_or_masked_depth",
                "pre_valid": bool(s_pre["valid"]),
                "post_valid": bool(s_post["valid"]),
            }
            occluded_cams.append(cid)
            continue

        d_pre = float(s_pre["measured_depth_m"])
        d_post = float(s_post["measured_depth_m"])
        gap_pre = d_pre - float(p_pre[2])
        gap_post = d_post - float(p_post[2])
        delta_d = gap_post - gap_pre
        if delta_d <= -float(occlusion_threshold_m):
            c_state = "occluded_unknown"
            occluded_cams.append(cid)
        elif delta_d >= float(evacuation_threshold_m) and gap_post > -float(stay_tolerance_m):
            c_state = "observed_free"
            evacuated_cams.append(cid)
        elif abs(delta_d) <= float(stay_tolerance_m) and gap_post <= float(stay_tolerance_m):
            c_state = "occupied"
            remained_cams.append(cid)
        else:
            c_state = "occluded_unknown"
            occluded_cams.append(cid)

        per_cam[cid] = {
            "state": c_state,
            "pre_depth_m": round(d_pre, 6),
            "post_depth_m": round(d_post, 6),
            "pre_gap_m": round(gap_pre, 6),
            "post_gap_m": round(gap_post, 6),
            "depth_change_m": round(delta_d, 6),
        }

    wrist_occ: dict[str, Any] | None = None
    if wrist_camera_id is not None and wrist_camera_id in after_frames:
        wrist_occ = _assess_wrist_near_field_occupancy(
            CalibratedRGBDFrame.from_any(after_frames[wrist_camera_id]),
            tool_center_xyz_m=tool_center_after_xyz_m,
        )

    if evacuated_cams and remained_cams:
        overall_state = "multi_view_conflict"
        reason = "conflicting_evacuated_and_occupied_cameras"
    elif evacuated_cams:
        overall_state = "observed_free"
        reason = "site_evacuation_verified_depth_receded"
    elif remained_cams:
        overall_state = "occupied"
        reason = "surface_remained_at_reference_site"
    elif occluded_cams:
        overall_state = "occluded_unknown"
        reason = "reference_site_occluded_or_ambiguous_after_lift"
    else:
        overall_state = "occluded_unknown"
        reason = "no_shared_calibrated_views_covering_reference_site"

    return {
        "contract_version": LIFT_EVACUATION_CONTRACT_VERSION,
        "state": overall_state,
        "before_cursor": dict(before_cursor) if before_cursor is not None else None,
        "after_cursor": dict(after_cursor) if after_cursor is not None else None,
        "reference_point_xyz_m": [round(v, 6) for v in ref_pt],
        "evacuated_cameras": evacuated_cams,
        "remained_cameras": remained_cams,
        "occluded_cameras": occluded_cams,
        "cameras": per_cam,
        "wrist_occupancy": wrist_occ,
        "reason": reason,
        "evidence_source": str(evidence_source),
        "hardware_approval": False,
    }
