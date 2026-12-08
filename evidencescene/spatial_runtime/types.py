"""Core runtime RGB-D frame inputs, plane/entity observation hints, and SE(3)/voxel helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

from evidencescene.primitives.calibrated_frame import (
    CalibratedRGBDFrame,
    has_nonzero_distortion,
    normalize_distortion_coeffs,
    undistort_rgbd_frame,
)
from evidencescene.surface.object_surface_fusion import _pack_3d_keys


@dataclass(frozen=True)
class RGBDFrameInput:
    """Backward-compatible calibrated RGB-D camera frame input (converged with ``CalibratedRGBDFrame``)."""

    camera_id: str
    rgb_u8: np.ndarray  # HxWx3 uint8
    depth_m: np.ndarray  # HxW float64/float32 metric depth
    intrinsics_3x3: np.ndarray  # 3x3 pinhole K
    world_from_camera_4x4: np.ndarray  # 4x4 SE(3) (OpenCV pinhole +Z forward, +Y down)
    mount: str = "fixed_world"
    fovy_deg: float = 60.0
    aspect: float = 1.7778
    valid_mask: np.ndarray | None = None
    exclude_mask: np.ndarray | None = None
    pose_source: str = "calibrated_known"  # "calibrated_known" | "noisy_odometry" | "unknown"
    distortion_coeffs: tuple[float, ...] | Sequence[float] | None = None
    already_rectified: bool = False
    far_plane_is_free_space: bool = False

    def to_calibrated_frame(self) -> CalibratedRGBDFrame:
        return CalibratedRGBDFrame(
            camera_id=self.camera_id,
            rgb_u8=self.rgb_u8,
            depth_m=self.depth_m,
            intrinsics_3x3=self.intrinsics_3x3,
            world_from_camera_4x4=self.world_from_camera_4x4,
            distortion_coeffs=normalize_distortion_coeffs(self.distortion_coeffs),
            already_rectified=self.already_rectified,
            camera_convention="opencv",
            mount=self.mount,
            valid_mask=self.valid_mask,
            exclude_mask=self.exclude_mask,
            fovy_deg=self.fovy_deg,
            aspect=self.aspect,
            pose_source=self.pose_source,
            far_plane_is_free_space=bool(self.far_plane_is_free_space),
        )

    @classmethod
    def from_calibrated_frame(cls, frame: Any) -> RGBDFrameInput:
        cf = CalibratedRGBDFrame.from_any(frame).rectified()
        rgb = cf.rgb_u8 if cf.rgb_u8 is not None else np.zeros((cf.height, cf.width, 3), dtype=np.uint8)
        return cls(
            camera_id=cf.camera_id,
            rgb_u8=rgb,
            depth_m=cf.depth_m,
            intrinsics_3x3=cf.intrinsics_3x3,
            world_from_camera_4x4=cf.world_from_optical_4x4,
            mount=cf.mount,
            fovy_deg=cf.fovy_deg,
            aspect=cf.aspect,
            valid_mask=cf.valid_mask,
            exclude_mask=cf.exclude_mask,
            pose_source=cf.pose_source,
            distortion_coeffs=(),
            already_rectified=True,
            far_plane_is_free_space=bool(cf.far_plane_is_free_space),
        )



def _coerce_rectified_frame(fr: Any) -> RGBDFrameInput:
    """Normalize any calibrated camera frame contract and rectify distortion ONCE via cached remap."""
    if isinstance(fr, RGBDFrameInput):
        if fr.already_rectified or not has_nonzero_distortion(fr.distortion_coeffs):
            return fr
        rgb_r, dep_r, vm_r, em_r, K_r, did_rect = undistort_rgbd_frame(
            fr.rgb_u8,
            fr.depth_m,
            fr.intrinsics_3x3,
            fr.distortion_coeffs,
            valid_mask=fr.valid_mask,
            exclude_mask=fr.exclude_mask,
        )
        if not did_rect or rgb_r is None:
            return fr
        return RGBDFrameInput(
            camera_id=fr.camera_id,
            rgb_u8=rgb_r,
            depth_m=dep_r,
            intrinsics_3x3=K_r,
            world_from_camera_4x4=fr.world_from_camera_4x4,
            mount=fr.mount,
            fovy_deg=fr.fovy_deg,
            aspect=fr.aspect,
            valid_mask=vm_r,
            exclude_mask=em_r,
            pose_source=fr.pose_source,
            distortion_coeffs=(),
            already_rectified=True,
            far_plane_is_free_space=bool(fr.far_plane_is_free_space),
        )
    return RGBDFrameInput.from_calibrated_frame(fr)



@dataclass(frozen=True)
class PlaneHint:
    """Optional measured/calibrated support-plane prior in the scene frame.

    Plane equation is ``n . p + offset_m = 0``. For a horizontal support plane at height
    ``z = height_z_m`` with upward normal ``(0, 0, 1)``, supply ``height_z_m=z`` directly
    and ``offset_m`` is computed automatically as ``-height_z_m``.
    """

    owner_id: str = "tabletop"
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    offset_m: float = 0.0  # n . p + offset_m = 0
    rmse_m: float = 0.002
    height_z_m: float | None = None

    def __post_init__(self) -> None:
        n = (float(self.normal[0]), float(self.normal[1]), float(self.normal[2]))
        object.__setattr__(self, "normal", n)
        if self.height_z_m is not None:
            hz = float(self.height_z_m)
            if not math.isfinite(hz):
                raise ValueError("PlaneHint.height_z_m must be finite")
            object.__setattr__(self, "height_z_m", hz)
            # For n = (nx, ny, nz) passing through (0, 0, height_z_m): nz * height_z_m + offset_m = 0
            nz = n[2] if abs(n[2]) > 1e-9 else 1.0
            object.__setattr__(self, "offset_m", -nz * hz)
        else:
            off = float(self.offset_m)
            object.__setattr__(self, "offset_m", off)
            if abs(n[0]) < 1e-9 and abs(n[1]) < 1e-9 and abs(n[2]) > 1e-9:
                object.__setattr__(self, "height_z_m", -off / n[2])

    @classmethod
    def horizontal(cls, height_z_m: float, *, owner_id: str = "tabletop", rmse_m: float = 0.002) -> PlaneHint:
        """Construct a horizontal Z-up support plane at ``z = height_z_m`` without manual sign negation."""
        return cls(owner_id=owner_id, normal=(0.0, 0.0, 1.0), height_z_m=float(height_z_m), rmse_m=float(rmse_m))



@dataclass(frozen=True)
class EntityObservationHint:
    """Optional tracked entity pose/extent cue supplied by an upstream tracker or simulator."""

    entity_id: str
    scene_from_entity_4x4: np.ndarray
    shape_class: str = "box"  # "cylinder" | "box" | "general"
    crop_radius_xy_m: float = 0.055
    crop_half_z_m: float = 0.065
    source_id: str = "rgbd-multi-camera"



def _normalize_se3(mat: Any) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    if not np.isfinite(arr).all():
        raise ValueError("SE(3) transform matrix must contain only finite values")
    out = np.eye(4, dtype=np.float64)
    r_in = arr[:3, :3]
    if float(np.max(np.abs(r_in.T @ r_in - np.eye(3)))) < 1e-5 and float(np.linalg.det(r_in)) > 0.0:
        rot = r_in
    else:
        u, _, vt = np.linalg.svd(r_in)
        rot = u @ vt
        if np.linalg.det(rot) < 0:
            u[:, -1] *= -1.0
            rot = u @ vt
    out[:3, :3] = rot
    out[:3, 3] = arr[:3, 3]
    return out



def _estimate_dominant_horizontal_plane_z(pts: np.ndarray) -> float | None:
    """Estimate dominant horizontal support plane height from observed 3D points (1cm bin)."""
    if len(pts) < 20:
        return None
    z = pts[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    if not (math.isfinite(z_min) and math.isfinite(z_max)):
        return None
    if z_max - z_min < 0.005:
        return float(np.median(z))
    bins = max(4, min(200, int(math.ceil((z_max - z_min) / 0.01))))
    hist, edges = np.histogram(z, bins=bins)
    peak = int(np.argmax(hist))
    lo, hi = float(edges[peak]) - 0.008, float(edges[peak + 1]) + 0.008
    inliers = z[(z >= lo) & (z <= hi)]
    return float(np.median(inliers)) if len(inliers) >= 20 else float(np.median(z))



def _voxel_colors_and_visibility(cam_world_points, vkeys, inv_voxel):
    # Group raw pixels and published voxels in one compact index. Keep each
    # camera's original pixel-order summation and count-weighted RGB mean.
    total_surfels = len(vkeys)
    surfel_rgb_arr = np.empty((total_surfels, 3), dtype=float)
    visible_voxels = {}
    if total_surfels:
        keys = [np.floor(points * inv_voxel).astype(np.int64)
                for _, points, _, _ in cam_world_points]
        all_keys = np.concatenate([vkeys, *keys])
        packed, _ = _pack_3d_keys(all_keys)
        if packed is None:
            _, inverse = np.unique(all_keys, axis=0, return_inverse=True)
        else:
            _, inverse = np.unique(packed, return_inverse=True)
        inverse = inverse.reshape(-1)
        published = inverse[:total_surfels]
        size = int(inverse.max()) + 1
        sums = np.zeros((total_surfels, 3))
        counts = np.zeros(total_surfels, dtype=np.int64)
        offset = total_surfels
        for camera_id, _, colors, _ in cam_world_points:
            slots = inverse[offset:offset + len(colors)]
            offset += len(colors)
            weights = np.bincount(slots, minlength=size)[published]
            counts += weights
            visible_voxels[camera_id] = weights > 0
            for channel in range(3):
                channel_sum = np.bincount(slots, weights=colors[:, channel] / 255., minlength=size)
                sums[:, channel] += channel_sum[published]
        surfel_rgb_arr[:] = [0.35, 0.55, 0.72]
        np.divide(sums, counts[:, None], out=surfel_rgb_arr, where=counts[:, None] > 0)
    return surfel_rgb_arr, visible_voxels



def _rgbd_buffer_sample_sig(
    rgb_u8: np.ndarray,
    depth_f32: np.ndarray,
    valid_mask: np.ndarray | None,
    exclude_mask: np.ndarray | None,
) -> tuple[Any, ...]:
    """Sub-10us coarse content signature for deduplicating repeated RGB-D observations."""
    h, w = int(depth_f32.shape[0]), int(depth_f32.shape[1])
    st = max(1, min(32, max(h, w) // 16))
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(np.ascontiguousarray(rgb_u8[::st, ::st]).data)
    hasher.update(np.ascontiguousarray(depth_f32[::st, ::st]).data)
    if valid_mask is not None:
        hasher.update(b"V1")
        hasher.update(np.ascontiguousarray(valid_mask[::st, ::st], dtype=np.bool_).data)
    else:
        hasher.update(b"V0")
    if exclude_mask is not None:
        hasher.update(b"E1")
        hasher.update(np.ascontiguousarray(exclude_mask[::st, ::st], dtype=np.bool_).data)
    else:
        hasher.update(b"E0")
    return (h, w, str(depth_f32.dtype), valid_mask is not None, exclude_mask is not None, hasher.digest())

