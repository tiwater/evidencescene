"""Unified 3D Volumetric Entity Graph & automatic ``pre -> post`` SceneStateDiff.

Implements EvidenceScene v4 Pillar 1:
- Dual-mode multi-view RGB-D fusion:
  1. Mask-assisted mode (consumes optional external 2D masks/boxes from SAM3/GDINO
     without ever calling a VLM inside EvidenceScene);
  2. Mask-free pure RGB-D mode (fast bounded 3D voxel connected-component clustering
     with concave-container interior-object splitting).
- Persistent per-entity ``ObjectState3D`` (3D OBB, principal axis, vertical height
  distribution, Lab appearance signature, ``supported_by`` / ``contained_in`` /
  ``adjacent_contact`` relation edges, and explicit epistemic visibility).
- Automatic ``compute_scene_delta(before_state, after_state)`` with mandatory
  calibrated depth-ray occlusion honesty: occluded, masked, or out-of-FOV entities
  MUST report ``delta_class="occluded_unknown"`` and are NEVER falsely classified
  as ``"disappeared_observed_free"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
import time
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage

VOLUMETRIC_RELATIONS = frozenset({"supported_by", "contained_in", "adjacent_contact"})

ENTITY_VISIBILITY_STATES = frozenset(
    {
        "verified",
        "partial",
        "occluded",
        "out_of_fov",
        "held",
        "unknown",
    }
)

DELTA_CLASSES = frozenset(
    {
        "stationary",
        "translated",
        "rotated",
        "translated_and_rotated",
        "lifted",
        "placed_on",
        "placed_in",
        "removed_from",
        "appeared",
        "disappeared_observed_free",
        "occluded_unknown",
        "unknown",
    }
)


def _cursor_to_dict(cursor: Any) -> dict[str, Any] | None:
    if cursor is None:
        return None
    if isinstance(cursor, Mapping):
        return {
            "scene_id": str(cursor["scene_id"]),
            "epoch": int(cursor["epoch"]),
            "revision": int(cursor["revision"]),
        }
    return {
        "scene_id": str(cursor.scene_id),
        "epoch": int(cursor.epoch),
        "revision": int(cursor.revision),
    }


def _fast_quantiles_1d(vals: np.ndarray, probs: Sequence[float]) -> tuple[float, ...]:
    """Fast 1D linear-interpolated quantiles matching ``np.percentile`` without dispatch overhead."""
    arr = np.sort(np.asarray(vals, dtype=np.float64).reshape(-1))
    n = len(arr)
    if n == 0:
        return tuple(0.0 for _ in probs)
    if n == 1:
        v0 = float(arr[0])
        return tuple(v0 for _ in probs)
    last = n - 1
    out: list[float] = []
    for p in probs:
        pos = float(p) * last
        lo = int(pos)
        if lo >= last:
            out.append(float(arr[last]))
        elif lo <= 0 and pos <= 0.0:
            out.append(float(arr[0]))
        else:
            frac = pos - lo
            out.append(float(arr[lo] + frac * (arr[lo + 1] - arr[lo])))
    return tuple(out)


def _fast_lab_signature(rgb_u8: np.ndarray, *, max_samples: int = 256, bins: int = 8) -> tuple[tuple[float, float, float], tuple[float, ...]]:
    """Fast vectorized Lab mean + normalized 3x8 histogram using OpenCV C++ kernels."""
    arr = np.asarray(rgb_u8)
    if arr.size == 0:
        return (0.0, 128.0, 128.0), tuple(0.0 for _ in range(3 * bins))
    flat = arr.reshape(-1, 3)
    if len(flat) > max_samples:
        step = max(1, len(flat) // max_samples)
        flat = flat[::step][:max_samples]
    flat_u8 = np.ascontiguousarray(flat, dtype=np.uint8).reshape(1, -1, 3)
    lab_u8 = cv2.cvtColor(flat_u8, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    mean_arr = lab_u8.mean(axis=0, dtype=np.float64)
    mean_lab = (float(mean_arr[0]), float(mean_arr[1]), float(mean_arr[2]))
    inv_n = 1.0 / float(len(lab_u8))
    vec = np.empty(3 * bins, dtype=np.float64)
    if bins == 8:
        for ch in range(3):
            cnt = np.bincount(lab_u8[:, ch] >> 5, minlength=8)
            vec[ch * 8 : (ch + 1) * 8] = cnt * inv_n
    else:
        for ch in range(3):
            idx = (lab_u8[:, ch].astype(np.int32) * bins) >> 8
            cnt = np.bincount(idx, minlength=bins)
            vec[ch * bins : (ch + 1) * bins] = cnt[:bins] * inv_n
    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return mean_lab, tuple(float(x) for x in vec)


def _lab_similarity(
    mean_a: tuple[float, float, float],
    hist_a: tuple[float, ...],
    mean_b: tuple[float, float, float],
    hist_b: tuple[float, ...],
) -> float:
    ha = np.asarray(hist_a, dtype=np.float64)
    hb = np.asarray(hist_b, dtype=np.float64)
    cos_sim = float(np.clip(np.dot(ha, hb), 0.0, 1.0)) if ha.size == hb.size and ha.size > 0 else 0.0
    ma = np.asarray(mean_a, dtype=np.float64)
    mb = np.asarray(mean_b, dtype=np.float64)
    # Weight chroma (a, b) slightly higher than luminance L for lighting robustness
    d = float(np.sqrt(0.35 * (ma[0] - mb[0]) ** 2 + (ma[1] - mb[1]) ** 2 + (ma[2] - mb[2]) ** 2))
    mean_sim = float(np.clip(1.0 - d / 72.0, 0.0, 1.0))
    return float(0.55 * cos_sim + 0.45 * mean_sim)


@dataclass(frozen=True)
class CalibratedViewAdapter:
    """Normalized OpenCV-convention calibrated RGB-D frame consumed by volumetric builders."""

    camera_id: str
    rgb_u8: np.ndarray  # HxWx3 uint8
    depth_m: np.ndarray  # HxW float metric depth
    intrinsics_3x3: np.ndarray  # 3x3 K
    world_from_camera_4x4: np.ndarray  # 4x4 SE(3), OpenCV (+Z forward, +Y down)
    min_depth_m: float = 0.03
    max_depth_m: float = 4.00
    valid_mask: np.ndarray | None = None
    exclude_mask: np.ndarray | None = None
    distortion_coeffs: tuple[float, ...] | Sequence[float] | None = None
    already_rectified: bool = False
    camera_role: str = "fixed_world"

    @property
    def is_mobile_wrist(self) -> bool:
        return str(self.camera_role or "").strip().lower() in (
            "wrist",
            "eye_in_hand",
            "hand",
            "mobile_wrist",
            "tool_facing",
        )

    def __post_init__(self) -> None:
        if self.distortion_coeffs is not None and not self.already_rectified:
            from evidencescene.primitives.calibrated_frame import (
                has_nonzero_distortion,
                normalize_distortion_coeffs,
                undistort_rgbd_frame,
            )

            coeffs = normalize_distortion_coeffs(self.distortion_coeffs)
            if has_nonzero_distortion(coeffs):
                rgb_r, dep_r, vm_r, em_r, K_r, did_rect = undistort_rgbd_frame(
                    self.rgb_u8,
                    self.depth_m,
                    self.intrinsics_3x3,
                    coeffs,
                    valid_mask=self.valid_mask,
                    exclude_mask=self.exclude_mask,
                )
                if did_rect:
                    object.__setattr__(self, "rgb_u8", rgb_r)
                    object.__setattr__(self, "depth_m", dep_r)
                    object.__setattr__(self, "intrinsics_3x3", K_r)
                    object.__setattr__(self, "valid_mask", vm_r)
                    object.__setattr__(self, "exclude_mask", em_r)
                    object.__setattr__(self, "distortion_coeffs", ())
                    object.__setattr__(self, "already_rectified", True)

    def to_calibrated_frame(self) -> Any:
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame, normalize_distortion_coeffs

        return CalibratedRGBDFrame(
            camera_id=self.camera_id,
            rgb_u8=self.rgb_u8,
            depth_m=self.depth_m,
            intrinsics_3x3=self.intrinsics_3x3,
            world_from_camera_4x4=self.world_from_camera_4x4,
            distortion_coeffs=normalize_distortion_coeffs(self.distortion_coeffs),
            already_rectified=self.already_rectified,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
            valid_mask=self.valid_mask,
            exclude_mask=self.exclude_mask,
            mount=self.camera_role,
        )

    @classmethod
    def from_calibrated_frame(cls, frame: Any) -> CalibratedViewAdapter:
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

        cf = CalibratedRGBDFrame.from_any(frame).rectified()
        rgb = cf.rgb_u8 if cf.rgb_u8 is not None else np.zeros((cf.height, cf.width, 3), dtype=np.uint8)
        return cls(
            camera_id=cf.camera_id,
            rgb_u8=rgb,
            depth_m=cf.depth_m,
            intrinsics_3x3=cf.intrinsics_3x3,
            world_from_camera_4x4=cf.world_from_optical_4x4,
            min_depth_m=cf.min_depth_m,
            max_depth_m=cf.max_depth_m,
            valid_mask=cf.valid_mask,
            exclude_mask=cf.exclude_mask,
            distortion_coeffs=(),
            already_rectified=True,
            camera_role=str(cf.camera_role),
        )

    @property
    def height(self) -> int:
        return int(self.depth_m.shape[0])

    @property
    def width(self) -> int:
        return int(self.depth_m.shape[1])

    def effective_valid_mask(self) -> np.ndarray:
        z = self.depth_m
        mask = np.isfinite(z) & (z >= float(self.min_depth_m)) & (z <= float(self.max_depth_m))
        if self.valid_mask is not None:
            mask &= np.asarray(self.valid_mask, dtype=np.bool_)
        if self.exclude_mask is not None:
            mask &= ~np.asarray(self.exclude_mask, dtype=np.bool_)
        return mask

    def effective_valid_submask(self, v0: int, v1: int, u0: int, u1: int) -> np.ndarray:
        """Compute valid mask strictly on the ``[v0:v1, u0:u1]`` ROI slice (zero full-frame copy)."""
        z = self.depth_m[v0:v1, u0:u1]
        mask = np.isfinite(z) & (z >= float(self.min_depth_m)) & (z <= float(self.max_depth_m))
        if self.valid_mask is not None:
            mask &= np.asarray(self.valid_mask[v0:v1, u0:u1], dtype=np.bool_)
        if self.exclude_mask is not None:
            mask &= ~np.asarray(self.exclude_mask[v0:v1, u0:u1], dtype=np.bool_)
        return mask

    def effective_valid_at(self, vi: np.ndarray, ui: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sample ``(valid_bool, depth_f64)`` strictly at integer pixel coordinates ``(vi, ui)``."""
        z = np.asarray(self.depth_m[vi, ui], dtype=np.float64)
        mask = np.isfinite(z) & (z >= float(self.min_depth_m)) & (z <= float(self.max_depth_m))
        if self.valid_mask is not None:
            mask &= np.asarray(self.valid_mask[vi, ui], dtype=np.bool_)
        if self.exclude_mask is not None:
            mask &= ~np.asarray(self.exclude_mask[vi, ui], dtype=np.bool_)
        return mask, z

    def camera_from_world(self) -> tuple[np.ndarray, np.ndarray]:
        R = self.world_from_camera_4x4[:3, :3]
        t = self.world_from_camera_4x4[:3, 3]
        return R.T, -(R.T @ t)

    def project_world_points(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        R_cw, t_cw = self.camera_from_world()
        pts_c = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3) @ R_cw.T + t_cw[None, :]
        z = pts_c[:, 2]
        K = self.intrinsics_3x3
        safe_z = np.where(z > 1e-6, z, 1.0)
        u = K[0, 0] * (pts_c[:, 0] / safe_z) + K[0, 2]
        v = K[1, 1] * (pts_c[:, 1] / safe_z) + K[1, 2]
        return u, v, z


@dataclass(frozen=True)
class EntityMaskHint2D:
    """Optional provenance-tagged 2D mask/box cue supplied by an upstream detector (e.g. SAM3/GDINO)."""

    camera_id: str
    mask_bool_hw: np.ndarray | None = None
    bbox_xyxy: tuple[float, float, float, float] | None = None
    hint_id: str = ""
    source_id: str = "external_2d_detector"
    entity_id_hint: str | None = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")
        if self.mask_bool_hw is None and self.bbox_xyxy is None:
            raise ValueError("EntityMaskHint2D requires either mask_bool_hw or bbox_xyxy")
        if self.bbox_xyxy is not None:
            arr = tuple(float(v) for v in self.bbox_xyxy)
            if len(arr) != 4 or not all(math.isfinite(v) for v in arr):
                raise ValueError("bbox_xyxy must contain 4 finite numbers")
            object.__setattr__(self, "bbox_xyxy", arr)
        if not math.isfinite(float(self.confidence)):
            raise ValueError("confidence must be finite")


@dataclass(frozen=True)
class OrientedBox3D:
    """Right-handed 3D oriented bounding box in the scene frame."""

    center_xyz_m: tuple[float, float, float]
    extents_xyz_m: tuple[float, float, float]
    rotation_3x3: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    principal_axis_xyz: tuple[float, float, float]
    up_alignment_cos: float

    def rotation_matrix(self) -> np.ndarray:
        return np.asarray(self.rotation_3x3, dtype=np.float64).reshape(3, 3)

    def center_array(self) -> np.ndarray:
        return np.asarray(self.center_xyz_m, dtype=np.float64)

    def extents_array(self) -> np.ndarray:
        return np.asarray(self.extents_xyz_m, dtype=np.float64)

    def xy_area_m2(self) -> float:
        return float(max(1e-6, self.extents_xyz_m[0] * self.extents_xyz_m[1]))

    def contains_xy(self, xy_world: Sequence[float], *, margin_m: float = 0.0) -> bool:
        c = self.center_array()
        R = self.rotation_matrix()
        d = np.array([float(xy_world[0]) - c[0], float(xy_world[1]) - c[1], 0.0], dtype=np.float64)
        local = R.T @ d
        hx = 0.5 * self.extents_xyz_m[0] + float(margin_m)
        hy = 0.5 * self.extents_xyz_m[1] + float(margin_m)
        return bool(abs(local[0]) <= hx and abs(local[1]) <= hy)

    def sample_core_points_world(self) -> np.ndarray:
        """Return 7 representative points (center + 6 inset face centers) in world frame."""
        c = self.center_array()
        R = self.rotation_matrix()
        hx, hy, hz = 0.35 * self.extents_xyz_m[0], 0.35 * self.extents_xyz_m[1], 0.35 * self.extents_xyz_m[2]
        local = np.array(
            [
                [0.0, 0.0, 0.0],
                [hx, 0.0, 0.0],
                [-hx, 0.0, 0.0],
                [0.0, hy, 0.0],
                [0.0, -hy, 0.0],
                [0.0, 0.0, hz],
                [0.0, 0.0, -hz],
            ],
            dtype=np.float64,
        )
        return local @ R.T + c[None, :]

    def to_dict(self) -> dict[str, Any]:
        return {
            "center_xyz_m": [round(float(v), 5) for v in self.center_xyz_m],
            "extents_xyz_m": [round(float(v), 5) for v in self.extents_xyz_m],
            "rotation_3x3": [[round(float(x), 6) for x in row] for row in self.rotation_3x3],
            "principal_axis_xyz": [round(float(v), 6) for v in self.principal_axis_xyz],
            "up_alignment_cos": round(float(self.up_alignment_cos), 5),
        }


@dataclass(frozen=True)
class HeightDistribution3D:
    """Robust vertical profile relative to scene frame and local support plane."""

    z_min_m: float
    z_p10_m: float
    z_p50_m: float
    z_p90_m: float
    z_max_m: float
    support_plane_z_m: float | None
    clearance_above_support_m: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "z_min_m": round(float(self.z_min_m), 5),
            "z_p10_m": round(float(self.z_p10_m), 5),
            "z_p50_m": round(float(self.z_p50_m), 5),
            "z_p90_m": round(float(self.z_p90_m), 5),
            "z_max_m": round(float(self.z_max_m), 5),
            "support_plane_z_m": round(float(self.support_plane_z_m), 5) if self.support_plane_z_m is not None else None,
            "clearance_above_support_m": (
                round(float(self.clearance_above_support_m), 5) if self.clearance_above_support_m is not None else None
            ),
        }


@dataclass(frozen=True)
class VolumetricRelationEdge:
    """Directed physical relation edge in the 3D volumetric entity graph."""

    subject_id: str
    object_id: str
    relation: str  # "supported_by" | "contained_in" | "adjacent_contact"
    confidence: float
    overlap_xy_ratio: float
    vertical_gap_m: float
    observability: str = "verified"  # "verified" | "partial" | "unknown"

    def __post_init__(self) -> None:
        if self.relation not in VOLUMETRIC_RELATIONS:
            raise ValueError(f"Invalid relation {self.relation!r}; expected one of {sorted(VOLUMETRIC_RELATIONS)}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "relation": self.relation,
            "confidence": round(float(self.confidence), 4),
            "overlap_xy_ratio": round(float(self.overlap_xy_ratio), 4),
            "vertical_gap_m": round(float(self.vertical_gap_m), 5),
            "observability": self.observability,
        }


@dataclass(frozen=True)
class ObjectState3D:
    """Persistent multi-view 3D volumetric entity state committed into SceneStore."""

    entity_id: str
    obb: OrientedBox3D
    height: HeightDistribution3D
    surface_ref: Any | None
    voxel_count: int
    mean_lab: tuple[float, float, float]
    lab_hist: tuple[float, ...]
    supported_by: tuple[str, ...]
    contained_in: tuple[str, ...]
    visibility: str
    observing_camera_ids: tuple[str, ...]
    last_verified_cursor: Any | None
    provenance_sources: tuple[str, ...]
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    projected_bboxes_by_cam: Mapping[str, tuple[int, int, int, int]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    is_residual: bool = False
    promoted_from_residual_id: str | None = None
    base_contact_xy_m: tuple[float, float] | None = None
    standing_axis_xyz: tuple[float, float, float] | None = None
    parallax_corrected: bool = False
    support_zone: str = "table"  # "table" | <registered receptacle_id / region_id>

    def __post_init__(self) -> None:
        if not isinstance(self.entity_id, str) or not self.entity_id.strip():
            raise ValueError("entity_id must be a non-empty string")
        if self.visibility not in ENTITY_VISIBILITY_STATES:
            raise ValueError(f"Invalid visibility {self.visibility!r}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        norm_boxes: dict[str, tuple[int, int, int, int]] = {}
        for cid, box in dict(self.projected_bboxes_by_cam or {}).items():
            if len(box) == 4:
                norm_boxes[str(cid)] = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        object.__setattr__(self, "projected_bboxes_by_cam", MappingProxyType(norm_boxes))
        object.__setattr__(self, "is_residual", bool(self.is_residual))
        object.__setattr__(
            self,
            "promoted_from_residual_id",
            str(self.promoted_from_residual_id) if self.promoted_from_residual_id is not None else None,
        )
        if self.base_contact_xy_m is not None:
            object.__setattr__(
                self,
                "base_contact_xy_m",
                (float(self.base_contact_xy_m[0]), float(self.base_contact_xy_m[1])),
            )
        if self.standing_axis_xyz is not None:
            object.__setattr__(
                self,
                "standing_axis_xyz",
                (
                    float(self.standing_axis_xyz[0]),
                    float(self.standing_axis_xyz[1]),
                    float(self.standing_axis_xyz[2]),
                ),
            )
        object.__setattr__(self, "parallax_corrected", bool(self.parallax_corrected))
        sz_val = str(self.support_zone or "table").strip()
        object.__setattr__(self, "support_zone", sz_val if sz_val else "table")

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "obb": self.obb.to_dict(),
            "height": self.height.to_dict(),
            "surface_ref": (
                {
                    "owner_id": self.surface_ref.owner_id,
                    "owner_epoch": int(self.surface_ref.owner_epoch),
                    "owner_version": int(self.surface_ref.owner_version),
                }
                if self.surface_ref is not None
                else None
            ),
            "voxel_count": int(self.voxel_count),
            "mean_lab": [round(float(v), 3) for v in self.mean_lab],
            "supported_by": list(self.supported_by),
            "contained_in": list(self.contained_in),
            "visibility": self.visibility,
            "observing_camera_ids": list(self.observing_camera_ids),
            "last_verified_cursor": _cursor_to_dict(self.last_verified_cursor),
            "provenance_sources": list(self.provenance_sources),
            "projected_bboxes_by_cam": {
                str(cid): [int(c) for c in box]
                for cid, box in self.projected_bboxes_by_cam.items()
            },
            "is_residual": bool(self.is_residual),
            "promoted_from_residual_id": self.promoted_from_residual_id,
            "base_contact_xy_m": (
                [round(float(v), 5) for v in self.base_contact_xy_m] if self.base_contact_xy_m is not None else None
            ),
            "standing_axis_xyz": (
                [round(float(v), 6) for v in self.standing_axis_xyz] if self.standing_axis_xyz is not None else None
            ),
            "parallax_corrected": bool(self.parallax_corrected),
            "support_zone": str(self.support_zone),
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class ObjectStateDelta:
    """Evidence-gated geometric & relational diff for one entity across ``[before, after]``."""

    entity_id: str
    before_cursor: Any
    after_cursor: Any
    delta_class: str
    translation_xyz_m: tuple[float, float, float] | None
    translation_norm_m: float | None
    rotation_angle_deg: float | None
    tilt_change_deg: float | None
    height_p50_delta_m: float | None
    support_added: tuple[str, ...]
    support_removed: tuple[str, ...]
    containment_added: tuple[str, ...]
    containment_removed: tuple[str, ...]
    before_visibility: str
    after_visibility: str
    reason: str
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if self.delta_class not in DELTA_CLASSES:
            raise ValueError(f"Invalid delta_class {self.delta_class!r}")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "before_cursor": _cursor_to_dict(self.before_cursor),
            "after_cursor": _cursor_to_dict(self.after_cursor),
            "delta_class": self.delta_class,
            "translation_xyz_m": [round(float(v), 5) for v in self.translation_xyz_m] if self.translation_xyz_m is not None else None,
            "translation_norm_m": round(float(self.translation_norm_m), 5) if self.translation_norm_m is not None else None,
            "rotation_angle_deg": round(float(self.rotation_angle_deg), 3) if self.rotation_angle_deg is not None else None,
            "tilt_change_deg": round(float(self.tilt_change_deg), 3) if self.tilt_change_deg is not None else None,
            "height_p50_delta_m": round(float(self.height_p50_delta_m), 5) if self.height_p50_delta_m is not None else None,
            "support_added": list(self.support_added),
            "support_removed": list(self.support_removed),
            "containment_added": list(self.containment_added),
            "containment_removed": list(self.containment_removed),
            "before_visibility": self.before_visibility,
            "after_visibility": self.after_visibility,
            "reason": self.reason,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class SceneStateDiff:
    """Complete ``pre -> post`` volumetric spatial state diff."""

    before_cursor: Any
    after_cursor: Any
    entity_deltas: Mapping[str, ObjectStateDelta]
    changed_entity_ids: tuple[str, ...]
    unobserved_entity_ids: tuple[str, ...]
    support_edges_added: tuple[VolumetricRelationEdge, ...]
    support_edges_removed: tuple[VolumetricRelationEdge, ...]
    containment_edges_added: tuple[VolumetricRelationEdge, ...]
    containment_edges_removed: tuple[VolumetricRelationEdge, ...]
    latency_ms: float
    warnings: tuple[str, ...] = ()
    ephemeral_cursor_used: bool = False
    reason: str = "ok"

    def __post_init__(self) -> None:
        object.__setattr__(self, "entity_deltas", MappingProxyType(dict(self.entity_deltas)))
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings))
        object.__setattr__(self, "ephemeral_cursor_used", bool(self.ephemeral_cursor_used))
        object.__setattr__(self, "reason", str(self.reason or "ok"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "before_cursor": _cursor_to_dict(self.before_cursor),
            "after_cursor": _cursor_to_dict(self.after_cursor),
            "entity_deltas": {eid: d.to_dict() for eid, d in self.entity_deltas.items()},
            "changed_entity_ids": list(self.changed_entity_ids),
            "unobserved_entity_ids": list(self.unobserved_entity_ids),
            "support_edges_added": [e.to_dict() for e in self.support_edges_added],
            "support_edges_removed": [e.to_dict() for e in self.support_edges_removed],
            "containment_edges_added": [e.to_dict() for e in self.containment_edges_added],
            "containment_edges_removed": [e.to_dict() for e in self.containment_edges_removed],
            "latency_ms": round(float(self.latency_ms), 4),
            "warnings": list(self.warnings),
            "ephemeral_cursor_used": bool(self.ephemeral_cursor_used),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VolumetricEntityGraphResult:
    """Output bundle produced by :func:`build_volumetric_entity_graph` for atomic ``commit_bundle``."""

    entity_states_3d: Mapping[str, ObjectState3D]
    relation_edges: tuple[VolumetricRelationEdge, ...]
    support_plane_z_m: float
    mode: str  # "mask_assisted" | "mask_free"
    latency_ms: float
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


def fit_oriented_box_3d(
    points_world_m: np.ndarray,
    *,
    min_extent_m: float = 0.006,
) -> OrientedBox3D:
    """Fit a right-handed 3D OBB (minimum-area XY hull + robust vertical span + 3D PCA principal axis)."""
    pts = np.asarray(points_world_m, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        raise ValueError("fit_oriented_box_3d requires at least one 3D point")

    z = pts[:, 2]
    if len(pts) >= 12:
        z_lo, z_hi = _fast_quantiles_1d(z, (0.02, 0.98))
    else:
        z_lo, z_hi = float(z.min()), float(z.max())
    dz = max(float(min_extent_m), z_hi - z_lo)
    cz = 0.5 * (z_lo + z_hi)

    # Subsample XY for ultra-fast C++ minAreaRect (< 0.03 ms)
    xy = pts[:, :2]
    if len(xy) > 256:
        step = max(1, len(xy) // 256)
        xy_sub = xy[::step][:256]
    else:
        xy_sub = xy

    if len(xy_sub) >= 3:
        xy_mm = np.ascontiguousarray((xy_sub * 1000.0).astype(np.float32))
        (rcx_mm, rcy_mm), (rw_mm, rh_mm), angle_deg = cv2.minAreaRect(xy_mm)
        cx = float(rcx_mm) / 1000.0
        cy = float(rcy_mm) / 1000.0
        w_m = max(float(min_extent_m), float(rw_mm) / 1000.0)
        h_m = max(float(min_extent_m), float(rh_mm) / 1000.0)
        theta = math.radians(float(angle_deg))
        if w_m < h_m:
            w_m, h_m = h_m, w_m
            theta += 0.5 * math.pi
        # Canonicalize XY major axis into [-pi/2, pi/2) to prevent arbitrary 180-deg flips
        c_th = math.cos(theta)
        s_th = math.sin(theta)
        if c_th < -1e-9 or (abs(c_th) <= 1e-9 and s_th < 0.0):
            c_th, s_th = -c_th, -s_th
        e1 = np.array([c_th, s_th, 0.0], dtype=np.float64)
        e2 = np.array([-s_th, c_th, 0.0], dtype=np.float64)
        e3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dx, dy = w_m, h_m
    else:
        cx = float(0.5 * (xy[:, 0].min() + xy[:, 0].max()))
        cy = float(0.5 * (xy[:, 1].min() + xy[:, 1].max()))
        dx = max(float(min_extent_m), float(xy[:, 0].max() - xy[:, 0].min()))
        dy = max(float(min_extent_m), float(xy[:, 1].max() - xy[:, 1].min()))
        e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    R = np.column_stack([e1, e2, e3])
    if float(np.linalg.det(R)) < 0.0:
        R[:, 1] *= -1.0

    # Dominant 3D principal axis via 3D PCA (captures tilted rods / tall cylinders / elongated boxes)
    if len(pts) >= 4:
        p_sub = pts[:: max(1, len(pts) // 256)] if len(pts) > 256 else pts
        centered = p_sub - p_sub.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / float(len(centered))
        evals, evecs = np.linalg.eigh(cov)
        dom = evecs[:, 2].astype(np.float64)
        nrm = float(np.linalg.norm(dom))
        if nrm > 1e-9:
            dom /= nrm
        else:
            dom = e3.copy()
        if dom[2] < -1e-9 or (abs(dom[2]) <= 1e-9 and (dom[0] < -1e-9 or (abs(dom[0]) <= 1e-9 and dom[1] < 0.0))):
            dom = -dom
    else:
        dom = e3.copy()

    return OrientedBox3D(
        center_xyz_m=(cx, cy, cz),
        extents_xyz_m=(float(dx), float(dy), float(dz)),
        rotation_3x3=(
            (float(R[0, 0]), float(R[0, 1]), float(R[0, 2])),
            (float(R[1, 0]), float(R[1, 1]), float(R[1, 2])),
            (float(R[2, 0]), float(R[2, 1]), float(R[2, 2])),
        ),
        principal_axis_xyz=(float(dom[0]), float(dom[1]), float(dom[2])),
        up_alignment_cos=float(abs(dom[2])),
    )


def _estimate_support_plane_z(pts_w: np.ndarray) -> float:
    if len(pts_w) < 16:
        return float(np.min(pts_w[:, 2])) if len(pts_w) else 0.0
    z = pts_w[:, 2]
    z_lo = float(np.percentile(z, 1))
    z_hi = float(np.percentile(z, 95))
    if not (math.isfinite(z_lo) and math.isfinite(z_hi)) or (z_hi - z_lo) < 0.006:
        return float(np.median(z))
    bins = max(4, min(180, int(math.ceil((z_hi - z_lo) / 0.008))))
    hist, edges = np.histogram(z, bins=bins, range=(z_lo, z_hi))
    # Support plane lies in the lower 65% of the scene Z span
    max_idx = max(1, int(math.ceil(0.65 * len(hist))))
    peak = int(np.argmax(hist[:max_idx]))
    lo, hi = float(edges[peak]) - 0.008, float(edges[peak + 1]) + 0.008
    inliers = z[(z >= lo) & (z <= hi)]
    return float(np.median(inliers)) if len(inliers) >= 12 else float(np.median(z))


def _detect_support_planes(
    pts_w: np.ndarray,
    *,
    explicit_support_z_m: float | None = None,
    min_plane_area_m2: float = 0.035,
    min_plane_major_span_m: float = 0.20,
    min_plane_minor_span_m: float = 0.12,
    min_plane_separation_m: float = 0.095,
    sheet_cell_m: float = 0.018,
) -> tuple[float, list[dict[str, Any]]]:
    """Detect one or more continuous horizontal support planes (e.g. floor, counter, upper shelf).

    Uses 4-connected planar-sheet area, span, and compactness checks so collections of small
    same-height objects (e.g. tabletop blocks) or thin vertical walls are never mistaken for a shelf.
    """
    if len(pts_w) < 16:
        z0 = float(explicit_support_z_m) if explicit_support_z_m is not None else (float(np.min(pts_w[:, 2])) if len(pts_w) else 0.0)
        return z0, [{"plane_id": "plane:0", "z_m": z0, "mask_2d": None, "origin_xy": (0.0, 0.0), "cell_m": sheet_cell_m, "area_m2": 0.0}]

    z = pts_w[:, 2]
    min_bin_pts = max(48, int(0.025 * len(pts_w)))
    if explicit_support_z_m is not None:
        exp_z = float(explicit_support_z_m)
        # Fast path: if too few points lie separated from the explicit support plane to form
        # a secondary shelf/tier, skip 2D planar-sheet labeling completely (bit-exact behavior).
        if int(np.count_nonzero(np.abs(z - exp_z) >= (min_plane_separation_m - 0.015))) < min_bin_pts:
            return exp_z, [{"plane_id": "plane:0", "z_m": exp_z, "mask_2d": None, "origin_xy": (0.0, 0.0), "cell_m": sheet_cell_m, "area_m2": 0.0}]

    z_lo, z_hi = _fast_quantiles_1d(z, (0.005, 0.995))
    detected: list[dict[str, Any]] = []
    conn4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)

    if math.isfinite(z_lo) and math.isfinite(z_hi) and (z_hi - z_lo) >= 0.008:
        bins = max(4, min(240, int(math.ceil((z_hi - z_lo) / 0.008))))
        hist, edges = np.histogram(z, bins=bins, range=(z_lo, z_hi))
        bin_w = (z_hi - z_lo) / float(bins)
        suppress_bins = max(2, int(round(0.055 / max(bin_w, 1e-4))))
        order_bins = np.argsort(hist)[::-1]
        cand_centers: list[float] = []
        used_bins: list[int] = []
        for b_idx in order_bins:
            bi = int(b_idx)
            if int(hist[bi]) < min_bin_pts:
                break
            if any(abs(bi - ub) <= suppress_bins for ub in used_bins):
                continue
            used_bins.append(bi)
            cand_centers.append(0.5 * float(edges[bi] + edges[bi + 1]))
            if len(cand_centers) >= 6:
                break

        for z_cand in cand_centers:
            if any(abs(z_cand - d["z_m"]) < min_plane_separation_m for d in detected):
                continue
            sl_mask = np.abs(z - z_cand) <= 0.014
            if int(np.sum(sl_mask)) < min_bin_pts:
                continue
            sl_pts = pts_w[sl_mask]
            xy = sl_pts[:, :2]
            ox = float(xy[:, 0].min())
            oy = float(xy[:, 1].min())
            ix = np.floor((xy[:, 0] - ox) / sheet_cell_m).astype(np.int32)
            iy = np.floor((xy[:, 1] - oy) / sheet_cell_m).astype(np.int32)
            nx = int(ix.max()) + 1
            ny = int(iy.max()) + 1
            if nx > 400 or ny > 400:
                eff_c = max(sheet_cell_m, float(xy[:, 0].max() - ox) / 360.0, float(xy[:, 1].max() - oy) / 360.0)
                ix = np.floor((xy[:, 0] - ox) / eff_c).astype(np.int32)
                iy = np.floor((xy[:, 1] - oy) / eff_c).astype(np.int32)
                nx = int(ix.max()) + 1
                ny = int(iy.max()) + 1
            else:
                eff_c = sheet_cell_m
            eff_cell_area = eff_c * eff_c
            eff_min_cells = max(12, int(math.ceil(min_plane_area_m2 / eff_cell_area)))
            occ = np.zeros((ny, nx), dtype=bool)
            occ[iy, ix] = True
            lbl, n_c = ndimage.label(occ, structure=conn4)
            if n_c == 0:
                continue
            cell_counts = np.bincount(lbl.ravel())
            keep_sheet_mask = np.zeros((ny, nx), dtype=bool)
            total_sheet_area = 0.0
            for cid in range(1, len(cell_counts)):
                cnt = int(cell_counts[cid])
                if cnt < eff_min_cells:
                    continue
                comp = lbl == cid
                ys_c, xs_c = np.nonzero(comp)
                sx = (int(xs_c.max()) - int(xs_c.min()) + 1) * eff_c
                sy = (int(ys_c.max()) - int(ys_c.min()) + 1) * eff_c
                if max(sx, sy) < min_plane_major_span_m or min(sx, sy) < min_plane_minor_span_m:
                    continue
                filled_comp = ndimage.binary_fill_holes(comp)
                area_m2 = int(np.sum(filled_comp)) * eff_cell_area
                if area_m2 / max(sx * sy, 1e-6) < 0.35:
                    continue
                keep_sheet_mask |= filled_comp
                total_sheet_area += area_m2
            if not np.any(keep_sheet_mask):
                continue
            in_sheet = keep_sheet_mask[iy, ix]
            if int(np.sum(in_sheet)) < 32:
                continue
            z_sheet = sl_pts[in_sheet, 2]
            if float(np.std(z_sheet)) > 0.009:
                continue
            z_med = float(np.median(z_sheet))
            if any(abs(z_med - d["z_m"]) < min_plane_separation_m for d in detected):
                continue
            dil_mask = ndimage.binary_dilation(keep_sheet_mask, iterations=1)
            detected.append(
                {
                    "plane_id": "",
                    "z_m": z_med,
                    "mask_2d": dil_mask,
                    "origin_xy": (ox, oy),
                    "cell_m": eff_c,
                    "area_m2": float(total_sheet_area),
                }
            )

    if explicit_support_z_m is not None:
        exp_z = float(explicit_support_z_m)
        matched_idx: int | None = None
        for idx, pl in enumerate(detected):
            if abs(pl["z_m"] - exp_z) <= 0.028:
                matched_idx = idx
                break
        if matched_idx is not None:
            base_pl = detected.pop(matched_idx)
            base_pl["z_m"] = exp_z
        else:
            base_pl = {"plane_id": "plane:0", "z_m": exp_z, "mask_2d": None, "origin_xy": (0.0, 0.0), "cell_m": sheet_cell_m, "area_m2": 0.0}
        extras = [pl for pl in detected if abs(pl["z_m"] - exp_z) >= min_plane_separation_m]
        extras.sort(key=lambda pl: pl["z_m"])
        base_pl["plane_id"] = "plane:0"
        planes = [base_pl]
        for k, pl in enumerate(extras, start=1):
            pl["plane_id"] = f"plane:{k}"
            planes.append(pl)
        return exp_z, planes

    if not detected:
        z0 = _estimate_support_plane_z(pts_w)
        return z0, [{"plane_id": "plane:0", "z_m": z0, "mask_2d": None, "origin_xy": (0.0, 0.0), "cell_m": sheet_cell_m, "area_m2": 0.0}]

    detected.sort(key=lambda pl: pl["z_m"])
    for k, pl in enumerate(detected):
        pl["plane_id"] = f"plane:{k}"
    return float(detected[0]["z_m"]), detected


def _point_in_plane_xy(xy: np.ndarray, plane: Mapping[str, Any]) -> np.ndarray:
    mask_2d = plane.get("mask_2d")
    if mask_2d is None:
        return np.ones((len(xy),), dtype=bool)
    ox, oy = plane["origin_xy"]
    cell = float(plane["cell_m"])
    ny, nx = mask_2d.shape
    ix = np.floor((xy[:, 0] - ox) / cell).astype(np.int32)
    iy = np.floor((xy[:, 1] - oy) / cell).astype(np.int32)
    in_b = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    out = np.zeros((len(xy),), dtype=bool)
    if np.any(in_b):
        out[in_b] = mask_2d[iy[in_b], ix[in_b]]
    return out


def _filter_multi_plane_foreground(
    pts_w: np.ndarray,
    planes: Sequence[Mapping[str, Any]],
    primary_z: float,
) -> np.ndarray:
    if len(pts_w) == 0:
        return np.zeros((0,), dtype=bool)
    if len(planes) <= 1:
        return pts_w[:, 2] >= (float(primary_z) + 0.010)
    z = pts_w[:, 2]
    xy = pts_w[:, :2]
    min_z = min(float(pl["z_m"]) for pl in planes)
    fg = z >= (min_z + 0.010)
    for pl in planes:
        pz = float(pl["z_m"])
        is_base_global = pl["mask_2d"] is None and abs(pz - min_z) < 1e-6
        if is_base_global:
            in_z = z <= (pz + 0.012)
        elif pz > min_z + 0.05:
            # Elevated horizontal shelf/counter slab: strip top surface (+12 mm) and standard board thickness (-26 mm)
            in_z = (z >= (pz - 0.026)) & (z <= (pz + 0.012))
        else:
            in_z = np.abs(z - pz) <= 0.014
        if not np.any(in_z & fg):
            continue
        if pl["mask_2d"] is None:
            fg &= ~in_z
        else:
            cand_idx = np.flatnonzero(fg & in_z)
            if len(cand_idx):
                on_sheet = _point_in_plane_xy(xy[cand_idx], pl)
                if np.any(on_sheet):
                    fg[cand_idx[on_sheet]] = False
    return fg


def _resolve_local_support_plane(
    center_xy: tuple[float, float],
    z_q10: float,
    planes: Sequence[Mapping[str, Any]],
    fallback_z: float,
) -> tuple[str, float]:
    if len(planes) <= 1:
        if planes:
            return str(planes[0]["plane_id"]), float(planes[0]["z_m"])
        return "plane:0", float(fallback_z)
    pt_xy = np.array([[float(center_xy[0]), float(center_xy[1])]], dtype=np.float64)
    best: tuple[str, float] | None = None
    for pl in planes:
        pz = float(pl["z_m"])
        if pz > float(z_q10) + 0.022:
            continue
        if pl["mask_2d"] is None or bool(_point_in_plane_xy(pt_xy, pl)[0]):
            if best is None or pz > best[1]:
                best = (str(pl["plane_id"]), pz)
    if best is not None:
        return best
    # Fallback to highest detected plane below the object
    below = [pl for pl in planes if float(pl["z_m"]) <= float(z_q10) + 0.022]
    if below:
        top_below = max(below, key=lambda pl: float(pl["z_m"]))
        return str(top_below["plane_id"]), float(top_below["z_m"])
    return str(planes[0]["plane_id"]), float(planes[0]["z_m"])


def _backproject_view_points_with_rc(
    view: CalibratedViewAdapter,
    *,
    stride: int = 2,
    pixel_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Vectorized OpenCV back-projection returning (world_pts_nx3, rgb_nx3, sub_rc_nx2, (h_sub, w_sub))."""
    st = max(1, int(stride))
    if st > 1:
        z_sub = view.depth_m[::st, ::st]
        h_sub, w_sub = int(z_sub.shape[0]), int(z_sub.shape[1])
        sub_mask = np.isfinite(z_sub) & (z_sub >= float(view.min_depth_m)) & (z_sub <= float(view.max_depth_m))
        if view.valid_mask is not None:
            sub_mask &= np.asarray(view.valid_mask[::st, ::st], dtype=np.bool_)
        if view.exclude_mask is not None:
            sub_mask &= ~np.asarray(view.exclude_mask[::st, ::st], dtype=np.bool_)
        if pixel_mask is not None:
            sub_mask &= np.asarray(pixel_mask[::st, ::st], dtype=np.bool_)
        vs, us = np.nonzero(sub_mask)
        if len(vs) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0, 2), dtype=np.int32),
                (h_sub, w_sub),
            )
        zs = z_sub[vs, us].astype(np.float64)
        vs_abs = vs * st
        us_abs = us * st
        sub_rc = np.column_stack([vs.astype(np.int32), us.astype(np.int32)])
    else:
        h_sub, w_sub = int(view.depth_m.shape[0]), int(view.depth_m.shape[1])
        eff = view.effective_valid_mask()
        if pixel_mask is not None:
            eff = eff & pixel_mask
        vs_abs, us_abs = np.nonzero(eff)
        if len(vs_abs) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0, 2), dtype=np.int32),
                (h_sub, w_sub),
            )
        zs = view.depth_m[vs_abs, us_abs].astype(np.float64)
        sub_rc = np.column_stack([vs_abs.astype(np.int32), us_abs.astype(np.int32)])

    K = view.intrinsics_3x3
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    xc = (us_abs.astype(np.float64) - cx) * zs / fx
    yc = (vs_abs.astype(np.float64) - cy) * zs / fy
    pts_c = np.column_stack([xc, yc, zs])
    R = view.world_from_camera_4x4[:3, :3]
    t = view.world_from_camera_4x4[:3, 3]
    pts_w = pts_c @ R.T + t[None, :]
    rgb = view.rgb_u8[vs_abs, us_abs]
    return pts_w, rgb, sub_rc, (h_sub, w_sub)


def _backproject_view_points(
    view: CalibratedViewAdapter,
    *,
    stride: int = 2,
    pixel_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized OpenCV back-projection returning (world_pts_nx3, rgb_nx3) without full-frame mask allocation."""
    pts_w, rgb, _, _ = _backproject_view_points_with_rc(view, stride=stride, pixel_mask=pixel_mask)
    return pts_w, rgb


def _detect_cavity_and_interior_split(
    pts_w: np.ndarray,
    rgb_u8: np.ndarray,
    *,
    cell_m: float = 0.008,
    min_rim_drop_m: float = 0.014,
) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray]]]:
    """Detect whether a 3D cluster is a concave container and split any nested interior foreground objects.

    Returns ``(cavity_metrics, split_children)``. When no interior child object is found,
    ``split_children`` is empty while ``cavity_metrics["is_concave_container"]`` still flags
    empty concave vessels (bowls/boxes/trays) for downstream containment relations.
    """
    if len(pts_w) < 28:
        return {"is_concave_container": False}, []
    xy = pts_w[:, :2]
    z = pts_w[:, 2]
    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    span_x, span_y = x_max - x_min, y_max - y_min
    if min(span_x, span_y) < 0.065:
        return {"is_concave_container": False}, []

    nx = max(6, min(64, int(math.ceil(span_x / cell_m)) + 1))
    ny = max(6, min(64, int(math.ceil(span_y / cell_m)) + 1))
    ix = np.clip(((xy[:, 0] - x_min) / max(span_x, 1e-6) * (nx - 1)).astype(np.int32), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - y_min) / max(span_y, 1e-6) * (ny - 1)).astype(np.int32), 0, ny - 1)

    z_grid = np.full((ny, nx), -np.inf, dtype=np.float64)
    np.maximum.at(z_grid, (iy, ix), z)
    occ = np.isfinite(z_grid)
    if int(occ.sum()) < 16:
        return {"is_concave_container": False}, []

    filled = ndimage.binary_fill_holes(occ)
    eroded = ndimage.binary_erosion(filled, iterations=max(1, int(round(0.016 / max(cell_m, 1e-3)))))
    ring = occ & (~eroded)
    inner_occ = occ & eroded
    if int(ring.sum()) < 8 or int(inner_occ.sum()) < 4:
        return {"is_concave_container": False}, []

    rim_z = float(np.percentile(z_grid[ring], 82))
    inner_zs = z_grid[inner_occ]
    floor_z = float(np.percentile(inner_zs, 18))
    rim_drop = rim_z - floor_z
    # Require a substantial perimeter rim enclosure (at least 60% of ring cells elevated above floor)
    elevated_ring_frac = float(np.mean(z_grid[ring] >= (floor_z + 0.55 * min_rim_drop_m)))
    if rim_drop < min_rim_drop_m or elevated_ring_frac < 0.55:
        return {"is_concave_container": False}, []

    cavity_metrics = {
        "is_concave_container": True,
        "rim_z_m": round(rim_z, 5),
        "interior_floor_z_m": round(floor_z, 5),
        "rim_depth_m": round(rim_drop, 5),
    }

    # Check for interior elevated island(s) rising cleanly above the interior floor and disconnected from the rim wall!
    # A cell in `inner_occ` belongs to a nested child if it rises >= 12 mm above `floor_z`,
    # while leaving a recessed moat (< floor_z + 8 mm) or remaining strictly inside a further inset.
    deep_inner = ndimage.binary_erosion(eroded, iterations=1)
    if not np.any(deep_inner):
        return cavity_metrics, []
    child_cells = deep_inner & occ & (z_grid >= (floor_z + 0.012))
    # Require that some recessed floor moat surrounds the child (so a flat tilted ramp is not mis-split!)
    moat_cells = eroded & occ & (z_grid <= (floor_z + 0.008))
    if int(child_cells.sum()) < 3 or int(moat_cells.sum()) < 3:
        return cavity_metrics, []

    lbl_grid, n_lbl = ndimage.label(child_cells, structure=np.ones((3, 3), dtype=np.int32))
    if n_lbl == 0:
        return cavity_metrics, []

    # Verify child island does not form a continuous bridge at rim height into the outer ring
    rim_band = occ & (z_grid >= (rim_z - 0.008))
    children: list[tuple[np.ndarray, np.ndarray]] = []
    child_pt_mask = np.zeros(len(pts_w), dtype=bool)
    for lid in range(1, n_lbl + 1):
        comp = lbl_grid == lid
        if int(comp.sum()) < 3:
            continue
        # Ensure dilated component doesn't merge smoothly into the rim at the same height across >25% of its perimeter
        dil = ndimage.binary_dilation(comp) & (~comp)
        if np.any(dil & ring & rim_band):
            if float(np.mean(dil & moat_cells)) < 0.15:
                continue
        sel = comp[iy, ix] & (z >= (floor_z + 0.004))
        if int(sel.sum()) >= 8:
            children.append((pts_w[sel], rgb_u8[sel]))
            child_pt_mask |= sel

    if children:
        cavity_metrics["split_child_count"] = len(children)
        cavity_metrics["_container_keep_mask"] = ~child_pt_mask
    return cavity_metrics, children


def _is_vertical_gap_solid_bridge(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    views: Sequence[CalibratedViewAdapter] | None,
) -> bool:
    """Return True if full-resolution calibrated depth views show a solid surface bridging ``pts_a`` and ``pts_b``.

    Prevents coarse subsampling (`stride >= 2`) on steep solid box walls from falsely splitting
    a single object, while allowing genuine air gaps (observed-free rays or sharp depth steps with
    zero intermediate wall pixels) to split cleanly.
    """
    if not views or len(pts_a) == 0 or len(pts_b) == 0:
        return False
    # Identify the closest 3D pair (p_lo, p_hi) between the two sub-components (subsampled for O(1) cost)
    sub_a = pts_a[:: max(1, len(pts_a) // 48)] if len(pts_a) > 48 else pts_a
    sub_b = pts_b[:: max(1, len(pts_b) // 48)] if len(pts_b) > 48 else pts_b
    d2 = np.sum((sub_a[:, None, :] - sub_b[None, :, :]) ** 2, axis=2)
    flat_idx = int(np.argmin(d2))
    ia, ib = divmod(flat_idx, len(sub_b))
    p_a = sub_a[ia]
    p_b = sub_b[ib]
    gap_3d = float(np.linalg.norm(p_b - p_a))
    if gap_3d > 0.065:
        # Wide physical gap (> 6.5 cm) is never a single stride-2 wall pixel skip
        return False
    ts = np.linspace(0.20, 0.80, 5, dtype=np.float64)[:, None]
    probes = (1.0 - ts) * p_a[None, :] + ts * p_b[None, :]
    solid_cam_hits = 0
    free_cam_hits = 0
    for view in views:
        u, v, z_exp = view.project_world_points(probes)
        h, w = view.height, view.width
        in_fov = (
            (z_exp >= view.min_depth_m)
            & (z_exp <= view.max_depth_m)
            & (u >= 0.0)
            & (u < float(w))
            & (v >= 0.0)
            & (v < float(h))
        )
        if not np.any(in_fov):
            continue
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        val, z_obs_all = view.effective_valid_at(vi, ui)
        if not np.any(val):
            continue
        dz = z_obs_all[val] - z_exp[in_fov][val]
        if int(np.sum(dz > 0.016)) >= 2:
            free_cam_hits += 1
        if int(np.sum(np.abs(dz) <= 0.012)) >= 2:
            solid_cam_hits += 1
    return solid_cam_hits >= 1 and free_cam_hits == 0


def _split_vertical_air_gap_3d(
    pts_w: np.ndarray,
    rgb_u8: np.ndarray,
    cam_indices: np.ndarray,
    *,
    xy_cell_m: float = 0.008,
    z_cell_m: float = 0.012,
    min_cluster_points: int = 16,
    views: Sequence[CalibratedViewAdapter] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Split a 2D-XY component along genuine vertical air gaps (>= ~2.5 cm) using a compact 3D voxel grid.

    Uses full-resolution depth-ray bridge verification so coarse subsampling on steep solid box
    walls never falsely splits a single object, while XY-overlapping airborne objects, overhanging
    cup-tree branches, and two-tier shelves split cleanly.
    """
    z = pts_w[:, 2]
    z_min = float(z.min())
    z_max = float(z.max())
    z_span = z_max - z_min
    if z_span < 0.045 or len(pts_w) < 2 * int(min_cluster_points):
        return [(pts_w, rgb_u8, cam_indices, False)]

    xy = pts_w[:, :2]
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span_xy = np.maximum(xy_max - xy_min, 1e-4)
    eff_xy = max(0.008, float(xy_cell_m), float(span_xy[0]) / 64.0, float(span_xy[1]) / 64.0)
    eff_z = max(float(z_cell_m), z_span / 64.0)

    ix = np.floor((xy[:, 0] - xy_min[0]) / eff_xy).astype(np.int32)
    iy = np.floor((xy[:, 1] - xy_min[1]) / eff_xy).astype(np.int32)
    iz = np.floor((z - z_min) / eff_z).astype(np.int32)
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    nz = int(iz.max()) + 1
    if nz < 3:
        return [(pts_w, rgb_u8, cam_indices, False)]

    grid_3d = np.zeros((nz, ny, nx), dtype=bool)
    grid_3d[iz, iy, ix] = True
    lbl_3d, n_3d = ndimage.label(grid_3d, structure=np.ones((3, 3, 3), dtype=np.int32))
    if n_3d <= 1:
        return [(pts_w, rgb_u8, cam_indices, False)]

    pt_lbl = lbl_3d[iz, iy, ix]
    counts = np.bincount(pt_lbl)
    valid_ids = [int(cid) for cid in range(1, len(counts)) if int(counts[cid]) >= int(min_cluster_points)]
    if len(valid_ids) <= 1:
        return [(pts_w, rgb_u8, cam_indices, False)]

    valid_ids.sort(key=lambda cid: int(counts[cid]), reverse=True)
    raw_groups: list[list[int]] = [[cid] for cid in valid_ids]
    # Re-merge any sub-components bridged by a solid continuous full-res wall surface in calibrated depth
    if views:
        pts_by_cid = {cid: pts_w[pt_lbl == cid] for cid in valid_ids}
        parent = {cid: cid for cid in valid_ids}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(len(valid_ids)):
            for j in range(i + 1, len(valid_ids)):
                ci, cj = valid_ids[i], valid_ids[j]
                ri, rj = _find(ci), _find(cj)
                if ri == rj:
                    continue
                if _is_vertical_gap_solid_bridge(pts_by_cid[ci], pts_by_cid[cj], views):
                    parent[rj] = ri

        merged_map: dict[int, list[int]] = {}
        for cid in valid_ids:
            merged_map.setdefault(_find(cid), []).append(cid)
        raw_groups = list(merged_map.values())
        if len(raw_groups) <= 1:
            return [(pts_w, rgb_u8, cam_indices, False)]

    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []
    for grp in raw_groups:
        sel = np.isin(pt_lbl, grp) if len(grp) > 1 else (pt_lbl == grp[0])
        parts.append((pts_w[sel], rgb_u8[sel], cam_indices[sel], True))
    return parts


def _normalize_unmerge_mode(value: str | bool | None) -> str:
    if isinstance(value, bool):
        return "always" if value else "off"
    if value is None:
        return "auto"
    norm = str(value).strip().lower()
    if norm in ("off", "none", "false", "0"):
        return "off"
    if norm in ("receptacles", "receptacle"):
        return "receptacles"
    if norm == "auto":
        return "auto"
    if norm in ("always", "true", "1", "on"):
        return "always"
    raise ValueError(
        f"Unsupported unmerge_crowded_clusters={value!r}; expected 'off', 'receptacles', 'auto', 'always', or bool"
    )


def _xy_pca_extents(pts_xy: np.ndarray, *, pad_m: float = 0.004) -> tuple[float, float]:
    if len(pts_xy) < 3:
        return 0.0, 0.0
    centered = pts_xy - pts_xy.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(len(pts_xy))
    _, evecs = np.linalg.eigh(cov)
    proj_min = centered @ evecs[:, 0]
    proj_maj = centered @ evecs[:, 1]
    e_min = float(np.percentile(proj_min, 97) - np.percentile(proj_min, 3)) + pad_m
    e_maj = float(np.percentile(proj_maj, 97) - np.percentile(proj_maj, 3)) + pad_m
    if e_min > e_maj:
        e_min, e_maj = e_maj, e_min
    return e_min, e_maj


def estimate_standing_shaft_3d(
    pts_w: np.ndarray,
    *,
    support_plane_z_m: float,
    camera_positions_w: Sequence[Sequence[float]] = (),
    is_concave_container: bool = False,
    obb: OrientedBox3D | None = None,
    height: HeightDistribution3D | None = None,
) -> dict[str, Any]:
    """Estimate support-plane ``base_contact_xy_m`` and 3D ``standing_axis_xyz`` for standing objects.

    Compensates single-side oblique camera front-shell parallax (using transverse shaft width clamped by
    observed top-face radial thickness so thin cartons never overshoot) and fits a multi-slice 3D shaft
    centerline so grasps evaluated at arbitrary ``pinch_z_m`` stay centered on vertical or leaning tall
    standing objects (bottles, cans, standing utensils, cylinders).
    """
    pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
    n_pts = len(pts)
    if n_pts == 0:
        return {
            "base_contact_xy_m": None,
            "standing_axis_xyz": (0.0, 0.0, 1.0),
            "parallax_corrected": False,
            "slope_xy_per_z": (0.0, 0.0),
            "is_tall_standing": False,
        }

    sup_z = float(support_plane_z_m)

    # Zero-overhead O(1) fast path using precomputed OBB/height when available
    if n_pts < 16 or is_concave_container:
        if obb is not None:
            cx0, cy0 = float(obb.center_xyz_m[0]), float(obb.center_xyz_m[1])
        else:
            cx0, cy0 = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        return {
            "base_contact_xy_m": (round(cx0, 5), round(cy0, 5)),
            "standing_axis_xyz": (0.0, 0.0, 1.0),
            "parallax_corrected": False,
            "slope_xy_per_z": (0.0, 0.0),
            "is_tall_standing": False,
        }

    if height is not None and obb is not None:
        z_p05 = float(height.z_p10_m)
        z_p95 = float(height.z_max_m)
        height_m = max(0.0, z_p95 - sup_z)
        e_min = float(min(obb.extents_xyz_m[0], obb.extents_xyz_m[1]))
        e_maj = float(max(obb.extents_xyz_m[0], obb.extents_xyz_m[1]))
        is_tall = (height_m >= 0.075) and (e_maj <= 0.28) and (height_m / max(e_min, 0.015) >= 1.15)
        if not is_tall:
            return {
                "base_contact_xy_m": (round(float(obb.center_xyz_m[0]), 5), round(float(obb.center_xyz_m[1]), 5)),
                "standing_axis_xyz": (0.0, 0.0, 1.0),
                "parallax_corrected": False,
                "slope_xy_per_z": (0.0, 0.0),
                "is_tall_standing": False,
            }
        raw_med_x = float(obb.center_xyz_m[0])
        raw_med_y = float(obb.center_xyz_m[1])
        xy = pts[:, :2]
        z = pts[:, 2]
    else:
        xy = pts[:, :2]
        z = pts[:, 2]
        z_p05, z_p95 = _fast_quantiles_1d(z, (0.05, 0.95))
        height_m = max(0.0, z_p95 - sup_z)
        e_min, e_maj = _xy_pca_extents(xy, pad_m=0.004)
        is_tall = (height_m >= 0.075) and (e_maj <= 0.28) and (height_m / max(e_min, 0.015) >= 1.15)
        if not is_tall:
            low_sel = z <= (z_p05 + max(0.020, 0.50 * max(0.0, z_p95 - z_p05)))
            if int(np.sum(low_sel)) >= 4:
                x_lo, x_hi = _fast_quantiles_1d(xy[low_sel, 0], (0.04, 0.96))
                y_lo, y_hi = _fast_quantiles_1d(xy[low_sel, 1], (0.04, 0.96))
                bx_s, by_s = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
            else:
                bx_s, by_s = float(np.mean(xy[:, 0])), float(np.mean(xy[:, 1]))
            return {
                "base_contact_xy_m": (round(bx_s, 5), round(by_s, 5)),
                "standing_axis_xyz": (0.0, 0.0, 1.0),
                "parallax_corrected": False,
                "slope_xy_per_z": (0.0, 0.0),
                "is_tall_standing": False,
            }
        raw_med_x = float(np.mean(xy[:, 0]))
        raw_med_y = float(np.mean(xy[:, 1]))

    # Determine whether observing cameras are single-side oblique vs multi-view surround
    obj_xy = np.array([raw_med_x, raw_med_y], dtype=np.float64)
    cam_dirs_xy: list[np.ndarray] = []
    cam_elev_sins: list[float] = []
    for cp in camera_positions_w or ():
        c_arr = np.asarray(cp, dtype=np.float64).reshape(-1)
        if len(c_arr) < 2 or not np.isfinite(c_arr[:2]).all():
            continue
        dv = c_arr[:2] - obj_xy
        dn = float(np.linalg.norm(dv))
        if dn >= 0.06:
            cam_dirs_xy.append(dv / dn)
        if len(c_arr) >= 3 and np.isfinite(c_arr[2]):
            dz_c = float(c_arr[2] - z_p95)
            d3 = math.hypot(dn, dz_c)
            if d3 > 1e-4:
                cam_elev_sins.append(dz_c / d3)

    max_cam_elev_sin = max(cam_elev_sins) if cam_elev_sins else 0.0
    single_side_oblique = False
    u_cam = np.array([0.0, -1.0], dtype=np.float64)
    v_perp = np.array([1.0, 0.0], dtype=np.float64)
    if cam_dirs_xy:
        u_sum = np.sum(cam_dirs_xy, axis=0)
        un = float(np.linalg.norm(u_sum))
        if un > 1e-6:
            u_mean = u_sum / un
            min_cos = min(float(np.dot(u_i, u_mean)) for u_i in cam_dirs_xy)
            if min_cos > 0.35:
                single_side_oblique = True
                u_cam = u_mean
                v_perp = np.array([-u_cam[1], u_cam[0]], dtype=np.float64)

    # Fast path for multi-view surround strictly vertical objects (no single-side bias, < 7 deg tilt)
    if not single_side_oblique and obb is not None and float(obb.up_alignment_cos) >= 0.992:
        return {
            "base_contact_xy_m": (round(raw_med_x, 5), round(raw_med_y, 5)),
            "standing_axis_xyz": (0.0, 0.0, 1.0),
            "parallax_corrected": False,
            "slope_xy_per_z": (0.0, 0.0),
            "is_tall_standing": True,
        }

    # Measure flat top-face radial thickness (prevents overshooting thin cartons when top is directly visible)
    top_flat_mask = z >= (z_p95 - 0.008)
    top_band_d = min(0.016, max(0.008, 0.16 * height_m))
    top_flat_cnt = int(np.sum(top_flat_mask))
    top_mask = top_flat_mask if top_flat_cnt >= 8 else (z >= (z_p95 - top_band_d))
    w_rad_top = 0.0
    w_perp_top = 0.0
    top_mx = raw_med_x
    top_my = raw_med_y
    top_cnt = int(np.sum(top_mask))
    if top_cnt >= 6:
        txy = xy[top_mask]
        tx_lo, tx_hi = _fast_quantiles_1d(txy[:, 0], (0.04, 0.96))
        ty_lo, ty_hi = _fast_quantiles_1d(txy[:, 1], (0.04, 0.96))
        top_mx = 0.5 * (tx_lo + tx_hi)
        top_my = 0.5 * (ty_lo + ty_hi)
        if single_side_oblique:
            st_lo, st_hi = _fast_quantiles_1d(txy @ u_cam, (0.04, 0.96))
            pt_lo, pt_hi = _fast_quantiles_1d(txy @ v_perp, (0.04, 0.96))
            w_rad_top = st_hi - st_lo
            w_perp_top = pt_hi - pt_lo

    elevated_top_visible = bool(
        single_side_oblique
        and max_cam_elev_sin >= 0.22
        and top_flat_cnt >= 8
        and w_rad_top >= 0.016
    )

    def _slice_center_xy(s_xy: np.ndarray, *, is_top_slice: bool = False) -> tuple[float, float, float]:
        """Return ``(cx, cy, radial_shift_m)`` with single-side front-shell half-thickness compensation."""
        if not single_side_oblique:
            x_lo, x_hi = _fast_quantiles_1d(s_xy[:, 0], (0.04, 0.96))
            y_lo, y_hi = _fast_quantiles_1d(s_xy[:, 1], (0.04, 0.96))
            return 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi), 0.0
        s_back, s_front = _fast_quantiles_1d(s_xy @ u_cam, (0.04, 0.96))
        p_lo, p_hi = _fast_quantiles_1d(s_xy @ v_perp, (0.04, 0.96))
        w_rad = max(0.0, s_front - s_back)
        w_perp = max(0.008, p_hi - p_lo)
        p_mid = 0.5 * (p_lo + p_hi)
        s_mid_raw = 0.5 * (s_front + s_back)

        # Estimate true front-to-back radial thickness `d_est` for this slice
        flat_top_spans_slice = bool(
            elevated_top_visible and (w_perp <= 1.25 * max(w_perp_top, 0.012))
        )
        if is_top_slice:
            if flat_top_spans_slice:
                # Directly observed flat horizontal top face (exact radial depth for cartons & cylinders)
                d_est = min(w_perp, max(w_rad_top, 0.012))
            elif w_rad < 0.55 * w_perp and w_perp <= 0.11:
                # Grazing/tilted top cap where back lip is self-occluded
                d_est = min(w_perp, 0.095)
            else:
                d_est = w_rad
        elif flat_top_spans_slice:
            # Straight carton or cylinder whose horizontal top face directly reveals true front-to-back depth
            d_est = min(w_perp, max(w_rad_top, 0.012))
        elif elevated_top_visible and w_perp > 1.25 * max(w_perp_top, 0.015):
            # Tapered bottle body wider than neck/cap -> symmetric circular cross-section
            d_est = min(w_perp, 0.11)
        else:
            d_est = min(w_perp, 0.095)

        if w_rad < 0.85 * d_est:
            s_ctr = s_front - 0.5 * d_est
            shift_m = abs(s_ctr - s_mid_raw)
        else:
            s_ctr = s_mid_raw
            shift_m = 0.0
        pt_ctr = s_ctr * u_cam + p_mid * v_perp
        return float(pt_ctr[0]), float(pt_ctr[1]), float(shift_m)

    # Partition visible shaft into horizontal Z-slices and fit 3D centerline
    z_slice_lo = max(sup_z + 0.008, z_p05)
    z_slice_hi = z_p95
    z_obs_span = max(0.0, z_slice_hi - z_slice_lo)
    slices: list[tuple[float, float, float, float]] = []  # (z_k, cx_k, cy_k, weight)
    max_radial_shift = 0.0

    if z_obs_span >= 0.030:
        n_bins = 5 if z_obs_span >= 0.090 else 3
        edges = np.linspace(z_slice_lo, z_slice_hi + 1e-6, n_bins + 1)
        for bi in range(n_bins):
            sel = (z >= edges[bi]) & (z < edges[bi + 1])
            cnt = int(np.sum(sel))
            if cnt < 6:
                continue
            is_top_bin = bi == (n_bins - 1)
            cx_k, cy_k, sh_k = _slice_center_xy(xy[sel], is_top_slice=is_top_bin)
            max_radial_shift = max(max_radial_shift, sh_k)
            z_k = float(_fast_quantiles_1d(z[sel], (0.5,))[0])
            # Slightly upweight lowest visible shaft slice (closest to true support contact) & full top disk
            w_k = float(math.sqrt(cnt)) * (1.25 if bi == 0 else (1.15 if is_top_bin else 1.0))
            slices.append((z_k, cx_k, cy_k, w_k))

    if len(slices) >= 2 and (slices[-1][0] - slices[0][0]) >= 0.028:
        zs_arr = np.array([s[0] - sup_z for s in slices], dtype=np.float64)
        xs_arr = np.array([s[1] for s in slices], dtype=np.float64)
        ys_arr = np.array([s[2] for s in slices], dtype=np.float64)
        ws_arr = np.array([s[3] for s in slices], dtype=np.float64)
        w_sum = float(np.sum(ws_arr))
        z_bar = float(np.sum(ws_arr * zs_arr) / w_sum)
        x_bar = float(np.sum(ws_arr * xs_arr) / w_sum)
        y_bar = float(np.sum(ws_arr * ys_arr) / w_sum)
        dz_c = zs_arr - z_bar
        denom = float(np.sum(ws_arr * dz_c * dz_c))
        if denom > 1e-6:
            mx = float(np.sum(ws_arr * dz_c * (xs_arr - x_bar)) / denom)
            my = float(np.sum(ws_arr * dz_c * (ys_arr - y_bar)) / denom)
        else:
            mx, my = 0.0, 0.0
        tilt_slope = math.hypot(mx, my)
        if tilt_slope < 0.08:
            # Near-vertical standing shaft (< ~4.5 deg): snap cleanly vertical to prevent extrapolation noise
            mx, my = 0.0, 0.0
            bx, by = x_bar, y_bar
        else:
            if tilt_slope > 0.75:
                scale = 0.75 / tilt_slope
                mx *= scale
                my *= scale
            bx = x_bar - mx * z_bar
            by = y_bar - my * z_bar
    else:
        cx_0, cy_0, sh_0 = _slice_center_xy(xy, is_top_slice=True)
        max_radial_shift = max(max_radial_shift, sh_0)
        bx, by = cx_0, cy_0
        mx, my = 0.0, 0.0

    ax_norm = math.sqrt(mx * mx + my * my + 1.0)
    axis_xyz = (
        round(mx / ax_norm, 6),
        round(my / ax_norm, 6),
        round(1.0 / ax_norm, 6),
    )
    base_vs_raw = math.hypot(bx - raw_med_x, by - raw_med_y)
    base_vs_top = math.hypot(bx - top_mx, by - top_my)
    parallax_corrected = bool(
        (max_radial_shift >= 0.004)
        or (base_vs_top >= 0.006)
        or (single_side_oblique and base_vs_raw >= 0.004)
    )
    return {
        "base_contact_xy_m": (round(bx, 5), round(by, 5)),
        "standing_axis_xyz": axis_xyz,
        "parallax_corrected": parallax_corrected,
        "slope_xy_per_z": (float(mx), float(my)),
        "is_tall_standing": True,
    }


def project_rgb_mask_to_plane(
    intrinsics_3x3: np.ndarray,
    world_from_camera_4x4: np.ndarray,
    plane_z_m: float,
    *,
    mask_bool_hw: np.ndarray | None = None,
    bbox_xyxy: Sequence[float] | None = None,
    pixel_uv: Sequence[float] | None = None,
    rgb_u8: np.ndarray | None = None,
    min_downward_cos: float = 0.20,
    max_range_m: float = 8.0,
) -> dict[str, Any]:
    """Intersect calibrated camera rays for a 2D mask/bbox/pixel with horizontal plane ``z = plane_z_m``.

    Strictly zero-depth-fabrication primitive for RGB-only calibrated overhead/wrist cameras:
    computes exact XY footprint and centroid on the known plane and labels provenance explicitly as
    ``depth_source="calibrated_rgb_ray_plane"`` with ``fabricated_depth=False``. Fails closed when
    rays are parallel to or pointing away from the plane.
    """
    K = np.asarray(intrinsics_3x3, dtype=np.float64).reshape(3, 3)
    T = np.asarray(world_from_camera_4x4, dtype=np.float64).reshape(4, 4)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if not (math.isfinite(fx) and math.isfinite(fy) and abs(fx) > 1e-6 and abs(fy) > 1e-6):
        return {
            "valid": False,
            "reason": "invalid_camera_intrinsics",
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
        }
    pz = float(plane_z_m)
    if not math.isfinite(pz):
        return {
            "valid": False,
            "reason": "non_finite_plane_z",
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
        }

    rgb_samples: np.ndarray | None = None
    if mask_bool_hw is not None:
        m_arr = np.asarray(mask_bool_hw, dtype=bool)
        if m_arr.ndim != 2:
            return {
                "valid": False,
                "reason": "mask_must_be_2d",
                "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False,
            }
        vs_i, us_i = np.nonzero(m_arr)
        if len(us_i) == 0:
            return {
                "valid": False,
                "reason": "empty_mask",
                "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False,
            }
        if len(us_i) > 4096:
            step = max(1, len(us_i) // 4096)
            us_i = us_i[::step]
            vs_i = vs_i[::step]
        us = us_i.astype(np.float64)
        vs = vs_i.astype(np.float64)
        if rgb_u8 is not None:
            rgb_arr = np.asarray(rgb_u8, dtype=np.uint8)
            if rgb_arr.ndim == 3 and rgb_arr.shape[:2] == m_arr.shape:
                rgb_samples = rgb_arr[vs_i, us_i]
    elif pixel_uv is not None and len(pixel_uv) >= 2:
        us = np.array([float(pixel_uv[0])], dtype=np.float64)
        vs = np.array([float(pixel_uv[1])], dtype=np.float64)
        if rgb_u8 is not None:
            rgb_arr = np.asarray(rgb_u8, dtype=np.uint8)
            if rgb_arr.ndim == 3:
                vi = int(np.clip(round(vs[0]), 0, rgb_arr.shape[0] - 1))
                ui = int(np.clip(round(us[0]), 0, rgb_arr.shape[1] - 1))
                rgb_samples = rgb_arr[vi : vi + 1, ui : ui + 1].reshape(-1, 3)
    elif bbox_xyxy is not None and len(bbox_xyxy) == 4:
        x0, y0, x1, y1 = (float(v) for v in bbox_xyxy)
        if x1 <= x0 or y1 <= y0:
            return {
                "valid": False,
                "reason": "degenerate_bbox",
                "depth_source": "calibrated_rgb_ray_plane",
                "fabricated_depth": False,
            }
        nx_b = max(4, min(32, int(round(x1 - x0)) + 1))
        ny_b = max(4, min(32, int(round(y1 - y0)) + 1))
        ug, vg = np.meshgrid(np.linspace(x0, x1, nx_b), np.linspace(y0, y1, ny_b))
        us = ug.ravel()
        vs = vg.ravel()
        if rgb_u8 is not None:
            rgb_arr = np.asarray(rgb_u8, dtype=np.uint8)
            if rgb_arr.ndim == 3:
                ui_b = np.clip(np.round(us).astype(int), 0, rgb_arr.shape[1] - 1)
                vi_b = np.clip(np.round(vs).astype(int), 0, rgb_arr.shape[0] - 1)
                rgb_samples = rgb_arr[vi_b, ui_b]
    else:
        return {
            "valid": False,
            "reason": "no_mask_bbox_or_pixel_input",
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
        }

    R_wc = T[:3, :3]
    o_w = T[:3, 3]
    d_c = np.column_stack([(us - cx) / fx, (vs - cy) / fy, np.ones(len(us), dtype=np.float64)])
    d_w = d_c @ R_wc.T
    d_norm = np.linalg.norm(d_w, axis=1)
    dz = d_w[:, 2]
    delta_z = pz - float(o_w[2])
    safe_dz = np.where(np.abs(dz) > 1e-8, dz, 1.0)
    t_vals = np.where(np.abs(dz) > 1e-8, delta_z / safe_dz, -1.0)
    cos_inc = np.abs(dz) / np.maximum(d_norm, 1e-9)
    valid = (np.abs(dz) > 1e-8) & (t_vals >= 0.02) & (t_vals <= float(max_range_m)) & (cos_inc >= float(min_downward_cos))
    n_val = int(np.sum(valid))
    if n_val == 0 or (len(us) > 1 and n_val < int(math.ceil(0.5 * len(us)))):
        return {
            "valid": False,
            "reason": "ray_plane_grazing_or_behind_camera",
            "depth_source": "calibrated_rgb_ray_plane",
            "fabricated_depth": False,
            "assumed_plane_z_m": round(pz, 5),
        }

    pts_w = o_w[None, :] + t_vals[valid, None] * d_w[valid]
    if n_val >= 12:
        qx_lo, qx_hi = _fast_quantiles_1d(pts_w[:, 0], (0.02, 0.98))
        qy_lo, qy_hi = _fast_quantiles_1d(pts_w[:, 1], (0.02, 0.98))
        cx_w = 0.5 * (qx_lo + qx_hi)
        cy_w = 0.5 * (qy_lo + qy_hi)
        dx_w = max(0.012, qx_hi - qx_lo)
        dy_w = max(0.012, qy_hi - qy_lo)
    else:
        qx_lo, qx_hi = float(pts_w[:, 0].min()), float(pts_w[:, 0].max())
        qy_lo, qy_hi = float(pts_w[:, 1].min()), float(pts_w[:, 1].max())
        cx_w = float(np.mean(pts_w[:, 0]))
        cy_w = float(np.mean(pts_w[:, 1]))
        dx_w = max(0.016, qx_hi - qx_lo)
        dy_w = max(0.016, qy_hi - qy_lo)

    yaw_rad = 0.0
    if n_val >= 4:
        centered = pts_w[:, :2] - np.array([cx_w, cy_w], dtype=np.float64)
        cov = np.cov(centered.T)
        if np.isfinite(cov).all():
            _, evecs = np.linalg.eigh(cov)
            maj = evecs[:, 1]
            yaw_rad = float(math.atan2(float(maj[1]), float(maj[0])))

    if rgb_samples is not None and len(rgb_samples) > 0:
        valid_rgb = rgb_samples[valid] if len(rgb_samples) == len(valid) else rgb_samples
        mean_lab, lab_hist = _fast_lab_signature(valid_rgb)
    else:
        mean_lab = (128.0, 128.0, 128.0)
        lab_hist = tuple(0.0 for _ in range(24))

    return {
        "valid": True,
        "center_xyz_m": (round(cx_w, 5), round(cy_w, 5), round(pz, 5)),
        "center_xy_m": (round(cx_w, 5), round(cy_w, 5)),
        "extents_xy_m": (round(dx_w, 5), round(dy_w, 5)),
        "yaw_rad": round(yaw_rad, 6),
        "bounds_xy_m": (round(qx_lo, 5), round(qx_hi, 5), round(qy_lo, 5), round(qy_hi, 5)),
        "assumed_plane_z_m": round(pz, 5),
        "pixel_count": int(n_val),
        "mean_lab": mean_lab,
        "lab_hist": lab_hist,
        "depth_source": "calibrated_rgb_ray_plane",
        "fabricated_depth": False,
        "reason": "calibrated_rgb_ray_plane_projected",
    }


def deduplicate_cavity_entities_3d(
    entities: Mapping[str, ObjectState3D],
    *,
    dedup_radius_m: float = 0.045,
    max_z_gap_m: float = 0.14,
) -> tuple[dict[str, ObjectState3D], list[dict[str, Any]]]:
    """Label-agnostic cross-camera 3D spatial deduplication inside a registered receptacle cavity.

    Merges duplicate detections/entities within ``dedup_radius_m`` (default 4.5 cm) regardless of
    label or source camera, strictly preserving full RGB-D 3D height/Z over RGB-only ray-plane
    projections (zero depth fabrication) while fusing camera provenance and refined overhead XY.
    """
    from dataclasses import replace as _dc_replace

    if len(entities) <= 1:
        return dict(entities), []

    rad = max(0.0, float(dedup_radius_m))
    z_gap = max(0.02, float(max_z_gap_m))

    def _is_rgb_plane(st: ObjectState3D) -> bool:
        return str(st.metrics.get("depth_source", "")) == "calibrated_rgb_ray_plane" or (
            "calibrated_rgb_ray_plane" in st.provenance_sources and int(st.voxel_count) == 0
        )

    def _priority(item: tuple[str, ObjectState3D]) -> tuple[int, int, int, int, str]:
        eid, st = item
        has_real_3d = 0 if not _is_rgb_plane(st) else 1
        vis_rank = 0 if st.visibility == "verified" else 1
        named_rank = 0 if not _is_anonymous_entity_id(eid) else 1
        ev_score = -(int(st.voxel_count) * 10 + int(st.metrics.get("point_count", 0)) + int(st.metrics.get("ray_plane_pixel_count", 0)))
        return (has_real_3d, vis_rank, named_rank, ev_score, str(eid))

    ordered = sorted(entities.items(), key=_priority)
    kept: list[tuple[str, ObjectState3D]] = []
    merges: list[dict[str, Any]] = []

    for eid, st in ordered:
        c_b = st.obb.center_xyz_m
        b_rgb = _is_rgb_plane(st)
        matched_idx: int | None = None
        best_d = rad + 1e-9
        for idx_k, (kid, kst) in enumerate(kept):
            c_a = kst.obb.center_xyz_m
            d_xy = math.hypot(float(c_a[0]) - float(c_b[0]), float(c_a[1]) - float(c_b[1]))
            if d_xy > rad:
                continue
            a_rgb = _is_rgb_plane(kst)
            if not (a_rgb or b_rgb):
                # Two full 3D RGB-D clusters that share an observing camera are already disjoint 3D point clouds
                # (e.g., touching 4 cm cubes unmerged by crowded-pile segmentation) — only deduplicate across
                # disjoint camera sets or when at least one detection is a calibrated RGB ray-plane projection!
                a_cams = set(kst.observing_camera_ids)
                b_cams = set(st.observing_camera_ids)
                if a_cams and b_cams and (a_cams & b_cams):
                    continue
                if abs(float(c_a[2]) - float(c_b[2])) > z_gap:
                    continue
            if d_xy < best_d:
                best_d = d_xy
                matched_idx = idx_k

        if matched_idx is None:
            kept.append((str(eid), st))
            continue

        kid, kst = kept[matched_idx]
        a_rgb = _is_rgb_plane(kst)
        merged_cams = tuple(dict.fromkeys((*kst.observing_camera_ids, *st.observing_camera_ids)))
        merged_prov = tuple(dict.fromkeys((*kst.provenance_sources, *st.provenance_sources, "cavity_deduplicated")))
        merged_cont = tuple(sorted(set((*kst.contained_in, *st.contained_in))))
        prev_dedup = list(kst.metrics.get("deduplicated_entity_ids", []))
        if str(eid) not in prev_dedup and str(eid) != str(kid):
            prev_dedup.append(str(eid))
        new_metrics = {
            **dict(kst.metrics),
            "deduplicated_entity_ids": prev_dedup,
            "deduplicated_count": len(prev_dedup),
        }
        new_obb = kst.obb
        if a_rgb and b_rgb:
            # Weighted XY average of two calibrated RGB ray-plane detections
            wa = float(max(1, int(kst.metrics.get("ray_plane_pixel_count", 1))))
            wb = float(max(1, int(st.metrics.get("ray_plane_pixel_count", 1))))
            mx = (wa * kst.obb.center_xyz_m[0] + wb * st.obb.center_xyz_m[0]) / (wa + wb)
            my = (wa * kst.obb.center_xyz_m[1] + wb * st.obb.center_xyz_m[1]) / (wa + wb)
            new_obb = OrientedBox3D(
                center_xyz_m=(round(mx, 5), round(my, 5), kst.obb.center_xyz_m[2]),
                extents_xyz_m=kst.obb.extents_xyz_m,
                rotation_3x3=kst.obb.rotation_3x3,
                principal_axis_xyz=kst.obb.principal_axis_xyz,
                up_alignment_cos=kst.obb.up_alignment_cos,
            )
            new_metrics["ray_plane_pixel_count"] = int(wa + wb)
        elif (not a_rgb) and b_rgb:
            # Full RGB-D entity keeps real 3D Z & extents; records refined overhead RGB XY
            new_metrics["overhead_rgb_refined_xy_m"] = [
                round(float(st.obb.center_xyz_m[0]), 5),
                round(float(st.obb.center_xyz_m[1]), 5),
            ]
            new_metrics["overhead_rgb_camera_ids"] = list(st.observing_camera_ids)

        kept[matched_idx] = (
            kid,
            _dc_replace(
                kst,
                obb=new_obb,
                observing_camera_ids=merged_cams,
                provenance_sources=merged_prov,
                contained_in=merged_cont,
                metrics=new_metrics,
            ),
        )
        merges.append(
            {
                "kept_entity_id": str(kid),
                "dropped_entity_id": str(eid),
                "distance_xy_m": round(float(best_d), 5),
                "kept_cameras": list(kst.observing_camera_ids),
                "dropped_cameras": list(st.observing_camera_ids),
            }
        )

    return {kid: kst for kid, kst in kept}, merges


def _unmerge_crowded_pile_cluster(
    pts_w: np.ndarray,
    rgb_u8: np.ndarray,
    cam_indices: np.ndarray,
    *,
    cell_m: float = 0.006,
    min_cluster_points: int = 16,
    min_span_m: float = 0.072,
    max_span_m: float | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None:
    """Split a merged crowded-pile 3D cluster into individual touching objects without over-splitting single solids.

    Combines two physical cues on a fine top-surface 2D XY height + CIE-Lab grid:
      1. Core-seeded chromatic + height-step separation (splits touching objects of distinct Lab chroma
         or distinct flat top elevations while remaining immune to side-wall shading and anti-aliased seams);
      2. Same-color height-valley / multi-dome downhill watershed (splits touching same-color rounded/domed
         objects separated by an explicit >= 8 mm vertical valley or XY pinch).

    Strict anti-over-segmentation guards reject any split that yields thin strips (< 18 mm minor extent),
    concentric caps/necks (< 22 mm XY centroid separation), or noisy low-contrast textures.
    """
    eff_min_pts = max(10, int(min_cluster_points))
    if len(pts_w) < max(24, 2 * eff_min_pts):
        return None
    xy = pts_w[:, :2]
    z = pts_w[:, 2]
    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    span_x = x_max - x_min
    span_y = y_max - y_min
    max_s = max(span_x, span_y)
    if max_s < float(min_span_m) or min(span_x, span_y) < 0.022:
        return None
    if max_span_m is not None and max_s > float(max_span_m):
        return None

    pitch = max(0.0055, min(0.006, float(cell_m)), max_s / 44.0)
    nx = max(4, min(48, int(math.floor(span_x / pitch)) + 1))
    ny = max(4, min(48, int(math.floor(span_y / pitch)) + 1))
    ix = np.clip(np.floor((xy[:, 0] - x_min) / pitch).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((xy[:, 1] - y_min) / pitch).astype(np.int32), 0, ny - 1)

    z_grid = np.full((ny, nx), -np.inf, dtype=np.float64)
    np.maximum.at(z_grid, (iy, ix), z)
    occ_raw = np.isfinite(z_grid)
    if int(occ_raw.sum()) < 10:
        return None

    # Compute top-surface CIE-Lab mean per cell (within 12 mm of local z_max to avoid dark side-wall shadows)
    pt_zmax = z_grid[iy, ix]
    top_sel = (pt_zmax - z) <= 0.012
    if not np.any(top_sel):
        top_sel = np.ones(len(pts_w), dtype=bool)
    lab_top = cv2.cvtColor(
        np.ascontiguousarray(rgb_u8[top_sel], dtype=np.uint8).reshape(1, -1, 3),
        cv2.COLOR_RGB2LAB,
    ).reshape(-1, 3).astype(np.float64)
    lab_sum = np.zeros((ny, nx, 3), dtype=np.float64)
    lab_cnt = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(lab_sum, (iy[top_sel], ix[top_sel]), lab_top)
    np.add.at(lab_cnt, (iy[top_sel], ix[top_sel]), 1)
    has_lab = lab_cnt > 0
    lab_mean = np.zeros((ny, nx, 3), dtype=np.float64)
    lab_mean[has_lab] = lab_sum[has_lab] / lab_cnt[has_lab, None]

    # Close 1-cell interior stride subsampling holes via vectorized 3x3 neighbor average (zero Python per-hole loop!)
    occ = ndimage.binary_closing(occ_raw, structure=np.ones((3, 3), dtype=bool))
    holes = occ & (~occ_raw)
    if np.any(holes):
        k3 = np.ones((3, 3), dtype=np.float64)
        occ_f = occ_raw.astype(np.float64)
        cnt_z = ndimage.convolve(occ_f, k3, mode="constant", cval=0.0)
        sum_z = ndimage.convolve(np.where(occ_raw, z_grid, 0.0), k3, mode="constant", cval=0.0)
        fill_ok = holes & (cnt_z > 0.5)
        if np.any(fill_ok):
            z_grid[fill_ok] = sum_z[fill_ok] / cnt_z[fill_ok]
            has_l_f = has_lab.astype(np.float64)
            cnt_l = ndimage.convolve(has_l_f, k3, mode="constant", cval=0.0)
            fill_l = fill_ok & (cnt_l > 0.5)
            if np.any(fill_l):
                for ch_i in range(3):
                    sum_l = ndimage.convolve(np.where(has_lab, lab_mean[:, :, ch_i], 0.0), k3, mode="constant", cval=0.0)
                    lab_mean[fill_l, ch_i] = sum_l[fill_l] / cnt_l[fill_l]
                has_lab[fill_l] = True
        bad_h = holes & (~fill_ok)
        if np.any(bad_h):
            occ[bad_h] = False

    # Reject hollow annular rings (bowls/cups/bins whose interior floor is below foreground threshold)
    filled_occ = ndimage.binary_fill_holes(occ)
    interior_void = filled_occ & (~occ)
    if int(np.sum(interior_void)) >= max(4, int(0.18 * int(np.sum(filled_occ)))):
        return None

    # Cue 1: 4-neighbor top-surface chroma-Lab & height-step boundary detection
    max_dlab = np.zeros((ny, nx), dtype=np.float64)
    max_dz = np.zeros((ny, nx), dtype=np.float64)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0_s, r1_s = max(0, -dr), ny - max(0, dr)
        c0_s, c1_s = max(0, -dc), nx - max(0, dc)
        r0_n, r1_n = max(0, dr), ny - max(0, -dr)
        c0_n, c1_n = max(0, dc), nx - max(0, -dc)
        both = occ[r0_s:r1_s, c0_s:c1_s] & occ[r0_n:r1_n, c0_n:c1_n]
        if not np.any(both):
            continue
        z_s = z_grid[r0_s:r1_s, c0_s:c1_s]
        z_n = z_grid[r0_n:r1_n, c0_n:c1_n]
        dz_b = np.abs(z_s[both] - z_n[both])
        l_s = lab_mean[r0_s:r1_s, c0_s:c1_s]
        l_n = lab_mean[r0_n:r1_n, c0_n:c1_n]
        dl_b = l_s[both] - l_n[both]
        # OpenCV Lab uint8: L_u8 = 2.55*L_cie; weight L lightly for shadow invariance
        dlab_b = np.sqrt(0.06 * (dl_b[:, 0] ** 2) + (dl_b[:, 1] ** 2) + (dl_b[:, 2] ** 2))
        cur_dz = max_dz[r0_s:r1_s, c0_s:c1_s]
        cur_dlab = max_dlab[r0_s:r1_s, c0_s:c1_s]
        cur_dz[both] = np.maximum(cur_dz[both], dz_b)
        cur_dlab[both] = np.maximum(cur_dlab[both], dlab_b)

    core = occ & (max_dlab < 18.0) & (max_dz < 0.012)
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    core_lbl, n_core = ndimage.label(core, structure=struct4)

    reg_grid = np.zeros((ny, nx), dtype=np.int32)
    valid_cores: list[int] = []
    if n_core >= 2:
        c_counts = np.bincount(core_lbl.ravel())
        valid_cores = [int(cid) for cid in range(1, len(c_counts)) if int(c_counts[cid]) >= 3]
        if len(valid_cores) > 16:
            valid_cores.sort(key=lambda cid: int(c_counts[cid]), reverse=True)
            valid_cores = valid_cores[:16]

    if len(valid_cores) >= 2:
        # Multi-source priority expansion seeded ONLY from core frontier cells adjacent to unassigned `occ` (~5x faster!)
        seed_lab: dict[int, np.ndarray] = {}
        seed_z: dict[int, float] = {}
        heap: list[tuple[float, int, int, int]] = []
        best_cost = np.full((ny, nx), np.inf, dtype=np.float64)
        non_core_occ = occ & (~core)
        has_non_core_nbr = ndimage.binary_dilation(non_core_occ, structure=np.ones((3, 3), dtype=bool))
        for new_id, old_cid in enumerate(valid_cores, start=1):
            cmask = core_lbl == old_cid
            reg_grid[cmask] = new_id
            seed_lab[new_id] = lab_mean[cmask].mean(axis=0)
            seed_z[new_id] = float(np.median(z_grid[cmask]))
            best_cost[cmask] = 0.0
            frontier = cmask & has_non_core_nbr
            rs, cs = np.nonzero(frontier)
            for r_i, c_i in zip(rs.tolist(), cs.tolist()):
                heapq.heappush(heap, (0.0, new_id, r_i, c_i))

        nbrs8 = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))
        while heap:
            cost, lid, r_i, c_i = heapq.heappop(heap)
            if cost > best_cost[r_i, c_i] + 1e-12:
                continue
            s_lab = seed_lab[lid]
            s_z = seed_z[lid]
            for dr, dc, step_w in nbrs8:
                nr, nc = r_i + dr, c_i + dc
                if not (0 <= nr < ny and 0 <= nc < nx) or not occ[nr, nc]:
                    continue
                if reg_grid[nr, nc] == lid and best_cost[nr, nc] == 0.0:
                    continue
                dl_v = lab_mean[nr, nc] - s_lab
                dlab_v = math.sqrt(0.06 * dl_v[0] * dl_v[0] + dl_v[1] * dl_v[1] + dl_v[2] * dl_v[2])
                dz_v = abs(float(z_grid[nr, nc]) - s_z)
                ncost = cost + 0.35 * step_w + (dlab_v / 14.0) + (dz_v / 0.014)
                if ncost < best_cost[nr, nc]:
                    best_cost[nr, nc] = ncost
                    reg_grid[nr, nc] = lid
                    heapq.heappush(heap, (ncost, lid, nr, nc))

        # Validate & merge adjacent Cue-1 regions that lack genuine chromatic/height separation or real 2D extent
        reg_ids = sorted(int(v) for v in np.unique(reg_grid) if int(v) > 0)
        parent: dict[int, int] = {rid: rid for rid in reg_ids}
        cluster_z_min = float(z.min())

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _reg_stats(rid_set: set[int]) -> dict[str, Any]:
            gmask = np.isin(reg_grid, list(rid_set)) if len(rid_set) > 1 else (reg_grid == next(iter(rid_set)))
            pmask = gmask[iy, ix]
            p_xy = xy[pmask]
            n_pts = int(np.sum(pmask))
            if n_pts < 3:
                return {"n_pts": n_pts, "minor": 0.0, "major": 0.0, "cx": 0.0, "cy": 0.0, "lab_mean": np.zeros(3), "lab_std": 99.0, "z_med": 0.0, "z_iqr": 99.0, "z_min": 0.0}
            e_min, e_maj = _xy_pca_extents(p_xy, pad_m=pitch)
            cx_r, cy_r = float(np.median(p_xy[:, 0])), float(np.median(p_xy[:, 1]))
            l_cells = lab_mean[gmask & has_lab]
            if len(l_cells) > 0:
                l_mu = l_cells.mean(axis=0)
                dl_c = l_cells - l_mu[None, :]
                l_std = float(np.sqrt(np.mean(0.06 * dl_c[:, 0] ** 2 + dl_c[:, 1] ** 2 + dl_c[:, 2] ** 2)))
            else:
                l_mu = np.zeros(3)
                l_std = 99.0
            z_cells = z_grid[gmask]
            q25, q50, q75 = _fast_quantiles_1d(z_cells, (0.25, 0.50, 0.75))
            return {
                "n_pts": n_pts,
                "minor": e_min,
                "major": e_maj,
                "cx": cx_r,
                "cy": cy_r,
                "lab_mean": l_mu,
                "lab_std": l_std,
                "z_med": q50,
                "z_iqr": q75 - q25,
                "z_min": float(np.min(z[pmask])),
            }

        # Iteratively merge pairs that fail contrast / minimum extent / centroid separation guards (cached per root!)
        stats_cache: dict[int, tuple[frozenset[int], dict[str, Any]]] = {}
        for _ in range(len(reg_ids)):
            groups: dict[int, set[int]] = {}
            for rid in reg_ids:
                groups.setdefault(_find(rid), set()).add(rid)
            roots = sorted(groups.keys())
            if len(roots) <= 1:
                break
            stats: dict[int, dict[str, Any]] = {}
            for rt in roots:
                key_s = frozenset(groups[rt])
                cached = stats_cache.get(rt)
                if cached is not None and cached[0] == key_s:
                    stats[rt] = cached[1]
                else:
                    st_val = _reg_stats(groups[rt])
                    stats_cache[rt] = (key_s, st_val)
                    stats[rt] = st_val
            merged_any = False
            # First merge any undersized fragment into its closest neighbor
            for rt in roots:
                st = stats[rt]
                if st["n_pts"] < eff_min_pts or st["minor"] < 0.018 or st["major"] < 0.020:
                    best_other = min(
                        (o for o in roots if o != rt),
                        key=lambda o: math.hypot(st["cx"] - stats[o]["cx"], st["cy"] - stats[o]["cy"]),
                    )
                    parent[_find(rt)] = _find(best_other)
                    merged_any = True
                    break
            if merged_any:
                continue
            # Then verify pairwise separation between every remaining pair
            for i in range(len(roots)):
                for j in range(i + 1, len(roots)):
                    ra, rb = roots[i], roots[j]
                    sa, sb = stats[ra], stats[rb]
                    cdist = math.hypot(sa["cx"] - sb["cx"], sa["cy"] - sb["cy"])
                    dl_ab = sa["lab_mean"] - sb["lab_mean"]
                    dlab_ab = math.sqrt(0.06 * dl_ab[0] ** 2 + dl_ab[1] ** 2 + dl_ab[2] ** 2)
                    color_sep = (dlab_ab >= 24.0) and (dlab_ab >= 1.5 * max(sa["lab_std"], sb["lab_std"], 5.0))
                    dz_ab = abs(sa["z_med"] - sb["z_med"])
                    tall_s, short_s = (sa, sb) if sa["z_med"] >= sb["z_med"] else (sb, sa)
                    # Reject splitting a cantilevered upper branch off a same-color tall post (`short.z_min >> tall.z_min`)
                    not_cantilever_arm = (short_s["z_min"] - tall_s["z_min"]) <= 0.035
                    rel_h = max(tall_s["z_med"] - cluster_z_min, 0.05)
                    height_sep = (
                        (dz_ab >= max(0.018, 0.18 * rel_h))
                        and not_cantilever_arm
                        and (sa["z_iqr"] <= 0.025)
                        and (sb["z_iqr"] <= 0.025)
                    )
                    if cdist < 0.022 or not (color_sep or height_sep):
                        parent[_find(rb)] = _find(ra)
                        merged_any = True
                        break
                if merged_any:
                    break
            if not merged_any:
                break

        # Compact final Cue-1 labels (recover all occupied cells if Cue 1 merged back to a single region)
        remap: dict[int, int] = {}
        new_grid = np.zeros_like(reg_grid)
        for rid in reg_ids:
            root = _find(rid)
            if root not in remap:
                remap[root] = len(remap) + 1
            new_grid[reg_grid == rid] = remap[root]
        if len(remap) <= 1:
            new_grid[occ] = 1
        else:
            unassigned = occ & (new_grid == 0)
            if np.any(unassigned):
                urs, ucs = np.nonzero(unassigned)
                assigned_rs, assigned_cs = np.nonzero(new_grid > 0)
                if len(assigned_rs) > 0:
                    a_rc = np.column_stack([assigned_rs, assigned_cs]).astype(np.float64)
                    u_rc = np.column_stack([urs, ucs]).astype(np.float64)
                    d2 = np.sum((u_rc[:, None, :] - a_rc[None, :, :]) ** 2, axis=2)
                    nearest_a = np.argmin(d2, axis=1)
                    new_grid[urs, ucs] = new_grid[assigned_rs[nearest_a], assigned_cs[nearest_a]]
        reg_grid = new_grid
    else:
        reg_grid[occ] = 1

    # Cue 2: Same-color multi-dome / height-valley downhill watershed on any still-large sub-region
    final_masks: list[np.ndarray] = []
    cue1_ids = sorted(int(v) for v in np.unique(reg_grid) if int(v) > 0)
    nbrs8 = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))

    for cid in cue1_ids:
        sub_occ = reg_grid == cid
        sub_pmask = sub_occ[iy, ix]
        n_sub_pts = int(np.sum(sub_pmask))
        if n_sub_pts < max(24, 2 * eff_min_pts):
            final_masks.append(sub_occ)
            continue
        sub_xy = xy[sub_pmask]
        sub_span = max(float(sub_xy[:, 0].max() - sub_xy[:, 0].min()), float(sub_xy[:, 1].max() - sub_xy[:, 1].min()))
        if sub_span < float(min_span_m):
            final_masks.append(sub_occ)
            continue

        # Normalized Gaussian smoothing of heightfield inside `sub_occ`
        z_fill = np.where(sub_occ, z_grid, 0.0)
        w_num = ndimage.gaussian_filter(z_fill, sigma=0.75, mode="nearest")
        w_den = ndimage.gaussian_filter(sub_occ.astype(np.float64), sigma=0.75, mode="nearest")
        z_smooth = np.where(sub_occ & (w_den > 1e-6), w_num / np.maximum(w_den, 1e-6), -np.inf)

        win = max(3, int(round(0.026 / pitch)) | 1)
        z_dil = ndimage.maximum_filter(z_smooth, size=win, mode="constant", cval=-np.inf)
        is_peak = sub_occ & np.isfinite(z_smooth) & (z_smooth >= (z_dil - 1e-6))
        pk_lbl, n_pk = ndimage.label(is_peak, structure=np.ones((3, 3), dtype=np.int32))
        if n_pk < 2:
            final_masks.append(sub_occ)
            continue

        raw_peaks: list[tuple[float, int, int]] = []
        for pid in range(1, n_pk + 1):
            prs, pcs = np.nonzero(pk_lbl == pid)
            pr = int(round(float(np.mean(prs))))
            pc = int(round(float(np.mean(pcs))))
            if not sub_occ[pr, pc]:
                best_k = int(np.argmax(z_smooth[prs, pcs]))
                pr, pc = int(prs[best_k]), int(pcs[best_k])
            raw_peaks.append((float(z_smooth[pr, pc]), pr, pc))
        raw_peaks.sort(key=lambda item: item[0], reverse=True)

        kept_peaks: list[tuple[float, int, int]] = []
        for pz, pr, pc in raw_peaks:
            ok_peak = True
            for qz, qr, qc in kept_peaks:
                dist_m = math.hypot((pr - qr) * pitch, (pc - qc) * pitch)
                if dist_m < 0.026:
                    ok_peak = False
                    break
                n_samp = max(10, int(round(2.5 * math.hypot(pr - qr, pc - qc))))
                ts = np.linspace(0.0, 1.0, n_samp)
                srs = np.clip(np.rint(pr + ts * (qr - pr)).astype(np.int32), 0, ny - 1)
                scs = np.clip(np.rint(pc + ts * (qc - pc)).astype(np.int32), 0, nx - 1)
                mid_occ = sub_occ[srs[1:-1], scs[1:-1]]
                # Require a continuously observed surface bridge with a genuine >= 9 mm height valley
                # (never split flat boxes across sparse subsampling holes or hollow annular rims!)
                if float(np.mean(mid_occ)) < 0.65:
                    ok_peak = False
                    break
                mid_zs = z_smooth[srs[1:-1][mid_occ], scs[1:-1][mid_occ]]
                if len(mid_zs) < 2:
                    ok_peak = False
                    break
                z_saddle = float(np.min(mid_zs))
                valley_depth = min(pz, qz) - z_saddle
                if valley_depth < 0.009:
                    ok_peak = False
                    break
            if ok_peak:
                kept_peaks.append((pz, pr, pc))
            if len(kept_peaks) >= 12:
                break

        if len(kept_peaks) < 2:
            final_masks.append(sub_occ)
            continue

        # Downhill watershed from surviving dome peaks
        ws_lbl = np.zeros((ny, nx), dtype=np.int32)
        ws_cost = np.full((ny, nx), np.inf, dtype=np.float64)
        ws_heap: list[tuple[float, int, int, int]] = []
        for pid, (_, pr, pc) in enumerate(kept_peaks, start=1):
            ws_lbl[pr, pc] = pid
            ws_cost[pr, pc] = 0.0
            heapq.heappush(ws_heap, (0.0, pid, pr, pc))
        while ws_heap:
            cost, pid, r_i, c_i = heapq.heappop(ws_heap)
            if cost > ws_cost[r_i, c_i] + 1e-12:
                continue
            zc = float(z_smooth[r_i, c_i])
            for dr, dc, step_w in nbrs8:
                nr, nc = r_i + dr, c_i + dc
                if not (0 <= nr < ny and 0 <= nc < nx) or not sub_occ[nr, nc]:
                    continue
                zn = float(z_smooth[nr, nc])
                uphill = max(0.0, zn - zc)
                ncost = cost + 12.0 * uphill + 0.0015 * step_w
                if ncost < ws_cost[nr, nc]:
                    ws_cost[nr, nc] = ncost
                    ws_lbl[nr, nc] = pid
                    heapq.heappush(ws_heap, (ncost, pid, nr, nc))

        valid_pids: list[int] = []
        for pid in range(1, len(kept_peaks) + 1):
            bmask = ws_lbl == pid
            bpmask = bmask[iy, ix]
            if int(np.sum(bpmask)) < eff_min_pts:
                continue
            e_min, e_maj = _xy_pca_extents(xy[bpmask], pad_m=pitch)
            if e_min >= 0.018 and e_maj >= 0.020:
                valid_pids.append(pid)

        if len(valid_pids) < 2:
            final_masks.append(sub_occ)
            continue

        # Reassign any unassigned/invalid cells in `sub_occ` to nearest valid peak
        valid_set = set(valid_pids)
        orphans = sub_occ & (~np.isin(ws_lbl, valid_pids))
        if np.any(orphans):
            ors, ocs = np.nonzero(orphans)
            pk_rc = np.array([(kept_peaks[p - 1][1], kept_peaks[p - 1][2]) for p in valid_pids], dtype=np.float64)
            o_rc = np.column_stack([ors, ocs]).astype(np.float64)
            d2 = np.sum((o_rc[:, None, :] - pk_rc[None, :, :]) ** 2, axis=2)
            nearest = np.argmin(d2, axis=1)
            for k_i, (r_o, c_o) in enumerate(zip(ors.tolist(), ocs.tolist())):
                ws_lbl[r_o, c_o] = valid_pids[int(nearest[k_i])]

        for pid in valid_pids:
            final_masks.append(ws_lbl == pid)

    if len(final_masks) < 2:
        return None

    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for fmask in final_masks:
        psel = fmask[iy, ix]
        if int(np.sum(psel)) >= eff_min_pts:
            parts.append((pts_w[psel], rgb_u8[psel], cam_indices[psel]))
    if len(parts) < 2:
        return None
    return parts


def _cluster_mask_free_3d(
    pts_w: np.ndarray,
    rgb_u8: np.ndarray,
    cam_indices: np.ndarray,
    *,
    voxel_size_m: float = 0.008,
    min_cluster_points: int = 16,
    max_entities: int = 32,
    views: Sequence[CalibratedViewAdapter] | None = None,
    sub_rc: np.ndarray | None = None,
    view_sub_shapes: Sequence[tuple[int, int]] | None = None,
    unmerge_crowded_clusters: str | bool = "auto",
    receptacle_bounds_xy: Sequence[tuple[float, float, float, float]] = (),
) -> list[dict[str, Any]]:
    """Fast 2D-XY column connected-component clustering with vertical air-gap & concave-cavity splitting.

    Grouping in 2D XY avoids splitting steep vertical box walls or concave bowl rims caused by
    oblique RGB-D depth stepping, while image-space scanline bridging prevents oblique viewing
    angles from slicing a continuous flat/sloped top face into thin parallel strips without ever
    bridging across background gaps or vertical air gaps.
    """
    if len(pts_w) < min_cluster_points:
        return []
    xy = pts_w[:, :2]
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span_xy = np.maximum(xy_max - xy_min, 1e-4)
    eff_cell = max(float(voxel_size_m), float(span_xy[0]) / 160.0, float(span_xy[1]) / 160.0)

    ix = np.floor((xy[:, 0] - xy_min[0]) / eff_cell).astype(np.int32)
    iy = np.floor((xy[:, 1] - xy_min[1]) / eff_cell).astype(np.int32)
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    grid_2d = np.zeros((ny, nx), dtype=bool)
    grid_2d[iy, ix] = True

    # Image-space oblique scanline bridging: connect consecutive foreground pixels in the
    # same camera grid whose 3D horizontal step exceeds `eff_cell` (<= 30 mm) while remaining
    # vertically smooth (|dz| <= 18 mm). Never bridges across background tabletop pixels or Z air gaps.
    if sub_rc is not None and view_sub_shapes is not None and len(sub_rc) == len(pts_w):
        max_bridge_xy = min(0.032, max(0.024, eff_cell * 3.5))
        min_bridge_xy = eff_cell * 0.90
        max_bridge_dz = 0.018
        for cidx, (hs, ws) in enumerate(view_sub_shapes):
            if hs < 2 or ws < 2:
                continue
            sel = np.flatnonzero(cam_indices == cidx)
            if len(sel) < 2:
                continue
            rc_c = sub_rc[sel]
            idx_map = np.full((hs, ws), -1, dtype=np.int32)
            idx_map[rc_c[:, 0], rc_c[:, 1]] = sel
            for a_mat, b_mat in (
                (idx_map[:-1, :], idx_map[1:, :]),
                (idx_map[:, :-1], idx_map[:, 1:]),
            ):
                both = (a_mat >= 0) & (b_mat >= 0)
                if not np.any(both):
                    continue
                ia = a_mat[both]
                ib = b_mat[both]
                dp = pts_w[ib] - pts_w[ia]
                abs_dz = np.abs(dp[:, 2])
                dist_xy = np.hypot(dp[:, 0], dp[:, 1])
                ok = (dist_xy > min_bridge_xy) & (dist_xy <= max_bridge_xy) & (abs_dz <= max_bridge_dz)
                if not np.any(ok):
                    continue
                pa = xy[ia[ok]]
                pb = xy[ib[ok]]
                for alpha in (0.25, 0.50, 0.75):
                    mid = pa + alpha * (pb - pa)
                    mx = np.clip(np.floor((mid[:, 0] - xy_min[0]) / eff_cell).astype(np.int32), 0, nx - 1)
                    my = np.clip(np.floor((mid[:, 1] - xy_min[1]) / eff_cell).astype(np.int32), 0, ny - 1)
                    grid_2d[my, mx] = True

    lbl_2d, n_comp = ndimage.label(grid_2d, structure=np.ones((3, 3), dtype=np.int32))
    if n_comp == 0:
        return []

    pt_labels = lbl_2d[iy, ix]
    counts = np.bincount(pt_labels)
    valid_ids = [int(cid) for cid in range(1, len(counts)) if int(counts[cid]) >= int(min_cluster_points)]
    valid_ids.sort(key=lambda cid: int(counts[cid]), reverse=True)
    valid_ids = valid_ids[:max_entities]
    if not valid_ids:
        return []

    # Single O(N log N) sort partitions all candidate clusters without N_clusters full scans
    order = np.argsort(pt_labels, kind="mergesort")
    sorted_lbl = pt_labels[order]
    starts = np.searchsorted(sorted_lbl, valid_ids, side="left")
    ends = np.searchsorted(sorted_lbl, valid_ids, side="right")

    unmerge_mode = _normalize_unmerge_mode(unmerge_crowded_clusters)
    rec_boxes = tuple(tuple(float(v) for v in b[:4]) for b in (receptacle_bounds_xy or ()))

    def _in_any_receptacle(sub_pts: np.ndarray) -> bool:
        if not rec_boxes or len(sub_pts) == 0:
            return False
        mx = float(np.median(sub_pts[:, 0]))
        my = float(np.median(sub_pts[:, 1]))
        for rx0, rx1, ry0, ry1 in rec_boxes:
            if (rx0 - 0.005) <= mx <= (rx1 + 0.005) and (ry0 - 0.005) <= my <= (ry1 + 0.005):
                return True
        return False

    def _maybe_unmerge_span_bounds(sub_pts: np.ndarray, *, inside_cavity: bool = False) -> tuple[float, float | None] | None:
        if unmerge_mode == "off":
            return None
        in_rec = inside_cavity or _in_any_receptacle(sub_pts)
        if unmerge_mode == "receptacles":
            return (0.062, 0.85) if in_rec else None
        if unmerge_mode == "always":
            return (0.062, 0.85)
        # "auto": tight threshold inside receptacles/cavities, conservative tabletop span cap (skip giant room walls!)
        return (0.062, 0.70) if in_rec else (0.075, 0.45)

    unmerge_t0 = time.perf_counter()
    unmerge_auto_budget_s = 0.022
    unmerge_calls_done = 0

    def _run_unmerge_guarded(
        sub_pts: np.ndarray,
        sub_rgb: np.ndarray,
        sub_cam_idx: np.ndarray,
        *,
        min_pts: int,
        inside_cavity: bool,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None:
        nonlocal unmerge_calls_done
        bounds = _maybe_unmerge_span_bounds(sub_pts, inside_cavity=inside_cavity)
        if bounds is None:
            return None
        if unmerge_mode == "auto":
            elapsed_u = time.perf_counter() - unmerge_t0
            budget_u = unmerge_auto_budget_s * (1.5 if inside_cavity else 1.0)
            if unmerge_calls_done >= 1 and elapsed_u >= budget_u:
                return None
        unmerge_calls_done += 1
        min_sp, max_sp = bounds
        return _unmerge_crowded_pile_cluster(
            sub_pts,
            sub_rgb,
            sub_cam_idx,
            cell_m=eff_cell,
            min_cluster_points=min_pts,
            min_span_m=min_sp,
            max_span_m=max_sp,
        )

    def _emit_with_cavity(
        sub_pts: np.ndarray,
        sub_rgb: np.ndarray,
        sub_cam_idx: np.ndarray,
        *,
        base_prov: tuple[str, ...],
        precomputed_cavity: tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray]]] | None = None,
    ) -> None:
        c_cams = np.unique(sub_cam_idx)
        if precomputed_cavity is not None:
            cavity, children = precomputed_cavity
        else:
            cavity, children = _detect_cavity_and_interior_split(sub_pts, sub_rgb, cell_m=max(0.008, eff_cell))
        keep_mask = cavity.pop("_container_keep_mask", None)
        if keep_mask is not None and int(np.sum(keep_mask)) >= min_cluster_points:
            clusters.append(
                {
                    "pts_w": sub_pts[keep_mask],
                    "rgb_u8": sub_rgb[keep_mask],
                    "cam_indices": c_cams,
                    "entity_id_hint": None,
                    "provenance": base_prov,
                    "cavity": cavity,
                }
            )
            for ch_pts, ch_rgb in children:
                unm_parts = _run_unmerge_guarded(
                    ch_pts,
                    ch_rgb,
                    np.zeros(len(ch_pts), dtype=np.int32),
                    min_pts=min(min_cluster_points, 12),
                    inside_cavity=True,
                )
                if unm_parts is not None:
                    for up_pts, up_rgb, _ in unm_parts:
                        clusters.append(
                            {
                                "pts_w": up_pts,
                                "rgb_u8": up_rgb,
                                "cam_indices": c_cams,
                                "entity_id_hint": None,
                                "provenance": ("rgbd_cavity_split", "rgbd_pile_unmerged"),
                                "cavity": {"is_concave_container": False, "pile_unmerged": True},
                            }
                        )
                else:
                    clusters.append(
                        {
                            "pts_w": ch_pts,
                            "rgb_u8": ch_rgb,
                            "cam_indices": c_cams,
                            "entity_id_hint": None,
                            "provenance": ("rgbd_cavity_split",),
                            "cavity": {"is_concave_container": False},
                        }
                    )
        else:
            is_cav = bool(cavity.get("is_concave_container", False))
            unm_parts = (
                None
                if is_cav
                else _run_unmerge_guarded(
                    sub_pts,
                    sub_rgb,
                    sub_cam_idx,
                    min_pts=min_cluster_points,
                    inside_cavity=False,
                )
            )
            if unm_parts is not None:
                unm_prov = tuple(dict.fromkeys((*base_prov, "rgbd_pile_unmerged")))
                for up_pts, up_rgb, up_cams in unm_parts:
                    clusters.append(
                        {
                            "pts_w": up_pts,
                            "rgb_u8": up_rgb,
                            "cam_indices": np.unique(up_cams),
                            "entity_id_hint": None,
                            "provenance": unm_prov,
                            "cavity": {"is_concave_container": False, "pile_unmerged": True},
                        }
                    )
            else:
                clusters.append(
                    {
                        "pts_w": sub_pts,
                        "rgb_u8": sub_rgb,
                        "cam_indices": c_cams,
                        "entity_id_hint": None,
                        "provenance": base_prov,
                        "cavity": cavity,
                    }
                )

    clusters: list[dict[str, Any]] = []
    for cid_idx, cid in enumerate(valid_ids):
        idx_slice = order[int(starts[cid_idx]) : int(ends[cid_idx])]
        c_pts = pts_w[idx_slice]
        c_rgb = rgb_u8[idx_slice]
        c_cam_arr = cam_indices[idx_slice]

        # Check concave container first so steep-walled bowl floors are never torn from their rims;
        # airborne layers strictly above the rim (or open-sided overhanging tiers where rays penetrate
        # the underside gap!) split cleanly in 3D!
        cavity0, children0 = _detect_cavity_and_interior_split(c_pts, c_rgb, cell_m=max(0.008, eff_cell))
        is_closed_bowl = bool(cavity0.get("is_concave_container", False))
        if is_closed_bowl and views:
            c_xy_med = np.median(c_pts[:, :2], axis=0)
            if _is_underside_gap_observed_free(
                float(c_xy_med[0]),
                float(c_xy_med[1]),
                float(cavity0["interior_floor_z_m"]),
                float(cavity0["rim_z_m"]),
                views,
            ):
                # Rays penetrate sideways underneath -> open-sided overhang/tier, NOT a closed bowl!
                is_closed_bowl = False
        if is_closed_bowl:
            rim_z = float(cavity0["rim_z_m"])
            above_mask = c_pts[:, 2] >= (rim_z + 0.026)
            if int(np.sum(above_mask)) >= min_cluster_points and int(np.sum(~above_mask)) >= min_cluster_points:
                below_max_z = float(c_pts[~above_mask, 2].max())
                above_min_z = float(c_pts[above_mask, 2].min())
                if (above_min_z - below_max_z) >= 0.022:
                    # Emit container below + recursively Z-split overhanging airborne layer above
                    _emit_with_cavity(c_pts[~above_mask], c_rgb[~above_mask], c_cam_arr[~above_mask], base_prov=("rgbd_cluster",))
                    for sp_pts, sp_rgb, sp_cams, _ in _split_vertical_air_gap_3d(
                        c_pts[above_mask],
                        c_rgb[above_mask],
                        c_cam_arr[above_mask],
                        xy_cell_m=eff_cell,
                        min_cluster_points=min_cluster_points,
                        views=views,
                    ):
                        _emit_with_cavity(sp_pts, sp_rgb, sp_cams, base_prov=("rgbd_z_gap_split",))
                    continue
            _emit_with_cavity(
                c_pts,
                c_rgb,
                c_cam_arr,
                base_prov=("rgbd_cluster",),
                precomputed_cavity=(cavity0, children0),
            )
            continue

        z_parts = _split_vertical_air_gap_3d(
            c_pts,
            c_rgb,
            c_cam_arr,
            xy_cell_m=eff_cell,
            min_cluster_points=min_cluster_points,
            views=views,
        )
        if len(z_parts) == 1:
            _emit_with_cavity(
                c_pts,
                c_rgb,
                c_cam_arr,
                base_prov=("rgbd_cluster",),
                precomputed_cavity=(cavity0, children0),
            )
        else:
            for sp_pts, sp_rgb, sp_cams, _ in z_parts:
                _emit_with_cavity(sp_pts, sp_rgb, sp_cams, base_prov=("rgbd_z_gap_split",))

    # Keep deterministic largest-first ordering capped at max_entities
    clusters.sort(key=lambda item: int(len(item["pts_w"])), reverse=True)
    return clusters[:max_entities]


def _estimate_monocular_2d_table_contacts(
    views_by_id: Mapping[str, CalibratedViewAdapter],
    mask_hints: Sequence[EntityMaskHint2D],
    covered_hint_indices: set[int],
    *,
    support_plane_z_m: float,
    roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Honest calibrated 2D-ray tabletop contact fallback for sparse/missing stereo depth masks.

    When stereo depth is missing or too sparse inside an external 2D mask/box cue, intersects
    the calibrated ray through the bottom edge of the 2D mask with ``z = support_plane_z_m``
    without EVER fabricating 3D object height Z or emitting a fake verified ``ObjectState3D``.
    """
    contacts: list[dict[str, Any]] = []
    for idx, hint in enumerate(mask_hints):
        if idx in covered_hint_indices:
            continue
        view = views_by_id.get(hint.camera_id)
        if view is None:
            continue
        h, w = view.height, view.width
        if hint.mask_bool_hw is not None:
            m = np.asarray(hint.mask_bool_hw, dtype=np.bool_)
            if m.shape != (h, w):
                continue
        else:
            x0, y0, x1, y1 = hint.bbox_xyxy  # type: ignore[misc]
            u0 = max(0, min(w, int(math.floor(x0))))
            u1 = max(0, min(w, int(math.ceil(x1))))
            v0 = max(0, min(h, int(math.floor(y0))))
            v1 = max(0, min(h, int(math.ceil(y1))))
            m = np.zeros((h, w), dtype=np.bool_)
            m[v0:v1, u0:u1] = True
        if view.exclude_mask is not None:
            m = m & (~np.asarray(view.exclude_mask, dtype=np.bool_))
        vs, us = np.nonzero(m)
        if len(vs) < 12:
            continue
        n_valid_depth = int(np.sum(view.effective_valid_mask() & m))
        v_cut = float(np.percentile(vs, 95))
        bot = vs >= (v_cut - 1.5)
        u_bot = float(np.median(us[bot]))
        v_bot = float(np.median(vs[bot]))
        K = view.intrinsics_3x3
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        d_cam = np.array([(u_bot - cx) / max(fx, 1e-6), (v_bot - cy) / max(fy, 1e-6), 1.0], dtype=np.float64)
        R = view.world_from_camera_4x4[:3, :3]
        o_w = view.world_from_camera_4x4[:3, 3]
        d_w = R @ d_cam
        if float(d_w[2]) >= -0.05:
            continue
        t_hit = (float(support_plane_z_m) - float(o_w[2])) / float(d_w[2])
        if not (view.min_depth_m <= t_hit <= view.max_depth_m):
            continue
        p_hit = o_w + t_hit * d_w
        if roi_bounds_m is not None:
            (rx0, rx1), (ry0, ry1), (rz0, rz1) = roi_bounds_m
            if not (float(rx0) <= p_hit[0] <= float(rx1) and float(ry0) <= p_hit[1] <= float(ry1)):
                continue
            if not (float(rz0) - 0.05 <= p_hit[2] <= float(rz1) + 0.05):
                continue
        w_px = float(np.percentile(us, 95) - np.percentile(us, 5))
        approx_w_m = max(0.005, w_px * t_hit / max(fx, 1e-6))
        contacts.append(
            {
                "entity_id_hint": hint.entity_id_hint,
                "hint_id": hint.hint_id or str(idx),
                "source_id": hint.source_id,
                "camera_id": hint.camera_id,
                "provenance": "monocular_2d_table_contact",
                "observability": "monocular_2d_table_contact",
                "contact_xyz_m": [round(float(p_hit[0]), 5), round(float(p_hit[1]), 5), round(float(p_hit[2]), 5)],
                "support_plane_z_m": round(float(support_plane_z_m), 5),
                "height_z_observed": False,
                "approx_width_m": round(approx_w_m, 5),
                "ray_depth_m": round(float(t_hit), 5),
                "mask_pixel_count": int(len(vs)),
                "valid_depth_pixel_count": n_valid_depth,
                "bottom_pixel_uv": [round(u_bot, 2), round(v_bot, 2)],
            }
        )
    return contacts


def _extract_mask_proposals_3d(
    views_by_id: Mapping[str, CalibratedViewAdapter],
    mask_hints: Sequence[EntityMaskHint2D],
    *,
    support_plane_z_m: float,
    min_cluster_points: int = 12,
    voxel_size_m: float = 0.008,
) -> list[dict[str, Any]]:
    """Back-project external 2D masks/boxes with MAD denoising and multi-view 3D corroboration merging."""
    raw_props: list[dict[str, Any]] = []
    for idx, hint in enumerate(mask_hints):
        view = views_by_id.get(hint.camera_id)
        if view is None:
            continue
        h, w = view.height, view.width
        if hint.mask_bool_hw is not None:
            m = np.asarray(hint.mask_bool_hw, dtype=np.bool_)
            if m.shape != (h, w):
                raise ValueError(f"Mask shape {m.shape} mismatches camera {view.camera_id!r} {(h, w)}")
        else:
            x0, y0, x1, y1 = hint.bbox_xyxy  # type: ignore[misc]
            u0 = max(0, min(w, int(math.floor(x0))))
            u1 = max(0, min(w, int(math.ceil(x1))))
            v0 = max(0, min(h, int(math.floor(y0))))
            v1 = max(0, min(h, int(math.ceil(y1))))
            m = np.zeros((h, w), dtype=np.bool_)
            m[v0:v1, u0:u1] = True

        # Use stride=1 inside small masks (<= 4000 px), stride=2 for large masks to stay < 6 ms!
        m_count = int(np.sum(m))
        st = 1 if m_count <= 4000 else 2
        pts_w, rgb = _backproject_view_points(view, stride=st, pixel_mask=m)
        if len(pts_w) < min_cluster_points:
            continue

        # Remove tabletop pixels inside loose bounding boxes if object rises above support plane
        fg_sel = pts_w[:, 2] >= (support_plane_z_m + 0.006)
        if int(np.sum(fg_sel)) >= min_cluster_points:
            pts_w = pts_w[fg_sel]
            rgb = rgb[fg_sel]

        # 3D MAD spatial outlier rejection strips flying boundary / background pixels
        med = np.median(pts_w, axis=0)
        dists = np.linalg.norm(pts_w - med[None, :], axis=1)
        mad = float(np.median(np.abs(dists - float(np.median(dists)))))
        cutoff = max(0.06, float(np.median(dists)) + 3.5 * max(mad, 0.012))
        inliers = dists <= cutoff
        if int(np.sum(inliers)) >= min_cluster_points:
            pts_w = pts_w[inliers]
            rgb = rgb[inliers]

        mean_lab, lab_hist = _fast_lab_signature(rgb)
        vox = np.unique(np.floor(pts_w / voxel_size_m).astype(np.int64), axis=0)
        vox_set = {(int(r[0]), int(r[1]), int(r[2])) for r in vox}
        raw_props.append(
            {
                "pts_w": pts_w,
                "rgb_u8": rgb,
                "cameras": [view.camera_id],
                "entity_id_hint": hint.entity_id_hint,
                "hint_indices": [idx],
                "provenance": [f"mask:{hint.source_id}:{hint.hint_id or idx}"],
                "mean_lab": mean_lab,
                "lab_hist": lab_hist,
                "centroid": pts_w.mean(axis=0),
                "radius": max(0.015, float(np.percentile(np.linalg.norm(pts_w - pts_w.mean(axis=0), axis=1), 85))),
                "vox_set": vox_set,
            }
        )

    # Multi-view merge of matching proposals from distinct cameras
    merged: list[dict[str, Any]] = []
    for prop in raw_props:
        matched_idx: int | None = None
        for midx, mitem in enumerate(merged):
            h_a, h_b = mitem["entity_id_hint"], prop["entity_id_hint"]
            if h_a is not None and h_b is not None:
                if h_a == h_b:
                    matched_idx = midx
                    break
                continue  # Never merge two explicitly distinct caller entity IDs!
            if prop["cameras"][0] in mitem["cameras"]:
                continue  # Two masks in the same camera stay distinct!
            inter = len(mitem["vox_set"] & prop["vox_set"])
            union = max(1, len(mitem["vox_set"] | prop["vox_set"]))
            iou = inter / float(union)
            cdist = float(np.linalg.norm(mitem["centroid"] - prop["centroid"]))
            lsim = _lab_similarity(mitem["mean_lab"], mitem["lab_hist"], prop["mean_lab"], prop["lab_hist"])
            if iou >= 0.15 or (cdist <= 0.55 * (mitem["radius"] + prop["radius"]) and lsim >= 0.55):
                matched_idx = midx
                break
        if matched_idx is None:
            merged.append(prop)
        else:
            mitem = merged[matched_idx]
            mitem["pts_w"] = np.vstack([mitem["pts_w"], prop["pts_w"]])
            mitem["rgb_u8"] = np.vstack([mitem["rgb_u8"], prop["rgb_u8"]])
            mitem["cameras"].extend(c for c in prop["cameras"] if c not in mitem["cameras"])
            mitem["hint_indices"].extend(prop["hint_indices"])
            mitem["provenance"].extend(prop["provenance"])
            mitem["vox_set"] |= prop["vox_set"]
            mitem["centroid"] = mitem["pts_w"].mean(axis=0)
            if mitem["entity_id_hint"] is None:
                mitem["entity_id_hint"] = prop["entity_id_hint"]

    out: list[dict[str, Any]] = []
    for mitem in merged:
        cavity, _ = _detect_cavity_and_interior_split(mitem["pts_w"], mitem["rgb_u8"], cell_m=max(0.008, voxel_size_m))
        cavity.pop("_container_keep_mask", None)
        out.append(
            {
                "pts_w": mitem["pts_w"],
                "rgb_u8": mitem["rgb_u8"],
                "camera_ids": tuple(mitem["cameras"]),
                "entity_id_hint": mitem["entity_id_hint"],
                "hint_indices": tuple(mitem["hint_indices"]),
                "provenance": tuple(mitem["provenance"]),
                "cavity": cavity,
            }
        )
    return out


def _evaluate_obb_ray_visibility(
    obb: OrientedBox3D,
    views: Sequence[CalibratedViewAdapter],
    *,
    surface_tol_m: float = 0.025,
    free_margin_m: float = 0.022,
    occlude_margin_m: float = 0.018,
) -> tuple[str, dict[str, Any]]:
    """Evaluate calibrated depth-ray visibility for an entity OBB across active cameras.

    Returns ``(status, metrics)`` where ``status`` is one of:
    - ``"observed_free"``: >=1 camera penetrates cleanly behind the OBB with ZERO occluding/present/masked conflicts
    - ``"occluded"``: foreground surface strictly in front of the OBB in >=1 camera (or conflict)
    - ``"masked"``: projected region masked out by robot/invalid depth
    - ``"out_of_fov"``: OBB outside every active camera frustum
    - ``"present"``: surface hit detected at OBB depth
    - ``"unknown"``: multi-view conflict or ambiguous depth evidence
    """
    if not views:
        return "unknown", {"reason": "no_active_views"}

    sample_pts = obb.sample_core_points_world()
    free_cams: list[str] = []
    occluded_cams: list[str] = []
    masked_cams: list[str] = []
    present_cams: list[str] = []
    any_in_fov = False

    for view in views:
        u, v, z_exp = view.project_world_points(sample_pts)
        h, w = view.height, view.width
        in_fov = (z_exp >= view.min_depth_m) & (z_exp <= view.max_depth_m) & (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
        if not np.any(in_fov):
            continue
        any_in_fov = True
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        z_e = z_exp[in_fov]
        val, z_obs_all = view.effective_valid_at(vi, ui)
        if float(np.mean(val)) < 0.45:
            masked_cams.append(view.camera_id)
            continue
        z_obs = z_obs_all[val]
        z_e_v = z_e[val]
        dz = z_obs - z_e_v
        # Foreground occlusion (strictly closer to camera than OBB front!)
        if float(np.mean(dz < -occlude_margin_m)) >= 0.40:
            occluded_cams.append(view.camera_id)
            continue
        # Surface hit near expected OBB
        if float(np.mean(np.abs(dz) <= surface_tol_m)) >= 0.40:
            present_cams.append(view.camera_id)
            continue
        # Clear ray penetrating strictly behind the OBB (observed free!)
        if float(np.mean(dz > free_margin_m)) >= 0.70:
            free_cams.append(view.camera_id)
            continue
        occluded_cams.append(view.camera_id)

    info = {
        "free_cameras": free_cams,
        "occluded_cameras": occluded_cams,
        "masked_cameras": masked_cams,
        "present_cameras": present_cams,
    }
    if not any_in_fov:
        return "out_of_fov", info
    if free_cams and (occluded_cams or present_cams or masked_cams):
        return "unknown", {**info, "multi_view_conflict": True}
    if present_cams:
        return "present", info
    if free_cams:
        return "observed_free", info
    if occluded_cams:
        return "occluded", info
    if masked_cams:
        return "masked", info
    return "unknown", info


def _xy_overlap_ratio(a_pts: np.ndarray, b_obb: OrientedBox3D) -> float:
    """Compute fraction of ``a_pts`` projected into XY that fall inside ``b_obb``."""
    if len(a_pts) == 0:
        return 0.0
    sub = a_pts[:: max(1, len(a_pts) // 64)] if len(a_pts) > 64 else a_pts
    c = b_obb.center_array()
    R = b_obb.rotation_matrix()
    rel = sub - c[None, :]
    rel[:, 2] = 0.0
    local = rel @ R
    hx = 0.5 * b_obb.extents_xyz_m[0] + 0.008
    hy = 0.5 * b_obb.extents_xyz_m[1] + 0.008
    inside = (np.abs(local[:, 0]) <= hx) & (np.abs(local[:, 1]) <= hy)
    return float(np.mean(inside))


def _is_underside_gap_observed_free(
    cx: float,
    cy: float,
    z_low: float,
    z_high: float,
    views: Sequence[CalibratedViewAdapter],
    *,
    free_margin_m: float = 0.018,
) -> bool:
    """Return True when >=1 calibrated depth ray positively penetrates the underside air gap ``[z_low, z_high]``."""
    gap = float(z_high) - float(z_low)
    if gap < 0.036 or not views:
        return False
    margin = min(0.022, 0.25 * gap)
    zs = np.linspace(float(z_low) + margin, float(z_high) - margin, 5)
    probe = np.column_stack([np.full(5, float(cx)), np.full(5, float(cy)), zs])
    for view in views:
        u, v, z_exp = view.project_world_points(probe)
        h, w = view.height, view.width
        in_fov = (z_exp >= view.min_depth_m) & (z_exp <= view.max_depth_m) & (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
        if not np.any(in_fov):
            continue
        ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
        val, z_obs_all = view.effective_valid_at(vi, ui)
        if not np.any(val):
            continue
        z_obs = z_obs_all[val]
        z_e = z_exp[in_fov][val]
        carved = int(np.sum((z_obs - z_e) > free_margin_m))
        if carved >= 2 or (gap < 0.065 and carved >= 1):
            return True
    return False


def _min_surface_distance_m(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return float("inf")
    sa = pts_a[:: max(1, len(pts_a) // 48)][:48]
    sb = pts_b[:: max(1, len(pts_b) // 48)][:48]
    d = np.linalg.norm(sa[:, None, :] - sb[None, :, :], axis=-1)
    return float(d.min())


_OBB_UNIT_CORNERS = np.array(
    [
        [-0.5, -0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, 0.5, 0.5],
        [0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, -0.5],
        [0.5, 0.5, 0.5],
    ],
    dtype=np.float64,
)


def _is_anonymous_entity_id(entity_id: str) -> bool:
    for pfx in ("obj_", "res_"):
        if entity_id.startswith(pfx) and entity_id[len(pfx):].isdigit():
            return True
    return False


def _project_obb_bboxes_by_cam(
    obb: OrientedBox3D,
    pts_w: np.ndarray | None,
    views: Sequence[CalibratedViewAdapter],
    observing_camera_ids: Sequence[str],
) -> dict[str, tuple[int, int, int, int]]:
    """Project an entity's 3D OBB into every calibrated view where it is unoccluded and in-FOV.

    Returns ``{camera_id: (x0, y0, x1, y1)}`` clamped strictly to ``[0, W-1] x [0, H-1]``.
    """
    if not views:
        return {}
    c = obb.center_array()
    ext = obb.extents_array()
    R = obb.rotation_matrix()
    corners_w = (_OBB_UNIT_CORNERS * ext[None, :]) @ R.T + c[None, :]
    core_w = obb.sample_core_points_world()
    obs_set = {str(cid) for cid in observing_camera_ids}
    occ_tol = max(0.035, 0.55 * float(np.max(ext)))
    out: dict[str, tuple[int, int, int, int]] = {}

    for view in views:
        h, w = view.height, view.width
        if h <= 1 or w <= 1:
            continue
        is_obs_cam = str(view.camera_id) in obs_set
        if not is_obs_cam:
            # Verify the entity is genuinely unoccluded in this camera before emitting a 2D crop box
            uc, vc, zc = view.project_world_points(core_w)
            in_c = (zc >= view.min_depth_m) & (zc <= view.max_depth_m) & (uc >= 0.0) & (uc < w) & (vc >= 0.0) & (vc < h)
            if int(np.sum(in_c)) < 2:
                continue
            ui = np.clip(np.rint(uc[in_c]).astype(np.int32), 0, w - 1)
            vi = np.clip(np.rint(vc[in_c]).astype(np.int32), 0, h - 1)
            val_c, z_obs = view.effective_valid_at(vi, ui)
            if int(np.sum(val_c)) < 2:
                continue
            z_e = zc[in_c][val_c]
            z_o = z_obs[val_c]
            # Exclude cameras where an occluder sits strictly in front OR rays pass strictly behind
            unoccluded = np.abs(z_o - z_e) <= occ_tol
            if int(np.sum(unoccluded)) < 1:
                continue

        u, v, z = view.project_world_points(corners_w)
        front = np.isfinite(z) & (z > 1e-3) & np.isfinite(u) & np.isfinite(v)
        if int(np.sum(front)) < 2:
            if pts_w is not None and len(pts_w) >= 2:
                sub = pts_w[:: max(1, len(pts_w) // 32)][:32]
                u, v, z = view.project_world_points(sub)
                front = np.isfinite(z) & (z > 1e-3) & np.isfinite(u) & np.isfinite(v)
            if int(np.sum(front)) < 2:
                continue

        u_f = u[front]
        v_f = v[front]
        u_min, u_max = float(np.min(u_f)), float(np.max(u_f))
        v_min, v_max = float(np.min(v_f)), float(np.max(v_f))
        if u_max < 0.0 or u_min >= float(w) or v_max < 0.0 or v_min >= float(h):
            continue
        x0 = max(0, min(w - 1, int(math.floor(u_min))))
        y0 = max(0, min(h - 1, int(math.floor(v_min))))
        x1 = max(0, min(w - 1, int(math.ceil(u_max))))
        y1 = max(0, min(h - 1, int(math.ceil(v_max))))
        if (x1 - x0) < 2 or (y1 - y0) < 2:
            continue
        out[str(view.camera_id)] = (x0, y0, x1, y1)
    return out


def _points_in_polygon_2d(pts_xy: np.ndarray, poly_xy: Sequence[tuple[float, float]]) -> np.ndarray:
    """Vectorized 2D ray-casting point-in-polygon check (pure numpy, zero external deps)."""
    n_pts = len(pts_xy)
    if n_pts == 0 or len(poly_xy) < 3:
        return np.zeros((n_pts,), dtype=bool)
    px = pts_xy[:, 0]
    py = pts_xy[:, 1]
    inside = np.zeros((n_pts,), dtype=bool)
    n_v = len(poly_xy)
    j = n_v - 1
    for i in range(n_v):
        xi, yi = float(poly_xy[i][0]), float(poly_xy[i][1])
        xj, yj = float(poly_xy[j][0]), float(poly_xy[j][1])
        cond = (yi > py) != (yj > py)
        denom = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
        x_int = (xj - xi) * (py - yi) / denom + xi
        inside ^= cond & (px < x_int)
        j = i
    return inside


def _min_dist_to_polygon_edges_2d(pts_xy: np.ndarray, poly_xy: Sequence[tuple[float, float]]) -> np.ndarray:
    """Vectorized minimum Euclidean distance from 2D points to any polygon edge."""
    n_pts = len(pts_xy)
    if n_pts == 0 or len(poly_xy) < 3:
        return np.full((n_pts,), float("inf"), dtype=np.float64)
    min_d2 = np.full((n_pts,), float("inf"), dtype=np.float64)
    n_v = len(poly_xy)
    for i in range(n_v):
        ax, ay = float(poly_xy[i][0]), float(poly_xy[i][1])
        bx, by = float(poly_xy[(i + 1) % n_v][0]), float(poly_xy[(i + 1) % n_v][1])
        ex, ey = bx - ax, by - ay
        elen2 = ex * ex + ey * ey
        dx = pts_xy[:, 0] - ax
        dy = pts_xy[:, 1] - ay
        if elen2 <= 1e-12:
            d2 = dx * dx + dy * dy
        else:
            t = np.clip((dx * ex + dy * ey) / elen2, 0.0, 1.0)
            cx = dx - t * ex
            cy = dy - t * ey
            d2 = cx * cx + cy * cy
        min_d2 = np.minimum(min_d2, d2)
    return np.sqrt(min_d2)


def _points_in_receptacle_xy(
    pts_xy: np.ndarray,
    bounds_xy: tuple[float, float, float, float],
    polygon_xy: Sequence[tuple[float, float]] | None = None,
    *,
    pad_m: float = 0.0,
) -> np.ndarray:
    """Test whether 2D world points fall inside a receptacle's AABB or exact 2D polygon (with +/- pad_m)."""
    n_pts = len(pts_xy)
    if n_pts == 0:
        return np.zeros((0,), dtype=bool)
    x0, x1, y0, y1 = (float(v) for v in bounds_xy)
    eff_x0, eff_x1 = x0 - float(pad_m), x1 + float(pad_m)
    eff_y0, eff_y1 = y0 - float(pad_m), y1 + float(pad_m)
    if eff_x1 <= eff_x0 or eff_y1 <= eff_y0:
        return np.zeros((n_pts,), dtype=bool)
    in_box = (
        (pts_xy[:, 0] >= eff_x0)
        & (pts_xy[:, 0] <= eff_x1)
        & (pts_xy[:, 1] >= eff_y0)
        & (pts_xy[:, 1] <= eff_y1)
    )
    if not polygon_xy or len(polygon_xy) < 3 or not np.any(in_box):
        return in_box
    idx = np.flatnonzero(in_box)
    sub_xy = pts_xy[idx]
    in_poly = _points_in_polygon_2d(sub_xy, polygon_xy)
    if pad_m < -1e-6:
        d_edge = _min_dist_to_polygon_edges_2d(sub_xy, polygon_xy)
        in_poly = in_poly & (d_edge >= abs(float(pad_m)))
    elif pad_m > 1e-6:
        d_edge = _min_dist_to_polygon_edges_2d(sub_xy, polygon_xy)
        in_poly = in_poly | (d_edge <= float(pad_m))
    out = np.zeros((n_pts,), dtype=bool)
    out[idx[in_poly]] = True
    return out


def _is_cluster_receptacle_body(rc: Mapping[str, Any], reg: Mapping[str, Any]) -> bool:
    """Return True if a masked cluster represents the registered receptacle body itself (plate/towel/bin)."""
    hint = rc.get("entity_id_hint")
    if hint is not None and str(hint).strip() == str(reg["receptacle_id"]):
        return True
    pts = rc.get("pts_w")
    if pts is None or len(pts) < 4:
        return False
    ox0, ox1, oy0, oy1 = reg["outer_bounds_xy_m"]
    reg_area = max(1e-6, (ox1 - ox0) * (oy1 - oy0))
    px0, px1 = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    py0, py1 = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    ix = max(0.0, min(px1, ox1) - max(px0, ox0))
    iy = max(0.0, min(py1, oy1) - max(py0, oy0))
    cov = (ix * iy) / reg_area
    if cov < 0.50:
        return False
    if str(reg.get("mode", "surface")) == "container":
        return True
    z_p90 = float(np.percentile(pts[:, 2], 90.0))
    return z_p90 <= float(reg["floor_z_m"]) + 0.012


def build_volumetric_entity_graph(
    views: Sequence[CalibratedViewAdapter],
    *,
    mask_hints: Sequence[EntityMaskHint2D] = (),
    support_plane_z_m: float | None = None,
    prev_states: Mapping[str, ObjectState3D] | None = None,
    verified_entity_anchors: Mapping[str, Sequence[float]] | None = None,
    cursor: Any | None = None,
    voxel_size_m: float = 0.008,
    stride: int = 2,
    min_cluster_points: int = 16,
    max_entities: int = 32,
    adjacent_contact_tol_m: float = 0.022,
    support_gap_tol_m: float = 0.022,
    min_next_entity_seq: int = 0,
    roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    clustering_mode: str = "auto",
    robot_link_capsules_world: Sequence[Any] | None = None,
    unmerge_crowded_clusters: str | bool = "auto",
    receptacle_bounds_xy: Sequence[tuple[float, float, float, float]] = (),
    registered_receptacles: Sequence[Mapping[str, Any]] = (),
) -> VolumetricEntityGraphResult:
    """Build persistent multi-view ``ObjectState3D`` map + physical ``VolumetricRelationEdge`` graph.

    Supports ``mask_free``, ``mask_assisted``, and ``hybrid`` (mask-assisted proposals PLUS
    residual unmasked 3D foreground clustering so external 2D detector misses still surface
    as tracked residual entities). Honors optional ``roi_bounds_m`` workspace clipping so far
    background walls never pollute the entity graph.
    """
    t0 = time.perf_counter()
    req_mode = str(clustering_mode or "auto").strip().lower()
    if req_mode not in ("auto", "mask_free", "mask_assisted", "hybrid"):
        raise ValueError(f"Unsupported clustering_mode {clustering_mode!r}")
    unmerge_mode_norm = _normalize_unmerge_mode(unmerge_crowded_clusters)
    if not views:
        return VolumetricEntityGraphResult(
            entity_states_3d=MappingProxyType({}),
            relation_edges=(),
            support_plane_z_m=0.0 if support_plane_z_m is None else float(support_plane_z_m),
            mode=(req_mode if req_mode != "auto" else ("mask_assisted" if mask_hints else "mask_free")),
            latency_ms=0.0,
            metrics={"camera_count": 0},
        )

    views_by_id = {v.camera_id: v for v in views}
    cam_id_list = [v.camera_id for v in views]

    # Step 1: Back-project calibrated views (auto-stride so large frames stay within <= 6 ms budget)
    all_pts_list: list[np.ndarray] = []
    all_rgb_list: list[np.ndarray] = []
    all_cam_idx_list: list[np.ndarray] = []
    all_rc_list: list[np.ndarray] = []
    view_sub_shapes: list[tuple[int, int]] = []
    resolutions: dict[str, list[int]] = {}
    effective_strides: dict[str, int] = {}
    per_view_pt_budget = 28000.0 if len(views) <= 2 else max(14000.0, min(28000.0, 60000.0 / float(len(views))))
    for cidx, view in enumerate(views):
        eff_st = max(int(stride), int(math.ceil(math.sqrt((view.height * view.width) / per_view_pt_budget))))
        resolutions[view.camera_id] = [int(view.height), int(view.width)]
        effective_strides[view.camera_id] = int(eff_st)
        pw, rgb, sub_rc, sub_shape = _backproject_view_points_with_rc(view, stride=eff_st)
        view_sub_shapes.append(sub_shape)
        if len(pw):
            all_pts_list.append(pw)
            all_rgb_list.append(rgb)
            all_cam_idx_list.append(np.full(len(pw), cidx, dtype=np.int32))
            all_rc_list.append(sub_rc)

    if all_pts_list:
        all_pts = np.vstack(all_pts_list)
        all_rgb = np.vstack(all_rgb_list)
        all_cam_idx = np.concatenate(all_cam_idx_list)
        all_rc = np.vstack(all_rc_list)
    else:
        all_pts = np.zeros((0, 3), dtype=np.float64)
        all_rgb = np.zeros((0, 3), dtype=np.uint8)
        all_cam_idx = np.zeros((0,), dtype=np.int32)
        all_rc = np.zeros((0, 2), dtype=np.int32)

    if roi_bounds_m is not None and len(all_pts) > 0:
        (x0, x1), (y0, y1), (z0, z1) = roi_bounds_m
        in_roi = (
            (all_pts[:, 0] >= float(x0)) & (all_pts[:, 0] <= float(x1))
            & (all_pts[:, 1] >= float(y0)) & (all_pts[:, 1] <= float(y1))
            & (all_pts[:, 2] >= float(z0)) & (all_pts[:, 2] <= float(z1))
        )
        all_pts = all_pts[in_roi]
        all_rgb = all_rgb[in_roi]
        all_cam_idx = all_cam_idx[in_roi]
        all_rc = all_rc[in_roi]

    if robot_link_capsules_world and len(all_pts) > 0:
        from evidencescene.volumetric.clearance_field import mask_points_in_world_capsules, normalize_world_capsules

        norm_rcaps = normalize_world_capsules(robot_link_capsules_world)
        if norm_rcaps:
            rcap_pad_eg = min(0.022, float(voxel_size_m) + 0.012) if len(norm_rcaps) >= 12 else (float(voxel_size_m) + 0.008)
            in_rcap = mask_points_in_world_capsules(all_pts, norm_rcaps, pad_m=rcap_pad_eg)
            if np.any(in_rcap):
                keep_nr = ~in_rcap
                all_pts = all_pts[keep_nr]
                all_rgb = all_rgb[keep_nr]
                all_cam_idx = all_cam_idx[keep_nr]
                all_rc = all_rc[keep_nr]

    input_point_count = int(len(all_pts))
    z_plane, support_planes = _detect_support_planes(all_pts, explicit_support_z_m=support_plane_z_m)

    # Normalize optional registered receptacles for zone-tagged residual surfacing (es-2zy)
    norm_recs: list[dict[str, Any]] = []
    for raw_r in registered_receptacles or ():
        if not isinstance(raw_r, Mapping):
            continue
        rid = str(raw_r.get("receptacle_id") or "").strip()
        ib = raw_r.get("interior_bounds_xy_m")
        ob = raw_r.get("outer_bounds_xy_m") or ib
        if not rid or ib is None or len(ib) != 4 or ob is None or len(ob) != 4:
            continue
        rmode_raw = str(raw_r.get("mode") or "surface").strip().lower()
        rmode = "container" if rmode_raw in ("container", "concave_container") else "surface"
        fl_z = float(raw_r.get("floor_z_m", raw_r.get("support_plane_z_m", z_plane)))
        norm_recs.append(
            {
                "receptacle_id": rid,
                "mode": rmode,
                "outer_bounds_xy_m": tuple(float(v) for v in ob[:4]),
                "interior_bounds_xy_m": tuple(float(v) for v in ib[:4]),
                "outer_polygon_xy_m": raw_r.get("outer_polygon_xy_m"),
                "interior_polygon_xy_m": raw_r.get("interior_polygon_xy_m"),
                "floor_z_m": fl_z,
                "rim_z_m": float(raw_r.get("rim_z_m", fl_z)),
                "support_plane_z_m": float(raw_r.get("support_plane_z_m", z_plane)),
                "wall_thickness_m": float(raw_r.get("wall_thickness_m", 0.0)),
            }
        )

    # Step 2: Cluster extraction (`mask_free`, `mask_assisted`, or `hybrid` with zone-tagged unmasked residual recovery)
    foreground_point_count = 0
    residual_entity_count = 0
    residual_table_count = 0
    residual_receptacle_count = 0
    monocular_contacts: list[dict[str, Any]] = []
    use_masks = bool(mask_hints) and req_mode != "mask_free"
    use_hybrid = req_mode == "hybrid" and (bool(mask_hints) or bool(norm_recs))
    if use_masks or use_hybrid:
        mode = "hybrid" if use_hybrid else "mask_assisted"
        if use_masks:
            raw_clusters = _extract_mask_proposals_3d(
                views_by_id,
                mask_hints,
                support_plane_z_m=z_plane,
                min_cluster_points=min(min_cluster_points, 10),
                voxel_size_m=voxel_size_m,
            )
            if roi_bounds_m is not None and raw_clusters:
                (x0, x1), (y0, y1), (z0, z1) = roi_bounds_m
                filtered_mc: list[dict[str, Any]] = []
                for rc in raw_clusters:
                    p_m = rc["pts_w"]
                    ok_m = (
                        (p_m[:, 0] >= float(x0)) & (p_m[:, 0] <= float(x1))
                        & (p_m[:, 1] >= float(y0)) & (p_m[:, 1] <= float(y1))
                        & (p_m[:, 2] >= float(z0)) & (p_m[:, 2] <= float(z1))
                    )
                    if int(np.sum(ok_m)) >= min(min_cluster_points, 10):
                        rc_copy = dict(rc)
                        rc_copy["pts_w"] = p_m[ok_m]
                        rc_copy["rgb_u8"] = rc["rgb_u8"][ok_m]
                        filtered_mc.append(rc_copy)
                raw_clusters = filtered_mc
            covered_hints: set[int] = set()
            for rc in raw_clusters:
                for hi in rc.get("hint_indices", ()):
                    covered_hints.add(int(hi))
            monocular_contacts = _estimate_monocular_2d_table_contacts(
                views_by_id,
                mask_hints,
                covered_hints,
                support_plane_z_m=z_plane,
                roi_bounds_m=roi_bounds_m,
            )
            foreground_point_count = sum(int(len(rc["pts_w"])) for rc in raw_clusters)
        else:
            raw_clusters = []

        if use_hybrid and len(all_pts) >= min(min_cluster_points, 10):
            fg_mask = _filter_multi_plane_foreground(all_pts, support_planes, z_plane)
            in_any_rec_outer = np.zeros((len(all_pts),), dtype=bool)
            if norm_recs:
                pts_xy_all = all_pts[:, :2]
                for reg in norm_recs:
                    o_pad = 0.005 if reg["mode"] == "container" else 0.002
                    in_any_rec_outer |= _points_in_receptacle_xy(
                        pts_xy_all,
                        reg["outer_bounds_xy_m"],
                        reg["outer_polygon_xy_m"],
                        pad_m=o_pad,
                    )

            # Zone A: Bare tabletop foreground (`support_zone="table"`), strictly excluding registered receptacle footprints
            table_fg_mask = fg_mask & (~in_any_rec_outer)
            fg_pts = all_pts[table_fg_mask]
            fg_rgb = all_rgb[table_fg_mask]
            fg_cam = all_cam_idx[table_fg_mask]
            fg_rc = all_rc[table_fg_mask]
            if len(fg_pts) >= min_cluster_points:
                uncovered = np.ones((len(fg_pts),), dtype=bool)
                pad_m = float(voxel_size_m) + 0.010
                for rc in raw_clusters:
                    p_m = rc["pts_w"]
                    if len(p_m) < 4:
                        continue
                    lo_m = p_m.min(axis=0) - pad_m
                    hi_m = p_m.max(axis=0) + pad_m
                    in_aabb = (
                        (fg_pts[:, 0] >= lo_m[0]) & (fg_pts[:, 0] <= hi_m[0])
                        & (fg_pts[:, 1] >= lo_m[1]) & (fg_pts[:, 1] <= hi_m[1])
                        & (fg_pts[:, 2] >= lo_m[2]) & (fg_pts[:, 2] <= hi_m[2])
                    )
                    uncovered &= ~in_aabb
                if int(np.sum(uncovered)) >= min_cluster_points:
                    rem_cap = max(0, int(max_entities) - len(raw_clusters))
                    if rem_cap > 0:
                        res_c = _cluster_mask_free_3d(
                            fg_pts[uncovered],
                            fg_rgb[uncovered],
                            fg_cam[uncovered],
                            voxel_size_m=voxel_size_m,
                            min_cluster_points=min_cluster_points,
                            max_entities=rem_cap,
                            views=views,
                            sub_rc=fg_rc[uncovered],
                            view_sub_shapes=view_sub_shapes,
                            unmerge_crowded_clusters=unmerge_mode_norm,
                            receptacle_bounds_xy=receptacle_bounds_xy,
                        )
                        residual_table_count += len(res_c)
                        residual_entity_count += len(res_c)
                        for rc in res_c:
                            raw_clusters.append(
                                {
                                    "pts_w": rc["pts_w"],
                                    "rgb_u8": rc["rgb_u8"],
                                    "camera_ids": tuple(cam_id_list[int(i)] for i in rc["cam_indices"]),
                                    "entity_id_hint": None,
                                    "provenance": (
                                        tuple(f"rgbd:{cam_id_list[int(i)]}" for i in rc["cam_indices"])
                                        + tuple(rc["provenance"])
                                        + ("rgbd_residual_unmasked", "support_zone:table")
                                    ),
                                    "cavity": rc["cavity"],
                                    "support_zone": "table",
                                }
                            )
                        foreground_point_count = max(foreground_point_count, int(np.sum(table_fg_mask)))

            # Zone B: Elevated unmasked foreground resting INSIDE registered receptacles (`support_zone=region_id`),
            # peeled inward from container walls so walls are NEVER emitted while missed items on plates/towels/bins surface!
            if norm_recs:
                pts_xy_all = all_pts[:, :2]
                pts_z_all = all_pts[:, 2]
                min_int_pts = min(int(min_cluster_points), 10)
                for reg in norm_recs:
                    rem_cap = max(0, int(max_entities) - len(raw_clusters))
                    if rem_cap <= 0:
                        break
                    rid = reg["receptacle_id"]
                    ib = reg["interior_bounds_xy_m"]
                    min_int_span = min(ib[1] - ib[0], ib[3] - ib[2])
                    wall_guard = 0.004 if (reg["mode"] == "container" and min_int_span >= 0.045) else 0.0
                    in_int_xy = _points_in_receptacle_xy(
                        pts_xy_all,
                        ib,
                        reg["interior_polygon_xy_m"],
                        pad_m=-wall_guard,
                    )
                    elev_z_thr = float(reg["floor_z_m"]) + 0.008
                    int_fg_mask = in_int_xy & (pts_z_all >= elev_z_thr)
                    if int(np.sum(int_fg_mask)) < min_int_pts:
                        continue
                    r_pts = all_pts[int_fg_mask]
                    r_rgb = all_rgb[int_fg_mask]
                    r_cam = all_cam_idx[int_fg_mask]
                    r_rc = all_rc[int_fg_mask]
                    r_uncov = np.ones((len(r_pts),), dtype=bool)
                    r_pad = float(voxel_size_m) + 0.006
                    for rc in raw_clusters:
                        # Never let the receptacle's own mask AABB erase elevated objects sitting inside it!
                        if _is_cluster_receptacle_body(rc, reg):
                            continue
                        p_m = rc["pts_w"]
                        if len(p_m) < 4:
                            continue
                        lo_m = p_m.min(axis=0) - r_pad
                        hi_m = p_m.max(axis=0) + r_pad
                        in_aabb = (
                            (r_pts[:, 0] >= lo_m[0]) & (r_pts[:, 0] <= hi_m[0])
                            & (r_pts[:, 1] >= lo_m[1]) & (r_pts[:, 1] <= hi_m[1])
                            & (r_pts[:, 2] >= lo_m[2]) & (r_pts[:, 2] <= hi_m[2])
                        )
                        r_uncov &= ~in_aabb
                    if int(np.sum(r_uncov)) < min_int_pts:
                        continue
                    res_int = _cluster_mask_free_3d(
                        r_pts[r_uncov],
                        r_rgb[r_uncov],
                        r_cam[r_uncov],
                        voxel_size_m=voxel_size_m,
                        min_cluster_points=min_int_pts,
                        max_entities=rem_cap,
                        views=views,
                        sub_rc=r_rc[r_uncov],
                        view_sub_shapes=view_sub_shapes,
                        unmerge_crowded_clusters=unmerge_mode_norm,
                        receptacle_bounds_xy=(ib,),
                    )
                    for rc in res_int:
                        if float(np.percentile(rc["pts_w"][:, 2], 85.0)) < elev_z_thr:
                            continue
                        residual_receptacle_count += 1
                        residual_entity_count += 1
                        raw_clusters.append(
                            {
                                "pts_w": rc["pts_w"],
                                "rgb_u8": rc["rgb_u8"],
                                "camera_ids": tuple(cam_id_list[int(i)] for i in rc["cam_indices"]),
                                "entity_id_hint": None,
                                "provenance": (
                                    tuple(f"rgbd:{cam_id_list[int(i)]}" for i in rc["cam_indices"])
                                    + tuple(rc["provenance"])
                                    + ("rgbd_residual_unmasked", f"support_zone:{rid}")
                                ),
                                "cavity": rc["cavity"],
                                "support_zone": rid,
                                "support_zone_floor_z_m": float(reg["floor_z_m"]),
                            }
                        )
                    foreground_point_count = max(foreground_point_count, int(np.sum(int_fg_mask)))
    else:
        mode = "mask_free"
        fg_mask = _filter_multi_plane_foreground(all_pts, support_planes, z_plane)
        foreground_point_count = int(np.sum(fg_mask))
        raw_c = _cluster_mask_free_3d(
            all_pts[fg_mask],
            all_rgb[fg_mask],
            all_cam_idx[fg_mask],
            voxel_size_m=voxel_size_m,
            min_cluster_points=min_cluster_points,
            max_entities=max_entities,
            views=views,
            sub_rc=all_rc[fg_mask],
            view_sub_shapes=view_sub_shapes,
            unmerge_crowded_clusters=unmerge_mode_norm,
            receptacle_bounds_xy=receptacle_bounds_xy,
        )
        raw_clusters = [
            {
                "pts_w": rc["pts_w"],
                "rgb_u8": rc["rgb_u8"],
                "camera_ids": tuple(cam_id_list[int(i)] for i in rc["cam_indices"]),
                "entity_id_hint": rc["entity_id_hint"],
                "provenance": tuple(f"rgbd:{cam_id_list[int(i)]}" for i in rc["cam_indices"]) + tuple(rc["provenance"]),
                "cavity": rc["cavity"],
            }
            for rc in raw_c
        ]

    # Step 3: Fit OrientedBox3D, HeightDistribution3D, Lab signature per candidate
    inv_v_cnt = 1.0 / max(float(voxel_size_m), 1e-3)
    vox_off = 1 << 20
    candidates: list[dict[str, Any]] = []
    for rc in raw_clusters:
        pts_w = rc["pts_w"]
        rgb_u8 = rc["rgb_u8"]
        if len(pts_w) < 6:
            continue
        obb = fit_oriented_box_3d(pts_w, min_extent_m=max(0.006, voxel_size_m * 0.75))
        zs = pts_w[:, 2]
        q0, q10, q50, q90, q100 = _fast_quantiles_1d(zs, (0.0, 0.10, 0.50, 0.90, 1.0))
        local_plane_id, local_plane_z = _resolve_local_support_plane(
            (obb.center_xyz_m[0], obb.center_xyz_m[1]),
            q10,
            support_planes,
            z_plane,
        )
        if rc.get("support_zone_floor_z_m") is not None:
            local_plane_z = float(rc["support_zone_floor_z_m"])
        eff_support_zone = str(rc.get("support_zone") or "").strip()
        if not eff_support_zone:
            eff_support_zone = "table"
            if norm_recs:
                c_xy_arr = np.array([[float(obb.center_xyz_m[0]), float(obb.center_xyz_m[1])]], dtype=np.float64)
                for reg in norm_recs:
                    if _is_cluster_receptacle_body(rc, reg):
                        continue
                    if (
                        bool(_points_in_receptacle_xy(c_xy_arr, reg["interior_bounds_xy_m"], reg["interior_polygon_xy_m"])[0])
                        and q90 >= float(reg["floor_z_m"]) + 0.008
                    ):
                        eff_support_zone = reg["receptacle_id"]
                        break
        height = HeightDistribution3D(
            z_min_m=q0,
            z_p10_m=q10,
            z_p50_m=q50,
            z_p90_m=q90,
            z_max_m=q100,
            support_plane_z_m=local_plane_z,
            clearance_above_support_m=q10 - local_plane_z,
        )
        mean_lab, lab_hist = _fast_lab_signature(rgb_u8)
        ijk = np.floor(pts_w * inv_v_cnt).astype(np.int64)
        packed = ((ijk[:, 0] + vox_off) << 42) | ((ijk[:, 1] + vox_off) << 21) | (ijk[:, 2] + vox_off)
        vox_cnt = int(len(np.unique(packed)))
        candidates.append(
            {
                "pts_w": pts_w,
                "obb": obb,
                "height": height,
                "local_plane_id": local_plane_id,
                "local_plane_z_m": local_plane_z,
                "mean_lab": mean_lab,
                "lab_hist": lab_hist,
                "voxel_count": vox_cnt,
                "camera_ids": rc["camera_ids"],
                "entity_id_hint": rc["entity_id_hint"],
                "provenance": rc["provenance"],
                "cavity": rc["cavity"],
                "support_zone": eff_support_zone,
            }
        )

    # Step 4: Associate candidates to previous ObjectState3D identities for stable cross-frame IDs
    assigned_eids: list[str | None] = [None] * len(candidates)
    used_prev_ids: set[str] = set()
    used_all_ids: set[str] = set()

    # 4a. Honor explicit entity_id_hint first
    for idx, cand in enumerate(candidates):
        hint_eid = cand["entity_id_hint"]
        if hint_eid is not None and str(hint_eid).strip():
            eid = str(hint_eid).strip()
            if eid in used_all_ids:
                eid = f"{eid}_{idx}"
            assigned_eids[idx] = eid
            used_all_ids.add(eid)
            if prev_states and eid in prev_states:
                used_prev_ids.add(eid)

    # 4a.5. Honor verified relocated/in-FOV lifecycle anchors (`relocated_verified` / `in_fov_verified`)
    # ONLY when an actual measured 3D point of a visible candidate cluster lies within 3.5 cm of the
    # verified anchor (never fabricates occluded/absent entities, and lets relocated entities jump >30 cm
    # while immediately participating in `contained_in` / `supported_by` edges!).
    if verified_entity_anchors:
        anchor_pairs: list[tuple[float, int, str]] = []
        for raw_eid, raw_xyz in verified_entity_anchors.items():
            eid = str(raw_eid).strip()
            if not eid or eid in used_all_ids:
                continue
            a_xyz = np.asarray(raw_xyz, dtype=np.float64).reshape(3)
            if not np.isfinite(a_xyz).all():
                continue
            for idx, cand in enumerate(candidates):
                if assigned_eids[idx] is not None:
                    continue
                pts_c = cand["pts_w"]
                if len(pts_c) == 0:
                    continue
                d_min_pt = float(np.min(np.linalg.norm(pts_c - a_xyz[None, :], axis=1)))
                if d_min_pt > 0.035:
                    continue
                obb_c = cand["obb"]
                d_ctr = float(np.linalg.norm(obb_c.center_array() - a_xyz))
                # Favor compact candidate tightly centered on the anchor over any larger enclosing container
                score = d_min_pt + 0.65 * d_ctr + 0.08 * math.sqrt(obb_c.xy_area_m2())
                anchor_pairs.append((score, idx, eid))
        anchor_pairs.sort(key=lambda item: item[0])
        for _score, idx, eid in anchor_pairs:
            if assigned_eids[idx] is not None or eid in used_all_ids:
                continue
            assigned_eids[idx] = eid
            used_all_ids.add(eid)
            if prev_states and eid in prev_states:
                used_prev_ids.add(eid)

    # 4b. Vectorized greedy cost matching for remaining candidates against unmatched previous states
    if prev_states:
        unmatched_c_idx = [idx for idx in range(len(candidates)) if assigned_eids[idx] is None]
        unmatched_p_items = [
            (peid, pstate)
            for peid, pstate in prev_states.items()
            if peid not in used_prev_ids and peid not in used_all_ids
        ]
        if unmatched_c_idx and unmatched_p_items:
            c_pos_mat = np.array([candidates[i]["obb"].center_xyz_m for i in unmatched_c_idx], dtype=np.float64)
            p_pos_mat = np.array([ps.obb.center_xyz_m for _, ps in unmatched_p_items], dtype=np.float64)
            dist_mat = np.linalg.norm(c_pos_mat[:, None, :] - p_pos_mat[None, :, :], axis=2)
            near_c, near_p = np.nonzero(dist_mat <= 0.30)
            if len(near_c):
                c_ext_s = np.sort(np.array([candidates[i]["obb"].extents_xyz_m for i in unmatched_c_idx], dtype=np.float64), axis=1)
                p_ext_s = np.sort(np.array([ps.obb.extents_xyz_m for _, ps in unmatched_p_items], dtype=np.float64), axis=1)
                p_ext_norm = np.maximum(0.04, np.linalg.norm(p_ext_s, axis=1))
                c_lab = np.array([candidates[i]["mean_lab"] for i in unmatched_c_idx], dtype=np.float64)
                p_lab = np.array([ps.mean_lab for _, ps in unmatched_p_items], dtype=np.float64)
                c_hist = np.array([candidates[i]["lab_hist"] for i in unmatched_c_idx], dtype=np.float64)
                p_hist = np.array([ps.lab_hist for _, ps in unmatched_p_items], dtype=np.float64)

                dists_v = dist_mat[near_c, near_p]
                ext_err_v = np.linalg.norm(c_ext_s[near_c] - p_ext_s[near_p], axis=1) / p_ext_norm[near_p]
                cos_v = np.clip(np.sum(c_hist[near_c] * p_hist[near_p], axis=1), 0.0, 1.0)
                dl = c_lab[near_c] - p_lab[near_p]
                d_lab = np.sqrt(0.35 * dl[:, 0] ** 2 + dl[:, 1] ** 2 + dl[:, 2] ** 2)
                mean_sim_v = np.clip(1.0 - d_lab / 72.0, 0.0, 1.0)
                lsim_v = 0.55 * cos_v + 0.45 * mean_sim_v

                valid_pair = ~(
                    ((dists_v > 0.05) & ((lsim_v < 0.50) | (ext_err_v > 0.75)))
                    | ((lsim_v < 0.35) & (ext_err_v > 0.60))
                )
                if np.any(valid_pair):
                    costs_v = dists_v[valid_pair] + 0.12 * ext_err_v[valid_pair] + 0.10 * (1.0 - lsim_v[valid_pair])
                    vc = near_c[valid_pair]
                    vp = near_p[valid_pair]
                    order_p = np.argsort(costs_v)
                    for k in order_p:
                        idx = unmatched_c_idx[int(vc[k])]
                        peid = unmatched_p_items[int(vp[k])][0]
                        if assigned_eids[idx] is not None or peid in used_prev_ids:
                            continue
                        assigned_eids[idx] = peid
                        used_prev_ids.add(peid)
                        used_all_ids.add(peid)

    # 4c. Deterministic monotonic ID allocation for newly appeared entities
    # Hybrid unmasked residual clusters receive stable `res_XXXX` IDs (for zero-miss discovery);
    # pure mask-free clusters retain `obj_N` IDs for full v4.0 compatibility.
    next_seq = max(0, int(min_next_entity_seq))
    if prev_states:
        for peid in prev_states.keys():
            for pfx in ("obj_", "res_"):
                if peid.startswith(pfx):
                    tail = peid[len(pfx):]
                    if tail.isdigit():
                        next_seq = max(next_seq, int(tail) + 1)
    for eid in used_all_ids:
        for pfx in ("obj_", "res_"):
            if eid.startswith(pfx):
                tail = eid[len(pfx):]
                if tail.isdigit():
                    next_seq = max(next_seq, int(tail) + 1)
    for idx in range(len(candidates)):
        if assigned_eids[idx] is None:
            is_hybrid_res = "rgbd_residual_unmasked" in candidates[idx]["provenance"]
            while f"obj_{next_seq}" in used_all_ids or f"res_{next_seq:04d}" in used_all_ids:
                next_seq += 1
            eid = f"res_{next_seq:04d}" if is_hybrid_res else f"obj_{next_seq}"
            next_seq += 1
            assigned_eids[idx] = eid
            used_all_ids.add(eid)

    # Step 5: Build visible entity states + volumetric relation graph (support, containment, adjacent_contact)
    visible_pts_by_id: dict[str, np.ndarray] = {}
    visible_meta_by_id: dict[str, dict[str, Any]] = {}
    for idx, cand in enumerate(candidates):
        eid = assigned_eids[idx]
        assert eid is not None
        visible_pts_by_id[eid] = cand["pts_w"]
        visible_meta_by_id[eid] = cand

    supported_by_map: dict[str, list[str]] = {eid: [] for eid in visible_meta_by_id}
    contained_in_map: dict[str, list[str]] = {eid: [] for eid in visible_meta_by_id}
    relation_edges: list[VolumetricRelationEdge] = []

    eids_list = list(visible_meta_by_id.keys())
    # Precompute compact XY bounding circles to prune >90% of O(N^2) pair checks in dense clutter
    xy_bounds: dict[str, tuple[float, float, float]] = {}
    for eid in eids_list:
        obb_e: OrientedBox3D = visible_meta_by_id[eid]["obb"]
        r_xy = 0.5 * math.hypot(obb_e.extents_xyz_m[0], obb_e.extents_xyz_m[1])
        xy_bounds[eid] = (obb_e.center_xyz_m[0], obb_e.center_xyz_m[1], r_xy)

    # 5a. Containment (`contained_in`) & Object-on-Object Support (`supported_by`)
    for i, a_id in enumerate(eids_list):
        a_cand = visible_meta_by_id[a_id]
        a_obb: OrientedBox3D = a_cand["obb"]
        a_h: HeightDistribution3D = a_cand["height"]
        a_pts = visible_pts_by_id[a_id]
        ax, ay, ar_xy = xy_bounds[a_id]
        for j, b_id in enumerate(eids_list):
            if i == j:
                continue
            bx, by, br_xy = xy_bounds[b_id]
            if math.hypot(ax - bx, ay - by) > (ar_xy + br_xy + 0.015):
                continue
            b_cand = visible_meta_by_id[b_id]
            b_obb: OrientedBox3D = b_cand["obb"]
            b_h: HeightDistribution3D = b_cand["height"]
            b_cav = b_cand["cavity"]

            ov = _xy_overlap_ratio(a_pts, b_obb)
            if ov < 0.25:
                continue

            # Check concave / enclosing container relation: A contained inside larger B
            b_is_larger_xy = b_obb.xy_area_m2() > 1.15 * a_obb.xy_area_m2()
            a_center_in_b = b_obb.contains_xy(a_obb.center_xyz_m[:2], margin_m=0.008)
            b_rim_z = float(b_cav.get("rim_z_m", b_h.z_max_m))
            b_floor_z = float(b_cav.get("interior_floor_z_m", b_h.z_min_m))
            if (
                b_is_larger_xy
                and a_center_in_b
                and ov >= 0.50
                and (b_cav.get("is_concave_container", False) or a_h.z_p10_m <= b_h.z_max_m - 0.012)
                and a_h.z_p10_m >= b_floor_z - 0.022
                and a_h.z_p50_m <= b_rim_z + 0.030
            ):
                contained_in_map[a_id].append(b_id)
                vgap_c = float(a_h.z_min_m - b_floor_z)
                relation_edges.append(
                    VolumetricRelationEdge(
                        subject_id=a_id,
                        object_id=b_id,
                        relation="contained_in",
                        confidence=min(1.0, 0.5 + 0.5 * ov),
                        overlap_xy_ratio=ov,
                        vertical_gap_m=vgap_c,
                        observability="verified",
                    )
                )
                directly_seated = abs(vgap_c) <= support_gap_tol_m + 0.012
                gap_carved = (
                    not directly_seated
                    and vgap_c > 0.0
                    and _is_underside_gap_observed_free(
                        a_obb.center_xyz_m[0], a_obb.center_xyz_m[1], b_floor_z, a_h.z_min_m, views
                    )
                )
                if directly_seated or (vgap_c >= -0.020 and not gap_carved):
                    supported_by_map[a_id].append(b_id)
                    if not directly_seated and a_h.z_min_m > b_floor_z:
                        full_dz = max(a_obb.extents_xyz_m[2], a_h.z_max_m - b_floor_z)
                        full_cz = b_floor_z + 0.5 * full_dz
                        visible_meta_by_id[a_id]["obb"] = OrientedBox3D(
                            center_xyz_m=(a_obb.center_xyz_m[0], a_obb.center_xyz_m[1], full_cz),
                            extents_xyz_m=(a_obb.extents_xyz_m[0], a_obb.extents_xyz_m[1], full_dz),
                            rotation_3x3=a_obb.rotation_3x3,
                            principal_axis_xyz=a_obb.principal_axis_xyz,
                            up_alignment_cos=a_obb.up_alignment_cos,
                        )
                    relation_edges.append(
                        VolumetricRelationEdge(
                            subject_id=a_id,
                            object_id=b_id,
                            relation="supported_by",
                            confidence=min(1.0, 0.5 + 0.5 * ov),
                            overlap_xy_ratio=ov,
                            vertical_gap_m=vgap_c,
                            observability="verified" if directly_seated else "partial",
                        )
                    )
                continue

            # Check stacked support: A resting on top of B (allow self-occluded bottom under overhead views
            # as long as no calibrated camera ray carves an observed-free air gap between B's top and A's bottom!)
            vgap_top = float(a_h.z_min_m - b_h.z_max_m)
            if (
                a_h.z_max_m > b_h.z_max_m + 0.012
                and vgap_top >= -0.022
                and (
                    vgap_top <= support_gap_tol_m
                    or (
                        vgap_top <= 0.12
                        and not _is_underside_gap_observed_free(
                            a_obb.center_xyz_m[0], a_obb.center_xyz_m[1], b_h.z_max_m, a_h.z_min_m, views
                        )
                    )
                )
            ):
                supported_by_map[a_id].append(b_id)
                obs_flag = "verified" if vgap_top <= support_gap_tol_m else "partial"
                relation_edges.append(
                    VolumetricRelationEdge(
                        subject_id=a_id,
                        object_id=b_id,
                        relation="supported_by",
                        confidence=min(1.0, 0.45 + 0.55 * ov),
                        overlap_xy_ratio=ov,
                        vertical_gap_m=vgap_top,
                        observability=obs_flag,
                    )
                )

    # 5b. Grounded static-plane support (`plane:0`, `plane:1`, ...):
    # Under steep/overhead views, a solid grounded object self-occludes its own base at its local support plane;
    # classify as grounded on its local plane unless a calibrated ray positively carves an air gap underneath!
    for a_id in eids_list:
        if supported_by_map[a_id]:
            continue
        a_meta = visible_meta_by_id[a_id]
        a_h = a_meta["height"]
        a_obb = a_meta["obb"]
        local_z = float(a_meta.get("local_plane_z_m", z_plane))
        local_pid = str(a_meta.get("local_plane_id", "plane:0"))
        vgap_plane = float(a_h.z_min_m - local_z)
        if vgap_plane < -0.015:
            continue
        directly_grounded = vgap_plane <= (support_gap_tol_m + 0.008)
        airborne_carved = (
            not directly_grounded
            and _is_underside_gap_observed_free(
                a_obb.center_xyz_m[0], a_obb.center_xyz_m[1], local_z, a_h.z_min_m, views
            )
        )
        if directly_grounded or (not airborne_carved and vgap_plane <= 0.16):
            supported_by_map[a_id].append(local_pid)
            # Extend self-occluded grounded OBB down to its supporting plane so center/extents reflect the solid body
            if not directly_grounded:
                z_top = a_h.z_max_m
                full_dz = max(a_obb.extents_xyz_m[2], z_top - local_z)
                full_cz = local_z + 0.5 * full_dz
                visible_meta_by_id[a_id]["obb"] = OrientedBox3D(
                    center_xyz_m=(a_obb.center_xyz_m[0], a_obb.center_xyz_m[1], full_cz),
                    extents_xyz_m=(a_obb.extents_xyz_m[0], a_obb.extents_xyz_m[1], full_dz),
                    rotation_3x3=a_obb.rotation_3x3,
                    principal_axis_xyz=a_obb.principal_axis_xyz,
                    up_alignment_cos=a_obb.up_alignment_cos,
                )
            relation_edges.append(
                VolumetricRelationEdge(
                    subject_id=a_id,
                    object_id=local_pid,
                    relation="supported_by",
                    confidence=0.95 if directly_grounded else 0.80,
                    overlap_xy_ratio=1.0,
                    vertical_gap_m=vgap_plane,
                    observability="verified" if directly_grounded else "partial",
                )
            )

    # 5c. Adjacent / touching contact edges (`adjacent_contact`)
    for i in range(len(eids_list)):
        a_id = eids_list[i]
        a_h = visible_meta_by_id[a_id]["height"]
        a_obb = visible_meta_by_id[a_id]["obb"]
        for j in range(i + 1, len(eids_list)):
            b_id = eids_list[j]
            if (
                b_id in supported_by_map[a_id]
                or a_id in supported_by_map[b_id]
                or b_id in contained_in_map[a_id]
                or a_id in contained_in_map[b_id]
            ):
                continue
            b_h = visible_meta_by_id[b_id]["height"]
            b_obb = visible_meta_by_id[b_id]["obb"]
            # Fast bounding-sphere pre-filter
            r_sum = 0.5 * (
                float(np.linalg.norm(a_obb.extents_array())) + float(np.linalg.norm(b_obb.extents_array()))
            ) + adjacent_contact_tol_m
            if float(np.linalg.norm(a_obb.center_array() - b_obb.center_array())) > r_sum:
                continue
            z_overlap = min(a_h.z_max_m, b_h.z_max_m) - max(a_h.z_min_m, b_h.z_min_m)
            if z_overlap < -adjacent_contact_tol_m:
                continue
            d_surf = _min_surface_distance_m(visible_pts_by_id[a_id], visible_pts_by_id[b_id])
            if d_surf <= adjacent_contact_tol_m:
                conf = float(np.clip(1.0 - d_surf / max(adjacent_contact_tol_m * 1.5, 1e-4), 0.35, 1.0))
                relation_edges.append(
                    VolumetricRelationEdge(
                        subject_id=a_id,
                        object_id=b_id,
                        relation="adjacent_contact",
                        confidence=conf,
                        overlap_xy_ratio=0.0,
                        vertical_gap_m=d_surf,
                        observability="verified",
                    )
                )

    states_3d: dict[str, ObjectState3D] = {}
    for eid in eids_list:
        cand = visible_meta_by_id[eid]
        n_cams = len(cand["camera_ids"])
        vis_state = "verified" if n_cams >= 1 else "partial"
        meta = dict(cand["cavity"])
        meta["point_count"] = int(len(cand["pts_w"]))
        meta["backface_observed"] = bool(n_cams >= 2)
        prev_st = prev_states.get(eid) if prev_states else None
        is_anon_eid = _is_anonymous_entity_id(eid)
        is_res = bool(
            is_anon_eid
            and (
                "rgbd_residual_unmasked" in cand["provenance"]
                or cand["entity_id_hint"] is None
            )
        )
        promoted_from = prev_st.promoted_from_residual_id if prev_st is not None else None
        proj_boxes = _project_obb_bboxes_by_cam(
            cand["obb"],
            cand["pts_w"],
            views,
            cand["camera_ids"],
        )
        obs_cam_pos = [
            views_by_id[cid].world_from_camera_4x4[:3, 3]
            for cid in cand["camera_ids"]
            if cid in views_by_id
        ]
        shaft_info = estimate_standing_shaft_3d(
            cand["pts_w"],
            support_plane_z_m=float(cand.get("local_plane_z_m", z_plane)),
            camera_positions_w=obs_cam_pos,
            is_concave_container=bool(cand["cavity"].get("is_concave_container", False)),
            obb=cand["obb"],
            height=cand["height"],
        )
        meta["is_tall_standing"] = bool(shaft_info["is_tall_standing"])
        cand_zone = str(cand.get("support_zone") or "table")
        meta["support_zone"] = cand_zone
        states_3d[eid] = ObjectState3D(
            entity_id=eid,
            obb=cand["obb"],
            height=cand["height"],
            surface_ref=None,
            voxel_count=int(cand["voxel_count"]),
            mean_lab=cand["mean_lab"],
            lab_hist=cand["lab_hist"],
            supported_by=tuple(sorted(set(supported_by_map[eid]))),
            contained_in=tuple(sorted(set(contained_in_map[eid]))),
            visibility=vis_state,
            observing_camera_ids=cand["camera_ids"],
            last_verified_cursor=cursor,
            provenance_sources=cand["provenance"],
            metrics=meta,
            projected_bboxes_by_cam=proj_boxes,
            is_residual=is_res,
            promoted_from_residual_id=promoted_from,
            base_contact_xy_m=shaft_info["base_contact_xy_m"],
            standing_axis_xyz=shaft_info["standing_axis_xyz"],
            parallax_corrected=bool(shaft_info["parallax_corrected"]),
            support_zone=cand_zone,
        )

    # Step 6: Mandatory ray-visibility & occlusion honesty for unmatched prior entities!
    # An entity absent from current clustering is preserved as `occluded` / `out_of_fov` / `unknown`
    # whenever depth rays are blocked/masked/out-of-FOV; ONLY positively observed-free rays retire it.
    if prev_states:
        for peid, pstate in prev_states.items():
            if peid in states_3d:
                continue
            if pstate.visibility == "held":
                states_3d[peid] = pstate
                continue
            ray_status, ray_info = _evaluate_obb_ray_visibility(pstate.obb, views)
            if ray_status == "observed_free":
                # Positively verified gone -> omit from active entity_states_3d so SceneStateDiff emits `disappeared_observed_free`
                continue
            vis_mapped = (
                "occluded"
                if ray_status in ("occluded", "masked")
                else ("out_of_fov" if ray_status == "out_of_fov" else "unknown")
            )
            states_3d[peid] = ObjectState3D(
                entity_id=pstate.entity_id,
                obb=pstate.obb,
                height=pstate.height,
                surface_ref=pstate.surface_ref,
                voxel_count=pstate.voxel_count,
                mean_lab=pstate.mean_lab,
                lab_hist=pstate.lab_hist,
                supported_by=pstate.supported_by,
                contained_in=pstate.contained_in,
                visibility=vis_mapped,
                observing_camera_ids=(),
                last_verified_cursor=pstate.last_verified_cursor,
                provenance_sources=pstate.provenance_sources,
                metrics={**dict(pstate.metrics), "ray_visibility_status": ray_status, **ray_info},
                projected_bboxes_by_cam=MappingProxyType({}),
                is_residual=pstate.is_residual,
                promoted_from_residual_id=pstate.promoted_from_residual_id,
                base_contact_xy_m=pstate.base_contact_xy_m,
                standing_axis_xyz=pstate.standing_axis_xyz,
                parallax_corrected=pstate.parallax_corrected,
                support_zone=pstate.support_zone,
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pile_unmerged_count = sum(1 for st in states_3d.values() if "rgbd_pile_unmerged" in st.provenance_sources)
    return VolumetricEntityGraphResult(
        entity_states_3d=MappingProxyType(states_3d),
        relation_edges=tuple(relation_edges),
        support_plane_z_m=z_plane,
        mode=mode,
        latency_ms=elapsed_ms,
        metrics={
            "camera_count": len(views),
            "resolutions": resolutions,
            "effective_strides": effective_strides,
            "input_point_count": input_point_count,
            "foreground_point_count": foreground_point_count,
            "candidate_cluster_count": len(candidates),
            "entity_count": len(states_3d),
            "edge_count": len(relation_edges),
            "mask_hint_count": len(mask_hints),
            "residual_unmasked_entity_count": int(residual_entity_count),
            "residual_table_entity_count": int(residual_table_count),
            "residual_receptacle_entity_count": int(residual_receptacle_count),
            "pile_unmerged_entity_count": int(pile_unmerged_count),
            "unmerge_crowded_clusters": unmerge_mode_norm,
            "monocular_2d_table_contact_count": len(monocular_contacts),
            "monocular_2d_table_contacts": monocular_contacts,
            "roi_clipped": roi_bounds_m is not None,
            "support_planes_z_m": [round(float(pl["z_m"]), 5) for pl in support_planes],
            "next_entity_seq": int(next_seq),
        },
    )


def _symmetric_obb_rotation_deg(obb_a: OrientedBox3D, obb_b: OrientedBox3D) -> float:
    """Compute minimal rotation angle (deg) accounting for 180-deg and square 90-deg XY OBB symmetry."""
    Ra = obb_a.rotation_matrix()
    Rb = obb_b.rotation_matrix()
    asp_a = max(obb_a.extents_xyz_m[0], obb_a.extents_xyz_m[1]) / max(min(obb_a.extents_xyz_m[0], obb_a.extents_xyz_m[1]), 1e-6)
    asp_b = max(obb_b.extents_xyz_m[0], obb_b.extents_xyz_m[1]) / max(min(obb_b.extents_xyz_m[0], obb_b.extents_xyz_m[1]), 1e-6)
    sym_mats = [np.eye(3), np.diag([-1.0, -1.0, 1.0])]
    if asp_a <= 1.22 and asp_b <= 1.22:
        # Near-square footprint has 90-degree rotational axis ambiguity under discrete pixel sampling
        sym_mats.extend(
            [
                np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
                np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            ]
        )
    best_deg = 180.0
    for S in sym_mats:
        dR = Ra.T @ (Rb @ S)
        tr = float(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))
        ang = float(math.degrees(math.acos(tr)))
        if ang < best_deg:
            best_deg = ang
    return best_deg


def compute_scene_delta(
    before_states: Mapping[str, ObjectState3D],
    after_states: Mapping[str, ObjectState3D],
    *,
    before_cursor: Any,
    after_cursor: Any,
    before_edges: Sequence[VolumetricRelationEdge] = (),
    after_edges: Sequence[VolumetricRelationEdge] = (),
    after_views: Sequence[CalibratedViewAdapter] | None = None,
    entity_ids: Sequence[str] | None = None,
    translation_threshold_m: float = 0.012,
    rotation_threshold_deg: float = 8.0,
    lift_threshold_m: float = 0.015,
) -> SceneStateDiff:
    """Compute evidence-gated ``pre -> post`` volumetric ``SceneStateDiff``.

    Mandatory occlusion honesty: any entity occluded, masked, or out-of-FOV in ``after``
    (or lacking positive ``observed_free`` ray confirmation when absent) MUST report
    ``delta_class="occluded_unknown"`` and is NEVER misclassified as disappeared.
    """
    t0 = time.perf_counter()
    if entity_ids is not None:
        target_ids = list(dict.fromkeys(str(eid) for eid in entity_ids))
    else:
        target_ids = sorted(set(before_states.keys()) | set(after_states.keys()))

    deltas: dict[str, ObjectStateDelta] = {}
    changed_ids: list[str] = []
    unobserved_ids: list[str] = []

    for eid in target_ids:
        b = before_states.get(eid)
        a = after_states.get(eid)

        # Case 1: Appeared in `after`
        if b is None and a is not None:
            if a.visibility in ("verified", "partial"):
                deltas[eid] = ObjectStateDelta(
                    entity_id=eid,
                    before_cursor=before_cursor,
                    after_cursor=after_cursor,
                    delta_class="appeared",
                    translation_xyz_m=None,
                    translation_norm_m=None,
                    rotation_angle_deg=None,
                    tilt_change_deg=None,
                    height_p50_delta_m=None,
                    support_added=a.supported_by,
                    support_removed=(),
                    containment_added=a.contained_in,
                    containment_removed=(),
                    before_visibility="unknown",
                    after_visibility=a.visibility,
                    reason="entity_appeared_in_after_snapshot",
                )
                changed_ids.append(eid)
            else:
                deltas[eid] = ObjectStateDelta(
                    entity_id=eid,
                    before_cursor=before_cursor,
                    after_cursor=after_cursor,
                    delta_class="occluded_unknown",
                    translation_xyz_m=None,
                    translation_norm_m=None,
                    rotation_angle_deg=None,
                    tilt_change_deg=None,
                    height_p50_delta_m=None,
                    support_added=(),
                    support_removed=(),
                    containment_added=(),
                    containment_removed=(),
                    before_visibility="unknown",
                    after_visibility=a.visibility,
                    reason="entity_unobserved_in_after_snapshot",
                )
                unobserved_ids.append(eid)
            continue

        # Case 2: Present in `before`, absent from `after` -> MUST verify observed_free rays!
        if b is not None and a is None:
            if after_views is not None:
                ray_status, ray_info = _evaluate_obb_ray_visibility(b.obb, after_views)
            else:
                # Without calibrated after_views, cannot fabricate observed_free unless already absent in verified build!
                ray_status, ray_info = ("unknown", {"reason": "no_after_views_supplied"})

            if ray_status == "observed_free":
                deltas[eid] = ObjectStateDelta(
                    entity_id=eid,
                    before_cursor=before_cursor,
                    after_cursor=after_cursor,
                    delta_class="disappeared_observed_free",
                    translation_xyz_m=None,
                    translation_norm_m=None,
                    rotation_angle_deg=None,
                    tilt_change_deg=None,
                    height_p50_delta_m=None,
                    support_added=(),
                    support_removed=b.supported_by,
                    containment_added=(),
                    containment_removed=b.contained_in,
                    before_visibility=b.visibility,
                    after_visibility="unknown",
                    reason="prior_obb_positively_carved_observed_free",
                    metrics=ray_info,
                )
                changed_ids.append(eid)
            else:
                mapped_vis = "occluded" if ray_status in ("occluded", "masked") else ("out_of_fov" if ray_status == "out_of_fov" else "unknown")
                deltas[eid] = ObjectStateDelta(
                    entity_id=eid,
                    before_cursor=before_cursor,
                    after_cursor=after_cursor,
                    delta_class="occluded_unknown",
                    translation_xyz_m=None,
                    translation_norm_m=None,
                    rotation_angle_deg=None,
                    tilt_change_deg=None,
                    height_p50_delta_m=None,
                    support_added=(),
                    support_removed=(),
                    containment_added=(),
                    containment_removed=(),
                    before_visibility=b.visibility,
                    after_visibility=mapped_vis,
                    reason=f"absent_entity_not_observed_free:{ray_status}",
                    metrics=ray_info,
                )
                unobserved_ids.append(eid)
            continue

        assert b is not None and a is not None

        # Case 3: Unobserved / occluded / out-of-FOV in either `before` or `after` -> MANDATORY `occluded_unknown`!
        if b.visibility not in ("verified", "partial") or a.visibility not in ("verified", "partial"):
            deltas[eid] = ObjectStateDelta(
                entity_id=eid,
                before_cursor=before_cursor,
                after_cursor=after_cursor,
                delta_class="occluded_unknown",
                translation_xyz_m=None,
                translation_norm_m=None,
                rotation_angle_deg=None,
                tilt_change_deg=None,
                height_p50_delta_m=None,
                support_added=(),
                support_removed=(),
                containment_added=(),
                containment_removed=(),
                before_visibility=b.visibility,
                after_visibility=a.visibility,
                reason=f"entity_unobserved_before_{b.visibility}_after_{a.visibility}",
                metrics=dict(a.metrics),
            )
            unobserved_ids.append(eid)
            continue

        # Case 4: Both `before` and `after` are visibly verified -> compute geometric & relational delta
        t_vec = a.obb.center_array() - b.obb.center_array()
        t_norm = float(np.linalg.norm(t_vec))
        rot_deg = _symmetric_obb_rotation_deg(b.obb, a.obb)
        tilt_a = math.degrees(math.asin(float(np.clip(a.obb.up_alignment_cos, 0.0, 1.0))))
        tilt_b = math.degrees(math.asin(float(np.clip(b.obb.up_alignment_cos, 0.0, 1.0))))
        ext_a_s = sorted(a.obb.extents_xyz_m)
        ext_b_s = sorted(b.obb.extents_xyz_m)
        well_conditioned_3d_axis = (
            (ext_a_s[2] / max(ext_a_s[1], 1e-6)) >= 1.65
            and (ext_b_s[2] / max(ext_b_s[1], 1e-6)) >= 1.65
        )
        tilt_delta = abs(tilt_a - tilt_b) if well_conditioned_3d_axis else 0.0
        h_delta = float(a.height.z_p50_m - b.height.z_p50_m)

        b_sup, a_sup = set(b.supported_by), set(a.supported_by)
        b_con, a_con = set(b.contained_in), set(a.contained_in)
        sup_added = tuple(sorted(a_sup - b_sup))
        sup_removed = tuple(sorted(b_sup - a_sup))
        con_added = tuple(sorted(a_con - b_con))
        con_removed = tuple(sorted(b_con - a_con))

        moved_t = t_norm >= float(translation_threshold_m)
        moved_r = rot_deg >= float(rotation_threshold_deg) or tilt_delta >= float(rotation_threshold_deg)

        if con_added:
            d_class = "placed_in"
            reason = f"contained_in_added:{','.join(con_added)}"
        elif con_removed:
            d_class = "removed_from"
            reason = f"contained_in_removed:{','.join(con_removed)}"
        elif h_delta >= float(lift_threshold_m) and not a.supported_by:
            d_class = "lifted"
            reason = "entity_lifted_above_support"
        elif sup_added and (sup_removed or moved_t):
            d_class = "placed_on"
            reason = f"supported_by_changed:{','.join(sup_added)}"
        elif moved_t and moved_r:
            d_class = "translated_and_rotated"
            reason = "entity_translated_and_rotated"
        elif moved_t:
            d_class = "translated"
            reason = "entity_translated"
        elif moved_r:
            d_class = "rotated"
            reason = "entity_rotated"
        else:
            d_class = "stationary"
            reason = "entity_verified_stationary"

        deltas[eid] = ObjectStateDelta(
            entity_id=eid,
            before_cursor=before_cursor,
            after_cursor=after_cursor,
            delta_class=d_class,
            translation_xyz_m=(float(t_vec[0]), float(t_vec[1]), float(t_vec[2])),
            translation_norm_m=t_norm,
            rotation_angle_deg=rot_deg,
            tilt_change_deg=tilt_delta,
            height_p50_delta_m=h_delta,
            support_added=sup_added,
            support_removed=sup_removed,
            containment_added=con_added,
            containment_removed=con_removed,
            before_visibility=b.visibility,
            after_visibility=a.visibility,
            reason=reason,
        )
        if d_class != "stationary":
            changed_ids.append(eid)

    # Edge-level diff across support & containment relations
    def _edge_key(e: VolumetricRelationEdge) -> tuple[str, str, str]:
        return (e.subject_id, e.object_id, e.relation)

    b_sup_edges = {_edge_key(e): e for e in before_edges if e.relation == "supported_by"}
    a_sup_edges = {_edge_key(e): e for e in after_edges if e.relation == "supported_by"}
    b_con_edges = {_edge_key(e): e for e in before_edges if e.relation == "contained_in"}
    a_con_edges = {_edge_key(e): e for e in after_edges if e.relation == "contained_in"}

    sup_e_added = tuple(e for k, e in a_sup_edges.items() if k not in b_sup_edges)
    sup_e_removed = tuple(e for k, e in b_sup_edges.items() if k not in a_sup_edges)
    con_e_added = tuple(e for k, e in a_con_edges.items() if k not in b_con_edges)
    con_e_removed = tuple(e for k, e in b_con_edges.items() if k not in a_con_edges)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SceneStateDiff(
        before_cursor=before_cursor,
        after_cursor=after_cursor,
        entity_deltas=deltas,
        changed_entity_ids=tuple(changed_ids),
        unobserved_entity_ids=tuple(unobserved_ids),
        support_edges_added=sup_e_added,
        support_edges_removed=sup_e_removed,
        containment_edges_added=con_e_added,
        containment_edges_removed=con_e_removed,
        latency_ms=elapsed_ms,
    )
