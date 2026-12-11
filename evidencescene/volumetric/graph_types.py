"""Core immutable volumetric entity graph datatypes, view adapters, and Lab color helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

VOLUMETRIC_RELATIONS = frozenset({"supported_by", "contained_in", "adjacent_contact", "part_of"})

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

OBB_EXTENT_PROVENANCES = frozenset(
    {
        "observed_material",
        "conservative_inferred_space",
    }
)

OBB_EXTENT_UNDERDETERMINED = frozenset(
    {
        "partial_support",
        "assumed_plane",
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
        flat = flat[np.linspace(0, len(flat) - 1, max_samples, dtype=np.intp)]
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


_COLOR_ANCHORS_SRGB: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("red", (220, 35, 35)), ("red", (150, 25, 25)), ("orange", (235, 130, 30)),
    ("yellow", (235, 220, 40)), ("green", (40, 175, 55)), ("green", (30, 110, 40)),
    ("cyan", (40, 195, 210)), ("blue", (40, 85, 220)), ("blue", (25, 45, 130)),
    ("purple", (140, 50, 190)), ("purple", (70, 25, 95)),
    ("pink", (240, 145, 180)), ("brown", (130, 75, 40)),
)


@lru_cache(maxsize=1)
def _color_prototypes_lab() -> tuple[tuple[str, tuple[float, float, float]], ...]:
    out: list[tuple[str, tuple[float, float, float]]] = []
    for name, rgb in _COLOR_ANCHORS_SRGB:
        lab = cv2.cvtColor(np.array([[rgb]], dtype=np.uint8), cv2.COLOR_RGB2LAB)[0, 0]
        out.append((name, (float(lab[0]) * (100.0 / 255.0), float(lab[1]) - 128.0, float(lab[2]) - 128.0)))
    return tuple(out)


def dominant_color_from_lab(mean_lab: Sequence[float] | None) -> str:
    """Map calibrated OpenCV 8-bit Lab ``(L_u8, a_u8, b_u8)`` deterministically to a color label."""
    if mean_lab is None or len(mean_lab) < 3:
        return "unknown"
    try:
        l_u8, a_u8, b_u8 = float(mean_lab[0]), float(mean_lab[1]), float(mean_lab[2])
    except (TypeError, ValueError):
        return "unknown"
    if not (math.isfinite(l_u8) and math.isfinite(a_u8) and math.isfinite(b_u8)):
        return "unknown"
    if l_u8 <= 0.0 and abs(a_u8 - 128.0) < 1e-6 and abs(b_u8 - 128.0) < 1e-6:
        return "unknown"
    l_star = float(np.clip(l_u8, 0.0, 255.0)) * (100.0 / 255.0)
    a_star, b_star = a_u8 - 128.0, b_u8 - 128.0
    chroma = math.hypot(a_star, b_star)
    if chroma < 10.0:
        return "black" if l_star < 25.0 else ("white" if l_star > 78.0 else "gray")
    if l_star < 14.0 and chroma < 18.0:
        return "black"
    best_name, best_dist = "unknown", float("inf")
    for name, (pl, pa, pb) in _color_prototypes_lab():
        dist = math.sqrt(0.45 * (l_star - pl) ** 2 + (a_star - pa) ** 2 + (b_star - pb) ** 2)
        if dist < best_dist:
            best_dist, best_name = dist, name
    return best_name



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
    far_plane_is_free_space: bool = False
    robot_surface_masks: Mapping[tuple[str, str], np.ndarray] | None = None
    observation_id: str = ""
    sensor_clock_id: str = ""
    observation_ns: int | None = None
    pose_source: str = "calibrated_known"
    _finite_fg_count_cache: int | None = field(default=None, init=False, repr=False, compare=False)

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
            far_plane_is_free_space=bool(self.far_plane_is_free_space),
            robot_surface_masks=self.robot_surface_masks,
            observation_id=str(self.observation_id or ""),
            sensor_clock_id=str(self.sensor_clock_id or "evidencescene-clock"),
            observation_ns=self.observation_ns,
            pose_source=str(self.pose_source or "calibrated_known"),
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
            far_plane_is_free_space=bool(cf.far_plane_is_free_space),
            robot_surface_masks=cf.robot_surface_masks,
            observation_id=str(cf.observation_id or ""),
            sensor_clock_id=str(cf.sensor_clock_id or ""),
            observation_ns=cf.observation_ns,
            pose_source=str(cf.pose_source or "calibrated_known"),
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

    def has_verified_finite_foreground_depth(self, min_finite_pixels: int = 16) -> bool:
        """Return True iff this view declares open-backdrop far-plane free space AND has non-dropout finite depth."""
        if not self.far_plane_is_free_space:
            return False
        cnt = self._finite_fg_count_cache
        if cnt is None:
            cnt = int(np.count_nonzero(self.effective_valid_mask()))
            object.__setattr__(self, "_finite_fg_count_cache", cnt)
        return cnt >= int(min_finite_pixels)

    def far_plane_free_at(self, vi: np.ndarray, ui: np.ndarray) -> np.ndarray:
        """Classify ``(vi, ui)`` pixels as ``observed_free_far_plane`` (zero fabricated depth).

        Strictly requires:
          1. ``far_plane_is_free_space=True`` on this calibrated frame;
          2. Verified finite workspace foreground depth in this frame (not a dead/dropped depth stream);
          3. Raw pixel depth is strictly ``NaN`` or ``+inf`` (distinct from ``0.0`` dropout or finite surfaces);
          4. Pixel is NOT masked out by ``exclude_mask`` (robot/arm) or ``valid_mask == False`` (warped border).
        """
        n = int(len(vi))
        if n == 0 or not self.has_verified_finite_foreground_depth():
            return np.zeros((n,), dtype=np.bool_)
        z_raw = np.asarray(self.depth_m[vi, ui], dtype=np.float64)
        fp = np.isnan(z_raw) | np.isposinf(z_raw)
        if self.valid_mask is not None:
            fp &= np.asarray(self.valid_mask[vi, ui], dtype=np.bool_)
        if self.exclude_mask is not None:
            fp &= ~np.asarray(self.exclude_mask[vi, ui], dtype=np.bool_)
        return fp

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
    concept_label: str | None = None
    observed_instance_mask: bool = False
    mask_derivation: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")
        if self.mask_derivation not in (None, "reconciled_instances", "spatial_prompt", "projected_text_crop"):
            raise ValueError("Unknown instance mask derivation")
        if self.mask_derivation and (self.observed_instance_mask or self.mask_bool_hw is None):
            raise ValueError("Derived mask evidence requires a separate measured mask")
        if not isinstance(self.observed_instance_mask, bool) or (self.observed_instance_mask and self.mask_bool_hw is None):
            raise ValueError("observed_instance_mask requires a boolean flag and a measured mask")
        if self.concept_label is not None and (not isinstance(self.concept_label, str) or not self.concept_label.strip()):
            raise ValueError("concept_label must be a non-empty string or None")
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

    def corners_3d(self) -> np.ndarray:
        """Return ``(8, 3)`` world-frame coordinates of all eight OBB vertices."""
        c = self.center_array()
        h = 0.5 * self.extents_array()
        R = self.rotation_matrix()
        signs = np.array(
            [
                [-1.0, -1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        return (signs * h[None, :]) @ R.T + c[None, :]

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
    # What the published OBB extent actually represents. ``observed_material`` means the
    # box is bounded by measured material; ``conservative_inferred_space`` means it was
    # extended beyond measured material by an explicit support hypothesis. The observed
    # HeightDistribution3D is never widened by this marker, so consumers can compare the
    # two instead of reading a hypothesized floor as measured surface.
    obb_extent_provenance: str = "observed_material"
    obb_extent_underdetermined: str | None = None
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

    concept_label: str | None = None
    part_of: tuple[str, ...] = ()
    mask_confidence: float | None = None
    shape_descriptors: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.entity_id, str) or not self.entity_id.strip():
            raise ValueError("entity_id must be a non-empty string")
        if self.visibility not in ENTITY_VISIBILITY_STATES:
            raise ValueError(f"Invalid visibility {self.visibility!r}")
        op = str(self.obb_extent_provenance or "observed_material").strip()
        if op not in OBB_EXTENT_PROVENANCES:
            raise ValueError(
                f"Invalid obb_extent_provenance {op!r}; expected one of {sorted(OBB_EXTENT_PROVENANCES)}"
            )
        object.__setattr__(self, "obb_extent_provenance", op)
        ud = self.obb_extent_underdetermined
        if ud is not None:
            ud = str(ud).strip()
            if ud not in OBB_EXTENT_UNDERDETERMINED:
                raise ValueError(
                    f"Invalid obb_extent_underdetermined {ud!r}; expected one of "
                    f"{sorted(OBB_EXTENT_UNDERDETERMINED)} or None"
                )
        object.__setattr__(self, "obb_extent_underdetermined", ud)
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, "part_of", tuple(str(p) for p in (self.part_of or ())))
        if self.mask_confidence is not None:
            object.__setattr__(self, "mask_confidence", round(float(self.mask_confidence), 4))
        if self.shape_descriptors is not None:
            object.__setattr__(self, "shape_descriptors", MappingProxyType(dict(self.shape_descriptors)))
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
            "concept_label": self.concept_label,
            "obb": self.obb.to_dict(),
            "height": self.height.to_dict(),
            "obb_extent_provenance": self.obb_extent_provenance,
            "obb_extent_underdetermined": self.obb_extent_underdetermined,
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
            "dominant_color": dominant_color_from_lab(self.mean_lab),
            "supported_by": list(self.supported_by),
            "contained_in": list(self.contained_in),
            "part_of": list(self.part_of),
            "mask_confidence": self.mask_confidence,
            "shape_descriptors": dict(self.shape_descriptors) if self.shape_descriptors is not None else None,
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
            "label_ambiguity": bool(self.metrics.get("label_ambiguity", False)),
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
    support_planes: tuple[Mapping[str, Any], ...] = ()
    observed_mask_indices: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    entity_mask_indices: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    entity_surface_points: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

