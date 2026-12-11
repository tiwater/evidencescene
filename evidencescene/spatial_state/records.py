"""In-process scene publication for measured surfaces and observability-conditioned entity poses."""

from __future__ import annotations

from evidencescene.protocol.requests import (
    ENTITY_FOV_STATUSES as _L0_ENTITY_FOV_STATUSES,
    ENTITY_LIFECYCLE_STATES as _L0_ENTITY_LIFECYCLE_STATES,
)

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
import hashlib
import json
import re
from threading import Condition, Lock
from time import monotonic_ns
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import numpy as np

from evidencescene.observability.factor_graph_observability import SchurGateCriteria, SchurObservabilityReport
from evidencescene.observability.task_observability import TaskObservability, evaluate_task_information, inspection_point_jacobian
from evidencescene.primitives.mask_depth_pca_pose import backproject_masked_depth_points
from evidencescene.primitives.geometry import _transform_points, _validate_rigid_transform
from evidencescene.protocol.errors import RevisionConflict, SceneCapacityError, SceneStateError
from evidencescene.protocol.types import SceneCursor
from evidencescene.surface.object_surface_fusion import measured_free_space_margin
from evidencescene.surface.persistent_static_surface import ObservationProvenance, PersistentSurfaceSnapshot


@dataclass(frozen=True)
class ObservationFreshness:
    status: str
    reason: str
    age_ns: int | None


def observation_freshness(observation: SemanticObservation | EntityPose | UnavailablePose, *, reference_ns: int,
                          reference_clock_id: str, maximum_age_ns: int) -> ObservationFreshness:
    """Evaluate the age of the source observation for a pinned semantic view or pose."""
    if type(reference_ns) is not int or reference_ns < 0:
        raise ValueError("Reference time must be a non-negative integer in nanoseconds")
    if type(maximum_age_ns) is not int or maximum_age_ns < 0:
        raise ValueError("Maximum age must be a non-negative integer in nanoseconds")
    if not isinstance(reference_clock_id, str) or not reference_clock_id.strip():
        raise ValueError("A reference clock domain is required")
    if observation.observation_ns is None:
        return ObservationFreshness("unknown", "missing_observation_time", None)
    if reference_clock_id != observation.sensor_clock_id:
        return ObservationFreshness("unknown", "different_clock_domains", None)
    age = reference_ns - observation.observation_ns
    if age < 0:
        return ObservationFreshness("unknown", "reference_precedes_observation", None)
    if age > maximum_age_ns:
        return ObservationFreshness("stale", "maximum_age_exceeded", age)
    return ObservationFreshness("fresh", "within_maximum_age", age)


@dataclass(frozen=True)
class GeometryRef:
    owner_id: str
    owner_epoch: int
    owner_version: int


@dataclass(frozen=True)
class MeasuredSurface:
    reference: GeometryRef
    frame_id: str
    ready: bool
    reason: str
    sensor_clock_id: str
    oldest_contributing_ns: int | None
    newest_contributing_ns: int | None
    evidence: tuple[ObservationProvenance, ...]
    compacted_observation_count: int
    _vertices: bytes = field(repr=False)
    _colors: bytes = field(repr=False)
    _triangles: bytes = field(repr=False)

    @property
    def vertices_m(self) -> np.ndarray:
        return np.frombuffer(self._vertices, dtype=np.float64).reshape(-1, 3)

    @property
    def colors_rgb_u8(self) -> np.ndarray:
        return np.frombuffer(self._colors, dtype=np.uint8).reshape(-1, 3)

    @property
    def triangles(self) -> np.ndarray:
        return np.frombuffer(self._triangles, dtype=np.int32).reshape(-1, 3)

    @property
    def mesh_bytes(self) -> int:
        return len(self._vertices) + len(self._colors) + len(self._triangles)


@dataclass(frozen=True)
class ObjectSurface:
    """Measured surfels in an entity frame, pinned to a producer revision."""

    entity_id: str
    reference: GeometryRef
    observation_ids: tuple[str, ...]
    _points: bytes = field(repr=False)
    _support: bytes = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.entity_id, str) or not self.entity_id.strip():
            raise ValueError("Entity frame is required")
        ref = self.reference
        if not isinstance(ref.owner_id, str) or not ref.owner_id.strip() or any(
            type(i) is not int or i < 0 for i in (ref.owner_epoch, ref.owner_version)
        ):
            raise ValueError("Invalid geometry reference")
        if type(self.observation_ids) is not tuple or any(
            not isinstance(i, str) or not i.strip() for i in self.observation_ids
        ):
            raise ValueError("Expected immutable observation identifiers")
        if type(self._points) is not bytes or type(self._support) is not bytes:
            raise ValueError("Expected immutable surfel buffers")
        if len(self.points_m) != len(self.support) or (len(self.support) and not self.observation_ids):
            raise ValueError("Each surfel needs support and a traceable source")
        if not np.isfinite(self.points_m).all() or (self.support < 1).any():
            raise ValueError("Invalid measured surfels")

    @classmethod
    def from_points(cls, entity_id, reference, observation_ids, points_m, support):
        """Freeze the points and support arrays exported by a surface owner."""
        points = np.asarray(points_m, dtype=np.float64)
        counts = np.asarray(support)
        if points.ndim != 2 or points.shape[1] != 3 or counts.shape != (len(points),):
            raise ValueError("Expected Nx3 points and N support counts")
        if counts.dtype.kind not in "iu":
            raise ValueError("Support counts must be integers")
        return cls(entity_id, reference, tuple(observation_ids), points.tobytes(),
                   counts.astype(np.int64, copy=False).tobytes())

    @property
    def points_m(self) -> np.ndarray:
        return np.frombuffer(self._points, dtype=np.float64).reshape(-1, 3)

    @property
    def support(self) -> np.ndarray:
        return np.frombuffer(self._support, dtype=np.int64)

    @property
    def mesh_bytes(self) -> int:
        return len(self._points) + len(self._support)


@dataclass(frozen=True)
class PoseTangent:
    """Basis of the graph's marginal information; angular units rad, linear units m."""

    transform: str
    perturbation_side: str
    order: str = field(default="rx_ry_rz_tx_ty_tz", init=False)

    def __post_init__(self):
        if self.transform not in ("scene_from_entity", "entity_from_scene"):
            raise ValueError("Unknown pose tangent transform")
        if self.perturbation_side not in ("left", "right"):
            raise ValueError("Unknown pose perturbation side")

    def point_jacobian(self, scene_from_entity, entity_point_m):
        """Differentiate a scene-frame target in this pose producer's tangent basis."""
        forward = self.transform == "scene_from_entity"
        # Right perturbations of the forward pose and left perturbations of its
        # inverse act in entity coordinates. Rotate those derivatives into the scene.
        if forward == (self.perturbation_side == "right"):
            rows = scene_from_entity[:3, :3] @ inspection_point_jacobian(np.eye(4), entity_point_m)
        else:
            rows = inspection_point_jacobian(scene_from_entity, entity_point_m)
        return -rows if forward else rows


@dataclass(frozen=True)
class PoseAdmission:
    candidate_pose_index: int
    rank_by_tolerance_scale: tuple[tuple[str, int], ...]
    translational_min_singular_value: float
    translational_condition_number: float
    criteria: SchurGateCriteria | None
    tangent: PoseTangent | None = None


@dataclass(frozen=True)
class EntityPose:
    """Committed scene_from_entity transform with the observation used for admission."""

    entity_id: str
    revision: int
    source_id: str
    observation_id: str
    sensor_clock_id: str
    observation_ns: int
    marginal_pose_rank: int
    admission_reason: str
    _transform: bytes = field(repr=False)
    geometry: ObjectSurface | None = None
    admission: PoseAdmission | None = None
    _pose_information: bytes | None = field(default=None, repr=False)

    @property
    def scene_from_entity(self) -> np.ndarray:
        return np.frombuffer(self._transform, dtype=np.float64).reshape(4, 4)

    def surface_points_in_scene(self) -> np.ndarray | None:
        """Return a transformed copy of the local surfels bound to this pose revision."""
        if self.geometry is None:
            return None
        return _transform_points(self.geometry.points_m, self.scene_from_entity)


@dataclass(frozen=True)
class UnavailablePose:
    revision: int
    source_id: str
    observation_id: str
    sensor_clock_id: str
    observation_ns: int
    reason: str


@dataclass(frozen=True)
class SurfaceLocation:
    """Coordinate-wise median of measured pixels in a registered camera frame."""

    camera_frame: str
    calibration_id: str
    mask_id: str
    valid_pixel_count: int
    median_xyz_m: tuple[float, float, float]

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in (self.camera_frame, self.calibration_id, self.mask_id)):
            raise ValueError("Camera, calibration and mask identifiers are required")
        xyz = tuple(float(x) for x in self.median_xyz_m)
        if len(xyz) != 3 or not np.isfinite(xyz).all() or xyz[2] <= 0:
            raise ValueError("Surface location requires finite camera coordinates with positive depth")
        if type(self.valid_pixel_count) is not int or self.valid_pixel_count < 1:
            raise ValueError("Surface location requires measured pixels")
        object.__setattr__(self, "median_xyz_m", xyz)


@dataclass(frozen=True)
class LabelCorrection:
    model_label: str
    reviewer_id: str
    reason: str
    committed_cursor: SceneCursor | None = None

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.model_label, self.reviewer_id, self.reason)):
            raise ValueError("Original model label, reviewer and correction reason are required")
        if self.committed_cursor is not None and not isinstance(self.committed_cursor, SceneCursor):
            raise ValueError("Expected a scene cursor for the original review commit")


@dataclass(frozen=True)
class EntityAssociation:
    entity_id: str
    source_id: str
    evidence_id: str
    view_source_id: str
    observation_id: str
    candidate_index: int
    scene_id: str
    epoch: int

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in
                   (self.entity_id, self.source_id, self.evidence_id, self.view_source_id, self.observation_id, self.scene_id)):
            raise ValueError("An association requires a scoped entity ID, source and evidence")
        if type(self.candidate_index) is not int or self.candidate_index < 0:
            raise ValueError("Invalid association candidate index")
        if type(self.epoch) is not int or self.epoch < 0:
            raise ValueError("Invalid association epoch")


@dataclass(frozen=True)
class ImageCandidate:
    label: str
    bbox_xyxy: tuple[float, float, float, float]
    surface_location: SurfaceLocation | None = None
    description: str | None = None
    label_correction: LabelCorrection | None = None
    association: EntityAssociation | None = None
    crop_xyxy: tuple[int, int, int, int] | None = None
    crop_mask_id: str | None = None
    query_phrase: str | None = None

    def __post_init__(self):
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Candidate label is required")
        if self.query_phrase is not None and (not isinstance(self.query_phrase, str) or not self.query_phrase.strip()):
            raise ValueError("Expected a nonempty grounding query")
        if self.surface_location is not None and not isinstance(self.surface_location, SurfaceLocation):
            raise ValueError("Invalid surface location")
        if self.description is not None and (not isinstance(self.description, str) or not self.description.strip()):
            raise ValueError("Expected a non-empty region description")
        if self.label_correction is not None and not isinstance(self.label_correction, LabelCorrection):
            raise ValueError("Invalid label correction")
        if self.association is not None and not isinstance(self.association, EntityAssociation):
            raise ValueError("Invalid entity association")
        coords = tuple(float(value) for value in self.bbox_xyxy)
        if len(coords) != 4 or not np.isfinite(coords).all():
            raise ValueError("Expected four finite pixel coordinates")
        if self.crop_xyxy is not None or self.crop_mask_id is not None:
            if not isinstance(self.crop_mask_id, str) or not self.crop_mask_id.strip():
                raise ValueError("A mask-prompted crop needs a source mask ID")
            if self.crop_xyxy is None or len(self.crop_xyxy) != 4 or any(type(x) is not int for x in self.crop_xyxy):
                raise ValueError("Expected an integer crop rectangle")
            left, top, right, bottom = self.crop_xyxy
            if not (0 <= left <= coords[0] < coords[2] <= right and 0 <= top <= coords[1] < coords[3] <= bottom):
                raise ValueError("Detection must lie within its source crop")
            object.__setattr__(self, "crop_xyxy", tuple(self.crop_xyxy))
        object.__setattr__(self, "bbox_xyxy", coords)


@dataclass(frozen=True)
class MaskRegionMatch:
    source_id: str
    observation_id: str
    mask_id: str
    candidate_index: int | None
    best_iou: float
    runner_up_iou: float
    excluded_prompted_indices: tuple[int, ...]
    minimum_iou: float
    minimum_margin: float
    reason: str


_DEPTH_VERIFY_LOCK = Lock()
_DEPTH_SHA256_VERIFICATIONS = 0


def get_depth_verification_count() -> int:
    """Return the cumulative count of full-frame SHA-256 depth verifications executed in-process."""
    with _DEPTH_VERIFY_LOCK:
        return int(_DEPTH_SHA256_VERIFICATIONS)


def reset_depth_verification_count() -> None:
    """Reset the in-process full-frame SHA-256 depth verification counter (for diagnostics/benchmarks)."""
    global _DEPTH_SHA256_VERIFICATIONS
    with _DEPTH_VERIFY_LOCK:
        _DEPTH_SHA256_VERIFICATIONS = 0


def _record_depth_sha256_verification() -> None:
    global _DEPTH_SHA256_VERIFICATIONS
    with _DEPTH_VERIFY_LOCK:
        _DEPTH_SHA256_VERIFICATIONS += 1


@dataclass(frozen=True)
class VerifiedDepthBuffer:
    """Immutable uint16 depth grid verified once against a ``RegisteredDepth`` binding.

    Because the backing payload is immutable Python ``bytes`` and ``pixels`` exposes a
    read-only NumPy view over those exact bytes, repeated free-space or swept-path
    queries against the same camera observation can validate the binding in O(1)
    without re-copying or re-hashing the depth map on every query.
    """

    camera_frame: str
    calibration_id: str
    depth_mm_sha256: str
    image_shape: tuple[int, int]
    _data: bytes = field(repr=False)
    observation_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self._data, bytes):
            raise TypeError("VerifiedDepthBuffer requires immutable bytes backing")
        h, w = int(self.image_shape[0]), int(self.image_shape[1])
        if h <= 0 or w <= 0 or len(self._data) != h * w * 2:
            raise ValueError("VerifiedDepthBuffer byte length mismatches uint16 image_shape")
        object.__setattr__(self, "image_shape", (h, w))

    @cached_property
    def pixels(self) -> np.ndarray:
        """Read-only ``(H, W)`` uint16 view backed by the immutable verified bytes."""
        return np.frombuffer(self._data, dtype=np.uint16).reshape(self.image_shape)

    @property
    def nbytes(self) -> int:
        return len(self._data)


@dataclass(frozen=True)
class RegisteredDepth:
    camera_frame: str
    calibration_id: str
    depth_mm_sha256: str
    intrinsics: tuple[float, float, float, float]  # fx, fy, cx, cy

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in (self.camera_frame, self.calibration_id)):
            raise ValueError("Expected optical frame and calibration ID")
        if not re.fullmatch("[0-9a-f]{64}", self.depth_mm_sha256):
            raise ValueError("Expected a SHA-256 digest of registered uint16 depth")
        values = tuple(float(x) for x in self.intrinsics)
        if len(values) != 4 or not np.isfinite(values).all() or min(values[:2]) <= 0:
            raise ValueError("Invalid rectified pinhole intrinsics")
        object.__setattr__(self, "intrinsics", values)

    def pin_verified_depth(
        self,
        depth_mm,
        image_shape,
        *,
        observation_id: str | None = None,
        cursor: SceneCursor | None = None,
    ) -> VerifiedDepthBuffer:
        """Verify uint16 depth once and return an immutable ``VerifiedDepthBuffer`` reusable across queries."""
        expected_shape = (int(image_shape[0]), int(image_shape[1]))
        if isinstance(depth_mm, VerifiedDepthBuffer):
            if depth_mm.image_shape != expected_shape:
                raise ValueError("Expected uint16 millimetres in the registered image grid")
            if (
                depth_mm.depth_mm_sha256 != self.depth_mm_sha256
                or depth_mm.camera_frame != self.camera_frame
                or depth_mm.calibration_id != self.calibration_id
            ):
                raise RevisionConflict("Depth pixels differ from the published binding", cursor=cursor)
            if observation_id is not None and depth_mm.observation_id is not None and depth_mm.observation_id != observation_id:
                raise RevisionConflict("Verified depth belongs to a different observation", cursor=cursor)
            return depth_mm
        depth = np.asarray(depth_mm)
        if depth.dtype != np.uint16 or depth.shape != expected_shape:
            raise ValueError("Expected uint16 millimetres in the registered image grid")
        data = depth.tobytes()
        _record_depth_sha256_verification()
        if hashlib.sha256(data).hexdigest() != self.depth_mm_sha256:
            raise RevisionConflict("Depth pixels differ from the published binding", cursor=cursor)
        return VerifiedDepthBuffer(
            camera_frame=self.camera_frame,
            calibration_id=self.calibration_id,
            depth_mm_sha256=self.depth_mm_sha256,
            image_shape=expected_shape,
            _data=data,
            observation_id=observation_id,
        )

    def verified_pixels(self, depth_mm, image_shape, *, cursor: SceneCursor | None = None):
        expected_shape = (int(image_shape[0]), int(image_shape[1]))
        if isinstance(depth_mm, VerifiedDepthBuffer):
            if depth_mm.image_shape != expected_shape:
                raise ValueError("Expected uint16 millimetres in the registered image grid")
            if (
                depth_mm.depth_mm_sha256 != self.depth_mm_sha256
                or depth_mm.camera_frame != self.camera_frame
                or depth_mm.calibration_id != self.calibration_id
            ):
                raise RevisionConflict("Depth pixels differ from the published binding", cursor=cursor)
            return depth_mm.pixels
        depth = np.asarray(depth_mm)
        if depth.dtype != np.uint16 or depth.shape != expected_shape:
            raise ValueError("Expected uint16 millimetres in the registered image grid")
        # Pin the caller-owned bytes for both the digest and the measurement.
        data = depth.tobytes()
        _record_depth_sha256_verification()
        if hashlib.sha256(data).hexdigest() != self.depth_mm_sha256:
            raise RevisionConflict("Depth pixels differ from the published binding", cursor=cursor)
        return np.frombuffer(data, np.uint16).reshape(depth.shape)


@dataclass(frozen=True)
class SemanticObservation:
    source_id: str
    observation_id: str
    model_id: str
    model_revision: str
    image_width: int
    image_height: int
    candidates: tuple[ImageCandidate, ...]
    sensor_clock_id: str | None = None
    observation_ns: int | None = None
    registered_depth: RegisteredDepth | None = None
    scene_caption: str | None = None
    inference_precision: str | None = None

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in
                   (self.source_id, self.observation_id, self.model_id, self.model_revision)):
            raise ValueError("Observation and model provenance are required")
        if self.inference_precision is not None and (not isinstance(self.inference_precision, str) or not self.inference_precision.strip()):
            raise ValueError("Expected nonempty inference precision")
        if self.scene_caption is not None and (not isinstance(self.scene_caption, str) or not self.scene_caption.strip()):
            raise ValueError("Expected nonempty model-generated scene caption")
        if any(type(n) is not int or n <= 0 for n in (self.image_width, self.image_height)):
            raise ValueError("Positive image dimensions are required")
        if (self.observation_ns is None) != (self.sensor_clock_id is None):
            raise ValueError("Observation time requires a clock domain")
        if self.observation_ns is not None and (
            type(self.observation_ns) is not int or self.observation_ns < 0 or
            not isinstance(self.sensor_clock_id, str) or not self.sensor_clock_id.strip()
        ):
            raise ValueError("Invalid observation time")
        if self.registered_depth is not None and not isinstance(self.registered_depth, RegisteredDepth):
            raise ValueError("Invalid registered depth binding")
        candidates = tuple(self.candidates)
        for candidate in candidates:
            if not isinstance(candidate, ImageCandidate):
                raise ValueError("Expected image candidates")
            if candidate.crop_xyxy is not None and (
                candidate.crop_xyxy[2] > self.image_width or candidate.crop_xyxy[3] > self.image_height
            ):
                raise ValueError("Detection crop must lie within the source image")
            x0, y0, x1, y1 = candidate.bbox_xyxy
            if not (0 <= x0 < x1 <= self.image_width and 0 <= y0 < y1 <= self.image_height):
                raise ValueError("Candidate region must lie within the source image")
        object.__setattr__(self, "candidates", candidates)

    def match_owner_mask(self, mask: np.ndarray, *, mask_id: str, minimum_iou: float,
                         minimum_margin: float) -> MaskRegionMatch:
        """Compare a registered owner mask with boxes independent of that mask prompt."""
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != (self.image_height, self.image_width):
            raise ValueError("Expected a boolean owner mask in the RGB image grid")
        if not isinstance(mask_id, str) or not mask_id.strip():
            raise ValueError("Owner mask evidence ID is required")
        if not 0 < minimum_iou <= 1 or not 0 <= minimum_margin <= 1:
            raise ValueError("Expected IoU in (0, 1] and margin in [0, 1]")
        area = np.count_nonzero(mask)
        prompt_ids = {mask_id}
        if any(candidate.crop_mask_id is not None for candidate in self.candidates):
            prompt_ids.add(hashlib.sha256(np.packbits(mask).tobytes()).hexdigest())
        excluded = []
        scores = []
        for index, candidate in enumerate(self.candidates):
            if candidate.crop_mask_id in prompt_ids:
                excluded.append(index)
                continue
            x0, y0, x1, y1 = np.ceil(candidate.bbox_xyxy).astype(int)
            intersection = np.count_nonzero(mask[y0:y1, x0:x1])
            union = area + (x1 - x0) * (y1 - y0) - intersection
            scores.append((float(intersection / union) if union else 0.0, index))
        scores.sort(reverse=True)
        best, index = scores[0] if scores else (0.0, None)
        second = scores[1][0] if len(scores) > 1 else 0.0
        if excluded and not scores:
            reason, index = "only_same_mask_proposals", None
        elif best < minimum_iou:
            reason, index = "insufficient_overlap", None
        elif best == second or best - second < minimum_margin:
            reason, index = "ambiguous_overlap", None
        else:
            reason = "unique_overlap"
        return MaskRegionMatch(self.source_id, self.observation_id, mask_id, index, best, second,
                               tuple(excluded), minimum_iou, minimum_margin, reason)

    @cached_property
    def text_bytes(self) -> int:
        """UTF-8 payload charged to the current scene for this immutable view."""
        texts = [self.source_id, self.observation_id, self.model_id, self.model_revision, self.sensor_clock_id, self.scene_caption, self.inference_precision]
        if self.registered_depth is not None:
            depth = self.registered_depth
            texts.extend((depth.camera_frame, depth.calibration_id, depth.depth_mm_sha256))
        for candidate in self.candidates:
            texts.extend((candidate.label, candidate.description, candidate.crop_mask_id, candidate.query_phrase))
            association = candidate.association
            if association is not None:
                texts.extend((association.entity_id, association.source_id, association.evidence_id,
                              association.view_source_id, association.observation_id, association.scene_id))
            location = candidate.surface_location
            if location is not None:
                texts.extend((location.camera_frame, location.calibration_id, location.mask_id))
            correction = candidate.label_correction
            if correction is not None:
                texts.extend((correction.model_label, correction.reviewer_id, correction.reason))
                if correction.committed_cursor is not None:
                    texts.append(correction.committed_cursor.scene_id)
        return sum(len(text.encode("utf-8")) for text in texts if text)



@dataclass(frozen=True)
class DepthComparison:
    cursor: SceneCursor
    source_id: str
    observation_id: str
    first_index: int
    second_index: int
    first_location: SurfaceLocation | None
    second_location: SurfaceLocation | None
    order: str
    reason: str
    second_minus_first_z_m: float | None


@dataclass(frozen=True)
class CategoryEvidence:
    label: str
    association: EntityAssociation
    model_id: str
    model_revision: str
    sensor_clock_id: str | None
    observation_ns: int | None
    correction: LabelCorrection | None
    query_phrase: str | None = None
    last_current_cursor: SceneCursor | None = None
    inference_precision: str | None = None


@dataclass(frozen=True)
class EntityCategory:
    cursor: SceneCursor
    entity_id: str
    status: str
    label: str | None
    evidence: tuple[CategoryEvidence, ...]


@dataclass(frozen=True)
class EntityTaskObservability:
    cursor: SceneCursor
    entity_id: str
    pose_revision: int
    source_id: str
    observation_id: str
    sensor_clock_id: str
    observation_ns: int
    assessment: TaskObservability | None
    missing_evidence: str | None
    tangent: PoseTangent | None = None


@dataclass(frozen=True)
class SpatialRequirementAssessment:
    """Whether all declared local directions have current observation support."""

    status: str
    task_jacobian: tuple[tuple[float, ...], ...]
    maximum_age_ns: int
    reference_clock_id: str
    reference_ns: int
    freshness: ObservationFreshness
    evidence: EntityTaskObservability
    missing_evidence: tuple[str, ...]
    maximum_model_stddev: tuple[float, ...] | None = None
    required_tangent: PoseTangent | None = None
    required_category: str | None = None
    category_evidence: EntityCategory | None = None
    surface_selection: SurfaceSelection | None = None


@dataclass(frozen=True)
class ObservationForecast:
    candidate_id: str
    tangent: PoseTangent
    whitened_pose_jacobian: tuple[tuple[float, ...], ...]
    current: SpatialRequirementAssessment
    predicted: TaskObservability | None
    reason: str


@dataclass(frozen=True)
class RequirementRevalidation:
    cursor: SceneCursor
    status: str
    reason: str
    assessment: SpatialRequirementAssessment | None


@dataclass(frozen=True)
class PastSemanticView:
    last_current_cursor: SceneCursor
    observation: SemanticObservation


@dataclass(frozen=True)
class SurfaceSelection:
    source_cursor: SceneCursor
    committed_cursor: SceneCursor
    entity_id: str
    geometry: GeometryRef
    point_index: int
    entity_point_m: tuple[float, float, float]
    support: int
    observation_ids: tuple[str, ...]
    reviewer_id: str
    reason: str


@dataclass(frozen=True)
class SelectedSurfaceTarget:
    cursor: SceneCursor
    selection: SurfaceSelection
    frame_id: str
    pose_revision: int | None
    scene_point_m: tuple[float, float, float] | None


ENTITY_LIFECYCLE_STATES = _L0_ENTITY_LIFECYCLE_STATES

ENTITY_FOV_STATUSES = _L0_ENTITY_FOV_STATUSES


class _FrozenList(tuple):
    __hash__ = None  # type: ignore[assignment]
    def __eq__(self, o: Any) -> bool: return tuple.__eq__(self, tuple(o) if isinstance(o, list) else o)
    def __ne__(self, o: Any) -> bool: return not self.__eq__(o)

def _deep_freeze_meta(v: Any) -> Any:
    if isinstance(v, Mapping): return MappingProxyType({k: _deep_freeze_meta(x) for k, x in v.items()})
    if isinstance(v, (list, _FrozenList)): return _FrozenList(_deep_freeze_meta(x) for x in v)
    if isinstance(v, tuple): return tuple(_deep_freeze_meta(x) for x in v)
    if isinstance(v, np.ndarray):
        a = np.array(v, copy=True); a.setflags(write=False); return a
    return v

def _deep_unfreeze_meta(v: Any) -> Any:
    if isinstance(v, Mapping): return {k: _deep_unfreeze_meta(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [_deep_unfreeze_meta(x) for x in v]
    return v.copy() if isinstance(v, np.ndarray) else v

_VIEW_RECORD_DICT_KEYS = ("views", "depth_mm", "verified_depth", "publication_ns", "supporting", "reference_poses_xyz_m", "camera_stations")

def _copy_view_record_shallow(record: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(record)
    for k in _VIEW_RECORD_DICT_KEYS:
        if isinstance(out.get(k), Mapping): out[k] = dict(out[k])
    if isinstance(out.get("updated_cameras"), (list, tuple)): out["updated_cameras"] = tuple(out["updated_cameras"])
    return out


@dataclass(frozen=True)
class EntityLifecycleRecord:
    """Epistemic lifecycle record for a tracked 3D entity across multi-station views.

    Honesty invariant: leaving FOV transitions to ``remembered_out_of_fov`` preserving
    the last verified 3D position and cursor without fabricating live observation;
    revisit occlusion reports ``unknown`` rather than guessing presence or absence.
    """

    entity_id: str
    state: str
    world_xyz_m: tuple[float, float, float] | None
    last_verified_cursor: SceneCursor | None
    last_station_xyyaw: tuple[float, float, float] | None = None
    age_revisions: int = 0
    fov_status: str = "unknown"
    observing_camera_id: str | None = None
    effector_id: str | None = None
    reason: str = ""
    metrics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    attachment_verified: bool = False
    separation_verified: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.entity_id, str) or not self.entity_id.strip():
            raise ValueError("entity_id must be a non-empty string")
        if self.state not in ENTITY_LIFECYCLE_STATES:
            raise ValueError(
                f"Invalid entity lifecycle state {self.state!r}; expected one of {sorted(ENTITY_LIFECYCLE_STATES)}"
            )
        if self.fov_status not in ENTITY_FOV_STATUSES:
            raise ValueError(
                f"Invalid fov_status {self.fov_status!r}; expected one of {sorted(ENTITY_FOV_STATUSES)}"
            )
        if self.world_xyz_m is not None:
            arr = np.asarray(self.world_xyz_m, dtype=np.float64).reshape(3)
            if not np.isfinite(arr).all():
                raise ValueError("world_xyz_m must contain finite 3D coordinates")
            object.__setattr__(self, "world_xyz_m", (float(arr[0]), float(arr[1]), float(arr[2])))
        if self.last_station_xyyaw is not None:
            st_arr = np.asarray(self.last_station_xyyaw, dtype=np.float64).reshape(3)
            if not np.isfinite(st_arr).all():
                raise ValueError("last_station_xyyaw must contain finite (x, y, yaw) values")
            object.__setattr__(self, "last_station_xyyaw", (float(st_arr[0]), float(st_arr[1]), float(st_arr[2])))
        if type(self.age_revisions) is not int or self.age_revisions < 0:
            raise ValueError("age_revisions must be a non-negative integer")
        object.__setattr__(self, "metrics", _deep_freeze_meta(dict(self.metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "state": self.state,
            "world_xyz_m": list(self.world_xyz_m) if self.world_xyz_m is not None else None,
            "last_verified_cursor": self.last_verified_cursor.to_dict() if self.last_verified_cursor is not None else None,
            "last_station_xyyaw": list(self.last_station_xyyaw) if self.last_station_xyyaw is not None else None,
            "age_revisions": int(self.age_revisions),
            "fov_status": self.fov_status,
            "observing_camera_id": self.observing_camera_id,
            "effector_id": self.effector_id,
            "attachment_verified": self.attachment_verified,
            **({"separation_verified": True} if self.separation_verified else {}),
            "reason": self.reason,
            "metrics": _deep_unfreeze_meta(self.metrics),
        }


@dataclass(frozen=True)
class MeasuredAffordanceAnchor:
    """Task-agnostic measured 3D affordance or articulation anchor stored in `SceneStore`."""

    anchor_id: str
    entity_id: str | None
    kind: str
    world_xyz_m: tuple[float, float, float]
    cursor: SceneCursor | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.anchor_id, str) or not self.anchor_id.strip():
            raise ValueError("anchor_id must be a non-empty string")
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("kind must be a non-empty string")
        arr = np.asarray(self.world_xyz_m, dtype=np.float64).reshape(3)
        if not np.isfinite(arr).all():
            raise ValueError("world_xyz_m must contain finite 3D coordinates")
        object.__setattr__(self, "world_xyz_m", (float(arr[0]), float(arr[1]), float(arr[2])))
        if self.entity_id is not None:
            object.__setattr__(self, "entity_id", str(self.entity_id))
        object.__setattr__(self, "metadata", _deep_freeze_meta(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "entity_id": self.entity_id,
            "kind": self.kind,
            "world_xyz_m": list(self.world_xyz_m),
            "cursor": self.cursor.to_dict() if self.cursor is not None else None,
            "metadata": _deep_unfreeze_meta(self.metadata),
        }


@dataclass(frozen=True)
class SurfaceBundleItem:
    """One measured surface update participating in an atomic `SceneStore.commit_bundle`."""

    owner_id: str
    source: PersistentSurfaceSnapshot
    sensor_clock_id: str
    cause: str = "observation"


@dataclass(frozen=True)
class PoseBundleItem:
    """One observability-gated entity pose update participating in `SceneStore.commit_bundle`."""

    entity_id: str
    scene_from_entity: np.ndarray
    frame_id: str
    gate: SchurObservabilityReport
    source_id: str
    observation_id: str
    sensor_clock_id: str
    observation_ns: int
    geometry: ObjectSurface | None = None
    cause: str = "observation"
    tangent: PoseTangent | None = None


@dataclass(frozen=True)
class UnavailablePoseBundleItem:
    """One explicit tracking-loss update participating in `SceneStore.commit_bundle`."""

    entity_id: str
    source_id: str
    observation_id: str
    sensor_clock_id: str
    observation_ns: int
    reason: str


_UNSET = object()

