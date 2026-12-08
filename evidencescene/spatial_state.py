"""In-process scene publication for measured surfaces and observability-conditioned entity poses."""

from __future__ import annotations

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


ENTITY_LIFECYCLE_STATES = frozenset(
    {
        "in_fov_verified",
        "remembered_out_of_fov",
        "held_by_effector",
        "post_release_settling",
        "relocated_verified",
        "missing_after_revisit",
        "unknown",
    }
)

ENTITY_FOV_STATUSES = frozenset(
    {
        "in_fov",
        "out_of_fov",
        "occluded",
        "masked",
        "unknown",
    }
)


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


@dataclass(frozen=True)
class SpatialSnapshot:
    cursor: SceneCursor
    frame_id: str
    published_monotonic_ns: int
    publication_clock_id: str
    surfaces: Mapping[str, MeasuredSurface]
    entity_poses: Mapping[str, EntityPose] = field(default_factory=lambda: MappingProxyType({}))
    semantic_views: Mapping[str, SemanticObservation] = field(default_factory=lambda: MappingProxyType({}))
    retired_entities: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    unavailable_poses: Mapping[str, UnavailablePose] = field(default_factory=lambda: MappingProxyType({}))
    past_semantic_views: tuple[PastSemanticView, ...] = ()
    evicted_semantic_views: int = 0
    selected_point: SurfaceSelection | None = None
    entity_lifecycles: Mapping[str, EntityLifecycleRecord] = field(default_factory=lambda: MappingProxyType({}))
    entity_states_3d: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    relation_edges: tuple[Any, ...] = ()
    entity_tracks_4d: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    clearance_field_ref: GeometryRef | None = None
    affordance_anchors: Mapping[str, MeasuredAffordanceAnchor] = field(default_factory=lambda: MappingProxyType({}))
    vo_alignments: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    station_xyyaw: tuple[float, float, float] | None = None
    cursor_kind: str = "full_observation"  # "full_observation" | "ephemeral_substep"
    last_full_observation_cursor: SceneCursor | None = None
    robot_specs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    robot_states: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    schema_version: int = field(default=2, init=False)

    def is_active(self, entity_id: str) -> bool:
        return entity_id in self.entity_poses or entity_id in self.unavailable_poses

    def selected_surface_target(self) -> SelectedSurfaceTarget | None:
        """Locate the operator's entity-fixed selection using this snapshot's current pose."""
        pick = self.selected_point
        if pick is None:
            return None
        pose = self.entity_poses.get(pick.entity_id)
        xyz = None
        if pose is not None:
            transform = pose.scene_from_entity
            xyz = tuple(transform[:3, :3] @ pick.entity_point_m + transform[:3, 3])
        return SelectedSurfaceTarget(self.cursor, pick, self.frame_id, pose.revision if pose else None, xyz)

    def task_observability(self, entity_id: str, task_jacobian, *, relative_information_cutoff=1e-10,
                           null_fraction_tolerance=1e-8, required_tangent: PoseTangent | None = None) -> EntityTaskObservability:
        """Query local task gradients in the optimizer tangent coordinates of this pose."""
        if required_tangent is not None and not isinstance(required_tangent, PoseTangent):
            raise ValueError("Expected a pose tangent descriptor")
        pose = self.entity_poses.get(entity_id)
        tangent = pose.admission.tangent if pose and pose.admission else None
        assessment = None
        if pose is None:
            record = self.unavailable_poses[entity_id]
            missing = record.reason
        else:
            record = pose
            missing = "missing_marginal_information"
            if required_tangent is not None and tangent != required_tangent:
                missing = "missing_tangent_convention" if tangent is None else "incompatible_tangent_convention"
            elif pose._pose_information is not None and pose.admission is not None:
                ranks = (rank for _, rank in pose.admission.rank_by_tolerance_scale)
                assessment = evaluate_task_information(
                    np.frombuffer(pose._pose_information, dtype=np.float64).reshape(6, 6),
                    min(ranks), task_jacobian, relative_information_cutoff=relative_information_cutoff,
                    null_fraction_tolerance=null_fraction_tolerance,
                )
                missing = None
        return EntityTaskObservability(self.cursor, entity_id, record.revision, record.source_id,
                                       record.observation_id, record.sensor_clock_id, record.observation_ns,
                                       assessment, missing, tangent)

    def assess_selected_point(self, *, reference_ns, reference_clock_id, maximum_age_ns,
                              maximum_model_stddev=None, required_category=None):
        """Assess the XYZ of the reviewed target and bind the plan to that selection."""
        pick = self.selected_point
        if pick is None or pick.entity_id not in self.entity_poses:
            return None
        pose = self.entity_poses[pick.entity_id]
        tangent = (pose.admission and pose.admission.tangent) or PoseTangent("entity_from_scene", "right")
        rows = tangent.point_jacobian(pose.scene_from_entity, pick.entity_point_m)
        assessment = self.assess_spatial_requirements(
            pick.entity_id, rows, reference_ns=reference_ns, reference_clock_id=reference_clock_id,
            maximum_age_ns=maximum_age_ns, maximum_model_stddev=maximum_model_stddev,
            required_category=required_category, required_tangent=tangent)
        return replace(assessment, surface_selection=pick)

    def assess_spatial_requirements(self, entity_id: str, task_jacobian, *, reference_ns: int,
                                    reference_clock_id: str, maximum_age_ns: int,
                                    maximum_model_stddev=None, required_tangent: PoseTangent | None = None,
                                    required_category: str | None = None) -> SpatialRequirementAssessment:
        """Require a fresh tracked pose and first-order support for every requested gradient."""
        rows = np.array(task_jacobian, dtype=float, copy=True)
        if rows.ndim != 2 or rows.shape[1] != 6 or not len(rows) or not np.isfinite(rows).all():
            raise ValueError("Expected a finite nonempty Nx6 task Jacobian")
        limits = None
        if maximum_model_stddev is not None:
            values = np.asarray(maximum_model_stddev, dtype=float)
            if values.shape != (len(rows),) or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError("Expected one finite nonnegative model standard deviation limit per task row")
            limits = tuple(map(float, values))
        evidence = self.task_observability(entity_id, rows, required_tangent=required_tangent)
        record = self.entity_poses.get(entity_id) or self.unavailable_poses[entity_id]
        freshness = observation_freshness(record, reference_ns=reference_ns,
                                          reference_clock_id=reference_clock_id, maximum_age_ns=maximum_age_ns)
        missing = []
        if freshness.status != "fresh":
            missing.append(freshness.reason)
        if evidence.missing_evidence is not None:
            missing.append(evidence.missing_evidence)
        status = "unsatisfied" if freshness.status == "stale" else "unknown"
        if freshness.status == "fresh" and evidence.assessment is not None:
            statuses = evidence.assessment.status_by_row
            if "unobservable" in statuses:
                status = "unsatisfied"
            elif all(value == "observable" for value in statuses):
                status = "satisfied"
            missing.extend(f"task_row_{i}_{value}" for i, value in enumerate(statuses) if value != "observable")
            if limits is not None:
                for i, (value, limit) in enumerate(zip(evidence.assessment.model_stddev_by_row, limits, strict=True)):
                    if value is None and statuses[i] == "observable":
                        missing.append(f"task_row_{i}_model_stddev_unavailable")
                        if status == "satisfied":
                            status = "unknown"
                    elif value is not None and value > limit:
                        missing.append(f"task_row_{i}_model_stddev_exceeded")
                        status = "unsatisfied"
        category = None
        if required_category is not None:
            if not isinstance(required_category, str) or not required_category.strip():
                raise ValueError("Expected a nonempty required entity category")
            category = self.entity_category(entity_id, include_review_history=True)
            if category.status != "consistent":
                missing.append(f"entity_category_{category.status}")
                if status == "satisfied":
                    status = "unknown"
            elif category.label != required_category.strip().casefold():
                missing.append("entity_category_mismatch")
                status = "unsatisfied"
        return SpatialRequirementAssessment(status, tuple(tuple(map(float, row)) for row in rows),
                                            maximum_age_ns, reference_clock_id, reference_ns,
                                            freshness, evidence, tuple(missing), limits, required_tangent, required_category, category)

    def evaluate_observation(self, requirements: SpatialRequirementAssessment, *, candidate_id: str,
                             tangent: PoseTangent, whitened_pose_jacobian) -> ObservationForecast:
        """Predict local task support if an independent pose-only measurement succeeds.

        The producer supplies the observation Jacobian whitened with its expected
        sensor noise, at this exact revision. A factor sharing uncertain landmarks
        requires joint marginalization before it can supply independent information.
        """
        if requirements.evidence.cursor != self.cursor:
            raise RevisionConflict("Observation forecast requires the assessed snapshot", cursor=self.cursor)
        if not isinstance(candidate_id, str) or not candidate_id.strip() or not isinstance(tangent, PoseTangent):
            raise ValueError("A candidate observation ID and tangent convention are required")
        matrix = np.array(whitened_pose_jacobian, dtype=float, copy=True)
        if matrix.ndim != 2 or matrix.shape[1] != 6 or not len(matrix) or not np.isfinite(matrix).all():
            raise ValueError("Expected a finite nonempty Nx6 whitened pose Jacobian")
        rows = tuple(tuple(map(float, row)) for row in matrix)
        evidence = requirements.evidence
        current = evidence.assessment
        if current is None:
            return ObservationForecast(candidate_id, tangent, rows, requirements, None, evidence.missing_evidence)
        if requirements.freshness.status != "fresh":
            return ObservationForecast(candidate_id, tangent, rows, requirements, None, requirements.freshness.reason)
        if evidence.tangent != tangent:
            return ObservationForecast(candidate_id, tangent, rows, requirements, None, "unverified_tangent_convention")
        pose = self.entity_poses[evidence.entity_id]
        rank_bound = min(rank for _, rank in pose.admission.rank_by_tolerance_scale)
        if current.pose_rank > rank_bound:
            return ObservationForecast(candidate_id, tangent, rows, requirements, None, "inconsistent_marginal_rank")
        information = np.frombuffer(pose._pose_information, dtype=np.float64).reshape(6, 6)
        augmented = information + matrix.T @ matrix
        predicted = evaluate_task_information(augmented, 6, requirements.task_jacobian,
                                              relative_information_cutoff=current.relative_information_cutoff,
                                              null_fraction_tolerance=current.null_fraction_tolerance)
        return ObservationForecast(candidate_id, tangent, rows, requirements, predicted, "conditional_on_independent_measurement")

    def revalidate_spatial_requirements(self, previous: SpatialRequirementAssessment, *,
                                        reference_clock_id: str, reference_ns: int) -> RequirementRevalidation:
        """Recheck a pinned local linearization before a planner uses its result."""
        old = previous.evidence
        origin = old.cursor
        if (self.cursor.scene_id, self.cursor.epoch) != (origin.scene_id, origin.epoch):
            return RequirementRevalidation(self.cursor, "unknown", "scene_scope_changed", None)
        if self.cursor.revision < origin.revision:
            raise RevisionConflict("Revalidation requires the original revision or a newer snapshot", cursor=self.cursor)
        if reference_clock_id == previous.reference_clock_id and reference_ns < previous.reference_ns:
            raise ValueError("Revalidation time predates the original assessment")
        if previous.surface_selection is not None and previous.surface_selection != self.selected_point:
            return RequirementRevalidation(self.cursor, "unknown", "surface_selection_changed", None)
        if old.entity_id in self.retired_entities:
            return RequirementRevalidation(self.cursor, "unsatisfied", "entity_retired", None)
        pose = self.entity_poses.get(old.entity_id)
        if pose is None:
            missing = self.unavailable_poses.get(old.entity_id)
            reason = missing.reason if missing is not None else "entity_absent"
            return RequirementRevalidation(self.cursor, "unknown", reason, None)
        if pose.revision != old.pose_revision:
            return RequirementRevalidation(self.cursor, "unknown", "task_requires_new_linearization", None)
        current = self.assess_spatial_requirements(old.entity_id, previous.task_jacobian,
                                                   reference_ns=reference_ns, reference_clock_id=reference_clock_id,
                                                   maximum_age_ns=previous.maximum_age_ns,
                                                   maximum_model_stddev=previous.maximum_model_stddev,
                                                   required_tangent=previous.required_tangent,
                                                   required_category=previous.required_category)
        if previous.surface_selection is not None:
            current = replace(current, surface_selection=previous.surface_selection)
        return RequirementRevalidation(self.cursor, current.status, "same_pose_revision", current)

    def entity_category(self, entity_id: str, *, include_review_history: bool = False) -> EntityCategory:
        """Report current category agreement, optionally including retained human reviews."""
        if not self.is_active(entity_id):
            raise KeyError(entity_id)
        evidence = []
        labels = set()
        for view, _, candidate in self.iter_candidates():
            link = candidate.association
            if link is None or link.entity_id != entity_id:
                continue
            if candidate.query_phrase is None or candidate.label_correction is not None:
                labels.add(candidate.label.strip().casefold())
            evidence.append(CategoryEvidence(candidate.label, link, view.model_id, view.model_revision,
                                             view.sensor_clock_id, view.observation_ns, candidate.label_correction,
                                             candidate.query_phrase, inference_precision=view.inference_precision))
        if include_review_history:
            for past, _, candidate in self.past_candidates(entity_id=entity_id):
                if candidate.label_correction is None:
                    continue
                view = past.observation
                labels.add(candidate.label.strip().casefold())
                evidence.append(CategoryEvidence(candidate.label, candidate.association, view.model_id,
                                                 view.model_revision, view.sensor_clock_id, view.observation_ns,
                                                 candidate.label_correction, candidate.query_phrase,
                                                 past.last_current_cursor, view.inference_precision))
        if not labels:
            status, label = "unknown", None
        elif len(labels) == 1:
            status, label = "consistent", next(iter(labels))
        else:
            status, label = "conflict", None
        return EntityCategory(self.cursor, entity_id, status, label, tuple(evidence))

    def pin_verified_depth(self, source_id: str, observation_id: str, depth_mm) -> VerifiedDepthBuffer:
        """Verify and pin one camera observation's uint16 depth map into an immutable ``VerifiedDepthBuffer``."""
        view = self.semantic_views.get(source_id)
        if view is None or view.observation_id != observation_id:
            raise RevisionConflict("Depth pinning requires the pinned RGB observation", cursor=self.cursor)
        binding = view.registered_depth
        if binding is None:
            raise ValueError("No registered depth binding for this observation")
        return binding.pin_verified_depth(
            depth_mm,
            (view.image_height, view.image_width),
            observation_id=observation_id,
            cursor=self.cursor,
        )

    def free_space_at_points(self, source_id, observation_id, camera_points_m, depth_mm, *,
                             minimum_depth_m, maximum_depth_m, uncertainty_m):
        """Check individual points in the bound optical frame against four registered depth samples."""
        view = self.semantic_views.get(source_id)
        if view is None or view.observation_id != observation_id:
            raise RevisionConflict("Free-space query requires the pinned RGB observation", cursor=self.cursor)
        binding = view.registered_depth
        if binding is None:
            raise ValueError("No registered depth binding for this observation")
        if isinstance(depth_mm, VerifiedDepthBuffer) and depth_mm.observation_id is not None and depth_mm.observation_id != observation_id:
            raise RevisionConflict("Verified depth belongs to a different observation", cursor=self.cursor)
        depth = binding.verified_pixels(depth_mm, (view.image_height, view.image_width), cursor=self.cursor)
        if not np.isfinite(uncertainty_m) or uncertainty_m < 0:
            raise ValueError("Expected finite nonnegative depth uncertainty")
        fx, fy, cx, cy = binding.intrinsics
        points = np.array(camera_points_m, dtype=np.float64, copy=True)
        known, margins = measured_free_space_margin(
            points, depth, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            np.eye(4), minimum_depth_m=minimum_depth_m, maximum_depth_m=maximum_depth_m, depth_scale_m=.001)
        samples = []
        for point, valid, margin in zip(points, known, margins, strict=True):
            in_range = minimum_depth_m <= point[2] <= maximum_depth_m
            observed = bool(valid and in_range)
            samples.append({"point_m": tuple(point), "status": "observed_free" if observed and margin > uncertainty_m
                            else "unknown", "depth_margin_m": float(margin) if observed else None})
        return {"cursor": self.cursor, "source_id": source_id, "observation_id": observation_id,
                "depth": binding, "sensor_clock_id": view.sensor_clock_id, "observation_ns": view.observation_ns,
                "minimum_depth_m": minimum_depth_m, "maximum_depth_m": maximum_depth_m,
                "uncertainty_m": uncertainty_m, "samples": samples}

    def free_space_batch(
        self,
        camera_queries: Sequence[tuple[str, str, Any, Any]],
        *,
        minimum_depth_m: float,
        maximum_depth_m: float,
        uncertainty_m: float,
    ) -> list[dict[str, Any]]:
        """Evaluate multiple per-camera free-space point batches while verifying each unique observation at most once."""
        pinned_cache: dict[tuple[str, str, int], tuple[Any, VerifiedDepthBuffer]] = {}
        results: list[dict[str, Any]] = []
        for source_id, observation_id, camera_points_m, depth_mm in camera_queries:
            if isinstance(depth_mm, VerifiedDepthBuffer):
                buf = depth_mm
            else:
                cache_key = (str(source_id), str(observation_id), id(depth_mm))
                cached = pinned_cache.get(cache_key)
                if cached is None:
                    buf = self.pin_verified_depth(source_id, observation_id, depth_mm)
                    # Hold a strong reference to depth_mm so its id() cannot be reused during this batch.
                    pinned_cache[cache_key] = (depth_mm, buf)
                else:
                    buf = cached[1]
            results.append(
                self.free_space_at_points(
                    source_id,
                    observation_id,
                    camera_points_m,
                    buf,
                    minimum_depth_m=minimum_depth_m,
                    maximum_depth_m=maximum_depth_m,
                    uncertainty_m=uncertainty_m,
                )
            )
        return results

    def _candidate_pair(self, source_id, observation_id, first_index, second_index):
        view = self.semantic_views.get(source_id)
        if view is None or view.observation_id != observation_id:
            raise RevisionConflict("Query requires the pinned RGB observation", cursor=self.cursor)
        for index in (first_index, second_index):
            if type(index) is not int or not 0 <= index < len(view.candidates):
                raise ValueError("Invalid candidate index")
        return view.candidates[first_index], view.candidates[second_index]

    def compare_image_regions(self, source_id, observation_id, first_index, second_index):
        """Order the full detection intervals along the image's rightward and downward axes."""
        first, second = self._candidate_pair(source_id, observation_id, first_index, second_index)
        a, b = first.bbox_xyxy, second.bbox_xyxy
        horizontal = "left" if a[2] <= b[0] else "right" if b[2] <= a[0] else "overlap"
        vertical = "above" if a[3] <= b[1] else "below" if b[3] <= a[1] else "overlap"
        return {"cursor": self.cursor, "source_id": source_id, "observation_id": observation_id,
                "first_index": first_index, "second_index": second_index,
                "first_bbox_xyxy": a, "second_bbox_xyxy": b,
                "first_relative_to_second_x": horizontal, "first_relative_to_second_y": vertical}

    def compare_candidate_depths(self, source_id: str, observation_id: str, first_index: int,
                                 second_index: int) -> DepthComparison:
        """Compare median optical-axis depths of visible surfaces in a single view."""
        a, b = self._candidate_pair(source_id, observation_id, first_index, second_index)
        first = a.surface_location
        second = b.surface_location
        delta = None
        order = "unknown"
        if first is None or second is None:
            reason = "missing_surface_location"
        elif (first.camera_frame, first.calibration_id) != (second.camera_frame, second.calibration_id):
            reason = "incompatible_camera_geometry"
        else:
            delta = second.median_xyz_m[2] - first.median_xyz_m[2]
            order = "equal"
            if delta > 0:
                order = "first_nearer"
            elif delta < 0:
                order = "second_nearer"
            reason = "measured_median_depth"
        return DepthComparison(self.cursor, source_id, observation_id, first_index, second_index,
                               first, second, order, reason, delta)

    def iter_candidates(self, category: str | None = None, *, mentions: str | None = None, query_phrase: str | None = None):
        """Yield source view, observation-local index and matching candidate."""
        label = category.strip().casefold() if category is not None else None
        phrase = None
        if mentions is not None:
            if not mentions.strip():
                raise ValueError("Expected a non-empty description phrase")
            phrase = re.compile(r"(?<!\w)" + re.escape(mentions.strip().casefold()) + r"(?!\w)")
        for view in self.semantic_views.values():
            for index, candidate in enumerate(view.candidates):
                if query_phrase is not None and candidate.query_phrase != query_phrase:
                    continue
                if label is not None and candidate.label.casefold() != label:
                    continue
                if phrase is None or phrase.search((candidate.description or "").casefold()):
                    yield view, index, candidate

    def past_candidates(self, category: str | None = None, *, entity_id: str | None = None):
        """Yield earlier observations newest replacement first, with their last current cursor."""
        label = category.strip().casefold() if category is not None else None
        for past in reversed(self.past_semantic_views):
            for index, candidate in enumerate(past.observation.candidates):
                if label is not None and candidate.label.casefold() != label:
                    continue
                if entity_id is not None and (candidate.association is None or
                                              candidate.association.entity_id != entity_id):
                    continue
                yield past, index, candidate

    def find_candidates(self, category: str | None = None, *, mentions: str | None = None):
        """Filter a pinned view by label and a literal phrase in its model description."""
        return tuple((view, candidate) for view, _, candidate in self.iter_candidates(category, mentions=mentions))


@dataclass(frozen=True)
class SceneChange:
    cursor: SceneCursor
    kind: str
    subject_id: str
    cause: str
    previous_geometry: GeometryRef | None = None
    current_geometry: GeometryRef | None = None
    transaction_key: str | None = None
    request_digest: str | None = None


@dataclass(frozen=True)
class ChangeBatch:
    snapshot: SpatialSnapshot
    changes: tuple[SceneChange, ...]
    resnapshot_required: bool


class SceneStore:
    """Atomically publish owner snapshots. Readers may retain an earlier revision."""

    def __init__(self, frame_id: str, *, scene_id: str | None = None,
                 max_surfaces: int = 64, max_mesh_bytes: int = 64 << 20,
                 max_entities: int = 256, max_semantic_views: int = 16, max_candidates_per_view: int = 512,
                 max_semantic_text_bytes: int = 4 << 20, max_history: int = 256, max_history_id_bytes: int = 1 << 20,
                 max_affordance_anchors: int = 512, max_retained_snapshots: int = 256):
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise ValueError("A scene frame ID is required")
        if scene_id is not None:
            if not isinstance(scene_id, str) or not scene_id.strip():
                raise ValueError("scene_id must be a non-empty string when specified")
            resolved_scene_id = scene_id.strip()
        else:
            resolved_scene_id = str(uuid4())
        for limit in (max_surfaces, max_mesh_bytes, max_entities, max_semantic_views, max_candidates_per_view,
                      max_semantic_text_bytes, max_history, max_history_id_bytes,
                      max_affordance_anchors, max_retained_snapshots):
            if type(limit) is not int or limit <= 0:
                raise ValueError("Capacity limits must be positive integers")
        self._lock = Lock()
        self._published = Condition(self._lock)
        self._max_history = max_history
        self._max_history_id_bytes = max_history_id_bytes
        # Revision-bucketed history: (revision, changes_in_revision, bucket_id_bytes)
        self._history: deque[tuple[int, tuple[SceneChange, ...], int]] = deque()
        self._history_id_bytes = 0
        self._max_views = max_semantic_views
        self._max_semantic_text_bytes = max_semantic_text_bytes
        self._max_candidates = max_candidates_per_view
        self._max_entities = max_entities
        self._max_surfaces = max_surfaces
        self._max_mesh_bytes = max_mesh_bytes
        self._max_affordance_anchors = max_affordance_anchors
        self._max_retained_snapshots = max_retained_snapshots
        self._head = SpatialSnapshot(SceneCursor(resolved_scene_id, 0, 0), frame_id, monotonic_ns(),
                                     f"{resolved_scene_id}/monotonic", MappingProxyType({}))
        self._snapshots: deque[SpatialSnapshot] = deque([self._head])
        self._snapshots_by_rev: dict[int, SpatialSnapshot] = {0: self._head}
        # Epoch-scoped authoritative evaluator & view registries (cleared atomically on reset).
        self._aux_regions: dict[str, Any] = {}
        self._aux_receptacles: dict[str, Any] = {}
        self._aux_region_baseline_heightfields: dict[str, Any] = {}
        self._aux_region_cursor_baselines: dict[tuple[str, int, int], dict[str, Any]] = {}
        self._aux_region_interiors: dict[str, Any] = {}
        self._aux_bound_entities: dict[str, Any] = {}
        self._aux_baseline_clusters: list[Any] = []
        self._aux_baseline_cursor: SceneCursor | None = None
        self._aux_baseline_snapshot: SpatialSnapshot | None = None
        self._aux_workspace_bounds_xy_m: tuple[float, float, float, float] | None = None
        self._aux_view_records: dict[tuple[int, int], dict[str, Any]] = {}
        self._aux_view_order: deque[tuple[int, int]] = deque()
        self._aux_max_view_records: int = max(1, int(max_retained_snapshots))
        self._aux_prismatic_baselines: dict[str, Any] = {}
        self._aux_revolute_baselines: dict[str, Any] = {}
        self._pinned_revisions: dict[int, str | None] = {}

    @property
    def scene_id(self) -> str:
        with self._lock:
            return self._head.cursor.scene_id

    @property
    def max_entities(self) -> int:
        return int(self._max_entities)

    def baseline_cursor(self) -> SceneCursor | None:
        with self._lock:
            cur = self._aux_baseline_cursor
            if cur is not None and (cur.scene_id != self._head.cursor.scene_id or cur.epoch != self._head.cursor.epoch):
                return None
            return cur

    def set_baseline_cursor(self, cursor: SceneCursor | None) -> None:
        with self._lock:
            if cursor is not None and (
                cursor.scene_id != self._head.cursor.scene_id or cursor.epoch != self._head.cursor.epoch
            ):
                return
            self._aux_baseline_cursor = cursor
            self._aux_baseline_snapshot = (
                self._snapshots_by_rev.get(cursor.revision) if cursor is not None else None
            )

    def store_view_record(
        self,
        cursor: SceneCursor,
        record: dict[str, Any],
        *,
        max_retained: int | None = None,
        is_baseline: bool = False,
    ) -> None:
        """Retain an epoch-scoped calibrated RGB-D & VerifiedDepthBuffer record for standalone stores."""
        with self._lock:
            if cursor.scene_id != self._head.cursor.scene_id or cursor.epoch != self._head.cursor.epoch:
                return
            key = (int(cursor.epoch), int(cursor.revision))
            if key not in self._aux_view_records:
                self._aux_view_order.append(key)
            self._aux_view_records[key] = _copy_view_record_shallow(record)
            if is_baseline or self._aux_baseline_cursor is None:
                self._aux_baseline_cursor = cursor
                self._aux_baseline_snapshot = self._snapshots_by_rev.get(cursor.revision)
            cap = max(1, int(max_retained)) if max_retained is not None else self._aux_max_view_records
            base_key = (
                (int(self._aux_baseline_cursor.epoch), int(self._aux_baseline_cursor.revision))
                if self._aux_baseline_cursor is not None
                else None
            )
            pinned_keys = {(int(self._head.cursor.epoch), int(r)) for r in self._pinned_revisions}
            protected = {k for k in (base_key, key) if k is not None} | pinned_keys
            scanned = 0
            max_scans = len(self._aux_view_order)
            while len(self._aux_view_records) > cap and self._aux_view_order and scanned < max_scans:
                oldest = self._aux_view_order.popleft()
                scanned += 1
                if oldest not in self._aux_view_records:
                    continue
                if oldest in protected:
                    self._aux_view_order.append(oldest)
                    continue
                self._aux_view_records.pop(oldest, None)

    def lookup_view_record_for_snapshot(self, snap: SpatialSnapshot) -> dict[str, Any] | None:
        """Resolve retained standalone RGB-D views & VerifiedDepthBuffers matching ``snap``."""
        with self._lock:
            if snap.cursor.scene_id != self._head.cursor.scene_id or snap.cursor.epoch != self._head.cursor.epoch:
                return None
            ep = int(snap.cursor.epoch)
            rev = int(snap.cursor.revision)
            if not snap.semantic_views:
                return None
            # Prefer exact revision match, then newest retained record <= rev matching semantic_views
            exact = self._aux_view_records.get((ep, rev))
            if exact is not None:
                views = exact.get("views", {})
                if all(
                    cid in views and getattr(views[cid], "observation_id", None) == sem.observation_id
                    for cid, sem in snap.semantic_views.items()
                ):
                    return _copy_view_record_shallow(exact)
            candidates = sorted(
                (cap_rev for (c_ep, cap_rev) in self._aux_view_records.keys() if c_ep == ep and cap_rev <= rev),
                reverse=True,
            )
            if not candidates:
                return None
            # Fast check on latest candidate <= rev
            latest = self._aux_view_records[(ep, candidates[0])]
            l_views = latest.get("views", {})
            if all(
                cid in l_views and getattr(l_views[cid], "observation_id", None) == sem.observation_id
                for cid, sem in snap.semantic_views.items()
            ):
                return _copy_view_record_shallow(latest)
            # Assemble across retained revisions if cameras were updated on different revisions
            merged_views: dict[str, Any] = {}
            merged_dmm: dict[str, Any] = {}
            merged_vbuf: dict[str, Any] = {}
            merged_pub: dict[str, int] = {}
            merged_supp: dict[str, Any] = {}
            merged_refs: dict[str, Any] = {}
            merged_cam_st: dict[str, Any] = {}
            updated_cams: tuple[str, ...] = tuple(latest.get("updated_cameras", ()))
            for cap_rev in candidates:
                entry = self._aux_view_records[(ep, cap_rev)]
                if not merged_refs and entry.get("reference_poses_xyz_m"):
                    merged_refs = dict(entry["reference_poses_xyz_m"])
                e_views = entry.get("views", {})
                for cid, sem in snap.semantic_views.items():
                    if cid in merged_views:
                        continue
                    v = e_views.get(cid)
                    if v is not None and getattr(v, "observation_id", None) == sem.observation_id:
                        merged_views[cid] = v
                        if cid in entry.get("depth_mm", {}):
                            merged_dmm[cid] = entry["depth_mm"][cid]
                        if cid in entry.get("verified_depth", {}):
                            merged_vbuf[cid] = entry["verified_depth"][cid]
                        if cid in entry.get("publication_ns", {}):
                            merged_pub[cid] = entry["publication_ns"][cid]
                        if cid in entry.get("supporting", {}):
                            merged_supp[cid] = entry["supporting"][cid]
                        if cid in entry.get("camera_stations", {}):
                            merged_cam_st[cid] = entry["camera_stations"][cid]
                if len(merged_views) == len(snap.semantic_views):
                    break
            if not merged_views:
                return None
            return {
                "views": merged_views,
                "depth_mm": merged_dmm,
                "verified_depth": merged_vbuf,
                "publication_ns": merged_pub,
                "supporting": merged_supp,
                "reference_poses_xyz_m": merged_refs,
                "updated_cameras": updated_cams,
                "camera_stations": merged_cam_st,
            }

    def snapshot(self) -> SpatialSnapshot:
        with self._lock:
            return self._head

    def snapshot_at(self, cursor: SceneCursor) -> SpatialSnapshot | None:
        """Return the exact retained immutable snapshot committed at ``cursor``, or ``None``."""
        with self._lock:
            if (cursor.scene_id != self._head.cursor.scene_id
                    or cursor.epoch != self._head.cursor.epoch
                    or type(cursor.revision) is not int):
                return None
            snap = self._snapshots_by_rev.get(cursor.revision)
            if snap is None and self._aux_baseline_snapshot is not None and self._aux_baseline_snapshot.cursor == cursor:
                return self._aux_baseline_snapshot
            return snap

    def pin_snapshot(
        self,
        cursor: SceneCursor,
        *,
        label: str | None = None,
        max_pins: int = 8,
    ) -> SpatialSnapshot:
        """Pin a retained snapshot revision against sliding-window eviction (bounded by ``max_pins``)."""
        with self._lock:
            head = self._head
            if cursor.scene_id != head.cursor.scene_id or cursor.epoch != head.cursor.epoch:
                raise RevisionConflict("Cannot pin cursor from a different or reset scene epoch", cursor=head.cursor)
            snap = self._snapshots_by_rev.get(int(cursor.revision))
            if snap is None and self._aux_baseline_snapshot is not None and self._aux_baseline_snapshot.cursor == cursor:
                snap = self._aux_baseline_snapshot
                self._snapshots_by_rev[int(cursor.revision)] = snap
            if snap is None:
                raise RevisionConflict(
                    f"Cannot pin revision {cursor.revision}: snapshot has been evicted or does not exist",
                    cursor=head.cursor,
                )
            rev = int(cursor.revision)
            if rev not in self._pinned_revisions and len(self._pinned_revisions) >= max(1, int(max_pins)):
                raise SceneCapacityError(
                    f"Pinned cursor limit ({max_pins}) reached; unpin an existing cursor first",
                    cursor=head.cursor,
                )
            self._pinned_revisions[rev] = str(label) if label is not None else self._pinned_revisions.get(rev)
            return snap

    def unpin_snapshot(self, cursor: SceneCursor) -> bool:
        """Release a pinned snapshot revision if present in the current epoch."""
        with self._lock:
            head = self._head
            if cursor.scene_id != head.cursor.scene_id or cursor.epoch != head.cursor.epoch:
                return False
            rev = int(cursor.revision)
            if rev not in self._pinned_revisions:
                return False
            self._pinned_revisions.pop(rev, None)
            return True

    def is_revision_pinned(self, revision: int) -> bool:
        with self._lock:
            return int(revision) in self._pinned_revisions

    def pinned_cursors(self) -> list[dict[str, Any]]:
        with self._lock:
            head = self._head.cursor
            return [
                {
                    "cursor": SceneCursor(head.scene_id, head.epoch, rev).to_dict(),
                    "label": lbl,
                }
                for rev, lbl in sorted(self._pinned_revisions.items())
            ]

    def preview_semantic_snapshot(
        self, expected: SceneCursor, semantic_views: Sequence[SemanticObservation]
    ) -> SpatialSnapshot:
        """Build a read-only uncommitted preview snapshot with candidate semantic views applied.

        Never mutates ``SceneStore`` state; used so callers can run calibrated ray/free-space
        checks across an incoming multi-camera bundle before committing atomically via
        :meth:`commit_bundle`.
        """
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Scene changed before semantic preview", cursor=head.cursor)
        views = dict(head.semantic_views)
        for view in semantic_views:
            if not isinstance(view, SemanticObservation):
                raise TypeError("semantic_views items must be SemanticObservation instances")
            views[view.source_id] = view
        return replace(head, semantic_views=MappingProxyType(views))

    def changes_since(self, cursor: SceneCursor) -> ChangeBatch:
        """Return contiguous changes and the exact head they describe."""
        with self._lock:
            return self._changes_since_locked(cursor)

    def notify_waiters(self) -> None:
        """Wake all threads blocked in :meth:`wait_for_changes` (e.g. on service shutdown)."""
        with self._published:
            self._published.notify_all()

    def wait_for_changes(
        self,
        cursor: SceneCursor,
        timeout: float | None = None,
        *,
        stop_event: Any = None,
    ) -> ChangeBatch:
        """Wait up to timeout seconds for a commit or stop_event. Return an empty batch on timeout."""
        with self._published:
            if type(cursor.revision) is int:
                self._published.wait_for(
                    lambda: self._head.cursor != cursor or (stop_event is not None and stop_event.is_set()),
                    timeout=timeout,
                )
            return self._changes_since_locked(cursor)

    def _changes_since_locked(self, cursor: SceneCursor) -> ChangeBatch:
        head = self._head
        first_parent = head.cursor.revision - len(self._history)
        if (cursor.scene_id != head.cursor.scene_id or cursor.epoch != head.cursor.epoch
                or type(cursor.revision) is not int or not first_parent <= cursor.revision <= head.cursor.revision):
            return ChangeBatch(head, (), True)
        changes = tuple(
            change
            for rev, bucket, _ in self._history
            if rev > cursor.revision
            for change in bucket
        )
        return ChangeBatch(head, changes, False)

    def publish_surface(
        self, expected: SceneCursor, owner_id: str, source: PersistentSurfaceSnapshot, *, sensor_clock_id: str,
        cause: str = "observation",
    ) -> SpatialSnapshot:
        """Bind a measured mesh and its evidence from one reconstructor snapshot."""
        if not all(isinstance(x, str) and x.strip() for x in (owner_id, sensor_clock_id)):
            raise ValueError("Owner and sensor clock IDs are required")
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Scene changed before publication", cursor=head.cursor)
        if source.coordinate_frame != head.frame_id:
            raise ValueError("Surface must be registered in the scene frame")
        if any(type(n) is not int or n < 0 for n in (source.epoch, source.version)):
            raise ValueError("Owner epoch and version must be nonnegative integers")
        previous = head.surfaces.get(owner_id)
        if previous is None and len(head.surfaces) >= self._max_surfaces:
            raise SceneCapacityError("Surface count exceeds scene capacity", cursor=head.cursor)
        if previous is not None:
            ref = previous.reference
            if (source.epoch, source.version) <= (ref.owner_epoch, ref.owner_version):
                raise RevisionConflict("Owner version must advance", cursor=head.cursor)

        # Prepare the payload outside the writer lock. Bytes prevent a consumer
        # from re-enabling NumPy writes and mutating a published revision.
        vertices = np.asarray(source.vertices_m, dtype=np.float64)
        colors = np.asarray(source.colors_rgb_u8)
        triangles = np.asarray(source.triangles)
        if colors.dtype != np.uint8 or triangles.dtype != np.int32:
            raise ValueError("Owner geometry requires uint8 colors and int32 triangles")
        if vertices.ndim != 2 or vertices.shape[1] != 3 or colors.shape != vertices.shape:
            raise ValueError("Expected matched Nx3 vertex and RGB arrays")
        if triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError("Expected Mx3 triangles")
        size = vertices.nbytes + colors.nbytes + triangles.nbytes
        retained = sum(surface.mesh_bytes for key, surface in head.surfaces.items() if key != owner_id)
        retained += sum(p.geometry.mesh_bytes for p in head.entity_poses.values() if p.geometry is not None)
        if retained + size > self._max_mesh_bytes:
            raise SceneCapacityError("Mesh payload exceeds scene capacity", cursor=head.cursor)
        if not np.isfinite(vertices).all() or (
            triangles.size and (triangles.min() < 0 or triangles.max() >= len(vertices))
        ):
            raise ValueError("Invalid measured mesh")
        surface = MeasuredSurface(
            reference=GeometryRef(owner_id, source.epoch, source.version),
            frame_id=source.coordinate_frame,
            ready=source.ready,
            reason=source.reason,
            sensor_clock_id=sensor_clock_id,
            oldest_contributing_ns=source.oldest_contributing_timestamp_ns,
            newest_contributing_ns=source.newest_contributing_timestamp_ns,
            evidence=tuple(source.contributing_observations),
            compacted_observation_count=source.compacted_observation_count,
            _vertices=vertices.tobytes(),
            _colors=colors.tobytes(),
            _triangles=triangles.tobytes(),
        )
        surfaces = dict(head.surfaces)
        surfaces[owner_id] = surface
        cursor = SceneCursor(expected.scene_id, expected.epoch, expected.revision + 1)
        change = SceneChange(cursor, "surface", owner_id, cause,
                             previous.reference if previous else None, surface.reference)
        return self._commit(head, cursor, MappingProxyType(surfaces), head.entity_poses, change=change)

    def publish_pose(
        self, expected: SceneCursor, entity_id: str, scene_from_entity: np.ndarray, *,
        frame_id: str, gate: SchurObservabilityReport, source_id: str,
        observation_id: str, sensor_clock_id: str, observation_ns: int,
        geometry: ObjectSurface | None = None, cause: str = "observation", tangent: PoseTangent | None = None,
    ) -> SpatialSnapshot:
        """Publish a gated pose in the declared scene frame. Rejection leaves the cursor intact."""
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Scene changed before pose publication", cursor=head.cursor)
        if frame_id != head.frame_id:
            raise ValueError("Pose parent must be the scene frame")
        if not all(isinstance(v, str) and v.strip() for v in
                   (entity_id, source_id, observation_id, sensor_clock_id)):
            raise ValueError("Entity and observation identifiers are required")
        if type(observation_ns) is not int or observation_ns < 0:
            raise ValueError("Observation timestamp must be nonnegative integer nanoseconds")
        if tangent is not None and not isinstance(tangent, PoseTangent):
            raise ValueError("Expected a pose tangent descriptor")
        if not gate.admitted:
            raise ValueError(f"Pose rejected by the observability gate: {gate.reason}")
        if entity_id in head.retired_entities:
            raise RevisionConflict("Entity identity has been retired in this epoch", cursor=head.cursor)
        known_count = len(head.entity_poses) + len(head.unavailable_poses) + len(head.retired_entities)
        if not head.is_active(entity_id) and known_count >= self._max_entities:
            raise SceneCapacityError("Entity count exceeds scene capacity", cursor=head.cursor)
        previous = head.entity_poses.get(entity_id)
        prior = previous or head.unavailable_poses.get(entity_id)
        if prior and sensor_clock_id == prior.sensor_clock_id and observation_ns < prior.observation_ns:
            raise RevisionConflict("Pose predates the current observation", cursor=head.cursor)
        old = previous.geometry if previous is not None else None
        if geometry is not None:
            if geometry.entity_id != entity_id:
                raise ValueError("Geometry must use the entity frame")
            if old is not None and old.reference.owner_id == geometry.reference.owner_id:
                if (geometry.reference.owner_epoch, geometry.reference.owner_version) < (
                    old.reference.owner_epoch, old.reference.owner_version
                ) or (geometry.reference == old.reference and geometry != old):
                    raise RevisionConflict("Obsolete or inconsistent object geometry", cursor=head.cursor)
            retained = sum(s.mesh_bytes for s in head.surfaces.values())
            retained += sum(p.geometry.mesh_bytes for k, p in head.entity_poses.items()
                            if k != entity_id and p.geometry is not None)
            if retained + geometry.mesh_bytes > self._max_mesh_bytes:
                raise SceneCapacityError("Object geometry exceeds scene capacity", cursor=head.cursor)
        transform = _validate_rigid_transform(scene_from_entity, name="scene_from_entity")
        cursor = SceneCursor(expected.scene_id, expected.epoch, expected.revision + 1)
        poses = dict(head.entity_poses)
        information = np.asarray(gate.pose_marginal_information_6x6, dtype=np.float64)
        if (information.shape != (6, 6) or not np.isfinite(information).all()
                or not np.array_equal(information, information.T) or not gate.rank_by_tolerance_scale):
            raise ValueError("Expected symmetric finite 6x6 pose information and rank evidence")
        poses[entity_id] = EntityPose(
            entity_id=entity_id, revision=cursor.revision, source_id=source_id,
            observation_id=observation_id, sensor_clock_id=sensor_clock_id,
            observation_ns=observation_ns, marginal_pose_rank=gate.marginal_pose_rank,
            _pose_information=information.tobytes(),
            admission_reason=gate.reason, _transform=transform.tobytes(), geometry=geometry,
            admission=PoseAdmission(gate.candidate_pose_index, tuple(gate.rank_by_tolerance_scale.items()),
                                    gate.translational_min_singular_value, gate.translational_condition_number,
                                    gate.criteria, tangent),
        )
        change = SceneChange(cursor, "entity_pose", entity_id, cause, old.reference if old else None,
                             geometry.reference if geometry else None)
        return self._commit(head, cursor, head.surfaces, MappingProxyType(poses), change=change)

    def report_pose_unavailable(
        self, expected: SceneCursor, entity_id: str, *, source_id: str, observation_id: str,
        sensor_clock_id: str, observation_ns: int, reason: str,
    ) -> SpatialSnapshot:
        """Record explicit tracking loss while retaining the active entity's identity."""
        head = self.snapshot()
        if expected != head.cursor or not head.is_active(entity_id):
            raise RevisionConflict("Tracking loss requires an active entity at the expected cursor", cursor=head.cursor)
        if not all(isinstance(x, str) and x.strip() for x in (source_id, observation_id, sensor_clock_id, reason)):
            raise ValueError("Tracking loss requires a source, observation, clock and reason")
        if type(observation_ns) is not int or observation_ns < 0:
            raise ValueError("Observation timestamp must be nonnegative integer nanoseconds")
        poses = dict(head.entity_poses)
        old = poses.pop(entity_id, None)
        prior = old or head.unavailable_poses[entity_id]
        if sensor_clock_id == prior.sensor_clock_id and observation_ns < prior.observation_ns:
            raise RevisionConflict("Tracking loss predates the current observation", cursor=head.cursor)
        cursor = SceneCursor(expected.scene_id, expected.epoch, expected.revision + 1)
        missing = dict(head.unavailable_poses)
        missing[entity_id] = UnavailablePose(cursor.revision, source_id, observation_id, sensor_clock_id,
                                             observation_ns, reason)
        change = SceneChange(cursor, "entity_pose", entity_id, "observation",
                             previous_geometry=old.geometry.reference if old and old.geometry else None)
        return self._commit(head, cursor, head.surfaces, MappingProxyType(poses),
                            unavailable=MappingProxyType(missing), change=change)

    def select_surface_point(self, expected, entity_id, point_index, *, reviewer_id, reason):
        """Commit a picked vertex in its measured entity frame, keeping one selection per scene."""
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Selection requires the viewed snapshot", cursor=head.cursor)
        if not all(isinstance(s, str) and s.strip() for s in (reviewer_id, reason)):
            raise ValueError("Expected reviewer ID and selection reason")
        pose = head.entity_poses.get(entity_id)
        surface = pose.geometry if pose else None
        if surface is None or type(point_index) is not int or not 0 <= point_index < len(surface.points_m):
            raise ValueError("Expected a measured vertex in the selected entity")
        text = (entity_id, surface.reference.owner_id, *surface.observation_ids, reviewer_id, reason)
        if sum(len(s.encode()) for s in text) > self._max_semantic_text_bytes:
            raise SceneCapacityError("Selection provenance exceeds text budget", cursor=head.cursor)
        cursor = replace(expected, revision=expected.revision + 1)
        pick = SurfaceSelection(expected, cursor, entity_id, surface.reference, point_index,
                                tuple(surface.points_m[point_index]), int(surface.support[point_index]),
                                surface.observation_ids, reviewer_id, reason)
        change = SceneChange(cursor, "surface_selection", entity_id, "observation", current_geometry=surface.reference)
        return self._commit(head, cursor, head.surfaces, head.entity_poses, change=change, selection=pick)

    def retire_entity(self, expected: SceneCursor, entity_id: str) -> SpatialSnapshot:
        """Remove the entity's pose and local geometry and retain its retirement revision."""
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Scene changed before entity retirement", cursor=head.cursor)
        if not head.is_active(entity_id):
            raise RevisionConflict("Entity is absent or already retired", cursor=head.cursor)
        cursor = SceneCursor(expected.scene_id, expected.epoch, expected.revision + 1)
        poses = dict(head.entity_poses)
        old = poses.pop(entity_id, None)
        retired = dict(head.retired_entities)
        retired[entity_id] = cursor.revision
        change = SceneChange(cursor, "entity_pose", entity_id, "removal",
                             previous_geometry=old.geometry.reference if old and old.geometry else None)
        return self._commit(head, cursor, head.surfaces, MappingProxyType(poses),
                            retired=MappingProxyType(retired), change=change)

    def publish_semantics(self, expected: SceneCursor, view: SemanticObservation, *,
                          cause: str = "observation") -> SpatialSnapshot:
        """Replace the latest image hypotheses for one camera in a single commit."""
        return self._publish_semantics(expected, view, cause)

    def _publish_semantics(self, expected, view, cause, *, transaction_key=None, request_digest=None):
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Scene changed before semantic publication", cursor=head.cursor)
        previous = head.semantic_views.get(view.source_id)
        if (previous is not None and view.observation_ns is not None
                and view.sensor_clock_id == previous.sensor_clock_id
                and view.observation_ns < previous.observation_ns):
            raise RevisionConflict("An observation with a later acquisition time is already published", cursor=head.cursor)
        if len(view.candidates) > self._max_candidates or (
            view.source_id not in head.semantic_views and len(head.semantic_views) >= self._max_views
        ):
            raise SceneCapacityError("Semantic observation exceeds scene capacity", cursor=head.cursor)
        for index, candidate in enumerate(view.candidates):
            link = candidate.association
            if link is None:
                continue
            if (link.view_source_id, link.observation_id, link.candidate_index) != (view.source_id, view.observation_id, index):
                raise RevisionConflict("Semantic association belongs to another observed region", cursor=head.cursor)
            if (link.scene_id, link.epoch) != (expected.scene_id, expected.epoch) or (
                not head.is_active(link.entity_id) and link.entity_id not in head.retired_entities
            ):
                raise RevisionConflict("Semantic association references an unknown scoped entity", cursor=head.cursor)
        views = dict(head.semantic_views)
        views[view.source_id] = view
        current_bytes = sum(v.text_bytes for v in views.values())
        if current_bytes > self._max_semantic_text_bytes:
            raise SceneCapacityError("Semantic text exceeds scene capacity", cursor=head.cursor)
        past = deque(head.past_semantic_views)
        if previous is not None and (previous.observation_id, previous.sensor_clock_id, previous.observation_ns) != (
            view.observation_id, view.sensor_clock_id, view.observation_ns
        ):
            past.append(PastSemanticView(head.cursor, previous))
        total_bytes = current_bytes + sum(item.observation.text_bytes for item in past)
        evicted = head.evicted_semantic_views
        while len(past) > self._max_history or total_bytes > self._max_semantic_text_bytes:
            total_bytes -= past.popleft().observation.text_bytes
            evicted += 1
        cursor = SceneCursor(expected.scene_id, expected.epoch, expected.revision + 1)
        return self._commit(head, cursor, head.surfaces, head.entity_poses, MappingProxyType(views),
                            past_views=tuple(past), evicted_views=evicted,
                            change=SceneChange(cursor, "semantic_view", view.source_id, cause,
                                               transaction_key=transaction_key, request_digest=request_digest))

    def _candidate_view(self, expected, source_id, observation_id, candidate_index):
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Scene changed since the candidate was read", cursor=head.cursor)
        view = head.semantic_views.get(source_id)
        if view is None or view.observation_id != observation_id:
            raise RevisionConflict("Candidate must refer to the published RGB observation", cursor=head.cursor)
        if type(candidate_index) is not int or not 0 <= candidate_index < len(view.candidates):
            raise ValueError("Invalid candidate index")
        return view

    def associate_candidate(
        self, expected: SceneCursor, source_id: str, observation_id: str, candidate_index: int, *,
        entity_id: str, association_source: str, evidence_id: str,
    ) -> SpatialSnapshot:
        """Bind this observed region to a tracked identity using explicit producer evidence."""
        view = self._candidate_view(expected, source_id, observation_id, candidate_index)
        head = self.snapshot()
        if expected != head.cursor or not head.is_active(entity_id):
            raise RevisionConflict("Association requires an active entity in the expected revision", cursor=head.cursor)
        link = EntityAssociation(entity_id, association_source, evidence_id, source_id, observation_id, candidate_index,
                                 expected.scene_id, expected.epoch)
        candidates = list(view.candidates)
        candidates[candidate_index] = replace(candidates[candidate_index], association=link)
        return self.publish_semantics(expected, replace(view, candidates=tuple(candidates)))

    def correct_candidate_label(
        self, expected: SceneCursor, source_id: str, observation_id: str, candidate_index: int, *,
        label: str, reviewer_id: str, reason: str,
    ) -> SpatialSnapshot:
        """Revise one category after human review of a pinned source region."""
        return self._correct_label(expected, source_id, observation_id, candidate_index, label, reviewer_id, reason)

    def submit_label_correction(
        self, expected: SceneCursor, source_id: str, observation_id: str, candidate_index: int, *,
        label: str, reviewer_id: str, reason: str, transaction_id: str,
    ) -> SceneCursor:
        """Submit a retryable correction. Its receipt is the committed cursor."""
        if not isinstance(transaction_id, str) or not transaction_id.strip():
            raise ValueError("A correction transaction ID is required")
        key = hashlib.sha256(json.dumps([reviewer_id, transaction_id]).encode()).hexdigest()
        content = [expected.scene_id, expected.epoch, expected.revision, source_id, observation_id,
                   candidate_index, label, reviewer_id, reason]
        digest = hashlib.sha256(json.dumps(content).encode()).hexdigest()

        def lookup():
            with self._lock:
                if (expected.scene_id, expected.epoch) == (self._head.cursor.scene_id, self._head.cursor.epoch):
                    for _, bucket, _ in reversed(self._history):
                        for change in bucket:
                            if change.transaction_key == key:
                                if change.request_digest != digest:
                                    raise RevisionConflict("Correction transaction ID reused with different content", cursor=self._head.cursor)
                                return change.cursor
            return None

        receipt = lookup()
        if receipt is not None:
            return receipt
        try:
            snapshot = self._correct_label(expected, source_id, observation_id, candidate_index,
                                           label, reviewer_id, reason, transaction_key=key, request_digest=digest)
        except RevisionConflict:
            # A concurrent submission may have committed this exact request.
            receipt = lookup()
            if receipt is None:
                raise
            return receipt
        return snapshot.cursor

    def _correct_label(self, expected, source_id, observation_id, candidate_index, label, reviewer_id,
                       reason, *, transaction_key=None, request_digest=None):
        view = self._candidate_view(expected, source_id, observation_id, candidate_index)
        candidates = list(view.candidates)
        item = candidates[candidate_index]
        model_label = item.label_correction.model_label if item.label_correction else item.label
        correction = LabelCorrection(model_label, reviewer_id, reason,
                                     SceneCursor(expected.scene_id, expected.epoch, expected.revision + 1))
        candidates[candidate_index] = replace(item, label=label, label_correction=correction)
        return self._publish_semantics(expected, replace(view, candidates=tuple(candidates)), "historical_correction",
                                       transaction_key=transaction_key, request_digest=request_digest)

    def ground_candidate(
        self, expected: SceneCursor, source_id: str, observation_id: str, candidate_index: int, *,
        mask_id: str, mask: np.ndarray, depth_m: np.ndarray | None = None, depth_mm: np.ndarray | None = None,
        camera_matrix: np.ndarray,
        camera_frame: str, calibration_id: str, minimum_valid_pixels: int = 1,
    ) -> SpatialSnapshot:
        """Use the registered mask produced for this exact image candidate.

        The producer supplies the candidate index used to prompt the segmenter.
        Only mask pixels inside the candidate box with valid RGB-D range are used.
        Missing support clears the previous location. A location does not admit a pose.
        """
        view = self._candidate_view(expected, source_id, observation_id, candidate_index)
        if type(minimum_valid_pixels) is not int or minimum_valid_pixels < 1:
            raise ValueError("minimum_valid_pixels must be positive")
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != (view.image_height, view.image_width):
            raise ValueError("Expected a boolean mask in the RGB image grid")
        matrix = np.array(camera_matrix, dtype=np.float64, copy=True)
        binding = view.registered_depth
        if binding is not None:
            fx, fy, cx, cy = binding.intrinsics
            if ((camera_frame, calibration_id) != (binding.camera_frame, binding.calibration_id)
                    or not np.array_equal(matrix, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]])):
                raise RevisionConflict("Grounding calibration differs from the published depth binding", cursor=expected)
            if depth_mm is None or depth_m is not None:
                raise ValueError("Ground a depth-bound observation with its registered uint16 depth_mm")
            pixels = binding.verified_pixels(depth_mm, mask.shape, cursor=expected)
            depth_m = pixels.astype(np.float32) / 1000
        elif depth_m is None or depth_mm is not None:
            raise ValueError("Supply metric depth for an observation without a registered depth binding")
        candidate = view.candidates[candidate_index]
        x0, y0, x1, y1 = np.ceil(candidate.bbox_xyxy).astype(int)
        region = np.zeros_like(mask)
        region[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        points = backproject_masked_depth_points(depth_m, region, matrix, pixel_stride=1)
        location = None
        if len(points) >= minimum_valid_pixels:
            location = SurfaceLocation(camera_frame, calibration_id, mask_id, len(points),
                                       tuple(np.median(points, axis=0)))
        candidates = list(view.candidates)
        candidates[candidate_index] = replace(candidate, surface_location=location)
        return self.publish_semantics(expected, replace(view, candidates=tuple(candidates)))

    def publish_entity_lifecycle(
        self,
        expected: SceneCursor,
        record: EntityLifecycleRecord,
        *,
        cause: str = "observation",
    ) -> SpatialSnapshot:
        """Atomically record or update an entity's multi-station epistemic lifecycle state."""
        if not isinstance(record, EntityLifecycleRecord):
            raise TypeError("record must be an EntityLifecycleRecord")
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Scene changed before lifecycle publication", cursor=head.cursor)
        if record.entity_id not in head.entity_lifecycles and len(head.entity_lifecycles) >= self._max_entities:
            raise SceneCapacityError("Entity lifecycle count exceeds scene capacity", cursor=head.cursor)
        if record.last_verified_cursor is not None and (
            record.last_verified_cursor.scene_id != head.cursor.scene_id
            or record.last_verified_cursor.epoch != head.cursor.epoch
        ):
            raise RevisionConflict("Lifecycle last_verified_cursor belongs to a different epoch", cursor=head.cursor)
        cursor = SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)
        lifecycles = dict(head.entity_lifecycles)
        lifecycles[record.entity_id] = record
        change = SceneChange(
            cursor=cursor,
            kind="entity_lifecycle",
            subject_id=record.entity_id,
            cause=cause,
            previous_geometry=None,
            current_geometry=None,
        )
        return self._commit(
            head,
            cursor,
            head.surfaces,
            head.entity_poses,
            change=change,
            lifecycles=MappingProxyType(lifecycles),
        )

    def publish_affordance_anchors(
        self,
        expected: SceneCursor,
        anchors: Mapping[str, MeasuredAffordanceAnchor] | None = None,
        *,
        remove_ids: Sequence[str] = (),
        clear: bool = False,
        cause: str = "observation",
    ) -> SpatialSnapshot:
        """Atomically publish, update, or clear measured 3D affordance anchors in `SceneStore`."""
        return self.commit_bundle(
            expected,
            affordance_anchors=anchors,
            remove_affordance_anchor_ids=remove_ids,
            clear_affordance_anchors=clear,
            cause=cause,
        )

    def commit_bundle(
        self,
        expected: SceneCursor,
        *,
        surfaces: Sequence[SurfaceBundleItem] = (),
        poses: Sequence[PoseBundleItem] = (),
        unavailable_poses: Sequence[UnavailablePoseBundleItem] = (),
        semantic_views: Sequence[SemanticObservation] = (),
        entity_lifecycles: Mapping[str, EntityLifecycleRecord] | None = None,
        replace_entity_lifecycles: bool = False,
        entity_states_3d: Mapping[str, Any] | None = None,
        replace_entity_states_3d: bool = False,
        relation_edges: Sequence[Any] | None = None,
        entity_tracks_4d: Mapping[str, Any] | None = None,
        replace_entity_tracks_4d: bool = False,
        clearance_field_ref: GeometryRef | None | object = _UNSET,
        affordance_anchors: Mapping[str, MeasuredAffordanceAnchor] | None = None,
        remove_affordance_anchor_ids: Sequence[str] = (),
        clear_affordance_anchors: bool = False,
        vo_alignments: Mapping[str, Any] | None = None,
        station_xyyaw: tuple[float, float, float] | None | object = _UNSET,
        robot_specs: Mapping[str, Any] | None = None,
        robot_states: Mapping[str, Any] | None = None,
        replace_robot_states: bool = False,
        cursor_kind: str = "full_observation",
        last_full_observation_cursor: SceneCursor | None | object = _UNSET,
        cause: str = "observation",
    ) -> SpatialSnapshot:
        """Atomically commit a multi-entity / multi-camera state bundle in a single ``revision + 1``.

        Validates every surface, observability-gated pose, semantic view, lifecycle, anchor,
        and capacity limit before acquiring the writer lock. Any validation or cursor conflict
        leaves the committed head and history completely unchanged.
        """
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Scene changed before bundle publication", cursor=head.cursor)

        cursor = SceneCursor(head.cursor.scene_id, head.cursor.epoch, head.cursor.revision + 1)
        changes: list[SceneChange] = []

        # 1. Surfaces
        new_surfaces = dict(head.surfaces)
        seen_surface_owners: set[str] = set()
        for item in surfaces:
            if not isinstance(item, SurfaceBundleItem):
                raise TypeError("surfaces items must be SurfaceBundleItem instances")
            owner_id = item.owner_id
            source = item.source
            sensor_clock_id = item.sensor_clock_id
            if owner_id in seen_surface_owners:
                raise ValueError(f"Duplicate surface owner_id {owner_id!r} in commit_bundle")
            seen_surface_owners.add(owner_id)
            if not all(isinstance(x, str) and x.strip() for x in (owner_id, sensor_clock_id)):
                raise ValueError("Owner and sensor clock IDs are required")
            if source.coordinate_frame != head.frame_id:
                raise ValueError("Surface must be registered in the scene frame")
            if any(type(n) is not int or n < 0 for n in (source.epoch, source.version)):
                raise ValueError("Owner epoch and version must be nonnegative integers")
            previous = new_surfaces.get(owner_id)
            if previous is None and len(new_surfaces) >= self._max_surfaces:
                raise SceneCapacityError("Surface count exceeds scene capacity", cursor=head.cursor)
            if previous is not None:
                ref = previous.reference
                if (source.epoch, source.version) <= (ref.owner_epoch, ref.owner_version):
                    raise RevisionConflict("Owner version must advance", cursor=head.cursor)
            vertices = np.asarray(source.vertices_m, dtype=np.float64)
            colors = np.asarray(source.colors_rgb_u8)
            triangles = np.asarray(source.triangles)
            if colors.dtype != np.uint8 or triangles.dtype != np.int32:
                raise ValueError("Owner geometry requires uint8 colors and int32 triangles")
            if vertices.ndim != 2 or vertices.shape[1] != 3 or colors.shape != vertices.shape:
                raise ValueError("Expected matched Nx3 vertex and RGB arrays")
            if triangles.ndim != 2 or triangles.shape[1] != 3:
                raise ValueError("Expected Mx3 triangles")
            if not np.isfinite(vertices).all() or (
                triangles.size and (triangles.min() < 0 or triangles.max() >= len(vertices))
            ):
                raise ValueError("Invalid measured mesh")
            surface = MeasuredSurface(
                reference=GeometryRef(owner_id, source.epoch, source.version),
                frame_id=source.coordinate_frame,
                ready=source.ready,
                reason=source.reason,
                sensor_clock_id=sensor_clock_id,
                oldest_contributing_ns=source.oldest_contributing_timestamp_ns,
                newest_contributing_ns=source.newest_contributing_timestamp_ns,
                evidence=tuple(source.contributing_observations),
                compacted_observation_count=source.compacted_observation_count,
                _vertices=vertices.tobytes(),
                _colors=colors.tobytes(),
                _triangles=triangles.tobytes(),
            )
            new_surfaces[owner_id] = surface
            changes.append(
                SceneChange(
                    cursor,
                    "surface",
                    owner_id,
                    item.cause,
                    previous.reference if previous else None,
                    surface.reference,
                )
            )

        # 2. Entity poses & unavailable poses
        new_poses = dict(head.entity_poses)
        new_unavailable = dict(head.unavailable_poses)
        pose_eids: set[str] = set()
        for item in poses:
            if not isinstance(item, PoseBundleItem):
                raise TypeError("poses items must be PoseBundleItem instances")
            eid = item.entity_id
            if eid in pose_eids:
                raise ValueError(f"Duplicate entity_id {eid!r} in poses bundle")
            pose_eids.add(eid)
            if item.frame_id != head.frame_id:
                raise ValueError("Pose parent must be the scene frame")
            if not all(isinstance(v, str) and v.strip() for v in
                       (eid, item.source_id, item.observation_id, item.sensor_clock_id)):
                raise ValueError("Entity and observation identifiers are required")
            if type(item.observation_ns) is not int or item.observation_ns < 0:
                raise ValueError("Observation timestamp must be nonnegative integer nanoseconds")
            if item.tangent is not None and not isinstance(item.tangent, PoseTangent):
                raise ValueError("Expected a pose tangent descriptor")
            if not item.gate.admitted:
                raise ValueError(f"Pose rejected by the observability gate: {item.gate.reason}")
            if eid in head.retired_entities:
                raise RevisionConflict("Entity identity has been retired in this epoch", cursor=head.cursor)
            active_now = eid in new_poses or eid in new_unavailable
            known_count = len(new_poses) + len(new_unavailable) + len(head.retired_entities)
            if not active_now and known_count >= self._max_entities:
                raise SceneCapacityError("Entity count exceeds scene capacity", cursor=head.cursor)
            previous_pose = new_poses.get(eid)
            prior = previous_pose or new_unavailable.get(eid)
            if prior and item.sensor_clock_id == prior.sensor_clock_id and item.observation_ns < prior.observation_ns:
                raise RevisionConflict("Pose predates the current observation", cursor=head.cursor)
            old_geom = previous_pose.geometry if previous_pose is not None else None
            if item.geometry is not None:
                if item.geometry.entity_id != eid:
                    raise ValueError("Geometry must use the entity frame")
                if old_geom is not None and old_geom.reference.owner_id == item.geometry.reference.owner_id:
                    if (item.geometry.reference.owner_epoch, item.geometry.reference.owner_version) < (
                        old_geom.reference.owner_epoch, old_geom.reference.owner_version
                    ) or (item.geometry.reference == old_geom.reference and item.geometry != old_geom):
                        raise RevisionConflict("Obsolete or inconsistent object geometry", cursor=head.cursor)
            transform = _validate_rigid_transform(item.scene_from_entity, name="scene_from_entity")
            information = np.asarray(item.gate.pose_marginal_information_6x6, dtype=np.float64)
            if (information.shape != (6, 6) or not np.isfinite(information).all()
                    or not np.array_equal(information, information.T) or not item.gate.rank_by_tolerance_scale):
                raise ValueError("Expected symmetric finite 6x6 pose information and rank evidence")
            new_poses[eid] = EntityPose(
                entity_id=eid,
                revision=cursor.revision,
                source_id=item.source_id,
                observation_id=item.observation_id,
                sensor_clock_id=item.sensor_clock_id,
                observation_ns=item.observation_ns,
                marginal_pose_rank=item.gate.marginal_pose_rank,
                _pose_information=information.tobytes(),
                admission_reason=item.gate.reason,
                _transform=transform.tobytes(),
                geometry=item.geometry,
                admission=PoseAdmission(
                    item.gate.candidate_pose_index,
                    tuple(item.gate.rank_by_tolerance_scale.items()),
                    item.gate.translational_min_singular_value,
                    item.gate.translational_condition_number,
                    item.gate.criteria,
                    item.tangent,
                ),
            )
            new_unavailable.pop(eid, None)
            changes.append(
                SceneChange(
                    cursor,
                    "entity_pose",
                    eid,
                    item.cause,
                    old_geom.reference if old_geom else None,
                    item.geometry.reference if item.geometry else None,
                )
            )

        for item in unavailable_poses:
            if not isinstance(item, UnavailablePoseBundleItem):
                raise TypeError("unavailable_poses items must be UnavailablePoseBundleItem instances")
            eid = item.entity_id
            if eid in pose_eids:
                raise ValueError(f"Entity {eid!r} cannot be both posed and unavailable in the same bundle")
            if eid not in new_poses and eid not in new_unavailable:
                raise RevisionConflict("Tracking loss requires an active entity at the expected cursor", cursor=head.cursor)
            if not all(isinstance(x, str) and x.strip() for x in
                       (item.source_id, item.observation_id, item.sensor_clock_id, item.reason)):
                raise ValueError("Tracking loss requires a source, observation, clock and reason")
            if type(item.observation_ns) is not int or item.observation_ns < 0:
                raise ValueError("Observation timestamp must be nonnegative integer nanoseconds")
            old_pose = new_poses.pop(eid, None)
            prior = old_pose or new_unavailable[eid]
            if item.sensor_clock_id == prior.sensor_clock_id and item.observation_ns < prior.observation_ns:
                raise RevisionConflict("Tracking loss predates the current observation", cursor=head.cursor)
            new_unavailable[eid] = UnavailablePose(
                cursor.revision,
                item.source_id,
                item.observation_id,
                item.sensor_clock_id,
                item.observation_ns,
                item.reason,
            )
            changes.append(
                SceneChange(
                    cursor,
                    "entity_pose",
                    eid,
                    "observation",
                    previous_geometry=old_pose.geometry.reference if old_pose and old_pose.geometry else None,
                )
            )

        # Combined mesh byte capacity validation
        if surfaces or poses:
            total_mesh_bytes = sum(s.mesh_bytes for s in new_surfaces.values())
            total_mesh_bytes += sum(p.geometry.mesh_bytes for p in new_poses.values() if p.geometry is not None)
            if total_mesh_bytes > self._max_mesh_bytes:
                raise SceneCapacityError("Bundle mesh payload exceeds scene capacity", cursor=head.cursor)

        # 3. Semantic views (multi-camera atomic update)
        new_views: dict[str, SemanticObservation] | None = None
        new_past_views: tuple[PastSemanticView, ...] | None = None
        new_evicted_views: int | None = None
        if semantic_views:
            views_map = dict(head.semantic_views)
            past = deque(head.past_semantic_views)
            evicted = head.evicted_semantic_views
            seen_sources: set[str] = set()
            for view in semantic_views:
                if not isinstance(view, SemanticObservation):
                    raise TypeError("semantic_views items must be SemanticObservation instances")
                if view.source_id in seen_sources:
                    raise ValueError(f"Duplicate semantic source_id {view.source_id!r} in commit_bundle")
                seen_sources.add(view.source_id)
                previous = views_map.get(view.source_id)
                if (previous is not None and view.observation_ns is not None
                        and view.sensor_clock_id == previous.sensor_clock_id
                        and view.observation_ns < previous.observation_ns):
                    raise RevisionConflict(
                        "An observation with a later acquisition time is already published",
                        cursor=head.cursor,
                    )
                if len(view.candidates) > self._max_candidates or (
                    view.source_id not in views_map and len(views_map) >= self._max_views
                ):
                    raise SceneCapacityError("Semantic observation exceeds scene capacity", cursor=head.cursor)
                for index, candidate in enumerate(view.candidates):
                    link = candidate.association
                    if link is None:
                        continue
                    if (link.view_source_id, link.observation_id, link.candidate_index) != (
                        view.source_id, view.observation_id, index
                    ):
                        raise RevisionConflict("Semantic association belongs to another observed region", cursor=head.cursor)
                    if (link.scene_id, link.epoch) != (expected.scene_id, expected.epoch) or (
                        link.entity_id not in new_poses
                        and link.entity_id not in new_unavailable
                        and link.entity_id not in head.retired_entities
                    ):
                        raise RevisionConflict("Semantic association references an unknown scoped entity", cursor=head.cursor)
                views_map[view.source_id] = view
                if previous is not None and (previous.observation_id, previous.sensor_clock_id, previous.observation_ns) != (
                    view.observation_id, view.sensor_clock_id, view.observation_ns
                ):
                    past.append(PastSemanticView(head.cursor, previous))
                changes.append(SceneChange(cursor, "semantic_view", view.source_id, cause))
            current_bytes = sum(v.text_bytes for v in views_map.values())
            if current_bytes > self._max_semantic_text_bytes:
                raise SceneCapacityError("Semantic text exceeds scene capacity", cursor=head.cursor)
            total_bytes = current_bytes + sum(item.observation.text_bytes for item in past)
            while len(past) > self._max_history or total_bytes > self._max_semantic_text_bytes:
                total_bytes -= past.popleft().observation.text_bytes
                evicted += 1
            new_views = views_map
            new_past_views = tuple(past)
            new_evicted_views = evicted

        # 4. Entity lifecycles
        new_lifecycles: dict[str, EntityLifecycleRecord] | None = None
        if entity_lifecycles is not None or replace_entity_lifecycles:
            lc_map = {} if replace_entity_lifecycles else dict(head.entity_lifecycles)
            if entity_lifecycles is not None:
                for eid, rec in entity_lifecycles.items():
                    if not isinstance(rec, EntityLifecycleRecord):
                        raise TypeError("entity_lifecycles values must be EntityLifecycleRecord instances")
                    if str(eid) != rec.entity_id:
                        raise ValueError(f"Lifecycle key {eid!r} mismatches record.entity_id {rec.entity_id!r}")
                    if rec.last_verified_cursor is not None and (
                        rec.last_verified_cursor.scene_id != cursor.scene_id
                        or rec.last_verified_cursor.epoch != cursor.epoch
                        or rec.last_verified_cursor.revision > cursor.revision
                    ):
                        raise RevisionConflict("Lifecycle last_verified_cursor belongs to a different epoch or future revision", cursor=head.cursor)
                    lc_map[rec.entity_id] = rec
                    changes.append(SceneChange(cursor, "entity_lifecycle", rec.entity_id, cause))
            if len(lc_map) > self._max_entities:
                raise SceneCapacityError("Entity lifecycle count exceeds scene capacity", cursor=head.cursor)
            new_lifecycles = lc_map
            if replace_entity_lifecycles and not entity_lifecycles and head.entity_lifecycles:
                changes.append(SceneChange(cursor, "entity_lifecycle", "*", cause))

        # 5. Schema v2: Affordance anchors
        new_anchors: dict[str, MeasuredAffordanceAnchor] | None = None
        if affordance_anchors is not None or remove_affordance_anchor_ids or clear_affordance_anchors:
            anc_map = {} if clear_affordance_anchors else dict(head.affordance_anchors)
            for rid in remove_affordance_anchor_ids:
                if str(rid) in anc_map:
                    del anc_map[str(rid)]
                    changes.append(SceneChange(cursor, "affordance_anchor", str(rid), cause))
            if affordance_anchors is not None:
                for aid, anc in affordance_anchors.items():
                    if not isinstance(anc, MeasuredAffordanceAnchor):
                        raise TypeError("affordance_anchors values must be MeasuredAffordanceAnchor instances")
                    if str(aid) != anc.anchor_id:
                        raise ValueError(f"Anchor key {aid!r} mismatches anchor.anchor_id {anc.anchor_id!r}")
                    if anc.cursor is not None and (
                        anc.cursor.scene_id != cursor.scene_id
                        or anc.cursor.epoch != cursor.epoch
                    ):
                        raise RevisionConflict("Anchor cursor belongs to a different epoch", cursor=head.cursor)
                    anc_map[anc.anchor_id] = anc
                    changes.append(SceneChange(cursor, "affordance_anchor", anc.anchor_id, cause))
            if len(anc_map) > self._max_affordance_anchors:
                raise SceneCapacityError("Affordance anchor count exceeds scene capacity", cursor=head.cursor)
            if clear_affordance_anchors and not affordance_anchors and not remove_affordance_anchor_ids and head.affordance_anchors:
                changes.append(SceneChange(cursor, "affordance_anchor", "*", cause))
            new_anchors = anc_map

        # 6. Schema v2: Volumetric entity states, relation edges, 4D tracks, clearance ref, VO alignments, station
        new_states_3d: Mapping[str, Any] | None = None
        if entity_states_3d is not None or replace_entity_states_3d:
            st_map = {} if replace_entity_states_3d else dict(head.entity_states_3d)
            if entity_states_3d is not None:
                for eid, st_obj in entity_states_3d.items():
                    st_map[str(eid)] = st_obj
                    changes.append(SceneChange(cursor, "entity_state_3d", str(eid), cause))
            if len(st_map) > self._max_entities:
                raise SceneCapacityError("3D entity state count exceeds scene capacity", cursor=head.cursor)
            if replace_entity_states_3d and not entity_states_3d and head.entity_states_3d:
                changes.append(SceneChange(cursor, "entity_state_3d", "*", cause))
            new_states_3d = MappingProxyType(st_map)

        new_rel_edges: tuple[Any, ...] | None = None
        if relation_edges is not None:
            new_rel_edges = tuple(relation_edges)
            changes.append(SceneChange(cursor, "relation_edges", "graph", cause))

        new_tracks_4d: Mapping[str, Any] | None = None
        if entity_tracks_4d is not None or replace_entity_tracks_4d:
            tr_map = {} if replace_entity_tracks_4d else dict(head.entity_tracks_4d)
            if entity_tracks_4d is not None:
                for eid, tr_obj in entity_tracks_4d.items():
                    tr_map[str(eid)] = tr_obj
                    changes.append(SceneChange(cursor, "entity_track_4d", str(eid), cause))
            if replace_entity_tracks_4d and not entity_tracks_4d and head.entity_tracks_4d:
                changes.append(SceneChange(cursor, "entity_track_4d", "*", cause))
            if len(tr_map) > self._max_entities:
                raise SceneCapacityError("4D entity track count exceeds scene capacity", cursor=head.cursor)
            new_tracks_4d = MappingProxyType(tr_map)

        new_clearance_ref: GeometryRef | None | object = _UNSET
        if clearance_field_ref is not _UNSET:
            if clearance_field_ref is not None and not isinstance(clearance_field_ref, GeometryRef):
                raise TypeError("clearance_field_ref must be a GeometryRef or None")
            new_clearance_ref = clearance_field_ref
            changes.append(
                SceneChange(
                    cursor,
                    "clearance_field",
                    clearance_field_ref.owner_id if clearance_field_ref is not None else "cleared",
                    cause,
                    previous_geometry=head.clearance_field_ref,
                    current_geometry=clearance_field_ref,
                )
            )

        new_vo: Mapping[str, Any] | None = None
        if vo_alignments is not None:
            vo_map = dict(head.vo_alignments)
            for cid, vo_obj in vo_alignments.items():
                vo_map[str(cid)] = vo_obj
                changes.append(SceneChange(cursor, "vo_alignment", str(cid), cause))
            new_vo = MappingProxyType(vo_map)

        new_station: tuple[float, float, float] | None | object = _UNSET
        if station_xyyaw is not _UNSET:
            if station_xyyaw is None:
                new_station = None
            else:
                st_arr = np.asarray(station_xyyaw, dtype=np.float64).reshape(3)
                if not np.isfinite(st_arr).all():
                    raise ValueError("station_xyyaw must contain finite (x, y, yaw) values")
                new_station = (float(st_arr[0]), float(st_arr[1]), float(st_arr[2]))
            if not changes and new_station != head.station_xyyaw:
                changes.append(SceneChange(cursor, "station_pose", "base", cause))

        new_robot_specs: Mapping[str, Any] | None = None
        if robot_specs is not None:
            rspec_map = dict(head.robot_specs)
            for rid, rspec_obj in robot_specs.items():
                rspec_map[str(rid)] = rspec_obj
                changes.append(SceneChange(cursor, "robot_spec", str(rid), cause))
            new_robot_specs = MappingProxyType(rspec_map)

        new_robot_states: Mapping[str, Any] | None = None
        if robot_states is not None or replace_robot_states:
            rstate_map = {} if replace_robot_states else dict(head.robot_states)
            if robot_states is not None:
                for rid, rstate_obj in robot_states.items():
                    rstate_map[str(rid)] = rstate_obj
                    changes.append(SceneChange(cursor, "robot_state", str(rid), cause))
            if replace_robot_states and not robot_states and head.robot_states:
                changes.append(SceneChange(cursor, "robot_state", "*", cause))
            new_robot_states = MappingProxyType(rstate_map)

        if not changes:
            raise ValueError("commit_bundle requires at least one state mutation")

        return self._commit(
            head,
            cursor,
            MappingProxyType(new_surfaces) if surfaces else head.surfaces,
            MappingProxyType(new_poses) if (poses or unavailable_poses) else head.entity_poses,
            MappingProxyType(new_views) if new_views is not None else None,
            change=None,
            changes=tuple(changes),
            unavailable=MappingProxyType(new_unavailable) if (poses or unavailable_poses) else head.unavailable_poses,
            past_views=new_past_views,
            evicted_views=new_evicted_views,
            lifecycles=MappingProxyType(new_lifecycles) if new_lifecycles is not None else None,
            entity_states_3d=new_states_3d,
            relation_edges=new_rel_edges,
            entity_tracks_4d=new_tracks_4d,
            clearance_field_ref=new_clearance_ref,
            affordance_anchors=MappingProxyType(new_anchors) if new_anchors is not None else None,
            vo_alignments=new_vo,
            station_xyyaw=new_station,
            robot_specs=new_robot_specs,
            robot_states=new_robot_states,
            cursor_kind=cursor_kind,
            last_full_observation_cursor=last_full_observation_cursor,
        )

    def reset(
        self,
        expected: SceneCursor,
        *,
        preserved_revolute_baselines: Mapping[str, Any] | None = None,
        preserved_prismatic_baselines: Mapping[str, Any] | None = None,
    ) -> SpatialSnapshot:
        head = self.snapshot()
        if expected != head.cursor:
            raise RevisionConflict("Scene changed before reset", cursor=head.cursor)
        return self._commit(
            head,
            SceneCursor(expected.scene_id, expected.epoch + 1, 0),
            MappingProxyType({}),
            MappingProxyType({}),
            MappingProxyType({}),
            retired=MappingProxyType({}),
            past_views=(),
            evicted_views=0,
            lifecycles=MappingProxyType({}),
            entity_states_3d=MappingProxyType({}),
            relation_edges=(),
            entity_tracks_4d=MappingProxyType({}),
            clearance_field_ref=None,
            affordance_anchors=MappingProxyType({}),
            vo_alignments=MappingProxyType({}),
            station_xyyaw=None,
            robot_specs=head.robot_specs,
            robot_states=MappingProxyType({}),
            change=None,
            preserved_revolute_baselines=preserved_revolute_baselines,
            preserved_prismatic_baselines=preserved_prismatic_baselines,
        )

    def _commit(
        self, head: SpatialSnapshot, cursor: SceneCursor, surfaces: Mapping[str, MeasuredSurface],
        poses: Mapping[str, EntityPose], views: Mapping[str, SemanticObservation] | None = None,
        *, change: SceneChange | None, retired: Mapping[str, int] | None = None,
        unavailable: Mapping[str, UnavailablePose] | None = None,
        past_views: tuple[PastSemanticView, ...] | None = None, evicted_views: int | None = None,
        selection: SurfaceSelection | None = None,
        lifecycles: Mapping[str, EntityLifecycleRecord] | None = None,
        changes: tuple[SceneChange, ...] | None = None,
        entity_states_3d: Mapping[str, Any] | None = None,
        relation_edges: tuple[Any, ...] | None = None,
        entity_tracks_4d: Mapping[str, Any] | None = None,
        clearance_field_ref: GeometryRef | None | object = _UNSET,
        affordance_anchors: Mapping[str, MeasuredAffordanceAnchor] | None = None,
        vo_alignments: Mapping[str, Any] | None = None,
        station_xyyaw: tuple[float, float, float] | None | object = _UNSET,
        robot_specs: Mapping[str, Any] | None = None,
        robot_states: Mapping[str, Any] | None = None,
        cursor_kind: str = "full_observation",
        last_full_observation_cursor: SceneCursor | None | object = _UNSET,
        preserved_revolute_baselines: Mapping[str, Any] | None = None,
        preserved_prismatic_baselines: Mapping[str, Any] | None = None,
    ) -> SpatialSnapshot:
        change_batch: tuple[SceneChange, ...] | None
        if changes is not None:
            change_batch = tuple(changes)
        elif change is not None:
            change_batch = (change,)
        else:
            change_batch = None

        id_bytes = 0
        if change_batch is not None:
            allowed_causes = ("removal",) if retired is not None else ("observation", "historical_correction", "physical_motion")
            for ch in change_batch:
                if ch.cause not in allowed_causes:
                    raise ValueError("Unknown publication cause")
                id_bytes += len(ch.subject_id.encode()) + sum(
                    len(ref.owner_id.encode()) for ref in (ch.previous_geometry, ch.current_geometry)
                    if ref is not None
                )
                id_bytes += len(ch.transaction_key or "") + len(ch.request_digest or "")
            if id_bytes > self._max_history_id_bytes:
                raise SceneCapacityError("Change identifiers exceed history capacity", cursor=head.cursor)
        if unavailable is None:
            unavailable = head.unavailable_poses
            if change_batch is None:
                unavailable = MappingProxyType({})
            else:
                remaining: dict[str, UnavailablePose] | None = None
                for ch in change_batch:
                    if ch.kind == "entity_pose" and ch.subject_id in (remaining if remaining is not None else unavailable):
                        if remaining is None:
                            remaining = dict(unavailable)
                        del remaining[ch.subject_id]
                if remaining is not None:
                    unavailable = MappingProxyType(remaining)
        with self._lock:
            if self._head is not head:
                raise RevisionConflict("Scene changed while preparing publication", cursor=self._head.cursor)
            if change_batch is not None:
                tx_keys = {ch.transaction_key for ch in change_batch if ch.transaction_key is not None}
                if tx_keys and any(
                    previous.transaction_key in tx_keys
                    for _, bucket, _ in self._history
                    for previous in bucket
                ):
                    raise RevisionConflict("Correction transaction already committed", cursor=self._head.cursor)
            if change_batch is None:
                eff_cursor_kind = "full_observation"
                eff_last_full: SceneCursor | None = None
            else:
                eff_cursor_kind = str(cursor_kind or "full_observation")
                if last_full_observation_cursor is not _UNSET:
                    eff_last_full = last_full_observation_cursor  # type: ignore[assignment]
                elif eff_cursor_kind == "ephemeral_substep":
                    eff_last_full = head.last_full_observation_cursor or (head.cursor if head.semantic_views else None)
                else:
                    eff_last_full = cursor
            snapshot = SpatialSnapshot(
                cursor,
                head.frame_id,
                monotonic_ns(),
                head.publication_clock_id,
                surfaces,
                poses,
                head.semantic_views if views is None else views,
                head.retired_entities if retired is None else retired,
                unavailable,
                head.past_semantic_views if past_views is None else past_views,
                head.evicted_semantic_views if evicted_views is None else evicted_views,
                (selection or head.selected_point) if change_batch is not None else None,
                head.entity_lifecycles if lifecycles is None else lifecycles,
                head.entity_states_3d if entity_states_3d is None else entity_states_3d,
                head.relation_edges if relation_edges is None else relation_edges,
                head.entity_tracks_4d if entity_tracks_4d is None else entity_tracks_4d,
                head.clearance_field_ref if clearance_field_ref is _UNSET else clearance_field_ref,
                head.affordance_anchors if affordance_anchors is None else affordance_anchors,
                head.vo_alignments if vo_alignments is None else vo_alignments,
                head.station_xyyaw if station_xyyaw is _UNSET else station_xyyaw,
                eff_cursor_kind,
                eff_last_full,
                head.robot_specs if robot_specs is None else robot_specs,
                head.robot_states if robot_states is None else robot_states,
            )
            if change_batch is None:  # The new epoch starts at revision zero.
                self._history.clear()
                self._history_id_bytes = 0
                self._snapshots.clear()
                self._snapshots_by_rev.clear()
                self._aux_regions.clear()
                self._aux_receptacles.clear()
                self._aux_region_baseline_heightfields.clear()
                self._aux_region_cursor_baselines.clear()
                self._aux_region_interiors.clear()
                self._aux_bound_entities.clear()
                self._aux_baseline_clusters.clear()
                self._aux_baseline_cursor = None
                self._aux_baseline_snapshot = None
                self._aux_workspace_bounds_xy_m = None
                self._aux_view_records.clear()
                self._aux_view_order.clear()
                self._aux_prismatic_baselines.clear()
                self._aux_revolute_baselines.clear()
                if preserved_prismatic_baselines:
                    self._aux_prismatic_baselines.update(preserved_prismatic_baselines)
                if preserved_revolute_baselines:
                    self._aux_revolute_baselines.update(preserved_revolute_baselines)
                self._pinned_revisions.clear()
            else:
                self._history.append((cursor.revision, change_batch, id_bytes))
                self._history_id_bytes += id_bytes
                while len(self._history) > self._max_history or self._history_id_bytes > self._max_history_id_bytes:
                    _, _, evicted = self._history.popleft()
                    self._history_id_bytes -= evicted
            self._snapshots.append(snapshot)
            self._snapshots_by_rev[cursor.revision] = snapshot
            while len(self._snapshots) > self._max_retained_snapshots:
                evict_idx = None
                for idx, cand in enumerate(self._snapshots):
                    if cand is not snapshot and cand.cursor.revision not in self._pinned_revisions:
                        evict_idx = idx
                        break
                if evict_idx is None:
                    break
                old_snap = self._snapshots[evict_idx]
                del self._snapshots[evict_idx]
                if self._snapshots_by_rev.get(old_snap.cursor.revision) is old_snap:
                    del self._snapshots_by_rev[old_snap.cursor.revision]
            self._head = snapshot
            self._published.notify_all()
            return self._head
