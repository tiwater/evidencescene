"""Immutable MVCC spatial snapshot and change-batch value objects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import re
from types import MappingProxyType
from typing import Any

import numpy as np

from evidencescene.observability.task_observability import TaskObservability, evaluate_task_information
from evidencescene.protocol.errors import RevisionConflict
from evidencescene.protocol.types import SceneCursor
from evidencescene.surface.object_surface_fusion import measured_free_space_margin
from evidencescene.spatial_state.records import (
    CategoryEvidence,
    DepthComparison,
    EntityCategory,
    EntityLifecycleRecord,
    EntityPose,
    EntityTaskObservability,
    GeometryRef,
    MeasuredAffordanceAnchor,
    MeasuredSurface,
    ObservationForecast,
    PastSemanticView,
    PoseTangent,
    RequirementRevalidation,
    SelectedSurfaceTarget,
    SemanticObservation,
    SpatialRequirementAssessment,
    SurfaceSelection,
    UnavailablePose,
    VerifiedDepthBuffer,
    observation_freshness,
)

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
    regions: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    receptacles: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    region_baseline_heightfields: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    region_interiors: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    bound_entities: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    prismatic_baselines: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    revolute_baselines: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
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

