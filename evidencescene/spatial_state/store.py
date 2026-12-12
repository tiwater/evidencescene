"""Atomic MVCC SceneStore managing immutable SpatialSnapshots, pinning, and change streams."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
import hashlib
import json
from threading import Condition, Lock
from time import monotonic_ns
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import numpy as np

from evidencescene.observability.factor_graph_observability import SchurObservabilityReport
from evidencescene.primitives.geometry import _validate_rigid_transform
from evidencescene.primitives.mask_depth_pca_pose import backproject_masked_depth_points
from evidencescene.protocol.errors import RevisionConflict, SceneCapacityError
from evidencescene.protocol.types import SceneCursor
from evidencescene.surface.persistent_static_surface import PersistentSurfaceSnapshot
from evidencescene.spatial_state.records import (
    EntityAssociation,
    EntityLifecycleRecord,
    EntityPose,
    GeometryRef,
    LabelCorrection,
    MeasuredAffordanceAnchor,
    MeasuredSurface,
    ObjectSurface,
    PastSemanticView,
    PoseAdmission,
    PoseBundleItem,
    PoseTangent,
    SemanticObservation,
    SurfaceBundleItem,
    SurfaceLocation,
    SurfaceSelection,
    UnavailablePose,
    UnavailablePoseBundleItem,
    _UNSET,
    _copy_view_record_shallow,
)
from evidencescene.spatial_state.snapshot import ChangeBatch, SceneChange, SpatialSnapshot

class SceneStore:
    """Atomically publish owner snapshots. Readers may retain an earlier revision."""

    def __init__(self, frame_id: str, *, scene_id: str | None = None,
                 initial_epoch: int = 0, max_surfaces: int = 64, max_mesh_bytes: int = 64 << 20,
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
        self._head = SpatialSnapshot(SceneCursor(resolved_scene_id, initial_epoch, 0), frame_id, monotonic_ns(),
                                     f"{resolved_scene_id}/monotonic", MappingProxyType({}))
        self._snapshots: deque[SpatialSnapshot] = deque([self._head])
        self._snapshots_by_rev: dict[int, SpatialSnapshot] = {0: self._head}
        # Epoch-scoped archive & view records (versioned registries live inside immutable SpatialSnapshot).
        self._aux_region_cursor_baselines: dict[tuple[str, int, int], dict[str, Any]] = {}
        self._aux_baseline_clusters: list[Any] = []
        self._aux_baseline_cursor: SceneCursor | None = None
        self._aux_baseline_snapshot: SpatialSnapshot | None = None
        self._aux_workspace_bounds_xy_m: tuple[float, float, float, float] | None = None
        self._aux_view_records: dict[tuple[int, int], dict[str, Any]] = {}
        self._aux_view_order: deque[tuple[int, int]] = deque()
        self._aux_max_view_records: int = max(1, int(max_retained_snapshots))
        self._aux_contact_candidates: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
        self._aux_contact_candidates_order: deque[tuple[int, int]] = deque()
        self._pinned_revisions: dict[int, str | None] = {}

    # ------------------------------------------------------------------
    # Auxiliary world state.
    #
    # This used to be reached into as `_aux_*` from four external modules
    # (spatial_relations.evaluator, spatial_runtime.rgbd_pool, spatial_runtime.runtime,
    # affordance.analyzer), including in-place mutation and direct attribute assignment.
    # That made the store's auxiliary state an undocumented private contract and let
    # writes bypass any named operation. These are now formal accessors: reads go through
    # properties, writes go through explicit methods.
    # ------------------------------------------------------------------

    @property
    def regions(self) -> Mapping[str, Any]:
        """Registered workspace regions at HEAD."""
        return self._head.regions

    @property
    def receptacles(self) -> Mapping[str, Any]:
        """Registered receptacle models at HEAD."""
        return self._head.receptacles

    @property
    def region_baseline_heightfields(self) -> Mapping[str, Any]:
        """Per-region baseline heightfields at HEAD."""
        return self._head.region_baseline_heightfields

    @property
    def region_interiors(self) -> Mapping[str, Any]:
        """Per-region interior memory at HEAD."""
        return self._head.region_interiors

    @property
    def bound_entities(self) -> Mapping[str, Any]:
        """Entities bound to a measured surface at HEAD."""
        return self._head.bound_entities

    @property
    def prismatic_baselines(self) -> Mapping[str, Any]:
        """Prismatic fixture baselines at HEAD."""
        return self._head.prismatic_baselines

    @property
    def revolute_baselines(self) -> Mapping[str, Any]:
        """Revolute fixture baselines at HEAD."""
        return self._head.revolute_baselines

    @property
    def region_cursor_baselines(self) -> dict[tuple[str, int, int], dict[str, Any]]:
        """Archived per-region baselines keyed by ``(region_id, epoch, revision)``."""
        return self._aux_region_cursor_baselines

    @property
    def baseline_clusters(self) -> list[Any]:
        """Live baseline surface clusters (mutate via :meth:`replace_baseline_clusters`)."""
        return self._aux_baseline_clusters

    def replace_baseline_clusters(self, clusters: Sequence[Any]) -> None:
        """Replace the baseline cluster list in place, preserving the list identity."""
        self._aux_baseline_clusters[:] = list(clusters)

    @property
    def workspace_bounds_xy_m(self) -> tuple[float, float, float, float] | None:
        """Cached workspace XY bounds, or ``None`` when not yet inferred."""
        return self._aux_workspace_bounds_xy_m

    def set_workspace_bounds_xy_m(self, bounds: tuple[float, float, float, float] | None) -> None:
        """Cache inferred workspace XY bounds."""
        self._aux_workspace_bounds_xy_m = bounds

    @property
    def retained_view_record_count(self) -> int:
        """Number of retained RGB-D view records (retention-budget observability)."""
        return len(self._aux_view_records)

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

    def register_contact_candidates(
        self,
        cursor: SceneCursor,
        candidates: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Retain certified affordance contact candidate envelopes strictly bound to ``cursor``."""
        if not candidates:
            return
        with self._lock:
            if cursor.scene_id != self._head.cursor.scene_id or cursor.epoch != self._head.cursor.epoch:
                return
            key = (int(cursor.epoch), int(cursor.revision))
            bucket = self._aux_contact_candidates.get(key)
            if bucket is None:
                bucket = {}
                self._aux_contact_candidates[key] = bucket
                self._aux_contact_candidates_order.append(key)
            for cid, rec in candidates.items():
                bucket[str(cid)] = dict(rec)
            cap = self._aux_max_view_records
            pinned_keys = {(int(self._head.cursor.epoch), int(r)) for r in self._pinned_revisions}
            protected = {key} | pinned_keys
            scanned = 0
            max_scans = len(self._aux_contact_candidates_order)
            while len(self._aux_contact_candidates) > cap and self._aux_contact_candidates_order and scanned < max_scans:
                oldest = self._aux_contact_candidates_order.popleft()
                scanned += 1
                if oldest not in self._aux_contact_candidates:
                    continue
                if oldest in protected:
                    self._aux_contact_candidates_order.append(oldest)
                    continue
                self._aux_contact_candidates.pop(oldest, None)

    def lookup_contact_candidate(
        self,
        cursor: SceneCursor,
        candidate_id: str,
    ) -> dict[str, Any] | None:
        """Look up a certified contact candidate strictly bound to ``cursor``."""
        with self._lock:
            if cursor.scene_id != self._head.cursor.scene_id or cursor.epoch != self._head.cursor.epoch:
                return None
            bucket = self._aux_contact_candidates.get((int(cursor.epoch), int(cursor.revision)))
            if bucket is None:
                return None
            rec = bucket.get(str(candidate_id))
            return dict(rec) if rec is not None else None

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
        regions: Mapping[str, Any] | None = None,
        replace_regions: bool = False,
        receptacles: Mapping[str, Any] | None = None,
        replace_receptacles: bool = False,
        region_baseline_heightfields: Mapping[str, Any] | None = None,
        replace_region_baseline_heightfields: bool = False,
        region_interiors: Mapping[str, Any] | None = None,
        remove_region_interior_ids: Sequence[str] = (),
        replace_region_interiors: bool = False,
        bound_entities: Mapping[str, Any] | None = None,
        replace_bound_entities: bool = False,
        prismatic_baselines: Mapping[str, Any] | None = None,
        replace_prismatic_baselines: bool = False,
        revolute_baselines: Mapping[str, Any] | None = None,
        replace_revolute_baselines: bool = False,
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

        new_regions: Mapping[str, Any] | None = None
        if regions is not None or replace_regions:
            reg_map = {} if replace_regions else dict(head.regions)
            if regions is not None:
                for rid, reg_obj in regions.items():
                    reg_map[str(rid)] = reg_obj
                    if receptacles is None or str(rid) not in receptacles:
                        changes.append(SceneChange(cursor, "region", str(rid), cause))
            if replace_regions and not regions and head.regions:
                changes.append(SceneChange(cursor, "region", "*", cause))
            new_regions = MappingProxyType(reg_map)

        new_receptacles: Mapping[str, Any] | None = None
        if receptacles is not None or replace_receptacles:
            rec_map = {} if replace_receptacles else dict(head.receptacles)
            if receptacles is not None:
                for rid, rec_obj in receptacles.items():
                    rec_map[str(rid)] = rec_obj
                    changes.append(SceneChange(cursor, "receptacle", str(rid), cause))
            if replace_receptacles and not receptacles and head.receptacles:
                changes.append(SceneChange(cursor, "receptacle", "*", cause))
            new_receptacles = MappingProxyType(rec_map)

        new_bhf: Mapping[str, Any] | None = None
        if region_baseline_heightfields is not None or replace_region_baseline_heightfields:
            bhf_map = {} if replace_region_baseline_heightfields else dict(head.region_baseline_heightfields)
            if region_baseline_heightfields is not None:
                for rid, pair in region_baseline_heightfields.items():
                    if isinstance(pair, tuple) and len(pair) == 2:
                        z_ro = np.array(pair[0], copy=True)
                        o_ro = np.array(pair[1], copy=True)
                        z_ro.setflags(write=False)
                        o_ro.setflags(write=False)
                        bhf_map[str(rid)] = (z_ro, o_ro)
                    else:
                        bhf_map[str(rid)] = pair
            new_bhf = MappingProxyType(bhf_map)

        new_interiors: Mapping[str, Any] | None = None
        if region_interiors is not None or remove_region_interior_ids or replace_region_interiors:
            int_map = {} if replace_region_interiors else dict(head.region_interiors)
            for rid in remove_region_interior_ids:
                if str(rid) in int_map:
                    del int_map[str(rid)]
                    changes.append(SceneChange(cursor, "region_memory", str(rid), cause))
            if region_interiors is not None:
                for rid, mem_obj in region_interiors.items():
                    int_map[str(rid)] = mem_obj
                    changes.append(SceneChange(cursor, "region_memory", str(rid), cause))
            if replace_region_interiors and not region_interiors and not remove_region_interior_ids and head.region_interiors:
                changes.append(SceneChange(cursor, "region_memory", "*", cause))
            new_interiors = MappingProxyType(int_map)

        new_bound: Mapping[str, Any] | None = None
        if bound_entities is not None or replace_bound_entities:
            bnd_map = {} if replace_bound_entities else dict(head.bound_entities)
            if bound_entities is not None:
                for eid, bnd_obj in bound_entities.items():
                    bnd_map[str(eid)] = bnd_obj
                    changes.append(SceneChange(cursor, "bound_entity", str(eid), cause))
            if replace_bound_entities and not bound_entities and head.bound_entities:
                changes.append(SceneChange(cursor, "bound_entity", "*", cause))
            new_bound = MappingProxyType(bnd_map)

        new_pri: Mapping[str, Any] | None = None
        if prismatic_baselines is not None or replace_prismatic_baselines:
            pri_map = {} if replace_prismatic_baselines else dict(head.prismatic_baselines)
            if prismatic_baselines is not None:
                for fid, entry in prismatic_baselines.items():
                    pri_map[str(fid)] = entry
                    changes.append(SceneChange(cursor, "fixture", str(fid), cause))
            if replace_prismatic_baselines and not prismatic_baselines and head.prismatic_baselines:
                changes.append(SceneChange(cursor, "fixture", "*", cause))
            new_pri = MappingProxyType(pri_map)

        new_rev: Mapping[str, Any] | None = None
        if revolute_baselines is not None or replace_revolute_baselines:
            rev_map = {} if replace_revolute_baselines else dict(head.revolute_baselines)
            if revolute_baselines is not None:
                for fid, entry in revolute_baselines.items():
                    rev_map[str(fid)] = entry
                    changes.append(SceneChange(cursor, "fixture", str(fid), cause))
            if replace_revolute_baselines and not revolute_baselines and head.revolute_baselines:
                changes.append(SceneChange(cursor, "fixture", "*", cause))
            new_rev = MappingProxyType(rev_map)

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
            regions=new_regions,
            receptacles=new_receptacles,
            region_baseline_heightfields=new_bhf,
            region_interiors=new_interiors,
            bound_entities=new_bound,
            prismatic_baselines=new_pri,
            revolute_baselines=new_rev,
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
            regions=MappingProxyType({}),
            receptacles=MappingProxyType({}),
            region_baseline_heightfields=MappingProxyType({}),
            region_interiors=MappingProxyType({}),
            bound_entities=MappingProxyType({}),
            prismatic_baselines=MappingProxyType(dict(preserved_prismatic_baselines or {})),
            revolute_baselines=MappingProxyType(dict(preserved_revolute_baselines or {})),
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
        regions: Mapping[str, Any] | None = None,
        receptacles: Mapping[str, Any] | None = None,
        region_baseline_heightfields: Mapping[str, Any] | None = None,
        region_interiors: Mapping[str, Any] | None = None,
        bound_entities: Mapping[str, Any] | None = None,
        prismatic_baselines: Mapping[str, Any] | None = None,
        revolute_baselines: Mapping[str, Any] | None = None,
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
                head.regions if regions is None else regions,
                head.receptacles if receptacles is None else receptacles,
                head.region_baseline_heightfields if region_baseline_heightfields is None else region_baseline_heightfields,
                head.region_interiors if region_interiors is None else region_interiors,
                head.bound_entities if bound_entities is None else bound_entities,
                head.prismatic_baselines if prismatic_baselines is None else prismatic_baselines,
                head.revolute_baselines if revolute_baselines is None else revolute_baselines,
            )
            if change_batch is None:  # The new epoch starts at revision zero.
                self._history.clear()
                self._history_id_bytes = 0
                self._snapshots.clear()
                self._snapshots_by_rev.clear()
                self._aux_region_cursor_baselines.clear()
                self._aux_baseline_clusters.clear()
                self._aux_baseline_cursor = None
                self._aux_baseline_snapshot = None
                self._aux_workspace_bounds_xy_m = None
                self._aux_view_records.clear()
                self._aux_view_order.clear()
                self._aux_contact_candidates.clear()
                self._aux_contact_candidates_order.clear()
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
                    self._aux_contact_candidates.pop((int(old_snap.cursor.epoch), int(old_snap.cursor.revision)), None)
            self._head = snapshot
            self._published.notify_all()
            return self._head
