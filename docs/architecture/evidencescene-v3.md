# EvidenceScene v3.0 architecture and migration

Status: proposed implementation design, grounded in repository e9dc396bd6352a40ca80e845708a0bc13e7c1143. Package version remains 2.8.0.
The full recovered rationale, research hypotheses, APIs, roadmap and Epic are in [the handoff](../../EvidenceScene-v3.0.md).

## Current implementation

| Existing module | Reuse in v3 | Remaining gap |
| --- | --- | --- |
| `observability/factor_graph_observability.py` | Schur marginalization and admission decisions | Scene-wide publication semantics and task-conditioned assessment |
| `surface/object_surface_fusion.py` | Existing observation lineage and revisable fusion | Canonical entity/scene integration |
| `surface/persistent_static_surface.py` | Bounded immutable versioned snapshots, epoch, observation freshness, reversible recent corrections | Cross-entity snapshot and revision coordination |
| `surface/persistent_multi_plane.py` | Plane coordination and bounded static geometry | Scene-level representation shared with object entities |
| `primitives/task_profile.py` | Existing task evidence and relation declarations | Standalone dependency/ownership audit and task-space observability semantics |
| `cli.py`, `teleop/`, `docs/assets/js/` | Synthetic pipeline demo, geometric checks and visualization assets | Both interfaces consuming the same runtime snapshot |

These mechanisms are reusable building blocks; their presence does not establish a unified runtime. The current architecture checker enforces subpackage DAG constraints and forbids benchmark imports in runtime code.

## Target ownership and state contract

EvidenceScene maintains spatial state and reports evidence sufficiency. Skill Runtime executes robot capabilities. TRAX selects actions and observation acquisition. No planner, controller or robot safety authorization belongs in the scene store.

Proposed `SpatialSnapshot`: schema version, scene ID, epoch, monotonic scene revision, publication time, explicit clock domain, entities and static geometry references. Each entity carries persistent ID, lifecycle, SE(3) pose and named frame, metres/radians, evidence refs, observation timestamps, geometry revision, uncertainty/observability and validity. Pose and geometry must reference a compatible committed revision. Inferred geometry must remain distinguishable from measured geometry.

Observation time and revision time are separate. A historical correction does not make an old observation fresh. Sensor timestamps and monotonic wall-clock age cannot be subtracted without clock metadata. Unknown, stale, unavailable and observed-free have distinct meanings.

## First integration boundary

The v2 browser viewer loads a fixed frame stream, mesh and point buffers from static assets (`docs/assets/js/scene3d-viewer.js`). Its playback frame index has meaning within one export. A v3 view adapter should project one committed scene snapshot into render data and carry its scene ID, epoch and revision through to the displayed frame.

The inspected ticos-edge checkout at `3b7b694` has a live `PersistentTableSurfaceAdapter` in `apps/scene-runtime/ticos_edge/engine/measured_table_surface.py`. It owns the reconstructors and requests snapshots with a sensor reference timestamp. Capture the existing owner's output at this boundary. The first in-repo producer can exercise the same interface on recorded frames without importing ticos-edge. Identify the geometry by owner ID, owner epoch and owner version. Carry the coordinate frame, readiness reason, contributing observation IDs, compaction count and contributing sensor-time range from the same snapshot. Keep the scene revision and publication clock under the scene store's control.

The upstream spatiotemporal publisher accepts source and production timestamps and defaults a missing source time to production time. At v3 ingestion, a missing sensor timestamp must remain unknown so a publication timestamp cannot imply observation freshness.

## Incremental P0 implementation plan

1. Add transport-independent state records and validation without replacing existing owners. No mandatory TRAX dependency.
2. Build a bounded scene store with atomic publication, immutable reader snapshots, explicit epoch/reset and removal tombstones. Reject incompatible frames and inconsistent geometry/pose references.
3. Adapt an existing surface owner using its snapshot/lineage metadata; distinguish physical movement from historical correction. Keep rollback and provenance limits explicit.
4. Add read queries for entities, poses, geometry, observability and evidence. Add bounded revision changes; a cursor outside retained history must require resnapshot, never silently miss changes.
5. Connect one human-view adapter and one machine client to the same snapshot. Rendering and callbacks run outside the writer lock; slow consumers cannot stall perception.
6. Demonstrate revision propagation and cross-interface consistency on deterministic synthetic data before recorded replay or robot integration.

Keep source algorithms and v2 APIs compatible during migration. Choose exact module boundaries after inspecting imports; do not introduce cycles or promote shadow estimates to authoritative poses.

## Verification gates

Zero mismatched entity/frame/revision references in deterministic dual-consumer tests; explicit unknown for missing evidence; immutable snapshots under concurrent publication; detectable cursor gaps and resets; bounded entity/history memory with an explicit overflow result. Existing regression suite and architecture checker must pass. Compare output digests and latency against the retained kernel baseline; set numerical latency budgets after representative end-to-end measurements, not from a single microbenchmark run.

Task-conditioned observability and perception–action consistency remain P1 research. Active perception is P2. Neither is an initial P0 release requirement.

## Phase 1 implementation contract (schema version 1)

A reader obtains a single immutable SpatialSnapshot. The following records define its logical fields independently of Python storage or wire encoding. All integer counters are nonnegative. Identifiers are nonempty strings scoped as described below.

| Record | Fields and meaning |
| --- | --- |
| Scene cursor | (scene_id, epoch, revision). Allocate a new scene_id at store creation unless restoring a durable cursor. Epoch increments on reset. Within an epoch revision starts at zero and increments once per committed transaction. |
| Snapshot | schema_version=1, cursor, frame_id, published_at, entities keyed by entity_id, geometry keyed by geometry_ref. published_at uses an explicitly identified monotonic clock local to the publisher. |
| Entity | entity_id (stable for the life of this entity in the scene epoch), entity_revision (its last scene revision of change), lifecycle (active or retired), pose, geometry_ref or absent, evidence, observability. An object whose current pose is missing can remain active. Removal yields a tombstone in the change stream. Reintroduction as a different object requires a new identity. |
| Pose | Validity, reason, parent_frame, child_frame, optional parent_from_child, observation timestamp and evidence references. Use a finite right-handed rigid transform with an orthonormal rotation of determinant +1, translation in metres and homogeneous bottom row [0,0,0,1]. Angular quantities use radians. The parent is the declared scene frame or has a committed transform to it. |
| Geometry | geometry_ref=(owner_id, owner_epoch, owner_version), coordinate_frame, measured or inferred origin, readiness, support, observation time range, compacted observation count and an immutable payload or a version-pinned handle. Object-local geometry binds to the entity's child frame. Scene-frame geometry binds directly to the snapshot frame. A pose correction that changes fused coordinates must publish compatible revised geometry or invalidate the binding in the same transaction. |
| Evidence | (source_id, observation_id) and a clock-tagged observation timestamp if available. Clock-tagged time is (clock_id, nanoseconds). A producer clock restart gets a new clock_id. Compacted detail is reported as such. An observation can support more than one entity. |
| Observability | Status (unknown, sufficient, insufficient), reason and evidence references, with optional rank in [0,6] and the gate or task profile that produced it. Keep rejected candidates out of committed poses. Unavailable covariance is absent. A supplied 6×6 covariance names its tangent frame and uses [tx,ty,tz,rx,ry,rz] ordering. |

For queries, *unknown* means there is no supporting observation, *unavailable* means a known source could not supply the requested value, and *stale* retains a previously accepted value with its original observation time. A freshness query requires a reference time in the same clock domain and a declared maximum age. If the clock relation is unknown or the reference precedes the observation, return unknown freshness. A geometric free-space answer requires positive observed-free evidence for that region.

A writer submits changes against an expected cursor. Validate the complete candidate before swapping the reader-visible snapshot and appending its change record under the same lock. On conflict, invalid frames/references, or capacity overflow, return a typed failure with the current cursor and publish nothing. Store configured caps for entity count, geometry and evidence payload bytes, and retained change count/bytes. Account for nested buffers. Export handles pin one immutable version for their documented lifetime. Place explicit limits on outstanding pins for store-managed readers.

Each successful revision emits one Change record with the new cursor, affected identities, prior and new geometry references where relevant, and cause (observation, physical motion, historical correction, removal or reset). A historical correction preserves the original observation clock. A duplicate producer transaction with the same scoped id and content within the documented idempotency window returns the original receipt. Reuse with different content is a conflict. Outside that window the caller's expected cursor still prevents accidental reapplication of an old transaction.

Changes since a cursor start at its next revision. Return an empty sequence at the head. A stale epoch, different scene, future revision or evicted interval returns resnapshot_required with the current cursor. A reset publishes an empty snapshot in the new epoch and invalidates old cursors. Publish revision-ordered change data to a bounded history; run all serialization, rendering and notifications after releasing the writer lock. Test boundary cases at capacity, on the last retained cursor, after eviction and after reset.
