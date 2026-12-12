# EvidenceScene API Reference

Generated from the installed package by `tools/build_api_reference.py`. SDK `0.14.0` · protocol `es.service.v2` · spec schema `1`.

This page is rendered from the [machine-readable API spec](api-spec.json), extracted from the same release artifact. Do not edit either by hand; `tests/test_api_reference.py` fails when they drift from the SDK.

## Wire compatibility

- protocol version: `es.service.v2`
- negotiation: `fail_closed`

An absent or mismatched X-EvidenceScene-Protocol header is a mismatch, not a pass; LocalTransport verifies health()['protocol_version'] at construction. A change of physical meaning requires explicit version or capability negotiation even when a signature stays the same.

## Closed vocabularies

| Vocabulary | Values |
|---|---|
| `ARTICULATION_KINDS` | `auto`, `prismatic`, `revolute` |
| `BOUND_BLOCKING_BODIES` | `payload`, `tool` |
| `BOUND_BLOCKING_SURFACES` | `attributed_measured_surface`, `contested_measured_surface`, `support_plane`, `unattributed_measured_surface` |
| `CLEARANCE_DECISIONS` | `blocked`, `clear`, `unknown` |
| `CLEARANCE_UNKNOWN_CAUSES` | `depth_dropout`, `foreground_occlusion`, `invalid_contact_candidate_binding`, `missing_sibling_robot_geometry`, `no_observation`, `out_of_camera_fov`, `robot_self_occlusion`, `robot_state_unsynchronized`, `stale_contact_candidate_cursor`, `unproven_continuous_clearance`, `unverified_payload` |
| `CONTACT_MODES` | `antipodal`, `auto`, `handle_wrap`, `normal_press`, `planar_push`, `rim_pinch` |
| `ENTITY_FOV_STATUSES` | `in_fov`, `masked`, `occluded`, `out_of_fov`, `unknown` |
| `ENTITY_LIFECYCLE_STATES` | `held_by_effector`, `in_fov_verified`, `missing_after_revisit`, `post_release_settling`, `relocated_verified`, `remembered_out_of_fov`, `unknown` |
| `HELD_OBB_FRAMES` | `tool`, `world` |
| `INGEST_MODES` | `full`, `track` |
| `OBSERVATION_KINDS` | `frame`, `robot_state` |
| `PARTIAL_REASONS` | `attribution_unresolved`, `candidate_may_be_occluded`, `domain_not_fully_observed`, `evidence_stale`, `registered_records_only` |
| `SCENE_IF_EXISTS` | `attach`, `error` |
| `UNKNOWN_POLICIES` | `allow_unknown_with_ratio`, `conservative` |

## Errors

| Error | Base |
|---|---|
| `InvalidRequestError` | `SceneStateError` |
| `RevisionConflict` | `SceneStateError` |
| `SceneAlreadyExistsError` | `SceneStateError` |
| `SceneCapacityError` | `SceneStateError` |
| `SceneNotFoundError` | `SceneStateError` |
| `SceneStateError` | `ValueError` |
| `ServiceTransportError` | `RuntimeError` |

## Union variants

| Union | Variants |
|---|---|
| `ClearanceQuery` | `SweptPathQuery`, `CorridorQuery`, `ToolTipQuery`, `WholeArmTrajectoryQuery`, `ContactCandidateBinding` |
| `EntityUpdateSpec` | `HoldEntity`, `ReleaseEntity`, `RelocateEntity`, `LifecycleUpdate` |
| `FixtureSpec` | `PrismaticFixtureSpec`, `RevoluteFixtureSpec`, `ReanchorFixtureSpec` |
| `MatchReceipt` | `CompleteMatches`, `PartialMatches` |
| `Observation` | `FrameObservation`, `RobotObservation` |
| `PrecisionQuery` | `ForegroundQuery`, `PrecisionFeatureQuery`, `MatingAlignmentQuery` |
| `RegionMemorySpec` | `RegionMergeParams`, `RegionClearParams` |
| `VerificationCheck` | `ContactCheck`, `RelocationCheck`, `StabilityCheck`, `ContainmentCheck`, `GraspRetentionCheck`, `SeparationCheck`, `LiftEvacuationCheck`, `SurfaceContinuityCheck` |

The API spec includes JSON Schema for the serialized results of `Snapshot.evaluate` and
`Snapshot.find` under `snapshot_result_schemas`. The find schema distinguishes the
`complete` and `partial` variants by their `kind` field.

## Predicate roles

Use these roles to construct closed claims for `Snapshot.evaluate` and single-projection patterns for `Snapshot.find`.

| Predicate | Role | Type | Allowed projection | Result type |
|---|---|---|---|---|
| `AssignedName` | `entity` | `EntityRef` | `—` | `—` |
| `AssignedName` | `value` | `str \| Projection` | `NAME` | `str` |
| `Category` | `entity` | `EntityRef \| Projection` | `ENTITY` | `EntityRef` |
| `Category` | `value` | `str \| Projection` | `CATEGORY` | `str` |
| `Holds` | `effector` | `EffectorRef` | `—` | `—` |
| `Holds` | `entity` | `EntityRef \| Projection` | `ENTITY` | `EntityRef` |
| `Inside` | `entity` | `EntityRef \| Projection` | `ENTITY` | `EntityRef` |
| `Inside` | `region` | `RegionRef \| Projection` | `REGION` | `RegionRef` |
| `Present` | `entity` | `EntityRef \| Projection` | `ENTITY` | `EntityRef` |
| `Retained` | `effector` | `EffectorRef` | `—` | `—` |
| `Retained` | `entity` | `EntityRef` | `—` | `—` |
| `Retained` | `since` | `SceneCursor` | `—` | `—` |

## Planes

### `client` — `SceneClient`

- `close() -> None`  _method_
- `connect(url: str, *, timeout_s: float = 30.0, use_shm: bool | None = None) -> SceneClient`  _classmethod_

  Connect to a running EvidenceScene daemon via ``http://host:port`` or ``unix:///path.sock``.

- `get_scene(scene_id: str) -> SceneHandle`  _method_
- `health() -> ServiceHealth`  _method_

  Typed service liveness probe (connection-level, so not a scene Receipt).

- `in_process(service: LocalServiceDispatch) -> SceneClient`  _classmethod_

  Attach directly to an in-process ``SceneService`` with zero-copy RGB-D ingestion.

- `is_local: bool`  _property_
- `list_scenes() -> list[SceneInfo]`  _method_
- `open_scene(scene_id: str | None = None, params: SceneOpenParams | None = None) -> SceneHandle`  _method_

  Open (or attach to) a scene and return its handle.

  Construction options live in the closed :class:`SceneOpenParams` spec; this used
  to be a 10-parameter flat keyword-only signature.

- `scene(scene_id: str) -> SceneHandle`  _method_

  Return a lazy handle bound to ``scene_id`` without a round-trip.


### `handle` — `SceneHandle`

- `close() -> WriteReceipt`  _method_
- `cursor: SceneCursor`  _property_
- `info() -> SceneInfo`  _method_
- `pin_cursor(cursor: SceneCursor | Mapping[str, Any], *, label: str | None = None) -> WriteReceipt`  _method_

  Pin a retained milestone cursor against snapshot, RGB-D, and clearance-field eviction.

- `pinned_cursors() -> PinnedCursorsReceipt`  _method_

  List currently pinned milestone cursors for this scene.

- `reset(*, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, reason: str = 'explicit_reset', epoch_transform_4x4: Sequence[Sequence[float]] | None = None, preserve_fixtures: bool | None = None) -> WriteReceipt`  _method_
- `scene_id: str`  _property_
- `unpin_cursor(cursor: SceneCursor | Mapping[str, Any]) -> WriteReceipt`  _method_

  Release a previously pinned milestone cursor.


### `queries` — `SceneQueries`

- `align_vo_frame(frame: Any, *, dynamic_entities: Mapping[str, Any] | None = None, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> VoAlignmentReceipt`  _method_

  Run read-only Schur-gated RGB-D visual odometry alignment for a single calibrated frame.

- `changes(before_cursor: SceneCursor | Mapping[str, Any] | None = None, after_cursor: SceneCursor | Mapping[str, Any] | None = None, *, entity_ids: Sequence[str] | None = None, roi: RoiChangeQuery | None = None, translation_threshold_m: float = 0.012, rotation_threshold_deg: float = 8.0, lift_threshold_m: float = 0.015) -> ChangeReceipt`  _method_

  Unified pre/post scene diff combining 3D entity deltas and/or local 3D ROI micro-change.

- `check_clearance(query: Sequence[Any] | ClearanceQuery, *, robot_id: str = 'default', effector_id: str = 'default', at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> ClearanceReceipt`  _method_

  Unified tri-state 3D clearance query (bare ``waypoints`` | ``SweptPathQuery`` | ``ContactCandidateBinding`` | ``CorridorQuery`` | ``ToolTipQuery`` | ``WholeArmTrajectoryQuery``).

- `entities(*, entity_id: str | None = None, states: Sequence[str] | None = None, include_projected_bboxes: bool = True, include_lifecycles: bool = True, include_tracks: bool = True, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> EntitiesReceipt`  _method_

  Unified entity readout returning 3D states, lifecycle records, and 4D tracks.

- `measure_precision(query: PrecisionQuery, *, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> PrecisionReceipt`  _method_

  Millimeter-scale metrology (``ForegroundQuery | PrecisionFeatureQuery | MatingAlignmentQuery``).

- `observe_roi(camera_id: str, *, bbox_px: Sequence[float] | None = None, zoom: float = 1.0, include_rgb_crop: bool = False, reference_rgb_patch: Any | None = None, reference_lab: Sequence[float] | None = None, read_symbols: bool = False, max_keypoints: int = 12, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> RoiObservationReceipt`  _method_

  Cursor-pinned read-only calibrated ROI inspection returning crop intrinsics, depth quantiles, appearance, keypoints, and entities.

- `propose_contacts(entity_id: str, params: ContactProposalParams | None = None, *, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> ContactProposalsReceipt`  _method_

  Synthesize ranked Top-K 6-DoF geometric contact proposals using registered MVCC robot geometry.

  A ready receipt contains candidates with measured target contacts and a clear
  pregrasp-to-grasp sweep at the receipt cursor. Replay a candidate with its ID,
  cursor and queried effector. The suggested opening is the opening checked.
  An unknown receipt identifies missing evidence and may include unverified poses.

- `propose_drop_slots(region_id: str, *, item: str | tuple[float, float] | None = None, spec: DropSlotQueryParams | None = None, robot_id: str = 'default', effector_id: str = 'default', at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> DropSlotsReceipt`  _method_

  Query ranked collision-free drop slots (auto-resolves held item & robot reach when registered).

- `query_articulation(fixture_id: str, params: ArticulationQueryParams | None = None, *, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> ArticulationReceipt`  _method_

  Read-only articulation query (revolute or prismatic) from registered baselines or stateless 3D state.

  Parameters live in the closed :class:`ArticulationQueryParams` spec; this used to be
  a 13-parameter flat keyword-only signature with six bare numeric thresholds.

- `query_pixels(queries: Sequence[PixelQueryItem | Mapping[str, Any]] = (), *, mode: str = 'depth', frames: Sequence[Any] = (), mask_hints: Sequence[Any] = (), plane_z_m: float | None = None, region_id: str | None = None, entity_id: str | None = None, dedup_radius_m: float = 0.045, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> PixelsReceipt`  _method_

  Backproject calibrated 2D pixels ``(camera_id, u, v, patch_radius_px)`` to 3D world coords & surface normals.

- `snapshot(*, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> SnapshotReceipt`  _method_

  Read the full cursor-pinned MVCC scene snapshot (entities, lifecycles, surfaces, robot_specs/states).

- `verify(check: VerificationCheck, *, robot_id: str = 'default', effector_id: str = 'default', mask_bool_hw: Any | None = None, mask_hints: Sequence[Any] = (), at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> VerificationReceipt`  _method_

  Unified typed post-action physical verification across all 8 ``VerificationCheck`` specs.


### `scene` — `Scene`

- `configure(spec: RobotSpec | ReceptacleSpec | FixtureSpec, *, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> WriteReceipt | ReceptacleReceipt`  _method_

  Declare robot, receptacle or fixture geometry.

- `cursor: SceneCursor`  _property_
- `destroy() -> WriteReceipt`  _method_
- `observe(observations: Sequence[Observation | Mapping[str, Any]], *, mode: str = 'full', expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> ObservationReceipt`  _method_

  Publish a nonempty batch of typed observations as one atomic input.

- `pin(cursor: SceneCursor | Mapping[str, Any], *, label: str | None = None) -> WriteReceipt`  _method_
- `pinned_cursors() -> PinnedCursorsReceipt`  _method_
- `reset(spec: SceneResetParams | None = None, *, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, reason: str = 'explicit_reset') -> WriteReceipt`  _method_
- `scene_id: str`  _property_
- `snapshot(cursor: SceneCursor | Mapping[str, Any] | None = None) -> Snapshot`  _method_

  Read the cursor-pinned snapshot: the receipt, and the handle that answers evaluate/find.

- `unpin(cursor: SceneCursor | Mapping[str, Any]) -> WriteReceipt`  _method_

### `snapshot` — `Snapshot`

- `check_clearance(motion: Sequence[Any] | ClearanceQuery, *, robot_id: str = 'default', effector_id: str = 'default') -> ClearanceReceipt`  _method_

  Check a supplied motion at this revision.

- `evaluate(claim: Claim) -> ClaimReceipt`  _method_

  Evaluate a closed proposition about this world.

  Returns a :class:`ClaimReceipt` whose ``status`` is ``supported``, ``refuted`` or
  ``unknown``. ``unknown`` is never a pass: branch on ``is_supported`` /
  ``is_refuted`` / ``is_unknown`` rather than on a string comparison.

- `find(pattern: Pattern) -> MatchReceipt`  _method_

  Enumerate the supported values for one open role of ``pattern``.

  Returns the tagged union :class:`CompleteMatches` | :class:`PartialMatches`. A
  partial result permits additional or unidentified members; it never silently
  narrows the requested domain to the visible region.

- `from_dict(payload: Mapping[str, Any], *, default_scene_id: str = '') -> SnapshotReceipt`  _classmethod_
- `propose_contacts(entity_id: str, spec: ContactProposalParams | None = None) -> ContactProposalsReceipt`  _method_

  Rank contacts using the geometry and evidence at this revision.

- `propose_placements(region_id: str, spec: DropSlotQueryParams | None = None, *, item: str | tuple[float, float] | None = None, robot_id: str = 'default', effector_id: str = 'default') -> DropSlotsReceipt`  _method_

  Rank placements for an entity or footprint at this revision.

- `scene_id: str`  _property_

  The scene this snapshot belongs to.

- `to_dict() -> dict[str, Any]`  _method_

### `viewer` — `SceneViewer`

- `project_active_entities(camera_obs_or_id: Any, *, include_affordances: bool = True, query_points_xyz_m: Mapping[str, Sequence[float]] | None = None, surface_tol_m: float = 0.025, free_margin_m: float = 0.018, occluder_margin_m: float = 0.015, patch_radius_px: int = 2, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> ViewerReceipt`  _method_
- `surface_target_view(entity_id: str, *, include_voxel_components: bool = False, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> ViewerReceipt`  _method_

  Read the entity surface in the scene frame at a retained cursor.

  With include_voxel_components, data.voxel_components partitions the attributed
  occupancy into 26-connected sets. Each component_id is a relation endpoint scoped
  to the returned cursor. relation_edges link each component to its indexed entity
  through voxel_component_of. cells_ijk are integer scene grid coordinates, with each
  cell spanning [ijk, ijk + 1) times voxel_size_m. Missing evidence yields unknown.

- `surfels(*, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> ViewerReceipt`  _method_
- `views_metadata(*, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None) -> ViewerReceipt`  _method_

  Public read-only camera/supporting-observation/reference-pose metadata for ``at_cursor``.


### `watcher` — `SceneWatcher`

- `changes_since(cursor: SceneCursor | Mapping[str, Any]) -> ChangeEventBatch`  _method_
- `wait_for_changes(cursor: SceneCursor | Mapping[str, Any], *, timeout_s: float | None = 5.0) -> ChangeEventBatch`  _method_
- `watch(from_cursor: SceneCursor | Mapping[str, Any] | None = None, *, timeout_s: float | None = None, poll_interval_s: float = 0.5, stop_event: Any = None) -> Iterator[ChangeEventBatch]`  _method_

### `writer` — `SceneWriter`

- `bind_entity(entity_id: str, camera_id: str, pixel_uv: Sequence[int], *, station_xyyaw: Sequence[float] | None = None, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> WriteReceipt`  _method_

  Bind a persistent semantic entity ID to a calibrated 2D pixel observation.

- `ingest_frames(frames: Sequence[Any], *, config: IngestConfig | None = None, robot_state: RobotState | None = None, plane_hint: Any = None, roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None, entity_hints: Sequence[Any] = (), mask_hints: Sequence[Any] = (), expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> IngestReceipt`  _method_

  Ingest calibrated RGB-D frames (with optional atomic frame-synced ``robot_state``).

- `select_surface_target(entity_id: str, *, point_index: int | None = None, target_xyz_m: Sequence[float] | None = None, reviewer_id: str = 'operator', reason: str = 'operator_selection', expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> WriteReceipt`  _method_

  Commit an operator-reviewed measured surface vertex on ``entity_id``.

- `track_step(frames: Sequence[Any], *, config: TrackConfig | None = None, robot_state: RobotState | None = None, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> TrackReceipt`  _method_

  Run full or sub-step (``TrackConfig(fast=True)``) 4D tracking (with optional frame-synced ``robot_state``).

- `update_entity(entity_id: str, state: EntityUpdateSpec, *, before_cursor: SceneCursor | Mapping[str, Any] | None = None, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> WriteReceipt`  _method_

  Apply a typed entity state transition (``HoldEntity | ReleaseEntity | RelocateEntity | LifecycleUpdate``).

- `update_region_memory(params: RegionMemorySpec, frames: Sequence[Any] = (), *, robot_state: RobotState | None = None, mask_hints: Sequence[Any] = (), expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> WriteReceipt`  _method_

  Merge close-up frames into (``RegionMergeParams``) or clear (``RegionClearParams``) persistent region memory.

- `update_robot(state: RobotState, *, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> WriteReceipt`  _method_

  Commit high-rate dynamic robot kinematics and atomically sync held-entity lifecycles.

- `upsert_fixture(spec: FixtureSpec, *, at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> WriteReceipt`  _method_

  Register or re-anchor an articulated fixture (``PrismaticFixtureSpec | RevoluteFixtureSpec | ReanchorFixtureSpec``).

- `upsert_receptacle(spec: ReceptacleSpec, *, mask_bool_hw: Any | None = None, mask_hints: Sequence[Any] = (), at_cursor: SceneCursor | Mapping[str, Any] | None = None, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> ReceptacleReceipt`  _method_

  Register or update a persistent 3D container/surface receptacle from a declarative spec.

- `upsert_robot(spec: RobotSpec, *, expected_cursor: SceneCursor | Mapping[str, Any] | None = None, transaction_id: str | None = None) -> WriteReceipt`  _method_

  Register or update static geometric robot morphology in ``SceneStore``.


## Specs

### `ArticulationQueryParams`

Layer-0 spec for ``SceneQueries.query_articulation``.

``query_articulation`` used to take 13 flat keyword-only parameters, six of them bare
numeric thresholds. Cursor arguments ``at_cursor`` / ``expected_cursor`` stay on the
method (MVCC envelope); ``before_cursor`` is a domain cursor -- the prior observation
the articulation is measured against -- so it belongs here.

| Field | Type | Required |
|---|---|---|
| `kind` | `str` | no |
| `hinge_xyz_m` | `tuple[float, float, float] \| None` | no |
| `axis_xyz` | `tuple[float, float, float] \| None` | no |
| `before_cursor` | `Any` | no |
| `closed_threshold_rad` | `float` | no |
| `open_threshold_rad` | `float` | no |
| `max_opening_angle_rad` | `float` | no |
| `closed_threshold_m` | `float` | no |
| `open_threshold_m` | `float` | no |
| `max_travel_m` | `float` | no |
| `camera_ids` | `tuple[str, ...] \| None` | no |
| `robot_id` | `str` | no |

### `AssignedName`

`entity` has operator-assigned name `value`. Distinct from observed text.

| Field | Type | Required |
|---|---|---|
| `entity` | `EntityRef` | yes |
| `value` | `str \| Projection` | yes |

### `Category`

`entity` has estimated category `value`. Either role may be open.

| Field | Type | Required |
|---|---|---|
| `entity` | `EntityRef \| Projection` | yes |
| `value` | `str \| Projection` | yes |

### `CompleteMatches`

The matches exhaust the requested domain.

A complete search refutes membership for an in-domain value it omits.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `scope` | `QueryScope` | yes |
| `matches` | `tuple[T, ...]` | no |
| `evidence` | `tuple[Mapping[str, Any], ...]` | no |
| `complete` | `bool` | no |

### `ContactCandidateBinding`

Binds a terminal clearance segment to one certified affordance candidate & cursor.

Only measured voxels in the candidate's certified contact patch may be
excluded on the terminal approach. Use the proposal cursor and effector to
replay its pregrasp and grasp poses with the certified jaw and tool geometry.

| Field | Type | Required |
|---|---|---|
| `candidate_id` | `str` | yes |
| `cursor` | `SceneCursor` | yes |
| `entity_id` | `str \| None` | no |

### `ContactCheck`

Cross-modal verification of a proprioceptive/FT contact receipt against measured 3D geometry.

``expect_contact`` states which physical outcome the caller is verifying. Without it
``passed`` would be ill-defined: ``expected_surface_contact`` (contact corroborated)
and ``consistent_free_motion`` (no contact occurred) are opposite physical results,
so collapsing both into ``passed=True`` hides the distinction from the consumer.
Every ``unobserved_*`` verdict stays ``passed=False`` regardless of the expectation.

| Field | Type | Required |
|---|---|---|
| `contact` | `Any` | yes |
| `surface_tol_m` | `float` | no |
| `free_margin_m` | `float` | no |
| `expect_contact` | `bool` | no |

### `ContactProposalParams`

Layer-0 spec for ``SceneQueries.propose_contacts``.

``propose_contacts`` used to take 22 flat keyword-only parameters -- the only Plane-2
method that did not use a spec object, while ``check_clearance`` / ``verify`` /
``measure_precision`` all take closed frozen dataclass unions. Cursor arguments stay
on the method: they are the MVCC envelope, not proposal parameters.

| Field | Type | Required |
|---|---|---|
| `contact_mode` | `str` | no |
| `keep_upright` | `bool` | no |
| `max_tilt_rad` | `float \| None` | no |
| `max_candidates` | `int` | no |
| `robot_id` | `str` | no |
| `effector_id` | `str` | no |
| `gripper_override` | `Any` | no |
| `reach_override` | `Any` | no |
| `include_grasp_geometry` | `bool` | no |
| `seed_world_xyz_m` | `tuple[float, float, float] \| None` | no |
| `push_target_xy_m` | `tuple[float, float] \| None` | no |
| `entity_obb` | `Any` | no |
| `support_plane_z_m` | `float \| None` | no |
| `avoid_parts` | `tuple[str, ...]` | no |
| `part_regions_3d` | `Mapping[str, Any] \| None` | no |
| `external_part_scores` | `Mapping[str, Any] \| None` | no |
| `prior_label_or_spec_id` | `str \| None` | no |
| `prior_spec` | `Mapping[str, Any] \| None` | no |
| `entity_mask_by_camera` | `Mapping[str, Any] \| None` | no |
| `mask_hints` | `tuple[Any, ...]` | no |

### `ContainmentCheck`

Verify whether ``entity_id`` is geometrically contained inside ``region_id``.

| Field | Type | Required |
|---|---|---|
| `entity_id` | `str` | yes |
| `region_id` | `str` | yes |
| `compare_against_cursor` | `Any` | no |
| `require_post_baseline` | `bool` | no |
| `supersedes_revision` | `int \| None` | no |
| `decision_ns` | `int \| None` | no |
| `decision_clock_id` | `str \| None` | no |
| `maximum_age_ns` | `int \| None` | no |

### `CorridorQuery`

Linear 3D approach corridor clearance from ``start_xyz_m`` to ``target_xyz_m``.

| Field | Type | Required |
|---|---|---|
| `start_xyz_m` | `tuple[float, float, float]` | yes |
| `target_xyz_m` | `tuple[float, float, float]` | yes |
| `corridor_radius_m` | `float` | no |
| `step_m` | `float` | no |
| `safety_margin_m` | `float` | no |
| `held_entity_ids` | `tuple[str, ...]` | no |
| `exclude_entity_ids` | `tuple[str, ...]` | no |
| `held_obb` | `Any` | no |
| `held_exclusion_radius_m` | `float \| None` | no |
| `auto_exclude_held_lifecycle` | `bool` | no |
| `decision_ns` | `int \| None` | no |
| `decision_clock_id` | `str \| None` | no |
| `maximum_age_ns` | `int \| None` | no |
| `max_robot_camera_skew_ns` | `int` | no |

### `DropSlotQueryParams`

Declarative request contract for ``SceneQueries.propose_drop_slots`` (incl. directional/region free space).

| Field | Type | Required |
|---|---|---|
| `region_id` | `str \| None` | no |
| `item_footprint_xy_m` | `tuple[float, float] \| None` | no |
| `item_entity_id` | `str \| None` | no |
| `item_yaw_rad` | `float \| None` | no |
| `max_slots` | `int` | no |
| `min_wall_margin_m` | `float` | no |
| `min_clearance_m` | `float` | no |
| `allow_stable_stacking` | `bool` | no |
| `max_stack_height_m` | `float \| None` | no |
| `packing_mode` | `str` | no |
| `allow_tight_fallback` | `bool` | no |
| `reachable_xy_bounds_m` | `tuple[float, float, float, float] \| None` | no |
| `reachable_circles_xy_m` | `tuple[dict[str, Any], ...] \| None` | no |
| `direction` | `str \| None` | no |
| `include_free_space` | `bool` | no |
| `observer_camera_id` | `str \| None` | no |
| `require_post_baseline` | `bool` | no |

### `EffectorRef`

A robot effector. Distinct from an entity reference and from a display name.

| Field | Type | Required |
|---|---|---|
| `robot_id` | `str` | yes |
| `effector_id` | `str` | yes |

### `EffectorSpec`

Static geometric profile for one end-effector on a ``RobotSpec``.

| Field | Type | Required |
|---|---|---|
| `tool_capsules_local` | `tuple[Any, ...]` | no |
| `max_jaw_width_m` | `float \| None` | no |
| `open_jaw_span_m` | `float \| None` | no |
| `finger_thickness_m` | `float` | no |
| `finger_pad_length_m` | `float` | no |
| `min_grasp_depth_m` | `float` | no |
| `wrist_to_tcp_m` | `float` | no |
| `r_vertical_max_m` | `float \| None` | no |
| `preferred_reach_range_m` | `tuple[float, float] \| None` | no |
| `max_approach_tilt_rad` | `float` | no |
| `reachable_radius_m` | `float \| None` | no |
| `min_reach_radius_m` | `float \| None` | no |
| `reachable_xy_bounds_local_m` | `tuple[float, float, float, float] \| None` | no |
| `jaw_pad_calibration` | `ParallelJawPadCalibration \| None` | no |

### `EffectorState`

Dynamic world-frame state of one robot end-effector pinned at a ``SceneCursor``.

Partial-update semantics (RFC 7396 merge-patch):
  - ``pose_se3=None`` / ``jaw_width_m=None`` preserve previously stored values.
  - ``pose_observed=False`` keeps a derived pose available for geometry while
    excluding it from measured effector-motion evidence.
  - ``held_entity_id=UNSET`` (default) preserves the previously stored held binding so
    high-rate pose streaming ``EffectorState(pose_se3=T)`` never silently releases a held item.
  - ``held_entity_id=None`` explicitly releases any currently held entity.
  - ``held_entity_id="<id>"`` atomically binds ``<id>`` as held by this effector.

| Field | Type | Required |
|---|---|---|
| `pose_se3` | `tuple[tuple[float, float, float, float], ...] \| None` | no |
| `jaw_width_m` | `float \| None` | no |
| `held_entity_id` | `str \| None \| _UnsetType` | no |
| `link_capsules_world` | `tuple[Mapping[str, Any], ...] \| None` | no |
| `pose_observed` | `bool` | no |
| `pad_contact_loads_n` | `tuple[float, float] \| None` | no |

### `EntityRef`

An instance within one scene and epoch.

Equality includes all three fields, so a reference from another scene or a previous
epoch never compares equal to a current one.

| Field | Type | Required |
|---|---|---|
| `scene_id` | `str` | yes |
| `epoch` | `int` | yes |
| `entity_id` | `str` | yes |

### `Exists`

Binds the single open role of `pattern`, producing a closed claim.

| Field | Type | Required |
|---|---|---|
| `pattern` | `Holds \| Inside \| Category \| AssignedName \| Present` | yes |

### `ForegroundQuery`

Bimodal millimeter-scale foreground isolation inside a local 3D ROI.

| Field | Type | Required |
|---|---|---|
| `roi_center_xyz_m` | `tuple[float, float, float]` | yes |
| `radius_m` | `float` | yes |
| `camera_ids` | `tuple[str, ...] \| None` | no |
| `min_separation_m` | `float` | no |
| `min_foreground_pixels` | `int` | no |
| `occluder_margin_m` | `float` | no |

### `FrameObservation`

One calibrated camera exposure in a batch.

| Field | Type | Required |
|---|---|---|
| `frame` | `WireFrame` | yes |
| `source_id` | `str` | no |
| `clock_id` | `str` | no |
| `observation_ns` | `int \| None` | no |

### `GraspRetentionCheck`

Inspect measured surfaces around the effector.

Two evidence levels, selected by ``require_observed_comotion``:

* ``False`` (default) -- retention is the logical inverse of
  :meth:`assess_entity_separation` over its probe-based free-space evidence, so
  ``"unknown"``/``"unavailable"`` propagate unchanged and no positive verdict is
  reachable without measured probes. It does **not** establish that the effector
  actually moved while holding the entity.
* ``True`` -- additionally requires independent RGB-D patch correspondence across
  ``compare_against_cursor`` and synchronized effector poses at both observations.
  A stationary effector, an untextured surface or ambiguous matches yield
  ``unknown``. Supply ``compare_against_cursor`` and an effector ID in this mode.

| Field | Type | Required |
|---|---|---|
| `entity_id` | `str` | yes |
| `reference_id` | `str \| None` | no |
| `reference_pose_xyz_m` | `tuple[float, float, float] \| None` | no |
| `region_id` | `str \| None` | no |
| `compare_against_cursor` | `Any` | no |
| `decision_ns` | `int \| None` | no |
| `decision_clock_id` | `str \| None` | no |
| `maximum_age_ns` | `int \| None` | no |
| `require_observed_comotion` | `bool` | no |

### `GripperSpec`

Pure static physical end-effector geometry (per-query overrides or effector profile).

| Field | Type | Required |
|---|---|---|
| `max_jaw_width_m` | `float \| None` | no |
| `open_jaw_span_m` | `float \| None` | no |
| `finger_thickness_m` | `float` | no |
| `finger_pad_length_m` | `float` | no |
| `min_grasp_depth_m` | `float` | no |
| `wrist_to_tcp_m` | `float` | no |
| `tool_capsules_local` | `tuple[Any, ...]` | no |

### `HoldEntity`

Bind an entity as held by a robot effector (syncs RobotState + entity_lifecycles).

| Field | Type | Required |
|---|---|---|
| `robot_id` | `str` | no |
| `effector_id` | `str` | no |
| `effector_pose_se3` | `tuple[tuple[float, float, float, float], ...] \| None` | no |

### `Holds`

`effector` holds `entity`. The entity role may be open (`ENTITY`).

| Field | Type | Required |
|---|---|---|
| `effector` | `EffectorRef` | yes |
| `entity` | `EntityRef \| Projection` | yes |

### `IngestConfig`

Caller-meaningful volumetric pipeline, timing, and MVCC options for ``SceneWriter.ingest_frames``.

| Field | Type | Required |
|---|---|---|
| `clock_id` | `str \| None` | no |
| `observation_ns` | `int \| None` | no |
| `evidence_source` | `str` | no |
| `observation_tag` | `str \| None` | no |
| `stride` | `int` | no |
| `enable_entity_graph` | `bool` | no |
| `enable_clearance_field` | `bool` | no |
| `enable_tracking` | `bool` | no |
| `detect_intruders` | `bool` | no |
| `tracking_entity_ids` | `tuple[str, ...] \| None` | no |
| `entity_graph_mode` | `str` | no |
| `far_plane_is_free_space` | `bool \| None` | no |
| `drop_stale_observation` | `bool` | no |
| `invalidate_free_history` | `bool` | no |

### `Inside`

`entity` is inside `region`. The entity role may be open.

| Field | Type | Required |
|---|---|---|
| `entity` | `EntityRef \| Projection` | yes |
| `region` | `RegionRef \| Projection` | yes |

### `LifecycleUpdate`

Explicit entity lifecycle publication.

``state`` and ``fov_status`` default to ``"unknown"``. They must never default to a
verified value: ``in_fov_verified`` / ``relocated_verified`` are engine-derived
conclusions, and the runtime corroborates them against retained calibrated views
before accepting the write. A caller that cannot supply such evidence publishes a
non-verified state.

| Field | Type | Required |
|---|---|---|
| `world_xyz_m` | `tuple[float, float, float] \| None` | no |
| `state` | `str` | no |
| `fov_status` | `str` | no |
| `observing_camera_id` | `str \| None` | no |
| `effector_id` | `str \| None` | no |
| `station_xyyaw` | `tuple[float, float, float] \| None` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any] \| None` | no |
| `cause` | `str` | no |

### `LiftEvacuationCheck`

Verify whether a prior support/pick site was positively evacuated between two cursors.

| Field | Type | Required |
|---|---|---|
| `reference_point_xyz_m` | `tuple[float, float, float]` | yes |
| `before_cursor` | `Any` | no |
| `after_cursor` | `Any` | no |
| `camera_ids` | `tuple[str, ...] \| None` | no |
| `fixed_camera_roles` | `tuple[str, ...]` | no |
| `wrist_camera_id` | `str \| None` | no |
| `tool_center_after_xyz_m` | `tuple[float, float, float] \| None` | no |
| `patch_radius_px` | `int` | no |
| `evacuation_threshold_m` | `float` | no |
| `stay_tolerance_m` | `float` | no |
| `occlusion_threshold_m` | `float` | no |
| `min_valid_fraction` | `float` | no |

### `MatingAlignmentQuery`

Measure coaxial/insertion alignment between a male feature/pose and a female feature/ROI.

| Field | Type | Required |
|---|---|---|
| `male_pose_or_feature` | `Any` | yes |
| `female_feature_or_roi` | `Any` | yes |
| `max_radial_error_m` | `float` | no |
| `max_tilt_deg` | `float` | no |
| `target_insertion_depth_m` | `float \| None` | no |
| `depth_tolerance_m` | `float` | no |
| `contact_receipt` | `Any` | no |
| `female_expected_kind` | `str` | no |
| `occluder_margin_m` | `float` | no |
| `stationary_anchor_shift_tol_m` | `float` | no |

### `ParallelJawPadCalibration`

Calibrated opposing inner jaw-pad contact surfaces in TCP frame (opening along TCP +X).

Matches ``EffectorState.jaw_axis_world`` (TCP +X). For synchronized aperture ``w = jaw_width_m``,
the two opposing inner contact pad faces lie on ``x_local = ±(0.5 * aperture_scale * w + aperture_offset_m)``,
spanning ``y_local in [y_center_local_m ± 0.5 * pad_width_y_m]`` and
``z_local in [z_center_local_m ± 0.5 * pad_length_z_m]``, with outward finger backing thickness
``finger_thickness_m`` and calibrated pad-to-surface spatial error bound ``contact_tol_m``.

| Field | Type | Required |
|---|---|---|
| `pad_width_y_m` | `float` | yes |
| `pad_length_z_m` | `float` | yes |
| `finger_thickness_m` | `float` | no |
| `y_center_local_m` | `float` | no |
| `z_center_local_m` | `float` | no |
| `aperture_scale` | `float` | no |
| `aperture_offset_m` | `float` | no |
| `contact_tol_m` | `float` | no |
| `min_bilateral_pad_load_n` | `float` | no |

### `PartialMatches`

Additional or unidentified members may exist.

A partial search alone cannot establish that an omitted value is absent, so it never
refutes membership. ``partial_reason`` is machine-readable.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `scope` | `QueryScope` | yes |
| `partial_reason` | `str` | yes |
| `known_matches` | `tuple[T, ...]` | no |
| `evidence` | `tuple[Mapping[str, Any], ...]` | no |
| `complete` | `bool` | no |

### `PixelQueryItem`

Single calibrated 2D pixel backprojection query item.

| Field | Type | Required |
|---|---|---|
| `camera_id` | `str` | yes |
| `u` | `float` | yes |
| `v` | `float` | yes |
| `patch_radius_px` | `int` | no |

### `PrecisionFeatureQuery`

Measure a thin 3D geometric primitive (rod, rim, bore hole, slot, planar ledge).

| Field | Type | Required |
|---|---|---|
| `roi_center_xyz_m` | `tuple[float, float, float]` | yes |
| `radius_m` | `float` | yes |
| `expected_kind` | `str \| None` | no |
| `camera_ids` | `tuple[str, ...] \| None` | no |
| `min_separation_m` | `float` | no |

### `Present`

Which entities are present. The entity role is open.

| Field | Type | Required |
|---|---|---|
| `entity` | `EntityRef \| Projection` | no |

### `PrismaticFixtureSpec`

Register a 1-DoF prismatic (sliding drawer/panel) articulated fixture.

| Field | Type | Required |
|---|---|---|
| `fixture_id` | `str` | yes |
| `camera_id` | `str` | yes |
| `pixel_uv` | `tuple[int, int]` | yes |
| `pull_normal_xy` | `tuple[float, float]` | yes |
| `baseline_state` | `str` | no |

### `Projection`

A typed open role. One per supported projection, so a pattern names its own type.

| Field | Type | Required |
|---|---|---|
| `name` | `str` | yes |
| `value_type` | `str` | yes |

### `QueryScope`

What a find/evaluate answer covers.

A receipt must state the predicate, the bound roles and the searched domain, because a
verdict is only meaningful relative to what was asked. An empty scope would make
"complete" unverifiable.

| Field | Type | Required |
|---|---|---|
| `predicate` | `str` | yes |
| `bound_roles` | `Mapping[str, Any]` | no |
| `open_role` | `str \| None` | no |
| `open_role_type` | `str \| None` | no |
| `search_domain` | `str` | no |

### `ReachCapabilitySpec`

Coarse reach bounds used for soft candidate ranking and drop-slot reach filtering.

| Field | Type | Required |
|---|---|---|
| `base_xy_m` | `tuple[float, float] \| None` | no |
| `r_vertical_max_m` | `float \| None` | no |
| `preferred_reach_range_m` | `tuple[float, float] \| None` | no |
| `max_approach_tilt_rad` | `float` | no |
| `open_jaw_span_m` | `float \| None` | no |
| `finger_pad_length_m` | `float` | no |
| `wrist_to_tcp_m` | `float` | no |

### `ReanchorFixtureSpec`

Re-anchor an existing revolute fixture after base relocation or VO epoch abstention.

| Field | Type | Required |
|---|---|---|
| `fixture_id` | `str` | yes |
| `hinge_xyz_m` | `tuple[float, float, float] \| None` | no |
| `camera_id` | `str \| None` | no |
| `panel_pixel_uv` | `tuple[int, int] \| None` | no |
| `panel_xyz_m` | `tuple[float, float, float] \| None` | no |
| `closed_panel_normal_xyz` | `tuple[float, float, float] \| None` | no |
| `hinge_axis` | `str \| None` | no |
| `baseline_state` | `str \| None` | no |
| `preserve_baseline_state` | `bool` | no |

### `ReceptacleSpec`

Declarative geometry and mode spec for ``SceneWriter.upsert_receptacle``.

| Field | Type | Required |
|---|---|---|
| `receptacle_id` | `str` | yes |
| `mode` | `str` | no |
| `bounds_xy_m` | `tuple[float, float, float, float] \| None` | no |
| `center_world_xyz_m` | `tuple[float, float, float] \| None` | no |
| `half_extents_xy_m` | `tuple[float, float] \| None` | no |
| `floor_z_m` | `float \| None` | no |
| `rim_z_m` | `float \| None` | no |
| `support_plane_z_m` | `float \| None` | no |
| `entity_id` | `str \| None` | no |
| `seed_world_xyz_m` | `tuple[float, float, float] \| None` | no |
| `wall_peel_m` | `float \| None` | no |
| `polygon_xy_m` | `tuple[tuple[float, float], ...] \| None` | no |
| `camera_id` | `str \| None` | no |
| `union_with_bounds` | `bool` | no |
| `expand_footprint` | `bool` | no |

### `RegionClearParams`

Clear persisted interior memory and region clearance voxels for ``region_id``.

| Field | Type | Required |
|---|---|---|
| `region_id` | `str` | yes |

### `RegionMergeParams`

Merge close-up frames into persistent interior memory for a receptacle.

| Field | Type | Required |
|---|---|---|
| `region_id` | `str` | yes |
| `replace` | `bool` | no |
| `max_age_revisions` | `int \| None` | no |
| `update_entity_graph` | `bool` | no |
| `update_clearance_field` | `bool` | no |
| `plane_z_m` | `float \| None` | no |
| `dedup_radius_m` | `float` | no |
| `clock_id` | `str \| None` | no |
| `observation_ns` | `int \| None` | no |

### `RegionRef`

A named region within one scene and epoch. Distinct from an entity instance.

| Field | Type | Required |
|---|---|---|
| `scene_id` | `str` | yes |
| `epoch` | `int` | yes |
| `region_id` | `str` | yes |

### `ReleaseEntity`

Release a held entity from a robot effector (syncs RobotState + entity_lifecycles).

| Field | Type | Required |
|---|---|---|
| `robot_id` | `str` | no |
| `effector_id` | `str` | no |
| `release_xyz_m` | `tuple[float, float, float] \| None` | no |
| `settling` | `bool` | no |

### `RelocateEntity`

Record (and optionally volumetrically verify) relocation of an entity to a new pose or region.

| Field | Type | Required |
|---|---|---|
| `world_xyz_m` | `tuple[float, float, float] \| None` | no |
| `camera_id` | `str \| None` | no |
| `pixel_uv` | `tuple[int, int] \| None` | no |
| `station_xyyaw` | `tuple[float, float, float] \| None` | no |
| `verify` | `bool` | no |
| `surface_tol_m` | `float` | no |
| `occlude_margin_m` | `float` | no |
| `min_appearance_similarity` | `float` | no |
| `region_id` | `str \| None` | no |
| `whole_cavity_verify` | `bool` | no |
| `min_added_volume_cm3` | `float` | no |
| `robot_id` | `str` | no |
| `effector_id` | `str` | no |

### `RelocationCheck`

Whole-cavity volumetric relocation verification with cross-ID association.

| Field | Type | Required |
|---|---|---|
| `entity_id` | `str` | yes |
| `region_id` | `str \| None` | no |
| `target_xyz_m` | `tuple[float, float, float] \| None` | no |
| `before_cursor` | `Any` | no |
| `min_added_volume_cm3` | `float` | no |
| `allow_cross_id_association` | `bool` | no |

### `Retained`

`effector` has held `entity` since the reference cursor. A temporal claim.

| Field | Type | Required |
|---|---|---|
| `effector` | `EffectorRef` | yes |
| `entity` | `EntityRef` | yes |
| `since` | `SceneCursor` | yes |

### `RevoluteFixtureSpec`

Register a 1-DoF revolute (hinged door/lid) articulated fixture.

| Field | Type | Required |
|---|---|---|
| `fixture_id` | `str` | yes |
| `camera_id` | `str` | yes |
| `pixel_uv` | `tuple[int, int]` | yes |
| `hinge_xyz_m` | `tuple[float, float, float]` | yes |
| `hinge_axis` | `str` | no |
| `baseline_state` | `str` | no |

### `RobotObservation`

One robot reading in a batch.

Identifies the robot and its effectors. It deliberately carries no held-entity claim:
the producer need not know what an effector holds.

| Field | Type | Required |
|---|---|---|
| `robot_state` | `RobotState` | yes |
| `source_id` | `str` | no |
| `clock_id` | `str` | no |
| `observation_ns` | `int \| None` | no |

### `RobotSpec`

Static Cartesian morphology profile for an operating robot registered in ``SceneStore``.

| Field | Type | Required |
|---|---|---|
| `robot_id` | `str` | no |
| `effectors` | `Mapping[str, EffectorSpec]` | no |

### `RobotState`

Dynamic world-frame Cartesian kinematics of an operating robot pinned at a ``SceneCursor``.

Partial-update semantics:
  - ``base_pose_xyyaw=None`` preserves the prior base pose.
  - ``link_capsules_world=None`` (default) preserves prior world link capsules; passing
    ``link_capsules_world=()`` explicitly clears them.
  - Omitted effector IDs in ``effectors`` preserve their prior state; included effectors
    merge per ``EffectorState`` semantics.

| Field | Type | Required |
|---|---|---|
| `robot_id` | `str` | no |
| `base_pose_xyyaw` | `tuple[float, float, float] \| None` | no |
| `link_capsules_world` | `tuple[Mapping[str, Any], ...] \| None` | no |
| `effectors` | `Mapping[str, EffectorState]` | no |
| `timestamp_ns` | `int \| None` | no |
| `clock_id` | `str \| None` | no |

### `RoiChangeQuery`

Declarative local 3D ROI micro-change query attached to ``SceneQueries.changes``.

| Field | Type | Required |
|---|---|---|
| `center_xyz_m` | `tuple[float, float, float]` | yes |
| `radius_m` | `float` | yes |
| `camera_ids` | `tuple[str, ...] \| None` | no |
| `depth_change_threshold_m` | `float` | no |
| `appearance_change_threshold` | `float` | no |
| `normal_change_threshold_deg` | `float` | no |
| `min_visible_pixels` | `int` | no |
| `occluder_margin_m` | `float` | no |

### `SceneOpenParams`

Layer-0 spec for ``SceneClient.open_scene``.

``open_scene`` used to take 10 flat keyword-only parameters, seven of them storage and
voxelisation tuning knobs. Grouping them keeps the connection-level call readable and
makes the scene-construction options a closed, versionable set.

| Field | Type | Required |
|---|---|---|
| `frame_id` | `str` | no |
| `robot` | `Any` | no |
| `if_exists` | `str` | no |
| `voxel_size_m` | `float \| None` | no |
| `max_points` | `int \| None` | no |
| `planar_cell_size_m` | `float \| None` | no |
| `max_retained_rgbd_revisions` | `int \| None` | no |
| `max_retained_rgbd_bytes` | `int \| None` | no |
| `max_retained_rgbd_window_ns` | `int \| None` | no |
| `max_pinned_cursors` | `int \| None` | no |

### `SceneResetParams`

Start an epoch with optional optimistic concurrency and fixture-frame transfer.

| Field | Type | Required |
|---|---|---|
| `expected_cursor` | `SceneCursor \| None` | no |
| `reason` | `str` | no |
| `epoch_transform_4x4` | `Sequence[Sequence[float]] \| None` | no |
| `preserve_fixtures` | `bool \| None` | no |

### `SeparationCheck`

Verify whether ``entity_id`` has cleanly separated from the robot effector (auto-uses RobotState).

| Field | Type | Required |
|---|---|---|
| `entity_id` | `str` | yes |
| `reference_id` | `str \| None` | no |
| `reference_pose_xyz_m` | `tuple[float, float, float] \| None` | no |
| `region_id` | `str \| None` | no |
| `compare_against_cursor` | `Any` | no |
| `supersedes_revision` | `int \| None` | no |
| `decision_ns` | `int \| None` | no |
| `decision_clock_id` | `str \| None` | no |
| `maximum_age_ns` | `int \| None` | no |

### `StabilityCheck`

Pre-release receptacle/entity stability check distinguishing displacement from occlusion.

| Field | Type | Required |
|---|---|---|
| `region_id` | `str \| None` | no |
| `entity_id` | `str \| None` | no |
| `camera_id` | `str \| None` | no |
| `displacement_threshold_m` | `float` | no |
| `min_visible_envelope_fraction` | `float` | no |
| `min_extent_consistency_ratio` | `float` | no |

### `SurfaceContinuityCheck`

Verify whether a bound entity's measured surface patch remained stationary.

| Field | Type | Required |
|---|---|---|
| `entity_id` | `str` | yes |
| `decision_ns` | `int \| None` | no |
| `decision_clock_id` | `str \| None` | no |
| `maximum_age_ns` | `int \| None` | no |

### `SweptPathQuery`

Continuous 3D swept-volume clearance along effector waypoints.

An omitted tool capsule uses the bound candidate's tool geometry when available,
then the registered effector geometry. An explicit capsule overrides that choice.
With ``held_obb="auto"`` the sweep includes the effector's currently held entity OBB.

| Field | Type | Required |
|---|---|---|
| `waypoints` | `tuple[Any, ...]` | yes |
| `tool_capsule` | `Any` | no |
| `held_obb` | `Any` | no |
| `step_m` | `float` | no |
| `safety_margin_m` | `float` | no |
| `held_obb_frame` | `str` | no |
| `held_entity_ids` | `tuple[str, ...]` | no |
| `exclude_entity_ids` | `tuple[str, ...]` | no |
| `exclude_initial_held_volume` | `bool` | no |
| `exclude_initial_tool_volume` | `bool` | no |
| `held_exclusion_radius_m` | `float \| None` | no |
| `unknown_policy` | `str` | no |
| `min_observed_free_ratio` | `float` | no |
| `ray_free_margin_m` | `float` | no |
| `exclude_support_plane_m` | `float \| None` | no |
| `support_plane_z_m` | `float \| None` | no |
| `exclude_goal_radius_m` | `float` | no |
| `exclude_target_xyz_m` | `tuple[float, float, float] \| None` | no |
| `max_robot_camera_skew_ns` | `int` | no |
| `proposed_payload_entity_id` | `str \| None` | no |
| `contact_candidate` | `ContactCandidateBinding \| None` | no |

### `ToolTipQuery`

Near-field pre-grasp tool-tip occupancy check (auto-uses registered effector pose if omitted).

| Field | Type | Required |
|---|---|---|
| `tool_center_xyz_m` | `tuple[float, float, float] \| None` | no |
| `camera_ids` | `tuple[str, ...] \| None` | no |
| `patch_radius_px` | `int` | no |
| `surface_tol_m` | `float` | no |
| `free_gap_threshold_m` | `float` | no |
| `occluder_tol_m` | `float` | no |
| `min_valid_fraction` | `float` | no |
| `prefer_camera_roles` | `tuple[str, ...]` | no |
| `foreground_occupancy_mode` | `str` | no |
| `jaw_span_m` | `float \| None` | no |
| `jaw_axis_world` | `tuple[float, float, float] \| None` | no |
| `min_foreground_pixels` | `int` | no |

### `TrackConfig`

Tracking options for ``SceneWriter.track_step`` (full or sub-step ``fast=True``).

| Field | Type | Required |
|---|---|---|
| `clock_id` | `str \| None` | no |
| `observation_ns` | `int \| None` | no |
| `entity_ids` | `tuple[str, ...] \| None` | no |
| `detect_intruders` | `bool \| None` | no |
| `fast` | `bool` | no |
| `roi_radius_m` | `float` | no |
| `stride` | `int` | no |
| `retain_frames` | `bool` | no |

### `WholeArmTrajectoryQuery`

Whole-arm swept clearance over a sequence of FK world-frame link-capsule frames.

Notes on interpolation & chord-cutting:
  - All frames in ``link_capsule_frames`` MUST contain the same non-zero number of
    capsules ordered consistently along the kinematic chain; mismatched counts fail
    fast with ``ValueError`` / ``InvalidRequestError``.
  - Consecutive keyframes are linearly interpolated per capsule endpoint. Because
    linear endpoint interpolation chord-cuts rotational arcs by ``0.5 * L * (1 - cos(theta/2))``,
    callers should densify FK keyframes so per-step link rotation stays within
    ``max_link_rotation_rad`` (default ``0.65`` rad ≈ 37°). Under conservative policy,
    exceeding this bound fails closed to ``unknown`` rather than fabricating ``clear``.
  - To sweep a carried object rigidly with the wrist/TCP, supply both ``held_obb``
    (explicit OBB or entity ID string) and per-frame ``effector_poses_world`` (same
    length as ``link_capsule_frames``). Registered held entities are auto-excluded
    from static occupancy when ``auto_exclude_held_lifecycle=True``.

| Field | Type | Required |
|---|---|---|
| `link_capsule_frames` | `tuple[tuple[Mapping[str, Any], ...], ...]` | yes |
| `held_obb` | `Any` | no |
| `effector_poses_world` | `tuple[Any, ...] \| None` | no |
| `held_entity_ids` | `tuple[str, ...]` | no |
| `held_exclusion_radius_m` | `float` | no |
| `exclude_initial_held_volume` | `bool` | no |
| `held_obb_frame` | `str` | no |
| `auto_exclude_held_lifecycle` | `bool` | no |
| `max_link_rotation_rad` | `float` | no |
| `safety_margin_m` | `float` | no |
| `step_m` | `float` | no |
| `unknown_policy` | `str` | no |
| `min_observed_free_ratio` | `float` | no |
| `ray_free_margin_m` | `float` | no |
| `exclude_entity_ids` | `tuple[str, ...]` | no |
| `exclude_support_plane_m` | `float \| None` | no |
| `support_plane_z_m` | `float \| None` | no |
| `exclude_goal_radius_m` | `float` | no |
| `exclude_target_xyz_m` | `tuple[float, float, float] \| None` | no |
| `max_robot_camera_skew_ns` | `int` | no |
| `depth_self_mask_capsules` | `tuple[Mapping[str, Any], ...] \| None` | no |
| `obstacle_capsules_world` | `tuple[Mapping[str, Any], ...]` | no |
| `check_sibling_arms` | `bool` | no |
| `contact_candidate` | `ContactCandidateBinding \| None` | no |

## Receipts

### `ArticulationReceipt`

Typed receipt for unified read-only ``SceneQueries.query_articulation``.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `fixture_id` | `str` | no |
| `kind` | `str` | no |
| `state` | `str` | no |
| `opening_m` | `float \| None` | no |
| `opening_angle_rad` | `float \| None` | no |
| `opening_angle_deg` | `float \| None` | no |
| `hinge_xyz_m` | `tuple[float, float, float] \| None` | no |
| `axis_xyz` | `tuple[float, float, float] \| None` | no |
| `contact_xyz_m` | `tuple[float, float, float] \| None` | no |
| `pull_direction_xyz` | `tuple[float, float, float] \| None` | no |
| `approach_xyz_m` | `tuple[float, float, float] \| None` | no |
| `registered` | `bool` | no |
| `confidence` | `float` | no |
| `freshness_status` | `str` | no |
| `missing_evidence` | `tuple[str, ...]` | no |
| `reobservation_hint` | `Mapping[str, Any] \| None` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `ChangeReceipt`

Typed receipt for unified ``SceneQueries.changes`` (entity delta + optional local ROI change).

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `before_cursor` | `SceneCursor \| None` | no |
| `after_cursor` | `SceneCursor \| None` | no |
| `entity_deltas` | `Mapping[str, Any]` | no |
| `changed_entity_ids` | `tuple[str, ...]` | no |
| `unobserved_entity_ids` | `tuple[str, ...]` | no |
| `moved_entity_ids` | `tuple[str, ...]` | no |
| `appeared_entity_ids` | `tuple[str, ...]` | no |
| `disappeared_entity_ids` | `tuple[str, ...]` | no |
| `relation_edges_added` | `tuple[Mapping[str, Any], ...]` | no |
| `relation_edges_removed` | `tuple[Mapping[str, Any], ...]` | no |
| `warnings` | `tuple[str, ...]` | no |
| `ephemeral_cursor_used` | `bool` | no |
| `reason` | `str` | no |
| `roi_change` | `Mapping[str, Any] \| None` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `ClaimReceipt`

Result of ``Snapshot.evaluate(claim)``.

One status of ``supported`` / ``refuted`` / ``unknown``. The proposition is named by the
claim the caller supplied, so a status never changes meaning with the call shape.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `scope` | `QueryScope` | yes |
| `status` | `ClaimStatus` | no |
| `claim` | `Mapping[str, Any]` | no |
| `reason` | `str` | no |
| `evidence` | `tuple[Mapping[str, Any], ...]` | no |
| `reobservation_hint` | `Mapping[str, Any] \| None` | no |

### `ClearanceReceipt`

Tri-state clearance at the receipt cursor.

For a bound sweep, attachment_dependent is true when the intended surface is
unresolved and there is no independent collision witness. A blocked path can
still have this flag when only the finger margin encounters material in the
unresolved region. All occupied cells participate in the clearance decision.
Older services can omit the field. On services advertising bound_collision_witness_v1,
metrics.blocking_body identifies the tool or payload and metrics.blocking_surface
identifies the measured surface or support plane for a collision in a bound sweep.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `safe_travel_fraction` | `float \| None` | no |
| `safe_travel_distance_m` | `float \| None` | no |
| `total_path_length_m` | `float \| None` | no |
| `min_clearance_m` | `float \| None` | no |
| `observed_free_ratio` | `float \| None` | no |
| `first_blocking_segment` | `int \| None` | no |
| `first_blocking_xyz_m` | `tuple[float, float, float] \| None` | no |
| `blocking_entity_id` | `str \| None` | no |
| `collision_phase` | `str \| None` | no |
| `distance_to_goal_m` | `float \| None` | no |
| `unknown_cause` | `str \| None` | no |
| `camera_repositioning_supported` | `bool` | no |
| `segments` | `tuple[Mapping[str, Any], ...]` | no |
| `reobservation_hint` | `Mapping[str, Any] \| None` | no |
| `reason` | `str` | no |
| `data` | `Mapping[str, Any]` | no |
| `metrics` | `Mapping[str, Any]` | no |
| `first_collision_path_distance_m` | `float \| None` | no |
| `first_unobserved_path_distance_m` | `float \| None` | no |
| `candidate_id` | `str \| None` | no |
| `excluded_contact_region` | `Mapping[str, Any] \| None` | no |
| `attachment_dependent` | `bool \| None` | no |

### `ContactProposalsReceipt`

Contact candidates and grasp geometry at the pinned cursor.

The contact_certification_outcomes metric counts tested candidates by outcome.
A candidate's approach_clearance.metrics reports its contact_certification_outcome
and the binding, excluded voxel count and collision witness from its terminal sweep,
when evaluated. A blocked candidate can be replayed for diagnosis.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `entity_id` | `str` | no |
| `contact_mode` | `str` | no |
| `best_candidate` | `Mapping[str, Any] \| None` | no |
| `candidates` | `tuple[Mapping[str, Any], ...]` | no |
| `grasp_geometry` | `Mapping[str, Any] \| None` | no |
| `bimanual_candidates` | `tuple[Mapping[str, Any], ...]` | no |
| `entity_geometry` | `Mapping[str, Any] \| None` | no |
| `hollow_rim` | `Mapping[str, Any] \| None` | no |
| `protruding_handle` | `Mapping[str, Any] \| None` | no |
| `tapered_neck` | `Mapping[str, Any] \| None` | no |
| `prior_consistency` | `Mapping[str, Any] \| None` | no |
| `approach_clearance` | `Mapping[str, Any] \| None` | no |
| `ungraspable_exceeds_jaw_width` | `bool` | no |
| `freshness_status` | `str` | no |
| `missing_evidence` | `tuple[str, ...]` | no |
| `reobservation_hint` | `Mapping[str, Any] \| None` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `DropSlotsReceipt`

Typed receipt for unified ``SceneQueries.propose_drop_slots`` (slots + optional free-space summary).

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `region_id` | `str` | no |
| `receptacle` | `Mapping[str, Any] \| None` | no |
| `best_slot` | `Mapping[str, Any] \| None` | no |
| `slots` | `tuple[Mapping[str, Any], ...]` | no |
| `free_space` | `Mapping[str, Any] \| None` | no |
| `missing_evidence` | `tuple[str, ...]` | no |
| `reobservation_hint` | `Mapping[str, Any] \| None` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `EntitiesReceipt`

Typed receipt for unified ``SceneQueries.entities`` (states + lifecycles + tracks).

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `entities` | `Mapping[str, Any]` | no |
| `entity_states_3d` | `Mapping[str, Any]` | no |
| `entity_lifecycles` | `Mapping[str, Any]` | no |
| `entity_tracks` | `Mapping[str, Any]` | no |
| `support_plane_z_m` | `float \| None` | no |
| `support_planes` | `tuple[Mapping[str, Any], ...]` | no |
| `camera_ids` | `tuple[str, ...]` | no |
| `ambiguous_entity_ids` | `tuple[str, ...]` | no |
| `relation_edges` | `tuple[Mapping[str, Any], ...]` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `IngestReceipt`

Typed receipt for ``SceneWriter.ingest_frames``.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `stale_dropped` | `bool` | no |
| `support_plane_z_m` | `float` | no |
| `support_planes` | `tuple[Mapping[str, Any], ...]` | no |
| `entity_states_3d` | `Mapping[str, Any]` | no |
| `entity_lifecycles` | `Mapping[str, Any]` | no |
| `relation_edges` | `tuple[Mapping[str, Any], ...]` | no |
| `volumetric_graph` | `Mapping[str, Any] \| None` | no |
| `tracking` | `Mapping[str, Any] \| None` | no |
| `ingest_timing_ms` | `Mapping[str, Any]` | no |
| `reference_poses_xyz_m` | `Mapping[str, Any]` | no |
| `evicted_auto_entity_count` | `int` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `ObservationReceipt`

What one ``Scene.observe`` batch established.

Carries the published cursor and a reference per submitted observation, so a caller can
tell which samples were published together.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `mode` | `str` | no |
| `observation_refs` | `tuple[Mapping[str, Any], ...]` | no |
| `frame_count` | `int` | no |
| `robot_reading_count` | `int` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `PinnedCursorsReceipt`

Typed receipt for ``SceneHandle.pinned_cursors``.

This used to return a bare ``list[dict[str, Any]]``, so the handle plane was the one
read that escaped the frozen-Receipt contract.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `pinned_cursors` | `tuple[Mapping[str, Any], ...]` | no |

### `PixelsReceipt`

Typed receipt for ``SceneQueries.query_pixels``.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `results` | `tuple[Mapping[str, Any], ...]` | no |
| `valid_count` | `int` | no |
| `query_count` | `int` | no |
| `support_plane_z_m` | `float \| None` | no |
| `latency_ms` | `float` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |
| `ray_plane` | `Mapping[str, Any] \| None` | no |

### `PrecisionReceipt`

Typed receipt for unified ``SceneQueries.measure_precision`` (foreground, feature, alignment).

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `kind` | `str` | no |
| `feature` | `Mapping[str, Any] \| None` | no |
| `alignment` | `Mapping[str, Any] \| None` | no |
| `foreground` | `Mapping[str, Any] \| None` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `ReceptacleReceipt`

Typed receipt for ``SceneWriter.upsert_receptacle``.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `receptacle_id` | `str` | no |
| `receptacle` | `Mapping[str, Any]` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `RoiObservationReceipt`

Typed receipt for ``SceneQueries.observe_roi`` and ``SceneViewer.observe_roi``.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `camera_id` | `str` | no |
| `image_size_hw` | `tuple[int, int] \| None` | no |
| `bbox_px` | `tuple[float, float, float, float] \| None` | no |
| `zoom` | `float` | no |
| `crop_size_hw` | `tuple[int, int] \| None` | no |
| `crop_intrinsics_3x3` | `tuple[tuple[float, ...], ...] \| None` | no |
| `valid_depth_fraction` | `float` | no |
| `depth_quantiles_m` | `Mapping[str, float] \| None` | no |
| `entities_in_roi` | `tuple[Mapping[str, Any], ...]` | no |
| `available_camera_ids` | `tuple[str, ...]` | no |
| `observability` | `str` | no |
| `mean_lab` | `tuple[float, float, float] \| None` | no |
| `dominant_color` | `str` | no |
| `reference_similarity` | `Mapping[str, Any] \| None` | no |
| `surface_keypoints_2d` | `tuple[Mapping[str, Any], ...]` | no |
| `surface_keypoints_3d_m` | `tuple[Mapping[str, Any], ...]` | no |
| `keypoints_status` | `str` | no |
| `symbol_readout` | `Mapping[str, Any] \| None` | no |
| `shape_descriptors` | `Mapping[str, Any] \| None` | no |
| `rgb_png_b64` | `str \| None` | no |
| `latency_ms` | `float` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `SnapshotReceipt`

Typed receipt for ``SceneQueries.snapshot`` and ``SceneViewer.snapshot``.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `frame_id` | `str` | no |
| `support_plane_z_m` | `float` | no |
| `entity_states_3d` | `Mapping[str, Any]` | no |
| `entity_lifecycles` | `Mapping[str, Any]` | no |
| `robot_specs` | `Mapping[str, Any]` | no |
| `robot_states` | `Mapping[str, Any]` | no |
| `relation_edges` | `tuple[Mapping[str, Any], ...]` | no |
| `cameras_used` | `tuple[str, ...]` | no |
| `data` | `Mapping[str, Any]` | no |

### `TrackReceipt`

Typed receipt for ``SceneWriter.track_step`` (full or sub-step ``fast=True``).

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `entity_tracks` | `Mapping[str, Any]` | no |
| `events` | `tuple[Mapping[str, Any], ...]` | no |
| `intruder_verdict` | `Mapping[str, Any] \| None` | no |
| `cursor_kind` | `str` | no |
| `pinnable` | `bool` | no |
| `latency_ms` | `float` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `VerificationReceipt`

Typed receipt for unified post-action verification ``SceneQueries.verify``.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `kind` | `str` | no |
| `passed` | `bool` | no |
| `confidence` | `float \| None` | no |
| `reason` | `str` | no |
| `details` | `Mapping[str, Any]` | no |
| `reobservation_hint` | `Mapping[str, Any] \| None` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `ViewerReceipt`

Typed receipt for ``SceneViewer`` read-only visualization queries.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `data` | `Mapping[str, Any]` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `VoAlignmentReceipt`

Typed receipt for ``SceneQueries.align_vo_frame``.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `camera_id` | `str` | no |
| `method` | `str` | no |
| `accepted` | `bool` | no |
| `aligned_world_from_camera_4x4` | `tuple[tuple[float, ...], ...] \| None` | no |
| `observability_status` | `str` | no |
| `observability_rank` | `int \| None` | no |
| `inlier_count` | `int` | no |
| `residual_rmse_m` | `float \| None` | no |
| `correction_delta_m` | `float \| None` | no |
| `correction_delta_deg` | `float \| None` | no |
| `drift_bound_m` | `float \| None` | no |
| `latency_ms` | `float` | no |
| `reason` | `str` | no |
| `metrics` | `Mapping[str, Any]` | no |

### `WriteReceipt`

Typed receipt for scene mutations and operator commands.

| Field | Type | Required |
|---|---|---|
| `cursor` | `SceneCursor` | yes |
| `status` | `str` | no |
| `subject_id` | `str \| None` | no |
| `data` | `Mapping[str, Any]` | no |
| `metrics` | `Mapping[str, Any]` | no |

## Untyped payload fields

These receipt fields are `Mapping[str, Any]` produced by internal verdict dataclasses. The typed contract stops here; the keys are not part of it.

| Receipt | Fields |
|---|---|
| `ArticulationReceipt` | `reobservation_hint`, `metrics` |
| `ChangeReceipt` | `entity_deltas`, `relation_edges_added`, `relation_edges_removed`, `roi_change`, `metrics` |
| `ClaimReceipt` | `claim`, `evidence`, `reobservation_hint` |
| `ClearanceReceipt` | `segments`, `reobservation_hint`, `data`, `metrics`, `excluded_contact_region` |
| `ContactProposalsReceipt` | `best_candidate`, `candidates`, `grasp_geometry`, `bimanual_candidates`, `entity_geometry`, `hollow_rim`, `protruding_handle`, `tapered_neck`, `prior_consistency`, `approach_clearance`, `reobservation_hint`, `metrics` |
| `DropSlotsReceipt` | `receptacle`, `best_slot`, `slots`, `free_space`, `reobservation_hint`, `metrics` |
| `EntitiesReceipt` | `entities`, `entity_states_3d`, `entity_lifecycles`, `entity_tracks`, `support_planes`, `relation_edges`, `metrics` |
| `IngestReceipt` | `support_planes`, `entity_states_3d`, `entity_lifecycles`, `relation_edges`, `volumetric_graph`, `tracking`, `ingest_timing_ms`, `reference_poses_xyz_m`, `metrics` |
| `ObservationReceipt` | `observation_refs`, `metrics` |
| `PinnedCursorsReceipt` | `pinned_cursors` |
| `PixelsReceipt` | `results`, `metrics`, `ray_plane` |
| `PrecisionReceipt` | `feature`, `alignment`, `foreground`, `metrics` |
| `ReceptacleReceipt` | `receptacle`, `metrics` |
| `RoiObservationReceipt` | `depth_quantiles_m`, `entities_in_roi`, `reference_similarity`, `surface_keypoints_2d`, `surface_keypoints_3d_m`, `symbol_readout`, `shape_descriptors`, `metrics` |
| `SnapshotReceipt` | `entity_states_3d`, `entity_lifecycles`, `robot_specs`, `robot_states`, `relation_edges`, `data` |
| `TrackReceipt` | `entity_tracks`, `events`, `intruder_verdict`, `metrics` |
| `VerificationReceipt` | `details`, `reobservation_hint`, `metrics` |
| `ViewerReceipt` | `data`, `metrics` |
| `VoAlignmentReceipt` | `metrics` |
| `WriteReceipt` | `data`, `metrics` |

