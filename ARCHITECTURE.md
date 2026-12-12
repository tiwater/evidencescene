# EvidenceScene architecture

## 1. Responsibility and world model

EvidenceScene maintains the shared, versioned state of a robot's environment. It accepts observations and declarations, estimates what is in the scene, and explains how that estimate changes over time. Its scope includes geometry, identity, categories, names, physical attributes and relations. Whether a property belongs to the world model and whether the available sensors can determine its value are separate questions.

Section 4 records the **working design for the next public interface**. The current Python SDK is v0.14.0. Sections 2, 3 and 5–8 describe its service and implementation. Use the [Python quickstart](docs/python-quickstart.md) for calls supported today.

| Question | Responsibility |
|---|---|
| Which objects are present? Is this the cup seen earlier? What text is on it? | ES maintains scene-local identities and revisable semantic claims. Two cups can share a category and a name. Correcting a category preserves the instance and its history when the identity evidence still holds. |
| Where is the cup? Is it moving, supported, inside the tray or held by the left gripper? | ES estimates properties and relations at an observation time, with evidence and uncertainty. Missing observations can leave a property unknown even when identity is established. |
| Where are possible jaw contacts or placements? Does this supplied trajectory have clearance? | ES evaluates geometric possibilities under explicit tool, payload and scene assumptions. Candidate ranking reflects geometry and evidence quality. |
| Which item should the robot pick to clear the table? Which joint trajectory should it execute? | The application selects goals, costs and actions. The robot stack owns URDF, FK/IK, joint-space planning and actuation. ES accepts world-frame FK geometry and can verify the resulting motion or observed outcome. |

### Evidence and authority

An entity ID denotes an instance within its scene and epoch. Category estimates, visible text and operator-assigned names are separate properties. A detector's “cup” is an observation with a source. An operator's “my cup” is a naming declaration. An inferred category can guide a search for a handle. Certifying a contact on that handle requires geometry on this instance.

A fact needs a subject, a typed property or relation, an observation time or interval, and provenance. A scene cursor identifies the version that issued the answer. A later revision can revise an interpretation of an earlier exposure. Missing, conflicting and stale evidence must be distinguishable from an observed negative. A claim about an unobservable property can return unknown with the missing evidence or a reobservation hint.

**Holding is a derived relation.** A driver may publish readings without knowing the identity of a payload. An application may ask what an effector holds, or whether it holds a particular entity. A command naming A does not establish either answer. The API specifies the meaning, version and provenance of each answer. Sensor choice, association and inference belong to the implementation.

### The Strict One-Way Dependency Law

```text
  [ TAMP / MoveIt ]   [ ROS 2 Nodes ]   [ VLA / RL ]   [ Teleop UI ]   [ Agent / CaP / MCP ]
          │                  │                │               │                  │
          └──────────────────┴────────────────┼───────────────┴──────────────────┘
                                              │  depends on (PUBLIC SDK ONLY)
                                              ▼
                       EvidenceScene  (`SceneClient` / `SceneService` / `protocol`)
                                (ZERO awareness of any consumer above)
```

`tools/check_arch.py` statically blocks imports from external harnesses (`benchmarks`, `examples`, `tests`, `tools`, downstream repos) and forbids benchmark/embodiment/oracle tokens across the entire `evidencescene/` package.

---

## 2. Deployment Topology & Transport Architecture

EvidenceScene decouples **stateful service semantics** from **transport deployment**. Every caller uses the exact same thin client SDK (`evidencescene.client.SceneClient`) in both embedded and daemon modes:

```text
  Camera Drivers (15-30 Hz)   Robot FK / Skill Runtime   3D Viewers / Planners / Agents
             │                           │                              │
             └───────────────────────────┼──────────────────────────────┘
                                         ▼
                Thin Pure-Stdlib Client SDK (`evidencescene.client.SceneClient`)
                  [v0.14 namespaces: writer | queries | viewer | watcher]
                    Zero heavy deps (no cv2 / scipy / torch / PIL / server)
                                         │
             ┌───────────────────────────┴───────────────────────────┐
             ▼ Embedded Mode (`SceneClient.in_process`)              ▼ Daemon Mode (`evidencescene serve`)
      LocalTransport                                          HttpTransport (TCP loopback / Unix Socket)
      • Zero-copy NumPy buffer passing                        • RGB-D ingest/track: POSIX SHM (loopback/UDS)
      • Sub-millisecond in-process dispatch                     or raw binary (`application/vnd.evidencescene.frames+bin`)
                                                              • Queries / Writes / Viewer: JSON HTTP/1.1 (`/v2/...`)
                                                              • Watch stream: SSE (`text/event-stream`) + long-poll
             └───────────────────────────┬───────────────────────────┘
                                         ▼
                     Stateful Service Host (`evidencescene.service.SceneService`)
                     • Multi-scene registry (`max_scenes`, `open_scene` / `reset` / `close`)
                     • Bounded per-scene `transaction_id` idempotency (512 entries + in-flight dedup)
                     • Protocol version `es.service.v2`
                                         │
                                         ▼
                       Single-Owner `ManagedScene` per `scene_id`
                       ├── EvidenceSceneRuntime     (`spatial_runtime/`)
                       ├── SpatialRelationEvaluator (`spatial_relations/`)
                       ├── AffordanceAnalyzer       (`affordance/`)
                       └── ONE shared MVCC `SceneStore` (`spatial_state/`)
```

### Transport & Wire Rules

| Channel | Embedded (`LocalTransport`) | Daemon (`HttpTransport` -> `SceneHTTPServer`) | Constraints & Failure Semantics |
| :--- | :--- | :--- | :--- |
| **RGB-D Frame Bundles** (`ingest_frames`, `track_step`) | Direct Python reference to `CalibratedRGBDFrame` (zero copy). | Same-host loopback/Unix-socket: **POSIX Shared Memory (`shm`)** metadata descriptor; otherwise length-prefixed raw binary (`frame_wire.py`, `ESFR` framing). Never base64 depth. | Strict dtype allowlist, finite/shape validation, `max_body_bytes` (HTTP 413), SHM restricted to loopback/UDS peers only. |
| **Structured Writes & Queries** | Direct dispatch into `SceneService` -> frozen Layer-0 `Receipt`. | JSON over HTTP/1.1 (`/v2/scenes/{scene_id}/...`), canonical `cursor` + `status` envelope. | `InvalidRequestError` (400), `SceneNotFoundError` (404), `SceneAlreadyExistsError` / `RevisionConflict` (409), `SceneCapacityError` (429/503). |
| **Reactive Change Stream** | Blocking `SceneStore._published` condition variable. | `GET /v2/scenes/{scene_id}/watch` (SSE `text/event-stream`) or `GET .../changes?wait_s=...`. | Wakes cleanly on scene close or server shutdown; sets `resnapshot_required=True` on epoch reset or history eviction. |

---

## 3. Strict 5-Layer Package Architecture & Static DAG

`tools/check_arch.py` statically parses the AST of every file under `evidencescene/` and enforces:
1. **Zero inter-package dependency cycles** across the entire package.
2. **Zero intra-package submodule cycles** (strictly including function-local imports for all 8 core packages: `protocol`, `client`, `primitives`, `volumetric`, `affordance`, `spatial_relations`, `spatial_runtime`, `service`).
3. **Strict layer purity** (lower layers may never import higher layers; `protocol` and `client` cannot import `cv2`, `scipy`, `torch`, `PIL`, `timm`, or `numpy` except `frame_wire.py`/`transports.py`).
4. **Per-package module line-count ceilings** (preventing monolith regressions).
5. **Zero benchmark/embodiment/oracle tokens** inside `evidencescene/`.

```text
Layer 4 (Service Host & CLI)
  ├── evidencescene/service/     (6 mods, ≤1600L)  SceneService, SceneHTTPServer, _write/_query_dispatch, _coercion
  └── evidencescene/cli.py       (1 mod,  ≤1600L)  CLI (`serve`, `info`, `demo`, `scene-demo`, `scene-handoff`)
            │
Layer 3 (Stateful Scene Orchestration)
  └── evidencescene/spatial_runtime/ (12 mods, ≤1600L)  EvidenceSceneRuntime, ingest_pipeline, rgbd_pool, robot_ops,
                                                        robot_ownership, tracking_ops, region_ops, volumetric_queries, verification_ops
            │
Layer 2B (MVCC Store, Manipulation Grounding & Surfaces)
  ├── evidencescene/affordance/         (9 mods,  ≤1600L)  AffordanceAnalyzer, grasp_pipeline, grasp_6dof, articulation, parts, specs
  ├── evidencescene/spatial_relations/  (13 mods, ≤1600L)  SpatialRelationEvaluator, receptacles, drop_slots, geometry, roi_projection,
  │                                                        containment, relocation_stability, continuity, lifecycle, grasp_and_approach
  ├── evidencescene/contact_verification.py (1 mod)        Cross-modal contact / visual-tactile confirmation
  ├── evidencescene/spatial_state/      (4 mods,  ≤2700L)  MVCC SceneStore (`store.py`), SpatialSnapshot (`snapshot.py`), records (`records.py`)
  ├── evidencescene/surface/            (17 mods, ≤2600L)  Persistent planar/multi-plane meshes, revisable surfels, ESTM codec
  └── evidencescene/observability/      (11 mods, ≤1600L)  Schur-complement rank & observability gates
            │
Layer 2A (Pure Geometry & Volumetric Leaf Engines — ZERO SceneStore dependency)
  ├── evidencescene/volumetric/   (13 mods, ≤2000L)  P1 entity_graph/pile_clustering/scene_delta, P2 clearance_field/whole_arm_clearance,
  │                                                  P3 precision_mating, P4 tracking_4d/visual_odometry  (imports ONLY `primitives`)
  ├── evidencescene/primitives/   (14 mods, ≤1600L)  CalibratedRGBDFrame, SE(3)/RLE/PCA geometry         (imports ONLY `_accel`)
  └── evidencescene/_accel.py + _native.c            C11 / AVX-512 / AVX2 kernels + pure-Python fallback parity
            │
Layer 1 (Thin Client SDK — ZERO server/perception/math deps)
  └── evidencescene/client/       (3 mods,  ≤1600L)  SceneClient, SceneHandle, 4 Planes, Local/HttpTransport (imports ONLY `protocol`)
            │
Layer 0 (Pure-Stdlib Wire Contracts — ZERO internal imports)
  └── evidencescene/protocol/     (9 mods,  ≤1600L)  SceneCursor, RobotSpec/State, Requests, Algebraic Queries, Receipts, Errors, frame_wire
```

`evidencescene/__init__.py` uses **PEP 562 lazy attribute loading (`__getattr__`)** and exports **only** the thin-client SDK entrypoints and Layer-0 specs/receipts. Touching all 83 exports loads zero heavy modules — `tools/check_arch.py` now enforces this by asserting every `_LAZY_SYMBOLS` target resolves to `client` or `protocol` (the string-keyed table was previously invisible to the AST import scan). Server entrypoints live in `evidencescene.server`; numpy-backed geometric value types (`CalibratedRGBDFrame`, `Capsule3D`, `OrientedBox3D`, `EntityMaskHint2D`, `PrecisionFeature3D`, `ContactObservationInput`, `EntityObservationHint`) are imported from their own subpackages.

> **Note on secondary / legacy packages**: `evidencescene/` also contains `perception/` (optional lazy-loaded SAM 3 and C-Fast-FoundationStereo front-end adapters), plus several disconnected legacy v1–v3 modules (`dynamic_tracking.py`, `teleop/`, `datasets.py`, `metrics/`, `runtime/`, `explore_rgb.py`, `explore_sequence.py`, `scene_handoff.py`, `spatial_export.py`). See **Section 10.7** for the explicit audit and cleanup plan. `tracking/` has already been moved out to `benchmarks/tracking/`.

---

## 4. Public interface design

### 4.1 Current SDK

The v0.14.0 client returns a `SceneHandle` with `writer` (10 methods), `queries` (12), `viewer` (4) and `watcher` (3). ROI inspection and snapshots live on `queries`. The viewer offers surfels, surface targets, view metadata and projection. The handle owns lifecycle and pins. The Python classes and the [quickstart](docs/python-quickstart.md) describe installed signatures.

The incremental `Scene(handle)` receiver shares the handle’s store. It supports typed observation batches, configuration of robots, receptacles and fixtures, pins, reset and destruction. Its `snapshot(cursor=None)` returns a `Snapshot` with the existing receipt fields. Call `evaluate` on it for a closed state claim and `find` for the supported values of one open role. The same snapshot also supports `propose_contacts`, `propose_placements` and `check_clearance`. All five reads use the acquired cursor. Enumeration of physical entities currently returns partial results. A lookup of recorded categories for a bound entity can return a complete result. Operator naming declarations, the change stream, and the remaining snapshot operations in §4.2 are migration targets. `AssignedName` currently returns unknown for a closed claim and partial for a search because the store has no naming declaration record. The generated [API reference](docs/api/index.md) lists the operations shipped in this version.

Today `EffectorState.held_entity_id` and `HoldEntity` / `ReleaseEntity` can set an operational binding. Verification can inspect retention with optional observed co-motion. The attachment reconciler can identify a unique held entity from observed co-motion and retention. A verified reconciliation supplies evidence for `Holds`. A caller-declared binding alone leaves the physical claim unknown.

#### Compatibility decisions for v0.14

- Attaching by ID ignores creation settings. Use `writer.upsert_robot` for deliberate changes. Opened and fetched handles bind to the original instance on v0.14 services. The lazy `client.scene(id)` remains a name lookup. Legacy v2 clients and services use name routing. Upgrade both endpoints for instance protection.
- Within a running service, a recreated scene starts above the retired epoch high-water mark. Epochs may skip values. A fresh service has a fresh namespace. Discard all handles, cursors, and transaction IDs on restart. No persistence is implied. Reset drains admitted writes and isolates the new transaction cache.
- A declaration alone no longer selects an automatic payload or removes obstacles. Whole-arm and swept clearance can return `unknown` with `unverified_payload` when a declaration is unresolved. Only exclusive measured ownership supports automatic self-exclusion. Space occluded by the payload remains unobserved. Geometry supplied explicitly for a hypothetical query remains local to that query.
- Snapshot acquisition fixes the version. Pin retained evidence separately for long operations. The current write keyword is `transaction_id`.

### 4.2 Proposed SDK

The following inventory is a design for migration. The receivers correspond to independently selectable resources. A client selects a service, a scene selects an evolving world, a snapshot selects one version, and a stream owns a subscription. Producers supply what they can observe or explicitly declare. The service owns fusion, association and inference. Queries on a snapshot share a cursor automatically, including queries used by a human viewer.

| Receiver | Proposed public operations | Inputs and result |
|---|---|---|
| `SceneClient` | `in_process(service)`, `connect(url, *, timeout_s: float = 30.0, use_shm: bool | None = None)`, `health()`, `list_scenes()`, `open_scene(scene_id=None, spec: SceneOpenParams | None = None)`, `get_scene(scene_id)`, `close()` | Factories return a client. Health and listing return service metadata. Open and get return a scene handle. For a caller-supplied scene ID, open atomically creates or attaches by default. Concurrent calls and retries attach to the same live scene without reapplying creation settings. The closed if_exists policy also supports error for strict creation. Omit the ID to allocate a new scene, or use get for lookup with a missing-ID error. Closing releases the connection. |
| `Scene` | `observe(observations, *, mode=IngestMode.FULL) -> ObservationReceipt` | A producer publishes a nonempty batch of typed observations. A camera frame, a robot reading, or several synchronized samples can form a batch. Each sample identifies its source, clock and time. Samples from independent producers may arrive separately. An effector reading identifies the robot and effector. The producer need not know what the effector holds. The receipt gives the published cursor and observation references. FULL retains submitted frames subject to retention limits. TRACK is valid only for batches containing frames and makes no keyframe retention promise. |
| `Scene` | `configure(spec)`, `annotate(annotation)`, `update_region_memory(spec)` | Configuration declares robot, receptacle or fixture geometry. An annotation assigns a name or identifies an entity or surface point in a referenced observation. Region memory operations merge or clear retained observations. A caller choosing a measured baseline supplies its observation reference in the comparison or region-memory operation. Geometry registration alone never selects an exposure as a baseline. |
| `Scene` | `snapshot(cursor=None)`, `pin(cursor, *, label=None)`, `unpin(cursor)`, `pinned_cursors()`, `reset(spec: SceneResetParams | None = None)`, `destroy()` | Snapshot returns a read handle. Pinning protects eligible retained evidence until release or reset. Pin listing returns cursors. Reset starts an epoch. SceneResetParams is a closed record for expected_cursor, reason, epoch_transform_4x4 and preserve_fixtures with the v0.13 defaults. Destroy removes the shared scene. Lifecycle mutations return receipts. |
| `Scene` / `ChangeStream` | `scene.subscribe(from_cursor=None)`, `stream.read(*, timeout_s=None)`, iteration, `stream.close()` | A cursor starts replay immediately after that revision. Omission starts at the head captured on subscription. A zero timeout polls, a positive timeout bounds the wait, and None waits until a change or closure. A timeout returns an empty batch at the last delivered cursor. Iteration yields successive event batches. Each batch carries a resume cursor. History loss or epoch reset signals that a new snapshot is required. |
| `Snapshot` | `evaluate(claim) -> ClaimReceipt`, `find(pattern) -> MatchReceipt[T]` | Evaluate a proposition about this world, including an existential or temporal claim. Find the supported values for one open role of type T and report whether the enumeration is complete in the specified domain. See §4.3. |
| `Snapshot` | `observe_roi(camera_id, spec=None)`, `backproject_depth(pixels)`, `intersect_plane(rays, plane)`, `surface(selection=None)`, `camera_views()`, `project(camera, spec=None)` | Return measured image regions, points, plane intersections, surface samples, view metadata or calibrated projections. Geometry carries frame, units, validity and provenance. Ray-plane intersections retain the assumed plane. Surface selection can identify a picked vertex. |
| `Snapshot` | `propose_contacts(entity_id, spec=None)`, `propose_placements(region_id, spec=None)`, `check_clearance(motion)` | Return ranked geometric candidates or a tri-state verdict over a supplied sweep. Explicit gripper/footprint overrides are hypotheses local to the request. Reachability decisions and trajectory synthesis belong to the driver or planner. |
| `Snapshot` | `measure(spec)`, `align_frame(frame, spec=None)`, `diff(before, spec=None)` | Return calibrated measurements (including articulation, foreground, precision features and mating alignment), an estimated frame alignment or scoped change since an earlier cursor. The receiving snapshot supplies the terminal cursor. |

The read-only properties are `Scene.scene_id: str`, `Scene.cursor: SceneCursor` (current head) and `Snapshot.cursor: SceneCursor` (fixed at acquisition). Evidence and configuration writes in the first two Scene rows accept the common keyword-only arguments `expected_cursor: SceneCursor | None = None` and `request_id: str | None = None`. A stale expected head raises `RevisionConflict`. Retry lookup for a supplied ID is scoped to the scene epoch and runs before the expected-head check. An exact retry returns the original receipt. Reusing the identifier with different evidence, including its provenance, is a conflict. An observation batch is published atomically. Atomic publication establishes visibility together. Time alignment still depends on sensor clocks and exposure timestamps. Independent producers can publish separately. The producer's observe call is the publication boundary.

A snapshot binds a version once. Acquiring one does not implicitly pin large RGB-D buffers. An evicted snapshot raises a revision conflict. A retained snapshot with missing observation data yields the documented unavailable or unknown outcome for the requested evidence. A query must never silently substitute HEAD. A live controller can compare its decision cursor with the latest scene cursor before acting.

### 4.3 Result contracts and migration

A caller chooses the operation by the answer it needs. `Snapshot.evaluate(claim: Claim) -> ClaimReceipt` accepts a closed proposition. Its `status` is `supported`, `refuted` or `unknown`. `Snapshot.find(pattern: Pattern[T]) -> MatchReceipt[T]` accepts a predicate with one typed open role. Its return type is the tagged union `CompleteMatches[T] | PartialMatches[T]`. The complete variant exposes `matches` and certifies that they exhaust the requested domain. The partial variant exposes `known_matches` and a machine-readable `partial_reason`. It permits additional or unidentified members. Both receipts expose their typed `scope` (predicate, bound roles and search domain), cursor and evidence references. Limited sensor coverage can make a result partial. It cannot silently narrow the requested domain to the visible region. Each identified match retains its provenance and the same entity identity in either variant.

| Question | Proposed call on the same snapshot |
|---|---|
| Is A held? Which entities are held? Is anything held? | `evaluate(Holds(eff, a))` · `find(Holds(eff, ENTITY))` · `evaluate(Exists(Holds(eff, ENTITY)))` |
| Is A in the tray? Which entities are in it? Is anything in it? | `evaluate(Inside(a, tray))` · `find(Inside(ENTITY, tray))` · `evaluate(Exists(Inside(ENTITY, tray)))` |
| Is A a cup? Which entities are cups? What categories are supported for A? | `evaluate(Category(a, "cup"))` · `find(Category(ENTITY, "cup"))` · `find(Category(a, CATEGORY))` |
| What is present? What names have been assigned to A? | `find(Present(ENTITY))` · `find(AssignedName(a, NAME))` |
| Has A remained held since the reference observation? What changed in that interval? | `evaluate(Retained(eff, a, since=before))` · `diff(before)` |

For a nonzero interval, `Retained` supports continued holding at the resolution of the recorded observations. ES checks the same target and effector across adjoining synchronized measurements of bilateral contact and relative pose, including an interior observation. A partly visible target can supply the tracked surface while the fingers occlude the pads. The receipt identifies the sensor clock, time interval and largest sample gap. A measured separation within the interval refutes retention even if the same object is subsequently reacquired. Missing links or a break in sampling cadence leave the interval unknown.

`ENTITY`, `CATEGORY` and `NAME` denote public typed projection markers. `Exists` binds the open role of a pattern and produces a claim. Predicate constructors are immutable data with documented argument roles. The SDK publishes closed variants and typed signatures for each supported projection. Entity reference equality includes scene, epoch and entity ID. Predicate constructors validate argument roles at runtime, including the distinction between an entity reference, effector reference and display name. The snapshot supplies the terminal revision for temporal claims. Property values preserve units, reference frames and observation times as appropriate. Predicates distinguish assigned names, observed text and estimated categories. Names and categories can match multiple entities.

The following outcomes must agree for a given snapshot and predicate domain. The domain of `Holds(eff, ENTITY)` includes physical payloads whose identities have yet to be established.

| What the scene establishes | `evaluate(Holds(eff, a)).status` | `evaluate(Exists(Holds(eff, ENTITY))).status` | `find(Holds(eff, ENTITY))` |
|---|---|---|---|
| A accounts for the entire payload in scope | supported | supported | [A], complete |
| A is held, further items may be hidden | supported | supported | [A], partial |
| Something is held, its identity is unresolved and A is possible | unknown | supported | [], partial |
| Effector is observed empty | refuted | refuted | [], complete |
| Occupancy and identity are unresolved | unknown | unknown | [], partial |

Each returned match supports its corresponding bound proposition. A complete search refutes membership for an in-domain value it omits. A partial search alone cannot establish that an omitted value is absent. A bound proposition may still be refuted independently, for example when A is observed elsewhere. A cursor outside retained history raises a revision conflict. An unknown verdict belongs to a valid snapshot.

- **Candidates** bind the scene cursor, entity, pose and frame convention, tool geometry, contact envelope and certified contact region. The region identifies the measured target surface the tool is expected to touch within that envelope. Certification requires evidence at the bound cursor attributing that surface to the target. If attribution is unresolved, that candidate's certification is `unknown` and the receipt identifies the missing evidence. A `ready` proposal receipt requires a certified best candidate. Checking its certified pregrasp-to-grasp segment with the same cursor, geometry and clearance parameters must reproduce the certified `clear` result. The binding remains immutable when another caller requests a different gripper opening.
- **Terminal clearance** may exclude a voxel for intended tool contact only if it belongs to that candidate's certified contact region. All other occupied voxels, including other parts of the target within the envelope, stay in the collision check. A measured collision with an independent obstacle yields `blocked`. An object can occupy empty jaw space without intersecting the swept tool. The rest of the trajectory and any carried geometry remain in scope. The receipt identifies the motion and geometry checked and discloses exclusions and missing coverage. For a bound sweep, `attachment_dependent` distinguishes an unresolved intended-surface attribution from an independently witnessed obstruction. A finger-margin collision with material of unresolved attribution still blocks travel. A transit, palm, wrist, payload, solid penetration or independent-object witness makes that block independent of attachment.
- **Migration from v0.13** moves reads and geometric viewer operations onto the snapshot and event delivery onto the stream. Both frame ingestion and robot updates migrate to observation batches. Tracking uses the documented frame retention mode. Robot declarations and operator lifecycle reports retain attribution as inputs. Legacy held bindings must not migrate as verified holding. Typed temporal claims migrate to evaluate. Descriptive changes migrate to diff. Caches may speed up reads while preserving the meaning of an already issued result.

The v0.13 HoldEntity and ReleaseEntity reports migrate as attributed operational declarations through annotate. Retain who reported the binding, the entity and effector, the source revision or time, and the sequence of reports. A release ends the reported binding. Either report alone leaves physical holding or emptiness unresolved. RelocateEntity and LifecycleUpdate likewise retain their origin as reports. Existing transaction_id values map to request_id when retrying the same write across the migration boundary. Preserve the deduplication record and original receipt for the supported retry window.

Each physical predicate and projection must document what suffices to exhaust its domain. For a payload, complete requires that the whole carried set is accounted for, including the possibility of unidentified members. Recognizing A alone supports membership. Any unresolved additional payload makes the enumeration partial. Implement and test both complete cases (empty and exactly A) and the partial cases against independent observations. An engine that cannot establish exhaustion must return partial with a reason; a missing positive acceptance case remains an implementation gap. Completeness is specific to the evidence at a revision. Repeating a read at that revision cannot make it complete, and later observations may leave the same ambiguity. A controller requiring an exhaustive answer must handle a persistent partial result.

Example acceptance scenarios for the implementation review are two independent producers with late FK, a planner reading one revision across concurrent writes, a grasp of B when A was commanded, an occluded possible payload, and two clients proposing different jaw geometries at the same cursor. For each, check the returned status, evidence scope, cursor and failure behavior through both embedded and daemon entry points.

### 4.4 Extractable API reference

Use the shipped Layer-0 types and public Python declarations as the source for the API reference. Each public class, factory, property, method and union variant needs an annotated signature and a docstring describing effects, units and frames, defaults, cursor semantics, return fields and failure conditions where applicable. Include nested candidate, claim, evidence and clearance value types where callers rely on their fields. Keep arbitrary diagnostic metrics outside the typed decision contract.

During packaging, extract a versioned machine-readable manifest and render the API reference from that manifest. Include receiver, member kind, positional/keyword parameters, types, defaults, legal enum values, union variants, result schema, errors, SDK version and wire compatibility. Include the predicate roles, allowed projections and their result types in the manifest. Exercise discovery against installed package exports, including class methods (`connect`, `in_process`) and properties. Compare the manifest with the previously supported version and replay representative calls across client/service versions. A change of physical meaning requires explicit version or capability negotiation even when a signature stays the same. The current `describe_surface()` extracts errors, declared unions, receipt fields and predicate roles with their allowed projections. Diagnostic mappings and physical evidence completeness still require the contracts in §4.3. Generate the reference from the spec extracted from the same release artifact.

The project homepage links to an **API** page at the site-relative path `api/`. The site build renders that page from the extracted API spec and displays its SDK and protocol versions. Publish the corresponding machine-readable spec alongside the page. CI builds the `project-page-api-overlay` artifact against the installed wheel. It contains the existing project homepage with its API link, `api/index.html` and `api/api-spec.json`. Merge these three files into the site staging directory when releasing the project page.

---

## 5. MVCC Spatial State Model, Cursors & Retention

### 5.1 `SceneCursor`, Atomic Version Boundary & Two-Level Cursor Semantics

Every committed mutation increments `revision` monotonically within an `epoch`:

```text
SceneCursor(scene_id: str, epoch: int, revision: int)
```

- **Atomic MVCC Version Boundary (`SpatialSnapshot`)**: Every snapshot immutably pins (`MappingProxyType` / frozen tuples / read-only NumPy arrays):
  - **Core 3D/4D & robot state**: `entity_poses`, `entity_states_3d`, `entity_lifecycles`, `entity_tracks_4d`, `affordance_anchors`, `surfaces`, `semantic_views`, `robot_specs`, `robot_states`.
  - **Workspace, placement, binding & fixture registries**: `regions`, `receptacles`, `region_baseline_heightfields`, `region_interiors`, `bound_entities`, `prismatic_baselines`, `revolute_baselines`.
  - **Consequence**: Pre-registration cursors never observe later-registered receptacles, fixtures, or entity bindings; pre-move cursors retain exact historical receptacle placement geometry while HEAD serves updated geometry; every mutation advances `revision += 1`, honors `expected_cursor` CAS, and emits watcher events.
  - **Scope still outside `SpatialSnapshot`**: Epoch-scoped fallback/archive metadata (`_aux_region_cursor_baselines` bounded cross-revision baseline archive, `_aux_baseline_clusters`, standalone non-runtime `_aux_view_records`, and cached `_aux_workspace_bounds_xy_m`) remain on `SceneStore` (tracked in Section 10.1).
- **`epoch`** increments on `reset()` (or epoch-breaking world relocalization). Cursors from older epochs fail closed with `RevisionConflict` (or `resnapshot_required=True` on watchers).
- **Two-Level Cursor Kinds** on every `SpatialSnapshot`:
  - `cursor_kind = "full_observation"`: Produced by `ingest_frames` (full RGB-D + depth pool + optional entity graph / clearance field). Eligible for `pin_cursor()`.
  - `cursor_kind = "ephemeral_substep"`: Produced by lightweight updates (`track_step(TrackConfig(fast=True))`, `update_robot`, `bind_entity`, `update_entity`, `upsert_receptacle`, `upsert_fixture`). Advances `revision` cleanly without duplicating megabytes of depth frames, while carrying an **O(1) `last_full_observation_cursor` pointer** so depth- and clearance-dependent queries deterministically pair the substep's state with its exact backing depth revision (no OBB-vs-depth skew, no linear history scan).

### 5.2 Read Consistency Modes & Eviction Semantics

Single-version v0.14 reads support the following consistency modes. Temporal comparisons take explicit before/after cursors.
1. **Latest (default)**: Reads atomic HEAD snapshot.
2. **Strict HEAD assertion (`expected_cursor=cur`)**: Fails fast with `RevisionConflict` (HTTP 409) if HEAD has advanced or reset.
3. **Historical time-travel (`at_cursor=past_cur`)**: Reads the retained `SpatialSnapshot`, `VerifiedDepthBuffer`s, and `ClearanceField` version at `past_cur`. If `past_cur` has been evicted from `SceneStore`'s snapshot ring **or** its backing RGB-D views have been evicted from `rgbd_pool`, explicit historical `at_cursor` queries (`snapshot`, `entities`, `query_pixels`, `observe_roi`, `check_clearance`, `propose_contacts`, `propose_drop_slots`, `query_articulation`, `verify`) fail closed with `RevisionConflict` — never silently falling back to HEAD. Cross-time delta checks (`verify(RelocationCheck | LiftEvacuationCheck)` and `changes(roi=RoiChangeQuery)`) raise `RevisionConflict` if `before_cursor`'s snapshot was evicted and return `occluded_unknown` / `unavailable` (`evicted_rgbd_views_for_cursor`) if only its backing RGB-D frames were evicted.

### 5.3 Memory Bounds, Pinning & Eviction Boundary

Long-running robot sessions require bounded memory without breaking long-horizon action verification (`before_cursor -> after_cursor`):
- **`SceneStore` snapshot history**: Bounded by `_max_retained_snapshots` (default 256; LRU eviction skipping `_pinned_revisions` and the scene baseline snapshot).
- **`VerifiedDepthBuffer` pool (`spatial_runtime/rgbd_pool.py`)**: Content-deduplicated by observation hash (`depth_mm` uint16 + calibration metadata), bounded by `max_retained_rgbd_revisions`, `max_retained_rgbd_bytes`, and `max_retained_rgbd_window_ns`, with refcount pinning.
- **`ClearanceField` snapshots**: Bounded version ring (`max_retained_versions`), pinned alongside cursors.
- **Milestone Pinning (`scene.pin_cursor(cur, label=...)`)**: Protects full-observation cursors (e.g. `"episode_start"`, `"pre_action"`) across snapshot, RGB-D pool, and clearance-field eviction until explicitly unpinned or scene reset. `ephemeral_substep` cursors cannot be pinned.
- **Idempotency (`transaction_id`)**: Per-scene 512-entry bounded cache + `_InFlightTx` deduplication keyed by `(transaction_id, epoch)` with SHA-256 content digest validation (replaying the same `transaction_id` with different payload raises `InvalidRequestError`; duplicate concurrent requests await and receive a deep copy of the original receipt).

---

## 6. First-Class Geometric Robot Model (The Geometry-vs-Kinematics Seam)

EvidenceScene models operating robot(s) as **first-class MVCC geometric citizens** inside `SpatialSnapshot` (`robot_specs`, `robot_states`) while keeping URDF parsing and IK strictly outside:

1. **Static Hardware Morphology (`RobotSpec` / `EffectorSpec`)**: Registered once through `open_scene(scene_id, SceneOpenParams(robot=...))` or via `scene.writer.upsert_robot(...)`. Carries `tool_capsules_local`, jaw dimensions (`max_jaw_width_m`, `open_jaw_span_m`, `finger_thickness_m`, `finger_pad_length_m`, `wrist_to_tcp_m`), and optional advisory coarse reach hints.
2. **Dynamic Frame-Synced Kinematics (`RobotState` / `EffectorState`)**: Committed atomically inside `ingest_frames(..., robot_state=...)`, `track_step(..., robot_state=...)`, `update_region_memory(params, frames, robot_state=...)`, or at high rate via `scene.writer.update_robot(...)`. Uses explicit `UNSET` sentinel semantics so partial updates preserve unmodified fields while `None` explicitly clears optional fields.
   - **Per-arm geometry attribution**: Multi-arm robots carry per-arm `EffectorState.link_capsules_world` alongside optional shared-base `RobotState.link_capsules_world` (tagged `owner_role="base"` or explicit `effector_id`); multi-robot cells register distinct `robot_id` entries (`arm_left`, `arm_right`, ...).
   - **Per-geometry sync timestamp discipline**: Each effector's `link_capsules_world` and top-level `RobotState.link_capsules_world` preserve their own sampling provenance (`link_capsules_timestamp_ns` / `link_capsules_clock_id` and `top_level_capsules_timestamp_ns` / `top_level_capsules_clock_id`) across partial merges. Partial `update_robot` / `ingest_frames` calls refreshing only one arm (or non-capsule fields such as `jaw_width_m`) NEVER bump the timestamp of untouched sibling arms' historical capsules. Atomic `ingest_frames`/`track_step` stamps `(observation_ns, clock_id)` onto updated capsules *only* when both `timestamp_ns` and `clock_id` were omitted; explicit caller timestamps/clocks are preserved verbatim. Async `update_robot` supplying non-empty capsules without `(timestamp_ns, clock_id)` explicitly records `(None, None)` rather than inheriting stale timestamps.
3. **v0.13 caller-reported held bindings**:
   - Calling `update_entity(eid, HoldEntity(...))` or `ReleaseEntity(...)` updates both `entity_lifecycles` AND `robot_states[rid].effectors[eid].held_entity_id` in one atomic commit.
   - Updating `EffectorState(held_entity_id=...)` via `update_robot` / `ingest_frames` atomically reconciles `entity_lifecycles`, enforces global single-holder invariants, and supports order-independent bimanual handoff.
4. **Synchronized Robot Self-Masking & Multi-Arm Ownership (`spatial_runtime/robot_ownership.py`)**:
   - **Per-component FK-vs-RGB-D clock & skew verification**: Before any robot link capsule may exclude RGB-D depth pixels (`ingest_frames`, `SweptPathQuery`, `CorridorQuery`, `WholeArmTrajectoryQuery`), `evaluate_robot_sync_against_views` verifies every active capsule component (each effector and top-level group) independently against `clock_id == view.sensor_clock_id` and `|timestamp_ns - view.observation_ns| <= max_robot_camera_skew_ns` (default `100 ms`). Stale, mismatched-clock, or missing-sync components **never** self-mask depth pixels (so real obstacles still evaluate `blocked`), and cause otherwise-clear trajectories involving any stale arm/component to fail closed to `unknown` (`unknown_cause="robot_state_unsynchronized"`, reporting `stale_components` and per-effector sync breakdown) with an actionable `reobservation_hint` until all active arms are refreshed.
   - **Separate Depth Self-Mask vs. Analytic Collision Obstacle Ownership**:
     - `WholeArmTrajectoryQuery` explicitly separates **depth self-mask capsules** (`depth_self_mask_capsules` override, or verified synced queried-arm capsules) from **analytic collision obstacles** (`obstacle_capsules_world` override + all sibling arms' / sibling robots' live `link_capsules_world` + shared base capsules + sibling arms' held-entity OBBs).
     - Whenever a query's verified depth self-mask differs from the cached `ClearanceField`'s snapshot capsules, the query builds an ephemeral cursor-pinned `ClearanceField` using only the verified self-mask capsules.
     - **Continuous 1-Lipschitz segment clearance verification**: Every consecutive pose-slice interval (queried arm links and rigidly carried `held_obb`) is continuously verified against analytic sibling arm capsules, sibling held payload OBBs, and measured occupied voxels via exact capsule-capsule / capsule-OBB / 15-axis SAT OBB-OBB / point-segment clearance with adaptive 1-Lipschitz interval bisection (`min_{u in [u_lo, u_hi]} d(u) >= 0.5 * (d_lo + d_hi - L_sub)`). Well-separated segments prove clear in O(1) with zero extra evaluations at default `step_m=0.025`; interior intersections return `blocked` (`whole_arm_collision_with_sibling_robot`, `whole_arm_collision_with_sibling_payload`, or `whole_arm_collision_with_measured_surface`); and any near-grazing segment whose continuous clearance cannot be mathematically proven within bisection tolerance/budget fails closed to `unknown` (`unknown_cause="unproven_continuous_clearance"`, `reason="whole_arm_continuous_clearance_unproven"`) with an actionable hint.
     - When `check_sibling_arms=True` and any sibling arm or sibling held payload lacks 3D geometry, OR when a multi-arm `RobotState` contains any unattributed top-level `link_capsules_world` without `effector_id` or `owner_role="base"` (even if all effectors already have partial attributed capsules), clear trajectories fail closed to `unknown` (`unknown_cause="missing_sibling_robot_geometry"`, `reason="unattributed_multi_arm_robot_capsules"` or `"missing_sibling_robot_or_payload_geometry"`) with an actionable `reobservation_hint`. Confirmed collisions with attributed obstacles strictly dominate `unknown` (`blocked > unknown > clear`).
     - Both `metrics["capsule_ownership"]` (including `untagged_capsule_counts`, `unsynced_components`) and `metrics["robot_sync_status"]` (including per-effector sync & `stale_components`) are emitted on clearance receipts for auditability.
   - **Honest self-occlusion**: Even when a robot limb is synchronized and excluded from depth hits, excluding pixels along a camera ray never fabricates `"clear"` behind the limb — unobserved volume behind the limb evaluates to `"unknown"` with `self_robot_occluded_sample_count` and a `reobservation_hint`.
   - **Current coverage boundaries**: Cross-clock offset calibration across distinct `clock_id` strings is not modeled (distinct clocks fail closed as unsynchronized); `WholeArmTrajectoryQuery` checks sibling arms at their cursor-pinned snapshot pose (not simultaneous time-varying two-arm swept trajectories); `SweptPathQuery` / `CorridorQuery` enforce FK sync but do not perform analytic sibling-arm checks (`check_sibling_arms=False`); `propose_contacts` / `propose_drop_slots` / `verify` do not yet perform per-query skew-gated `ClearanceField` rebuilds (tracked in Section 10.3–10.4).
5. **Pure-Geometry Top-K Batch-IK Candidate Contract**:
   - `propose_contacts` treats `entity_id` strictly as an opaque key (zero implicit category-prior lookup; category priors apply *only* when explicitly passed via `prior_label_or_spec_id` or `prior_spec`).
   - Coarse `ReachCapabilitySpec` (`r_vertical_max_m`, `max_approach_tilt_rad`) is strictly **advisory ranking metadata**: geometrically valid candidates beyond `r_vertical_max_m` are annotated `reach_mode="outside_coarse_reach"` (ranked behind `vertical_center`, `vertical_proximal`, and `tilted_approach`) and are **never** deleted or turned into `decision="unreachable"`. Real geometric gates (jaw-width overflow -> `insufficient_grasp_geometry`, neighbor/support collisions -> `blocked`, occluded approach/neighborhood -> `unknown`) remain strictly enforced so downstream URDF-owning drivers filter reachability with exact 6/7-DoF IK and verify whole-arm clearance via `WholeArmTrajectoryQuery`.
   - For a fitting body, ES can certify a lateral approach when the overhead approach lacks evidence. A `ready` candidate requires measured contacts and a clear terminal sweep for the bound tool. A coarse neighborhood with incomplete coverage can be resolved by checking the actual tool solids. When a pad face still lacks evidence, the observation hint locates that face in the world. A diagnostic replay of a blocked candidate preserves its measured patch and collision witness.
   - `propose_drop_slots` emits ranked 2D Minkowski placement slots (retaining optional hard workspace filtering only when callers explicitly pass `reachable_xy_bounds_m` / `reachable_circles_xy_m` or local reach bounds on `EffectorSpec`).

---

## 7. Dual-Resolution Spatial Physics & Epistemic Honesty

### 7.1 Fail-Closed Tri-State Physics Law

Every spatial query in EvidenceScene obeys a strict tri-state ontology:

| State | Physical Meaning | Required Evidence |
| :--- | :--- | :--- |
| **`occupied` / `blocked`** | Positive geometric evidence of a non-excluded physical obstacle, neighbor collision, or sibling arm/payload contact. | Valid calibrated depth pixels / surface samples inside the queried volume (outside verified synced self-robot capsules and explicitly excluded support/goal/held zones), OR analytic capsule/OBB intersection with sibling robot links or sibling held payloads. |
| **`observed_free` / `clear`** | Positive ray-casting evidence that the queried 3D volume is empty and free of sibling collisions. | At least one calibrated camera view sees the query point in-FOV with valid measured depth strictly *behind* the point (`z_meas > z_query + tol`), OR `far_plane_is_free_space=True` on an explicitly calibrated far-plane pixel, AND all required robot FK sync and sibling geometry checks pass. |
| **`unknown`** | Missing, occluded, masked, out-of-FOV, depth-dropout, unsynchronized FK, missing/unattributed sibling geometry, unproven continuous clearance, stale, or evicted evidence. | Default fail-closed state whenever neither `occupied` nor `observed_free` is positively proven. Must attach actionable `reobservation_hint` where applicable (`unknown_cause` distinguishes `robot_self_occlusion`, `foreground_occlusion`, `out_of_camera_fov`, `depth_dropout`, `robot_state_unsynchronized`, `missing_sibling_robot_geometry`, `unproven_continuous_clearance`, etc.). |

### 7.2 Dual-Resolution Architecture (Layer 2A vs. Layer 2B)

- **Layer 2A — Workspace-Scale Volumetric Engine (`volumetric/` → `primitives/`)**:
  - **Pillar 1 (`entity_graph`, `pile_clustering`, `scene_delta`)**: Multi-view 3D OBB graph combining optional 2D mask hints (`hybrid` mode with 3D deduplication against unhinted clusters), deterministic crowded-pile splitting, support/containment edges, and occlusion-honest `SceneStateDiff`. Each published `ObjectState3D` carries `obb_extent_provenance` (`observed_material` or `conservative_inferred_space`) and, when inferred, `obb_extent_underdetermined` plus a `support_hypothesis:...` entry in `provenance_sources`; the observed `height` is not widened, so a support-floor hypothesis is never presented as measured material extent.
  - **Pillar 2 (`clearance_field`, `clearance_primitives`, `whole_arm_clearance`)**: Vectorized tri-state voxel/ray clearance field supporting capsule paths, carried held-object OBBs with rotational lever-arm substepping, terminal goal-radius exclusion, snapshot-tagged self-masking capsules, and continuous 1-Lipschitz whole-arm link-capsule trajectory clearance with exact analytic capsule-capsule, capsule-OBB, and 15-axis SAT OBB-OBB checks against sibling arms, sibling held payloads, and measured voxels (failing closed to `unproven_continuous_clearance` when continuous clearance cannot be proven).
  - **Pillar 3 (`precision_mating`)**: Millimeter-scale bimodal depth isolation (Otsu foreground separation) and feature/mating alignment (`thin_rod`, `bore_hole`, `slot_groove`, `planar_ledge`).
  - **Pillar 4 (`tracking_4d`, `visual_odometry`)**: 30 Hz ROI-projected 4D entity tracking (motion/intruder/mid-flight-drop events) + strictly read-only Schur-complement rank-6 gated RGB-D visual odometry (camera-centered SE(3) Gauss-Newton ICP + SIFT fallback, strict abstain on degeneracy).

- **Layer 2B — Fine Local-ROI Manipulation Grounding (`spatial_relations/` + `affordance/`)**:
  - **Calibrated Pixel & ROI Inspection**: `query_pixels` (inlier-filtered ray + camera-oriented PCA normal + support height) and `observe_roi` (clamped crop + exact crop intrinsics + depth quantiles).
  - **Receptacles & Placement (`receptacles`, `drop_slots`, `containment`, `relocation_stability`, `continuity`)**: Cursor-pinned MVCC receptacles, regions, baseline heightfields, interior memory, and bound entities; 3 mm local heightfields; persistent region memory merging across viewpoints; exact 2D Minkowski wall/obstacle SDF drop-slot synthesis with optimal placement yaw; and cross-time relocation/stability/evacuation/continuity checks.
  - **6-DoF Contact Synthesis (`grasp_pipeline`, `grasp_6dof`, `parts`)**: Pure geometric contact modes (`auto`, `antipodal`, `rim_pinch`, `handle_wrap`, `normal_press`, `planar_push`), opaque `entity_id` handling with explicit-only category priors, advisory non-censoring coarse reach ranking, calibrated mouth-ray hollow verification, standing-shaft parallax correction, 3D open/closed finger-pad table-clearance validation, and neighbor clearance gating.
  - **Articulated Fixtures (`articulation`, `articulation_query`)**: Cursor-pinned MVCC or read-only stateless 3D revolute (edge-on Z-band slab) and prismatic fixture tracking.

### 7.3 Native C11 / SIMD Acceleration & Dual-Mode Parity

`evidencescene/_native.c` (~9.7k lines of portable C11 with runtime `AVX-512` / `AVX2` / scalar dispatch) accelerates hot kernels (RLE mask algebra, planar projection/aggregation, hash-table meshing, RANSAC plane fitting, voxel slot grid, circular aperture fitting, ESTM quantization). `evidencescene/_accel.py` checks ISA tag and `.c` vs `.so` mtime freshness on load.

**Parity Invariant**: Every C11 kernel has a pure-Python/NumPy counterpart. Both native mode and `EVIDENCESCENE_DISABLE_NATIVE=1` must pass the full test suite with identical epistemic verdicts.

---

## 8. Concurrency Model & Lock Hierarchy

Multiple threads concurrently execute slow RGB-D mapping (`ingest_frames`), 30 Hz tracking (`track_step`), VO alignment (`align_vo_frame`), robot updates (`update_robot`), read-only queries (`scene.queries.*`), and SSE watchers (`scene.watcher.*`).

### Strict Lock Acquisition Order (Deadlock Prevention)

Locks MUST always be acquired in strictly increasing rank (never acquire a lower-ranked lock while holding a higher-ranked lock):

1. `SceneService._lock` (`RLock`) — scene registry (`open_scene` / `close` / `list_scenes`).
2. `ManagedScene._tx_lock` (`Lock`) — per-scene `transaction_id` idempotency table and `_InFlightTx` coordination.
3. `EvidenceSceneRuntime` domain locks (`RLock`):
   - `_mapping_lock` (serializes slow mapping commits / rebases)
   - `_vo_lock` (serializes VO reference alignment)
   - `_tracking_lock` (serializes `DynamicTracker4D._memory` mutations)
   - `_lock` (runtime coordination / RGB-D pool / concurrency counters)
4. Leaf state locks (NEVER call back into Runtime/Evaluator/Service while holding these):
   - `SceneStore._lock` (**non-reentrant `threading.Lock`** guarding snapshots, `_published` condition variable, and `_aux_*` tables)
   - `ClearanceField._snap_lock` (`RLock`)
   - `PersistentPlanarSurfaceReconstructor._lock` / `PersistentMultiPlaneSurfaceReconstructor._lock` (`RLock`)

### Compute-Outside-Lock & Optimistic Rebase Pattern
- Heavy compute (3D point cloud fusion, entity graph clustering, VO Gauss-Newton, 4D ROI tracking) runs **outside `SceneStore._lock`** against an immutable base `SpatialSnapshot`.
- Commits use atomic `SceneStore.commit_bundle(...)` with optimistic CAS/rebase so 30 Hz `track_step` never stalls behind slow mapping ticks and preserves concurrent `entity_lifecycles`, `entity_tracks_4d`, and `robot_states` updates.
- All auxiliary mutations (RGB-D pool bookkeeping, baseline dicts, tracker evictions) are staged and finalized strictly **after** `commit_bundle` succeeds (or rolled back cleanly on `RevisionConflict` / validation error).

---

## 9. Contribution & Alignment Checklist

Before adding any API, query, or subsystem to EvidenceScene, verify all seven gates:

1. **Boundary check**: Which scene property, relation, observation or geometric condition does the change represent? Identify its source and the evidence needed to support it. Goal selection and execution belong to the consumer.
2. **Layer & DAG check**: Which layer (`L0`–`L4`) owns this code? Does `python tools/check_arch.py --report-sizes` pass with zero cycles, zero forbidden imports/tokens, and within module line ceilings?
3. **Closed SDK check**: Does it preserve the supported client and wire contracts? For the proposed migration, identify the receiver, typed inputs, result and compatibility impact in Section 4.
4. **MVCC & concurrency check**: Does it honor `expected_cursor` and `at_cursor` cleanly without mutating state during reads or violating the lock hierarchy?
5. **Epistemic honesty check**: What does it return when pixels are occluded, depth is missing, the camera is out-of-FOV, or the cursor is evicted? It MUST fail closed (`unknown` + `reobservation_hint`, or `RevisionConflict`).
6. **Robot geometry check**: Are live self-robot link capsules properly handled (neither causing false `"blocked"` nor fabricating `"clear"` behind occluded limbs)?
7. **Dual-mode verification**: Do both `pytest -q` (C11 native) and `EVIDENCESCENE_DISABLE_NATIVE=1 pytest -q` (pure Python) pass?

---

## 9.1 Generated-Code Consumers Are First-Class

EvidenceScene is consumed by code that no human reviewed: synthesized policies, scripts
emitted by a planner, and anything else that writes against the SDK without reading its
source. Such code is **untrusted code**, and its characteristic failures are not crashes
but *plausible mistakes that happen to be accepted*:

| Failure | Consequence | Required property |
|---|---|---|
| guesses an enum value | a task verb is accepted as geometry | reject at construction, error lists every legal value |
| passes a stale keyword | a kwarg filter drops it; the call silently does nothing | no `**kwargs`; every parameter annotated |
| reads a receipt field that does not exist | `AttributeError` far from the mistake | typed frozen receipts; untyped mappings flagged |
| treats `unknown` as positive | a robot moves into unobserved space | fail closed by default |

Four design properties follow. Designing for a *scenario* is not the same as coupling to a
*codebase*: generated code is a usage mode, and the properties it needs (typed closed
vocabularies, no `**kwargs`, fail-closed verdicts, an enumerable surface) reference
nothing about it. A human writing a controller benefits from them exactly as much, which is
why they belong in the engine rather than in an integration layer.

**1. SDK discovery.** The current `evidencescene.describe_surface()` describes instance methods, vocabularies and protocol dataclasses. The class factories and properties need explicit coverage in the extracted reference described in Section 4.4.

**2. Enum fields fail where the mistake is written.** `contact_mode`, `if_exists`,
articulation `kind`, lifecycle `state` and `fov_status` are validated at spec
construction, and the error names the field and lists every legal value. Natural-language
task verbs (`pour`, `transport_liquid`, `mug_handle`, ...) are never accepted as geometry.
Closed vocabularies live in Layer 0 and are exported, so they are discoverable as data.

**3. No silent no-ops.** No public method accepts `**kwargs`; every parameter is annotated.
A caller that filters unknown keywords cannot mask a stale call into a default-valued one,
because there is no keyword to filter.

**4. Fail-closed is the safety property that makes generated code safe.** A script that
ignores `unknown` gets no motion, not a collision. `tests/test_fail_closed_properties.py`
asserts this as a property over evidence-starved scenes rather than as individual
regressions, and `tests/test_contract_conformance.py` asserts that no declared spec field
is inert and that every Layer-0 type is reachable from the package root.

Where the typed contract stops, it is stated rather than hidden: nested receipt payloads
(`best_candidate`, `approach_clearance`, `metrics`, ...) are `Mapping[str, Any]` produced by
internal verdict dataclasses, and `describe_surface()` reports exactly which fields those
are.

---

## 10. Honest Architectural Audit: Resolved Items, Remaining Limitations & Roadmap (`v0.14 → v1.0`)

Writing an honest architecture specification tracks both resolved contract fixes and remaining structural debts so engineering priorities stay grounded in code reality:

### 10.1 MVCC Registry Boundary & Residual Epoch-Scoped Tables (`CORE RESOLVED · RESIDUAL CLEANUP`)
- **Resolved**: Split the 2,700L `spatial_state.py` monolith into `evidencescene/spatial_state/` (`store.py` 1,580L, `snapshot.py`, `records.py`, `__init__.py`). Promoted `regions`, `receptacles`, `region_baseline_heightfields` (read-only NumPy arrays), `region_interiors`, `bound_entities`, `prismatic_baselines`, and `revolute_baselines` into atomic immutable `SpatialSnapshot` fields with monotonic `revision += 1`, `expected_cursor` CAS, `watcher` events, and fail-closed `RevisionConflict` on evicted historical `at_cursor` queries. Made `align_vo_frame` strictly read-only.
- **Remaining limitations**: Four epoch-scoped helper/archive structures (`_aux_region_cursor_baselines` bounded cross-revision fallback archive, `_aux_baseline_clusters`, standalone non-runtime `_aux_view_records`, and cached `_aux_workspace_bounds_xy_m`) still sit on `SceneStore` outside `SpatialSnapshot`; retiring these requires unifying standalone `SpatialRelationEvaluator` view storage with `rgbd_pool`.

### 10.2 Six Parallel Entity Representations & Five Frame Structs (`HIGH PRIORITY · OPEN`)
- **Reality in code**:
  - One physical object can simultaneously exist across **six** structures: `entity_poses`, `entity_states_3d`, `entity_lifecycles`, `entity_tracks_4d`, `affordance_anchors`, and `bound_entities` — with no unified entity identity registry enforcing referential integrity between them.
  - One calibrated RGB-D frame is translated across **five** distinct structs across layers: `WireFrame` (`protocol`), `CalibratedRGBDFrame` (`primitives`), `RGBDFrameInput` (`spatial_runtime`), `CalibratedCameraObservation` (`spatial_relations`), and `CalibratedViewAdapter` (`volumetric`).
- **Consequence**: Repeated coercion boilerplate, subtle convention mismatches (OpenCV vs OpenGL, `has_rgb`, `far_plane_is_free_space`, `valid_mask` vs `exclude_mask`), and confusing entity-ID semantics when callers mix `ingest_frames`, `bind_entity`, and `track_step`.
- **Target direction**: Standardize on ONE canonical internal frame representation (`CalibratedRGBDFrame` + thin zero-copy views) and ONE unified `EntityRecord` schema in `SpatialSnapshot` composing optional geometry, 4D track, lifecycle, and anchor facets by `entity_id`.

### 10.3 Temporal Skew Between Robot Kinematics (`RobotState`) and Cameras (`SAME-CLOCK PER-COMPONENT GATE RESOLVED · CROSS-CLOCK OPEN`)
- **Resolved**: `spatial_runtime/robot_ops.py` preserves per-effector and top-level capsule sampling provenance across partial `update_robot` / `ingest_frames` merges (partial refreshes never update untouched sibling timestamps), and `spatial_runtime/robot_ownership.py` enforces `clock_id == view.sensor_clock_id` and `|timestamp_ns - view.observation_ns| <= max_robot_camera_skew_ns` (default `100 ms`) per active component across `ingest_frames`, `SweptPathQuery`, `CorridorQuery`, and `WholeArmTrajectoryQuery`. Stale, mismatched-clock, or missing-sync components never self-mask real obstacles and fail closed to `unknown` (`unknown_cause="robot_state_unsynchronized"`) with an actionable `reobservation_hint`.
- **Remaining limitations**:
  - Cross-clock offset/drift calibration across distinct `clock_id` strings (e.g., separate head-camera, wrist-camera, and controller clocks without NTP/PTP alignment) is unmodeled — heterogeneous clock IDs conservatively fail closed as unsynchronized.
  - Non-clearance Layer-2B queries (`propose_contacts`, `propose_drop_slots`, `verify`) still consume `resolve_robot_context` capsules without per-query skew-gated `ClearanceField` rebuilding.

### 10.4 Bimanual / Multi-Robot Ownership & Continuous Clearance in `WholeArmTrajectoryQuery` (`STATIC-SIBLING CONTINUOUS OWNERSHIP RESOLVED · SIMULTANEOUS MOTION OPEN`)
- **Resolved**: `WholeArmTrajectoryQuery` separates verified depth self-masking (`depth_self_mask_capsules` / synced queried arm) from analytic collision obstacles (`obstacle_capsules_world`, sibling arms via `EffectorState.link_capsules_world` or separate `robot_id`s, shared base capsules, and sibling held entity OBBs), continuously verifies every pose-slice interval via 1-Lipschitz adaptive bisection (preventing thin-link tunneling at default `step_m=0.025` and failing closed to `unknown` with `unproven_continuous_clearance` if unproven), returns `blocked` on confirmed cross-arm or cross-payload collisions, and fails closed to `unknown` (`missing_sibling_robot_geometry`) on missing sibling arm/payload geometry or partial unattributed top-level multi-arm capsules while preserving attributed collision priority.
- **Remaining limitations**:
  - Sibling arms and sibling held payloads are collision-checked at their cursor-pinned snapshot pose; simultaneous two-arm time-parameterized trajectory-vs-trajectory clearance (`arm_A(t)` vs `arm_B(t)`) is not yet modeled.
  - `SweptPathQuery` and `CorridorQuery` focus on tool-only sweeps and do not perform analytic sibling-arm checks (`check_sibling_arms=False`), and continuous visibility ray-probing along `WholeArmTrajectoryQuery` still evaluates discrete shell probes at interpolated slices (whereas collision clearance against analytic obstacles and measured occupied voxels is continuously verified).

### 10.5 Category Priors in Geometric Contact Synthesis (`DEFAULT PATH RESOLVED · DATA PACK EXTRACTION OPEN`)
- **Resolved**: `grasp_pipeline.py` no longer falls back to `entity_id` for `ObjectKnowledgeRegistry.resolve(...)`; opaque `entity_id` strings never affect pure-geometry contact synthesis, and category priors run strictly when explicitly supplied via `prior_label_or_spec_id` or `prior_spec` on `propose_contacts` / `query_entity_affordances`.
- **Remaining limitations**: `evidencescene/data/default_affordance_catalog.json` and `ObjectKnowledgeRegistry` remain bundled inside the core package rather than extracted into an optional external data pack.

### 10.6 Residual Scalar IK Caricature on `EffectorSpec` (`CONTACT CENSORSHIP RESOLVED · SPEC DEPRECATION OPEN`)
- **Resolved**: Removed `r_vertical_max_m` candidate deletion and `decision="unreachable"` assertions from `grasp_6dof.py` and `grasp_and_approach.py`. Coarse reach bounds now strictly annotate/rank candidates (`outside_coarse_reach` ranked behind in-envelope/proximal/tilted proposals) while preserving pure-geometry Top-K for downstream exact IK.
- **Remaining limitations**: Legacy coarse-reach fields (`r_vertical_max_m`, `max_approach_tilt_rad`) remain on `EffectorSpec` / `ReachCapabilitySpec` as advisory ranking hints, and `propose_drop_slots` still applies hard geometric filtering when callers explicitly configure `reachable_xy_bounds_m` / `reachable_circles_xy_m` (or local reach bounds on `EffectorSpec`).

### 10.7 ~18,000 Lines (~19%) of Disconnected Legacy Research Modules in `evidencescene/` (`MEDIUM PRIORITY · OPEN`)
- **Reality in code**: Static reverse-dependency analysis shows ~18k lines of v1–v3 research code sitting inside the production `evidencescene/` package with zero callers from `SceneService`, `SceneClient`, or `spatial_runtime`:
  - ~~`evidencescene/tracking/` (11,389L, 24 files, **0 internal importers**)~~ — **RESOLVED**: moved to `benchmarks/tracking/` and removed from the wheel. It also carried two real intra-package cycles that `check_arch.py` could not see, because `tracking` was absent from `STRICT_INTRA_DAG_PACKAGES` and non-strict packages were only cycle-checked on top-level imports. `volumetric/tracking_4d.py` (now 1,438L after splitting out `track_geometry.py` and `track_roi_cluster.py`) and `dynamic_tracking.py` (1,054L, **0 internal importers**) remain.
  - `evidencescene/teleop/` (1,964L), `datasets.py` (706L), `metrics/` (834L), `observability/shadow_pose_owner_ab*.py` (1,285L), `runtime/sam2_gpu_window_overlap.py` (510L), `explore_rgb.py` / `explore_sequence.py` (407L) — imported only by legacy CLI demos or standalone scripts.
- **Consequence**: Inflates maintenance surface, confuses new contributors about which tracker/pipeline is authoritative, and bloats wheel distribution.
- **Target direction**: Either formally extract legacy benchmark/research code into an archival package (or `benchmarks/`), leaving `evidencescene/` strictly focused on the authoritative v0.x spatial state engine and its optional `perception/` adapters.

### 10.8 Dual-Resolution Depth Rescanning & Oversized Core Modules (`MEDIUM PRIORITY · OPEN`)
- **Reality in code**: Layer 2A (`ingest_frames` -> `VolumetricEntityGraph` + `ClearanceField`) and Layer 2B (`propose_contacts`, `propose_drop_slots`, `verify` -> 3 mm local-ROI heightfields) independently rescan the same raw RGB-D buffers without sharing a hierarchical spatial index. While `spatial_state.py` (2,700L) was split into `spatial_state/` (`store.py` 1,580L), several core modules remain near 1,500–2,600 lines (`persistent_static_surface.py` 2,584L, `tracking_4d.py` 1,898L, `receptacles.py` 1,583L, `clearance_field.py` 1,574L, `grasp_pipeline.py` 1,572L, `ingest_pipeline.py` 1,560L, `precision_mating.py` 1,542L).
- **Target direction**: Introduce a shared cached tile/pyramid geometry index per full-observation revision and decompose >1,200-line monoliths along crisp sub-responsibilities.

### 10.9 Single Rigid World Frame & Unmodeled Calibration Covariance (`MEDIUM PRIORITY`)
- **Reality in code**: Every scene assumes a single static `frame_id` with exact caller-provided `world_from_camera_4x4`. Camera extrinsic uncertainty (wrist-camera mounting flex, mobile-base odometry drift, depth noise scaling with $z^2$) is not propagated into clearance margins — `safety_margin_m` is a flat scalar.
- **Target direction**: Support optional per-camera pose covariance / depth-noise models (`sigma_z(z)`) so `ClearanceField` and `propose_contacts` inflate safety margins proportionally to physical measurement uncertainty, plus optional explicit frame-graph transforms for mobile manipulators.

### 10.10 Daemon Production Hardening: Persistence, Scalability & SHM Crash Recovery (`LOWER PRIORITY FOR EMBEDDED / CRITICAL FOR DAEMON`)
- **Reality in code**:
  - `SceneStore` is strictly in-memory: daemon restart wipes all scenes, pinned cursors, receptacles, fixtures, and persistent surfaces (no WAL / snapshot checkpoint / replay).
  - `SceneHTTPServer` uses Python stdlib `ThreadingHTTPServer` (one OS thread per active HTTP request or SSE subscriber, HTTP/1.1 only, zero TLS/authentication — suitable strictly for trusted localhost / Unix domain sockets).
  - POSIX SHM segments created by a client prior to a hard crash (`SIGKILL`) before server attachment can remain orphaned in `/dev/shm` until OS reboot.
- **Target direction**: Add optional deterministic snapshot/WAL serialization for persistent workspace elements (static surfaces, receptacles, fixtures, `RobotSpec`), prefix + TTL-swept SHM leases for crash resilience, and an async/ASGI or gRPC/UDS transport option if multi-client remote deployment scales beyond localhost cells.

---

## 11. Verification & Release Gates

Every change merged to `main` must pass:

```bash
python tools/check_arch.py --report-sizes      # Strict inter+intra DAG, layer purity, line ceilings, anti-cheat guard
pytest -q                                      # Full test suite with C11 / SIMD native kernels
EVIDENCESCENE_DISABLE_NATIVE=1 pytest -q       # Full test suite in pure-Python/NumPy fallback parity mode
```

See [`.github/workflows/ci.yml`](.github/workflows/ci.yml) for multi-version Python (3.10–3.12), wheel build, and clean-venv CLI verification gates.
