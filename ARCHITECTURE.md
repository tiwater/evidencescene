# EvidenceScene Architecture Specification (`v0.13.0`)

> **Status**: Authoritative Architecture & Alignment Document  
> **Scope**: System boundaries, layered DAG, MVCC spatial state model, 4-plane SDK contract, concurrency discipline, epistemic guarantees, and **unresolved architectural debts / roadmap to v1.0**.  
> **Companion Docs**: [README.md](README.md) · [Python SDK Quickstart](docs/python-quickstart.md) · [Measured Surfaces](docs/measured-surfaces.md)

This document is the single source of truth for EvidenceScene's design. All contributors, downstream integrators, and autonomous coding agents must align changes against the contracts, boundaries, and roadmap defined here.

---

## 1. Product Positioning & Hard System Boundaries

**EvidenceScene** is an independent, consumer-agnostic, **epistemically honest 4D spatial state engine** for robotics.

It is a **stateful spatial state service**, **not** a stateless camera utility library, **not** a motion planner, and **not** a VLM/LLM agent framework. Real robotic cells have multiple asynchronous producers and consumers running at decoupled frequencies over one shared physical scene:

- **Producers (Write Plane)**: multi-camera calibrated RGB-D drivers (15–30 Hz), fast 4D ROI trackers (30 Hz), robot proprioception / FK link-capsule publishers (50–200 Hz), asynchronous external 2D/segmentation mask providers (1–5 Hz), skill/execution lifecycle reporters (event-driven), and human teleoperation/inspection selectors.
- **Consumers (Query / View / Watch Planes)**: classical TAMP / MoveIt planners, ROS 2 nodes, VLA/RL controllers, teleoperation safety shields, Code-as-Policies (CaP) scripts, human 3D viewers, and reactive event monitors.

### Explicit System Boundary (What IS and IS NOT Inside EvidenceScene)

| Concern | Inside EvidenceScene | Explicitly Outside EvidenceScene (Downstream / Upstream) |
| :--- | :--- | :--- |
| **3D Geometry & Physics** | Calibrated RGB-D backprojection, tri-state occupancy (`occupied` / `observed_free` / `unknown`), volumetric entity OBBs, 3D swept & whole-arm capsule clearance, 2D Minkowski placement slots, 6-DoF geometric contact synthesis, articulated fixture displacement, precision mating geometry, persistent planar/surfel meshes. | Photorealistic rendering, neural radiance fields, generative shape hallucination of unseen backsides. |
| **Robot Representation** | First-class **pure 3D Cartesian geometry** inside MVCC state: static `RobotSpec` (tool capsules, jaw dimensions, coarse reach hints) + cursor-pinned `RobotState` (world-frame FK `link_capsules_world`, `effector_poses_world`, jaw widths, held entity IDs). | URDF/MJCF/SRDF parsing, forward/inverse kinematics (FK/IK), joint-limit/singularity/torque optimization, joint-space trajectory planning, low-level servo/impedance control. |
| **Semantics & Task Intent** | Opaque `entity_id` / `receptacle_id` / `fixture_id` keys, optional caller-supplied 2D masks (`EntityMaskHint2D`), optional explicit caller-supplied physical priors, and pure geometric query flags (`contact_mode`, `keep_upright`, `max_tilt_rad`). | Natural-language task planning, VLM/LLM prompting, MCP/JSON-RPC agent wrappers, task-verb aliases (`"pour"`, `"make_coffee"`), benchmark harnesses or oracle success checks. |
| **Actuation & Safety Authority** | Read-only epistemic verdicts (`clear`, `blocked`, `unknown`, `verified`, `ready`, ...) and actionable `ReobservationHint` viewpoints (`hardware_approval` is unconditionally `False`). | Motion execution, safety PLC certification, e-stop authority, hardware actuation ownership. |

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
                  [4 Orthogonal Planes: writer | queries | viewer | watcher]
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
                       └── ONE shared MVCC `SceneStore` (`spatial_state.py`)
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
  └── evidencescene/spatial_runtime/ (11 mods, ≤1600L)  EvidenceSceneRuntime, ingest_pipeline, rgbd_pool, robot_ops,
                                                        tracking_ops, region_ops, volumetric_queries, verification_ops
            │
Layer 2B (MVCC Store, Manipulation Grounding & Surfaces)
  ├── evidencescene/affordance/         (9 mods,  ≤1600L)  AffordanceAnalyzer, grasp_pipeline, grasp_6dof, articulation, parts, specs
  ├── evidencescene/spatial_relations/  (13 mods, ≤1600L)  SpatialRelationEvaluator, receptacles, drop_slots, geometry, roi_projection,
  │                                                        containment, relocation_stability, continuity, lifecycle, grasp_and_approach
  ├── evidencescene/contact_verification.py (1 mod)        Cross-modal contact / visual-tactile confirmation
  ├── evidencescene/spatial_state.py    (1 mod,   ≤2700L)  MVCC SceneStore, SpatialSnapshot, VerifiedDepthBuffer, records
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

`evidencescene/__init__.py` uses **PEP 562 lazy attribute loading (`__getattr__`)** and exports **only** public SDK entrypoints and Layer-0 specs/receipts — importing `evidencescene.protocol` or `evidencescene.client` never pulls in OpenCV, SciPy, or server modules.

> **Note on secondary / legacy packages**: `evidencescene/` also currently contains `perception/` (optional lazy-loaded SAM 3 and C-Fast-FoundationStereo front-end adapters), plus several disconnected legacy v1–v3 modules (`tracking/`, `dynamic_tracking.py`, `teleop/`, `datasets.py`, `metrics/`, `runtime/`, `explore_rgb.py`, `explore_sequence.py`, `scene_handoff.py`, `spatial_export.py`). See **Section 10.7** for the explicit audit and cleanup plan.

---

## 4. The Four Orthogonal Service Planes (Closed SDK Surface)

Every `SceneHandle` (`client.open_scene(...)` or `client.scene(scene_id)`) exposes a **closed, orthogonal** surface with zero `**options: Any` escape hatches:

| Handle / Plane | Methods | Responsibility & Contract |
| :--- | :---: | :--- |
| **`SceneClient`** | 9 | Connection & scene lifecycle: `in_process`, `connect`, `is_local`, `health`, `list_scenes`, `open_scene`, `get_scene`, `scene`, `close`. |
| **`SceneHandle`** | 8 | Scene identity, pinning & epoch control: `scene_id`, `info`, `cursor`, `pin_cursor`, `unpin_cursor`, `pinned_cursors`, `reset`, `close`. |
| **`scene.writer`** | 10 | **All state mutations** (atomic `revision += 1`): `upsert_robot`, `update_robot`, `ingest_frames`, `track_step`, `update_region_memory`, `bind_entity`, `update_entity` (`HoldEntity \| ReleaseEntity \| RelocateEntity \| LifecycleUpdate`), `upsert_receptacle`, `upsert_fixture` (`PrismaticFixtureSpec \| RevoluteFixtureSpec \| ReanchorFixtureSpec`), `select_surface_target`. |
| **`scene.queries`** | 12 | **Strictly read-only, side-effect-free spatial queries**: `snapshot`, `entities`, `query_pixels`, `observe_roi`, `align_vo_frame`, `changes` (supports `RoiChangeQuery`), `check_clearance` (bare waypoints or `SweptPathQuery \| CorridorQuery \| ToolTipQuery \| WholeArmTrajectoryQuery`), `propose_contacts`, `propose_drop_slots`, `query_articulation`, `verify` (8 typed `VerificationCheck` specs), `measure_precision` (`ForegroundQuery \| PrecisionFeatureQuery \| MatingAlignmentQuery`). |
| **`scene.viewer`** | 6 | **Decoupled human visualization & interactive picking**: `snapshot`, `surfels`, `surface_target_view`, `views_metadata`, `project_active_entities`, `observe_roi` (with optional base64 PNG). Shares the exact same `SceneCursor` as `scene.queries`; user edits flow back via `scene.writer`. |
| **`scene.watcher`** | 3 | **Reactive change & 4D event subscriptions**: `changes_since`, `wait_for_changes`, `watch`. |

### SDK Ergonomics & Output Contracts
1. **Progressive disclosure**: Simple 1–2 argument calls stay flat (`check_clearance(waypoints)`, `propose_drop_slots("tray")`), while advanced physics options are carried in frozen typed algebraic specs (`SweptPathQuery`, `DropSlotQueryParams`, `VerificationCheck`, `PrecisionQuery`).
2. **One canonical cursor & status**: Every mutating or read call returns a frozen Layer-0 `Receipt` dataclass with `.to_dict()`, ONE canonical `cursor: SceneCursor`, ONE canonical `status: str` (never duplicate `cursor`/`scene_cursor` or `status`/`decision` keys), and optional `reobservation_hint` whenever `status == "unknown"`.
3. **Zero hidden side effects on reads**: Query calls (`scene.queries.*`) must never mutate `SceneStore`, receptacle registries, or fixture baselines (e.g., `query_articulation` performs ephemeral inline estimation when re-anchoring without writing to store).

---

## 5. MVCC Spatial State Model, Cursors & Retention

### 5.1 `SceneCursor` & Two-Level Cursor Semantics

Every committed mutation increments `revision` monotonically within an `epoch`:

```text
SceneCursor(scene_id: str, epoch: int, revision: int)
```

- **`epoch`** increments on `reset()` (or epoch-breaking world relocalization). Cursors from older epochs fail closed with `RevisionConflict` (or `resnapshot_required=True` on watchers).
- **Two-Level Cursor Kinds** on every `SpatialSnapshot`:
  - `cursor_kind = "full_observation"`: Produced by `ingest_frames` (full RGB-D + depth pool + optional entity graph / clearance field). Eligible for `pin_cursor()`.
  - `cursor_kind = "ephemeral_substep"`: Produced by lightweight updates (`track_step(TrackConfig(fast=True))`, `update_robot`, `bind_entity`, `update_entity`). Advances `revision` cleanly without duplicating megabytes of depth frames, while carrying an **O(1) `last_full_observation_cursor` pointer** so depth- and clearance-dependent queries deterministically pair the substep's state with its exact backing depth revision (no OBB-vs-depth skew, no linear history scan).

### 5.2 Read Consistency Modes

Every `scene.queries.*` endpoint supports three explicit consistency semantics:
1. **Latest (default)**: Reads atomic HEAD snapshot.
2. **Strict HEAD assertion (`expected_cursor=cur`)**: Fails fast with `RevisionConflict` (HTTP 409) if HEAD has advanced or reset.
3. **Historical time-travel (`at_cursor=past_cur`)**: Reads the retained `SpatialSnapshot`, `VerifiedDepthBuffer`s, and `ClearanceField` version at `past_cur`. If `past_cur` has been evicted from the bounded retention window, fails closed with `RevisionConflict` — never silently falls back to HEAD.

### 5.3 Memory Bounds, Pinning & Eviction Boundary

Long-running robot sessions require bounded memory without breaking long-horizon action verification (`before_cursor -> after_cursor`):
- **`SceneStore` snapshot history**: Bounded by `_max_retained_snapshots` (LRU eviction skipping `_pinned_revisions`).
- **`VerifiedDepthBuffer` pool (`spatial_runtime/rgbd_pool.py`)**: Content-deduplicated by observation hash (`depth_mm` uint16 + calibration metadata), bounded by both window length and byte budget, with refcount pinning.
- **`ClearanceField` snapshots**: Bounded version ring (`max_retained_versions`), pinned alongside cursors.
- **Milestone Pinning (`scene.pin_cursor(cur, label=...)`)**: Protects full-observation cursors (e.g. `"episode_start"`, `"pre_action"`) across snapshot, RGB-D pool, and clearance-field eviction until explicitly unpinned or scene reset. `ephemeral_substep` cursors cannot be pinned.
- **Idempotency (`transaction_id`)**: Per-scene 512-entry bounded cache + `_InFlightTx` deduplication keyed by `(transaction_id, epoch)` with SHA-256 content digest validation (replaying the same `transaction_id` with different payload raises `InvalidRequestError`; duplicate concurrent requests await and receive a deep copy of the original receipt).

---

## 6. First-Class Geometric Robot Model (The Geometry-vs-Kinematics Seam)

EvidenceScene models operating robot(s) as **first-class MVCC geometric citizens** inside `SpatialSnapshot` (`robot_specs`, `robot_states`) while keeping URDF parsing and IK strictly outside:

1. **Static Hardware Morphology (`RobotSpec` / `EffectorSpec`)**: Registered once on `open_scene(..., robot=...)` or via `scene.writer.upsert_robot(...)`. Carries `tool_capsules_local`, jaw dimensions (`max_jaw_width_m`, `open_jaw_span_m`, `finger_thickness_m`, `finger_pad_length_m`, `wrist_to_tcp_m`), and coarse workspace envelopes.
2. **Dynamic Frame-Synced Kinematics (`RobotState` / `EffectorState`)**: Committed atomically inside `ingest_frames(..., robot_state=...)`, `track_step(..., robot_state=...)`, `update_region_memory(RegionMergeParams(..., robot_state=...))`, or at high rate via `scene.writer.update_robot(...)`. Uses explicit `UNSET` sentinel semantics so partial updates preserve unmodified fields while `None` explicitly clears optional fields.
3. **Bidirectional Atomic Held-Entity Sync**:
   - Calling `update_entity(eid, HoldEntity(...))` or `ReleaseEntity(...)` updates both `entity_lifecycles` AND `robot_states[rid].effectors[eid].held_entity_id` in one atomic commit.
   - Updating `EffectorState(held_entity_id=...)` via `update_robot` / `ingest_frames` atomically reconciles `entity_lifecycles`, enforces global single-holder invariants, and supports order-independent bimanual handoff.
4. **Honest Robot Self-Masking**:
   - World-frame `link_capsules_world` (merged across all active robots in `snap.robot_states`) exclude self-robot depth hits during clearance checks and affordance synthesis.
   - Crucially, excluding a robot limb that sits along a camera ray does **not** fabricate `"clear"` behind the limb: if no other unobstructed camera sees behind the robot link, the occluded region evaluates to **`"unknown"`** with `self_robot_occluded_sample_count` and an actionable `reobservation_hint`.
5. **Top-K Batch-IK Candidate Contract**:
   - `propose_contacts` and `propose_drop_slots` emit diverse ranked Top-K pure-geometry 6-DoF candidates so downstream URDF-owning drivers can filter reachability with exact 6/7-DoF IK and verify whole-arm swept clearance via `check_clearance(WholeArmTrajectoryQuery(...))`.

---

## 7. Dual-Resolution Spatial Physics & Epistemic Honesty

### 7.1 Fail-Closed Tri-State Physics Law

Every spatial query in EvidenceScene obeys a strict tri-state ontology:

| State | Physical Meaning | Required Evidence |
| :--- | :--- | :--- |
| **`occupied` / `blocked`** | Positive geometric evidence of a non-excluded physical obstacle or contact. | Valid calibrated depth pixels / surface samples inside the queried volume (outside self-robot capsules and explicitly excluded support/goal/held zones). |
| **`observed_free` / `clear`** | Positive ray-casting evidence that the queried 3D volume is empty. | At least one calibrated camera view sees the query point in-FOV with valid measured depth strictly *behind* the point (`z_meas > z_query + tol`), OR `far_plane_is_free_space=True` on an explicitly calibrated far-plane pixel. |
| **`unknown`** | Missing, occluded, masked, out-of-FOV, depth-dropout, stale, or evicted evidence. | Default fail-closed state whenever neither `occupied` nor `observed_free` is positively proven. Must attach actionable `reobservation_hint` where applicable. |

### 7.2 Dual-Resolution Architecture (Layer 2A vs. Layer 2B)

- **Layer 2A — Workspace-Scale Volumetric Engine (`volumetric/` → `primitives/`)**:
  - **Pillar 1 (`entity_graph`, `pile_clustering`, `scene_delta`)**: Multi-view 3D OBB graph combining optional 2D mask hints (`hybrid` mode with 3D deduplication against unhinted clusters), deterministic crowded-pile splitting, support/containment edges, and occlusion-honest `SceneStateDiff`.
  - **Pillar 2 (`clearance_field`, `clearance_primitives`, `whole_arm_clearance`)**: Vectorized tri-state voxel/ray clearance field supporting capsule paths, carried held-object OBBs with rotational lever-arm substepping, terminal goal-radius exclusion, and whole-arm link-capsule trajectory clearance.
  - **Pillar 3 (`precision_mating`)**: Millimeter-scale bimodal depth isolation (Otsu foreground separation) and feature/mating alignment (`thin_rod`, `bore_hole`, `slot_groove`, `planar_ledge`).
  - **Pillar 4 (`tracking_4d`, `visual_odometry`)**: 30 Hz ROI-projected 4D entity tracking (motion/intruder/mid-flight-drop events) + Schur-complement rank-6 gated RGB-D visual odometry (camera-centered SE(3) Gauss-Newton ICP + SIFT fallback, strict abstain on degeneracy).

- **Layer 2B — Fine Local-ROI Manipulation Grounding (`spatial_relations/` + `affordance/`)**:
  - **Calibrated Pixel & ROI Inspection**: `query_pixels` (inlier-filtered ray + camera-oriented PCA normal + support height) and `observe_roi` (clamped crop + exact crop intrinsics + depth quantiles).
  - **Receptacles & Placement (`receptacles`, `drop_slots`, `containment`, `relocation_stability`, `continuity`)**: 3 mm local heightfields, persistent region memory merging across viewpoints, exact 2D Minkowski wall/obstacle SDF drop-slot synthesis with optimal placement yaw, and cross-time relocation/stability/evacuation/continuity checks.
  - **6-DoF Contact Synthesis (`grasp_pipeline`, `grasp_6dof`, `parts`)**: Pure geometric contact modes (`auto`, `antipodal`, `rim_pinch`, `handle_wrap`, `normal_press`, `planar_push`), calibrated mouth-ray hollow verification, standing-shaft parallax correction, 3D open/closed finger-pad table-clearance validation, and neighbor clearance gating.
  - **Articulated Fixtures (`articulation`, `articulation_query`)**: Read-only stateless or registered 3D revolute (edge-on Z-band slab) and prismatic fixture tracking.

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

1. **Boundary check**: Does this belong in a pure-geometry spatial engine, or is it URDF/IK, VLM semantics, or task-specific orchestration that belongs downstream?
2. **Layer & DAG check**: Which layer (`L0`–`L4`) owns this code? Does `python tools/check_arch.py --report-sizes` pass with zero cycles, zero forbidden imports/tokens, and within module line ceilings?
3. **Closed SDK check**: Does it fit cleanly into the existing 4 planes (`writer` / `queries` / `viewer` / `watcher`) using typed Layer-0 specs and frozen Receipts (no `**options`, no duplicate keys)?
4. **MVCC & concurrency check**: Does it honor `expected_cursor` and `at_cursor` cleanly without mutating state during reads or violating the lock hierarchy?
5. **Epistemic honesty check**: What does it return when pixels are occluded, depth is missing, the camera is out-of-FOV, or the cursor is evicted? It MUST fail closed (`unknown` + `reobservation_hint`, or `RevisionConflict`).
6. **Robot geometry check**: Are live self-robot link capsules properly handled (neither causing false `"blocked"` nor fabricating `"clear"` behind occluded limbs)?
7. **Dual-mode verification**: Do both `pytest -q` (C11 native) and `EVIDENCESCENE_DISABLE_NATIVE=1 pytest -q` (pure Python) pass?

---

## 10. Honest Architectural Audit: Unresolved Tensions & Roadmap (`v0.14 → v1.0`)

Writing an honest architecture specification exposes structural debts that accumulated while capabilities grew rapidly from v0.x prototypes to `v0.13.0`. **These are real, code-verified architectural gaps** that should drive refactoring priorities rather than ad-hoc feature accumulation:

### 10.1 Two-Brain State Split & 16 Unversioned `_aux_*` Side-Tables (`HIGH PRIORITY`)
- **Reality in code**: `evidencescene/spatial_state.py` sits at **2,700 / 2,700 lines** (zero ceiling headroom). While `SpatialSnapshot` gives true immutable MVCC snapshots for 25 fields, `SceneStore` simultaneously carries **16 mutable `_aux_*` dictionaries** (`_aux_regions`, `_aux_receptacles`, `_aux_region_baseline_heightfields`, `_aux_bound_entities`, `_aux_baseline_clusters`, `_aux_prismatic_baselines`, `_aux_revolute_baselines`, `_aux_view_records`, etc.) outside `SpatialSnapshot`.
- **Consequence**: `at_cursor` time-travel is **only partially MVCC**. Queries that read fixture baselines, bound entities, or mutable receptacle metadata can silently mix historical depth frames with HEAD-scoped auxiliary tables.
- **Target direction**: Split `spatial_state.py` into focused modules (`store.py`, `snapshot.py`, `depth_pool.py`, `records.py`) and promote persistent receptacles, fixture baselines, and bound entities into immutable persistent/copy-on-write fields inside `SpatialSnapshot` (eliminating `_aux_*` side-tables altogether).

### 10.2 Six Parallel Entity Representations & Five Frame Structs (`HIGH PRIORITY`)
- **Reality in code**:
  - One physical object can simultaneously exist across **six** structures: `entity_poses`, `entity_states_3d`, `entity_lifecycles`, `entity_tracks_4d`, `affordance_anchors`, and `_aux_bound_entities` — with no unified entity identity registry enforcing referential integrity between them.
  - One calibrated RGB-D frame is translated across **five** distinct structs across layers: `WireFrame` (`protocol`), `CalibratedRGBDFrame` (`primitives`), `RGBDFrameInput` (`spatial_runtime`), `CalibratedCameraObservation` (`spatial_relations`), and `CalibratedViewAdapter` (`volumetric`).
- **Consequence**: Repeated coercion boilerplate, subtle convention mismatches (OpenCV vs OpenGL, `has_rgb`, `far_plane_is_free_space`, `valid_mask` vs `exclude_mask`), and confusing entity-ID semantics when callers mix `ingest_frames`, `bind_entity`, and `track_step`.
- **Target direction**: Standardize on ONE canonical internal frame representation (`CalibratedRGBDFrame` + thin zero-copy views) and ONE unified `EntityRecord` schema in `SpatialSnapshot` composing optional geometry, 4D track, lifecycle, and anchor facets by `entity_id`.

### 10.3 Unchecked Temporal Skew Between Robot Kinematics (`RobotState`) and Cameras (`HIGH PRIORITY`)
- **Reality in code**: `RobotState` carries `timestamp_ns` and `clock_id` (`protocol/robot.py`), and `robot_ops.py` persists them — **but neither `ingest_frames` nor clearance/affordance queries check `|robot_state.timestamp_ns - frame.observation_ns|`**. Furthermore, sensor freshness checks only compare timestamps sharing identical `sensor_clock_id` strings; cross-clock drift/offset between head camera, wrist camera, and robot controller clocks is unmodeled.
- **Consequence**: On physical robots where joint states and RGB-D streams run asynchronously, stale `link_capsules_world` can silently self-mask the wrong 3D region (causing missed obstacle detections or false self-occlusion) with no skew warning or fail-closed `unknown`.
- **Target direction**: Enforce configurable `max_robot_camera_skew_ns` during self-masking (reporting skew metrics and failing closed when robot state lags moving camera observations beyond tolerance), and introduce explicit clock-offset calibration / unified monotonic arrival bounds for multi-clock rigs.

### 10.4 Bimanual / Multi-Robot Self-Collision Blind Spot in `WholeArmTrajectoryQuery` (`HIGH PRIORITY`)
- **Reality in code**: `service/_coercion.py:resolve_robot_context` merges `link_capsules_world` across *all* robots in `snap.robot_states` so observed robot pixels never cause false `"blocked"` verdicts in `ClearanceField`. However, `WholeArmTrajectoryQuery` sweeps one arm's trajectory against that same robot-excluded `ClearanceField` **without re-injecting sibling arms' / sibling robots' live capsules as analytic obstacles**.
- **Consequence**: In bimanual or multi-robot cells, Arm A's planned trajectory is currently NOT checked for collision against Arm B's body!
- **Target direction**: Scope `WholeArmTrajectoryQuery` by `(robot_id, arm_group / excluded_capsule_ids)`: exclude *all* robot capsules from raw depth pixels (preventing double-counting/noisy depth halos), then analytically collision-check the queried arm's swept capsule frames against all *other* active robots/arms' `link_capsules_world` and held OBBs.

### 10.5 Implicit Semantic Priors Inside a Pure-Geometry Engine (`MEDIUM-HIGH PRIORITY`)
- **Reality in code**: `affordance/specs.py` (`ObjectKnowledgeRegistry`) loads `evidencescene/data/default_affordance_catalog.json` and automatically matches substring tokens from `entity_id` (e.g., `"mug"`, `"bottle"`, `"bowl"`) to enforce `"strict"` bounding-box rejection during `propose_contacts`.
- **Consequence**: Opaque user entity IDs unexpectedly trigger hardcoded category heuristics (e.g., naming a handleless 60 mm cylinder `"mug"` can trigger a prior-consistency conflict!). This violates the pure-geometry, opaque-`entity_id` design principle.
- **Target direction**: Make `ObjectKnowledgeRegistry` strictly **opt-in** via explicit caller-supplied `prior_spec` (never implicit substring matching on `entity_id`), and move category catalogs to an optional external data pack / consumer layer.

### 10.6 Residual Scalar IK Caricature on `EffectorSpec` (`MEDIUM PRIORITY`)
- **Reality in code**: Despite the "3D Geometry IN, URDF/IK OUT" principle, `EffectorSpec` and `ReachCapabilitySpec` still expose `r_vertical_max_m` and `max_approach_tilt_rad`, which `grasp_pipeline.py` uses as a hard censorship cut (`decision="unreachable"`).
- **Consequence**: A single scalar cylinder radius poorly approximates real 6/7-DoF arm workspaces (elbow-up vs elbow-down, shoulder offset, wrist singularities) and can prematurely censor valid IK solutions or pass infeasible ones.
- **Target direction**: Deprecate hard-censoring scalar IK proxies on `EffectorSpec`; treat coarse reach bounds strictly as soft ranking scores (or explicit caller-side workspace filter), relying on Top-K pure-geometry candidate emission + downstream exact IK + `WholeArmTrajectoryQuery`.

### 10.7 ~18,000 Lines (~19%) of Disconnected Legacy Research Modules in `evidencescene/` (`MEDIUM PRIORITY`)
- **Reality in code**: Static reverse-dependency analysis shows ~18k lines of v1–v3 research code sitting inside the production `evidencescene/` package with zero callers from `SceneService`, `SceneClient`, or `spatial_runtime`:
  - `evidencescene/tracking/` (11,389L, 24 files, **0 internal importers**) — legacy 6D pose tracker + CUDA multiview registration, completely separate from `volumetric/tracking_4d.py` (1,898L) and `dynamic_tracking.py` (1,054L, **0 internal importers**), resulting in **three parallel trackers** in one repo.
  - `evidencescene/teleop/` (1,964L), `datasets.py` (706L), `metrics/` (834L), `observability/shadow_pose_owner_ab*.py` (1,285L), `runtime/sam2_gpu_window_overlap.py` (510L), `explore_rgb.py` / `explore_sequence.py` (407L) — imported only by legacy CLI demos or standalone scripts.
- **Consequence**: Inflates maintenance surface, confuses new contributors about which tracker/pipeline is authoritative, and bloats wheel distribution.
- **Target direction**: Either formally extract legacy benchmark/research code into an archival package (or `benchmarks/`), leaving `evidencescene/` strictly focused on the authoritative v0.x spatial state engine and its optional `perception/` adapters.

### 10.8 Dual-Resolution Depth Rescanning & Oversized Core Modules (`MEDIUM PRIORITY`)
- **Reality in code**: Layer 2A (`ingest_frames` -> `VolumetricEntityGraph` + `ClearanceField`) and Layer 2B (`propose_contacts`, `propose_drop_slots`, `verify` -> 3 mm local-ROI heightfields) independently rescan the same raw RGB-D buffers without sharing a hierarchical spatial index. Meanwhile, several core modules remain near or above 1,500–2,700 lines (`spatial_state.py` 2,700L, `persistent_static_surface.py` 2,584L, `tracking_4d.py` 1,898L, `receptacles.py` 1,571L, `grasp_pipeline.py` 1,567L, `precision_mating.py` 1,542L, `clearance_field.py` 1,536L).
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
