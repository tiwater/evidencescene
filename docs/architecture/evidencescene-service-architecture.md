# Architecture Specification: EvidenceScene Stateful Spatial State Service

- **Status**: Authoritative Architecture Specification (v0.13.0 Modular Service Architecture)
- **Guides**: [Python SDK Quickstart](../python-quickstart.md) · [Developer Guide](../v4-developer-guide.md)
- **Date**: 2026-12-07

---

## 1. Fundamental Architectural Positioning

**EvidenceScene (ES) is a Stateful Spatial State Service, NOT a stateless utility library or functional stream transformer.**

Manipulation systems have **multiple asynchronous producers and consumers operating at decoupled rates** over one physical scene:

- **Producers (Write side)**: multi-camera RGB-D drivers (15–30 Hz), fast 4D ROI trackers (30 Hz), asynchronous external 2D/VLM mask or semantic hints (1–3 Hz), robot/skill-runtime lifecycle & contact reports (event-driven), and human operator selections/corrections (interactive).
- **Consumers (Read & Watch side)**: human 3D viewers / teleop consoles (30–60 Hz rendering & picking), planning orchestrators, TAMP planners, and robot agents (on-demand cursor-pinned spatial queries & plan revalidation), and reactive safety monitors (subscribing to `SceneChange` and `DynamicEvent4D` events).

Because of this, pull-style stateless wrappers (such as hiding a private runtime inside a single-consumer `for update in observe_rgbd(camera_stream)` generator) are **architecturally invalid**:
1. They trap authoritative state inside one loop, making multi-producer ingestion, operator edits, and on-demand agent spatial queries impossible.
2. They replace cursor-pinned service queries with dead serialized snapshots.
3. They conflate consecutive camera-frame diffs (`t-1 -> t`) with task-defined action diffs (`before_action_cursor -> after_action_cursor`) and break cross-occlusion persistence.

---

## 2. Dual-Deployment Topology: Embedded Engine + Service Daemon

ES separates **stateful service semantics** from **transport deployment**, sharing one canonical client interface (`SceneClient`) across both modes:

```text
  Camera Drivers (C++/Python)   Human 3D Viewer (Browser/UI)   Robot Agents & Planners
              │                              │                               │
              └──────────────────────────────┼───────────────────────────────┘
                                             ▼
                     Thin Client SDK (`evidencescene.client.SceneClient`)
                  [4 Role Planes: writer | queries | viewer | watcher]
                 Zero heavy server/perception deps (no cv2/scipy/CUDA)
                                             │
                  ┌──────────────────────────┴──────────────────────────┐
                  ▼ (Embedded Mode: Simulators/Tests)                   ▼ (Service Mode: `evidencescene serve`)
           LocalTransport                                        HttpTransport (TCP / Unix Socket)
      (In-process, zero-copy)                                    • RGB-D Ingest: POSIX SHM or raw binary framing
                  │                                              • Queries / Writes: Versioned JSON RPC (/v2/...)
                  │                                              • Watch Stream: Server-Sent Events (SSE)
                  └──────────────────────────┬──────────────────────────┘
                                             ▼
                     Stateful Service Host (`evidencescene.service.SceneService`)
                  • Multi-scene registry (`open_scene` / `list_scenes` / `reset` / `close`)
                  • Bounded per-scene `transaction_id` idempotency window
                  • Single authoritative owner per scene:
                      EvidenceSceneRuntime + SpatialRelationEvaluator + AffordanceAnalyzer
                      backed by ONE MVCC SceneStore (zero split-brain shadow state)
```

### Bandwidth-Aware Transport Rule
- **Embedded in-process (`LocalTransport`)**: Direct reference passing for `CalibratedRGBDFrame` NumPy buffers — zero copy, sub-millisecond overhead (ideal for robot simulators, controllers, and unit tests).
- **Same-host out-of-process (`HttpTransport` over TCP loopback or Unix Domain Socket)**:
  - High-rate RGB-D bundles (`ingest_frames`, `track_step`) use **POSIX Shared Memory (`shm`)** or **length-prefixed raw binary framing (`application/vnd.evidencescene.frames+bin`)** — never base64/text-encoded depth arrays.
  - Queries, operator mutations, and viewer metadata use JSON over HTTP/1.1 (`/v2/scenes/{scene_id}/...`, protocol `es.service.v2`).
  - Watch subscriptions use **Server-Sent Events (`text/event-stream`)** (`GET /v2/scenes/{scene_id}/watch`) and long-poll `wait_for_changes` (`GET /v2/scenes/{scene_id}/changes?wait_s=...`).

---

## 3. Four Orthogonal Service Planes

Every `SceneHandle` (`client.scene(scene_id)` or `client.open_scene(...)`) exposes four role-scoped planes over one authoritative `SceneStore`:

| Plane | Handle | Responsibility | Concurrency & Consistency Contract |
| --- | --- | --- | --- |
| **1. Write / Ingest** | `scene.writer` (10 methods) | First-class MVCC geometric robot registration & kinematics (`upsert_robot`, `update_robot`), calibrated RGB-D ingestion (`ingest_frames` with atomic frame-synced `robot_state`, wide-room adaptive surfels, hybrid entity graph, vectorized 48-capsule self-exclusion, and 3D clearance field), 4D tracking (`track_step` with `TrackConfig(fast=False\|True)`), persistent region memory (`update_region_memory` via `RegionMergeParams\|RegionClearParams`), semantic & world writes (`bind_entity`, `update_entity` via `HoldEntity\|ReleaseEntity\|RelocateEntity\|LifecycleUpdate`, `upsert_receptacle`, `upsert_fixture` via `PrismaticFixtureSpec\|RevoluteFixtureSpec\|ReanchorFixtureSpec`, `select_surface_target`). Milestone pinning (`pin_cursor`, `unpin_cursor`, `pinned_cursors`) lives exclusively on `SceneHandle`. | Atomic `SceneStore` commits (`revision += 1`) with bidirectional `RobotState.held_entity_id ↔ entity_lifecycles` sync, two-level cursor metadata (`cursor_kind ∈ {"full_observation", "ephemeral_substep"}` + O(1) `last_full_observation_cursor`), optional `expected_cursor` optimistic concurrency (CAS -> `RevisionConflict`), and optional `transaction_id` idempotency window. |
| **2. Query** | `scene.queries` (12 closed methods, zero `**options`) | Strictly read-only, lock-free spatial queries auto-resolving cursor-pinned MVCC `RobotSpec`/`RobotState`: `snapshot`, `entities`, `query_pixels`, `observe_roi`, `align_vo_frame`, `changes` (`roi=RoiChangeQuery(...)`), `check_clearance` (bare `waypoints` \| `SweptPathQuery` \| `CorridorQuery` \| `ToolTipQuery` \| `WholeArmTrajectoryQuery`), `propose_contacts` (pure geometric `contact_mode` + per-query `keep_upright`/`max_tilt_rad`, Top-K batch-IK candidates), `propose_drop_slots` (1–2 arg ergonomics + `DropSlotQueryParams`), `query_articulation`, `verify` (8 typed `VerificationCheck` specs), and `measure_precision` (`ForegroundQuery \| PrecisionFeatureQuery \| MatingAlignmentQuery`). | Strictly read-only & lock-free against immutable `SpatialSnapshot` & retained `VerifiedDepthBuffer`. Depth-dependent queries resolve depth/clearance O(1) via `last_full_observation_cursor`. Every query returns a pure frozen Receipt dataclass (`cursor`, `status`, `.to_dict()`) and supports **latest**, **`at_cursor`** (historical MVCC time-travel; evicted -> fail-closed `RevisionConflict`), or **`expected_cursor`** (strict HEAD assertion -> `RevisionConflict`). |
| **3. View / Human** | `scene.viewer` (6 methods) | Decoupled human visualization & interactive picking data: `snapshot`, `surfels`, `surface_target_view`, `views_metadata`, `project_active_entities`, `observe_roi`. | Independent read cadence; identical `cursor` guarantees geometric & relational agreement with `scene.queries`. Operator actions flow back through `scene.writer`. |
| **4. Watch / Events** | `scene.watcher` (3 methods) | Reactive change and physical-event streaming: `changes_since`, `wait_for_changes`, `watch`. | Emits contiguous `SceneChange` records + revision-scoped `DynamicEvent4D` events; signals `resnapshot_required=True` on epoch reset or history eviction; wakes cleanly on scene close / server shutdown. |

---

## 4. Strict Package & Submodule Layering (`tools/check_arch.py`)

`tools/check_arch.py` enforces **both inter-package and intra-package acyclic DAGs**, strict layer purity, and per-module line-count ceilings on modularized core packages:

| Layer | Package (Submodules / Ceiling) | Allowed Internal Imports | Forbidden Dependencies |
| --- | --- | --- | --- |
| **L0: Wire Contracts** | `evidencescene.protocol/` (9 mods, ≤1,600L: pure-stdlib `robot.py`, `requests.py`, `queries.py`, `receipts.py`) | *(none)* | `cv2`, `scipy`, `torch`, `PIL`, `numpy` (except `frame_wire`), all server/perception modules |
| **L1: Thin Client** | `evidencescene.client/` (3 mods) | `client`, `protocol` | `cv2`, `scipy`, `torch`, `PIL`, `service`, `spatial_runtime`, `spatial_state`, `spatial_relations`, `volumetric`, `surface`, `tracking`, `affordance` |
| **L2A: Leaf Primitives & Volumetric Engine** | `primitives/` (`-> _accel`), `volumetric/` (13 mods, ≤2,000L: `graph_types`, `geometry_ops`, `standing_and_rgb`, `pile_clustering`, `scene_delta`, `entity_graph`, `clearance_primitives`, `clearance_field`, `whole_arm_clearance`, `precision_mating`, `tracking_4d`, `visual_odometry`) | `primitives -> _accel`; `volumetric -> primitives` (zero intra-package cycles) | all higher state/service subpackages |
| **L2B / L3: Stateful MVCC Core & Manipulation Grounding** | `observability/`, `surface/`, `tracking/`, `spatial_state`, `contact_verification`, `spatial_relations/` (13 mods, ≤1,600L), `affordance/` (9 mods, ≤1,600L), `spatial_runtime/` (11 mods, ≤1,600L) | Strict inter+intra DAG; zero-breaking same-name package façades (`__init__.py`) | cycles, `benchmarks`, `examples`, `tests`, `tools`, downstream consumer repos |
| **L4: Service Host** | `evidencescene.service/` (6 mods: `scene_service`, `http_server`, `_coercion`, `_query_dispatch`, `_write_dispatch`) | `protocol`, core state & perception layers | `benchmarks`, `examples`, `tests`, `tools`, downstream consumer repos |

### Dual-Resolution Geometry Principle (Layer 2A vs. Layer 2B)
- **Layer 2A (`volumetric/`)** operates at workspace scale (centimeter voxel OBB graphs, zone-tagged residuals, tri-state swept clearance, 48-capsule robot self-exclusion, 30 Hz 4D tracking & Schur VO) with zero dependency on `SceneStore`.
- **Layer 2B (`spatial_relations/` + `affordance/`)** operates over `SceneStore` using tight 3 mm local-ROI heightfields projected into calibrated views for fine manipulation geometry (`rim_pinch`, standing-shaft parallax, reach-aware Stage A/B finger-pad validation, cavity drop slots, and receptacle stability).

### Two-Level MVCC Cursor Model
Every committed `SpatialSnapshot` records `cursor_kind` (`"full_observation"` vs. `"ephemeral_substep"`) and an O(1) `last_full_observation_cursor` pointer. High-frequency pose substeps (`track_step(TrackConfig(fast=True))`, `bind_entity`) advance `revision` cleanly without duplicating depth buffers, while depth- and clearance-dependent queries (`propose_contacts`, `propose_drop_slots`, `ClearanceField` neighbor checks) resolve depth deterministically via `last_full_observation_cursor` (zero OBB-vs-depth skew, zero linear history walks).

In addition, `evidencescene/__init__.py` uses PEP 562 lazy attribute loading (`__getattr__`) so importing `evidencescene.protocol` or `evidencescene.client` never pulls in heavy server/perception dependencies.

---

## 5. Preserved Architectural Invariants

All core EvidenceScene invariants remain strictly enforced across both embedded and daemon deployments:
- **Zero VLM / LLM / Simulator / Benchmark Coupling** inside `evidencescene`.
- **Single Authoritative `SceneStore` per Scene**: Including epoch-scoped articulation baselines (`_aux_prismatic_baselines`, `_aux_revolute_baselines`) that clear atomically on bare `reset()` while supporting explicit SE(3) rigid persistence across VO/base-move epoch transitions (`preserve_fixtures=True` / `epoch_transform_4x4`).
- **Zero Unobserved-State Fabrication**: `occupied`, `observed_free`, and `unknown/occluded` remain strictly distinct; evicted historical cursors fail closed (`RevisionConflict`, HTTP 409).
- **Zero Actuation Ownership**: Read-only verdicts and optional `ReobservationHint` only; `hardware_approval` remains unconditionally `False`.
