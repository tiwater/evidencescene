# Architecture Specification: EvidenceScene Stateful Spatial State Service

- **Status**: Authoritative Architecture Specification (v4.5.0 Modular Service Architecture)
- **Extends**: [`docs/architecture/evidencescene-v3.md`](evidencescene-v3.md) & [`docs/architecture/evidencescene-v4-rfc.md`](evidencescene-v4-rfc.md)
- **Date**: 2026-12-07

---

## 1. Fundamental Architectural Positioning

**EvidenceScene (ES) is a Stateful Spatial State Service, NOT a stateless utility library or functional stream transformer.**

Manipulation systems have **multiple asynchronous producers and consumers operating at decoupled rates** over one physical scene:

- **Producers (Write side)**: multi-camera RGB-D drivers (15–30 Hz), fast 4D ROI trackers (30 Hz), asynchronous external 2D/VLM mask or semantic hints (1–3 Hz), robot/skill-runtime lifecycle & contact reports (event-driven), and human operator selections/corrections (interactive).
- **Consumers (Read & Watch side)**: human 3D viewers / teleop consoles (30–60 Hz rendering & picking), planning orchestrators such as SIRA (on-demand cursor-pinned spatial queries & plan revalidation), and reactive safety monitors (subscribing to `SceneChange` and `DynamicEvent4D` events).

Because of this, pull-style stateless wrappers (such as hiding a private runtime inside a single-consumer `for update in observe_rgbd(camera_stream)` generator) are **architecturally invalid**:
1. They trap authoritative state inside one loop, making multi-producer ingestion, operator edits, and on-demand agent spatial queries impossible.
2. They replace cursor-pinned service queries with dead serialized snapshots.
3. They conflate consecutive camera-frame diffs (`t-1 -> t`) with task-defined action diffs (`before_action_cursor -> after_action_cursor`) and break cross-occlusion persistence.

---

## 2. Dual-Deployment Topology: Embedded Engine + Service Daemon

ES separates **stateful service semantics** from **transport deployment**, sharing one canonical client interface (`SceneClient`) across both modes:

```text
  Camera Drivers (C++/Python)   Human 3D Viewer (Browser/UI)   Orchestrator (SIRA / Planner)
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
                  │                                              • Queries / Writes: Versioned JSON RPC (/v1/...)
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
- **Embedded in-process (`LocalTransport`)**: Direct reference passing for `CalibratedRGBDFrame` NumPy buffers — zero copy, sub-millisecond overhead (ideal for SIRA/RoboCasa simulator evaluation and unit tests).
- **Same-host out-of-process (`HttpTransport` over TCP loopback or Unix Domain Socket)**:
  - High-rate RGB-D bundles (`ingest_frames`, `track_step`) use **POSIX Shared Memory (`shm`)** or **length-prefixed raw binary framing (`application/vnd.evidencescene.frames+bin`)** — never base64/text-encoded depth arrays.
  - Queries, operator mutations, and viewer metadata use JSON over HTTP/1.1 (`/v1/scenes/{scene_id}/...`).
  - Watch subscriptions use **Server-Sent Events (`text/event-stream`)** (`GET /v1/scenes/{scene_id}/watch`) and long-poll `wait_for_changes` (`GET /v1/scenes/{scene_id}/changes?wait_s=...`).

---

## 3. Four Orthogonal Service Planes

Every `SceneHandle` (`client.scene(scene_id)` or `client.open_scene(...)`) exposes four role-scoped planes over one authoritative `SceneStore`:

| Plane | Handle | Responsibility | Concurrency & Consistency Contract |
| --- | --- | --- | --- |
| **1. Write / Ingest** | `scene.writer` | Calibrated RGB-D ingestion (`ingest_frames` with persisted `reference_poses_xyz_m`, echoed `support_plane_z_m`, zone-tagged hybrid residuals, and vectorized 48-capsule `robot_link_capsules_world` self-exclusion), 4D tracking (`track_step`, ephemeral `track_step_fast`), multi-station cavity fusion (`merge_region_observation`, `clear_region_observation`), operator provenance writes (`select_surface_target`), region/receptacle/entity/fixture registration (`register_region`, `register_receptacle`, `bind_entity`, `register_prismatic_fixture`, `register_revolute_fixture`, `reanchor_revolute_fixture`), lifecycle & anchors (`publish_entity_lifecycle`, `mark_entity_held`, `mark_entity_released`, `mark_entity_relocated`, `register_affordance_anchor`, `clear_affordance_anchors`), VO-epoch SE(3) fixture persistence on base moves, and bounded milestone pinning (`pin_cursor`, `unpin_cursor`). | Atomic `SceneStore` commits (`revision += 1`) with two-level cursor metadata (`cursor_kind ∈ {"full_observation", "ephemeral_substep"}` + O(1) `last_full_observation_cursor`), optional `expected_cursor` optimistic concurrency (CAS -> `RevisionConflict`), optional `transaction_id` idempotency window (duplicate returns cached receipt; mismatched payload raises `RevisionConflict`). |
| **2. Query** | `scene.queries` | Read-only spatial queries: `snapshot`, `entity_states`, `entity_lifecycles`, `entity_track`, `align_vo_frame`, `scene_delta`, `local_roi_change`, `swept_clearance` (with `exclude_support_plane_m` & `held_obb="auto"`), `tool_tip_clearance`, `lift_evacuation`, `approach_clearance`, `free_space_in_region`, `free_space_in_subregion`, `propose_drop_slots` (`slot_tier` + reach constraints), `verify_relocation`, `verify_receptacle_stability`, `refine_entity_xy_from_overhead_rgb`, `bimodal_foreground`, `precision_feature`, `mating_alignment`, `verify_contact`, `surface_continuity`, `entity_separation`, `grasp_retention`, `region_containment`, `grasp_geometry`, `entity_affordances` (`rim_pinch`, standing-shaft parallax, reach-aware Stage A/B 6-DoF grasps, `GraspRejectionTracker` lattice), `discover_prior_candidates`, `prismatic_articulation`, `revolute_articulation`, `assess_spatial_requirements`, `revalidate_spatial_requirements`, `evaluate_viewpoints`, `release_assessment`. | Strictly read-only & lock-free against immutable `SpatialSnapshot` & retained `VerifiedDepthBuffer`. Depth-dependent queries resolve depth/clearance O(1) via `last_full_observation_cursor` (zero OBB-vs-depth skew on ephemeral substeps). Every query returns a normalized response envelope (`cursor`, `decision`, `reason`, `contract_version`, `protocol_version`) and supports explicit consistency modes: **latest**, **`at_cursor`** (historical; evicted -> fail-closed `RevisionConflict`), or **`expected_cursor`** (strict HEAD assertion -> `RevisionConflict`). |
| **3. View / Human** | `scene.viewer` | Decoupled human visualization & interactive picking data: `snapshot`, `surfels`, `surface_target_view`, `views_metadata`, `project_active_entities`. | Independent read cadence; identical `cursor` guarantees geometric & relational agreement with `scene.queries`. Operator actions flow back through `scene.writer`. |
| **4. Watch / Events** | `scene.watcher` | Reactive change and physical-event streaming: `changes_since`, `wait_for_changes`, `watch`. | Emits contiguous `SceneChange` records + revision-scoped `DynamicEvent4D` events; signals `resnapshot_required=True` on epoch reset or history eviction; wakes cleanly on scene close / server shutdown. |

---

## 4. Strict Package & Submodule Layering (`tools/check_arch.py`)

`tools/check_arch.py` enforces **both inter-package and intra-package acyclic DAGs**, strict layer purity, and per-module line-count ceilings on modularized core packages:

| Layer | Package (Submodules / Ceiling) | Allowed Internal Imports | Forbidden Dependencies |
| --- | --- | --- | --- |
| **L0: Wire Contracts** | `evidencescene.protocol/` (6 mods, ≤1,600L; includes declarative pure-stdlib `requests.py`) | *(none)* | `cv2`, `scipy`, `torch`, `PIL`, `numpy` (except `frame_wire`), all server/perception modules |
| **L1: Thin Client** | `evidencescene.client/` (3 mods) | `client`, `protocol` | `cv2`, `scipy`, `torch`, `PIL`, `service`, `spatial_runtime`, `spatial_state`, `spatial_relations`, `volumetric`, `surface`, `tracking`, `affordance` |
| **L2A: Leaf Primitives & Volumetric Engine** | `primitives/` (`-> _accel`), `volumetric/` (11 mods, ≤2,000L: `graph_types`, `geometry_ops`, `standing_and_rgb`, `pile_clustering`, `scene_delta`, `entity_graph`, `clearance_field`, `precision_mating`, `tracking_4d`, `visual_odometry`) | `primitives -> _accel`; `volumetric -> primitives` (zero intra-package cycles) | all higher state/service subpackages |
| **L2B / L3: Stateful MVCC Core & Manipulation Grounding** | `observability/`, `surface/`, `tracking/`, `spatial_state`, `contact_verification`, `spatial_relations/` (13 mods, ≤1,600L), `affordance/` (8 mods, ≤1,600L), `spatial_runtime/` (10 mods, ≤1,600L) | Strict inter+intra DAG; zero-breaking same-name package façades (`__init__.py`) | cycles, `benchmarks`, `examples`, `sira`, `tests`, `tools` |
| **L4: Service Host** | `evidencescene.service/` (3 mods) | `protocol`, core state & perception layers | `benchmarks`, `examples`, `sira`, `tests`, `tools` |

### Dual-Resolution Geometry Principle (Layer 2A vs. Layer 2B)
- **Layer 2A (`volumetric/`)** operates at workspace scale (centimeter voxel OBB graphs, zone-tagged residuals, tri-state swept clearance, 48-capsule robot self-exclusion, 30 Hz 4D tracking & Schur VO) with zero dependency on `SceneStore`.
- **Layer 2B (`spatial_relations/` + `affordance/`)** operates over `SceneStore` using tight 3 mm local-ROI heightfields projected into calibrated views for fine manipulation geometry (`rim_pinch`, standing-shaft parallax, reach-aware Stage A/B finger-pad validation, cavity drop slots, and receptacle stability).

### Two-Level MVCC Cursor Model
Every committed `SpatialSnapshot` records `cursor_kind` (`"full_observation"` vs. `"ephemeral_substep"`) and an O(1) `last_full_observation_cursor` pointer. High-frequency pose substeps (`track_step_fast`, `bind_entity`) advance `revision` cleanly without duplicating depth buffers, while depth- and clearance-dependent queries (`assess_grasp_geometry`, `entity_affordances`, `ClearanceField` neighbor checks) resolve depth deterministically via `last_full_observation_cursor` (zero OBB-vs-depth skew, zero linear history walks).

In addition, `evidencescene/__init__.py` uses PEP 562 lazy attribute loading (`__getattr__`) so importing `evidencescene.protocol` or `evidencescene.client` never pulls in heavy server/perception dependencies.

---

## 5. Preserved Architectural Invariants

All core EvidenceScene invariants remain strictly enforced across both embedded and daemon deployments:
- **Zero VLM / LLM / Simulator / Benchmark Coupling** inside `evidencescene`.
- **Single Authoritative `SceneStore` per Scene**: Including epoch-scoped articulation baselines (`_aux_prismatic_baselines`, `_aux_revolute_baselines`) that clear atomically on bare `reset()` while supporting explicit SE(3) rigid persistence across VO/base-move epoch transitions (`preserve_fixtures=True` / `epoch_transform_4x4`).
- **Zero Unobserved-State Fabrication**: `occupied`, `observed_free`, and `unknown/occluded` remain strictly distinct; evicted historical cursors fail closed (`RevisionConflict`, HTTP 409).
- **Zero Actuation Ownership**: Read-only verdicts and optional `ReobservationHint` only; `hardware_approval` remains unconditionally `False`.
