# Architecture Specification: EvidenceScene Stateful Spatial State Service

- **Status**: Authoritative Architecture Specification (v4.1 Service Architecture)
- **Extends**: [`docs/architecture/evidencescene-v3.md`](evidencescene-v3.md) & [`docs/architecture/evidencescene-v4-rfc.md`](evidencescene-v4-rfc.md)
- **Date**: 2026-12-06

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
| **1. Write / Ingest** | `scene.writer` | Calibrated RGB-D ingestion (`ingest_frames` with persisted `reference_poses_xyz_m` and echoed `support_plane_z_m`), 4D tracking (`track_step`), operator provenance writes (`select_surface_target`), region/entity/fixture registration (`register_region`, `bind_entity` with atomic Pillar 1 `obj_*` promotion, `register_prismatic_fixture`, `register_revolute_fixture`), lifecycle & anchors (`publish_entity_lifecycle`, `mark_entity_held` with optional `effector_pose_se3` tool-local OBB binding, `mark_entity_released`, `mark_entity_relocated`, `register_affordance_anchor`, `clear_affordance_anchors`), and bounded milestone pinning (`pin_cursor`, `unpin_cursor`). | Atomic `SceneStore` commits (`revision += 1`), optional `expected_cursor` optimistic concurrency (CAS -> `RevisionConflict`), optional `transaction_id` idempotency window (duplicate returns cached receipt; mismatched payload raises `RevisionConflict`). |
| **2. Query** | `scene.queries` | Read-only spatial queries: `snapshot`, `entity_states`, `entity_lifecycles`, `entity_track`, `align_vo_frame`, `scene_delta`, `local_roi_change`, `swept_clearance` (with `exclude_support_plane_m` & `held_obb="auto"`), `tool_tip_clearance`, `lift_evacuation`, `approach_clearance`, `free_space_in_region`, `free_space_in_subregion`, `bimodal_foreground`, `precision_feature`, `mating_alignment`, `verify_contact`, `surface_continuity`, `entity_separation`, `grasp_retention`, `region_containment`, `grasp_geometry`, `entity_affordances` (with `best_proposal`), `discover_prior_candidates`, `prismatic_articulation`, `revolute_articulation`, `assess_spatial_requirements`, `revalidate_spatial_requirements`, `evaluate_viewpoints`, `release_assessment`. | Strictly read-only & lock-free against immutable `SpatialSnapshot` & retained `VerifiedDepthBuffer`. Every query returns a normalized response envelope (`cursor`, `decision`, `reason`, `contract_version`, `protocol_version`) and supports explicit consistency modes: **latest**, **`at_cursor`** (historical; evicted -> fail-closed `RevisionConflict`), or **`expected_cursor`** (strict HEAD assertion -> `RevisionConflict`). |
| **3. View / Human** | `scene.viewer` | Decoupled human visualization & interactive picking data: `snapshot`, `surfels`, `surface_target_view`, `views_metadata`, `project_active_entities`. | Independent read cadence; identical `cursor` guarantees geometric & relational agreement with `scene.queries`. Operator actions flow back through `scene.writer`. |
| **4. Watch / Events** | `scene.watcher` | Reactive change and physical-event streaming: `changes_since`, `wait_for_changes`, `watch`. | Emits contiguous `SceneChange` records + revision-scoped `DynamicEvent4D` events; signals `resnapshot_required=True` on epoch reset or history eviction; wakes cleanly on scene close / server shutdown. |

---

## 4. Strict Package Layering (`tools/check_arch.py`)

| Layer | Package | Allowed Internal Imports | Forbidden Dependencies |
| --- | --- | --- | --- |
| **L0: Wire Contracts** | `evidencescene.protocol` | *(none)* | `cv2`, `scipy`, `torch`, `PIL`, all server/perception modules |
| **L1: Thin Client** | `evidencescene.client` | `client`, `protocol` | `cv2`, `scipy`, `torch`, `PIL`, `service`, `spatial_runtime`, `spatial_state`, `spatial_relations`, `volumetric`, `surface`, `tracking`, `affordance` |
| **L2: Leaf Primitives** | `evidencescene.primitives` | `primitives`, `_accel` | all higher subpackages |
| **L3: Core State & Perception** | `observability`, `surface`, `tracking`, `volumetric`, `spatial_state`, `contact_verification`, `spatial_relations`, `affordance`, `spatial_runtime` | Strict DAG; `spatial_state` imports `SceneCursor` & errors from `protocol` | cycles, `benchmarks`, `examples`, `sira`, `tests`, `tools` |
| **L4: Service Host** | `evidencescene.service` | `protocol`, core state & perception layers | `benchmarks`, `examples`, `sira`, `tests`, `tools` |

In addition, `evidencescene/__init__.py` uses PEP 562 lazy attribute loading (`__getattr__`) so importing `evidencescene.protocol` or `evidencescene.client` never pulls in heavy server/perception dependencies.

---

## 5. Preserved Architectural Invariants

All core EvidenceScene invariants remain strictly enforced across both embedded and daemon deployments:
- **Zero VLM / LLM / Simulator / Benchmark Coupling** inside `evidencescene`.
- **Single Authoritative `SceneStore` per Scene**: Including epoch-scoped articulation baselines (`_aux_prismatic_baselines`, `_aux_revolute_baselines`) cleared atomically on `reset()`.
- **Zero Unobserved-State Fabrication**: `occupied`, `observed_free`, and `unknown/occluded` remain strictly distinct; evicted historical cursors fail closed (`RevisionConflict`, HTTP 409).
- **Zero Actuation Ownership**: Read-only verdicts and optional `ReobservationHint` only; `hardware_approval` remains unconditionally `False`.
