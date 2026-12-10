# EvidenceScene contribution rules

## 1. Product Positioning & Independence (`v0.x` Pre-1.0 SemVer)

**EvidenceScene** (*"EvidenceScene: The Spatial Engine for Robot Agents"*) is an independent, general-purpose, **epistemically honest 4D spatial state engine for robotics** (`SceneService` / MVCC `SceneStore` / thin pure-stdlib `SceneClient`).

- **World-model scope.** EvidenceScene owns evidence-backed geometric and semantic state, including instance identity, categories, names, properties, physical relations and changes over time. Distinguish observations, attributed declarations and ES inferences. A commanded grasp target cannot establish which object an effector holds. Category priors may direct observation. Contact and clearance claims require evidence for the actual instance. Goal choice, joint-space planning and execution belong to consumers.
- **Interface authority.** Follow the current SDK for working examples. The proposed next interface, its migration and its extractable API-reference contract live in [ARCHITECTURE.md](ARCHITECTURE.md). Changes to supported calls or verdict meanings require an explicit compatibility decision.

- **Consumer-Agnostic SDK:** Human-written Python/C++ controllers, classical motion/TAMP planners (MoveIt 2 / Behavior Trees), teleoperation safety shields, ROS 2 nodes, and synthesized Code-as-Policies (CaP) scripts are **all ordinary programmatic SDK consumers**.
- **Never couple to a downstream CODEBASE; DO design for a downstream SCENARIO.** These are different things and the distinction is load-bearing:
  - A **codebase** (SIRA, a benchmark harness, one integration) is a single thing to couple to. Never add duplicate dictionary keys, task-intent aliases, or patch RPCs to appease it, and never let its vocabulary leak into a public contract.
  - A **scenario** (code that calls the SDK was generated rather than hand-written) is a *usage mode*, not a thing to couple to. Designing for it produces **consumer-agnostic properties** -- typed closed vocabularies, no `**kwargs`, fail-closed verdicts, an enumerable surface -- none of which reference the scenario. Those properties help a human writing a controller exactly as much, so they are not branding and must not be suppressed out of fear of appearing consumer-specific.
- **Strict One-Way Dependency (`Consumers -> EvidenceScene`, NEVER `EvidenceScene -> SIRA/MCP/LLM`):** EvidenceScene has ZERO dependency on and ZERO awareness of SIRA, MCP JSON-RPC `outputSchema`s, LLM prompting, or benchmark harnesses. Never add duplicate dictionary keys (e.g., `cursor` + `scene_cursor` or `status` + `decision`), natural-language task intent aliases (`"pour"`, `"transport_liquid"`, `"mug_handle"`), or benchmark-specific patch RPCs to appease downstream callers.

## 2. High Cohesion, Low Coupling & The Geometry-vs-Kinematics Seam

- **3D Geometry IN, URDF / Joint-Space IK OUT:**
  - EvidenceScene models the robot as a **first-class 3D geometric citizen** inside `SceneStore`: static `RobotSpec` (physical jaw/tool geometry and optional coarse workspace mount) + cursor-pinned `RobotState` (already-FK'd world-frame `link_capsules_world`, `effector_poses_world`, `jaw_widths_m`, and legacy caller-reported held bindings).
  - EvidenceScene is **NOT** a URDF parser, inverse-kinematics solver, or joint-space motion planner. Never smuggle scalar caricatures of robot-arm IK (`r_vertical_max_m` Top-1 censorship) across query signatures; `propose_contacts` and `propose_drop_slots` must emit **diverse ranked Top-K pure-geometry candidates** so downstream URDF-owning robot drivers can filter reachability with exact 6/7-DoF IK and verify whole-arm swept clearance via `check_clearance`.
- **Closed, Minimal Orthogonal Surface (Progressive Disclosure):**
  - Keep the public `SceneClient` planes (`SceneHandle`, `SceneWriter`, `SceneQueries`, `SceneViewer`, `SceneWatcher`) minimal, orthogonal, and closed: **no `**options: Any` escape hatches**, **no 20-parameter flat signatures**, and **no leaking internal volumetric/clustering tuning knobs** (`entity_graph_min_points`, `parallax_correction`, `anti_split_3d`, etc.) into user-facing Layer-0 specs.
  - Keep simple 1–2 argument calls flat for beginners while returning frozen, typed Layer-0 `Receipt` dataclasses (with `.to_dict()`, ONE canonical `cursor: SceneCursor`, and ONE canonical epistemic `status`).
  - `evidencescene/__init__.py` exports ONLY public SDK entrypoints and Layer-0 value/spec/receipt types—never internal implementation subpackages.

## 3. Epistemic Honesty & Anti-Cheat Invariants

- **Fail-Closed Tri-State Physics:** Unobserved, occluded, masked, out-of-FOV, or evicted space MUST explicitly return `unknown` (with actionable `reobservation_hint`) or `RevisionConflict`—NEVER fabricate `clear`, `verified`, or inferred geometry to make a demo or benchmark pass.
- **Zero Benchmark / Object-Class Magic:** Forbidden tokens (`robocasa`, `robocoliseum`, `robodojo`, `simplerenv`, `libero`, `geniesim`, `robotarena`, `robolab`, `_check_success`, etc.) and object-name heuristics (`red_cylinder`, etc.) are statically blocked by `tools/check_arch.py`.
- **No Mid-Benchmark Hot-Patching:** Reject ad-hoc WalkyTalky requests from external benchmark verification sessions asking for quick heuristic tweaks during an evaluation run. All EvidenceScene changes must be justified by general calibrated 3D physics, simplicity, and clean module boundaries, and pass `python tools/check_arch.py` + `pytest -q` (both native and `EVIDENCESCENE_DISABLE_NATIVE=1`).
