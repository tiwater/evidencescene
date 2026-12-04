# EvidenceScene v3.0 研发交接

> 本文保留原会话整理的研发交接与 Epic 整合稿。要查看项目定位如何形成、当时画的架构图，以及第一次拟定的 Epic，请按时间顺序阅读[《论文价值评价》原始讨论](docs/architecture/sources/original-discussion.html)。其中[第三轮](docs/architecture/sources/original-discussion.html#turn-3)是项目发起人对两项使命的定义，[第四轮](docs/architecture/sources/original-discussion.html#turn-4)讨论 v3 与 v2 的分界，[第六轮](docs/architecture/sources/original-discussion.html#turn-6)保留最初的 Epic 正文。
>
> 设计契约见[系统架构](docs/architecture/evidencescene-v3.md)。下文的研究假设、示例 API 与路线图是讨论时的方案。实验数字须核对对应证据。
>
> 状态更新：原会话 GitHub Integration 创建 Issue 返回 403，原会话没有执行 `ssh tims`；本接手会话已成功连接 `rtx5090`，项目 `/home/hugh/tc/evidencescene`，已初始化本地 beads，开始 Phase 0。GitHub Issue 尚未创建。

# EvidenceScene v3.0 — Engineering and Research Handoff

**Organization\:** Tiwater
**Repository\:** `tiwater/evidencescene`
**Related project\:** SIRA
**Target version\:** v3.0
**Development machine\:** RTX 5090
**SSH alias\:** `tims`
**Repository path\:** `/home/hugh/tc/evidencescene`
**Status\:** Architecture direction established; implementation subject to repository audit.

## 1\. Mission and Architecture

**Technical definition: Evidence-Aware Spatial State Runtime**

**Core principle: One Spatial State, Two Interfaces.**

EvidenceScene has two primary missions explicitly established by the project owner\:

1. Human-facing perception: intuitive, continuously updated 3D reconstruction of physical objects and environments, enabling human observation and intervention.
2. Machine-facing perception: structured spatial state APIs, including object poses and geometry, enabling upper-level orchestrators to perform action planning.

Both missions substantially share the same computational processes and should reside within a unified perception system.

```text
Human Operator                SIRA / Orchestrator
      |                               |
Visual Interface              Spatial State API
      |                               |
      +---------------+---------------+
                      |
            Unified Spatial State
                      |
           Spatial State Management
                      |
           Shared Perception Pipeline
                      |
         RGB-D / Robot State / Sensors
```

The architectural evolution is from a perception engine to a spatial state runtime. Spatial state becomes the primary externally visible abstraction.

Share detection, segmentation, identity association, pose tracking, geometry reconstruction, fusion, optimization and observability analysis where appropriate.

Human and machine consumers must reference consistent entity identities, coordinate frames, poses, geometry and revisions.

Logical unification does not require a single process or thread. Rendering and streaming must not block perception updates or critical spatial queries.

The long-term objective is to support teleoperation, assisted manipulation, shared autonomy and autonomous manipulation using substantially the same perception infrastructure.

## 2\. System Boundaries

| Component | Fundamental responsibility |
|--------|--------|
| EvidenceScene | What is known about the physical world? |
| Skill Runtime | What can the robot do? |
| SIRA | What should the robot do next? |

**EvidenceScene\:** spatial estimation, entity identity, pose, geometry, observability, uncertainty, evidence provenance, state commitment, freshness, revision, visualization and spatial queries.

**Skill Runtime\:** discoverable capabilities, motion and manipulation execution, robot-specific constraints, control, skill preconditions and execution feedback.

**SIRA\:** reasoning, task decomposition, planning, orchestration, skill selection, human intervention coordination, observation acquisition and replanning.

EvidenceScene may assess whether available spatial evidence satisfies declared geometric requirements. It must not claim overall task feasibility or independently authorize robot execution.

EvidenceScene must remain independently usable, deployable and publishable, without mandatory dependencies on SIRA, specific LLMs or robot hardware.

Out of scope: general-purpose task planning, robot control, predictive world modeling, physics simulation and replacement of independent robot safety mechanisms.

The project belongs to Tiwater/SIRA, not DiceOne.

## 3\. Canonical Spatial State

Point clouds are important input/output representations, but the proposed core abstraction is **Persistent Object-Centric Spatial State**\.

Conceptually\:

\[
\mathcal S_t=(\mathcal X_t,\mathcal G_t,\mathcal E_t,\mathcal V_t)
\]

where X represents entities and poses, G geometry, E supporting evidence, and V versions and historical dependencies.

Illustrative schema\:

```typescript
interface SpatialEntity {
    id: EntityId;
    semanticLabel: string;

    pose: PoseState;
    geometry: GeometryReference;

    observability: ObservabilityState;
    uncertainty: UncertaintyState;
    evidence: EvidenceReference[];

    observationTime: Timestamp;
    revisionTime: Timestamp;
    stateRevision: RevisionId;
    lifecycle: EntityLifecycle;
}
```

Required semantics\:

| Field | Requirements |
|--------|--------|
| Identity | Persistent entity ID and association |
| Pose | SE(3), coordinate frame, units, validity |
| Geometry | Representation, ownership, reference, revision |
| Observability | Directional information and degeneracy |
| Uncertainty | Explicit representation and limitations |
| Evidence | Observation provenance and dependencies |
| Observation time | Physical measurement time |
| Revision time | Estimate correction time |
| Lifecycle | Creation, association, invalidation, removal |
| Freshness | Suitability for current consumption |
| Snapshot | Consistent cross-entity state |
| Retention | Historical state and evidence retention |

Static environment geometry and unassociated observations must also be representable.

Distinguish directly observed, estimated, inferred, historical, stale and unknown information. Unknown space must not be implicitly treated as free space.

Introduce logical Spatial State Management for evidence-conditioned commitment, lineage-aware revision, consistent snapshots, change notifications, invalidation and freshness.

Database concepts such as MVCC, data lineage and transaction commitment are useful analogies, not mandatory implementation technologies.

Reuse existing state abstractions wherever possible.

## 4\. Human-Facing Interface

Preserve existing real-time reconstruction and visualization.

The renderer should consume canonical spatial state and provide consistent entity IDs, poses, geometry and revisions. Distinguish stale geometry, unknown regions and observed regions. Support optional observability and uncertainty overlays.

Future extensions include persistent entity selection, semantic corrections, grasp-region annotations, hazardous-region annotations and observation requests.

Human annotations may contribute evidence or constraints but require explicit provenance and validity semantics. They must not automatically be treated as sensor-verified truth.

## 5\. Machine-Facing Spatial State API

Design transport-independent contracts. The following names and schemas are illustrative; inspect existing APIs before selecting implementations.

```python
# Spatial Query
scene.list_entities()
scene.get_entity(entity_id)
scene.get_pose(entity_id)
scene.get_geometry(entity_id)
scene.get_transform(source_frame, target_frame)
scene.query_region(region)
scene.get_objects(region)
scene.get_spatial_relations(entity_id)

# Epistemic Query
scene.get_observability(entity_id)
scene.get_uncertainty(entity_id)
scene.get_evidence(entity_id)
scene.get_unobserved_regions(entity_id)
scene.get_pose_degeneracy(entity_id)

# Temporal and Revision Query
scene.get_snapshot()
scene.get_snapshot_at(timestamp)
scene.get_state_at(timestamp)
scene.get_changes(since_revision)
scene.get_revision(entity_id)
scene.get_revision_history(entity_id)
scene.get_evidence_lineage(entity_id)
scene.subscribe_to_revisions(entity_ids)

# Spatial Constraints
scene.query_occupancy(region)
scene.query_free_space(region)
scene.query_clearance(geometry)
scene.query_collision(geometry)

# Task-Conditioned Query
scene.assess_spatial_requirements(
    entity_id,
    constraints
)

# Active Perception
scene.get_missing_evidence(requirements)
scene.evaluate_viewpoint(viewpoint, requirements)
scene.suggest_observation(requirements)
scene.estimate_information_gain(camera_pose)
```

Queries must expose appropriate frame, revision, observation time, freshness and validity metadata.

Temporal queries must distinguish what the system believed at a historical time from what it now believes about that historical time.

Task-conditioned request example\:

```python
scene.assess_spatial_requirements(
    entity_id="cup_01",
    constraints={
        "position_tolerance_mm": 5,
        "orientation_tolerance_deg": 10,
        "required_surface": "grasp_region"
    }
)
```

Proposed response fields\:

```typescript
interface SpatialRequirementAssessment {
    status: "satisfied" | "unsatisfied" | "unknown";
    evidence: EvidenceReference[];
    relevantUncertainty: UncertaintyState;
    unobservableDirections: Direction[];
    missingInformation: Requirement[];
    stateRevision: RevisionId;
    observationTime: Timestamp;
    freshness: FreshnessState;
    limitations: string[];
}
```

The earlier name `assess_task_readiness()` was considered but `assess_spatial_requirements()` is preferred because overall task readiness belongs to the orchestrator.

The proposed **Spatial State Contract** allows a skill or planner to declare spatial requirements and receive evidence-based assessments and subsequent revision notifications.

Active perception should identify missing evidence and useful observations. SIRA determines how to acquire them using available robot capabilities.

Transport, serialization, concurrency and exact schemas remain open.

## 6\. Research Hypothesis A: Task-Conditioned Observability

A robot does not necessarily require complete 6-DoF observability to execute a particular action.

For example, grasping a cylindrical cup body may not require knowledge of axial rotation, while grasping its handle requires additional orientation and geometry evidence.

Reuse and investigate the existing Schur-complement-based observability analysis\:

\[
\bar H_x=A_x^\top(I-A_yA_y^+)A_x
\]

Let H be the marginalized pose information matrix, with locally unobservable subspace\:

\[
\mathcal N=\ker(H)
\]

For task-specific geometric constraints \(g_\tau(x)\), define\:

\[
J_\tau=\frac{\partial g_\tau}{\partial x}
\]

Investigate the local first-order condition\:

\[
\boxed{\ker(H)\subseteq\ker(J_\tau)}
\]

If satisfied, locally unobservable directions do not affect the task constraint to first order.

Related uncertainty propagation\:

\[
\Sigma_\tau\approx J_\tau\Sigma_xJ_\tau^\top
\]

Account for near degeneracy, finite uncertainty, tolerances, coordinate conventions, SE(3) tangent spaces, nonlinear effects, geometry uncertainty, object symmetry, freshness, collision and unknown space.

Never interpret a singular information matrix pseudoinverse as implying zero uncertainty along unobservable directions.

Hypothesis: task-conditioned observability can reduce unnecessary observations and false rejection without unacceptable increases in false acceptance or manipulation failure.

This is a proposed research contribution, not a validated result or a confirmed academic first.

## 7\. Research Hypothesis B: Perception–Action Consistency

Extend revisable reconstruction into externally observable spatial state revision.

```text
New Observation
    -> Pose Revision
    -> Geometry Revision
    -> Spatial State Revision
    -> Change Notification
    -> External Plan Dependency Evaluation
    -> Revalidation / Replanning
```

An action plan may depend on entity identity, pose, geometry, free space, evidence, observation time and revision.

EvidenceScene should expose sufficient information for the orchestrator to identify outdated spatial assumptions.

Distinguish physical movement, correction of historical estimates, geometry correction, identity reassignment, evidence invalidation and state expiration.

Not every revision should invalidate every plan. Investigate targeted invalidation based on action-specific spatial requirements.

EvidenceScene need not own the complete task dependency graph.

A consistent snapshot does not guarantee that the physical world remains unchanged during execution. Execution-time validation and independent safety mechanisms remain necessary.

Hypothesis: revision-aware spatial state improves planning reliability while reducing unnecessary replanning.

Academic novelty requires formal analysis, related-work comparison and experimental validation.

## 8\. Implementation Roadmap

| Priority | Scope |
|--------|--------|
| P0 | Initial v3.0 core architecture |
| P1 | Advanced integration and research |
| P2 | Active perception research |

### Phase 0 — Repository Audit and Baseline

- [ ] Inspect source code, paper, documentation, existing beads and APIs.
- [ ] Identify existing state, tracking, reconstruction and visualization abstractions.
- [ ] Record baseline commit, dependencies and runtime environment.
- [ ] Reproduce existing tests and benchmarks on RTX 5090.
- [ ] Identify reusable mechanisms, limitations and architecture gaps.
- [ ] Review and update architecture documentation.
- [ ] Establish implementation plan and measurable acceptance thresholds.

First deliverable: repository-grounded architecture specification, implementation plan and reproducible baseline report.

### Phase 1 — Unified Spatial State (P0)

- [ ] Define canonical entity model, frames, units, timestamps and lifecycle.
- [ ] Define geometry references, evidence provenance and revision semantics.
- [ ] Integrate existing tracking and reconstruction.
- [ ] Preserve observability-conditioned commitment.
- [ ] Implement consistent snapshots.
- [ ] Preserve reconstruction quality and measure performance.

### Phase 2 — Dual Interfaces (P0)

- [ ] Make visualization consume canonical state.
- [ ] Implement spatial, observability and evidence queries.
- [ ] Implement revision notifications.
- [ ] Provide API documentation and example clients.
- [ ] Verify cross-interface consistency.
- [ ] Isolate perception from visualization load.
- [ ] Provide reproducible dual-interface demonstration.

### Phase 3 — Task-Conditioned State (P1)

- [ ] Define Spatial State Contract.
- [ ] Formalize and implement task-conditioned observability.
- [ ] Implement geometry and spatial constraint queries.
- [ ] Implement missing-evidence reporting.
- [ ] Provide manipulation examples and reference orchestrator integration.

### Phase 4 — Human Intervention and Revision-Aware Planning (P1)

- [ ] Persistent entity selection.
- [ ] Human annotations with provenance.
- [ ] Revision-aware plan dependency examples.
- [ ] Shared-state human intervention and autonomous manipulation demonstration.
- [ ] Validate occlusion, physical movement and historical revisions.

### Phase 5 — Active Perception (P2)

- [ ] Investigate task-conditioned information gain.
- [ ] Identify missing evidence and candidate observations.
- [ ] Evaluate viewpoints and observation requirements.
- [ ] Expose requirements to external orchestrators.
- [ ] Evaluate observation cost versus task success.

P1/P2 are not mandatory blockers for the initial v3.0 core release.

## 9\. Experimental Design

| Experiment | Comparison and metrics |
|--------|--------|
| E1 Regression | Existing implementation vs v3.0: pose accuracy, geometry quality, latency, CPU/GPU, memory |
| E2 Shared computation | Unified vs matched duplicated pipelines: redundancy, resources, communication, latency |
| E3 Human–machine consistency | Identity, frame, pose, geometry, revision and stale-state mismatch |
| E4 Task-conditioned observability | Unconditional vs full-pose vs task-conditioned gating: success, false acceptance/rejection, observation cost |
| E5 Revision-aware planning | Revision-aware vs unaware: missed invalidations, stale-plan detection, unnecessary replanning, failures, recovery |
| E6 Human-in-the-loop | Teleoperation, assisted and autonomous manipulation: completion, interventions, recovery time |

Distinguish reconstruction accuracy, coverage, completeness and representation efficiency.

Control workload and output quality in duplicated-pipeline comparisons.

Record baseline commits, hardware, dependencies, datasets, configurations, measurement boundaries and raw artifacts.

Separate bug fixes from original algorithmic contributions. Distinguish kernel acceleration from end-to-end performance.

Replay, synthetic and simulation results must not be presented as physical closed-loop validation.

Never fabricate results or conceal regressions.

## 10\. Core v3.0 Acceptance Criteria

- [ ] Both interfaces consume the same canonical spatial state.
- [ ] Entity identity, pose, geometry, frame and revision are consistent.
- [ ] Existing tracking and reconstruction regression tests pass.
- [ ] Machine consumers can query pose, geometry, observability and evidence.
- [ ] State revisions are externally observable.
- [ ] Unknown, stale and insufficiently observed states are explicit.
- [ ] Concurrent rendering and queries preserve perception correctness.
- [ ] Reproducible baseline performance comparison is available.
- [ ] Architecture, API semantics, limitations and integration examples are documented.
- [ ] Reproducible dual-interface demonstration is available.

Exact numerical thresholds must be established after Phase 0.

## 11\. Academic Positioning and Decisions

Retain **EvidenceScene** as the recommended project name. EvidenceSpace was considered a strong alternative; EvidenceWorld was rejected as potentially implying predictive world modeling. No naming collision or trademark review has been completed.

Preferred technical definition: **Evidence-Aware Spatial State Runtime**\.

Candidate paper title\:

**EvidenceScene: Unifying Human-Readable Reconstruction and Machine-Queryable Spatial State for Robot Manipulation**

Alternative titles\:

- EvidenceScene: A Unified Spatial State Runtime for Human and Machine Intelligence
- EvidenceScene: A Programmable Spatial State Interface for Embodied Intelligence
- EvidenceScene: Evidence-Aware and Revisable Spatial State for Robot Manipulation

Candidate academic contributions are unified human-machine spatial state, evidence-conditioned commitment, lineage-aware revision, task-conditioned observability and revision-aware perception–action consistency.

Review related work in SLAM, dynamic scene graphs, belief states, digital twins, active perception, task-oriented perception, shared autonomy, uncertainty-aware planning and revision-aware mapping.

Do not claim originality merely from adding APIs. Separate implemented mechanisms, validated contributions and future proposals.

The project owner's confirmed direction is dual-interface perception with shared computation. Specific schemas, API names, transport, concurrency, retention, research hypotheses and numerical thresholds remain subject to repository-grounded review.

## 12\. Complete GitHub Epic

The following is a compact, independently publishable consolidation of the original Epic. It preserves the substantive requirements without duplicating every detail above.

### BEGIN ISSUE

**Title\:** \[Epic\] EvidenceScene v3.0 — Unified Evidence-Aware Spatial State Runtime

### Objective

Evolve EvidenceScene into a unified evidence-aware spatial state runtime for human and machine intelligence.

**One Spatial State, Two Interfaces.**

Provide intuitive live 3D reconstruction for human observation and intervention, and structured spatial state APIs for autonomous robot planning. Both interfaces must consume the same canonical state and share perception computation where appropriate.

### Architecture

Human visualization and machine API consume consistent versioned spatial snapshots maintained by shared perception and state management.

Preserve existing tracking, reconstruction, observability-conditioned commitment and historical revision mechanisms.

Define persistent entities with identity, semantics, pose, geometry, directional observability, uncertainty, evidence provenance, observation time, revision and lifecycle. Define frames, units, freshness, retention and snapshot consistency. Represent static geometry and unknown space explicitly.

Rendering and streaming must not block perception or machine queries.

### API Scope

- Spatial: entity, pose, geometry, transform and region queries.
- Epistemic: observability, uncertainty, evidence and unobserved regions.
- Temporal: snapshots, history, changes and revision subscriptions.
- Spatial constraints: occupancy, free space, clearance and collision.
- Task-conditioned: spatial requirement satisfaction and missing evidence.
- Active perception: candidate observation and viewpoint evaluation.

API contracts must be transport-independent. Distinguish occupied, observed-free and unknown space.

### Research

Investigate task-conditioned observability using the local condition `ker(H) ⊆ ker(J_task)`\. Account for uncertainty, near degeneracy, nonlinear effects, symmetry, freshness and collision.

Extend revisable reconstruction to revision-aware perception–action consistency. Expose state revisions so external planners can identify outdated spatial assumptions.

These are research hypotheses requiring formal analysis and experiments.

### Integration Boundary

EvidenceScene maintains spatial state; Skill Runtime abstracts robot capabilities; SIRA performs reasoning and orchestration.

EvidenceScene remains independently usable and must not become a general-purpose planner, controller or predictive world model.

### Roadmap

- [x] Phase 0: repository audit, documentation review, baseline reproduction and architecture specification. [Verified scorecard](docs/benchmarks/v3-laval-fresh-scores.json).
- [ ] Phase 1 / P0: canonical spatial state and consistent snapshots.
- [ ] Phase 2 / P0: dual-interface integration, spatial APIs, observability, evidence and revision notifications.
- [ ] Phase 3 / P1: task-conditioned observability and spatial requirement contracts.
- [ ] Phase 4 / P1: human annotations and revision-aware planning.
- [ ] Phase 5 / P2: active perception and information gain.

### Experiments

E1 regression and performance; E2 shared computation; E3 human-machine consistency; E4 task-conditioned observability; E5 revision-aware planning; E6 human-in-the-loop manipulation.

Measure accuracy, quality, latency, resources, consistency, task success, false acceptance/rejection, observation cost and recovery where applicable.

Distinguish simulation/replay from physical closed-loop validation.

### Acceptance

- [ ] Both interfaces consume canonical state consistently.
- [ ] Existing regression tests pass.
- [ ] Pose, geometry, observability and evidence are queryable.
- [ ] Revisions are externally observable.
- [ ] Unknown, stale and insufficiently observed states are explicit.
- [ ] Concurrent rendering and queries preserve correctness.
- [ ] Reproducible baseline comparison, documentation and demonstration are available.

P1/P2 do not block the initial core release.

### Engineering Instructions

Start with Phase 0. Inspect actual code before making architectural assumptions. Preserve validated algorithms, optimizations and user changes. Prefer incremental refactoring and reviewable commits.

Review existing documentation and beads, update them to reflect verified architecture, and track implementation through local beads.

Record decisions, blockers, failed experiments and regressions. Never fabricate benchmark results. Do not publish a paper without explicit approval.

First deliverable: repository-grounded architecture specification, implementation plan and baseline evaluation report.

### END ISSUE

---

## 13\. RTX 5090 Execution Instructions

Latest user-provided status: SSH connection through `tims` has succeeded, and the repository is located at\:

`/home/hugh/tc/evidencescene`

The receiving agent should work directly in that environment.

```bash
ssh tims
cd /home/hugh/tc/evidencescene

hostname
nvidia-smi
git status
git remote -v
git branch --show-current
git rev-parse HEAD
```

Preserve existing uncommitted changes. Do not reset, clean or overwrite unrelated work.

### Local Beads — Primary Task Tracking

The user now requests that architecture and implementation work be recorded in local beads.

Inspect existing repository instructions, beads configuration, current tasks and dependencies before creating new work items.

```bash
bd --help
bd list
bd ready
```

Verify commands against the installed beads version.

Create or update an EvidenceScene v3.0 Epic and child tasks covering Phase 0–5. Establish dependencies and priorities, avoid duplicates, and retain research hypotheses and acceptance criteria in task descriptions.

Use local beads as the primary development tracker. Do not assume GitHub Issue creation is a prerequisite for beginning work.

### Documentation Review and Update

Review existing README, architecture documentation, paper, benchmark documentation, agent instructions and design decisions.

Update existing documents where appropriate rather than creating conflicting parallel specifications.

Suggested documents, subject to repository conventions\:

```text
docs/architecture/evidencescene-v3.md
docs/architecture/spatial-state-contract.md
docs/research/task-conditioned-observability.md
docs/research/perception-action-consistency.md
docs/benchmarks/v3-baseline.md
```

Record current architecture, target architecture, reusable mechanisms, API contracts, snapshot/revision semantics, concurrency, migration, compatibility, performance risks and tests.

After reviewing and updating documentation, begin Phase 0 and proceed with incremental P0 implementation based on verified findings.

### Optional GitHub Epic Synchronization

The user previously authorized GitHub Epic creation. If appropriate, use the authenticated local CLI\:

```bash
gh auth status

gh repo view tiwater/evidencescene \
  --json nameWithOwner,visibility,defaultBranchRef,viewerPermission

gh issue list \
  --repo tiwater/evidencescene \
  --state all \
  --search "EvidenceScene v3.0"
```

Check for duplicates. Extract Section 12 Issue Body into a Markdown file, then\:

```bash
gh issue create \
  --repo tiwater/evidencescene \
  --title "[Epic] EvidenceScene v3.0 — Unified Evidence-Aware Spatial State Runtime" \
  --body-file EvidenceScene-v3.0-epic.md
```

Verify repository visibility because the Epic contains unpublished research. The owner previously stated an intention to make the repository private.

Return the actual Issue URL if creation succeeds. If it fails, record the blocker and continue with local beads.

## 14\. Historical Status and Current Status

**Historical original ChatGPT session\:**

- Repository metadata was successfully retrieved.
- Repeated GitHub Integration Issue creation attempts returned `403 Forbidden: Resource not accessible by integration`\.
- The exact permission restriction was not established.
- No GitHub Issue was successfully created.
- `ssh tims` was not executed by the original ChatGPT session.
- No repository code or benchmark was modified or executed by that session.

**Latest user-provided status\:**

- SSH connection to RTX 5090 has succeeded.
- Repository path is `/home/hugh/tc/evidencescene`\.
- User requests local beads creation/update, documentation review/update and commencement of development.

The original paper, source code, benchmark artifacts and actual implementation status require inspection in the receiving environment. Previously discussed numerical results and academic novelty have not been independently verified.

## 15\. Immediate Execution Order

1. Inspect repository instructions, existing documentation and beads.
2. Create or update the v3.0 Epic and dependent tasks in local beads.
3. Review actual architecture and update documentation.
4. Establish reproducible baseline and regression tests.
5. Finalize repository-grounded v3.0 architecture.
6. Begin incremental P0 implementation.
7. Record progress, decisions, blockers and experimental results in beads.
8. Synchronize GitHub Epic if appropriate and authorized credentials permit.

Do not ask the project owner to reconstruct the architectural discussion again.

**EvidenceScene: Evidence-Aware Spatial State Runtime.**

**One Spatial State, Two Interfaces.**

**END OF HANDOFF**

---

# 附录：原会话恢复的论文评价和设计背景

# Part II. Background and Original Paper Evaluation

## 1. Original Paper

The paper discussed in the original conversation was identified as:

**EvidenceScene: Observability-Conditioned Pose Tracking and Revisable 3D Scene Reconstruction for Robot Manipulation**

The original research was understood to cover:

- Object pose tracking.
- Observability-conditioned pose acceptance.
- Schur-complement-based observability analysis.
- Revisable object-centric 3D reconstruction.
- Historical pose and geometry correction.
- Dynamic and static scene reconstruction.
- Deterministic tracking execution.
- Runtime and computational kernel optimization.
- Real-time perception infrastructure for robot manipulation.

The paper was evaluated from two perspectives:

1. Academic contributions to robot perception.
2. Engineering contributions to real-time spatial perception infrastructure.

The original conclusion was that the system has strong engineering value and meaningful academic potential, but its paper narrative does not sufficiently emphasize its most important conceptual contributions.

## 2. Most Valuable Existing Ideas

### 2.1 Pose Estimation Is Not Pose Commitment

A numerical pose estimate returned by an optimizer does not necessarily mean that the pose is sufficiently supported by physical observations.

Under occlusion, missing depth, geometric degeneracy, or insufficient constraints, an optimizer may return a low-residual solution that remains unreliable.

EvidenceScene introduces an important distinction between:

- Computing a candidate estimate.
- Determining whether the estimate is sufficiently supported by evidence.
- Committing the estimate to persistent spatial state.

Conceptual pipeline:

```text
RGB-D Observations
        |
Candidate Pose Estimation
        |
Observability and Evidence Assessment
        |
    +---+---+
    |       |
 Accept    Defer
    |
Persistent Spatial State
```

This is more than numerical optimization. It introduces explicit state acceptance semantics.

The v3.0 architecture should preserve and extend this distinction.

### 2.2 Observability Has a Mathematical Foundation

The original discussion identified Schur complement and nuisance-variable elimination as important components of the existing observability analysis.

A representative formulation is:

\[
\bar H_x=A_x^\top(I-A_yA_y^+)A_x
\]

Where:

- \(A_x\) is the Jacobian associated with pose variables.
- \(A_y\) is the Jacobian associated with landmark or nuisance variables.
- \(\bar H_x\) is the marginalized pose information matrix.
- \(A_y^+\) denotes the pseudoinverse.

The significance is that landmark uncertainty must not be ignored when evaluating pose observability.

However, Schur complement, marginalization, and degeneracy detection are established mathematical techniques.

The academic contribution should not be framed as inventing these techniques. The stronger research question is how observability analysis governs persistent spatial state commitment and downstream robot decisions.

The Coding Agent must verify the actual implementation, mathematical assumptions, and notation against the repository and original paper.

### 2.3 Reconstruction Must Be Revisable

Consider an observation acquired at frame 10 and fused into a persistent 3D model using the pose estimate available at that time.

If later optimization at frame 50 corrects the historical pose, the geometry contributed by frame 10 should also be corrected.

Otherwise, historical estimation errors remain embedded in the reconstruction.

The conceptual distinction is:

```text
Conventional accumulation:

Observation + Estimated Pose
          |
       Fusion
          |
Historical error may remain permanently

Revisable reconstruction:

Observation + Estimated Pose + Provenance
          |
       Fusion
          |
New evidence revises historical pose
          |
Affected geometry is corrected
```

Historical map correction is not itself new. Systems such as BundleFusion already demonstrate related mechanisms.

The potential contribution of EvidenceScene is the integration of:

- Object-centric dynamic geometry.
- Observability-conditioned state acceptance.
- Observation provenance.
- Historical pose correction.
- Geometry revision.
- Externally visible spatial state revisions.

The exact originality of this combination requires a systematic related-work review.



 Background and Original Paper Evaluation (Continued)

## 3\. Original Experimental Results Discussed

The following numerical results were discussed during the original paper evaluation. They have not been independently reproduced and must be verified against the original paper and benchmark artifacts.

### 3.1 Pose Tracking

Dataset: Laval Vicon.

Strict hit criterion: position error ≤10 mm and orientation error ≤10°.

| Object | BundleTrack | EvidenceScene | Improvement |
|--------|--------|--------|--------|
| Clock | 66.2% | 93.6% | \+27.5 percentage points |
| Cookiejar | 36.3% | 46.1% | \+9.8 percentage points |

Previously attributed to Table 7 of the paper.

### 3.2 Runtime Optimization

| Metric | Discussed value |
|--------|--------|
| Computational kernel geometric mean speedup | 191.31× |
| HTTP endpoint p95 before optimization | 219.06 ms |
| HTTP endpoint p95 after optimization | 153.40 ms |
| HTTP endpoint latency reduction | Approximately 30% |
| Callback-to-render target | 100 ms |

Kernel-level acceleration must not be confused with end-to-end system acceleration. HTTP endpoint latency and callback-to-render latency have different measurement boundaries.

Other previously discussed results include\:

- Point2Pose implementation corrections.
- Deterministic BundleTrack execution.
- Fixed-budget point selection using 1,500 points.
- Static multi-plane reconstruction.
- C11 and AVX-512 optimization.
- Evaluation of 32 perception frameworks.
- Three synthetic sequences with 87 post-initialization frames for a key gating and surface revision experiment.
- Incomplete physical robot closed-loop validation.

All figures and implementation details require verification.

## 4\. Weaknesses of the Original Paper

The original paper was considered technically substantial but insufficiently focused.

The main weaknesses identified were\:

1. **Corrected baseline versus algorithmic novelty.** Separate bug fixes, deterministic execution, runtime optimization and original algorithmic contributions.
2. **Coverage versus accuracy.** Improved surface coverage under a fixed point budget does not necessarily demonstrate improved reconstruction accuracy.
3. **Excessive engineering detail.** Internal commits, function names, kernel optimizations and framework selection can dilute the central academic narrative.
4. **Insufficient unified abstraction.** Tracking, observability and revisable reconstruction should be organized around a coherent spatial state model.
5. **Limited experimental generalization.** Additional real objects, sensor configurations, occlusion conditions and physical manipulation experiments are needed.
6. **Incomplete physical closed-loop validation.** Replay-based evaluation must not be presented as real robot manipulation validation.

The original paper received an informal overall assessment of approximately 7.4/10. This was a subjective evaluation, not peer review.

Potential publication venues discussed included ICRA, IROS and RA-L, with RSS, CoRL and T-RO as possible longer-term targets depending on theoretical and experimental maturity.

No publication acceptance probability was established.

---

