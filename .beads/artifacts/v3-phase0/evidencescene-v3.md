# EvidenceScene v3.0：面向人和机器的、由证据支持且可修订的空间状态

## 项目的重新定位

项目负责人在原讨论中解释了为什么这两项工作属于同一个系统：

> 1. 用直观的现场物体重建来让观察者能够直观感知以便干预。
> 2. 用物品位姿等 API 来让上层 orchestrator 可以进行动作规划。
> 这两者通常要经历同样的计算过程，所以适合待在同一个系统里。

这决定了 EvidenceScene 的研究对象。对于操作现场的一个杯子，人需要看清它在哪里、哪一面被遮挡，必要时介入；规划器需要知道它指的是哪个杯子、位姿和几何由哪些观测支持、这些信息是否足以支撑下一步动作。二者依赖同一段观测历史。只要对象关联、坐标变换或历史修正各自计算，即便两个输出起初一致，也可能在一次遮挡或重定位后指向不同的现场解释。

v2 的价值在于将候选位姿的估计与采纳分开，以及在历史位姿改正后修正已经融合的表面。v3 要让这些机制决定整个系统向外界发布什么：一个有身份、带时间和证据、允许明确表达未知、能够追溯修订的空间状态。项目保留 **EvidenceScene** 名称，技术定位为 **Evidence-Aware Spatial State Runtime**。遥操作、辅助操作、共享自主和自主操作可以改变由谁决策；它们能在多大程度上重用同一空间状态，是要验证的架构主张。

## One Spatial State, Two Interfaces

```text
RGB-D、标定、机器人状态
           ↓
关联实体 → 估计候选位姿 → 检查可观测性 → 采纳或暂缓
                                          ↓
              位姿与几何 + 支持证据 + 历史依赖
                         ↓ 原子发布修订
                  同一份已提交空间快照
                 ↙                    ↘
       人观察重建、发现异常          机器查询状态、证据与变化
                 ↓                    ↓
       请求复查或提供标注          TRAX 复核空间条件、决定下一步
                 ↘                    ↓
           带来源的新证据        Skill Runtime 执行选定技能
                         ↑ 新的物理观测
```

用四部分表示状态：实体及其位姿 X、对象和静态环境几何 G、观测及其来源 E、版本和历史依赖 V。X 决定观测如何进入 G；后续证据可能改变 X，此时 V 帮助找到受影响的 G 和依赖旧估计的消费者。只有当这些部分能共同解释同一修订时才发布。身份关联失败、观测不足或历史已被压缩时，消费者应能看到相应的未知、暂缓或不可用状态。共享状态只保证对同一修订有一致解释，物理正确性要靠独立测量检验。

共享计算包括可复用的关联、位姿估计、融合、可观测性检查与历史修订。渲染器可以抽稀点云，规划器可以只查询抓取区域。它们可以异步、跨进程、以不同频率读取；回答“依据的是哪次状态”时，两端都应能给出实体、坐标系和修订号。人对身份或抓取区域的纠正也需要来源和有效期，才能与传感器证据一起复查。

以取杯为例，杯身可见但杯柄被遮挡时，人可以看见已有重建，机器可以得到杯身位置，同时读到“杯柄方向未知”。后来相机位姿被历史修正，两端读取新修订时都应看到与修正后位姿相容的几何。如果抓杯身的空间条件仍成立，TRAX 可以继续；若杯柄方向仍有歧义，或手爪路径上的自由空间证据已过期，则需要重新判断。EvidenceScene 描述世界和证据，TRAX 选择动作或要求再观察，Skill Runtime 提供能力并执行。这是目标行为，仍需回放和闭环实验证明。

## 论文要回答的问题

**研究假设 A · Task-Conditioned Observability。** 对象的某些自由度不可观测时，能否判断一个具体操作所需的几何量仍然有足够证据？圆柱杯的轴向角可能不影响抓杯身，却决定能否抓住把手。局部一阶条件、任务容差、估计到边界的距离和离散对称歧义都要进入论证。比较无门控、整个位姿门控和任务条件门控，在相同误放行率下统计误拒绝、补充观测成本和任务成功率。若收益只来自放宽误放行标准，实验就不支持这个假设。

**研究假设 B · Perception–Action Consistency。** 当新证据修订了过去的空间状态，同一份任务条件能否指出哪些行动假设确实失效？证据过期也可触发复核，即使位姿没有移动。比较忽略修订、每次修订均重规划和按契约复核三种策略。在独立标注的失效事件上，比较相同漏报率下的重规划次数、任务失败和恢复时间。一次修订通知证明消息送达；它对行动的价值需要由这个对照实验回答。

**论文证据链。** 先以 E1 跟踪和重建回归、E3 同一修订的人机一致性建立可信基线，再用 E4 和 E5 检验两项研究假设，用 E6 的一个真实闭环任务观察行动后果。E2 以匹配输入、工作量和输出质量的对照测量共享计算开销。已有的严格位姿命中率、跟踪覆盖率、表面支持度、内核延迟各自回答不同的问题。它们的测量边界和基线必须保留；录制回放、合成数据和真机闭环分别报告。论文的新颖性仍需与可修订建图、任务导向感知、不确定性规划和共享自主的既有工作比较。

## 已定方向与开放问题

| 已采纳的结论 | 项目成功的可观察结果 | 仍待决定或验证 |
| --- | --- | --- |
| 统一状态向人和机器提供两种接口 | 同一修订下实体、位姿、几何和证据相容，旧判断可追溯 | 跨消费者开销、保留期限、实际端到端延迟 |
| 状态提交由证据约束，修订对外可见 | 候选被暂缓时不会伪装成新观测，历史纠正不会刷新观测时间 | 阈值校准、任务条件判别、离散多解处理 |
| 感知、规划、执行有独立职责 | EvidenceScene 可独立使用，TRAX 可使用契约结果决定继续、复查或重规划 | 真实任务上的错误代价和恢复效果 |
| P0 交付统一状态及双接口；P1 验证任务契约和人机协同；P2 研究主动感知 | 每一步都有独立可重复的验收 | 下一视角的信息增益与真实获取成本 |

## 设计依据与阅读入口

本规范记录项目目标、统一架构和采纳的研究与工程决策。内部交接稿《EvidenceScene-v3.0.md》第 1–5 节保留系统边界、状态模型与 API 示例，第 6–11 节保留研究假设、Phase 0–5、E1–E6、验收和命名讨论，第 12–15 节及附录保存 Epic、执行历史与原论文评价。交接稿是原会话总结，未获得完整逐字记录。实验数据和测量边界见[Phase 0 基线](../benchmarks/v3-baseline.md)。下文的实现契约服务于上述目标。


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

## Coordinates and evidence

Every pose adapter declares transform direction, reference frame, tangent component order, left or right perturbation, and translation and rotation units. The pose Jacobian, task Jacobian and covariance must use compatible coordinates. Before integrating the first adapter, inspect the checked-out solver and its caller, record the actual convention, and compare its analytical Jacobian with finite differences along all six axes at a nonidentity pose. Repeat after an equivalent change of units. Use documented scales when applying numerical rank thresholds. Keep measurement information distinguishable from priors and solver damping.

Phase 0 verified the pose–landmark observation factor on the development branch at d152fff. For world_from_camera, the solver uses a right perturbation in camera coordinates ordered [rx, ry, rz, tx, ty, tz]. At a nonidentity pose, central differences on all six axes agreed with the whitened analytical Jacobian to a maximum absolute error below 1.3e−9 at both length scales tested (metres and numerically rescaled millimetres). The schema below orders translation first. For the same tangent frame and perturbation side, convert with a block permutation P: covariance becomes P Σ Pᵀ and the Jacobian becomes J Pᵀ. A change of tangent frame or perturbation side additionally requires the corresponding coordinate transformation. This check covers the observation factor; producer-specific covariance adapters require their own verification.

The snapshot binds frame transforms, entity geometry and spatial evidence to a common committed revision. Occupancy queries distinguish occupied, observed-free and unknown regions. An observed-free answer identifies its measurement, spatial coverage, frame, observation time and validity. A hole in a mesh supplies no such evidence. With incomplete coverage, the uncovered portion remains unknown. P0 can implement this contract with existing evidence records. Volumetric storage and split/merge tracking can be introduced when an application requires them.

Historical reads specify both the physical time of interest and the revision whose knowledge should be used. For the same physical time a caller can request the original estimate or a later correction. Each payload class declares its retention window. A request for expired geometry returns an explicit unavailable result. Readers may run at different rates. Each reports the snapshot it consumed, and the same scene, epoch and revision must resolve to the same frame, pose, geometry and evidence.

## Task-conditioned assessment and revision (P1 research)

A task contract declares the geometric quantity, its admissible region, the required confidence and evidence freshness. For a local linearization, let H denote the marginalized measurement information and J the task Jacobian in the same tangent coordinates. The condition `ker(H) ⊆ ker(J)` identifies exact locally unobservable directions to which the task is insensitive at first order. The equivalent range inclusion has the same limitation under near-degeneracy.

For a quantitative assessment, document the residual noise model, whitening, priors and confidence calibration. Propagate uncertainty in task coordinates and compare the resulting confidence region with the admissible region, including the estimated offset from its boundary. For example, a 4.9 mm offset with 1 mm standard deviation leaves only 0.1 mm of margin against a 5 mm upper limit. A normalized variance below one alone cannot support a high-confidence acceptance. Preserve uncertainty in unsupported directions when using a pseudoinverse. Evaluate credible discrete pose modes separately when symmetry changes the task outcome.

Return `satisfied` when evidence supports the constraint at the declared confidence, `unsatisfied` when evidence supports a violation, and `unknown` when evidence is missing, expired or inconclusive. Include the revision, evidence references and reason. A spatial assessment informs TRAX, which owns the decision to continue, acquire an observation or replan.

Evaluate the same contract on initial use and after changes to its dependencies. Dependencies include entities, frame transforms, geometry, affected regions and evidence expiry. A projected pose increment can prioritize checks. Geometry revision or evidence expiry can require revalidation even with zero pose change. The consumer may continue when the contract still holds. Record which dependency or margin changed when a result becomes unsatisfied or unknown.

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

## Recorded replay and research acceptance

Use a frozen recording and retain its input digest, observations, injected or recorded correction, expected outcomes and both consumers’ revision logs. Label injected corrections in the report.

| Replay event | Observable acceptance result |
| --- | --- |
| Commit pose and surface, then revise historical pose | An already acquired snapshot remains internally consistent. Both consumers at the new revision see the corrected pose and its compatible geometry. |
| Apply a revision irrelevant to a declared task | A reference consumer checks the contract and can continue. |
| Revise task-relevant geometry across a constraint boundary | Revalidation detects the violation and reports the changed evidence and revision. |
| Let previously clear space lose freshness while pose stays fixed | Revalidation returns unknown for clearance and identifies the expired evidence. |

P0 acceptance covers publication, dual-consumer consistency and the metadata needed to replay these cases. A simple reference contract can exercise the interface. P1 evaluates the general evaluator and its research claims. On the same episodes compare ignoring revisions, replanning after every revision and contract-based revalidation. Label which revisions actually invalidate each task independently of the evaluator. Report missed invalidations alongside unnecessary replans and compare replan counts at matched miss rates. Use a physical closed-loop task to assess the operational consequences. Keep shared-computation overhead as a bounded ablation and active perception as a separate P2 study. These are planned evaluations.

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
