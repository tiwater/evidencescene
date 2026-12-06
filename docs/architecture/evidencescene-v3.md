# EvidenceScene 系统架构

**规范版本 1.1 · v3.3 空间关系与分层 3D 结构可供性基线 · 2026-12-05**

本文件定义共享空间状态对其生产者和消费者承诺的行为。实现进度由项目任务库记录。“必须”表示实现符合本架构的必要条件。

## 1. 系统定位与边界

EvidenceScene 是服务机器人操作的 **Evidence-Aware Spatial State Runtime**。它把连续观测转化为一份由证据支持、可查询、可修订的现场状态。人通过现场重建理解环境并介入，上层 orchestrator 通过空间 API 理解环境并规划动作。两种用途共享对象关联、位姿跟踪、观测采纳和几何融合；系统只对外发布一套实体身份、坐标关系与修订历史。这个决定称为 **One Spatial State, Two Interfaces**。

重建管线提供可观测性约束下的位姿跟踪和可修订重建。共享状态接口将这些能力纳入一项对外契约：消费者可以说明自己看到的是哪个对象、依据哪些观测、使用哪个版本，以及该判断后来是否被修订。共享的是系统对现场的估计，估计本身仍可出错。

| 系统 | 拥有的职责 | 对外边界 |
| --- | --- | --- |
| EvidenceScene | 空间估计、状态提交、几何与证据的关联、历史修订、人机两种表示 | 回答世界中已知什么，以及给定空间条件得到何种证据支持 |
| SIRA 或其他 orchestrator | 任务意图、决策、计划依赖、请求补充观测和重规划 | 读取空间状态并选择下一步行动 |
| Skill Runtime | 机器人能力、执行前提、控制和执行反馈 | 执行上层选定的技能；动作结果可形成新观测 |

EvidenceScene 可以独立运行和评估。系统边界允许在遥操作、辅助和自主操作之间转移决策权，无需更换空间状态的定义。

### 两项使命为什么需要同一个状态

在第三轮讨论中，项目发起人把两项任务放在一起：让观察者看到现场物体的重建、在需要时介入，同时让上层 orchestrator 读取物体位姿等信息、规划动作。两者都需要统一多相机坐标、关联物体身份、跟踪位姿、融合表面和修正历史。位姿决定新观测应融入哪一块表面，已经积累的几何又能约束下一次位姿估计。两端还须能指认同一物体，并知道各自使用了哪一次修正。人的选择、标注和纠正也能成为带来源的观测证据。[第三轮原话与架构图](sources/original-discussion.html#turn-3)

由此产生了第四轮讨论中的版本分界。重建管线的可观测性用于决定一个位姿能否被采纳，历史修正用于恢复重建的一致性。共享状态接口将同一能力开放给状态的消费者。规划器可以询问杯柄的方向是否足以支持一次抓取，也能在历史估计改变后识别需要复核的空间假设。随着系统从遥操作走向自主操作，谁来决定下一步可以改变，人和机器引用物体、几何、证据与修订的方式可以保持稳定。[九项架构对照、五条设计原则与实验构想](sources/original-discussion.html#turn-4)

项目页提供[同一圆柱的腕部相机观测、实体模型和两种抓取查询](https://tiwater.github.io/evidencescene/#shared-spatial-state)。[SDK 查询记录](../assets/examples/red-cylinder/state.json)给出坐标系、位姿、观测来源和逐任务判定。[输入数据](../assets/examples/red-cylinder/rgbd.npz)可在独立 SDK 中重放。

下面保留论文中用于核验接口修订一致性的历史样本。

![Cookiejar 同一修订的观测、几何导出与空间查询](figures/unified-state.svg)

图中金色点来自 Cookiejar 第 38 帧对应的几何导出。右侧查询读取同一实体和修订。[目标修订实验](figures/revision-lineage.pdf)展示同一目标更改后，两种调度策略在仿真中的实际落点。原始构思保存在[讨论记录](sources/original-discussion.html)中。

论文写作可从[原论文评价](sources/original-discussion.html#turn-1)、[五层查询能力](sources/original-discussion.html#turn-2)和[项目命名与论文问题](sources/original-discussion.html#turn-5)恢复论证脉络。开发交接和验收沿用[研发 handoff](../../EvidenceScene-v3.0.md)；[最初拟定的 Epic](sources/original-discussion.html#turn-6)保留当时的目标与措辞。

## 2. 逻辑结构与依赖方向

```text
RGB-D、标定、机器人状态、带来源的人工标注 / 上游 2D 部件提示
                   │
                   ▼
       感知生产者：关联、估计、证据检查、融合
                   │ 提交候选变更和依赖
                   ▼
       空间状态管理器（SceneStore）─── 唯一的场景提交边界
                   │ 原子发布快照和变更记录
       ┌───────────┴───────────────┐
       ▼                           ▼
   人类视觉接口              机器空间 API（含 v3.3 推理层）
   重建、选择、标注     ┌──────────┴───────────────────┐
       │                ▼                              ▼
       │      空间关系评估器                    分层 3D 结构可供性层
       │      (spatial_relations.py)           (affordance.py)
       │      连续性/分离/容器/净空/走廊         路线A几何 + 数据集目录 + 路线B投影钩子
       ▼                └──────────┬───────────────────┘
     操作者                         ▼
                         SIRA（语义/冲突恢复/重规划）→ Skill Runtime
```

生产者拥有各自的估计器或重建器，可维护工作中的候选解。状态管理器拥有场景身份、发布顺序和读者可见的绑定关系。它复用生产者的几何，通过版本引用固定内容。只有提交成功，候选结果才成为已发布事实。人机接口都从同一已提交快照派生结果。显示缓存、网络副本和查询索引须保留来源版本。各组件可以位于不同进程；部署时必须保持同一提交边界。

## 3. 状态模型

一个场景版本由四部分共同定义：**X** 为实体身份及位姿，**G** 为对象和环境几何，**E** 为支持或限制估计的证据，**V** 为版本及历史依赖。单独一帧点云无法表达实体持续性、采纳依据或历史修订。静态环境、尚未关联到对象的观测和局部自由空间证据也可属于场景。

| 记录 | 必须保持的含义 |
| --- | --- |
| 场景快照 | 不可变；包含场景游标、发布时钟、坐标关系、实体、几何引用和证据绑定。游标由 scene_id、epoch、revision 唯一标识。 |
| 实体与位姿 | 实体 ID 在场景 epoch 内稳定。位姿声明父子坐标系、变换方向、有效性及观测时间。对象可继续存在而当前位姿未知。 |
| 几何 | 指明所属实体或场景坐标系，区分实测与推断。引用固定到生产者、生产者 epoch 和几何版本。修订后的位姿须与几何相容。 |
| 证据 | 记录来源、观测 ID、时间及其时钟域。人工标注保留人工来源。自由空间判断须说明已观测的范围；未覆盖区域为未知。 |
| 修订 | 指明提交原因和受影响依赖。物体移动、历史估计改正、证据失效和实体移除具有不同含义。 |

## 4. 提交、时间与失效

一次事务在预期场景游标上验证并提交。位姿、几何和证据作为同一个可解释版本发布；若历史改正改变已融合几何，事务必须同时更新几何绑定或明确标记该绑定不可用。完整性、坐标、版本或容量校验失败时，读者继续看到上一次成功提交的快照。快照交换和变更记录写入具有同一个原子提交点。渲染、序列化和外部通知均在提交锁外执行。

观测时间回答“现场在何时被测量”；修订版本回答“系统依据哪次提交解释这次测量”。历史查询同时指定二者。迟到的修正保留原观测时间。证据新鲜度只在可比较的时钟域内计算。缓存按载荷类型规定保留窗口，超出窗口明确返回不可用。epoch 重置、游标间断或历史被淘汰时，消费者须能发现无法连续追溯并重新获得快照。

## 5. 两个接口的契约

**可视化数据接口**提供带场景游标的快照、网格、表面点及其证据引用。在 v3 中 EvidenceScene SDK 仅在调用方进程内管理 SceneStore，传输协议由消费应用自行定义；自 v4 起，EvidenceScene 作为完整的有状态空间状态服务（参见 [`evidencescene-service-architecture.md`](evidencescene-service-architecture.md)）同时支持进程内零拷贝嵌入（`SceneClient.in_process`）与独立服务守护进程（`evidencescene serve` / `SceneHTTPServer`，提供 HTTP/Unix-Socket、POSIX 共享内存/二进制 RGB-D 传输与 SSE 变更订阅）。页面、渲染器和交互控件仍由 SIRA 等消费应用提供。客户端渲染器可以抽稀、着色或选择视角，必须保留显示帧的场景游标、对象身份与坐标来源。过期、推断或缺乏观测的几何须可区分。操作者的纠正通过带来源的证据进入提交路径。

**机器空间 API**提供实体、位姿、几何、坐标变换、可观测性、证据和修订查询。一次相关查询组可以固定到同一快照。需要判断占用、自由空间或间隙时，回答包含覆盖范围、有效时间和依据。给定任务空间条件，评估器读取快照与契约，返回满足、不满足或未知，并附证据、版本和原因。观测建议属于只读的派生能力，采集动作由 orchestrator 决定。

两个接口允许不同读取速率。**相同游标必须给出相容的空间解释**。操作者选择一个对象后，机器可以按同一实体 ID 和场景游标查询当时显示的状态。快照只描述提交时的知识，执行时的有效性由消费者按契约复核。

### 5.1 空间关系评估与分层 3D 结构可供性（v3.3 扩展）

在 `SceneStore` 与机器空间 API 之上，EvidenceScene v3.3 新增两层严格保持任务/VLM/运动学无关的 3D 推理模块（严格 DAG 依赖，零环）：

![分层 3D 结构可供性架构](figures/v33-affordance-architecture.svg)

1. **通用 3D 空间关系评估层（`evidencescene.spatial_relations`）**：
   - `SpatialRelationEvaluator` 消费已标定多视角 `CalibratedCameraObservation` 并绑定至 `SceneCursor`，提供实体表面连续性（含跨相机 3D 重投影）、夹爪分离/保持（`assess_entity_separation` / `assess_grasp_retention`）、凹形容器与平托面包含关系（`assess_region_containment`，支持多物体增量 `compare_against_cursor` 与碰撞移位防误判）、多槽位净空分配（`find_free_space_in_region`）、3D 顶面抓取几何认证（`assess_grasp_geometry`，保证桌距、指宽与接近走廊净空）及只读 `ReobservationHint`。
2. **分层 3D 结构可供性层（`evidencescene.affordance`）**：
   - **下层（路线 A · 类别无关 3D 几何底座）**：直接从多视角 3D 高度场提取物理可操作结构，无需依赖物体标签——包括中空器皿径向沿口与偏心向量（`detect_hollow_rim_geometry` / `grasp_offset_from_center_xy_m`）、突出把手（`detect_protruding_handle_geometry`）、瓶颈缩径（`detect_tapered_neck_geometry`）、相机相对方向子区域（`front/back/left/right/center`）、局部 3D 平面法向 SVD 自动估轴（`estimate_local_surface_normal_xy`），以及棱柱滑动与旋转铰链关节状态跟踪（`assess_prismatic_articulation` / `assess_revolute_articulation`）。
   - **上层（数据集驱动物理知识目录）**：与源码解耦，存储在版本化 JSON 数据包 `evidencescene/data/default_affordance_catalog.json`（由 `tools/build_affordance_catalog.py` 基于 YCB、GSO、PartNet-Mobility、3D AffordanceNet、UMD 与 LVIS 分类统计编译，默认覆盖 41 类日常物理原型与 336 条同义词，并支持运行时开放词表注入）。目录只做**物理尺度校验、功能排序与安全禁区过滤**，不替代 3D 几何观测：低方差细类启用 `strict` 冲突拦截（输出 `decision="unknown"` 与近看 `ReobservationHint`，并可调用 `discover_prior_consistent_candidates` 发现满足物理先验的未绑定前景簇供 SIRA 视觉复核），高方差宽类仅输出非阻塞 `advisory_mismatch`。
   - **轻量路线 B 扩展钩子**：`project_2d_part_hints_to_3d` 与 `query_entity_affordances(..., avoid_parts, part_regions_3d, external_part_scores)` 允许上游 VLM、2D 分割或未来 3D Affordance 模型注入细小功能部位（如旋钮 `knob`、按钮 `button`、细把手 `handle`）或语义禁区（如刀刃 `blade`、装水杯沿 `rim`/`interior`），经 MAD 3D 去噪后走同一套防碰撞与走廊净空认证，合成 `rotate_control`、`press_control`、`grasp_handle` 等 3D 操作建议。

> **职责边界不变**：EvidenceScene 绝不直接调用 VLM、绝不解析自然语言任务进度、也绝不下发机械臂动作；冲突后的视觉重查、语义确认、重绑定与 6-DoF 执行闭环始终由 SIRA 或其他 orchestrator 负责。

## 6. 一次历史修正如何通过系统

相机在时刻 t 拍到杯子。生产者采纳位姿并融合表面，状态管理器在修订 r 将二者与观测关联。操作者看到杯身重建，机器按 r 查到位置，同时收到杯柄方向未知的结果。稍后的标定证据改正了 t 时刻的相机位姿。生产者重算受影响的几何，状态管理器在 r+1 一起提交新绑定与变更原因。已持有 r 的读者仍可以解释原判断；读取 r+1 的两端都看到修正后的关系。SIRA 根据计划依赖判断是否复核抓杯条件，若条件仍成立可继续执行。若路径上的自由空间证据单独过期，即使杯子没动，该间隙判断也可以变为未知。

## 7. 科研命题与架构的关系

**任务条件可观测性**研究具体动作需要哪些空间信息。例如轴向角不确定可能不影响抓杯身，却影响抓杯柄。对同一切空间中的观测信息矩阵 H 和任务雅可比 J，条件 `ker(H) ⊆ ker(J)` 描述局部一阶不可观方向对任务的影响。实际评估还须考虑弱可观方向、估计到容差边界的余量、置信水平、先验来源与离散多解。

**感知—行动一致性**研究一份已使用的空间条件在状态修订后是否仍然成立。初次评估与复核使用同一个契约。依赖可包括实体、坐标、区域、几何及有效期。研究价值取决于在相同误放行或漏报水平下，是否能减少多余观测或重规划，同时保持任务成功率。上述假设可以被实验否定；接口允许估计器、评估算法及阈值随验证结果演进。

## 8. 规范的稳定性

本文件是核心架构的权威来源。改变场景状态所有权、坐标或时间含义、提交原子性、游标身份、证据有效性或任一接口的兼容行为，必须显式修订本规范，记录变更理由、受影响的消费者和迁移方式。破坏读者兼容性的记录变更须使用新的 schema 版本。算法优化、传输协议、存储引擎、部署拓扑和实验排期可以独立演进，只要遵守上述契约。

## 附录 A · Schema v1 记录与并发语义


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

**坐标适配。** 地标观测因子对 world_from_camera 使用相机坐标下的右扰动，内部顺序为旋转在前、平移在后。上表的对外协方差采用平移在前，并须声明切空间坐标系和扰动侧。同一坐标系与扰动侧内，以置换矩阵 P 转换为 P Σ Pᵀ；改变坐标系或扰动侧还须使用相应的坐标变换。

### 当前 Python 接口中的证据与保留边界

- 读写操作报告修订冲突或容量不足时，异常的 `cursor` 记录本次校验所用的场景版本。两个写者竞争提交时，失败方在提交锁内取得胜出版本。客户端据此定位拒绝原因；重新提交前仍须读取最新快照，核对原来的实体、观测和操作。
- 位姿发布者通过 `PoseTangent` 声明优化变量的变换方向和左、右扰动。任务雅可比使用优化器列顺序 `[rx, ry, rz, tx, ty, tz]`，旋转以弧度计，平移以米计。Laval 发布的变换为 `scene_from_entity`，信息矩阵对应其逆变换的右扰动。规划端可通过 `required_tangent` 指定梯度所用的约定。来源未声明或约定不同时，查询返回未知及具体原因。旧生产者可以继续提交位姿。
- 同一快照内，`iter_candidates` 查询各相机的当前观测，`past_candidates` 查询已被替换的观测，后者保留采集时刻和最后一次可见的场景游标。帧内人工修订随该帧一起保留。历史视图与当前视图共用文本预算，并受历史条数上限约束；淘汰计数随 epoch 重置。
- 规划端可以在执行前把既有评估交给新快照复核。复核使用实体位姿自身的修订号和采集时间。无关实体更新后仍可复核原梯度；目标位姿改变后，需在新的线性化点重算梯度。历史变更记录淘汰后，这项检查仍可在当前快照上执行。

**候选观测的只读评估。** 在固定快照上，`evaluate_observation` 接受先前的空间要求，以及候选观测的 ID、切空间约定和按预期测量噪声白化的位姿雅可比 B。它用 H + BᵀB 预测成功取得独立测量后，各任务方向的局部可观测性和模型标准差。结果同时保留原评估和候选输入。它要求当前观测足够新且坐标约定一致；实际获取、可见性检查和运动代价由外部规划器处理。若新旧因子共用不确定地标，生产者需要联合消元，直接相加会重复计入证据。
