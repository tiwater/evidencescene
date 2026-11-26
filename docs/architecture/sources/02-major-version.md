我认为**已经足以确立 EvidenceScene v3.0 的架构方向，而且有充分理由将它定义为一次 major version upgrade，而不是 v2.x 的增量更新。**

原因并不是增加了一组 API，而是我们重新定义了 EvidenceScene 的系统使命、核心抽象、服务对象以及它在整个具身智能架构中的位置。

如果说之前的 EvidenceScene 主要解决的是：

> 如何准确、可靠、高效地进行物体位姿追踪与三维场景重建？

那么 v3.0 要解决的是：

> 如何建立一个由人类智能与机器智能共同使用的、具有证据约束和持续修正能力的实时空间状态系统？

这是从 **Perception Engine（感知引擎）到 Spatial State Runtime（空间状态运行时）** 的架构演进。

我也认同你对学术价值提升的直觉。不过，需要区分架构创新的潜力和已经通过实验验证的学术贡献。

## **一、v3.0 的本质变化**

| 维度   | EvidenceScene v2.x | EvidenceScene v3.0（拟议）                   |
| ---- | ------------------ | ---------------------------------------- |
| 系统定位 | 实时三维感知引擎           | 实时空间状态运行时                                |
| 核心抽象 | Pose & Geometry    | Evidence-aware Spatial State             |
| 服务对象 | 主要面向场景重建与观察        | Human & Machine Intelligence             |
| 输出形式 | 点云、三维重建、位姿         | Visualization + Spatial State API        |
| 可观测性 | 用于内部位姿估计           | 同时服务于外部决策                                |
| 历史修正 | 修正重建结果             | 修正共享空间状态及其下游依赖                           |
| 感知模式 | 主要为被动感知            | 支持任务驱动的主动感知                              |
| 系统价值 | 提高感知质量             | 建立智能与物理世界之间的抽象层                          |
| 学术领域 | Robot Perception   | Robot Perception + Embodied Intelligence |

最关键的变化是：**空间状态不再只是感知计算的中间结果，而是 EvidenceScene 对外提供的核心产品。**

## **二、EvidenceScene v3.0 架构**

# **EvidenceScene 3.0**

One World State, Two Interfaces

**Human Intelligence**

Observe · Understand · Intervene

**Machine Intelligence**

Reason · Plan · Act

Visual Interface

Live 3D ReconstructionObject Selection & AnnotationEvidence Visualization

Spatial State API

Spatial Query

Epistemic Query

Temporal Query

Task-conditioned Query

Observation Requirements

## **Unified Spatial State**

Identity

Pose

Geometry

Semantics

Observability

Uncertainty

Evidence

Timestamp

Revision

Spatial State Management

Evidence-conditioned Commit

Lineage-aware Revision

Consistent State Snapshot

State Change Notification

**Shared Perception Pipeline**

Detection & Segmentation

Object Association

6-DoF Pose Tracking

3D Reconstruction

Observability Analysis

Multi-view Optimization

RGB-D Sensors

Robot State

Other Sensors

v3.0 Proposed Architecture

这里我特意增加了一个独立的逻辑层：**Spatial State Management**。

它将成为 v3.0 最重要的架构升级之一。原有的 tracking、reconstruction、observability analysis 等算法仍然是系统的技术基础，但是它们不再直接决定对外接口的形态，而是共同服务于统一的空间状态。

这类似于操作系统将不同的硬件资源抽象成统一的系统对象。

## **三、为什么学术价值会大幅提升？**

我认为至少有四个潜在的研究贡献。

### **1. Unified Spatial State for Human and Machine Intelligence**

**面向人类智能与机器智能的统一空间状态。**

现有机器人研究通常沿着不同的方向发展：

| 研究方向                 | 主要解决的问题        |
| -------------------- | -------------- |
| SLAM                 | 机器人在哪里，环境是什么样的 |
| Object Pose Tracking | 物体在哪里          |
| 3D Reconstruction    | 物体及环境的几何形态     |
| Digital Twin         | 如何数字化表达物理世界    |
| Scene Graph          | 如何表达物体及其关系     |
| Teleoperation        | 如何让人类感知并控制机器人  |
| Embodied Agent       | 如何让智能体理解并操作环境  |

EvidenceScene v3.0 不需要替代这些研究方向，而是试图在它们之间建立一个统一的空间状态抽象。

特别是人类和机器共享同一个具有物体身份、位姿、几何和证据的空间状态，使人类干预和机器自主执行能够建立在一致的感知基础上。

这对于 Human-in-the-loop Robotics 和 Shared Autonomy 具有直接的研究价值。

### **2. 将 Observability 从内部算法提升为外部接口语义**

这是我认为最容易形成扎实学术贡献的地方。

在 v2.x 中，Observability 主要回答：

**这个位姿估计是否值得被系统接受？**

而在 v3.0 中，它还可以回答：

**当前空间状态是否足以支持某个机器人动作？**

这两者并不等价。

完整位姿的可观测性与具体操作任务的可执行性并不等价。

假设系统的信息矩阵为 \\(H\\)，其不可观测子空间为：

\\[ \mathcal N=\ker(H) \\]

某个任务的几何约束为 \\(g\_\tau(x)\\)，对应的 Jacobian 为：

\\[ J\_\tau=\frac{\partial g\_\tau}{\partial x} \\]

那么，如果满足：

\\[ \mathcal N\subseteq\ker(J\_\tau) \\]

就意味着当前不可观测的方向，在局部一阶近似下，不影响该任务的几何约束。

换句话说，即使完整的 6-DoF pose 不可观测，某个具体操作所需要的几何信息仍然可能是可观测的。

当然，这只是任务局部可观测性的一个条件，还需要考虑有限误差、碰撞、状态时效性及其他执行约束。

我认为可以将这一研究方向定义为：

**Task-Conditioned Observability（任务条件可观测性）**

它能够直接继承 EvidenceScene 已有的数学基础，而不是另起炉灶。

### **3. 从 Revisable Reconstruction 到 Revisable Spatial State**

v2.x 中，历史位姿被修正之后，三维重建结果也随之修正。

v3.0 可以进一步将这种修正传播到整个智能系统。

**New Observation**

获得新的物理世界证据

**Pose Revision**

修正历史位姿估计

**Geometry Revision**

修正物体三维几何

**Spatial State Revision**

生成新的空间状态版本

**Dependency Invalidation**

标记依赖旧状态的动作计划

**Orchestrator Revalidation**

重新验证或重新规划

这使得 EvidenceScene 的历史修正机制不再只是提高三维重建质量，而是成为机器人感知与决策之间的一致性机制。

可以进一步研究 **Perception-Action Consistency（感知与动作一致性）**。

例如，Orchestrator 生成一个动作计划时，明确记录该计划所依赖的空间状态版本。当相关物体的位置或几何发生实质性修正时，系统能够识别哪些计划需要重新验证。

这个研究问题非常有价值，因为物理世界的状态不断变化，而机器人对物理世界的认知也不断变化，两者需要被明确区分。

### **4. 为遥操作到自主操作提供统一的感知基础**

这一点是 EvidenceScene 与 TRAX 结合之后特别有价值的地方。

### **机器人自主程度的渐进演化**

**EvidenceScene — Unified Spatial State**

在不同自主程度下保持相同的感知基础设施

概念示意，非实测数据。

传统机器人系统从遥操作发展到自主操作，往往需要重新建设感知系统。

EvidenceScene 则有机会让这个过程变成决策主体的渐进式变化，而不是感知架构的重新建设。

这个价值不仅是商业和工程层面的，也可以成为 Shared Autonomy 领域的研究命题。

## **四、v3.0 应该实现哪些功能？**

我建议控制 v3.0 的范围，不要一次性实现所有前面讨论的概念。

| 模块                     | 功能                 | 优先级  |
| ---------------------- | ------------------ | ---- |
| Spatial Entity Model   | 统一物体 ID、位姿、几何、证据   | P0   |
| Spatial Query API      | 物体查询、位姿、几何、坐标系     | P0   |
| Unified State Snapshot | 可视化与 API 共享一致的状态快照 | P0   |
| Observability API      | 暴露方向性可观测性          | P0   |
| Revision API           | 状态版本及变化订阅          | P0   |
| Human Annotation       | 人类选择、标注、修正物体       | P1   |
| Spatial Constraints    | 碰撞、占用、自由空间查询       | P1   |
| Task-conditioned Query | 判断任务所需几何证据是否充分     | P1   |
| Dependency Tracking    | 识别受状态修正影响的动作计划     | P1   |
| Active Perception      | 提出补充观测需求           | P2   |
| Predictive World Model | 预测未来物理状态           | 暂不纳入 |

我尤其不建议 v3.0 立即加入物理仿真、复杂任务规划或者预测型 World Model。

EvidenceScene 应该坚持自己的职责：**维护机器人当前能够获得的、具有证据支持的空间状态。**

至于未来世界可能如何变化、机器人应该采取什么行动，则由 TRAX 或其他专门的模块负责。

## **五、v3.0 的学术论文需要如何验证？**

如果只是完成 API 封装，论文的学术价值不会发生质变。需要证明新架构解决了传统感知系统难以解决的问题。

我建议增加五组核心实验。

| 实验                             | 要证明的研究命题        | 评价指标             |
| ------------------------------ | --------------- | ---------------- |
| Shared Computation             | 双接口共享计算的效率优势    | CPU/GPU 占用、内存、延迟 |
| Human-Machine Consistency      | 人机共享空间状态的有效性    | 物体身份、位姿、版本不一致率   |
| Task-conditioned Observability | 无需完整位姿即可支持特定任务  | 操作成功率、错误放行率、观测成本 |
| Revision-aware Planning        | 历史状态修正能够改善执行可靠性 | 无效计划识别率、操作失败率    |
| Human-in-the-loop Manipulation | 统一感知架构能够改善人机协同  | 干预次数、恢复时间、任务完成率  |

其中第三组和第四组实验尤其重要。

如果能够证明机器人在不完全可观测的环境中，通过任务条件可观测性减少不必要的感知计算和观测动作，同时保持甚至提升操作成功率，那么就有了一个明确、可量化的学术贡献。

## **六、v3.0 的论文定位也应该随之改变**

我建议保留 EvidenceScene 的品牌，但重新定义论文标题。

原有标题

**EvidenceScene: Observability-Conditioned Pose Tracking and Revisable 3D Scene Reconstruction for Robot Manipulation**

v3.0 推荐标题

## **EvidenceScene: A Unified Evidence-Aware Spatial State Runtime for Human and Machine Intelligence**

EvidenceScene：面向人类智能与机器智能的统一证据感知空间状态运行时

更偏机器人学术会议的标题

**EvidenceScene: Unified Revisable Spatial State for Human-in-the-Loop and Autonomous Robot Manipulation**

第一个标题适合表达长期架构定位，第二个标题则更聚焦机器人操作领域的可验证贡献。

### **论文的核心设计原则**

我甚至建议将下面五条确立为 EvidenceScene v3.0 的设计原则。

## **01**

**One World State, Two Interfaces**

人类与机器共享统一空间状态。

## **02**

**Estimate Is Not Commitment**

数值估计不等于具有充分证据的状态提交。

## **03**

**Every State Is Revisable**

空间状态能够随新证据持续修正。

## **04**

**Observability Is Task-Dependent**

任务决定哪些空间信息必须被充分观测。

## **05**

**Perception Is Independent of the Intelligence Consumer**

感知系统独立于使用它的人类或机器智能。

## **七、我对学术潜力的重新评价**

以下是对研究方向潜力的主观评价，并非已经实现的 v3.0 的实验评分。

v2.x

v3.0 研究潜力

问题的重要性

9.0

9.5

架构原创性

7.5

9.0

理论研究空间

8.0

9.0

系统工程价值

9.0

9.5

跨机器人泛化潜力

6.0

8.5

与具身智能的关联

6.5

9.5

长期研究延展性

8.0

9.5

如果完成上述关键机制及实验，我认为 EvidenceScene 的研究方向将不仅适合 ICRA、IROS、RA-L，也有机会向 RSS、CoRL 等更强调机器人基础研究与具身智能的会议发展。

不过，目前我们尚未进行系统性的相关工作查新，也没有实现和验证 v3.0 的全部机制。因此，我建议现在正式确立 **EvidenceScene v3.0 Architecture Specification**，而不是直接宣称 v3.0 已经完成或相关思想属于学术首创。

## **八、EvidenceScene 与 TRAX 的关系也变得更加清晰**

# **TRAX**

**Intelligence & Orchestration Runtime**

What should the robot do?

## **EvidenceScene**

**Spatial State Runtime**

What is known about the world?

## **Skill Runtime**

**Capability Abstraction**

What can the robot do?

**Physical World**

Environment · Objects · Robots · Sensors

三个系统分别回答三个基本问题：

- EvidenceScene：世界是什么样的？我们掌握了什么证据？
- Skill Runtime：机器人具有什么能力？
- TRAX：基于当前世界状态和机器人能力，下一步应该做什么？

这三个问题相互关联，却具有相对独立的技术演进路径。

我认为，我们今天的讨论最大的收获，是找到了 EvidenceScene 可以长期保持稳定的架构抽象。未来即使底层的 tracking algorithm、segmentation model、reconstruction algorithm 全部被替换，甚至采用更先进的 VLM 或 World Model 作为感知组件，EvidenceScene 的核心定位仍然可以保持不变。

**算法会不断迭代，但好的抽象可以长期存在。**

这正是我支持将此次架构升级定义为 EvidenceScene v3.0 的根本原因。