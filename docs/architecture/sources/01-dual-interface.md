我非常认同。而且按照你的这个定义，我认为 EvidenceScene 的系统边界比之前讨论的更加清晰了。

**EvidenceScene 本质上是一个统一的实时空间感知引擎，同时服务于人类智能和机器智能。**

这两个消费者对同一个物理世界有不同的访问需求：

- **Human-facing Interface**：通过直观、持续更新的三维场景重建，让人类观察者理解现场、判断异常并进行远程干预。
- **Machine-facing Interface**：通过结构化的空间状态 API，让上层 Orchestrator 理解现场、进行动作规划和自主执行。

两者不是两个独立的感知系统，而是同一个空间状态的两种表达形式。

## **一、EvidenceScene 的整体架构**

**Human Operator**

观察、判断、干预

**TRAX Orchestrator**

推理、规划、执行

**Visual Interface**

3D Scene · Object Geometry · Live Visualization

Spatial State API

get_objects()\
\
&#x20;         get_pose(id)\
\
&#x20;         get_geometry(id)\
\
&#x20;         get_observability(id)\
\
&#x20;         query_free_space()

Structured Spatial Knowledge

# **EvidenceScene**

Unified Spatial State

Object Identity

6-DoF Pose

3D Geometry

Spatial Relations

Observability

Evidence & Revision

Shared Perception Pipeline

Detection · Segmentation · Tracking · Reconstruction · Fusion · Optimization

RGB-D Cameras

Robot State

Other Sensors

一个空间状态引擎，两种消费接口

这里最重要的架构原则是：

**One World State, Two Interfaces.**

不是分别为人类和机器构建两个世界模型，而是让人类和机器共享同一个世界模型。

## **二、为什么这两项任务应该在同一个系统里？**

除了你提到的计算过程高度重合，我认为还有三个更加重要的理由。

### **1. 两者在计算上相互依赖**

点云本身确实可以作为 RGB-D 传感器的直接感知输出。但是从原始点云到一个能够持续使用的物体级三维场景，中间仍然需要大量计算。

| 计算过程                | 人类三维观察 | 机器动作规划 |
| ------------------- | ------ | ------ |
| 深度反投影               | ✓      | ✓      |
| 多相机坐标统一             | ✓      | ✓      |
| 物体识别与分割             | ✓      | ✓      |
| 物体身份关联              | ✓      | ✓      |
| 6-DoF Pose Tracking | ✓      | ✓      |
| 物体几何重建              | ✓      | ✓      |
| 遮挡与可观测性分析           | ✓      | ✓      |
| 历史状态修正              | ✓      | ✓      |
| 渲染与视觉表现             | ✓      | —      |
| 任务条件空间查询            | —      | ✓      |

两者的差异主要发生在输出层，而不是核心计算层。

甚至可以说，Pose Tracking 和 Object Reconstruction 之间存在天然的双向依赖关系。

如果将这两个模块完全拆成独立的感知系统，反而可能增加计算冗余、通信成本和状态同步难度。

### **2. 保证人类和机器对世界的认知一致性**

我认为这一点甚至比节省计算资源更重要。

假设人类操作员看到桌面上有一个杯子，准备干预机器人抓取动作，但 Orchestrator 使用的是另一套感知系统计算出来的杯子位置。

就可能出现以下问题：

- 人类看到的物体位置与机器人规划使用的位置不一致；
- 人类选择的物体与机器人识别的物体 ID 不一致；
- 人类看到的是已经修正的场景，而机器人仍然使用历史位姿；
- 人类认为某个区域没有障碍物，而机器人将其标记为未知区域。

这些问题在纯自主机器人系统中已经比较麻烦，在支持人机协同和远程干预的系统中会更加严重。

因此，EvidenceScene 应当成为人类和机器共同使用的 **Single Source of Spatial State**，即统一的空间状态来源。

当然，这并不意味着它所维护的状态一定是真实世界的准确描述，而是说人类和机器应当基于同一份可追溯、带有不确定性的世界状态工作。

### **3. 人类干预本身也可以成为感知证据**

这是统一架构能够进一步带来的价值。

例如，人类通过三维界面发现机器人识别错误，可以直接：

- 修正物体的身份；
- 标记机器人尚未识别的物体；
- 指定抓取区域；
- 标记危险区域；
- 要求系统重新观测某个物体。

这些干预可以作为带有来源标记的额外证据或约束进入 EvidenceScene，并通过状态更新机制传递给 Orchestrator。

这样，人类就不再只是机器人感知结果的消费者，也可以成为空间状态的参与者。

这对于从遥操作逐渐过渡到自主操作的机器人架构非常有价值。

## **三、我建议不要把点云作为系统的核心数据抽象**

点云应该是 EvidenceScene 的重要输入和输出形式，但我认为真正的核心抽象应该是 **Persistent Object-centric Spatial State（持久化的物体中心空间状态）**。

例如，一个物体在系统内部可以具有如下逻辑结构：

```
interface SpatialEntity {
    id: string;
    semanticLabel: string;

    pose: SE3;
    geometry: GeometryReference;

    observability: Observability;
    uncertainty: Uncertainty;
    evidence: EvidenceReference[];

    timestamp: number;
    revision: number;
}
```

这里是概念性的数据结构，并非建议直接采用这一实现。

对于同一个 SpatialEntity：

| 消费者               | 使用方式                    |
| ----------------- | ----------------------- |
| 3D Renderer       | 读取 geometry 和 pose 进行渲染 |
| Human Operator    | 观察物体、选择物体、标注区域          |
| Orchestrator      | 查询身份、位置、空间关系            |
| Motion Planner    | 获取碰撞几何与空间约束             |
| Grasp Planner     | 获取局部表面、法向及位姿            |
| Active Perception | 查询证据缺失与不可观测方向           |

这也意味着 Visual Interface 不必仅仅展示重建出来的点云，还可以展示机器当前的认知状态。

充分观测

证据不足

未知空间

建议的 EvidenceScene 可视化界面概念：不仅展示世界，也展示机器人对世界的认知程度。

这比传统的三维监控界面更有价值。人类不仅能够看到机器人看到了什么，还能够知道机器人相信什么、哪些地方存在不确定性。

## **四、EvidenceScene 与 Orchestrator 的职责边界**

虽然我赞同增加 API，但我不建议 EvidenceScene 承担过多的任务规划职责。

| EvidenceScene | TRAX Orchestrator |
| ------------- | ----------------- |
| 维护空间状态        | 维护任务状态            |
| 判断物体在哪里       | 决定操作哪个物体          |
| 判断空间证据是否充分    | 决定是否执行任务          |
| 提供几何与碰撞信息     | 调用运动规划能力          |
| 提供观测缺失信息      | 决定如何补充观测          |
| 发布空间状态变化      | 决定是否重新规划          |
| 接收人类空间标注      | 协调人类干预与自主执行       |

EvidenceScene 可以判断当前空间证据是否满足某项动作所声明的几何要求，但不应该负责决定整个任务如何完成。

另外，**共享核心计算不意味着必须共享进程或线程**。渲染、网络传输和空间查询应该具有相对独立的运行机制，避免远程观察界面的负载影响机器人动作规划所需的感知实时性。

## **五、这也可以成为论文新的核心叙事**

我现在反而认为，没有必要为了增加 API 而立即将 EvidenceScene 扩展成一个庞大的 World Model 系统。

你的原始定位已经足够清晰，而且更容易落地：

**Dual-interface Spatial Perception for Human-Robot Collaboration**

即面向人机协同的双接口空间感知。

论文的核心贡献可以重新组织为三个方面：

1. **Unified Spatial Perception**：通过共享计算过程，持续维护物体级位姿与三维几何。
2. **Human-readable Spatial Representation**：通过可修正的实时三维重建支持人类观察与干预。
3. **Machine-queryable Spatial State**：通过证据约束的空间状态 API 支持机器人自主规划与执行。

双接口设计本身未必是学术首创，机器人数字孪生、Scene Graph 和人机协同系统中已经存在类似思想。真正值得验证的原创性在于：如何通过 EvidenceScene 的 observability-conditioned tracking 和 revisable reconstruction，使两个接口共享一致、可修正、可验证的空间状态。

## **六、我认为最有价值的长期意义**

传统遥操作和自主机器人通常采用不同的感知路径：

传统架构

**Teleoperation**

Video / 3D Visualization

**Autonomous Operation**

Machine Perception

EvidenceScene 架构

**Human Intelligence**

**Machine Intelligence**

## **EvidenceScene**

**Shared Spatial State**

如果采用统一空间状态架构，那么从人工遥操作、辅助操作、半自主操作到全自主操作，底层的空间感知系统不需要发生根本变化。

变化的只是决策权和控制权在人类与机器之间的分配。

**感知系统保持稳定，智能主体可以逐步替换。**

我认为这才是 EvidenceScene 对 TRAX 整体架构最重要的贡献。它不仅降低了感知系统的重复建设成本，还为机器人从 Human Intelligence 向 Machine Intelligence 的渐进式演进提供了统一的空间基础设施。