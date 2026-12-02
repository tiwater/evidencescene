# Frame-to-model ICP v0 独立核查

2026-11-27，Astra。在 RTX 5090 主机用 CPU 从原始 YCBInEOAT `bleach0` 重放。复核对象是主工作树尚未提交的 tracker 和 benchmark。v3 工作树只存放本报告。

**建议暂停将 v0 作为生产位姿后端，也暂停扩大到位姿图工程。** 两次独立重放精确复现 40 帧 ADD 3.91 mm、663 帧 ADD 109.39 mm 和确定性。全程对照的 cached composed-native 为 28.52 mm。更直接的阻断证据出现在第 165 帧，恢复分支把已经约 50° 错的位姿推到 129° 错，并立即融合进模型。第 161–200 帧有 34 个普通 `tracked` 输出，平均错 125.34°，平均内点率 0.981。第 151–165 帧的控制实验同时发现局部求解保留了大部分角度初值误差，以及错误位姿融合造成的额外损害。交接中的“头十帧就严重污染，故 oracle 错 45–140 mm”缺乏这版代码与数据的支持。

## 评分、时延与确定性

| 窗口 | 系统 | 有效 / 应计 | 均值 ADD / ADD-S (mm) | ADD ≤10 mm | ADD / ADD-S AUC | 冻结 p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| 0–39 | ICP | 39/39 | 3.912 / 2.830 | 39/39 | .961 / .972 | 7.96 / 9.33 |
| 0–39 | composed-native | 39/39 | 1.818 / 1.616 | 39/39 | .982 / .984 | 36.88 / 60.58 |
| 0–662 | ICP | 627/662 | 109.393 / 39.043 | 143/662 | .217 / .577 | 10.69 / 14.00 |
| 0–662 | composed-native | 655/662 | 28.524 / 13.744 | 151/662 | .707 / .853 | 45.31 / 67.99 |

- 663 个 RGB 时间戳逐项等于 baseline receipt 的 `timestamp_ns`，序号 0–662 连续。读者按 RGB stem 找原始 `depth/*.png` 和 `gt_mask/*.png`，使用同一 `cam_K.txt`。标注按 `0000000.txt` 到 `0000662.txt` 的序号配对，旋转经 SVD 投影到 SO(3)。基线是用 reference mask 的既有 composed-native 逐帧记录，本次重新评分；没有重跑 native 推理。
- 计分旋转和平移统一到 CAD 坐标约定，估计右乘 `inv(est[0]) @ ref[0]`，使用 2,621 个 CAD 点。ADD 对应同名点，ADD-S 从估计点到参考点找最近邻。均值只取有效帧；阈值召回与 0–100 mm 归一化连续 AUC 包含所有非初始帧，缺帧贡献 0。ICP 的 627 个有效输出含两次 `reanchored`，35 次 `not_observable` 全部扣入召回分母。前 40 帧标注相对第 0 帧的最大 CAD 原点位移仅 0.302 mm、最大转角 0.017°。
- 时延使用第 1 帧起每帧记录的 `latency_ms`，包含失败和 ICP 模型融合，图像读取/解码在 ICP 计时外。冻结短窗的 p95 是 9.33 ms，HANDOFF 写作 9.56。独立第一对重放短窗 p50 为 8.04/8.04 ms，全程为 10.66/10.61 ms；复核运行期间也见到短窗 11–12 ms。两路计时边界及当时负载没有同时测量，无法据此推算产品端到端加速比。
- 冻结 663 帧文件虽写 `deterministic_across_runs: true`，同时写 `runs: 1`，脚本的 `all(... for other in runs[1:])` 在此空集恒真。独立复核确实运行两个全新实例，逐帧有效性、状态与每个有效 4×4 输出均相同（`np.array_equal`）。缺失置相同 NaN 的 663×4×4 float64 数组 SHA-256 均为 `eed107737cb6c815fabfdd856060ffaaaccdb00921844d1cc6d84772e2a8e7c3`。此结果适用于本机和锁定输入。专项单元测试 3 个通过。

原始定义与冻结记录见 [评测入口](/home/hugh/tc/evidencescene/benchmarks/replacements/2026-11-27-frame-to-model-icp/eval_sequence.py)、[评分器](/home/hugh/tc/evidencescene/evidencescene/metrics/pose_metrics.py:247)、[40 帧收据](/home/hugh/tc/evidencescene/benchmarks/replacements/2026-11-27-frame-to-model-icp/results/bleach0-40.json)、[663 帧收据](/home/hugh/tc/evidencescene/benchmarks/replacements/2026-11-27-frame-to-model-icp/results/bleach0-663.json) 和 [native 逐帧记录](/home/hugh/.cache/evidencescene-public-runs-20261121/composed-native/ycb-reference/bleach0/results.json)。

## 错误锁定、轴与拒绝帧

令 `G[i] = ref[i] @ inv(ref[0])`，`P[i]` 是 tracker 原始输出。对 `R(G[i]).T @ R(P[i])` 取主值旋转向量 `v`，它属于 Frame-0 坐标系。CAD 最长 PCA 轴（符号任意）为 `a = (−.0630, −.0054, −.9980)`，在该坐标系中是 `u = R(ref[0]) @ a = (−.6690, −.5518, .4979)`。下表分别平均 `||v||`、`|v·u|` 和 `||v−(v·u)u||`，各量单位为度。垂轴指垂直瓶身 CAD 长轴的旋转分量，与世界竖直方向无关。

| 帧（零基，含两端） | 样本 | 旋转 | 沿轴 | 垂轴 | 内点率 | RMSE (mm) |
|---|---:|---:|---:|---:|---:|---:|
| 1–140，全部为 tracked | 140 | 2.47 | 1.69 | 1.77 | 1.000 | 1.90 |
| 141–160，全部时刻 | 20 | 22.31 | 10.25 | 19.50 | .932 | 18.79 |
| 141–160，已发布 | 14 | 13.55 | 7.19 | 11.19 | .967 | 9.15 |
| 161–200，全部时刻 | 40 | 117.93 | 44.49 | 108.98 | .961 | 14.68 |
| 161–200，已发布（含一次重锚） | 35 | 125.45 | 45.92 | 116.70 | .981 | 11.12 |
| 161–200，仅普通 tracked | 34 | 125.34 | 45.70 | 116.67 | .981 | 11.03 |

“全部时刻”用于重建漂移叙事。其中拒绝帧返回上次接受的 pose，配套的内点率和 RMSE 却描述该次被拒的候选，不能逐帧将两者当作同一估计的置信度。最后一行只包含已发布的普通结果，其角误差范围为 121.80°–131.62°。HANDOFF 的 117.8°/7.2°/117.4° 可以用第 **161–199** 帧和未经变换的 CAD 轴直接投影到 Frame-0 旋转向量复现。按含两端及同系投影修正后，垂轴仍占主导，绕瓶身长轴的连续对称性不足以解释错锁。[HANDOFF](/home/hugh/tc/evidencescene/benchmarks/replacements/2026-11-27-frame-to-model-icp/HANDOFF.md)

第 165 帧是一个可定位的转折。同一帧真值下，上次接受位姿角误差 49.54°、ADD 73.55 mm，恢复后为 129.15°、163.10 mm。两估计之间转过 85.55°；新结果内点率 .965、RMSE 14.3 mm，通过发布和融合。第 150 帧已经错约 20°，第 160 帧对 held pose 已错约 51°，故重锚解释了骤变，先前漂移另有来源。

恢复只在种子上保留旧旋转，随后 `prior_weight=0` 调用完整 6-DoF ICP。接受条件只检查对应数、内点率和 RMSE；通过后立即更新位姿并融合。配置声明 `maximum_rotation_step_deg=45`、`maximum_translation_step_m=.20`，在此版模块没有读取这两个值的运行时分支。内点率分母又只含投影进有效掩码且四邻深度有效的对应，30 mm 以内的法向残差均算内点，缺少全模型/轮廓覆盖约束。另一个可核查的求解器细节是首个有对应的尺度结束后即 `break`，通常只在粗层求解，随后做全分辨率诊断。该分支对捕获失败的独立贡献尚未单独测量。[配置](/home/hugh/tc/evidencescene/evidencescene/tracking/frame_to_model_icp.py:289)、[常规发布及恢复提交](/home/hugh/tc/evidencescene/evidencescene/tracking/frame_to_model_icp.py:538)、[恢复种子、优化和接受](/home/hugh/tc/evidencescene/evidencescene/tracking/frame_to_model_icp.py:675)、[尺度退出](/home/hugh/tc/evidencescene/evidencescene/tracking/frame_to_model_icp.py:825)、[内点率](/home/hugh/tc/evidencescene/evidencescene/tracking/frame_to_model_icp.py:875)

## 第 151–165 帧的单步 oracle 与地图对照

每个目标帧分别给 `_align` 上一帧真值 `G[i−1]` 或当前真值 `G[i]`。固定其他参数，输出永不反馈。单帧地图仅含第 0 帧。冻结地图截至第 150 帧。在线地图使用真实 tracker 的既有发布/融合历史；参考地图使用**相同帧、相同深度、相同融合时刻**，只把融合位姿换成 `G[j]`。两类逐帧地图都只使用目标帧之前的数据。参考地图仍包含传感噪声、部分视野与标注误差。表中均为 15 帧中位数，“过门”使用现有三个数值条件，所有候选均计入误差。

| 地图 | 初值 | Frame-0 原点平移 (mm) | CAD 原点平移 (mm) | 旋转 (°) | ADD (mm) | RMSE (mm) | 过门 |
|---|---|---:|---:|---:|---:|---:|---:|
| 上一帧真值直接保持 | 上一帧 | 54.24 | 7.97 | 3.71 | 9.29 | — | — |
| 仅第 0 帧 | 上一帧 | 58.72 | 9.64 | 3.96 | 9.80 | 6.86 | 15/15 |
| 仅第 0 帧 | 当前帧 | 6.20 | 7.12 | .37 | 7.12 | 5.22 | 15/15 |
| 冻结在线地图 150 | 上一帧 | 58.01 | 14.12 | 4.12 | 14.68 | 9.65 | 11/15 |
| 冻结参考地图 150 | 上一帧 | 60.63 | 9.01 | 4.09 | 9.86 | 9.74 | 15/15 |
| 在线地图至 i−1 | 上一帧 | 56.05 | 16.34 | 4.17 | 16.51 | 32.38 | 5/15 |
| 参考地图至 i−1 | 上一帧 | 60.65 | 9.41 | 4.06 | 9.66 | 8.51 | 15/15 |
| 在线地图至 i−1 | 当前帧 | 6.01 | 14.85 | .84 | 14.85 | 29.07 | 6/15 |
| 参考地图至 i−1 | 当前帧 | 7.34 | 8.97 | .29 | 8.97 | 7.30 | 15/15 |

**“45–140 mm”需要指明原点与地图。** 在线地图、上一帧 oracle 的 Frame-0 原点误差最小/最大为 23.62/136.85 mm，CAD 原点为 8.83/46.56 mm，ADD 为 9.04/47.03 mm。只用第 0 帧地图时，Frame-0 原点仍可错到 139.11 mm，而最大 ADD 是 19.83 mm。CAD 原点起始距相机约 0.96 m，绕物体的几度转动足以在远端相机原点产生明显杠杆效应。原始探针没有随交接归档，45 mm 下界的特定配置或取样索引无法核实。

**捕获能力存在局限。** 即便使用参考位姿融合的地图，上一帧真值作种子时，输出的角误差中位数 4.06°，起始为 3.71°，物体 ADD 从 9.29 变为 9.66 mm。相同地图从当前帧真值起步，角误差降至 .29°。这个局部目标允许明显的初始化依赖；一次步长窗口不足以刻画全局捕获半径，也无法证明所有快速运动都不可恢复。

**污染在推移期间可直接测到。** 标准在线运行第 1–10 帧的 RMSE (mm) 依次为 0.79、1.02、1.12、1.01、1.08、1.37、1.31、1.28、1.45、1.45。进一步把两图中每个体素中心（存储的观测均值）与同一 Frame-0 下的 CAD 采样点作最近邻距离，报告体素等权 p95。两组在第 10 帧几乎相同；差距在推移中扩大，快速段后尾部尤其明显。这个量包含 CAD 采样间距，适合对照两图。相同初值、替换融合位姿后 RMSE 和通过率的改善独立支持地图损害；单一序列无法给捕获不足、错融与恢复分别分配因果占比。

| 地图至帧 | 0 | 10 | 140 | 150 | 155 | 165 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 在线，最近 CAD 距离 p95 (mm) | 7.81 | 8.33 | 9.62 | 16.00 | 24.74 | 25.77 | 152.73 |
| 参考位姿融合，相同事件 (mm) | 7.81 | 8.35 | 9.09 | 9.25 | 9.24 | 9.43 | 9.61 |

## 后续判据与许可边界

在隔离的对照实例中，仅丢弃相对上一接受姿态转过 45° 以上的恢复提案。161–200 帧得到 **40/40 次拒绝，0 次发布**，原版则发布 35/40。这个对照消除了此次错误发布，也暴露出恢复覆盖的代价。该 guard 只用于本次审查，未改仓库源码。

**建议的最小验收实验**是在同一前缀重跑实际发布路径，并把结果按“错误发布数 / 已发布数 / 应发布时刻”同时报告。预先指定 161–200 帧旋转误差超过 90° 的发布数为 0，有效覆盖至少达到 35/40，并要求第 165 帧的旧错误候选不进入地图。再用同一 663 帧计分入口比较候选输出、ADD、AUC 和延迟；若要继续作为替代方案，首先达到可比的 composed-native 全程 28.52 mm ADD、.707 ADD AUC 和 655/662 有效数。应在另一独立序列上验证后才推断推广性。45° guard 已失败于覆盖判据。目前可以保留 v0 作为 CPU 局部优化器实验。未经独立约束的重锚、融合与粗层提前退出值得优先做小范围因果对照。

许可需单独决策。固定版本 `NVlabs/BundleSDF@ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1` 的顶层 §3.3 将其覆盖的工作及衍生作品限定于非商业研究或评估，并列有 NVIDIA 及其关联方例外；子目录载有 Rutgers 三条款 BSD 许可。项目 runner 第 837 行导入顶层 `bundlesdf.BundleSdf`，第 910 行构造该类，`tracking_only` 同样走此入口。子目录条款本身不足以确认整个调用链的商业授权。建议由法务在具体文件、依赖和调用路径上判定可用范围，再决定独立实现的投入。[固定版本顶层许可](https://github.com/NVlabs/BundleSDF/blob/ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1/LICENSE.txt)、[固定版本子目录许可](https://github.com/NVlabs/BundleSDF/blob/ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1/BundleTrack/LICENSE)、[runner 导入](/home/hugh/tc/evidencescene/evidencescene/tracking/pinned_bundletrack_runner.py:837)、[构造入口](/home/hugh/tc/evidencescene/evidencescene/tracking/pinned_bundletrack_runner.py:910)

## 复核方法

输入来自本机 `~/.cache/evidencescene-public-ycbineoat/bleach0`，baseline 和模型绝对位置见下方代码。主工作树 HEAD 为 `e9dc396bd6352a40ca80e845708a0bc13e7c1143`。原型尚未跟踪，识别它需同时核对 tracker SHA-256 `7571e9353219597e6fa7d2f8440739217e757a1cdd0ac0cec6e3a0c170bc92d4` 和评测脚本 `af247a72da26761569a5137d276c95d10ace0bf0f16bf84cd7bfcd1d4750d53c`。CAD 文件为 `0a8ada8dc4de0b414e4f85794c1317404cd60472609ab927cd933f8c78bd6e73`，baseline 逐帧记录为 `c836db4e51b52c72dfcec5f582ca07d59c618449604a145fe54a1042c4b1c67c`。本机 Python 3.10、NumPy 1.21.5、SciPy 1.8.0、OpenCV 4.5.4；探针限制 BLAS、OpenMP、OpenCV 为单线程。

从报告中直接提取下方唯一 Python 代码块运行。它新建 tracker 两次，重算分段并进行隔离对照，不依赖临时输出或改动 tracker 源文件。

```bash
cd /home/hugh/tc/evidencescene
report=/home/hugh/tc/evidencescene-v3.0/docs/benchmarks/pose-tracker-independent-review.md
awk '/^```python$/{active=1; next} active && /^```$/{exit} active{print}' "$report" |
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -
python3 -m pytest tests/test_frame_to_model_icp.py -q
```

<details>
<summary>展开可执行的复核与对照代码</summary>

```python
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)
bench = Path("benchmarks/replacements/2026-11-27-frame-to-model-icp").resolve()
sys.path.insert(0, str(bench))
import eval_sequence as ev

seq = Path.home() / ".cache/evidencescene-public-ycbineoat/bleach0"
base = Path.home() / ".cache/evidencescene-public-runs-20261121/composed-native/ycb-reference/bleach0/results.json"
cad = np.loadtxt(seq.parent / "models/021_bleach_cleanser_points.xyz")
ref = np.array(ev._load_reference_poses(seq / "annotated_poses", 663))
g = ref @ np.linalg.inv(ref[0])
cfg = ev.IcpTrackerConfig(voxel_size_m=.004, integrate_every_n_frames=2)
axis = np.linalg.eigh(np.cov(cad.T))[1][:, -1]
axis0 = ref[0, :3, :3] @ axis
cad0 = cad @ ref[0, :3, :3].T + ref[0, :3, 3]
tree = cKDTree(cad0)
norm = np.linalg.norm

def degrees(matrix):
    return np.rad2deg(Rotation.from_matrix(matrix).as_rotvec())

def error(p, i):
    diff = p - g[i]
    delta = cad0 @ diff[:3, :3].T + diff[:3, 3]
    return [1000 * norm(diff[:3, 3]), 1000 * norm((diff @ ref[0])[:3, 3]),
            norm(degrees(g[i, :3, :3].T @ p[:3, :3])),
            1000 * norm(delta, axis=1).mean()]

stems = ev.FolderRgbdSequenceReader(seq).stems
records = json.loads(base.read_text())
assert len(stems) == len(records) == 663
assert all(r["index"] == i and r["timestamp_ns"] == int(stems[i])
           for i, r in enumerate(records))
assert [p.stem for p in sorted((seq / "annotated_poses").glob("*.txt"))] == [
    f"{i:07d}" for i in range(663)]

runs = [ev._run_tracker(seq, 663, cfg) for _ in range(2)]
poses, latencies, diag = runs[0]
assert ev._poses_equal(poses, runs[1][0])
assert [d["status"] for d in diag] == [d["status"] for d in runs[1][2]]
for p, times, _ in runs:
    packed = np.array([m if m is not None else np.full((4, 4), np.nan) for m in p])
    print("pose digest", sha256(packed.tobytes()).hexdigest())
    print("p50/p95 ms", [np.percentile(times[1:n], [50, 95]) for n in (40, 663)])
base_poses, base_times = ev._load_baseline(base, 663)
for n in (40, 663):
    for name, p in (("icp", poses), ("composed", base_poses)):
        print(n, name, ev._score(p[:n], ref[:n], cad, True))
    print("baseline p50/p95 ms", np.percentile(base_times[1:n], [50, 95]))

held = [poses[0]]
for p in poses[1:]:
    held.append(p if p is not None else held[-1])
for lo, hi in ((1, 140), (141, 160), (161, 200), (161, 199)):
    for selection in ("all", "published", "tracked"):
        ids = [i for i in range(lo, hi+1) if selection == "all"
               or selection == "published" and poses[i] is not None
               or selection == "tracked" and diag[i]["status"] == "tracked"]
        v = degrees(np.array([g[i, :3, :3].T @ held[i][:3, :3] for i in ids]))
        axial = v @ axis0
        print(lo, hi, selection, len(ids), norm(v, axis=1).mean(),
              abs(axial).mean(), norm(v-axial[:, None]*axis0, axis=1).mean(),
              np.mean([diag[i]["inlier_ratio"] for i in ids]),
              1000*np.mean([diag[i]["rmse_m"] for i in ids]))
        if selection == "all":
            mixed = v @ axis
            print("mixed coordinates", abs(mixed).mean(),
                  norm(v-mixed[:, None]*axis, axis=1).mean())
print("warm-up mm", [1000*d["rmse_m"] for d in diag[1:11]])
print("0..39 maximum relative to frame 0", norm(degrees(g[:40, :3, :3]), axis=1).max(),
      1000*norm(ref[:40, :3, 3]-ref[0, :3, 3], axis=1).max())
print("frame 165 before/after recovery", error(held[164], 165), error(held[165], 165))
print("unrefined prev min/median/max",
      np.percentile([error(g[i-1], i) for i in range(151, 166)], [0, 50, 100], axis=0))

# Twin maps use the same depth, masks and integration events as normal tracking.
# Capturing the actual _integrate calls also covers successful recovery updates.
class MapPair(ev.FrameToModelIcpTracker):
    def _integrate(self, depth, mask, K, pose):
        super()._integrate(depth, mask, K, pose)
        truth._integrate(depth, mask, K, g[i])

online = MapPair(cfg)
truth = ev.FrameToModelIcpTracker(cfg)
first = ev.FrameToModelIcpTracker(cfg)
frozen = {}
rows = defaultdict(list)
for i, f in enumerate(ev.FolderRgbdSequenceReader(seq, max_frames=201)):
    if i == 0:
        truth.track_registered(f)
        first.track_registered(f)
    if 151 <= i <= 165:
        mask = f.mask.astype(bool)
        depth = np.where(mask, f.depth_mm.astype(float)/1000, 0)
        depth[(depth < cfg.minimum_depth_m) | (depth > cfg.maximum_depth_m)] = 0
        maps = {"frame0": first, **frozen, "online": online, "reference": truth}
        for name, tr in maps.items():
            for init, j in (("prev", i-1), ("current", i)):
                p, s = tr._align(depth, mask, f.intrinsics, g[j])
                ok = (s["correspondences"] >= cfg.minimum_inliers
                      and s["rmse_m"] <= cfg.maximum_rmse_m
                      and s["inlier_ratio"] >= cfg.minimum_inlier_ratio)
                rows[name, init].append([*error(p, i), s["rmse_m"]*1000, ok])
    online.track_registered(f)
    if i == 150:
        frozen = {"online150": deepcopy(online), "reference150": deepcopy(truth)}
    if i in (0, 10, 140, 150, 155, 165, 200):
        print("voxel to CAD p95 mm", i, [np.percentile(tree.query(
            tr._model.arrays()[0])[0], 95)*1000 for tr in (online, truth)])
for key, data in rows.items():
    a = np.asarray(data)
    print(key, "Frame-0 t / CAD t / rot / ADD / RMSE (min, median, max)",
          np.percentile(a[:, :5], [0, 50, 100], axis=0).round(2).tolist(),
          "pass", int(a[:, 5].sum()))

# Isolate the declared angular limit on recovery proposals only.
class GuardRecovery(ev.FrameToModelIcpTracker):
    def _attempt_recovery(self, depth, mask, K):
        candidate = super()._attempt_recovery(depth, mask, K)
        if candidate is not None:
            jump = norm(degrees(self.pose[:3, :3].T @ candidate[0][:3, :3]))
            if jump > self.config.maximum_rotation_step_deg:
                return None
        return candidate

guard = GuardRecovery(cfg)
guarded = []
for i, f in enumerate(ev.FolderRgbdSequenceReader(seq, max_frames=201)):
    r = guard.track_registered(f)
    if 161 <= i <= 200:
        guarded.append((i, r.status, error(r.pose, i)[2], error(r.pose, i)[3]))
published = [x[2:] for x in guarded if x[1] != "not_observable"]
print("guard 161..200", Counter(x[1] for x in guarded), "published >90 deg",
      sum(st != "not_observable" and rot > 90 for _, st, rot, _ in guarded),
      "published medians rot / ADD",
      np.median(published, axis=0) if published else None)
```

</details>
