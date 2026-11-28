# GeoMem-3DGS 投稿可行性评估与后续指导

> 评估对象：`192.10.84.72:/data/ytt/idea4`（`core/` 约 2.0k 行、`scripts/` 约 1.4k 行，以及 `outputs/*.json` 里的全部结果）
> 评估日期：2026-11-27
> 结论先行：**目前达不到 CVPR/ICCV/ECCV/NeurIPS 这一档的投稿要求。** 工程框架是完整的，但存在三类硬伤：**创新点偏增量、实验协议不够严格、增益在大部分数据集上不显著**。如果按本文的路线修整 6–8 周，有希望冲 CCF-A 会议；保守一些可以投 CCF-B / TCSVT / TVCG 这一档。

---

## 0. 一页纸总结

| 维度 | 现状评分（5 分制） | 主要问题 |
|---|---|---|
| 学术性（问题定义、方法形式化、协议严谨度） | ★★☆☆☆ | 大量手工阈值和 gate；LERF 协议在 2D 测试图像上直接跑 SAM2，和 3D 方法比较不公平；NVOS 在同一张表里混用了两种重建方式 |
| 创新性 | ★★☆☆☆ | PCD 来自 InterSplat；反投影 warm-start 和边界分裂分别与 FlashSplat、COB-GS 等已有工作高度相似；虚拟轨道视角是工程技巧。整体呈现为“A+B+C+D”的拼装 |
| 实验充分性 | ★★☆☆☆ | LERF 只有 3 个场景、每个场景 3–4 张标注视图；没有真正跑过的 SOTA baseline；ScanNet 和 SPIn-NeRF 上没有增益，SPIn-NeRF 绝对值异常 |
| 结果说服力 | ★★☆☆☆ | 平均增益几乎全部来自 figurines 一个场景；Sub-Gaussian Split 在所有实验里都 ≤0；不同版本之间结果波动大，有在测试集上调参的嫌疑 |
| 工程 / 可复现 | ★★★☆☆ | 模块化清楚，但没有 git，配置文件没有被代码读取（`tau_occ` 在 yaml 里是 0.08，代码默认 0.07），也没有随机性和方差统计 |

---

## 1. 代码现状梳理

### 1.1 方法流水线（与代码对应）

```mermaid
flowchart LR
    A["输入: 3DGS(.ply) 或 AnySplat 前馈重建"] --> B["SceneCache: 渲染 depth/alpha/RGB"]
    B --> C["covisibility.py: 3D 共视图 + Prim MST 路由"]
    B --> D["virtual_orbit.py: 宽基线时插入虚拟轨道视角"]
    C --> E["geo_memory_sam2.py: SAM2 track_step + PCD 伪点击 + 多轮 prev_logits"]
    D --> E
    E --> F["3D 粒度消歧: 深度轮廓给 SAM2 三个候选 mask 重打分"]
    E --> G["gs_mask_field.py: 反投影 warm-start + gsplat 掩码场优化 + 跨边界子高斯分裂"]
    G --> H["置信度自适应 2D/3D 融合 → 输出 mask"]
```

### 1.2 关键实现观察

| 模块 | 文件 | 实际做了什么 | 评价 |
|---|---|---|---|
| 3D 共视 + MST | `core/covisibility.py` → `build_covisibility_graph / compute_mst_routing` | 用渲染深度做 warp 和遮挡检查，得到 N×N 共视矩阵，再用 Prim 算法决定 SAM2 的传播顺序 | 只改了**传播顺序**，没有改 SAM2 memory 本身。名字叫 “GeoMem”，但几何信息并没有进入 memory attention |
| PCD 伪点击扩散 | `project_point_click_3d` | 单点反投影，按深度一致性投到其他视图作为正点击 | 与 InterSplat 的 PCD 基本相同，不能作为贡献 |
| 3D 粒度消歧 | `_score_3d_multimask_candidates` | 通过 monkey-patch SAM2 decoder，用深度紧致度和轮廓深度跳变对 3 个候选 mask 重打分 | 有一定新意，但系数（0.25/0.30/0.55/0.45/0.05/0.8）全是手调的；phase2b 的结果是**负增益**（69.27 vs 70.62） |
| 虚拟轨道桥 | `virtual_orbit.py` + `bind_scene` | 相邻视角夹角大时，用 SLERP 插入虚拟相机，渲染 RGB 后喂给 SAM2 | 由 5 个以上硬阈值 gate 控制（geo_conf≥0.55、lookat≥0.85、med≥35°/max≥60°、alpha 覆盖≥0.92）。**在 ramen、teatime、ScanNet 16 views、SPIn-NeRF v1 上实际都没有触发** |
| 3DGS 掩码场 | `gs_mask_field.py` | 反投影加权平均得到初值 → 14 步 Adam 优化每个高斯的前景 logit | 思路接近 FlashSplat（闭式解）、SAGD、Gaussian Grouping 的 voting，新意有限 |
| 子高斯分裂 | 同上 | 对模糊高斯沿边界法向一分为二，再优化 offset 和 logit | 与 COB-GS（CVPR'25，边界自适应高斯分裂）高度重合；**所有实验都没有带来增益** |
| 2D/3D 融合 | `run_interactive_session` 末尾 | `w_3d = base_w * geo_conf * alpha`，base_w 取 0.25/0.45，gs_peak<0.65 时再减半 | 典型的启发式融合，审稿人会追问“为什么是这些数” |

### 1.3 现有结果汇总

**LERF-Mask（3 个场景，在测试视图上直接跑 SAM2，`lerf_mvp_ablation.json`）**

| Mode | mIoU@1 | mIoU@2 | mIoU@3 | BIoU@3 | xIoU@1 | ms/click |
|---|---|---|---|---|---|---|
| sam2_seq | 65.37 | 77.42 | 89.05 | 86.61 | 56.82 | 55 |
| sam2_pcd | 70.62 | 77.52 | 89.05 | 86.75 | 64.53 | 47 |
| +3D 粒度 | 71.90 | 77.76 | 90.27 | 87.70 | 69.16 | 52 |
| +Orbit | **75.83** | **82.72** | **92.08** | **89.96** | 74.40 | 99 |
| full | 76.07 | 81.70 | 91.51 | 89.41 | 74.76 | 174 |

- **Orbit 的增益几乎全部来自 figurines**：ramen、teatime 上 orbit 和 3d_gran 的数字完全一样，说明 orbit 根本没有触发。
- full 在 @2/@3 上反而低于 orbit，说明 3D 掩码场加分裂会伤害 2D 精度。

**LERF-Mask 严格新视角（只在 src 视图点击，在未见测试视图上评估纯 3D 渲染，`lerf_unseen_novel_view_v2.json`）**

| Variant | unseen mIoU@1 | @2 | @3 | BIoU@3 |
|---|---|---|---|---|
| 3d_no_split | 70.81 | 82.84 | 84.80 | 79.56 |
| 3d_split | 70.56 | 82.60 | 84.51 | 79.22 |

这才是能和 3D 分割方法对比的数字。它低于 Click-Gaussian、Gaga、GOI 等论文报告的 LERF-Mask 水平（大约在 85–90 区间，**具体数字请以原文为准**），而且分裂模块是负增益。

**NVOS（`nvos_benchmark_v2.json`）**：8 个目标里只有 flower、orchids 用了静态 3DGS，其余 6 个降级为 AnySplat 448² 输入加 7 视图子集。两种设置混在一起求平均（86.02），**不能和 SA3D、SAGA 等方法的 NVOS 数字放在同一张表**。另外 v1 到 v2 之间 horns_center 从 93.3 变成 68.5、orchids 从 75.5 变成 87.2，波动很大。

**ScanNet pose-free（AnySplat，2/4/8/16 views）**：ours 相对 sam2_pcd 的差别都在 ±1 以内；4 views 时 mIoU@1 是 49.76 vs 53.81，**明显更差**；16 views 时完全相同（orbit 和 field 都没有生效）。

**SPIn-NeRF pose-free（8 views）**：sam2_seq mIoU@1 只有 **4.1**，所有方法 NoC@85 都是 5.0（上限）。SPIn-NeRF 是前向小基线场景，正常情况下 SAM2 做 1–3 次点击就能到 85–90+。**这个结果几乎可以肯定是数据或协议层面有 bug**（GT instance 的取法 `inst>0`、AnySplat 输入的非等比 448² resize、首帧选择等都需要核查）。

---

## 2. 审稿人视角的主要问题（按严重程度排序）

### P0：会直接导致拒稿

1. **创新点不聚焦、偏增量。** 四个模块里有三个能在已有工作中找到很接近的对应（PCD↔InterSplat，反投影/掩码场↔FlashSplat/SAGD/Gaussian Grouping，边界分裂↔COB-GS），剩下的虚拟轨道是工程技巧。审稿意见大概率会是 “incremental combination of existing techniques”。
2. **评估协议对 3D 分割不公平，或者不够严格。** 主表（LERF mvp）是**在评估图像本身上运行 SAM2**，本质上是多视图 2D 视频分割，却和 SAGA、Feature-3DGS 这类“从 3D 渲染 mask”的方法比较（脚本里还打印了 InterSplat Table 3 的数字）。必须明确区分 **2D-view 分割** 和 **3D/新视角分割** 两种协议，主结论应该落在后者上。
3. **增益不显著，也不稳定。** 平均增益由单一场景主导；ScanNet、SPIn-NeRF 上没有增益甚至是负增益；Split 模块在所有实验里 ≤0。消融表会直接暴露这些问题。
4. **大量手工阈值和 gate，而且看起来是在测试集上调出来的。** `bind_scene` 里有 6 个以上阈值，融合与打分里有 10 个以上系数，不同版本的结果波动又大。审稿人会质疑过拟合测试集、泛化性差。

### P1：严重削弱说服力

5. **数据规模太小**：LERF-Mask 只有 3 个场景约 10 张标注视图；NVOS 有效静态目标只有 2 个。
6. **没有真正复现的 baseline**：目前只有 SAM2 自身的变体，没有 SAGA、Gaussian Grouping、FlashSplat、Click-Gaussian、SA3D-GS、COB-GS 等方法在**同一协议**下的数字。
7. **SPIn-NeRF 结果异常**，说明 pipeline 在前向场景上可能有 bug。不排查清楚，所有 pose-free 结论都不可信。
8. **论文叙事分裂**：“Static & Sparse-View” 两条线同时讲，但 sparse 这条线（ScanNet/SPIn-NeRF）没有正面结果。

### P2：细节问题

9. 延迟只统计了单次点击，没有算 `bind_scene` 的一次性开销（2–7 s，AnySplat 更久）。需要报告总时间和显存。
10. 配置和代码不一致（`configs/lerf_mask.yaml` 没被读取，`tau_occ` 是 0.07 还是 0.08）；没有 git，也没有固定版本。
11. 点击模拟器只有一种（EDT 最大内点），没有多个随机首点击的方差统计。
12. NVOS 的 AnySplat 分支把测试图像也作为重建输入（只为了拿到 pose），需要在论文里说明，或者改用和训练视图对齐的方式获取 pose。

---

## 3. 建议的论文重定位（核心）

**原则：砍掉弱模块，只保留一个强 idea 并把它做深，其余作为 engineering 写进补充材料。**

下面三个方向任选其一，按推荐程度排序：

### 方向 A（最推荐）：真正的 “Geometry-grounded Memory” —— 让 3D 几何进入 SAM2 的记忆机制

当前代码只用几何决定传播顺序和伪点击，这还不够。建议做成 training-free 的几何记忆：

- **3D-warped Memory Prompt**：把已分割视图的 mask 和 memory 特征，借助 3DGS 深度和共视 warp 到目标视图，作为 `mask_inputs` 或者对 memory attention 加 bias（按每个 token 的可见性置信度调制 cross-attention 的 key 权重），而不是仅仅调整顺序。
- **3D Positional Memory**：把 memory token 的位置编码从 “帧号 + 2D 位置” 换成 “3D 世界坐标” 的编码，从而消除 SAM2 对时间连续性的假设。这正好对应“多视图无时序”这个核心痛点。
- **Occlusion-aware memory gating**：用 `compute_3d_warp_batch` 的 vis_conf 屏蔽被遮挡区域的记忆检索。

这样就形成了清晰的 claim：*SAM2 的记忆是为时序视频设计的；我们把它改造成由 3D 几何驱动的多视图记忆，无需训练。* 消融也很清楚：顺序（MST）→ warped prompt → 3D PE → occlusion gating。

### 方向 B：2D–3D 闭环一致性（EM 式迭代）

- E 步：SAM2 在各视图上出 mask；M 步：拟合 3DGS 掩码场；再把 3D 渲染出的 mask 和不确定性回灌给 SAM2，作为 `mask_inputs` 和负点击，迭代 K 轮。
- 给出收敛性和不动点的分析（比如把它视为在“多视图一致的 mask 流形”上的交替投影），并报告每轮的 IoU 和一致性曲线。
- 这样可以统一现有的 field 与融合模块，替换掉手调的 `w_3d`。

### 方向 C：不确定性驱动的主动交互（Next-Best-Click / Next-Best-View）

- 用 3D 掩码场的 cross-view variance（代码里已经有 `cross_view_var`）来推荐**下一次该在哪个视图、哪个位置点击**，目标是直接降低 NoC@85/90。
- 交互式分割审稿人很看重 NoC 和用户成本，这个方向容易做出显著的数字差距，也可以加一个小规模用户研究。

> [!IMPORTANT]
> 无论选哪个方向，都建议：
> - **删除或降级 Sub-Gaussian Split**（没有增益，又与 COB-GS 撞车）；如果要保留，必须在 BIoU 上做出显著提升，并且正面和 COB-GS 对比。
> - **把手工 gate 改成连续、可解释的权重**（例如由每个像素的多视图深度一致性得到几何置信度，而不是一个全局标量 `geo_confidence`），并在**独立验证集**（比如 Mip-NeRF360 或 ScanNet val 的几个场景）上定超参，测试集只跑一次。
> - 论文主线二选一：**静态 3DGS 交互分割**（主）+ 稀疏/pose-free 作为泛化实验（次）。不要两条线平行。

---

## 4. 必须补做的实验清单

### 4.1 先修 bug 并统一协议（第 1–2 周，最高优先级）

- [ ] **SPIn-NeRF 排查**：
  1. 可视化 GT 叠加 RGB，确认 `inst>0` 确实是目标物体；
  2. 用官方 `SAM2ImagePredictor` 在单张图上以 GT 的 EDT 点击做 sanity check（应该 >85）；
  3. 用官方 `SAM2VideoPredictor` 跑同样 8 帧，作为 sam2_seq 的参照；
  4. 检查非等比 resize 到 448² 对 SAM2 和 AnySplat 的影响。
- [ ] **NVOS 全部使用静态 3DGS**：fortress、horns、leaves 已经有 `model/`，但因为 `sparse/0/*.bin` 缺失才降级，需要补齐；fern、trex 需要训练 3DGS。按 SA3D/SAGA 的标准协议（参考视图涂鸦 → 测试视图 mIoU/Acc）报告 8 个目标的平均值。
- [ ] **两种协议分表**：
  - *Protocol-2D*：在被评估的视图上跑 SAM2（和 SAM2-video、InterSplat 类方法比较）；
  - *Protocol-3D*：评估视图在整个流程中完全不可见，只用 3D 渲染（和 SAGA、Gaussian Grouping、FlashSplat、Click-Gaussian 比较）。主结论放在 Protocol-3D。
- [ ] 建 git 仓库，统一 config，修复 `tau_occ` 等不一致；所有结果 JSON 记录 commit hash 和超参。

### 4.2 Benchmark 与 Baseline（第 2–5 周）

**数据集（至少覆盖 4 个）**

| 数据集 | 用途 | 指标 |
|---|---|---|
| LERF-Mask（3 场景） | 主表，Protocol-3D | mIoU、BIoU |
| NVOS（LLFF 8 目标） | 标准交互 3D 分割 | mIoU、Acc |
| SPIn-NeRF（10 场景） | 前向场景，多视图 mask | mIoU、Acc |
| 3D-OVS 或 Replica | 多物体、复杂遮挡 | mIoU |
| ScanNet（按 InterSplat/Click-Gaussian 协议） | 室内、大场景 | NoC@85/90、mIoU@k |
| Mip-NeRF360 | 360° 宽基线，定性 + 少量人工标注 | 定性 / 小规模 IoU |

**Baseline（必须在同一协议下实际跑出来，不能只抄数字）**

- 3DGS 分割：SAGA、Gaussian Grouping、FlashSplat、GaussianCut、Click-Gaussian、COB-GS（边界）、SA3D(-GS)
- 交互 / 记忆：官方 SAM2 VideoPredictor（按帧号顺序 / 按位姿最近邻顺序）、InterSplat（如果开源）
- 稀疏 / pose-free：SAM2 + AnySplat/VGGT lifting 的朴素做法、LSM 等前馈语义 3D 方法（**请核实最新开源情况**）

> [!NOTE]
> 文中具体方法名称和公开数字请在写作前逐一核实原文。这里只给出需要覆盖的方法类别。

### 4.3 消融实验（第 4–6 周）

- [ ] **逐模块消融**：在所有数据集上都要做，不能只在 LERF 上做，并报告每个场景的数字，避免平均值掩盖问题。
- [ ] **传播顺序消融**：帧号顺序 / 随机 / 位姿最近邻 / 共视 MST。
- [ ] **几何质量鲁棒性曲线**：对位姿加噪（旋转 0–5°、平移 0–5%）、对深度加噪，或者用不同迭代数（7k/15k/30k）的 3DGS，画性能随几何误差变化的曲线。这能有力支撑“几何置信度”的设计。
- [ ] **视角数和基线角度**：2/4/8/16/32 views × 平均基线角度，说明方法在什么区间有效（尤其是 orbit 或几何记忆的有效区间）。
- [ ] **超参敏感性**：tau_occ、虚拟视角数和最大间隔角、融合权重、优化迭代数。
- [ ] **点击模拟器鲁棒性**：EDT 首点击 + 5 组随机首点击，报告 mean±std。
- [ ] **效率**：一次性预处理时间、每次点击延迟、峰值显存，与 baseline 对比（SAGA 需要训练特征场，这正是 training-free 的卖点）。

### 4.4 定性与分析（第 6–7 周）

- [ ] 宽基线和自遮挡的案例（figurines 类），对比 SAM2-video 的失败
- [ ] 粒度歧义案例（部件 vs 整体）
- [ ] 失败案例分析（透明、反光、细长结构、AnySplat 漂浮物）
- [ ] 3D 掩码场导出与应用 demo（物体移除、编辑），提升影响力
- [ ] 可选：小规模用户研究（交互时间、点击数）

---

## 5. 时间规划（8 周）

```mermaid
flowchart LR
    W1["W1-2: 修 bug + 统一协议<br/>SPIn-NeRF 排查 / NVOS 全静态 / git+config"] --> W3["W3-4: 核心创新实现<br/>方向 A/B/C 选一并做深"]
    W3 --> W5["W4-5: 跑全部 baseline<br/>同一协议、同一硬件"]
    W5 --> W6["W5-6: 消融 + 鲁棒性 + 效率"]
    W6 --> W7["W7: 定性图 / 失败分析 / demo"]
    W7 --> W8["W8: 写作 + 补充材料 + 代码整理"]
```

**每阶段的 Go/No-Go 判据**

| 节点 | 判据 | 不满足时 |
|---|---|---|
| W2 结束 | SPIn-NeRF 上 sam2_seq 恢复到合理水平（大于 80），NVOS 8 个目标全部是静态 3DGS | 先别动方法，继续查 pipeline |
| W4 结束 | 新核心模块在 **至少 3 个数据集**上相对最强自身 baseline 提升 ≥2 mIoU（Protocol-3D），或者 NoC@90 下降 ≥0.5 | 换方向（A→B/C）或者降低投稿档次 |
| W6 结束 | 在 Protocol-3D 下至少 2 个 benchmark 达到或超过已发表 SOTA；在其余数据集上有效率优势（training-free、秒级） | 主打 “training-free + 效率 + 稀疏泛化” 的定位，投 B 类 / 期刊 |

---

## 6. 建议的论文结构

1. **Intro**：SAM2 的记忆为时序视频而设计 → 多视图 3DGS 没有时间连续性，存在宽基线和遮挡问题 → 现有方法要么需要逐场景训练特征场（SAGA/GG），要么只用 2D 提示传播（InterSplat）→ 我们提出无需训练的几何记忆（或闭环、主动交互）。
2. **Related Work**：3DGS 分割（特征场类 / 无训练类）、交互 3D 分割、SAM2 与视频分割、前馈 3DGS。
3. **Method**：一个核心模块（2–3 个子组件，都有公式）+ 3D 掩码场作为输出表示。
4. **Experiments**：Protocol-3D 主表 → Protocol-2D 表 → 稀疏 / pose-free 泛化 → 消融 → 鲁棒性 → 效率 → 定性。
5. **Limitations**：透明物体、几何严重失败的情形。

---

## 7. 立即可做的代码级 TODO

- [ ] `geo_memory_sam2.py`：把 `bind_scene` 中的硬 gate 改为连续权重；把 `geo_confidence` 改成逐像素版本（基于多视图深度重投影误差）。
- [ ] `geo_memory_sam2.py`：新增 `mask_inputs` 路径，把 3D warp 得到的 mask 作为非条件帧的提示（方向 A/B 的最小可行实现，大约 100 行）。
- [ ] `gs_mask_field.py`：增加 FlashSplat 风格的闭式解作为对照；Split 模块默认关闭。
- [ ] `evaluator.py`：加入 NoC@85/90 的统一实现、多种首点击策略、mean±std 统计。
- [ ] `scripts/`：合并成统一入口 `run_benchmark.py --dataset --protocol {2d,3d} --mode`，结果自动写入带 commit hash 的 JSON。
- [ ] `run_nvos_benchmark.py`：去掉 AnySplat 降级分支（或单独成表），补全 COLMAP bin。
- [ ] 清理 README 和代码注释中夸大的措辞（如 “2ms”、“strict”、“Zero 3D Pretraining” 等），以免审稿人觉得在过度宣传。

---

### 附：一句话判断

> 目前的代码是一个**完成度不错的系统原型**，但还不是一篇论文。真正需要的是：**一个能讲清楚的核心 idea、一套和 3D 方法公平比较的协议，以及在多个数据集上稳定、显著的增益。** 只要 W2 的 bug 排查和 W4 的核心模块验证能通过，这项工作是有机会冲顶会的。
