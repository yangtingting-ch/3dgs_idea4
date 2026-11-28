# GeoMem-3DGS (`/data/ytt/idea4`) 审稿人深度批判与后续投稿指导手册

> **评估对象**：远程项目 `/data/ytt/idea4`（`GeoMem-3DGS`）代码库与现有实验产出（`lerf_mvp_ablation.json`、`scannet_posefree_16scenes.json`、`scannet_posefree_benchmark.json`、`outputs/vis/*.png`），对照本地研究方案 `3DGS_三维一致性像素级交互分割研究方案(1).docx` 及竞品论文 `InterSplat`。
> **审稿视角**：CVPR / ICCV / ECCV / NeurIPS / SIGGRAPH 3D Vision 领域审稿人标准。

---

## 一、 当前代码完成度客观盘点

### 1.1 路线发生了实质性转向（与原 `.docx` 方案对比）

当前远程代码 `/data/ytt/idea4` 已从原研究方案（“冻结 3DGS + DINO 连续特征场 + Click Query + 射线多深度采样 Decoder”）完全转向为 **Training-Free 路线（GeoMem-3DGS）**：
- 底座：冻结 **SAM2 (Hiera-Large)** + **`gsplat 1.5.2`** + 冻结 **AnySplat**（用于 Pose-Free 稀疏视角）。
- 4 个核心模块宣称：
  1. Stateful Multi-Round Refinement（跨轮保留 `prev_sam_mask_logits`）+ 3D Pseudo Click Diffusion (PCD)
  2. 3D Depth-Silhouette Multi-Mask Granularity Disambiguation（`_score_3d_multimask_candidates`）
  3. Click-Free 3DGS Virtual Orbit Bridge Synthesis（`virtual_orbit.py`）
  4. Analytical Warm-Started Volumetric `gsplat` Mask Field & Cross-Boundary Sub-Gaussian Splitting（`gs_mask_field.py`）

### 1.2 工程完成度矩阵

| 模块 / 文件 | 完成度 | 实际运行状态 | 发现的隐藏问题 / 缺口 |
| :--- | :---: | :--- | :--- |
| `core/scene_cache.py` | 95% | 已跑通 LERF-Mask COLMAP + PLY 读取与 `gsplat` RGB+ED 缓存 | 仅支持单次全量加载；无视角级缓存复用 |
| `core/feedforward_frontend.py` | 90% | 已跑通 AnySplat 2/4/8/16 视角无位姿重建 | 16 视角显存吃紧（脚本硬编码 `<11.5GB` 跳过） |
| `core/covisibility.py` | 50% | **仅 `project_point_click_3d` 被调用** | **`build_covisibility_graph` 和 `compute_mst_routing` 完全是死代码，未被 `geo_memory_sam2.py` 调用！与 README 描述矛盾** |
| `core/virtual_orbit.py` | 75% | 已在 `figurines` 上生效 | 仅适用于**物体中心外向内环拍**场景；室内 ScanNet 场景下全局 pivot 球面轨道生成伪影视角，导致指标暴跌 |
| `core/gs_mask_field.py` | 60% | 已跑通 10+5 步优化与可视化 | **存在体渲染遮挡物丢失 Bug**（`active_mask` 裁掉背景高斯后直接光栅化）；分裂未对齐边界法向；最终与 2D SAM2 线性加权，丧失严格 3D 一致性 |
| `core/geo_memory_sam2.py` | 70% | 端到端 5 种 mode 均已跑通 | 堆砌大量硬编码魔法阈值（15+ 个）；传播顺序仍是线性下标而非 3D 共视 MST |
| `core/evaluator.py` & `scripts/` | 65% | 已产出 LERF-Mask & ScanNet 16-scene JSON | **评估协议存在严重泄漏/不对等风险**（在测试集上直接跑 2D SAM2 并点击测试视角）；缺少外部 SOTA 基线对比与 3D 指标 |
| `configs/lerf_mask.yaml` | 20% | 未被任何脚本读取 | 纯占位文件 |

**工程总体评价**：从“能跑通的 MVP 原型”角度看，完成度约 **65%–70%**，代码结构清晰、干净；但从“达到顶会投稿标准”角度看，**完成度不足 35%**，且存在若干**致命的学术硬伤**。

---

## 二、 审稿人视角尖锐批判（为什么现在投稿必拒）

如果按当前代码与实验数据投稿 CVPR / ICCV / ECCV / NeurIPS，审稿人极可能给出 **Strong Reject / Reject**，核心拒稿理由如下：

### 致命伤 1：消融实验数据直接反噬核心卖点（负增益 + 退化）

直接看你服务器 `outputs/` 中的真实实验结果：

#### (A) LERF-Mask 消融（`lerf_mvp_ablation.json`）

| Mode | mIoU@1 | mIoU@2 | mIoU@3 | BIoU@1 | BIoU@3 | xIoU@1 | Latency (ms/click) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sam2_seq` | 65.37 | 77.42 | 89.05 | 62.04 | 86.61 | 56.82 | 54.70 |
| `sam2_pcd` | 70.62 | 77.52 | 89.05 | 67.37 | 86.75 | 64.53 | 47.44 |
| `ours_3d_gran` | 71.90 | 77.76 | 90.27 | 68.17 | 87.70 | 69.16 | 51.51 |
| `ours_orbit` | 75.83 | **82.72** | **92.08** | 72.15 | **89.96** | 74.40 | 99.04 |
| `ours_full` (+3DGS Field & Split) | **76.07** | 81.70 (**-1.02**) | 91.51 (**-0.57**) | **72.49** | 89.41 (**-0.55**) | **74.76** | 174.09 (**1.76×**) |

审稿人会一眼指出三个问题：
1. **核心模块 `ours_full`（体渲染 Mask 场 + 子高斯分裂）在 `@2` 和 `@3` 上全面倒退**，连你主打的边界指标 `BIoU@3` 都从 `89.96` 跌到 `89.41`，耗时却暴涨 76%！
2. **`ours_orbit` 的收益高度单一**：在 `ramen` 场景上，`ours_orbit` 与 `ours_3d_gran` 精确到小数点后两位完全一致（`74.76 / 74.42 / 92.88`）；在 `teatime` 上几乎无增益（`77.57 → 77.57`）。几乎全部提升都来自 `figurines` 一个场景。
3. **`ours_3d_gran` 在 `teatime` 上出现明显掉点**：`mIoU@1` 从 `80.03` 跌至 `77.57`（**-2.46%**），`BIoU@1` 从 `78.11` 跌至 `74.42`（**-3.69%**）。
4. **单次点击仍低于竞品 InterSplat**：你脚本注释里自己写了 `InterSplat@1 = 81.3`，而你的 `ours_full@1` 只有 `76.07`（低 5.2 个点）。

#### (B) ScanNet Pose-Free 16 场景（`scannet_posefree_16scenes.json`）——**最致命的证据**

| Views | Mode | NoC@85 ↓ | NoC@90 ↓ | mIoU@1 ↑ | mIoU@5 ↑ | mIoU@10 ↑ | xIoU@1 ↑ | xIoU@10 ↑ | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 views** | `sam2_pcd` | **6.56** | **8.25** | **53.81** | **73.47** | **79.77** | **44.40** | **78.69** | 63.8 ms |
| **4 views** | `ours_orbit` | 7.03 | 8.64 | 49.76 (**-4.05**) | 69.71 | 76.28 | 38.38 | 75.11 | 104.8 ms |
| **4 views** | `ours_full` | 7.05 | 8.62 | 49.90 (**-3.91**) | 69.98 | 75.68 (**-4.09**) | 38.52 | 74.55 | 160.6 ms |
| **8 views** | `sam2_pcd` | 7.19 | 7.89 | **52.93** | 70.10 | 76.68 | **49.45** | 72.25 | 132.5 ms |
| **8 views** | `ours_full` | **7.17** | 7.89 | 51.89 (**-1.04**) | **70.94** | **78.24** | 48.41 | **74.60** | 223.8 ms |
| **16 views** | `sam2_pcd` | 8.47 | 9.25 | 50.57 | 58.23 | **71.64** | 48.32 | **66.28** | 260.6 ms |
| **16 views** | `ours_orbit` | 8.47 | 9.25 | 50.57 *(完全退化)* | 58.23 | 71.64 | 48.32 | 66.28 | 260.2 ms |
| **16 views** | `ours_full` | **8.45** | 9.25 | **50.64** | **58.25** | 71.02 (**-0.62**) | **48.39** | 64.03 (**-2.25**) | 400.9 ms |

> **审稿人拷问**：在 ScanNet 4 视角上，加上你的创新模块后全面暴跌 4 个点；在 16 视角上，`ours_orbit` 被你的 `if self.geo_confidence < 0.55` 逻辑直接短路跳过（与 `sam2_pcd` 100% 相同），而 `ours_full` 让 `xIoU@10` 倒退 2.25%。这说明你的方法**缺乏泛化性**，只对特定桌面物体场景有效。

---

### 致命伤 2：学术创新性不足，呈现强烈的“启发式规则堆砌（Bag of Tricks）”观感

审稿人读完 `geo_memory_sam2.py` 和 `gs_mask_field.py` 后，一定会提出以下质疑：

1. **大量不可泛化的魔法超参（Magic Numbers）**：
   - `_score_3d_multimask_candidates` 短短 80 行代码里硬编码了 **15+ 个经验阈值**：`rel_d <= 0.25`、`compact < 0.62`、`area_frac > 0.65`、`iou_0 < 0.75`、`areas[0] < 0.005`、`compacts[m] >= 0.72`、`areas[m] <= 0.18`、`1.35 * areas[0]`、`iou_m >= 0.35`、`+0.55`、`+0.70`。
   - 其中 `areas[m] <= 0.18` 明显是针对 LERF-Mask 桌面小物体调出来的——一旦放到 ScanNet 室内场景（床、桌子、墙壁占比远超 18%），直接失效甚至反向惩罚正确的大物体 Mask！
2. **“伪 3D 一致性”问题（2D-3D 线性混合的硬伤）**：
   - 在 `geo_memory_sam2.py` 第 529–533 行：
     ```python
     base_w = 0.25 if (rv in clicked_real_set) else 0.45
     w_3d = base_w * self.geo_confidence * alpha_map
     probs_real[rv] = w_3d * gs_p + (1.0 - w_3d) * sam_p
     ```
   - 最终输出的 55%–85% 仍然是 **2D SAM2 的单视角预测 `sam_p`**！这意味着你输出的根本不是一个严格 3D 一致的 3DGS 分割结果，而只是“用 3D 场稍微平滑了一下 2D SAM2 的输出”。如果脱离 SAM2、直接从 3DGS 渲染任意新视角（Novel View），你根本没有报告它的 mIoU！
3. **体渲染 Mask 场存在数学级 Bug，且子高斯分裂未解决本质问题**：
   - **Bug（遮挡物丢失）**：`gs_mask_field.py` 第 140 行通过 `active_mask = (max_p_all > 0.05) & (opacities > 0.01)` 删掉了所有背景高斯，然后仅用前景候选高斯做 `gsplat.rasterization`。这破坏了体渲染的透射率方程 $T_i = \prod_{j<i}(1-\alpha_j)$——位于目标前方的前景遮挡物（背景高斯）被删掉了，导致被遮挡区域在渲染时被错误透射曝光！
   - **分裂方向盲目**：第 229 行只是沿着高斯最长轴 `max_ax` 机械对半分裂（固定 `0.45 * max_sc` 和 `0.55 * max_sc`），并没有沿着**前景/背景分割边界的法向**分裂；如果一个大高斯沿短轴或斜向跨越边界，沿最长轴分裂根本切不开边界。
   - **监督源矛盾**：3DGS 场是在拟合 **有跨视角噪声的 2D SAM2 Mask**（而非 GT），仅迭代 10+5 步 L1 loss，必然在边界处产生多视角平均模糊，这正是 `ours_full` 的 `BIoU@3` 反而低于 `ours_orbit` 的直接原因。
4. **代码与文档/声称不一致**：
   - `README.md` 明确把 `Prim MST view routing` 列为核心模块，但实际运行中 `geo_memory_sam2.py` 根本没有调用 `build_covisibility_graph` 和 `compute_mst_routing`，而是直接按列表下标前后向扫描。

---

### 致命伤 3：评估协议存在严重隐患（极易被审稿人判定为 Unfair Comparison）

1. **LERF-Mask 评估协议不对等**：
   - LERF-Mask 的 `test_mask` 仅包含极少测试视角：`teatime` 只有 **2 个测试视角**、`ramen` 只有 **3 个**、`figurines` 只有 **4 个**。
   - 你的 `run_lerf_mvp.py` 直接在测试视角上运行 2D SAM2，并且允许交互式模拟器在**所有测试视角上连续打 3 个点击**！对于 `teatime`（2 视角）和 `ramen`（3 视角），3 次点击意味着**每个测试视角都直接被用户点过了**，此时 `mIoU@3 = 92%` 测的是 2D SAM2 在测试图上的交互拟合能力，而不是 3D 分割的跨视角泛化能力！
   - 更危险的是，脚本打印行里直接把该结果与 `SAGA (56.3)`、`Feature-3DGS (63.4)`、`Click-Gaussian (85.4)`、`InterSplat (81.3)` 并列比较——而那些方法输出的是**纯 3DGS 渲染到未见测试视角的结果**。如果论文里这样放进 Table 1，审稿人会直接以“严重不公平对比 / 测试集泄漏”拒稿。
2. **外部 SOTA 基线为零**：
   - 目前所有实验只有自己和自己消融（`sam2_seq / sam2_pcd / ours_*`），没有在同一协议下跑通任何一篇顶会基线（如 InterSplat、FlashSplat、Click-Gaussian、SAGA、SA3D）。
3. **缺少 3D 维度评估与丰富数据集**：
   - 仅评估了 LERF-Mask（3 个场景）和 ScanNet 2D 投影 Mask，**没有报告任何 3D 指标**（如 3D Gaussian/Point IoU、Novel-View Pure-3DGS Rendering mIoU、跨视角重投影一致性误差）。
   - 服务器 `/data/datasets/3dgs_dataset` 上明明已经有 `3RScan`、`3rscan_mcmc_3dgs`、`scannet_3dgs_release` 等现成 3DGS 数据，尚未充分利用；经典的交互式 3D 分割基准 **SPIn-NeRF** 和 **NVOS** 也完全缺失。

---

### 致命伤 4：与竞品 `InterSplat` 的故事定位重叠且竞争力不足

你本地目录里就有 `InterSplat` 论文。审稿人一定会问：
> *“InterSplat 已经做了 Feed-Forward 3DGS + PCD + 交互式 3D 分割，你们的 Training-Free 方案在 LERF-Mask 1-click 上比 InterSplat 低 5 个点，在 ScanNet 上比最简单的 `sam2_pcd` 还差，为什么我们要接受这篇论文？”*

---

## 三、 破局之道：如何重构核心创新与故事线

好消息是，你的代码和实验里**藏着一个真正有价值、能撑起顶会的 Insight**，只是现在被粗糙的启发式和 Bug 掩盖了：

> **核心发现**：在 `figurines` 这种大基线（60°–180°）场景下，你的 **Virtual Orbit Bridge** 把 `mIoU@1` 从 `63.37` 暴拉到 `75.16`（**+11.79%**），`xIoU@1` 从 `59.66` 暴拉到 `75.38`（**+15.72%**）！
> **本质原因**：SAM2 等视频分割基座模型天然假设“相邻帧视角连续”，一旦遇到稀疏视角/大基线 3D 场景，其 Memory Attention 会彻底崩溃；而 3DGS 独有的能力是**低成本渲染任意连续过渡新视角**，可以把离散的 3D 稀疏图变成连续的“伪视频流”，将 3D 几何先验转化为 2D 基础模型最擅长的时序连续性！

围绕这一核心 Insight，建议将论文的**三大支柱**重构为严格、自洽、可验证的学术方法（**去掉所有 15+ 魔法阈值，彻底修好 3DGS 场与子高斯分裂**）：

### 支柱 1：3D 共视 MST 路由 + 目标中心测地线虚拟桥接（Target-Centric Covisibility-Guided View Bridging）
- **解决什么问题**：解决当前 `virtual_orbit.py` 在室内场景（ScanNet）暴跌、且 `covisibility.py` 的 MST 成为死代码的问题。
- **核心改动**：
  1. 真正启用 `covisibility.py` 中的 `build_covisibility_graph` 与 `compute_mst_routing`（以用户点击视角为根建最大共视生成树 MST）。
  2. **按边触发、目标中心插值**：仅当 MST 上某条父子边 $(u, v)$ 的共视重叠率 $W_{uv} < \tau_{\text{covis}}$（或视角夹角过大）时，才在该边之间插入虚拟桥接视角；且相机注视点（look-at anchor）设为**点击反投影得到的 3D 目标点 $p_{\text{click}}$**，而不是整个房间的全局几何中心！
  3. **不确定性门控（Uncertainty-Gated Bridging）**：针对 Feed-Forward AnySplat 在虚拟视角可能产生空洞/浮云的问题，计算每个虚拟视角在目标投影区域的渲染 Alpha 覆盖率与深度平滑度，若虚拟视角渲染质量低于阈值则自动拒绝插入（从根源上消除 ScanNet 4-view -4.05% 的毒化问题）。

### 支柱 2：无魔法阈值的多视角 3D 共识粒度消歧（3D Multi-View Consensus Granularity Selection）
- **解决什么问题**：彻底删除 `_score_3d_multimask_candidates` 里 15 个针对 LERF-Mask 过拟合的硬编码阈值（尤其是 `areas[m] <= 0.18`）。
- **核心改动**：
  - SAM2 在单次正点击下会输出 3 个粒度候选（Subpart / Object / Whole）：$\{M^{(0)}, M^{(1)}, M^{(2)}\}$。
  - 与其在单张 2D 深度图上拼凑 15 个规则，不如用**两个极简、量纲无关的 3D 物理准则**打分（仅 1–2 个超参）：
    1. **3D 边界深度跳变对齐度（Depth-Edge Alignment）**：Mask 轮廓与 3DGS 渲染深度梯度（或法向跳变）的重合度；
    2. **跨视角 3D 重投影一致性（Cross-View Reprojection Consensus）**：将候选 Mask 反投影到相邻共视视角，计算其与相邻视角深度不连续边界的对齐度（或在相邻视角经 SAM2 快速验证的双向 IoU）。
  - 彻底移除任何基于 2D 像素面积占比的硬阈值，保证对桌面小物体（LERF）和室内大物体（ScanNet）同样成立。

### 支柱 3：严格遮挡一致的 3DGS 概率场 + 边界法向对齐子高斯雕刻（Occlusion-Exact Volumetric Mask Field & Boundary-Aligned Sub-Gaussian Carving）
- **解决什么问题**：解决当前 `ours_full` 掉点、丢遮挡物 Bug、以及靠 2D 线性混合“假装 3D 一致”的致命缺陷。
- **核心改动**：
  1. **修复遮挡物 Bug（最优先）**：不要把背景高斯从 `gsplat.rasterization` 中删除！保持全场景高斯参与光栅化以保证精确的透射率 $T_i$，仅将非活跃背景高斯的 `fg_prob` 冻结为 `0.0`（或使用带背景遮挡修正的闭式线性投影，参考 FlashSplat 的解析前背景权重求解，毫秒级且无梯度噪声）。
  2. **输出真正的纯 3DGS 分割结果**：论文主表必须报告 **Pure 3DGS Render**（完全不依赖测试视角 2D SAM2 混合）的未见视角 mIoU / BIoU，以证明真正的 3D 一致性与实时新视角渲染能力；若保留 2D-3D 协同，须明确区分“3D Lifting 阶段”和“3D 渲染评估阶段”。
  3. **边界法向对齐的子高斯分裂（Boundary-Aligned Splitting）**：
     - 定位跨边界高斯的判据：高斯的 2D 投影同时覆盖多视角 Mask 的前景与背景像素（即像素级前景方差高，而非仅跨视角均值方差）。
     - **分裂方向**：通过可微光栅化或 2D 边界梯度反投影，计算每个跨边界高斯处的 **3D 前景概率梯度方向 $\mathbf{n}_i = \nabla_{\boldsymbol{\mu}_i} p$**，沿着 $\mathbf{n}_i$（而非盲目沿最长轴 `max_ax`）将高斯一分为二，使子高斯分别落在边界两侧。
     - **外观保持约束（Appearance-Preserving Regularization）**：分裂后微调子高斯时，保持原始 RGB 渲染误差极小（或仅在分割副本上分裂，确保不破坏原始 3DGS 渲染质量）。

---

## 四、 后续执行路线图（分阶段 Milestone）

建议按以下 **5 个阶段** 严格推进，每一阶段都有明确的量化验收标准（Gate），前一步不达标绝不进入下一步：

### Phase 1：止血与修复核心 Bug（预计 3–5 天）
- [ ] **修复 `gs_mask_field.py` 遮挡物丢失 Bug**：光栅化时保留全部场景高斯（背景高斯固定 `color=0` 且 `requires_grad=False`，仅对 `active_mask` 子集优化 `fg_logits`）。
- [ ] **验证纯 3DGS 渲染指标**：新增评估输出 `ours_3d_pure`（仅用 3DGS 渲染，不与 2D SAM2 混合），记录在 LERF-Mask 和 ScanNet 上的真实 3D 渲染 mIoU / BIoU。
- [ ] **清理死代码与统一配置**：让 `run_lerf_mvp.py` 读取 YAML 配置；将 `covisibility.py` 的 `build_covisibility_graph` 和 `compute_mst_routing` 真正接入 `geo_memory_sam2.py`。
- **验收 Gate 1**：在 LERF-Mask 上，修复遮挡 Bug 后，`ours_full` 的 `mIoU@1/2/3` 和 `BIoU@1/2/3` **全面超过** `ours_orbit`（消除负增益）。

### Phase 2：重构两大核心算法模块（预计 1–2 周）
- [ ] **升级 Virtual Orbit Bridge → Target-Centric MST Edge Bridge**：
  - 仅在低共视 MST 边插值；以点击 3D 点为局部 look-at 锚点；加入渲染 Alpha / 深度置信度门控过滤劣质 AnySplat 虚拟帧。
- [ ] **重构 `_score_3d_multimask_candidates`**：
  - 删除 15+ 魔法阈值与 `areas[m] <= 0.18` 限制；改为简洁的 3D 深度边缘对齐 + 跨视角 3D 共识打分（≤2 个超参）。
- [ ] **升级 Sub-Gaussian Splitting 为边界法向对齐分裂**：
  - 按跨边界梯度方向分裂，并在“跨边界高斯子集”上做定量验证（对比 No-Split vs Principal-Axis Split vs Boundary-Aligned Split）。
- **验收 Gate 2**：
  - ScanNet Pose-Free（2/4/8/16 视角）全线 **全面超越** `sam2_pcd`（彻底消除 4-view -4% 和 16-view 退化）；
  - LERF-Mask 上每个模块（`+MST/PCD` → `+3D Granularity` → `+Target-Centric Bridge` → `+3DGS Field` → `+Boundary-Aligned Split`）呈现**严格单调递增**的消融曲线！

### Phase 3：修正评估协议与补齐标准基准（预计 1–2 周）
- [ ] **建立严格的“未见视角（Unseen Novel-View）”评估协议**：
  - **LERF-Mask（静态 3DGS）**：在 `train_views`（或指定 1 个源视角）上进行 1/2/3 次点击，将分割结果提升至 3DGS，在**完全未参与点击和 SAM2 推理的 `test_views`** 上直接用 `gsplat` 渲染评估 mIoU / BIoU（与 SAGA / Click-Gaussian / FlashSplat / InterSplat 100% 公平对齐！）。
  - **补充 SPIn-NeRF & NVOS 数据集**：这是 3DGS 交互式分割领域审稿人必看的两个经典基准（标准单视角点击 → 全场景未见视角评估）。
  - **补充 ScanNet & 3RScan 的 3D 指标**：利用服务器上已有的 `/data/datasets/3dgs_dataset/scannet` 和 `3RScan` / `3rscan_mcmc_3dgs` 数据，计算 **3D Point / Gaussian IoU**、**Surface Boundary F-score** 以及 **跨视角重投影一致性误差**。
- **验收 Gate 3**：至少覆盖 **3 个标准数据集**（LERF-Mask + SPIn-NeRF/NVOS + ScanNet/3RScan），同时具备 **2D 未见视角指标 + 边界指标 + 3D 几何指标 + 交互延迟**。

### Phase 4：补齐外部 SOTA 基线与压力测试（预计 1 周）
- [ ] **同协议复现/对比关键外部基线**：
  - 静态 3DGS 赛道：SAGA、Click-Gaussian、FlashSplat、Gaussian Grouping（或 SA3D）。
  - Pose-Free 稀疏视角赛道：InterSplat、SAM2 + VGGT/AnySplat PCD。
- [ ] **专项压力测试（论文加分项）**：
  - **视角基线鲁棒性曲线**：横轴为相机夹角（30° / 60° / 90° / 120° / 180°），纵轴为未见视角 xIoU，展示传统 SAM2 / PCD 崩溃而你的 Target-Centric Bridge 保持高分。
  - **跨边界子高斯专项测试**：在薄结构/高曲率边界物体（如 `chopsticks`、花茎、椅腿）上对比原始 3DGS vs 子高斯雕刻的 Boundary IoU 及新增高斯数开销（证明仅增加 <2% 高斯即可显著提升边界锐度）。
  - **超参敏感性分析**：对 $\tau_{\text{occ}}$、$\tau_{\text{covis}}$、虚拟桥接帧数做灵敏度表格，证明方法稳定、不靠调参。

### Phase 5：论文写作与可视化打磨（预计 1 周）
- [ ] **重做高质量对比图**：
  - Teaser 图：展示大基线稀疏视角 + 1 次点击 → 3D 共视桥接 → 边界锐利的纯 3DGS 渲染新视角。
  - 子高斯雕刻特写图：确保展示的是**纯 3DGS 渲染**的 No-Split vs Boundary-Aligned Split（且数值上确实优于纯 2D 投影）。
  - 失败案例分析（Failure Cases）：诚实讨论极度透明/反光物体、极稀疏视角下 AnySplat 几何严重缺失时的边界条件（审稿人非常看重诚实的 Limitations）。

---

## 五、 总结一句话建议

你目前的 `/data/ytt/idea4` 是一份**工程执行力很强、但学术论证尚未闭环的半成品**。**切忌现在直接写论文投稿**——因为现有 JSON 数据中 `ours_full < ours_orbit` 和 ScanNet 4-view `ours < sam2_pcd` 会被审稿人一击毙命。
请立刻按 **Phase 1 → Phase 2** 的顺序，先修掉 `gs_mask_field.py` 的遮挡物 Bug、砍掉 15 个魔法阈值、把 Virtual Orbit 升级为 **Target-Centric MST Edge Bridge**，并在**严格的未见视角纯 3DGS 渲染协议**下跑出严格递增的消融表。只要这两步打通，这篇工作完全具备冲击 **CVPR / ICCV / ECCV / SIGGRAPH** 的扎实底子。
