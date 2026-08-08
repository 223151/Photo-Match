# 图像匹配模型开发计划（Photo Match）

> 目标：投喂一张参考图片，能够匹配后续输入的**局部图片**（大图的裁剪块 / 局部特写）或**图片中包含的同类物体**（检测并比对图中物体）。
> 开发语言：Python · 环境：`D:\anaconda3\envs\pointnet++\python.exe`（Python 3.13.5）
> 文档日期：2026-08-08

---

## 1. 需求理解与场景拆解

"投喂一张图 → 匹配局部图 / 图中同类物体" 实际覆盖三个子任务，它们的解法有重叠但侧重不同：

| 子场景 | 例子 | 核心问题 |
|---|---|---|
| A. 局部图片归属 | 参考图是完整大图，输入是小裁剪块，判断它来自哪张大图、在什么位置 | 特征检索 + **几何定位验证** |
| B. 同款物体识别 | 参考图是一个物体（如某商品），输入图片中包含该物体（不同角度/光照/背景） | 全局特征召回 + **细粒度比对** |
| C. 图内多目标匹配 | 输入图中有多个物体，找出其中与参考图同类/同款的所有实例 | **物体检测** + 逐实例比对 |

**结论：不存在单一模型通吃，应采用"检测（可选）→ 全局召回 → 局部精排 → 几何验证"的分层混合架构**，对三个场景均可覆盖。

> **已确认决策（2026-08-08）**：通用图像匹配 · 任意两张图即时比对为主（不依赖固定图库，同时保留可选建库检索模式）· 本地 **Streamlit** 可视化界面 · 有 **NVIDIA GPU**（CUDA 推理）。

---

## 2. 调研结论

### 2.1 论文脉络（1999 → 2025）

**传统手工特征（奠基）**
- **SIFT** — Lowe, IJCV 2004。尺度不变特征点 + 描述子，图像匹配的基石。
- **ORB** — CVPR 2011。FAST+BRIEF 的快速二值特征，速度优先。

**深度学习特征与匹配（三阶段演进，见综述 arXiv 2401.17592）**
1. **学习特征前端**：SuperPoint (CVPR 2018) — 自监督关键点+描述子，替代 SIFT。
2. **学习匹配**：SuperGlue (CVPR 2020) — GNN + 最优传输求解匹配，鲁棒去外点；LightGlue (ICCV 2023) — SuperGlue 的 4~10 倍加速版，当前稀疏匹配事实标准。
3. **无检测器密集匹配**：LoFTR (CVPR 2021) — Transformer 全局注意力，低纹理/重复纹理区域也能匹配；RoMa / DUSt3R (CVPR 2024)、MatchAnything (2025)、MambaGlue (2025) 为后续演进。

**全局特征 / 图像检索（召回阶段）**
- **DINOv2** (Meta, ICLR 2024) — 自监督 ViT，在图像相似度检索上精度显著优于 CLIP，是最佳通用检索特征。
- **CLIP / SigLIP** — 图文对齐，适合语义级检索与"类别"理解。
- 检索库：**FAISS**（亿级 ANN 检索）、sklearn NearestNeighbors（小规模够用）。

**与本需求最贴合的混合方案（重点参考）**
- **PRISM: Product Retrieval In Shopping Carts using Hybrid Matching** (arXiv 2509.14985, 2025) — 三阶段：**SigLIP 全局检索 Top-35 → YOLO 分割去背景 → LightGlue 像素级精排**。在商品检索上比纯检索 +4.21% Top-1 且保持实时。**这就是本项目架构的模板。**

### 2.2 开源代码清单（可直接使用）

| 项目 | 用途 | 地址 |
|---|---|---|
| **cvg/LightGlue** | SuperPoint/LightGlue 官方实现（Apache-2.0） | github.com/cvg/LightGlue |
| **kornia** | PyTorch 视觉库，内置 LightGlue/SuperPoint/LoFTR 接口 | github.com/kornia/kornia |
| magicleap/SuperGluePretrainedNetwork | SuperGlue 官方预训练 | github.com/magicleap/SuperGluePretrainedNetwork |
| zju3dv/LoFTR | LoFTR 官方实现 | github.com/zju3dv/LoFTR |
| facebookresearch/dinov2 | DINOv2 自监督特征 | github.com/facebookresearch/dinov2 |
| facebookresearch/faiss | 大规模向量检索 | github.com/facebookresearch/faiss |
| ultralytics | YOLO 检测/分割（环境已装 8.4.115） | github.com/ultralytics/ultralytics |
| OpenCV (contrib 5.0) | SIFT/ORB/AKAZE 传统特征（环境已装 5.0.0.93） | opencv.org |
| aliejabbari/Image-Matching-Papers | 1999-2025 图像匹配论文+代码索引 | github.com/aliejabbari/Image-Matching-Papers- |

### 2.3 技术选型对比

| 方案 | 召回精度 | 定位能力 | 速度 | 适用 | 结论 |
|---|---|---|---|---|---|
| SIFT/ORB + BFMatcher/RANSAC | 中 | **好（几何验证）** | 快 | 场景A 快速基线 | ✅ M0 基线 |
| DINOv2 embedding + 余弦/FAISS | **高（语义）** | 无 | 快 | 场景A/B 召回 | ✅ 召回主力 |
| CLIP/SigLIP embedding | 中高 | 无 | 快 | 类别级语义 | 备选召回 |
| LightGlue (SuperPoint) | 高 | **好** | 快 | A/B/C 精排 | ✅ 精排主力 |
| LoFTR | 高 | 最好 | 慢 | 低纹理/大视角 | 备选精排 |
| YOLO 检测 + 逐实例比对 | — | 框级 | 中 | 场景C | ✅ 可选前置 |
| PRISM 混合流水线 | 最高 | 好 | 实时 | 全场景 | ✅ 最终形态 |

---

## 3. 推荐方案：两阶段混合匹配流水线

```
输入参考图(query) ──┐
                    ├─► [可选] YOLO 物体检测/分割 ──► 裁剪出目标区域
输入待匹配图(input) ─┘
                          │
                          ▼
               ┌──────────────────────┐
               │  阶段1：全局召回       │
               │  DINOv2 提取特征向量   │
               │  FAISS/sklearn 检索   │
               │  相似度 > 阈值0?      │
               └──────────┬───────────┘
                          │ Top-K 候选
                          ▼
               ┌──────────────────────┐
               │  阶段2：局部精排+验证   │
               │  SuperPoint 特征点    │
               │  LightGlue 匹配       │
               │  RANSAC 求单应/几何   │
               │  inlier 数 & 比例     │
               └──────────┬───────────┘
                          ▼
               判定：匹配/不匹配 + 置信度
               + 匹配区域可视化（框出位置）
```

**判定规则（可调阈值）**
- 仅用召回：`余弦相似度 ≥ τ1` → 命中（快速模式）。
- 召回+精排：`inlier 匹配数 ≥ τ2 且 inlier 比例 ≥ τ3` → 确认命中（精准模式）。
- 场景 C：先 YOLO 检测出所有实例框，每个框走一遍检索+精排，输出所有命中的实例框。

**为什么这样设计**
- 全局特征解决"像不像/是不是同一类"（召回，快）；
- 局部特征+几何验证解决"是不是同一张图/同一实例/在哪"（精排，准）；
- 两者结合 = PRISM 验证过的行业最佳实践，且每个组件都有现成开源实现，无需从零训练。

---

## 4. 项目结构（规划）

```
photo_match/
├── README.md
├── requirements.txt          # 新增依赖清单
├── config.yaml               # 模型/阈值/路径配置
├── data/
│   ├── gallery/              # 图库（参考图）
│   └── queries/              # 查询图（局部图/含物体图）
├── src/
│   ├── features/
│   │   ├── global_embedding.py   # DINOv2/CLIP 全局特征
│   │   └── local_features.py     # SIFT / SuperPoint 特征点描述子
│   ├── index/
│   │   └── gallery_index.py      # FAISS/sklearn 索引构建与查询
│   ├── matching/
│   │   ├── matcher.py            # LightGlue 匹配
│   │   └── verify.py             # RANSAC 几何验证与判定
│   ├── detect/
│   │   └── detector.py           # YOLO 实例检测与裁剪
│   ├── pipeline/
│   │   └── pipeline.py           # 主流水线（组合上述模块）
│   ├── api/
│   │   └── server.py             # FastAPI 服务（可选）
│   └── utils/
│       ├── image_io.py
│       └── visualize.py          # 匹配可视化（画连线/框）
├── scripts/
│   ├── build_index.py        # 建索引
│   ├── query.py              # 命令行查询
│   └── evaluate.py           # 评估脚本
└── tests/
```

---

## 5. 环境与依赖

**现有（已满足）**：Python 3.13.5 · torch 2.7.1+cu118 · torchvision 0.22.1 · opencv-contrib 5.0.0.93（含 SIFT/ORB）· scikit-learn 1.7.0 · transformers 5.14.1 · ultralytics 8.4.115（YOLO）

**需新增安装**（在指定环境内）：

| 包 | 用途 | 备注 |
|---|---|---|
| `kornia` | SuperPoint/LightGlue 现成接口 | pip 安装，需验证 py3.13 兼容（最新版已支持） |
| `lightglue`（或直接用 kornia 接口） | 精排匹配器 | 二选一；kornia 内置则无需单独装 |
| `faiss-cpu` | 大规模检索索引 | py3.13 需 faiss-cpu ≥1.11；**若装不上则用 sklearn NearestNeighbors 兜底（环境已有）** |
| `sentencepiece`（可选） | transformers 一些模型依赖 | 视 DINOv2 加载方式而定 |
| `fastapi` + `uvicorn`（可选） | 提供 API 服务 | 如需服务化 |
| `streamlit` | 本地可视化界面 | 用户已确认选用 |

**网络注意**：LightGlue / DINOv2 预训练权重需联网下载（GitHub / HuggingFace）。国内网络建议配置 `HF_ENDPOINT=https://hf-mirror.com` 或使用镜像源。

---

## 6. 开发里程碑

### M0 — 环境验证 + SIFT 基线（0.5 天）
- 在指定环境安装依赖并验证 import 全部成功。
- 用 OpenCV SIFT 实现"两张图匹配 + RANSAC + 可视化"的最小 demo，确认传统路线可用。
- 验收：能对一对测试图输出匹配连线图。

### M1 — MVP：全局特征检索版（1~2 天）
- 用 DINOv2（`torch.hub` 或 transformers）提取查询图与图库图 embedding。
- 建索引（sklearn/FAISS），支持"投喂参考图 → 返回 Top-K 及相似度"。
- 命令行 `scripts/query.py` 跑通端到端。
- 验收：对"局部图找原图"、"同款物体"两类测试样本，Top-5 命中率可观测。

### M2 — 升级：局部特征精排 + 几何验证（2~3 天）
- 接入 LightGlue（kornia 接口），对 Top-K 候选做匹配。
- RANSAC 求单应/几何验证，统计 inlier 数量与比例，输出"匹配/不匹配 + 置信度"。
- 可视化：参考图与命中图的匹配连线 + 定位框。
- 验收：相似易混淆样本（不同款/不同 SKU）被正确拒绝；定位框大致准确。

### M3 — 完整流水线：检测 + 检索 + 精排 + 评估（2~4 天）
- 接入 YOLO 检测（ultralytics 已装），支持"输入图含多物体 → 找出与参考图同类的所有实例"。
- 统一 `config.yaml` 阈值（τ1/τ2/τ3），编写 `scripts/evaluate.py`。
- 自建小规模测试集（正样本：同图局部/同款不同视角；负样本：不同款），统计准确率/召回率/定位 IoU。
- Streamlit 本地可视化界面（用户已确认选用）；FastAPI 服务化可选。
- 验收：三个子场景（A/B/C）各 ≥ 20 组样本，整体命中率 ≥ 90%（目标值，视数据难度可调）。

### M4 — 优化（按需）
- 推理加速：半精度、`torch.compile`、ONNX/TensorRT 导出。
- 大规模：FAISS IVF/PQ 索引、多卡并行建索引。
- 细粒度微调：如数据充足，可用三元组损失微调 DINOv2 以提升"同款 vs 相似款"区分度（对齐 PRISM 实验结论：数据质量 > 模型规模）。

---

## 7. 数据集与评估

- **自建测试集**：按场景 A/B/C 组织，每类正负样本若干；真实业务数据效果最佳。
- **公开基准（可选）**：HPatches / MegaDepth（匹配精度）、DISC21（相似度检索）用于横向对比。
- **指标**：
  - 检索：`Recall@K`、`mAP@K`、`Precision@K`
  - 匹配判定：准确率、召回率、F1（匹配/不匹配二分类）
  - 定位：框 `IoU`（场景 A）、实例数 `AP`（场景 C，可对照 YOLO 检测 AP）
  - 性能：单次查询延迟（目标：CPU < 1s / GPU 实时）

---

## 8. 风险与备选

| 风险 | 影响 | 应对 |
|---|---|---|
| Python 3.13 下 kornia/faiss 无兼容 wheel | 精排/检索受阻 | kornia 用最新版；faiss 失败改用 sklearn NearestNeighbors（够用至万级） |
| 预训练权重下载慢/被墙 | 卡在模型加载 | 配 `HF_ENDPOINT` 镜像；或先跑 OpenCV SIFT 基线兜底 |
| 同款不同视角、光照变化大 | 全局特征召回不稳 | 增加局部特征权重、多尺度输入；必要时微调 |
| 相似不同款误判（细粒度） | 假阳性 | 强化 LightGlue 精排 + inlier 阈值调优；数据驱动微调 |
| 图片分辨率过大/过小 | 特征提取质量波动 | 统一 resize 策略（长边 ≤ 1024 等） |
| OpenCV 5.0 API 变动 | 旧代码不兼容 | 以 5.0 官方文档为准，SIFT 仍位于 contrib |

---

## 9. 下一步

1. ✅ 已确认：通用匹配、任意两图即时比对、Streamlit 界面、GPU 推理（2026-08-08）。
2. ✅ M0：SIFT 基线 demo 已完成 → `scripts/m0_sift_baseline.py`，输出见 `outputs/`。
3. 执行 M1：DINOv2 全局特征 + GPU 即时比对（验证"局部图找原图"与"同款物体"召回能力）。
4. 按里程碑迭代，每阶段验收后进入下一阶段。

---

## 10. M4 图像拼接功能（2026-08-09 新增需求）

### 10.1 需求
图库新增「拼接」选项：由用户决定是否拼接图库中的图。核心场景 = **交界处物体匹配**：两张图把同一物体（如气球）分成两半，给一张完整物体图，能分别匹配到两张图中各自的物体部分（并拼接为完整图）。

### 10.2 调研结论

**论文脉络**
| 方法 | 出处 | 要点 |
|---|---|---|
| Brown & Lowe 2007 | IJCV | 经典全景拼接（特征匹配+束调整+多频段融合），OpenCV Stitcher 的理论基础 |
| UDIS | TIP 2021 | 无监督深度拼接（227 引用），深度单应+特征重建 |
| UDIS++ | ICCV 2023 | 视差容忍无监督深度拼接，薄板样条变形+接缝合成 |
| Pixel-wise Deep Stitching | 2021 | 像素级 warp 场，处理大视差 |
| 综述 | VISAPP 2025 / IEEE Sensors J 2025 | 特征法与深度法系统对比（deep homography / deep features / deep end-to-end） |

**开源代码（成熟方案盘点）**
- **OpenCV `Stitcher`**（`Stitcher_create` / `PANORAMA` / `SCANS` / `MultiBandBlender`）— 环境已确认可用，零依赖，适合有重叠真实照片
- **naver/mast3r**（DUSt3R CVPR'24 → MASt3R arXiv'24 → DUNE CVPR'25，2045★）— **从任意两张图（含无重叠）直接回归稠密 3D 点图 + 相对位姿**，无需相机内参/位姿；论文明确支持无重叠场景；有 Gradio demo + Python API，权重 HuggingFace 自动下载，另有 `mast3r-runtime` pip 包（SafeTensors/fp16）。局限：权重 CC BY-NC-SA 4.0（非商业）、约 1.4GB、显存需求大、Python 3.13 兼容性需实测
- **nie-lang/UDIS2**（ICCV 2023 官方，275★）— 视差容忍无监督深度拼接，但官方依赖较老（torch 1.7 / numpy 1.19），与当前环境冲突风险大
- **pytorch_deep_stitching**（gitee，UDIS/UDIS2 复现，国内可访问）
- 生成式（可选研究）：DiffStitch 等 diffusion 拼接 — 无重叠可生成，但有幻觉、非精确，暂不采用

### 10.3 可行性验证（2026-08-09 实跑结果）
- OpenCV Stitcher 合成图测试：60px / 180px 重叠均 `STITCHER_ERR_NEED_MORE_IMGS` → 常规拼接依赖"重叠区有足够纹理"。
- **自研 SIFT 特征拼接（有重叠 60px）：10 inlier，可拼接 ✔**（不依赖 OpenCV Stitcher，复用现有 match_verify）。
- 无重叠（气球正好切开）：SIFT 7 inlier 不可直接匹配；HoughCircles 检不出半圆 → **纯无重叠无法自动特征对齐**，走"平移拼接"（同源裁剪 = 平移关系）。

### 10.4 方案设计（无锚直接拼接，拼接结果入图库继续匹配）★ 按用户澄清修订

**模式一：特征拼接（有重叠图库图，自研，无锚）**
- 适用：图库中多图有重叠视场（相邻拍摄 / 同一场景不同部分）
- 流程：两两 `match_verify` 找参考帧 → 每图算到参考帧的单应 → `warpPerspective` 到公共画布 → `MultiBandBlender` 融合
- 判定：inlier ≥ 阈值才参与拼接，否则剔除并提示

**模式二：平移拼接（同源裁剪 / 物体分割图，无锚）**
- 适用：两张图是同一完整图/同一物体被裁剪分割（如两半气球，平移关系）
- 流程：默认按列表顺序水平相接 → 垂直方向用边缘剖面相关自动对齐 → 用户滑块微调 → 融合
- 交互：界面提供"上/下偏移"滑块，用户可手动校正（弥补无重叠时自动对齐的不确定性）

**模式三：MASt3R / DUSt3R 无重叠拼接（成熟深度方案）★ 无重叠核心**
- 适用：图库图无重叠视场（如两半气球）、大基线、低纹理场景——SIFT/Stitcher 失效的场景
- 原理：输入任意两张图 → 网络直接回归各自稠密 3D 点图（同一坐标系）→ 恢复相对位姿 → warp 对齐拼接
- 论文依据：DUSt3R (CVPR 2024) 原文"可重建无视觉重叠的场景"；MASt3R 增加稠密匹配头更稳
- 实施：pip 安装（`mast3r-runtime` 或官方仓库）→ HF 下载权重 → Python API 对齐 → warp + 融合
- 风险：CC BY-NC-SA 非商业许可、1.4GB 权重、Python 3.13 兼容性需实测（失败则回退平移拼接/锚定）

**模式四（可选）：锚定拼接（有完整物体图时增强）**
- 用户提供完整物体图时，用完整图约束对齐（`match_verify(完整图, 各源图)` 算 H），精度最高
- 不再是必须项，作为可选项保留

**拼接结果统一入图库** → 直接用现有 `match_multi_queries` 在拼接图上匹配（完整气球 → 拼接全景中定位；局部图 → 拼接图溯源）★ 满足"在拼接后的图中去匹配"

**自动选路**：有重叠（inlier 足够）→ 模式一特征拼接；无重叠 → 模式三 MASt3R（可用时）/ 模式二平移兜底；提供完整图 → 模式四增强。

### 10.5 界面交互（app.py 图库区）
- 图库上传区新增按钮：
  - 「🔗 拼接图库图」— 对选中图库图先自动尝试**特征拼接**（模式一）；inlier 不足的图剔除并提示；全部不足时自动回退**平移拼接**（模式二）
  - 平移拼接时出现「上/下偏移」滑块，用户手动微调
- 拼接结果：展示全景 + 下载 PNG + **一键加入图库**（之后所有参考图可在此全景上匹配/定位）★
- 失败诊断提示："无重叠且无共同特征，无法自动拼接"

### 10.6 项目结构新增
```
src/stitch/
  __init__.py
  feature_stitch.py    # 模式一：SIFT 单应拼接（复用 match_verify）
  translate_stitch.py  # 模式二：平移拼接（边缘剖面垂直对齐 + 手动微调）
  dust3r_stitch.py     # 模式三：MASt3R/DUSt3R 无重叠拼接（懒加载 + 降级）
  blend.py             # 融合：MultiBandBlender / Feather
scripts/
  m4_stitch_demo.py    # 演示脚本（合成气球场景：重叠 + 无重叠两种）
```

### 10.7 里程碑
- **M4.1**（0.5 天）：模式一 `feature_stitch.py`（多图选参考帧 + warp + blend）与合成图 demo
- **M4.2**（0.5 天）：模式二 `translate_stitch.py`（垂直自动对齐 + 滑块）与"两半气球"demo
- **M4.3**（1 天）：模式三 MASt3R 集成（pip 安装 + 权重 + 对齐封装 + 环境兼容实测；失败则降级）
- **M4.4**（1 天）：界面集成（拼接按钮 + 自动选路 + 结果展示/下载/入图库 + 后续匹配）

### 10.8 评估
- 拼接质量：重叠区对齐误差（对应点像素差）、PSNR/SSIM（与真值全景）
- 拼接精度：warp 后与真值全景重叠像素比、参考帧选择稳定性
- 成功率：N 组图库输入的成功拼接比例（重叠拼接 / 平移拼接分别统计）

### 10.9 风险与备选
| 风险 | 应对 |
|---|---|
| 源图物体部分特征极少（低纹理物体） | 降低 SIFT 阈值 / 换 ALIKED / 平移拼接兜底 |
| 物体视角差异大（非平移裁剪） | 单应退化为仿射，改用基础矩阵 / 深度拼接（UDIS++ 可选） |
| 多源图累积误差 | 以参考帧为公共坐标系逐图单次 warp（无累积），或束调整 |
| 无重叠且无共同特征 | 平移拼接（默认相接 + 手动滑块）；仍失败则提示并提供完整图增强模式 |
