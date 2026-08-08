# Photo-Match · 图像匹配与拼接

> 投喂一张参考图，匹配后续输入的**局部图片**或图片中的**同类物体**；图库图可**直接拼接**为全景，拼接结果继续参与匹配。

基于 Python 的图像匹配与拼接系统，采用「全局召回 → 局部精排 → 几何验证」的分层混合架构，提供 Streamlit 可视化界面。

## ✨ 功能特性

- **以图搜图 / 局部溯源**：投喂任意参考图（完整大图或局部裁剪块），在图库中召回相似图，并用 RANSAC 几何验证精确定位对应区域（红框）
- **同类物体识别**：可选 YOLO 检测，对图库图先裁剪实例再逐一比对（找图中同类/同款物体）
- **多参考图批量匹配**：一次上传多张参考图，共享 FAISS 图库索引，每张参考图独立召回 Top-K 并精排
- **图像拼接**：图库图可一键拼接——有重叠走 SIFT 特征拼接，无重叠（如"同一图被切成两半"）自动回退平移拼接；**拼接结果自动入图库继续匹配**
- **实时调参**：侧边栏调整设备、精排后端、Top-K 与三个判定阈值

## 🏗️ 架构

```
检测(可选 YOLO) → DINOv2 全局召回(FAISS Top-K) → 局部精排(SIFT+RANSAC) → 判定
拼接：SIFT 特征拼接 / 平移拼接（自动选路）→ 结果入图库 → 继续匹配
```

设计参照 PRISM（arXiv 2509.14985）"全局召回 + 局部精排"混合范式：

| 阶段 | 模型 | 作用 |
|---|---|---|
| 全局召回 | DINOv2 (facebook/dinov2-base) + FAISS | 秒级检索 Top-K 候选 |
| 局部精排 | SIFT + 互近邻 + RANSAC 单应 | 像素级几何验证、定位框、跨图区分 |
| 检测（可选） | YOLO (ultralytics) | 图内多实例裁剪 |
| 拼接 | SIFT 链式单应 / 平移相接 + feather 融合 | 有重叠 / 无重叠两种模式 |

## 🖥️ 快速开始

### 环境

```bash
# 建议使用 conda 环境（Python 3.10+，GPU 可选）
pip install -r requirements.txt
```

### 下载 DINOv2 权重（约 346MB，国内自动走 hf-mirror 镜像）

```bash
python scripts/download_dinov2.py
# 输出：data/models/dinov2-base/（若已存在则跳过）
```

### 启动界面

```bash
streamlit run app.py
# 浏览器打开 Local URL（默认 http://localhost:8501）
```

### 用法

1. **匹配**：左侧上传参考图（可多选），右侧上传图库图（可多选）→「🚀 开始匹配」→ 按参考图分 tab 查看判定 / 相似度 / 内点数，匹配的图自动画出定位框
2. **拼接**：上传图库图 →「🧩 执行拼接」（侧边栏可选 auto / feature(SIFT) / translate 模式）→ 拼接结果自动加入图库，可继续匹配

### 命令行 demo（无界面验证各里程碑）

```bash
python scripts/m0_sift_baseline.py      # M0 SIFT 基线：合成图定位
python scripts/m1_global_retrieval.py   # M1 DINOv2 全局召回
python scripts/m2_verify_demo.py        # M2 局部精排（正负样本区分）
```

## 📁 项目结构

```
Photo-Match/
├── app.py                      # Streamlit 界面
├── config.yaml                 # 统一配置（阈值/模型/路径）
├── requirements.txt
├── src/
│   ├── features/
│   │   ├── global_embedding.py # DINOv2 全局特征（本地权重优先）
│   │   └── local_features.py   # LocalMatcher：SIFT/ALIKED + RANSAC 验证
│   ├── index/gallery_index.py  # FAISS flat 索引（sklearn 兜底）+ save/load
│   ├── pipeline/pipeline.py    # 端到端流水线（检测→召回→精排→判定）
│   ├── detect/detector.py      # YOLO 检测（懒加载 + 降级）
│   ├── stitch/
│   │   ├── feature_stitch.py   # SIFT 特征拼接（链式单应 + feather 融合）
│   │   └── translate_stitch.py # 平移拼接（顺序相接 + 垂直对齐）
│   └── utils/                  # 图像IO（绕开 cv2.imwrite 失效）、合成图、可视化
├── scripts/                    # 各里程碑 demo 与权重下载
└── PLAN.md                     # 完整开发计划（需求/调研/里程碑/评估）
```

## 🧪 关键实验结果

| 里程碑 | 内容 | 结果 |
|---|---|---|
| M0 | SIFT 基线定位 | 47 inlier，合成图定位精准 |
| M1 | DINOv2 全局召回 | 正样本召回 ✔；但负样本与正样本全局距离接近（0.55 vs 0.57）→ 需精排 |
| M2 | SIFT 精排区分 | 正样本 32 inlier ✔ / 负样本 7 inlier 拒绝 ✔（弥补 M1 局限） |
| M3 | 真实截图端到端 | 目录截图 904×653 vs `.workbuddy` 行 636×29 → 21 inlier 精准定位 |
| M4 | 图像拼接 | 重叠图 SIFT 拼接 (602,800) 与真值一致；两半无重叠图平移拼接 (600,800) 与原图一致 |

## ⚠️ 已知限制

- 合成低纹理图上 SIFT 偶有假阳性（重复几何结构）；真实照片/截图不受影响
- kornia 0.8.3 的 ALIKED 在均匀 patch 上描述子退化（已知问题），精排默认用 OpenCV SIFT
- OpenCV 5.0 的 `cv2.imwrite` 在当前环境静默失效（已用 `src/utils/image_io.py` imencode 兜底）
- 无重叠且无共同特征的图无法自动拼接（会给出提示）

## 📝 开发计划

详见 [`PLAN.md`](PLAN.md)：需求拆解、论文/开源代码调研（SIFT→SuperGlue→LoFTR→DINOv2/CLIP→DUSt3R/MASt3R→UDIS++）、M0~M4 里程碑、评估指标与风险应对。

## ⚖️ 许可

本项目代码仅供学习与研究使用。DINOv2 权重遵循其原始许可（Meta 预训练权重）；MASt3R/DUSt3R 权重为 CC BY-NC-SA 4.0（非商业），本项目未集成该方案。
