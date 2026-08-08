"""
M1 · DINOv2 全局检索 demo
==========================
目标：验证"任意一张参考图 → 召回图库中同类/同款图片"能力。

场景设计（合成图，无真实数据时的可复现验证）：
  图库 = [场景原图, 同款变体(光照/视角变化), 干扰图A, 干扰图B]
  query1 = 场景局部裁剪块（旋转/缩放/亮度变化）   → 期望命中场景原图或同款变体
  query2 = 干扰图A的局部块（负样本）              → 期望不命中场景（距离 > tau1）

运行：python scripts/m1_global_retrieval.py
输出：outputs/m1_topk.png（Top-K 拼图）、outputs/m1_summary.txt（排名与距离）
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features.global_embedding import GlobalEmbedding   # noqa: E402
from src.index.gallery_index import GalleryIndex            # noqa: E402
from src.utils.image_io import save_image                   # noqa: E402
from src.utils.synthetic import make_query, make_scene      # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def to_pil(img_bgr):
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def main():
    print("== M1 · DINOv2 全局检索 ==")

    # ---------- 1. 构造图库与查询 ----------
    scene = make_scene(seed=1, label="SCENE")
    same_light = make_scene(seed=1)          # 同款变体：仅整体亮度/对比度不同
    same_light = cv2.convertScaleAbs(same_light, alpha=0.8, beta=30)
    dist_a = make_scene(seed=99, label="DIST A")
    dist_b = make_scene(seed=77, label="DIST B")

    gallery_pairs = [
        (scene, "scene"),
        (same_light, "same_light_variant"),
        (dist_a, "distractor_a"),
        (dist_b, "distractor_b"),
    ]
    gallery_pil = [to_pil(img) for img, _ in gallery_pairs]
    gallery_ids = [name for _, name in gallery_pairs]

    # query1：场景局部块（旋转15° + 缩放0.85 + 亮度变化）
    q1 = make_query(scene, x=380, y=280, w=260, h=190, angle=15, scale=0.85)
    # query2：干扰图A 的局部块（负样本）
    q2 = make_query(dist_a, x=300, y=220, w=220, h=160, angle=8, scale=0.9)

    # ---------- 2. 提取特征 + 建索引 ----------
    print("加载 DINOv2 并提取特征 ...")
    embedder = GlobalEmbedding(device="auto")
    gallery_embs = embedder.embed_images(gallery_pil)
    index = GalleryIndex(dim=embedder.dim, backend="auto")
    index.add(gallery_embs, gallery_ids)
    print(f"图库 {len(index)} 张，后端: {index.backend}")

    # ---------- 3. 查询 ----------
    q1_emb = embedder.embed_image(to_pil(q1))
    q2_emb = embedder.embed_image(to_pil(q2))
    d1, i1 = index.search(q1_emb, k=4)
    d2, i2 = index.search(q2_emb, k=4)

    rank1 = [(gallery_ids[j], round(float(d), 4)) for j, d in zip(i1, d1)]
    rank2 = [(gallery_ids[j], round(float(d), 4)) for j, d in zip(i2, d2)]
    scene_ids = ("scene", "same_light_variant")

    hit1 = gallery_ids[i1[0]] in scene_ids          # 正样本应召回场景/同款
    reject2 = gallery_ids[i2[0]] not in scene_ids   # 负样本不应召回场景/同款

    print(f"\n[query1 局部块] Top-4: {rank1}")
    print(f"   → 召回场景/同款: {'是' if hit1 else '否'}（期望：是）")
    print(f"[query2 负样本] Top-4: {rank2}")
    print(f"   → 未误召回场景: {'是' if reject2 else '否'}（期望：是）")
    if not reject2:
        print("   ⚠ 说明：合成图低纹理，DINOv2 全局特征区分度有限，"
              "此差距将由 M2 局部特征精排（LightGlue+RANSAC 几何验证）解决。")

    # ---------- 4. 可视化 Top-K ----------
    cell = 240
    blank = np.full((cell, cell, 3), 235, dtype=np.uint8)
    top_grid = np.hstack([cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (cell, cell)) for img, _ in gallery_pairs])
    q_row = np.hstack([cv2.resize(cv2.cvtColor(q1, cv2.COLOR_BGR2RGB), (cell, cell)),
                       cv2.resize(cv2.cvtColor(q2, cv2.COLOR_BGR2RGB), (cell, cell)),
                       blank, blank])  # 与 top_grid 的 4 列对齐
    for j, name in enumerate(gallery_ids):
        tag = f"{name} d={dict(rank1).get(name, '-')}"
        cv2.putText(top_grid, tag, (j * cell + 10, cell - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    cv2.putText(q_row, "query1 局部块", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(q_row, "query2 负样本", (cell + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    grid = np.vstack([q_row, top_grid])
    save_image(os.path.join(OUT_DIR, "m1_topk.png"), grid[:, :, ::-1])

    with open(os.path.join(OUT_DIR, "m1_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"query1 局部块 Top-4: {rank1}\n召回场景/同款: {'是' if hit1 else '否'}\n")
        f.write(f"query2 负样本 Top-4: {rank2}\n未误召回场景: {'是' if reject2 else '否'}\n")
    print("\n结果已保存: outputs/m1_topk.png, outputs/m1_summary.txt")


if __name__ == "__main__":
    main()
