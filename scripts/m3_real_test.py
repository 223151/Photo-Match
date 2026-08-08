"""
M3 雏形 · 真实截图端到端匹配测试
==================================
输入两张真实截图：
  full = 全局  ：文件管理器目录视图（904x653）
  query = 局部 ：同一窗口中 .workbuddy 文件夹那一行裁剪（636x29）

跑完整 pipeline：
  1) DINOv2 全局特征 余弦相似度
  2) SIFT + RANSAC 局部精排 —— 在 full 上框出 query 对应区域
     （query 太扁会被先放大到合理高度再匹配）

运行：python scripts/m3_real_test.py
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features.global_embedding import GlobalEmbedding           # noqa: E402
from src.features.local_features import LocalMatcher                 # noqa: E402
from src.utils.image_io import load_image, save_image                # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

FULL = r"C:\Users\27242\.workbuddy\clipboard-images\clipboard-2026-08-08T16-15-27-633Z-5a10b69b.png"
QUERY = r"C:\Users\27242\.workbuddy\clipboard-images\clipboard-2026-08-08T16-15-27-644Z-e8e38cc4.png"


def main():
    full = load_image(FULL)
    query = load_image(QUERY)
    print(f"full  shape: {full.shape}")
    print(f"query shape: {query.shape}")

    # ---------- 1) 全局特征（DINOv2） ----------
    print("\n[1] DINOv2 全局特征 ...")
    embedder = GlobalEmbedding(device="auto")
    e_full = embedder.embed_image(Image.fromarray(cv2.cvtColor(full, cv2.COLOR_BGR2RGB)))
    # query 极端扁长（29px 高），直接 resize 会形变。先保持比例 + 灰色 padding 到 224x224
    e_query = embedder.embed_image(_pad_to_square(
        Image.fromarray(cv2.cvtColor(query, cv2.COLOR_BGR2RGB)), size=224))
    cos = float(np.dot(e_full, e_query))
    print(f"  余弦相似度 (full vs query): {cos:.4f}  (1.0=完全相同)")

    # ---------- 2) 局部精排（SIFT + RANSAC） ----------
    print("\n[2] SIFT 局部精排 ...")
    # query 高度只有 29 像素，SIFT 几乎无法提特征；先上采样到 ~150 像素高
    qh = 150
    qw = int(query.shape[1] * qh / query.shape[0])
    query_big = cv2.resize(query, (qw, qh), interpolation=cv2.INTER_CUBIC)
    print(f"  query 上采样到: {query_big.shape}")
    matcher = LocalMatcher(backend="sift", device="auto")
    res = matcher.match_verify(full, query_big, ransac_reproj=6.0)
    print(f"  good match: {res['n_matches']}  inlier: {res['n_inliers']}  ratio: {res['inlier_ratio']:.2f}")
    # 真实 UI 截图重复元素多，ratio 阈值放低：仅以 inlier 数为主
    ok = res["n_inliers"] >= 15
    print(f"  判定 (inlier>=15): {'匹配 ✔' if ok else '未匹配 ✘'}")

    # ---------- 3) 可视化 ----------
    vis = full.copy()
    if res["H"] is not None and res["n_inliers"] >= 8:
        h, w = query_big.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        sc = cv2.perspectiveTransform(corners, res["H"]).reshape(-1, 2).astype(int)
        cv2.polylines(vis, [sc], True, (0, 0, 220), 3)
        cv2.putText(vis, f"matched inlier={res['n_inliers']}",
                    (sc[0][0] - 10, max(sc[0][1] - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)

    # 把 query 缩略图（保持比例，最大宽 360）放在 full 右上角独立区域，避免越界
    qh_show = 60
    qw_show = min(360, int(query.shape[1] * qh_show / max(query.shape[0], 1)))
    q_show = cv2.resize(query, (qw_show, qh_show))
    tx = full.shape[1] - qw_show - 15
    ty = 15
    vis[ty:ty + qh_show, tx:tx + qw_show] = q_show
    cv2.rectangle(vis, (tx, ty), (tx + qw_show, ty + qh_show), (0, 0, 220), 2)
    cv2.putText(vis, "query", (tx, ty + qh_show + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)
    save_image(os.path.join(OUT_DIR, "m3_real_match.png"), vis)

    with open(os.path.join(OUT_DIR, "m3_real_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"full shape: {full.shape}\nquery shape: {query.shape}\n")
        f.write(f"DINOv2 余弦相似度: {cos:.4f}\n")
        f.write(f"SIFT good={res['n_matches']} inlier={res['n_inliers']} ratio={res['inlier_ratio']:.2f}\n")
        f.write(f"判定 (inlier>=15): {'匹配' if ok else '未匹配'}\n")
    print("\n结果已保存: outputs/m3_real_match.png, m3_real_summary.txt")


def _pad_to_square(pil_img, size=224, color=(127, 127, 127)):
    """保持宽高比 resize 到 size 内短边，剩余用灰色 padding 到 size x size。"""
    w, h = pil_img.size
    scale = size / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = pil_img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), color)
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


if __name__ == "__main__":
    main()