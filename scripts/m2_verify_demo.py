"""
M2 · 局部特征精排验证 demo
============================
验证 LightGlue 架构（此处用 ALIKED + 互近邻 + RANSAC）能区分 M1 中
全局特征无法区分的正/负样本：

  pair A: query1（scene 局部块, 旋转15°+缩放0.85） vs scene  → 期望匹配
  pair B: query2（distractor_a 局部块）                vs scene  → 期望拒绝

运行：python scripts/m2_verify_demo.py
输出：outputs/m2_pairA_match.png / m2_pairB_match.png / m2_summary.txt
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features.local_features import LocalMatcher       # noqa: E402
from src.utils.image_io import save_image                  # noqa: E402
from src.utils.synthetic import make_query, make_scene     # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_match(img0, img1, res, title=""):
    """在并排图上画匹配连线（仅 inlier）。"""
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    h = max(h0, h1)
    canvas = np.full((h, w0 + w1 + 10, 3), 255, dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0 + 10:w0 + 10 + w1] = img1
    if res["kpts0"] is not None:
        k0, k1 = res["kpts0"], res["kpts1"]
        for a, b in zip(k0, k1):
            pa = (int(a[0]), int(a[1]))
            pb = (int(b[0]) + w0 + 10, int(b[1]))
            cv2.line(canvas, pa, pb, (0, 120, 255), 1)
            cv2.circle(canvas, pa, 3, (0, 0, 220), -1)
            cv2.circle(canvas, pb, 3, (0, 0, 220), -1)
    cv2.putText(canvas, f"{title} inlier={res['n_inliers']} match={res['n_matches']}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return canvas


def main():
    print("== M2 · 局部特征精排验证 ==")
    matcher = LocalMatcher(device="auto")
    scene = make_scene(seed=42, label="SCENE")     # 与 M0 一致，特征丰富
    dist_a = make_scene(seed=99, label="DIST A")
    q1 = make_query(scene, 400, 300, 240, 180, angle=15, scale=0.85)
    q2 = make_query(dist_a, 300, 220, 220, 160, angle=8, scale=0.9)

    rA = matcher.match_verify(scene, q1)
    rB = matcher.match_verify(scene, q2)
    okA = LocalMatcher.is_match(rA)
    okB = not LocalMatcher.is_match(rB)

    print(f"[pair A 正样本] inlier={rA['n_inliers']} / {rA['n_matches']} "
          f"ratio={rA['inlier_ratio']:.2f} → {'匹配 ✔' if okA else '未匹配 ✘'}（期望：匹配）")
    print(f"[pair B 负样本] inlier={rB['n_inliers']} / {rB['n_matches']} "
          f"ratio={rB['inlier_ratio']:.2f} → {'已拒绝 ✔' if okB else '误匹配 ✘'}（期望：拒绝）")

    save_image(os.path.join(OUT_DIR, "m2_pairA_match.png"), draw_match(scene, q1, rA, "A: scene vs 局部块"))
    save_image(os.path.join(OUT_DIR, "m2_pairB_match.png"), draw_match(scene, q2, rB, "B: scene vs 无关局部块"))
    with open(os.path.join(OUT_DIR, "m2_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"A inlier={rA['n_inliers']} ratio={rA['inlier_ratio']:.2f} 判定={'匹配' if okA else '未匹配'}\n")
        f.write(f"B inlier={rB['n_inliers']} ratio={rB['inlier_ratio']:.2f} 判定={'已拒绝' if okB else '误匹配'}\n")
    print("\n结果已保存: outputs/m2_pairA_match.png, m2_pairB_match.png, m2_summary.txt")


if __name__ == "__main__":
    main()
