"""
M0 · SIFT 基线 demo
===================
目标：验证图像匹配核心链路可用 ——
  投喂"参考图"(合成场景) + "局部图"(场景的裁剪块，带旋转/缩放/亮度变化)，
  用 SIFT + FLANN + RANSAC 匹配，并在参考图中框出局部图对应的位置。

运行：python scripts/m0_sift_baseline.py
输出：
  outputs/m0_scene_query.png      输入对：场景图 + 局部图
  outputs/m0_match_lines.png     特征点匹配连线图
  outputs/m0_localization.png    定位结果：在场景图中框出局部图所在区域
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.image_io import save_image  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(42)


def make_scene(w=800, h=600):
    """生成一张合成的场景图：网格 + 彩色几何图形 + 文字。"""
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    for x in range(0, w, 40):
        cv2.line(img, (x, 0), (x, h), (226, 226, 226), 1)
    for y in range(0, h, 40):
        cv2.line(img, (0, y), (w, y), (226, 226, 226), 1)
    for _ in range(30):
        x, y = int(rng.integers(10, w - 60)), int(rng.integers(10, h - 60))
        color = tuple(int(c) for c in rng.integers(60, 210, size=3))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(10, 38)), color, -1)
        else:
            ww, hh = int(rng.integers(20, 60)), int(rng.integers(20, 60))
            cv2.rectangle(img, (x, y), (x + ww, y + hh), color, -1)
    cv2.putText(img, "PHOTO MATCH DEMO", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 30), 3)
    cv2.putText(img, "M0 SIFT BASELINE", (500, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2)
    return img


def make_query(scene, x=400, y=300, w=240, h=180):
    """从场景中裁剪局部块，施加旋转+缩放+亮度变化，模拟真实拍摄的局部图。"""
    patch = scene[y:y + h, x:x + w].copy()
    M_rot = cv2.getRotationMatrix2D((w / 2, h / 2), 15.0, 0.85)
    patch = cv2.warpAffine(patch, M_rot, (w, h), borderValue=(240, 240, 240))
    patch = cv2.convertScaleAbs(patch, alpha=1.1, beta=12)
    return patch


def match(scene, query):
    """SIFT + FLANN + ratio test + RANSAC 单应验证，返回匹配信息与变换。"""
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(scene, None)
    kp2, des2 = sift.detectAndCompute(query, None)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    knn = flann.knnMatch(des1, des2, k=2)
    good = [m for m, n in knn if m.distance < 0.75 * n.distance]
    H, mask, inliers = None, None, 0
    if len(good) >= 4:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)   # scene
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)   # query
        H, mask = cv2.findHomography(dst, src, cv2.RANSAC, 5.0)
        inliers = int(mask.sum()) if mask is not None else 0
    return kp1, kp2, good, H, inliers


def pad_to(img, height, val=60):
    """垂直居中填充到指定高度。"""
    if img.shape[0] < height:
        top = (height - img.shape[0]) // 2
        bottom = height - img.shape[0] - top
        return cv2.copyMakeBorder(img, top, bottom, 0, 0, cv2.BORDER_CONSTANT, value=(val, val, val))
    return img


def main():
    print("== M0 · SIFT 基线 ==")
    scene = make_scene()
    query = make_query(scene)
    kp1, kp2, good, H, inliers = match(scene, query)
    print(f"特征点数：场景 {len(kp1)}，局部图 {len(kp2)}")
    print(f"ratio-test 匹配：{len(good)}，RANSAC inlier：{inliers}")

    # 1) 输入对
    pad = 20
    side = np.full((max(scene.shape[0], query.shape[0]), pad, 3), 60, dtype=np.uint8)
    side[:query.shape[0]] = 60
    pair = np.hstack([scene, side, pad_to(query, scene.shape[0])])
    save_image(os.path.join(OUT_DIR, "m0_scene_query.png"), pair)

    # 2) 匹配连线
    top = sorted(good, key=lambda m: m.distance)[:100]
    lined = cv2.drawMatches(scene, kp1, query, kp2, top, None,
                            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    save_image(os.path.join(OUT_DIR, "m0_match_lines.png"), lined)

    # 3) 定位
    loc = scene.copy()
    if H is not None:
        h, w = query.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        sc = cv2.perspectiveTransform(corners, H).reshape(-1, 2).astype(int)
        cv2.polylines(loc, [sc], True, (0, 0, 220), 3)
        cv2.putText(loc, "matched region", (sc[0][0] - 10, max(sc[0][1] - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 220), 2)
        # 真值框（用于对比）
        cv2.rectangle(loc, (400, 300), (400 + 240, 300 + 180), (20, 180, 20), 2)
        cv2.putText(loc, "ground truth", (400, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 180, 20), 2)
    save_image(os.path.join(OUT_DIR, "m0_localization.png"), loc)

    print(f"定位框已画出，结果见 outputs/ 目录。inlier={inliers}，定位{'成功' if H is not None and inliers >= 8 else '失败'}")


if __name__ == "__main__":
    main()
