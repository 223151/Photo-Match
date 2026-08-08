"""匹配结果可视化（OpenCV 绘制，标注使用英文避免中文渲染问题）。"""

import cv2
import numpy as np


def draw_localization(reference_bgr, query_bgr, res, color=(0, 0, 220),
                      draw_lines=True, max_lines=60):
    """在 reference 图上画出 query 的匹配区域框与内点连线。

    参数：
      reference_bgr  参考图（要被定位的那张）
      query_bgr      query 图（局部图）
      res            match_pair/match_verify 的返回 dict（含 H、inliers）
    """
    vis = reference_bgr.copy()
    if res.get("H") is not None and res.get("inliers", 0) >= 8:
        h, w = query_bgr.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        sc = cv2.perspectiveTransform(corners, res["H"]).reshape(-1, 2).astype(int)
        cv2.polylines(vis, [sc], True, color, 3)
        cv2.putText(vis, f"match inlier={res['inliers']}",
                    (sc[0][0] - 10, max(sc[0][1] - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return vis


def hstack_pairs(pairs, max_w=1600):
    """pairs: list[(title, bgr_img)]，并排拼接成一张宽图（标题英文）。"""
    cell_h = 280
    cells = []
    for title, img in pairs:
        cell = cv2.resize(img, (int(img.shape[1] * cell_h / img.shape[0]), cell_h))
        cv2.putText(cell, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cells.append(cell)
    h = max(c.shape[0] for c in cells)
    canvases = []
    for c in cells:
        pad = np.full((h - c.shape[0], c.shape[1], 3), 255, dtype=np.uint8)
        canvases.append(np.vstack([c, pad]))
    joined = np.hstack(canvases)
    if joined.shape[1] > max_w:
        joined = cv2.resize(joined, (max_w, int(joined.shape[0] * max_w / joined.shape[1])))
    return joined
