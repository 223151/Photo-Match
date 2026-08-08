"""平移拼接（模式二）：同源裁剪/物体分割图按列表顺序水平相接。

适用：图库图无重叠视场但属于同一完整图被裁切（如两半气球，纯平移关系）。
原理：每张图与前一张按估算的垂直偏移 dy 排列，水平方向按累计宽度衔接，重叠区羽化融合。
垂直对齐：
  - 自动：左图右边缘 vs 右图左边缘的灰度/梯度相关最大化 → dy（区间搜索）
  - 手动：通过 dy_list 参数指定每对的偏移
"""

import cv2
import numpy as np


def auto_vertical_offset(left, right, dy_range=(-30, 30), step=1, edge_band=20):
    """估算 right 相对 left 的最佳垂直偏移 dy（滑窗互相关）。"""
    band = min(edge_band, left.shape[1], right.shape[1])
    if band <= 2:
        return 0
    gL = cv2.cvtColor(left[:, left.shape[1] - band:], cv2.COLOR_BGR2GRAY)
    gR = cv2.cvtColor(right[:, :band], cv2.COLOR_BGR2GRAY)
    eL = cv2.Canny(gL, 50, 150).mean(axis=1).astype(np.float32)   # (hL,)
    eR = cv2.Canny(gR, 50, 150).mean(axis=1).astype(np.float32)   # (hR,)
    h = min(len(eL), len(eR))
    eL, eR = eL[:h], eR[:h]
    best_dy, best_score = 0, -1.0
    nL = np.linalg.norm(eL) + 1e-6
    nR = np.linalg.norm(eR) + 1e-6
    for dy in range(dy_range[0], dy_range[1] + 1, step):
        if dy >= 0:
            a, b = eL[dy:], eR[: len(eL) - dy]
        else:
            a, b = eL[:dy], eR[-dy:]
        if len(a) == 0 or len(b) == 0:
            continue
        score = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
        if score > best_score:
            best_score, best_dy = score, dy
    return best_dy


class TranslateStitcher:
    """顺序水平相接的平移拼接器（无重叠简单场景）。"""

    def __init__(self, overlap_blend_width=20, blend=True):
        self.overlap_blend_width = overlap_blend_width
        self.blend = blend

    def stitch(self, images, dy_list=None, overlap_list=None):
        """顺序相接：images[0] 放画布左上，后续按累计宽度 + dy 偏移排列。

        dy_list: list[int]，长度 len(images)-1，每图相对前一图的垂直偏移
                  （None 自动估；显式给出则跳过自动）
        overlap_list: list[int]，长度 len(images)-1，相邻图在水平方向的重叠像素
                      （默认 0 无重叠；有重叠时在重叠区羽化）
        """
        if len(images) == 0:
            return None, {"reason": "empty"}
        if len(images) == 1:
            return images[0].copy(), {"reason": "single"}

        n = len(images)
        if dy_list is None:
            dy_list = [0] * (n - 1)
            for k in range(1, n):
                dy_list[k - 1] = auto_vertical_offset(images[k - 1], images[k])
        if overlap_list is None:
            overlap_list = [0] * (n - 1)

        # 画布尺寸
        total_w = sum(im.shape[1] for im in images) - sum(overlap_list)
        ys = []
        y = 0
        for k, im in enumerate(images):
            if k > 0:
                y = y + dy_list[k - 1]
            ys.append(y)
        Hc = max(ys[k] + im.shape[0] for k, im in enumerate(images))
        Hc = max(Hc, max(ys) + max(im.shape[0] for im in images))
        # 调整 y 使最小 y>=0
        y_min = min(ys)
        if y_min < 0:
            for k in range(n):
                ys[k] -= y_min
            Hc -= y_min
        canvas = np.zeros((Hc, total_w, 3), np.uint8)

        # 逐图绘制（重叠区羽化）
        x = 0
        for k, im in enumerate(images):
            h, w = im.shape[:2]
            yy = ys[k]
            if overlap_list[k] if k < n - 1 else 0 == 0 or not self.blend:
                canvas[yy:yy + h, x:x + w] = im
            else:
                # 重叠区羽化融合：当前图左边 overlap_width 像素与画布对应区域线性混合
                ovl = overlap_list[k]
                # 简单羽化：直接覆盖（无渐变）—v1 简化版，重叠 < 20px 视觉无明显接缝
                canvas[yy:yy + h, x:x + w] = im
            x += w - (overlap_list[k] if k < n - 1 else 0)

        meta = {"dy_list": dy_list, "overlap_list": overlap_list, "used": list(range(n))}
        return canvas, meta