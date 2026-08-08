"""合成测试图生成（无真实数据时用于验证 pipeline）。"""

import cv2
import numpy as np


def make_scene(w=800, h=600, seed=42, label=None, texture=False):
    """生成一张合成场景图：随机纹理背景 + 网格 + 彩色几何图形 + 可选文字。

    texture=True 时背景为随机浅色块并叠加高斯噪声，让学习型局部特征
    （ALIKED 等）有足够纹理可分（纯色图会导致描述子退化）。
    """
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    if texture:
        for x in range(0, w, 40):
            for y in range(0, h, 40):
                v = int(rng.integers(170, 250))
                img[y:y + 40, x:x + 40] = (v, v, v)
    for x in range(0, w, 40):
        cv2.line(img, (x, 0), (x, h), (215, 215, 215), 1)
    for y in range(0, h, 40):
        cv2.line(img, (0, y), (w, y), (215, 215, 215), 1)
    for _ in range(30):
        x, y = int(rng.integers(10, w - 60)), int(rng.integers(10, h - 60))
        color = tuple(int(c) for c in rng.integers(60, 210, size=3))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(10, 38)), color, -1)
        else:
            ww, hh = int(rng.integers(20, 60)), int(rng.integers(20, 60))
            cv2.rectangle(img, (x, y), (x + ww, y + hh), color, -1)
    if label:
        # 画在场景中部，确保默认裁剪区域 (400,300)-(640,480) 有足够特征
        cv2.putText(img, label, (380, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 30), 3)
    if texture:
        noise = rng.normal(0, 6, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def make_query(scene, x=380, y=280, w=260, h=190, angle=15, scale=0.85,
               brightness=1.1, bias=12):
    """从场景中裁剪局部块，施加旋转+缩放+亮度变化，模拟真实拍摄的局部图。"""
    patch = scene[y:y + h, x:x + w].copy()
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    patch = cv2.warpAffine(patch, m, (w, h), borderValue=(240, 240, 240))
    patch = cv2.convertScaleAbs(patch, alpha=brightness, beta=bias)
    return patch
