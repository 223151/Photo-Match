"""图像读写工具：兼容 OpenCV 在部分 Windows 环境下 imwrite 失效的问题。"""

import os

import cv2
import numpy as np


def save_image(path, img, ext=None):
    """保存图像。

    先尝试 cv2.imwrite；若失败（OpenCV 5.0 + Windows 下已知静默失败问题），
    回退为 imencode + 二进制写入（支持 unicode 路径）。
    """
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = ext or os.path.splitext(path)[1] or ".png"
    if not cv2.imwrite(path, img):
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            raise RuntimeError(f"图像编码失败: {path}")
        with open(path, "wb") as f:
            f.write(buf.tobytes())
    return path


def load_image(path, mode=cv2.IMREAD_COLOR):
    """读取图像；同样回退 imdecode 以兼容 unicode 路径。"""
    path = os.path.abspath(path)
    img = cv2.imread(path, mode)
    if img is None:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, mode)
    return img
