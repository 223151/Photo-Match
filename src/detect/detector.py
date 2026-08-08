"""YOLO 物体检测（ultralytics）：对图库图先检测出实例，再裁剪送入匹配。

用于"从图片中找到同类物体"场景的召回增强：
整图全局特征对"图中有多个物体"不敏感，先检测裁剪出每个实例，
再对每个实例分别做全局特征 + 局部精排，定位"哪个物体是目标"。
"""

import os

import cv2
import numpy as np


class ObjectDetector:
    """YOLO 检测器（懒加载；权重下载失败时 available=False 并降级为整图）。"""

    def __init__(self, model_name="yolov8n.pt", conf=0.3):
        self.conf = conf
        self.available = False
        self.model = None
        # 若项目根目录已有权重文件，优先使用（避免联网下载）
        local = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                             model_name)
        if os.path.isfile(local):
            model_name = local
        try:
            from ultralytics import YOLO

            self.model = YOLO(model_name)  # 首次会联网下载 yolov8n.pt
            self.available = True
        except Exception as e:  # 网络失败/模型缺失 → 降级
            print(f"[ObjectDetector] YOLO 不可用（{type(e).__name__}: {str(e)[:120]}），降级为整图匹配")

    def detect(self, img_bgr):
        """返回 [dict(x1,y1,x2,y2,conf,cls)] 检测框列表（原始坐标）。"""
        if not self.available:
            return []
        res = self.model.predict(img_bgr, conf=self.conf, verbose=False)
        boxes = []
        for r in res:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                boxes.append(dict(x1=x1, y1=y1, x2=x2, y2=y2,
                                  conf=float(box.conf[0]), cls=int(box.cls[0])))
        return boxes

    def crops(self, img_bgr, expand=0.10, min_size=64):
        """检测并裁剪实例区域（外扩 expand），返回 [(crop_bgr, box)]。"""
        h, w = img_bgr.shape[:2]
        out = []
        for b in self.detect(img_bgr):
            x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
            dx, dy = int((x2 - x1) * expand), int((y2 - y1) * expand)
            x1, y1 = max(0, x1 - dx), max(0, y1 - dy)
            x2, y2 = min(w, x2 + dx), min(h, y2 + dy)
            if (x2 - x1) < min_size or (y2 - y1) < min_size:
                continue
            out.append((img_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)))
        return out
