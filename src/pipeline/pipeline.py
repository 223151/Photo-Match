"""端到端匹配流水线：检测(可选) → 全局召回 → 局部精排 → 判定。

MatchPipeline 把各模块组装起来，对外提供：
  match_pair(query_bgr, cand_bgr)  —— 单对即时判定
  match_gallery(query_bgr, gallery) —— 对图库批量判定并排序
  detect_crops(img_bgr)             —— YOLO 检测裁剪（可选）
"""

import os

import cv2
import numpy as np
import yaml
from PIL import Image


_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_config(path=None):
    path = path or os.path.join(_ROOT, "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class MatchPipeline:
    def __init__(self, config=None):
        self.cfg = config or load_config()
        self._embedder = None
        self._matcher = None
        self._detector = None

    # ---------- 懒加载 ----------
    @property
    def embedder(self):
        if self._embedder is None:
            from src.features.global_embedding import GlobalEmbedding
            self._embedder = GlobalEmbedding(
                model_name=self.cfg["model"]["global_backbone"],
                device=self.cfg["env"]["device"])
        return self._embedder

    @property
    def matcher(self):
        if self._matcher is None:
            from src.features.local_features import LocalMatcher
            self._matcher = LocalMatcher(
                backend=self.cfg["model"]["local_backend"],
                max_kp=self.cfg["model"]["local_max_kp"],
                device=self.cfg["env"]["device"])
        return self._matcher

    @property
    def detector(self):
        if self._detector is None:
            from src.detect.detector import ObjectDetector
            self._detector = ObjectDetector(
                model_name=self.cfg["model"]["detector"],
                conf=self.cfg["detect"]["conf"])
        return self._detector

    # ---------- 基础操作 ----------
    def embed(self, img_bgr):
        return self.embedder.embed_image(
            Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)))

    def detect_crops(self, img_bgr):
        """检测裁剪；未启用/不可用/无目标时返回 [整图]。"""
        if not self.cfg["detect"]["enabled"]:
            return [(img_bgr, None)]
        crops = self.detector.crops(img_bgr, expand=self.cfg["detect"]["expand"])
        return crops if crops else [(img_bgr, None)]

    # ---------- 单对判定 ----------
    def match_pair(self, query_bgr, cand_bgr, cos=None):
        """返回 dict：cos 全局相似度 / good / inliers / ratio / matched / H。

        cos: 可传入已算好的余弦相似度（归一化向量的点积），避免重复提取
             DINOv2 特征（多候选场景由调用方批量计算，性能优化）。
        """
        if cos is None:
            cos = float(np.dot(self.embed(query_bgr), self.embed(cand_bgr)))
        res = self.matcher.match_verify(
            cand_bgr, query_bgr,
            ransac_reproj=self.cfg["matching"]["ransac_reproj"])
        m = self.cfg["matching"]
        matched = (
            cos >= m["global_threshold"]
            and res["n_inliers"] >= m["min_inliers"]
            and res["inlier_ratio"] >= m["min_inlier_ratio"]
        )
        return dict(cos=cos, good=res["n_matches"], inliers=res["n_inliers"],
                    ratio=res["inlier_ratio"], matched=matched, H=res["H"])

    # ---------- 图库批量 ----------
    def match_gallery(self, query_bgr, gallery):
        """gallery: list[(name, bgr_img)] -> 排序结果 list[dict]。

        每条包含候选的每个实例（检测裁剪后）：label = name[:#i]。
        全量精排（无 Top-K 截断）；query 的 DINOv2 特征只提取一次。
        """
        e_q = self.embed(query_bgr)
        results = []
        for name, img in gallery:
            for idx, (crop, box) in enumerate(self.detect_crops(img)):
                cos = float(np.dot(e_q, self.embed(crop)))
                r = self.match_pair(query_bgr, crop, cos=cos)
                r["name"] = name
                r["instance"] = idx
                r["box"] = box          # 检测框（整图坐标），无检测时为 None
                r["crop"] = crop
                results.append(r)
        results.sort(key=lambda r: (r["matched"], r["cos"], r["inliers"]), reverse=True)
        return results

    # ---------- 多参考图：共享图库索引 + 召回 Top-K 精排 ----------
    def build_gallery(self, gallery):
        """gallery: [(name, bgr)] -> (items, embs, index)

        items: [(label, crop_bgr, box_or_None)]，检测启用时按实例展开。
        embs:  (N, D) float32 全部实例的全局特征（供 cos 复用）。
        index: GalleryIndex（FAISS，已含全部实例的全局特征）。
        """
        from src.index.gallery_index import GalleryIndex

        items = []
        for name, img in gallery:
            crops = self.detect_crops(img)
            for idx, (crop, box) in enumerate(crops):
                label = f"{name}#{idx}" if len(crops) > 1 else name
                items.append((label, crop, box))
        if not items:
            return [], np.zeros((0, 768), np.float32), GalleryIndex(dim=768)
        embs = np.vstack([self.embed(crop) for _, crop, _ in items]).astype("float32")
        index = GalleryIndex(dim=embs.shape[1], backend=self.cfg["index"]["backend"])
        index.add(embs, [label for label, _, _ in items])
        return items, embs, index

    def match_multi_queries(self, queries, gallery, top_k=None):
        """多参考图批量匹配。

        queries: [(qname, bgr_img), ...]
        gallery: [(name, bgr_img), ...]
        top_k:   每张参考图精排的候选数（默认取 config.index.top_k）

        返回 {qname: {"total": 图库项数, "matched": 匹配数, "results": [...]}}。
        图库索引只构建一次，所有参考图共享；全局余弦相似度由 FAISS 距离
        换算直接复用（不再重复提取图库 DINOv2 特征），每个参考图仅对召回
        Top-K 做局部精排（LocalMatcher 特征缓存进一步复用 SIFT 特征）。
        """
        top_k = top_k or self.cfg["index"]["top_k"]
        items, embs, index = self.build_gallery(gallery)
        total = len(items)
        out = {}
        for qname, qimg in queries:
            e_q = self.embed(qimg)
            if total == 0:
                out[qname] = {"total": 0, "matched": 0, "results": []}
                continue
            dists, idxs = index.search(e_q, min(top_k, total))
            results = []
            for j, d in zip(idxs, dists):
                label, crop, box = items[int(j)]
                # 归一化向量 L2 距离与余弦相似度：||a-b||² = 2 - 2cos → cos = 1 - d/2
                cos = float(1.0 - float(d) / 2.0)
                r = self.match_pair(qimg, crop, cos=cos)
                r["name"] = label
                r["box"] = box
                r["crop"] = crop
                results.append(r)
            results.sort(key=lambda r: (r["matched"], r["cos"], r["inliers"]), reverse=True)
            out[qname] = {
                "total": total,
                "matched": sum(1 for r in results if r["matched"]),
                "results": results,
            }
        return out
