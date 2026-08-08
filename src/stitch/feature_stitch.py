"""SIFT 特征拼接（模式一）：有重叠图库图 → 全景。

流程：
  1. 选第一张为参考帧
  2. 逐图与参考帧/最近已加入图做 match_verify（链式），得到各图到参考系的单应
  3. 计算公共画布（所有图 warp 后角点的包围盒）
  4. warp 到画布 + feather 羽化融合（MultiBandBlender 在 OpenCV 5.0 API 不稳定，v1 用自研）

复用 LocalMatcher，零新增依赖。
"""

import cv2
import numpy as np

from src.features.local_features import LocalMatcher


def feather_blend(warped_imgs, warped_masks):
    """羽化加权融合：距离变换 + 高斯模糊生成平滑权重，按权重叠加。"""
    weights = []
    for mk in warped_masks:
        dist = cv2.distanceTransform((mk > 0).astype(np.uint8), cv2.DIST_L2, 3)
        w = cv2.GaussianBlur(dist.astype(np.float32), (21, 21), 0)
        weights.append(np.maximum(w, 1e-6))
    total = np.zeros_like(warped_imgs[0], np.float32)
    wsum = np.zeros((warped_imgs[0].shape[0], warped_imgs[0].shape[1]), np.float32)
    for img, w in zip(warped_imgs, weights):
        total += img.astype(np.float32) * w[..., None]
        wsum += w
    out = total / np.maximum(wsum, 1e-6)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


class FeatureStitcher:
    """SIFT 链式单应拼接。"""

    def __init__(self, min_inliers=10, matcher=None):
        self.min_inliers = min_inliers
        self.matcher = matcher or LocalMatcher(backend="sift", device="auto")

    def stitch(self, images):
        """images: list[bgr] -> (pano, meta)

        meta: {'order': 实际加入顺序, 'H_to_ref': [每图到参考系单应],
               'canvas_offset': (x0,y0), 'failed': 被剔除的图索引列表}
        无法拼接时 pano=None，meta['reason'] 说明原因。
        """
        if len(images) < 2:
            return None, {"reason": "至少需要两张图"}

        n = len(images)
        H_to_ref = [None] * n
        used = [False] * n
        # 参考帧 = 第一张
        H_to_ref[0] = np.eye(3, dtype=np.float64)
        used[0] = True
        last = 0

        for i in range(1, n):
            # 先与参考帧匹配；不足则与最近加入的图链式匹配
            res = self.matcher.match_verify(images[0], images[i])
            H = res["H"]
            if H is None or res["n_inliers"] < self.min_inliers:
                res = self.matcher.match_verify(images[last], images[i])
                H = res["H"]
                if H is not None and res["n_inliers"] >= self.min_inliers:
                    H = H_to_ref[last] @ H.astype(np.float64)
            if H is None or res["n_inliers"] < self.min_inliers:
                continue
            H_to_ref[i] = np.array(H, dtype=np.float64)
            used[i] = True
            last = i

        order = [i for i in range(n) if used[i]]
        failed = [i for i in range(n) if not used[i]]
        if len(order) < 2:
            return None, {"reason": "图库中找不到可匹配的重叠图（inlier 不足）", "failed": failed}

        # ---- 公共画布 ----
        corners = []
        for i in order:
            h, w = images[i].shape[:2]
            c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            c = cv2.perspectiveTransform(c, H_to_ref[i]).reshape(-1, 2)
            corners.append(c)
        corners = np.vstack(corners)
        x0, y0 = np.floor(corners.min(0)).astype(int)
        x1, y1 = np.ceil(corners.max(0)).astype(int)
        W, Hc = x1 - x0, y1 - y0
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)

        # ---- warp + 融合 ----
        warped_imgs, warped_masks = [], []
        for i in order:
            H_final = T @ H_to_ref[i]
            img_w = cv2.warpPerspective(images[i], H_final, (W, Hc),
                                        flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask_w = cv2.warpPerspective(np.full(images[i].shape[:2], 255, np.uint8),
                                         H_final, (W, Hc), flags=cv2.INTER_NEAREST)
            warped_imgs.append(img_w)
            warped_masks.append(mask_w)
        pano = feather_blend(warped_imgs, warped_masks)

        meta = {"order": order, "H_to_ref": H_to_ref, "canvas_offset": (int(x0), int(y0)),
                "failed": failed}
        return pano, meta
