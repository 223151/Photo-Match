"""局部特征提取与几何验证（M2 精排）。

后端：
  - sift    （默认）OpenCV SIFT + BFMatcher ratio-test + RANSAC，稳定通用
  - aliked  kornia ALIKED + 互近邻余弦 + RANSAC（注：kornia 0.8.3 中
            ALIKED 描述子在部分输入上退化，已记录为已知问题，可选）

精排用途：对召回候选做像素级几何验证，判定"是否真的匹配"并给出
匹配区域（单应变换），区分全局特征无法区分的相似/无关图。
"""

import cv2
import numpy as np
import torch


class LocalMatcher:
    def __init__(self, backend="sift", device="auto", ratio=0.75, sim_thr=0.5,
                 max_kp=2048):
        self.backend = backend
        self.ratio = ratio
        self.sim_thr = sim_thr
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and device in ("auto", "cuda") else "cpu"
        )
        # 特征缓存：多候选批量匹配时同一张图（如 query、图库 crop）的特征只提取一次。
        # key=id(img)，value 同时保存 img 引用防止 id 被 GC 复用。
        self._feat_cache = {}
        self._feat_cache_max = 24
        if backend == "aliked":
            from kornia.color import rgb_to_grayscale
            from kornia.feature import ALIKED

            self._rgb2gray = rgb_to_grayscale
            self.extractor = ALIKED(
                model_name="aliked-n16", max_num_keypoints=max_kp
            ).eval().to(self.device)
        else:
            self.sift = cv2.SIFT_create(nfeatures=max_kp)

    # ---------- 特征提取 ----------
    def extract(self, img_bgr):
        """返回 (keypoints Nx2 float32, descriptors NxD float32, scores N)。

        带简单 LRU 缓存：同一 img 对象重复提取直接命中。
        """
        key = id(img_bgr)
        hit = self._feat_cache.get(key)
        if hit is not None:
            return hit[1], hit[2], hit[3]
        kp, desc, score = self._extract_impl(img_bgr)
        if len(self._feat_cache) >= self._feat_cache_max:
            self._feat_cache.pop(next(iter(self._feat_cache)))
        self._feat_cache[key] = (img_bgr, kp, desc, score)
        return kp, desc, score

    def _extract_impl(self, img_bgr):
        if self.backend == "aliked":
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            g = self._rgb2gray(t).to(self.device)
            with torch.no_grad():
                feat = self.extractor(g)[0]
            kp = feat.keypoints.cpu().numpy().astype(np.float32)
            desc = feat.descriptors.cpu().numpy().astype(np.float32)
            score = feat.keypoint_scores.cpu().numpy()
            return kp, desc, score

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = self.sift.detectAndCompute(gray, None)
        if kps is None or len(kps) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), np.zeros(0)
        kp = np.array([k.pt for k in kps], dtype=np.float32)
        return kp, desc.astype(np.float32), np.zeros(len(kp))

    # ---------- 匹配 + 几何验证 ----------
    def match_verify(self, img0, img1, ransac_reproj=5.0):
        """匹配两图并做 RANSAC 单应验证。

        返回 dict：
          n_matches  过滤后匹配数
          H          单应矩阵或 None
          n_inliers  内点数
          inlier_ratio  内点比例
          kpts0/kpts1  内点匹配坐标对
        """
        kp0, d0, _ = self.extract(img0)
        kp1, d1, _ = self.extract(img1)
        if len(kp0) < 2 or len(kp1) < 2:
            return self._empty()

        if self.backend == "aliked":
            m0, m1 = self._match_cosine(d0, d1)
        else:
            m0, m1 = self._match_l2(d0, d1)
        if len(m0) < 4:
            return self._empty(n=len(m0))

        src = kp1[m1].astype(np.float32).reshape(-1, 1, 2)
        dst = kp0[m0].astype(np.float32).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_reproj)
        if H is None:
            return self._empty(n=len(m0))
        mask = mask.ravel().astype(bool)
        return dict(
            n_matches=len(m0), H=H,
            n_inliers=int(mask.sum()),
            inlier_ratio=float(mask.sum()) / max(len(m0), 1),
            kpts0=kp0[m0][mask], kpts1=kp1[m1][mask],
        )

    def _empty(self, n=0):
        return dict(n_matches=n, H=None, n_inliers=0, inlier_ratio=0.0,
                    kpts0=None, kpts1=None)

    def _match_l2(self, d0, d1):
        """SIFT：BFMatcher knn + ratio test。返回匹配对索引。"""
        bf = cv2.BFMatcher(cv2.NORM_L2)
        knn = bf.knnMatch(d0, d1, k=2)
        m0, m1 = [], []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.ratio * n.distance:
                m0.append(m.queryIdx)
                m1.append(m.trainIdx)
        return np.array(m0, dtype=int), np.array(m1, dtype=int)

    def _match_cosine(self, d0, d1):
        """ALIKED：余弦互近邻 + 距离阈值 + ratio test。"""
        d0n = d0 / (np.linalg.norm(d0, axis=1, keepdims=True) + 1e-12)
        d1n = d1 / (np.linalg.norm(d1, axis=1, keepdims=True) + 1e-12)
        sim = d0n @ d1n.T
        nn1 = sim.argmax(1)
        nn2 = sim.argmax(0)
        m0, m1 = [], []
        for i in range(len(d0)):
            j = int(nn1[i])
            if int(nn2[j]) != i or sim[i, j] < self.sim_thr:
                continue
            s = np.sort(sim[i])[::-1]
            if len(s) > 1 and s[1] / (s[0] + 1e-12) > self.ratio:
                continue
            m0.append(i)
            m1.append(j)
        return np.array(m0, dtype=int), np.array(m1, dtype=int)

    @staticmethod
    def is_match(res, min_inliers=15, min_ratio=0.25):
        """判定是否匹配：内点数与内点比例双阈值。"""
        return res["n_inliers"] >= min_inliers and res["inlier_ratio"] >= min_ratio
