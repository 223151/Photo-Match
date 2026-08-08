"""全局图像特征提取：DINOv2（transformers 接口）。

用于召回阶段 —— 把任意一张图编码为固定维度向量，供 FAISS/sklearn 检索。
"""

# 国内网络默认走 HF 镜像；HF 缓存放到项目内（沙箱环境无法写用户全局缓存目录）。
# 两者都必须在导入 transformers 之前设置才生效。
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", os.path.join(_PROJECT_ROOT, ".cache", "hf"))

import numpy as np
import torch
from PIL import Image


class GlobalEmbedding:
    """DINOv2 全局特征提取器（懒加载模型，首次调用下载权重）。"""

    def __init__(self, model_name="facebook/dinov2-base", device="auto", use_cls=True):
        # 注意：transformers 5.x 中类名是 Dinov2Model（小写 v2），DinoV2Model 已移除。
        from transformers import AutoImageProcessor, Dinov2Model

        # 优先使用本地权重（scripts/download_dinov2.py 下载，绕开 HF hub 缓存问题）
        local_dir = os.path.join(_PROJECT_ROOT, "data", "models", "dinov2-base")
        if model_name == "facebook/dinov2-base" and os.path.isfile(
            os.path.join(local_dir, "model.safetensors")
        ):
            model_name = local_dir

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and device in ("auto", "cuda") else "cpu"
        )
        self.model = Dinov2Model.from_pretrained(model_name).eval().to(self.device)
        self.proc = AutoImageProcessor.from_pretrained(model_name)
        self.use_cls = use_cls
        self.dim = 768 if "base" in model_name or "large" in model_name else 384

    @torch.no_grad()
    def embed_images(self, images, batch_size=16):
        """list[PIL.Image] -> (N, D) float32，已做 L2 归一化。"""
        embs = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            inp = self.proc(batch, return_tensors="pt").to(self.device)
            out = self.model(**inp)
            if self.use_cls:
                feats = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
            else:
                feats = out.last_hidden_state[:, 1:].mean(dim=1)
            embs.append(feats.float().cpu().numpy())
        emb = np.vstack(embs)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        return emb.astype("float32")

    def embed_paths(self, paths, batch_size=16):
        images = [Image.open(p).convert("RGB") for p in paths]
        return self.embed_images(images, batch_size)

    def embed_image(self, img):
        """单张 PIL.Image -> (D,) float32。"""
        return self.embed_images([img])[0]
