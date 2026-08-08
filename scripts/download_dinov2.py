"""
下载 DINOv2 权重到本地目录
==========================
背景：本项目沙箱环境无法写入 HF hub 的全局缓存目录（snapshot 链接创建失败，
导致缓存文件为 0 字节）。因此手动经 hf-mirror 把权重下载到 data/models/ 下，
模型从本地目录加载，彻底绕开 hub 缓存机制。

运行：python scripts/download_dinov2.py
产物：data/models/dinov2-base/{config.json, preprocessor_config.json, model.safetensors}
"""
import os
import sys

import requests

BASE = "https://hf-mirror.com/facebook/dinov2-base/resolve/main"
FILES = ["config.json", "preprocessor_config.json", "model.safetensors"]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "models", "dinov2-base")


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in FILES:
        path = os.path.join(OUT, name)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"[skip] {name} 已存在 ({os.path.getsize(path) / 1e6:.1f} MB)")
            continue
        url = f"{BASE}/{name}"
        print(f"[下载] {name} ...")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        print(f"[完成] {name} -> {os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
