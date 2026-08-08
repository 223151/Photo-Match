"""图库索引：FAISS flat 优先，sklearn/numpy 兜底。

全局特征（L2 归一化后的 768 维向量）入库后，用 L2 距离检索 Top-K。
"""

import json
import os

import numpy as np


class GalleryIndex:
    """内存索引。add() 增量入库，search() 返回 (距离数组, 索引数组)。"""

    def __init__(self, dim, backend="auto"):
        self.dim = dim
        self.ids = []
        self.backend = backend
        self._faiss = None
        self._embeddings = []

        if backend in ("auto", "faiss"):
            try:
                import faiss

                self._faiss = faiss
                self.index = faiss.IndexFlatL2(dim)
                self.backend = "faiss"
            except ImportError:
                if backend == "faiss":
                    raise
                self.backend = "sklearn"
        else:
            self.backend = "sklearn"

    def add(self, embeddings, ids):
        """embeddings: (N, D) float32（须与查询同归一化）。"""
        emb = np.ascontiguousarray(embeddings.astype("float32"))
        if self._faiss is not None:
            self.index.add(emb)
        else:
            self._embeddings.append(emb)
        self.ids.extend(ids)

    def search(self, query_emb, k=5):
        """返回 (dists, idxs)：距离升序，idxs 对应当前 ids 列表的下标。"""
        q = np.ascontiguousarray(np.asarray(query_emb, dtype="float32").reshape(1, -1))
        k = min(k, len(self.ids))
        if self._faiss is not None:
            dists, idxs = self.index.search(q, k)
        else:
            all_emb = np.vstack(self._embeddings)
            dists = ((all_emb - q) ** 2).sum(axis=1)
            idxs = np.argsort(dists)[:k]
            dists = dists[idxs]
        return dists[0], idxs[0]

    def save(self, index_file, meta_file):
        import faiss

        if self._faiss is not None:
            faiss.write_index(self.index, index_file)
        else:
            np.save(index_file + ".npy", np.vstack(self._embeddings))
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump({"ids": self.ids, "backend": self.backend}, f, ensure_ascii=False)

    @classmethod
    def load(cls, index_file, meta_file, dim):
        import faiss

        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(dim, backend=meta.get("backend", "auto"))
        obj.ids = meta["ids"]
        if obj._faiss is not None:
            obj.index = faiss.read_index(index_file)
        else:
            obj._embeddings = [np.load(index_file + ".npy")]
        return obj

    def __len__(self):
        return len(self.ids)
