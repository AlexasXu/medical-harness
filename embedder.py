"""向量接口，支持自带的 OpenAI 兼容服务、OpenAI 和离线 hash。"""

from __future__ import annotations

import hashlib
import os
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """返回 shape (len(texts), dim) 的 float32 矩阵（已 L2 归一化）。"""
        ...


class CompatibleEmbedder:
    """使用显式配置的 OpenAI 兼容向量服务。"""

    def __init__(self, model: str | None = None,
                 api_key: str | None = None, api_url: str | None = None):
        from openai import OpenAI
        resolved_key = api_key or os.environ.get("EMBEDDING_API_KEY")
        resolved_url = api_url or os.environ.get("EMBEDDING_API_URL")
        self.model = model or os.environ.get("EMBEDDING_MODEL")
        if not (resolved_key and resolved_url and self.model):
            raise ValueError("兼容向量服务需要 EMBEDDING_API_URL、EMBEDDING_API_KEY 和 EMBEDDING_MODEL")
        self.dim = int(os.environ.get("EMBEDDING_DIM", "1024"))
        if self.dim < 1:
            raise ValueError("EMBEDDING_DIM 必须为正整数")
        self._client = OpenAI(base_url=resolved_url, api_key=resolved_key, timeout=60)
        self.name = f"compatible:{self.model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        vecs = []
        for i in range(0, len(texts), 10):
            resp = self._client.embeddings.create(
                model=self.model, input=list(texts[i:i + 10]), encoding_format="float")
            vecs.extend(d.embedding for d in resp.data)
        out = np.asarray(vecs, dtype="float32")
        if out.shape != (len(texts), self.dim):
            raise ValueError("向量服务返回维度与 EMBEDDING_DIM 不一致")
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)  # 幂等归一化
        return out


class OpenAIEmbedder:
    """text-embedding-3-small，Matryoshka 截断到 512 维以省钱；默认返回已归一化向量。"""

    name = "openai:text-embedding-3-small"

    def __init__(self, model: str = "text-embedding-3-small",
                 api_key: str | None = None, dim: int = 512):
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = model
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        resp = self._client.embeddings.create(model=self.model, input=list(texts), dimensions=self.dim)
        vecs = np.array([d.embedding for d in resp.data], dtype="float32")
        # OpenAI 返回已归一化，这里幂等地再归一化一次，保证与 faiss IndexFlatIP 的余弦等价
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        return vecs


class HashEmbedder:
    """零依赖兜底：字符 1-gram + 2-gram 哈希叠加到固定维度。确定性强，无语义。"""

    name = "hash:512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            t = (t or "").strip()
            grams = list(t) + [t[j:j + 2] for j in range(max(0, len(t) - 1))]
            for g in grams:
                h = int(hashlib.md5(g.encode("utf-8")).hexdigest()[:8], 16)
                vecs[i, h % self.dim] += 1.0
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        return vecs


def get_embedder(kind: str = "auto") -> Embedder:
    """auto：compatible 平台 → OpenAI → hash（逐级降级，保证任何环境可跑）。"""
    if kind == "auto":
        if all(os.environ.get(key) for key in ("EMBEDDING_API_KEY", "EMBEDDING_API_URL", "EMBEDDING_MODEL")):
            return CompatibleEmbedder()
        if os.environ.get("OPENAI_API_KEY"):
            return OpenAIEmbedder()
        print("[embedder] 未检测到可用 embedding API，使用离线 hash 向量（无语义，仅验证管线）")
        return HashEmbedder()
    if kind == "compatible":
        return CompatibleEmbedder()
    if kind == "openai":
        return OpenAIEmbedder()
    if kind == "hash":
        return HashEmbedder()
    raise ValueError(f"unknown embedder: {kind}")
