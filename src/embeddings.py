"""Local text embeddings (BGE-M3 served by LM Studio) and a tiny in-memory index.

The index is a matrix of L2-normalised vectors, so cosine similarity is a dot
product. It is saved to a .npz file together with the embedding model name and
a hash of the source texts, so it is rebuilt only when either changes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from openai import OpenAI

from src.config import load_config


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    cfg = load_config()["embeddings"]
    return OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], max_retries=0, timeout=120)


def embed(texts: list[str]) -> np.ndarray:
    """Embed texts and return an (n, dim) float32 matrix of unit vectors."""
    model = load_config()["embeddings"]["model"]
    resp = _client().embeddings.create(model=model, input=texts)
    vecs = np.array([d.embedding for d in sorted(resp.data, key=lambda d: d.index)], dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def texts_hash(texts: list[str]) -> str:
    return hashlib.sha256("␞".join(texts).encode("utf-8")).hexdigest()[:16]


@dataclass
class VectorIndex:
    ids: list[str]
    vectors: np.ndarray      # (n, dim), unit length
    model: str
    source_hash: str

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        """Return the k most similar ids with their cosine scores, best first."""
        scores = self.vectors @ query_vec
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=np.array(self.ids), vectors=self.vectors,
                 model=np.array(self.model), source_hash=np.array(self.source_hash))

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        d = np.load(path)
        return cls(ids=[str(i) for i in d["ids"]], vectors=d["vectors"],
                   model=str(d["model"]), source_hash=str(d["source_hash"]))
