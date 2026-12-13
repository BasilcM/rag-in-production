"""Embedding providers behind one interface.

- OpenAICompatibleEmbedder: OpenAI, Voyage/Jina-style gateways, vLLM,
  Ollama, Hugging Face TEI - anything that speaks POST /v1/embeddings.
- HashEmbedder: deterministic, offline, no model download. It is a
  lexical baseline (hashed words, bigrams and character trigrams), used
  for tests and for running the whole stack without a key. It does NOT
  understand meaning; swap it for a real model before judging quality.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from collections import OrderedDict
from typing import Protocol

import numpy as np

WORD = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray: ...


class HashEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _features(self, text: str):
        words = WORD.findall(text.lower())
        for w in words:
            yield "w:" + w, 1.0
            padded = f"#{w}#"
            for i in range(len(padded) - 2):
                yield "c:" + padded[i:i + 3], 0.3
        for a, b in zip(words, words[1:]):
            yield f"b:{a}_{b}", 0.7

    def embed(self, texts, kind="document"):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, t in enumerate(texts):
            for feat, w in self._features(t):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += w if (h >> 63) & 1 else -w
            n = np.linalg.norm(out[row])
            if n:
                out[row] /= n
        return out


class OpenAICompatibleEmbedder:
    """Batched, retried, with an in-memory cache for repeated queries."""

    def __init__(self, model: str | None = None, dim: int | None = None, base_url: str | None = None,
                 api_key: str | None = None, batch_size: int = 64, query_prefix: str = "", cache_size: int = 10_000):
        from openai import OpenAI

        self.model = model or os.environ.get("EMBED_MODEL", "text-embedding-3-small")
        self.dim = dim or int(os.environ.get("EMBED_DIM", "1536"))
        self.name = self.model
        self.client = OpenAI(base_url=base_url or os.environ.get("EMBED_BASE_URL") or None,
                             api_key=api_key or os.environ.get("EMBED_API_KEY") or os.environ.get("OPENAI_API_KEY", "none"),
                             max_retries=3, timeout=60)
        self.batch_size = batch_size
        self.query_prefix = query_prefix or os.environ.get("EMBED_QUERY_PREFIX", "")
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_size = cache_size

    def embed(self, texts, kind="document"):
        if kind == "query" and self.query_prefix:  # many models want an instruction on queries
            texts = [self.query_prefix + t for t in texts]
        result: list[np.ndarray | None] = [self._cache.get(t) for t in texts]
        todo = [i for i, v in enumerate(result) if v is None]
        for s in range(0, len(todo), self.batch_size):
            idx = todo[s:s + self.batch_size]
            kwargs = {"dimensions": self.dim} if "text-embedding-3" in self.model else {}
            resp = self.client.embeddings.create(model=self.model, input=[texts[i] for i in idx], **kwargs)
            for i, d in zip(idx, resp.data):
                v = np.asarray(d.embedding, dtype=np.float32)
                v /= (np.linalg.norm(v) or 1.0)
                result[i] = v
                self._cache[texts[i]] = v
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return np.vstack(result).astype(np.float32)


def build_embedder(kind: str | None = None) -> Embedder:
    kind = (kind or os.environ.get("EMBEDDER", "hash")).lower()
    if kind in ("openai", "api", "tei", "ollama", "vllm"):
        return OpenAICompatibleEmbedder()
    return HashEmbedder(int(os.environ.get("EMBED_DIM", "384")))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) or math.inf))
