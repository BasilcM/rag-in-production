"""Hybrid retrieval: vector + keyword, fused with Reciprocal Rank Fusion, then reranked.

Vector search finds paraphrases ("cancel my plan" ~ "terminate subscription").
Keyword search finds exact things vectors blur: error codes, SKUs, names,
function names. RRF merges the two ranked lists without having to make
their scores comparable.
"""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Protocol

import httpx

from .store import Hit


def rrf(result_lists: list[list[Hit]], k: int = 60, weights: list[float] | None = None) -> list[Hit]:
    """Reciprocal Rank Fusion: score = sum(w / (k + rank)). Rank-based, so scales don't matter."""
    weights = weights or [1.0] * len(result_lists)
    scores: dict[int, float] = {}
    best: dict[int, Hit] = {}
    for w, hits in zip(weights, result_lists):
        for rank, h in enumerate(hits, start=1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + w / (k + rank)
            best.setdefault(h.chunk_id, h)
    return [replace(best[cid], score=s) for cid, s in sorted(scores.items(), key=lambda x: -x[1])]


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]: ...


class NoopReranker:
    def rerank(self, query, hits, top_n):
        return hits[:top_n]


class HTTPReranker:
    """Cross-encoder reranker over HTTP. Works with the common /rerank API shape used by
    Hugging Face TEI, Cohere, Jina, Voyage and most gateways:
      POST {query, documents|texts, top_n}  ->  results [{index, relevance_score|score}]
    """

    def __init__(self, url: str | None = None, model: str | None = None, api_key: str | None = None, timeout: float = 10):
        self.url = url or os.environ["RERANK_URL"]
        self.model = model or os.environ.get("RERANK_MODEL")
        self.headers = {"Authorization": f"Bearer {api_key or os.environ.get('RERANK_API_KEY', '')}"}
        self.client = httpx.Client(timeout=timeout)

    def rerank(self, query, hits, top_n):
        if not hits:
            return []
        docs = [f"{h.title} > {h.section}\n{h.text}" for h in hits]
        body = {"query": query, "documents": docs, "texts": docs, "top_n": top_n}
        if self.model:
            body["model"] = self.model
        try:
            r = self.client.post(self.url, json=body, headers=self.headers)
            r.raise_for_status()
            data = r.json()
        except Exception:
            return hits[:top_n]  # degrade to fused order rather than fail the query
        results = data.get("results", data) if isinstance(data, dict) else data
        ranked = sorted(results, key=lambda x: -float(x.get("relevance_score", x.get("score", 0))))
        return [replace(hits[x["index"]], score=float(x.get("relevance_score", x.get("score", 0)))) for x in ranked[:top_n]]


def build_reranker() -> Reranker:
    return HTTPReranker() if os.environ.get("RERANK_URL") else NoopReranker()


def hybrid_search(store, embedder, query: str, tenant_id: str, groups: list[str],
                  k: int = 8, candidates: int = 30, mode: str = "hybrid", reranker: Reranker | None = None) -> list[Hit]:
    """mode: 'vector' | 'keyword' | 'hybrid'."""
    lists = []
    if mode in ("vector", "hybrid"):
        qvec = embedder.embed([query], kind="query")[0]
        lists.append(store.vector_search(qvec, tenant_id, groups, k=candidates))
    if mode in ("keyword", "hybrid"):
        lists.append(store.keyword_search(query, tenant_id, groups, k=candidates))
    fused = lists[0] if len(lists) == 1 else rrf(lists)
    return (reranker or NoopReranker()).rerank(query, fused, k)
