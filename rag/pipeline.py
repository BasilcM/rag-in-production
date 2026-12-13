"""The RAG pipeline: ingest documents, answer questions."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from .chunking import chunk_markdown
from .embeddings import Embedder, build_embedder
from .generate import Answer, answer, build_answerer
from .retrieval import build_reranker, hybrid_search
from .store import PgVectorStore, content_hash


@dataclass
class Document:
    id: str
    tenant_id: str
    title: str
    text: str
    source: str | None = None
    acl: list[str] = field(default_factory=lambda: ["public"])
    meta: dict = field(default_factory=dict)


class RAG:
    def __init__(self, store: PgVectorStore, embedder: Embedder | None = None, answerer=None, reranker=None):
        self.store = store
        self.embedder = embedder or build_embedder()
        self.answerer = answerer or build_answerer()
        self.reranker = reranker or build_reranker()

    @classmethod
    def from_env(cls) -> "RAG":
        emb = build_embedder()
        store = PgVectorStore(os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost/rag"), emb.dim).init()
        return cls(store, emb)

    def ingest(self, doc: Document, max_tokens: int = 350) -> str:
        """Idempotent: unchanged documents are skipped, changed ones replaced atomically."""
        h = content_hash(doc.title, doc.text, doc.acl)
        if self.store.get_hash(doc.id) == h:
            return "unchanged"
        chunks = chunk_markdown(doc.text, max_tokens=max_tokens)
        if not chunks:
            return "empty"
        vectors = self.embedder.embed([c.embed_text(doc.title) for c in chunks], kind="document")
        self.store.upsert_document(doc.id, doc.tenant_id, doc.title, doc.source, doc.acl, h,
                                   self.embedder.name, chunks, list(vectors), doc.meta)
        return f"indexed {len(chunks)} chunks"

    def search(self, query: str, tenant_id: str, groups: list[str], k: int = 6, mode: str = "hybrid"):
        return hybrid_search(self.store, self.embedder, query, tenant_id, groups, k=k, mode=mode, reranker=self.reranker)

    def ask(self, question: str, tenant_id: str, groups: list[str], k: int = 6) -> Answer:
        return answer(question, self.search(question, tenant_id, groups, k=k), self.answerer)
