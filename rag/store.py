"""PostgreSQL + pgvector store: documents, chunks, vector and keyword search.

Why Postgres: vectors live next to the metadata, permissions and
transactions you already have. One query can filter by tenant and ACL,
rank by similarity and join back to the source document.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id            text PRIMARY KEY,
    tenant_id     text NOT NULL,
    title         text NOT NULL,
    source        text,
    acl           text[] NOT NULL DEFAULT '{{public}}',   -- groups allowed to read it
    content_hash  text NOT NULL,
    embed_model   text NOT NULL,
    meta          jsonb NOT NULL DEFAULT '{{}}',
    updated_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id         bigserial PRIMARY KEY,
    doc_id     text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id  text NOT NULL,
    acl        text[] NOT NULL,
    ord        int NOT NULL,
    section    text NOT NULL DEFAULT '',
    text       text NOT NULL,
    embedding  vector({dim}) NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS
               (to_tsvector('english', section || ' ' || text)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_tenant ON chunks (tenant_id);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (doc_id);
"""


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    title: str
    section: str
    text: str
    score: float
    source: str | None = None


def content_hash(title: str, text: str, acl: list[str]) -> str:
    return hashlib.sha256(json.dumps([title, text, sorted(acl)]).encode()).hexdigest()


class PgVectorStore:
    def __init__(self, dsn: str, dim: int, pool_size: int = 10):
        self.dsn, self.dim, self.pool_size = dsn, dim, pool_size
        self.pool: ConnectionPool | None = None
        self.version: str | None = None

    def init(self) -> "PgVectorStore":
        """Create the schema (idempotent), then open a pool whose connections know the vector type."""
        with psycopg.connect(self.dsn, autocommit=True) as c:
            c.execute(SCHEMA.format(dim=self.dim))
            self.version = c.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
        self.pool = ConnectionPool(self.dsn, min_size=1, max_size=self.pool_size, open=True, configure=self._configure)
        return self

    @staticmethod
    def _configure(conn) -> None:
        register_vector(conn)
        # psycopg prepares a statement after 5 runs and reuses its plan. A cached plan
        # ignores per-query planner settings like the exact-scan fallback below.
        conn.prepare_threshold = None

    def close(self) -> None:
        if self.pool:
            self.pool.close()

    # ------------------------------------------------------------------ writes
    def get_hash(self, doc_id: str) -> str | None:
        with self.pool.connection() as c:
            row = c.execute("SELECT content_hash FROM documents WHERE id=%s", (doc_id,)).fetchone()
            return row[0] if row else None

    def upsert_document(self, doc_id, tenant_id, title, source, acl, chash, embed_model, chunks, vectors, meta=None):
        """Replace a document and all its chunks in ONE transaction: readers never see half a document."""
        with self.pool.connection() as c, c.transaction():
            c.execute(
                """INSERT INTO documents (id, tenant_id, title, source, acl, content_hash, embed_model, meta, updated_at)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s, now())
                   ON CONFLICT (id) DO UPDATE SET tenant_id=EXCLUDED.tenant_id, title=EXCLUDED.title,
                     source=EXCLUDED.source, acl=EXCLUDED.acl, content_hash=EXCLUDED.content_hash,
                     embed_model=EXCLUDED.embed_model, meta=EXCLUDED.meta, updated_at=now()""",
                (doc_id, tenant_id, title, source, acl, chash, embed_model, json.dumps(meta or {})))
            c.execute("DELETE FROM chunks WHERE doc_id=%s", (doc_id,))
            with c.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (doc_id, tenant_id, acl, ord, section, text, embedding) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    [(doc_id, tenant_id, acl, ch.ord, ch.section, ch.text, vec) for ch, vec in zip(chunks, vectors)])

    def delete_document(self, doc_id: str, tenant_id: str) -> bool:
        with self.pool.connection() as c:
            return c.execute("DELETE FROM documents WHERE id=%s AND tenant_id=%s", (doc_id, tenant_id)).rowcount > 0

    # ------------------------------------------------------------------ reads
    def vector_search(self, qvec: np.ndarray, tenant_id: str, groups: list[str], k: int = 20,
                      ef_search: int = 100) -> list[Hit]:
        sql = """SELECT c.id, c.doc_id, d.title, c.section, c.text, d.source,
                        1 - (c.embedding <=> %s) AS score
                 FROM chunks c JOIN documents d ON d.id = c.doc_id
                 WHERE c.tenant_id = %s AND c.acl && %s
                 ORDER BY c.embedding <=> %s LIMIT %s"""
        with self.pool.connection() as c, c.transaction():
            c.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
            if self.version and tuple(int(x) for x in self.version.split(".")[:2]) >= (0, 8):
                # pgvector >= 0.8: keep scanning the graph until enough rows pass the filter.
                c.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = c.execute(sql, (qvec, tenant_id, groups, qvec, k)).fetchall()
            if len(rows) < k:
                # Older pgvector: a selective filter can starve the HNSW scan. Small result
                # sets mean a small slice of data, so an exact scan is cheap and correct.
                c.execute("SET LOCAL enable_indexscan = off")
                c.execute("SET LOCAL enable_seqscan = on")  # in case it was disabled globally
                rows = c.execute(sql, (qvec, tenant_id, groups, qvec, k)).fetchall()
        return [Hit(r[0], r[1], r[2], r[3], r[4], float(r[6]), r[5]) for r in rows]

    def keyword_search(self, query: str, tenant_id: str, groups: list[str], k: int = 20) -> list[Hit]:
        """Full-text search with OR semantics, so natural-language questions still match."""
        sql = """WITH q AS (SELECT NULLIF(replace(plainto_tsquery('english', %s)::text, '&', '|'), '')::tsquery AS tq)
                 SELECT c.id, c.doc_id, d.title, c.section, c.text, d.source, ts_rank_cd(c.tsv, q.tq) AS score
                 FROM chunks c JOIN documents d ON d.id = c.doc_id, q
                 WHERE q.tq IS NOT NULL AND c.tsv @@ q.tq AND c.tenant_id = %s AND c.acl && %s
                 ORDER BY score DESC LIMIT %s"""
        with self.pool.connection() as c:
            rows = c.execute(sql, (query, tenant_id, groups, k)).fetchall()
        return [Hit(r[0], r[1], r[2], r[3], r[4], float(r[6]), r[5]) for r in rows]

    def stats(self) -> dict:
        with self.pool.connection() as c:
            c.row_factory = dict_row
            return c.execute("""SELECT (SELECT count(*) FROM documents) AS documents,
                                       (SELECT count(*) FROM chunks) AS chunks,
                                       pg_size_pretty(pg_total_relation_size('chunks')) AS chunks_size""").fetchone()
