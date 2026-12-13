"""Integration tests against a real PostgreSQL + pgvector.

Set DATABASE_URL (CI starts a pgvector service container). Skipped otherwise.
"""
import os
import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient

from rag import RAG, Document, HashEmbedder, PgVectorStore
from rag.generate import ExtractiveAnswerer
from rag.retrieval import NoopReranker

DSN = os.environ.get("DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="DATABASE_URL not set")


@pytest.fixture(scope="module")
def rag():
    db = f"rag_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DSN, autocommit=True) as c:
        c.execute(f"CREATE DATABASE {db}")
    dsn = DSN.rsplit("/", 1)[0] + "/" + db
    r = RAG(PgVectorStore(dsn, 128).init(), HashEmbedder(128), ExtractiveAnswerer(), NoopReranker())
    docs = {
        "refunds": "# Refunds\n\nRefunds are paid to the original card within 5 business days.",
        "shipping": "# Shipping\n\nExpress shipping arrives the next day in metro cities. Error code SHP-404 means the address was not found.",
        "salaries": "# Salaries\n\nThe salary bands for 2027 are confidential.",
    }
    for d, text in docs.items():
        acl = ["hr"] if d == "salaries" else ["public"]
        r.ingest(Document(id=f"acme:{d}", tenant_id="acme", title=d, text=text, acl=acl))
    r.ingest(Document(id="other:refunds", tenant_id="other", title="refunds", text="# Refunds\n\nOther tenant: 30 days."))
    yield r
    r.store.close()
    with psycopg.connect(DSN, autocommit=True) as c:
        c.execute(f"DROP DATABASE {db} WITH (FORCE)")


def test_reingest_is_idempotent(rag):
    doc = Document(id="acme:refunds", tenant_id="acme", title="refunds",
                   text="# Refunds\n\nRefunds are paid to the original card within 5 business days.")
    assert rag.ingest(doc) == "unchanged"


def test_hybrid_finds_paraphrase_and_exact_codes(rag):
    assert rag.search("how long until I get my money back refunds", "acme", ["public"], k=1)[0].doc_id == "acme:refunds"
    assert rag.search("SHP-404", "acme", ["public"], k=1, mode="keyword")[0].doc_id == "acme:shipping"


def test_tenant_and_acl_isolation(rag):
    hits = rag.search("refunds days", "acme", ["public"], k=10)
    assert all(h.doc_id.startswith("acme:") for h in hits)
    assert not any("salaries" in h.doc_id for h in hits)
    hr = rag.search("salary bands", "acme", ["public", "hr"], k=3)
    assert hr[0].doc_id == "acme:salaries"


def test_ask_cites_or_refuses(rag):
    a = rag.ask("how many business days do refunds take", "acme", ["public"])
    assert a.grounded and a.citations and "5 business days" in a.text
    a2 = rag.ask("zzzz qqqq", "acme", ["public"])
    assert a2.text.startswith("I couldn't find")


def test_update_and_delete(rag):
    rag.ingest(Document(id="acme:tmp", tenant_id="acme", title="tmp", text="# Tmp\n\nThe launch code is PURPLE-17."))
    assert rag.search("PURPLE-17", "acme", ["public"], k=1, mode="keyword")[0].doc_id == "acme:tmp"
    rag.ingest(Document(id="acme:tmp", tenant_id="acme", title="tmp", text="# Tmp\n\nThe launch code is GREEN-3."))
    assert not rag.search("PURPLE-17", "acme", ["public"], k=3, mode="keyword")
    assert rag.store.delete_document("acme:tmp", "acme")
    assert not rag.search("GREEN-3", "acme", ["public"], k=3, mode="keyword")


def test_small_tenant_is_not_starved_by_hnsw_filtering():
    """HNSW scans ~ef_search candidates, THEN applies the WHERE clause. A tenant that owns
    a tiny slice of the table can get fewer than k results. The store must still return k."""
    import numpy as np

    from rag.chunking import Chunk

    db = f"rag_starve_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DSN, autocommit=True) as c:
        c.execute(f"CREATE DATABASE {db}")
        c.execute(f"ALTER DATABASE {db} SET enable_seqscan = off")  # make the planner pick HNSW
    store = PgVectorStore(DSN.rsplit("/", 1)[0] + "/" + db, 128).init()
    with store.pool.connection() as c:
        # Without this the planner uses the tenant btree for a tiny tenant, which is itself
        # a good mitigation. Drop it so HNSW is the only option and the fallback is exercised.
        c.execute("DROP INDEX chunks_tenant")
    try:
        rng = np.random.default_rng(0)
        vecs = rng.normal(size=(3000, 128)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        store.upsert_document("big:bulk", "big", "bulk", None, ["public"], "h", "test",
                              [Chunk(f"bulk {i}", "", i) for i in range(3000)], list(vecs))
        store.upsert_document("tiny:few", "tiny", "few", None, ["public"], "h2", "test",
                              [Chunk(f"tiny {i}", "", i) for i in range(8)], list(-vecs[:8]))
        with store.pool.connection() as c, c.transaction():  # the problem, shown directly
            c.execute("SET LOCAL hnsw.ef_search = 10")
            raw = c.execute("SELECT id FROM chunks WHERE tenant_id = 'tiny' ORDER BY embedding <=> %s LIMIT 5",
                            (vecs[100],)).fetchall()
        if tuple(int(x) for x in store.version.split(".")[:2]) < (0, 8):
            # Older pgvector: the plain HNSW query really does come back short.
            # (pgvector 0.8 estimates filtered costs better and may avoid the index here.)
            assert len(raw) < 5
        for _ in range(7):  # more than psycopg's prepare threshold
            assert len(store.vector_search(vecs[100], "tiny", ["public"], k=5, ef_search=10)) == 5
    finally:
        store.close()
        with psycopg.connect(DSN, autocommit=True) as c:
            c.execute(f"DROP DATABASE {db} WITH (FORCE)")


def test_api_end_to_end(rag, monkeypatch):
    from api import main

    monkeypatch.setattr(main, "KEYS", {"k1": {"tenant": "acme", "groups": ["public"], "user": "u"}})
    main.state["rag"] = rag
    with TestClient(main.app) as c:
        assert c.post("/v1/ask", json={"query": "refunds"}).status_code == 401
        H = {"Authorization": "Bearer k1"}
        r = c.post("/v1/documents", json={"id": "faq", "title": "faq", "text": "# FAQ\n\nGift cards never expire."}, headers=H)
        assert r.status_code == 202
        r = c.post("/v1/ask", json={"query": "do gift cards expire"}, headers=H).json()
        assert r["grounded"] and r["sources"][0]["doc_id"] == "faq"
        assert c.post("/v1/search", json={"query": "salary bands"}, headers=H).json()["results"][0]["doc_id"] != "salaries"
        assert b"rag_request_seconds" in c.get("/metrics").content
    main.state.pop("rag", None)
