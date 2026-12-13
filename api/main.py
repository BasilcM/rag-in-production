"""RAG API: ingest, search and ask, with tenants and per-user access control.

Every query is filtered by tenant AND by the caller's groups inside the
database query, so a user can never retrieve a chunk they couldn't open.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from rag import RAG, Document

# API key -> caller identity. In production this comes from your auth provider (JWT claims).
DEFAULT_KEYS = {"dev-key": {"tenant": "demo", "groups": ["public"], "user": "dev"}}
KEYS = json.loads(os.environ["API_KEYS_JSON"]) if os.environ.get("API_KEYS_JSON") else DEFAULT_KEYS

LAT = Histogram("rag_request_seconds", "Latency by route", ["route"], buckets=(.01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10))
RETRIEVED = Histogram("rag_retrieved_chunks", "Chunks returned per query", buckets=(0, 1, 2, 4, 6, 8, 12, 20))
NOT_FOUND = Counter("rag_answers_not_found_total", "Questions answered with 'not found'")
UNGROUNDED = Counter("rag_answers_ungrounded_total", "Answers without valid citations")
INGESTED = Counter("rag_documents_ingested_total", "Documents ingested", ["status"])

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["rag"] = state.get("rag") or RAG.from_env()
    yield
    state["rag"].store.close()


app = FastAPI(title="RAG in production", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    LAT.labels(request.url.path if not request.url.path.startswith("/v1/documents/") else "/v1/documents/{id}").observe(time.perf_counter() - t0)
    return resp


def caller(authorization: str = Header(default="")) -> dict:
    ident = KEYS.get(authorization.removeprefix("Bearer ").strip())
    if not ident:
        raise HTTPException(401, "missing or invalid API key")
    return ident


class DocIn(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=2_000_000)
    source: str | None = None
    acl: list[str] = ["public"]


class QueryIn(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    k: int = Field(default=6, ge=1, le=20)
    mode: str = Field(default="hybrid", pattern="^(hybrid|vector|keyword)$")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/readyz")
def readyz(response: Response):
    try:
        with state["rag"].store.pool.connection(timeout=2) as c:
            c.execute("SELECT 1")
        return {"ready": True}
    except Exception:
        response.status_code = 503
        return {"ready": False}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/documents", status_code=202)
def ingest(doc: DocIn, background: BackgroundTasks, who: dict = Depends(caller)):
    """Ingestion runs after the response; large backfills should go through a queue + workers instead."""
    d = Document(id=f"{who['tenant']}:{doc.id}", tenant_id=who["tenant"], title=doc.title, text=doc.text,
                 source=doc.source, acl=doc.acl)

    def run():
        status = state["rag"].ingest(d)
        INGESTED.labels(status.split()[0]).inc()

    background.add_task(run)
    return {"id": doc.id, "status": "accepted"}


@app.delete("/v1/documents/{doc_id}")
def delete(doc_id: str, who: dict = Depends(caller)):
    if not state["rag"].store.delete_document(f"{who['tenant']}:{doc_id}", who["tenant"]):
        raise HTTPException(404, "document not found")
    return {"deleted": doc_id}


def _hits_json(hits):
    return [{"n": i, "doc_id": h.doc_id.split(":", 1)[-1], "title": h.title, "section": h.section,
             "score": round(h.score, 4), "text": h.text[:600]} for i, h in enumerate(hits, start=1)]


@app.post("/v1/search")
async def search(body: QueryIn, who: dict = Depends(caller)):
    hits = await run_in_threadpool(state["rag"].search, body.query, who["tenant"], who["groups"], body.k, body.mode)
    RETRIEVED.observe(len(hits))
    return {"results": _hits_json(hits)}


@app.post("/v1/ask")
async def ask(body: QueryIn, who: dict = Depends(caller)):
    ans = await run_in_threadpool(state["rag"].ask, body.query, who["tenant"], who["groups"], body.k)
    RETRIEVED.observe(len(ans.sources))
    if not ans.citations:
        NOT_FOUND.inc()
    if not ans.grounded:
        UNGROUNDED.inc()
    return {"answer": ans.text, "grounded": ans.grounded, "citations": ans.citations,
            "sources": [s for s in _hits_json(ans.sources) if s["n"] in ans.citations]}
