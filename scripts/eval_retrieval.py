"""Retrieval eval: does the right document come back, and how high?

python scripts/eval_retrieval.py --tenant demo --questions evals/questions.jsonl
Reports hit rate@1/@5, MRR@10 and p50/p95 latency for vector, keyword and hybrid
search (plus reranking if RERANK_URL is set). Run it on every change to chunking,
embeddings or retrieval.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import RAG  # noqa: E402


def evaluate(rag, cases, tenant, mode, k=10):
    hit1 = hit5 = 0
    rr, lat, misses = [], [], []
    for c in cases:
        t0 = time.perf_counter()
        hits = rag.search(c["q"], tenant, ["public"], k=k, mode=mode)
        lat.append((time.perf_counter() - t0) * 1000)
        docs = []
        for h in hits:  # rank by document, not chunk
            d = h.doc_id.split(":", 1)[-1]
            if d not in docs:
                docs.append(d)
        rank = docs.index(c["doc"]) + 1 if c["doc"] in docs else None
        hit1 += rank == 1
        hit5 += bool(rank and rank <= 5)
        rr.append(1 / rank if rank else 0.0)
        if not rank or rank > 5:
            misses.append(c["q"])
    n = len(cases)
    lat.sort()
    return {"mode": mode, "hit@1": hit1 / n, "hit@5": hit5 / n, "mrr@10": sum(rr) / n,
            "p50_ms": statistics.median(lat), "p95_ms": lat[int(0.95 * (n - 1))], "misses": misses}


def main(a):
    rag = RAG.from_env()
    cases = [json.loads(l) for l in Path(a.questions).read_text().splitlines() if l.strip()]
    rag.search("warm up", a.tenant, ["public"], k=5)
    print(f"{len(cases)} questions · embedder={rag.embedder.name} · reranker={type(rag.reranker).__name__}\n")
    print(f"{'mode':8} {'hit@1':>6} {'hit@5':>6} {'MRR@10':>7} {'p50 ms':>7} {'p95 ms':>7}")
    out = []
    for mode in ("vector", "keyword", "hybrid"):
        r = evaluate(rag, cases, a.tenant, mode)
        out.append(r)
        print(f"{mode:8} {r['hit@1']:>6.0%} {r['hit@5']:>6.0%} {r['mrr@10']:>7.2f} {r['p50_ms']:>7.1f} {r['p95_ms']:>7.1f}")
    if a.show_misses:
        for r in out:
            print(f"\n{r['mode']} misses (not in top 5):", *r["misses"], sep="\n  ")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tenant", default="demo")
    p.add_argument("--questions", default="evals/questions.jsonl")
    p.add_argument("--show-misses", action="store_true")
    p.add_argument("--json")
    main(p.parse_args())
