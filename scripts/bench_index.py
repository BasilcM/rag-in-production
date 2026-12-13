"""Benchmark pgvector indexes: recall vs latency, build time, size, and filtered search.

python scripts/bench_index.py --n 100000 --dim 384 --queries 200
Uses clustered synthetic vectors (like real embeddings, they are not uniform).
Ground truth comes from an exact scan, so "recall@10" means: of the true 10
nearest neighbours, how many did the index return?
"""
import argparse
import io
import json
import os
import statistics
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

DSN = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost/rag")


def make_data(n, dim, latent=48, seed=7, proj_seed=42):
    """Real embeddings have low intrinsic dimension: generate a 48-d latent space,
    project it to `dim`, add a little noise and normalise."""
    rng = np.random.default_rng(seed)
    w = np.random.default_rng(proj_seed).normal(size=(latent, dim)).astype(np.float32)
    z = rng.normal(size=(n, latent)).astype(np.float32) * np.linspace(2.0, 0.5, latent, dtype=np.float32)
    x = z @ w + 0.5 * rng.normal(size=(n, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def load(conn, x, tenants):
    conn.execute("DROP TABLE IF EXISTS bench")
    conn.execute(f"CREATE TABLE bench (id int PRIMARY KEY, tenant int NOT NULL, embedding vector({x.shape[1]}))")
    buf = io.StringIO()
    for i, v in enumerate(x):
        buf.write(f"{i}\t{i % tenants}\t[{','.join(f'{f:.6f}' for f in v)}]\n")
    buf.seek(0)
    with conn.cursor().copy("COPY bench (id, tenant, embedding) FROM STDIN") as cp:
        while chunk := buf.read(1 << 20):
            cp.write(chunk)
    conn.execute("VACUUM ANALYZE bench")


def timed_queries(conn, qs, sql_extra="", k=10, params=()):
    ids, lat = [], []
    for q in qs:
        t0 = time.perf_counter()
        rows = conn.execute(f"SELECT id FROM bench {sql_extra} ORDER BY embedding <=> %s LIMIT {k}", (*params, q)).fetchall()
        lat.append((time.perf_counter() - t0) * 1000)
        ids.append([r[0] for r in rows])
    lat.sort()
    return ids, statistics.median(lat), lat[int(0.95 * (len(lat) - 1))]


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def size(conn, name):
    return conn.execute("SELECT pg_relation_size(%s)", (name,)).fetchone()[0] / 2**20


def main(a):
    res = {"n": a.n, "dim": a.dim, "queries": a.queries}
    x = make_data(a.n, a.dim)
    rng = np.random.default_rng(1)
    qs = list(make_data(a.queries, a.dim, seed=1))  # fresh points from the same distribution

    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.prepare_threshold = None  # plan every query fresh, so settings changes take effect
        register_vector(conn)
        conn.execute("SET maintenance_work_mem = '2GB'")
        conn.execute("SET max_parallel_maintenance_workers = 1")
        t0 = time.perf_counter()
        load(conn, x, a.tenants)
        res["load_s"] = round(time.perf_counter() - t0, 1)
        res["table_mb"] = round(size(conn, "bench"), 1)

        conn.execute("SET enable_indexscan = off")
        truth, p50, p95 = timed_queries(conn, qs)
        res["exact"] = {"p50_ms": round(p50, 2), "p95_ms": round(p95, 2), "recall": 1.0}
        print("exact", res["exact"], flush=True)
        conn.execute("RESET enable_indexscan")

        # ---------------- HNSW
        t0 = time.perf_counter()
        conn.execute("CREATE INDEX bench_hnsw ON bench USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64)")
        res["hnsw_build_s"] = round(time.perf_counter() - t0, 1)
        res["hnsw_mb"] = round(size(conn, "bench_hnsw"), 1)
        res["hnsw"] = []
        for ef in (10, 20, 40, 80, 160, 320):
            conn.execute(f"SET hnsw.ef_search = {ef}")
            found, p50, p95 = timed_queries(conn, qs)
            row = {"ef_search": ef, "recall": round(recall(found, truth), 3), "p50_ms": round(p50, 2), "p95_ms": round(p95, 2)}
            res["hnsw"].append(row)
            print("hnsw", row, flush=True)

        # ---------------- filtered search: 1 tenant = 1/tenants of the rows
        conn.execute("SET hnsw.ef_search = 40")
        t = 3
        sub_truth = []
        conn.execute("SET enable_indexscan = off")
        sub_truth, _, _ = timed_queries(conn, qs[:100], "WHERE tenant = %s", params=(t,))
        conn.execute("RESET enable_indexscan")
        found, p50, p95 = timed_queries(conn, qs[:100], "WHERE tenant = %s", params=(t,))
        plan = conn.execute("EXPLAIN SELECT id FROM bench WHERE tenant = 3 ORDER BY embedding <=> %s LIMIT 10", (qs[0],)).fetchall()
        res["filtered_planner_default"] = {"selectivity": f"1/{a.tenants}", "uses_hnsw": "bench_hnsw" in str(plan),
                                           "avg_returned_of_10": round(float(np.mean([len(f) for f in found])), 2),
                                           "recall": round(recall(found, sub_truth), 3), "p50_ms": round(p50, 2)}
        print("filtered (planner default)", res["filtered_planner_default"], flush=True)
        conn.execute("SET enable_seqscan = off")  # what happens when the planner does pick the vector index
        for ef in (40, 400):
            conn.execute(f"SET hnsw.ef_search = {ef}")
            found, p50, p95 = timed_queries(conn, qs[:100], "WHERE tenant = %s", params=(t,))
            row = {"ef_search": ef, "avg_returned_of_10": round(float(np.mean([len(f) for f in found])), 2),
                   "recall": round(recall(found, sub_truth), 3), "p50_ms": round(p50, 2)}
            res.setdefault("filtered_forced_hnsw", []).append(row)
            print("filtered (forced HNSW)", row, flush=True)
        conn.execute("RESET enable_seqscan")
        conn.execute("DROP INDEX bench_hnsw")

        # ---------------- IVFFlat
        lists = int(a.n ** 0.5)
        t0 = time.perf_counter()
        conn.execute(f"CREATE INDEX bench_ivf ON bench USING ivfflat (embedding vector_cosine_ops) WITH (lists={lists})")
        res["ivf_build_s"] = round(time.perf_counter() - t0, 1)
        res["ivf_mb"] = round(size(conn, "bench_ivf"), 1)
        res["ivf_lists"] = lists
        res["ivf"] = []
        for probes in (1, 4, 10, 20, 40):
            conn.execute(f"SET ivfflat.probes = {probes}")
            found, p50, p95 = timed_queries(conn, qs)
            row = {"probes": probes, "recall": round(recall(found, truth), 3), "p50_ms": round(p50, 2), "p95_ms": round(p95, 2)}
            res["ivf"].append(row)
            print("ivf", row, flush=True)
        conn.execute("DROP TABLE bench")

    print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100_000)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--tenants", type=int, default=100)
    p.add_argument("--out")
    main(p.parse_args())
