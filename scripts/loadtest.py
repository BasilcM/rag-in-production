"""Load test the search/ask endpoints at several concurrency levels.

python scripts/loadtest.py --url http://localhost:8000 --endpoint /v1/search --seconds 20 --concurrency 1,8,32
"""
import argparse
import asyncio
import json
import random
import socket
import statistics
import time
from pathlib import Path

import httpx


async def run_level(url, endpoint, key, questions, conc, seconds):
    lat, errors, done = [], 0, 0
    stop = time.perf_counter() + seconds

    # TCP_NODELAY: httpx writes headers and body separately; with Nagle + delayed ACK
    # that adds ~40 ms per request and you'd be measuring the client, not the server.
    transport = httpx.AsyncHTTPTransport(socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)])
    async with httpx.AsyncClient(base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=30,
                                 transport=transport) as c:
        async def worker():
            nonlocal errors, done
            while time.perf_counter() < stop:
                t0 = time.perf_counter()
                try:
                    r = await c.post(endpoint, json={"query": random.choice(questions), "k": 6})
                    r.raise_for_status()
                    lat.append((time.perf_counter() - t0) * 1000)
                    done += 1
                except Exception:
                    errors += 1

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(conc)))
        elapsed = time.perf_counter() - t0
    lat.sort()
    return {"concurrency": conc, "rps": round(done / elapsed, 1), "p50_ms": round(statistics.median(lat), 1),
            "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 1), "errors": errors, "requests": done}


async def main(a):
    qs = [json.loads(l)["q"] for l in Path(a.questions).read_text().splitlines() if l.strip()]
    results = []
    for conc in [int(x) for x in a.concurrency.split(",")]:
        r = await run_level(a.url, a.endpoint, a.key, qs, conc, a.seconds)
        results.append(r)
        print(r, flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--endpoint", default="/v1/search")
    p.add_argument("--key", default="dev-key")
    p.add_argument("--questions", default="evals/questions.jsonl")
    p.add_argument("--seconds", type=int, default=20)
    p.add_argument("--concurrency", default="1,8,32")
    p.add_argument("--out")
    asyncio.run(main(p.parse_args()))
