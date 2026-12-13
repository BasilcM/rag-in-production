"""Ingest a folder of Markdown/text files.

python scripts/ingest.py data/pydocs --tenant demo
Re-running is cheap: unchanged documents are skipped by content hash.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag import RAG, Document  # noqa: E402


def main(folder: str, tenant: str, acl: list[str]) -> None:
    rag = RAG.from_env()
    t0, counts = time.perf_counter(), {}
    for path in sorted(Path(folder).glob("**/*")):
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        status = rag.ingest(Document(id=f"{tenant}:{path.stem}", tenant_id=tenant, title=path.stem,
                                     text=path.read_text(errors="ignore"), source=str(path), acl=acl))
        key = status.split()[0]
        counts[key] = counts.get(key, 0) + 1
    print(f"{counts} in {time.perf_counter() - t0:.1f}s  store={rag.store.stats()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--tenant", default="demo")
    p.add_argument("--acl", default="public")
    a = p.parse_args()
    main(a.folder, a.tenant, a.acl.split(","))
