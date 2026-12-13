"""Build a real-text test corpus from the Python standard library's own docstrings.

No download needed: every Python install ships this documentation. Each module
becomes one Markdown document (module docstring + its public classes/functions).

python scripts/build_corpus.py --out data/pydocs
"""
import argparse
import importlib
import inspect
import sys
import warnings
from pathlib import Path

SKIP = {"antigravity", "this", "idlelib", "tkinter", "turtle", "turtledemo", "lib2to3", "test", "ensurepip",
        "pydoc_data", "msvcrt", "winreg", "winsound", "_winapi", "nt", "venv", "xxsubtype", "xxlimited"}


def doc_for(modname: str) -> str | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = importlib.import_module(modname)
    except Exception:
        return None
    top = inspect.getdoc(mod)
    if not top or len(top) < 200:
        return None
    parts = [f"# {modname}", top]
    members = []
    for name, obj in inspect.getmembers(mod):
        if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
            continue
        if inspect.isclass(obj) or inspect.isfunction(obj) or inspect.isbuiltin(obj):
            d = inspect.getdoc(obj)
            if d and len(d) > 60:
                kind = "class" if inspect.isclass(obj) else "function"
                members.append(f"## {modname}.{name} ({kind})\n\n{d}")
    parts.extend(members[:40])
    text = "\n\n".join(parts)
    return text if len(text) > 400 else None


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for name in sorted(sys.stdlib_module_names):
        if name.startswith("_") or name in SKIP:
            continue
        text = doc_for(name)
        if text:
            (out / f"{name}.md").write_text(text)
            n += 1
    print(f"wrote {n} documents to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/pydocs")
    main(Path(p.parse_args().out))
