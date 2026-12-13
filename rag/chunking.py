"""Chunking: split documents into retrievable pieces.

Rules that matter more than the exact size:
- split on structure first (headings, paragraphs), sentences last
- keep the section heading with every chunk, so a chunk still makes sense alone
- overlap a little, so an answer that straddles a boundary isn't lost
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def approx_tokens(text: str) -> int:
    """~4 characters per token for English; good enough for sizing chunks."""
    return max(1, len(text) // 4)


@dataclass
class Chunk:
    text: str
    section: str
    ord: int
    meta: dict = field(default_factory=dict)

    def embed_text(self, title: str) -> str:
        """What we actually embed: title + section + text ("contextual" chunk)."""
        prefix = " > ".join(p for p in (title, self.section) if p)
        return f"{prefix}\n\n{self.text}" if prefix else self.text


def _sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading path, body) pairs."""
    out, path, last, last_head = [], [], 0, ""
    for m in HEADING.finditer(text):
        body = text[last:m.start()].strip()
        if body:
            out.append((last_head, body))
        level, title = len(m.group(1)), m.group(2).strip()
        path = path[: level - 1] + [title]
        last_head, last = " > ".join(path), m.end()
    tail = text[last:].strip()
    if tail:
        out.append((last_head, tail))
    return out or [("", text.strip())]


def _split_long(paragraph: str, max_tokens: int) -> list[str]:
    if approx_tokens(paragraph) <= max_tokens:
        return [paragraph]
    pieces, cur = [], ""
    for sent in SENTENCE.split(paragraph):
        if cur and approx_tokens(cur + " " + sent) > max_tokens:
            pieces.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        pieces.append(cur)
    # A single giant "sentence" (tables, code): hard split by characters.
    final = []
    for p in pieces:
        while approx_tokens(p) > max_tokens * 1.5:
            final.append(p[: max_tokens * 4])
            p = p[max_tokens * 4:]
        final.append(p)
    return final


def chunk_markdown(text: str, max_tokens: int = 350, overlap_tokens: int = 50) -> list[Chunk]:
    """Structure-aware chunking with a small overlap between neighbours."""
    chunks: list[Chunk] = []
    for section, body in _sections(text):
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        units = [u for p in paras for u in _split_long(p, max_tokens)]
        cur: list[str] = []
        for u in units:
            if cur and approx_tokens("\n\n".join(cur + [u])) > max_tokens:
                chunks.append(Chunk("\n\n".join(cur), section, len(chunks)))
                tail = cur[-1]
                cur = [tail[-overlap_tokens * 4:]] if overlap_tokens and approx_tokens(tail) > overlap_tokens else [tail]
                if approx_tokens("\n\n".join(cur + [u])) > max_tokens:
                    cur = []
            cur.append(u)
        if cur:
            chunks.append(Chunk("\n\n".join(cur), section, len(chunks)))
    return chunks
