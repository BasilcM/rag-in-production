"""Pure unit tests: no database needed."""
import numpy as np

from rag import HashEmbedder, Hit, chunk_markdown, rrf
from rag.generate import NOT_FOUND, ExtractiveAnswerer, answer, build_prompt, check_citations


def H(i, doc="d", score=1.0, text="t"):
    return Hit(i, doc, "Title", "Sec", text, score)


def test_chunker_keeps_headings_and_limits_size():
    md = "# Guide\n\nIntro para.\n\n## Install\n\n" + ("Run the installer. " * 200) + "\n\n## Use\n\nCall it."
    chunks = chunk_markdown(md, max_tokens=120, overlap_tokens=20)
    assert {c.section for c in chunks} == {"Guide", "Guide > Install", "Guide > Use"}
    assert all(len(c.text) // 4 <= 180 for c in chunks)
    install = [c for c in chunks if c.section.endswith("Install")]
    assert len(install) > 3
    assert chunks[0].embed_text("Doc").startswith("Doc > Guide")


def test_chunker_handles_no_headings_and_empty():
    assert chunk_markdown("") == []
    assert chunk_markdown("just one line")[0].section == ""


def test_rrf_rewards_agreement():
    a = [H(1), H(2), H(3)]
    b = [H(3), H(4), H(1)]
    fused = [h.chunk_id for h in rrf([a, b])]
    assert fused[:2] == [1, 3]           # found by both lists
    assert set(fused) == {1, 2, 3, 4}


def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder(64)
    v1, v2 = e.embed(["hello world", "hello world"])
    assert np.allclose(v1, v2) and abs(np.linalg.norm(v1) - 1) < 1e-5
    a, b, c = e.embed(["reset my password", "password reset steps", "shipping to Kerala"])
    assert a @ b > a @ c


def test_citation_checks():
    assert check_citations("Use argparse [1].", 3) == ([1], True)
    assert check_citations("Use argparse [7].", 3)[1] is False      # invented source number
    assert check_citations("Use argparse.", 3)[1] is False          # uncited
    assert check_citations(NOT_FOUND, 3) == ([], True)


def test_answer_refuses_without_sources_and_cites_with_them():
    assert answer("q", [], ExtractiveAnswerer()).text == NOT_FOUND
    hits = [H(1, text="Refunds take five business days. Shipping is free.")]
    a = answer("how long do refunds take", hits, ExtractiveAnswerer())
    assert a.grounded and a.citations == [1] and "Refunds" in a.text


def test_prompt_numbers_sources_and_respects_budget():
    hits = [H(i, text="x" * 3000) for i in range(10)]
    p = build_prompt("q", hits, max_chars=7000)
    assert "[1]" in p and "[2]" in p and "[4]" not in p
