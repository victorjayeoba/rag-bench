"""One runnable check. `python test_ragbench.py` -- no pytest needed."""
from pathlib import Path

from ragbench import (BM25Index, Chunk, DenseIndex, HashEmbedder, answer_in_context, chunk_doc,
                      mrr, precision_at_k, recall_at_k, rrf)


def test_metrics():
    r = ["a.md", "b.md", "c.md"]
    assert recall_at_k(r, {"b.md"}, 5) == 1.0
    assert recall_at_k(r, {"b.md"}, 1) == 0.0                  # b is at rank 2
    assert recall_at_k(r, {"a.md", "z.md"}, 5) == 0.5          # z never retrieved
    assert abs(precision_at_k(r, {"a.md"}, 2) - 0.5) < 1e-9
    assert mrr(r, {"b.md"}) == 0.5
    assert mrr(r, {"zzz.md"}) == 0.0
    assert precision_at_k([], {"a.md"}, 3) == 0.0        # retrieved nothing -> 0, not nan
    assert recall_at_k([], {"a.md"}, 3) == 0.0
    # recall is monotonic non-decreasing in k
    rr = [recall_at_k(r, {"c.md"}, k) for k in range(1, 4)]
    assert rr == sorted(rr)


def test_answer_wordings():
    texts = ["kept for five years", "no answer here"]
    assert answer_in_context(texts, "five years", 2) == 1.0
    assert answer_in_context(texts, ["60 months", "five years"], 2) == 1.0
    assert answer_in_context(texts, ["60 months"], 2) == 0.0


def test_chunking():
    cs = chunk_doc("d.md", "word " * 600)
    assert len(cs) > 1
    assert all(c.doc == "d.md" for c in cs)
    assert [c.id for c in cs] == [f"d.md#{i}" for i in range(len(cs))]
    assert chunk_doc("e.md", "")== []
    try:
        chunk_doc("f.md", "x", size=10, overlap=10)
        raise AssertionError("expected ValueError on overlap >= size")
    except ValueError:
        pass


def test_bm25_ranks_exact_match_first():
    chunks = [Chunk("x#0", "x.md", "the capital of france is paris"),
              Chunk("y#0", "y.md", "bananas grow in warm climates"),
              Chunk("z#0", "z.md", "paris hilton released an album")]
    hits = BM25Index(chunks).search("capital of france", k=3)
    assert hits and chunks[hits[0][0]].doc == "x.md"
    assert BM25Index(chunks).search("zzzzz nonexistent", k=3) == []


def test_dense_retrieves_itself():
    chunks = [Chunk("a#0", "a.md", "neural networks and backpropagation"),
              Chunk("b#0", "b.md", "sourdough bread starter recipe")]
    hits = DenseIndex(chunks, HashEmbedder()).search("sourdough starter", k=2)
    assert chunks[hits[0][0]].doc == "b.md"


def test_rrf_prefers_agreement():
    # doc 1 is ranked top by one run and second by the other -> should win
    fused = rrf([[(0, 9.0), (1, 8.0)], [(1, 9.0), (2, 8.0)]], k=3)
    assert fused[0][0] == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("\nall checks passed")
