"""rag-bench: measure whether your RAG retrieval is actually any good.

Data in, table out. Point it at docs/ + queries.jsonl, get a recall@k ablation
across retrieval configs. No framework, no plugin registry -- configs are data.

Runs with zero API keys: the default embedder is a deterministic hashed
bag-of-words, so `python eval.py` works on a fresh clone. Swap in a real
embedder for real numbers (see EMBEDDERS at the bottom).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# chunking
# --------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Chunk:
    id: str          # "handbook.md#3"
    doc: str         # "handbook.md"  <- ground truth is matched at this level
    text: str
    meta: dict = field(default_factory=dict)


def chunk_doc(doc: str, text: str, size: int = 900, overlap: int = 150) -> list[Chunk]:
    """Fixed-window chunking over characters, snapped to whitespace.

    Deliberately boring. Chunking strategy is a config knob, not a research
    project -- measure it instead of theorising about it.
    """
    if size <= overlap:
        raise ValueError("size must exceed overlap")
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:                                  # snap forward to whitespace
            nxt = text.find(" ", end)
            end = nxt if 0 <= nxt <= end + 80 else end
        body = text[start:end].strip()
        if body:
            out.append(Chunk(id=f"{doc}#{len(out)}", doc=doc, text=body))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return out


def load_corpus(docs_dir: Path, size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in sorted(docs_dir.rglob("*")):
        if p.suffix.lower() in {".md", ".txt"} and p.is_file():
            rel = p.relative_to(docs_dir).as_posix()
            chunks += chunk_doc(rel, p.read_text(encoding="utf-8"), size, overlap)
    return chunks


# --------------------------------------------------------------------------
# embedders
# --------------------------------------------------------------------------

class HashEmbedder:
    """Deterministic hashed bag-of-words. No network, no model, no keys.

    Not competitive with a real embedding model -- that is the point. It makes
    the harness runnable and testable offline so CI and a fresh clone both
    work. Real numbers need a real embedder.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def __call__(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok, c in Counter(tokenize(t)).items():
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "big")
                m[i, h % self.dim] += c
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.maximum(norms, 1e-9)


# --------------------------------------------------------------------------
# retrievers
# --------------------------------------------------------------------------

class DenseIndex:
    # ponytail: brute-force matmul. Fine to ~1e5 chunks; swap in FAISS/pgvector
    # only once you have measured that this is the bottleneck.
    def __init__(self, chunks: list[Chunk], embedder):
        self.chunks = chunks
        self.m = embedder([c.text for c in chunks])
        self.embedder = embedder

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q = self.embedder([query])[0]
        scores = self.m @ q
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx]


class BM25Index:
    """Okapi BM25. ~25 lines, so no dependency earns its place here."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=np.float32)
        self.avgdl = float(self.lens.mean()) if len(self.lens) else 0.0
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = tokenize(query)
        scores = np.zeros(len(self.docs), dtype=np.float32)
        for t in terms:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, d in enumerate(self.docs):
                f = d.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / max(self.avgdl, 1e-9))
                    scores[i] += idf * (f * (self.k1 + 1)) / denom
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]


def rrf(runs: list[list[tuple[int, float]]], k: int, c: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion. Rank-based, so no score normalisation to get wrong."""
    agg: Counter = Counter()
    for run in runs:
        for rank, (i, _) in enumerate(run):
            agg[i] += 1.0 / (c + rank + 1)
    return agg.most_common(k)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def recall_at_k(retrieved_docs: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    hit = {d for d in retrieved_docs[:k] if d in relevant}
    return len(hit) / len(relevant)


def precision_at_k(retrieved_docs: list[str], relevant: set[str], k: int) -> float:
    """Divides by how many docs were actually returned, not by k.

    After per-document dedup you often cannot return k distinct docs, so
    dividing by k silently punishes every config equally and hides real
    differences.
    """
    n = min(k, len(retrieved_docs))
    if n == 0:
        return 0.0          # retrieved nothing at all -- a failure, not undefined.
                            # BM25 legitimately returns [] when no query term matches,
                            # and nan here silently poisons the mean.
    return sum(1 for d in retrieved_docs[:n] if d in relevant) / n


def _norm(t: str) -> str:
    return " ".join(t.lower().split())


def answer_in_context(retrieved_texts: list[str], answer: str, k: int) -> float:
    """1.0 if the literal answer text survives inside any top-k chunk.

    Document-level labels cannot measure chunking -- a bigger chunk is simply
    more likely to belong to the right document. This checks the answer is
    actually *intact* in the retrieved text, so a chunk boundary that splits
    it counts as the failure it is (failure mode 1).

    Proxy, not truth: it misses answers the document paraphrases. For policy
    text with literal figures and names it holds up well.
    """
    if not answer:
        return float("nan")
    a = _norm(answer)
    return 1.0 if any(a in _norm(t) for t in retrieved_texts[:k]) else 0.0


def mrr(retrieved_docs: list[str], relevant: set[str]) -> float:
    for rank, d in enumerate(retrieved_docs, start=1):
        if d in relevant:
            return 1.0 / rank
    return 0.0


# --------------------------------------------------------------------------
# configs are DATA, not subclasses
# --------------------------------------------------------------------------

# Two families, each holding the other variable fixed. Change one thing at a
# time or you cannot attribute the difference to anything.
CONFIGS: dict[str, dict] = {
    # retrieval family -- chunking fixed at 900/150
    "dense-only":   {"retrieval": "dense",  "chunk": 900, "overlap": 150},
    "bm25-only":    {"retrieval": "bm25",   "chunk": 900, "overlap": 150},
    "hybrid-rrf":   {"retrieval": "hybrid", "chunk": 900, "overlap": 150},

    # chunking family -- retrieval fixed at hybrid
    "chunk-300":    {"retrieval": "hybrid", "chunk": 300,  "overlap": 60},
    "chunk-600":    {"retrieval": "hybrid", "chunk": 600,  "overlap": 120},
    "chunk-1200":   {"retrieval": "hybrid", "chunk": 1200, "overlap": 200},
    "chunk-2400":   {"retrieval": "hybrid", "chunk": 2400, "overlap": 300},

    # overlap sweep -- size fixed at 600, the mode-1 test
    "overlap-0":    {"retrieval": "hybrid", "chunk": 600, "overlap": 0},
    "overlap-300":  {"retrieval": "hybrid", "chunk": 600, "overlap": 300},
}

class SentenceTransformerEmbedder:
    """Real dense embeddings, local, no API key. ~90MB model download on first use."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit(
                "needs sentence-transformers:  pip install sentence-transformers\n"
                "(or run with --embedder hash for the offline default)")
        self.m = SentenceTransformer(model)

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.m.encode(texts, normalize_embeddings=True, show_progress_bar=False)


class OpenAIEmbedder:
    """OpenAI embeddings with a disk cache.

    The cache exists because you will run eval.py many times while tuning
    configs, and every run would otherwise re-embed the whole corpus and pay
    for it again. Keyed on model + exact text, so it is safe across runs.
    """

    def __init__(self, model: str = "text-embedding-3-small",
                 cache_path: str = ".embcache.json", batch: int = 256):
        try:
            from openai import OpenAI
        except ImportError:
            raise SystemExit("needs the openai package:  pip install openai")
        import os
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("set OPENAI_API_KEY in your environment first")
        self.client = OpenAI()
        self.model, self.batch = model, batch
        # ponytail: whole cache held in memory as one JSON file. Fine for
        # thousands of chunks; move to sqlite if it stops fitting.
        self.path = Path(cache_path)
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.sent = self.hits = self.chars = 0

    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self.model}::{text}".encode()).hexdigest()

    def __call__(self, texts: list[str]) -> np.ndarray:
        todo = []
        for t in texts:
            k = self._key(t)
            if k in self.cache:
                self.hits += 1
            elif k not in {self._key(x) for x in todo}:
                todo.append(t)
        for i in range(0, len(todo), self.batch):
            part = todo[i:i + self.batch]
            resp = self.client.embeddings.create(model=self.model, input=part)
            for text, item in zip(part, resp.data):
                self.cache[self._key(text)] = item.embedding
            self.sent += len(part)
            self.chars += sum(len(x) for x in part)
        if todo:
            self.path.write_text(json.dumps(self.cache))
        m = np.array([self.cache[self._key(t)] for t in texts], dtype=np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.maximum(norms, 1e-9)

    def usage(self) -> str:
        est = self.chars // 4          # rough: ~4 chars per token
        return (f"{self.model}: {self.sent} embedded, {self.hits} from cache, "
                f"~{est:,} tokens billed this run")


EMBEDDERS = {"hash": HashEmbedder, "minilm": SentenceTransformerEmbedder,
             "openai": OpenAIEmbedder}
# Add real ones here, e.g.:
#   EMBEDDERS["openai"] = lambda: OpenAIEmbedder("text-embedding-3-small")
# Any callable taking list[str] -> (n, d) L2-normalised array works.


_EMB_CACHE: dict = {}


def _shared_embedder(name: str):
    """One instance per process, so the disk cache and usage counters add up."""
    if name not in _EMB_CACHE:
        _EMB_CACHE[name] = EMBEDDERS[name]()
    return _EMB_CACHE[name]


def run_config(cfg: dict, docs_dir: Path, queries: list[dict], k: int,
               embedder_name: str = "hash") -> dict:
    chunks = load_corpus(docs_dir, cfg.get("chunk", 900), cfg.get("overlap", 150))
    if not chunks:
        raise SystemExit(f"no .md/.txt files found under {docs_dir}")
    mode = cfg.get("retrieval", "dense")
    embedder = _shared_embedder(embedder_name)
    dense = DenseIndex(chunks, embedder) if mode in {"dense", "hybrid"} else None
    bm25 = BM25Index(chunks) if mode in {"bm25", "hybrid"} else None

    per_query = []
    rec = prec = rr = ains = 0.0
    n_ans = n_scored = 0
    for q in queries:
        if mode == "dense":
            hits = dense.search(q["query"], k)
        elif mode == "bm25":
            hits = bm25.search(q["query"], k)
        else:
            hits = rrf([dense.search(q["query"], k * 2), bm25.search(q["query"], k * 2)], k)
        texts = [chunks[i].text for i, _ in hits]
        docs = [chunks[i].doc for i, _ in hits]
        seen, ordered = set(), []
        for d in docs:                       # dedupe, keep best rank per doc
            if d not in seen:
                seen.add(d)
                ordered.append(d)
        relevant = set(q["relevant_ids"])
        r, p, m = (recall_at_k(ordered, relevant, k),
                   precision_at_k(ordered, relevant, k),
                   mrr(ordered, relevant))
        if r == r:                  # negatives have no relevant docs -> nan.
            rec += r                # Skip them instead of letting nan poison
            prec += p               # the mean of the answerable queries.
            rr += m
            n_scored += 1
        ans = answer_in_context(texts, q.get("answer", ""), k)
        ains += 0.0 if ans != ans else ans          # nan-safe accumulate
        n_ans += 0 if ans != ans else 1
        per_query.append({"query": q["query"], "type": q.get("type", "untyped"),
                          "recall": r, "mrr": m, "hit": m > 0, "top": ordered[:k],
                          "answer_found": ans,
                          "top_score": float(hits[0][1]) if hits else 0.0})
    n = max(n_scored, 1)
    return {"n_chunks": len(chunks), f"recall@{k}": rec / n,
            f"precision@{k}": prec / n, "MRR": rr / n,
            f"answer@{k}": (ains / n_ans) if n_ans else float("nan"),
            "per_query": per_query}


def refusal_separation(per_query: list[dict]) -> dict | None:
    """Can a score threshold tell answerable queries from unanswerable ones?

    Negative queries have no answer in the corpus, so the correct behaviour is
    to refuse. That is only possible if their top retrieval score sits below
    the answerable ones. If the two overlap, no threshold exists and the system
    cannot refuse -- it can only guess fluently.

    Scores are not comparable ACROSS configs (cosine, BM25 and RRF use
    different scales); only within one.
    """
    pos = [r["top_score"] for r in per_query if r["type"] != "negative"]
    neg = [r["top_score"] for r in per_query if r["type"] == "negative"]
    if not neg or not pos:
        return None
    best = (-1, 0.0)
    for th in sorted({*pos, *neg}):
        correct = sum(1 for s in pos if s >= th) + sum(1 for s in neg if s < th)
        if correct > best[0]:
            best = (correct, th)
    correct, th = best
    return {"threshold": th, "accuracy": correct / (len(pos) + len(neg)),
            "mean_answerable": sum(pos) / len(pos), "mean_negative": sum(neg) / len(neg),
            "false_answers": sum(1 for s in neg if s >= th),
            "false_refusals": sum(1 for s in pos if s < th),
            "n_pos": len(pos), "n_neg": len(neg)}


def by_type(per_query: list[dict], key: str = "recall") -> dict[str, float]:
    """Averages split by query type -- an overall mean hides where a config wins."""
    groups: dict[str, list[float]] = {}
    for r in per_query:
        v = r[key]
        if v == v:                       # skip nan (unlabelled)
            groups.setdefault(r["type"], []).append(v)
    return {t: sum(v) / len(v) for t, v in sorted(groups.items())}


def head_to_head(a: list[dict], b: list[dict]) -> dict:
    """Queries A got right that B missed, and vice versa. Averages hide trades."""
    a_only = [x["query"] for x, y in zip(a, b) if x["hit"] and not y["hit"]]
    b_only = [y["query"] for x, y in zip(a, b) if y["hit"] and not x["hit"]]
    return {"a_only": a_only, "b_only": b_only,
            "both": sum(1 for x, y in zip(a, b) if x["hit"] and y["hit"])}


def load_queries(path: Path) -> list[dict]:
    qs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for q in qs:
        if "query" not in q or "relevant_ids" not in q:
            raise SystemExit(f"bad row in {path}: needs 'query' and 'relevant_ids': {q}")
    return qs
