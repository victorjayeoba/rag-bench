#!/usr/bin/env python
"""Grade retrieval configs: overall, per query type, and head-to-head.

An overall average hides the mechanism. If dense wins paraphrases and BM25 wins
keyword queries, the mean tells you nothing about either.
"""
import argparse
import datetime as dt
from pathlib import Path

from ragbench import (CONFIGS, by_type, head_to_head, load_queries,
                      refusal_separation, run_config)

ap = argparse.ArgumentParser()
ap.add_argument("--docs", type=Path, default=Path("data/docs"))
ap.add_argument("--queries", type=Path, default=Path("data/queries.jsonl"))
ap.add_argument("-k", type=int, default=3)
ap.add_argument("--embedder", default="hash")
ap.add_argument("--out", type=Path, default=Path("results/ablation.md"))
ap.add_argument("--h2h", nargs=2, metavar=("A", "B"), default=["bm25-only", "hybrid-rrf"])
a = ap.parse_args()

queries = load_queries(a.queries)
rows = {n: run_config(c, a.docs, queries, a.k, a.embedder) for n, c in CONFIGS.items()}

rk, pk, ak = f"recall@{a.k}", f"precision@{a.k}", f"answer@{a.k}"
types = sorted({q.get("type", "untyped") for q in queries})
L = [f"# Retrieval ablation", "",
     f"- **{len(queries)}** labelled queries · k={a.k} · embedder=`{a.embedder}` · {dt.date.today()}",
     f"- query types: " + ", ".join(f"`{t}` ({sum(1 for q in queries if q.get('type','untyped')==t)})" for t in types),
     "", "## Overall", "",
     f"| config | chunks | {ak} | {rk} | MRR |", "|---|---|---|---|---|"]
for n, r in rows.items():
    L.append(f"| {n} | {r['n_chunks']} | **{r[ak]:.3f}** | {r[rk]:.3f} | {r['MRR']:.3f} |")
L += ["", f"`{ak}` = the literal answer text survived intact inside a top-{a.k} chunk.",
      "Document-level recall cannot see chunking; this can.", ""]

L += ["", f"## answer@{a.k} by query type", "",
      "| config | " + " | ".join(f"`{t}`" for t in types) + " |",
      "|---|" + "---|" * len(types)]
for n, r in rows.items():
    bt = by_type(r["per_query"], "answer_found")
    L.append(f"| {n} | " + " | ".join(f"{bt.get(t, float('nan')):.3f}" for t in types) + " |")

# where does each config uniquely win?
A, B = a.h2h
if A in rows and B in rows:
    h = head_to_head(rows[A]["per_query"], rows[B]["per_query"])
    L += ["", f"## Head to head: `{A}` vs `{B}`", "",
          f"- both found it: **{h['both']}**/{len(queries)}",
          f"- only `{A}`: **{len(h['a_only'])}**", f"- only `{B}`: **{len(h['b_only'])}**", ""]
    for lbl, qs in ((A, h["a_only"]), (B, h["b_only"])):
        if qs:
            L.append(f"**Only `{lbl}` found these:**")
            L += [f"- {q}" for q in qs] + [""]

# Can it refuse? Only answerable if negatives score lower than answerables.
if any(q.get("type") == "negative" for q in queries):
    L += ["", "## Refusal — can it tell it does not know?", "",
          "| config | mean score, answerable | mean score, negative | best threshold | accuracy | wrong answers | wrong refusals |",
          "|---|---|---|---|---|---|---|"]
    for n, r in rows.items():
        g = refusal_separation(r["per_query"])
        if g:
            L.append(f"| {n} | {g['mean_answerable']:.3f} | {g['mean_negative']:.3f} | "
                     f"{g['threshold']:.3f} | {g['accuracy']:.0%} | {g['false_answers']} | {g['false_refusals']} |")
    L += ["", "Scores are comparable only *within* a config. `wrong answers` = a question the",
          "corpus cannot answer that scored high enough to answer anyway — the dangerous one.", ""]

spread = max(r[rk] for r in rows.values()) - min(r[rk] for r in rows.values())
if spread < 1e-9:
    v = next(iter(rows.values()))[rk]
    L += ["", f"> **Saturated benchmark.** `{rk}` is {v:.3f} for every config, so this suite",
          "> cannot tell them apart. Lower `-k`, add distractor documents, or label harder",
          "> queries. A flat column is not a good result -- it is no result.", ""]

out = "\n".join(L) + "\n"
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(out, encoding="utf-8")
print(out)
print(f"wrote {a.out}")

from ragbench import _EMB_CACHE
emb = _EMB_CACHE.get(a.embedder)
if emb is not None and hasattr(emb, "usage"):
    print(emb.usage())
