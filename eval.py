#!/usr/bin/env python
"""Run every config against the labelled queries and print the ablation table."""
import argparse
import datetime as dt
from pathlib import Path

from ragbench import CONFIGS, load_queries, run_config

ap = argparse.ArgumentParser()
ap.add_argument("--docs", type=Path, default=Path("data/docs"))
ap.add_argument("--queries", type=Path, default=Path("data/queries.jsonl"))
ap.add_argument("-k", type=int, default=3)
ap.add_argument("--embedder", default="hash")
ap.add_argument("--out", type=Path, default=Path("results/ablation.md"))
a = ap.parse_args()

queries = load_queries(a.queries)
rows = {name: run_config(cfg, a.docs, queries, a.k, a.embedder) for name, cfg in CONFIGS.items()}

cols = [f"recall@{a.k}", f"precision@{a.k}", "MRR"]
base = rows.get("baseline-dense", {})
lines = [
    f"# Retrieval ablation",
    "",
    f"- queries: **{len(queries)}** · k={a.k} · embedder=`{a.embedder}` · {dt.date.today()}",
    "",
    "| config | " + " | ".join(cols) + " | vs baseline |",
    "|---|" + "---|" * (len(cols) + 1),
]
for name, r in rows.items():
    delta = ""
    if base and name != "baseline-dense":
        d = (r[cols[0]] - base[cols[0]]) * 100
        delta = f"{d:+.1f} pts"
    lines.append(f"| {name} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + f" | {delta} |")

table = "\n".join(lines) + "\n"
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(table, encoding="utf-8")
print(table)
print(f"wrote {a.out}")
