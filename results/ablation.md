# Retrieval ablation

- queries: **16** · k=3 · embedder=`hash` · 2026-11-19

| config | recall@3 | precision@3 | MRR | vs baseline |
|---|---|---|---|---|
| baseline-dense | 0.875 | 0.312 | 0.635 |  |
| bm25-only | 1.000 | 0.417 | 0.969 | +12.5 pts |
| hybrid-rrf | 0.875 | 0.312 | 0.750 | +0.0 pts |
| small-chunks | 0.875 | 0.365 | 0.781 | +0.0 pts |
| large-chunks | 0.875 | 0.312 | 0.750 | +0.0 pts |
