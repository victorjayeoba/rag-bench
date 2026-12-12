# Retrieval ablation

- **40** labelled queries · k=3 · embedder=`minilm` · 2026-12-12
- query types: `keyword` (14), `negative` (8), `paraphrase` (18)

## Overall

| config | chunks | answer@3 | recall@3 | MRR |
|---|---|---|---|---|
| dense-only | 10 | **1.000** | 1.000 | 0.911 |
| bm25-only | 10 | **0.750** | 0.750 | 0.667 |
| hybrid-rrf | 10 | **0.938** | 0.938 | 0.828 |
| chunk-300 | 22 | **0.875** | 0.906 | 0.844 |
| chunk-600 | 12 | **0.938** | 0.938 | 0.849 |
| chunk-1200 | 10 | **0.938** | 0.938 | 0.828 |
| chunk-2400 | 10 | **0.938** | 0.938 | 0.828 |
| overlap-0 | 12 | **0.969** | 0.969 | 0.865 |
| overlap-300 | 12 | **0.906** | 0.938 | 0.844 |

`answer@3` = the literal answer text survived intact inside a top-3 chunk.
Document-level recall cannot see chunking; this can.


## answer@3 by query type

| config | `keyword` | `negative` | `paraphrase` |
|---|---|---|---|
| dense-only | 1.000 | nan | 1.000 |
| bm25-only | 1.000 | nan | 0.556 |
| hybrid-rrf | 1.000 | nan | 0.889 |
| chunk-300 | 1.000 | nan | 0.778 |
| chunk-600 | 1.000 | nan | 0.889 |
| chunk-1200 | 1.000 | nan | 0.889 |
| chunk-2400 | 1.000 | nan | 0.889 |
| overlap-0 | 1.000 | nan | 0.944 |
| overlap-300 | 1.000 | nan | 0.833 |

## Head to head: `bm25-only` vs `hybrid-rrf`

- both found it: **24**/40
- only `bm25-only`: **0**
- only `hybrid-rrf`: **6**

**Only `hybrid-rrf` found these:**
- how long can a new mother stay away from work on full pay
- how long do I have to file for money back on a purchase
- how long until my job becomes permanent
- what do I need to bring to get into the building
- who helps me at night if the system goes down
- where do I report someone treating me badly at work


## Refusal — can it tell it does not know?

| config | mean score, answerable | mean score, negative | best threshold | accuracy | wrong answers | wrong refusals |
|---|---|---|---|---|---|---|
| dense-only | 0.439 | 0.328 | 0.273 | 85% | 5 | 1 |
| bm25-only | 5.368 | 2.135 | 2.534 | 90% | 2 | 2 |
| hybrid-rrf | 0.032 | 0.032 | 0.016 | 80% | 8 | 0 |
| chunk-300 | 0.031 | 0.030 | 0.031 | 82% | 3 | 4 |
| chunk-600 | 0.032 | 0.032 | 0.032 | 85% | 4 | 2 |
| chunk-1200 | 0.032 | 0.032 | 0.016 | 80% | 8 | 0 |
| chunk-2400 | 0.032 | 0.032 | 0.016 | 80% | 8 | 0 |
| overlap-0 | 0.032 | 0.032 | 0.032 | 82% | 3 | 4 |
| overlap-300 | 0.032 | 0.032 | 0.016 | 80% | 8 | 0 |

Scores are comparable only *within* a config. `wrong answers` = a question the
corpus cannot answer that scored high enough to answer anyway — the dangerous one.

