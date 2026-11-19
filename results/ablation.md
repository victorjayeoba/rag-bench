# Retrieval ablation

- **32** labelled queries · k=3 · embedder=`hash` · 2026-11-19
- query types: `keyword` (14), `paraphrase` (18)

## Overall

| config | chunks | answer@3 | recall@3 | MRR |
|---|---|---|---|---|
| dense-only | 10 | **0.688** | 0.688 | 0.578 |
| bm25-only | 10 | **0.750** | 0.750 | 0.667 |
| hybrid-rrf | 10 | **0.688** | 0.688 | 0.599 |
| chunk-300 | 22 | **0.625** | 0.688 | 0.615 |
| chunk-600 | 12 | **0.719** | 0.750 | 0.656 |
| chunk-1200 | 10 | **0.688** | 0.688 | 0.599 |
| chunk-2400 | 10 | **0.688** | 0.688 | 0.599 |
| overlap-0 | 12 | **0.719** | 0.719 | 0.630 |
| overlap-300 | 12 | **0.750** | 0.750 | 0.630 |

`answer@3` = the literal answer text survived intact inside a top-3 chunk.
Document-level recall cannot see chunking; this can.


## answer@3 by query type

| config | `keyword` | `paraphrase` |
|---|---|---|
| dense-only | 1.000 | 0.444 |
| bm25-only | 1.000 | 0.556 |
| hybrid-rrf | 1.000 | 0.444 |
| chunk-300 | 1.000 | 0.333 |
| chunk-600 | 1.000 | 0.500 |
| chunk-1200 | 1.000 | 0.444 |
| chunk-2400 | 1.000 | 0.444 |
| overlap-0 | 1.000 | 0.500 |
| overlap-300 | 1.000 | 0.556 |

## Head to head: `bm25-only` vs `hybrid-rrf`

- both found it: **22**/32
- only `bm25-only`: **2**
- only `hybrid-rrf`: **0**

**Only `bm25-only` found these:**
- how much time off work do I get each year
- what do I do about a dodgy looking message

