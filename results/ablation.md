# Retrieval ablation

- **32** labelled queries · k=3 · embedder=`hash` · 2026-11-19
- query types: `keyword` (14), `paraphrase` (18)

## Overall

| config | recall@3 | precision@3 | MRR |
|---|---|---|---|
| baseline-dense | 0.688 | 0.229 | 0.578 |
| bm25-only | 0.750 | 0.313 | 0.667 |
| hybrid-rrf | 0.688 | 0.229 | 0.599 |
| small-chunks | 0.750 | 0.297 | 0.656 |
| large-chunks | 0.688 | 0.229 | 0.599 |

## recall@3 by query type

| config | `keyword` | `paraphrase` |
|---|---|---|
| baseline-dense | 1.000 | 0.444 |
| bm25-only | 1.000 | 0.556 |
| hybrid-rrf | 1.000 | 0.444 |
| small-chunks | 1.000 | 0.556 |
| large-chunks | 1.000 | 0.444 |

## Head to head: `bm25-only` vs `hybrid-rrf`

- both found it: **22**/32
- only `bm25-only`: **2**
- only `hybrid-rrf`: **0**

**Only `bm25-only` found these:**
- how much time off work do I get each year
- what do I do about a dodgy looking message

