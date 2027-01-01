# Retrieval ablation

- **62** labelled queries · k=3 · embedder=`minilm` · 2027-01-01
- query types: `keyword` (12), `negative` (8), `paraphrase` (30), `replaced` (12)

## Overall

| config | chunks | answer@3 | recall@3 | MRR |
|---|---|---|---|---|
| dense-only | 782 | **0.630** | 0.843 | 0.802 |
| bm25-only | 782 | **0.426** | 0.917 | 0.846 |
| hybrid-rrf | 782 | **0.648** | 0.880 | 0.836 |
| chunk-300 | 2407 | **0.519** | 0.861 | 0.806 |
| chunk-600 | 1217 | **0.593** | 0.935 | 0.889 |
| chunk-1200 | 588 | **0.574** | 0.861 | 0.861 |
| chunk-2400 | 282 | **0.611** | 0.917 | 0.849 |
| overlap-0 | 975 | **0.574** | 0.907 | 0.858 |
| overlap-300 | 1928 | **0.630** | 0.898 | 0.855 |

`answer@3` = the literal answer text survived intact inside a top-3 chunk.
Document-level recall cannot see chunking; this can.


## answer@3 by query type

| config | `keyword` | `negative` | `paraphrase` | `replaced` |
|---|---|---|---|---|
| dense-only | 0.667 | nan | 0.533 | 0.833 |
| bm25-only | 0.833 | nan | 0.367 | 0.167 |
| hybrid-rrf | 0.750 | nan | 0.567 | 0.750 |
| chunk-300 | 0.750 | nan | 0.500 | 0.333 |
| chunk-600 | 0.833 | nan | 0.500 | 0.583 |
| chunk-1200 | 0.750 | nan | 0.500 | 0.583 |
| chunk-2400 | 0.833 | nan | 0.533 | 0.583 |
| overlap-0 | 0.833 | nan | 0.500 | 0.500 |
| overlap-300 | 0.750 | nan | 0.567 | 0.667 |

## Head to head: `bm25-only` vs `hybrid-rrf`

- both found it: **48**/62
- only `bm25-only`: **3**
- only `hybrid-rrf`: **2**

**Only `bm25-only` found these:**
- customer due diligence review period for high risk customers
- I want to shut down my wallet company, how early must I tell the regulator
- how often should a bank re-check someone it is not worried about

**Only `hybrid-rrf` found these:**
- where must a payment service bank keep most of the money people save with it
- a shop and a customer disagree about a card payment, how long to settle it


## Refusal — can it tell it does not know?

| config | mean score, answerable | mean score, negative | best threshold | accuracy | wrong answers | wrong refusals |
|---|---|---|---|---|---|---|
| dense-only | 0.521 | 0.412 | 0.330 | 89% | 7 | 0 |
| bm25-only | 15.006 | 11.574 | 9.116 | 90% | 6 | 0 |
| hybrid-rrf | 0.028 | 0.028 | 0.016 | 87% | 8 | 0 |
| chunk-300 | 0.025 | 0.026 | 0.016 | 87% | 8 | 0 |
| chunk-600 | 0.028 | 0.028 | 0.016 | 87% | 8 | 0 |
| chunk-1200 | 0.029 | 0.030 | 0.016 | 87% | 8 | 0 |
| chunk-2400 | 0.027 | 0.024 | 0.016 | 87% | 8 | 0 |
| overlap-0 | 0.027 | 0.032 | 0.016 | 87% | 8 | 0 |
| overlap-300 | 0.027 | 0.026 | 0.016 | 87% | 8 | 0 |

Scores are comparable only *within* a config. `wrong answers` = a question the
corpus cannot answer that scored high enough to answer anyway — the dangerous one.

