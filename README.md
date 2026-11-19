# rag-bench

**Measure whether your RAG retrieval is actually any good.** Point it at your docs
and ~20 labelled queries, get a retrieval ablation table. No framework, no plugin
registry — configs are data.

Built because retrieval recall is the **ceiling on your whole system**: if the right
chunk never reaches the context window, no model and no prompt can recover it. Most
RAG work tunes prompts against a retrieval ceiling nobody measured.

## Results on the sample corpus

10 policy documents, **32 hand-labelled queries** — 14 `keyword` (reusing document
vocabulary) and 18 `paraphrase` (deliberately avoiding it) — k=3, weak `hash`
embedder:

| config | overall recall@3 | `keyword` | `paraphrase` | MRR |
|---|---|---|---|---|
| baseline-dense | 0.688 | 1.000 | 0.444 | 0.578 |
| **bm25-only** | **0.750** | 1.000 | **0.556** | **0.667** |
| hybrid-rrf | 0.688 | 1.000 | 0.444 | 0.599 |
| small-chunks (400/80) | 0.750 | 1.000 | 0.556 | 0.656 |
| large-chunks (1600/200) | 0.688 | 1.000 | 0.444 | 0.599 |

**The per-type split is the whole point.** Every config scores a perfect 1.000 on
keyword queries — that half of the suite is saturated and measures nothing. All the
signal is in the paraphrase column, where scores sit at 0.44–0.56.

An overall average would have hidden that completely. If you only ever report one
mean, you cannot tell a retriever that is good from one that is being handed easy
questions.

The first version of this query set made exactly that mistake: every query reused
document vocabulary, so BM25 was guaranteed to win and the "hybrid always wins"
question could not be tested at all. Labelling paraphrase queries that deliberately
*avoid* document wording is what made the benchmark able to answer anything.

> **Read this honestly.** These numbers use `HashEmbedder` — a deterministic hashed
> bag-of-words, chosen so the repo runs with no API key and no model download. It is
> deliberately weak, so the dense leg is handicapped and hybrid inherits that
> handicap. **This table measures the harness, not the state of the art.** Re-run with
> `--embedder openai` or `--embedder minilm` before drawing any conclusion about dense
> vs sparse vs hybrid on your own stack.

That caveat is the point of the tool: you cannot know which retrieval setup wins on
*your* documents by reading blog posts. You measure it.

**[ARCHITECTURE.md](ARCHITECTURE.md)** — how it fits together, and why `answer@k`
exists alongside `recall@k`.

## Quickstart

```bash
pip install -r requirements.txt
python test_ragbench.py     # 5 checks, no pytest needed
python eval.py              # writes results/ablation.md
```

Runs on a fresh clone with no keys and no network.

## Use it on your own docs

1. Drop `.md` or `.txt` files into `data/docs/`.
2. Label ~20 real queries in `data/queries.jsonl`:

```json
{"query": "how many days of annual leave do I get", "relevant_ids": ["leave-policy.md"]}
```

`relevant_ids` are **document** names, not chunk ids — labelling at document level is
far faster for a human, and the harness credits a hit when any retrieved chunk belongs
to a relevant document. Labelling is the bottleneck, so this is where to be lazy.

3. `python eval.py -k 3`

**Label before you build.** Tune the pipeline first and you will unconsciously tune it
to the handful of examples you happen to remember.

## Watch for a saturated benchmark

If every config scores identically, `eval.py` says so:

> **Saturated benchmark.** `recall@3` is 1.000 for every config, so this suite cannot
> tell them apart.

A flat column is not a good result, it is **no result**. The first version of this repo
scored 1.000 everywhere with 4 documents at k=5 — retrieving 5 chunks from 4 documents
is not a test. Lower `k`, add distractor documents, or label harder queries.

## Real embedders

The default `hash` embedder is deliberately weak so the repo runs offline. For
numbers you can act on, use a real one:

```bash
pip install openai
export OPENAI_API_KEY=...          # Windows: $env:OPENAI_API_KEY="..."
python eval.py --embedder openai
```

```bash
pip install sentence-transformers  # offline, no key, pulls torch (~2GB)
python eval.py --embedder minilm
```

**Embeddings are cached to `.embcache.json`**, keyed on model + exact text. You
will run this many times while tuning configs; without the cache every run
re-embeds the corpus and bills you again. Reruns are free and instant. The run
prints what it actually sent:

```
text-embedding-3-small: 48 embedded, 112 from cache, ~9,400 tokens billed this run
```

Any callable `list[str] -> (n, d)` L2-normalised array works, so adding a
provider is one line in `EMBEDDERS`.

## Adding a config

Configs are a dict. No subclass, no registry, no entry point:

```python
CONFIGS["tiny-chunks"] = {"retrieval": "hybrid", "chunk": 200, "overlap": 40}
```

## Design notes

- **Configs are data, not subclasses.** The interface is your documents and your
  labels, so there is nothing to guess about extension points.
- **One module.** `ragbench.py` is the whole library. Split it when it stops fitting
  in your head, not before.
- **No vector database.** Brute-force numpy matmul is instant to ~100k chunks. FAISS
  or pgvector when you have *measured* that this is the bottleneck.
- **BM25 is 25 lines**, so no dependency earns its place.
- **RRF for fusion**, not score normalisation — rank-based fusion has no scale to get
  wrong.
- **numpy is the only dependency.**

## Not included, on purpose

Answer-quality evals (needs an LLM judge, which needs its own validation against human
labels), a UI, async ingestion, a PyPI package. Retrieval is the ceiling — measure that
first.

## Licence

MIT
