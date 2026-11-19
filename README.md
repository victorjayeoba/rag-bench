# rag-bench

**Measure whether your RAG retrieval is actually any good.** Point it at your docs
and ~20 labelled queries, get a retrieval ablation table. No framework, no plugin
registry — configs are data.

Built because retrieval recall is the **ceiling on your whole system**: if the right
chunk never reaches the context window, no model and no prompt can recover it. Most
RAG work tunes prompts against a retrieval ceiling nobody measured.

## Results on the sample corpus

10 policy documents, 16 hand-labelled queries, k=3:

| config | recall@3 | precision@3 | MRR | vs baseline |
|---|---|---|---|---|
| baseline-dense | 0.875 | 0.312 | 0.635 | — |
| **bm25-only** | **1.000** | **0.417** | **0.969** | **+12.5 pts** |
| hybrid-rrf | 0.875 | 0.312 | 0.750 | +0.0 pts |
| small-chunks (400/80) | 0.875 | 0.365 | 0.781 | +0.0 pts |
| large-chunks (1600/200) | 0.875 | 0.312 | 0.750 | +0.0 pts |

Two things worth noticing:

1. **BM25 wins outright**, and by a wide margin on MRR. These are short, keyword-ish
   questions over a small corpus where the answer usually shares vocabulary with the
   query. Dense retrieval has no advantage to exploit here.
2. **Hybrid fusion made things worse than BM25 alone.** Blending a strong retriever
   with a weak one drags the strong one down. "Hybrid is better" is not a law.

> **Read result 1 honestly.** The default embedder is `HashEmbedder` — a deterministic
> hashed bag-of-words, chosen so the repo runs with no API key and no model download.
> It is deliberately weak. A real embedding model would very likely close most of that
> gap. **This table measures the harness, not the state of the art.** Swap in a real
> embedder before drawing conclusions about your own stack.

That caveat is the point of the tool: you cannot know which retrieval setup wins on
*your* documents by reading blog posts. You measure it.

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

## Adding a real embedder

Any callable `list[str] -> (n, d)` L2-normalised array works:

```python
# ragbench.py
EMBEDDERS["openai"] = lambda: OpenAIEmbedder("text-embedding-3-small")
```

```bash
python eval.py --embedder openai
```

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
