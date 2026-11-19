# Layers

Seven layers. Take them one at a time.

**Don't follow the arrows.** Study order is **L5 → L4 → L2 → L3 → L1 → L6 → L0**.

Start at scoring. It's pure functions you can call in a REPL with made-up input,
it needs nothing else loaded, and it's where your labels meet the code. Once you
know exactly what `answer@k` measures, every layer above it has an obvious
purpose. Start at ingestion instead and you grind through PDF plumbing before
knowing what any of it is *for*.

Each layer has a **Break it** exercise. Do it. If the test catches you, you
understood the layer. If it doesn't, the test was weak — which is also worth
knowing.

---

## L5 · Scoring — start here

`recall_at_k` `:159` · `precision_at_k` `:166` · `answer_in_context` `:185` · `mrr` `:202`

Ranked results plus your labels, in. Numbers out. Pure functions, no
dependencies, no state.

**The idea:** this layer defines what "correct" means. Everything else in the
repo exists to feed it.

`recall@k` and `mrr` read **document names** — did the right file come back.
`answer@k` reads **raw chunk text** — did the answer survive intact. That split
is the whole design, because document-level labels cannot measure chunking: a
bigger chunk is simply more likely to belong to the right document.

```python
from ragbench import recall_at_k, precision_at_k, mrr, answer_in_context
r = ["a.md", "b.md", "c.md"]
recall_at_k(r, {"b.md"}, 5)        # 1.0
recall_at_k(r, {"b.md"}, 1)        # 0.0  — b is at rank 2
mrr(r, {"b.md"})                   # 0.5
answer_in_context(["20 working days of paid annual leave"],
                  "20 working days", 3)   # 1.0
answer_in_context(["20 working days of paid"], "20 working days of paid annual leave", 3)   # 0.0
```

That last pair **is** failure mode 1. Same document, answer cut by a boundary.

**Break it:** in `recall_at_k` change `retrieved_docs[:k]` to `retrieved_docs`.
Run `python test_ragbench.py`. Which assertion fires, and why that one?

---

## L4 · Retrieval — the heart

`DenseIndex` `:102` · `BM25Index` `:116` · `rrf` `:146`

A query string in. A ranked list of `(chunk index, score)` out.

**The idea:** two completely different ways to decide "similar", and a third
that fuses them.

- **BM25** is counting. Term frequency, rarity (`idf`), length normalisation.
  Pure arithmetic, nothing learned, invented in 1994.
- **Dense** is angles. Text becomes a vector, compare by cosine. One matmul.
- **RRF** fuses by *rank*: `1.0 / (60 + rank)`. No scores, so no scales to
  normalise.

**The thing that cost us something:** RRF discarding magnitude is exactly why
every hybrid config scored ~0.032 on answerable *and* unanswerable queries alike
and could not refuse. BM25 kept its magnitude and was the only config that
could. A robustness choice that silently removed a safety capability.

```python
from ragbench import BM25Index, Chunk
cs = [Chunk('a#0','a.md','the capital of france is paris'),
      Chunk('b#0','b.md','bananas grow in warm climates'),
      Chunk('c#0','c.md','paris hilton released an album')]
ix = BM25Index(cs)
ix.idf['paris']     # low  — appears in 2 of 3 chunks
ix.idf['the']       # low  — common
ix.idf['france']    # high — appears once
ix.search('capital of france', k=3)
```

Rare words carry the signal. That one fact is most of BM25.

**Break it:** set `b = 0.0` in `BM25Index.__init__` — that disables length
normalisation. Re-run `python eval.py`. Do long chunks start winning?

---

## L2 · Chunking

`chunk_doc` `:41` · `Chunk` `:35`

A document's text in. Overlapping windows out.

**The idea:** fixed-size windows over **characters** — not tokens, not sentences,
not semantics. Deliberately boring, because chunking is a config knob to measure,
not a research project. `size` snaps forward to the next space so words aren't cut.
`overlap` exists so a phrase landing on a boundary still survives whole in the
neighbouring chunk.

Roughly 4 characters per token, so `size=900` is about 225 tokens.

```python
from ragbench import chunk_doc
cs = chunk_doc("x.md", "word " * 400, size=100, overlap=0)
len(cs)
[c.text[:40] for c in cs[:3]]
```

**Break it:** set `overlap=0` and look at where the seams land. Then compare
`overlap-0` against `overlap-300` in `results/ablation.md` — measured gain was
**+3.1 points** of `answer@3`.

**Known limit:** the sample corpus is too short to stress this. At `chunk=1200`
you get 10 chunks from 10 documents — one each, nothing split, so that config
tests nothing. Use the CBN corpus for chunking work.

---

## L3 · Embedding

`HashEmbedder` `:77` · `OpenAIEmbedder` `:232` · `EMBEDDERS` `:287` · `_shared_embedder` `:292`

A list of strings in. An `(n, dim)` L2-normalised array out.

**The idea:** this is the **only** place in the whole repo where a model could
live — and the default replaces it with hashing. `HashEmbedder` drops words into
256 buckets and counts them. No network, no download, no key. That's why a fresh
clone runs.

It is deliberately weak, which handicaps the dense leg and therefore handicaps
hybrid too. Never draw a dense-vs-sparse conclusion from `hash`.

`OpenAIEmbedder` caches to `.embcache.json`, keyed on model plus exact text,
because tuning configs means many reruns and each would otherwise re-embed and
re-bill the whole corpus.

```python
from ragbench import HashEmbedder
e = HashEmbedder()
v = e(["sourdough bread starter", "sourdough starter recipe", "neural networks"])
v[0] @ v[1]     # similar
v[0] @ v[2]     # not
```

Any callable `list[str] -> (n, d)` works. That's the entire interface.

**Break it:** set `dim=8`. Everything collides into eight buckets. Watch
`answer@3` fall.

---

## L1 · Ingestion

`ingest.py` · `load_corpus` `:64`

PDFs in. `.txt` files out, one folder per extractor.

**The idea:** extraction quality sits **upstream of everything** and nothing
downstream can recover from it. No chunking strategy, no embedding model, no
reranker repairs a mangled parse.

Measured on 8 CBN PDFs, 350 pages:

| extractor | time | chars |
|---|---|---|
| pymupdf | 1.6s | 589,340 |
| pypdf | 23.4s | 588,735 |
| pdfplumber | 73.2s | 592,694 |

Char counts differ by **under 0.7%**, so volume is not the differentiator —
**structure** is. pdfplumber re-emits table rows as pipe-delimited lines:

```
pypdf / pymupdf:   (b) N500,000 – Tier 1
pdfplumber:        A minimum penalty on the OFI as follows : (a) N1 million – BDCs
                   (b) N500,000 – Tier 1 Unit MFBs (c) N300,000 – Tier 2 Unit MFBs
```

The fast extractors produce **orphaned cells**. `N500,000 – Tier 1` — Tier 1
*what*? These are penalties, not transaction limits, and a system retrieving that
fragment will present one as the other, fluently, with a citation attached. Bad
extraction doesn't only lose information; it manufactures plausible fragments
that invite confident wrong answers.

**Break it:** `python eval.py --docs data/docs-pymupdf` vs `--docs
data/docs-pdfplumber`, same queries. (Needs CBN-labelled queries first — the
current ones are about the sample policy corpus.)

---

## L6 · Aggregation

`by_type` `:369` · `head_to_head` `:379` · `refusal_separation` `:342` · saturation guard `eval.py:70`

Per-query results in. The report out.

**The idea:** an overall mean hides the mechanism, so every number is also split.

- **`by_type`** — every config scores a perfect 1.000 on `keyword` queries. That
  half of the suite is saturated and measures nothing; all the signal is in
  `paraphrase`. A single mean would have reported difficulty as quality.
- **`head_to_head`** — names the queries one config found and the other missed.
  Averages hide trades.
- **`refusal_separation`** — sweeps a threshold over the top score and reports
  **wrong answers** against **wrong refusals**. Negatives must score lower than
  answerables or no threshold exists.
- **Saturation guard** — if every config ties, say so. A flat column is not a
  good result, it is no result.

**Break it:** delete the 18 paraphrase queries from `data/queries.jsonl` and
re-run. Every config hits 1.000, the guard fires, and the suite tells you it has
stopped measuring anything.

---

## L0 · Entry — read last

`eval.py`

85 lines, and only two do work: `:23` loads the labels, `:24` runs all 9 configs.
Everything else formats a markdown table. You could rewrite this file from
scratch in twenty minutes.

---

## L7 · Generation — does not exist

No LLM. No prompt. No answer text. Nothing in this repo generates prose.

**Deliberate.** Retrieval is the ceiling on the whole system: if the right chunk
never reaches the context window, no model and no prompt recovers it. Measure the
ceiling first.

This is the layer to build **after** the numbers are real — and it brings its own
evaluation problem, because scoring generated text needs an LLM judge, and judges
lie (position bias, verbosity bias, self-preference). That's why retrieval evals
are cheap and trustworthy while generation evals are expensive and noisy.

---

## Where the intelligence actually is

Walk L1 through L6 and notice there is nowhere a model could hide. Counting,
arithmetic, sorting.

The intelligence is in `data/queries.jsonl` — the `relevant_ids` and `answer`
spans **you** wrote by hand. The ground truth is human-supplied, which is why
the whole thing runs with zero models, and why those labels are the most
valuable thing in the repo.

Labelling is the bottleneck and the moat. The code is 653 lines and took an
afternoon. The labels are judgement.
