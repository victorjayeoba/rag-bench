# Architecture

Documents and hand-labelled queries go in. A graded ablation table comes out.
Nine configurations, four metrics, one markdown report.

---

## The pipeline

```mermaid
flowchart TD
    DOCS["data/docs/*.md<br/><i>the corpus</i>"]
    Q["data/queries.jsonl<br/><i>query · relevant_ids · type · <b>answer</b></i>"]

    subgraph LOOP ["run_config( ) — re-run end to end for each of 9 CONFIGS"]
        direction TB
        CHUNK["chunk_doc size, overlap<br/><i>fixed window, snapped to whitespace</i>"]
        DENSE["DenseIndex<br/><i>numpy matmul, brute force</i>"]
        BM25["BM25Index<br/><i>Okapi, 25 lines, no dependency</i>"]
        RET["retrieval mode<br/><i>dense │ bm25 │ hybrid RRF</i>"]
        HITS["top-k hits<br/><i>chunk index + score</i>"]

        CHUNK --> DENSE
        CHUNK --> BM25
        DENSE --> RET
        BM25 --> RET
        RET --> HITS
    end

    CFG["CONFIGS<br/><i>a dict, not subclasses</i>"]
    EMB["Embedder<br/><i>hash │ openai │ minilm</i>"]
    CACHE[(".embcache.json<br/><i>keyed: model + text</i>")]

    DOCS --> CHUNK
    Q -.labels.-> METRIC_A
    Q -.labels.-> METRIC_B
    CFG --> LOOP
    EMB --> DENSE
    EMB <--> CACHE

    HITS --> NAMES["document names, deduped"]
    HITS --> TEXTS["raw chunk texts"]

    NAMES --> METRIC_A["recall@k · precision@k · MRR<br/><i>did the right document come back?</i>"]
    TEXTS --> METRIC_B["answer@k<br/><i>did the answer survive intact?</i>"]

    METRIC_A --> AGG
    METRIC_B --> AGG

    AGG["aggregation<br/>overall · by_type · head_to_head<br/><b>saturation guard</b>"]
    AGG --> OUT["results/ablation.md<br/><i>committed, dated, diffable</i>"]

    classDef labelled fill:#fdf1dd,stroke:#a35b00,color:#1b1f2a
    classDef stage fill:#e3eaff,stroke:#1f4fd8,color:#1b1f2a
    classDef computed fill:#ddf0ef,stroke:#0b6b6b,color:#1b1f2a
    classDef out fill:#ffffff,stroke:#1b1f2a,color:#1b1f2a

    class DOCS,Q labelled
    class CHUNK,DENSE,BM25,RET,AGG stage
    class NAMES,TEXTS,METRIC_A,METRIC_B computed
    class OUT,HITS,CFG,EMB,CACHE out
```

**The split after retrieval is the whole design.** Retrieval emits two things, not
one: the deduplicated **document names**, and the **raw chunk texts**.

Document names can answer *"did we find the right file"*. Only the chunk texts can
answer *"did the answer survive the chunking"*. That is why `answer@k` exists, and
why document recall alone cannot grade a chunking experiment.

---

## Why `answer@k` and `recall@k` disagree

Same document, same retrieval, two chunking configs:

```
overlap-0     chunk 600 / overlap 0
                                          ┊ boundary
  ┌─────────────── chunk 0 ───────────────┊──────── chunk 1 ────────┐
  │                    ╔══════════════════╪═══════╗                 │
  │  ... annual leave  ║ "20 working days ┊ of paid annual leave" ║ │
  │                    ╚══════════════════╪═══════╝                 │
  └───────────────────────────────────────┊─────────────────────────┘
                                          ┊
  recall@3    1.0   the right document came back
  answer@3    0.0   the phrase no longer exists in any single chunk


overlap-300   chunk 600 / overlap 300

  ┌──────────────────── chunk 0 ─────────────────────┐
  │              ╔════════════════════════════════╗  │
  │ ... annual   ║ "20 working days of paid       ║  │
  │   leave      ║   annual leave"                ║  │   ← intact
  │              ╚════════════════════════════════╝  │
  └──────────────────────────────────────────────────┘
            ┌──────────── chunk 1 ─────────────────────┐
            │  (starts 300 chars back, overlapping)    │
            └──────────────────────────────────────────┘

  recall@3    1.0
  answer@3    1.0   measured gain over overlap-0: +3.1 pts on 32 queries
```

Both configs retrieve the correct document, so **document recall scores them
identically**. Only answer containment registers that one of them destroyed the
answer. The gap between the two metrics is the boundary loss — failure mode 1,
finally visible as a number.

---

## Metrics

| metric          | reads                 | answers                                                               |
| --------------- | --------------------- | --------------------------------------------------------------------- |
| `recall@k`    | document names        | what share of relevant documents reached the top k                    |
| `precision@k` | document names        | what share of what we returned was relevant                           |
| `MRR`         | document names        | how high up the first relevant document landed                        |
| `answer@k`    | **chunk texts** | **did the literal answer text survive intact in a top-k chunk** |

`precision@k` divides by *what was actually returned*, not by `k` — after per-document
dedup you often cannot return `k` distinct documents, and dividing by `k` punishes
every config equally and hides real differences. Returning nothing scores `0.0`, not
`nan`: BM25 legitimately returns nothing when no query term matches, and that is a
failure, not an undefined value.

---

## Config families

Each family holds the other variables fixed. Change one thing at a time or you cannot
attribute the difference to anything.

| family     | varies                                  | fixed                            |
| ---------- | --------------------------------------- | -------------------------------- |
| retrieval  | `dense` · `bm25` · `hybrid-rrf` | chunking at 900/150              |
| chunk size | 300 · 600 · 1200 · 2400              | retrieval at hybrid              |
| overlap    | 0 · 300                                | size at 600, retrieval at hybrid |

---

## Decisions worth defending

**Configs are data, not subclasses.** The interface is your documents and your labels,
so there are no extension points to guess wrong.

**No vector database.** Brute-force numpy is instant to roughly 100k chunks. FAISS or
pgvector once it is *measured* as the bottleneck, not before.

**BM25 hand-rolled in 25 lines.** No dependency earns its place for that.

**RRF for fusion, not score normalisation.** Rank-based fusion has no scale to get wrong.

**Paraphrase queries.** The first query set reused document wording, so BM25 was
guaranteed to win and the hybrid question could not be asked at all. The suite is now
14 `keyword` and 18 `paraphrase`, where paraphrases deliberately avoid document
vocabulary — *"how many characters must my passphrase be"* against a document that
says *password*.

**Results split by query type.** Every config scores 1.000 on keyword queries. An
overall mean would report that half as a win rather than as a saturated test.

**Embeddings cached to disk.** Tuning configs means many reruns; without the cache
each one re-embeds the corpus and bills again.

**Saturation guard.** The first run of this repo scored 1.000 on every config with 4
documents at k=5 — retrieving 5 chunks from 4 documents is not a test. A flat column
is not a good result, it is no result, so the harness now refuses to present one
quietly.

---

## Known limits

**The sample corpus is too short to stress chunking.** At `chunk=1200` and
`chunk=2400` you get 10 chunks from 10 documents — one each, nothing is split at all.
Only `chunk-300` (22 chunks) and `chunk-600` (12) genuinely exercise chunking. Do not
tune chunking on this corpus; swap in real documents first.

**The default embedder is deliberately weak.** `hash` is a deterministic hashed
bag-of-words so the repo runs offline with no key. The dense leg is handicapped and
hybrid inherits that handicap. Re-run with `--embedder openai` before drawing any
conclusion about dense vs sparse vs hybrid.

**`answer@k` is a proxy.** It misses answers the document paraphrases. For policy text
with literal figures and names it holds up well.
