#!/usr/bin/env python
"""Extract PDFs to text with several extractors, so you can MEASURE which one wins.

The usual advice ("pymupdf is fastest", "unstructured is best for tables") is
stated everywhere and benchmarked nowhere. This writes one corpus per extractor;
point eval.py at each and compare answer@k on the same labelled queries.

    pip install pypdf pymupdf pdfplumber
    python ingest.py --pdfs raw-pdfs/ --out data/
    python eval.py --docs data/docs-pypdf     --embedder openai
    python eval.py --docs data/docs-pymupdf   --embedder openai
    python eval.py --docs data/docs-pdfplumber --embedder openai

pdfplumber stands in for UnstructuredPDFLoader: same job (layout and tables),
a fraction of the install.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def x_pypdf(path: Path) -> list[str]:
    from pypdf import PdfReader
    return [(p.extract_text() or "") for p in PdfReader(str(path)).pages]


def x_pymupdf(path: Path) -> list[str]:
    import pymupdf
    with pymupdf.open(str(path)) as doc:
        return [p.get_text() for p in doc]


def x_pdfplumber(path: Path) -> list[str]:
    import pdfplumber
    out = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            parts = [page.extract_text() or ""]
            # Tables are usually where the answer actually lives, and plain text
            # extraction flattens them into unreadable word soup. Re-emit each
            # table as pipe-delimited rows so cells stay on one line.
            for tbl in page.extract_tables() or []:
                for row in tbl:
                    cells = [(c or "").replace("\n", " ").strip() for c in row]
                    if any(cells):
                        parts.append(" | ".join(cells))
            out.append("\n".join(parts))
    return out


EXTRACTORS = {"pypdf": x_pypdf, "pymupdf": x_pymupdf, "pdfplumber": x_pdfplumber}

ap = argparse.ArgumentParser()
ap.add_argument("--pdfs", type=Path, required=True, help="folder of source PDFs")
ap.add_argument("--out", type=Path, default=Path("data"))
ap.add_argument("--extractors", default="pypdf,pymupdf,pdfplumber")
a = ap.parse_args()

pdfs = sorted(p for p in a.pdfs.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
if not pdfs:
    raise SystemExit(f"no PDFs under {a.pdfs}")
print(f"{len(pdfs)} PDFs\n")

report = []
for name in [e.strip() for e in a.extractors.split(",") if e.strip()]:
    fn = EXTRACTORS.get(name)
    if fn is None:
        print(f"{name}: unknown, skipped")
        continue
    dest = a.out / f"docs-{name}"
    dest.mkdir(parents=True, exist_ok=True)
    chars = pages = ok = 0
    empty = []
    t0 = time.perf_counter()
    for pdf in pdfs:
        try:
            page_texts = fn(pdf)
        except ImportError as e:
            print(f"{name}: not installed ({e.name}) -- pip install {e.name}")
            dest.rmdir() if not any(dest.iterdir()) else None
            page_texts = None
            break
        except Exception as e:
            print(f"  ! {name} failed on {pdf.name}: {type(e).__name__}: {e}")
            continue
        text = "\n\n".join(page_texts)
        # char offset where each page starts, so a chunk can later cite a page
        offsets, run = [], 0
        for pt in page_texts:
            offsets.append(run)
            run += len(pt) + 2
        stem = pdf.stem.replace(" ", "_")
        (dest / f"{stem}.txt").write_text(text, encoding="utf-8")
        (dest / f"{stem}.pages.json").write_text(
            json.dumps({"source": pdf.name, "page_starts": offsets}), encoding="utf-8")
        chars += len(text)
        pages += len(page_texts)
        ok += 1
        if len(text.strip()) < 200:
            empty.append(pdf.name)
    if page_texts is None:
        continue
    dt = time.perf_counter() - t0
    report.append((name, ok, pages, chars, dt, empty))
    print(f"{name:12} {ok:3} files  {pages:4} pages  {chars:9,} chars  {dt:6.1f}s"
          + (f"  ** {len(empty)} near-empty" if empty else ""))

print("\n" + "=" * 68)
if report:
    best = max(report, key=lambda r: r[3])
    print(f"most text extracted: {best[0]} ({best[3]:,} chars)")
    for name, ok, pages, chars, dt, empty in report:
        if empty:
            print(f"\n{name}: produced almost no text for {len(empty)} file(s) -- "
                  f"likely scanned images needing OCR:")
            for e in empty[:6]:
                print(f"    {e}")
print("""
More characters is NOT automatically better -- repeated headers and footers
inflate the count and pollute retrieval. The number that decides it is
answer@k on the same labelled queries. Run eval.py against each docs-* folder.
""")
