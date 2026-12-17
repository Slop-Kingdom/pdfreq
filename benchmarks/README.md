# pdfreq benchmarks

These benchmarks check pdfreq's output against data whose correct answer is known, so the
pipeline does not have to be taken on trust. Everything lives in the `pdfreq_bench` package next
to this file; real documents are downloaded at run time and never committed.

```bash
pip install -e ".[bench]"
export PYTHONPATH=benchmarks

python -m pdfreq_bench synthetic --out results/synthetic.json
python -m pdfreq_bench download doclaynet
python -m pdfreq_bench doclaynet --split heldout --workers 4 --out results/doclaynet-heldout.json
python -m pdfreq_bench download olmocr
python -m pdfreq_bench olmocr --workers 4 --out results/olmocr.json
python -m pdfreq_bench docling --out results/docling.json
python -m pdfreq_bench perf --out results/perf.json
python -m pdfreq_bench report results/*.json --out results/report.md
```

`pdfreq_bench.overlay.render(pdf, page)` draws pdfreq's lines, roles, paragraph starts and
reading order on a rendered page, which is the quickest way to see what went wrong on a
document of your own.

## What each benchmark measures

### Synthetic documents (exact truth for every token)

`pdfreq_bench.synthetic` writes PDFs with reportlab and records, for every word, its page,
reading position, line, column, paragraph, sentence, section, role, box, font size, bold and
italic, and whether it was hyphenated across a line or drawn with a ligature. The suite covers
28 languages, among them Greek, Cyrillic and right-to-left Hebrew, in one, two and three
columns, ragged or justified text, words drawn one by one or in shuffled content-stream order,
line-end hyphenation, ligatures, footnotes with markers, figures with captions, outlines,
running headers and four page-number styles. The same arguments always produce the same files.

Scores: word recall and precision, reading order (the share of words that would not have to
move, from the longest increasing subsequence), exact per-page counts, section, sentence and
paragraph boundaries, roles, word boxes (IoU), font size, style, hyphenation, ligatures and
language. The text baselines are scored on what they can be: words, order and counts.

`tests/test_benchmark_synthetic.py` runs a smaller suite in CI and fails if any score drops
below its floor.

### DocLayNet v1.2 (human layout labels)

[DocLayNet](https://huggingface.co/datasets/docling-project/DocLayNet-v1.2) (CDLA-Permissive-1.0)
ships 4,999 annotated test pages from financial reports, manuals, scientific articles, laws,
patents and tenders, each as a one-page PDF with human-drawn boxes and the text inside them.
Pages of the same source file are stitched back together so header and footer repetition can be
seen. pdfreq tokens are placed in the smallest box containing their centre, and the box label is
mapped to the role pdfreq should give: Text and List-item to body, Section-header and Title to
heading, Caption, Footnote, and Page-header or Page-footer to furniture. Pictures, tables and
formulas are reported separately.

The source documents are split in half by a fixed hash of the file name. Heuristics were tuned on
the `dev` half only; the `heldout` half shows how well that generalises.

Some disagreements are conventions rather than mistakes: DocLayNet labels repeated "Dollar
amounts in thousands" notes as text where pdfreq calls them furniture, and it labels small notes
at the bottom of report pages as text where pdfreq calls them footnotes. Some PDFs draw text as
outlines, so no text-layer tool can recover those words and recall is capped for everyone.

### olmOCR-bench (unit tests on real pages)

[olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench) (ODC-BY) checks plain-text
output with hand-verified facts. Three categories fit a text-layer library: `long_tiny_text`
(a sentence must be present), `headers_footers` (running headers, footers and page numbers must
be absent) and `multi_column` (one passage must come before another). Matching follows
olmOCR's rules exactly: its text normalisation, rapidfuzz `partial_ratio` and fuzzysearch
`find_near_matches` with each test's edit budget. Pages without a text layer fail for every
system here, so scores are given for pages with one and, in brackets, for all pages.

### docling reference conversions

The [docling](https://github.com/docling-project/docling) repository (MIT) keeps real PDFs with
the JSON its layout and reading-order models produce: arXiv papers, an Elsevier article, an IBM
Redbook, a newspaper page and three right-to-left (Arabic and Persian) documents. Those labels
come from models, so this is agreement with another pipeline rather than ground truth. Text that
docling places inside figures is left out of the order comparison.

### Speed

Extraction pages per second against the text baselines, process scaling, cache speed-up and the
latency of common queries on a loaded corpus.

## Baselines

- `pypdfium2 text`: PDFium's own plain-text extraction, the same engine pdfreq builds on.
- `pdfminer.six`: layout analysis with its default parameters.
- `pypdf`: `extract_text()` per page.

They produce text only, so they are compared on words, order, counts and the olmOCR tests.
