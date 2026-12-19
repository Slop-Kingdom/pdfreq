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

## Comparison with current tools

pdfreq is compared with current software that does the same job (born-digital PDFs to
reading-order text, page furniture handled, locally on a CPU) on the same files, scored by the
same code. The plan was written and committed in [COMPARISON_PROTOCOL.md](COMPARISON_PROTOCOL.md)
before any other tool was run, and every later change is logged there with its reason. Every
number, with its 95 % bootstrap interval and a paired test against pdfreq, is in
[results/](results/); [results/comparison.md](results/comparison.md) has all the tables.

| System | Version | License | How it works |
| --- | --- | --- | --- |
| pdfreq | 0.1.0 (`a9c583a`) | MIT | rules on PDFium characters |
| LiteParse | 2.26.0 | Apache-2.0 | rules on PDFium, OCR for images (Tesseract) |
| opendataloader-pdf | 2.7.0 | Apache-2.0 | rules, Java |
| EdgeParse | 0.3.2 | Apache-2.0 | rules, Rust |
| Kreuzberg | 4.10.4 | MIT | rules, Rust, PDFium |
| pymupdf4llm | 2.3 | AGPL-3.0 | small layout model on PDF features, OCR for images |
| docling | 2.159.1 | MIT | layout and table models (PyTorch), Tesseract OCR |
| PDFium text | pypdfium2 5.15.2 | Apache-2.0 | plain text in drawing order |

Each tool runs in its own virtual environment through `pdfreq_bench.runners`; none of them is a
dependency of pdfreq. Marker, MinerU and vision-language models need a GPU or tens of seconds per
CPU page and were not run; opendataloader-bench ships their outputs, which are re-scored here.

```bash
for t in liteparse edgeparse opendataloader kreuzberg pymupdf docling; do uv venv "$ENVS/$t"; done
VIRTUAL_ENV="$ENVS/liteparse" uv pip install liteparse==2.26.0
VIRTUAL_ENV="$ENVS/edgeparse" uv pip install edgeparse==0.3.2
VIRTUAL_ENV="$ENVS/opendataloader" uv pip install opendataloader-pdf==2.7.0
VIRTUAL_ENV="$ENVS/kreuzberg" uv pip install kreuzberg==4.10.4
VIRTUAL_ENV="$ENVS/pymupdf" uv pip install pymupdf4llm==2.3
VIRTUAL_ENV="$ENVS/docling" uv pip install docling==2.159.1

python -m pdfreq_bench.compare prepare doclaynet
python -m pdfreq_bench.compare run doclaynet pdfreq LiteParse "opendataloader-pdf" --envs "$ENVS"
python -m pdfreq_bench.compare score doclaynet
python -m pdfreq_bench.compare prepare odl --odl-bench path/to/opendataloader-bench
python -m pdfreq_bench.compare report
```

opendataloader-bench is a `git clone` (with Git LFS) of
[opendataloader-project/opendataloader-bench](https://github.com/opendataloader-project/opendataloader-bench).
Set `TESSDATA_PREFIX` if the tools cannot download Tesseract's language data themselves.

### Headline results

Every system with its default settings. Higher is better except the leak row.

| Benchmark and measure | pdfreq | LiteParse | opendataloader-pdf | pymupdf4llm ‡ | Kreuzberg | EdgeParse | docling (model-based) | PDFium text |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| opendataloader-bench, reading order (NID) | 0.883 | 0.927 | 0.915 | 0.905 | 0.850 | 0.900 | 0.906 | 0.875 |
| same, the 158 pages without tables | 0.924 | 0.931 | 0.931 | 0.911 | 0.874 | 0.906 | 0.908 | 0.896 |
| same, heading structure (MHS) | 0.698 | 0.840 | 0.760 | 0.777 | 0.479 | 0.727 | 0.829 | 0 |
| DocLayNet held-out, body words found | 0.925 | 0.931 | 0.866 | 0.934 | 0.910 | 0.750 | – | 0.927 |
| DocLayNet held-out, header and footer words leaked | 0.239 | 0.530 | 0.291 | 0.798 | 0.440 | 0.295 | – | 0.869 |
| DocLayNet held-out, text boxes kept whole | 0.937 | 0.870 | 0.835 | 0.873 | 0.916 | 0.646 | – | 0.947 |
| olmOCR-bench, headers and footers absent * | 70.6 | 50.8 | 34.1 | 34.4 | 58.8 | 47.4 | 91.4 | 36.8 |
| olmOCR-bench, columns in order * | 76.5 | 66.5 | 66.9 | 66.8 | 62.7 | 47.7 | 78.5 | 70.4 |
| olmOCR-bench, small-print sentences present * | 87.0 | 30.5 | 58.8 | 35.5 | 65.3 | 42.4 | 86.6 | 82.1 |
| pages per second, DocLayNet, one process | 43 | 8.5 | 40 † | 2.0 | 43 | 1.2 | – | 267 |

\* Pass rates in %, on the 509 pages that have a text layer. pdfreq was tuned on olmOCR-bench;
the last version before that (`40e4b06`) scores 53.2, 72.9 and 75.6.
† opendataloader-pdf keeps about 1.9 cores busy; every other system here uses one.
‡ pymupdf4llm uses a small trained layout model on the CPU; docling uses layout, table and OCR
models in PyTorch; the other tools use rules only.

With its header and footer switch on (`header=False, footer=False`), pymupdf4llm leaks 0.168
of DocLayNet's header and footer words, not distinguishable from pdfreq, and passes 88.9 % of the
olmOCR header tests, clearly more than pdfreq. docling was not run on DocLayNet (see the
protocol); on opendataloader-bench it took 2.7 seconds a page here, using 1.2 cores.

### Model-based tools

Tools built on trained layout or vision-language models, most of which need a GPU to be
practical. Only docling was run here. The opendataloader-bench rows marked ᵇ are the outputs that
benchmark ships (its maintainers' runs on an Apple M4), re-scored here with the same code as every
other row. The olmOCR-bench rows marked ᶜ are published results from
[allenai/olmocr](https://github.com/allenai/olmocr) (README at commit `f7cfe4c`): GPU runs by
their authors with the official scorer on all pages, not measured here. For pdfreq and docling
the olmOCR-bench columns are also all pages with the official logic, so the scans, where pdfreq
reads nothing without `ocr=True`, count against it.

| | Model | opendataloader-bench NID | same, no tables | same, MHS | olmOCR headers absent | olmOCR columns | olmOCR small print |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pdfreq | none, rules | 0.883 | 0.924 | 0.698 | 71.7 | 72.7 | 51.6 |
| docling 2.159.1 ᵃ | layout, tables, OCR | 0.906 | 0.908 | 0.829 | 91.4 | 76.0 | 68.3 |
| docling 2.84.0 ᵇ | layout, tables, OCR | 0.898 | 0.901 | 0.824 | – | – | – |
| opendataloader-pdf hybrid 2.2.1 ᵇ | rules plus docling's models | 0.934 | 0.937 | 0.821 | – | – | – |
| unstructured hi_res 0.17.2 ᵇ | layout, OCR | 0.904 | 0.915 | 0.749 | – | – | – |
| Marker 1.10.1 ᵇ ᶜ | layout, OCR | 0.890 | 0.896 | 0.819 | 86.6 | 80.0 | 85.7 |
| MinerU 2.7.0 ᵇ / 2.5.4 ᶜ | layout and recognition models | 0.857 | 0.870 | 0.759 | 96.6 | 78.2 | 83.5 |
| olmOCR v0.4.0 ᶜ | vision-language, 7B | – | – | – | 96.1 | 83.7 | 81.9 |
| PaddleOCR-VL ᶜ | vision-language, 0.9B | – | – | – | 97.0 | 79.9 | 85.7 |
| Chandra OCR 0.1.0 ᶜ | vision-language | – | – | – | 90.8 | 81.2 | 92.3 |
| Infinity-Parser 7B ᶜ | vision-language, 7B | – | – | – | 88.7 | 84.2 | 86.4 |
| DeepSeek-OCR ᶜ | vision-language | – | – | – | 96.1 | 66.4 | 79.4 |
| Mistral OCR API ᶜ | commercial service | – | – | – | 93.6 | 71.3 | 77.1 |

ᵃ Run here on the CPU, Tesseract as its OCR engine, 2.7 seconds a page.

On opendataloader-bench's pages without tables, pdfreq is ahead of Marker, MinerU and both
docling versions (paired intervals exclude zero), level with unstructured hi_res, and behind the
opendataloader hybrid. All of them score higher on heading structure, though for MinerU and
unstructured hi_res the difference is within the interval. On olmOCR-bench the
vision-language models are far ahead, mostly because they read scans and hard layouts that a
text-layer reader cannot.

### What the comparison shows

* **opendataloader-bench is the only fully clean test**: nobody looked at it while building
  pdfreq. pdfreq is in the middle of the field on reading order. Its whole gap to the best tools
  is on the 42 pages with tables, which pdfreq writes as plain lines while the ground truth has
  them as HTML tables, and on pages whose text is in images, which pdfreq does not OCR by default. On the 158
  pages without tables, LiteParse, opendataloader-pdf and pdfreq are not distinguishable (the
  paired intervals include zero); pdfreq is ahead of EdgeParse, Kreuzberg, docling and the plain
  extractors there. Its heading structure is weaker than LiteParse's, docling's or pymupdf4llm's.
* **DocLayNet held-out**: these business reports, manuals, laws and tenders mostly draw their text
  in reading order already, so PDFium's plain text keeps the most boxes whole (0.947 against
  pdfreq's 0.937). pdfreq breaks about 190 boxes that PDFium keeps, mostly on form-like manual
  pages and in financial notes where it finds columns that are not there, and repairs about 30.
  It leaks the fewest header and footer words of all defaults, but against opendataloader-pdf,
  EdgeParse and LiteParse, and against pymupdf4llm with its switch on, the paired interval
  includes zero: a few long documents decide most of that score.
* **olmOCR-bench** favours pdfreq because it was tuned there: the untuned version scores below
  Kreuzberg on headers and footers and below PDFium's plain text on small print. docling, run
  here, keeps far more headers and footers out (91.4 %) and is level with pdfreq on columns and
  small print.
* **Synthetic suite** (written together with pdfreq, so not neutral): pdfreq gets every body
  word count right; pymupdf4llm with furniture dropped and LiteParse are close. EdgeParse and
  opendataloader-pdf print Hebrew backwards.
* pdfreq makes no tables, reads no formulas and does not OCR by default (`ocr=True` hands scans
  to ocrmypdf, which these runs did not use); tools that do will beat it on such pages. Its
  speed is that of the other fast rule-based tools.

### What was checked to keep the comparison fair

* The earlier baselines (PDFium text, pypdf, pdfminer.six) do not try to find columns or drop
  headers, so beating them said little. Current tools that do were added.
* Every system, pdfreq included, is scored from its own text output by the same code: Markdown
  reduced to words, one tokenizer that is not pdfreq's, hyphenation ignored on DocLayNet. Before,
  pdfreq's synthetic counts came from its own counting code while the baselines were scored on raw
  text, and DocLayNet's word recall counted header and footer words as text to find.
* Where pdfreq or another tool was tuned or trained: pdfreq on olmOCR-bench and the synthetic
  suite (so olmOCR-bench is also reported for the untuned commit); docling's layout model on
  DocLayNet's training pages; opendataloader-bench is opendataloader-pdf's own benchmark, and
  LiteParse, EdgeParse and Nutrient publish results on it. The docling reference set is docling's
  own output and is not used to compare tools.
* Code from the downloaded benchmark repositories could not be run in this environment, so both
  scorers are reimplemented. The opendataloader-bench version reproduces, value for value, the
  stored scores of all 9 engines that the current evaluator scored; the 5 others were scored by
  an older version, so every shipped output is re-scored. Run with the exact versions LlamaIndex
  benchmarked, opendataloader-pdf and pymupdf4llm reproduce LlamaIndex's published olmOCR-bench
  numbers to within 0.1 point in all 9 cells; LiteParse 2.14.6 comes out 0.3, 0.8 and 5.4 points
  lower.
* olmOCR's presence test uses `partial_ratio`, which slides the shorter string along the longer:
  an output shorter than the sentence, even one space, "contains" it. pdfreq's adapter wrote a
  newline for empty scans and passed 179 of 180 such tests. Short outputs are now compared whole
  for every system; the official logic is kept for the reproduction. The 7 "baseline" page
  tests in `headers_footers`, which the official scorer counts, were missing and are included.
* opendataloader-bench's ground truth keeps running headers and page numbers, and its Overall
  score gives 0 for every table a tool does not write, so both furniture settings are shown and
  Overall is not used to rank pdfreq.
* Published olmOCR-bench "docling" numbers come from docling's SmolDocling vision model, not the
  standard pipeline, so docling was run here.
* The machine cannot reach GitHub release files or modelscope.cn, so LiteParse was pointed at the
  local Tesseract data and docling uses its Tesseract OCR engine instead of RapidOCR. Kreuzberg's
  default does no OCR at all; that is its default and was kept.
* Speed: same machine, one system at a time, only the conversion call timed, the first document
  (model loading) left out, CPU time recorded beside wall time.
* A crash or timeout counts as empty output: EdgeParse failed on 5 DocLayNet documents and
  pdfminer.six on 7 olmOCR pages.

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
