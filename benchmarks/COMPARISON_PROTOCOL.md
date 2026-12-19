# Comparison protocol

Written and committed on 2026-12-18, before any of the tools below was run on benchmark data.
Any change made after results were seen is listed at the end, with its reason.

## Question

How does pdfreq compare with current software that does the same job: read born-digital PDFs
into reading-order text, with page furniture (running headers, footers, page numbers) handled,
locally and on a CPU?

## Machine

One cloud VM: 2 CPU cores, 7 GB RAM, no GPU, Linux, Python 3.12/3.13. Tools that need a GPU,
or that take tens of seconds per page on a CPU, are not run here (see "Published only").

## Frozen pdfreq

Every pdfreq number comes from commit `a9c583a`. The library is not changed while this
comparison runs. olmOCR-bench was used while pdfreq was being developed (failures were looked
at and fixed in commits `e06f079` and `97946b1`), so on olmOCR-bench pdfreq is also reported at
`40e4b06`, the last commit before olmOCR-bench was first used.

## Systems run here

Selection: open source, maintained in 2025 or 2026, runs locally on a CPU, turns PDFs into text
or Markdown with layout handling. Each tool runs in its own virtual environment, outside the
pdfreq package. pdfreq never imports any of them and none is a dependency or optional extra.

| System | Version | License | Kind |
|---|---|---|---|
| LiteParse | 2.26.0 | Apache-2.0 | rule-based, PDFium |
| opendataloader-pdf | 2.7.0 | Apache-2.0 | rule-based, Java |
| EdgeParse | 0.3.2 | Apache-2.0 | rule-based, Rust |
| Kreuzberg | 4.10.4 | MIT | rule-based, Rust, PDFium |
| pymupdf4llm on pymupdf (layout model built in) | 2.3 | AGPL-3.0 or commercial | small layout model on PDF features |
| docling | 2.159.1 | MIT | layout and table models (PyTorch), RapidOCR |
| pypdfium2, pdfminer.six, pypdf | as before | permissive | plain text, no layout handling |

Settings. The primary row for every system, pdfreq included, is the system's default behaviour
for PDF to Markdown (or to text where Markdown does not exist). Where a system documents a
switch for page furniture, the other position of that switch is a second row in every table.

| System | Primary call | Second row |
|---|---|---|
| pdfreq | body text in reading order, furniture role dropped (its default) | furniture kept |
| LiteParse | `LiteParse(output_format="markdown")`: strips headers and footers, OCR on (Tesseract) | `keep_headers_footers=True` |
| opendataloader-pdf | `convert(format="markdown", image_output="off")`: headers and footers excluded | `include_header_footer=True` |
| EdgeParse | `convert(format="markdown")` | none documented |
| Kreuzberg | `ExtractionConfig(output_format="markdown", use_cache=False)`: repeating text stripped | `ContentFilterConfig(include_headers=True, include_footers=True, strip_repeating_text=False)` |
| pymupdf4llm | `to_markdown(doc)`, layout model active: headers and footers kept, OCR on | `header=False, footer=False` |
| pymupdf4llm, layout off | `use_layout(False)`, `to_markdown(doc)` | none |
| docling | `DocumentConverter().convert(path).document.export_to_markdown()`: furniture excluded | none |

Harness check. LlamaIndex published olmOCR-bench scores (OCR off) for LiteParse 2.14.6,
opendataloader-pdf 2.5.7 and pymupdf4llm 1.28. Those exact versions are installed and run with
OCR off, and the official scorer is run on them. If my numbers are within about 2 points of the
published ones, the harness reproduces outside results; if not, the gap is reported.

## Published only

Not run here: Marker, MinerU, unstructured hi_res, olmOCR and other vision-language models.
* opendataloader-bench ships the raw outputs of 13 engines, including Marker, MinerU, docling,
  unstructured and Nutrient. Those outputs are re-scored here with the benchmark's own evaluator.
* For olmOCR-bench, the numbers in allenai's README are quoted as published (other machine,
  other run). They are not mixed into tables of numbers measured here.
* allenai's olmOCR-bench docling runner runs docling's SmolDocling VLM pipeline, not the standard
  pipeline, so no published olmOCR-bench docling number is used for docling.

## Benchmarks

1. **opendataloader-bench** (200 one-page PDFs from DP-Bench, MIT; evaluator Apache-2.0). Never
   used while developing pdfreq. Scored with the benchmark's evaluator, unmodified. Reported:
   NID (reading order over the full text), NID-S (same with tables removed), MHS and MHS-S
   (heading structure). TEDS and Overall are shown, but pdfreq makes no tables, so it scores 0
   on every page that has one; Overall is not used to rank pdfreq. The ground truth keeps
   running headers and page numbers, so furniture-dropping rows lose a little NID by design.
   pdfreq Markdown is written by a fixed adapter: paragraphs in reading order separated by a
   blank line, lines kept, line-end hyphens resolved as pdfreq does, heading paragraphs prefixed
   with `#` repeated to their section depth (at most 6), everything else plain text.
2. **olmOCR-bench**, categories `headers_footers`, `multi_column`, `long_tiny_text` (559 PDFs,
   2,079 tests). Scored with allenai's own `olmocr.bench.benchmark` (repository commit
   `f7cfe4c`), and also with pdfreq_bench's reimplementation, which must agree. Pass rates are
   given for all pages and for the 509 pages that have a text layer. Not held out for pdfreq.
3. **DocLayNet v1.2 test, held-out half** (101 source documents, 2,761 pages, stitched per
   source document). Never inspected during development. Every system, pdfreq included, is
   scored the same way from its text output:
   * text is NFKC-normalised and casefolded; Markdown syntax (heading marks, emphasis, list
     bullets, table pipes and rules, HTML tags, image and link syntax) is removed; hyphens between
     letters are removed, with any line break after them, on both truth and output, so the
     score does not depend on hyphenation policy; tokens are runs of letters and digits;
   * body recall: share of words from Text, List-item, Section-header, Title, Caption and
     Footnote boxes found in the output (multiset);
   * precision: share of output words that match words of any box that is not a Page-header or
     Page-footer (so including or leaving out table, picture and formula text is not punished);
   * furniture leak: share of Page-header and Page-footer words found in the output beyond what
     the other boxes explain;
   * box integrity: share of Text and List-item boxes of at least 12 words whose text appears as
     one passage in the output (rapidfuzz `partial_ratio` at least 90 on the normalised token
     strings);
   * column order: for each Text box and the nearest Text box directly below it in the same
     column on the same page, whether the output puts the upper one first (positions from
     `partial_ratio_alignment` of each box's first 12 words, both found at 90 or more); share of
     pairs in order among pairs where both were found, with the count of found pairs.
4. **Synthetic suite** (28 documents, 28 languages, seed 2026). Written together with pdfreq,
   and pdfreq was tuned on it, so it is not neutral; reported for completeness. Each system's
   text output is scored against the exact truth: body word F1, exact-count share of body word
   types per page, reading order (share of matched body words that keep their order), and
   furniture leak. Tokens are runs of letters and digits, casefolded, hyphens kept as breaks, so
   unresolved line-end hyphenation counts as wrong words.
5. **Speed**: seconds of conversion per page on the DocLayNet held-out documents, timed inside
   each runner around the conversion call only (start-up and model loading reported apart),
   wall time and process CPU time. pdfreq with one process. Systems that use more than one
   thread are marked.

## Statistics

95 % bootstrap intervals with 2,000 resamples of documents (PDFs for olmOCR-bench, source
documents for DocLayNet and the synthetic suite, pages for opendataloader-bench). Differences
between pdfreq and another system use a paired bootstrap; a difference is called only when its
interval excludes zero.

## Failures

A crash or a timeout (60 seconds per page, at least 300 seconds per document) gives empty output
for that document. Failures are counted and reported per system.

## Changes after results were seen

1. Synthetic suite, after a first scoring pass: every system's exact-count share was held down
   by numbers. The synthetic truth records no numbers (page numbers, footnote marks, figure
   numbers), while every system prints them, so all-digit tokens are now left out on both sides
   for every system. Found by looking at pdfreq's mismatches, all of which were digits; the
   change applies to all systems alike.
2. olmOCR-bench, after a first scoring pass: pdfreq passed 179 of 180 `long_tiny_text` tests on
   scanned pages where it reads nothing. olmOCR's presence and absence tests use rapidfuzz
   `partial_ratio`, which slides the shorter string along the longer one, so an output shorter
   than the sentence sought (pdfreq's adapter wrote a single newline for an empty page) counts
   as containing it whenever it occurs inside the sentence. The main olmOCR-bench numbers now
   compare such a short output whole (`ratio`) for every system; the official logic is still
   computed and is what the reproduction of published numbers uses. The adapter now writes
   nothing at all for a page with no text.
3. opendataloader-bench, after results: NID on the 158 pages whose ground truth has no table is
   added as an exploratory column for every system, because pdfreq, which writes no tables,
   lost most of its distance to the best systems on the 42 table pages.
4. A bug in the runner ran the "pymupdf4llm 1.28.2, layout off" reproduction with the layout
   model on. It was fixed and that run repeated.
5. docling was not run on DocLayNet: at about 2.5 s a page on this machine the 2,761 pages would
   have taken two more hours, and the run was stopped to finish the report. docling's DocLayNet
   cells are empty; its layout model was trained on DocLayNet's training pages in any case.

## Changes made before any results, after the protocol was committed

1. Code from the downloaded benchmark repositories may not be run in this environment, so
   neither allenai's scorer nor opendataloader-bench's evaluator is executed. Both are
   reimplemented in `pdfreq_bench` from their source instead:
   * opendataloader-bench: `pdfreq_bench.odlbench` re-scores the 14 engine outputs shipped with
     the benchmark. For the 9 engines whose stored scores were computed by the current evaluator
     (April 2026), all 200 × 4 NID, NID-S, MHS and MHS-S values match exactly. The other 5 differ
     on 1 to 73 values: Marker, MinerU and pymupdf4llm were scored in November 2025 and January
     2026, before evaluator changes, and two engines differ on one page each. Every shipped
     output is therefore re-scored with the current logic, so all engines are judged alike.
   * olmOCR-bench: `pdfreq_bench.olmocr` uses the same normalisation (all 8 rules and the
     character table, checked mechanically against `tests.py`) and the same presence, absence
     and order logic. The `headers_footers` file also holds 7 "baseline" page tests that the
     official scorer counts in that category (760 tests, not 753); they are now included. The
     reproduction of LlamaIndex's published numbers is the outside check.
2. Synthetic count exactness is computed per document, not per page, because the other tools'
   output is not split by page.
3. The machine cannot download from GitHub release files or modelscope.cn. LiteParse's default
   OCR fetches Tesseract data from GitHub and, without it, fails the whole page, so
   `TESSDATA_PREFIX` points every tool at the machine's Tesseract 5.3.4 language data. docling's
   default OCR engine (RapidOCR) fetches its models from modelscope.cn, so docling runs with its
   documented Tesseract engine instead (`TesseractCliOcrOptions`, default languages); its layout
   and table models are the defaults. The row is labelled "docling, Tesseract OCR". Kreuzberg's
   default does not OCR at all (it does when OCR is configured), EdgeParse and opendataloader-pdf
   do not OCR full pages: those are their defaults and are kept.
