"""olmOCR-bench unit tests on real PDFs: text present, furniture absent, reading order kept.

olmOCR-bench (ODC-BY, allenai/olmOCR-bench on Hugging Face) checks a page's plain-text output
with small hand-verified facts. Three of its categories fit a library that reads the text layer:

* ``long_tiny_text``: a sentence must be present (fuzzy, within ``max_diffs`` edits);
* ``headers_footers``: a running header, footer or page number must be absent;
* ``multi_column``: one passage must come before another, which fails when columns are
  interleaved.

The matching follows olmOCR's own rules (``olmocr/bench/tests.py``, Apache-2.0): the same text
normalisation, rapidfuzz ``partial_ratio`` for presence and absence, and fuzzysearch
``find_near_matches`` for order. Pages without a text layer (scans) fail for every system that
only reads text, so results are also given for the pages that have one.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pdfreq_bench.extract import BASELINE_NAMES, BASELINES, Output, linearize, run_pdfreq

CACHE = os.path.join(os.path.expanduser("~"), ".cache", "pdfreq-bench", "olmocr")
SOURCE = "https://huggingface.co/datasets/allenai/olmOCR-bench/resolve/main/bench_data"
CATEGORIES = ("long_tiny_text", "headers_footers", "multi_column")
_REPLACE = {
    "‘": "'",
    "’": "'",
    "‚": "'",
    "“": '"',
    "”": '"',
    "„": '"',
    "＿": "_",
    "–": "-",
    "—": "-",
    "‑": "-",
    "‒": "-",
    "−": "-",
    "\u00b5": "\u03bc",
}


def normalize(text: str) -> str:
    """olmOCR's normalisation of both the expected text and the system output."""
    text = re.sub(r"<br/?>", " ", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"</?b>", "", text)
    text = re.sub(r"</?i>", "", text)
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    text = re.sub(r"(\*|_)(.*?)\1", r"\2", text)
    text = re.sub(r"\s+", " ", text)
    text = unicodedata.normalize("NFC", text)
    for a, b in _REPLACE.items():
        text = text.replace(a, b)
    return text


@dataclass
class Check:
    id: str
    pdf: str
    category: str
    kind: str
    max_diffs: int
    text: str = ""
    before: str = ""
    after: str = ""
    case_sensitive: bool = True
    first_n: int | None = None
    last_n: int | None = None
    max_length: int | None = None
    skip_alt: bool = False
    max_repeats: int = 30
    check_chars: bool = True

    def run(self, output: str, official: bool = False) -> bool:
        """Pass or fail on ``output``.

        olmOCR's scorer uses rapidfuzz ``partial_ratio``, which slides the shorter string along
        the longer one: an output shorter than the sentence sought, even a single space, counts
        as containing it when it occurs inside the sentence. Unless ``official`` is set, such a
        short output is compared whole with ``ratio`` instead.
        """
        from fuzzysearch import find_near_matches
        from rapidfuzz import fuzz

        if self.kind == "baseline":
            return _baseline(self, output)
        content = normalize(output)
        if self.kind in ("present", "absent"):
            query = normalize(self.text)
            if not self.case_sensitive:
                query, content = query.lower(), content.lower()
            if self.first_n and self.last_n:
                content = content[: self.first_n] + content[-self.last_n :]
            elif self.first_n:
                content = content[: self.first_n]
            elif self.last_n:
                content = content[-self.last_n :]
            threshold = 1.0 - self.max_diffs / max(len(query), 1)
            if official or len(content) >= len(query):
                similarity = fuzz.partial_ratio(query, content)
            else:
                similarity = fuzz.ratio(query, content)
            found = similarity / 100.0 >= threshold
            return found if self.kind == "present" else not found
        before = find_near_matches(normalize(self.before), content, max_l_dist=self.max_diffs)
        after = find_near_matches(normalize(self.after), content, max_l_dist=self.max_diffs)
        return any(b.start < a.start for b in before for a in after)


_DISALLOWED_RE = re.compile(
    "[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff"
    "\U0001f600-\U0001f64f\U0001f300-\U0001f5ff\U0001f680-\U0001f6ff\U0001f1e0-\U0001f1ff]"
)
_ALT_RE = re.compile(r"!\[.*?\]\(.*?\)")


def _tail_repeats(text: str, max_size: int = 5) -> list[int]:
    text = re.sub(r"\s+", " ", text)
    out = [0] * max_size
    for size in range(1, max_size + 1):
        if len(text) < size:
            continue
        target = text[-size:]
        count, pos = 0, len(text) - size
        while pos >= 0 and text[pos : pos + size] == target:
            count += 1
            pos -= size
        out[size - 1] = count
    return out


def _baseline(check: Check, output: str) -> bool:
    """olmOCR's page sanity test: not blank, not ending in a long repeat, no stray scripts."""

    def length(text: str) -> int:
        return len("".join(c for c in text if c.isalnum()).strip())

    if check.max_length is not None:
        return length(_ALT_RE.sub("", output) if check.skip_alt else output) <= check.max_length
    if length(output) == 0:
        return False
    if any(n > check.max_repeats for n in _tail_repeats(output)):
        return False
    return not (check.check_chars and _DISALLOWED_RE.search(output))


def checks(directory: str = CACHE, categories: tuple[str, ...] = CATEGORIES) -> list[Check]:
    out = []
    for cat in categories:
        path = os.path.join(directory, f"{cat}.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing; get {cat}.jsonl from {SOURCE}")
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["type"] not in ("present", "absent", "order", "baseline"):
                    continue
                out.append(
                    Check(
                        id=r["id"],
                        pdf=r["pdf"],
                        category=cat,
                        kind=r["type"],
                        max_diffs=int(r.get("max_diffs", 0)),
                        text=r.get("text", ""),
                        before=r.get("before", ""),
                        after=r.get("after", ""),
                        case_sensitive=bool(r.get("case_sensitive", True)),
                        first_n=r.get("first_n"),
                        last_n=r.get("last_n"),
                        max_length=r.get("max_length"),
                        skip_alt=bool(r.get("max_length_skips_image_alt_tags", False)),
                        max_repeats=int(r.get("max_repeats", 30)),
                        check_chars=bool(r.get("check_disallowed_characters", True)),
                    )
                )
    return out


def _pdfreq_texts(pdf: bytes) -> dict[str, str]:
    out = run_pdfreq(pdf)
    corpus = out.corpus
    pages = corpus.pages["page"].tolist()
    return {
        "pdfreq": "\n\n".join(linearize(corpus, p) for p in pages),
        "pdfreq, furniture kept": "\n\n".join(linearize(corpus, p, drop_roles=()) for p in pages),
    }


def _texts(pdf: bytes, baselines: bool) -> dict[str, str]:
    try:
        texts = _pdfreq_texts(pdf)
    except Exception:
        texts = {"pdfreq": "", "pdfreq, furniture kept": ""}
    if baselines:
        for fn, name in zip(BASELINES, BASELINE_NAMES):
            try:
                out: Output | None = fn(pdf)
            except Exception:
                texts[name] = ""
                continue
            if out is not None:
                texts[out.system] = "\n\n".join(out.texts)
    return texts


def _has_text(pdf: bytes, min_chars: int = 50) -> bool:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf)
    try:
        tp = doc[0].get_textpage()
        return bool(tp.count_chars() >= min_chars)
    finally:
        doc.close()


def _one(path: str, baselines: bool) -> tuple[dict[str, str], bool]:
    with open(path, "rb") as fh:
        pdf = fh.read()
    return _texts(pdf, baselines), _has_text(pdf)


def run(
    directory: str = CACHE,
    baselines: bool = True,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run every present/absent/order test of the three categories against each system."""
    tests = checks(directory)
    by_pdf: dict[str, list[Check]] = defaultdict(list)
    for t in tests:
        by_pdf[t.pdf].append(t)
    paths = [os.path.join(directory, "pdfs", p) for p in by_pdf]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} PDFs missing under {directory}/pdfs; get them from {SOURCE}/pdfs/"
        )
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_one, paths, [baselines] * len(paths), chunksize=2))
    else:
        results = []
        for i, p in enumerate(paths):
            results.append(_one(p, baselines))
            if progress is not None:
                progress(i + 1, len(paths))
    score: dict[tuple[str, str, bool], list[int]] = defaultdict(lambda: [0, 0])
    failures: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (pdf, group), (texts, has_text) in zip(by_pdf.items(), results):
        for system, text in texts.items():
            for t in group:
                ok = t.run(text)
                s = score[(system, t.category, has_text)]
                s[0] += int(ok)
                s[1] += 1
                if not ok and system == "pdfreq" and has_text:
                    failures[t.category].append({"id": t.id, "pdf": pdf, "kind": t.kind})
    systems = sorted({s for s, _, _ in score})
    table: dict[str, Any] = {}
    for system in systems:
        row: dict[str, Any] = {}
        for cat in CATEGORIES:
            with_text = score.get((system, cat, True), [0, 0])
            without = score.get((system, cat, False), [0, 0])
            total = [with_text[0] + without[0], with_text[1] + without[1]]
            row[cat] = {
                "all_pages": total[0] / total[1] if total[1] else None,
                "text_layer_pages": with_text[0] / with_text[1] if with_text[1] else None,
                "tests": total[1],
                "tests_on_text_layer_pages": with_text[1],
            }
        table[system] = row
    return {
        "dataset": "olmOCR-bench (long_tiny_text, headers_footers, multi_column)",
        "pdfs": len(paths),
        "pdfs_with_text_layer": sum(1 for _, h in results if h),
        "systems": table,
        "pdfreq_failures": {k: v[:50] for k, v in failures.items()},
    }
