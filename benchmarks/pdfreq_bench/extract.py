"""Run pdfreq and text-only baselines on one PDF and return comparable per-page outputs."""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import pdfreq
from pdfreq.config import TokenizerConfig
from pdfreq.heuristics import Role
from pdfreq.tokenize import tokenize_text

_PLAIN = TokenizerConfig()
_DEHYPHEN = re.compile(r"([^\W\d_]+)-\n([^\W\d_]+)")


@dataclass
class Output:
    """What one system produced for one PDF: tokens per page in reading order and page texts."""

    system: str
    words: list[list[str]]
    texts: list[str]
    seconds: float
    tokens: dict[str, np.ndarray] = field(default_factory=dict)
    corpus: Any = None


def tokens_of(text: str) -> list[str]:
    return tokenize_text(text, _PLAIN)[2]


def run_pdfreq(pdf: bytes, **options: Any) -> Output:
    t0 = time.perf_counter()
    corpus = pdfreq.load(pdf, cache=False, **options)
    seconds = time.perf_counter() - t0
    tok = corpus.tokens()
    pages = corpus.pages["page"].tolist()
    words: list[list[str]] = [[] for _ in pages]
    surface = tok.text("surface")
    index = {p: i for i, p in enumerate(pages)}
    for p, w in zip(tok.page.tolist(), surface.tolist()):
        words[index[p]].append(w)
    sec_of_tok = corpus._segment_of_token("section")
    para = corpus._segment_of_token("paragraph")
    sent = corpus._segment_of_token("sentence")
    paths = corpus.sections["path"]
    texts = [linearize(corpus, p) for p in pages]
    arrays = {
        "page": tok.page,
        "text": surface,
        "role": tok.role,
        "section": np.asarray([paths[i] for i in sec_of_tok], dtype=object),
        "paragraph": para,
        "sentence": sent,
        "line": tok.line,
        "x0": tok.x0,
        "y0": tok.y0,
        "x1": tok.x1,
        "y1": tok.y1,
        "size": tok.font_size,
        "bold": tok.bold,
        "italic": tok.italic,
    }
    return Output("pdfreq", words, texts, seconds, arrays, corpus)


def linearize(
    corpus: pdfreq.Corpus,
    page: int,
    doc: int = 0,
    drop_roles: tuple[int, ...] = (Role.HEADER_FOOTER,),
) -> str:
    """Reading-order text of a page without the given roles, hyphenation undone."""
    ln = corpus.lines
    mask = (ln["doc"] == doc) & (ln["page"] == page)
    text = corpus.page_text(doc, page)
    parts: list[str] = []
    prev_para = None
    for i in np.flatnonzero(mask).tolist():
        if int(ln["role"][i]) in drop_roles:
            continue
        piece = text[int(ln["char_start"][i]) : int(ln["char_end"][i])]
        para = int(ln["paragraph"][i])
        if parts:
            parts.append("\n\n" if para != prev_para else "\n")
        parts.append(piece)
        prev_para = para
    surface = corpus.vocab("surface")

    def join(m: re.Match[str]) -> str:
        head, tail = m.group(1), m.group(2)
        if f"{head}-{tail}" in surface and f"{head}{tail}" not in surface:
            return f"{head}-{tail}"
        return f"{head}{tail}" if tail[:1].islower() else f"{head}-{tail}"

    return _DEHYPHEN.sub(join, "".join(parts))


def run_pdfium(pdf: bytes) -> Output:
    import pypdfium2 as pdfium

    t0 = time.perf_counter()
    doc = pdfium.PdfDocument(pdf)
    texts = []
    for i in range(len(doc)):
        page = doc[i]
        tp = page.get_textpage()
        texts.append(tp.get_text_range().replace("\r\n", "\n").replace("\ufffe", "-"))
        tp.close()
        page.close()
    doc.close()
    seconds = time.perf_counter() - t0
    return Output("pypdfium2 text", [tokens_of(_unicode(t)) for t in texts], texts, seconds)


def run_pdfminer(pdf: bytes) -> Output | None:
    try:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTTextContainer
    except ImportError:
        return None
    t0 = time.perf_counter()
    texts = [
        "".join(el.get_text() for el in page if isinstance(el, LTTextContainer))
        for page in extract_pages(io.BytesIO(pdf))
    ]
    seconds = time.perf_counter() - t0
    return Output("pdfminer.six", [tokens_of(_unicode(t)) for t in texts], texts, seconds)


def run_pypdf(pdf: bytes) -> Output | None:
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    t0 = time.perf_counter()
    reader = PdfReader(io.BytesIO(pdf))
    texts = [p.extract_text() or "" for p in reader.pages]
    seconds = time.perf_counter() - t0
    return Output("pypdf", [tokens_of(_unicode(t)) for t in texts], texts, seconds)


def _unicode(text: str) -> str:
    import unicodedata

    return unicodedata.normalize("NFKC", text)


BASELINES = (run_pdfium, run_pdfminer, run_pypdf)
BASELINE_NAMES = ("pypdfium2 text", "pdfminer.six", "pypdf")
