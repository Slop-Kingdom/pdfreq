"""DocLayNet v1.2 test split: real pages with human-drawn layout boxes, checked against pdfreq.

DocLayNet (CDLA-Permissive-1.0) ships every annotated page as a one-page PDF together with
labelled boxes (Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture,
Section-header, Table, Text, Title) and the text that falls inside each box. Pages that come
from the same source document are stitched back together in page order, so repetition-based
header and footer detection sees what it would see on the original file.

What is measured, per page and summed:

* roles: every pdfreq token is placed in the smallest human box that contains its centre and
  the box label is mapped to the role pdfreq should give it;
* text: words in the human boxes against the words each system extracted from the page;
* box integrity: how many human boxes come out as one unbroken run of tokens in pdfreq's
  reading order (a box cut in two means columns or blocks were interleaved);
* paragraphs: whether pdfreq starts a new paragraph exactly where one human text box ends and
  the next one begins.
"""

from __future__ import annotations

import glob
import os
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from pdfreq.heuristics import Role
from pdfreq_bench.extract import Output, run_pdfreq, tokens_of
from pdfreq_bench.metrics import Tally, confusion_table, multiset_overlap, prf

CATEGORIES = {
    1: "Caption",
    2: "Footnote",
    3: "Formula",
    4: "List-item",
    5: "Page-footer",
    6: "Page-header",
    7: "Picture",
    8: "Section-header",
    9: "Table",
    10: "Text",
    11: "Title",
}
EXPECTED = {
    "Caption": "caption",
    "Footnote": "footnote",
    "Page-footer": "header_footer",
    "Page-header": "header_footer",
    "Section-header": "heading",
    "Title": "heading",
    "Text": "body",
    "List-item": "body",
}
FLOWING = ("Text", "List-item", "Caption", "Footnote", "Section-header", "Title")
ROLES = ("body", "heading", "caption", "footnote", "header_footer")
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "pdfreq-bench", "doclaynet")
SOURCE = "https://huggingface.co/datasets/docling-project/DocLayNet-v1.2"


@dataclass
class Element:
    label: str
    box: tuple[float, float, float, float]
    text: str


@dataclass
class Page:
    category: str
    filename: str
    page_no: int
    pdf: bytes
    width: float
    height: float
    elements: list[Element]


def _box(b: list[float], sx: float, sy: float, height: float) -> tuple[float, float, float, float]:
    x, y, w, h = b
    return (x * sx, height - (y + h) * sy, (x + w) * sx, height - y * sy)


def pages(
    directory: str = CACHE,
    limit: int | None = None,
    categories: Iterable[str] | None = None,
) -> Iterator[Page]:
    """Read DocLayNet parquet shards and yield annotated pages."""
    import pyarrow.parquet as pq

    wanted = set(categories) if categories else None
    files = sorted(glob.glob(os.path.join(directory, "*.parquet")))
    if not files:
        raise FileNotFoundError(
            f"no DocLayNet parquet shards in {directory}; get them from {SOURCE}"
        )
    n = 0
    cols = ["bboxes", "category_id", "metadata", "pdf", "pdf_cells"]
    for path in files:
        f = pq.ParquetFile(path)
        for g in range(f.num_row_groups):
            for row in f.read_row_group(g, columns=cols).to_pylist():
                m = row["metadata"]
                if wanted is not None and m["doc_category"] not in wanted:
                    continue
                w, h = float(m["original_width"]), float(m["original_height"])
                sx, sy = w / m["coco_width"], h / m["coco_height"]
                cells = row["pdf_cells"] or [[] for _ in row["bboxes"]]
                elements = [
                    Element(
                        CATEGORIES.get(int(c), "Other"),
                        _box(b, sx, sy, h),
                        unicodedata.normalize("NFKC", " ".join(cell["text"] for cell in cs)),
                    )
                    for b, c, cs in zip(row["bboxes"], row["category_id"], cells)
                ]
                yield Page(
                    m["doc_category"],
                    m["original_filename"],
                    int(m["page_no"]),
                    row["pdf"],
                    w,
                    h,
                    elements,
                )
                n += 1
                if limit is not None and n >= limit:
                    return


def half(filename: str) -> str:
    """Fixed split of source documents: "dev" for tuning heuristics, "heldout" for reporting."""
    import hashlib

    return "dev" if hashlib.blake2b(filename.encode()).digest()[0] % 2 == 0 else "heldout"


def documents(items: Iterable[Page]) -> list[list[Page]]:
    """Group pages by source file, each group in page order."""
    groups: dict[str, list[Page]] = defaultdict(list)
    for p in items:
        groups[p.filename].append(p)
    return [sorted(g, key=lambda p: p.page_no) for _, g in sorted(groups.items())]


def merge(group: list[Page]) -> bytes:
    """One PDF holding the group's pages in order."""
    import io

    import pypdfium2 as pdfium

    out = pdfium.PdfDocument.new()
    for p in group:
        src = pdfium.PdfDocument(p.pdf)
        out.import_pages(src)
        src.close()
    buf = io.BytesIO()
    out.save(buf)
    out.close()
    return buf.getvalue()


def _assign(
    page: Page, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray
) -> np.ndarray:
    if not page.elements or x0.size == 0:
        return np.full(x0.size, -1, dtype=np.int64)
    boxes = np.asarray([e.box for e in page.elements], dtype=np.float64)
    cx = ((x0 + x1) / 2)[:, None]
    cy = ((y0 + y1) / 2)[:, None]
    tol = 1.5
    inside = (
        (cx >= boxes[None, :, 0] - tol)
        & (cx <= boxes[None, :, 2] + tol)
        & (cy >= boxes[None, :, 1] - tol)
        & (cy <= boxes[None, :, 3] + tol)
    )
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    score = np.where(inside, area[None, :], np.inf)
    best = np.argmin(score, axis=1)
    return np.where(np.isfinite(score[np.arange(x0.size), best]), best, -1)


_PLACEHOLDER_RE = None


def _truth_words(page: Page) -> list[str]:
    import re

    global _PLACEHOLDER_RE
    if _PLACEHOLDER_RE is None:
        _PLACEHOLDER_RE = re.compile(r"GLYPH<[^>]*>")
    return [w for e in page.elements for w in tokens_of(_PLACEHOLDER_RE.sub(" ", e.text))]


def evaluate_text(group: list[Page], out: Output) -> Tally:
    """Word recall and precision for any system, page by page."""
    t = Tally()
    for k, page in enumerate(group):
        words = out.words[k] if k < len(out.words) else []
        tp, nt, npred = multiset_overlap(_truth_words(page), words)
        for tally in (t, t.group(page.category)):
            tally.add("pages")
            tally.add("words_tp", tp)
            tally.add("words_truth", nt)
            tally.add("words_pred", npred)
    t.add("seconds", out.seconds)
    return t


def _stacked(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Box ``b`` sits below box ``a`` in the same column, so the switch is not a column or page jump."""
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    return overlap > 0.5 * min(a[2] - a[0], b[2] - b[0]) and b[3] <= a[1] + 4.0


def _runs(seq: list[int]) -> dict[int, int]:
    runs: dict[int, int] = defaultdict(int)
    prev = None
    for e in seq:
        if e != prev:
            runs[e] += 1
        prev = e
    return runs


def evaluate_pdfreq(group: list[Page], out: Output) -> Tally:
    """Roles, box integrity and paragraph boundaries for pdfreq's tokens."""
    t = evaluate_text(group, out)
    tok = out.tokens
    labels = (
        {int(r): Role(int(r)).label for r in np.unique(tok["role"])} if tok["role"].size else {}
    )
    for k, page in enumerate(group):
        sel = np.flatnonzero(tok["page"] == k)
        if sel.size == 0:
            continue
        elem = _assign(page, tok["x0"][sel], tok["y0"][sel], tok["x1"][sel], tok["y1"][sel])
        roles = [labels[int(r)] for r in tok["role"][sel]]
        para = tok["paragraph"][sel]
        cat = t.group(page.category)
        for tally in (t, cat):
            tally.add("tokens", sel.size)
            tally.add("tokens_outside", int(np.sum(elem < 0)))
        for e, r in zip(elem.tolist(), roles):
            if e < 0:
                continue
            label = page.elements[e].label
            expected = EXPECTED.get(label)
            if expected is None:
                for tally in (t, cat):
                    tally.group("non_text").confusion[(label, r)] += 1
                continue
            for tally in (t, cat):
                tally.confusion[(expected, r)] += 1
                tally.group("by_label").confusion[(label, r)] += 1
        inside = [e for e in elem.tolist() if e >= 0]
        counts: dict[int, int] = defaultdict(int)
        for e in inside:
            counts[e] += 1
        runs = _runs(inside)
        for e, n in counts.items():
            if n < 2 or page.elements[e].label not in FLOWING:
                continue
            for tally in (t, cat):
                tally.add("boxes")
                tally.add("boxes_whole", runs[e] == 1)
                tally.add("box_tokens", n)
                tally.add("box_tokens_whole", n if runs[e] == 1 else 0)
        keep = [
            i for i, e in enumerate(elem.tolist()) if e >= 0 and page.elements[e].label in FLOWING
        ]
        for a, b in zip(keep, keep[1:]):
            truth_break = elem[a] != elem[b]
            if truth_break and not _stacked(page.elements[elem[a]].box, page.elements[elem[b]].box):
                continue
            pred_break = para[a] != para[b]
            key = (
                "para_tp"
                if truth_break and pred_break
                else "para_fn"
                if truth_break
                else "para_fp"
                if pred_break
                else None
            )
            if key is not None:
                for tally in (t, cat):
                    tally.add(key)
            if truth_break:
                pair = f"{page.elements[elem[a]].label}->{page.elements[elem[b]].label}"
                for tally in (t, cat):
                    tally.group("para_by_pair").add(f"{pair}_total")
                    tally.group("para_by_pair").add(f"{pair}_found", bool(pred_break))
    return t


def summarize(t: Tally, system: str) -> dict[str, Any]:
    words = prf(
        t.c.get("words_tp", 0),
        t.c.get("words_pred", 0) - t.c.get("words_tp", 0),
        t.c.get("words_truth", 0) - t.c.get("words_tp", 0),
    )
    out: dict[str, Any] = {
        "system": system,
        "pages": int(t.c.get("pages", 0)),
        "seconds": t.c.get("seconds"),
        "word_recall": words["recall"],
        "word_precision": words["precision"],
    }
    if system != "pdfreq":
        return out
    out["tokens_outside_boxes"] = t.ratio("tokens_outside", "tokens")
    out["roles"] = confusion_table(t.confusion, ROLES)
    by_label = t.groups.get("by_label")
    if by_label is not None:
        out["roles_by_label"] = {
            label: {r: v for (lab, r), v in sorted(by_label.confusion.items()) if lab == label}
            for label in sorted({lab for lab, _ in by_label.confusion})
        }
    non_text = t.groups.get("non_text")
    if non_text is not None:
        out["non_text_boxes"] = {
            label: {r: v for (lab, r), v in sorted(non_text.confusion.items()) if lab == label}
            for label in sorted({lab for lab, _ in non_text.confusion})
        }
    out["boxes_whole"] = t.ratio("boxes_whole", "boxes")
    out["box_tokens_whole"] = t.ratio("box_tokens_whole", "box_tokens")
    out["paragraph_boundaries"] = t.f1("para")
    pairs = t.groups.get("para_by_pair")
    if pairs is not None:
        names = sorted({k.rsplit("_", 1)[0] for k in pairs.c})
        out["paragraph_recall_by_pair"] = {
            n: {
                "recall": pairs.ratio(f"{n}_found", f"{n}_total"),
                "support": int(pairs.c[f"{n}_total"]),
            }
            for n in names
            if pairs.c[f"{n}_total"] >= 20
        }
    return out


def by_category(t: Tally, system: str) -> dict[str, Any]:
    return {
        name: summarize(g, system)
        for name, g in sorted(t.groups.items())
        if name not in {"by_label", "non_text", "para_by_pair"}
    }


def _one(group: list[Page], baselines: bool) -> dict[str, Tally]:
    from pdfreq_bench.extract import BASELINE_NAMES, BASELINES

    pdf = merge(group) if len(group) > 1 else group[0].pdf
    result = {"pdfreq": evaluate_pdfreq(group, run_pdfreq(pdf))}
    if baselines:
        for fn, name in zip(BASELINES, BASELINE_NAMES):
            try:
                out = fn(pdf)
            except Exception:
                out = Output(name, [[] for _ in group], ["" for _ in group], 0.0)
            if out is not None:
                result[out.system] = evaluate_text(group, out)
    return result


def run(
    directory: str = CACHE,
    limit: int | None = None,
    baselines: bool = True,
    stitch: bool = True,
    workers: int = 1,
    split: str = "all",
) -> dict[str, Any]:
    """Score pdfreq (and text baselines) on the DocLayNet pages found in ``directory``.

    ``split`` picks "all" source documents, the "dev" half used while tuning, or the "heldout" half.
    """
    items = [
        p for p in pages(directory, limit=limit) if split == "all" or half(p.filename) == split
    ]
    groups = documents(items) if stitch else [[p] for p in items]
    totals: dict[str, Tally] = {}
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_one, groups, [baselines] * len(groups), chunksize=1))
    else:
        results = [_one(g, baselines) for g in groups]
    for res in results:
        for system, tally in res.items():
            totals.setdefault(system, Tally()).merge(tally)
    return {
        "dataset": "DocLayNet v1.2 test",
        "split": split,
        "documents": len(groups),
        "stitched": stitch,
        "systems": {s: summarize(t, s) for s, t in totals.items()},
        "pdfreq_by_category": by_category(totals["pdfreq"], "pdfreq") if "pdfreq" in totals else {},
    }
