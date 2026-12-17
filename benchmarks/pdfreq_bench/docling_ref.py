"""Docling's reference conversions of its own test PDFs, used as a second, independent reading.

The docling project (MIT) keeps a set of real PDFs with the JSON that its layout and reading
order models produce for them. These labels come from models, not from people, so agreement
here means "pdfreq reads the page the way a trained layout pipeline does", which is a useful
cross-check on multi-page papers, manuals, a newspaper and right-to-left documents.

Measured per document and summed:

* roles: pdfreq tokens placed in docling's text boxes, docling label mapped to a pdfreq role;
* block order: for consecutive docling items on a page, whether pdfreq reads them in the same
  order (comparing the median reading position of each item's tokens);
* box integrity and word recall, as in the DocLayNet benchmark.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from pdfreq.heuristics import Role
from pdfreq_bench.extract import run_pdfreq, tokens_of
from pdfreq_bench.metrics import Tally, confusion_table, multiset_overlap, prf

REPO = "docling-project/docling"
COMMIT = "75bbd034f05c967a1b38e63995f78b447acf34e2"
DOCUMENTS = (
    "2203.01017v2",
    "2206.01062",
    "2305.03393v1",
    "amt_handbook_sample",
    "code_and_formula",
    "elsevier-00",
    "multi_page",
    "newspaper-00",
    "normal_4pages",
    "picture_classification",
    "redp5110_sampled",
    "right_to_left_01",
    "right_to_left_02",
    "right_to_left_03",
)
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "pdfreq-bench", "docling")
EXPECTED = {
    "text": "body",
    "paragraph": "body",
    "list_item": "body",
    "section_header": "heading",
    "title": "heading",
    "caption": "caption",
    "footnote": "footnote",
    "page_header": "header_footer",
    "page_footer": "header_footer",
}
ROLES = ("body", "heading", "caption", "footnote", "header_footer")


@dataclass
class Item:
    label: str
    page: int
    box: tuple[float, float, float, float]
    text: str
    order: int
    in_figure: bool = False


def _url(path: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/tests/data/pdf/{path}"


def fetch(
    name: str, directory: str = CACHE, checkout: str | None = None
) -> tuple[bytes, dict[str, Any]]:
    """PDF bytes and reference JSON for one document, from a docling checkout or the pinned commit."""
    if checkout:
        base = os.path.join(checkout, "tests", "data", "pdf")
        with open(os.path.join(base, "sources", f"{name}.pdf"), "rb") as fh:
            pdf = fh.read()
        with open(os.path.join(base, "groundtruth", f"{name}.json"), encoding="utf-8") as fh:
            return pdf, json.load(fh)
    os.makedirs(directory, exist_ok=True)
    out = []
    for sub, ext in (("sources", "pdf"), ("groundtruth", "json")):
        path = os.path.join(directory, f"{name}.{ext}")
        if not os.path.exists(path):
            with urllib.request.urlopen(_url(f"{sub}/{name}.{ext}"), timeout=60) as r:
                data = r.read()
            with open(path, "wb") as fh:
                fh.write(data)
        with open(path, "rb") as fh:
            out.append(fh.read())
    return out[0], json.loads(out[1])


def items(doc: dict[str, Any]) -> list[Item]:
    """Text items in docling's reading order (body first, then furniture)."""
    texts = doc.get("texts", [])
    groups = doc.get("groups", [])
    pictures = doc.get("pictures", [])
    tables = doc.get("tables", [])
    pools = {"texts": texts, "groups": groups, "pictures": pictures, "tables": tables}
    seen: set[int] = set()
    order: list[int] = []

    def walk(node: dict[str, Any]) -> None:
        for child in node.get("children", []):
            ref = child.get("$ref", "")
            parts = ref.split("/")
            if len(parts) != 3 or parts[1] not in pools:
                continue
            target = pools[parts[1]][int(parts[2])]
            if parts[1] == "texts" and int(parts[2]) not in seen:
                seen.add(int(parts[2]))
                order.append(int(parts[2]))
            walk(target)

    walk(doc.get("body", {}))
    walk(doc.get("furniture", {}))
    out = []
    for rank, idx in enumerate(order):
        t = texts[idx]
        for prov in t.get("prov", [])[:1]:
            b = prov["bbox"]
            if b.get("coord_origin", "BOTTOMLEFT") == "BOTTOMLEFT":
                box = (b["l"], min(b["b"], b["t"]), b["r"], max(b["b"], b["t"]))
            else:
                h = float(doc["pages"][str(prov["page_no"])]["size"]["height"])
                box = (b["l"], h - b["b"], b["r"], h - b["t"])
            parent = t.get("parent", {}).get("$ref", "")
            figure = parent.startswith(("#/pictures", "#/tables")) and t["label"] not in (
                "caption",
                "footnote",
            )
            out.append(
                Item(t["label"], int(prov["page_no"]) - 1, box, t.get("text", ""), rank, figure)
            )
    return out


def evaluate(pdf: bytes, doc: dict[str, Any]) -> Tally:
    out = run_pdfreq(pdf)
    tok = out.tokens
    labels = (
        {int(r): Role(int(r)).label for r in np.unique(tok["role"])} if tok["role"].size else {}
    )
    t = Tally()
    every = items(doc)
    by_page: dict[int, list[Item]] = defaultdict(list)
    for it in every:
        by_page[it.page].append(it)
    for page, its in by_page.items():
        sel = np.flatnonzero(tok["page"] == page)
        boxes = np.asarray([it.box for it in its], dtype=np.float64)
        if sel.size and boxes.size:
            cx = ((tok["x0"][sel] + tok["x1"][sel]) / 2)[:, None]
            cy = ((tok["y0"][sel] + tok["y1"][sel]) / 2)[:, None]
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
            elem = np.where(np.isfinite(score[np.arange(sel.size), best]), best, -1)
        else:
            elem = np.full(sel.size, -1)
        positions: dict[int, list[int]] = defaultdict(list)
        for k, (j, e) in enumerate(zip(sel.tolist(), elem.tolist())):
            if e < 0:
                continue
            positions[e].append(k)
            expected = EXPECTED.get(its[e].label)
            if expected is not None and not its[e].in_figure:
                t.confusion[(expected, labels[int(tok["role"][j])])] += 1
        seq = [e for e in elem.tolist() if e >= 0]
        runs: Counter[int] = Counter()
        prev = None
        for e in seq:
            if e != prev:
                runs[e] += 1
            prev = e
        for e, ks in positions.items():
            flowing = (
                EXPECTED.get(its[e].label) not in (None, "header_footer") and not its[e].in_figure
            )
            if len(ks) >= 2 and flowing:
                t.add("boxes")
                t.add("boxes_whole", runs[e] == 1)
        body = sorted(
            (
                it_i
                for it_i, it in enumerate(its)
                if EXPECTED.get(it.label) not in (None, "header_footer") and not it.in_figure
            ),
            key=lambda i: its[i].order,
        )
        ranked = [i for i in body if positions.get(i)]
        for a, b in zip(ranked, ranked[1:]):
            t.add("order_pairs")
            t.add("order_agree", float(np.median(positions[a])) < float(np.median(positions[b])))
        truth = [
            w for it in its if EXPECTED.get(it.label) != "header_footer" for w in tokens_of(it.text)
        ]
        tokens_here = [
            str(w)
            for w, r in zip(tok["text"][sel], tok["role"][sel])
            if int(r) != Role.HEADER_FOOTER
        ]
        tp, nt, npred = multiset_overlap(truth, tokens_here)
        t.add("words_tp", tp)
        t.add("words_truth", nt)
        t.add("words_pred", npred)
    t.add("documents")
    t.add("pages", len(by_page))
    return t


def summarize(t: Tally) -> dict[str, Any]:
    words = prf(
        t.c.get("words_tp", 0),
        t.c.get("words_pred", 0) - t.c.get("words_tp", 0),
        t.c.get("words_truth", 0) - t.c.get("words_tp", 0),
    )
    return {
        "documents": int(t.c.get("documents", 0)),
        "pages": int(t.c.get("pages", 0)),
        "word_recall": words["recall"],
        "word_precision": words["precision"],
        "block_order_agreement": t.ratio("order_agree", "order_pairs"),
        "boxes_whole": t.ratio("boxes_whole", "boxes"),
        "roles": confusion_table(t.confusion, ROLES),
    }


def run(directory: str = CACHE, checkout: str | None = None) -> dict[str, Any]:
    """Compare pdfreq with docling's reference output on the pinned test documents."""
    total = Tally()
    per_doc: dict[str, Any] = {}
    for name in DOCUMENTS:
        pdf, doc = fetch(name, directory, checkout)
        t = evaluate(pdf, doc)
        total.merge(t)
        s = summarize(t)
        per_doc[name] = {
            "pages": s["pages"],
            "word_recall": s["word_recall"],
            "block_order_agreement": s["block_order_agreement"],
            "role_accuracy": s["roles"]["accuracy"],
        }
    return {
        "dataset": f"docling reference conversions ({REPO}@{COMMIT[:10]})",
        "summary": summarize(total),
        "documents": per_doc,
    }
