"""opendataloader-bench scores (NID, NID-S, MHS, MHS-S), reimplemented from the benchmark's evaluator.

opendataloader-bench (Apache-2.0, github.com/opendataloader-project/opendataloader-bench) scores
Markdown against 200 DP-Bench pages (MIT). This module follows its ``evaluator_reading_order``,
``evaluator_heading_level`` and ``converter_markdown_table``: Markdown pipe tables become HTML
tables, NID is rapidfuzz ``ratio`` on whitespace-collapsed text, NID-S the same with HTML tables
cut out, and MHS compares a flat tree of headings and the content under them with APTED.
:func:`check_published` re-scores the engine outputs shipped with the benchmark and compares the
result with the per-document scores stored next to them.
"""

from __future__ import annotations

import glob
import html
import json
import os
import re
from typing import Any

_TABLE_RE = re.compile(r"<table[^>]*?>.*?</table>", re.I | re.S)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def _cells(line: str) -> list[str] | None:
    s = line.strip()
    if not s or "|" not in s:
        return None
    parts = s.split("|")
    if s.startswith("|"):
        parts = parts[1:]
    if parts and s.endswith("|"):
        parts = parts[:-1]
    parts = [p.strip() for p in parts]
    return parts or None


def _rule(cells: list[str]) -> bool:
    if not cells:
        return False
    for c in cells:
        c = c.replace(" ", "")
        if not c or not set(c) <= {"-", ":"}:
            return False
    return True


def _fit(cells: list[str], width: int) -> list[str]:
    if width <= 0 or len(cells) == width:
        return cells
    if len(cells) == 3 and width > 3:
        return [cells[0]] + [cells[1]] * (width - 2) + [cells[2]]
    if len(cells) < width:
        return cells + [""] * (width - len(cells))
    return cells[:width]


def html_tables(markdown: str) -> str:
    """Pipe tables (header row, rule row, body rows) rewritten as HTML tables."""
    if not markdown:
        return markdown
    lines = markdown.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    while i < len(lines):
        head = _cells(lines[i])
        rule = _cells(lines[i + 1]) if head and i + 1 < len(lines) else None
        if not head or not rule or not _rule(rule):
            out.append(lines[i])
            i += 1
            continue
        width = max(len(head), len(rule))
        head = _fit(head, width)
        body: list[list[str]] = []
        j = i + 2
        while j < len(lines):
            row = _cells(lines[j])
            if not row:
                break
            body.append(_fit(row, width))
            j += 1
        if head and all(c == "" for c in head) and body:
            head = body.pop(0)
        table = (
            "<table><tr>"
            + "".join(f"<th>{html.escape(c)}</th>" for c in head)
            + "</tr>"
            + "".join(
                "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in body
            )
            + "</table>"
        )
        end = lines[i][len(lines[i].rstrip("\r\n")) :]
        out.append(table + end)
        i = j
    return "".join(out)


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def nid(gt: str, pred: str) -> tuple[float | None, float | None]:
    from rapidfuzz import fuzz

    g = html_tables(gt)
    if not _squash(g):
        return None, None
    p = html_tables(pred)
    full = fuzz.ratio(_squash(g), _squash(p)) / 100.0
    stripped = (
        fuzz.ratio(_squash(_TABLE_RE.sub(" ", g or "")), _squash(_TABLE_RE.sub(" ", p or "")))
        / 100.0
    )
    return full, stripped


class _Node:
    def __init__(self, tag: str, text: str | None = None):
        self.tag = tag
        self.text = text
        self.children: list[_Node] = []


def _tree(markdown: str) -> _Node:
    root = _Node("document")
    if not markdown:
        return root
    container = root
    pending: list[str] = []

    def flush() -> None:
        if pending:
            text = _squash(" ".join(pending))
            if text:
                container.children.append(_Node("content", text))
            pending.clear()

    for line in markdown.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush()
            node = _Node("heading", _squash(m.group(2)))
            root.children.append(node)
            container = node
            continue
        s = _squash(line)
        if s:
            pending.append(s)
    flush()
    return root


def _size(n: _Node) -> int:
    return 1 + sum(_size(c) for c in n.children)


def _distance(a: _Node, b: _Node, with_text: bool) -> float:
    from apted import APTED, Config
    from rapidfuzz.distance import Levenshtein

    class Costs(Config):
        def rename(self, x: _Node, y: _Node) -> float:
            if x.tag != y.tag:
                return 1.0
            if not with_text:
                return 0.0
            s, t = x.text or "", y.text or ""
            if not s and not t:
                return 0.0
            return float(Levenshtein.distance(s, t)) / max(len(s), len(t), 1)

        def children(self, node: _Node) -> list[_Node]:
            return node.children

    return float(APTED(a, b, Costs()).compute_edit_distance())


def mhs(gt: str, pred: str) -> tuple[float | None, float | None]:
    g = _tree(html_tables(gt))
    if not any(c.tag == "heading" for c in g.children):
        return None, None
    p = _tree(html_tables(pred))
    if not any(c.tag == "heading" for c in p.children):
        return 0.0, 0.0
    n = max(_size(g), _size(p), 1)
    full = 1.0 - _distance(g, p, True) / n
    structure = 1.0 - _distance(g, p, False) / n
    return max(0.0, min(1.0, full)), max(0.0, min(1.0, structure))


def score(gt: str, pred: str) -> dict[str, float | None]:
    a, b = nid(gt, pred)
    c, d = mhs(gt, pred)
    return {"nid": a, "nid_s": b, "mhs": c, "mhs_s": d}


def ground_truth(bench: str) -> dict[str, str]:
    out = {}
    for path in sorted(glob.glob(os.path.join(bench, "ground-truth", "markdown", "*.md"))):
        with open(path, encoding="utf-8") as fh:
            out[os.path.splitext(os.path.basename(path))[0]] = fh.read()
    return out


def read_outputs(directory: str, ids: list[str]) -> dict[str, str]:
    out = {}
    for i in ids:
        path = os.path.join(directory, f"{i}.md")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                out[i] = fh.read()
    return out


def stored(bench: str, engine: str) -> dict[str, dict[str, Any]]:
    path = os.path.join(bench, "prediction", engine, "evaluation.json")
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {d["document_id"]: d["scores"] for d in data["documents"]}


def check_published(bench: str) -> dict[str, Any]:
    """Re-score every shipped engine output and compare with the benchmark's stored scores."""
    gt = ground_truth(bench)
    ids = sorted(gt)
    report: dict[str, Any] = {}
    for engine in sorted(os.listdir(os.path.join(bench, "prediction"))):
        md_dir = os.path.join(bench, "prediction", engine, "markdown")
        if not os.path.isdir(md_dir):
            continue
        preds = read_outputs(md_dir, ids)
        ref = stored(bench, engine)
        worst = 0.0
        compared = 0
        for i in ids:
            mine = score(gt[i], preds.get(i, ""))
            theirs = ref.get(i, {})
            for key, value in mine.items():
                other = theirs.get(key)
                if value is None and other is None:
                    continue
                compared += 1
                if value is None or other is None:
                    worst = max(worst, 1.0)
                else:
                    worst = max(worst, abs(value - other))
        report[engine] = {"values_compared": compared, "largest_difference": worst}
    return report
