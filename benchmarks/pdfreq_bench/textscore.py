"""Scores computed from text output alone, so pdfreq and every other tool are judged the same way.

Markdown is reduced to its words, everything is tokenised by one rule (runs of letters and
digits after NFKC and casefolding), and passages are found with rapidfuzz. Nothing here knows
which system produced the text.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from pdfreq_bench.metrics import order_counts, rank_match

_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")
_WORD_RE = re.compile(r"[^\W_]+")
_JOIN_RE = re.compile(r"(?<=[^\W\d_])[-\u00ad\u2010\u2011]\s*(?=[^\W\d_])")


def plain(markdown: str) -> str:
    """Markdown or HTML-flavoured Markdown reduced to the text a reader sees."""
    text = _COMMENT_RE.sub(" ", markdown)
    text = _IMAGE_RE.sub(" ", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _TAG_RE.sub(" ", text)
    return html.unescape(text)


def words(text: str, join_hyphens: bool = False) -> list[str]:
    """Runs of letters and digits, casefolded; with ``join_hyphens`` letter-hyphen-letter is one word."""
    text = unicodedata.normalize("NFKC", text).casefold()
    if join_hyphens:
        text = _JOIN_RE.sub("", text)
    return _WORD_RE.findall(text)


class Locator:
    """Find where a run of words sits in a long output without scanning all of it for every query.

    Candidate positions come from exact three-word anchors taken along the query; around each the
    query is compared with rapidfuzz ``partial_ratio``. A passage that matches at 90 or more keeps
    almost all of its three-word runs intact, so the anchors find it.
    """

    def __init__(self, tokens: Sequence[str]):
        self.tokens = list(tokens)
        self.index: dict[tuple[str, str, str], list[int]] = {}
        for i in range(len(self.tokens) - 2):
            key = (self.tokens[i], self.tokens[i + 1], self.tokens[i + 2])
            self.index.setdefault(key, []).append(i)

    def find(self, query: Sequence[str], anchors: int = 8) -> tuple[float, int]:
        from rapidfuzz import fuzz

        n = len(query)
        if n < 3 or not self.tokens:
            return 0.0, -1
        step = max(1, (n - 2) // anchors)
        offsets = sorted(set(list(range(0, n - 2, step)) + [n - 3]))
        starts: set[int] = set()
        for o in offsets:
            for p in self.index.get((query[o], query[o + 1], query[o + 2]), ())[:50]:
                starts.add(max(0, p - o))
        if not starts:
            return 0.0, -1
        q = " ".join(query)
        pad = max(2, n // 5)
        best = (0.0, -1)
        for s in sorted(starts):
            window = " ".join(self.tokens[max(0, s - pad) : s + n + pad])
            score = fuzz.partial_ratio(q, window)
            if score > best[0]:
                best = (score, s)
        return best


BODY = frozenset({"Text", "List-item", "Section-header", "Title", "Caption", "Footnote"})
FURNITURE = frozenset({"Page-header", "Page-footer"})
WHOLE = frozenset({"Text", "List-item"})


def _below(a: Sequence[float], b: Sequence[float]) -> bool:
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    return overlap > 0.5 * min(a[2] - a[0], b[2] - b[0]) and b[3] <= a[1] + 4.0


def doclaynet_counts(
    pages: Sequence[Sequence[tuple[str, Sequence[float], str]]], output: str
) -> dict[str, float]:
    """Counts for one stitched DocLayNet document; ``pages`` holds (label, box, text) per element."""
    required: Counter[str] = Counter()
    allowed: Counter[str] = Counter()
    furniture: Counter[str] = Counter()
    whole: list[list[str]] = []
    pairs: list[tuple[list[str], list[str]]] = []
    for elements in pages:
        texts = []
        for label, _box, text in elements:
            w = words(text, join_hyphens=True)
            texts.append(w)
            if label in FURNITURE:
                furniture.update(w)
                continue
            allowed.update(w)
            if label in BODY:
                required.update(w)
            if label in WHOLE and len(w) >= 12:
                whole.append(w)
        boxes = [(e[1], t) for e, t in zip(elements, texts) if e[0] == "Text" and len(t) >= 12]
        for i, (a_box, a_words) in enumerate(boxes):
            below = [b for j, b in enumerate(boxes) if j != i and _below(a_box, b[0])]
            if below:
                _, b_words = max(below, key=lambda b: b[0][3])
                pairs.append((a_words[:12], b_words[:12]))
    out = words(plain(output), join_hyphens=True)
    pred = Counter(out)
    extra = pred - allowed
    loc = Locator(out)
    c: dict[str, float] = {
        "required": sum(required.values()),
        "found": sum((pred & required).values()),
        "predicted": sum(pred.values()),
        "correct": sum((pred & allowed).values()),
        "furniture": sum(furniture.values()),
        "leaked": sum((extra & furniture).values()),
        "boxes": len(whole),
        "boxes_whole": sum(loc.find(w)[0] >= 90 for w in whole),
        "pairs": len(pairs),
    }
    found = in_order = 0
    for a, b in pairs:
        sa, pa = loc.find(a)
        sb, pb = loc.find(b)
        if sa >= 90 and sb >= 90:
            found += 1
            in_order += pa < pb
    c["pairs_found"] = found
    c["pairs_in_order"] = in_order
    return c


DOCLAYNET_RATIOS: dict[str, tuple[str, str]] = {
    "body_recall": ("found", "required"),
    "precision": ("correct", "predicted"),
    "furniture_leak": ("leaked", "furniture"),
    "box_integrity": ("boxes_whole", "boxes"),
    "column_order": ("pairs_in_order", "pairs_found"),
    "pairs_found": ("pairs_found", "pairs"),
}


def synthetic_counts(tokens: Sequence[tuple[str, str]], output: str) -> dict[str, float]:
    """Counts for one synthetic document; ``tokens`` are (text, role) in true reading order.

    The synthetic truth records no numbers (page numbers, footnote marks, figure numbers), so
    tokens made only of digits are left out on both sides.
    """

    def lexical(text: str) -> list[str]:
        return [w for w in words(text) if not w.isdigit()]

    body = [w for text, role in tokens if role != "header_footer" for w in lexical(text)]
    furniture = Counter(
        w for text, role in tokens if role == "header_footer" for w in lexical(text)
    )
    truth = Counter(body)
    pred_seq = lexical(plain(output))
    pred = Counter(pred_seq)
    keys = set(truth) | set(pred)
    matched, in_place = order_counts(rank_match(body, pred_seq))
    return {
        "truth": sum(truth.values()),
        "predicted": sum(pred.values()),
        "overlap": sum((truth & pred).values()),
        "types": len(keys),
        "types_exact": sum(truth[k] == pred[k] for k in keys),
        "order_matched": matched,
        "order_in_place": in_place,
        "furniture": sum(furniture.values()),
        "leaked": sum(((pred - truth) & furniture).values()),
    }


SYNTHETIC_RATIOS: dict[str, tuple[str, str]] = {
    "recall": ("overlap", "truth"),
    "precision": ("overlap", "predicted"),
    "count_exact": ("types_exact", "types"),
    "reading_order": ("order_in_place", "order_matched"),
    "furniture_leak": ("leaked", "furniture"),
}


def f1(c: dict[str, float]) -> float | None:
    p = c["overlap"] / c["predicted"] if c.get("predicted") else None
    r = c["overlap"] / c["truth"] if c.get("truth") else None
    if p is None or r is None or p + r == 0:
        return None
    return 2 * p * r / (p + r)


def ratio(rows: Sequence[dict[str, float]], num: str, den: str) -> float | None:
    d = sum(r.get(den, 0.0) for r in rows)
    return sum(r.get(num, 0.0) for r in rows) / d if d else None


def bootstrap(
    rows: Sequence[dict[str, float]],
    stat: Callable[[Sequence[dict[str, float]]], float | None],
    other: Sequence[dict[str, float]] | None = None,
    n: int = 2000,
    seed: int = 0,
) -> tuple[float | None, float | None, float | None]:
    """Point estimate and 95 % interval of ``stat`` (or of ``stat(rows) - stat(other)``, paired)."""
    rng = np.random.default_rng(seed)
    k = len(rows)
    if k == 0:
        return None, None, None

    def value(idx: np.ndarray | None) -> float | None:
        a = rows if idx is None else [rows[i] for i in idx]
        s = stat(a)
        if other is None or s is None:
            return s
        b = other if idx is None else [other[i] for i in idx]
        t = stat(b)
        return None if t is None else s - t

    point = value(None)
    samples = [v for v in (value(rng.integers(0, k, k)) for _ in range(n)) if v is not None]
    if not samples:
        return point, None, None
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return point, float(lo), float(hi)


def summarize(
    rows: Sequence[dict[str, float]], ratios: dict[str, tuple[str, str]], n: int = 2000
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (num, den) in ratios.items():

        def stat(r: Sequence[dict[str, float]], a: str = num, b: str = den) -> float | None:
            return ratio(r, a, b)

        point, lo, hi = bootstrap(rows, stat, n=n)
        out[name] = {"value": point, "ci": [lo, hi]}
    return out
