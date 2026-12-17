"""Scoring helpers. Everything is accumulated as counts so results can be summed over documents."""

from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any


class Tally:
    """A bag of named counters that adds up across documents."""

    def __init__(self) -> None:
        self.c: dict[str, float] = defaultdict(float)
        self.confusion: Counter[tuple[str, str]] = Counter()
        self.groups: dict[str, Tally] = {}

    def add(self, key: str, value: float = 1) -> None:
        self.c[key] += value

    def merge(self, other: Tally) -> None:
        for key, value in other.c.items():
            self.c[key] += value
        self.confusion.update(other.confusion)
        for name, sub in other.groups.items():
            self.groups.setdefault(name, Tally()).merge(sub)

    def group(self, name: str) -> Tally:
        return self.groups.setdefault(name, Tally())

    def ratio(self, num: str, den: str) -> float | None:
        d = self.c.get(den, 0)
        return None if not d else self.c.get(num, 0) / d

    def f1(self, prefix: str) -> dict[str, float | None]:
        return prf(
            self.c.get(f"{prefix}_tp", 0),
            self.c.get(f"{prefix}_fp", 0),
            self.c.get(f"{prefix}_fn", 0),
        )


def prf(tp: float, fp: float, fn: float) -> dict[str, float | None]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = (
        2 * p * r / (p + r)
        if p is not None and r is not None and p + r
        else (0.0 if p is not None and r is not None else None)
    )
    return {"precision": p, "recall": r, "f1": f}


def multiset_overlap(truth: Iterable[str], pred: Iterable[str]) -> tuple[int, int, int]:
    t = Counter(truth)
    p = Counter(pred)
    return sum((t & p).values()), sum(t.values()), sum(p.values())


def rank_match(truth: Sequence[str], pred: Sequence[str]) -> list[tuple[int, int]]:
    """Pair the k-th occurrence of each word in ``truth`` with its k-th occurrence in ``pred``.

    The pairing ignores order, so scrambled output still gets matched and its order can be scored.
    """
    positions: dict[str, list[int]] = defaultdict(list)
    for j, w in enumerate(pred):
        positions[w].append(j)
    used: Counter[str] = Counter()
    pairs = []
    for i, w in enumerate(truth):
        k = used[w]
        lst = positions.get(w)
        if lst is not None and k < len(lst):
            pairs.append((i, lst[k]))
            used[w] += 1
    return pairs


def lis_length(seq: Sequence[int]) -> int:
    tails: list[int] = []
    for x in seq:
        k = bisect.bisect_left(tails, x)
        if k == len(tails):
            tails.append(x)
        else:
            tails[k] = x
    return len(tails)


def order_counts(pairs: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """(matched, in order): the share of matched words that would not need to move."""
    seq = [p for _, p in sorted(pairs)]
    return len(seq), lis_length(seq)


def adjacent_order(pairs: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """Consecutive truth words (both matched) whose outputs are also consecutive and ascending."""
    by_truth = dict(pairs)
    total = good = 0
    for i, j in sorted(pairs):
        nxt = by_truth.get(i + 1)
        if nxt is None:
            continue
        total += 1
        good += nxt == j + 1
    return total, good


def boundaries(ids: Sequence[Any]) -> list[bool]:
    return [i == 0 or ids[i] != ids[i - 1] for i in range(len(ids))]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def confusion_table(conf: Counter[tuple[str, str]], labels: Sequence[str]) -> dict[str, Any]:
    per = {}
    for lab in labels:
        tp = conf.get((lab, lab), 0)
        fp = sum(v for (t, p), v in conf.items() if p == lab and t != lab)
        fn = sum(v for (t, p), v in conf.items() if t == lab and p != lab)
        per[lab] = {**prf(tp, fp, fn), "support": tp + fn}
    total = sum(conf.values())
    correct = sum(v for (t, p), v in conf.items() if t == p)
    f1s = [v["f1"] for v in per.values() if v["support"] and v["f1"] is not None]
    return {
        "accuracy": correct / total if total else None,
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "per_label": per,
        "matrix": {f"{t}->{p}": v for (t, p), v in sorted(conf.items())},
        "total": total,
    }
