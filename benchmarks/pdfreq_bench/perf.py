"""Speed: extraction throughput against text-only baselines, process scaling, cache and queries."""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable
from typing import Any

import pdfreq
from pdfreq_bench import synthetic
from pdfreq_bench.extract import BASELINE_NAMES, BASELINES


def _best(fn: Callable[[], Any], repeat: int) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _documents(n_docs: int, n_pages: int, seed: int) -> list[bytes]:
    return [d.pdf for d in synthetic.suite(n_docs, seed=seed, n_pages=n_pages)]


def run(
    n_docs: int = 16, n_pages: int = 8, seed: int = 7, repeat: int = 2, workers: int | None = None
) -> dict[str, Any]:
    """Measure everything on a generated set of ``n_docs`` documents of ``n_pages`` pages."""
    pdfs = _documents(n_docs, n_pages, seed)
    pages = n_docs * n_pages
    workers = workers or max(2, min(os.cpu_count() or 2, 8))
    out: dict[str, Any] = {
        "dataset": "performance",
        "documents": n_docs,
        "pages": pages,
        "cpu_count": os.cpu_count(),
    }
    t = _best(lambda: [pdfreq.load(p, cache=False) for p in pdfs], repeat)
    corpus = pdfreq.load(pdfs, cache=False)
    out["extraction"] = {
        "pdfreq": {"seconds": t, "pages_per_second": pages / t, "tokens": corpus.n_tokens},
    }
    for extract, name in zip(BASELINES, BASELINE_NAMES):

        def baseline(extract: Callable[[bytes], Any] = extract) -> list[Any]:
            return [extract(p) for p in pdfs]

        try:
            secs = _best(baseline, 1)
        except Exception:
            continue
        out["extraction"][name] = {"seconds": secs, "pages_per_second": pages / secs}
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, data in enumerate(pdfs):
            path = os.path.join(td, f"doc{i:03d}.pdf")
            with open(path, "wb") as fh:
                fh.write(data)
            paths.append(path)
        scaling = {}
        for w in sorted({1, workers}):

            def load(w: int = w) -> Any:
                return pdfreq.load(paths, cache=False, workers=w)

            secs = _best(load, repeat)
            scaling[str(w)] = {"seconds": secs, "pages_per_second": pages / secs}
        out["workers"] = scaling
        cache_dir = os.path.join(td, "cache")
        t0 = time.perf_counter()
        pdfreq.load(paths, cache=cache_dir)
        cold = time.perf_counter() - t0
        warm = _best(lambda: pdfreq.load(paths, cache=cache_dir), repeat)
        out["cache"] = {
            "cold_seconds": cold,
            "warm_seconds": warm,
            "speedup": cold / warm if warm else None,
        }
    queries: dict[str, Callable[[], Any]] = {
        "counts by page": lambda: corpus.counts(by="page"),
        "counts by section, auto stopwords": lambda: corpus.counts(by="section", stopwords="auto"),
        "counts by sentence": lambda: corpus.counts(by="sentence"),
        "bigrams by document": lambda: corpus.ngrams(2, by="document"),
        "co-occurrence, window 5": lambda: corpus.cooccurrence(window=5),
        "stats by page": lambda: corpus.stats(by="page"),
        "counts to scipy sparse": lambda: corpus.counts(by="page").to_scipy(),
    }
    lat = {}
    for name, query in queries.items():
        try:
            lat[name] = _best(query, repeat)
        except ImportError:
            continue
    out["queries_seconds"] = lat
    return out
