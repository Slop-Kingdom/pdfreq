"""Throughput benchmark: extract a generated N-page report and report pages per second."""

from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

import pdfreq
import pdfs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=300)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        path = pdfs.make_bench(Path(td) / "bench.pdf", args.pages)
        size_mb = path.stat().st_size / 1e6
        best = float("inf")
        corpus = None
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            corpus = pdfreq.load(path, cache=False)
            best = min(best, time.perf_counter() - t0)
        assert corpus is not None
        t0 = time.perf_counter()
        corpus.counts(by="page").to_numpy(dense=False)
        corpus.counts(by="section", stopwords="auto")
        corpus.ngrams(2, by="document")
        corpus.cooccurrence(window=5)
        corpus.stats(by="page")
        query = time.perf_counter() - t0
        print(f"pages:            {args.pages} ({size_mb:.1f} MB)")
        print(f"tokens:           {corpus.n_tokens}")
        print(f"extraction:       {best:.2f} s  ->  {args.pages / best:.1f} pages/s")
        print(f"queries (5 kinds): {query:.3f} s")
        if args.profile:
            prof = cProfile.Profile()
            prof.enable()
            pdfreq.load(path, cache=False)
            prof.disable()
            pstats.Stats(prof).sort_stats("cumulative").print_stats(25)


if __name__ == "__main__":
    main()
