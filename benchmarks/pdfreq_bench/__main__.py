"""Command line: ``python -m pdfreq_bench <command>`` with ``benchmarks`` on the Python path."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from typing import Any

HF = "https://huggingface.co/datasets"
DOCLAYNET_SHARDS = [f"data/test-0000{i}-of-00006.parquet" for i in range(6)]


def _save(result: dict[str, Any], path: str | None, started: float) -> None:
    result["wall_seconds"] = time.time() - started
    text = json.dumps(result, indent=1, default=str)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text + "\n")


def _fetch(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, dest)


def download(name: str) -> None:
    if name == "doclaynet":
        from pdfreq_bench.doclaynet import CACHE

        for shard in DOCLAYNET_SHARDS:
            _fetch(
                f"{HF}/docling-project/DocLayNet-v1.2/resolve/main/{shard}",
                os.path.join(CACHE, os.path.basename(shard)),
            )
    elif name == "olmocr":
        from pdfreq_bench.olmocr import CACHE, CATEGORIES, SOURCE

        for cat in CATEGORIES:
            _fetch(f"{SOURCE}/{cat}.jsonl", os.path.join(CACHE, f"{cat}.jsonl"))
        seen = set()
        for cat in CATEGORIES:
            with open(os.path.join(CACHE, f"{cat}.jsonl"), encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        seen.add(json.loads(line)["pdf"])
        for pdf in sorted(seen):
            _fetch(f"{SOURCE}/pdfs/{pdf}", os.path.join(CACHE, "pdfs", pdf))
    elif name == "docling":
        from pdfreq_bench import docling_ref

        for doc in docling_ref.DOCUMENTS:
            docling_ref.fetch(doc)
    else:
        raise SystemExit(f"unknown dataset {name!r}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pdfreq_bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="fetch a dataset into ~/.cache/pdfreq-bench")
    p.add_argument("dataset", choices=["doclaynet", "olmocr", "docling"])
    p = sub.add_parser("synthetic", help="generated PDFs with exact token-level truth")
    p.add_argument("--docs", type=int, default=24)
    p.add_argument("--pages", type=int, default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--out")
    p = sub.add_parser("doclaynet", help="DocLayNet v1.2 test pages with human layout labels")
    p.add_argument("--split", choices=["all", "dev", "heldout"], default="all")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--out")
    p = sub.add_parser("olmocr", help="olmOCR-bench presence, absence and order tests")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--out")
    p = sub.add_parser("docling", help="agreement with docling's reference conversions")
    p.add_argument("--checkout", help="use a local docling checkout instead of downloading")
    p.add_argument("--out")
    p = sub.add_parser("perf", help="extraction speed, process scaling, cache and query latency")
    p.add_argument("--docs", type=int, default=32)
    p.add_argument("--pages", type=int, default=8)
    p.add_argument("--workers", type=int)
    p.add_argument("--out")
    p = sub.add_parser("report", help="Markdown summary of saved result files")
    p.add_argument("results", nargs="+")
    p.add_argument("--out")
    args = parser.parse_args(argv)
    started = time.time()
    if args.command == "download":
        download(args.dataset)
    elif args.command == "synthetic":
        from pdfreq_bench import eval_synthetic

        result = eval_synthetic.run(args.docs, args.seed, args.pages, not args.no_baselines)
        _save(result, args.out, started)
    elif args.command == "doclaynet":
        from pdfreq_bench import doclaynet

        result = doclaynet.run(
            limit=args.limit,
            baselines=not args.no_baselines,
            workers=args.workers,
            split=args.split,
        )
        _save(result, args.out, started)
    elif args.command == "olmocr":
        from pdfreq_bench import olmocr

        _save(olmocr.run(baselines=not args.no_baselines, workers=args.workers), args.out, started)
    elif args.command == "docling":
        from pdfreq_bench import docling_ref

        _save(docling_ref.run(checkout=args.checkout), args.out, started)
    elif args.command == "perf":
        from pdfreq_bench import perf

        _save(perf.run(args.docs, args.pages, workers=args.workers), args.out, started)
    elif args.command == "report":
        from pdfreq_bench import report

        results = []
        for path in args.results:
            with open(path, encoding="utf-8") as fh:
                results.append(json.load(fh))
        text = report.markdown(results)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text)
        else:
            sys.stdout.write(text)


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
