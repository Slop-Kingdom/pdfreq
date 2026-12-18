"""pdfreq as one more system in the comparison: Markdown out, the same job files as the other tools.

Only ``pdfreq`` and ``numpy`` are imported, so the same code can drive an older pdfreq checkout
placed first on ``PYTHONPATH``. ``python -m pdfreq_bench.pdfreq_runner JOB.json`` writes the
default output (furniture dropped) to the job's ``out`` directory and the furniture-kept output
to ``out_kept``.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

import numpy as np

import pdfreq
from pdfreq.heuristics import Role

_DEHYPHEN = re.compile(r"([^\W\d_]+)-\n([^\W\d_]+)")


def markdown(corpus: Any, doc: int = 0, keep_furniture: bool = False) -> str:
    """Paragraphs in reading order, blank line between them, headings marked by section depth."""
    ln = corpus.lines
    secs = corpus.sections
    depth_at = {
        int(t): int(d)
        for dd, t, d in zip(
            secs["doc"].tolist(), secs["tok_start"].tolist(), secs["depth"].tolist()
        )
        if int(dd) == doc and int(d) > 0
    }
    surface = corpus.vocab("surface")

    def join(m: re.Match[str]) -> str:
        head, tail = m.group(1), m.group(2)
        if f"{head}-{tail}" in surface and f"{head}{tail}" not in surface:
            return f"{head}-{tail}"
        return f"{head}{tail}" if tail[:1].islower() else f"{head}-{tail}"

    pages: dict[int, str] = {}
    blocks: list[list[Any]] = []
    for i in np.flatnonzero(ln["doc"] == doc).tolist():
        role = int(ln["role"][i])
        if role == Role.HEADER_FOOTER and not keep_furniture:
            continue
        page = int(ln["page"][i])
        if page not in pages:
            pages[page] = corpus.page_text(doc, page)
        piece = pages[page][int(ln["char_start"][i]) : int(ln["char_end"][i])]
        para = int(ln["paragraph"][i])
        if blocks and blocks[-1][0] == para and blocks[-1][1] == role:
            blocks[-1][2].append(piece)
        else:
            blocks.append([para, role, [piece], int(ln["tok_start"][i])])
    out = []
    for _, role, pieces, tok in blocks:
        text = _DEHYPHEN.sub(join, "\n".join(pieces))
        if role == Role.HEADING:
            depth = min(max(depth_at.get(tok, 1), 1), 6)
            out.append("#" * depth + " " + " ".join(text.split()))
        else:
            out.append(text)
    return "\n\n".join(out) + "\n" if out else ""


def _write(out_dir: str, item: dict[str, Any], text: str, record: dict[str, Any]) -> None:
    path = os.path.join(out_dir, item["id"] + ".md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(os.path.join(out_dir, "timing.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def main(job_path: str) -> int:
    with open(job_path, encoding="utf-8") as fh:
        job = json.load(fh)
    out, kept = job["out"], job["out_kept"]
    for d in (out, kept):
        os.makedirs(d, exist_ok=True)
    timing = os.path.join(out, "timing.jsonl")
    done = set()
    if os.path.exists(timing):
        with open(timing, encoding="utf-8") as fh:
            done = {json.loads(line)["id"] for line in fh if line.strip()}
    first = True
    for it in job["items"]:
        if it["id"] in done:
            continue
        with open(os.path.join(out, "current.json"), "w", encoding="utf-8") as fh:
            json.dump({"ids": [it["id"]], "started": time.time()}, fh)
        w0, c0 = time.perf_counter(), time.process_time()
        error = None
        try:
            corpus = pdfreq.load(it["pdf"], cache=False)
            default = markdown(corpus)
            wall, cpu = time.perf_counter() - w0, time.process_time() - c0
            furniture = markdown(corpus, keep_furniture=True)
        except Exception as exc:
            default = furniture = ""
            wall, cpu = time.perf_counter() - w0, time.process_time() - c0
            error = f"{type(exc).__name__}: {exc}"[:300]
        record = {
            "id": it["id"],
            "pages": int(it.get("pages", 1)),
            "seconds": wall,
            "cpu": cpu,
            "first": first,
            "setup": 0.0,
            "error": error,
        }
        _write(kept, it, furniture, record)
        _write(out, it, default, record)
        first = False
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
