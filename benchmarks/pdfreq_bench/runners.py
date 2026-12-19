"""Stand-alone converters for other PDF tools, run with the Python of each tool's own environment.

``python -I runners.py JOB.json`` reads a job written by :mod:`pdfreq_bench.compare`: a system, a
variant, an output directory and a list of PDFs. Each PDF gets ``<id>.md`` and one line in
``timing.jsonl``. PDFs that already have a timing line are skipped, so the supervisor can restart
the runner after a crash or a hang. Only the standard library is imported at module level.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

Converter = Callable[[str], str]
Batch = Callable[[list[str], str], dict[str, str]]


def _liteparse(variant: str) -> Converter:
    lp = importlib.import_module("liteparse")
    options: dict[str, Any] = {"output_format": "markdown", "quiet": True}
    if variant == "furniture_kept":
        options["keep_headers_footers"] = True
    if variant == "ocr_off":
        options["ocr_enabled"] = False
    parser = lp.LiteParse(**options)
    return lambda path: str(parser.parse(path).text)


def _edgeparse(variant: str) -> Converter:
    ep = importlib.import_module("edgeparse")
    return lambda path: str(ep.convert(path, format="markdown"))


def _kreuzberg(variant: str) -> Converter:
    kb = importlib.import_module("kreuzberg")
    options: dict[str, Any] = {"output_format": "markdown", "use_cache": False}
    if variant == "furniture_kept":
        options["content_filter"] = kb.ContentFilterConfig(
            include_headers=True, include_footers=True, strip_repeating_text=False
        )
    config = kb.ExtractionConfig(**options)
    return lambda path: str(kb.extract_file_sync(path, config=config).content)


def _pymupdf4llm(variant: str) -> Converter:
    pymupdf = importlib.import_module("pymupdf")
    layout = not variant.startswith("layout_off")
    if layout and not getattr(pymupdf, "_layout_available", lambda: False)():
        with contextlib.suppress(Exception):
            importlib.import_module("pymupdf.layout").activate()
    p4 = importlib.import_module("pymupdf4llm")
    if hasattr(p4, "use_layout"):
        p4.use_layout(layout)
    options: dict[str, Any] = {}
    if variant == "furniture_dropped":
        options.update(header=False, footer=False)
    if variant in ("ocr_off", "layout_off_ocr_off"):
        options["use_ocr"] = False
    return lambda path: str(p4.to_markdown(path, **options))


def _docling(variant: str) -> Converter:
    dc = importlib.import_module("docling.document_converter")
    if variant == "tesseract_ocr":
        base = importlib.import_module("docling.datamodel.base_models")
        po = importlib.import_module("docling.datamodel.pipeline_options")
        options = po.PdfPipelineOptions(ocr_options=po.TesseractCliOcrOptions())
        converter = dc.DocumentConverter(
            format_options={base.InputFormat.PDF: dc.PdfFormatOption(pipeline_options=options)}
        )
    else:
        converter = dc.DocumentConverter()
    return lambda path: str(converter.convert(path).document.export_to_markdown())


def _opendataloader(variant: str) -> Batch:
    odl = importlib.import_module("opendataloader_pdf")
    options: dict[str, Any] = {"format": "markdown", "image_output": "off", "quiet": True}
    if variant == "furniture_kept":
        options["include_header_footer"] = True

    def run(paths: list[str], scratch: str) -> dict[str, str]:
        odl.convert(input_path=paths, output_dir=scratch, **options)
        out = {}
        for p in paths:
            stem = os.path.splitext(os.path.basename(p))[0]
            md = os.path.join(scratch, f"{stem}.md")
            if os.path.exists(md):
                with open(md, encoding="utf-8") as fh:
                    out[p] = fh.read()
        return out

    return run


CONVERTERS: dict[str, Callable[[str], Converter]] = {
    "liteparse": _liteparse,
    "edgeparse": _edgeparse,
    "kreuzberg": _kreuzberg,
    "pymupdf4llm": _pymupdf4llm,
    "docling": _docling,
}
BATCHES: dict[str, Callable[[str], Batch]] = {"opendataloader": _opendataloader}


def _cpu() -> float:
    own = time.process_time()
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own + kids.ru_utime + kids.ru_stime


def _save(out_dir: str, item: dict[str, Any], text: str, record: dict[str, Any]) -> None:
    path = os.path.join(out_dir, item["id"] + ".md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    with open(os.path.join(out_dir, "timing.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _done(out_dir: str) -> set[str]:
    path = os.path.join(out_dir, "timing.jsonl")
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {json.loads(line)["id"] for line in fh if line.strip()}


def _mark(out_dir: str, ids: list[str]) -> None:
    with open(os.path.join(out_dir, "current.json"), "w", encoding="utf-8") as fh:
        json.dump({"ids": ids, "started": time.time()}, fh)


def main(job_path: str) -> int:
    with open(job_path, encoding="utf-8") as fh:
        job = json.load(fh)
    system, variant, out_dir = job["system"], job["variant"], job["out"]
    os.makedirs(out_dir, exist_ok=True)
    done = _done(out_dir)
    todo = [it for it in job["items"] if it["id"] not in done]
    if not todo:
        return 0
    t0 = time.perf_counter()
    first = True
    if system in BATCHES:
        batch = BATCHES[system](variant)
        setup = time.perf_counter() - t0
        size = int(job.get("batch", 20))
        for k in range(0, len(todo), size):
            chunk = todo[k : k + size]
            _mark(out_dir, [it["id"] for it in chunk])
            scratch = tempfile.mkdtemp(prefix="pdfreq-bench-")
            w0, c0 = time.perf_counter(), _cpu()
            error = None
            try:
                texts = batch([it["pdf"] for it in chunk], scratch)
            except Exception as exc:
                texts, error = {}, f"{type(exc).__name__}: {exc}"[:300]
            wall, cpu = time.perf_counter() - w0, _cpu() - c0
            shutil.rmtree(scratch, ignore_errors=True)
            pages = sum(int(it.get("pages", 1)) for it in chunk) or 1
            for it in chunk:
                share = int(it.get("pages", 1)) / pages
                text = texts.get(it["pdf"])
                record = {
                    "id": it["id"],
                    "pages": int(it.get("pages", 1)),
                    "seconds": wall * share,
                    "cpu": cpu * share,
                    "first": first,
                    "setup": setup if first else 0.0,
                    "batched": len(chunk),
                    "error": error if text is None else None,
                }
                if text is None and error is None:
                    record["error"] = "no output"
                _save(out_dir, it, text or "", record)
            first = False
        return 0
    convert = CONVERTERS[system](variant)
    setup = time.perf_counter() - t0
    for it in todo:
        _mark(out_dir, [it["id"]])
        w0, c0 = time.perf_counter(), _cpu()
        error = None
        try:
            text = convert(it["pdf"])
        except Exception as exc:
            text, error = "", f"{type(exc).__name__}: {exc}"[:300]
        record = {
            "id": it["id"],
            "pages": int(it.get("pages", 1)),
            "seconds": time.perf_counter() - w0,
            "cpu": _cpu() - c0,
            "first": first,
            "setup": setup if first else 0.0,
            "error": error,
        }
        _save(out_dir, it, text, record)
        first = False
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
