"""Run pdfreq and current PDF tools on the same files and score them alike (see COMPARISON_PROTOCOL.md).

None of the other tools is a dependency. Each lives in its own virtual environment under
``--envs`` and is driven through :mod:`pdfreq_bench.runners`; pdfreq is driven through
:mod:`pdfreq_bench.pdfreq_runner`. Inputs, outputs and results go to
``~/.cache/pdfreq-bench/compare``.

    python -m pdfreq_bench.compare prepare doclaynet
    python -m pdfreq_bench.compare run doclaynet pdfreq LiteParse docling --envs ENVS
    python -m pdfreq_bench.compare score doclaynet
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

CACHE_ROOT = os.path.join(os.path.expanduser("~"), ".cache", "pdfreq-bench")
WORK = os.path.join(CACHE_ROOT, "compare")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_SRC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")
BENCHMARKS = ("olmocr", "odl", "doclaynet", "synthetic")
OLMOCR_CATEGORIES = ("headers_footers", "multi_column", "long_tiny_text")

SYSTEMS: dict[str, tuple[str, str, str]] = {
    "LiteParse": ("liteparse", "liteparse", "default"),
    "LiteParse, furniture kept": ("liteparse", "liteparse", "furniture_kept"),
    "opendataloader-pdf": ("opendataloader", "opendataloader", "default"),
    "opendataloader-pdf, furniture kept": ("opendataloader", "opendataloader", "furniture_kept"),
    "EdgeParse": ("edgeparse", "edgeparse", "default"),
    "Kreuzberg": ("kreuzberg", "kreuzberg", "default"),
    "Kreuzberg, furniture kept": ("kreuzberg", "kreuzberg", "furniture_kept"),
    "pymupdf4llm": ("pymupdf", "pymupdf4llm", "default"),
    "pymupdf4llm, furniture dropped": ("pymupdf", "pymupdf4llm", "furniture_dropped"),
    "pymupdf4llm, layout off": ("pymupdf", "pymupdf4llm", "layout_off"),
    "docling, Tesseract OCR": ("docling", "docling", "tesseract_ocr"),
}
REPRODUCTION: dict[str, tuple[str, str, str]] = {
    "LiteParse 2.14.6, OCR off": ("r_liteparse", "liteparse", "ocr_off"),
    "opendataloader-pdf 2.5.7": ("r_opendataloader", "opendataloader", "default"),
    "pymupdf4llm 1.28.2, layout on, OCR off": ("r_pymupdf", "pymupdf4llm", "ocr_off"),
    "pymupdf4llm 1.28.2, layout off": ("r_pymupdf", "pymupdf4llm", "layout_off_ocr_off"),
}
PUBLISHED_OLMOCR: dict[str, dict[str, float]] = {
    "LiteParse 2.14.6, OCR off": {
        "headers_footers": 55.8,
        "multi_column": 66.3,
        "long_tiny_text": 29.2,
    },
    "opendataloader-pdf 2.5.7": {
        "headers_footers": 36.6,
        "multi_column": 63.7,
        "long_tiny_text": 34.8,
    },
    "pymupdf4llm 1.28.2, layout on, OCR off": {
        "headers_footers": 37.6,
        "multi_column": 66.6,
        "long_tiny_text": 33.7,
    },
    "pymupdf4llm 1.28.2, layout off": {
        "headers_footers": 41.3,
        "multi_column": 59.3,
        "long_tiny_text": 36.0,
    },
}
PUBLISHED_MODELS_OLMOCR: dict[str, dict[str, float]] = {
    "Chandra OCR 0.1.0": {"headers_footers": 90.8, "multi_column": 81.2, "long_tiny_text": 92.3},
    "Infinity-Parser 7B": {"headers_footers": 88.7, "multi_column": 84.2, "long_tiny_text": 86.4},
    "olmOCR v0.4.0": {"headers_footers": 96.1, "multi_column": 83.7, "long_tiny_text": 81.9},
    "PaddleOCR-VL": {"headers_footers": 97.0, "multi_column": 79.9, "long_tiny_text": 85.7},
    "Marker 1.10.1": {"headers_footers": 86.6, "multi_column": 80.0, "long_tiny_text": 85.7},
    "MinerU 2.5.4": {"headers_footers": 96.6, "multi_column": 78.2, "long_tiny_text": 83.5},
    "DeepSeek-OCR": {"headers_footers": 96.1, "multi_column": 66.4, "long_tiny_text": 79.4},
    "Mistral OCR API": {"headers_footers": 93.6, "multi_column": 71.3, "long_tiny_text": 77.1},
}
PUBLISHED_MODELS_SOURCE = (
    "allenai/olmocr README, commit f7cfe4c (2026-03-25): all pages, official scorer, GPU runs by "
    "their authors; not measured here"
)
BASELINES = ("pypdfium2 text", "pdfminer.six", "pypdf")
PDFREQ = "pdfreq"
KEPT = ", furniture kept"


def slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def _bench_dir(bench: str) -> str:
    return os.path.join(WORK, bench)


def _out_dir(bench: str, label: str) -> str:
    return os.path.join(_bench_dir(bench), "out", slug(label))


def _load(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _dump(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def items(bench: str) -> list[dict[str, Any]]:
    return list(_load(os.path.join(_bench_dir(bench), "items.json")))


def _register(bench: str, label: str) -> None:
    path = os.path.join(_bench_dir(bench), "labels.json")
    labels = _load(path) if os.path.exists(path) else {}
    labels[slug(label)] = label
    _dump(labels, path)


def labels(bench: str) -> list[str]:
    path = os.path.join(_bench_dir(bench), "labels.json")
    found = _load(path) if os.path.exists(path) else {}
    return [
        lab
        for s, lab in sorted(found.items())
        if os.path.isdir(os.path.join(_bench_dir(bench), "out", s))
    ]


def _page_count(path: str) -> int:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(path)
    try:
        return len(doc)
    finally:
        doc.close()


def prepare(bench: str, odl_bench: str | None = None) -> int:
    """Write the PDFs (where they are derived), the item list and the truth for one benchmark."""
    base = _bench_dir(bench)
    pdf_dir = os.path.join(base, "pdfs")
    os.makedirs(pdf_dir, exist_ok=True)
    out: list[dict[str, Any]] = []
    if bench == "olmocr":
        from pdfreq_bench import olmocr

        for p in sorted({t.pdf for t in olmocr.checks()}):
            out.append(
                {"id": p[: -len(".pdf")], "pdf": os.path.join(olmocr.CACHE, "pdfs", p), "pages": 1}
            )
    elif bench == "odl":
        if not odl_bench:
            raise SystemExit("--odl-bench DIR is needed (a clone of opendataloader-bench)")
        for path in sorted(glob.glob(os.path.join(odl_bench, "pdfs", "*.pdf"))):
            stem = os.path.splitext(os.path.basename(path))[0]
            out.append({"id": stem, "pdf": os.path.abspath(path), "pages": _page_count(path)})
    elif bench == "doclaynet":
        from pdfreq_bench import doclaynet as dl

        placeholder = re.compile(r"GLYPH<[^>]*>")
        groups = dl.documents(p for p in dl.pages() if dl.half(p.filename) == "heldout")
        truth = []
        for k, group in enumerate(groups):
            ident = f"{k:03d}"
            path = os.path.join(pdf_dir, ident + ".pdf")
            with open(path, "wb") as fh:
                fh.write(dl.merge(group) if len(group) > 1 else group[0].pdf)
            out.append({"id": ident, "pdf": path, "pages": len(group)})
            truth.append(
                {
                    "id": ident,
                    "category": group[0].category,
                    "pages": [
                        [[e.label, list(e.box), placeholder.sub(" ", e.text)] for e in p.elements]
                        for p in group
                    ],
                }
            )
        _dump(truth, os.path.join(base, "truth.json"))
    elif bench == "synthetic":
        from pdfreq_bench import synthetic

        truth = []
        for k, doc in enumerate(synthetic.suite(28, seed=2026, n_pages=4)):
            ident = f"{k:02d}-{doc.language}"
            path = os.path.join(pdf_dir, ident + ".pdf")
            with open(path, "wb") as fh:
                fh.write(doc.pdf)
            out.append({"id": ident, "pdf": path, "pages": doc.pages})
            truth.append(
                {
                    "id": ident,
                    "language": doc.language,
                    "tokens": [[t.text, t.role] for t in doc.tokens],
                }
            )
        _dump(truth, os.path.join(base, "truth.json"))
    else:
        raise SystemExit(f"unknown benchmark {bench}")
    _dump(out, os.path.join(base, "items.json"))
    return len(out)


def _done(out: str) -> set[str]:
    path = os.path.join(out, "timing.jsonl")
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {json.loads(line)["id"] for line in fh if line.strip()}


def _read_current(path: str) -> dict[str, Any] | None:
    try:
        return dict(_load(path))
    except (OSError, ValueError):
        return None


def _fail(dirs: Sequence[str], item: dict[str, Any], reason: str) -> None:
    for d in dirs:
        path = os.path.join(d, item["id"] + ".md")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("")
        record = {
            "id": item["id"],
            "pages": int(item.get("pages", 1)),
            "seconds": None,
            "cpu": None,
            "first": False,
            "setup": 0.0,
            "error": reason,
        }
        with open(os.path.join(d, "timing.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


def supervise(
    cmd: list[str],
    job: dict[str, Any],
    job_path: str,
    env: dict[str, str],
    per_page: float = 60.0,
    minimum: float = 300.0,
) -> None:
    """Run ``cmd`` until every item has output; a hang or crash fails the item(s) being converted."""
    out = job["out"]
    dirs = [out] + ([job["out_kept"]] if "out_kept" in job else [])
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    by_id = {it["id"]: it for it in job["items"]}
    stalls = 0
    log_path = os.path.join(out, "runner.log")
    while True:
        done = _done(out)
        if all(i in done for i in by_id):
            return
        _dump(job, job_path)
        cur_path = os.path.join(out, "current.json")
        if os.path.exists(cur_path):
            os.remove(cur_path)
        reason = None
        with open(log_path, "a", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                time.sleep(1.0)
                cur = _read_current(cur_path)
                if cur is None:
                    continue
                pages = sum(int(by_id[i].get("pages", 1)) for i in cur["ids"] if i in by_id)
                if time.time() - float(cur["started"]) > max(minimum, per_page * pages):
                    proc.kill()
                    proc.wait()
                    reason = "timeout"
                    break
        if reason is None and proc.returncode != 0:
            reason = f"exit code {proc.returncode}"
        after = _done(out)
        if reason is None and len(after) > len(done):
            stalls = 0
            continue
        cur = _read_current(cur_path)
        blamed = [i for i in (cur["ids"] if cur else []) if i not in after]
        if len(blamed) > 1 and int(job.get("batch", 1)) > 1:
            job["batch"] = 1
            continue
        if not blamed:
            stalls += 1
            if stalls > 2:
                raise RuntimeError(f"runner makes no progress; see {log_path}")
            continue
        for i in blamed:
            _fail(dirs, by_id[i], reason or "no output")


def _run_baseline(label: str, todo: list[dict[str, Any]], out: str) -> None:
    from pdfreq_bench.extract import run_pdfium, run_pdfminer, run_pypdf

    fn = {"pypdfium2 text": run_pdfium, "pdfminer.six": run_pdfminer, "pypdf": run_pypdf}[label]
    os.makedirs(out, exist_ok=True)
    done = _done(out)
    first = True
    for it in todo:
        if it["id"] in done:
            continue
        with open(it["pdf"], "rb") as fh:
            pdf = fh.read()
        w0, c0 = time.perf_counter(), time.process_time()
        error = None
        try:
            result = fn(pdf)
            text = "\n\n".join(result.texts) if result is not None else ""
        except Exception as exc:
            text, error = "", f"{type(exc).__name__}: {exc}"[:300]
        record = {
            "id": it["id"],
            "pages": int(it.get("pages", 1)),
            "seconds": time.perf_counter() - w0,
            "cpu": time.process_time() - c0,
            "first": first,
            "setup": 0.0,
            "error": error,
        }
        path = os.path.join(out, it["id"] + ".md")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        with open(os.path.join(out, "timing.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        first = False


def run(
    bench: str,
    label: str,
    envs: str,
    pdfreq_src: str | None = None,
    batch: int = 20,
) -> None:
    """Convert every item of ``bench`` with the system named ``label``."""
    todo = items(bench)
    out = _out_dir(bench, label)
    job_path = os.path.join(_bench_dir(bench), "jobs", slug(label) + ".json")
    env = dict(os.environ)
    if label == PDFREQ or label.startswith(PDFREQ + " @"):
        src = REPO_SRC if label == PDFREQ else pdfreq_src
        if not src:
            raise SystemExit(
                f"{label} needs --pdfreq-src pointing at that checkout's src directory"
            )
        kept = _out_dir(bench, label + KEPT)
        _register(bench, label)
        _register(bench, label + KEPT)
        env["PYTHONPATH"] = os.pathsep.join([src, os.path.dirname(HERE)])
        own = {"items": todo, "out": out, "out_kept": kept}
        supervise(
            [sys.executable, "-m", "pdfreq_bench.pdfreq_runner", job_path], own, job_path, env
        )
        return
    _register(bench, label)
    if label in BASELINES:
        _run_baseline(label, todo, out)
        return
    spec = SYSTEMS.get(label) or REPRODUCTION.get(label)
    if spec is None:
        raise SystemExit(f"unknown system {label!r}")
    env_name, system, variant = spec
    python = os.path.join(envs, env_name, "bin", "python")
    if not os.path.exists(python):
        raise SystemExit(f"no environment for {label}: {python} is missing")
    job: dict[str, Any] = {
        "system": system,
        "variant": variant,
        "out": out,
        "items": todo,
        "batch": batch,
    }
    supervise([python, "-I", os.path.join(HERE, "runners.py"), job_path], job, job_path, env)


def outputs(bench: str, label: str) -> dict[str, str]:
    out = _out_dir(bench, label)
    texts = {}
    for it in items(bench):
        path = os.path.join(out, it["id"] + ".md")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                texts[it["id"]] = fh.read()
    return texts


def timings(bench: str, label: str) -> list[dict[str, Any]]:
    path = os.path.join(_out_dir(bench, label), "timing.jsonl")
    if not os.path.exists(path):
        return []
    seen: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                seen.setdefault(r["id"], r)
    return list(seen.values())


def _failures(bench: str, label: str) -> dict[str, Any]:
    t = timings(bench, label)
    errors = [r for r in t if r.get("error")]
    kinds: dict[str, int] = defaultdict(int)
    for r in errors:
        kinds[str(r["error"]).split(":")[0]] += 1
    expected = len(items(bench))
    return {
        "documents": len(t),
        "missing": expected - len(t),
        "failed": len(errors),
        "kinds": dict(kinds),
    }


def _mean(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


Stat = Callable[[Sequence[dict[str, Any]]], "float | None"]


def _mean_of(key: str) -> Stat:
    def f(rows: Sequence[dict[str, Any]]) -> float | None:
        return _mean(rows, key)

    return f


def _ratio_of(num: str, den: str) -> Stat:
    from pdfreq_bench.textscore import ratio

    def f(rows: Sequence[dict[str, Any]]) -> float | None:
        return ratio(rows, num, den)

    return f


def _interval(
    stat: Callable[[Sequence[dict[str, Any]]], float | None],
    rows: Sequence[dict[str, Any]],
    other: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from pdfreq_bench.textscore import bootstrap

    point, lo, hi = bootstrap(rows, stat, other)
    return {"value": point, "ci": [lo, hi]}


def _paired(
    stat: Callable[[Sequence[dict[str, Any]]], float | None],
    rows: dict[str, list[dict[str, Any]]],
    reference: str,
) -> dict[str, Any]:
    if reference not in rows:
        return {}
    out = {}
    for label, r in rows.items():
        if label == reference:
            continue
        d = _interval(stat, rows[reference], r)
        lo, hi = d["ci"]
        d["verdict"] = (
            "pdfreq higher"
            if lo is not None and lo > 0
            else "pdfreq lower"
            if hi is not None and hi < 0
            else "no clear difference"
        )
        out[label] = d
    return out


def score_olmocr() -> dict[str, Any]:
    from pdfreq_bench import olmocr

    tests = olmocr.checks()
    by_pdf: dict[str, list[Any]] = defaultdict(list)
    for t in tests:
        by_pdf[t.pdf[: -len(".pdf")]].append(t)
    flag_path = os.path.join(_bench_dir("olmocr"), "text_layer.json")
    if os.path.exists(flag_path):
        flags = _load(flag_path)
    else:
        flags = {}
        for it in items("olmocr"):
            with open(it["pdf"], "rb") as fh:
                flags[it["id"]] = olmocr._has_text(fh.read())
        _dump(flags, flag_path)
    ids = sorted(by_pdf)
    rows: dict[str, list[dict[str, Any]]] = {}
    for label in labels("olmocr"):
        texts = outputs("olmocr", label)
        per = []
        for pdf in ids:
            text = texts.get(pdf, "")
            r: dict[str, Any] = {"text_layer": bool(flags.get(pdf, False))}
            for t in by_pdf[pdf]:
                r[f"{t.category}_tests"] = r.get(f"{t.category}_tests", 0) + 1
                r[f"{t.category}_pass"] = r.get(f"{t.category}_pass", 0) + int(t.run(text))
                r[f"{t.category}_official"] = r.get(f"{t.category}_official", 0) + int(
                    t.run(text, official=True)
                )
            per.append(r)
        rows[label] = per

    def rate(
        cat: str, only_text: bool, kind: str = "pass"
    ) -> Callable[[Sequence[dict[str, Any]]], float | None]:
        def f(rs: Sequence[dict[str, Any]]) -> float | None:
            sel = [r for r in rs if r["text_layer"] or not only_text]
            n = sum(r.get(f"{cat}_tests", 0) for r in sel)
            return 100.0 * sum(r.get(f"{cat}_{kind}", 0) for r in sel) / n if n else None

        return f

    table: dict[str, Any] = {}
    for label, per in rows.items():
        table[label] = {
            "failures": _failures("olmocr", label),
            **{
                cat: {
                    "all_pages": _interval(rate(cat, False), per),
                    "text_layer_pages": _interval(rate(cat, True), per),
                    "all_pages_official": _interval(rate(cat, False, "official"), per),
                    "text_layer_pages_official": _interval(rate(cat, True, "official"), per),
                }
                for cat in OLMOCR_CATEGORIES
            },
        }
    reproduction = {}
    for label, published in PUBLISHED_OLMOCR.items():
        if label in table:
            reproduction[label] = {
                cat: {
                    "published": published[cat],
                    "measured": table[label][cat]["all_pages_official"]["value"],
                }
                for cat in OLMOCR_CATEGORIES
            }
    return {
        "benchmark": "olmOCR-bench (headers_footers, multi_column, long_tiny_text)",
        "pdfs": len(ids),
        "pdfs_with_text_layer": sum(1 for p in ids if flags.get(p)),
        "tests": {c: sum(1 for t in tests if t.category == c) for c in OLMOCR_CATEGORIES},
        "tests_on_text_layer_pages": {
            c: sum(1 for t in tests if t.category == c and flags.get(t.pdf[: -len(".pdf")]))
            for c in OLMOCR_CATEGORIES
        },
        "systems": table,
        "paired_vs_pdfreq": {
            cat: {
                "all_pages": _paired(rate(cat, False), rows, PDFREQ),
                "text_layer_pages": _paired(rate(cat, True), rows, PDFREQ),
            }
            for cat in OLMOCR_CATEGORIES
        },
        "reproduction": reproduction,
        "published_models": {"source": PUBLISHED_MODELS_SOURCE, "systems": PUBLISHED_MODELS_OLMOCR},
    }


def score_odl(odl_bench: str) -> dict[str, Any]:
    from pdfreq_bench import odlbench

    gt = odlbench.ground_truth(odl_bench)
    ids = sorted(gt)
    with_table = {i for i in ids if "<table" in odlbench.html_tables(gt[i]).lower()}
    rows: dict[str, list[dict[str, Any]]] = {}
    teds: dict[str, dict[str, Any]] = {}
    versions: dict[str, str] = {}
    for engine in sorted(os.listdir(os.path.join(odl_bench, "prediction"))):
        md_dir = os.path.join(odl_bench, "prediction", engine, "markdown")
        if not os.path.isdir(md_dir):
            continue
        summary = _load(os.path.join(odl_bench, "prediction", engine, "evaluation.json"))["summary"]
        label = f"published: {engine} {summary.get('engine_version', '')}".strip()
        preds = odlbench.read_outputs(md_dir, ids)
        rows[label] = [odlbench.score(gt[i], preds.get(i, "")) for i in ids]
        stored = odlbench.stored(odl_bench, engine)
        teds[label] = {i: stored.get(i, {}).get("teds") for i in ids}
        versions[label] = str(summary.get("engine_version", ""))
    for label in labels("odl"):
        texts = outputs("odl", label)
        rows[label] = [odlbench.score(gt[i], texts.get(i, "")) for i in ids]
        if label.startswith(PDFREQ):
            teds[label] = {i: (0.0 if i in with_table else None) for i in ids}
    for label, per in rows.items():
        t = teds.get(label)
        for i, r in zip(ids, per):
            if t is None:
                r["overall"] = None
                continue
            parts = [v for v in (r["nid"], t.get(i), r["mhs"]) if v is not None]
            r["overall"] = sum(parts) / len(parts) if parts else None
            r["teds"] = t.get(i)
    for per in rows.values():
        for i, r in zip(ids, per):
            r["nid_no_table"] = None if i in with_table else r["nid"]
    metrics = ("nid", "nid_s", "mhs", "mhs_s", "teds", "overall", "nid_no_table")
    table = {}
    for label, per in rows.items():
        entry: dict[str, Any] = {
            m: _interval(_mean_of(m), per)
            for m in metrics
            if any(r.get(m) is not None for r in per)
        }
        if not label.startswith("published"):
            entry["failures"] = _failures("odl", label)
        table[label] = entry
    return {
        "benchmark": "opendataloader-bench (DP-Bench, 200 pages)",
        "pages": len(ids),
        "pages_with_table": len(with_table),
        "pages_with_heading": sum(1 for r in rows[next(iter(rows))] if r["mhs"] is not None)
        if rows
        else 0,
        "systems": table,
        "paired_vs_pdfreq": {
            m: _paired(_mean_of(m), rows, PDFREQ) for m in ("nid", "nid_s", "mhs", "nid_no_table")
        },
        "exploratory": {
            "nid_no_table": "Added after results were seen: NID on pages whose ground truth has no table."
        },
    }


def score_doclaynet() -> dict[str, Any]:
    from pdfreq_bench.textscore import DOCLAYNET_RATIOS, doclaynet_counts

    truth = _load(os.path.join(_bench_dir("doclaynet"), "truth.json"))
    rows: dict[str, list[dict[str, Any]]] = {}
    for label in labels("doclaynet"):
        texts = outputs("doclaynet", label)
        rows[label] = [doclaynet_counts(d["pages"], texts.get(d["id"], "")) for d in truth]
    table = {}
    for label, per in rows.items():
        table[label] = {
            name: _interval(_ratio_of(num, den), per)
            for name, (num, den) in DOCLAYNET_RATIOS.items()
        }
        table[label]["failures"] = _failures("doclaynet", label)
    return {
        "benchmark": "DocLayNet v1.2 test, held-out half",
        "documents": len(truth),
        "pages": sum(len(d["pages"]) for d in truth),
        "systems": table,
        "paired_vs_pdfreq": {
            name: _paired(_ratio_of(num, den), rows, PDFREQ)
            for name, (num, den) in DOCLAYNET_RATIOS.items()
            if name != "pairs_found"
        },
        "speed": speed("doclaynet"),
    }


def score_synthetic() -> dict[str, Any]:
    from pdfreq_bench.textscore import SYNTHETIC_RATIOS, f1, synthetic_counts

    truth = _load(os.path.join(_bench_dir("synthetic"), "truth.json"))
    rows: dict[str, list[dict[str, Any]]] = {}
    for label in labels("synthetic"):
        texts = outputs("synthetic", label)
        rows[label] = [
            synthetic_counts([tuple(t) for t in d["tokens"]], texts.get(d["id"], "")) for d in truth
        ]

    def summed_f1(rs: Sequence[dict[str, Any]]) -> float | None:
        keys = ("truth", "predicted", "overlap")
        return f1({k: sum(r[k] for r in rs) for k in keys})

    table = {}
    for label, per in rows.items():
        entry = {
            name: _interval(_ratio_of(num, den), per)
            for name, (num, den) in SYNTHETIC_RATIOS.items()
        }
        entry["f1"] = _interval(summed_f1, per)
        entry["failures"] = _failures("synthetic", label)
        table[label] = entry
    return {
        "benchmark": "synthetic suite (28 documents, 28 languages, seed 2026)",
        "documents": len(truth),
        "systems": table,
        "paired_vs_pdfreq": {
            "f1": _paired(summed_f1, rows, PDFREQ),
            "count_exact": _paired(_ratio_of("types_exact", "types"), rows, PDFREQ),
            "reading_order": _paired(_ratio_of("order_in_place", "order_matched"), rows, PDFREQ),
        },
    }


def speed(bench: str) -> dict[str, Any]:
    out = {}
    for label in labels(bench):
        if label.endswith(KEPT) and label.startswith(PDFREQ):
            continue
        t = timings(bench, label)
        ok = [r for r in t if not r.get("error") and r.get("seconds") is not None]
        warm = [r for r in ok if not r.get("first")]
        pages = sum(int(r["pages"]) for r in warm)
        secs = sum(float(r["seconds"]) for r in warm)
        cpu = sum(float(r["cpu"] or 0.0) for r in warm)
        first = [r for r in ok if r.get("first")]
        out[label] = {
            "pages": pages,
            "seconds": secs,
            "pages_per_second": pages / secs if secs else None,
            "cpu_seconds": cpu,
            "cpu_per_wall": cpu / secs if secs else None,
            "first_document_seconds": [
                float(r["seconds"]) + float(r.get("setup") or 0.0) for r in first
            ],
            "failed": len(t) - len(ok),
        }
    return out


def score(bench: str, odl_bench: str | None = None) -> dict[str, Any]:
    if bench == "olmocr":
        result = score_olmocr()
    elif bench == "odl":
        if not odl_bench:
            raise SystemExit("--odl-bench DIR is needed")
        result = score_odl(odl_bench)
    elif bench == "doclaynet":
        result = score_doclaynet()
    elif bench == "synthetic":
        result = score_synthetic()
    else:
        raise SystemExit(f"unknown benchmark {bench}")
    _dump(result, os.path.join(WORK, "results", f"{bench}.json"))
    return result


def _cell(entry: dict[str, Any] | None, scale: float = 1.0, digits: int = 3) -> str:
    if not entry or entry.get("value") is None:
        return "–"
    v = entry["value"] * scale
    lo, hi = entry.get("ci") or [None, None]
    if lo is None or hi is None:
        return f"{v:.{digits}f}"
    return f"{v:.{digits}f} ({lo * scale:.{digits}f}–{hi * scale:.{digits}f})"


def _table(head: Sequence[str], body: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return lines


def report(results_dir: str = os.path.join(WORK, "results")) -> str:
    """Markdown tables of every scored benchmark, values with 95 % intervals."""
    out: list[str] = []

    def load(name: str) -> dict[str, Any] | None:
        path = os.path.join(results_dir, f"{name}.json")
        return _load(path) if os.path.exists(path) else None

    odl = load("odl")
    if odl:
        out += [f"### {odl['benchmark']}", ""]
        odl_keys = ("nid", "nid_s", "nid_no_table", "mhs", "overall")
        rows = sorted(
            odl["systems"].items(), key=lambda kv: -((kv[1].get("nid") or {}).get("value") or 0)
        )
        out += _table(
            ["System", "NID", "NID-S", "NID, pages without tables", "MHS", "Overall"],
            [[name] + [_cell(v.get(k)) for k in odl_keys] for name, v in rows],
        )
        out.append("")
    olm = load("olmocr")
    if olm:
        out += [f"### {olm['benchmark']}", ""]
        rows = sorted(
            olm["systems"].items(),
            key=lambda kv: (
                -sum(kv[1][c]["text_layer_pages"]["value"] or 0 for c in OLMOCR_CATEGORIES)
            ),
        )
        head = ["System"]
        for c in OLMOCR_CATEGORIES:
            head += [f"{c}, text layer", f"{c}, all pages"]
        body = []
        for name, v in rows:
            row = [name]
            for c in OLMOCR_CATEGORIES:
                row += [_cell(v[c]["text_layer_pages"], 1.0, 1), _cell(v[c]["all_pages"], 1.0, 1)]
            body.append(row)
        out += _table(head, body)
        if olm.get("reproduction"):
            out += ["", "Reproduction of LlamaIndex's published numbers (all pages):", ""]
            body = []
            for name, cats in olm["reproduction"].items():
                body.append(
                    [name]
                    + [
                        f"{cats[c]['published']:.1f} / {cats[c]['measured']:.1f}"
                        if cats[c]["measured"] is not None
                        else f"{cats[c]['published']:.1f} / –"
                        for c in OLMOCR_CATEGORIES
                    ]
                )
            out += _table(
                ["System", *(f"{c}: published / measured" for c in OLMOCR_CATEGORIES)], body
            )
        out.append("")
    dln = load("doclaynet")
    if dln:
        out += [f"### {dln['benchmark']} ({dln['documents']} documents, {dln['pages']} pages)", ""]
        dln_keys = ("body_recall", "precision", "furniture_leak", "box_integrity", "column_order")
        speed_of = dln.get("speed", {})
        rows = sorted(
            dln["systems"].items(),
            key=lambda kv: -((kv[1].get("box_integrity") or {}).get("value") or 0),
        )
        body = []
        for name, v in rows:
            sp = speed_of.get(name, {})
            pps = sp.get("pages_per_second")
            body.append(
                [name]
                + [_cell(v.get(k)) for k in dln_keys]
                + [
                    f"{pps:.1f}" if pps else "–",
                    f"{sp['cpu_per_wall']:.2f}" if sp.get("cpu_per_wall") else "–",
                ]
            )
        out += _table(
            [
                "System",
                "Body recall",
                "Precision",
                "Furniture leak",
                "Boxes whole",
                "Column order",
                "Pages/s",
                "CPU/wall",
            ],
            body,
        )
        out.append("")
    syn = load("synthetic")
    if syn:
        out += [f"### {syn['benchmark']}", ""]
        syn_keys = ("f1", "count_exact", "reading_order", "furniture_leak")
        rows = sorted(
            syn["systems"].items(), key=lambda kv: -((kv[1].get("f1") or {}).get("value") or 0)
        )
        out += _table(
            ["System", "Body word F1", "Exact counts", "Reading order", "Furniture leak"],
            [[name] + [_cell(v.get(k)) for k in syn_keys] for name, v in rows],
        )
        out.append("")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdfreq_bench.compare", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("bench", choices=BENCHMARKS)
    p.add_argument("--odl-bench")
    r = sub.add_parser("run")
    r.add_argument("bench", choices=BENCHMARKS)
    r.add_argument("systems", nargs="+")
    r.add_argument(
        "--envs", default=os.environ.get("PDFREQ_BENCH_ENVS", os.path.join(CACHE_ROOT, "envs"))
    )
    r.add_argument("--pdfreq-src")
    r.add_argument("--batch", type=int, default=20)
    s = sub.add_parser("score")
    s.add_argument("bench", choices=BENCHMARKS)
    s.add_argument("--odl-bench")
    m = sub.add_parser("report")
    m.add_argument("--results", default=os.path.join(WORK, "results"))
    args = ap.parse_args(argv)
    if args.command == "prepare":
        print(prepare(args.bench, args.odl_bench))
    elif args.command == "run":
        for label in args.systems:
            t0 = time.time()
            run(args.bench, label, args.envs, args.pdfreq_src, args.batch)
            print(f"{label}: {time.time() - t0:.0f} s", flush=True)
    elif args.command == "report":
        print(report(args.results))
    else:
        result = score(args.bench, args.odl_bench)
        print(json.dumps(result.get("systems", {}), indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
