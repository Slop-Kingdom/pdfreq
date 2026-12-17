from __future__ import annotations

import dataclasses
import multiprocessing
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from pdfreq import cache as _cache
from pdfreq.config import ExtractConfig, TokenizerConfig, fingerprint, to_jsonable
from pdfreq.corpus import Corpus
from pdfreq.extract import DocData, extract_document, replace_meta
from pdfreq.heuristics import LayoutConfig
from pdfreq.sources import Job, digest_bytes, expand_sources


def _needs_ocr(doc: DocData) -> bool:
    return bool((doc.pages["nchars"] == 0).any())


def process_job(job: Job, cfg: ExtractConfig, cache_root: str | None) -> DocData:
    """Extract one job, consulting the cache. Runs in the calling process or a pool worker."""
    data = job.read()
    digest = digest_bytes(data)
    fp = fingerprint(cfg)
    key = None
    root = Path(cache_root) if cache_root else None
    if root is not None and fp is not None:
        key = _cache.cache_key(digest, fp, job.pages_key)
        hit = _cache.get(root, key)
        if hit is not None:
            return dataclasses.replace(hit, name=job.name, path=job.path)
    doc = extract_document(data, job.name, job.path, digest, cfg, job.pages)
    if cfg.ocr:
        force = cfg.ocr == "force"
        if force or _needs_ocr(doc):
            from pdfreq.ocr import run_ocrmypdf

            ocred = run_ocrmypdf(data, cfg.ocr_languages or cfg.tokenizer.lang, force=force)
            doc = extract_document(ocred, job.name, job.path, digest, cfg, job.pages)
            doc = replace_meta(doc, ocr=True)
    if root is not None and key is not None:
        _cache.put(root, key, doc)
    doc.meta["cache_hit"] = False
    return doc


def build_config(
    sections: Any = "auto",
    tokenizer: Any = None,
    layout: Any = None,
    lang: str | None = None,
    lemmatizer: Any = None,
    ocr: bool | str = False,
    password: str | None = None,
    ocr_languages: str | None = None,
    **tokenizer_options: Any,
) -> ExtractConfig:
    if isinstance(tokenizer, TokenizerConfig):
        tcfg = tokenizer
    elif tokenizer is None:
        tcfg = TokenizerConfig()
    elif callable(tokenizer):
        tcfg = TokenizerConfig(tokenizer=tokenizer)
    else:
        raise TypeError("tokenizer must be a TokenizerConfig, a callable returning spans, or None")
    updates = dict(tokenizer_options)
    if lang is not None:
        updates["lang"] = lang
    if lemmatizer is not None:
        updates["lemmatizer"] = lemmatizer
    if updates:
        names = {f.name for f in dataclasses.fields(TokenizerConfig)}
        unknown = set(updates) - names
        if unknown:
            raise TypeError(f"unknown option(s): {', '.join(sorted(unknown))}")
        if "extra_abbreviations" in updates:
            updates["extra_abbreviations"] = tuple(updates["extra_abbreviations"])
        tcfg = dataclasses.replace(tcfg, **updates)
    if layout is None:
        lcfg = LayoutConfig()
    elif isinstance(layout, LayoutConfig):
        lcfg = layout
    elif isinstance(layout, dict):
        lcfg = LayoutConfig(**layout)
    else:
        raise TypeError("layout must be a LayoutConfig, a dict of its fields, or None")
    if ocr not in (False, True, "force"):
        raise ValueError("ocr must be False, True or 'force'")
    return ExtractConfig(
        tokenizer=tcfg,
        layout=lcfg,
        sections=sections,
        ocr=ocr,
        ocr_languages=ocr_languages,
        password=password,
    )


def load(
    sources: Any,
    *,
    sections: Any = "auto",
    workers: int | None = 1,
    tokenizer: Any = None,
    layout: Any = None,
    lang: str | None = None,
    lemmatizer: Any = None,
    cache: bool | str | os.PathLike[str] = True,
    ocr: bool | str = False,
    ocr_languages: str | None = None,
    password: str | None = None,
    **tokenizer_options: Any,
) -> Corpus:
    """Extract one or many PDFs into a :class:`Corpus`.

    ``sources``: paths, directories (searched recursively for ``*.pdf``), glob patterns, bytes,
    binary file objects, ``(source, pages)`` pairs (0-based indices, a ``range``/``slice`` or a
    1-based spec such as ``"1-5,9"``), or a list mixing these.
    ``sections``: ``"auto"`` (outline, else headings), ``"outline"``, ``"headings"``, ``"none"``,
    a list of ``(title, page[, y[, depth]])`` entries (0-based pages), or a callable.
    ``workers``: number of processes; PDFium is not thread-safe so parallelism is process based.
    ``lang``: ISO 639-1 code, or ``"auto"`` (default) to detect each document's language.
    ``cache``: True (user cache dir), False, or a directory. ``ocr``: False, True (pages without a
    text layer, via ocrmypdf) or ``"force"``; ``ocr_languages`` picks Tesseract languages such as
    ``"en+fr"`` (default: ``lang`` when set, else Tesseract's default). Extra keyword arguments set
    :class:`TokenizerConfig` fields, e.g. ``keep_numbers=True``.
    """
    cfg = build_config(
        sections,
        tokenizer,
        layout,
        lang,
        lemmatizer,
        ocr,
        password,
        ocr_languages,
        **tokenizer_options,
    )
    jobs = expand_sources(sources)
    root = _cache.resolve_cache_dir(cache)
    root_s = str(root) if root is not None else None
    n_workers = _worker_count(workers, len(jobs))
    if n_workers <= 1 or len(jobs) <= 1:
        docs = [process_job(j, cfg, root_s) for j in jobs]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            docs = list(
                ex.map(process_job, jobs, _repeat(cfg, len(jobs)), _repeat(root_s, len(jobs)))
            )
    return Corpus.from_documents(
        docs, config=to_jsonable(cfg), count_header_footer=cfg.tokenizer.count_header_footer
    )


def _repeat(value: Any, n: int) -> Iterable[Any]:
    return [value] * n


def _worker_count(workers: int | None, n_jobs: int) -> int:
    if workers is None or workers == 0:
        workers = os.cpu_count() or 1
    if workers < 0:
        workers = max((os.cpu_count() or 1) + 1 + workers, 1)
    return max(1, min(int(workers), max(n_jobs, 1)))
