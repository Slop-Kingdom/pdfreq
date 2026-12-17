"""Corpus persistence: a directory or zip with ``arrays.npz`` and ``corpus.json``; Parquet export."""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from pdfreq._compat import require
from pdfreq._version import __version__
from pdfreq.table import Table
from pdfreq.vocab import Vocabulary

if TYPE_CHECKING:
    from pdfreq.corpus import Corpus

FORMAT = 1
_TABLES = ("lines", "pages", "sections", "images", "fonts")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _split_table(
    prefix: str, table: Table, arrays: dict[str, np.ndarray], strings: dict[str, list[Any]]
) -> None:
    for col in table.columns:
        values = table[col]
        if values.dtype == object:
            strings[f"{prefix}/{col}"] = [None if v is None else str(v) for v in values.tolist()]
        else:
            arrays[f"{prefix}/{col}"] = values


def _payload(corpus: Corpus) -> tuple[bytes, bytes]:
    arrays: dict[str, np.ndarray] = {}
    strings: dict[str, list[Any]] = {}
    for k, v in corpus._tok.items():
        arrays[f"tokens/{k}"] = v
    for name in _TABLES:
        _split_table(name, getattr(corpus, f"_{name}"), arrays, strings)
    for k, v in corpus._starts.items():
        arrays[f"starts/{k}"] = v
    docs = []
    for d in corpus._docs:
        dd = {k: v for k, v in d.items() if k != "fonts"}
        dd["fonts"] = [int(x) for x in np.asarray(d["fonts"]).tolist()]
        docs.append(dd)
    meta = {
        "format": FORMAT,
        "pdfreq_version": __version__,
        "config": corpus._config,
        "count_header_footer": corpus._count_header_footer,
        "vocab": {k: v.terms for k, v in corpus._vocabs.items()},
        "strings": strings,
        "table_columns": {name: getattr(corpus, f"_{name}").columns for name in _TABLES},
        "documents": docs,
    }
    buf = io.BytesIO()
    np.savez_compressed(buf, **cast(dict[str, Any], arrays))
    return buf.getvalue(), json.dumps(_jsonable(meta), ensure_ascii=False).encode("utf-8")


def save_corpus(corpus: Corpus, path: str | os.PathLike[str], zip: bool | None = None) -> str:
    target = Path(os.fspath(path))
    if zip is None:
        zip = target.suffix.lower() in (".zip", ".pdfreq")
    arrays, meta = _payload(corpus)
    if zip:
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("arrays.npz", arrays, compress_type=zipfile.ZIP_STORED)
            zf.writestr("corpus.json", meta)
    else:
        target.mkdir(parents=True, exist_ok=True)
        (target / "arrays.npz").write_bytes(arrays)
        (target / "corpus.json").write_bytes(meta)
    return str(target)


def load_corpus(path: str | os.PathLike[str]) -> Corpus:
    from pdfreq.corpus import Corpus

    src = Path(os.fspath(path))
    if src.is_dir():
        arrays_bytes = (src / "arrays.npz").read_bytes()
        meta = json.loads((src / "corpus.json").read_text(encoding="utf-8"))
    elif zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as zf:
            arrays_bytes = zf.read("arrays.npz")
            meta = json.loads(zf.read("corpus.json").decode("utf-8"))
    else:
        raise FileNotFoundError(f"not a saved pdfreq corpus: {src}")
    if int(meta.get("format", 0)) > FORMAT:
        raise ValueError(
            f"corpus format {meta['format']} is newer than this pdfreq ({__version__}) supports"
        )
    with np.load(io.BytesIO(arrays_bytes), allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    corpus = Corpus()
    corpus._config = meta.get("config", {})
    corpus._count_header_footer = bool(meta.get("count_header_footer", False))
    corpus._vocabs = {k: Vocabulary(v, name=k) for k, v in meta["vocab"].items()}
    corpus._tok = {k.split("/", 1)[1]: v for k, v in arrays.items() if k.startswith("tokens/")}
    corpus._starts = {k.split("/", 1)[1]: v for k, v in arrays.items() if k.startswith("starts/")}
    strings = meta.get("strings", {})
    for name in _TABLES:
        cols: dict[str, Any] = {}
        for col in meta["table_columns"][name]:
            key = f"{name}/{col}"
            if key in arrays:
                cols[col] = arrays[key]
            else:
                cols[col] = np.asarray(strings.get(key, []), dtype=object)
        setattr(corpus, f"_{name}", Table(cols))
    docs = []
    for d in meta["documents"]:
        d = dict(d)
        d["fonts"] = np.asarray(d.get("fonts", []), dtype=np.int32)
        docs.append(d)
    corpus._docs = docs
    return corpus


def write_parquet(corpus: Corpus, directory: str | os.PathLike[str]) -> list[str]:
    pa = require("pyarrow", "arrow", "to_parquet()")
    pq = require("pyarrow.parquet", "arrow", "to_parquet()")
    out = Path(os.fspath(directory))
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def write(name: str, table: Any) -> None:
        p = out / f"{name}.parquet"
        pq.write_table(table, p)
        written.append(str(p))

    write("tokens", corpus.tokens().table().to_arrow())
    for level, vocab in corpus._vocabs.items():
        write(
            f"vocab_{level}",
            pa.table(
                {
                    "id": pa.array(np.arange(len(vocab), dtype=np.int64)),
                    "term": pa.array(vocab.terms, type=pa.string()),
                }
            ),
        )
    for by in ("document", "page", "section", "paragraph", "line", "sentence"):
        write(f"segments_{by}", corpus.segment_table(by).to_arrow())
    write("lines", corpus.lines.to_arrow())
    write("fonts", corpus.fonts.to_arrow())
    write("images", corpus.images.to_arrow())
    docs = Table(
        {
            "doc": np.arange(len(corpus._docs), dtype=np.int32),
            "name": np.asarray([d["name"] for d in corpus._docs], dtype=object),
            "path": np.asarray([d["path"] or "" for d in corpus._docs], dtype=object),
            "digest": np.asarray([d["digest"] for d in corpus._docs], dtype=object),
            "metadata": np.asarray(
                [json.dumps(_jsonable(d["meta"]), ensure_ascii=False) for d in corpus._docs],
                dtype=object,
            ),
        }
    )
    write("documents", docs.to_arrow())
    page_text = Table(
        {
            "doc": np.asarray(
                [i for i, d in enumerate(corpus._docs) for _ in d["page_text"]], dtype=np.int32
            ),
            "page": np.asarray(
                [p for d in corpus._docs for p in d["page_numbers"]], dtype=np.int32
            ),
            "text": np.asarray([t for d in corpus._docs for t in d["page_text"]], dtype=object),
        }
    )
    write("page_text", page_text.to_arrow())
    return written
