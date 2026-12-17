from __future__ import annotations

import glob
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_GLOB_CHARS = re.compile(r"[*?\[]")
_PAGE_SPEC = re.compile(r"^\s*\d+(\s*-\s*\d*)?(\s*,\s*\d+(\s*-\s*\d*)?)*\s*$")


@dataclass(frozen=True)
class Job:
    """One document to extract: a path or in-memory bytes, plus an optional page selection."""

    name: str
    path: str | None
    data: bytes | None
    pages: Any = None

    def read(self) -> bytes:
        if self.data is not None:
            return self.data
        assert self.path is not None
        with open(self.path, "rb") as fh:
            return fh.read()

    @property
    def pages_key(self) -> str:
        if self.pages is None:
            return "all"
        if isinstance(self.pages, slice):
            return f"slice({self.pages.start},{self.pages.stop},{self.pages.step})"
        if isinstance(self.pages, str):
            return f"spec({self.pages})"
        return "list(" + ",".join(str(int(p)) for p in self.pages) + ")"


def digest_bytes(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=20).hexdigest()


def parse_page_spec(spec: str) -> list[int]:
    """Parse a 1-based, inclusive spec such as ``"1-3,7,10-"`` into 0-based page indices.

    An open range such as ``"10-"`` is returned with a trailing ``-1`` marker resolved later.
    """
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            start = int(a) - 1
            if b.strip():
                out.extend(range(start, int(b)))
            else:
                out.extend([start, -1])
        else:
            out.append(int(part) - 1)
    return out


def resolve_pages(pages: Any, total: int) -> list[int] | None:
    if pages is None:
        return None
    if isinstance(pages, slice):
        sel = list(range(total))[pages]
    elif isinstance(pages, str):
        raw = parse_page_spec(pages)
        sel = []
        i = 0
        while i < len(raw):
            if i + 1 < len(raw) and raw[i + 1] == -1:
                sel.extend(range(raw[i], total))
                i += 2
            else:
                sel.append(raw[i])
                i += 1
    elif isinstance(pages, int):
        sel = [pages]
    else:
        sel = [int(p) for p in pages]
    sel = [p + total if p < 0 else p for p in sel]
    return sorted({p for p in sel if 0 <= p < total})


def _is_page_selection(value: Any) -> bool:
    if isinstance(value, (range, slice)):
        return True
    if isinstance(value, int) and not isinstance(value, bool):
        return True
    if isinstance(value, str):
        return bool(_PAGE_SPEC.match(value))
    return bool(
        isinstance(value, (list, tuple))
        and value
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    )


def _expand_path(src: str, counter: list[int]) -> list[Job]:
    if _GLOB_CHARS.search(src) and not os.path.exists(src):
        matches = sorted(p for p in glob.glob(src, recursive=True) if os.path.isfile(p))
        return [Job(name=p, path=os.path.abspath(p), data=None) for p in matches]
    p = Path(src)
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() == ".pdf")
        return [Job(name=str(f), path=str(f.resolve()), data=None) for f in files]
    if p.is_file():
        return [Job(name=src, path=str(p.resolve()), data=None)]
    raise FileNotFoundError(f"no such file, directory or glob match: {src}")


def expand_sources(sources: Any) -> list[Job]:
    """Turn paths, directories, globs, bytes, file-like objects and ``(source, pages)`` pairs
    into a flat list of jobs, in the order given."""
    counter = [0]
    out: list[Job] = []

    def visit(src: Any, pages: Any = None) -> None:
        if isinstance(src, (str, os.PathLike)):
            jobs = _expand_path(os.fspath(src), counter)
            out.extend(Job(j.name, j.path, j.data, pages) for j in jobs)
        elif isinstance(src, (bytes, bytearray, memoryview)):
            out.append(Job(name=f"<bytes:{counter[0]}>", path=None, data=bytes(src), pages=pages))
            counter[0] += 1
        elif hasattr(src, "read"):
            data = src.read()
            if isinstance(data, str):
                raise TypeError("file-like sources must be opened in binary mode")
            raw_name = getattr(src, "name", None)
            name = (
                os.fspath(raw_name)
                if isinstance(raw_name, (str, os.PathLike))
                else f"<stream:{counter[0]}>"
            )
            counter[0] += 1
            out.append(Job(name=str(name), path=None, data=bytes(data), pages=pages))
        elif isinstance(src, tuple) and len(src) == 2 and _is_page_selection(src[1]):
            inner, sel = src
            if isinstance(sel, range):
                sel = list(sel)
            visit(inner, sel)
        elif isinstance(src, (list, tuple)) or hasattr(src, "__iter__"):
            for item in src:
                visit(item, pages)
        else:
            raise TypeError(f"unsupported source type {type(src).__name__}")

    visit(sources)
    return out
