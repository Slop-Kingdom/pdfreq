"""On-disk extraction cache keyed on file content, extraction config and pdfreq version."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np

from pdfreq._version import __version__
from pdfreq.extract import DocData, docdata_arrays, docdata_from, docdata_json


def default_cache_dir() -> Path:
    """``$PDFREQ_CACHE_DIR``, else the platform's user cache directory plus ``pdfreq``."""
    env = os.environ.get("PDFREQ_CACHE_DIR")
    if env:
        return Path(env)
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local"
        )
        return Path(base) / "pdfreq" / "Cache"
    if sys.platform == "darwin":
        return Path(os.path.expanduser("~")) / "Library" / "Caches" / "pdfreq"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg and os.path.isabs(xdg) else Path(os.path.expanduser("~")) / ".cache"
    return base / "pdfreq"


def resolve_cache_dir(cache: Any) -> Path | None:
    if cache is None or cache is False:
        return None
    if cache is True:
        return default_cache_dir()
    return Path(os.fspath(cache))


def cache_key(digest: str, config_fp: str, pages_key: str, extra: str = "") -> str:
    payload = f"{digest}|{config_fp}|{pages_key}|{extra}|{__version__}"
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=20).hexdigest()


def _paths(root: Path, key: str) -> tuple[Path, Path]:
    d = root / key[:2]
    return d / f"{key}.npz", d / f"{key}.json"


def get(root: Path, key: str) -> DocData | None:
    npz, js = _paths(root, key)
    if not npz.is_file() or not js.is_file():
        return None
    try:
        with np.load(npz, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        meta = json.loads(js.read_text(encoding="utf-8"))
        doc = docdata_from(arrays, meta)
    except Exception:
        return None
    doc.meta["cache_hit"] = True
    return doc


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def put(root: Path, key: str, doc: DocData) -> None:
    npz, js = _paths(root, key)
    buf = io.BytesIO()
    np.savez_compressed(buf, **cast(dict[str, Any], docdata_arrays(doc)))
    payload = docdata_json(doc)
    payload["meta"] = {k: v for k, v in payload["meta"].items() if k != "cache_hit"}
    try:
        _atomic_write(npz, buf.getvalue())
        _atomic_write(js, json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    except OSError:
        pass


def clear(root: Path | None = None) -> int:
    """Delete every cached extraction under ``root`` (default cache dir); returns files removed."""
    root = root or default_cache_dir()
    removed = 0
    if not root.is_dir():
        return 0
    for p in root.glob("*/*"):
        if p.suffix in (".npz", ".json") and p.is_file():
            p.unlink()
            removed += 1
    return removed
