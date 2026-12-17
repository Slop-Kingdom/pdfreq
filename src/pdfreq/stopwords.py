"""Stopword lists for 58 languages from stopwords-iso (MIT licensed).

Stopwords are only ever applied as a query-time mask; extraction never drops them.
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from importlib import resources
from typing import Any

AUTO = "auto"


@lru_cache(maxsize=1)
def _all() -> dict[str, frozenset[str]]:
    text = (
        resources.files("pdfreq.data.stopwords")
        .joinpath("stopwords-iso.json")
        .read_text(encoding="utf-8")
    )
    return {code: frozenset(words) for code, words in json.loads(text).items()}


def languages() -> list[str]:
    """ISO 639-1 codes of the bundled lists."""
    return sorted(_all())


def _code(lang: str) -> str:
    code = lang.replace("_", "-").split("-")[0].lower()
    aliases = {"nb": "no", "nn": "no", "fil": "tl"}
    return code if code in _all() else aliases.get(code, code)


def has(lang: str) -> bool:
    return _code(lang) in _all()


def get(lang: str) -> frozenset[str]:
    """The bundled stopword set for a language code (casefolded, NFKC-normalized)."""
    code = _code(lang)
    lists = _all()
    if code not in lists:
        raise ValueError(f"no bundled stopwords for {lang!r}; available: {', '.join(languages())}")
    return lists[code]


def _norm(word: str) -> str:
    return unicodedata.normalize("NFKC", word).casefold()


def resolve(spec: Any) -> frozenset[str] | None:
    """Turn a ``stopwords=`` argument (other than ``"auto"``) into a set of casefolded words.

    A string is one or more comma-separated language codes. A list or tuple whose items are all
    language codes is a list of codes. A set, or any other iterable, is taken as the words.
    """
    if spec is None or spec is False:
        return None
    if isinstance(spec, str):
        out: frozenset[str] = frozenset()
        for c in spec.split(","):
            if c.strip():
                out |= get(c.strip())
        return out
    if (
        isinstance(spec, (list, tuple))
        and spec
        and all(isinstance(i, str) and has(i) for i in spec)
    ):
        out = frozenset()
        for c in spec:
            out |= get(c)
        return out
    words: Iterable[Any] = spec
    return frozenset(_norm(str(w)) for w in words)
