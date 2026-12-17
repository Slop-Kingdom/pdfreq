"""Bundled stopword lists (English, German, Croatian) from stopwords-iso, MIT licensed.

Stopwords are only ever applied as a query-time mask; extraction never drops them.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from functools import cache
from importlib import resources
from typing import Any

LANGUAGES = ("en", "de", "hr")


@cache
def get(lang: str) -> frozenset[str]:
    """The bundled stopword set for a language code."""
    code = lang.split("-")[0].lower()
    if code not in LANGUAGES:
        raise ValueError(f"no bundled stopwords for {lang!r}; bundled: {', '.join(LANGUAGES)}")
    text = (
        resources.files("pdfreq.data.stopwords").joinpath(f"{code}.txt").read_text(encoding="utf-8")
    )
    return frozenset(w for w in text.splitlines() if w)


def _norm(word: str) -> str:
    return unicodedata.normalize("NFKC", word).casefold()


def resolve(spec: Any) -> frozenset[str] | None:
    """Turn a ``stopwords=`` argument into a set of casefolded words.

    Accepts a language code, a list of codes, or any iterable of words.
    """
    if spec is None or spec is False:
        return None
    if isinstance(spec, str):
        codes = [c.strip() for c in spec.split(",") if c.strip()]
        out: frozenset[str] = frozenset()
        for c in codes:
            out |= get(c)
        return out
    items = list(spec) if not isinstance(spec, (set, frozenset)) else None
    if (
        items is not None
        and items
        and all(isinstance(i, str) and i.split("-")[0].lower() in LANGUAGES for i in items)
        and len(items) <= len(LANGUAGES)
    ):
        out = frozenset()
        for c in items:
            out |= get(c)
        return out
    words: Iterable[Any] = spec if items is None else items
    return frozenset(_norm(str(w)) for w in words)
