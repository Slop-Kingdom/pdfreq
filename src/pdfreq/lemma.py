"""Lemmatizer plumbing. A lemmatizer is any picklable callable ``(token, lang) -> lemma``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pdfreq._compat import require

SIMPLEMMA_CODES = {"hr": "hbs", "sr": "hbs", "bs": "hbs", "sh": "hbs", "cnr": "hbs", "no": "nb"}


def simplemma_lemmatizer(token: str, lang: str) -> str:
    """Default lemmatizer backed by simplemma (``pip install 'pdfreq[lemma]'``).

    ISO 639-1 codes that simplemma spells differently are mapped through ``SIMPLEMMA_CODES``.
    """
    simplemma = require("simplemma", "lemma", "the simplemma lemmatizer")
    code = lang.split("-")[0].lower()
    return str(simplemma.lemmatize(token, lang=SIMPLEMMA_CODES.get(code, code)))


def resolve_lemmatizer(spec: Any) -> Callable[[str, str], str] | None:
    if spec is None or spec is False:
        return None
    if spec is True or spec == "simplemma":
        require("simplemma", "lemma", "the simplemma lemmatizer")
        return simplemma_lemmatizer
    if callable(spec):
        return spec
    raise ValueError(
        f"unknown lemmatizer {spec!r}; pass a callable (token, lang) -> lemma or 'simplemma'"
    )
