from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from pdfreq.heuristics import LayoutConfig

Span = tuple[int, int]
TokenizerFn = Callable[[str], Iterable[Span]]
LemmatizerFn = Callable[[str, str], str]
SentenceSplitterFn = Callable[[str, str], Iterable[int]]
SectionEntry = Any
SectionsSpec = Any


@dataclass(frozen=True)
class TokenizerConfig:
    """Tokenization settings. Every default described in the README is a field here.

    ``tokenizer`` replaces the built-in word regex. It receives a page's reading-order text and
    returns ``(start, end)`` character spans, so layout mapping keeps working.
    ``lang`` is an ISO 639-1 code or ``"auto"`` to detect each document's language.
    ``lemmatizer`` is a callable ``(token, lang) -> lemma`` or ``"simplemma"``.
    ``sentence_splitter`` is a callable ``(paragraph_text, lang) -> sentence start offsets``.
    """

    nfkc: bool = True
    join_hyphenated: bool = True
    casefold: bool = True
    split_hyphens: bool = False
    keep_numbers: bool = False
    min_length: int = 1
    count_header_footer: bool = False
    lang: str = "auto"
    tokenizer: TokenizerFn | None = None
    lemmatizer: LemmatizerFn | str | None = None
    lemma_casefold: bool = True
    sentence_splitter: SentenceSplitterFn | None = None
    extra_abbreviations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractConfig:
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    sections: Any = "auto"
    ocr: bool | str = False
    ocr_languages: str | None = None
    password: str | None = None


def _callable_id(fn: Any) -> str | None:
    if isinstance(fn, str):
        return fn
    module = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if not module or not qualname or "<" in qualname:
        return None
    return f"{module}:{qualname}"


def _encode(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _encode(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if callable(value):
        ident = _callable_id(value)
        if ident is None:
            raise _Unhashable
        return {"callable": ident}
    return repr(value)


class _Unhashable(Exception):
    pass


def _public(cfg: ExtractConfig) -> ExtractConfig:
    return dataclasses.replace(cfg, password=None)


def fingerprint(cfg: ExtractConfig) -> str | None:
    """Stable hash of an extraction config, or None if it holds anonymous callables."""
    try:
        payload = json.dumps(_encode(_public(cfg)), sort_keys=True, separators=(",", ":"))
    except _Unhashable:
        return None
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def to_jsonable(cfg: ExtractConfig) -> dict[str, Any]:
    cfg = _public(cfg)
    try:
        return _encode(cfg)
    except _Unhashable:
        out = {}
        for f in dataclasses.fields(cfg):
            try:
                out[f.name] = _encode(getattr(cfg, f.name))
            except _Unhashable:
                out[f.name] = "<unserializable>"
        return out
