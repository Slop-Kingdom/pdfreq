"""Language-neutral, rule-based sentence splitting.

A sentence ends at terminal punctuation followed by whitespace and a letter that is uppercase or
belongs to a script without case, unless the word before the period is an abbreviation. Full-width
and script-specific terminators (。！？।؟ and others) end a sentence on their own. Abbreviations
come from a small multilingual list, from words the document itself writes with a period before
lowercase text, and from ``TokenizerConfig.extra_abbreviations``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable

import numpy as np

COMMON_ABBREVIATIONS = frozenset(
    [
        "abb",
        "abs",
        "al",
        "approx",
        "bd",
        "bzw",
        "ca",
        "capt",
        "cf",
        "ch",
        "chap",
        "cit",
        "corp",
        "dept",
        "dipl",
        "dott",
        "dr",
        "ed",
        "eds",
        "eq",
        "eqs",
        "esp",
        "fig",
        "figs",
        "ggf",
        "hrsg",
        "ibid",
        "inc",
        "jr",
        "lt",
        "ltd",
        "mgr",
        "mlle",
        "mme",
        "mr",
        "mrs",
        "ms",
        "mt",
        "nr",
        "npr",
        "op",
        "pp",
        "prof",
        "ref",
        "refs",
        "resp",
        "rev",
        "sec",
        "secs",
        "sig",
        "sr",
        "sra",
        "sres",
        "srta",
        "st",
        "str",
        "tab",
        "tel",
        "tj",
        "tzv",
        "vgl",
        "viz",
        "vol",
        "vols",
        "vs",
        "zb",
    ]
)
ORDINAL_LANGUAGES = frozenset(
    {
        "de",
        "da",
        "no",
        "nb",
        "nn",
        "fi",
        "is",
        "et",
        "lv",
        "lt",
        "cs",
        "sk",
        "pl",
        "hu",
        "sl",
        "hr",
        "bs",
        "sr",
        "mk",
        "tr",
    }
)
_BOUNDARY = re.compile(r"[.!?…]+[\"'”’»)\]]*\s+[\"'“‘„«(\[¿¡]*")
_TERMINATOR = re.compile(r"[。！？｡।॥؟۔።]+[\"'”’»)\]」』]*\s*")
_PERIOD_WORD = re.compile(r"([^\W\d_]+)\.(\s+)(\S)?")


def _starts_sentence(ch: str) -> bool:
    return ch.isupper() or (ch.isalpha() and not ch.islower())


def learn_abbreviations(texts: Iterable[str], token_counts: Counter[str]) -> frozenset[str]:
    """Words a document writes with a trailing period and then continues in lowercase or digits,
    plus short words that always carry a period."""
    with_period: Counter[str] = Counter()
    continued: Counter[str] = Counter()
    for text in texts:
        for m in _PERIOD_WORD.finditer(text):
            w = m.group(1).casefold()
            with_period[w] += 1
            nxt = m.group(3)
            if nxt is not None and (nxt.islower() or nxt.isdigit()):
                continued[w] += 1
    out = set()
    for w, n in with_period.items():
        total = max(token_counts.get(w, 0), n)
        if continued[w] and n >= 0.5 * total or len(w) <= 4 and n >= 3 and n == total:
            out.add(w)
    return frozenset(out)


def abbreviations_for(extra: Iterable[str] = (), learned: Iterable[str] = ()) -> frozenset[str]:
    return (
        COMMON_ABBREVIATIONS
        | frozenset(e.casefold().rstrip(".") for e in extra)
        | frozenset(learned)
    )


def split_page(
    text: str,
    tok_start: np.ndarray,
    tok_end: np.ndarray,
    surfaces: list[str],
    lang: str,
    abbreviations: frozenset[str],
) -> np.ndarray:
    """Token indices (page-local) where a new sentence starts, excluding paragraph starts."""
    out: list[int] = []
    n = tok_start.size
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    ordinal = lang.split("-")[0].lower() in ORDINAL_LANGUAGES
    for m in _BOUNDARY.finditer(text):
        nxt = m.end()
        if nxt >= len(text) or not _starts_sentence(text[nxt]):
            continue
        k = int(np.searchsorted(tok_start, nxt))
        if k >= n or tok_start[k] != nxt or k == 0:
            continue
        punct_start = m.start()
        if text[punct_start] == ".":
            prev = k - 1
            if tok_end[prev] == punct_start:
                word = surfaces[prev]
                if word.casefold() in abbreviations:
                    continue
                if len(word) == 1:
                    if word.isupper():
                        continue
                    before = int(tok_start[prev]) - 1
                    chained = before >= 0 and text[before] == "."
                    nxt_end = int(tok_end[k])
                    if chained or (
                        len(surfaces[k]) == 1 and nxt_end < len(text) and text[nxt_end] == "."
                    ):
                        continue
            elif ordinal and punct_start > 0 and text[punct_start - 1].isdigit():
                j = punct_start - 1
                while j > 0 and text[j - 1].isdigit():
                    j -= 1
                if punct_start - j <= 2:
                    continue
        out.append(k)
    for m in _TERMINATOR.finditer(text):
        k = int(np.searchsorted(tok_start, m.end()))
        if 0 < k < n:
            out.append(k)
    return np.unique(np.asarray(out, dtype=np.int64))


def custom_split(
    fn: Callable[[str, str], Iterable[int]],
    text: str,
    para_char_start: np.ndarray,
    para_char_end: np.ndarray,
    tok_start: np.ndarray,
    lang: str,
) -> np.ndarray:
    out: list[int] = []
    for s, e in zip(para_char_start.tolist(), para_char_end.tolist()):
        for off in fn(text[s:e], lang):
            pos = s + int(off)
            k = int(np.searchsorted(tok_start, pos))
            if k < tok_start.size and tok_start[k] < e:
                out.append(k)
    return np.unique(np.asarray(out, dtype=np.int64))
