"""Rule-based sentence splitting: terminal punctuation, whitespace, then an uppercase letter."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

import numpy as np

ABBREVIATIONS: dict[str, frozenset[str]] = {
    "en": frozenset(
        [
            "mr",
            "mrs",
            "ms",
            "dr",
            "prof",
            "sr",
            "jr",
            "st",
            "vs",
            "fig",
            "figs",
            "eq",
            "eqs",
            "no",
            "nos",
            "vol",
            "vols",
            "pp",
            "ch",
            "chap",
            "sec",
            "secs",
            "approx",
            "dept",
            "est",
            "inc",
            "ltd",
            "co",
            "corp",
            "jan",
            "feb",
            "mar",
            "apr",
            "jun",
            "jul",
            "aug",
            "sep",
            "sept",
            "oct",
            "nov",
            "dec",
            "mt",
            "ft",
            "al",
            "cf",
            "ed",
            "eds",
            "rev",
            "gen",
            "gov",
            "col",
            "lt",
            "sgt",
            "capt",
            "ref",
            "refs",
            "tab",
            "app",
            "op",
            "cit",
            "ibid",
            "viz",
            "resp",
        ]
    ),
    "de": frozenset(
        [
            "bzw",
            "ca",
            "vgl",
            "ggf",
            "evtl",
            "inkl",
            "nr",
            "bd",
            "bde",
            "hrsg",
            "abb",
            "tab",
            "kap",
            "dr",
            "prof",
            "str",
            "jh",
            "jhd",
            "mio",
            "mrd",
            "sog",
            "bspw",
            "dt",
            "engl",
            "frz",
            "gem",
            "lt",
            "mind",
            "od",
            "sek",
            "urspr",
            "zz",
            "zzt",
            "zt",
            "abs",
            "anm",
            "aufl",
            "bzgl",
            "jan",
            "feb",
            "mär",
            "apr",
            "jun",
            "jul",
            "aug",
            "sep",
            "sept",
            "okt",
            "nov",
            "dez",
        ]
    ),
    "hr": frozenset(
        [
            "npr",
            "tj",
            "sl",
            "br",
            "god",
            "st",
            "str",
            "sv",
            "prof",
            "dr",
            "mr",
            "sc",
            "dipl",
            "ing",
            "tzv",
            "oko",
            "pril",
            "tab",
            "čl",
            "stol",
            "izd",
            "ur",
            "prev",
            "mj",
            "vol",
            "gl",
            "doc",
            "sij",
            "velj",
            "ožu",
            "tra",
            "svi",
            "lip",
            "srp",
            "kol",
            "ruj",
            "lis",
            "stu",
            "pro",
        ]
    ),
}
ORDINAL_LANGS = frozenset({"de", "hr", "bs", "sr", "sl", "cs", "sk", "pl", "hu", "da", "no", "fi"})

_BOUNDARY = re.compile(r"[.!?…]+[\"'”’»)\]]*\s+[\"'“‘„«(\[¿¡]*")


def abbreviations_for(lang: str, extra: Iterable[str] = ()) -> frozenset[str]:
    base = ABBREVIATIONS.get(lang.split("-")[0].lower(), frozenset())
    extra_set = frozenset(e.casefold().rstrip(".") for e in extra)
    return base | extra_set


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
    ordinal = lang.split("-")[0].lower() in ORDINAL_LANGS
    for m in _BOUNDARY.finditer(text):
        nxt = m.end()
        if nxt >= len(text) or not text[nxt].isupper():
            continue
        k = int(np.searchsorted(tok_start, nxt))
        if k >= n or tok_start[k] != nxt or k == 0:
            continue
        punct_start = m.start()
        if text[punct_start] == ".":
            prev = k - 1
            if tok_end[prev] == punct_start:
                word = surfaces[prev]
                if len(word) == 1 or word.casefold() in abbreviations:
                    continue
            elif ordinal and punct_start > 0 and text[punct_start - 1].isdigit():
                j = punct_start - 1
                while j > 0 and text[j - 1].isdigit():
                    j -= 1
                if punct_start - j <= 2:
                    continue
        out.append(k)
    return np.asarray(out, dtype=np.int64)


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
