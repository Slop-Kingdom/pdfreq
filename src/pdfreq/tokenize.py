from __future__ import annotations

import re
import sys
import unicodedata
from collections import Counter
from functools import lru_cache

import numpy as np

from pdfreq.config import TokenizerConfig

_HAN = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f"
_KANA = "\u3040-\u30ff\u31f0-\u31ff"
_NUMBER = r"\d+(?:[.,:]\d+)*"
_EXCLUDED = (
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2FA1F),
)


def _esc(cp: int) -> str:
    return f"\\U{cp:08x}" if cp > 0xFFFF else f"\\u{cp:04x}"


def _to_class(flags: list[bool]) -> str:
    parts = []
    start: int | None = None
    for cp, ok in enumerate(flags):
        if ok:
            if start is None:
                start = cp
        elif start is not None:
            parts.append((start, cp - 1))
            start = None
    if start is not None:
        parts.append((start, len(flags) - 1))
    return "".join(_esc(a) if a == b else f"{_esc(a)}-{_esc(b)}" for a, b in parts)


@lru_cache(maxsize=1)
def _classes() -> tuple[str, str]:
    limit = min(sys.maxunicode + 1, 0x30000)
    cats = [unicodedata.category(chr(cp))[0] for cp in range(limit)]
    letters = [c == "L" for c in cats]
    for a, b in _EXCLUDED:
        for cp in range(a, min(b, limit - 1) + 1):
            letters[cp] = False
    marks = [c == "M" for c in cats]
    return _to_class(letters), _to_class(marks)


@lru_cache(maxsize=32)
def _pattern(split_hyphens: bool, join_hyphenated: bool, keep_numbers: bool) -> re.Pattern[str]:
    letters, marks = _classes()
    letter_run = f"[{letters}][{letters}{marks}]*"
    seps = []
    if join_hyphenated:
        seps.append("-\n")
    if not split_hyphens:
        seps.append("-")
    seps.append("['’]")
    word = f"{letter_run}(?:(?:{'|'.join(seps)}){letter_run})*"
    alternatives = [word, f"[{_HAN}]", f"[{_KANA}]+"]
    if keep_numbers:
        alternatives.append(_NUMBER)
    return re.compile("|".join(alternatives))


def word_pattern(cfg: TokenizerConfig) -> re.Pattern[str]:
    """The built-in token pattern.

    A word is a run of Unicode letters (combining marks included) with internal apostrophes and
    hyphens. Han ideographs are single-character tokens and kana runs are tokens, since those
    scripts do not separate words with spaces.
    """
    return _pattern(cfg.split_hyphens, cfg.join_hyphenated, cfg.keep_numbers)


def _resolve_breaks(
    text: str, start: int, end: int, split_hyphens: bool
) -> list[tuple[int, int, str, str | None]]:
    raw = text[start:end]
    pieces = raw.split("-\n")
    out: list[tuple[int, int, str, str | None]] = []
    cur_start = start
    cur = pieces[0]
    kept = pieces[0]
    joined = False
    pos = start + len(pieces[0])
    for piece in pieces[1:]:
        piece_start = pos + 2
        if piece[:1].islower():
            cur = cur + piece
            kept = kept + "-" + piece
            joined = True
        elif split_hyphens:
            out.append((cur_start, pos, cur, kept if joined else None))
            cur_start = piece_start
            cur = kept = piece
            joined = False
        else:
            cur = cur + "-" + piece
            kept = kept + "-" + piece
        pos = piece_start + len(piece)
    out.append((cur_start, end, cur, kept if joined else None))
    return out


def resolve_hyphenation(
    surfaces: list[str], alternatives: dict[int, str], attested: Counter[str]
) -> dict[int, str]:
    """Choose, for each word joined across a line-end hyphen, the joined or the hyphenated form.

    ``attested`` counts word forms seen without a line break in the same document. The joined
    form wins when it is attested; the hyphenated form wins when it is attested, or when both of
    its parts occur as words of their own; otherwise the hyphen is taken as a soft break.
    """
    out: dict[int, str] = {}
    for i, hyphenated in alternatives.items():
        joined = surfaces[i]
        if attested.get(joined, 0) or attested.get(joined.lower(), 0):
            continue
        parts = hyphenated.split("-")
        whole = attested.get(hyphenated, 0) or attested.get(hyphenated.lower(), 0)
        words = all(
            len(p) >= 2 and (attested.get(p, 0) or attested.get(p.lower(), 0)) for p in parts
        )
        if whole or words:
            out[i] = hyphenated
    return out


def tokenize_text(
    text: str, cfg: TokenizerConfig, alternatives: dict[int, str] | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return token start offsets, end offsets and surface forms for one page of text.

    When ``alternatives`` is given, it receives the hyphenated spelling of every token that was
    joined across a line-end hyphen, keyed by token index.
    """
    starts: list[int] = []
    ends: list[int] = []
    surfaces: list[str] = []
    min_len = max(int(cfg.min_length), 1)
    if cfg.tokenizer is not None:
        last_end = 0
        for s, e in sorted((int(a), int(b)) for a, b in cfg.tokenizer(text)):
            s = max(s, 0)
            e = min(e, len(text))
            if e <= s or s < last_end:
                continue
            tok = text[s:e]
            if len(tok) < min_len:
                continue
            starts.append(s)
            ends.append(e)
            surfaces.append(tok)
            last_end = e
    else:
        pat = word_pattern(cfg)
        join = cfg.join_hyphenated
        for m in pat.finditer(text):
            tok = m.group()
            if join and "\n" in tok:
                for s, e, t, alt in _resolve_breaks(text, m.start(), m.end(), cfg.split_hyphens):
                    if len(t) >= min_len:
                        if alt is not None and alternatives is not None:
                            alternatives[len(surfaces)] = alt
                        starts.append(s)
                        ends.append(e)
                        surfaces.append(t)
                continue
            if len(tok) < min_len:
                continue
            starts.append(m.start())
            ends.append(m.end())
            surfaces.append(tok)
    return np.asarray(starts, dtype=np.int32), np.asarray(ends, dtype=np.int32), surfaces


def token_boxes(
    srcmap: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    cx0: np.ndarray,
    cy0: np.ndarray,
    cx1: np.ndarray,
    cy1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bounding boxes of tokens from per-character boxes, vectorized with reduceat."""
    n = starts.size
    if n == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, z, np.zeros(0, dtype=np.int64)
    length = srcmap.size
    delta = np.zeros(length + 1, dtype=np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, ends, -1)
    inside = np.cumsum(delta[:-1]) > 0
    valid = inside & (srcmap >= 0)
    src = np.where(valid, srcmap, 0)
    inf = np.float32(np.inf)
    x0 = np.where(valid, cx0[src], inf)
    y0 = np.where(valid, cy0[src], inf)
    x1 = np.where(valid, cx1[src], -inf)
    y1 = np.where(valid, cy1[src], -inf)
    bx0 = np.minimum.reduceat(x0, starts)
    by0 = np.minimum.reduceat(y0, starts)
    bx1 = np.maximum.reduceat(x1, starts)
    by1 = np.maximum.reduceat(y1, starts)
    idx = np.flatnonzero(valid)
    src_first = np.full(n, -1, dtype=np.int64)
    if idx.size:
        k = np.searchsorted(idx, starts)
        ok = k < idx.size
        ok[ok] = idx[k[ok]] < ends[ok]
        src_first[ok] = srcmap[idx[k[ok]]]
    for arr in (bx0, by0, bx1, by1):
        arr[~np.isfinite(arr)] = 0.0
    return (
        bx0.astype(np.float32),
        by0.astype(np.float32),
        bx1.astype(np.float32),
        by1.astype(np.float32),
        src_first,
    )
