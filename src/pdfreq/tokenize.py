from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from pdfreq.config import TokenizerConfig

_LETTERS = r"[^\W\d_]+"
_NUMBER = r"\d+(?:[.,:]\d+)*"


@lru_cache(maxsize=32)
def _pattern(split_hyphens: bool, join_hyphenated: bool, keep_numbers: bool) -> re.Pattern[str]:
    seps = []
    if join_hyphenated:
        seps.append("-\n")
    if not split_hyphens:
        seps.append("-")
    seps.append("['’]")
    word = f"{_LETTERS}(?:(?:{'|'.join(seps)}){_LETTERS})*"
    if keep_numbers:
        return re.compile(f"{word}|{_NUMBER}")
    return re.compile(word)


def word_pattern(cfg: TokenizerConfig) -> re.Pattern[str]:
    return _pattern(cfg.split_hyphens, cfg.join_hyphenated, cfg.keep_numbers)


def _resolve_breaks(
    text: str, start: int, end: int, split_hyphens: bool
) -> list[tuple[int, int, str]]:
    raw = text[start:end]
    pieces = raw.split("-\n")
    out: list[tuple[int, int, str]] = []
    cur_start = start
    cur = pieces[0]
    pos = start + len(pieces[0])
    for piece in pieces[1:]:
        piece_start = pos + 2
        if piece[:1].islower():
            cur = cur + piece
        elif split_hyphens:
            out.append((cur_start, pos, cur))
            cur_start = piece_start
            cur = piece
        else:
            cur = cur + "-" + piece
        pos = piece_start + len(piece)
    out.append((cur_start, end, cur))
    return out


def tokenize_text(text: str, cfg: TokenizerConfig) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return token start offsets, end offsets and surface forms for one page of text."""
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
                for s, e, t in _resolve_breaks(text, m.start(), m.end(), cfg.split_hyphens):
                    if len(t) >= min_len:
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
