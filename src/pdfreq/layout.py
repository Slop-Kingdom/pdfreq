from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from pdfreq._pdfium import PageChars
from pdfreq.heuristics import LayoutConfig, ends_with_terminal

BAND_NONE = 0
BAND_TOP = 1
BAND_BOTTOM = 2

_WS_CODES = np.array(
    [0x7F, 0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0x200B]
    + list(range(0x2000, 0x200B)),
    dtype=np.uint32,
)
_IGNORABLE_CODES = np.array([0x200C, 0x200D, 0x2060, 0xFEFF, 0xFFFF], dtype=np.uint32)
_SPACE_CONTROLS = np.array([0x09, 0x0A, 0x0B, 0x0C, 0x0D], dtype=np.uint32)


@dataclass
class PageLayout:
    text: str
    srcmap: np.ndarray
    line_char_start: np.ndarray
    line_char_end: np.ndarray
    line_x0: np.ndarray
    line_y0: np.ndarray
    line_x1: np.ndarray
    line_y1: np.ndarray
    line_base: np.ndarray
    line_size: np.ndarray
    line_bold: np.ndarray
    line_italic: np.ndarray
    line_font: np.ndarray
    line_nchars: np.ndarray
    line_column: np.ndarray
    line_block: np.ndarray
    line_para: np.ndarray
    line_band: np.ndarray
    line_rotated: np.ndarray
    n_paragraphs: int
    n_ink: int

    @property
    def n_lines(self) -> int:
        return int(self.line_char_start.shape[0])


def empty_layout() -> PageLayout:
    f = np.zeros(0, dtype=np.float32)
    i = np.zeros(0, dtype=np.int32)
    return PageLayout(
        "",
        i.copy(),
        i.copy(),
        i.copy(),
        f,
        f,
        f,
        f,
        f,
        f,
        f,
        f,
        i.copy(),
        i.copy(),
        np.zeros(0, dtype=np.int16),
        i.copy(),
        i.copy(),
        np.zeros(0, dtype=np.int8),
        f,
        0,
        0,
    )


def _classify(pc: PageChars) -> tuple[np.ndarray, np.ndarray]:
    codes = pc.codes
    ignorable = np.isin(codes, _IGNORABLE_CODES) | (
        (codes < 0x20) & ~np.isin(codes, _SPACE_CONTROLS)
    )
    ws = ((codes <= 0x20) | np.isin(codes, _WS_CODES)) & ~ignorable
    ink = ~ws & ~ignorable & ~pc.generated
    return ink, ws | (pc.generated & ~ignorable)


def _rows(fbase: np.ndarray, fx0: np.ndarray, fsize: np.ndarray, tol: float) -> list[np.ndarray]:
    order = np.lexsort((fx0, -fbase))
    rows: list[list[int]] = []
    anchor = 0.0
    anchor_size = 0.0
    for k in order.tolist():
        b = float(fbase[k])
        s = float(fsize[k])
        if rows and anchor - b <= tol * max(s, anchor_size):
            rows[-1].append(k)
            anchor_size = max(anchor_size, s)
        else:
            rows.append([k])
            anchor = b
            anchor_size = s
    out = []
    for r in rows:
        arr = np.asarray(r, dtype=np.int64)
        out.append(arr[np.argsort(fx0[arr], kind="stable")])
    return out


def _stream_lines(
    fbase: np.ndarray,
    fx0: np.ndarray,
    fx1: np.ndarray,
    fy0: np.ndarray,
    fy1: np.ndarray,
    fsize: np.ndarray,
    height: float,
    cfg: LayoutConfig,
) -> list[tuple[np.ndarray, int, int, int, bool]]:
    lines: list[list[int]] = []
    for k in range(fbase.size):
        if lines:
            cur = lines[-1]
            last = cur[-1]
            size = max(float(fsize[last]), float(fsize[k]), 1.0)
            same_row = abs(float(fbase[k]) - float(fbase[cur[0]])) <= cfg.row_tolerance * size
            ahead = float(fx0[k]) >= float(fx1[last]) - cfg.backtrack_tolerance * size
            near = float(fx0[k]) - float(fx1[last]) <= cfg.line_merge_gap_ratio * size
            if same_row and ahead and near:
                cur.append(k)
                continue
        lines.append([k])
    arrs = [np.asarray(ln, dtype=np.int64) for ln in lines]
    blocks: list[int] = []
    block = -1
    for i, ln in enumerate(arrs):
        if i == 0:
            block = 0
        else:
            prev = arrs[i - 1]
            size = max(float(np.max(fsize[ln])), float(np.max(fsize[prev])), 1.0)
            drop = float(np.median(fbase[prev])) - float(np.median(fbase[ln]))
            overlap = min(float(np.max(fx1[ln])), float(np.max(fx1[prev]))) - max(
                float(np.min(fx0[ln])), float(np.min(fx0[prev]))
            )
            if drop <= 0.2 * size or drop > 3.0 * size or overlap <= 0:
                block += 1
        blocks.append(block)
    lefts: dict[int, float] = {}
    for ln, b in zip(arrs, blocks):
        lefts[b] = min(lefts.get(b, float("inf")), float(np.min(fx0[ln])))
    rank = {x: i for i, x in enumerate(sorted({round(v) for v in lefts.values()}))}
    reach = height * cfg.band_fraction
    out: list[tuple[np.ndarray, int, int, int, bool]] = []
    for ln, b in zip(arrs, blocks):
        top = float(np.max(fy1[ln]))
        bottom = float(np.min(fy0[ln]))
        band = (
            BAND_TOP
            if height > 0 and top >= height - reach
            else BAND_BOTTOM
            if height > 0 and bottom <= reach
            else BAND_NONE
        )
        out.append((ln, b, rank[round(lefts[b])], band, band != BAND_NONE))
    return out


_RTL_RANGES = (
    (0x0590, 0x08FF),
    (0xFB1D, 0xFDFF),
    (0xFE70, 0xFEFF),
    (0x10800, 0x10FFF),
    (0x1E800, 0x1EFFF),
)
_ALEFS = np.asarray([0x0622, 0x0623, 0x0625, 0x0627, 0x0671], dtype=np.uint32)
_LAM = 0x0644


def _fragment_median(gap: np.ndarray, inside: np.ndarray, fstart: np.ndarray, n: int) -> np.ndarray:
    out = np.full(gap.size, np.nan, dtype=np.float32)
    frag = np.searchsorted(fstart, np.arange(1, n), side="right") - 1
    order = np.argsort(frag, kind="stable")
    fs = frag[order]
    bounds = np.r_[0, np.flatnonzero(np.diff(fs)) + 1, fs.size]
    for a, b in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        idx = order[a:b]
        vals = gap[idx][inside[idx]]
        if vals.size >= 3:
            out[idx] = float(np.median(vals))
    return out


def _directions(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rtl = np.zeros(codes.size, dtype=bool)
    for a, b in _RTL_RANGES:
        rtl |= (codes >= a) & (codes <= b)
    uniq = np.unique(codes[~rtl])
    letters = np.asarray(
        [c for c in uniq.tolist() if c < 0x110000 and chr(c).isalpha()], dtype=codes.dtype
    )
    ltr = np.isin(codes, letters) & ~rtl
    return rtl, ltr


_SPACING_ACCENTS = {
    0x00B4: 0x0301,
    0x0060: 0x0300,
    0x02DC: 0x0303,
    0x007E: 0x0303,
    0x00A8: 0x0308,
    0x02C6: 0x0302,
    0x005E: 0x0302,
    0x02C7: 0x030C,
    0x00B8: 0x0327,
    0x02D8: 0x0306,
    0x02D9: 0x0307,
    0x02DA: 0x030A,
    0x00AF: 0x0304,
    0x02DD: 0x030B,
    0x02DB: 0x0328,
}


def _attach_accents(pc: PageChars) -> tuple[PageChars, np.ndarray | None]:
    codes = pc.codes
    keys = np.fromiter(_SPACING_ACCENTS, dtype=np.int64)
    cand = np.flatnonzero(np.isin(codes, keys))
    if cand.size == 0:
        return pc, None
    n = codes.size
    uniq = np.unique(codes)
    alpha = np.asarray(
        [c for c in uniq.tolist() if c < 0x110000 and chr(c).isalpha()], dtype=codes.dtype
    )
    letters = np.isin(codes, alpha)
    size = np.maximum(np.maximum(pc.size, pc.y1 - pc.y0), 1.0)
    target: dict[int, int] = {}
    for k in cand.tolist():
        width = float(pc.x1[k] - pc.x0[k])
        if width <= 0:
            continue
        overlap = np.minimum(pc.x1, pc.x1[k]) - np.maximum(pc.x0, pc.x0[k])
        ok = letters & (np.abs(pc.base - pc.base[k]) <= 0.6 * size) & (overlap > 0.5 * width)
        ok[k] = False
        if not np.any(ok):
            continue
        score = np.where(ok, overlap - 0.001 * np.abs(np.arange(n) - k), -np.inf)
        target[k] = int(np.argmax(score))
    if not target:
        return pc, None
    moved = set(target)
    drop: set[int] = set()
    for k, j in target.items():
        if abs(k - j) > 4:
            continue
        for i in range(min(k, j) + 1, max(k, j)):
            if bool(pc.generated[i]) and int(codes[i]) in (0x0A, 0x0D, 0x20):
                drop.add(i)
    order: list[int] = []
    after: dict[int, list[int]] = {}
    for k, j in target.items():
        after.setdefault(j, []).append(k)
    for i in range(n):
        if i in moved or i in drop:
            continue
        order.append(i)
        order.extend(after.get(i, []))
    perm = np.asarray(order, dtype=np.int64)
    new_codes = codes[perm].copy()
    for pos in np.flatnonzero(np.isin(perm, np.fromiter(moved, dtype=np.int64))).tolist():
        new_codes[pos] = _SPACING_ACCENTS[int(new_codes[pos])]
    fields: dict[str, Any] = {}
    for name in (
        "x0",
        "y0",
        "x1",
        "y1",
        "base",
        "size",
        "font",
        "generated",
        "hyphen",
        "rotated",
        "run",
        "invisible",
    ):
        arr = getattr(pc, name)
        if isinstance(arr, np.ndarray) and arr.shape[:1] == (n,):
            fields[name] = arr[perm]
    out = replace(pc, codes=new_codes, **fields)
    for pos in np.flatnonzero(np.isin(perm, np.fromiter(moved, dtype=np.int64))).tolist():
        base = target[int(perm[pos])]
        for name in ("x0", "y0", "x1", "y1", "base"):
            getattr(out, name)[pos] = getattr(pc, name)[base]
    return out, perm


def _fix_lam_alef(pc: PageChars) -> PageChars:
    c = pc.codes
    if c.size < 2:
        return pc
    hit = (
        np.isin(c[:-1], _ALEFS)
        & (c[1:] == _LAM)
        & (np.abs(pc.x0[1:] - pc.x0[:-1]) < 0.01)
        & (np.abs(pc.x1[1:] - pc.x1[:-1]) < 0.01)
    )
    if not np.any(hit):
        return pc
    codes = c.copy()
    k = np.flatnonzero(hit)
    codes[k], codes[k + 1] = c[k + 1], c[k]
    return replace(pc, codes=codes)


def _attach_scripts(
    rows: list[np.ndarray], fbase: np.ndarray, fx0: np.ndarray, fx1: np.ndarray, fsize: np.ndarray
) -> list[np.ndarray]:
    alive = [True] * len(rows)
    merged = list(rows)
    for i, r in enumerate(rows):
        small = float(np.max(fsize[r]))
        for host_i in (i + 1, i - 1):
            if not 0 <= host_i < len(rows) or not alive[host_i] or host_i == i:
                continue
            host = merged[host_i]
            hs = float(np.median(fsize[host]))
            if small > 0.8 * hs:
                continue
            lift = float(np.min(fbase[r])) - float(np.median(fbase[host]))
            if not -0.35 * hs <= lift <= 0.7 * hs:
                continue
            after = fx0[r][:, None] - fx1[host][None, :]
            before = fx0[host][None, :] - fx1[r][:, None]
            touch = ((after >= -0.5) & (after <= 0.6 * hs)) | (
                (before >= -0.5) & (before <= 0.6 * hs)
            )
            if not bool(np.all(np.any(touch, axis=1))):
                continue
            joined = np.concatenate([host, r])
            merged[host_i] = joined[np.argsort(fx0[joined], kind="stable")]
            alive[i] = False
            break
    return [m for m, a in zip(merged, alive) if a]


def _find_gutter(
    rows: list[np.ndarray],
    fx0: np.ndarray,
    fx1: np.ndarray,
    fsize: np.ndarray,
    fword: np.ndarray,
    cfg: LayoutConfig,
) -> tuple[float, list[tuple[int, int]]] | None:
    if len(rows) < cfg.column_min_rows:
        return None
    frags = np.concatenate(rows)
    frow = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
    a = fx0[frags]
    b = fx1[frags]
    sizes = fsize[frags]
    words = fword[frags]
    lo = float(np.min(a))
    hi = float(np.max(b))
    if hi - lo < 4 * cfg.column_gap_min_points:
        return None
    pair_row: list[int] = []
    pair_x1: list[float] = []
    pair_x0: list[float] = []
    pair_size: list[float] = []
    for ri, r in enumerate(rows):
        if len(r) < 2:
            continue
        o = r[np.argsort(fx0[r], kind="stable")]
        pair_row.extend([ri] * (len(o) - 1))
        pair_x1.extend(fx1[o[:-1]].tolist())
        pair_x0.extend(fx0[o[1:]].tolist())
        pair_size.extend(np.maximum(fsize[o[:-1]], fsize[o[1:]]).tolist())
    prow = np.asarray(pair_row, dtype=np.int64)
    px1 = np.asarray(pair_x1, dtype=np.float64)
    px0 = np.asarray(pair_x0, dtype=np.float64)
    pgap = px0 - px1
    pword = pgap > 0.15 * np.asarray(pair_size, dtype=np.float64)
    step = 4.0
    grid = np.arange(lo + 0.12 * (hi - lo), hi - 0.12 * (hi - lo), step)
    nrows = len(rows)
    best: tuple[tuple[float, int, int, float], float, list[tuple[int, int]]] | None = None
    for m in grid.tolist():
        cross = (a < m) & (b > m)
        left = b <= m
        right = a >= m
        crossing_rows = np.bincount(frow[cross], minlength=nrows) > 0
        left_rows = np.bincount(frow[left], minlength=nrows) > 0
        right_rows = np.bincount(frow[right], minlength=nrows) > 0
        compatible = ~crossing_rows
        runs: list[tuple[int, int]] = []
        score = 0.0
        covered = 0
        min_gap = float("inf")
        i = 0
        while i < nrows:
            if not compatible[i]:
                i += 1
                continue
            j = i
            while j < nrows and compatible[j]:
                j += 1
            n_left = int(np.sum(left_rows[i:j]))
            n_right = int(np.sum(right_rows[i:j]))
            lone = min(n_left, n_right) >= 2 and max(n_left, n_right) >= cfg.column_trusted_rows + 2
            if min(n_left, n_right) >= cfg.column_min_rows or lone:
                in_run = (frow >= i) & (frow < j)
                lmask = in_run & left
                rmask = in_run & right
                gap = float(np.min(a[rmask]) - np.max(b[lmask]))
                need = max(
                    cfg.column_gap_min_ratio * float(np.median(sizes[in_run])),
                    cfg.column_gap_min_points,
                )
                same_side = (prow >= i) & (prow < j) & pword & ~((px1 <= m) & (px0 >= m))
                spaced = np.concatenate([words[in_run & (words > 0.15 * sizes)], pgap[same_side]])
                if spaced.size and min(n_left, n_right) < cfg.column_trusted_rows:
                    need = max(need, cfg.column_gap_word_ratio * float(np.median(spaced)))
                if gap >= need:
                    runs.append((i, j))
                    score += min(n_left, n_right)
                    covered += j - i
                    min_gap = min(min_gap, gap)
            i = j
        key = (score, covered, -len(runs), min_gap)
        if runs and (best is None or key > best[0]):
            best = (key, m, runs)
    if best is None:
        return None
    _, m, runs = best
    i, j = runs[0]
    in_run = (frow >= i) & (frow < j)
    left_edge = float(np.max(b[in_run & (b <= m)]))
    right_edge = float(np.min(a[in_run & (a >= m)]))
    return (left_edge + right_edge) / 2.0, runs


def _blocks(
    rows: list[np.ndarray],
    fx0: np.ndarray,
    fx1: np.ndarray,
    fsize: np.ndarray,
    fword: np.ndarray,
    cfg: LayoutConfig,
    depth: int,
    rtl: bool = False,
) -> list[list[np.ndarray]]:
    rows = [r for r in rows if len(r)]
    if not rows:
        return []
    if depth >= cfg.column_max_depth:
        return [rows]
    found = _find_gutter(rows, fx0, fx1, fsize, fword, cfg)
    if found is None:
        return [rows]
    m, runs = found
    out: list[list[np.ndarray]] = []
    pos = 0
    for start, end in runs:
        if start > pos:
            out.extend(_blocks(rows[pos:start], fx0, fx1, fsize, fword, cfg, depth + 1, rtl))
        seg = rows[start:end]
        centers = [(fx0[r] + fx1[r]) / 2 for r in seg]
        left = [r[c < m] for r, c in zip(seg, centers)]
        right = [r[c >= m] for r, c in zip(seg, centers)]
        for side in (right, left) if rtl else (left, right):
            out.extend(_blocks(side, fx0, fx1, fsize, fword, cfg, depth + 1, rtl))
        pos = end
    if pos < len(rows):
        out.extend(_blocks(rows[pos:], fx0, fx1, fsize, fword, cfg, depth + 1, rtl))
    return out


def _split_row_lines(
    row: np.ndarray,
    fx0: np.ndarray,
    fx1: np.ndarray,
    fsize: np.ndarray,
    gap_ratio: float,
    extent: tuple[float, float] | None = None,
    justified: bool = False,
) -> list[np.ndarray]:
    if len(row) == 1:
        return [row]
    gaps = fx0[row][1:] - fx1[row][:-1]
    limit = gap_ratio * np.maximum(fsize[row][1:], fsize[row][:-1])
    cuts = np.flatnonzero(gaps > limit) + 1
    if cuts.size and extent is not None:
        em = float(np.max(fsize[row]))
        spans = fx0[row[0]] - extent[0] <= em and extent[1] - fx1[row[-1]] <= em
        wide = gaps[gaps > 0.15 * em]
        even = (wide.size > 1 and float(np.max(wide)) <= 1.5 * float(np.min(wide))) or (
            wide.size == 1 and justified
        )
        if spans and even and bool(np.all(gaps > -0.5)):
            return [row]
    return [p for p in np.split(row, cuts) if len(p)]


def _band_rows(
    rows: list[np.ndarray],
    fbase: np.ndarray,
    fy0: np.ndarray,
    fy1: np.ndarray,
    fsize: np.ndarray,
    height: float,
    cfg: LayoutConfig,
) -> tuple[int, int]:
    n = len(rows)
    if height <= 0 or not n:
        return 0, n
    top_limit = height * (1.0 - cfg.band_fraction)
    bottom_limit = height * cfg.band_fraction

    def base(i: int) -> float:
        return float(np.median(fbase[rows[i]]))

    def top_of(i: int) -> float:
        return float(np.max(fy1[rows[i]]))

    def bottom_of(i: int) -> float:
        return float(np.min(fy0[rows[i]]))

    def size_of(i: int) -> float:
        return float(np.max(fsize[rows[i]]))

    top = 0
    while top < n and base(top) >= top_limit:
        top += 1
    while 0 < top < n:
        if bottom_of(top - 1) - top_of(top) >= cfg.band_gap_ratio * size_of(top - 1) * 0.5:
            break
        top -= 1
    bottom = n
    while bottom > top and base(bottom - 1) <= bottom_limit:
        bottom -= 1
    while top < bottom < n:
        if bottom_of(bottom - 1) - top_of(bottom) >= cfg.band_gap_ratio * size_of(bottom) * 0.5:
            break
        bottom += 1
    return top, bottom


def _nfkc_lines(
    text: str, srcmap: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    if text.isascii() or unicodedata.is_normalized("NFKC", text):
        return text, srcmap, starts, ends
    pieces: list[str] = []
    maps: list[np.ndarray] = []
    new_starts = np.empty_like(starts)
    new_ends = np.empty_like(ends)
    pos = 0
    out_len = 0
    for li in range(len(starts)):
        s = int(starts[li])
        e = int(ends[li])
        if s > pos:
            pieces.append(text[pos:s])
            maps.append(srcmap[pos:s])
            out_len += s - pos
        seg = text[s:e]
        new_starts[li] = out_len
        if unicodedata.is_normalized("NFKC", seg):
            pieces.append(seg)
            maps.append(srcmap[s:e])
            out_len += e - s
        else:
            chars: list[str] = []
            src: list[int] = []
            i = 0
            n = len(seg)
            while i < n:
                j = i + 1
                while j < n and unicodedata.combining(seg[j]):
                    j += 1
                norm = unicodedata.normalize("NFKC", seg[i:j])
                chars.append(norm)
                origin = int(srcmap[s + i])
                src.extend([origin] * len(norm))
                i = j
            joined = "".join(chars)
            pieces.append(joined)
            maps.append(np.asarray(src, dtype=np.int32))
            out_len += len(joined)
        new_ends[li] = out_len
        pos = e
    if pos < len(text):
        pieces.append(text[pos:])
        maps.append(srcmap[pos:])
    return "".join(pieces), np.concatenate(maps).astype(np.int32), new_starts, new_ends


def layout_page(
    pc: PageChars,
    width: float,
    height: float,
    cfg: LayoutConfig,
    fonts_bold: np.ndarray,
    fonts_italic: np.ndarray,
    nfkc: bool = True,
) -> PageLayout:
    if pc.n == 0:
        return empty_layout()
    pc, moved_from = _attach_accents(_fix_lam_alef(pc))
    ink, space = _classify(pc)
    ii = np.flatnonzero(ink)
    if ii.size == 0:
        return empty_layout()
    strong_r, strong_l = _directions(pc.codes[ii])
    X0 = pc.x0[ii]
    X1 = pc.x1[ii]
    Y0 = pc.y0[ii]
    Y1 = pc.y1[ii]
    B = pc.base[ii]
    R = pc.rotated[ii] if pc.rotated is not None else None
    G = Y1 - Y0
    fallback = np.where(pc.size[ii] > 0, pc.size[ii], 10.0).astype(np.float32)
    G = np.where(G > 0.5, G, fallback).astype(np.float32)
    if R is not None and np.any(R):
        G = np.where(R, np.maximum(fallback, 1.0), G).astype(np.float32)
    space_cum = np.cumsum(space)
    ws_before = np.zeros(ii.size, dtype=bool)
    ws_before[1:] = (space_cum[ii[1:] - 1] - space_cum[ii[:-1]]) > 0
    if ii.size > 1:
        gmax = np.maximum(G[1:], G[:-1])
        gap = X0[1:] - X1[:-1]
        same_box = (
            (np.abs(X0[1:] - X0[:-1]) < 0.01)
            & (np.abs(X1[1:] - X1[:-1]) < 0.01)
            & (np.abs(B[1:] - B[:-1]) < 0.01)
        )
        leftward = X1[1:] <= X0[:-1] + cfg.backtrack_tolerance * gmax
        rtl_pair = (strong_r[1:] | strong_r[:-1]) & ~strong_l[1:] & ~strong_l[:-1] & leftward
        gap = np.where(rtl_pair, X0[:-1] - X1[1:], gap)
        brk = (
            (np.abs(B[1:] - B[:-1]) > cfg.baseline_tolerance * gmax)
            | (gap < -cfg.backtrack_tolerance * gmax)
            | (gap > cfg.fragment_gap_ratio * gmax)
        ) & ~same_box
        space_gap = (gap > cfg.space_gap_ratio * gmax) & ~same_box
        if R is not None and np.any(R):
            both = R[1:] & R[:-1]
            cx = (X0 + X1) / 2
            cy = (Y0 + Y1) / 2
            far = np.hypot(cx[1:] - cx[:-1], cy[1:] - cy[:-1]) > cfg.fragment_gap_ratio * 1.7 * gmax
            brk = np.where(both, far, brk) | (R[1:] != R[:-1])
            space_gap = space_gap & ~both
    else:
        brk = np.zeros(0, dtype=bool)
        space_gap = np.zeros(0, dtype=bool)
    fstart = np.r_[0, np.flatnonzero(brk) + 1]
    fend = np.r_[fstart[1:], ii.size]
    fx0 = np.minimum.reduceat(X0, fstart)
    fx1 = np.maximum.reduceat(X1, fstart)
    fy0 = np.minimum.reduceat(Y0, fstart)
    fy1 = np.maximum.reduceat(Y1, fstart)
    mid = (fstart + fend - 1) // 2
    fbase = B[mid]
    fsize = G[mid]
    char_gap = np.zeros(ii.size, dtype=np.float32)
    if ii.size > 1:
        char_gap[1:] = np.maximum(gap, 0.0)
    char_gap[fstart] = 0.0
    frtl = np.add.reduceat(strong_r.astype(np.int64), fstart)
    fltr = np.add.reduceat(strong_l.astype(np.int64), fstart)
    page_rtl = int(frtl.sum()) > int(fltr.sum())

    def directed(line: np.ndarray) -> np.ndarray:
        return line[::-1] if int(frtl[line].sum()) > int(fltr[line].sum()) else line

    def row_lines(r: np.ndarray, *args: Any) -> list[np.ndarray]:
        pieces = [directed(x) for x in _split_row_lines(r, fx0, fx1, fsize, *args)]
        return pieces[::-1] if int(frtl[r].sum()) > int(fltr[r].sum()) else pieces

    fword = np.maximum.reduceat(char_gap, fstart)
    inner_space = np.zeros(ii.size, dtype=bool)
    if ii.size > 1:
        em = np.where(pc.size[ii] > 0, pc.size[ii], G).astype(np.float32)
        pair_em = np.maximum(em[1:], em[:-1])
        inside = ~brk & ~same_box
        typical = _fragment_median(gap, inside, fstart, ii.size)
        adaptive = (gap > typical + cfg.space_rise_ratio * pair_em) & (
            gap > cfg.space_floor_ratio * pair_em
        )
        loose = np.isfinite(typical) & (typical > cfg.space_floor_ratio * pair_em)
        space_gap = np.where(loose, adaptive, space_gap | adaptive) & inside
        if R is not None and np.any(R):
            space_gap = space_gap & ~(R[1:] & R[:-1])
        inner_space[1:] = ws_before[1:] | space_gap
    hidden = pc.invisible[ii] if pc.invisible is not None else None
    ocr_layer = hidden is not None and hidden.size > 0 and float(np.mean(hidden)) > 0.5
    ordered: list[tuple[np.ndarray, int, int, int, bool]] = []
    if cfg.ocr_layer_order and ocr_layer:
        ordered = _stream_lines(fbase, fx0, fx1, fy0, fy1, fsize, height, cfg)
    else:
        rows = _attach_scripts(_rows(fbase, fx0, fsize, cfg.row_tolerance), fbase, fx0, fx1, fsize)
        top, bottom = _band_rows(rows, fbase, fy0, fy1, fsize, height, cfg)
        block_id = 0
        for r in rows[:top]:
            for line in row_lines(r, cfg.fragment_gap_ratio):
                ordered.append((line, block_id, 0, BAND_TOP, True))
                block_id += 1
        blocks = _blocks(rows[top:bottom], fx0, fx1, fsize, fword, cfg, 0, page_rtl)
        column_left: list[float] = []
        for blk in blocks:
            bx0 = min(float(np.min(fx0[r])) for r in blk)
            column_left.append(bx0)
        col_rank = {x: i for i, x in enumerate(sorted(set(np.round(column_left, 0).tolist())))}
        for bi, blk in enumerate(blocks):
            col = col_rank[float(np.round(column_left[bi], 0))]
            row_right = np.asarray([float(np.max(fx1[r])) for r in blk])
            extent = (column_left[bi], float(np.max(row_right)))
            justified = len(blk) >= 4 and float(np.mean(extent[1] - row_right <= 1.0)) >= 0.5
            for r in blk:
                for li, line in enumerate(
                    row_lines(r, cfg.line_merge_gap_ratio, extent, justified)
                ):
                    ordered.append((line, block_id, col, BAND_NONE, li > 0))
            block_id += 1
        for r in rows[bottom:]:
            for line in row_lines(r, cfg.fragment_gap_ratio):
                ordered.append((line, block_id, 0, BAND_BOTTOM, True))
                block_id += 1
    nl = len(ordered)
    frag_seq = np.concatenate([o[0] for o in ordered]).astype(np.int64)
    frags_per_line = np.fromiter((len(o[0]) for o in ordered), dtype=np.int64, count=nl)
    line_of_frag = np.repeat(np.arange(nl, dtype=np.int64), frags_per_line)
    lblock = np.fromiter((o[1] for o in ordered), dtype=np.int32, count=nl)
    lcol = np.fromiter((o[2] for o in ordered), dtype=np.int16, count=nl)
    lband = np.fromiter((o[3] for o in ordered), dtype=np.int8, count=nl)
    force_para = np.fromiter((o[4] for o in ordered), dtype=bool, count=nl)
    flen = (fend[frag_seq] - fstart[frag_seq]).astype(np.int64)
    total = int(flen.sum())
    frag_out_start = np.cumsum(flen) - flen
    seq = np.repeat(fstart[frag_seq] - frag_out_start, flen) + np.arange(total)
    line_len = np.bincount(line_of_frag, weights=flen, minlength=nl).astype(np.int64)
    bounds = np.r_[0, np.cumsum(line_len)]
    starts_idx = bounds[:-1]
    sep = inner_space[seq].astype(np.int64)
    sep[frag_out_start] = 1
    sep[starts_idx] = 0
    lx0 = np.minimum.reduceat(X0[seq], starts_idx).astype(np.float32)
    lx1 = np.maximum.reduceat(X1[seq], starts_idx).astype(np.float32)
    ly0 = np.minimum.reduceat(Y0[seq], starts_idx).astype(np.float32)
    ly1 = np.maximum.reduceat(Y1[seq], starts_idx).astype(np.float32)
    lbase = B[seq[(bounds[:-1] + bounds[1:] - 1) // 2]].astype(np.float32)
    lgsize = np.maximum.reduceat(G[seq], starts_idx).astype(np.float32)
    chars = ii[seq]
    font = pc.font[chars]
    size = pc.size[chars]
    line_of_char = np.repeat(np.arange(nl, dtype=np.int64), line_len)
    has_font = font >= 0
    fidx = np.where(has_font, font, 0)
    cb = has_font & fonts_bold[fidx] if fonts_bold.size else np.zeros(font.size, dtype=bool)
    ci = has_font & fonts_italic[fidx] if fonts_italic.size else np.zeros(font.size, dtype=bool)
    denom = np.maximum(line_len, 1).astype(np.float32)
    lbold = (np.add.reduceat(cb.astype(np.float32), starts_idx) / denom).astype(np.float32)
    lital = (np.add.reduceat(ci.astype(np.float32), starts_idx) / denom).astype(np.float32)
    if R is not None:
        lrot = (np.add.reduceat(R[seq].astype(np.float32), starts_idx) / denom).astype(np.float32)
    else:
        lrot = np.zeros(nl, dtype=np.float32)
    size_code = np.round(size.astype(np.float64) * 10).astype(np.int64)
    good = size_code > 0
    lsize = lgsize.copy()
    mode = _mode_per_line(line_of_char[good], size_code[good], nl)
    ok = mode >= 0
    lsize[ok] = (mode[ok] / 10.0).astype(np.float32)
    lfont = _mode_per_line(line_of_char[has_font], font[has_font].astype(np.int64), nl).astype(
        np.int32
    )
    codes = pc.codes[chars]
    para = np.zeros(nl, dtype=np.int32)
    pid = 0
    block_lines: dict[int, list[int]] = {}
    for li in range(nl):
        block_lines.setdefault(int(lblock[li]), []).append(li)
    line_r = np.add.reduceat(strong_r[seq].astype(np.int64), starts_idx)
    line_l = np.add.reduceat(strong_l[seq].astype(np.int64), starts_idx)
    lrtl = line_r > line_l
    gx0 = np.where(lrtl, -lx1, lx0).astype(np.float32)
    gx1 = np.where(lrtl, -lx0, lx1).astype(np.float32)
    block_geom = {b: _block_geometry(ls, gx0, gx1, lbase, lgsize) for b, ls in block_lines.items()}
    word_starts = np.flatnonzero(sep == 1)
    k = np.searchsorted(word_starts, starts_idx, side="right")
    first_end = np.where(
        k < word_starts.size,
        word_starts[np.minimum(k, max(word_starts.size - 1, 0))]
        if word_starts.size
        else bounds[1:],
        bounds[1:],
    )
    first_end = np.minimum(first_end, bounds[1:]) - 1
    first_w = np.where(lrtl, lx1 - X0[seq[first_end]], X1[seq[first_end]] - lx0).astype(np.float32)
    paras = _Paragraphs(
        gx0,
        gx1,
        lbase,
        lsize,
        lgsize,
        lbold,
        lblock,
        first_w,
        _line_tails(codes, bounds),
        _line_heads(codes, sep, bounds),
        block_geom,
        cfg,
        max(cfg.size_change_ratio, 0.25) if ocr_layer else cfg.size_change_ratio,
    )
    started = True
    for li in range(1, nl):
        cur_block = int(lblock[li])
        prev_block = int(lblock[li - 1])
        if lband[li] != BAND_NONE or lband[li - 1] != BAND_NONE or force_para[li]:
            new = True
        elif cur_block != prev_block:
            new = not paras.continues(li)
        else:
            new = paras.within(li, started)
        if new:
            pid += 1
        started = new
        para[li] = pid
    n_paragraphs = pid + 1
    nsep = sep
    sepcode = np.full(seq.size, 32, dtype=np.uint32)
    line_first = bounds[:-1]
    if nl > 1:
        new_para = np.r_[False, para[1:] != para[:-1]]
        nsep[line_first[1:]] = np.where(new_para[1:], 2, 1)
        sepcode[line_first[1:]] = 10
    lengths = nsep + 1
    total = int(lengths.sum())
    out = np.repeat(sepcode, lengths)
    char_pos = np.cumsum(lengths) - 1
    out[char_pos] = codes
    srcmap = np.full(total, -1, dtype=np.int32)
    srcmap[char_pos] = (moved_from[chars] if moved_from is not None else chars).astype(np.int32)
    bad = (out > 0x10FFFF) | ((out >= 0xD800) & (out < 0xE000))
    if np.any(bad):
        out[bad] = 0xFFFD
    text = out.astype("<u4").tobytes().decode("utf-32-le")
    lcs = char_pos[line_first].astype(np.int32)
    lce = (char_pos[bounds[1:] - 1] + 1).astype(np.int32)
    if nfkc:
        text, srcmap, lcs, lce = _nfkc_lines(text, srcmap, lcs, lce)
    return PageLayout(
        text=text,
        srcmap=srcmap,
        line_char_start=lcs.astype(np.int32),
        line_char_end=lce.astype(np.int32),
        line_x0=lx0,
        line_y0=ly0,
        line_x1=lx1,
        line_y1=ly1,
        line_base=lbase,
        line_size=lsize,
        line_bold=lbold,
        line_italic=lital,
        line_font=lfont,
        line_nchars=line_len.astype(np.int32),
        line_column=lcol,
        line_block=lblock,
        line_para=para,
        line_band=lband,
        line_rotated=lrot,
        n_paragraphs=n_paragraphs,
        n_ink=int(ii.size),
    )


def _mode_per_line(line: np.ndarray, value: np.ndarray, nl: int) -> np.ndarray:
    out = np.full(nl, -1, dtype=np.int64)
    if line.size == 0:
        return out
    span = int(value.max()) + 1
    uniq, counts = np.unique(line * span + value, return_counts=True)
    ul = uniq // span
    uv = uniq % span
    order = np.lexsort((-counts, ul))
    ul = ul[order]
    first = np.r_[True, ul[1:] != ul[:-1]]
    out[ul[first]] = uv[order][first]
    return out


_BULLET_RE = re.compile(r"^(?:[•◦▪▫‣⁃●○■□►▶∙·]|[–—*]\s?(?=[^\W\d_])|-\s)")
_ENUMERATOR_RE = re.compile(
    r"^(?:\(?(?:\d{1,3}|[^\W\d_]|[ivxlcdm]{1,5}|[IVXLCDM]{1,5})[.)]|\((?:\d{1,3}|[^\W\d_]|[ivxlcdm]{1,5})\))\s"
)


def _line_heads(codes: np.ndarray, sep: np.ndarray, bounds: np.ndarray) -> list[str]:
    out = []
    for li in range(len(bounds) - 1):
        b = int(bounds[li])
        e = min(int(bounds[li + 1]), b + 8)
        out.append(
            "".join(
                (" " if k > b and sep[k] else "")
                + (chr(int(codes[k])) if codes[k] <= 0x10FFFF else "")
                for k in range(b, e)
            )
        )
    return out


def _line_tails(codes: np.ndarray, bounds: np.ndarray) -> list[str]:
    out = []
    for li in range(len(bounds) - 1):
        s = max(int(bounds[li]), int(bounds[li + 1]) - 4)
        out.append("".join(chr(int(c)) if c <= 0x10FFFF else "" for c in codes[s : bounds[li + 1]]))
    return out


def _block_geometry(
    block: list[int], lx0: np.ndarray, lx1: np.ndarray, lbase: np.ndarray, lgsize: np.ndarray
) -> tuple[float, float, float]:
    xs = lx0[block]
    if len(block) > 2:
        left = float(np.percentile(xs, 10))
        right = float(np.percentile(lx1[block], 90))
    else:
        left = float(np.min(xs))
        right = float(np.max(lx1[block]))
    bases = lbase[block]
    sizes = np.maximum(lgsize[block], 1.0)
    diffs = bases[:-1] - bases[1:]
    rel = diffs / np.maximum(sizes[:-1], sizes[1:])
    rel = rel[diffs > 0.5]
    spacing = float(np.median(rel)) if rel.size else 1.2
    return left, right, spacing


@dataclass
class _Paragraphs:
    lx0: np.ndarray
    lx1: np.ndarray
    lbase: np.ndarray
    lsize: np.ndarray
    lgsize: np.ndarray
    lbold: np.ndarray
    lblock: np.ndarray
    first_w: np.ndarray
    tails: list[str]
    heads: list[str]
    geom: dict[int, tuple[float, float, float]]
    cfg: LayoutConfig
    size_tolerance: float = 0.05

    def _size(self, li: int) -> float:
        return float(self.lsize[li]) or float(self.lgsize[li])

    def _same_style(self, a: int, b: int) -> bool:
        sa, sb = self._size(a), self._size(b)
        if abs(sa - sb) > self.size_tolerance * max(sa, sb, 1.0):
            return False
        return (self.lbold[a] >= 0.5) == (self.lbold[b] >= 0.5)

    def _ended_early(self, prev: int, li: int, right: float) -> bool:
        room = right - float(self.lx1[prev])
        needed = float(self.first_w[li]) + self.cfg.space_gap_ratio * self._size(li)
        return ends_with_terminal(self.tails[prev]) and room > needed

    def _gap_break(self, prev: int, li: int, spacing: float) -> bool:
        dy = float(self.lbase[prev] - self.lbase[li])
        gbig = max(float(self.lgsize[prev]), float(self.lgsize[li]), 1.0)
        big = max(self._size(prev), self._size(li), 1.0)
        return (
            dy > self.cfg.paragraph_gap_ratio * spacing * gbig
            or dy > self.cfg.paragraph_gap_max_ratio * big
        )

    def within(self, li: int, prev_started: bool) -> bool:
        prev = li - 1
        cfg = self.cfg
        if not self._same_style(prev, li):
            return True
        left, right, spacing = self.geom[int(self.lblock[li])]
        if self._gap_break(prev, li, spacing):
            return True
        size_b = self._size(li)
        ind_b = float(self.lx0[li]) - left
        ind_a = float(self.lx0[prev]) - left
        if (
            cfg.indent_min_ratio * size_b < ind_b < cfg.indent_max_ratio * size_b
            and ind_a <= cfg.indent_min_ratio * self._size(prev)
        ):
            nxt = li + 1
            same_next = nxt < len(self.lx0) and int(self.lblock[nxt]) == int(self.lblock[li])
            hanging = prev_started and (
                not same_next or abs(float(self.lx0[nxt]) - float(self.lx0[li])) < 1.0
            )
            if not hanging:
                return True
        indent = cfg.indent_min_ratio * size_b
        if ind_a > indent and ind_b <= 0.5 * indent and not prev_started:
            return True
        head = self.heads[li]
        if _BULLET_RE.match(head):
            return True
        if _ENUMERATOR_RE.match(head):
            tail = self.tails[prev].rstrip()
            closed = ends_with_terminal(tail) or tail.endswith((";", ":"))
            short = right - float(self.lx1[prev]) > 2.0 * size_b
            if closed or short or (prev_started and _ENUMERATOR_RE.match(self.heads[prev])):
                return True
        return self._ended_early(prev, li, right)

    def continues(self, li: int) -> bool:
        prev = li - 1
        if not self._same_style(prev, li):
            return False
        left_a, right_a, spacing = self.geom[int(self.lblock[prev])]
        left_b = self.geom[int(self.lblock[li])][0]
        if float(self.lbase[li]) < float(self.lbase[prev]) and self._gap_break(prev, li, spacing):
            return False
        if float(self.lx0[li]) - left_b > self.cfg.indent_min_ratio * self._size(li):
            return False
        return not self._ended_early(prev, li, right_a)
