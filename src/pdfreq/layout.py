from __future__ import annotations

import unicodedata
from dataclasses import dataclass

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


def _find_gutter(
    rows: list[np.ndarray], fx0: np.ndarray, fx1: np.ndarray, fsize: np.ndarray, cfg: LayoutConfig
) -> tuple[float, list[tuple[int, int]]] | None:
    candidates: list[float] = []
    for r in rows:
        if len(r) < 2:
            continue
        xs0 = fx0[r]
        xs1 = fx1[r]
        gaps = xs0[1:] - xs1[:-1]
        need = np.maximum(
            cfg.column_gap_min_ratio * np.maximum(fsize[r][1:], fsize[r][:-1]),
            cfg.column_gap_min_points,
        )
        for j in np.flatnonzero(gaps >= need).tolist():
            candidates.append(float((xs1[j] + xs0[j + 1]) / 2))
    if not candidates:
        return None
    cand = np.round(np.asarray(candidates) / 4.0) * 4.0
    uniq = np.unique(cand)
    best: tuple[int, float, list[tuple[int, int]]] | None = None
    for m in uniq.tolist():
        compatible = np.empty(len(rows), dtype=bool)
        split = np.empty(len(rows), dtype=bool)
        for i, r in enumerate(rows):
            a = fx0[r]
            b = fx1[r]
            compatible[i] = not bool(np.any((a < m) & (b > m)))
            split[i] = bool(np.any(b <= m)) and bool(np.any(a >= m))
        runs: list[tuple[int, int]] = []
        score = 0
        i = 0
        while i < len(rows):
            if not compatible[i]:
                i += 1
                continue
            j = i
            while j < len(rows) and compatible[j]:
                j += 1
            s = int(np.sum(split[i:j]))
            if s >= cfg.column_min_rows:
                runs.append((i, j))
                score += s
            i = j
        if runs and (best is None or score > best[0]):
            best = (score, m, runs)
    if best is None:
        return None
    return best[1], best[2]


def _blocks(
    rows: list[np.ndarray],
    fx0: np.ndarray,
    fx1: np.ndarray,
    fsize: np.ndarray,
    cfg: LayoutConfig,
    depth: int,
) -> list[list[np.ndarray]]:
    rows = [r for r in rows if len(r)]
    if not rows:
        return []
    if depth >= cfg.column_max_depth:
        return [rows]
    found = _find_gutter(rows, fx0, fx1, fsize, cfg)
    if found is None:
        return [rows]
    m, runs = found
    out: list[list[np.ndarray]] = []
    pos = 0
    for start, end in runs:
        if start > pos:
            out.extend(_blocks(rows[pos:start], fx0, fx1, fsize, cfg, depth + 1))
        seg = rows[start:end]
        centers = [(fx0[r] + fx1[r]) / 2 for r in seg]
        left = [r[c < m] for r, c in zip(seg, centers)]
        right = [r[c >= m] for r, c in zip(seg, centers)]
        out.extend(_blocks(left, fx0, fx1, fsize, cfg, depth + 1))
        out.extend(_blocks(right, fx0, fx1, fsize, cfg, depth + 1))
        pos = end
    if pos < len(rows):
        out.extend(_blocks(rows[pos:], fx0, fx1, fsize, cfg, depth + 1))
    return out


def _split_row_lines(
    row: np.ndarray, fx0: np.ndarray, fx1: np.ndarray, fsize: np.ndarray, gap_ratio: float
) -> list[np.ndarray]:
    if len(row) == 1:
        return [row]
    gaps = fx0[row][1:] - fx1[row][:-1]
    limit = gap_ratio * np.maximum(fsize[row][1:], fsize[row][:-1])
    cuts = np.flatnonzero(gaps > limit) + 1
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
    ink, space = _classify(pc)
    ii = np.flatnonzero(ink)
    if ii.size == 0:
        return empty_layout()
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
    inner_space = np.zeros(ii.size, dtype=bool)
    if ii.size > 1:
        inner_space[1:] = ws_before[1:] | space_gap
    rows = _rows(fbase, fx0, fsize, cfg.row_tolerance)
    top, bottom = _band_rows(rows, fbase, fy0, fy1, fsize, height, cfg)
    ordered: list[tuple[np.ndarray, int, int, int, bool]] = []
    block_id = 0
    for r in rows[:top]:
        for line in _split_row_lines(r, fx0, fx1, fsize, cfg.fragment_gap_ratio):
            ordered.append((line, block_id, 0, BAND_TOP, True))
            block_id += 1
    blocks = _blocks(rows[top:bottom], fx0, fx1, fsize, cfg, 0)
    column_left: list[float] = []
    for blk in blocks:
        bx0 = min(float(np.min(fx0[r])) for r in blk)
        column_left.append(bx0)
    col_rank = {x: i for i, x in enumerate(sorted(set(np.round(column_left, 0).tolist())))}
    for bi, blk in enumerate(blocks):
        col = col_rank[float(np.round(column_left[bi], 0))]
        for r in blk:
            for li, line in enumerate(
                _split_row_lines(r, fx0, fx1, fsize, cfg.line_merge_gap_ratio)
            ):
                ordered.append((line, block_id, col, BAND_NONE, li > 0))
        block_id += 1
    for r in rows[bottom:]:
        for line in _split_row_lines(r, fx0, fx1, fsize, cfg.fragment_gap_ratio):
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
    block_geom = {b: _block_geometry(ls, lx0, lx1, lbase, lgsize) for b, ls in block_lines.items()}
    tails = _line_tails(codes, bounds)
    for li in range(1, nl):
        cur_block = int(lblock[li])
        if (
            cur_block != int(lblock[li - 1])
            or lband[li] != BAND_NONE
            or lband[li - 1] != BAND_NONE
            or force_para[li]
        ):
            new = True
        else:
            new = _paragraph_break(
                li, block_geom[cur_block], lx0, lx1, lbase, lsize, lgsize, lbold, tails, cfg
            )
        if new:
            pid += 1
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
    srcmap[char_pos] = chars.astype(np.int32)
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
    diffs = bases[:-1] - bases[1:]
    diffs = diffs[diffs > 0.5]
    if diffs.size:
        spacing = float(np.median(diffs))
    else:
        spacing = float(np.max(lgsize[block])) * 1.2
    return left, right, spacing


def _paragraph_break(
    li: int,
    geom: tuple[float, float, float],
    lx0: np.ndarray,
    lx1: np.ndarray,
    lbase: np.ndarray,
    lsize: np.ndarray,
    lgsize: np.ndarray,
    lbold: np.ndarray,
    tails: list[str],
    cfg: LayoutConfig,
) -> bool:
    prev = li - 1
    left, right, spacing = geom
    size_a = float(lsize[prev]) or float(lgsize[prev])
    size_b = float(lsize[li]) or float(lgsize[li])
    big = max(size_a, size_b, 1.0)
    if abs(size_a - size_b) > cfg.size_change_ratio * big:
        return True
    if (lbold[prev] >= 0.5) != (lbold[li] >= 0.5):
        return True
    dy = float(lbase[prev] - lbase[li])
    if dy > cfg.paragraph_gap_ratio * spacing or dy > cfg.paragraph_gap_max_ratio * big:
        return True
    width = max(right - left, 1.0)
    ind_b = float(lx0[li]) - left
    ind_a = float(lx0[prev]) - left
    if (
        cfg.indent_min_ratio * size_b < ind_b < cfg.indent_max_ratio * size_b
        and ind_a <= cfg.indent_min_ratio * size_a
    ):
        return True
    return bool(
        float(lx1[prev]) < right - cfg.short_line_fraction * width
        and ends_with_terminal(tails[prev])
    )
