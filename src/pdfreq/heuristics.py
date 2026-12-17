"""Layout and role heuristics with every threshold exposed in :class:`LayoutConfig`."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from typing import Any

import numpy as np


class Role(IntEnum):
    """Role of a line (and of every token on it)."""

    BODY = 0
    HEADING = 1
    FOOTNOTE = 2
    CAPTION = 3
    HEADER_FOOTER = 4

    @classmethod
    def parse(cls, value: Any) -> Role:
        if isinstance(value, Role):
            return value
        if isinstance(value, (int, np.integer)):
            return cls(int(value))
        key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "header": "header_footer",
            "footer": "header_footer",
            "furniture": "header_footer",
        }
        key = aliases.get(key, key)
        try:
            return cls[key.upper()]
        except KeyError:
            raise ValueError(
                f"unknown role {value!r}; expected one of {[r.label for r in cls]}"
            ) from None

    @property
    def label(self) -> str:
        return self.name.lower()


ROLE_NAMES = tuple(r.label for r in Role)


@dataclass(frozen=True)
class LayoutConfig:
    """Thresholds for geometry reconstruction and role detection.

    Ratios ending in ``_ratio`` are relative to the local font size (em) unless noted.
    ``caption_words`` replaces the built-in multilingual list of caption labels when non-empty.
    """

    baseline_tolerance: float = 0.5
    backtrack_tolerance: float = 0.5
    fragment_gap_ratio: float = 1.5
    space_gap_ratio: float = 0.22
    space_rise_ratio: float = 0.1
    space_floor_ratio: float = 0.06
    line_merge_gap_ratio: float = 3.0
    row_tolerance: float = 0.5
    column_gap_min_ratio: float = 0.6
    column_gap_min_points: float = 5.0
    column_gap_word_ratio: float = 1.3
    column_trusted_rows: int = 6
    column_min_rows: int = 3
    ocr_layer_order: bool = True
    column_max_depth: int = 8
    band_fraction: float = 0.075
    furniture_fraction: float = 0.12
    band_gap_ratio: float = 1.4
    paragraph_gap_ratio: float = 1.45
    paragraph_gap_max_ratio: float = 2.2
    size_change_ratio: float = 0.05
    indent_min_ratio: float = 0.8
    indent_max_ratio: float = 6.0
    short_line_fraction: float = 0.12
    header_footer_share: float = 0.25
    header_footer_min_pages: int = 2
    heading_size_ratio: float = 1.15
    heading_max_lines: int = 6
    heading_max_words: int = 20
    bold_heading_max_words: int = 12
    bold_standalone_headings: bool = True
    caps_headings: bool = True
    band_furniture: bool = True
    bold_common_share: float = 0.5
    footnote_size_ratio: float = 0.92
    footnote_region: float = 0.35
    caption_max_lines: int = 4
    caption_image_distance: float = 48.0
    caption_words: tuple[str, ...] = ()
    quality_min_chars: int = 50
    image_max_depth: int = 2


CAPTION_WORDS: tuple[str, ...] = (
    "figure",
    "fig",
    "figura",
    "figuur",
    "figur",
    "figurë",
    "fig.",
    "kuva",
    "kuvio",
    "rysunek",
    "rys",
    "obrázek",
    "obrázok",
    "obr",
    "slika",
    "sl",
    "abbildung",
    "abb",
    "bild",
    "ábra",
    "attēls",
    "joonis",
    "paveikslas",
    "pav",
    "şekil",
    "resim",
    "εικόνα",
    "σχήμα",
    "рисунок",
    "рис",
    "малюнок",
    "слика",
    "фигура",
    "gambar",
    "rajah",
    "hình",
    "איור",
    "شكل",
    "तस्वीर",
    "चित्र",
    "图",
    "圖",
    "図",
    "그림",
    "illustration",
    "table",
    "tab",
    "tabelle",
    "tabella",
    "tabla",
    "tabel",
    "tabela",
    "tabell",
    "tableau",
    "tablica",
    "tabulka",
    "tabuľka",
    "táblázat",
    "taulukko",
    "tabula",
    "lentelė",
    "cuadro",
    "quadro",
    "tablo",
    "πίνακας",
    "таблица",
    "табл",
    "таблиця",
    "табела",
    "jadual",
    "bảng",
    "טבלה",
    "جدول",
    "तालिका",
    "表",
    "표",
    "chart",
    "graph",
    "grafik",
    "graf",
    "gráfico",
    "grafico",
    "grafiek",
    "grafikon",
    "diagram",
    "diagramm",
    "schema",
    "scheme",
    "esquema",
    "plate",
    "exhibit",
    "listing",
    "algorithm",
    "map",
    "karte",
    "mapa",
)
PAGE_NUMBER_RE = re.compile(
    r"^[\s\-–—\[\(|]*(?:[^\W\d_]{1,12}(?:\.\s*|\s+)|[^\W\d_]{1,3}[-–]?(?=#))?"
    r"(?:#(?:\s?[-–]\s?#)?|(?=[ivxl])(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))"
    r"(?:\s*(?:[^\W\d_]{1,5}|/|\|)\s*#)?[\s\-–—\]\)|]*$"
)
_FURNITURE_CUE_RE = re.compile(
    r"(?:https?://|\bwww\.|\bdoi\s*:|\bdoi\.org/|©|\(c\)\s*\d{4}|\bet al\b|[\w.-]+@[\w-]+\.\w)",
    re.IGNORECASE,
)
_RUNNING_RE = re.compile(
    r"^\s*(?:\d{1,4}\s*[|·•—–-]\s*\S.{2,}|\S.{2,}?[^\d\s.,:;(]\s*[|·•—–-]?\s+\d{1,4})\s*$"
)
_CAPTION_SEPARATOR_RE = re.compile(r"^\s*(?:[:.–—|]|$)")
_LETTER_RUN_RE = re.compile(r"[^\W\d_]{3,}")
_GENERIC_CAPTION_RE = re.compile(r"^\s*[^\W\d_]{2,15}\.?\s*\d+(?:[.\-–]\d+)*\s*[:.–—|](?=\s|$)")


@lru_cache(maxsize=8)
def caption_pattern(words: tuple[str, ...]) -> re.Pattern[str]:
    alternatives = "|".join(
        sorted((re.escape(w.rstrip(".")) for w in words if w.strip()), key=len, reverse=True)
    )
    return re.compile(
        rf"^\s*(?:{alternatives})\.?\s*(?:\d+(?:[.\-–]\d+)*|[IVXLCivxlc]+)(?![^\W\d_])",
        re.IGNORECASE,
    )


_NUMBERING_RE = re.compile(r"^\s*(?:[0-9]+(?:\.[0-9]+)*\.?|[ivxlcdm]+\.|[a-z]\))\s+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\d+")
_MARKER_RE = re.compile(r"^\s*(?:[0-9]{1,3}|[*†‡§¶]+|[¹²³⁴⁵⁶⁷⁸⁹⁰]+)")
_TERMINAL_RE = re.compile(r"[.!?:…][\"'”’»)\]]*$")


def furniture_key(text: str) -> str:
    return _WS_RE.sub(" ", _DIGITS_RE.sub("#", text.casefold())).strip()


def title_key(text: str) -> str:
    return _WS_RE.sub(" ", _NUMBERING_RE.sub("", text.casefold())).strip(" .:")


def ends_with_terminal(text: str) -> bool:
    return bool(_TERMINAL_RE.search(text.rstrip()))


def weighted_mode(values: np.ndarray, weights: np.ndarray, step: float = 0.5) -> float:
    if values.size == 0:
        return 0.0
    keys = np.round(values / step).astype(np.int64)
    uniq, inv = np.unique(keys, return_inverse=True)
    totals = np.bincount(inv, weights=weights)
    return float(uniq[int(np.argmax(totals))] * step)


@dataclass
class LineView:
    page: np.ndarray
    text: list[str]
    size: np.ndarray
    bold: np.ndarray
    nchars: np.ndarray
    x0: np.ndarray
    y0: np.ndarray
    x1: np.ndarray
    y1: np.ndarray
    band: np.ndarray
    para: np.ndarray
    rotated: np.ndarray | None = None


def body_font_size(size: np.ndarray, nchars: np.ndarray) -> float:
    mask = size > 0
    if not np.any(mask):
        return 0.0
    return weighted_mode(size[mask], nchars[mask].astype(np.float64), 0.5)


def assign_roles(
    lines: LineView,
    page_heights: np.ndarray,
    n_pages: int,
    images: list[list[tuple[float, float, float, float]]],
    outline_titles: list[str],
    cfg: LayoutConfig,
) -> tuple[np.ndarray, float]:
    n = len(lines.text)
    role = np.full(n, int(Role.BODY), dtype=np.uint8)
    if n == 0:
        return role, 0.0
    body = body_font_size(lines.size, lines.nchars)

    keys = [furniture_key(t) for t in lines.text]
    heights = np.asarray(page_heights, dtype=np.float64)
    line_h = (
        heights[np.minimum(lines.page.astype(np.int64), max(heights.size - 1, 0))]
        if heights.size
        else np.zeros(n)
    )
    reach = line_h * cfg.furniture_fraction
    side = np.where(
        lines.band > 0,
        lines.band,
        np.where(
            (line_h > 0) & (lines.y1 >= line_h - reach),
            1,
            np.where((line_h > 0) & (lines.y0 <= reach), 2, 0),
        ),
    ).astype(np.int64)
    ymid = (lines.y0 + lines.y1).astype(np.float64) / 2
    exact = [_WS_RE.sub(" ", t.casefold()).strip() for t in lines.text]
    seen: dict[tuple[int, str], list[tuple[int, float]]] = {}
    for i in range(n):
        if side[i] and keys[i]:
            seen.setdefault((int(side[i]), keys[i]), []).append(
                (int(lines.page[i]), float(ymid[i]))
            )
            seen.setdefault((-int(side[i]), exact[i]), []).append(
                (int(lines.page[i]), float(ymid[i]))
            )
    need = max(cfg.header_footer_min_pages, math.ceil(cfg.header_footer_share * n_pages))
    if n_pages < cfg.header_footer_min_pages:
        need = cfg.header_footer_min_pages

    single = (
        np.r_[lines.para[1:] != lines.para[:-1], True]
        & np.r_[True, lines.para[1:] != lines.para[:-1]]
    )
    captions_re = caption_pattern(tuple(cfg.caption_words) or CAPTION_WORDS)

    def repeats(i: int) -> bool:
        if lines.band[i] > 0:
            return len({p for p, _ in seen[(int(side[i]), keys[i])]}) >= need
        hits = seen[(-int(side[i]), exact[i])]
        tol = max(6.0, float(lines.size[i]))
        return len({p for p, y in hits if abs(y - float(ymid[i])) <= tol}) >= need

    for i in range(n):
        if not side[i]:
            continue
        key = keys[i]
        if not key:
            continue
        number = bool(PAGE_NUMBER_RE.match(key))
        bare = number and len(key) <= 12 and not any(ch.isalpha() for ch in key.replace("of", ""))
        plain = len(lines.text[i]) <= 24 and lines.bold[i] < 0.5 and lines.size[i] <= body * 1.05
        paged = (
            bool(_RUNNING_RE.match(lines.text[i]))
            and lines.size[i] <= body * 1.2
            and bool(single[i])
            and not captions_re.match(lines.text[i])
        )
        if repeats(i) or (number and (lines.band[i] > 0 or plain or bare)) or paged:
            role[i] = Role.HEADER_FOOTER
    slots = {
        (int(lines.band[i]), round(float(lines.size[i]) * 2) / 2, lines.bold[i] >= 0.5)
        for i in range(n)
        if role[i] == Role.HEADER_FOOTER and lines.band[i] > 0
    }
    for i in range(n):
        slot = (int(lines.band[i]), round(float(lines.size[i]) * 2) / 2, lines.bold[i] >= 0.5)
        if (
            lines.band[i] > 0
            and abs(float(lines.size[i]) - body) > 0.04 * body
            and role[i] != Role.HEADER_FOOTER
            and keys[i]
            and slot in slots
            and single[i]
            and not captions_re.match(lines.text[i])
        ):
            role[i] = Role.HEADER_FOOTER
    if cfg.band_furniture and n and lines.rotated is not None and lines.rotated.size:
        for i in np.flatnonzero(lines.rotated).tolist():
            if role[i] != Role.HEADER_FOOTER and _FURNITURE_CUE_RE.search(lines.text[i]):
                role[i] = Role.HEADER_FOOTER
    if cfg.band_furniture and n:
        local = _page_body(lines, body)
        line_body = local[np.minimum(lines.page.astype(np.int64), max(local.size - 1, 0))]
        base_para = int(lines.para.min())
        para_lines = np.bincount(lines.para - base_para)
        for i in range(n):
            if lines.band[i] == 0 or role[i] == Role.HEADER_FOOTER or not keys[i]:
                continue
            if para_lines[lines.para[i] - base_para] > 3:
                continue
            if lines.size[i] > line_body[i] * 0.9 and not _FURNITURE_CUE_RE.search(lines.text[i]):
                continue
            noted = lines.band[i] == 2 and bool(_MARKER_RE.match(lines.text[i]))
            if not (noted or captions_re.match(lines.text[i])):
                role[i] = Role.HEADER_FOOTER

    outline_keys = {title_key(t) for t in outline_titles if t.strip()}
    captions = caption_pattern(tuple(cfg.caption_words) or CAPTION_WORDS)
    para_ids = lines.para
    starts = np.flatnonzero(np.r_[True, para_ids[1:] != para_ids[:-1]])
    ends = np.r_[starts[1:], n]
    nlines = ends - starts
    hf = np.add.reduceat((role == Role.HEADER_FOOTER).astype(np.int64), starts) > 0
    size_mean = np.add.reduceat(lines.size.astype(np.float64), starts) / nlines
    bold_mean = np.add.reduceat(lines.bold.astype(np.float64), starts) / nlines
    first_page = lines.page[starts].astype(np.int64)
    page_h = (
        np.where(
            first_page < heights.size,
            heights[np.minimum(first_page, max(heights.size - 1, 0))],
            0.0,
        )
        if heights.size
        else np.zeros(starts.size)
    )
    first_y1 = lines.y1[starts].astype(np.float64)
    is_footnote = (
        (body > 0)
        & (size_mean > 0)
        & (size_mean <= body * cfg.footnote_size_ratio)
        & (page_h > 0)
        & (first_y1 <= page_h * cfg.footnote_region)
    )
    local = _page_body(lines, body)
    page_body = (
        np.maximum(local[np.minimum(first_page, max(local.size - 1, 0))], body)
        if local.size
        else np.full(starts.size, body)
    )
    big = (
        (body > 0)
        & (size_mean >= page_body * cfg.heading_size_ratio)
        & (nlines <= cfg.heading_max_lines)
    )
    chars = lines.nchars.astype(np.float64)
    bold_share = float(np.sum(lines.bold * chars) / max(float(np.sum(chars)), 1.0))
    boldish = (bold_mean >= 0.5) & (nlines <= 2) & (bold_share < cfg.bold_common_share)
    if lines.rotated is not None and lines.rotated.size:
        upright = (np.add.reduceat(lines.rotated.astype(np.float64), starts) / nlines) < 0.5
        big &= upright
        boldish &= upright
        is_footnote &= upright
    is_footnote = _footnote_blocks(lines, role, starts, ends, size_mean, is_footnote)
    for k in range(starts.size):
        if hf[k]:
            continue
        s, e = int(starts[k]), int(ends[k])
        first_text = lines.text[s]
        label = captions.match(first_text)
        if label or _GENERIC_CAPTION_RE.match(first_text):
            page = int(first_page[k])
            idx = np.arange(s, e)
            near = _near_image(lines, idx, images[page] if page < len(images) else [], cfg)
            marked = label is not None and bool(
                _CAPTION_SEPARATOR_RE.match(first_text[label.end() :])
            )
            smaller = size_mean[k] < page_body[k] * 0.95
            short = nlines[k] <= cfg.caption_max_lines
            if near or (
                label
                and ((short and smaller) or (marked and nlines[k] <= 4 * cfg.caption_max_lines))
            ):
                role[s:e] = Role.CAPTION
                continue
        if is_footnote[k]:
            role[s:e] = Role.FOOTNOTE
            continue
        text = " ".join(lines.text[s:e]).strip()
        if not text or not _wordy(text):
            continue
        words = len(text.split())
        matches = title_key(text) in outline_keys if outline_keys else False
        terminal = ends_with_terminal(text)
        if (
            big[k]
            and words <= cfg.heading_max_words
            and (not terminal or nlines[k] == 1 or matches)
        ):
            role[s:e] = Role.HEADING
            continue
        if boldish[k] and words <= cfg.bold_heading_max_words:
            short = nlines[k] == 1 and words <= cfg.bold_heading_max_words - 2
            standalone = cfg.bold_standalone_headings and (not terminal or short)
            if matches or standalone:
                role[s:e] = Role.HEADING
                continue
        if (
            cfg.caps_headings
            and nlines[k] <= 2
            and words <= cfg.bold_heading_max_words
            and not terminal
            and size_mean[k] >= body * 0.95
            and _shouting(text)
        ):
            role[s:e] = Role.HEADING
    return role, body


def _page_body(lines: LineView, body: float, min_chars: int = 200) -> np.ndarray:
    if lines.page.size == 0:
        return np.zeros(0)
    n_pages = int(np.max(lines.page)) + 1
    out = np.full(n_pages, body, dtype=np.float64)
    for p in np.unique(lines.page).tolist():
        sel = lines.page == p
        chars = lines.nchars[sel]
        if int(np.sum(chars)) >= min_chars:
            out[p] = body_font_size(lines.size[sel], chars)
    return out


def _wordy(text: str) -> bool:
    letters = sum(ch.isalpha() for ch in text)
    visible = sum(not ch.isspace() for ch in text)
    return visible > 0 and letters >= 0.6 * visible and _LETTER_RUN_RE.search(text) is not None


def _shouting(text: str) -> bool:
    cased = [ch for ch in text if ch.isalpha() and ch.lower() != ch.upper()]
    if len(cased) < 4:
        return False
    return sum(ch.isupper() for ch in cased) >= 0.85 * len(cased)


def _footnote_blocks(
    lines: LineView,
    role: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    size_mean: np.ndarray,
    candidate: np.ndarray,
) -> np.ndarray:
    out = candidate.copy()
    if not np.any(candidate):
        return out
    px0 = np.minimum.reduceat(lines.x0.astype(np.float64), starts)
    px1 = np.maximum.reduceat(lines.x1.astype(np.float64), starts)
    py0 = np.minimum.reduceat(lines.y0.astype(np.float64), starts)
    py1 = np.maximum.reduceat(lines.y1.astype(np.float64), starts)
    page = lines.page[starts].astype(np.int64)
    furniture = np.add.reduceat((role == Role.HEADER_FOOTER).astype(np.int64), starts) > 0
    for k in np.flatnonzero(candidate).tolist():
        same = np.flatnonzero((page == page[k]) & ~furniture)
        overlap = (np.minimum(px1[same], px1[k]) - np.maximum(px0[same], px0[k])) > 0
        same = same[overlap & (same != k)]
        below = same[py1[same] < py0[k] + 0.5]
        if np.any(size_mean[below] > size_mean[k] * 1.08):
            out[k] = False
            continue
        above = same[(py0[same] > py1[k] - 0.5) & (py0[same] - py1[k] < 2.5 * size_mean[k])]
        alike = above[np.abs(size_mean[above] - size_mean[k]) <= 0.06 * size_mean[k]]
        if np.any(~candidate[alike]):
            out[k] = False
    changed = True
    while changed:
        changed = False
        for k in np.flatnonzero(out).tolist():
            same = np.flatnonzero((page == page[k]) & ~furniture & (np.arange(page.size) != k))
            overlap = (np.minimum(px1[same], px1[k]) - np.maximum(px0[same], px0[k])) > 0
            above = same[
                overlap & (py0[same] > py1[k] - 0.5) & (py0[same] - py1[k] < 2.5 * size_mean[k])
            ]
            alike = above[np.abs(size_mean[above] - size_mean[k]) <= 0.06 * size_mean[k]]
            if np.any(candidate[alike] & ~out[alike]):
                out[k] = False
                changed = True
    return out


def _near_image(
    lines: LineView,
    idx: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    cfg: LayoutConfig,
) -> bool:
    if not boxes:
        return False
    lx0 = float(np.min(lines.x0[idx]))
    lx1 = float(np.max(lines.x1[idx]))
    ly0 = float(np.min(lines.y0[idx]))
    ly1 = float(np.max(lines.y1[idx]))
    for bx0, by0, bx1, by1 in boxes:
        if min(lx1, bx1) - max(lx0, bx0) <= 0:
            continue
        if ly1 < by0 + 1.0:
            dist = by0 - ly1
        elif ly0 > by1 - 1.0:
            dist = ly0 - by1
        else:
            continue
        if dist <= cfg.caption_image_distance:
            return True
    return False


def heading_tiers(
    sizes: np.ndarray, bold: np.ndarray, body: float, max_depth: int = 6
) -> np.ndarray:
    depth = np.zeros(len(sizes), dtype=np.int32)
    if len(sizes) == 0:
        return depth
    rounded = np.round(sizes * 2) / 2
    big = sorted(
        {float(s) for s in rounded.tolist() if s > body * 1.0001 or body <= 0}, reverse=True
    )
    rank = {s: i + 1 for i, s in enumerate(big)}
    deepest = len(big) + 1
    for i, s in enumerate(rounded.tolist()):
        depth[i] = min(rank.get(float(s), deepest), max_depth)
    return depth
