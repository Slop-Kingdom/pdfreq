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
    line_merge_gap_ratio: float = 3.0
    row_tolerance: float = 0.5
    column_gap_min_ratio: float = 0.6
    column_gap_min_points: float = 5.0
    column_gap_word_ratio: float = 1.3
    column_trusted_rows: int = 6
    column_min_rows: int = 3
    column_max_depth: int = 3
    band_fraction: float = 0.075
    band_gap_ratio: float = 1.4
    paragraph_gap_ratio: float = 1.45
    paragraph_gap_max_ratio: float = 2.2
    size_change_ratio: float = 0.05
    indent_min_ratio: float = 0.8
    indent_max_ratio: float = 6.0
    short_line_fraction: float = 0.12
    header_footer_share: float = 0.4
    header_footer_min_pages: int = 2
    heading_size_ratio: float = 1.15
    heading_max_lines: int = 6
    heading_max_words: int = 20
    bold_heading_max_words: int = 12
    bold_standalone_headings: bool = True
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
    r"^[\s\-–—\[\(|]*(?:[^\W\d_]{1,12}\.?\s*)?(?:#|[ivxlcdm]{1,7})"
    r"(?:\s*(?:[^\W\d_]{1,5}|/|\|)\s*#)?[\s\-–—\]\)|]*$"
)
_GENERIC_CAPTION_RE = re.compile(r"^\s*[^\W\d_]{1,15}\.?\s*\d+(?:[.\-–]\d+)*\s*[:.–—|]")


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
    pages_for: dict[tuple[int, str], set[int]] = {}
    for i in range(n):
        if lines.band[i] and keys[i]:
            pages_for.setdefault((int(lines.band[i]), keys[i]), set()).add(int(lines.page[i]))
    need = max(cfg.header_footer_min_pages, math.ceil(cfg.header_footer_share * n_pages))
    if n_pages < cfg.header_footer_min_pages:
        need = cfg.header_footer_min_pages
    for i in range(n):
        if not lines.band[i]:
            continue
        key = keys[i]
        if not key:
            continue
        if PAGE_NUMBER_RE.match(key) or len(pages_for[(int(lines.band[i]), key)]) >= need:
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
    heights = np.asarray(page_heights, dtype=np.float64)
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
    big = (
        (body > 0)
        & (size_mean >= body * cfg.heading_size_ratio)
        & (nlines <= cfg.heading_max_lines)
    )
    boldish = (bold_mean >= 0.5) & (nlines <= 2)
    if lines.rotated is not None and lines.rotated.size:
        upright = (np.add.reduceat(lines.rotated.astype(np.float64), starts) / nlines) < 0.5
        big &= upright
        boldish &= upright
        is_footnote &= upright
    for k in range(starts.size):
        if hf[k]:
            continue
        s, e = int(starts[k]), int(ends[k])
        first_text = lines.text[s]
        named = bool(captions.match(first_text))
        if named or _GENERIC_CAPTION_RE.match(first_text):
            page = int(first_page[k])
            idx = np.arange(s, e)
            near = _near_image(lines, idx, images[page] if page < len(images) else [], cfg)
            if near or (named and nlines[k] <= cfg.caption_max_lines):
                role[s:e] = Role.CAPTION
                continue
        if is_footnote[k]:
            role[s:e] = Role.FOOTNOTE
            continue
        if not (big[k] or boldish[k]):
            continue
        text = " ".join(lines.text[s:e]).strip()
        if not text:
            continue
        words = len(text.split())
        if big[k] and words <= cfg.heading_max_words:
            role[s:e] = Role.HEADING
            continue
        if boldish[k] and words <= cfg.bold_heading_max_words:
            matches = title_key(text) in outline_keys if outline_keys else False
            standalone = cfg.bold_standalone_headings and not ends_with_terminal(text)
            if matches or standalone:
                role[s:e] = Role.HEADING
    return role, body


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
        if ly1 < by0:
            dist = by0 - ly1
        elif ly0 > by1:
            dist = ly0 - by1
        else:
            dist = 0.0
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
