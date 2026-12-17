"""Synthetic PDFs with exact, token-level ground truth.

Every word the generator draws is recorded with its page, role, section path, paragraph, sentence,
line, column, box, font size and style, in the order a person reads the page: running header,
body text column by column, footnotes, footer. Documents vary language, font family, size,
leading, column count, paragraph style, drawing mode (whole lines, single words without space
characters, justified words), content-stream order, hyphenation, ligatures, footnotes, figures
with captions, outlines and page-number styles.
"""

from __future__ import annotations

import io
import os
import random
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import matplotlib
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from pdfreq.config import TokenizerConfig
from pdfreq.tokenize import tokenize_text
from pdfreq_bench.samples import SAMPLES

LANGUAGES = (
    "en",
    "de",
    "fr",
    "es",
    "it",
    "pt",
    "nl",
    "sv",
    "da",
    "no",
    "fi",
    "pl",
    "cs",
    "sk",
    "sl",
    "hu",
    "ro",
    "tr",
    "id",
    "ca",
    "lt",
    "lv",
    "et",
    "ru",
    "uk",
    "bg",
    "el",
    "he",
)
RIGHT_TO_LEFT = frozenset({"he"})
CAPTION_WORD = {
    "en": "Figure",
    "de": "Abbildung",
    "fr": "Figure",
    "es": "Figura",
    "it": "Figura",
    "pt": "Figura",
    "nl": "Figuur",
    "sv": "Figur",
    "da": "Figur",
    "no": "Figur",
    "fi": "Kuva",
    "pl": "Rysunek",
    "cs": "Obrázek",
    "sk": "Obrázok",
    "sl": "Slika",
    "hu": "Figure",
    "ro": "Figura",
    "tr": "Şekil",
    "id": "Gambar",
    "ca": "Figura",
    "lt": "Figure",
    "lv": "Attēls",
    "et": "Joonis",
    "ru": "Рисунок",
    "uk": "Рисунок",
    "bg": "Фигура",
    "el": "Σχήμα",
    "he": "איור",
}
ROLES = ("body", "heading", "footnote", "caption", "header_footer")
_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
_FAMILIES = {
    "sans": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"),
    "serif": ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerif-Italic.ttf"),
}
_REGISTERED: set[str] = set()
_PLAIN = TokenizerConfig()


def _font(family: str, style: str) -> str:
    name = f"bench-{family}-{style}"
    if name not in _REGISTERED:
        regular, bold, italic = _FAMILIES[family]
        path = {"regular": regular, "bold": bold, "italic": italic}[style]
        pdfmetrics.registerFont(TTFont(name, os.path.join(_FONT_DIR, path)))
        _REGISTERED.add(name)
    return name


@dataclass
class Token:
    page: int
    text: str
    role: str
    section: str
    paragraph: int
    sentence: int
    line: int
    column: int
    box: tuple[float, float, float, float] | None
    size: float
    bold: bool
    italic: bool
    hyphenated: bool = False
    ligature: bool = False


@dataclass
class Options:
    n_pages: int = 5
    lang: str = "en"
    family: str = "sans"
    body_size: float = 10.0
    leading: float = 1.25
    columns: tuple[float, float, float] = (0.6, 0.3, 0.1)
    outline: bool = True
    indent: bool = True
    draw_mode: str = "line"
    shuffle: bool = False
    hyphenate: float = 0.15
    ligatures: bool = True
    footnotes: float = 0.4
    figures: float = 0.35
    page_numbers: str = "plain"
    italic_words: float = 0.03
    page_size: tuple[float, float] = (595.0, 842.0)


@dataclass
class SyntheticDoc:
    name: str
    pdf: bytes
    tokens: list[Token]
    options: Options
    sections: list[dict[str, Any]] = field(default_factory=list)
    columns_per_page: list[int] = field(default_factory=list)

    @property
    def language(self) -> str:
        return self.options.lang

    @property
    def pages(self) -> int:
        return len(self.columns_per_page)

    def summary(self) -> dict[str, Any]:
        out = asdict(self.options)
        out.update(
            name=self.name, tokens=len(self.tokens), pages=self.pages, columns=self.columns_per_page
        )
        return out


@dataclass
class _Piece:
    drawn: str
    trail: str
    font: str
    token: str | None
    italic: bool
    ligature: bool
    sentence: int
    hyphenated: bool = False


def _vocabulary(lang: str) -> tuple[list[str], list[int]]:
    counts = Counter(
        w if w.isupper() and len(w) > 1 else w[:1].lower() + w[1:]
        for w in tokenize_text(SAMPLES[lang], _PLAIN)[2]
    )
    items = sorted(counts.items())
    return [w for w, _ in items], [c for _, c in items]


def _roman(n: int) -> str:
    out = ""
    for value, sym in ((10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out += sym
            n -= value
    return out


class _Generator:
    def __init__(self, opts: Options, seed: int):
        self.o = opts
        self.rng = random.Random(seed)
        self.words, self.weights = _vocabulary(opts.lang)
        self.width, self.height = opts.page_size
        self.margin = self.rng.choice([56.0, 64.0, 72.0])
        self.top = self.height - self.rng.choice([72.0, 80.0, 90.0])
        self.bottom = self.rng.choice([72.0, 80.0])
        self.regular = _font(opts.family, "regular")
        self.bold = _font(opts.family, "bold")
        self.italic = _font(opts.family, "italic")
        self.tokens: list[Token] = []
        self.sections: list[dict[str, Any]] = []
        self.paragraph = 0
        self.sentence = 0
        self.line = 0
        self.section = ""
        self.counters = [0, 0, 0]
        self.title = self._title(3)
        self.figure_no = 0
        self.footnote_no = 0
        self.pages: list[list[tuple[str, tuple[Any, ...]]]] = []
        self.columns_per_page: list[int] = []
        self.page = -1
        self.ops: list[tuple[str, tuple[Any, ...]]] = []
        self.cols: list[tuple[float, float]] = []
        self.col = 0
        self.y = 0.0
        self.cols_top = 0.0
        self.floor = 0.0
        self.footnote_slot = False
        self.footnotes: list[tuple[int, int, list[_Piece]]] = []
        self.column_ends: dict[int, tuple[int, str]] = {}

    def _pick(self, n: int) -> list[str]:
        return self.rng.choices(self.words, weights=self.weights, k=n)

    def _title(self, n: int) -> str:
        used = self.__dict__.setdefault("_titles", set())
        for attempt in range(50):
            words = [w for w in self._pick(n + 4 + attempt // 10) if len(w) > 2][
                : n + attempt // 10
            ]
            title = " ".join(w[:1].upper() + w[1:] for w in words) or "Overview"
            if title.casefold() not in used:
                break
        used.add(title.casefold())
        return title

    def _drawn(self, text: str) -> tuple[str, bool]:
        if not self.o.ligatures:
            return text, False
        drawn = text.replace("fi", "\ufb01").replace("fl", "\ufb02")
        return drawn, drawn != text

    def _piece(
        self, text: str, font: str, sentence: int, trail: str = "", italic: bool = False
    ) -> _Piece:
        drawn, lig = self._drawn(text)
        return _Piece(drawn, trail, font, text, italic, lig, sentence)

    def _sentence(self, n_min: int = 6, n_max: int = 16, font: str | None = None) -> list[_Piece]:
        self.sentence += 1
        raw = self._pick(self.rng.randint(n_min, n_max))
        raw[0] = raw[0][:1].upper() + raw[0][1:]
        out = []
        for i, w in enumerate(raw):
            italic = font is None and self.rng.random() < self.o.italic_words
            f = font or (self.italic if italic else self.regular)
            trail = ""
            if i == len(raw) - 1:
                trail = self.rng.choices([".", "?", "!"], weights=[0.85, 0.1, 0.05])[0]
            elif self.rng.random() < 0.08:
                trail = ","
            out.append(self._piece(w, f, self.sentence, trail, italic))
        return out

    def _w(self, s: str, font: str, size: float) -> float:
        return pdfmetrics.stringWidth(s, font, size)

    def _box(
        self, x: float, base: float, width: float, font: str, size: float
    ) -> tuple[float, float, float, float]:
        face = pdfmetrics.getFont(font).face
        return (
            x,
            base + face.descent * size / 1000.0,
            x + width,
            base + face.ascent * size / 1000.0,
        )

    def _draw_line(
        self,
        pieces: list[_Piece],
        x: float,
        base: float,
        size: float,
        width: float,
        role: str,
        bold: bool,
        justify: bool,
        paragraph: int | None = None,
    ) -> None:
        space = self._w(" ", self.regular, size)
        texts = [(p.drawn + p.trail, p.font, p) for p in pieces]
        natural = sum(self._w(t, f, size) for t, f, _ in texts) + space * (len(texts) - 1)
        gap = space
        if justify and len(texts) > 1 and self.o.draw_mode == "justified":
            gap = space + max(0.0, width - natural) / (len(texts) - 1)
        self.line += 1
        cursor = x
        placed = []
        for text, font, p in texts:
            placed.append((cursor, text, font))
            if p.token is not None:
                w = self._w(p.drawn, font, size)
                self.tokens.append(
                    Token(
                        page=self.page,
                        text=p.token,
                        role=role,
                        section=self.section,
                        paragraph=self.paragraph if paragraph is None else paragraph,
                        sentence=p.sentence,
                        line=self.line,
                        column=self.col if role in ("body", "caption") or role == "heading" else 0,
                        box=None if p.hyphenated else self._box(cursor, base, w, font, size),
                        size=size,
                        bold=bold,
                        italic=p.italic,
                        hyphenated=p.hyphenated,
                        ligature=p.ligature,
                    )
                )
            cursor += self._w(text, font, size) + gap
        if self.o.draw_mode == "line" and gap == space:
            run_x, run_font = placed[0][0], placed[0][2]
            run: list[str] = []
            for px, text, font in placed:
                if font != run_font:
                    self.ops.append(("text", (run_x, base, run_font, size, " ".join(run) + " ")))
                    run_x, run_font, run = px, font, []
                run.append(text)
            self.ops.append(("text", (run_x, base, run_font, size, " ".join(run))))
        else:
            for px, text, font in placed:
                self.ops.append(("text", (px, base, font, size, text)))

    def _wrap(self, pieces: list[_Piece], width: float, size: float) -> list[list[_Piece]]:
        lines: list[list[_Piece]] = []
        cur: list[_Piece] = []
        used = 0.0
        space = self._w(" ", self.regular, size)
        for p in pieces:
            pw = self._w(p.drawn + p.trail, p.font, size)
            if cur and used + space + pw > width:
                lines.append(cur)
                cur, used = [], 0.0
            used += (space if cur else 0.0) + pw
            cur.append(p)
        if cur:
            lines.append(cur)
        return lines

    def _fill(
        self, pending: list[_Piece], width: float, size: float, hyphenate: bool = True
    ) -> list[_Piece]:
        space = self._w(" ", self.regular, size)
        out: list[_Piece] = []
        used = 0.0
        while pending:
            p = pending[0]
            pw = self._w(p.drawn + p.trail, p.font, size)
            if not out or used + space + pw <= width:
                out.append(pending.pop(0))
                used += (space if len(out) > 1 else 0.0) + pw
                continue
            word = p.token or ""
            cut = len(word) // 2
            if (
                p.token is not None
                and hyphenate
                and self.rng.random() < self.o.hyphenate
                and len(word) >= 8
                and word.isalpha()
                and word[cut].islower()
                and word[cut - 1].islower()
            ):
                head_drawn = self._drawn(word[:cut])[0]
                if used + space + self._w(head_drawn + "-", p.font, size) <= width:
                    pending.pop(0)
                    head = replace(p, drawn=head_drawn, trail="-", hyphenated=True)
                    tail = replace(p, drawn=self._drawn(word[cut:])[0], token=None)
                    out.append(head)
                    pending.insert(0, tail)
            break
        return out

    def _new_page(self, chapter: str | None) -> bool:
        if self.page >= 0:
            self._finish_page()
        if len(self.pages) >= self.o.n_pages:
            return False
        self.page = len(self.pages)
        self.ops = []
        self.footnotes = []
        self.paragraph += 1
        self.sentence += 1
        header = [self._piece(w, self.regular, self.sentence) for w in self.title.split()]
        self._draw_line(
            header, self.margin, self.height - 38, 8.5, self.width, "header_footer", False, False
        )
        top = self.top
        if chapter is not None:
            size = 18.0
            self.counters = [self.counters[0] + 1, 0, 0]
            self.section = str(self.counters[0])
            self.sections.append(
                {"path": self.section, "title": chapter, "page": self.page, "depth": 1}
            )
            self.paragraph += 1
            self.sentence += 1
            words = [self._piece(w, self.bold, self.sentence) for w in chapter.split()]
            self.col = 0
            self._draw_line(
                words, self.margin, top - size, size, self.width, "heading", True, False
            )
            if self.o.outline:
                self.ops.append(("bookmark", (chapter, 0, top + 2)))
            top -= size + 24
        k = self.rng.choices([1, 2, 3], weights=list(self.o.columns))[0]
        usable = self.width - 2 * self.margin
        gutter = self.rng.choice([16.0, 20.0, 24.0])
        colw = (usable - gutter * (k - 1)) / k
        self.cols = [(self.margin + i * (colw + gutter), colw) for i in range(k)]
        self.columns_per_page.append(k)
        self.col = 0
        self.y = self.cols_top = top
        self.footnote_slot = self.rng.random() < self.o.footnotes
        self.floor = self.bottom + (3 * 7.5 * 1.25 + 16 if self.footnote_slot else 0.0)
        return True

    def _finish_page(self) -> None:
        fsize = 7.5
        self.column_ends.setdefault(self.col, (len(self.tokens), self.section))
        current_section = self.section
        for column, marker, pieces in sorted(self.footnotes, key=lambda f: -f[0]):
            at, section = self.column_ends.get(column, (len(self.tokens), self.section))
            x, width = self.cols[column]
            fy = self.bottom + 2 * fsize * 1.25 - 4
            self.paragraph += 1
            self.section = section
            self.col = column
            before = len(self.tokens)
            self.ops.append(("text", (x, fy, self.regular, fsize, str(marker))))
            for line in self._wrap(pieces, width - 8, fsize):
                self._draw_line(line, x + 8, fy, fsize, width - 8, "footnote", False, False)
                fy -= fsize * 1.25
            added = self.tokens[before:]
            del self.tokens[before:]
            self.tokens[at:at] = added
        self.section = current_section
        self.column_ends = {}
        total = self.o.n_pages
        n = self.page + 1
        style = self.o.page_numbers
        text = {"page_of": f"Page {n} of {total}", "dashes": f"– {n} –", "roman": _roman(n)}.get(
            style, str(n)
        )
        size = 8.5
        self.paragraph += 1
        self.sentence += 1
        x = (self.width - self._w(text, self.regular, size)) / 2
        self.ops.append(("text", (x, 34.0, self.regular, size, text)))
        self.line += 1
        cursor = x
        for part in text.split(" "):
            for word in tokenize_text(part, _PLAIN)[2]:
                px = cursor + self._w(part[: part.find(word)], self.regular, size)
                self.tokens.append(
                    Token(
                        self.page,
                        word,
                        "header_footer",
                        self.section,
                        self.paragraph,
                        self.sentence,
                        self.line,
                        0,
                        self._box(px, 34.0, self._w(word, self.regular, size), self.regular, size),
                        size,
                        False,
                        False,
                    )
                )
            cursor += self._w(part + " ", self.regular, size)
        self.pages.append(self.ops)

    def _advance(self) -> bool:
        self.column_ends[self.col] = (len(self.tokens), self.section)
        if self.col + 1 < len(self.cols):
            self.col += 1
            self.y = self.cols_top
            return True
        return self._new_page(None)

    def _heading(self, title: str, depth: int) -> bool:
        body = self.o.body_size
        size = (
            round(max(14.0, body * 1.4), 1)
            if depth == 2
            else round(max(body * 1.15, body + 1.5), 1)
        )
        lead = self.o.body_size * self.o.leading
        x, w = self.cols[self.col]
        lines = self._wrap([self._piece(t, self.bold, 0) for t in title.split()], w, size)
        if (
            self.y - (size * 1.25 * len(lines) + size + 3 * lead) < self.floor
            and not self._advance()
        ):
            return False
        if depth == 2:
            self.counters = [self.counters[0], self.counters[1] + 1, 0]
            self.section = f"{self.counters[0]}.{self.counters[1]}"
        else:
            self.counters[2] += 1
            self.section = f"{self.counters[0]}.{self.counters[1]}.{self.counters[2]}"
        self.sections.append(
            {"path": self.section, "title": title, "page": self.page, "depth": depth}
        )
        self.paragraph += 1
        self.sentence += 1
        x, w = self.cols[self.col]
        self.y -= size * 0.6
        if self.o.outline:
            self.ops.append(("bookmark", (title, depth - 1, self.y + 2)))
        for line in self._wrap(
            [self._piece(t, self.bold, self.sentence) for t in title.split()], w, size
        ):
            self._draw_line(line, x, self.y - size, size, w, "heading", True, False)
            self.y -= size * 1.25
        self.y -= size * 0.5
        return True

    def _figure(self) -> bool:
        size = round(self.o.body_size * 0.85, 2)
        lead = self.o.body_size * self.o.leading
        height = self.rng.choice([70.0, 90.0, 120.0])
        self.figure_no += 1
        body = self._sentence(4, 9, font=self.regular)
        label = self._piece(CAPTION_WORD.get(self.o.lang, "Figure"), self.regular, self.sentence)
        number = f"{self.figure_no}:"
        for attempt in range(2):
            x, w = self.cols[self.col]
            first_w = w - self._w(label.drawn + " " + number + " ", self.regular, size)
            first = self._wrap(body, first_w, size)[0]
            rest = self._wrap(body[len(first) :], w, size) if len(first) < len(body) else []
            need = height + 8 + (1 + len(rest)) * size * 1.25 + lead
            if self.y - need >= self.floor:
                break
            if attempt == 1 or not self._advance():
                return False
        img_w = w * self.rng.choice([0.6, 0.8, 1.0])
        self.ops.append(("image", (x, self.y - height, img_w, height)))
        self.y -= height + 6
        self.paragraph += 1
        base = self.y - size
        self._draw_line([label], x, base, size, w, "caption", False, False)
        number_x = x + self._w(label.drawn + " ", self.regular, size)
        self.ops.append(("text", (number_x, base, self.regular, size, number)))
        body_x = number_x + self._w(number + " ", self.regular, size)
        self.line -= 1
        self._draw_line(first, body_x, base, size, w, "caption", False, False)
        self.y -= size * 1.25
        for line in rest:
            self._draw_line(line, x, self.y - size, size, w, "caption", False, False)
            self.y -= size * 1.25
        self.y -= lead * 0.6
        return True

    def _paragraph(self, n_sentences: int) -> bool:
        size = self.o.body_size
        lead = size * self.o.leading
        self.paragraph += 1
        para_id = self.paragraph
        pending: list[_Piece] = []
        for _ in range(n_sentences):
            pending.extend(self._sentence())
        first = True
        while pending:
            if self.y - lead < self.floor and not self._advance():
                return False
            x, w = self.cols[self.col]
            indent = size * 1.5 if first and self.o.indent else 0.0
            page_end = self.col + 1 == len(self.cols) and self.y - 2 * lead < self.floor
            line = self._fill(pending, w - indent, size, not page_end)
            base = self.y - size
            self._draw_line(
                line, x + indent, base, size, w - indent, "body", False, bool(pending), para_id
            )
            if self.footnote_slot and self.rng.random() < 0.5:
                anchor = next(
                    (t for t in reversed(self.tokens) if t.box is not None and t.role == "body"),
                    None,
                )
                fits = (
                    not (line and line[-1].hyphenated)
                    and anchor is not None
                    and anchor.box is not None
                    and anchor.box[2] + 4.0 + size * 0.6 <= x + w
                )
                if (
                    anchor is not None
                    and anchor.page == self.page
                    and anchor.box is not None
                    and fits
                ):
                    self.footnote_slot = False
                    self.footnote_no += 1
                    self.ops.append(
                        (
                            "text",
                            (
                                anchor.box[2] + 4.0,
                                base + size * 0.35,
                                self.regular,
                                size * 0.6,
                                str(self.footnote_no),
                            ),
                        )
                    )
                    sentence = self._sentence(6, 14, font=self.regular)
                    self.footnotes.append((self.col, self.footnote_no, sentence))
            self.y -= lead
            first = False
        if not self.o.indent:
            self.y -= lead * 0.7
        return True

    def generate(self) -> tuple[bytes, list[Token]]:
        self._new_page(None)
        self.pages.clear()
        self.tokens.clear()
        self.columns_per_page.clear()
        self.page = -1
        self.paragraph = self.sentence = self.line = 0
        running = True
        chapter_no = 0
        while running:
            chapter_no += 1
            running = self._new_page(self._title(self.rng.randint(1, 3)))
            for _ in range(self.rng.randint(2, 3)):
                if not running:
                    break
                running = self._heading(self._title(self.rng.randint(2, 4)), 2)
                for _ in range(self.rng.randint(1, 2)):
                    if not running:
                        break
                    if self.rng.random() < 0.3:
                        running = self._heading(self._title(self.rng.randint(2, 3)), 3)
                    for _ in range(self.rng.randint(2, 4)):
                        if not running:
                            break
                        running = self._paragraph(self.rng.randint(2, 6))
                        if running and self.rng.random() < self.o.figures / 2:
                            running = self._figure()
        return self._render(), self.tokens

    def _render(self) -> bytes:
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=self.o.page_size)
        c.setTitle(self.title)
        c.setAuthor("pdfreq benchmark")
        shade = self.rng.randint(60, 200)
        image = ImageReader(Image.new("RGB", (48, 32), (shade, shade, 255 - shade)))
        keys = 0
        for ops in self.pages:
            marks = [op for op in ops if op[0] == "bookmark"]
            order = [op for op in ops if op[0] != "bookmark"]
            if self.o.shuffle:
                self.rng.shuffle(order)
            order = marks + order
            rtl = self.o.lang in RIGHT_TO_LEFT
            for kind, args in order:
                if kind == "text":
                    x, y, font, size, text = args
                    c.setFont(font, size)
                    if rtl:
                        cursor = self.o.page_size[0] - x
                        for ch in text:
                            cursor -= pdfmetrics.stringWidth(ch, font, size)
                            c.drawString(cursor, y, ch)
                    else:
                        c.drawString(x, y, text)
                elif kind == "image":
                    x, y, w, h = args
                    if rtl:
                        x = self.o.page_size[0] - x - w
                    c.drawImage(image, x, y, width=w, height=h)
                else:
                    title, level, y = args
                    keys += 1
                    key = f"b{keys}"
                    c.bookmarkPage(key, fit="XYZ", left=0, top=y)
                    c.addOutlineEntry(title, key, level=level)
            c.showPage()
        c.save()
        return buf.getvalue()


def generate(options: Options, seed: int = 0, name: str | None = None) -> SyntheticDoc:
    gen = _Generator(options, seed)
    pdf, tokens = gen.generate()
    if options.lang in RIGHT_TO_LEFT:
        width = options.page_size[0]
        tokens = [
            replace(
                t,
                box=None
                if t.box is None
                else (width - t.box[2], t.box[1], width - t.box[0], t.box[3]),
            )
            for t in tokens
        ]
    return SyntheticDoc(
        name=name or f"synthetic-{options.lang}-{seed}",
        pdf=pdf,
        tokens=tokens,
        options=options,
        sections=gen.sections,
        columns_per_page=gen.columns_per_page,
    )


def suite(n_docs: int = 28, seed: int = 2026, n_pages: int = 5) -> list[SyntheticDoc]:
    """A varied set of documents; the same arguments always give the same PDFs."""
    rng = random.Random(seed)
    docs = []
    for i in range(n_docs):
        lang = LANGUAGES[i % len(LANGUAGES)]
        layout = rng.choice([(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.6, 0.3, 0.1), (0.3, 0.5, 0.2)])
        opts = Options(
            n_pages=n_pages,
            lang=lang,
            family="sans" if lang in RIGHT_TO_LEFT else rng.choice(["sans", "serif"]),
            body_size=rng.choice([9.0, 9.5, 10.0, 10.5, 11.0, 12.0]),
            leading=rng.choice([1.15, 1.2, 1.3, 1.4]),
            columns=layout,
            outline=rng.random() < 0.6,
            indent=rng.random() < 0.5,
            draw_mode=rng.choice(["line", "line", "words", "justified"]),
            shuffle=rng.random() < 0.35,
            hyphenate=rng.choice([0.0, 0.1, 0.25]),
            ligatures=lang not in ("ru", "uk", "bg", "el", "he"),
            footnotes=rng.choice([0.0, 0.3, 0.6]),
            figures=rng.choice([0.0, 0.3, 0.6]),
            page_numbers=rng.choice(["plain", "page_of", "dashes", "roman"]),
            italic_words=rng.choice([0.0, 0.03]),
            page_size=rng.choice([(595.0, 842.0), (612.0, 792.0)]),
        )
        docs.append(generate(opts, seed=seed * 1000 + i, name=f"synthetic-{i:02d}-{lang}"))
    return docs
