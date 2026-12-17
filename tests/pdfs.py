from __future__ import annotations

import os
import random
from pathlib import Path

import matplotlib
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

PAGE = (595.0, 842.0)
_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
_REGISTERED = False

LEFT_LINES = [
    f"Left column line {w} ends here."
    for w in ("one", "two", "three", "four", "five", "six", "seven", "eight")
]
RIGHT_LINES = [
    f"Right column line {w} ends here."
    for w in ("one", "two", "three", "four", "five", "six", "seven", "eight")
]

SAMPLE_BODY_P0 = [
    "The \ufb01rst paragraph describes the \ufb02ow of data through a compre-",
    "hensive pipeline. Every sentence here ends with a period.",
    "Words like well-known and don't stay whole in the pipeline.",
]
SAMPLE_BODY_P0B = [
    "Accents: café, naïve, façade, Ångström, Øresund, Łódź and Dvořák.",
    "Scripts and cases: Größe, Čakovec, İstanbul, Αθήνα and Москва.",
    "The pipeline counts words. The pipeline never analyses them.",
]
SAMPLE_FOOTNOTE = "1 Footnotes are small and live at the bottom of the page."
SAMPLE_P1_TOP = [
    "This page continues the background section with more text.",
    "It keeps going for a second line about the background.",
]
SAMPLE_P1_METHODS = [
    "We draw a small image and caption it below.",
]
SAMPLE_CAPTION = "Figure 1: A grey test image."
SAMPLE_LINK = "Visit the project website for details."
SAMPLE_URL = "https://example.org/pdfreq"
HEADER = "pdfreq Sample Report"


def register_fonts() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    pdfmetrics.registerFont(TTFont("Sans", os.path.join(_FONT_DIR, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("SansBold", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(
        TTFont("SansOblique", os.path.join(_FONT_DIR, "DejaVuSans-Oblique.ttf"))
    )
    _REGISTERED = True


def _image(w: int = 64, h: int = 48, shade: int = 128) -> ImageReader:
    return ImageReader(Image.new("RGB", (w, h), (shade, shade, shade)))


def _furniture(c: canvas.Canvas, number: int) -> None:
    c.setFont("Sans", 9)
    c.drawString(72, 812, HEADER)
    c.drawCentredString(PAGE[0] / 2, 30, str(number))


def _lines(
    c: canvas.Canvas,
    lines: list[str],
    y: float,
    font: str = "Sans",
    size: float = 10,
    step: float = 13,
    x: float = 72,
) -> float:
    c.setFont(font, size)
    for line in lines:
        c.drawString(x, y, line)
        y -= step
    return y


def make_sample(path: str | os.PathLike[str]) -> Path:
    """Four pages covering outline, headings, furniture, hyphenation, ligatures, diacritics,
    two columns, footnotes, captions, hyperlinks and an image-only page."""
    register_fonts()
    path = Path(path)
    c = canvas.Canvas(str(path), pagesize=PAGE)
    c.setTitle("pdfreq sample")
    c.setAuthor("Slop-Kingdom")
    c.setSubject("fixture")
    c.setKeywords("pdf, fixture")
    c.bookmarkPage("intro", fit="XYZ", top=785)
    c.addOutlineEntry("Introduction", "intro", level=0)
    _furniture(c, 1)
    c.setFont("SansBold", 20)
    c.drawString(72, 760, "Introduction")
    _lines(c, SAMPLE_BODY_P0, 730)
    c.bookmarkPage("background", fit="XYZ", top=695)
    c.addOutlineEntry("Background", "background", level=1)
    c.setFont("SansBold", 14)
    c.drawString(72, 676, "Background")
    _lines(c, SAMPLE_BODY_P0B, 650)
    c.setFont("Sans", 7)
    c.drawString(72 + c.stringWidth(SAMPLE_BODY_P0B[-1], "Sans", 10) + 1, 624 + 3.5, "1")
    c.setFont("Sans", 7)
    c.drawString(72, 80, SAMPLE_FOOTNOTE)
    c.showPage()

    _furniture(c, 2)
    _lines(c, SAMPLE_P1_TOP, 760)
    c.bookmarkPage("methods", fit="XYZ", top=625)
    c.addOutlineEntry("Methods", "methods", level=0)
    c.setFont("SansBold", 20)
    c.drawString(72, 600, "Methods")
    _lines(c, SAMPLE_P1_METHODS, 570)
    c.drawImage(_image(), 72, 420, width=200, height=120)
    c.setFont("Sans", 9)
    c.drawString(72, 405, SAMPLE_CAPTION)
    c.setFont("Sans", 10)
    c.drawString(72, 360, SAMPLE_LINK)
    c.linkURL(SAMPLE_URL, (72, 356, 72 + c.stringWidth(SAMPLE_LINK, "Sans", 10), 370), relative=0)
    c.showPage()

    _furniture(c, 3)
    c.bookmarkPage("results", fit="XYZ", top=785)
    c.addOutlineEntry("Results", "results", level=0)
    c.setFont("SansBold", 20)
    c.drawString(72, 760, "Results")
    _lines(c, LEFT_LINES, 720, x=72)
    _lines(c, RIGHT_LINES, 720, x=315)
    c.showPage()

    c.drawImage(_image(120, 160, 90), 60, 60, width=475, height=720)
    c.showPage()
    c.save()
    return path


def make_plain(path: str | os.PathLike[str], pages: list[list[str]], size: float = 11) -> Path:
    register_fonts()
    path = Path(path)
    c = canvas.Canvas(str(path), pagesize=PAGE)
    for lines in pages:
        _lines(c, lines, 760, size=size, step=size * 1.3)
        c.showPage()
    c.save()
    return path


WORDS = [
    "data",
    "pipeline",
    "page",
    "token",
    "count",
    "corpus",
    "layout",
    "section",
    "paragraph",
    "sentence",
    "vocabulary",
    "matrix",
    "extraction",
    "structure",
    "document",
    "analysis",
    "research",
    "method",
    "result",
    "figure",
    "table",
    "model",
    "value",
    "number",
    "system",
    "process",
    "example",
    "question",
    "answer",
    "theory",
    "practice",
    "student",
    "teacher",
    "language",
    "word",
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "that",
    "for",
    "with",
    "as",
    "on",
    "by",
    "this",
    "be",
    "are",
    "from",
    "at",
    "an",
    "or",
    "which",
    "it",
    "not",
    "have",
]


def make_bench(path: str | os.PathLike[str], n_pages: int = 300, seed: int = 7) -> Path:
    """A long generated report with headings, two-column pages, running furniture and footnotes."""
    register_fonts()
    rng = random.Random(seed)
    path = Path(path)
    c = canvas.Canvas(str(path), pagesize=PAGE)
    chapter = 0
    for p in range(n_pages):
        _furniture(c, p + 1)
        y = 770.0
        if p % 10 == 0:
            chapter += 1
            key = f"ch{chapter}"
            c.bookmarkPage(key, fit="XYZ", top=y + 20)
            c.addOutlineEntry(f"Chapter {chapter}", key, level=0)
            c.setFont("SansBold", 18)
            c.drawString(72, y, f"Chapter {chapter}")
            y -= 30
        if p % 7 == 3:
            for col_x in (72, 315):
                yy = y
                c.setFont("Sans", 10)
                while yy > 90:
                    words = [rng.choice(WORDS) for _ in range(6)]
                    c.drawString(col_x, yy, " ".join(words).capitalize() + ".")
                    yy -= 13
        else:
            c.setFont("Sans", 10)
            while y > 100:
                if rng.random() < 0.08:
                    y -= 8
                    c.setFont("SansBold", 12)
                    c.drawString(72, y, " ".join(rng.choice(WORDS) for _ in range(3)).title())
                    c.setFont("Sans", 10)
                    y -= 18
                    continue
                words = [rng.choice(WORDS) for _ in range(rng.randint(10, 14))]
                c.drawString(72, y, " ".join(words).capitalize() + ".")
                y -= 13
            c.setFont("Sans", 7)
            c.drawString(72, 60, "1 A generated footnote for the benchmark document.")
        c.showPage()
    c.save()
    return path
