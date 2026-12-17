from __future__ import annotations

import io

from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

import pdfreq
import pdfs


def _pdf(draw) -> bytes:
    pdfs.register_fonts()
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=pdfs.PAGE)
    draw(c)
    c.showPage()
    c.save()
    return buf.getvalue()


def _words(data: bytes) -> list[str]:
    corpus = pdfreq.load(data, cache=False)
    return corpus.tokens().text("surface").tolist()


def test_separately_drawn_accents_join_their_letter():
    def draw(c):
        c.setFont("Sans", 12)
        x, y = 72.0, 700.0
        c.drawString(x, y, "Galvao and Simoes went home.")
        a_x = x + stringWidth("Galv", "Sans", 12)
        o_x = x + stringWidth("Galvao and Sim", "Sans", 12)
        c.drawString(a_x + 1.0, y + 0.5, "\u02dc")
        c.drawString(o_x + 1.0, y + 0.5, "\u02dc")

    words = _words(_pdf(draw))
    assert "Galvão" in words
    assert "Simões" in words


def test_tight_word_spacing_still_splits_words():
    def draw(c):
        c.setFont("Sans", 9)
        x, y = 72.0, 700.0
        for word in ["Heute", "lest", "ihr", "die", "letzte", "Ausgabe"]:
            c.drawString(x, y, word)
            x += stringWidth(word, "Sans", 9) + 0.14 * 9
        x, y = 72.0, 680.0
        t = c.beginText(x, y)
        t.setFont("Sans", 9)
        t.setCharSpace(3.0)
        t.textOut("SPACED")
        c.drawText(t)

    words = _words(_pdf(draw))
    assert words[:6] == ["Heute", "lest", "ihr", "die", "letzte", "Ausgabe"]
    assert "SPACED" in words


def test_right_to_left_lines_read_in_logical_order():
    logical = ["שלום", "עולם", "יפה"]

    def draw(c):
        c.setFont("Sans", 14)
        right = 520.0
        y = 700.0
        for word in logical:
            w = stringWidth(word, "Sans", 14)
            x = right - w
            for ch in word:
                cw = stringWidth(ch, "Sans", 14)
                c.drawString(x + w - cw, y, ch)
                w -= cw
            right = x - stringWidth(" ", "Sans", 14)

    corpus = pdfreq.load(_pdf(draw), cache=False)
    assert corpus.tokens().text("surface").tolist() == logical
