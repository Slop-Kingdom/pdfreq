"""Draw what pdfreq saw on a rendered page: line boxes coloured by role, reading order as a path."""

from __future__ import annotations

from typing import Any

import numpy as np

import pdfreq
from pdfreq.heuristics import Role

COLOURS = {
    Role.BODY: (40, 110, 220),
    Role.HEADING: (210, 60, 40),
    Role.CAPTION: (30, 150, 80),
    Role.FOOTNOTE: (150, 60, 190),
    Role.HEADER_FOOTER: (120, 120, 120),
}


def render(pdf: Any, page: int = 0, scale: float = 1.5, corpus: pdfreq.Corpus | None = None) -> Any:
    """A PIL image of ``page`` with pdfreq's lines, roles, paragraphs and reading order drawn on it."""
    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw

    corpus = corpus or pdfreq.load(pdf, cache=False)
    doc = pdfium.PdfDocument(pdf)
    base = doc[page].render(scale=scale).to_pil().convert("RGB")
    height = doc[page].get_height()
    doc.close()
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    ln = corpus.lines
    rows = np.flatnonzero((ln["doc"] == 0) & (ln["page"] == page))

    def xy(x: float, y: float) -> tuple[float, float]:
        return x * scale, (height - y) * scale

    centres = []
    prev_para = None
    for i in rows.tolist():
        role = Role(int(ln["role"][i]))
        r, g, b = COLOURS.get(role, (0, 0, 0))
        x0, y1 = xy(float(ln["x0"][i]), float(ln["y1"][i]))
        x1, y0 = xy(float(ln["x1"][i]), float(ln["y0"][i]))
        draw.rectangle([x0, y1, x1, y0], fill=(r, g, b, 40), outline=(r, g, b, 200), width=1)
        para = int(ln["paragraph"][i])
        if para != prev_para:
            draw.rectangle([x0 - 4 * scale, y1, x0 - 2 * scale, y0], fill=(r, g, b, 220))
        prev_para = para
        centres.append(((x0 + x1) / 2, (y0 + y1) / 2))
    if len(centres) > 1:
        draw.line(centres, fill=(255, 140, 0, 160), width=max(1, int(scale)))
        for cx, cy in centres[:1]:
            draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(255, 140, 0, 230))
    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


def legend() -> str:
    names = {
        Role.BODY: "body",
        Role.HEADING: "heading",
        Role.CAPTION: "caption",
        Role.FOOTNOTE: "footnote",
        Role.HEADER_FOOTER: "header or footer",
    }
    return (
        ", ".join(f"{names[r]} rgb{COLOURS[r]}" for r in COLOURS)
        + "; orange path: reading order; bar at the left edge: paragraph start"
    )
