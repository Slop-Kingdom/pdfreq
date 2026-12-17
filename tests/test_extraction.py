from __future__ import annotations

import numpy as np

import pdfreq
import pdfs
from pdfreq import Role


def _line_texts(corpus: pdfreq.Corpus, role: str | None = None) -> list[str]:
    ln = corpus.lines
    out = []
    for i in range(len(ln)):
        if role is not None and Role(int(ln["role"][i])).label != role:
            continue
        text = corpus.page_text(int(ln["doc"][i]), int(ln["page"][i]))
        out.append(text[int(ln["char_start"][i]) : int(ln["char_end"][i])])
    return out


def test_page_text_and_reading_order(sample: pdfreq.Corpus) -> None:
    p0 = sample.page_text(0, 0)
    assert (
        "The first paragraph describes the flow of data through a compre-\nhensive pipeline." in p0
    )
    assert "\ufb01" not in p0 and "\ufb02" not in p0
    p2 = sample.page_text(0, 2)
    left_end = p2.index(pdfs.LEFT_LINES[-1])
    right_start = p2.index(pdfs.RIGHT_LINES[0])
    assert left_end < right_start
    for a, b in zip(pdfs.LEFT_LINES, pdfs.LEFT_LINES[1:]):
        assert p2.index(a) < p2.index(b)
    assert sample.page_text(0, 3) == ""


def test_char_offsets_point_into_page_text(sample: pdfreq.Corpus) -> None:
    t = sample.tokens()
    surface = t.text("surface")
    for i in range(len(t)):
        text = sample.page_text(int(t.doc[i]), int(t.page[i]))
        piece = text[int(t.char_start[i]) : int(t.char_end[i])]
        if "-\n" in piece:
            assert piece.replace("-\n", "") == surface[i]
        else:
            assert piece == surface[i]


def test_tokens_have_layout(sample: pdfreq.Corpus) -> None:
    t = sample.tokens()
    assert np.all(t.x1 >= t.x0) and np.all(t.y1 >= t.y0)
    words = t.text("surface")
    i = int(np.flatnonzero(words == "Introduction")[0])
    assert t.font_size[i] == 20 and t.bold[i] and not t.italic[i]
    j = int(np.flatnonzero(words == "paragraph")[0])
    assert t.font_size[j] == 10 and not t.bold[j]
    assert abs(float(t.x0[i]) - 72) < 1
    assert sample.fonts["name"][t.font_id[i]] == "DejaVuSans-Bold"


def test_ligatures_hyphenation_and_diacritics(sample: pdfreq.Corpus) -> None:
    norm = set(sample.vocab("norm").terms)
    surface = set(sample.vocab("surface").terms)
    assert {"first", "flow", "comprehensive", "well-known", "don't"} <= norm
    assert not {"compre", "hensive", "f", "irst"} & norm
    assert {"café", "naïve", "façade", "ångström", "øresund", "łódź", "dvořák"} <= norm
    assert {"Größe", "Čakovec", "İstanbul", "Αθήνα", "Москва"} <= surface
    assert {"grösse", "čakovec", "i\u0307stanbul", "αθήνα", "москва"} <= norm


def test_roles(sample: pdfreq.Corpus) -> None:
    assert _line_texts(sample, "header_footer") == [
        pdfs.HEADER,
        "1",
        pdfs.HEADER,
        "2",
        pdfs.HEADER,
        "3",
    ]
    assert _line_texts(sample, "heading") == ["Introduction", "Background", "Methods", "Results"]
    assert _line_texts(sample, "footnote") == [pdfs.SAMPLE_FOOTNOTE]
    assert _line_texts(sample, "caption") == [pdfs.SAMPLE_CAPTION]


def test_quality_flags(sample: pdfreq.Corpus) -> None:
    q = sample.quality()
    assert q["no_text"].tolist() == [False, False, False, True]
    assert q["likely_scanned"].tolist() == [False, False, False, True]
    assert q["images"].tolist() == [0, 1, 0, 1]


def test_doc_info(sample: pdfreq.Corpus, sample_pdf) -> None:
    info = sample.doc_info("sample.pdf")
    assert info == sample.doc_info(0) == sample.doc_info(str(sample_pdf))
    assert info["metadata"]["title"] == "pdfreq sample"
    assert info["metadata"]["author"] == "Slop-Kingdom"
    assert info["page_count"] == 4
    assert info["page_sizes"] == [(595.0, 842.0)] * 4
    outline = info["outline"]
    assert [o["title"] for o in outline] == ["Introduction", "Methods", "Results"]
    assert [c["title"] for c in outline[0]["children"]] == ["Background"]
    assert outline[1]["page"] == 1 and outline[1]["y"] == 625
    assert info["images_per_page"] == {0: 0, 1: 1, 2: 0, 3: 1}
    assert info["annotations_per_page"] == {0: 0, 1: 1, 2: 0, 3: 0}
    links = info["hyperlinks"]
    assert len(links) == 1 and links[0]["url"] == pdfs.SAMPLE_URL and links[0]["page"] == 1
    assert links[0]["bbox"][0] == 72
    names = {f["name"] for f in info["fonts"]}
    assert names == {"DejaVuSans", "DejaVuSans-Bold"}
    bold = next(f for f in info["fonts"] if f["name"] == "DejaVuSans-Bold")
    assert bold["bold"] and bold["size_min"] == 14 and bold["size_max"] == 20
    assert info["quality"]["likely_scanned"] == [3]
    assert info["body_font_size"] == 10
    assert info["language"] == info["detected_language"] == "en"


def test_sentences(sample: pdfreq.Corpus) -> None:
    seg = sample.segments("sentence")
    words = sample.vocab("surface").to_numpy()
    sid = sample.tokens().surface_id
    sentences = [" ".join(words[sid[a:b]]) for a, b in zip(seg["tok_start"], seg["tok_end"])]
    assert (
        "The first paragraph describes the flow of data through a comprehensive pipeline"
        in sentences
    )
    assert "Every sentence here ends with a period" in sentences
    assert "The pipeline counts words" in sentences
    assert "The pipeline never analyses them" in sentences
    assert "Introduction" in sentences


def test_page_selection_and_bytes(sample_pdf) -> None:
    data = sample_pdf.read_bytes()
    c = pdfreq.load((data, [2]), cache=False)
    assert c.pages["page"].tolist() == [2]
    assert c.counts().get("left") == 8
    assert c.counts().get("pipeline") == 0
    spec = pdfreq.load((sample_pdf, "2-3"), cache=False)
    assert spec.pages["page"].tolist() == [1, 2]
    with open(sample_pdf, "rb") as fh:
        stream = pdfreq.load(fh, cache=False)
    assert stream.counts().to_dict() == pdfreq.load(sample_pdf, cache=False).counts().to_dict()


def test_multi_column_off_switch(sample_pdf) -> None:
    c = pdfreq.load(sample_pdf, cache=False, layout={"column_min_rows": 1000})
    p2 = c.page_text(0, 2)
    assert p2.index(pdfs.RIGHT_LINES[0]) < p2.index(pdfs.LEFT_LINES[1])
