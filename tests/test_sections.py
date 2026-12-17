from __future__ import annotations

import pdfreq


def _titles(c: pdfreq.Corpus) -> list[tuple[str, str]]:
    s = c.sections
    return [(p, t) for p, t in zip(s["path"].tolist(), s["title"].tolist())]


def test_outline_sections(sample: pdfreq.Corpus) -> None:
    assert _titles(sample) == [
        ("", ""),
        ("1", "Introduction"),
        ("1.1", "Background"),
        ("2", "Methods"),
        ("3", "Results"),
    ]
    rows = sample.counts(by="section")
    assert rows.rows["depth"].tolist() == [0, 1, 2, 1, 1]
    assert rows.rows["parent"].tolist() == [-1, 0, 1, 0, 0]
    assert rows.rows["page_start"].tolist() == [0, 0, 0, 1, 2]
    methods = rows.to_dict(rows=True)[3]
    assert methods.get("background", 0) == 0
    assert methods["methods"] == 1 and methods["website"] == 1
    background = rows.to_dict(rows=True)[2]
    assert background["background"] == 3 and background["continues"] == 1


def test_section_starts_mid_page(sample: pdfreq.Corpus) -> None:
    s = sample.segments("section")
    tok = sample.tokens()
    words = tok.text("surface")
    start = int(s["tok_start"][3])
    assert words[start] == "Methods"
    assert int(tok.page[start]) == 1
    assert words[start - 1] == "background"


def test_depth_aggregation(sample: pdfreq.Corpus) -> None:
    top = sample.counts(by="section", depth=1)
    assert top.rows["title"].tolist() == ["", "Introduction", "Methods", "Results"]
    assert top.rows["page_end"].tolist() == [0, 1, 2, 2]
    assert top.to_dict(rows=True)[1]["background"] == 3


def test_heading_sections(sample_pdf) -> None:
    c = pdfreq.load(sample_pdf, sections="headings", cache=False)
    assert _titles(c) == [
        ("", ""),
        ("1", "Introduction"),
        ("1.1", "Background"),
        ("2", "Methods"),
        ("3", "Results"),
    ]


def test_no_sections(sample_pdf) -> None:
    c = pdfreq.load(sample_pdf, sections="none", cache=False)
    assert _titles(c) == [("", "")]
    assert c.counts(by="section").shape[0] == 1


def test_explicit_sections(sample_pdf) -> None:
    c = pdfreq.load(sample_pdf, sections=[("Start", 0), ("Two columns", 2, 740)], cache=False)
    assert _titles(c) == [("", ""), ("1", "Start"), ("2", "Two columns")]
    rows = c.counts(by="section").to_dict(rows=True)
    assert rows[2]["left"] == 8 and "results" not in rows[2]
    assert rows[1]["results"] == 1


def _callable_sections(view: pdfreq.DocumentView) -> list[tuple[str, int]]:
    return [
        (line["text"], line["page"])
        for line in view.lines
        if line["role"] == "heading" and line["font_size"] >= 20
    ]


def test_callable_sections(sample_pdf) -> None:
    c = pdfreq.load(sample_pdf, sections=_callable_sections, cache=False)
    assert [t for _, t in _titles(c)][1:] == ["Introduction", "Methods", "Results"]
