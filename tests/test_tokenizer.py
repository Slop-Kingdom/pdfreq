from __future__ import annotations

import re

import numpy as np

import pdfreq
from pdfreq.config import TokenizerConfig
from pdfreq.sentences import abbreviations_for, split_page
from pdfreq.tokenize import tokenize_text


def _surfaces(text: str, **kw) -> list[str]:
    return tokenize_text(text, TokenizerConfig(**kw))[2]


def test_word_shapes() -> None:
    assert _surfaces("don’t can't well-known -lead trail- 'quoted'") == [
        "don’t",
        "can't",
        "well-known",
        "lead",
        "trail",
        "quoted",
    ]
    assert _surfaces("snake_case x2y 42 3.14") == ["snake", "case", "x", "y"]
    assert _surfaces("3.14 and 1,000 items 42", keep_numbers=True) == [
        "3.14",
        "and",
        "1,000",
        "items",
        "42",
    ]
    assert _surfaces("well-known", split_hyphens=True) == ["well", "known"]
    assert _surfaces("a bb ccc", min_length=2) == ["bb", "ccc"]
    assert _surfaces("Čakovec Größe đak") == ["Čakovec", "Größe", "đak"]


def test_hyphenation_rules() -> None:
    starts, ends, words = tokenize_text(
        "compre-\nhensive Anglo-\nSaxon end-\n\nNext", TokenizerConfig()
    )
    assert words == ["comprehensive", "Anglo-Saxon", "end", "Next"]
    text = "compre-\nhensive Anglo-\nSaxon"
    assert [text[s:e] for s, e in zip(starts[:2], ends[:2])] == [
        "compre-\nhensive",
        "Anglo-\nSaxon",
    ]
    assert _surfaces("Anglo-\nSaxon", split_hyphens=True) == ["Anglo", "Saxon"]
    assert _surfaces("compre-\nhensive", join_hyphenated=False) == ["compre", "hensive"]


def _spans(text: str):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def test_custom_tokenizer_keeps_layout(sample_pdf) -> None:
    c = pdfreq.load(sample_pdf, tokenizer=_spans, cache=False)
    words = c.tokens().text("surface")
    assert "Accents:" in words.tolist() and "pipeline." in words.tolist()
    t = c.tokens()
    assert np.all(t.x1 >= t.x0) and np.all(t.font_size > 0)


def test_sentence_splitter_rules() -> None:
    text = "Dr. Smith met J. Doe. Then they left! Next one? Yes."
    starts, ends, words = tokenize_text(text, TokenizerConfig())
    out = split_page(text, starts, ends, words, "en", abbreviations_for())
    assert [words[i] for i in out] == ["Then", "Next", "Yes"]
    de = "Am 3. Oktober kam er. Im Jahr 2020. Danach z. B. Regen."
    s, e, w = tokenize_text(de, TokenizerConfig())
    out = split_page(de, s, e, w, "de", abbreviations_for())
    assert [w[i] for i in out] == ["Im", "Danach"]


def _split_on_semicolons(text: str, lang: str):
    pos = 0
    for part in text.split(";"):
        yield pos
        pos += len(part) + 1


def test_custom_sentence_splitter(tmp_path) -> None:
    import pdfs

    path = pdfs.make_plain(tmp_path / "semi.pdf", [["one two; three four; five"]])
    c = pdfreq.load(path, sentence_splitter=_split_on_semicolons, cache=False)
    assert c.segments("sentence")["tok_start"].tolist() == [0, 2, 4]


def test_line_end_hyphens_follow_document_evidence():
    from collections import Counter

    from pdfreq.tokenize import resolve_hyphenation

    alts: dict[int, str] = {}
    text = "a well-\nknown nega-\ntive word, well known, some-\nthing and something"
    _, _, surf = tokenize_text(text, TokenizerConfig(), alts)
    assert surf[:4] == ["a", "wellknown", "negative", "word"]
    attested = Counter(w for i, w in enumerate(surf) if i not in alts)
    chosen = resolve_hyphenation(surf, alts, attested)
    assert chosen == {1: "well-known"}
