from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import pdfreq
import pdfs
from pdfreq.config import TokenizerConfig
from pdfreq.heuristics import CAPTION_WORDS, PAGE_NUMBER_RE, caption_pattern, furniture_key
from pdfreq.language import detect
from pdfreq.sentences import abbreviations_for, learn_abbreviations, split_page
from pdfreq.tokenize import tokenize_text
from pdfreq_bench.samples import SAMPLES


def _words(text: str) -> list[str]:
    return tokenize_text(text, TokenizerConfig())[2]


@pytest.mark.parametrize("lang", sorted(SAMPLES))
def test_language_detection(lang: str) -> None:
    counts = Counter(w.casefold() for w in _words(SAMPLES[lang]))
    assert detect(counts, min_tokens=10)[0] == lang


def test_too_little_text_is_undetermined() -> None:
    assert detect(Counter(["two", "words"]))[0] == "und"


def test_bundled_stopwords() -> None:
    langs = pdfreq.stopwords.languages()
    assert len(langs) == 58 and {"en", "fr", "zh", "ar", "hi", "sw"} <= set(langs)
    assert "le" in pdfreq.stopwords.get("fr") and "的" in pdfreq.stopwords.get("zh")
    assert pdfreq.stopwords.get("nb") == pdfreq.stopwords.get("no")
    assert pdfreq.stopwords.resolve(["fr", "es"]) == pdfreq.stopwords.get(
        "fr"
    ) | pdfreq.stopwords.get("es")
    assert pdfreq.stopwords.resolve({"It", "is"}) == {"it", "is"}
    with pytest.raises(ValueError):
        pdfreq.stopwords.get("xx")


def test_scripts_without_spaces_and_combining_marks() -> None:
    assert _words("हम सभी का धन्यवाद करते हैं") == ["हम", "सभी", "का", "धन्यवाद", "करते", "हैं"]
    assert _words("这份报告") == ["这", "份", "报", "告"]
    assert _words("PDFファイルを読む") == ["PDF", "ファイルを", "読", "む"]
    assert _words("مرحبا بالعالم שלום עולם") == ["مرحبا", "بالعالم", "שלום", "עולם"]
    assert _words("Αθήνα Москва Tbilisi") == ["Αθήνα", "Москва", "Tbilisi"]


def _sentences(text: str, lang: str = "und", extra: frozenset[str] = frozenset()) -> list[str]:
    s, e, w = tokenize_text(text, TokenizerConfig())
    starts = [0, *split_page(text, s, e, w, lang, abbreviations_for(learned=extra)).tolist()]
    return [w[i] for i in starts]


def test_sentences_across_scripts() -> None:
    assert _sentences("שלום עולם. זה משפט שני.") == ["שלום", "זה"]
    assert _sentences("مرحبا بالعالم. هذه جملة ثانية.") == ["مرحبا", "هذه"]
    assert _sentences("这是第一句。这是第二句！") == ["这", "这"]
    assert _sentences("यह पहला वाक्य है। यह दूसरा है।") == ["यह", "यह"]
    assert _sentences("Το πρώτο. Το δεύτερο.") == ["Το", "Το"]
    assert _sentences("lowercase after period. stays together") == ["lowercase"]


def test_learned_abbreviations() -> None:
    texts = ["We measured approx. ten samples. Approx. Five failed and approx. two passed."]
    learned = learn_abbreviations(texts, Counter({"approx": 3}))
    assert "approx" in learned
    assert _sentences(texts[0], extra=learned) == ["We", "Approx"]


def test_multilingual_captions_and_page_numbers() -> None:
    pattern = caption_pattern(CAPTION_WORDS)
    for caption in [
        "Figure 1: x",
        "Abbildung 3: x",
        "Rysunek 2. x",
        "Şekil 4: x",
        "Tableau 5 x",
        "Рисунок 6 x",
        "图1 x",
        "Tabla 7: x",
    ]:
        assert pattern.match(caption), caption
    assert not pattern.match("Figures show that")
    for number in [
        "3",
        "Page 3",
        "Strona 3",
        "Seite 3 von 10",
        "3 / 10",
        "- 3 -",
        "iv",
        "Стр. 3",
        "3 из 10",
    ]:
        assert PAGE_NUMBER_RE.match(furniture_key(number)), number
    assert not PAGE_NUMBER_RE.match(furniture_key("Results for 2020 cohort"))


def test_per_document_language_and_auto_stopwords(tmp_path: Path) -> None:
    def wrap(text: str) -> list[str]:
        words = text.split()
        return [" ".join(words[i : i + 11]) for i in range(0, len(words), 11)]

    fr = pdfs.make_plain(tmp_path / "fr.pdf", [wrap(SAMPLES["fr"])])
    es = pdfs.make_plain(tmp_path / "es.pdf", [wrap(SAMPLES["es"])])
    pl = pdfs.make_plain(tmp_path / "pl.pdf", [wrap(SAMPLES["pl"])])
    c = pdfreq.load([fr, es, pl], cache=False)
    assert c.languages == ["fr", "es", "pl"]
    auto = c.counts(by="document", stopwords="auto")
    for row, lang in enumerate(c.languages):
        terms = {t for t, n in auto.to_dict(rows=True)[row].items() if n}
        assert not terms & pdfreq.stopwords.get(lang)
    assert auto.to_dict(rows=True)[0].get("documents") == 1
    tok = c.tokens(stopwords="auto")
    assert np.all(np.isin(np.unique(tok.doc), [0, 1, 2]))
    forced = pdfreq.load(fr, lang="es", cache=False)
    assert forced.languages == ["es"]
