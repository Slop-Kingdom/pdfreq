from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import pdfreq
import pdfs
from pdfreq import api, ocr


def upper_lemmatizer(token: str, lang: str) -> str:
    return {"words": "word", "counts": "count", "croatian": "croatia"}.get(token.casefold(), token)


def test_custom_lemmatizer(sample_pdf: Path) -> None:
    c = pdfreq.load(sample_pdf, lemmatizer=upper_lemmatizer, cache=False)
    lemmas = c.counts(level="lemma")
    assert lemmas.get("word") == 4 and lemmas.get("words") == 0
    assert lemmas.get("croatia") == 1
    assert c.counts(level="norm").get("words") == 4


def test_custom_lemmatizer_in_pool(fixture_dir: Path) -> None:
    sources = [fixture_dir / "sample.pdf", fixture_dir / "plain_a.pdf"]
    a = pdfreq.load(sources, lemmatizer=upper_lemmatizer, cache=False, workers=2)
    b = pdfreq.load(sources, lemmatizer=upper_lemmatizer, cache=False)
    assert a.counts(level="lemma").to_dict() == b.counts(level="lemma").to_dict()


@pytest.mark.skipif(importlib.util.find_spec("simplemma") is None, reason="simplemma not installed")
def test_simplemma(tmp_path: Path) -> None:
    path = pdfs.make_plain(tmp_path / "hr.pdf", [["Djeca su gledala kuće.", "Häuser und Kinder."]])
    hr = pdfreq.load(path, lemmatizer="simplemma", lang="hr", cache=False)
    lemmas = hr.counts(level="lemma").to_dict()
    assert lemmas.get("kuća") == 1
    de = pdfreq.load(path, lemmatizer="simplemma", lang="de", cache=False)
    assert de.counts(level="lemma").get("haus") == 1


def test_ocr_requires_explicit_request(sample_pdf: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(ocr, "run_ocrmypdf", lambda *a, **k: calls.append(a) or b"")
    pdfreq.load(sample_pdf, cache=False)
    assert calls == []


def test_ocr_reextracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scanned = tmp_path / "scan.pdf"
    from reportlab.pdfgen import canvas

    cv = canvas.Canvas(str(scanned), pagesize=pdfs.PAGE)
    cv.drawImage(pdfs._image(), 60, 60, width=400, height=600)
    cv.showPage()
    cv.save()
    ocred = pdfs.make_plain(tmp_path / "ocred.pdf", [["Recognised words appear here."]])
    seen = {}

    def fake(
        data: bytes, lang: str | None = None, force: bool = False, timeout: float | None = None
    ) -> bytes:
        seen["lang"] = lang
        seen["force"] = force
        return ocred.read_bytes()

    monkeypatch.setattr(ocr, "run_ocrmypdf", fake)
    plain = pdfreq.load(scanned, cache=False)
    assert plain.n_tokens == 0 and plain.quality()["likely_scanned"].tolist() == [True]
    done = pdfreq.load(scanned, cache=False, ocr=True, lang="en")
    assert done.counts().get("recognised") == 1
    assert done.doc_info(0)["ocr"] is True
    assert seen == {"lang": "en", "force": False}
    pdfreq.load(scanned, cache=False, ocr="force")
    assert seen["force"] is True


@pytest.mark.skipif(
    importlib.util.find_spec("ocrmypdf") is not None, reason="ocrmypdf is installed"
)
def test_ocr_missing_dependency() -> None:
    with pytest.raises(ImportError, match=r"pdfreq\[ocr\]"):
        ocr.check_available()


def test_bad_ocr_flag(sample_pdf: Path) -> None:
    with pytest.raises(ValueError):
        api.build_config(ocr="sometimes")
