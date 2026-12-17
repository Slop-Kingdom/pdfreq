from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import pdfreq


def _same(a: pdfreq.Corpus, b: pdfreq.Corpus) -> None:
    assert a.documents == b.documents
    for level in pdfreq.LEVELS:
        assert a.vocab(level).terms == b.vocab(level).terms
    ta, tb = a.tokens().table(), b.tokens().table()
    for col in ta.columns:
        assert np.array_equal(ta[col], tb[col]), col
    for by in pdfreq.SEGMENT_LEVELS:
        ca, cb = a.counts(by=by), b.counts(by=by)
        assert np.array_equal(ca.to_numpy(), cb.to_numpy()), by
        for col in ca.rows.columns:
            assert np.array_equal(ca.rows[col], cb.rows[col]), (by, col)
    assert a.doc_info(0) == b.doc_info(0)
    assert a.ngrams(2).to_dict() == b.ngrams(2).to_dict()
    assert a.page_text(0) == b.page_text(0)


@pytest.mark.parametrize("name", ["corpus.pdfreq", "corpus.zip", "corpus_dir"])
def test_save_load_round_trip(multi: pdfreq.Corpus, tmp_path: Path, name: str) -> None:
    target = tmp_path / name
    multi.save(target)
    assert target.is_dir() == (name == "corpus_dir")
    loaded = pdfreq.Corpus.load(target)
    _same(multi, loaded)
    assert repr(loaded) == repr(multi)


@pytest.mark.skipif(importlib.util.find_spec("pyarrow") is None, reason="pyarrow not installed")
def test_parquet(multi: pdfreq.Corpus, tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    files = multi.to_parquet(tmp_path / "pq")
    names = {Path(f).stem for f in files}
    assert {"tokens", "vocab_norm", "segments_page", "documents", "page_text"} <= names
    tokens = pq.read_table(tmp_path / "pq" / "tokens.parquet")
    assert tokens.num_rows == multi.n_tokens
    assert tokens.column("norm").to_pylist() == multi.tokens().text("norm").tolist()


def test_cache_hits(fixture_dir: Path, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    first = pdfreq.load(fixture_dir / "sample.pdf", cache=cache_dir)
    assert first.doc_info(0)["path"] is not None
    stored = list(cache_dir.glob("*/*.npz"))
    assert len(stored) == 1
    second = pdfreq.load(fixture_dir / "sample.pdf", cache=cache_dir)
    assert second._docs[0]["meta"].get("cache_hit") is True
    assert first._docs[0]["meta"].get("cache_hit") is False
    _same(first, second)
    other = pdfreq.load(fixture_dir / "sample.pdf", cache=cache_dir, keep_numbers=True)
    assert other._docs[0]["meta"].get("cache_hit") is False
    assert len(list(cache_dir.glob("*/*.npz"))) == 2
    pdfreq.load((fixture_dir / "sample.pdf", [0]), cache=cache_dir)
    assert len(list(cache_dir.glob("*/*.npz"))) == 3


def test_cache_disabled(fixture_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PDFREQ_CACHE_DIR", str(tmp_path / "env-cache"))
    assert pdfreq.default_cache_dir() == tmp_path / "env-cache"
    pdfreq.load(fixture_dir / "plain_a.pdf", cache=False)
    assert not (tmp_path / "env-cache").exists()
    pdfreq.load(fixture_dir / "plain_a.pdf")
    assert list((tmp_path / "env-cache").glob("*/*.npz"))


def test_default_cache_dir_platforms(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from pdfreq import cache

    monkeypatch.delenv("PDFREQ_CACHE_DIR", raising=False)
    monkeypatch.setattr(cache.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache.default_cache_dir() == tmp_path / "xdg" / "pdfreq"
    monkeypatch.setattr(cache.sys, "platform", "darwin")
    assert cache.default_cache_dir().parts[-3:] == ("Library", "Caches", "pdfreq")
    monkeypatch.setattr(cache.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert cache.default_cache_dir() == tmp_path / "local" / "pdfreq" / "Cache"
