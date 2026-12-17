from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

import pdfreq
import pdfs


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> pdfreq.Corpus:
    path = tmp_path_factory.mktemp("tiny") / "tiny.pdf"
    pdfs.make_plain(path, [["one two one two. One three one two."]], size=11)
    return pdfreq.load(path, cache=False)


def test_bigrams_exact(tiny: pdfreq.Corpus) -> None:
    bi = tiny.ngrams(2)
    assert bi.to_dict() == {"one two": 3, "two one": 1, "one three": 1, "three one": 1}
    assert isinstance(bi.vocab, pdfreq.NgramVocabulary)
    v = tiny.vocab("norm")
    assert bi.vocab[(v["one"], v["two"])] == bi.vocab["one two"] == bi.vocab[("one", "two")]
    assert bi.vocab.tuples.shape == (len(bi.vocab), 2)


def test_ngrams_do_not_cross_sentences(tiny: pdfreq.Corpus) -> None:
    assert tiny.ngrams(2).get("two one") == 1
    assert tiny.ngrams(2, within=None).get("two one") == 2
    assert tiny.ngrams(3).to_dict() == {
        "one two one": 1,
        "two one two": 1,
        "one three one": 1,
        "three one two": 1,
    }


def test_ngrams_by_document(multi: pdfreq.Corpus) -> None:
    ng = multi.ngrams(2, by="document")
    assert ng.shape[0] == 3
    assert ng["alpha alpha"].tolist() == [0, 0, 2]
    assert np.array_equal(ng.to_numpy().sum(axis=0), multi.ngrams(2).to_numpy()[0])
    assert multi.ngrams(1).to_dict() == multi.counts().to_dict()


def test_ngram_masks_break_chains(sample: pdfreq.Corpus) -> None:
    with_stop = sample.ngrams(2)
    no_stop = sample.ngrams(2, stopwords="en")
    assert with_stop.get("the pipeline") == 3
    assert no_stop.get("the pipeline") == 0
    assert all("the" not in key.split() for key in no_stop.to_dict())


def test_char_ngrams(tiny: pdfreq.Corpus, sample: pdfreq.Corpus) -> None:
    assert tiny.char_ngrams(1).to_dict() == {"o": 7, "n": 4, "e": 6, "t": 4, "w": 3, "h": 1, "r": 1}
    c3 = sample.char_ngrams(3)
    words = sample.tokens(role=["body", "heading", "footnote", "caption"]).text("norm")
    expected: Counter[str] = Counter()
    for w in words.tolist():
        for i in range(len(w) - 2):
            expected[w[i : i + 3]] += 1
    assert c3.to_counter() == expected
    padded = tiny.char_ngrams(2, boundary="_")
    assert padded.get("_o") == 4 and padded.get("o_") == 3 and padded.get("e_") == 5


def test_cooccurrence(tiny: pdfreq.Corpus) -> None:
    d = tiny.cooccurrence(window=1, directed=True)
    assert d.pair("one", "two") == 3 and d.pair("two", "one") == 1 and d.pair("three", "one") == 1
    u = tiny.cooccurrence(window=1)
    m = u.to_numpy()
    assert np.array_equal(m, m.T)
    assert u.pair("one", "two") == 4 and u.pair("two", "one") == 4
    assert u.pair("one", "one") == 0
    w2 = tiny.cooccurrence(window=2, directed=True)
    assert w2.pair("one", "one") == 2 and w2.pair("three", "two") == 1
    assert tiny.cooccurrence(window=2).pair("one", "one") == 2
    whole = tiny.cooccurrence(window=1, within=None, directed=True)
    assert whole.pair("two", "one") == 2
    assert u.most_common(1)[0] == (("one", "two"), 4)


def test_cooccurrence_converters(sample: pdfreq.Corpus) -> None:
    c = sample.cooccurrence(window=3, stopwords="en")
    long = c.long()
    assert len(long) == c.nnz
    assert c.to_numpy().sum() == int(long["count"].sum())


def test_stats(tiny: pdfreq.Corpus, multi: pdfreq.Corpus) -> None:
    s = tiny.stats()
    assert s.tokens.tolist() == [8]
    assert s.types.tolist() == [3]
    assert s.hapax.tolist() == [1]
    assert s.dis.tolist() == [0]
    assert s.word_length_hist.tolist() == [[0, 0, 0, 7, 0, 1]]
    assert s.sentence_length_hist.tolist() == [[0, 0, 0, 0, 2]]
    assert s.growth(0).tolist() == [1, 2, 2, 2, 2, 3, 3, 3]
    by_doc = multi.stats(by="document")
    assert len(by_doc) == 3
    counts = multi.counts(by="document")
    assert by_doc.tokens.tolist() == counts.row_totals().tolist()
    for i in range(3):
        g = by_doc.growth(i)
        assert len(g) == by_doc.tokens[i]
        assert np.all(np.diff(g) >= 0) and (len(g) == 0 or g[-1] == by_doc.types[i])
    assert by_doc.word_length_hist.sum() == by_doc.tokens.sum()
    table = by_doc.table()
    assert table["types"].tolist() == by_doc.types.tolist()
