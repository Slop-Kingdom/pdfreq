from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

import pdfreq


def test_exact_counts(sample: pdfreq.Corpus) -> None:
    c = sample.counts()
    expected = {
        "pipeline": 4,
        "comprehensive": 1,
        "first": 1,
        "flow": 1,
        "well-known": 1,
        "don't": 1,
        "left": 8,
        "right": 8,
        "column": 16,
        "here": 17,
        "čakovec": 1,
        "grösse": 1,
        "łódź": 1,
        "αθήνα": 1,
        "москва": 1,
        "pdfreq": 0,
        "report": 0,
        "footnotes": 1,
        "figure": 1,
        "website": 1,
    }
    for term, n in expected.items():
        assert c.get(term) == n, term
    assert c.total() == 206
    assert sample.counts(level="surface").get("The") == 3
    assert sample.counts(level="surface").get("the") == 7


def test_header_footer_role_mask(sample: pdfreq.Corpus) -> None:
    assert sample.counts(role="all").get("pdfreq") == 3
    assert sample.counts(role="header_footer").to_dict() == {"pdfreq": 3, "sample": 3, "report": 3}
    assert sample.counts(role=["heading"]).to_dict() == {
        "introduction": 1,
        "background": 1,
        "methods": 1,
        "results": 1,
    }
    assert sample.counts(role="caption").to_dict() == {
        "figure": 1,
        "a": 1,
        "grey": 1,
        "test": 1,
        "image": 1,
    }
    total = sum(sample.counts(role=r).total() for r in pdfreq.Role)
    assert total == sample.counts(role="all").total() == sample.n_tokens


def test_aggregation_consistency(multi: pdfreq.Corpus) -> None:
    doc = multi.counts(by="document").to_numpy()
    corpus = multi.counts().to_numpy()
    assert np.array_equal(doc.sum(axis=0), corpus[0])
    page = multi.counts(by="page")
    per_doc = np.zeros_like(doc)
    for row, d in enumerate(page.rows["doc"].tolist()):
        per_doc[d] += page.to_numpy()[row]
    assert np.array_equal(per_doc, doc)
    for by in ("section", "paragraph", "line", "sentence"):
        assert np.array_equal(multi.counts(by=by).to_numpy().sum(axis=0), corpus[0]), by
    assert np.array_equal(multi.counts(by="section", depth=1).to_numpy().sum(axis=0), corpus[0])


def test_filters_are_pure_masks(sample: pdfreq.Corpus) -> None:
    before = sample.counts().to_dict()
    tok = sample.tokens()
    stop = pdfreq.stopwords.get("en")
    norm = tok.text("norm")
    keep = (tok.page == 2) & np.isin(tok.role, [0, 1, 2, 3]) & ~np.isin(norm, list(stop))
    expected = Counter(norm[keep].tolist())
    got = sample.counts(pages=[2], stopwords="en").to_counter()
    assert got == expected
    assert sample.counts().to_dict() == before
    view = sample.tokens(pages=[2], stopwords="en")
    assert Counter(view.text("norm").tolist()) == expected
    assert np.array_equal(view.index, np.flatnonzero(keep))


def test_filter_shapes_stay_aligned(sample: pdfreq.Corpus) -> None:
    full = sample.counts(by="page")
    filtered = sample.counts(by="page", pages=[1])
    assert full.shape == filtered.shape
    assert filtered.row_totals().tolist() == [0, int(full.row_totals()[1]), 0, 0]


def test_sections_filter(sample: pdfreq.Corpus) -> None:
    intro = sample.counts(sections="1")
    assert intro.get("pipeline") == 4 and intro.get("background") == 3 and intro.get("left") == 0
    assert intro.to_dict() == sample.counts(sections="Introduction").to_dict()
    only_bg = sample.counts(sections="1.1")
    assert only_bg.get("pipeline") == 2 and only_bg.get("comprehensive") == 0
    assert sample.counts(sections=lambda row: row["title"] == "Results").get("left") == 8


def test_min_count_and_stopwords(sample: pdfreq.Corpus) -> None:
    c = sample.counts(min_count=8)
    assert set(c.to_dict()) == {"here", "ends", "line", "column", "the", "left", "right"}
    assert c.shape[1] == len(sample.vocab("norm"))
    fr = sample.counts(stopwords="fr")
    assert fr.get("and") == 6 and fr.get("a") == 0
    assert sample.counts(stopwords="auto").to_dict() == sample.counts(stopwords="en").to_dict()
    custom = sample.counts(stopwords={"Left", "RIGHT"})
    assert custom.get("left") == 0 and custom.get("right") == 0
    both = sample.counts(stopwords=["en", "fr"])
    assert both.get("the") == 0 and both.get("a") == 0


def test_relative_and_per_million(multi: pdfreq.Corpus) -> None:
    c = multi.counts(by="document")
    rel = c.relative()
    assert np.allclose(rel.to_numpy().sum(axis=1), 1.0)
    pm = c.per_million()
    assert np.allclose(pm.to_numpy(), rel.to_numpy() * 1e6)


def test_most_common_and_counter(sample: pdfreq.Corpus) -> None:
    c = sample.counts()
    top = c.most_common(3)
    assert [n for _, n in top] == [17, 17, 17]
    assert c.to_counter().most_common(1)[0][1] == 17
    assert c.most_common()[: len(top)] == top
    per_doc = sample.counts(by="page").to_dict(rows=True)
    assert per_doc[3] == {}
    assert per_doc[2]["left"] == 8


def test_compact_and_drop_empty(sample: pdfreq.Corpus) -> None:
    c = sample.counts(by="page", pages=[2]).compact().drop_empty()
    assert c.shape[0] == 1
    assert set(c.terms) == set(sample.counts(pages=[2]).to_dict())


def test_vocabulary_is_shared(multi: pdfreq.Corpus) -> None:
    v = multi.vocab("norm")
    assert v["alpha"] == v.id("alpha")
    assert v.term(v["alpha"]) == "alpha"
    assert v.lookup([v["alpha"], v["beta"]]).tolist() == ["alpha", "beta"]
    assert isinstance(v.to_numpy(), np.ndarray) and len(v.to_dict()) == len(v)
    c = multi.counts(by="document")
    assert c["alpha"].tolist() == [0, 1, 3]


def test_lemma_level_defaults_to_norm(sample: pdfreq.Corpus) -> None:
    t = sample.tokens()
    assert np.array_equal(
        sample.vocab("lemma").lookup(t.lemma_id), sample.vocab("norm").lookup(t.norm_id)
    )


def test_unknown_arguments(sample: pdfreq.Corpus) -> None:
    with pytest.raises(ValueError):
        sample.counts(by="chapter")
    with pytest.raises(ValueError):
        sample.counts(level="stem")
    with pytest.raises(ValueError):
        sample.counts(role="sidebar")
