from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pdfreq
from pdfreq.sources import expand_sources, parse_page_spec, resolve_pages


def test_directory_and_glob(fixture_dir: Path) -> None:
    from_dir = pdfreq.load(fixture_dir, cache=False)
    names = [Path(n).name for n in from_dir.documents]
    assert names == ["plain_c.pdf", "plain_a.pdf", "plain_b.pdf", "sample.pdf"]
    globbed = pdfreq.load(str(fixture_dir / "plain_*.pdf"), cache=False)
    assert [Path(n).name for n in globbed.documents] == ["plain_a.pdf", "plain_b.pdf"]
    recursive = pdfreq.load(str(fixture_dir / "**" / "plain_*.pdf"), cache=False)
    assert sorted(Path(n).name for n in recursive.documents) == [
        "plain_a.pdf",
        "plain_b.pdf",
        "plain_c.pdf",
    ]


def test_missing_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pdfreq.load(tmp_path / "nope.pdf", cache=False)


def test_page_specs() -> None:
    assert parse_page_spec("1-3,7") == [0, 1, 2, 6]
    assert resolve_pages("2-", 5) == [1, 2, 3, 4]
    assert resolve_pages(slice(1, None, 2), 6) == [1, 3, 5]
    assert resolve_pages([-1, 0, 0, 99], 4) == [0, 3]
    assert resolve_pages(None, 3) is None


def test_mixed_sources(fixture_dir: Path) -> None:
    data = (fixture_dir / "plain_b.pdf").read_bytes()
    jobs = expand_sources(
        [fixture_dir / "plain_a.pdf", data, (fixture_dir / "nested" / "plain_c.pdf", range(1, 3))]
    )
    assert [j.pages for j in jobs] == [None, None, [1, 2]]
    assert jobs[1].name == "<bytes:0>"
    c = pdfreq.load(
        jobs
        and [
            fixture_dir / "plain_a.pdf",
            data,
            (fixture_dir / "nested" / "plain_c.pdf", range(1, 3)),
        ],
        cache=False,
    )
    assert c.pages["page"].tolist() == [0, 1, 0, 1, 2]
    assert c.counts(by="document").rows["page_start"].tolist() == [0, 0, 1]
    assert c.counts(docs="<bytes:0>").get("alpha") == 3


def test_process_pool_matches_single_process(fixture_dir: Path) -> None:
    sources = [
        fixture_dir / "sample.pdf",
        fixture_dir / "plain_a.pdf",
        fixture_dir / "plain_b.pdf",
        fixture_dir / "nested",
    ]
    single = pdfreq.load(sources, cache=False, workers=1)
    pooled = pdfreq.load(sources, cache=False, workers=2)
    assert single.documents == pooled.documents
    for level in pdfreq.LEVELS:
        assert single.vocab(level).terms == pooled.vocab(level).terms
    ta, tb = single.tokens().table(), pooled.tokens().table()
    for col in ta.columns:
        assert np.array_equal(ta[col], tb[col]), col
    for by in pdfreq.SEGMENT_LEVELS:
        assert np.array_equal(single.counts(by=by).to_numpy(), pooled.counts(by=by).to_numpy())
