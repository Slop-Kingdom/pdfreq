from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import pdfreq


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


@pytest.fixture(scope="module")
def counts(multi: pdfreq.Corpus) -> pdfreq.Counts:
    return multi.counts(by="page")


def _from_long(frame_rows, shape) -> np.ndarray:
    out = np.zeros(shape, dtype=np.int64)
    for row, term_id, count in frame_rows:
        out[int(row), int(term_id)] += int(count)
    return out


def test_numpy_dense_and_csr(counts: pdfreq.Counts) -> None:
    dense = counts.to_numpy()
    data, indices, indptr, shape = counts.to_numpy(dense=False)
    rebuilt = np.zeros(shape, dtype=dense.dtype)
    for r in range(shape[0]):
        rebuilt[r, indices[indptr[r] : indptr[r + 1]]] = data[indptr[r] : indptr[r + 1]]
    assert np.array_equal(dense, rebuilt)
    assert dense.shape == (len(counts.rows), len(counts.vocab))


@pytest.mark.skipif(not _has("scipy"), reason="scipy not installed")
def test_scipy(counts: pdfreq.Counts) -> None:
    import scipy.sparse as sp

    m = counts.to_scipy()
    assert sp.issparse(m)
    assert np.array_equal(m.toarray(), counts.to_numpy())
    assert np.array_equal(counts.to_scipy(matrix=True).toarray(), counts.to_numpy())


@pytest.mark.skipif(not _has("torch"), reason="torch not installed")
@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta")
def test_torch(counts: pdfreq.Counts) -> None:
    sparse = counts.to_torch()
    coo = counts.to_torch(layout="coo")
    dense = counts.to_torch(sparse=False)
    assert np.array_equal(sparse.to_dense().numpy(), counts.to_numpy())
    assert np.array_equal(coo.to_dense().numpy(), counts.to_numpy())
    assert np.array_equal(dense.numpy(), counts.to_numpy())


@pytest.mark.skipif(not _has("pandas"), reason="pandas not installed")
def test_pandas(counts: pdfreq.Counts) -> None:
    long = counts.to_pandas()
    rebuilt = _from_long(long[["row", "term_id", "count"]].itertuples(index=False), counts.shape)
    assert np.array_equal(rebuilt, counts.to_numpy())
    wide = counts.to_pandas(wide=True)
    assert np.array_equal(wide.to_numpy(), counts.to_numpy())
    assert list(wide.columns) == counts.terms
    assert set(long.columns) >= {"doc", "page", "term", "count", "label"}


@pytest.mark.skipif(not _has("polars"), reason="polars not installed")
def test_polars(counts: pdfreq.Counts) -> None:
    long = counts.to_polars()
    rebuilt = _from_long(long.select(["row", "term_id", "count"]).iter_rows(), counts.shape)
    assert np.array_equal(rebuilt, counts.to_numpy())
    wide = counts.to_polars(wide=True)
    assert np.array_equal(wide.drop("label").to_numpy(), counts.to_numpy())


@pytest.mark.skipif(not _has("pyarrow"), reason="pyarrow not installed")
def test_arrow(counts: pdfreq.Counts) -> None:
    table = counts.to_arrow()
    cols = table.to_pydict()
    rebuilt = _from_long(zip(cols["row"], cols["term_id"], cols["count"]), counts.shape)
    assert np.array_equal(rebuilt, counts.to_numpy())
    wide = counts.to_arrow(wide=True)
    arr = np.stack([np.asarray(wide.column(t)) for t in counts.terms], axis=1)
    assert np.array_equal(arr, counts.to_numpy())


def test_counter_and_dict_agree(counts: pdfreq.Counts) -> None:
    totals = counts.to_numpy().sum(axis=0)
    expected = {t: int(v) for t, v in zip(counts.terms, totals) if v}
    assert counts.to_dict() == expected
    assert dict(counts.to_counter()) == expected
    rows = counts.to_dict(rows=True)
    assert len(rows) == counts.shape[0]
    assert sum(sum(r.values()) for r in rows) == counts.total()


def test_missing_extra_names_the_extra(
    counts: pdfreq.Counts, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("scipy"):
            raise ImportError("no scipy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(__import__("sys").modules, "scipy.sparse", raising=False)
    monkeypatch.delitem(__import__("sys").modules, "scipy", raising=False)
    with pytest.raises(ImportError, match=r"pdfreq\[scipy\]"):
        counts.to_scipy()


def test_tokens_table(multi: pdfreq.Corpus) -> None:
    t = multi.tokens()
    table = t.table()
    assert len(table) == len(t) == multi.n_tokens
    assert table["norm"].tolist() == t.text("norm").tolist()
    assert np.array_equal(table["sentence"], t.sentence)
