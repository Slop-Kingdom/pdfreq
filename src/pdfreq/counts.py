from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from pdfreq._compat import require
from pdfreq.sparse import CSR, from_coo
from pdfreq.table import Table
from pdfreq.vocab import Vocabulary


class Counts:
    """A segments-by-terms count matrix in CSR form, with row metadata and its vocabulary.

    ``data``, ``indices`` and ``indptr`` are plain numpy arrays (scipy's CSR layout).
    Row ``i`` is the ``i``-th segment described by ``rows``; column ``j`` is ``vocab[j]``.
    """

    def __init__(
        self, matrix: CSR, vocab: Vocabulary, rows: Table, by: str = "corpus", level: str = "norm"
    ):
        self.matrix = matrix
        self.vocab = vocab
        self.rows = rows
        self.by = by
        self.level = level

    def __repr__(self) -> str:
        n, m = self.shape
        return f"Counts(by={self.by!r}, level={self.level!r}, rows={n}, terms={m}, nnz={self.nnz}, total={self.total()})"

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape

    @property
    def nnz(self) -> int:
        return self.matrix.nnz

    @property
    def data(self) -> np.ndarray:
        return self.matrix.data

    @property
    def indices(self) -> np.ndarray:
        return self.matrix.indices

    @property
    def indptr(self) -> np.ndarray:
        return self.matrix.indptr

    @property
    def terms(self) -> list[str]:
        return self.vocab.terms

    def total(self) -> Any:
        s = self.matrix.data.sum()
        return s.item() if hasattr(s, "item") else s

    def totals(self) -> np.ndarray:
        """Column sums: one value per vocabulary entry."""
        return self.matrix.column_sums()

    def row_totals(self) -> np.ndarray:
        return self.matrix.row_sums()

    def __getitem__(self, term: Any) -> np.ndarray:
        """Counts of one term in every row."""
        j = self.vocab[term] if not isinstance(term, (int, np.integer)) else int(term)
        out = np.zeros(self.shape[0], dtype=self.matrix.data.dtype)
        mask = self.matrix.indices == j
        if np.any(mask):
            out[self.matrix.row_ids()[mask]] = self.matrix.data[mask]
        return out

    def get(self, term: Any, default: Any = 0) -> Any:
        """Total count of a term over all rows."""
        j = self.vocab.id(term) if not isinstance(term, (int, np.integer)) else int(term)
        if j is None:
            return default
        v = self.matrix.data[self.matrix.indices == j].sum()
        return v.item() if hasattr(v, "item") else v

    def _row_selection(self, row: int | None) -> tuple[np.ndarray, np.ndarray]:
        if row is None:
            tot = self.totals()
            idx = np.flatnonzero(tot)
            return idx, tot[idx]
        s, e = int(self.matrix.indptr[row]), int(self.matrix.indptr[row + 1])
        return self.matrix.indices[s:e].astype(np.int64), self.matrix.data[s:e]

    def most_common(self, n: int | None = None, row: int | None = None) -> list[tuple[Any, Any]]:
        """Most frequent terms over all rows (or in one ``row``), ties broken by term id."""
        idx, vals = self._row_selection(row)
        order = np.lexsort((idx, -vals))
        if n is not None:
            order = order[:n]
        terms = self.vocab.terms
        return [
            (terms[int(i)], v.item() if hasattr(v, "item") else v)
            for i, v in zip(idx[order], vals[order])
        ]

    def to_counter(self, row: int | None = None) -> Counter[str]:
        idx, vals = self._row_selection(row)
        terms = self.vocab.terms
        return Counter(
            {terms[int(i)]: v.item() if hasattr(v, "item") else v for i, v in zip(idx, vals)}
        )

    def to_dict(self, rows: bool = False) -> Any:
        """``{term: count}`` over all rows, or a list with one such dict per row."""
        if not rows:
            return dict(self.to_counter())
        return [dict(self.to_counter(i)) for i in range(self.shape[0])]

    def to_numpy(self, dense: bool = True) -> Any:
        """Dense ``(rows, terms)`` array, or the ``(data, indices, indptr, shape)`` CSR tuple."""
        if dense:
            return self.matrix.toarray()
        return self.matrix.data, self.matrix.indices, self.matrix.indptr, self.matrix.shape

    def to_scipy(self, matrix: bool = False) -> Any:
        """``scipy.sparse.csr_array`` (or ``csr_matrix`` with ``matrix=True``)."""
        sp = require("scipy.sparse", "scipy", "to_scipy()")
        cls = sp.csr_matrix if matrix or not hasattr(sp, "csr_array") else sp.csr_array
        return cls((self.matrix.data, self.matrix.indices, self.matrix.indptr), shape=self.shape)

    def to_torch(self, sparse: bool = True, layout: str = "csr", dtype: Any = None) -> Any:
        """A sparse tensor (``layout="csr"`` or ``"coo"``), or a dense tensor with ``sparse=False``."""
        torch = require("torch", "torch", "to_torch()")
        data = torch.from_numpy(np.ascontiguousarray(self.matrix.data))
        if dtype is not None:
            data = data.to(dtype)
        if not sparse:
            dense = torch.from_numpy(self.matrix.toarray())
            return dense.to(dtype) if dtype is not None else dense
        if layout == "coo":
            idx = np.vstack([self.matrix.row_ids(), self.matrix.indices.astype(np.int64)])
            return torch.sparse_coo_tensor(
                torch.from_numpy(idx), data, size=self.shape, check_invariants=False
            ).coalesce()
        if layout != "csr":
            raise ValueError("layout must be 'csr' or 'coo'")
        return torch.sparse_csr_tensor(
            torch.from_numpy(self.matrix.indptr.astype(np.int64)),
            torch.from_numpy(self.matrix.indices.astype(np.int64)),
            data,
            size=self.shape,
            check_invariants=False,
        )

    def long(self) -> Table:
        """Tidy long table: row metadata, ``term_id``, ``term`` and ``count`` per nonzero."""
        rows = self.matrix.row_ids()
        cols: dict[str, Any] = {}
        for k in self.rows.columns:
            cols[k] = self.rows[k][rows]
        cols["row"] = rows
        cols["term_id"] = self.matrix.indices.astype(np.int64)
        terms = self.vocab.to_numpy()
        cols["term"] = (
            terms[self.matrix.indices].astype(object) if len(terms) else np.zeros(0, dtype=object)
        )
        cols["count"] = self.matrix.data
        return Table(cols)

    def _wide_labels(self) -> list[str]:
        if "label" in self.rows:
            return [str(x) for x in self.rows["label"].tolist()]
        return [str(i) for i in range(self.shape[0])]

    def to_pandas(self, wide: bool = False) -> Any:
        """Long format by default; ``wide=True`` gives a dense rows-by-terms DataFrame."""
        pd = require("pandas", "pandas", "to_pandas()")
        if not wide:
            return self.long().to_pandas()
        return pd.DataFrame(
            self.matrix.toarray(), index=self._wide_labels(), columns=list(self.vocab.terms)
        )

    def to_polars(self, wide: bool = False) -> Any:
        pl = require("polars", "polars", "to_polars()")
        if not wide:
            return self.long().to_polars()
        dense = self.matrix.toarray()
        data: dict[str, Any] = {"label": self._wide_labels()}
        for j, t in enumerate(self.vocab.terms):
            data[t] = dense[:, j]
        return pl.DataFrame(data)

    def to_arrow(self, wide: bool = False) -> Any:
        """A ``pyarrow.Table``; also what Hugging Face ``datasets.Dataset(table)`` accepts."""
        pa = require("pyarrow", "arrow", "to_arrow()")
        if not wide:
            return self.long().to_arrow()
        dense = self.matrix.toarray()
        data = {"label": pa.array(self._wide_labels())}
        for j, t in enumerate(self.vocab.terms):
            data[t] = pa.array(dense[:, j])
        return pa.table(data)

    def _with(
        self, matrix: CSR, vocab: Vocabulary | None = None, rows: Table | None = None
    ) -> Counts:
        out = object.__new__(type(self))
        out.__dict__.update(self.__dict__)
        out.matrix = matrix
        if vocab is not None:
            out.vocab = vocab
        if rows is not None:
            out.rows = rows
        return out

    def relative(self) -> Counts:
        """Row-normalized frequencies (each nonempty row sums to 1)."""
        sums = self.matrix.row_sums().astype(np.float64)
        per_entry = np.repeat(sums, np.diff(self.matrix.indptr))
        data = self.matrix.data.astype(np.float64) / np.where(per_entry > 0, per_entry, 1.0)
        return self._with(CSR(data, self.matrix.indices, self.matrix.indptr, self.matrix.shape))

    def per_million(self) -> Counts:
        """Row-normalized frequencies scaled to occurrences per million tokens."""
        rel = self.relative()
        rel.matrix.data = rel.matrix.data * 1e6
        return rel

    def compact(self) -> Counts:
        """Drop vocabulary columns that are zero in every row."""
        keep = np.flatnonzero(self.totals() != 0)
        return self._with(self.matrix.select_columns(keep), vocab=self.vocab.subset(keep))

    def drop_empty(self) -> Counts:
        """Drop rows with no counts."""
        keep = np.flatnonzero(np.diff(self.matrix.indptr) > 0)
        return self._with(self.matrix.select_rows(keep), rows=self.rows.take(keep))

    def min_count(self, threshold: int) -> Counts:
        """Zero out terms whose total count is below ``threshold``."""
        tot = self.totals()
        keep = tot[self.matrix.indices] >= threshold
        return self._with(self.matrix.filter(keep))


class PairCounts(Counts):
    """A vocab-by-vocab co-occurrence count matrix."""

    def __init__(
        self, matrix: CSR, vocab: Vocabulary, level: str, directed: bool, window: int, within: str
    ):
        rows = Table({"term": np.asarray(vocab.terms, dtype=object)})
        super().__init__(matrix, vocab, rows, by="term", level=level)
        self.directed = directed
        self.window = window
        self.within = within

    def __repr__(self) -> str:
        kind = "directed" if self.directed else "undirected"
        return f"PairCounts({kind}, window={self.window}, within={self.within!r}, terms={self.shape[0]}, nnz={self.nnz})"

    def pair(self, a: Any, b: Any) -> Any:
        i = self.vocab[a] if not isinstance(a, (int, np.integer)) else int(a)
        j = self.vocab[b] if not isinstance(b, (int, np.integer)) else int(b)
        s, e = int(self.matrix.indptr[i]), int(self.matrix.indptr[i + 1])
        hit = np.flatnonzero(self.matrix.indices[s:e] == j)
        if hit.size == 0:
            return 0
        v = self.matrix.data[s + int(hit[0])]
        return v.item() if hasattr(v, "item") else v

    def most_common(self, n: int | None = None, row: int | None = None) -> list[tuple[Any, Any]]:
        """Most frequent pairs as ``((term_a, term_b), count)``; undirected pairs listed once."""
        rows = self.matrix.row_ids()
        cols = self.matrix.indices.astype(np.int64)
        vals = self.matrix.data
        if row is not None:
            sel = rows == row
        elif not self.directed:
            sel = rows <= cols
        else:
            sel = np.ones(rows.size, dtype=bool)
        rows, cols, vals = rows[sel], cols[sel], vals[sel]
        order = np.lexsort((cols, rows, -vals))
        if n is not None:
            order = order[:n]
        t = self.vocab.terms
        return [((t[int(rows[k])], t[int(cols[k])]), vals[k].item()) for k in order.tolist()]

    def long(self) -> Table:
        rows = self.matrix.row_ids()
        terms = self.vocab.to_numpy()
        return Table(
            {
                "term_a_id": rows,
                "term_b_id": self.matrix.indices.astype(np.int64),
                "term_a": terms[rows].astype(object) if len(terms) else np.zeros(0, dtype=object),
                "term_b": terms[self.matrix.indices].astype(object)
                if len(terms)
                else np.zeros(0, dtype=object),
                "count": self.matrix.data,
            }
        )

    def to_counter(self, row: int | None = None) -> Counter[Any]:
        return Counter(dict(self.most_common(row=row)))


def empty_counts(vocab: Vocabulary, rows: Table, by: str, level: str) -> Counts:
    return Counts(
        from_coo(np.zeros(0), np.zeros(0), None, (len(rows), len(vocab))), vocab, rows, by, level
    )
