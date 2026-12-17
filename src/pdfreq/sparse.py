"""Plain-numpy CSR matrices, so the core never needs scipy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CSR:
    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray
    shape: tuple[int, int]

    @property
    def nnz(self) -> int:
        return int(self.data.shape[0])

    def row_ids(self) -> np.ndarray:
        return np.repeat(np.arange(self.shape[0], dtype=np.int64), np.diff(self.indptr))

    def column_sums(self) -> np.ndarray:
        out = np.bincount(self.indices, weights=self.data, minlength=self.shape[1])
        return out.astype(self.data.dtype, copy=False) if self.data.dtype.kind in "iu" else out

    def row_sums(self) -> np.ndarray:
        cs = np.zeros(self.nnz + 1, dtype=np.result_type(self.data.dtype, np.int64))
        np.cumsum(self.data, out=cs[1:])
        return (cs[self.indptr[1:]] - cs[self.indptr[:-1]]).astype(self.data.dtype, copy=False)

    def toarray(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=self.data.dtype)
        if self.nnz:
            out[self.row_ids(), self.indices] = self.data
        return out

    def astype(self, dtype: np.dtype | type) -> CSR:
        return CSR(self.data.astype(dtype), self.indices, self.indptr, self.shape)

    def filter(self, keep: np.ndarray) -> CSR:
        rows = self.row_ids()[keep]
        indptr = np.zeros(self.shape[0] + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=self.shape[0]), out=indptr[1:])
        return CSR(self.data[keep], self.indices[keep], indptr, self.shape)

    def select_columns(self, cols: np.ndarray) -> CSR:
        remap = np.full(self.shape[1], -1, dtype=np.int64)
        remap[cols] = np.arange(cols.size)
        new = remap[self.indices]
        keep = new >= 0
        out = self.filter(keep)
        out.indices = new[keep].astype(np.int32)
        out.shape = (self.shape[0], int(cols.size))
        return out

    def select_rows(self, rows: np.ndarray) -> CSR:
        rows = np.asarray(rows, dtype=np.int64)
        lengths = self.indptr[rows + 1] - self.indptr[rows]
        indptr = np.zeros(rows.size + 1, dtype=np.int64)
        np.cumsum(lengths, out=indptr[1:])
        total = int(indptr[-1])
        if total:
            offsets = np.repeat(self.indptr[rows] - indptr[:-1], lengths) + np.arange(total)
        else:
            offsets = np.zeros(0, dtype=np.int64)
        return CSR(
            self.data[offsets], self.indices[offsets], indptr, (int(rows.size), self.shape[1])
        )

    def transpose(self) -> CSR:
        return from_coo(self.indices, self.row_ids(), self.data, (self.shape[1], self.shape[0]))


def from_coo(
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray | None,
    shape: tuple[int, int],
    dtype: np.dtype | type = np.int64,
) -> CSR:
    """Build a CSR matrix from coordinates, summing duplicates."""
    nrows, ncols = int(shape[0]), int(shape[1])
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.size == 0:
        return CSR(
            np.zeros(0, dtype=dtype),
            np.zeros(0, dtype=np.int32),
            np.zeros(nrows + 1, dtype=np.int64),
            (nrows, ncols),
        )
    if nrows * max(ncols, 1) < 2**62:
        key = rows * max(ncols, 1) + cols
        order = np.argsort(key, kind="stable")
        skey = key[order]
        flag = np.empty(skey.size, dtype=bool)
        flag[0] = True
        flag[1:] = skey[1:] != skey[:-1]
        uniq = skey[flag]
        urows = uniq // max(ncols, 1)
        ucols = uniq % max(ncols, 1)
    else:
        order = np.lexsort((cols, rows))
        srows = rows[order]
        scols = cols[order]
        flag = np.empty(srows.size, dtype=bool)
        flag[0] = True
        flag[1:] = (srows[1:] != srows[:-1]) | (scols[1:] != scols[:-1])
        urows = srows[flag]
        ucols = scols[flag]
    starts = np.flatnonzero(flag)
    if vals is None:
        data = np.diff(np.r_[starts, order.size]).astype(dtype)
    else:
        data = np.add.reduceat(np.asarray(vals)[order], starts).astype(dtype)
    indptr = np.zeros(nrows + 1, dtype=np.int64)
    np.cumsum(np.bincount(urows, minlength=nrows), out=indptr[1:])
    return CSR(data, ucols.astype(np.int32), indptr, (nrows, ncols))


def aggregate_rows(m: CSR, group: np.ndarray, n_groups: int, keep: np.ndarray | None = None) -> CSR:
    """Sum rows of ``m`` into ``n_groups`` rows given a group id per row (an indicator product)."""
    rows = m.row_ids()
    cols = m.indices
    vals = m.data
    if keep is not None:
        rows = rows[keep]
        cols = cols[keep]
        vals = vals[keep]
    return from_coo(group[rows], cols, vals, (n_groups, m.shape[1]), dtype=m.data.dtype)


def matmul(a: CSR, b: CSR) -> CSR:
    """Sparse product ``a @ b`` by expanding every nonzero of ``a`` against a row of ``b``."""
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"shape mismatch {a.shape} @ {b.shape}")
    arows = a.row_ids()
    acols = a.indices.astype(np.int64)
    lengths = b.indptr[acols + 1] - b.indptr[acols]
    total = int(lengths.sum())
    if total == 0:
        return from_coo(np.zeros(0), np.zeros(0), None, (a.shape[0], b.shape[1]))
    rep_rows = np.repeat(arows, lengths)
    begin = np.repeat(b.indptr[acols], lengths)
    within = np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    pos = begin + within
    vals = np.repeat(a.data, lengths) * b.data[pos]
    dtype = np.result_type(a.data.dtype, b.data.dtype)
    return from_coo(rep_rows, b.indices[pos], vals, (a.shape[0], b.shape[1]), dtype=dtype)
