from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from pdfreq._compat import require


def _as_column(values: Any) -> np.ndarray:
    if isinstance(values, np.ndarray):
        return values
    values = list(values)
    if values and all(isinstance(v, str) for v in values):
        return np.asarray(values, dtype=object)
    try:
        arr = np.asarray(values)
    except ValueError:
        arr = np.empty(len(values), dtype=object)
        arr[:] = values
    if arr.dtype.kind == "U":
        arr = arr.astype(object)
    return arr


class Table:
    """A small column store: a dict of equally long numpy arrays with dataframe converters."""

    __slots__ = ("_columns",)

    def __init__(self, columns: Mapping[str, Any] | None = None):
        self._columns: dict[str, np.ndarray] = {}
        for k, v in (columns or {}).items():
            self._columns[k] = _as_column(v)
        lengths = {len(v) for v in self._columns.values()}
        if len(lengths) > 1:
            raise ValueError(
                f"columns have different lengths: { {k: len(v) for k, v in self._columns.items()} }"
            )

    def __len__(self) -> int:
        for v in self._columns.values():
            return len(v)
        return 0

    def __getitem__(self, key: str) -> np.ndarray:
        return self._columns[key]

    def __contains__(self, key: object) -> bool:
        return key in self._columns

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __getattr__(self, name: str) -> np.ndarray:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._columns[name]
        except KeyError:
            raise AttributeError(name) from None

    def __repr__(self) -> str:
        return f"Table({len(self)} rows: {', '.join(self._columns)})"

    @property
    def columns(self) -> list[str]:
        return list(self._columns)

    def row(self, i: int) -> dict[str, Any]:
        return {
            k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in self._columns.items()
        }

    def rows(self) -> Iterator[dict[str, Any]]:
        for i in range(len(self)):
            yield self.row(i)

    def take(self, idx: Any) -> Table:
        return Table({k: v[idx] for k, v in self._columns.items()})

    def with_columns(self, **cols: Any) -> Table:
        out = dict(self._columns)
        out.update(cols)
        return Table(out)

    def to_dict(self) -> dict[str, np.ndarray]:
        return dict(self._columns)

    def to_pandas(self) -> Any:
        pd = require("pandas", "pandas", "to_pandas()")
        return pd.DataFrame(dict(self._columns))

    def to_polars(self) -> Any:
        pl = require("polars", "polars", "to_polars()")
        return pl.DataFrame(
            {k: (v.tolist() if v.dtype == object else v) for k, v in self._columns.items()}
        )

    def to_arrow(self) -> Any:
        pa = require("pyarrow", "arrow", "to_arrow()")
        arrays = {}
        for k, v in self._columns.items():
            arrays[k] = pa.array(v.tolist()) if v.dtype == object else pa.array(v)
        return pa.table(arrays)
