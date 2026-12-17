from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pdfreq.table import Table


@dataclass
class Stats:
    """Descriptive counts per segment. No statistics beyond counting are computed.

    ``word_length_hist[i, L]``: tokens of length ``L`` in row ``i``.
    ``sentence_length_hist[i, L]``: sentences of ``L`` (unmasked) tokens starting in row ``i``.
    ``growth(i)``: number of types seen up to each token position in row ``i``.
    """

    rows: Table
    tokens: np.ndarray
    types: np.ndarray
    hapax: np.ndarray
    dis: np.ndarray
    word_length_hist: np.ndarray
    sentence_length_hist: np.ndarray
    growth_flat: np.ndarray
    growth_offsets: np.ndarray
    by: str = "corpus"
    level: str = "norm"

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def __repr__(self) -> str:
        return f"Stats(by={self.by!r}, level={self.level!r}, rows={len(self)}, tokens={int(self.tokens.sum())})"

    def growth(self, row: int = 0) -> np.ndarray:
        s, e = int(self.growth_offsets[row]), int(self.growth_offsets[row + 1])
        return self.growth_flat[s:e]

    @property
    def growth_arrays(self) -> list[np.ndarray]:
        return [self.growth(i) for i in range(len(self))]

    def table(self) -> Table:
        cols: dict[str, Any] = {k: self.rows[k] for k in self.rows.columns}
        cols.update(tokens=self.tokens, types=self.types, hapax=self.hapax, dis_legomena=self.dis)
        return Table(cols)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "types": self.types,
            "hapax": self.hapax,
            "dis_legomena": self.dis,
            "word_length_hist": self.word_length_hist,
            "sentence_length_hist": self.sentence_length_hist,
            "growth": self.growth_arrays,
        }

    def to_pandas(self) -> Any:
        return self.table().to_pandas()

    def to_polars(self) -> Any:
        return self.table().to_polars()

    def to_arrow(self) -> Any:
        return self.table().to_arrow()
