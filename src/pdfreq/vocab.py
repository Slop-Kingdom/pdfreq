from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import numpy as np


class Vocabulary:
    """Bidirectional term-to-id map shared across a corpus.

    ``terms[i]`` is the term with id ``i``; ``vocab["word"]`` gives the id.
    """

    __slots__ = ("_terms", "_index", "_array", "name")

    def __init__(self, terms: Sequence[str] = (), name: str = ""):
        self._terms: list[str] = list(terms)
        self._index: dict[Any, int] = {t: i for i, t in enumerate(self._terms)}
        self._array: np.ndarray | None = None
        self.name = name

    def __len__(self) -> int:
        return len(self._terms)

    def __iter__(self) -> Iterator[str]:
        return iter(self._terms)

    def __contains__(self, term: object) -> bool:
        return term in self._index

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)):
            return self._terms[int(key)]
        return self._index[key]

    def __repr__(self) -> str:
        head = ", ".join(repr(t) for t in self._terms[:5])
        more = ", ..." if len(self._terms) > 5 else ""
        return f"Vocabulary({self.name or 'terms'}: {len(self)} [{head}{more}])"

    @property
    def terms(self) -> list[str]:
        return self._terms

    def id(self, term: Any, default: int | None = None) -> int | None:
        return self._index.get(term, default)

    def term(self, i: int) -> str:
        return self._terms[int(i)]

    def ids(self, terms: Iterable[Any]) -> np.ndarray:
        """Ids of ``terms``; unknown terms map to -1."""
        get = self._index.get
        return np.fromiter((get(t, -1) for t in terms), dtype=np.int64)

    def lookup(self, ids: Any) -> np.ndarray:
        """Terms for an array of ids, as a numpy string array."""
        arr = self.to_numpy()
        return arr[np.asarray(ids, dtype=np.int64)]

    def to_numpy(self) -> np.ndarray:
        if self._array is None:
            self._array = (
                np.asarray(self._terms, dtype=str) if self._terms else np.zeros(0, dtype="<U1")
            )
        return self._array

    def to_dict(self) -> dict[Any, int]:
        return dict(self._index)

    def add(self, term: Any) -> int:
        v = self._index.get(term)
        if v is None:
            v = len(self._terms)
            self._index[term] = v
            self._terms.append(term)
            self._array = None
        return v

    def remap(self, terms: Sequence[Any]) -> np.ndarray:
        """Add ``terms`` (a local vocabulary) and return local-to-global id map."""
        out = np.empty(len(terms), dtype=np.int32)
        add = self.add
        for i, t in enumerate(terms):
            out[i] = add(t)
        return out

    def subset(self, ids: np.ndarray) -> Vocabulary:
        return Vocabulary([self._terms[int(i)] for i in ids], name=self.name)


class NgramVocabulary(Vocabulary):
    """Vocabulary of word n-grams. Each entry is a tuple of base-vocabulary ids."""

    __slots__ = ("tuples", "base", "sep")

    def __init__(self, tuples: np.ndarray, base: Vocabulary, sep: str = " "):
        self.tuples = np.asarray(tuples, dtype=np.int32).reshape(len(tuples), -1)
        self.base = base
        self.sep = sep
        words = base.to_numpy()
        if len(self.tuples):
            parts = words[self.tuples]
            terms = [sep.join(row) for row in parts.tolist()]
        else:
            terms = []
        super().__init__(terms, name=f"{base.name}-ngram")
        for i, row in enumerate(map(tuple, self.tuples.tolist())):
            self._index[row] = i

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and key and isinstance(key[0], str):
            key = tuple(self.base[k] for k in key)
        return super().__getitem__(key)

    @property
    def n(self) -> int:
        return int(self.tuples.shape[1]) if self.tuples.ndim == 2 else 0
