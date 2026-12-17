from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pdfreq import stopwords as _stopwords
from pdfreq._pdfium import nest_outline
from pdfreq.counts import Counts, PairCounts
from pdfreq.extract import FLAG_BOLD, FLAG_ITALIC, DocData
from pdfreq.heuristics import ROLE_NAMES, Role
from pdfreq.sparse import CSR, aggregate_rows, from_coo, matmul
from pdfreq.stats import Stats
from pdfreq.table import Table
from pdfreq.vocab import NgramVocabulary, Vocabulary

LEVELS = ("surface", "norm", "lemma")
SEGMENT_LEVELS = ("corpus", "document", "page", "section", "paragraph", "line", "sentence")
_BY_ALIASES = {
    "doc": "document",
    "docs": "document",
    "documents": "document",
    "file": "document",
    "pages": "page",
    "sections": "section",
    "para": "paragraph",
    "paragraphs": "paragraph",
    "lines": "line",
    "sentences": "sentence",
    "sent": "sentence",
    "all": "corpus",
    None: "corpus",
}
_TOKEN_ARRAYS = (
    "surface_id",
    "norm_id",
    "lemma_id",
    "doc",
    "page",
    "char_start",
    "char_end",
    "x0",
    "y0",
    "x1",
    "y1",
    "font_size",
    "flags",
    "font_id",
    "role",
    "line",
)


def _norm_by(by: Any) -> str:
    key = by.lower() if isinstance(by, str) else by
    key = _BY_ALIASES.get(key, key)
    if key not in SEGMENT_LEVELS:
        raise ValueError(f"unknown segment level {by!r}; expected one of {SEGMENT_LEVELS}")
    return str(key)


def _norm_level(level: Any) -> str:
    key = str(level).lower()
    if key not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {LEVELS}")
    return key


class Tokens:
    """The token stream (or a filtered view of it) as parallel numpy arrays.

    Attributes: ``surface_id``, ``norm_id``, ``lemma_id``, ``doc``, ``page``, ``char_start``,
    ``char_end``, ``x0``, ``y0``, ``x1``, ``y1``, ``font_size``, ``flags``, ``bold``,
    ``italic``, ``font_id``, ``role``, ``line``, ``sentence`` and ``index`` (position in the
    full stream).
    """

    def __init__(self, corpus: Corpus, index: np.ndarray | None):
        self._corpus = corpus
        self._index = index

    def __len__(self) -> int:
        if self._index is None:
            return self._corpus.n_tokens
        return int(self._index.size)

    def __repr__(self) -> str:
        return f"Tokens({len(self)} tokens)"

    def _get(self, name: str) -> np.ndarray:
        arr = self._corpus._tok[name]
        return arr if self._index is None else arr[self._index]

    def __getattr__(self, name: str) -> np.ndarray:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in _TOKEN_ARRAYS:
            return self._get(name)
        if name == "bold":
            return (self._get("flags") & FLAG_BOLD) != 0
        if name == "italic":
            return (self._get("flags") & FLAG_ITALIC) != 0
        if name == "sentence":
            return (
                self._corpus._segment_of_token("sentence")
                if self._index is None
                else self._corpus._segment_of_token("sentence")[self._index]
            )
        if name == "index":
            return np.arange(self._corpus.n_tokens) if self._index is None else self._index
        raise AttributeError(name)

    def ids(self, level: str = "norm") -> np.ndarray:
        return self._get(f"{_norm_level(level)}_id")

    def text(self, level: str = "surface") -> np.ndarray:
        """Token strings at ``level`` as a numpy string array."""
        lv = _norm_level(level)
        return self._corpus.vocab(lv).lookup(self.ids(lv))

    def role_names(self) -> np.ndarray:
        return np.asarray(ROLE_NAMES, dtype=object)[self._get("role")]

    def table(self) -> Table:
        cols: dict[str, Any] = {"index": self.index}
        for name in _TOKEN_ARRAYS:
            cols[name] = self._get(name)
        cols["sentence"] = self.sentence
        cols["surface"] = self.text("surface").astype(object)
        cols["norm"] = self.text("norm").astype(object)
        cols["lemma"] = self.text("lemma").astype(object)
        return Table(cols)

    def to_pandas(self) -> Any:
        return self.table().to_pandas()

    def to_polars(self) -> Any:
        return self.table().to_polars()

    def to_arrow(self) -> Any:
        return self.table().to_arrow()


@dataclass
class _Query:
    atom_mask: np.ndarray
    col_table: np.ndarray | None
    atom_row: np.ndarray | None
    min_count: int | None

    def keep_columns(self, atoms: np.ndarray, ids: np.ndarray) -> np.ndarray | None:
        if self.col_table is None:
            return None
        if self.atom_row is None:
            return self.col_table[0][ids]
        return self.col_table[self.atom_row[atoms], ids]


class Corpus:
    """One or more PDFs as a token stream, segments, structure and count queries.

    A single document is a corpus of size one. Build it with :func:`pdfreq.load`.
    """

    def __init__(self) -> None:
        self._docs: list[dict[str, Any]] = []
        self._tok: dict[str, np.ndarray] = {}
        self._vocabs: dict[str, Vocabulary] = {}
        self._fonts: Table = Table()
        self._lines: Table = Table()
        self._pages: Table = Table()
        self._sections: Table = Table()
        self._images: Table = Table()
        self._starts: dict[str, np.ndarray] = {}
        self._config: dict[str, Any] = {}
        self._count_header_footer = False
        self._cache: dict[Any, Any] = {}

    @classmethod
    def from_documents(
        cls,
        docs: Sequence[DocData],
        config: dict[str, Any] | None = None,
        count_header_footer: bool = False,
    ) -> Corpus:
        self = cls()
        self._config = dict(config or {})
        self._count_header_footer = bool(count_header_footer)
        vs = Vocabulary(name="surface")
        vn = Vocabulary(name="norm")
        vl = Vocabulary(name="lemma")
        font_vocab = Vocabulary(name="font")
        font_rows: dict[str, list[Any]] = {
            k: [] for k in ("name", "bold", "italic", "weight", "glyphs", "size_min", "size_max")
        }
        tok_parts: dict[str, list[np.ndarray]] = {k: [] for k in _TOKEN_ARRAYS}
        line_parts: list[dict[str, np.ndarray]] = []
        page_parts: list[dict[str, np.ndarray]] = []
        sec_parts: list[dict[str, Any]] = []
        img_parts: list[dict[str, np.ndarray]] = []
        starts: dict[str, list[np.ndarray]] = {
            k: [] for k in ("document", "page", "section", "paragraph", "line", "sentence")
        }
        tok_off = 0
        line_off = 0
        para_off = 0
        sec_off = 0
        for di, d in enumerate(docs):
            t = d.tokens
            n = int(t["surface"].shape[0])
            rs = vs.remap(d.surface_terms)
            rn = vn.remap(d.norm_terms)
            rl = vl.remap(d.lemma_terms)
            rf = np.empty(len(d.font_names), dtype=np.int32)
            for fi, name in enumerate(d.font_names):
                key = (
                    name,
                    bool(d.fonts["bold"][fi]),
                    bool(d.fonts["italic"][fi]),
                    int(d.fonts["weight"][fi]),
                )
                gid = font_vocab.id(key)
                if gid is None:
                    gid = font_vocab.add(key)
                    font_rows["name"].append(name)
                    font_rows["bold"].append(key[1])
                    font_rows["italic"].append(key[2])
                    font_rows["weight"].append(key[3])
                    font_rows["glyphs"].append(0)
                    font_rows["size_min"].append(np.inf)
                    font_rows["size_max"].append(-np.inf)
                font_rows["glyphs"][gid] += int(d.fonts["glyphs"][fi])
                smin = float(d.fonts["size_min"][fi])
                smax = float(d.fonts["size_max"][fi])
                if not np.isnan(smin):
                    font_rows["size_min"][gid] = min(font_rows["size_min"][gid], smin)
                if not np.isnan(smax):
                    font_rows["size_max"][gid] = max(font_rows["size_max"][gid], smax)
                rf[fi] = gid
            line_page_numbers = (
                d.pages["number"][d.lines["page"]]
                if d.lines["page"].size
                else np.zeros(0, dtype=np.int32)
            )
            tok_line = t["line"].astype(np.int64)
            tok_parts["surface_id"].append(rs[t["surface"]] if n else np.zeros(0, np.int32))
            tok_parts["norm_id"].append(rn[t["norm"]] if n else np.zeros(0, np.int32))
            tok_parts["lemma_id"].append(rl[t["lemma"]] if n else np.zeros(0, np.int32))
            tok_parts["doc"].append(np.full(n, di, dtype=np.int32))
            tok_parts["page"].append(t["page"].astype(np.int32))
            tok_parts["char_start"].append(t["char_start"].astype(np.int32))
            tok_parts["char_end"].append(t["char_end"].astype(np.int32))
            for k in ("x0", "y0", "x1", "y1", "font_size"):
                tok_parts[k].append(t[k].astype(np.float32))
            tok_parts["flags"].append(t["flags"].astype(np.uint8))
            fonts_local = t["font"].astype(np.int64)
            tok_parts["font_id"].append(
                np.where(
                    fonts_local >= 0, rf[np.maximum(fonts_local, 0)] if rf.size else -1, -1
                ).astype(np.int32)
            )
            tok_parts["role"].append(
                d.lines["role"][tok_line].astype(np.uint8) if n else np.zeros(0, np.uint8)
            )
            tok_parts["line"].append((tok_line + line_off).astype(np.int64))
            nl = int(d.lines["page"].shape[0])
            line_parts.append(
                {
                    "doc": np.full(nl, di, dtype=np.int32),
                    "page": line_page_numbers.astype(np.int32),
                    "char_start": d.lines["char_start"],
                    "char_end": d.lines["char_end"],
                    "x0": d.lines["x0"],
                    "y0": d.lines["y0"],
                    "x1": d.lines["x1"],
                    "y1": d.lines["y1"],
                    "baseline": d.lines["baseline"],
                    "font_size": d.lines["font_size"],
                    "bold": d.lines["bold"],
                    "italic": d.lines["italic"],
                    "font_id": np.where(
                        d.lines["font"] >= 0,
                        rf[np.maximum(d.lines["font"], 0)] if rf.size else -1,
                        -1,
                    ).astype(np.int32),
                    "column": d.lines["column"],
                    "band": d.lines["band"],
                    "rotated": d.lines["rotated"] >= 0.5,
                    "role": d.lines["role"].astype(np.uint8),
                    "paragraph": (d.lines["para"].astype(np.int64) + para_off),
                    "tok_start": d.lines["tok_start"].astype(np.int64) + tok_off,
                    "tok_end": d.lines["tok_end"].astype(np.int64) + tok_off,
                }
            )
            npg = int(d.pages["number"].shape[0])
            pnum = d.pages["number"].astype(np.int64)
            pstart = np.searchsorted(t["page"].astype(np.int64), pnum, side="left") + tok_off
            pend = np.searchsorted(t["page"].astype(np.int64), pnum, side="right") + tok_off
            page_parts.append(
                {
                    "doc": np.full(npg, di, dtype=np.int32),
                    "page": d.pages["number"].astype(np.int32),
                    "width": d.pages["width"],
                    "height": d.pages["height"],
                    "rotation": d.pages["rotation"],
                    "nchars": d.pages["nchars"],
                    "images": d.pages["images"],
                    "annotations": d.pages["annotations"],
                    "tok_start": pstart.astype(np.int64),
                    "tok_end": pend.astype(np.int64),
                }
            )
            sec = d.sections
            ns = len(sec["title"])
            first_page = int(pnum[0]) if npg else 0
            sec_parts.append(
                {
                    "doc": np.full(ns + 1, di, dtype=np.int32),
                    "title": [""] + list(sec["title"]),
                    "path": [""] + list(sec["path"]),
                    "depth": np.r_[0, np.asarray(sec["depth"], dtype=np.int64)].astype(np.int32),
                    "parent": np.r_[
                        -1,
                        np.where(
                            np.asarray(sec["parent"]) >= 0,
                            np.asarray(sec["parent"]) + 1 + sec_off,
                            sec_off,
                        ),
                    ].astype(np.int64)
                    if ns
                    else np.asarray([-1], dtype=np.int64),
                    "page": np.r_[first_page, np.asarray(sec["page"], dtype=np.int64)].astype(
                        np.int32
                    ),
                    "tok_start": np.r_[0, np.asarray(sec["start"], dtype=np.int64)].astype(np.int64)
                    + tok_off,
                }
            )
            img_parts.append(
                {
                    "doc": np.full(d.images["page"].shape[0], di, dtype=np.int32),
                    "page": d.images["page"].astype(np.int32),
                    "x0": d.images["box"][:, 0].astype(np.float32),
                    "y0": d.images["box"][:, 1].astype(np.float32),
                    "x1": d.images["box"][:, 2].astype(np.float32),
                    "y1": d.images["box"][:, 3].astype(np.float32),
                }
            )
            starts["document"].append(np.asarray([tok_off], dtype=np.int64))
            starts["page"].append(pstart.astype(np.int64))
            starts["section"].append(sec_parts[-1]["tok_start"])
            para = d.lines["para"]
            if para.size:
                first_lines = np.flatnonzero(np.r_[True, para[1:] != para[:-1]])
                starts["paragraph"].append(
                    d.lines["tok_start"][first_lines].astype(np.int64) + tok_off
                )
            starts["line"].append(d.lines["tok_start"].astype(np.int64) + tok_off)
            starts["sentence"].append(d.sentence_starts.astype(np.int64) + tok_off)
            self._docs.append(
                {
                    "name": d.name,
                    "path": d.path,
                    "digest": d.digest,
                    "page_text": d.page_text,
                    "page_numbers": [int(p) for p in pnum.tolist()],
                    "meta": d.meta,
                    "fonts": rf,
                    "tok_start": tok_off,
                    "tok_end": tok_off + n,
                }
            )
            tok_off += n
            line_off += nl
            para_off += int(para.max()) + 1 if para.size else 0
            sec_off += ns + 1
        self._vocabs = {"surface": vs, "norm": vn, "lemma": vl}
        self._tok = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in tok_parts.items()}
        for k, dt in (
            ("surface_id", np.int32),
            ("norm_id", np.int32),
            ("lemma_id", np.int32),
            ("doc", np.int32),
            ("page", np.int32),
            ("char_start", np.int32),
            ("char_end", np.int32),
            ("flags", np.uint8),
            ("font_id", np.int32),
            ("role", np.uint8),
            ("line", np.int64),
        ):
            self._tok[k] = self._tok[k].astype(dt, copy=False)
        for k in ("x0", "y0", "x1", "y1", "font_size"):
            self._tok[k] = self._tok[k].astype(np.float32, copy=False)
        self._fonts = Table(
            {
                "name": np.asarray(font_rows["name"], dtype=object),
                "bold": np.asarray(font_rows["bold"], dtype=bool),
                "italic": np.asarray(font_rows["italic"], dtype=bool),
                "weight": np.asarray(font_rows["weight"], dtype=np.int32),
                "glyphs": np.asarray(font_rows["glyphs"], dtype=np.int64),
                "size_min": np.asarray(font_rows["size_min"], dtype=np.float32),
                "size_max": np.asarray(font_rows["size_max"], dtype=np.float32),
            }
        )
        self._lines = _concat_table(line_parts)
        self._pages = _concat_table(page_parts)
        self._images = _concat_table(img_parts)
        self._sections = _concat_table(sec_parts)
        self._starts = {
            k: (np.concatenate(v) if v else np.zeros(0, dtype=np.int64)).astype(np.int64)
            for k, v in starts.items()
        }
        return self

    @property
    def n_tokens(self) -> int:
        return int(self._tok["surface_id"].shape[0]) if self._tok else 0

    @property
    def n_documents(self) -> int:
        return len(self._docs)

    def __len__(self) -> int:
        return self.n_documents

    def __repr__(self) -> str:
        return (
            f"Corpus({self.n_documents} documents, {len(self._pages)} pages, {self.n_tokens} tokens, "
            f"{len(self._vocabs.get('norm', ()))} norm types)"
        )

    @property
    def documents(self) -> list[str]:
        """Document names, in corpus order."""
        return [d["name"] for d in self._docs]

    @property
    def paths(self) -> list[str | None]:
        return [d["path"] for d in self._docs]

    @property
    def config(self) -> dict[str, Any]:
        return dict(self._config)

    def vocab(self, level: str = "norm") -> Vocabulary:
        """The corpus-wide vocabulary at ``level`` (``surface``, ``norm`` or ``lemma``)."""
        return self._vocabs[_norm_level(level)]

    @property
    def fonts(self) -> Table:
        """Font table indexed by ``Tokens.font_id``."""
        return self._fonts

    @property
    def lines(self) -> Table:
        return self._lines

    @property
    def pages(self) -> Table:
        return self._pages

    @property
    def sections(self) -> Table:
        """Section table, including one root section (depth 0, path ``""``) per document."""
        return self._sections

    @property
    def images(self) -> Table:
        return self._images

    def doc_index(self, doc: Any) -> int:
        if isinstance(doc, (int, np.integer)):
            i = int(doc)
            if not -len(self._docs) <= i < len(self._docs):
                raise IndexError(doc)
            return i % len(self._docs)
        key = os.fspath(doc) if not isinstance(doc, str) else doc
        for i, d in enumerate(self._docs):
            if key in (d["name"], d["path"]):
                return i
        base = os.path.basename(key)
        for i, d in enumerate(self._docs):
            if base and base == os.path.basename(d["name"]):
                return i
        raise KeyError(f"no document named {doc!r}")

    def page_text(self, doc: Any = 0, page: int | None = None) -> Any:
        """Reading-order text of one page (``char_start``/``char_end`` index into it)."""
        d = self._docs[self.doc_index(doc)]
        if page is None:
            return list(d["page_text"])
        return d["page_text"][d["page_numbers"].index(int(page))]

    def tokens(self, **filters: Any) -> Tokens:
        """The token stream, optionally filtered with the same masks as :meth:`counts`."""
        if not filters:
            return Tokens(self, None)
        level = _norm_level(filters.pop("level", "norm"))
        q = self._query(level, **filters)
        mask = self._token_mask(level, q)
        return Tokens(self, np.flatnonzero(mask))

    def _segment_bounds(self, level: str) -> tuple[np.ndarray, np.ndarray]:
        n = self.n_tokens
        if level == "corpus":
            return np.asarray([0], dtype=np.int64), np.asarray([n], dtype=np.int64)
        s = self._starts[level]
        e = np.r_[s[1:], n].astype(np.int64) if s.size else s
        return s, e

    def _atoms(self) -> np.ndarray:
        key = "atoms"
        if key not in self._cache:
            n = self.n_tokens
            parts = [
                self._starts[k]
                for k in ("document", "page", "section", "paragraph", "line", "sentence")
            ]
            allstarts = np.unique(np.concatenate(parts + [np.asarray([0], dtype=np.int64)]))
            self._cache[key] = allstarts[allstarts < n] if n else np.zeros(0, dtype=np.int64)
        return self._cache[key]

    def _atom_of_token(self) -> np.ndarray:
        key = "atom_of_token"
        if key not in self._cache:
            atoms = self._atoms()
            lengths = np.diff(np.r_[atoms, self.n_tokens])
            self._cache[key] = np.repeat(np.arange(atoms.size, dtype=np.int64), lengths)
        return self._cache[key]

    def _group_of_atom(self, by: str, depth: int | None = None) -> tuple[np.ndarray, int]:
        key = ("group", by, depth)
        if key not in self._cache:
            atoms = self._atoms()
            if by == "corpus":
                res = (np.zeros(atoms.size, dtype=np.int64), 1)
            else:
                s = self._starts[by]
                g = (np.searchsorted(s, atoms, side="right") - 1).astype(np.int64)
                n_groups = int(s.size)
                if by == "section" and depth is not None:
                    anc, keep = self._section_ancestors(depth)
                    remap = np.full(n_groups, -1, dtype=np.int64)
                    remap[keep] = np.arange(keep.size)
                    g = remap[anc[g]]
                    n_groups = int(keep.size)
                res = (g, n_groups)
            self._cache[key] = res
        return self._cache[key]

    def _section_ancestors(self, depth: int) -> tuple[np.ndarray, np.ndarray]:
        dep = self._sections["depth"].astype(np.int64)
        par = self._sections["parent"].astype(np.int64)
        anc = np.arange(dep.size, dtype=np.int64)
        for _ in range(int(dep.max()) if dep.size else 0):
            move = dep[anc] > depth
            if not np.any(move):
                break
            anc = np.where(move, par[anc], anc)
        keep = np.flatnonzero(dep <= depth)
        return anc, keep

    def _segment_of_token(self, by: str) -> np.ndarray:
        key = ("seg_of_token", by)
        if key not in self._cache:
            g, _ = self._group_of_atom(by)
            self._cache[key] = g[self._atom_of_token()]
        return self._cache[key]

    def _atom_attr(self, name: str) -> np.ndarray:
        key = ("atom_attr", name)
        if key not in self._cache:
            atoms = self._atoms()
            self._cache[key] = (
                self._tok[name][atoms] if atoms.size else np.zeros(0, dtype=self._tok[name].dtype)
            )
        return self._cache[key]

    def _base(self, level: str) -> CSR:
        key = ("base", level)
        if key not in self._cache:
            ids = self._tok[f"{level}_id"]
            atoms = self._atoms()
            self._cache[key] = from_coo(
                self._atom_of_token(), ids, None, (atoms.size, len(self._vocabs[level]))
            )
        return self._cache[key]

    def _role_mask(self, role: Any) -> np.ndarray:
        out = np.zeros(len(Role), dtype=bool)
        if role is None:
            out[:] = True
            if not self._count_header_footer:
                out[Role.HEADER_FOOTER] = False
            return out
        if isinstance(role, str) and role.lower() == "all":
            out[:] = True
            return out
        items = [role] if isinstance(role, (str, Role, int, np.integer)) else list(role)
        for r in items:
            out[int(Role.parse(r))] = True
        return out

    def _page_mask(self, pages: Any) -> np.ndarray | None:
        if pages is None:
            return None
        atom_page = self._atom_attr("page").astype(np.int64)
        atom_doc = self._atom_attr("doc").astype(np.int64)
        if isinstance(pages, dict):
            mask = np.zeros(atom_page.size, dtype=bool)
            for doc, sel in pages.items():
                di = self.doc_index(doc)
                mask |= (atom_doc == di) & np.isin(atom_page, _page_list(sel, atom_page))
            return mask
        return np.isin(atom_page, _page_list(pages, atom_page))

    def _section_mask(self, sections: Any) -> np.ndarray | None:
        if sections is None:
            return None
        g, _ = self._group_of_atom("section")
        sec = self._sections
        n = len(sec)
        sel = np.zeros(n, dtype=bool)
        if callable(sections):
            for i in range(n):
                sel[i] = bool(sections(sec.row(i)))
        else:
            wanted = {
                str(w) for w in ([sections] if isinstance(sections, (str, int)) else list(sections))
            }
            paths = sec["path"].tolist()
            titles = sec["title"].tolist()
            for i in range(n):
                sel[i] = str(paths[i]) in wanted or (bool(titles[i]) and str(titles[i]) in wanted)
        parent = sec["parent"].astype(np.int64)
        for i in range(n):
            if not sel[i] and parent[i] >= 0 and sel[parent[i]]:
                sel[i] = True
        return sel[g]

    def _doc_mask(self, docs: Any) -> np.ndarray | None:
        if docs is None:
            return None
        items = [docs] if isinstance(docs, (str, int, np.integer, os.PathLike)) else list(docs)
        idx = [self.doc_index(d) for d in items]
        return np.isin(self._atom_attr("doc"), idx)

    def _keep_terms(self, level: str, words: frozenset[str]) -> np.ndarray:
        key = ("stop", level, hash(words), len(words))
        if key not in self._cache:
            terms = self._vocabs[level].terms
            if level == "surface":
                flags = np.fromiter(
                    (t.casefold() in words for t in terms), dtype=bool, count=len(terms)
                )
            else:
                flags = np.fromiter((t in words for t in terms), dtype=bool, count=len(terms))
            self._cache[key] = ~flags
        return self._cache[key]

    @property
    def languages(self) -> list[str]:
        """Language of each document: the configured one, or the detected one with ``lang="auto"``."""
        return [str(d["meta"].get("language", "und")) for d in self._docs]

    def _stop_mask(self, level: str, stopwords: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
        if isinstance(stopwords, str) and stopwords.strip().lower() == _stopwords.AUTO:
            langs = self.languages
            uniq = sorted(set(langs))
            rows = []
            for lang in uniq:
                words = _stopwords.get(lang) if _stopwords.has(lang) else frozenset()
                rows.append(self._keep_terms(level, words))
            if not rows:
                return None, None
            table = np.stack(rows)
            doc_row = np.asarray([uniq.index(lang) for lang in langs], dtype=np.int64)
            return table, doc_row[self._atom_attr("doc").astype(np.int64)]
        resolved = _stopwords.resolve(stopwords)
        if resolved is None:
            return None, None
        return self._keep_terms(level, resolved)[None, :], None

    def _query(
        self,
        level: str,
        role: Any = None,
        stopwords: Any = None,
        min_count: int | None = None,
        pages: Any = None,
        sections: Any = None,
        docs: Any = None,
    ) -> _Query:
        atom_role = self._atom_attr("role").astype(np.int64)
        mask = self._role_mask(role)[atom_role] if atom_role.size else np.zeros(0, dtype=bool)
        for extra in (self._page_mask(pages), self._section_mask(sections), self._doc_mask(docs)):
            if extra is not None:
                mask = mask & extra
        table, atom_row = self._stop_mask(level, stopwords)
        return _Query(mask, table, atom_row, min_count)

    def _token_mask(self, level: str, q: _Query) -> np.ndarray:
        if not self.n_tokens:
            return np.zeros(0, dtype=bool)
        atoms = self._atom_of_token()
        mask = q.atom_mask[atoms]
        cols = q.keep_columns(atoms, self._tok[f"{level}_id"])
        if cols is not None:
            mask = mask & cols
        return mask

    def counts(
        self,
        by: str = "corpus",
        level: str = "norm",
        role: Any = None,
        stopwords: Any = None,
        min_count: int | None = None,
        pages: Any = None,
        sections: Any = None,
        docs: Any = None,
        depth: int | None = None,
    ) -> Counts:
        """Term counts grouped into segments.

        ``by``: corpus, document, page, section, paragraph, line or sentence.
        ``level``: surface, norm or lemma. ``role``: one role, several, ``"all"``, or None for
        the default (everything except header_footer). ``stopwords``: language code(s) or
        words. ``pages``: page numbers (0-based), a slice or ``{doc: pages}``. ``sections``:
        section paths such as ``"3.2"`` (descendants included), titles, or a predicate.
        ``depth`` aggregates ``by="section"`` rows to sections of at most that depth.
        All filters are masks over precomputed counts; nothing is re-extracted.
        """
        by = _norm_by(by)
        level = _norm_level(level)
        q = self._query(level, role, stopwords, min_count, pages, sections, docs)
        base = self._base(level)
        rows = base.row_ids()
        keep = q.atom_mask[rows] if rows.size else np.zeros(0, dtype=bool)
        cols = q.keep_columns(rows, base.indices) if rows.size else None
        if cols is not None:
            keep &= cols
        group, n_groups = self._group_of_atom(by, depth if by == "section" else None)
        if by == "section" and depth is not None:
            keep &= group[rows] >= 0
        matrix = aggregate_rows(base, group, n_groups, keep)
        out = Counts(matrix, self._vocabs[level], self.segment_table(by, depth), by=by, level=level)
        if min_count:
            out = out.min_count(int(min_count))
        return out

    def segment_table(self, by: str = "page", depth: int | None = None) -> Table:
        """Metadata for the segments at one level: one row per count-matrix row."""
        by = _norm_by(by)
        key = ("segtable", by, depth)
        if key in self._cache:
            return self._cache[key]
        starts, ends = self._segment_bounds(by)
        n = self.n_tokens
        page = self._tok["page"]
        docs = self._tok["doc"]
        names = np.asarray([d["name"] for d in self._docs], dtype=object)
        paths = np.asarray([d["path"] or "" for d in self._docs], dtype=object)
        nonempty = ends > starts
        safe_s = np.minimum(starts, max(n - 1, 0))
        safe_e = np.minimum(np.maximum(ends - 1, 0), max(n - 1, 0))
        cols: dict[str, Any] = {}
        if by == "corpus":
            cols = {
                "label": np.asarray(["corpus"], dtype=object),
                "documents": np.asarray([len(self._docs)]),
                "tok_start": starts,
                "tok_end": ends,
            }
        elif by == "document":
            cols = {
                "doc": np.arange(len(self._docs), dtype=np.int32),
                "name": names,
                "path": paths,
                "page_start": np.asarray(
                    [d["page_numbers"][0] if d["page_numbers"] else -1 for d in self._docs],
                    dtype=np.int32,
                ),
                "page_end": np.asarray(
                    [d["page_numbers"][-1] if d["page_numbers"] else -1 for d in self._docs],
                    dtype=np.int32,
                ),
                "tok_start": starts,
                "tok_end": ends,
            }
            cols["label"] = names.copy()
        elif by == "page":
            p = self._pages
            cols = {
                "doc": p["doc"],
                "name": names[p["doc"]] if len(p) else np.zeros(0, dtype=object),
                "path": paths[p["doc"]] if len(p) else np.zeros(0, dtype=object),
                "page": p["page"],
                "width": p["width"],
                "height": p["height"],
                "tok_start": starts,
                "tok_end": ends,
            }
            cols["label"] = np.asarray(
                [f"{names[d]}#page={pg}" for d, pg in zip(p["doc"].tolist(), p["page"].tolist())],
                dtype=object,
            )
        elif by == "section":
            s = self._sections
            sec_pages = s["page"].astype(np.int64)
            end_page = np.where(nonempty, page[safe_e] if n else 0, sec_pages)
            cols = {
                "doc": s["doc"],
                "name": names[s["doc"]] if len(s) else np.zeros(0, dtype=object),
                "path": paths[s["doc"]] if len(s) else np.zeros(0, dtype=object),
                "section": s["path"],
                "title": s["title"],
                "depth": s["depth"],
                "parent": s["parent"],
                "page_start": sec_pages.astype(np.int32),
                "page_end": end_page.astype(np.int32),
                "tok_start": starts,
                "tok_end": ends,
            }
            cols["label"] = np.asarray(
                [
                    f"{names[d]}§{p or '0'} {t}".rstrip()
                    for d, p, t in zip(s["doc"].tolist(), s["path"].tolist(), s["title"].tolist())
                ],
                dtype=object,
            )
            if depth is not None:
                _, keep = self._section_ancestors(depth)
                cols = {k: v[keep] for k, v in cols.items()}
                kept_starts = starts[keep]
                kept_ends = np.r_[kept_starts[1:], n].astype(np.int64)
                cols["tok_start"] = kept_starts
                cols["tok_end"] = kept_ends
                last = np.clip(kept_ends - 1, 0, max(n - 1, 0))
                cols["page_end"] = np.where(
                    kept_ends > kept_starts, page[last] if n else 0, cols["page_start"]
                ).astype(np.int32)
        else:
            if by in ("line", "paragraph"):
                ln = self._lines
                if by == "line":
                    doc_col = ln["doc"]
                    p0 = ln["page"].astype(np.int64)
                    p1 = p0
                else:
                    para = ln["paragraph"]
                    first = (
                        np.flatnonzero(np.r_[True, para[1:] != para[:-1]])
                        if len(ln)
                        else np.zeros(0, dtype=np.int64)
                    )
                    doc_col = ln["doc"][first]
                    p0 = ln["page"][first].astype(np.int64)
                    p1 = p0
            else:
                doc_col = docs[safe_s] if n else np.zeros(0, dtype=np.int32)
                p0 = page[safe_s].astype(np.int64) if n else np.zeros(0, dtype=np.int64)
                p1 = page[safe_e].astype(np.int64) if n else np.zeros(0, dtype=np.int64)
            sec_of_tok_start = np.searchsorted(self._starts["section"], starts, side="right") - 1
            sec_path = (
                self._sections["path"][
                    np.clip(sec_of_tok_start, 0, max(len(self._sections) - 1, 0))
                ]
                if len(self._sections)
                else np.zeros(starts.size, dtype=object)
            )
            cols = {
                "doc": np.asarray(doc_col, dtype=np.int32),
                "name": names[doc_col] if len(doc_col) else np.zeros(0, dtype=object),
                "page_start": np.asarray(p0, dtype=np.int32),
                "page_end": np.asarray(p1, dtype=np.int32),
                "section": sec_path,
                "tok_start": starts,
                "tok_end": ends,
            }
            if by == "line":
                cols["role"] = (
                    np.asarray(ROLE_NAMES, dtype=object)[self._lines["role"]]
                    if len(self._lines)
                    else np.zeros(0, dtype=object)
                )
                cols["column"] = self._lines["column"]
            cols["label"] = np.asarray(
                [f"{names[d]}#{by}={i}" for i, d in enumerate(np.asarray(doc_col).tolist())],
                dtype=object,
            )
        table = Table(cols)
        self._cache[key] = table
        return table

    def segments(self, by: str = "sentence") -> Table:
        """Token ranges ``[tok_start, tok_end)`` and metadata for one segment level."""
        return self.segment_table(by)

    def ngrams(
        self,
        n: int = 2,
        by: str = "corpus",
        level: str = "norm",
        within: str | None = "sentence",
        role: Any = None,
        stopwords: Any = None,
        min_count: int | None = None,
        pages: Any = None,
        sections: Any = None,
        docs: Any = None,
    ) -> Counts:
        """Word n-gram counts. N-grams never cross ``within`` boundaries (default: sentence).

        Masked tokens (role, stopwords, pages, sections) break n-grams rather than being skipped.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        by = _norm_by(by)
        level = _norm_level(level)
        within_level = _norm_by(within) if within is not None else "document"
        q = self._query(level, role, stopwords, min_count, pages, sections, docs)
        tm = self._token_mask(level, q)
        ids = self._tok[f"{level}_id"].astype(np.int64)
        seg = self._segment_of_token(within_level)
        N = ids.size
        vocab = self._vocabs[level]
        rows_table = self.segment_table(by)
        if n > N:
            nv = NgramVocabulary(np.zeros((0, n), dtype=np.int32), vocab)
            return Counts(
                from_coo(np.zeros(0), np.zeros(0), None, (len(rows_table), 0)),
                nv,
                rows_table,
                by=by,
                level=level,
            )
        m = N - n + 1
        valid = tm[:m].copy()
        for k in range(1, n):
            valid &= tm[k : k + m]
            valid &= seg[k : k + m] == seg[:m]
        pos = np.flatnonzero(valid)
        grams = (
            np.stack([ids[pos + k] for k in range(n)], axis=1)
            if pos.size
            else np.zeros((0, n), dtype=np.int64)
        )
        V = max(len(vocab), 1)
        if V**n < 2**62:
            mult = V ** np.arange(n - 1, -1, -1, dtype=np.int64)
            key = grams @ mult
            uniq, inv = np.unique(key, return_inverse=True)
            tuples = (
                np.stack([(uniq // mult[k]) % V for k in range(n)], axis=1)
                if uniq.size
                else np.zeros((0, n), dtype=np.int64)
            )
        else:
            tuples, inv = np.unique(grams, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        nv = NgramVocabulary(tuples.astype(np.int32), vocab)
        group, n_groups = self._group_of_atom(by)
        row = group[self._atom_of_token()[pos]] if pos.size else np.zeros(0, dtype=np.int64)
        matrix = from_coo(row, inv, None, (n_groups, len(nv)))
        out = Counts(matrix, nv, rows_table, by=by, level=level)
        if min_count:
            out = out.min_count(int(min_count))
        return out

    def _char_matrix(self, level: str, n: int, boundary: str | None) -> tuple[CSR, Vocabulary]:
        key = ("charmat", level, n, boundary)
        if key not in self._cache:
            terms = self._vocabs[level].terms
            cv = Vocabulary(name=f"{level}-char{n}")
            rows: list[int] = []
            cols: list[int] = []
            add = cv.add
            for i, t in enumerate(terms):
                s = f"{boundary}{t}{boundary}" if boundary else t
                for j in range(len(s) - n + 1):
                    rows.append(i)
                    cols.append(add(s[j : j + n]))
            mat = from_coo(
                np.asarray(rows, dtype=np.int64),
                np.asarray(cols, dtype=np.int64),
                None,
                (len(terms), len(cv)),
            )
            self._cache[key] = (mat, cv)
        return self._cache[key]

    def char_ngrams(
        self,
        n: int = 3,
        by: str = "corpus",
        level: str = "norm",
        boundary: str | None = None,
        role: Any = None,
        stopwords: Any = None,
        min_count: int | None = None,
        pages: Any = None,
        sections: Any = None,
        docs: Any = None,
    ) -> Counts:
        """Character n-gram counts inside tokens (``boundary`` pads each token, e.g. ``"_"``)."""
        if n < 1:
            raise ValueError("n must be >= 1")
        level = _norm_level(level)
        words = self.counts(
            by=by,
            level=level,
            role=role,
            stopwords=stopwords,
            pages=pages,
            sections=sections,
            docs=docs,
        )
        mat, cv = self._char_matrix(level, n, boundary)
        out = Counts(matmul(words.matrix, mat), cv, words.rows, by=words.by, level=level)
        if min_count:
            out = out.min_count(int(min_count))
        return out

    def cooccurrence(
        self,
        window: int = 5,
        within: str | None = "sentence",
        directed: bool = False,
        level: str = "norm",
        role: Any = None,
        stopwords: Any = None,
        min_count: int | None = None,
        pages: Any = None,
        sections: Any = None,
        docs: Any = None,
    ) -> PairCounts:
        """Vocab-by-vocab co-occurrence counts within ``window`` tokens, inside ``within`` segments.

        Masked tokens are removed before windowing. Directed: ``C[a, b]`` counts ``a`` followed
        by ``b``. Undirected: symmetric, each position pair counted once per cell.
        """
        if window < 1:
            raise ValueError("window must be >= 1")
        level = _norm_level(level)
        within_level = _norm_by(within) if within is not None else "document"
        q = self._query(level, role, stopwords, min_count, pages, sections, docs)
        tm = self._token_mask(level, q)
        ids = self._tok[f"{level}_id"][tm].astype(np.int64)
        seg = self._segment_of_token(within_level)[tm]
        a_parts = []
        b_parts = []
        for d in range(1, window + 1):
            if ids.size <= d:
                break
            same = seg[:-d] == seg[d:]
            a_parts.append(ids[:-d][same])
            b_parts.append(ids[d:][same])
        a = np.concatenate(a_parts) if a_parts else np.zeros(0, dtype=np.int64)
        b = np.concatenate(b_parts) if b_parts else np.zeros(0, dtype=np.int64)
        V = len(self._vocabs[level])
        if directed:
            matrix = from_coo(a, b, None, (V, V))
        else:
            off = a != b
            matrix = from_coo(np.r_[a, b[off]], np.r_[b, a[off]], None, (V, V))
        out = PairCounts(matrix, self._vocabs[level], level, directed, window, within_level)
        if min_count:
            out.matrix = out.matrix.filter(out.matrix.data >= int(min_count))
        return out

    def _term_lengths(self, level: str) -> np.ndarray:
        key = ("termlen", level)
        if key not in self._cache:
            terms = self._vocabs[level].terms
            self._cache[key] = np.fromiter(
                (len(t) for t in terms), dtype=np.int64, count=len(terms)
            )
        return self._cache[key]

    def stats(
        self,
        by: str = "corpus",
        level: str = "norm",
        role: Any = None,
        stopwords: Any = None,
        pages: Any = None,
        sections: Any = None,
        docs: Any = None,
    ) -> Stats:
        """Descriptive counts per segment: tokens, types, hapax and dis legomena, word-length and
        sentence-length histograms, and vocabulary growth."""
        by = _norm_by(by)
        level = _norm_level(level)
        q = self._query(level, role, stopwords, None, pages, sections, docs)
        counts = self.counts(
            by=by,
            level=level,
            role=role,
            stopwords=stopwords,
            pages=pages,
            sections=sections,
            docs=docs,
        )
        m = counts.matrix
        nrows = m.shape[0]
        rows_nnz = m.row_ids()
        tokens = m.row_sums().astype(np.int64)
        types = np.diff(m.indptr).astype(np.int64)
        hapax = np.bincount(rows_nnz[m.data == 1], minlength=nrows).astype(np.int64)
        dis = np.bincount(rows_nnz[m.data == 2], minlength=nrows).astype(np.int64)
        tm = self._token_mask(level, q)
        ids = self._tok[f"{level}_id"][tm].astype(np.int64)
        row_tok = (
            self._segment_of_token(by)[tm] if by != "corpus" else np.zeros(ids.size, dtype=np.int64)
        )
        lens = self._term_lengths(level)[ids] if ids.size else np.zeros(0, dtype=np.int64)
        maxlen = int(lens.max()) if lens.size else 0
        wl = np.bincount(row_tok * (maxlen + 1) + lens, minlength=nrows * (maxlen + 1)).reshape(
            nrows, maxlen + 1
        )
        sent_all = self._segment_of_token("sentence")
        sent = sent_all[tm]
        n_sent = int(self._starts["sentence"].size)
        sl = np.bincount(sent, minlength=n_sent) if n_sent else np.zeros(0, dtype=np.int64)
        sent_starts = self._starts["sentence"]
        if by == "corpus":
            sent_row = np.zeros(n_sent, dtype=np.int64)
        else:
            sent_row = (
                self._segment_of_token(by)[np.minimum(sent_starts, max(self.n_tokens - 1, 0))]
                if n_sent
                else np.zeros(0, dtype=np.int64)
            )
        has = sl > 0
        maxs = int(sl.max()) if sl.size else 0
        sh = np.bincount(
            sent_row[has] * (maxs + 1) + sl[has], minlength=nrows * (maxs + 1)
        ).reshape(nrows, maxs + 1)
        order = np.argsort(row_tok, kind="stable")
        r_sorted = row_tok[order]
        i_sorted = ids[order]
        V = max(len(self._vocabs[level]), 1)
        key = r_sorted * V + i_sorted
        _, first_idx = np.unique(key, return_index=True)
        is_new = np.zeros(key.size, dtype=np.int64)
        is_new[first_idx] = 1
        csum = np.cumsum(is_new)
        bounds = np.searchsorted(r_sorted, np.arange(nrows + 1))
        base_before = np.where(bounds[:-1] > 0, csum[np.maximum(bounds[:-1] - 1, 0)], 0)
        growth_flat = (
            csum - np.repeat(base_before, np.diff(bounds))
            if key.size
            else np.zeros(0, dtype=np.int64)
        )
        return Stats(
            rows=counts.rows,
            tokens=tokens,
            types=types,
            hapax=hapax,
            dis=dis,
            word_length_hist=wl.astype(np.int64),
            sentence_length_hist=sh.astype(np.int64),
            growth_flat=growth_flat.astype(np.int64),
            growth_offsets=bounds.astype(np.int64),
            by=by,
            level=level,
        )

    def quality(self) -> Table:
        """Per-page quality flags: missing text layer, too few characters, likely scans, warnings."""
        p = self._pages
        min_chars = (
            int(self._config.get("layout", {}).get("quality_min_chars", 50))
            if isinstance(self._config.get("layout"), dict)
            else 50
        )
        nchars = p["nchars"].astype(np.int64)
        images = p["images"].astype(np.int64)
        warn_count = np.zeros(len(p), dtype=np.int64)
        warn_text = np.empty(len(p), dtype=object)
        warn_text[:] = ""
        index = {
            (int(d), int(pg)): i
            for i, (d, pg) in enumerate(zip(p["doc"].tolist(), p["page"].tolist()))
        }
        for di, d in enumerate(self._docs):
            for w in d["meta"].get("warnings", []):
                i = index.get((di, int(w.get("page", -1))))
                if i is not None:
                    warn_count[i] += 1
                    warn_text[i] = (warn_text[i] + "; " if warn_text[i] else "") + str(
                        w.get("message", "")
                    )
        names = np.asarray([d["name"] for d in self._docs], dtype=object)
        return Table(
            {
                "doc": p["doc"],
                "name": names[p["doc"]] if len(p) else np.zeros(0, dtype=object),
                "page": p["page"],
                "nchars": nchars,
                "images": images,
                "no_text": nchars == 0,
                "few_chars": (nchars > 0) & (nchars < min_chars),
                "likely_scanned": (nchars == 0) & (images > 0),
                "warnings": warn_count,
                "messages": warn_text,
            }
        )

    def doc_info(self, doc: Any = 0) -> dict[str, Any]:
        """Structure and metadata of one document: metadata, pages, outline, fonts, images,
        hyperlinks, annotations and quality flags."""
        di = self.doc_index(doc)
        d = self._docs[di]
        meta = d["meta"]
        pmask = self._pages["doc"] == di
        pages = self._pages.take(np.flatnonzero(pmask))
        fonts_used = sorted({int(f) for f in d["fonts"].tolist()})
        fonts = []
        for f in fonts_used:
            row = self._fonts.row(f)
            fonts.append(
                {
                    "name": row["name"],
                    "bold": bool(row["bold"]),
                    "italic": bool(row["italic"]),
                    "weight": int(row["weight"]),
                    "size_min": float(row["size_min"]),
                    "size_max": float(row["size_max"]),
                    "glyphs": int(row["glyphs"]),
                }
            )
        q = self.quality()
        qmask = q["doc"] == di
        page_numbers = [int(x) for x in pages["page"].tolist()]
        return {
            "name": d["name"],
            "path": d["path"],
            "digest": d["digest"],
            "metadata": dict(meta.get("metadata", {})),
            "pdf_version": meta.get("pdf_version"),
            "page_count": int(meta.get("page_count", len(page_numbers))),
            "pages": page_numbers,
            "page_sizes": [
                (float(w), float(h))
                for w, h in zip(pages["width"].tolist(), pages["height"].tolist())
            ],
            "outline": nest_outline(meta.get("outline", [])),
            "outline_flat": list(meta.get("outline", [])),
            "fonts": fonts,
            "body_font_size": meta.get("body_font_size"),
            "language": meta.get("language", "und"),
            "detected_language": meta.get("detected_language", "und"),
            "language_confidence": meta.get("language_confidence", 0.0),
            "images_per_page": dict(zip(page_numbers, [int(x) for x in pages["images"].tolist()])),
            "annotations_per_page": dict(
                zip(page_numbers, [int(x) for x in pages["annotations"].tolist()])
            ),
            "hyperlinks": [dict(lk) for lk in meta.get("links", [])],
            "quality": {
                "no_text": [
                    int(p)
                    for p, f in zip(q["page"][qmask].tolist(), q["no_text"][qmask].tolist())
                    if f
                ],
                "few_chars": [
                    int(p)
                    for p, f in zip(q["page"][qmask].tolist(), q["few_chars"][qmask].tolist())
                    if f
                ],
                "likely_scanned": [
                    int(p)
                    for p, f in zip(q["page"][qmask].tolist(), q["likely_scanned"][qmask].tolist())
                    if f
                ],
                "warnings": list(meta.get("warnings", [])),
            },
            "ocr": bool(meta.get("ocr", False)),
            "tokens": int(d["tok_end"] - d["tok_start"]),
        }

    def save(self, path: str | os.PathLike[str], zip: bool | None = None) -> str:
        """Save to a directory or a zip file (``.npz`` arrays plus JSON vocabularies and metadata).

        ``zip=None`` writes a zip when the path ends in ``.zip`` or ``.pdfreq``.
        """
        from pdfreq.persist import save_corpus

        return save_corpus(self, path, zip)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Corpus:
        """Load a corpus written by :meth:`save`."""
        from pdfreq.persist import load_corpus

        return load_corpus(path)

    def to_parquet(self, directory: str | os.PathLike[str]) -> list[str]:
        """Write tokens, vocabularies, segments and structure as Parquet files (``[arrow]`` extra)."""
        from pdfreq.persist import write_parquet

        return write_parquet(self, directory)


def _page_list(sel: Any, available: np.ndarray) -> np.ndarray:
    if isinstance(sel, (int, np.integer)):
        return np.asarray([int(sel)])
    if isinstance(sel, slice):
        top = int(available.max()) + 1 if available.size else 0
        return np.arange(top)[sel]
    if isinstance(sel, str):
        from pdfreq.sources import parse_page_spec

        return np.asarray(parse_page_spec(sel), dtype=np.int64)
    return np.asarray(list(sel), dtype=np.int64)


def _concat_table(parts: list[dict[str, Any]]) -> Table:
    if not parts:
        return Table()
    keys = list(parts[0].keys())
    cols: dict[str, Any] = {}
    for k in keys:
        vals = [p[k] for p in parts]
        if isinstance(vals[0], list):
            flat: list[Any] = []
            for v in vals:
                flat.extend(v)
            cols[k] = np.asarray(flat, dtype=object)
        else:
            cols[k] = np.concatenate(vals) if vals else np.zeros(0)
    return Table(cols)


__all__ = ["Corpus", "Tokens", "LEVELS", "SEGMENT_LEVELS"]
