from __future__ import annotations

import dataclasses
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pypdfium2 as pdfium

from pdfreq import _pdfium
from pdfreq.config import ExtractConfig, TokenizerConfig
from pdfreq.heuristics import LayoutConfig, LineView, Role, assign_roles
from pdfreq.language import UNDETERMINED
from pdfreq.language import detect as detect_language
from pdfreq.layout import PageLayout, layout_page
from pdfreq.lemma import resolve_lemmatizer
from pdfreq.sections import DocumentView, LineTable, build_sections
from pdfreq.sentences import abbreviations_for, custom_split, learn_abbreviations, split_page
from pdfreq.sources import resolve_pages
from pdfreq.tokenize import resolve_hyphenation, token_boxes, tokenize_text

FLAG_BOLD = 1
FLAG_ITALIC = 2

TOKEN_FIELDS = (
    "surface",
    "norm",
    "lemma",
    "page",
    "char_start",
    "char_end",
    "x0",
    "y0",
    "x1",
    "y1",
    "font_size",
    "flags",
    "font",
    "line",
)
LINE_FIELDS = (
    "page",
    "char_start",
    "char_end",
    "x0",
    "y0",
    "x1",
    "y1",
    "baseline",
    "font_size",
    "bold",
    "italic",
    "font",
    "nchars",
    "column",
    "block",
    "para",
    "band",
    "rotated",
    "role",
    "tok_start",
    "tok_end",
)
PAGE_FIELDS = (
    "number",
    "width",
    "height",
    "rotation",
    "nchars",
    "images",
    "annotations",
    "unicode_errors",
)
FONT_FIELDS = ("bold", "italic", "weight", "glyphs", "size_min", "size_max")


@dataclass
class DocData:
    """Everything extracted from one PDF, as plain numpy arrays and JSON-able values."""

    name: str
    path: str | None
    digest: str
    tokens: dict[str, np.ndarray]
    lines: dict[str, np.ndarray]
    pages: dict[str, np.ndarray]
    fonts: dict[str, np.ndarray]
    font_names: list[str]
    surface_terms: list[str]
    norm_terms: list[str]
    lemma_terms: list[str]
    page_text: list[str]
    sentence_starts: np.ndarray
    sections: dict[str, Any]
    images: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return int(self.tokens["surface"].shape[0])


def _empty_tokens() -> dict[str, np.ndarray]:
    dtypes = {
        "surface": np.int32,
        "norm": np.int32,
        "lemma": np.int32,
        "page": np.int32,
        "char_start": np.int32,
        "char_end": np.int32,
        "x0": np.float32,
        "y0": np.float32,
        "x1": np.float32,
        "y1": np.float32,
        "font_size": np.float32,
        "flags": np.uint8,
        "font": np.int32,
        "line": np.int32,
    }
    return {k: np.zeros(0, dtype=v) for k, v in dtypes.items()}


def _settle_hyphens(
    token_parts: list[dict[str, np.ndarray]],
    hyphen_alts: list[tuple[list[str], dict[int, str]]],
    vocab: dict[str, int],
    terms: list[str],
) -> None:
    if not any(alts for _, alts in hyphen_alts):
        return
    attested: Counter[str] = Counter()
    for surfaces, alts in hyphen_alts:
        for i, w in enumerate(surfaces):
            if i not in alts:
                attested[w] += 1
    for toks, (surfaces, alts) in zip(token_parts, hyphen_alts):
        if not alts:
            continue
        for i, form in resolve_hyphenation(surfaces, alts, attested).items():
            v = vocab.get(form)
            if v is None:
                v = len(terms)
                vocab[form] = v
                terms.append(form)
            toks["surface"][i] = v
            surfaces[i] = form


def _page_tokens(
    lay: PageLayout,
    pc: _pdfium.PageChars,
    tcfg: TokenizerConfig,
    fonts: _pdfium.FontTable,
    vocab: dict[str, int],
    terms: list[str],
    alternatives: dict[int, str] | None = None,
) -> tuple[dict[str, np.ndarray], list[str]]:
    starts, ends, surfaces = tokenize_text(lay.text, tcfg, alternatives)
    n = starts.size
    out = _empty_tokens()
    if n == 0:
        return out, surfaces
    ids = np.empty(n, dtype=np.int32)
    get = vocab.get
    for i, s in enumerate(surfaces):
        v = get(s)
        if v is None:
            v = len(terms)
            vocab[s] = v
            terms.append(s)
        ids[i] = v
    x0, y0, x1, y1, first = token_boxes(lay.srcmap, starts, ends, pc.x0, pc.y0, pc.x1, pc.y1)
    has = first >= 0
    fsrc = np.where(has, first, 0)
    font = np.where(has, pc.font[fsrc], -1).astype(np.int32)
    size = np.where(has, pc.size[fsrc], 0).astype(np.float32)
    bold_tab = np.asarray(fonts.bold, dtype=bool)
    ital_tab = np.asarray(fonts.italic, dtype=bool)
    fok = font >= 0
    fidx = np.where(fok, font, 0)
    flags = np.zeros(n, dtype=np.uint8)
    if bold_tab.size:
        flags |= np.where(fok & bold_tab[fidx], FLAG_BOLD, 0).astype(np.uint8)
        flags |= np.where(fok & ital_tab[fidx], FLAG_ITALIC, 0).astype(np.uint8)
    line = (np.searchsorted(lay.line_char_start, starts, side="right") - 1).astype(np.int32)
    out.update(
        surface=ids,
        char_start=starts,
        char_end=ends,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        font_size=size,
        flags=flags,
        font=font,
        line=line,
    )
    return out, surfaces


def _derive_forms(
    terms: list[str], tcfg: TokenizerConfig, language: str, explicit: bool
) -> tuple[np.ndarray, list[str], np.ndarray, list[str], str | None]:
    norm_vocab: dict[str, int] = {}
    norm_terms: list[str] = []
    norm_map = np.empty(len(terms), dtype=np.int32)
    for i, t in enumerate(terms):
        k = t.casefold() if tcfg.casefold else t
        v = norm_vocab.get(k)
        if v is None:
            v = len(norm_terms)
            norm_vocab[k] = v
            norm_terms.append(k)
        norm_map[i] = v
    lemmatizer = resolve_lemmatizer(tcfg.lemmatizer)
    if lemmatizer is None:
        return norm_map, norm_terms, norm_map.copy(), list(norm_terms), None
    if language == UNDETERMINED and not explicit and isinstance(tcfg.lemmatizer, str):
        return (
            norm_map,
            norm_terms,
            norm_map.copy(),
            list(norm_terms),
            "language could not be detected, lemmas equal norms; pass lang= to lemmatize",
        )
    lemma_vocab: dict[str, int] = {}
    lemma_terms: list[str] = []
    lemma_map = np.empty(len(terms), dtype=np.int32)
    failures = 0
    first_error: Exception | None = None
    for i, t in enumerate(terms):
        try:
            lem = lemmatizer(t, language) or t
        except Exception as exc:
            failures += 1
            first_error = first_error or exc
            lem = t
        if tcfg.lemma_casefold:
            lem = lem.casefold()
        v = lemma_vocab.get(lem)
        if v is None:
            v = len(lemma_terms)
            lemma_vocab[lem] = v
            lemma_terms.append(lem)
        lemma_map[i] = v
    if terms and failures == len(terms) and first_error is not None:
        if explicit or not isinstance(tcfg.lemmatizer, str):
            raise first_error
        return (
            norm_map,
            norm_terms,
            norm_map.copy(),
            list(norm_terms),
            f"lemmatizer does not support detected language {language!r}: {first_error}",
        )
    return norm_map, norm_terms, lemma_map, lemma_terms, None


def _concat(parts: list[dict[str, np.ndarray]], keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def extract_document(
    source: Any,
    name: str,
    path: str | None,
    digest: str,
    cfg: ExtractConfig,
    page_selection: Any = None,
) -> DocData:
    """Extract one PDF. All PDFium calls happen sequentially inside this function."""
    pdf = _pdfium.open_document(source, cfg.password)
    try:
        return _extract(pdf, name, path, digest, cfg, page_selection)
    finally:
        pdf.close()


def _extract(
    pdf: pdfium.PdfDocument,
    name: str,
    path: str | None,
    digest: str,
    cfg: ExtractConfig,
    page_selection: Any,
) -> DocData:
    lcfg: LayoutConfig = cfg.layout
    tcfg: TokenizerConfig = cfg.tokenizer
    total_pages = len(pdf)
    resolved = resolve_pages(page_selection, total_pages)
    page_numbers = list(range(total_pages)) if resolved is None else resolved
    fonts = _pdfium.FontTable()
    font_glyphs: dict[int, int] = {}
    font_smin: dict[int, float] = {}
    font_smax: dict[int, float] = {}
    vocab: dict[str, int] = {}
    surface_terms: list[str] = []
    token_parts: list[dict[str, np.ndarray]] = []
    hyphen_alts: list[tuple[list[str], dict[int, str]]] = []
    line_parts: list[dict[str, np.ndarray]] = []
    line_texts: list[str] = []
    page_text: list[str] = []
    page_rows: dict[str, list[Any]] = {k: [] for k in PAGE_FIELDS}
    image_boxes: list[list[tuple[float, float, float, float]]] = []
    links: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    sentence_parts: list[np.ndarray] = []
    tok_offset = 0
    para_offset = 0
    line_offset = 0
    pending_sentences: list[tuple[Any, ...]] = []
    for pos, pno in enumerate(page_numbers):
        page = pdf[pno]
        try:
            width, height = page.get_size()
            rotation = int(page.get_rotation())
            textpage = page.get_textpage()
            try:
                pc = _pdfium.read_page_chars(textpage, fonts)
                try:
                    links.extend(
                        {"page": pno, **lk} for lk in _pdfium.page_links(pdf, page, textpage)
                    )
                except Exception as exc:
                    warnings.append({"page": pno, "message": f"link extraction failed: {exc}"})
            finally:
                textpage.close()
            try:
                boxes = _pdfium.page_images(page, lcfg.image_max_depth)
            except Exception as exc:
                boxes = []
                warnings.append({"page": pno, "message": f"image scan failed: {exc}"})
            annots = _pdfium.annotation_count(page)
        except Exception as exc:
            warnings.append({"page": pno, "message": f"page could not be read: {exc}"})
            width, height, rotation, annots = 0.0, 0.0, 0, 0
            boxes = []
            pc = _pdfium.read_page_chars_empty()
        finally:
            page.close()
        bold_tab = np.asarray(fonts.bold, dtype=bool)
        ital_tab = np.asarray(fonts.italic, dtype=bool)
        lay = layout_page(pc, float(width), float(height), lcfg, bold_tab, ital_tab, tcfg.nfkc)
        ink_fonts = pc.font[(pc.font >= 0)]
        if ink_fonts.size:
            sizes = pc.size[pc.font >= 0]
            uniq, inv, counts = np.unique(ink_fonts, return_inverse=True, return_counts=True)
            smin = np.full(uniq.size, np.inf)
            smax = np.full(uniq.size, -np.inf)
            np.minimum.at(smin, inv, sizes)
            np.maximum.at(smax, inv, sizes)
            for f, c, a, b in zip(uniq.tolist(), counts.tolist(), smin.tolist(), smax.tolist()):
                font_glyphs[f] = font_glyphs.get(f, 0) + int(c)
                font_smin[f] = min(font_smin.get(f, np.inf), a)
                font_smax[f] = max(font_smax.get(f, -np.inf), b)
        if pc.unicode_errors:
            warnings.append(
                {"page": pno, "message": f"{pc.unicode_errors} text objects without a unicode map"}
            )
        bad = int(
            np.count_nonzero((pc.codes == 0xFFFD) | ((pc.codes >= 0xE000) & (pc.codes < 0xF900)))
        )
        if lay.n_ink and bad > 0.1 * lay.n_ink:
            warnings.append(
                {"page": pno, "message": f"{bad} replacement or private-use characters"}
            )
        page_alts: dict[int, str] = {}
        toks, surfaces = _page_tokens(lay, pc, tcfg, fonts, vocab, surface_terms, page_alts)
        hyphen_alts.append((surfaces, page_alts))
        ntok = toks["surface"].size
        toks["page"] = np.full(ntok, pno, dtype=np.int32)
        toks["line"] = toks["line"] + line_offset
        tok_line_local = toks["line"] - line_offset
        tstart = np.searchsorted(tok_line_local, np.arange(lay.n_lines), side="left").astype(
            np.int64
        )
        tend = np.searchsorted(tok_line_local, np.arange(lay.n_lines), side="right").astype(
            np.int64
        )
        line_parts.append(
            {
                "page": np.full(lay.n_lines, pos, dtype=np.int32),
                "char_start": lay.line_char_start,
                "char_end": lay.line_char_end,
                "x0": lay.line_x0,
                "y0": lay.line_y0,
                "x1": lay.line_x1,
                "y1": lay.line_y1,
                "baseline": lay.line_base,
                "font_size": lay.line_size,
                "bold": lay.line_bold,
                "italic": lay.line_italic,
                "font": lay.line_font,
                "nchars": lay.line_nchars,
                "column": lay.line_column,
                "block": lay.line_block,
                "para": (lay.line_para + para_offset).astype(np.int32),
                "band": lay.line_band,
                "rotated": lay.line_rotated,
                "tok_start": tstart + tok_offset,
                "tok_end": tend + tok_offset,
            }
        )
        line_texts.extend(
            lay.text[s:e] for s, e in zip(lay.line_char_start.tolist(), lay.line_char_end.tolist())
        )
        if ntok:
            para_ids = lay.line_para
            pstart = np.searchsorted(para_ids, np.arange(lay.n_paragraphs), side="left")
            pend = np.searchsorted(para_ids, np.arange(lay.n_paragraphs), side="right")
            pending_sentences.append(
                (
                    lay.text,
                    toks["char_start"],
                    toks["char_end"],
                    surfaces,
                    lay.line_char_start[np.minimum(pstart, lay.n_lines - 1)],
                    lay.line_char_end[np.maximum(pend - 1, 0)],
                    tok_offset,
                )
            )
        token_parts.append(toks)
        page_text.append(lay.text)
        image_boxes.append(boxes)
        page_rows["number"].append(pno)
        page_rows["width"].append(width)
        page_rows["height"].append(height)
        page_rows["rotation"].append(rotation)
        page_rows["nchars"].append(lay.n_ink)
        page_rows["images"].append(len(boxes))
        page_rows["annotations"].append(annots)
        page_rows["unicode_errors"].append(pc.unicode_errors)
        tok_offset += ntok
        para_offset += lay.n_paragraphs
        line_offset += lay.n_lines
    _settle_hyphens(token_parts, hyphen_alts, vocab, surface_terms)
    tokens = _concat(token_parts, TOKEN_FIELDS) if token_parts else _empty_tokens()
    if line_parts:
        line_keys = tuple(line_parts[0].keys())
        lines = _concat(line_parts, line_keys)
    else:
        lines = _empty_lines()
    pages = {
        "number": np.asarray(page_rows["number"], dtype=np.int32),
        "width": np.asarray(page_rows["width"], dtype=np.float32),
        "height": np.asarray(page_rows["height"], dtype=np.float32),
        "rotation": np.asarray(page_rows["rotation"], dtype=np.int16),
        "nchars": np.asarray(page_rows["nchars"], dtype=np.int32),
        "images": np.asarray(page_rows["images"], dtype=np.int32),
        "annotations": np.asarray(page_rows["annotations"], dtype=np.int32),
        "unicode_errors": np.asarray(page_rows["unicode_errors"], dtype=np.int32),
    }
    outline_flat = _pdfium.outline(pdf)
    meta = _pdfium.metadata(pdf)
    nlines = lines["page"].shape[0]
    line_view = LineView(
        page=lines["page"],
        text=line_texts,
        size=lines["font_size"],
        bold=lines["bold"],
        nchars=lines["nchars"],
        x0=lines["x0"],
        y0=lines["y0"],
        x1=lines["x1"],
        y1=lines["y1"],
        band=lines["band"],
        para=lines["para"],
        rotated=lines["rotated"],
    )
    role, body_size = assign_roles(
        line_view,
        pages["height"],
        len(page_numbers),
        image_boxes,
        [o["title"] for o in outline_flat],
        lcfg,
    )
    lines["role"] = role
    ntok = tokens["surface"].shape[0]
    surface_counts = (
        np.bincount(tokens["surface"], minlength=len(surface_terms))
        if ntok
        else np.zeros(0, dtype=np.int64)
    )
    folded: Counter[str] = Counter()
    for term, c in zip(surface_terms, surface_counts.tolist()):
        folded[term.casefold()] += int(c)
    detected, confidence = detect_language(folded)
    language = detected if tcfg.lang in (None, "", "auto") else str(tcfg.lang)
    learned = learn_abbreviations(page_text, folded)
    abbreviations = abbreviations_for(tcfg.extra_abbreviations, learned)
    for text, cstart, cend, surfaces, pcs, pce, offset in pending_sentences:
        if tcfg.sentence_splitter is not None:
            local = custom_split(tcfg.sentence_splitter, text, pcs, pce, cstart, language)
        else:
            local = split_page(text, cstart, cend, surfaces, language, abbreviations)
        sentence_parts.append(local + offset)
    tok_role = role[tokens["line"]] if ntok else np.zeros(0, dtype=np.uint8)
    para_of_tok = lines["para"][tokens["line"]] if ntok else np.zeros(0, dtype=np.int32)
    breaks = []
    if ntok:
        breaks.append(np.asarray([0], dtype=np.int64))
        breaks.append(np.flatnonzero(para_of_tok[1:] != para_of_tok[:-1]) + 1)
        breaks.append(np.flatnonzero(tok_role[1:] != tok_role[:-1]) + 1)
        breaks.extend(sentence_parts)
    sentence_starts = (
        np.unique(np.concatenate(breaks)).astype(np.int64)
        if breaks
        else np.zeros(0, dtype=np.int64)
    )
    sentence_starts = sentence_starts[sentence_starts < max(ntok, 1)] if ntok else sentence_starts
    norm_map, norm_terms, lemma_map, lemma_terms, lemma_note = _derive_forms(
        surface_terms, tcfg, language, explicit=tcfg.lang not in (None, "", "auto")
    )
    if lemma_note:
        warnings.append({"page": -1, "message": lemma_note})
    if ntok:
        tokens["norm"] = norm_map[tokens["surface"]]
        tokens["lemma"] = lemma_map[tokens["surface"]]
    table = LineTable(
        page=lines["page"],
        text=line_texts,
        x0=lines["x0"],
        y1=lines["y1"],
        size=lines["font_size"],
        bold=lines["bold"],
        role=role,
        para=lines["para"],
        tok_start=lines["tok_start"],
    )

    def view() -> DocumentView:
        return DocumentView(
            name=name,
            page_numbers=list(page_numbers),
            outline=outline_flat,
            lines=[
                {
                    "page": page_numbers[int(lines["page"][i])],
                    "text": line_texts[i],
                    "x0": float(lines["x0"][i]),
                    "y0": float(lines["y0"][i]),
                    "x1": float(lines["x1"][i]),
                    "y1": float(lines["y1"][i]),
                    "font_size": float(lines["font_size"][i]),
                    "bold": bool(lines["bold"][i] >= 0.5),
                    "role": Role(int(role[i])).label,
                }
                for i in range(nlines)
            ],
        )

    sections = build_sections(cfg.sections, outline_flat, table, page_numbers, body_size, view)
    font_ids = range(len(fonts.names))
    fonts_out = {
        "bold": np.asarray(fonts.bold, dtype=bool),
        "italic": np.asarray(fonts.italic, dtype=bool),
        "weight": np.asarray(fonts.weight, dtype=np.int32),
        "glyphs": np.asarray([font_glyphs.get(i, 0) for i in font_ids], dtype=np.int64),
        "size_min": np.asarray([font_smin.get(i, np.nan) for i in font_ids], dtype=np.float32),
        "size_max": np.asarray([font_smax.get(i, np.nan) for i in font_ids], dtype=np.float32),
    }
    img_page = []
    img_box = []
    for pno, boxes in zip(page_numbers, image_boxes):
        for b in boxes:
            img_page.append(pno)
            img_box.append(b)
    images = {
        "page": np.asarray(img_page, dtype=np.int32),
        "box": np.asarray(img_box, dtype=np.float32).reshape(-1, 4),
    }
    try:
        version = pdf.get_version()
    except Exception:
        version = None
    meta_out = {
        "metadata": meta,
        "outline": outline_flat,
        "links": links,
        "warnings": warnings,
        "page_count": total_pages,
        "pdf_version": version,
        "body_font_size": body_size,
        "language": language,
        "detected_language": detected,
        "language_confidence": confidence,
        "ocr": False,
    }
    return DocData(
        name=name,
        path=path,
        digest=digest,
        tokens=tokens,
        lines=lines,
        pages=pages,
        fonts=fonts_out,
        font_names=list(fonts.names),
        surface_terms=surface_terms,
        norm_terms=norm_terms,
        lemma_terms=lemma_terms,
        page_text=page_text,
        sentence_starts=sentence_starts,
        sections=sections,
        images=images,
        meta=meta_out,
    )


def _empty_lines() -> dict[str, np.ndarray]:
    f = np.float32
    i = np.int32
    dtypes = {
        "page": i,
        "char_start": i,
        "char_end": i,
        "x0": f,
        "y0": f,
        "x1": f,
        "y1": f,
        "baseline": f,
        "font_size": f,
        "bold": f,
        "italic": f,
        "font": i,
        "nchars": i,
        "column": np.int16,
        "block": i,
        "para": i,
        "band": np.int8,
        "rotated": f,
        "tok_start": np.int64,
        "tok_end": np.int64,
    }
    return {k: np.zeros(0, dtype=v) for k, v in dtypes.items()}


def docdata_arrays(doc: DocData) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for group in ("tokens", "lines", "pages", "fonts", "images"):
        for k, v in getattr(doc, group).items():
            out[f"{group}/{k}"] = v
    out["sentence_starts"] = doc.sentence_starts
    for k in ("depth", "level", "parent", "page", "start", "line"):
        out[f"sections/{k}"] = np.asarray(doc.sections[k])
    return out


def docdata_json(doc: DocData) -> dict[str, Any]:
    return {
        "name": doc.name,
        "path": doc.path,
        "digest": doc.digest,
        "font_names": doc.font_names,
        "surface_terms": doc.surface_terms,
        "norm_terms": doc.norm_terms,
        "lemma_terms": doc.lemma_terms,
        "page_text": doc.page_text,
        "sections": {"title": doc.sections["title"], "path": doc.sections["path"]},
        "meta": doc.meta,
    }


def docdata_from(arrays: dict[str, np.ndarray], js: dict[str, Any]) -> DocData:
    groups: dict[str, dict[str, np.ndarray]] = {
        g: {} for g in ("tokens", "lines", "pages", "fonts", "images", "sections")
    }
    sentence_starts = np.zeros(0, dtype=np.int64)
    for key, value in arrays.items():
        if key == "sentence_starts":
            sentence_starts = value
            continue
        g, k = key.split("/", 1)
        groups[g][k] = value
    sections: dict[str, Any] = dict(groups["sections"])
    sections["title"] = list(js["sections"]["title"])
    sections["path"] = list(js["sections"]["path"])
    return DocData(
        name=js["name"],
        path=js["path"],
        digest=js["digest"],
        tokens=groups["tokens"],
        lines=groups["lines"],
        pages=groups["pages"],
        fonts=groups["fonts"],
        font_names=list(js["font_names"]),
        surface_terms=list(js["surface_terms"]),
        norm_terms=list(js["norm_terms"]),
        lemma_terms=list(js["lemma_terms"]),
        page_text=list(js["page_text"]),
        sentence_starts=sentence_starts,
        sections=sections,
        images=groups["images"],
        meta=dict(js["meta"]),
    )


def replace_meta(doc: DocData, **kwargs: Any) -> DocData:
    meta = dict(doc.meta)
    meta.update(kwargs)
    return dataclasses.replace(doc, meta=meta)
