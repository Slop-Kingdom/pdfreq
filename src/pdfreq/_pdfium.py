from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as raw

_IS_64BIT = ctypes.sizeof(ctypes.c_void_p) == 8

FONT_FLAG_ITALIC = 1 << 6
FONT_FLAG_FORCE_BOLD = 1 << 18
_BOLD_NAMES = ("bold", "black", "heavy", "semibold", "demibold", "extrabold", "ultrabold")
_ITALIC_NAMES = ("italic", "oblique", "slanted")


_TEX_CONTROL_MAP = np.arange(0x20, dtype=np.uint32)
_TEX_CONTROL_MAP[[0x0B, 0x0C, 0x0D, 0x0E, 0x0F]] = [0xFB00, 0xFB01, 0xFB02, 0xFB03, 0xFB04]
_TEX_CONTROL_MAP[[0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16]] = [
    0x201C,
    0x201D,
    0x201E,
    0x00AB,
    0x00BB,
    0x2013,
    0x2014,
]
_TEX_CONTROL_MAP[[0x19, 0x1A]] = [0x0131, 0x0237]
_TEX_CONTROL_MAP[[0x1B, 0x1C, 0x1D, 0x1E, 0x1F]] = [0xFB00, 0xFB01, 0xFB02, 0xFB03, 0xFB04]


def _fast_proto(name: str, restype: Any, argtypes: list[Any]) -> Any:
    fn = getattr(raw, name)
    if not _IS_64BIT:
        return None
    try:
        addr = ctypes.cast(fn, ctypes.c_void_p).value
        if not addr:
            return None
        return ctypes.CFUNCTYPE(restype, *argtypes)(addr)
    except Exception:
        return None


_GET_TEXT_OBJECT = _fast_proto(
    "FPDFText_GetTextObject", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int]
)
_GET_LOOSE_BOX = _fast_proto(
    "FPDFText_GetLooseCharBox",
    ctypes.c_int,
    [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(raw.FS_RECTF)],
)
_GET_ORIGIN = _fast_proto(
    "FPDFText_GetCharOrigin",
    ctypes.c_int,
    [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ],
)

_GET_RENDER_MODE = _fast_proto("FPDFTextObj_GetTextRenderMode", ctypes.c_int, [ctypes.c_void_p])


def _render_mode(obj: int) -> int:
    if not obj:
        return 0
    if _GET_RENDER_MODE is not None:
        return int(_GET_RENDER_MODE(ctypes.c_void_p(obj)))
    try:
        return int(
            raw.FPDFTextObj_GetTextRenderMode(
                ctypes.cast(ctypes.c_void_p(obj), raw.FPDF_PAGEOBJECT)
            )
        )
    except Exception:
        return 0


def _handle(obj: Any) -> int:
    return ctypes.cast(obj, ctypes.c_void_p).value or 0


@dataclass
class FontTable:
    names: list[str] = field(default_factory=list)
    bold: list[bool] = field(default_factory=list)
    italic: list[bool] = field(default_factory=list)
    weight: list[int] = field(default_factory=list)
    _index: dict[tuple[str, int, int], int] = field(default_factory=dict)

    def intern(self, name: str, weight: int, flags: int) -> int:
        key = (name, weight, flags)
        fid = self._index.get(key)
        if fid is not None:
            return fid
        lname = name.lower()
        is_bold = (
            weight >= 600
            or bool(flags & FONT_FLAG_FORCE_BOLD)
            or any(b in lname for b in _BOLD_NAMES)
        )
        is_italic = bool(flags & FONT_FLAG_ITALIC) or any(i in lname for i in _ITALIC_NAMES)
        fid = len(self.names)
        self._index[key] = fid
        self.names.append(name)
        self.bold.append(bool(is_bold))
        self.italic.append(bool(is_italic))
        self.weight.append(int(weight))
        return fid


@dataclass
class PageChars:
    codes: np.ndarray
    x0: np.ndarray
    y0: np.ndarray
    x1: np.ndarray
    y1: np.ndarray
    base: np.ndarray
    size: np.ndarray
    font: np.ndarray
    generated: np.ndarray
    hyphen: np.ndarray
    rotated: np.ndarray | None = None
    run: np.ndarray | None = None
    unicode_errors: int = 0
    invisible: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.codes.shape[0])


def read_page_chars_empty() -> PageChars:
    z = np.zeros(0, dtype=np.float32)
    return PageChars(
        np.zeros(0, dtype=np.uint32),
        z,
        z,
        z,
        z,
        z,
        z,
        np.zeros(0, dtype=np.int32),
        np.zeros(0, dtype=bool),
        np.zeros(0, dtype=bool),
    )


def _clean_font_name(name: str) -> str:
    if len(name) > 7 and name[6] == "+" and name[:6].isalpha() and name[:6].isupper():
        return name[7:]
    return name


def _read_codes(tp: Any, n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.uint32)
    buf = (ctypes.c_ushort * (n + 1))()
    written = raw.FPDFText_GetText(tp, 0, n, buf)
    units = np.frombuffer(buf, dtype=np.uint16, count=n + 1)[:n].astype(np.uint32)
    if written - 1 == n and not np.any((units >= 0xD800) & (units < 0xE000)):
        return units
    out = np.empty(n, dtype=np.uint32)
    for i in range(n):
        out[i] = raw.FPDFText_GetUnicode(tp, i)
    return out


def read_page_chars(textpage: pdfium.PdfTextPage, fonts: FontTable) -> PageChars:
    tp = textpage.raw
    n = raw.FPDFText_CountChars(tp)
    if n <= 0:
        return read_page_chars_empty()
    codes = _read_codes(tp, n)
    x0 = [0.0] * n
    y0 = [0.0] * n
    x1 = [0.0] * n
    y1 = [0.0] * n
    base = [0.0] * n
    objs = [0] * n
    rect = raw.FS_RECTF()
    ox = ctypes.c_double()
    oy = ctypes.c_double()
    if _GET_TEXT_OBJECT is not None and _GET_LOOSE_BOX is not None and _GET_ORIGIN is not None:
        tpv = ctypes.c_void_p(_handle(tp))
        get_obj = _GET_TEXT_OBJECT
        get_box = _GET_LOOSE_BOX
        get_origin = _GET_ORIGIN
        prect = ctypes.pointer(rect)
        pox = ctypes.pointer(ox)
        poy = ctypes.pointer(oy)
        for i in range(n):
            get_box(tpv, i, prect)
            x0[i] = rect.left
            x1[i] = rect.right
            y0[i] = rect.bottom
            y1[i] = rect.top
            get_origin(tpv, i, pox, poy)
            base[i] = oy.value
            objs[i] = get_obj(tpv, i) or 0
    else:
        for i in range(n):
            raw.FPDFText_GetLooseCharBox(tp, i, rect)
            x0[i] = rect.left
            x1[i] = rect.right
            y0[i] = rect.bottom
            y1[i] = rect.top
            raw.FPDFText_GetCharOrigin(tp, i, ox, oy)
            base[i] = oy.value
            objs[i] = _handle(raw.FPDFText_GetTextObject(tp, i))
    obj_arr = np.asarray(objs, dtype=np.uint64)
    generated = obj_arr == 0
    font = np.full(n, -1, dtype=np.int32)
    size = np.zeros(n, dtype=np.float32)
    change = np.ones(n, dtype=bool)
    change[1:] = obj_arr[1:] != obj_arr[:-1]
    starts = np.flatnonzero(change & ~generated)
    cache: dict[int, tuple[int, float, bool, bool]] = {}
    rot = np.zeros(n, dtype=bool)
    hidden = np.zeros(n, dtype=bool)
    namebuf = ctypes.create_string_buffer(256)
    flags = ctypes.c_int()
    matrix = raw.FS_MATRIX()
    unicode_errors = 0
    for i in starts.tolist():
        key = int(obj_arr[i])
        hit = cache.get(key)
        if hit is None:
            fs = raw.FPDFText_GetFontSize(tp, i)
            scale = 1.0
            turned = False
            if raw.FPDFText_GetMatrix(tp, i, matrix):
                det = abs(matrix.a * matrix.d - matrix.b * matrix.c)
                if det > 0:
                    scale = math.sqrt(det)
                    turned = (
                        abs(matrix.b) > 0.05 * scale or abs(matrix.c) > 0.05 * scale or matrix.a < 0
                    )
            weight = raw.FPDFText_GetFontWeight(tp, i)
            nlen = raw.FPDFText_GetFontInfo(tp, i, namebuf, 256, flags)
            if 0 < nlen <= 256:
                name = namebuf.raw[: nlen - 1].decode("utf-8", "replace")
            else:
                name = ""
            fid = fonts.intern(_clean_font_name(name), int(weight), int(flags.value))
            hit = (fid, float(fs * scale), turned, _render_mode(key) == 3)
            cache[key] = hit
            if raw.FPDFText_HasUnicodeMapError(tp, i):
                unicode_errors += 1
        font[i] = hit[0]
        size[i] = hit[1]
        rot[i] = hit[2]
        hidden[i] = hit[3]
    seg = np.cumsum(change) - 1
    first = np.flatnonzero(change)
    font = font[first][seg]
    size = size[first][seg]
    rot = rot[first][seg]
    hidden = hidden[first][seg]
    hyphen = codes == 2
    codes = codes.copy()
    codes[hyphen] = 0x2D
    codes[codes == 0xFFFE] = 0x2D
    ctrl = (codes < 0x20) & ~generated
    if np.any(ctrl):
        codes[ctrl] = _TEX_CONTROL_MAP[codes[ctrl]]
    return PageChars(
        codes=codes,
        x0=np.asarray(x0, dtype=np.float32),
        y0=np.asarray(y0, dtype=np.float32),
        x1=np.asarray(x1, dtype=np.float32),
        y1=np.asarray(y1, dtype=np.float32),
        base=np.asarray(base, dtype=np.float32),
        size=size,
        font=font,
        generated=generated,
        hyphen=hyphen,
        rotated=rot,
        run=seg.astype(np.int32),
        unicode_errors=unicode_errors,
        invisible=hidden,
    )


def _iter_objects(container: Any, depth: int, is_form: bool) -> Any:
    count = (
        raw.FPDFFormObj_CountObjects(container) if is_form else raw.FPDFPage_CountObjects(container)
    )
    for i in range(count):
        obj = (
            raw.FPDFFormObj_GetObject(container, i)
            if is_form
            else raw.FPDFPage_GetObject(container, i)
        )
        if not obj:
            continue
        kind = raw.FPDFPageObj_GetType(obj)
        yield kind, obj
        if kind == raw.FPDF_PAGEOBJ_FORM and depth > 0:
            yield from _iter_objects(obj, depth - 1, True)


def page_images(
    page: pdfium.PdfPage, max_depth: int = 2
) -> list[tuple[float, float, float, float]]:
    boxes = []
    left = ctypes.c_float()
    bottom = ctypes.c_float()
    right = ctypes.c_float()
    top = ctypes.c_float()
    for kind, obj in _iter_objects(page.raw, max_depth, False):
        if kind == raw.FPDF_PAGEOBJ_IMAGE and raw.FPDFPageObj_GetBounds(
            obj, left, bottom, right, top
        ):
            boxes.append(
                (float(left.value), float(bottom.value), float(right.value), float(top.value))
            )
    return boxes


def page_links(
    doc: pdfium.PdfDocument, page: pdfium.PdfPage, textpage: pdfium.PdfTextPage | None
) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    seen: set[str] = set()
    pos = ctypes.c_int(0)
    link = raw.FPDF_LINK()
    rect = raw.FS_RECTF()
    buf = ctypes.create_string_buffer(4096)
    while raw.FPDFLink_Enumerate(page.raw, pos, link):
        action = raw.FPDFLink_GetAction(link)
        if not action or raw.FPDFAction_GetType(action) != raw.PDFACTION_URI:
            continue
        n = raw.FPDFAction_GetURIPath(doc.raw, action, buf, 4096)
        if n <= 1:
            continue
        url = buf.raw[: min(n, 4096) - 1].decode("utf-8", "replace")
        bbox = None
        if raw.FPDFLink_GetAnnotRect(link, rect):
            bbox = [float(rect.left), float(rect.bottom), float(rect.right), float(rect.top)]
            bbox = [
                min(bbox[0], bbox[2]),
                min(bbox[1], bbox[3]),
                max(bbox[0], bbox[2]),
                max(bbox[1], bbox[3]),
            ]
        links.append({"url": url, "bbox": bbox, "source": "annotation"})
        seen.add(url)
    if textpage is not None:
        weblinks = raw.FPDFLink_LoadWebLinks(textpage.raw)
        if weblinks:
            try:
                left = ctypes.c_double()
                top = ctypes.c_double()
                right = ctypes.c_double()
                bottom = ctypes.c_double()
                for i in range(raw.FPDFLink_CountWebLinks(weblinks)):
                    n = raw.FPDFLink_GetURL(weblinks, i, None, 0)
                    if n <= 1:
                        continue
                    ubuf = (ctypes.c_ushort * n)()
                    raw.FPDFLink_GetURL(weblinks, i, ubuf, n)
                    url = bytes(ubuf)[: (n - 1) * 2].decode("utf-16-le", "replace")
                    if url in seen:
                        continue
                    bbox = None
                    if raw.FPDFLink_CountRects(weblinks, i) > 0 and raw.FPDFLink_GetRect(
                        weblinks, i, 0, left, top, right, bottom
                    ):
                        bbox = [
                            float(left.value),
                            float(bottom.value),
                            float(right.value),
                            float(top.value),
                        ]
                    links.append({"url": url, "bbox": bbox, "source": "text"})
                    seen.add(url)
            finally:
                raw.FPDFLink_CloseWebLinks(weblinks)
    return links


def annotation_count(page: pdfium.PdfPage) -> int:
    return int(raw.FPDFPage_GetAnnotCount(page.raw))


_META_KEYS = {
    "Title": "title",
    "Author": "author",
    "Subject": "subject",
    "Keywords": "keywords",
    "Creator": "creator",
    "Producer": "producer",
    "CreationDate": "creation_date",
    "ModDate": "mod_date",
}


def metadata(doc: pdfium.PdfDocument) -> dict[str, str]:
    out = {}
    try:
        meta = doc.get_metadata_dict(skip_empty=False)
    except TypeError:
        meta = doc.get_metadata_dict()
    except Exception:
        meta = {}
    for key, name in _META_KEYS.items():
        out[name] = str(meta.get(key, "") or "")
    return out


def outline(doc: pdfium.PdfDocument, max_depth: int = 16) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    try:
        items = list(doc.get_toc(max_depth=max_depth))
    except Exception:
        return []
    for bm in items:
        try:
            title = bm.get_title() or ""
        except Exception:
            title = ""
        page = None
        x = None
        y = None
        try:
            dest = bm.get_dest()
        except Exception:
            dest = None
        if dest is not None:
            try:
                idx = dest.get_index()
                page = int(idx) if idx is not None and idx >= 0 else None
            except Exception:
                page = None
            try:
                _mode, params = dest.get_view()
                if params and len(params) >= 2:
                    if params[0] is not None and not math.isnan(params[0]) and params[0] != 0:
                        x = float(params[0])
                    if params[1] is not None and not math.isnan(params[1]) and params[1] != 0:
                        y = float(params[1])
            except Exception:
                pass
        flat.append({"title": title.strip(), "level": int(bm.level), "page": page, "x": x, "y": y})
    return flat


def nest_outline(flat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    root: list[dict[str, Any]] = []
    stack: list[tuple[int, list[dict[str, Any]]]] = [(-1, root)]
    for item in flat:
        node = {"title": item["title"], "page": item["page"], "y": item["y"], "children": []}
        while stack and stack[-1][0] >= item["level"]:
            stack.pop()
        if not stack:
            stack = [(-1, root)]
        stack[-1][1].append(node)
        stack.append((item["level"], node["children"]))
    return root


def open_document(source: Any, password: str | None = None) -> pdfium.PdfDocument:
    return pdfium.PdfDocument(source, password=password)
