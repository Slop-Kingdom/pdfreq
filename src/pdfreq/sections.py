from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pdfreq.heuristics import Role, heading_tiers, title_key


@dataclass
class DocumentView:
    """Read-only view handed to a user-supplied sections callable."""

    name: str
    page_numbers: list[int]
    outline: list[dict[str, Any]]
    lines: list[dict[str, Any]]


@dataclass
class LineTable:
    page: np.ndarray
    text: list[str]
    x0: np.ndarray
    y1: np.ndarray
    size: np.ndarray
    bold: np.ndarray
    role: np.ndarray
    para: np.ndarray
    tok_start: np.ndarray


def _line_for(
    lines: LineTable, page: int, title: str, y: float | None, x: float | None
) -> int | None:
    on_page = np.flatnonzero(lines.page == page)
    if on_page.size == 0:
        return None
    key = title_key(title) if title else ""
    if key:
        exact: list[int] = []
        partial: list[int] = []
        for li in on_page.tolist():
            if lines.role[li] != Role.HEADING:
                continue
            lk = title_key(lines.text[li])
            if not lk:
                continue
            if lk == key:
                exact.append(li)
            elif key.startswith(lk) or lk.startswith(key):
                partial.append(li)
        for found in (exact, partial):
            if found:
                if y is None:
                    return int(found[0])
                return int(min(found, key=lambda li: abs(float(lines.y1[li]) - y)))
    if y is not None:
        for li in on_page.tolist():
            if lines.role[li] == Role.HEADER_FOOTER:
                continue
            if float(lines.y1[li]) <= y + 2.0 and (x is None or float(lines.x0[li]) >= x - 2.0):
                return int(li)
        for li in on_page.tolist():
            if lines.role[li] != Role.HEADER_FOOTER and float(lines.y1[li]) <= y + 2.0:
                return int(li)
    for li in on_page.tolist():
        if lines.role[li] != Role.HEADER_FOOTER:
            return int(li)
    return int(on_page[0])


def _from_outline(
    outline: list[dict[str, Any]], lines: LineTable, pages: dict[int, int]
) -> list[dict[str, Any]]:
    out = []
    for item in outline:
        page = item.get("page")
        if page is None or page not in pages:
            continue
        li = _line_for(lines, pages[page], item.get("title", ""), item.get("y"), item.get("x"))
        if li is None:
            continue
        out.append(
            {
                "title": item.get("title", ""),
                "depth": int(item.get("level", 0)) + 1,
                "line": li,
            }
        )
    return out


def _from_headings(lines: LineTable, body_size: float) -> list[dict[str, Any]]:
    heads = np.flatnonzero(lines.role == Role.HEADING)
    if heads.size == 0:
        return []
    groups: list[list[int]] = []
    for li in heads.tolist():
        if groups and groups[-1][-1] == li - 1 and lines.para[li] == lines.para[li - 1]:
            groups[-1].append(li)
        else:
            groups.append([li])
    sizes = np.asarray([float(np.max(lines.size[g])) for g in groups], dtype=np.float64)
    bold = np.asarray([float(np.mean(lines.bold[g])) >= 0.5 for g in groups])
    depth = heading_tiers(sizes, bold, body_size)
    out = []
    for g, d in zip(groups, depth.tolist()):
        title = " ".join(lines.text[li].strip() for li in g).strip()
        out.append({"title": title, "depth": int(d), "line": g[0]})
    return out


def _from_explicit(
    entries: Sequence[Any], lines: LineTable, pages: dict[int, int]
) -> list[dict[str, Any]]:
    out = []
    for entry in entries:
        if isinstance(entry, dict):
            title = str(entry.get("title", ""))
            page = int(entry["page"])
            y = entry.get("y")
            depth = int(entry.get("depth", 1))
        else:
            seq = list(entry)
            title = str(seq[0])
            page = int(seq[1])
            y = seq[2] if len(seq) > 2 else None
            depth = int(seq[3]) if len(seq) > 3 else 1
        if page not in pages:
            continue
        li = _line_for(
            lines,
            pages[page],
            "" if y is not None else title,
            None if y is None else float(y),
            None,
        )
        if li is None:
            continue
        out.append({"title": title, "depth": max(depth, 1), "line": li})
    return out


def build_sections(
    spec: Any,
    outline: list[dict[str, Any]],
    lines: LineTable,
    page_numbers: list[int],
    body_size: float,
    view_factory: Callable[[], DocumentView],
) -> dict[str, Any]:
    pages = {p: i for i, p in enumerate(page_numbers)}
    if spec is None or spec == "none":
        raw: list[dict[str, Any]] = []
    elif spec == "auto":
        raw = _from_outline(outline, lines, pages) if outline else []
        if not raw:
            raw = _from_headings(lines, body_size)
    elif spec == "outline":
        raw = _from_outline(outline, lines, pages)
    elif spec == "headings":
        raw = _from_headings(lines, body_size)
    elif callable(spec):
        raw = _from_explicit(list(spec(view_factory())), lines, pages)
    elif isinstance(spec, (list, tuple)):
        raw = _from_explicit(spec, lines, pages)
    else:
        raise ValueError(f"unknown sections spec {spec!r}")
    raw.sort(key=lambda r: (int(lines.tok_start[r["line"]]), r["line"]))
    n = len(raw)
    title = [r["title"] for r in raw]
    depth = np.asarray([r["depth"] for r in raw], dtype=np.int32)
    start = np.asarray([int(lines.tok_start[r["line"]]) for r in raw], dtype=np.int64)
    page = np.asarray([page_numbers[int(lines.page[r["line"]])] for r in raw], dtype=np.int32)
    line = np.asarray([r["line"] for r in raw], dtype=np.int64)
    parent = np.full(n, -1, dtype=np.int64)
    path: list[str] = []
    stack: list[int] = []
    counters: dict[int, int] = {}
    for i in range(n):
        while stack and depth[stack[-1]] >= depth[i]:
            stack.pop()
        par = stack[-1] if stack else -1
        parent[i] = par
        counters[par] = counters.get(par, 0) + 1
        prefix = path[par] + "." if par >= 0 else ""
        path.append(f"{prefix}{counters[par]}")
        stack.append(i)
    depth_actual = np.asarray([p.count(".") + 1 for p in path], dtype=np.int32)
    return {
        "title": title,
        "depth": depth_actual,
        "level": depth,
        "parent": parent,
        "path": path,
        "page": page,
        "start": start,
        "line": line,
    }
