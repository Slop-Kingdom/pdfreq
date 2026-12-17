"""Markdown tables from saved benchmark results."""

from __future__ import annotations

from typing import Any


def _f(v: Any, digits: int = 3) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_f(x) for x in r) + " |")
    return "\n".join(out)


SYNTHETIC_ROWS = [
    ("word_recall", "Words recovered (recall)"),
    ("word_precision", "Words recovered (precision)"),
    ("reading_order", "Reading order (share of words in place)"),
    ("count_exact_share", "Per-page counts exactly right (share of words)"),
    ("count_error_rate", "Per-page count error (lower is better)"),
    ("adjacent_order", "Adjacent words in order"),
    ("section_accuracy", "Section assignment"),
    ("box_mean_iou", "Word box IoU (mean)"),
    ("font_size_accuracy", "Font size"),
    ("style_accuracy", "Bold and italic"),
    ("hyphenated_words_recovered", "Hyphenated words rejoined"),
    ("ligature_words_recovered", "Ligature words recovered"),
    ("language_accuracy", "Language detected"),
]


def synthetic(r: dict[str, Any]) -> str:
    systems = list(r["systems"])
    rows = []
    for key, label in SYNTHETIC_ROWS:
        if not any(key in r["systems"][s] for s in systems):
            continue
        rows.append([label] + [r["systems"][s].get(key) for s in systems])
    p = r["systems"]["pdfreq"]
    for key, label in (
        ("sentence_boundaries", "Sentence boundaries F1"),
        ("paragraph_boundaries", "Paragraph boundaries F1"),
    ):
        rows.append([label, p[key]["f1"]] + [None] * (len(systems) - 1))
    rows.append(["Role accuracy", p["roles"]["accuracy"]] + [None] * (len(systems) - 1))
    return f"### {r['dataset']}\n\nLanguages: {', '.join(r['languages'])}\n\n" + _table(
        ["Metric"] + systems, rows
    )


def doclaynet(r: dict[str, Any]) -> str:
    parts = [f"### {r['dataset']} ({r['split']} split, {r['documents']} source documents)"]
    rows = []
    for name, s in r["systems"].items():
        rows.append([name, s["pages"], s["word_recall"], s["word_precision"], s.get("seconds")])
    parts.append(_table(["System", "Pages", "Word recall", "Word precision", "Seconds"], rows))
    p = r["systems"]["pdfreq"]
    rows = [
        [lab, v["precision"], v["recall"], v["f1"], v["support"]]
        for lab, v in p["roles"]["per_label"].items()
    ]
    parts.append(
        "Roles (tokens placed in human boxes):\n\n"
        + _table(["Role", "Precision", "Recall", "F1", "Tokens"], rows)
    )
    parts.append(
        _table(
            ["Structure", "Value"],
            [
                ["Role accuracy", p["roles"]["accuracy"]],
                ["Role macro F1", p["roles"]["macro_f1"]],
                ["Human text boxes read as one run", p["boxes_whole"]],
                ["Paragraph boundary precision", p["paragraph_boundaries"]["precision"]],
                ["Paragraph boundary recall", p["paragraph_boundaries"]["recall"]],
                ["Paragraph boundary F1", p["paragraph_boundaries"]["f1"]],
                ["Tokens outside every human box", p["tokens_outside_boxes"]],
            ],
        )
    )
    rows = []
    for cat, c in r.get("pdfreq_by_category", {}).items():
        per = c["roles"]["per_label"]
        rows.append(
            [
                cat,
                c["pages"],
                c["word_recall"],
                c["roles"]["accuracy"],
                per["heading"]["f1"],
                per["header_footer"]["f1"],
                c["boxes_whole"],
                c["paragraph_boundaries"]["f1"],
            ]
        )
    parts.append(
        "By document category:\n\n"
        + _table(
            [
                "Category",
                "Pages",
                "Word recall",
                "Roles",
                "Heading F1",
                "Furniture F1",
                "Boxes whole",
                "Paragraph F1",
            ],
            rows,
        )
    )
    return "\n\n".join(parts)


def olmocr(r: dict[str, Any]) -> str:
    cats = ["long_tiny_text", "headers_footers", "multi_column"]
    rows = []
    for name, row in r["systems"].items():
        rows.append(
            [name] + [f"{_f(row[c]['text_layer_pages'])} ({_f(row[c]['all_pages'])})" for c in cats]
        )
    first = next(iter(r["systems"].values()))
    counts = ", ".join(
        f"{c}: {first[c]['tests_on_text_layer_pages']} of {first[c]['tests']} tests" for c in cats
    )
    return (
        f"### {r['dataset']}\n\n{r['pdfs']} PDFs, {r['pdfs_with_text_layer']} with a text layer ({counts}).\n"
        "Pass rate on pages with a text layer, all pages in brackets.\n\n"
        + _table(["System", "Text present", "Headers and footers absent", "Columns in order"], rows)
    )


def docling(r: dict[str, Any]) -> str:
    s = r["summary"]
    head = _table(
        ["Agreement with docling", "Value"],
        [
            ["Block order (consecutive items read in the same order)", s["block_order_agreement"]],
            ["Word recall against docling text", s["word_recall"]],
            ["Role accuracy", s["roles"]["accuracy"]],
            ["Boxes read as one run", s["boxes_whole"]],
        ],
    )
    rows = [
        [k, v["pages"], v["word_recall"], v["block_order_agreement"], v["role_accuracy"]]
        for k, v in r["documents"].items()
    ]
    return (
        f"### {r['dataset']}\n\n"
        + head
        + "\n\n"
        + _table(["Document", "Pages", "Word recall", "Block order", "Roles"], rows)
    )


def perf(r: dict[str, Any]) -> str:
    rows = [[k, v["pages_per_second"], v["seconds"]] for k, v in r["extraction"].items()]
    parts = [
        f"### Speed ({r['documents']} documents, {r['pages']} pages, {r['cpu_count']} CPUs)",
        _table(["System", "Pages per second", "Seconds"], rows),
        _table(
            ["Worker processes", "Pages per second"],
            [[k, v["pages_per_second"]] for k, v in r["workers"].items()],
        ),
        _table(
            ["Cache", "Seconds"],
            [
                ["First load", r["cache"]["cold_seconds"]],
                ["Cached load", r["cache"]["warm_seconds"]],
                ["Speedup", r["cache"]["speedup"]],
            ],
        ),
        _table(
            ["Query on the loaded corpus", "Milliseconds"],
            [[k, v * 1000] for k, v in r["queries_seconds"].items()],
        ),
    ]
    return "\n\n".join(parts)


def markdown(results: list[dict[str, Any]]) -> str:
    sections = []
    for r in results:
        name = str(r.get("dataset", "performance"))
        if name.startswith("synthetic"):
            sections.append(synthetic(r))
        elif name.startswith("DocLayNet"):
            sections.append(doclaynet(r))
        elif name.startswith("olmOCR"):
            sections.append(olmocr(r))
        elif name.startswith("docling"):
            sections.append(docling(r))
        elif name == "performance":
            sections.append(perf(r))
    return "\n\n".join(sections) + "\n"
