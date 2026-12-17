"""Score pdfreq and baselines against the exact ground truth of synthetic documents."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from pdfreq.heuristics import Role
from pdfreq_bench.extract import Output
from pdfreq_bench.metrics import (
    Tally,
    adjacent_order,
    iou,
    multiset_overlap,
    order_counts,
    rank_match,
)
from pdfreq_bench.synthetic import ROLES, SyntheticDoc

_ROLE_NAMES = [Role(i).label for i in range(len(Role))]


def _box_match(doc: SyntheticDoc, out: Output) -> list[tuple[int, int]]:
    tok = out.tokens
    pred_page = tok["page"]
    pred_text = tok["text"]
    cx = (tok["x0"] + tok["x1"]) / 2
    cy = (tok["y0"] + tok["y1"]) / 2
    pools: dict[tuple[int, str], list[int]] = defaultdict(list)
    for j, (p, t) in enumerate(zip(pred_page.tolist(), pred_text.tolist())):
        pools[(p, t)].append(j)
    pairs = []
    prev_j = -1
    for i, t in enumerate(doc.tokens):
        pool = pools.get((t.page, t.text))
        if not pool:
            continue
        if t.box is None:
            k = int(np.argmin([abs(j - prev_j - 1) + (0 if j > prev_j else 0.5) for j in pool]))
        else:
            tx = (t.box[0] + t.box[2]) / 2
            ty = (t.box[1] + t.box[3]) / 2
            k = int(np.argmin([(cx[j] - tx) ** 2 + (cy[j] - ty) ** 2 for j in pool]))
        j = pool.pop(k)
        prev_j = j
        pairs.append((i, j))
    return pairs


def _text_metrics(doc: SyntheticDoc, out: Output, tally: Tally) -> None:
    pages = max(doc.pages, len(out.words))
    for page in range(pages):
        truth = [t.text for t in doc.tokens if t.page == page]
        body_truth = Counter(
            t.text.casefold() for t in doc.tokens if t.page == page and t.role != "header_footer"
        )
        pred = out.words[page] if page < len(out.words) else []
        m, tn, pn = multiset_overlap(truth, pred)
        tally.add("words_matched", m)
        tally.add("words_truth", tn)
        tally.add("words_pred", pn)
        n, good = order_counts(rank_match(truth, pred))
        tally.add("order_matched", n)
        tally.add("order_in_place", good)
        if out.system == "pdfreq":
            corpus = out.corpus
            counts = corpus.counts(by="page")
            row = (
                corpus.pages["page"].tolist().index(page)
                if page in corpus.pages["page"].tolist()
                else None
            )
            got = Counter(counts.to_counter(row)) if row is not None else Counter()
        else:
            got = Counter(w.casefold() for w in pred)
        keys = set(body_truth) | set(got)
        tally.add("count_keys", len(keys))
        tally.add("count_exact", sum(body_truth[k] == got[k] for k in keys))
        tally.add("count_abs_error", sum(abs(body_truth[k] - got[k]) for k in keys))
        tally.add("count_truth_total", sum(body_truth.values()))


def evaluate(doc: SyntheticDoc, out: Output) -> Tally:
    tally = Tally()
    tally.add("documents")
    tally.add("pages", doc.pages)
    _text_metrics(doc, out, tally)
    if out.system != "pdfreq":
        return tally
    tok = out.tokens
    pairs = _box_match(doc, out)
    tally.add("struct_matched", len(pairs))
    n, good = adjacent_order(pairs)
    tally.add("adjacent_pairs", n)
    tally.add("adjacent_ok", good)
    pred_role = tok["role"]
    for i, j in pairs:
        t = doc.tokens[i]
        p_role = _ROLE_NAMES[int(pred_role[j])]
        tally.confusion[(t.role, p_role)] += 1
        tally.add("section_total")
        tally.add("section_ok", t.section == tok["section"][j])
        if t.box is not None:
            box = (
                float(tok["x0"][j]),
                float(tok["y0"][j]),
                float(tok["x1"][j]),
                float(tok["y1"][j]),
            )
            v = iou(t.box, box)
            tally.add("box_total")
            tally.add("box_iou_sum", v)
            tally.add("box_iou_90", v >= 0.9)
        tally.add("size_total")
        tally.add("size_ok", abs(float(tok["size"][j]) - t.size) < 0.05)
        tally.add("style_total")
        tally.add("style_ok", bool(tok["bold"][j]) == t.bold and bool(tok["italic"][j]) == t.italic)
        if t.hyphenated:
            tally.add("hyphen_matched")
        if t.ligature:
            tally.add("ligature_matched")
    tally.add("hyphen_total", sum(t.hyphenated for t in doc.tokens))
    tally.add("ligature_total", sum(t.ligature for t in doc.tokens))
    by_truth = sorted(pairs)
    for name, truth_key, pred_key in (
        ("sentence", "sentence", "sentence"),
        ("paragraph", "paragraph", "paragraph"),
    ):
        tp = fp = fn = 0
        for (i0, j0), (i1, j1) in zip(by_truth, by_truth[1:]):
            if i1 != i0 + 1:
                continue
            t_break = getattr(doc.tokens[i1], truth_key) != getattr(doc.tokens[i0], truth_key)
            p_break = tok[pred_key][j1] != tok[pred_key][j0]
            tp += t_break and p_break
            fp += p_break and not t_break
            fn += t_break and not p_break
        tally.add(f"{name}_tp", tp)
        tally.add(f"{name}_fp", fp)
        tally.add(f"{name}_fn", fn)
    language = out.corpus.languages[0] if out.corpus is not None else "und"
    tally.add("language_total")
    tally.add("language_ok", language == doc.language)
    hf_pages = {t.page for t in doc.tokens if t.role == "header_footer"}
    tally.add("hf_pages", len(hf_pages))
    return tally


def summarize(t: Tally, system: str) -> dict[str, Any]:
    from pdfreq_bench.metrics import confusion_table

    out: dict[str, Any] = {
        "system": system,
        "documents": int(t.c["documents"]),
        "pages": int(t.c["pages"]),
        "word_recall": t.ratio("words_matched", "words_truth"),
        "word_precision": t.ratio("words_matched", "words_pred"),
        "reading_order": t.ratio("order_in_place", "order_matched"),
        "count_exact_share": t.ratio("count_exact", "count_keys"),
        "count_error_rate": t.ratio("count_abs_error", "count_truth_total"),
    }
    if system == "pdfreq":
        out.update(
            {
                "adjacent_order": t.ratio("adjacent_ok", "adjacent_pairs"),
                "roles": confusion_table(t.confusion, list(ROLES)),
                "section_accuracy": t.ratio("section_ok", "section_total"),
                "sentence_boundaries": t.f1("sentence"),
                "paragraph_boundaries": t.f1("paragraph"),
                "box_mean_iou": t.ratio("box_iou_sum", "box_total"),
                "box_iou_at_least_0_9": t.ratio("box_iou_90", "box_total"),
                "font_size_accuracy": t.ratio("size_ok", "size_total"),
                "style_accuracy": t.ratio("style_ok", "style_total"),
                "hyphenated_words_recovered": t.ratio("hyphen_matched", "hyphen_total"),
                "ligature_words_recovered": t.ratio("ligature_matched", "ligature_total"),
                "language_accuracy": t.ratio("language_ok", "language_total"),
            }
        )
    return out


def _one(doc: SyntheticDoc, baselines: bool) -> dict[str, Tally]:
    from pdfreq_bench.extract import BASELINE_NAMES, BASELINES, run_pdfreq

    out = {"pdfreq": evaluate(doc, run_pdfreq(doc.pdf))}
    if baselines:
        for fn, name in zip(BASELINES, BASELINE_NAMES):
            try:
                res = fn(doc.pdf)
            except Exception:
                res = None
            if res is not None:
                out[name] = evaluate(doc, res)
    return out


def run(
    n_docs: int = 24, seed: int = 2026, n_pages: int = 4, baselines: bool = True
) -> dict[str, Any]:
    """Generate the synthetic suite and score pdfreq (and text baselines) against its truth."""
    from pdfreq_bench import synthetic

    docs = synthetic.suite(n_docs, seed=seed, n_pages=n_pages)
    totals: dict[str, Tally] = {}
    for d in docs:
        for system, tally in _one(d, baselines).items():
            totals.setdefault(system, Tally()).merge(tally)
    return {
        "dataset": f"synthetic ({n_docs} documents x {n_pages} pages, seed {seed})",
        "languages": sorted({d.options.lang for d in docs}),
        "systems": {s: summarize(t, s) for s, t in totals.items()},
    }
