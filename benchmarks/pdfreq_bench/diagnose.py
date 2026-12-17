"""Find and list the individual mistakes behind synthetic benchmark scores."""

from __future__ import annotations

from collections import Counter
from typing import Any

from pdfreq_bench import eval_synthetic
from pdfreq_bench.extract import run_pdfreq
from pdfreq_bench.synthetic import SyntheticDoc


def mistakes(docs: list[SyntheticDoc], limit: int = 10) -> dict[str, Any]:
    kinds: dict[str, Counter[Any]] = {
        k: Counter()
        for k in (
            "order",
            "sentence_missed",
            "sentence_extra",
            "paragraph_missed",
            "paragraph_extra",
            "section",
            "role",
            "box",
        )
    }
    for d in docs:
        out = run_pdfreq(d.pdf)
        tok = out.tokens
        pairs = sorted(eval_synthetic._box_match(d, out))
        for (i0, j0), (i1, j1) in zip(pairs, pairs[1:]):
            if i1 != i0 + 1:
                continue
            a, b = d.tokens[i0], d.tokens[i1]
            where = (
                "page"
                if a.page != b.page
                else ("column" if a.column != b.column else "same column")
            )
            if j1 != j0 + 1:
                kinds["order"][(d.name, a.page, a.role, b.role, where)] += 1
            for name in ("sentence", "paragraph"):
                t_break = getattr(b, name) != getattr(a, name)
                p_break = tok[name][j1] != tok[name][j0]
                if t_break and not p_break:
                    kinds[f"{name}_missed"][(where, a.role, b.role, a.text, b.text)] += 1
                elif p_break and not t_break:
                    kinds[f"{name}_extra"][(where, a.role, b.role, d.options.draw_mode)] += 1
        for i, j in pairs:
            t = d.tokens[i]
            if t.section != tok["section"][j]:
                kinds["section"][(d.name, t.section, tok["section"][j], t.role)] += 1
            if t.box is not None:
                from pdfreq_bench.metrics import iou

                v = iou(t.box, (tok["x0"][j], tok["y0"][j], tok["x1"][j], tok["y1"][j]))
                if v < 0.9:
                    kinds["box"][(t.italic, t.ligature, t.role, d.options.family, round(v, 1))] += 1
    return {k: v.most_common(limit) for k, v in kinds.items()}
