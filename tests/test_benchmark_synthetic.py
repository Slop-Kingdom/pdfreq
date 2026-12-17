from __future__ import annotations

import pytest

from pdfreq_bench import eval_synthetic

FLOORS = {
    "word_recall": 0.999,
    "word_precision": 0.999,
    "reading_order": 0.99,
    "count_exact_share": 0.99,
    "adjacent_order": 0.99,
    "section_accuracy": 0.98,
    "box_mean_iou": 0.95,
    "font_size_accuracy": 0.99,
    "style_accuracy": 0.99,
    "hyphenated_words_recovered": 0.95,
    "ligature_words_recovered": 0.99,
    "language_accuracy": 1.0,
}


@pytest.fixture(scope="module")
def scores():
    return eval_synthetic.run(n_docs=8, seed=11, n_pages=3, baselines=False)["systems"]["pdfreq"]


@pytest.mark.parametrize("metric", sorted(FLOORS))
def test_synthetic_floor(scores, metric):
    value = scores[metric]
    assert value is not None and value >= FLOORS[metric], f"{metric} = {value}"


def test_synthetic_segments(scores):
    assert scores["sentence_boundaries"]["f1"] >= 0.98
    assert scores["paragraph_boundaries"]["f1"] >= 0.97
    assert scores["roles"]["accuracy"] >= 0.99
