"""The numeric answer checker grades most of the eval without an LLM judge, so its
false positives and false negatives are scoring bugs. No API key needed."""

from __future__ import annotations

import pytest

from app.evaluate import number_matches, percentile, retrieval_metrics, threshold_sweep


@pytest.mark.parametrize("gold, answer", [
    ("$1577.00", "Capital expenditures were $1,577 million in FY2018 [1]."),
    ("$1577.00", "Capex was $1.577 billion."),          # same value, other unit
    ("$1577.00", "Capex was about $1.6 billion."),      # rounding inside 2%
    ("24.26", "The ratio is 24.3 [1]."),
    ("1.9%", "about 1.9% of revenue"),
    ("-0.9%", "the consumer segment shrank by 0.9%"),   # sign stated in words
    ("$8.70", "EPS of $8.70 in 2023"),
])
def test_number_matches_equivalent_answers(gold, answer):
    assert number_matches(gold, answer)


@pytest.mark.parametrize("gold, answer", [
    ("$2.00", "In FY2018 [2] revenue rose."),           # a year and a citation marker
    ("$1577.00", "Capex was $1,700 million."),
    ("1.9%", "I couldn't find that in the documents."),
])
def test_number_matches_rejects_wrong_or_missing(gold, answer):
    assert not number_matches(gold, answer)


def test_page_level_relevance():
    m = retrieval_metrics([("a.pdf", 3), ("a.pdf", 9), ("b.pdf", 1)], ["a.pdf"], [9])
    assert m["hit"] == 1.0 and m["rr"] == 0.5 and m["doc_recall"] == 1.0


def test_doc_recall_counts_each_gold_document():
    m = retrieval_metrics([("a.pdf", 1)], ["a.pdf", "b.pdf"], [])
    assert m["doc_recall"] == 0.5


def test_threshold_sweep_trades_refusals():
    rows = [{"answerable": True, "scores": [0.8]}, {"answerable": False, "scores": [0.2]}]
    by_t = {p["threshold"]: p for p in threshold_sweep(rows, steps=10)}
    assert by_t[0.5] == {"threshold": 0.5, "correct_refusals": 1.0, "false_refusals": 0.0}
    assert by_t[0.9]["false_refusals"] == 1.0


def test_percentile_nearest_rank():
    assert percentile([1, 2, 3, 4], 50) == 2 and percentile([1, 2, 3, 4], 95) == 4
    assert percentile([], 50) is None
