import json

import pytest

from rag.evaluation import Case, Result, load_cases, summarize


def test_load_cases_reads_jsonl_with_out_of_scope_entries(tmp_path):
    path = tmp_path / "cases.jsonl"
    rows = [
        {"question": "Frais ?", "expected": "cartes#frais"},
        {"question": "Météo ?", "expected": None},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    assert load_cases(path) == [Case("Frais ?", "cartes#frais"), Case("Météo ?", None)]


def test_summarize_reports_hit_rate_mrr_and_refusals():
    results = [
        Result(Case("q1", "a"), ["a", "b"]),  # rank 1
        Result(Case("q2", "a"), ["b", "a"]),  # rank 2
        Result(Case("q3", "a"), ["b"]),  # miss
        Result(Case("q4", None), []),  # correctly refused
        Result(Case("q5", None), ["b"]),  # answered out of scope
        Result(Case("q6", None, reference="Pas d'info."), ["b"]),  # not in docs: not scored
    ]

    metrics = summarize(results)

    assert metrics["hit_rate"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert metrics["refusal_rate"] == pytest.approx(0.5)
