import json

import pytest

from rag.evaluation import (
    Case,
    Judgement,
    Result,
    Verdict,
    faithfulness_rate,
    judge_answers,
    load_cases,
    summarize,
)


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
    ]

    metrics = summarize(results)

    assert metrics["hit_rate"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert metrics["refusal_rate"] == pytest.approx(0.5)


def test_judge_answers_skips_out_of_scope_and_refused_questions(pipeline):
    cases = [
        Case("Combien coûte un virement ?", "virements#sepa"),
        Case("Quel temps fera-t-il demain ?", "meteo#demain"),  # in scope, but refused
        Case("Qui a gagné le match ?", None),  # out of scope: not judged
    ]
    calls = []

    def judge(question, answer, sources):
        calls.append((question, answer, sources))
        return Verdict("faithful", 1.0, "supported")

    judgements = judge_answers(pipeline, cases, judge)

    assert [j.case for j in judgements] == cases[:2]
    assert judgements[1].verdict is None
    assert calls == [
        (
            "Combien coûte un virement ?",
            "Le virement SEPA est gratuit [1].",
            '<source id="1" title="Virements &gt; SEPA">\nLe virement SEPA.\n</source>',
        ),
    ]


def test_faithfulness_rate_ignores_refusals(pipeline):
    answer = pipeline.ask("Combien coûte un virement ?")
    judgements = [
        Judgement(Case("q1", "a"), answer, Verdict("faithful", 1.0, "")),
        Judgement(Case("q2", "a"), answer, Verdict("unfaithful", 0.0, "")),
        Judgement(Case("q3", "a"), answer, None),
    ]

    assert faithfulness_rate(judgements) == 0.5
