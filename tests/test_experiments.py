from rag.evaluation import Case
from rag.experiments import NOT_APPLICABLE, answer_task, cites_sources, right_sources, to_example


def test_golden_case_becomes_a_dataset_example():
    case = Case("Frais ?", "cartes#frais", "2 %", category="factual", added_in="v2", id="q07")

    assert to_example(case) == {
        "id": "q07",
        "input": {"question": "Frais ?"},
        "output": {"chunk_id": "cartes#frais", "reference": "2 %"},
        "metadata": {"category": "factual", "added_in": "v2"},
    }


def test_task_returns_answer_source_ids_and_context(pipeline):
    output = answer_task(pipeline)({"question": "Combien coûte un virement ?"})

    assert output["answer"] == "Le virement SEPA est gratuit [1]."
    assert output["sources"] == ["virements#sepa"]
    assert output["context"].startswith('<source id="1" title="Virements &gt; SEPA">')


def test_right_sources_scores_hits_and_off_topic_refusals():
    in_scope = {"chunk_id": "a", "reference": "..."}
    off_topic = {"chunk_id": None, "reference": None}

    assert right_sources({"sources": ["b", "a"]}, in_scope) == (1.0, "hit")
    assert right_sources({"sources": ["b"]}, in_scope) == (0.0, "miss")
    assert right_sources({"sources": []}, off_topic) == (1.0, "refused")
    assert right_sources({"sources": ["b"]}, off_topic) == (0.0, "answered off-topic")
    not_in_docs = {"chunk_id": None, "reference": "Pas d'information."}
    assert right_sources({"sources": ["b"]}, not_in_docs) == NOT_APPLICABLE


def test_cites_sources_requires_known_citations():
    two_sources = ["a", "b"]

    assert cites_sources({"answer": "Gratuit [2].", "sources": two_sources}) == (1.0, "cited")
    assert cites_sources({"answer": "Gratuit.", "sources": two_sources}) == (0.0, "no citation")
    assert cites_sources({"answer": "Gratuit [3].", "sources": two_sources})[:2] == (
        0.0,
        "unknown source",
    )
    assert cites_sources({"answer": "Je ne sais pas.", "sources": []}) == NOT_APPLICABLE
