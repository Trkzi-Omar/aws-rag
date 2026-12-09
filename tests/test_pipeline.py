from rag.pipeline import NO_ANSWER, build_prompt


def test_answer_is_generated_from_retrieved_sources(pipeline, chat):
    answer = pipeline.ask("Combien coûte un virement ?")

    assert answer.grounded
    assert [c.id for c, _ in answer.sources] == ["virements#sepa"]
    assert '<source id="1" title="Virements &gt; SEPA">' in chat.prompts[0]


def test_irrelevant_question_is_refused_without_calling_the_model(pipeline, chat):
    answer = pipeline.ask("Quel temps fera-t-il demain ?")

    assert answer.text == NO_ANSWER
    assert not answer.grounded
    assert chat.prompts == []


def test_prompt_numbers_sources_in_rank_order(chunks):
    prompt = build_prompt("Question ?", [(chunks[1], 0.9), (chunks[0], 0.7)])

    assert prompt.index('id="1" title="Virements') < prompt.index('id="2" title="Cartes')
    assert prompt.endswith("Question: Question ?")
