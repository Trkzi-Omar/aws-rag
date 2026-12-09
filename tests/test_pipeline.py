import pytest

from rag.index import VectorIndex
from rag.pipeline import NO_ANSWER, RagPipeline, build_prompt


class RecordingChat:
    name = "test/chat"

    def __init__(self):
        self.prompts: list[str] = []

    def generate(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return "Le virement SEPA est gratuit [1]."


@pytest.fixture
def chat() -> RecordingChat:
    return RecordingChat()


@pytest.fixture
def pipeline(chunks, embedder, chat) -> RagPipeline:
    return RagPipeline(VectorIndex.build(chunks, embedder), embedder, chat, top_k=4, min_score=0.5)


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
