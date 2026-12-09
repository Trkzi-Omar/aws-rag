import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag.evaluation import Case, Verdict, judge_answers

EXPORTER = InMemorySpanExporter()


@pytest.fixture
def spans():
    # The global provider can be set once per process: do it on first use, then reset spans.
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
        trace.set_tracer_provider(provider)
    EXPORTER.clear()
    yield lambda: {span.name: span for span in EXPORTER.get_finished_spans()}


def test_answer_traces_retrieved_chunks_and_prompt(pipeline, spans):
    pipeline.ask("Combien coûte un virement ?")

    recorded = spans()
    retrieve, generate, ask = recorded["retrieve"], recorded["generate"], recorded["ask"]
    assert retrieve.attributes["openinference.span.kind"] == "RETRIEVER"
    assert retrieve.attributes["retrieval.documents.0.document.id"] == "virements#sepa"
    assert generate.attributes["llm.model_name"] == "test/chat"
    assert "Virements &gt; SEPA" in generate.attributes["llm.input_messages.1.message.content"]
    assert ask.attributes["output.value"] == "Le virement SEPA est gratuit [1]."
    assert retrieve.parent.span_id == ask.context.span_id


def test_refusal_is_traced_without_a_model_call(pipeline, spans):
    pipeline.ask("Quel temps fera-t-il demain ?")

    assert set(spans()) == {"retrieve", "ask"}


def test_judge_verdict_is_attached_to_the_eval_case_span(pipeline, spans):
    verdict = Verdict("faithful", 1.0, "supported")
    annotated = []

    judge_answers(
        pipeline,
        [Case("Combien coûte un virement ?", "virements#sepa")],
        judge=lambda *_: verdict,
        annotate=lambda span_id, v: annotated.append((span_id, v)),
    )

    case_span = spans()["eval case"]
    assert annotated == [(trace.format_span_id(case_span.context.span_id), verdict)]
    assert spans()["ask"].parent.span_id == case_span.context.span_id
