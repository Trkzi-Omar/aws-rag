"""Phoenix (Arize) integration: OpenTelemetry tracing and an LLM-as-judge on a local Ollama.

Everything here needs the `phoenix` extra (`uv sync --extra phoenix`) and is imported lazily,
so the core package, the tests and the Lambda never load it.
"""

import os

from rag.config import Settings
from rag.evaluation import Annotate, Judge, Verdict

PROJECT = "aws-rag"


def start_tracing() -> bool:
    """Export the pipeline's spans to the Phoenix at PHOENIX_COLLECTOR_ENDPOINT, if set."""
    if not os.environ.get("PHOENIX_COLLECTOR_ENDPOINT"):
        return False
    from phoenix.otel import register

    # Over HTTP, Phoenix needs a single port. Unbatched, each span is sent when it ends, so it
    # exists before the judge annotates it.
    register(project_name=PROJECT, protocol="http/protobuf", batch=False, verbose=False)
    return True


def ollama_judge(settings: Settings) -> Judge:
    """Phoenix's faithfulness evaluator, run by Ollama through its OpenAI-compatible API."""
    from phoenix.evals import LLM
    from phoenix.evals.metrics import FaithfulnessEvaluator

    client = {"base_url": f"{settings.ollama_url}/v1", "api_key": "ollama"}
    llm = LLM(
        provider="openai",
        model=settings.judge_model,
        sync_client_kwargs=client,
        async_client_kwargs=client,
    )
    # With reasoning on, Ollama sometimes ignores the JSON schema and replies a bare label,
    # which the evaluator cannot parse. The verdict is short: reasoning off, and 8x faster.
    evaluator = FaithfulnessEvaluator(llm=llm, temperature=0, reasoning_effort="none")

    def judge(question: str, answer: str, sources: str) -> Verdict:
        [score] = evaluator.evaluate({"input": question, "output": answer, "context": sources})
        return Verdict(score.label, score.score, score.explanation)

    return judge


def phoenix_annotator() -> Annotate:
    """Attach each verdict to its trace, so Phoenix lists the scores next to the spans."""
    from phoenix.client import Client

    spans = Client().spans

    def annotate(span_id: str, verdict: Verdict) -> None:
        spans.add_span_annotation(
            span_id=span_id,
            annotation_name="faithfulness",
            annotator_kind="LLM",
            label=verdict.label,
            score=verdict.score,
            explanation=verdict.explanation,
            sync=False,  # queued server-side until the span is ingested
        )

    return annotate
