"""Evaluation against a labelled question set.

Retrieval is scored without the chat model, in seconds. Generation is scored by an LLM judge
that checks each answer against the sources it was given.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from openinference.semconv.trace import OpenInferenceSpanKindValues as Kind
from openinference.semconv.trace import SpanAttributes as Attr
from opentelemetry import trace

from rag.chunking import Chunk
from rag.pipeline import Answer, RagPipeline, tracer


@dataclass(frozen=True)
class Case:
    question: str
    expected: str | None  # chunk id, or None when the question is out of scope


@dataclass(frozen=True)
class Result:
    case: Case
    retrieved: list[str]

    @property
    def rank(self) -> int | None:
        if self.case.expected in self.retrieved:
            return self.retrieved.index(self.case.expected) + 1
        return None

    @property
    def refused(self) -> bool:
        return not self.retrieved

    @property
    def passed(self) -> bool:
        if self.case.expected is None:
            return self.refused
        return self.rank is not None


def load_cases(path: Path) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case(**json.loads(line)) for line in lines if line.strip()]


def evaluate(pipeline: RagPipeline, cases: list[Case]) -> list[Result]:
    return [
        Result(case, [chunk.id for chunk, _ in pipeline.retrieve(case.question)]) for case in cases
    ]


def summarize(results: list[Result]) -> dict[str, float]:
    in_scope = [r for r in results if r.case.expected is not None]
    out_of_scope = [r for r in results if r.case.expected is None]
    return {
        "hit_rate": _mean(r.passed for r in in_scope),
        "mrr": _mean(1 / r.rank if r.rank else 0.0 for r in in_scope),
        "refusal_rate": _mean(r.passed for r in out_of_scope),
    }


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


@dataclass(frozen=True)
class Verdict:
    label: str
    score: float  # 1.0 when the answer is supported by its sources
    explanation: str


# (question, answer, sources as text) -> verdict
Judge = Callable[[str, str, str], Verdict]
# (span id of the answered question, verdict) -> None
Annotate = Callable[[str, Verdict], None]


@dataclass(frozen=True)
class Judgement:
    case: Case
    answer: Answer
    verdict: Verdict | None  # None when the pipeline refused: there is no answer to judge


def judge_answers(
    pipeline: RagPipeline, cases: list[Case], judge: Judge, annotate: Annotate | None = None
) -> list[Judgement]:
    """Answer each in-scope question and have `judge` check the answer against its sources."""
    judgements = []
    for case in cases:
        if case.expected is None:
            continue  # out of scope: refusals are already scored by the retrieval eval
        # One trace per question: the answer, then the judge's call, under one root span.
        with tracer.start_as_current_span("eval case") as span:
            span.set_attributes(
                {Attr.OPENINFERENCE_SPAN_KIND: Kind.CHAIN.value, Attr.INPUT_VALUE: case.question}
            )
            answer = pipeline.ask(case.question)
            span.set_attribute(Attr.OUTPUT_VALUE, answer.text)
            verdict = (
                judge(case.question, answer.text, format_sources(answer.sources))
                if answer.grounded
                else None
            )
        # Annotate once the span has ended and been exported.
        if verdict and annotate:
            annotate(trace.format_span_id(span.get_span_context().span_id), verdict)
        judgements.append(Judgement(case, answer, verdict))
    return judgements


def format_sources(sources: list[tuple[Chunk, float]]) -> str:
    """Number the sources as the prompt does, so the judge can follow citations like [1]."""
    return "\n\n".join(
        f"[{i}] {chunk.title}\n{chunk.text}" for i, (chunk, _) in enumerate(sources, start=1)
    )


def faithfulness_rate(judgements: list[Judgement]) -> float:
    return _mean(j.verdict.score for j in judgements if j.verdict)
