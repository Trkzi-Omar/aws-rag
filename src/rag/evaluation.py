"""Retrieval evaluation against the golden question set, without calling the chat model.

Fast and free, so it runs in CI. Generation is scored by Phoenix experiments (`rag experiment`).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from rag.pipeline import RagPipeline


@dataclass(frozen=True)
class Case:
    question: str
    expected: str | None  # chunk id, or None when the question is out of scope
    reference: str | None = None  # golden answer, for the reference-based judge
    category: str = "factual"
    added_in: str = "v1"  # golden dataset version that introduced the case
    id: str | None = None  # stable across edits, so Phoenix versions an edit as an edit

    @property
    def off_topic(self) -> bool:
        """No source and no reference: the relevance gate must refuse it before the LLM.

        A case with no source but a reference is on-topic yet absent from the docs: the gate may
        let it through, and the LLM must then say it does not know. Retrieval does not score it.
        """
        return self.expected is None and self.reference is None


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
    def passed(self) -> bool | None:
        if self.case.off_topic:
            return self.refused
        if self.case.expected is None:
            return None  # not in the docs: up to the LLM, scored by `rag experiment`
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
    out_of_scope = [r for r in results if r.case.off_topic]
    return {
        "hit_rate": _mean(r.passed for r in in_scope),
        "mrr": _mean(1 / r.rank if r.rank else 0.0 for r in in_scope),
        "refusal_rate": _mean(r.passed for r in out_of_scope),
    }


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
