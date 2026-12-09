"""Retrieval evaluation against a labelled question set, without calling the chat model."""

import json
from dataclasses import dataclass
from pathlib import Path

from rag.pipeline import RagPipeline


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
