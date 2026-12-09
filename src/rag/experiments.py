"""The parts of a Phoenix experiment that need no Phoenix: dataset rows, the task, code evaluators.

An experiment runs the task on every example of a dataset version, then scores each output with
evaluators. Two kinds live here, deterministic and free; the LLM judges are in `observability`.
Evaluators receive the task `output` and the example's `expected` (its golden output), and
return (score, label) or (score, label, explanation). A case they do not apply to gets
`NOT_APPLICABLE`: a label without a score, left out of the averages.
"""

import re
from collections.abc import Callable
from typing import Any

from rag.evaluation import Case
from rag.pipeline import RagPipeline, format_sources

NOT_APPLICABLE = (None, "n/a")
CITATION = re.compile(r"\[(\d+)\]")


def to_example(case: Case) -> dict[str, Any]:
    """One golden dataset row: what goes in, what should come out, and how to slice it."""
    return {
        "id": case.id,
        "input": {"question": case.question},
        "output": {"chunk_id": case.expected, "reference": case.reference},
        "metadata": {"category": case.category, "added_in": case.added_in},
    }


def answer_task(pipeline: RagPipeline) -> Callable[[dict], dict]:
    def task(input: dict) -> dict:  # Phoenix binds task arguments by name: `input`
        answer = pipeline.ask(input["question"])
        return {
            "answer": answer.text,
            "sources": [chunk.id for chunk, _ in answer.sources],
            "context": format_sources(answer.sources),
        }

    return task


def right_sources(output: dict, expected: dict) -> tuple:
    """Retrieval: the expected chunk is among the sources, or nothing is retrieved off-topic."""
    if expected["chunk_id"] is None:
        if expected["reference"] is not None:
            return NOT_APPLICABLE  # on-topic but not in the docs: the LLM must refuse, not the gate
        refused = not output["sources"]
        return float(refused), "refused" if refused else "answered off-topic"
    hit = expected["chunk_id"] in output["sources"]
    return float(hit), "hit" if hit else "miss"


def cites_sources(output: dict, expected: dict) -> tuple:
    """Format: a grounded answer cites at least one source, and only sources it was given."""
    if not output["sources"] or expected["chunk_id"] is None:
        return NOT_APPLICABLE  # nothing to cite, or the right answer is "I don't know"
    cited = {int(n) for n in CITATION.findall(output["answer"])}
    valid = set(range(1, len(output["sources"]) + 1))
    if not cited:
        return 0.0, "no citation"
    if not cited <= valid:
        return 0.0, "unknown source", f"cites {sorted(cited - valid)}, has {len(valid)} sources"
    return 1.0, "cited"


CODE_EVALUATORS = [right_sources, cites_sources]
