"""Phoenix (Arize): tracing, a versioned golden dataset, a versioned prompt, and experiments.

Everything here needs the `phoenix` extra (`uv sync --extra phoenix`) and imports it lazily,
so the core package, the tests and the Lambda never load it.

- Golden dataset: `eval/questions.jsonl` is synced to the `rag-golden` dataset. Each sync that
  adds, edits or removes questions is a new version; older versions stay runnable.
- Prompt: the code's system prompt is the source of truth; each change pushed becomes a new
  version of the `rag-system-prompt` prompt, so every experiment records the prompt it ran.
- Experiment: one prompt on one dataset version, scored by code evaluators and LLM judges.
"""

import base64
import os
from typing import Any

from rag.config import Settings
from rag.evaluation import Case
from rag.experiments import CODE_EVALUATORS, NOT_APPLICABLE, answer_task, to_example
from rag.pipeline import RagPipeline

PROJECT = "aws-rag"
DATASET = "rag-golden"
PROMPT = "rag-system-prompt"

MATCHES_REFERENCE = """You compare a bank assistant's answer with a reference answer \
written by an expert.

<question>
{{input}}
</question>

<reference>
{{reference}}
</reference>

<answer>
{{output}}
</answer>

The answer is 'correct' if it gives the key facts of the reference (amounts, rates, delays, \
conditions, steps) without contradicting it. Extra details are fine when they do not contradict \
the reference, and the answer may be in another language. It is 'incorrect' if a key fact is \
missing or wrong, or if it says it has no information although the reference has an answer.

Respond with a single word: correct or incorrect."""


def start_tracing() -> bool:
    """Export the pipeline's spans to the Phoenix at PHOENIX_COLLECTOR_ENDPOINT, if set."""
    if not os.environ.get("PHOENIX_COLLECTOR_ENDPOINT"):
        return False
    from phoenix.otel import register

    register(project_name=PROJECT, protocol="http/protobuf", verbose=False)
    return True


def client():
    from phoenix.client import Client

    return Client()


def push_dataset(phoenix, cases: list[Case]):
    """Sync the golden file to Phoenix and return the dataset at its latest version.

    Examples carry stable ids, so the upload is an upsert: added, edited and removed questions
    make one new version, and an unchanged file makes none.
    """
    phoenix.datasets.create_dataset(
        name=DATASET,
        examples=[to_example(c) for c in cases],
        dataset_description="Golden questions for the bank assistant (eval/questions.jsonl)",
    )
    # Re-read: on an unchanged upload the response can name an older version.
    return phoenix.datasets.get_dataset(dataset=DATASET)


def push_prompt(phoenix, system_prompt: str, model: str):
    """Version the system prompt: a new Phoenix version only when the text changed."""
    from phoenix.client.types.prompts import PromptVersion

    try:
        latest = phoenix.prompts.get(prompt_identifier=PROMPT)
        if prompt_text(latest) == system_prompt:
            return latest
    except Exception:  # no prompt yet
        pass
    version = PromptVersion(
        [{"role": "system", "content": system_prompt}],
        model_name=model,
        model_provider="OLLAMA",
        template_format="NONE",  # the sources and question go in the user turn, not here
    )
    return phoenix.prompts.create(name=PROMPT, version=version)


def get_prompt(phoenix, version_id: str):
    return phoenix.prompts.get(prompt_version_id=version_id)


def version_number(global_id: str) -> int:
    """Phoenix ids are base64 of "PromptVersion:<n>"; with a single prompt, n is its version."""
    return int(base64.b64decode(global_id).decode().rsplit(":", 1)[1])


def prompt_text(version) -> str:
    return version.format().messages[0]["content"]


def llm_evaluators(settings: Settings) -> list:
    """Two LLM-as-judge evaluators on a local Ollama model, through its OpenAI-compatible API.

    - faithfulness, reference-free: is every claim supported by the retrieved sources?
      Catches hallucination, but a faithful answer can still miss the point.
    - matches_reference, reference-based: does the answer give the golden answer's key facts?
      Catches wrong or incomplete answers, but needs a human-written reference per question.
    """
    from phoenix.evals import LLM, ClassificationEvaluator
    from phoenix.evals.metrics import FaithfulnessEvaluator

    endpoint = {"base_url": f"{settings.ollama_url}/v1", "api_key": "ollama"}
    llm = LLM(
        provider="openai",
        model=settings.judge_model,
        sync_client_kwargs=endpoint,
        async_client_kwargs=endpoint,
    )
    # With reasoning on, Ollama sometimes ignores the JSON schema and replies a bare label,
    # which the evaluator cannot parse. The verdict is short: reasoning off, and 8x faster.
    params: dict[str, Any] = {"temperature": 0, "reasoning_effort": "none"}
    faithfulness_judge = FaithfulnessEvaluator(llm=llm, **params)
    reference_judge = ClassificationEvaluator(
        name="matches_reference",
        llm=llm,
        prompt_template=MATCHES_REFERENCE,
        choices={"correct": 1.0, "incorrect": 0.0},
        **params,
    )

    def faithfulness(input: dict, output: dict) -> tuple:
        if not output["sources"]:
            return NOT_APPLICABLE  # a refusal makes no claim to check
        return _verdict(
            faithfulness_judge,
            input=input["question"],
            output=output["answer"],
            context=output["context"],
        )

    def matches_reference(input: dict, output: dict, expected: dict) -> tuple:
        if expected["reference"] is None:
            return NOT_APPLICABLE  # out of scope: refusal is scored by right_sources
        return _verdict(
            reference_judge,
            input=input["question"],
            output=output["answer"],
            reference=expected["reference"],
        )

    return [faithfulness, matches_reference]


def _verdict(judge, **eval_input: str) -> tuple:
    [score] = judge.evaluate(eval_input)
    return score.score, score.label, score.explanation


def run_experiment(phoenix, pipeline: RagPipeline, dataset, prompt, settings: Settings):
    # Versions are numbered by position, oldest first, so names read "prompt v2 x golden v3".
    golden = len(phoenix.datasets.get_dataset_versions(dataset=DATASET))
    name = f"prompt v{version_number(prompt.id)} x golden v{golden} ({dataset.example_count} q)"
    return phoenix.experiments.run_experiment(
        dataset=dataset,
        task=answer_task(pipeline),
        evaluators=CODE_EVALUATORS + llm_evaluators(settings),
        experiment_name=name,
        experiment_metadata={
            "prompt_version_id": prompt.id,
            "dataset_version_id": dataset.version_id,
            "chat_model": pipeline.chat.name,
            "judge_model": settings.judge_model,
            "think": settings.ollama_think,
            "top_k": pipeline.top_k,
            "min_score": pipeline.min_score,
        },
    )
