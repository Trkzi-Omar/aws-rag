"""Command line: `rag ingest | ask | eval`, and with Phoenix `rag dataset | prompt | experiment`."""

import argparse
import time
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from rag import observability
from rag.chunking import load_corpus
from rag.config import Settings
from rag.evaluation import Case, evaluate, load_cases, summarize
from rag.index import VectorIndex
from rag.pipeline import SYSTEM_PROMPT, RagPipeline
from rag.providers import build_chat, build_embedder

console = Console()
GOLDEN = Path("eval/questions.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="chunk and embed the corpus into the index")
    ask = commands.add_parser("ask", help="answer a question from the corpus")
    ask.add_argument("question")
    run_eval = commands.add_parser("eval", help="retrieval quality on the golden set, no LLM")
    run_eval.add_argument("cases", nargs="?", type=Path, default=GOLDEN)
    dataset = commands.add_parser("dataset", help="sync the golden questions to Phoenix")
    dataset.add_argument("cases", nargs="?", type=Path, default=GOLDEN)
    commands.add_parser("prompt", help="version the system prompt in Phoenix")
    experiment = commands.add_parser(
        "experiment", help="answer the golden set in Phoenix, scored by code and LLM evaluators"
    )
    experiment.add_argument("cases", nargs="?", type=Path, default=GOLDEN)
    experiment.add_argument(
        "--prompt", metavar="VERSION_ID", help="run an older prompt version (default: the code's)"
    )
    args = parser.parse_args()
    settings = Settings.from_env()

    match args.command:
        case "dataset":
            _push_dataset(load_cases(args.cases))
        case "prompt":
            version = observability.push_prompt(
                observability.client(), SYSTEM_PROMPT, settings.ollama_chat_model
            )
            console.print(f"Prompt [bold]{observability.PROMPT}[/] at version {version.id}")
        case "ingest":
            _ingest(settings)
        case "ask":
            observability.start_tracing()
            _ask(_pipeline(settings, with_chat=True), args.question)
        case "eval":
            _eval(_pipeline(settings, with_chat=False), load_cases(args.cases))
        case "experiment":
            _experiment(settings, load_cases(args.cases), args.prompt)


def _pipeline(settings: Settings, with_chat: bool, system_prompt: str = SYSTEM_PROMPT):
    embedder = build_embedder(settings)
    return RagPipeline(
        VectorIndex.load(settings.index_dir, embedder),
        embedder,
        build_chat(settings) if with_chat else None,
        settings.top_k,
        settings.min_score,
        system_prompt=system_prompt,
    )


def _ingest(settings: Settings) -> None:
    started = time.perf_counter()
    embedder = build_embedder(settings)
    chunks = load_corpus(settings.corpus_dir)
    VectorIndex.build(chunks, embedder).save(settings.index_dir)
    sources = len({c.source for c in chunks})
    console.print(
        f"[green]Indexed[/] {len(chunks)} chunks from {sources} documents "
        f"with {embedder.name} in {time.perf_counter() - started:.1f}s"
    )


def _ask(pipeline: RagPipeline, question: str) -> None:
    started = time.perf_counter()
    answer = pipeline.ask(question)
    elapsed = time.perf_counter() - started

    if answer.grounded:
        console.print(Panel(Markdown(answer.text), title=pipeline.chat.name, border_style="green"))
        table = Table("#", "Source", "Score", box=None)
        for i, (chunk, score) in enumerate(answer.sources, start=1):
            table.add_row(str(i), chunk.title, f"{score:.2f}")
        console.print(table)
    else:
        title = f"no source above min_score={pipeline.min_score}, model not called"
        console.print(Panel(answer.text, title=title, border_style="yellow"))
    console.print(f"[dim]{elapsed:.1f}s[/]")


def _eval(pipeline: RagPipeline, cases: list[Case]) -> None:
    results = evaluate(pipeline, cases)
    table = Table("", "Question", "Expected", "Rank")
    for r in results:
        mark = {True: "[green]✓[/]", False: "[red]✗[/]", None: "[dim]-[/]"}[r.passed]
        rank = "refused" if r.refused else str(r.rank or "-")
        expected = r.case.expected or ("(off topic)" if r.case.off_topic else "(not in docs)")
        table.add_row(mark, r.case.question, expected, rank)
    console.print(table)

    metrics = summarize(results)
    console.print(
        f"hit@{pipeline.top_k} [bold]{metrics['hit_rate']:.0%}[/]  "
        f"MRR [bold]{metrics['mrr']:.2f}[/]  "
        f"out-of-scope refused [bold]{metrics['refusal_rate']:.0%}[/]  "
        f"(min_score={pipeline.min_score}, {pipeline.embedder.name})"
    )


def _push_dataset(cases: list[Case]):
    dataset = observability.push_dataset(observability.client(), cases)
    console.print(
        f"Dataset [bold]{observability.DATASET}[/]: {dataset.example_count} questions, "
        f"version {dataset.version_id}"
    )
    return dataset


def _experiment(settings: Settings, cases: list[Case], prompt_version: str | None) -> None:
    phoenix = observability.client()
    dataset = _push_dataset(cases)
    prompt = (
        observability.get_prompt(phoenix, prompt_version)
        if prompt_version
        else observability.push_prompt(phoenix, SYSTEM_PROMPT, settings.ollama_chat_model)
    )
    console.print(f"Prompt [bold]{observability.PROMPT}[/] version {prompt.id}")
    pipeline = _pipeline(settings, with_chat=True, system_prompt=observability.prompt_text(prompt))
    ran = observability.run_experiment(phoenix, pipeline, dataset, prompt, settings)
    _print_experiment(ran, dataset)


def _print_experiment(ran: dict, dataset) -> None:
    """Mean score per evaluator, then every failure with the judge's or the check's reason."""
    questions = {e["node_id"]: e["input"]["question"] for e in dataset.examples}
    question_of_run = {r["id"]: questions[r["dataset_example_id"]] for r in ran["task_runs"]}
    scores: dict[str, list[float]] = {}
    failures = Table("Evaluator", "Question", "Label", "Why")
    for run in ran["evaluation_runs"]:
        result, question = run.result or {}, question_of_run[run.experiment_run_id]
        if run.error:
            failures.add_row(run.name, question, "error", run.error)
        elif result.get("score") is not None:
            scores.setdefault(run.name, []).append(result["score"])
            if result["score"] < 1:
                why = result.get("explanation") or ""
                failures.add_row(run.name, question, result.get("label") or "", why)
    console.print(
        "  ".join(f"{name} [bold]{sum(v) / len(v):.0%}[/] ({len(v)})" for name, v in scores.items())
    )
    if failures.row_count:
        console.print(failures)


if __name__ == "__main__":
    main()
