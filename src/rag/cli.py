"""Command line: `rag ingest`, `rag ask "..."`, `rag eval [--generation]`."""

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
from rag.evaluation import Case, evaluate, faithfulness_rate, judge_answers, load_cases, summarize
from rag.index import VectorIndex
from rag.pipeline import RagPipeline
from rag.providers import build_chat, build_embedder

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="chunk and embed the corpus into the index")
    ask = commands.add_parser("ask", help="answer a question from the corpus")
    ask.add_argument("question")
    run_eval = commands.add_parser("eval", help="measure retrieval quality on a labelled set")
    run_eval.add_argument("cases", nargs="?", type=Path, default=Path("eval/questions.jsonl"))
    run_eval.add_argument(
        "--generation",
        action="store_true",
        help="also answer each question and have an LLM judge check faithfulness (needs Ollama "
        "and the `phoenix` extra)",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    if observability.tracing_enabled():
        observability.start_tracing()
    embedder = build_embedder(settings)

    if args.command == "ingest":
        started = time.perf_counter()
        chunks = load_corpus(settings.corpus_dir)
        VectorIndex.build(chunks, embedder).save(settings.index_dir)
        sources = len({c.source for c in chunks})
        console.print(
            f"[green]Indexed[/] {len(chunks)} chunks from {sources} documents "
            f"with {embedder.name} in {time.perf_counter() - started:.1f}s"
        )
        return

    # The retrieval eval runs without the chat model, so it needs no LLM at all.
    generation = args.command == "ask" or getattr(args, "generation", False)
    chat = build_chat(settings) if generation else None
    pipeline = RagPipeline(
        VectorIndex.load(settings.index_dir, embedder),
        embedder,
        chat,
        settings.top_k,
        settings.min_score,
    )
    if args.command == "ask":
        _ask(pipeline, args.question)
    else:
        cases = load_cases(args.cases)
        _eval(pipeline, cases)
        if args.generation:
            _eval_generation(pipeline, cases, settings)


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
        mark = "[green]✓[/]" if r.passed else "[red]✗[/]"
        rank = "refused" if r.refused else str(r.rank or "-")
        table.add_row(mark, r.case.question, r.case.expected or "(out of scope)", rank)
    console.print(table)

    metrics = summarize(results)
    console.print(
        f"hit@{pipeline.top_k} [bold]{metrics['hit_rate']:.0%}[/]  "
        f"MRR [bold]{metrics['mrr']:.2f}[/]  "
        f"out-of-scope refused [bold]{metrics['refusal_rate']:.0%}[/]  "
        f"(min_score={pipeline.min_score}, {pipeline.embedder.name})"
    )


def _eval_generation(pipeline: RagPipeline, cases: list[Case], settings: Settings) -> None:
    annotate = observability.phoenix_annotator() if observability.tracing_enabled() else None
    judgements = judge_answers(pipeline, cases, observability.ollama_judge(settings), annotate)

    # Explanations are long: shown for failures only, all of them are in Phoenix.
    table = Table("", "Question", "Verdict", "Why it failed")
    for j in judgements:
        if j.verdict is None:
            table.add_row("[yellow]-[/]", j.case.question, "refused", "")
        elif j.verdict.score == 1:
            table.add_row("[green]✓[/]", j.case.question, j.verdict.label, "")
        else:
            table.add_row("[red]✗[/]", j.case.question, j.verdict.label, j.verdict.explanation)
    console.print(table)

    judged = sum(j.verdict is not None for j in judgements)
    console.print(
        f"faithful [bold]{faithfulness_rate(judgements):.0%}[/] of {judged} answers  "
        f"(answers by {pipeline.chat.name}, judge ollama/{settings.judge_model})"
    )
    if annotate:
        console.print(f"[dim]Traces and scores in Phoenix, project {observability.PROJECT}[/]")


if __name__ == "__main__":
    main()
