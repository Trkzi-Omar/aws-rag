"""Command line: `rag ingest`, `rag ask "..."`, `rag eval`."""

import argparse
import time
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from rag.chunking import load_corpus
from rag.config import Settings
from rag.evaluation import evaluate, load_cases, summarize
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
    args = parser.parse_args()

    settings = Settings.from_env()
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

    # Only `ask` needs the chat model: `eval` measures retrieval alone.
    chat = build_chat(settings) if args.command == "ask" else None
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
        _eval(pipeline, args.cases)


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


def _eval(pipeline: RagPipeline, path: Path) -> None:
    results = evaluate(pipeline, load_cases(path))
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


if __name__ == "__main__":
    main()
