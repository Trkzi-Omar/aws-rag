"""Split Markdown documents into heading-scoped chunks."""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 1500


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    text: str

    @property
    def embedding_text(self) -> str:
        # Prefixing the heading path gives short sections the context they lack on their own.
        return f"{self.title}\n\n{self.text}"


def load_corpus(corpus_dir: Path) -> list[Chunk]:
    return [
        chunk
        for path in sorted(corpus_dir.glob("*.md"))
        if path.name.lower() != "readme.md"
        for chunk in chunk_markdown(path.name, path.read_text(encoding="utf-8"))
    ]


def chunk_markdown(source: str, markdown: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """One chunk per `##` section; sections longer than `max_chars` are packed by paragraph."""
    stem = Path(source).stem
    doc_title = stem
    sections: list[tuple[str, list[str]]] = []
    for line in markdown.splitlines():
        if line.startswith("# "):
            doc_title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif sections:
            sections[-1][1].append(line)

    chunks = []
    for heading, lines in sections:
        for part, text in enumerate(_pack_paragraphs("\n".join(lines), max_chars)):
            suffix = f"-{part}" if part else ""
            chunks.append(
                Chunk(
                    id=f"{stem}#{_slug(heading)}{suffix}",
                    source=source,
                    title=f"{doc_title} > {heading}",
                    text=text,
                )
            )
    return chunks


def _pack_paragraphs(body: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    for paragraph in (p.strip() for p in re.split(r"\n\s*\n", body)):
        if not paragraph:
            continue
        if parts and len(parts[-1]) + len(paragraph) + 2 <= max_chars:
            parts[-1] += "\n\n" + paragraph
        else:
            parts.append(paragraph)
    return parts


def _slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
