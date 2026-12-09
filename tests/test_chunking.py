from pathlib import Path

from rag.chunking import chunk_markdown, load_corpus

DOC = """# Cartes

Intro ignored: it sits before the first section.

## Frais à l'étranger

Retrait : 3 €.

## Assurances

Voyage incluse.
"""


def test_one_chunk_per_section_with_heading_path():
    chunks = chunk_markdown("cartes.md", DOC)

    assert [c.id for c in chunks] == ["cartes#frais-a-l-etranger", "cartes#assurances"]
    assert chunks[0].title == "Cartes > Frais à l'étranger"
    assert chunks[0].text == "Retrait : 3 €."
    assert chunks[0].embedding_text.startswith("Cartes > Frais à l'étranger")


def test_long_section_is_split_on_paragraphs():
    body = "\n\n".join(f"Paragraphe {i} " + "x" * 80 for i in range(5))
    chunks = chunk_markdown("long.md", f"# Long\n\n## Section\n\n{body}", max_chars=200)

    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_corpus_loads_and_skips_readme():
    chunks = load_corpus(Path(__file__).parents[1] / "corpus")

    assert chunks
    assert all(c.source != "README.md" for c in chunks)
