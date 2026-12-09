"""In-memory vector index persisted to disk: exact cosine search, no external database."""

import json
from dataclasses import asdict
from itertools import batched
from pathlib import Path

import numpy as np

from rag.chunking import Chunk
from rag.providers import Embedder

BATCH_SIZE = 32
VECTORS, META = "vectors.npy", "index.json"
INDEX_FILES = (VECTORS, META)


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder_name: str):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = _normalize(vectors)
        self.embedder_name = embedder_name

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        texts = [c.embedding_text for c in chunks]
        vectors = np.vstack([embedder.embed(list(b)) for b in batched(texts, BATCH_SIZE)])
        return cls(chunks, vectors, embedder.name)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        scores = self.vectors @ _normalize(query_vector.reshape(1, -1))[0]
        best = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS, self.vectors)
        meta = {"embedder": self.embedder_name, "chunks": [asdict(c) for c in self.chunks]}
        (directory / META).write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> "VectorIndex":
        if not (directory / META).exists():
            raise FileNotFoundError(f"No index in {directory}: run `rag ingest` first.")
        meta = json.loads((directory / META).read_text())
        if meta["embedder"] != embedder.name:
            # Vectors from two different models live in different spaces: never mix them.
            raise ValueError(
                f"Index built with {meta['embedder']}, current embedder is {embedder.name}: "
                "run `rag ingest` again."
            )
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, np.load(directory / VECTORS), meta["embedder"])


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)
