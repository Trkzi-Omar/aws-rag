import numpy as np
import pytest

from rag.chunking import Chunk
from rag.index import VectorIndex
from rag.pipeline import RagPipeline

VOCABULARY = ["carte", "virement", "credit", "epargne", "fraude"]


class KeywordEmbedder:
    """Deterministic test double: one dimension per vocabulary word."""

    name = "test/keywords"

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(
            [[float(word in text.lower()) for word in VOCABULARY] for text in texts],
            dtype=np.float32,
        )


@pytest.fixture
def embedder() -> KeywordEmbedder:
    return KeywordEmbedder()


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        Chunk("cartes#frais", "cartes.md", "Cartes > Frais", "Frais de la carte à l'étranger."),
        Chunk("virements#sepa", "virements.md", "Virements > SEPA", "Le virement SEPA."),
        Chunk("epargne#livret", "epargne.md", "Épargne > Livret", "Le livret d'epargne."),
    ]


class RecordingChat:
    name = "test/chat"

    def __init__(self):
        self.prompts: list[str] = []

    def generate(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return "Le virement SEPA est gratuit [1]."


@pytest.fixture
def chat() -> RecordingChat:
    return RecordingChat()


@pytest.fixture
def pipeline(chunks, embedder, chat) -> RagPipeline:
    return RagPipeline(VectorIndex.build(chunks, embedder), embedder, chat, top_k=4, min_score=0.5)
