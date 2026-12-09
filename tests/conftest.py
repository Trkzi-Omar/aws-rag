import numpy as np
import pytest

from rag.chunking import Chunk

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
