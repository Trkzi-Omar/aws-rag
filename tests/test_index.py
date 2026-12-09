import numpy as np
import pytest

from rag.index import VectorIndex


def test_search_ranks_the_matching_chunk_first(chunks, embedder):
    index = VectorIndex.build(chunks, embedder)

    hits = index.search(embedder.embed(["un virement ?"])[0], k=2)

    assert hits[0][0].id == "virements#sepa"
    assert hits[0][1] == pytest.approx(1.0)
    assert len(hits) == 2


def test_save_and_load_round_trip(tmp_path, chunks, embedder):
    VectorIndex.build(chunks, embedder).save(tmp_path)

    loaded = VectorIndex.load(tmp_path, embedder)

    assert loaded.chunks == chunks
    assert np.allclose(np.linalg.norm(loaded.vectors, axis=1), 1.0)


def test_load_refuses_an_index_built_with_another_embedder(tmp_path, chunks, embedder):
    VectorIndex.build(chunks, embedder).save(tmp_path)
    embedder.name = "other/model"

    with pytest.raises(ValueError, match="rag ingest"):
        VectorIndex.load(tmp_path, embedder)
