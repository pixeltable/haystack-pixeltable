"""Tests for PixeltableRetriever.

Uses deterministic fake embeddings to validate similarity search
without requiring any API keys.
"""

from __future__ import annotations

import uuid

import numpy as np
import pixeltable as pxt
import pytest
from haystack import Document

from haystack_pixeltable import PixeltableDocumentStore, PixeltableRetriever

EMBED_DIM = 8


def _embedding(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.random(EMBED_DIM, dtype=np.float32)
    return (vec / np.linalg.norm(vec)).tolist()


@pytest.fixture()
def store_with_docs():
    table_name = f"test_haystack.ret_{uuid.uuid4().hex[:8]}"
    store = PixeltableDocumentStore(
        table_name=table_name,
        embedding_dimension=EMBED_DIM,
        metric="cosine",
    )
    docs = [
        Document(content="The cat sat on the mat", id="cat", meta={"animal": "cat"}, embedding=_embedding(10)),
        Document(content="The dog ran in the park", id="dog", meta={"animal": "dog"}, embedding=_embedding(20)),
        Document(content="Birds fly in the sky", id="bird", meta={"animal": "bird"}, embedding=_embedding(30)),
        Document(content="Fish swim in the sea", id="fish", meta={"animal": "fish"}, embedding=_embedding(40)),
        Document(content="Cats and dogs are pets", id="pets", meta={"animal": "mixed"}, embedding=_embedding(50)),
    ]
    store.write_documents(docs)
    yield store
    try:
        pxt.drop_table(table_name, force=True)
    except Exception:
        pass
    try:
        pxt.drop_dir("test_haystack", force=True)
    except Exception:
        pass


class TestRetrieverBasic:
    def test_retrieve_returns_documents(self, store_with_docs):
        retriever = PixeltableRetriever(document_store=store_with_docs, top_k=3)
        result = retriever.run(query_embedding=_embedding(10))
        docs = result["documents"]
        assert len(docs) == 3
        assert all(isinstance(d, Document) for d in docs)

    def test_retrieve_top_k(self, store_with_docs):
        retriever = PixeltableRetriever(document_store=store_with_docs, top_k=2)
        result = retriever.run(query_embedding=_embedding(10))
        assert len(result["documents"]) == 2

    def test_retrieve_override_top_k(self, store_with_docs):
        retriever = PixeltableRetriever(document_store=store_with_docs, top_k=1)
        result = retriever.run(query_embedding=_embedding(10), top_k=4)
        assert len(result["documents"]) == 4

    def test_most_similar_first(self, store_with_docs):
        retriever = PixeltableRetriever(document_store=store_with_docs, top_k=5)
        result = retriever.run(query_embedding=_embedding(10))
        docs = result["documents"]
        assert docs[0].id == "cat"
        assert docs[0].score is not None
        scores = [d.score for d in docs]
        assert scores == sorted(scores, reverse=True)

    def test_documents_have_scores(self, store_with_docs):
        retriever = PixeltableRetriever(document_store=store_with_docs, top_k=3)
        result = retriever.run(query_embedding=_embedding(20))
        for doc in result["documents"]:
            assert doc.score is not None
            assert 0.0 <= doc.score <= 1.0 + 1e-6

    def test_documents_have_metadata(self, store_with_docs):
        retriever = PixeltableRetriever(document_store=store_with_docs, top_k=5)
        result = retriever.run(query_embedding=_embedding(10))
        for doc in result["documents"]:
            assert "animal" in doc.meta

    def test_documents_have_embeddings(self, store_with_docs):
        retriever = PixeltableRetriever(document_store=store_with_docs, top_k=2)
        result = retriever.run(query_embedding=_embedding(10))
        for doc in result["documents"]:
            assert doc.embedding is not None
            assert len(doc.embedding) == EMBED_DIM


class TestRetrieverWithFilters:
    def test_filter_on_metadata(self, store_with_docs):
        retriever = PixeltableRetriever(document_store=store_with_docs, top_k=10)
        result = retriever.run(
            query_embedding=_embedding(10),
            filters={"field": "meta.animal", "operator": "==", "value": "cat"},
        )
        docs = result["documents"]
        assert len(docs) == 1
        assert docs[0].id == "cat"

    def test_default_filters(self, store_with_docs):
        retriever = PixeltableRetriever(
            document_store=store_with_docs,
            top_k=10,
            filters={"field": "meta.animal", "operator": "==", "value": "dog"},
        )
        result = retriever.run(query_embedding=_embedding(20))
        docs = result["documents"]
        assert len(docs) == 1
        assert docs[0].id == "dog"

    def test_filter_override(self, store_with_docs):
        retriever = PixeltableRetriever(
            document_store=store_with_docs,
            top_k=10,
            filters={"field": "meta.animal", "operator": "==", "value": "dog"},
        )
        result = retriever.run(
            query_embedding=_embedding(30),
            filters={"field": "meta.animal", "operator": "==", "value": "bird"},
        )
        docs = result["documents"]
        assert len(docs) == 1
        assert docs[0].id == "bird"


class TestRetrieverSerialization:
    def test_to_from_dict(self):
        store = PixeltableDocumentStore(table_name="ser.ret", embedding_dimension=64)
        retriever = PixeltableRetriever(document_store=store, top_k=5)
        d = retriever.to_dict()
        assert d["init_parameters"]["top_k"] == 5

        restored = PixeltableRetriever.from_dict(d)
        assert restored._top_k == 5
        assert restored._document_store._table_name == "ser.ret"
