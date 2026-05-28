"""Tests for PixeltableDocumentStore.

Uses deterministic fake embeddings so tests run in CI without API keys.
Each test gets a fresh Pixeltable table via the ``document_store`` fixture.
"""

from __future__ import annotations

import uuid

import numpy as np
import pixeltable as pxt
import pytest
from haystack import Document
from haystack.document_stores.types import DuplicatePolicy

from haystack_pixeltable import PixeltableDocumentStore

EMBED_DIM = 8


def _random_embedding(seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.random(EMBED_DIM, dtype=np.float32)
    return (vec / np.linalg.norm(vec)).tolist()


@pytest.fixture()
def document_store():
    table_name = f"test_haystack.ds_{uuid.uuid4().hex[:8]}"
    store = PixeltableDocumentStore(
        table_name=table_name,
        embedding_dimension=EMBED_DIM,
        metric="cosine",
    )
    yield store
    try:
        pxt.drop_table(table_name, force=True)
    except Exception:
        pass
    try:
        pxt.drop_dir("test_haystack", force=True)
    except Exception:
        pass


@pytest.fixture()
def document_store_no_embeddings():
    table_name = f"test_haystack.ds_noemb_{uuid.uuid4().hex[:8]}"
    store = PixeltableDocumentStore(
        table_name=table_name,
        embedding_dimension=None,
    )
    yield store
    try:
        pxt.drop_table(table_name, force=True)
    except Exception:
        pass
    try:
        pxt.drop_dir("test_haystack", force=True)
    except Exception:
        pass


class TestCountDocuments:
    def test_empty(self, document_store):
        assert document_store.count_documents() == 0

    def test_after_write(self, document_store):
        docs = [
            Document(content="Hello world", id="1", embedding=_random_embedding(1)),
            Document(content="Goodbye world", id="2", embedding=_random_embedding(2)),
        ]
        document_store.write_documents(docs)
        assert document_store.count_documents() == 2


class TestWriteDocuments:
    def test_write_basic(self, document_store):
        docs = [Document(content="Test doc", id="a", embedding=_random_embedding(0))]
        written = document_store.write_documents(docs)
        assert written == 1
        assert document_store.count_documents() == 1

    def test_write_with_metadata(self, document_store):
        docs = [
            Document(
                content="With meta",
                id="b",
                meta={"category": "test", "number": 42},
                embedding=_random_embedding(1),
            ),
        ]
        document_store.write_documents(docs)
        result = document_store.filter_documents()
        assert len(result) == 1
        assert result[0].meta["category"] == "test"
        assert result[0].meta["number"] == 42

    def test_write_generates_id(self, document_store):
        docs = [Document(content="No ID", embedding=_random_embedding(0))]
        document_store.write_documents(docs)
        result = document_store.filter_documents()
        assert len(result) == 1
        assert result[0].id is not None
        assert len(result[0].id) > 0

    def test_duplicate_fail(self, document_store):
        docs = [Document(content="Original", id="dup", embedding=_random_embedding(0))]
        document_store.write_documents(docs)
        from haystack.document_stores.errors import DuplicateDocumentError

        with pytest.raises(DuplicateDocumentError):
            document_store.write_documents(docs, policy=DuplicatePolicy.FAIL)

    def test_duplicate_skip(self, document_store):
        docs = [Document(content="Original", id="skip", embedding=_random_embedding(0))]
        document_store.write_documents(docs)
        written = document_store.write_documents(
            [Document(content="Updated", id="skip", embedding=_random_embedding(1))],
            policy=DuplicatePolicy.SKIP,
        )
        assert written == 0
        result = document_store.filter_documents()
        assert result[0].content == "Original"

    def test_duplicate_overwrite(self, document_store):
        docs = [Document(content="Original", id="ow", embedding=_random_embedding(0))]
        document_store.write_documents(docs)
        written = document_store.write_documents(
            [Document(content="Updated", id="ow", embedding=_random_embedding(1))],
            policy=DuplicatePolicy.OVERWRITE,
        )
        assert written == 1
        result = document_store.filter_documents()
        assert len(result) == 1
        assert result[0].content == "Updated"

    def test_write_empty_list(self, document_store):
        assert document_store.write_documents([]) == 0

    def test_write_without_embeddings(self, document_store_no_embeddings):
        docs = [Document(content="No vectors", id="nv")]
        written = document_store_no_embeddings.write_documents(docs)
        assert written == 1
        assert document_store_no_embeddings.count_documents() == 1


class TestDeleteDocuments:
    def test_delete_existing(self, document_store):
        docs = [
            Document(content="Keep", id="keep", embedding=_random_embedding(0)),
            Document(content="Remove", id="remove", embedding=_random_embedding(1)),
        ]
        document_store.write_documents(docs)
        document_store.delete_documents(["remove"])
        assert document_store.count_documents() == 1
        result = document_store.filter_documents()
        assert result[0].id == "keep"

    def test_delete_nonexistent(self, document_store):
        document_store.delete_documents(["nonexistent"])
        assert document_store.count_documents() == 0

    def test_delete_multiple(self, document_store):
        docs = [Document(content=f"Doc {i}", id=str(i), embedding=_random_embedding(i)) for i in range(5)]
        document_store.write_documents(docs)
        document_store.delete_documents(["1", "3"])
        assert document_store.count_documents() == 3

    def test_delete_empty_list(self, document_store):
        docs = [Document(content="Stay", id="stay", embedding=_random_embedding(0))]
        document_store.write_documents(docs)
        document_store.delete_documents([])
        assert document_store.count_documents() == 1


class TestFilterDocuments:
    def test_no_filters_returns_all(self, document_store):
        docs = [
            Document(content="A", id="a", embedding=_random_embedding(0)),
            Document(content="B", id="b", embedding=_random_embedding(1)),
        ]
        document_store.write_documents(docs)
        result = document_store.filter_documents()
        assert len(result) == 2

    def test_no_filters_empty_store(self, document_store):
        result = document_store.filter_documents()
        assert result == []

    def test_filter_equal(self, document_store):
        docs = [
            Document(content="A", id="a", meta={"type": "letter"}, embedding=_random_embedding(0)),
            Document(content="1", id="b", meta={"type": "number"}, embedding=_random_embedding(1)),
        ]
        document_store.write_documents(docs)
        result = document_store.filter_documents(filters={"field": "meta.type", "operator": "==", "value": "letter"})
        assert len(result) == 1
        assert result[0].content == "A"

    def test_filter_not_equal(self, document_store):
        docs = [
            Document(content="A", id="a", meta={"status": "active"}, embedding=_random_embedding(0)),
            Document(content="B", id="b", meta={"status": "inactive"}, embedding=_random_embedding(1)),
        ]
        document_store.write_documents(docs)
        result = document_store.filter_documents(
            filters={"field": "meta.status", "operator": "!=", "value": "inactive"}
        )
        assert len(result) == 1
        assert result[0].content == "A"

    def test_filter_greater_than(self, document_store):
        docs = [
            Document(content="Low", id="a", meta={"score": 10}, embedding=_random_embedding(0)),
            Document(content="High", id="b", meta={"score": 90}, embedding=_random_embedding(1)),
        ]
        document_store.write_documents(docs)
        result = document_store.filter_documents(filters={"field": "meta.score", "operator": ">", "value": 50})
        assert len(result) == 1
        assert result[0].content == "High"

    def test_filter_compound_and(self, document_store):
        docs = [
            Document(content="Match", id="a", meta={"type": "a", "score": 80}, embedding=_random_embedding(0)),
            Document(content="Type only", id="b", meta={"type": "a", "score": 20}, embedding=_random_embedding(1)),
            Document(content="Score only", id="c", meta={"type": "b", "score": 80}, embedding=_random_embedding(2)),
        ]
        document_store.write_documents(docs)
        result = document_store.filter_documents(
            filters={
                "operator": "AND",
                "conditions": [
                    {"field": "meta.type", "operator": "==", "value": "a"},
                    {"field": "meta.score", "operator": ">", "value": 50},
                ],
            }
        )
        assert len(result) == 1
        assert result[0].content == "Match"

    def test_filter_compound_or(self, document_store):
        docs = [
            Document(content="A", id="a", meta={"color": "red"}, embedding=_random_embedding(0)),
            Document(content="B", id="b", meta={"color": "blue"}, embedding=_random_embedding(1)),
            Document(content="C", id="c", meta={"color": "green"}, embedding=_random_embedding(2)),
        ]
        document_store.write_documents(docs)
        result = document_store.filter_documents(
            filters={
                "operator": "OR",
                "conditions": [
                    {"field": "meta.color", "operator": "==", "value": "red"},
                    {"field": "meta.color", "operator": "==", "value": "blue"},
                ],
            }
        )
        assert len(result) == 2

    def test_empty_filters_returns_all(self, document_store):
        docs = [Document(content="Solo", id="s", embedding=_random_embedding(0))]
        document_store.write_documents(docs)
        result = document_store.filter_documents(filters={})
        assert len(result) == 1

    def test_preserves_embedding(self, document_store):
        emb = _random_embedding(42)
        docs = [Document(content="With vec", id="v", embedding=emb)]
        document_store.write_documents(docs)
        result = document_store.filter_documents()
        assert result[0].embedding is not None
        np.testing.assert_allclose(result[0].embedding, emb, atol=1e-5)


class TestSerialization:
    def test_to_from_dict(self):
        store = PixeltableDocumentStore(
            table_name="ser.test",
            embedding_dimension=128,
            metric="ip",
        )
        d = store.to_dict()
        assert d["init_parameters"]["table_name"] == "ser.test"
        assert d["init_parameters"]["embedding_dimension"] == 128
        assert d["init_parameters"]["metric"] == "ip"

        restored = PixeltableDocumentStore.from_dict(d)
        assert restored._table_name == "ser.test"
        assert restored._embedding_dimension == 128
        assert restored._metric == "ip"


class TestTableProperty:
    def test_table_access(self, document_store):
        t = document_store.table
        assert t is not None
        assert hasattr(t, "insert")
        assert hasattr(t, "select")
