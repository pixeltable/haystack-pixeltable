"""Pixeltable Retriever for Haystack.

A Haystack component that performs embedding-based similarity search on a
``PixeltableDocumentStore``.  Designed to be used in Haystack pipelines
alongside ``DocumentWriter``, embedders, and generators.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from haystack import Document, component, default_from_dict, default_to_dict

from haystack_pixeltable.document_store import PixeltableDocumentStore

_EMBEDDING_COL = "embedding"
_TEXT_COL = "content"
_META_COL = "meta"
_ID_COL = "doc_id"


@component
class PixeltableRetriever:
    """Retriever for ``PixeltableDocumentStore`` using embedding similarity.

    Runs vector similarity search against the Pixeltable embedding index
    and returns the top-k most relevant documents.

    Args:
        document_store: A ``PixeltableDocumentStore`` instance.
        top_k: Maximum number of documents to return.
        filters: Optional default filters applied to every query.
    """

    def __init__(
        self,
        document_store: PixeltableDocumentStore,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ):
        self._document_store = document_store
        self._top_k = top_k
        self._filters = filters

    @component.output_types(documents=list[Document])
    def run(
        self,
        query_embedding: list[float],
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, list[Document]]:
        """Retrieve documents by embedding similarity.

        Args:
            query_embedding: Query vector to search against.
            top_k: Override the default top_k for this query.
            filters: Override the default filters for this query.

        Returns:
            Dictionary with key ``"documents"`` containing the results.
        """
        k = top_k or self._top_k
        active_filters = filters or self._filters

        t = self._document_store.table
        embed_col = getattr(t, _EMBEDDING_COL)
        text_col = getattr(t, _TEXT_COL)
        meta_col = getattr(t, _META_COL)
        id_col = getattr(t, _ID_COL)

        query_vec = np.array(query_embedding, dtype=np.float32)
        sim = embed_col.similarity(vector=query_vec)

        chain = t
        predicate = self._document_store._build_predicate(active_filters)
        if predicate is not None:
            chain = chain.where(predicate)

        rows = chain.order_by(sim, asc=False).limit(k).select(id_col, text_col, meta_col, embed_col, sim=sim).collect()

        documents = []
        for row in rows:
            embedding = None
            val = row.get(_EMBEDDING_COL)
            if val is not None:
                embedding = list(np.asarray(val, dtype=np.float32))

            doc = Document(
                id=row[_ID_COL],
                content=row[_TEXT_COL],
                meta=row[_META_COL] or {},
                embedding=embedding,
                score=float(row["sim"]),
            )
            documents.append(doc)

        return {"documents": documents}

    def to_dict(self) -> dict[str, Any]:
        """Serialize this retriever to a dictionary."""
        return default_to_dict(
            self,
            document_store=self._document_store.to_dict(),
            top_k=self._top_k,
            filters=self._filters,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PixeltableRetriever:
        """Deserialize a retriever from a dictionary."""
        data["init_parameters"]["document_store"] = PixeltableDocumentStore.from_dict(
            data["init_parameters"]["document_store"]
        )
        return default_from_dict(cls, data)
