"""Pixeltable Document Store for Haystack.

Implements the Haystack ``DocumentStore`` protocol, mapping CRUD operations
to a Pixeltable table with an optional embedding index for similarity search.

Key Pixeltable advantages:
- ``.table`` property exposes the underlying Pixeltable table for computed
  columns, version history, multimodal joins, and arbitrary predicates.
- Metadata is stored as a JSON column, supporting Haystack's nested filter spec.
- Embedding vectors are stored in a dedicated array column with an HNSW index.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import numpy as np
import pixeltable as pxt
from haystack import Document, default_from_dict, default_to_dict
from haystack.document_stores.errors import DocumentStoreError, DuplicateDocumentError
from haystack.document_stores.types import DuplicatePolicy

logger = logging.getLogger(__name__)

_TEXT_COL = "content"
_META_COL = "meta"
_ID_COL = "doc_id"
_EMBEDDING_COL = "embedding"


class PixeltableDocumentStore:
    """Haystack Document Store backed by a Pixeltable table.

    Stores documents with content, metadata, and optional embedding vectors.
    Supports the four mandatory ``DocumentStore`` protocol methods plus
    serialization via ``to_dict`` / ``from_dict``.

    Args:
        table_name: Pixeltable table path (e.g. ``'haystack.docs'``).
        embedding_dimension: Dimension of embedding vectors. Required if
            embeddings will be stored. If ``None``, the embedding column
            and index are not created.
        metric: Distance metric for the embedding index
            (``'cosine'``, ``'ip'``, or ``'l2'``).
    """

    def __init__(
        self,
        table_name: str = "haystack.documents",
        *,
        embedding_dimension: int | None = None,
        metric: str = "cosine",
    ):
        self._table_name = table_name
        self._embedding_dimension = embedding_dimension
        self._metric = metric
        self._table: pxt.Table | None = None

    @property
    def table(self) -> pxt.Table:
        """Direct access to the underlying Pixeltable table.

        Use for Pixeltable-native operations beyond the Haystack interface:
        computed columns, ``.where()`` with arbitrary predicates, version
        history, joins, and multimodal column types.
        """
        return self._get_or_create_table()

    def _get_or_create_table(self) -> pxt.Table:
        if self._table is not None:
            return self._table

        try:
            self._table = pxt.get_table(self._table_name)
            return self._table
        except Exception:
            pass

        parts = self._table_name.rsplit(".", 1)
        if len(parts) == 2:
            pxt.create_dir(parts[0], if_exists="ignore")

        schema: dict[str, Any] = {
            _ID_COL: pxt.String,
            _TEXT_COL: pxt.String,
            _META_COL: pxt.Json,
        }
        if self._embedding_dimension is not None:
            schema[_EMBEDDING_COL] = pxt.Array[(self._embedding_dimension,), pxt.Float]

        self._table = pxt.create_table(self._table_name, schema, if_exists="ignore")

        if self._embedding_dimension is not None:
            self._table.add_embedding_index(
                _EMBEDDING_COL,
                metric=self._metric,
                if_exists="ignore",
            )
        return self._table

    def count_documents(self) -> int:
        """Return the number of documents stored."""
        t = self._get_or_create_table()
        return t.count()

    def filter_documents(self, filters: dict[str, Any] | None = None) -> list[Document]:
        """Return documents matching the provided filters.

        Supports the Haystack filter specification with ``field``,
        ``operator``, and ``value`` keys, plus compound ``AND`` / ``OR`` /
        ``NOT`` conditions.

        Args:
            filters: Haystack filter dict or ``None`` for all documents.

        Returns:
            List of matching Haystack ``Document`` objects.
        """
        t = self._get_or_create_table()

        cols = [getattr(t, _ID_COL), getattr(t, _TEXT_COL), getattr(t, _META_COL)]
        if self._embedding_dimension is not None:
            cols.append(getattr(t, _EMBEDDING_COL))

        chain = t.select(*cols)
        predicate = self._build_predicate(filters)
        if predicate is not None:
            chain = t.where(predicate).select(*cols)

        rows = chain.collect()
        return [self._row_to_document(row) for row in rows]

    def write_documents(
        self,
        documents: list[Document],
        policy: DuplicatePolicy = DuplicatePolicy.NONE,
    ) -> int:
        """Write documents to the store.

        Args:
            documents: List of Haystack ``Document`` objects to write.
            policy: How to handle duplicates: ``OVERWRITE``, ``SKIP``,
                ``NONE`` (raise on duplicate), or ``FAIL`` (raise on duplicate).

        Returns:
            Number of documents written.
        """
        if not documents:
            return 0

        t = self._get_or_create_table()
        id_col = getattr(t, _ID_COL)
        written = 0

        for doc in documents:
            doc_id = doc.id or str(uuid.uuid4())

            existing = t.where(id_col == doc_id).select(id_col).collect()
            exists = len(existing) > 0

            if exists:
                if policy == DuplicatePolicy.FAIL:
                    raise DuplicateDocumentError(f"Document with id {doc_id!r} already exists.")
                if policy in (DuplicatePolicy.NONE, DuplicatePolicy.SKIP):
                    continue
                # OVERWRITE: delete then re-insert
                t.delete(where=(id_col == doc_id))

            row: dict[str, Any] = {
                _ID_COL: doc_id,
                _TEXT_COL: doc.content or "",
                _META_COL: doc.meta or {},
            }
            if doc.embedding is not None and self._embedding_dimension is not None:
                row[_EMBEDDING_COL] = doc.embedding
            elif self._embedding_dimension is not None:
                row[_EMBEDDING_COL] = [0.0] * self._embedding_dimension

            t.insert([row])
            written += 1

        return written

    def delete_documents(self, document_ids: list[str]) -> None:
        """Delete documents by ID.

        Args:
            document_ids: List of document IDs to delete.
        """
        if not document_ids:
            return
        t = self._get_or_create_table()
        id_col = getattr(t, _ID_COL)
        for doc_id in document_ids:
            t.delete(where=(id_col == doc_id))

    def to_dict(self) -> dict[str, Any]:
        """Serialize this store to a dictionary."""
        return default_to_dict(
            self,
            table_name=self._table_name,
            embedding_dimension=self._embedding_dimension,
            metric=self._metric,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PixeltableDocumentStore:
        """Deserialize a store from a dictionary."""
        return default_from_dict(cls, data)

    def _row_to_document(self, row: dict[str, Any]) -> Document:
        embedding = None
        if self._embedding_dimension is not None and _EMBEDDING_COL in row:
            val = row[_EMBEDDING_COL]
            if val is not None:
                embedding = list(np.asarray(val, dtype=np.float32))

        return Document(
            id=row[_ID_COL],
            content=row[_TEXT_COL],
            meta=row[_META_COL] or {},
            embedding=embedding,
        )

    def _build_predicate(self, filters: dict[str, Any] | None) -> Any | None:
        """Translate Haystack filter spec to a Pixeltable predicate."""
        if not filters:
            return None

        t = self._get_or_create_table()

        if "conditions" in filters:
            return self._compound_predicate(t, filters)

        if "field" in filters:
            return self._comparison_predicate(t, filters)

        return None

    def _comparison_predicate(self, t: pxt.Table, f: dict[str, Any]) -> Any:
        field = f["field"]
        op = f["operator"]
        value = f["value"]

        if field.startswith("meta."):
            meta_key = field[5:]
            col = getattr(t, _META_COL)[meta_key]
        elif field == "content":
            col = getattr(t, _TEXT_COL)
        elif field == "id":
            col = getattr(t, _ID_COL)
        else:
            raise DocumentStoreError(f"Unsupported filter field: {field!r}")

        ops = {
            "==": lambda c, v: c == v,
            "!=": lambda c, v: c != v,
            ">": lambda c, v: c > v,
            ">=": lambda c, v: c >= v,
            "<": lambda c, v: c < v,
            "<=": lambda c, v: c <= v,
            "in": lambda c, v: c.isin(v),
            "not in": lambda c, v: ~c.isin(v),
        }

        if op not in ops:
            raise DocumentStoreError(f"Unsupported filter operator: {op!r}")

        return ops[op](col, value)

    def _compound_predicate(self, t: pxt.Table, f: dict[str, Any]) -> Any:
        op = f.get("operator", "AND")
        conditions = f["conditions"]

        preds = [self._build_predicate(c) for c in conditions if self._build_predicate(c) is not None]
        if not preds:
            return None

        if op == "AND":
            result = preds[0]
            for p in preds[1:]:
                result = result & p
            return result
        elif op == "OR":
            result = preds[0]
            for p in preds[1:]:
                result = result | p
            return result
        elif op == "NOT":
            return ~preds[0]
        else:
            raise DocumentStoreError(f"Unsupported compound operator: {op!r}")
