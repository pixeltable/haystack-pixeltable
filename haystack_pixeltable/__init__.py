"""Haystack Document Store and Retriever backed by Pixeltable."""

from haystack_pixeltable.document_store import PixeltableDocumentStore
from haystack_pixeltable.retriever import PixeltableRetriever

__all__ = ["PixeltableDocumentStore", "PixeltableRetriever"]

__version__ = "0.1.0"
