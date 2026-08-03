"""Document ingestion and retrieval for the synthetic knowledge base."""

from .rag import RetrievedChunk, ensure_index_initialized, ingest_markdown_documents, retrieve

__all__ = [
    "RetrievedChunk",
    "ensure_index_initialized",
    "ingest_markdown_documents",
    "retrieve",
]
