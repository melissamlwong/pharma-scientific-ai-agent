"""Document ingestion and retrieval for the synthetic knowledge base."""

from .rag import RetrievedChunk, ingest_markdown_documents, retrieve

__all__ = ["RetrievedChunk", "ingest_markdown_documents", "retrieve"]
