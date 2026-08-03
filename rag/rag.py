"""Explicit Chroma ingestion and cited retrieval for synthetic Markdown documents.

Normal application requests only call :func:`retrieve`.  Ingestion is kept as a
separate operation so the local index is inspectable and never changes during a
chat request.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import Settings, settings


@dataclass(frozen=True)
class RetrievedChunk:
    """A document chunk and the provenance required to cite it."""

    text: str
    document_name: str
    section: str
    document_type: str
    chunk_id: str
    citation: str
    distance: float | None = None


@dataclass(frozen=True)
class IngestionResult:
    """Summary of one explicit knowledge-base ingestion run."""

    document_count: int
    chunk_count: int
    collection_name: str


@dataclass(frozen=True)
class _MarkdownChunk:
    text: str
    document_name: str
    section: str
    document_type: str
    chunk_id: str


def ensure_index_initialized(
    *,
    app_settings: Settings = settings,
    embedding_function: Any | None = None,
) -> IngestionResult | None:
    """Create the configured collection only when it is missing or empty."""

    from chromadb.errors import NotFoundError

    client = _persistent_client(app_settings.chroma_dir)
    try:
        collection = client.get_collection(name=app_settings.chroma_collection)
        if collection.count() > 0:
            return None
    except (NotFoundError, ValueError, KeyError):
        # Chroma versions vary in the exception used for a missing collection.
        pass

    return ingest_markdown_documents(
        app_settings=app_settings,
        embedding_function=embedding_function,
        replace=True,
    )


def format_citation(
    document_name: str, section: str, document_type: str, chunk_id: str
) -> str:
    """Return the stable citation label displayed for retrieved evidence."""

    return f"[{document_name} — {section} ({document_type}; {chunk_id})]"


def ingest_markdown_documents(
    source_dir: Path | None = None,
    *,
    app_settings: Settings = settings,
    collection_name: str | None = None,
    embedding_function: Any | None = None,
    replace: bool = True,
) -> IngestionResult:
    """Ingest the synthetic Markdown catalogue into a persistent Chroma collection.

    ``replace=True`` is the safe default for this small fixed catalogue: the
    collection exactly reflects the versioned source documents after ingestion.
    """

    document_dir = source_dir or app_settings.knowledge_base_dir
    chunks = list(
        _load_markdown_chunks(
            document_dir, app_settings.rag_chunk_size, app_settings.rag_chunk_overlap
        )
    )
    if not chunks:
        raise ValueError(f"No Markdown documents found in {document_dir}")

    name = collection_name or app_settings.chroma_collection
    client = _persistent_client(app_settings.chroma_dir)
    if replace:
        from chromadb.errors import NotFoundError

        try:
            client.delete_collection(name)
        except (NotFoundError, ValueError):
            # Chroma versions differ on the error used for a first-time ingestion.
            pass

    collection = client.get_or_create_collection(
        name=name,
        embedding_function=embedding_function or _ollama_embedding_function(app_settings),
        metadata={"source": "synthetic_markdown"},
    )
    collection.upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=[
            {
                "document_name": chunk.document_name,
                "section": chunk.section,
                "document_type": chunk.document_type,
                "chunk_id": chunk.chunk_id,
            }
            for chunk in chunks
        ],
    )
    return IngestionResult(len({chunk.document_name for chunk in chunks}), len(chunks), name)


def retrieve(
    question: str,
    *,
    top_k: int | None = None,
    app_settings: Settings = settings,
    collection_name: str | None = None,
    embedding_function: Any | None = None,
) -> list[RetrievedChunk]:
    """Retrieve cited document chunks for a question from the local Chroma index."""

    if not question.strip():
        raise ValueError("A retrieval question must not be empty.")

    name = collection_name or app_settings.chroma_collection
    collection = _persistent_client(app_settings.chroma_dir).get_collection(
        name=name,
        embedding_function=embedding_function or _ollama_embedding_function(app_settings),
    )
    results = collection.query(
        query_texts=[question],
        n_results=top_k or app_settings.retrieval_count,
        include=["documents", "metadatas", "distances"],
    )
    documents = results.get("documents", [[]])[0] or []
    metadatas = results.get("metadatas", [[]])[0] or []
    distances = results.get("distances", [[]])[0] or []
    evidence: list[RetrievedChunk] = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        source = dict(metadata or {})
        document_name = str(source["document_name"])
        section = str(source["section"])
        document_type = str(source["document_type"])
        chunk_id = str(source["chunk_id"])
        evidence.append(
            RetrievedChunk(
                text=str(text),
                document_name=document_name,
                section=section,
                document_type=document_type,
                chunk_id=chunk_id,
                citation=format_citation(document_name, section, document_type, chunk_id),
                distance=float(distance) if distance is not None else None,
            )
        )
    return evidence


def _persistent_client(storage_path: Path) -> Any:
    """Create Chroma's embedded persistent client only when RAG is used."""

    import chromadb

    storage_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(storage_path))


def _ollama_embedding_function(app_settings: Settings) -> Any:
    """Build Chroma's local Ollama embedding adapter from central settings."""

    from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

    host = app_settings.ollama_host.rstrip("/")
    url = host if host.endswith("/api/embeddings") else f"{host}/api/embeddings"
    return OllamaEmbeddingFunction(url=url, model_name=app_settings.embedding_model)


def _load_markdown_chunks(
    source_dir: Path, chunk_size: int, overlap: int
) -> Iterable[_MarkdownChunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")
    for path in sorted(source_dir.glob("*.md")):
        metadata, body = _split_front_matter(path.read_text(encoding="utf-8"))
        document_name = path.name
        document_type = metadata.get("document_type", "unknown document")
        document_id = metadata.get("document_id", path.stem)
        for section_number, (section, content) in enumerate(_sections(body), start=1):
            for chunk_number, text in enumerate(_split_text(content, chunk_size, overlap), start=1):
                yield _MarkdownChunk(
                    text=text,
                    document_name=document_name,
                    section=section,
                    document_type=document_type,
                    chunk_id=f"{document_id}:{section_number}:{chunk_number}",
                )


def _split_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    _, front_matter, body = text.split("---\n", 2)
    metadata: dict[str, str] = {}
    for line in front_matter.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip().strip('"')
    return metadata, body


def _sections(markdown: str) -> Iterable[tuple[str, str]]:
    """Yield content grouped by headings, retaining the nearest useful section name."""

    heading = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
    matches = list(heading.finditer(markdown))
    if not matches:
        yield "Document", markdown.strip()
        return
    for index, match in enumerate(matches):
        level = len(match.group(1))
        if level == 1:
            continue  # The H1 is document title; H2 sections carry retrieval provenance.
        content_start = match.end()
        content_end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        content = markdown[content_start:content_end].strip()
        if content:
            yield match.group(2), content


def _split_text(text: str, chunk_size: int, overlap: int) -> Iterable[str]:
    """Split long sections on word boundaries with a small textual overlap."""

    words = text.split()
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        yield " ".join(words[start:end])
        if end == len(words):
            return
        start = end - overlap
