"""Direct document-only acceptance test for the RAG boundary."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

chromadb = pytest.importorskip("chromadb")
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from config import Settings
from rag.rag import ensure_index_initialized, ingest_markdown_documents, retrieve


class KeywordEmbedding(EmbeddingFunction[Documents]):
    """Small deterministic embedding substitute; avoids a running Ollama service in tests."""

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors: list[list[float]] = []
        for text in input:
            tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
            vector = [
                5.0 if "enhanced" in tokens else 0.0,
                4.0 if {"decision", "decide", "disposition"} & tokens else 0.0,
                2.0 if "quality" in tokens else 0.0,
                2.0 if "potency" in tokens else 0.0,
                2.0 if {"in", "specification"} <= tokens else 0.0,
                1.0 if "review" in tokens else 0.0,
                1.0 if "authorize" in tokens else 0.0,
            ]
            magnitude = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / magnitude for value in vector])
        return vectors

    @staticmethod
    def name() -> str:
        return "test_keyword"

    @staticmethod
    def build_from_config(config: dict[str, str]) -> KeywordEmbedding:
        return KeywordEmbedding()

    def get_config(self) -> dict[str, str]:
        return {}


def test_document_only_acceptance_question_returns_cited_sop_sections(tmp_path: Path) -> None:
    app_settings = Settings(chroma_dir=tmp_path / "chroma", retrieval_count=4)
    embeddings = KeywordEmbedding()
    ingestion = ingest_markdown_documents(app_settings=app_settings, embedding_function=embeddings)

    evidence = retrieve(
        "According to the QC result-review SOP, when must an in-specification potency "
        "result receive enhanced review, and what decision does that review not authorize?",
        app_settings=app_settings,
        embedding_function=embeddings,
    )

    assert ingestion.document_count == 4
    assert {chunk.section for chunk in evidence} >= {
        "Escalation threshold",
        "Batch disposition boundary",
    }
    assert all(chunk.citation.startswith("[") and chunk.citation.endswith("]") for chunk in evidence)
    assert any("within 1.0 percentage point" in chunk.text for chunk in evidence)
    assert any("Only Quality Assurance may decide batch disposition" in chunk.text for chunk in evidence)


def test_index_initialization_is_idempotent(tmp_path: Path) -> None:
    app_settings = Settings(chroma_dir=tmp_path / "chroma")
    embeddings = KeywordEmbedding()

    created = ensure_index_initialized(
        app_settings=app_settings,
        embedding_function=embeddings,
    )
    unchanged = ensure_index_initialized(
        app_settings=app_settings,
        embedding_function=embeddings,
    )

    assert created is not None
    assert created.document_count == 4
    assert created.chunk_count == 14
    assert unchanged is None
