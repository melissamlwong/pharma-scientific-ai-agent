"""Central configuration for the local demonstration application."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    """Environment-configurable settings with safe local defaults."""

    data_dir: Path = PROJECT_ROOT / "data"
    structured_data_dir: Path = data_dir / "structured"
    knowledge_base_dir: Path = data_dir / "knowledge_base"
    storage_dir: Path = PROJECT_ROOT / "storage"
    chroma_dir: Path = storage_dir / "chroma"
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "synthetic_knowledge_base")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    chat_model: str = os.getenv("OLLAMA_CHAT_MODEL", "deepseek-r1:latest")
    embedding_model: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    ollama_timeout_seconds: int = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
    retrieval_count: int = int(os.getenv("RETRIEVAL_COUNT", "4"))
    rag_chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "900"))
    rag_chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
    result_limit: int = int(os.getenv("RESULT_LIMIT", "50"))


settings = Settings()
