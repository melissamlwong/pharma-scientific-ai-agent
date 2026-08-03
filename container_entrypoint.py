"""Initialize disposable container state, then start the Streamlit server."""

from __future__ import annotations

import os

from rag.rag import ensure_index_initialized


def main() -> None:
    """Build a missing RAG index once and replace this process with Streamlit."""

    result = ensure_index_initialized()
    if result:
        print(
            f"Initialized RAG index with {result.chunk_count} chunks "
            f"from {result.document_count} documents.",
            flush=True,
        )
    else:
        print("RAG index already initialized.", flush=True)

    os.execvp(
        "streamlit",
        [
            "streamlit",
            "run",
            "streamlit_ui/app.py",
            "--server.address=0.0.0.0",
            "--server.port=8501",
        ],
    )


if __name__ == "__main__":
    main()
