"""One offline canned scenario spanning routing, RAG, analysis, and synthesis."""

from __future__ import annotations

import asyncio
import importlib.util
import math
import re
from pathlib import Path
from typing import Any

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from agent.agent import build_graph, initial_state
from config import PROJECT_ROOT, Settings
from rag.rag import ingest_markdown_documents, retrieve


class KeywordEmbedding(EmbeddingFunction[Documents]):
    """Deterministic test embedding that keeps the end-to-end test offline."""

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        vocabulary = ("potency", "review", "quality", "disposition", "batch", "specification")
        for text in input:
            tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
            vector = [float(term in tokens) for term in vocabulary]
            magnitude = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / magnitude for value in vector])
        return vectors

    @staticmethod
    def name() -> str:
        return "e2e_keyword"

    @staticmethod
    def build_from_config(config: dict[str, str]) -> KeywordEmbedding:
        return KeywordEmbedding()

    def get_config(self) -> dict[str, str]:
        return {}


def _load_mcp_server() -> Any:
    spec = importlib.util.spec_from_file_location(
        "e2e_mcp_server", PROJECT_ROOT / "mcp" / "mcp_server.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canned_combined_scenario_uses_cited_documents_and_bounded_data(
    tmp_path: Path,
) -> None:
    app_settings = Settings(chroma_dir=tmp_path / "chroma", retrieval_count=4)
    embeddings = KeywordEmbedding()
    ingest_markdown_documents(app_settings=app_settings, embedding_function=embeddings)
    server = _load_mcp_server()

    async def call_mcp(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return getattr(server, tool).fn(**arguments)

    def synthesize(question, documents, analysis, limitations):
        assert question
        assert documents and all(item["citation"] for item in documents)
        assert analysis and analysis[0]["tool"] == "compare_groups"
        return (
            "The synthetic potency results should be reviewed against the cited procedure. "
            "Limitations: this evidence does not establish root cause or batch disposition."
        )

    graph = build_graph(
        route_selector=lambda _question, _datasets: "retrieve_and_analyze",
        retriever=lambda question: retrieve(
            question,
            app_settings=app_settings,
            embedding_function=embeddings,
        ),
        mcp_caller=call_mcp,
        synthesizer=synthesize,
    )
    state = asyncio.run(
        graph.ainvoke(
            initial_state(
                "According to the QC SOP, compare average potency by batch.",
                ["qc_measurements"],
            )
        )
    )

    assert state["route"] == "retrieve_and_analyze"
    assert state["retrieval_evidence"]
    assert state["analysis_result"][0]["result"]["groups"] == [
        {"batch_id": "LC-2401", "value": 100.4},
        {"batch_id": "LC-2402", "value": 99.8},
        {"batch_id": "LC-2403", "value": 95.6},
    ]
    assert [event["node"] for event in state["trace"]] == [
        "classify_and_route",
        "retrieve_documents",
        "analyze_data",
        "synthesize_answer",
        "render_chart",
    ]
    assert "does not establish root cause" in state["response"]
