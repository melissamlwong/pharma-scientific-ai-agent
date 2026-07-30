"""Local Streamlit shell for the synthetic life-sciences demonstration."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import plotly.express as px
import streamlit as st
from plotly.graph_objects import Figure

# `streamlit run streamlit_ui/app.py` adds this file's directory, not the root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import AgentState, build_graph, run_agent
from config import settings

SYNTHETIC_NOTICE = (
    "Synthetic demonstration only. Do not use for patient care, batch release, "
    "or regulated quality decisions."
)
LOGGER = logging.getLogger(__name__)
SUPPORTED_CHART_TYPES = frozenset({"bar", "line"})


def ollama_request(path: str, payload: dict[str, Any] | None = None) -> Any:
    """Make a small request to the local Ollama HTTP API."""

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(
        f"{settings.ollama_host.rstrip('/')}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    with urlopen(request, timeout=settings.ollama_timeout_seconds) as response:
        return json.loads(response.read().decode("utf-8"))


def available_models() -> tuple[list[str], str | None]:
    """Return local models and a concise connection error, if any."""

    try:
        response = ollama_request("/api/tags")
        return [model["name"] for model in response.get("models", [])], None
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
        return [], str(error)


def render_uploads() -> None:
    """Show request-scoped upload metadata without writing user files to disk."""

    uploads = st.file_uploader(
        "Upload CSV or document files for this session",
        type=["csv", "md", "txt", "pdf"],
        accept_multiple_files=True,
        help="Uploads are not saved or analysed by this baseline shell.",
    )
    if not uploads:
        return

    st.caption("Session-only uploads; retrieval and analysis are added in later tasks.")
    for upload in uploads:
        st.write(f"{upload.name} — {upload.size:,} bytes")
        if upload.name.lower().endswith(".csv"):
            try:
                preview = pd.read_csv(upload, nrows=5)
                st.dataframe(preview, use_container_width=True, hide_index=True)
            except (UnicodeDecodeError, pd.errors.ParserError) as error:
                st.warning(f"CSV preview unavailable: {error}")


def invoke_agent(question: str, datasets: list[str], model: str) -> AgentState:
    """Run a fresh graph request without passing Streamlit chat history."""

    graph = build_graph(app_settings=replace(settings, chat_model=model))
    return asyncio.run(run_agent(question, datasets, graph=graph))


def validate_request(question: str, model: str, installed_models: list[str]) -> str | None:
    """Return a concise user-facing validation error, if present."""

    if not question.strip():
        return "Enter a question before submitting."
    if not model.strip():
        return "Enter the name of an installed Ollama chat model."
    if model not in installed_models:
        return f"The configured model `{model}` is not installed in Ollama."
    return None


def build_chart_figure(chart_data: dict[str, Any]) -> Figure:
    """Build one deterministic figure from the bounded FastMCP chart contract."""

    chart_type = chart_data.get("chart_type")
    x_column = chart_data.get("x_column")
    group_by = chart_data.get("group_by")
    rows = chart_data.get("rows")
    if chart_type not in SUPPORTED_CHART_TYPES:
        raise ValueError("Unsupported chart type returned by the analysis tool.")
    if not isinstance(x_column, str) or not x_column:
        raise ValueError("Chart data is missing its x-axis column.")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Chart data contains no rows to render.")

    frame = pd.DataFrame(rows)
    required_columns = {x_column, "value"}
    if group_by:
        required_columns.add(group_by)
    if missing := required_columns - set(frame.columns):
        raise ValueError(f"Chart data is missing required columns: {', '.join(sorted(missing))}.")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    if frame["value"].isna().all():
        raise ValueError("Chart data contains no numeric values.")

    labels = {
        x_column: x_column.replace("_", " ").title(),
        "value": str(chart_data.get("y_metric", "value")).replace("_", " ").title(),
    }
    common = {
        "data_frame": frame,
        "x": x_column,
        "y": "value",
        "color": group_by,
        "labels": labels,
    }
    figure = px.line(**common, markers=True) if chart_type == "line" else px.bar(**common)
    figure.update_layout(
        title=None,
        legend_title_text=group_by.replace("_", " ").title() if group_by else None,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
    )
    return figure


def summarize_tool_result(result: dict[str, Any]) -> str:
    """Describe a bounded tool result without dumping it into the main view."""

    if groups := result.get("groups"):
        return f"Returned {len(groups)} grouped value(s)."
    if rows := result.get("rows"):
        return f"Prepared {len(rows)} chart row(s)."
    if "row_count" in result:
        return (
            f"Summarized {result['row_count']} row(s); "
            f"{result.get('non_null_count', 0)} non-null value(s)."
        )
    if "columns" in result:
        return f"Described {len(result['columns'])} column(s)."
    return f"Returned {len(result)} structured field(s)."


def is_unsupported_result(result: AgentState) -> bool:
    """Identify an explicit unsupported/ambiguous request state."""

    prefixes = ("Unsupported ", "Ambiguous dataset:")
    return any(limitation.startswith(prefixes) for limitation in result.get("limitations", []))


def generation_failure_message(result: AgentState) -> str | None:
    """Return a safe UI explanation for an evidence-only generation fallback."""

    messages = {
        "Generation service unavailable:": (
            "The local Ollama service could not be reached. Retrieved evidence is shown "
            "without model interpretation."
        ),
        "Generation model missing:": (
            "The selected Ollama model is not installed. Retrieved evidence is shown "
            "without model interpretation."
        ),
        "Generation timeout:": (
            "The local model took too long to answer. Retrieved evidence is shown "
            "without model interpretation."
        ),
        "Generation failure:": (
            "The local model could not generate an answer. Retrieved evidence is shown "
            "without model interpretation."
        ),
    }
    for limitation in result.get("limitations", []):
        for prefix, message in messages.items():
            if limitation.startswith(prefix):
                return message
    return None


def has_evidence(result: AgentState | None) -> bool:
    """Return whether cited retrieval or FastMCP provenance is available."""

    return bool(
        result
        and (result.get("retrieval_evidence") or result.get("analysis_result"))
    )


def has_chart(result: AgentState | None) -> bool:
    """Return whether the response contains chart-ready structured rows."""

    chart_data = result.get("chart_data") if result else None
    return bool(chart_data and chart_data.get("rows"))


def render_evidence(result: AgentState) -> None:
    """Render citations and transparent FastMCP tool provenance."""

    st.subheader("Evidence and tool usage")
    st.markdown(f"**Selected route:** `{result['route']}`")
    citations = result["retrieval_evidence"]
    if citations:
        st.markdown("**Source citations**")
        for index, item in enumerate(citations, start=1):
            with st.expander(f"{index}. {item['citation']}"):
                st.write(item["text"])
                st.caption(
                    f"Document type: {item['document_type']} · Chunk: {item['chunk_id']}"
                )

    analysis = result["analysis_result"]
    if analysis:
        st.markdown("**FastMCP tool calls**")
        for index, item in enumerate(analysis, start=1):
            dataset_id = item["arguments"].get("dataset_id", "unknown")
            st.markdown(
                f"{index}. `{item['tool']}` on `{dataset_id}` — "
                f"{summarize_tool_result(item['result'])}"
            )
            with st.expander(f"Parameters and bounded result · call {index}"):
                st.markdown("**Parameters**")
                st.json(item["arguments"])
                st.markdown("**Structured result**")
                st.json(item["result"])

    if result.get("limitations"):
        st.markdown("**Limitations**")
        for limitation in result["limitations"]:
            st.caption(f"• {limitation}")

    with st.expander("Workflow trace"):
        st.caption("Public execution events only; hidden model reasoning is never displayed.")
        for event in result["trace"]:
            st.markdown(
                f"`{event['status']}` **{event['node']}** — {event['detail']}"
            )


def render_chart_data(result: AgentState) -> None:
    """Render a deterministic chart and its structured provenance."""

    st.subheader("Chart")
    chart_data = result["chart_data"]
    assert chart_data is not None  # Guarded by has_chart before rendering.
    rows = chart_data.get("rows", [])
    st.caption(
        "Provenance: FastMCP `build_chart_data` structured result · "
        f"Dataset: `{chart_data.get('dataset_id', 'unknown')}` · "
        f"Type: `{chart_data.get('chart_type', 'unknown')}` · "
        f"X: `{chart_data.get('x_column', 'unknown')}` · "
        f"Y: `{chart_data.get('y_metric', 'unknown')}` · "
        f"Aggregation: `{chart_data.get('aggregation', 'unknown')}`"
    )
    try:
        st.plotly_chart(build_chart_figure(chart_data), use_container_width=True)
    except ValueError as error:
        st.warning(f"Chart unavailable: {error}")
    with st.expander(f"Chart source data ({len(rows)} row(s))"):
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_result_panels(result: AgentState) -> None:
    """Render only the panels attached to one assistant response."""

    evidence_available = has_evidence(result)
    chart_available = has_chart(result)
    if evidence_available and chart_available:
        evidence_column, chart_column = st.columns(2)
        with evidence_column:
            render_evidence(result)
        with chart_column:
            render_chart_data(result)
    elif evidence_available:
        render_evidence(result)
    elif chart_available:
        render_chart_data(result)


def main() -> None:
    """Render the local evidence and analysis application."""

    st.set_page_config(page_title="Pharma Scientific AI Agent", layout="wide")
    st.title("Pharma Scientific AI Agent")
    st.warning(SYNTHETIC_NOTICE, icon="⚠️")

    with st.sidebar:
        st.header("AI Model")
        models, connection_error = available_models()
        model = st.text_input("Model", value=settings.chat_model)
        model_connected = not connection_error and model in models
        st.markdown("✓ Connected" if model_connected else "✗ Disconnected")

        with st.expander("Advanced"):
            st.caption(f"Host: {settings.ollama_host}")
            st.caption(f"Request timeout: {settings.ollama_timeout_seconds}s")
            st.caption(f"Available models: {len(models)}")
            if connection_error:
                st.error("Ollama service is unavailable.")
                st.code("ollama serve\nollama pull deepseek-r1:latest", language="bash")
            elif model not in models:
                st.warning(f"`{model}` is not installed.")
            else:
                st.caption(f"`{model}` is installed and available.")

        st.header("Synthetic datasets")
        dataset_names = sorted(path.name for path in settings.structured_data_dir.glob("*.csv"))
        selected_datasets = st.multiselect(
            "Select included datasets", dataset_names, default=dataset_names
        )
        render_uploads()

    question = st.chat_input("Ask a question about the synthetic demonstration")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("result"):
                render_result_panels(message["result"])

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        result = None
        with st.chat_message("assistant"):
            validation_error = (
                None
                if connection_error
                else validate_request(question, model, models)
            )
            if connection_error:
                answer = (
                    "I cannot contact the local Ollama service. Start Ollama and install "
                    f"`{model}`, then retry."
                )
                st.error(answer)
            elif validation_error:
                answer = validation_error
                st.warning(answer)
            else:
                try:
                    result = invoke_agent(question, selected_datasets, model)
                    answer = result["response"]
                    if is_unsupported_result(result):
                        st.warning("This question is unsupported by the bounded demonstration.")
                    if generation_message := generation_failure_message(result):
                        st.warning(generation_message)
                except Exception:
                    LOGGER.exception("Fresh agent invocation failed")
                    answer = (
                        "The agent request could not complete. Check the local Ollama, "
                        "Chroma, and MCP services, then retry."
                    )
                    st.error(answer)
            st.markdown(answer)
            if result:
                render_result_panels(result)
        assistant_message = {"role": "assistant", "content": answer}
        if result:
            assistant_message["result"] = result
        st.session_state.messages.append(assistant_message)

    if not st.session_state.messages:
        st.info(
            "No question submitted yet. Select synthetic datasets, then ask about the "
            "documents, a supported numeric metric, or a chart."
        )

if __name__ == "__main__":
    main()
