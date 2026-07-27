# Architecture

## Executive summary

This MVP is a **local AI assistant for healthcare and life-sciences data analysis**. It combines retrieval from synthetic SOPs and protocols with analysis of synthetic manufacturing, QC, and laboratory CSV data. Streamlit is the UI, LangGraph coordinates a bounded workflow, Ollama provides a model-agnostic local inference interface, Chroma supports RAG, FastMCP provides a local stdio tool boundary, Pandas analyses structured data, and Plotly or Matplotlib renders charts.

The architecture intentionally favours a single, explicit agent workflow over a multi-agent system. Each capability is independent, testable, and replaceable; the graph integrates them only after they work in isolation.

![Architecture diagram](assets/architecture.png)

## Scope

### In scope

- Questions over a curated set of synthetic Markdown/PDF SOPs, protocols, data dictionaries, and deviation guidance.
- Analysis of one or more selected synthetic CSVs (for example batch, QC, or laboratory data) using Pandas: schema/profile, filtered summaries, grouped trends, and anomaly-oriented comparisons.
- A LangGraph workflow that routes to retrieval, analysis, or both before synthesis.
- A local **FastMCP** server over stdio with read-only, bounded data-analysis tools.
- Deterministic Plotly or Matplotlib charts created from structured tool output.
- Citations, tool trace, explicit assumptions, and clear limitations in the UI.

### Explicitly out of scope

- Patient care, batch release, real quality decisions, clinical advice, or use with real regulated data.
- Autonomous multi-agent delegation, background jobs, authentication, cloud deployment, and write-capable tools.
- Arbitrary shell or filesystem access, unrestricted code execution, and persistent cross-user memory.
- Production-grade audit trails, validation, security hardening, and integrations with enterprise LIMS, MES, QMS, or ELN systems.

## Components and responsibilities

| Component | Technology | Responsibility |
| --- | --- | --- |
| User interface | Streamlit | Select synthetic datasets, submit a scientific/manufacturing question, and display answer, citations, chart, and trace. |
| Orchestrator | LangGraph | Holds typed request state and routes among direct response, retrieval, analysis, and combined evidence gathering. |
| Local LLM | Ollama; DeepSeek-R1 is the default tested model | Selects/validates a route, interprets supplied evidence, and writes the final response. The model is configurable. |
| Retrieval service | Chroma + local embedding model | Retrieves relevant SOP/protocol/document chunks with source metadata. |
| MCP data server | FastMCP via local stdio | Exposes approved, read-only analysis tools as a separate local process. |
| Analysis and charts | Pandas + Plotly or Matplotlib | Profiles/aggregates selected synthetic CSVs and renders a chart from structured results. |
| Local files | `data/`, `storage/` | Holds versioned synthetic inputs and disposable local indexes/runtime artefacts. |

## End-to-end workflow

1. The user selects relevant synthetic data sources (for example batch records and QC results) and asks a question in Streamlit.
2. Streamlit creates a fresh LangGraph state containing the question, dataset references, messages, evidence, tool trace, chart specification, and final response.
3. The router requests a structured route: `answer`, `retrieve`, `analyze`, or `retrieve_and_analyze`.
4. For document questions, the RAG node retrieves a small set of Chroma chunks with source, section, and chunk metadata.
5. For data questions, the analysis node calls the local FastMCP server. FastMCP invokes Pandas only on the request-selected synthetic CSVs and returns bounded, serialisable summaries.
6. For a combined question, both evidence paths complete before synthesis; the chart node uses returned data rather than model-generated plotting code.
7. The synthesis node receives the question and the collected evidence, produces a source-grounded response, and labels observations, assumptions, limitations, and suggested follow-up.
8. Streamlit renders the answer, citations, compact data table/chart, and expandable trace. It never renders hidden reasoning.

## LangGraph shape

```text
START
  -> classify_and_route
       -> retrieve_documents -------+
       -> analyze_data (FastMCP) ---+-> synthesize_answer -> render_chart -> END
       -> direct_answer ------------+
```

`retrieve_and_analyze` invokes both evidence paths before synthesis. The graph remains small and deterministic: there is no unconstrained tool loop. A single retry is permitted only for a recoverable validation or connection error.

## FastMCP contract

FastMCP demonstrates a portable tool boundary while keeping the MVP local and simple.

- Transport: local `stdio`; no listening port or external credentials.
- Server: a separate `mcp/mcp_server.py` process implemented with FastMCP and launched by the application.
- Tools: `list_datasets`, `describe_dataset`, `summarize_metric`, `compare_groups`, and `build_chart_data` (the final names can remain small and domain-oriented).
- Inputs: dataset identifier from an allowlist plus validated metric/filter/group parameters; no arbitrary file path or code input.
- Outputs: JSON-serialisable, row-limited summaries and chart-ready data—not raw full datasets.
- Guardrails: only synthetic data sources, request-scoped selection, bounded columns/rows, and no mutation.
- Client: the LangGraph analysis node uses a FastMCP-compatible MCP client/session and converts structured results into graph state.

Use parameterised analysis operations for the MVP rather than freeform model-generated Python or SQL. Surface the tool parameters and result summary in the UI for transparency.

## RAG design

The initial knowledge base should be small and purposeful: synthetic SOPs, analytical protocols, batch-record guidance, deviation procedures, and data dictionaries.

- Ingestion is an explicit operation, separate from normal chat requests.
- Start with Markdown; add representative synthetic PDF documents only when the retrieval path is stable.
- Chunk by headings with modest overlap and preserve document name, section, document type, and chunk ID metadata.
- Use a configurable Ollama embedding model and persistent local Chroma collection.
- Retrieve a small top-k and cite only evidence passed to synthesis.

## Models and local-machine profile

The architecture is model-agnostic behind the Ollama client interface. **DeepSeek-R1 via Ollama is the default tested chat model** for the MVP. Configuration should keep the chat model, embedding model, context limit, and temperature outside the graph logic, so other local models can be tested without changing the workflow.

The target machine is a MacBook Pro with 16 GB RAM. Keep prompt context and tool outputs compact, test the selected quantisation locally, and retain a deterministic route fallback if a model fails structured-output validation.

## Extension seams

- Add new FastMCP tools for another synthetic data domain without changing RAG or UI internals.
- Add a new document source/loader behind `rag/rag.py` without changing agent routing.
- Replace local files with governed integrations only behind explicit adapters and controls.
- Add evaluation, audit, authentication, and validated workflow controls without changing the core evidence contract.

## Design principles

- **Local and synthetic by default:** no real life-sciences data enters the MVP.
- **Evidence before narrative:** responses are grounded in retrieved chunks and/or structured tool output.
- **Bounded autonomy:** explicit routes and narrow FastMCP tools beat unrestricted code/tool generation.
- **Inspectable:** expose citations, tool parameters, result summaries, chart source, and limitations.
- **Modular first:** one focused module per capability now, clear seams for refactoring later.
