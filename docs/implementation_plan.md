# Implementation plan

## Outcome

The repository will run a local Streamlit AI assistant for healthcare and life-sciences data analysis. It will answer questions by combining cited retrieval from synthetic SOP/protocol documents with safe FastMCP/Pandas analysis of synthetic batch, QC, and laboratory CSV data, then generate a deterministic chart where useful.

## Implementation principles

- Build one focused module per major capability and test it before integrating it.
- Prefer explicit data contracts and small functions over framework-specific abstraction.
- Keep each boundary replaceable: model, vector store, data source, visualisation library, and MCP tool catalogue.
- Keep all demo data synthetic and all analysis tools read-only.
- Add capability only when it supports a visible analysis workflow.

## Build order

### 1. Define the demonstration workflow

- Create small synthetic datasets for batches, QC measurements, laboratory results, and deviations.
- Create a synthetic knowledge pack: SOP excerpts, analytical protocol, data dictionary, and deviation-investigation guidance.
- Define 5 representative demo (acceptance) questions covering:
  - document-only retrieval,
  - data-only analysis,
  - combined document + data reasoning,
  - chart generation,
  - report summarization.
  - For each question, document the expected evidence, expected answer characteristics, and known limitations.

**Exit criterion:** the versioned synthetic datasets, knowledge pack, and demo questions tell a coherent, inspectable life-sciences story and cover representative document, data, and combined analysis scenarios.

### 2. Establish the local application baseline

- Add the Streamlit shell with a question field, dataset selector, evidence area, and chart area.
- Add `config.py` for paths, Ollama model names, retrieval count, and result limits.
- Verify that Ollama is available. Test DeepSeek-R1 as the default configuration, but keep model selection configurable.
- Add the minimal dependency configuration, Dockerfile, Docker Compose definition, and CI workflow skeleton.

**Exit criterion:** the Streamlit application starts, connects to Ollama, reports model availability, supports chat interactions, and allows users to upload CSV and document files for analysis.

### 3. Build `rag/rag.py` independently

- Implement explicit ingestion of synthetic Markdown documents into Chroma using local embeddings.
- Implement retrieval that returns chunk text plus document name, section, and type metadata.
- Define a consistent source-citation format.
- Test the document-only acceptance question without LangGraph.

**Exit criterion:** retrieval returns the expected SOP/protocol evidence with visible citations.

### 4. Build `mcp/mcp_server.py` independently

- Implement a FastMCP server over local stdio.
- Expose narrow Pandas operations such as dataset description, metric summary, group comparison, and chart-data preparation.
- Validate dataset identifiers, columns, filters, groupings, and output size; reject arbitrary paths and code.
- Add a direct MCP client smoke test before the agent calls the server.

**Exit criterion:** a direct client can analyse synthetic QC/batch data and return structured analysis results and chart-ready data without an LLM.

### 5. Build `agent/agent.py` and integrate evidence

- Define typed LangGraph state: question, selected datasets, route, retrieval evidence, analysis result, chart data, trace, and response.
- Implement and validate the four routes in `architecture.md`.
- Connect RAG and FastMCP nodes; synthesis receives only collected evidence, never unrestricted raw files.
- Add failure handling with a clear user-facing fallback and at most one recoverable retry.

**Exit criterion:** document-only, data-only, and combined questions reach the expected evidence path and clearly state limitations.

### 6. Add deterministic visualisation and presentation

- Render Plotly or Matplotlib charts from FastMCP-provided structured data, not model-generated plotting code.
- Show source citations, tool parameters/result summaries, selected route, and an expandable trace.
- Add empty, missing-model, invalid-input, and unsupported-question states.

**Exit criterion:** the UI clearly presents retrieved evidence, tool usage, chart provenance, and concise explanations so a reviewer can understand how each answer was produced.

### 7. Verify the repository story

- Add tests for RAG, FastMCP validation, agent routing, and one end-to-end canned scenario.
- Add linting and a minimal GitHub Actions workflow that installs dependencies, runs tests, and runs the linter only.
- Verify Dockerfile/Docker Compose documentation for reproducible local packaging; do not add deployment automation.
- Rehearse the README example scenarios and confirm that every documented command works.

**Exit criterion:** the project is locally reproducible, the core capabilities have tests, and the README explains boundaries honestly. CI passes successfully.


## Definition of done

- Synthetic life-sciences data and documents are clearly labelled and versioned.
- Document answers cite the relevant SOP/protocol source.
- Data answers show a bounded FastMCP result summary; chart answers show chart provenance.
- At least one question combines RAG and structured analysis without claiming a validated conclusion.
- FastMCP runs locally over stdio and is exercised by a direct test and the agent workflow.
- Docker and CI support reproducible development only; neither performs deployment.

## Scope discipline

Keep Markdown-only ingestion, a small fixed data catalogue, one chart type, and parameterised tools until the integrated path is reliable. Defer PDF parsing, broad freeform querying, multiple visualisation styles, and enterprise integrations. Preserve citations, FastMCP validation, tests, and the trace: they make the architecture credible.
