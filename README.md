# Pharma Scientific AI Agent

Pharma Scientific AI Agent is a local AI assistant for healthcare and life-sciences data analysis. It combines synthetic manufacturing, QC, laboratory, and deviation CSV data with retrieval from synthetic SOPs, protocols, and data dictionaries to produce source-grounded findings, charts, and scientific summaries.

The application runs locally with Streamlit, LangGraph, Ollama, Chroma, FastMCP, Pandas, and Plotly or Matplotlib. It is designed to make the evidence path visible: users can inspect sources, tool inputs, data summaries, and chart provenance alongside each response.

> Status: design complete; implementation will be built and reviewed module by module. This repository intentionally contains no application code yet.

## What it does

- Analyses selected synthetic CSV datasets for batch, QC, laboratory, and deviation questions.
- Retrieves relevant sections from synthetic SOPs, protocols, data dictionaries, and investigation guidance.
- Combines structured analysis and retrieved documents when a question needs both sources of evidence.
- Produces deterministic Plotly or Matplotlib charts from structured FastMCP tool output.
- Presents citations, tool-result summaries, route, assumptions, and limitations with the final response.

## Architecture

![Architecture of Pharma Scientific AI Agent](docs/assets/architecture.png)

Streamlit provides the local interface. LangGraph selects a direct-response, retrieval, analysis, or combined route. Ollama supplies local chat and embedding interfaces; **DeepSeek-R1 is the default tested chat model**, while the implementation remains model-agnostic through configuration. Chroma provides document retrieval. A local FastMCP server over stdio exposes bounded Pandas analysis tools, and Plotly or Matplotlib renders charts from returned structured data.

See [architecture.md](docs/architecture.md) for the component responsibilities, evidence flow, safety boundaries, and extension seams.

## How it works

```text
Question + selected synthetic datasets
                 |
                 v
      LangGraph route decision
        /          |            \\
      RAG     FastMCP analysis   Direct response
        \\          |            /
                 v
       Evidence-based synthesis
                 |
                 v
Finding + citations + chart + trace
```

### Document retrieval

Synthetic SOPs, protocols, batch-record guidance, and data dictionaries are ingested into a local Chroma collection. Retrieved chunks retain document, section, and type metadata so the response can cite the supplied evidence.

### Structured analysis

LangGraph calls a local **FastMCP** server over stdio for data questions. Its read-only, parameterised Pandas tools profile and aggregate only the selected synthetic CSV datasets, then return bounded summaries and chart-ready data. The application does not execute model-generated code or permit arbitrary file access.

### Combined evidence

For deviation or investigation questions, the assistant retrieves relevant procedure text and analyses the related batch, QC, or laboratory data before synthesising a response. It labels observations, assumptions, limitations, and suggested follow-up rather than asserting a validated root cause.

## Example scenarios

- Compare yield, cycle time, and selected process parameters across synthetic batches.
- Identify and visualise an atypical QC assay, impurity, or stability trend.
- Summarise synthetic laboratory samples, instrument runs, or test turnaround times.
- Retrieve a relevant synthetic SOP/protocol section and its acceptance criteria.
- Combine a synthetic deviation record, data trend, and procedure to identify evidence-backed follow-up questions.
- Produce a concise draft scientific summary with citations and known limitations.

## Synthetic data limitations

All datasets and documents are fictional, small, and intentionally inspectable. They demonstrate data/RAG/tool workflows only; they do not represent real manufacturing processes, clinical decisions, validated methods, or regulatory records.

The application must not be used for patient care, batch release, GMP quality decisions, regulated reporting, or analysis of real patient, product, or proprietary data. A real implementation would require governed source systems, validated data pipelines, domain review, and formal validation.

## Life-sciences considerations

This MVP models useful boundaries but is not a validated GxP system.

- Inputs and outputs are synthetic and for demonstration only.
- FastMCP tools are local, read-only, request-scoped, and return bounded results.
- Citations and tool-result summaries provide evidence traceability; hidden reasoning is not displayed.
- A production system would need intended-use definition, access control, audit trail, data lineage, electronic-record controls, change control, model evaluation, and computer-system validation appropriate to its regulated context.
- Outputs require qualified scientific and quality review.

## Technology choices

| Area | Choice | Purpose |
| --- | --- | --- |
| Interface | Streamlit | Local question, evidence, and chart experience |
| Workflow | LangGraph | Explicit routing and state |
| Local models | Ollama; DeepSeek-R1 default tested model | Configurable local chat and embeddings |
| Retrieval | Chroma + local embeddings | Document/section provenance |
| Tool boundary | FastMCP over local stdio | Controlled, portable data tools |
| Analysis | Pandas | Transparent analysis of small synthetic CSV datasets |
| Visualisation | Plotly or Matplotlib | Deterministic charts from structured results |

## Project structure

```text
pharma-scientific-ai-agent/
├── README.md
├── ci.yml                       # visible CI definition; see note below
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
├── docs/
│   ├── architecture.md
│   ├── decisions.md
│   ├── implementation_plan.md
│   ├── roadmap.md
│   ├── folder_structure.md
│   ├── demo_script.md
│   └── assets/
│       ├── architecture.png
│       └── architecture.svg
├── streamlit_ui/
│   └── app.py
├── agent/
│   └── agent.py
├── rag/
│   └── rag.py
├── mcp/
│   └── mcp_server.py
├── config.py
├── data/
│   ├── structured/               # synthetic batch, QC, lab, deviation CSVs
│   └── knowledge_base/           # synthetic SOPs, protocols, dictionaries
├── storage/                      # ignored local Chroma index/cache
└── tests/
    ├── test_agent.py
    ├── test_rag.py
    └── test_mcp_server.py
```

`storage/`, runtime uploads, local model artefacts, and `.env` should be ignored by Git. Docker files are for reproducible local packaging, not deployment.

> GitHub Actions only discovers executable workflows under `.github/workflows/`. The root `ci.yml` is intentionally visible in this proposed layout; when CI is implemented, its executable copy must remain at `.github/workflows/ci.yml` (or be generated there) for GitHub to run it.

## Documentation

- [Architecture](docs/architecture.md)
- [Implementation plan](docs/implementation_plan.md)
- [Decisions and trade-offs](docs/decisions.md)
- [Roadmap](docs/roadmap.md)
- [Folder structure](docs/folder_structure.md)

## Next step

Create synthetic batch/QC/lab CSVs and a small synthetic knowledge pack, then establish the Streamlit/Ollama baseline. Build and test RAG and FastMCP independently before integrating them in the LangGraph workflow.
