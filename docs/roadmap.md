# Roadmap

## MVP

Deliver a local, inspectable AI Manufacturing and Scientific Data Assistant using only synthetic life-sciences inputs.

- Streamlit UI, model-agnostic Ollama client, and DeepSeek-R1 as the default tested configuration.
- LangGraph workflow with document, data, combined, and direct-response routes.
- Chroma RAG over synthetic SOPs, protocols, data dictionaries, and deviation guidance.
- FastMCP local-stdio server with read-only Pandas tools for batch, QC, laboratory, and deviation data.
- Plotly or Matplotlib chart from structured analysis output.
- Citations, tool trace, tests, linting, Docker packaging files, and CI for install/test/lint only.

**Success signal:** a reviewer can run a realistic synthetic deviation or trend-review scenario, inspect its sources and tools, and understand its limitations.

## Next

Improve reliability and analysis depth once the MVP works end to end.

- Add evaluation cases for routes, citations, tool parameters, charts, and limitation statements.
- Support additional synthetic knowledge packs and a second life-sciences scenario.
- Add carefully scoped follow-up questions within one session.
- Improve document ingestion with synthetic PDFs and duplicate/version handling.
- Add a structured scientific-report export clearly marked as a draft for human review.

## Future

Design—not build—a governed enterprise version for an appropriate intended use.

- Introduce controlled adapters for LIMS, MES, QMS, ELN, or governed document systems.
- Add identity, authorisation, audit trail, data lineage, secrets management, and tenant isolation.
- Establish model/tool evaluation, change control, monitoring, and validation activities appropriate to the regulated use case.
- Deploy services in an approved environment only after security, quality, and validation requirements are defined.

Do not add multi-agent orchestration or a broad connector catalogue without a specific workflow, measurable benefit, and validation strategy.
