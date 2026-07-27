# Decisions and trade-offs

The original four-column table was too wide for reliable rendering in narrow Markdown views. This two-column format keeps each decision and its rationale together.

| Decision | Choice and rationale |
| --- | --- |
| Use case | **AI assistant for healthcare and life-sciences data analysis.** It combines structured evidence with SOP/protocol context, rather than functioning as a generic dashboard assistant. |
| Data | **Small synthetic batch, QC, lab, and deviation data plus synthetic documents.** They are safe to share, easy to inspect, and suitable for a repeatable portfolio demo; real patient, product, and proprietary data are excluded. |
| Agent architecture | **One LangGraph workflow.** It makes routing and evidence collection explicit, modular, and testable; multi-agent delegation is deferred until a specific workflow needs it. |
| Runtime | **Ollama, fully local.** It keeps the demonstration self-contained and avoids external data transfer; hosted APIs are out of scope for the MVP. |
| Model | **A model-agnostic Ollama adapter; DeepSeek-R1 is the default tested model.** This supports a reasoning-capable default without hard-coding one model throughout the app. |
| UI | **Streamlit.** It provides a fast local interface for controlled dataset selection, evidence, and charts without a separate frontend/API stack. |
| Orchestration | **LangGraph state graph.** It makes state, routes, retries, and test seams visible; an unconstrained agent loop is deferred. |
| RAG and embeddings | **Chroma local persistence with a configurable local Ollama embedding model.** This is sufficient for a small curated corpus and keeps retrieval local; managed vector stores and hosted embeddings are deferred. |
| MCP | **FastMCP server over local stdio.** It demonstrates a real protocol boundary with a concise Python implementation and no open network port; direct function calls or a remote MCP service are not used for the MVP. |
| Analysis and visualisation | **Pandas with Plotly or Matplotlib from structured results.** This is transparent, deterministic, and sufficient for small synthetic CSVs; model-generated plotting code and a larger analytical stack are deferred. |
| Tool safety | **Parameterised, read-only FastMCP tools with bounded outputs.** They limit access to selected synthetic inputs; arbitrary Python, shell, file access, SQL, and write operations are excluded. |
| Transparency | **Show citations, tool inputs/result summaries, chart provenance, and route.** This lets reviewers assess evidence without exposing hidden reasoning. |
| Packaging and CI | **Dockerfile, Docker Compose, and CI for install/test/lint.** They support reproducible development only; a deployment pipeline is excluded. |

## Assumptions to validate early

1. DeepSeek-R1 in the selected Ollama quantisation follows the route/output contract reliably enough for the demo. If it does not, preserve the model-agnostic interface and use deterministic route fallback.
2. The configured embedding model and DeepSeek-R1 can run acceptably on the target laptop when context and result payloads stay compact.
3. Synthetic SOP/protocol text and data can convey a realistic enough investigation workflow without implying regulated use.
4. A small FastMCP tool catalogue is more compelling than several untested tools.
5. Plotly or Matplotlib can render the required chart directly from a bounded serialisable result.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Slow local inference | Keep context/tool output compact, configure model settings centrally, and test the selected quantisation. |
| Fragile structured output | Validate routes/tool parameters and use a deterministic fallback for recoverable cases. |
| Synthetic scenario feels generic | Use domain-specific batch, QC, lab, SOP, protocol, and deviation questions with cited evidence. |
| MCP looks cosmetic | Test FastMCP directly and show its parameters/result summary in the UI trace. |
| Life-sciences claims are overstated | Prominently label inputs and outputs as synthetic/demo-only; state governance and validation gaps. |
| Early design makes refactoring hard | Keep one module per capability and communicate through small typed data contracts. |
