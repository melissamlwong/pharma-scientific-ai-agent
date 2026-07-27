# Proposed folder structure

```text
pharma-scientific-ai-agent/
├── README.md
├── pyproject.toml                 # dependencies, test, and lint configuration
├── Dockerfile                     # reproducible local application image
├── docker-compose.yml             # local app orchestration; no deployment definition
├── .env.example                   # model names and local settings; no secrets
├── .gitignore                     # ignores storage/, uploads/, .env, and caches
├── ci.yml                         # visible CI definition: dependency install, tests, lint
├── docs/
│   ├── architecture.md
│   ├── decisions.md
│   ├── implementation_plan.md
│   ├── roadmap.md
│   ├── folder_structure.md
│   ├── assets/
│   │   ├── architecture.png
│   │   └── architecture.svg
│   └── demo_script.md
├── streamlit_ui/
│   └── app.py                     # Streamlit entry point and presentation
├── agent/
│   └── agent.py                   # LangGraph state, routes, and synthesis
├── rag/
│   └── rag.py                     # document ingestion and cited retrieval
├── mcp/
│   └── mcp_server.py              # FastMCP stdio tools and Pandas analysis
├── config.py                      # model, paths, retrieval, and safety limits
├── data/
│   ├── structured/                # synthetic batch, QC, lab, deviation CSVs
│   └── knowledge_base/            # synthetic SOPs, protocols, dictionaries
├── storage/                       # gitignored Chroma index/runtime cache
└── tests/
    ├── test_agent.py
    ├── test_rag.py
    └── test_mcp_server.py
```

## Boundary rules

- `streamlit_ui/app.py` assembles the Streamlit experience and does not implement retrieval or analysis internals.
- `agent/agent.py` decides how to gather and combine evidence; it does not load files directly.
- `rag/rag.py` owns ingestion/retrieval and the provenance it returns.
- `mcp/mcp_server.py` owns FastMCP tools, Pandas operations, and validation of dataset/column/filter parameters.
- `config.py` keeps models and limits out of business logic.
- `data/` contains only small, non-sensitive synthetic inputs; runtime uploads and indexes stay ignored.
- `tests/` verify every boundary before the modules are integrated.

The layout is deliberately shallow: one folder and one main module per major capability. When a capability grows, split only that module into additional files within its existing folder while retaining its public data contract.
