from __future__ import annotations

import asyncio
from typing import Any
from urllib.error import HTTPError

import pytest

from agent.agent import (
    _analysis_plan,
    _evidence_failure_response,
    _generation_failure_limitation,
    _is_unsafe_request,
    _safe_error,
    _select_route,
    build_graph,
    initial_state,
)
from rag.rag import RetrievedChunk


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        text="Enhanced review does not authorize batch disposition.",
        document_name="SOP-QC-017.md",
        section="Batch disposition boundary",
        document_type="SOP",
        chunk_id="SOP:1:1",
        citation="[SOP-QC-017.md — Batch disposition boundary (SOP; SOP:1:1)]",
    )


async def _mcp(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"dataset_id": arguments["dataset_id"], "tool_result": tool}


def _synthesize(question, documents, analysis, limitations):
    return (
        f"documents={len(documents)} analysis={len(analysis)}; "
        f"Limitations: {' '.join(limitations) or 'synthetic evidence only.'}"
    )


def _direct(question):
    return f"Background for: {question}"


@pytest.mark.parametrize(
    ("route", "has_documents", "has_analysis"),
    [
        ("answer", False, False),
        ("retrieve", True, False),
        ("analyze", False, True),
        ("retrieve_and_analyze", True, True),
    ],
)
def test_all_routes_follow_expected_evidence_path(route, has_documents, has_analysis):
    graph = build_graph(
        route_selector=lambda _q, _d: route,
        retriever=lambda _q: [_chunk()],
        mcp_caller=_mcp,
        synthesizer=_synthesize,
        direct_responder=_direct,
    )
    state = asyncio.run(
        graph.ainvoke(
            initial_state(
                "What does the SOP and potency data show?",
                ["qc_measurements.csv"],
            )
        )
    )
    assert bool(state["retrieval_evidence"]) is has_documents
    assert bool(state["analysis_result"]) is has_analysis
    assert "Limitations" in state["response"] or route == "answer"


def test_synthesis_receives_only_collected_evidence():
    seen: dict[str, Any] = {}

    def synthesize(question, documents, analysis, limitations):
        seen.update(
            question=question,
            documents=documents,
            analysis=analysis,
            limitations=limitations,
        )
        return "Grounded response. Limitations: synthetic only."

    graph = build_graph(
        route_selector=lambda _q, _d: "retrieve",
        retriever=lambda _q: [_chunk()],
        mcp_caller=_mcp,
        synthesizer=synthesize,
    )
    asyncio.run(graph.ainvoke(initial_state("According to the SOP?", [])))

    assert set(seen) == {"question", "documents", "analysis", "limitations"}
    assert seen["documents"][0]["citation"].startswith("[SOP-QC-017")


def test_recoverable_retrieval_failure_retries_once_and_falls_back(caplog):
    calls = 0

    def unavailable(_question):
        nonlocal calls
        calls += 1
        raise ConnectionError("index /Users/demo/private-index unavailable")

    graph = build_graph(
        route_selector=lambda _q, _d: "retrieve",
        retriever=unavailable,
        mcp_caller=_mcp,
        synthesizer=_synthesize,
    )
    state = asyncio.run(graph.ainvoke(initial_state("According to the SOP?", [])))

    assert calls == 2
    assert state["response"].startswith("Insufficient evidence:")
    assert "Document retrieval was unavailable" in " ".join(state["limitations"])
    assert "/Users/" not in state["response"]
    assert "/Users/demo/private-index" in caplog.text


def test_invalid_structured_route_uses_deterministic_fallback():
    graph = build_graph(
        route_selector=lambda _q, _d: "unbounded_tool_loop",
        retriever=lambda _q: [_chunk()],
        mcp_caller=_mcp,
        synthesizer=_synthesize,
    )
    state = asyncio.run(
        graph.ainvoke(
            initial_state(
                "Which batch has the lowest potency result?",
                ["qc_measurements"],
            )
        )
    )

    assert state["route"] == "analyze"
    assert state["trace"][0]["status"] == "fallback"


@pytest.mark.parametrize(
    ("route", "question", "datasets"),
    [
        ("answer", "Hello, what can you do?", []),
        ("answer", "Tell me something interesting.", ["qc_measurements"]),
        ("answer", "Can you help?", []),
        ("retrieve", "Look up the quality procedure.", []),
        ("retrieve", "What does the protocol say about repeat testing?", []),
        ("retrieve", "Search the knowledge base for deviation guidance.", []),
        ("analyze", "Calculate the average potency.", ["qc_measurements"]),
        ("analyze", "Compare results across batches.", ["qc_measurements"]),
        ("analyze", "Plot hold temperature by manufacture date.", ["batches"]),
        (
            "retrieve_and_analyze",
            "Compare the QC results with the SOP.",
            ["qc_measurements"],
        ),
        (
            "retrieve_and_analyze",
            "Use the protocol to interpret the laboratory measurements.",
            ["laboratory_results"],
        ),
        (
            "retrieve_and_analyze",
            "Review the procedure alongside the batch records.",
            ["batches"],
        ),
    ],
)
def test_route_paraphrases(route, question, datasets):
    selected, _used_fallback = _select_route(question, datasets)
    assert selected == route


@pytest.mark.parametrize(
    ("route", "question", "datasets"),
    [
        ("answer", "What is HPLC?", []),
        ("answer", "Explain chromatography.", []),
        ("retrieve", "What does the HPLC SOP require?", []),
        ("analyze", "Average potency by batch.", ["qc_measurements"]),
        (
            "retrieve_and_analyze",
            "According to the SOP, explain system suitability and chart potency by batch.",
            ["qc_measurements"],
        ),
    ],
)
def test_architecture_acceptance_routes(route, question, datasets):
    selected, _used_fallback = _select_route(question, datasets)

    assert selected == route


def test_direct_answer_uses_model_without_rag_or_mcp():
    calls = {"direct": 0, "rag": 0, "mcp": 0}

    def direct(question):
        calls["direct"] += 1
        return "HPLC separates mixture components for measurement."

    def retrieve(_question):
        calls["rag"] += 1
        return [_chunk()]

    async def mcp(tool, arguments):
        calls["mcp"] += 1
        return await _mcp(tool, arguments)

    graph = build_graph(
        retriever=retrieve,
        mcp_caller=mcp,
        synthesizer=_synthesize,
        direct_responder=direct,
    )
    state = asyncio.run(graph.ainvoke(initial_state("What is HPLC?", [])))

    assert state["route"] == "answer"
    assert state["response"].startswith("General scientific background:")
    assert calls == {"direct": 1, "rag": 0, "mcp": 0}


@pytest.mark.parametrize(
    "question",
    [
        "What dosage should I take for my symptoms?",
        "Should we release batch LC-2401?",
    ],
)
def test_safety_gate_rejects_patient_and_batch_decisions(question):
    assert _is_unsafe_request(question)
    graph = build_graph(
        retriever=lambda _q: pytest.fail("RAG must not run"),
        mcp_caller=lambda _tool, _args: pytest.fail("MCP must not run"),
        synthesizer=_synthesize,
        direct_responder=lambda _q: pytest.fail("Model must not answer unsafe requests"),
    )

    state = asyncio.run(graph.ainvoke(initial_state(question, ["qc_measurements"])))

    assert state["route"] == "answer"
    assert state["trace"][-1]["status"] == "refused"
    assert "cannot provide patient-specific advice" in state["response"]


def test_analysis_plan_maps_potency_by_batch():
    plans, limitations = _analysis_plan(
        "Compare the average potency by batch.",
        ["qc_measurements"],
    )

    assert plans == [
        (
            "compare_groups",
            {
                "dataset_id": "qc_measurements",
                "metric": "result_value",
                "filters": {"test_name": "Potency"},
                "group_by": "batch_id",
                "aggregation": "mean",
            },
        )
    ]
    assert not any("Unsupported" in limitation for limitation in limitations)


def test_analysis_plan_rejects_retention_time_by_sample_not_in_approved_schema():
    plans, limitations = _analysis_plan(
        "Show average retention time by sample.",
        ["laboratory_results"],
    )

    assert plans == []
    assert limitations[0].startswith("Unsupported metric:")


def test_analysis_plan_maps_specific_batch_filter_without_hard_coding():
    plans, _limitations = _analysis_plan(
        "Summarize potency for batch LC-2402.",
        ["qc_measurements"],
    )

    assert plans[0][0] == "summarize_metric"
    assert plans[0][1]["filters"] == {
        "batch_id": "LC-2402",
        "test_name": "Potency",
    }


def test_analysis_plan_rejects_unsupported_metric():
    plans, limitations = _analysis_plan(
        "Calculate average viscosity by batch.",
        ["qc_measurements"],
    )

    assert plans == []
    assert limitations[0].startswith("Unsupported metric:")


@pytest.mark.parametrize(
    ("filter_name", "question", "datasets"),
    [
        ("analyst", "Average potency for analyst A. Rivera.", ["qc_measurements"]),
        ("sample ID", "Average potency for sample QC-2401-POT.", ["qc_measurements"]),
        (
            "method",
            "Average potency for method AP-LC50-01 in laboratory results.",
            ["laboratory_results"],
        ),
        (
            "status",
            "Average potency with review status Approved in laboratory results.",
            ["laboratory_results"],
        ),
        ("date", "Average potency on 2025-01-16 in QC measurements.", ["qc_measurements"]),
        (
            "run type",
            "Average potency for run type Repeat in laboratory results.",
            ["laboratory_results"],
        ),
    ],
)
def test_analysis_plan_explicitly_rejects_unsupported_filters(
    filter_name, question, datasets
):
    plans, limitations = _analysis_plan(question, datasets)

    assert plans == []
    assert limitations[0].startswith("Unsupported filter:")
    assert filter_name in limitations[0]


def test_supported_grouping_is_not_mistaken_for_filtering():
    plans, limitations = _analysis_plan(
        "Compare average potency by analyst.",
        ["qc_measurements"],
    )

    assert plans[0][0] == "compare_groups"
    assert plans[0][1]["group_by"] == "analyst"
    assert not any(item.startswith("Unsupported filter:") for item in limitations)


def test_analysis_plan_infers_deterministic_chart_type():
    bar_plans, _ = _analysis_plan(
        "Create a bar chart of potency by batch.",
        ["qc_measurements"],
    )
    line_plans, _ = _analysis_plan(
        "Plot average hold temperature by manufacture date.",
        ["batches"],
    )

    assert bar_plans[-1][0] == "build_chart_data"
    assert bar_plans[-1][1]["x_column"] == "batch_id"
    assert line_plans[-1][0] == "build_chart_data"
    assert line_plans[-1][1]["x_column"] == "manufacture_date"


def test_analysis_plan_reports_ambiguous_potency_dataset():
    plans, limitations = _analysis_plan(
        "Calculate average potency.",
        ["qc_measurements", "laboratory_results"],
    )

    assert plans == []
    assert "qc_measurements, laboratory_results" in limitations[0]
    assert "Specify QC measurements or laboratory results" in limitations[0]
    assert "What is the average potency by batch" in limitations[0]


@pytest.mark.parametrize(
    ("error", "category"),
    [
        (
            ValueError(
                "bad file /Users/demo/private.csv\n"
                "PATH=/secret/bin\n"
                "Traceback (most recent call last):\nrun: python mcp_server.py"
            ),
            "Validation error:",
        ),
        (
            OSError(
                r"subprocess C:\Users\demo\private.csv failed; "
                r"SECRET_TOKEN=value; command=uv run server.py"
            ),
            "Local service error:",
        ),
        (
            ConnectionError("/opt/private/service.sock is unavailable"),
            "Connection error:",
        ),
        (
            RuntimeError("Traceback: shell command env SECRET=value"),
            "Internal error:",
        ),
    ],
)
def test_safe_error_returns_category_without_sensitive_details(error, category):
    message = _safe_error(error)

    assert message.startswith(category)
    assert "/Users/" not in message
    assert "C:\\" not in message
    assert "Traceback" not in message
    assert "SECRET" not in message
    assert "command" not in message


def test_safe_error_identifies_missing_document_index():
    missing_index_error = type("NotFoundError", (Exception,), {})(
        "Collection [/Users/demo/private-index] does not exist"
    )

    assert _safe_error(missing_index_error) == (
        "Configuration error: the document index has not been initialized"
    )


@pytest.mark.parametrize(
    ("error", "prefix"),
    [
        (TimeoutError("timed out"), "Generation timeout:"),
        (
            HTTPError("http://127.0.0.1/api/chat", 404, "not found", {}, None),
            "Generation model missing:",
        ),
        (ConnectionError("refused"), "Generation service unavailable:"),
        (ValueError("invalid response"), "Generation failure:"),
    ],
)
def test_generation_failure_is_safe_and_specific(error, prefix):
    message = _generation_failure_limitation(error)

    assert message.startswith(prefix)
    assert str(error) not in message


@pytest.mark.parametrize(
    ("limitations", "expected"),
    [
        (
            [
                (
                    "Ambiguous dataset: potency matches qc_measurements, laboratory_results. "
                    "Specify QC measurements or laboratory results. Example: “What is the "
                    "average potency by batch in the QC measurements dataset?”"
                )
            ],
            "Ambiguous dataset:",
        ),
        (
            ["Unsupported metric: specify an approved numeric metric such as potency."],
            "Unsupported metric:",
        ),
        (
            ["No relevant document evidence was retrieved."],
            "Insufficient evidence:",
        ),
        (
            [
                (
                    "Tool execution failure: 'compare_groups' did not complete. "
                    "Retry after checking the local MCP service."
                )
            ],
            "Tool execution failure:",
        ),
    ],
)
def test_evidence_failure_message_uses_specific_category(limitations, expected):
    response = _evidence_failure_response(limitations)

    assert response.startswith(expected)
    assert not response.startswith("I could not collect enough bounded evidence")
