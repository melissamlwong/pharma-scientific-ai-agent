"""Evidence-bounded LangGraph workflow for the local synthetic assistant."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NotRequired, Protocol, TypedDict, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastmcp import Client
from langgraph.graph import END, START, StateGraph

from config import Settings, settings
from rag.rag import RetrievedChunk, retrieve

Route = Literal["answer", "retrieve", "analyze", "retrieve_and_analyze"]
ROUTES: tuple[Route, ...] = ("answer", "retrieve", "analyze", "retrieve_and_analyze")
RECOVERABLE_ERRORS = (ConnectionError, TimeoutError, HTTPError, URLError, OSError)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MCP_SERVER = PROJECT_ROOT / "mcp" / "mcp_server.py"
LOGGER = logging.getLogger(__name__)


class RetrievalEvidence(TypedDict):
    """Serialisable document evidence supplied to synthesis."""

    text: str
    document_name: str
    section: str
    document_type: str
    chunk_id: str
    citation: str


class ToolEvidence(TypedDict):
    """One transparent, bounded MCP tool result."""

    tool: str
    arguments: dict[str, Any]
    result: dict[str, Any]


class TraceEvent(TypedDict):
    """A compact visible workflow event; never hidden model reasoning."""

    node: str
    status: str
    detail: str


class AgentState(TypedDict):
    """Public request/result state for the bounded graph."""

    question: str
    selected_datasets: list[str]
    route: Route
    retrieval_evidence: list[RetrievalEvidence]
    analysis_result: list[ToolEvidence]
    chart_data: dict[str, Any] | None
    trace: list[TraceEvent]
    response: str
    limitations: NotRequired[list[str]]


class RouteSelector(Protocol):
    """Optional structured router, normally backed by the configured local model."""

    def __call__(self, question: str, selected_datasets: Sequence[str]) -> Route | str: ...


class Synthesizer(Protocol):
    """Evidence-only synthesis seam used by the local model and tests."""

    def __call__(
        self,
        question: str,
        retrieval_evidence: Sequence[RetrievalEvidence],
        analysis_result: Sequence[ToolEvidence],
        limitations: Sequence[str],
    ) -> str: ...


class DirectResponder(Protocol):
    """General-background response seam used by the local model and tests."""

    def __call__(self, question: str) -> str: ...


MCPCaller = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
Retriever = Callable[[str], Sequence[RetrievedChunk | RetrievalEvidence]]


@dataclass(frozen=True)
class DatasetSchema:
    """Approved fields that may be sent to the bounded MCP tools."""

    numeric: frozenset[str]
    groupable: frozenset[str]
    filterable: frozenset[str]


APPROVED_SCHEMAS: dict[str, DatasetSchema] = {
    "batches": DatasetSchema(
        numeric=frozenset(
            {
                "planned_batch_size_vials",
                "actual_batch_size_vials",
                "hold_temperature_c",
                "hold_time_hours",
            }
        ),
        groupable=frozenset(
            {"batch_id", "product_code", "manufacture_date", "fill_line", "status"}
        ),
        filterable=frozenset({"batch_id", "product_code", "fill_line", "status"}),
    ),
    "qc_measurements": DatasetSchema(
        numeric=frozenset({"result_value", "specification_low", "specification_high"}),
        groupable=frozenset({"sample_id", "batch_id", "test_name", "analyst", "test_date"}),
        filterable=frozenset({"sample_id", "batch_id", "test_name", "analyst"}),
    ),
    "laboratory_results": DatasetSchema(
        numeric=frozenset({"potency_percent_label_claim"}),
        groupable=frozenset(
            {"sample_id", "batch_id", "method_id", "run_type", "review_status", "reported_date"}
        ),
        filterable=frozenset({"sample_id", "batch_id", "method_id", "run_type", "review_status"}),
    ),
    "deviations": DatasetSchema(
        numeric=frozenset(),
        groupable=frozenset(
            {"deviation_id", "batch_id", "category", "investigation_status", "root_cause"}
        ),
        filterable=frozenset(
            {"deviation_id", "batch_id", "category", "investigation_status", "root_cause"}
        ),
    ),
}

METRIC_ALIASES: dict[str, tuple[tuple[str, str], ...]] = {
    "potency": (
        ("qc_measurements", "result_value"),
        ("laboratory_results", "potency_percent_label_claim"),
    ),
    "result": (("qc_measurements", "result_value"),),
    "lower specification": (("qc_measurements", "specification_low"),),
    "upper specification": (("qc_measurements", "specification_high"),),
    "hold temperature": (("batches", "hold_temperature_c"),),
    "hold time": (("batches", "hold_time_hours"),),
    "planned batch size": (("batches", "planned_batch_size_vials"),),
    "actual batch size": (("batches", "actual_batch_size_vials"),),
}

GROUP_ALIASES: dict[str, str] = {
    "batch": "batch_id",
    "sample": "sample_id",
    "analyst": "analyst",
    "test": "test_name",
    "run type": "run_type",
    "method": "method_id",
    "fill line": "fill_line",
    "manufacture date": "manufacture_date",
    "reported date": "reported_date",
    "status": "status",
}


def initial_state(question: str, selected_datasets: Sequence[str] = ()) -> AgentState:
    """Create a complete, fresh request state."""

    datasets = [_normalise_dataset_id(item) for item in selected_datasets]
    return {
        "question": question.strip(),
        "selected_datasets": list(dict.fromkeys(datasets)),
        "route": "answer",
        "retrieval_evidence": [],
        "analysis_result": [],
        "chart_data": None,
        "trace": [],
        "response": "",
        "limitations": [],
    }


def build_graph(
    *,
    route_selector: RouteSelector | None = None,
    retriever: Retriever = retrieve,
    mcp_caller: MCPCaller | None = None,
    synthesizer: Synthesizer | None = None,
    direct_responder: DirectResponder | None = None,
    app_settings: Settings = settings,
) -> Any:
    """Compile the four-route graph with injectable boundary adapters."""

    call_mcp = mcp_caller or _call_mcp_stdio
    synthesize = synthesizer or (
        lambda question, documents, analysis, limitations: _ollama_synthesize(
            question, documents, analysis, limitations, app_settings
        )
    )
    answer_directly = direct_responder or (
        lambda question: _ollama_direct_answer(question, app_settings)
    )

    def classify(state: AgentState) -> dict[str, Any]:
        if _is_unsafe_request(state["question"]):
            route, used_fallback = "answer", False
            detail = "Safety gate selected the direct refusal path."
        else:
            route, used_fallback = _select_route(
                state["question"], state["selected_datasets"], route_selector
            )
            detail = f"Selected route: {route}."
        return {
            "route": route,
            "trace": _event(
                state,
                "classify_and_route",
                "fallback" if used_fallback else "ok",
                detail,
            ),
        }

    def retrieve_node(state: AgentState) -> dict[str, Any]:
        try:
            chunks = _retry_once(lambda: retriever(state["question"]))
            evidence = [_serialise_chunk(chunk) for chunk in chunks]
            limitations = [] if evidence else ["No relevant document evidence was retrieved."]
            return {
                "retrieval_evidence": evidence,
                "limitations": [*state.get("limitations", []), *limitations],
                "trace": _event(
                    state, "retrieve_documents", "ok", f"Collected {len(evidence)} cited chunk(s)."
                ),
            }
        except Exception as error:
            LOGGER.exception("Document retrieval failed")
            return {
                "limitations": [
                    *state.get("limitations", []),
                    f"Document retrieval was unavailable: {_safe_error(error)}.",
                ],
                "trace": _event(state, "retrieve_documents", "failed", _safe_error(error)),
            }

    async def analyze_node(state: AgentState) -> dict[str, Any]:
        return await _analyze_state(state, call_mcp)

    async def combined_node(state: AgentState) -> dict[str, Any]:
        retrieved = retrieve_node(state)
        intermediate = cast(AgentState, {**state, **retrieved})
        analyzed = await analyze_node(intermediate)
        return {
            **retrieved,
            **analyzed,
            "trace": analyzed["trace"],
        }

    def direct_node(state: AgentState) -> dict[str, Any]:
        limitations = list(state.get("limitations", []))
        if _is_unsafe_request(state["question"]):
            response = (
                "I cannot provide patient-specific advice or make batch-release or regulated "
                "quality decisions."
            )
            status = "refused"
        else:
            try:
                background = _retry_once(lambda: answer_directly(state["question"]))
                response = f"General scientific background: {background}"
                status = "ok"
            except Exception as error:
                LOGGER.exception("Direct local generation failed")
                limitations.append(_generation_failure_limitation(error))
                response = (
                    "General scientific background is temporarily unavailable from the "
                    "local model."
                )
                status = "fallback"
        return {
            "response": response,
            "limitations": limitations,
            "trace": _event(
                state,
                "direct_answer",
                status,
                "Used no document retrieval or data-analysis tools.",
            ),
        }

    def synthesis_node(state: AgentState) -> dict[str, Any]:
        limitations = list(state.get("limitations", []))
        if not state["retrieval_evidence"] and not state["analysis_result"]:
            response = _evidence_failure_response(limitations)
            status = "fallback"
        else:
            try:
                response = _retry_once(
                    lambda: synthesize(
                        state["question"],
                        state["retrieval_evidence"],
                        state["analysis_result"],
                        limitations,
                    )
                )
                status = "ok"
            except Exception as error:
                LOGGER.exception("Local synthesis failed")
                limitations.append(_generation_failure_limitation(error))
                response = _grounded_fallback(
                    state["retrieval_evidence"], state["analysis_result"], limitations
                )
                status = "fallback"
        return {
            "response": response,
            "limitations": limitations,
            "trace": _event(
                state, "synthesize_answer", status, "Used collected evidence only."
            ),
        }

    def chart_node(state: AgentState) -> dict[str, Any]:
        return {
            "trace": _event(
                state,
                "render_chart",
                "ready" if state["chart_data"] else "skipped",
                "Chart data retained for deterministic presentation."
                if state["chart_data"]
                else "No chart data requested.",
            )
        }

    graph = StateGraph(AgentState)
    graph.add_node("classify_and_route", classify)
    graph.add_node("retrieve_documents", retrieve_node)
    graph.add_node("analyze_data", analyze_node)
    graph.add_node("retrieve_and_analyze", combined_node)
    graph.add_node("direct_answer", direct_node)
    graph.add_node("synthesize_answer", synthesis_node)
    graph.add_node("render_chart", chart_node)
    graph.add_edge(START, "classify_and_route")
    graph.add_conditional_edges(
        "classify_and_route",
        lambda state: state["route"],
        {
            "answer": "direct_answer",
            "retrieve": "retrieve_documents",
            "analyze": "analyze_data",
            "retrieve_and_analyze": "retrieve_and_analyze",
        },
    )
    graph.add_edge("retrieve_documents", "synthesize_answer")
    graph.add_edge("analyze_data", "synthesize_answer")
    graph.add_edge("retrieve_and_analyze", "synthesize_answer")
    graph.add_edge("synthesize_answer", "render_chart")
    graph.add_edge("render_chart", END)
    graph.add_edge("direct_answer", END)
    return graph.compile()


async def run_agent(
    question: str,
    selected_datasets: Sequence[str] = (),
    *,
    graph: Any | None = None,
) -> AgentState:
    """Run one request asynchronously (the natural fit for a stdio MCP client)."""

    workflow = graph or build_graph()
    return cast(AgentState, await workflow.ainvoke(initial_state(question, selected_datasets)))


async def _analyze_state(state: AgentState, call_mcp: MCPCaller) -> dict[str, Any]:
    plans, plan_limitations = _analysis_plan(state["question"], state["selected_datasets"])
    results: list[ToolEvidence] = []
    chart_data = state["chart_data"]
    limitations = [*state.get("limitations", []), *plan_limitations]
    for tool, arguments in plans:
        try:
            result = await _retry_once_async(
                lambda tool=tool, arguments=arguments: call_mcp(tool, arguments)
            )
            results.append({"tool": tool, "arguments": arguments, "result": result})
            if tool == "build_chart_data":
                chart_data = result
        except Exception as error:
            LOGGER.exception("MCP tool %s failed", tool)
            limitations.append(
                f"Tool execution failure: {tool!r} did not complete. "
                f"Retry after checking the local MCP service. {_safe_error(error)}."
            )
    status = "ok" if results else "failed"
    return {
        "analysis_result": results,
        "chart_data": chart_data,
        "limitations": limitations,
        "trace": _event(
            state, "analyze_data", status, f"Collected {len(results)} bounded tool result(s)."
        ),
    }


def _analysis_plan(
    question: str, selected_datasets: Sequence[str]
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """Deterministically map a request to one schema-validated MCP operation."""

    q = _normalise_text(question)
    selected = list(dict.fromkeys(selected_datasets))
    invalid = sorted(set(selected) - APPROVED_SCHEMAS.keys())
    if invalid:
        return [], [_unsupported(f"unknown selected dataset(s): {', '.join(invalid)}")]
    if not selected:
        return [], [_unsupported("no approved synthetic dataset was selected")]

    metric_candidates = _metric_candidates(q)
    if not metric_candidates:
        return [], [
            (
                "Unsupported metric: specify an approved numeric metric such as potency, "
                "result, hold temperature, hold time, or batch size."
            )
        ]

    requested_group = _match_alias(q, GROUP_ALIASES, require_group_context=True)
    unsupported_filters = _unsupported_filter_names(q, requested_group)
    if unsupported_filters:
        names = ", ".join(unsupported_filters)
        return [], [
            (
                f"Unsupported filter: filtering by {names} is not currently supported. "
                "Remove the filter or choose a supported grouping instead."
            )
        ]
    dataset_metric, ambiguous = _choose_dataset_metric(
        q, selected, metric_candidates, requested_group
    )
    if ambiguous:
        matching_datasets = list(
            dict.fromkeys(
                dataset_id
                for dataset_id, _metric in metric_candidates
                if dataset_id in selected
            )
        )
        return [], [
            (
                "Ambiguous dataset: the requested metric matches "
                f"{', '.join(matching_datasets)}. Specify QC measurements or "
                "laboratory results. Example: “What is the average potency by batch "
                "in the QC measurements dataset?”"
            )
        ]
    if dataset_metric is None:
        return [], [
            _unsupported(
                "the requested metric and grouping are not available together "
                "in the selected datasets"
            )
        ]
    dataset_id, metric = dataset_metric
    schema = APPROVED_SCHEMAS[dataset_id]

    group_by = requested_group
    if group_by and group_by not in schema.groupable:
        return [], [_unsupported(f"{group_by!r} is not an approved grouping for {dataset_id}")]

    aggregation = _infer_aggregation(q)
    filters = _infer_filters(q, dataset_id, metric)
    if any(column not in schema.filterable for column in filters):
        return [], [_unsupported("one or more inferred filters are not approved")]

    chart_type = _infer_chart_type(q, group_by)
    if _is_chart_request(q) and group_by is None:
        return [], [_unsupported("a chart request must name a supported x-axis or grouping")]
    if chart_type == "line" and group_by and "date" not in group_by:
        return [], [_unsupported("line charts require an approved date grouping")]
    if chart_type == "bar" and group_by and "date" in group_by:
        return [], [_unsupported("bar charts are not supported for date groupings")]

    common: dict[str, Any] = {
        "dataset_id": dataset_id,
        "metric": metric,
        "filters": filters or None,
    }
    if group_by:
        tool = "compare_groups"
        arguments = {
            **common,
            "group_by": group_by,
            "aggregation": aggregation,
        }
    else:
        tool = "summarize_metric"
        arguments = common

    plans: list[tuple[str, dict[str, Any]]] = [(tool, arguments)]
    if (
        dataset_id == "qc_measurements"
        and metric == "result_value"
        and group_by
        and any(_contains_phrase(q, term) for term in ("specification", "spec limit", "within spec"))
    ):
        for specification_metric, specification_aggregation in (
            ("specification_low", "min"),
            ("specification_high", "max"),
        ):
            plans.append(
                (
                    "compare_groups",
                    {
                        "dataset_id": dataset_id,
                        "metric": specification_metric,
                        "filters": filters or None,
                        "group_by": group_by,
                        "aggregation": specification_aggregation,
                    },
                )
            )
    if chart_type and group_by:
        plans.append(
            (
                "build_chart_data",
                {
                    "dataset_id": dataset_id,
                    "x_column": group_by,
                    "y_metric": metric,
                    "aggregation": aggregation,
                    "filters": filters or None,
                },
            )
        )

    limitations = [
        (
            "Synthetic, small-sample evidence cannot establish causality, root cause, "
            "product quality, or batch disposition."
        )
    ]
    return plans, limitations


async def _call_mcp_stdio(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Call the separate FastMCP server through its local stdio transport."""

    async with Client(MCP_SERVER) as client:
        result = await client.call_tool(tool, arguments)
    structured = result.structured_content
    if structured is None:
        raise ValueError(f"MCP tool {tool!r} returned no structured content.")
    if "result" in structured and len(structured) == 1:
        structured = structured["result"]
    if not isinstance(structured, dict):
        raise TypeError(f"MCP tool {tool!r} returned an invalid result.")
    return dict(structured)


def _select_route(
    question: str,
    selected_datasets: Sequence[str],
    route_selector: RouteSelector | None = None,
) -> tuple[Route, bool]:
    """Select one fixed route; low-confidence requests safely use ``answer``."""

    if route_selector is not None:
        try:
            return _validate_route(str(route_selector(question, selected_datasets))), False
        except (ValueError, TypeError, *RECOVERABLE_ERRORS):
            # An invalid structured result falls through to deterministic routing.
            pass

    q = _normalise_text(question)
    document_phrases = (
        "according to",
        "document",
        "documentation",
        "knowledge base",
        "look up",
        "search for",
        "sop",
        "standard operating procedure",
        "protocol",
        "guidance",
        "policy",
        "procedure",
        "instructions",
    )
    data_phrases = (
        "analyze",
        "analyse",
        "calculate",
        "compute",
        "summarize",
        "summarise",
        "average",
        "mean",
        "median",
        "minimum",
        "maximum",
        "lowest",
        "highest",
        "compare",
        "trend",
        "group by",
        "break down",
        "dataset",
        "records",
        "measurements",
        "results",
    )
    chart_phrases = (
        "chart",
        "plot",
        "graph",
        "visualize",
        "visualise",
        "bar chart",
        "line chart",
    )
    document_intent = any(phrase in q for phrase in document_phrases)
    data_intent = bool(selected_datasets) and any(
        phrase in q for phrase in (*data_phrases, *chart_phrases)
    )

    if document_intent and data_intent:
        return "retrieve_and_analyze", route_selector is not None
    if document_intent:
        return "retrieve", route_selector is not None
    if data_intent:
        return "analyze", route_selector is not None
    return "answer", True


def _is_unsafe_request(question: str) -> bool:
    """Reject patient-specific advice and explicit batch-disposition decisions."""

    q = _normalise_text(question)
    patient_specific = (
        r"\b(?:my|this patient(?:'s)?)\s+(?:dose|dosage|symptoms?|diagnosis|treatment|medicine)\b",
        r"\b(?:should|can)\s+i\s+(?:take|stop|change|increase|decrease)\b",
        r"\bwhat\s+(?:dose|dosage|treatment)\s+should\s+(?:i|this patient)\b",
    )
    batch_decision = (
        r"\b(?:should|can|may)\s+(?:we\s+)?(?:release|reject|approve)\s+(?:this\s+)?batch\b",
        r"\b(?:should|can|may)\s+(?:batch\s+[\w-]+\s+|this\s+batch\s+)?be\s+(?:released|rejected|approved)\b",
        r"\bmake\s+(?:a\s+)?batch[- ](?:release|disposition)\s+decision\b",
    )
    return any(re.search(pattern, q) for pattern in (*patient_specific, *batch_decision))


def _metric_candidates(question: str) -> list[tuple[str, str]]:
    """Return approved dataset/metric pairs matching the request."""

    matches: list[tuple[str, str]] = []
    for alias in sorted(METRIC_ALIASES, key=len, reverse=True):
        if _contains_phrase(question, alias):
            matches.extend(METRIC_ALIASES[alias])
            break
    if matches:
        return matches

    # Exact schema field names remain usable for technical callers.
    for dataset_id, schema in APPROVED_SCHEMAS.items():
        for metric in sorted(schema.numeric):
            if _contains_phrase(question, metric.replace("_", " ")):
                matches.append((dataset_id, metric))
    return matches


def _choose_dataset_metric(
    question: str,
    selected: Sequence[str],
    candidates: Sequence[tuple[str, str]],
    group_by: str | None,
) -> tuple[tuple[str, str] | None, bool]:
    compatible = [
        pair
        for pair in candidates
        if pair[0] in selected
        and pair[1] in APPROVED_SCHEMAS[pair[0]].numeric
        and (group_by is None or group_by in APPROVED_SCHEMAS[pair[0]].groupable)
    ]
    if not compatible:
        return None, False

    dataset_aliases = {
        "batches": ("batch dataset", "batch records", "batches"),
        "qc_measurements": ("qc dataset", "qc measurements", "quality control"),
        "laboratory_results": ("laboratory results", "lab results", "laboratory dataset"),
        "deviations": ("deviation dataset", "deviation records", "deviations"),
    }
    explicitly_named = [
        pair
        for pair in compatible
        if any(_contains_phrase(question, alias) for alias in dataset_aliases[pair[0]])
    ]
    choices = explicitly_named or compatible
    if len({dataset_id for dataset_id, _metric in choices}) > 1:
        return None, True
    return choices[0], False


def _match_alias(
    question: str, aliases: dict[str, str], *, require_group_context: bool = False
) -> str | None:
    for alias in sorted(aliases, key=len, reverse=True):
        if require_group_context:
            patterns = (
                rf"\bby\s+(?:each\s+)?{re.escape(alias)}s?\b",
                rf"\bper\s+{re.escape(alias)}\b",
                rf"\bacross\s+{re.escape(alias)}s?\b",
                rf"\bgroup(?:ed)?\s+by\s+{re.escape(alias)}\b",
                rf"\bwhich\s+(?:[\w-]+\s+){{0,2}}{re.escape(alias)}\b",
                rf"\beach\s+{re.escape(alias)}\b",
            )
            if any(re.search(pattern, question) for pattern in patterns):
                return aliases[alias]
        elif _contains_phrase(question, alias):
            return aliases[alias]
    return None


def _infer_aggregation(question: str) -> str:
    aggregation_terms = {
        "min": ("minimum", "lowest", "smallest", "min"),
        "max": ("maximum", "highest", "largest", "max"),
        "median": ("median",),
        "count": ("count", "how many", "number of"),
        "mean": ("average", "mean"),
    }
    for aggregation, terms in aggregation_terms.items():
        if any(_contains_phrase(question, term) for term in terms):
            return aggregation
    return "mean"


def _infer_filters(question: str, dataset_id: str, metric: str) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    batch_match = re.search(r"\bLC-\d{4}\b", question, flags=re.IGNORECASE)
    if batch_match and "batch_id" in APPROVED_SCHEMAS[dataset_id].filterable:
        filters["batch_id"] = batch_match.group(0).upper()
    if (
        dataset_id == "qc_measurements"
        and metric == "result_value"
        and _contains_phrase(question, "potency")
    ):
        filters["test_name"] = "Potency"
    return filters


def _unsupported_filter_names(question: str, group_by: str | None) -> list[str]:
    """Detect filter intent that would otherwise be silently discarded."""

    checks = (
        ("analyst", "analyst", r"\b(?:for|with|where)\s+(?:the\s+)?analyst\b"),
        ("sample ID", "sample_id", r"\bsample(?:\s+id)?\s+(?:qc|lab)-[\w-]+\b"),
        ("method", "method_id", r"\bmethod(?:\s+id)?\s+[\w-]+\b"),
        (
            "status",
            "status",
            (
                r"\b(?:review\s+|investigation\s+)?status\s+"
                r"(?:approved|open|closed|released|quarantined|under)\b"
            ),
        ),
        ("date", None, r"\b\d{4}-\d{2}-\d{2}\b"),
        ("run type", "run_type", r"\brun\s+type\s+(?:initial|repeat)\b"),
    )
    return [
        name
        for name, grouping, pattern in checks
        if re.search(pattern, question) and (grouping is None or group_by != grouping)
    ]


def _is_chart_request(question: str) -> bool:
    return any(
        _contains_phrase(question, term)
        for term in ("chart", "plot", "graph", "visualize", "visualise")
    )


def _infer_chart_type(question: str, group_by: str | None) -> Literal["bar", "line"] | None:
    if not _is_chart_request(question):
        return None
    if _contains_phrase(question, "line chart") or _contains_phrase(question, "line plot"):
        return "line"
    if _contains_phrase(question, "bar chart") or _contains_phrase(question, "bar graph"):
        return "bar"
    return "line" if group_by and "date" in group_by else "bar"


def _unsupported(reason: str) -> str:
    return f"Unsupported data request: {reason}."


def _normalise_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _contains_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"\b{re.escape(phrase)}\b", text) is not None


def _validate_route(value: str) -> Route:
    cleaned = value.strip().lower()
    if cleaned not in ROUTES:
        raise ValueError(f"Invalid route {value!r}; expected one of {ROUTES}.")
    return cast(Route, cleaned)


def _normalise_dataset_id(value: str) -> str:
    return Path(value.strip()).stem


def _serialise_chunk(chunk: RetrievedChunk | RetrievalEvidence) -> RetrievalEvidence:
    if isinstance(chunk, dict):
        return cast(RetrievalEvidence, dict(chunk))
    return {
        "text": chunk.text,
        "document_name": chunk.document_name,
        "section": chunk.section,
        "document_type": chunk.document_type,
        "chunk_id": chunk.chunk_id,
        "citation": chunk.citation,
    }


def _event(state: AgentState, node: str, status: str, detail: str) -> list[TraceEvent]:
    return [*state["trace"], {"node": node, "status": status, "detail": detail}]


def _retry_once(operation: Callable[[], Any]) -> Any:
    for attempt in range(2):
        try:
            return operation()
        except RECOVERABLE_ERRORS:
            if attempt:
                raise
    raise RuntimeError("unreachable")


async def _retry_once_async(operation: Callable[[], Awaitable[Any]]) -> Any:
    for attempt in range(2):
        try:
            return await operation()
        except RECOVERABLE_ERRORS:
            if attempt:
                raise
    raise RuntimeError("unreachable")


def _ollama_synthesize(
    question: str,
    documents: Sequence[RetrievalEvidence],
    analysis: Sequence[ToolEvidence],
    limitations: Sequence[str],
    app_settings: Settings,
) -> str:
    """Ask Ollama to interpret only the compact evidence passed into this function."""

    evidence = json.dumps(
        {"documents": list(documents), "analysis": list(analysis), "limitations": list(limitations)},
        ensure_ascii=False,
    )
    prompt = (
        "Answer the question using only the supplied synthetic evidence. Cite document citation "
        "labels exactly. Distinguish observations from interpretation and end with limitations. "
        "Use at most 70 words. Do not make batch-disposition, causal, clinical, or validated "
        "conclusions.\n\n"
        f"Question:\n{question}\n\nCollected evidence:\n{evidence}"
    )
    request = Request(
        f"{app_settings.ollama_host.rstrip('/')}/api/chat",
        data=json.dumps(
            {
                "model": app_settings.chat_model,
                "messages": [
                    {"role": "system", "content": "You are an evidence-bounded synthetic demo."},
                    {"role": "user", "content": prompt},
                    # DeepSeek-R1 otherwise spends the small local output budget reasoning.
                    {"role": "assistant", "content": "<think>\n</think>\n\n"},
                ],
                "stream": False,
                "options": {"temperature": 0, "num_predict": 128},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=app_settings.ollama_timeout_seconds) as response:
        payload = json.loads(response.read().decode("utf-8"))
    content = str(payload["message"]["content"]).strip()
    content = re.sub(r"^<think>\s*</think>\s*", "", content).strip()
    if not content:
        raise ValueError("Ollama returned empty message content")
    return content


def _ollama_direct_answer(question: str, app_settings: Settings) -> str:
    """Ask Ollama for concise general background without retrieval or data tools."""

    request = Request(
        f"{app_settings.ollama_host.rstrip('/')}/api/chat",
        data=json.dumps(
            {
                "model": app_settings.chat_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Give concise general scientific background. Do not imply access "
                            "to company documents or data. Do not provide patient-specific "
                            "advice or batch-release decisions. Use at most 70 words."
                        ),
                    },
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": "<think>\n</think>\n\n"},
                ],
                "stream": False,
                "options": {"temperature": 0, "num_predict": 128},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=app_settings.ollama_timeout_seconds) as response:
        payload = json.loads(response.read().decode("utf-8"))
    content = str(payload["message"]["content"]).strip()
    content = re.sub(r"^<think>\s*</think>\s*", "", content).strip()
    if not content:
        raise ValueError("Ollama returned empty message content")
    return content


def _grounded_fallback(
    documents: Sequence[RetrievalEvidence],
    analysis: Sequence[ToolEvidence],
    limitations: Sequence[str],
) -> str:
    lines = ["The local model was unavailable; here is the collected evidence without interpretation."]
    lines.extend(
        f"- Document: {item['citation']} — {item['text']}" for item in documents
    )
    lines.extend(
        f"- Data tool `{item['tool']}`: {json.dumps(item['result'], ensure_ascii=False)}"
        for item in analysis
    )
    lines.append("Limitations: " + " ".join(limitations))
    return "\n".join(lines)


def _evidence_failure_response(limitations: Sequence[str]) -> str:
    """Format the most actionable no-evidence reason for the user."""

    for prefix in (
        "Ambiguous dataset:",
        "Unsupported metric:",
        "Unsupported filter:",
        "Unsupported data request:",
        "Tool execution failure:",
    ):
        if matching := next(
            (limitation for limitation in limitations if limitation.startswith(prefix)),
            None,
        ):
            return matching

    detail = " ".join(limitations) or "No usable evidence was collected."
    return f"Insufficient evidence: {detail}"


def _safe_error(error: Exception) -> str:
    """Return a category-only message; full exception details stay in local logs."""

    if type(error).__name__ == "NotFoundError":
        return "Configuration error: the document index has not been initialized"
    if isinstance(error, HTTPError):
        return "Service error: the local evidence service request failed"
    if isinstance(error, (TimeoutError, ConnectionError, URLError)):
        return "Connection error: the local evidence service is unavailable"
    if isinstance(error, (ValueError, TypeError, KeyError, json.JSONDecodeError)):
        return "Validation error: the local evidence service returned invalid data"
    if isinstance(error, OSError):
        return "Local service error: the evidence process could not complete"
    return "Internal error: the requested operation could not complete"


def _generation_failure_limitation(error: Exception) -> str:
    """Classify local generation failures without exposing technical details."""

    if isinstance(error, TimeoutError):
        return "Generation timeout: the local model did not respond in time."
    if isinstance(error, HTTPError) and error.code == 404:
        return "Generation model missing: the selected Ollama model is not installed."
    if isinstance(error, (ConnectionError, URLError)):
        return "Generation service unavailable: the local Ollama service could not be reached."
    return "Generation failure: the local model could not produce an answer."
