"""Direct FastMCP stdio smoke test for the read-only data-analysis boundary."""

from __future__ import annotations

import asyncio
import importlib.util

import pytest

pytest.importorskip("fastmcp")
from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport

from config import PROJECT_ROOT


def _load_server_module() -> object:
    """Load the server script without shadowing the MCP SDK's ``mcp`` package."""
    spec = importlib.util.spec_from_file_location(
        "local_mcp_server", PROJECT_ROOT / "mcp" / "mcp_server.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validation_rejects_paths_unknown_columns_and_non_csv_catalogue_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _load_server_module()
    with pytest.raises(ValueError, match="Unknown dataset_id"):
        server.describe_dataset.fn("../../private/data")
    with pytest.raises(ValueError, match="Unknown columns"):
        server.describe_dataset.fn("batches", columns=["not_a_column"])
    monkeypatch.setitem(server.DATASETS, "batches", "batches.txt")
    with pytest.raises(ValueError, match="must reference a CSV file"):
        server._load_dataset("batches")


def test_direct_stdio_client_returns_qc_summary_and_batch_chart_data() -> None:
    async def call_server() -> tuple[object, object]:
        transport = PythonStdioTransport(
            PROJECT_ROOT / "mcp" / "mcp_server.py", cwd=str(PROJECT_ROOT)
        )
        async with Client(transport) as client:
            summary = await client.call_tool(
                "summarize_metric",
                {"dataset_id": "qc_measurements", "metric": "result_value", "filters": {"test_name": "Potency"}},
            )
            chart = await client.call_tool(
                "build_chart_data",
                {
                    "dataset_id": "batches",
                    "x_column": "manufacture_date",
                    "y_metric": "hold_temperature_c",
                    "aggregation": "mean",
                },
            )
            return summary, chart

    summary, chart = asyncio.run(call_server())
    assert summary.data["metric"] == "result_value"
    assert summary.data["non_null_count"] == 3
    assert chart.data["chart_type"] == "line"
    assert len(chart.data["rows"]) == 3
