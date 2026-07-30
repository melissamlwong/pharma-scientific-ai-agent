"""FastMCP server exposing bounded, read-only Pandas analysis tools."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
from fastmcp import FastMCP

from config import settings

mcp = FastMCP("Synthetic life-sciences data analysis")

# Dataset IDs are deliberately decoupled from paths so clients cannot read arbitrary files.
DATASETS: dict[str, str] = {
    "batches": "batches.csv",
    "qc_measurements": "qc_measurements.csv",
    "laboratory_results": "laboratory_results.csv",
    "deviations": "deviations.csv",
}
MAX_COLUMNS = 20
MAX_GROUPS = 20
MAX_CHART_ROWS = min(settings.result_limit, 50)
SCALAR_FILTER_TYPES = (str, int, float, bool)
AGGREGATIONS = {"mean", "median", "min", "max", "count"}


def _load_dataset(dataset_id: str) -> pd.DataFrame:
    """Load one approved synthetic CSV after validating its identifier."""
    filename = DATASETS.get(dataset_id)
    if filename is None:
        raise ValueError(f"Unknown dataset_id {dataset_id!r}. Allowed: {sorted(DATASETS)}")

    path = settings.structured_data_dir / filename
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Approved dataset {dataset_id!r} must reference a CSV file")
    if not path.is_file():
        raise ValueError(f"Approved dataset {dataset_id!r} is unavailable")
    return pd.read_csv(path)


def _validated_columns(frame: pd.DataFrame, columns: list[str] | None) -> list[str]:
    selected = list(frame.columns) if columns is None else columns
    if not selected or len(selected) > MAX_COLUMNS:
        raise ValueError(f"Select between 1 and {MAX_COLUMNS} columns")
    unknown = sorted(set(selected) - set(frame.columns))
    if unknown:
        raise ValueError(f"Unknown columns: {unknown}")
    if len(set(selected)) != len(selected):
        raise ValueError("Column names must not be repeated")
    return selected


def _apply_filters(frame: pd.DataFrame, filters: dict[str, Any] | None) -> pd.DataFrame:
    """Apply equality-only scalar filters; expressions and ranges are not accepted."""
    if filters is None:
        return frame
    if not isinstance(filters, Mapping) or len(filters) > 5:
        raise ValueError("filters must contain at most five column-to-scalar equality filters")

    result = frame
    for column, value in filters.items():
        if column not in frame.columns:
            raise ValueError(f"Unknown filter column: {column}")
        if not isinstance(value, SCALAR_FILTER_TYPES) or isinstance(value, (list, dict)):
            raise TypeError(f"Filter value for {column!r} must be a scalar")
        result = result.loc[result[column] == value]
    return result


def _numeric_column(frame: pd.DataFrame, column: str) -> None:
    if column not in frame.columns:
        raise ValueError(f"Unknown column: {column}")
    if not pd.api.types.is_numeric_dtype(frame[column]):
        raise ValueError(f"Column {column!r} must be numeric")


def _number(value: Any) -> int | float | None:
    """Convert Pandas/Numpy numeric values to JSON-safe Python scalars."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


@mcp.tool()
def list_datasets() -> dict[str, Any]:
    """List the fixed synthetic data catalogue without exposing local paths."""
    return {"datasets": sorted(DATASETS), "read_only": True}


@mcp.tool()
def describe_dataset(dataset_id: str, columns: list[str] | None = None) -> dict[str, Any]:
    """Return schema and missing-value counts for an approved dataset."""
    frame = _load_dataset(dataset_id)
    selected = _validated_columns(frame, columns)
    return {
        "dataset_id": dataset_id,
        "row_count": len(frame),
        "columns": [
            {
                "name": column,
                "dtype": str(frame[column].dtype),
                "missing_count": int(frame[column].isna().sum()),
            }
            for column in selected
        ],
    }


@mcp.tool()
def summarize_metric(
    dataset_id: str, metric: str, filters: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Calculate bounded descriptive statistics for one numeric metric."""
    frame = _apply_filters(_load_dataset(dataset_id), filters)
    _numeric_column(frame, metric)
    values = frame[metric].dropna()
    return {
        "dataset_id": dataset_id,
        "metric": metric,
        "filters": filters or {},
        "row_count": len(frame),
        "non_null_count": len(values),
        "summary": {
            "min": _number(values.min()) if not values.empty else None,
            "mean": _number(values.mean()) if not values.empty else None,
            "median": _number(values.median()) if not values.empty else None,
            "max": _number(values.max()) if not values.empty else None,
            "standard_deviation": _number(values.std()) if len(values) > 1 else None,
        },
    }


@mcp.tool()
def compare_groups(
    dataset_id: str,
    metric: str,
    group_by: str,
    aggregation: str = "mean",
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate one numeric metric by one approved grouping column."""
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {sorted(AGGREGATIONS)}")
    frame = _apply_filters(_load_dataset(dataset_id), filters)
    _numeric_column(frame, metric)
    if group_by not in frame.columns:
        raise ValueError(f"Unknown group_by column: {group_by}")

    grouped = frame.groupby(group_by, dropna=False)[metric].agg(aggregation).reset_index()
    grouped = grouped.sort_values(group_by, kind="stable")
    if len(grouped) > MAX_GROUPS:
        raise ValueError(f"Grouping produces {len(grouped)} groups; maximum is {MAX_GROUPS}")
    return {
        "dataset_id": dataset_id,
        "metric": metric,
        "group_by": group_by,
        "aggregation": aggregation,
        "filters": filters or {},
        "groups": [
            {group_by: None if pd.isna(row[group_by]) else str(row[group_by]), "value": _number(row[metric])}
            for _, row in grouped.iterrows()
        ],
    }


@mcp.tool()
def build_chart_data(
    dataset_id: str,
    x_column: str,
    y_metric: str,
    group_by: str | None = None,
    aggregation: str = "mean",
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prepare compact line/bar chart rows from grouped data, not executable chart code."""
    frame = _apply_filters(_load_dataset(dataset_id), filters)
    _numeric_column(frame, y_metric)
    _validated_columns(frame, [x_column] + ([group_by] if group_by else []))
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {sorted(AGGREGATIONS)}")

    dimensions = [x_column] + ([group_by] if group_by else [])
    grouped = frame.groupby(dimensions, dropna=False)[y_metric].agg(aggregation).reset_index()
    grouped = grouped.sort_values(dimensions, kind="stable")
    if len(grouped) > MAX_CHART_ROWS:
        raise ValueError(f"Chart produces {len(grouped)} rows; maximum is {MAX_CHART_ROWS}")
    return {
        "dataset_id": dataset_id,
        "chart_type": "line" if "date" in x_column.lower() else "bar",
        "x_column": x_column,
        "y_metric": y_metric,
        "group_by": group_by,
        "aggregation": aggregation,
        "filters": filters or {},
        "rows": [
            {
                x_column: None if pd.isna(row[x_column]) else str(row[x_column]),
                **({group_by: None if pd.isna(row[group_by]) else str(row[group_by])} if group_by else {}),
                "value": _number(row[y_metric]),
            }
            for _, row in grouped.iterrows()
        ],
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
