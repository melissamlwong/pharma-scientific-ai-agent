from __future__ import annotations

import pytest

from streamlit_ui.app import (
    build_chart_figure,
    generation_failure_message,
    is_unsupported_result,
    summarize_tool_result,
    validate_request,
)


def test_build_chart_figure_uses_structured_bar_rows():
    figure = build_chart_figure(
        {
            "dataset_id": "qc_measurements",
            "chart_type": "bar",
            "x_column": "batch_id",
            "y_metric": "result_value",
            "group_by": None,
            "aggregation": "mean",
            "rows": [
                {"batch_id": "LC-2401", "value": 99.1},
                {"batch_id": "LC-2402", "value": 98.7},
            ],
        }
    )

    assert figure.data[0].type == "bar"
    assert list(figure.data[0].x) == ["LC-2401", "LC-2402"]
    assert list(figure.data[0].y) == [99.1, 98.7]


def test_build_chart_figure_rejects_unapproved_chart_type():
    with pytest.raises(ValueError, match="Unsupported chart type"):
        build_chart_figure(
            {
                "chart_type": "scatter",
                "x_column": "batch_id",
                "rows": [{"batch_id": "LC-2401", "value": 99.1}],
            }
        )


@pytest.mark.parametrize(
    ("question", "model", "models", "expected"),
    [
        (" ", "deepseek-r1:latest", ["deepseek-r1:latest"], "Enter a question"),
        ("Plot potency", "", ["deepseek-r1:latest"], "Enter the name"),
        ("Plot potency", "missing", ["deepseek-r1:latest"], "not installed"),
        ("Plot potency", "deepseek-r1:latest", ["deepseek-r1:latest"], None),
    ],
)
def test_validate_request_states(question, model, models, expected):
    error = validate_request(question, model, models)
    assert error is None if expected is None else expected in error


def test_tool_summary_is_concise():
    assert summarize_tool_result({"groups": [{"batch_id": "LC-2401", "value": 99.1}]}) == (
        "Returned 1 grouped value(s)."
    )


def test_unsupported_state_uses_explicit_limitations():
    result = {
        "route": "analyze",
        "limitations": ["Unsupported metric: specify an approved numeric metric."],
    }

    assert is_unsupported_result(result) is True


@pytest.mark.parametrize(
    ("limitation", "expected"),
    [
        ("Generation service unavailable: unavailable.", "could not be reached"),
        ("Generation model missing: missing.", "is not installed"),
        ("Generation timeout: timed out.", "took too long"),
        ("Generation failure: invalid response.", "could not generate"),
    ],
)
def test_generation_failure_message_is_specific(limitation, expected):
    result = {"limitations": [limitation]}

    assert expected in generation_failure_message(result)
