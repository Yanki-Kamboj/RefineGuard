"""Unit tests for decision_view helpers, guardrails, and sensitivity chart."""

from __future__ import annotations

import math
from typing import Any

import plotly.graph_objects as go
import pytest

from app.components.charts import sensitivity_bar
from app.components.decision_view import (
    assumptions_panel,
    decision_disclaimer,
    options_table,
    recommendation_panel,
    sensitivity_table,
)
from app.components.display import assert_display_contract


def _sample_decision_payload() -> dict[str, Any]:
    win = "2026-01-01T00:00:00+00:00..2026-03-01T00:00:00+00:00"
    return {
        "status": "complete",
        "run_id": 1,
        "data_window": win,
        "interval_label": "P10-P90",
        "recommendation_state": "candidate_for_review",
        "recommendation_text": (
            "Candidate for engineering review: cleaning now. "
            "Breakeven b* = 2.000e-04 1/h; fitted b = 8.000e-04 1/h."
        ),
        "reasons": ["p_clean_better_above_threshold"],
        "p_clean_better": {
            "value": 0.90,
            "unit": "-",
            "classification": "estimated",
            "assumption_ids": ["ECON-03"],
            "data_window": win,
        },
        "delta_j_p50": {
            "value": -25000.0,
            "unit": "currency",
            "classification": "estimated",
            "assumption_ids": ["ECON-01"],
            "data_window": win,
        },
        "b_star": {
            "value": 2.0e-4,
            "unit": "1/h",
            "classification": "calculated",
            "assumption_ids": ["ECON-01"],
            "data_window": win,
        },
        "b_fitted": {
            "value": 8.0e-4,
            "unit": "1/h",
            "classification": "estimated",
            "assumption_ids": ["HT-01"],
            "data_window": win,
        },
        "options": {
            "continue": {
                "name": "continue",
                "expected_cost": 120000.0,
                "p10": 100000.0,
                "p90": 140000.0,
            },
            "clean_now": {
                "name": "clean_now",
                "expected_cost": 95000.0,
                "p10": 80000.0,
                "p90": 110000.0,
            },
            "clean_later": {
                "name": "clean_later (unavailable)",
                "expected_cost": math.nan,
                "explanation": "No interior optimum within horizon.",
            },
        },
        "spearman_ranking": [
            ["eta_clean", -0.20],
            ["fuel_price_per_gj", -0.65],
            ["b_growth", -0.45],
        ],
        "assumption_ids": ["ECON-01", "ECON-03"],
    }


def test_options_table_marks_nan_clean_later_not_applicable() -> None:
    rows = options_table(_sample_decision_payload())
    assert len(rows) == 3
    by_key = {r["key"]: r for r in rows}
    assert by_key["continue"]["status_flag"] == "evaluated"
    assert by_key["clean_later"]["status_flag"] == "not applicable"
    assert "No interior optimum" in by_key["clean_later"]["explanation"]
    for row in rows:
        assert_display_contract(row["expected_cost"])


def test_sensitivity_table_labels_sorts_and_builds_bar_chart() -> None:
    rows = sensitivity_table(_sample_decision_payload())
    assert [r["input_key"] for r in rows] == ["fuel_price_per_gj", "b_growth", "eta_clean"]
    assert rows[0]["label"] == "Fuel price"
    assert rows[1]["label"] == "Fouling growth rate b"
    for r in rows:
        assert_display_contract(r["rho"])

    fig = sensitivity_bar(rows)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_recommendation_panel_guardrails_and_candidate_numbers() -> None:
    dec = _sample_decision_payload()
    panel = recommendation_panel(dec)
    assert panel["state"] == "candidate_for_review"
    assert panel["badge_level"] == "warning"
    assert_display_contract(panel["p_clean_better"])
    assert_display_contract(panel["b_star"])
    assert_display_contract(panel["b_fitted"])
    assert panel["b_star"]["unit"] == "1/h"
    assert panel["b_fitted"]["classification"] == "estimated"

    bad = dict(dec)
    bad["recommendation_text"] = "Operator must clean this exchanger immediately."
    with pytest.raises(ValueError, match="must clean"):
        recommendation_panel(bad)


def test_assumptions_panel_and_disclaimer() -> None:
    register = {
        "ECON-01": {"value": None, "unit": "-", "status": "assumed", "source": "energy balance"},
        "ECON-03": {"value": 0.25, "unit": "-", "status": "assumed", "source": "volatility"},
    }
    rows = assumptions_panel(_sample_decision_payload(), register)
    assert [r["assumption_id"] for r in rows] == ["ECON-01", "ECON-03"]
    for r in rows:
        assert_display_contract(r["value"])

    with pytest.raises(KeyError):
        assumptions_panel({"assumption_ids": ["UNKNOWN-99"]}, register)

    disc = decision_disclaimer()
    assert "does not issue operating or maintenance instructions" in disc
