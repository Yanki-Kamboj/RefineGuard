"""Unit tests for Performance & Fouling evidence view-models and balance histogram."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import pytest

from app.components.charts import balance_histogram
from app.components.evidence import (
    balance_summary,
    forecast_panel,
    reference_table,
    uncertainty_note,
)


def test_balance_summary_counts_and_empty_handling() -> None:
    df = pd.DataFrame(
        {
            "steady": [True, True, True, True, False],
            "balance_error_pct": [1.0, -2.5, 4.9, 7.5, 0.0],
        }
    )
    res = balance_summary(df, data_window="2026-01-01..2026-01-02")
    assert res["within_count"]["value"] == 3
    assert res["total_count"]["value"] == 4
    assert res["pass_pct"]["value"] == pytest.approx(75.0)
    assert res["pass_pct"]["classification"] == "calculated"
    assert res["pass_pct"]["assumption_ids"] == ["ENERGY-01"]

    empty = pd.DataFrame({"steady": [], "balance_error_pct": []})
    res_empty = balance_summary(empty)
    assert res_empty["total_count"]["value"] == 0
    assert math.isnan(float(res_empty["median_error_pct"]["raw_value"]))


def test_reference_table_preserves_order_and_keys() -> None:
    wins = [
        {
            "start": "2026-01-01T00:00:00Z",
            "end": "2026-01-03T00:00:00Z",
            "n_steady": 48,
            "ratio": 0.98,
            "mk_p_value": 0.42,
            "accepted": True,
            "reason": "qualified",
        },
        {
            "start": "2026-01-10T00:00:00Z",
            "end": "2026-01-11T00:00:00Z",
            "n_steady": 20,
            "ratio": 0.91,
            "mk_p_value": 0.01,
            "accepted": False,
            "reason": "rejected due to upward trend",
        },
    ]
    rows = reference_table(wins, data_window="w")
    assert len(rows) == 2
    assert rows[0]["accepted"] is True and rows[1]["accepted"] is False
    assert rows[0]["ratio"]["classification"] == "estimated"
    assert {"start", "end", "n_steady", "ratio", "mk_p_value", "accepted", "reason"} <= set(
        rows[0].keys()
    )


def test_forecast_panel_states_and_forbidden_word_guard() -> None:
    sup = forecast_panel(
        {
            "state": "suppressed",
            "physics_model": "kern_seaton",
            "reasons": ["fewer than 60 days since last clean"],
            "a_fit": {"value": 1e-8},
            "b_fit": {"value": 1e-4},
        }
    )
    assert sup["a_fit"] is None and sup["b_fit"] is None
    assert "fewer than 60 days" in sup["reasons"][0]

    ok = forecast_panel(
        {
            "state": "supported",
            "physics_model": "kern_seaton",
            "reasons": [],
            "data_window": "2026-01-01..2026-03-01",
            "a_fit": {"value": 1.2e-8, "unit": "m²·K/(W·h)", "assumption_ids": ["HT-01"]},
            "b_fit": {"value": 8.0e-4, "unit": "1/h", "assumption_ids": ["HT-01"]},
        }
    )
    assert ok["a_fit"]["classification"] == "estimated"
    assert ok["b_fit"]["classification"] == "estimated"
    assert "HT-01" in ok["b_fit"]["assumption_ids"]

    with pytest.raises(ValueError, match="must clean"):
        forecast_panel({"state": "suppressed", "reasons": ["operator must clean unit"]})


def test_uncertainty_note_and_balance_histogram() -> None:
    note = uncertainty_note({"mode": "absolute"})
    assert "Monte Carlo" in note
    assert "P5" in note

    df = pd.DataFrame(
        {
            "steady": [True, True, True, True],
            "balance_error_pct": [-3.0, -1.0, 2.0, 6.0],
        }
    )
    fig = balance_histogram(df, tolerance_pct=5.0)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert isinstance(fig.data[0], go.Histogram)
    assert any(s.x0 == 5.0 or s.x0 == -5.0 for s in fig.layout.shapes)
