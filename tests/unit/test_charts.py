"""Unit tests for Plotly chart builders."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from app.components.charts import rf_trend_figure


def _sample_steady_df(*, with_band: bool = True) -> pd.DataFrame:
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=6, freq="h", tz="UTC")
    data: dict[str, object] = {
        "timestamp": ts,
        "steady": [True, True, True, True, True, True],
        "rf_cal_m2kw": [0.0, 1e-5, 2e-5, -5e-6, 3e-5, 4e-5],
    }
    if with_band:
        data["rf_p5"] = [v - 1e-5 for v in [0.0, 1e-5, 2e-5, -5e-6, 3e-5, 4e-5]]
        data["rf_p95"] = [v + 1e-5 for v in [0.0, 1e-5, 2e-5, -5e-6, 3e-5, 4e-5]]
    return pd.DataFrame(data)


def test_rf_trend_figure_traces_and_axis_titles() -> None:
    fig_abs = rf_trend_figure(_sample_steady_df(with_band=True), mode="absolute")
    assert isinstance(fig_abs, go.Figure)
    assert len(fig_abs.data) >= 3  # P95, P5 fill, steady trace
    assert "m²·K/W" in str(fig_abs.layout.yaxis.title.text)
    assert "absolute" in str(fig_abs.layout.yaxis.title.text)

    fig_rel = rf_trend_figure(_sample_steady_df(with_band=False), mode="relative")
    assert len(fig_rel.data) == 1  # band absent when rf_p5/rf_p95 absent
    assert "relative" in str(fig_rel.layout.yaxis.title.text)


def test_rf_trend_figure_zero_line_and_annotation() -> None:
    fig = rf_trend_figure(_sample_steady_df(with_band=True), mode="absolute")
    assert len(fig.layout.shapes) >= 1
    assert any(s.y0 == 0.0 and s.y1 == 0.0 for s in fig.layout.shapes)
    assert any("calculated" in str(a.text) for a in fig.layout.annotations)


def test_rf_trend_figure_empty_df_raises() -> None:
    empty = pd.DataFrame({"timestamp": [], "steady": [], "rf_cal_m2kw": []})
    with pytest.raises(ValueError, match="empty"):
        rf_trend_figure(empty, mode="relative")
