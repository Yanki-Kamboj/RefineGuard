"""Plotly chart builders for RefineGuard (pure figure builders, no Streamlit calls)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def rf_trend_figure(steady_df: pd.DataFrame, mode: str) -> go.Figure:
    """Build a Plotly R_f trend figure for steady rows with optional P5-P95 band."""
    if steady_df.empty:
        raise ValueError("Cannot build R_f trend chart: steady_df is empty.")

    if "steady" in steady_df.columns:
        plot_df = steady_df[steady_df["steady"].astype(bool)].copy()
    else:
        plot_df = steady_df.copy()

    if "timestamp" not in plot_df.columns or "rf_cal_m2kw" not in plot_df.columns:
        raise ValueError(
            "steady_df must include 'timestamp' and 'rf_cal_m2kw' columns."
        )

    plot_df = plot_df.dropna(subset=["timestamp", "rf_cal_m2kw"])
    if plot_df.empty:
        raise ValueError("Cannot build R_f trend chart: no valid steady R_f points.")

    y_title = (
        "R_f [m²·K/W], absolute"
        if mode == "absolute"
        else "R_f change [m²·K/W], relative"
    )

    fig = go.Figure()

    has_band = "rf_p5" in plot_df.columns and "rf_p95" in plot_df.columns
    if has_band:
        band_df = plot_df.dropna(subset=["rf_p5", "rf_p95"])
        if not band_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=band_df["timestamp"],
                    y=band_df["rf_p95"],
                    mode="lines",
                    line={"width": 0},
                    name="P95",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=band_df["timestamp"],
                    y=band_df["rf_p5"],
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor="rgba(31, 119, 180, 0.2)",
                    name="P5-P95 band",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=plot_df["timestamp"],
            y=plot_df["rf_cal_m2kw"],
            mode="lines+markers",
            name="R_f steady",
            line={"color": "#1f77b4", "width": 2},
            marker={"size": 4},
        )
    )

    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="gray",
        annotation_text="clean reference",
        annotation_position="bottom right",
    )

    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.01,
        y=0.98,
        text="calculated, P5-P95 band",
        showarrow=False,
        xanchor="left",
        yanchor="top",
    )

    fig.update_layout(
        xaxis_title="Timestamp (UTC)",
        yaxis_title=y_title,
        yaxis={"autorange": True},
        hovermode="x unified",
        margin={"l": 60, "r": 20, "t": 40, "b": 50},
    )
    return fig


def balance_histogram(steady_df: pd.DataFrame, tolerance_pct: float = 5.0) -> go.Figure:
    """Build a Plotly histogram of steady ``balance_error_pct`` with ±tolerance lines."""
    if steady_df.empty or "balance_error_pct" not in steady_df.columns:
        raise ValueError("Cannot build balance histogram: balance_error_pct missing or empty.")

    plot_df = (
        steady_df[steady_df["steady"].astype(bool)]
        if "steady" in steady_df.columns
        else steady_df
    )
    errors = plot_df["balance_error_pct"].dropna()
    if errors.empty:
        raise ValueError("Cannot build balance histogram: no finite steady balance errors.")

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=errors,
            name="Steady balance error (%)",
            marker_color="#1f77b4",
            opacity=0.8,
        )
    )
    fig.add_vline(
        x=-tolerance_pct,
        line_dash="dash",
        line_color="orange",
        annotation_text=f"-{tolerance_pct:.0f}%",
    )
    fig.add_vline(
        x=tolerance_pct,
        line_dash="dash",
        line_color="orange",
        annotation_text=f"+{tolerance_pct:.0f}%",
    )
    fig.update_layout(
        xaxis_title="Energy balance error [%] (calculated)",
        yaxis_title="Steady row count",
        margin={"l": 60, "r": 20, "t": 40, "b": 50},
    )
    return fig


def sensitivity_bar(ranking: list[dict[str, object]]) -> go.Figure:
    """Build a horizontal bar chart of Spearman rank correlations."""
    if not ranking:
        raise ValueError("Cannot build sensitivity chart: ranking is empty.")

    labels = [str(row["label"]) for row in reversed(ranking)]
    values = [
        float(row["rho"]["value"])  # type: ignore[index]
        for row in reversed(ranking)
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=["#1f77b4" if v >= 0.0 else "#ff7f0e" for v in values],
        )
    )
    fig.add_vline(x=0.0, line_color="gray", line_dash="dash")
    fig.update_layout(
        xaxis_title="Spearman rank correlation rho [-] (calculated)",
        yaxis_title="Uncertain input",
        margin={"l": 140, "r": 20, "t": 30, "b": 50},
    )
    return fig
