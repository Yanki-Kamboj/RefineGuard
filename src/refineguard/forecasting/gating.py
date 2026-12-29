"""Pure gating logic controlling when a physics forecast may be displayed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from refineguard.config import Thresholds
from refineguard.diagnosis.classes import MK_ALPHA

ForecastState = Literal["supported", "suppressed", "benchmark_only"]


@dataclass(frozen=True)
class ForecastStatus:
    """Immutable forecast gating status and explanatory metadata."""

    state: ForecastState
    reasons: tuple[str, ...]
    physics_model: str
    fit_window_start: pd.Timestamp | None
    fit_window_end: pd.Timestamp | None
    n_points: int
    days_since_clean: float | None


def gate_forecast(
    rf_steady_since_clean: pd.Series,
    timestamps: pd.Series,
    days_since_clean: float | None,
    mk_p_value: float,
    mk_slope: float,
    adoption_ok: bool,
    adoption_reason: str,
    envelope_ok: bool,
    envelope_reason: str,
    thresholds: Thresholds,
) -> ForecastStatus:
    """Evaluate forecast gates in strict priority order.

    Gate order (G1 suppresses even if G2 would benchmark):
    - **G1** ``days_since_clean < thresholds.forecast_min_days`` -> ``suppressed``
    - **G2** ``mk_p_value >= MK_ALPHA`` or ``mk_slope <= 0`` -> ``benchmark_only``
    - **G3** ``not adoption_ok`` -> ``benchmark_only``
    - **G4** ``not envelope_ok`` -> ``suppressed``
    If all gates pass, returns ``state="supported"``, ``reasons=()``,
    ``physics_model="kern_seaton"``.
    """
    valid_ts = pd.to_datetime(timestamps.dropna(), utc=True)
    start_ts = pd.Timestamp(valid_ts.min()) if not valid_ts.empty else None
    end_ts = pd.Timestamp(valid_ts.max()) if not valid_ts.empty else None
    n_pts = int(rf_steady_since_clean.dropna().size)

    suppressed_reasons: list[str] = []
    benchmark_reasons: list[str] = []

    # G1: minimum days since last clean (highest priority suppression)
    if days_since_clean is None or days_since_clean < thresholds.forecast_min_days:
        suppressed_reasons.append(
            f"fewer than {thresholds.forecast_min_days} days since last clean"
        )

    # G2: trend significance
    if mk_p_value >= MK_ALPHA or mk_slope <= 0.0:
        benchmark_reasons.append("no significant growth trend")

    # G3: rolling-origin adoption gate
    if not adoption_ok:
        benchmark_reasons.append(adoption_reason)

    # G4: operating-envelope gate (suppression)
    if not envelope_ok:
        suppressed_reasons.append(envelope_reason)

    if suppressed_reasons:
        return ForecastStatus(
            state="suppressed",
            reasons=tuple([*suppressed_reasons, *benchmark_reasons]),
            physics_model="kern_seaton",
            fit_window_start=start_ts,
            fit_window_end=end_ts,
            n_points=n_pts,
            days_since_clean=days_since_clean,
        )

    if benchmark_reasons:
        return ForecastStatus(
            state="benchmark_only",
            reasons=tuple(benchmark_reasons),
            physics_model="theil_sen",
            fit_window_start=start_ts,
            fit_window_end=end_ts,
            n_points=n_pts,
            days_since_clean=days_since_clean,
        )

    return ForecastStatus(
        state="supported",
        reasons=(),
        physics_model="kern_seaton",
        fit_window_start=start_ts,
        fit_window_end=end_ts,
        n_points=n_pts,
        days_since_clean=days_since_clean,
    )


def gate_reason_text(status: ForecastStatus) -> str:
    """Format a single human-readable status sentence for the dashboard."""
    if status.state == "supported":
        return (
            f"Physics forecast ({status.physics_model}) is supported over "
            f"{status.n_points} steady points."
        )
    reason_str = "; ".join(status.reasons) if status.reasons else "gate conditions not met"
    if status.state == "benchmark_only":
        return f"Benchmark forecast only: {reason_str}."
    return f"Forecast suppressed: {reason_str}."
