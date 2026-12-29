"""Pipeline orchestration for gated Kern-Seaton fouling forecasts."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from refineguard.analysis.reference import mann_kendall_test
from refineguard.config import Thresholds
from refineguard.forecasting.benchmarks import linear_interval, theil_sen_forecast
from refineguard.forecasting.gating import ForecastStatus, gate_forecast
from refineguard.forecasting.kern_seaton import (
    KernSeatonFit,
    fit_kern_seaton,
    kern_seaton_forecast_interval,
)
from refineguard.forecasting.validation import (
    OriginScore,
    adoption_decision,
    envelope_check,
    evaluate_rolling,
)

_SECONDS_PER_DAY: float = 86400.0
_MIN_TRAIN_POINTS: int = 50
_ROLLING_GAP_STEPS: int = 24  # 1 day at hourly resolution
_HORIZON_DAYS_ROLLING: float = 7.0
_ENVELOPE_PROXY_DAYS: float = 7.0


def run_forecast_with_diagnostics(
    results_with_rf: pd.DataFrame,
    since: pd.Timestamp,
    horizon_days: int,
    thresholds: Thresholds,
    step_hours: float,
) -> tuple[
    ForecastStatus,
    dict[str, np.ndarray] | None,
    KernSeatonFit | None,
    list[OriginScore],
    tuple[bool, str],
]:
    """Run forecast fitting, validation, and gating, returning full diagnostics.

    Notes
    -----
    - Fits ``rf_cal_m2kw`` (in absolute mode if calibrated, or relative to the
      first steady row in relative mode; see ``reference.py``).
    - Rolling-origin validation uses ``gap = 24`` steps (1 day at hourly
      resolution) and a 7-day rolling horizon.
    - Operating-envelope check uses the last 7 days of inputs as a **proxy**
      for future forecast conditions (a limited check, not a predictive
      envelope).
    """
    if step_hours <= 0.0:
        raise ValueError(f"step_hours must be > 0, got {step_hours!r}")

    ts = pd.to_datetime(results_with_rf["timestamp"], utc=True)
    since_utc = since.tz_localize("UTC") if since.tzinfo is None else since.tz_convert("UTC")
    steady_mask = (
        (ts >= since_utc)
        & results_with_rf["steady"].astype(bool)
        & results_with_rf["rf_cal_m2kw"].notna()
    )
    sub = results_with_rf.loc[steady_mask].sort_values("timestamp").reset_index(drop=True)
    ts_sub = pd.to_datetime(sub["timestamp"], utc=True)
    rf_sub = sub["rf_cal_m2kw"].astype(float)

    if len(sub) > 0:
        days_since_clean = float((ts_sub.max() - since_utc).total_seconds() / _SECONDS_PER_DAY)
    else:
        days_since_clean = 0.0

    if len(sub) < _MIN_TRAIN_POINTS:
        status = ForecastStatus(
            state="suppressed",
            reasons=(
                f"insufficient steady points since clean ({len(sub)} < {_MIN_TRAIN_POINTS})",
            ),
            physics_model="kern_seaton",
            fit_window_start=pd.Timestamp(ts_sub.min()) if not ts_sub.empty else None,
            fit_window_end=pd.Timestamp(ts_sub.max()) if not ts_sub.empty else None,
            n_points=int(len(sub)),
            days_since_clean=days_since_clean,
        )
        return status, None, None, [], (False, "insufficient steady points")

    t_hours = (ts_sub - since_utc).dt.total_seconds().to_numpy(dtype=float) / 3600.0
    r_values = rf_sub.to_numpy(dtype=float)

    _, _, mk_p = mann_kendall_test(r_values)
    mk_slope = float(theilslopes(r_values, t_hours).slope)

    fit = fit_kern_seaton(t_hours, r_values)
    horizon_steps = max(1, int(round(_HORIZON_DAYS_ROLLING * 24.0 / step_hours)))
    step_stride = max(1, horizon_steps // 2)
    scores = evaluate_rolling(
        t_hours=t_hours,
        r_values=r_values,
        min_train=_MIN_TRAIN_POINTS,
        horizon=horizon_steps,
        step=step_stride,
        gap=_ROLLING_GAP_STEPS,
    )
    adopt_ok, adopt_reason = adoption_decision(scores, min_origins=3)

    env_cols = ["m_cold_kg_s", "m_hot_kg_s", "t_hot_in_c", "t_cold_in_c"]
    if all(col in sub.columns for col in env_cols):
        cutoff = ts_sub.max() - pd.Timedelta(days=_ENVELOPE_PROXY_DAYS)
        proxy_df = sub.loc[ts_sub >= cutoff, env_cols]
        env_ok, env_reason = envelope_check(
            sub[env_cols], proxy_df, thresholds.forecast_envelope_rel
        )
    else:
        env_ok, env_reason = True, "envelope columns unavailable; check skipped"

    status = gate_forecast(
        rf_steady_since_clean=rf_sub,
        timestamps=ts_sub,
        days_since_clean=days_since_clean,
        mk_p_value=mk_p,
        mk_slope=mk_slope,
        adoption_ok=adopt_ok,
        adoption_reason=adopt_reason,
        envelope_ok=env_ok,
        envelope_reason=env_reason,
        thresholds=thresholds,
    )

    if status.state != "supported":
        return status, None, fit, scores, (adopt_ok, adopt_reason)

    t_last = float(t_hours[-1])
    t_future_hours = np.arange(
        t_last + step_hours,
        t_last + float(horizon_days) * 24.0 + 0.5 * step_hours,
        step_hours,
        dtype=float,
    )
    t_rel_future = t_future_hours - float(t_hours[0])
    mean_k, lo_k, hi_k = kern_seaton_forecast_interval(fit, t_rel_future)
    mean_b, _, _ = theil_sen_forecast(t_hours - t_hours[0], r_values, t_rel_future)
    _, lo_b, hi_b = linear_interval(t_hours - t_hours[0], r_values, t_rel_future)

    if not math.isfinite(float(np.mean(mean_k))):
        return status, None, fit, scores, (adopt_ok, adopt_reason)

    payload: dict[str, np.ndarray] = {
        "t_future_hours": t_future_hours,
        "mean": mean_k,
        "lower": lo_k,
        "upper": hi_k,
        "bench_mean": mean_b,
        "bench_lower": lo_b,
        "bench_upper": hi_b,
    }
    return status, payload, fit, scores, (adopt_ok, adopt_reason)


def run_forecast(
    results_with_rf: pd.DataFrame,
    since: pd.Timestamp,
    horizon_days: int,
    thresholds: Thresholds,
    step_hours: float,
) -> tuple[ForecastStatus, dict[str, np.ndarray] | None]:
    """Run gated forecast pipeline and return ``(status, payload_or_none)``."""
    status, payload, _, _, _ = run_forecast_with_diagnostics(
        results_with_rf=results_with_rf,
        since=since,
        horizon_days=horizon_days,
        thresholds=thresholds,
        step_hours=step_hours,
    )
    return status, payload
