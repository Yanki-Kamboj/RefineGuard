"""Rolling-origin validation, adoption decision, and operating-envelope checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from refineguard.forecasting.benchmarks import linear_interval, theil_sen_forecast
from refineguard.forecasting.kern_seaton import fit_kern_seaton, kern_seaton_forecast_interval

_FLOW_COLUMNS: tuple[str, ...] = ("m_cold_kg_s", "m_hot_kg_s")
_TEMP_COLUMNS: tuple[str, ...] = ("t_hot_in_c", "t_cold_in_c")


@dataclass(frozen=True)
class OriginScore:
    """Validation metrics for one rolling-origin forecast split."""

    origin_index: int
    mae_kern: float
    mae_bench: float
    rmse_kern: float
    rmse_bench: float
    interval_coverage_kern: float
    interval_coverage_bench: float


def rolling_origin_splits(
    n: int,
    min_train: int,
    horizon: int,
    step: int,
    gap: int,
) -> list[tuple[int, int, int]]:
    """Generate ``(train_end_idx, test_start_idx, test_end_idx)`` splits.

    Note
    ----
    For hourly data with temporal autocorrelation, Phase 7 validation should
    set ``gap`` equal to the autocorrelation length.
    """
    if min_train <= 0 or horizon <= 0 or step <= 0 or gap < 0:
        raise ValueError("min_train, horizon, step must be > 0 and gap must be >= 0.")

    splits: list[tuple[int, int, int]] = []
    train_end = min_train
    while train_end + gap + horizon <= n:
        test_start = train_end + gap
        test_end = test_start + horizon
        splits.append((train_end, test_start, test_end))
        train_end += step
    return splits


def evaluate_rolling(
    t_hours: NDArray[np.float64],
    r_values: NDArray[np.float64],
    min_train: int,
    horizon: int,
    step: int,
    gap: int,
) -> list[OriginScore]:
    """Evaluate Kern-Seaton against Theil-Sen across rolling-origin splits."""
    t_arr = np.asarray(t_hours, dtype=np.float64)
    r_arr = np.asarray(r_values, dtype=np.float64)
    splits = rolling_origin_splits(int(t_arr.size), min_train, horizon, step, gap)

    scores: list[OriginScore] = []
    for origin_idx, (train_end, test_start, test_end) in enumerate(splits):
        t_origin = t_arr[0]
        t_train = t_arr[:train_end] - t_origin
        r_train = r_arr[:train_end]
        t_test = t_arr[test_start:test_end] - t_origin
        r_test = r_arr[test_start:test_end]

        fit = fit_kern_seaton(t_train, r_train)
        pred_k, lo_k, hi_k = kern_seaton_forecast_interval(fit, t_test)
        pred_b, _, _ = theil_sen_forecast(t_train, r_train, t_test)
        _, lo_b, hi_b = linear_interval(t_train, r_train, t_test)

        err_k = pred_k - r_test
        err_b = pred_b - r_test
        cov_k = float(np.mean((r_test >= lo_k) & (r_test <= hi_k)))
        cov_b = float(np.mean((r_test >= lo_b) & (r_test <= hi_b)))

        scores.append(
            OriginScore(
                origin_index=origin_idx,
                mae_kern=float(np.mean(np.abs(err_k))),
                mae_bench=float(np.mean(np.abs(err_b))),
                rmse_kern=float(np.sqrt(np.mean(err_k * err_k))),
                rmse_bench=float(np.sqrt(np.mean(err_b * err_b))),
                interval_coverage_kern=cov_k,
                interval_coverage_bench=cov_b,
            )
        )
    return scores


def adoption_decision(
    scores: list[OriginScore],
    min_origins: int = 3,
) -> tuple[bool, str]:
    """Decide whether to adopt the Kern-Seaton forecast over the benchmark."""
    if len(scores) < min_origins:
        return (
            False,
            f"failed minimum origins requirement ({len(scores)} < {min_origins})",
        )

    mean_mae_k = float(np.mean([s.mae_kern for s in scores]))
    mean_mae_b = float(np.mean([s.mae_bench for s in scores]))
    if not (mean_mae_k < mean_mae_b):
        return (
            False,
            f"failed MAE criterion (Kern-Seaton {mean_mae_k:.3e} >= benchmark {mean_mae_b:.3e})",
        )

    mean_cov_k = float(np.mean([s.interval_coverage_kern for s in scores]))
    if not (0.80 <= mean_cov_k <= 0.97):
        return (
            False,
            f"failed interval coverage criterion ({mean_cov_k:.3f} outside [0.80, 0.97])",
        )

    return (
        True,
        f"adopted (mean MAE {mean_mae_k:.3e} < {mean_mae_b:.3e}, coverage={mean_cov_k:.3f})",
    )


def envelope_check(
    fit_window_inputs: pd.DataFrame,
    forecast_inputs: pd.DataFrame,
    rel: float,
) -> tuple[bool, str]:
    """Check whether forecast driving inputs remain inside the fit-window envelope.

    Uses relative deviation ``|mu_fc - mu_fit| / |mu_fit| <= rel`` for flows and
    absolute band ``|mu_fc - mu_fit| <= rel * |mu_fit|`` for temperatures.
    """
    if rel < 0.0:
        raise ValueError(f"rel must be >= 0, got {rel!r}")

    for col in (*_FLOW_COLUMNS, *_TEMP_COLUMNS):
        mu_fit = float(fit_window_inputs[col].mean())
        mu_fc = float(forecast_inputs[col].mean())
        tol = rel * abs(mu_fit)
        if abs(mu_fc - mu_fit) > tol:
            return (
                False,
                f"{col} forecast mean {mu_fc:.2f} outside envelope "
                f"{mu_fit:.2f} +/- {tol:.2f}",
            )
    return True, "forecast inputs within operating envelope"
