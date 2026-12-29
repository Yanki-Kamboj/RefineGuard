"""Linear benchmark forecasting using Theil-Sen slope and OLS prediction intervals."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import theilslopes


def theil_sen_forecast(
    t_hours: NDArray[np.float64],
    r_values: NDArray[np.float64],
    t_future: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float, float]:
    """Fit a robust Theil-Sen linear trend and forecast ``t_future``.

    Returns ``(prediction, slope, intercept)``.
    """
    t_arr = np.asarray(t_hours, dtype=np.float64)
    r_arr = np.asarray(r_values, dtype=np.float64)
    t_fut = np.asarray(t_future, dtype=np.float64)

    res = theilslopes(r_arr, t_arr)
    slope = float(res.slope)
    intercept = float(res.intercept)
    pred = intercept + slope * t_fut
    return np.asarray(pred, dtype=np.float64), slope, intercept


def linear_interval(
    t_hours: NDArray[np.float64],
    r_values: NDArray[np.float64],
    t_future: NDArray[np.float64],
    z: float = 1.645,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute OLS linear prediction interval ``mean +/- z * s * sqrt(1 + 1/n + ...)``.

    Uses ``z = 1.645`` (90% two-sided normal interval) by default.
    """
    t_arr = np.asarray(t_hours, dtype=np.float64)
    r_arr = np.asarray(r_values, dtype=np.float64)
    t_fut = np.asarray(t_future, dtype=np.float64)

    n = int(t_arr.size)
    if n < 3:
        raise ValueError(f"linear_interval requires n >= 3, got {n}")

    t_bar = float(np.mean(t_arr))
    r_bar = float(np.mean(r_arr))
    dt = t_arr - t_bar
    sxx = float(np.sum(dt * dt))
    if sxx <= 0.0:
        raise ValueError("t_hours must have positive variance.")

    slope = float(np.sum(dt * (r_arr - r_bar))) / sxx
    intercept = r_bar - slope * t_bar
    residuals = r_arr - (intercept + slope * t_arr)
    s = float(np.sqrt(np.sum(residuals * residuals) / float(n - 2)))

    mean = intercept + slope * t_fut
    half_width = z * s * np.sqrt(1.0 + (1.0 / float(n)) + ((t_fut - t_bar) ** 2) / sxx)
    return (
        np.asarray(mean, dtype=np.float64),
        np.asarray(mean - half_width, dtype=np.float64),
        np.asarray(mean + half_width, dtype=np.float64),
    )
