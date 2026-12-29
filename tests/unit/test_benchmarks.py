"""Unit tests for the Theil-Sen linear benchmark and OLS prediction intervals."""

from __future__ import annotations

import numpy as np
import pytest

from refineguard.forecasting.benchmarks import linear_interval, theil_sen_forecast


def test_theil_sen_noise_free_and_outlier_robust() -> None:
    t = np.arange(100, dtype=float)
    slope_true, intercept_true = 2.5e-6, 1e-4
    y = intercept_true + slope_true * t
    pred, slope, intercept = theil_sen_forecast(t, y, np.array([150.0]))
    assert slope == pytest.approx(slope_true, rel=1e-9)
    assert intercept == pytest.approx(intercept_true, abs=1e-9)
    assert pred[0] == pytest.approx(intercept_true + slope_true * 150.0, rel=1e-9)

    y_out = y.copy()
    y_out[50] = y_out[50] + 1e-2  # huge single outlier
    _, slope_out, _ = theil_sen_forecast(t, y_out, np.array([150.0]))
    assert slope_out == pytest.approx(slope_true, rel=0.05)


def test_linear_interval_coverage_noisy_series() -> None:
    rng = np.random.default_rng(8)
    t_train = np.arange(100, dtype=float)
    t_test = np.arange(100, 300, dtype=float)
    sigma = 1e-5
    y_train = 1e-4 + 1e-6 * t_train + rng.normal(0.0, sigma, size=len(t_train))
    y_test = 1e-4 + 1e-6 * t_test + rng.normal(0.0, sigma, size=len(t_test))

    _, lo, hi = linear_interval(t_train, y_train, t_test)
    cov = float(np.mean((y_test >= lo) & (y_test <= hi)))
    # Observed coverage on seed 8 lies within [0.80, 1.00] (nominal 90%).
    assert 0.80 <= cov <= 1.00
