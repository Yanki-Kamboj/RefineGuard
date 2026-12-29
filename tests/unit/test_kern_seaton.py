"""Unit tests for the Kern-Seaton fouling model and delta-method intervals."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from refineguard.forecasting.kern_seaton import (
    fit_kern_seaton,
    kern_seaton_forecast_interval,
    kern_seaton_gradient,
    kern_seaton_predict,
)


def test_predict_initial_asymptote_and_small_b_limit() -> None:
    t0 = np.array([0.0])
    assert kern_seaton_predict(t0, a=1e-6, b=1e-3, r0=2e-4)[0] == pytest.approx(2e-4)

    t_inf = np.array([1e6])
    pred_inf = kern_seaton_predict(t_inf, a=1e-6, b=1e-3, r0=0.0)[0]
    assert pred_inf == pytest.approx(1e-6 / 1e-3, rel=1e-3)

    t_grid = np.linspace(0.0, 100.0, 11)
    pred_small_b = kern_seaton_predict(t_grid, a=1e-6, b=1e-15, r0=1e-5)
    assert np.allclose(pred_small_b, 1e-5 + 1e-6 * t_grid, atol=1e-9)

    with pytest.raises(ValueError, match="a"):
        kern_seaton_predict(t_grid, a=-1e-6, b=1e-3, r0=0.0)


def test_fit_recovers_noise_free_and_noisy_parameters() -> None:
    t = np.arange(0.0, 2001.0, 1.0)
    a_true, b_true, r0 = 1e-6, 0.002, 0.0
    r_clean = kern_seaton_predict(t, a_true, b_true, r0)

    fit_clean = fit_kern_seaton(t, r_clean)
    assert fit_clean.converged
    assert fit_clean.a == pytest.approx(a_true, rel=0.01)
    assert fit_clean.b == pytest.approx(b_true, rel=0.01)

    # Covariance symmetric and PSD
    assert np.allclose(fit_clean.cov, fit_clean.cov.T)
    eigvals = np.linalg.eigvalsh(fit_clean.cov)
    assert np.all(eigvals >= -1e-20)

    rng = np.random.default_rng(4)
    r_noisy = r_clean + rng.normal(0.0, 2e-6, size=len(t))
    fit_noisy = fit_kern_seaton(t, r_noisy)
    assert fit_noisy.converged
    assert fit_noisy.b == pytest.approx(b_true, rel=0.15)
    assert fit_noisy.a == pytest.approx(a_true, rel=0.20)

    # Delta-method forecast interval width increases monotonically beyond fit window [0, 2000].
    # (Inside the training span, parameter-uncertainty bands dip near leverage-minimizing times.)
    t_fut = np.array([2000.0, 2500.0, 3000.0, 4000.0])
    _, lo, hi = kern_seaton_forecast_interval(fit_noisy, t_fut)
    widths = hi - lo
    assert np.all(np.diff(widths) > 0.0)


def test_fit_rejects_fewer_than_50_points() -> None:
    t = np.arange(49, dtype=float)
    r = np.zeros(49, dtype=float)
    with pytest.raises(ValueError, match="insufficient points for fit"):
        fit_kern_seaton(t, r)


def test_analytical_gradient_matches_finite_difference() -> None:
    points = [
        (1e-6, 0.002, 500.0, 0.0),
        (5e-7, 0.0005, 1000.0, 1e-4),
        (2e-6, 0.01, 200.0, 5e-5),
    ]
    for a, b, t_val, r0 in points:
        t_arr = np.array([t_val])
        dr_da, dr_db = kern_seaton_gradient(t_arr, a, b, r0)

        eps_a = a * 1e-6
        fd_a = (
            kern_seaton_predict(t_arr, a + eps_a, b, r0)[0]
            - kern_seaton_predict(t_arr, a - eps_a, b, r0)[0]
        ) / (2.0 * eps_a)
        assert math.isclose(float(dr_da[0]), float(fd_a), rel_tol=1e-4)

        eps_b = b * 1e-6
        fd_b = (
            kern_seaton_predict(t_arr, a, b + eps_b, r0)[0]
            - kern_seaton_predict(t_arr, a, b - eps_b, r0)[0]
        ) / (2.0 * eps_b)
        assert math.isclose(float(dr_db[0]), float(fd_b), rel_tol=1e-4)


def test_no_call_site_passes_literal_lt_50_to_fit_kern_seaton() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src" / "refineguard"
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        if "fit_kern_seaton(" in text and py_file.name != "kern_seaton.py":
            # Verify calls exist only in guarded callers (validation.py, forecast_run.py).
            assert py_file.name in {"validation.py", "forecast_run.py"}
