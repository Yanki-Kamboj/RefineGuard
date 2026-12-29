"""Unit tests for clean-reference windowing, Mann-Kendall, and calibration."""

from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd
import pytest

from refineguard.analysis.reference import (
    ReferenceWindow,
    calibrated_rf,
    calibration_factor,
    candidate_windows,
    mann_kendall_test,
    qualify_window,
    qualify_window_reason,
    reference_residual_drift,
)
from refineguard.config import Thresholds


def _make_results(n_hours: int = 200, rf_slope: float = 0.0) -> pd.DataFrame:
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=n_hours, freq="1h")
    rf = 1e-4 + rf_slope * np.arange(n_hours, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "steady": [True] * n_hours,
            "op_mode": ["normal"] * n_hours,
            "balance_error_pct": np.zeros(n_hours),
            "u_act_w_m2k": np.full(n_hours, 450.0),
            "u_clean_phys_w_m2k": np.full(n_hours, 500.0),
            "rf_phys_m2kw": rf,
        }
    )


def test_candidate_windows_empty_and_post_clean_delay() -> None:
    df = _make_results(200)
    th = Thresholds()
    assert candidate_windows(df, [], th) == []

    clean_t = pd.Timestamp("2026-01-01T10:00:00Z")
    wins = candidate_windows(df, [clean_t], th)
    assert len(wins) == 1
    assert wins[0][0] >= clean_t + pd.Timedelta(hours=th.reference_post_clean_hours)


def test_qualify_window_accepts_flat_and_rejects_upward_trend() -> None:
    th = Thresholds()
    df_flat = _make_results(60, rf_slope=0.0)
    start, end = df_flat["timestamp"].iloc[0], df_flat["timestamp"].iloc[-1]
    win = qualify_window(df_flat, start, end, th)
    assert win is not None
    assert win.ratio == pytest.approx(450.0 / 500.0)

    df_up = _make_results(60, rf_slope=1e-6)
    ok, reason = qualify_window_reason(df_up, start, end, th)
    assert ok is False
    assert "upward trend" in reason


def test_mann_kendall_hand_computed_6_points() -> None:
    # Hand computation on x = [1, 3, 2, 5, 4, 6] (n = 6, no ties):
    # Pairs (i < j):
    # i=0 (1): vs 3(+), 2(+), 5(+), 4(+), 6(+) -> +5
    # i=1 (3): vs 2(-), 5(+), 4(+), 6(+)       -> +2
    # i=2 (2): vs 5(+), 4(+), 6(+)             -> +3
    # i=3 (5): vs 4(-), 6(+)                   ->  0
    # i=4 (4): vs 6(+)                         -> +1
    # Total S = 5 + 2 + 3 + 0 + 1 = 11.
    # Var(S) = 6 * 5 * (12 + 5) / 18 = 510 / 18 = 28.333333...
    s_stat, var_s, _ = mann_kendall_test([1.0, 3.0, 2.0, 5.0, 4.0, 6.0])
    assert s_stat == 11.0
    assert var_s == pytest.approx(6 * 5 * 17 / 18.0, abs=1e-12)


def test_mann_kendall_p_values_monotonic_and_random() -> None:
    _, _, p_mono = mann_kendall_test(np.arange(50, dtype=float))
    assert p_mono < 0.001

    n_sig = 0
    for seed in range(20):
        rng = random.Random(9 + seed)
        vals = [rng.random() for _ in range(50)]
        _, _, p_rand = mann_kendall_test(vals)
        if p_rand < 0.05:
            n_sig += 1
    assert n_sig < 3


def test_calibration_factor_separation_min_windows_and_median() -> None:
    t0 = pd.Timestamp("2026-01-01T00:00:00Z")
    w1 = ReferenceWindow(t0, t0 + pd.Timedelta(hours=48), 49, 450.0, 500.0, 0.90, 0.5, True)
    # 3 days apart -> should be dropped against w1
    w2 = ReferenceWindow(
        t0 + pd.Timedelta(days=3), t0 + pd.Timedelta(days=5), 49, 460.0, 500.0, 0.92, 0.5, True
    )
    w3 = ReferenceWindow(
        t0 + pd.Timedelta(days=10), t0 + pd.Timedelta(days=12), 49, 440.0, 500.0, 0.88, 0.5, True
    )
    w4 = ReferenceWindow(
        t0 + pd.Timedelta(days=20), t0 + pd.Timedelta(days=22), 49, 470.0, 500.0, 0.94, 0.5, True
    )

    assert calibration_factor([w1, w2, w3], min_windows=3) is None

    res = calibration_factor([w1, w2, w3, w4], min_windows=3, min_separation_days=7.0)
    assert res is not None
    # Accepted ratios: 0.90, 0.88, 0.94 -> median = 0.90
    assert res.value == pytest.approx(0.90)
    assert res.method == "kappa_median_over_reference_windows"
    assert res.uncertainty is not None


def test_calibrated_rf_relative_and_immutability_and_drift() -> None:
    df = _make_results(10, rf_slope=1e-5)
    df_orig = df.copy(deep=True)
    rel = calibrated_rf(df, kappa_result=None)
    pd.testing.assert_frame_equal(df, df_orig)
    assert (rel["rf_mode"] == "relative").all()
    assert rel["rf_cal_m2kw"].iloc[0] == pytest.approx(0.0)
    assert math.isnan(float(rel["u_clean_cal_w_m2k"].iloc[0]))

    t0 = pd.Timestamp("2026-01-01T00:00:00Z")
    w = ReferenceWindow(t0, t0 + pd.Timedelta(hours=48), 49, 450.0, 500.0, 0.90, 0.5, True)
    kappa = calibration_factor([w], min_windows=1)
    assert kappa is not None
    # Force large drift window
    w_drift = ReferenceWindow(t0, t0 + pd.Timedelta(hours=48), 49, 250.0, 500.0, 0.50, 0.5, True)
    assert reference_residual_drift([w_drift], kappa, tolerance=0.05) == ("reference_invalid",)
