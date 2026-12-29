"""Unit tests for average cycle cost rate and optimal cleaning interval."""

from __future__ import annotations

import math

import pytest

from refineguard.economics.cleaning_optimum import average_cost_rate, optimal_interval


def test_average_cost_rate_constant_closed_form() -> None:
    c0 = 25.0
    c_total = 10_000.0
    for t_val in (100.0, 500.0, 1000.0):
        expected = c0 + c_total / t_val
        got = average_cost_rate(t_val, lambda _t: c0, c_total)
        assert got == pytest.approx(expected, rel=1e-3)

    with pytest.raises(ValueError, match="t_interval"):
        average_cost_rate(0.0, lambda _t: c0, c_total)


def test_optimal_interval_constant_returns_none() -> None:
    t_star, reason = optimal_interval(lambda _t: 15.0, c_total=10_000.0, t_max=5000.0)
    assert t_star is None
    assert reason != ""


def test_optimal_interval_linear_rising_cost_closed_form() -> None:
    # Closed form: minimize Cbar(T) = (C + integral_0^T k*tau dtau) / T
    #              = C/T + k*T/2
    # dCbar/dT = -C/T^2 + k/2 = 0  =>  T* = sqrt(2*C/k)
    c_total = 50_000.0
    k_slope = 0.04
    expected_t_star = math.sqrt(2.0 * c_total / k_slope)
    t_star, reason = optimal_interval(lambda t: k_slope * t, c_total=c_total, t_max=10_000.0)
    assert t_star is not None
    assert reason == "interior optimum"
    assert t_star == pytest.approx(expected_t_star, rel=0.02)
