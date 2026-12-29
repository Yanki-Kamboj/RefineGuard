"""Unit tests for heat duty and energy balance calculations."""

from __future__ import annotations

import math

import pytest

from refineguard.engineering.heat_duty import energy_balance_error, sensible_duty


def test_sensible_duty_known_case() -> None:
    res = sensible_duty(m_dot=10.0, cp=2000.0, t_in=100.0, t_out=150.0)
    assert res.value == pytest.approx(1.0e6, rel=1e-12)
    assert res.unit == "W"
    assert res.method == "sensible_duty"
    assert len(res.assumption_ids) >= 1


def test_sensible_duty_reversed_temperatures() -> None:
    res = sensible_duty(m_dot=10.0, cp=2000.0, t_in=150.0, t_out=100.0)
    assert res.value == pytest.approx(-1.0e6, rel=1e-12)


@pytest.mark.parametrize("bad_m", [0.0, -5.0, math.nan, math.inf])
def test_sensible_duty_invalid_mass_flow(bad_m: float) -> None:
    with pytest.raises(ValueError, match="m_dot"):
        sensible_duty(m_dot=bad_m, cp=2000.0, t_in=100.0, t_out=150.0)


@pytest.mark.parametrize("bad_cp", [0.0, -100.0, math.nan, math.inf])
def test_sensible_duty_invalid_cp(bad_cp: float) -> None:
    with pytest.raises(ValueError, match="cp"):
        sensible_duty(m_dot=10.0, cp=bad_cp, t_in=100.0, t_out=150.0)


def test_sensible_duty_nan_temperature() -> None:
    with pytest.raises(ValueError, match="t_in"):
        sensible_duty(m_dot=10.0, cp=2000.0, t_in=math.nan, t_out=150.0)


def test_energy_balance_error_zero() -> None:
    res = energy_balance_error(1000.0, 1000.0)
    assert res.value == 0.0
    assert res.unit == "%"
    assert res.method == "energy_balance_relative_percent"
    assert len(res.assumption_ids) >= 1


def test_energy_balance_error_three_percent() -> None:
    res = energy_balance_error(1030.0, 1000.0)
    expected = (1030.0 - 1000.0) / (0.5 * (1030.0 + 1000.0)) * 100.0
    assert res.value == pytest.approx(expected, rel=1e-12)
    assert res.value == pytest.approx(3.0, abs=0.1)


def test_energy_balance_error_zero_sum_invalid() -> None:
    res = energy_balance_error(0.0, 0.0)
    assert math.isnan(res.value)
    assert "invalid" in res.flags
    assert res.is_valid() is False
    assert res.method != ""
    assert len(res.assumption_ids) >= 1
