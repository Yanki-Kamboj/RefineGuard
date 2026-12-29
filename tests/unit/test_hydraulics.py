"""Unit tests for tube-side and shell-side hydraulic calculations."""

from __future__ import annotations

import math

import pytest

from refineguard.engineering.hydraulics import (
    dp_ratio,
    shell_pressure_drop_kern,
    tube_pressure_drop,
    tube_velocity,
)


def test_tube_velocity() -> None:
    expected = 0.05 / (800.0 * math.pi * 0.02**2 / 4.0)
    assert tube_velocity(0.05, 800.0, 0.02) == pytest.approx(expected, abs=1e-9)
    assert tube_velocity(0.05, 800.0, 0.02) == pytest.approx(0.1989, abs=1e-4)


def test_tube_pressure_drop_laminar() -> None:
    m_dot, rho, mu, d, length, n_passes = 0.01, 800.0, 0.002, 0.02, 6.0, 2
    v = tube_velocity(m_dot, rho, d)
    re = rho * v * d / mu
    assert re < 2100.0
    f = 64.0 / re
    dyn_head = 0.5 * rho * v * v
    expected_kpa = n_passes * (f * (length / d) * dyn_head + 4.0 * dyn_head) / 1000.0
    res = tube_pressure_drop(m_dot, rho, mu, d, length, n_passes)
    assert res.value == pytest.approx(expected_kpa, rel=1e-6)
    assert res.method == "darcy_weisbach_laminar"


def test_tube_pressure_drop_turbulent_and_scaling() -> None:
    dps = [
        tube_pressure_drop(m, 800.0, 0.001, 0.02, 6.0, 2).value
        for m in (0.2, 0.4, 0.6, 0.8)
    ]
    assert all(dps[i] < dps[i + 1] for i in range(len(dps) - 1))

    dp2 = tube_pressure_drop(0.4, 800.0, 0.001, 0.02, 6.0, 2).value
    dp4 = tube_pressure_drop(0.4, 800.0, 0.001, 0.02, 6.0, 4).value
    assert dp4 == pytest.approx(2.0 * dp2, rel=1e-12)


def test_tube_pressure_drop_roughness_and_transition() -> None:
    with pytest.raises(NotImplementedError):
        tube_pressure_drop(0.4, 800.0, 0.001, 0.02, 6.0, 2, roughness=1e-5)

    # Pick m_dot so Re is around 2500 (transition band).
    d, mu, rho = 0.02, 0.001, 800.0
    m_trans = 2500.0 * math.pi * d * mu / 4.0
    res = tube_pressure_drop(m_trans, rho, mu, d, 6.0, 2)
    assert "transition_regime" in res.flags
    assert res.uncertainty is not None


def test_shell_dp_linear_in_baffles_and_dp_ratio() -> None:
    dp_10 = shell_pressure_drop_kern(300.0, 0.018, 780.0, 0.002, 0.5, 10, 0.3).value
    dp_21 = shell_pressure_drop_kern(300.0, 0.018, 780.0, 0.002, 0.5, 21, 0.3).value
    assert dp_21 == pytest.approx(2.0 * dp_10, rel=1e-12)

    assert dp_ratio(50.0, 50.0).value == pytest.approx(1.0)
    with pytest.raises(ValueError):
        dp_ratio(50.0, 0.0)
