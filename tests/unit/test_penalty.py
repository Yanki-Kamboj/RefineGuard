"""Unit tests for ε-NTU fuel penalty calculations and worked example reproduction."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from refineguard.economics.penalty import (
    cumulative_penalty,
    furnace_fuel_penalty,
    outlet_temperature_from_effectiveness,
    penalty_rate_kw,
)
from refineguard.economics.units_econ import fuel_mass_rate_kg_per_h


def test_outlet_temperature_determinism_monotonicity_and_bounds() -> None:
    t1 = outlet_temperature_from_effectiveness(500.0, 80.0, 40_000.0, 50_000.0, 300.0, 150.0)
    t2 = outlet_temperature_from_effectiveness(500.0, 80.0, 40_000.0, 50_000.0, 300.0, 150.0)
    assert t1 == t2

    temps = [
        outlet_temperature_from_effectiveness(u, 80.0, 40_000.0, 50_000.0, 300.0, 150.0)
        for u in (100.0, 300.0, 500.0, 800.0, 1200.0)
    ]
    assert all(temps[i] < temps[i + 1] for i in range(len(temps) - 1))

    rng = random.Random(13)
    for _ in range(100):
        u = rng.uniform(50.0, 1500.0)
        area = rng.uniform(10.0, 200.0)
        c_cold = rng.uniform(1e4, 2e5)
        c_hot = rng.uniform(1e4, 2e5)
        tc_in = rng.uniform(50.0, 150.0)
        th_in = tc_in + rng.uniform(20.0, 200.0)
        tc_out = outlet_temperature_from_effectiveness(u, area, c_cold, c_hot, th_in, tc_in)
        assert tc_in < tc_out < th_in


def test_penalty_rate_kw_zero_positive_and_negative_flag() -> None:
    zero = penalty_rate_kw(500.0, 500.0, 80.0, 40_000.0, 50_000.0, 300.0, 150.0)
    assert zero.value == 0.0
    assert zero.flags == ()

    pos = penalty_rate_kw(500.0, 400.0, 80.0, 40_000.0, 50_000.0, 300.0, 150.0)
    assert pos.value > 0.0
    assert pos.flags == ()
    assert pos.method == "penalty_effectiveness_route"

    neg = penalty_rate_kw(400.0, 500.0, 80.0, 40_000.0, 50_000.0, 300.0, 150.0)
    assert neg.value < 0.0
    assert "negative_penalty" in neg.flags


def test_furnace_fuel_penalty_and_cumulative() -> None:
    res = furnace_fuel_penalty(dq_kw=1000.0, efficiency=0.85, price_per_gj=10.0)
    expected = (1000.0 / 0.85) * 3.6 / 1000.0 * 10.0
    assert res.value == pytest.approx(expected, abs=1e-9)

    # Cross-check cost from mass rate * LHV / 1000 * price (no LHV double-count)
    m_fuel = fuel_mass_rate_kg_per_h(1000.0, efficiency=0.85, lhv_mj_per_kg=40.0)
    cost_from_mass = (m_fuel * 40.0 / 1000.0) * 10.0
    assert res.value == pytest.approx(cost_from_mass, abs=1e-9)

    # Constant 36/h over 10 hours (11 points, dt=1.0 h) -> 360.0
    dq_series = np.full(11, 1000.0)
    total = cumulative_penalty(dq_series, dt_hours=1.0, efficiency=1.0, price_per_gj=10.0)
    assert total == pytest.approx(360.0, abs=1e-9)

    with pytest.raises(ValueError, match="length >= 2"):
        cumulative_penalty(np.array([1000.0]), dt_hours=1.0, efficiency=0.85, price_per_gj=10.0)


def test_worked_example_independent_reproduction() -> None:
    # Independent hand calculation from docs/economics_worked_example.md
    area = 80.0
    c_cold = 40_000.0
    c_hot = 50_000.0
    th_in, tc_in = 300.0, 150.0
    u_clean, u_act = 500.0, 400.0
    eff, price = 0.85, 10.0

    c_min = min(c_cold, c_hot)
    cr = c_min / max(c_cold, c_hot)
    s = math.sqrt(1.0 + cr * cr)

    def _eps(u_val: float) -> float:
        ntu_v = u_val * area / c_min
        e_term = math.exp(-ntu_v * s)
        return 2.0 / (1.0 + cr + s * (1.0 + e_term) / (1.0 - e_term))

    tc_clean_ref = tc_in + _eps(u_clean) * c_min * (th_in - tc_in) / c_cold
    tc_act_ref = tc_in + _eps(u_act) * c_min * (th_in - tc_in) / c_cold
    dq_kw_ref = c_cold * (tc_clean_ref - tc_act_ref) / 1000.0
    q_fuel_ref = dq_kw_ref / eff
    cost_ref = q_fuel_ref * 3.6 / 1000.0 * price

    dq_res = penalty_rate_kw(u_clean, u_act, area, c_cold, c_hot, th_in, tc_in)
    cost_res = furnace_fuel_penalty(dq_res.value, eff, price)

    assert dq_res.value == pytest.approx(dq_kw_ref, rel=0.01)
    assert cost_res.value == pytest.approx(cost_ref, rel=0.01)
