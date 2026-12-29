"""Unit tests for economic energy and furnace-fuel conversion helpers."""

from __future__ import annotations

import pytest

from refineguard.economics.units_econ import (
    cost_per_hour_from_heat,
    fuel_mass_rate_kg_per_h,
    kw_to_mj_per_h,
)


def test_kw_to_mj_per_h() -> None:
    assert kw_to_mj_per_h(1.0) == pytest.approx(3.6, abs=1e-12)
    assert kw_to_mj_per_h(1000.0) == pytest.approx(3600.0, abs=1e-9)


def test_fuel_mass_rate_and_cost_no_lhv_double_count() -> None:
    # 1000 kW, efficiency 1.0, LHV 40 MJ/kg -> 90 kg/h
    m_fuel = fuel_mass_rate_kg_per_h(q_kw=1000.0, efficiency=1.0, lhv_mj_per_kg=40.0)
    assert m_fuel == pytest.approx(90.0, abs=1e-9)

    # Cost from heat input directly (1000 kW = 3.6 GJ/h * 10 = 36/h)
    cost_heat = cost_per_hour_from_heat(q_fuel_kw=1000.0, price_per_gj=10.0)
    assert cost_heat == pytest.approx(36.0, abs=1e-9)

    # Verify equivalence via fuel mass rate * LHV / 1000 * price (no double-count)
    cost_mass = (m_fuel * 40.0 / 1000.0) * 10.0
    assert cost_heat == pytest.approx(cost_mass, abs=1e-9)


@pytest.mark.parametrize("bad_eff", [0.0, -0.5, 1.2])
def test_efficiency_out_of_range_raises(bad_eff: float) -> None:
    with pytest.raises(ValueError, match="efficiency"):
        fuel_mass_rate_kg_per_h(q_kw=1000.0, efficiency=bad_eff, lhv_mj_per_kg=40.0)
