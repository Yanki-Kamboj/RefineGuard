"""Explicit economic energy and furnace-fuel unit conversion helpers.

Cost basis note
---------------
Furnace fuel heat input is ``q_fuel_kw = q_lost_kw / efficiency``.
Hourly fuel cost uses the **fuel heat input** (not the lost process duty) and
the price per GJ of fuel LHV delivered to the furnace (thermal basis, after
efficiency):

    cost_per_hour = (q_fuel_kw * 3.6 / 1000) * price_per_gj

Because ``q_fuel_kw`` is already in thermal power units (kW), LHV is **not**
multiplied again when computing cost. ``fuel_mass_rate_kg_per_h`` is provided
separately for reporting fuel mass flow only.
"""

from __future__ import annotations

from refineguard.engineering.units import require_finite, require_positive

MJ_PER_KJ: float = 1e-3  # exact (1 MJ = 1000 kJ)
SECONDS_PER_HOUR: float = 3600.0  # exact (1 h = 3600 s)
GJ_PER_MJ: float = 1e-3  # exact (1 GJ = 1000 MJ)


def kw_to_mj_per_h(kw: float) -> float:
    """Convert power in kW to energy rate in MJ/h (``1 kW = 3.6 MJ/h``)."""
    require_finite("kw", kw)
    return kw * SECONDS_PER_HOUR * MJ_PER_KJ


def fuel_mass_rate_kg_per_h(
    q_kw: float,
    efficiency: float,
    lhv_mj_per_kg: float,
) -> float:
    """Compute required furnace fuel mass rate in kg/h.

    Formula
    -------
    ``m_fuel = (q_kw * 3.6) / (efficiency * lhv_mj_per_kg)``
    """
    require_finite("q_kw", q_kw)
    if q_kw < 0.0:
        raise ValueError(f"q_kw must be >= 0, got {q_kw!r}")
    require_positive("efficiency", efficiency)
    if efficiency > 1.0:
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency!r}")
    require_positive("lhv_mj_per_kg", lhv_mj_per_kg)

    return kw_to_mj_per_h(q_kw) / (efficiency * lhv_mj_per_kg)


def cost_per_hour_from_heat(q_fuel_kw: float, price_per_gj: float) -> float:
    """Compute hourly fuel cost from furnace **fuel heat input** (kW).

    ``price_per_gj`` is per GJ of fuel LHV delivered (thermal basis, after
    efficiency). LHV is not multiplied again.
    """
    require_finite("q_fuel_kw", q_fuel_kw)
    if q_fuel_kw < 0.0:
        raise ValueError(f"q_fuel_kw must be >= 0, got {q_fuel_kw!r}")
    require_finite("price_per_gj", price_per_gj)
    if price_per_gj < 0.0:
        raise ValueError(f"price_per_gj must be >= 0, got {price_per_gj!r}")

    gj_per_h = kw_to_mj_per_h(q_fuel_kw) * GJ_PER_MJ
    return gj_per_h * price_per_gj
