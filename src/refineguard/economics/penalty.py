"""Fuel penalty calculations from ε-NTU crude outlet temperature shortfall."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from refineguard.economics.units_econ import cost_per_hour_from_heat
from refineguard.engineering.effectiveness import effectiveness_1shell, ntu
from refineguard.engineering.results import CalcResult
from refineguard.engineering.units import require_finite, require_positive


def outlet_temperature_from_effectiveness(
    u: float,
    area: float,
    c_cold: float,
    c_hot: float,
    th_in_c: float,
    tc_in_c: float,
) -> float:
    """Compute cold-side (crude) outlet temperature via 1-2 TEMA E ε-NTU.

    Assumes the cold side is crude oil (tube side) and the hot side is the
    shell stream. Callers should flag cases where ``c_cold > c_hot``, since
    treating cold as ``C_max`` may be inconsistent with furnace-duty framing.

    Raises
    ------
    ValueError
        If inputs are invalid or computed ``tc_out >= th_in_c``.
    """
    require_positive("u", u)
    require_positive("area", area)
    require_positive("c_cold", c_cold)
    require_positive("c_hot", c_hot)
    require_finite("th_in_c", th_in_c)
    require_finite("tc_in_c", tc_in_c)
    if th_in_c <= tc_in_c:
        raise ValueError(
            f"th_in_c ({th_in_c}) must be strictly greater than tc_in_c ({tc_in_c})."
        )

    c_min = min(c_cold, c_hot)
    c_max = max(c_cold, c_hot)
    cr = c_min / c_max
    ntu_val = ntu(u_outside=u, area_outside=area, c_min=c_min).value
    eps = effectiveness_1shell(ntu_val, cr).value
    q_w = eps * c_min * (th_in_c - tc_in_c)
    tc_out = tc_in_c + q_w / c_cold

    if tc_out >= th_in_c:
        raise ValueError(
            f"Computed cold outlet temperature ({tc_out:.3f} C) >= th_in_c ({th_in_c:.3f} C)."
        )
    return float(tc_out)


def penalty_rate_kw(
    u_clean: float,
    u_actual: float,
    area: float,
    c_cold: float,
    c_hot: float,
    th_in_c: float,
    tc_in_c: float,
) -> CalcResult:
    """Compute lost crude preheat recovery rate in kW (unclipped).

    Negative values (when ``u_actual > u_clean``) are preserved and flagged
    with ``"negative_penalty"``.
    """
    tc_out_clean = outlet_temperature_from_effectiveness(
        u=u_clean,
        area=area,
        c_cold=c_cold,
        c_hot=c_hot,
        th_in_c=th_in_c,
        tc_in_c=tc_in_c,
    )
    tc_out_act = outlet_temperature_from_effectiveness(
        u=u_actual,
        area=area,
        c_cold=c_cold,
        c_hot=c_hot,
        th_in_c=th_in_c,
        tc_in_c=tc_in_c,
    )

    dq_kw = c_cold * (tc_out_clean - tc_out_act) / 1000.0
    flags: tuple[str, ...] = ("negative_penalty",) if dq_kw < 0.0 else ()
    return CalcResult(
        value=float(dq_kw),
        unit="kW",
        flags=flags,
        assumption_ids=("ECON-01", "ECON-02"),
        method="penalty_effectiveness_route",
    )


def furnace_fuel_penalty(
    dq_kw: float,
    efficiency: float,
    price_per_gj: float,
) -> CalcResult:
    """Compute hourly furnace fuel cost from lost duty ``dq_kw``.

    Uses fuel heat input ``q_fuel_kw = dq_kw / efficiency`` (NOT lost duty
    directly), multiplied by ``price_per_gj`` on an LHV thermal basis without
    double-counting LHV.
    """
    require_finite("dq_kw", dq_kw)
    if dq_kw < 0.0:
        raise ValueError(f"dq_kw must be >= 0, got {dq_kw!r}")
    require_positive("efficiency", efficiency)
    if efficiency > 1.0:
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency!r}")
    require_finite("price_per_gj", price_per_gj)
    if price_per_gj < 0.0:
        raise ValueError(f"price_per_gj must be >= 0, got {price_per_gj!r}")

    q_fuel_kw = dq_kw / efficiency
    cost_h = cost_per_hour_from_heat(q_fuel_kw, price_per_gj)
    return CalcResult(
        value=float(cost_h),
        unit="currency/h",
        assumption_ids=("ECON-01", "ECON-02"),
        method="furnace_fuel_penalty_heat_input",
    )


def cumulative_penalty(
    dq_kw_series: NDArray[np.float64],
    dt_hours: float,
    efficiency: float,
    price_per_gj: float,
) -> float:
    """Integrate hourly fuel penalty cost over time via the trapezoidal rule."""
    arr = np.asarray(dq_kw_series, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"dq_kw_series must be 1-D with length >= 2, got shape {arr.shape}")
    require_positive("dt_hours", dt_hours)
    require_positive("efficiency", efficiency)
    if efficiency > 1.0:
        raise ValueError(f"efficiency must be in (0, 1], got {efficiency!r}")
    require_finite("price_per_gj", price_per_gj)
    if price_per_gj < 0.0:
        raise ValueError(f"price_per_gj must be >= 0, got {price_per_gj!r}")

    costs_per_h = np.array(
        [furnace_fuel_penalty(float(dq), efficiency, price_per_gj).value for dq in arr],
        dtype=np.float64,
    )
    return float(np.trapezoid(costs_per_h, dx=dt_hours))
