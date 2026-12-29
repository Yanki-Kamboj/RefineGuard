"""Sensible heat duty and energy balance closure calculations."""

from __future__ import annotations

import math

from refineguard.engineering.results import CalcResult
from refineguard.engineering.units import require_finite, require_positive


def sensible_duty(m_dot: float, cp: float, t_in: float, t_out: float) -> CalcResult:
    """Compute sensible heat duty for a single-phase stream.

    Formula
    -------
    ``Q = m_dot * cp * (t_out - t_in)``

    Positive duty indicates the stream gained heat; negative indicates heat release.

    Parameters
    ----------
    m_dot : float
        Mass flow rate in kg/s. Must be positive and finite.
    cp : float
        Specific heat capacity in J/(kg·K). Must be positive and finite.
    t_in : float
        Inlet temperature in K or °C. Must be finite.
    t_out : float
        Outlet temperature in K or °C (same unit as ``t_in``). Must be finite.

    Returns
    -------
    CalcResult
        Signed heat duty in W with assumption ID ``("ENERGY-01",)``.
    """
    require_positive("m_dot", m_dot)
    require_positive("cp", cp)
    require_finite("t_in", t_in)
    require_finite("t_out", t_out)

    q = m_dot * cp * (t_out - t_in)
    return CalcResult(
        value=q,
        unit="W",
        assumption_ids=("ENERGY-01",),
        method="sensible_duty",
    )


def energy_balance_error(q_hot: float, q_cold: float) -> CalcResult:
    """Compute relative percent energy balance error between hot and cold duties.

    Formula
    -------
    ``epsilon_bal = (q_hot - q_cold) / (0.5 * (q_hot + q_cold)) * 100``

    Parameters
    ----------
    q_hot : float
        Heat released by the hot stream in W (positive in normal operation).
    q_cold : float
        Heat gained by the cold stream in W (positive in normal operation).

    Returns
    -------
    CalcResult
        Relative percent imbalance (``"%"``). Returns ``NaN`` with flag ``"invalid"``
        if ``q_hot + q_cold == 0``.
    """
    require_finite("q_hot", q_hot)
    require_finite("q_cold", q_cold)

    denom = 0.5 * (q_hot + q_cold)
    if denom == 0.0:
        return CalcResult(
            value=math.nan,
            unit="%",
            flags=("invalid",),
            assumption_ids=("ENERGY-01",),
            method="energy_balance_relative_percent",
        )

    err_pct = (q_hot - q_cold) / denom * 100.0
    return CalcResult(
        value=err_pct,
        unit="%",
        assumption_ids=("ENERGY-01",),
        method="energy_balance_relative_percent",
    )


# Note: heat_duty_uncertainty(...) is intentionally deferred to Phase 5 (Monte Carlo propagation).
