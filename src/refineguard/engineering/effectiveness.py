"""Effectiveness-NTU relations for a 1-shell, even-tube-pass heat exchanger."""

from __future__ import annotations

import math

from refineguard.engineering.results import CalcResult
from refineguard.engineering.units import require_finite, require_fraction, require_positive


def effectiveness_1shell(ntu_val: float, cr: float) -> CalcResult:
    """Compute thermal effectiveness for one shell pass with 2n tube passes.

    Parameters
    ----------
    ntu_val : float
        Number of transfer units (``NTU >= 0``).
    cr : float
        Heat capacity rate ratio ``C_min / C_max`` in ``[0, 1]``.

    Returns
    -------
    CalcResult
        Dimensionless effectiveness ``epsilon`` with assumption ID ``("HT-03",)``.

    Raises
    ------
    ValueError
        If ``ntu_val < 0``, ``cr`` is outside ``[0, 1]``, or inputs are non-finite.
    """
    require_finite("ntu", ntu_val)
    if ntu_val < 0.0:
        raise ValueError(f"ntu must be >= 0, got {ntu_val!r}")
    require_fraction("cr", cr)

    if ntu_val == 0.0:
        eps = 0.0
    elif cr == 0.0:
        eps = 1.0 - math.exp(-ntu_val)
    else:
        s = math.sqrt(1.0 + cr * cr)
        exp_term = math.exp(-ntu_val * s)
        eps = 2.0 / (1.0 + cr + s * (1.0 + exp_term) / (1.0 - exp_term))

    return CalcResult(
        value=eps,
        unit="-",
        assumption_ids=("HT-03",),
        method="effectiveness_ntu_1shell_even_tube_passes",
    )


def ntu(u_outside: float, area_outside: float, c_min: float) -> CalcResult:
    """Compute Number of Transfer Units (``NTU = U_o * A_o / C_min``).

    Parameters
    ----------
    u_outside : float
        Overall heat transfer coefficient on outside-area basis in W/(m²·K).
    area_outside : float
        Outside heat transfer area in m².
    c_min : float
        Minimum heat capacity rate in W/K.

    Returns
    -------
    CalcResult
        Dimensionless NTU with assumption ID ``("HT-03",)``.
    """
    require_positive("u_outside", u_outside)
    require_positive("area_outside", area_outside)
    require_positive("c_min", c_min)

    return CalcResult(
        value=u_outside * area_outside / c_min,
        unit="-",
        assumption_ids=("HT-03",),
        method="ntu_definition",
    )


def heat_rate_from_effectiveness(
    epsilon: float, c_min: float, th_in: float, tc_in: float
) -> CalcResult:
    """Compute heat transfer rate from exchanger effectiveness.

    Formula
    -------
    ``Q = epsilon * C_min * (th_in - tc_in)``

    Parameters
    ----------
    epsilon : float
        Thermal effectiveness in ``[0, 1]``.
    c_min : float
        Minimum heat capacity rate in W/K. Must be positive.
    th_in : float
        Hot inlet temperature (K or °C).
    tc_in : float
        Cold inlet temperature (K or °C).

    Returns
    -------
    CalcResult
        Heat transfer rate in W with assumption ID ``("HT-03",)``.
    """
    require_fraction("epsilon", epsilon)
    require_positive("c_min", c_min)
    require_finite("th_in", th_in)
    require_finite("tc_in", tc_in)

    q = epsilon * c_min * (th_in - tc_in)
    return CalcResult(
        value=q,
        unit="W",
        assumption_ids=("HT-03",),
        method="effectiveness_heat_rate",
    )


def consistency_check(q_lmtd: float, q_ntu: float, tolerance: float = 0.01) -> tuple[str, ...]:
    """Compare heat rates obtained from the LMTD and effectiveness-NTU routes.

    Parameters
    ----------
    q_lmtd : float
        Heat rate from the LMTD route in W.
    q_ntu : float
        Heat rate from the effectiveness-NTU route in W.
    tolerance : float, optional
        Maximum allowed relative difference (default ``0.01``, i.e. 1%).

    Returns
    -------
    tuple[str, ...]
        ``("model_inconsistency",)`` if relative difference exceeds ``tolerance``;
        otherwise ``()``.

    Raises
    ------
    ValueError
        If both heat rates are zero or any input is non-finite.
    """
    require_finite("q_lmtd", q_lmtd)
    require_finite("q_ntu", q_ntu)
    require_positive("tolerance", tolerance)

    denom = max(abs(q_lmtd), abs(q_ntu))
    if denom == 0.0:
        raise ValueError("Cannot check consistency when both q_lmtd and q_ntu are zero.")

    if abs(q_lmtd - q_ntu) / denom > tolerance:
        return ("model_inconsistency",)
    return ()
