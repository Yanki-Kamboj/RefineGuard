"""LMTD correction factor F for a 1-2 TEMA E shell-and-tube heat exchanger.

Supported geometry limitation
-----------------------------
This module implements only the 1 shell pass / 2 tube passes (TEMA 1-2 E)
arrangement. Other multi-pass shell-and-tube geometries are not supported in
the MVP.
"""

from __future__ import annotations

import math

from refineguard.engineering.results import CalcResult
from refineguard.engineering.units import require_finite

F_WARN: float = 0.80
F_LIMIT: float = 0.75
_R_LIMIT_TOL: float = 1e-9
_F_UPPER_TOL: float = 1e-9


def f_factor_1_2(th_in: float, th_out: float, tc_in: float, tc_out: float) -> CalcResult:
    """Compute the LMTD correction factor ``F`` for a 1-2 TEMA E exchanger.

    Hot fluid is assumed on the shell side (``th_in -> th_out``) and cold fluid
    (crude) on the tube side (``tc_in -> tc_out``).

    Dimensionless ratios:
    - ``P = (tc_out - tc_in) / (th_in - tc_in)``
    - ``R = (th_in - th_out) / (tc_out - tc_in)``

    References
    ----------
    Bowman, R. A., Mueller, A. C., & Nagle, W. M. (1940), Mean Temperature
    Difference in Design, Trans. ASME 62, 283–294. (Verify against published
    charts during Phase 1 review.)

    Parameters
    ----------
    th_in : float
        Shell-side hot inlet temperature (K or °C).
    th_out : float
        Shell-side hot outlet temperature (K or °C).
    tc_in : float
        Tube-side cold inlet temperature (K or °C).
    tc_out : float
        Tube-side cold outlet temperature (K or °C).

    Returns
    -------
    CalcResult
        Dimensionless correction factor ``F`` (unit ``"-"``) with assumption ID
        ``("HT-02",)``. Returns ``NaN`` with an error flag if ``P`` or ``R`` is
        out of range or the log arguments are non-positive.

    Raises
    ------
    ValueError
        If temperatures are non-finite or violate ``th_in > tc_in``,
        ``tc_out > tc_in``, or ``th_in > th_out``.
    """
    require_finite("th_in", th_in)
    require_finite("th_out", th_out)
    require_finite("tc_in", tc_in)
    require_finite("tc_out", tc_out)

    if not (th_in > tc_in and tc_out > tc_in and th_in > th_out):
        raise ValueError(
            "Invalid temperatures for 1-2 TEMA E F-factor: require "
            "th_in > tc_in, tc_out > tc_in, and th_in > th_out."
        )

    p = (tc_out - tc_in) / (th_in - tc_in)
    r = (th_in - th_out) / (tc_out - tc_in)

    if p <= 0.0 or p >= 1.0:
        return CalcResult(
            value=math.nan,
            unit="-",
            flags=("invalid_p_range",),
            assumption_ids=("HT-02",),
            method="tema_1_2_f_factor",
        )

    if r <= 0.0:
        return CalcResult(
            value=math.nan,
            unit="-",
            flags=("invalid_r_range",),
            assumption_ids=("HT-02",),
            method="tema_1_2_f_factor",
        )

    if abs(r - 1.0) < _R_LIMIT_TOL:
        sqrt2 = math.sqrt(2.0)
        num_arg = 2.0 - p * (2.0 - sqrt2)
        den_arg = 2.0 - p * (2.0 + sqrt2)
        if num_arg <= 0.0 or den_arg <= 0.0:
            return CalcResult(
                value=math.nan,
                unit="-",
                flags=("invalid",),
                assumption_ids=("HT-02",),
                method="tema_1_2_f_factor",
            )
        f_val = (sqrt2 * p / (1.0 - p)) / math.log(num_arg / den_arg)
    else:
        s = math.sqrt(r * r + 1.0)
        one_minus_pr = 1.0 - p * r
        num_arg = 2.0 - p * (r + 1.0 - s)
        den_arg = 2.0 - p * (r + 1.0 + s)
        if one_minus_pr <= 0.0 or num_arg <= 0.0 or den_arg <= 0.0:
            return CalcResult(
                value=math.nan,
                unit="-",
                flags=("invalid",),
                assumption_ids=("HT-02",),
                method="tema_1_2_f_factor",
            )
        f_val = (
            (s / (r - 1.0))
            * math.log((1.0 - p) / one_minus_pr)
            / math.log(num_arg / den_arg)
        )

    if not math.isfinite(f_val):
        return CalcResult(
            value=math.nan,
            unit="-",
            flags=("invalid",),
            assumption_ids=("HT-02",),
            method="tema_1_2_f_factor",
        )

    return CalcResult(
        value=f_val,
        unit="-",
        assumption_ids=("HT-02",),
        method="tema_1_2_f_factor",
    )


def f_factor_status(f: float) -> tuple[str, ...]:
    """Classify an LMTD correction factor ``F`` against operational thresholds.

    Parameters
    ----------
    f : float
        LMTD correction factor value.

    Returns
    -------
    tuple[str, ...]
        - ``("invalid",)`` if ``f`` is NaN or ``f > 1.0 + 1e-9``.
        - ``("temperature_cross_penalty",)`` if ``f < F_LIMIT`` (0.75).
        - ``("low_F",)`` if ``F_LIMIT <= f < F_WARN`` (0.80).
        - ``()`` if ``f >= F_WARN``.
    """
    if math.isnan(f) or f > 1.0 + _F_UPPER_TOL:
        return ("invalid",)
    if f < F_LIMIT:
        return ("temperature_cross_penalty",)
    if f < F_WARN:
        return ("low_F",)
    return ()
