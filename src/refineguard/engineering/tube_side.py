"""Tube-side convective heat transfer coefficients with regime selection.

Dittus-Boelter is intentionally NOT used because crude oil has high Prandtl
numbers outside its validity range.

Correlations and assumed validity ranges
----------------------------------------
- Laminar (Sieder-Tate laminar): ``Re < 2100``
- Transition (linear Nu interpolation): ``2100 <= Re < 3000`` (``0.5 <= Pr <= 2000``)
- Turbulent (Gnielinski with Petukhov friction): ``3000 <= Re <= 5e6``, ``0.5 <= Pr <= 2000``
- Turbulent (Sieder-Tate turbulent): ``Re >= 1e4``, ``0.7 <= Pr <= 16700``

Coefficients and ranges must be checked against the original source before
validation (see docs/assumptions_register.md, entries HT-04, HT-05).
"""

from __future__ import annotations

import math

from refineguard.engineering.results import CalcResult
from refineguard.engineering.units import require_positive

RE_LAMINAR_MAX: float = 2100.0
RE_TRANSITION_MAX: float = 3000.0
RE_GNIELINSKI_MAX: float = 1e4
RE_GNIELINSKI_VALID_MAX: float = 5e6
PR_GNIELINSKI_MIN: float = 0.5
PR_GNIELINSKI_MAX: float = 2000.0
PR_SIEDER_TATE_MIN: float = 0.7
PR_SIEDER_TATE_MAX: float = 16700.0
TRANSITION_REL_UNCERTAINTY: float = 0.3


def reynolds_tube(m_dot_per_tube: float, d_inner: float, mu: float) -> float:
    """Compute tube-side Reynolds number.

    Formula
    -------
    ``Re = 4 * m_dot_per_tube / (pi * d_inner * mu)``
    """
    require_positive("m_dot_per_tube", m_dot_per_tube)
    require_positive("d_inner", d_inner)
    require_positive("mu", mu)
    return 4.0 * m_dot_per_tube / (math.pi * d_inner * mu)


def prandtl(cp: float, mu: float, k: float) -> float:
    """Compute Prandtl number ``Pr = cp * mu / k``."""
    require_positive("cp", cp)
    require_positive("mu", mu)
    require_positive("k", k)
    return cp * mu / k


def friction_petukhov(re: float) -> float:
    """Compute Darcy friction factor for smooth turbulent tubes (Petukhov).

    Formula
    -------
    ``f = (0.790 * ln(Re) - 1.64)^(-2)``

    Valid for ``Re >= 3000``.
    """
    require_positive("re", re)
    if re < RE_TRANSITION_MAX:
        raise ValueError(f"Petukhov friction factor requires Re >= 3000, got {re!r}")
    return float((0.790 * math.log(re) - 1.64) ** (-2.0))


def nusselt_gnielinski(re: float, pr: float) -> float:
    """Compute Nusselt number using the Gnielinski correlation.

    Valid for ``3000 <= Re <= 5e6`` and ``0.5 <= Pr <= 2000``.
    """
    require_positive("re", re)
    require_positive("pr", pr)
    if not (RE_TRANSITION_MAX <= re <= RE_GNIELINSKI_VALID_MAX):
        raise ValueError(
            f"Gnielinski requires 3000 <= Re <= 5e6, got Re={re!r}"
        )
    if not (PR_GNIELINSKI_MIN <= pr <= PR_GNIELINSKI_MAX):
        raise ValueError(
            f"Gnielinski requires 0.5 <= Pr <= 2000, got Pr={pr!r}"
        )

    f = friction_petukhov(re)
    f_8 = f / 8.0
    return float(
        f_8 * (re - 1000.0) * pr / (1.0 + 12.7 * math.sqrt(f_8) * (pr ** (2.0 / 3.0) - 1.0))
    )


def nusselt_sieder_tate_turbulent(re: float, pr: float, mu_ratio: float) -> float:
    """Compute turbulent Nusselt number using Sieder-Tate correlation.

    Valid for ``Re >= 1e4`` and ``0.7 <= Pr <= 16700``.
    """
    require_positive("re", re)
    require_positive("pr", pr)
    require_positive("mu_ratio", mu_ratio)
    if re < RE_GNIELINSKI_MAX:
        raise ValueError(f"Sieder-Tate turbulent requires Re >= 1e4, got Re={re!r}")
    if not (PR_SIEDER_TATE_MIN <= pr <= PR_SIEDER_TATE_MAX):
        raise ValueError(
            f"Sieder-Tate turbulent requires 0.7 <= Pr <= 16700, got Pr={pr!r}"
        )
    return float(0.027 * (re**0.8) * (pr ** (1.0 / 3.0)) * (mu_ratio**0.14))


def nusselt_sieder_tate_laminar(
    re: float, pr: float, d: float, length: float, mu_ratio: float
) -> float:
    """Compute laminar Nusselt number using Sieder-Tate correlation.

    Valid for ``Re < 2100``.
    """
    require_positive("re", re)
    require_positive("pr", pr)
    require_positive("d", d)
    require_positive("length", length)
    require_positive("mu_ratio", mu_ratio)
    if re >= RE_LAMINAR_MAX:
        raise ValueError(f"Sieder-Tate laminar requires Re < 2100, got Re={re!r}")
    return float(1.86 * ((re * pr * d / length) ** (1.0 / 3.0)) * (mu_ratio**0.14))


def select_tube_regime(re: float, pr: float) -> str:
    """Select the tube-side heat transfer regime for given ``Re`` and ``Pr``."""
    require_positive("re", re)
    require_positive("pr", pr)

    if re < RE_LAMINAR_MAX:
        return "laminar"
    if re < RE_TRANSITION_MAX:
        return "transition"
    if re < RE_GNIELINSKI_MAX:
        if PR_GNIELINSKI_MIN <= pr <= PR_GNIELINSKI_MAX:
            return "turbulent_gnielinski"
        return "unsupported"
    if PR_SIEDER_TATE_MIN <= pr <= PR_SIEDER_TATE_MAX:
        return "turbulent_sieder_tate"
    return "unsupported"


def tube_h(
    m_dot_per_tube: float,
    d_inner: float,
    k: float,
    cp: float,
    mu_bulk: float,
    mu_wall: float,
    length: float,
) -> CalcResult:
    """Compute tube-side convective heat transfer coefficient ``h_i``.

    Note
    ----
    Both Gnielinski and Sieder-Tate turbulent correlations are implemented in
    this module and reported separately during the Phase 5 method-spread check.
    Method spread is not computed here.

    Returns
    -------
    CalcResult
        Convective film coefficient in W/(m²·K) with assumption IDs
        ``("HT-04", "HT-05")``.
    """
    require_positive("m_dot_per_tube", m_dot_per_tube)
    require_positive("d_inner", d_inner)
    require_positive("k", k)
    require_positive("cp", cp)
    require_positive("mu_bulk", mu_bulk)
    require_positive("mu_wall", mu_wall)
    require_positive("length", length)

    re = reynolds_tube(m_dot_per_tube, d_inner, mu_bulk)
    pr = prandtl(cp, mu_bulk, k)
    mu_ratio = mu_bulk / mu_wall
    regime = select_tube_regime(re, pr)

    flags: tuple[str, ...] = ()
    uncertainty: float | None = None

    if regime == "laminar":
        nu = nusselt_sieder_tate_laminar(re, pr, d_inner, length, mu_ratio)
        method = "sieder_tate_laminar"
    elif regime == "transition":
        if not (PR_GNIELINSKI_MIN <= pr <= PR_GNIELINSKI_MAX):
            return CalcResult(
                value=math.nan,
                unit="W/(m2·K)",
                flags=("unsupported_regime",),
                assumption_ids=("HT-04", "HT-05"),
                method="tube_h_unsupported",
            )
        # Evaluate laminar Nu strictly just below 2100 for continuity at the boundary.
        nu_lam = 1.86 * ((RE_LAMINAR_MAX * pr * d_inner / length) ** (1.0 / 3.0)) * (mu_ratio**0.14)
        nu_turb = nusselt_gnielinski(RE_TRANSITION_MAX, pr)
        frac = (re - RE_LAMINAR_MAX) / (RE_TRANSITION_MAX - RE_LAMINAR_MAX)
        nu = nu_lam + frac * (nu_turb - nu_lam)
        flags = ("transition_regime",)
        method = "transition_interpolated"
        h_val = nu * k / d_inner
        uncertainty = TRANSITION_REL_UNCERTAINTY * h_val
        return CalcResult(
            value=h_val,
            unit="W/(m2·K)",
            uncertainty=uncertainty,
            flags=flags,
            assumption_ids=("HT-04", "HT-05"),
            method=method,
        )
    elif regime == "turbulent_gnielinski":
        nu = nusselt_gnielinski(re, pr)
        method = "turbulent_gnielinski"
    elif regime == "turbulent_sieder_tate":
        nu = nusselt_sieder_tate_turbulent(re, pr, mu_ratio)
        method = "turbulent_sieder_tate"
    else:
        return CalcResult(
            value=math.nan,
            unit="W/(m2·K)",
            flags=("unsupported_regime",),
            assumption_ids=("HT-04", "HT-05"),
            method="tube_h_unsupported",
        )

    h_val = nu * k / d_inner
    return CalcResult(
        value=h_val,
        unit="W/(m2·K)",
        uncertainty=uncertainty,
        flags=flags,
        assumption_ids=("HT-04", "HT-05"),
        method=method,
    )
