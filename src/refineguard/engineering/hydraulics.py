"""Tube-side and shell-side hydraulic pressure drop calculations.

Limitations
-----------
- Smooth-tube Petukhov friction factor is used for turbulent tube flow;
  non-zero roughness is not supported in the MVP.
- Viscosity wall-correction is NOT applied to pressure drop (assumption HYD-03).
- Shell-side friction factor fitting is NOT implemented in the MVP; ``f_shell``
  is supplied by the caller (assumption HYD-04).
- Shell pressure drop is reported as a trend and ratio only, not as a design check.
"""

from __future__ import annotations

import math

from refineguard.engineering.results import CalcResult
from refineguard.engineering.tube_side import friction_petukhov
from refineguard.engineering.units import require_positive

_RE_LAMINAR_MAX: float = 2100.0
_RE_TURBULENT_MIN: float = 3000.0
_RETURN_LOSS_FACTOR: float = 4.0
_TRANSITION_REL_UNCERTAINTY: float = 0.3


def tube_velocity(m_dot_per_tube: float, rho: float, d_inner: float) -> float:
    """Compute bulk fluid velocity inside a single tube in m/s."""
    require_positive("m_dot_per_tube", m_dot_per_tube)
    require_positive("rho", rho)
    require_positive("d_inner", d_inner)
    area = math.pi * d_inner * d_inner / 4.0
    return m_dot_per_tube / (rho * area)


def tube_pressure_drop(
    m_dot_per_tube: float,
    rho: float,
    mu: float,
    d_inner: float,
    length_per_pass: float,
    n_passes: int,
    roughness: float = 0.0,
) -> CalcResult:
    """Compute total tube-side pressure drop in kPa across ``n_passes`` passes.

    Viscosity wall-correction is not applied (assumption HYD-03).
    Return-loss allowance per pass is ``4 * rho * v^2 / 2`` (assumption HYD-02).
    """
    require_positive("m_dot_per_tube", m_dot_per_tube)
    require_positive("rho", rho)
    require_positive("mu", mu)
    require_positive("d_inner", d_inner)
    require_positive("length_per_pass", length_per_pass)
    if n_passes <= 0:
        raise ValueError(f"n_passes must be positive integer, got {n_passes!r}")
    if roughness != 0.0:
        raise NotImplementedError("roughness not supported in MVP")

    v = tube_velocity(m_dot_per_tube, rho, d_inner)
    re = rho * v * d_inner / mu
    dyn_head = 0.5 * rho * v * v

    flags: tuple[str, ...] = ()
    uncertainty: float | None = None

    if re < _RE_LAMINAR_MAX:
        f = 64.0 / re
        method = "darcy_weisbach_laminar"
    elif re >= _RE_TURBULENT_MIN:
        f = friction_petukhov(re)
        method = "darcy_weisbach_petukhov"
    else:
        f = 64.0 / re
        flags = ("transition_regime",)
        method = "darcy_weisbach_laminar"

    dp_friction = f * (length_per_pass / d_inner) * dyn_head
    dp_return = _RETURN_LOSS_FACTOR * dyn_head
    dp_kpa = (n_passes * (dp_friction + dp_return)) / 1000.0

    if "transition_regime" in flags:
        uncertainty = _TRANSITION_REL_UNCERTAINTY * dp_kpa

    return CalcResult(
        value=dp_kpa,
        unit="kPa",
        uncertainty=uncertainty,
        flags=flags,
        assumption_ids=("HYD-01", "HYD-02", "HYD-03"),
        method=method,
    )


def shell_pressure_drop_kern(
    g_shell: float,
    d_equiv: float,
    rho: float,
    mu: float,
    d_shell: float,
    n_baffles: int,
    f_shell: float,
) -> CalcResult:
    """Compute Kern shell-side pressure drop in kPa given friction factor ``f_shell``.

    Note
    ----
    Shell pressure drop is reported as a trend and ratio only, not as a design check.
    """
    require_positive("g_shell", g_shell)
    require_positive("d_equiv", d_equiv)
    require_positive("rho", rho)
    require_positive("mu", mu)
    require_positive("d_shell", d_shell)
    require_positive("f_shell", f_shell)
    if n_baffles < 0:
        raise ValueError(f"n_baffles must be >= 0, got {n_baffles!r}")

    dp_pa = f_shell * (g_shell**2) * d_shell * (n_baffles + 1) / (2.0 * rho * d_equiv)
    return CalcResult(
        value=dp_pa / 1000.0,
        unit="kPa",
        assumption_ids=("HYD-04",),
        method="kern_shell_dp_given_friction",
    )


def dp_ratio(dp_measured_kpa: float, dp_clean_kpa: float) -> CalcResult:
    """Compute dimensionless ratio of measured to clean pressure drop."""
    require_positive("dp_measured_kpa", dp_measured_kpa)
    require_positive("dp_clean_kpa", dp_clean_kpa)
    return CalcResult(
        value=dp_measured_kpa / dp_clean_kpa,
        unit="-",
        assumption_ids=("HYD-01",),
        method="dp_ratio",
    )
