"""Log mean temperature difference (LMTD) and terminal approach checks."""

from __future__ import annotations

import math

from refineguard.engineering.results import CalcResult
from refineguard.engineering.units import require_finite

_EQUAL_DT_REL_TOL: float = 1e-9


def _lmtd_from_deltas(dt1: float, dt2: float, method: str) -> CalcResult:
    """Compute LMTD from two terminal temperature differences."""
    if dt1 <= 0.0 or dt2 <= 0.0:
        return CalcResult(
            value=math.nan,
            unit="K",
            flags=("temperature_cross",),
            assumption_ids=("HT-01",),
            method=method,
        )

    if abs(dt1 - dt2) < _EQUAL_DT_REL_TOL * max(dt1, dt2):
        return CalcResult(
            value=dt1,
            unit="K",
            assumption_ids=("HT-01",),
            method=method,
        )

    lmtd_val = (dt1 - dt2) / math.log(dt1 / dt2)
    return CalcResult(
        value=lmtd_val,
        unit="K",
        assumption_ids=("HT-01",),
        method=method,
    )


def lmtd_counter(th_in: float, th_out: float, tc_in: float, tc_out: float) -> CalcResult:
    """Compute counter-current log mean temperature difference.

    Terminal differences: ``dt1 = th_in - tc_out`` and ``dt2 = th_out - tc_in``.

    Parameters
    ----------
    th_in : float
        Hot stream inlet temperature (K or °C).
    th_out : float
        Hot stream outlet temperature (K or °C).
    tc_in : float
        Cold stream inlet temperature (K or °C).
    tc_out : float
        Cold stream outlet temperature (K or °C).

    Returns
    -------
    CalcResult
        Counter-current LMTD in K (same magnitude as °C difference). Returns ``NaN``
        with flag ``"temperature_cross"`` if either terminal difference is ``<= 0``.
    """
    require_finite("th_in", th_in)
    require_finite("th_out", th_out)
    require_finite("tc_in", tc_in)
    require_finite("tc_out", tc_out)

    dt1 = th_in - tc_out
    dt2 = th_out - tc_in
    return _lmtd_from_deltas(dt1, dt2, method="lmtd_counter")


def lmtd_parallel(th_in: float, th_out: float, tc_in: float, tc_out: float) -> CalcResult:
    """Compute parallel-flow (co-current) log mean temperature difference.

    Terminal differences: ``dt1 = th_in - tc_in`` and ``dt2 = th_out - tc_out``.

    Parameters
    ----------
    th_in : float
        Hot stream inlet temperature (K or °C).
    th_out : float
        Hot stream outlet temperature (K or °C).
    tc_in : float
        Cold stream inlet temperature (K or °C).
    tc_out : float
        Cold stream outlet temperature (K or °C).

    Returns
    -------
    CalcResult
        Parallel-flow LMTD in K. Returns ``NaN`` with flag ``"temperature_cross"``
        if either terminal difference is ``<= 0``.
    """
    require_finite("th_in", th_in)
    require_finite("th_out", th_out)
    require_finite("tc_in", tc_in)
    require_finite("tc_out", tc_out)

    dt1 = th_in - tc_in
    dt2 = th_out - tc_out
    return _lmtd_from_deltas(dt1, dt2, method="lmtd_parallel")


def check_terminal_approach(
    th_in: float, th_out: float, tc_in: float, tc_out: float
) -> tuple[str, ...]:
    """Check temperature direction and approach validity for counter-current flow.

    Parameters
    ----------
    th_in : float
        Hot stream inlet temperature (K or °C).
    th_out : float
        Hot stream outlet temperature (K or °C).
    tc_in : float
        Cold stream inlet temperature (K or °C).
    tc_out : float
        Cold stream outlet temperature (K or °C).

    Returns
    -------
    tuple[str, ...]
        Empty tuple when all checks pass; otherwise any applicable subset of
        ``("hot_not_cooling", "cold_not_heating", "temperature_cross")``.
    """
    require_finite("th_in", th_in)
    require_finite("th_out", th_out)
    require_finite("tc_in", tc_in)
    require_finite("tc_out", tc_out)

    flags: list[str] = []
    if th_out >= th_in:
        flags.append("hot_not_cooling")
    if tc_out <= tc_in:
        flags.append("cold_not_heating")
    if (th_in - tc_out) <= 0.0 or (th_out - tc_in) <= 0.0:
        flags.append("temperature_cross")
    return tuple(flags)
