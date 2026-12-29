"""Overall heat transfer coefficient (outside-area basis) and resistance network."""

from __future__ import annotations

import math

from refineguard.engineering.results import CalcResult
from refineguard.engineering.units import require_finite, require_positive


def _require_non_negative(name: str, value: float) -> None:
    require_finite(name, value)
    if value < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


def overall_u_outside(
    h_out: float,
    h_in: float,
    d_outer: float,
    d_inner: float,
    k_wall: float,
    rf_out: float = 0.0,
    rf_in: float = 0.0,
) -> CalcResult:
    """Compute overall heat transfer coefficient ``U_o`` on the outside-area basis.

    Formula
    -------
    ``1/U_o = 1/h_out + rf_out + (r_o * ln(r_o / r_i)) / k_wall
    + rf_in * (r_o / r_i) + (r_o / r_i) * (1 / h_in)``

    where ``h_out`` is shell-side and ``h_in`` is tube-side.
    """
    require_positive("h_out", h_out)
    require_positive("h_in", h_in)
    require_positive("d_outer", d_outer)
    require_positive("d_inner", d_inner)
    require_positive("k_wall", k_wall)
    _require_non_negative("rf_out", rf_out)
    _require_non_negative("rf_in", rf_in)
    if d_outer <= d_inner:
        raise ValueError(f"d_outer must be > d_inner, got {d_outer!r} <= {d_inner!r}")

    r_o = d_outer / 2.0
    r_i = d_inner / 2.0
    area_ratio = r_o / r_i
    r_total = (
        (1.0 / h_out)
        + rf_out
        + (r_o * math.log(area_ratio)) / k_wall
        + rf_in * area_ratio
        + area_ratio * (1.0 / h_in)
    )
    return CalcResult(
        value=1.0 / r_total,
        unit="W/(m2·K)",
        assumption_ids=("HT-08",),
        method="overall_u_outside_basis",
    )


def clean_u_outside(
    h_out: float,
    h_in: float,
    d_outer: float,
    d_inner: float,
    k_wall: float,
) -> CalcResult:
    """Compute clean overall heat transfer coefficient ``U_clean`` (zero fouling)."""
    res = overall_u_outside(
        h_out=h_out,
        h_in=h_in,
        d_outer=d_outer,
        d_inner=d_inner,
        k_wall=k_wall,
        rf_out=0.0,
        rf_in=0.0,
    )
    return CalcResult(
        value=res.value,
        unit=res.unit,
        assumption_ids=res.assumption_ids,
        method="clean_u_outside_basis",
    )


def actual_u_from_duty(
    q: float,
    area_outside: float,
    f: float,
    lmtd: float,
) -> CalcResult:
    """Compute actual overall heat transfer coefficient from measured duty.

    Formula
    -------
    ``U_act = Q / (A_o * F * LMTD)``
    """
    require_positive("q", q)
    require_positive("area_outside", area_outside)
    require_positive("f", f)
    require_positive("lmtd", lmtd)
    if f > 1.0:
        raise ValueError(f"f must be in (0, 1], got {f!r}")

    u_val = q / (area_outside * f * lmtd)
    return CalcResult(
        value=u_val,
        unit="W/(m2·K)",
        assumption_ids=("HT-08",),
        method="actual_u_from_lmtd",
    )


# TODO(Phase 5): Solve for U_act from effectiveness using a root finder rather than LMTD.


def resistance_network(
    h_out: float,
    h_in: float,
    d_outer: float,
    d_inner: float,
    k_wall: float,
) -> dict[str, float]:
    """Return clean thermal resistances in m²·K/W on the outside-area basis."""
    require_positive("h_out", h_out)
    require_positive("h_in", h_in)
    require_positive("d_outer", d_outer)
    require_positive("d_inner", d_inner)
    require_positive("k_wall", k_wall)
    if d_outer <= d_inner:
        raise ValueError(f"d_outer must be > d_inner, got {d_outer!r} <= {d_inner!r}")

    r_o = d_outer / 2.0
    r_i = d_inner / 2.0
    area_ratio = r_o / r_i

    shell_film = 1.0 / h_out
    wall = (r_o * math.log(area_ratio)) / k_wall
    tube_film = area_ratio / h_in
    total = shell_film + wall + tube_film
    return {
        "shell_film": shell_film,
        "wall": wall,
        "tube_film": tube_film,
        "total": total,
    }
