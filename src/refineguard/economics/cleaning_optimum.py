"""Average cycle cost rate and optimal cleaning-interval search."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize_scalar

from refineguard.engineering.units import require_finite, require_positive

_MIN_T_FRACTION: float = 1e-4
_MIN_T_FLOOR: float = 1e-6
_GRID_INTEGRAL_POINTS: int = 200


def average_cost_rate(
    t_interval: float,
    cost_fn: Callable[[float], float],
    c_total: float,
    n_grid: int = 2000,
) -> float:
    """Compute average cost per unit time for cleaning at interval ``T``.

    Formula
    -------
    ``Cbar(T) = (c_total + integral_0^T cost_fn(tau) dtau) / T``

    Parameters
    ----------
    t_interval : float
        Cleaning cycle interval ``T`` in hours. Must be strictly positive.
    cost_fn : Callable[[float], float]
        Penalty rate in currency/h as a function of time ``tau`` (h) since
        the last cleaning.
    c_total : float
        Total fixed cost per cleaning event (direct + downtime margin).
        Must be finite and non-negative.
    n_grid : int, optional
        Number of trapezoidal integration grid points (default 2000).
    """
    require_positive("t_interval", t_interval)
    require_finite("c_total", c_total)
    if c_total < 0.0:
        raise ValueError(f"c_total must be >= 0, got {c_total!r}")
    if n_grid < 2:
        raise ValueError(f"n_grid must be >= 2, got {n_grid!r}")

    taus = np.linspace(0.0, t_interval, n_grid, dtype=np.float64)
    rates = np.array([float(cost_fn(float(tau))) for tau in taus], dtype=np.float64)
    integral = float(np.trapezoid(rates, x=taus))
    return float((c_total + integral) / t_interval)


def optimal_interval(
    cost_fn: Callable[[float], float],
    c_total: float,
    t_max: float,
    n_grid: int = 400,
) -> tuple[float | None, str]:
    """Search ``(0, t_max]`` for the cleaning interval minimizing ``Cbar(T)``.

    Evaluates a log-spaced grid of ``n_grid`` points and refines an interior
    minimum using bounded ``scipy.optimize.minimize_scalar`` (optional local
    refinement around the grid minimum).

    Returns
    -------
    tuple[float | None, str]
        ``(T*, "interior optimum")`` when a strict interior minimum exists;
        otherwise ``(None, reason)``.
    """
    require_finite("c_total", c_total)
    if c_total < 0.0:
        raise ValueError(f"c_total must be >= 0, got {c_total!r}")
    require_positive("t_max", t_max)
    if n_grid < 3:
        raise ValueError(f"n_grid must be >= 3, got {n_grid!r}")

    t_min = min(t_max * 0.5, max(t_max * _MIN_T_FRACTION, _MIN_T_FLOOR))
    grid = np.geomspace(t_min, t_max, n_grid, dtype=np.float64)
    cbars = np.array(
        [
            average_cost_rate(float(t_val), cost_fn, c_total, n_grid=_GRID_INTEGRAL_POINTS)
            for t_val in grid
        ],
        dtype=np.float64,
    )

    idx_min = int(np.argmin(cbars))
    if idx_min == n_grid - 1:
        return None, "no interior optimum within horizon: cleaning does not pay back"
    if idx_min == 0:
        return None, "cost decreases toward zero interval; check inputs"

    lo = float(grid[idx_min - 1])
    hi = float(grid[idx_min + 1])
    res = minimize_scalar(
        lambda t_val: average_cost_rate(float(t_val), cost_fn, c_total),
        bounds=(lo, hi),
        method="bounded",
    )
    t_star = float(res.x) if res.success else float(grid[idx_min])
    return t_star, "interior optimum"
