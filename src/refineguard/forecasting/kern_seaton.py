"""Kern-Seaton asymptotic fouling growth model and delta-method intervals.

Model
-----
Differential form: ``dR/dt = a - b * R`` with ``R(0) = R0``.
Closed form: ``R(t) = (a / b) + (R0 - a / b) * exp(-b * t)``.

- Asymptote: ``R_inf = a / b`` (m²·K/W)
- Time constant: ``tau = 1 / b`` (h)
- ``R0`` is fixed to the first value of the fit window, so the model is fitted
  to fouling progression relative to the start of the window (since the last
  post-clean reference window).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

_B_SMALL_LIMIT: float = 1e-12
_B_UPPER_BOUND: float = 1.0  # 1/h, upper bound on decay constant for hourly fouling fits
_MIN_FIT_POINTS: int = 50


@dataclass(frozen=True)
class KernSeatonFit:
    """Result of fitting a Kern-Seaton model with ``r0`` fixed at window start."""

    a: float
    b: float
    r0: float
    rss: float
    n: int
    cov: NDArray[np.float64]
    converged: bool
    message: str


def kern_seaton_predict(
    t_hours: NDArray[np.float64],
    a: float,
    b: float,
    r0: float,
) -> NDArray[np.float64]:
    """Evaluate the closed-form Kern-Seaton trajectory at ``t_hours``.

    Uses the linear limit ``R(t) = r0 + a * t`` when ``b < 1e-12``.
    """
    if not math.isfinite(a) or a < 0.0:
        raise ValueError(f"a must be finite and >= 0, got {a!r}")
    if not math.isfinite(b) or b < 0.0:
        raise ValueError(f"b must be finite and >= 0, got {b!r}")
    if not math.isfinite(r0):
        raise ValueError(f"r0 must be finite, got {r0!r}")

    t = np.asarray(t_hours, dtype=np.float64)
    if b < _B_SMALL_LIMIT:
        return np.asarray(r0 + a * t, dtype=np.float64)

    r_inf = a / b
    return np.asarray(r_inf + (r0 - r_inf) * np.exp(-b * t), dtype=np.float64)


def kern_seaton_gradient(
    t_hours: NDArray[np.float64],
    a: float,
    b: float,
    r0: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute analytical partial derivatives ``(dR/da, dR/db)``.

    For ``b >= 1e-12``:
    - ``dR/da = (1 - exp(-b * t)) / b``
    - ``dR/db = -(a / b**2) * (1 - exp(-b * t)) + (a / b - r0) * t * exp(-b * t)``

    For ``b < 1e-12`` (limit):
    - ``dR/da = t``
    - ``dR/db = -0.5 * a * t**2 - r0 * t``
    """
    t = np.asarray(t_hours, dtype=np.float64)
    if b < _B_SMALL_LIMIT:
        dr_da = t.copy()
        dr_db = -0.5 * a * t * t - r0 * t
        return np.asarray(dr_da, dtype=np.float64), np.asarray(dr_db, dtype=np.float64)

    exp_bt = np.exp(-b * t)
    one_minus_exp = -np.expm1(-b * t)
    dr_da = one_minus_exp / b
    dr_db = -(a / (b * b)) * one_minus_exp + (a / b - r0) * t * exp_bt
    return np.asarray(dr_da, dtype=np.float64), np.asarray(dr_db, dtype=np.float64)


def fit_kern_seaton(
    t_hours: NDArray[np.float64],
    r_values: NDArray[np.float64],
) -> KernSeatonFit:
    """Fit ``(a, b)`` of the Kern-Seaton model using bounded nonlinear least squares.

    ``r0`` is fixed to the first value of ``r_values``. Time is shifted to
    ``t = t_hours - t_hours[0]``. Requires ``n >= 50`` finite points.
    Parameter bounds: ``a >= 0`` and ``0 < b <= 1.0`` (1/h).
    """
    t_arr = np.asarray(t_hours, dtype=np.float64)
    r_arr = np.asarray(r_values, dtype=np.float64)
    if t_arr.shape != r_arr.shape or t_arr.ndim != 1:
        raise ValueError(
            f"t_hours and r_values must be 1-D arrays of equal shape, got "
            f"{t_arr.shape} vs {r_arr.shape}"
        )
    n = int(t_arr.size)
    if n <= 2 or n < _MIN_FIT_POINTS:
        raise ValueError("insufficient points for fit")
    if not (bool(np.all(np.isfinite(t_arr))) and bool(np.all(np.isfinite(r_arr)))):
        raise ValueError("t_hours and r_values must contain only finite values.")

    t_rel = t_arr - t_arr[0]
    r0 = float(r_arr[0])

    # Estimate initial linear slope from the first segment of the window
    dt_span = float(t_rel[min(n - 1, max(1, n // 4))] - t_rel[0])
    dr_span = float(r_arr[min(n - 1, max(1, n // 4))] - r0)
    slope_start = dr_span / dt_span if dt_span > 0.0 else 0.0
    a_init = max(slope_start, 1e-12)
    b_init = 1e-3

    def _residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
        a_val = float(params[0])
        b_val = float(params[1])
        return kern_seaton_predict(t_rel, a_val, b_val, r0) - r_arr

    res = least_squares(
        _residuals,
        x0=np.array([a_init, b_init], dtype=np.float64),
        bounds=(np.array([0.0, 1e-12]), np.array([np.inf, _B_UPPER_BOUND])),
        x_scale="jac",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )

    a_fit = float(res.x[0])
    b_fit = float(res.x[1])
    rss = float(np.sum(res.fun * res.fun))
    s2 = rss / float(n - 2)

    jac = np.asarray(res.jac, dtype=np.float64)
    jtj = jac.T @ jac
    cov = np.linalg.pinv(jtj) * s2
    cov = 0.5 * (cov + cov.T)

    return KernSeatonFit(
        a=a_fit,
        b=b_fit,
        r0=r0,
        rss=rss,
        n=n,
        cov=np.asarray(cov, dtype=np.float64),
        converged=bool(res.success),
        message=str(res.message),
    )


def kern_seaton_forecast_interval(
    fit: KernSeatonFit,
    t_future: NDArray[np.float64],
    z: float = 1.645,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute delta-method forecast interval ``(mean, lower, upper)``.

    Note
    ----
    This interval reflects **parameter uncertainty only** and underestimates
    model-form error.
    """
    t = np.asarray(t_future, dtype=np.float64)
    mean = kern_seaton_predict(t, fit.a, fit.b, fit.r0)
    dr_da, dr_db = kern_seaton_gradient(t, fit.a, fit.b, fit.r0)

    # Vectorized g^T cov g for each time point
    c00 = float(fit.cov[0, 0])
    c01 = float(fit.cov[0, 1])
    c11 = float(fit.cov[1, 1])
    var = np.maximum(0.0, c00 * dr_da * dr_da + 2.0 * c01 * dr_da * dr_db + c11 * dr_db * dr_db)
    half_width = z * np.sqrt(var)

    return (
        np.asarray(mean, dtype=np.float64),
        np.asarray(mean - half_width, dtype=np.float64),
        np.asarray(mean + half_width, dtype=np.float64),
    )
