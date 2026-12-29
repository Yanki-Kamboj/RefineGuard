"""Independent segmented 1-2 TEMA E truth model for synthetic test generation.

This module implements a 1-D finite-difference marching model across
``N_SEGMENTS = 20`` axial segments per pass, intentionally independent from
the analysis code's lumped LMTD and effectiveness-NTU equations.

Inverse-crime differences
-------------------------
- Discretization: 20-segment iterative counter-current/co-current marching.
- Tube-side convection: Gnielinski correlation for all flows, with ``Re``
  floored at 2300.0 (a truth-model simplification, not physical law).
- Viscosity law: exponential Arrhenius-type ``mu_ref * exp(B * (1/T - 1/T_ref))``.
- Shell-side convection: Dittus-Boelter-type ``C_SHELL * Re^0.6 * Pr^0.33``.
- Hidden states: slow viscosity random-walk drift and hidden bypass fraction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from refineguard.engineering.performance import ExchangerGeometry

N_SEGMENTS: int = 20
_RE_FLOOR: float = 2300.0
_ZERO_C_K: float = 273.15

# Truth-model fluid property constants (independent of analysis correlations).
_CP_COLD_TRUE: float = 2150.0  # J/(kg·K)
_CP_HOT_TRUE: float = 2320.0   # J/(kg·K)
_K_COLD_TRUE: float = 0.132    # W/(m·K)
_K_HOT_TRUE: float = 0.122     # W/(m·K)
_MU_COLD_REF: float = 0.0042   # Pa·s at _T_REF_K
_MU_HOT_REF: float = 0.0021    # Pa·s at _T_REF_K
_T_REF_K: float = 200.0 + _ZERO_C_K


@dataclass(frozen=True)
class TruthParameters:
    """Test-only truth parameters. Must NEVER be imported by analysis code."""

    a_true: float
    b_true: float
    gamma_shape: float
    eta_clean_mean: float
    eta_clean_sd: float
    c_shell: float
    viscosity_b: float
    bypass_fraction_mean: float


@dataclass(frozen=True)
class TruthInputs:
    """Time-series driving conditions for the synthetic truth simulation."""

    time_h: NDArray[np.float64]
    m_cold: NDArray[np.float64]
    m_hot: NDArray[np.float64]
    t_hot_in: NDArray[np.float64]
    t_cold_in: NDArray[np.float64]
    cleaning_times_h: tuple[float, ...] = ()
    op_mode: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TruthOutput:
    """True plant states produced by ``simulate_truth`` (test-only)."""

    t_hot_out_true: NDArray[np.float64]
    t_cold_out_true: NDArray[np.float64]
    q_true: NDArray[np.float64]
    rf_true: NDArray[np.float64]
    u_true: NDArray[np.float64]
    cleaning_times_occurred: tuple[float, ...]
    closure_residual: float


def _exp_viscosity(mu_ref: float, b_coeff: float, temp_c: float) -> float:
    temp_k = temp_c + _ZERO_C_K
    return mu_ref * math.exp(b_coeff * (1.0 / temp_k - 1.0 / _T_REF_K))


def _gnielinski_floored_h(
    m_per_tube: float, d_inner: float, mu: float, cp: float, k: float
) -> float:
    re_raw = 4.0 * m_per_tube / (math.pi * d_inner * mu)
    re = max(re_raw, _RE_FLOOR)
    pr = cp * mu / k
    f_darcy = (0.790 * math.log(re) - 1.64) ** (-2.0)
    f_8 = f_darcy / 8.0
    nu = f_8 * (re - 1000.0) * pr / (1.0 + 12.7 * math.sqrt(f_8) * (pr ** (2.0 / 3.0) - 1.0))
    return float(nu * k / d_inner)


def _shell_dittus_boelter_h(
    m_hot: float, geom: ExchangerGeometry, mu: float, cp: float, k: float, c_shell: float
) -> float:
    d_eq = (
        4.0
        * ((math.sqrt(3.0) / 4.0) * geom.shell_pitch**2 - math.pi * geom.d_outer**2 / 8.0)
        / (math.pi * geom.d_outer / 2.0)
    )
    baffle_spacing = geom.tube_length_per_pass / (geom.n_baffles + 1)
    area_s = (
        geom.shell_diameter
        * ((geom.shell_pitch - geom.d_outer) / geom.shell_pitch)
        * baffle_spacing
    )
    g_s = m_hot / area_s
    re_s = max(g_s * d_eq / mu, 100.0)
    pr = cp * mu / k
    nu_s = c_shell * (re_s**0.6) * (pr**0.33)
    return float(nu_s * k / d_eq)


def _local_u_outside(
    h_shell: float, h_tube: float, geom: ExchangerGeometry, rf_tube: float
) -> float:
    r_o = geom.d_outer / 2.0
    r_i = geom.d_inner / 2.0
    ratio = r_o / r_i
    r_tot = (
        1.0 / h_shell
        + (r_o * math.log(ratio)) / geom.k_wall
        + ratio * (rf_tube + 1.0 / h_tube)
    )
    return 1.0 / r_tot


def _solve_segmented_1_2(
    u_o: float,
    area_o: float,
    c_cold: float,
    c_hot: float,
    t_hot_in: float,
    t_cold_in: float,
) -> tuple[float, float, float]:
    """Solve 20-segment 1-2 TEMA E exchanger to machine-precision energy closure."""
    da = area_o / (2.0 * N_SEGMENTS)
    alpha = u_o * da / c_cold
    denom = 1.0 + 0.5 * alpha
    num_coef = 1.0 - 0.5 * alpha

    th = np.linspace(t_hot_in, 0.5 * (t_hot_in + t_cold_in), N_SEGMENTS + 1)
    tc1 = np.empty(N_SEGMENTS + 1, dtype=float)
    tc2 = np.empty(N_SEGMENTS + 1, dtype=float)

    for _ in range(80):
        th_old = th.copy()
        th_mid = 0.5 * (th[:-1] + th[1:])

        # Pass 1: segments 0 -> N-1 (co-current with shell)
        tc1[0] = t_cold_in
        dq1 = np.empty(N_SEGMENTS, dtype=float)
        for i in range(N_SEGMENTS):
            tc1[i + 1] = (tc1[i] * num_coef + alpha * th_mid[i]) / denom
            dq1[i] = c_cold * (tc1[i + 1] - tc1[i])

        # Pass 2: turnaround at N, march N-1 -> 0 (counter-current with shell)
        tc2[N_SEGMENTS] = tc1[N_SEGMENTS]
        dq2 = np.empty(N_SEGMENTS, dtype=float)
        for i in range(N_SEGMENTS - 1, -1, -1):
            tc2[i] = (tc2[i + 1] * num_coef + alpha * th_mid[i]) / denom
            dq2[i] = c_cold * (tc2[i] - tc2[i + 1])

        # Shell update with relaxation for stability across high-NTU regimes
        th_new = np.empty(N_SEGMENTS + 1, dtype=float)
        th_new[0] = t_hot_in
        for i in range(N_SEGMENTS):
            th_new[i + 1] = th_new[i] - (dq1[i] + dq2[i]) / c_hot

        th = 0.5 * th_old + 0.5 * th_new
        if float(np.max(np.abs(th - th_old))) < 1e-10:
            break

    # Final exact pass-through on converged th profile
    th_mid = 0.5 * (th[:-1] + th[1:])
    tc1[0] = t_cold_in
    dq1 = np.empty(N_SEGMENTS, dtype=float)
    for i in range(N_SEGMENTS):
        tc1[i + 1] = (tc1[i] * num_coef + alpha * th_mid[i]) / denom
        dq1[i] = c_cold * (tc1[i + 1] - tc1[i])
    tc2[N_SEGMENTS] = tc1[N_SEGMENTS]
    dq2 = np.empty(N_SEGMENTS, dtype=float)
    for i in range(N_SEGMENTS - 1, -1, -1):
        tc2[i] = (tc2[i + 1] * num_coef + alpha * th_mid[i]) / denom
        dq2[i] = c_cold * (tc2[i] - tc2[i + 1])
    for i in range(N_SEGMENTS):
        th[i + 1] = th[i] - (dq1[i] + dq2[i]) / c_hot

    q_cold_total = c_cold * (tc2[0] - t_cold_in)
    return float(th[N_SEGMENTS]), float(tc2[0]), float(q_cold_total)


def simulate_truth(
    params: TruthParameters,
    geometry: ExchangerGeometry,
    inputs: TruthInputs,
    seed: int,
) -> TruthOutput:
    """Simulate true plant behaviour over ``inputs.time_h`` (deterministic given ``seed``)."""
    n = len(inputs.time_h)
    if n == 0:
        raise ValueError("inputs.time_h must not be empty.")

    rng = np.random.default_rng(seed)
    area_o = geometry.area_outside_computed

    t_hot_out = np.empty(n, dtype=float)
    t_cold_out = np.empty(n, dtype=float)
    q_true = np.empty(n, dtype=float)
    rf_true = np.empty(n, dtype=float)
    u_true = np.empty(n, dtype=float)

    rf_curr = 0.0
    mu_cold_scale = 1.0
    clean_idx = 0
    sorted_cleans = sorted(inputs.cleaning_times_h)
    cleans_occurred: list[float] = []
    max_closure_res = 0.0

    for k in range(n):
        t_h = float(inputs.time_h[k])
        dt_h = 0.0 if k == 0 else max(0.0, t_h - float(inputs.time_h[k - 1]))

        # Stochastic Kern-Seaton gamma-process fouling growth
        if k > 0 and dt_h > 0.0:
            mean_rate = max(0.0, params.a_true - params.b_true * rf_curr)
            mean_inc = mean_rate * dt_h
            if mean_inc > 0.0:
                if math.isfinite(params.gamma_shape) and params.gamma_shape > 0.0:
                    shape = params.gamma_shape * dt_h
                    scale = mean_inc / shape
                    inc = float(rng.gamma(shape, scale))
                else:
                    inc = mean_inc
                rf_curr = max(0.0, rf_curr + inc)

            # Hidden viscosity random walk
            mu_cold_scale *= math.exp(float(rng.normal(0.0, 0.002 * math.sqrt(dt_h))))

        # Cleaning events triggered when simulation time crosses scheduled event
        while clean_idx < len(sorted_cleans) and t_h >= sorted_cleans[clean_idx]:
            eta = float(np.clip(rng.normal(params.eta_clean_mean, params.eta_clean_sd), 0.0, 1.0))
            rf_curr = max(0.0, (1.0 - eta) * rf_curr)
            cleans_occurred.append(sorted_cleans[clean_idx])
            clean_idx += 1

        # Hidden bypass fraction
        bypass = float(np.clip(params.bypass_fraction_mean + rng.normal(0.0, 0.005), 0.0, 0.5))
        m_c_eff = float(inputs.m_cold[k]) * (1.0 - bypass)
        m_h = float(inputs.m_hot[k])
        th_in = float(inputs.t_hot_in[k])
        tc_in = float(inputs.t_cold_in[k])

        mu_c = _exp_viscosity(_MU_COLD_REF * mu_cold_scale, params.viscosity_b, tc_in + 20.0)
        mu_h = _exp_viscosity(_MU_HOT_REF, params.viscosity_b * 0.8, th_in - 20.0)

        h_t = _gnielinski_floored_h(
            m_c_eff / geometry.n_tubes_per_pass, geometry.d_inner, mu_c, _CP_COLD_TRUE, _K_COLD_TRUE
        )
        h_s = _shell_dittus_boelter_h(
            m_h, geometry, mu_h, _CP_HOT_TRUE, _K_HOT_TRUE, params.c_shell
        )
        u_loc = _local_u_outside(h_s, h_t, geometry, rf_curr)

        c_cold = m_c_eff * _CP_COLD_TRUE
        c_hot = m_h * _CP_HOT_TRUE
        th_out, tc_out_bundle, q_bundle = _solve_segmented_1_2(
            u_loc, area_o, c_cold, c_hot, th_in, tc_in
        )
        # Re-mix bypass stream with bundle outlet
        tc_out = (1.0 - bypass) * tc_out_bundle + bypass * tc_in
        q_hot_side = c_hot * (th_in - th_out)
        q_cold_side = float(inputs.m_cold[k]) * _CP_COLD_TRUE * (tc_out - tc_in)
        denom = max(abs(q_hot_side), abs(q_cold_side), 1.0)
        closure_res = abs(q_hot_side - q_cold_side) / denom
        max_closure_res = max(max_closure_res, closure_res)

        t_hot_out[k] = th_out
        t_cold_out[k] = tc_out
        q_true[k] = q_bundle
        rf_true[k] = rf_curr
        u_true[k] = u_loc

    return TruthOutput(
        t_hot_out_true=t_hot_out,
        t_cold_out_true=t_cold_out,
        q_true=q_true,
        rf_true=rf_true,
        u_true=u_true,
        cleaning_times_occurred=tuple(cleans_occurred),
        closure_residual=max_closure_res,
    )
